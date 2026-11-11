#!/usr/bin/env python
# Copyright 2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Gunhee Park <gppark@caltech.edu>
#

'''
Exact steady state and Green's function of a Lindbladian (Lindblad ED)

In the normal-mode basis of :mod:`pyscf.lindblad.hf`, K = iL is a
non-Hermitian two-body Hamiltonian on 2*nso mapped orbitals and the
steady state is its right null vector in the sector of nso particles.  The
sigma vectors are computed with the C kernels of fci.direct_nosym, treating
the mapped spin-orbitals as one spin species.  The cost grows exponentially;
this module is meant for benchmarks of small models.
'''

import numpy
import scipy.sparse.linalg
from pyscf import lib
from pyscf.lib import logger
from pyscf.fci import direct_nosym
from pyscf.fci import addons
from pyscf.fci import cistring

einsum = lib.einsum


def _cre(ci, norb, nelec, p):
    # fci.addons.cre_a works on real vectors only
    return (addons.cre_a(ci.real.copy(), norb, nelec, p) +
            addons.cre_a(ci.imag.copy(), norb, nelec, p) * 1j)

def _des(ci, norb, nelec, p):
    return (addons.des_a(ci.real.copy(), norb, nelec, p) +
            addons.des_a(ci.imag.copy(), norb, nelec, p) * 1j)


class LindbladFCI(lib.StreamObject):
    '''Exact steady state of a Lindbladian in the doubled Fock space.

    Saved results:
        ci : ndarray
            Steady state |rho_ss>> in the mapped determinant basis,
            normalized by Tr(rho_ss) = 1.
    '''
    conv_tol = 1e-10
    max_cycle = 2000

    def __init__(self, mf):
        self._scf = mf
        self.verbose = mf.verbose
        self.stdout = mf.stdout
        self.nmo = mf.mo_energy.size
        self.nocc = mf.nocc()
        self.ci = None
        eris = mf.ao2mo()
        # 1/4 w_pqrs p^+ q^+ s r = 1/2 (pr|qs) p^+ q^+ s r, the convention of
        # direct_nosym.absorb_h1e
        self.h1e = eris.h1
        self.eri = .5 * eris.get_eri().transpose(0,2,1,3)
        self.const = eris.const
        self._h2e = {}

    def contract(self, ci, nelec):
        norb = self.nmo
        if nelec not in self._h2e:
            self._h2e[nelec] = direct_nosym.absorb_h1e(self.h1e, self.eri, norb, nelec, .5)
        return direct_nosym.contract_2e(self._h2e[nelec], ci, norb, nelec) + self.const * ci

    def _diag(self, nelec):
        '''Mean-field estimate of the diagonal of K'''
        neleca = nelec[0]
        strs = cistring.make_strings(range(self.nmo), neleca)
        occ = (strs[:,None] >> numpy.arange(self.nmo)) & 1
        e = self._scf.mo_energy
        return occ.dot(e) - e[:self.nocc].sum()

    def kernel(self):
        '''Solve K |rho>> = 0 with <<I|rho>> = 1.

        <<I|K = 0, so the reference row drops out and the steady state is
        |Phi_0> + y with y orthogonal to |Phi_0>.
        '''
        log = logger.new_logger(self)
        nelec = (self.nocc, 0)
        na = cistring.num_strings(self.nmo, self.nocc)
        x0 = numpy.zeros(na, dtype=numpy.complex128)
        x0[0] = 1
        rhs = -self.contract(x0.reshape(na,1), nelec).ravel()
        diag = self._diag(nelec)
        diag[0] = 1

        def matvec(y):
            y = y.copy()
            y[0] = 0
            out = self.contract(y.reshape(na,1), nelec).ravel()
            out[0] = y[0]
            return out
        def precond(y):
            return y / diag
        rhs[0] = 0
        a = scipy.sparse.linalg.LinearOperator((na, na), matvec, dtype=numpy.complex128)
        m = scipy.sparse.linalg.LinearOperator((na, na), precond, dtype=numpy.complex128)
        y, info = scipy.sparse.linalg.gmres(a, rhs, M=m, rtol=self.conv_tol,
                                            restart=100, maxiter=self.max_cycle)
        if info != 0:
            log.warn('Steady-state linear solver not converged (info = %d)', info)
        y[0] = 0
        self.ci = (x0 + y).reshape(na, 1)
        return self.ci

    def make_rdm1(self, ci=None):
        '''dm1[p,q] = Tr(a_q^+ a_p rho_ss) in the physical spin-orbital basis'''
        if ci is None: ci = self.ci
        mf = self._scf
        nso = mf.nso
        nelec = (self.nocc, 0)
        # <Phi_0| b_k^+ b_l |rho>> for occupied k
        dm_mo = numpy.zeros((self.nmo, self.nmo), dtype=numpy.complex128)
        for l in range(self.nmo):
            c1 = _des(ci, self.nmo, nelec, l)
            for k in range(self.nocc):
                c2 = _cre(c1, self.nmo, (self.nocc-1, 0), k)
                dm_mo[k,l] = c2[0,0]
        v = mf.mo_coeff[:nso]
        vinv = mf.mo_coeff_inv[:,:nso]
        return v.dot(dm_mo.T).dot(vinv)

    def greens_function(self, omega, orbs=None, eta=0, ci=None):
        '''Retarded Green's function G[w,p,q] of the physical spin-orbitals
        ``orbs`` at frequencies omega + i eta, solved by GMRES.'''
        if ci is None: ci = self.ci
        mf = self._scf
        nso = mf.nso
        nmo = self.nmo
        nocc = self.nocc
        if orbs is None:
            orbs = mf.model.imp_orbs
        nelec1 = (nocc+1, 0)
        na1 = cistring.num_strings(nmo, nocc+1)
        diag = self._diag(nelec1)
        vinv = mf.mo_coeff_inv

        omega = numpy.asarray(omega)
        gf = numpy.zeros((omega.size, len(orbs), len(orbs)), dtype=numpy.complex128)
        for iq, q in enumerate(orbs):
            # source c_q^+ - i ct_q in terms of mapped creators
            u = vinv[:,q] - 1j * vinv[:,nso+q]
            src = 0
            for k in range(nmo):
                if u[k] != 0:
                    src = src + u[k] * _cre(ci, nmo, (nocc, 0), k)
            src = numpy.asarray(src).ravel()
            for iw, w in enumerate(omega):
                z = w + 1j*eta
                def matvec(y):
                    return z*y - self.contract(y.reshape(na1,1), nelec1).ravel()
                a = scipy.sparse.linalg.LinearOperator((na1, na1), matvec,
                                                       dtype=numpy.complex128)
                m = scipy.sparse.linalg.LinearOperator(
                    (na1, na1), lambda y: y / (z - diag), dtype=numpy.complex128)
                y, info = scipy.sparse.linalg.gmres(a, src, M=m, rtol=self.conv_tol,
                                                    restart=100, maxiter=self.max_cycle)
                if info != 0:
                    logger.warn(self, 'GMRES not converged at omega = %s', w)
                # <<I| c_p = sum_a V[p,a] <Phi_0| b_a
                ya = [_des(y.reshape(na1,1), nmo, nelec1, a)[0,0]
                      for a in range(nocc, nmo)]
                gf[iw,:,iq] = mf.mo_coeff[orbs,nocc:].dot(ya)
        return gf

FCI = LindbladFCI
