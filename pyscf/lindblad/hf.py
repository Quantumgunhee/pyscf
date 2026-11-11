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

r'''
Gaussian (Hartree-Fock) steady state and superfermion normal modes

The vectorized density matrix |rho>> lives in the doubled Fock space of the
superfermions

    c_p : rho -> a_p rho,          c_p^+ : rho -> a_p^+ rho,
    ct_p : rho -> -i P rho a_p^+ P,  ct_p^+ : rho -> -i P rho a_p P,

where P is the fermion parity.  With the "superfermion AO" creators
C^#_z = (c_p^+, ct_p) and annihilators C_z = (c_p, ct_p^+), z = 0..2*nso-1,
K = iL is a number-conserving second-quantized operator

    K = sum h_{zw} C^#_z C_w + 1/4 sum w_{zyxv} C^#_z C^#_y C_v C_x + const

on both parity sectors (Ref: Li, Huang, Lin, arXiv:2611.05185, Sec. S1).
The normal modes of the mean-field generator define biorthogonal "MOs"
b^+_k = sum_z C^#_z V_{zk}, b_k = sum_z (V^{-1})_{kz} C_z.  Modes with
Im(eps) > 0 are occupied in the mapped Fermi vacuum, which is the Gaussian
steady state |rho_0>>, while the trace functional <<I| is its dual.  The
Lindblad coupled-cluster theory then is a non-Hermitian coupled-cluster theory
for K in this basis.
'''

import numpy
import scipy.linalg
from pyscf import lib
from pyscf.lib import logger
from pyscf import __config__
from pyscf.lindblad import modes

einsum = lib.einsum


def mode_matrix(h1, gamma_loss, gamma_gain):
    '''Coefficients h_{zw} of the quadratic part of K = iL in the
    superfermion AO basis (c_p, ct_p^+)'''
    omega = gamma_gain - gamma_loss
    return numpy.block([[h1 + 1j*omega, 2*gamma_gain],
                        [-2*gamma_loss, h1 - 1j*omega]])

def lyapunov_rdm1(fock, gamma_loss, gamma_gain):
    '''Steady-state 1-RDM gamma[p,q] = <a_q^+ a_p> of a quadratic Lindbladian.

    It solves A gamma + gamma A^+ + 2 gamma_gain = 0 with
    A = -i F - gamma_loss - gamma_gain.
    '''
    a = -1j*fock - gamma_loss - gamma_gain
    return scipy.linalg.solve_continuous_lyapunov(a, -2*gamma_gain)

def get_veff(model, dm):
    '''Mean-field potential sum_{qs} <pq||rs> dm[s,q] on the full spin-orbital space'''
    imp = model.imp_orbs
    veff = numpy.zeros((model.nso, model.nso), dtype=numpy.complex128)
    if imp.size > 0:
        veff[imp[:,None],imp] = einsum('pqrs,sq->pr', model.eri, dm[imp[:,None],imp])
    return veff

def kernel(mf, dm0=None, conv_tol=1e-10, max_cycle=100, callback=None):
    '''Self-consistent Gaussian steady state

    Iterates dm -> F[dm] = h1 + veff[dm] -> Lyapunov solution, with DIIS.
    '''
    log = logger.new_logger(mf)
    model = mf.model
    if dm0 is None:
        dm0 = mf.init_guess()
    dm = dm0
    adiis = lib.diis.DIIS(mf, mf.diis_file)
    adiis.space = mf.diis_space
    conv = False
    for cycle in range(max_cycle):
        fock = mf.get_fock(dm)
        dm_new = lyapunov_rdm1(fock, model.gamma_loss, model.gamma_gain)
        err = dm_new - dm
        norm_err = numpy.linalg.norm(err)
        log.info('cycle= %d  |ddm|= %4.3g', cycle+1, norm_err)
        if callable(callback):
            callback(locals())
        if norm_err < conv_tol:
            dm = dm_new
            conv = True
            break
        if mf.diis and cycle >= mf.diis_start_cycle:
            dm = adiis.update(dm_new, xerr=err)
        else:
            dm = dm_new
    fock = mf.get_fock(dm)
    return conv, dm, fock


class LindbladHF(lib.StreamObject):
    '''Gaussian (mean-field) steady state of a Lindblad model.

    Attributes:
        conv_tol : float
            Convergence threshold of the 1-RDM.
        diis : bool
            Whether to use DIIS.

    Saved results:
        converged : bool
        rdm1 : (nso,nso) ndarray
            gamma[p,q] = <a_q^+ a_p> of the Gaussian steady state.
        fock : (nso,nso) ndarray
            Self-consistent mean-field Hamiltonian.
        mo_energy : (2*nso,) ndarray
            Normal-mode rapidities eps.  Occupied modes come first.
        mo_coeff, mo_coeff_inv : (2*nso,2*nso) ndarray
            Right eigenvectors V and V^{-1}, columns/rows indexed by the
            normal modes.
        mo_occ : (2*nso,) ndarray
            1 for the occupied modes (Im eps > 0) and 0 otherwise.
        mo_spin : (2*nso,) ndarray or None
            Spin label of each normal mode.

    Examples:

    >>> from pyscf.lindblad import model, hf
    >>> m = model.from_spatial(E, gamma_loss, gamma_gain, U=2.)
    >>> mf = hf.LindbladHF(m).run()
    '''

    conv_tol = getattr(__config__, 'lindblad_hf_conv_tol', 1e-10)
    max_cycle = getattr(__config__, 'lindblad_hf_max_cycle', 200)
    diis = getattr(__config__, 'lindblad_hf_diis', True)
    diis_space = getattr(__config__, 'lindblad_hf_diis_space', 8)
    diis_start_cycle = getattr(__config__, 'lindblad_hf_diis_start_cycle', 1)
    diis_file = None
    callback = None
    # Upper bound of cond(V)*eps of the normal modes, None for the C3L budget
    mode_condition_limit = None

    _keys = {
        'conv_tol', 'max_cycle', 'diis', 'diis_space', 'diis_start_cycle',
        'diis_file', 'callback', 'model', 'converged', 'rdm1', 'fock',
        'mo_energy', 'mo_coeff', 'mo_coeff_inv', 'mo_occ', 'mo_spin',
        'mode_condition_limit', 'mode_diagnostics',
    }

    def __init__(self, model):
        self.model = model
        self.verbose = model.verbose
        self.stdout = model.stdout
        self.converged = False
        self.rdm1 = None
        self.fock = None
        self.mo_energy = None
        self.mo_coeff = None
        self.mo_coeff_inv = None
        self.mo_occ = None
        self.mo_spin = None
        self.mode_diagnostics = None

    @property
    def nso(self):
        return self.model.nso

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info('******** %s ********', self.__class__)
        log.info('conv_tol = %g', self.conv_tol)
        log.info('max_cycle = %d', self.max_cycle)
        log.info('DIIS = %s  space = %d', self.diis, self.diis_space)
        return self

    def init_guess(self):
        '''1-RDM of the noninteracting steady state'''
        m = self.model
        return lyapunov_rdm1(m.h1, m.gamma_loss, m.gamma_gain)

    def get_veff(self, dm):
        return get_veff(self.model, dm)

    def get_fock(self, dm):
        fock = self.model.h1 + self.get_veff(dm)
        # Keep F Hermitian; the Lyapunov solution is Hermitian up to round-off.
        return (fock + fock.conj().T) * .5

    def kernel(self, dm0=None):
        self.dump_flags()
        self.converged, self.rdm1, self.fock = kernel(
            self, dm0, self.conv_tol, self.max_cycle, self.callback)
        if self.converged:
            logger.note(self, 'Lindblad HF converged')
        else:
            logger.warn(self, 'Lindblad HF not converged')
        self.normal_modes()
        return self.rdm1

    def normal_modes(self, fock=None):
        '''Normal modes of the mean-field generator.

        The modes are computed for each spin block when the model conserves
        spin, so that every mode carries a definite spin.  Degenerate
        eigenspaces are canonicalized and the modes are checked as in
        :func:`modes.normal_modes`.
        '''
        if fock is None:
            fock = self.fock
        m = self.model
        nso = m.nso
        h = mode_matrix(fock, m.gamma_loss, m.gamma_gain)
        if m.spin_conserving():
            spin2 = numpy.hstack((m.orbspin, m.orbspin))
            blocks = [numpy.where(spin2 == s)[0] for s in (0, 1)]
        else:
            spin2 = None
            blocks = [numpy.arange(2*nso)]

        e = numpy.empty(2*nso, dtype=numpy.complex128)
        v = numpy.zeros((2*nso, 2*nso), dtype=numpy.complex128)
        vinv = numpy.zeros((2*nso, 2*nso), dtype=numpy.complex128)
        spin = numpy.empty(2*nso, dtype=int)
        p0 = 0
        diagnostics = []
        for idx in blocks:
            orbs = idx[:idx.size//2]
            eta = (-numpy.trace(fock[orbs[:,None],orbs])
                   - 1j*numpy.trace((m.gamma_loss+m.gamma_gain)[orbs[:,None],orbs]))
            eb, vb, vbinv, diag = modes.normal_modes(h[idx[:,None],idx], eta,
                                                     self.mode_condition_limit)
            if diag['applied']:
                logger.info(self, 'Normal modes projected onto exactly X-neutral '
                            'subspaces, defect %.3g -> %.3g',
                            diag['neutral_defect_before'], diag['neutral_defect_after'])
            logger.debug(self, 'Normal modes cond(V) = %.3g  occupation gap = %.3g',
                         diag['condition_number'], diag['occupation_gap'])
            diagnostics.append(diag)
            p1 = p0 + idx.size
            e[p0:p1] = eb
            v[idx,p0:p1] = vb
            vinv[p0:p1,idx] = vbinv
            spin[p0:p1] = 0 if spin2 is None else spin2[idx[0]]
            p0 = p1

        # Occupied (Im eps > 0) modes first, then sort by spin and Re eps
        order = numpy.lexsort((e.real, spin, e.imag < 0))
        self.mo_energy = e[order]
        self.mo_coeff = v[:,order]
        self.mo_coeff_inv = vinv[order]
        self.mo_occ = (self.mo_energy.imag > 0).astype(int)
        self.mo_spin = None if spin2 is None else spin[order]
        self.mode_diagnostics = diagnostics
        return self.mo_energy, self.mo_coeff

    def ao2mo(self):
        return _TuckerERIs(self)

    def nocc(self):
        return int(numpy.count_nonzero(self.mo_occ))


class _TuckerERIs:
    '''K = iL in the normal-mode (mapped MO) basis.

        K = const + sum h1_{pq} b^+_p b_q + 1/4 sum <pq||rs> b^+_p b^+_q b_s b_r

    The two-body part is kept in the Tucker form

        <pq||rs> = sum_{TUVW} core[T,U,V,W] x[p,T] x[q,U] y[r,V] y[s,W]

    where T, U, V, W run over the interacting spin-orbitals of the two copies
    c and ct of the impurity.  The rank is 2*nimp, independent of the bath.
    Normal ordered w.r.t. the Gaussian steady state, K = e_ref + sum f_{pq}
    {b^+_p b_q} + ...  Trace preservation <<I|K = 0 implies e_ref = 0,
    f_{ia} = 0 and <ij||ab> = 0.

    Attributes:
        h1 : (nmo,nmo) ndarray
        x, y : (nmo,rank) ndarray
            Creator and annihilator factors.
        core : (rank,rank,rank,rank) ndarray
        fock : (nmo,nmo) ndarray
        e_ref : complex
    '''
    def __init__(self, mf):
        m = mf.model
        nso = m.nso
        imp = m.imp_orbs
        nimp = imp.size
        v = mf.mo_coeff
        vinv = mf.mo_coeff_inv
        self.nocc = mf.nocc()

        # One-body part of K including the normal ordering of the tilde copy of
        # the interaction, -1/4 <pq||rs> ct_r^+ ct_s^+ ct_q ct_p
        h_ao = mode_matrix(m.h1, m.gamma_loss, m.gamma_gain)
        const = -numpy.trace(m.h1) - 1j*numpy.trace(m.gamma_loss + m.gamma_gain)
        if nimp > 0:
            h_ao[nso+imp[:,None],nso+imp] += einsum('pqsq->ps', m.eri)
            const -= .5 * einsum('pqpq', m.eri)
        self.h1 = vinv.dot(h_ao).dot(v)
        self.const = const

        # H rho  ->  +<pq||rs> on (c^+, c), rho H  ->  -<pq||rs> on (ct, ct^+)
        idx = numpy.hstack((imp, nso+imp))
        self.x = numpy.asarray(vinv[:,idx], order='C')
        self.y = numpy.asarray(v[idx].T, order='C')
        core = numpy.zeros((2*nimp,)*4, dtype=numpy.complex128)
        core[:nimp,:nimp,:nimp,:nimp] = m.eri
        core[nimp:,nimp:,nimp:,nimp:] = -m.eri
        self.core = core
        if m.spin_conserving():
            self.rank_spin = numpy.hstack((m.orbspin[imp], m.orbspin[imp]))
        else:
            self.rank_spin = numpy.zeros(2*nimp, dtype=int)

        self.fock = self.get_fock()
        self.mo_energy = self.fock.diagonal().copy()
        self.e_ref = self.get_e_ref()

    @property
    def nmo(self):
        return self.h1.shape[0]

    def get_fock(self, h1=None, x=None, y=None):
        '''f_{pq} = h1_{pq} + sum_j <pj||qj>'''
        if h1 is None: h1 = self.h1
        if x is None: x = self.x
        if y is None: y = self.y
        nocc = self.nocc
        dm = x[:nocc].T.dot(y[:nocc])
        vj = einsum('TUVW,UW->TV', self.core, dm)
        return h1 + x.dot(vj).dot(y.T)

    def get_e_ref(self, h1=None, x=None, y=None):
        if h1 is None: h1 = self.h1
        if x is None: x = self.x
        if y is None: y = self.y
        nocc = self.nocc
        dm = x[:nocc].T.dot(y[:nocc])
        return (h1.diagonal()[:nocc].sum() + self.const
                + .5 * einsum('TUVW,TV,UW', self.core, dm, dm))

    def get_eri(self, x=None, y=None):
        '''Dense antisymmetrized <pq||rs>'''
        if x is None: x = self.x
        if y is None: y = self.y
        tmp = einsum('TUVW,sW->TUVs', self.core, y)
        tmp = einsum('TUVs,rV->TUrs', tmp, y)
        tmp = einsum('TUrs,qU->Tqrs', tmp, x)
        return einsum('Tqrs,pT->pqrs', tmp, x)

    def to_dense(self):
        return _MappedERIs(self.nocc, self.fock, self.get_eri(), self.e_ref)


class _MappedERIs:
    '''K in the normal-mode basis with dense two-body integrals, normal
    ordered w.r.t. the Gaussian steady state:

        K = e_ref + sum f_{pq} {b^+_p b_q} + 1/4 sum <pq||rs> {b^+_p b^+_q b_s b_r}

    Attributes:
        fock : (nmo,nmo) ndarray
        eri : (nmo,nmo,nmo,nmo) ndarray
            Antisymmetrized integrals, not Hermitian.
        e_ref : complex
        oooo, ooov, ... : views of eri
    '''
    def __init__(self, nocc, fock, eri, e_ref):
        self.nocc = nocc
        self.fock = fock
        self.mo_energy = fock.diagonal().copy()
        self.eri = eri
        self.e_ref = e_ref
        o = slice(None, nocc)
        v = slice(nocc, None)
        for key in ('oooo', 'ooov', 'oovo', 'oovv', 'ovoo', 'ovov', 'ovvo', 'ovvv',
                    'vooo', 'voov', 'vovo', 'vovv', 'vvoo', 'vvov', 'vvvo', 'vvvv'):
            s = tuple(o if x == 'o' else v for x in key)
            setattr(self, key, eri[s])
