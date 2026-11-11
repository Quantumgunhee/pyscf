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
Coupled-cluster steady states of fermionic Lindbladians (C3L CCSD)

The steady state is parametrized as |rho_CC>> = exp(T)|rho_0>> where
|rho_0>> is the Gaussian steady state of :class:`hf.LindbladHF`.  In the
normal-mode basis, T is a particle-hole excitation operator and K = iL is a
non-Hermitian number-conserving Hamiltonian, so the amplitude equations
<<Phi_S| exp(-T) K exp(T) |rho_0>> = 0 are the spin-orbital CCSD equations
without the Hermitian symmetries of the integrals.  In terms of the
T1-dressed K, trace preservation makes the residual linear in T2.  The
amplitudes are stored as spin blocks of the charge-neutral sector
(:mod:`pyscf.lindblad.blocks`) and the residual is evaluated with the
Tucker-factorized integrals.  Since the trace
functional <<I| is the bra of the mapped Fermi vacuum and <<I|K = 0, the
"correlation energy" vanishes identically, Tr(rho_CC) = 1 for any T, and
expectation values follow without Lambda equations.

Ref: H.-E. Li, Z. Huang, L. Lin, arXiv:2611.05185
'''

import numpy
import scipy.sparse.linalg
from pyscf import lib
from pyscf.lib import logger
from pyscf.lindblad import blocks
from pyscf import __config__

einsum = lib.einsum


def kernel(mycc, eris=None, t1=None, t2=None, max_cycle=50, tol=1e-8,
           verbose=None, callback=None):
    '''Jacobi iterations with DIIS'''
    log = logger.new_logger(mycc, verbose)
    if eris is None:
        eris = mycc.ao2mo()
    x = mycc._init_vector(t1, t2, eris)
    cput1 = cput0 = (logger.process_clock(), logger.perf_counter())
    if isinstance(mycc.diis, lib.diis.DIIS):
        adiis = mycc.diis
    elif mycc.diis:
        adiis = lib.diis.DIIS(mycc, mycc.diis_file, incore=mycc.incore_complete)
        adiis.space = mycc.diis_space
    else:
        adiis = None

    diag = mycc.get_diag(eris)
    conv = False
    for istep in range(max_cycle):
        res = mycc.get_residual(x, eris)
        norm_res = numpy.linalg.norm(res)
        dx = -res / diag
        x = x + dx
        if callable(callback):
            callback(locals())
        if adiis is not None and istep >= mycc.diis_start_cycle:
            x = adiis.update(x)
        log.info('cycle = %d  |r| = %.6g  |dt| = %.6g', istep+1, norm_res,
                 numpy.linalg.norm(dx))
        cput1 = log.timer('CCSD iter', *cput1)
        if norm_res < tol:
            conv = True
            break
    log.timer('CCSD', *cput0)
    t1, t2 = mycc.vector_to_amplitudes(x)
    return conv, t1, t2

def kernel_newton(mycc, eris=None, t1=None, t2=None, max_cycle=50, tol=1e-8,
                  verbose=None, callback=None):
    '''Inexact Newton-Krylov solver of the CCSD equations.

    Newton's method is applied to the Jacobi-preconditioned residual
    phi(t) = D^{-1} r(t), with GMRES for the Newton step, the Eisenstat-Walker
    forcing term and Armijo backtracking.  The Jacobian-vector products are
    forward finite differences of the (holomorphic, low-degree polynomial)
    residual.

    Ref: Li, Huang, Lin, arXiv:2611.05185, Sec. S2C; Yang et al. Front. Chem.
    8, 590184 (2020)
    '''
    log = logger.new_logger(mycc, verbose)
    if eris is None:
        eris = mycc.ao2mo()
    x = mycc._init_vector(t1, t2, eris)
    cput1 = cput0 = (logger.process_clock(), logger.perf_counter())

    diag = mycc.get_diag(eris)
    def phi(x):
        return -mycc.get_residual(x, eris) / diag

    fx = phi(x)
    norm_phi = numpy.linalg.norm(fx)
    norm_res = numpy.linalg.norm(fx * diag)
    eta = mycc.newton_forcing_max
    conv = False
    for istep in range(max_cycle):
        if norm_res < tol:
            break

        def jvp(d):
            norm_d = numpy.linalg.norm(d)
            if norm_d == 0:
                return numpy.zeros_like(d)
            h = mycc.newton_fd_step * max(1., numpy.linalg.norm(x)) / norm_d
            return (phi(x + h*d) - fx) / h
        size = x.size
        jac = scipy.sparse.linalg.LinearOperator((size, size), jvp, dtype=numpy.complex128)
        dx, info = scipy.sparse.linalg.gmres(jac, -fx, rtol=eta,
                                             restart=mycc.newton_krylov_dim, maxiter=1)

        # Armijo backtracking
        step = 1.
        while True:
            x_new = x + step * dx
            fx_new = phi(x_new)
            norm_phi_new = numpy.linalg.norm(fx_new)
            if norm_phi_new <= (1 - 1e-4*step) * norm_phi or step < 1./64:
                break
            step *= .5

        # Eisenstat-Walker choice 2
        eta = min(mycc.newton_forcing_max, .9 * (norm_phi_new / norm_phi)**2)
        x, fx, norm_phi = x_new, fx_new, norm_phi_new
        norm_res = numpy.linalg.norm(fx * diag)
        if callable(callback):
            callback(locals())
        log.info('Newton step %d  |r| = %.6g  step = %.3g  GMRES info = %d',
                 istep+1, norm_res, step, info)
        cput1 = log.timer('CCSD Newton step', *cput1)
    conv = norm_res < tol
    t1, t2 = mycc.vector_to_amplitudes(x)
    log.timer('CCSD', *cput0)
    return conv, t1, t2


def spin_partition(mf, eris):
    '''Spin labels of the normal modes and of the Tucker indices'''
    nocc = mf.nocc()
    nmo = mf.mo_energy.size
    rank = eris.core.shape[0]
    if mf.mo_spin is None:
        labels = {'o': numpy.zeros(nocc), 'v': numpy.zeros(nmo-nocc),
                  't': numpy.zeros(rank)}
    else:
        labels = {'o': mf.mo_spin[:nocc], 'v': mf.mo_spin[nocc:],
                  't': eris.rank_spin}
    return blocks.SpinPartition(labels)

def dress(eris, t1):
    '''T1-dressed K = exp(-T1) K exp(T1).

    exp(-T1) b_k^+ exp(T1) = b_k^+ - sum_a t_ka b_a^+ and
    exp(-T1) b_c exp(T1) = b_c + sum_i t_ic b_i transform the creator factors
    x and the annihilator factors y of the Tucker integrals, and the one-body
    part h1 -> A h1 B.  The dressed K has the same form as K.

    Returns:
        h1, x, y, fock of the dressed K
    '''
    nocc = t1.shape[0]
    x = eris.x.copy()
    y = eris.y.copy()
    x[nocc:] -= t1.T.dot(eris.x[:nocc])
    y[:nocc] += t1.dot(eris.y[nocc:])
    h1 = eris.h1.copy()
    h1[nocc:] -= t1.T.dot(eris.h1[:nocc])
    h1[:,:nocc] += h1[:,nocc:].dot(t1.T)
    fock = eris.get_fock(h1, x, y)
    return h1, x, y, fock

def get_residual(cc, x, eris):
    '''Packed CCSD residual <S| exp(-T) K exp(T) |0> of the packed amplitudes x.

    The T1-dressed integrals keep the spin structure of K, so the block
    patterns, contraction paths are reused between calls.
    '''
    l1, l2 = cc._layouts
    t1 = l1.unpack_dense(x[:l1.size], (cc.nmo-cc.nocc, cc.nocc)).T
    t2 = l2.unpack(x[l1.size:])
    h1, xf, yf, fock = dress(eris, t1)
    engine = cc._engine
    if engine is None:
        engine = cc._engine = blocks.Engine(cc._partition, fock, cc.nocc,
                                            tucker=(eris.core, xf, yf))
    else:
        engine.fock = fock
        engine.tucker = (eris.core, xf, yf)
        engine._const = {}
        engine._cache = {}
    amps = {'t2': t2}
    r1 = l1.pack(engine.evaluate('CCSD_R1', amps))
    r2 = l2.pack(engine.evaluate('CCSD_R2', amps))
    return numpy.hstack((r1, r2))

def get_diag(cc, eris):
    '''Orbital-energy differences, the Jacobi preconditioner'''
    nocc = cc.nocc
    e_o = eris.mo_energy[:nocc]
    e_v = eris.mo_energy[nocc:] + cc.level_shift
    l1, l2 = cc._layouts
    return numpy.hstack((l1.diag(e_o, e_v), l2.diag(e_o, e_v)))

def update_amps(cc, t1, t2, eris):
    '''Jacobi update t + D^{-1} r(t) of the dense amplitudes'''
    x = cc.amplitudes_to_vector(t1, t2)
    x = x - cc.get_residual(x, eris) / cc.get_diag(eris)
    return cc.vector_to_amplitudes(x)

def energy(cc, t1=None, t2=None, eris=None):
    '''<<I|K|rho_CC>>.  It vanishes identically (trace preservation) and is
    a check of the mapped integrals.'''
    if t1 is None: t1 = cc.t1
    if t2 is None: t2 = cc.t2
    if eris is None: eris = cc.ao2mo()
    nocc = t1.shape[0]
    xo = eris.x[:nocc]
    yv = eris.y[nocc:]
    tau = t2 + 2*einsum('ia,jb->ijab', t1, t1)
    tau = einsum('ijab,aV,bW->ijVW', tau, yv, yv)
    e = eris.e_ref + einsum('ia,ia', eris.fock[:nocc,nocc:], t1)
    e += 0.25*einsum('TUVW,iT,jU,ijVW', eris.core, xo, xo, tau)
    return e

def make_rdm1(cc, t1=None):
    '''Steady-state 1-RDM in the physical spin-orbital basis,
    dm1[p,q] = Tr(a_q^+ a_p rho_CC).

    <<I| a_q^+ a_p exp(T) |rho_0>> is linear in T1 because <<I| exp(-T) = <<I|.
    '''
    if t1 is None: t1 = cc.t1
    mf = cc._scf
    nso = mf.nso
    nocc = t1.shape[0]
    v = mf.mo_coeff[:nso]
    vinv = mf.mo_coeff_inv[:,:nso]
    dm1 = v[:,:nocc].dot(vinv[:nocc]) + v[:,nocc:].dot(t1.T).dot(vinv[:nocc])
    return dm1

def make_rdm2(cc, t1=None, t2=None, orbs=None):
    '''Steady-state 2-RDM dm2[p,q,r,s] = Tr(a_p^+ a_q^+ a_s a_r rho_CC) of
    the physical spin-orbitals ``orbs`` (default: the interacting orbitals).
    '''
    if t1 is None: t1 = cc.t1
    if t2 is None: t2 = cc.t2
    mf = cc._scf
    if orbs is None:
        orbs = mf.model.imp_orbs
    orbs = numpy.asarray(orbs)
    nocc = t1.shape[0]
    # creators b^+ carry rows of V^{-1}, annihilators b carry rows of V
    x = mf.mo_coeff_inv[:,orbs]
    xo = x[:nocc]
    yo = mf.mo_coeff[orbs,:nocc]
    yv = mf.mo_coeff[orbs,nocc:]

    # <Phi_0| b_i^+ b_j^+ b_m b_k exp(T) |Phi_0> is nonzero for occupied i, j
    # only. The T1 parts factorize into the dressed annihilators y1.
    y1 = yo + yv.dot(t1.T)
    dm2 = einsum('ip,jq,ri,sj->pqrs', xo, xo, y1, y1)
    tmp = einsum('ra,sb,ijab->ijrs', yv, yv, t2*.5)
    dm2 += einsum('ip,jq,ijrs->pqrs', xo, xo, tmp)
    return dm2 - dm2.transpose(0,1,3,2)


class LindbladCCSD(lib.StreamObject):
    '''Coupled-cluster singles and doubles steady state of a Lindbladian.

    Attributes:
        conv_tol : float
            Convergence threshold of the CCSD residual norm.
        max_cycle : int
            Maximal number of Newton steps or DIIS iterations.
        solver : str
            'newton' (inexact Newton-Krylov, default) or 'diis' (Jacobi
            iterations with DIIS).
        newton_krylov_dim : int
            Maximal GMRES dimension of a Newton step.
        diis_space : int

    Saved results:
        converged : bool
        t1, t2 : ndarray
            Amplitudes in the normal-mode basis, same layout as GCCSD.

    Examples:

    >>> from pyscf.lindblad import model, hf, ccsd
    >>> mf = hf.LindbladHF(model.from_spatial(E, gl, gg, U=2.)).run()
    >>> mycc = ccsd.LindbladCCSD(mf).run()
    >>> dm1 = mycc.make_rdm1()
    '''

    conv_tol = getattr(__config__, 'lindblad_ccsd_conv_tol', 1e-9)
    max_cycle = getattr(__config__, 'lindblad_ccsd_max_cycle', 100)
    diis = getattr(__config__, 'lindblad_ccsd_diis', True)
    diis_space = getattr(__config__, 'lindblad_ccsd_diis_space', 8)
    diis_start_cycle = getattr(__config__, 'lindblad_ccsd_diis_start_cycle', 0)
    solver = getattr(__config__, 'lindblad_ccsd_solver', 'newton')
    newton_krylov_dim = getattr(__config__, 'lindblad_ccsd_newton_krylov_dim', 60)
    newton_forcing_max = getattr(__config__, 'lindblad_ccsd_newton_forcing_max', .1)
    newton_fd_step = getattr(__config__, 'lindblad_ccsd_newton_fd_step', 1e-7)
    level_shift = 0
    diis_file = None
    incore_complete = True
    callback = None

    _keys = {
        'conv_tol', 'max_cycle', 'diis', 'diis_space', 'diis_start_cycle',
        'solver', 'newton_krylov_dim', 'newton_forcing_max', 'newton_fd_step',
        'level_shift', 'diis_file', 'incore_complete', 'callback',
        'converged', 't1', 't2', 'nocc', 'nmo',
    }

    def __init__(self, mf):
        self._scf = mf
        self._partition = None
        self._layouts = None
        self._engine = None
        self.verbose = mf.verbose
        self.stdout = mf.stdout
        self.nmo = mf.mo_energy.size
        self.nocc = mf.nocc()
        self.converged = False
        self.t1 = None
        self.t2 = None
        self._eris = None

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info('******** %s ********', self.__class__)
        log.info('nocc = %d, nmo = %d', self.nocc, self.nmo)
        log.info('max_cycle = %d', self.max_cycle)
        log.info('conv_tol = %g', self.conv_tol)
        log.info('solver = %s', self.solver)
        if self.solver == 'diis':
            log.info('diis_space = %d', self.diis_space)
        return self

    def ao2mo(self):
        if self._eris is None:
            self._eris = self._scf.ao2mo()
            self._partition = spin_partition(self._scf, self._eris)
            charge = {l: 0 for l in self._partition.labels}
            self._layouts = (blocks.Layout(self._partition, [('v',1), ('o',1)], charge),
                             blocks.Layout(self._partition, [('v',2), ('o',2)], charge))
        return self._eris

    def init_amps(self, eris=None):
        '''Zero amplitudes.  The first Jacobi step gives the MP2-like guess.'''
        nocc = self.nocc
        nvir = self.nmo - nocc
        t1 = numpy.zeros((nocc,nvir), dtype=numpy.complex128)
        t2 = numpy.zeros((nocc,nocc,nvir,nvir), dtype=numpy.complex128)
        return 0, t1, t2

    def kernel(self, t1=None, t2=None, eris=None):
        self.dump_flags()
        if eris is None:
            eris = self.ao2mo()
        if self.solver == 'newton':
            solver = kernel_newton
        elif self.solver == 'diis':
            solver = kernel
        else:
            raise ValueError(f'Unknown solver {self.solver}')
        self.converged, self.t1, self.t2 = solver(
            self, eris, t1, t2, max_cycle=self.max_cycle, tol=self.conv_tol,
            verbose=self.verbose, callback=self.callback)
        if self.converged:
            logger.note(self, 'Lindblad CCSD converged, <<I|K|rho>> = %s',
                        self.energy(self.t1, self.t2, eris))
        else:
            logger.warn(self, 'Lindblad CCSD not converged')
        return self.t1, self.t2

    update_amps = update_amps
    get_residual = get_residual
    get_diag = get_diag
    energy = energy
    make_rdm1 = make_rdm1
    make_rdm2 = make_rdm2

    def _init_vector(self, t1, t2, eris):
        if t1 is None and t2 is None:
            t1, t2 = self.init_amps(eris)[1:]
        elif t2 is None:
            t2 = self.init_amps(eris)[2]
        return self.amplitudes_to_vector(t1, t2)

    def vector_size(self):
        self.ao2mo()
        return sum(l.size for l in self._layouts)

    def amplitudes_to_vector(self, t1, t2, out=None):
        '''Canonical components of the charge-neutral spin blocks'''
        self.ao2mo()
        l1, l2 = self._layouts
        return numpy.hstack((l1.pack_dense(t1.T), l2.pack_dense(t2.transpose(2,3,0,1))))

    def vector_to_amplitudes(self, vec, nmo=None, nocc=None):
        '''Dense spin-orbital t1[i,a], t2[i,j,a,b]'''
        self.ao2mo()
        nocc = self.nocc
        nvir = self.nmo - nocc
        l1, l2 = self._layouts
        t1 = l1.unpack_dense(vec[:l1.size], (nvir,nocc)).T
        t2 = l2.unpack_dense(vec[l1.size:], (nvir,nvir,nocc,nocc)).transpose(2,3,0,1)
        return t1, t2

    def greens_function(self, *args, **kwargs):
        from pyscf.lindblad import eom
        return eom.greens_function(self, *args, **kwargs)

    def eomea_method(self, response='S13'):
        from pyscf.lindblad import eom
        return eom.EOMEA(self, response)

CCSD = LindbladCCSD
