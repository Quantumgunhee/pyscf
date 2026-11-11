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
EOM-CC retarded Green's functions of Lindbladians

The retarded Green's function of the CC steady state is

    G_pq(z) = <<I| c_p (z - K)^{-1} (c_q^+ - i ct_q) |rho_CC>>
            = s_p^T (z - A)^{-1} b_q

where A is the similarity-transformed K in the charge +1 response space.
The sources c^+ and ct are creators of the mapped basis, so the response
space of rank 1 and 3 (S_{1,3} of Ref.) is the EA-EOM-CCSD space of 1p and
2p1h configurations, and S_{1,3,5} adds the 3p2h configurations.  The sink
<<I| c_p only has rank-1 components and no Lambda amplitudes are needed.

For a spin-sigma source, the response vectors are stored as the spin blocks
of the sector Q_sigma = 1, Q_sigma' = 0 (:mod:`pyscf.lindblad.blocks`).  The
sigma vectors are the tensor terms of :mod:`pyscf.lindblad.terms` with the
T1-dressed, Tucker-factorized integrals.

Ref: H.-E. Li, Z. Huang, L. Lin, arXiv:2611.05185, Sec. S3
'''

import os
import hashlib
import numpy
import scipy.sparse.linalg
from pyscf import lib
from pyscf.lib import logger
from pyscf.lindblad import ccsd
from pyscf.lindblad import blocks
from pyscf.lindblad import krylov
from pyscf import __config__

einsum = lib.einsum

_GROUPS = ([('v',1)], [('v',2), ('o',1)], [('v',3), ('o',2)])


def greens_b_vector(eom, orb, part='retarded'):
    '''exp(-T) O_q |rho_0>> for the source

        retarded : O_q = c_q^+ - i ct_q   ({a_q^+, rho})
        addition : O_q = c_q^+            (a_q^+ rho)
        removal  : O_q = -i ct_q          (rho a_q^+)

    It has rank-1 and rank-3 components only.
    '''
    mf = eom._cc._scf
    nso = mf.nso
    nocc = eom.nocc
    t1, t2 = eom._cc.t1, eom._cc.t2
    vinv = mf.mo_coeff_inv
    if part == 'retarded':
        u = vinv[:,orb] - 1j * vinv[:,nso+orb]
    elif part == 'addition':
        u = vinv[:,orb].copy()
    elif part == 'removal':
        u = -1j * vinv[:,nso+orb]
    else:
        raise ValueError(f'Unknown part {part}')
    uo, uv = u[:nocc], u[nocc:]
    # [b_i^+, T] = -sum_a t_ia b_a^+ - 1/2 sum_jab t_ijab b_a^+ b_b^+ b_j
    r1 = uv - uo.dot(t1)
    r2 = -einsum('i,ijab->jab', uo, t2)
    return eom.dense_to_vector(r1, r2, spin=eom.orbital_spin(orb))

def greens_e_vector(eom, orb, spin):
    '''Rank-1 components of <<I| c_p in the sector of spin'''
    mf = eom._cc._scf
    return eom.dense_to_vector(mf.mo_coeff[orb,eom.nocc:], spin=spin)

def greens_function(mycc, omega, orbs=None, eta=0., method='arnoldi', part='retarded',
                    response='S13', krylov_dim=None, conv_tol=None, checkpoint_dir=None,
                    eris=None):
    '''Retarded Green's function in the EOM response space S_{1,3} (EA-EOM-CCSD)
    or S_{1,3,5}.

    Args:
        mycc : :class:`ccsd.LindbladCCSD`
        omega : array
            Frequencies.  Complex values are allowed (Im >= 0), e.g. 1j*w_n
            gives the Matsubara Green's function of an equilibrium steady state.

    Kwargs:
        orbs : list of int
            Physical spin-orbitals, default the interacting orbitals.
        eta : float
            Broadening, z = omega + i eta.
        method : str
            'arnoldi' builds one shift-invariant Krylov space per source
            for all frequencies.  'gmres' solves every frequency separately.
        part : str
            'retarded' (default), or its 'addition' and 'removal' parts
            Gt^{R,>} and Gt^{R,<} (Eq. 16 of Ref.), from which
            G^>(w) = Gt^{R,>}(w) - Gt^{R,>}(w)^+ and
            G^<(w) = -Gt^{R,<}(w) + Gt^{R,<}(w)^+.
        response : str
            'S13' (1p and 2p1h) or 'S135' (1p, 2p1h and 3p2h).
        krylov_dim : int
            Maximal Krylov dimension of 'arnoldi'.
        conv_tol : float
            Tolerance of the largest relative residual |(z-A)x - b|/|b| on
            the frequencies (Arnoldi), or the GMRES tolerance.
        checkpoint_dir : str
            Keep the Krylov bases on disk in this directory and resume
            interrupted runs (see :func:`krylov.checkpointed_arnoldi_resolvent`).

    Returns:
        gf : (nomega, norb, norb) ndarray, gf[w,p,q] = G_pq(omega_w + i eta)
    '''
    myeom = EOMEA(mycc, response)
    if krylov_dim is not None:
        myeom.krylov_dim = krylov_dim
    if conv_tol is not None:
        myeom.conv_tol = conv_tol
    if checkpoint_dir is not None:
        myeom.checkpoint_dir = checkpoint_dir
    return myeom.greens_function(omega, orbs, eta, method, part, eris)

def eom_checkpoint_identity(eom, orb, part='retarded'):
    '''Hash of the inputs that define the response operator and its source,
    used to bind Krylov checkpoints to one problem'''
    cc = eom._cc
    mf = cc._scf
    m = mf.model
    digest = hashlib.sha256(b'pyscf-lindblad-eom-v1')
    for value in (m.h1, m.gamma_loss, m.gamma_gain, m.eri, m.imp_orbs,
                  mf.mo_energy, mf.mo_coeff, cc.t1, cc.t2):
        value = numpy.ascontiguousarray(value)
        digest.update(repr((value.shape, value.dtype.str)).encode())
        digest.update(value.view(numpy.uint8))
    digest.update(repr((eom.response, eom.dense, int(orb), part)).encode())
    return digest.hexdigest()


class EOMEA(lib.StreamObject):
    '''EOM response of the Lindblad CC steady state

    Attributes:
        response : str
            'S13' (1p, 2p1h) or 'S135' (1p, 2p1h, 3p2h).
        dense : bool
            Use dense four-index integrals instead of the Tucker form
            (for tests).
        krylov_dim : int
            Maximal Arnoldi dimension.
        krylov_min_dim, krylov_check : int
            Residuals are checked every krylov_check vectors beyond krylov_min_dim.
        conv_tol : float
            Tolerance of the largest relative Arnoldi residual over the
            frequencies (or the GMRES tolerance).
        checkpoint_dir : str or None
            Directory of disk-backed, resumable Krylov bases.  One
            subdirectory per source orbital and part.
        checkpoint_interval : int
            Krylov dimensions between checkpoints.
        max_new_steps : int or None
            Stop a checkpointed run after this many new Arnoldi steps.
    '''

    krylov_dim = getattr(__config__, 'lindblad_eom_krylov_dim', 256)
    krylov_min_dim = getattr(__config__, 'lindblad_eom_krylov_min_dim', 16)
    krylov_check = getattr(__config__, 'lindblad_eom_krylov_check', 8)
    conv_tol = getattr(__config__, 'lindblad_eom_conv_tol', 1e-8)
    max_cycle = getattr(__config__, 'lindblad_eom_max_cycle', 500)
    checkpoint_dir = None
    checkpoint_interval = getattr(__config__, 'lindblad_eom_checkpoint_interval', 16)
    max_new_steps = None

    _keys = {'krylov_dim', 'krylov_min_dim', 'krylov_check', 'conv_tol', 'max_cycle',
             'checkpoint_dir', 'checkpoint_interval', 'max_new_steps',
             'response', 'dense'}

    def __init__(self, cc, response='S13', dense=False):
        if response not in ('S13', 'S135'):
            raise ValueError(f'Unknown response space {response}')
        self._cc = cc
        self.verbose = cc.verbose
        self.stdout = cc.stdout
        self.nocc = cc.nocc
        self.nmo = cc.nmo
        self.response = response
        self.dense = dense
        cc.ao2mo()
        self._partition = cc._partition
        self._layouts = {}

    get_b_vector = greens_b_vector
    get_e_vector = greens_e_vector

    def orbital_spin(self, orb):
        '''Spin label of a physical spin-orbital'''
        model = self._cc._scf.model
        if self._cc._scf.mo_spin is None:
            return 0
        return int(model.orbspin[orb])

    def layouts(self, spin):
        '''Layouts of r1(a), r2(a,b,i) and r3(a,b,c,i,j) in the sector
        Q_spin = 1, Q_spin' = 0'''
        if spin not in self._layouts:
            charge = {l: int(l == spin) for l in self._partition.labels}
            nrank = 2 if self.response == 'S13' else 3
            self._layouts[spin] = [blocks.Layout(self._partition, g, charge)
                                   for g in _GROUPS[:nrank]]
        return self._layouts[spin]

    def vector_size(self, spin=0):
        return sum(l.size for l in self.layouts(spin))

    def _split(self, vector, spin):
        out = []
        p0 = 0
        for l in self.layouts(spin):
            out.append(vector[p0:p0+l.size])
            p0 += l.size
        return out

    def dense_to_vector(self, r1, r2=None, r3=None, spin=0):
        '''Pack dense r1[a], r2[j,a,b], r3[i,j,a,b,c]'''
        dense = [r1,
                 None if r2 is None else r2.transpose(1,2,0),
                 None if r3 is None else r3.transpose(2,3,4,0,1)]
        return numpy.hstack([numpy.zeros(l.size, dtype=numpy.complex128) if d is None
                             else l.pack_dense(d)
                             for l, d in zip(self.layouts(spin), dense)])

    def vector_to_dense(self, vector, spin=0):
        '''Dense r1[a], r2[j,a,b] (and r3[i,j,a,b,c])'''
        nocc = self.nocc
        nvir = self.nmo - nocc
        shapes = ((nvir,), (nvir,nvir,nocc), (nvir,nvir,nvir,nocc,nocc))
        r = [l.unpack_dense(v, shape) for l, v, shape in
             zip(self.layouts(spin), self._split(vector, spin), shapes)]
        r[1] = r[1].transpose(2,0,1)
        if len(r) == 3:
            r[2] = r[2].transpose(3,4,0,1,2)
        return r

    def make_imds(self, eris=None):
        '''Block engine with the T1-dressed integrals and T2'''
        cc = self._cc
        if eris is None:
            eris = cc.ao2mo()
        h1, x, y, fock = ccsd.dress(eris, cc.t1)
        l1, l2 = cc._layouts
        t2 = l2.unpack(l2.pack_dense(cc.t2.transpose(2,3,0,1)))
        if self.dense:
            engine = blocks.Engine(self._partition, fock, self.nocc,
                                   eri=eris.get_eri(x, y), t2=t2)
        else:
            engine = blocks.Engine(self._partition, fock, self.nocc,
                                   tucker=(eris.core, x, y), t2=t2)
        return engine

    def matvec(self, vector, imds=None, spin=0):
        if imds is None: imds = self.make_imds()
        names = ('r1', 'r2', 'r3')
        layouts = self.layouts(spin)
        amps = {n: l.unpack(v) for n, l, v in
                zip(names, layouts, self._split(vector, spin))}
        tables = ('EOM_SIGMA1', 'EOM_SIGMA2', 'EOM_SIGMA3')
        return numpy.hstack([l.pack(imds.evaluate(t, amps))
                             for l, t in zip(layouts, tables)])

    def get_diag(self, imds=None, spin=0):
        if imds is None: imds = self.make_imds()
        nocc = self.nocc
        e = imds.fock.diagonal()
        return numpy.hstack([l.diag(e[:nocc], e[nocc:]) for l in self.layouts(spin)])

    def _setup(self, orbs, eris):
        if orbs is None:
            orbs = self._cc._scf.model.imp_orbs
        imds = self.make_imds(eris)
        spins = set(self.orbital_spin(q) for q in orbs)
        e_vectors = {s: numpy.array([self.get_e_vector(p, s) for p in orbs]) for s in spins}
        return orbs, imds, e_vectors

    def krylov(self, orb, shifts, part='retarded', orbs=None, imds=None):
        '''Arnoldi projection of the source of orbital orb, converged on the
        shifts.  The sink projections of orbs are stored, so the result
        gives G[z,p,orb] at any z through its transfer method.

        Returns:
            :class:`krylov.ArnoldiResolvent`
        '''
        log = logger.new_logger(self)
        if orbs is None:
            orbs = self._cc._scf.model.imp_orbs
        if imds is None:
            imds = self.make_imds()
        spin = self.orbital_spin(orb)
        sinks = numpy.array([self.get_e_vector(p, spin) for p in orbs])
        b = self.get_b_vector(orb, part)
        def matvec(x):
            return self.matvec(x, imds, spin)
        shifts = numpy.atleast_1d(shifts)
        if self.checkpoint_dir is None:
            proj = krylov.arnoldi_resolvent(
                matvec, b, shifts, self.krylov_dim, self.conv_tol, sinks,
                self.krylov_min_dim, self.krylov_check)
        else:
            directory = os.path.join(self.checkpoint_dir,
                                     f'{self.response}_{part}_orb{orb}')
            size = min(self.krylov_dim, b.size)
            krylov.require_resources(
                required_disk_bytes=0 if os.path.exists(directory)
                else krylov.basis_bytes(b.size, size), directory=self.checkpoint_dir)
            checks = range(self.checkpoint_interval, size+1, self.checkpoint_interval)
            proj = krylov.checkpointed_arnoldi_resolvent(
                matvec, b, sinks, shifts, directory, size, self.conv_tol, checks,
                max_new_steps=self.max_new_steps,
                provenance=eom_checkpoint_identity(self, orb, part))
        log.debug('Krylov space of orbital %d (%s): dim %d, residual %.3g',
                  orb, part, proj.dimension, proj.check_residuals[-1])
        if not proj.converged:
            log.warn('Arnoldi Green function for orbital %d not converged within '
                     'krylov_dim = %d (relative residual %.3g)',
                     orb, self.krylov_dim, proj.check_residuals[-1])
        return proj

    def greens_function(self, omega, orbs=None, eta=0., method='arnoldi',
                        part='retarded', eris=None):
        '''Green\'s function G[w,p,q] at z = omega + i eta.  See :func:`greens_function`'''
        log = logger.new_logger(self)
        cput0 = (logger.process_clock(), logger.perf_counter())
        orbs, imds, e_vectors = self._setup(orbs, eris)
        zs = numpy.atleast_1d(numpy.asarray(omega) + 1j*eta)
        gf = numpy.zeros((zs.size, len(orbs), len(orbs)), dtype=numpy.complex128)
        for iq, q in enumerate(orbs):
            if method == 'arnoldi':
                proj = self.krylov(q, zs, part, orbs, imds)
                gf[:,:,iq] = proj.transfer(zs)
            elif method == 'gmres':
                spin = self.orbital_spin(q)
                def matvec(x):
                    return self.matvec(x, imds, spin)
                b = self.get_b_vector(q, part)
                diag = self.get_diag(imds, spin)
                size = b.size
                for iz, z in enumerate(zs):
                    a = scipy.sparse.linalg.LinearOperator(
                        (size, size), lambda x: z*x - matvec(x), dtype=numpy.complex128)
                    m = scipy.sparse.linalg.LinearOperator(
                        (size, size), lambda x: x / (z - diag), dtype=numpy.complex128)
                    x, info = scipy.sparse.linalg.gmres(
                        a, b, M=m, rtol=self.conv_tol, restart=min(size, 100),
                        maxiter=self.max_cycle)
                    if info != 0:
                        log.warn('GMRES not converged at z = %s', z)
                    gf[iz,:,iq] = e_vectors[spin].dot(x)
            else:
                raise ValueError(f'Unknown method {method}')
        log.timer('EOM-CCSD Green function', *cput0)
        return gf

    def greens_function_time(self, t, orbs=None, part='retarded', check_omega=None,
                             check_eta=None, eris=None):
        '''Green\'s function G[t,p,q] = -i s_p^T exp(-i A t) b_q for t >= 0.

        The Krylov space is converged for the resolvent at
        check_omega + i check_eta, by default 121 frequencies in [-15, 15]
        and check_eta = 2/max(t).  The residual of the time propagator is
        available from :meth:`krylov` (relative_time_residuals).
        '''
        cput0 = (logger.process_clock(), logger.perf_counter())
        orbs, imds, e_vectors = self._setup(orbs, eris)
        t = numpy.asarray(t, dtype=float)
        if check_omega is None:
            check_omega = numpy.linspace(-15., 15., 121)
        if check_eta is None:
            check_eta = 2. / max(t.max(), 1e-3)
        zs = numpy.asarray(check_omega) + 1j*check_eta
        order = numpy.argsort(t)
        gf = numpy.zeros((t.size, len(orbs), len(orbs)), dtype=numpy.complex128)
        for iq, q in enumerate(orbs):
            proj = self.krylov(q, zs, part, orbs, imds)
            gf[order,:,iq] = -1j * proj.time_transfer(t[order])
        logger.timer(self, 'EOM-CCSD Green function', *cput0)
        return gf
