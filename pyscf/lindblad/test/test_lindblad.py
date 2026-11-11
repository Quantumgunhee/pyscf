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

import os
import tempfile
import unittest
import itertools
from functools import reduce
import numpy
import scipy.linalg
from pyscf import lib
from pyscf import lindblad
from pyscf.lindblad import model, hf, ccsd, eom, fci, ccsd_slow, eom_slow, blocks, modes, krylov
from pyscf.fci import cistring


def brute_force_liouvillian(m):
    '''Dense Liouvillian on vec(rho) (row major) and the Jordan-Wigner a_p'''
    nso = m.nso
    dim = 2**nso
    z = numpy.diag([1., -1.])
    a1 = numpy.array([[0., 1.], [0., 0.]])
    a = [reduce(numpy.kron, [z]*p + [a1] + [numpy.eye(2)]*(nso-p-1)) for p in range(nso)]
    ad = [x.T for x in a]
    h = sum(m.h1[p,q] * ad[p].dot(a[q]) for p in range(nso) for q in range(nso))
    imp = m.imp_orbs
    for i, p in enumerate(imp):
        for j, q in enumerate(imp):
            for k, r in enumerate(imp):
                for l, s in enumerate(imp):
                    if m.eri[i,j,k,l] != 0:
                        h = h + .25 * m.eri[i,j,k,l] * reduce(numpy.dot, (ad[p], ad[q], a[s], a[r]))
    lmul = lambda x: numpy.kron(x, numpy.eye(dim))
    rmul = lambda x: numpy.kron(numpy.eye(dim), x.T)
    liou = -1j * (lmul(h) - rmul(h))
    for k in range(nso):
        for l in range(nso):
            if m.gamma_loss[k,l] != 0:
                liou += m.gamma_loss[k,l] * (2*lmul(a[l]).dot(rmul(ad[k]))
                                             - lmul(ad[k].dot(a[l])) - rmul(ad[k].dot(a[l])))
            if m.gamma_gain[k,l] != 0:
                liou += m.gamma_gain[k,l] * (2*lmul(ad[k]).dot(rmul(a[l]))
                                             - lmul(a[l].dot(ad[k])) - rmul(a[l].dot(ad[k])))
    return liou, a, ad

def brute_force_steady_state(m):
    liou, a, ad = brute_force_liouvillian(m)
    dim = a[0].shape[0]
    w, v = numpy.linalg.eig(liou)
    rho = v[:,numpy.argmin(abs(w))].reshape(dim, dim)
    rho /= numpy.trace(rho)
    return liou, a, ad, rho

def brute_force_gf(liou, a, ad, rho, omega, eta, p, q):
    '''G^R_pq(z) = <<I| a_p (z - i L_odd)^{-1} {a_q^+, rho}>>'''
    nso = len(a)
    dim = 2**nso
    num = sum(ad[x].dot(a[x]) for x in range(nso))
    parity = numpy.diag((-1.)**numpy.round(numpy.diag(num)))
    lmul = lambda x: numpy.kron(x, numpy.eye(dim))
    liou_odd = lmul(parity).dot(liou).dot(lmul(parity))
    src = (ad[q].dot(rho) + rho.dot(ad[q])).ravel()
    sink = lmul(a[p]).T.dot(numpy.eye(dim).ravel())
    return numpy.array([sink.dot(numpy.linalg.solve((w+1j*eta)*numpy.eye(dim**2) - 1j*liou_odd, src))
                        for w in omega])

def quick_start_model(U=1.2):
    e = numpy.array([[-0.6, 0.28, 0.28], [0.28, -1.2, 0.0], [0.28, 0.0, 1.2]])
    return model.from_spatial(e, numpy.diag([0.0, 0.06, 0.48]),
                              numpy.diag([0.0, 0.48, 0.06]), U=U, verbose=0)

def two_site_model():
    '''Small spin-mixing model with a general complex interaction'''
    rng = numpy.random.default_rng(3)
    nso = 4
    h1 = rng.normal(size=(nso,nso)) + 1j*rng.normal(size=(nso,nso))
    h1 = h1 + h1.conj().T
    x = rng.normal(size=(nso,2)) + 1j*rng.normal(size=(nso,2))
    gl = x.dot(x.conj().T) * .2
    x = rng.normal(size=(nso,2)) + 1j*rng.normal(size=(nso,2))
    gg = x.dot(x.conj().T) * .2
    imp = [0, 1, 2]
    v = rng.normal(size=(3,)*4) + 1j*rng.normal(size=(3,)*4)
    v = v + v.transpose(2,3,0,1).conj()
    v = v - v.transpose(1,0,2,3)
    v = v - v.transpose(0,1,3,2)
    return model.LindbladModel(h1, gl, gg, v*.1, imp, verbose=0)

def degenerate_model(U=1.):
    '''Impurity coupled to two identical pairs of pseudomodes: exactly
    degenerate normal modes'''
    e = numpy.zeros((5, 5))
    e[0,0] = -.2
    for k in (1, 3):
        e[k,k], e[k+1,k+1] = -.7, .9
        e[0,k] = e[k,0] = e[0,k+1] = e[k+1,0] = .3
    gl = numpy.diag([0, .1, .4, .1, .4])
    gg = numpy.diag([0, .4, .1, .4, .1])
    return model.from_spatial(e, gl, gg, U=U, verbose=0)

def apply_string(ci, ops, nmo, n):
    '''Apply ops = [(dagger, p), ...], right to left, to ci with n particles'''
    for dagger, p in reversed(ops):
        if dagger:
            ci = fci._cre(ci, nmo, (n, 0), p)
            n += 1
        else:
            ci = fci._des(ci, nmo, (n, 0), p)
            n -= 1
    return ci

class EOMOracle:
    '''Exact P_S [exp(-T) K exp(T), X] |Phi_0> in the mapped determinant space'''
    def __init__(self, mycc):
        self.cc = mycc
        self.fci = fci.LindbladFCI(mycc._scf)
        self.nmo, self.nocc = mycc.nmo, mycc.nocc

    def basis(self, rank3):
        o, v = self.nocc, self.nmo - self.nocc
        b = [[(1, o+a)] for a in range(v)]
        b += [[(1, o+a), (1, o+c), (0, j)] for j in range(o)
              for a, c in zip(*numpy.tril_indices(v, -1))]
        if rank3:
            for i, j in zip(*numpy.tril_indices(o, -1)):
                for c, bb, a in itertools.combinations(range(v), 3):
                    b.append([(1, o+a), (1, o+bb), (1, o+c), (0, j), (0, i)])
        return b

    def exp_t(self, ci, n, sign=1):
        o = self.nocc
        t1, t2 = self.cc.t1, self.cc.t2
        out = term = ci
        for k in range(1, 2*o+2):
            new = 0
            for i, a in zip(*numpy.nonzero(t1)):
                new = new + t1[i,a] * apply_string(term, [(1, o+a), (0, i)], self.nmo, n)
            for i, j, a, b in zip(*numpy.nonzero(t2)):
                new = new + .25 * t2[i,j,a,b] * apply_string(
                    term, [(1, o+a), (1, o+b), (0, j), (0, i)], self.nmo, n)
            term = sign * new / k
            out = out + term
        return out

    def hbar(self, ci, n):
        return self.exp_t(self.fci.contract(self.exp_t(ci, n), (n, 0)), n, -1)

    def matvec(self, vec, rank3=False):
        nmo, nocc = self.nmo, self.nocc
        basis = self.basis(rank3)
        phi0 = numpy.zeros((cistring.num_strings(nmo, nocc), 1), dtype=numpy.complex128)
        phi0[0] = 1
        xphi = sum(c * apply_string(phi0, ops, nmo, nocc) for c, ops in zip(vec, basis))
        z = self.hbar(xphi, nocc+1)
        hphi = self.hbar(phi0, nocc)
        z = z - sum(c * apply_string(hphi, ops, nmo, nocc) for c, ops in zip(vec, basis))
        return numpy.array([apply_string(z, [(1-d, p) for d, p in reversed(ops)],
                                         nmo, nocc+1)[0,0] for ops in basis])

def setUpModule():
    global m_qs, mf_qs, cc_qs
    m_qs = quick_start_model()
    mf_qs = hf.LindbladHF(m_qs).run()
    cc_qs = ccsd.LindbladCCSD(mf_qs).run(conv_tol=1e-11)

def tearDownModule():
    global m_qs, mf_qs, cc_qs
    del m_qs, mf_qs, cc_qs


class KnownValues(unittest.TestCase):
    def test_mapped_hamiltonian(self):
        eris = mf_qs.ao2mo()
        nocc = eris.nocc
        # trace preservation <<I|K = 0
        self.assertAlmostEqual(abs(eris.e_ref), 0, 12)
        self.assertAlmostEqual(abs(eris.fock[:nocc,nocc:]).max(), 0, 12)
        self.assertAlmostEqual(abs(eris.to_dense().oovv).max(), 0, 12)
        # self-consistency: diagonal Fock in the normal-mode basis
        fock = eris.fock
        self.assertAlmostEqual(abs(fock - numpy.diag(fock.diagonal())).max(), 0, 8)
        self.assertAlmostEqual(abs(fock.diagonal() - mf_qs.mo_energy).max(), 0, 8)
        # Tr(rho) = 1 for any T
        nvir = mf_qs.mo_energy.size - nocc
        rng = numpy.random.default_rng(1)
        t1 = rng.normal(size=(nocc,nvir)) + 0j
        t2 = rng.normal(size=(nocc,nocc,nvir,nvir)) + 0j
        t2 = t2 - t2.transpose(1,0,2,3)
        t2 = t2 - t2.transpose(0,1,3,2)
        self.assertAlmostEqual(abs(cc_qs.energy(t1, t2, eris)), 0, 10)

    def test_hf_lyapunov(self):
        m = m_qs
        dm = mf_qs.rdm1
        a = -1j*mf_qs.fock - m.gamma_loss - m.gamma_gain
        res = a.dot(dm) + dm.dot(a.conj().T) + 2*m.gamma_gain
        self.assertAlmostEqual(abs(res).max(), 0, 9)
        self.assertAlmostEqual(abs(mf_qs.fock - m.h1 - hf.get_veff(m, dm)).max(), 0, 9)

    def test_ccsd_c3l_reference(self):
        # Reference: C3L quick start (github.com/haoen2021/C3Lindblad)
        ref = numpy.array([
            -2.58745631e-01-0.00049993j, -3.55388476e-01-0.00223329j,
            -5.84684781e-01-0.02395327j, -1.26194380e+00-0.46263225j,
            0.0-0.44363433j, 1.26194380e+00-0.46263225j,
            5.84684781e-01-0.02395327j, 3.55388476e-01-0.00223329j,
            2.58745631e-01-0.00049993j])
        omega = numpy.linspace(-4, 4, 9)
        gf = cc_qs.greens_function(omega, orbs=[0], conv_tol=1e-10)[:,0,0]
        self.assertAlmostEqual(abs(gf - ref).max(), 0, 7)
        gf1 = cc_qs.greens_function(omega, orbs=[0], method='gmres', conv_tol=1e-10)[:,0,0]
        self.assertAlmostEqual(abs(gf1 - gf).max(), 0, 7)

    def test_noninteracting(self):
        m = quick_start_model(U=0)
        mf = hf.LindbladHF(m).run()
        mycc = ccsd.LindbladCCSD(mf).run()
        self.assertAlmostEqual(abs(mycc.t1).max(), 0, 12)
        self.assertAlmostEqual(abs(mycc.t2).max(), 0, 12)
        self.assertAlmostEqual(abs(mycc.make_rdm1() - mf.rdm1).max(), 0, 12)
        omega = numpy.linspace(-2, 2, 5)
        eta = .1
        orbs = [0, 1, 3]
        gf = mycc.greens_function(omega, orbs=orbs, eta=eta, conv_tol=1e-10)
        a = m.h1 - 1j*(m.gamma_loss + m.gamma_gain)
        for iw, w in enumerate(omega):
            g0 = numpy.linalg.inv((w+1j*eta)*numpy.eye(m.nso) - a)
            self.assertAlmostEqual(abs(gf[iw] - g0[numpy.ix_(orbs,orbs)]).max(), 0, 8)

    def test_fci_brute_force(self):
        m = two_site_model()
        mf = hf.LindbladHF(m).run()
        liou, a, ad, rho = brute_force_steady_state(m)
        nso = m.nso
        dm_ref = numpy.einsum('qpji,ij->pq', numpy.array(
            [[ad[q].dot(a[p]) for p in range(nso)] for q in range(nso)]), rho)
        myfci = fci.LindbladFCI(mf)
        myfci.kernel()
        self.assertAlmostEqual(abs(myfci.make_rdm1() - dm_ref).max(), 0, 8)
        omega = numpy.array([-1.1, 0.3])
        eta = .05
        gf = myfci.greens_function(omega, orbs=[0, 2], eta=eta)
        ref = brute_force_gf(liou, a, ad, rho, omega, eta, 2, 0)
        self.assertAlmostEqual(abs(gf[:,1,0] - ref).max(), 0, 8)

    def test_ccsd_vs_fci(self):
        m = two_site_model()
        mf = hf.LindbladHF(m).run()
        mycc = ccsd.LindbladCCSD(mf).run(conv_tol=1e-11)
        myfci = fci.LindbladFCI(mf)
        myfci.kernel()
        dm_fci = myfci.make_rdm1()
        dm_cc = mycc.make_rdm1()
        self.assertAlmostEqual(numpy.trace(dm_cc).imag, 0, 9)
        self.assertLess(abs(dm_cc - dm_fci).max(), abs(mf.rdm1 - dm_fci).max())
        self.assertAlmostEqual(abs(dm_cc - dm_fci).max(), 0, 2)

    def test_rdm(self):
        # Compare with exp(T)|Phi_0> constructed in the determinant space
        m = two_site_model()
        mf = hf.LindbladHF(m).run()
        mycc = ccsd.LindbladCCSD(mf).run(conv_tol=1e-11)
        t1, t2 = mycc.t1, mycc.t2
        nmo, nocc = mycc.nmo, mycc.nocc
        nvir = nmo - nocc
        na = cistring.num_strings(nmo, nocc)
        def excite(ci, cre, des):
            # cre[0]^+ cre[1]^+ ... des[1] des[0] |ci>
            n = nocc
            for p in des:
                ci = fci._des(ci, nmo, (n, 0), p)
                n -= 1
            for p in cre[::-1]:
                ci = fci._cre(ci, nmo, (n, 0), p)
                n += 1
            return ci
        def apply_t(ci):
            out = 0
            for i in range(nocc):
                for a in range(nvir):
                    out = out + t1[i,a] * excite(ci, [nocc+a], [i])
            for i in range(nocc):
                for j in range(nocc):
                    for a in range(nvir):
                        for b in range(nvir):
                            if abs(t2[i,j,a,b]) > 0:
                                out = out + .25*t2[i,j,a,b] * excite(ci, [nocc+a, nocc+b], [i, j])
            return out
        ci = numpy.zeros((na, 1), dtype=numpy.complex128)
        ci[0] = 1
        term = ci
        for k in range(1, 2*nocc+1):
            term = apply_t(term) / k
            ci = ci + term
        nso = m.nso
        vinv = mf.mo_coeff_inv
        v = mf.mo_coeff
        def physical(ci, orb, dagger, n):
            # a_p^+ = C^#_p = sum_k b_k^+ V^{-1}[k,p],  a_p = C_p = sum_k V[p,k] b_k
            out = 0
            for k in range(nmo):
                if dagger:
                    out = out + vinv[k,orb] * fci._cre(ci, nmo, (n, 0), k)
                else:
                    out = out + v[orb,k] * fci._des(ci, nmo, (n, 0), k)
            return out
        dm1 = numpy.empty((nso, nso), dtype=numpy.complex128)
        for p in range(nso):
            c1 = physical(ci, p, False, nocc)
            for q in range(nso):
                dm1[p,q] = physical(c1, q, True, nocc-1)[0,0]
        self.assertAlmostEqual(abs(mycc.make_rdm1() - dm1).max(), 0, 10)
        orbs = [0, 2, 3]
        dm2 = numpy.empty((3,)*4, dtype=numpy.complex128)
        for i, r in enumerate(orbs):
            c1 = physical(ci, r, False, nocc)
            for j, s in enumerate(orbs):
                c2 = physical(c1, s, False, nocc-1)
                for k, q in enumerate(orbs):
                    c3 = physical(c2, q, True, nocc-2)
                    for l, p in enumerate(orbs):
                        dm2[l,k,i,j] = physical(c3, p, True, nocc-1)[0,0]
        self.assertAlmostEqual(abs(mycc.make_rdm2(orbs=orbs) - dm2).max(), 0, 10)

    def test_factorized_vs_dense(self):
        for m in (m_qs, two_site_model()):
            mf = hf.LindbladHF(m).run()
            cc1 = ccsd.LindbladCCSD(mf)
            cc2 = ccsd_slow.LindbladCCSD(mf)
            eris = cc1.ao2mo()
            eris_dense = cc2.ao2mo()
            rng = numpy.random.default_rng(5)
            size = cc1.vector_size()
            t1, t2 = cc1.vector_to_amplitudes(
                (rng.normal(size=size) + 1j*rng.normal(size=size)) * .1)
            a1, a2 = cc1.update_amps(t1, t2, eris)
            b1, b2 = cc2.update_amps(t1, t2, eris_dense)
            self.assertAlmostEqual(abs(a1 - b1).max(), 0, 12)
            self.assertAlmostEqual(abs(a2 - b2).max(), 0, 12)

            cc1.t1, cc1.t2 = t1, t2
            cc2.t1, cc2.t2 = t1, t2
            eom1 = eom.EOMEA(cc1)
            eom2 = eom_slow.EOMEA(cc2)
            imds1 = eom1.make_imds(eris)
            imds2 = eom2.make_imds(eris_dense)
            for spin in self.spins(mf):
                size = eom1.vector_size(spin)
                vec = rng.normal(size=size) + 1j*rng.normal(size=size)
                r1, r2 = eom1.vector_to_dense(vec, spin)
                ref = eom2.vector_to_amplitudes(eom2.matvec(eom2.amplitudes_to_vector(r1, r2), imds2))
                out = eom1.vector_to_dense(eom1.matvec(vec, imds1, spin), spin)
                self.assertAlmostEqual(abs(out[0] - ref[0]).max(), 0, 11)
                self.assertAlmostEqual(abs(out[1] - ref[1]).max(), 0, 11)

    def spins(self, mf):
        return (0,) if mf.mo_spin is None else (0, 1)

    def test_spin_blocks(self):
        # Dimensions of the charge sectors, Eq. (S20) of Ref. and C3L's S135 space
        mycc = cc_qs
        n = 3
        self.assertEqual(mycc.vector_size(), 2*n**2 + n**4 + 2*(n*(n-1)//2)**2)
        n = 6
        m = model.from_spatial(numpy.eye(n), numpy.eye(n)*.1, numpy.eye(n)*.2, U=1.)
        m.h1[0,1] = m.h1[1,0] = m.h1[n,n+1] = m.h1[n+1,n] = .3
        mf = hf.LindbladHF(m).run()
        myeom = eom.EOMEA(ccsd.LindbladCCSD(mf), 'S135')
        self.assertEqual(myeom.vector_size(0), 5202)
        self.assertEqual(myeom.vector_size(1), 5202)

    def test_axpy_kernel(self):
        rng = numpy.random.default_rng(2)
        src = rng.normal(size=(4,5,6,3,2)) + 1j*rng.normal(size=(4,5,6,3,2))
        acc = rng.normal(size=(5,4,2,6,3)) + 1j*rng.normal(size=(5,4,2,6,3))
        view = src.transpose(1,0,4,2,3)
        ref = acc + (.3-.2j) * view
        self.assertAlmostEqual(abs(blocks.axpy_strided(acc, view, .3-.2j) - ref).max(), 0, 13)

    def test_diis_solver(self):
        mycc = ccsd.LindbladCCSD(mf_qs)
        mycc.solver = 'diis'
        mycc.conv_tol = 1e-11
        mycc.kernel()
        self.assertTrue(mycc.converged)
        self.assertAlmostEqual(abs(mycc.t2 - cc_qs.t2).max(), 0, 9)

    def test_eom_oracle(self):
        m = two_site_model()
        mf = hf.LindbladHF(m).run()
        mycc = ccsd.LindbladCCSD(mf).run(conv_tol=1e-12)
        oracle = EOMOracle(mycc)
        nocc, nvir = mycc.nocc, mycc.nmo - mycc.nocc
        oo = numpy.tril_indices(nocc, -1)
        vv = numpy.tril_indices(nvir, -1)
        vvv = numpy.array([x[::-1] for x in itertools.combinations(range(nvir), 3)])
        def to_oracle(r):
            vec = [r[0], r[1][:,vv[0],vv[1]].ravel()]
            if len(r) == 3:
                vec.append(r[2][oo[0][:,None],oo[1][:,None],vvv[:,0],vvv[:,1],vvv[:,2]].ravel())
            return numpy.hstack(vec)
        rng = numpy.random.default_rng(3)
        for response, dense in (('S13', False), ('S135', False), ('S135', True)):
            myeom = eom.EOMEA(mycc, response, dense)
            imds = myeom.make_imds()
            for _ in range(2):
                size = myeom.vector_size()
                vec = rng.normal(size=size) + 1j*rng.normal(size=size)
                ref = oracle.matvec(to_oracle(myeom.vector_to_dense(vec)), response == 'S135')
                out = to_oracle(myeom.vector_to_dense(myeom.matvec(vec, imds)))
                self.assertAlmostEqual(abs(out - ref).max(), 0, 11)

    def test_eom_oracle_spin_blocks(self):
        # Spin-conserving model: the exact action stays in the sector
        e = numpy.array([[-.4, .3], [.3, .5]])
        m = model.from_spatial(e, numpy.diag([0, .5]), numpy.diag([0, .3]), U=1.5)
        mf = hf.LindbladHF(m).run()
        mycc = ccsd.LindbladCCSD(mf).run(conv_tol=1e-12)
        oracle = EOMOracle(mycc)
        nocc, nvir = mycc.nocc, mycc.nmo - mycc.nocc
        oo = numpy.tril_indices(nocc, -1)
        vv = numpy.tril_indices(nvir, -1)
        vvv = numpy.array([x[::-1] for x in itertools.combinations(range(nvir), 3)])
        def to_oracle(r):
            return numpy.hstack([r[0], r[1][:,vv[0],vv[1]].ravel(),
                                 r[2][oo[0][:,None],oo[1][:,None],vvv[:,0],vvv[:,1],vvv[:,2]].ravel()])
        rng = numpy.random.default_rng(4)
        myeom = eom.EOMEA(mycc, 'S135')
        imds = myeom.make_imds()
        for spin in (0, 1):
            size = myeom.vector_size(spin)
            vec = rng.normal(size=size) + 1j*rng.normal(size=size)
            ref = oracle.matvec(to_oracle(myeom.vector_to_dense(vec, spin)), True)
            out = to_oracle(myeom.vector_to_dense(myeom.matvec(vec, imds, spin), spin))
            self.assertAlmostEqual(abs(out - ref).max(), 0, 11)

    def test_s135_c3l_reference(self):
        # Reference: C3L FullS135ResponseOperator for the quick start model
        ref = numpy.array([
            -2.5874595036e-01-0.0005047536j, -3.5535493838e-01-0.0022384212j,
            -5.8466637456e-01-0.0239983561j, -1.2688027627e+00-0.464149501j,
            0.0-0.4507175471j, 1.2688027627e+00-0.464149501j,
            5.8466637456e-01-0.0239983561j, 3.5535493838e-01-0.0022384212j,
            2.5874595036e-01-0.0005047536j])
        omega = numpy.linspace(-4, 4, 9)
        gf = cc_qs.greens_function(omega, orbs=[0], response='S135', conv_tol=1e-11)[:,0,0]
        self.assertAlmostEqual(abs(gf - ref).max(), 0, 8)

    def test_gf_parts(self):
        omega = numpy.linspace(-3, 3, 7)
        gr = cc_qs.greens_function(omega, orbs=[0, 1], eta=.1, conv_tol=1e-10)
        ga = cc_qs.greens_function(omega, orbs=[0, 1], eta=.1, part='addition', conv_tol=1e-10)
        gl = cc_qs.greens_function(omega, orbs=[0, 1], eta=.1, part='removal', conv_tol=1e-10)
        self.assertAlmostEqual(abs(gr - ga - gl).max(), 0, 10)
        myeom = eom.EOMEA(cc_qs)
        myeom.conv_tol = 1e-10
        t = numpy.linspace(0, 2, 5)
        gt = myeom.greens_function_time(t, orbs=[0])[:,0,0]
        self.assertAlmostEqual(abs(gt[0] + 1j), 0, 10)
        # int_0^inf G(t) exp(izt) dt = G(z)
        t = numpy.linspace(0, 20, 4001)
        gt = myeom.greens_function_time(t, orbs=[0])[:,0,0]
        z = .3 + 2j
        w = numpy.exp(1j*z*t) * (t[1] - t[0])
        w[0] *= .5
        w[-1] *= .5
        gz = cc_qs.greens_function([z], orbs=[0], conv_tol=1e-10)[0,0,0]
        self.assertAlmostEqual(abs(gt.dot(w) - gz), 0, 5)

    def test_degenerate_modes(self):
        mf = hf.LindbladHF(degenerate_model()).run()
        e = mf.mo_energy
        groups = modes.near_degenerate_groups(mf)
        self.assertTrue(any(len(g) > 1 for g in groups))
        nso = mf.nso
        x = modes.exchange(nso)
        v, vinv = mf.mo_coeff, mf.mo_coeff_inv
        occ = mf.mo_occ == 1
        # X-neutral half-plane subspaces and exact inverse
        self.assertAlmostEqual(abs(v[:,occ].conj().T.dot(x).dot(v[:,occ])).max(), 0, 12)
        self.assertAlmostEqual(abs(v[:,~occ].conj().T.dot(x).dot(v[:,~occ])).max(), 0, 12)
        self.assertAlmostEqual(abs(vinv.dot(v) - numpy.eye(2*nso)).max(), 0, 12)
        # trace preservation in the mapped basis
        eris = mf.ao2mo().to_dense()
        nocc = eris.nocc
        self.assertAlmostEqual(abs(eris.fock[:nocc,nocc:]).max(), 0, 11)
        self.assertAlmostEqual(abs(eris.oovv).max(), 0, 11)
        # same steady state as the dense reference
        cc1 = ccsd.LindbladCCSD(mf).run(conv_tol=1e-11)
        cc2 = ccsd_slow.LindbladCCSD(mf).run(conv_tol=1e-11)
        self.assertAlmostEqual(abs(cc1.make_rdm1() - cc2.make_rdm1()).max(), 0, 9)

    def test_canonical_basis_invariance(self):
        # The canonical modes do not depend on the eigensolver basis of a
        # degenerate eigenspace
        mf = hf.LindbladHF(degenerate_model()).run()
        n = mf.nso // 2
        orbs = numpy.arange(n)
        idx = numpy.hstack((orbs, mf.nso+orbs))
        h = hf.mode_matrix(mf.fock, mf.model.gamma_loss, mf.model.gamma_gain)[idx[:,None],idx]
        e, v = scipy.linalg.eig(h)
        rng = numpy.random.default_rng(7)
        thresh = 1e-8
        v1 = v.copy()
        for g in modes._strict_degenerate_groups(e, numpy.arange(e.size), thresh):
            if len(g) > 1:
                g = list(g)
                rot = rng.normal(size=(len(g),)*2) + 1j*rng.normal(size=(len(g),)*2)
                v1[:,g] = v[:,g].dot(rot)
        out = []
        for vv in (v, v1):
            ee, vv = modes._adapt_strict_degeneracies(h, e, vv)
            modes._normalize_columns(vv)
            out.append((ee, vv))
        self.assertAlmostEqual(abs(out[0][0] - out[1][0]).max(), 0, 12)
        self.assertAlmostEqual(abs(out[0][1] - out[1][1]).max(), 0, 9)

    def test_lagrangian_projection(self):
        m = quick_start_model()
        idx = numpy.array([0, 1, 2, 6, 7, 8])
        h = hf.mode_matrix(m.h1, m.gamma_loss, m.gamma_gain)[idx[:,None],idx]
        e, v, vinv, diag = modes.normal_modes(h)
        x = modes.exchange(3)
        rng = numpy.random.default_rng(3)
        noisy = v + 1e-9 * (rng.normal(size=v.shape) + 1j*rng.normal(size=v.shape))
        out, diag = modes._lagrangian_projection(h, e, noisy)
        self.assertTrue(diag['applied'])
        self.assertGreater(diag['neutral_defect_before'], 1e-11)
        for sel in (e.imag < 0, e.imag > 0):
            self.assertAlmostEqual(abs(out[:,sel].conj().T.dot(x).dot(out[:,sel])).max(), 0, 12)
        # the projected vectors stay eigenvectors up to the injected noise
        res = numpy.linalg.norm(h.dot(out) - out * e) / numpy.linalg.norm(h)
        self.assertLess(res, 1e-7)

    def test_mode_gates_and_matching(self):
        # an undamped impurity that is not coupled to the bath
        e = numpy.diag([-.3, .2])
        m = model.from_spatial(e, numpy.diag([0, .2]), numpy.diag([0, .3]), U=1., verbose=0)
        with self.assertRaises(ValueError):
            hf.LindbladHF(m).run()
        mf1 = hf.LindbladHF(quick_start_model(U=1.2)).run()
        mf2 = hf.LindbladHF(quick_start_model(U=1.25)).run()
        assignment = modes.match_normal_modes(mf1, mf2)
        self.assertEqual(sorted(assignment), list(range(mf1.mo_energy.size)))
        self.assertLess(abs(mf1.mo_energy - mf2.mo_energy[assignment]).max(), .1)

    def test_arnoldi_resolvent(self):
        rng = numpy.random.default_rng(11)
        n = 60
        a = (rng.normal(size=(n,n)) + 1j*rng.normal(size=(n,n))) * .2
        a -= 1.5j * numpy.eye(n)
        b = rng.normal(size=n) + 1j*rng.normal(size=n)
        sinks = rng.normal(size=(2,n)) + 1j*rng.normal(size=(2,n))
        z = numpy.linspace(-2, 2, 7) + .1j
        proj = krylov.arnoldi_resolvent(a.dot, b, z, n, 1e-10, sinks)
        self.assertTrue(proj.converged)
        ref = numpy.array([sinks.dot(numpy.linalg.solve(zz*numpy.eye(n) - a, b)) for zz in z])
        self.assertAlmostEqual(abs(proj.transfer(z) - ref).max(), 0, 8)
        # residual norms of the Arnoldi relation are the true residuals
        m = 12
        x = proj.solutions(z, m)
        true = [numpy.linalg.norm((zz*numpy.eye(n) - a).dot(xx) - b) for zz, xx in zip(z, x)]
        self.assertAlmostEqual(abs(proj.residual_norms(z, m) - true).max(), 0, 10)
        # time propagation
        t = numpy.linspace(0, 1.5, 4)
        ref = numpy.array([sinks.dot(scipy.linalg.expm(-1j*a*tt).dot(b)) for tt in t])
        self.assertAlmostEqual(abs(proj.time_transfer(t) - ref).max(), 0, 7)

    def test_checkpointed_arnoldi(self):
        rng = numpy.random.default_rng(12)
        n = 80
        a = (rng.normal(size=(n,n)) + 1j*rng.normal(size=(n,n))) * .2 - 1.j*numpy.eye(n)
        b = rng.normal(size=n) + 1j*rng.normal(size=n)
        sinks = rng.normal(size=(1,n)) + 0j
        z = numpy.linspace(-2, 2, 5)
        ref = krylov.arnoldi_resolvent(a.dot, b, z, 64, 1e-30, sinks, check_interval=16)
        counter = [0]
        def matvec(x):
            counter[0] += 1
            return a.dot(x)
        checks = range(16, 65, 16)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'k')
            p1 = krylov.checkpointed_arnoldi_resolvent(
                matvec, b, sinks, z, path, 64, 1e-30, checks, max_new_steps=20)
            self.assertEqual(p1.dimension, 20)
            p2 = krylov.checkpointed_arnoldi_resolvent(
                matvec, b, sinks, z, path, 64, 1e-30, checks)
            self.assertEqual(p2.dimension, 64)
            self.assertEqual(counter[0], 64)
            self.assertAlmostEqual(abs(p2.hessenberg - ref.hessenberg).max(), 0, 12)
            self.assertAlmostEqual(abs(p2.transfer(z) - ref.transfer(z)).max(), 0, 10)
            # finished run: no new matvecs
            p3 = krylov.checkpointed_arnoldi_resolvent(
                matvec, b, sinks, z, path, 64, 1e-30, checks, max_new_steps=0)
            self.assertEqual(counter[0], 64)
            self.assertAlmostEqual(abs(p3.transfer(z) - ref.transfer(z)).max(), 0, 10)
            with self.assertRaises(ValueError):
                krylov.checkpointed_arnoldi_resolvent(
                    matvec, b, sinks, z, path, 64, 1e-30, checks, provenance='other')

    def test_gf_checkpoint(self):
        omega = numpy.linspace(-2, 2, 5)
        ref = cc_qs.greens_function(omega, orbs=[0], eta=.1, response='S135')
        with tempfile.TemporaryDirectory() as tmp:
            gf = cc_qs.greens_function(omega, orbs=[0], eta=.1, response='S135',
                                       checkpoint_dir=tmp)
            self.assertAlmostEqual(abs(gf - ref).max(), 0, 10)
            self.assertTrue(os.path.exists(os.path.join(tmp, 'S135_retarded_orb0', 'state.npz')))
            gf = cc_qs.greens_function(omega, orbs=[0], eta=.1, response='S135',
                                       checkpoint_dir=tmp)
            self.assertAlmostEqual(abs(gf - ref).max(), 0, 10)
        myeom = eom.EOMEA(cc_qs)
        proj = myeom.krylov(0, omega + .1j, orbs=[0, 1])
        self.assertLess(proj.relative_residuals(omega + .1j).max(), myeom.conv_tol)

    def test_spin_symmetry(self):
        for response in ('S13', 'S135'):
            gf = cc_qs.greens_function([0.3, -1.1], orbs=[0, 3], response=response)
            self.assertAlmostEqual(abs(gf[:,0,1]).max(), 0, 12)
            self.assertAlmostEqual(abs(gf[:,1,0]).max(), 0, 12)
            self.assertAlmostEqual(abs(gf[:,0,0] - gf[:,1,1]).max(), 0, 8)

if __name__ == "__main__":
    print("Full Tests for Lindblad CC")
    unittest.main()
