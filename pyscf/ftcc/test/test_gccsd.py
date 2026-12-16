import unittest
import numpy
from pyscf import ftcc
from pyscf.ftcc import quadrature, thermal


def free_omega(h, mu, T):
    e = numpy.linalg.eigvalsh(h)
    return thermal.grand_potential0(1.0/T, e, mu)


class KnownValues(unittest.TestCase):
    def test_volterra_c_vs_numpy(self):
        ti, g, G = quadrature.grid(11, 2.0, 'lin')
        rng = numpy.random.default_rng(1)
        R = rng.random((11, 3, 4)); D = rng.standard_normal((3, 4))
        a, c = quadrature.volterra(R, D, ti, G), quadrature.volterra_adj(R, D, ti, g, G)
        lib_, quadrature.libftcc = quadrature.libftcc, None
        try:
            b, d = quadrature.volterra(R, D, ti, G), quadrature.volterra_adj(R, D, ti, g, G)
        finally:
            quadrature.libftcc = lib_
        self.assertAlmostEqual(abs(a - b).max(), 0, 12)
        self.assertAlmostEqual(abs(c - d).max(), 0, 12)

    def test_hubbard_kelvin_value(self):
        # 4-site open Hubbard chain, U = 2, T = 0.5, paramagnetic mean-field reference, 120-point 'lin' grid.
        # kelvin gives -7.44036235914665 for the same setting.
        ham = ftcc.hubbard_1d(4, 1.0, 2.0)
        ref = ftcc.OneBodyReference(ham.fock(0.5*numpy.eye(8)))
        om = ftcc.FTGCCSD(ham, 0.5, ref, ngrid=120, verbose=0).kernel()
        self.assertAlmostEqual(om, -7.44036235914665, 9)

    def test_U0_exact_nonHF_reference(self):
        ham = ftcc.hubbard_1d(3, 1.0, 0.0, mu=0.2)
        rng = numpy.random.default_rng(0); A = rng.standard_normal((3, 3)); A = 0.3*(A + A.T)
        F0 = ham.h + numpy.kron(numpy.eye(2), A)
        om = ftcc.FTGCCSD(ham, 0.5, ftcc.OneBodyReference(F0), ngrid=160, verbose=0).kernel()
        self.assertAlmostEqual(om, free_omega(ham.h, 0.2, 0.5), 5)

    def test_U0_exact_moving_frame(self):
        ham = ftcc.hubbard_1d(3, 1.0, 0.0, mu=0.2)
        st = numpy.diag([0.3, -0.3, 0.3, -0.3, 0.3, -0.3])
        path = lambda t: ham.h + (t/2.0)*st
        om = ftcc.FTGCCSD(ham, 0.5, ftcc.TDThermalHF(ham, 0.5, path=path), ngrid=200, quad='trap', verbose=0).kernel()
        self.assertAlmostEqual(om, free_omega(ham.h, 0.2, 0.5), 4)

    def test_moving_constant_path_equals_static(self):
        ham = ftcc.hubbard_1d(4, 1.0, 2.0)
        F0 = ham.fock(0.5*numpy.eye(8))
        cm = ftcc.FTGCCSD(ham, 0.5, ftcc.TDThermalHF(ham, 0.5, path=lambda t: F0), ngrid=30, quad='trap', verbose=0)
        cs = ftcc.FTGCCSD(ham, 0.5, ftcc.OneBodyReference(F0), ngrid=30, quad='trap', verbose=0)
        self.assertAlmostEqual(cm.kernel(), cs.kernel(), 10)
        gm, G2m = cm.rdm12(); gs, G2s = cs.rdm12()
        self.assertAlmostEqual(abs(gm - gs).max(), 0, 8)
        self.assertAlmostEqual(abs(G2m - G2s).max(), 0, 8)

    def test_moving_degenerate_loop(self):
        # periodic ring: the loop propagator has exactly degenerate eigenvalues (k <-> -k, spin). numpy.linalg.eig
        # returned linearly dependent eigenvectors there, and B(tau) became singular.
        ham = ftcc.hubbard_1d(6, 1.0, 4.0, pbc=True)
        F0 = ham.fock(0.5*numpy.eye(12))
        cm = ftcc.FTGCCSD(ham, 0.5, ftcc.TDThermalHF(ham, 0.5, path=lambda t: F0), ngrid=12, quad='trap', verbose=0)
        cs = ftcc.FTGCCSD(ham, 0.5, ftcc.OneBodyReference(F0), ngrid=12, quad='trap', verbose=0)
        self.assertAlmostEqual(cm.kernel(), cs.kernel(), 9)

    def test_fermi_relative_precision(self):
        # sqrt(n), sqrt(1 - n) enter the scaled integrals; they must be accurate to relative precision
        self.assertAlmostEqual(thermal.fermi(1.0, 60.0, 0.0)/numpy.exp(-60.0), 1.0, 12)
        self.assertAlmostEqual(thermal.fermi_v(1.0, -60.0, 0.0)/numpy.exp(-60.0), 1.0, 12)

    def test_floquet_frame_vs_direct(self):
        # ln d spans ~24: the direct eigendecomposition of M(beta) is accurate only for the largest eigenvalues,
        # that of M(beta)^-1 only for the smallest; the Floquet frame must match both ends.
        rng = numpy.random.default_rng(3)
        A, Bm = rng.standard_normal((2, 6, 6)); A = A + A.T; Bm = 0.5*(Bm + Bm.T)
        ti = numpy.linspace(0.0, 2.0, 41)
        Kg = numpy.array([A + numpy.sin(t)*Bm for t in ti])
        P = ftcc.gccsd.step_propagators(Kg, ti)
        M = numpy.linalg.multi_dot(P[::-1])
        Mi = numpy.linalg.multi_dot([numpy.linalg.inv(p) for p in P])
        big = numpy.log(numpy.sort(numpy.linalg.eigvals(M).real)[::-1][:3])
        small = -numpy.log(numpy.sort(numpy.linalg.eigvals(Mi).real)[3:])        # ln d[3], ln d[4], ln d[5]
        logd, B, Bi = ftcc.gccsd.floquet_frame(Kg, ti)
        self.assertAlmostEqual(abs(logd[:3] - big).max(), 0, 10)
        self.assertAlmostEqual(abs(logd[3:] - small).max(), 0, 9)
        self.assertAlmostEqual(abs(B[0] - B[-1]).max(), 0, 9)                     # periodic Floquet part
        V = B[0][:, :2]
        for p in P:
            V = p @ V
        self.assertAlmostEqual(abs(V - B[0][:, :2]*numpy.exp(logd[:2])[None, :]).max()/numpy.exp(logd[0]), 0, 12)
        self.assertAlmostEqual(abs(numpy.einsum('ypq,yqr->ypr', B, Bi) - numpy.eye(6)).max(), 0, 10)

    def test_moving_constant_path_low_T(self):
        # beta * spread ~ 100: the old moving frame (M(beta) formed explicitly) failed here
        ham = ftcc.hubbard_1d(4, 1.0, 4.0)
        st = numpy.diag(numpy.concatenate([(-1.0)**numpy.arange(4), -(-1.0)**numpy.arange(4)]))
        F0 = ham.fock(0.5*numpy.eye(8)) - 1.5*st
        kw = dict(ngrid=101, verbose=0)
        cm = ftcc.FTGCCSD(ham, 0.05, ftcc.TDThermalHF(ham, 0.05, path=lambda t: F0), **kw)
        cs = ftcc.FTGCCSD(ham, 0.05, ftcc.OneBodyReference(F0), **kw)
        self.assertAlmostEqual(cm.kernel(), cs.kernel(), 9)
        self.assertAlmostEqual(abs(cm.rdm12()[0] - cs.rdm12()[0]).max(), 0, 8)

    def test_U0_exact_moving_frame_low_T(self):
        ham = ftcc.hubbard_1d(3, 1.0, 0.0, mu=0.2)
        st = numpy.diag([0.8, -0.8, 0.8, -0.8, 0.8, -0.8])
        T = 0.05
        path = lambda t: ham.h + numpy.tanh(3*t*T)*st
        om = ftcc.FTGCCSD(ham, T, ftcc.TDThermalHF(ham, T, path=path), ngrid=401, verbose=0).kernel()
        self.assertAlmostEqual(om, free_omega(ham.h, 0.2, T), 4)

    def test_loop_modes_degenerate(self):
        rng = numpy.random.default_rng(7)
        X = rng.standard_normal((6, 6))
        d0 = numpy.array([3.0, 3.0, 3.0, 1.0, 1.0, 0.2])
        M = X @ numpy.diag(d0) @ numpy.linalg.inv(X)
        d, W = ftcc.gccsd.loop_modes(M)
        self.assertAlmostEqual(abs(d - d0).max(), 0, 9)
        self.assertLess(numpy.linalg.cond(W), 1e4)
        self.assertAlmostEqual(abs(M @ W - W*d[None, :]).max(), 0, 9)

    def _fd_check(self, make_ref, quad):
        ham = ftcc.hubbard_1d(4, 1.0, 2.0)
        T, ng = 0.5, 30
        cc = ftcc.FTGCCSD(ham, T, make_ref(ham), ngrid=ng, quad=quad, verbose=0)
        cc.kernel(); gam, G2 = cc.rdm12()
        E = numpy.zeros((8, 8)); E[0, 1] = E[1, 0] = 1.0
        def om(dh):
            h2 = ftcc.FTHamiltonian(ham.h + dh, ham.eri, ham.mu, nspatial=4)
            return ftcc.FTGCCSD(h2, T, make_ref(ham), ngrid=ng, quad=quad, verbose=0, econv=1e-13, tconv=1e-11).kernel()
        fd = (om(1e-5*E) - om(-1e-5*E))/2e-5
        self.assertAlmostEqual(fd, 2*gam[0, 1], 7)

    def test_rdm_fd_static(self):
        self._fd_check(lambda ham: ftcc.OneBodyReference(ham.fock(0.5*numpy.eye(8))), 'lin')

    def test_rdm_fd_moving(self):
        st = numpy.diag(numpy.concatenate([(-1.0)**numpy.arange(4), -(-1.0)**numpy.arange(4)]))
        self._fd_check(lambda ham: ftcc.TDThermalHF(ham, 0.5, path=lambda t: ham.fock(0.5*numpy.eye(8)) + 0.15*t*st), 'trap')

    def test_default_reference_is_thermal_hf(self):
        ham = ftcc.hubbard_1d(4, 1.0, 2.0)
        cc = ftcc.FTGCCSD(ham, 0.5, ngrid=20, verbose=0)
        self.assertIsInstance(cc.ref, ftcc.ThermalHF)


class UnrestrictedValues(unittest.TestCase):
    def test_uccsd_equals_gccsd(self):
        for ref in ('pm', 'thf'):
            ham = ftcc.hubbard_1d(4, 1.0, 4.0)
            r = (ftcc.OneBodyReference(ham.fock(0.5*numpy.eye(8))) if ref == 'pm'
                 else ftcc.ThermalHF(ham, 0.5, spin_break=0.3))
            cg = ftcc.FTGCCSD(ham, 0.5, r, ngrid=30, verbose=0)
            cu = ftcc.FTUCCSD(ham, 0.5, r, ngrid=30, verbose=0)
            self.assertAlmostEqual(cg.kernel(), cu.kernel(), 10)
            (gg, G2g), (gu, G2u) = cg.rdm12(), cu.rdm12()
            self.assertAlmostEqual(abs(gg - gu).max(), 0, 8)      # identical up to convergence (tconv 1e-8)
            self.assertAlmostEqual(abs(G2g - G2u).max(), 0, 8)

    def test_uccsd_rejects_time_dependent_reference(self):
        ham = ftcc.hubbard_1d(3, 1.0, 1.0)
        with self.assertRaises(NotImplementedError):
            ftcc.FTUCCSD(ham, 0.5, ftcc.TDThermalHF(ham, 0.5, path=lambda t: ham.h))


class BatchedKernels(unittest.TestCase):
    def test_batched_einsum_vs_numpy(self):
        import itertools
        from pyscf.ftcc._batch import einsum
        rng = numpy.random.default_rng(3)
        d = dict(a=3, b=4, c=5, d=2, i=3, j=4, k=2, l=5)
        ng = 4
        for sc in ['ab,bi->ai', 'kbcj,acik->abij', 'ai,bj->abij', 'jkab,bijk->ia', 'bkcj,ci,ak->abij',
                   'abij,ijab->', 'ijab,ijcb->ac']:
            ins, o = sc.split('->'); ins = ins.split(',')
            for pattern in itertools.product([0, 1], repeat=len(ins)):
                ops = [rng.standard_normal(((ng,) if p else ()) + tuple(d[c] for c in s)) for s, p in zip(ins, pattern)]
                bo = ('Z' if any(pattern) else '') + o
                ref = numpy.einsum(','.join(('Z' if p else '') + s for s, p in zip(ins, pattern)) + '->' + bo, *ops)
                self.assertAlmostEqual(abs(einsum(sc, *ops) - ref).max(), 0, 12)
                base = rng.standard_normal((ng,) + tuple(d[c] for c in o))
                out = base.copy(); einsum(sc, *ops, out=out, alpha=-0.7)
                self.assertAlmostEqual(abs(out - base + 0.7*ref).max(), 0, 12)

    def test_grid_blocking_invariance(self):
        from pyscf.ftcc.uccsd import FTUCCSD
        ham = ftcc.hubbard_1d(4, 1.0, 2.0)
        for make in (lambda mm: ftcc.FTGCCSD(ham, 0.5, ngrid=12, verbose=0, max_memory=mm),
                     lambda mm: FTUCCSD(ham, 0.5, ngrid=12, verbose=0, max_memory=mm),
                     lambda mm: ftcc.FTGCCSD(ham, 0.5, ftcc.TDThermalHF(ham, 0.5), ngrid=12, verbose=0,
                                             max_memory=mm)):
            res = []
            for mm in (4000, 1e-9):                      # whole grid at once vs one node per block
                c = make(mm); om = c.kernel(); g, G = c.rdm12()
                res.append((om, g, G))
            self.assertAlmostEqual(res[0][0], res[1][0], 12)
            self.assertAlmostEqual(abs(res[0][1] - res[1][1]).max(), 0, 12)
            self.assertAlmostEqual(abs(res[0][2] - res[1][2]).max(), 0, 12)


class RestrictedValues(unittest.TestCase):
    def test_rccsd_equals_uccsd(self):
        from pyscf.ftcc.uccsd import FTUCCSD
        ham = ftcc.hubbard_1d(4, 1.0, 2.0)
        u = FTUCCSD(ham, 0.5, ngrid=12, verbose=0); u.kernel(); gu, Gu = u.rdm12()
        r = ftcc.FTRCCSD(ham, 0.5, ngrid=12, verbose=0); r.kernel(); gr, Gr = r.rdm12()
        self.assertAlmostEqual(r.omega, u.omega, 10)
        self.assertAlmostEqual(abs(r.T2[0] - u.T2[1]).max(), 0, 9)
        self.assertAlmostEqual(abs(r.L2[0] - u.L2[1]).max(), 0, 9)
        self.assertAlmostEqual(abs(gr - gu).max(), 0, 9)
        self.assertAlmostEqual(abs(Gr - Gu).max(), 0, 9)

    def test_pair_packed_ladder(self):
        from pyscf.ftcc._batch import pack, unpack, pmm
        rng = numpy.random.default_rng(0)
        sym = lambda X: X + X.swapaxes(-4, -3).swapaxes(-2, -1)
        for m in (1, 2, 5):
            A = sym(rng.standard_normal((3, m, m, m, m))); B = sym(rng.standard_normal((m, m, m, m)))
            self.assertAlmostEqual(abs(unpack(pack(A)) - A).max(), 0, 12)
            ref = numpy.einsum('zpqrs,rstu->zpqtu', A, B)
            O = rng.standard_normal(A.shape); O2 = O.copy()
            unpack(pmm(pack(A), pack(B)), out=O2, alpha=-0.3)
            self.assertAlmostEqual(abs(O2 - O + 0.3*ref).max(), 0, 12)

    def test_rccsd_rejects_spin_polarized(self):
        ham = ftcc.hubbard_1d(4, 1.0, 2.0)
        L = ham.nspatial
        F0 = ham.fock(0.5*numpy.eye(2*L))
        F0[:L, :L] += 0.1*numpy.diag(numpy.arange(L))          # alpha and beta references differ
        with self.assertRaises(ValueError):
            ftcc.FTRCCSD(ham, 0.5, ftcc.OneBodyReference(F0), ngrid=6, verbose=0).kernel()


if __name__ == "__main__":
    unittest.main()
