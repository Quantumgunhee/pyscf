import unittest
import itertools
import numpy
import scipy.sparse as sp
from pyscf import ftcc
from pyscf.ftcc.greens import ProjectionGF


def _jw(m):
    D = 2**m; idx = numpy.arange(D); ops = []
    for p in range(m):
        occ = (idx >> p) & 1
        below = numpy.array([bin(s & ((1 << p) - 1)).count("1") for s in idx])
        ops.append(sp.csr_matrix(((-1.0)**below[occ == 1], ((idx ^ (1 << p))[occ == 1], idx[occ == 1])), shape=(D, D)))
    return ops


def exact_local_A(ham, T, w, eta):
    m, L = ham.nso, ham.nspatial
    a = _jw(m); ad = [x.T for x in a]
    K = sum((ham.h[p, q] - (ham.mu if p == q else 0.0))*(ad[p] @ a[q]) for p in range(m) for q in range(m))
    for p, q, r, s in itertools.product(range(m), repeat=4):
        if abs(ham.eri[p, q, r, s]) > 1e-14:
            K = K + 0.25*ham.eri[p, q, r, s]*(ad[p] @ ad[q] @ a[s] @ a[r])
    E, V = numpy.linalg.eigh(K.toarray())
    wt = numpy.exp(-(E - E.min())/T); wt /= wt.sum(); z = w + 1j*eta; out = []
    for j in range(L):
        Me = V.T @ a[j].toarray() @ V
        num = (wt[:, None] + wt[None, :])*Me*Me; dE = E[None, :] - E[:, None]; i = numpy.abs(num) > 1e-14
        out.append(-numpy.sum(num[i][None, :]/(z[:, None] - dE[i][None, :]), axis=1).imag/numpy.pi)
    return numpy.mean(out, axis=0)


class KnownValues(unittest.TestCase):
    def test_U0_exact(self):
        # free fermions: the rank-1 + rank-3 projection is exact, with a non-HF reference
        ham = ftcc.hubbard_1d(3, 1.0, 0.0, mu=0.1)
        rng = numpy.random.default_rng(2); A = rng.standard_normal((3, 3)); A = 0.2*(A + A.T)
        cc = ftcc.FTGCCSD(ham, 0.7, ftcc.OneBodyReference(ham.h + numpy.kron(numpy.eye(2), A)), ngrid=160, verbose=0)
        cc.kernel()
        w = numpy.linspace(-4, 4, 161)
        Ag = ProjectionGF(cc, log=lambda s: None).kernel(w, 0.1, 'dense')
        self.assertAlmostEqual(abs(Ag - exact_local_A(ham, 0.7, w, 0.1)).max(), 0, 4)

    def test_lanczos_equals_dense_at_full_dimension(self):
        ham = ftcc.hubbard_1d(3, 1.0, 2.0)
        cc = ftcc.FTGCCSD(ham, 0.5, ngrid=60, verbose=0); cc.kernel()
        pg = ProjectionGF(cc, log=lambda s: None)
        w = numpy.linspace(-6, 6, 121)
        Ad = pg.kernel(w, 0.1, 'dense')
        # iterative metric (generalized Lanczos + PCG), pruning off: exact at full Krylov dimension
        pi = ProjectionGF(cc, log=lambda s: None)
        Al = pi.kernel(w, 0.1, 'lanczos', kmax=len(pi.bas), prune_tol=0.0)
        self.assertAlmostEqual(abs(Ad - Al).max(), 0, 8)
        self.assertIsNone(pi.S)                # neither S nor M is ever stored on the iterative path
        self.assertIsNone(pi.M)
        self.assertEqual(pi.dropped, 0)

    def test_compiled_products_equal_per_term(self):
        ham = ftcc.hubbard_1d(3, 1.0, 2.0)
        cc = ftcc.FTGCCSD(ham, 0.5, ngrid=30, verbose=0); cc.kernel()
        pg = ProjectionGF(cc, log=lambda s: None)
        x = numpy.random.default_rng(1).standard_normal((len(pg.bas), 3))
        pg.compiled = True
        Mc, Sc = pg.M_matvec(x), pg.S_matvec(x)
        pg.compiled = False
        Mr, Sr = pg.M_matvec(x), pg.S_matvec(x)
        self.assertAlmostEqual(abs(Mc - Mr).max()/abs(Mr).max(), 0, 12)
        self.assertAlmostEqual(abs(Sc - Sr).max()/abs(Sr).max(), 0, 12)
        rdms = cc.rdm12()
        for budget in (0., 0.01):
            limited = ProjectionGF(cc, rdms=rdms, log=lambda s: None, cache_memory=budget)
            for selection in (slice(None), 0):
                numpy.testing.assert_allclose(limited.M_matvec(x[:, selection]), Mr[:, selection], atol=1e-12)
                numpy.testing.assert_allclose(limited.S_matvec(x[:, selection]), Sr[:, selection], atol=1e-12)
            self.assertLessEqual(limited.compiled_nbytes(), int(budget*1e6))
            if budget:
                self.assertGreater(limited.compiled_nbytes(), 0)
                self.assertLess(limited.compiled_nbytes(), pg.compiled_nbytes())
            else:
                self.assertTrue(all(block is None for block in limited._compiled.values()))

    def test_cholesky_metric_with_thc_rdms(self):
        from pyscf.ftcc.thc import THCFTCCSD, onsite_thc

        ham = ftcc.anderson_impurity(2., bath_levels=(-.7, .7))
        cc = THCFTCCSD(ham.h[:3, :3], *onsite_thc([2., 0., 0.]), T=.7,
                       shift=[1.], ngrid=20)
        cc.kernel()
        pg = ProjectionGF(cc, log=lambda s: None, cache_cap=3)
        w = numpy.linspace(-4, 4, 81)
        chol = pg.kernel(w, method='lanczos', metric='cholesky', sites=[0, 2], kmax=len(pg.bas))
        self.assertIsNone(pg.M)
        self.assertEqual(pg.dropped, 0)
        dense = pg.kernel(w, sites=[0, 2])
        numpy.testing.assert_allclose(chol, dense, atol=1e-10)

    def test_S_matvec_equals_dense(self):
        ham = ftcc.hubbard_1d(3, 1.0, 2.0)
        cc = ftcc.FTGCCSD(ham, 0.5, ngrid=30, verbose=0); cc.kernel()
        pg = ProjectionGF(cc, log=lambda s: None)
        Sx = pg.S_matvec(numpy.eye(len(pg.bas)))
        pg.build(which=('S',))
        self.assertAlmostEqual(abs(Sx - pg.S).max(), 0, 12)

    def test_U0_exact_iterative(self):
        ham = ftcc.hubbard_1d(3, 1.0, 0.0, mu=0.1)
        rng = numpy.random.default_rng(2); A = rng.standard_normal((3, 3)); A = 0.2*(A + A.T)
        cc = ftcc.FTGCCSD(ham, 0.7, ftcc.OneBodyReference(ham.h + numpy.kron(numpy.eye(2), A)), ngrid=160, verbose=0)
        cc.kernel()
        w = numpy.linspace(-4, 4, 161)
        Ag = ProjectionGF(cc, log=lambda s: None).kernel(w, 0.1, 'lanczos')
        self.assertAlmostEqual(abs(Ag - exact_local_A(ham, 0.7, w, 0.1)).max(), 0, 4)

    def test_indefinite_metric_deflation(self):
        # amplify the 2-cumulant so that S gets a few negative directions (3 of 39 at c = 1.6, 17 of 39 at c = 4)
        import warnings
        from pyscf.ftcc.greens.projection import IndefiniteMetricError
        ham = ftcc.hubbard_1d(3, 1.0, 2.0)
        cc = ftcc.FTGCCSD(ham, 0.5, ngrid=30, verbose=0); cc.kernel()
        g, G2 = cc.rdm12()
        lam = G2 - (numpy.einsum('pr,qs->pqrs', g, g) - numpy.einsum('ps,qr->pqrs', g, g))
        rdms = (g, G2 + 0.6*lam)
        pd = ProjectionGF(cc, rdms=rdms, log=lambda s: None)
        dense = pd.poles_dense()
        pi = ProjectionGF(cc, rdms=rdms, log=lambda s: None)
        pi.small_space = 0                                   # use the matrix-free (LOBPCG) search
        with self.assertRaises(IndefiniteMetricError):
            pi.poles_lanczos(kmax=4, prune_tol=0.0, deflate=False)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            it = pi.poles_lanczos(kmax=8, prune_tol=0.0, deflate_metric='raw')
        self.assertEqual(pi.dropped, pd.dropped)
        self.assertGreater(pi.dropped, 0)
        with self.assertRaises(IndefiniteMetricError):
            pd.poles_lanczos(metric='cholesky', kmax=4)
        mom = lambda P: numpy.array([numpy.mean([numpy.sum(wt*e**k) for e, wt in P]) for k in range(16)])
        md, mi = mom(dense), mom(it)
        self.assertAlmostEqual(abs(mi - md).max()/abs(md).max(), 0, 6)     # moments up to 15th power
        self.assertIsNone(pi.S)
        # a large negative fraction is refused rather than deflated
        pf = ProjectionGF(cc, rdms=(g, G2 + 3.0*lam), log=lambda s: None)
        pf.small_space = 0
        with self.assertRaises(IndefiniteMetricError):
            pf.poles_lanczos(kmax=4)

    def test_pruning_low_T_limit(self):
        # n -> 0/1: the kept rank-3 strings are exactly 2p1h (a, b empty, i filled) and 2h1p (a, b filled, i empty)
        ham = ftcc.hubbard_1d(3, 1.0, 2.0)
        cc = ftcc.FTGCCSD(ham, 0.5, ngrid=20, verbose=0); cc.kernel()
        pg = ProjectionGF(cc, log=lambda s: None)
        occ = numpy.array([1, 1, 0]*2, dtype=bool)
        pg.n = numpy.where(occ, 1 - 1e-12, 1e-12)
        D, _ = pg.gaussian_metric()
        for k, (r, X) in enumerate(pg.bas):
            if r == 3:
                a, b, i = X
                expect = (not occ[a] and not occ[b] and occ[i]) or (occ[a] and occ[b] and not occ[i])
                self.assertEqual(D[k] >= 1e-8, expect)

    def test_chain_accuracy_and_causality(self):
        # 4-site chain, U = 2, T = 0.5, paramagnetic reference: established value max|dA| = 0.1224 (peak 0.395)
        ham = ftcc.hubbard_1d(4, 1.0, 2.0)
        cc = ftcc.FTGCCSD(ham, 0.5, ftcc.OneBodyReference(ham.fock(0.5*numpy.eye(8))), ngrid=120, verbose=0)
        cc.kernel()
        w = numpy.linspace(-8, 8, 321)
        A = ProjectionGF(cc, log=lambda s: None).kernel(w, 0.1, 'dense')
        self.assertGreater(A.min(), 0)
        self.assertAlmostEqual(numpy.trapezoid(A, w), 0.9917, 3)
        self.assertAlmostEqual(abs(A - exact_local_A(ham, 0.5, w, 0.1)).max(), 0.1224, 3)




def _bruteforce_mbar(cc, eg):
    """dense superfermion construction of Mbar on the EOMGF basis (tiny systems only)."""
    m = cc.ham.nso; D = 2**m
    a = [x.toarray() for x in _jw(m)]; ad = [x.T for x in a]
    hm = cc.C.T @ cc.ham.h @ cc.C - cc.ham.mu*numpy.eye(m)
    K = sum(hm[p, q]*ad[p] @ a[q] for p in range(m) for q in range(m))
    for p, q, r, s in itertools.product(range(m), repeat=4):
        if abs(cc.erimo[p, q, r, s]) > 1e-14:
            K = K + 0.25*cc.erimo[p, q, r, s]*ad[p] @ ad[q] @ a[s] @ a[r]
    I = numpy.eye(D); Pd = numpy.diag([(-1.0)**bin(s).count("1") for s in range(D)]); PP = numpy.kron(Pd, Pd)
    Lm = lambda A: numpy.kron(A, I); Rm = lambda B: numpy.kron(I, B.T)
    n = cc.n
    C1 = [Lm(ad[p]) + Rm(ad[p]) @ PP for p in range(m)]; C2 = [Lm(a[p]) + Rm(a[p]) @ PP for p in range(m)]
    D1 = [(1 - n[p])*Lm(a[p]) - n[p]*Rm(a[p]) @ PP for p in range(m)]
    D2 = [n[p]*Lm(ad[p]) - (1 - n[p])*Rm(ad[p]) @ PP for p in range(m)]
    c1, c2 = eg.ev.T['c1'], eg.ev.T['c2']
    S = sum(c1[A, Ii]*C1[A] @ C2[Ii] for A in range(m) for Ii in range(m))
    S = S + sum(c2[A, B, Ii, J]*C1[A] @ C1[B] @ C2[J] @ C2[Ii] for A, B, Ii, J in itertools.product(range(m), repeat=4)
                if abs(c2[A, B, Ii, J]) > 1e-14)
    import scipy.linalg
    Lbar = scipy.linalg.expm(-S) @ (Lm(K) - Rm(K)) @ scipy.linalg.expm(S)
    rho0 = numpy.diag([numpy.prod([n[p] if (s >> p) & 1 else 1 - n[p] for p in range(m)]) for s in range(D)]).ravel()
    Iv = I.ravel()
    def right(X):
        v = rho0
        if len(X) == 1:
            return C1[X[0]] @ v
        return C1[X[0]] @ (C1[X[1]] @ (C2[X[2]] @ v))
    def left(X):
        u = Iv
        if len(X) == 1:
            return D1[X[0]].T @ u
        return ((u @ D2[X[2]]) @ D1[X[1]]) @ D1[X[0]]
    Rv = numpy.array([right(X) for r, X in eg.bas]).T; Lv = numpy.array([left(X) for r, X in eg.bas])
    return Lv @ Lbar @ Rv


class EOMValues(unittest.TestCase):
    def test_mbar_matches_bruteforce(self):
        from pyscf.ftcc.greens import EOMGF
        ham = ftcc.hubbard_1d(2, 1.0, 4.0)
        cc = ftcc.FTGCCSD(ham, 1.0, ftcc.OneBodyReference(ham.fock(0.5*numpy.eye(4))), ngrid=60, verbose=0)
        cc.kernel()
        eg = EOMGF(cc, log=lambda s: None).build()
        self.assertAlmostEqual(abs(eg.M - _bruteforce_mbar(cc, eg)).max(), 0, 10)

    def test_eom_U0_exact(self):
        from pyscf.ftcc.greens import EOMGF
        ham = ftcc.hubbard_1d(3, 1.0, 0.0, mu=0.1)
        F0 = ham.h + numpy.kron(numpy.eye(2), numpy.diag([-0.2, 0.1, 0.25]))
        cc = ftcc.FTGCCSD(ham, 0.7, ftcc.OneBodyReference(F0), ngrid=160, verbose=0); cc.kernel()
        w = numpy.linspace(-4, 4, 161)
        A = EOMGF(cc, log=lambda s: None).kernel(w, 0.1)
        self.assertAlmostEqual(abs(A - exact_local_A(ham, 0.7, w, 0.1)).max(), 0, 4)


if __name__ == "__main__":
    unittest.main()
