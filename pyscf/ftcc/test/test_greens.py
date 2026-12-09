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
        Al = pg.kernel(w, 0.1, 'lanczos', kmax=len(pg.bas))
        self.assertAlmostEqual(abs(Ad - Al).max(), 0, 8)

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


if __name__ == "__main__":
    unittest.main()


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
