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
