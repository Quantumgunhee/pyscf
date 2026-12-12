"""Imaginary-time marching solver (pyscf.ftcc.marching): the history recursions reproduce the Volterra quadrature,
and solver='march' reproduces solver='picard' for FTGCCSD (static and moving frame), FTUCCSD and FTRCCSD."""
import unittest
import numpy
from pyscf import ftcc
from pyscf.ftcc import quadrature, marching
from pyscf.ftcc.reference import thermal_hf


def _solve(cls, ham, T, ref, solver, **kw):
    cc = cls(ham, T, ref, verbose=0, solver=solver, econv=1e-13, tconv=1e-12, max_iter=3000, **kw)
    cc.kernel()
    cc.solve_lambda()
    return cc


class Recursions(unittest.TestCase):
    def _check(self, ti, g, G, k_expected):
        rng = numpy.random.default_rng(0)
        ng = len(ti)
        shapes = [(3, 4), (2, 2, 3)]
        D = [rng.standard_normal(s) for s in shapes]
        W = [numpy.ones(s) for s in shapes]
        self.assertEqual(marching.grid_structure(G), k_expected)
        # forward: residual independent of X -> X = volterra(R)
        R = [rng.standard_normal((ng,) + s) for s in shapes]
        X, _ = marching.march_forward(ti, G, D, W, lambda y: y, lambda y, x: [r[y:y + 1] for r in R], shapes)
        for c in range(2):
            ref = quadrature.volterra(R[c], D[c], ti, G)
            self.assertLess(abs(X[c] - ref).max()/abs(ref).max(), 1e-12)
        # backward: L = F + a volterra_adj(L), against the converged Picard fixed point
        F = [rng.standard_normal((ng,) + s) for s in shapes]
        a = 0.05
        L, _ = marching.march_backward(ti, g, G, D, W, lambda s: s,
                                       lambda s, Lt: [F[c][s:s + 1] + a*Lt[c] for c in range(2)], shapes)
        Lp = [f.copy() for f in F]
        for _ in range(300):
            Lp = [F[c] + a*quadrature.volterra_adj(Lp[c], D[c], ti, g, G) for c in range(2)]
        for c in range(2):
            self.assertLess(abs(L[c] - Lp[c]).max()/abs(Lp[c]).max(), 1e-12)

    def test_simpson_odd_even(self):
        for ng in (21, 40):
            self._check(*quadrature.grid(ng, 7.0, 'lin'), 2)

    def test_trapezoid(self):
        self._check(*quadrature.grid(25, 5.0, 'trap'), 1)

    def test_direct_fallback(self):
        ti, g, _ = quadrature.grid(15, 3.0, 'lin')
        G = numpy.tril(numpy.random.default_rng(5).random((15, 15)))*0.2      # no row structure
        G[0] = 0.0
        self._check(ti, g, G, 15)


class Solvers(unittest.TestCase):
    def test_gccsd_static(self):
        ham = ftcc.hubbard_1d(4, 1.0, 2.0)
        F0 = thermal_hf(ham, 0.5)[0]
        cm = _solve(ftcc.FTGCCSD, ham, 0.5, ftcc.OneBodyReference(F0), 'march', ngrid=41)
        cp = _solve(ftcc.FTGCCSD, ham, 0.5, ftcc.OneBodyReference(F0), 'picard', ngrid=41)
        self.assertAlmostEqual(cm.omega, cp.omega, 11)
        self.assertLess(abs(cm.rdm12()[1] - cp.rdm12()[1]).max(), 1e-10)

    def test_gccsd_moving_frame(self):
        ham = ftcc.hubbard_1d(4, 1.0, 2.0)
        F0 = ham.fock(0.5*numpy.eye(8))
        st = numpy.diag([0.2, -0.2, 0.2, -0.2]*2)
        path = lambda t: F0 + (t/2.0)*st
        kw = dict(ngrid=31, quad='trap')
        cm = _solve(ftcc.FTGCCSD, ham, 0.5, ftcc.TDThermalHF(ham, 0.5, path=path), 'march', **kw)
        cp = _solve(ftcc.FTGCCSD, ham, 0.5, ftcc.TDThermalHF(ham, 0.5, path=path), 'picard', **kw)
        self.assertAlmostEqual(cm.omega, cp.omega, 10)
        self.assertLess(abs(cm.rdm12()[1] - cp.rdm12()[1]).max(), 1e-9)

    def test_uccsd_and_rccsd(self):
        ham = ftcc.hubbard_1d(4, 1.0, 4.0, pbc=True)
        T = 0.5
        F0 = thermal_hf(ham, T)[0]
        stag = numpy.diag([0.3, -0.3, 0.3, -0.3])
        Fu = F0.copy(); Fu[:4, :4] += stag; Fu[4:, 4:] -= stag
        for cls, F in ((ftcc.FTUCCSD, Fu), (ftcc.FTRCCSD, F0)):
            cm = _solve(cls, ham, T, ftcc.OneBodyReference(F), 'march', ngrid=41)
            cp = _solve(cls, ham, T, ftcc.OneBodyReference(F), 'picard', ngrid=41)
            self.assertAlmostEqual(cm.omega, cp.omega, 11)
            self.assertLess(abs(cm.rdm12()[1] - cp.rdm12()[1]).max(), 1e-10)

    def test_converges_where_picard_diverges(self):
        # 4-site ring, U = 4, T = 0.25: undamped sweeps diverge; damped sweeps and marching agree
        ham = ftcc.hubbard_1d(4, 1.0, 4.0, pbc=True)
        T = 0.25
        ref = ftcc.OneBodyReference(thermal_hf(ham, T)[0])
        with self.assertRaises(RuntimeError):
            ftcc.FTGCCSD(ham, T, ref, ngrid=61, verbose=0, solver='picard').kernel()
        om = ftcc.FTRCCSD(ham, T, ref, ngrid=61, verbose=0).kernel()
        omd = ftcc.FTRCCSD(ham, T, ref, ngrid=61, verbose=0, solver='picard', damp=0.6, max_iter=2000,
                           econv=1e-12, tconv=1e-11).kernel()
        self.assertAlmostEqual(om, omd, 8)

    def test_bad_solver(self):
        ham = ftcc.hubbard_1d(2, 1.0, 1.0)
        with self.assertRaises(ValueError):
            ftcc.FTGCCSD(ham, 1.0, ngrid=11, solver='newton')


if __name__ == '__main__':
    unittest.main()
