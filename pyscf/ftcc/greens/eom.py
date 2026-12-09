"""EOM-based real-frequency Green's function on the FT-CC thermal state (Liouville / superfermion space).

The FT-CCSD thermal state at the end of the imaginary-time interval is |rho_CC>> = exp(S)|rho_0>> in the superfermion
quasiparticle basis of the static reference (see _superwick.py). With the static (Delta-form) amplitudes s(beta),
rho = {exp(sigma_s)} rho_0 with rho_0 on the right, so the coefficients are
    c1[A,I] = (1-n_A) n_I sigma1[A,I],   c2[A,B,I,J] = 1/4 (1-n_A)(1-n_B) n_I n_J sigma2[A,B,I,J],
sigma = s / (sqrt(1-n) sqrt(n) weights). The source {c+_q, rho} equals C1_q |rho_CC>> and the left functional
exp(-S) c_p^L exp(S) projects onto the rank-1 dual, so
    G_pq(z) = [(z - Mbar)^-1]_{(1,p),(1,q)},   Mbar = projected exp(-S) L exp(S) on rank-1 and rank-3 strings.
Mbar is not Hermitian; finite-T dynamics truncated at rank 3 is in general not accurate (rank 5 strings are needed
at high temperature) and complex poles can appear. Provided for comparison with the projection method."""
import itertools
import time
import numpy
from pyscf.ftcc.greens._wick import Evaluator
from pyscf.ftcc.greens._superwick import mbar_terms

LABELS = {1: ('x1',), 3: ('x1', 'x2', 'x3')}
PATTERNS = {1: ['u'], 3: ['uuu', 'udd']}


def _spat(X, L):
    return ''.join('u' if q < L else 'd' for q in X)


class EOMGF:
    def __init__(self, cc, log=print):
        if not cc.ref.static or not getattr(cc, 'spin_pure', False):
            raise NotImplementedError("EOMGF needs a static, S_z-conserving reference")
        if cc.T2 is None:
            cc.kernel()
        self.cc, self.log = cc, log
        ham = cc.ham
        L, m = ham.nspatial, ham.nso
        n = cc.n
        so, sv = numpy.sqrt(n), numpy.sqrt(1.0 - n)
        t1, t2 = cc.T1[-1], cc.T2[-1]
        with numpy.errstate(divide='ignore', invalid='ignore'):
            s1 = numpy.nan_to_num(t1/(sv[:, None]*so[None, :]))
            s2 = numpy.nan_to_num(t2/(sv[:, None, None, None]*sv[None, :, None, None]*so[None, None, :, None]
                                      * so[None, None, None, :]))
        c1 = (1 - n)[:, None]*n[None, :]*s1
        c2 = 0.25*((1 - n)[:, None, None, None]*(1 - n)[None, :, None, None]*n[None, None, :, None]
                   * n[None, None, None, :])*s2
        C = cc.C
        hmo = C.T @ ham.h @ C - ham.mu*numpy.eye(m)
        self.ev = Evaluator(n, numpy.zeros((m,)*4), hmo, cc.erimo, L)
        self.ev.T['c1'], self.ev.T['c2'] = c1, c2
        self.L, self.m, self.C = L, m, C
        bas = [(1, (p,)) for p in range(L)]
        for a, b in itertools.combinations(range(m), 2):
            for i in range(m):
                if _spat((a, b, i), L) in ('uuu', 'udd'):
                    bas.append((3, (a, b, i)))
        self.bas = bas
        self.M = None

    def _block_index(self, rx, px):
        L = self.L
        I = [k for k, (r, X) in enumerate(self.bas) if r == rx and _spat(X, L) == px]
        xs = numpy.array([[q - L if c == 'd' else q for q, c in zip(self.bas[k][1], px)] for k in I])
        return I, xs

    def build(self):
        t0 = time.time()
        nb = len(self.bas)
        M = numpy.zeros((nb, nb))
        for rx in (1, 3):
            for ry in (1, 3):
                X = LABELS[rx]; Y = tuple(l.replace('x', 'y') for l in LABELS[ry]); ext = list(X) + list(Y)
                terms = mbar_terms(X, Y)
                for px in PATTERNS[rx]:
                    for py in PATTERNS[ry]:
                        I, xs = self._block_index(rx, px); J, ys = self._block_index(ry, py)
                        if not I or not J:
                            continue
                        idx = tuple(xs[:, k][:, None] for k in range(xs.shape[1])) + \
                            tuple(ys[:, k][None, :] for k in range(ys.shape[1]))
                        M[numpy.ix_(I, J)] = self.ev.eval_terms(terms, ext, px + py)[idx]
        self.M = M
        self.log(f"  EOM GF: {nb} operators, Mbar built ({time.time() - t0:.1f} s)")
        return self

    def poles(self, sites=None):
        if self.M is None:
            self.build()
        e, R = numpy.linalg.eig(self.M)
        Li = numpy.linalg.inv(R)
        i1 = [k for k, (r, X) in enumerate(self.bas) if r == 1]
        modes = [self.bas[k][1][0] for k in i1]
        sites = range(self.L) if sites is None else sites
        res = []
        for j in sites:
            u = numpy.zeros(len(self.bas))
            u[i1] = self.C[j, modes]
            res.append((e, (u @ R)*(Li @ u)))
        return res

    def kernel(self, w, eta=0.1, sites=None):
        z = numpy.asarray(w) + 1j*eta
        return numpy.mean([-numpy.sum(wt[None, :]/(z[:, None] - e[None, :]), axis=1).imag/numpy.pi
                           for e, wt in self.poles(sites)], axis=0)
