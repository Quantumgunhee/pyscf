"""Projection-based real-frequency Green's function from FT-CC density matrices.

Hermitian (Mori-type) projection with the thermal inner product <X|Y> = Tr[rho {X^+, Y}], under which the Liouvillian
L X = [K, X] is self-adjoint for a stationary rho:
    G_A(z) = b^+ (z S - M)^-1 b,  S_ij = <O_i|O_j>,  M_ij = <O_i|L O_j>,  b = <O|A^+>,
over creation-type strings O of rank 1 (c+_p) and rank 3 (c+_a c+_b c_i, a < b), spin-filtered (Delta S_z = +1/2).
Thermal expectation values use the cumulant-truncated functional of the FT-CCSD Lambda-based 1-RDM and 2-cumulant
(natural-orbital basis), evaluated by symbolic Wick contraction (_wick.py). Real poles and positive weights: causal.

Solvers
  dense    : S and M stored; one generalized Hermitian eigendecomposition gives all poles.
  lanczos  : M never stored; Hermitian Lanczos (full reorthogonalization) on S^-1/2 M S^-1/2 with matrix-free M x,
             one Krylov run per source operator; k steps reproduce the first 2k spectral moments of the projection.
"""
import itertools
import time
import numpy
from pyscf.ftcc.greens._wick import canonical_terms, Evaluator

KPARTS = [([('c', 's'), ('a', 't')], [('h', 's', 't')], 1.0),
          ([('c', 's'), ('c', 't'), ('a', 'v'), ('a', 'u')], [('V', 's', 't', 'u', 'v')], 0.25)]
LABELS = {1: ('x1',), 3: ('x1', 'x2', 'x3')}
PATTERNS = {1: ['u'], 3: ['uuu', 'udd']}


def _slots_dag(X):
    return [('a', X[0])] if len(X) == 1 else [('c', X[2]), ('a', X[1]), ('a', X[0])]


def _slots_op(Y):
    return [('c', Y[0])] if len(Y) == 1 else [('c', Y[0]), ('c', Y[1]), ('a', Y[2])]


def _spat(X, L):
    return ''.join('u' if q < L else 'd' for q in X)


class ProjectionGF:
    """cc: converged FTGCCSD (spin orbitals ordered alpha then beta; S_z-conserving Hamiltonian)."""

    def __init__(self, cc, rdms=None, log=print):
        self.cc, self.log = cc, log
        ham = cc.ham
        L, m = ham.nspatial, ham.nso
        gam, G2 = cc.rdm12() if rdms is None else rdms
        if not (numpy.all(numpy.isfinite(gam)) and numpy.all(numpy.isfinite(G2))):
            raise RuntimeError("non-finite FT-CC density matrices; the FT-CCSD/Lambda solution is not usable")
        n = numpy.zeros(m); U = numpy.zeros((m, m))
        for s in range(2):
            sl = slice(s*L, (s + 1)*L)
            n[sl], U[sl, sl] = numpy.linalg.eigh(gam[sl, sl])
        self.n_raw = n.copy()
        n = numpy.clip(n, 1e-10, 1 - 1e-10)
        rot4 = lambda X: numpy.einsum('ip,jq,ijkl,kr,ls->pqrs', U, U, X, U, U, optimize=True)
        hn, Vn, G2n = U.T @ ham.h @ U, rot4(ham.eri), rot4(G2)
        D = numpy.diag(n)
        L2 = G2n - (numpy.einsum('pr,qs->pqrs', D, D) - numpy.einsum('ps,qr->pqrs', D, D))
        self.L, self.m, self.U, self.n = L, m, U, n
        self.ev = Evaluator(n, L2, hn - ham.mu*numpy.eye(m), Vn, L)
        # basis
        bas = [(1, (p,)) for p in range(L)]
        for a, b in itertools.combinations(range(m), 2):
            for i in range(m):
                if _spat((a, b, i), L) in ('uuu', 'udd'):
                    bas.append((3, (a, b, i)))
        self.bas = bas
        self._terms()
        self.S = None; self.M = None

    def _terms(self):
        t0 = time.time()
        self.Sterms, self.Mterms = {}, {}
        for rx in (1, 3):
            for ry in (1, 3):
                X = LABELS[rx]; Y = tuple(l.replace('x', 'y') for l in LABELS[ry]); ext = list(X) + list(Y)
                self.Sterms[(rx, ry)] = canonical_terms([(_slots_dag(X) + _slots_op(Y), [], 1.0),
                                                         (_slots_op(Y) + _slots_dag(X), [], 1.0)], ext)
                jobs = []
                for ks, kc, pf in KPARTS:
                    jobs += [(_slots_dag(X) + ks + _slots_op(Y), kc, pf), (_slots_dag(X) + _slots_op(Y) + ks, kc, -pf),
                             (ks + _slots_op(Y) + _slots_dag(X), kc, pf), (_slots_op(Y) + ks + _slots_dag(X), kc, -pf)]
                self.Mterms[(rx, ry)] = canonical_terms(jobs, ext, connect=({'s', 't', 'u', 'v'}, set(Y)))
        self.log(f"  projection GF: {len(self.bas)} operators; symbolic terms built ({time.time() - t0:.1f} s)")

    def _block_index(self, rx, px):
        L = self.L
        I = [k for k, (r, X) in enumerate(self.bas) if r == rx and _spat(X, L) == px]
        xs = numpy.array([[q - L if c == 'd' else q for q, c in zip(self.bas[k][1], px)] for k in I])
        return I, xs

    def build(self, which=('S', 'M')):
        """dense S (and M)."""
        t0 = time.time()
        nb = len(self.bas)
        mats = {w: numpy.zeros((nb, nb)) for w in which}
        for rx in (1, 3):
            for ry in (1, 3):
                X = LABELS[rx]; Y = tuple(l.replace('x', 'y') for l in LABELS[ry]); ext = list(X) + list(Y)
                for px in PATTERNS[rx]:
                    for py in PATTERNS[ry]:
                        I, xs = self._block_index(rx, px); J, ys = self._block_index(ry, py)
                        if not I or not J:
                            continue
                        idx = tuple(xs[:, k][:, None] for k in range(xs.shape[1])) + \
                            tuple(ys[:, k][None, :] for k in range(ys.shape[1]))
                        for w in which:
                            terms = self.Sterms if w == 'S' else self.Mterms
                            T = self.ev.eval_terms(terms[(rx, ry)], ext, px + py)
                            mats[w][numpy.ix_(I, J)] = T[idx]
        for w in which:
            A = 0.5*(mats[w] + mats[w].T)
            setattr(self, w, A)
        self.log(f"  projection GF: dense {'+'.join(which)} built ({time.time() - t0:.1f} s)")
        return self

    def M_matvec(self, x):
        """Hermitized (M + M^T)/2 x without storing M; x is (nb,) or a batch (nb, k)."""
        single = x.ndim == 1
        x = x[:, None] if single else x
        y = numpy.zeros((len(self.bas), x.shape[1]))
        for rx in (1, 3):
            for ry in (1, 3):
                X = LABELS[rx]; Y = tuple(l.replace('x', 'y') for l in LABELS[ry])
                for px in PATTERNS[rx]:
                    for py in PATTERNS[ry]:
                        I, xs = self._block_index(rx, px); J, ys = self._block_index(ry, py)
                        if not I or not J:
                            continue
                        xY = numpy.zeros((self.L,)*len(Y) + (x.shape[1],))
                        xY[tuple(ys.T)] = x[J]
                        out = self.ev.matvec_terms(self.Mterms[(rx, ry)], X, Y, px, py, xY, key=(rx, ry, px, py))
                        y[I] += 0.5*out[tuple(xs.T)]
                        xX = numpy.zeros((self.L,)*len(X) + (x.shape[1],))
                        xX[tuple(xs.T)] = x[I]
                        outT = self.ev.matvec_terms(self.Mterms[(rx, ry)], X, Y, px, py, xX, key=(rx, ry, px, py),
                                                    transpose=True)
                        y[J] += 0.5*outT[tuple(ys.T)]
        return y[:, 0] if single else y

    def _sources(self, sites=None):
        L = self.L
        sites = range(L) if sites is None else sites
        i1 = {X[0]: k for k, (r, X) in enumerate(self.bas) if r == 1}
        out = []
        for j in sites:
            u = numpy.zeros(len(self.bas))
            for p in range(L):
                u[i1[p]] = self.U[j, p]          # a_j = sum_p U[j, p] c_p (spin up)
            out.append(u)
        return out

    def _orthonormalizer(self, tol=1e-10):
        if self.S is None:
            self.build(which=('S',))
        es, Us = numpy.linalg.eigh(self.S)
        keep = es > tol*es.max()
        self.dropped = int((~keep).sum())
        return Us[:, keep], es[keep]

    def poles_dense(self, sites=None):
        if self.M is None:
            self.build()
        Us, es = self._orthonormalizer()
        X = Us/numpy.sqrt(es)[None, :]
        ev, Q = numpy.linalg.eigh(X.T @ self.M @ X)
        res = []
        for u in self._sources(sites):
            v0 = numpy.sqrt(es)*(Us.T @ u)             # S^1/2 u in the kept eigenbasis
            res.append((ev, (Q.T @ v0)**2))
        return res

    def poles_lanczos(self, sites=None, kmax=200, tol=1e-10):
        """Hermitian Lanczos (full reorthogonalization) on S^-1/2 M S^-1/2, one chain per source operator,
        all chains advanced in lockstep with one batched matrix-free M x per step."""
        Us, es = self._orthonormalizer()
        sq = numpy.sqrt(es)

        def Hmul(Vb):                                  # batch (nk, k) in the kept S eigenbasis
            X = Us @ (Vb/sq[:, None])
            return (Us.T @ self.M_matvec(X))/sq[:, None]
        src = self._sources(sites)
        v0 = numpy.array([sq*(Us.T @ u) for u in src]).T          # (nk, nsrc)
        nrm2 = numpy.sum(v0*v0, axis=0)
        nsrc = v0.shape[1]
        Vs = [[v0[:, s]/numpy.sqrt(nrm2[s])] for s in range(nsrc)]
        A = [[] for _ in range(nsrc)]; B = [[] for _ in range(nsrc)]
        active = list(range(nsrc))
        for k in range(kmax):
            W = Hmul(numpy.array([Vs[s][-1] for s in active]).T)
            still = []
            for c, s in enumerate(active):
                w = W[:, c]
                A[s].append(Vs[s][-1] @ w)
                for q in Vs[s]:
                    w = w - (q @ w)*q
                for q in Vs[s]:
                    w = w - (q @ w)*q
                bk = numpy.linalg.norm(w)
                if bk > tol and k < kmax - 1:
                    B[s].append(bk); Vs[s].append(w/bk); still.append(s)
            active = still
            if not active:
                break
        res = []
        for s in range(nsrc):
            a = numpy.array(A[s]); b = numpy.array(B[s][:len(a) - 1])
            e, Q = numpy.linalg.eigh(numpy.diag(a) + numpy.diag(b, 1) + numpy.diag(b, -1))
            res.append((e, nrm2[s]*Q[0]**2))
        return res

    @staticmethod
    def spectral(poles, w, eta):
        z = numpy.asarray(w) + 1j*eta
        return numpy.mean([-numpy.sum(wt[None, :]/(z[:, None] - e[None, :]), axis=1).imag/numpy.pi
                           for e, wt in poles], axis=0)

    def kernel(self, w, eta=0.1, method='dense', sites=None, **kw):
        """local (site-averaged, spin-up) spectral function on frequencies w with broadening eta."""
        poles = self.poles_dense(sites) if method == 'dense' else self.poles_lanczos(sites, **kw)
        return self.spectral(poles, w, eta)
