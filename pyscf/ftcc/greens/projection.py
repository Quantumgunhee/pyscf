"""Projection-based real-frequency Green's function from FT-CC density matrices.

Hermitian (Mori-type) projection with the thermal inner product <X|Y> = Tr[rho {X^+, Y}], under which the Liouvillian
L X = [K, X] is self-adjoint for a stationary rho:
    G_A(z) = b^+ (z S - M)^-1 b,  S_ij = <O_i|O_j>,  M_ij = <O_i|L O_j>,  b = <O|A^+>,
over creation-type strings O of rank 1 (c+_p) and rank 3 (c+_a c+_b c_i, a < b), spin-filtered (Delta S_z = +1/2).
Thermal expectation values use the cumulant-truncated functional of the FT-CCSD Lambda-based 1-RDM and 2-cumulant
(natural-orbital basis), evaluated by symbolic Wick contraction (_wick.py). Real poles and positive weights: causal.

Solvers
  auto     : kernel default. Full diagonalization for L <= 10 spatial orbitals, otherwise iterative
             Lanczos with adaptive LOBPCG and PCG preconditioners.
  dense    : S and M stored; one generalized Hermitian eigendecomposition gives all poles (O(m^9), reference).
  lanczos  : generalized Lanczos for S^-1 M in the S-inner product. By default neither S nor M is stored.
             S uses exact spin-resolved pair contractions and M uses compiled Wick terms. One chain per source,
             all chains in lockstep; one solve with S per step by preconditioned conjugate gradients (PCG).
             Cost O(k (1 + n_cg) m^5) per source, memory O(k m^3) per source. k steps reproduce the first 2k spectral
             moments of the projection. (metric='dense' keeps the earlier S^-1/2 variant, which eigendecomposes S.)

Iterative metric (see studies/greens/GF_EOM_PROJECTION_THEORY.md, sec. 4.8 and 6.5). The rank-3 strings are taken
normal-ordered with respect to the Gaussian with the natural occupations n,
    {a+ b+ i} = a+ b+ i - n_b delta_bi a+ + n_a delta_ai b+     (x = T y, T sparse unit-triangular),
in which the lambda = 0 part of S is exactly diagonal, D_abi = (1-n_a)(1-n_b) n_i + n_a n_b (1-n_i), D_p = 1, and
S - D is linear in the 2-cumulant. Hence
  * D^-1 preconditions the solves with S, optionally with an adaptive spectral correction;
  * strings with D_abi < prune_tol (Pauli-blocked in both orderings: near-null directions) are dropped a priori;
    as T -> 0 the kept rank-3 set is exactly 2p1h + 2h1p;
  * negative directions of S (cumulant errors violating T2') are found matrix-free (LOBPCG) as the lowest
    eigenpairs of S y = mu G y and deflated with a G-orthogonal projector; negative curvature met later raises.
    deflate_metric='raw' (G = T^T T) removes exactly the subspace the dense path removes (Euclidean eigenvectors
    of S in the raw string basis); 'gaussian' (G = D) is invariant to rescaling the strings. When many directions
    are negative the projected spectrum depends on this choice: a symptom of density matrices unfit for the
    Hermitian projection. More than fail_bad_frac (25%) of the space negative raises IndefiniteMetricError.
"""
import itertools
import time
import warnings
import numpy
import scipy.linalg
import scipy.sparse
import scipy.sparse.linalg
from pyscf.ftcc.thc import THCFTCCSD
from . import _thc_projection
from ._metric import SpinMetric
from ._spectral import adaptive_pinv, screening_pinv
from pyscf.ftcc.greens._wick import canonical_terms, Evaluator, CompiledTerms, WickCacheLimitError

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


class IndefiniteMetricError(RuntimeError):
    """the projected overlap S has negative directions the solver was not told to deflate."""


class ProjectionGF:
    """cc: converged FT-CCSD object (FTGCCSD, FTUCCSD, FTRCCSD or THCFTCCSD; rdm12() in the spin-orbital basis, alpha then
    beta; S_z-conserving Hamiltonian).

    THCFTCCSD inputs use rotated spin factors directly for both dense and
    iterative projections. Cost depends on the number of nonzero factor pairs.
    The density cumulant is still dense. By default S_matvec caches exact
    particle-particle and particle-hole blocks. A cache_cap below four or
    explicit cache_memory budget selects the memory-limited Wick path.

    cache_cap: maximum free-index count for precomputed Wick contractions.
    cache_memory: optional budget in MB for compiler-managed arrays.
        The compiler reduces the cap per block and falls back to per-term
        products if necessary. Input tensors, dense matrices and contraction
        workspaces are outside this budget. None uses the requested cap
        with cross-block reuse and no byte limit.
    """
    small_space = 64        # iterative metric: below this dimension the negative directions are found by dense eigh
    compiled = True         # False selects the per-term Wick reference for both products

    def __init__(self, cc, rdms=None, log=print, *, cache_cap=4, cache_memory=None):
        self.cc, self.log = cc, log
        if not isinstance(cache_cap, (int, numpy.integer)) or cache_cap < 0:
            raise ValueError("cache_cap must be a nonnegative integer")
        if cache_memory is not None and (not numpy.isfinite(cache_memory) or cache_memory < 0):
            raise ValueError("cache_memory must be nonnegative and finite")
        self._spin_metric = None
        self.cache_cap = cache_cap
        self._cache_bytes = None if cache_memory is None else int(cache_memory*1e6)
        self._thc = isinstance(cc, THCFTCCSD)
        if self._thc:
            L, m = len(cc.h), 2*len(cc.h)
            h, mu = numpy.kron(numpy.eye(2), cc.h), cc.mu
        else:
            ham = cc.ham
            L, m = ham.nspatial, ham.nso
            h, mu = ham.h, ham.mu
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
        hn, G2n = U.T @ h @ U, rot4(G2)
        Vn = None if self._thc else rot4(ham.eri)
        D = numpy.diag(n)
        L2 = G2n - (numpy.einsum('pr,qs->pqrs', D, D) - numpy.einsum('ps,qr->pqrs', D, D))
        self.L, self.m, self.U, self.n = L, m, U, n
        self.ev = Evaluator(n, L2, hn - mu*numpy.eye(m), Vn, L)
        if self._thc:
            self._pairs = list(_thc_projection.vertices(cc, U, self.ev))
        # basis
        bas = [(1, (p,)) for p in range(L)]
        for a, b in itertools.combinations(range(m), 2):
            for i in range(m):
                if _spat((a, b, i), L) in ('uuu', 'udd'):
                    bas.append((3, (a, b, i)))
        self.bas = bas
        self._blocks = {}
        for r in (1, 3):
            for px in PATTERNS[r]:
                self._blocks[(r, px)] = self._make_block_index(r, px)
        self._terms()
        self.S = None; self.M = None
        self.dropped = self.pruned = 0

    def _terms(self):
        t0 = time.time()
        self.Sterms, self.Mterms = {}, {}
        for rx in (1, 3):
            for ry in (1, 3):
                X = LABELS[rx]; Y = tuple(l.replace('x', 'y') for l in LABELS[ry]); ext = list(X) + list(Y)
                self.Sterms[(rx, ry)] = canonical_terms([(_slots_dag(X) + _slots_op(Y), [], 1.0),
                                                         (_slots_op(Y) + _slots_dag(X), [], 1.0)], ext)
                if self._thc:
                    self.Mterms[rx, ry] = _thc_projection.moment_terms(_slots_dag(X), _slots_op(Y), self._pairs)
                    continue
                jobs = []
                for ks, kc, pf in KPARTS:
                    jobs += [(_slots_dag(X) + ks + _slots_op(Y), kc, pf), (_slots_dag(X) + _slots_op(Y) + ks, kc, -pf),
                             (ks + _slots_op(Y) + _slots_dag(X), kc, pf), (_slots_op(Y) + ks + _slots_dag(X), kc, -pf)]
                self.Mterms[(rx, ry)] = canonical_terms(jobs, ext, connect=({'s', 't', 'u', 'v'}, set(Y)))
        self.log(f"  projection GF: {len(self.bas)} operators; symbolic terms built ({time.time() - t0:.1f} s)")

    def _block_index(self, rx, px):
        return self._blocks[(rx, px)]

    def _make_block_index(self, rx, px):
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
                            block = terms[rx, ry]
                            if self._thc and w == 'M':
                                block = dict(_thc_projection.spin_filter(block, dict(zip(ext, px + py))))
                            T = self.ev.eval_terms(block, ext, px + py)
                            mats[w][numpy.ix_(I, J)] = T[idx]
        for w in which:
            A = 0.5*(mats[w] + mats[w].T)
            setattr(self, w, A)
        self.log(f"  projection GF: dense {'+'.join(which)} built ({time.time() - t0:.1f} s)")
        return self

    def _matvec(self, which, x):
        """Hermitized (A + A^T)/2 x for A = S or M without storing A; x is (nb,) or a batch (nb, k)."""
        single = x.ndim == 1
        x = x[:, None] if single else x
        terms = self.Sterms if which == 'S' else self.Mterms
        y = numpy.zeros((len(self.bas), x.shape[1]))
        for rx in (1, 3):
            for ry in (1, 3):
                X = LABELS[rx]; Y = tuple(l.replace('x', 'y') for l in LABELS[ry])
                for px in PATTERNS[rx]:
                    for py in PATTERNS[ry]:
                        I, xs = self._block_index(rx, px); J, ys = self._block_index(ry, py)
                        if not I or not J:
                            continue
                        key = (which, rx, ry, px, py)
                        xY = numpy.zeros((self.L,)*len(Y) + (x.shape[1],))
                        xY[tuple(ys.T)] = x[J]
                        out = self._apply_terms(terms[(rx, ry)], X, Y, px, py, xY, key, False)
                        y[I] += 0.5*out[tuple(xs.T)]
                        xX = numpy.zeros((self.L,)*len(X) + (x.shape[1],))
                        xX[tuple(xs.T)] = x[I]
                        outT = self._apply_terms(terms[(rx, ry)], X, Y, px, py, xX, key, True)
                        y[J] += 0.5*outT[tuple(ys.T)]
        self._piece_cache = {}                           # only needed while compiling
        return y[:, 0] if single else y

    def _apply_terms(self, terms, X, Y, px, py, xin, key, transpose):
        cached = getattr(self, '_compiled', {}).get(key + (transpose,))
        if self._thc and key[0] == 'M' and (not self.compiled or cached is None):
            terms = dict(_thc_projection.spin_filter(terms, dict(zip(X + Y, px + py))))
        if not self.compiled:
            return self.ev.matvec_terms(terms, X, Y, px, py, xin, key=key, transpose=transpose)
        if not hasattr(self, '_compiled'):
            self._compiled = {}
        ck = key + (transpose,)
        if ck not in self._compiled:
            args = (self.ev, terms, X, Y, px, py)
            compiler = _thc_projection.MomentBlock if self._thc and key[0] == 'M' else CompiledTerms
            if self._cache_bytes is None:
                self._compiled[ck] = compiler(*args, transpose=transpose, cap=self.cache_cap,
                                              cache=self.__dict__.setdefault('_piece_cache', {}))
            else:
                remaining = self._cache_bytes - self.compiled_nbytes()
                block = None
                if remaining > 0:
                    for cap in range(self.cache_cap, -1, -1):
                        try:
                            block = compiler(*args, transpose=transpose, cap=cap, max_bytes=remaining)
                        except WickCacheLimitError:
                            continue
                        # A contraction can return a view backed by a larger array.
                        self._compiled[ck] = block
                        if self.compiled_nbytes() > self._cache_bytes:
                            del self._compiled[ck]
                            block = None
                            continue
                        break
                self._compiled[ck] = block
        if self._compiled[ck] is None:
            return self.ev.matvec_terms(terms, X, Y, px, py, xin, key=key, transpose=transpose)
        out = numpy.zeros((self.L,)*len(Y if transpose else X) + xin.shape[-1:])
        return self._compiled[ck](xin, out)

    def compiled_nbytes(self):
        """Bytes in cached metric blocks and Wick intermediates, excluding input tensors."""
        def owner(a):
            while isinstance(a.base, numpy.ndarray):
                a = a.base
            return a

        base = {id(owner(a)) for a in self.ev.T.values() if isinstance(a, numpy.ndarray)}
        own = {}
        for c in getattr(self, '_compiled', {}).values():
            if c is None:
                continue
            for g in c.groups:
                for o in g[1]:
                    b = owner(o)
                    if id(b) not in base:
                        own[id(b)] = b.nbytes
        return sum(own.values()) + (self._spin_metric.nbytes if self._spin_metric is not None else 0)

    def M_matvec(self, x):
        """Hermitized (M + M^T)/2 x without storing M; x is (nb,) or a batch (nb, k)."""
        return self._matvec('M', x)

    def S_matvec(self, x):
        """Hermitized (S + S^T)/2 x without storing S; x is (nb,) or a batch (nb, k)."""
        if self.compiled and self.cache_cap >= 4 and self._cache_bytes is None:
            if self._spin_metric is None:
                self._spin_metric = SpinMetric(self)
            return self._spin_metric(x)
        return self._matvec('S', x)

    # ------------------------------------------------------------------ iterative metric
    def gaussian_metric(self):
        """D (diagonal of the Gaussian part of S in the normal-ordered basis) and the sparse change of basis T
        (x = T y; column of rank-3 string (a,b,i): e_abi - n_b delta_bi e_a + n_a delta_ai e_b)."""
        n, nb = self.n, len(self.bas)
        i1 = {X[0]: k for k, (r, X) in enumerate(self.bas) if r == 1}
        D = numpy.ones(nb)
        rows, cols, vals = list(range(nb)), list(range(nb)), [1.0]*nb
        for k, (r, X) in enumerate(self.bas):
            if r != 3:
                continue
            a, b, i = X
            D[k] = (1 - n[a])*(1 - n[b])*n[i] + n[a]*n[b]*(1 - n[i])
            if b == i:
                rows.append(i1[a]); cols.append(k); vals.append(-n[b])
            if a == i:
                rows.append(i1[b]); cols.append(k); vals.append(n[a])
        T = scipy.sparse.csr_matrix((vals, (rows, cols)), shape=(nb, nb))
        return D, T

    def _iterative_space(self, prune_tol):
        """kept normal-ordered coordinates and the operators on them: S_K = T_K^T S T_K, M_K = T_K^T M T_K."""
        D, T = self.gaussian_metric()
        rank = numpy.array([r for r, _ in self.bas])
        keep = (rank == 1) | (D >= prune_tol)
        self.pruned = int((~keep).sum())
        TK = T[:, numpy.flatnonzero(keep)].tocsc()
        self._TK = TK
        TKt = TK.T.tocsr()
        DK = D[keep]
        Sop = lambda Y: TKt @ self.S_matvec(TK @ Y)
        Mop = lambda Y: TKt @ self.M_matvec(TK @ Y)
        return keep, DK, Sop, Mop

    def _metric_search(self, DK, Sop, Gm, tol, nev, nmax, pinv):
        """LOBPCG with guard vectors for degenerate multiplets and bounded restarts."""
        n = len(DK)
        op = scipy.sparse.linalg.LinearOperator((n, n), matvec=lambda v: Sop(v.reshape(n, -1)).ravel(),
                                               matmat=Sop, dtype=float)
        pre = scipy.sparse.linalg.LinearOperator((n, n), matvec=lambda v: pinv(v.reshape(n, 1)).ravel(),
                                                matmat=pinv, dtype=float)
        rng = numpy.random.default_rng(7)
        retries = 0
        guard = 4
        while True:
            nblk = min(nev + guard, n // 3)
            self.lobpcg_info['blocks'].append(nblk)
            try:
                with warnings.catch_warnings():
                    # Unused positive guard vectors may not converge. Check
                    # residuals of the eigenvectors we actually deflate below.
                    warnings.simplefilter('ignore', UserWarning)
                    # SciPy can emit this on every internal orthogonalization
                    # near convergence. Independently check the Ritz pairs below.
                    warnings.filterwarnings('ignore', message='An ill-conditioned matrix detected',
                                            category=scipy.linalg.LinAlgWarning,
                                            module=r'scipy\.sparse\.linalg\..*lobpcg')
                    mu, Z = scipy.sparse.linalg.lobpcg(op, rng.standard_normal((n, nblk)), B=Gm, M=pre,
                                                      largest=False, tol=1e-10, maxiter=2000)
                order = numpy.argsort(mu)
                mu, Z = mu[order], Z[:, order]
                GZ = Gm @ Z
                res = numpy.linalg.norm(Sop(Z) - GZ*mu, axis=0)
                if not numpy.isfinite(mu).all() or not numpy.isfinite(res).all():
                    raise numpy.linalg.LinAlgError("nonfinite metric eigenpairs")
                bad = mu < tol
                error = res[bad].max(initial=0)
                if error > 1e-6:
                    raise numpy.linalg.LinAlgError(f"metric eigenpair residual {error:.2e}")
                if bad.any():
                    # A dependent set cannot define a metric projector.
                    numpy.linalg.cholesky(Z[:, bad].T @ GZ[:, bad])
            except numpy.linalg.LinAlgError as exc:
                if retries >= 2 or nblk >= min(nmax + guard, n // 3):
                    raise IndefiniteMetricError(
                        f"the search for negative directions of S did not converge "
                        f"(block size {nblk}, {exc})") from exc
                # Restart with a wider block. Reset the seed so a retry is
                # reproducible by setting deflate_nev to the logged size.
                retries += 1
                nev = min(nmax, 24 if nev < 24 else nev + max(16, nev//2))
                rng = numpy.random.default_rng(7)
                self.log(f"  metric search: {exc}, retrying with {nev} requested eigenpairs")
                continue
            if bad.sum() <= len(mu) - guard or nev >= nmax:
                return mu, Z
            # A full block may miss part of a degenerate multiplet. This
            # is ordinary search growth and does not consume a retry.
            nev = min(2*nev, nmax)

    def _deflation(self, DK, Sop, tol, G=None, nev0=6, max_frac=0.01, fail_frac=0.25, deflate=True,
                   lobpcg_precond='diagonal', lobpcg_sketch_tol=.6, lobpcg_max_rank=1024):
        """directions with S y = mu G y, mu < tol (G: diagonal DK if None, else a sparse SPD matrix); returns
        G-orthonormal Q (or None). More than max_frac of the space: warning; more than fail_frac: error.
        G = D (Gaussian metric) is invariant to rescaling the strings; G = T^T T removes exactly the Euclidean
        negative/near-null eigenvectors of S in the raw string basis, i.e. the dense path's subspace."""
        nK = len(DK)
        Gm = scipy.sparse.diags(DK) if G is None else G
        if not isinstance(nev0, (int, numpy.integer)) or nev0 < 1:
            raise ValueError("deflate_nev must be a positive integer")
        if lobpcg_precond not in ('diagonal', 'spectral', 'adaptive'):
            raise ValueError("lobpcg_precond must be 'diagonal', 'spectral' or 'adaptive'")
        if not isinstance(lobpcg_max_rank, (int, numpy.integer)) or lobpcg_max_rank < 1:
            raise ValueError("lobpcg_max_rank must be a positive integer")
        if not 0 < lobpcg_sketch_tol < 1:
            raise ValueError("lobpcg_sketch_tol must be between zero and one")
        self.lobpcg_info = dict(width=0, estimate=0, tail=[], blocks=[])
        if nK <= self.small_space:
            mu, Z = scipy.linalg.eigh(Sop(numpy.eye(nK)), Gm.toarray())
        else:
            nev = min(nev0, nK)
            nmax = min(max(nev, int(fail_frac*nK) + 1), nK)
            pinv = lambda r: r/DK[:, None]
            if lobpcg_precond != 'diagonal':
                adaptive = lobpcg_precond == 'adaptive'
                limit = lobpcg_max_rank if adaptive else min(6*self.L, lobpcg_max_rank)
                pinv, info = screening_pinv(Sop, DK, Gm, tol, limit, lobpcg_sketch_tol if adaptive else None)
                self.lobpcg_info.update(info)
                if info['width']:
                    # Reserve four guards plus two extra slots for missed modes.
                    # Keep the heuristic below SciPy's dense fallback threshold.
                    suggested = min(max(self.L-4, info['estimate']+2), nK//5-4)
                    nev = min(nmax, max(nev, suggested))
                self.log(f"  LOBPCG sketch: width {info['width']}, estimated negative count {info['estimate']}")
            mu, Z = self._metric_search(DK, Sop, Gm, tol, nev, nmax, pinv)
        bad = mu < tol
        nbad = int(bad.sum())
        self.metric_min = float(mu.min())
        if nbad == 0:
            return None
        if nbad > fail_frac*nK or (nK > self.small_space and bad.sum() > len(mu) - 4):
            raise IndefiniteMetricError(
                f"at least {nbad} negative/near-null directions of S (> {fail_frac:.0%} of the space): the density "
                "matrices are unfit for a Hermitian projection; use the dense path or better density matrices")
        if not deflate:
            raise IndefiniteMetricError(f"S has {nbad} directions below {tol:g} (lowest {mu.min():.3e}); "
                                        "pass deflate=True or use method='dense'")
        if nbad > max_frac*nK:
            warnings.warn(f"{nbad} directions of S deflated (> {max_frac:.0%} of the space); results depend on the "
                          "deflation metric; consider better density matrices")
        Q = Z[:, bad]
        Q = Q @ numpy.linalg.inv(numpy.linalg.cholesky(Q.T @ (Gm @ Q))).T      # exact G-orthonormality
        return Q

    @staticmethod
    def _pcg(Sop, Pinv, W, tol, maxit, DK, curv_tol=1e-8, stall=50):
        """batched preconditioned CG for S X = W (columns independent). Curvature p^T S p is judged relative to
        p^T D p: below -curv_tol raises (S indefinite on the kept space); at roundoff level, or when the residual
        has not dropped by 10% in `stall` iterations, the column has reached its attainable accuracy and stops."""
        X = numpy.zeros_like(W); R = W.copy(); Z = Pinv(R); P = Z.copy()
        rz = numpy.einsum('ij,ij->j', R, Z)
        nrm = numpy.linalg.norm(W, axis=0)
        its = numpy.zeros(W.shape[1], dtype=int)
        best = nrm.copy(); last = numpy.zeros(W.shape[1], dtype=int)
        active = numpy.flatnonzero(nrm > 0)
        for it in range(maxit):
            if active.size == 0:
                break
            Pa = P[:, active]
            SP = Sop(Pa)
            curv = numpy.einsum('ij,ij->j', Pa, SP)
            rel = curv/numpy.einsum('ij,ij->j', Pa, DK[:, None]*Pa)
            if numpy.any(rel < -curv_tol):
                raise IndefiniteMetricError("negative curvature in the conjugate-gradient solve with S: S is "
                                            "indefinite on the kept space")
            ok = (rel > 1e-14) & (rz[active] > 0)
            active, Pa, SP, curv = active[ok], Pa[:, ok], SP[:, ok], curv[ok]
            if active.size == 0:
                break
            al = rz[active]/curv
            X[:, active] += al*Pa
            R[:, active] -= al*SP
            its[active] += 1
            rn = numpy.linalg.norm(R[:, active], axis=0)
            improved = rn < 0.9*best[active]
            best[active[improved]] = rn[improved]; last[active[improved]] = it
            done = (rn < tol*nrm[active]) | (it - last[active] > stall)
            Za = Pinv(R[:, active])
            rz2 = numpy.einsum('ij,ij->j', R[:, active], Za)
            with numpy.errstate(divide='ignore', invalid='ignore'):
                bet = numpy.where(rz[active] > 0, rz2/rz[active], 0.0)
            P[:, active] = Za + bet*Pa
            rz[active] = rz2
            done |= ~numpy.isfinite(rz2) | (rz2 <= 0)
            active = active[~done]
        with numpy.errstate(divide='ignore', invalid='ignore'):
            relres = numpy.where(nrm > 0, best/nrm, 0.0)
        return X, its, relres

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

    def poles_lanczos(self, sites=None, kmax=200, tol=1e-10, metric='iterative', **kw):
        """Lanczos poles and weights per source. metric='iterative' (default): generalized Lanczos with PCG, no
        dense S (keywords prune_tol, cg_tol, cg_maxit, deflate, deflate_tol, deflate_metric, max_bad_frac,
        fail_bad_frac). deflate_nev sets the initial number of requested metric eigenpairs (default 6).
        The block grows to cover negative multiplets. Unconverged searches restart up to twice with
        wider blocks, keeping the same tolerances.
        lobpcg_precond='spectral' builds a regularized inverse from 6L sketch vectors. 'adaptive'
        grows in blocks of 32 until the estimated remaining scaled correction norm falls below
        lobpcg_sketch_tol (default 0.6). Both cap width at lobpcg_max_rank (1024), can increase
        the initial deflate_nev, and record width, estimated count, tail estimates and search
        blocks in lobpcg_info. The default 'diagonal' skips sketching. The screening cutoff
        deflate_tol is independent of the sketch tolerance.
        pcg_precond='diagonal' uses the Gaussian diagonal. 'adaptive' adds a fixed spectral correction
        shared by all sources and steps. Two pilot solves target cg_tol within 16 iterations, growing
        the sketch up to pcg_max_rank (default 1024). Setup uses O(len(DK) * sketch width) memory.
        pcg_info records width, retained rank and pilot residuals. For adaptive solves max_relres
        records the largest recomputed relative residual. cg_maxit governs actual solves.
        metric='dense' diagonalizes S before Hermitian Lanczos.
        metric='cholesky': factor positive definite S = L L^T and apply L^-1 M L^-T,
        keeping M matrix-free. The dense metric requires O(m^6) storage."""
        if metric == 'dense':
            return self._poles_lanczos_dense_metric(sites, kmax, tol)
        if metric == 'cholesky':
            return self._poles_lanczos_cholesky(sites, kmax, tol)
        if metric == 'iterative':
            return self._poles_glanczos(sites, kmax, tol, **kw)
        raise ValueError("metric must be 'iterative', 'dense', or 'cholesky'")

    def _poles_glanczos(self, sites=None, kmax=200, tol=1e-10, prune_tol=1e-8, cg_tol=1e-10, cg_maxit=1000,
                        deflate=True, deflate_tol=1e-8, deflate_metric='raw', max_bad_frac=0.01,
                        fail_bad_frac=0.25, deflate_nev=6, pcg_precond='diagonal', pcg_max_rank=1024,
                        lobpcg_precond='diagonal', lobpcg_sketch_tol=.6, lobpcg_max_rank=1024):
        if pcg_precond not in ('diagonal', 'adaptive'):
            raise ValueError("pcg_precond must be 'diagonal' or 'adaptive'")
        if not isinstance(pcg_max_rank, (int, numpy.integer)) or pcg_max_rank < 1:
            raise ValueError("pcg_max_rank must be a positive integer")
        self.pcg_info = dict(width=0, rank=0, residuals=[])
        t0 = time.time()
        keep, DK, Sop0, Mop0 = self._iterative_space(prune_tol)
        if deflate_metric == 'gaussian':
            G = None
        elif deflate_metric == 'raw':
            G = (self._TK.T @ self._TK).tocsr()
        else:
            raise ValueError("deflate_metric: 'gaussian' or 'raw'")
        Q = self._deflation(DK, Sop0, deflate_tol, G=G, nev0=deflate_nev, max_frac=max_bad_frac,
                            fail_frac=fail_bad_frac, deflate=deflate, lobpcg_precond=lobpcg_precond,
                            lobpcg_sketch_tol=lobpcg_sketch_tol, lobpcg_max_rank=lobpcg_max_rank)
        self.dropped = 0 if Q is None else Q.shape[1]
        if Q is None:
            Sop, Mop = Sop0, Mop0
            Pinv = lambda R: R/DK[:, None]
            proj = projT = lambda Y: Y
        else:
            DQ = DK[:, None]*Q if G is None else G @ Q
            proj = lambda Y: Y - Q @ (DQ.T @ Y)            # G-orthogonal projector onto the complement of Q
            projT = lambda Y: Y - DQ @ (Q.T @ Y)
            Sop = lambda Y: projT(Sop0(proj(Y)))
            Mop = lambda Y: projT(Mop0(proj(Y)))
            Pinv = lambda R: proj(projT(R)/DK[:, None])
        if pcg_precond == 'adaptive' and kmax > 1:
            Pinv, self.pcg_info = adaptive_pinv(Sop, Pinv, proj, projT, DK, Q, self._pcg, cg_tol, pcg_max_rank)
            self.pcg_info['max_relres'] = 0.
            self.log(f"  adaptive PCG: width {self.pcg_info['width']}, rank {self.pcg_info['rank']}, "
                     f"best pilot residual {min(self.pcg_info['residuals']):.2e}")
        src = numpy.array(self._sources(sites)).T[keep]         # rank-1 strings are unchanged by T
        V0 = proj(src)
        SV0 = Sop(V0)
        nrm2 = numpy.einsum('ij,ij->j', V0, SV0)
        if numpy.any(nrm2 <= 0):
            raise IndefiniteMetricError("non-positive S-norm of a source vector")
        nsrc = V0.shape[1]
        sq = numpy.sqrt(nrm2)
        V = [[V0[:, s]/sq[s]] for s in range(nsrc)]
        SV = [[SV0[:, s]/sq[s]] for s in range(nsrc)]
        A = [[] for _ in range(nsrc)]; B = [[] for _ in range(nsrc)]
        active = list(range(nsrc))
        self.cg_iters = []
        poor = []
        for k in range(kmax):
            W = Mop(numpy.array([V[s][-1] for s in active]).T)
            for c, s in enumerate(active):
                w = W[:, c]
                a = V[s][-1] @ w
                A[s].append(a)
                w = w - a*SV[s][-1]
                if B[s]:
                    w = w - B[s][-1]*SV[s][-2]
                for _ in range(2):                         # full reorthogonalization in the S-inner product
                    for q, Sq in zip(V[s], SV[s]):
                        w = w - Sq*(q @ w)
                W[:, c] = w
            if k == kmax - 1:
                break
            R, its, relres = self._pcg(Sop, Pinv, W, cg_tol, cg_maxit, DK)
            if pcg_precond == 'adaptive':
                # The recurrent residual can drift in ill-conditioned solves.
                norm = numpy.linalg.norm(W, axis=0)
                relres = numpy.linalg.norm(Sop(R) - W, axis=0)/numpy.where(norm > 0, norm, 1.)
                self.pcg_info['max_relres'] = max(self.pcg_info['max_relres'], float(relres.max()))
            self.cg_iters.append(its)
            still = []
            for c, s in enumerate(active):
                b2 = R[:, c] @ W[:, c]
                # a poorly solved column matters only if it continues the recursion (not at Krylov exhaustion)
                if relres[c] > 1e-6 and b2 > (1e-6*max(B[s] + [1.0]))**2:
                    poor.append(relres[c])
                if b2 < -tol**2:
                    raise IndefiniteMetricError("negative S-norm in the Lanczos recursion: S is indefinite on the "
                                                "Krylov space")
                if b2 > tol**2:
                    b = numpy.sqrt(b2)
                    B[s].append(b); V[s].append(R[:, c]/b); SV[s].append(W[:, c]/b); still.append(s)
            active = still
            if not active:
                break
        res = []
        for s in range(nsrc):
            a = numpy.array(A[s]); b = numpy.array(B[s][:len(a) - 1])
            e, Qt = numpy.linalg.eigh(numpy.diag(a) + numpy.diag(b, 1) + numpy.diag(b, -1))
            res.append((e, nrm2[s]*Qt[0]**2))
        if poor:
            warnings.warn(f"PCG reached only relative residual {max(poor):.1e} in {len(poor)} Lanczos steps; the "
                          "metric is ill-conditioned on the kept space (raise prune_tol or deflate_tol)")
        its = numpy.concatenate(self.cg_iters) if self.cg_iters else numpy.zeros(1)
        self.log(f"  projection GF (iterative metric): compiled intermediates {self.compiled_nbytes()/1e6:.0f} MB")
        self.log(f"  projection GF (iterative metric): kept {len(DK)} of {len(self.bas)} (pruned {self.pruned}, "
                 f"deflated {self.dropped}); {max(len(a) for a in A)} Lanczos steps; PCG iterations mean "
                 f"{its.mean():.1f} max {its.max()} ({time.time() - t0:.1f} s)")
        return res

    def _poles_lanczos_dense_metric(self, sites=None, kmax=200, tol=1e-10):
        """Hermitian Lanczos (full reorthogonalization) on S^-1/2 M S^-1/2, one chain per source operator,
        all chains advanced in lockstep with one batched matrix-free M x per step (dense S: O(m^9))."""
        Us, es = self._orthonormalizer()
        sq = numpy.sqrt(es)

        def Hmul(Vb):                                  # batch (nk, k) in the kept S eigenbasis
            X = Us @ (Vb/sq[:, None])
            return (Us.T @ self.M_matvec(X))/sq[:, None]
        src = self._sources(sites)
        v0 = numpy.array([sq*(Us.T @ u) for u in src]).T          # (nk, nsrc)
        return self._lanczos_orthonormal(Hmul, v0, kmax, tol)

    def _poles_lanczos_cholesky(self, sites, kmax, tol):
        if self.S is None:
            self.build(which=('S',))
        try:
            L = scipy.linalg.cholesky(self.S, lower=True, check_finite=False)
        except scipy.linalg.LinAlgError as err:
            raise IndefiniteMetricError(
                "Cholesky requires a positive definite overlap S. Use metric='dense' "
                "or metric='iterative' to remove nonpositive directions."
            ) from err

        def Hmul(v):
            x = scipy.linalg.solve_triangular(L, v, lower=True, trans='T', check_finite=False)
            return scipy.linalg.solve_triangular(L, self.M_matvec(x), lower=True, check_finite=False)

        self.dropped = self.pruned = 0
        return self._lanczos_orthonormal(Hmul, L.T @ numpy.array(self._sources(sites)).T, kmax, tol)

    @staticmethod
    def _lanczos_orthonormal(Hmul, v0, kmax, tol):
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

    def kernel(self, w, eta=0.1, method='auto', sites=None, **kw):
        """Local (site-averaged, spin-up) spectral function at frequencies w with broadening eta.

        By default, use full diagonalization through 10 spatial orbitals. Above 10,
        use iterative Lanczos with adaptive LOBPCG and PCG unless overridden in kw.
        Explicit 'dense' and 'lanczos' select poles_dense and poles_lanczos with
        their own defaults. Lanczos keywords apply only when Lanczos is selected.
        """
        if method == 'auto':
            method = 'dense' if self.L <= 10 else 'lanczos'
            if method == 'lanczos' and kw.get('metric', 'iterative') == 'iterative':
                kw.setdefault('lobpcg_precond', 'adaptive')
                kw.setdefault('pcg_precond', 'adaptive')
        if method == 'dense':
            poles = self.poles_dense(sites)
        elif method == 'lanczos':
            poles = self.poles_lanczos(sites, **kw)
        else:
            raise ValueError("method must be 'auto', 'dense', or 'lanczos'")
        return self.spectral(poles, w, eta)
