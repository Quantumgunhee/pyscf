"""FT-CCSD with spatial THC integrals and dense spin-orbital T1, T2.

Real (pq|rs) = sum_PQ X[p,P] X[q,P] Z[P,Q] X[r,Q] X[s,Q] in chemist's
notation. No ERI blocks are formed. The spin-orbital convention and marching
equations are those of pyscf.ftcc.FTGCCSD.
"""
import ctypes
from functools import cached_property, lru_cache
from itertools import combinations

import numpy as np
from pyscf import lib as pyscf_lib
from pyscf.ftcc import marching, quadrature, thermal
from pyscf.ftcc.hamiltonian import FTHamiltonian


@lru_cache(maxsize=1)
def _native_library():
    """Older builds of libftcc can still run the NumPy implementation."""
    try:
        lib = pyscf_lib.load_library('libftcc')
        functions = [(lib.FTCCthc_project, 5), (lib.FTCCthc_accumulate, 9), (lib.FTCCthc_reflect, 1)]
    except (OSError, AttributeError):
        return None
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=('C_CONTIGUOUS', 'ALIGNED'))
    for fn, count in functions:
        fn.argtypes = [ctypes.c_int] + [array]*count
        fn.restype = None
    return lib


def onsite_thc(u):
    """Exact (X, Z) for sum_x u[x] n[x,up] n[x,down], including zero-U bath sites."""
    u = _real(u)
    if u.ndim != 1:
        raise ValueError("u must contain one interaction strength per site")
    sites = np.flatnonzero(u)
    x = np.zeros((u.size, sites.size))
    x[sites, np.arange(sites.size)] = 1
    return x, np.diag(u[sites])


def _real(a):
    if np.iscomplexobj(a):
        raise ValueError("only real inputs are supported")
    a = np.asarray(a, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("inputs must be finite")
    return a


def _wedge(rows):
    pair = np.outer(rows[0], rows[1])
    return pair - pair.T


def _cofactor(d):
    # d is a 2x2 density with (annihilation, creation) indices.
    return np.trace(d)*np.eye(2) - d


def _project_legs(lib, t2, o, v):
    if lib is None:
        return np.einsum('abij,pb->paij', t2, v), np.einsum('abij,qj->qabi', t2, o)
    n = len(t2)
    tv = np.zeros((2, n, n, n))
    to = np.empty_like(tv)
    lib.FTCCthc_project(n, t2, v, o, tv, to)
    return tv, to


def _project(lib, t2, o, v):
    tv, to = _project_legs(lib, t2, o, v)
    mixed = np.einsum('paij,qj->pqai', tv, o)
    pp = np.einsum('aij,a->ij', tv[1], v[0])
    hh = np.einsum('abi,i->ab', to[1], o[0])
    return tv, to, mixed, pp, hh


def _intermediates(lib, t1, t2, o, v, u, f):
    a = v - o @ t1.T
    b = o + v @ t1
    h = f + u*_cofactor(v @ t1 @ o.T)
    tv, to, mixed, pp, hh = _project(lib, t2, o, v)
    vv = h.T @ a + u*np.stack((-hh @ v[1], hh @ v[0]))
    oo = h @ b + u*np.stack((pp @ o[1], -pp @ o[0]))
    left, right = _wedge(a) + hh, _wedge(b) + pp
    # Fold the quadratic rings into their linear partners. The crossed
    # products are symmetric under simultaneous (a,b) and (i,j) exchange.
    ring = np.empty_like(mixed)
    for p, q, sign in ((0, 0, 1), (0, 1, -1), (1, 0, -1), (1, 1, 1)):
        ring[p, q] = sign*(np.outer(a[1-q], b[1-p]) + 0.5*mixed[1-p, 1-q])
    return a, b, h, tv, to, mixed, pp, hh, vv, oo, left, right, ring


def _fused_residual(lib, r1, r2, t1, t2, o, v, u, f):
    a, b, h, tv, to, mixed, pp, _, vv, oo, left, right, ring = _intermediates(
        lib, t1, t2, o, v, u, f)
    r1 -= vv.T @ b + np.einsum('qp,pqai->ai', h, mixed)
    r1 -= u*(np.outer(a[0], pp @ o[1]) - np.outer(a[1], pp @ o[0]))
    lib.FTCCthc_accumulate(len(t1), r2, tv, to, vv, oo, u*left, right, mixed, u*ring)


def _pair_residual(r1, r2, t1, t2, o, v, u, f):
    """Add one antisymmetrized vertex u (x ^ y) (x ^ y) and its local Fock term.

    o and v each have two rows (x,y), scaled by hole/particle weights.
    T1 similarity transformation dresses only outgoing particles and incoming
    holes. What remains is the CCD residual for the dressed Hamiltonian.
    """
    a = v - o @ t1.T
    b = o + v @ t1
    h = f + u*_cofactor(v @ t1 @ o.T)

    # Project the second particle or hole first. No contraction has more than
    # four orbital labels, including the nonlinear T2*T2 terms.
    tv = np.einsum('abij,pb->paij', t2, v)
    to = np.einsum('abij,qj->qabi', t2, o)
    mixed = np.einsum('paij,qj->pqai', tv, o)
    pp = np.einsum('aij,a->ij', tv[1], v[0])
    hh = np.einsum('abi,i->ab', to[1], o[0])

    r1 += a.T @ h @ b + np.einsum('qp,pqai->ai', h, mixed)
    r1 += u*(np.outer(a[0], pp @ o[1]) - np.outer(a[1], pp @ o[0])
             - np.outer(hh @ v[1], b[0]) + np.outer(hh @ v[0], b[1]))

    # Bare interaction, particle and hole ladders, and their product.
    r2 += u*np.einsum('ab,ij->abij', _wedge(a) + hh, _wedge(b) + pp)

    # Effective one-body terms, retaining the last factor on the contracted leg.
    vv = a.T @ h + u*np.column_stack((-hh @ v[1], hh @ v[0]))
    oo = h @ b + u*np.stack((pp @ o[1], -pp @ o[0]))
    tmp = np.einsum('bp,paij->abij', vv, tv)
    r2 += tmp - tmp.swapaxes(0, 1)
    tmp = np.einsum('pj,pabi->abij', oo, to)
    r2 -= tmp - tmp.swapaxes(2, 3)

    # Particle-hole rings. Antisymmetrize the two external pairs only once.
    ring = np.einsum('ai,bj->abij', mixed[0, 0], mixed[1, 1])
    ring -= np.einsum('ai,bj->abij', mixed[1, 0], mixed[0, 1])
    for p, q, sign in ((0, 0, 1), (0, 1, -1), (1, 0, -1), (1, 1, 1)):
        ring += np.einsum('ai,bj->abij', mixed[p, q], sign*np.outer(a[1-q], b[1-p]))
    ring -= ring.swapaxes(0, 1)
    r2 += u*(ring - ring.swapaxes(2, 3))


def _pair_adjoint(lib, r1, r2, l1, l2, o, v, u, state):
    """Negative gradient of E + l1:R1 + l2:R2/4 for one spin-factor pair.

    R denotes the unsigned CC equations. Work in particle-first order.
    The doubles gradient is projected onto both antisymmetric index pairs,
    cancelling the conventional factor 1/4 in the Lambda metric.
    """
    a, b, h, tv, to, mixed, _, _, vv, oo, left, right, ring = state
    # Pull back through the two ladder factors and the effective Fock terms.
    gl = (u/4)*np.einsum('abij,ij->ab', l2, right)
    gr = (u/4)*np.einsum('abij,ab->ij', l2, left)
    gv = 0.5*np.einsum('abij,paij->pb', l2, tv)
    go = -0.5*np.einsum('abij,pabi->pj', l2, to)
    ga = oo @ l1.T + h @ gv + 2*np.stack((gl @ a[1], -gl @ a[0]))
    gb = vv @ l1 + h.T @ go + 2*np.stack((gr @ b[1], -gr @ b[0]))
    gh = a @ l1 @ b.T + a @ gv.T + go @ b.T + np.einsum('ai,pqai->qp', l1, mixed)

    # Both copies of mixed contribute equally to the quadratic rings.
    gm = np.einsum('qp,ai->pqai', h, l1, order='C')
    wr = u*np.einsum('abij,pqai->pqbj', l2, mixed)
    gm += u*np.einsum('abij,pqbj->pqai', l2, ring)
    for p, q, sign in ((0, 0, 1), (0, 1, -1), (1, 0, -1), (1, 1, 1)):
        ga[1-q] += sign*(wr[p, q] @ b[1-p])
        gb[1-p] += sign*(wr[p, q].T @ a[1-q])
        gm[1-p, 1-q] += (sign/2)*wr[p, q]

    # E contributes v.T h.T o and u (v0 ^ v1) (o0 ^ o1).
    r1 -= v.T @ (h.T + u*_cofactor(gh)) @ o + v.T @ gb - ga.T @ o
    qa = u*(b @ l1.T + gv)
    pb = u*(a @ l1 + go)
    gq = gl - np.outer(qa[0], v[1]) + np.outer(qa[1], v[0])
    gp = gr + np.outer(pb[0], o[1]) - np.outer(pb[1], o[0])
    # Reuse the forward antisymmetrizer. Fold (gq-gq.T) (o0 ^ o1)
    # into the hole projection before antisymmetrization.
    lv, lo = _project_legs(lib, l2, oo, vv)
    lo[0] += np.einsum('ab,i->abi', gq-gq.T, o[1])
    right_grad = gp-gp.T + u*_wedge(o)
    vo = np.einsum('pb,qj->pqbj', v, o)
    if lib is not None:
        lib.FTCCthc_accumulate(len(l1), r2, lv, lo, v, o, _wedge(v), right_grad, gm, vo)
    else:
        r2 -= np.einsum('ab,ij->abij', _wedge(v), right_grad)
        tmp = np.einsum('bp,paij->abij', v.T, lv)
        r2 -= tmp - tmp.swapaxes(0, 1)
        tmp = np.einsum('pj,pabi->abij', o, lo)
        r2 += tmp - tmp.swapaxes(2, 3)
        tmp = np.einsum('pqai,pqbj->abij', gm, vo)
        tmp -= tmp.swapaxes(0, 1)
        r2 -= tmp - tmp.swapaxes(2, 3)


class THCFTCCSD(pyscf_lib.StreamObject):
    """Static spin-conserving reference in an orthonormal spatial basis.

    h[n,n], X[n,R], Z[R,R] (symmetric), temperature T > 0. Optional shift
    [R] or [2,R] specifies F0_sigma = h + X diag(shift_sigma) X.T.
    The default F0 is h. No truncation is applied to Z or to amplitudes.
    backend='auto' uses the compiled libftcc kernels when available, with
    'native' and 'numpy' selecting an explicit implementation. Accessing
    ham materializes dense spin-orbital ERIs for consumers like ProjectionGF.
    """

    def __init__(self, h, X, Z, T, mu=0., shift=None, ngrid=40, quad='lin',
                 march_tol=1e-12, march_max_iter=200, backend='auto'):
        if backend not in ('auto', 'numpy', 'native'):
            raise ValueError("backend must be 'auto', 'numpy' or 'native'")
        self._lib = None if backend == 'numpy' else _native_library()
        if backend == 'native' and self._lib is None:
            raise RuntimeError("Rebuild libftcc with the THC kernels or select backend='numpy'")
        self.backend = 'native' if self._lib is not None else 'numpy'
        self.T1 = self.T2 = self.L1 = self.L2 = None
        self.converged = False
        self.T, self.mu, self.ngrid = T, mu, ngrid
        h, X, Z = (_real(a).copy() for a in (h, X, Z))
        self.h = h
        if X.ndim != 2:
            raise ValueError("X must have shape (n, rank)")
        n, rank = X.shape
        for name, mat, size in [('h', h, n), ('Z', Z, rank)]:
            if mat.shape != (size, size) or not np.allclose(mat, mat.T, atol=1e-13, rtol=1e-13):
                raise ValueError(f"{name} must be symmetric with shape {(size, size)}")
        if not np.isfinite(T) or T <= 0 or ngrid < 2:
            raise ValueError("positive temperature and at least two grid points required")
        self.beta = 1./T
        self.ti, self.g, self.G = quadrature.grid(ngrid, self.beta, quad)
        self.march_tol, self.march_max_iter = march_tol, march_max_iter
        self.X, self.Z = X, Z
        shift = np.broadcast_to(_real(0. if shift is None else shift), (2, rank))

        # Rows 2P, 2P+1 are the alpha and beta copies of spatial factor P.
        factors = np.zeros((2*rank, 2*n))
        self.C = np.zeros((2*n, 2*n))
        self.en = np.empty(2*n)
        for spin in range(2):
            sl = slice(spin*n, (spin+1)*n)
            self.en[sl], c = np.linalg.eigh(h + (X*shift[spin]) @ X.T)
            self.C[sl, sl] = c
            factors[spin::2, sl] = X.T @ c

        occ = thermal.fermi(self.beta, self.en, mu)
        self.so = np.sqrt(occ)
        self.sv = np.sqrt(thermal.fermi_v(self.beta, self.en, mu))
        self.o, self.v = factors*self.so, factors*self.sv
        self.omega0 = thermal.grand_potential0(self.beta, self.en, mu)
        self.omega1 = 0.
        self.pairs = []
        # Unordered spin-factor pairs absorb the Hamiltonian's 1/2. Equal
        # spin-factor labels wedge to zero. Distinct P,Q need all four spins.
        for i, j in combinations(range(2*rank), 2):
            p, q = i//2, j//2
            u = Z[p, q]
            # Count the one-body counterterm once, on the (P up,P down) pair.
            if u == 0 and (p != q or not shift[:, p].any()):
                continue
            rows = [i, j]
            o = self.o[rows]
            d = o @ o.T
            counter = np.diag(shift[:, p]) if p == q else np.zeros((2, 2))
            self.omega1 += u*np.linalg.det(d) - np.trace(counter @ d)
            self.pairs.append((rows, u, u*_cofactor(d) - counter))

    @cached_property
    def ham(self):
        """Materialize spin-orbital ERIs only for consumers that request the dense Hamiltonian."""
        n = len(self.h)
        pairs = np.einsum('pP,rP->prP', self.X, self.X)
        spatial = np.einsum('prP,qsP->pqrs', pairs @ self.Z, pairs)
        eri = np.zeros((2*n,)*4)
        for a in (slice(0, n), slice(n, 2*n)):
            for b in (slice(0, n), slice(n, 2*n)):
                eri[a, b, a, b] = spatial
        eri -= eri.swapaxes(2, 3)
        return FTHamiltonian(np.kron(np.eye(2), self.h), eri, self.mu, nspatial=n)

    def residual(self, t1, t2):
        """Signed right-hand side before Volterra integration, at one node."""
        r1 = np.zeros_like(t1)
        if self._lib is not None:
            n = len(self.en)
            if t1.shape != (n, n) or t2.shape != (n,)*4:
                raise ValueError("expected T1[a,i] and antisymmetric T2[a,b,i,j]")
            t2 = np.ascontiguousarray(t2)
            r2 = np.zeros(t2.shape)
            for rows, u, f in self.pairs:
                _fused_residual(self._lib, r1, r2, t1, t2, self.o[rows], self.v[rows], u, f)
            self._lib.FTCCthc_reflect(n, r2)
            return r1, r2
        r2 = np.zeros_like(t2)
        for rows, u, f in self.pairs:
            _pair_residual(r1, r2, t1, t2, self.o[rows], self.v[rows], u, f)
        return -r1, -r2

    def energy(self, t1, t2):
        """CC contribution to Omega at one node, before the time average."""
        e = 0.
        for rows, u, f in self.pairs:
            o, v = self.o[rows], self.v[rows]
            d = v @ t1 @ o.T
            hh = np.einsum('abij,ij->ab', t2, _wedge(o))
            e += np.trace(f @ d) + u*(np.linalg.det(d) + 0.5*v[0] @ hh @ v[1])
        return e

    def kernel(self):
        """March dense amplitudes and return the grand potential."""
        self.converged = False
        self.T1 = self.T2 = self.L1 = self.L2 = None

        def step(ctx, amplitudes):
            r1, r2 = self.residual(amplitudes[0][0], amplitudes[1][0])
            return [r1[None], r2[None]]

        w1 = np.outer(self.sv, self.so)
        w2 = np.einsum('ai,bj->abij', w1, w1)
        (self.T1, self.T2), self.march_iters = marching.march_forward(
            self.ti, self.G, [thermal.D1(self.en), thermal.D2(self.en)], [w1, w2],
            lambda y: None, step, [w1.shape, w2.shape], self.march_tol,
            self.march_max_iter, 'THC-FT-CCSD')
        ey = [self.energy(t1, t2) for t1, t2 in zip(self.T1, self.T2)]
        self.omega_cc = np.dot(self.g, ey)/self.beta
        self.omega = self.omega0 + self.omega1 + self.omega_cc
        self.converged = True
        return self.omega

    def _lambda_setup(self, y):
        # Fixed T intermediates are reused across the implicit node iterations.
        states = []
        for rows, u, f in self.pairs:
            o, v = self.o[rows], self.v[rows]
            state = _intermediates(self._lib, self.T1[y], self.T2[y], o, v, u, f)
            states.append((o, v, u, state))
        return states

    def _lambda_step(self, states, values):
        l1, l2 = values[0][0], values[1][0]
        r1, r2 = np.zeros_like(l1), np.zeros_like(l2)
        for o, v, u, state in states:
            _pair_adjoint(self._lib, r1, r2, l1, l2, o, v, u, state)
        if self._lib is not None:
            self._lib.FTCCthc_reflect(len(l1), r2)
        return [r1[None], r2[None]]

    def solve_lambda(self):
        """Backward Volterra solve. Return L1[y,i,a] and L2[y,i,j,a,b]."""
        if self.T2 is None:
            self.kernel()
        w1 = np.outer(self.sv, self.so)
        w2 = np.einsum('ai,bj->abij', w1, w1)
        (l1, l2), self.march_lambda_iters = marching.march_backward(
            self.ti, self.g, self.G, [thermal.D1(self.en), thermal.D2(self.en)], [w1, w2],
            self._lambda_setup, self._lambda_step, [w1.shape, w2.shape],
            self.march_tol, self.march_max_iter, 'THC-FT-CCSD')
        self.L1 = l1.transpose(0, 2, 1)
        self.L2 = l2.transpose(0, 3, 4, 1, 2)
        return self.L1, self.L2

    def _response(self):
        """Integrated Lambda values at each node, in PySCF hole-first order."""
        if self.L2 is None:
            self.solve_lambda()
        return (quadrature.volterra_adj(self.L1, thermal.D1(self.en).T, self.ti, self.g, self.G),
                quadrature.volterra_adj(self.L2, thermal.D2(self.en).transpose(2, 3, 0, 1),
                                         self.ti, self.g, self.G))

    def _densities(self, two):
        from pyscf.ftcc import _gccsd_kernels as k
        from pyscf.ftcc.gccsd import n2rdm_from_response, transform_eri, wedge

        l1, l2 = self._response()
        so, sv = self.so, self.sv
        ref = np.diag(so**2)
        corr = np.zeros_like(ref)
        # Response contractions depend only on amplitudes and multipliers.
        # Accumulate node by node to avoid nine grid-sized response tensors.
        if two:
            blocks = (k.ccsd_2rdm_cdab_opt, k.ccsd_2rdm_ciab_opt, k.ccsd_2rdm_bcai_opt,
                      None, k.ccsd_2rdm_bjai_opt, k.ccsd_2rdm_abij_opt,
                      k.ccsd_2rdm_jkai_opt, k.ccsd_2rdm_kaij_opt, k.ccsd_2rdm_klij_opt)
            p2 = [np.zeros_like(self.T2[0]) for _ in blocks]
        for y, weight in enumerate(self.g):
            args = (self.T1[y], self.T2[y], l1[y], l2[y])
            corr += (weight/self.beta)*(
                np.outer(so, sv)*l1[y] + np.outer(sv, sv)*k.ccsd_1rdm_ba_opt(*args)
                + np.outer(so, so)*k.ccsd_1rdm_ji_opt(*args) + np.outer(sv, so)*k.ccsd_1rdm_ai_opt(*args))
            if two:
                for block, fn in zip(p2, blocks):
                    block += weight*(l2[y] if fn is None else fn(*args))
        gamma = self.C @ (ref + corr) @ self.C.T
        gamma = (gamma + gamma.T)/2
        if not two:
            return gamma
        gamma2 = n2rdm_from_response(self.beta, so, sv, p2)
        del p2
        gamma2 += wedge(ref, ref) + wedge(ref, corr) + wedge(corr, ref)
        gamma2 = transform_eri(gamma2, self.C.T)
        return gamma, (gamma2 + gamma2.transpose(2, 3, 0, 1))/2

    def rdm1(self):
        """Orbital-unrelaxed 1-RDM in the input spin-orbital basis."""
        return self._densities(False)

    def rdm12(self):
        """Full orbital-unrelaxed 1- and 2-RDMs in PySCF FTGCCSD conventions."""
        return self._densities(True)

    def double_occupancy(self, site):
        """Return Gamma[up,down,up,down] without building the full 2-RDM.

        Differentiate the stationary FT-CC Lagrangian along a single on-site
        two-body vertex at fixed reference, including its mean-field term.
        """
        n = len(self.en)//2
        if not 0 <= site < n:
            raise IndexError('site outside spatial basis')
        l1, l2 = self._response()
        rows = self.C[[site, site+n]]
        o, v = rows*self.so, rows*self.sv
        d0 = o @ o.T
        f = _cofactor(d0)
        value = np.linalg.det(d0)
        for y, weight in enumerate(self.g):
            t1, t2 = self.T1[y], self.T2[y]
            d = v @ t1 @ o.T
            e = np.trace(f @ d) + np.linalg.det(d)
            e += 0.5*v[0] @ np.einsum('abij,ij->ab', t2, _wedge(o)) @ v[1]
            r1, r2 = np.zeros_like(t1), np.zeros_like(t2)
            if self._lib is None:
                _pair_residual(r1, r2, t1, t2, o, v, 1., f)
            else:
                _fused_residual(self._lib, r1, r2, t1, t2, o, v, 1., f)
                self._lib.FTCCthc_reflect(2*n, r2)
                r1 *= -1
                r2 *= -1
            value += (weight/self.beta)*(e + np.einsum('ia,ai', l1[y], r1)
                                         + 0.25*np.einsum('ijab,abij', l2[y], r2))
        return value
