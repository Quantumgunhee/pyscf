"""Finite-temperature CCSD with alpha/beta spin blocks (unrestricted), for S_z-conserving Hamiltonians and static
references. Same theory as gccsd.FTGCCSD (static branch) but amplitudes and integrals are stored per spin block
(T1a, T1b, T2aa, T2ab, T2bb), which reduces cost and memory by roughly an order of magnitude for large systems.

Based on kelvin's unrestricted FT-CCSD (A. F. White and G. K.-L. Chan); kernels ported from cqcpy (_uccsd_kernels).
Densities: Lambda-based (orbital-unrelaxed) full 1-/2-RDMs, assembled with the complete reference x correlation cross
term, returned as spin blocks and (rdm12) in the spin-orbital site basis."""
import time
from collections import namedtuple
import numpy
from pyscf import lib
from pyscf.ftcc import quadrature, thermal, marching
from pyscf.ftcc import _uccsd_kernels as K
from pyscf.ftcc.gccsd import OneE, TwoE, wedge
einsum = lib.einsum

TwoEab = namedtuple('TwoEab', ['vvvv', 'vvvo', 'vvov', 'vovv', 'ovvv', 'vvoo', 'vovo', 'ovvo', 'voov', 'ovov',
                               'oovv', 'vooo', 'ovoo', 'oovo', 'ooov', 'oooo'])


def _scale(eri, ws):
    return eri*(ws[0][:, None, None, None]*ws[1][None, :, None, None]*ws[2][None, None, :, None]
                * ws[3][None, None, None, :])


def _one(f, so, sv):
    return OneE(oo=einsum('ij,i,j->ij', f, so, so), ov=einsum('ia,i,a->ia', f, so, sv),
                vo=einsum('ai,a,i->ai', f, sv, so), vv=einsum('ab,a,b->ab', f, sv, sv))


def _two_same(V, so, sv):
    w = {'o': so, 'v': sv}
    return TwoE(**{k: _scale(V, [w[c] for c in k]) for k in TwoE._fields})


def _two_ab(V, soa, sva, sob, svb):
    wa, wb = {'o': soa, 'v': sva}, {'o': sob, 'v': svb}
    return TwoEab(**{k: _scale(V, [wa[k[0]], wb[k[1]], wa[k[2]], wb[k[3]]]) for k in TwoEab._fields})


def u_n2rdm(beta, sfoa, sfva, sfob, sfvb, P2):
    """normal-ordered (correlation) 2-RDM blocks (aa, bb, ab) from response densities (kelvin u_n2rdm_full)."""
    s = 1.0/beta

    def same(P, so, sv, k):
        n2 = s*einsum('cdab,c,d,a,b->cdab', P[0][k], sv, sv, sv, sv)
        n2 += s*einsum('ciab,c,i,a,b->ciab', P[1][k], sv, so, sv, sv)
        n2 -= s*einsum('ciab,c,i,a,b->icab', P[1][k], sv, so, sv, sv)
        n2 += s*einsum('bcai,b,c,a,i->bcai', P[2][k], sv, sv, sv, so)
        n2 -= s*einsum('bcai,b,c,a,i->bcia', P[2][k], sv, sv, sv, so)
        n2 += s*einsum('ijab,i,j,a,b->ijab', P[3][k], so, so, sv, sv)
        n2 += s*einsum('bjai,b,j,a,i->bjai', P[4][k], sv, so, sv, so)
        n2 -= s*einsum('bjai,b,j,a,i->bjia', P[4][k], sv, so, sv, so)
        n2 -= s*einsum('bjai,b,j,a,i->jbai', P[4][k], sv, so, sv, so)
        n2 += s*einsum('bjai,b,j,a,i->jbia', P[4][k], sv, so, sv, so)
        n2 += s*einsum('abij,a,b,i,j->abij', P[5][k], sv, sv, so, so)
        n2 += s*einsum('jkai,j,k,a,i->jkai', P[6][k], so, so, sv, so)
        n2 -= s*einsum('jkai,j,k,a,i->jkia', P[6][k], so, so, sv, so)
        n2 += s*einsum('kaij,k,a,i,j->kaij', P[7][k], so, sv, so, so)
        n2 -= s*einsum('kaij,k,a,i,j->akij', P[7][k], so, sv, so, so)
        n2 += s*einsum('klij,k,l,i,j->klij', P[8][k], so, so, so, so)
        return n2
    P2aa = same(P2, sfoa, sfva, 0)
    P2bb = same(P2, sfob, sfvb, 1)
    P2ab = s*einsum('cdab,c,d,a,b->cdab', P2[0][2], sfva, sfvb, sfva, sfvb)
    P2ab += s*einsum('ciab,c,i,a,b->ciab', P2[1][2], sfva, sfob, sfva, sfvb)
    P2ab += s*einsum('bcai,b,c,a,i->bcai', P2[2][2], sfva, sfvb, sfva, sfob)
    P2ab += s*einsum('ijab,i,j,a,b->ijab', P2[3][2], sfoa, sfob, sfva, sfvb)
    P2ab += s*einsum('bjai,b,j,a,i->bjai', P2[4][2], sfva, sfob, sfva, sfob)
    P2ab += s*einsum('abij,a,b,i,j->abij', P2[5][2], sfva, sfvb, sfoa, sfob)
    P2ab += s*einsum('jkai,j,k,a,i->jkai', P2[6][2], sfoa, sfob, sfva, sfob)
    P2ab += s*einsum('kaij,k,a,i,j->kaij', P2[7][2], sfoa, sfvb, sfoa, sfob)
    P2ab += s*einsum('klij,k,l,i,j->klij', P2[8][2], sfoa, sfob, sfoa, sfob)
    P2ab += s*einsum('ciab,c,i,a,b->ciab', P2[1][3], sfvb, sfoa, sfvb, sfva).transpose((1, 0, 3, 2))
    P2ab += s*einsum('bcai,b,c,a,i->bcai', P2[2][3], sfvb, sfva, sfvb, sfoa).transpose((1, 0, 3, 2))
    P2ab += s*einsum('jkai,j,k,a,i->jkai', P2[6][3], sfob, sfoa, sfvb, sfoa).transpose((1, 0, 3, 2))
    P2ab += s*einsum('kaij,k,a,i,j->kaij', P2[7][3], sfob, sfva, sfob, sfoa).transpose((1, 0, 3, 2))
    P2ab -= s*einsum('bjai,b,j,a,i->bjai', P2[4][3], sfva, sfob, sfvb, sfoa).transpose((0, 1, 3, 2))
    P2ab -= s*einsum('bjai,b,j,a,i->bjai', P2[4][4], sfvb, sfoa, sfva, sfob).transpose((1, 0, 2, 3))
    P2ab += s*einsum('bjai,b,j,a,i->bjai', P2[4][5], sfvb, sfoa, sfvb, sfoa).transpose((1, 0, 3, 2))
    return P2aa, P2bb, P2ab


class FTUCCSD(lib.StreamObject):
    """Unrestricted FT-CCSD. ham: FTHamiltonian (S_z conserving, alpha block then beta block);
    ref: static reference with S_z-conserving F0 (default: thermal Hartree-Fock)."""
    _label = "FT-UCCSD"

    def __init__(self, ham, T, ref=None, ngrid=40, quad='lin', econv=1e-10, tconv=1e-8, max_iter=200, damp=0.0,
                 verbose=1, max_memory=lib.param.MAX_MEMORY, solver='march', march_tol=1e-12, march_max_iter=200):
        if ref is None:
            from pyscf.ftcc.reference import ThermalHF
            ref = ThermalHF(ham, T)
        if not ref.static:
            raise NotImplementedError("FTUCCSD supports static references; use FTGCCSD for time-dependent ones")
        L = ham.nspatial
        if 2*L != ham.nso or abs(ref.F0[:L, L:]).max() > 1e-12:
            raise ValueError("FTUCCSD needs an S_z-conserving (spin-block-diagonal) reference")
        self.ham, self.T, self.ref = ham, T, ref
        self.beta = 1.0/T
        self.ngrid, self.quad = ngrid, quad
        self.econv, self.tconv, self.max_iter, self.damp = econv, tconv, max_iter, damp
        if solver not in ('march', 'picard'):
            raise ValueError("solver: 'march' (default; pyscf.ftcc.marching) or 'picard' (sweeps)")
        self.solver, self.march_tol, self.march_max_iter = solver, march_tol, march_max_iter
        self.verbose = verbose
        self.max_memory = max_memory
        self.block_nodes = 16
        self.ti, self.g, self.G = quadrature.grid(ngrid, self.beta, quad)
        self.T1 = self.T2 = self.L1 = self.L2 = None

    def setup(self):
        ham, beta, mu, L = self.ham, self.beta, self.ham.mu, self.ham.nspatial
        A, B = slice(0, L), slice(L, 2*L)
        ea, Ca = numpy.linalg.eigh(self.ref.F0[A, A]); eb, Cb = numpy.linalg.eigh(self.ref.F0[B, B])
        self.ea, self.eb, self.Ca, self.Cb = ea, eb, Ca, Cb
        na, nb = thermal.fermi(beta, ea, mu), thermal.fermi(beta, eb, mu)
        self.na, self.nb = na, nb
        soa, sva = numpy.sqrt(na), numpy.sqrt(thermal.fermi_v(beta, ea, mu))
        sob, svb = numpy.sqrt(nb), numpy.sqrt(thermal.fermi_v(beta, eb, mu))
        self.so = (soa, sob); self.sv = (sva, svb)
        ha, hb = Ca.T @ ham.h[A, A] @ Ca, Cb.T @ ham.h[B, B] @ Cb
        tr = lambda X, C1, C2, C3, C4: einsum('ip,jq,ijkl,kr,ls->pqrs', C1, C2, X, C3, C4)
        Va = tr(ham.eri[A, A, A, A], Ca, Ca, Ca, Ca)
        Vb = tr(ham.eri[B, B, B, B], Cb, Cb, Cb, Cb)
        Vab = tr(ham.eri[A, B, A, B], Ca, Cb, Ca, Cb)              # <p_a q_b | r_a s_b>
        self.ha, self.hb, self.Va, self.Vb, self.Vab = ha, hb, Va, Vb, Vab
        fa = ha + einsum('pkqk,k->pq', Va, na) + einsum('pkqk,k->pq', Vab, nb)
        fb = hb + einsum('pkqk,k->pq', Vb, nb) + einsum('kpkq,k->pq', Vab, na)
        self.Fa, self.Fb = _one(fa - numpy.diag(ea), soa, sva), _one(fb - numpy.diag(eb), sob, svb)
        self.Ia, self.Ib = _two_same(Va, soa, sva), _two_same(Vb, sob, svb)
        self.Iab = _two_ab(Vab, soa, sva, sob, svb)
        self.D1a, self.D1b = thermal.D1(ea), thermal.D1(eb)
        self.D2aa, self.D2bb = thermal.D2(ea), thermal.D2(eb)
        self.D2ab = ea[:, None, None, None] + eb[None, :, None, None] - ea[None, None, :, None] - eb[None, None, None, :]
        self.omega0 = thermal.grand_potential0(beta, ea, mu) + thermal.grand_potential0(beta, eb, mu) + ham.const
        self.omega1 = (numpy.dot(na, ha.diagonal() - ea) + numpy.dot(nb, hb.diagonal() - eb)
                       + 0.5*einsum('p,q,pqpq->', na, na, Va) + 0.5*einsum('p,q,pqpq->', nb, nb, Vb)
                       + einsum('p,q,pqpq->', na, nb, Vab))
        return self

    # ------------------------------------------------------------------ amplitudes
    def _energy(self, T1, T2):
        g, beta = self.g, self.beta
        T1a, T1b = T1; T2aa, T2ab, T2bb = T2
        t1a, t1b = einsum('y,yai->ai', g, T1a), einsum('y,yai->ai', g, T1b)
        t2aa = einsum('y,yabij->abij', g, 0.25*T2aa + 0.5*einsum('yai,ybj->yabij', T1a, T1a))
        t2bb = einsum('y,yabij->abij', g, 0.25*T2bb + 0.5*einsum('yai,ybj->yabij', T1b, T1b))
        t2ab = einsum('y,yabij->abij', g, T2ab + einsum('yai,ybj->yabij', T1a, T1b))
        e = (einsum('ai,ia->', t1a, self.Fa.ov) + einsum('ai,ia->', t1b, self.Fb.ov)
             + einsum('abij,ijab->', t2aa, self.Ia.oovv) + einsum('abij,ijab->', t2ab, self.Iab.oovv)
             + einsum('abij,ijab->', t2bb, self.Ib.oovv))
        return e/beta

    def chunks(self):
        """grid-node blocks over which the kernels run at once: at most block_nodes nodes (larger blocks leave
        the cache without fewer flops) and within max_memory (MB)."""
        L = self.ham.nspatial
        per_node = 8.0*L**4*36                                     # amplitude-sized intermediates, all spin blocks
        nb = int(max(1, min(self.ngrid, self.block_nodes, self.max_memory*1e6//per_node)))
        return [slice(k, min(k + nb, self.ngrid)) for k in range(0, self.ngrid, nb)]

    def _residual(self, T1, T2):
        ng = self.ngrid
        T1a, T1b = T1; T2aa, T2ab, T2bb = T2
        n1a, n1b = numpy.empty_like(T1a), numpy.empty_like(T1b)
        n2aa, n2ab, n2bb = numpy.empty_like(T2aa), numpy.empty_like(T2ab), numpy.empty_like(T2bb)
        for y in self.chunks():
            n1a[y] = -self.Fa.vo; n1b[y] = -self.Fb.vo
            n2aa[y] = -self.Ia.vvoo; n2ab[y] = -self.Iab.vvoo; n2bb[y] = -self.Ib.vvoo
            K._u_Stanton(n1a[y], n1b[y], n2aa[y], n2ab[y], n2bb[y], self.Fa, self.Fb, self.Ia, self.Ib, self.Iab,
                         (T1a[y], T1b[y]), (T2aa[y], T2ab[y], T2bb[y]), fac=-1.0)
        v = lambda R, D: quadrature.volterra(R, D, self.ti, self.G)
        return (v(n1a, self.D1a), v(n1b, self.D1b)), (v(n2aa, self.D2aa), v(n2ab, self.D2ab), v(n2bb, self.D2bb))

    def _zero_amplitudes(self):
        ng, L = self.ngrid, self.ham.nspatial
        return (numpy.zeros((ng, L, L)),)*2, (numpy.zeros((ng, L, L, L, L)),)*3

    @staticmethod
    def _norm(x):
        return numpy.sqrt(sum(numpy.linalg.norm(a)**2 for a in x))

    # ------------------------------------------------------------------ marching (pyscf.ftcc.marching)
    def _march_blocks(self):
        """(D, weights, shapes, number of T1 blocks) of the amplitude blocks T1a, T1b, T2aa, T2ab, T2bb."""
        L = self.ham.nspatial
        (soa, sob), (sva, svb) = self.so, self.sv
        w1 = lambda sv, so: sv[:, None]*so[None, :]
        w2 = lambda va, vb, oa, ob: einsum('a,b,i,j->abij', va, vb, oa, ob)
        D = [self.D1a, self.D1b, self.D2aa, self.D2ab, self.D2bb]
        W = [w1(sva, soa), w1(svb, sob), w2(sva, sva, soa, soa), w2(sva, svb, soa, sob), w2(svb, svb, sob, sob)]
        return D, W, [(L, L)]*2 + [(L, L, L, L)]*3, 2

    def _march_setup(self, y):
        return y

    def _march_residual(self, y, X):
        r = [numpy.empty_like(x) for x in X]
        r[0][:] = -self.Fa.vo; r[1][:] = -self.Fb.vo
        r[2][:] = -self.Ia.vvoo; r[3][:] = -self.Iab.vvoo; r[4][:] = -self.Ib.vvoo
        K._u_Stanton(*r, self.Fa, self.Fb, self.Ia, self.Ib, self.Iab, tuple(X[:2]), tuple(X[2:]), fac=-1.0)
        return r

    def _march_lambda(self, y, Lt):
        sl = slice(y, y + 1)
        T1a, T1b = self.T1; T2aa, T2ab, T2bb = self.T2
        n = [numpy.zeros_like(x) for x in Lt]
        K._uccsd_Lambda_opt(*n, self.Fa, self.Fb, self.Ia, self.Ib, self.Iab, tuple(Lt[:2]), tuple(Lt[2:]),
                            (T1a[sl], T1b[sl]), (T2aa[sl], T2ab[sl], T2bb[sl]), fac=-1.0)
        n[0] -= self.Fa.ov; n[1] -= self.Fb.ov
        n[2] -= self.Ia.oovv; n[3] -= self.Iab.oovv; n[4] -= self.Ib.oovv
        K._u_LS_TS(n[0], n[1], self.Ia, self.Ib, self.Iab, T1a[sl], T1b[sl], fac=-1.0)
        return n

    def _kernel_march(self):
        D, W, shapes, n1 = self._march_blocks()
        X, it = marching.march_forward(self.ti, self.G, D, W, self._march_setup, self._march_residual, shapes,
                                       self.march_tol, self.march_max_iter, self._label)
        self.march_iters = it
        return tuple(X[:n1]), tuple(X[n1:]), float(it.sum())/self.ngrid

    def _lambda_march(self):
        D, W, shapes, n1 = self._march_blocks()
        tr = lambda A: A.T if A.ndim == 2 else A.transpose(2, 3, 0, 1)
        Ls, it = marching.march_backward(self.ti, self.g, self.G, [tr(d) for d in D], [tr(w) for w in W],
                                         self._march_setup, self._march_lambda, [tr(numpy.empty(s)).shape
                                                                                 for s in shapes],
                                         self.march_tol, self.march_max_iter, self._label)
        self.march_lambda_iters = it
        return tuple(Ls[:n1]), tuple(Ls[n1:])

    def kernel(self):
        t0 = time.time()
        self.setup()
        if self.solver == 'march':
            T1, T2, its = self._kernel_march()
            E = self._energy(T1, T2)
            self.T1, self.T2, self.omega_cc = T1, T2, E
            self.omega = self.omega0 + self.omega1 + E
            self.converged = True
            if self.verbose:
                print(f"{self._label}: Omega = {self.omega:.12f} (Omega0 {self.omega0:.8f}, Omega1 {self.omega1:.8f},"
                      f" Omega_cc {E:.8f}); marching, {its:.1f} sweep-equivalents ({time.time() - t0:.1f} s)",
                      flush=True)
            return self.omega
        z1, z2 = self._zero_amplitudes()
        T1, T2 = self._residual(z1, z2)
        Eold = self._energy(T1, T2)
        conv = False
        for it in range(self.max_iter):
            T1n, T2n = self._residual(T1, T2)
            r = (self._norm([a - b for a, b in zip(T1n + T2n, T1 + T2)]))/(self._norm(T2) + 0.1)
            d = self.damp
            T1 = tuple(d*a + (1 - d)*b for a, b in zip(T1, T1n)); T2 = tuple(d*a + (1 - d)*b for a, b in zip(T2, T2n))
            E = self._energy(T1, T2)
            if not numpy.isfinite(E) or not numpy.isfinite(r):
                raise RuntimeError(f"{self._label} diverged at iteration {it + 1}")
            if abs(E - Eold) < self.econv and r < self.tconv:
                conv = True
                break
            Eold = E
        self.T1, self.T2, self.omega_cc = T1, T2, E
        self.omega = self.omega0 + self.omega1 + E
        self.converged = conv
        if self.verbose:
            print(f"{self._label}: Omega = {self.omega:.12f} (Omega0 {self.omega0:.8f}, Omega1 {self.omega1:.8f},"
                  f" Omega_cc {E:.8f}); {it + 1} iterations, converged={conv} ({time.time() - t0:.1f} s)", flush=True)
        return self.omega

    # ------------------------------------------------------------------ Lambda
    def _lam_int(self, L1, L2):
        va = lambda X, D: quadrature.volterra_adj(X, D, self.ti, self.g, self.G)
        tr = lambda D: D.transpose(2, 3, 0, 1)
        return ((va(L1[0], self.D1a.T), va(L1[1], self.D1b.T)),
                (va(L2[0], tr(self.D2aa)), va(L2[1], tr(self.D2ab)), va(L2[2], tr(self.D2bb))))

    def _lambda_update(self, L1, L2):
        ng = self.ngrid
        (L1ai, L1bi), (L2aai, L2abi, L2bbi) = self._lam_int(L1, L2)
        T1a, T1b = self.T1; T2aa, T2ab, T2bb = self.T2
        n = [numpy.zeros_like(x) for x in L1 + L2]
        for y in self.chunks():
            K._uccsd_Lambda_opt(n[0][y], n[1][y], n[2][y], n[3][y], n[4][y], self.Fa, self.Fb, self.Ia, self.Ib,
                                self.Iab, (L1ai[y], L1bi[y]), (L2aai[y], L2abi[y], L2bbi[y]),
                                (T1a[y], T1b[y]), (T2aa[y], T2ab[y], T2bb[y]), fac=-1.0)
            n[0][y] -= self.Fa.ov; n[1][y] -= self.Fb.ov
            n[2][y] -= self.Ia.oovv; n[3][y] -= self.Iab.oovv; n[4][y] -= self.Ib.oovv
            K._u_LS_TS(n[0][y], n[1][y], self.Ia, self.Ib, self.Iab, T1a[y], T1b[y], fac=-1.0)
        return tuple(n[:2]), tuple(n[2:])

    def _lambda_init(self):
        ng, beta = self.ngrid, self.beta
        T1a, T1b = self.T1
        L1 = [numpy.zeros((ng,) + T1a.shape[1:][::-1]), numpy.zeros((ng,) + T1b.shape[1:][::-1])]
        L2 = [numpy.zeros_like(x) for x in self.T2]
        for y in self.chunks():
            L1[0][y] = self.Fa.ov/beta; L1[1][y] = self.Fb.ov/beta
            L2[0][y] = self.Ia.oovv/beta; L2[1][y] = self.Iab.oovv/beta; L2[2][y] = self.Ib.oovv/beta
            K._u_LS_TS(L1[0][y], L1[1][y], self.Ia, self.Ib, self.Iab, T1a[y], T1b[y], fac=1.0/beta)
        return tuple(L1), tuple(L2)

    def solve_lambda(self):
        if self.T2 is None:
            self.kernel()
        if self.solver == 'march':
            self.L1, self.L2 = self._lambda_march()
            return self.L1, self.L2
        L1, L2 = self._lambda_init()
        for it in range(self.max_iter):
            L1n, L2n = self._lambda_update(L1, L2)
            r = self._norm([a - b for a, b in zip(L1n + L2n, L1 + L2)])/(self._norm(L2) + 0.1)
            d = self.damp
            L1 = tuple(d*a + (1 - d)*b for a, b in zip(L1, L1n)); L2 = tuple(d*a + (1 - d)*b for a, b in zip(L2, L2n))
            if not numpy.isfinite(r):
                raise RuntimeError(f"{self._label} Lambda equations diverged at iteration {it + 1}")
            if r < self.tconv:
                break
        self.L1, self.L2 = L1, L2
        return L1, L2

    # ------------------------------------------------------------------ densities
    def rdm12_blocks(self):
        """full 1-RDM (a, b) and 2-RDM (aa, bb, ab) in the reference MO basis; ab: <p_a+ q_b+ s_b r_a>."""
        if self.L2 is None:
            self.solve_lambda()
        return self._rdm12_from(self.T1, self.T2, self.L1, self.L2)

    def _rdm12_from(self, T1, T2, L1, L2):
        """densities from unrestricted amplitudes (T1a, T1b), (T2aa, T2ab, T2bb) and Lambda (L1, L2 on the grid)."""
        g, ng, beta = self.g, self.ngrid, self.beta
        (L1a, L1b), (L2aa, L2ab, L2bb) = self._lam_int(L1, L2)
        T1a, T1b = T1; T2aa, T2ab, T2bb = T2
        args = lambda y: (T1a[y], T1b[y], T2aa[y], T2ab[y], T2bb[y], L1a[y], L1b[y], L2aa[y], L2ab[y], L2bb[y])
        chunks = self.chunks()
        wsum = lambda fn, s: sum(numpy.tensordot(g[y], fn(*args(y))[s], axes=1) for y in chunks)
        soa, sob = self.so; sva, svb = self.sv
        n1 = []
        for s, (so, sv, Ln) in enumerate(((soa, sva, L1a), (sob, svb, L1b))):
            pia = einsum('sia,s->ia', Ln, g)
            pba = wsum(K.uccsd_1rdm_ba, s)
            pji = wsum(K.uccsd_1rdm_ji, s)
            pai = wsum(K.uccsd_1rdm_ai, s)
            n1.append((einsum('ia,i,a->ia', pia, so, sv) + einsum('ba,b,a->ba', pba, sv, sv)
                       + einsum('ji,j,i->ji', pji, so, so) + einsum('ai,a,i->ai', pai, sv, so))/beta)
        names = ['uccsd_2rdm_cdab', 'uccsd_2rdm_ciab', 'uccsd_2rdm_bcai', None, 'uccsd_2rdm_bjai',
                 'uccsd_2rdm_abij', 'uccsd_2rdm_jkai', 'uccsd_2rdm_kaij', 'uccsd_2rdm_klij']
        P2 = []
        for nm in names:
            if nm is None:
                P2.append((einsum('sijab,s->ijab', L2aa, g), einsum('sijab,s->ijab', L2bb, g),
                           einsum('sijab,s->ijab', L2ab, g)))
                continue
            acc = None
            for y in chunks:
                blk = [numpy.tensordot(g[y], x, axes=1) for x in getattr(K, nm)(*args(y))]
                acc = blk if acc is None else [a + x for a, x in zip(acc, blk)]
            P2.append(tuple(acc))
        n2aa, n2bb, n2ab = u_n2rdm(beta, soa, sva, sob, svb, P2)
        Na, Nb = numpy.diag(self.na), numpy.diag(self.nb)
        ga, gb = Na + n1[0], Nb + n1[1]
        Gaa = n2aa + wedge(Na, Na) + wedge(Na, n1[0]) + wedge(n1[0], Na)
        Gbb = n2bb + wedge(Nb, Nb) + wedge(Nb, n1[1]) + wedge(n1[1], Nb)
        Gab = (n2ab + einsum('pr,qs->pqrs', Na, Nb) + einsum('pr,qs->pqrs', Na, n1[1])
               + einsum('pr,qs->pqrs', n1[0], Nb))
        return (ga, gb), (Gaa, Gbb, Gab)

    def rdm12(self):
        """full 1-/2-RDM in the original spin-orbital basis (alpha block, then beta block)."""
        (ga, gb), (Gaa, Gbb, Gab) = self.rdm12_blocks()
        L, Ca, Cb = self.ham.nspatial, self.Ca, self.Cb
        m = 2*L
        tr4 = lambda X, A, B, C, D: einsum('ip,jq,pqrs,kr,ls->ijkl', A, B, X, C, D)
        gam = numpy.zeros((m, m)); G2 = numpy.zeros((m,)*4)
        A_, B_ = slice(0, L), slice(L, m)
        gam[A_, A_] = Ca @ ga @ Ca.T; gam[B_, B_] = Cb @ gb @ Cb.T
        G2[A_, A_, A_, A_] = tr4(Gaa, Ca, Ca, Ca, Ca)
        G2[B_, B_, B_, B_] = tr4(Gbb, Cb, Cb, Cb, Cb)
        X = tr4(Gab, Ca, Cb, Ca, Cb)
        G2[A_, B_, A_, B_] = X
        G2[B_, A_, B_, A_] = X.transpose(1, 0, 3, 2)
        G2[A_, B_, B_, A_] = -X.transpose(0, 1, 3, 2)
        G2[B_, A_, A_, B_] = -X.transpose(1, 0, 2, 3)
        gam = 0.5*(gam + gam.T)
        G2 = 0.5*(G2 + G2.transpose(2, 3, 0, 1))
        return gam, G2
