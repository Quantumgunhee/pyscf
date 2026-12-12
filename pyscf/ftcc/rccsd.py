"""Finite-temperature CCSD, spin-adapted (restricted) form for spin-unpolarized problems.

When the Hamiltonian and the static reference are invariant under alpha <-> beta (same one-body blocks, spin-free
two-body interaction), the unrestricted amplitudes satisfy
    T1a = T1b,  T2aa = T2bb = T2ab - P(ij) T2ab,   L1a = L1b,  L2aa = L2bb = L2ab - P(ab) L2ab,
so only T1 = T1a, T2 = T2ab (and L1, L2 likewise) are propagated, with cqcpy's spin-adapted kernels
(_rccsd_kernels), including the response densities: only gamma_a and Gamma_ab are evaluated, and
Gamma_aa = Gamma_bb = Gamma_ab - P(rs) Gamma_ab.

Based on kelvin's restricted imaginary-time CCSD (A. F. White and G. K.-L. Chan)."""
import numpy
from pyscf import lib
from pyscf.ftcc import quadrature
from pyscf.ftcc import _rccsd_kernels as KR
from pyscf.ftcc.uccsd import FTUCCSD
einsum = lib.einsum


def _spin_blocks_t(T1, T2):
    """restricted (T1,), (T2,) -> unrestricted ((T1a, T1b), (T2aa, T2ab, T2bb)); grid axis first."""
    (t1,), (t2,) = T1, T2
    t2aa = t2 - t2.transpose(0, 1, 2, 4, 3)
    return (t1, t1), (t2aa, t2, t2aa)


class FTRCCSD(FTUCCSD):
    """Spin-adapted FT-CCSD. ham: FTHamiltonian with identical alpha and beta blocks and a spin-free interaction;
    ref: static reference with identical alpha and beta blocks (default: thermal Hartree-Fock)."""
    _label = "FT-RCCSD"
    spin_tol = 1e-10

    def setup(self):
        FTUCCSD.setup(self)
        tol = self.spin_tol
        same = (abs(self.ea - self.eb).max() < tol and abs(self.ha - self.hb).max() < tol
                and abs(self.Va - self.Vb).max() < tol
                and abs(self.Va - (self.Vab - self.Vab.transpose(0, 1, 3, 2))).max() < tol)
        if not same:
            raise ValueError("FTRCCSD needs a spin-unpolarized problem (alpha and beta blocks of the Hamiltonian and "
                             "of the reference must coincide); use FTUCCSD")
        self.F, self.I = self.Fa, self.Iab
        return self

    def _zero_amplitudes(self):
        ng, L = self.ngrid, self.ham.nspatial
        return (numpy.zeros((ng, L, L)),), (numpy.zeros((ng, L, L, L, L)),)

    def _energy(self, T1, T2):
        return FTUCCSD._energy(self, *_spin_blocks_t(T1, T2))

    def _residual(self, T1, T2):
        (t1,), (t2,) = T1, T2
        n1, n2 = numpy.empty_like(t1), numpy.empty_like(t2)
        for y in self.chunks():
            n1[y] = -self.F.vo; n2[y] = -self.I.vvoo
            KR._r_Stanton(n1[y], n2[y], self.F, self.I, t1[y], t2[y], fac=-1.0)
        n1 = quadrature.volterra(n1, self.D1a, self.ti, self.G)
        n2 = quadrature.volterra(n2, self.D2ab, self.ti, self.G)
        return (n1,), (n2,)

    def _march_blocks(self):
        """spin-adapted blocks T1 (= T1a) and T2 (= T2ab)."""
        L = self.ham.nspatial
        so, sv = self.so[0], self.sv[0]
        return ([self.D1a, self.D2ab], [sv[:, None]*so[None, :], einsum('a,b,i,j->abij', sv, sv, so, so)],
                [(L, L), (L, L, L, L)], 1)

    def _march_residual(self, y, X):
        r1, r2 = numpy.empty_like(X[0]), numpy.empty_like(X[1])
        r1[:] = -self.F.vo; r2[:] = -self.I.vvoo
        KR._r_Stanton(r1, r2, self.F, self.I, X[0], X[1], fac=-1.0)
        return [r1, r2]

    def _march_lambda(self, y, Lt):
        sl = slice(y, y + 1)
        (t1,), (t2,) = self.T1, self.T2
        n1, n2 = numpy.zeros_like(Lt[0]), numpy.zeros_like(Lt[1])
        KR._rccsd_Lambda_opt(n1, n2, self.F, self.I, Lt[0], Lt[1], t1[sl], t2[sl], fac=-1.0)
        n1 -= self.F.ov; n2 -= self.I.oovv
        KR._r_LS_TS(n1, self.I, t1[sl], fac=-1.0)
        return [n1, n2]

    def _lam_int_r(self, L1, L2):
        va = lambda X, D: quadrature.volterra_adj(X, D, self.ti, self.g, self.G)
        return (va(L1[0], self.D1a.T),), (va(L2[0], self.D2ab.transpose(2, 3, 0, 1)),)

    def _lambda_init(self):
        ng, beta = self.ngrid, self.beta
        (t1,) = self.T1
        L1 = numpy.zeros((ng,) + t1.shape[1:][::-1]); L2 = numpy.zeros_like(self.T2[0])
        for y in self.chunks():
            L1[y] = self.F.ov/beta; L2[y] = self.I.oovv/beta
            KR._r_LS_TS(L1[y], self.I, t1[y], fac=1.0/beta)
        return (L1,), (L2,)

    def _lambda_update(self, L1, L2):
        (l1i,), (l2i,) = self._lam_int_r(L1, L2)
        (t1,), (t2,) = self.T1, self.T2
        n1, n2 = numpy.zeros_like(L1[0]), numpy.zeros_like(L2[0])
        for y in self.chunks():
            KR._rccsd_Lambda_opt(n1[y], n2[y], self.F, self.I, l1i[y], l2i[y], t1[y], t2[y], fac=-1.0)
            n1[y] -= self.F.ov; n2[y] -= self.I.oovv
            KR._r_LS_TS(n1[y], self.I, t1[y], fac=-1.0)
        return (n1,), (n2,)

    def rdm12_blocks(self):
        """full 1-RDM (a, b) and 2-RDM (aa, bb, ab) in the reference MO basis, from the spin-adapted response
        densities: gamma_b = gamma_a, and Gamma_aa = Gamma_bb = Gamma_ab - P(rs) Gamma_ab (SU(2)-invariant state)."""
        if self.L2 is None:
            self.solve_lambda()
        g, beta = self.g, self.beta
        (l1,), (l2,) = self._lam_int_r(self.L1, self.L2)
        (t1,), (t2,) = self.T1, self.T2
        so, sv = self.so[0], self.sv[0]
        names = ['1rdm_ba', '1rdm_ji', '1rdm_ai', '2rdm_cdab', '2rdm_ciab', '2rdm_bcai', '2rdm_bjai', '2rdm_bjia',
                 '2rdm_abij', '2rdm_jkai', '2rdm_kaij', '2rdm_klij']
        P = dict.fromkeys(names, 0.0)
        for y in self.chunks():
            a = (t1[y], t2[y], l1[y], l2[y])
            for nm in names:
                P[nm] = P[nm] + numpy.tensordot(g[y], getattr(KR, 'rccsd_' + nm)(*a), axes=1)
        pia, Pijab = numpy.tensordot(g, l1, axes=1), numpy.tensordot(g, l2, axes=1)
        n1 = (einsum('ia,i,a->ia', pia, so, sv) + einsum('ba,b,a->ba', P['1rdm_ba'], sv, sv)
              + einsum('ji,j,i->ji', P['1rdm_ji'], so, so) + einsum('ai,a,i->ai', P['1rdm_ai'], sv, so))/beta
        n2 = r_n2ab(beta, so, sv, P, Pijab)
        N = numpy.diag(self.na)
        ga = N + n1
        Gab = (n2 + einsum('pr,qs->pqrs', N, N) + einsum('pr,qs->pqrs', N, n1) + einsum('pr,qs->pqrs', n1, N))
        Gaa = Gab - Gab.transpose(0, 1, 3, 2)
        return (ga, ga.copy()), (Gaa, Gaa.copy(), Gab)


def r_n2ab(beta, so, sv, P, Pijab):
    """alpha-beta correlation 2-RDM from the spin-adapted response densities: FTUCCSD's u_n2rdm (ab block) with the
    beta-alpha cross pieces replaced by their spin-flipped alpha-beta partners (P_bJAi = -P_bjia^T(23))."""
    w = {'o': so, 'v': sv}
    sc = lambda X, sp: einsum('pqrs,p,q,r,s->pqrs', X, w[sp[0]], w[sp[1]], w[sp[2]], w[sp[3]])
    n2 = (sc(P['2rdm_cdab'], 'vvvv') + sc(P['2rdm_ciab'], 'vovv') + sc(P['2rdm_bcai'], 'vvvo') + sc(Pijab, 'oovv')
          + sc(P['2rdm_bjai'], 'vovo') + sc(P['2rdm_abij'], 'vvoo') + sc(P['2rdm_jkai'], 'oovo')
          + sc(P['2rdm_kaij'], 'ovoo') + sc(P['2rdm_klij'], 'oooo'))
    n2 += sc(P['2rdm_ciab'], 'vovv').transpose(1, 0, 3, 2)
    n2 += sc(P['2rdm_bcai'], 'vvvo').transpose(1, 0, 3, 2)
    n2 += sc(P['2rdm_jkai'], 'oovo').transpose(1, 0, 3, 2)
    n2 += sc(P['2rdm_kaij'], 'ovoo').transpose(1, 0, 3, 2)
    PbJAi = -P['2rdm_bjia'].transpose(0, 1, 3, 2)
    n2 -= sc(PbJAi, 'vovo').transpose(0, 1, 3, 2)
    n2 -= sc(PbJAi, 'vovo').transpose(1, 0, 2, 3)
    n2 += sc(P['2rdm_bjai'], 'vovo').transpose(1, 0, 3, 2)
    return n2/beta
