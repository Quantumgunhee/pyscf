"""Finite-temperature CCSD, spin-adapted (restricted) form for spin-unpolarized problems.

When the Hamiltonian and the static reference are invariant under alpha <-> beta (same one-body blocks, spin-free
two-body interaction), the unrestricted amplitudes satisfy
    T1a = T1b,  T2aa = T2bb = T2ab - P(ij) T2ab,   L1a = L1b,  L2aa = L2bb = L2ab - P(ab) L2ab,
so only T1 = T1a, T2 = T2ab (and L1, L2 likewise) are propagated, with cqcpy's spin-adapted kernels
(_rccsd_kernels). Free energy and densities are those of FTUCCSD (the densities are assembled from the unrestricted
blocks rebuilt from the restricted amplitudes, a one-off m^6 step).

Based on kelvin's restricted imaginary-time CCSD (A. F. White and G. K.-L. Chan)."""
import numpy
from pyscf.ftcc import quadrature
from pyscf.ftcc import _rccsd_kernels as KR
from pyscf.ftcc.uccsd import FTUCCSD


def _spin_blocks_t(T1, T2):
    """restricted (T1,), (T2,) -> unrestricted ((T1a, T1b), (T2aa, T2ab, T2bb)); grid axis first."""
    (t1,), (t2,) = T1, T2
    t2aa = t2 - t2.transpose(0, 1, 2, 4, 3)
    return (t1, t1), (t2aa, t2, t2aa)


def _spin_blocks_l(L1, L2):
    (l1,), (l2,) = L1, L2
    l2aa = l2 - l2.transpose(0, 1, 2, 4, 3)
    return (l1, l1), (l2aa, l2, l2aa)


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
        if self.L2 is None:
            self.solve_lambda()
        return self._rdm12_from(*_spin_blocks_t(self.T1, self.T2), *_spin_blocks_l(self.L1, self.L2))
