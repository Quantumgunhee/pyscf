"""Reference one-body operators for FT-CC.

A reference provides F0 (one-body matrix, spin-orbital, without -mu); the reference generator is K0 = F0 - mu N.
  OneBodyReference(F0)      fixed one-body Hamiltonian (any; e.g. h, or a mean field at n = 1/2)
  ThermalHF(ham, T)         self-consistent thermal Hartree-Fock: F0 = F[P], P = fermi(F[P])
  TDThermalHF(ham, T)       time-dependent reference along imaginary time, F0(tau): by default the thermal HF Fock
                            operator at the running temperature 1/tau (tau -> 0 is the infinite-temperature mean
                            field); any callable tau -> F0(tau) can be supplied instead.
Static references expose `static = True` and F0; time-dependent ones `static = False` and F0_of(tau)."""
import numpy
from pyscf.ftcc.thermal import fermi


class OneBodyReference:
    static = True

    def __init__(self, F0):
        self.F0 = numpy.asarray(F0, dtype=float)


def thermal_hf(ham, T, P0=None, damp=0.5, conv=1e-10, max_iter=2000, spin_break=0.0):
    """Thermal Hartree-Fock in the spin-orbital basis. P0: initial 1-RDM (default: n = 1/2 everywhere plus an optional
    staggered spin field of size spin_break to reach symmetry-broken solutions)."""
    m = ham.nso
    if P0 is None:
        P = 0.5*numpy.eye(m)
        if spin_break:
            L = ham.nspatial
            stag = spin_break*(-1.0)**numpy.arange(L)
            P[:L, :L] += 0.5*numpy.diag(stag); P[L:, L:] -= 0.5*numpy.diag(stag)
    else:
        P = numpy.array(P0, dtype=float)
    beta = 1.0/T
    for it in range(max_iter):
        F = ham.fock(P)
        e, C = numpy.linalg.eigh(F)
        Pn = (C*fermi(beta, e, ham.mu)[None, :]) @ C.T
        dP = numpy.abs(Pn - P).max()
        P = damp*P + (1 - damp)*Pn
        if dP < conv:
            break
    return ham.fock(P), P, it + 1


class ThermalHF:
    static = True

    def __init__(self, ham, T, **kw):
        self.F0, self.P, self.niter = thermal_hf(ham, T, **kw)


class TDThermalHF:
    static = False

    def __init__(self, ham, T, path=None, ntau=401, **kw):
        """path: optional callable tau -> F0(tau). Default: thermal HF at the running temperature,
        F0(tau) = F[P_MF(T' = 1/tau)],
        tabulated on ntau points of [0, beta] (warm-started from high to low temperature) and interpolated."""
        self.ham, self.T, self.beta = ham, T, 1.0/T
        if path is not None:
            self._path = path
            return
        taus = numpy.linspace(0.0, self.beta, ntau)
        Fs, P = [], None
        for t in taus:
            if t < 1e-12:
                Pt = 0.5*numpy.eye(ham.nso)
            else:
                _, Pt, _ = thermal_hf(ham, 1.0/t, P0=P, **kw)
            P = Pt
            Fs.append(ham.fock(Pt))
        self._taus, self._Fs = taus, numpy.array(Fs)
        self._path = self._interp

    def _interp(self, tau):
        i = int(numpy.clip(numpy.searchsorted(self._taus, tau) - 1, 0, len(self._taus) - 2))
        w = (tau - self._taus[i])/(self._taus[i + 1] - self._taus[i])
        return (1 - w)*self._Fs[i] + w*self._Fs[i + 1]

    def F0_of(self, tau):
        return self._path(tau)
