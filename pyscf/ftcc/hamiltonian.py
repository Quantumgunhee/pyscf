"""Grand-canonical model Hamiltonians in the spin-orbital basis for pyscf.ftcc.

K = H - mu N,  H = const + sum_pq h_pq a+_p a_q + 1/4 sum_pqrs eri_pqrs a+_p a+_q a_s a_r,
eri antisymmetrized (<pq||rs>). Spin orbitals are ordered alpha block then beta block (nspatial each)."""
import numpy


class FTHamiltonian:
    def __init__(self, h, eri, mu=0.0, const=0.0, nspatial=None):
        self.h = numpy.asarray(h, dtype=float)
        self.eri = numpy.asarray(eri, dtype=float)
        self.mu = float(mu)
        self.const = float(const)
        self.nso = self.h.shape[0]
        self.nspatial = nspatial if nspatial is not None else self.nso//2

    def fock(self, P):
        """F[P]_pq = h_pq + sum_rs <pr||qs> P_sr   (P_sr = <a+_r a_s>)"""
        return self.h + numpy.einsum('prqs,sr->pq', self.eri, P)


def _so_eri_from_spatial(Us):
    """antisymmetrized spin-orbital <pq||rs> from a spatial same-site density-density interaction Us[i,j,k,l]."""
    n = Us.shape[0]
    V = numpy.zeros((2*n,)*4)
    V[n:, :n, n:, :n] = Us
    V[:n, n:, n:, :n] = -Us
    V[:n, n:, :n, n:] = Us
    V[n:, :n, :n, n:] = -Us
    return V


def hubbard_1d(L, t=1.0, U=0.0, pbc=False, mu=None):
    """1D Hubbard chain (pbc=False) or ring; mu defaults to U/2 (half filling)."""
    T = numpy.zeros((L, L))
    for i in range(L - 1):
        T[i, i + 1] = T[i + 1, i] = -t
    if pbc and L > 2:
        T[0, L - 1] = T[L - 1, 0] = -t
    Us = numpy.zeros((L,)*4)
    for i in range(L):
        Us[i, i, i, i] = U
    return FTHamiltonian(numpy.kron(numpy.eye(2), T), _so_eri_from_spatial(Us), U/2 if mu is None else mu, nspatial=L)


def anderson_impurity(U, eps_d=None, bath_levels=(-1.0, 0.0, 1.0), hyb=0.6, mu=0.0):
    """single-impurity Anderson model: impurity site 0 (level eps_d, default -U/2), bath sites with given levels,
    hybridization hyb (scalar or per bath site)."""
    nb = len(bath_levels)
    L = nb + 1
    T = numpy.zeros((L, L))
    T[0, 0] = -U/2 if eps_d is None else eps_d
    V = numpy.broadcast_to(numpy.asarray(hyb, dtype=float), (nb,))
    for k, e in enumerate(bath_levels):
        T[k + 1, k + 1] = e
        T[0, k + 1] = T[k + 1, 0] = V[k]
    Us = numpy.zeros((L,)*4); Us[0, 0, 0, 0] = U
    return FTHamiltonian(numpy.kron(numpy.eye(2), T), _so_eri_from_spatial(Us), mu, nspatial=L)
