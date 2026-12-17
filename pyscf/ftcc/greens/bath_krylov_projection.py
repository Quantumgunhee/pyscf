"""Dense shell projection for real, spin-independent impurity Hamiltonians.

Spin-up impurity block, alpha then beta ordering. See the workspace notes in studies/greens/BATH_KRYLOV_PROJECTION.md.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from pyscf.ftcc import FTHamiltonian
from pyscf.ftcc.greens.projection import ProjectionGF


class WindowProjection(ProjectionGF):
    """The Wick expansion is independent of window size, state and Hamiltonian."""

    _expansion = None

    def _terms(self):
        if self._expansion is None:
            super()._terms()
            WindowProjection._expansion = self.Sterms, self.Mterms
        else:
            self.Sterms, self.Mterms = self._expansion


def shells(h, sites, tol=1e-12):
    """Block Krylov basis starting at the impurities. Drop inaccessible bath modes."""
    q = np.eye(len(h))[:, sites]
    yield q
    yield from _bath_blocks(h, q, tol)


def _bath_blocks(h, q, tol):
    basis = q
    threshold = tol * max(1.0, np.linalg.norm(h, "fro"))
    while basis.shape[1] < len(h):
        x = h @ q
        for _ in range(2):
            x -= basis @ (basis.T @ x)
        u, s, _ = np.linalg.svd(x, full_matrices=False)
        q = u[:, s > threshold]
        if not q.size:
            break
        basis = np.column_stack((basis, q))
        yield q


def split_shells(h, sites, mu=0.0, tol=1e-12):
    """Run block Lanczos independently on bath energies below and above mu.

    Assign levels at mu to the upper sector. Combine both blocks at each depth.
    """
    from itertools import zip_longest

    impurity = np.eye(len(h))[:, sites]
    yield impurity
    bath = np.setdiff1d(np.arange(len(h)), sites)
    energies, vectors = np.linalg.eigh(h[np.ix_(bath, bath)])
    below = energies < mu - tol * max(1.0, np.linalg.norm(h, "fro"))

    def sector(mask):
        modes = np.eye(len(h))[:, bath] @ vectors[:, mask]
        transform = np.column_stack((impurity, modes))
        reduced = transform.T @ h @ transform
        for block in _bath_blocks(reduced, np.eye(len(reduced))[:, : len(sites)], tol):
            yield transform @ block

    for pair in zip_longest(sector(below), sector(~below)):
        yield np.column_stack([block for block in pair if block is not None])


def rotate4(tensor, c):
    return np.einsum("ip,jq,ijkl,kr,ls->pqrs", c, c, tensor, c, c, optimize=True)


def triples(proj, active, selected=None):
    """Columns expand shell strings in the window's natural-orbital strings."""
    n = proj.L
    abc = np.array([op for rank, op in proj.bas if rank == 3])
    a, b, i = abc.T[:, :, None]
    p, q, j = abc[(abc % n < active).all(axis=1)].T if selected is None else selected.T
    u = proj.U
    return (u[p, a] * u[q, b] - u[p, b] * u[q, a]) * u[j, i]


@dataclass
class ShellResult:
    k: int
    active: int
    ntriples: int
    dropped: int
    green: np.ndarray
    change: float = np.nan

    @property
    def spectral(self):
        return -self.green.imag / np.pi


class _BathProjection:
    """Supply (gamma, Gamma) as in cc.rdm12(), in the original orbital basis."""

    def __init__(self, ham, rdms, sites=(0,), *, split_bath):
        n = ham.nspatial
        sites = list(sites)
        if not sites or len(set(sites)) != len(sites) or any(i < 0 or i >= n for i in sites):
            raise ValueError("Expected distinct impurity indices in range")
        h = ham.h[:n, :n]
        if not np.allclose(ham.h, np.kron(np.eye(2), h)) or not np.allclose(h, h.T):
            raise ValueError("Expected spin-independent real symmetric hopping")
        imp = np.r_[sites, np.array(sites) + n]
        outside = np.setdiff1d(np.arange(2 * n), imp)
        for axis in range(4):
            slices = np.moveaxis(ham.eri, axis, 0)
            if any(np.any(np.abs(slices[i]) > 1e-12) for i in outside):
                raise ValueError("Interaction outside the impurity")
        self.ham, self.rdms = ham, rdms
        self.nimp = len(sites)
        self.blocks = list(split_shells(h, sites, ham.mu) if split_bath else shells(h, sites))
        self.e, self.v = np.linalg.eigh(h - ham.mu * np.eye(n))

    def solve(self, k, z, metric_tol=1e-10):
        """One shell depth, all frequencies. Output shape (nz, nimp, nimp)."""
        return self._solve(k, z, metric_tol)

    def _solve(self, k, z, metric_tol=1e-10, *, selected=None):
        """One shell depth, all frequencies. Output shape (nz, nimp, nimp)."""
        z = np.atleast_1d(np.asarray(z, dtype=complex))
        if z.ndim != 1 or not z.size or not np.all(np.isfinite(z) & (z.imag > 0)):
            raise ValueError("Use a nonempty frequency vector with Im z > 0")
        if not 0 <= k < len(self.blocks):
            raise ValueError("Shell depth outside reachable space")
        active = sum(b.shape[1] for b in self.blocks[: k + 1])
        # One extra shell suffices for the one-body commutator in M33.
        w = np.column_stack(self.blocks[: k + 2])
        n = w.shape[1]
        c = np.kron(np.eye(2), w)
        ham = FTHamiltonian(c.T @ self.ham.h @ c, rotate4(self.ham.eri, c), self.ham.mu)
        gamma, gamma2 = self.rdms
        rdms = c.T @ gamma @ c, rotate4(gamma2, c)
        proj = WindowProjection(SimpleNamespace(ham=ham), rdms, log=lambda *_: None).build()
        t = triples(proj, active, selected)
        # Put singles in shell coordinates and make triples S-orthogonal to them.
        singles = proj.U[:n, :n].T
        x = np.vstack((-proj.S[:n, n:] @ t, t))
        metric = x.T @ proj.S @ x
        d, u = np.linalg.eigh((metric + metric.T) / 2)
        keep = d > metric_tol * max(1.0, d.max())
        y = x @ (u[:, keep] / np.sqrt(d[keep]))
        m33 = y.T @ proj.M @ y
        poles, vec = np.linalg.eigh((m33 + m33.T) / 2)
        coupling = singles.T @ proj.M[:n] @ y @ vec
        static = singles.T @ proj.M[:n, :n] @ singles - (ham.h[:n, :n] - ham.mu * np.eye(n))

        # Dyson equation on the window. G0 contains every bath level, even at k=0.
        # Keep the entire window coupling for nonstationary, Hermitized CC RDMs.
        r = w.T @ self.v
        green = np.empty((len(z), self.nimp, self.nimp), dtype=complex)
        for start in range(0, len(z), 64):
            batch = slice(start, start + 64)
            freq = z[batch, None, None]
            g0 = (r / (freq - self.e)) @ r.T
            sigma = static + (coupling / (freq - poles)) @ coupling.T
            g = np.linalg.solve(np.eye(n) - g0 @ sigma, g0[:, :, : self.nimp])
            green[batch] = g[:, : self.nimp]
        return ShellResult(k, active, t.shape[1], int(sum(~keep)), green)

    def scan(self, z, tol=None, max_depth=None):
        """Stop after two small changes across the grid, or exhaust the depth budget."""
        last = None
        small = 0
        limit = len(self.blocks) - 1 if max_depth is None else max_depth
        if not 0 <= limit < len(self.blocks):
            raise ValueError("Invalid depth limit")
        for k in range(limit + 1):
            result = self.solve(k, z)
            if last is not None:
                result.change = float(np.max(np.abs(result.green - last.green)))
                small = small + 1 if tol is not None and result.change < tol else 0
            yield result
            if small == 2:
                break
            last = result


class BathKrylovProjectionGF(_BathProjection):
    """Projection onto all spin-allowed triples within the retained split bath shells.

    Each depth takes the next block from both bath energy sectors. The reference
    energy is the chemical potential, and the one-body bath enters in full.
    Supply (gamma, Gamma) as in cc.rdm12() in the original orbital basis.
    """

    def __init__(self, ham, rdms, sites=(0,)):
        super().__init__(ham, rdms, sites, split_bath=True)
