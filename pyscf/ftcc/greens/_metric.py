"""Exact overlap products for the spin-up rank-1 and rank-3 projection."""
import numpy as np
from scipy.sparse import eye


class SpinMetric:
    """Packed spin blocks for the two cumulant contractions.

    With x antisymmetric in its first two indices, the normal-ordered product is
        D x_abi + 1/2 sum_cd lambda_cdab x_cdi
                + (1 - P_ab) sum_dj lambda_idbj x_adj.
    Singles have unit overlap and no coupling to normal-ordered triples.
    """

    def __init__(self, pg):
        L, m = pg.L, pg.m
        self.diag, transform = pg.gaussian_metric()
        # T = I + N with N^2 = 0. Raw S = T^{-T} S_normal T^{-1}.
        self.inv = (2*eye(len(self.diag)) - transform).tocsr()
        lam = pg.ev.T['L2']
        a, b, i = np.array([op for r, op in pg.bas if r == 3]).T
        indices = np.zeros((m, m, m), dtype=np.intp)
        signs = np.zeros_like(indices, dtype=np.int8)
        indices[a, b, i] = indices[b, a, i] = np.arange(L, len(self.diag))
        signs[a, b, i], signs[b, a, i] = 1, -1
        self.blocks = []
        spins = np.arange(m) // L
        for spin in (0, 1):
            spectator = np.arange(spin*L, (spin+1)*L)
            # PP: ordered pairs c < d absorb the factor 1/2. Spectator i.
            c, d = np.triu_indices(m, 1)
            keep = spins[c] + spins[d] == spin
            c, d = c[keep], d[keep]
            if len(c):
                mat = lam[c[:, None], d[:, None], c, d]
                ids = indices[c[:, None], d[:, None], spectator]
                self.blocks.append(((mat + mat.T)*0.5, ids, None))

            # PH: row (b,i), column (d,j), spectator a. Both orientations
            # use the same map for gathering x and scattering the result.
            d, j = np.nonzero(spins[:, None] + spin == spins)
            mat = lam[j[:, None], d, d[:, None], j]
            idx = (spectator, d[:, None], j[:, None])
            self.blocks.append(((mat + mat.T)*0.5, indices[idx], signs[idx]))

        self.nbytes = sum(a.nbytes for block in self.blocks for a in block if a is not None)
        self.nbytes += sum(a.nbytes for a in (self.diag, self.inv.data, self.inv.indices, self.inv.indptr))

    def __call__(self, x):
        single = x.ndim == 1
        vec = self.inv @ (x[:, None] if single else x)
        out = self.diag[:, None]*vec
        for mat, ids, signs in self.blocks:
            block = vec[ids]
            if signs is not None:
                block *= signs[:, :, None]
            y = (mat @ block.reshape(len(mat), -1)).reshape(block.shape)
            if signs is None:
                out[ids] += y
            else:
                # Each orientation visits a packed index at most once.
                # Zero signs correspond to forbidden equal creation indices.
                for direction in (1, -1):
                    select = signs == direction
                    out[ids[select]] += direction*y[select]
        result = self.inv.T @ out
        return result[:, 0] if single else result
