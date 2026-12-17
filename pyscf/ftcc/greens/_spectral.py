"""Spectral corrections for overlap screening and projected PCG."""
import warnings

import numpy as np


def _correction(base, w, factors):
    # Keep only the compressed correction alive after setup.
    def apply(r):
        return base(r) + w @ (factors * (w.T @ r))
    return apply


def adaptive_pinv(sop, base, proj, dual, d, q, pcg, tol, max_rank):
    """Return a fixed linear inverse approximation and pilot diagnostics.

    H = D^-1/2 P.T S P D^-1/2 has nullspace sqrt(D) Q after deflation.
    Approximate H-I on its orthogonal complement. Replacing identity by
    1/e along orthonormal Ritz vectors preserves positivity for e > 0.
    The outer projections map this inverse back to the retained coordinates.
    """
    n = len(d)
    scale = np.sqrt(d[:, None])
    null = np.empty((n, 0)) if q is None else np.linalg.qr(scale*q)[0]
    limit = min(max_rank, n - null.shape[1])
    rng = np.random.default_rng(123)
    rhs = dual(rng.standard_normal((n, 2)))
    norms = np.linalg.norm(rhs, axis=0)
    z = hz = np.empty((n, 0))

    def scaled(y):
        # Bound the temporary tensors in the spin-block overlap contractions.
        out = np.empty_like(y)
        for j in range(0, y.shape[1], 24):
            out[:, j:j+24] = sop(y[:, j:j+24]/scale)/scale
        return out

    info = dict(width=0, rank=0, residuals=[])
    best, best_err = base, np.inf
    apply = base
    rank = 0
    while True:
        x, _, _ = pcg(sop, apply, rhs, tol, 16, d)
        err = np.linalg.norm(sop(x) - rhs, axis=0)
        worst = np.max(err / np.where(norms > 0, norms, 1.))
        info['residuals'].append(float(worst))
        if worst < best_err:
            best, best_err = apply, worst
            info['rank'] = rank
        if worst <= tol:
            return best, info
        block = min(64, limit - z.shape[1])
        if block == 0:
            break
        y = rng.standard_normal((n, block))
        y -= null @ (null.T @ y)
        for _ in range(4):
            y = scaled(y) - y
            y -= null @ (null.T @ y)
            y = np.linalg.qr(y)[0]
        for _ in range(2):
            y -= z @ (z.T @ y)
            y -= null @ (null.T @ y)
            y = np.linalg.qr(y)[0]
        # QR may complete a rank-deficient block in a forbidden direction.
        if np.linalg.norm(z.T @ y) + np.linalg.norm(null.T @ y) > 1e-9:
            break
        z = np.hstack((z, y))
        hz = np.hstack((hz, scaled(y)))
        info['width'] = z.shape[1]
        c = z.T @ hz
        e, u = np.linalg.eigh((c + c.T)*.5)
        if not np.isfinite(e).all() or e.min() <= 0:
            break
        keep = abs(e - 1) > .15
        rank = int(keep.sum())
        w = proj((z @ u[:, keep])/scale)
        apply = _correction(base, w, (1/e[keep] - 1)[:, None])

    warnings.warn(f"Adaptive PCG pilot missed {tol:g} in 16 steps at width {info['width']}. "
                  f"Using best tested rank {info['rank']} (residual {best_err:.2e}).")
    return best, info


def screening_pinv(sop, d, g, cutoff, limit, sketch_tol):
    """Regularized inverse for LOBPCG before removing indefinite directions.

    Sketch H-I for H = D^-1/2 (S-cutoff*G) D^-1/2. The number of negative
    Ritz values is only a lower bound. Never use it to skip screening.
    With sketch_tol=None take a single block of the requested width.
    """
    n = len(d)
    scale = np.sqrt(d[:, None])
    limit = min(limit, n)
    rng = np.random.default_rng(17)
    z = hz = np.empty((n, 0))
    info = dict(width=0, estimate=0, tail=[])

    def shifted(y):
        out = np.empty_like(y)
        for j in range(0, y.shape[1], 24):
            x = y[:, j:j+24]/scale
            out[:, j:j+24] = (sop(x) - cutoff*(g @ x))/scale
        return out

    def complement(x):
        return x - z @ (z.T @ x)

    def tail_estimate():
        # Independent of the sketch, identical probes across widths.
        a = complement(np.random.default_rng(99).standard_normal((n, 4)))
        for _ in range(4):
            norms = np.linalg.norm(a, axis=0)
            a /= np.where(norms > 0, norms, 1.)
            a = complement(shifted(a) - a)
        return float(np.linalg.norm(a, axis=0).max())

    while True:
        width = z.shape[1]
        if sketch_tol is not None:
            tail = tail_estimate() if width < n else 0.
            info['tail'].append(tail)
            if tail <= sketch_tol:
                break
        if width == limit:
            if sketch_tol is not None:
                warnings.warn(f"LOBPCG sketch reached width {limit} with estimated tail "
                              f"{tail:.3g} above {sketch_tol:g}. Continuing with exact screening.")
            break
        block = limit if sketch_tol is None else min(32, limit - width)
        y = rng.standard_normal((n, block))
        for _ in range(4):
            y = complement(y)
            y = np.linalg.qr(complement(shifted(y) - y))[0]
        if width:
            # Rank-deficient blocks may include arbitrary QR completion vectors.
            y = np.linalg.qr(complement(y))[0]
            if np.linalg.norm(z.T @ y) > 1e-9:
                warnings.warn("LOBPCG sketch lost orthogonality. Using the previous width.")
                break
        z = np.hstack((z, y))
        hz = np.hstack((hz, shifted(y)))

    def base(r):
        return r/d[:, None]

    if not width:
        return base, info
    c = z.T @ hz
    e, u = np.linalg.eigh((c + c.T)*.5)
    info.update(width=width, estimate=int(np.count_nonzero(e < 0)))
    # Replace identity by a positive inverse magnitude in the Ritz space.
    w = (z @ u)/scale
    return _correction(base, w, (1/np.maximum(abs(e), .05) - 1)[:, None]), info
