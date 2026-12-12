"""Imaginary-time marching solver for the FT-CC amplitude and Lambda equations.

The discretized FT-CC amplitude equations (kelvin's quadrature) are, for every amplitude block c,
    X_c(y) = sum_{x<=y} G[y,x] exp((t_x - t_y) D_c) R_c[X(x)]                       (quadrature.volterra)
with R the CC residual before the Volterra step. They are causal: node y depends on nodes x <= y only. Instead of
Picard sweeps over the whole trajectory, they are solved node by node,
    X(y) = A(y) + G[y,y] R[X(y)],    A(y) fixed by the converged nodes x < y,
with a short local fixed-point iteration for the implicit self-term (G[y,y] = dtau/3 for the Simpson grid), started from the
previous node. (Anderson mixing of the local iteration and polynomial extrapolation of the start were tried: both
increased the work.) The
Lambda equations,
    L(s) = Phi_s[Lt(s)],   Lt_c(s) = sum_{y>=s} (g_y/g_s) G[y,s] exp((t_s - t_y) D_c) L_c(y)   (quadrature.volterra_adj)
are anti-causal and are marched from s = ng-1 down to 0 the same way. Same equations and quadrature, same solution;
the transient growth of the global Picard iteration (which diverges at low T / strong coupling) does not arise, and
the cost is ~8-15 sweep-equivalents of residual evaluations instead of tens to hundreds of sweeps.

History sums in O(1) per node. kelvin's grids satisfy G[y,x] = G[y-k,x] for x < y-k (k = 2 for the Simpson 'lin'
grid, k = 1 for 'trap'). With dG = G - G shifted by k rows (dG[y,x] = 0 for x < y-k):
    forward   A(y) = exp((t_{y-k} - t_y) D) X(y-k) + sum_{x=y-k}^{y-1} dG[y,x] exp((t_x - t_y) D) R(x)
    backward  H(j) = g_j L(j) + exp((t_j - t_{j+k}) D) H(j+k),
              g_s Lt(s) = sum_{j=s}^{s+k} dG[j,s] exp((t_s - t_j) D) H(j)        (telescoping G[y] = sum dG over y-mk)
Any other weight matrix falls back to the direct O(ng) sums (k = ng).

Local convergence is measured in the weighted metric |dX_c * w_c| (w = products of sqrt(n), sqrt(1-n) over the hole
and particle indices): the raw amplitudes carry components growing like exp(beta |D|) that enter every physical
quantity only through these weights."""
import numpy


def grid_structure(G, kmax=4, rtol=1e-13):
    """smallest k <= kmax with G[j, :j-k] = G[j-k, :j-k] for all j >= k; ng if none (direct sums)."""
    ng = G.shape[0]
    scale = abs(G).max() or 1.0
    for k in range(1, min(kmax, ng - 1) + 1):
        if all(j - k <= 0 or abs(G[j, :j - k] - G[j - k, :j - k]).max() <= rtol*scale for j in range(k, ng)):
            return k
    return ng


def _increments(G, k):
    dG = numpy.array(G, dtype=float)
    if k < G.shape[0]:
        dG[k:] -= G[:-k]
    return dG


def _wnorm(xs, ws):
    return numpy.sqrt(sum(numpy.linalg.norm(x*w)**2 for x, w in zip(xs, ws)))


def march_forward(ti, G, D, W, setup, residual, shapes, tol=1e-12, max_iter=200, label='FT-CC'):
    """X_c(y) = sum_{x<=y} G[y,x] exp((t_x - t_y) D_c) R_c[X(x)], node by node.
    setup(y) -> ctx (e.g. node integrals); residual(ctx, Xy) -> list of residual blocks; Xy and the result carry a
    leading node axis of length 1. Returns (X, local iteration counts per node)."""
    ng, nc = len(ti), len(shapes)
    k = grid_structure(G)
    dG = _increments(G, k)
    X = [numpy.zeros((ng,) + tuple(s)) for s in shapes]
    R = {}
    iters = numpy.zeros(ng, dtype=int)
    for y in range(ng):
        A = []
        for c in range(nc):
            a = numpy.zeros(shapes[c])
            if k < ng and y >= k:
                a += numpy.exp((ti[y - k] - ti[y])*D[c])*X[c][y - k]
            for x in range(max(0, y - k), y):
                if dG[y, x] != 0.0:
                    a += dG[y, x]*numpy.exp((ti[x] - ti[y])*D[c])*R[x][c]
            A.append(a)
        gyy = dG[y, y]
        ctx = setup(y)
        xy = [X[c][y - 1].copy() if y > 0 else numpy.zeros(shapes[c]) for c in range(nc)]
        for it in range(max_iter):
            r = residual(ctx, [v[None] for v in xy])
            new = [A[c] + gyy*r[c][0] for c in range(nc)]
            d = _wnorm([a - b for a, b in zip(new, xy)], W)
            xy = new
            if not numpy.isfinite(d):
                raise RuntimeError(f"{label} marching: local iteration diverged at node {y}")
            if d <= tol*(1.0 + _wnorm(xy, W)):
                break
        else:
            raise RuntimeError(f"{label} marching: node {y} not converged (change {d:.1e})")
        for c in range(nc):
            X[c][y] = xy[c]
        R[y] = [rc[0] for rc in r]          # X(y) = A(y) + G[y,y] R(y) holds exactly with this R
        R.pop(y - k, None)
        iters[y] = it + 1
    return X, iters


def march_backward(ti, g, G, D, W, setup, update, shapes, tol=1e-12, max_iter=200, label='FT-CC'):
    """L(s) = Phi_s[Lt(s)], Lt = volterra_adj(L), from s = ng-1 down to 0. update(ctx, Lt_s) -> list of blocks of
    L(s) (leading node axis of length 1). Returns (L, local iteration counts per node)."""
    ng, nc = len(ti), len(shapes)
    k = grid_structure(G)
    dG = _increments(G, k)
    L = [numpy.zeros((ng,) + tuple(s)) for s in shapes]
    H = {}
    iters = numpy.zeros(ng, dtype=int)
    for s in range(ng - 1, -1, -1):
        rest, B = [], []
        for c in range(nc):
            rc = numpy.zeros(shapes[c])
            if k < ng and s + k < ng:
                rc += numpy.exp((ti[s] - ti[s + k])*D[c])*H[s + k][c]
            b = dG[s, s]*rc
            for j in range(s + 1, min(s + k, ng - 1) + 1 if k < ng else ng):
                if dG[j, s] != 0.0:
                    b = b + dG[j, s]*numpy.exp((ti[s] - ti[j])*D[c])*H[j][c]
            rest.append(rc)
            B.append(b/g[s] if g[s] != 0 else numpy.zeros(shapes[c]))
        gss = dG[s, s] if g[s] != 0 else 0.0
        ctx = setup(s)
        ls = [L[c][s + 1].copy() if s < ng - 1 else numpy.zeros(shapes[c]) for c in range(nc)]
        for it in range(max_iter):
            new = update(ctx, [(B[c] + gss*ls[c])[None] for c in range(nc)])
            new = [x[0] for x in new]
            d = _wnorm([a - b for a, b in zip(new, ls)], W)
            ls = new
            if not numpy.isfinite(d):
                raise RuntimeError(f"{label} Lambda marching: local iteration diverged at node {s}")
            if d <= tol*(1.0 + _wnorm(ls, W)):
                break
        else:
            raise RuntimeError(f"{label} Lambda marching: node {s} not converged (change {d:.1e})")
        for c in range(nc):
            L[c][s] = ls[c]
        H[s] = [g[s]*ls[c] + rest[c] for c in range(nc)]
        H.pop(s + k, None)
        iters[s] = it + 1
    return L, iters
