"""Imaginary-time grids and Volterra quadrature for FT-CC (scheme of kelvin, White & Chan).

grid(ng, beta, quad) returns (ti, g, G): nodes, weights for int_0^beta, and the lower-triangular weight matrix for
int_0^{ti[y]}. 'lin' is kelvin's default (Simpson-type composite rule on a uniform grid), 'trap' the trapezoid rule.

volterra(R, D, ti, G)        out[y] = sum_{x<=y} G[y,x] exp((t_x - t_y) D) R[x]         (amplitudes, int_tbar)
volterra_adj(L, D, ti, g, G) out[s] = sum_{y>=s} g_y G[y,s] exp((t_s - t_y) D) L[y] / g_s  (multipliers, int_L)
Both use the C kernels of pyscf/lib/ftcc when available (no grid-sized temporaries), with a numpy fallback."""
import ctypes
import numpy
from pyscf import lib

try:
    libftcc = lib.load_library('libftcc')
except (OSError, ImportError):          # pragma: no cover - library not built
    libftcc = None


def _simpson_G(ng, delta):
    G = numpy.zeros((ng, ng))
    if ng > 1:
        G[1, 0] = G[1, 1] = 0.5*delta
    for y in range(2, ng):
        G[y] = G[y - 2]
        G[y, y - 2] += delta/3.0
        G[y, y - 1] += 4.0*delta/3.0
        G[y, y] += delta/3.0
    return G


def _simpson_g(ng, delta):
    g = numpy.zeros(ng)
    if ng % 2 == 0:
        g[0] += 0.5*delta
        g[1] += 0.5*delta
        for y in range(3, ng, 2):
            g[y - 2] += delta/3.0
            g[y - 1] += 4.0*delta/3.0
            g[y] += delta/3.0
    else:
        for y in range(2, ng, 2):
            g[y - 2] += delta/3.0
            g[y - 1] += 4.0*delta/3.0
            g[y] += delta/3.0
    return g


def grid(ng, beta, quad='lin'):
    delta = beta/(ng - 1.0)
    ti = numpy.arange(ng)*delta
    if quad == 'lin':
        return ti, _simpson_g(ng, delta), _simpson_G(ng, delta)
    if quad == 'trap':
        g = numpy.full(ng, delta); g[0] = g[-1] = 0.5*delta
        G = numpy.zeros((ng, ng))
        for y in range(1, ng):
            G[y, :y + 1] = delta
            G[y, 0] = G[y, y] = 0.5*delta
        return ti, g, G
    raise ValueError(f"unknown quadrature {quad}")


def _uniform(ti):
    return len(ti) < 3 or numpy.allclose(numpy.diff(ti), ti[1] - ti[0])


def volterra(R, D, ti, G):
    R = numpy.ascontiguousarray(R, dtype=float)
    ng = R.shape[0]
    D = numpy.ascontiguousarray(numpy.broadcast_to(D, R.shape[1:]), dtype=float)
    if libftcc is not None:
        out = numpy.empty_like(R)
        libftcc.FTCCvolterra_forward(out.ctypes.data_as(ctypes.c_void_p), R.ctypes.data_as(ctypes.c_void_p),
                                     numpy.ascontiguousarray(G).ctypes.data_as(ctypes.c_void_p),
                                     numpy.ascontiguousarray(ti, dtype=float).ctypes.data_as(ctypes.c_void_p),
                                     D.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(ng),
                                     ctypes.c_size_t(D.size), ctypes.c_int(int(_uniform(ti))))
        return out
    out = numpy.zeros_like(R)
    for y in range(ng):
        fac = numpy.exp((ti[:y + 1] - ti[y]).reshape((-1,) + (1,)*D.ndim)*D[None])
        out[y] = numpy.tensordot(G[y, :y + 1], fac*R[:y + 1], axes=1)
    return out


def volterra_adj(L, D, ti, g, G):
    L = numpy.ascontiguousarray(L, dtype=float)
    ng = L.shape[0]
    D = numpy.ascontiguousarray(numpy.broadcast_to(D, L.shape[1:]), dtype=float)
    if libftcc is not None:
        out = numpy.empty_like(L)
        libftcc.FTCCvolterra_adjoint(out.ctypes.data_as(ctypes.c_void_p), L.ctypes.data_as(ctypes.c_void_p),
                                     numpy.ascontiguousarray(G).ctypes.data_as(ctypes.c_void_p),
                                     numpy.ascontiguousarray(g, dtype=float).ctypes.data_as(ctypes.c_void_p),
                                     numpy.ascontiguousarray(ti, dtype=float).ctypes.data_as(ctypes.c_void_p),
                                     D.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(ng),
                                     ctypes.c_size_t(D.size), ctypes.c_int(int(_uniform(ti))))
        return out
    out = numpy.zeros_like(L)
    for s in range(ng):
        fac = numpy.exp((ti[s] - ti[s:]).reshape((-1,) + (1,)*D.ndim)*D[None])
        out[s] = numpy.tensordot(g[s:]*G[s:, s], fac*L[s:], axes=1)/g[s] if g[s] != 0 else 0.0
    return out
