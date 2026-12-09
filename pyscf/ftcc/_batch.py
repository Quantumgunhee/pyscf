"""Grid-batched tensor contractions for the FT-CC kernels.

The CCSD kernels (_gccsd_kernels, _uccsd_kernels) are written for a single imaginary-time node. Amplitudes
carry an optional leading grid axis; integrals carry one only in the moving frame. The helpers here make every
kernel line act on a whole block of nodes at once:

* ``einsum(script, *ops, out=None, alpha=1.0)`` -- an operand whose ndim exceeds its subscript length by one
  carries the grid axis; the axis is added to the script and to the output. With ``out`` the result is
  accumulated, ``out += alpha*result``, without temporaries for the scaling or the final transpose.
  Pairwise contractions are one GEMM: the grid axis is a batch index when both operands carry it
  (FTCCbatch_dgemm, OpenMP over nodes) and a free index otherwise (one threaded GEMM). Operands are fed to the
  GEMM untransposed whenever their axis order allows it; otherwise they are permuted in parallel
  (FTCCpermute_add), which also does the accumulation into ``out``. Three-operand scripts follow the
  numpy.einsum_path order.
* ``tr(X, perm)`` -- transpose of the trailing axes.
* ``like(X, ref)`` -- copy of an integral block with the grid axis of the same-rank amplitude ``ref``.

Unbatched calls are ordinary contractions, so the kernels remain valid per node.
"""
import ctypes
import numpy
from pyscf import lib

_BATCH = 'Z'
_path_cache = {}
_plan_cache = {}
try:
    _lib = lib.load_library('libftcc')
    _lib.FTCCbatch_dgemm.restype = None
    _lib.FTCCpermute_add.restype = None
    _lib.FTCCpair_pack.restype = None
    _lib.FTCCpair_unpack_add.restype = None
except (OSError, AttributeError):          # pragma: no cover - numpy fallback
    _lib = None

_dbl = ctypes.c_double
_ptr = lambda X: X.ctypes.data_as(ctypes.c_void_p)


def permute_add(out, src, alpha=1.0, beta=1.0):
    """out = beta*out + alpha*src; src any (strided, broadcast) view of out's shape, out C-contiguous."""
    if _lib is None or not out.flags.c_contiguous or out.dtype != numpy.float64 or src.dtype != numpy.float64:
        if beta == 0:
            out[...] = alpha*src
        else:
            if beta != 1:
                out *= beta
            out += alpha*src
        return out
    src = numpy.broadcast_to(src, out.shape)
    shape = numpy.asarray(out.shape, dtype=numpy.int32)
    strides = numpy.asarray([s//8 for s in src.strides], dtype=numpy.int64)
    _lib.FTCCpermute_add(_ptr(out), _ptr(src), _ptr(shape), _ptr(strides), ctypes.c_int(out.ndim),
                         _dbl(alpha), _dbl(beta))
    return out


def _permuted(X, axes):
    Xt = X.transpose(axes)
    if Xt.flags.c_contiguous:
        return Xt
    return permute_add(numpy.empty(Xt.shape), Xt, 1.0, 0.0)


def _accumulate(out, res, sres, sout, alpha):
    """out[sout] += alpha*res[sres] (res may lack out's grid axis)."""
    if out is None:
        X = res.transpose([sres.index(c) for c in sout]) if sres != sout else res
        return X if alpha == 1 else alpha*X
    view = res.transpose([sres.index(c) for c in sout if c in sres]) if sres != sout else res
    permute_add(out, view, alpha, 1.0)
    return out


def _gemm_layout(s, batch, first, second):
    """'N' if s == batch+first+second, 'T' if s == batch+second+first, None otherwise."""
    if s == batch + first + second:
        return 'N'
    if s == batch + second + first:
        return 'T'
    return None


def _pair(sA, A, sB, B, sC, out=None, alpha=1.0):
    if (len(set(sA)) != len(sA) or len(set(sB)) != len(sB) or _lib is None
            or A.dtype != numpy.float64 or B.dtype != numpy.float64):
        res = numpy.einsum(f'{sA},{sB}->{sC}', A, B)
        return _accumulate(out, res, sC, sC, alpha)
    keepA, keepB = set(sB) | set(sC), set(sA) | set(sC)
    if any(c not in keepA for c in sA):
        sA, A = ''.join(c for c in sA if c in keepA), A.sum(axis=tuple(k for k, c in enumerate(sA) if c not in keepA))
    if any(c not in keepB for c in sB):
        sB, B = ''.join(c for c in sB if c in keepB), B.sum(axis=tuple(k for k, c in enumerate(sB) if c not in keepB))
    dims = dict(zip(sA, A.shape))
    dims.update(zip(sB, B.shape))
    batch = ''.join(c for c in sC if c in sA and c in sB)
    if len(batch) > 1 or (batch and (sA[0] != batch or sB[0] != batch)):
        res = numpy.einsum(f'{sA},{sB}->{sC}', A, B)
        return _accumulate(out, res, sC, sC, alpha)
    freeA = ''.join(c for c in sA if c not in sB)
    freeB = ''.join(c for c in sB if c not in sA)
    # contracted-index order: prefer one that leaves both operands in place
    best = None
    for contr in (''.join(c for c in sA if c in sB and c not in batch), ''.join(c for c in sB if c in sA and c not in batch)):
        la = _gemm_layout(sA, batch, freeA, contr) if A.flags.c_contiguous else None
        lb = _gemm_layout(sB, batch, contr, freeB) if B.flags.c_contiguous else None
        cost = (la is None)*A.size + (lb is None)*B.size
        if best is None or cost < best[0]:
            best = (cost, contr, la, lb)
    _, contr, la, lb = best
    if la is None:
        A = _permuted(A, [sA.index(c) for c in batch + freeA + contr]); la = 'N'
    if lb is None:
        B = _permuted(B, [sB.index(c) for c in batch + contr + freeB]); lb = 'N'
    nb = dims[batch] if batch else 1
    m = int(numpy.prod([dims[c] for c in freeA]))
    n = int(numpy.prod([dims[c] for c in freeB]))
    k = int(numpy.prod([dims[c] for c in contr]))
    sCt = batch + freeA + freeB
    if out is not None and sCt == sC and out.flags.c_contiguous and out.shape == tuple(dims[c] for c in sC):
        C, beta = out, 1.0
    else:
        C, beta = numpy.empty([dims[c] for c in sCt]), 0.0
    a = alpha if C is out else 1.0
    _lib.FTCCbatch_dgemm(ctypes.c_int(nb), ctypes.c_char(la.encode()), ctypes.c_char(lb.encode()),
                         ctypes.c_int(m), ctypes.c_int(n), ctypes.c_int(k), _dbl(a),
                         _ptr(A), ctypes.c_size_t(m*k if batch else 0), _ptr(B), ctypes.c_size_t(k*n if batch else 0),
                         _dbl(beta), _ptr(C), ctypes.c_size_t(m*n if batch else 0))
    if C is out:
        return out
    return _accumulate(out, C, sCt, sC, alpha)


def einsum(script, *ops, out=None, alpha=1.0):
    ins, sout = script.replace(' ', '').split('->')
    ins = ins.split(',')
    assert len(ins) == len(ops)
    batched = False
    subs = []
    for s, X in zip(ins, ops):
        if X.ndim == len(s) + 1:
            s = _BATCH + s
            batched = True
        else:
            assert X.ndim == len(s), (script, X.shape)
        subs.append(s)
    if batched or (out is not None and out.ndim == len(sout) + 1):
        sout = _BATCH + sout
    if len(ops) == 1:
        sres = ''.join(c for c in sout if c in subs[0])
        return _accumulate(out, numpy.einsum(f'{subs[0]}->{sres}', ops[0]), sres, sout, alpha)
    if len(ops) == 2:
        if out is not None and not batched and _BATCH in sout:          # unbatched result into a batched target
            res = _pair(subs[0], ops[0], subs[1], ops[1], sout[1:])
            return _accumulate(out, res, sout[1:], sout, alpha)
        return _pair(subs[0], ops[0], subs[1], ops[1], sout, out, alpha)
    sres = sout if batched or out is None else sout.lstrip(_BATCH)
    key = (','.join(subs) + '->' + sres, tuple(X.shape for X in ops))
    path = _path_cache.get(key)
    if path is None:
        path = numpy.einsum_path(key[0], *ops, optimize='optimal')[0][1:]
        _path_cache[key] = path
    subs, ops = list(subs), list(ops)
    for step in path:
        assert len(step) == 2
        i, j = sorted(step, reverse=True)
        sA, A = subs.pop(i), ops.pop(i)
        sB, B = subs.pop(j), ops.pop(j)
        rest = set(sres).union(*subs)
        sC = ''.join(dict.fromkeys(c for c in sB + sA if c in rest))
        if _BATCH in sC:                               # keep the grid axis leading (batched GEMM)
            sC = _BATCH + sC.replace(_BATCH, '')
        subs.append(sC)
        ops.append(_pair(sB, B, sA, A, sC))
    (s,), (X,) = subs, ops
    if s != sres:
        X = numpy.einsum(f'{s}->{sres}', X)
    return _accumulate(out, X, sres, sout, alpha) if out is not None else (X if alpha == 1 else alpha*X)


def tr(X, perm):
    if X.ndim == len(perm) + 1:
        perm = (0,) + tuple(p + 1 for p in perm)
    return X.transpose(perm)


def like(X, ref):
    """copy of integral block X with ref's grid axis (if any); ref is the same-rank amplitude it is combined with."""
    if ref.ndim == X.ndim + 1:
        return numpy.array(numpy.broadcast_to(X, (ref.shape[0],) + X.shape))
    return numpy.array(X, dtype=numpy.result_type(X, ref))


# ---------------------------------------------------------------------------------------------------- pair packing
# A four-index tensor X[p,q,r,s] (optionally with a leading grid axis) that is invariant under the simultaneous swap
# (p<->q, r<->s) -- e.g. <pq|rs>, T2(ab)[a,b,i,j], L2(ab), tau = T2 + t t -- is block diagonal in the symmetric /
# antisymmetric pair bases  (e_pq + e_qp)/sqrt2, e_pp  and  (e_pq - e_qp)/sqrt2  (p < q). A ladder product
# sum_rs A[p,q,r,s] B[r,s,t,u] of two such tensors is then two GEMMs of dimension m(m+1)/2 and m(m-1)/2: 1/4 of
# the m^6 flops. pack/unpack cost O(m^4).
_pair_idx = {}
_S2 = numpy.sqrt(0.5)


def _pidx(m):
    if m not in _pair_idx:
        iu = numpy.triu_indices(m, 1)
        _pair_idx[m] = (numpy.arange(m), iu[0], iu[1])
    return _pair_idx[m]


def pack(X):
    """(X++, X--) of a pair-symmetric tensor X[..., p, q, r, s] (FTCCpair_pack)."""
    m = X.shape[-1]
    lead = X.shape[:-4]
    if _lib is None:
        return _pack_np(X)
    Xc = numpy.ascontiguousarray(X, dtype=numpy.float64)
    nb = int(numpy.prod(lead)) if lead else 1
    npl, nmi = m*(m + 1)//2, m*(m - 1)//2
    pp = numpy.empty(lead + (npl, npl)); mm = numpy.empty(lead + (nmi, nmi))
    _lib.FTCCpair_pack(_ptr(pp), _ptr(mm), _ptr(Xc), ctypes.c_int(nb), ctypes.c_int(m))
    return pp, mm


def unpack(P, out=None, alpha=1.0):
    """inverse of pack; with out: out += alpha*X (FTCCpair_unpack_add)."""
    pp, mm = P
    m = int(round((numpy.sqrt(8*pp.shape[-1] + 1) - 1)/2))
    lead = pp.shape[:-2]
    if _lib is None:
        return _unpack_np(P, out, alpha)
    if out is None:
        out, alpha_ = numpy.zeros(lead + (m,)*4), alpha
    else:
        alpha_ = alpha
    if not out.flags.c_contiguous or out.shape != lead + (m,)*4:
        X = unpack(P)
        permute_add(out, numpy.broadcast_to(X, out.shape), alpha, 1.0)
        return out
    nb = int(numpy.prod(lead)) if lead else 1
    pp = numpy.ascontiguousarray(pp); mm = numpy.ascontiguousarray(mm)
    _lib.FTCCpair_unpack_add(_ptr(out), _ptr(pp), _ptr(mm), ctypes.c_int(nb), ctypes.c_int(m), _dbl(alpha_))
    return out


def _pack_np(X):
    """(X++, X--) of a pair-symmetric tensor X[..., p, q, r, s]."""
    m = X.shape[-1]
    d, i, j = _pidx(m)
    Xp = numpy.concatenate([X[..., d, d, :, :], (X[..., i, j, :, :] + X[..., j, i, :, :])*_S2], axis=-3)
    Xm = (X[..., i, j, :, :] - X[..., j, i, :, :])*_S2
    pp = numpy.concatenate([Xp[..., d, d], (Xp[..., i, j] + Xp[..., j, i])*_S2], axis=-1)
    mm = (Xm[..., i, j] - Xm[..., j, i])*_S2
    return pp, mm


def _unpack_np(P, out=None, alpha=1.0):
    """inverse of pack; with out: out += alpha*X."""
    pp, mm = P
    m = int(round((numpy.sqrt(8*pp.shape[-1] + 1) - 1)/2))
    d, i, j = _pidx(m)
    lead = pp.shape[:-2]
    Yp = numpy.empty(lead + (pp.shape[-2], m, m))
    Yp[..., d, d] = pp[..., :m]
    Yp[..., i, j] = Yp[..., j, i] = pp[..., m:]*_S2
    Ym = numpy.zeros(lead + (mm.shape[-2], m, m))
    Ym[..., i, j] = mm*_S2
    Ym[..., j, i] = -Ym[..., i, j]
    X = numpy.empty(lead + (m, m, m, m))
    X[..., d, d, :, :] = Yp[..., :m, :, :]
    X[..., i, j, :, :] = (Yp[..., m:, :, :] + Ym)*_S2
    X[..., j, i, :, :] = (Yp[..., m:, :, :] - Ym)*_S2
    if out is None:
        return X if alpha == 1 else alpha*X
    permute_add(out, X, alpha, 1.0)
    return out


def pmm(A, B, out=None, alpha=1.0):
    """packed ladder product sum_rs A[p,q,r,s] B[r,s,t,u]; with out (packed): out += alpha*AB."""
    if out is None:
        return einsum('PQ,QS->PS', A[0], B[0]), einsum('PQ,QS->PS', A[1], B[1])
    einsum('PQ,QS->PS', A[0], B[0], out=out[0], alpha=alpha)
    einsum('PQ,QS->PS', A[1], B[1], out=out[1], alpha=alpha)
    return out
