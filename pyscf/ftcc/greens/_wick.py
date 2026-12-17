"""Symbolic Wick contractions for the cumulant-truncated thermal functional, evaluated as einsum terms.

The functional is defined by natural occupations n (gamma diagonal) and the 2-cumulant L2[p,q,r,s] = lambda2(pq;rs)
(cumulant of <p+ q+ s r>), with lambda_{>=3} = 0 - exact for the projective FT-CC thermal state, and the standard
cumulant truncation for Lambda-based RDMs. For an ordered product of single fermion operators the expectation value is
a sum over partitions of the operator slots into
    pairs  (i < j):  c_i a_j -> n_i d_ij,   a_i c_j -> (1 - n_i) d_ij
    quads  (2 creators + 2 annihilators) -> sign * L2[k1, k2, l1, l2]
with the sign of the permutation that brings the blocks together. Kronecker deltas are merged symbolically; equivalent
terms are canonicalized and their coefficients summed. Terms of <O_X^+ [K, O_Y]> in which no block links K to O_Y
cancel exactly between the K O_Y and O_Y K orderings and are skipped."""
import itertools
from collections import defaultdict
import numpy
from opt_einsum import contract, contract_expression

LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def perm_parity(seq):
    seq = list(seq); s = 1
    for i in range(len(seq)):
        while seq[i] != i:
            j = seq[i]; seq[i], seq[j] = seq[j], seq[i]; s = -s
    return s


def partitions(slots):
    """slots: list of (kind, label) with kind 'c' or 'a'. Yields (sign, factors, deltas, blocks)."""
    nsl = len(slots)

    def rec(remaining, blocks):
        if not remaining:
            yield list(blocks)
            return
        i = remaining[0]; rest = remaining[1:]
        for j in rest:
            if slots[i][0] != slots[j][0]:
                yield from rec([x for x in rest if x != j], blocks + [(i, j)])
        for trio in itertools.combinations(rest, 3):
            blk = (i,) + trio
            if sum(slots[x][0] == 'c' for x in blk) == 2:
                yield from rec([x for x in rest if x not in trio], blocks + [blk])
    for blocks in rec(list(range(nsl)), []):
        sign = perm_parity([x for b in blocks for x in b])
        factors, deltas = [], []
        for b in blocks:
            if len(b) == 2:
                i, j = b
                factors.append(('n' if slots[i][0] == 'c' else 'm', slots[i][1])); deltas.append((slots[i][1], slots[j][1]))
            else:
                ks = [x for x in b if slots[x][0] == 'c']; ls = [x for x in b if slots[x][0] == 'a']
                pos = {x: t for t, x in enumerate(b)}
                sign *= perm_parity([pos[x] for x in (ks[0], ks[1], ls[1], ls[0])])
                factors.append(('L2', slots[ks[0]][1], slots[ks[1]][1], slots[ls[0]][1], slots[ls[1]][1]))
        yield sign, factors, deltas, blocks


def _canon(facs, eyes, external):
    def sig(f):
        return (f[0],) + tuple(('E', external.index(l)) if l in external else ('I',) for l in f[1:])
    facs = sorted(facs, key=sig)
    ren, k, out = {}, 0, []
    for f in facs:
        lab = []
        for l in f[1:]:
            if l in external:
                lab.append(l)
            else:
                if l not in ren:
                    ren[l] = f"_{k}"; k += 1
                lab.append(ren[l])
        out.append((f[0],) + tuple(lab))
    return (tuple(out), tuple(sorted(eyes)))


def canonical_terms(jobs, external, connect=None):
    """jobs: list of (slots, coef_factors, prefactor). An optional fourth entry supplies initial Kronecker deltas."""
    acc = defaultdict(float)
    for slots, coef_factors, pref, *extra in jobs:
        ks = set(i for i, s in enumerate(slots) if connect and s[1] in connect[0])
        ys = set(i for i, s in enumerate(slots) if connect and s[1] in connect[1])
        for sign, factors, deltas, blocks in partitions(slots):
            if connect and not any((set(b) & ks) and (set(b) & ys) for b in blocks):
                continue
            parent = {}

            def find(x):
                parent.setdefault(x, x)
                while parent[x] != x:
                    parent[x] = parent[parent[x]]; x = parent[x]
                return x
            for x, y in deltas + (extra[0] if extra else []):
                rx, ry = find(x), find(y)
                if rx != ry:
                    if ry in external and rx not in external:
                        rx, ry = ry, rx
                    parent[ry] = rx
            labels = set([l for f in factors + coef_factors for l in f[1:]] + list(external))
            classes = defaultdict(list)
            for l in labels:
                classes[find(l)].append(l)
            rep, eyes = {}, []
            for r, mem in classes.items():
                ext = sorted([x for x in mem if x in external], key=external.index)
                base = ext[0] if ext else r
                for x in mem:
                    rep[x] = base
                for e in ext[1:]:
                    eyes.append((base, e))
            facs = [(f[0],) + tuple(rep[l] for l in f[1:]) for f in factors + coef_factors]
            acc[_canon(facs, eyes, external)] += pref*sign
    return {k: v for k, v in acc.items() if abs(v) > 1e-14}


class Evaluator:
    """Numerical evaluation of canonical terms with external indices restricted to spin sectors
    (spin orbitals 0..L-1 up, L..2L-1 down)."""

    def __init__(self, n, L2, h, V, L):
        self.L = L
        self.T = {'n': numpy.asarray(n), 'm': 1.0 - numpy.asarray(n), 'L2': L2, 'h': h}
        if V is not None:
            self.T['V'] = V
        self.sec = {'u': slice(0, L), 'd': slice(L, 2*L)}
        self._expr_cache = {}

    def _operands(self, facs, eyes, secof, external):
        letters = {}

        def let(l):
            if l not in letters:
                letters[l] = LETTERS[len(letters)]
            return letters[l]
        for e in external:
            let(e)
        ops, subs = [], []
        for f in facs:
            arr = self.T[f[0]]
            sl = tuple(self.sec[secof[l]] if l in external else slice(None) for l in f[1:])
            ops.append(arr[sl]); subs.append(''.join(let(l) for l in f[1:]))
        for b, e in eyes:
            ops.append(numpy.eye(self.L)); subs.append(let(b) + let(e))
        present = set(''.join(subs))
        for e in external:
            if let(e) not in present:
                ops.append(numpy.ones(self.L)); subs.append(let(e))
        return ops, subs, let

    def eval_terms(self, terms, external, pattern):
        out = numpy.zeros((self.L,)*len(external))
        secof = dict(zip(external, pattern))
        for (facs, eyes), coef in terms.items():
            if any(secof[b] != secof[e] for b, e in eyes):
                continue
            ops, subs, let = self._operands(facs, eyes, secof, external)
            expr = ','.join(subs) + '->' + ''.join(let(e) for e in external)
            out += coef*contract(expr, *ops, optimize='greedy')
        return out

    def matvec_terms(self, terms, extX, extY, patX, patY, xY, key, transpose=False):
        """sum_terms coef * term[X, Y] x[Y, z] -> tensor over (X, z) (sector-restricted; z = batch of vectors).
        Contraction paths are compiled once per term and reused."""
        external = list(extX) + list(extY)
        secof = dict(zip(external, patX + patY))
        out = numpy.zeros((self.L,)*len(extY if transpose else extX) + xY.shape[-1:])
        for t, ((facs, eyes), coef) in enumerate(terms.items()):
            if any(secof[b] != secof[e] for b, e in eyes):
                continue
            ops, subs, let = self._operands(facs, eyes, secof, external)
            zl = LETTERS[-1]
            inn, outl = (extX, extY) if transpose else (extY, extX)
            expr = (','.join(subs) + ',' + ''.join(let(e) for e in inn) + zl + '->'
                    + ''.join(let(e) for e in outl) + zl)
            ck = (key, t, transpose, xY.shape[-1])
            if ck not in self._expr_cache:
                self._expr_cache[ck] = contract_expression(expr, *[o.shape for o in ops], xY.shape, optimize='greedy')
            out += coef*self._expr_cache[ck](*ops, xY)
        return out


class WickCacheLimitError(MemoryError):
    """A block's precomputed tensors would exceed the compilation budget."""


class CompiledTerms:
    """Matrix-free product with a sum of canonical terms, compiled once (vector-independent intermediates).

    out[outl] = sum_terms coef * term[X, Y] x[inl]   (inl, outl = Y, X, or X, Y for the transpose)

    Per term: Kronecker deltas are resolved into index classes (repeated classes become diagonals of x or of the
    output); the factors split into components connected by summed (internal) indices; every component with at most
    `cap` free indices is precomputed (O(m^6) once at most, O(m^cap) stored), larger ones are kept as their factors;
    pieces whose free indices are covered by another piece are absorbed into it, and pairs linked by a summed index
    are contracted while the result keeps at most `cap` free indices (no outer products: they would add storage and
    make pieces term-specific). Terms whose remaining contraction with x is identical apart from one
    designated piece are summed into a single group (that piece accumulated with the coefficients). One product is then
    one cached contraction per group instead of one per term."""

    absorb = True           # merge a piece into another that covers its free indices (makes a copy)
    link = True             # contract pieces sharing a summed index (<= cap free indices)
    min_internal = 0        # precompute a component only if it sums over at least this many internal indices

    def __init__(self, ev, terms, extX, extY, patX, patY, transpose=False, cap=4, cache=None,
                 max_bytes=None):
        self.L = ev.L
        cache = {} if cache is None else cache            # pieces shared across blocks and directions
        remaining = max_bytes
        itemsize = numpy.result_type(float, *ev.T.values()).itemsize

        def reserve(elements):
            nonlocal remaining
            if remaining is not None:
                remaining -= elements * itemsize
                if remaining < 0:
                    raise WickCacheLimitError("Wick intermediate budget exceeded")
        inn, outl = (list(extX), list(extY)) if transpose else (list(extY), list(extX))
        external = list(extX) + list(extY)
        secof = dict(zip(external, patX + patY))
        order = {l: k for k, l in enumerate(external)}
        self.nout = len(outl)
        groups = {}
        for (facs, eyes), coef in terms.items():
            if any(secof[b] != secof[e] for b, e in eyes):
                continue
            rep = {l: l for l in external}
            for b, e in eyes:                                   # canonical eyes: (class base, member)
                rep[e] = rep[b]
            cls = lambda l: rep.get(l, l)
            inv = tuple(cls(l) for l in inn)
            outv = tuple(cls(l) for l in outl)
            extc = set(inv) | set(outv)
            fl = [(f[0], tuple(cls(l) for l in f[1:])) for f in facs]

            def arr(name, labs):
                sl = tuple(ev.sec[secof[l]] if l in extc else slice(None) for l in labs)
                return ev.T[name][sl]
            sect = lambda labs: tuple(secof[l] if l in extc else '*' for l in labs)
            # components through internal labels
            par = list(range(len(fl)))

            def g(i):
                while par[i] != i:
                    i = par[i]
                return i
            for i, j in itertools.combinations(range(len(fl)), 2):
                if (set(fl[i][1]) & set(fl[j][1])) - extc:
                    par[g(j)] = g(i)
            comps = defaultdict(list)
            for i in range(len(fl)):
                comps[g(i)].append(fl[i])
            pieces = []                                          # (labels, array, key)
            for comp in comps.values():
                labs = sorted(set(l for _, ls in comp for l in ls) & extc, key=order.get)
                nint = len(set(l for _, ls in comp for l in ls) - extc)
                if len(labs) <= cap and (nint >= self.min_internal or len(comp) == 1):
                    ck = ('C', tuple(comp), tuple(labs), sect(labs) + sect([l for _, ls in comp for l in ls]))
                    if ck not in cache:
                        # Conservatively count output tensors even when the contraction returns a view.
                        reserve(self.L**len(labs))
                        cache[ck] = self._contract(comp, labs, arr)
                    pieces.append(cache[ck])
                else:
                    pieces += [(ls, arr(nm, ls), (('F', nm) + ls,)) for nm, ls in comp]
            for l in outv:                                       # output classes carried by nothing: broadcast
                if l not in inv and not any(l in p[0] for p in pieces):
                    reserve(self.L)
                    pieces.append(((l,), numpy.ones(self.L), (('1', l),)))
            pieces = self._merge(pieces, set(inv) | set(outv), cap, order, cache, sect, self.absorb, self.link,
                                 reserve=reserve)
            pieces.sort(key=lambda p: (-len(p[0]), p[2]))
            if pieces:
                des, others = pieces[0], pieces[1:]
                key = (inv, outv, tuple((p[0], p[2]) for p in others), des[0])
                if key not in groups:
                    groups[key] = [[(coef, des[1])], [p[1] for p in others], [p[0] for p in others], des[0]]
                else:
                    groups[key][0].append((coef, des[1]))
            else:
                key = (inv, outv, (), None)
                if key not in groups:
                    groups[key] = [coef, [], [], None]
                else:
                    groups[key][0] += coef
        self.groups = []
        for (inv, outv, _, dlabs), (dlist, oarr, olabs, _) in groups.items():
            if dlabs is None:
                dsum, scal = None, dlist
            elif len(dlist) == 1:                  # single term: keep the (possibly shared or view) piece as is
                scal, dsum = dlist[0]
            else:
                reserve(2*dlist[0][1].size)
                c, a = dlist[0]
                dsum, scal = c*a, 1.0
                for c, a in dlist[1:]:
                    dsum += c*a
            ops, labs = ([dsum] if dlabs is not None else []) + oarr, ([dlabs] if dlabs is not None else []) + olabs
            letters = {}
            let = lambda l: letters.setdefault(l, LETTERS[len(letters)])
            ucls = list(dict.fromkeys(outv))
            subs = [''.join(let(l) for l in ls) for ls in labs]
            expr = ','.join(subs + [''.join(let(l) for l in inv) + 'Z']) + '->' + ''.join(let(l) for l in ucls) + 'Z'
            self.groups.append((expr, ops, scal, [[k for k, l in enumerate(outv) if l == u] for u in ucls], {}))
        self.nterms = sum(1 for _ in terms)

    @staticmethod
    def _contract(comp, labs, arr):
        letters = {}
        let = lambda l: letters.setdefault(l, LETTERS[len(letters)])
        subs = [''.join(let(l) for l in ls) for _, ls in comp]
        out = ''.join(let(l) for l in labs)
        val = contract(','.join(subs) + '->' + out, *[arr(nm, ls) for nm, ls in comp], optimize='greedy') \
            if comp else numpy.ones(())
        return (tuple(labs), numpy.asarray(val), tuple(sorted(('C', nm) + ls for nm, ls in comp)))

    @staticmethod
    def _merge(pieces, ext, cap, order, cache, sect, absorb=True, link=True, reserve=None):
        """absorb pieces covered by another; then merge pairs while the free labels stay <= cap."""
        def free(labs, others):
            keep = set(ext)
            for p in others:
                keep |= set(p[0])
            return [l for l in labs if l in keep]

        def combine(a, b, rest):
            labs = list(dict.fromkeys(a[0] + b[0]))
            out = free(labs, rest)
            ck = ('M', a[0], a[2], b[0], b[2], tuple(out), sect(labs))
            if ck in cache:
                return cache[ck]
            if reserve is not None:
                sizes = dict(zip(a[0], a[1].shape))
                sizes.update(zip(b[0], b[1].shape))
                reserve(numpy.prod([sizes[l] for l in out], dtype=numpy.int64))
            letters = {}
            let = lambda l: letters.setdefault(l, LETTERS[len(letters)])
            val = contract(''.join(let(l) for l in a[0]) + ',' + ''.join(let(l) for l in b[0]) + '->'
                           + ''.join(let(l) for l in out), a[1], b[1])
            cache[ck] = (tuple(out), val, tuple(sorted(a[2] + b[2])))
            return cache[ck]
        changed = True
        while changed and len(pieces) > 1:
            changed = False
            best = None
            for i, j in itertools.permutations(range(len(pieces)), 2):
                a, b = pieces[i], pieces[j]
                rest = [p for k, p in enumerate(pieces) if k not in (i, j)]
                nfree = len(free(list(dict.fromkeys(a[0] + b[0])), rest))
                covered = set(b[0]) <= set(a[0])
                linked = bool((set(a[0]) & set(b[0])) - set(ext))   # contraction over a summed index
                if not ((covered and absorb) or (linked and link)):  # no pure outer products: they only add storage
                    continue
                covered = covered and absorb
                if nfree <= cap and (covered or best is None or nfree < best[0]):
                    cand = (0 if covered else nfree, i, j)
                    if best is None or cand < best:
                        best = cand
            if best is not None:
                _, i, j = best
                rest = [p for k, p in enumerate(pieces) if k not in (i, j)]
                pieces = rest + [combine(pieces[i], pieces[j], rest)]
                changed = True
        return pieces

    def __call__(self, xin, out):
        """out (L,)*nout + (k,) += sum of groups applied to xin (L,)*nin + (k,)."""
        return self._apply_groups(self.groups, xin, out)

    def _apply_groups(self, groups, xin, out):
        L, k = self.L, xin.shape[-1]
        for expr, ops, scal, slots, cache in groups:
            fn = cache.get(k)
            if fn is None:
                fn = cache[k] = contract_expression(expr, *[o.shape for o in ops], xin.shape, optimize='greedy')
            R = fn(*ops, xin)
            if scal != 1.0:
                R = scal*R
            st = out.strides
            view = numpy.lib.stride_tricks.as_strided(
                out, shape=(L,)*len(slots) + (k,), strides=tuple(sum(st[s] for s in sl) for sl in slots) + (st[-1],))
            view += R
        return out
