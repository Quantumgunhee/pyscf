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
    """jobs: list of (slots, coef_factors, prefactor). Returns {canonical term: coefficient}."""
    acc = defaultdict(float)
    for slots, coef_factors, pref in jobs:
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
            for x, y in deltas:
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
        self.T = {'n': numpy.asarray(n), 'm': 1.0 - numpy.asarray(n), 'L2': L2, 'h': h, 'V': V}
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
            ck = (key, t, transpose)
            if ck not in self._expr_cache:
                self._expr_cache[ck] = contract_expression(expr, *[o.shape for o in ops], xY.shape, optimize='greedy')
            out += coef*self._expr_cache[ck](*ops, xY)
        return out
