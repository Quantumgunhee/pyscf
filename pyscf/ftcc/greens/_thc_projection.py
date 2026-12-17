"""Factorized [K,Y] and {X†,[K,Y]} for real spatial THC Hamiltonians."""
from collections import defaultdict
from functools import lru_cache

import numpy as np

from ._wick import CompiledTerms, canonical_terms


def vertices(cc, U, ev):
    """Ordered spin-factor pairs. Each direction supplies one commutator leg."""
    L = len(cc.h)
    for spin in range(2):
        sl = slice(spin*L, (spin+1)*L)
        rotated = U[sl, sl].T @ cc.X
        for p, col in enumerate(rotated.T):
            leg = np.zeros(2*L)
            leg[sl] = col
            ev.T['B%d' % (2*p + spin)] = leg
    for (i, j), weight, _ in cc.pairs:
        if weight:
            yield 'B%d' % i, 'B%d' % j, weight
            yield 'B%d' % j, 'B%d' % i, weight


def _commutator(Y, interaction):
    # Leibniz rule. For an ordered pair (u,v), [K,c_p†] contributes
    # w u_p c_u† c_v† c_v. The annihilator gives the negative adjoint.
    for k, (kind, p) in enumerate(Y):
        if interaction:
            ops = [('c', 's'), ('c', 't'), ('a', 'r')]
            factors = [('u', p), ('u', 's'), ('v', 't'), ('v', 'r')]
        else:
            ops = [('c', 's')]
            factors = [('h', 's', p)]
        if kind == 'a':
            ops = [('a' if f == 'c' else 'c', l) for f, l in reversed(ops)]
        yield list(Y[:k]) + ops + list(Y[k+1:]), factors, 1 if kind == 'c' else -1


@lru_cache(None)
def _templates(Xdag, Y, interaction):
    # Move the odd string Z=[K,Y] left across Xdag. Each elementary
    # anticommutator removes two slots, leaving at most six for Wick.
    jobs = []
    for Z, factors, sign in _commutator(Y, interaction):
        for i, (a, x) in enumerate(Xdag):
            for j, (b, z) in enumerate(Z):
                if a == b:
                    continue
                slots = list(Xdag[:i]) + Z[:j] + Z[j+1:] + list(Xdag[i+1:])
                jobs.append((slots, factors, sign*(-1)**(i+j), [(x, z)]))
    return canonical_terms(jobs, sorted(l for _, l in Xdag + Y))


def moment_terms(Xdag, Y, pairs):
    Xdag, Y = tuple(Xdag), tuple(Y)
    terms = defaultdict(float, _templates(Xdag, Y, False))
    for (factors, eyes), c in _templates(Xdag, Y, True).items():
        for u, v, w in pairs:
            names = {'u': u, 'v': v}
            legs = tuple((names.get(name, name), *idx) for name, *idx in factors)
            terms[legs, eyes] += c*w
    return dict(terms)


def spin_filter(terms, sectors):
    """Reject zero external legs and spin-forbidden cumulants before compilation."""
    for key, c in terms.items():
        factors, _ = key
        spins = sectors.copy()
        for name, *idx in factors:
            if name.startswith('B'):
                spin = 'ud'[int(name[1:]) % 2]
                if spins.setdefault(idx[0], spin) != spin:
                    break
        else:
            if all(name != 'L2' or not all(i in spins for i in idx)
                   or sorted(spins[i] for i in idx[:2]) == sorted(spins[i] for i in idx[2:])
                   for name, *idx in factors):
                yield key, c


class MomentBlock(CompiledTerms):
    """Share contractions of a single spin-factor leg with the input batch.

    The base compiler already caches contractions of legs with the cumulant.
    Here we group the remaining expressions by the first input projection.
    Each projected batch lives only until its consumers have run.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        candidates = defaultdict(list)
        self.direct = []
        for group in self.groups:
            expr, ops, scal, slots, cache = group
            lhs, rhs = expr.split('->')
            subs = lhs.split(',')
            vec = subs.pop()
            for i, label in enumerate(subs):
                if len(label) == 1 and label in vec and expr.count(label) == 2:
                    axis = vec.index(label)
                    rest = subs[:i] + subs[i+1:] + [vec.replace(label, '')]
                    reduced = (','.join(rest) + '->' + rhs, ops[:i] + ops[i+1:], scal, slots, cache)
                    candidates[axis, id(ops[i])].append((ops[i], group, reduced))
                    break
            else:
                self.direct.append(group)
        self.projections = []
        for (axis, _), consumers in candidates.items():
            if len(consumers) == 1:
                self.direct.append(consumers[0][1])
            else:
                self.projections.append((axis, consumers[0][0], [g[2] for g in consumers]))

    def __call__(self, xin, out):
        self._apply_groups(self.direct, xin, out)
        for axis, leg, groups in self.projections:
            projected = np.tensordot(leg, xin, axes=(0, axis))
            self._apply_groups(groups, projected, out)
        return out
