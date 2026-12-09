"""Symbolic generator for the Liouville-space EOM matrix on the FT-CC thermal state (superfermion representation).

Quasiparticles of the Gaussian reference |rho_0>> (occupations n) in the alpha = 1 thermofield (superfermion) form:
    creators   C1_p = c+_p^L + c~+_p,      C2_p = c_p^L + c~_p          (c~ = right multiplication with parity twist)
    annihil.   D1_p = (1-n_p) c_p^L - n_p c~_p,   D2_p = n_p c+_p^L - (1-n_p) c~+_p
with {D1_p, C1_q} = {D2_p, C2_q} = delta_pq (all other anticommutators zero), D|rho_0>> = 0 and <<I| C = 0. Inverting,
    c+^L = (1-n) C1 + D2,   c^L = n C2 + D1,   c~+ = n C1 - D2,   c~ = (1-n) C2 - D1,
and right multiplication X c+_s c_t = -c~_t c~+_s X, X c+_s c+_t c_v c_u = +c~_u c~_v c~+_t c~+_s X, so
    L = K^L - K^R = sum h_st [c+^L_s c^L_t + c~_t c~+_s] + 1/4 sum V_stuv [c+^L_s c+^L_t c^L_v c^L_u - c~_u c~_v c~+_t c~+_s].
Thermal state |rho_CC>> = exp(S)|rho_0>>, S = sum c1[A,I] C1_A C2_I + sum c2[A,B,I,J] C1_A C1_B C2_J C2_I (commuting).
EOM matrix  Mbar[mu, nu] = (0| Dt_mu exp(-S) L exp(S) C_nu |0), with right strings C_nu = C1_y1 or C1_y1 C1_y2 C2_y3 and
dual left strings Dt_mu = D1_x1 or D2_x3 D1_x2 D1_x1; exp(-S) L exp(S) = (L exp(S))_connected (each S contracted to L).
Evaluated by full contraction (D to the left of C, same flavour, value delta), all terms kept (connected and not)."""
import itertools
from collections import defaultdict
from math import factorial
from pyscf.ftcc.greens._wick import perm_parity, _canon


def _expand(ops):
    """ops: list of (physical op name, label); returns list of (sign, factors, qp slots) products."""
    table = {'cdL': [(1, ('m',), ('C', 1)), (1, (), ('D', 2))],       # (1-n) C1 + D2
             'cL': [(1, ('n',), ('C', 2)), (1, (), ('D', 1))],         # n C2 + D1
             'cdT': [(1, ('n',), ('C', 1)), (-1, (), ('D', 2))],       # n C1 - D2
             'cT': [(1, ('m',), ('C', 2)), (-1, (), ('D', 1))]}        # (1-n) C2 - D1
    out = []
    for choice in itertools.product(*[table[name] for name, _ in ops]):
        sign, facs, slots = 1, [], []
        for (sg, fac, (kind, fl)), (name, lab) in zip(choice, ops):
            sign *= sg
            if fac:
                facs.append((fac[0], lab))
            slots.append((kind, fl, lab))
        out.append((sign, facs, slots))
    return out


def liouvillian_terms():
    """L as a list of (prefactor, coefficient factors, qp slots)."""
    terms = []
    for sg, facs, slots in _expand([('cdL', 's'), ('cL', 't')]):
        terms.append((sg, [('h', 's', 't')] + facs, slots))
    for sg, facs, slots in _expand([('cT', 't'), ('cdT', 's')]):
        terms.append((sg, [('h', 's', 't')] + facs, slots))
    for sg, facs, slots in _expand([('cdL', 's'), ('cdL', 't'), ('cL', 'v'), ('cL', 'u')]):
        terms.append((0.25*sg, [('V', 's', 't', 'u', 'v')] + facs, slots))
    for sg, facs, slots in _expand([('cT', 'u'), ('cT', 'v'), ('cdT', 't'), ('cdT', 's')]):
        terms.append((-0.25*sg, [('V', 's', 't', 'u', 'v')] + facs, slots))
    return terms


def _s_copy(kind, k):
    """slots and factor of the k-th copy of S1 (pairs) or S2 (quads)."""
    if kind == 1:
        A, I = f"A{k}", f"I{k}"
        return [('C', 1, A), ('C', 2, I)], ('c1', A, I)
    A, B, I, J = f"A{k}", f"B{k}", f"I{k}", f"J{k}"
    return [('C', 1, A), ('C', 1, B), ('C', 2, J), ('C', 2, I)], ('c2', A, B, I, J)


def _contractions(slots):
    """all full contractions (D at i < C at j, same flavour); yields (sign, pairs)."""
    Ds = [i for i, s in enumerate(slots) if s[0] == 'D']
    Cs = [i for i, s in enumerate(slots) if s[0] == 'C']
    if len(Ds) != len(Cs):
        return

    def rec(k, used, pairs):
        if k == len(Ds):
            yield list(pairs)
            return
        i = Ds[k]
        for j in Cs:
            if j > i and j not in used and slots[j][1] == slots[i][1]:
                yield from rec(k + 1, used | {j}, pairs + [(i, j)])
    for pairs in rec(0, frozenset(), []):
        yield perm_parity([x for p in pairs for x in p]), pairs


def dual_slots(X):
    return [('D', 1, X[0])] if len(X) == 1 else [('D', 2, X[2]), ('D', 1, X[1]), ('D', 1, X[0])]


def right_slots(Y):
    return [('C', 1, Y[0])] if len(Y) == 1 else [('C', 1, Y[0]), ('C', 1, Y[1]), ('C', 2, Y[2])]


def mbar_terms(X, Y):
    """canonical terms of Mbar[X, Y] (external labels X then Y)."""
    external = list(X) + list(Y)
    acc = defaultdict(float)
    left, right = dual_slots(X), right_slots(Y)
    for pref, lfac, lslots in liouvillian_terms():
        nD_L = sum(s[0] == 'D' for s in lslots)
        nC_L = len(lslots) - nD_L
        for k1 in range(nD_L + 1):
            for k2 in range(nD_L + 1 - k1):
                nS = 2*k1 + 4*k2
                if len(left) + nD_L != nC_L + nS + len(right):
                    continue
                copies = [_s_copy(1, k) for k in range(k1)] + [_s_copy(2, k1 + k) for k in range(k2)]
                slots = left + lslots + [s for c in copies for s in c[0]] + right
                L0 = len(left); L1 = L0 + len(lslots)
                spans, pos = [], L1
                for c in copies:
                    spans.append(set(range(pos, pos + len(c[0])))); pos += len(c[0])
                Lset = set(range(L0, L1))
                w = pref/(factorial(k1)*factorial(k2))
                for sign, pairs in _contractions(slots):
                    # every S copy must be connected to L
                    if any(not any(i in Lset and j in sp for i, j in pairs) for sp in spans):
                        continue
                    parent = {}

                    def find(x):
                        parent.setdefault(x, x)
                        while parent[x] != x:
                            parent[x] = parent[parent[x]]; x = parent[x]
                        return x
                    for i, j in pairs:
                        a, b = find(slots[i][2]), find(slots[j][2])
                        if a != b:
                            if b in external and a not in external:
                                a, b = b, a
                            parent[b] = a
                    factors = lfac + [c[1] for c in copies]
                    labels = set([l for f in factors for l in f[1:]] + external)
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
                    facs = [(f[0],) + tuple(rep[l] for l in f[1:]) for f in factors]
                    acc[_canon(facs, eyes, external)] += w*sign
    return {k: v for k, v in acc.items() if abs(v) > 1e-14}
