#!/usr/bin/env python
# Copyright 2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Gunhee Park <gppark@caltech.edu>
#

'''
Spin-block tensors of Lindblad coupled-cluster theory

When the Lindbladian conserves N_up and N_down, every normal mode carries a
spin and the amplitudes and response vectors only have components in one
charge sector (Q_up = Q_down = 0 for T, Q_sigma = 1, Q_sigma' = 0 for the
response to a spin-sigma source).  Tensors are kept as dictionaries of spin
blocks, and amplitude vectors only store the canonical components of the
allowed blocks: within an antisymmetric index group, the spins are sorted
(up before down) and the indices of equal spin are strictly decreasing.
Without spin conservation, all indices carry the same label and the blocks
reduce to the full spin-orbital tensors.

The tensor terms of :mod:`pyscf.lindblad.terms` are evaluated block by
block.  Blocks of the integrals and amplitudes that vanish identically are
skipped, and the contraction path of every block term is optimized once.
'''

import ctypes
import itertools
import math
import numpy
from pyscf import lib
from pyscf.lindblad import terms

liblindblad = lib.load_library('liblindblad')

OCC = 'ijklmno'
VIR = 'abcdefgh'
TUCKER = 'WXYZ'


def space_of(letter):
    if letter in OCC:
        return 'o'
    if letter in VIR:
        return 'v'
    return 't'


class SpinPartition:
    '''Spin labels of the occupied (o), virtual (v) and Tucker (t) indices.

    parts[space][label] is the array of indices of that space with that label.
    '''
    def __init__(self, labels):
        self.parts = {}
        for space, lab in labels.items():
            lab = numpy.asarray(lab, dtype=int)
            self.parts[space] = {int(l): numpy.where(lab == l)[0]
                                 for l in numpy.unique(lab)}
        self.labels = sorted(set(l for p in self.parts.values() for l in p))

    def dim(self, space, label):
        return self.parts[space].get(label, ()).__len__()

    def index(self, space, label):
        return self.parts[space][label]


def _perm_sign(perm):
    sign = 1
    for i in range(len(perm)):
        for j in range(i+1, len(perm)):
            if perm[i] > perm[j]:
                sign = -sign
    return sign


class Layout:
    '''Packed storage of an antisymmetric tensor in a charge sector.

    Args:
        partition : :class:`SpinPartition`
        groups : list of (space, count)
            Antisymmetric index groups in the axis order of the tensor, e.g.
            [('v',2), ('o',1)] for r2(a,b,i).
        charge : dict
            charge[label] = (number of virtual) - (number of occupied)
            indices with that label.
    '''
    def __init__(self, partition, groups, charge):
        self.partition = partition
        self.groups = groups
        self.spaces = ''.join(s * n for s, n in groups)
        labels = partition.labels
        group_patterns = [list(itertools.combinations_with_replacement(labels, n))
                          for s, n in groups]
        self.blocks = []
        offset = 0
        for pattern in itertools.product(*group_patterns):
            if not self._allowed(pattern, charge):
                continue
            idx = []
            for (space, n), gpat in zip(groups, pattern):
                idx.append(self._group_indices(space, gpat))
            # combine the groups
            mesh = numpy.meshgrid(*[numpy.arange(len(g[0])) for g in idx], indexing='ij')
            axes = []
            for g, m in zip(idx, mesh):
                axes.extend(a[m.ravel()] for a in g)
            size = axes[0].size if axes else 1
            if size == 0:
                continue
            labels_flat = sum((tuple(g) for g in pattern), ())
            self.blocks.append((labels_flat, tuple(axes), offset, size))
            offset += size
        self.size = offset

    def _allowed(self, pattern, charge):
        count = {}
        for (space, n), gpat in zip(self.groups, pattern):
            for l in gpat:
                count[l] = count.get(l, 0) + (1 if space == 'v' else -1)
        return all(count.get(l, 0) == charge.get(l, 0) for l in self.partition.labels)

    def _group_indices(self, space, gpat):
        '''Canonical (strictly decreasing within one spin) local indices'''
        per_label = []
        for l in sorted(set(gpat)):
            m = gpat.count(l)
            dim = self.partition.dim(space, l)
            comb = numpy.array(list(itertools.combinations(range(dim), m)),
                               dtype=int).reshape(-1, m)[:,::-1]
            per_label.append(comb)
        if any(c.shape[0] == 0 for c in per_label):
            return [numpy.zeros(0, dtype=int)] * len(gpat)
        mesh = numpy.meshgrid(*[numpy.arange(c.shape[0]) for c in per_label], indexing='ij')
        cols = []
        for c, m in zip(per_label, mesh):
            cols.extend(c[m.ravel(),k] for k in range(c.shape[1]))
        return cols

    def block_shape(self, labels):
        return tuple(self.partition.dim(s, l) for s, l in zip(self.spaces, labels))

    def pack(self, blocks):
        vec = numpy.zeros(self.size, dtype=numpy.complex128)
        for labels, axes, p0, size in self.blocks:
            blk = blocks.get(labels)
            if blk is not None:
                vec[p0:p0+size] = blk[axes]
        return vec

    def _scatter_plan(self):
        '''(target labels, flat indices, sign, p0, size) for every canonical
        block and every permutation within the antisymmetric groups'''
        if getattr(self, '_scatter', None) is not None:
            return self._scatter
        plan = []
        perms = [list(itertools.permutations(range(n))) for s, n in self.groups]
        starts = numpy.cumsum([0] + [n for s, n in self.groups])
        for labels, axes, p0, size in self.blocks:
            for perm in itertools.product(*perms):
                order = []
                sign = 1
                for g0, p in zip(starts, perm):
                    order.extend(g0 + k for k in p)
                    sign *= _perm_sign(p)
                new_labels = tuple(labels[k] for k in order)
                flat = numpy.ravel_multi_index(tuple(axes[k] for k in order),
                                               self.block_shape(new_labels))
                plan.append((new_labels, flat, sign, p0, size))
        self._scatter = plan
        return plan

    def unpack(self, vec):
        '''Spin blocks, including all permutations of the canonical blocks'''
        blocks = {}
        for labels, flat, sign, p0, size in self._scatter_plan():
            if labels not in blocks:
                blocks[labels] = numpy.zeros(self.block_shape(labels),
                                             dtype=numpy.complex128)
            val = vec[p0:p0+size]
            blocks[labels].ravel()[flat] = val if sign == 1 else -val
        return blocks

    def global_indices(self, labels, axes):
        return tuple(self.partition.index(s, l)[a]
                     for s, l, a in zip(self.spaces, labels, axes))

    def pack_dense(self, dense):
        '''Canonical components of a dense tensor (axis order of the layout)'''
        vec = numpy.zeros(self.size, dtype=numpy.complex128)
        for labels, axes, p0, size in self.blocks:
            vec[p0:p0+size] = dense[self.global_indices(labels, axes)]
        return vec

    def unpack_dense(self, vec, shape):
        dense = numpy.zeros(shape, dtype=numpy.complex128)
        for labels, blk in self.unpack(vec).items():
            idx = [self.partition.index(s, l) for s, l in zip(self.spaces, labels)]
            dense[numpy.ix_(*idx)] = blk
        return dense

    def diag(self, e_occ, e_vir):
        '''sum of e_vir - sum of e_occ for every component'''
        d = numpy.zeros(self.size, dtype=numpy.complex128)
        for labels, axes, p0, size in self.blocks:
            gidx = self.global_indices(labels, axes)
            for s, g in zip(self.spaces, gidx):
                d[p0:p0+size] += e_vir[g] if s == 'v' else -e_occ[g]
        return d


def axpy_strided(acc, src, alpha=1):
    '''acc += alpha * src for a C-contiguous acc and any strided view src'''
    assert acc.flags.c_contiguous and acc.shape == src.shape
    if src.ndim < 2 or src.size < 65536:
        acc += alpha * src
        return acc
    src = numpy.asarray(src, dtype=numpy.complex128)
    shape = list(src.shape[:2]) + [1] * (6 - src.ndim) + list(src.shape[2:])
    strides = ([x // 16 for x in src.strides[:2]] + [0] * (6 - src.ndim)
               + [x // 16 for x in src.strides[2:]])
    liblindblad.LBLDaxpy_strided6(
        acc.ctypes.data_as(ctypes.c_void_p), src.ctypes.data_as(ctypes.c_void_p),
        (ctypes.c_int*6)(*shape), (ctypes.c_long*6)(*strides),
        ctypes.c_double(numpy.real(alpha)), ctypes.c_double(numpy.imag(alpha)))
    return acc

_CLASS_LETTERS = {'v': VIR, 'o': OCC, 't': TUCKER}
_CLASS_RANK = {'v': 0, 'o': 1, 't': 2}

def _canonical(expr):
    '''Rename the index letters of an expression string by first appearance
    within each index class.  Returns the canonical string and the map
    actual letter -> canonical letter.'''
    mapping = {}
    count = {'v': 0, 'o': 0, 't': 0}
    out = []
    for c in expr:
        if c in OCC or c in VIR or c in TUCKER:
            if c not in mapping:
                cls = space_of(c)
                mapping[c] = _CLASS_LETTERS[cls][count[cls]]
                count[cls] += 1
            out.append(mapping[c])
        else:
            out.append(c)
    return ''.join(out), mapping

def _canonical_order(letters, mapping):
    return sorted(letters, key=lambda c: (_CLASS_RANK[space_of(c)], mapping[c]))

_LEAF_CODES = {'f': '0', 'g': '1', 'core': '2', 'x': '3', 'y': '4', 't2': '5',
               'r1': '6', 'r2': '7', 'r3': '8'}

def _compile(subscripts, shapes, path, constant, leaves):
    '''Turn an einsum_path into a list of matrix products.

    Every index is either summed (in two operands) or free (in the output).
    Each step records the operands it pops, the transpositions and the matrix
    shapes, so that the evaluation does no index bookkeeping.

    leaves[k] = (name, labels) of operand k.  When the last product contracts
    a variable intermediate with a constant tensor C (a Tucker factor, or an
    intermediate of t2 and the integrals) over a small index, the product is
    deferred.  C is identified by a canonical signature of its expression,
    so that the variable parts of all terms that share C are summed before
    one product (see :meth:`Engine.evaluate`).
    '''
    inputs, output = subscripts.split('->')
    inputs = inputs.split(',')
    dims = {}
    for idx, shape in zip(inputs, shapes):
        dims.update(zip(idx, shape))
    constant = list(constant)
    exprs = ['#%s%s[%s]' % (_LEAF_CODES[name], ''.join(map(str, lab)), idx)
             for (name, lab), idx in zip(leaves, inputs)]
    steps = []
    deferred = None
    pairs = [sorted(pair, reverse=True) for pair in path[1:]]
    for istep, pair in enumerate(pairs):
        idx_a, idx_b = [inputs.pop(p) for p in pair]
        expr_ab = [exprs.pop(p) for p in pair]
        flags = [constant.pop(p) for p in pair]
        const = all(flags)
        rest = ''.join(inputs) + output
        summed = [c for c in idx_a if c in idx_b]
        free_a = [c for c in idx_a if c not in summed]
        free_b = [c for c in idx_b if c not in summed]
        k = int(numpy.prod([dims[c] for c in summed]))
        if istep == len(pairs) - 1 and flags[0] != flags[1] and k <= 64:
            kc = 0 if flags[0] else 1
            idx_c = (idx_a, idx_b)[kc]
            idx_i = (idx_a, idx_b)[1-kc]
            sig, mapping = _canonical(expr_ab[kc] + '>' + idx_c)
            c_sum = _canonical_order(summed, mapping)
            c_free = _canonical_order([c for c in idx_c if c not in summed], mapping)
            key = (sig, ''.join(mapping[c] for c in c_sum))
            deferred = (kc, key, c_free, c_sum, idx_c, idx_i)
            break
        m = int(numpy.prod([dims[c] for c in free_a]))
        n = int(numpy.prod([dims[c] for c in free_b]))
        steps.append((tuple(pair), const,
                      _matrix_view(idx_a, free_a, summed),
                      _matrix_view(idx_b, summed, free_b),
                      (m, k, n), [dims[c] for c in free_a + free_b]))
        out = ''.join(free_a + free_b)
        assert set(out) <= set(rest)
        inputs.append(out)
        exprs.append('(%s*%s>%s)' % (expr_ab[0], expr_ab[1], out))
        constant.append(const)
    if deferred is None:
        return steps, [inputs[0].index(c) for c in output], None
    return steps, pairs[-1], deferred

def _matrix_view(idx, rows, cols):
    '''How a C-contiguous operand with indices idx becomes the matrix
    [rows, cols]: a reshape if idx = rows + cols, a transposed (F-contiguous)
    reshape if idx = cols + rows, otherwise a copy.  Returns (kind, axes).'''
    order = list(rows) + list(cols)
    axes = [idx.index(c) for c in order]
    if list(idx) == order:
        return ('view', axes)
    if list(idx) == list(cols) + list(rows):
        return ('transpose', axes)
    return ('copy', axes)

def _as_matrix(x, how, rows, cols):
    kind, axes = how
    if kind == 'view' and x.flags.c_contiguous:
        return x.reshape(rows, cols)
    if kind == 'transpose' and x.flags.c_contiguous:
        return x.reshape(cols, rows).T
    return numpy.asarray(x.transpose(axes).reshape(rows, cols), order='C')

def _execute(program, operands, cache):
    '''Evaluate a compiled contraction.  Constant steps are taken from cache.

    Returns the result, or for a deferred product the pair of its operands.
    '''
    steps, final, deferred = program
    operands = list(operands)
    for istep, (pair, const, ta, tb, (m, k, n), shape) in enumerate(steps):
        a, b = [operands.pop(p) for p in pair]
        if const and istep in cache:
            operands.append(cache[istep])
            continue
        at = _as_matrix(a, ta, m, k)
        bt = _as_matrix(b, tb, k, n)
        if m*n*k == 0:
            c = numpy.zeros((m, n), dtype=numpy.complex128)
        elif min(m, n, k) < 4 or m*n*k < 32768:
            c = at.dot(bt)
        else:
            c = lib.dot(at, bt)
        c = c.reshape(shape)
        if const:
            cache[istep] = c
        operands.append(c)
    if deferred is None:
        return operands[0].transpose(final)
    return [operands.pop(p) for p in final]


def _signed_permutations(out_idx, perms):
    '''P(x,y)P(z,w)... as a list of (sign, axis permutation).  perms='A' is
    the full antisymmetrizer over the virtual and the occupied indices.'''
    if perms == 'A':
        vir = [k for k, c in enumerate(out_idx) if c in VIR]
        occ = [k for k, c in enumerate(out_idx) if c in OCC]
        out = []
        for pv in itertools.permutations(vir):
            for po in itertools.permutations(occ):
                axes = list(range(len(out_idx)))
                for src, dst in zip(vir, pv):
                    axes[src] = dst
                for src, dst in zip(occ, po):
                    axes[src] = dst
                out.append((_perm_sign(axes), axes))
        return out
    axes_list = [(1, list(range(len(out_idx))))]
    for p in perms:
        i, j = out_idx.index(p[0]), out_idx.index(p[1])
        swapped = []
        for sign, axes in axes_list:
            axes = list(axes)
            axes[i], axes[j] = axes[j], axes[i]
            swapped.append((-sign, axes))
        axes_list += swapped
    return axes_list

def _antisymmetrizer_order(out_idx):
    nv = sum(c in VIR for c in out_idx)
    no = sum(c in OCC for c in out_idx)
    return math.factorial(nv) * math.factorial(no)


class Engine:
    '''Evaluates the tensor terms of :mod:`terms` in spin blocks.

    Args:
        partition : :class:`SpinPartition`
        fock : (nmo,nmo) ndarray
        nocc : int

    Kwargs:
        tucker : (core, x, y)
            Tucker form <pq||rs> = core[T,U,V,W] x[p,T] x[q,U] y[r,V] y[s,W].
        eri : (nmo,nmo,nmo,nmo) ndarray
            Dense integrals, used instead of the Tucker form when given.
        t2 : dict
            Spin blocks of t2(a,b,i,j).
    '''
    def __init__(self, partition, fock, nocc, tucker=None, eri=None, t2=None):
        self.partition = partition
        self.fock = fock
        self.nocc = nocc
        self.tucker = tucker
        self.eri = eri
        self.t2 = t2
        self._const = {}
        self._plans = {}
        self._paths = {}
        self._cache = {}
        self._gathers = {}

    def _global(self, space, label):
        idx = self.partition.index(space, label)
        return idx if space != 'v' else idx + self.nocc

    def const_block(self, name, letters, labels):
        '''Block of a constant tensor, None if it vanishes identically'''
        key = (name, ''.join(space_of(c) for c in letters), labels)
        if key in self._const:
            return self._const[key]
        spaces = key[1]
        if name == 'f':
            blk = self.fock[numpy.ix_(*[self._global(s, l) for s, l in zip(spaces, labels)])]
        elif name == 'g':
            blk = self.eri[numpy.ix_(*[self._global(s, l) for s, l in zip(spaces, labels)])]
        elif name == 'core':
            blk = self.tucker[0][numpy.ix_(*[self.partition.index('t', l) for l in labels])]
        elif name in ('x', 'y'):
            fac = self.tucker[1] if name == 'x' else self.tucker[2]
            blk = fac[numpy.ix_(self._global(spaces[0], labels[0]),
                                self.partition.index('t', labels[1]))]
        elif name == 't2':
            blk = self.t2.get(labels)
        if blk is not None and (blk.size == 0 or not blk.any()):
            blk = None
        self._const[key] = blk
        return blk

    def _gather_plan(self, table, perms, olab, shape, layout):
        '''Flat indices into one block of P(x,y)...[val] for every canonical
        component of the layout it contributes to'''
        key = (table, perms, olab, shape, id(layout))
        if key in self._gathers:
            return self._gathers[key]
        out_idx = terms.OUTPUT[table]
        plan = []
        for labels, axes_idx, p0, size in layout.blocks:
            for sign, axes in _signed_permutations(out_idx, perms):
                # (val.transpose(axes))[idx] = val[src], src[axes[k]] = idx[k]
                if any(olab[axes[k]] != labels[k] for k in range(len(axes))):
                    continue
                src = [None] * len(axes)
                for k, ax in enumerate(axes):
                    src[ax] = axes_idx[k]
                flat = numpy.ravel_multi_index(src, shape)
                plan.append((p0, p0+size, sign, flat))
        self._gathers[key] = plan
        return plan

    def _expand(self, tensors):
        '''Replace g by its Tucker factors'''
        out = []
        for name, idx in tensors:
            if name == 'g' and self.eri is None:
                out.append(('core', TUCKER))
                for c, big, fac in zip(idx, TUCKER, 'xxyy'):
                    out.append((fac, c + big))
            else:
                out.append((name, idx))
        return out

    def _plan(self, table, it, tensors, amps):
        '''Spin assignments of the letters with nonvanishing blocks'''
        key = (table, it, tuple((n, frozenset(amps[n])) for n, i in tensors if n in amps))
        if key in self._plans:
            return self._plans[key]
        letters = []
        for name, idx in tensors:
            for c in idx:
                if c not in letters:
                    letters.append(c)
        labels = self.partition.labels
        plans = []
        def search(k, assign):
            # prune with every tensor whose letters are all assigned
            for name, idx in tensors:
                if all(c in assign for c in idx) and any(c == letters[k-1] for c in idx):
                    lab = tuple(assign[c] for c in idx)
                    if name in amps:
                        if lab not in amps[name]:
                            return
                    elif self.const_block(name, idx, lab) is None:
                        return
            if k == len(letters):
                plans.append(dict(assign))
                return
            c = letters[k]
            for l in labels:
                if self.partition.dim(space_of(c), l) == 0:
                    continue
                assign[c] = l
                search(k+1, assign)
                del assign[c]
        search(0, {})
        self._plans[key] = plans
        return plans

    def evaluate(self, table, amps, layout=None):
        '''Residual or sigma vector for the amplitudes amps.

        The residual and sigma vectors are projections on antisymmetric
        configurations, so the antisymmetrizers P(x,y)... of the terms can be
        replaced by the full antisymmetrizer A with the weight |P|/|A|.  All
        terms then go to one set of blocks, each term in the axis order that
        lets terms sharing a constant tensor be summed before their last
        product, and A is applied once.

        Returns the spin blocks, or with a :class:`Layout` the packed
        canonical components, gathered without forming antisymmetrized blocks.
        '''
        out_idx = terms.OUTPUT[table]
        norm = 1. / _antisymmetrizer_order(out_idx)
        blocks = {}
        buckets = {}
        def add(lab, val, weight):
            if lab not in blocks:
                blocks[lab] = numpy.zeros(val.shape, dtype=numpy.complex128)
            axpy_strided(blocks[lab], val, weight)

        for it, (coef, perms, tensors) in enumerate(getattr(terms, table)):
            if any(n not in amps for n, i in tensors if n.startswith('r')):
                continue
            weight = coef * 2**len(perms) * norm
            tensors = self._expand(tensors)
            for assign in self._plan(table, it, tensors, amps):
                subs = []
                ops = []
                constant = []
                leaves = []
                for name, idx in tensors:
                    lab = tuple(assign[c] for c in idx)
                    subs.append(idx)
                    leaves.append((name, lab))
                    if name in amps:
                        ops.append(amps[name][lab])
                        constant.append(False)
                    else:
                        ops.append(self.const_block(name, idx, lab))
                        constant.append(True)
                pkey = (table, it, tuple(sorted(assign.items())))
                if pkey not in self._paths:
                    subscripts = ','.join(subs) + '->' + out_idx
                    if len(ops) == 1:
                        path = ['einsum_path']
                    else:
                        path = numpy.einsum_path(subscripts, *ops, optimize='optimal')[0]
                    self._paths[pkey] = _compile(subscripts, [o.shape for o in ops],
                                                 path, constant, leaves)
                program = self._paths[pkey]
                val = _execute(program, ops, self._cache.setdefault(pkey, {}))
                if program[2] is None:
                    add(tuple(assign[c] for c in out_idx), val, weight)
                    continue

                # deferred product: inner[free, X] C[X, c_free]
                kc, ckey, c_free, c_sum, idx_c, idx_i = program[2]
                cmat, inner = val[kc], val[1-kc]
                i_free = sorted((c for c in idx_i if c not in c_sum),
                                key=lambda c: (_CLASS_RANK[space_of(c)], assign[c],
                                               out_idx.index(c)))
                std = ([c for c in c_free if c in VIR] + [c for c in i_free if c in VIR] +
                       [c for c in c_free if c in OCC] + [c for c in i_free if c in OCC])
                sign = _perm_sign([out_idx.index(c) for c in std])
                bkey = (ckey, tuple(assign[c] for c in std),
                        tuple(space_of(c) for c in i_free))
                inner = inner.transpose([idx_i.index(c) for c in i_free + c_sum])
                if bkey not in buckets:
                    cmat = cmat.transpose([idx_c.index(c) for c in c_sum + c_free])
                    nvc = sum(c in VIR for c in c_free)
                    nvi = sum(c in VIR for c in i_free)
                    buckets[bkey] = [numpy.zeros(inner.shape, dtype=numpy.complex128),
                                     cmat, len(c_sum), nvc, nvi]
                axpy_strided(buckets[bkey][0], inner, weight * sign)

        for (ckey, lab, ispaces), (inner, cmat, nsum, nvc, nvi) in buckets.items():
            nfree = inner.ndim - nsum
            xdim = int(numpy.prod(inner.shape[nfree:]))
            res = lib.dot(numpy.asarray(inner.reshape(-1, xdim), order='C'),
                          numpy.asarray(cmat.reshape(xdim, -1), order='C'))
            res = res.reshape(inner.shape[:nfree] + cmat.shape[nsum:])
            # res axes: inner vir, inner occ, C vir, C occ -> C vir, inner vir, C occ, inner occ
            ni = nfree
            nc = cmat.ndim - nsum
            order = (list(range(ni, ni+nvc)) + list(range(nvi)) +
                     list(range(ni+nvc, ni+nc)) + list(range(nvi, ni)))
            add(lab, res.transpose(order), 1.)

        if layout is not None:
            vec = numpy.zeros(layout.size, dtype=numpy.complex128)
            for olab, val in blocks.items():
                for p0, p1, sign, flat in self._gather_plan(
                        table, 'A', olab, val.shape, layout):
                    vec[p0:p1] += sign * val.ravel()[flat]
            return vec

        out = {}
        for olab, val in blocks.items():
            for sign, axes in _signed_permutations(out_idx, 'A'):
                lab = tuple(olab[k] for k in axes)
                src = val.transpose(axes)
                if lab not in out:
                    out[lab] = numpy.zeros(src.shape, dtype=numpy.complex128)
                axpy_strided(out[lab], src, sign)
        return out
