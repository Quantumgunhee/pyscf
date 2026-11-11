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

    def unpack(self, vec):
        '''Spin blocks, including all permutations of the canonical blocks'''
        blocks = {}
        perms = [list(itertools.permutations(range(n))) for s, n in self.groups]
        starts = numpy.cumsum([0] + [n for s, n in self.groups])
        for labels, axes, p0, size in self.blocks:
            val = vec[p0:p0+size]
            for perm in itertools.product(*perms):
                order = []
                sign = 1
                for g0, p in zip(starts, perm):
                    order.extend(g0 + k for k in p)
                    sign *= _perm_sign(p)
                new_labels = tuple(labels[k] for k in order)
                new_axes = tuple(axes[k] for k in order)
                if new_labels not in blocks:
                    blocks[new_labels] = numpy.zeros(self.block_shape(new_labels),
                                                     dtype=numpy.complex128)
                blocks[new_labels][new_axes] = sign * val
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

def _compile(subscripts, shapes, path, constant):
    '''Turn an einsum_path into a list of matrix products.

    Every index is either summed (in two operands) or free (in the output).
    Each step records the operands it pops, the transpositions and the matrix
    shapes, so that the evaluation does no index bookkeeping.
    '''
    inputs, output = subscripts.split('->')
    inputs = inputs.split(',')
    dims = {}
    for idx, shape in zip(inputs, shapes):
        dims.update(zip(idx, shape))
    constant = list(constant)
    steps = []
    for pair in path[1:]:
        pair = sorted(pair, reverse=True)
        idx_a, idx_b = [inputs.pop(p) for p in pair]
        const = all([constant.pop(p) for p in pair])
        rest = ''.join(inputs) + output
        summed = [c for c in idx_a if c in idx_b]
        free_a = [c for c in idx_a if c not in summed]
        free_b = [c for c in idx_b if c not in summed]
        m = int(numpy.prod([dims[c] for c in free_a]))
        k = int(numpy.prod([dims[c] for c in summed]))
        n = int(numpy.prod([dims[c] for c in free_b]))
        steps.append((tuple(pair), const,
                      [idx_a.index(c) for c in free_a + summed],
                      [idx_b.index(c) for c in summed + free_b],
                      (m, k, n), [dims[c] for c in free_a + free_b]))
        out = ''.join(free_a + free_b)
        assert set(out) <= set(rest)
        inputs.append(out)
        constant.append(const)
    final = [inputs[0].index(c) for c in output]
    return steps, final

def _execute(program, operands, cache):
    '''Evaluate a compiled contraction.  Constant steps are taken from cache.'''
    steps, final = program
    operands = list(operands)
    for istep, (pair, const, ta, tb, (m, k, n), shape) in enumerate(steps):
        a, b = [operands.pop(p) for p in pair]
        if const and istep in cache:
            operands.append(cache[istep])
            continue
        at = numpy.asarray(a.transpose(ta).reshape(m, k), order='C')
        bt = numpy.asarray(b.transpose(tb).reshape(k, n), order='C')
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
    return operands[0].transpose(final)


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

    def evaluate(self, table, amps):
        '''Blocks of the residual or sigma vector for the amplitudes amps'''
        out_idx = terms.OUTPUT[table]
        groups = {}
        for it, (coef, perms, tensors) in enumerate(getattr(terms, table)):
            if any(n not in amps for n, i in tensors if n.startswith('r')):
                continue
            tensors = self._expand(tensors)
            for assign in self._plan(table, it, tensors, amps):
                subs = []
                ops = []
                constant = []
                for name, idx in tensors:
                    lab = tuple(assign[c] for c in idx)
                    subs.append(idx)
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
                                                 path, constant)
                val = _execute(self._paths[pkey], ops, self._cache.setdefault(pkey, {}))
                blocks = groups.setdefault(perms, {})
                olab = tuple(assign[c] for c in out_idx)
                if olab not in blocks:
                    blocks[olab] = numpy.zeros(val.shape, dtype=numpy.complex128)
                axpy_strided(blocks[olab], val, coef)

        out = {}
        for perms, blocks in groups.items():
            # P(x,y)P(z,w)... = sum of signed axis permutations
            axes_list = [(1, list(range(len(out_idx))))]
            for p in perms:
                i, j = out_idx.index(p[0]), out_idx.index(p[1])
                swapped = []
                for sign, axes in axes_list:
                    axes = list(axes)
                    axes[i], axes[j] = axes[j], axes[i]
                    swapped.append((-sign, axes))
                axes_list += swapped
            for olab, val in blocks.items():
                for sign, axes in axes_list:
                    lab = tuple(olab[k] for k in axes)
                    src = val.transpose(axes)
                    if lab not in out:
                        out[lab] = numpy.zeros(src.shape, dtype=numpy.complex128)
                    axpy_strided(out[lab], src, sign)
        return out
