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

r'''
Canonical normal modes of a quadratic Lindbladian

The 2n x 2n generator h in the superfermion basis (c_p, ct_p^+) is
pseudo-Hermitian, h = X h^+ X with the exchange X = [[0, I], [I, 0]].  Its
eigenvalues come in conjugate pairs (eps, eps*) and both half-plane invariant
subspaces are maximally X-neutral, V_-^+ X V_- = V_+^+ X V_+ = 0.  These
identities make the trace functional <<I| the exact dual of the Gaussian
steady state, so that f_ia and <ij||ab> vanish in the normal-mode basis.

The eigensolver alone does not fix the basis of degenerate eigenspaces and
weakly damped pairs can amplify its backward error.  The modes are therefore

1. made exactly dual within strictly (round-off) degenerate conjugate pairs
   of eigenspaces, with a deterministic projector-pivoted basis,
2. normalized with the largest-magnitude component (lowest index on ties)
   real and positive,
3. projected onto exactly X-neutral subspaces (polar factor of the graph
   chart) when the neutrality defect exceeds round-off,

and accepted only if they pass the occupation-gap, conditioning, residual
and trace-cancellation checks.

Adapted from C3L, c3l/superfermion/normal_modes.py
(github.com/haoen2021/C3Lindblad, MIT License, Copyright (c) 2026 Hao-En Li).
'''

import numpy
import scipy.linalg
from scipy.optimize import linear_sum_assignment

EPS = numpy.finfo(numpy.float64).eps

# Absolute and relative error budgets, C3L TolerancePolicy.first()
ALGEBRA_TOL = (1e-13, 1e-12)
EIGENSOLVER_TOL = (1e-12, 1e-10)
CONDITION_BUDGET_FRACTION = .1


def _threshold(tol, scale):
    return tol[0] + tol[1] * abs(scale)

def exchange(n):
    '''X = [[0, I], [I, 0]] of a block with n physical orbitals'''
    eye = numpy.eye(n)
    zero = numpy.zeros((n, n))
    return numpy.block([[zero, eye], [eye, zero]]).astype(numpy.complex128)

def _strict_degenerate_groups(eigenvalues, indices, threshold):
    '''Eigenvalues indistinguishable at eigensolver round-off'''
    remaining = set(int(i) for i in indices)
    groups = []
    while remaining:
        seed = min(remaining)
        group = {i for i in remaining
                 if abs(eigenvalues[i] - eigenvalues[seed]) <= threshold}
        remaining -= group
        groups.append(tuple(sorted(group)))
    return groups

def _canonical_eigenspace_basis(raw_basis):
    '''Deterministic orthonormal basis of an eigenspace.

    The orthogonal projector depends only on the eigenspace.  Repeatedly
    projecting the canonical coordinate with the largest unexplained norm
    gives a reproducible basis; near ties are resolved by the lowest index.
    '''
    dim, rank = raw_basis.shape
    left, s, _ = scipy.linalg.svd(raw_basis, full_matrices=False, check_finite=False)
    if s[-1] <= 128 * EPS * max(s[0], 1.) * dim:
        raise ValueError('degenerate normal-mode eigenspace is rank deficient')
    orth = left[:,:rank]
    projector = orth.dot(orth.conj().T)
    basis = []
    for _ in range(rank):
        candidates = projector.copy()
        for _ in range(2):  # second pass for loss of orthogonality
            for v in basis:
                candidates -= numpy.outer(v, v.conj().dot(candidates))
        residuals = numpy.linalg.norm(candidates, axis=0)
        maximum = residuals.max()
        if maximum <= 128 * EPS * dim:
            raise ValueError('failed to resolve a canonical degenerate-mode basis')
        tie = 128 * EPS * max(maximum, 1.)
        pivot = int(numpy.flatnonzero(residuals >= maximum - tie)[0])
        basis.append(candidates[:,pivot] / residuals[pivot])
    return numpy.column_stack(basis)

def _adapt_strict_degeneracies(h, e, v):
    '''Make strictly degenerate conjugate pairs of eigenspaces exactly dual.

    For a negative half-plane right basis Vn, pseudo-Hermiticity makes
    X conj(Vn) a left basis of the conjugate positive eigenspace.  The
    positive right block Wp is rotated by inv((X conj(Vn))^T Wp).
    Nondegenerate modes are returned unchanged.
    '''
    e = e.copy()
    v = v.copy()
    n = h.shape[0] // 2
    strict = max(ALGEBRA_TOL[0], 128 * EPS * max(numpy.linalg.norm(h, 2), 1.))
    negative = numpy.flatnonzero(e.imag < 0)
    positive = numpy.flatnonzero(e.imag > 0)
    neg_groups = _strict_degenerate_groups(e, negative, strict)
    pos_groups = _strict_degenerate_groups(e, positive, strict)
    x = exchange(n)
    used = set()
    for ng in neg_groups:
        if len(ng) == 1:
            continue
        value = e[list(ng)].mean()
        matches = [pg for pg in pos_groups
                   if len(pg) == len(ng) and not used.intersection(pg)
                   and abs(e[list(pg)].mean() - value.conj()) <= strict]
        if len(matches) != 1:
            raise ValueError('strictly degenerate normal modes lack a unique '
                             'conjugate eigenspace')
        pg = matches[0]
        used.update(pg)
        vn = _canonical_eigenspace_basis(v[:,list(ng)])
        overlap = x.dot(vn.conj()).T.dot(v[:,list(pg)])
        if numpy.linalg.cond(overlap) * EPS > _threshold(ALGEBRA_TOL, 1):
            raise ValueError('tilde-paired degenerate eigenspaces are ill conditioned')
        vp = scipy.linalg.solve(overlap.T, v[:,list(pg)].T, check_finite=False).T
        v[:,list(ng)] = vn
        v[:,list(pg)] = vp
        e[list(ng)] = value
        e[list(pg)] = value.conj()
    return e, v

def _mode_pivot(vec):
    '''Lowest coordinate tied for the largest magnitude at round-off'''
    mag = abs(vec)
    maximum = mag.max()
    tie = 128 * EPS * max(maximum, 1.) * vec.size
    return int(numpy.flatnonzero(mag >= maximum - tie)[0])

def _normalize_columns(v):
    '''Unit columns with the pivot component real and positive (in place)'''
    for p in range(v.shape[1]):
        norm = numpy.linalg.norm(v[:,p])
        if norm == 0:
            raise ValueError('normal-mode eigensolver returned a zero eigenvector')
        v[:,p] /= norm
        pivot = _mode_pivot(v[:,p])
        v[:,p] *= numpy.exp(-1j * numpy.angle(v[pivot,p]))
        if v[pivot,p].real < 0:
            v[:,p] *= -1

def _neutral_graph(modes, transform, n, limit, name):
    '''Nearest X-neutral subspace: in coordinates where X = diag(I,-I), the
    subspace is the graph [I; R] and neutrality means a unitary R.'''
    coords = transform.conj().T.dot(modes)
    upper, lower = coords[:n], coords[n:]
    chart_cond = numpy.linalg.cond(upper)
    if not numpy.isfinite(chart_cond) or chart_cond * EPS > limit:
        raise ValueError(f'{name} tilde-Lagrangian graph chart is ill conditioned')
    graph = scipy.linalg.solve(upper.T, lower.T, check_finite=False).T
    u, _, vh = scipy.linalg.svd(graph, full_matrices=False, check_finite=False)
    return transform.dot(numpy.vstack((upper, u.dot(vh).dot(upper)))), chart_cond

def _lagrangian_projection(h, e, v):
    '''Restore the exact X-neutrality of both half-plane subspaces'''
    dim = h.shape[0]
    n = dim // 2
    x = exchange(n)
    negative = numpy.flatnonzero(e.imag < 0)
    positive = numpy.flatnonzero(e.imag > 0)
    diag = {'applied': False, 'neutral_defect_before': 0., 'neutral_defect_after': 0.,
            'relative_change': 0., 'chart_condition': 1., 'overlap_condition': 1.}
    if negative.size != n or positive.size != n:
        return v, diag
    stable = v[:,negative]
    unstable = v[:,positive]
    before = max(numpy.linalg.norm(stable.conj().T.dot(x).dot(stable), 2),
                 numpy.linalg.norm(unstable.conj().T.dot(x).dot(unstable), 2))
    diag['neutral_defect_before'] = diag['neutral_defect_after'] = before
    if before <= ALGEBRA_TOL[0]:
        return v, diag

    limit = CONDITION_BUDGET_FRACTION * _threshold(ALGEBRA_TOL, 1)
    eye = numpy.eye(n)
    transform = numpy.block([[eye, eye], [eye, -eye]]) / numpy.sqrt(2.)
    projected_stable, cond1 = _neutral_graph(stable, transform, n, limit, 'stable')

    # Pair every damped mode with its conjugate partner
    cost = abs(e[negative,None].conj() - e[positive][None,:])
    rows, cols = linear_sum_assignment(cost)
    if cost[rows,cols].max() > _threshold(EIGENSOLVER_TOL, max(numpy.linalg.norm(h, 2), 1.)):
        raise ValueError('normal-mode spectrum lacks conjugate tilde partners')
    paired = positive[cols]
    neutral_positive, cond2 = _neutral_graph(v[:,paired], transform, n, limit, 'positive')

    overlap = x.dot(projected_stable.conj()).T.dot(neutral_positive)
    overlap_cond = numpy.linalg.cond(overlap)
    if not numpy.isfinite(overlap_cond) or overlap_cond * EPS > limit:
        raise ValueError('tilde-paired mode overlap is ill conditioned')
    projected_positive = scipy.linalg.solve(overlap.T, neutral_positive.T,
                                            check_finite=False).T

    change = max(numpy.linalg.norm(projected_stable - stable)
                 / max(numpy.linalg.norm(stable), 1.),
                 numpy.linalg.norm(neutral_positive - v[:,paired])
                 / max(numpy.linalg.norm(v[:,paired]), 1.))
    out = v.copy()
    out[:,negative] = projected_stable
    out[:,paired] = projected_positive
    _normalize_columns(out)
    after = max(numpy.linalg.norm(out[:,s].conj().T.dot(x).dot(out[:,s]), 2)
                for s in (negative, paired))
    if after > _threshold(ALGEBRA_TOL, 1):
        raise ValueError('tilde-Lagrangian projection did not restore neutrality')
    diag.update(applied=True, neutral_defect_after=after, relative_change=change,
                chart_condition=max(cond1, cond2), overlap_condition=overlap_cond)
    return out, diag

def normal_modes(h, scalar_eta=None, condition_limit=None):
    '''Canonical eigendecomposition h V = V diag(e) of a mode matrix.

    Args:
        h : (2n,2n) ndarray
            Mode matrix of :func:`hf.mode_matrix` for one spin block.

    Kwargs:
        scalar_eta : complex
            -Tr(E) - i Tr(gamma_loss + gamma_gain) of the block.  When
            given, the trace identity eta + sum(occupied e) = 0 is checked.
        condition_limit : float
            Upper bound of cond(V) * machine epsilon.  The default is the C3L
            budget, 0.1 times the algebraic tolerance.

    Returns:
        e, V, V^{-1} and a dict of diagnostics.
    '''
    dim = h.shape[0]
    if dim % 2:
        raise ValueError('mode matrix must have even dimension')
    n = dim // 2
    e, v = scipy.linalg.eig(h)
    e, v = _adapt_strict_degeneracies(h, e, v)
    _normalize_columns(v)
    v, diag = _lagrangian_projection(h, e, v)

    h_norm = numpy.linalg.norm(h, 2)
    occ_threshold = _threshold(EIGENSOLVER_TOL, h_norm)
    gap = abs(e.imag).min()
    if gap <= occ_threshold:
        raise ValueError(f'normal-mode occupation is ambiguous: gap = {gap:.3e}, '
                         f'threshold = {occ_threshold:.3e}.  The mean-field '
                         'Lindbladian has an undamped mode.')
    if numpy.count_nonzero(e.imag < 0) != n:
        raise ValueError('normal-mode spectrum must split equally across '
                         'damping half-planes')

    vinv = scipy.linalg.inv(v)
    cond = numpy.linalg.cond(v)
    if condition_limit is None:
        condition_limit = CONDITION_BUDGET_FRACTION * _threshold(ALGEBRA_TOL, 1)
    if cond * EPS > condition_limit:
        raise ValueError(f'normal-mode eigenvectors are too ill conditioned: '
                         f'cond(V)*eps = {cond*EPS:.3e} exceeds {condition_limit:.3e}')
    eig_residual = (numpy.linalg.norm(h.dot(v) - v * e)
                    / max(numpy.linalg.norm(h) * numpy.linalg.norm(v), 1e-13))
    if eig_residual > _threshold(EIGENSOLVER_TOL, 1):
        raise ValueError('normal-mode eigenvalue residual exceeds the tolerance')
    inv_residual = numpy.linalg.norm(vinv.dot(v) - numpy.eye(dim)) / numpy.sqrt(dim)
    if inv_residual > _threshold(ALGEBRA_TOL, 1):
        raise ValueError('normal-mode inverse residual exceeds the tolerance')
    diag.update(condition_number=cond, occupation_gap=gap,
                occupation_threshold=occ_threshold, eigen_residual=eig_residual,
                inverse_residual=inv_residual)
    if scalar_eta is not None:
        cancellation = abs(scalar_eta + e[e.imag > 0].sum())
        if cancellation > _threshold(ALGEBRA_TOL, max(abs(scalar_eta), 1.)):
            raise ValueError('occupied-mode trace cancellation exceeds the tolerance')
        diag['scalar_cancellation'] = cancellation
    return e, v, vinv, diag

def match_normal_modes(mf_prev, mf):
    '''Match the normal modes of two Lindblad HF objects (e.g. consecutive
    parameter steps) by the overlap |V_prev^{-1} V|.

    Returns:
        assignment[k] = index of mf's mode matched with mode k of mf_prev.
        A match across the occupation half-planes raises an error.
    '''
    if mf_prev.mo_coeff.shape != mf.mo_coeff.shape:
        raise ValueError('normal modes must have the same dimension')
    overlap = abs(mf_prev.mo_coeff_inv.dot(mf.mo_coeff))
    rows, cols = linear_sum_assignment(-overlap)
    assignment = numpy.empty(mf_prev.mo_energy.size, dtype=int)
    assignment[rows] = cols
    if not numpy.array_equal(mf_prev.mo_occ, mf.mo_occ[assignment]):
        raise ValueError('normal-mode matching crosses the occupation half-plane')
    return assignment

def near_degenerate_groups(mf, tol=None):
    '''Connected same-half-plane groups of rapidities closer than tol
    (default: the occupation threshold).  The modes of a group may rotate
    into each other under a parameter change.'''
    e = mf.mo_energy
    occ = mf.mo_occ
    if tol is None:
        tol = max(d['occupation_threshold'] for d in mf.mode_diagnostics)
    remaining = set(range(e.size))
    groups = []
    while remaining:
        seed = min(remaining)
        group = {seed}
        changed = True
        while changed:
            changed = False
            for p in tuple(remaining - group):
                if occ[p] == occ[seed] and any(abs(e[p] - e[q]) <= tol for q in group):
                    group.add(p)
                    changed = True
        remaining -= group
        groups.append(tuple(sorted(group)))
    return groups
