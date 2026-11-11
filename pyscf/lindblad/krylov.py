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
Shift-invariant Arnoldi resolvents

One Krylov space K_m(A, b) gives (z - A)^{-1} b for all shifts z through the
Arnoldi relation A V_m = V_m H_m + h_{m+1,m} v_{m+1} e_m^T,

    x_m(z) = V_m y(z),   y(z) = (z - H_m)^{-1} |b| e_1,

with the exact residual norm

    |(z - A) x_m(z) - b| = |h_{m+1,m}| |e_m^T y(z)|.

The space is extended until the largest relative residual on the requested
shifts is below the tolerance.  :func:`checkpointed_arnoldi_resolvent` keeps
the basis in a memory-mapped file and saves the Hessenberg matrix at
checkpoints, so that an interrupted run resumes exactly.

Adapted from C3L, c3l/green/krylov.py and c3l/green/checkpointed_arnoldi.py
(github.com/haoen2021/C3Lindblad, MIT License, Copyright (c) 2026 Hao-En Li).
'''

import os
import shutil
import hashlib
from time import perf_counter
import numpy
import scipy.linalg
import scipy.linalg.blas
import scipy.sparse.linalg
from pyscf import lib


class ArnoldiResolvent:
    '''Arnoldi projection A V_m = V_m H_m + h_{m+1,m} v_{m+1} e_m^T.

    Attributes:
        basis : (n,m+1) ndarray or memmap
            Orthonormal Krylov vectors (None when only sink projections are kept).
        hessenberg : (m+1,m) ndarray
        source_norm : float
        sink_projections : (nsink,m+1) ndarray or None
            Rows s^T V of the sink vectors given to the constructor.
        check_dimensions, check_residuals : list
            Krylov dimensions of the convergence checks and the largest
            relative residual over the shifts at each check.
        converged, breakdown : bool
    '''
    def __init__(self, basis, hessenberg, source_norm, residual_tolerance,
                 check_dimensions, check_residuals, breakdown,
                 sink_projections=None, action_wall_seconds=None,
                 construction_wall_seconds=0., orthogonality_defect=numpy.nan):
        self.basis = basis
        self.hessenberg = hessenberg
        self.source_norm = float(source_norm)
        self.residual_tolerance = float(residual_tolerance)
        self.check_dimensions = list(check_dimensions)
        self.check_residuals = list(check_residuals)
        self.breakdown = bool(breakdown)
        self.sink_projections = sink_projections
        self.action_wall_seconds = action_wall_seconds
        self.construction_wall_seconds = construction_wall_seconds
        self.orthogonality_defect = orthogonality_defect
        self.converged = bool(self.check_residuals and
                              self.check_residuals[-1] <= self.residual_tolerance)

    @property
    def dimension(self):
        return self.hessenberg.shape[1]

    @property
    def terminal_coupling(self):
        m = self.dimension
        return complex(self.hessenberg[m,m-1])

    def _dimension(self, dimension):
        m = self.dimension if dimension is None else int(dimension)
        if not 1 <= m <= self.dimension:
            raise ValueError('dimension must lie in [1, Krylov dimension]')
        return m

    def coefficients(self, shifts, dimension=None):
        '''Reduced coordinates y(z) = (z - H_m)^{-1} |b| e_1, optionally of a
        saved Arnoldi prefix'''
        m = self._dimension(dimension)
        return _reduced_coefficients(self.hessenberg[:m,:m], self.source_norm,
                                     numpy.atleast_1d(shifts))

    def residual_norms(self, shifts, dimension=None):
        '''Exact Arnoldi-relation residual norms |(z - A) x_m(z) - b|'''
        m = self._dimension(dimension)
        y = self.coefficients(shifts, m)
        return abs(self.hessenberg[m,m-1] * y[:,-1])

    def relative_residuals(self, shifts, dimension=None):
        return self.residual_norms(shifts, dimension) / max(self.source_norm, 1e-300)

    def solutions(self, shifts, dimension=None):
        '''x_m(z) = V_m y(z) for every shift'''
        m = self._dimension(dimension)
        return lib.dot(self.coefficients(shifts, m), numpy.asarray(self.basis[:,:m]).T)

    def transfer(self, shifts, sinks=None, dimension=None):
        '''s^T x_m(z) for the sink rows (default: the stored sink projections)

        Returns:
            (nshift, nsink) ndarray
        '''
        m = self._dimension(dimension)
        y = self.coefficients(shifts, m)
        if sinks is None:
            proj = self.sink_projections[:,:m]
        else:
            proj = lib.dot(numpy.atleast_2d(sinks), numpy.asarray(self.basis[:,:m]))
        return y.dot(proj.T)

    def time_coefficients(self, time, dimension=None):
        '''exp(-i H_m t) |b| e_1 on a time grid'''
        m = self._dimension(dimension)
        t = numpy.atleast_1d(numpy.asarray(time, dtype=float))
        h = self.hessenberg[:m,:m]
        rhs = numpy.zeros(m, dtype=numpy.complex128)
        rhs[0] = self.source_norm
        if t.size == 1:
            return scipy.sparse.linalg.expm_multiply(-1j*t[0]*h, rhs)[None]
        if numpy.allclose(numpy.diff(t), t[1]-t[0], atol=1e-14, rtol=1e-14):
            return scipy.sparse.linalg.expm_multiply(
                -1j*h, rhs, start=t[0], stop=t[-1], num=t.size, endpoint=True)
        return numpy.array([scipy.sparse.linalg.expm_multiply(-1j*tt*h, rhs) for tt in t])

    def time_residual_norms(self, time, dimension=None):
        '''|d/dt y_m + i A y_m| = |h_{m+1,m} e_m^T exp(-i H_m t) |b| e_1|,
        the residual of the time propagator itself'''
        m = self._dimension(dimension)
        return abs(self.hessenberg[m,m-1] * self.time_coefficients(time, m)[:,-1])

    def relative_time_residuals(self, time, dimension=None):
        return self.time_residual_norms(time, dimension) / max(self.source_norm, 1e-300)

    def time_transfer(self, time, sinks=None, dimension=None):
        '''s^T exp(-i A t) b ~ s^T V_m exp(-i H_m t) |b| e_1'''
        m = self._dimension(dimension)
        y = self.time_coefficients(time, m)
        if sinks is None:
            proj = self.sink_projections[:,:m]
        else:
            proj = lib.dot(numpy.atleast_2d(sinks), numpy.asarray(self.basis[:,:m]))
        return y.dot(proj.T)

    def to_dict(self):
        return {
            'krylov_dimension': self.dimension,
            'source_norm': self.source_norm,
            'terminal_coupling_absolute': abs(self.terminal_coupling),
            'orthogonality_defect': float(self.orthogonality_defect),
            'construction_wall_seconds': float(self.construction_wall_seconds),
            'breakdown': self.breakdown,
            'check_dimensions': self.check_dimensions,
            'check_maximum_relative_residuals': self.check_residuals,
            'residual_tolerance': self.residual_tolerance,
            'converged': self.converged,
        }


def _reduced_coefficients(h, source_norm, shifts):
    '''y(z) = (z - H)^{-1} |b| e_1 through one Schur decomposition H = Q T Q^+.
    The triangular systems of all shifts are solved together.'''
    m = h.shape[0]
    shifts = numpy.asarray(shifts, dtype=numpy.complex128)
    t, q = scipy.linalg.schur(h, output='complex', check_finite=False)
    rhs = source_norm * q[0].conj()          # Q^+ |b| e_1
    y = numpy.zeros((shifts.size, m), dtype=numpy.complex128)
    for k in range(m-1, -1, -1):
        acc = rhs[k] + y[:,k+1:].dot(t[k,k+1:])
        y[:,k] = acc / (shifts - t[k,k])
    return y.dot(q.T)

def _max_relative_residual(h, source_norm, shifts):
    m = h.shape[1]
    y = _reduced_coefficients(h[:m,:m], source_norm, shifts)
    return float(abs(h[m,m-1] * y[:,-1]).max() / max(source_norm, 1e-300))

def _orthogonalize(basis, w, h_col):
    '''Classical Gram-Schmidt, two passes (CGS2), with BLAS matrix-vector
    products on the column-major basis'''
    for _ in range(2):
        c = scipy.linalg.blas.zgemv(1., basis, w, trans=2)
        h_col += c
        w -= scipy.linalg.blas.zgemv(1., basis, c)
    return w

def arnoldi_resolvent(matvec, rhs, shifts, max_dimension, residual_tolerance,
                      sinks=None, min_dimension=16, check_interval=8,
                      breakdown_tolerance=1e-14):
    '''Shift-invariant Krylov space for (z - A)^{-1} b, kept in memory.

    Args:
        matvec : callable
        rhs : (n,) ndarray
        shifts : array of complex
            The space is extended until the largest relative residual on the
            shifts is below residual_tolerance.
        max_dimension : int

    Kwargs:
        sinks : (nsink,n) ndarray
            Rows whose projections s^T V are recorded.
        min_dimension, check_interval : int
            Residuals are checked at multiples of check_interval beyond
            min_dimension.
    '''
    b = numpy.asarray(rhs, dtype=numpy.complex128)
    n = b.size
    z = numpy.atleast_1d(numpy.asarray(shifts, dtype=numpy.complex128))
    max_dimension = min(int(max_dimension), n)
    min_dimension = min(min_dimension, max_dimension)
    beta = numpy.linalg.norm(b)
    if beta == 0:
        raise ValueError('rhs must be nonzero')
    started = perf_counter()
    v = numpy.zeros((n, max_dimension+1), dtype=numpy.complex128, order='F')
    h = numpy.zeros((max_dimension+1, max_dimension), dtype=numpy.complex128)
    v[:,0] = b / beta
    seconds = []
    check_m = []
    check_r = []
    breakdown = False
    actual = 0
    for j in range(max_dimension):
        t0 = perf_counter()
        w = numpy.asarray(matvec(v[:,j]), dtype=numpy.complex128)
        seconds.append(perf_counter() - t0)
        if w.shape != (n,) or not numpy.all(numpy.isfinite(w)):
            raise ValueError('matvec returned an invalid vector')
        w = _orthogonalize(v[:,:j+1], w, h[:j+1,j])
        h[j+1,j] = numpy.linalg.norm(w)
        actual = j + 1
        if abs(h[j+1,j]) <= breakdown_tolerance:
            breakdown = True
            break
        v[:,j+1] = w / h[j+1,j]
        if actual >= min_dimension and (actual % check_interval == 0
                                        or actual == max_dimension):
            res = _max_relative_residual(h[:actual+1,:actual], beta, z)
            check_m.append(actual)
            check_r.append(res)
            if res <= residual_tolerance:
                break
    if not check_m or check_m[-1] != actual:
        check_m.append(actual)
        check_r.append(_max_relative_residual(h[:actual+1,:actual], beta, z))
    basis = v[:,:actual+1]
    gram = basis[:,:actual].conj().T.dot(basis[:,:actual])
    ortho = numpy.linalg.norm(gram - numpy.eye(actual)) / actual
    sink_proj = None
    if sinks is not None:
        sink_proj = numpy.atleast_2d(sinks).dot(basis)
    return ArnoldiResolvent(basis, h[:actual+1,:actual].copy(), beta, residual_tolerance,
                            check_m, check_r, breakdown, sink_proj,
                            numpy.asarray(seconds), perf_counter() - started, ortho)


def require_resources(required_memory_bytes=0, required_disk_bytes=0, directory=None):
    '''Raise MemoryError or OSError when the declared resources are not available'''
    if required_memory_bytes:
        available = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
        try:
            with open('/proc/meminfo') as f:
                for line in f:
                    if line.startswith('MemAvailable:'):
                        available = int(line.split()[1]) * 1024
        except OSError:
            pass
        if available < required_memory_bytes:
            raise MemoryError(f'insufficient memory: need {required_memory_bytes}, '
                              f'have {available} bytes')
    if required_disk_bytes:
        free = shutil.disk_usage(directory or '.').free
        if free < required_disk_bytes:
            raise OSError(f'insufficient disk: need {required_disk_bytes}, '
                          f'have {free} bytes')

def basis_bytes(vector_size, max_dimension):
    '''Size of a Krylov basis of complex vectors'''
    return 16 * int(vector_size) * (int(max_dimension) + 1)

def _binding(b, sinks, z, max_dimension, checkpoints, tolerance, breakdown, provenance):
    digest = hashlib.sha256()
    for value in (b, sinks, z):
        value = numpy.ascontiguousarray(value)
        digest.update(repr((value.shape, value.dtype.str)).encode())
        digest.update(value.view(numpy.uint8))
    digest.update(repr((b.size, max_dimension, checkpoints, tolerance, breakdown,
                        provenance)).encode())
    return digest.hexdigest()

def _write_state(path, **arrays):
    tmp = path + '.tmp.npz'
    with open(tmp, 'wb') as f:
        numpy.savez(f, **arrays)
    os.replace(tmp, path)

def checkpointed_arnoldi_resolvent(matvec, rhs, sinks, shifts, directory,
                                   max_dimension, residual_tolerance,
                                   checkpoint_dimensions=None, breakdown_tolerance=1e-14,
                                   max_new_steps=None, provenance=''):
    '''Disk-backed Arnoldi with exact interruption and resume.

    The basis lives in directory/basis.npy (memory-mapped) and the Hessenberg
    matrix, sink projections and residual history in directory/state.npz,
    written atomically at every checkpoint dimension.  A later call with the
    same inputs (rhs, sinks, shifts, dimensions, tolerances and provenance)
    continues from the last checkpoint; different inputs raise an error.

    Args:
        sinks : (nsink,n) ndarray
            Rows projected on the basis as it is built.
        directory : str
        checkpoint_dimensions : sequence of int
            Krylov dimensions at which the state is saved and the residual
            is checked.  Default: every 16 vectors.

    Kwargs:
        max_new_steps : int
            Stop after this many new Arnoldi steps (to split a long run).
        provenance : str
            Identity of the operator, e.g. :func:`eom.eom_checkpoint_identity`.
    '''
    b = numpy.asarray(rhs, dtype=numpy.complex128)
    n = b.size
    rows = numpy.atleast_2d(numpy.asarray(sinks, dtype=numpy.complex128))
    z = numpy.atleast_1d(numpy.asarray(shifts, dtype=numpy.complex128))
    max_dimension = min(int(max_dimension), n)
    if checkpoint_dimensions is None:
        checkpoint_dimensions = range(16, max_dimension+1, 16)
    checks = tuple(int(m) for m in checkpoint_dimensions if m <= max_dimension)
    if checks != tuple(sorted(set(checks))) or (checks and checks[0] < 1):
        raise ValueError('checkpoint_dimensions must be sorted unique valid prefixes')
    beta = numpy.linalg.norm(b)
    if beta == 0:
        raise ValueError('rhs must be nonzero')
    os.makedirs(directory, exist_ok=True)
    basis_path = os.path.join(directory, 'basis.npy')
    state_path = os.path.join(directory, 'state.npz')
    key = _binding(b, rows, z, max_dimension, checks, float(residual_tolerance),
                   float(breakdown_tolerance), provenance)

    h = numpy.zeros((max_dimension+1, max_dimension), dtype=numpy.complex128)
    proj = numpy.zeros((rows.shape[0], max_dimension+1), dtype=numpy.complex128)
    seconds = numpy.zeros(max_dimension)
    check_m = []
    check_r = []
    elapsed = 0.
    breakdown = False
    if os.path.exists(state_path):
        if not os.path.exists(basis_path):
            raise ValueError('checkpoint basis is missing')
        state = numpy.load(state_path, allow_pickle=False)
        if str(state['binding']) != key:
            raise ValueError('checkpoint inputs do not match the requested problem')
        actual = int(state['dimension'])
        h[:actual+1,:actual] = state['hessenberg']
        proj[:,:actual+1] = state['sink_projections']
        seconds[:actual] = state['action_wall_seconds']
        check_m = [int(x) for x in state['check_dimensions']]
        check_r = [float(x) for x in state['check_residuals']]
        elapsed = float(state['construction_wall_seconds'])
        breakdown = bool(state['breakdown'])
        v = numpy.lib.format.open_memmap(basis_path, mode='r+')
        if v.shape != (n, max_dimension+1) or v.dtype != numpy.complex128:
            raise ValueError('checkpoint basis shape or dtype does not match')
    else:
        if os.path.exists(basis_path):
            raise ValueError('checkpoint state is missing')
        if max_new_steps == 0:
            raise ValueError('zero new steps requires an existing checkpoint')
        actual = 0
        v = numpy.lib.format.open_memmap(basis_path, mode='w+', dtype=numpy.complex128,
                                         shape=(n, max_dimension+1), fortran_order=True)
        v[:,0] = b / beta
        proj[:,0] = rows.dot(v[:,0])
        v.flush()

    started = perf_counter()
    start_dimension = actual
    def save():
        v.flush()
        _write_state(state_path, binding=numpy.asarray(key),
                     dimension=numpy.asarray(actual),
                     hessenberg=h[:actual+1,:actual],
                     sink_projections=proj[:,:actual+1],
                     action_wall_seconds=seconds[:actual],
                     check_dimensions=numpy.asarray(check_m, dtype=int),
                     check_residuals=numpy.asarray(check_r),
                     construction_wall_seconds=numpy.asarray(elapsed + perf_counter() - started),
                     breakdown=numpy.asarray(breakdown))

    converged = check_r and check_r[-1] <= residual_tolerance
    while (actual < max_dimension and not breakdown and not converged and
           (max_new_steps is None or actual - start_dimension < max_new_steps)):
        j = actual
        t0 = perf_counter()
        w = numpy.asarray(matvec(numpy.asarray(v[:,j])), dtype=numpy.complex128)
        seconds[j] = perf_counter() - t0
        if w.shape != (n,) or not numpy.all(numpy.isfinite(w)):
            raise ValueError('matvec returned an invalid vector')
        w = _orthogonalize(v[:,:j+1], w, h[:j+1,j])
        h[j+1,j] = numpy.linalg.norm(w)
        actual = j + 1
        if abs(h[actual,j]) <= breakdown_tolerance:
            breakdown = True
        else:
            v[:,actual] = w / h[actual,j]
            proj[:,actual] = rows.dot(v[:,actual])
        stop = max_new_steps is not None and actual - start_dimension >= max_new_steps
        if actual in checks or actual == max_dimension or breakdown or stop:
            res = _max_relative_residual(h[:actual+1,:actual], beta, z)
            if check_m and check_m[-1] == actual:
                check_r[-1] = res
            else:
                check_m.append(actual)
                check_r.append(res)
            save()
            converged = res <= residual_tolerance
    if not check_m or check_m[-1] != actual:
        check_m.append(actual)
        check_r.append(_max_relative_residual(h[:actual+1,:actual], beta, z))
        save()
    return ArnoldiResolvent(v[:,:actual+1], h[:actual+1,:actual].copy(), beta,
                            residual_tolerance, check_m, check_r, breakdown,
                            proj[:,:actual+1].copy(), seconds[:actual].copy(),
                            elapsed + perf_counter() - started)
