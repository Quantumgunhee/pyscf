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
EA-EOM-CCSD Green's function with dense non-Hermitian integrals
(reference implementation of eom.py)
'''

import numpy
from pyscf import lib
from pyscf.lib import logger
from pyscf.cc import eom_gccsd
from pyscf.cc import gintermediates as imd
from pyscf.lindblad import eom

einsum = lib.einsum


def Wvvvo(t1, t2, eris, _Wvvvv=None):
    '''gintermediates.Wvvvo with the <ab||ei> block taken from eris'''
    eris_ovvo = -numpy.asarray(eris.ovov).transpose(0,1,3,2)
    eris_oovo = -numpy.asarray(eris.ooov).transpose(0,1,3,2)
    tmp1 = einsum('mbef,miaf->abei', eris.ovvv, t2)
    tmp2 = einsum('ma,mbei->abei', t1, eris_ovvo)
    tmp2 -= einsum('ma,nibf,mnef->abei', t1, t2, eris.oovv)
    FFov = imd.Fov(t1, t2, eris)
    tau = imd.make_tau(t2, t1, t1)
    Wabei  = 0.5 * einsum('mnei,mnab->abei', eris_oovo, tau)
    Wabei -= einsum('me,miab->abei', FFov, t2)
    Wabei += eris.vvvo
    Wabei -= tmp1 - tmp1.transpose(1,0,2,3)
    Wabei -= tmp2 - tmp2.transpose(1,0,2,3)
    if _Wvvvv is None:
        _Wvvvv = imd.Wvvvv(t1, t2, eris)
    Wabei += einsum('abef,if->abei', _Wvvvv, t1)
    return Wabei


class _IMDS:
    '''EA-EOM-CCSD intermediates of a non-Hermitian Hamiltonian'''
    def __init__(self, cc, eris=None):
        self.verbose = cc.verbose
        self.stdout = cc.stdout
        self.t1 = cc.t1
        self.t2 = cc.t2
        if eris is None:
            eris = cc.ao2mo()
        self.eris = eris
        self.made_ea_imds = False

    def make_ea(self):
        cput0 = (logger.process_clock(), logger.perf_counter())
        t1, t2, eris = self.t1, self.t2, self.eris
        self.Foo = imd.Foo(t1, t2, eris)
        self.Fvv = imd.Fvv(t1, t2, eris)
        self.Fov = imd.Fov(t1, t2, eris)
        self.Wovvo = imd.Wovvo(t1, t2, eris)
        self.Woovv = eris.oovv
        self.Wvovv = imd.Wvovv(t1, t2, eris)
        self.Wvvvv = imd.Wvvvv(t1, t2, eris)
        self.Wvvvo = Wvvvo(t1, t2, eris, self.Wvvvv)
        self.made_ea_imds = True
        logger.timer_debug1(self, 'EOM-CCSD EA intermediates', *cput0)
        return self


def eaccsd_diag(eom, imds=None):
    if imds is None: imds = eom.make_imds()
    t2 = imds.t2
    nocc, nvir = imds.t1.shape
    fvv = imds.Fvv.diagonal()
    foo = imds.Foo.diagonal()
    wjaaj = einsum('jaaj->ja', imds.Wovvo)
    wabab = einsum('abab->ab', imds.Wvvvv)
    wabba = einsum('abba->ab', imds.Wvvvv)
    Hr1 = fvv
    Hr2 = (fvv[None,:,None] + fvv[None,None,:] - foo[:,None,None]
           + wjaaj[:,None,:] + wjaaj[:,:,None]
           + .5*(wabab - wabba)[None])
    Hr2 -= .5*einsum('kjab,kjab->jab', imds.Woovv, t2)
    Hr2 += .5*einsum('kjba,kjab->jab', imds.Woovv, t2)
    return eom.amplitudes_to_vector(Hr1, Hr2)


def greens_function(mycc, omega, orbs=None, eta=0., method='arnoldi', part='retarded',
                    krylov_dim=None, conv_tol=None, eris=None):
    myeom = EOMEA(mycc)
    if krylov_dim is not None:
        myeom.krylov_dim = krylov_dim
    if conv_tol is not None:
        myeom.conv_tol = conv_tol
    return myeom.greens_function(omega, orbs, eta, method, part, eris)


class EOMEA(eom.EOMEA):
    '''Dense reference EA-EOM-CCSD: no spin sectors, pyscf EA packing'''
    def __init__(self, cc):
        eom.EOMEA.__init__(self, cc, 'S13')

    def orbital_spin(self, orb):
        return 0

    def vector_size(self, spin=0):
        nocc = self.nocc
        nvir = self.nmo - nocc
        return nvir + nocc * nvir * (nvir - 1) // 2

    def vector_to_amplitudes(self, vector, nmo=None, nocc=None):
        return eom_gccsd.vector_to_amplitudes_ea(vector, self.nmo, self.nocc)

    def amplitudes_to_vector(self, r1, r2):
        return eom_gccsd.amplitudes_to_vector_ea(r1, r2)

    def dense_to_vector(self, r1, r2=None, r3=None, spin=0):
        if r2 is None:
            nocc = self.nocc
            r2 = numpy.zeros((nocc, r1.size, r1.size), dtype=numpy.complex128)
        return self.amplitudes_to_vector(r1, r2)

    def matvec(self, vector, imds=None, spin=0):
        return eom_gccsd.eaccsd_matvec(self, vector, imds)

    def get_diag(self, imds=None, spin=0):
        return eaccsd_diag(self, imds)

    def make_imds(self, eris=None):
        if eris is None:
            eris = self._cc.ao2mo()
        imds = _IMDS(self._cc, eris)
        imds.make_ea()
        return imds
