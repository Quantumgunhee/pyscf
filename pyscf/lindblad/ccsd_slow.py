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
Lindblad CCSD with dense non-Hermitian integrals (reference implementation)

The amplitude equations are the spin-orbital CCSD equations of gccsd.py
without the Hermitian symmetries of the integrals.  See ccsd.py for the
production implementation in the T1-dressed, Tucker-factorized form.
'''

import numpy
from pyscf import lib
from pyscf.cc import gintermediates as imd
from pyscf.cc import ccsd as pyscf_ccsd
from pyscf.lindblad import ccsd

einsum = lib.einsum


def update_amps(cc, t1, t2, eris):
    '''Jacobi update of the non-Hermitian spin-orbital CCSD equations.

    Same as gccsd.update_amps except that the integral blocks below the
    diagonal (f_ai, <ab||ij>, <ab||ej>, <mb||ij>) are taken from eris
    explicitly instead of being the complex conjugates of the blocks above.
    '''
    nocc, nvir = t1.shape
    fock = eris.fock
    fvo = fock[nocc:,:nocc]
    mo_e_o = eris.mo_energy[:nocc]
    mo_e_v = eris.mo_energy[nocc:] + cc.level_shift

    tau = imd.make_tau(t2, t1, t1)

    Fvv = imd.cc_Fvv(t1, t2, eris)
    Foo = imd.cc_Foo(t1, t2, eris)
    Fov = imd.cc_Fov(t1, t2, eris)
    Woooo = imd.cc_Woooo(t1, t2, eris)
    Wvvvv = imd.cc_Wvvvv(t1, t2, eris)
    Wovvo = imd.cc_Wovvo(t1, t2, eris)

    # Move energy terms to the other side
    Fvv[numpy.diag_indices(nvir)] -= mo_e_v
    Foo[numpy.diag_indices(nocc)] -= mo_e_o

    # T1 equation
    t1new  =  einsum('ie,ae->ia', t1, Fvv)
    t1new += -einsum('ma,mi->ia', t1, Foo)
    t1new +=  einsum('imae,me->ia', t2, Fov)
    t1new += -einsum('nf,naif->ia', t1, eris.ovov)
    t1new += -0.5*einsum('imef,maef->ia', t2, eris.ovvv)
    t1new += -0.5*einsum('mnae,mnie->ia', t2, eris.ooov)
    t1new += fvo.T

    # T2 equation
    Ftmp = Fvv - 0.5*einsum('mb,me->be', t1, Fov)
    tmp = einsum('ijae,be->ijab', t2, Ftmp)
    t2new = tmp - tmp.transpose(0,1,3,2)
    Ftmp = Foo + 0.5*einsum('je,me->mj', t1, Fov)
    tmp = einsum('imab,mj->ijab', t2, Ftmp)
    t2new -= tmp - tmp.transpose(1,0,2,3)
    t2new += eris.vvoo.transpose(2,3,0,1)
    t2new += 0.5*einsum('mnab,mnij->ijab', tau, Woooo)
    t2new += 0.5*einsum('ijef,abef->ijab', tau, Wvvvv)
    tmp = einsum('imae,mbej->ijab', t2, Wovvo)
    tmp -= -einsum('ie,ma,mbje->ijab', t1, t1, eris.ovov)
    tmp = tmp - tmp.transpose(1,0,2,3)
    tmp = tmp - tmp.transpose(0,1,3,2)
    t2new += tmp
    tmp = einsum('ie,abej->ijab', t1, eris.vvvo)
    t2new += (tmp - tmp.transpose(1,0,2,3))
    tmp = einsum('ma,mbij->ijab', t1, eris.ovoo)
    t2new -= (tmp - tmp.transpose(0,1,3,2))

    eia = mo_e_o[:,None] - mo_e_v
    eijab = lib.direct_sum('ia,jb->ijab', eia, eia)
    t1new /= eia
    t2new /= eijab
    return t1new, t2new


class LindbladCCSD(ccsd.LindbladCCSD):
    '''Dense reference: no spin blocks, pyscf GCCSD amplitude packing'''
    update_amps = update_amps

    def amplitudes_to_vector(self, t1, t2, out=None):
        return pyscf_ccsd.amplitudes_to_vector_s4(t1, t2, out)

    def vector_to_amplitudes(self, vec, nmo=None, nocc=None):
        return pyscf_ccsd.vector_to_amplitudes_s4(vec, self.nmo, self.nocc)

    def vector_size(self):
        nocc = self.nocc
        nvir = self.nmo - nocc
        return nocc*nvir + nocc*(nocc-1)//2 * nvir*(nvir-1)//2

    def get_diag(self, eris):
        nocc = self.nocc
        e = eris.mo_energy
        eai = e[nocc:,None] - e[None,:nocc]
        eabij = lib.direct_sum('ai,bj->ijab', eai, eai)
        return self.amplitudes_to_vector(eai.T, eabij)

    def get_residual(self, x, eris):
        t1, t2 = self.vector_to_amplitudes(x)
        t1new, t2new = self.update_amps(t1, t2, eris)
        return (x - self.amplitudes_to_vector(t1new, t2new)) * self.get_diag(eris)

    def init_amps(self, eris=None):
        if eris is None:
            eris = self.ao2mo()
        nocc = self.nocc
        mo_e = eris.mo_energy
        eia = mo_e[:nocc,None] - mo_e[None,nocc:]
        eijab = lib.direct_sum('ia,jb->ijab', eia, eia)
        t1 = eris.fock[nocc:,:nocc].T / eia
        t2 = eris.vvoo.transpose(2,3,0,1) / eijab
        return 0, t1, t2

    def ao2mo(self):
        if self._eris is None:
            self._eris = self._scf.ao2mo().to_dense()
        return self._eris

    def energy(self, t1=None, t2=None, eris=None):
        if t1 is None: t1 = self.t1
        if t2 is None: t2 = self.t2
        if eris is None: eris = self.ao2mo()
        nocc = t1.shape[0]
        e = eris.e_ref + einsum('ia,ia', eris.fock[:nocc,nocc:], t1)
        e += 0.25*einsum('ijab,ijab', t2, eris.oovv)
        e += 0.5 *einsum('ia,jb,ijab', t1, t1, eris.oovv)
        return e

    def greens_function(self, *args, **kwargs):
        from pyscf.lindblad import eom_slow
        return eom_slow.greens_function(self, *args, **kwargs)

CCSD = LindbladCCSD
