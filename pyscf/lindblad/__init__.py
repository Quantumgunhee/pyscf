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

'''
Coupled-cluster coupled Lindblad (C3L) solvers
==============================================

Steady states and retarded Green's functions of fermionic Lindbladians,
e.g. quantum impurities coupled to coupled-Lindblad pseudomode baths.

Simple usage::

    >>> import numpy as np
    >>> from pyscf import lindblad
    >>> E = np.array([[-.6, .28, .28], [.28, -1.2, 0], [.28, 0, 1.2]])
    >>> m = lindblad.from_spatial(E, np.diag([0, .06, .48]), np.diag([0, .48, .06]), U=1.2)
    >>> mf = lindblad.LindbladHF(m).run()
    >>> mycc = lindblad.LindbladCCSD(mf).run()
    >>> gf = mycc.greens_function(np.linspace(-4, 4, 81), orbs=[0])
    >>> gf = mycc.greens_function(np.linspace(-4, 4, 81), orbs=[0], response='S135')

Modules:
    model     : Lindblad models (one-body, gain/loss, impurity interaction)
    hf        : Gaussian steady state, normal modes and the mapped K = iL
    modes     : canonical normal modes (degenerate eigenspaces, X-neutrality)
    ccsd      : CCSD steady state (T1-dressed, Tucker-factorized, Newton-Krylov)
    eom       : S_{1,3} and S_{1,3,5} Green's functions
    krylov    : shift-invariant Arnoldi resolvents, disk-backed and resumable
    blocks    : spin-block tensors and the evaluation of the tensor terms
    terms     : CCSD residual and EOM sigma terms (generated with pdaggerq)
    fci       : exact steady state and Green's function (small models)
    ccsd_slow, eom_slow : dense reference implementations

Ref: H.-E. Li, Z. Huang, L. Lin, arXiv:2611.05185
'''

from pyscf.lindblad.model import LindbladModel, from_spatial
from pyscf.lindblad.hf import LindbladHF
from pyscf.lindblad.ccsd import LindbladCCSD
from pyscf.lindblad.fci import LindbladFCI

HF = LindbladHF
CCSD = LindbladCCSD
FCI = LindbladFCI
