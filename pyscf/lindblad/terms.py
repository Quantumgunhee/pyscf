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
Tensor terms of Lindblad coupled-cluster theory

The terms were generated with pdaggerq (github.com/edeprince3/pdaggerq) for
the T1-dressed K' = exp(-T1) K exp(T1), so only T2 appears:

    CCSD residual    <S| exp(-T2) K' exp(T2) |0>,       S in {1h1p, 2h2p}
    EOM sigma        <S| exp(-T2) K' exp(T2) R |0>,     S in {1p, 2p1h, 3p2h}

    pq = pdaggerq.pq_helper('fermi')
    pq.set_left_operators([['e2(i,j,b,a)']])             # or the EA projectors
    pq.add_st_operator(1., ['f'], ['t2'])                # of examples/ea_eom_ccsdt.py
    pq.add_st_operator(1., ['v'], ['t2'])

Terms with the blocks f_ia and <ij||ab> are dropped since they vanish for
Lindbladians (trace preservation).  In the EOM sigma, the disconnected terms
and the reference-energy terms are dropped as well (commutator form).

A term is (coefficient, antisymmetrizers P(x,y), tensors).  Index letters
i..o are occupied and a..h virtual: f(p,q), g(p,q,r,s) = <pq||rs>,
t2(a,b,i,j), r1(a), r2(a,b,i), r3(a,b,c,i,j).  The residuals carry the free
indices in the order given by OUTPUT.
'''

CCSD_R1 = (
    (+1.0, (), (('f', 'ai'),)),
    (+0.5, (), (('g', 'jkib'), ('t2', 'bajk'))),
    (+0.5, (), (('g', 'ajcb'), ('t2', 'cbij'))),
)

CCSD_R2 = (
    (+1.0, ('ij',), (('f', 'ki'), ('t2', 'abjk'))),
    (+1.0, ('ab',), (('f', 'ac'), ('t2', 'cbij'))),
    (+1.0, (), (('g', 'abij'),)),
    (+0.5, (), (('g', 'klij'), ('t2', 'abkl'))),
    (-1.0, ('ij', 'ab'), (('g', 'akic'), ('t2', 'cbjk'))),
    (+0.5, (), (('g', 'abdc'), ('t2', 'dcij'))),
)

EOM_SIGMA1 = (
    (+1.0, (), (('f', 'ab'), ('r1', 'b'))),
    (+0.5, (), (('g', 'aibc'), ('r2', 'bci'))),
)

EOM_SIGMA2 = (
    (-1.0, (), (('f', 'ji'), ('r2', 'abj'))),
    (+1.0, ('ab',), (('f', 'ac'), ('r2', 'cbi'))),
    (-1.0, (), (('g', 'abic'), ('r1', 'c'))),
    (+1.0, ('ab',), (('g', 'ajic'), ('r2', 'cbj'))),
    (+0.5, (), (('g', 'abcd'), ('r2', 'cdi'))),
    (-0.5, (), (('g', 'kjic'), ('r3', 'cabkj'))),
    (-0.5, ('ab',), (('g', 'ajcd'), ('r3', 'cdbij'))),
    (-0.5, (), (('g', 'jkic'), ('r1', 'c'), ('t2', 'abjk'))),
    (+1.0, ('ab',), (('g', 'ajcd'), ('r1', 'd'), ('t2', 'cbij'))),
)

EOM_SIGMA3 = (
    (+1.0, ('ij',), (('f', 'ki'), ('r3', 'abcjk'))),
    (-1.0, ('bc',), (('f', 'bd'), ('r3', 'dacij'))),
    (+1.0, (), (('f', 'ad'), ('r3', 'dbcij'))),
    (-1.0, ('bc',), (('g', 'bkij'), ('r2', 'ack'))),
    (+1.0, (), (('g', 'akij'), ('r2', 'bck'))),
    (+1.0, ('ij', 'ab'), (('g', 'acid'), ('r2', 'dbj'))),
    (-1.0, ('ij',), (('g', 'abid'), ('r2', 'dcj'))),
    (+0.5, (), (('g', 'lkij'), ('r3', 'abclk'))),
    (+1.0, ('ij', 'bc'), (('g', 'bkid'), ('r3', 'dacjk'))),
    (-1.0, ('ij',), (('g', 'akid'), ('r3', 'dbcjk'))),
    (-0.5, ('ab',), (('g', 'acde'), ('r3', 'debij'))),
    (+0.5, (), (('g', 'abde'), ('r3', 'decij'))),
    (+1.0, ('ij', 'bc'), (('g', 'bkid'), ('r1', 'd'), ('t2', 'acjk'))),
    (-1.0, ('ij',), (('g', 'akid'), ('r1', 'd'), ('t2', 'bcjk'))),
    (+1.0, ('ab',), (('g', 'acde'), ('r1', 'e'), ('t2', 'dbij'))),
    (-1.0, (), (('g', 'abde'), ('r1', 'e'), ('t2', 'dcij'))),
    (-1.0, ('ij', 'ab'), (('g', 'lkid'), ('r2', 'dbl'), ('t2', 'acjk'))),
    (+0.5, ('ij', 'ab'), (('g', 'klid'), ('r2', 'dbj'), ('t2', 'ackl'))),
    (+1.0, ('ij',), (('g', 'lkid'), ('r2', 'dcl'), ('t2', 'abjk'))),
    (-0.5, ('ij',), (('g', 'klid'), ('r2', 'dcj'), ('t2', 'abkl'))),
    (-1.0, ('ij', 'bc'), (('g', 'lkid'), ('r2', 'acl'), ('t2', 'dbjk'))),
    (+1.0, ('ij',), (('g', 'lkid'), ('r2', 'bcl'), ('t2', 'dajk'))),
    (-1.0, ('ab',), (('g', 'ckde'), ('r2', 'ebk'), ('t2', 'daij'))),
    (+1.0, ('ij', 'ab'), (('g', 'ckde'), ('r2', 'ebj'), ('t2', 'daik'))),
    (+0.5, ('ij', 'bc'), (('g', 'bkde'), ('r2', 'dej'), ('t2', 'acik'))),
    (-0.5, ('bc',), (('g', 'bked'), ('r2', 'ack'), ('t2', 'edij'))),
    (-0.5, ('ij',), (('g', 'akde'), ('r2', 'dej'), ('t2', 'bcik'))),
    (+1.0, ('ab',), (('g', 'akde'), ('r2', 'ebk'), ('t2', 'dcij'))),
    (-1.0, ('ij', 'ab'), (('g', 'akde'), ('r2', 'ebj'), ('t2', 'dcik'))),
    (-1.0, ('ab',), (('g', 'akde'), ('r2', 'eck'), ('t2', 'dbij'))),
    (+1.0, ('ij', 'ab'), (('g', 'akde'), ('r2', 'ecj'), ('t2', 'dbik'))),
    (+0.5, (), (('g', 'aked'), ('r2', 'bck'), ('t2', 'edij'))),
)

OUTPUT = {
    'CCSD_R1': 'ai',
    'CCSD_R2': 'abij',
    'EOM_SIGMA1': 'a',
    'EOM_SIGMA2': 'abi',
    'EOM_SIGMA3': 'abcij',
}
