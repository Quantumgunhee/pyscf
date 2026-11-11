#!/usr/bin/env python

'''
Coupled-cluster steady state and Green's function of an impurity coupled to
coupled-Lindblad pseudomodes (C3L, arXiv:2611.05185).

The impurity (site 0) is coupled to a filled (gain) and an empty (loss)
pseudomode.  Set OPENBLAS_NUM_THREADS=1 when numpy is linked to a pthreads
OpenBLAS; pyscf parallelizes the matrix products with OpenMP.
'''

import numpy
from pyscf import lindblad

E = numpy.array([[-0.6, 0.28, 0.28],
                 [0.28, -1.2, 0.0],
                 [0.28, 0.0, 1.2]])
gamma_loss = numpy.diag([0.0, 0.06, 0.48])
gamma_gain = numpy.diag([0.0, 0.48, 0.06])
model = lindblad.from_spatial(E, gamma_loss, gamma_gain, U=1.2)

# Gaussian (Hartree-Fock) steady state and its normal modes
mf = lindblad.LindbladHF(model).run()

# CCSD steady state; spin-orbitals are ordered [alpha sites, beta sites]
mycc = lindblad.LindbladCCSD(mf).run()
dm1 = mycc.make_rdm1()
print('impurity occupation per spin', dm1[0,0].real)
dm2 = mycc.make_rdm2(orbs=[0, 3])
print('double occupancy', dm2[0,1,0,1].real)

# Retarded Green's function of the impurity (spin up) in the S_{1,3} and
# S_{1,3,5} response spaces
omega = numpy.linspace(-4, 4, 81)
g13 = mycc.greens_function(omega, orbs=[0], eta=0.05)[:,0,0]
g135 = mycc.greens_function(omega, orbs=[0], eta=0.05, response='S135')[:,0,0]
print('A(0) S13 = %.6f  S135 = %.6f' % (-g13[40].imag/numpy.pi, -g135[40].imag/numpy.pi))

# Lesser and greater functions from the removal/addition parts
g_add = mycc.greens_function(omega, orbs=[0], eta=0.05, part='addition')[:,0,0]
g_rem = mycc.greens_function(omega, orbs=[0], eta=0.05, part='removal')[:,0,0]
g_greater = g_add - g_add.conj()
g_lesser = -g_rem + g_rem.conj()

# Matsubara-axis values for an equilibrium steady state: pass complex frequencies
g_iw = mycc.greens_function(1j*numpy.array([.5, 1.5, 2.5]), orbs=[0])[:,0,0]

# Real-time Green's function from the same Krylov space
myeom = mycc.eomea_method()
gt = myeom.greens_function_time(numpy.linspace(0, 10, 101), orbs=[0])[:,0,0]
