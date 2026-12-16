"""Finite-temperature coupled cluster (FT-CC) and finite-temperature Green's functions.

Based on kelvin by A. F. White and G. K.-L. Chan (FT-CC: J. Chem. Theory Comput. 14, 5690 (2018);
J. Chem. Phys. 152, 224104 (2020)) and its companion library cqcpy; re-implemented here without those
dependencies, with C kernels for the imaginary-time (Volterra) quadrature (pyscf/lib/ftcc).

Modules
  hamiltonian   grand-canonical spin-orbital Hamiltonians (Hubbard, Anderson impurity, generic integrals)
  reference     reference one-body operators: fixed one-body, thermal HF, time-dependent thermal HF
  gccsd         FT-CCSD (general spin orbitals): amplitudes, Lambda, Lambda-based 1-/2-RDMs; static and
                time-dependent references
  uccsd         FT-CCSD with alpha/beta blocks (static S_z-conserving references), for larger systems
  rccsd         spin-adapted FT-CCSD for spin-unpolarized problems (T1a, T2ab only; pair-packed ladders)
  thc           THCFTCCSD with factorized spatial interactions and dense amplitudes
  marching      default solver: amplitude equations solved node by node in imaginary time, Lambda
                backward from beta (same equations as the Picard sweeps, solver='picard')
  greens        real-frequency Green's functions (projection-based with Lanczos; EOM-based)
"""
from pyscf.ftcc.hamiltonian import FTHamiltonian, hubbard_1d, anderson_impurity
from pyscf.ftcc.reference import OneBodyReference, ThermalHF, TDThermalHF
from pyscf.ftcc.gccsd import FTGCCSD
from pyscf.ftcc.uccsd import FTUCCSD
from pyscf.ftcc.rccsd import FTRCCSD
from pyscf.ftcc.thc import THCFTCCSD, onsite_thc
