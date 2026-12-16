"""Half-filled open Hubbard chain with exact on-site THC and dense FT-CCSD amplitudes.

H = -t sum_{<ij>,s} (c^+_{is} c_{js} + h.c.) + U sum_i n_{i,up} n_{i,down}.
Energies and temperature are in units of the hopping, with k_B = 1.
"""

import numpy as np
from pyscf import ftcc


if __name__ == '__main__':
    nsites = 4
    t, U, T = 1.0, 2.0, 0.5
    hopping = np.diag(np.full(nsites - 1, -t), k=1)
    h = hopping + hopping.T

    # Every site interacts, so X is the identity and Z = U I.
    X, Z = ftcc.onsite_thc(np.full(nsites, U))
    # mu fixes half filling. The Hartree shift sets the one-body reference F0.
    cc = ftcc.THCFTCCSD(h, X, Z, T=T, mu=U/2, shift=np.diag(Z)/2, ngrid=33)
    omega = cc.kernel()
    cc.solve_lambda()
    gamma, gamma2 = cc.rdm12()

    # The input spin-orbital basis lists all up sites followed by all down sites.
    up = np.arange(nsites)
    down = up + nsites
    density = gamma[up, up] + gamma[down, down]
    docc = gamma2[up, down, up, down]

    print(f'THC rank = {X.shape[1]}, grand potential = {omega:.10f}')
    print('Site    <n>          <n_up n_down>')
    for i in up:
        print(f'{i:4d}    {density[i]:.8f}   {docc[i]:.8f}')
