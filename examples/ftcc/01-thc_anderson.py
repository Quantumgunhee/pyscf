"""Particle-hole symmetric single-impurity Anderson model with FT-CCSD.

Site 0 has energy -U/2 and repulsion U. The remaining sites form a free
bath with spin-independent hybridization. Energies use k_B = 1.
"""

import numpy as np
from pyscf import ftcc
from pyscf.ftcc.greens import ProjectionGF


if __name__ == '__main__':
    U, T = 4.0, 0.5
    bath = np.array([-1.0, 0.0, 1.0])
    hybridization = np.array([0.6, 0.6, 0.6])
    h = np.diag(np.r_[-U/2, bath])
    h[0, 1:] = h[1:, 0] = hybridization

    # Only site 0 contributes a THC column, independent of the bath size.
    X, Z = ftcc.onsite_thc(np.r_[U, np.zeros(bath.size)])
    # The single reference shift cancels the impurity level in F0.
    cc = ftcc.THCFTCCSD(h, X, Z, T=T, mu=0.0, shift=[U/2], ngrid=33)
    omega = cc.kernel()
    cc.solve_lambda()
    gamma = cc.rdm1()
    down = len(h)  # Spin-down partner of impurity site 0.
    occupancy = gamma[0, 0] + gamma[down, down]
    docc = cc.double_occupancy(0)  # Direct local response avoids the full 2-RDM.
    print(f'THC rank = {X.shape[1]}, grand potential = {omega:.10f}')
    print(f'Impurity occupancy = {occupancy:.8f}, double occupancy = {docc:.8f}')

    # ProjectionGF uses the full 2-RDM and retains the THC interaction factors.
    # The default uses full diagonalization here. Above 10 sites it switches
    # to iterative Lanczos with adaptive LOBPCG and PCG preconditioners.
    frequencies = np.linspace(-6.0, 6.0, 601)
    gf = ProjectionGF(cc)
    spectrum = gf.kernel(frequencies, eta=0.1, sites=[0])
    print(f'Impurity spin-up spectral density at zero frequency = {spectrum[len(frequencies)//2]:.8f}')
