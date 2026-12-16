"""Fermi-Dirac and mean-field thermodynamic helpers (numerically stable for large |beta*(e - mu)|)."""
import numpy
from scipy.special import expit


def fermi(beta, e, mu):
    """occupation 1/(1 + exp(beta (e - mu))), to full relative precision also when it is tiny (the scaled FT-CC
    integrals need sqrt(n) and sqrt(1 - n) to relative precision: 0.5*(1 - tanh(x/2)) underflows to 0 for x > ~37)"""
    x = beta*(numpy.asarray(e, dtype=float) - mu)
    return expit(-x)


def fermi_v(beta, e, mu):
    """1 - fermi, to full relative precision"""
    x = beta*(numpy.asarray(e, dtype=float) - mu)
    return expit(x)


def grand_potential0(beta, e, mu):
    """-1/beta sum_p ln(1 + exp(-beta (e_p - mu)))"""
    x = -beta*(numpy.asarray(e, dtype=float) - mu)
    return -numpy.sum(numpy.logaddexp(0.0, x))/beta


def entropy0(beta, e, mu):
    n = fermi(beta, e, mu)
    with numpy.errstate(divide='ignore', invalid='ignore'):
        s = -(numpy.where(n > 0, n*numpy.log(n), 0.0) + numpy.where(n < 1, (1 - n)*numpy.log(1 - n), 0.0))
    return numpy.sum(s)


def D1(e):
    """D1[a, i] = e_a - e_i (all orbitals both particle and hole)"""
    return e[:, None] - e[None, :]


def D2(e):
    """D2[a, b, i, j] = e_a + e_b - e_i - e_j"""
    return e[:, None, None, None] + e[None, :, None, None] - e[None, None, :, None] - e[None, None, None, :]
