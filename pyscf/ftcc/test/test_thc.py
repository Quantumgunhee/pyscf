"""Compare THCFTCCSD with independent dense spin-orbital FT-CCSD."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf.ftcc import FTGCCSD, FTHamiltonian, OneBodyReference, THCFTCCSD, onsite_thc, thc
from pyscf.ftcc.hamiltonian import anderson_impurity


def dense(h, x, z, shift, **kw):
    # General chemist -> physicist ordering, including same-spin exchange.
    n = len(h)
    eri = np.einsum('pP,qP,PQ,rQ,sQ->prqs', x, x, z, x, x)
    spin = np.zeros((2*n,)*4)
    for a in (slice(0, n), slice(n, 2*n)):
        for b in (slice(0, n), slice(n, 2*n)):
            spin[a, b, a, b] = eri
    ham = FTHamiltonian(np.kron(np.eye(2), h), spin - spin.swapaxes(2, 3), kw.pop('mu'))
    f0 = ham.h.copy()
    for s, row in enumerate(shift):
        sl = slice(s*n, (s+1)*n)
        f0[sl, sl] += (x*row) @ x.T
    return FTGCCSD(ham, ref=OneBodyReference(f0), verbose=0, **kw)


def problem(onsite):
    rng = np.random.default_rng(37)
    h = rng.normal(size=(3, 3))*0.2
    if onsite:
        x, z = onsite_thc([1.1, 0., -0.4])
    else:
        x = rng.normal(size=(3, 4))*0.5
        z = rng.normal(size=(4, 4))*0.32
        z = z + z.T
        z[0, 0] = 0.
    return h + h.T, x, z, rng.normal(size=(2, len(z)))*0.1


@pytest.mark.parametrize('onsite', [False, True])
def test_node(onsite):
    args = problem(onsite)
    kw = {'T': 0.8, 'mu': -0.13, 'ngrid': 3}
    cc = THCFTCCSD(*args[:3], shift=args[3], **kw)
    ref = dense(*args, **kw).setup()
    rng = np.random.default_rng(72)
    t1 = rng.normal(size=(6, 6))*0.13
    t2 = rng.normal(size=(6,)*4)*0.08
    t2 -= t2.swapaxes(0, 1)
    t2 -= t2.swapaxes(2, 3)
    for s, d in [(1, 0), (0, 1), (1, 1), (0, 0)]:
        a, b = s*t1, d*t2
        expected = ref._march_residual(ref._march_setup(0), [a[None], b[None]])
        for r, target in zip(cc.residual(a, b), expected):
            assert_allclose(r, target[0], atol=2e-13, rtol=2e-13)
        assert_allclose(cc.energy(a, b), ref._energy(np.stack([a]*3), np.stack([b]*3)), atol=2e-13)


def compare(cc, ref):
    assert_allclose(cc.kernel(), ref.kernel(), atol=2e-12, rtol=0)
    for key in ['omega0', 'omega1', 'omega_cc', 'T1', 'T2']:
        assert_allclose(getattr(cc, key), getattr(ref, key), atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize('onsite', [False, True])
def test_march(onsite):
    args = problem(onsite)
    kw = {'T': 0.7, 'mu': 0.11, 'ngrid': 9}
    compare(THCFTCCSD(*args[:3], shift=args[3], **kw), dense(*args, **kw))


@pytest.mark.parametrize('u', [0., 1.5])
def test_anderson(u):
    ham = anderson_impurity(u)
    x, z = onsite_thc([u, 0., 0., 0.])
    kw = {'T': 0.5, 'ngrid': 13}
    cc = THCFTCCSD(ham.h[:4, :4], x, z, shift=np.diag(z)/2, **kw)
    assert len(cc.pairs) == int(u != 0)
    f0 = ham.h + np.diag([u/2, 0., 0., 0.]*2)
    compare(cc, FTGCCSD(ham, ref=OneBodyReference(f0), verbose=0, **kw))


@pytest.mark.parametrize('backend', ['numpy', 'native'])
@pytest.mark.parametrize('onsite', [False, True])
def test_lambda(onsite, backend):
    if backend == 'native' and thc._native_library() is None:
        pytest.skip('libftcc built without THC kernels')
    args = problem(onsite)
    kw = {'T': 0.7, 'mu': 0.11, 'ngrid': 7}
    cc = THCFTCCSD(*args[:3], shift=args[3], backend=backend, **kw)
    ref = dense(*args, **kw)
    for x, y in zip(cc.solve_lambda(), ref.solve_lambda()):
        assert_allclose(x, y, atol=2e-12, rtol=2e-12)
    gamma, gamma2 = cc.rdm12()
    d1, d2 = ref.rdm12()
    assert_allclose(gamma, d1, atol=2e-12, rtol=2e-12)
    assert_allclose(gamma2, d2, atol=2e-12, rtol=2e-12)
    assert_allclose(cc.rdm1(), gamma, atol=2e-12, rtol=2e-12)
    for x in range(3):
        assert_allclose(cc.double_occupancy(x), d2[x, x+3, x, x+3], atol=2e-12, rtol=2e-12)


def test_adjoint_directional_derivative():
    # Include spin-off-diagonal components that are zero on a physical trajectory.
    h, x, z, shift = problem(False)
    cc = THCFTCCSD(h, x, z, T=0.9, shift=shift, ngrid=3)
    rng = np.random.default_rng(112)

    def random_pair():
        a = rng.normal(scale=0.1, size=(6, 6))
        b = rng.normal(scale=0.1, size=(6,)*4)
        b -= b.swapaxes(0, 1)
        b -= b.swapaxes(2, 3)
        return a, b

    a, b = random_pair()
    l1, l2 = random_pair()
    da, db = random_pair()
    cc.T1, cc.T2 = a[None], b[None]
    g1, g2 = cc._lambda_step(cc._lambda_setup(0), [l1[None], l2[None]])

    def lagrangian(step):
        t1, t2 = a + step*da, b + step*db
        r1, r2 = cc.residual(t1, t2)
        return -cc.energy(t1, t2) + np.vdot(l1, r1) + np.vdot(l2, r2)/4

    delta = 1e-5
    fd = (lagrangian(delta) - lagrangian(-delta))/(2*delta)
    assert_allclose(np.vdot(g1[0], da) + np.vdot(g2[0], db)/4, fd, rtol=1e-8, atol=1e-9)


def test_free_densities():
    h = np.diag([-0.6, 0.4])
    cc = THCFTCCSD(h, *onsite_thc([0., 0.]), T=0.5, mu=0.2, ngrid=6, quad='trap')
    n = 1/(1 + np.exp((np.diag(h)-0.2)/0.5))
    d1, d2 = cc.rdm12()
    assert_allclose(d1, np.diag(np.tile(n, 2)), atol=1e-14)
    assert_allclose(d2, np.einsum('pr,qs->pqrs', d1, d1) - np.einsum('ps,qr->pqrs', d1, d1), atol=1e-14)
    assert_allclose(cc.double_occupancy(0), n[0]**2, atol=1e-14)
    cc.kernel()
    assert cc.L1 is None and cc.L2 is None


def test_local_response_fixed_reference():
    # The derivative wrt a Hubbard U at fixed h and F0 is the double occupancy.
    h = np.array([[-0.7, 0.55], [0.55, 0.15]])

    def model(u):
        return THCFTCCSD(h, *onsite_thc([u, 0.]), T=0.75, shift=[0.7], ngrid=9)

    u, eps = 1.4, 1.e-4
    derivative = (model(u+eps).kernel() - model(u-eps).kernel())/(2*eps)
    assert_allclose(model(u).double_occupancy(0), derivative, atol=1.e-9, rtol=1.e-8)


def test_projection_gf():
    from pyscf.ftcc.greens import ProjectionGF

    ham = anderson_impurity(1., bath_levels=[0.])
    cc = THCFTCCSD(ham.h[:2, :2], *onsite_thc([1., 0.]), T=1., shift=[0.5], ngrid=9)
    ref = FTGCCSD(ham, 1., ref=OneBodyReference(ham.h + np.diag([0.5, 0.]*2)), ngrid=9, verbose=0)
    cc.solve_lambda()
    ref.solve_lambda()
    assert 'ham' not in vars(cc)
    w = np.linspace(-3., 3., 31)
    pg = ProjectionGF(cc)
    iterative = pg.kernel(w, sites=[0], method='lanczos', kmax=len(pg.bas), prune_tol=0.)
    assert pg.M is None and pg.S is None
    actual = pg.kernel(w, sites=[0])
    assert 'ham' not in vars(cc)
    assert_allclose(cc.ham.eri, ham.eri)
    assert_allclose(iterative, actual, atol=1e-9)
    expected = ProjectionGF(ref).kernel(w, sites=[0])
    assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)


def test_factorized_projection_products():
    """Nonorthogonal legs, same-spin exchange, spin-dependent orbitals and a batch."""
    from pyscf.ftcc.greens import ProjectionGF

    rng = np.random.default_rng(17)
    n = 3
    h = np.diag([-.3, .2, .5])
    x = rng.normal(size=(n, 2)) * .35
    z = np.array([[.8, -.4], [-.4, .6]])
    shift = np.array([[.1, -.2], [.3, .1]])
    kw = dict(T=1., mu=.12, ngrid=5)
    cc = THCFTCCSD(h, x, z, shift=shift, **kw)
    rdms = cc.rdm12()
    ref = ProjectionGF(dense(h, x, z, shift, **kw), rdms, log=lambda *_: None).build()
    pg = ProjectionGF(cc, rdms, log=lambda *_: None)
    assert 'V' not in pg.ev.T
    batch = rng.normal(size=(len(pg.bas), 2))
    assert_allclose(pg.M_matvec(batch), ref.M @ batch, atol=1e-11)
    assert_allclose(pg.M_matvec(batch[:, 0]), ref.M @ batch[:, 0], atol=1e-11)
    assert_allclose(pg.S_matvec(batch), ref.S @ batch, atol=1e-11)
    assert any(block.projections for key, block in pg._compiled.items() if key[0] == 'M')
    pg.build(('M',))
    assert_allclose(pg.M, ref.M, atol=1e-11)
    limited = ProjectionGF(cc, rdms, cache_memory=0, log=lambda *_: None)
    assert_allclose(limited.M_matvec(batch), ref.M @ batch, atol=1e-11)
    assert limited.compiled_nbytes() == 0
    assert 'ham' not in vars(cc)
