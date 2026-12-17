"""Regression tests for exact spin-block overlap products and metric screening."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.sparse import diags
from scipy.sparse import linalg as spla

from pyscf.ftcc import THCFTCCSD, onsite_thc
from pyscf.ftcc.greens.projection import ProjectionGF, IndefiniteMetricError


def projection(L=3, **kwargs):
    # Unequal spin populations, a rotated 1-RDM and all allowed spin blocks.
    rng = np.random.default_rng(71)
    m = 2*L
    cc = THCFTCCSD(np.eye(L), *onsite_thc([1.] + [0.]*(L-1)), T=1., ngrid=5)
    gamma = np.zeros((m, m))
    for start in (0, L):
        q, _ = np.linalg.qr(rng.normal(size=(L, L)))
        gamma[start:start+L, start:start+L] = (q*rng.uniform(.1, .9, L)) @ q.T
    spin = np.arange(m)//L
    pairs = spin[:, None] + spin
    lam = rng.normal(size=(m,)*4) * (pairs[:, :, None, None] == pairs)
    lam -= lam.swapaxes(0, 1)
    lam -= lam.swapaxes(2, 3)
    lam += lam.transpose(2, 3, 0, 1)
    d = np.einsum('pr,qs->pqrs', gamma, gamma)
    return ProjectionGF(cc, (gamma, d - d.swapaxes(2, 3) + .001*lam), log=lambda *_: None, **kwargs)


@pytest.mark.parametrize('L', [1, 3, 4])
def test_packed_metric(L):
    pg = projection(L)
    n = len(pg.bas)
    assert pg.compiled_nbytes() == 0
    got = pg.S_matvec(np.eye(n))
    assert pg.S is None
    assert pg.compiled_nbytes() > 0
    pg.build(('S',))
    assert_allclose(got, pg.S, atol=1e-12, rtol=0)
    assert_allclose(got, got.T, atol=1e-14, rtol=0)
    x = np.random.default_rng(11).normal(size=(n, 6))
    for v in (x[:, 1], x[:, ::2], x[:, :1]):
        assert_allclose(pg.S_matvec(v), pg.S @ v, atol=1e-12, rtol=0)
    keep, _, sop, _ = pg._iterative_space(.25)
    assert_allclose(sop(x[keep]), pg._TK.T @ pg.S @ (pg._TK @ x[keep]), atol=1e-12, rtol=0)


@pytest.mark.parametrize('options', [{'cache_memory': 0}, {'cache_cap': 3}])
def test_metric_fallback(options):
    pg = projection(**options)
    x = np.random.default_rng(5).normal(size=len(pg.bas))
    pg.build(('S',))
    assert_allclose(pg.S_matvec(x), pg.S @ x, atol=1e-12)
    assert pg._spin_metric is None
    if 'cache_memory' in options:
        assert pg.compiled_nbytes() == 0


def test_retry_metric_screening(monkeypatch):
    pg = projection()
    n = 256
    g = np.linspace(.5, 1.5, n)
    mu = np.r_[[-.3]*2, 1e-10, np.ones(n-3)]
    sop = lambda y: (g*mu)[:, None]*y
    blocks = []

    def eigensolve(op, x, **kw):
        k = x.shape[1]
        blocks.append(k)
        assert kw['tol'] == 1e-10
        vec = np.eye(n, k)/np.sqrt(g[:, None])
        if len(blocks) == 1:
            vec[5, 0] = .01  # deliberate residual failure
        return mu[:k], vec

    monkeypatch.setattr(spla, 'lobpcg', eigensolve)
    q = pg._deflation(g, sop, 1e-8, G=diags(g), max_frac=.1)
    assert len(blocks) == 2 and blocks[1] > blocks[0]
    assert_allclose(q.T @ (g[:, None]*q), np.eye(3), atol=1e-12)
    assert_allclose(q @ (q.T*g), np.diag(mu < 1e-8), atol=1e-12)
    with pytest.raises(IndefiniteMetricError, match='deflate=True'):
        pg._deflation(g, sop, 1e-8, deflate=False)


def test_screening_retry_limit(monkeypatch):
    pg = projection()
    attempts = []

    def fail(op, x, **kw):
        attempts.append(x.shape[1])
        if len(attempts) == 1:
            raise np.linalg.LinAlgError('singular subspace')
        return np.full(x.shape[1], np.nan), x

    monkeypatch.setattr(spla, 'lobpcg', fail)
    with pytest.raises(IndefiniteMetricError, match='did not converge'):
        pg._deflation(np.ones(256), lambda x: x, 1e-8)
    assert len(attempts) == 3
    assert np.all(np.diff(attempts) > 0)


def test_screening_initial_dimension(monkeypatch):
    pg = projection(4)
    with pytest.raises(ValueError, match='deflate_nev'):
        pg.poles_lanczos([0], kmax=1, deflate_nev=0)

    def eigensolve(op, x, **kw):
        assert x.shape[1] == 12 + 4
        # Solve the small test problem exactly for the requested block.
        from scipy.linalg import eigh
        n = len(x)
        return eigh(op @ np.eye(n), kw['B'].toarray(), subset_by_index=[0, x.shape[1]-1])

    monkeypatch.setattr(spla, 'lobpcg', eigensolve)
    pg.poles_lanczos([0], kmax=1, deflate_nev=12)
    assert pg.S is None and pg.M is None


@pytest.mark.parametrize('metric', ['raw', 'gaussian', None])
def test_adaptive_projected_inverse(metric):
    from pyscf.ftcc.greens._spectral import adaptive_pinv

    rng = np.random.default_rng(4)
    n = 148
    d = np.geomspace(.05, 1., n)
    g = d if metric == 'gaussian' else np.ones(n)
    q = None
    if metric is None:
        proj = dual = lambda x: x
    else:
        q = np.linalg.qr(rng.normal(size=(n, 3)))[0]/np.sqrt(g[:, None])
        gq = g[:, None]*q
        proj = lambda x: x - q @ (gq.T @ x)
        dual = lambda x: x - gq @ (q.T @ x)
    # Many outliers, including small positive modes on the retained space.
    a = np.linalg.qr(rng.normal(size=(n, n)))[0]*np.sqrt(d[:, None])
    s = (a*np.geomspace(.002, 3., n)) @ a.T
    sop = lambda x: dual(s @ proj(x))
    base = lambda x: proj(dual(x)/d[:, None])
    args = sop, base, proj, dual, d, q, ProjectionGF._pcg, 1e-10
    with pytest.warns(UserWarning, match='pilot missed'):
        adaptive_pinv(*args, max_rank=5)
    apply, info = adaptive_pinv(*args, max_rank=n)
    assert info['width'] > 64 and info['rank'] > 0
    assert info['residuals'][-1] < 1e-10
    b = dual(rng.normal(size=(n, 3)))
    b[:, 2] = 0.
    x, its, _ = ProjectionGF._pcg(sop, apply, b, 1e-10, 100, d)
    assert its.max() <= 16 and its[-1] == 0
    assert_allclose(sop(x), b, atol=1e-9, rtol=0)
    assert_allclose(proj(x), x, atol=1e-11)
    h = b.T @ apply(b)
    assert_allclose(h, h.T, atol=1e-10)
    assert np.linalg.eigvalsh(h[:2, :2]).min() > 0


def test_adaptive_lanczos():
    pg = projection(3)
    grid = np.linspace(-5, 5, 41)
    kw = dict(sites=[0, 1], method='lanczos', kmax=8, prune_tol=.15)
    with pytest.raises(ValueError, match='pcg_precond'):
        pg.kernel(grid, pcg_precond='invalid', **kw)
    with pytest.raises(ValueError, match='pcg_max_rank'):
        pg.kernel(grid, pcg_max_rank=0, **kw)
    expected = pg.kernel(grid, **kw)
    assert not pg.pcg_info['residuals']
    result = pg.kernel(grid, pcg_precond='adaptive', **kw)
    assert pg.pcg_info['residuals'][-1] <= 1e-10
    assert pg.pcg_info['max_relres'] < 1e-9
    assert len(pg.cg_iters) == 7 and pg.S is None and pg.M is None
    assert_allclose(result, expected, atol=1e-8)


def test_adaptive_diagonal_suffices():
    from pyscf.ftcc.greens._spectral import adaptive_pinv

    d = np.linspace(.1, 1., 100)
    identity = lambda x: x
    base = lambda x: x/d[:, None]
    sop = lambda x: x*d[:, None]
    apply, info = adaptive_pinv(sop, base, identity, identity, d, None, ProjectionGF._pcg, 1e-10, 32)
    assert apply is base
    assert info['width'] == info['rank'] == 0
    assert len(info['residuals']) == 1


def test_regularized_screening_inverse():
    from pyscf.ftcc.greens._spectral import screening_pinv

    n = 71
    rng = np.random.default_rng(91)
    d = np.linspace(.1, 1., n)
    g = diags(d[::-1])
    u = np.linalg.qr(rng.normal(size=(n, n)))[0]
    e = np.r_[-3., -.001, .001, np.linspace(.3, 4., n-3)]
    a = np.sqrt(d[:, None])*u
    s = (a*e) @ a.T + .01*g.toarray()
    apply, info = screening_pinv(lambda x: s @ x, d, g, .01, n, None)
    assert info['estimate'] == 2
    b = apply(np.eye(n))
    expected = u/np.sqrt(d[:, None])
    assert_allclose(b, (expected/np.maximum(abs(e), .05)) @ expected.T, atol=1e-11)
    assert np.linalg.eigvalsh(b).min() > 0


def test_screening_adaptive_width():
    from pyscf.ftcc.greens._spectral import screening_pinv

    n = 156
    d = np.linspace(.1, 1., n)
    g = diags(d)
    base, info = screening_pinv(lambda x: d[:, None]*x, d, g, 1e-8, 100, .8)
    assert info['width'] == 0
    assert_allclose(base(d[:, None]), 1.)
    sig = np.r_[np.full(50, 3.), np.ones(n-50)]
    sop = lambda x: (sig*d)[:, None]*x
    with pytest.warns(UserWarning, match='reached width'):
        _, info = screening_pinv(sop, d, g, 1e-8, 23, .8)
    assert info['width'] == 23 and info['tail'][-1] > .8
    apply, info = screening_pinv(sop, d, g, 1e-8, 100, .8)
    assert info['width'] == 64 and info['tail'][-1] < .8
    assert_allclose(apply((sig*d)[:, None]), 1., atol=1e-6)


@pytest.mark.parametrize('mode', ['spectral', 'adaptive'])
@pytest.mark.parametrize('raw', [True, False])
def test_spectral_deflation(mode, raw):
    pg = projection()
    n = 180
    d = np.linspace(.5, 1., n)
    g = d[::-1] if raw else d
    mu = np.r_[-.3, -.01, 5e-9, np.linspace(.9, 1., n-3)]
    sop = lambda x: (g*mu)[:, None]*x
    q = pg._deflation(d, sop, 1e-8, G=diags(g) if raw else None, max_frac=.1, lobpcg_precond=mode)
    assert pg.lobpcg_info['width'] > 0
    assert pg.lobpcg_info['blocks']
    assert_allclose(q @ (q.T*g), np.diag(mu < 1e-8), atol=1e-8)


def test_lobpcg_options():
    pg = projection(4)
    for key, value in [('lobpcg_precond', 'invalid'), ('lobpcg_sketch_tol', 0.), ('lobpcg_max_rank', -1)]:
        with pytest.raises(ValueError, match=key):
            pg.poles_lanczos([0], kmax=1, **{key: value})
    pg.poles_lanczos([0], kmax=2, lobpcg_precond='adaptive', pcg_precond='adaptive')
    assert pg.lobpcg_info['tail'] and pg.lobpcg_info['blocks']
    assert pg.pcg_info['max_relres'] < 1e-9
    assert pg.S is None and pg.M is None


def test_kernel_solver_selection(monkeypatch):
    from unittest.mock import Mock

    pg = projection()
    poles = [(np.array([0.]), np.array([1.]))]
    dense = Mock(return_value=poles)
    lanczos = Mock(return_value=poles)
    monkeypatch.setattr(pg, 'poles_dense', dense)
    monkeypatch.setattr(pg, 'poles_lanczos', lanczos)
    pg.L = 10
    pg.kernel([0.], sites=[0])
    dense.assert_called_once_with([0])
    lanczos.assert_not_called()
    pg.kernel([0.], method='lanczos', sites=[1], metric='dense')
    lanczos.assert_called_once_with([1], metric='dense')

    pg.L = 11
    pg.kernel([0.], sites=[0], kmax=40)
    lanczos.assert_called_with([0], kmax=40, lobpcg_precond='adaptive', pcg_precond='adaptive')
    pg.kernel([0.], method='auto', pcg_precond='diagonal')
    lanczos.assert_called_with(None, lobpcg_precond='adaptive', pcg_precond='diagonal')
    pg.kernel([0.], lobpcg_precond='spectral')
    lanczos.assert_called_with(None, lobpcg_precond='spectral', pcg_precond='adaptive')
    pg.kernel([0.], metric='cholesky')
    lanczos.assert_called_with(None, metric='cholesky')
    pg.kernel([0.], method='dense', sites=[1])
    dense.assert_called_with([1])
    with pytest.raises(ValueError, match='method'):
        pg.kernel([0.], method='invalid')
