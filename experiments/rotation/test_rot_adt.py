"""CPU-only activation transport and gradient-direction tests (2026-12-03).
Usage: /usr/bin/python3 test_rot_adt.py
"""
from pathlib import Path
import tempfile
import numpy as np
import torch
from rot_adt import Moments, gamma_signal, add_updates
from rot_vstar import principal_direction, write_vstar, kl_loss
from rot_common import apply_edit, restore_edit


def test_ridge():
    rng = np.random.default_rng(31)
    h = torch.tensor(rng.normal(size=(700, 12)) + 2., dtype=torch.float64)
    planted = torch.tensor(rng.normal(size=12), dtype=torch.float64)
    gamma = h @ planted + 1.3
    fit = Moments(12)
    for ii in np.array_split(np.arange(500), 7):
        fit.add(h[ii], gamma[ii])
    c, b, ridge = fit.solve(1e-10)
    assert torch.max(torch.abs(c - planted)) < 1e-8 and abs(float(b) - 1.3) < 1e-7
    c0, b0, _ = fit.solve(0.)
    design = torch.cat([h[:500], torch.ones(500, 1)], dim=1)
    ls = torch.linalg.lstsq(design, gamma[:500]).solution
    assert torch.allclose(torch.cat([c0, b0[None]]), ls, atol=1e-10, rtol=1e-10)
    diag = Moments(12)
    diag.add(h[500:], gamma[500:])
    assert diag.r2(c, b) > .999999999 and diag.r2(c, 0.) < diag.r2(c, b)
    # Nonzero ridge is relative to the centred trace and agrees with direct solve.
    hc, gc = h[:500] - h[:500].mean(0), gamma[:500] - gamma[:500].mean()
    c1, _, r1 = fit.solve(.1)
    expected_ridge = .1 * (hc.T @ hc).trace() / 12
    assert abs(r1 - float(expected_ridge)) < 1e-9
    assert torch.allclose(c1, torch.linalg.solve(hc.T @ hc + expected_ridge * torch.eye(12), hc.T @ gc))


def test_gamma():
    torch.manual_seed(4)
    W = torch.randn(9, 17, dtype=torch.float64)
    u = torch.randn(9, dtype=torch.float64); u /= u.norm()
    cols = np.array([1, 4, 8, 10])
    a = -.5 * (u @ W[:, cols])
    E = W.clone(); E[:, cols] += torch.outer(u, a)
    h = torch.randn(30, 17, dtype=torch.float64)
    gamma = gamma_signal(h, cols, a)
    delta = h @ (E - W).T
    assert torch.allclose(gamma, delta @ u, atol=1e-12)
    assert torch.allclose(delta, gamma[:, None] * u, atol=1e-12)


def test_sign():
    gradients = torch.tensor([[2., 0.], [1., 0.], [3., 0.]], dtype=torch.float64)
    v, top, share = principal_direction(gradients.T @ gradients, gradients.sum(0))
    assert float(v @ gradients.sum(0)) < 0 and top == 14. and share == 1.
    # L(x)=sum_i .5||x+g_i||^2. Adding epsilon*v descends; subtracting ascends.
    def loss(x):
        return .5 * (gradients + x).square().sum()
    assert loss(.001 * v) < loss(torch.zeros(2)) < loss(-.001 * v)
    W = torch.tensor([[1., 2.], [3., 4.]])
    old = W.clone()
    original, _ = apply_edit(W, v.float(), np.array([0, 1]), .5)
    plus = W.clone(); restore_edit(W, np.array([0, 1]), original)
    original, _ = apply_edit(W, -v.float(), np.array([0, 1]), .5)
    assert torch.equal(W, plus)
    restore_edit(W, np.array([0, 1]), original)
    assert torch.equal(W, old)


def test_npz():
    rng = np.random.default_rng(8)
    arrays = {}
    for s in (15, 19):
        arrays.update({'u_map_%d' % s: rng.normal(size=(3, 7)),
                       'r_src_%d' % s: rng.normal(size=(2, 5)),
                       'r_map_%d' % s: rng.normal(size=(2, 3, 7)),
                       'l_write_%d' % s: rng.normal(size=(3, 7)),
                       'l_read_%d' % s: rng.normal(size=(3, 7)),
                       'lr_write_%d' % s: rng.normal(size=(2, 3, 7)),
                       'lr_read_%d' % s: rng.normal(size=(2, 3, 7))})
    v = rng.normal(size=(3, 7)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'vstar.npz'
        write_vstar(path, arrays, v)
        with np.load(path) as saved:
            assert set(saved.files) == set(arrays)
            for key in arrays:
                assert saved[key].shape == arrays[key].shape
                assert np.array_equal(saved[key], v if key.startswith('u_map_') else arrays[key])


def test_target_gradient():
    # The imported KL is differentiable only through p_edit, with q fixed.
    torch.manual_seed(10)
    h = torch.randn(4, 5, requires_grad=True)
    W = torch.randn(19, 5)
    U = torch.tensor([[1, 4, -1]] * 4)
    d = torch.tensor([[.3, -.2, 0.]] * 4)
    actual = kl_loss(h, h.detach(), W, U, d)
    g = torch.autograd.grad(actual, h)[0]
    x = h.detach().clone().requires_grad_()
    lp = (x @ W.T).log_softmax(-1)
    qlog = lp.detach().double().clone()
    for i in range(4):
        qlog[i, U[i, :2]] += d[i, :2].double()
    qlog -= qlog.logsumexp(-1, keepdim=True)
    brute = (qlog.exp() * (qlog - lp.double())).sum()
    gb = torch.autograd.grad(brute, x)[0]
    assert abs(float((actual - brute).detach())) < 1e-6
    assert torch.allclose(g, gb, atol=1e-6, rtol=1e-5)


def test_joint_update():
    from types import SimpleNamespace
    W = torch.randn(4, 6).to(torch.bfloat16)
    base = W.clone()
    model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(down_proj=SimpleNamespace(weight=W)))]))
    v, c = torch.randn(4), torch.randn(6)
    stats = add_updates(model, [(0, v, c, 2.), (0, v, c, -.5)])
    assert torch.equal(W, (base.float() + 1.5 * torch.outer(v, c)).to(W.dtype))
    assert len(stats) == 1


if __name__ == '__main__':
    for test in (test_ridge, test_gamma, test_sign, test_npz, test_target_gradient, test_joint_update):
        test()
        print(test.__name__, 'PASSED', flush=True)
    print('ALL TESTS PASSED')
