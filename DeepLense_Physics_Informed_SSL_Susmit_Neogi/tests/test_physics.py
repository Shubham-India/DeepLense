"""Numerical checks for ssl_components.utils.Physics.

Run from the project directory:  python -m pytest tests -q
"""
import pytest
import torch

from ssl_components.utils import Physics


def _quadratic_potential(n=16):
    # psi = x^2 + y^2 in pixel units, so the exact Laplacian is 4 everywhere
    # and the exact gradient is (2x, 2y).
    coords = torch.arange(n, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    return (xx**2 + yy**2)[None, None], xx, yy


def test_laplacian_of_quadratic_is_four_in_the_interior():
    psi, _, _ = _quadratic_potential()
    lap = Physics().laplacian_2d(psi)
    assert lap.shape == psi.shape
    # The border is affected by zero padding, so only the interior is checked.
    assert torch.allclose(lap[..., 1:-1, 1:-1], torch.full_like(lap[..., 1:-1, 1:-1], 4.0), atol=1e-4)


def test_poisson_loss_is_zero_when_kappa_matches_the_potential():
    psi, _, _ = _quadratic_potential()
    kappa = torch.full_like(psi, 2.0)  # nabla^2 psi = 2 kappa = 4
    assert Physics().poisson_loss(psi, kappa).item() < 1e-6


def test_poisson_loss_ignores_the_zero_padded_border():
    # A potential that is not zero at the frame edge must not be penalised
    # just because the stencil sees zero padding there.
    psi, _, _ = _quadratic_potential()
    wrong_kappa = torch.full_like(psi, 2.0)
    wrong_kappa[..., 0, :] = 100.0  # border values are not part of the constraint
    wrong_kappa[..., -1, :] = 100.0
    wrong_kappa[..., :, 0] = 100.0
    wrong_kappa[..., :, -1] = 100.0
    assert Physics().poisson_loss(psi, wrong_kappa).item() < 1e-6


def test_poisson_loss_detects_a_wrong_kappa():
    psi, _, _ = _quadratic_potential()
    kappa = torch.full_like(psi, 1.0)  # 2 kappa = 2, but nabla^2 psi = 4
    assert Physics().poisson_loss(psi, kappa).item() == pytest.approx(4.0, rel=1e-4)


def test_poisson_loss_gradient_reaches_the_potential():
    psi, _, _ = _quadratic_potential()
    psi.requires_grad_(True)
    Physics().poisson_loss(psi, torch.zeros_like(psi)).backward()
    assert psi.grad is not None and psi.grad.abs().sum() > 0


def test_potential_gradient_matches_analytic_gradient():
    psi, xx, yy = _quadratic_potential()
    ax, ay = Physics.potential_gradient(psi)
    assert torch.allclose(ax[..., 1:-1, 1:-1], (2 * xx)[None, None][..., 1:-1, 1:-1], atol=1e-4)
    assert torch.allclose(ay[..., 1:-1, 1:-1], (2 * yy)[None, None][..., 1:-1, 1:-1], atol=1e-4)


def test_substructure_sparsity_loss_is_callable_on_an_instance():
    kappa = torch.ones(2, 1, 4, 4)
    smooth = torch.zeros(2, 1, 4, 4)
    assert Physics().substructure_sparsity_loss(kappa, smooth).item() == pytest.approx(1.0)
