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


def test_poisson_loss_on_a_3x3_map_uses_the_single_interior_pixel():
    psi = torch.zeros(1, 1, 3, 3)
    psi[..., 1, 1] = 1.0  # interior Laplacian = 0+0+0+0 - 4*1 = -4
    kappa = torch.zeros_like(psi)
    kappa[..., 1, 1] = -2.0  # 2 kappa = -4 at the centre
    kappa[..., 0, 0] = 50.0  # border value, must be ignored
    assert Physics().poisson_loss(psi, kappa).item() < 1e-12
    kappa[..., 1, 1] = 0.0
    assert Physics().poisson_loss(psi, kappa).item() == pytest.approx(16.0)


@pytest.mark.parametrize("shape", [(2, 5), (5, 2), (2, 2), (1, 1)])
def test_poisson_loss_rejects_maps_without_an_interior(shape):
    psi = torch.zeros(1, 1, *shape)
    with pytest.raises(ValueError, match="at least 3x3"):
        Physics().poisson_loss(psi, torch.zeros_like(psi))


@pytest.mark.parametrize("shape", [(2, 5), (5, 2)])
def test_laplacian_keeps_the_input_shape_for_small_maps(shape):
    # laplacian_2d itself has no size restriction; only poisson_loss needs an interior.
    field = torch.ones(1, 1, *shape)
    lap = Physics().laplacian_2d(field)
    assert lap.shape == field.shape
    assert torch.isfinite(lap).all()


def test_laplacian_border_reflects_the_zero_padding():
    # A constant field has zero Laplacian, but each missing neighbour at the
    # border counts as 0: edges give -1, corners give -2.
    lap = Physics().laplacian_2d(torch.ones(1, 1, 4, 4))[0, 0]
    assert torch.allclose(lap[1:-1, 1:-1], torch.zeros(2, 2))
    assert lap[0, 1].item() == pytest.approx(-1.0)
    assert lap[0, 0].item() == pytest.approx(-2.0)


def test_laplacian_preserves_dtype():
    field = torch.zeros(1, 1, 5, 5, dtype=torch.float64)
    assert Physics().laplacian_2d(field).dtype == torch.float64
