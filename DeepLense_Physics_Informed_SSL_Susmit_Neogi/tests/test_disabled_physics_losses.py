"""Zero-weight terms in experiments/pretraining/train.py::physics_reconstruction_loss.

Run from the project directory:  python -m pytest tests -q

train.py builds its datasets when it is imported, so the `train` fixture imports it from a temporary
working directory that holds a one-file synthetic data/Model_I/{train,val} folder. The model is the
real LensModel at a small width; `outputs_with` can add a value to one pixel of psi or kappa.
"""
import copy
import importlib
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ssl_components.model import LensModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEIGHT_NAMES = ['REC_WEIGHT', 'RAW_REC_WEIGHT', 'POISSON_WEIGHT', 'CURL_WEIGHT',
                'SMOOTH_PSI_WEIGHT', 'SMOOTH_KAPPA_WEIGHT', 'POS_KAPPA_WEIGHT']


@pytest.fixture(scope='module')
def train(tmp_path_factory):
    work_dir = tmp_path_factory.mktemp('pretraining')
    for split in ('train', 'val'):
        split_dir = work_dir / 'data' / 'Model_I' / split
        split_dir.mkdir(parents=True)
        np.save(split_dir / '0.npy', np.ones((64, 64), dtype=np.float32))
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(PROJECT_ROOT))
        patch.chdir(work_dir)
        return importlib.import_module('experiments.pretraining.train')


class SmallLensModel(LensModel):
    """LensModel(64, 16, 1) with embed_dim 32; adds `value` to pixel (0, 0, 10, 10) of `target`."""

    def __init__(self, target=None, value=0.0):
        torch.manual_seed(0)
        super().__init__(64, 16, 1, embed_dim=32, num_heads=2)
        self.target, self.value = target, value

    def forward(self, x):
        feature_map, latent, psi, kappa, image_recon, raw_recon = super().forward(x)
        if self.target is not None:
            delta = torch.zeros_like(psi)
            delta[0, 0, 10, 10] = self.value
            if self.target == 'psi':
                psi = psi + delta
            else:
                kappa = kappa + delta
        return feature_map, latent, psi, kappa, image_recon, raw_recon


def make_batch(dtype=torch.float32):
    generator = torch.Generator().manual_seed(1)
    preprocessed = torch.rand(2, 1, 64, 64, generator=generator, dtype=dtype)
    raw = torch.randn(2, 1, 64, 64, generator=generator, dtype=dtype)
    return preprocessed, raw


def set_weights(monkeypatch, train, **weights):
    for name in WEIGHT_NAMES:
        monkeypatch.setattr(train, name, weights.get(name, 0))


# --- A. numerical correctness ----------------------------------------------------------------------

@pytest.mark.parametrize('target, value', [
    ('psi', float('nan')),
    ('psi', float('inf')),
    ('psi', 1e20),           # finite, but the real curl and Poisson terms overflow float32
    ('kappa', float('nan')),
    ('kappa', -float('inf')),
    ('kappa', -1e20),        # finite, but relu(-kappa) ** 2 overflows float32
], ids=['psi-nan', 'psi-inf', 'psi-1e20', 'kappa-nan', 'kappa-minus-inf', 'kappa-minus-1e20'])
def test_disabled_terms_do_not_make_a_finite_loss_non_finite(train, target, value):
    loss = train.physics_reconstruction_loss(SmallLensModel(target, value), make_batch())
    assert torch.isfinite(loss)


def test_disabled_terms_are_not_called(train, monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError('a zero-weight loss term was evaluated')

    monkeypatch.setattr(train.physics, 'poisson_loss', must_not_run)
    monkeypatch.setattr(train.physics, 'deflection_consistency_loss', must_not_run)
    monkeypatch.setattr(train, 'total_variation', must_not_run)
    loss = train.physics_reconstruction_loss(SmallLensModel(), make_batch())
    assert torch.isfinite(loss)


def test_enabled_non_finite_term_stays_visible(train, monkeypatch):
    monkeypatch.setattr(train, 'CURL_WEIGHT', 1.0)
    loss = train.physics_reconstruction_loss(SmallLensModel('psi', float('inf')), make_batch())
    assert not torch.isfinite(loss)


def test_all_weights_zero_is_rejected(train, monkeypatch):
    set_weights(monkeypatch, train)
    with pytest.raises(ValueError, match='All pretraining loss weights are zero'):
        train.physics_reconstruction_loss(SmallLensModel(), make_batch())


# --- B. the value of the loss is unchanged ---------------------------------------------------------

def test_default_loss_is_the_weighted_reconstruction_loss(train):
    model = SmallLensModel()
    preprocessed, raw = batch = make_batch()
    _, _, _, _, image_recon, raw_recon = model(preprocessed)
    expected = 1.0 * F.mse_loss(image_recon, preprocessed) + 0.1 * F.mse_loss(raw_recon, raw)
    assert torch.equal(train.physics_reconstruction_loss(model, batch), expected)


@pytest.mark.parametrize('weights', [
    dict(REC_WEIGHT=1.0, POISSON_WEIGHT=0.3, SMOOTH_KAPPA_WEIGHT=0.2),
    dict(REC_WEIGHT=1.0, RAW_REC_WEIGHT=0.1, POISSON_WEIGHT=0.5, CURL_WEIGHT=2.0,
         SMOOTH_PSI_WEIGHT=0.25, SMOOTH_KAPPA_WEIGHT=0.125, POS_KAPPA_WEIGHT=4.0),
], ids=['mixed', 'all-enabled'])
def test_enabled_terms_keep_their_formulas(train, monkeypatch, weights):
    set_weights(monkeypatch, train, **weights)
    model = SmallLensModel()
    preprocessed, raw = batch = make_batch()
    _, _, psi, kappa, image_recon, raw_recon = model(preprocessed)
    terms = {
        'REC_WEIGHT': F.mse_loss(image_recon, preprocessed),
        'RAW_REC_WEIGHT': F.mse_loss(raw_recon, raw),
        'POISSON_WEIGHT': train.physics.poisson_loss(psi, kappa),
        'CURL_WEIGHT': train.physics.deflection_consistency_loss(psi),
        'SMOOTH_PSI_WEIGHT': train.total_variation(psi),
        'SMOOTH_KAPPA_WEIGHT': train.total_variation(kappa),
        'POS_KAPPA_WEIGHT': F.relu(-kappa).pow(2).mean(),
    }
    expected = sum(weights.get(name, 0) * term for name, term in terms.items())
    torch.testing.assert_close(train.physics_reconstruction_loss(model, batch), expected)


# --- C. gradients and the optimizer step -----------------------------------------------------------

def gradient(module):
    grads = [p.grad for p in module.parameters()]
    if all(g is None for g in grads):
        return 'none'
    return 'nonzero' if any(g is not None and g.any() for g in grads) else 'zero'


def test_default_loss_only_builds_gradients_for_the_decoders_it_uses(train):
    model = SmallLensModel()
    train.physics_reconstruction_loss(model, make_batch()).backward()
    assert gradient(model.image_decoder) == 'nonzero'
    assert gradient(model.raw_image_decoder) == 'nonzero'
    assert gradient(model.vit_encoder) == 'nonzero'
    assert gradient(model.convergence_decoder) == 'none'   # was 'zero' before the fix
    assert gradient(model.potential_decoder) == 'none'
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_shared_encoder_gradient_equals_the_reconstruction_only_gradient(train):
    model = SmallLensModel()
    reference = copy.deepcopy(model)
    preprocessed, raw = batch = make_batch()
    train.physics_reconstruction_loss(model, batch).backward()
    _, _, _, _, image_recon, raw_recon = reference(preprocessed)
    (1.0 * F.mse_loss(image_recon, preprocessed) + 0.1 * F.mse_loss(raw_recon, raw)).backward()
    for (name, p), q in zip(model.vit_encoder.named_parameters(), reference.vit_encoder.parameters()):
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            assert torch.equal(p.grad, q.grad), name


def test_enabled_physics_term_trains_its_decoders(train, monkeypatch):
    monkeypatch.setattr(train, 'POISSON_WEIGHT', 1.0)
    model = SmallLensModel()
    train.physics_reconstruction_loss(model, make_batch()).backward()
    assert gradient(model.convergence_decoder) == 'nonzero'
    assert gradient(model.potential_decoder) == 'nonzero'


def test_sgd_weight_decay_leaves_unused_decoders_unchanged(train):
    # Behaviour change: with a zero gradient, SGD's weight decay used to shrink these decoders every
    # step; with no gradient, SGD skips them. Decoders that the loss uses are updated as before.
    model = SmallLensModel()
    before = copy.deepcopy(model)
    optimiser = torch.optim.SGD(model.parameters(), lr=1e-3, weight_decay=1e-4)  # as in train.main
    optimiser.zero_grad(set_to_none=True)
    train.physics_reconstruction_loss(model, make_batch()).backward()
    optimiser.step()
    for p, q in zip(model.convergence_decoder.parameters(), before.convergence_decoder.parameters()):
        assert torch.equal(p, q)
    assert any(not torch.equal(p, q) for p, q in zip(model.image_decoder.parameters(),
                                                      before.image_decoder.parameters()))


# --- D. compatibility ------------------------------------------------------------------------------

def test_signature_dtype_and_device_are_preserved(train):
    assert list(inspect.signature(train.physics_reconstruction_loss).parameters) == ['model', 'batch']
    model = SmallLensModel().double()
    loss = train.physics_reconstruction_loss(model, make_batch(torch.float64))
    assert loss.dtype == torch.float64 and loss.device.type == 'cpu' and loss.dim() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA device')
def test_loss_stays_on_the_gpu(train):
    model = SmallLensModel().cuda()
    loss = train.physics_reconstruction_loss(model, tuple(t.cuda() for t in make_batch()))
    assert loss.device.type == 'cuda'
