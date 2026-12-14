"""Checkpoint loading in experiments/classification/frozen_encoder.py.

Run from the project directory:  python -m pytest tests -q

Most tests replace frozen_encoder.LensModel with a narrow LensModel (embed_dim=32) so that checkpoints
are small; the loading code under test is the production function. One test uses the full-size model.
"""
import functools
import sys

import pytest
import torch

import experiments.classification.frozen_encoder as frozen_encoder
from ssl_components.model import LensModel

SmallLensModel = functools.partial(LensModel, embed_dim=32, num_heads=2)


@pytest.fixture
def small_model(monkeypatch):
    monkeypatch.setattr(frozen_encoder, 'LensModel', SmallLensModel)


def lens_model_state(seed=0, model_class=SmallLensModel, **kwargs):
    torch.manual_seed(seed)
    return model_class(64, 16, 1, **kwargs).state_dict()


def encoder_entries(state_dict):
    return {key: value for key, value in state_dict.items() if key.startswith('vit_encoder.')}


def save(tmp_path, payload, name='checkpoint.pt'):
    path = tmp_path / name
    torch.save(payload, path)
    return path


def assert_encoder_matches(encoder, state_dict):
    expected = {key[len('vit_encoder.'):]: value for key, value in encoder_entries(state_dict).items()}
    loaded = encoder.state_dict()
    assert loaded.keys() == expected.keys()
    for key, value in expected.items():
        assert torch.equal(loaded[key], value), key


# --- valid checkpoints -----------------------------------------------------------------------------

def test_raw_lens_model_state_dict_loads_exactly(small_model, tmp_path):
    state = lens_model_state()
    encoder = frozen_encoder.load_frozen_encoder(save(tmp_path, state), 'cpu')
    assert_encoder_matches(encoder, state)


def test_wrapped_model_state_dict_loads_exactly(small_model, tmp_path):
    state = lens_model_state()
    path = save(tmp_path, {'model_state_dict': state, 'epoch': 9})
    assert_encoder_matches(frozen_encoder.load_frozen_encoder(path, 'cpu'), state)


def test_missing_or_different_decoder_weights_do_not_reject_a_complete_encoder(small_model, tmp_path):
    state = encoder_entries(lens_model_state())
    state['image_decoder.0.weight'] = torch.zeros(1, 1, 1, 1)  # decoder of a different shape
    state['optimizer_step'] = torch.tensor(5)
    assert_encoder_matches(frozen_encoder.load_frozen_encoder(save(tmp_path, state), 'cpu'), state)


# --- checkpoints that must be rejected -------------------------------------------------------------

def test_missing_checkpoint_raises_and_names_the_opt_in(small_model, tmp_path):
    with pytest.raises(FileNotFoundError, match='--random-init'):
        frozen_encoder.load_frozen_encoder(tmp_path / 'absent.pt', 'cpu')


def test_directory_instead_of_file_raises(small_model, tmp_path):
    with pytest.raises(FileNotFoundError):
        frozen_encoder.load_frozen_encoder(tmp_path, 'cpu')


def test_incomplete_encoder_is_rejected(small_model, tmp_path):
    state = {key: value for key, value in lens_model_state().items()
             if not key.startswith('vit_encoder.transformer_blocks.2.')}
    with pytest.raises(RuntimeError, match='Missing key'):
        frozen_encoder.load_frozen_encoder(save(tmp_path, state), 'cpu')


def test_incompatible_encoder_shape_is_rejected(small_model, tmp_path):
    state = lens_model_state(model_class=LensModel, embed_dim=48, num_heads=2)
    with pytest.raises(RuntimeError, match='size mismatch'):
        frozen_encoder.load_frozen_encoder(save(tmp_path, state), 'cpu')


def test_encoder_with_extra_blocks_is_rejected(small_model, tmp_path):
    state = lens_model_state(model_class=SmallLensModel, depth=4)
    with pytest.raises(RuntimeError, match='Unexpected key'):
        frozen_encoder.load_frozen_encoder(save(tmp_path, state), 'cpu')


@pytest.mark.parametrize('payload', [
    {},
    {'model_state_dict': {}},
    {'conv1.weight': torch.zeros(64, 1, 7, 7), 'fc.weight': torch.zeros(3, 2048)},
], ids=['empty', 'empty-wrapped', 'unrelated-weights'])
def test_checkpoint_without_encoder_weights_is_rejected(small_model, tmp_path, payload):
    with pytest.raises(ValueError, match="no 'vit_encoder.' entries"):
        frozen_encoder.load_frozen_encoder(save(tmp_path, payload), 'cpu')


def test_bare_encoder_state_dict_is_rejected(small_model, tmp_path):
    state = {key[len('vit_encoder.'):]: value for key, value in encoder_entries(lens_model_state()).items()}
    with pytest.raises(ValueError, match="no 'vit_encoder.' entries"):
        frozen_encoder.load_frozen_encoder(save(tmp_path, state), 'cpu')


def test_non_mapping_checkpoint_is_rejected(small_model, tmp_path):
    with pytest.raises(TypeError, match='must contain a state_dict'):
        frozen_encoder.load_frozen_encoder(save(tmp_path, torch.zeros(3)), 'cpu')


def test_corrupt_file_reports_the_path(small_model, tmp_path):
    path = tmp_path / 'corrupt.pt'
    path.write_bytes(b'not a torch checkpoint')
    with pytest.raises(RuntimeError, match='Could not read encoder checkpoint .*corrupt.pt'):
        frozen_encoder.load_frozen_encoder(path, 'cpu')


# --- explicit random initialization ----------------------------------------------------------------

def test_random_init_never_reads_the_checkpoint(small_model, tmp_path, capsys):
    corrupt = tmp_path / 'corrupt.pt'
    corrupt.write_bytes(b'not a torch checkpoint')
    torch.manual_seed(0)
    encoder = frozen_encoder.load_frozen_encoder(corrupt, 'cpu', random_init=True)
    torch.manual_seed(0)
    assert_encoder_matches(encoder, SmallLensModel(64, 16, 1).state_dict())
    assert '--random-init' in capsys.readouterr().out


def test_cli_accepts_random_init_but_not_together_with_a_checkpoint(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['frozen_encoder.py', '--random-init'])
    assert frozen_encoder.parse_args().random_init is True
    monkeypatch.setattr(sys, 'argv', ['frozen_encoder.py'])
    assert frozen_encoder.parse_args().random_init is False
    monkeypatch.setattr(sys, 'argv', ['frozen_encoder.py', '--random-init', '--encoder-checkpoint', 'x.pt'])
    with pytest.raises(SystemExit):
        frozen_encoder.parse_args()


# --- downstream behaviour is unchanged -------------------------------------------------------------

def test_loaded_encoder_stays_frozen_in_the_classifier(small_model, tmp_path):
    encoder = frozen_encoder.load_frozen_encoder(save(tmp_path, lens_model_state()), 'cpu')
    model = frozen_encoder.FrozenEncoderClassifier(encoder, embed_dim=32, num_classes=3, hidden_dim=8)
    model.train()
    assert not any(parameter.requires_grad for parameter in model.encoder.parameters())
    assert not model.encoder.training
    assert model(torch.rand(2, 1, 64, 64)).shape == (2, 3)


def test_full_size_encoder_checkpoint_gives_identical_features(tmp_path):
    torch.manual_seed(0)
    reference = LensModel(64, 16, 1).eval()
    path = save(tmp_path, encoder_entries(reference.state_dict()))
    encoder = frozen_encoder.load_frozen_encoder(path, 'cpu').eval()
    images = torch.rand(2, 1, 64, 64)
    with torch.no_grad():
        for expected, actual in zip(reference.vit_encoder(images), encoder(images)):
            assert torch.equal(expected, actual)
