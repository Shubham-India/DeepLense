"""Reproducibility checks for data_preparation/data_construction.py.

Run from the project directory:  python -m pytest tests -q
"""
import csv

import numpy as np
import pytest

pytest.importorskip("lenstronomy")
from data_preparation.data_construction import generate


N_SAMPLES = 3


def _run(tmp_path, name, seed):
    out = tmp_path / name
    generate(N_SAMPLES, out, seed=seed, show_progress=False)
    image_paths = sorted((out / "images").glob("*.npy"))
    with open(out / "labels.csv", newline="") as f:
        labels = list(csv.DictReader(f))
    # One image per CSV row, and every row points to an existing image.
    assert len(image_paths) == N_SAMPLES
    assert len(labels) == N_SAMPLES
    assert sorted(row["filename"] for row in labels) == [p.name for p in image_paths]
    images = [np.load(out / "images" / row["filename"]) for row in labels]
    return images, labels


def test_same_seed_gives_identical_images_and_labels(tmp_path):
    images_a, labels_a = _run(tmp_path, "a", seed=42)
    images_b, labels_b = _run(tmp_path, "b", seed=42)
    assert labels_a == labels_b
    for a, b in zip(images_a, images_b):
        assert a.shape == (64, 64) and a.dtype == np.float32
        assert np.isfinite(a).all()
        np.testing.assert_array_equal(a, b)


def test_different_seeds_give_different_images(tmp_path):
    images_a, _ = _run(tmp_path, "a", seed=1)
    images_b, _ = _run(tmp_path, "b", seed=2)
    assert not np.array_equal(images_a[0], images_b[0])
