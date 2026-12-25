"""Tests for synthetic degradations and the text-like sheet generator."""

from __future__ import annotations

import numpy as np
import pytest

from ar_wordsearch.degrade import (
    add_gaussian_noise,
    add_salt_pepper_noise,
    apply_illumination_gradient,
    apply_shadow,
    apply_vignette,
    low_contrast,
    text_like_sheet,
)


def test_gaussian_noise_is_seeded_and_typed():
    flat = np.full((32, 32), 128, dtype=np.uint8)
    assert np.array_equal(add_gaussian_noise(flat, 0, rng=np.random.default_rng(1)), flat)

    a = add_gaussian_noise(flat, 15, rng=np.random.default_rng(42))
    b = add_gaussian_noise(flat, 15, rng=np.random.default_rng(42))
    np.testing.assert_array_equal(a, b)
    assert a.shape == flat.shape and a.dtype == np.uint8
    assert not np.array_equal(a, flat)
    assert float(a.std()) > 5.0

    with pytest.raises(ValueError, match="sigma"):
        add_gaussian_noise(flat, -1)


def test_salt_pepper_noise_amount_and_seed():
    flat = np.full((100, 100), 128, dtype=np.uint8)
    assert np.array_equal(add_salt_pepper_noise(flat, 0.0), flat)

    a = add_salt_pepper_noise(flat, 0.1, rng=np.random.default_rng(7))
    b = add_salt_pepper_noise(flat, 0.1, rng=np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)
    changed = a != 128
    fraction = changed.mean()
    assert 0.06 < fraction < 0.14
    values = set(np.unique(a[changed]).tolist())
    assert values == {0, 255}

    with pytest.raises(ValueError, match="amount"):
        add_salt_pepper_noise(flat, 1.5)


def test_illumination_gradient_darkens_one_side():
    flat = np.full((40, 100, 3), 200, dtype=np.uint8)
    out = apply_illumination_gradient(flat, 0.5, 1.0)
    assert out.shape == flat.shape and out.dtype == np.uint8
    assert abs(int(out[20, 0, 0]) - 100) <= 1
    assert abs(int(out[20, 99, 0]) - 200) <= 1
    assert out[20, 50, 0] > out[20, 20, 0]

    with pytest.raises(ValueError, match="positive"):
        apply_illumination_gradient(flat, 0.0, 1.0)


def test_vignette_darkens_corners_not_center():
    flat = np.full((80, 100), 200, dtype=np.uint8)
    out = apply_vignette(flat, strength=0.6)
    assert out.shape == flat.shape and out.dtype == np.uint8
    assert out[40, 50] == pytest.approx(200, abs=2)
    assert out[0, 0] < out[40, 50]
    assert abs(int(out[0, 0]) - 80) <= 3
    assert np.array_equal(apply_vignette(flat, 0.0), flat)

    with pytest.raises(ValueError, match="strength"):
        apply_vignette(flat, 1.5)


def test_shadow_darkens_region():
    flat = np.full((80, 100), 200, dtype=np.uint8)
    out = apply_shadow(flat, strength=0.5)
    assert out.shape == flat.shape and out.dtype == np.uint8
    assert out[40, 50] < out[2, 2]
    assert out[40, 50] == pytest.approx(100, abs=2)
    assert np.array_equal(apply_shadow(flat, 0.0), flat)

    with pytest.raises(ValueError, match="strength"):
        apply_shadow(flat, -0.1)


def test_low_contrast_compresses_toward_mid_gray():
    img = np.array([0, 255], dtype=np.uint8).reshape(1, 2)
    out = low_contrast(img, factor=0.4)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert out[0, 0] == pytest.approx(76.8, abs=1.0)
    assert out[0, 1] == pytest.approx(179.2, abs=1.0)

    with pytest.raises(ValueError, match="factor"):
        low_contrast(img, 0.0)


def test_text_like_sheet_is_deterministic_and_has_ink():
    a = text_like_sheet((320, 240), seed=5)
    b = text_like_sheet((320, 240), seed=5)
    c = text_like_sheet((320, 240), seed=6)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (240, 320) and a.dtype == np.uint8
    assert a.min() < 50  # dark ink exists
    assert a.max() > 200  # white paper exists
    assert not np.array_equal(a, c)
