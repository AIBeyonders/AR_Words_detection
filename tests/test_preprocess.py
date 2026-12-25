"""Tests for preprocessing: grayscale, CLAHE, filters, thresholds, blur, metrics."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from ar_wordsearch.degrade import add_gaussian_noise, text_like_sheet
from ar_wordsearch.packet import FramePacket
from ar_wordsearch.preprocess import (
    apply_clahe,
    binarize,
    denoise,
    downscale_for_detection,
    motion_blur,
    motion_blur_kernel,
    preprocess_frame,
    psnr,
    sharpness,
    to_gray,
)


def _dark_square_on_white(height: int = 80, width: int = 100) -> np.ndarray:
    img = np.full((height, width), 255, dtype=np.uint8)
    img[20:60, 30:70] = 0
    return img


# --------------------------------------------------------------------- basics
def test_to_gray_handles_bgr_and_gray():
    bgr = np.zeros((20, 30, 3), dtype=np.uint8)
    gray = to_gray(bgr)
    assert gray.shape == (20, 30) and gray.dtype == np.uint8

    already_gray = np.zeros((20, 30), dtype=np.uint8)
    result = to_gray(already_gray)
    assert result.shape == (20, 30)
    assert result is not already_gray

    with pytest.raises(ValueError, match="Unsupported frame shape"):
        to_gray(np.zeros((5, 5, 5, 5), dtype=np.uint8))


def test_downscale_for_detection_sizes_and_validation():
    image = np.zeros((360, 640), dtype=np.uint8)
    assert downscale_for_detection(image, 0.5).shape == (180, 320)
    assert downscale_for_detection(image, 0.25).shape == (90, 160)
    assert downscale_for_detection(image, 1.0).shape == image.shape
    for bad in (0.0, -0.5, 1.5):
        with pytest.raises(ValueError, match="detect scale"):
            downscale_for_detection(image, bad)


# ---------------------------------------------------------------------- CLAHE
def test_apply_clahe_preserves_shape_and_type_and_validation():
    ramp = np.tile(np.linspace(40, 220, 100, dtype=np.uint8), (80, 1))
    out = apply_clahe(ramp)
    assert out.shape == ramp.shape and out.dtype == np.uint8
    assert not np.array_equal(out, ramp)

    with pytest.raises(ValueError, match="single-channel"):
        apply_clahe(np.zeros((10, 10, 3), np.uint8))
    with pytest.raises(ValueError, match="8-bit"):
        apply_clahe(np.zeros((10, 10), np.float32))
    with pytest.raises(ValueError, match="clip_limit"):
        apply_clahe(ramp, clip_limit=0)
    with pytest.raises(ValueError, match="tile_grid_size"):
        apply_clahe(ramp, tile_grid_size=(0, 8))


# -------------------------------------------------------------------- filters
def test_denoise_none_returns_input_values():
    img = _dark_square_on_white()
    out = denoise(img, "none")
    np.testing.assert_array_equal(out, img)


@pytest.mark.parametrize("filter_name", ["gaussian", "median", "bilateral"])
def test_denoise_reduces_noise_variance(filter_name):
    rng = np.random.default_rng(1)
    flat = np.full((64, 64), 128, dtype=np.uint8)
    noisy = add_gaussian_noise(flat, 20, rng=rng)
    out = denoise(noisy, filter_name)
    assert out.shape == noisy.shape and out.dtype == np.uint8
    assert float(out.var()) < float(noisy.var())


def test_denoise_validation():
    img = _dark_square_on_white()
    with pytest.raises(ValueError, match="filter_name"):
        denoise(img, "magic")
    with pytest.raises(ValueError, match="ksize"):
        denoise(img, "gaussian", ksize=4)
    with pytest.raises(ValueError, match="ksize"):
        denoise(img, "median", ksize=1)
    with pytest.raises(ValueError, match="bilateral_d"):
        denoise(img, "bilateral", bilateral_d=0)
    with pytest.raises(ValueError, match="sigma"):
        denoise(img, "bilateral", bilateral_sigma_color=0)
    with pytest.raises(ValueError, match="single-channel"):
        denoise(np.zeros((10, 10, 3), np.uint8), "gaussian")


# ----------------------------------------------------------------- thresholds
def test_otsu_polarity_ink_is_white():
    img = _dark_square_on_white()
    binary = binarize(img, "otsu")
    assert binary.shape == img.shape and binary.dtype == np.uint8
    assert set(np.unique(binary).tolist()) == {0, 255}
    assert binary[40, 50] == 255   # dark ink -> 255
    assert binary[0, 0] == 0       # white paper -> 0


def test_adaptive_polarity_and_uneven_lighting():
    # Letter-sized strokes (thinner than block_size) keep paper in the local
    # neighbourhood, so adaptive threshold separates ink from paper.
    img = np.full((120, 160), 255, dtype=np.uint8)
    img[50:60, 70:90] = 0
    binary = binarize(img, "adaptive", block_size=31, adaptive_c=5)
    assert binary.shape == img.shape and binary.dtype == np.uint8
    assert set(np.unique(binary).tolist()) <= {0, 255}
    assert binary[55, 80] == 255   # ink
    assert binary[5, 5] == 0       # paper

    # Adaptive recovers ink under an illumination ramp where Otsu fails.
    ramp = np.tile(np.linspace(40, 230, 200, dtype=np.uint8), (120, 1))
    shaded = ramp.copy()
    shaded[55:65, 105:125] = 20
    adaptive = binarize(shaded, "adaptive", block_size=31, adaptive_c=5)
    assert adaptive[60, 115] == 255
    assert adaptive[5, 5] == 0
    assert adaptive[5, 190] == 0
    otsu = binarize(shaded, "otsu")
    assert otsu[5, 5] == 255  # global Otsu turns the dark side of the paper into "ink"


def test_binarize_validation():
    img = _dark_square_on_white()
    with pytest.raises(ValueError, match="mode"):
        binarize(img, "magic")
    with pytest.raises(ValueError, match="block_size"):
        binarize(img, "adaptive", block_size=30)
    with pytest.raises(ValueError, match="block_size"):
        binarize(img, "adaptive", block_size=1)
    with pytest.raises(ValueError, match="single-channel"):
        binarize(np.zeros((10, 10, 3), np.uint8), "otsu")


# ----------------------------------------------------------------- motion blur
def test_motion_blur_kernel_properties_and_directions():
    horizontal = motion_blur_kernel(5, 0.0)
    assert horizontal.shape == (5, 5)
    assert horizontal.dtype == np.float32
    assert horizontal.sum() == pytest.approx(1.0, abs=1e-6)
    assert np.all(horizontal >= 0)
    np.testing.assert_allclose(horizontal[2, :], [0.2] * 5, atol=1e-6)

    vertical = motion_blur_kernel(5, 90.0)
    np.testing.assert_allclose(vertical[:, 2], [0.2] * 5, atol=1e-6)

    identity = motion_blur_kernel(1, 45.0)
    np.testing.assert_array_equal(identity, np.array([[1.0]], dtype=np.float32))

    for bad in (0, -3):
        with pytest.raises(ValueError, match="length"):
            motion_blur_kernel(bad, 0.0)


def test_motion_blur_reduces_sharpness_and_preserves_format():
    img = add_gaussian_noise(_dark_square_on_white(96, 128), 0)
    text = text_like_sheet((240, 320), seed=3)
    before = sharpness(text)
    blurred = motion_blur(text, 11, 0.0)
    assert blurred.shape == text.shape and blurred.dtype == np.uint8
    assert sharpness(blurred) < before

    color = np.stack([img] * 3, axis=-1)
    blurred_color = motion_blur(color, 7, 45.0)
    assert blurred_color.shape == color.shape and blurred_color.dtype == np.uint8

    with pytest.raises(ValueError, match="empty"):
        motion_blur(np.empty((0, 0), np.uint8), 5, 0)


def test_horizontal_motion_blur_smears_vertical_edge():
    edge = np.zeros((40, 40), dtype=np.uint8)
    edge[:, 20:] = 200
    blurred = motion_blur(edge, 9, 0.0)
    row = blurred[20].astype(int)
    # Values around the edge become intermediate instead of a single jump.
    assert np.any((row[16:24] > 0) & (row[16:24] < 200))
    assert np.all(np.diff(row[16:24]) >= 0)


# --------------------------------------------------------------------- metrics
def test_psnr_properties_and_validation():
    ref = np.zeros((10, 10), dtype=np.uint8)
    assert math.isinf(psnr(ref, ref.copy()))

    test = np.full((10, 10), 10, dtype=np.uint8)
    expected = 10.0 * math.log10(255.0 ** 2 / 100.0)
    assert psnr(ref, test) == pytest.approx(expected)

    noisy_more = np.full((10, 10), 20, dtype=np.uint8)
    assert psnr(ref, noisy_more) < psnr(ref, test)

    with pytest.raises(ValueError, match="Shape mismatch"):
        psnr(ref, np.zeros((5, 5), dtype=np.uint8))
    with pytest.raises(ValueError, match="empty"):
        psnr(np.empty((0, 0), np.uint8), np.empty((0, 0), np.uint8))
    with pytest.raises(ValueError, match="data_range"):
        psnr(ref, test, data_range=0)


def test_sharpness_flat_vs_text_and_validation():
    flat = np.full((60, 60), 128, dtype=np.uint8)
    assert sharpness(flat) == pytest.approx(0.0)

    text = text_like_sheet((240, 320), seed=1)
    assert sharpness(text) > 0.0
    assert sharpness(motion_blur(text, 9, 0)) < sharpness(text)
    assert isinstance(sharpness(np.stack([text] * 3, axis=-1)), float)

    with pytest.raises(ValueError, match="empty"):
        sharpness(np.empty((0, 0), dtype=np.uint8))


# --------------------------------------------------------------- frame packet
def test_preprocess_frame_populates_packet_and_polarity():
    raw = np.full((60, 80, 3), 255, dtype=np.uint8)
    raw[20:40, 25:55] = 0  # black letter block on white paper

    packet = preprocess_frame(raw, index=7, detect_scale=0.5, timestamp=123.4)
    assert isinstance(packet, FramePacket)
    assert packet.raw is raw
    assert packet.gray is not None and packet.gray.shape == (60, 80)
    assert packet.raw_gray is not None and packet.raw_gray.shape == (60, 80)
    assert packet.detect_input is not None and packet.detect_input.shape == (30, 40)
    assert packet.binary is not None and packet.binary.shape == (60, 80)
    assert set(np.unique(packet.binary).tolist()) == {0, 255}
    assert packet.binary[30, 40] == 255  # ink
    assert packet.binary[0, 0] == 0      # paper
    assert packet.detect_scale == 0.5
    assert packet.index == 7
    assert packet.timestamp == 123.4
    assert packet.timings_ms == {}
    assert packet.grid is None


def test_detect_input_and_raw_gray_keep_thin_lines_erased_by_median():
    raw = np.full((120, 160), 255, dtype=np.uint8)
    raw[50:52, 10:150] = 0  # thin 2-px dark grid line on white paper
    packet = preprocess_frame(raw, index=0, detect_scale=1.0, filter_name="median", ksize=5)
    assert packet.raw_gray is not None
    np.testing.assert_array_equal(packet.raw_gray, raw)
    # detect_input comes from the pre-filter grayscale: the thin line survives.
    assert packet.detect_input is not None
    np.testing.assert_array_equal(packet.detect_input, raw)
    assert int(packet.detect_input.min()) == 0
    # median k=5 erases the thin line in the cleaned gray.
    assert packet.gray is not None
    assert int(packet.gray.min()) > 0

    clahe_packet = preprocess_frame(
        raw, index=1, detect_scale=0.5, filter_name="none", clahe=True
    )
    # raw_gray stays pre-CLAHE; detect_input is its downscaled copy.
    np.testing.assert_array_equal(clahe_packet.raw_gray, raw)
    np.testing.assert_array_equal(
        clahe_packet.detect_input, downscale_for_detection(raw, 0.5)
    )


def test_preprocess_frame_options_and_validation():
    rng = np.random.default_rng(0)
    raw = rng.integers(0, 256, size=(40, 60, 3), dtype=np.uint8)

    packet = preprocess_frame(
        raw,
        index=1,
        detect_scale=1.0,
        filter_name="none",
        threshold_mode="otsu",
        clahe=False,
    )
    np.testing.assert_array_equal(packet.gray, to_gray(raw))
    assert packet.detect_input.shape == (40, 60)
    assert packet.binary is not None

    no_binary = preprocess_frame(raw, index=2, detect_scale=0.5, apply_threshold=False)
    assert no_binary.binary is None
    clahe_packet = preprocess_frame(raw, index=3, detect_scale=0.5, filter_name="none", clahe=True)
    assert clahe_packet.binary is not None

    with pytest.raises(ValueError, match="empty frame"):
        preprocess_frame(np.empty((0, 0, 3), np.uint8), index=0, detect_scale=0.5)
    with pytest.raises(ValueError, match="filter_name"):
        preprocess_frame(raw, index=0, detect_scale=0.5, filter_name="bad")
    with pytest.raises(ValueError, match="mode"):
        preprocess_frame(raw, index=0, detect_scale=0.5, threshold_mode="bad")
