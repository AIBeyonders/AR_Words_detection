"""Synthetic degradations for reproducible T1 experiments (seeded with NumPy RNG).

All functions accept a ``numpy.random.Generator`` (``rng``) so experiment
scripts can control reproducibility. Images may be grayscale (H, W) or color
(H, W, 3); outputs keep shape and ``uint8`` dtype.
"""

from __future__ import annotations

import cv2
import numpy as np


def _generator(rng: np.random.Generator | None) -> np.random.Generator:
    return rng if rng is not None else np.random.default_rng()


def _to_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def add_gaussian_noise(
    image: np.ndarray, sigma: float, *, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Add zero-mean Gaussian noise with standard deviation ``sigma`` (0-255 scale)."""
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    if sigma == 0:
        return image.copy()
    noise = _generator(rng).normal(0.0, float(sigma), size=image.shape)
    return _to_uint8(image.astype(np.float64) + noise)


def add_salt_pepper_noise(
    image: np.ndarray, amount: float = 0.02, *, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Randomly set a fraction ``amount`` of pixels to 0 or 255 (half each)."""
    if not (0.0 <= amount <= 1.0):
        raise ValueError(f"amount must be in [0, 1], got {amount}")
    out = image.copy()
    if amount == 0.0:
        return out
    gen = _generator(rng)
    coin = gen.random(image.shape[:2])
    out = out.copy()
    out[coin < amount / 2.0] = 0
    out[coin > 1.0 - amount / 2.0] = 255
    return out


def apply_illumination_gradient(
    image: np.ndarray, start: float = 0.5, end: float = 1.0
) -> np.ndarray:
    """Multiply brightness by a horizontal ramp from ``start`` (left) to ``end`` (right)."""
    if start <= 0 or end <= 0:
        raise ValueError(f"start and end multipliers must be positive, got {start}, {end}")
    width = image.shape[1]
    ramp = np.linspace(float(start), float(end), width, dtype=np.float64)
    if image.ndim == 3:
        ramp = ramp[None, :, None]
    else:
        ramp = ramp[None, :]
    return _to_uint8(image.astype(np.float64) * ramp)


def apply_vignette(image: np.ndarray, strength: float = 0.6) -> np.ndarray:
    """Darken corners radially; ``strength`` is the corner darkening fraction (0..1)."""
    if not (0.0 <= strength <= 1.0):
        raise ValueError(f"strength must be in [0, 1], got {strength}")
    h, w = image.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    nx = (xx - (w - 1) / 2.0) / max((w - 1) / 2.0, 1.0)
    ny = (yy - (h - 1) / 2.0) / max((h - 1) / 2.0, 1.0)
    r2 = (nx * nx + ny * ny) / 2.0  # 0 at centre, 1 at corners
    factor = 1.0 - float(strength) * r2
    if image.ndim == 3:
        factor = factor[:, :, None]
    return _to_uint8(image.astype(np.float64) * factor)


def apply_shadow(
    image: np.ndarray,
    strength: float = 0.5,
    *,
    center: tuple[float, float] | None = None,
    axes: tuple[float, float] | None = None,
) -> np.ndarray:
    """Darken a soft elliptical shadow region (normalised coordinates if given)."""
    if not (0.0 <= strength <= 1.0):
        raise ValueError(f"strength must be in [0, 1], got {strength}")
    h, w = image.shape[:2]
    cx, cy = center if center is not None else (w / 2.0, h / 2.0)
    rx, ry = axes if axes is not None else (max(w * 0.35, 1.0), max(h * 0.35, 1.0))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    d = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    mask = np.clip(1.25 - d, 0.0, 1.0)
    factor = 1.0 - float(strength) * mask
    if image.ndim == 3:
        factor = factor[:, :, None]
    return _to_uint8(image.astype(np.float64) * factor)


def low_contrast(image: np.ndarray, factor: float = 0.4) -> np.ndarray:
    """Compress intensities toward mid-gray by ``factor`` (0..1)."""
    if not (0.0 < factor <= 1.0):
        raise ValueError(f"factor must be in (0, 1], got {factor}")
    return _to_uint8(128.0 + (image.astype(np.float64) - 128.0) * float(factor))


def text_like_sheet(
    size: tuple[int, int] = (480, 640),
    *,
    cols: int = 8,
    rows: int = 8,
    seed: int = 0,
) -> np.ndarray:
    """Generate a clean synthetic white sheet with black letter-like blobs inside a frame."""
    width, height = size
    sheet = np.full((height, width), 245, dtype=np.uint8)
    gen = np.random.default_rng(seed)
    margin = max(12, min(width, height) // 12)
    cv2.rectangle(sheet, (margin, margin), (width - margin, height - margin), 0, 3)
    cell_w = (width - 2 * margin) / cols
    cell_h = (height - 2 * margin) / rows
    for r in range(rows):
        for c in range(cols):
            cx = margin + (c + 0.5) * cell_w
            cy = margin + (r + 0.5) * cell_h
            # A couple of random strokes per cell act like a capital letter.
            half_w = max(2.0, cell_w * 0.22)
            half_h = max(2.0, cell_h * 0.28)
            p1 = (int(cx - half_w), int(cy + half_h * gen.choice([-1, 1])))
            p2 = (int(cx + half_w), int(cy + half_h * gen.choice([-1, 1])))
            p3 = (int(cx + gen.uniform(-half_w, half_w) * 0.6), int(cy - half_h))
            thickness = max(2, int(min(cell_w, cell_h) * 0.12))
            cv2.line(sheet, p1, p2, 0, thickness, cv2.LINE_AA)
            cv2.line(sheet, p2, p3, 0, thickness, cv2.LINE_AA)
    return sheet
