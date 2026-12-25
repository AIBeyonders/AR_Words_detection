"""Preprocessing: grayscale, CLAHE, denoising, thresholding, motion blur, metrics.

Polarity convention: in binary images **ink = 255 (white), paper = 0 (black)**.
Pipeline order: gray -> optional CLAHE -> denoise filter -> threshold; the
downscaled detection copy (``detect_input``) and ``raw_gray`` are taken from the
pre-filter grayscale so thin grid-frame lines are preserved for T2 (strong
denoising erases them on far/small scenes).
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from .config import (
    DEFAULT_ADAPTIVE_C,
    DEFAULT_BILATERAL_D,
    DEFAULT_BILATERAL_SIGMA_COLOR,
    DEFAULT_BILATERAL_SIGMA_SPACE,
    DEFAULT_BLOCK_SIZE,
    DEFAULT_FILTER_NAME,
    DEFAULT_KSIZE,
    DEFAULT_THRESHOLD_MODE,
    FILTER_CHOICES,
    THRESHOLD_CHOICES,
)
from .packet import FramePacket


# --------------------------------------------------------------------- basics
def to_gray(frame: np.ndarray) -> np.ndarray:
    """Convert a BGR or grayscale frame to single-channel ``uint8``."""
    if frame.ndim == 2:
        return frame.copy()
    if frame.ndim == 3 and frame.shape[2] == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if frame.ndim == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported frame shape for grayscale conversion: {frame.shape}")


def downscale_for_detection(gray: np.ndarray, scale: float) -> np.ndarray:
    """Resize ``gray`` by ``scale`` (0 < scale <= 1) using INTER_AREA."""
    if not (0.0 < scale <= 1.0):
        raise ValueError(f"detect scale must be in (0, 1], got {scale}")
    if scale == 1.0:
        return gray
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def apply_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """CLAHE contrast normalisation for uneven lighting (8-bit single channel)."""
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("apply_clahe expects an 8-bit single-channel image")
    if clip_limit <= 0:
        raise ValueError(f"clip_limit must be positive, got {clip_limit}")
    tx, ty = tile_grid_size
    if tx <= 0 or ty <= 0:
        raise ValueError(f"tile_grid_size must be positive, got {tile_grid_size}")
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tx), int(ty)))
    return clahe.apply(gray)


# -------------------------------------------------------------------- filters
def denoise(
    gray: np.ndarray,
    filter_name: str,
    *,
    ksize: int = 3,
    bilateral_d: int = 5,
    bilateral_sigma_color: float = 50.0,
    bilateral_sigma_space: float = 50.0,
) -> np.ndarray:
    """Apply the selected denoising filter to an 8-bit single-channel image."""
    if filter_name not in FILTER_CHOICES:
        raise ValueError(f"filter_name must be one of {FILTER_CHOICES}, got {filter_name!r}")
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("denoise expects an 8-bit single-channel image")
    if filter_name == "none":
        return gray
    if filter_name in ("gaussian", "median"):
        if not isinstance(ksize, (int, np.integer)) or ksize < 3 or ksize % 2 == 0:
            raise ValueError(f"ksize must be an odd integer >= 3, got {ksize}")
        k = int(ksize)
        if filter_name == "gaussian":
            return cv2.GaussianBlur(gray, (k, k), 0)
        return cv2.medianBlur(gray, k)
    # bilateral
    if not isinstance(bilateral_d, (int, np.integer)) or bilateral_d <= 0:
        raise ValueError(f"bilateral_d must be positive, got {bilateral_d}")
    if bilateral_sigma_color <= 0 or bilateral_sigma_space <= 0:
        raise ValueError("bilateral sigma values must be positive")
    return cv2.bilateralFilter(
        gray,
        int(bilateral_d),
        float(bilateral_sigma_color),
        float(bilateral_sigma_space),
    )


# ----------------------------------------------------------------- thresholds
def binarize(
    gray: np.ndarray,
    mode: str,
    *,
    block_size: int = 31,
    adaptive_c: float = 5.0,
) -> np.ndarray:
    """Threshold an 8-bit single-channel image; ink=255, paper=0."""
    if mode not in THRESHOLD_CHOICES:
        raise ValueError(f"mode must be one of {THRESHOLD_CHOICES}, got {mode!r}")
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("binarize expects an 8-bit single-channel image")
    if mode == "otsu":
        _, binary = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
        )
        return binary
    if not isinstance(block_size, (int, np.integer)) or block_size < 3 or block_size % 2 == 0:
        raise ValueError(f"block_size must be an odd integer >= 3, got {block_size}")
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        int(block_size),
        float(adaptive_c),
    )


# ---------------------------------------------------------------- motion blur
def motion_blur_kernel(length: int, angle_deg: float) -> np.ndarray:
    """Normalised linear PSF of size ``length x length`` at ``angle_deg`` (degrees)."""
    if not isinstance(length, (int, np.integer)) or length < 1:
        raise ValueError(f"length must be an integer >= 1, got {length}")
    n = int(length)
    kernel = np.zeros((n, n), dtype=np.float32)
    if n == 1:
        kernel[0, 0] = 1.0
        return kernel
    center = (n - 1) / 2.0
    rad = np.deg2rad(float(angle_deg))
    dx = np.cos(rad) * center
    dy = np.sin(rad) * center
    p1 = (int(round(center - dx)), int(round(center - dy)))
    p2 = (int(round(center + dx)), int(round(center + dy)))
    cv2.line(kernel, p1, p2, 1.0, thickness=1, lineType=cv2.LINE_8)
    total = float(kernel.sum())
    if total <= 0.0:
        kernel[n // 2, n // 2] = 1.0
        total = 1.0
    kernel /= total
    return kernel


def motion_blur(image: np.ndarray, length: int, angle_deg: float) -> np.ndarray:
    """Convolve ``image`` with a linear motion-blur PSF."""
    if image is None or getattr(image, "size", 0) == 0:
        raise ValueError("Cannot blur an empty image.")
    kernel = motion_blur_kernel(length, angle_deg)
    return cv2.filter2D(image, -1, kernel)


# -------------------------------------------------------------------- metrics
def psnr(reference: np.ndarray, test: np.ndarray, data_range: float = 255.0) -> float:
    """Peak Signal-to-Noise Ratio in dB; ``inf`` when images are identical."""
    if reference.shape != test.shape:
        raise ValueError(f"Shape mismatch: {reference.shape} vs {test.shape}")
    if reference.size == 0:
        raise ValueError("Cannot compute PSNR on empty images.")
    if data_range <= 0:
        raise ValueError(f"data_range must be positive, got {data_range}")
    diff = reference.astype(np.float64) - test.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((float(data_range) ** 2) / mse))


def sharpness(image: np.ndarray) -> float:
    """Variance of the Laplacian (higher = sharper/more high-frequency detail)."""
    if image is None or getattr(image, "size", 0) == 0:
        raise ValueError("Cannot compute sharpness of an empty image.")
    gray = to_gray(image) if image.ndim == 3 else image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# --------------------------------------------------------------- frame packet
def preprocess_frame(
    raw: np.ndarray,
    *,
    index: int,
    detect_scale: float,
    filter_name: str = DEFAULT_FILTER_NAME,
    ksize: int = DEFAULT_KSIZE,
    bilateral_d: int = DEFAULT_BILATERAL_D,
    bilateral_sigma_color: float = DEFAULT_BILATERAL_SIGMA_COLOR,
    bilateral_sigma_space: float = DEFAULT_BILATERAL_SIGMA_SPACE,
    threshold_mode: str = DEFAULT_THRESHOLD_MODE,
    block_size: int = DEFAULT_BLOCK_SIZE,
    adaptive_c: float = DEFAULT_ADAPTIVE_C,
    clahe: bool = False,
    apply_threshold: bool = True,
    timestamp: float | None = None,
) -> FramePacket:
    """Run gray -> optional CLAHE -> denoise -> threshold and build the packet.

    ``packet.raw_gray`` is the pre-filter full-resolution grayscale (kept for
    T2 sub-pixel corner refinement), ``packet.gray`` is the cleaned
    full-resolution grayscale, ``packet.detect_input`` is the downscaled copy of
    the pre-filter grayscale for T2 grid detection (thin lines survive), and
    ``packet.binary`` is the thresholded full-resolution image (ink=255).
    """
    if raw is None or raw.size == 0:
        raise ValueError("Cannot preprocess an empty frame.")
    raw_gray = to_gray(raw)
    detect_input = downscale_for_detection(raw_gray, detect_scale)
    base = apply_clahe(raw_gray) if clahe else raw_gray
    gray = denoise(
        base,
        filter_name,
        ksize=ksize,
        bilateral_d=bilateral_d,
        bilateral_sigma_color=bilateral_sigma_color,
        bilateral_sigma_space=bilateral_sigma_space,
    )
    binary = (
        binarize(gray, threshold_mode, block_size=block_size, adaptive_c=adaptive_c)
        if apply_threshold
        else None
    )
    return FramePacket(
        raw=raw,
        gray=gray,
        detect_input=detect_input,
        detect_scale=float(detect_scale),
        binary=binary,
        index=int(index),
        timestamp=time.perf_counter() if timestamp is None else float(timestamp),
        raw_gray=raw_gray,
    )
