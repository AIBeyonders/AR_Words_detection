"""FramePacket: the data contract passed between pipeline stages (T1 -> T5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .grid import GridDetection
    from .overlay import ARProjectionResult
    from .reader import LetterGrid
    from .search import SearchResult
    from .tracking import TrackingInfo


@dataclass
class FramePacket:
    """Everything later stages need for one frame.

    Attributes
    ----------
    raw:
        Full-resolution BGR frame exactly as returned by ``VideoSource``
        (already mirrored if ``--mirror`` is enabled).
    gray:
        Full-resolution grayscale version of ``raw`` (denoised from Phase 3 on).
    detect_input:
        Downscaled line-preserving grayscale image for T2 grid detection
        (computed from ``raw_gray`` before denoising).
    detect_scale:
        ``detect_input`` dimensions = ``raw`` dimensions * ``detect_scale``.
    binary:
        Full-resolution binary thresholded image (ink=255, paper=0),
        or ``None`` when ``apply_threshold=False``.
    index:
        0-based processed frame index.
    timestamp:
        ``time.perf_counter()`` at preprocessing time.
    timings_ms:
        Per-stage durations in milliseconds for this frame.
    raw_gray:
        Full-resolution grayscale **before** CLAHE and denoising, kept for T2
        corner refinement; strong denoising (median k=5) can erase thin
        grid-frame lines on far/small scenes.
    grid:
        T2 ``GridDetection`` result (``None`` until the detect stage runs).
    letters:
        T3 selected-orientation ``LetterGrid`` (``None`` until the letters
        stage runs or when no grid was found).
    search:
        T3 ``SearchResult`` for the loaded word list (``None`` until the search
        stage runs or when no grid/words were provided).
    tracking:
        T4 ``TrackingInfo`` diagnostics for the current state-machine step
        (``None`` until T4 tracking runs).
    ar:
        T5 ``ARProjectionResult`` containing projected overlay diagnostics
        (``None`` until T5 projection runs).
    """

    raw: np.ndarray
    gray: np.ndarray | None
    detect_input: np.ndarray | None
    detect_scale: float
    binary: np.ndarray | None
    index: int
    timestamp: float
    timings_ms: dict[str, float] = field(default_factory=dict)
    raw_gray: np.ndarray | None = None
    grid: "GridDetection | None" = None
    letters: "LetterGrid | None" = None
    search: "SearchResult | None" = None
    tracking: "TrackingInfo | None" = None
    ar: "ARProjectionResult | None" = None
