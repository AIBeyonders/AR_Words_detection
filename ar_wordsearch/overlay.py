"""T5 — AR overlay caching, temporal pose smoothing, occlusion masking and projection.

Classical OpenCV + NumPy only:

* :class:`OverlayCanvasCache` — builds a rectified-grid-sized ``BGRA`` canvas
  holding thick, semi-transparent, rounded-cap highlighter lines passing through
  each found word's cell centres.  Cached and redrawn **only** when the search
  results or grid geometry change.  Tolerant/doubtful matches (``doubt=True``)
  are drawn with a distinct dashed amber stroke so they are never confused with
  exact finds.
* :class:`PoseSmoother` — adaptive EMA smoothing on the four grid corners in
  image coordinates to eliminate tracking micro-jitter while snapping cleanly
  on large jumps, grid changes, ``LOST``/``SEARCH``, or sheet replacements.
* :class:`OcclusionMasker` — fast rectified-space classical occlusion mask
  combining:
  1. illumination-normalized chromaticity distance from the paper background
     (catches skin/hands and coloured pens under even, dim, shadow or warm light),
  2. local-background-relative thick dark-blob detection via morphological
     opening (catches neutral black/grey pens while erasing thin letter strokes
     and rejecting smooth shadows), and
  3. optional soft reference-frame check against the locked unoccluded grid.
* :class:`ARProjector` — orchestrates cache, pose smoothing, occlusion masking,
  and ROI-scoped inverse-homography projection (``H^-1``) onto the live BGR
  frame without mutating the raw frame (keeping snapshots clean).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import cv2
import numpy as np

from .config import (
    DEFAULT_OCCLUSION_MASK,
    DEFAULT_SMOOTH_ALPHA,
    DEFAULT_SMOOTH_POSE,
    RuntimeConfig,
)
from .grid import GridDetection
from .search import SearchResult, WordLocation
from .tracking import TrackerState, TrackingInfo

# Distinct highlighter colours in BGR (avoid muted red-grey used for missing words
# and amber/orange reserved for doubtful tolerant matches).
WORD_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (255, 215, 45),   # cyan-blue
    (80, 220, 90),    # lime green
    (230, 90, 205),   # magenta
    (255, 145, 65),   # cobalt-blue
    (45, 225, 245),   # yellow
    (190, 235, 50),   # turquoise
    (245, 125, 170),  # violet-pink
    (175, 210, 45),   # teal-cyan
    (115, 245, 165),  # mint
    (245, 175, 95),   # azure
    (95, 195, 125),   # sea green
    (215, 105, 150),  # purple-rose
)

DOUBT_COLOR_BGR: tuple[int, int, int] = (0, 145, 255)    # bright amber-orange
MISSING_COLOR_BGR: tuple[int, int, int] = (105, 105, 195) # muted coral-grey

DEFAULT_LINE_ALPHA = 0.48
DEFAULT_DOUBT_ALPHA = 0.56
DEFAULT_STROKE_WIDTH_FRAC = 0.62
DEFAULT_SMOOTH_MAX_ALPHA = 0.90
DEFAULT_SMOOTH_LOW_PX = 2.0
DEFAULT_SMOOTH_HIGH_PX = 20.0
DEFAULT_SMOOTH_JUMP_RESET_PX = 45.0
DEFAULT_OCCLUSION_ANALYSIS_SIZE = 160
DEFAULT_CHROMA_THRESHOLD = 0.068
DEFAULT_DARK_RATIO = 0.60


def word_color(index: int, *, found: bool = True, doubt: bool = False) -> tuple[int, int, int]:
    """Return the deterministic BGR display colour for a word."""
    if not found:
        return MISSING_COLOR_BGR
    if doubt:
        return DOUBT_COLOR_BGR
    return WORD_PALETTE_BGR[int(index) % len(WORD_PALETTE_BGR)]


def _rectified_corners(rows: int, cols: int, cell_px: int) -> np.ndarray:
    width = float(cols * cell_px)
    height = float(rows * cell_px)
    return np.array(
        [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]],
        dtype=np.float32,
    )


def _cell_center_rect(cell: tuple[int, int], cell_px: int) -> tuple[float, float]:
    row, col = cell
    return ((col + 0.5) * float(cell_px), (row + 0.5) * float(cell_px))


def _alpha_over(canvas_bgra: np.ndarray, color_bgr: tuple[int, int, int], alpha_mask: np.ndarray) -> None:
    """Porter-Duff ``over`` composite of a solid BGR layer with float ``alpha_mask`` in [0, 1]."""
    active = alpha_mask > 1e-4
    if not np.any(active):
        return
    src_a = alpha_mask[active]
    dst_a = canvas_bgra[:, :, 3][active].astype(np.float32) / 255.0
    out_a = src_a + dst_a * (1.0 - src_a)
    inv_out = np.where(out_a > 1e-6, 1.0 / np.maximum(out_a, 1e-6), 0.0)
    src_rgb = np.asarray(color_bgr, dtype=np.float32)
    dst_rgb = canvas_bgra[:, :, :3][active].astype(np.float32)
    blended = (
        src_rgb[None, :] * src_a[:, None]
        + dst_rgb * (dst_a * (1.0 - src_a))[:, None]
    ) * inv_out[:, None]
    canvas_bgra[:, :, :3][active] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    canvas_bgra[:, :, 3][active] = np.clip(np.rint(out_a * 255.0), 0, 255).astype(np.uint8)


def _draw_rounded_segment(
    mask: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    thickness: int,
    *,
    dashed: bool = False,
    dash_px: float = 16.0,
    gap_px: float = 11.0,
) -> None:
    """Draw a rounded-cap segment (solid or dashed) onto a uint8 mask."""
    radius = max(1, int(round(thickness / 2.0)))
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    if length < 1.0:
        cv2.circle(mask, (int(round(x0)), int(round(y0))), radius, 255, -1, cv2.LINE_AA)
        return
    if not dashed:
        q0 = (int(round(x0)), int(round(y0)))
        q1 = (int(round(x1)), int(round(y1)))
        cv2.line(mask, q0, q1, 255, thickness=max(1, int(thickness)), lineType=cv2.LINE_AA)
        cv2.circle(mask, q0, radius, 255, -1, cv2.LINE_AA)
        cv2.circle(mask, q1, radius, 255, -1, cv2.LINE_AA)
        return

    ux, uy = dx / length, dy / length
    step = max(2.0, float(dash_px) + float(gap_px))
    pos = 0.0
    while pos < length:
        end = min(length, pos + float(dash_px))
        q0 = (int(round(x0 + ux * pos)), int(round(y0 + uy * pos)))
        q1 = (int(round(x0 + ux * end)), int(round(y0 + uy * end)))
        cv2.line(mask, q0, q1, 255, thickness=max(1, int(thickness)), lineType=cv2.LINE_AA)
        cv2.circle(mask, q0, radius, 255, -1, cv2.LINE_AA)
        cv2.circle(mask, q1, radius, 255, -1, cv2.LINE_AA)
        pos += step


# --------------------------------------------------------------- overlay cache
def build_overlay_canvas(
    rows: int,
    cols: int,
    cell_px: int,
    search: SearchResult,
    *,
    line_alpha: float = DEFAULT_LINE_ALPHA,
    doubt_alpha: float = DEFAULT_DOUBT_ALPHA,
    stroke_width_frac: float = DEFAULT_STROKE_WIDTH_FRAC,
) -> tuple[np.ndarray, dict[str, tuple[int, int, int]]]:
    """Render all found words onto a rectified ``BGRA`` canvas."""
    width = int(cols * cell_px)
    height = int(rows * cell_px)
    canvas = np.zeros((height, width, 4), dtype=np.uint8)
    colors: dict[str, tuple[int, int, int]] = {}
    if width <= 0 or height <= 0:
        return canvas, colors

    thickness = max(4, int(round(cell_px * stroke_width_frac)))
    doubt_thickness = max(3, int(round(cell_px * 0.36)))
    dash_px = max(10.0, float(cell_px) * 0.38)
    # _draw_rounded_segment adds radius at each dash endpoint, so step gap must
    # exceed doubt_thickness to leave a clear visible break between dashes.
    gap_px = max(float(doubt_thickness) * 1.60, float(cell_px) * 0.62)
    layer_mask = np.zeros((height, width), dtype=np.uint8)

    for idx, item in enumerate(search.words):
        color = word_color(idx, found=item.found, doubt=item.doubt)
        colors[item.word] = color
        if not item.found or not item.cells:
            continue
        p0 = _cell_center_rect(item.cells[0], cell_px)
        p1 = _cell_center_rect(item.cells[-1], cell_px)
        layer_mask.fill(0)
        if item.doubt:
            _draw_rounded_segment(
                layer_mask,
                p0,
                p1,
                doubt_thickness,
                dashed=True,
                dash_px=dash_px,
                gap_px=gap_px,
            )
            alpha = (layer_mask.astype(np.float32) / 255.0) * float(doubt_alpha)
        else:
            _draw_rounded_segment(layer_mask, p0, p1, thickness, dashed=False)
            alpha = (layer_mask.astype(np.float32) / 255.0) * float(line_alpha)
        _alpha_over(canvas, color, alpha)

    return canvas, colors


class OverlayCanvasCache:
    """Caches the rectified ``BGRA`` word-overlay canvas across frames."""

    def __init__(
        self,
        *,
        line_alpha: float = DEFAULT_LINE_ALPHA,
        doubt_alpha: float = DEFAULT_DOUBT_ALPHA,
        stroke_width_frac: float = DEFAULT_STROKE_WIDTH_FRAC,
    ) -> None:
        self.line_alpha = float(line_alpha)
        self.doubt_alpha = float(doubt_alpha)
        self.stroke_width_frac = float(stroke_width_frac)
        self._key: tuple[Any, ...] | None = None
        self._canvas: np.ndarray | None = None
        self._premul: np.ndarray | None = None
        self._colors: dict[str, tuple[int, int, int]] = {}
        self.redraw_count = 0
        self.cache_hit_count = 0

    @staticmethod
    def _premultiply(canvas_bgra: np.ndarray) -> np.ndarray:
        """Return premultiplied-alpha BGRA for fast OpenCV C++ compositing."""
        a = canvas_bgra[:, :, 3]
        a3 = cv2.merge((a, a, a))
        pre_bgr = cv2.multiply(canvas_bgra[:, :, :3], a3, scale=1.0 / 255.0)
        return np.dstack((pre_bgr, a))

    @staticmethod
    def _make_key(rows: int, cols: int, cell_px: int, search: SearchResult) -> tuple[Any, ...]:
        items = tuple(
            (item.word, bool(item.found), bool(item.doubt), tuple(item.cells))
            for item in search.words
        )
        return (int(rows), int(cols), int(cell_px), int(search.orientation_deg), items)

    def get(
        self,
        rows: int,
        cols: int,
        cell_px: int,
        search: SearchResult,
    ) -> tuple[np.ndarray, dict[str, tuple[int, int, int]], bool]:
        """Return ``(canvas_bgra, word_colors, cache_hit)``."""
        key = self._make_key(rows, cols, cell_px, search)
        if key == self._key and self._canvas is not None:
            self.cache_hit_count += 1
            return self._canvas, dict(self._colors), True
        canvas, colors = build_overlay_canvas(
            rows,
            cols,
            cell_px,
            search,
            line_alpha=self.line_alpha,
            doubt_alpha=self.doubt_alpha,
            stroke_width_frac=self.stroke_width_frac,
        )
        self._key = key
        self._canvas = canvas
        self._premul = self._premultiply(canvas)
        self._colors = colors
        self.redraw_count += 1
        return canvas, dict(colors), False

    def get_premultiplied(
        self,
        rows: int,
        cols: int,
        cell_px: int,
        search: SearchResult,
    ) -> tuple[np.ndarray, dict[str, tuple[int, int, int]], bool]:
        """Return cached ``(premultiplied_bgra, word_colors, cache_hit)``."""
        _canvas, colors, hit = self.get(rows, cols, cell_px, search)
        assert self._premul is not None
        return self._premul, colors, hit

    def reset(self) -> None:
        self._key = None
        self._canvas = None
        self._premul = None
        self._colors = {}
        self.redraw_count = 0
        self.cache_hit_count = 0


# --------------------------------------------------------------- pose smoother
class PoseSmoother:
    """Adaptive EMA smoother on the 4 tracked grid corners in image coordinates."""

    def __init__(
        self,
        *,
        min_alpha: float = DEFAULT_SMOOTH_ALPHA,
        max_alpha: float = DEFAULT_SMOOTH_MAX_ALPHA,
        low_px: float = DEFAULT_SMOOTH_LOW_PX,
        high_px: float = DEFAULT_SMOOTH_HIGH_PX,
        jump_reset_px: float = DEFAULT_SMOOTH_JUMP_RESET_PX,
        enabled: bool = DEFAULT_SMOOTH_POSE,
    ) -> None:
        if not (0.0 < min_alpha <= 1.0):
            raise ValueError(f"min_alpha must be in (0, 1], got {min_alpha}")
        if not (min_alpha <= max_alpha <= 1.0):
            raise ValueError(f"max_alpha must be in [min_alpha, 1], got {max_alpha}")
        if not (0.0 <= low_px < high_px):
            raise ValueError("expected 0 <= low_px < high_px")
        if jump_reset_px <= 0.0:
            raise ValueError(f"jump_reset_px must be positive, got {jump_reset_px}")
        self.min_alpha = float(min_alpha)
        self.max_alpha = float(max_alpha)
        self.low_px = float(low_px)
        self.high_px = float(high_px)
        self.jump_reset_px = float(jump_reset_px)
        self.enabled = bool(enabled)
        self._corners: np.ndarray | None = None
        self._dims: tuple[int, int] | None = None

    def reset(self) -> None:
        self._corners = None
        self._dims = None

    def update(
        self,
        corners: np.ndarray,
        rows: int,
        cols: int,
        *,
        force_reset: bool = False,
    ) -> np.ndarray:
        """Return smoothed ``(4, 2)`` float64 corners."""
        raw = np.asarray(corners, dtype=np.float64).reshape(4, 2)
        dims = (int(rows), int(cols))
        if (
            not self.enabled
            or force_reset
            or self._corners is None
            or self._dims != dims
        ):
            self._corners = raw.copy()
            self._dims = dims
            return raw.copy()

        disp = float(np.max(np.linalg.norm(raw - self._corners, axis=1)))
        if disp > self.jump_reset_px:
            self._corners = raw.copy()
            return raw.copy()

        if disp <= self.low_px:
            alpha = self.min_alpha
        elif disp >= self.high_px:
            alpha = self.max_alpha
        else:
            t = (disp - self.low_px) / (self.high_px - self.low_px)
            alpha = self.min_alpha + t * (self.max_alpha - self.min_alpha)

        self._corners = alpha * raw + (1.0 - alpha) * self._corners
        return self._corners.copy()


# ------------------------------------------------------------ occlusion masker
class OcclusionMasker:
    """Classical rectified-space occlusion mask (hands, fingers, dark/coloured pens).

    Produces a uint8 ``visible_mask`` matching the rectified grid size where
    ``255`` means visible paper/letters and ``0`` means occluded.  Designed to
    stay silent under even/dim lighting, gradients, vignettes, warm lighting and
    shadows while stopping AR lines cleanly at hands and pens.
    """

    def __init__(
        self,
        *,
        analysis_size: int = DEFAULT_OCCLUSION_ANALYSIS_SIZE,
        chroma_threshold: float = DEFAULT_CHROMA_THRESHOLD,
        dark_ratio: float = DEFAULT_DARK_RATIO,
        enabled: bool = DEFAULT_OCCLUSION_MASK,
    ) -> None:
        self.analysis_size = int(analysis_size)
        self.chroma_threshold = float(chroma_threshold)
        self.dark_ratio = float(dark_ratio)
        self.enabled = bool(enabled)

    def reset(self) -> None:
        """Stateless mask; kept for symmetric lifecycle resets."""

    def compute_visible_mask(
        self,
        raw_bgr: np.ndarray,
        homography: np.ndarray,
        rows: int,
        cols: int,
        cell_px: int,
    ) -> tuple[np.ndarray, float]:
        """Return ``(visible_mask_u8, occluded_fraction)`` at rectified size."""
        rect_w = int(cols * cell_px)
        rect_h = int(rows * cell_px)
        if not self.enabled or rect_w <= 0 or rect_h <= 0:
            return np.full((rect_h, rect_w), 255, dtype=np.uint8), 0.0

        # Warp into a compact analysis canvas for fast (~1 ms) masking.
        scale = min(1.0, float(self.analysis_size) / float(max(rect_w, rect_h)))
        aw = max(32, int(round(rect_w * scale)))
        ah = max(32, int(round(rect_h * scale)))
        scale_mat = np.array(
            [
                [aw / float(rect_w), 0.0, 0.0],
                [0.0, ah / float(rect_h), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        h_analysis = scale_mat @ np.asarray(homography, dtype=np.float64)
        warped_bgr = cv2.warpPerspective(
            raw_bgr,
            h_analysis,
            (aw, ah),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if warped_bgr.ndim == 2:
            warped_bgr = cv2.cvtColor(warped_bgr, cv2.COLOR_GRAY2BGR)

        # 1) Illumination-normalized chromaticity distance (fast 160px OpenCV split).
        #    Estimate paper colour from bright strided pixels (robust up to heavy dark occ).
        sub_bgr = warped_bgr[::4, ::4].astype(np.float32)
        sub_lum = 0.114 * sub_bgr[:, :, 0] + 0.587 * sub_bgr[:, :, 1] + 0.299 * sub_bgr[:, :, 2]
        lum_p80 = float(np.percentile(sub_lum, 80.0))
        paper_sel = sub_lum >= max(18.0, lum_p80 * 0.85)
        if int(np.count_nonzero(paper_sel)) < 16:
            paper_sel = sub_lum >= float(np.median(sub_lum))
        paper_bgr = np.median(sub_bgr[paper_sel], axis=0)
        paper_chroma = paper_bgr / (float(paper_bgr.sum()) + 1e-3)

        b_ch, g_ch, r_ch = cv2.split(warped_bgr.astype(np.float32))
        pix_sum = b_ch + g_ch + r_ch + 1e-3
        inv_sum = 1.0 / pix_sum
        db = b_ch * inv_sum - paper_chroma[0]
        dg = g_ch * inv_sum - paper_chroma[1]
        dr = r_ch * inv_sum - paper_chroma[2]
        chroma_thresh_sq = self.chroma_threshold * self.chroma_threshold
        chroma_mask = (
            ((db * db + dg * dg + dr * dr) >= chroma_thresh_sq) & (pix_sum >= 60.0)
        ).astype(np.uint8) * 255
        speckle_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        chroma_mask = cv2.morphologyEx(chroma_mask, cv2.MORPH_OPEN, speckle_k)

        # 2) Thick dark solid regions relative to bridged local paper brightness.
        lum = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        qw = max(16, aw // 4)
        qh = max(16, ah // 4)
        lum_small = cv2.resize(lum, (qw, qh), interpolation=cv2.INTER_AREA)
        cell_a = min(aw / float(max(1, cols)), ah / float(max(1, rows)))
        dil_k = max(5, int(round((cell_a * 2.4) / 4.0)) | 1)
        dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))
        local_bg_small = cv2.dilate(lum_small, dil_kernel)
        local_bg_small = cv2.GaussianBlur(local_bg_small, (5, 5), 0)
        local_bg = cv2.resize(local_bg_small, (aw, ah), interpolation=cv2.INTER_LINEAR)
        local_bg = np.maximum(local_bg, 16.0)

        dark_raw = (lum < local_bg * self.dark_ratio).astype(np.uint8) * 255
        open_k = max(5, int(round(cell_a * 0.30)) | 1)
        open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
        dark_cand = cv2.morphologyEx(dark_raw, cv2.MORPH_OPEN, open_kernel)

        # Reject "shadowed paper with printed letters": unlike a solid dark pen
        # (uniform ink_frac < 1.5% or striped body > 40%), shadowed paper holds
        # sparse dark letter strokes (1.5%-35% of pixels below 0.60 * local p80)
        # over a bright-enough local paper background (p90 - p2 >= 18).
        dark_mask = np.zeros_like(dark_cand)
        d_num, d_labels, d_stats, _d_cent = cv2.connectedComponentsWithStats(dark_cand, connectivity=8)
        for label in range(1, d_num):
            if int(d_stats[label, cv2.CC_STAT_AREA]) < 16:
                continue
            comp = d_labels == label
            vals = lum[comp]
            p2, p80, p90 = np.percentile(vals, (2.0, 80.0, 90.0))
            ink_frac = float(np.mean(vals < 0.60 * max(float(p80), 1.0)))
            if (p90 - p2) >= 18.0 and 0.015 <= ink_frac <= 0.35:
                continue
            dark_mask[comp] = 255

        occ_small = cv2.bitwise_or(chroma_mask, dark_mask)
        close_k = max(5, int(round(cell_a * 0.24)) | 1)
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        occ_small = cv2.morphologyEx(occ_small, cv2.MORPH_CLOSE, close_kernel)
        if np.any(occ_small):
            pad_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            occ_small = cv2.dilate(occ_small, pad_kernel, iterations=1)
        min_blob_area = max(16.0, 0.15 * cell_a * cell_a)
        num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(occ_small, connectivity=8)
        cleaned = np.zeros_like(occ_small)
        for label in range(1, num_labels):
            if float(stats[label, cv2.CC_STAT_AREA]) >= min_blob_area:
                cleaned[labels == label] = 255

        occluded_fraction = float(np.mean(cleaned > 0))
        vis_small = cv2.GaussianBlur(cv2.bitwise_not(cleaned), (3, 3), 0)
        if (aw, ah) != (rect_w, rect_h):
            vis_full = cv2.resize(vis_small, (rect_w, rect_h), interpolation=cv2.INTER_LINEAR)
        else:
            vis_full = vis_small
        return vis_full, occluded_fraction


# ------------------------------------------------------------ projection result
@dataclass
class ARProjectionResult:
    """Output of projecting cached word overlays onto one frame."""

    frame: np.ndarray = field(repr=False)
    projected: bool = False
    cache_hit: bool = False
    occluded_fraction: float = 0.0
    corner_reproj_error_px: float | None = None
    smoothed_corners: np.ndarray | None = field(default=None, repr=False)
    inverse_homography: np.ndarray | None = field(default=None, repr=False)
    word_colors: dict[str, tuple[int, int, int]] = field(default_factory=dict)
    visible_mask: np.ndarray | None = field(default=None, repr=False)


def _round_trip_reprojection_error(
    homography: np.ndarray,
    inverse_homography: np.ndarray,
    rows: int,
    cols: int,
    cell_px: int,
) -> float | None:
    rect = _rectified_corners(rows, cols, cell_px).reshape(-1, 1, 2).astype(np.float64)
    try:
        src = cv2.perspectiveTransform(rect, np.asarray(inverse_homography, dtype=np.float64))
        back = cv2.perspectiveTransform(src, np.asarray(homography, dtype=np.float64))
    except cv2.error:
        return None
    if not np.all(np.isfinite(back)):
        return None
    err = np.linalg.norm(back.reshape(-1, 2) - rect.reshape(-1, 2), axis=1)
    return float(np.mean(err))


def corner_reprojection_error(
    projected_corners: np.ndarray,
    reference_corners: np.ndarray,
) -> float:
    """Mean Euclidean corner error in source pixels (rotation-invariant cyclic shift)."""
    proj = np.asarray(projected_corners, dtype=np.float64).reshape(4, 2)
    ref = np.asarray(reference_corners, dtype=np.float64).reshape(4, 2)
    best = float("inf")
    for shift in range(4):
        rolled = np.roll(proj, shift, axis=0)
        err = float(np.mean(np.linalg.norm(rolled - ref, axis=1)))
        if err < best:
            best = err
    return best


class ARProjector:
    """End-to-end T5 overlay projector with caching, pose smoothing and occlusion."""

    def __init__(self, config: RuntimeConfig | None = None) -> None:
        cfg = config if config is not None else RuntimeConfig()
        self.cache = OverlayCanvasCache()
        self.smoother = PoseSmoother(
            min_alpha=cfg.smooth_alpha,
            max_alpha=max(cfg.smooth_alpha, DEFAULT_SMOOTH_MAX_ALPHA),
            enabled=cfg.smooth_pose,
        )
        self.masker = OcclusionMasker(enabled=cfg.occlusion_mask)

    def reset(self) -> None:
        self.cache.reset()
        self.smoother.reset()
        self.masker.reset()

    def project(
        self,
        raw_bgr: np.ndarray,
        grid: GridDetection | None,
        search: SearchResult | None,
        tracking: TrackingInfo | None = None,
        *,
        return_mask: bool = False,
    ) -> ARProjectionResult:
        """Project the cached overlay canvas onto a copy of ``raw_bgr``."""
        out = raw_bgr if raw_bgr.ndim == 3 else cv2.cvtColor(raw_bgr, cv2.COLOR_GRAY2BGR)

        force_reset = tracking is not None and (
            tracking.sheet_replaced
            or tracking.state in (TrackerState.LOST, TrackerState.SEARCH)
        )
        if grid is None or not grid.found or grid.corners is None or grid.homography is None:
            self.smoother.reset()
            return ARProjectionResult(frame=out.copy(), projected=False)

        if search is None or search.total_words == 0:
            if force_reset:
                self.smoother.reset()
            return ARProjectionResult(frame=out.copy(), projected=False)

        # Build/fetch cached premultiplied overlay even when 0 words found so colours stay stable.
        premul, word_colors, cache_hit = self.cache.get_premultiplied(
            grid.rows, grid.cols, grid.cell_px, search
        )
        if search.found_count == 0:
            if force_reset:
                self.smoother.reset()
            return ARProjectionResult(
                frame=out.copy(),
                projected=False,
                cache_hit=cache_hit,
                word_colors=word_colors,
            )

        smoothed = self.smoother.update(
            grid.corners, grid.rows, grid.cols, force_reset=force_reset
        )
        rect_corners = _rectified_corners(grid.rows, grid.cols, grid.cell_px)
        inv_h = cv2.getPerspectiveTransform(
            rect_corners, smoothed.astype(np.float32)
        ).astype(np.float64)
        fwd_h = cv2.getPerspectiveTransform(
            smoothed.astype(np.float32), rect_corners
        ).astype(np.float64)
        if not np.all(np.isfinite(inv_h)) or abs(float(inv_h[2, 2])) < 1e-12:
            return ARProjectionResult(
                frame=out.copy(),
                projected=False,
                cache_hit=cache_hit,
                word_colors=word_colors,
            )

        reproj_err = _round_trip_reprojection_error(
            fwd_h, inv_h, grid.rows, grid.cols, grid.cell_px
        )

        # Occlusion mask computed in rectified space using the smoothed homography.
        vis_mask, occ_frac = self.masker.compute_visible_mask(
            out, fwd_h, grid.rows, grid.cols, grid.cell_px
        )

        if self.masker.enabled and occ_frac > 0.0:
            vis4 = cv2.merge((vis_mask, vis_mask, vis_mask, vis_mask))
            masked = cv2.multiply(premul, vis4, scale=1.0 / 255.0)
        else:
            masked = premul

        # ROI-scoped warpPerspective + fast OpenCV premultiplied-alpha composite.
        h_img, w_img = out.shape[:2]
        x0 = max(0, int(math.floor(float(smoothed[:, 0].min()))) - 2)
        y0 = max(0, int(math.floor(float(smoothed[:, 1].min()))) - 2)
        x1 = min(w_img, int(math.ceil(float(smoothed[:, 0].max()))) + 3)
        y1 = min(h_img, int(math.ceil(float(smoothed[:, 1].max()))) + 3)
        composed = out.copy()
        if x1 > x0 and y1 > y0:
            shift = np.array(
                [[1.0, 0.0, -float(x0)], [0.0, 1.0, -float(y0)], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            inv_h_roi = shift @ inv_h
            roi_w, roi_h = x1 - x0, y1 - y0
            warped_bgra = cv2.warpPerspective(
                masked,
                inv_h_roi,
                (roi_w, roi_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0, 0),
            )
            inv_a = cv2.bitwise_not(cv2.extractChannel(warped_bgra, 3))
            inv_a3 = cv2.merge((inv_a, inv_a, inv_a))
            roi = composed[y0:y1, x0:x1]
            composed[y0:y1, x0:x1] = cv2.add(
                cv2.multiply(roi, inv_a3, scale=1.0 / 255.0),
                warped_bgra[:, :, :3],
            )

        return ARProjectionResult(
            frame=composed,
            projected=True,
            cache_hit=cache_hit,
            occluded_fraction=occ_frac,
            corner_reproj_error_px=reproj_err,
            smoothed_corners=smoothed,
            inverse_homography=inv_h,
            word_colors=word_colors,
            visible_mask=vis_mask if return_mask else None,
        )
