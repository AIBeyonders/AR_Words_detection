"""T4 — tracking, temporal stability and robustness (classical OpenCV + NumPy).

The module is composed of small deterministic pieces used by :class:`LiveLoop`:

* :class:`TrackerState` — explicit five-state machine
  ``SEARCH -> LOCK -> READ -> TRACK -> LOST -> SEARCH``.
* :class:`PoseTracker` — Lucas-Kanade optical flow (pyramidal, forward-backward
  checked) + ``cv2.findHomography`` with RANSAC constrained to the paper quad.
* :func:`focus_score` — illumination-robust directional sharpness computed on
  the rectified grid; blurred/unstable frames are never read.
* :class:`TemporalVoter` — per-cell confidence-weighted soft voting over the
  reader's top-3 candidates across frames.
* :class:`TrackingController` — orchestrates the state machine for one frame:
  full detection in ``SEARCH`` (and sparse refresh every
  ``redetect_interval`` frames), stabilization in ``LOCK``, multi-frame voting
  and orientation/search in ``READ``, KLT pose tracking + periodic verification
  in ``TRACK`` (full-detection fallback when tracked points drop or
  reprojection error rises), and transition to ``LOST`` -> ``SEARCH``.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Iterator, Sequence

import cv2
import numpy as np

from .config import (
    DEFAULT_BLUR_THRESHOLD,
    DEFAULT_GRID_CELL_PX,
    DEFAULT_REDETECT_INTERVAL,
    DEFAULT_STABLE_MOTION_PX,
    DEFAULT_VERIFY_EVERY,
    DEFAULT_VOTE_FRAMES,
    MIN_GRID_CELL_PX,
    RuntimeConfig,
)
from .grid import GridDetection, detect_grid, grid_from_corners
from .packet import FramePacket
from .reader import (
    VALID_ROTATIONS_DEG,
    LetterCandidate,
    LetterCell,
    LetterGrid,
    read_all_orientations,
    read_letter_grid,
)
from .search import (
    SearchResult,
    choose_orientation,
    search_with_orientation,
    search_words,
)
from .templates import ALPHABET
from .timing import StageTimer

# ------------------------------------------------------------ algorithm tuning
LOCK_STABLE_FRAMES = 2
MAX_FEATURES = 160
MIN_FEATURES = 16
REPLENISH_BELOW = 70
QUALITY_LEVEL = 0.01
MIN_FEATURE_DISTANCE = 7.0
FB_MAX_ERROR_PX = 1.0
RANSAC_REPROJ_THRESHOLD_PX = 2.5
MAX_REPROJECTION_ERROR_PX = 2.5
MIN_TRACK_INLIERS = 12
MIN_INLIER_RATIO = 0.35
MAX_TRACK_POINTS = 240

VERIFY_MIN_CONFIDENCE = 0.45
SHEET_CHANGE_FRACTION = 0.40
MIN_VALID_READ_FRACTION = 0.55
MIN_VERIFY_OBSERVATION_FRACTION = 0.25
VERIFY_IMPROVE_MARGIN = 0.05
REANCHOR_MAX_SHIFT_FRAC = 0.12
REFRESH_MIN_SHIFT_PX = 12.0

# State aliases for callers/tests.
DEFAULT_VOTE_FRAMES = DEFAULT_VOTE_FRAMES
DEFAULT_REDETECT_INTERVAL = DEFAULT_REDETECT_INTERVAL
DEFAULT_BLUR_THRESHOLD = DEFAULT_BLUR_THRESHOLD
DEFAULT_STABLE_MOTION_PX = DEFAULT_STABLE_MOTION_PX
DEFAULT_VERIFY_EVERY = DEFAULT_VERIFY_EVERY


# --------------------------------------------------------------------- states
class TrackerState(str, Enum):
    """Explicit T4 state-machine states (shown in the HUD)."""

    SEARCH = "SEARCH"
    LOCK = "LOCK"
    READ = "READ"
    TRACK = "TRACK"
    LOST = "LOST"


STATE_SEQUENCE: tuple[TrackerState, ...] = (
    TrackerState.SEARCH,
    TrackerState.LOCK,
    TrackerState.READ,
    TrackerState.TRACK,
    TrackerState.LOST,
)


# ----------------------------------------------------------------- blur gate
def _as_gray_u8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("image must be a non-empty single-channel array")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def focus_score(image: np.ndarray) -> float:
    """Directional, contrast-invariant focus score on the rectified grid.

    The rectified grid is reduced to a half-resolution analysis copy (cheap
    ~0.4 ms for a 640x640 default warp), then for each image axis the ratio of
    second-derivative standard deviation to mean absolute first-derivative
    magnitude is computed; the minimum of the two axes is returned.  An
    axis-aligned motion blur leaves the perpendicular axis sharp, so taking the
    minimum rejects blur in any direction.  Because numerator and denominator
    both scale with contrast, dim light, shadows and gradient illumination leave
    the score largely unchanged.

    Calibrated on the T4 synthetic data (default 64 px rectified cells): sharp
    clean/lighting/degraded grids score ~1.6-2.1, mild motion blur L=5 scores
    ~1.3-1.7, heavy motion blur L>=11 scores <=~1.15, and the blurred camera
    snapshot scores ~0.7.  See ``DEFAULT_BLUR_THRESHOLD``.
    """
    gray = _as_gray_u8(image)
    if min(gray.shape) < 4:
        return 0.0
    height, width = gray.shape[:2]
    if min(height, width) >= 96:
        gray = cv2.resize(
            gray,
            (max(4, width // 2), max(4, height // 2)),
            interpolation=cv2.INTER_AREA,
        )
    f = gray.astype(np.float32)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    gxx = cv2.Sobel(f, cv2.CV_32F, 2, 0, ksize=3)
    gyy = cv2.Sobel(f, cv2.CV_32F, 0, 2, ksize=3)
    mean_gx = float(np.mean(np.abs(gx)))
    mean_gy = float(np.mean(np.abs(gy)))
    if mean_gx + mean_gy <= 1e-3:
        return 0.0
    sharp_x = float(gxx.std()) / (mean_gx + 1e-6)
    sharp_y = float(gyy.std()) / (mean_gy + 1e-6)
    return float(min(sharp_x, sharp_y))


def is_blurry(image: np.ndarray, threshold: float = DEFAULT_BLUR_THRESHOLD) -> bool:
    """True when :func:`focus_score` is below ``threshold``."""
    return focus_score(image) < float(threshold)


# --------------------------------------------- native-scale focus probe (T4)
def native_cell_px(corners: np.ndarray, *, rows: int, cols: int) -> float:
    """Estimate the source-image cell pitch (pixels) of a tracked grid quad.

    Uses the average of the two horizontal edge lengths divided by ``cols`` and
    the two vertical edge lengths divided by ``rows``, then averages those two
    pitches.  Returns ``0.0`` for a non-finite/``wrong-shape`` quad.
    """
    if rows <= 0 or cols <= 0:
        raise ValueError(f"rows and cols must be positive, got {rows}x{cols}")
    quad = np.asarray(corners, dtype=np.float64)
    if quad.shape != (4, 2) or not np.all(np.isfinite(quad)):
        return 0.0
    top = float(np.linalg.norm(quad[1] - quad[0]))
    right = float(np.linalg.norm(quad[2] - quad[1]))
    bottom = float(np.linalg.norm(quad[2] - quad[3]))
    left = float(np.linalg.norm(quad[3] - quad[0]))
    horizontal_cell = (top + bottom) / (2.0 * float(cols))
    vertical_cell = (left + right) / (2.0 * float(rows))
    return 0.5 * (horizontal_cell + vertical_cell)


def focus_probe_cell_px(
    corners: np.ndarray,
    *,
    rows: int,
    cols: int,
    max_cell_px: int = DEFAULT_GRID_CELL_PX,
) -> int:
    """Choose the rectified cell size for the sharpness probe.

    Warping a far sheet (native cell ~28 px) up to the 64 px reader canvas
    softens strokes and lowers :func:`focus_score`, so the blur gate is
    evaluated at the sheet's native scale instead.  The probe is clamped to
    ``[min(MIN_GRID_CELL_PX, max_cell_px), max_cell_px]`` so it never
    downsamples a large sheet and never collapses below the readable cell floor.
    """
    cap = max(1, int(max_cell_px))
    native = native_cell_px(corners, rows=rows, cols=cols)
    if native <= 0.0:
        return cap
    floor = min(int(MIN_GRID_CELL_PX), cap)
    return int(max(floor, min(cap, int(round(native)))))


def grid_focus_score(
    raw_gray: np.ndarray,
    corners: np.ndarray,
    *,
    rows: int,
    cols: int,
    max_cell_px: int = DEFAULT_GRID_CELL_PX,
    cached_warped: np.ndarray | None = None,
    cached_cell_px: int | None = None,
) -> float:
    """Illumination-robust focus score of ``corners`` at native grid scale.

    The quad is rectified to square cells of
    :func:`focus_probe_cell_px` size (using the same cubic interpolation and
    replicated borders as :func:`grid_from_corners`) and scored with
    :func:`focus_score`.  When ``cached_warped`` already has exactly that cell
    size it is scored directly, avoiding a redundant warp.
    """
    probe_cell = focus_probe_cell_px(
        corners, rows=rows, cols=cols, max_cell_px=max_cell_px
    )
    if (
        cached_warped is not None
        and cached_cell_px is not None
        and int(cached_cell_px) == probe_cell
    ):
        return focus_score(cached_warped)

    quad = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    if quad.shape != (4, 2) or not np.all(np.isfinite(quad)):
        return 0.0
    try:
        gray = _as_gray_u8(raw_gray)
    except ValueError:
        return 0.0
    height, width = gray.shape[:2]
    quad = quad.copy()
    quad[:, 0] = np.clip(quad[:, 0], 0.0, width - 1.0)
    quad[:, 1] = np.clip(quad[:, 1], 0.0, height - 1.0)
    rect_width = int(cols) * probe_cell
    rect_height = int(rows) * probe_cell
    destination = np.array(
        [
            [0.0, 0.0],
            [rect_width, 0.0],
            [rect_width, rect_height],
            [0.0, rect_height],
        ],
        dtype=np.float32,
    )
    try:
        homography = cv2.getPerspectiveTransform(
            quad.astype(np.float32), destination
        )
    except cv2.error:
        return 0.0
    if not np.all(np.isfinite(homography)) or abs(float(homography[2, 2])) < 1e-12:
        return 0.0
    warped = cv2.warpPerspective(
        gray,
        homography,
        (rect_width, rect_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return focus_score(warped)


# ---------------------------------------------------------------- pose track
@dataclass
class TrackResult:
    """Outcome of one optical-flow + RANSAC homography tracking step."""

    ok: bool
    reason: str = ""
    homography: np.ndarray | None = None
    prev_points: np.ndarray | None = None
    curr_points: np.ndarray | None = None
    inlier_mask: np.ndarray | None = None
    tracked: int = 0
    inliers: int = 0
    inlier_ratio: float = 0.0
    reprojection_error_px: float | None = None
    motion_px: float = 0.0
    corners: np.ndarray | None = None


def _project_homography(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    hom = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
    out = hom @ np.asarray(homography, dtype=np.float64).T
    w = out[:, 2:3]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    return out[:, :2] / w


def _signed_area(quad: np.ndarray) -> float:
    pts = np.asarray(quad, dtype=np.float64).reshape(-1, 2)
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _is_convex_quad(quad: np.ndarray, eps: float = 1e-6) -> bool:
    pts = np.asarray(quad, dtype=np.float64).reshape(-1, 2)
    if pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
        return False
    signs = []
    for i in range(4):
        a = pts[i]
        b = pts[(i + 1) % 4]
        c = pts[(i + 2) % 4]
        e1 = b - a
        e2 = c - b
        cross = float(e1[0] * e2[1] - e1[1] * e2[0])
        if abs(cross) <= eps:
            return False
        signs.append(cross > 0)
    return all(signs) or not any(signs)


class PoseTracker:
    """Lucas-Kanade optical flow + RANSAC homography tracker."""

    def __init__(
        self,
        *,
        max_features: int = MAX_FEATURES,
        min_features: int = MIN_FEATURES,
        quality_level: float = QUALITY_LEVEL,
        min_distance: float = MIN_FEATURE_DISTANCE,
        fb_max_error_px: float = FB_MAX_ERROR_PX,
        ransac_reproj_threshold_px: float = RANSAC_REPROJ_THRESHOLD_PX,
        max_reprojection_error_px: float = MAX_REPROJECTION_ERROR_PX,
        min_inliers: int = MIN_TRACK_INLIERS,
        min_inlier_ratio: float = MIN_INLIER_RATIO,
    ) -> None:
        if max_features <= 0 or min_features <= 0:
            raise ValueError("feature counts must be positive")
        if not (0.0 < quality_level <= 1.0):
            raise ValueError("quality_level must be in (0, 1]")
        if min_distance <= 0:
            raise ValueError("min_distance must be positive")
        if fb_max_error_px <= 0:
            raise ValueError("fb_max_error_px must be positive")
        if ransac_reproj_threshold_px <= 0:
            raise ValueError("ransac_reproj_threshold_px must be positive")
        if max_reprojection_error_px <= 0:
            raise ValueError("max_reprojection_error_px must be positive")
        if min_inliers < 4:
            raise ValueError("min_inliers must be >= 4")
        if not (0.0 < min_inlier_ratio <= 1.0):
            raise ValueError("min_inlier_ratio must be in (0, 1]")
        self.max_features = int(max_features)
        self.min_features = int(min_features)
        self.quality_level = float(quality_level)
        self.min_distance = float(min_distance)
        self.fb_max_error_px = float(fb_max_error_px)
        self.ransac_reproj_threshold_px = float(ransac_reproj_threshold_px)
        self.max_reprojection_error_px = float(max_reprojection_error_px)
        self.min_inliers = int(min_inliers)
        self.min_inlier_ratio = float(min_inlier_ratio)

    @staticmethod
    def _paper_mask(shape: tuple[int, int], corners: np.ndarray) -> np.ndarray:
        mask = np.zeros(shape, dtype=np.uint8)
        pts = np.round(np.asarray(corners, dtype=np.float64)).astype(np.int32)
        cv2.fillConvexPoly(mask, pts.reshape(-1, 2), 255)
        return mask

    def detect_features(self, gray: np.ndarray, corners: np.ndarray) -> np.ndarray:
        """Detect Shi-Tomasi corners inside the paper quad."""
        image = _as_gray_u8(gray)
        quad = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
        if quad.shape != (4, 2) or not np.all(np.isfinite(quad)):
            return np.empty((0, 2), dtype=np.float32)
        h, w = image.shape[:2]
        mask = self._paper_mask((h, w), quad)
        if cv2.countNonZero(mask) < 16:
            return np.empty((0, 2), dtype=np.float32)
        pts = cv2.goodFeaturesToTrack(
            image,
            maxCorners=self.max_features,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            mask=mask,
            blockSize=7,
            useHarrisDetector=False,
        )
        if pts is None or len(pts) < self.min_features:
            relaxed = cv2.goodFeaturesToTrack(
                image,
                maxCorners=self.max_features,
                qualityLevel=max(0.0005, self.quality_level * 0.25),
                minDistance=self.min_distance,
                mask=mask,
                blockSize=7,
                useHarrisDetector=False,
            )
            if relaxed is not None and (pts is None or len(relaxed) > len(pts)):
                pts = relaxed
        if pts is None or len(pts) == 0:
            return np.empty((0, 2), dtype=np.float32)
        return pts.reshape(-1, 2).astype(np.float32)

    def track(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        prev_points: np.ndarray | None,
        prev_corners: np.ndarray,
    ) -> TrackResult:
        """Track points from ``prev_gray`` to ``curr_gray`` and fit a RANSAC homography."""
        prev = _as_gray_u8(prev_gray)
        curr = _as_gray_u8(curr_gray)
        if prev.shape != curr.shape:
            raise ValueError(
                f"prev_gray and curr_gray must have the same shape, got {prev.shape} vs {curr.shape}"
            )
        quad = np.asarray(prev_corners, dtype=np.float64).reshape(-1, 2)
        if quad.shape != (4, 2) or not np.all(np.isfinite(quad)):
            return TrackResult(ok=False, reason="invalid_corners")
        if prev_points is None:
            return TrackResult(ok=False, reason="no_points", tracked=0)
        pts = np.asarray(prev_points, dtype=np.float32).reshape(-1, 2)
        if pts.shape[0] < 4 or not np.all(np.isfinite(pts)):
            return TrackResult(ok=False, reason="no_points", tracked=int(pts.shape[0]))

        p0 = pts.reshape(-1, 1, 2)
        try:
            p1, status_f, _err_f = cv2.calcOpticalFlowPyrLK(
                prev,
                curr,
                p0,
                None,
                winSize=(21, 21),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
                minEigThreshold=1e-4,
            )
            if p1 is None or status_f is None:
                return TrackResult(ok=False, reason="optical_flow_failed", tracked=0)
            p0_back, status_b, _err_b = cv2.calcOpticalFlowPyrLK(
                curr,
                prev,
                p1,
                None,
                winSize=(21, 21),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
                minEigThreshold=1e-4,
            )
        except cv2.error:
            return TrackResult(ok=False, reason="optical_flow_failed", tracked=0)
        if p0_back is None or status_b is None:
            return TrackResult(ok=False, reason="optical_flow_failed", tracked=0)

        fwd_pts = p1.reshape(-1, 2).astype(np.float64)
        back_pts = p0_back.reshape(-1, 2).astype(np.float64)
        src_all = p0.reshape(-1, 2).astype(np.float64)
        valid = (
            (status_f.reshape(-1) == 1)
            & (status_b.reshape(-1) == 1)
            & np.all(np.isfinite(fwd_pts), axis=1)
            & np.all(np.isfinite(back_pts), axis=1)
        )
        fb_error = np.linalg.norm(back_pts - src_all, axis=1)
        valid &= fb_error <= self.fb_max_error_px
        h, w = curr.shape[:2]
        valid &= (
            (fwd_pts[:, 0] >= 0.0)
            & (fwd_pts[:, 0] <= w - 1.0)
            & (fwd_pts[:, 1] >= 0.0)
            & (fwd_pts[:, 1] <= h - 1.0)
        )
        tracked = int(valid.sum())
        result = TrackResult(
            ok=False,
            prev_points=src_all[valid],
            curr_points=fwd_pts[valid],
            tracked=tracked,
        )
        if tracked < 4:
            result.reason = "few_points"
            return result

        src = src_all[valid]
        dst = fwd_pts[valid]
        try:
            homography, mask = cv2.findHomography(
                src, dst, cv2.RANSAC, self.ransac_reproj_threshold_px
            )
        except cv2.error:
            result.reason = "homography_failed"
            return result
        if homography is None or mask is None:
            result.reason = "homography_failed"
            return result
        homography = np.asarray(homography, dtype=np.float64)
        if not np.all(np.isfinite(homography)):
            result.reason = "invalid_homography"
            return result
        if abs(float(homography[2, 2])) < 1e-12:
            result.reason = "invalid_homography"
            return result
        homography = homography / float(homography[2, 2])
        inlier_mask = mask.reshape(-1).astype(bool)
        inliers = int(inlier_mask.sum())
        ratio = float(inliers) / float(tracked) if tracked else 0.0
        result.homography = homography
        result.inlier_mask = inlier_mask
        result.inliers = inliers
        result.inlier_ratio = ratio
        if inliers == 0:
            result.reason = "no_inliers"
            return result

        projected = _project_homography(homography, src[inlier_mask])
        errors = np.linalg.norm(projected - dst[inlier_mask], axis=1)
        reproj = float(np.mean(errors))
        result.reprojection_error_px = reproj

        try:
            mapped_corners = _project_homography(homography, quad)
        except (ValueError, FloatingPointError):
            result.reason = "invalid_corners"
            return result
        if not np.all(np.isfinite(mapped_corners)):
            result.reason = "invalid_corners"
            return result
        result.corners = mapped_corners
        disp = np.linalg.norm(mapped_corners - quad, axis=1)
        result.motion_px = float(np.max(disp)) if disp.size else 0.0

        # Geometric sanity: quad stays convex, same orientation, non-degenerate
        # and still overlaps the frame.
        area_prev = abs(_signed_area(quad))
        area_new = abs(_signed_area(mapped_corners))
        if area_prev <= 1e-6 or area_new < max(80.0, 0.05 * area_prev):
            result.reason = "degenerate_quad"
            return result
        if (_signed_area(mapped_corners) > 0) != (_signed_area(quad) > 0):
            result.reason = "flipped_quad"
            return result
        if not _is_convex_quad(mapped_corners):
            result.reason = "nonconvex_quad"
            return result
        if (
            mapped_corners[:, 0].max() < 0
            or mapped_corners[:, 0].min() > w - 1
            or mapped_corners[:, 1].max() < 0
            or mapped_corners[:, 1].min() > h - 1
        ):
            result.reason = "paper_outside_frame"
            return result

        if inliers < self.min_inliers:
            result.reason = "few_inliers"
            return result
        if ratio < self.min_inlier_ratio:
            result.reason = "low_inlier_ratio"
            return result
        if reproj > self.max_reprojection_error_px:
            result.reason = "high_reprojection_error"
            return result
        result.ok = True
        result.reason = "ok"
        return result


# --------------------------------------------------------------- temporal vote
class TemporalVoter:
    """Per-cell confidence-weighted soft voting over top-3 letter candidates."""

    def __init__(self, rows: int, cols: int) -> None:
        if rows <= 0 or cols <= 0:
            raise ValueError(f"rows/cols must be positive, got {rows}x{cols}")
        self.rows = int(rows)
        self.cols = int(cols)
        n = self.rows * self.cols
        self._scores = np.zeros((n, len(ALPHABET)), dtype=np.float64)
        self._top_counts = np.zeros((n, len(ALPHABET)), dtype=np.int32)
        self._observations = np.zeros(n, dtype=np.int32)
        self._frames = 0
        self._alpha_index = {letter: idx for idx, letter in enumerate(ALPHABET)}

    @property
    def frames(self) -> int:
        return self._frames

    @property
    def observations(self) -> np.ndarray:
        return self._observations.reshape(self.rows, self.cols).copy()

    @property
    def observation_fraction(self) -> float:
        return float(np.mean(self._observations > 0))

    def update(
        self,
        grid: LetterGrid,
        *,
        min_confidence: float = 0.0,
        reference: LetterGrid | None = None,
        improve_margin: float = 0.0,
    ) -> bool:
        """Accumulate one letter reading; returns True if the voted matrix changed.

        ``min_confidence`` drops low-confidence cells (used during verification
        so occluded cells cannot corrupt the votes).  When ``reference`` is
        given, a differing reading is only accepted if it is substantially more
        confident than the cached letter (``confidence >= cached + margin``),
        keeping a stable locked matrix against noisy/occluded verification
        frames while still allowing genuinely stronger corrections.
        """
        if (grid.rows, grid.cols) != (self.rows, self.cols):
            raise ValueError(
                f"grid shape {(grid.rows, grid.cols)} does not match voter "
                f"{(self.rows, self.cols)}"
            )
        if reference is not None and (reference.rows, reference.cols) != (self.rows, self.cols):
            raise ValueError("reference grid shape does not match voter")
        before = tuple(self.letter_rows())
        self._frames += 1
        for idx, cell in enumerate(grid.cells):
            if cell.letter == "?" or cell.confidence <= 0.0:
                continue
            if cell.confidence < float(min_confidence):
                continue
            if reference is not None:
                cached = reference.cell(cell.row, cell.col)
                if (
                    cached.letter != "?"
                    and cached.letter != cell.letter
                    and cell.confidence < cached.confidence + float(improve_margin)
                ):
                    continue
            candidates = cell.candidates
            if not candidates:
                candidates = (LetterCandidate(cell.letter, max(float(cell.confidence), 1e-6)),)
            used = False
            for candidate in candidates:
                col = self._alpha_index.get(candidate.letter)
                if col is None or candidate.score <= 0.0:
                    continue
                self._scores[idx, col] += float(candidate.score)
                used = True
            if not used:
                continue
            self._observations[idx] += 1
            top_col = self._alpha_index.get(cell.letter)
            if top_col is not None:
                self._top_counts[idx, top_col] += 1
        after = tuple(self.letter_rows())
        return after != before

    def update_many(self, grids: Sequence[LetterGrid]) -> bool:
        changed = False
        for grid in grids:
            changed = self.update(grid) or changed
        return changed

    def _cell_scores(self, idx: int) -> np.ndarray:
        obs = int(self._observations[idx])
        if obs <= 0:
            return np.zeros(len(ALPHABET), dtype=np.float64)
        return self._scores[idx] / float(obs)

    def winner_index(self, idx: int) -> int | None:
        if int(self._observations[idx]) <= 0:
            return None
        # np.argmax returns the first maximum, matching stable argsort on ties.
        return int(np.argmax(self._cell_scores(idx)))

    def letter_rows(self) -> list[str]:
        rows: list[str] = []
        for r in range(self.rows):
            chars: list[str] = []
            for c in range(self.cols):
                idx = r * self.cols + c
                winner = self.winner_index(idx)
                chars.append(ALPHABET[winner] if winner is not None else "?")
            rows.append("".join(chars))
        return rows

    @property
    def matrix(self) -> tuple[str, ...]:
        return tuple(self.letter_rows())

    def agreement(self) -> float:
        """Mean top-1 vote share over observed cells (0..1)."""
        values: list[float] = []
        for idx in range(self.rows * self.cols):
            obs = int(self._observations[idx])
            if obs <= 0:
                continue
            values.append(float(self._top_counts[idx].max()) / float(obs))
        return float(np.mean(values)) if values else 0.0

    def build_grid(
        self,
        *,
        rotation_deg: int = 0,
        cell_px: int = 64,
        mode: str = "combined",
    ) -> LetterGrid:
        cells: list[LetterCell] = []
        for idx in range(self.rows * self.cols):
            row, col = divmod(idx, self.cols)
            obs = int(self._observations[idx])
            if obs <= 0:
                cells.append(
                    LetterCell(row=row, col=col, letter="?", confidence=0.0, candidates=())
                )
                continue
            scores = self._cell_scores(idx)
            order = np.argsort(-scores, kind="stable")[:3]
            candidates = tuple(
                LetterCandidate(
                    letter=ALPHABET[int(letter_idx)],
                    score=float(np.clip(scores[letter_idx], 0.0, 1.0)),
                )
                for letter_idx in order
            )
            top = candidates[0]
            cells.append(
                LetterCell(
                    row=row,
                    col=col,
                    letter=top.letter,
                    confidence=float(np.clip(top.score, 0.0, 1.0)),
                    candidates=candidates,
                )
            )
        return LetterGrid(
            rows=self.rows,
            cols=self.cols,
            cells=tuple(cells),
            rotation_deg=rotation_deg,
            cell_px=int(cell_px),
            mode=mode,
        )


# -------------------------------------------------------------- tracking info
@dataclass
class TrackingInfo:
    """Diagnostics for one frame's tracking/state-machine step."""

    state: TrackerState = TrackerState.SEARCH
    previous_state: TrackerState | None = None
    transition_count: int = 0
    full_detection: bool = False
    tracking_ok: bool = False
    tracked_points: int = 0
    inliers: int = 0
    inlier_ratio: float = 0.0
    reprojection_error_px: float | None = None
    motion_px: float = 0.0
    blur_score: float | None = None
    blurry: bool = False
    stable: bool = False
    skipped_blur: bool = False
    vote_frames: int = 0
    votes_required: int = 0
    votes_complete: bool = False
    letter_matrix_changed: bool = False
    search_reran: bool = False
    sheet_replaced: bool = False
    reanchored: bool = False
    verified: bool = False
    reason: str = ""
    points: np.ndarray | None = field(default=None, repr=False, compare=False)
    inlier_mask: np.ndarray | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "previous_state": self.previous_state.value if self.previous_state else None,
            "transition_count": int(self.transition_count),
            "full_detection": bool(self.full_detection),
            "tracking_ok": bool(self.tracking_ok),
            "tracked_points": int(self.tracked_points),
            "inliers": int(self.inliers),
            "inlier_ratio": float(self.inlier_ratio),
            "reprojection_error_px": (
                float(self.reprojection_error_px)
                if self.reprojection_error_px is not None
                else None
            ),
            "motion_px": float(self.motion_px),
            "blur_score": float(self.blur_score) if self.blur_score is not None else None,
            "blurry": bool(self.blurry),
            "stable": bool(self.stable),
            "skipped_blur": bool(self.skipped_blur),
            "vote_frames": int(self.vote_frames),
            "votes_required": int(self.votes_required),
            "votes_complete": bool(self.votes_complete),
            "letter_matrix_changed": bool(self.letter_matrix_changed),
            "search_reran": bool(self.search_reran),
            "sheet_replaced": bool(self.sheet_replaced),
            "reanchored": bool(self.reanchored),
            "verified": bool(self.verified),
            "reason": self.reason,
        }


# ------------------------------------------------------------------ controller
class TrackingController:
    """State-machine controller for T4; call :meth:`step` once per frame."""

    def __init__(self, config: RuntimeConfig, words: Sequence[str] = ()) -> None:
        config.validate()
        self.config = config
        self.words = tuple(words)
        self.pose = PoseTracker()
        self.state = TrackerState.SEARCH
        self.state_history: list[TrackerState] = []
        self.transitions: list[tuple[int, TrackerState, TrackerState]] = []
        self.full_detection_count = 0
        self.search_run_count = 0
        self.read_count = 0
        self.verify_count = 0
        self.frames_processed = 0
        self._lock_rows = 0
        self._lock_cols = 0
        self._lock_cell_px = int(config.grid_cell_px)
        self._init_runtime()

    # ------------------------------------------------------------- lifecycle
    def _init_runtime(self) -> None:
        self._grid: GridDetection | None = None
        self._frame_grid: GridDetection | None = None
        self._letters: LetterGrid | None = None
        self._search: SearchResult | None = None
        self._voters: dict[int, TemporalVoter] = {}
        self._vote_frames = 0
        self._votes_complete = False
        self._locked_rotation = 0
        self._prev_gray: np.ndarray | None = None
        self._prev_points: np.ndarray | None = None
        self._prev_corners: np.ndarray | None = None
        self._stable_count = 0
        self._frames_since_detect = 0
        self._frames_since_verify = 0
        self._pending_lock = False

    def _clear_lock(self) -> None:
        self._grid = None
        self._letters = None
        self._search = None
        self._voters = {}
        self._vote_frames = 0
        self._votes_complete = False
        self._locked_rotation = 0
        self._prev_gray = None
        self._prev_points = None
        self._prev_corners = None
        self._stable_count = 0
        self._frames_since_verify = 0
        self._lock_rows = 0
        self._lock_cols = 0
        self._pending_lock = False

    def _reset_observations(self) -> None:
        self._letters = None
        self._search = None
        self._voters = {}
        self._vote_frames = 0
        self._votes_complete = False
        self._locked_rotation = 0

    def reset(self) -> None:
        """Reset state machine, caches and counters (used by the ``r`` key)."""
        self.pose = PoseTracker()
        self.state = TrackerState.SEARCH
        self.state_history.clear()
        self.transitions.clear()
        self.full_detection_count = 0
        self.search_run_count = 0
        self.read_count = 0
        self.verify_count = 0
        self.frames_processed = 0
        self._lock_rows = 0
        self._lock_cols = 0
        self._lock_cell_px = int(self.config.grid_cell_px)
        self._init_runtime()

    @property
    def locked_rotation(self) -> int:
        return self._locked_rotation

    @property
    def locked_letters(self) -> LetterGrid | None:
        return self._letters

    @property
    def locked_search(self) -> SearchResult | None:
        return self._search

    @property
    def vote_frames(self) -> int:
        return self._vote_frames

    @property
    def transition_count(self) -> int:
        return len(self.transitions)

    @property
    def full_detection_fraction(self) -> float:
        if self.frames_processed <= 0:
            return 0.0
        return float(self.full_detection_count) / float(self.frames_processed)

    # --------------------------------------------------------------- helpers
    @contextmanager
    def _timed(self, timer: StageTimer | None, name: str) -> Iterator[None]:
        if timer is None:
            yield
        else:
            with timer.stage(name):
                yield

    def _transition(
        self,
        new_state: TrackerState,
        info: TrackingInfo,
        frame_index: int,
    ) -> None:
        if new_state == self.state:
            return
        old = self.state
        self.state = new_state
        self.transitions.append((int(frame_index), old, new_state))
        info.transition_count = len(self.transitions)
        if info.previous_state is None or info.previous_state == old:
            # First transition of this step: remember the source state.
            info.previous_state = old
        info.state = new_state

    @staticmethod
    def _klt_gray(packet: FramePacket) -> np.ndarray:
        image = packet.gray if packet.gray is not None else packet.raw_gray
        if image is None:
            image = packet.raw
        if image is None:
            raise ValueError("FramePacket has no grayscale/image data for tracking")
        if image.ndim == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image

    @staticmethod
    def _warp_gray(packet: FramePacket) -> np.ndarray:
        image = packet.raw_gray if packet.raw_gray is not None else packet.gray
        if image is None:
            image = packet.raw
        if image.ndim == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image

    def _full_detect(
        self,
        packet: FramePacket,
        info: TrackingInfo,
        timer: StageTimer | None,
    ) -> GridDetection:
        cfg = self.config
        with self._timed(timer, "detect"):
            grid = detect_grid(
                packet.gray,
                raw_gray=packet.raw_gray,
                detect_input=packet.detect_input,
                detect_scale=packet.detect_scale,
                cell_px=cfg.grid_cell_px,
            )
        self.full_detection_count += 1
        info.full_detection = True
        self._frames_since_detect = 0
        return grid

    def _init_tracker(
        self,
        packet: FramePacket,
        corners: np.ndarray,
        timer: StageTimer | None = None,
    ) -> None:
        gray = self._klt_gray(packet)
        quad = np.asarray(corners, dtype=np.float64).reshape(4, 2).copy()
        with self._timed(timer, "track"):
            points = self.pose.detect_features(gray, quad)
        self._prev_gray = gray
        self._prev_points = points
        self._prev_corners = quad

    def _attempt_track(
        self,
        packet: FramePacket,
        info: TrackingInfo,
        timer: StageTimer | None,
    ) -> tuple[TrackResult | None, GridDetection | None, float | None]:
        if (
            self._prev_gray is None
            or self._prev_points is None
            or self._prev_corners is None
            or len(self._prev_points) < 4
            or self._grid is None
        ):
            info.tracking_ok = False
            info.reason = "no_tracking_reference"
            return None, None, None
        gray = self._klt_gray(packet)
        with self._timed(timer, "track"):
            try:
                result = self.pose.track(
                    self._prev_gray, gray, self._prev_points, self._prev_corners
                )
            except ValueError:
                result = TrackResult(ok=False, reason="shape_mismatch")
            info.tracked_points = int(result.tracked)
            info.inliers = int(result.inliers)
            info.inlier_ratio = float(result.inlier_ratio)
            info.reprojection_error_px = result.reprojection_error_px
            info.motion_px = float(result.motion_px)
            info.points = result.curr_points
            info.inlier_mask = result.inlier_mask
            info.tracking_ok = bool(result.ok)
            if not result.ok:
                info.reason = result.reason
                return result, None, None
            raw_gray = self._warp_gray(packet)
            new_grid = grid_from_corners(
                raw_gray,
                result.corners,
                rows=self._lock_rows,
                cols=self._lock_cols,
                cell_px=self._lock_cell_px,
                score=1.0,
                corners_refined=False,
                order=False,
            )
            if not new_grid.found or new_grid.warped is None:
                info.tracking_ok = False
                info.reason = "grid_build_failed"
                return result, None, None
            # Focus gate on a native-scale probe (avoids penalizing far sheets
            # whose cells are upsampled onto the 64 px reader canvas).
            blur_score = grid_focus_score(
                raw_gray,
                result.corners,
                rows=self._lock_rows,
                cols=self._lock_cols,
                max_cell_px=self._lock_cell_px,
                cached_warped=new_grid.warped,
                cached_cell_px=new_grid.cell_px,
            )
            info.blur_score = blur_score
            info.blurry = blur_score < float(self.config.blur_threshold)
            info.stable = (not info.blurry) and (
                result.motion_px <= float(self.config.stable_motion_px)
            )
            # Advance the KLT reference; replenish features when depleted.
            assert result.corners is not None
            self._prev_gray = gray
            self._prev_corners = result.corners.copy()
            if result.curr_points is not None and result.inlier_mask is not None:
                inlier_pts = result.curr_points[result.inlier_mask]
            else:
                inlier_pts = np.empty((0, 2), dtype=np.float32)
            if len(inlier_pts) < REPLENISH_BELOW:
                extra = self.pose.detect_features(gray, result.corners)
                if len(extra) > 0:
                    inlier_pts = (
                        np.vstack([inlier_pts, extra]) if len(inlier_pts) > 0 else extra
                    )
                    if len(inlier_pts) > MAX_TRACK_POINTS:
                        inlier_pts = inlier_pts[:MAX_TRACK_POINTS]
            self._prev_points = np.asarray(inlier_pts, dtype=np.float32).reshape(-1, 2)
            return result, new_grid, blur_score

    @staticmethod
    def _match_corners_by_order(fresh: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """Roll cyclic corner order of ``fresh`` to best match ``reference``."""
        f = np.asarray(fresh, dtype=np.float64).reshape(4, 2)
        r = np.asarray(reference, dtype=np.float64).reshape(4, 2)
        best = f
        best_cost = float("inf")
        for shift in range(4):
            candidate = np.roll(f, shift, axis=0)
            cost = float(np.mean(np.linalg.norm(candidate - r, axis=1)))
            if cost < best_cost:
                best_cost = cost
                best = candidate
        return best.copy()

    def _read_and_vote(
        self,
        packet: FramePacket,
        grid: GridDetection,
        info: TrackingInfo,
        timer: StageTimer | None,
        frame_index: int,
    ) -> bool:
        """Read all four orientations and update temporal votes.

        Returns True when voting is complete and the controller transitioned to
        ``TRACK`` (search ran on the voted matrix).
        """
        assert grid.warped is not None
        with self._timed(timer, "letters"):
            grids = read_all_orientations(
                grid.warped,
                rows=grid.rows,
                cols=grid.cols,
                cell_px=grid.cell_px,
            )
        self.read_count += 1
        if not self._voters:
            self._voters = {
                int(deg): TemporalVoter(grid.rows, grid.cols)
                for deg in VALID_ROTATIONS_DEG
            }
        changed_any = False
        for deg, orientation_grid in zip(VALID_ROTATIONS_DEG, grids):
            changed_any = self._voters[int(deg)].update(orientation_grid) or changed_any
        self._vote_frames += 1
        info.vote_frames = self._vote_frames
        info.letter_matrix_changed = bool(changed_any)
        required = max(1, int(self.config.vote_frames))
        max_votes = required + 3
        ready = self._vote_frames >= required and (
            not changed_any or required <= 1 or self._vote_frames >= max_votes
        )
        if not ready:
            info.reason = "voting"
            return False

        voted_grids = tuple(
            self._voters[int(deg)].build_grid(
                rotation_deg=int(deg),
                cell_px=grid.cell_px,
            )
            for deg in VALID_ROTATIONS_DEG
        )
        if self.words:
            with self._timed(timer, "search"):
                result = search_with_orientation(
                    voted_grids,
                    self.words,
                    tolerant=self.config.tolerant_search,
                )
            self.search_run_count += 1
            selected = next(
                item
                for item in voted_grids
                if item.rotation_deg == result.orientation_deg
            )
            self._letters = selected
            self._search = result
            self._locked_rotation = int(result.orientation_deg)
        else:
            decision = choose_orientation(voted_grids, [])
            self._letters = decision.grid
            self._search = None
            self._locked_rotation = int(decision.rotation_deg)
        self._votes_complete = True
        info.votes_complete = True
        info.reason = "voted"
        self._transition(TrackerState.TRACK, info, frame_index)
        return True

    def _relock(
        self,
        packet: FramePacket,
        grid: GridDetection,
        info: TrackingInfo,
        frame_index: int,
        *,
        reason: str,
        sheet_replaced: bool,
        timer: StageTimer | None = None,
    ) -> None:
        self._reset_observations()
        self._grid = grid
        self._frame_grid = grid
        self._lock_rows = int(grid.rows)
        self._lock_cols = int(grid.cols)
        self._lock_cell_px = int(grid.cell_px)
        self._stable_count = 0
        self._frames_since_verify = 0
        assert grid.corners is not None
        self._init_tracker(packet, grid.corners, timer)
        self._transition(TrackerState.LOCK, info, frame_index)
        if sheet_replaced:
            info.sheet_replaced = True
        info.reason = reason

    def _verify_locked(
        self,
        packet: FramePacket,
        grid: GridDetection,
        info: TrackingInfo,
        timer: StageTimer | None,
        frame_index: int,
    ) -> None:
        if grid.warped is None or self._letters is None:
            info.reason = "verify_no_letters"
            return
        info.verified = True
        self.verify_count += 1
        with self._timed(timer, "letters"):
            verified_grid = read_letter_grid(
                grid.warped,
                rows=grid.rows,
                cols=grid.cols,
                cell_px=grid.cell_px,
                rotation_deg=self._locked_rotation,
            )
        self.read_count += 1
        total = int(grid.rows * grid.cols)
        cached = self._letters
        valid_cells = 0
        changed_cells = 0
        for cell in verified_grid.cells:
            if cell.letter == "?" or cell.confidence < VERIFY_MIN_CONFIDENCE:
                continue
            valid_cells += 1
            if cell.letter != cached.cell(cell.row, cell.col).letter:
                changed_cells += 1
        valid_fraction = valid_cells / float(total) if total else 0.0
        changed_fraction = changed_cells / float(total) if total else 0.0

        if (
            valid_fraction >= MIN_VALID_READ_FRACTION
            and changed_fraction >= SHEET_CHANGE_FRACTION
        ):
            info.sheet_replaced = True
            self._frame_grid = GridDetection(
                found=False,
                reason="sheet_replaced",
                score=0.0,
                candidates_considered=0,
            )
            self._transition(TrackerState.LOST, info, frame_index)
            self._clear_lock()
            info.reason = "sheet_replaced"
            return

        if valid_fraction < MIN_VERIFY_OBSERVATION_FRACTION:
            # Before assuming heavy occlusion, check whether the sheet jumped to
            # another 90/180/270 orientation (e.g. sudden 90 deg rotation).
            with self._timed(timer, "letters"):
                alt_grids = read_all_orientations(
                    grid.warped,
                    rows=grid.rows,
                    cols=grid.cols,
                    cell_px=grid.cell_px,
                )
            self.read_count += 1
            best_other_valid = 0.0
            for alt in alt_grids:
                if int(alt.rotation_deg) == int(self._locked_rotation):
                    continue
                alt_valid = sum(
                    1
                    for cell in alt.cells
                    if cell.letter != "?" and cell.confidence >= VERIFY_MIN_CONFIDENCE
                )
                alt_frac = alt_valid / float(total) if total else 0.0
                if alt_frac > best_other_valid:
                    best_other_valid = alt_frac
            if (
                best_other_valid >= MIN_VALID_READ_FRACTION
                and best_other_valid >= valid_fraction + 0.30
            ):
                info.sheet_replaced = True
                self._frame_grid = GridDetection(
                    found=False,
                    reason="sheet_replaced",
                    score=0.0,
                    candidates_considered=0,
                )
                self._transition(TrackerState.LOST, info, frame_index)
                self._clear_lock()
                info.reason = "sheet_rotated"
                return
            info.reason = "verify_occluded"
            return

        voter = self._voters.get(int(self._locked_rotation))
        if voter is None:
            info.reason = "verify_no_voter"
            return
        before_rows = tuple(cached.letter_rows)
        changed_any = voter.update(
            verified_grid,
            min_confidence=VERIFY_MIN_CONFIDENCE,
            reference=cached,
            improve_margin=VERIFY_IMPROVE_MARGIN,
        )
        if changed_any:
            voted = voter.build_grid(
                rotation_deg=self._locked_rotation,
                cell_px=grid.cell_px,
            )
            if tuple(voted.letter_rows) != before_rows:
                self._letters = voted
                info.letter_matrix_changed = True
                if self.words:
                    with self._timed(timer, "search"):
                        outcome = search_words(
                            voted,
                            self.words,
                            tolerant=self.config.tolerant_search,
                        )
                    self.search_run_count += 1
                    self._search = replace(
                        outcome,
                        orientation_deg=self._locked_rotation,
                    )
                    info.search_reran = True
                info.reason = "matrix_changed_research"
                return
        info.reason = "verified_unchanged"

    def _publish(self, packet: FramePacket, info: TrackingInfo) -> None:
        grid = self._frame_grid if self._frame_grid is not None else self._grid
        if self.state == TrackerState.LOST:
            if grid is None or grid.found:
                grid = GridDetection(
                    found=False,
                    reason="lost",
                    score=0.0,
                    candidates_considered=0,
                )
            packet.grid = grid
            packet.letters = None
            packet.search = None
        elif self.state == TrackerState.SEARCH and (grid is None or not grid.found):
            if grid is None:
                grid = GridDetection(
                    found=False,
                    reason="no_grid",
                    score=0.0,
                    candidates_considered=0,
                )
            packet.grid = grid
            packet.letters = None
            packet.search = None
        else:
            if grid is None:
                grid = GridDetection(
                    found=False,
                    reason="no_grid",
                    score=0.0,
                    candidates_considered=0,
                )
            packet.grid = grid
            packet.letters = self._letters
            packet.search = self._search
        info.vote_frames = self._vote_frames
        info.votes_complete = self._votes_complete
        info.state = self.state

    # ------------------------------------------------------------------- step
    def step(
        self,
        packet: FramePacket,
        frame_index: int = 0,
        *,
        timer: StageTimer | None = None,
    ) -> TrackingInfo:
        """Advance the state machine by one preprocessed frame."""
        cfg = self.config
        info = TrackingInfo(
            state=self.state,
            previous_state=self.state,
            transition_count=len(self.transitions),
            votes_required=int(cfg.vote_frames),
        )
        packet.grid = None
        packet.letters = None
        packet.search = None
        packet.tracking = info
        self.frames_processed += 1
        self._frame_grid = None

        if self.state == TrackerState.LOST:
            self._transition(TrackerState.SEARCH, info, frame_index)
        self._frames_since_detect += 1
        self._frames_since_verify += 1

        if self.state == TrackerState.SEARCH and self._pending_lock:
            # A grid found on the previous frame is published in SEARCH; move
            # to LOCK at the start of the next frame and start pose tracking.
            self._pending_lock = False
            self._transition(TrackerState.LOCK, info, frame_index)

        if self.state == TrackerState.SEARCH:
            self._step_search(packet, info, timer, frame_index)
        elif self.state == TrackerState.LOCK:
            self._step_lock(packet, info, timer, frame_index)
        elif self.state == TrackerState.READ:
            self._step_read(packet, info, timer, frame_index)
        elif self.state == TrackerState.TRACK:
            self._step_track(packet, info, timer, frame_index)

        self._publish(packet, info)
        info.state = self.state
        info.transition_count = len(self.transitions)
        self.state_history.append(self.state)
        return info

    # ---------------------------------------------------------------- states
    def _step_search(
        self,
        packet: FramePacket,
        info: TrackingInfo,
        timer: StageTimer | None,
        frame_index: int,
    ) -> None:
        grid = self._full_detect(packet, info, timer)
        if not grid.found or grid.corners is None or grid.warped is None:
            self._clear_lock()
            self._grid = grid
            self._frame_grid = grid
            info.reason = "search_no_grid"
            return
        self._clear_lock()
        self._grid = grid
        self._frame_grid = grid
        self._lock_rows = int(grid.rows)
        self._lock_cols = int(grid.cols)
        self._lock_cell_px = int(grid.cell_px)
        self._frames_since_verify = 0
        self._init_tracker(packet, grid.corners, timer)
        # Keep SEARCH visible for the detection frame; transition to LOCK at
        # the start of the next frame before pose tracking.
        self._pending_lock = True
        info.reason = "grid_found"

    def _step_lock(
        self,
        packet: FramePacket,
        info: TrackingInfo,
        timer: StageTimer | None,
        frame_index: int,
    ) -> None:
        result, new_grid, _blur = self._attempt_track(packet, info, timer)
        if result is None or not result.ok or new_grid is None:
            failure = self._full_detect(packet, info, timer)
            if not failure.found or failure.corners is None or failure.warped is None:
                self._frame_grid = failure
                self._transition(TrackerState.LOST, info, frame_index)
                self._clear_lock()
                info.reason = "lock_track_lost"
                return
            self._relock(
                packet,
                failure,
                info,
                frame_index,
                reason="lock_redetect",
                sheet_replaced=False,
                timer=timer,
            )
            info.reanchored = True
            info.reason = "lock_redetect"
            return

        self._grid = new_grid
        self._frame_grid = new_grid
        if not info.stable:
            self._stable_count = 0
            info.reason = "blur_wait" if info.blurry else "motion_wait"
            return
        self._stable_count += 1
        if self._stable_count < LOCK_STABLE_FRAMES:
            info.reason = "stabilizing"
            return
        self._transition(TrackerState.READ, info, frame_index)
        info.reason = "locked_stable"
        self._read_and_vote(packet, new_grid, info, timer, frame_index)

    def _step_read(
        self,
        packet: FramePacket,
        info: TrackingInfo,
        timer: StageTimer | None,
        frame_index: int,
    ) -> None:
        result, new_grid, _blur = self._attempt_track(packet, info, timer)
        if result is None or not result.ok or new_grid is None:
            failure = self._full_detect(packet, info, timer)
            if not failure.found or failure.corners is None or failure.warped is None:
                self._frame_grid = failure
                self._transition(TrackerState.LOST, info, frame_index)
                self._clear_lock()
                info.reason = "read_track_lost"
                return
            self._relock(
                packet,
                failure,
                info,
                frame_index,
                reason="read_redetect",
                sheet_replaced=False,
                timer=timer,
            )
            info.reanchored = True
            return

        self._grid = new_grid
        self._frame_grid = new_grid
        if not info.stable:
            self._stable_count = 0
            info.skipped_blur = bool(info.blurry)
            info.reason = "blur_skip_read" if info.blurry else "motion_skip_read"
            return
        self._read_and_vote(packet, new_grid, info, timer, frame_index)

    def _step_track(
        self,
        packet: FramePacket,
        info: TrackingInfo,
        timer: StageTimer | None,
        frame_index: int,
    ) -> None:
        result, new_grid, _blur = self._attempt_track(packet, info, timer)
        if result is None or not result.ok or new_grid is None:
            failure = self._full_detect(packet, info, timer)
            if not failure.found or failure.corners is None or failure.warped is None:
                self._frame_grid = failure
                self._transition(TrackerState.LOST, info, frame_index)
                self._clear_lock()
                info.reason = "track_lost"
                return
            same_dims = failure.rows == self._lock_rows and failure.cols == self._lock_cols
            if same_dims:
                self._grid = failure
                self._frame_grid = failure
                self._init_tracker(packet, failure.corners, timer)
                info.reanchored = True
                verify_now = self._letters is not None and (
                    grid_focus_score(
                        self._warp_gray(packet),
                        failure.corners,
                        rows=failure.rows,
                        cols=failure.cols,
                        max_cell_px=failure.cell_px,
                        cached_warped=failure.warped,
                        cached_cell_px=failure.cell_px,
                    )
                    >= float(self.config.blur_threshold)
                )
                if verify_now:
                    self._frames_since_verify = 0
                    self._verify_locked(packet, failure, info, timer, frame_index)
                    if self.state != TrackerState.LOST:
                        if info.reason in ("verified_unchanged", "verify_occluded", "verify_no_voter"):
                            info.reason = f"track_redetect_{info.reason}"
                        elif info.reason == "matrix_changed_research":
                            info.reason = "track_redetect_matrix_changed"
                else:
                    info.reason = "track_redetect_same_grid"
                return
            self._relock(
                packet,
                failure,
                info,
                frame_index,
                reason="new_grid_relock",
                sheet_replaced=True,
                timer=timer,
            )
            return

        self._grid = new_grid
        self._frame_grid = new_grid
        info.stable = (not info.blurry) and (
            info.motion_px <= float(self.config.stable_motion_px)
        )

        # Sparse full-detection refresh (bounded cadence <= 20% in static scenes).
        if self._frames_since_detect >= int(self.config.redetect_interval):
            fresh = self._full_detect(packet, info, timer)
            if fresh.found and fresh.corners is not None and fresh.warped is not None:
                same_dims = (
                    fresh.rows == self._lock_rows and fresh.cols == self._lock_cols
                )
                if same_dims:
                    matched = self._match_corners_by_order(
                        fresh.corners, new_grid.corners
                    )
                    diag = float(
                        np.linalg.norm(new_grid.corners[2] - new_grid.corners[0])
                    )
                    shift = float(
                        np.mean(
                            np.linalg.norm(
                                matched - np.asarray(new_grid.corners), axis=1
                            )
                        )
                    )
                    if shift <= max(REFRESH_MIN_SHIFT_PX, REANCHOR_MAX_SHIFT_FRAC * diag):
                        raw_gray = self._warp_gray(packet)
                        corrected = grid_from_corners(
                            raw_gray,
                            matched,
                            rows=self._lock_rows,
                            cols=self._lock_cols,
                            cell_px=self._lock_cell_px,
                            score=fresh.score,
                            corners_refined=fresh.corners_refined,
                            order=False,
                        )
                        if corrected.found and corrected.warped is not None:
                            self._grid = corrected
                            self._frame_grid = corrected
                            new_grid = corrected
                            self._prev_corners = np.asarray(
                                matched, dtype=np.float64
                            ).copy()
                            info.reanchored = True
                            info.reason = "refresh_reanchored"
                        else:
                            info.reason = "refresh_no_grid"
                    else:
                        self._relock(
                            packet,
                            fresh,
                            info,
                            frame_index,
                            reason="refresh_relock",
                            sheet_replaced=fresh.rows != self._lock_rows
                            or fresh.cols != self._lock_cols,
                            timer=timer,
                        )
                        return
                else:
                    self._relock(
                        packet,
                        fresh,
                        info,
                        frame_index,
                        reason="refresh_relock",
                        sheet_replaced=True,
                        timer=timer,
                    )
                    return
            else:
                # Keep tracking; a single refresh miss is not a loss.
                info.reason = "refresh_no_grid"

        if info.blurry:
            info.skipped_blur = True
            info.reason = "blur_skip_read"
            return
        if info.motion_px > float(self.config.stable_motion_px):
            info.reason = "motion_skip_read"
            return

        if self._frames_since_verify >= int(self.config.verify_every):
            self._frames_since_verify = 0
            self._verify_locked(packet, new_grid, info, timer, frame_index)
        elif info.reason in ("", "ok"):
            info.reason = "tracking"


# --------------------------------------------------------------------- overlay
def draw_tracking_overlay(frame: np.ndarray, info: TrackingInfo) -> np.ndarray:
    """Return a BGR copy of ``frame`` with KLT tracked points (debug mode)."""
    if frame.ndim == 2:
        out = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    else:
        out = frame.copy()
    points = info.points
    if points is None or len(points) == 0:
        return out
    mask = info.inlier_mask
    for index, point in enumerate(points):
        x = int(round(float(point[0])))
        y = int(round(float(point[1])))
        inlier = mask is None or (index < len(mask) and bool(mask[index]))
        color = (90, 235, 120) if inlier else (70, 170, 255)
        cv2.circle(out, (x, y), 2, color, -1, cv2.LINE_AA)
    return out
