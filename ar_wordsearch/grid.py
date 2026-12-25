"""T2 — grid frame detection, perspective rectification and cell/neighbor map.

Classical OpenCV + NumPy pipeline (no learned detectors):

1. **Candidate extraction** on the downscaled detection image: adaptive
   threshold, contour extraction and polygon approximation; keep only convex
   quadrilaterals above a minimum area.  A page outline is therefore only one
   candidate among others.
2. **Candidate scoring**: warp each candidate to a square analysis view and
   compute row/column ink projection profiles.  The grid size is unknown, so
   every row/column count in ``[min_grid_size, max_grid_size]`` is scored by
   folding the profile into that many cells: all cells must contain ink at
   their centre and the cell boundaries must stay empty.  This selects the quad
   enclosing regular rows/columns of letters (not simply the largest quad) and
   simultaneously infers ``rows`` and ``cols``.  Frames without a regular grid
   candidate are rejected with ``found=False, reason="no_grid"``.
3. **Corner ordering & sub-pixel refinement**: corners are ordered clockwise
   ``TL, TR, BR, BL`` consistently for any page rotation; each frame edge is
   then localised on the full-resolution raw grayscale with sub-pixel gradient
   peaks and a robust line fit, and adjacent lines are intersected.  If the fit
   is unreliable (e.g. severe motion blur) the candidate corners are kept.
4. **Perspective warp**: ``getPerspectiveTransform`` maps source corners to a
   rectified rectangle of square cells (``cols * cell_px`` by
   ``rows * cell_px``); ``warpPerspective`` produces the rectified grayscale
   grid.  Both the source->rectified homography ``H`` and its inverse ``H^-1``
   are stored.
5. **Cell map**: every cell stores its row, column, 8-neighbour coordinates
   and its centre in the source image obtained by projecting the rectified cell
   centre through ``H^-1``.

Coordinate conventions
----------------------
* Corners are ordered ``TL, TR, BR, BL`` clockwise in image coordinates.
* Rectified continuous coordinates span ``[0, cols*cell_px] x [0, rows*cell_px]``;
  cell ``(r, c)`` has centre ``((c + 0.5) * cell_px, (r + 0.5) * cell_px)``.
* ``homography`` maps **source -> rectified** (the matrix passed to
  ``cv2.warpPerspective``); ``inverse_homography`` maps **rectified -> source**.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .config import DEFAULT_GRID_CELL_PX
from .preprocess import downscale_for_detection, to_gray

DEFAULT_MIN_GRID_SIZE = 3
DEFAULT_MAX_GRID_SIZE = 24

# A 320 px analysis canvas balances profile resolution for typical 8-16 cell
# grids with very low warp/threshold cost (see experiments/run_t2_experiments.py).
ANALYSIS_SIZE = 320
_CANDIDATE_MARGIN_FRAC = 0.012
_CANDIDATE_MIN_AREA_FRAC = 0.002
_MAX_CANDIDATES = 16
_ACCEPT_MIN_AXIS_SCORE = 0.45
_ACCEPT_MIN_GRID_SCORE = 0.55
_REFINE_MAX_MEAN_MAD_PX = 0.5

# Row-major order around a cell (excluding the cell itself).
NEIGHBOR_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


# --------------------------------------------------------------------- data model
@dataclass(frozen=True)
class GridCell:
    """One grid cell with its source-image centre and valid 8-neighbours."""

    row: int
    col: int
    center: tuple[float, float]
    neighbors: tuple[tuple[int, int], ...]


@dataclass
class GridDetection:
    """Result of :func:`detect_grid`.

    When ``found`` is ``False`` (``reason == "no_grid"``) all array/geometry
    fields are ``None``/empty and no grid is assumed.  ``score`` holds the best
    candidate regularity score even for rejected frames (diagnostic only).
    """

    found: bool
    reason: str = "no_grid"
    corners: np.ndarray | None = None
    rows: int = 0
    cols: int = 0
    homography: np.ndarray | None = None
    inverse_homography: np.ndarray | None = None
    warped: np.ndarray | None = None
    cell_px: int = DEFAULT_GRID_CELL_PX
    cells: tuple[GridCell, ...] = ()
    score: float = 0.0
    candidates_considered: int = 0
    corners_refined: bool = False

    @property
    def rectified_size(self) -> tuple[int, int]:
        """Rectified image size ``(width, height)`` or ``(0, 0)`` when not found."""
        if not self.found or self.warped is None:
            return (0, 0)
        return (int(self.warped.shape[1]), int(self.warped.shape[0]))

    @property
    def status_label(self) -> str:
        """Short label for HUD/status overlays."""
        return f"GRID {self.rows}x{self.cols}" if self.found else "NO GRID"

    @property
    def centers(self) -> np.ndarray | None:
        """Cell centres as an ``(rows, cols, 2)`` float64 array (source coords)."""
        if not self.found or not self.cells:
            return None
        return np.asarray([cell.center for cell in self.cells], dtype=np.float64).reshape(
            self.rows, self.cols, 2
        )

    def cell(self, row: int, col: int) -> GridCell:
        """Return the cell at ``row, col`` (raises ValueError if out of range)."""
        if not self.found:
            raise ValueError("Grid detection found no grid")
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise ValueError(f"Cell out of range: row={row}, col={col}")
        return self.cells[row * self.cols + col]

    def _transform_points(self, matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        homog = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
        out = homog @ matrix.T
        w = out[:, 2:3]
        if np.any(np.abs(w) < 1e-12):
            raise ValueError("Point maps to infinity under homography")
        return out[:, :2] / w

    def source_to_rectified(self, points: np.ndarray) -> np.ndarray:
        """Project source-image points through ``homography`` (source -> rectified)."""
        if not self.found or self.homography is None:
            raise ValueError("Grid detection found no grid")
        return self._transform_points(self.homography, points)

    def rectified_to_source(self, points: np.ndarray) -> np.ndarray:
        """Project rectified points through ``inverse_homography`` (rectified -> source)."""
        if not self.found or self.inverse_homography is None:
            raise ValueError("Grid detection found no grid")
        return self._transform_points(self.inverse_homography, points)

    def cell_corners(self, row: int, col: int) -> np.ndarray:
        """Cell corners in source image coordinates, ordered TL, TR, BR, BL."""
        if not self.found:
            raise ValueError("Grid detection found no grid")
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise ValueError(f"Cell out of range: row={row}, col={col}")
        x0 = col * self.cell_px
        y0 = row * self.cell_px
        x1 = (col + 1) * self.cell_px
        y1 = (row + 1) * self.cell_px
        rect = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
        return self.rectified_to_source(rect)


# ------------------------------------------------------------------ quad helpers
def order_quad_points(points: np.ndarray) -> np.ndarray:
    """Order four arbitrary convex-quad vertices as clockwise TL, TR, BR, BL.

    Works for any rotation/perspective: points are sorted by angle around their
    centroid, then cyclically rotated to start at the top-left-most vertex
    (minimum ``x + y``, ties broken by ``y`` then ``x``).  The output has shape
    ``(4, 2)`` and deterministic ordering; orientation is checked to be
    clockwise in image coordinates (where ``y`` points down).
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape != (4, 2):
        raise ValueError(f"Expected exactly 4 points of shape (4, 2), got {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("Quad points must be finite")
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles, kind="stable")]

    keys = pts[:, 0] + pts[:, 1]
    k = min(range(4), key=lambda i: (float(keys[i]), float(pts[i, 1]), float(pts[i, 0])))
    pts = np.roll(pts, -k, axis=0)

    def _cross(quad: np.ndarray) -> float:
        e1 = quad[1] - quad[0]
        e2 = quad[2] - quad[1]
        return float(e1[0] * e2[1] - e1[1] * e2[0])

    if _cross(pts) < 0:
        # Reverse while keeping the same starting vertex (TL).
        pts = np.vstack([pts[0], pts[3], pts[2], pts[1]])
    return pts.astype(np.float64, copy=False)


def _is_convex_quad(points: np.ndarray, eps: float = 1e-6) -> bool:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape != (4, 2):
        return False
    signs = []
    for i in range(4):
        a = pts[i]
        b = pts[(i + 1) % 4]
        c = pts[(i + 2) % 4]
        e1 = b - a
        e2 = c - b
        signs.append(float(e1[0] * e2[1] - e1[1] * e2[0]))
    return all(v > eps for v in signs) or all(v < -eps for v in signs)


# ---------------------------------------------------------- candidate extraction
def _adaptive_block_size(height: int, width: int) -> int:
    block = int(round(min(height, width) * 0.085))
    if block % 2 == 0:
        block += 1
    return int(max(15, min(51, block)))


def _extract_quad_candidates(
    detect_gray: np.ndarray,
    *,
    adaptive_c: float,
    epsilon_factors: tuple[float, ...],
    min_area_frac: float = _CANDIDATE_MIN_AREA_FRAC,
    max_candidates: int = _MAX_CANDIDATES,
) -> list[dict[str, object]]:
    """Return convex-quad candidates from adaptive-threshold contours."""
    height, width = detect_gray.shape[:2]
    block = _adaptive_block_size(height, width)
    binary = cv2.adaptiveThreshold(
        detect_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block,
        float(adaptive_c),
    )
    contours, _hierarchy = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area = min_area_frac * float(width * height)
    contour_quads: list[dict[str, object]] = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0.0:
            continue
        quad: np.ndarray | None = None
        for eps in epsilon_factors:
            approx = cv2.approxPolyDP(contour, eps * perimeter, True)
            if len(approx) != 4:
                continue
            pts = approx.reshape(4, 2).astype(np.float64)
            if not _is_convex_quad(pts):
                continue
            quad_area = float(cv2.contourArea(pts.astype(np.float32).reshape(-1, 1, 2)))
            if quad_area < min_area or quad_area < 0.75 * area:
                continue
            quad = order_quad_points(pts)
            break
        if quad is not None:
            contour_quads.append({"quad": quad, "area": area})

    # Largest first, then deduplicate against already-kept quads only: bounds
    # the O(n^2) duplicate check to ``max_candidates`` comparisons per quad,
    # which keeps noise frames (hundreds of tiny quads) fast.
    contour_quads.sort(key=lambda item: -float(item["area"]))
    candidates: list[dict[str, object]] = []
    for item in contour_quads:
        quad = item["quad"]
        assert isinstance(quad, np.ndarray)
        duplicate = False
        for kept in candidates:
            if float(np.max(np.abs(kept["quad"] - quad))) < 2.0:  # type: ignore[operator]
                duplicate = True
                break
        if not duplicate:
            candidates.append(item)
            if len(candidates) >= max_candidates:
                break
    return candidates


# ---------------------------------------------------------- projection profiles
@lru_cache(maxsize=16)
def _profile_interval_tables(
    n: int, margin: int, min_cells: int, max_cells: int
) -> tuple[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float], ...]:
    """Precompute cell-centre and cell-boundary intervals for each cell count."""
    tables = []
    for count in range(min_cells, max_cells + 1):
        period = n / float(count)
        idx = np.arange(count, dtype=np.float64)
        cell_start = np.clip(
            np.rint((idx + 0.33) * period).astype(np.int64), margin, n - 1
        )
        cell_end = np.clip(
            np.rint((idx + 0.67) * period).astype(np.int64), margin, n - margin
        )
        cell_end = np.maximum(cell_end, cell_start + 1)
        cell_len = (cell_end - cell_start).astype(np.float64)

        gap_a1 = np.clip(np.rint(idx * period).astype(np.int64), margin, n)
        gap_b1 = np.clip(np.rint((idx + 0.14) * period).astype(np.int64), margin, n)
        gap_a2 = np.clip(np.rint((idx + 0.86) * period).astype(np.int64), margin, n)
        gap_b2 = np.clip(np.rint((idx + 1.0) * period).astype(np.int64), margin, n)
        ok1 = gap_b1 > gap_a1
        ok2 = gap_b2 > gap_a2
        gap_start = np.concatenate([gap_a1[ok1], gap_a2[ok2]])
        gap_end = np.concatenate([gap_b1[ok1], gap_b2[ok2]])
        gap_len = float(np.sum(gap_end - gap_start))
        tables.append(
            (count, cell_start, cell_end, cell_len, gap_start, gap_end, gap_len)
        )
    return tuple(tables)


@lru_cache(maxsize=16)
def _profile_vector_tables(
    n: int, margin: int, min_cells: int, max_cells: int
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Pad interval tables so every candidate cell count scores in one pass."""
    tables = _profile_interval_tables(n, margin, min_cells, max_cells)
    k = len(tables)
    counts = np.asarray([table[0] for table in tables], dtype=np.int64)
    cell_start = np.zeros((k, max_cells), dtype=np.int64)
    cell_end = np.zeros((k, max_cells), dtype=np.int64)
    cell_len = np.ones((k, max_cells), dtype=np.float64)
    cell_mask = np.zeros((k, max_cells), dtype=bool)
    gap_start = np.zeros((k, 2 * max_cells), dtype=np.int64)
    gap_end = np.zeros((k, 2 * max_cells), dtype=np.int64)
    gap_mask = np.zeros((k, 2 * max_cells), dtype=np.float64)
    gap_len = np.zeros(k, dtype=np.float64)
    for row, (_count, c_start, c_end, c_len, g_start, g_end, g_len) in enumerate(tables):
        count = int(counts[row])
        cell_start[row, :count] = c_start
        cell_end[row, :count] = c_end
        cell_len[row, :count] = c_len
        cell_mask[row, :count] = True
        ngaps = int(g_start.size)
        gap_start[row, :ngaps] = g_start
        gap_end[row, :ngaps] = g_end
        gap_mask[row, :ngaps] = 1.0
        gap_len[row] = float(g_len)
    return (
        counts,
        cell_start,
        cell_end,
        cell_len,
        cell_mask,
        gap_start,
        gap_end,
        gap_len,
        gap_mask,
    )


_SMOOTH_KERNEL = cv2.getGaussianKernel(5, 1.0)[:, 0]


def _score_axis_profile(
    profile: np.ndarray,
    *,
    size: int,
    min_cells: int,
    max_cells: int,
    margin_frac: float = _CANDIDATE_MARGIN_FRAC,
) -> dict[str, float | int]:
    """Fold a 1-D ink profile for every candidate cell count and return the best."""
    margin = max(1, int(round(size * margin_frac)))
    masked = np.asarray(profile, dtype=np.float64).copy()
    masked[:margin] = 0.0
    masked[-margin:] = 0.0
    smoothed = np.convolve(masked, _SMOOTH_KERNEL, mode="same")
    prefix = np.empty(size + 1, dtype=np.float64)
    prefix[0] = 0.0
    np.cumsum(smoothed, out=prefix[1:])

    (
        counts,
        cell_start,
        cell_end,
        cell_len,
        cell_mask,
        gap_start,
        gap_end,
        gap_len,
        gap_mask,
    ) = _profile_vector_tables(size, margin, min_cells, max_cells)
    cells = (prefix[cell_end] - prefix[cell_start]) / cell_len
    cells = np.where(cell_mask, cells, 0.0)
    mean_cell = cells.sum(axis=1) / counts.astype(np.float64)
    min_cell = np.where(cell_mask, cells, np.inf).min(axis=1)
    gap_sums = (prefix[gap_end] - prefix[gap_start]) * gap_mask
    gap = np.where(
        gap_len > 0.0,
        gap_sums.sum(axis=1) / np.where(gap_len > 0.0, gap_len, 1.0),
        0.0,
    )
    contrast = np.clip((mean_cell - gap) / np.maximum(mean_cell, 1e-9), 0.0, 1.0)
    evenness = np.clip(min_cell / np.maximum(mean_cell, 1e-9), 0.0, 1.0)
    strength = np.clip(mean_cell / 0.04, 0.0, 1.0)
    scores = contrast * evenness * strength
    best_index = int(np.argmax(scores))
    return {
        "count": int(counts[best_index]),
        "score": float(scores[best_index]),
        "contrast": float(contrast[best_index]),
        "evenness": float(evenness[best_index]),
        "strength": float(strength[best_index]),
        "mean_cell_ink": float(mean_cell[best_index]),
        "min_cell_ink": float(min_cell[best_index]),
        "gap_ink": float(gap[best_index]),
    }


def _evaluate_candidate(
    detect_gray: np.ndarray,
    quad: np.ndarray,
    *,
    min_cells: int,
    max_cells: int,
) -> dict[str, object]:
    """Score an ordered detection-space quad by row/column profile regularity."""
    size = ANALYSIS_SIZE
    destination = np.array(
        [[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32
    )
    matrix = cv2.getPerspectiveTransform(quad.astype(np.float32), destination)
    warped = cv2.warpPerspective(
        detect_gray,
        matrix,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    block = max(15, int(round(size * 0.09)) | 1)
    binary = cv2.adaptiveThreshold(
        warped,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block,
        10,
    )
    ink = binary > 0
    row_profile = ink.mean(axis=1)
    col_profile = ink.mean(axis=0)
    row_result = _score_axis_profile(
        row_profile, size=size, min_cells=min_cells, max_cells=max_cells
    )
    col_result = _score_axis_profile(
        col_profile, size=size, min_cells=min_cells, max_cells=max_cells
    )
    row_score = float(row_result["score"])
    col_score = float(col_result["score"])
    combined = float(np.sqrt(row_score * col_score))
    return {
        "rows": row_result,
        "cols": col_result,
        "score": combined,
    }


# ---------------------------------------------------------- corner refinement
def _bilinear_samples(
    gray: np.ndarray, xs: np.ndarray, ys: np.ndarray
) -> np.ndarray:
    height, width = gray.shape[:2]
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    x0c = np.clip(x0, 0, width - 1)
    x1c = np.clip(x1, 0, width - 1)
    y0c = np.clip(y0, 0, height - 1)
    y1c = np.clip(y1, 0, height - 1)
    wx = xs - x0
    wy = ys - y0
    v00 = gray[y0c, x0c].astype(np.float64)
    v10 = gray[y0c, x1c].astype(np.float64)
    v01 = gray[y1c, x0c].astype(np.float64)
    v11 = gray[y1c, x1c].astype(np.float64)
    return (
        v00 * (1.0 - wx) * (1.0 - wy)
        + v10 * wx * (1.0 - wy)
        + v01 * (1.0 - wx) * wy
        + v11 * wx * wy
    )


def _intersect_lines(p1: np.ndarray, p2: np.ndarray, q1: np.ndarray, q2: np.ndarray) -> np.ndarray | None:
    l1 = np.cross([p1[0], p1[1], 1.0], [p2[0], p2[1], 1.0])
    l2 = np.cross([q1[0], q1[1], 1.0], [q2[0], q2[1], 1.0])
    point = np.cross(l1, l2)
    if abs(point[2]) < 1e-12:
        return None
    return point[:2] / point[2]


def _refine_corners_impl(
    gray: np.ndarray,
    corners: np.ndarray,
    *,
    samples: int = 31,
    step: float = 0.25,
    gradient_threshold: float = 5.0,
    search_px: float | None = None,
) -> tuple[np.ndarray, bool, float]:
    """Sub-pixel corner refinement by robust line fitting of the four grid edges.

    Returns ``(corners, applied, mean_mad_px)``.  ``applied`` is True only when
    the fitted lines are reliable (quality gate) and the resulting quad is
    convex and close to the input; otherwise the original corners are returned.
    """
    pts = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    ts = np.linspace(0.12, 0.88, samples)
    fitted_lines: list[tuple[np.ndarray, np.ndarray]] = []
    side_mads: list[float] = []
    height, width = gray.shape[:2]

    for side in range(4):
        p0 = pts[side]
        p1 = pts[(side + 1) % 4]
        direction = p1 - p0
        length = float(np.linalg.norm(direction))
        if length < 4.0:
            fitted_lines.append((p0, p1))
            side_mads.append(99.0)
            continue
        unit = direction / length
        inward = np.array([-unit[1], unit[0]], dtype=np.float64)
        radius = (
            float(search_px)
            if search_px is not None
            else float(np.clip(0.014 * length, 2.5, 6.0))
        )
        offsets = np.arange(-radius, radius + step * 0.5, step)
        if offsets.size < 3:
            fitted_lines.append((p0, p1))
            side_mads.append(99.0)
            continue
        base = p0[None, :] + ts[:, None] * direction[None, :]
        xs = base[:, 0:1] + offsets[None, :] * inward[0]
        ys = base[:, 1:2] + offsets[None, :] * inward[1]
        values = _bilinear_samples(gray, xs, ys)
        gradient = values[:, 2:] - values[:, :-2]
        peak_idx = np.argmax(gradient, axis=1)
        peak_grad = np.max(gradient, axis=1)

        row_indices = np.arange(samples)
        gi = peak_idx.astype(np.intp)
        g_m = gradient[row_indices, np.maximum(gi - 1, 0)]
        g_0 = gradient[row_indices, gi]
        g_p = gradient[row_indices, np.minimum(gi + 1, gradient.shape[1] - 1)]
        denom = g_m - 2.0 * g_0 + g_p
        safe_denom = np.where(np.abs(denom) > 1e-9, denom, 1.0)
        delta = np.where(
            np.abs(denom) > 1e-9,
            np.clip(0.5 * (g_m - g_p) / safe_denom, -0.5, 0.5),
            0.0,
        )
        offset_estimates = offsets[gi + 1] + delta * step
        valid = peak_grad > gradient_threshold

        if int(valid.sum()) < 5:
            fitted_lines.append((p0, p1))
            side_mads.append(99.0)
            continue

        tv = ts[valid]
        ov = offset_estimates[valid]
        keep = np.ones(tv.shape[0], dtype=bool)
        coefficients = np.zeros(2, dtype=np.float64)
        for _ in range(3):
            if int(keep.sum()) < 4:
                break
            design = np.vstack([np.ones(int(keep.sum())), tv[keep]]).T
            coefficients, _, _, _ = np.linalg.lstsq(design, ov[keep], rcond=None)
            residuals = ov - (coefficients[0] + coefficients[1] * tv)
            mad = float(np.median(np.abs(residuals[keep])))
            tolerance = max(0.35, 2.5 * 1.4826 * mad)
            new_keep = np.abs(residuals) <= tolerance
            if int(new_keep.sum()) < 4:
                break
            keep = new_keep
        if int(keep.sum()) < 4 or float(keep.mean()) < 0.5:
            fitted_lines.append((p0, p1))
            side_mads.append(99.0)
            continue
        design = np.vstack([np.ones(int(keep.sum())), tv[keep]]).T
        coefficients, _, _, _ = np.linalg.lstsq(design, ov[keep], rcond=None)
        residuals = ov - (coefficients[0] + coefficients[1] * tv)
        side_mads.append(float(np.median(np.abs(residuals[keep]))))
        q0 = p0 + coefficients[0] * inward
        q1 = p0 + direction + (coefficients[0] + coefficients[1]) * inward
        fitted_lines.append((q0, q1))

    mean_mad = float(np.mean(side_mads)) if side_mads else 0.0
    refined = np.empty_like(pts)
    for i in range(4):
        previous = fitted_lines[(i - 1) % 4]
        current = fitted_lines[i]
        intersection = _intersect_lines(previous[0], previous[1], current[0], current[1])
        if intersection is None:
            return pts, False, mean_mad
        refined[i] = intersection

    if not _is_convex_quad(refined):
        return pts, False, mean_mad
    if not np.all(np.isfinite(refined)):
        return pts, False, mean_mad
    if np.any(refined[:, 0] < -1.0) or np.any(refined[:, 0] > width):
        return pts, False, mean_mad
    if np.any(refined[:, 1] < -1.0) or np.any(refined[:, 1] > height):
        return pts, False, mean_mad
    side_lengths = [
        float(np.linalg.norm(pts[(i + 1) % 4] - pts[i])) for i in range(4)
    ]
    max_shift = max(6.0, 0.02 * min(side_lengths))
    if float(np.max(np.linalg.norm(refined - pts, axis=1))) > max_shift:
        return pts, False, mean_mad
    if mean_mad > _REFINE_MAX_MEAN_MAD_PX:
        # Unreliable edge fit (e.g. heavy motion blur): keep candidate corners.
        return pts, False, mean_mad
    return refined, True, mean_mad


def refine_corners(
    gray: np.ndarray,
    corners: np.ndarray,
    *,
    samples: int = 31,
    search_px: float | None = None,
) -> np.ndarray:
    """Refine four ordered grid corners to sub-pixel accuracy on full-res gray.

    Each side is sampled along its inward normal, the strongest dark->bright
    edge transition is localised with a parabolic sub-pixel gradient peak, a
    robust line is fitted and adjacent side lines are intersected.  Returns the
    input corners unchanged if the edge evidence is not reliable.
    """
    image = _validate_grayscale(gray, "gray")
    pts = order_quad_points(corners)
    refined, _applied, _mad = _refine_corners_impl(
        image, pts, samples=samples, search_px=search_px
    )
    return refined


# -------------------------------------------------------------- public detection
def _validate_grayscale(image: np.ndarray | None, name: str) -> np.ndarray:
    if image is None or getattr(image, "size", 0) == 0:
        raise ValueError(f"{name} must be a non-empty image")
    if image.ndim == 3 and image.shape[2] in (3, 4):
        image = to_gray(image)
    if image.ndim != 2:
        raise ValueError(
            f"{name} must be a single-channel image, got shape {image.shape}"
        )
    if image.dtype != np.uint8:
        raise ValueError(f"{name} must be uint8, got dtype {image.dtype}")
    return image


def _failure(
    *, score: float, candidates_considered: int
) -> GridDetection:
    return GridDetection(
        found=False,
        reason="no_grid",
        score=float(score),
        candidates_considered=int(candidates_considered),
    )


def _detection_from_corners(
    *,
    raw_gray: np.ndarray,
    corners: np.ndarray,
    rows: int,
    cols: int,
    cell_px: int,
    score: float,
    candidates_considered: int,
    corners_refined: bool,
    order: bool = True,
) -> GridDetection:
    """Build a complete :class:`GridDetection` from four full-res corners.

    Shared by T2 :func:`detect_grid` and T4 pose tracking (:func:`grid_from_corners`).
    When ``order`` is true the corners are sorted into geometric ``TL,TR,BR,BL``
    order; tracking passes ordered source corners to keep correspondence when the
    page rotates across the 45-degree ordering boundary.
    """
    height, width = raw_gray.shape[:2]
    quad = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    if quad.shape != (4, 2) or not np.all(np.isfinite(quad)):
        return _failure(score=0.0, candidates_considered=candidates_considered)
    if order:
        quad = order_quad_points(quad)
    quad = quad.copy()
    quad[:, 0] = np.clip(quad[:, 0], 0.0, width - 1.0)
    quad[:, 1] = np.clip(quad[:, 1], 0.0, height - 1.0)

    rect_width = int(cols * cell_px)
    rect_height = int(rows * cell_px)
    destination = np.array(
        [[0.0, 0.0], [rect_width, 0.0], [rect_width, rect_height], [0.0, rect_height]],
        dtype=np.float32,
    )
    homography = cv2.getPerspectiveTransform(
        quad.astype(np.float32), destination
    ).astype(np.float64)
    if not np.all(np.isfinite(homography)) or abs(float(homography[2, 2])) < 1e-12:
        return _failure(score=0.0, candidates_considered=candidates_considered)
    homography /= homography[2, 2]
    try:
        inverse = np.linalg.inv(homography)
    except np.linalg.LinAlgError:
        return _failure(score=0.0, candidates_considered=candidates_considered)
    if not np.all(np.isfinite(inverse)):
        return _failure(score=0.0, candidates_considered=candidates_considered)
    inverse /= inverse[2, 2]

    # Warp the full-resolution pre-denoise grayscale: median denoising can
    # erase thin letter strokes on small/far sheets, and T3 reads letters from
    # this rectified grid.
    warped = cv2.warpPerspective(
        raw_gray,
        homography,
        (rect_width, rect_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    # Cell centres in source coordinates via inverse homography (vectorised).
    rect_centers = np.array(
        [
            ((c + 0.5) * cell_px, (r + 0.5) * cell_px)
            for r in range(rows)
            for c in range(cols)
        ],
        dtype=np.float64,
    )
    homog = np.hstack([rect_centers, np.ones((rect_centers.shape[0], 1), dtype=np.float64)])
    source_h = homog @ inverse.T
    source_centers = source_h[:, :2] / source_h[:, 2:3]

    cells: list[GridCell] = []
    index = 0
    for row in range(rows):
        for col in range(cols):
            center = source_centers[index]
            neighbors = tuple(
                (row + dr, col + dc)
                for dr, dc in NEIGHBOR_OFFSETS
                if 0 <= row + dr < rows and 0 <= col + dc < cols
            )
            cells.append(
                GridCell(
                    row=row,
                    col=col,
                    center=(float(center[0]), float(center[1])),
                    neighbors=neighbors,
                )
            )
            index += 1

    return GridDetection(
        found=True,
        reason="ok",
        corners=quad,
        rows=int(rows),
        cols=int(cols),
        homography=homography,
        inverse_homography=inverse,
        warped=warped,
        cell_px=int(cell_px),
        cells=tuple(cells),
        score=float(score),
        candidates_considered=int(candidates_considered),
        corners_refined=bool(corners_refined),
    )


def grid_from_corners(
    raw_gray: np.ndarray,
    corners: np.ndarray,
    *,
    rows: int,
    cols: int,
    cell_px: int = DEFAULT_GRID_CELL_PX,
    score: float = 1.0,
    corners_refined: bool = True,
    order: bool = True,
) -> GridDetection:
    """Rectify a known grid quad into a full :class:`GridDetection` (T4 tracking).

    ``raw_gray`` is the full-resolution pre-denoise grayscale used for the
    perspective warp (same convention as :func:`detect_grid`).  ``corners`` are
    the four grid-frame corners in source coordinates; with ``order=True`` they
    are ordered geometrically ``TL,TR,BR,BL``.  Pose tracking passes
    ``order=False`` to preserve tracked corner correspondence.  Returns a
    ``found=False`` detection if the quad cannot define a valid homography.
    """
    image = _validate_grayscale(raw_gray, "raw_gray")
    if not isinstance(rows, (int, np.integer)) or int(rows) < 2:
        raise ValueError(f"rows must be an integer >= 2, got {rows}")
    if not isinstance(cols, (int, np.integer)) or int(cols) < 2:
        raise ValueError(f"cols must be an integer >= 2, got {cols}")
    if not isinstance(cell_px, (int, np.integer)) or int(cell_px) <= 0:
        raise ValueError(f"cell_px must be a positive integer, got {cell_px}")
    return _detection_from_corners(
        raw_gray=image,
        corners=np.asarray(corners, dtype=np.float64),
        rows=int(rows),
        cols=int(cols),
        cell_px=int(cell_px),
        score=float(score),
        candidates_considered=1,
        corners_refined=bool(corners_refined),
        order=bool(order),
    )


def _build_detection(
    *,
    gray: np.ndarray,
    quad_detect: np.ndarray,
    rows: int,
    cols: int,
    score: float,
    candidates_considered: int,
    detect_scale: float,
    raw_gray: np.ndarray,
    cell_px: int,
    refine: bool,
) -> GridDetection:
    height, width = gray.shape[:2]
    corners = (np.asarray(quad_detect, dtype=np.float64) + 0.5) / float(detect_scale) - 0.5
    corners[:, 0] = np.clip(corners[:, 0], 0.0, width - 1.0)
    corners[:, 1] = np.clip(corners[:, 1], 0.0, height - 1.0)
    corners = order_quad_points(corners)
    corners_refined = False
    if refine:
        refined, applied, _mad = _refine_corners_impl(raw_gray, corners)
        if applied:
            corners = order_quad_points(refined)
            corners_refined = True
    return _detection_from_corners(
        raw_gray=raw_gray,
        corners=corners,
        rows=rows,
        cols=cols,
        cell_px=cell_px,
        score=score,
        candidates_considered=candidates_considered,
        corners_refined=corners_refined,
        order=True,
    )


def detect_grid(
    gray: np.ndarray,
    *,
    raw_gray: np.ndarray | None = None,
    detect_input: np.ndarray | None = None,
    detect_scale: float = 1.0,
    cell_px: int = DEFAULT_GRID_CELL_PX,
    min_grid_size: int = DEFAULT_MIN_GRID_SIZE,
    max_grid_size: int = DEFAULT_MAX_GRID_SIZE,
    refine: bool = True,
) -> GridDetection:
    """Detect the word-search grid, rectify it and build the cell/neighbor map.

    Parameters
    ----------
    gray:
        Full-resolution cleaned grayscale frame (used for the final warp and,
        unless ``raw_gray`` is given, for corner refinement).
    raw_gray:
        Optional full-resolution grayscale before denoising.  Thin grid-frame
        lines can be removed by strong denoising, so T2 refines corners on this
        line-preserving image; defaults to ``gray``.
    detect_input:
        Downscaled image for fast contour detection; defaults to
        ``downscale_for_detection(raw_gray_or_gray, detect_scale)``.
    detect_scale:
        ``detect_input`` dimensions relative to the full-resolution frame.
    cell_px:
        Output side length of each square cell in the rectified grid.
    min_grid_size, max_grid_size:
        Inclusive bounds of the unknown row/column count search.
    refine:
        When ``False`` skip sub-pixel corner refinement (used for ablation).

    Returns
    -------
    GridDetection
        ``found=False, reason="no_grid"`` when no regular grid frame is found.
    """
    image = _validate_grayscale(gray, "gray")
    base_gray = _validate_grayscale(raw_gray, "raw_gray") if raw_gray is not None else image
    if base_gray.shape != image.shape:
        raise ValueError(
            f"gray and raw_gray must have the same shape, got {image.shape} vs {base_gray.shape}"
        )
    if not isinstance(cell_px, (int, np.integer)) or int(cell_px) <= 0:
        raise ValueError(f"cell_px must be a positive integer, got {cell_px}")
    if not (0.0 < float(detect_scale) <= 1.0):
        raise ValueError(f"detect_scale must be in (0, 1], got {detect_scale}")
    if not isinstance(min_grid_size, (int, np.integer)) or int(min_grid_size) < 2:
        raise ValueError(f"min_grid_size must be an integer >= 2, got {min_grid_size}")
    if not isinstance(max_grid_size, (int, np.integer)) or int(max_grid_size) < int(min_grid_size):
        raise ValueError(
            f"max_grid_size must be >= min_grid_size ({min_grid_size}), got {max_grid_size}"
        )
    min_cells = int(min_grid_size)
    max_cells = int(max_grid_size)
    cell_px = int(cell_px)

    if detect_input is None:
        detection_image = downscale_for_detection(base_gray, float(detect_scale))
    else:
        detection_image = _validate_grayscale(detect_input, "detect_input")

    candidates = _extract_quad_candidates(
        detection_image,
        adaptive_c=10.0,
        epsilon_factors=(0.02, 0.03, 0.04),
    )
    considered = 0
    best_valid: tuple[tuple[float, float], dict[str, object], dict[str, object]] | None = None
    best_any_score = 0.0

    def _evaluate_all(items: list[dict[str, object]]) -> None:
        nonlocal considered, best_valid, best_any_score
        for candidate in items:
            evaluated = _evaluate_candidate(
                detection_image, candidate["quad"], min_cells=min_cells, max_cells=max_cells  # type: ignore[arg-type]
            )
            considered += 1
            score = float(evaluated["score"])
            if score > best_any_score:
                best_any_score = score
            row_score = float(evaluated["rows"]["score"])  # type: ignore[index]
            col_score = float(evaluated["cols"]["score"])  # type: ignore[index]
            if (
                row_score >= _ACCEPT_MIN_AXIS_SCORE
                and col_score >= _ACCEPT_MIN_AXIS_SCORE
                and score >= _ACCEPT_MIN_GRID_SCORE
            ):
                key = (-score, float(candidate["area"]))  # type: ignore[arg-type]
                if best_valid is None or key < best_valid[0]:
                    best_valid = (key, candidate, evaluated)

    _evaluate_all(candidates)
    if best_valid is None and not candidates:
        # Fallback for very blurred/low-contrast frames where the default
        # adaptive threshold breaks the grid frame: retry with lower C and a
        # finer polygon-approximation factor.  Only triggered when the default
        # pass produced no quad at all, so normal frames pay no extra cost.
        fallback = _extract_quad_candidates(
            detection_image,
            adaptive_c=5.0,
            epsilon_factors=(0.01, 0.02, 0.03, 0.04, 0.05),
        )
        if fallback:
            _evaluate_all(fallback)

    if best_valid is None:
        return _failure(score=best_any_score, candidates_considered=considered)

    _key, candidate, evaluated = best_valid
    rows = int(evaluated["rows"]["count"])  # type: ignore[index]
    cols = int(evaluated["cols"]["count"])  # type: ignore[index]
    score = float(evaluated["score"])
    return _build_detection(
        gray=image,
        quad_detect=candidate["quad"],  # type: ignore[arg-type]
        rows=rows,
        cols=cols,
        score=score,
        candidates_considered=considered,
        detect_scale=float(detect_scale),
        raw_gray=base_gray,
        cell_px=cell_px,
        refine=bool(refine),
    )


# --------------------------------------------------------------------- overlay
def draw_grid_overlay(
    frame: np.ndarray,
    detection: GridDetection,
    *,
    color: tuple[int, int, int] = (90, 230, 120),
    cell_color: tuple[int, int, int] = (255, 205, 90),
    thickness: int = 2,
) -> np.ndarray:
    """Return a BGR copy of ``frame`` with the detected grid drawn on top."""
    if frame.ndim == 2:
        out = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    else:
        out = frame.copy()
    if not detection.found or detection.corners is None:
        return out

    corners = np.round(detection.corners).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(out, [corners], True, color, thickness, cv2.LINE_AA)
    for point in corners.reshape(-1, 2):
        cv2.circle(out, (int(point[0]), int(point[1])), max(3, thickness + 2), color, -1, cv2.LINE_AA)

    # Cell grid lines projected from the rectified lattice.
    rect_w = detection.cols * detection.cell_px
    rect_h = detection.rows * detection.cell_px
    vertical = []
    for c in range(detection.cols + 1):
        x = c * detection.cell_px
        vertical.extend([(x, 0.0), (x, rect_h)])
    horizontal = []
    for r in range(detection.rows + 1):
        y = r * detection.cell_px
        horizontal.extend([(0.0, y), (rect_w, y)])
    points = detection.rectified_to_source(np.asarray(vertical + horizontal, dtype=np.float64))
    v_count = len(vertical) // 2
    for c in range(detection.cols + 1):
        p0 = points[2 * c]
        p1 = points[2 * c + 1]
        cv2.line(
            out,
            (int(round(p0[0])), int(round(p0[1]))),
            (int(round(p1[0])), int(round(p1[1]))),
            cell_color,
            1,
            cv2.LINE_AA,
        )
    offset = len(vertical)
    for r in range(detection.rows + 1):
        p0 = points[offset + 2 * r]
        p1 = points[offset + 2 * r + 1]
        cv2.line(
            out,
            (int(round(p0[0])), int(round(p0[1]))),
            (int(round(p1[0])), int(round(p1[1]))),
            cell_color,
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        out,
        detection.status_label,
        (int(corners[0, 0, 0]), max(18, int(corners[0, 0, 1]) - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        1,
        cv2.LINE_AA,
    )
    return out
