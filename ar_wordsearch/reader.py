"""T3 letter reader: segment cells, normalise glyphs and template-match A-Z.

Pipeline per cell (classical OpenCV + NumPy only):

1. Take a ``cell_px x cell_px`` tile of the T2 rectified grayscale grid.
2. Trim a tiny border and threshold with Otsu (ink foreground) after a light
   Gaussian denoise; ensure the foreground is the minority class.
3. Separate the letter from background remnants/noise with connected
   components, rejecting border-touching components (grid-frame bleed) and
   tiny specks; keep the dominant letter component.
4. Normalise the component crop preserving aspect ratio into a canonical
   centred bitmap and measure aspect ratio / hole count / ink density.
5. Score against A-Z templates from five OpenCV Hershey font faces using
   normalized cross-correlation (zero-mean unit-norm vector dot products are
   equivalent to ``cv2.matchTemplate`` with ``TM_CCOEFF_NORMED`` on the
   same-sized patch).  ``combined`` mode multiplies the NCC by a shape-feature
   similarity factor so hole count and aspect ratio can separate look-alikes
   (the other modes ``template`` / ``aspect`` / ``holes`` are used for the T3
   ablation study).
6. Keep the top-3 candidate letters and confidence per cell.

The reader exposes four glyph rotations (0/90/180/270 degrees, counter-
clockwise applied to each cell glyph) used by the T3 orientation step.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .templates import (
    ALPHABET,
    GLYPH_SIZE,
    GlyphFeatures,
    TemplateLibrary,
    _place_glyph_crop,
    default_library,
    glyph_vectors,
)

DEFAULT_INSET_FRAC = 0.035
DEFAULT_MIN_AREA_FRAC = 0.004
DEFAULT_MIN_CONTRAST = 18.0
DEFAULT_MIN_STD = 5.0
VALID_ROTATIONS_DEG: tuple[int, ...] = (0, 90, 180, 270)


@dataclass(frozen=True)
class Glyph:
    """One segmented, normalised cell glyph."""

    bitmap: np.ndarray
    features: GlyphFeatures
    component_area: int = 0


@dataclass(frozen=True)
class LetterCandidate:
    letter: str
    score: float


@dataclass(frozen=True)
class LetterCell:
    """Recognition result for one grid cell."""

    row: int
    col: int
    letter: str
    confidence: float
    candidates: tuple[LetterCandidate, ...] = ()

    @property
    def top3(self) -> tuple[LetterCandidate, ...]:
        return self.candidates

    def to_dict(self) -> dict[str, object]:
        return {
            "row": self.row,
            "col": self.col,
            "letter": self.letter,
            "confidence": float(self.confidence),
            "candidates": [
                {"letter": candidate.letter, "score": float(candidate.score)}
                for candidate in self.candidates
            ],
        }


@dataclass
class LetterGrid:
    """Recognised letters for a rectified grid, row-major."""

    rows: int
    cols: int
    cells: tuple[LetterCell, ...]
    rotation_deg: int = 0
    cell_px: int = 64
    mode: str = "combined"

    def __post_init__(self) -> None:
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError(f"rows/cols must be positive, got {self.rows}x{self.cols}")
        if len(self.cells) != self.rows * self.cols:
            raise ValueError(
                f"Expected {self.rows * self.cols} cells, got {len(self.cells)}"
            )
        if self.rotation_deg not in VALID_ROTATIONS_DEG:
            raise ValueError(
                f"rotation_deg must be one of {VALID_ROTATIONS_DEG}, got {self.rotation_deg}"
            )

    @property
    def letters(self) -> list[list[str]]:
        """Letter characters as a ``rows x cols`` list of lists."""
        return [
            [self.cells[r * self.cols + c].letter for c in range(self.cols)]
            for r in range(self.rows)
        ]

    @property
    def letter_rows(self) -> list[str]:
        return ["".join(row) for row in self.letters]

    @property
    def confidence_map(self) -> np.ndarray:
        """``(rows, cols)`` float32 array of top-1 confidence scores."""
        data = [cell.confidence for cell in self.cells]
        return np.asarray(data, dtype=np.float32).reshape(self.rows, self.cols)

    @property
    def status_label(self) -> str:
        return f"LETTERS {self.rows}x{self.cols}"

    def cell(self, row: int, col: int) -> LetterCell:
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise ValueError(f"Cell out of range: row={row}, col={col}")
        return self.cells[row * self.cols + col]

    def candidates(self, row: int, col: int) -> tuple[LetterCandidate, ...]:
        return self.cell(row, col).candidates

    def to_dict(self, *, include_candidates: bool = True) -> dict[str, object]:
        payload: dict[str, object] = {
            "rows": self.rows,
            "cols": self.cols,
            "rotation_deg": self.rotation_deg,
            "cell_px": self.cell_px,
            "mode": self.mode,
            "letters": self.letter_rows,
            "confidence_mean": float(self.confidence_map.mean()),
        }
        if include_candidates:
            payload["cells"] = [cell.to_dict() for cell in self.cells]
        return payload


def _as_uint8_gray(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("image must be a non-empty 2-D grayscale array")
    if arr.dtype == np.uint8:
        return arr
    return np.clip(arr, 0, 255).astype(np.uint8)


def extract_cell_glyph(
    cell_gray: np.ndarray,
    *,
    inset_frac: float = DEFAULT_INSET_FRAC,
    min_area_frac: float = DEFAULT_MIN_AREA_FRAC,
    min_contrast: float = DEFAULT_MIN_CONTRAST,
    min_std: float = DEFAULT_MIN_STD,
    library_size: int = GLYPH_SIZE,
) -> Glyph | None:
    """Segment a single letter cell into a canonical glyph.

    Returns ``None`` for blank/low-contrast cells or when no valid letter
    component is found.  The boundary remnant of the grid frame touches the
    crop edge and is rejected by the border-touch rule; the dominant interior
    component becomes the letter.
    """
    gray = _as_uint8_gray(cell_gray)
    h, w = gray.shape
    inset = max(1, int(round(inset_frac * min(h, w))))
    if 2 * inset >= min(h, w):
        inset = 1
    roi = gray[inset : h - inset, inset : w - inset]
    if roi.size == 0 or min(roi.shape) < 4:
        return None

    blur = cv2.GaussianBlur(roi, (3, 3), 0)
    _mean, std_dev = cv2.meanStdDev(blur)
    if float(std_dev[0, 0]) < min_std:
        return None
    min_val, max_val, _min_loc, _max_loc = cv2.minMaxLoc(blur)
    if float(max_val - min_val) < min_contrast:
        return None

    threshold, binary = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    if threshold < 1.0:
        return None
    foreground = cv2.countNonZero(binary)
    if foreground == 0:
        return None
    # Ink must be the minority class (paper background dominates a letter cell).
    if foreground > binary.size * 0.55:
        binary = 255 - binary
        foreground = binary.size - foreground
    if foreground < max(2, int(min_area_frac * binary.size)):
        return None

    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return None
    roi_h, roi_w = binary.shape
    min_area = max(3, int(round(min_area_frac * binary.size)))
    max_area = binary.size * 0.60
    # Usually a cell has one foreground component; a scalar scan over the tiny
    # stats table avoids many small NumPy temporaries per cell.
    best_index = -1
    best_area = 0
    best_box = (0, 0, 0, 0)
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area or area <= best_area:
            continue
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        bw = int(stats[label, cv2.CC_STAT_WIDTH])
        bh = int(stats[label, cv2.CC_STAT_HEIGHT])
        if x <= 0 or y <= 0 or x + bw >= roi_w or y + bh >= roi_h:
            continue  # grid-frame remnant or noise touching the cell edge
        best_index = label
        best_area = area
        best_box = (x, y, bw, bh)
    if best_index < 0:
        return None
    x, y, bw, bh = best_box
    component = (labels[y : y + bh, x : x + bw] == best_index).astype(np.uint8)
    normalized = _place_glyph_crop(component, size=library_size)
    if normalized is None:
        return None
    bitmap, features = normalized
    return Glyph(bitmap=bitmap, features=features, component_area=best_area)


def _cell_tiles(
    warped_gray: np.ndarray, rows: int, cols: int, cell_px: int | None
) -> tuple[np.ndarray, int]:
    gray = _as_uint8_gray(warped_gray)
    if rows <= 0 or cols <= 0:
        raise ValueError(f"rows/cols must be positive, got {rows}x{cols}")
    if cell_px is None:
        cell_px = min(gray.shape[0] // rows, gray.shape[1] // cols)
    if cell_px <= 0:
        raise ValueError(f"Invalid cell_px={cell_px}")
    if gray.shape[0] < rows * cell_px or gray.shape[1] < cols * cell_px:
        raise ValueError(
            f"warped image {gray.shape} is smaller than {rows}x{cols} cells at "
            f"cell_px={cell_px}"
        )
    return gray, int(cell_px)


def _extract_all_glyphs(
    gray: np.ndarray,
    rows: int,
    cols: int,
    cell_px: int,
    *,
    library_size: int,
) -> list[Glyph | None]:
    glyphs: list[Glyph | None] = []
    for r in range(rows):
        y0 = r * cell_px
        for c in range(cols):
            x0 = c * cell_px
            cell = gray[y0 : y0 + cell_px, x0 : x0 + cell_px]
            glyphs.append(extract_cell_glyph(cell, library_size=library_size))
    return glyphs


@lru_cache(maxsize=16)
def _rotation_permutation(size: int, k: int) -> np.ndarray:
    """Column permutation mapping a flattened glyph to its ``np.rot90`` copy."""
    grid = np.arange(size * size, dtype=np.int64).reshape(size, size)
    return np.rot90(grid, k).reshape(-1)


@lru_cache(maxsize=16)
def _rotation_source_maps(size: int, k: int) -> np.ndarray:
    """Source index maps rotating a canonical glyph *and* keeping it centred.

    ``_place_glyph_crop`` centres the resized glyph block with floor rounding,
    so when an ink dimension is odd a plain ``np.rot90`` shifts the block by
    one pixel relative to the canonical template placement.  That sub-pixel
    mismatch is enough to turn e.g. a rotated ``O`` into ``C`` in template NCC.
    The four rows here (indexed by ``(h_odd << 1) | w_odd`` of the upright ink
    box) fold the one-pixel correction into the column mapping so rotated
    glyphs match ``cv2.resize``/``_place_glyph_crop`` applied to the rotated
    component exactly.
    """
    perm = _rotation_permutation(size, k)
    rows, cols = np.divmod(np.arange(size * size, dtype=np.int64), size)
    maps = []
    for h_odd in (0, 1):
        for w_odd in (0, 1):
            if k == 1:
                dy, dx = -w_odd, 0
            elif k == 2:
                dy, dx = -h_odd, -w_odd
            else:
                dy, dx = 0, -h_odd
            shifted = ((rows - dy) % size) * size + ((cols - dx) % size)
            maps.append(perm[shifted])
    return np.stack(maps)


def _ink_parity_classes(base_stack: np.ndarray) -> np.ndarray:
    """``(h_odd << 1) | w_odd`` for each glyph's ink bounding box."""
    ink = base_stack > 0
    h_odd = (ink.any(axis=2).sum(axis=1) & 1).astype(np.int64)
    w_odd = (ink.any(axis=1).sum(axis=1) & 1).astype(np.int64)
    return (h_odd << 1) | w_odd


def _rotated_vectors(
    vectors: np.ndarray, classes: np.ndarray, size: int, k: int
) -> np.ndarray:
    """Apply rotation ``k`` (90-degree CCW steps) while preserving centring."""
    indices = _rotation_source_maps(size, k)[classes]
    return np.take_along_axis(vectors, indices, axis=1)


def _scores_for_rotation(
    base_stack: np.ndarray,
    base_aspects: np.ndarray,
    base_holes: np.ndarray,
    *,
    rotation_deg: int,
    library: TemplateLibrary,
    mode: str,
    base_vectors: np.ndarray | None = None,
) -> np.ndarray | None:
    """Return ``(M, 26)`` letter scores for ``M`` present glyphs at one rotation."""
    if base_stack.shape[0] == 0:
        return None
    k = (rotation_deg // 90) % 4
    vectors = glyph_vectors(base_stack) if base_vectors is None else base_vectors
    if k:
        classes = _ink_parity_classes(base_stack)
        vectors = _rotated_vectors(vectors, classes, int(base_stack.shape[-1]), k)
    aspects = base_aspects if k % 2 == 0 else 1.0 / np.maximum(base_aspects, 1e-3)
    scores, _ncc = library.score_vectors(
        vectors, aspects, base_holes, mode=mode
    )
    return scores


def _scores_for_all_rotations(
    base_stack: np.ndarray,
    base_aspects: np.ndarray,
    base_holes: np.ndarray,
    *,
    library: TemplateLibrary,
    mode: str,
    base_vectors: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Score 0/90/180/270 glyph rotations in one batched library call."""
    m = int(base_stack.shape[0])
    if m == 0:
        return None, None, None, None
    vectors = glyph_vectors(base_stack) if base_vectors is None else base_vectors
    size = int(base_stack.shape[-1])
    classes = _ink_parity_classes(base_stack)
    stacked = np.concatenate(
        [
            vectors,
            _rotated_vectors(vectors, classes, size, 1),
            _rotated_vectors(vectors, classes, size, 2),
            _rotated_vectors(vectors, classes, size, 3),
        ],
        axis=0,
    )
    inv_aspects = 1.0 / np.maximum(base_aspects, 1e-3)
    aspects = np.concatenate([base_aspects, inv_aspects, base_aspects, inv_aspects])
    holes = np.tile(base_holes, 4)
    scores, _ncc = library.score_vectors(stacked, aspects, holes, mode=mode)
    return tuple(scores[i * m : (i + 1) * m] for i in range(4))  # type: ignore[return-value]


def _cells_from_scores(
    glyphs: list[Glyph | None],
    scores_by_cell: dict[int, np.ndarray],
    rows: int,
    cols: int,
) -> tuple[LetterCell, ...]:
    cells: list[LetterCell] = []
    for idx, glyph in enumerate(glyphs):
        row, col = divmod(idx, cols)
        if glyph is None or idx not in scores_by_cell:
            cells.append(
                LetterCell(row=row, col=col, letter="?", confidence=0.0, candidates=())
            )
            continue
        scores = scores_by_cell[idx]
        order = np.argsort(-scores, kind="stable")[:3]
        candidates = tuple(
            LetterCandidate(letter=ALPHABET[int(letter_idx)], score=float(scores[letter_idx]))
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
    return tuple(cells)


def _cells_for_present(
    present_indices: list[int],
    scores: np.ndarray | None,
    *,
    rows: int,
    cols: int,
) -> tuple[LetterCell, ...]:
    """Build cells with vectorized top-3 selection for the present glyphs."""
    cells: list[LetterCell | None] = [None] * (rows * cols)
    if scores is not None and present_indices:
        order = np.argsort(-scores, axis=1, kind="stable")[:, :3]
        top_scores = np.take_along_axis(scores, order, axis=1)
        for row_idx, cell_idx in enumerate(present_indices):
            row, col = divmod(cell_idx, cols)
            order_row = order[row_idx]
            score_row = top_scores[row_idx]
            candidates = tuple(
                LetterCandidate(
                    letter=ALPHABET[int(letter_idx)], score=float(score_row[j])
                )
                for j, letter_idx in enumerate(order_row)
            )
            top = candidates[0]
            confidence = 1.0 if top.score > 1.0 else (0.0 if top.score < 0.0 else top.score)
            cells[cell_idx] = LetterCell(
                row=row,
                col=col,
                letter=top.letter,
                confidence=confidence,
                candidates=candidates,
            )
    for idx in range(len(cells)):
        if cells[idx] is None:
            row, col = divmod(idx, cols)
            cells[idx] = LetterCell(
                row=row, col=col, letter="?", confidence=0.0, candidates=()
            )
    return tuple(cells)  # type: ignore[return-value]


def _grid_from_scores(
    present_indices: list[int],
    scores: np.ndarray | None,
    *,
    rows: int,
    cols: int,
    rotation_deg: int,
    cell_px: int,
    mode: str,
) -> LetterGrid:
    cells = _cells_for_present(present_indices, scores, rows=rows, cols=cols)
    return LetterGrid(
        rows=rows,
        cols=cols,
        cells=cells,
        rotation_deg=rotation_deg,
        cell_px=cell_px,
        mode=mode,
    )


def _prepare_glyph_arrays(
    glyphs: list[Glyph | None],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    present_indices = [idx for idx, glyph in enumerate(glyphs) if glyph is not None]
    if not present_indices:
        return (
            np.empty((0, GLYPH_SIZE, GLYPH_SIZE), dtype=np.float32),
            np.empty((0,), dtype=np.float64),
            np.empty((0,), dtype=np.int32),
            [],
        )
    sample = glyphs[present_indices[0]]
    assert sample is not None
    base_stack = np.stack([glyphs[idx].bitmap for idx in present_indices]).astype(
        np.float32
    )
    base_aspects = np.asarray(
        [glyphs[idx].features.aspect for idx in present_indices], dtype=np.float64
    )
    base_holes = np.asarray(
        [glyphs[idx].features.holes for idx in present_indices], dtype=np.int32
    )
    return base_stack, base_aspects, base_holes, present_indices


def read_letter_grid(
    warped_gray: np.ndarray,
    *,
    rows: int,
    cols: int,
    cell_px: int | None = None,
    rotation_deg: int = 0,
    library: TemplateLibrary | None = None,
    mode: str = "combined",
) -> LetterGrid:
    """Recognise every cell of a rectified grid at one glyph rotation."""
    if rotation_deg not in VALID_ROTATIONS_DEG:
        raise ValueError(
            f"rotation_deg must be one of {VALID_ROTATIONS_DEG}, got {rotation_deg}"
        )
    gray, resolved_cell_px = _cell_tiles(warped_gray, rows, cols, cell_px)
    lib = library if library is not None else default_library()
    glyphs = _extract_all_glyphs(
        gray, rows, cols, resolved_cell_px, library_size=lib.size
    )
    base_stack, base_aspects, base_holes, present = _prepare_glyph_arrays(glyphs)
    base_vectors = glyph_vectors(base_stack) if base_stack.shape[0] else None
    scores = _scores_for_rotation(
        base_stack,
        base_aspects,
        base_holes,
        rotation_deg=rotation_deg,
        library=lib,
        mode=mode,
        base_vectors=base_vectors,
    )
    return _grid_from_scores(
        present,
        scores,
        rows=rows,
        cols=cols,
        rotation_deg=rotation_deg,
        cell_px=resolved_cell_px,
        mode=mode,
    )


def read_all_orientations(
    warped_gray: np.ndarray,
    *,
    rows: int,
    cols: int,
    cell_px: int | None = None,
    library: TemplateLibrary | None = None,
    mode: str = "combined",
) -> tuple[LetterGrid, LetterGrid, LetterGrid, LetterGrid]:
    """Read the grid at 0, 90, 180 and 270 degrees glyph rotation.

    Segmentation and feature measurement run once per cell; only the
    normalised glyph bitmap is rotated and re-scored for each orientation.
    """
    gray, resolved_cell_px = _cell_tiles(warped_gray, rows, cols, cell_px)
    lib = library if library is not None else default_library()
    glyphs = _extract_all_glyphs(
        gray, rows, cols, resolved_cell_px, library_size=lib.size
    )
    base_stack, base_aspects, base_holes, present = _prepare_glyph_arrays(glyphs)
    base_vectors = glyph_vectors(base_stack) if base_stack.shape[0] else None
    scores_by_rotation = _scores_for_all_rotations(
        base_stack,
        base_aspects,
        base_holes,
        library=lib,
        mode=mode,
        base_vectors=base_vectors,
    )
    grids = tuple(
        _grid_from_scores(
            present,
            scores,
            rows=rows,
            cols=cols,
            rotation_deg=deg,
            cell_px=resolved_cell_px,
            mode=mode,
        )
        for deg, scores in zip(VALID_ROTATIONS_DEG, scores_by_rotation)
    )
    return grids  # type: ignore[return-value]
