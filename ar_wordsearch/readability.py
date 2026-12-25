"""Cell-level readability proxy (``proxy_v1``) used by T1 experiments.

T1 runs before the T3 template-matching letter reader exists, so experiments
need a deterministic stand-in for "can this cell's letter be read?".  Each
known cell box of a rectified sheet is thresholded and checked with classical
connected-components rules:

* ink coverage is in a plausible range for a capital letter,
* one dominant component holds >= 85% of the cell ink (no split/noisy blob),
* the dominant component height is 30-90% of the cell height,
* the component is roughly centred in the cell and does not touch cell edges.

After T3 is implemented, the same experiment harness can report real reader
accuracy alongside / instead of this proxy; the CSV column is labelled
``proxy_v1`` until then.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

PROXY_VERSION = "proxy_v1"


@dataclass(frozen=True)
class ReadabilityParams:
    min_ink_coverage: float = 0.02
    max_ink_coverage: float = 0.65
    min_dominant_ratio: float = 0.85
    # Calibrated on the clean Examples/example_1 sheet (letters ~42-48% of
    # cell height there), so the lower bound is 0.30 rather than 0.45.
    min_height_ratio: float = 0.30
    max_height_ratio: float = 0.90
    max_center_offset: float = 0.20


DEFAULT_PARAMS = ReadabilityParams()


@dataclass(frozen=True)
class CellBox:
    row: int
    col: int
    x: int
    y: int
    w: int
    h: int


@dataclass
class ReadabilityResult:
    sheet_id: str
    metric: str
    cells_total: int
    cells_readable: int
    score: float
    per_cell: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self, *, include_cells: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "sheet_id": self.sheet_id,
            "metric": self.metric,
            "cells_total": self.cells_total,
            "cells_readable": self.cells_readable,
            "score": self.score,
        }
        if include_cells:
            payload["cells"] = self.per_cell
        return payload


def grid_cell_boxes(
    rows: int, cols: int, grid_inner_bbox: Sequence[float]
) -> list[CellBox]:
    """Split ``grid_inner_bbox = (x, y, w, h)`` into ``rows x cols`` cell boxes."""
    if rows <= 0 or cols <= 0:
        raise ValueError(f"rows and cols must be positive, got {rows}x{cols}")
    if len(grid_inner_bbox) != 4:
        raise ValueError("grid_inner_bbox must be (x, y, w, h)")
    x0, y0, width, height = (float(v) for v in grid_inner_bbox)
    if width <= 0 or height <= 0:
        raise ValueError(f"grid_inner_bbox size must be positive, got {grid_inner_bbox}")
    xs = [int(round(x0 + c * width / cols)) for c in range(cols + 1)]
    ys = [int(round(y0 + r * height / rows)) for r in range(rows + 1)]
    cells: list[CellBox] = []
    for r in range(rows):
        for c in range(cols):
            x, y = xs[c], ys[r]
            w, h = xs[c + 1] - xs[c], ys[r + 1] - ys[r]
            if w <= 0 or h <= 0:
                raise ValueError(f"Degenerate cell at row={r}, col={c}: {w}x{h}")
            cells.append(CellBox(row=r, col=c, x=x, y=y, w=w, h=h))
    return cells


def evaluate_cell_readability(
    cell_mask: np.ndarray,
    *,
    params: ReadabilityParams = DEFAULT_PARAMS,
) -> tuple[bool, dict[str, Any]]:
    """Evaluate one binary cell crop (ink=255/nonzero, paper=0).

    Returns ``(readable, metrics)`` where ``metrics`` holds the measured
    ratios and a ``reasons`` list explaining any failure.
    """
    if cell_mask.ndim != 2 or cell_mask.size == 0:
        raise ValueError("cell_mask must be a non-empty 2-D binary image")
    if cell_mask.dtype == np.bool_:
        mask = cell_mask
    else:
        mask = cell_mask > 127
    h, w = mask.shape
    area = float(h * w)
    ink = int(np.count_nonzero(mask))
    coverage = ink / area

    reasons: list[str] = []
    if ink == 0:
        reasons.append("empty")
        return False, {
            "readable": False,
            "components": 0,
            "ink_coverage": 0.0,
            "dominant_ratio": 0.0,
            "height_ratio": 0.0,
            "width_ratio": 0.0,
            "center_offset": [0.0, 0.0],
            "touches_border": False,
            "reasons": reasons,
        }

    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    comp_stats = stats[1:] if count > 1 else np.empty((0, 5), dtype=np.int32)
    if comp_stats.shape[0] == 0:
        reasons.append("empty")
        return False, {
            "readable": False,
            "components": 0,
            "ink_coverage": coverage,
            "dominant_ratio": 0.0,
            "height_ratio": 0.0,
            "width_ratio": 0.0,
            "center_offset": [0.0, 0.0],
            "touches_border": False,
            "reasons": reasons,
        }

    areas = comp_stats[:, cv2.CC_STAT_AREA]
    best = int(np.argmax(areas))
    x = int(comp_stats[best, cv2.CC_STAT_LEFT])
    y = int(comp_stats[best, cv2.CC_STAT_TOP])
    bw = int(comp_stats[best, cv2.CC_STAT_WIDTH])
    bh = int(comp_stats[best, cv2.CC_STAT_HEIGHT])
    best_area = float(areas[best])

    dominant_ratio = best_area / float(ink)
    height_ratio = bh / float(h)
    width_ratio = bw / float(w)
    cx_offset = abs((x + bw / 2.0) / float(w) - 0.5)
    cy_offset = abs((y + bh / 2.0) / float(h) - 0.5)
    touches_border = x <= 0 or y <= 0 or x + bw >= w or y + bh >= h

    if coverage < params.min_ink_coverage:
        reasons.append("low_ink")
    elif coverage > params.max_ink_coverage:
        reasons.append("high_ink")
    if dominant_ratio < params.min_dominant_ratio:
        reasons.append("multiple_components")
    if height_ratio < params.min_height_ratio:
        reasons.append("height_too_small")
    elif height_ratio > params.max_height_ratio:
        reasons.append("height_too_large")
    if cx_offset > params.max_center_offset or cy_offset > params.max_center_offset:
        reasons.append("off_center")
    if touches_border:
        reasons.append("touches_border")

    readable = not reasons
    return readable, {
        "readable": readable,
        "components": int(count - 1),
        "component_count": int(count - 1),
        "ink_coverage": float(coverage),
        "dominant_ratio": float(dominant_ratio),
        "height_ratio": float(height_ratio),
        "width_ratio": float(width_ratio),
        "center_offset": [float(cx_offset), float(cy_offset)],
        "touches_border": bool(touches_border),
        "reasons": reasons,
    }


def evaluate_readability(
    binary: np.ndarray,
    sheet: Mapping[str, Any] | Sequence[CellBox],
    *,
    sheet_id: str | None = None,
    params: ReadabilityParams = DEFAULT_PARAMS,
) -> ReadabilityResult:
    """Evaluate all cells of a rectified binary sheet image.

    ``sheet`` is either a sheet spec mapping with ``rows``, ``cols`` and
    ``grid_inner_bbox`` (or an explicit ``cells`` list) as stored in
    ``sheets.json``, or a precomputed list of :class:`CellBox` objects.
    """
    if binary.ndim != 2 or binary.size == 0:
        raise ValueError("binary must be a non-empty 2-D image")
    if isinstance(sheet, Mapping):
        explicit_cells = sheet.get("cells")
        if explicit_cells is not None:
            cells = [
                CellBox(
                    row=int(item["row"]),
                    col=int(item["col"]),
                    x=int(item["x"]),
                    y=int(item["y"]),
                    w=int(item["w"]),
                    h=int(item["h"]),
                )
                for item in explicit_cells
            ]
        else:
            cells = grid_cell_boxes(int(sheet["rows"]), int(sheet["cols"]), sheet["grid_inner_bbox"])
        resolved_id = sheet_id or str(sheet.get("id", "unknown"))
    else:
        cells = list(sheet)
        resolved_id = sheet_id or "unknown"

    per_cell: list[dict[str, Any]] = []
    readable_count = 0
    height, width = binary.shape[:2]
    for cell in cells:
        if cell.x < 0 or cell.y < 0 or cell.x + cell.w > width or cell.y + cell.h > height:
            raise ValueError(f"Cell box out of image bounds: {cell}")
        crop = binary[cell.y : cell.y + cell.h, cell.x : cell.x + cell.w]
        readable, metrics = evaluate_cell_readability(crop, params=params)
        if readable:
            readable_count += 1
        per_cell.append(
            {
                "row": cell.row,
                "col": cell.col,
                "readable": bool(readable),
                **metrics,
            }
        )

    total = len(cells)
    score = readable_count / total if total else 0.0
    return ReadabilityResult(
        sheet_id=resolved_id,
        metric=PROXY_VERSION,
        cells_total=total,
        cells_readable=readable_count,
        score=float(score),
        per_cell=per_cell,
    )
