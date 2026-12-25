"""Tests for the proxy_v1 cell readability metric."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from ar_wordsearch.readability import (
    PROXY_VERSION,
    CellBox,
    ReadabilityParams,
    evaluate_cell_readability,
    evaluate_readability,
    grid_cell_boxes,
)


def _letter_cell(size: int = 40) -> np.ndarray:
    """Binary cell (ink=255) with one centered letter-like vertical bar."""
    cell = np.zeros((size, size), dtype=np.uint8)
    x0 = size // 2 - 2
    y0 = int(size * 0.2)
    y1 = int(size * 0.8)
    cell[y0:y1, x0 : x0 + 4] = 255
    return cell


def test_grid_cell_boxes_partition_the_inner_bbox():
    cells = grid_cell_boxes(3, 4, (10, 20, 400, 300))
    assert len(cells) == 12
    assert (cells[0].row, cells[0].col) == (0, 0)
    assert (cells[0].x, cells[0].y, cells[0].w, cells[0].h) == (10, 20, 100, 100)
    last = cells[-1]
    assert (last.row, last.col) == (2, 3)
    assert (last.x, last.y, last.w, last.h) == (310, 220, 100, 100)
    # No gaps or overlaps along the first row.
    for a, b in zip(cells[:3], cells[1:4]):
        assert a.x + a.w == b.x


def test_grid_cell_boxes_validation():
    with pytest.raises(ValueError, match="positive"):
        grid_cell_boxes(0, 10, (0, 0, 100, 100))
    with pytest.raises(ValueError, match="grid_inner_bbox"):
        grid_cell_boxes(2, 2, (0, 0, 100))
    with pytest.raises(ValueError, match="positive"):
        grid_cell_boxes(2, 2, (0, 0, 0, 100))


def test_evaluate_cell_readability_accepts_clean_letter():
    readable, metrics = evaluate_cell_readability(_letter_cell())
    assert readable is True
    assert metrics["reasons"] == []
    assert metrics["components"] == 1
    assert metrics["dominant_ratio"] == pytest.approx(1.0)
    assert 0.3 <= metrics["height_ratio"] <= 0.9
    assert metrics["touches_border"] is False


def test_evaluate_cell_readability_rejects_bad_cells():
    empty = np.zeros((40, 40), dtype=np.uint8)
    readable, metrics = evaluate_cell_readability(empty)
    assert readable is False
    assert "empty" in metrics["reasons"]

    tiny = np.zeros((40, 40), dtype=np.uint8)
    tiny[19:21, 19:21] = 255
    readable, metrics = evaluate_cell_readability(tiny)
    assert readable is False
    assert any(reason in metrics["reasons"] for reason in ("height_too_small", "low_ink"))

    split = np.zeros((40, 40), dtype=np.uint8)
    split[10:30, 8:12] = 255
    split[10:30, 28:32] = 255
    readable, metrics = evaluate_cell_readability(split)
    assert readable is False
    assert "multiple_components" in metrics["reasons"]

    border = np.zeros((40, 40), dtype=np.uint8)
    border[0:20, 18:22] = 255
    readable, metrics = evaluate_cell_readability(border)
    assert readable is False
    assert "touches_border" in metrics["reasons"]

    with pytest.raises(ValueError, match="non-empty"):
        evaluate_cell_readability(np.empty((0, 0), dtype=np.uint8))


def test_evaluate_readability_scores_fraction_of_readable_cells():
    binary = np.zeros((80, 120), dtype=np.uint8)
    for r in range(2):
        for c in range(3):
            cell = _letter_cell(40)
            binary[r * 40 : (r + 1) * 40, c * 40 : (c + 1) * 40] = cell
    binary[40:80, 80:120] = 0  # blank one cell -> 5/6 readable

    cell_specs = [
        {"row": cell.row, "col": cell.col, "x": cell.x, "y": cell.y, "w": cell.w, "h": cell.h}
        for cell in grid_cell_boxes(2, 3, (0, 0, 120, 80))
    ]
    result = evaluate_readability(binary, {"id": "tiny", "cells": cell_specs})
    assert result.metric == PROXY_VERSION
    assert result.cells_total == 6
    assert result.cells_readable == 5
    assert result.score == pytest.approx(5 / 6)
    assert result.to_dict()["score"] == pytest.approx(5 / 6)
    assert "cells" not in result.to_dict()
    assert len(result.to_dict(include_cells=True)["cells"]) == 6

    # Mapping without explicit cells derives boxes from rows/cols/grid_inner_bbox.
    derived = evaluate_readability(
        binary, {"id": "tiny", "rows": 2, "cols": 3, "grid_inner_bbox": (0, 0, 120, 80)}
    )
    assert derived.score == pytest.approx(result.score)


def test_evaluate_readability_params_and_bounds():
    binary = np.zeros((40, 40), dtype=np.uint8)
    binary[10:30, 18:22] = 255
    strict = ReadabilityParams(min_dominant_ratio=1.01)
    result = evaluate_readability(
        binary,
        [grid_cell_boxes(1, 1, (0, 0, 40, 40))[0]],
        sheet_id="strict",
        params=strict,
    )
    assert result.score == 0.0

    with pytest.raises(ValueError, match="out of image bounds"):
        evaluate_readability(binary, [CellBox(0, 0, 35, 35, 10, 10)], sheet_id="bad")
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_readability(np.empty((0, 0), dtype=np.uint8), {"rows": 1, "cols": 1, "grid_inner_bbox": (0, 0, 10, 10)})
