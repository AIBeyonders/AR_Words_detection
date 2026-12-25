"""Tests for T2: grid frame detection, corner refinement, warp and cell map."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.degrade import add_gaussian_noise
from ar_wordsearch.grid import (
    GridCell,
    GridDetection,
    detect_grid,
    draw_grid_overlay,
    order_quad_points,
    refine_corners,
)
from ar_wordsearch.preprocess import motion_blur

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_1 = REPO_ROOT / "Examples" / "example_1.png"


def _cross(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _cyclic_corner_error(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """Mean/max corner error allowing a cyclic shift (image-space TL start)."""
    best = (float("inf"), float("inf"))
    for shift in range(4):
        err = np.linalg.norm(pred - np.roll(gt, -shift, axis=0), axis=1)
        cand = (float(err.mean()), float(err.max()))
        if cand[0] < best[0]:
            best = cand
    return best


def _make_grid(
    rows: int,
    cols: int,
    *,
    cell: int = 64,
    frame: int = 8,
    margin: int = 60,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a synthetic white-paper sheet with dark frame + random letters.

    Returns ``(gray_image, inner_corners_tl_tr_br_bl)`` where the inner corners
    are the boundary of the letter cells (inner edge of the dark frame).
    """
    rng = np.random.default_rng(seed)
    inner_w, inner_h = cols * cell, rows * cell
    width = inner_w + 2 * frame + 2 * margin
    height = inner_h + 2 * frame + 2 * margin
    image = np.full((height, width), 255, dtype=np.uint8)
    x0, y0 = margin, margin
    cv2.rectangle(image, (x0, y0), (x0 + inner_w + 2 * frame - 1, y0 + inner_h + 2 * frame - 1), 0, -1)
    ix, iy = x0 + frame, y0 + frame
    cv2.rectangle(image, (ix, iy), (ix + inner_w - 1, iy + inner_h - 1), 255, -1)
    for row in range(rows):
        for col in range(cols):
            letter = chr(ord("A") + int(rng.integers(0, 26)))
            scale = min(1.2, cell / 55.0)
            thickness = 2
            (lw, lh), _ = cv2.getTextSize(letter, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
            cx = ix + (col + 0.5) * cell
            cy = iy + (row + 0.5) * cell
            cv2.putText(
                image,
                letter,
                (int(round(cx - lw / 2.0)), int(round(cy + lh / 2.0))),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                0,
                thickness,
                cv2.LINE_AA,
            )
    corners = np.array(
        [[ix, iy], [ix + inner_w, iy], [ix + inner_w, iy + inner_h], [ix, iy + inner_h]],
        dtype=np.float64,
    )
    return image, corners


# --------------------------------------------------------------- corner order
def test_order_quad_points_clockwise_and_rotation_invariant():
    expected = np.array([[10, 10], [90, 10], [90, 80], [10, 80]], dtype=np.float64)
    # Shuffled, counter-clockwise input must be restored to TL, TR, BR, BL.
    shuffled = expected[[2, 0, 3, 1]]
    ordered = order_quad_points(shuffled)
    np.testing.assert_allclose(ordered, expected)
    for i in range(4):
        e1 = ordered[(i + 1) % 4] - ordered[i]
        e2 = ordered[(i + 2) % 4] - ordered[(i + 1) % 4]
        assert _cross(e1, e2) > 0  # clockwise in image coordinates (y down)
    assert int(np.argmin(ordered[:, 0] + ordered[:, 1])) == 0

    # Rotating the quad by 90 degrees keeps clockwise order and starts at the
    # top-left-most vertex of the rotated image (no fixed physical corner).
    h, w = 90.0, 100.0
    rotated = np.column_stack([h - expected[:, 1], expected[:, 0]])
    ordered_rot = order_quad_points(rotated[::-1])
    assert int(np.argmin(ordered_rot[:, 0] + ordered_rot[:, 1])) == 0
    assert set(map(tuple, ordered_rot.tolist())) == set(map(tuple, rotated.tolist()))
    for i in range(4):
        e1 = ordered_rot[(i + 1) % 4] - ordered_rot[i]
        e2 = ordered_rot[(i + 2) % 4] - ordered_rot[(i + 1) % 4]
        assert _cross(e1, e2) > 0

    with pytest.raises(ValueError, match="4 points"):
        order_quad_points(np.zeros((3, 2)))
    with pytest.raises(ValueError, match="finite"):
        order_quad_points(np.array([[0, 0], [1, 0], [1, 1], [np.nan, 1]]))


# -------------------------------------------------------------- grid detection
def test_detect_grid_unknown_rectangular_size_and_cell_map():
    image, gt = _make_grid(6, 9, cell=64, seed=3)
    result = detect_grid(image, raw_gray=image, detect_scale=0.5)

    assert isinstance(result, GridDetection)
    assert result.found is True
    assert result.reason == "ok"
    assert (result.rows, result.cols) == (6, 9)
    assert result.score > 0.6
    assert result.status_label == "GRID 6x9"
    assert result.corners is not None and result.corners.shape == (4, 2)
    assert result.corners_refined is True
    assert result.rectified_size == (9 * 64, 6 * 64)
    assert result.warped is not None and result.warped.shape == (6 * 64, 9 * 64)
    assert result.warped.dtype == np.uint8
    assert result.cell_px == 64

    # Refined corners land on the inner frame boundary (sub-pixel accuracy).
    mean_err, max_err = _cyclic_corner_error(result.corners, gt)
    assert mean_err < 1.5
    assert max_err < 2.0

    # Homography maps source -> rectified and inverse maps rectified -> source.
    assert result.homography is not None and result.inverse_homography is not None
    assert result.homography.shape == (3, 3)
    assert result.inverse_homography.shape == (3, 3)
    np.testing.assert_allclose(result.homography @ result.inverse_homography, np.eye(3), atol=1e-6)
    mapped = result.source_to_rectified(result.corners)
    expected_rect = np.array([[0, 0], [9 * 64, 0], [9 * 64, 6 * 64], [0, 6 * 64]], dtype=np.float64)
    np.testing.assert_allclose(mapped, expected_rect, atol=1e-4)

    probe = np.array([[123.4, 234.5], [456.7, 89.1]])
    roundtrip = result.rectified_to_source(result.source_to_rectified(probe))
    np.testing.assert_allclose(roundtrip, probe, atol=1e-6)

    # Cell map: every cell has row/col, source centre and valid 8-neighbours.
    assert len(result.cells) == 6 * 9
    assert all(isinstance(cell, GridCell) for cell in result.cells)
    centers = result.centers
    assert centers is not None and centers.shape == (6, 9, 2)
    corners_cell = result.cell(0, 0)
    assert corners_cell.row == 0 and corners_cell.col == 0
    assert corners_cell.neighbors == ((0, 1), (1, 0), (1, 1))
    assert len(result.cell(2, 4).neighbors) == 8
    assert len(result.cell(5, 8).neighbors) == 3
    assert len(result.cell(0, 4).neighbors) == 5

    # Cell centre in source coords is the inverse projection of its rectified centre.
    for row, col in ((0, 0), (2, 4), (5, 8)):
        cx, cy = result.cell(row, col).center
        rectified = result.source_to_rectified(np.array([[cx, cy]]))[0]
        np.testing.assert_allclose(
            rectified, [(col + 0.5) * 64, (row + 0.5) * 64], atol=1e-4
        )
    cell_corners = result.cell_corners(1, 2)
    assert cell_corners.shape == (4, 2)
    assert np.all(np.isfinite(cell_corners))

    with pytest.raises(ValueError, match="out of range"):
        result.cell(6, 0)
    with pytest.raises(ValueError, match="out of range"):
        result.cell_corners(0, 9)


def test_detect_grid_refinement_improves_corners_and_gate_falls_back():
    image, gt = _make_grid(6, 9, cell=64, seed=4)
    unrefined = detect_grid(image, raw_gray=image, detect_scale=0.5, refine=False)
    refined = detect_grid(image, raw_gray=image, detect_scale=0.5, refine=True)
    assert unrefined.found and refined.found
    assert unrefined.corners_refined is False
    assert refined.corners_refined is True
    raw_err = _cyclic_corner_error(unrefined.corners, gt)[0]
    ref_err = _cyclic_corner_error(refined.corners, gt)[0]
    assert ref_err < raw_err
    assert ref_err < 1.0

    # Direct refinement on a perturbed quad moves corners back onto the frame.
    perturbed = gt + np.array([[3, -2], [-2, 3], [3, 2], [-2, -3]], dtype=np.float64)
    corrected = refine_corners(image, perturbed)
    before = _cyclic_corner_error(perturbed, gt)[0]
    after = _cyclic_corner_error(corrected, gt)[0]
    assert after < 1.5 and after < before / 2.0

    # No edge evidence -> corners returned unchanged (after ordering).
    blank = np.full((200, 200), 255, dtype=np.uint8)
    square = np.array([[20, 20], [120, 20], [120, 100], [20, 100]], dtype=np.float64)
    np.testing.assert_allclose(refine_corners(blank, square), square)


def test_detect_grid_handles_strong_motion_blur_via_fallback():
    image, _gt = _make_grid(10, 10, cell=64, seed=8)
    degraded = add_gaussian_noise(
        motion_blur(image, 31, 0), 10.0, rng=np.random.default_rng(8)
    )
    result = detect_grid(degraded, raw_gray=degraded, detect_scale=0.5)
    assert result.found is True
    assert (result.rows, result.cols) == (10, 10)
    assert result.candidates_considered >= 1


def test_detect_grid_example_page_and_90_degree_rotation():
    assert EXAMPLE_1.is_file(), f"Missing example sheet: {EXAMPLE_1}"
    page = cv2.imread(str(EXAMPLE_1), cv2.IMREAD_GRAYSCALE)
    assert page is not None
    gt = np.array([[100, 250], [1140, 250], [1140, 1290], [100, 1290]], dtype=np.float64)

    result = detect_grid(page, raw_gray=page, detect_scale=0.5)
    assert result.found is True
    assert (result.rows, result.cols) == (10, 10)
    assert result.corners_refined is True
    assert (_cyclic_corner_error(result.corners, gt)[0]) < 1.5

    rotated = cv2.rotate(page, cv2.ROTATE_90_CLOCKWISE)
    height = page.shape[0]
    gt_rot = np.column_stack([height - 1 - gt[:, 1], gt[:, 0]])
    rotated_result = detect_grid(rotated, raw_gray=rotated, detect_scale=0.5)
    assert rotated_result.found is True
    assert (rotated_result.rows, rotated_result.cols) == (10, 10)
    # Consistent image-space ordering: starts at top-left-most corner, clockwise.
    assert int(np.argmin(rotated_result.corners[:, 0] + rotated_result.corners[:, 1])) == 0
    assert (_cyclic_corner_error(rotated_result.corners, gt_rot)[0]) < 1.5


def test_detect_grid_accepts_bgr_and_detect_input_and_custom_cell_px():
    image, _gt = _make_grid(4, 5, cell=60, seed=11)
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    result = detect_grid(bgr, detect_scale=0.5, cell_px=32)
    assert result.found is True
    assert (result.rows, result.cols) == (4, 5)
    assert result.cell_px == 32
    assert result.rectified_size == (5 * 32, 4 * 32)
    assert result.warped.shape == (4 * 32, 5 * 32)


# ------------------------------------------------------------------- rejection
def _text_page(width: int = 900, height: int = 640) -> np.ndarray:
    page = np.full((height, width), 255, dtype=np.uint8)
    for i in range(16):
        cv2.putText(
            page,
            "Lorem ipsum dolor sit amet consectetur adipiscing elit sed do",
            (30, 70 + i * 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            0,
            1,
            cv2.LINE_AA,
        )
    return page


def _empty_framed_page(width: int = 900, height: int = 640) -> np.ndarray:
    scene = np.full((height, width), 95, dtype=np.uint8)
    page = np.full((height - 80, width - 160), 255, dtype=np.uint8)
    cv2.rectangle(page, (40, 40), (page.shape[1] - 41, page.shape[0] - 41), 0, 8)
    scene[40 : 40 + page.shape[0], 80 : 80 + page.shape[1]] = page
    return scene


@pytest.mark.parametrize(
    "name",
    ["blank_white", "blank_dark", "noise", "text_page", "text_on_table", "empty_frame"],
)
def test_detect_grid_rejects_frames_without_grid(name: str):
    rng = np.random.default_rng(123)
    if name == "blank_white":
        frame = np.full((360, 640), 255, dtype=np.uint8)
    elif name == "blank_dark":
        frame = np.zeros((360, 640), dtype=np.uint8)
    elif name == "noise":
        frame = rng.integers(0, 256, size=(240, 360), dtype=np.uint8)
    elif name == "text_page":
        frame = _text_page()
    elif name == "text_on_table":
        frame = np.full((640, 900), 95, dtype=np.uint8)
        page = _text_page(720, 520)
        frame[60 : 60 + page.shape[0], 90 : 90 + page.shape[1]] = page
    else:
        frame = _empty_framed_page()

    result = detect_grid(frame, raw_gray=frame, detect_scale=0.5)
    assert result.found is False
    assert result.reason == "no_grid"
    assert result.corners is None
    assert result.rows == 0 and result.cols == 0
    assert result.homography is None and result.inverse_homography is None
    assert result.warped is None
    assert result.cells == ()
    assert result.centers is None
    assert result.rectified_size == (0, 0)
    assert result.status_label == "NO GRID"

    with pytest.raises(ValueError, match="no grid"):
        result.cell(0, 0)
    with pytest.raises(ValueError, match="no grid"):
        result.source_to_rectified(np.array([[0.0, 0.0]]))
    with pytest.raises(ValueError, match="no grid"):
        result.rectified_to_source(np.array([[0.0, 0.0]]))
    with pytest.raises(ValueError, match="no grid"):
        result.cell_corners(0, 0)


# ------------------------------------------------------------------- validation
def test_detect_grid_and_refine_validation_errors():
    image, _gt = _make_grid(4, 5, cell=40, seed=1)
    with pytest.raises(ValueError, match="non-empty"):
        detect_grid(np.empty((0, 0), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        detect_grid(image.astype(np.float32), detect_scale=0.5)
    with pytest.raises(ValueError, match="single-channel"):
        detect_grid(np.zeros((10, 10, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="same shape"):
        detect_grid(image, raw_gray=image[:10, :10], detect_scale=0.5)
    with pytest.raises(ValueError, match="detect_scale"):
        detect_grid(image, detect_scale=0.0)
    with pytest.raises(ValueError, match="detect_scale"):
        detect_grid(image, detect_scale=1.5)
    with pytest.raises(ValueError, match="cell_px"):
        detect_grid(image, detect_scale=0.5, cell_px=0)
    with pytest.raises(ValueError, match="min_grid_size"):
        detect_grid(image, detect_scale=0.5, min_grid_size=1)
    with pytest.raises(ValueError, match="max_grid_size"):
        detect_grid(image, detect_scale=0.5, min_grid_size=5, max_grid_size=4)
    with pytest.raises(ValueError, match="non-empty"):
        refine_corners(np.empty((0, 0), dtype=np.uint8), np.zeros((4, 2)))


# ---------------------------------------------------------------------- overlay
def test_draw_grid_overlay_returns_copy_and_handles_missing_grid():
    image, _gt = _make_grid(4, 5, cell=50, seed=2)
    result = detect_grid(image, raw_gray=image, detect_scale=0.5)
    assert result.found
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    before = bgr.copy()
    overlay = draw_grid_overlay(bgr, result, thickness=2)
    np.testing.assert_array_equal(bgr, before)  # input untouched
    assert overlay.shape == bgr.shape
    assert not np.array_equal(overlay, before)  # grid drawn

    gray_overlay = draw_grid_overlay(image, result)
    assert gray_overlay.ndim == 3 and gray_overlay.shape == (*image.shape, 3)

    missing = GridDetection(found=False, reason="no_grid")
    unchanged = draw_grid_overlay(bgr, missing)
    np.testing.assert_array_equal(unchanged, before)


@pytest.mark.parametrize("rows,cols", [(4, 5), (9, 6), (4, 12), (15, 5)])
def test_detect_grid_infers_nonsquare_and_rectangular_sizes(rows: int, cols: int):
    image, gt = _make_grid(rows, cols, cell=56, seed=rows * 31 + cols)
    result = detect_grid(image, raw_gray=image, detect_scale=0.5, cell_px=32)
    assert result.found is True
    assert (result.rows, result.cols) == (rows, cols)
    assert result.rectified_size == (cols * 32, rows * 32)
    assert result.warped is not None and result.warped.shape == (rows * 32, cols * 32)
    mean_err, _max_err = _cyclic_corner_error(result.corners, gt)
    assert mean_err < 2.0
