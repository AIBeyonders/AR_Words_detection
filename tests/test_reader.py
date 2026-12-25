"""Tests for T3 letter reader: cell segmentation, normalization, templates, rotations."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.grid import detect_grid
from ar_wordsearch.preprocess import preprocess_frame
from ar_wordsearch.reader import (
    VALID_ROTATIONS_DEG,
    Glyph,
    LetterCandidate,
    LetterCell,
    LetterGrid,
    extract_cell_glyph,
    read_all_orientations,
    read_letter_grid,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_1 = REPO_ROOT / "Examples" / "example_1.png"

EXAMPLE_1_GT = (
    "ELSBKQGBCN",
    "NGCHCERNBS",
    "DHDUUSRBSS",
    "MBHEBRMNEJ",
    "CAMERAROEN",
    "PERDTESIJL",
    "IRVRTFDSSS",
    "XUILGLDIRW",
    "EXICSBTVGP",
    "LFVRRENROC",
)


def _render_cell(letter: str, cell: int = 64, scale: float = 1.2) -> np.ndarray:
    image = np.full((cell, cell), 255, dtype=np.uint8)
    if letter:
        (tw, th), _base = cv2.getTextSize(letter, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.putText(
            image,
            letter,
            ((cell - tw) // 2, (cell + th) // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            0,
            2,
            cv2.LINE_AA,
        )
    return image


def _render_grid(rows: list[str], cell: int = 64) -> np.ndarray:
    height = len(rows) * cell
    width = len(rows[0]) * cell
    image = np.full((height, width), 255, dtype=np.uint8)
    for r, line in enumerate(rows):
        for c, letter in enumerate(line):
            image[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell] = _render_cell(
                letter, cell
            )
    return image


# ------------------------------------------------------------------ glyph crop
def test_extract_cell_glyph_segments_letter_and_features():
    glyph = extract_cell_glyph(_render_cell("O"))
    assert glyph is not None
    assert isinstance(glyph, Glyph)
    assert glyph.bitmap.shape == (28, 28)
    assert glyph.component_area > 100
    assert glyph.features.holes == 1
    assert 0.4 < glyph.features.aspect < 1.1
    assert 0.05 < glyph.features.ink_ratio < 0.6


def test_extract_cell_glyph_rejects_blank_low_contrast_speck_and_frame_bleed():
    assert extract_cell_glyph(_render_cell("")) is None

    # Low contrast / flat noise.
    rng = np.random.default_rng(0)
    low = np.clip(128 + rng.normal(0, 1.5, (64, 64)), 0, 255).astype(np.uint8)
    assert extract_cell_glyph(low) is None

    # Tiny isolated speck is below minimum component area.
    speck = np.full((64, 64), 255, dtype=np.uint8)
    speck[30:32, 30:32] = 0
    assert extract_cell_glyph(speck) is None

    # Empty grid frame remnant touching the cell edge leaves no interior letter.
    frame_only = np.full((64, 64), 255, dtype=np.uint8)
    cv2.rectangle(frame_only, (0, 0), (63, 63), 0, 4)
    assert extract_cell_glyph(frame_only) is None

    # Border bleed + a real interior letter: the border component is rejected and
    # the dominant interior component is returned (holes of O preserved).
    bleed = np.full((64, 64), 255, dtype=np.uint8)
    cv2.rectangle(bleed, (0, 0), (63, 7), 0, -1)
    cv2.rectangle(bleed, (0, 0), (7, 63), 0, -1)
    cv2.putText(
        bleed, "O", (18, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2, cv2.LINE_AA
    )
    glyph = extract_cell_glyph(bleed)
    assert glyph is not None
    assert glyph.features.holes == 1


def test_extract_cell_glyph_validation():
    with pytest.raises(ValueError, match="non-empty"):
        extract_cell_glyph(np.zeros((0, 0), dtype=np.uint8))
    with pytest.raises(ValueError, match="2-D"):
        extract_cell_glyph(np.zeros((4, 4, 3), dtype=np.uint8))


# ------------------------------------------------------------------ grid reader
def test_read_letter_grid_returns_letter_confidence_and_top3():
    grid = _render_grid(["CAT", "DOG"])
    result = read_letter_grid(grid, rows=2, cols=3, cell_px=64)
    assert isinstance(result, LetterGrid)
    assert result.rows == 2 and result.cols == 3
    assert result.letter_rows == ["CAT", "DOG"]
    assert result.rotation_deg == 0
    assert result.confidence_map.shape == (2, 3)
    assert result.status_label == "LETTERS 2x3"
    for row in range(2):
        for col in range(3):
            cell = result.cell(row, col)
            assert isinstance(cell, LetterCell)
            assert (cell.row, cell.col) == (row, col)
            assert cell.letter == result.letters[row][col]
            assert 0.0 <= cell.confidence <= 1.0
            assert len(cell.candidates) == 3
            assert cell.top3 == cell.candidates
            scores = [candidate.score for candidate in cell.candidates]
            assert scores == sorted(scores, reverse=True)
            assert cell.candidates[0].letter == cell.letter
            assert cell.candidates[0].score == pytest.approx(cell.confidence)
            assert all(isinstance(c, LetterCandidate) for c in cell.candidates)
    payload = result.to_dict()
    assert payload["rows"] == 2 and payload["cols"] == 3
    assert payload["letters"] == ["CAT", "DOG"]
    assert len(payload["cells"]) == 6
    assert result.to_dict(include_candidates=False).get("cells") is None


def test_read_letter_grid_handles_blank_cell_as_unknown():
    left = _render_cell("A")
    right = _render_cell("")
    image = np.hstack([left, right])
    result = read_letter_grid(image, rows=1, cols=2, cell_px=64)
    assert result.letter_rows == ["A?"]
    unknown = result.cell(0, 1)
    assert unknown.letter == "?"
    assert unknown.confidence == 0.0
    assert unknown.candidates == ()


def test_read_letter_grid_validation_and_bounds():
    with pytest.raises(ValueError, match="rotation_deg"):
        read_letter_grid(np.zeros((64, 64), dtype=np.uint8), rows=1, cols=1, rotation_deg=45)
    with pytest.raises(ValueError, match="smaller than"):
        read_letter_grid(np.zeros((64, 64), dtype=np.uint8), rows=2, cols=2, cell_px=64)
    with pytest.raises(ValueError, match="rows/cols"):
        read_letter_grid(np.zeros((64, 64), dtype=np.uint8), rows=0, cols=1)
    with pytest.raises(ValueError, match="out of range"):
        LetterGrid(rows=1, cols=1, cells=(LetterCell(0, 0, "A", 0.9),)).cell(1, 0)
    with pytest.raises(ValueError, match="Expected 4 cells"):
        LetterGrid(rows=2, cols=2, cells=(LetterCell(0, 0, "A", 0.9),))
    with pytest.raises(ValueError, match="rotation_deg"):
        LetterGrid(rows=1, cols=1, cells=(LetterCell(0, 0, "A", 0.9),), rotation_deg=12)


# --------------------------------------------------------------- orientations
def test_rotation_90_recovers_clockwise_rotated_grid_and_mapping():
    original_rows = ["CAT", "DOG"]
    image = _render_grid(original_rows)
    rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    # The layout is rotated with the image: cell (r', c') = orig[rows-1-c'][r'].
    result = read_letter_grid(rotated, rows=3, cols=2, cell_px=64, rotation_deg=90)
    assert result.letter_rows == ["DC", "OA", "GT"]
    assert result.rotation_deg == 90

    rotations = read_all_orientations(rotated, rows=3, cols=2, cell_px=64)
    assert tuple(grid.rotation_deg for grid in rotations) == VALID_ROTATIONS_DEG
    by_rotation = {grid.rotation_deg: grid for grid in rotations}
    assert by_rotation[90].letter_rows == ["DC", "OA", "GT"]
    for grid in rotations:
        assert grid.rows == 3 and grid.cols == 2
        assert len(grid.cells) == 6


def test_reader_reads_example_1_grid_without_errors():
    image = cv2.imread(str(EXAMPLE_1))
    assert image is not None
    packet = preprocess_frame(image, index=0, detect_scale=0.5)
    detection = detect_grid(
        packet.gray,
        raw_gray=packet.raw_gray,
        detect_input=packet.detect_input,
        detect_scale=packet.detect_scale,
        cell_px=64,
    )
    assert detection.found and (detection.rows, detection.cols) == (10, 10)
    result = read_letter_grid(
        detection.warped,
        rows=detection.rows,
        cols=detection.cols,
        cell_px=detection.cell_px,
    )
    assert result.letter_rows == list(EXAMPLE_1_GT)
