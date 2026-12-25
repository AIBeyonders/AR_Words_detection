"""Tests for T3 word search: 8 directions, duplicates, tolerance, orientation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.reader import LetterCandidate, LetterCell, LetterGrid, read_all_orientations
from ar_wordsearch.search import (
    DEFAULT_LOW_CONFIDENCE,
    DIRECTIONS,
    DIRECTION_NAMES,
    LetterSubstitution,
    OrientationDecision,
    OrientationTrial,
    SearchResult,
    WordLocation,
    choose_orientation,
    exact_search,
    find_exact_occurrences,
    load_words,
    parse_words,
    search_with_orientation,
    search_words,
    tolerant_search,
)


# ------------------------------------------------------------------ helpers
def _cell(
    row: int,
    col: int,
    letter: str,
    confidence: float = 0.9,
    candidates: tuple[tuple[str, float], ...] | None = None,
) -> LetterCell:
    if candidates is None:
        fallback = [
            (letter, confidence),
            ("X", confidence * 0.5),
            ("Z", confidence * 0.4),
        ]
        candidates = tuple(fallback)
    return LetterCell(
        row=row,
        col=col,
        letter=letter,
        confidence=confidence,
        candidates=tuple(LetterCandidate(letter=ch, score=score) for ch, score in candidates),
    )


def _grid(
    rows: list[str],
    *,
    confidence: float = 0.9,
    rotation_deg: int = 0,
    overrides: dict[tuple[int, int], LetterCell] | None = None,
) -> LetterGrid:
    height, width = len(rows), len(rows[0])
    cells: list[LetterCell] = []
    for r in range(height):
        for c in range(width):
            if overrides and (r, c) in overrides:
                cells.append(overrides[(r, c)])
            else:
                cells.append(_cell(r, c, rows[r][c], confidence))
    return LetterGrid(
        rows=height,
        cols=width,
        cells=tuple(cells),
        rotation_deg=rotation_deg,
    )


def _grid_with(
    rows: list[str],
    *,
    letters: dict[tuple[int, int], str] | None = None,
    confidences: dict[tuple[int, int], float] | None = None,
    candidates: dict[tuple[int, int], tuple[tuple[str, float], ...]] | None = None,
    rotation_deg: int = 0,
) -> LetterGrid:
    height, width = len(rows), len(rows[0])
    cells: list[LetterCell] = []
    for r in range(height):
        for c in range(width):
            letter = (letters or {}).get((r, c), rows[r][c])
            confidence = (confidences or {}).get((r, c), 0.9)
            cand = (candidates or {}).get((r, c))
            cells.append(_cell(r, c, letter, confidence, cand))
    return LetterGrid(
        rows=height,
        cols=width,
        cells=tuple(cells),
        rotation_deg=rotation_deg,
    )


def _render_letter_grid(rows: list[str], cell: int = 64) -> np.ndarray:
    image = np.full((len(rows) * cell, len(rows[0]) * cell), 255, dtype=np.uint8)
    for r, line in enumerate(rows):
        for c, letter in enumerate(line):
            (tw, th), _base = cv2.getTextSize(letter, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)
            cv2.putText(
                image,
                letter,
                (c * cell + (cell - tw) // 2, r * cell + (cell + th) // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                0,
                2,
                cv2.LINE_AA,
            )
    return image


# ------------------------------------------------------------------ word list
def test_parse_words_and_load_words(tmp_path: Path):
    words = parse_words([" CAMERA ", "pixel", "", "# comment", "KERNEL\r\n", "camera"])
    assert words == ["CAMERA", "PIXEL", "KERNEL", "CAMERA"]
    path = tmp_path / "words.txt"
    path.write_text("CAMERA\n# ignore\nPIXEL\nCAMERA\n", encoding="utf-8")
    assert load_words(path) == ["CAMERA", "PIXEL", "CAMERA"]
    with pytest.raises(ValueError, match="A-Z"):
        parse_words(["CAM-ERA"])
    with pytest.raises(ValueError, match="A-Z"):
        parse_words(["CAFÉ"])
    with pytest.raises(OSError, match="Could not read words file"):
        load_words(tmp_path / "missing.txt")


# --------------------------------------------------------------- exact search
@pytest.mark.parametrize(
    ("index", "start"),
    [
        (0, (1, 0)),  # E
        (1, (0, 0)),  # SE
        (2, (0, 2)),  # S
        (3, (0, 3)),  # SW
        (4, (1, 3)),  # W
        (5, (3, 3)),  # NW
        (6, (3, 2)),  # N
        (7, (3, 0)),  # NE
    ],
)
def test_exact_search_finds_all_eight_directions(index: int, start: tuple[int, int]):
    word = "STAR"
    dr, dc = DIRECTIONS[index]
    rows = [["A"] * 4 for _ in range(4)]
    for i, ch in enumerate(word):
        r, c = start[0] + dr * i, start[1] + dc * i
        assert 0 <= r < 4 and 0 <= c < 4
        rows[r][c] = ch
    grid = ["".join(row) for row in rows]

    location = exact_search(grid, word)
    assert location.found is True
    assert location.status == "found"
    assert location.doubt is False
    assert location.start == start
    assert location.direction == (dr, dc)
    assert location.direction_name == DIRECTION_NAMES[index]
    assert location.direction_index == index
    assert location.cells == tuple(
        (start[0] + dr * i, start[1] + dc * i) for i in range(len(word))
    )
    assert location.word == word
    payload = location.to_dict()
    assert payload["direction"] == [dr, dc]
    assert payload["direction_name"] == DIRECTION_NAMES[index]
    assert payload["status"] == "found"


def test_exact_search_not_found_and_validation():
    grid = ["ABCDE", "FGHIJ", "KLMNO"]
    missing = exact_search(grid, "ZZZZ")
    assert missing.found is False
    assert missing.start is None and missing.direction is None and missing.cells == ()
    assert missing.direction_name is None and missing.direction_index is None
    assert missing.status == "not found"
    assert missing.to_dict()["found"] is False
    with pytest.raises(ValueError, match="non-empty"):
        exact_search(grid, "   ")
    with pytest.raises(ValueError, match="A-Z"):
        exact_search(grid, "A1")
    with pytest.raises(ValueError, match="same length"):
        exact_search(["ABC", "DE"], "AB")
    with pytest.raises(TypeError, match="LetterGrid"):
        exact_search("ABC", "AB")


def test_palindrome_repeated_word_and_occurrences():
    grid = ["RADARX", "AAAAAA", "XLEVEL"]
    occurrences = find_exact_occurrences(grid, "RADAR")
    assert len(occurrences) == 1  # opposite-direction palindrome is the same cells
    assert occurrences[0].start == (0, 0)
    assert occurrences[0].direction_name == "E"
    assert exact_search(grid, "RADAR").start == (0, 0)

    # Every overlapping horizontal AAA placement is reported once; the
    # reverse direction covers the same cells and is deduplicated.
    aaa = find_exact_occurrences(["AAAAAA"], "AAA")
    assert len(aaa) == 4
    assert {(item.start, item.direction_name) for item in aaa} == {
        ((0, 0), "E"),
        ((0, 1), "E"),
        ((0, 2), "E"),
        ((0, 3), "E"),
    }

    palindrome_row = find_exact_occurrences(["ABABA"], "ABA")
    assert {(item.start, item.direction_name) for item in palindrome_row} == {
        ((0, 0), "E"),
        ((0, 2), "E"),
    }

    single = find_exact_occurrences(["AAB", "BAA"], "A")
    assert len(single) == 4
    assert all(len(item.cells) == 1 for item in single)


def test_intersecting_words_and_duplicate_list_entries():
    grid = ["CAT", "ARE", "TEN"]
    result = search_words(grid, ["CAT", "ARE", "TEN"], tolerant=True)
    assert isinstance(result, SearchResult)
    assert result.total_words == 3
    assert result.found_count == 3
    assert result.exact_found_count == 3
    by_word = {item.word: item for item in result.words}
    assert by_word["CAT"].cells == ((0, 0), (0, 1), (0, 2))
    assert by_word["ARE"].cells == ((0, 1), (1, 1), (2, 1))
    assert set(by_word["CAT"].cells) & set(by_word["ARE"].cells) == {(0, 1)}
    # TEN occurs both vertically and horizontally; exact_search reports the
    # first occurrence and find_exact_occurrences reports both.
    assert by_word["TEN"].cells in (
        ((0, 2), (1, 2), (2, 2)),
        ((2, 0), (2, 1), (2, 2)),
    )
    ten_cells = {item.cells for item in find_exact_occurrences(grid, "TEN")}
    assert ten_cells == {
        ((0, 2), (1, 2), (2, 2)),
        ((2, 0), (2, 1), (2, 2)),
    }

    duplicated = search_words(grid, ["CAT", "cat", "MISSING", "CAT"])
    assert [item.word for item in duplicated.words] == ["CAT", "MISSING"]
    cat = duplicated.word("CAT")
    assert cat is not None and cat.found and cat.duplicate_count == 3
    missing = duplicated.word("MISSING")
    assert missing is not None and not missing.found and missing.duplicate_count == 1
    assert duplicated.found_count == 1
    assert duplicated.not_found_count == 1
    assert duplicated.to_dict()["total_words"] == 2


# ------------------------------------------------------------- tolerant search
def _tolerant_grid() -> LetterGrid:
    # CAT at row 0; middle cell low confidence read as V with A as rank-2.
    return _grid_with(
        ["CAT"],
        letters={(0, 1): "V"},
        confidences={(0, 0): 0.95, (0, 1): 0.55, (0, 2): 0.92},
        candidates={
            (0, 0): (("C", 0.95), ("G", 0.4), ("O", 0.3)),
            (0, 1): (("V", 0.55), ("A", 0.50), ("X", 0.3)),
            (0, 2): (("T", 0.92), ("I", 0.4), ("Y", 0.3)),
        },
    )


def test_tolerant_search_one_substitution_marks_doubt():
    grid = _tolerant_grid()
    assert exact_search(grid, "CAT").found is False
    location = tolerant_search(grid, "CAT")
    assert location.found is True
    assert location.doubt is True
    assert location.status == "found with doubt"
    assert location.start == (0, 0)
    assert location.direction == (0, 1)
    assert location.cells == ((0, 0), (0, 1), (0, 2))
    assert len(location.substitutions) == 1
    sub = location.substitutions[0]
    assert isinstance(sub, LetterSubstitution)
    assert (sub.row, sub.col) == (0, 1)
    assert sub.read_letter == "V" and sub.chosen_letter == "A"
    assert sub.candidate_rank == 2
    assert sub.confidence == pytest.approx(0.55)
    assert sub.candidate_score == pytest.approx(0.50)
    payload = location.to_dict()
    assert payload["status"] == "found with doubt" and payload["doubt"] is True
    assert payload["substitutions"][0]["candidate_rank"] == 2
    assert location.status == "found with doubt"


def test_exact_match_is_preferred_over_tolerant_and_max_zero_disables():
    grid = _grid(["CAT", "DOG"])
    location = tolerant_search(grid, "CAT")
    assert location.found and not location.doubt and location.substitutions == ()
    missing = tolerant_search(_tolerant_grid(), "CAT", max_substitutions=0)
    assert missing.found is False


def test_tolerant_search_two_substitutions_and_limit():
    grid = _grid_with(
        ["CAT"],
        letters={(0, 0): "G", (0, 1): "V"},
        confidences={(0, 0): 0.50, (0, 1): 0.55, (0, 2): 0.92},
        candidates={
            (0, 0): (("G", 0.50), ("C", 0.46), ("O", 0.3)),
            (0, 1): (("V", 0.55), ("A", 0.50), ("X", 0.3)),
            (0, 2): (("T", 0.92), ("I", 0.4), ("Y", 0.3)),
        },
    )
    assert exact_search(grid, "CAT").found is False
    two = tolerant_search(grid, "CAT")
    assert two.found and two.doubt
    assert {(s.chosen_letter, s.candidate_rank) for s in two.substitutions} == {
        ("C", 2),
        ("A", 2),
    }
    assert len(two.substitutions) == 2

    # Three low-confidence mismatches exceed the default limit of two.
    three = _grid_with(
        ["CAT"],
        letters={(0, 0): "G", (0, 1): "V", (0, 2): "I"},
        confidences={(0, 0): 0.5, (0, 1): 0.55, (0, 2): 0.5},
        candidates={
            (0, 0): (("G", 0.5), ("C", 0.46), ("O", 0.3)),
            (0, 1): (("V", 0.55), ("A", 0.50), ("X", 0.3)),
            (0, 2): (("I", 0.5), ("T", 0.46), ("Y", 0.3)),
        },
    )
    assert tolerant_search(three, "CAT").found is False
    with pytest.raises(ValueError, match="max_substitutions"):
        tolerant_search(three, "CAT", max_substitutions=-1)
    with pytest.raises(ValueError, match="min_candidate_ratio"):
        tolerant_search(three, "CAT", min_candidate_ratio=0.0)
    with pytest.raises(TypeError, match="LetterGrid"):
        tolerant_search("CAT", "CAT")  # type: ignore[arg-type]


def test_tolerant_search_strict_gates_never_false_claim_absent_word():
    # High confidence mismatch must not be "repaired" by a candidate.
    high_conf = _grid_with(
        ["CAT"],
        letters={(0, 1): "V"},
        confidences={(0, 1): 0.95},
        candidates={(0, 1): (("V", 0.95), ("A", 0.90), ("X", 0.3))},
    )
    assert exact_search(high_conf, "CAT").found is False
    assert tolerant_search(high_conf, "CAT").found is False

    # Low confidence but candidate score far below the top-1 ratio.
    weak_candidate = _grid_with(
        ["CAT"],
        letters={(0, 1): "V"},
        confidences={(0, 1): 0.55},
        candidates={(0, 1): (("V", 0.55), ("A", 0.30), ("X", 0.2))},
    )
    assert tolerant_search(weak_candidate, "CAT", min_candidate_ratio=0.8).found is False

    # Low confidence and no supported candidate for the required letter.
    unsupported = _grid_with(
        ["CAT"],
        letters={(0, 1): "V"},
        confidences={(0, 1): 0.40},
        candidates={(0, 1): (("V", 0.40), ("X", 0.38), ("Z", 0.33))},
    )
    assert tolerant_search(unsupported, "CAT").found is False
    # Unknown cells have no candidates at all.
    unknown = _grid(["C?T"], confidence=0.2, overrides={(0, 1): LetterCell(0, 1, "?", 0.0, ())})
    assert tolerant_search(unknown, "CAT").found is False


def test_search_words_switches_between_exact_and_tolerant():
    grid = _tolerant_grid()
    strict = search_words(grid, ["CAT", "DOG"], tolerant=False)
    assert strict.tolerant_enabled is False
    assert strict.word("CAT").found is False  # type: ignore[union-attr]
    assert strict.found_count == 0

    tolerant = search_words(grid, ["CAT", "DOG"], tolerant=True)
    assert tolerant.tolerant_enabled is True
    cat = tolerant.word("CAT")
    assert cat is not None and cat.found and cat.doubt
    assert tolerant.found_count == 1
    assert tolerant.exact_found_count == 0
    assert tolerant.doubtful_count == 1
    assert tolerant.doubtful_words == (cat,)
    assert tolerant.not_found_words[0].word == "DOG"
    payload = tolerant.to_dict(include_words=False, include_trials=False)
    assert payload["found_count"] == 1 and payload["doubtful_count"] == 1
    assert "words" not in payload and "orientation_trials" not in payload


# ----------------------------------------------------------------- orientation
def test_choose_orientation_prefers_more_words_over_confidence():
    low_conf_words = _grid(["CATX", "DOGX"], confidence=0.30, rotation_deg=0)
    high_conf_noise = _grid(["ZZZZ", "ZZZZ"], confidence=0.99, rotation_deg=90)
    medium_conf_one = _grid(["CATX", "ZZZZ"], confidence=0.80, rotation_deg=180)
    decision = choose_orientation(
        [low_conf_words, high_conf_noise, medium_conf_one], ["CAT", "DOG"]
    )
    assert isinstance(decision, OrientationDecision)
    assert decision.rotation_deg == 0
    assert decision.found_count == 2
    assert decision.grid is low_conf_words
    assert tuple(trial.rotation_deg for trial in decision.trials) == (0, 90, 180)
    assert [trial.found_count for trial in decision.trials] == [2, 0, 1]
    assert decision.trials[1].mean_confidence > decision.trials[0].mean_confidence
    assert isinstance(decision.trials[0], OrientationTrial)
    payload = decision.to_dict()
    assert payload["rotation_deg"] == 0 and payload["found_count"] == 2
    assert len(payload["trials"]) == 3


def test_choose_orientation_tie_uses_confidence_then_input_order():
    conf_low = _grid(["CATX"], confidence=0.60, rotation_deg=0)
    conf_high = _grid(["CATX"], confidence=0.85, rotation_deg=90)
    decision = choose_orientation([conf_low, conf_high], ["CAT"])
    assert decision.rotation_deg == 90  # same found_count -> higher confidence
    assert decision.trials[1].found_confidence_sum > decision.trials[0].found_confidence_sum

    tied_a = _grid(["CATX"], confidence=0.70, rotation_deg=0)
    tied_b = _grid(["CATX"], confidence=0.70, rotation_deg=180)
    tie = choose_orientation([tied_a, tied_b], ["CAT"])
    assert tie.rotation_deg == 0 and tie.grid is tied_a

    zero_a = _grid(["ZZZ"], confidence=0.40, rotation_deg=0)
    zero_b = _grid(["ZZZ"], confidence=0.80, rotation_deg=270)
    zero = choose_orientation([zero_a, zero_b], ["CAT"])
    assert zero.rotation_deg == 270  # no words anywhere -> mean confidence tie-break


def test_search_with_orientation_preserves_duplicates_and_uses_winner():
    grids = (
        _grid(["CATX", "ZZZZ"], confidence=0.4, rotation_deg=0),
        _grid(["CATX", "ZZZZ"], confidence=0.8, rotation_deg=90),
        _grid(["ZZZZ", "ZZZZ"], confidence=0.9, rotation_deg=180),
        _grid(["ZZZZ", "ZZZZ"], confidence=0.9, rotation_deg=270),
    )
    result = search_with_orientation(grids, ["CAT", "cat", "DOG"], tolerant=False)
    assert result.orientation_deg == 90
    assert result.found_count == 1
    assert result.tolerant_enabled is False
    cat = result.word("CAT")
    assert cat is not None and cat.found and cat.duplicate_count == 2
    assert len(result.words) == 2
    with pytest.raises(ValueError, match="at least one"):
        choose_orientation([], ["CAT"])
    with pytest.raises(ValueError, match="at least one"):
        search_with_orientation([], ["CAT"])


def test_orientation_choice_on_clockwise_rotated_grid_image():
    original = _render_letter_grid(["CAT", "DOG"])
    rotated = cv2.rotate(original, cv2.ROTATE_90_CLOCKWISE)
    grids = read_all_orientations(rotated, rows=3, cols=2, cell_px=64)
    result = search_with_orientation(grids, ["CAT", "DOG"], tolerant=True)
    assert result.orientation_deg == 90
    assert result.found_count == 2
    assert {trial.rotation_deg: trial.found_count for trial in result.trials} == {
        0: 0,
        90: 2,
        180: 0,
        270: 0,
    }
    # Rectified-grid coordinates are preserved; CAT is a vertical word after the
    # layout rotation, but still searched in all 8 directions.
    cat = result.word("CAT")
    assert cat is not None and cat.found
    assert cat.direction_name == "S"
    assert cat.cells == ((0, 1), (1, 1), (2, 1))
