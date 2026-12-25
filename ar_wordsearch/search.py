"""T3 word-search engine: 8-direction exact search, tolerant search, orientation.

Everything here is classical and deterministic: no ML/OCR, only the letter grid
produced by :mod:`ar_wordsearch.reader`.

Search directions
-----------------
The eight grid directions are compass-ordered starting at East and turning
clockwise: ``E, SE, S, SW, W, NW, N, NE``.  Words may be placed forwards or
backwards because all eight directions are searched.

Repeated words, intersections and palindromes
---------------------------------------------
* **Repeated word in the word list**: :func:`load_words` preserves duplicates;
  :func:`search_words` searches each unique word once and records how many
  times it appeared in ``WordLocation.duplicate_count`` (so the same word is
  never reported twice with conflicting locations).
* **Repeated word in the grid**: :func:`find_exact_occurrences` returns every
  occurrence (start cell, direction and cell list).  :func:`exact_search`
  reports the first occurrence in row-major start-cell / compass direction
  order.
* **Intersecting words**: each word is searched independently; shared cells
  between different words are allowed and preserved.
* **Palindromes** (and 1-letter words): an occurrence read in the opposite
  direction over the same cells is the same physical placement.  Occurrences
  are de-duplicated by their cell set, so a palindrome is reported once (not
  twice with reversed start/direction).

Tolerant search
---------------
If the exact search fails for a word, :func:`tolerant_search` retries all
placements allowing one or two mismatches.  A mismatch can only be repaired
when:

1. the cell is **low confidence** (``cell.confidence < low_confidence``),
2. the required word letter is one of the cell's **next top-3 candidates**
   (rank 2 or 3; the rank-1 letter is already the recognised letter),
3. the candidate score is close enough to the top-1 score
   (``candidate.score >= min_candidate_ratio * top_confidence``), and
4. at most ``max_substitutions`` (default 2) cells differ.

The repaired match is returned with ``doubt=True`` and a
:class:`LetterSubstitution` record per changed cell, so consumers can display
"found with doubt".  Absent words are reported as ``found=False``.  The strict
gates are intentional: tolerant search must never invent a word that is not
supported by the reader's candidates.

Orientation
-----------
:func:`choose_orientation` evaluates four candidate :class:`LetterGrid`s
(rectified grid rotations 0/90/180/270 from
:func:`ar_wordsearch.reader.read_all_orientations`) by running the exact
search for the requested words on each.  The winner is selected by the
**number of words found**, not by letter confidence alone; confidence and
rotation order are only tie-breakers when word counts are equal.  All results
stay in the rectified grid coordinate frame so they can be projected back with
the T2 inverse homography in later stages.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .reader import LetterCell, LetterGrid

# Compass order: East, then clockwise (screen coordinates: row grows down).
DIRECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1),    # E
    (1, 1),    # SE
    (1, 0),    # S
    (1, -1),   # SW
    (0, -1),   # W
    (-1, -1),  # NW
    (-1, 0),   # N
    (-1, 1),   # NE
)
DIRECTION_NAMES: tuple[str, ...] = ("E", "SE", "S", "SW", "W", "NW", "N", "NE")

# Defaults for tolerant search.  Reader scores are normally 0.55-0.95; misread
# look-alikes such as Y/V land around 0.62-0.68 with the true letter as rank 2
# or 3 candidate.  Thresholds are exposed as parameters for experiments/tests.
DEFAULT_LOW_CONFIDENCE = 0.64
DEFAULT_MAX_SUBSTITUTIONS = 2
DEFAULT_MIN_CANDIDATE_RATIO = 0.80


@dataclass(frozen=True)
class LetterSubstitution:
    """One tolerant-search cell substitution backed by a reader candidate."""

    row: int
    col: int
    read_letter: str
    chosen_letter: str
    candidate_rank: int
    confidence: float
    candidate_score: float

    def to_dict(self) -> dict[str, object]:
        return {
            "row": self.row,
            "col": self.col,
            "read_letter": self.read_letter,
            "chosen_letter": self.chosen_letter,
            "candidate_rank": self.candidate_rank,
            "confidence": float(self.confidence),
            "candidate_score": float(self.candidate_score),
        }


@dataclass(frozen=True)
class WordLocation:
    """Search result for one word."""

    word: str
    found: bool
    start: tuple[int, int] | None = None
    direction: tuple[int, int] | None = None
    cells: tuple[tuple[int, int], ...] = ()
    doubt: bool = False
    substitutions: tuple[LetterSubstitution, ...] = ()
    duplicate_count: int = 1

    @property
    def direction_index(self) -> int | None:
        if self.direction is None:
            return None
        try:
            return DIRECTIONS.index(self.direction)
        except ValueError:
            return None

    @property
    def direction_name(self) -> str | None:
        index = self.direction_index
        return None if index is None else DIRECTION_NAMES[index]

    @property
    def status(self) -> str:
        if not self.found:
            return "not found"
        return "found with doubt" if self.doubt else "found"

    def to_dict(self) -> dict[str, object]:
        return {
            "word": self.word,
            "found": self.found,
            "status": self.status,
            "doubt": self.doubt,
            "start": None if self.start is None else [self.start[0], self.start[1]],
            "direction": None if self.direction is None else [self.direction[0], self.direction[1]],
            "direction_name": self.direction_name,
            "cells": [[r, c] for r, c in self.cells],
            "substitutions": [sub.to_dict() for sub in self.substitutions],
            "duplicate_count": self.duplicate_count,
        }


@dataclass(frozen=True)
class OrientationTrial:
    """Exact-search outcome for one candidate grid rotation."""

    rotation_deg: int
    found_count: int
    found_words: tuple[str, ...]
    mean_confidence: float
    found_confidence_sum: float = 0.0
    words: tuple[WordLocation, ...] = field(default_factory=tuple, repr=False)

    def to_dict(self, *, include_words: bool = False) -> dict[str, object]:
        payload: dict[str, object] = {
            "rotation_deg": self.rotation_deg,
            "found_count": self.found_count,
            "found_words": list(self.found_words),
            "mean_confidence": float(self.mean_confidence),
            "found_confidence_sum": float(self.found_confidence_sum),
        }
        if include_words:
            payload["words"] = [item.to_dict() for item in self.words]
        return payload


@dataclass(frozen=True)
class OrientationDecision:
    """Selected orientation grid and the trials that justified the choice."""

    rotation_deg: int
    grid: LetterGrid
    found_count: int
    trials: tuple[OrientationTrial, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "rotation_deg": self.rotation_deg,
            "found_count": self.found_count,
            "trials": [trial.to_dict() for trial in self.trials],
        }


@dataclass(frozen=True)
class SearchResult:
    """Search results for a word list on one oriented letter grid."""

    words: tuple[WordLocation, ...]
    orientation_deg: int = 0
    trials: tuple[OrientationTrial, ...] = ()
    tolerant_enabled: bool = True

    @property
    def total_words(self) -> int:
        return len(self.words)

    @property
    def found_words(self) -> tuple[WordLocation, ...]:
        return tuple(item for item in self.words if item.found)

    @property
    def not_found_words(self) -> tuple[WordLocation, ...]:
        return tuple(item for item in self.words if not item.found)

    @property
    def doubtful_words(self) -> tuple[WordLocation, ...]:
        return tuple(item for item in self.words if item.found and item.doubt)

    @property
    def found_count(self) -> int:
        return sum(1 for item in self.words if item.found)

    @property
    def exact_found_count(self) -> int:
        return sum(1 for item in self.words if item.found and not item.doubt)

    @property
    def doubtful_count(self) -> int:
        return sum(1 for item in self.words if item.found and item.doubt)

    @property
    def not_found_count(self) -> int:
        return sum(1 for item in self.words if not item.found)

    def word(self, word: str) -> WordLocation | None:
        target = word.strip().upper()
        for item in self.words:
            if item.word == target:
                return item
        return None

    def to_dict(self, *, include_words: bool = True, include_trials: bool = True) -> dict[str, object]:
        payload: dict[str, object] = {
            "orientation_deg": self.orientation_deg,
            "tolerant_enabled": self.tolerant_enabled,
            "total_words": self.total_words,
            "found_count": self.found_count,
            "exact_found_count": self.exact_found_count,
            "doubtful_count": self.doubtful_count,
            "not_found_count": self.not_found_count,
        }
        if include_words:
            payload["words"] = [item.to_dict() for item in self.words]
        if include_trials:
            payload["orientation_trials"] = [trial.to_dict() for trial in self.trials]
        return payload


# ------------------------------------------------------------------ word list
def parse_words(lines: Iterable[str], *, source: str = "<words>") -> list[str]:
    """Parse uppercase A-Z target words from text lines.

    Blank lines and lines starting with ``#`` are ignored.  Duplicate words are
    preserved so callers can inspect the input list; search deduplicates them
    and records the multiplicity.  Non A-Z characters raise ``ValueError``.
    """
    words: list[str] = []
    for line_number, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        word = stripped.upper()
        if not word.isascii() or not word.isalpha():
            raise ValueError(
                f"{source}:{line_number}: word must contain only A-Z letters, got {raw.strip()!r}"
            )
        words.append(word)
    return words


def load_words(path: str | Path) -> list[str]:
    """Load target words from a text file (one word per line, uppercase)."""
    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise OSError(f"Could not read words file {file_path}: {exc}") from exc
    return parse_words(text.splitlines(), source=str(file_path))


# ----------------------------------------------------------------- grid views
def _grid_rows(grid: LetterGrid | Sequence[str] | Sequence[Sequence[str]]) -> tuple[str, ...]:
    """Normalise any supported grid representation into tuple of row strings."""
    if isinstance(grid, LetterGrid):
        return tuple(grid.letter_rows)
    if isinstance(grid, (str, bytes)):
        raise TypeError("grid must be a LetterGrid or a sequence of rows")
    rows: list[str] = []
    for line in grid:
        if isinstance(line, str):
            rows.append(line)
        else:
            rows.append("".join(str(ch) for ch in line))
    if not rows or not rows[0]:
        raise ValueError("grid must be non-empty")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("grid rows must all have the same length")
    return tuple(rows)


def _normalize_word(word: str) -> str:
    cleaned = str(word).strip().upper()
    if not cleaned:
        raise ValueError("word must be non-empty")
    if not cleaned.isascii() or not cleaned.isalpha():
        raise ValueError(f"word must contain only A-Z letters, got {word!r}")
    return cleaned


def _occurrences_rows(
    rows: Sequence[str],
    target: str,
) -> list[tuple[tuple[int, int], int, tuple[tuple[int, int], ...]]]:
    """Find exact placements as ``(start, direction_index, cells)``.

    Scans direction lines with direct row-string indexing (only the first
    character is checked for most candidate starts), then sorts matches in
    canonical row-major start / compass-direction order.  Palindromic
    placements over the same cell set are de-duplicated.
    """
    height = len(rows)
    width = len(rows[0])
    length = len(target)
    matches: list[tuple[tuple[int, int], int, tuple[tuple[int, int], ...]]] = []
    if length == 1:
        ch = target[0]
        for r in range(height):
            row = rows[r]
            for c in range(width):
                if row[c] == ch:
                    matches.append(((r, c), 0, ((r, c),)))
        return matches

    first = target[0]
    for dir_index, (dr, dc) in enumerate(DIRECTIONS):
        span_r = dr * (length - 1)
        span_c = dc * (length - 1)
        r_lo = max(0, -span_r)
        r_hi = min(height - 1, height - 1 - span_r)
        c_lo = max(0, -span_c)
        c_hi = min(width - 1, width - 1 - span_c)
        if r_lo > r_hi or c_lo > c_hi:
            continue
        for r in range(r_lo, r_hi + 1):
            for c in range(c_lo, c_hi + 1):
                if rows[r][c] != first:
                    continue
                rr = r + dr
                cc = c + dc
                matched = True
                for index in range(1, length):
                    if rows[rr][cc] != target[index]:
                        matched = False
                        break
                    rr += dr
                    cc += dc
                if matched:
                    cells = tuple(
                        (r + dr * index, c + dc * index) for index in range(length)
                    )
                    matches.append(((r, c), dir_index, cells))

    matches.sort(key=lambda item: (item[0], item[1]))
    if target == target[::-1]:
        seen: set[frozenset[tuple[int, int]]] = set()
        unique: list[tuple[tuple[int, int], int, tuple[tuple[int, int], ...]]] = []
        for item in matches:
            key = frozenset(item[2])
            if key in seen:
                continue
            seen.add(key)
            unique.append(item)
        return unique
    return matches


def _first_from_rows(rows: Sequence[str], target: str) -> WordLocation:
    matches = _occurrences_rows(rows, target)
    if not matches:
        return WordLocation(word=target, found=False)
    start, dir_index, cells = matches[0]
    return WordLocation(
        word=target,
        found=True,
        start=start,
        direction=DIRECTIONS[dir_index],
        cells=cells,
    )


# --------------------------------------------------------------- exact search
def find_exact_occurrences(
    grid: LetterGrid | Sequence[str] | Sequence[Sequence[str]],
    word: str,
) -> list[WordLocation]:
    """Return every exact occurrence of ``word`` in all eight directions.

    Occurrences with the same set of cells (palindromes, one-letter words or
    opposite-direction duplicates) are reported once, keeping the first found
    in row-major start-cell / compass-direction order.
    """
    target = _normalize_word(word)
    rows = _grid_rows(grid)
    return [
        WordLocation(
            word=target,
            found=True,
            start=start,
            direction=DIRECTIONS[dir_index],
            cells=cells,
        )
        for start, dir_index, cells in _occurrences_rows(rows, target)
    ]


def exact_search(
    grid: LetterGrid | Sequence[str] | Sequence[Sequence[str]],
    word: str,
) -> WordLocation:
    """Return the first exact occurrence of ``word`` or a not-found result."""
    target = _normalize_word(word)
    return _first_from_rows(_grid_rows(grid), target)


# ------------------------------------------------------------ tolerant search
def _candidate_for(cell: LetterCell, wanted: str, min_ratio: float) -> tuple[int, float] | None:
    """Return ``(1-based candidate rank, score)`` for a next candidate letter."""
    if not cell.candidates:
        return None
    top_score = float(cell.confidence)
    for index, candidate in enumerate(cell.candidates):
        if index == 0:
            continue  # rank-1 is already the recognised letter
        if candidate.letter != wanted:
            continue
        if candidate.score + 1e-9 < min_ratio * top_score:
            return None
        return index + 1, float(candidate.score)
    return None


def _tolerant_from_grid(
    grid: LetterGrid,
    rows: Sequence[str],
    target: str,
    *,
    low_confidence: float,
    max_substitutions: int,
    min_candidate_ratio: float,
    exact_first: WordLocation | None = None,
) -> WordLocation:
    if exact_first is not None and exact_first.found:
        return exact_first
    if max_substitutions == 0:
        return WordLocation(word=target, found=False)

    height = grid.rows
    width = grid.cols
    cells_flat = grid.cells
    length = len(target)
    if length > max(height, width):
        return WordLocation(word=target, found=False)
    first = target[0]
    best_key: tuple[float, float, float] | None = None
    best_order: tuple[int, int] | None = None
    best_location: WordLocation | None = None

    # The single-letter case is already fully covered by exact_search
    # (direction E); tolerant search only applies to length >= 2.
    if length == 1:
        return WordLocation(word=target, found=False)

    for dir_index, (dr, dc) in enumerate(DIRECTIONS):
        span_r = dr * (length - 1)
        span_c = dc * (length - 1)
        r_lo = max(0, -span_r)
        r_hi = min(height - 1, height - 1 - span_r)
        c_lo = max(0, -span_c)
        c_hi = min(width - 1, width - 1 - span_c)
        if r_lo > r_hi or c_lo > c_hi:
            continue
        for r in range(r_lo, r_hi + 1):
            for c in range(c_lo, c_hi + 1):
                substitutions: list[LetterSubstitution] = []
                valid = True
                score_sum = 0.0
                min_conf = 1.0
                for index in range(length):
                    rr = r + dr * index
                    cc = c + dc * index
                    cell = cells_flat[rr * width + cc]
                    wanted = target[index]
                    conf = float(cell.confidence)
                    if conf < min_conf:
                        min_conf = conf
                    if rows[rr][cc] == wanted:
                        score_sum += conf
                        continue
                    if conf >= low_confidence:
                        valid = False
                        break
                    candidate = _candidate_for(cell, wanted, min_candidate_ratio)
                    if candidate is None:
                        valid = False
                        break
                    rank, candidate_score = candidate
                    substitutions.append(
                        LetterSubstitution(
                            row=rr,
                            col=cc,
                            read_letter=cell.letter,
                            chosen_letter=wanted,
                            candidate_rank=rank,
                            confidence=conf,
                            candidate_score=candidate_score,
                        )
                    )
                    score_sum += candidate_score
                    if len(substitutions) > max_substitutions:
                        valid = False
                        break
                if not valid or not substitutions:
                    continue
                # Prefer fewer substitutions, then stronger candidate support,
                # then higher minimum cell confidence; ties keep the earliest
                # canonical placement (row-major start, then compass order).
                key = (-float(len(substitutions)), score_sum, min_conf)
                order = (r, c, dir_index)
                if (
                    best_key is None
                    or key > best_key
                    or (key == best_key and (best_order is None or order < best_order))
                ):
                    best_key = key
                    best_order = order
                    best_location = WordLocation(
                        word=target,
                        found=True,
                        start=(r, c),
                        direction=(dr, dc),
                        cells=tuple(
                            (r + dr * index, c + dc * index) for index in range(length)
                        ),
                        doubt=True,
                        substitutions=tuple(substitutions),
                    )
    return best_location if best_location is not None else WordLocation(word=target, found=False)


def tolerant_search(
    grid: LetterGrid,
    word: str,
    *,
    low_confidence: float = DEFAULT_LOW_CONFIDENCE,
    max_substitutions: int = DEFAULT_MAX_SUBSTITUTIONS,
    min_candidate_ratio: float = DEFAULT_MIN_CANDIDATE_RATIO,
) -> WordLocation:
    """Search a word exactly, then retry with up to two supported substitutions."""
    if not isinstance(grid, LetterGrid):
        raise TypeError("tolerant_search requires a LetterGrid with cell candidates")
    if max_substitutions < 0:
        raise ValueError("max_substitutions must be >= 0")
    if not (0.0 < min_candidate_ratio <= 1.0):
        raise ValueError("min_candidate_ratio must be in (0, 1]")
    target = _normalize_word(word)
    rows = tuple(grid.letter_rows)
    exact = _first_from_rows(rows, target)
    return _tolerant_from_grid(
        grid,
        rows,
        target,
        low_confidence=low_confidence,
        max_substitutions=max_substitutions,
        min_candidate_ratio=min_candidate_ratio,
        exact_first=exact,
    )


def _unique_words(words: Sequence[str] | Iterable[str]) -> list[tuple[str, int]]:
    """Return ``(word, multiplicity)`` pairs in first-occurrence order."""
    counts: dict[str, int] = {}
    order: list[str] = []
    for raw in words:
        word = _normalize_word(raw)
        if word not in counts:
            counts[word] = 0
            order.append(word)
        counts[word] += 1
    return [(word, counts[word]) for word in order]


def _with_duplicate_count(location: WordLocation, multiplicity: int) -> WordLocation:
    if multiplicity == 1:
        return location
    return WordLocation(
        word=location.word,
        found=location.found,
        start=location.start,
        direction=location.direction,
        cells=location.cells,
        doubt=location.doubt,
        substitutions=location.substitutions,
        duplicate_count=multiplicity,
    )


def search_words(
    grid: LetterGrid | Sequence[str] | Sequence[Sequence[str]],
    words: Sequence[str] | Iterable[str],
    *,
    tolerant: bool = True,
    low_confidence: float = DEFAULT_LOW_CONFIDENCE,
    max_substitutions: int = DEFAULT_MAX_SUBSTITUTIONS,
    min_candidate_ratio: float = DEFAULT_MIN_CANDIDATE_RATIO,
) -> SearchResult:
    """Search all requested words on one grid (exact then tolerant per word)."""
    if tolerant and not isinstance(grid, LetterGrid):
        tolerant = False  # raw rows have no cell candidates/confidence
    rows = _grid_rows(grid)
    letter_grid = grid if isinstance(grid, LetterGrid) else None
    results: list[WordLocation] = []
    for word, multiplicity in _unique_words(words):
        exact = _first_from_rows(rows, word)
        location = exact
        if tolerant and letter_grid is not None and not exact.found:
            location = _tolerant_from_grid(
                letter_grid,
                rows,
                word,
                low_confidence=low_confidence,
                max_substitutions=max_substitutions,
                min_candidate_ratio=min_candidate_ratio,
                exact_first=exact,
            )
        results.append(_with_duplicate_count(location, multiplicity))
    return SearchResult(
        words=tuple(results),
        tolerant_enabled=bool(tolerant),
    )


# ---------------------------------------------------------- orientation choice
def _trial_for_grid(
    grid: LetterGrid,
    rows: Sequence[str],
    unique_words: Sequence[str],
) -> OrientationTrial:
    results = tuple(_first_from_rows(rows, word) for word in unique_words)
    found = tuple(item for item in results if item.found)
    found_cells: set[tuple[int, int]] = set()
    cells_flat = grid.cells
    for item in found:
        found_cells.update(item.cells)
    width = grid.cols
    found_conf = sum(float(cells_flat[r * width + c].confidence) for r, c in found_cells)
    conf_map = np_array_confidence(grid)
    return OrientationTrial(
        rotation_deg=grid.rotation_deg,
        found_count=len(found),
        found_words=tuple(item.word for item in found),
        mean_confidence=float(conf_map.mean()) if conf_map.size else 0.0,
        found_confidence_sum=float(found_conf),
        words=results,
    )


def np_array_confidence(grid: LetterGrid):
    # Small indirection keeps search.py free from constructing arrays per word.
    return grid.confidence_map


def _orientation_key(trial: OrientationTrial) -> tuple[float, ...]:
    """Words found first; confidence only breaks ties between equal counts."""
    return (
        float(trial.found_count),
        float(trial.found_confidence_sum),
        float(trial.mean_confidence),
    )


def choose_orientation(
    grids: Sequence[LetterGrid],
    words: Sequence[str] | Iterable[str],
) -> OrientationDecision:
    """Pick the grid rotation that finds the most words in exact search.

    ``grids`` is normally the four-item tuple from
    :func:`ar_wordsearch.reader.read_all_orientations`.  The word count is the
    primary key; found-word confidence and mean glyph confidence are only
    tie-breakers.  Ties on all keys keep the earlier rotation in ``grids``
    (0 degrees first).
    """
    if not grids:
        raise ValueError("choose_orientation requires at least one LetterGrid")
    unique_words = [word for word, _count in _unique_words(words)]
    trials_list: list[OrientationTrial] = []
    for grid in grids:
        rows = tuple(grid.letter_rows)
        trials_list.append(_trial_for_grid(grid, rows, unique_words))
    trials = tuple(trials_list)
    best_index = 0
    best_key = _orientation_key(trials[0])
    for index in range(1, len(trials)):
        key = _orientation_key(trials[index])
        if key > best_key:
            best_key = key
            best_index = index
    winner = grids[best_index]
    return OrientationDecision(
        rotation_deg=winner.rotation_deg,
        grid=winner,
        found_count=trials[best_index].found_count,
        trials=trials,
    )


def search_with_orientation(
    grids: Sequence[LetterGrid],
    words: Sequence[str] | Iterable[str],
    *,
    tolerant: bool = True,
    low_confidence: float = DEFAULT_LOW_CONFIDENCE,
    max_substitutions: int = DEFAULT_MAX_SUBSTITUTIONS,
    min_candidate_ratio: float = DEFAULT_MIN_CANDIDATE_RATIO,
) -> SearchResult:
    """Choose orientation by exact word count, then search with tolerance.

    The returned :class:`SearchResult` reports the selected ``orientation_deg``
    and every orientation trial; all cell coordinates refer to the rectified
    grid passed into the reader (T2 cell map).
    """
    if not grids:
        raise ValueError("search_with_orientation requires at least one LetterGrid")
    raw_words = list(words)
    word_list = [word for word, _count in _unique_words(raw_words)]
    decision = choose_orientation(grids, word_list)
    outcome = search_words(
        decision.grid,
        raw_words,
        tolerant=tolerant,
        low_confidence=low_confidence,
        max_substitutions=max_substitutions,
        min_candidate_ratio=min_candidate_ratio,
    )
    return SearchResult(
        words=outcome.words,
        orientation_deg=decision.rotation_deg,
        trials=decision.trials,
        tolerant_enabled=bool(tolerant),
    )
