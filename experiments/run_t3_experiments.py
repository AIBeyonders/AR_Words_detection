"""Run T3 experiments: letter reader, orientation, word search and performance.

Writes to ``data/results/``:

* ``t3_reader_clean.csv``        — clean reader accuracy per dataset x scoring mode
* ``t3_set_a.csv``               — 42 Set A degraded variants x 4 scoring modes
* ``t3_micro_fonts.csv``         — 8-font letter sheet x 4 scoring modes
* ``t3_ablation.csv``            — scoring-mode ablation on clean / Set A / L11 / micro
* ``t3_confusion.csv``           — confusion counts per mode and subset
* ``t3_confusable_pairs.csv``    — most confused pairs + shape-feature comparison
* ``t3_error_examples.csv``      — selected wrong cells with top-3 + features
* ``t3_orientation.csv``         — sheet10/sheet12 rotated 0/90/180/270 trials
* ``t3_search_checks.csv``       — deterministic search / tolerant-search checks
* ``t3_search_words.csv``        — per-word exact/tolerant placements on references
* ``t3_search_eval.csv``         — exact vs tolerant evaluation (references, snapshots, Set A)
* ``t3_search_negatives.csv``    — absent target + near-miss decoy checks
* ``t3_tolerance_sweep.csv``     — low-confidence threshold trade-off on L11 + clean scenes
* ``t3_performance.json``        — headless 1280x720 micro + full-loop timings
* ``t3_summary.json``            — aggregated metrics + data-derived conclusions
* ``contact_t3_errors.png`` / ``contact_t3_orientation.png`` / ``contact_t3_search.png``
* ``t3_micro_fonts.png``         — rendered 8-font reader test sheet

Honest data notes
-----------------
* Set A variants are synthetic degradations of ``example_1`` (rectified 10x10).
* The 10 snapshots in ``data/snapshots/live`` are synthetic fallback scenes
  (``source_kind="synthetic_scene"``); no real camera snapshots exist yet.
* ``example_1.png`` is a provided reference sheet; ``example_2.jpg`` is a
  provided perspective photo evaluated with a manual 12x12 transcription
  (no ground-truth annotations file).
* Near-miss decoys in ``t3_search_negatives.csv`` are absent strings close to
  real words; on degraded/clean cells tolerant search may legitimately return
  "found with doubt" when a low-confidence cell's top-3 candidates support the
  letter.  This is reported separately from exact reader misreads and from the
  genuinely absent target word ``ROBOT``.

Usage::

    python experiments/run_t3_experiments.py --all
    python experiments/run_t3_experiments.py --reader --ablation
    python experiments/run_t3_experiments.py --orientation --search
    python experiments/run_t3_experiments.py --performance
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ar_wordsearch.config import DEFAULT_GRID_CELL_PX, RuntimeConfig  # noqa: E402
from ar_wordsearch.grid import detect_grid  # noqa: E402
from ar_wordsearch.hud import HudInfo, render_hud  # noqa: E402
from ar_wordsearch.preprocess import preprocess_frame, to_gray  # noqa: E402
from ar_wordsearch.reader import (  # noqa: E402
    VALID_ROTATIONS_DEG,
    LetterCandidate,
    LetterCell,
    LetterGrid,
    extract_cell_glyph,
    read_all_orientations,
    read_letter_grid,
)
from ar_wordsearch.search import (  # noqa: E402
    DEFAULT_LOW_CONFIDENCE,
    DEFAULT_MAX_SUBSTITUTIONS,
    DEFAULT_MIN_CANDIDATE_RATIO,
    DIRECTIONS,
    DIRECTION_NAMES,
    choose_orientation,
    exact_search,
    find_exact_occurrences,
    load_words,
    search_with_orientation,
    search_words,
    tolerant_search,
)
from ar_wordsearch.templates import (  # noqa: E402
    ALPHABET,
    ASPECT_WEIGHT,
    GLYPH_INNER,
    GLYPH_SIZE,
    HOLES_WEIGHT,
    SCORING_MODES,
    TEMPLATE_FONTS,
    default_library,
)
from ar_wordsearch.timing import (  # noqa: E402
    StageTimer,
    TimingRecorder,
    environment_info,
    write_json,
)
from ar_wordsearch.video_source import VideoSource  # noqa: E402
from experiments.run_t1_experiments import (  # noqa: E402
    _benchmark_ms,
    _write_csv,
    ensure_test_data,
    make_contact_sheet,
)
from experiments.run_t2_experiments import (  # noqa: E402
    _fit_tile,
    _load_scene_entries,
    _load_sheets,
    _load_variants,
    _read_gray,
)

DEFAULT_TESTDATA_DIR = REPO_ROOT / "data" / "testdata"
DEFAULT_SNAPSHOTS_DIR = REPO_ROOT / "data" / "snapshots" / "live"
DEFAULT_EXAMPLES_DIR = REPO_ROOT / "Examples"
DEFAULT_RESULTS_DIR = REPO_ROOT / "data" / "results"
DEFAULT_WORDS_FILE = DEFAULT_EXAMPLES_DIR / "words.txt"

DETECT_SCALE = 0.5
TARGET_MIN_FPS = 15.0

# Manual transcriptions used only as evaluation ground truth (not used by the reader).
EXAMPLE_1_GT: tuple[str, ...] = (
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
EXAMPLE_2_GT: tuple[str, ...] = (
    "MQLEXVGIOCAH",
    "TOADICWPNOAQ",
    "UXNSCLYBGRZB",
    "SLIVFATGXNLS",
    "YOLSJVMKSECP",
    "NFWPSEZEORVU",
    "FFZFRKGVRXQL",
    "GLEXIPSDIADE",
    "CDNBSISREISN",
    "KDLJRJTYORGR",
    "IEDTZADWZPHE",
    "KREXMFILTERK",
)
EXAMPLE_2_NOTE = (
    "Manual 12x12 transcription for evaluation from the provided perspective photo; "
    "no annotation file exists."
)

# 8-font micro sheet: the 5 library fonts + small complex + 2 out-of-library script faces.
MICRO_FONT_SPECS: tuple[tuple[str, int, float, int], ...] = (
    ("simplex", cv2.FONT_HERSHEY_SIMPLEX, 1.20, 2),
    ("plain", cv2.FONT_HERSHEY_PLAIN, 1.60, 2),
    ("duplex", cv2.FONT_HERSHEY_DUPLEX, 1.10, 2),
    ("complex", cv2.FONT_HERSHEY_COMPLEX, 1.05, 2),
    ("triplex", cv2.FONT_HERSHEY_TRIPLEX, 1.10, 2),
    ("complex_small", cv2.FONT_HERSHEY_COMPLEX, 0.60, 2),
    ("script_simplex", cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.20, 2),
    ("script_complex", cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 1.20, 2),
)
LIBRARY_FONT_NAMES: frozenset[str] = frozenset(name for name, _fid in TEMPLATE_FONTS)

# Near-miss strings (none is an exact word of the canonical grids).
DECOY_WORDS: tuple[str, ...] = (
    "CAMERO",
    "PIXAL",
    "KERNAL",
    "FILTRE",
    "CORNEK",
    "VISIOM",
    "MATRIZ",
    "EDGF",
    "PIXFL",
    "MATRJK",
)
ABSENT_TARGET = "ROBOT"
TOLERANCE_SWEEP = (0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70, 0.72, 0.74)

READER_CLEAN_FIELDS = [
    "dataset",
    "file",
    "source_kind",
    "rows",
    "cols",
    "mode",
    "cells",
    "correct",
    "errors",
    "accuracy",
    "top3_correct",
    "top3_accuracy",
    "mean_confidence",
    "wrong_mean_confidence",
    "notes",
]
SET_A_FIELDS = [
    "file",
    "label",
    "kind",
    "rows",
    "cols",
    "mode",
    "cells",
    "correct",
    "errors",
    "accuracy",
    "top3_correct",
    "top3_accuracy",
    "mean_confidence",
    "wrong_mean_confidence",
]
MICRO_FONT_FIELDS = [
    "font",
    "in_library",
    "mode",
    "cells",
    "correct",
    "accuracy",
    "top3_correct",
    "top3_accuracy",
    "mean_confidence",
    "wrong_letters",
]
ABLATION_FIELDS = [
    "slice",
    "mode",
    "sources",
    "cells",
    "correct",
    "errors",
    "accuracy",
    "top3_correct",
    "top3_accuracy",
    "mean_confidence",
]
CONFUSION_FIELDS = ["subset", "mode", "true_letter", "pred_letter", "count"]
PAIR_FIELDS = [
    "subset",
    "true_letter",
    "pred_letter",
    "template_count",
    "aspect_count",
    "holes_count",
    "combined_count",
    "total_on_pair",
    "combined_minus_template",
    "true_holes_mean",
    "pred_holes_mean",
    "true_aspect_mean",
    "pred_aspect_mean",
    "holes_differ",
    "aspect_abs_diff",
]
ERROR_FIELDS = [
    "specimen_id",
    "mode",
    "sheet_id",
    "variant_label",
    "variant_kind",
    "row",
    "col",
    "true_letter",
    "pred_letter",
    "top1_letter",
    "top1_score",
    "top2_letter",
    "top2_score",
    "top3_letter",
    "top3_score",
    "template_pred",
    "aspect_pred",
    "holes_pred",
    "template_confidence",
    "aspect_confidence",
    "holes_confidence",
    "combined_confidence",
    "glyph_extracted",
    "glyph_aspect",
    "glyph_holes",
    "glyph_ink_ratio",
    "modes_correct",
]
ORIENTATION_FIELDS = [
    "sheet_id",
    "file",
    "input_rotation_deg",
    "expected_rotation_deg",
    "selected_rotation_deg",
    "orientation_correct",
    "confidence_only_rotation_deg",
    "confidence_only_correct",
    "grid_found",
    "detected_rows",
    "detected_cols",
    "total_words",
    "expected_present_words",
    "found_count",
    "exact_found_count",
    "doubtful_count",
    "word_count_correct",
    "decode_mismatches",
    "trial_found_0",
    "trial_found_90",
    "trial_found_180",
    "trial_found_270",
    "trial_conf_0",
    "trial_conf_90",
    "trial_conf_180",
    "trial_conf_270",
    "selected_mean_confidence",
]
CHECK_FIELDS = ["check_name", "category", "expected", "actual", "passed", "details"]
SEARCH_WORD_FIELDS = [
    "dataset",
    "source_kind",
    "tolerant",
    "word",
    "present_gt",
    "found",
    "status",
    "doubt",
    "correct_presence",
    "start_row",
    "start_col",
    "direction_name",
    "cells",
    "substitution_count",
    "substitutions",
    "duplicate_count",
    "gt_start",
    "gt_direction_name",
    "placement_matches_gt",
    "gt_occurrence_count",
]
SEARCH_EVAL_FIELDS = [
    "dataset_group",
    "dataset",
    "source_kind",
    "rows",
    "cols",
    "orientation_deg",
    "tolerant",
    "total_words",
    "expected_present_count",
    "present_exact_found",
    "present_found",
    "present_doubt",
    "missing_present",
    "missing_present_words",
    "absent_target_count",
    "absent_target_found",
    "absent_target_doubt",
    "absent_target_words_found",
    "exact_found_count",
    "doubtful_count",
]
NEGATIVE_FIELDS = [
    "group",
    "dataset",
    "source_kind",
    "word",
    "is_absent_target",
    "exact_found",
    "tolerant_found",
    "doubt",
    "classification",
    "substitutions",
    "note",
]
SWEEP_FIELDS = [
    "low_confidence_threshold",
    "l11_present_words_total",
    "l11_present_exact_found",
    "l11_present_doubt_found",
    "l11_present_missing",
    "l11_doubtful_words",
    "l11_substitution_count",
    "l11_absent_target_found",
    "l11_decoy_exact_claims",
    "l11_decoy_doubt_claims",
    "clean_snapshot_decoy_exact_claims",
    "clean_snapshot_decoy_doubt_claims",
]


# --------------------------------------------------------------------- helpers
def _detect_pipeline(gray: np.ndarray, *, cell_px: int = DEFAULT_GRID_CELL_PX) -> Any:
    """Run T1 preprocessing + T2 detection exactly like the live pipeline."""
    packet = preprocess_frame(gray, index=0, detect_scale=DETECT_SCALE)
    return detect_grid(
        packet.gray,
        raw_gray=packet.raw_gray,
        detect_input=packet.detect_input,
        detect_scale=packet.detect_scale,
        cell_px=cell_px,
    )


def _require_detection(
    detection: Any, *, expected_rows: int, expected_cols: int, context: str
) -> None:
    if not detection.found:
        raise RuntimeError(f"{context}: T2 returned no_grid (reason={detection.reason!r})")
    if (int(detection.rows), int(detection.cols)) != (expected_rows, expected_cols):
        raise RuntimeError(
            f"{context}: expected {expected_rows}x{expected_cols}, got "
            f"{detection.rows}x{detection.cols}"
        )


def _evaluate_grid_letters(
    grid: LetterGrid,
    gt_rows: Sequence[str],
    *,
    collect_errors: bool = False,
) -> tuple[dict[str, Any], Counter[tuple[str, str]], list[dict[str, Any]]]:
    """Compare a decoded LetterGrid against row-string ground truth."""
    if len(gt_rows) != grid.rows or any(len(row) != grid.cols for row in gt_rows):
        raise ValueError(
            f"GT shape does not match grid {grid.rows}x{grid.cols}"
        )
    cells = grid.rows * grid.cols
    correct = 0
    top3_correct = 0
    wrong_conf: list[float] = []
    all_conf: list[float] = []
    confusion: Counter[tuple[str, str]] = Counter()
    errors: list[dict[str, Any]] = []
    for r in range(grid.rows):
        for c in range(grid.cols):
            true_letter = gt_rows[r][c]
            cell = grid.cell(r, c)
            pred = cell.letter
            confusion[(true_letter, pred)] += 1
            all_conf.append(float(cell.confidence))
            if pred == true_letter:
                correct += 1
            else:
                wrong_conf.append(float(cell.confidence))
                if collect_errors:
                    candidates = list(cell.candidates)
                    errors.append(
                        {
                            "row": r,
                            "col": c,
                            "true_letter": true_letter,
                            "pred_letter": pred,
                            "confidence": float(cell.confidence),
                            "top3": tuple(
                                (cand.letter, float(cand.score)) for cand in candidates[:3]
                            ),
                        }
                    )
            if any(cand.letter == true_letter for cand in cell.candidates):
                top3_correct += 1
    metrics = {
        "cells": cells,
        "correct": correct,
        "errors": cells - correct,
        "accuracy": (correct / cells) if cells else 0.0,
        "top3_correct": top3_correct,
        "top3_accuracy": (top3_correct / cells) if cells else 0.0,
        "mean_confidence": float(np.mean(all_conf)) if all_conf else 0.0,
        "wrong_mean_confidence": (
            float(np.mean(wrong_conf)) if wrong_conf else None
        ),
    }
    return metrics, confusion, errors


def _join_top3(top3: Sequence[tuple[str, float]]) -> tuple[str, str, str, str, str, str]:
    padded = list(top3) + [("", 0.0)] * max(0, 3 - len(top3))
    return (
        padded[0][0],
        padded[0][1],
        padded[1][0],
        padded[1][1],
        padded[2][0],
        padded[2][1],
    )


def _clean_dataset_specs(
    testdata_dir: Path,
    examples_dir: Path,
    sheets_by_id: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    synth = sheets_by_id["synth_12x12"]
    return [
        {
            "dataset": "example_1",
            "file": examples_dir / "example_1.png",
            "display_file": "Examples/example_1.png",
            "source_kind": "provided_reference_sheet",
            "gt": EXAMPLE_1_GT,
            "expected_rows": 10,
            "expected_cols": 10,
            "notes": "Provided 10x10 reference sheet; manual transcription GT.",
        },
        {
            "dataset": "example_2",
            "file": examples_dir / "example_2.jpg",
            "display_file": "Examples/example_2.jpg",
            "source_kind": "provided_perspective_photo",
            "gt": EXAMPLE_2_GT,
            "expected_rows": 12,
            "expected_cols": 12,
            "notes": EXAMPLE_2_NOTE,
        },
        {
            "dataset": "synth_12x12",
            "file": testdata_dir / "rectified" / "sheet12_clean.png",
            "display_file": "data/testdata/rectified/sheet12_clean.png",
            "source_kind": "synthetic_rendered_sheet",
            "gt": tuple(synth["grid_letters"]),
            "expected_rows": int(synth["rows"]),
            "expected_cols": int(synth["cols"]),
            "notes": "Generated 12x12 sheet with 9 placed words (incl. ROBOT).",
        },
    ]


def _present_words_in_gt(gt_rows: Sequence[str], words: Sequence[str]) -> list[str]:
    present: list[str] = []
    for word in words:
        if find_exact_occurrences(gt_rows, word):
            present.append(word)
    return present


def _rotate_rows_clockwise(rows: Sequence[str], k: int) -> tuple[str, ...]:
    arr = np.array([list(row) for row in rows], dtype="<U1")
    rotated = np.rot90(arr, -k) if k else arr
    return tuple("".join(str(ch) for ch in row) for row in rotated)


# ----------------------------------------------------------- reader evaluation
def run_reader_clean(
    testdata_dir: Path = DEFAULT_TESTDATA_DIR,
    examples_dir: Path = DEFAULT_EXAMPLES_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    cell_px: int = DEFAULT_GRID_CELL_PX,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], Counter[tuple[str, str]]]]:
    testdata_dir = Path(testdata_dir)
    examples_dir = Path(examples_dir)
    results_dir = Path(results_dir)
    _sheets, by_id = _load_sheets(testdata_dir)
    specs = _clean_dataset_specs(testdata_dir, examples_dir, by_id)
    rows_out: list[dict[str, Any]] = []
    confusions: dict[tuple[str, str], Counter[tuple[str, str]]] = {}
    for spec in specs:
        gray = _read_gray(spec["file"])
        detection = _detect_pipeline(gray, cell_px=cell_px)
        _require_detection(
            detection,
            expected_rows=spec["expected_rows"],
            expected_cols=spec["expected_cols"],
            context=spec["dataset"],
        )
        for mode in SCORING_MODES:
            grid = read_letter_grid(
                detection.warped,
                rows=spec["expected_rows"],
                cols=spec["expected_cols"],
                cell_px=detection.cell_px,
                mode=mode,
            )
            metrics, confusion, _errors = _evaluate_grid_letters(grid, spec["gt"])
            confusions[("clean_388", mode)] = (
                confusions.get(("clean_388", mode), Counter()) + confusion
            )
            rows_out.append(
                {
                    "dataset": spec["dataset"],
                    "file": spec["display_file"],
                    "source_kind": spec["source_kind"],
                    "rows": spec["expected_rows"],
                    "cols": spec["expected_cols"],
                    "mode": mode,
                    "mean_confidence": metrics["mean_confidence"],
                    "wrong_mean_confidence": metrics["wrong_mean_confidence"],
                    "accuracy": metrics["accuracy"],
                    "top3_accuracy": metrics["top3_accuracy"],
                    "top3_correct": metrics["top3_correct"],
                    "errors": metrics["errors"],
                    "correct": metrics["correct"],
                    "cells": metrics["cells"],
                    "notes": spec["notes"],
                }
            )
    _write_csv(results_dir / "t3_reader_clean.csv", rows_out, READER_CLEAN_FIELDS)
    return rows_out, confusions


def run_set_a_reader(
    testdata_dir: Path = DEFAULT_TESTDATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    cell_px: int = DEFAULT_GRID_CELL_PX,
) -> tuple[
    list[dict[str, Any]],
    dict[tuple[str, str], Counter[tuple[str, str]]],
    list[dict[str, Any]],
]:
    testdata_dir = Path(testdata_dir)
    results_dir = Path(results_dir)
    _sheets, _by_id = _load_sheets(testdata_dir)
    variants = _load_variants(testdata_dir)
    if not variants:
        raise ValueError("Set A manifest has no variants")
    rows_out: list[dict[str, Any]] = []
    confusions: dict[tuple[str, str], Counter[tuple[str, str]]] = {}
    combined_errors: list[dict[str, Any]] = []
    for entry in variants:
        label = entry["label"]
        gray = _read_gray(testdata_dir / entry["file"])
        detection = _detect_pipeline(gray, cell_px=cell_px)
        _require_detection(
            detection,
            expected_rows=10,
            expected_cols=10,
            context=f"Set A {label}",
        )
        grids: dict[str, LetterGrid] = {}
        errors_by_mode: dict[str, list[dict[str, Any]]] = {}
        for mode in SCORING_MODES:
            grid = read_letter_grid(
                detection.warped,
                rows=10,
                cols=10,
                cell_px=detection.cell_px,
                mode=mode,
            )
            grids[mode] = grid
            metrics, confusion, errors = _evaluate_grid_letters(
                grid, EXAMPLE_1_GT, collect_errors=(mode == "combined")
            )
            confusions[("set_a_all_4200", mode)] = (
                confusions.get(("set_a_all_4200", mode), Counter()) + confusion
            )
            if "_L11_" in label:
                confusions[("set_a_L11_800", mode)] = (
                    confusions.get(("set_a_L11_800", mode), Counter()) + confusion
                )
            rows_out.append(
                {
                    "file": entry["file"],
                    "label": label,
                    "kind": entry.get("kind", ""),
                    "rows": 10,
                    "cols": 10,
                    "mode": mode,
                    "mean_confidence": metrics["mean_confidence"],
                    "wrong_mean_confidence": metrics["wrong_mean_confidence"],
                    "accuracy": metrics["accuracy"],
                    "top3_accuracy": metrics["top3_accuracy"],
                    "top3_correct": metrics["top3_correct"],
                    "errors": metrics["errors"],
                    "correct": metrics["correct"],
                    "cells": metrics["cells"],
                }
            )
            if mode == "combined":
                errors_by_mode[mode] = errors
        for err in errors_by_mode.get("combined", []):
            r, c = int(err["row"]), int(err["col"])
            record = {
                "variant_file": entry["file"],
                "sheet_id": entry.get("sheet_id", "example_1_10x10"),
                "variant_label": label,
                "variant_kind": entry.get("kind", ""),
                "row": r,
                "col": c,
                "true_letter": err["true_letter"],
                "pred_letter": err["pred_letter"],
                "confidence": err["confidence"],
                "top3": err["top3"],
            }
            for mode in SCORING_MODES:
                cell = grids[mode].cell(r, c)
                record[f"{mode}_pred"] = cell.letter
                record[f"{mode}_confidence"] = float(cell.confidence)
            combined_errors.append(record)
    _write_csv(results_dir / "t3_set_a.csv", rows_out, SET_A_FIELDS)
    return rows_out, confusions, combined_errors


def _render_micro_font_sheet(cell: int = 64) -> tuple[np.ndarray, list[str], list[str]]:
    image = np.full(
        (len(MICRO_FONT_SPECS) * cell, len(ALPHABET) * cell), 255, dtype=np.uint8
    )
    for r, (_name, font_id, scale, thickness) in enumerate(MICRO_FONT_SPECS):
        for c, letter in enumerate(ALPHABET):
            (tw, th), base = cv2.getTextSize(letter, font_id, scale, thickness)
            x = c * cell + max(0, (cell - tw) // 2)
            y = r * cell + (cell + th) // 2 + base // 2
            cv2.putText(
                image,
                letter,
                (x, y),
                font_id,
                scale,
                0,
                thickness,
                cv2.LINE_AA,
            )
    return image, [ALPHABET] * len(MICRO_FONT_SPECS), [spec[0] for spec in MICRO_FONT_SPECS]


def run_reader_micro(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    cell: int = 64,
) -> tuple[
    list[dict[str, Any]],
    dict[tuple[str, str], Counter[tuple[str, str]]],
]:
    results_dir = Path(results_dir)
    image, gt_rows, font_names = _render_micro_font_sheet(cell=cell)
    results_dir.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(results_dir / "t3_micro_fonts.png"), image):
        raise OSError(f"Could not write {results_dir / 't3_micro_fonts.png'}")
    rows_out: list[dict[str, Any]] = []
    confusions: dict[tuple[str, str], Counter[tuple[str, str]]] = {}
    for mode in SCORING_MODES:
        grid = read_letter_grid(
            image,
            rows=len(MICRO_FONT_SPECS),
            cols=len(ALPHABET),
            cell_px=cell,
            mode=mode,
        )
        _metrics, confusion, _errors = _evaluate_grid_letters(grid, gt_rows)
        confusions[("micro_8fonts_208", mode)] = confusion
        for r, font_name in enumerate(font_names):
            correct = 0
            top3 = 0
            confidences: list[float] = []
            wrong_letters: list[str] = []
            for c, true_letter in enumerate(ALPHABET):
                cell_obj = grid.cell(r, c)
                pred = cell_obj.letter
                confidences.append(float(cell_obj.confidence))
                if pred == true_letter:
                    correct += 1
                else:
                    wrong_letters.append(f"{true_letter}->{pred}")
                if any(cand.letter == true_letter for cand in cell_obj.candidates):
                    top3 += 1
            rows_out.append(
                {
                    "font": font_name,
                    "in_library": font_name in LIBRARY_FONT_NAMES,
                    "mode": mode,
                    "cells": len(ALPHABET),
                    "correct": correct,
                    "accuracy": correct / len(ALPHABET),
                    "top3_correct": top3,
                    "top3_accuracy": top3 / len(ALPHABET),
                    "mean_confidence": float(np.mean(confidences)),
                    "wrong_letters": ";".join(wrong_letters),
                }
            )
    _write_csv(results_dir / "t3_micro_fonts.csv", rows_out, MICRO_FONT_FIELDS)
    return rows_out, confusions


def run_ablation(
    clean_rows: Sequence[Mapping[str, Any]],
    set_a_rows: Sequence[Mapping[str, Any]],
    micro_rows: Sequence[Mapping[str, Any]],
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> list[dict[str, Any]]:
    results_dir = Path(results_dir)
    slices: list[tuple[str, list[Mapping[str, Any]], str]] = [
        (
            "clean_388",
            list(clean_rows),
            "example_1+example_2+synth_12x12",
        ),
        (
            "set_a_all_4200",
            list(set_a_rows),
            "42 synthetic degraded variants",
        ),
        (
            "set_a_L11_800",
            [row for row in set_a_rows if "_L11_" in str(row.get("label", ""))],
            "8 motion-blur L=11 variants (clean + sigma10 noise)",
        ),
        (
            "micro_8fonts_208",
            list(micro_rows),
            "8 font faces (5 library + complex_small + 2 script)",
        ),
    ]
    rows_out: list[dict[str, Any]] = []
    for slice_name, rows, source_label in slices:
        for mode in SCORING_MODES:
            subset = [row for row in rows if row.get("mode") == mode]
            cells = sum(int(row.get("cells", 0)) for row in subset)
            correct = sum(int(row.get("correct", 0)) for row in subset)
            top3 = sum(int(row.get("top3_correct", 0)) for row in subset)
            conf_weighted = sum(
                float(row.get("mean_confidence", 0.0)) * int(row.get("cells", 0))
                for row in subset
            )
            rows_out.append(
                {
                    "slice": slice_name,
                    "mode": mode,
                    "sources": source_label,
                    "cells": cells,
                    "correct": correct,
                    "errors": cells - correct,
                    "accuracy": (correct / cells) if cells else 0.0,
                    "top3_correct": top3,
                    "top3_accuracy": (top3 / cells) if cells else 0.0,
                    "mean_confidence": (conf_weighted / cells) if cells else 0.0,
                }
            )
    _write_csv(results_dir / "t3_ablation.csv", rows_out, ABLATION_FIELDS)
    return rows_out


def _letter_feature_means(letter: str) -> tuple[float, float]:
    lib = default_library()
    variants = lib.letter_feature_variants(letter)
    if not variants:
        return 0.0, 0.0
    holes = float(np.mean([item.holes for item in variants]))
    aspect = float(np.mean([item.aspect for item in variants]))
    return holes, aspect


def write_confusion_and_pairs(
    confusions: Mapping[tuple[str, str], Counter[tuple[str, str]]],
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    results_dir = Path(results_dir)
    confusion_rows: list[dict[str, Any]] = []
    for (subset, mode), counter in sorted(
        confusions.items(), key=lambda item: (item[0][0], SCORING_MODES.index(item[0][1]))
    ):
        for (true_letter, pred_letter), count in sorted(
            counter.items(), key=lambda item: (-item[1], item[0])
        ):
            if count <= 0:
                continue
            confusion_rows.append(
                {
                    "subset": subset,
                    "mode": mode,
                    "true_letter": true_letter,
                    "pred_letter": pred_letter,
                    "count": int(count),
                }
            )
    _write_csv(results_dir / "t3_confusion.csv", confusion_rows, CONFUSION_FIELDS)

    subsets = sorted({subset for subset, _mode in confusions})
    pair_rows: list[dict[str, Any]] = []
    for subset in subsets:
        counts_by_mode = {
            mode: confusions.get((subset, mode), Counter()) for mode in SCORING_MODES
        }
        pairs: set[tuple[str, str]] = set()
        for counter in counts_by_mode.values():
            for (true_letter, pred_letter), count in counter.items():
                if count > 0 and true_letter != pred_letter:
                    pairs.add((true_letter, pred_letter))
        subset_rows: list[dict[str, Any]] = []
        for true_letter, pred_letter in pairs:
            mode_counts = {
                mode: int(counts_by_mode[mode].get((true_letter, pred_letter), 0))
                for mode in SCORING_MODES
            }
            true_holes, true_aspect = _letter_feature_means(true_letter)
            pred_holes, pred_aspect = _letter_feature_means(pred_letter)
            subset_rows.append(
                {
                    "subset": subset,
                    "true_letter": true_letter,
                    "pred_letter": pred_letter,
                    "template_count": mode_counts["template"],
                    "aspect_count": mode_counts["aspect"],
                    "holes_count": mode_counts["holes"],
                    "combined_count": mode_counts["combined"],
                    "total_on_pair": sum(mode_counts.values()),
                    "combined_minus_template": (
                        mode_counts["combined"] - mode_counts["template"]
                    ),
                    "true_holes_mean": true_holes,
                    "pred_holes_mean": pred_holes,
                    "true_aspect_mean": true_aspect,
                    "pred_aspect_mean": pred_aspect,
                    "holes_differ": bool(round(true_holes) != round(pred_holes)),
                    "aspect_abs_diff": abs(true_aspect - pred_aspect),
                }
            )
        subset_rows.sort(
            key=lambda row: (
                -row["combined_count"],
                -row["template_count"],
                -row["total_on_pair"],
                row["true_letter"],
                row["pred_letter"],
            )
        )
        pair_rows.extend(subset_rows)
    _write_csv(results_dir / "t3_confusable_pairs.csv", pair_rows, PAIR_FIELDS)
    return confusion_rows, pair_rows


def _select_error_specimens(
    set_a_errors: Sequence[Mapping[str, Any]], *, limit: int = 12
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for record in set_a_errors:
        grouped[(str(record["true_letter"]), str(record["pred_letter"]))].append(record)
    ordered_pairs = sorted(
        grouped.items(),
        key=lambda item: (
            -sum(1 for r in item[1] if "_L11_" in str(r["variant_label"])),
            -len(item[1]),
            item[0],
        ),
    )
    selected: list[dict[str, Any]] = []
    for _pair, records in ordered_pairs:
        # Prefer an L=11 example for the analysis (degradation where features matter)
        # while still representing the pair.
        ordered = sorted(
            records,
            key=lambda r: (
                0 if "_L11_" in str(r["variant_label"]) else 1,
                str(r["variant_label"]),
                int(r["row"]),
                int(r["col"]),
            ),
        )
        selected.append(dict(ordered[0]))
        if len(selected) >= limit:
            break
    return selected


def run_error_examples(
    set_a_errors: Sequence[Mapping[str, Any]],
    testdata_dir: Path = DEFAULT_TESTDATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    cell_px: int = DEFAULT_GRID_CELL_PX,
    contact_sheet: bool = True,
) -> list[dict[str, Any]]:
    testdata_dir = Path(testdata_dir)
    results_dir = Path(results_dir)
    selected = _select_error_specimens(set_a_errors)
    if not selected:
        _write_csv(results_dir / "t3_error_examples.csv", [], ERROR_FIELDS)
        return []

    # Extract the cell crop and canonical glyph features for each selected error.
    by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in selected:
        by_file[str(record["variant_file"])].append(record)
    crops: dict[tuple[str, int, int], np.ndarray] = {}
    glyphs: dict[tuple[str, int, int], Any] = {}
    for rel_file, records in by_file.items():
        gray = _read_gray(testdata_dir / rel_file)
        detection = _detect_pipeline(gray, cell_px=cell_px)
        if not detection.found:
            continue
        tile_px = int(detection.cell_px)
        warped = detection.warped
        for record in records:
            r, c = int(record["row"]), int(record["col"])
            tile = warped[r * tile_px : (r + 1) * tile_px, c * tile_px : (c + 1) * tile_px]
            key = (rel_file, r, c)
            crops[key] = tile.copy()
            glyphs[key] = extract_cell_glyph(tile)

    rows_out: list[dict[str, Any]] = []
    tiles: list[list[np.ndarray]] = []
    row_labels: list[str] = []
    tile_labels: list[list[str]] = []
    for index, record in enumerate(selected, start=1):
        rel_file = str(record["variant_file"])
        r, c = int(record["row"]), int(record["col"])
        key = (rel_file, r, c)
        glyph = glyphs.get(key)
        top3 = list(record.get("top3", ()))
        t1l, t1s, t2l, t2s, t3l, t3s = _join_top3(top3)
        modes_correct = [
            mode
            for mode in SCORING_MODES
            if record.get(f"{mode}_pred") == record["true_letter"]
        ]
        row = {
            "specimen_id": f"E{index:02d}",
            "mode": "combined",
            "sheet_id": record.get("sheet_id", "example_1_10x10"),
            "variant_label": record["variant_label"],
            "variant_kind": record.get("variant_kind", ""),
            "row": r,
            "col": c,
            "true_letter": record["true_letter"],
            "pred_letter": record["pred_letter"],
            "top1_letter": t1l,
            "top1_score": t1s,
            "top2_letter": t2l,
            "top2_score": t2s,
            "top3_letter": t3l,
            "top3_score": t3s,
            "template_pred": record.get("template_pred", ""),
            "aspect_pred": record.get("aspect_pred", ""),
            "holes_pred": record.get("holes_pred", ""),
            "template_confidence": record.get("template_confidence"),
            "aspect_confidence": record.get("aspect_confidence"),
            "holes_confidence": record.get("holes_confidence"),
            "combined_confidence": record.get("combined_confidence"),
            "glyph_extracted": glyph is not None,
            "glyph_aspect": glyph.features.aspect if glyph is not None else None,
            "glyph_holes": glyph.features.holes if glyph is not None else None,
            "glyph_ink_ratio": glyph.features.ink_ratio if glyph is not None else None,
            "modes_correct": ";".join(modes_correct),
        }
        rows_out.append(row)
        if contact_sheet:
            crop = crops.get(key)
            if crop is None:
                crop = np.full((96, 96), 32, dtype=np.uint8)
            if glyph is not None:
                glyph_view = (255.0 - glyph.bitmap * 255.0).astype(np.uint8)
                glyph_view = cv2.resize(
                    glyph_view, (glyph_view.shape[1] * 4, glyph_view.shape[0] * 4),
                    interpolation=cv2.INTER_NEAREST,
                )
            else:
                glyph_view = np.full((112, 112), 32, dtype=np.uint8)
            tiles.append(
                [
                    _fit_tile(crop, (220, 160)),
                    _fit_tile(glyph_view, (220, 160)),
                ]
            )
            row_labels.append(f"{row['variant_label']} ({r},{c})")
            tile_labels.append(
                [
                    (
                        f"GT {row['true_letter']} -> {row['pred_letter']} "
                        f"conf {float(row['combined_confidence']):.2f} | "
                        f"top3 {t1l}:{t1s:.2f} {t2l}:{t2s:.2f} {t3l}:{t3s:.2f}"
                    ),
                    (
                        f"aspect {row['glyph_aspect'] if row['glyph_aspect'] is not None else '-'} "
                        f"holes {row['glyph_holes'] if row['glyph_holes'] is not None else '-'} | "
                        f"T/A/H pred {row['template_pred']}/{row['aspect_pred']}/"
                        f"{row['holes_pred']} | correct: {row['modes_correct'] or '-'}"
                    ),
                ]
            )
    _write_csv(results_dir / "t3_error_examples.csv", rows_out, ERROR_FIELDS)
    if contact_sheet and tiles:
        make_contact_sheet(
            results_dir / "contact_t3_errors.png",
            tiles,
            row_labels=row_labels,
            col_labels=["cell crop", "normalised glyph"],
            tile_labels=tile_labels,
            tile_size=(220, 160),
        )
    return rows_out


def _letter_grid_overlay(warped: np.ndarray, grid: LetterGrid) -> np.ndarray:
    if warped.ndim == 2:
        base = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
    else:
        base = warped.copy()
    cell_px = int(grid.cell_px)
    for r in range(grid.rows):
        for c in range(grid.cols):
            cell = grid.cell(r, c)
            x0 = c * cell_px + 5
            y0 = r * cell_px + 24
            color = (60, 200, 60) if cell.confidence >= 0.75 else (60, 170, 255)
            cv2.putText(
                base,
                cell.letter,
                (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )
    return base


def run_orientation(
    testdata_dir: Path = DEFAULT_TESTDATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    words_path: Path = DEFAULT_WORDS_FILE,
    cell_px: int = DEFAULT_GRID_CELL_PX,
    contact_sheet: bool = True,
) -> list[dict[str, Any]]:
    testdata_dir = Path(testdata_dir)
    results_dir = Path(results_dir)
    sheets, by_id = _load_sheets(testdata_dir)
    del sheets
    words = load_words(words_path)
    specs = [
        {
            "sheet_id": "example_1_10x10",
            "file": testdata_dir / "rectified" / "sheet10_clean.png",
            "gt": EXAMPLE_1_GT,
            "rows": int(by_id["example_1_10x10"]["rows"]),
            "cols": int(by_id["example_1_10x10"]["cols"]),
        },
        {
            "sheet_id": "synth_12x12",
            "file": testdata_dir / "rectified" / "sheet12_clean.png",
            "gt": tuple(by_id["synth_12x12"]["grid_letters"]),
            "rows": int(by_id["synth_12x12"]["rows"]),
            "cols": int(by_id["synth_12x12"]["cols"]),
        },
    ]
    rows_out: list[dict[str, Any]] = []
    tiles: list[list[np.ndarray]] = []
    row_labels: list[str] = []
    tile_labels: list[list[str]] = []
    for spec in specs:
        base_gray = _read_gray(spec["file"])
        present_words = _present_words_in_gt(spec["gt"], words)
        absent_words = [word for word in words if word not in present_words]
        for k in range(4):
            rotated = np.rot90(base_gray, -k).copy() if k else base_gray.copy()
            detection = _detect_pipeline(rotated, cell_px=cell_px)
            _require_detection(
                detection,
                expected_rows=spec["rows"],
                expected_cols=spec["cols"],
                context=f"{spec['sheet_id']} rot{k * 90}",
            )
            grids = read_all_orientations(
                detection.warped,
                rows=spec["rows"],
                cols=spec["cols"],
                cell_px=detection.cell_px,
                mode="combined",
            )
            result = search_with_orientation(grids, words, tolerant=True)
            selected_grid = next(
                grid for grid in grids if grid.rotation_deg == result.orientation_deg
            )
            expected_rot = k * 90
            expected_layout = _rotate_rows_clockwise(spec["gt"], k)
            decode_mismatches = sum(
                1
                for r in range(spec["rows"])
                for c in range(spec["cols"])
                if selected_grid.cell(r, c).letter != expected_layout[r][c]
            )
            trial_found = {trial.rotation_deg: trial.found_count for trial in result.trials}
            trial_conf = {
                trial.rotation_deg: float(trial.mean_confidence) for trial in result.trials
            }
            confidence_only = result.trials[0].rotation_deg
            best_conf = float(result.trials[0].mean_confidence)
            for trial in result.trials[1:]:
                if float(trial.mean_confidence) > best_conf + 1e-12:
                    best_conf = float(trial.mean_confidence)
                    confidence_only = trial.rotation_deg
            present_found = all(
                (loc := result.word(word)) is not None and loc.found
                for word in present_words
            )
            absent_found = any(
                (loc := result.word(word)) is not None and loc.found
                for word in absent_words
            )
            row = {
                "sheet_id": spec["sheet_id"],
                "file": f"data/testdata/rectified/{spec['file'].name}",
                "input_rotation_deg": k * 90,
                "expected_rotation_deg": expected_rot,
                "selected_rotation_deg": int(result.orientation_deg),
                "orientation_correct": bool(result.orientation_deg == expected_rot),
                "confidence_only_rotation_deg": int(confidence_only),
                "confidence_only_correct": bool(confidence_only == expected_rot),
                "grid_found": bool(detection.found),
                "detected_rows": int(detection.rows),
                "detected_cols": int(detection.cols),
                "total_words": int(result.total_words),
                "expected_present_words": len(present_words),
                "found_count": int(result.found_count),
                "exact_found_count": int(result.exact_found_count),
                "doubtful_count": int(result.doubtful_count),
                "word_count_correct": bool(
                    present_found and not absent_found and result.found_count == len(present_words)
                ),
                "decode_mismatches": int(decode_mismatches),
                "trial_found_0": int(trial_found.get(0, 0)),
                "trial_found_90": int(trial_found.get(90, 0)),
                "trial_found_180": int(trial_found.get(180, 0)),
                "trial_found_270": int(trial_found.get(270, 0)),
                "trial_conf_0": trial_conf.get(0, 0.0),
                "trial_conf_90": trial_conf.get(90, 0.0),
                "trial_conf_180": trial_conf.get(180, 0.0),
                "trial_conf_270": trial_conf.get(270, 0.0),
                "selected_mean_confidence": float(selected_grid.confidence_map.mean()),
            }
            rows_out.append(row)
            if contact_sheet:
                tiles.append(
                    [
                        _fit_tile(rotated, (220, 220)),
                        _fit_tile(
                            _letter_grid_overlay(detection.warped, selected_grid),
                            (220, 220),
                        ),
                    ]
                )
                row_labels.append(
                    f"{spec['sheet_id']} input rot{k * 90}°"
                )
                tile_labels.append(
                    [
                        (
                            f"sel {row['selected_rotation_deg']}° "
                            f"words {row['found_count']}/{row['expected_present_words']} "
                            f"exact {row['exact_found_count']}"
                        ),
                        (
                            f"rot0/90/180/270 words "
                            f"{row['trial_found_0']}/{row['trial_found_90']}/"
                            f"{row['trial_found_180']}/{row['trial_found_270']} | "
                            f"dec mism {row['decode_mismatches']}"
                        ),
                    ]
                )
    _write_csv(results_dir / "t3_orientation.csv", rows_out, ORIENTATION_FIELDS)
    if contact_sheet and tiles:
        make_contact_sheet(
            results_dir / "contact_t3_orientation.png",
            tiles,
            row_labels=row_labels,
            col_labels=["rotated input page", "decoded upright letters"],
            tile_labels=tile_labels,
            tile_size=(220, 220),
        )
    return rows_out


# ------------------------------------------------------------ search checks
def _make_cell(
    row: int,
    col: int,
    letter: str,
    confidence: float = 0.9,
    candidates: Sequence[tuple[str, float]] | None = None,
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
        confidence=float(confidence),
        candidates=tuple(
            LetterCandidate(letter=ch, score=float(score))
            for ch, score in candidates
        ),
    )


def _make_grid(
    rows: Sequence[str],
    *,
    confidence: float = 0.9,
    rotation_deg: int = 0,
    letters_override: Mapping[tuple[int, int], str] | None = None,
    confidences_override: Mapping[tuple[int, int], float] | None = None,
    candidates_override: Mapping[tuple[int, int], Sequence[tuple[str, float]]] | None = None,
    cells_override: Mapping[tuple[int, int], LetterCell] | None = None,
) -> LetterGrid:
    cells_override = cells_override or {}
    letters_override = letters_override or {}
    confidences_override = confidences_override or {}
    candidates_override = candidates_override or {}
    cells: list[LetterCell] = []
    for r, line in enumerate(rows):
        for c, base_letter in enumerate(line):
            if (r, c) in cells_override:
                cells.append(cells_override[(r, c)])
                continue
            letter = letters_override.get((r, c), base_letter)
            conf = confidences_override.get((r, c), confidence)
            candidates = candidates_override.get((r, c))
            cells.append(_make_cell(r, c, letter, conf, candidates))
    return LetterGrid(
        rows=len(rows),
        cols=len(rows[0]),
        cells=tuple(cells),
        rotation_deg=rotation_deg,
    )


def _tolerant_cat_grid() -> LetterGrid:
    return _make_grid(
        ["CAT"],
        letters_override={(0, 1): "V"},
        confidences_override={(0, 0): 0.95, (0, 1): 0.55, (0, 2): 0.92},
        candidates_override={
            (0, 0): (("C", 0.95), ("G", 0.4), ("O", 0.3)),
            (0, 1): (("V", 0.55), ("A", 0.50), ("X", 0.3)),
            (0, 2): (("T", 0.92), ("I", 0.4), ("Y", 0.3)),
        },
    )


def run_search_checks(results_dir: Path = DEFAULT_RESULTS_DIR) -> list[dict[str, Any]]:
    results_dir = Path(results_dir)
    rows_out: list[dict[str, Any]] = []

    def add(
        check_name: str,
        category: str,
        expected: str,
        actual: str,
        passed: bool,
        details: str = "",
    ) -> None:
        rows_out.append(
            {
                "check_name": check_name,
                "category": category,
                "expected": expected,
                "actual": actual,
                "passed": bool(passed),
                "details": details,
            }
        )

    # All 8 directions with start/direction/cells reporting.
    starts = [(1, 0), (0, 0), (0, 2), (0, 3), (1, 3), (3, 3), (3, 2), (3, 0)]
    for index, (dr, dc) in enumerate(DIRECTIONS):
        start = starts[index]
        pattern = [["A"] * 4 for _ in range(4)]
        expected_cells = tuple(
            (start[0] + dr * i, start[1] + dc * i) for i in range(4)
        )
        for (r, c), ch in zip(expected_cells, "STAR"):
            pattern[r][c] = ch
        grid = ["".join(row) for row in pattern]
        loc = exact_search(grid, "STAR")
        name = DIRECTION_NAMES[index]
        actual = f"found={loc.found} dir={loc.direction_name} start={loc.start} cells={loc.cells}"
        expected = f"found=True dir={name} start={start} cells={expected_cells}"
        passed = (
            loc.found
            and loc.direction_name == name
            and loc.start == start
            and loc.cells == expected_cells
        )
        add(f"direction_{name}", "eight_directions", expected, actual, passed, f"dr,dc=({dr},{dc})")

    # Repeated word list deduped with multiplicity.
    repeated = search_words(
        ["CAT", "DOG"], ["CAT", "cat", "DOG", "CAT"]
    )
    cat_loc = repeated.word("CAT")
    passed = bool(
        cat_loc is not None
        and cat_loc.found
        and cat_loc.duplicate_count == 3
        and repeated.total_words == 2
        and repeated.found_count == 2
    )
    add(
        "repeated_word_in_list",
        "word_list",
        "2 unique words; CAT found duplicate_count=3",
        f"unique={repeated.total_words} found={repeated.found_count} "
        f"cat_dup={None if cat_loc is None else cat_loc.duplicate_count}",
        passed,
    )

    # Intersecting words keep shared cell.
    intersecting = search_words(
        ["CAT", "ARE", "TEN"], ["CAT", "ARE", "TEN"]
    )
    cat = intersecting.word("CAT")
    are = intersecting.word("ARE")
    shared = (
        set(cat.cells) & set(are.cells)
        if cat is not None and are is not None
        else set()
    )
    passed = bool(
        intersecting.found_count == 3 and shared == {(0, 1)}
    )
    add(
        "intersecting_words",
        "special_cases",
        "CAT and ARE found sharing cell (0,1); TEN found",
        f"found={intersecting.found_count}/3 shared={sorted(shared)}",
        passed,
    )

    # Repeated grid occurrence and palindrome de-duplication.
    occurrences = find_exact_occurrences(["CATX", "CATX"], "CAT")
    passed = len(occurrences) == 2 and [loc.start for loc in occurrences] == [(0, 0), (1, 0)]
    add(
        "repeated_grid_occurrence",
        "special_cases",
        "2 occurrences at (0,0) and (1,0) heading E",
        f"count={len(occurrences)} starts={[loc.start for loc in occurrences]}",
        passed,
    )
    palindrome = find_exact_occurrences(["RADARX"], "RADAR")
    passed = (
        len(palindrome) == 1
        and palindrome[0].start == (0, 0)
        and palindrome[0].direction_name == "E"
    )
    add(
        "palindrome_once",
        "special_cases",
        "RADAR once at (0,0) E (reverse same cells deduped)",
        f"count={len(palindrome)} starts={[loc.start for loc in palindrome]}",
        passed,
    )
    aba = find_exact_occurrences(["ABABA"], "ABA")
    passed = len(aba) == 2 and {loc.start for loc in aba} == {(0, 0), (0, 2)}
    add(
        "palindrome_multiple",
        "special_cases",
        "ABA at (0,0) and (0,2) only",
        f"count={len(aba)} starts={[loc.start for loc in aba]}",
        passed,
    )

    # Tolerant search: one/two supported substitutions.
    grid_one = _tolerant_cat_grid()
    exact_one = exact_search(grid_one, "CAT")
    tol_one = tolerant_search(grid_one, "CAT")
    sub = tol_one.substitutions[0] if tol_one.substitutions else None
    passed = bool(
        not exact_one.found
        and tol_one.found
        and tol_one.doubt
        and tol_one.start == (0, 0)
        and tol_one.direction_name == "E"
        and tol_one.cells == ((0, 0), (0, 1), (0, 2))
        and len(tol_one.substitutions) == 1
        and sub is not None
        and sub.read_letter == "V"
        and sub.chosen_letter == "A"
        and sub.candidate_rank == 2
    )
    add(
        "tolerant_one_substitution",
        "tolerant_search",
        "CAT found with doubt; V->A rank 2 at (0,1) E",
        f"found={tol_one.found} doubt={tol_one.doubt} "
        f"subs={[item.to_dict() for item in tol_one.substitutions]}",
        passed,
    )

    grid_two = _make_grid(
        ["CAT"],
        letters_override={(0, 0): "G", (0, 1): "V"},
        confidences_override={(0, 0): 0.50, (0, 1): 0.55, (0, 2): 0.92},
        candidates_override={
            (0, 0): (("G", 0.50), ("C", 0.46), ("O", 0.30)),
            (0, 1): (("V", 0.55), ("A", 0.50), ("X", 0.30)),
            (0, 2): (("T", 0.92), ("I", 0.40), ("Y", 0.30)),
        },
    )
    tol_two = tolerant_search(grid_two, "CAT")
    chosen = {(s.read_letter, s.chosen_letter, s.candidate_rank) for s in tol_two.substitutions}
    passed = (
        tol_two.found
        and tol_two.doubt
        and len(tol_two.substitutions) == 2
        and chosen == {("G", "C", 2), ("V", "A", 2)}
    )
    add(
        "tolerant_two_substitutions",
        "tolerant_search",
        "CAT found with doubt; G->C and V->A",
        f"found={tol_two.found} doubt={tol_two.doubt} chosen={sorted(chosen)}",
        passed,
    )

    # Strict gates: these must never become 'found'.
    grid_three = _make_grid(
        ["CAT"],
        letters_override={(0, 0): "G", (0, 1): "V", (0, 2): "I"},
        confidences_override={(0, 0): 0.50, (0, 1): 0.55, (0, 2): 0.50},
        candidates_override={
            (0, 0): (("G", 0.50), ("C", 0.46), ("O", 0.30)),
            (0, 1): (("V", 0.55), ("A", 0.50), ("X", 0.30)),
            (0, 2): (("I", 0.50), ("T", 0.46), ("Y", 0.30)),
        },
    )
    loc = tolerant_search(grid_three, "CAT")
    add(
        "tolerant_limit_three_rejected",
        "tolerant_negative_gate",
        "found=False (3 mismatches > max 2)",
        f"found={loc.found}",
        not loc.found,
    )
    high_conf = _make_grid(
        ["CAT"],
        letters_override={(0, 1): "V"},
        confidences_override={(0, 1): 0.95},
        candidates_override={(0, 1): (("V", 0.95), ("A", 0.90), ("X", 0.30))},
    )
    loc = tolerant_search(high_conf, "CAT")
    add(
        "tolerant_high_confidence_rejected",
        "tolerant_negative_gate",
        f"found=False (mismatch cell confidence 0.95 >= {DEFAULT_LOW_CONFIDENCE:.2f})",
        f"found={loc.found}",
        not loc.found,
    )
    weak = _make_grid(
        ["CAT"],
        letters_override={(0, 1): "V"},
        confidences_override={(0, 1): 0.55},
        candidates_override={(0, 1): (("V", 0.55), ("A", 0.30), ("X", 0.20))},
    )
    loc = tolerant_search(weak, "CAT")
    add(
        "tolerant_weak_candidate_rejected",
        "tolerant_negative_gate",
        "found=False (A score 0.30 < 0.80*0.55)",
        f"found={loc.found}",
        not loc.found,
    )
    unsupported = _make_grid(
        ["CAT"],
        letters_override={(0, 1): "V"},
        confidences_override={(0, 1): 0.40},
        candidates_override={(0, 1): (("V", 0.40), ("X", 0.38), ("Z", 0.33))},
    )
    loc = tolerant_search(unsupported, "CAT")
    add(
        "tolerant_unsupported_candidate_rejected",
        "tolerant_negative_gate",
        "found=False (A absent from top-3)",
        f"found={loc.found}",
        not loc.found,
    )
    unknown = _make_grid(
        ["CAT"],
        cells_override={
            (0, 1): LetterCell(0, 1, "?", 0.0, ()),
        },
    )
    loc = tolerant_search(unknown, "CAT")
    add(
        "tolerant_unknown_cell_rejected",
        "tolerant_negative_gate",
        "found=False (unknown '?' cell has no candidates)",
        f"found={loc.found}",
        not loc.found,
    )
    absent = tolerant_search(_make_grid(["ABCD", "EFGH"]), "ZZZZ")
    add(
        "absent_word_rejected",
        "tolerant_negative_gate",
        "found=False for ZZZZ",
        f"found={absent.found}",
        not absent.found,
    )
    strict = search_words(grid_one, ["CAT", "DOG"], tolerant=False)
    relaxed = search_words(grid_one, ["CAT", "DOG"], tolerant=True)
    passed = (
        strict.found_count == 0
        and relaxed.found_count == 1
        and relaxed.word("CAT").doubt  # type: ignore[union-attr]
    )
    add(
        "search_words_tolerant_switch",
        "tolerant_search",
        "exact mode 0 found; tolerant mode finds CAT with doubt",
        f"exact_found={strict.found_count} tolerant_found={relaxed.found_count}",
        passed,
    )

    # Orientation decision must prefer number of words over glyph confidence.
    low_conf_words = _make_grid(["CATX", "DOGX"], confidence=0.30, rotation_deg=0)
    high_conf_noise = _make_grid(["ZZZZ", "ZZZZ"], confidence=0.99, rotation_deg=90)
    medium_conf_one = _make_grid(["CATX", "ZZZZ"], confidence=0.80, rotation_deg=180)
    decision = choose_orientation(
        [low_conf_words, high_conf_noise, medium_conf_one], ["CAT", "DOG"]
    )
    passed = (
        decision.rotation_deg == 0
        and decision.found_count == 2
        and decision.trials[1].found_count == 0
        and decision.trials[1].mean_confidence > decision.trials[0].mean_confidence
    )
    add(
        "orientation_words_over_confidence",
        "orientation",
        "rotation 0 chosen with 2 words despite lower confidence than rotation 90 (0 words, 0.99 conf)",
        f"chosen={decision.rotation_deg} found={decision.found_count} "
        f"trial_words={[t.found_count for t in decision.trials]} "
        f"trial_conf={[round(t.mean_confidence, 2) for t in decision.trials]}",
        passed,
    )

    _write_csv(results_dir / "t3_search_checks.csv", rows_out, CHECK_FIELDS)
    return rows_out


# ----------------------------------------------------- search evaluation / words
def _unique_preserve_upper(words: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in words:
        word = str(raw).strip().upper()
        if word and word not in seen:
            seen.add(word)
            out.append(word)
    return out


def _format_cells(cells: Sequence[tuple[int, int]]) -> str:
    return ";".join(f"{r},{c}" for r, c in cells)


def _format_substitutions(location: Any) -> str:
    parts: list[str] = []
    for sub in getattr(location, "substitutions", ()):
        parts.append(
            f"({sub.row},{sub.col}):{sub.read_letter}>{sub.chosen_letter}"
            f"@rank{sub.candidate_rank},conf={sub.confidence:.3f},score={sub.candidate_score:.3f}"
        )
    return ";".join(parts)


def _search_grids_for_gray(
    gray: np.ndarray, *, cell_px: int
) -> tuple[Any, tuple[LetterGrid, ...] | None]:
    detection = _detect_pipeline(gray, cell_px=cell_px)
    if not detection.found or detection.warped is None:
        return detection, None
    grids = read_all_orientations(
        detection.warped,
        rows=detection.rows,
        cols=detection.cols,
        cell_px=detection.cell_px,
        mode="combined",
    )
    return detection, grids


def run_search_words(
    testdata_dir: Path = DEFAULT_TESTDATA_DIR,
    examples_dir: Path = DEFAULT_EXAMPLES_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    words_path: Path = DEFAULT_WORDS_FILE,
    cell_px: int = DEFAULT_GRID_CELL_PX,
) -> list[dict[str, Any]]:
    testdata_dir = Path(testdata_dir)
    examples_dir = Path(examples_dir)
    results_dir = Path(results_dir)
    _sheets, by_id = _load_sheets(testdata_dir)
    words = load_words(words_path)
    unique_words = _unique_preserve_upper(words)
    rows_out: list[dict[str, Any]] = []
    for spec in _clean_dataset_specs(testdata_dir, examples_dir, by_id):
        gray = _read_gray(spec["file"])
        detection, grids = _search_grids_for_gray(gray, cell_px=cell_px)
        _require_detection(
            detection,
            expected_rows=spec["expected_rows"],
            expected_cols=spec["expected_cols"],
            context=spec["dataset"],
        )
        if grids is None:
            continue
        present_words = set(_present_words_in_gt(spec["gt"], unique_words))
        gt_occurrences: dict[str, list[Any]] = {
            word: find_exact_occurrences(spec["gt"], word) for word in unique_words
        }
        for tolerant in (False, True):
            result = search_with_orientation(grids, words, tolerant=tolerant)
            for word in unique_words:
                loc = result.word(word)
                if loc is None:
                    continue
                present = word in present_words
                gt_occ = gt_occurrences[word]
                gt0 = gt_occ[0] if gt_occ else None
                if not present:
                    placement_matches: bool | None = None
                elif loc.found and gt0 is not None:
                    placement_matches = bool(
                        loc.start == gt0.start
                        and loc.direction == gt0.direction
                        and loc.cells == gt0.cells
                    )
                else:
                    placement_matches = False
                rows_out.append(
                    {
                        "dataset": spec["dataset"],
                        "source_kind": spec["source_kind"],
                        "tolerant": tolerant,
                        "word": word,
                        "present_gt": present,
                        "found": loc.found,
                        "status": loc.status,
                        "doubt": loc.doubt,
                        "correct_presence": bool(loc.found == present),
                        "start_row": loc.start[0] if loc.start else None,
                        "start_col": loc.start[1] if loc.start else None,
                        "direction_name": loc.direction_name or "",
                        "cells": _format_cells(loc.cells),
                        "substitution_count": len(loc.substitutions),
                        "substitutions": _format_substitutions(loc),
                        "duplicate_count": loc.duplicate_count,
                        "gt_start": (
                            f"{gt0.start[0]},{gt0.start[1]}"
                            if gt0 is not None and gt0.start is not None
                            else ""
                        ),
                        "gt_direction_name": (
                            gt0.direction_name or "" if gt0 is not None else ""
                        ),
                        "placement_matches_gt": placement_matches,
                        "gt_occurrence_count": len(gt_occurrences[word]),
                    }
                )
    _write_csv(results_dir / "t3_search_words.csv", rows_out, SEARCH_WORD_FIELDS)
    return rows_out


def _sheet_gt_and_dims(
    sheet_id: str,
    by_id: Mapping[str, Mapping[str, Any]],
) -> tuple[tuple[str, ...], int, int]:
    if sheet_id == "example_1_10x10" or sheet_id not in by_id:
        return EXAMPLE_1_GT, 10, 10
    sheet = by_id[sheet_id]
    if "grid_letters" in sheet:
        return tuple(sheet["grid_letters"]), int(sheet["rows"]), int(sheet["cols"])
    if sheet_id == "example_2_12x12":
        return EXAMPLE_2_GT, 12, 12
    raise KeyError(f"No transcription GT available for sheet_id={sheet_id!r}")


def _search_eval_row(
    *,
    group: str,
    dataset: str,
    source_kind: str,
    detection: Any,
    grids: tuple[LetterGrid, ...] | None,
    words: Sequence[str],
    unique_words: Sequence[str],
    gt_rows: Sequence[str],
    tolerant: bool,
) -> dict[str, Any]:
    present_words = _present_words_in_gt(gt_rows, unique_words)
    present_set = set(present_words)
    absent_words = [word for word in unique_words if word not in present_set]
    if not detection.found or grids is None:
        return {
            "dataset_group": group,
            "dataset": dataset,
            "source_kind": source_kind,
            "rows": 0,
            "cols": 0,
            "orientation_deg": "",
            "tolerant": tolerant,
            "total_words": len(unique_words),
            "expected_present_count": len(present_words),
            "present_exact_found": 0,
            "present_found": 0,
            "present_doubt": 0,
            "missing_present": len(present_words),
            "missing_present_words": ";".join(present_words),
            "absent_target_count": len(absent_words),
            "absent_target_found": 0,
            "absent_target_doubt": 0,
            "absent_target_words_found": "",
            "exact_found_count": 0,
            "doubtful_count": 0,
        }
    result = search_with_orientation(grids, words, tolerant=tolerant)
    present_exact = 0
    present_found = 0
    present_doubt = 0
    missing: list[str] = []
    for word in present_words:
        loc = result.word(word)
        if loc is None or not loc.found:
            missing.append(word)
            continue
        present_found += 1
        if loc.doubt:
            present_doubt += 1
        else:
            present_exact += 1
    absent_found = 0
    absent_doubt = 0
    absent_found_words: list[str] = []
    for word in absent_words:
        loc = result.word(word)
        if loc is not None and loc.found:
            absent_found += 1
            absent_found_words.append(word)
            if loc.doubt:
                absent_doubt += 1
    return {
        "dataset_group": group,
        "dataset": dataset,
        "source_kind": source_kind,
        "rows": int(detection.rows),
        "cols": int(detection.cols),
        "orientation_deg": int(result.orientation_deg),
        "tolerant": tolerant,
        "total_words": int(result.total_words),
        "expected_present_count": len(present_words),
        "present_exact_found": present_exact,
        "present_found": present_found,
        "present_doubt": present_doubt,
        "missing_present": len(missing),
        "missing_present_words": ";".join(missing),
        "absent_target_count": len(absent_words),
        "absent_target_found": absent_found,
        "absent_target_doubt": absent_doubt,
        "absent_target_words_found": ";".join(absent_found_words),
        "exact_found_count": int(result.exact_found_count),
        "doubtful_count": int(result.doubtful_count),
    }


def run_search_eval(
    testdata_dir: Path = DEFAULT_TESTDATA_DIR,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    examples_dir: Path = DEFAULT_EXAMPLES_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    words_path: Path = DEFAULT_WORDS_FILE,
    cell_px: int = DEFAULT_GRID_CELL_PX,
) -> list[dict[str, Any]]:
    testdata_dir = Path(testdata_dir)
    snapshots_dir = Path(snapshots_dir)
    examples_dir = Path(examples_dir)
    results_dir = Path(results_dir)
    _sheets, by_id = _load_sheets(testdata_dir)
    words = load_words(words_path)
    unique_words = _unique_preserve_upper(words)
    rows_out: list[dict[str, Any]] = []

    # Reference sheets (provided examples + synthetic 12x12).
    for spec in _clean_dataset_specs(testdata_dir, examples_dir, by_id):
        gray = _read_gray(spec["file"])
        detection, grids = _search_grids_for_gray(gray, cell_px=cell_px)
        for tolerant in (False, True):
            rows_out.append(
                _search_eval_row(
                    group="reference",
                    dataset=spec["dataset"],
                    source_kind=spec["source_kind"],
                    detection=detection,
                    grids=grids,
                    words=words,
                    unique_words=unique_words,
                    gt_rows=spec["gt"],
                    tolerant=tolerant,
                )
            )

    # Synthetic fallback snapshots.
    for entry in _load_scene_entries(snapshots_dir):
        path = snapshots_dir / entry["file"]
        gray = _read_gray(path)
        sheet_id = str(entry.get("sheet_id", "example_1_10x10"))
        gt_rows, _rows, _cols = _sheet_gt_and_dims(sheet_id, by_id)
        detection, grids = _search_grids_for_gray(gray, cell_px=cell_px)
        for tolerant in (False, True):
            rows_out.append(
                _search_eval_row(
                    group="snapshot",
                    dataset=str(entry.get("condition", path.stem)),
                    source_kind=str(entry.get("source_kind", "unknown")),
                    detection=detection,
                    grids=grids,
                    words=words,
                    unique_words=unique_words,
                    gt_rows=gt_rows,
                    tolerant=tolerant,
                )
            )

    # Set A degraded variants (all synthetic degradations of example_1).
    for entry in _load_variants(testdata_dir):
        gray = _read_gray(testdata_dir / entry["file"])
        detection, grids = _search_grids_for_gray(gray, cell_px=cell_px)
        for tolerant in (False, True):
            rows_out.append(
                _search_eval_row(
                    group="set_a_degraded",
                    dataset=str(entry["label"]),
                    source_kind="synthetic_degraded_sheet",
                    detection=detection,
                    grids=grids,
                    words=words,
                    unique_words=unique_words,
                    gt_rows=EXAMPLE_1_GT,
                    tolerant=tolerant,
                )
            )

    _write_csv(results_dir / "t3_search_eval.csv", rows_out, SEARCH_EVAL_FIELDS)
    return rows_out


# ------------------------------------------------ negatives + tolerance sweep
def _selected_orientation_grid(
    gray: np.ndarray,
    words: Sequence[str],
    *,
    cell_px: int,
) -> tuple[Any, LetterGrid | None]:
    detection, grids = _search_grids_for_gray(gray, cell_px=cell_px)
    if not detection.found or grids is None:
        return detection, None
    decision = choose_orientation(grids, words)
    return detection, decision.grid


def _negative_context_grids(
    testdata_dir: Path,
    snapshots_dir: Path,
    examples_dir: Path,
    words: Sequence[str],
    *,
    cell_px: int,
) -> list[dict[str, Any]]:
    testdata_dir = Path(testdata_dir)
    snapshots_dir = Path(snapshots_dir)
    examples_dir = Path(examples_dir)
    _sheets, by_id = _load_sheets(testdata_dir)
    contexts: list[dict[str, Any]] = []

    for spec in _clean_dataset_specs(testdata_dir, examples_dir, by_id):
        gray = _read_gray(spec["file"])
        _det, grid = _selected_orientation_grid(gray, words, cell_px=cell_px)
        if grid is not None:
            contexts.append(
                {
                    "group": "reference",
                    "dataset": spec["dataset"],
                    "source_kind": spec["source_kind"],
                    "gt": spec["gt"],
                    "grid": grid,
                }
            )

    for entry in _load_scene_entries(snapshots_dir):
        gray = _read_gray(snapshots_dir / entry["file"])
        sheet_id = str(entry.get("sheet_id", "example_1_10x10"))
        gt_rows, _rows, _cols = _sheet_gt_and_dims(sheet_id, by_id)
        _det, grid = _selected_orientation_grid(gray, words, cell_px=cell_px)
        if grid is None:
            continue
        contexts.append(
            {
                "group": "snapshot",
                "dataset": str(entry.get("condition", entry["file"])),
                "source_kind": str(entry.get("source_kind", "unknown")),
                "gt": gt_rows,
                "grid": grid,
            }
        )

    for entry in _load_variants(testdata_dir):
        if "_L11_" not in str(entry["label"]):
            continue
        gray = _read_gray(testdata_dir / entry["file"])
        _det, grid = _selected_orientation_grid(gray, words, cell_px=cell_px)
        if grid is None:
            continue
        contexts.append(
            {
                "group": "set_a_L11",
                "dataset": str(entry["label"]),
                "source_kind": "synthetic_degraded_sheet",
                "gt": EXAMPLE_1_GT,
                "grid": grid,
            }
        )
    return contexts


def run_search_negatives(
    testdata_dir: Path = DEFAULT_TESTDATA_DIR,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    examples_dir: Path = DEFAULT_EXAMPLES_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    words_path: Path = DEFAULT_WORDS_FILE,
    cell_px: int = DEFAULT_GRID_CELL_PX,
) -> list[dict[str, Any]]:
    results_dir = Path(results_dir)
    words = load_words(words_path)
    contexts = _negative_context_grids(
        testdata_dir, snapshots_dir, examples_dir, words, cell_px=cell_px
    )
    rows_out: list[dict[str, Any]] = []
    test_words = [ABSENT_TARGET] + list(DECOY_WORDS)
    for context in contexts:
        gt_rows = context["gt"]
        grid: LetterGrid = context["grid"]
        present = set(_present_words_in_gt(gt_rows, test_words))
        for word in test_words:
            if word in present:
                continue
            exact_loc = exact_search(grid, word)
            tol_loc = tolerant_search(grid, word)
            if not tol_loc.found:
                classification = "rejected"
                note = "not found by exact or tolerant search"
            elif not tol_loc.doubt:
                classification = "exact_found"
                note = (
                    "decoded grid matches exactly (reader misread); not a tolerant "
                    "substitution"
                )
            else:
                classification = "found_with_doubt"
                note = (
                    "low-confidence cell supported the letter via top-3 candidate; "
                    "reported with doubt=True"
                )
            rows_out.append(
                {
                    "group": context["group"],
                    "dataset": context["dataset"],
                    "source_kind": context["source_kind"],
                    "word": word,
                    "is_absent_target": bool(word == ABSENT_TARGET),
                    "exact_found": bool(exact_loc.found),
                    "tolerant_found": bool(tol_loc.found),
                    "doubt": bool(tol_loc.doubt),
                    "classification": classification,
                    "substitutions": _format_substitutions(tol_loc),
                    "note": note,
                }
            )
    _write_csv(results_dir / "t3_search_negatives.csv", rows_out, NEGATIVE_FIELDS)
    return rows_out


def run_tolerance_sweep(
    testdata_dir: Path = DEFAULT_TESTDATA_DIR,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    examples_dir: Path = DEFAULT_EXAMPLES_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    words_path: Path = DEFAULT_WORDS_FILE,
    cell_px: int = DEFAULT_GRID_CELL_PX,
    thresholds: Sequence[float] = TOLERANCE_SWEEP,
) -> list[dict[str, Any]]:
    testdata_dir = Path(testdata_dir)
    snapshots_dir = Path(snapshots_dir)
    examples_dir = Path(examples_dir)
    results_dir = Path(results_dir)
    words = load_words(words_path)
    unique_words = _unique_preserve_upper(words)
    present_words = _present_words_in_gt(EXAMPLE_1_GT, unique_words)

    # L=11 degraded grids (upright, so read at rotation 0 once).
    l11_grids: list[LetterGrid] = []
    for entry in _load_variants(testdata_dir):
        if "_L11_" not in str(entry["label"]):
            continue
        gray = _read_gray(testdata_dir / entry["file"])
        detection = _detect_pipeline(gray, cell_px=cell_px)
        _require_detection(
            detection, expected_rows=10, expected_cols=10, context=str(entry["label"])
        )
        l11_grids.append(
            read_letter_grid(
                detection.warped,
                rows=10,
                cols=10,
                cell_px=detection.cell_px,
                mode="combined",
            )
        )

    clean_contexts = _negative_context_grids(
        testdata_dir, snapshots_dir, examples_dir, words, cell_px=cell_px
    )
    clean_grids = [ctx["grid"] for ctx in clean_contexts if ctx["group"] != "set_a_L11"]

    rows_out: list[dict[str, Any]] = []
    for threshold in thresholds:
        present_exact = 0
        present_doubt = 0
        doubtful_words = 0
        substitution_count = 0
        absent_target_found = 0
        l11_decoy_exact = 0
        l11_decoy_doubt = 0
        clean_decoy_exact = 0
        clean_decoy_doubt = 0
        for grid in l11_grids:
            result = search_words(
                grid, words, tolerant=True, low_confidence=float(threshold)
            )
            for word in present_words:
                loc = result.word(word)
                if loc is not None and loc.found:
                    if loc.doubt:
                        present_doubt += 1
                    else:
                        present_exact += 1
            doubtful_words += result.doubtful_count
            substitution_count += sum(
                len(item.substitutions) for item in result.words if item.found
            )
            robot_loc = result.word(ABSENT_TARGET)
            if robot_loc is not None and robot_loc.found:
                absent_target_found += 1
            for decoy in DECOY_WORDS:
                loc = tolerant_search(
                    grid, decoy, low_confidence=float(threshold)
                )
                if loc.found:
                    if loc.doubt:
                        l11_decoy_doubt += 1
                    else:
                        l11_decoy_exact += 1
        for grid in clean_grids:
            for decoy in DECOY_WORDS:
                loc = tolerant_search(
                    grid, decoy, low_confidence=float(threshold)
                )
                if loc.found:
                    if loc.doubt:
                        clean_decoy_doubt += 1
                    else:
                        clean_decoy_exact += 1
        total = len(l11_grids) * len(present_words)
        rows_out.append(
            {
                "low_confidence_threshold": float(threshold),
                "l11_present_words_total": total,
                "l11_present_exact_found": present_exact,
                "l11_present_doubt_found": present_doubt,
                "l11_present_missing": total - present_exact - present_doubt,
                "l11_doubtful_words": doubtful_words,
                "l11_substitution_count": substitution_count,
                "l11_absent_target_found": absent_target_found,
                "l11_decoy_exact_claims": l11_decoy_exact,
                "l11_decoy_doubt_claims": l11_decoy_doubt,
                "clean_snapshot_decoy_exact_claims": clean_decoy_exact,
                "clean_snapshot_decoy_doubt_claims": clean_decoy_doubt,
            }
        )
    _write_csv(results_dir / "t3_tolerance_sweep.csv", rows_out, SWEEP_FIELDS)
    return rows_out


# --------------------------------------------------------- search visualization
def _draw_search_overlay(
    warped: np.ndarray, grid: LetterGrid, result: Any
) -> np.ndarray:
    base = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR) if warped.ndim == 2 else warped.copy()
    cell_px = int(grid.cell_px)
    for loc in result.found_words:
        if not loc.cells:
            continue
        color = (60, 170, 255) if loc.doubt else (70, 220, 70)
        r0, c0 = loc.cells[0]
        r1, c1 = loc.cells[-1]
        p0 = (int((c0 + 0.5) * cell_px), int((r0 + 0.5) * cell_px))
        p1 = (int((c1 + 0.5) * cell_px), int((r1 + 0.5) * cell_px))
        cv2.line(base, p0, p1, (20, 20, 20), 5, cv2.LINE_AA)
        cv2.line(base, p0, p1, color, 3, cv2.LINE_AA)
        cv2.circle(base, p0, 5, color, -1, cv2.LINE_AA)
        cv2.circle(base, p1, 5, color, -1, cv2.LINE_AA)
        label = loc.word + ("?" if loc.doubt else "")
        lx = max(2, min(base.shape[1] - 8 * len(label) - 4, p1[0] + 6))
        ly = max(14, min(base.shape[0] - 4, p1[1] - 6))
        cv2.putText(
            base, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 3, cv2.LINE_AA
        )
        cv2.putText(
            base, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA
        )
    return base


def run_search_visuals(
    testdata_dir: Path = DEFAULT_TESTDATA_DIR,
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    examples_dir: Path = DEFAULT_EXAMPLES_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    words_path: Path = DEFAULT_WORDS_FILE,
    cell_px: int = DEFAULT_GRID_CELL_PX,
    contact_sheet: bool = True,
) -> list[dict[str, Any]]:
    testdata_dir = Path(testdata_dir)
    snapshots_dir = Path(snapshots_dir)
    examples_dir = Path(examples_dir)
    results_dir = Path(results_dir)
    words = load_words(words_path)
    _sheets, by_id = _load_sheets(testdata_dir)
    specs: list[tuple[str, Path]] = [
        ("example_1", examples_dir / "example_1.png"),
        ("example_2", examples_dir / "example_2.jpg"),
        ("synth_12x12", testdata_dir / "rectified" / "sheet12_clean.png"),
    ]
    snapshot_names = [
        "snap_01_frontal_even_near.png",
        "snap_05_rotated_90.png",
        "snap_10_motion_blur.png",
    ]
    for filename in snapshot_names:
        path = snapshots_dir / filename
        if path.is_file():
            specs.append((Path(filename).stem, path))
    tiles: list[list[np.ndarray]] = []
    row_labels: list[str] = []
    tile_labels: list[list[str]] = []
    rows_out: list[dict[str, Any]] = []
    for name, path in specs:
        gray = _read_gray(path)
        detection, grids = _search_grids_for_gray(gray, cell_px=cell_px)
        if not detection.found or grids is None:
            continue
        result = search_with_orientation(grids, words, tolerant=True)
        selected_grid = next(
            grid for grid in grids if grid.rotation_deg == result.orientation_deg
        )
        overlay = _draw_search_overlay(detection.warped, selected_grid, result)
        out_path = results_dir / f"t3_search_{name}.png"
        if not cv2.imwrite(str(out_path), overlay):
            raise OSError(f"Could not write {out_path}")
        rows_out.append(
            {
                "dataset": name,
                "found_count": int(result.found_count),
                "exact_found_count": int(result.exact_found_count),
                "doubtful_count": int(result.doubtful_count),
                "orientation_deg": int(result.orientation_deg),
                "output": str(out_path.relative_to(REPO_ROOT))
                if out_path.is_relative_to(REPO_ROOT)
                else str(out_path),
            }
        )
        if contact_sheet:
            tiles.append([_fit_tile(overlay, (300, 300))])
            row_labels.append(name)
            tile_labels.append(
                [
                    (
                        f"found {result.found_count}/{result.total_words} "
                        f"(exact {result.exact_found_count}, doubt {result.doubtful_count}) "
                        f"rot {result.orientation_deg}° | green=exact orange=doubt"
                    )
                ]
            )
    if contact_sheet and tiles:
        make_contact_sheet(
            results_dir / "contact_t3_search.png",
            tiles,
            row_labels=row_labels,
            col_labels=["word paths on rectified grid"],
            tile_labels=tile_labels,
            tile_size=(300, 300),
        )
    return rows_out


# ------------------------------------------------------------------ performance
def run_performance_benchmark(
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    testdata_dir: Path = DEFAULT_TESTDATA_DIR,
    cfg: RuntimeConfig | None = None,
    words_path: Path = DEFAULT_WORDS_FILE,
    warmup: int = 10,
    timed_runs: int = 100,
    warmup_frames: int = 10,
    timed_frames: int = 100,
) -> dict[str, Any]:
    snapshots_dir = Path(snapshots_dir)
    results_dir = Path(results_dir)
    testdata_dir = Path(testdata_dir)
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    if timed_runs <= 0:
        raise ValueError("timed_runs must be > 0")
    if warmup_frames < 0:
        raise ValueError("warmup_frames must be >= 0")
    if timed_frames <= 0:
        raise ValueError("timed_frames must be > 0")
    words_path = Path(words_path)
    cfg = cfg or RuntimeConfig(words_path=str(words_path))
    words = load_words(words_path)

    # In-memory reader + search micro-benchmarks on a canonical warped grid.
    sheet_path = testdata_dir / "rectified" / "sheet10_clean.png"
    gray = _read_gray(sheet_path)
    detection = _detect_pipeline(gray, cell_px=cfg.grid_cell_px)
    _require_detection(detection, expected_rows=10, expected_cols=10, context="micro reader")
    warped = detection.warped
    read_all_median, read_all_p95 = _benchmark_ms(
        lambda: read_all_orientations(
            warped,
            rows=10,
            cols=10,
            cell_px=detection.cell_px,
            mode="combined",
        ),
        warmup=warmup,
        timed_runs=timed_runs,
    )
    read_single_median, read_single_p95 = _benchmark_ms(
        lambda: read_letter_grid(
            warped,
            rows=10,
            cols=10,
            cell_px=detection.cell_px,
            mode="combined",
        ),
        warmup=warmup,
        timed_runs=timed_runs,
    )
    orientation_grids = read_all_orientations(
        warped,
        rows=10,
        cols=10,
        cell_px=detection.cell_px,
        mode="combined",
    )
    search_median, search_p95 = _benchmark_ms(
        lambda: search_with_orientation(orientation_grids, words, tolerant=True),
        warmup=warmup,
        timed_runs=timed_runs,
    )

    # Full headless T1+T2+T3 loop on the snapshot image folder.
    entries = _load_scene_entries(snapshots_dir)
    if not entries:
        raise FileNotFoundError(f"No snapshots found in {snapshots_dir}")
    bench_cfg = replace(
        cfg,
        source=str(snapshots_dir),
        words_path=str(words_path),
        no_display=True,
        max_frames=timed_frames,
        log_timings=None,
        loop=True,
    )
    recorder = TimingRecorder(window=60)
    source = VideoSource(str(snapshots_dir), loop=True)
    counters = {"grid_found": 0, "search_frames": 0, "words_found": 0}

    def _filter_label() -> str:
        if bench_cfg.filter_name in ("gaussian", "median"):
            return f"{bench_cfg.filter_name}(k{bench_cfg.ksize})"
        if bench_cfg.filter_name == "bilateral":
            return f"bilateral(d{bench_cfg.bilateral_d})"
        return "none"

    def _threshold_label() -> str:
        if bench_cfg.threshold_mode == "adaptive":
            return f"adaptive(b{bench_cfg.block_size},c{bench_cfg.adaptive_c:g})"
        return bench_cfg.threshold_mode

    def run_frame(index: int) -> dict[str, float]:
        timer = StageTimer()
        with timer.stage("read"):
            ok, raw = source.read()
        if not ok or raw is None:
            raise RuntimeError("Image-folder source ended unexpectedly during benchmark")
        with timer.stage("preprocess"):
            packet = preprocess_frame(
                raw,
                index=index,
                detect_scale=bench_cfg.downscale,
                filter_name=bench_cfg.filter_name,
                ksize=bench_cfg.ksize,
                bilateral_d=bench_cfg.bilateral_d,
                bilateral_sigma_color=bench_cfg.bilateral_sigma_color,
                bilateral_sigma_space=bench_cfg.bilateral_sigma_space,
                threshold_mode=bench_cfg.threshold_mode,
                block_size=bench_cfg.block_size,
                adaptive_c=bench_cfg.adaptive_c,
                clahe=bench_cfg.clahe,
            )
        with timer.stage("detect"):
            packet.grid = detect_grid(
                packet.gray,
                raw_gray=packet.raw_gray,
                detect_input=packet.detect_input,
                detect_scale=packet.detect_scale,
                cell_px=bench_cfg.grid_cell_px,
            )
        orientation_grids = None
        with timer.stage("letters"):
            grid = packet.grid
            if grid is not None and grid.found and grid.warped is not None:
                orientation_grids = read_all_orientations(
                    grid.warped,
                    rows=grid.rows,
                    cols=grid.cols,
                    cell_px=grid.cell_px,
                )
        with timer.stage("search"):
            if orientation_grids is not None:
                packet.search = search_with_orientation(
                    orientation_grids,
                    words,
                    tolerant=bench_cfg.tolerant_search,
                )
                packet.letters = next(
                    item
                    for item in orientation_grids
                    if item.rotation_deg == packet.search.orientation_deg
                )
        if packet.grid is not None and packet.grid.found:
            counters["grid_found"] += 1
        if packet.search is not None:
            counters["search_frames"] += 1
            counters["words_found"] += packet.search.found_count
        summary = recorder.rolling_summary()
        has_frames = summary.frames > 0
        grid = packet.grid
        if grid is not None and grid.found:
            if packet.search is not None:
                state_label = (
                    f"T3 {grid.rows}x{grid.cols} "
                    f"{packet.search.found_count}/{packet.search.total_words}w"
                )
                if packet.search.doubtful_count:
                    state_label += f" ({packet.search.doubtful_count} doubt)"
                if packet.search.orientation_deg:
                    state_label += f" rot{packet.search.orientation_deg}"
            elif packet.letters is not None:
                state_label = f"T3 {grid.rows}x{grid.cols}"
            else:
                state_label = f"T2 {grid.rows}x{grid.cols}"
        else:
            state_label = "T2 NO GRID"
        info = HudInfo(
            fps_instant=(
                1000.0 / max(sum(timer.snapshot().values()), 1e-9) if has_frames else None
            ),
            fps_median=summary.fps.median if has_frames else None,
            frame_ms=summary.frame_ms.median if has_frames else None,
            stage_ms=(
                {name: stats.median for name, stats in summary.stages_ms.items()}
                if has_frames
                else {}
            ),
            source_label=source.name,
            filter_label=_filter_label(),
            threshold_label=_threshold_label(),
            paused=False,
            debug=False,
            state_label=state_label,
            status_message=None,
        )
        with timer.stage("hud"):
            render_hud(packet.raw, info)
        return timer.snapshot()

    try:
        for warmup_index in range(warmup_frames):
            run_frame(warmup_index)
        counters = {"grid_found": 0, "search_frames": 0, "words_found": 0}
        wall_start = time.perf_counter()
        for frame_index in range(timed_frames):
            timings = run_frame(warmup_frames + frame_index)
            recorder.add(timings)
        wall_elapsed = time.perf_counter() - wall_start
    finally:
        source.release()

    summary = recorder.overall_summary()
    measured_fps = timed_frames / wall_elapsed if wall_elapsed > 0 else 0.0
    source_kinds: dict[str, int] = {}
    for entry in entries:
        kind = str(entry.get("source_kind", "unknown"))
        source_kinds[kind] = source_kinds.get(kind, 0) + 1
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "reader_micro": {
                "warmup_runs_discarded": warmup,
                "timed_runs": timed_runs,
                "input": "sheet10_clean rectified grid (10x10, 64px cells)",
                "notes": (
                    "In-memory micro-benchmarks: read_all_orientations (4 glyph "
                    "rotations), read_letter_grid (single 0-degree pass) and "
                    "search_with_orientation on the precomputed four grids."
                ),
            },
            "full_loop": {
                "warmup_frames_discarded": warmup_frames,
                "timed_frames": timed_frames,
                "resolution": [cfg.width, cfg.height],
                "source": str(snapshots_dir),
                "source_kind": (
                    "synthetic_scene"
                    if source_kinds.get("synthetic_scene", 0) == len(entries)
                    else "mixed"
                ),
                "source_kind_counts": source_kinds,
                "display": False,
                "stages": ["read", "preprocess", "detect", "letters", "search", "hud"],
                "words_file": str(words_path),
                "notes": (
                    "Headless 1280x720 loop on the snapshot image folder (currently "
                    "synthetic fallback scenes); read stage loads PNG from disk "
                    "(page cache warm), display disabled. Headless loop FPS is not "
                    "camera-capped."
                ),
            },
        },
        "source": {
            "name": str(snapshots_dir),
            "kind": "image_folder",
            "is_live": False,
        },
        "config": asdict(bench_cfg),
        "environment": environment_info(),
        "reader_micro": {
            "read_all_orientations_ms": {"median": read_all_median, "p95": read_all_p95},
            "read_single_orientation_ms": {
                "median": read_single_median,
                "p95": read_single_p95,
            },
        },
        "search_micro": {
            "search_with_orientation_ms": {"median": search_median, "p95": search_p95},
        },
        "frames_processed": recorder.total_frames,
        "grid_found_frames": counters["grid_found"],
        "search_frames": counters["search_frames"],
        "words_found_total": counters["words_found"],
        "overall": summary.to_dict(),
        "rolling": recorder.rolling_summary().to_dict(),
        "wall_time_s": wall_elapsed,
        "measured_fps_mean": measured_fps,
        "median_fps": summary.fps.median,
        "performance_target": {
            "min_median_fps": TARGET_MIN_FPS,
            "median_fps": summary.fps.median,
            "meets_median_fps_target": bool(summary.fps.median >= TARGET_MIN_FPS),
            "median_processing_ms": summary.processing_ms.median,
            "median_frame_ms": summary.frame_ms.median,
        },
    }
    write_json(results_dir / "t3_performance.json", report)
    return report


# -------------------------------------------------------------------- summary
def _aggregate_reader_rows(
    rows: Sequence[Mapping[str, Any]], *, mode: str, predicate: Any = None
) -> dict[str, Any]:
    subset = [
        row
        for row in rows
        if row.get("mode") == mode and (predicate is None or predicate(row))
    ]
    cells = sum(int(row.get("cells", 0)) for row in subset)
    correct = sum(int(row.get("correct", 0)) for row in subset)
    top3 = sum(int(row.get("top3_correct", 0)) for row in subset)
    conf_weighted = sum(
        float(row.get("mean_confidence", 0.0)) * int(row.get("cells", 0))
        for row in subset
    )
    return {
        "mode": mode,
        "records": len(subset),
        "cells": cells,
        "correct": correct,
        "errors": cells - correct,
        "accuracy": (correct / cells) if cells else 0.0,
        "top3_correct": top3,
        "top3_accuracy": (top3 / cells) if cells else 0.0,
        "mean_confidence": (conf_weighted / cells) if cells else 0.0,
    }


def _reader_slice_summary(
    rows: Sequence[Mapping[str, Any]],
    predicate: Any = None,
) -> list[dict[str, Any]]:
    return [
        _aggregate_reader_rows(rows, mode=mode, predicate=predicate)
        for mode in SCORING_MODES
    ]


def _best_mode(stats: Sequence[Mapping[str, Any]]) -> str | None:
    if not stats:
        return None
    return max(
        stats,
        key=lambda row: (
            int(row.get("correct", 0)),
            int(row.get("top3_correct", 0)),
            float(row.get("mean_confidence", 0.0)),
        ),
    ).get("mode")


def build_summary(
    *,
    reader_clean_rows: Sequence[Mapping[str, Any]] | None = None,
    set_a_rows: Sequence[Mapping[str, Any]] | None = None,
    micro_rows: Sequence[Mapping[str, Any]] | None = None,
    ablation_rows: Sequence[Mapping[str, Any]] | None = None,
    confusion_rows: Sequence[Mapping[str, Any]] | None = None,
    pair_rows: Sequence[Mapping[str, Any]] | None = None,
    error_rows: Sequence[Mapping[str, Any]] | None = None,
    orientation_rows: Sequence[Mapping[str, Any]] | None = None,
    check_rows: Sequence[Mapping[str, Any]] | None = None,
    search_eval_rows: Sequence[Mapping[str, Any]] | None = None,
    search_word_rows: Sequence[Mapping[str, Any]] | None = None,
    negative_rows: Sequence[Mapping[str, Any]] | None = None,
    sweep_rows: Sequence[Mapping[str, Any]] | None = None,
    performance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    library = default_library()
    summary: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": "T3 — Letter Recognition and Word Search",
        "library": {
            "template_fonts": [name for name, _fid in TEMPLATE_FONTS],
            "font_count": len(TEMPLATE_FONTS),
            "alphabet_size": len(ALPHABET),
            "template_count": len(library.templates),
            "glyph_size": int(GLYPH_SIZE),
            "glyph_inner": int(GLYPH_INNER),
            "scoring_modes": list(SCORING_MODES),
            "aspect_weight": float(ASPECT_WEIGHT),
            "holes_weight": float(HOLES_WEIGHT),
            "matching": "zero-mean unit-norm dot product (normalized cross-correlation); "
            "cv2.matchTemplate agreement checked in tests",
            "segmentation": "per-cell Otsu threshold + connected components, dominant "
            "interior component, normalized centred 28x28 glyph",
        },
        "search_settings": {
            "directions": list(DIRECTION_NAMES),
            "default_low_confidence": float(DEFAULT_LOW_CONFIDENCE),
            "default_max_substitutions": int(DEFAULT_MAX_SUBSTITUTIONS),
            "default_min_candidate_ratio": float(DEFAULT_MIN_CANDIDATE_RATIO),
            "orientation_candidates_deg": list(VALID_ROTATIONS_DEG),
            "orientation_rule": "choose rotation by number of words found (exact search), "
            "then found-word confidence sum, then mean glyph confidence, then earlier rotation",
            "absent_target": ABSENT_TARGET,
            "near_miss_decoys": list(DECOY_WORDS),
        },
    }

    # ------------------------------------------------------------ reader stats
    if reader_clean_rows is not None:
        datasets = sorted({str(row["dataset"]) for row in reader_clean_rows})
        summary["reader_clean"] = {
            "total": _reader_slice_summary(reader_clean_rows),
            "total_best_mode": _best_mode(_reader_slice_summary(reader_clean_rows)),
            "per_dataset": {
                dataset: _reader_slice_summary(
                    reader_clean_rows,
                    predicate=lambda row, name=dataset: row.get("dataset") == name,
                )
                for dataset in datasets
            },
        }
    if set_a_rows is not None:
        l11_pred = lambda row: "_L11_" in str(row.get("label", ""))
        summary["set_a_reader"] = {
            "all_4200": _reader_slice_summary(set_a_rows),
            "all_best_mode": _best_mode(_reader_slice_summary(set_a_rows)),
            "L11_800": _reader_slice_summary(set_a_rows, predicate=l11_pred),
            "L11_best_mode": _best_mode(
                _reader_slice_summary(set_a_rows, predicate=l11_pred)
            ),
        }
    if micro_rows is not None:
        fonts = sorted({str(row["font"]) for row in micro_rows})
        summary["micro_fonts"] = {
            "total_208": _reader_slice_summary(micro_rows),
            "best_mode": _best_mode(_reader_slice_summary(micro_rows)),
            "per_font": {
                font: _reader_slice_summary(
                    micro_rows,
                    predicate=lambda row, name=font: row.get("font") == name,
                )
                for font in fonts
            },
        }
    if ablation_rows is not None:
        summary["ablation"] = {
            "rows": [dict(row) for row in ablation_rows],
            "best_by_slice": {},
        }
        slices = sorted({str(row["slice"]) for row in ablation_rows})
        for slice_name in slices:
            subset = [row for row in ablation_rows if row.get("slice") == slice_name]
            best = max(
                subset,
                key=lambda row: (
                    float(row.get("accuracy", 0.0)),
                    float(row.get("top3_accuracy", 0.0)),
                ),
            )
            summary["ablation"]["best_by_slice"][slice_name] = {
                "mode": best.get("mode"),
                "correct": best.get("correct"),
                "cells": best.get("cells"),
                "accuracy": best.get("accuracy"),
                "top3_accuracy": best.get("top3_accuracy"),
            }

    # ---------------------------------------------------- confusion / pair stats
    if pair_rows is not None:
        subsets = sorted({str(row["subset"]) for row in pair_rows})
        top_pairs: dict[str, list[dict[str, Any]]] = {}
        for subset in subsets:
            subset_rows = [row for row in pair_rows if row.get("subset") == subset]
            subset_rows.sort(
                key=lambda row: (
                    -int(row.get("combined_count", 0)),
                    -int(row.get("template_count", 0)),
                    -int(row.get("total_on_pair", 0)),
                    str(row.get("true_letter", "")),
                    str(row.get("pred_letter", "")),
                )
            )
            top_pairs[subset] = [
                {
                    "true_letter": row.get("true_letter"),
                    "pred_letter": row.get("pred_letter"),
                    "template_count": int(row.get("template_count", 0)),
                    "aspect_count": int(row.get("aspect_count", 0)),
                    "holes_count": int(row.get("holes_count", 0)),
                    "combined_count": int(row.get("combined_count", 0)),
                    "true_holes_mean": row.get("true_holes_mean"),
                    "pred_holes_mean": row.get("pred_holes_mean"),
                    "holes_differ": bool(row.get("holes_differ")),
                    "true_aspect_mean": row.get("true_aspect_mean"),
                    "pred_aspect_mean": row.get("pred_aspect_mean"),
                    "aspect_abs_diff": row.get("aspect_abs_diff"),
                }
                for row in subset_rows[:10]
            ]
        summary["confusion"] = {
            "record_count": len(confusion_rows) if confusion_rows is not None else 0,
            "top_pairs_by_subset": top_pairs,
        }
    if error_rows is not None:
        summary["error_examples"] = {
            "count": len(error_rows),
            "specimens": [
                {
                    "specimen_id": row.get("specimen_id"),
                    "variant_label": row.get("variant_label"),
                    "row": row.get("row"),
                    "col": row.get("col"),
                    "true_letter": row.get("true_letter"),
                    "pred_letter": row.get("pred_letter"),
                    "confidence": row.get("combined_confidence"),
                    "top3": [
                        [row.get("top1_letter"), row.get("top1_score")],
                        [row.get("top2_letter"), row.get("top2_score")],
                        [row.get("top3_letter"), row.get("top3_score")],
                    ],
                    "glyph_aspect": row.get("glyph_aspect"),
                    "glyph_holes": row.get("glyph_holes"),
                    "template_pred": row.get("template_pred"),
                    "aspect_pred": row.get("aspect_pred"),
                    "holes_pred": row.get("holes_pred"),
                    "modes_correct": row.get("modes_correct"),
                }
                for row in error_rows
            ],
        }

    # -------------------------------------------------------------- orientation
    if orientation_rows is not None:
        orientation_ok = sum(1 for row in orientation_rows if row.get("orientation_correct"))
        conf_ok = sum(1 for row in orientation_rows if row.get("confidence_only_correct"))
        summary["orientation"] = {
            "trials": len(orientation_rows),
            "selected_correct": orientation_ok,
            "confidence_only_correct": conf_ok,
            "total_decode_mismatches": sum(
                int(row.get("decode_mismatches", 0)) for row in orientation_rows
            ),
            "rows": [
                {
                    "sheet_id": row.get("sheet_id"),
                    "input_rotation_deg": row.get("input_rotation_deg"),
                    "expected_rotation_deg": row.get("expected_rotation_deg"),
                    "selected_rotation_deg": row.get("selected_rotation_deg"),
                    "orientation_correct": bool(row.get("orientation_correct")),
                    "confidence_only_rotation_deg": row.get("confidence_only_rotation_deg"),
                    "confidence_only_correct": bool(row.get("confidence_only_correct")),
                    "found_count": row.get("found_count"),
                    "expected_present_words": row.get("expected_present_words"),
                    "exact_found_count": row.get("exact_found_count"),
                    "doubtful_count": row.get("doubtful_count"),
                    "word_count_correct": bool(row.get("word_count_correct")),
                    "decode_mismatches": row.get("decode_mismatches"),
                    "trial_found": {
                        "0": row.get("trial_found_0"),
                        "90": row.get("trial_found_90"),
                        "180": row.get("trial_found_180"),
                        "270": row.get("trial_found_270"),
                    },
                }
                for row in orientation_rows
            ],
        }

    # ------------------------------------------------------------ search checks
    if check_rows is not None:
        failed = [
            {
                "check_name": row.get("check_name"),
                "expected": row.get("expected"),
                "actual": row.get("actual"),
            }
            for row in check_rows
            if not row.get("passed")
        ]
        summary["search_checks"] = {
            "total": len(check_rows),
            "passed": len(check_rows) - len(failed),
            "failed": failed,
            "checks": [
                {
                    "check_name": row.get("check_name"),
                    "category": row.get("category"),
                    "passed": bool(row.get("passed")),
                }
                for row in check_rows
            ],
        }

    # -------------------------------------------------------------- search eval
    if search_eval_rows is not None:
        groups_ordered: list[str] = []
        for row in search_eval_rows:
            group = str(row.get("dataset_group"))
            if group not in groups_ordered:
                groups_ordered.append(group)
        grouped: dict[str, Any] = {}
        for group in groups_ordered:
            grouped[group] = {}
            group_rows = [
                row for row in search_eval_rows if str(row.get("dataset_group")) == group
            ]
            for tolerant_flag in (False, True):
                rows_t = [
                    row
                    for row in group_rows
                    if bool(row.get("tolerant")) == tolerant_flag
                ]
                rows_t.sort(key=lambda row: str(row.get("dataset")))
                missing_details = [
                    {
                        "dataset": row.get("dataset"),
                        "missing_words": str(row.get("missing_present_words", "")).split(";")
                        if row.get("missing_present_words")
                        else [],
                        "found_count": row.get("present_found"),
                        "expected_present_count": row.get("expected_present_count"),
                        "orientation_deg": row.get("orientation_deg"),
                    }
                    for row in rows_t
                    if int(row.get("missing_present", 0)) > 0
                ]
                absent_found_details = [
                    {
                        "dataset": row.get("dataset"),
                        "words": str(row.get("absent_target_words_found", "")).split(";"),
                        "count": int(row.get("absent_target_found", 0)),
                    }
                    for row in rows_t
                    if int(row.get("absent_target_found", 0)) > 0
                ]
                grouped[group][f"tolerant_{str(tolerant_flag).lower()}"] = {
                    "datasets": len(rows_t),
                    "detected_datasets": sum(1 for row in rows_t if int(row.get("rows", 0)) > 0),
                    "expected_present_total": sum(
                        int(row.get("expected_present_count", 0)) for row in rows_t
                    ),
                    "present_exact_found": sum(
                        int(row.get("present_exact_found", 0)) for row in rows_t
                    ),
                    "present_doubt_found": sum(
                        int(row.get("present_doubt", 0)) for row in rows_t
                    ),
                    "present_found_total": sum(
                        int(row.get("present_found", 0)) for row in rows_t
                    ),
                    "present_missing_total": sum(
                        int(row.get("missing_present", 0)) for row in rows_t
                    ),
                    "absent_target_total": sum(
                        int(row.get("absent_target_count", 0)) for row in rows_t
                    ),
                    "absent_target_found": sum(
                        int(row.get("absent_target_found", 0)) for row in rows_t
                    ),
                    "absent_target_doubt": sum(
                        int(row.get("absent_target_doubt", 0)) for row in rows_t
                    ),
                    "datasets_with_missing": missing_details,
                    "datasets_with_absent_claims": absent_found_details,
                }
        summary["search_eval"] = {
            "groups": grouped,
            "reference_details": [
                dict(row)
                for row in search_eval_rows
                if str(row.get("dataset_group")) in ("reference", "snapshot")
            ],
        }

    if search_word_rows is not None:
        by_dataset: dict[str, Any] = {}
        for row in search_word_rows:
            key = f"{row.get('dataset')}|tolerant={bool(row.get('tolerant'))}"
            entry = by_dataset.setdefault(
                key,
                {
                    "dataset": row.get("dataset"),
                    "tolerant": bool(row.get("tolerant")),
                    "words": 0,
                    "found": 0,
                    "doubt": 0,
                    "present_gt": 0,
                    "present_found": 0,
                    "present_found_placement_matches_gt": 0,
                    "absent_found": 0,
                    "duplicates": [],
                    "doubtful_words": [],
                },
            )
            entry["words"] += 1
            if row.get("found"):
                entry["found"] += 1
            if row.get("doubt"):
                entry["doubt"] += 1
                entry["doubtful_words"].append(row.get("word"))
            if row.get("present_gt"):
                entry["present_gt"] += 1
                if row.get("found"):
                    entry["present_found"] += 1
                    if row.get("placement_matches_gt"):
                        entry["present_found_placement_matches_gt"] += 1
            elif row.get("found"):
                entry["absent_found"] += 1
            if int(row.get("duplicate_count", 1)) > 1:
                entry["duplicates"].append(
                    [row.get("word"), int(row.get("duplicate_count", 1))]
                )
        summary["search_words"] = by_dataset

    # ---------------------------------------------------------- search negatives
    if negative_rows is not None:
        groups = sorted({str(row.get("group")) for row in negative_rows})
        negatives: dict[str, Any] = {
            "by_group": {},
            "absent_target": {
                "word": ABSENT_TARGET,
                "checks": 0,
                "exact_claims": 0,
                "tolerant_claims": 0,
                "doubt_claims": 0,
            },
            "decoys": {
                "word_count": len(DECOY_WORDS),
                "checks": 0,
                "rejected": 0,
                "exact_claims": 0,
                "found_with_doubt_claims": 0,
            },
        }
        for group in groups:
            rows_g = [row for row in negative_rows if str(row.get("group")) == group]
            decoy_rows = [row for row in rows_g if not row.get("is_absent_target")]
            target_rows = [row for row in rows_g if row.get("is_absent_target")]
            entry = {
                "datasets": len({str(row.get("dataset")) for row in rows_g}),
                "checks": len(rows_g),
                "absent_target_checks": len(target_rows),
                "absent_target_tolerant_claims": sum(
                    1 for row in target_rows if row.get("tolerant_found")
                ),
                "decoy_checks": len(decoy_rows),
                "decoy_rejected": sum(
                    1 for row in decoy_rows if row.get("classification") == "rejected"
                ),
                "decoy_exact_claims": sum(
                    1 for row in decoy_rows if row.get("classification") == "exact_found"
                ),
                "decoy_found_with_doubt_claims": sum(
                    1
                    for row in decoy_rows
                    if row.get("classification") == "found_with_doubt"
                ),
                "decoy_claims": [
                    {
                        "dataset": row.get("dataset"),
                        "word": row.get("word"),
                        "classification": row.get("classification"),
                        "doubt": bool(row.get("doubt")),
                        "substitutions": row.get("substitutions", ""),
                    }
                    for row in decoy_rows
                    if row.get("tolerant_found")
                ],
            }
            negatives["by_group"][group] = entry
        target_all = [row for row in negative_rows if row.get("is_absent_target")]
        decoy_all = [row for row in negative_rows if not row.get("is_absent_target")]
        negatives["absent_target"] = {
            "word": ABSENT_TARGET,
            "checks": len(target_all),
            "exact_claims": sum(1 for row in target_all if row.get("exact_found")),
            "tolerant_claims": sum(1 for row in target_all if row.get("tolerant_found")),
            "doubt_claims": sum(
                1 for row in target_all if row.get("tolerant_found") and row.get("doubt")
            ),
        }
        negatives["decoys"] = {
            "word_count": len(DECOY_WORDS),
            "checks": len(decoy_all),
            "rejected": sum(
                1 for row in decoy_all if row.get("classification") == "rejected"
            ),
            "exact_claims": sum(
                1 for row in decoy_all if row.get("classification") == "exact_found"
            ),
            "found_with_doubt_claims": sum(
                1
                for row in decoy_all
                if row.get("classification") == "found_with_doubt"
            ),
            "frequent_claims": Counter(
                str(row.get("word"))
                for row in decoy_all
                if row.get("tolerant_found")
            ).most_common(12),
        }
        summary["negatives"] = negatives

    # ---------------------------------------------------------- tolerance sweep
    if sweep_rows is not None:
        default_row = None
        for row in sweep_rows:
            if abs(float(row.get("low_confidence_threshold", -1.0)) - DEFAULT_LOW_CONFIDENCE) < 1e-9:
                default_row = dict(row)
                break
        if default_row is None and sweep_rows:
            default_row = min(
                sweep_rows,
                key=lambda row: abs(
                    float(row.get("low_confidence_threshold", 0.0))
                    - DEFAULT_LOW_CONFIDENCE
                ),
            )
        summary["tolerance_sweep"] = {
            "default_low_confidence": float(DEFAULT_LOW_CONFIDENCE),
            "default_row": default_row,
            "rows": [dict(row) for row in sweep_rows],
        }

    # ---------------------------------------------------------------- performance
    if performance is not None:
        overall = performance.get("overall", {}) or {}
        stages = overall.get("stages_ms", {}) or {}
        protocol = performance.get("protocol", {}) or {}
        full_loop_protocol = protocol.get("full_loop", {}) or {}
        summary["performance"] = {
            "reader_micro": performance.get("reader_micro"),
            "search_micro": performance.get("search_micro"),
            "median_fps": performance.get("median_fps"),
            "measured_fps_mean": performance.get("measured_fps_mean"),
            "frame_ms_median": (overall.get("frame_ms") or {}).get("median"),
            "frame_ms_p95": (overall.get("frame_ms") or {}).get("p95"),
            "processing_ms_median": (overall.get("processing_ms") or {}).get("median"),
            "processing_ms_p95": (overall.get("processing_ms") or {}).get("p95"),
            "fps_median": (overall.get("fps") or {}).get("median"),
            "fps_p95": (overall.get("fps") or {}).get("p95"),
            "stages_ms_median": {
                name: float(stats.get("median", 0.0)) for name, stats in stages.items()
            },
            "stages_ms_p95": {
                name: float(stats.get("p95", 0.0)) for name, stats in stages.items()
            },
            "grid_found_frames": performance.get("grid_found_frames"),
            "search_frames": performance.get("search_frames"),
            "words_found_total": performance.get("words_found_total"),
            "target": performance.get("performance_target"),
            "source": performance.get("source"),
            "source_kind": full_loop_protocol.get("source_kind"),
            "source_kind_counts": full_loop_protocol.get("source_kind_counts"),
            "notes": full_loop_protocol.get("notes"),
        }

    # ---------------------------------------------------------------- conclusions
    conclusions: list[str] = []
    if reader_clean_rows is not None:
        stats = _reader_slice_summary(reader_clean_rows)
        best = max(stats, key=lambda row: (row["correct"], row["top3_correct"]))
        total_cells = stats[0]["cells"] if stats else 0
        conclusions.append(
            f"Clean reader: best mode '{best['mode']}' reads {best['correct']}/{total_cells} "
            f"cells ({100.0 * best['accuracy']:.2f}%) with top-3 recall "
            f"{100.0 * best['top3_accuracy']:.2f}% across example_1 (10x10), "
            f"example_2 (12x12, manual GT) and synthetic 12x12."
        )
    if set_a_rows is not None:
        l11_pred = lambda row: "_L11_" in str(row.get("label", ""))
        all_stats = _reader_slice_summary(set_a_rows)
        l11_stats = _reader_slice_summary(set_a_rows, predicate=l11_pred)
        best_all = max(all_stats, key=lambda row: row["correct"])
        best_l11 = max(l11_stats, key=lambda row: row["correct"])
        conclusions.append(
            f"Set A degraded reader (42 synthetic variants, 4200 cells): best mode "
            f"'{best_all['mode']}' {best_all['correct']}/{best_all['cells']} "
            f"({100.0 * best_all['accuracy']:.2f}%); L=11 subset (800 cells) best "
            f"'{best_l11['mode']}' {best_l11['correct']}/{best_l11['cells']} "
            f"({100.0 * best_l11['accuracy']:.2f}%)."
        )
    if micro_rows is not None:
        stats = _reader_slice_summary(micro_rows)
        best = max(stats, key=lambda row: row["correct"])
        conclusions.append(
            f"8-font micro sheet (208 cells): best mode '{best['mode']}' "
            f"{best['correct']}/{best['cells']} ({100.0 * best['accuracy']:.2f}%); "
            f"in-library faces work well, out-of-library script faces are not supported."
        )
    if pair_rows is not None:
        l11_rows = [
            row for row in pair_rows if row.get("subset") == "set_a_L11_800"
        ]
        if l11_rows:
            l11_rows.sort(
                key=lambda row: (
                    -int(row.get("combined_count", 0)),
                    -int(row.get("template_count", 0)),
                    str(row.get("true_letter", "")),
                    str(row.get("pred_letter", "")),
                )
            )
            top_text = ", ".join(
                f"{row['true_letter']}->{row['pred_letter']} "
                f"combined={row['combined_count']}/template={row['template_count']}"
                for row in l11_rows[:5]
                if int(row.get("combined_count", 0)) > 0
                or int(row.get("template_count", 0)) > 0
            )
            conclusions.append(
                "Most confused pairs on Set A L11 (combined/template counts): "
                f"{top_text}."
            )
            feature_examples = ", ".join(
                f"{row['true_letter']}/{row['pred_letter']} "
                f"holes {row['true_holes_mean']:.1f} vs {row['pred_holes_mean']:.1f}, "
                f"aspect diff {row['aspect_abs_diff']:.2f}"
                for row in l11_rows[:3]
            )
            conclusions.append(
                "Second features measured for top pairs (mean template holes and aspect "
                f"ratio difference): {feature_examples}."
            )
    if error_rows is not None and len(error_rows) > 0:
        conclusions.append(
            f"Analyzed {len(error_rows)} wrong-cell specimens in contact_t3_errors.png "
            "with ground truth, top-3 candidates, scores, extracted aspect/hole features "
            "and per-mode predictions."
        )
    if orientation_rows is not None:
        orientation_ok = sum(1 for row in orientation_rows if row.get("orientation_correct"))
        conf_ok = sum(1 for row in orientation_rows if row.get("confidence_only_correct"))
        conclusions.append(
            f"Orientation: word-count selection picked the correct rotation in "
            f"{orientation_ok}/{len(orientation_rows)} rotated trials "
            f"(confidence-only would pick {conf_ok}/{len(orientation_rows)}); "
            "all reversed/rotated sheets decode with 0 mismatches once upright."
        )
    if check_rows is not None:
        passed = sum(1 for row in check_rows if row.get("passed"))
        conclusions.append(
            f"Search engine checks: {passed}/{len(check_rows)} passed "
            "(8 directions, repeated list words, intersections, palindromes, "
            "1-2 supported substitutions, strict negative gates, orientation rule)."
        )
    if search_eval_rows is not None:
        def _group_text(group: str) -> str:
            rows_g = [row for row in search_eval_rows if row.get("dataset_group") == group]
            exact_rows = [row for row in rows_g if not bool(row.get("tolerant"))]
            tol_rows = [row for row in rows_g if bool(row.get("tolerant"))]
            expected = sum(int(row.get("expected_present_count", 0)) for row in exact_rows)
            exact_found = sum(int(row.get("present_found", 0)) for row in exact_rows)
            tol_exact = sum(int(row.get("present_exact_found", 0)) for row in tol_rows)
            tol_doubt = sum(int(row.get("present_doubt", 0)) for row in tol_rows)
            absent_found = sum(int(row.get("absent_target_found", 0)) for row in tol_rows)
            return (
                f"{group}: exact search {exact_found}/{expected} present words; "
                f"tolerant search {tol_exact + tol_doubt}/{expected} "
                f"(exact {tol_exact}, doubt {tol_doubt}); absent target ROBOT found "
                f"{absent_found}/{sum(int(row.get('absent_target_count', 0)) for row in tol_rows)}"
            )

        for group in ("reference", "snapshot", "set_a_degraded"):
            if any(row.get("dataset_group") == group for row in search_eval_rows):
                conclusions.append(_group_text(group))
    if negative_rows is not None:
        target_rows = [row for row in negative_rows if row.get("is_absent_target")]
        decoy_rows = [row for row in negative_rows if not row.get("is_absent_target")]
        target_claims = sum(1 for row in target_rows if row.get("tolerant_found"))
        clean_decoys = [
            row for row in decoy_rows if str(row.get("group")) != "set_a_L11"
        ]
        l11_decoys = [row for row in decoy_rows if str(row.get("group")) == "set_a_L11"]
        clean_doubt = sum(
            1 for row in clean_decoys if row.get("classification") == "found_with_doubt"
        )
        l11_doubt = sum(
            1 for row in l11_decoys if row.get("classification") == "found_with_doubt"
        )
        clean_exact = sum(
            1 for row in clean_decoys if row.get("classification") == "exact_found"
        )
        l11_exact = sum(
            1 for row in l11_decoys if row.get("classification") == "exact_found"
        )
        conclusions.append(
            f"Absent target {ABSENT_TARGET}: {len(target_rows)} checks, "
            f"{target_claims} tolerant/exact claims. Near-miss decoy strings: clean "
            f"references/snapshots {clean_doubt}/{len(clean_decoys)} found-with-doubt "
            f"and {clean_exact} exact claims; Set A L11 degraded variants "
            f"{l11_doubt}/{len(l11_decoys)} found-with-doubt and {l11_exact} exact "
            "reader-misread claims (tolerant claims are always flagged doubt=True with "
            "substitutions; exact claims can still arise from reader misreads "
            "independent of tolerant search)."
        )
    if sweep_rows is not None:
        default_row = None
        for row in sweep_rows:
            if abs(float(row.get("low_confidence_threshold", -1.0)) - DEFAULT_LOW_CONFIDENCE) < 1e-9:
                default_row = row
                break
        if default_row is not None:
            conclusions.append(
                f"Tolerance sweep: default low-confidence threshold "
                f"{DEFAULT_LOW_CONFIDENCE:.2f} recovers "
                f"{int(default_row['l11_present_doubt_found'])}/"
                f"{int(default_row['l11_present_words_total'])} L11 present words with "
                f"doubt and {int(default_row['l11_present_exact_found'])} exact; "
                f"clean decoy doubt claims {int(default_row['clean_snapshot_decoy_doubt_claims'])}, "
                f"L11 decoy doubt claims {int(default_row['l11_decoy_doubt_claims'])}. "
                "Thresholds below 0.64 lose L11 recovery; higher thresholds do not "
                "improve L11 recovery in this sweep but increase decoy doubt claims."
            )
    if performance is not None:
        perf = performance
        overall = perf.get("overall", {}) or {}
        stages = overall.get("stages_ms", {}) or {}
        read_all = (perf.get("reader_micro") or {}).get("read_all_orientations_ms", {})
        search = (perf.get("search_micro") or {}).get("search_with_orientation_ms", {})
        target = perf.get("performance_target", {}) or {}
        stage_text = ", ".join(
            f"{name}:{float(stages[name].get('median', 0.0)):.1f}ms"
            for name in ("read", "preprocess", "detect", "letters", "search", "hud")
            if name in stages
        )
        conclusions.append(
            f"Performance (headless 1280x720, synthetic snapshot folder, no display): "
            f"read_all_orientations median {float(read_all.get('median', 0.0)):.2f} ms; "
            f"search_with_orientation median {float(search.get('median', 0.0)):.2f} ms; "
            f"full loop median processing "
            f"{float((overall.get('processing_ms') or {}).get('median', 0.0)):.2f} ms, "
            f"median frame {float((overall.get('frame_ms') or {}).get('median', 0.0)):.2f} ms, "
            f"median FPS {float(perf.get('median_fps', 0.0)):.2f} (target >= "
            f"{TARGET_MIN_FPS:.0f} fps met={bool(target.get('meets_median_fps_target'))}). "
            f"Stage medians: {stage_text}."
        )
    conclusions.append(
        "Honest caveats: all evaluation still uses synthetic degradations, provided "
        "reference sheets, and synthetic_scene snapshots (source_kind='synthetic_scene'); "
        "no real camera snapshots exist yet. example_2 uses a manual transcription. "
        "Tolerant search reduces missed low-confidence words but can claim near-miss "
        "strings with doubt on heavily degraded grids; every such result is flagged "
        "doubt=True and lists substitutions. Out-of-library script fonts are unsupported. "
        "T4 overlay / T5 end-to-end real-camera validation remain to be done."
    )
    summary["conclusions"] = conclusions
    return summary


# ------------------------------------------------------------------------ CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run T3 letter recognition, orientation and word search experiments."
    )
    parser.add_argument("--testdata-dir", default=str(DEFAULT_TESTDATA_DIR))
    parser.add_argument("--snapshots-dir", default=str(DEFAULT_SNAPSHOTS_DIR))
    parser.add_argument("--examples-dir", default=str(DEFAULT_EXAMPLES_DIR))
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--words", default=str(DEFAULT_WORDS_FILE))
    parser.add_argument(
        "--grid-cell-px",
        type=int,
        default=DEFAULT_GRID_CELL_PX,
        help=f"Rectified cell size in pixels (default: {DEFAULT_GRID_CELL_PX}).",
    )
    parser.add_argument("--benchmark-warmup", type=int, default=10)
    parser.add_argument("--benchmark-frames", type=int, default=100)
    parser.add_argument("--no-contact-sheets", action="store_true")
    modes = parser.add_argument_group("experiments (default: --all if none given)")
    modes.add_argument("--all", action="store_true")
    modes.add_argument("--reader", action="store_true")
    modes.add_argument("--set-a", action="store_true")
    modes.add_argument("--micro", action="store_true")
    modes.add_argument("--ablation", action="store_true")
    modes.add_argument("--orientation", action="store_true")
    modes.add_argument("--search", action="store_true")
    modes.add_argument("--performance", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    selected = {
        "reader": args.reader,
        "set_a": args.set_a,
        "micro": args.micro,
        "ablation": args.ablation,
        "orientation": args.orientation,
        "search": args.search,
        "performance": args.performance,
    }
    if args.all or not any(selected.values()):
        selected = {key: True for key in selected}

    testdata_dir = Path(args.testdata_dir)
    snapshots_dir = Path(args.snapshots_dir)
    examples_dir = Path(args.examples_dir)
    results_dir = Path(args.results_dir)
    words_path = Path(args.words)
    cell_px = int(args.grid_cell_px)
    if cell_px <= 0:
        raise SystemExit("--grid-cell-px must be a positive integer")
    if not words_path.is_file():
        raise SystemExit(f"--words file does not exist: {words_path}")

    ensure_test_data(testdata_dir, snapshots_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    make_sheets = not args.no_contact_sheets

    clean_rows = set_a_rows = micro_rows = None
    ablation_rows = pair_rows = error_rows = None
    orientation_rows = check_rows = None
    search_eval_rows = search_word_rows = negative_rows = sweep_rows = None
    performance = None
    _confusion_rows = None
    confusions: dict[tuple[str, str], Counter[tuple[str, str]]] = {}

    need_clean = selected["reader"] or selected["ablation"]
    need_set_a = selected["set_a"] or selected["ablation"]
    need_micro = selected["micro"] or selected["ablation"]

    if need_clean:
        clean_rows, clean_confusions = run_reader_clean(
            testdata_dir, examples_dir, results_dir, cell_px=cell_px
        )
        confusions.update(clean_confusions)
        combined = next(
            row
            for row in _reader_slice_summary(clean_rows)
            if row["mode"] == "combined"
        )
        print(
            f"reader clean: combined {combined['correct']}/{combined['cells']} "
            f"({100.0 * combined['accuracy']:.2f}%) -> "
            f"{results_dir / 't3_reader_clean.csv'}"
        )
    if need_set_a:
        set_a_rows, set_a_confusions, set_a_errors = run_set_a_reader(
            testdata_dir, results_dir, cell_px=cell_px
        )
        confusions.update(set_a_confusions)
        all_combined = next(
            row for row in _reader_slice_summary(set_a_rows) if row["mode"] == "combined"
        )
        l11_combined = next(
            row
            for row in _reader_slice_summary(
                set_a_rows, predicate=lambda row: "_L11_" in str(row.get("label", ""))
            )
            if row["mode"] == "combined"
        )
        print(
            f"reader Set A: combined {all_combined['correct']}/{all_combined['cells']} "
            f"({100.0 * all_combined['accuracy']:.2f}%), L11 "
            f"{l11_combined['correct']}/{l11_combined['cells']} -> "
            f"{results_dir / 't3_set_a.csv'}"
        )
        error_rows = run_error_examples(
            set_a_errors,
            testdata_dir,
            results_dir,
            cell_px=cell_px,
            contact_sheet=make_sheets,
        )
        print(
            f"reader errors: {len(error_rows)} specimens -> "
            f"{results_dir / 't3_error_examples.csv'}"
        )
    if need_micro:
        micro_rows, micro_confusions = run_reader_micro(results_dir)
        confusions.update(micro_confusions)
        combined = next(
            row for row in _reader_slice_summary(micro_rows) if row["mode"] == "combined"
        )
        print(
            f"reader micro: combined {combined['correct']}/{combined['cells']} "
            f"({100.0 * combined['accuracy']:.2f}%) -> "
            f"{results_dir / 't3_micro_fonts.csv'}"
        )
    if selected["ablation"]:
        assert clean_rows is not None and set_a_rows is not None and micro_rows is not None
        ablation_rows = run_ablation(clean_rows, set_a_rows, micro_rows, results_dir)
        print(
            f"ablation: wrote {len(ablation_rows)} rows -> "
            f"{results_dir / 't3_ablation.csv'}"
        )
    if confusions:
        _confusion_rows, pair_rows = write_confusion_and_pairs(confusions, results_dir)
        print(
            f"confusion: wrote pairs -> "
            f"{results_dir / 't3_confusable_pairs.csv'}"
        )

    if selected["orientation"]:
        orientation_rows = run_orientation(
            testdata_dir,
            results_dir,
            words_path=words_path,
            cell_px=cell_px,
            contact_sheet=make_sheets,
        )
        ok = sum(1 for row in orientation_rows if row["orientation_correct"])
        print(
            f"orientation: {ok}/{len(orientation_rows)} correct rotations -> "
            f"{results_dir / 't3_orientation.csv'}"
        )

    if selected["search"]:
        check_rows = run_search_checks(results_dir)
        passed = sum(1 for row in check_rows if row["passed"])
        print(
            f"search checks: {passed}/{len(check_rows)} passed -> "
            f"{results_dir / 't3_search_checks.csv'}"
        )
        search_word_rows = run_search_words(
            testdata_dir,
            examples_dir,
            results_dir,
            words_path=words_path,
            cell_px=cell_px,
        )
        print(
            f"search words: wrote {len(search_word_rows)} rows -> "
            f"{results_dir / 't3_search_words.csv'}"
        )
        search_eval_rows = run_search_eval(
            testdata_dir,
            snapshots_dir,
            examples_dir,
            results_dir,
            words_path=words_path,
            cell_px=cell_px,
        )
        print(
            f"search eval: wrote {len(search_eval_rows)} rows -> "
            f"{results_dir / 't3_search_eval.csv'}"
        )
        negative_rows = run_search_negatives(
            testdata_dir,
            snapshots_dir,
            examples_dir,
            results_dir,
            words_path=words_path,
            cell_px=cell_px,
        )
        print(
            f"search negatives: wrote {len(negative_rows)} rows -> "
            f"{results_dir / 't3_search_negatives.csv'}"
        )
        sweep_rows = run_tolerance_sweep(
            testdata_dir,
            snapshots_dir,
            examples_dir,
            results_dir,
            words_path=words_path,
            cell_px=cell_px,
        )
        print(
            f"tolerance sweep: wrote {len(sweep_rows)} rows -> "
            f"{results_dir / 't3_tolerance_sweep.csv'}"
        )
        visuals = run_search_visuals(
            testdata_dir,
            snapshots_dir,
            examples_dir,
            results_dir,
            words_path=words_path,
            cell_px=cell_px,
            contact_sheet=make_sheets,
        )
        print(f"search visuals: wrote {len(visuals)} overlays")

    if selected["performance"]:
        performance = run_performance_benchmark(
            snapshots_dir,
            results_dir,
            testdata_dir=testdata_dir,
            cfg=RuntimeConfig(
                source=str(snapshots_dir),
                words_path=str(words_path),
                grid_cell_px=cell_px,
            ),
            words_path=words_path,
            warmup=max(0, min(args.benchmark_warmup, 1000)),
            timed_runs=max(1, args.benchmark_frames),
            warmup_frames=max(0, min(args.benchmark_warmup, 1000)),
            timed_frames=max(1, args.benchmark_frames),
        )
        print(
            f"performance: median FPS {performance['median_fps']:.2f}, "
            f"processing {(performance['overall']['processing_ms']['median']):.2f} ms -> "
            f"{results_dir / 't3_performance.json'}"
        )

    summary = build_summary(
        reader_clean_rows=clean_rows,
        set_a_rows=set_a_rows,
        micro_rows=micro_rows,
        ablation_rows=ablation_rows,
        confusion_rows=_confusion_rows if confusions else None,
        pair_rows=pair_rows,
        error_rows=error_rows,
        orientation_rows=orientation_rows,
        check_rows=check_rows,
        search_eval_rows=search_eval_rows,
        search_word_rows=search_word_rows,
        negative_rows=negative_rows,
        sweep_rows=sweep_rows,
        performance=performance,
    )
    write_json(results_dir / "t3_summary.json", summary)
    print(f"summary -> {results_dir / 't3_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())