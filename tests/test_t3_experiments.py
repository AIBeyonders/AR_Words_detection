"""Tests for the T3 experiment runner (reader, orientation, search, summary)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from ar_wordsearch.reader import LetterCandidate, LetterCell, LetterGrid
from experiments import run_t3_experiments as runner


def _cell(row: int, col: int, letter: str, confidence: float, candidates) -> LetterCell:
    return LetterCell(
        row=row,
        col=col,
        letter=letter,
        confidence=confidence,
        candidates=tuple(LetterCandidate(letter=ch, score=score) for ch, score in candidates),
    )


def test_evaluate_grid_letters_metrics_confusion_and_top3():
    grid = LetterGrid(
        rows=2,
        cols=2,
        cells=(
            _cell(0, 0, "A", 0.9, [("A", 0.9), ("B", 0.5)]),
            _cell(0, 1, "X", 0.4, [("X", 0.4), ("B", 0.35), ("C", 0.2)]),
            _cell(1, 0, "C", 0.8, [("C", 0.8)]),
            _cell(1, 1, "D", 0.7, [("D", 0.7)]),
        ),
    )
    metrics, confusion, errors = runner._evaluate_grid_letters(
        grid, ["AB", "CD"], collect_errors=True
    )
    assert metrics["cells"] == 4
    assert metrics["correct"] == 3
    assert metrics["errors"] == 1
    assert abs(metrics["accuracy"] - 0.75) < 1e-12
    # B is rank 2 at (0, 1), so top-3 recall is 4/4.
    assert metrics["top3_correct"] == 4
    assert metrics["top3_accuracy"] == 1.0
    assert metrics["wrong_mean_confidence"] == 0.4
    assert confusion[("B", "X")] == 1
    assert confusion[("A", "A")] == 1
    assert len(errors) == 1
    err = errors[0]
    assert (err["row"], err["col"]) == (0, 1)
    assert err["true_letter"] == "B" and err["pred_letter"] == "X"
    assert [item[0] for item in err["top3"]] == ["X", "B", "C"]

    wrong_shape = "AB"
    try:
        runner._evaluate_grid_letters(grid, [wrong_shape])
    except ValueError:
        pass
    else:  # pragma: no cover - must reject mismatched GT shape
        raise AssertionError("mismatched GT shape should raise ValueError")


def test_rotate_rows_clockwise_and_make_grid_helpers():
    rows = ["ABC", "DEF", "GHI"]
    assert runner._rotate_rows_clockwise(rows, 0) == ("ABC", "DEF", "GHI")
    assert runner._rotate_rows_clockwise(rows, 1) == ("GDA", "HEB", "IFC")
    assert runner._rotate_rows_clockwise(rows, 2) == ("IHG", "FED", "CBA")
    assert runner._rotate_rows_clockwise(rows, 3) == ("CFI", "BEH", "ADG")

    grid = runner._make_grid(
        ["CAT"],
        letters_override={(0, 1): "V"},
        confidences_override={(0, 1): 0.55},
        candidates_override={(0, 1): [("V", 0.55), ("A", 0.50)]},
    )
    assert grid.rows == 1 and grid.cols == 3
    assert grid.cell(0, 0).confidence == 0.9
    cell = grid.cell(0, 1)
    assert cell.letter == "V" and cell.confidence == 0.55
    assert [cand.letter for cand in cell.candidates] == ["V", "A"]
    assert [cand.letter for cand in grid.cell(0, 2).candidates] == ["T", "X", "Z"]


def test_select_error_specimens_prefers_l11_and_unique_pairs():
    errors = [
        {
            "true_letter": "B",
            "pred_letter": "W",
            "variant_label": "motion_blur_L11_a0",
            "row": 1,
            "col": 2,
        },
        {
            "true_letter": "B",
            "pred_letter": "W",
            "variant_label": "motion_blur_L11_a45",
            "row": 3,
            "col": 4,
        },
        {
            "true_letter": "A",
            "pred_letter": "Z",
            "variant_label": "gaussian_s5",
            "row": 0,
            "col": 0,
        },
        {
            "true_letter": "C",
            "pred_letter": "Q",
            "variant_label": "motion_blur_L11_a0",
            "row": 0,
            "col": 1,
        },
    ]
    selected = runner._select_error_specimens(errors, limit=3)
    pairs = [(row["true_letter"], row["pred_letter"]) for row in selected]
    assert len(selected) == 3
    assert len(set(pairs)) == 3
    # Pairs with L=11 examples come first; clean-only pairs last.
    assert pairs[-1] == ("A", "Z")
    by_pair = {(row["true_letter"], row["pred_letter"]): row for row in selected}
    assert by_pair[("B", "W")]["variant_label"] == "motion_blur_L11_a0"


def test_run_search_checks_all_pass_and_write_csv(tmp_path: Path):
    rows = runner.run_search_checks(tmp_path)
    assert len(rows) >= 20
    assert all(row["passed"] for row in rows)
    names = {row["check_name"] for row in rows}
    assert {
        "direction_E",
        "direction_NE",
        "repeated_word_in_list",
        "intersecting_words",
        "palindrome_once",
        "tolerant_one_substitution",
        "tolerant_two_substitutions",
        "tolerant_limit_three_rejected",
        "tolerant_high_confidence_rejected",
        "absent_word_rejected",
        "orientation_words_over_confidence",
    } <= names
    out_csv = tmp_path / "t3_search_checks.csv"
    assert out_csv.is_file()
    with out_csv.open(newline="", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == len(rows)
    assert csv_rows[0]["passed"] == "True"


def test_build_summary_aggregates_and_handles_empty():
    empty = runner.build_summary()
    assert empty["task"].startswith("T3")
    assert empty["library"]["template_count"] >= 26 * 4
    assert empty["library"]["font_count"] >= 4
    assert "synthetic_scene" in empty["conclusions"][-1]

    reader_rows = []
    for mode in ("template", "aspect", "holes", "combined"):
        for dataset, cells, correct in (
            ("example_1", 100, 100 if mode == "combined" else 99),
            ("synth_12x12", 144, 144),
        ):
            reader_rows.append(
                {
                    "dataset": dataset,
                    "mode": mode,
                    "cells": cells,
                    "correct": correct,
                    "errors": cells - correct,
                    "top3_correct": cells,
                    "mean_confidence": 0.8,
                    "label": "clean",
                }
            )
    pair_rows = [
        {
            "subset": "set_a_L11_800",
            "true_letter": "C",
            "pred_letter": "Q",
            "template_count": 25,
            "aspect_count": 25,
            "holes_count": 18,
            "combined_count": 18,
            "total_on_pair": 86,
            "combined_minus_template": -7,
            "true_holes_mean": 0.0,
            "pred_holes_mean": 1.4,
            "true_aspect_mean": 0.7,
            "pred_aspect_mean": 0.625,
            "holes_differ": True,
            "aspect_abs_diff": 0.075,
        },
        {
            "subset": "set_a_L11_800",
            "true_letter": "S",
            "pred_letter": "W",
            "template_count": 22,
            "aspect_count": 11,
            "holes_count": 28,
            "combined_count": 21,
            "total_on_pair": 82,
            "combined_minus_template": -1,
            "true_holes_mean": 0.0,
            "pred_holes_mean": 0.0,
            "true_aspect_mean": 0.6,
            "pred_aspect_mean": 0.9272,
            "holes_differ": False,
            "aspect_abs_diff": 0.3272,
        },
    ]
    orientation_rows = [
        {
            "sheet_id": "example_1_10x10",
            "input_rotation_deg": k * 90,
            "expected_rotation_deg": k * 90,
            "selected_rotation_deg": k * 90,
            "orientation_correct": True,
            "confidence_only_rotation_deg": k * 90,
            "confidence_only_correct": True,
            "found_count": 8,
            "expected_present_words": 8,
            "exact_found_count": 8,
            "doubtful_count": 0,
            "word_count_correct": True,
            "decode_mismatches": 0,
            "trial_found_0": 8 if k == 0 else 0,
            "trial_found_90": 8 if k == 1 else 0,
            "trial_found_180": 8 if k == 2 else 0,
            "trial_found_270": 8 if k == 3 else 0,
        }
        for k in range(4)
    ]
    check_rows = [
        {"check_name": "direction_E", "category": "eight_directions", "passed": True},
        {"check_name": "absent_word_rejected", "category": "gate", "passed": True},
    ]
    search_eval_rows = [
        {
            "dataset_group": "reference",
            "dataset": "example_1",
            "tolerant": False,
            "rows": 10,
            "cols": 10,
            "orientation_deg": 0,
            "expected_present_count": 8,
            "present_exact_found": 8,
            "present_doubt": 0,
            "present_found": 8,
            "missing_present": 0,
            "missing_present_words": "",
            "absent_target_count": 1,
            "absent_target_found": 0,
            "absent_target_doubt": 0,
            "absent_target_words_found": "",
        },
        {
            "dataset_group": "reference",
            "dataset": "example_1",
            "tolerant": True,
            "rows": 10,
            "cols": 10,
            "orientation_deg": 0,
            "expected_present_count": 8,
            "present_exact_found": 7,
            "present_doubt": 1,
            "present_found": 8,
            "missing_present": 0,
            "missing_present_words": "",
            "absent_target_count": 1,
            "absent_target_found": 0,
            "absent_target_doubt": 0,
            "absent_target_words_found": "",
        },
    ]
    negative_rows = [
        {
            "group": "reference",
            "dataset": "example_1",
            "word": "ROBOT",
            "is_absent_target": True,
            "exact_found": False,
            "tolerant_found": False,
            "doubt": False,
            "classification": "rejected",
            "substitutions": "",
        },
        {
            "group": "snapshot",
            "dataset": "front",
            "word": "CORNEK",
            "is_absent_target": False,
            "exact_found": False,
            "tolerant_found": True,
            "doubt": True,
            "classification": "found_with_doubt",
            "substitutions": "(9,4):R>K@rank2",
        },
        {
            "group": "set_a_L11",
            "dataset": "motion_blur_L11_a0",
            "word": "VISIOM",
            "is_absent_target": False,
            "exact_found": True,
            "tolerant_found": True,
            "doubt": False,
            "classification": "exact_found",
            "substitutions": "",
        },
    ]
    sweep_rows = [
        {
            "low_confidence_threshold": threshold,
            "l11_present_words_total": 64,
            "l11_present_exact_found": 28,
            "l11_present_doubt_found": 26,
            "l11_present_missing": 10,
            "l11_doubtful_words": 26,
            "l11_substitution_count": 32,
            "l11_absent_target_found": 0,
            "l11_decoy_exact_claims": 3,
            "l11_decoy_doubt_claims": 9,
            "clean_snapshot_decoy_exact_claims": 0,
            "clean_snapshot_decoy_doubt_claims": 1,
        }
        for threshold in (0.64, 0.66, 0.72)
    ]
    performance = {
        "reader_micro": {
            "read_all_orientations_ms": {"median": 13.0, "p95": 15.0},
            "read_single_orientation_ms": {"median": 9.0, "p95": 10.0},
        },
        "search_micro": {
            "search_with_orientation_ms": {"median": 1.5, "p95": 2.0},
        },
        "median_fps": 17.5,
        "measured_fps_mean": 17.2,
        "overall": {
            "frame_ms": {"median": 57.0, "p95": 60.0},
            "processing_ms": {"median": 38.0, "p95": 40.0},
            "fps": {"median": 17.5, "p95": 18.0},
            "stages_ms": {
                "read": {"median": 19.0, "p95": 20.0},
                "preprocess": {"median": 9.0, "p95": 9.5},
                "detect": {"median": 12.0, "p95": 13.0},
                "letters": {"median": 13.5, "p95": 15.0},
                "search": {"median": 1.7, "p95": 4.0},
                "hud": {"median": 1.0, "p95": 1.1},
            },
        },
        "performance_target": {
            "min_median_fps": 15.0,
            "median_fps": 17.5,
            "meets_median_fps_target": True,
        },
        "protocol": {
            "full_loop": {
                "source_kind": "synthetic_scene",
                "source_kind_counts": {"synthetic_scene": 10},
                "notes": "Headless synthetic snapshot folder.",
            }
        },
        "source": {"kind": "image_folder", "is_live": False},
    }
    summary = runner.build_summary(
        reader_clean_rows=reader_rows,
        pair_rows=pair_rows,
        orientation_rows=orientation_rows,
        check_rows=check_rows,
        search_eval_rows=search_eval_rows,
        negative_rows=negative_rows,
        sweep_rows=sweep_rows,
        performance=performance,
    )
    assert summary["reader_clean"]["total_best_mode"] == "combined"
    combined = next(
        row for row in summary["reader_clean"]["total"] if row["mode"] == "combined"
    )
    assert combined["cells"] == 244 and combined["correct"] == 244
    assert len(summary["reader_clean"]["per_dataset"]) == 2
    assert summary["confusion"]["top_pairs_by_subset"]["set_a_L11_800"][0][
        "true_letter"
    ] in {"C", "S"}
    assert summary["orientation"]["selected_correct"] == 4
    assert summary["search_checks"]["passed"] == 2
    ref = summary["search_eval"]["groups"]["reference"]
    assert ref["tolerant_false"]["present_found_total"] == 8
    assert ref["tolerant_true"]["present_doubt_found"] == 1
    assert summary["negatives"]["absent_target"]["checks"] == 1
    assert summary["negatives"]["absent_target"]["tolerant_claims"] == 0
    assert summary["negatives"]["decoys"]["found_with_doubt_claims"] == 1
    assert summary["negatives"]["by_group"]["set_a_L11"]["decoy_exact_claims"] == 1
    assert summary["tolerance_sweep"]["default_row"]["low_confidence_threshold"] == 0.64
    assert summary["performance"]["target"]["meets_median_fps_target"] is True
    assert summary["performance"]["stages_ms_median"]["letters"] == 13.5
    assert any("C->Q" in text or "S->W" in text for text in summary["conclusions"])
    assert any("synthetic_scene" in text for text in summary["conclusions"])


def test_main_micro_writes_csv_png_and_summary(tmp_path: Path):
    rc = runner.main(["--micro", "--results-dir", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "t3_micro_fonts.csv").is_file()
    assert (tmp_path / "t3_micro_fonts.png").is_file()
    assert (tmp_path / "t3_summary.json").is_file()
    assert (tmp_path / "t3_confusion.csv").is_file()
    assert (tmp_path / "t3_confusable_pairs.csv").is_file()
    payload = json.loads((tmp_path / "t3_summary.json").read_text(encoding="utf-8"))
    assert payload["micro_fonts"]["total_208"]
    total = next(
        row for row in payload["micro_fonts"]["total_208"] if row["mode"] == "combined"
    )
    assert total["cells"] == 208
    assert total["correct"] >= 120
    assert any("micro" in text.lower() or "8-font" in text for text in payload["conclusions"])
