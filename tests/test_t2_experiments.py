"""Tests for the T2 experiment runner (grid detection/rectification metrics)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments import run_t2_experiments as runner


def test_metric_helpers_handle_cyclic_corner_shift_and_cell_permutation():
    gt = np.array([[0, 0], [100, 0], [100, 80], [0, 80]], dtype=np.float64)
    # Rotated start gives a cyclic shift; error must be zero.
    shifted = np.roll(gt, 1, axis=0)
    mean, maximum = runner._corner_errors(shifted, gt)
    assert mean == 0.0 and maximum == 0.0

    pred = gt + np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=np.float64)
    mean, maximum = runner._corner_errors(pred, gt)
    assert mean == 1.0 and maximum == 1.0

    # Cell centers as an unordered lattice: rotated row/col indexing is fine.
    grid = np.array([[x, y] for y in range(3) for x in range(4)], dtype=np.float64)
    shuffled = np.roll(grid, 5, axis=0)
    mean, maximum = runner._center_errors(shuffled, grid)
    assert mean == 0.0 and maximum == 0.0
    offset = grid + np.array([0.5, 0.5])
    mean, maximum = runner._center_errors(offset, grid)
    assert abs(mean - np.hypot(0.5, 0.5)) < 1e-9
    assert abs(maximum - np.hypot(0.5, 0.5)) < 1e-9

    empty_mean, empty_max = runner._center_errors(np.empty((0, 2)), grid)
    assert np.isnan(empty_mean) and np.isnan(empty_max)


def test_evaluate_detection_combines_size_and_error_metrics():
    detection = SimpleNamespace(
        found=True,
        rows=3,
        cols=4,
        score=0.82,
        corners_refined=True,
        candidates_considered=5,
        corners=np.array([[1, 0], [10, 1], [9, 6], [0, 5]], dtype=np.float64),
        centers=np.array([[2.0, 2.0], [5.0, 4.0]], dtype=np.float64),
        reason="ok",
    )
    raw = SimpleNamespace(
        found=True,
        corners=np.array([[0, 0], [10, 0], [10, 5], [0, 5]], dtype=np.float64),
    )
    gt_corners = np.array([[0, 0], [10, 0], [10, 5], [0, 5]], dtype=np.float64)
    gt_centers = np.array([[2.0, 2.0], [5.0, 4.0]], dtype=np.float64)
    metrics = runner._evaluate_detection(
        detection,
        expected_rows=3,
        expected_cols=4,
        gt_corners=gt_corners,
        gt_centers=gt_centers,
        raw_detection=raw,
    )
    assert metrics["found"] is True
    assert metrics["size_correct"] is True
    assert metrics["detected_rows"] == 3 and metrics["detected_cols"] == 4
    assert metrics["corner_err_mean_px"] > 0
    assert metrics["corner_err_raw_mean_px"] == 0.0
    assert metrics["center_err_mean_px"] == 0.0
    assert metrics["score"] == 0.82

    wrong_size = runner._evaluate_detection(
        detection, expected_rows=3, expected_cols=5
    )
    assert wrong_size["size_correct"] is False
    assert wrong_size["corner_err_mean_px"] is None
    assert wrong_size["center_err_max_px"] is None


def test_run_negatives_and_examples_write_expected_outputs(tmp_path: Path):
    negatives = runner.run_negatives(tmp_path, contact_sheet=False)
    assert len(negatives) == 10
    assert all(row["rejected"] and not row["found"] and row["reason"] == "no_grid" for row in negatives)
    neg_csv = tmp_path / "t2_negatives.csv"
    assert neg_csv.is_file()
    with neg_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 10
    assert rows[0]["name"] == "blank_white"
    assert rows[0]["rejected"] == "True"

    examples = runner.run_examples(
        runner.DEFAULT_EXAMPLES_DIR, tmp_path, cell_px=32, contact_sheet=True
    )
    assert len(examples) == 2
    by_name = {row["name"]: row for row in examples}
    assert by_name["example_1"]["size_correct"] is True
    assert (by_name["example_1"]["detected_rows"], by_name["example_1"]["detected_cols"]) == (10, 10)
    assert by_name["example_2"]["size_correct"] is True
    assert by_name["example_2"]["file"] == "Examples/example_2.jpg"
    for name in ("example_1", "example_2"):
        assert (tmp_path / f"t2_{name}_overlay.png").is_file()
        assert (tmp_path / f"t2_{name}_rectified.png").is_file()
    assert (tmp_path / "contact_t2_examples.png").is_file()
    with (tmp_path / "t2_examples.csv").open(newline="", encoding="utf-8") as handle:
        example_rows = list(csv.DictReader(handle))
    assert len(example_rows) == 2


def test_build_summary_aggregates_results_and_caveats():
    set_a_rows = [
        {
            "label": "clean",
            "found": True,
            "detected_rows": 10,
            "detected_cols": 10,
            "expected_rows": 10,
            "expected_cols": 10,
            "size_correct": True,
            "score": 0.9,
            "corners_refined": True,
            "corner_err_mean_px": 0.5,
            "corner_err_max_px": 0.7,
            "corner_err_raw_mean_px": 2.0,
            "corner_err_raw_max_px": 2.5,
            "center_err_mean_px": 0.4,
            "center_err_max_px": 0.8,
            "detect_ms": 7.0,
        },
        {
            "label": "blur",
            "found": True,
            "detected_rows": 10,
            "detected_cols": 10,
            "expected_rows": 10,
            "expected_cols": 10,
            "size_correct": True,
            "score": 0.7,
            "corners_refined": False,
            "corner_err_mean_px": 5.0,
            "corner_err_max_px": 6.0,
            "corner_err_raw_mean_px": 5.0,
            "corner_err_raw_max_px": 6.0,
            "center_err_mean_px": 2.5,
            "center_err_max_px": 3.0,
            "detect_ms": 9.0,
        },
    ]
    scene_rows = [
        {
            "condition": "frontal",
            "file": "snap.png",
            "source_kind": "synthetic_scene",
            "found": True,
            "detected_rows": 10,
            "detected_cols": 10,
            "expected_rows": 10,
            "expected_cols": 10,
            "size_correct": True,
            "score": 0.88,
            "corners_refined": True,
            "corner_err_mean_px": 0.2,
            "corner_err_max_px": 0.3,
            "corner_err_raw_mean_px": 1.5,
            "corner_err_raw_max_px": 2.0,
            "center_err_mean_px": 0.1,
            "center_err_max_px": 0.2,
            "detect_ms": 9.0,
        }
    ]
    negative_rows = [
        {"name": "blank", "found": False, "rejected": True, "score": 0.0, "reason": "no_grid"},
        {"name": "text", "found": False, "rejected": True, "score": 0.2, "reason": "no_grid"},
    ]
    sheet_rows = [
        {
            "sheet_id": "example_1_10x10",
            "found": True,
            "detected_rows": 10,
            "detected_cols": 10,
            "size_correct": True,
            "score": 0.87,
            "corner_err_mean_px": 0.7,
            "center_err_mean_px": 0.7,
            "notes": "",
        },
        {
            "sheet_id": "synth_12x12",
            "found": True,
            "detected_rows": 12,
            "detected_cols": 12,
            "size_correct": True,
            "score": 0.86,
            "corner_err_mean_px": 4.3,
            "center_err_mean_px": 2.7,
            "notes": "border note",
        },
    ]
    example_rows = [
        {
            "name": "example_1",
            "found": True,
            "detected_rows": 10,
            "detected_cols": 10,
            "size_correct": True,
            "score": 0.86,
            "corners_refined": True,
            "notes": "",
        }
    ]
    performance = {
        "detect_only": {"median_ms": 8.8, "p95_ms": 9.5},
        "performance_target": {
            "median_processing_ms": 16.0,
            "median_frame_ms": 31.0,
            "median_fps": 32.1,
            "min_median_fps": 15.0,
            "meets_median_fps_target": True,
        },
    }

    summary = runner.build_summary(
        sheet_size_rows=sheet_rows,
        set_a_rows=set_a_rows,
        scene_rows=scene_rows,
        negative_rows=negative_rows,
        example_rows=example_rows,
        performance=performance,
    )
    assert summary["task"].startswith("T2")
    assert summary["sheet_sizes"]["correct_size"] == 2
    assert summary["set_a"]["correct_size"] == 2
    assert summary["set_a"]["found"] == 2
    assert summary["set_a"]["refined_count"] == 1
    assert summary["set_a"]["refined_improved_count"] == 1
    assert abs(summary["set_a"]["mean_corner_err_px"] - 2.75) < 1e-9
    assert summary["scenes"]["synthetic_count"] == 1
    assert summary["scenes"]["real_count"] == 0
    assert "synthetic_scene" in summary["scenes"]["honesty_note"]
    assert summary["negatives"]["rejected"] == 2
    assert summary["negatives"]["false_positives"] == []
    assert abs(summary["negatives"]["max_rejected_score"] - 0.2) < 1e-9
    assert summary["examples"]["correct_size"] == 1
    assert summary["performance"]["meets_median_fps_target"] is True
    assert len(summary["conclusions"]) >= 5
    assert any("synthetic" in text for text in summary["conclusions"])


def test_performance_benchmark_counts_found_frames_only_after_warmup(tmp_path: Path):
    report = runner.run_performance_benchmark(
        runner.DEFAULT_SNAPSHOTS_DIR,
        tmp_path,
        warmup=1,
        timed_runs=2,
        warmup_frames=2,
        timed_frames=3,
    )
    assert report["frames_processed"] == 3
    # Only the 3 timed frames are counted (all target scenes contain a grid).
    assert report["grid_found_frames"] == 3
    assert report["detect_only"]["median_ms"] >= 0
    assert report["performance_target"]["median_fps"] > 0
    assert report["performance_target"]["min_median_fps"] == 15.0
    payload = json.loads((tmp_path / "t2_performance.json").read_text(encoding="utf-8"))
    assert payload["frames_processed"] == 3
