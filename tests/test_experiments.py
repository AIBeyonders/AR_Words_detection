"""Tests for Phase 5 experiments runner and Phase 6 performance benchmark."""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.config import RuntimeConfig
from ar_wordsearch.preprocess import preprocess_frame
from experiments import run_t1_experiments as runner


def test_benchmark_ms_and_mask_metrics():
    median_ms, p95_ms = runner._benchmark_ms(
        lambda: sum(range(10)), warmup=1, timed_runs=5
    )
    assert median_ms >= 0.0
    assert p95_ms >= median_ms

    with pytest.raises(ValueError, match="warmup"):
        runner._benchmark_ms(lambda: None, warmup=-1, timed_runs=1)
    with pytest.raises(ValueError, match="timed_runs"):
        runner._benchmark_ms(lambda: None, warmup=0, timed_runs=0)

    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[:2, :2] = 255
    iou, f1 = runner._mask_iou_f1(mask, mask.copy())
    assert iou == 1.0 and f1 == 1.0

    other = np.zeros((4, 4), dtype=np.uint8)
    other[2:, 2:] = 255
    iou, f1 = runner._mask_iou_f1(mask, other)
    assert iou == 0.0 and f1 == 0.0

    assert runner._round_metric(None) == ""
    assert runner._round_metric(float("nan")) == "nan"
    assert runner._round_metric(float("inf")) == "inf"
    assert runner._round_metric(1.23456, digits=2) == 1.23


def test_contact_sheet_and_csv_writer(tmp_path: Path):
    tile = np.zeros((20, 30, 3), dtype=np.uint8)
    tile[:, :, 1] = 180
    sheet = tmp_path / "contact.png"
    runner.make_contact_sheet(
        sheet,
        [[tile, tile]],
        row_labels=["row A"],
        col_labels=["col 1", "col 2"],
        tile_labels=[["0.50", "1.00"]],
    )
    assert sheet.is_file()
    loaded = cv2.imread(str(sheet))
    assert loaded is not None and loaded.shape[0] > 100

    csv_path = tmp_path / "out.csv"
    runner._write_csv(csv_path, [{"a": 1, "b": 2.34567}], ["a", "b"])
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert rows == [{"a": "1", "b": "2.3457"}]


def test_build_summary_derives_conclusions_and_t_blur_candidate():
    filter_rows = [
        {
            "filter": "median_k5",
            "input_degradation": "clean",
            "readability_proxy_v1": 1.0,
            "runtime_ms_median": 0.9,
            "psnr_db_vs_clean": float("inf"),
        },
        {
            "filter": "median_k5",
            "input_degradation": "salt_pepper_2pct",
            "readability_proxy_v1": 1.0,
            "runtime_ms_median": 0.9,
            "psnr_db_vs_clean": 30.0,
        },
        {
            "filter": "gaussian_k5",
            "input_degradation": "salt_pepper_2pct",
            "readability_proxy_v1": 0.0,
            "runtime_ms_median": 0.06,
            "psnr_db_vs_clean": 25.0,
        },
    ]
    threshold_rows = [
        {
            "method": "otsu",
            "clahe": 0,
            "readability_proxy_v1": 0.5,
            "ink_iou_vs_clean_otsu": 0.4,
            "runtime_ms_median": 0.5,
        },
        {
            "method": "adaptive_b51_c10",
            "clahe": 0,
            "readability_proxy_v1": 1.0,
            "ink_iou_vs_clean_otsu": 0.96,
            "runtime_ms_median": 4.9,
        },
    ]
    motion_rows = [
        {
            "length_px": 5,
            "angle_deg": 0,
            "noise_sigma": 0,
            "recovery": "none",
            "input_sharpness": 430.0,
            "input_sharpness_norm": 0.43,
            "psnr_db_vs_clean": 25.0,
            "readability_proxy_v1": 0.96,
        },
        {
            "length_px": 11,
            "angle_deg": 0,
            "noise_sigma": 0,
            "recovery": "none",
            "input_sharpness": 355.0,
            "input_sharpness_norm": 0.355,
            "psnr_db_vs_clean": 20.0,
            "readability_proxy_v1": 0.82,
        },
        {
            "length_px": 11,
            "angle_deg": 0,
            "noise_sigma": 10.0,
            "recovery": "none",
            "input_sharpness": 1000.0,
            "input_sharpness_norm": 1.0,
            "psnr_db_vs_clean": 19.0,
            "readability_proxy_v1": 0.01,
        },
        {
            "length_px": 11,
            "angle_deg": 0,
            "noise_sigma": 10.0,
            "recovery": "gaussian_k3",
            "input_sharpness": 1000.0,
            "input_sharpness_norm": 1.0,
            "psnr_db_vs_clean": 19.5,
            "readability_proxy_v1": 0.73,
        },
    ]
    snapshot_rows = [
        {
            "condition": "frontal_even_near",
            "source_kind": "synthetic_scene",
            "readability_proxy_v1": 0.95,
        },
        {
            "condition": "motion_blur",
            "source_kind": "synthetic_scene",
            "readability_proxy_v1": 0.59,
        },
    ]
    performance = {
        "performance_target": {
            "median_processing_ms": 7.0,
            "min_median_fps": 15.0,
            "meets_median_fps_target": True,
            "processing_budget_ms": 15.0,
            "meets_processing_budget": True,
        },
        "median_fps": 86.0,
        "measured_fps_mean": 77.5,
        "overall": {
            "frame_ms": {"median": 11.6},
            "stages_ms": {"preprocess": {"median": 6.3}},
        },
    }

    summary = runner.build_summary(
        filter_rows=filter_rows,
        threshold_rows=threshold_rows,
        motion_rows=motion_rows,
        snapshot_rows=snapshot_rows,
        performance=performance,
    )
    defaults = summary["chosen_defaults"]
    cfg = RuntimeConfig()
    assert defaults["filter_name"] == cfg.filter_name == "median"
    assert defaults["ksize"] == cfg.ksize == 5
    assert defaults["threshold_mode"] == cfg.threshold_mode == "adaptive"
    assert defaults["block_size"] == cfg.block_size == 51
    assert defaults["adaptive_c"] == cfg.adaptive_c == 10.0

    assert summary["filters"]["mean_proxy_by_filter"]["median_k5"] == 1.0
    assert summary["filters"]["mean_proxy_by_filter"]["gaussian_k5"] == 0.0
    assert summary["thresholds"]["selected_methods"]["adaptive_b51_c10"]["mean_proxy"] == 1.0
    # clean reference sharpness = median(430/0.43, 355/0.355) = 1000
    assert summary["motion_blur"]["clean_reference_sharpness"] == pytest.approx(1000.0)
    candidate = summary["motion_blur"]["candidate_t_blur"]
    assert candidate["normalized_sharpness"] == pytest.approx(
        runner.BLUR_GATE_NORM_CANDIDATE
    )
    assert candidate["absolute_laplacian_variance"] == pytest.approx(
        runner.BLUR_GATE_NORM_CANDIDATE * 1000.0
    )
    assert summary["motion_blur"]["noisy_input_sharpness_norm_range"] == [1.0, 1.0]
    assert summary["snapshots"]["needs_real_camera_capture"] is True
    assert summary["snapshots"]["min_proxy_condition"] == "motion_blur"
    assert summary["performance"]["meets_median_fps_target"] is True
    assert summary["performance"]["median_processing_ms"] == 7.0


def test_cli_all_experiments_end_to_end(tmp_path: Path):
    results_dir = tmp_path / "results"
    code = runner.main(
        [
            "--all",
            "--testdata-dir",
            str(tmp_path / "testdata"),
            "--snapshots-dir",
            str(tmp_path / "snapshots"),
            "--results-dir",
            str(results_dir),
            "--warmup",
            "0",
            "--timed-runs",
            "1",
            "--benchmark-warmup",
            "1",
            "--benchmark-frames",
            "3",
            "--no-contact-sheets",
        ]
    )
    assert code == 0
    expected = [
        "t1_filters.csv",
        "t1_thresholds.csv",
        "t1_motion_blur.csv",
        "t1_snapshots.csv",
        "t1_performance.json",
        "t1_summary.json",
    ]
    for name in expected:
        assert (results_dir / name).is_file(), name

    filters = list(csv.DictReader((results_dir / "t1_filters.csv").open()))
    assert len(filters) == 35
    thresholds = list(csv.DictReader((results_dir / "t1_thresholds.csv").open()))
    assert len(thresholds) == 200
    motion = list(csv.DictReader((results_dir / "t1_motion_blur.csv").open()))
    assert len(motion) == 128
    snapshots = list(csv.DictReader((results_dir / "t1_snapshots.csv").open()))
    assert len(snapshots) == 10

    performance = json.loads((results_dir / "t1_performance.json").read_text())
    assert performance["config"]["filter_name"] == "median"
    assert performance["config"]["ksize"] == 5
    assert performance["config"]["block_size"] == 51
    assert performance["config"]["adaptive_c"] == 10.0
    assert performance["frames_processed"] == 3
    assert performance["overall"]["stages_ms"]["preprocess"]["median"] > 0

    summary = json.loads((results_dir / "t1_summary.json").read_text())
    assert summary["chosen_defaults"]["filter_name"] == "median"
    assert summary["filters"]["rows"] == 35
    assert summary["thresholds"]["rows"] == 200
    assert summary["motion_blur"]["rows"] == 128
    assert summary["snapshots"]["synthetic_count"] == 10
    assert summary["performance"]["median_fps"] > 0


@pytest.mark.skipif(
    os.environ.get("AR_SKIP_SLOW_TESTS") == "1",
    reason="AR_SKIP_SLOW_TESTS=1 set (slow performance test skipped)",
)
def test_default_config_processing_budget_60_frames():
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
    cfg = RuntimeConfig()
    preprocess_frame(frame, index=0, detect_scale=cfg.downscale)  # warm up caches
    samples: list[float] = []
    for index in range(60):
        start = time.perf_counter()
        packet = preprocess_frame(
            frame,
            index=index,
            detect_scale=cfg.downscale,
            filter_name=cfg.filter_name,
            ksize=cfg.ksize,
            bilateral_d=cfg.bilateral_d,
            bilateral_sigma_color=cfg.bilateral_sigma_color,
            bilateral_sigma_space=cfg.bilateral_sigma_space,
            threshold_mode=cfg.threshold_mode,
            block_size=cfg.block_size,
            adaptive_c=cfg.adaptive_c,
            clahe=cfg.clahe,
        )
        samples.append((time.perf_counter() - start) * 1000.0)
        assert packet.binary is not None and packet.binary.shape == (720, 1280)
        assert packet.detect_input.shape == (360, 640)
    median_ms = float(np.median(samples))
    assert median_ms < 20.0, f"median preprocessing {median_ms:.2f} ms exceeds 20 ms"
