"""Tests for StageTimer, TimingRecorder, summaries and timing reports."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from ar_wordsearch.timing import (
    RangeStats,
    StageTimer,
    TimingRecorder,
    TimingSummary,
    build_timing_report,
    write_json,
)


def test_stage_timer_accumulates_and_returns_copy():
    timer = StageTimer()
    with timer.stage("read"):
        time.sleep(0.01)
    with timer.stage("preprocess"):
        time.sleep(0.012)
    with timer.stage("preprocess"):
        time.sleep(0.006)

    snapshot = timer.snapshot()
    assert set(snapshot) == {"read", "preprocess"}
    assert snapshot["read"] >= 8.0
    assert snapshot["preprocess"] >= 14.0

    snapshot["read"] = -1.0
    assert timer.snapshot()["read"] >= 8.0  # caller cannot corrupt the timer


def test_stage_timer_records_stage_when_body_raises():
    timer = StageTimer()
    with pytest.raises(RuntimeError):
        with timer.stage("boom"):
            raise RuntimeError("fail")
    assert "boom" in timer.snapshot()


def test_recorder_overall_and_rolling_statistics():
    recorder = TimingRecorder(window=3)
    recorder.add({"read": 10.0, "preprocess": 20.0})   # total 30
    recorder.add({"read": 20.0, "preprocess": 40.0})   # total 60
    recorder.add({"read": 30.0, "preprocess": 60.0})   # total 90
    recorder.add({"read": 40.0, "preprocess": 80.0})   # total 120

    assert recorder.total_frames == 4

    overall = recorder.overall_summary()
    assert overall.frames == 4
    assert overall.frame_ms.median == pytest.approx(75.0)
    assert overall.frame_ms.p95 == pytest.approx(float(np.percentile([30, 60, 90, 120], 95)))
    assert overall.processing_ms.median == pytest.approx(50.0)  # excludes read
    assert overall.fps.median == pytest.approx(1000.0 / 72.0)
    assert overall.stages_ms["read"].median == pytest.approx(25.0)
    assert overall.stages_ms["preprocess"].median == pytest.approx(50.0)

    rolling = recorder.rolling_summary()
    assert rolling.frames == 3
    assert rolling.frame_ms.median == pytest.approx(90.0)
    assert rolling.stages_ms["read"].median == pytest.approx(30.0)
    assert rolling.stages_ms["preprocess"].median == pytest.approx(60.0)
    assert "read" in rolling.to_dict()["stages_ms"]

    recorder.reset()
    assert recorder.total_frames == 0
    assert recorder.rolling_summary().frames == 0
    assert recorder.overall_summary() == TimingSummary.empty()


def test_recorder_missing_stage_in_some_frames_ignored_for_that_stage():
    recorder = TimingRecorder(window=10)
    recorder.add({"read": 1.0, "preprocess": 4.0})
    recorder.add({"read": 1.0, "preprocess": 4.0, "snapshot": 20.0})

    summary = recorder.overall_summary()
    assert "snapshot" in summary.stages_ms
    assert summary.stages_ms["snapshot"].median == pytest.approx(20.0)
    assert summary.stages_ms["preprocess"].median == pytest.approx(4.0)
    assert summary.frame_ms.median == pytest.approx(15.0)  # totals 5 and 25


def test_empty_summary_to_dict_structure():
    summary = TimingSummary.empty()
    payload = summary.to_dict()
    assert payload == {
        "frames": 0,
        "frame_ms": {"median": 0.0, "p95": 0.0},
        "processing_ms": {"median": 0.0, "p95": 0.0},
        "fps": {"median": 0.0, "p95": 0.0},
        "stages_ms": {},
    }
    assert RangeStats(1.0, 2.0).to_dict() == {"median": 1.0, "p95": 2.0}


def test_recorder_rejects_bad_window():
    with pytest.raises(ValueError, match="window"):
        TimingRecorder(window=0)


def test_build_and_write_timing_report(tmp_path: Path):
    recorder = TimingRecorder(window=10)
    recorder.add({"read": 1.0, "preprocess": 4.0})

    report = build_timing_report(
        source_name="camera:0",
        source_kind="camera",
        is_live=True,
        config={"downscale": 0.5, "filter_name": "gaussian"},
        recorder=recorder,
    )
    assert report["source"] == {"name": "camera:0", "kind": "camera", "is_live": True}
    assert report["frames_processed"] == 1
    assert report["window"] == 10
    assert report["overall"]["frame_ms"]["median"] == pytest.approx(5.0)
    assert report["rolling"]["frames"] == 1
    for key in ("python", "opencv", "numpy", "platform"):
        assert key in report["environment"]
    assert "generated_at" in report

    out = tmp_path / "nested" / "reports" / "timings.json"
    write_json(out, report)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded == report
