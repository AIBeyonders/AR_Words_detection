"""Tests for RuntimeConfig and CLI parsing."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.config import RuntimeConfig, parse_args, parse_source

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_defaults_and_camera_source_parsing():
    cfg = parse_args([])
    assert cfg.source == 0
    assert cfg.width == 1280 and cfg.height == 720
    assert cfg.downscale == 0.5
    assert cfg.filter_name == "median"
    assert cfg.ksize == 5
    assert cfg.block_size == 51
    assert cfg.adaptive_c == 10.0
    assert cfg.threshold_mode == "adaptive"
    assert cfg.grid_cell_px == 64
    assert cfg.tolerant_search is True
    assert cfg.vote_frames == 3
    assert cfg.redetect_interval == 15
    assert cfg.blur_threshold == pytest.approx(1.25)
    assert cfg.stable_motion_px == pytest.approx(2.0)
    assert cfg.verify_every == 5
    assert cfg.smooth_pose is True
    assert cfg.smooth_alpha == pytest.approx(0.35)
    assert cfg.occlusion_mask is True
    assert cfg.words_path is None
    assert cfg.loop is None
    assert cfg.no_display is False
    cfg.validate()  # must not raise


def test_parse_source_variants():
    assert parse_source("0") == 0
    assert parse_source("3") == 3
    assert parse_source("Examples") == "Examples"
    assert parse_source("/tmp/sheet.png") == "/tmp/sheet.png"


def test_all_flags_parsed():
    cfg = parse_args(
        [
            "--source", "1",
            "--filter", "bilateral",
            "--ksize", "5",
            "--bilateral-d", "7",
            "--sigma-color", "75",
            "--sigma-space", "60",
            "--threshold", "otsu",
            "--block-size", "21",
            "--adaptive-c", "3.5",
            "--clahe",
            "--downscale", "0.25",
            "--grid-cell-px", "96",
            "--vote-frames", "4",
            "--redetect-interval", "10",
            "--blur-threshold", "1.4",
            "--stable-motion-px", "3.5",
            "--verify-every", "7",
            "--no-smooth",
            "--smooth-alpha", "0.5",
            "--no-occlusion",
            "--mirror",
            "--debug",
            "--no-display",
            "--snapshot-dir", "snaps",
            "--max-frames", "50",
            "--loop",
            "--log-timings", "timings.json",
        ]
    )
    assert cfg.source == 1
    assert cfg.filter_name == "bilateral"
    assert cfg.ksize == 5
    assert cfg.bilateral_d == 7
    assert cfg.bilateral_sigma_color == 75.0
    assert cfg.bilateral_sigma_space == 60.0
    assert cfg.threshold_mode == "otsu"
    assert cfg.block_size == 21
    assert cfg.adaptive_c == 3.5
    assert cfg.clahe is True
    assert cfg.downscale == 0.25
    assert cfg.grid_cell_px == 96
    assert cfg.vote_frames == 4
    assert cfg.redetect_interval == 10
    assert cfg.blur_threshold == pytest.approx(1.4)
    assert cfg.stable_motion_px == pytest.approx(3.5)
    assert cfg.verify_every == 7
    assert cfg.smooth_pose is False
    assert cfg.smooth_alpha == pytest.approx(0.5)
    assert cfg.occlusion_mask is False
    assert cfg.mirror is True
    assert cfg.debug is True
    assert cfg.no_display is True
    assert cfg.snapshot_dir == "snaps"
    assert cfg.max_frames == 50
    assert cfg.loop is True
    assert cfg.log_timings == "timings.json"
    cfg.validate()


def test_words_file_validated(tmp_path: Path):
    words = tmp_path / "words.txt"
    words.write_text("CAMERA\nPIXEL\n")
    cfg = parse_args(["--words", str(words)])
    assert cfg.words_path == str(words)
    assert cfg.tolerant_search is True

    strict = parse_args(["--words", str(words), "--no-tolerant"])
    assert strict.tolerant_search is False

    with pytest.raises(SystemExit) as excinfo:
        parse_args(["--words", str(tmp_path / "missing.txt")])
    assert excinfo.value.code == 2


@pytest.mark.parametrize(
    "argv",
    [
        ["--ksize", "4"],
        ["--ksize", "1"],
        ["--block-size", "30"],
        ["--threshold", "bogus"],
        ["--filter", "magic"],
        ["--downscale", "0"],
        ["--downscale", "1.5"],
        ["--grid-cell-px", "8"],
        ["--grid-cell-px", "300"],
        ["--grid-cell-px", "abc"],
        ["--vote-frames", "0"],
        ["--redetect-interval", "4"],
        ["--blur-threshold", "0"],
        ["--blur-threshold", "nan"],
        ["--stable-motion-px", "-1"],
        ["--verify-every", "0"],
        ["--smooth-alpha", "0"],
        ["--smooth-alpha", "1.5"],
        ["--max-frames", "0"],
        ["--source", "0", "--fps", "30"],  # unknown flag must fail
    ],
)
def test_invalid_cli_values_rejected(argv):
    with pytest.raises(SystemExit) as excinfo:
        parse_args(argv)
    assert excinfo.value.code == 2


def test_runtime_config_validate_rejects_bad_fields():
    with pytest.raises(ValueError, match="ksize"):
        RuntimeConfig(ksize=4).validate()
    with pytest.raises(ValueError, match="block_size"):
        RuntimeConfig(block_size=10).validate()
    with pytest.raises(ValueError, match="filter_name"):
        RuntimeConfig(filter_name="nope").validate()
    with pytest.raises(ValueError, match="threshold_mode"):
        RuntimeConfig(threshold_mode="nope").validate()
    with pytest.raises(ValueError, match="downscale"):
        RuntimeConfig(downscale=2.0).validate()
    with pytest.raises(ValueError, match="grid_cell_px"):
        RuntimeConfig(grid_cell_px=8).validate()
    with pytest.raises(ValueError, match="grid_cell_px"):
        RuntimeConfig(grid_cell_px=300).validate()
    with pytest.raises(ValueError, match="vote_frames"):
        RuntimeConfig(vote_frames=0).validate()
    with pytest.raises(ValueError, match="redetect_interval"):
        RuntimeConfig(redetect_interval=4).validate()
    with pytest.raises(ValueError, match="blur_threshold"):
        RuntimeConfig(blur_threshold=0.0).validate()
    with pytest.raises(ValueError, match="stable_motion_px"):
        RuntimeConfig(stable_motion_px=-0.5).validate()
    with pytest.raises(ValueError, match="verify_every"):
        RuntimeConfig(verify_every=0).validate()
    with pytest.raises(ValueError, match="smooth_alpha"):
        RuntimeConfig(smooth_alpha=0.0).validate()
    with pytest.raises(ValueError, match="max_frames"):
        RuntimeConfig(max_frames=0).validate()


def _run_cli(*args: str, cwd: Path = PROJECT_ROOT) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(PROJECT_ROOT) + (os.pathsep + existing if existing else "")
    return subprocess.run(
        [sys.executable, "-m", "ar_wordsearch", *args],
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
    )


def test_cli_help():
    result = _run_cli("--help")
    assert result.returncode == 0
    assert "--source" in result.stdout
    assert "--words" in result.stdout
    assert "--threshold" in result.stdout
    assert "--grid-cell-px" in result.stdout
    assert "--vote-frames" in result.stdout
    assert "--redetect-interval" in result.stdout
    assert "--blur-threshold" in result.stdout
    assert "--stable-motion-px" in result.stdout
    assert "--verify-every" in result.stdout
    assert "--no-smooth" in result.stdout
    assert "--smooth-alpha" in result.stdout
    assert "--no-occlusion" in result.stdout


def test_cli_smoke_on_image_folder(tmp_path: Path):
    image = np.full((40, 60, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "frame.png"), image)

    words = tmp_path / "words.txt"
    words.write_text("CAMERA\n")

    result = _run_cli(
        "--source", str(tmp_path), "--words", str(words), "--no-display", "--max-frames", "1"
    )
    assert result.returncode == 0, result.stderr
    assert f"source={tmp_path}" in result.stdout
    assert "processed 1 frames" in result.stdout
    assert "median FPS" in result.stdout


def test_cli_missing_source_returns_clear_error(tmp_path: Path):
    result = _run_cli("--source", str(tmp_path / "nope.mp4"))
    assert result.returncode == 2
    assert "Source not found" in result.stderr
