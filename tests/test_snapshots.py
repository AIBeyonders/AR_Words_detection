"""Tests for SnapshotManager (PNG + manifest.json)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.snapshots import SnapshotError, SnapshotManager


def _frame(value: int = 128) -> np.ndarray:
    img = np.zeros((48, 64, 3), dtype=np.uint8)
    img[:, :] = (value, value, value)
    img[:, :, 2] = 200
    return img


def test_save_writes_png_and_manifest(tmp_path: Path):
    frame = _frame()
    manager = SnapshotManager(tmp_path / "live")
    entry = manager.save(
        frame,
        frame_index=3,
        source_name="camera:0",
        source_kind="camera",
        is_live=True,
        mirror=True,
        config={"filter": "gaussian"},
        condition="frontal",
        notes="baseline",
    )

    assert entry["file"].startswith("snap_001_")
    assert entry["file"].endswith(".png")
    image_path = manager.directory / entry["file"]
    assert image_path.is_file()

    loaded = cv2.imread(str(image_path))
    assert loaded is not None
    assert loaded.shape == frame.shape
    np.testing.assert_array_equal(loaded, frame)

    manifest = json.loads((manager.directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == 1
    assert len(manifest["snapshots"]) == 1
    item = manifest["snapshots"][0]
    assert item["file"] == entry["file"]
    assert item["frame_index"] == 3
    assert item["source"] == "camera:0"
    assert item["source_kind"] == "camera"
    assert item["is_live"] is True
    assert item["mirror"] is True
    assert item["resolution"] == [64, 48]
    assert item["condition"] == "frontal"
    assert item["notes"] == "baseline"
    assert item["config"] == {"filter": "gaussian"}
    assert manager.count == 1
    assert len(manager.entries) == 1


def test_sequence_continues_across_managers(tmp_path: Path):
    directory = tmp_path / "snaps"
    frame = _frame()

    first = SnapshotManager(directory)
    e1 = first.save(frame, frame_index=0, source_name="src")
    second = SnapshotManager(directory)
    e2 = second.save(frame, frame_index=1, source_name="src")

    assert e1["file"].startswith("snap_001_")
    assert e2["file"].startswith("snap_002_")
    assert second.count == 2

    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert [item["frame_index"] for item in manifest["snapshots"]] == [0, 1]


def test_two_saves_in_same_manager_increment_sequence(tmp_path: Path):
    manager = SnapshotManager(tmp_path)
    e1 = manager.save(_frame(), frame_index=0, source_name="src")
    e2 = manager.save(_frame(), frame_index=1, source_name="src")
    assert e1["file"].startswith("snap_001_")
    assert e2["file"].startswith("snap_002_")
    assert manager.count == 2


def test_rejects_empty_frame(tmp_path: Path):
    manager = SnapshotManager(tmp_path)
    with pytest.raises(SnapshotError, match="empty or invalid"):
        manager.save(np.empty((0, 0, 3), dtype=np.uint8), frame_index=0, source_name="src")
    with pytest.raises(SnapshotError, match="empty or invalid"):
        manager.save("not a frame", frame_index=0, source_name="src")  # type: ignore[arg-type]
    assert manager.count == 0


def test_corrupt_manifest_raises(tmp_path: Path):
    (tmp_path / "manifest.json").write_text("{not valid json", encoding="utf-8")
    with pytest.raises(SnapshotError, match="manifest"):
        SnapshotManager(tmp_path)
