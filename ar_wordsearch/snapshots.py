"""Snapshot saving: full-resolution PNG + manifest.json metadata."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np

_SNAP_RE = re.compile(r"^snap_(\d+)_")


class SnapshotError(RuntimeError):
    """Raised when a snapshot image or its manifest cannot be saved/read."""


class SnapshotManager:
    """Saves raw frames as PNG files and maintains ``<dir>/manifest.json``.

    The manifest stores one entry per snapshot (source, frame index, config,
    resolution, optional condition/notes) so live-testing snapshots can be
    labelled and evaluated later.
    """

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory).expanduser()
        self.manifest_path = self.directory / "manifest.json"
        self._entries: list[dict[str, Any]] = []
        self._next_seq = 1
        self._load_manifest()

    def _load_manifest(self) -> None:
        if self.manifest_path.is_file():
            try:
                data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise SnapshotError(
                    f"Could not read snapshot manifest {self.manifest_path}: {exc}"
                ) from exc
            entries = data.get("snapshots", []) if isinstance(data, dict) else []
            if not isinstance(entries, list):
                entries = []
            self._entries = [dict(item) for item in entries if isinstance(item, dict)]

        sequences = [len(self._entries)]
        for entry in self._entries:
            match = _SNAP_RE.match(str(entry.get("file", "")))
            if match:
                sequences.append(int(match.group(1)))
        if self.directory.is_dir():
            for path in self.directory.glob("snap_*.png"):
                match = _SNAP_RE.match(path.name)
                if match:
                    sequences.append(int(match.group(1)))
        self._next_seq = max(sequences) + 1

    @property
    def entries(self) -> list[dict[str, Any]]:
        return [dict(entry) for entry in self._entries]

    @property
    def count(self) -> int:
        return len(self._entries)

    def save(
        self,
        frame: np.ndarray,
        *,
        frame_index: int,
        source_name: str,
        source_kind: str = "",
        is_live: bool = False,
        mirror: bool = False,
        config: Mapping[str, Any] | None = None,
        condition: str = "",
        notes: str = "",
    ) -> dict[str, Any]:
        """Save ``frame`` as PNG and append its metadata to ``manifest.json``."""
        if not isinstance(frame, np.ndarray) or frame.size == 0:
            raise SnapshotError("Cannot save an empty or invalid frame.")

        now = datetime.now()
        stamp = now.strftime("%Y%m%d_%H%M%S")
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise SnapshotError(f"Could not create snapshot directory {self.directory}: {exc}") from exc

        while True:
            filename = f"snap_{self._next_seq:03d}_{stamp}.png"
            path = self.directory / filename
            self._next_seq += 1
            if not path.exists():
                break

        if not cv2.imwrite(str(path), frame):
            raise SnapshotError(f"OpenCV failed to write snapshot image: {path}")

        height, width = frame.shape[:2]
        saved_at = now.isoformat(timespec="seconds")
        entry: dict[str, Any] = {
            "file": filename,
            "saved_at": saved_at,
            "frame_index": int(frame_index),
            "source": str(source_name),
            "source_kind": source_kind,
            "is_live": bool(is_live),
            "mirror": bool(mirror),
            "resolution": [int(width), int(height)],
            "condition": condition,
            "notes": notes,
            "config": dict(config or {}),
        }
        new_entries = [*self._entries, entry]
        manifest = {
            "version": 1,
            "updated_at": saved_at,
            "snapshots": new_entries,
        }
        try:
            tmp_path = self.manifest_path.with_name(self.manifest_path.name + ".tmp")
            tmp_path.write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            tmp_path.replace(self.manifest_path)
        except OSError as exc:
            raise SnapshotError(
                f"Snapshot image saved to {path}, but manifest update failed: {exc}"
            ) from exc

        self._entries = new_entries
        return dict(entry)
