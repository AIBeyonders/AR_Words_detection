"""Per-stage timing and rolling performance statistics (median / p95)."""

from __future__ import annotations

import json
import os
import platform
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

import cv2
import numpy as np


class StageTimer:
    """Measure named stages of one frame, accumulating milliseconds per stage."""

    def __init__(self) -> None:
        self._stages: dict[str, float] = {}
        self._starts: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        self._starts[name] = time.perf_counter()
        try:
            yield
        finally:
            start = self._starts.pop(name)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self._stages[name] = self._stages.get(name, 0.0) + elapsed_ms

    def snapshot(self) -> dict[str, float]:
        """Return a copy of the accumulated stage timings in milliseconds."""
        return dict(self._stages)


@dataclass(frozen=True)
class RangeStats:
    median: float
    p95: float

    def to_dict(self) -> dict[str, float]:
        return {"median": self.median, "p95": self.p95}


@dataclass(frozen=True)
class TimingSummary:
    frames: int
    frame_ms: RangeStats
    processing_ms: RangeStats
    fps: RangeStats
    stages_ms: dict[str, RangeStats]

    @classmethod
    def empty(cls) -> "TimingSummary":
        zero = RangeStats(0.0, 0.0)
        return cls(frames=0, frame_ms=zero, processing_ms=zero, fps=zero, stages_ms={})

    def to_dict(self) -> dict[str, Any]:
        return {
            "frames": self.frames,
            "frame_ms": self.frame_ms.to_dict(),
            "processing_ms": self.processing_ms.to_dict(),
            "fps": self.fps.to_dict(),
            "stages_ms": {name: stats.to_dict() for name, stats in self.stages_ms.items()},
        }


def _range_stats(values: list[float]) -> RangeStats:
    if not values:
        return RangeStats(0.0, 0.0)
    arr = np.asarray(values, dtype=np.float64)
    return RangeStats(median=float(np.median(arr)), p95=float(np.percentile(arr, 95)))


def _summarize(frames: list[dict[str, float]]) -> TimingSummary:
    if not frames:
        return TimingSummary.empty()

    totals = np.asarray([sum(frame.values()) for frame in frames], dtype=np.float64)
    processing = np.asarray(
        [sum(v for k, v in frame.items() if k != "read") for frame in frames],
        dtype=np.float64,
    )
    fps = np.divide(
        1000.0, totals, out=np.zeros_like(totals), where=totals > 0
    )

    stage_names: list[str] = []
    for frame in frames:
        for name in frame:
            if name not in stage_names:
                stage_names.append(name)
    stages_ms = {
        name: _range_stats([frame[name] for frame in frames if name in frame])
        for name in stage_names
    }

    return TimingSummary(
        frames=len(frames),
        frame_ms=_range_stats(totals.tolist()),
        processing_ms=_range_stats(processing.tolist()),
        fps=_range_stats(fps.tolist()),
        stages_ms=stages_ms,
    )


class TimingRecorder:
    """Keeps all frame timings (overall stats) plus a rolling window for the HUD."""

    def __init__(self, window: int = 60) -> None:
        if window <= 0:
            raise ValueError(f"window must be positive, got {window}")
        self.window = int(window)
        self._all: list[dict[str, float]] = []
        self._recent: deque[dict[str, float]] = deque(maxlen=self.window)

    def add(self, stage_ms: Mapping[str, float]) -> None:
        clean = {str(name): float(ms) for name, ms in stage_ms.items()}
        self._all.append(clean)
        self._recent.append(clean)

    def reset(self) -> None:
        self._all.clear()
        self._recent.clear()

    @property
    def total_frames(self) -> int:
        return len(self._all)

    def rolling_summary(self) -> TimingSummary:
        return _summarize(list(self._recent))

    def overall_summary(self) -> TimingSummary:
        return _summarize(self._all)


def environment_info() -> dict[str, Any]:
    """Runtime environment details stored with benchmark results."""
    return {
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }


def build_timing_report(
    *,
    source_name: str,
    source_kind: str,
    is_live: bool,
    config: Mapping[str, Any],
    recorder: TimingRecorder,
) -> dict[str, Any]:
    """Build the JSON-serialisable timing report written by ``--log-timings``."""
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {"name": source_name, "kind": source_kind, "is_live": bool(is_live)},
        "config": dict(config),
        "environment": environment_info(),
        "window": recorder.window,
        "frames_processed": recorder.total_frames,
        "overall": recorder.overall_summary().to_dict(),
        "rolling": recorder.rolling_summary().to_dict(),
    }


def write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    """Write ``payload`` as pretty-printed JSON, creating parent directories."""
    out = Path(path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
