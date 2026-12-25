"""CLI entry point: ``python -m ar_wordsearch --source ... --words ...``."""

from __future__ import annotations

import sys
from typing import Sequence

import cv2

from .config import parse_args
from .pipeline import LiveLoop
from .snapshots import SnapshotError
from .video_source import VideoSourceError


def _format_summary(summary: dict) -> str:
    fps = summary["fps"]["median"]
    frame_ms = summary["frame_ms"]["median"]
    proc_ms = summary["processing_ms"]["median"]
    return f"median FPS {fps:.2f} | median frame {frame_ms:.2f} ms | processing {proc_ms:.2f} ms"


def main(argv: Sequence[str] | None = None) -> int:
    config = parse_args(argv)
    try:
        loop = LiveLoop(config)
        frames = loop.run()
        if frames == 0:
            print(
                f"[ar_wordsearch] No frames were read from {loop.source.name!r}.",
                file=sys.stderr,
            )
            return 1
        summary = loop.recorder.overall_summary().to_dict()
        print(
            f"[ar_wordsearch] source={loop.source.name} processed {frames} frames | "
            f"{_format_summary(summary)}"
        )
        if config.log_timings:
            print(f"[ar_wordsearch] timing report written to {config.log_timings}")
    except (VideoSourceError, SnapshotError) as exc:
        print(f"[ar_wordsearch] error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"[ar_wordsearch] error: {exc}", file=sys.stderr)
        return 2
    except cv2.error as exc:
        print(
            "[ar_wordsearch] OpenCV GUI error: "
            f"{exc}\nIf no display is available use --no-display; for the live window "
            "install 'opencv-python' (not opencv-python-headless).",
            file=sys.stderr,
        )
        return 3
    except OSError as exc:
        print(f"[ar_wordsearch] I/O error: {exc}", file=sys.stderr)
        return 4
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
