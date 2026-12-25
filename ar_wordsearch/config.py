"""Runtime configuration and CLI argument parsing for ``python -m ar_wordsearch``."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_DOWNSCALE = 0.5
DEFAULT_GRID_CELL_PX = 64

MIN_GRID_CELL_PX = 16
MAX_GRID_CELL_PX = 256

# Preprocessing defaults selected from the Phase 5 experiments
# (data/results/t1_filters.csv, t1_thresholds.csv, t1_summary.json):
# median k=5 is the best accuracy/runtime filter (robust to salt & pepper and
# Gaussian noise), adaptive b=51/C=10 is the strongest adaptive grid point.
DEFAULT_FILTER_NAME = "median"
DEFAULT_KSIZE = 5
DEFAULT_BILATERAL_D = 5
DEFAULT_BILATERAL_SIGMA_COLOR = 50.0
DEFAULT_BILATERAL_SIGMA_SPACE = 50.0
DEFAULT_THRESHOLD_MODE = "adaptive"
DEFAULT_BLOCK_SIZE = 51
DEFAULT_ADAPTIVE_C = 10.0

FILTER_CHOICES = ("none", "gaussian", "median", "bilateral")
THRESHOLD_CHOICES = ("otsu", "adaptive")


def parse_source(value: str) -> int | str:
    """Convert digit-only source strings to a camera index; keep paths as strings."""
    stripped = value.strip()
    if stripped.isdigit():
        return int(stripped)
    return value


def _odd_int_at_least_3(value: str) -> int:
    try:
        ivalue = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from exc
    if ivalue < 3 or ivalue % 2 == 0:
        raise argparse.ArgumentTypeError(f"expected an odd integer >= 3, got {ivalue}")
    return ivalue


def _positive_int(value: str) -> int:
    try:
        ivalue = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from exc
    if ivalue <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {ivalue}")
    return ivalue


def _grid_cell_px(value: str) -> int:
    try:
        ivalue = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from exc
    if not (MIN_GRID_CELL_PX <= ivalue <= MAX_GRID_CELL_PX):
        raise argparse.ArgumentTypeError(
            f"expected an integer in [{MIN_GRID_CELL_PX}, {MAX_GRID_CELL_PX}], got {ivalue}"
        )
    return ivalue


def _downscale(value: str) -> float:
    try:
        fvalue = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a number, got {value!r}") from exc
    if not (0.0 < fvalue <= 1.0):
        raise argparse.ArgumentTypeError(f"expected 0 < downscale <= 1, got {fvalue}")
    return fvalue


def _existing_file(value: str) -> str:
    path = Path(value).expanduser()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"file not found: {value}")
    return str(path)


@dataclass
class RuntimeConfig:
    """Validated runtime settings shared by the loop, preprocessing and experiments."""

    source: int | str = 0
    words_path: str | None = None

    # Preprocessing (defaults finalized from Phase 5 experiments).
    filter_name: str = DEFAULT_FILTER_NAME
    ksize: int = DEFAULT_KSIZE
    bilateral_d: int = DEFAULT_BILATERAL_D
    bilateral_sigma_color: float = DEFAULT_BILATERAL_SIGMA_COLOR
    bilateral_sigma_space: float = DEFAULT_BILATERAL_SIGMA_SPACE
    threshold_mode: str = DEFAULT_THRESHOLD_MODE
    block_size: int = DEFAULT_BLOCK_SIZE
    adaptive_c: float = DEFAULT_ADAPTIVE_C
    clahe: bool = False

    # Geometry / capture.
    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    downscale: float = DEFAULT_DOWNSCALE
    mirror: bool = False
    warmup_frames: int = 5

    # Grid detection / rectification (T2).
    grid_cell_px: int = DEFAULT_GRID_CELL_PX

    # Letter recognition / word search (T3).
    tolerant_search: bool = True

    # Runtime behaviour.
    debug: bool = False
    snapshot_dir: str = "data/snapshots/live"
    max_frames: int | None = None
    no_display: bool = False
    loop: bool | None = None  # None = auto (image folders loop, video files stop at EOF)
    log_timings: str | None = None

    def validate(self) -> None:
        """Raise ``ValueError`` if any field violates the preprocessing invariants."""
        if self.filter_name not in FILTER_CHOICES:
            raise ValueError(f"filter_name must be one of {FILTER_CHOICES}, got {self.filter_name!r}")
        if self.ksize < 3 or self.ksize % 2 == 0:
            raise ValueError(f"ksize must be an odd integer >= 3, got {self.ksize}")
        if self.bilateral_d <= 0:
            raise ValueError(f"bilateral_d must be positive, got {self.bilateral_d}")
        if self.threshold_mode not in THRESHOLD_CHOICES:
            raise ValueError(f"threshold_mode must be one of {THRESHOLD_CHOICES}, got {self.threshold_mode!r}")
        if self.block_size < 3 or self.block_size % 2 == 0:
            raise ValueError(f"block_size must be an odd integer >= 3, got {self.block_size}")
        if not (0.0 < self.downscale <= 1.0):
            raise ValueError(f"downscale must be in (0, 1], got {self.downscale}")
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"width/height must be positive, got {self.width}x{self.height}")
        if not (MIN_GRID_CELL_PX <= int(self.grid_cell_px) <= MAX_GRID_CELL_PX):
            raise ValueError(
                f"grid_cell_px must be in [{MIN_GRID_CELL_PX}, {MAX_GRID_CELL_PX}], "
                f"got {self.grid_cell_px}"
            )
        if self.max_frames is not None and self.max_frames <= 0:
            raise ValueError(f"max_frames must be positive or None, got {self.max_frames}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ar_wordsearch",
        description=(
            "Real-Time AR Word Search Solver (T1 preprocessing + T2 grid detection, "
            "rectification and cell map + T3 letter recognition and word search)."
        ),
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index (e.g. 0), video file path, or directory of images (default: 0).",
    )
    parser.add_argument(
        "--words",
        type=_existing_file,
        default=None,
        metavar="FILE",
        help="Text file with one target word per line (loaded for T3 search).",
    )

    pre = parser.add_argument_group("preprocessing")
    pre.add_argument("--filter", dest="filter_name", choices=FILTER_CHOICES, default=DEFAULT_FILTER_NAME,
                     help=f"Denoising filter (default: {DEFAULT_FILTER_NAME}).")
    pre.add_argument("--ksize", type=_odd_int_at_least_3, default=DEFAULT_KSIZE,
                     help=f"Odd kernel size >= 3 for Gaussian/Median (default: {DEFAULT_KSIZE}).")
    pre.add_argument("--bilateral-d", type=_positive_int, default=DEFAULT_BILATERAL_D,
                     help=f"Bilateral filter diameter (default: {DEFAULT_BILATERAL_D}).")
    pre.add_argument("--sigma-color", dest="bilateral_sigma_color", type=float, default=DEFAULT_BILATERAL_SIGMA_COLOR,
                     help=f"Bilateral sigmaColor (default: {DEFAULT_BILATERAL_SIGMA_COLOR:g}).")
    pre.add_argument("--sigma-space", dest="bilateral_sigma_space", type=float, default=DEFAULT_BILATERAL_SIGMA_SPACE,
                     help=f"Bilateral sigmaSpace (default: {DEFAULT_BILATERAL_SIGMA_SPACE:g}).")
    pre.add_argument("--threshold", dest="threshold_mode", choices=THRESHOLD_CHOICES, default=DEFAULT_THRESHOLD_MODE,
                     help=f"Thresholding mode (default: {DEFAULT_THRESHOLD_MODE}).")
    pre.add_argument("--block-size", type=_odd_int_at_least_3, default=DEFAULT_BLOCK_SIZE,
                     help=f"Odd adaptiveThreshold block size >= 3 (default: {DEFAULT_BLOCK_SIZE}).")
    pre.add_argument("--adaptive-c", type=float, default=DEFAULT_ADAPTIVE_C,
                     help=f"Constant subtracted in adaptiveThreshold (default: {DEFAULT_ADAPTIVE_C:g}).")
    pre.add_argument("--clahe", action="store_true",
                     help="Apply CLAHE illumination normalization before thresholding.")

    geo = parser.add_argument_group("geometry and capture")
    geo.add_argument("--downscale", type=_downscale, default=DEFAULT_DOWNSCALE,
                     help="Scale factor for the downscaled detection copy (default: 0.5).")
    geo.add_argument("--mirror", action="store_true",
                     help="Flip frames horizontally at the source (mirrored webcams).")
    geo.add_argument("--width", type=_positive_int, default=DEFAULT_WIDTH,
                     help=f"Requested capture width (default: {DEFAULT_WIDTH}).")
    geo.add_argument("--height", type=_positive_int, default=DEFAULT_HEIGHT,
                     help=f"Requested capture height (default: {DEFAULT_HEIGHT}).")

    grid = parser.add_argument_group("grid detection (T2)")
    grid.add_argument(
        "--grid-cell-px",
        type=_grid_cell_px,
        default=DEFAULT_GRID_CELL_PX,
        metavar="PX",
        help=(
            "Square cell size in pixels of the rectified grid "
            f"({MIN_GRID_CELL_PX}-{MAX_GRID_CELL_PX}, default: {DEFAULT_GRID_CELL_PX})."
        ),
    )

    t3 = parser.add_argument_group("letter reading and search (T3)")
    t3.add_argument(
        "--no-tolerant",
        dest="tolerant_search",
        action="store_false",
        default=True,
        help=(
            "Disable tolerant search (use exact search only; default: tolerant "
            "search with up to 2 low-confidence candidate substitutions)."
        ),
    )

    run = parser.add_argument_group("runtime")
    run.add_argument("--debug", action="store_true",
                     help="Show preprocessed/debug view and extended HUD.")
    run.add_argument("--no-display", action="store_true",
                     help="Headless mode: no windows (benchmarks/experiments).")
    run.add_argument("--snapshot-dir", default="data/snapshots/live", metavar="DIR",
                     help="Directory for saved snapshots and manifest.json.")
    run.add_argument("--max-frames", type=_positive_int, default=None, metavar="N",
                     help="Stop after N processed frames.")
    run.add_argument("--loop", action="store_true", default=None,
                     help="Loop video files (image folders loop by default).")
    run.add_argument("--log-timings", default=None, metavar="FILE.json",
                     help="Write per-stage timing statistics to a JSON file at exit.")
    return parser


def parse_args(argv: Sequence[str] | None = None) -> RuntimeConfig:
    """Parse CLI arguments into a validated :class:`RuntimeConfig`."""
    args = build_parser().parse_args(argv)
    config = RuntimeConfig(
        source=parse_source(args.source),
        words_path=args.words,
        filter_name=args.filter_name,
        ksize=args.ksize,
        bilateral_d=args.bilateral_d,
        bilateral_sigma_color=args.bilateral_sigma_color,
        bilateral_sigma_space=args.bilateral_sigma_space,
        threshold_mode=args.threshold_mode,
        block_size=args.block_size,
        adaptive_c=args.adaptive_c,
        clahe=args.clahe,
        width=args.width,
        height=args.height,
        downscale=args.downscale,
        mirror=args.mirror,
        grid_cell_px=args.grid_cell_px,
        tolerant_search=args.tolerant_search,
        debug=args.debug,
        snapshot_dir=args.snapshot_dir,
        max_frames=args.max_frames,
        no_display=args.no_display,
        loop=args.loop,
        log_timings=args.log_timings,
    )
    config.validate()
    return config
