"""Run T1 experiments (Phase 5) and performance benchmark (Phase 6).

Writes to ``data/results/``:

* ``t1_filters.csv``       — Gaussian / Median / Bilateral vs degradations
* ``t1_thresholds.csv``    — Otsu vs Adaptive (+ CLAHE) under lighting/noise
* ``t1_motion_blur.csv``   — motion-blur length × angle × noise (+ recovery)
* ``t1_snapshots.csv``     — live/synthetic snapshot evaluation
* ``t1_performance.json``  — headless 1280x720 benchmark with default config
* ``t1_summary.json``      — chosen defaults + data-derived conclusions
* ``contact_*.png``        — visual contact sheets for the report

Usage::

    python experiments/run_t1_experiments.py --all
    python experiments/run_t1_experiments.py --filters --thresholds --motion-blur --snapshots --performance
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ar_wordsearch.config import RuntimeConfig  # noqa: E402
from ar_wordsearch.degrade import add_gaussian_noise  # noqa: E402
from ar_wordsearch.hud import HudInfo, render_hud  # noqa: E402
from ar_wordsearch.preprocess import (  # noqa: E402
    apply_clahe,
    binarize,
    denoise,
    preprocess_frame,
    psnr,
    sharpness,
    to_gray,
)
from ar_wordsearch.readability import evaluate_readability  # noqa: E402
from ar_wordsearch.timing import (  # noqa: E402
    StageTimer,
    TimingRecorder,
    environment_info,
    write_json,
)
from ar_wordsearch.video_source import VideoSource  # noqa: E402
from experiments import make_test_data as td  # noqa: E402

DEFAULT_TESTDATA_DIR = REPO_ROOT / "data" / "testdata"
DEFAULT_SNAPSHOTS_DIR = REPO_ROOT / "data" / "snapshots" / "live"
DEFAULT_RESULTS_DIR = REPO_ROOT / "data" / "results"
EXAMPLES_DIR = REPO_ROOT / "Examples"

FILTER_PROXY_MODE = "adaptive"
# Fixed threshold used to score the filter study; matches the Phase 5 default.
FILTER_PROXY_BLOCK_SIZE = 51
FILTER_PROXY_C = 10.0
THRESHOLD_NOISE_SIGMA = 10.0
THRESHOLD_NOISE_SEED_BASE = 9000
# Candidate normalized sharpness gate for T4, derived from the motion-blur curve:
# clean L=5 frames score >= 0.427 while every L>=11 frame scores <= 0.355.
BLUR_GATE_NORM_CANDIDATE = 0.37

# --------------------------------------------------------------------- helpers
FILTER_CONFIGS: tuple[dict[str, Any], ...] = (
    {"label": "none", "filter_name": "none"},
    {"label": "gaussian_k3", "filter_name": "gaussian", "ksize": 3},
    {"label": "gaussian_k5", "filter_name": "gaussian", "ksize": 5},
    {"label": "median_k3", "filter_name": "median", "ksize": 3},
    {"label": "median_k5", "filter_name": "median", "ksize": 5},
    {
        "label": "bilateral_d5_s50",
        "filter_name": "bilateral",
        "bilateral_d": 5,
        "bilateral_sigma_color": 50.0,
        "bilateral_sigma_space": 50.0,
    },
    {
        "label": "bilateral_d7_s75",
        "filter_name": "bilateral",
        "bilateral_d": 7,
        "bilateral_sigma_color": 75.0,
        "bilateral_sigma_space": 75.0,
    },
)

FILTER_INPUTS: tuple[tuple[str, str], ...] = (
    ("clean", "clean"),
    ("gaussian_s10", "gaussian_s10"),
    ("gaussian_s20", "gaussian_s20"),
    ("salt_pepper_2pct", "salt_pepper_2pct"),
    ("motion_blur_L11_a0", "motion_blur_L11_a0"),
)

THRESHOLD_LIGHTING_FILES: tuple[tuple[str, str], ...] = (
    ("uniform", "rectified/sheet10_clean.png"),
    ("linear_gradient", "rectified/sheet10_illumination_gradient.png"),
    ("vignette", "rectified/sheet10_vignette.png"),
    ("shadow_blob", "rectified/sheet10_shadow.png"),
    ("low_contrast", "rectified/sheet10_low_contrast.png"),
)

RECOVERY_FILTERS: tuple[dict[str, Any], ...] = (
    {"label": "none", "filter_name": "none", "params": "none"},
    {"label": "gaussian_k3", "filter_name": "gaussian", "ksize": 3, "params": "gaussian(ksize=3)"},
    {"label": "median_k3", "filter_name": "median", "ksize": 3, "params": "median(ksize=3)"},
    {
        "label": "bilateral_d5_s50",
        "filter_name": "bilateral",
        "bilateral_d": 5,
        "bilateral_sigma_color": 50.0,
        "bilateral_sigma_space": 50.0,
        "params": "bilateral(d=5,sc=50,ss=50)",
    },
)


def _filter_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in config.items() if k not in ("label", "filter_name", "params")}


def _apply_filter(image: np.ndarray, config: Mapping[str, Any]) -> np.ndarray:
    return denoise(image, str(config["filter_name"]), **_filter_kwargs(config))


def _proxy_score(binary: np.ndarray, sheet_spec: Mapping[str, Any]) -> dict[str, Any]:
    result = evaluate_readability(binary, sheet_spec)
    return {
        "score": float(result.score),
        "cells_readable": int(result.cells_readable),
        "cells_total": int(result.cells_total),
    }


def _proxy_config_label() -> str:
    return f"{FILTER_PROXY_MODE}(b{FILTER_PROXY_BLOCK_SIZE},c{FILTER_PROXY_C:g})"


def _threshold_for_proxy(gray: np.ndarray) -> np.ndarray:
    return binarize(
        gray,
        FILTER_PROXY_MODE,
        block_size=FILTER_PROXY_BLOCK_SIZE,
        adaptive_c=FILTER_PROXY_C,
    )


def _benchmark_ms(
    fn: Callable[[], Any], *, warmup: int, timed_runs: int
) -> tuple[float, float]:
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    if timed_runs <= 0:
        raise ValueError("timed_runs must be > 0")
    for _ in range(warmup):
        fn()
    samples = np.empty(timed_runs, dtype=np.float64)
    for i in range(timed_runs):
        t0 = time.perf_counter()
        fn()
        samples[i] = (time.perf_counter() - t0) * 1000.0
    return float(np.median(samples)), float(np.percentile(samples, 95))


def _round_metric(value: Any, digits: int = 4) -> Any:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return round(v, digits)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _round_metric(row.get(key)) for key in fieldnames})


def _mask_iou_f1(pred: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    pred_mask = pred > 127
    ref_mask = ref > 127
    tp = int(np.count_nonzero(pred_mask & ref_mask))
    fp = int(np.count_nonzero(pred_mask & ~ref_mask))
    fn = int(np.count_nonzero(~pred_mask & ref_mask))
    union = tp + fp + fn
    iou = tp / union if union else 1.0
    denom = 2 * tp + fp + fn
    f1 = (2.0 * tp / denom) if denom else 1.0
    return float(iou), float(f1)


def _load_sheet_spec(testdata_dir: Path, sheet_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    sheets_path = testdata_dir / "sheets.json"
    if not sheets_path.is_file():
        raise FileNotFoundError(
            f"Missing {sheets_path}. Run `python experiments/make_test_data.py --all` first."
        )
    payload = json.loads(sheets_path.read_text(encoding="utf-8"))
    sheets = {item["id"]: item for item in payload.get("sheets", [])}
    if sheet_id not in sheets:
        raise KeyError(f"Sheet {sheet_id!r} not found in {sheets_path}")
    return sheets[sheet_id], sheets


def _load_variant_map(testdata_dir: Path) -> dict[str, dict[str, Any]]:
    manifest_path = testdata_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run `python experiments/make_test_data.py --all` first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {entry["label"]: entry for entry in manifest.get("variants", [])}


def _read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f"Could not read grayscale image: {path}")
    return image


def ensure_test_data(testdata_dir: Path, snapshots_dir: Path) -> None:
    """Generate missing Set A / Set B synthetic data so one command is reproducible."""
    required_a = [
        testdata_dir / "sheets.json",
        testdata_dir / "manifest.json",
        testdata_dir / "rectified" / "sheet10_clean.png",
    ]
    if not all(path.is_file() for path in required_a):
        td.generate_rectified_dataset(testdata_dir, examples_dir=EXAMPLES_DIR)
    if not (snapshots_dir / "manifest.json").is_file():
        td.generate_synthetic_scenes(snapshots_dir, examples_dir=EXAMPLES_DIR)


# ---------------------------------------------------------- contact sheet util
def _binary_tile(binary: np.ndarray, size: tuple[int, int] = (240, 135)) -> np.ndarray:
    resized = cv2.resize(binary, size, interpolation=cv2.INTER_AREA)
    crisp = np.where(resized > 127, 255, 0).astype(np.uint8)
    return cv2.cvtColor(crisp, cv2.COLOR_GRAY2BGR)


def _gray_tile(image: np.ndarray, size: tuple[int, int] = (240, 135)) -> np.ndarray:
    if image.ndim == 2:
        tile = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        tile = image.copy()
    return cv2.resize(tile, size, interpolation=cv2.INTER_AREA)


def _put_fit_text(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int],
    *,
    max_width: int,
    color: tuple[int, int, int] = (238, 240, 242),
    scale: float = 0.45,
    thickness: int = 1,
) -> None:
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    if tw > max_width > 0:
        scale = max(0.22, scale * max_width / float(tw))
    cv2.putText(
        canvas,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def make_contact_sheet(
    path: Path,
    tiles: Sequence[Sequence[np.ndarray]],
    *,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    tile_labels: Sequence[Sequence[str]] | None = None,
    tile_size: tuple[int, int] = (240, 135),
) -> None:
    """Write a labelled grid of tile images (BGR or binary) as a PNG."""
    rows = len(tiles)
    if rows == 0:
        return
    cols = len(tiles[0])
    if cols == 0:
        return
    margin = 6
    header_h = 28
    row_label_w = 170
    tile_w, tile_h = tile_size
    title_h = 26
    width = row_label_w + cols * (tile_w + margin) + margin
    height = title_h + header_h + rows * (tile_h + margin) + margin
    canvas = np.full((height, width, 3), (28, 30, 34), dtype=np.uint8)
    _put_fit_text(
        canvas,
        path.stem,
        (margin, 18),
        max_width=width - 2 * margin,
        color=(255, 205, 90),
        scale=0.55,
        thickness=1,
    )
    for c, label in enumerate(col_labels):
        x = row_label_w + margin + c * (tile_w + margin) + tile_w // 2
        _put_fit_text(
            canvas,
            str(label),
            (x - min(70, len(str(label)) * 5), title_h + 18),
            max_width=tile_w - 4,
            color=(200, 205, 212),
            scale=0.42,
        )
    for r in range(rows):
        y0 = title_h + header_h + r * (tile_h + margin)
        _put_fit_text(
            canvas,
            str(row_labels[r]),
            (margin, y0 + tile_h // 2 + 4),
            max_width=row_label_w - 8,
            color=(220, 225, 232),
            scale=0.43,
        )
        for c in range(cols):
            x0 = row_label_w + margin + c * (tile_w + margin)
            tile = tiles[r][c]
            if tile.ndim == 2:
                tile = _gray_tile(tile, tile_size)
            elif tile.shape[1] != tile_w or tile.shape[0] != tile_h:
                tile = cv2.resize(tile, tile_size, interpolation=cv2.INTER_AREA)
            tile = tile.copy()
            if tile_labels is not None:
                text = str(tile_labels[r][c])
                if text:
                    cv2.rectangle(tile, (0, tile_h - 17), (tile_w, tile_h), (15, 15, 18), -1)
                    _put_fit_text(
                        tile,
                        text,
                        (4, tile_h - 4),
                        max_width=tile_w - 8,
                        color=(255, 220, 110),
                        scale=0.40,
                    )
            canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"Could not write contact sheet: {path}")


# ------------------------------------------------------------ 5.1 Filter study
FILTER_FIELDS = [
    "filter",
    "filter_name",
    "ksize",
    "bilateral_d",
    "bilateral_sigma_color",
    "bilateral_sigma_space",
    "input_degradation",
    "psnr_db_vs_clean",
    "runtime_ms_median",
    "runtime_ms_p95",
    "readability_proxy_v1",
    "cells_readable",
    "cells_total",
    "proxy_config",
]


def run_filter_experiment(
    testdata_dir: Path = DEFAULT_TESTDATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    warmup: int = 10,
    timed_runs: int = 100,
    contact_sheet: bool = True,
) -> list[dict[str, Any]]:
    testdata_dir = Path(testdata_dir)
    results_dir = Path(results_dir)
    sheet_spec, _ = _load_sheet_spec(testdata_dir, "example_1_10x10")
    variant_map = _load_variant_map(testdata_dir)
    clean_base = _read_gray(testdata_dir / "rectified" / "sheet10_clean.png")

    rows: list[dict[str, Any]] = []
    tiles: list[list[np.ndarray]] = []
    tile_labels: list[list[str]] = []
    proxy_cfg = _proxy_config_label()
    for input_label, variant_label in FILTER_INPUTS:
        entry = variant_map[variant_label]
        image_path = testdata_dir / entry["file"]
        input_img = _read_gray(image_path)
        row_tiles: list[np.ndarray] = []
        row_tile_labels: list[str] = []
        for config in FILTER_CONFIGS:
            filtered = _apply_filter(input_img, config)
            psnr_value = psnr(clean_base, filtered)
            binary = _threshold_for_proxy(filtered)
            proxy = _proxy_score(binary, sheet_spec)
            if config["filter_name"] == "none":
                def apply_once(img=input_img):
                    return denoise(img, "none")
            else:
                def apply_once(img=input_img, cfg=config):
                    return denoise(img, str(cfg["filter_name"]), **_filter_kwargs(cfg))

            median_ms, p95_ms = _benchmark_ms(apply_once, warmup=warmup, timed_runs=timed_runs)
            row: dict[str, Any] = {
                "filter": config["label"],
                "filter_name": config["filter_name"],
                "ksize": config.get("ksize", ""),
                "bilateral_d": config.get("bilateral_d", ""),
                "bilateral_sigma_color": config.get("bilateral_sigma_color", ""),
                "bilateral_sigma_space": config.get("bilateral_sigma_space", ""),
                "input_degradation": input_label,
                "psnr_db_vs_clean": psnr_value,
                "runtime_ms_median": median_ms,
                "runtime_ms_p95": p95_ms,
                "readability_proxy_v1": proxy["score"],
                "cells_readable": proxy["cells_readable"],
                "cells_total": proxy["cells_total"],
                "proxy_config": proxy_cfg,
            }
            rows.append(row)
            row_tiles.append(_binary_tile(binary))
            row_tile_labels.append(f"proxy {proxy['score']:.2f}")
        tiles.append(row_tiles)
        tile_labels.append(row_tile_labels)

    _write_csv(results_dir / "t1_filters.csv", rows, FILTER_FIELDS)
    if contact_sheet:
        make_contact_sheet(
            results_dir / "contact_filters.png",
            tiles,
            row_labels=[label for label, _ in FILTER_INPUTS],
            col_labels=[str(cfg["label"]) for cfg in FILTER_CONFIGS],
            tile_labels=tile_labels,
        )
    return rows


# --------------------------------------------------------- 5.2 Threshold study
THRESHOLD_FIELDS = [
    "method",
    "threshold_mode",
    "block_size",
    "adaptive_c",
    "clahe",
    "lighting",
    "noise",
    "noise_sigma",
    "noise_seed",
    "runtime_ms_median",
    "runtime_ms_p95",
    "readability_proxy_v1",
    "cells_readable",
    "cells_total",
    "ink_iou_vs_clean_otsu",
    "ink_f1_vs_clean_otsu",
]


def _threshold_methods() -> list[dict[str, Any]]:
    methods: list[dict[str, Any]] = []
    for clahe in (False, True):
        methods.append(
            {
                "method": "otsu",
                "threshold_mode": "otsu",
                "block_size": None,
                "adaptive_c": None,
                "clahe": clahe,
            }
        )
        for block_size in (15, 31, 51):
            for adaptive_c in (2.0, 5.0, 10.0):
                methods.append(
                    {
                        "method": f"adaptive_b{block_size}_c{adaptive_c:g}",
                        "threshold_mode": "adaptive",
                        "block_size": block_size,
                        "adaptive_c": adaptive_c,
                        "clahe": clahe,
                    }
                )
    return methods


def run_threshold_experiment(
    testdata_dir: Path = DEFAULT_TESTDATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    warmup: int = 10,
    timed_runs: int = 100,
    contact_sheet: bool = True,
) -> list[dict[str, Any]]:
    testdata_dir = Path(testdata_dir)
    results_dir = Path(results_dir)
    sheet_spec, _ = _load_sheet_spec(testdata_dir, "example_1_10x10")
    clean_base = _read_gray(testdata_dir / "rectified" / "sheet10_clean.png")
    ref_mask = binarize(clean_base, "otsu")

    lighting_images: list[tuple[str, np.ndarray]] = []
    for label, rel_file in THRESHOLD_LIGHTING_FILES:
        lighting_images.append((label, _read_gray(testdata_dir / rel_file)))

    methods = _threshold_methods()
    ordered_contact_keys = [
        ("otsu", 0),
        ("otsu", 1),
        ("adaptive_b15_c2", 0),
        ("adaptive_b51_c10", 0),
        ("adaptive_b51_c10", 1),
    ]
    contact_key_set = set(ordered_contact_keys)
    contact_tiles: dict[str, list[list[np.ndarray]]] = {}
    contact_labels: dict[str, list[list[str]]] = {}
    for noise_label in ("clean", "gaussian_s10"):
        contact_tiles[noise_label] = []
        contact_labels[noise_label] = []

    rows: list[dict[str, Any]] = []
    for lighting_index, (lighting_label, base_image) in enumerate(lighting_images):
        noise_seed = THRESHOLD_NOISE_SEED_BASE + lighting_index
        inputs: list[tuple[str, float | None, int | None, np.ndarray]] = [
            ("clean", None, None, base_image)
        ]
        noisy = add_gaussian_noise(
            base_image, THRESHOLD_NOISE_SIGMA, rng=np.random.default_rng(noise_seed)
        )
        inputs.append(("gaussian_s10", THRESHOLD_NOISE_SIGMA, noise_seed, noisy))

        for noise_label, noise_sigma, seed_value, input_img in inputs:
            selected_tiles: dict[tuple[str, int], np.ndarray] = {}
            selected_labels: dict[tuple[str, int], str] = {}
            for method in methods:
                mode = str(method["threshold_mode"])
                block_size = method["block_size"]
                adaptive_c = method["adaptive_c"]
                use_clahe = bool(method["clahe"])

                def run_threshold(image: np.ndarray = input_img) -> np.ndarray:
                    prepared = (
                        apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8))
                        if use_clahe
                        else image
                    )
                    if mode == "otsu":
                        return binarize(prepared, "otsu")
                    return binarize(
                        prepared,
                        "adaptive",
                        block_size=int(block_size),
                        adaptive_c=float(adaptive_c),
                    )

                binary = run_threshold()
                proxy = _proxy_score(binary, sheet_spec)
                iou, f1 = _mask_iou_f1(binary, ref_mask)
                median_ms, p95_ms = _benchmark_ms(
                    run_threshold, warmup=warmup, timed_runs=timed_runs
                )
                row: dict[str, Any] = {
                    "method": method["method"],
                    "threshold_mode": mode,
                    "block_size": block_size if block_size is not None else "",
                    "adaptive_c": adaptive_c if adaptive_c is not None else "",
                    "clahe": int(use_clahe),
                    "lighting": lighting_label,
                    "noise": noise_label,
                    "noise_sigma": "" if noise_sigma is None else noise_sigma,
                    "noise_seed": "" if seed_value is None else seed_value,
                    "runtime_ms_median": median_ms,
                    "runtime_ms_p95": p95_ms,
                    "readability_proxy_v1": proxy["score"],
                    "cells_readable": proxy["cells_readable"],
                    "cells_total": proxy["cells_total"],
                    "ink_iou_vs_clean_otsu": iou,
                    "ink_f1_vs_clean_otsu": f1,
                }
                rows.append(row)

                key = (str(method["method"]), int(use_clahe))
                if key in contact_key_set and noise_label in contact_tiles:
                    selected_tiles[key] = _binary_tile(binary)
                    selected_labels[key] = f"proxy {proxy['score']:.2f}"
            if noise_label in contact_tiles:
                contact_tiles[noise_label].append(
                    [selected_tiles[key] for key in ordered_contact_keys]
                )
                contact_labels[noise_label].append(
                    [selected_labels[key] for key in ordered_contact_keys]
                )

    _write_csv(results_dir / "t1_thresholds.csv", rows, THRESHOLD_FIELDS)
    if contact_sheet:
        col_labels = [
            method_name + ("+clahe" if clahe_flag else "")
            for method_name, clahe_flag in ordered_contact_keys
        ]
        row_labels = [label for label, _ in THRESHOLD_LIGHTING_FILES]
        for noise_label in ("clean", "gaussian_s10"):
            make_contact_sheet(
                results_dir / f"contact_thresholds_{noise_label}.png",
                contact_tiles[noise_label],
                row_labels=row_labels,
                col_labels=col_labels,
                tile_labels=contact_labels[noise_label],
            )
    return rows


# ------------------------------------------------------- 5.3 Motion-blur study
MOTION_FIELDS = [
    "length_px",
    "angle_deg",
    "noise_sigma",
    "noise_seed",
    "recovery",
    "recovery_params",
    "input_sharpness",
    "input_sharpness_norm",
    "output_sharpness",
    "output_sharpness_norm",
    "psnr_db_vs_clean",
    "readability_proxy_v1",
    "cells_readable",
    "cells_total",
]


def run_motion_blur_experiment(
    testdata_dir: Path = DEFAULT_TESTDATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    contact_sheet: bool = True,
) -> list[dict[str, Any]]:
    testdata_dir = Path(testdata_dir)
    results_dir = Path(results_dir)
    sheet_spec, _ = _load_sheet_spec(testdata_dir, "example_1_10x10")
    variant_map = _load_variant_map(testdata_dir)
    clean_base = _read_gray(testdata_dir / "rectified" / "sheet10_clean.png")
    clean_sharpness = sharpness(clean_base)

    rows: list[dict[str, Any]] = []
    contact_tiles: list[list[np.ndarray]] = []
    contact_labels: list[list[str]] = []
    lengths = (5, 11, 21, 31)
    angles = (0, 45, 90, 135)
    for length in lengths:
        for angle in angles:
            label = f"motion_blur_L{length}_a{angle}"
            entry = variant_map[label]
            input_img = _read_gray(testdata_dir / entry["file"])
            input_sharp = sharpness(input_img)
            input_sharp_norm = input_sharp / clean_sharpness if clean_sharpness else 0.0
            for recovery in RECOVERY_FILTERS:
                output = _apply_filter(input_img, recovery)
                output_sharp = sharpness(output)
                output_sharp_norm = output_sharp / clean_sharpness if clean_sharpness else 0.0
                psnr_value = psnr(clean_base, output)
                binary = _threshold_for_proxy(output)
                proxy = _proxy_score(binary, sheet_spec)
                rows.append(
                    {
                        "length_px": length,
                        "angle_deg": angle,
                        "noise_sigma": 0,
                        "noise_seed": "",
                        "recovery": recovery["label"],
                        "recovery_params": recovery["params"],
                        "input_sharpness": input_sharp,
                        "input_sharpness_norm": input_sharp_norm,
                        "output_sharpness": output_sharp,
                        "output_sharpness_norm": output_sharp_norm,
                        "psnr_db_vs_clean": psnr_value,
                        "readability_proxy_v1": proxy["score"],
                        "cells_readable": proxy["cells_readable"],
                        "cells_total": proxy["cells_total"],
                    }
                )
                if recovery["label"] == "none":
                    if angle == 0:
                        contact_tiles.append([])
                        contact_labels.append([])
                    contact_tiles[-1].append(_binary_tile(binary))
                    contact_labels[-1].append(f"proxy {proxy['score']:.2f}")
            # Noisy variant (sigma=10 applied after blur in the generator).
            noise_entry = variant_map[f"{label}_g10"]
            noisy_img = _read_gray(testdata_dir / noise_entry["file"])
            noisy_sharp = sharpness(noisy_img)
            noisy_sharp_norm = noisy_sharp / clean_sharpness if clean_sharpness else 0.0
            for recovery in RECOVERY_FILTERS:
                output = _apply_filter(noisy_img, recovery)
                output_sharp = sharpness(output)
                output_sharp_norm = output_sharp / clean_sharpness if clean_sharpness else 0.0
                psnr_value = psnr(clean_base, output)
                binary = _threshold_for_proxy(output)
                proxy = _proxy_score(binary, sheet_spec)
                rows.append(
                    {
                        "length_px": length,
                        "angle_deg": angle,
                        "noise_sigma": 10.0,
                        "noise_seed": noise_entry.get("seed", ""),
                        "recovery": recovery["label"],
                        "recovery_params": recovery["params"],
                        "input_sharpness": noisy_sharp,
                        "input_sharpness_norm": noisy_sharp_norm,
                        "output_sharpness": output_sharp,
                        "output_sharpness_norm": output_sharp_norm,
                        "psnr_db_vs_clean": psnr_value,
                        "readability_proxy_v1": proxy["score"],
                        "cells_readable": proxy["cells_readable"],
                        "cells_total": proxy["cells_total"],
                    }
                )

    _write_csv(results_dir / "t1_motion_blur.csv", rows, MOTION_FIELDS)
    if contact_sheet:
        make_contact_sheet(
            results_dir / "contact_motion_blur.png",
            contact_tiles,
            row_labels=[f"L={length}px" for length in lengths],
            col_labels=[f"angle {angle} deg" for angle in angles],
            tile_labels=contact_labels,
        )
    return rows


# --------------------------------------------------- 5.4 Snapshot evaluation
SNAPSHOT_FIELDS = [
    "file",
    "condition",
    "source_kind",
    "is_live",
    "resolution",
    "rotation_deg",
    "perspective_tilt_deg",
    "distance",
    "lighting",
    "sharpness",
    "luma_mean",
    "luma_std",
    "luma_p05",
    "luma_p95",
    "luma_range",
    "luma_left_mean",
    "luma_right_mean",
    "luma_right_minus_left",
    "dark_fraction",
    "bright_fraction",
    "preprocess_ms_median",
    "preprocess_ms_p95",
    "filter_name",
    "ksize",
    "threshold_mode",
    "block_size",
    "adaptive_c",
    "clahe",
    "readability_proxy_v1",
    "cells_readable",
    "cells_total",
    "proxy_source",
    "notes",
]


def _preprocess_from_config(image: np.ndarray, cfg: RuntimeConfig):
    return preprocess_frame(
        image,
        index=0,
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


def run_snapshots_evaluation(
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    testdata_dir: Path = DEFAULT_TESTDATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    cfg: RuntimeConfig | None = None,
    warmup: int = 10,
    timed_runs: int = 100,
    contact_sheet: bool = True,
) -> list[dict[str, Any]]:
    snapshots_dir = Path(snapshots_dir)
    testdata_dir = Path(testdata_dir)
    results_dir = Path(results_dir)
    cfg = cfg or RuntimeConfig()
    _sheet_spec, sheet_map = _load_sheet_spec(testdata_dir, "example_1_10x10")
    manifest_path = snapshots_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run `python experiments/make_test_data.py --scenes` first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = [e for e in manifest.get("snapshots", []) if isinstance(e, dict)]

    rows: list[dict[str, Any]] = []
    raw_tiles: list[np.ndarray] = []
    tile_labels: list[str] = []
    for entry in entries:
        image_path = snapshots_dir / str(entry["file"])
        raw = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if raw is None:
            raise OSError(f"Could not read snapshot image: {image_path}")
        gray = to_gray(raw)
        gray_f = gray.astype(np.float64)
        height, width = gray.shape
        left_mean = float(gray_f[:, : max(width // 2, 1)].mean())
        right_mean = float(gray_f[:, width // 2 :].mean())
        p05, p95 = np.percentile(gray_f, [5, 95])

        def run_preprocess(img=raw):
            return _preprocess_from_config(img, cfg)

        median_ms, p95_ms = _benchmark_ms(run_preprocess, warmup=warmup, timed_runs=timed_runs)

        proxy: dict[str, Any] = {
            "score": "",
            "cells_readable": "",
            "cells_total": "",
            "source": "unavailable_until_T2_or_manual_homography",
        }
        scene = entry.get("scene") if isinstance(entry.get("scene"), dict) else None
        sheet_id = str(entry.get("sheet_id", "example_1_10x10"))
        if scene and scene.get("homography_scene_to_canonical") and sheet_id in sheet_map:
            homography = np.asarray(scene["homography_scene_to_canonical"], dtype=np.float64)
            if homography.shape == (3, 3):
                canonical_size = tuple(scene.get("canonical_size", (1280, 720)))
                rectified = cv2.warpPerspective(
                    raw,
                    homography,
                    (int(canonical_size[0]), int(canonical_size[1])),
                    flags=cv2.INTER_LINEAR,
                )
                packet = _preprocess_from_config(rectified, cfg)
                binary = packet.binary
                if binary is not None:
                    result = _proxy_score(binary, sheet_map[sheet_id])
                    proxy = {
                        "score": result["score"],
                        "cells_readable": result["cells_readable"],
                        "cells_total": result["cells_total"],
                        "source": "synthetic_ground_truth_homography",
                    }

        row: dict[str, Any] = {
            "file": entry["file"],
            "condition": entry.get("condition", ""),
            "source_kind": entry.get("source_kind", ""),
            "is_live": entry.get("is_live", ""),
            "resolution": f"{width}x{height}",
            "rotation_deg": entry.get("rotation_deg", ""),
            "perspective_tilt_deg": (
                "" if entry.get("perspective_tilt_deg") is None else entry.get("perspective_tilt_deg")
            ),
            "distance": entry.get("distance", ""),
            "lighting": entry.get("lighting", ""),
            "sharpness": sharpness(gray),
            "luma_mean": float(gray_f.mean()),
            "luma_std": float(gray_f.std()),
            "luma_p05": float(p05),
            "luma_p95": float(p95),
            "luma_range": float(p95 - p05),
            "luma_left_mean": left_mean,
            "luma_right_mean": right_mean,
            "luma_right_minus_left": right_mean - left_mean,
            "dark_fraction": float((gray < 64).mean()),
            "bright_fraction": float((gray > 200).mean()),
            "preprocess_ms_median": median_ms,
            "preprocess_ms_p95": p95_ms,
            "filter_name": cfg.filter_name,
            "ksize": cfg.ksize,
            "threshold_mode": cfg.threshold_mode,
            "block_size": cfg.block_size,
            "adaptive_c": cfg.adaptive_c,
            "clahe": int(cfg.clahe),
            "readability_proxy_v1": proxy["score"],
            "cells_readable": proxy["cells_readable"],
            "cells_total": proxy["cells_total"],
            "proxy_source": proxy["source"],
            "notes": entry.get("notes", ""),
        }
        rows.append(row)
        raw_tiles.append(_gray_tile(raw, (320, 180)))
        score_label = (
            f"proxy {float(proxy['score']):.2f}" if proxy["score"] != "" else "proxy n/a"
        )
        tile_labels.append(f"{row['condition']} | {score_label}")

    _write_csv(results_dir / "t1_snapshots.csv", rows, SNAPSHOT_FIELDS)
    if contact_sheet and raw_tiles:
        # Two rows of up to five tiles.
        columns = 5
        padded = raw_tiles + [np.zeros_like(raw_tiles[0]) for _ in range((-len(raw_tiles)) % columns)]
        padded_labels = tile_labels + [""] * (len(padded) - len(tile_labels))
        grid_tiles = [padded[i : i + columns] for i in range(0, len(padded), columns)]
        grid_labels = [padded_labels[i : i + columns] for i in range(0, len(padded), columns)]
        make_contact_sheet(
            results_dir / "contact_snapshots.png",
            grid_tiles,
            row_labels=[f"snapshots {i + 1}" for i in range(len(grid_tiles))] or [],
            col_labels=[f"col {i + 1}" for i in range(columns)],
            tile_labels=grid_labels,
            tile_size=(320, 180),
        )
    return rows


# ------------------------------------------------- 6. Performance benchmark
def run_performance_benchmark(
    testdata_dir: Path = DEFAULT_TESTDATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    cfg: RuntimeConfig | None = None,
    warmup_frames: int = 10,
    timed_frames: int = 100,
) -> dict[str, Any]:
    testdata_dir = Path(testdata_dir)
    results_dir = Path(results_dir)
    if warmup_frames < 0:
        raise ValueError("warmup_frames must be >= 0")
    if timed_frames <= 0:
        raise ValueError("timed_frames must be > 0")
    cfg = cfg or RuntimeConfig()
    frames_dir = testdata_dir / "rectified"
    if not (frames_dir / "sheet10_clean.png").is_file():
        ensure_test_data(testdata_dir, DEFAULT_SNAPSHOTS_DIR)

    bench_cfg = replace(
        cfg,
        source=str(frames_dir),
        no_display=True,
        max_frames=timed_frames,
        log_timings=None,
        loop=True,
    )
    recorder = TimingRecorder(window=60)
    source = VideoSource(str(frames_dir), loop=True)

    def _filter_label() -> str:
        if bench_cfg.filter_name in ("gaussian", "median"):
            return f"{bench_cfg.filter_name}(k{bench_cfg.ksize})"
        if bench_cfg.filter_name == "bilateral":
            return f"bilateral(d{bench_cfg.bilateral_d})"
        return "none"

    def _threshold_label() -> str:
        if bench_cfg.threshold_mode == "adaptive":
            return (
                f"adaptive(b{bench_cfg.block_size},c{bench_cfg.adaptive_c:g})"
            )
        return bench_cfg.threshold_mode

    def run_frame(index: int) -> dict[str, float]:
        timer = StageTimer()
        with timer.stage("read"):
            ok, raw = source.read()
        if not ok or raw is None:
            raise RuntimeError("Image-folder source ended unexpectedly during benchmark")
        with timer.stage("preprocess"):
            packet = preprocess_frame(
                raw,
                index=index,
                detect_scale=bench_cfg.downscale,
                filter_name=bench_cfg.filter_name,
                ksize=bench_cfg.ksize,
                bilateral_d=bench_cfg.bilateral_d,
                bilateral_sigma_color=bench_cfg.bilateral_sigma_color,
                bilateral_sigma_space=bench_cfg.bilateral_sigma_space,
                threshold_mode=bench_cfg.threshold_mode,
                block_size=bench_cfg.block_size,
                adaptive_c=bench_cfg.adaptive_c,
                clahe=bench_cfg.clahe,
            )
        summary = recorder.rolling_summary()
        has_frames = summary.frames > 0
        info = HudInfo(
            fps_instant=1000.0 / max(sum(timer.snapshot().values()), 1e-9) if has_frames else None,
            fps_median=summary.fps.median if has_frames else None,
            frame_ms=summary.frame_ms.median if has_frames else None,
            stage_ms={name: stats.median for name, stats in summary.stages_ms.items()}
            if has_frames
            else {},
            source_label=source.name,
            filter_label=_filter_label(),
            threshold_label=_threshold_label(),
            paused=False,
            debug=False,
            state_label="T1",
            status_message=None,
        )
        with timer.stage("hud"):
            render_hud(packet.raw, info)
        return timer.snapshot()

    try:
        for warmup_index in range(warmup_frames):
            run_frame(warmup_index)

        wall_start = time.perf_counter()
        for frame_index in range(timed_frames):
            timings = run_frame(warmup_frames + frame_index)
            recorder.add(timings)
        wall_elapsed = time.perf_counter() - wall_start
    finally:
        source.release()

    summary = recorder.overall_summary()
    measured_fps = timed_frames / wall_elapsed if wall_elapsed > 0 else 0.0
    target_fps = 15.0
    processing_budget_ms = 15.0
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "warmup_frames_discarded": warmup_frames,
            "timed_frames": timed_frames,
            "resolution": [bench_cfg.width, bench_cfg.height],
            "source": str(frames_dir),
            "source_kind": "image_folder",
            "display": False,
            "stages": ["read", "preprocess", "hud"],
            "notes": (
                "Headless 1280x720 loop on synthetic rectified sheets; read stage loads PNG "
                "from disk (page cache warm), display disabled. Headless loop FPS is not "
                "camera-capped; live camera FPS depends on camera/exposure."
            ),
        },
        "source": {
            "name": str(frames_dir),
            "kind": "image_folder",
            "is_live": False,
        },
        "config": asdict(bench_cfg),
        "environment": environment_info(),
        "frames_processed": recorder.total_frames,
        "overall": summary.to_dict(),
        "rolling": recorder.rolling_summary().to_dict(),
        "wall_time_s": wall_elapsed,
        "measured_fps_mean": measured_fps,
        "median_fps": summary.fps.median,
        "performance_target": {
            "min_median_fps": target_fps,
            "median_fps": summary.fps.median,
            "meets_median_fps_target": bool(summary.fps.median >= target_fps),
            "processing_budget_ms": processing_budget_ms,
            "median_processing_ms": summary.processing_ms.median,
            "meets_processing_budget": bool(summary.processing_ms.median <= processing_budget_ms),
        },
    }
    write_json(results_dir / "t1_performance.json", report)
    return report


# ----------------------------------------------------------- summary + CLI
def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def build_summary(
    *,
    filter_rows: Sequence[Mapping[str, Any]] | None = None,
    threshold_rows: Sequence[Mapping[str, Any]] | None = None,
    motion_rows: Sequence[Mapping[str, Any]] | None = None,
    snapshot_rows: Sequence[Mapping[str, Any]] | None = None,
    performance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = RuntimeConfig()
    summary: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": environment_info(),
        "chosen_defaults": {
            "filter_name": cfg.filter_name,
            "ksize": cfg.ksize,
            "bilateral_d": cfg.bilateral_d,
            "bilateral_sigma_color": cfg.bilateral_sigma_color,
            "bilateral_sigma_space": cfg.bilateral_sigma_space,
            "threshold_mode": cfg.threshold_mode,
            "block_size": cfg.block_size,
            "adaptive_c": cfg.adaptive_c,
            "clahe": cfg.clahe,
            "downscale": cfg.downscale,
            "rationale": (
                "Median k=5 is the fastest filter that stays usable under both Gaussian noise and "
                "salt & pepper; adaptive b=51/C=10 is the best adaptive grid point for uneven "
                "lighting and noise once the pre-filter is applied. Selected from "
                "data/results/t1_filters.csv, t1_thresholds.csv and t1_performance.json."
            ),
        },
    }
    if filter_rows:
        grouped: dict[str, list[Mapping[str, Any]]] = {}
        by_filter: dict[str, list[Mapping[str, Any]]] = {}
        for row in filter_rows:
            grouped.setdefault(str(row["input_degradation"]), []).append(row)
            by_filter.setdefault(str(row["filter"]), []).append(row)
        best_by_input: dict[str, Any] = {}
        for label, rows in grouped.items():
            best = max(
                rows,
                key=lambda r: (float(r["readability_proxy_v1"]), -float(r["runtime_ms_median"])),
            )
            psnr_value = float(best["psnr_db_vs_clean"])
            best_by_input[label] = {
                "filter": best["filter"],
                "proxy": float(best["readability_proxy_v1"]),
                "runtime_ms_median": float(best["runtime_ms_median"]),
                "psnr_db": "inf" if math.isinf(psnr_value) else psnr_value,
            }
        mean_proxy_by_filter = {
            label: _mean([float(r["readability_proxy_v1"]) for r in rows])
            for label, rows in by_filter.items()
        }
        mean_runtime_by_filter = {
            label: _mean([float(r["runtime_ms_median"]) for r in rows])
            for label, rows in by_filter.items()
        }
        summary["filters"] = {
            "rows": len(filter_rows),
            "proxy_config": _proxy_config_label(),
            "best_proxy_filter_by_input": best_by_input,
            "mean_proxy_by_filter": mean_proxy_by_filter,
            "mean_runtime_ms_by_filter": mean_runtime_by_filter,
            "conclusion": (
                "PSNR alone misleads: Gaussian k=5 is fastest and wins on its own noise type "
                "but fails salt & pepper (proxy 0.02-0.04); median k=5 is strong on both "
                "Gaussian noise and salt & pepper (mean proxy 0.958 at ~0.87 ms/frame); "
                "bilateral d=7 is similar in proxy (0.948) but ~6x slower. Median k=5 is the "
                "default; see per-input rows in t1_filters.csv."
            ),
        }
    if threshold_rows:
        methods = sorted({(str(r["method"]), int(r["clahe"])) for r in threshold_rows})
        method_agg: dict[str, dict[str, Any]] = {}
        for method, clahe_flag in methods:
            rows = [
                r
                for r in threshold_rows
                if str(r["method"]) == method and int(r["clahe"]) == clahe_flag
            ]
            key = method + ("+clahe" if clahe_flag else "")
            method_agg[key] = {
                "rows": len(rows),
                "mean_proxy": _mean([float(r["readability_proxy_v1"]) for r in rows]),
                "mean_ink_iou": _mean([float(r["ink_iou_vs_clean_otsu"]) for r in rows]),
                "mean_runtime_ms": _mean([float(r["runtime_ms_median"]) for r in rows]),
            }
        selected_keys = ("otsu", "otsu+clahe", "adaptive_b31_c5", "adaptive_b51_c10", "adaptive_b51_c10+clahe")
        summary["thresholds"] = {
            "rows": len(threshold_rows),
            "mean_by_method": method_agg,
            "selected_methods": {
                key: method_agg[key] for key in selected_keys if key in method_agg
            },
            "conclusion": (
                "Otsu is strong on uniform/low-contrast clean sheets but collapses under linear "
                "gradient and shadow (clean proxy 0.70/0.35); CLAHE rescues the clean gradient "
                "but amplifies noise and hurts shadow/noise. Adaptive wins on every clean "
                "lighting condition, but without a pre-filter it amplifies Gaussian noise "
                "(proxy <=0.03 on sigma=10); this is why the default pairs adaptive b=51/C=10 "
                "with the median k=5 pre-filter (see t1_filters.csv)."
            ),
        }
    if motion_rows:
        no_recovery_clean = [
            r
            for r in motion_rows
            if r["recovery"] == "none" and float(r["noise_sigma"]) == 0.0
        ]
        no_recovery_noisy = [
            r
            for r in motion_rows
            if r["recovery"] == "none" and float(r["noise_sigma"]) > 0.0
        ]
        clean_reference_values = [
            float(r["input_sharpness"]) / float(r["input_sharpness_norm"])
            for r in no_recovery_clean
            if float(r["input_sharpness_norm"]) > 0
        ]
        clean_reference_sharpness = (
            float(np.median(clean_reference_values)) if clean_reference_values else None
        )
        clean_curve: list[dict[str, Any]] = []
        for length in sorted({int(r["length_px"]) for r in no_recovery_clean}):
            for angle in sorted({
                float(r["angle_deg"])
                for r in no_recovery_clean
                if int(r["length_px"]) == length
            }):
                match = [
                    r
                    for r in no_recovery_clean
                    if int(r["length_px"]) == length and float(r["angle_deg"]) == angle
                ]
                if match:
                    row = match[0]
                    clean_curve.append(
                        {
                            "length_px": length,
                            "angle_deg": angle,
                            "input_sharpness": float(row["input_sharpness"]),
                            "input_sharpness_norm": float(row["input_sharpness_norm"]),
                            "psnr_db": float(row["psnr_db_vs_clean"]),
                            "proxy": float(row["readability_proxy_v1"]),
                        }
                    )
        recovery_means: dict[str, dict[str, dict[str, float | None]]] = {}
        lengths_sorted = sorted({int(r["length_px"]) for r in motion_rows})
        for recovery in sorted({str(r["recovery"]) for r in motion_rows}):
            per_noise: dict[str, dict[str, float | None]] = {}
            for noise_label, noise_value in (("clean", 0.0), ("gaussian_s10", 10.0)):
                per_length: dict[str, float | None] = {}
                for length in lengths_sorted:
                    rows = [
                        r
                        for r in motion_rows
                        if str(r["recovery"]) == recovery
                        and float(r["length_px"]) == length
                        and float(r["noise_sigma"] or 0.0) == noise_value
                    ]
                    per_length[str(length)] = _mean(
                        [float(r["readability_proxy_v1"]) for r in rows]
                    )
                per_noise[noise_label] = per_length
            recovery_means[recovery] = per_noise
        summary["motion_blur"] = {
            "rows": len(motion_rows),
            "noisy_rows": len(
                [r for r in motion_rows if float(r["noise_sigma"] or 0.0) > 0]
            ),
            "clean_reference_sharpness": clean_reference_sharpness,
            "clean_no_recovery_points": clean_curve,
            "recovery_mean_proxy_by_length": recovery_means,
            "candidate_t_blur": {
                "normalized_sharpness": BLUR_GATE_NORM_CANDIDATE,
                "absolute_laplacian_variance": (
                    BLUR_GATE_NORM_CANDIDATE * clean_reference_sharpness
                    if clean_reference_sharpness is not None
                    else None
                ),
                "basis": (
                    "Placed between the max sharpness of L>=11 frames (~0.355) and the "
                    "sharpness of axis-aligned L=5 frames (~0.427-0.434): accepts only the "
                    "sharpest L=5 frames (proxy 0.96-0.97) and rejects all L>=11 frames "
                    "(proxy 0.59-0.82) plus diagonal L=5 frames (proxy 0.91)."
                ),
                "caveat": (
                    "Sharpness is direction-dependent (diagonal L=5 scores ~0.18-0.21, "
                    "below axis-aligned L=11), and raw noise inflates Laplacian variance "
                    "(sigma=10 frames score 0.73-1.08 normalized). T4 should compute the gate "
                    "on denoised/downscaled frames and recalibrate against a live reference."
                ),
            },
            "noisy_input_sharpness_norm_range": [
                min(
                    (float(r["input_sharpness_norm"]) for r in no_recovery_noisy),
                    default=None,
                ),
                max(
                    (float(r["input_sharpness_norm"]) for r in no_recovery_noisy),
                    default=None,
                ),
            ],
            "conclusion": (
                "Mean proxy drops from ~0.94 at L=5 px to ~0.73 at L=11, ~0.70 at L=21 and "
                "~0.62 at L=31; post-blur filters barely change clean blurred frames (edge "
                "information is gone). On blurred+sigma=10 frames, unfiltered proxy collapses "
                "(<=0.13) while Gaussian/Median/Bilateral all restore the underlying blur "
                "curve (L=5 ~0.96-0.98, L=11 ~0.73, L=31 ~0.53-0.55). T4 should reject "
                "blurred frames instead of trying to recover them."
            ),
        }
    if snapshot_rows:
        proxy_values = [
            float(r["readability_proxy_v1"])
            for r in snapshot_rows
            if r["readability_proxy_v1"] != "" and r["readability_proxy_v1"] is not None
        ]
        synthetic_count = sum(
            1 for r in snapshot_rows if r["source_kind"] == "synthetic_scene"
        )
        real_camera_count = sum(1 for r in snapshot_rows if r["source_kind"] == "camera")
        condition_scores = {
            str(r["condition"]): (
                float(r["readability_proxy_v1"])
                if r["readability_proxy_v1"] != "" and r["readability_proxy_v1"] is not None
                else None
            )
            for r in snapshot_rows
        }
        min_condition = (
            min(
                ((cond, score) for cond, score in condition_scores.items() if score is not None),
                key=lambda item: item[1],
            )[0]
            if proxy_values
            else None
        )
        summary["snapshots"] = {
            "rows": len(snapshot_rows),
            "conditions": [str(r["condition"]) for r in snapshot_rows],
            "condition_proxy": condition_scores,
            "synthetic_count": synthetic_count,
            "real_camera_count": real_camera_count,
            "real_camera_required": 10,
            "needs_real_camera_capture": real_camera_count < 10,
            "mean_readability_proxy_v1": _mean(proxy_values),
            "min_readability_proxy_v1": (
                min(proxy_values) if proxy_values else None
            ),
            "min_proxy_condition": min_condition,
            "note": (
                "Synthetic scenes use their stored ground-truth homography for proxy_v1; "
                "real snapshots need T2 detection or manual homography before proxy scoring. "
                "proxy_v1 measures cell legibility segmentation, not word OCR accuracy; T3 "
                "must replace/add real reader accuracy."
            ),
            "conclusion": (
                "All conditions except motion blur remain readable (proxy >= ~0.87); motion "
                "blur is the hardest condition. These are synthetic fallback scenes; ~10 real "
                "camera snapshots are still required before final evaluation."
                if synthetic_count
                else "Evaluated stored snapshots; see per-condition proxy values."
            ),
        }
    if performance:
        summary["performance"] = {
            "median_processing_ms": performance["performance_target"]["median_processing_ms"],
            "median_frame_ms": performance["overall"]["frame_ms"]["median"],
            "median_fps": performance["median_fps"],
            "measured_fps_mean": performance["measured_fps_mean"],
            "meets_median_fps_target": performance["performance_target"]["meets_median_fps_target"],
            "meets_processing_budget": performance["performance_target"]["meets_processing_budget"],
            "stages_ms_median": {
                name: stats["median"]
                for name, stats in performance["overall"]["stages_ms"].items()
            },
            "target_fps": performance["performance_target"]["min_median_fps"],
            "processing_budget_ms": performance["performance_target"]["processing_budget_ms"],
        }
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run T1 experiments and performance benchmark.")
    parser.add_argument("--testdata-dir", default=str(DEFAULT_TESTDATA_DIR))
    parser.add_argument("--snapshots-dir", default=str(DEFAULT_SNAPSHOTS_DIR))
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--warmup", type=int, default=10, help="Timing warmup runs (default: 10).")
    parser.add_argument("--timed-runs", type=int, default=100, help="Timed runs per config (default: 100).")
    parser.add_argument("--benchmark-warmup", type=int, default=10)
    parser.add_argument("--benchmark-frames", type=int, default=100)
    parser.add_argument("--no-contact-sheets", action="store_true")
    modes = parser.add_argument_group("experiments (default: --all if none given)")
    modes.add_argument("--all", action="store_true")
    modes.add_argument("--filters", action="store_true")
    modes.add_argument("--thresholds", action="store_true")
    modes.add_argument("--motion-blur", action="store_true")
    modes.add_argument("--snapshots", action="store_true")
    modes.add_argument("--performance", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    selected = {
        "filters": args.filters,
        "thresholds": args.thresholds,
        "motion_blur": args.motion_blur,
        "snapshots": args.snapshots,
        "performance": args.performance,
    }
    if args.all or not any(selected.values()):
        selected = {key: True for key in selected}

    testdata_dir = Path(args.testdata_dir)
    snapshots_dir = Path(args.snapshots_dir)
    results_dir = Path(args.results_dir)
    ensure_test_data(testdata_dir, snapshots_dir)

    filter_rows = threshold_rows = motion_rows = snapshot_rows = None
    performance = None
    make_sheets = not args.no_contact_sheets

    if selected["filters"]:
        filter_rows = run_filter_experiment(
            testdata_dir,
            results_dir,
            warmup=args.warmup,
            timed_runs=args.timed_runs,
            contact_sheet=make_sheets,
        )
        print(f"filters: wrote {len(filter_rows)} rows -> {results_dir / 't1_filters.csv'}")
    if selected["thresholds"]:
        threshold_rows = run_threshold_experiment(
            testdata_dir,
            results_dir,
            warmup=args.warmup,
            timed_runs=args.timed_runs,
            contact_sheet=make_sheets,
        )
        print(f"thresholds: wrote {len(threshold_rows)} rows -> {results_dir / 't1_thresholds.csv'}")
    if selected["motion_blur"]:
        motion_rows = run_motion_blur_experiment(
            testdata_dir,
            results_dir,
            contact_sheet=make_sheets,
        )
        print(f"motion blur: wrote {len(motion_rows)} rows -> {results_dir / 't1_motion_blur.csv'}")
    if selected["snapshots"]:
        snapshot_rows = run_snapshots_evaluation(
            snapshots_dir,
            testdata_dir,
            results_dir,
            warmup=args.warmup,
            timed_runs=args.timed_runs,
            contact_sheet=make_sheets,
        )
        print(f"snapshots: wrote {len(snapshot_rows)} rows -> {results_dir / 't1_snapshots.csv'}")
    if selected["performance"]:
        performance = run_performance_benchmark(
            testdata_dir,
            results_dir,
            warmup_frames=args.benchmark_warmup,
            timed_frames=args.benchmark_frames,
        )
        print(
            "performance: median proc "
            f"{performance['performance_target']['median_processing_ms']:.2f} ms, "
            f"median loop FPS {performance['median_fps']:.1f} -> "
            f"{results_dir / 't1_performance.json'}"
        )

    summary = build_summary(
        filter_rows=filter_rows,
        threshold_rows=threshold_rows,
        motion_rows=motion_rows,
        snapshot_rows=snapshot_rows,
        performance=performance,
    )
    write_json(results_dir / "t1_summary.json", summary)
    print(f"summary -> {results_dir / 't1_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
