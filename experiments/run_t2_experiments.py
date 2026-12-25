"""Run T2 experiments: grid detection, perspective rectification and cell map.

Writes to ``data/results/``:

* ``t2_sheet_sizes.csv``   — canonical 10×10 and synthetic 12×12 sheets
* ``t2_set_a.csv``         — all 42 degraded Set A variants (10×10)
* ``t2_scenes.csv``        — Set B snapshots (synthetic fallback homography GT)
* ``t2_negatives.csv``     — frames without a grid (must be rejected as no_grid)
* ``t2_examples.csv``      — provided ``example_1.png`` / ``example_2.jpg``
* ``t2_performance.json``  — headless 1280×720 detect-only + full T1+T2 loop
* ``t2_summary.json``      — aggregated metrics + data-derived conclusions
* ``contact_t2_*.png``     — visual contact sheets for the report
* ``t2_example_*_overlay.png`` / ``t2_example_*_rectified.png``

Ground truth
------------
* Set A corners/centers come from ``sheets.json`` (``grid_inner_bbox`` and
  ``cells``).
* Set B synthetic scenes use ``scene.homography_page_to_scene`` to project the
  page grid inner corners (page coordinates from ``sheets.json``
  ``source_grid_inner_bbox``) into scene coordinates.  These entries remain
  labelled ``source_kind="synthetic_scene"`` (honest fallback; real captures
  have no ground-truth homography and are reported without pixel errors).
* ``example_2.jpg`` is qualitative only (visually 12×12, no annotations).
* Negatives are deterministic generated frames without a word-search grid.

Usage::

    python experiments/run_t2_experiments.py --all
    python experiments/run_t2_experiments.py --set-a --scenes --negatives
    python experiments/run_t2_experiments.py --sheet-sizes --examples --performance
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ar_wordsearch.config import DEFAULT_GRID_CELL_PX, RuntimeConfig  # noqa: E402
from ar_wordsearch.grid import (  # noqa: E402
    ANALYSIS_SIZE,
    DEFAULT_MAX_GRID_SIZE,
    DEFAULT_MIN_GRID_SIZE,
    detect_grid,
    draw_grid_overlay,
)
from ar_wordsearch.hud import HudInfo, render_hud  # noqa: E402
from ar_wordsearch.preprocess import (  # noqa: E402
    downscale_for_detection,
    preprocess_frame,
    to_gray,
)
from ar_wordsearch.timing import (  # noqa: E402
    StageTimer,
    TimingRecorder,
    environment_info,
    write_json,
)
from ar_wordsearch.video_source import VideoSource  # noqa: E402
from experiments.run_t1_experiments import (  # noqa: E402
    _benchmark_ms,
    _write_csv,
    ensure_test_data,
    make_contact_sheet,
)

DEFAULT_TESTDATA_DIR = REPO_ROOT / "data" / "testdata"
DEFAULT_SNAPSHOTS_DIR = REPO_ROOT / "data" / "snapshots" / "live"
DEFAULT_EXAMPLES_DIR = REPO_ROOT / "Examples"
DEFAULT_RESULTS_DIR = REPO_ROOT / "data" / "results"

DETECT_SCALE = 0.5
TARGET_MIN_FPS = 15.0

SET_A_FIELDS = [
    "file",
    "sheet_id",
    "label",
    "kind",
    "expected_rows",
    "expected_cols",
    "found",
    "detected_rows",
    "detected_cols",
    "size_correct",
    "score",
    "corners_refined",
    "candidates_considered",
    "corner_err_mean_px",
    "corner_err_max_px",
    "corner_err_raw_mean_px",
    "corner_err_raw_max_px",
    "center_err_mean_px",
    "center_err_max_px",
    "detect_ms",
    "reason",
]

SCENE_FIELDS = [
    "file",
    "condition",
    "source_kind",
    "is_live",
    "expected_rows",
    "expected_cols",
    "found",
    "detected_rows",
    "detected_cols",
    "size_correct",
    "score",
    "corners_refined",
    "candidates_considered",
    "corner_err_mean_px",
    "corner_err_max_px",
    "corner_err_raw_mean_px",
    "corner_err_raw_max_px",
    "center_err_mean_px",
    "center_err_max_px",
    "detect_ms",
    "reason",
    "notes",
]

SHEET_SIZE_FIELDS = [
    "sheet_id",
    "file",
    "source",
    "expected_rows",
    "expected_cols",
    "found",
    "detected_rows",
    "detected_cols",
    "size_correct",
    "score",
    "corners_refined",
    "candidates_considered",
    "corner_err_mean_px",
    "corner_err_max_px",
    "corner_err_raw_mean_px",
    "corner_err_raw_max_px",
    "center_err_mean_px",
    "center_err_max_px",
    "detect_ms",
    "reason",
    "notes",
]

EXAMPLE_FIELDS = [
    "name",
    "file",
    "expected_rows",
    "expected_cols",
    "found",
    "detected_rows",
    "detected_cols",
    "size_correct",
    "score",
    "corners_refined",
    "candidates_considered",
    "detect_ms",
    "reason",
    "notes",
]

NEGATIVE_FIELDS = [
    "name",
    "description",
    "width",
    "height",
    "found",
    "reason",
    "rejected",
    "score",
    "candidates_considered",
    "detect_ms",
]

SET_A_CONTACT_LABELS = (
    "clean",
    "gaussian_s20",
    "salt_pepper_2pct",
    "illumination_gradient",
    "low_contrast",
    "motion_blur_L11_a0",
    "motion_blur_L31_a0",
    "motion_blur_L31_a45_g10",
    "motion_blur_L31_a0_g10",
    "motion_blur_L31_a90_g10",
)


# --------------------------------------------------------------------- helpers
def _read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f"Could not read grayscale image: {path}")
    return image


def _quad_from_bbox(bbox: Sequence[float]) -> np.ndarray:
    x, y, w, h = (float(v) for v in bbox)
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float64)


def _transform_points(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    homog = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
    out = homog @ np.asarray(homography, dtype=np.float64).T
    return out[:, :2] / out[:, 2:3]


def _corner_errors(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """Mean/max corner error in pixels allowing a cyclic shift.

    A cyclic shift lets a rotated page map its image-space top-left corner to
    any physical page corner while still requiring clockwise corner order.
    """
    pred = np.asarray(pred, dtype=np.float64).reshape(4, 2)
    gt = np.asarray(gt, dtype=np.float64).reshape(4, 2)
    best_mean = float("inf")
    best_max = float("inf")
    for shift in range(4):
        shifted = np.roll(gt, -shift, axis=0)
        dist = np.linalg.norm(pred - shifted, axis=1)
        mean = float(dist.mean())
        if mean < best_mean:
            best_mean = mean
            best_max = float(dist.max())
    return best_mean, best_max


def _center_errors(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """Symmetric nearest-neighbour center error (permutation invariant)."""
    pred = np.asarray(pred, dtype=np.float64).reshape(-1, 2)
    gt = np.asarray(gt, dtype=np.float64).reshape(-1, 2)
    if pred.size == 0 or gt.size == 0:
        return float("nan"), float("nan")
    dmat = np.linalg.norm(pred[:, None, :] - gt[None, :, :], axis=2)
    pred_to_gt = dmat.min(axis=1)
    gt_to_pred = dmat.min(axis=0)
    mean = 0.5 * (float(pred_to_gt.mean()) + float(gt_to_pred.mean()))
    maximum = max(float(pred_to_gt.max()), float(gt_to_pred.max()))
    return mean, maximum


def _side_length_ok(rows: int, cols: int, min_cells: int, max_cells: int) -> bool:
    return min_cells <= rows <= max_cells and min_cells <= cols <= max_cells


def _detect_frame(
    gray: np.ndarray, *, cell_px: int = DEFAULT_GRID_CELL_PX, refine: bool = True
) -> Any:
    """Run T2 exactly as the live pipeline does on pre-filter grayscale."""
    detect_input = downscale_for_detection(gray, DETECT_SCALE)
    return detect_grid(
        gray,
        raw_gray=gray,
        detect_input=detect_input,
        detect_scale=DETECT_SCALE,
        cell_px=cell_px,
        refine=refine,
    )


def _timed_detection(
    gray: np.ndarray, *, cell_px: int = DEFAULT_GRID_CELL_PX, refine: bool = True
) -> tuple[Any, float]:
    start = time.perf_counter()
    detection = _detect_frame(gray, cell_px=cell_px, refine=refine)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return detection, elapsed_ms


def _evaluate_detection(
    detection: Any,
    *,
    expected_rows: int | None = None,
    expected_cols: int | None = None,
    gt_corners: np.ndarray | None = None,
    gt_centers: np.ndarray | None = None,
    raw_detection: Any | None = None,
) -> dict[str, Any]:
    found = bool(detection.found)
    detected_rows = int(detection.rows) if found else 0
    detected_cols = int(detection.cols) if found else 0
    size_correct = bool(
        found
        and expected_rows is not None
        and expected_cols is not None
        and detected_rows == int(expected_rows)
        and detected_cols == int(expected_cols)
    )
    result: dict[str, Any] = {
        "found": found,
        "detected_rows": detected_rows,
        "detected_cols": detected_cols,
        "size_correct": size_correct,
        "score": float(detection.score),
        "corners_refined": bool(detection.corners_refined),
        "candidates_considered": int(detection.candidates_considered),
        "corner_err_mean_px": None,
        "corner_err_max_px": None,
        "corner_err_raw_mean_px": None,
        "corner_err_raw_max_px": None,
        "center_err_mean_px": None,
        "center_err_max_px": None,
        "reason": str(detection.reason),
    }
    if found and gt_corners is not None:
        mean, maximum = _corner_errors(detection.corners, gt_corners)
        result["corner_err_mean_px"] = mean
        result["corner_err_max_px"] = maximum
    if found and gt_centers is not None:
        centers = detection.centers
        if centers is not None:
            mean, maximum = _center_errors(centers, gt_centers)
            result["center_err_mean_px"] = mean
            result["center_err_max_px"] = maximum
    if found and raw_detection is not None and raw_detection.found and gt_corners is not None:
        mean, maximum = _corner_errors(raw_detection.corners, gt_corners)
        result["corner_err_raw_mean_px"] = mean
        result["corner_err_raw_max_px"] = maximum
    return result


def _fit_tile(
    image: np.ndarray,
    size: tuple[int, int] = (320, 180),
    *,
    background: tuple[int, int, int] = (28, 30, 34),
) -> np.ndarray:
    """Letterbox an image (grayscale or BGR) into a fixed BGR tile."""
    if image is None:
        return np.full((size[1], size[0], 3), background, dtype=np.uint8)
    if image.ndim == 2:
        tile_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        tile_image = image
    tw, th = size
    if tile_image.shape[1] == tw and tile_image.shape[0] == th:
        return tile_image.copy()
    scale = min(tw / float(tile_image.shape[1]), th / float(tile_image.shape[0]))
    nw = max(1, int(round(tile_image.shape[1] * scale)))
    nh = max(1, int(round(tile_image.shape[0] * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(tile_image, (nw, nh), interpolation=interpolation)
    tile = np.full((th, tw, 3), background, dtype=np.uint8)
    x0 = (tw - nw) // 2
    y0 = (th - nh) // 2
    tile[y0 : y0 + nh, x0 : x0 + nw] = resized
    return tile


def _load_sheets(testdata_dir: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    path = testdata_dir / "sheets.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run `python experiments/make_test_data.py --all` first."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    sheets = [dict(item) for item in payload.get("sheets", [])]
    return sheets, {item["id"]: item for item in sheets}


def _load_variants(testdata_dir: Path) -> list[dict[str, Any]]:
    path = testdata_dir / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run `python experiments/make_test_data.py --all` first."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [dict(item) for item in payload.get("variants", [])]


# ----------------------------------------------------------- sheet size checks
def run_sheet_sizes(
    testdata_dir: Path = DEFAULT_TESTDATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    cell_px: int = DEFAULT_GRID_CELL_PX,
) -> list[dict[str, Any]]:
    testdata_dir = Path(testdata_dir)
    results_dir = Path(results_dir)
    sheets, _by_id = _load_sheets(testdata_dir)
    rendered = [sheet for sheet in sheets if sheet.get("rendered")]
    if not rendered:
        raise ValueError("sheets.json has no rendered canonical sheets")
    _detect_frame(
        _read_gray(testdata_dir / rendered[0]["rendered"]), cell_px=cell_px
    )  # warm caches

    rows_out: list[dict[str, Any]] = []
    for sheet in rendered:
        path = testdata_dir / sheet["rendered"]
        gray = _read_gray(path)
        expected_rows = int(sheet["rows"])
        expected_cols = int(sheet["cols"])
        gt_corners = _quad_from_bbox(sheet["grid_inner_bbox"])
        gt_centers = np.array(
            [
                [cell["x"] + cell["w"] / 2.0, cell["y"] + cell["h"] / 2.0]
                for cell in sheet["cells"]
            ],
            dtype=np.float64,
        )
        detection, detect_ms = _timed_detection(gray, cell_px=cell_px)
        raw_detection = _detect_frame(gray, cell_px=cell_px, refine=False)
        metrics = _evaluate_detection(
            detection,
            expected_rows=expected_rows,
            expected_cols=expected_cols,
            gt_corners=gt_corners,
            gt_centers=gt_centers,
            raw_detection=raw_detection,
        )
        note = ""
        if sheet["id"] == "synth_12x12":
            note = (
                "T1 canonical render clips the centered 11px synthetic frame stroke: "
                "visible frame inner edge is ~2.5px before grid_inner_bbox; detected "
                "corners track the visible dark frame edge (grid size 12x12 still correct)."
            )
        row = {
            "sheet_id": sheet["id"],
            "file": sheet["rendered"],
            "source": sheet.get("source", ""),
            "expected_rows": expected_rows,
            "expected_cols": expected_cols,
            "detect_ms": detect_ms,
            "notes": note,
            **metrics,
        }
        rows_out.append(row)
    _write_csv(results_dir / "t2_sheet_sizes.csv", rows_out, SHEET_SIZE_FIELDS)
    return rows_out


# --------------------------------------------------------------- Set A variants
def run_set_a(
    testdata_dir: Path = DEFAULT_TESTDATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    cell_px: int = DEFAULT_GRID_CELL_PX,
    contact_sheet: bool = True,
) -> list[dict[str, Any]]:
    testdata_dir = Path(testdata_dir)
    results_dir = Path(results_dir)
    _sheets, by_id = _load_sheets(testdata_dir)
    variants = _load_variants(testdata_dir)
    if not variants:
        raise ValueError("Set A manifest has no variants")

    warm = _read_gray(testdata_dir / variants[0]["file"])
    _detect_frame(warm, cell_px=cell_px)  # warm lru caches / OpenCV

    rows_out: list[dict[str, Any]] = []
    overlays: dict[str, np.ndarray] = {}
    warps: dict[str, np.ndarray] = {}
    for entry in variants:
        path = testdata_dir / entry["file"]
        gray = _read_gray(path)
        sheet = by_id.get(entry.get("sheet_id", "example_1_10x10"))
        if sheet is None:
            raise KeyError(f"Unknown sheet_id {entry.get('sheet_id')!r} in {path}")
        expected_rows = int(sheet["rows"])
        expected_cols = int(sheet["cols"])
        gt_corners = _quad_from_bbox(sheet["grid_inner_bbox"])
        gt_centers = np.array(
            [
                [cell["x"] + cell["w"] / 2.0, cell["y"] + cell["h"] / 2.0]
                for cell in sheet["cells"]
            ],
            dtype=np.float64,
        )
        detection, detect_ms = _timed_detection(gray, cell_px=cell_px)
        raw_detection = _detect_frame(gray, cell_px=cell_px, refine=False)
        metrics = _evaluate_detection(
            detection,
            expected_rows=expected_rows,
            expected_cols=expected_cols,
            gt_corners=gt_corners,
            gt_centers=gt_centers,
            raw_detection=raw_detection,
        )
        row = {
            "file": entry["file"],
            "sheet_id": entry.get("sheet_id", ""),
            "label": entry["label"],
            "kind": entry.get("kind", ""),
            "expected_rows": expected_rows,
            "expected_cols": expected_cols,
            "detect_ms": detect_ms,
            **metrics,
        }
        rows_out.append(row)
        if entry["label"] in SET_A_CONTACT_LABELS:
            overlay = draw_grid_overlay(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), detection)
            overlays[entry["label"]] = overlay
            warps[entry["label"]] = (
                detection.warped
                if detection.found and detection.warped is not None
                else np.full((240, 240), 32, dtype=np.uint8)
            )

    _write_csv(results_dir / "t2_set_a.csv", rows_out, SET_A_FIELDS)

    if contact_sheet:
        labels = [label for label in SET_A_CONTACT_LABELS if label in overlays]
        tiles = []
        tile_labels = []
        for label in labels:
            row = next(item for item in rows_out if item["label"] == label)
            status = (
                f"GRID {row['detected_rows']}x{row['detected_cols']}"
                if row["found"]
                else "NO GRID"
            )
            error_txt = (
                f" err {row['corner_err_mean_px']:.2f}px"
                if row["corner_err_mean_px"] is not None
                else ""
            )
            tiles.append(
                [
                    _fit_tile(overlays[label], (320, 180)),
                    _fit_tile(warps[label], (320, 180)),
                ]
            )
            tile_labels.append(
                [f"{status} score={row['score']:.2f}{error_txt}", "rectified grid"]
            )
        make_contact_sheet(
            results_dir / "contact_t2_set_a.png",
            tiles,
            row_labels=labels,
            col_labels=["detected overlay", "rectified grid"],
            tile_labels=tile_labels,
            tile_size=(320, 180),
        )
    return rows_out


# --------------------------------------------------------------- Set B scenes
def _load_scene_entries(snapshots_dir: Path) -> list[dict[str, Any]]:
    manifest_path = snapshots_dir / "manifest.json"
    if manifest_path.is_file():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = [dict(item) for item in payload.get("snapshots", [])]
        if entries:
            return entries
    files = sorted(
        p
        for p in snapshots_dir.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    )
    return [
        {
            "file": path.name,
            "condition": path.stem,
            "source_kind": "unknown",
            "is_live": False,
            "notes": "",
        }
        for path in files
    ]


def run_scenes(
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    testdata_dir: Path = DEFAULT_TESTDATA_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    cell_px: int = DEFAULT_GRID_CELL_PX,
    contact_sheet: bool = True,
) -> list[dict[str, Any]]:
    snapshots_dir = Path(snapshots_dir)
    testdata_dir = Path(testdata_dir)
    results_dir = Path(results_dir)
    entries = _load_scene_entries(snapshots_dir)
    if not entries:
        raise FileNotFoundError(f"No snapshots found in {snapshots_dir}")
    _sheets, by_id = _load_sheets(testdata_dir)
    base_sheet = by_id["example_1_10x10"]
    page_inner_bbox = base_sheet["source_grid_inner_bbox"]
    page_rows = int(base_sheet["rows"])
    page_cols = int(base_sheet["cols"])
    ix, iy, iw, ih = (float(v) for v in page_inner_bbox)
    page_corners = _quad_from_bbox(page_inner_bbox)
    cell_w = iw / float(page_cols)
    cell_h = ih / float(page_rows)
    page_centers = np.array(
        [
            [ix + (col + 0.5) * cell_w, iy + (row + 0.5) * cell_h]
            for row in range(page_rows)
            for col in range(page_cols)
        ],
        dtype=np.float64,
    )

    warm_path = snapshots_dir / entries[0]["file"]
    _detect_frame(_read_gray(warm_path), cell_px=cell_px)

    rows_out: list[dict[str, Any]] = []
    tiles = []
    tile_labels = []
    row_labels = []
    for entry in entries:
        path = snapshots_dir / entry["file"]
        gray = _read_gray(path)
        sheet_id = entry.get("sheet_id", "example_1_10x10")
        sheet = by_id.get(sheet_id, base_sheet)
        expected_rows = int(sheet["rows"])
        expected_cols = int(sheet["cols"])
        gt_corners: np.ndarray | None = None
        gt_centers: np.ndarray | None = None
        scene_geometry = entry.get("scene")
        if isinstance(scene_geometry, Mapping):
            homography = scene_geometry.get("homography_page_to_scene")
            if homography is not None:
                homography_arr = np.asarray(homography, dtype=np.float64)
                gt_corners = _transform_points(page_corners, homography_arr)
                gt_centers = _transform_points(page_centers, homography_arr)

        detection, detect_ms = _timed_detection(gray, cell_px=cell_px)
        raw_detection = _detect_frame(gray, cell_px=cell_px, refine=False)
        metrics = _evaluate_detection(
            detection,
            expected_rows=expected_rows,
            expected_cols=expected_cols,
            gt_corners=gt_corners,
            gt_centers=gt_centers,
            raw_detection=raw_detection,
        )
        source_kind = str(entry.get("source_kind", "unknown"))
        notes = str(entry.get("notes", ""))
        if gt_corners is None:
            notes = (notes + " " if notes else "") + (
                "No ground-truth homography for this capture; pixel error columns are blank."
            )
        row = {
            "file": entry["file"],
            "condition": str(entry.get("condition", Path(entry["file"]).stem)),
            "source_kind": source_kind,
            "is_live": bool(entry.get("is_live", False)),
            "expected_rows": expected_rows,
            "expected_cols": expected_cols,
            "detect_ms": detect_ms,
            "notes": notes,
            **metrics,
        }
        rows_out.append(row)

        if contact_sheet:
            condition = row["condition"]
            overlay = draw_grid_overlay(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), detection)
            warped = (
                detection.warped
                if detection.found and detection.warped is not None
                else np.full((240, 240), 32, dtype=np.uint8)
            )
            status = (
                f"GRID {row['detected_rows']}x{row['detected_cols']}"
                if row["found"]
                else "NO GRID"
            )
            err_txt = (
                f"corner err {row['corner_err_mean_px']:.2f} px"
                if row["corner_err_mean_px"] is not None
                else "no ground-truth corners"
            )
            tiles.append(
                [
                    _fit_tile(overlay, (320, 180)),
                    _fit_tile(warped, (320, 180)),
                ]
            )
            tile_labels.append(
                [f"{status} score={row['score']:.2f}", err_txt]
            )
            row_labels.append(f"{condition} ({source_kind})")

    _write_csv(results_dir / "t2_scenes.csv", rows_out, SCENE_FIELDS)
    if contact_sheet and tiles:
        make_contact_sheet(
            results_dir / "contact_t2_scenes.png",
            tiles,
            row_labels=row_labels,
            col_labels=["detected overlay", "rectified grid"],
            tile_labels=tile_labels,
            tile_size=(320, 180),
        )
    return rows_out


# -------------------------------------------------------------------- negatives
def _build_negative_frames() -> list[dict[str, Any]]:
    width, height = 1280, 720
    frames: list[dict[str, Any]] = []

    def add(name: str, description: str, image: np.ndarray) -> None:
        frames.append(
            {
                "name": name,
                "description": description,
                "image": image,
            }
        )

    add("blank_white", "uniform white surface", np.full((height, width), 255, dtype=np.uint8))
    add("blank_gray", "uniform gray tabletop", np.full((height, width), 128, dtype=np.uint8))
    add("blank_black", "uniform dark surface", np.zeros((height, width), dtype=np.uint8))

    rng = np.random.default_rng(20261224)
    yy, xx = np.mgrid[0:height, 0:width]
    table = np.clip(
        120.0 + 40.0 * np.sin(yy / 60.0) + rng.normal(0.0, 4.0, size=(height, width)),
        0,
        255,
    ).astype(np.uint8)
    add("table_gradient", "table lighting gradient + sensor noise", table)
    add(
        "gaussian_noise",
        "uniform random noise (no structure)",
        rng.integers(0, 256, size=(height, width), dtype=np.uint8),
    )

    text_full = np.full((height, width), 255, dtype=np.uint8)
    for i in range(20):
        cv2.putText(
            text_full,
            "Lorem ipsum dolor sit amet consectetur adipiscing elit sed do",
            (70, 100 + i * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            0,
            1,
            cv2.LINE_AA,
        )
    add("text_page_full", "full-frame printed text page, no grid", text_full)

    page = np.full((620, 900), 255, dtype=np.uint8)
    for i in range(15):
        cv2.putText(
            page,
            "Lorem ipsum dolor sit amet consectetur adipiscing elit sed",
            (50, 120 + i * 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            0,
            1,
            cv2.LINE_AA,
        )
    scene = np.full((height, width), 90, dtype=np.uint8)
    scene[50:670, 190:1090] = page
    add("text_page_scene", "text-only paper on a table", scene)

    empty = np.full((620, 620), 255, dtype=np.uint8)
    cv2.rectangle(empty, (50, 50), (569, 569), 0, 10)
    scene_empty = np.full((height, width), 90, dtype=np.uint8)
    scene_empty[50:670, 330:950] = empty
    add("empty_frame_scene", "blank bordered frame with no letters", scene_empty)

    lined = np.full((620, 900), 255, dtype=np.uint8)
    for y in range(80, 560, 28):
        cv2.line(lined, (40, y), (860, y), 0, 1)
    scene_lined = np.full((height, width), 90, dtype=np.uint8)
    scene_lined[50:670, 190:1090] = lined
    add("lined_paper_scene", "ruled paper with horizontal lines only", scene_lined)

    graph = np.full((height, width), 255, dtype=np.uint8)
    for x in range(0, width, 20):
        cv2.line(graph, (x, 0), (x, height), 0, 1)
    for y in range(0, height, 20):
        cv2.line(graph, (0, y), (width, y), 0, 1)
    add("graph_paper", "graph paper grid lines without letters", graph)
    return frames


def run_negatives(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    cell_px: int = DEFAULT_GRID_CELL_PX,
    contact_sheet: bool = True,
) -> list[dict[str, Any]]:
    results_dir = Path(results_dir)
    frames = _build_negative_frames()
    _detect_frame(frames[0]["image"], cell_px=cell_px)  # warm caches

    rows_out: list[dict[str, Any]] = []
    tiles = []
    row_labels = []
    tile_labels = []
    for item in frames:
        image = item["image"]
        detection, detect_ms = _timed_detection(image, cell_px=cell_px)
        found = bool(detection.found)
        row = {
            "name": item["name"],
            "description": item["description"],
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "found": found,
            "reason": str(detection.reason),
            "rejected": not found,
            "score": float(detection.score),
            "candidates_considered": int(detection.candidates_considered),
            "detect_ms": detect_ms,
        }
        rows_out.append(row)
        if contact_sheet:
            overlay = draw_grid_overlay(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), detection)
            tiles.append([_fit_tile(overlay, (320, 180))])
            row_labels.append(item["name"])
            tile_labels.append(
                [
                    f"{item['description']} | "
                    f"{'FALSE POSITIVE' if found else 'NO GRID'} | best score {detection.score:.3f}"
                ]
            )

    _write_csv(results_dir / "t2_negatives.csv", rows_out, NEGATIVE_FIELDS)
    if contact_sheet and tiles:
        make_contact_sheet(
            results_dir / "contact_t2_negatives.png",
            tiles,
            row_labels=row_labels,
            col_labels=["rejection check (no overlay drawn when rejected)"],
            tile_labels=tile_labels,
            tile_size=(320, 180),
        )
    return rows_out


# --------------------------------------------------------------------- examples
def run_examples(
    examples_dir: Path = DEFAULT_EXAMPLES_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    cell_px: int = DEFAULT_GRID_CELL_PX,
    contact_sheet: bool = True,
) -> list[dict[str, Any]]:
    examples_dir = Path(examples_dir)
    results_dir = Path(results_dir)
    specs = [
        {
            "name": "example_1",
            "file": "example_1.png",
            "expected_rows": 10,
            "expected_cols": 10,
            "notes": "Provided full-page reference sheet (fronto-parallel, 10x10); no GT corners file.",
        },
        {
            "name": "example_2",
            "file": "example_2.jpg",
            "expected_rows": 12,
            "expected_cols": 12,
            "notes": (
                "Provided perspective photo (visually 12x12); qualitative only, "
                "no ground-truth corners."
            ),
        },
    ]
    rows_out: list[dict[str, Any]] = []
    tiles = []
    row_labels = []
    tile_labels = []
    first_image = cv2.imread(str(examples_dir / specs[0]["file"]), cv2.IMREAD_GRAYSCALE)
    if first_image is None:
        raise FileNotFoundError(f"Could not read example: {examples_dir / specs[0]['file']}")
    _detect_frame(first_image, cell_px=cell_px)  # warm caches

    for spec in specs:
        path = examples_dir / spec["file"]
        gray = _read_gray(path)
        detection, detect_ms = _timed_detection(gray, cell_px=cell_px)
        metrics = _evaluate_detection(
            detection,
            expected_rows=spec["expected_rows"],
            expected_cols=spec["expected_cols"],
        )
        try:
            display_file = path.resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            display_file = path.as_posix()
        row = {
            "name": spec["name"],
            "file": display_file,
            "expected_rows": spec["expected_rows"],
            "expected_cols": spec["expected_cols"],
            "detect_ms": detect_ms,
            "notes": spec["notes"],
            **metrics,
        }
        rows_out.append(row)

        overlay = draw_grid_overlay(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), detection)
        if not cv2.imwrite(str(results_dir / f"t2_{spec['name']}_overlay.png"), overlay):
            raise OSError(f"Could not write overlay for {spec['name']}")
        warped = (
            detection.warped
            if detection.found and detection.warped is not None
            else np.full((240, 240), 32, dtype=np.uint8)
        )
        if detection.found:
            if not cv2.imwrite(
                str(results_dir / f"t2_{spec['name']}_rectified.png"), warped
            ):
                raise OSError(f"Could not write rectified image for {spec['name']}")
        if contact_sheet:
            tiles.append(
                [
                    _fit_tile(overlay, (240, 320)),
                    _fit_tile(warped, (240, 320)),
                ]
            )
            row_labels.append(spec["name"])
            status = (
                f"GRID {row['detected_rows']}x{row['detected_cols']} score={row['score']:.2f}"
                if row["found"]
                else "NO GRID"
            )
            tile_labels.append([status, "rectified grid"])

    _write_csv(results_dir / "t2_examples.csv", rows_out, EXAMPLE_FIELDS)
    if contact_sheet and tiles:
        make_contact_sheet(
            results_dir / "contact_t2_examples.png",
            tiles,
            row_labels=row_labels,
            col_labels=["detected overlay", "rectified grid"],
            tile_labels=tile_labels,
            tile_size=(240, 320),
        )
    return rows_out


# ------------------------------------------------------------------ performance
def run_performance_benchmark(
    snapshots_dir: Path = DEFAULT_SNAPSHOTS_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    cfg: RuntimeConfig | None = None,
    warmup: int = 10,
    timed_runs: int = 100,
    warmup_frames: int = 10,
    timed_frames: int = 100,
) -> dict[str, Any]:
    snapshots_dir = Path(snapshots_dir)
    results_dir = Path(results_dir)
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    if timed_runs <= 0:
        raise ValueError("timed_runs must be > 0")
    if warmup_frames < 0:
        raise ValueError("warmup_frames must be >= 0")
    if timed_frames <= 0:
        raise ValueError("timed_frames must be > 0")
    cfg = cfg or RuntimeConfig()

    entries = _load_scene_entries(snapshots_dir)
    if not entries:
        raise FileNotFoundError(f"No snapshots found in {snapshots_dir}")
    frame_paths = [snapshots_dir / entry["file"] for entry in entries]
    raw_frames = [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in frame_paths]
    if any(frame is None for frame in raw_frames):
        raise OSError(f"Could not read all snapshot frames in {snapshots_dir}")
    grays = [to_gray(frame) for frame in raw_frames]  # type: ignore[arg-type]
    detect_inputs = [downscale_for_detection(gray, cfg.downscale) for gray in grays]

    counter = {"index": 0}

    def detect_once() -> Any:
        index = counter["index"] % len(grays)
        counter["index"] += 1
        return detect_grid(
            grays[index],
            raw_gray=grays[index],
            detect_input=detect_inputs[index],
            detect_scale=cfg.downscale,
            cell_px=cfg.grid_cell_px,
        )

    detect_median_ms, detect_p95_ms = _benchmark_ms(
        detect_once, warmup=warmup, timed_runs=timed_runs
    )

    # Full headless T1+T2 loop: image-folder source -> preprocess -> detect -> HUD.
    bench_cfg = replace(
        cfg,
        source=str(snapshots_dir),
        no_display=True,
        max_frames=timed_frames,
        log_timings=None,
        loop=True,
    )
    recorder = TimingRecorder(window=60)
    source = VideoSource(str(snapshots_dir), loop=True)
    found_frames = 0

    def _filter_label() -> str:
        if bench_cfg.filter_name in ("gaussian", "median"):
            return f"{bench_cfg.filter_name}(k{bench_cfg.ksize})"
        if bench_cfg.filter_name == "bilateral":
            return f"bilateral(d{bench_cfg.bilateral_d})"
        return "none"

    def _threshold_label() -> str:
        if bench_cfg.threshold_mode == "adaptive":
            return f"adaptive(b{bench_cfg.block_size},c{bench_cfg.adaptive_c:g})"
        return bench_cfg.threshold_mode

    def run_frame(index: int) -> dict[str, float]:
        nonlocal found_frames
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
        with timer.stage("detect"):
            packet.grid = detect_grid(
                packet.gray,
                raw_gray=packet.raw_gray,
                detect_input=packet.detect_input,
                detect_scale=packet.detect_scale,
                cell_px=bench_cfg.grid_cell_px,
            )
        if packet.grid is not None and packet.grid.found:
            found_frames += 1
        summary = recorder.rolling_summary()
        has_frames = summary.frames > 0
        grid = packet.grid
        state_label = (
            f"T2 {grid.rows}x{grid.cols}"
            if grid is not None and grid.found
            else "T2 NO GRID"
        )
        info = HudInfo(
            fps_instant=(
                1000.0 / max(sum(timer.snapshot().values()), 1e-9) if has_frames else None
            ),
            fps_median=summary.fps.median if has_frames else None,
            frame_ms=summary.frame_ms.median if has_frames else None,
            stage_ms=(
                {name: stats.median for name, stats in summary.stages_ms.items()}
                if has_frames
                else {}
            ),
            source_label=source.name,
            filter_label=_filter_label(),
            threshold_label=_threshold_label(),
            paused=False,
            debug=False,
            state_label=state_label,
            status_message=None,
        )
        with timer.stage("hud"):
            render_hud(packet.raw, info)
        return timer.snapshot()

    try:
        for warmup_index in range(warmup_frames):
            run_frame(warmup_index)
        found_frames = 0  # count only timed frames, not warmup
        wall_start = time.perf_counter()
        for frame_index in range(timed_frames):
            timings = run_frame(warmup_frames + frame_index)
            recorder.add(timings)
        wall_elapsed = time.perf_counter() - wall_start
    finally:
        source.release()

    summary = recorder.overall_summary()
    measured_fps = timed_frames / wall_elapsed if wall_elapsed > 0 else 0.0
    source_kinds: dict[str, int] = {}
    for entry in entries:
        kind = str(entry.get("source_kind", "unknown"))
        source_kinds[kind] = source_kinds.get(kind, 0) + 1
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "detect_only": {
                "warmup_runs_discarded": warmup,
                "timed_runs": timed_runs,
                "frames_cycled": len(grays),
                "resolution": [cfg.width, cfg.height],
                "detect_scale": cfg.downscale,
                "grid_cell_px": cfg.grid_cell_px,
                "notes": (
                    "In-memory 1280x720 grayscale frames (no disk I/O), cycling all "
                    "snapshot frames; includes candidate extraction, profile scoring, "
                    "sub-pixel refinement, warp and cell map construction."
                ),
            },
            "full_loop": {
                "warmup_frames_discarded": warmup_frames,
                "timed_frames": timed_frames,
                "resolution": [cfg.width, cfg.height],
                "source": str(snapshots_dir),
                "source_kind": (
                    "synthetic_scene"
                    if source_kinds.get("synthetic_scene", 0) == len(entries)
                    else "mixed"
                ),
                "source_kind_counts": source_kinds,
                "display": False,
                "stages": ["read", "preprocess", "detect", "hud"],
                "notes": (
                    "Headless 1280x720 loop on the snapshot image folder (currently "
                    "synthetic fallback scenes); read stage loads PNG from disk "
                    "(page cache warm), display disabled. Headless loop FPS is not "
                    "camera-capped; T3-T5 will add more stages."
                ),
            },
        },
        "source": {
            "name": str(snapshots_dir),
            "kind": "image_folder",
            "is_live": False,
        },
        "config": asdict(bench_cfg),
        "environment": environment_info(),
        "detect_only": {
            "median_ms": detect_median_ms,
            "p95_ms": detect_p95_ms,
        },
        "frames_processed": recorder.total_frames,
        "grid_found_frames": found_frames,
        "overall": summary.to_dict(),
        "rolling": recorder.rolling_summary().to_dict(),
        "wall_time_s": wall_elapsed,
        "measured_fps_mean": measured_fps,
        "median_fps": summary.fps.median,
        "performance_target": {
            "min_median_fps": TARGET_MIN_FPS,
            "median_fps": summary.fps.median,
            "meets_median_fps_target": bool(summary.fps.median >= TARGET_MIN_FPS),
            "median_processing_ms": summary.processing_ms.median,
            "median_frame_ms": summary.frame_ms.median,
        },
    }
    write_json(results_dir / "t2_performance.json", report)
    return report


# ----------------------------------------------------------- summary + helpers
def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _median(values: Sequence[float]) -> float | None:
    return float(np.median(values)) if values else None


def _numeric(values: Sequence[Any]) -> list[float]:
    return [
        float(value)
        for value in values
        if value is not None and not (isinstance(value, float) and np.isnan(value))
    ]


def _dataset_stats(
    rows: Sequence[Mapping[str, Any]], *, with_corner_truth: bool = True
) -> dict[str, Any]:
    total = len(rows)
    found = sum(1 for row in rows if row.get("found"))
    correct = sum(1 for row in rows if row.get("size_correct"))
    failures = [
        {
            "label": row.get("label") or row.get("file") or row.get("condition") or row.get("sheet_id"),
            "found": bool(row.get("found")),
            "detected_rows": int(row.get("detected_rows", 0)),
            "detected_cols": int(row.get("detected_cols", 0)),
            "expected_rows": row.get("expected_rows"),
            "expected_cols": row.get("expected_cols"),
            "score": row.get("score"),
        }
        for row in rows
        if not row.get("size_correct")
    ]
    corner_mean = _numeric([row.get("corner_err_mean_px") for row in rows])
    corner_max = _numeric([row.get("corner_err_max_px") for row in rows])
    raw_corner_mean = _numeric([row.get("corner_err_raw_mean_px") for row in rows])
    center_mean = _numeric([row.get("center_err_mean_px") for row in rows])
    center_max = _numeric([row.get("center_err_max_px") for row in rows])
    scores = _numeric([row.get("score") for row in rows])
    detect_ms = _numeric([row.get("detect_ms") for row in rows])
    refined_count = sum(1 for row in rows if row.get("corners_refined"))
    improved_count = 0
    for row in rows:
        refined_err = row.get("corner_err_mean_px")
        raw_err = row.get("corner_err_raw_mean_px")
        if refined_err is not None and raw_err is not None and refined_err < raw_err:
            improved_count += 1
    comparable = sum(
        1
        for row in rows
        if row.get("corner_err_mean_px") is not None
        and row.get("corner_err_raw_mean_px") is not None
    )
    stats: dict[str, Any] = {
        "total": total,
        "found": found,
        "correct_size": correct,
        "correct_size_rate": (correct / total) if total else None,
        "failures": failures,
        "refined_count": refined_count,
        "refined_improved_count": improved_count,
        "refined_comparable_count": comparable,
        "mean_corner_err_px": _mean(corner_mean),
        "max_corner_err_px": max(corner_mean) if corner_mean else None,
        "unrefined_mean_corner_err_px": _mean(raw_corner_mean),
        "mean_center_err_px": _mean(center_mean),
        "max_center_err_px": max(center_mean) if center_mean else None,
        "max_center_err_point_px": max(center_max) if center_max else None,
        "min_score": min(scores) if scores else None,
        "max_score": max(scores) if scores else None,
        "median_detect_ms": _median(detect_ms),
    }
    if not with_corner_truth:
        for key in (
            "mean_corner_err_px",
            "max_corner_err_px",
            "unrefined_mean_corner_err_px",
            "mean_center_err_px",
            "max_center_err_px",
            "max_center_err_point_px",
        ):
            stats[key] = None
    return stats


def build_summary(
    *,
    sheet_size_rows: Sequence[Mapping[str, Any]] | None = None,
    set_a_rows: Sequence[Mapping[str, Any]] | None = None,
    scene_rows: Sequence[Mapping[str, Any]] | None = None,
    negative_rows: Sequence[Mapping[str, Any]] | None = None,
    example_rows: Sequence[Mapping[str, Any]] | None = None,
    performance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": "T2 — Grid Detection and Perspective Transform",
        "detection_settings": {
            "detect_scale": DETECT_SCALE,
            "detect_input": "pre-filter grayscale downscaled with INTER_AREA",
            "grid_cell_px": DEFAULT_GRID_CELL_PX,
            "analysis_size": ANALYSIS_SIZE,
            "min_grid_size": DEFAULT_MIN_GRID_SIZE,
            "max_grid_size": DEFAULT_MAX_GRID_SIZE,
            "corner_refinement": "sub-pixel gradient line fit (gate fallback to candidate quad)",
            "rejection": "found=False, reason='no_grid' when no candidate passes row/col profile thresholds",
        },
    }

    if sheet_size_rows is not None:
        summary["sheet_sizes"] = {
            "rows": len(sheet_size_rows),
            "correct_size": sum(1 for row in sheet_size_rows if row.get("size_correct")),
            "details": [
                {
                    "sheet_id": row.get("sheet_id"),
                    "found": bool(row.get("found")),
                    "detected_rows": row.get("detected_rows"),
                    "detected_cols": row.get("detected_cols"),
                    "score": row.get("score"),
                    "corner_err_mean_px": row.get("corner_err_mean_px"),
                    "center_err_mean_px": row.get("center_err_mean_px"),
                    "notes": row.get("notes", ""),
                }
                for row in sheet_size_rows
            ],
        }

    if set_a_rows is not None:
        summary["set_a"] = _dataset_stats(set_a_rows)

    if scene_rows is not None:
        scene_stats = _dataset_stats(scene_rows)
        synthetic = sum(
            1 for row in scene_rows if row.get("source_kind") == "synthetic_scene"
        )
        real = sum(1 for row in scene_rows if row.get("source_kind") == "camera")
        scene_stats.update(
            {
                "synthetic_count": synthetic,
                "real_count": real,
                "honesty_note": (
                    "Set B snapshots are synthetic fallback scenes "
                    "(source_kind='synthetic_scene'); pixel errors use their stored "
                    "ground-truth homography. Real camera snapshots are still required."
                ),
            }
        )
        summary["scenes"] = scene_stats

    if negative_rows is not None:
        rejected = sum(1 for row in negative_rows if row.get("rejected"))
        false_positives = [
            row.get("name") for row in negative_rows if not row.get("rejected")
        ]
        rejected_scores = _numeric(
            [row.get("score") for row in negative_rows if row.get("rejected")]
        )
        summary["negatives"] = {
            "total": len(negative_rows),
            "rejected": rejected,
            "rejected_rate": (rejected / len(negative_rows)) if negative_rows else None,
            "false_positives": false_positives,
            "max_rejected_score": max(rejected_scores) if rejected_scores else None,
        }

    if example_rows is not None:
        summary["examples"] = {
            "total": len(example_rows),
            "correct_size": sum(1 for row in example_rows if row.get("size_correct")),
            "details": [
                {
                    "name": row.get("name"),
                    "found": bool(row.get("found")),
                    "detected_rows": row.get("detected_rows"),
                    "detected_cols": row.get("detected_cols"),
                    "size_correct": bool(row.get("size_correct")),
                    "score": row.get("score"),
                    "corners_refined": bool(row.get("corners_refined")),
                    "notes": row.get("notes", ""),
                }
                for row in example_rows
            ],
        }

    if performance is not None:
        target = performance.get("performance_target", {})
        detect_only = performance.get("detect_only", {})
        summary["performance"] = {
            "detect_only_median_ms": detect_only.get("median_ms"),
            "detect_only_p95_ms": detect_only.get("p95_ms"),
            "median_processing_ms": target.get("median_processing_ms"),
            "median_frame_ms": target.get("median_frame_ms"),
            "median_fps": target.get("median_fps"),
            "min_median_fps_target": target.get("min_median_fps"),
            "meets_median_fps_target": target.get("meets_median_fps_target"),
        }

    conclusions: list[str] = []
    if "set_a" in summary:
        stats = summary["set_a"]
        conclusions.append(
            f"Set A: {stats['correct_size']}/{stats['total']} degraded rectified sheets "
            "detected with the correct grid size; mean corner error "
            f"{stats['mean_corner_err_px']:.2f} px after refinement vs "
            f"{stats['unrefined_mean_corner_err_px']:.2f} px unrefined; "
            f"mean cell-center error {stats['mean_center_err_px']:.2f} px."
        )
    if "scenes" in summary:
        stats = summary["scenes"]
        err_text = (
            f"mean corner error {stats['mean_corner_err_px']:.2f} px"
            if stats["mean_corner_err_px"] is not None
            else "no GT corner error available"
        )
        conclusions.append(
            f"Set B: {stats['correct_size']}/{stats['total']} snapshots detected with "
            f"the correct size ({err_text}); {stats['synthetic_count']} synthetic / "
            f"{stats['real_count']} real captures — synthetic_scene fallback only."
        )
    if "negatives" in summary:
        stats = summary["negatives"]
        conclusions.append(
            f"Rejection: {stats['rejected']}/{stats['total']} frames without a grid "
            f"returned no_grid (false positives: {stats['false_positives'] or 'none'}; "
            f"highest rejected candidate score "
            f"{stats['max_rejected_score']:.3f})."
        )
    if "sheet_sizes" in summary:
        details = summary["sheet_sizes"]["details"]
        text = ", ".join(
            f"{item['sheet_id']}: {item['detected_rows']}x{item['detected_cols']}"
            for item in details
        )
        conclusions.append(f"Unknown grid size: {text}.")
    if "examples" in summary:
        conclusions.append(
            f"Examples: {summary['examples']['correct_size']}/"
            f"{summary['examples']['total']} expected grid sizes detected "
            "(example_2 is qualitative only, no ground-truth corners)."
        )
    if "performance" in summary:
        perf = summary["performance"]
        conclusions.append(
            f"Performance: detect-only median {perf['detect_only_median_ms']:.2f} ms "
            f"(p95 {perf['detect_only_p95_ms']:.2f} ms); full headless T1+T2 loop "
            f"median processing {perf['median_processing_ms']:.2f} ms, median "
            f"FPS {perf['median_fps']:.1f} (target >= "
            f"{perf['min_median_fps_target']:.0f} met={perf['meets_median_fps_target']})."
        )
    conclusions.append(
        "Honest caveats: Set B evaluation uses synthetic fallback scenes; "
        "example_2 has no ground-truth annotations; real camera captures and "
        "T3 letter reading are still required for final evaluation."
    )
    summary["conclusions"] = conclusions
    return summary


# ------------------------------------------------------------------------ CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run T2 grid detection / rectification experiments."
    )
    parser.add_argument("--testdata-dir", default=str(DEFAULT_TESTDATA_DIR))
    parser.add_argument("--snapshots-dir", default=str(DEFAULT_SNAPSHOTS_DIR))
    parser.add_argument("--examples-dir", default=str(DEFAULT_EXAMPLES_DIR))
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument(
        "--grid-cell-px", type=int, default=DEFAULT_GRID_CELL_PX,
        help=f"Rectified cell size in pixels (default: {DEFAULT_GRID_CELL_PX}).",
    )
    parser.add_argument("--benchmark-warmup", type=int, default=10)
    parser.add_argument("--benchmark-frames", type=int, default=100)
    parser.add_argument("--no-contact-sheets", action="store_true")
    modes = parser.add_argument_group("experiments (default: --all if none given)")
    modes.add_argument("--all", action="store_true")
    modes.add_argument("--sheet-sizes", action="store_true")
    modes.add_argument("--set-a", action="store_true")
    modes.add_argument("--scenes", action="store_true")
    modes.add_argument("--negatives", action="store_true")
    modes.add_argument("--examples", action="store_true")
    modes.add_argument("--performance", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    selected = {
        "sheet_sizes": args.sheet_sizes,
        "set_a": args.set_a,
        "scenes": args.scenes,
        "negatives": args.negatives,
        "examples": args.examples,
        "performance": args.performance,
    }
    if args.all or not any(selected.values()):
        selected = {key: True for key in selected}

    testdata_dir = Path(args.testdata_dir)
    snapshots_dir = Path(args.snapshots_dir)
    examples_dir = Path(args.examples_dir)
    results_dir = Path(args.results_dir)
    cell_px = int(args.grid_cell_px)
    if cell_px <= 0:
        raise SystemExit("--grid-cell-px must be a positive integer")

    ensure_test_data(testdata_dir, snapshots_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    make_sheets = not args.no_contact_sheets

    sheet_size_rows = set_a_rows = scene_rows = negative_rows = example_rows = None
    performance = None

    if selected["sheet_sizes"]:
        sheet_size_rows = run_sheet_sizes(testdata_dir, results_dir, cell_px=cell_px)
        print(
            f"sheet sizes: wrote {len(sheet_size_rows)} rows -> "
            f"{results_dir / 't2_sheet_sizes.csv'}"
        )
    if selected["set_a"]:
        set_a_rows = run_set_a(
            testdata_dir, results_dir, cell_px=cell_px, contact_sheet=make_sheets
        )
        correct = sum(1 for row in set_a_rows if row["size_correct"])
        print(
            f"Set A: {correct}/{len(set_a_rows)} correct size -> "
            f"{results_dir / 't2_set_a.csv'}"
        )
    if selected["scenes"]:
        scene_rows = run_scenes(
            snapshots_dir, testdata_dir, results_dir, cell_px=cell_px,
            contact_sheet=make_sheets,
        )
        correct = sum(1 for row in scene_rows if row["size_correct"])
        print(
            f"Set B: {correct}/{len(scene_rows)} correct size -> "
            f"{results_dir / 't2_scenes.csv'}"
        )
    if selected["negatives"]:
        negative_rows = run_negatives(
            results_dir, cell_px=cell_px, contact_sheet=make_sheets
        )
        rejected = sum(1 for row in negative_rows if row["rejected"])
        print(
            f"negatives: {rejected}/{len(negative_rows)} rejected -> "
            f"{results_dir / 't2_negatives.csv'}"
        )
    if selected["examples"]:
        example_rows = run_examples(
            examples_dir, results_dir, cell_px=cell_px, contact_sheet=make_sheets
        )
        print(f"examples: wrote {len(example_rows)} rows -> {results_dir / 't2_examples.csv'}")
    if selected["performance"]:
        performance = run_performance_benchmark(
            snapshots_dir,
            results_dir,
            cfg=RuntimeConfig(grid_cell_px=cell_px),
            warmup=max(0, min(args.benchmark_warmup, 1000)),
            timed_runs=max(1, args.benchmark_frames),
            warmup_frames=max(0, min(args.benchmark_warmup, 1000)),
            timed_frames=max(1, args.benchmark_frames),
        )
        print(
            "performance: detect-only median "
            f"{performance['detect_only']['median_ms']:.2f} ms, "
            f"full loop median FPS {performance['median_fps']:.1f} -> "
            f"{results_dir / 't2_performance.json'}"
        )

    summary = build_summary(
        sheet_size_rows=sheet_size_rows,
        set_a_rows=set_a_rows,
        scene_rows=scene_rows,
        negative_rows=negative_rows,
        example_rows=example_rows,
        performance=performance,
    )
    write_json(results_dir / "t2_summary.json", summary)
    print(f"summary -> {results_dir / 't2_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
