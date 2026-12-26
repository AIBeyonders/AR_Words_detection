"""Run T4 experiments: tracking, state machine, blur/voting, swap, cell size, tilt, occlusion, lighting and speed.

Writes to ``data/results/``:

* ``t4_static_sequences.csv``  — static 60-frame sequences (<=20% full detection check)
* ``t4_tracking_motion.csv``   — pan, 360° rotation, near/far zoom, tilt ramp, jump+loss recovery
* ``t4_blur_voting.csv``       — blur-gate separation + temporal voting under blur injection
* ``t4_sheet_swap.csv``        — unchanged guard + 10x10->12x12, same-size swap, 90° swap
* ``t4_cell_size_sweep.csv``   — smallest readable cell size (px) on 10x10 and 12x12 sheets
* ``t4_tilt_sweep.csv``        — largest tolerated perspective tilt angle (pitch & yaw)
* ``t4_occlusion.csv``         — hand/pen occlusion 0%–50% (static & moving)
* ``t4_lighting.csv``          — even/dim/gradient/shadow/vignette/warm/harsh + drift across modes
* ``t4_performance.json``      — headless 1280x720 micro + full LiveLoop T4 benchmarks
* ``t4_summary.json``          — aggregated metrics + data-derived thresholds/conclusions
* ``contact_t4_*.png``         — visual contact sheets for the report

Honest data notes
-----------------
* Dynamic video sequences, cell-size sweeps, tilt sweeps, occlusion overlays,
  lighting drifts and sheet swaps are deterministically rendered from
  ``Examples/example_1.png`` and the synthetic ``sheet_12x12.png`` / custom
  10x10 sheets onto the wooden-table background at 1280x720.
* ``data/snapshots/live`` contains 10 synthetic fallback scenes
  (``source_kind="synthetic_scene"``); real printed-sheet camera video/snapshots
  are still 0/10 and must be captured before final submission.

Usage::

    python experiments/run_t4_experiments.py --all
    python experiments/run_t4_experiments.py --static --motion --blur --swap
    python experiments/run_t4_experiments.py --cell-size --tilt --occlusion --lighting
    python experiments/run_t4_experiments.py --performance
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ar_wordsearch.config import (  # noqa: E402
    DEFAULT_BLUR_THRESHOLD,
    DEFAULT_GRID_CELL_PX,
    DEFAULT_REDETECT_INTERVAL,
    DEFAULT_STABLE_MOTION_PX,
    DEFAULT_VERIFY_EVERY,
    DEFAULT_VOTE_FRAMES,
    RuntimeConfig,
)
from ar_wordsearch.degrade import (  # noqa: E402
    add_gaussian_noise,
    apply_illumination_gradient,
    apply_shadow,
    apply_vignette,
)
from ar_wordsearch.grid import (  # noqa: E402
    detect_grid,
    draw_grid_overlay,
    grid_from_corners,
)
from ar_wordsearch.hud import HudInfo, render_hud  # noqa: E402
from ar_wordsearch.pipeline import LiveLoop  # noqa: E402
from ar_wordsearch.preprocess import (  # noqa: E402
    apply_clahe,
    motion_blur,
    preprocess_frame,
    to_gray,
)
from ar_wordsearch.reader import read_letter_grid  # noqa: E402
from ar_wordsearch.search import load_words, search_with_orientation  # noqa: E402
from ar_wordsearch.timing import (  # noqa: E402
    StageTimer,
    TimingRecorder,
    environment_info,
    write_json,
)
from ar_wordsearch.tracking import (  # noqa: E402
    STATE_SEQUENCE,
    PoseTracker,
    TrackerState,
    TrackingController,
    draw_tracking_overlay,
    focus_score,
    grid_focus_score,
)
from ar_wordsearch.video_source import VideoSource  # noqa: E402
from experiments.make_test_data import (  # noqa: E402
    CANONICAL_SIZE,
    EXAMPLE_1_INNER_BBOX,
    EXAMPLE_1_OUTER_BBOX,
    SYNTH_PAGE_REL,
    SYNTH_SHEET_COLS,
    SYNTH_SHEET_ROWS,
    _scale_bgr,
    _table_background,
    generate_word_search_grid,
)
from experiments.run_t1_experiments import (  # noqa: E402
    _benchmark_ms,
    _write_csv,
    ensure_test_data,
)
from experiments.run_t2_experiments import (  # noqa: E402
    _fit_tile,
    _load_scene_entries,
    _load_sheets,
)
from experiments.run_t3_experiments import EXAMPLE_1_GT  # noqa: E402

DEFAULT_TESTDATA_DIR = REPO_ROOT / "data" / "testdata"
DEFAULT_SNAPSHOTS_DIR = REPO_ROOT / "data" / "snapshots" / "live"
DEFAULT_EXAMPLES_DIR = REPO_ROOT / "Examples"
DEFAULT_RESULTS_DIR = REPO_ROOT / "data" / "results"
DEFAULT_WORDS_FILE = DEFAULT_EXAMPLES_DIR / "words.txt"

TARGET_MIN_FPS = 15.0
MAX_STATIC_FULL_DETECT_PCT = 20.0
CAMERA_FOCAL_PX = 1100.0  # ~60° horizontal FOV at 1280x720

STATIC_FIELDS = [
    "sequence",
    "source_kind",
    "frames",
    "expected_rows",
    "expected_cols",
    "states_visited",
    "full_detections",
    "full_detection_pct",
    "search_runs",
    "reads",
    "verifies",
    "final_state",
    "reader_acc",
    "exact_words_found",
    "doubt_words",
    "total_words",
    "corner_err_mean_px",
    "corner_err_max_px",
    "mean_reproj_err_px",
]

MOTION_FIELDS = [
    "sequence",
    "frames",
    "visible_frames",
    "states_visited",
    "tracked_ok_frames",
    "tracking_ok_pct",
    "full_detections",
    "full_detection_pct",
    "reanchors",
    "lost_frames",
    "recovered",
    "search_runs",
    "corner_err_mean_px",
    "corner_err_p95_px",
    "corner_err_max_px",
    "mean_reproj_err_px",
    "min_inliers",
    "median_inliers",
    "final_state",
    "final_reader_acc",
    "exact_words_found",
    "total_words",
]

BLUR_GATE_FIELDS = [
    "study",
    "label",
    "blur_length",
    "blur_angle_deg",
    "vote_frames_cfg",
    "focus_score",
    "threshold",
    "flagged_blurry",
    "frames",
    "blur_frames_injected",
    "blur_frames_skipped",
    "reads_on_blur",
    "final_state",
    "reader_acc",
    "search_runs",
    "matrix_changes",
]

SWAP_FIELDS = [
    "scenario",
    "frames",
    "sheet_a_size",
    "sheet_b_size",
    "sheet_replaced_events",
    "sheet_replaced_detected",
    "lost_events",
    "search_runs",
    "final_state",
    "final_rows",
    "final_cols",
    "final_rotation_deg",
    "final_reader_acc",
    "final_words_found",
    "final_total_words",
    "frames_to_relock",
]

CELL_SIZE_FIELDS = [
    "sheet",
    "rows",
    "cols",
    "target_cell_px",
    "measured_cell_px",
    "noise_sigma",
    "grid_found",
    "detected_rows",
    "detected_cols",
    "size_correct",
    "corner_err_mean_px",
    "focus_score",
    "reader_acc_direct",
    "reader_acc_e2e",
    "exact_words_direct",
    "exact_words_e2e",
    "tolerant_words_e2e",
    "total_words",
]

TILT_FIELDS = [
    "axis",
    "tilt_deg",
    "top_or_side_ratio",
    "min_cell_span_px",
    "grid_found",
    "detected_rows",
    "detected_cols",
    "size_correct",
    "corner_err_mean_px",
    "focus_score",
    "reader_acc_direct",
    "reader_acc_e2e",
    "exact_words_direct",
    "exact_words_e2e",
    "tolerant_words_e2e",
    "total_words",
]

OCCLUSION_FIELDS = [
    "occ_shape",
    "motion",
    "target_occ_frac",
    "actual_occ_frac",
    "frames_occluded",
    "track_ok_frames",
    "track_ok_pct",
    "stay_in_track_pct",
    "false_sheet_replaced",
    "false_lost",
    "reanchors",
    "min_inliers",
    "median_inliers",
    "corner_err_mean_px",
    "corner_err_max_px",
    "locked_acc_during_occ",
    "locked_acc_after",
]

LIGHTING_FIELDS = [
    "condition",
    "mode",
    "grid_found",
    "size_correct",
    "corner_err_mean_px",
    "focus_score",
    "reader_acc_e2e",
    "exact_words_found",
    "total_words",
    "track_ok_pct_15f",
    "stay_in_track_pct_15f",
    "preprocess_ms_median",
]


# ------------------------------------------------------------------ utilities
def _round(value: float | None, digits: int = 4) -> float | str:
    if value is None or not math.isfinite(float(value)):
        return ""
    return round(float(value), digits)


def _best_corner_error(detected: np.ndarray | None, expected: np.ndarray) -> float | None:
    """Mean corner error across the 4 cyclic corner orders (rotation-invariant)."""
    if detected is None:
        return None
    det = np.asarray(detected, dtype=np.float64).reshape(4, 2)
    exp = np.asarray(expected, dtype=np.float64).reshape(4, 2)
    best = float("inf")
    for shift in range(4):
        rolled = np.roll(det, shift, axis=0)
        err = float(np.mean(np.linalg.norm(rolled - exp, axis=1)))
        if err < best:
            best = err
    return best


def _best_letter_accuracy(
    letter_rows: Sequence[str] | None, gt_rows: Sequence[str]
) -> float:
    """Best character accuracy across the 4 90° rotations (handles symmetric grids)."""
    if not letter_rows:
        return 0.0
    if len(letter_rows) != len(gt_rows) or len(letter_rows[0]) != len(gt_rows[0]):
        return 0.0
    gt = np.array([list(row) for row in gt_rows])
    pred = np.array([list(row) for row in letter_rows])
    best = 0.0
    for k in range(4):
        rotated = np.rot90(pred, k=k)
        if rotated.shape == gt.shape:
            acc = float(np.mean(rotated == gt))
            if acc > best:
                best = acc
    return best


def _bbox_corners(bbox: Sequence[float]) -> np.ndarray:
    x, y, w, h = (float(v) for v in bbox)
    return np.array(
        [[x, y], [x + w - 1.0, y], [x + w - 1.0, y + h - 1.0], [x, y + h - 1.0]],
        dtype=np.float64,
    )


def _project_points(homography: np.ndarray, pts: np.ndarray) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(arr, np.asarray(homography, dtype=np.float64)).reshape(-1, 2)


def _draw_synthetic_sheet_page(
    letter_rows: Sequence[str],
    *,
    page_size: tuple[int, int] = (1240, 1754),
    outer_bbox: tuple[int, int, int, int] = (89, 239, 1062, 1062),
    border_px: int = 11,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Render a printed-style word-search sheet with crisp Hershey capital letters."""
    pw, ph = page_size
    ox, oy, ow, oh = outer_bbox
    rows = len(letter_rows)
    cols = len(letter_rows[0])
    ix, iy = ox + border_px, oy + border_px
    iw, ih = ow - 2 * border_px, oh - 2 * border_px

    page = np.full((ph, pw, 3), 255, dtype=np.uint8)
    cv2.rectangle(page, (ox, oy), (ox + ow - 1, oy + oh - 1), (0, 0, 0), -1)
    cv2.rectangle(page, (ix, iy), (ix + iw - 1, iy + ih - 1), (255, 255, 255), -1)

    cell_w = iw / float(cols)
    cell_h = ih / float(rows)
    font = cv2.FONT_HERSHEY_SIMPLEX
    target_h = 0.50 * cell_h
    (_, base_h), _ = cv2.getTextSize("A", font, 1.0, 2)
    scale = target_h / max(base_h, 1.0)
    thickness = max(2, int(round(scale * 2.1)))

    for r in range(rows):
        for c in range(cols):
            ch = letter_rows[r][c]
            (tw, th), _ = cv2.getTextSize(ch, font, scale, thickness)
            cx = ix + (c + 0.5) * cell_w
            cy = iy + (r + 0.5) * cell_h
            cv2.putText(
                page,
                ch,
                (int(round(cx - tw / 2.0)), int(round(cy + th / 2.0))),
                font,
                scale,
                (0, 0, 0),
                thickness,
                cv2.LINE_AA,
            )
    return page, (ix, iy, iw, ih)


def _planar_homography(
    page_w: int,
    page_h: int,
    *,
    center: tuple[float, float] = (640.0, 360.0),
    grid_center_page: tuple[float, float] | None = None,
    grid_outer_span_page: float = 1062.0,
    target_grid_px: float = 500.0,
    roll_deg: float = 0.0,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
    focal_px: float = CAMERA_FOCAL_PX,
) -> np.ndarray:
    """True 3D pinhole homography mapping page pixels -> 1280x720 scene pixels."""
    gx, gy = (
        grid_center_page
        if grid_center_page is not None
        else (page_w / 2.0, page_h / 2.0)
    )
    # Place the grid center at the origin in 3D, scale so target_grid_px fits at tilt=0.
    scale = float(target_grid_px) / max(float(grid_outer_span_page), 1.0)
    z0 = float(focal_px) / scale

    rx = math.radians(pitch_deg)
    ry = math.radians(yaw_deg)
    rz = math.radians(roll_deg)

    Rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(rx), -math.sin(rx)], [0.0, math.sin(rx), math.cos(rx)]],
        dtype=np.float64,
    )
    Ry = np.array(
        [[math.cos(ry), 0.0, math.sin(ry)], [0.0, 1.0, 0.0], [-math.sin(ry), 0.0, math.cos(ry)]],
        dtype=np.float64,
    )
    Rz = np.array(
        [[math.cos(rz), -math.sin(rz), 0.0], [math.sin(rz), math.cos(rz), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    R = Rz @ Ry @ Rx

    K = np.array(
        [[focal_px, 0.0, center[0]], [0.0, focal_px, center[1]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    # Map (u, v, 1) -> (u - gx, v - gy, 0) in page plane, then rotate + translate to z0.
    T_center = np.array([[1.0, 0.0, -gx], [0.0, 1.0, -gy], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_plane = np.column_stack([R[:, 0], R[:, 1], np.array([0.0, 0.0, z0], dtype=np.float64)])
    H = K @ H_plane @ T_center
    return H / float(H[2, 2])


def _compose_scene(
    page_bgr: np.ndarray,
    background: np.ndarray,
    homography: np.ndarray,
    *,
    noise_sigma: float = 0.0,
    rng: np.random.Generator | None = None,
    shadow: bool = False,
) -> np.ndarray:
    """Warp ``page_bgr`` onto ``background`` with soft drop shadow."""
    h, w = background.shape[:2]
    ph, pw = page_bgr.shape[:2]
    alpha = cv2.warpPerspective(
        np.full((ph, pw), 255, dtype=np.uint8),
        homography,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    warped = cv2.warpPerspective(
        page_bgr,
        homography,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    alpha_f = alpha.astype(np.float32) / 255.0
    if shadow:
        sh = cv2.GaussianBlur(alpha_f, (25, 25), sigmaX=8.0, sigmaY=8.0)
        sh = cv2.warpAffine(sh, np.float32([[1, 0, 8], [0, 1, 10]]), (w, h))
        bg_f = background.astype(np.float32) * (1.0 - 0.25 * sh)[:, :, None]
    else:
        bg_f = background.astype(np.float32)
    out = bg_f * (1.0 - alpha_f[:, :, None]) + warped.astype(np.float32) * alpha_f[:, :, None]
    img = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    if noise_sigma > 0.0:
        img = add_gaussian_noise(img, noise_sigma, rng=rng)
    return img


def _load_assets(
    testdata_dir: Path, snapshots_dir: Path, examples_dir: Path
) -> dict[str, Any]:
    ensure_test_data(testdata_dir, snapshots_dir)
    _sheet_list, sheets = _load_sheets(testdata_dir)
    example_1 = cv2.imread(str(examples_dir / "example_1.png"), cv2.IMREAD_COLOR)
    if example_1 is None:
        raise FileNotFoundError(examples_dir / "example_1.png")
    synth_meta = sheets["synth_12x12"]
    synth_path = testdata_dir / SYNTH_PAGE_REL
    synth_12 = cv2.imread(str(synth_path), cv2.IMREAD_COLOR)
    if synth_12 is None:
        raise FileNotFoundError(synth_path)
    synth_gt = tuple(str(r) for r in synth_meta["grid_letters"])
    synth_words = tuple(str(p["word"]) for p in synth_meta["placed_words"])
    ex1_words = tuple(load_words(examples_dir / "words.txt"))
    # Alternate same-size 10x10 sheet for same-size swap experiments.
    alt_words = ("APPLE", "BREAD", "CLOUD", "DELTA", "EAGLE", "FLAME", "GRAPE")
    alt_grid, _ = generate_word_search_grid(10, 10, alt_words, seed=99)
    alt_rows = tuple("".join(row) for row in alt_grid)
    alt_page, alt_inner = _draw_synthetic_sheet_page(alt_rows)
    background = _table_background(CANONICAL_SIZE[0], CANONICAL_SIZE[1], seed=404)
    return {
        "sheets": sheets,
        "example_1": example_1,
        "example_1_inner": EXAMPLE_1_INNER_BBOX,
        "example_1_outer": EXAMPLE_1_OUTER_BBOX,
        "example_1_gt": EXAMPLE_1_GT,
        "example_1_words": ex1_words,
        "synth_12": synth_12,
        "synth_12_inner": tuple(int(v) for v in synth_meta["source_grid_inner_bbox"]),
        "synth_12_outer": tuple(int(v) for v in synth_meta["source_grid_outer_bbox"]),
        "synth_12_gt": synth_gt,
        "synth_12_words": synth_words,
        "alt_10": alt_page,
        "alt_10_inner": alt_inner,
        "alt_10_outer": EXAMPLE_1_OUTER_BBOX,
        "alt_10_gt": alt_rows,
        "alt_10_words": alt_words,
        "background": background,
    }


def _grid_center(bbox: Sequence[int]) -> tuple[float, float]:
    return (bbox[0] + bbox[2] / 2.0, bbox[1] + bbox[3] / 2.0)


def _background_normalize(gray: np.ndarray, sigma: float = 31.0) -> np.ndarray:
    """Classical illumination normalization: divide image by smooth Gaussian background."""
    bg = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
    bg = np.maximum(bg, 1.0)
    norm = (gray.astype(np.float32) / bg) * 235.0
    return np.clip(np.rint(norm), 0, 255).astype(np.uint8)


def _draw_occlusion(
    frame: np.ndarray,
    grid_corners: np.ndarray,
    *,
    shape: str,
    target_frac: float,
) -> tuple[np.ndarray, float]:
    """Overlay a skin-tone hand oval or dark pen bar covering ~target_frac of the grid."""
    if target_frac <= 0.0:
        return frame.copy(), 0.0
    h, w = frame.shape[:2]
    grid_mask = np.zeros((h, w), dtype=np.uint8)
    quad_i = np.round(grid_corners).astype(np.int32)
    cv2.fillConvexPoly(grid_mask, quad_i, 255)
    grid_area = max(1, cv2.countNonZero(grid_mask))

    x0, y0 = grid_corners.min(axis=0)
    x1, y1 = grid_corners.max(axis=0)
    gw, gh = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0

    # Binary search scale so actual grid coverage matches target_frac closely.
    lo, hi = 0.02, 2.0
    best_mask = np.zeros((h, w), dtype=np.uint8)
    best_frac = 0.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        occ_mask = np.zeros((h, w), dtype=np.uint8)
        if shape == "hand_blob":
            rx = max(4, int(round(gw * 0.55 * mid)))
            ry = max(4, int(round(gh * 0.42 * mid)))
            # Enter from bottom-right edge like a real hand reaching onto the sheet.
            hx = int(round(x1 - rx * 0.35))
            hy = int(round(y1 - ry * 0.35))
            cv2.ellipse(occ_mask, (hx, hy), (rx, ry), -25.0, 0.0, 360.0, 255, -1)
        elif shape == "pen_bar":
            half_t = max(2, int(round(min(gw, gh) * 0.35 * mid)))
            p1 = (int(round(x0 - gw * 0.05)), int(round(cy + gh * 0.18)))
            p2 = (int(round(x1 + gw * 0.05)), int(round(cy - gh * 0.18)))
            cv2.line(occ_mask, p1, p2, 255, thickness=2 * half_t)
        else:
            raise ValueError(f"Unknown occlusion shape: {shape!r}")
        overlap = cv2.countNonZero(cv2.bitwise_and(occ_mask, grid_mask))
        frac = overlap / float(grid_area)
        if abs(frac - target_frac) < abs(best_frac - target_frac):
            best_frac = frac
            best_mask = occ_mask
        if frac < target_frac:
            lo = mid
        else:
            hi = mid

    out = frame.copy()
    if shape == "hand_blob":
        # Warm skin-like gradient patch.
        base = np.array([128.0, 162.0, 206.0], dtype=np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        shading = 0.88 + 0.18 * np.sin((xx + yy) * 0.015)
        patch = np.clip(base[None, None, :] * shading[:, :, None], 0, 255).astype(np.uint8)
    else:
        # Dark blue-gray matte pen body with a slim highlight stripe.
        patch = np.full_like(out, (52, 46, 40))
        p1 = (int(round(x0 - gw * 0.05)), int(round(cy + gh * 0.18)))
        p2 = (int(round(x1 + gw * 0.05)), int(round(cy - gh * 0.18)))
        cv2.line(patch, p1, p2, (110, 102, 92), thickness=6)
    mask_bool = best_mask > 0
    out[mask_bool] = patch[mask_bool]
    return out, float(best_frac)


def _apply_lighting_condition(frame: np.ndarray, condition: str) -> np.ndarray:
    h, w = frame.shape[:2]
    if condition == "even":
        return frame.copy()
    if condition == "dim_0.35":
        return _scale_bgr(frame, (0.35, 0.35, 0.35))
    if condition == "gradient_0.4_1.0":
        return apply_illumination_gradient(frame, start=0.40, end=1.0)
    if condition == "shadow_half_0.45":
        out = apply_illumination_gradient(frame, start=1.0, end=0.52)
        return apply_shadow(out, strength=0.45, center=(w * 0.68, h * 0.55), axes=(w * 0.36, h * 0.62))
    if condition == "vignette_0.65":
        return apply_vignette(frame, strength=0.65)
    if condition == "mixed_warm":
        out = _scale_bgr(frame, (0.80, 0.94, 1.14))
        return apply_illumination_gradient(out, start=1.0, end=0.64)
    if condition == "harsh_shadow_0.25":
        # Strong diagonal shadow dropping illumination to 25% over half the page.
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ramp = 1.0 / (1.0 + np.exp(-((xx - w * 0.52) * 0.035 + (yy - h * 0.50) * 0.015)))
        factor = 1.0 - 0.75 * ramp
        return np.clip(np.rint(frame.astype(np.float32) * factor[:, :, None]), 0, 255).astype(np.uint8)
    raise ValueError(f"Unknown lighting condition: {condition!r}")


def _save_tile_grid(tiles: Sequence[np.ndarray], path: Path, cols: int = 3) -> None:
    if not tiles:
        return
    tile_h, tile_w = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    canvas = np.full((rows * tile_h, cols * tile_w, 3), 24, dtype=np.uint8)
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, cols)
        y0, x0 = r * tile_h, c * tile_w
        canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas)


def _annotate_tile(
    frame: np.ndarray,
    label: str,
    *,
    grid=None,
    info=None,
    color: tuple[int, int, int] = (120, 235, 120),
) -> np.ndarray:
    view = frame.copy()
    if grid is not None and grid.found:
        view = draw_grid_overlay(view, grid)
    if info is not None:
        view = draw_tracking_overlay(view, info)
    cv2.rectangle(view, (0, 0), (view.shape[1], 34), (20, 22, 26), -1)
    cv2.putText(view, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
    return _fit_tile(view, (426, 240))


# --------------------------------------------------------------- 1. static
def run_static_sequences(
    assets: dict[str, Any], snapshots_dir: Path, results_dir: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    entries = {e["condition"]: e for e in _load_scene_entries(snapshots_dir)}
    bg = assets["background"]
    h12 = _planar_homography(
        assets["synth_12"].shape[1],
        assets["synth_12"].shape[0],
        grid_center_page=_grid_center(assets["synth_12_outer"]),
        grid_outer_span_page=float(assets["synth_12_outer"][2]),
        target_grid_px=520.0,
    )
    frame_12 = _compose_scene(assets["synth_12"], bg, h12, noise_sigma=3.0, rng=np.random.default_rng(71), shadow=True)
    gt_12_corners = _project_points(h12, _bbox_corners(assets["synth_12_inner"]))

    specs: list[tuple[str, str, np.ndarray, tuple[int, int], tuple[str, ...], tuple[str, ...], np.ndarray | None]] = []
    for cond in ("frontal_even_near", "rotated_90", "perspective_tilt_35", "side_light_half_shadow"):
        entry = entries[cond]
        img = cv2.imread(str(snapshots_dir / entry["file"]), cv2.IMREAD_COLOR)
        h_page = np.asarray(entry["scene"]["homography_page_to_scene"], dtype=np.float64)
        gt_corners = _project_points(h_page, _bbox_corners(assets["example_1_inner"]))
        specs.append((cond, entry["source_kind"], img, (10, 10), assets["example_1_gt"], assets["example_1_words"], gt_corners))
    specs.append(("synth_12x12_static", "synthetic_scene", frame_12, (12, 12), assets["synth_12_gt"], assets["synth_12_words"], gt_12_corners))

    rows: list[dict[str, Any]] = []
    for seq_name, src_kind, img, (er, ec), gt_rows, words, gt_corners in specs:
        cfg = RuntimeConfig()
        ctrl = TrackingController(cfg, words=words)
        n_frames = 60
        visited: list[str] = []
        corner_errs: list[float] = []
        reproj_errs: list[float] = []
        last_pkt = None
        for i in range(n_frames):
            pkt = preprocess_frame(img, index=i, detect_scale=0.5)
            info = ctrl.step(pkt, i, timer=StageTimer())
            last_pkt = pkt
            if info.state.value not in visited:
                visited.append(info.state.value)
            if pkt.grid is not None and pkt.grid.found and gt_corners is not None:
                ce = _best_corner_error(pkt.grid.corners, gt_corners)
                if ce is not None:
                    corner_errs.append(ce)
            if info.reprojection_error_px is not None:
                reproj_errs.append(float(info.reprojection_error_px))
        acc = _best_letter_accuracy(
            ctrl.locked_letters.letter_rows if ctrl.locked_letters else None,
            gt_rows,
        )
        found = ctrl.locked_search.found_count if ctrl.locked_search else 0
        doubt = ctrl.locked_search.doubtful_count if ctrl.locked_search else 0
        total_w = len(words)
        # Exclude absent ROBOT from denominator only if reporting separately; keep raw total here.
        pct = 100.0 * ctrl.full_detection_count / float(n_frames)
        rows.append(
            {
                "sequence": seq_name,
                "source_kind": src_kind,
                "frames": n_frames,
                "expected_rows": er,
                "expected_cols": ec,
                "states_visited": "->".join(visited),
                "full_detections": ctrl.full_detection_count,
                "full_detection_pct": _round(pct, 2),
                "search_runs": ctrl.search_run_count,
                "reads": ctrl.read_count,
                "verifies": ctrl.verify_count,
                "final_state": ctrl.state.value,
                "reader_acc": _round(acc, 4),
                "exact_words_found": found - doubt,
                "doubt_words": doubt,
                "total_words": total_w,
                "corner_err_mean_px": _round(float(np.mean(corner_errs)) if corner_errs else None, 3),
                "corner_err_max_px": _round(float(np.max(corner_errs)) if corner_errs else None, 3),
                "mean_reproj_err_px": _round(float(np.mean(reproj_errs)) if reproj_errs else None, 4),
            }
        )
        _ = last_pkt

    _write_csv(results_dir / "t4_static_sequences.csv", rows, STATIC_FIELDS)
    max_pct = max(float(r["full_detection_pct"]) for r in rows)
    summary = {
        "sequences": len(rows),
        "max_full_detection_pct": round(max_pct, 2),
        "all_under_20pct": max_pct <= MAX_STATIC_FULL_DETECT_PCT,
        "all_search_once": all(int(r["search_runs"]) == 1 for r in rows),
        "all_ended_track": all(r["final_state"] == "TRACK" for r in rows),
    }
    return rows, summary


# --------------------------------------------------------------- 2. motion
def _render_motion_sequence(
    assets: dict[str, Any], name: str, n_frames: int = 50
) -> list[tuple[np.ndarray, np.ndarray | None]]:
    page = assets["example_1"]
    pw, ph = page.shape[1], page.shape[0]
    bg = assets["background"]
    gc = _grid_center(assets["example_1_outer"])
    gspan = float(assets["example_1_outer"][2])
    inner_pts = _bbox_corners(assets["example_1_inner"])
    rng = np.random.default_rng(2026 + len(name))
    frames: list[tuple[np.ndarray, np.ndarray | None]] = []

    for i in range(n_frames):
        t = i / max(1, n_frames - 1)
        if name == "pan_smooth":
            # Hold 6 frames to lock+read cleanly, then smooth sinusoidal pan.
            phase = max(0.0, (i - 6) / float(max(1, n_frames - 7)))
            cx = 640.0 + 90.0 * math.sin(2.0 * math.pi * phase)
            cy = 360.0 + 45.0 * math.sin(4.0 * math.pi * phase)
            H = _planar_homography(pw, ph, center=(cx, cy), grid_center_page=gc, grid_outer_span_page=gspan, target_grid_px=480.0)
        elif name == "rotate_360":
            phase = max(0.0, (i - 6) / float(max(1, n_frames - 7)))
            roll = 360.0 * phase
            H = _planar_homography(pw, ph, grid_center_page=gc, grid_outer_span_page=gspan, target_grid_px=470.0, roll_deg=roll)
        elif name == "scale_near_far":
            phase = max(0.0, (i - 6) / float(max(1, n_frames - 7)))
            span = 500.0 - 190.0 * math.sin(math.pi * phase)  # 500 -> 310 -> 500
            H = _planar_homography(pw, ph, grid_center_page=gc, grid_outer_span_page=gspan, target_grid_px=span)
        elif name == "tilt_ramp":
            phase = max(0.0, (i - 6) / float(max(1, n_frames - 7)))
            pitch = 45.0 * math.sin(math.pi * phase)  # 0 -> 45 -> 0
            H = _planar_homography(pw, ph, grid_center_page=gc, grid_outer_span_page=gspan, target_grid_px=490.0, pitch_deg=pitch)
        elif name == "fast_jump_recover":
            if 20 <= i <= 24:
                frames.append((bg.copy(), None))
                continue
            if 15 <= i < 20:
                cx = 640.0 + 160.0
                cy = 360.0 + 55.0
                roll = 18.0
            else:
                cx = 640.0 + (20.0 if i >= 25 else 0.0)
                cy = 360.0
                roll = 0.0
            H = _planar_homography(pw, ph, center=(cx, cy), grid_center_page=gc, grid_outer_span_page=gspan, target_grid_px=480.0, roll_deg=roll)
        else:
            raise ValueError(f"Unknown motion sequence: {name!r}")

        frame = _compose_scene(page, bg, H, noise_sigma=2.5, rng=rng, shadow=True)
        gt_corners = _project_points(H, inner_pts)
        frames.append((frame, gt_corners))
    return frames


def run_motion_sequences(
    assets: dict[str, Any], results_dir: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    seq_names = ("pan_smooth", "rotate_360", "scale_near_far", "tilt_ramp", "fast_jump_recover")
    rows: list[dict[str, Any]] = []
    tiles: list[np.ndarray] = []

    for name in seq_names:
        frames = _render_motion_sequence(assets, name, n_frames=50)
        cfg = RuntimeConfig()
        ctrl = TrackingController(cfg, words=assets["example_1_words"])
        visited: list[str] = []
        corner_errs: list[float] = []
        reproj_errs: list[float] = []
        inliers_list: list[int] = []
        visible = 0
        tracked_ok = 0
        reanchors = 0
        lost_frames = 0
        saw_lost = False
        recovered = False
        tile_idx = 28 if name != "fast_jump_recover" else 26
        sample_tile = None

        for i, (img, gt_corners) in enumerate(frames):
            pkt = preprocess_frame(img, index=i, detect_scale=0.5)
            info = ctrl.step(pkt, i, timer=StageTimer())
            if info.state.value not in visited:
                visited.append(info.state.value)
            if info.reanchored:
                reanchors += 1
            if info.state == TrackerState.LOST:
                lost_frames += 1
                saw_lost = True
            if saw_lost and info.state == TrackerState.TRACK:
                recovered = True
            if gt_corners is not None:
                visible += 1
                if info.tracking_ok or (i == 0 and pkt.grid is not None and pkt.grid.found):
                    tracked_ok += 1
                if pkt.grid is not None and pkt.grid.found:
                    ce = _best_corner_error(pkt.grid.corners, gt_corners)
                    if ce is not None:
                        corner_errs.append(ce)
            if info.reprojection_error_px is not None:
                reproj_errs.append(float(info.reprojection_error_px))
            if info.inliers > 0:
                inliers_list.append(int(info.inliers))
            if i == tile_idx:
                sample_tile = _annotate_tile(
                    img,
                    f"{name} f{i} {info.state.value} inl={info.inliers}",
                    grid=pkt.grid,
                    info=info,
                )
        if sample_tile is not None:
            tiles.append(sample_tile)
        if name == "fast_jump_recover":
            # Also save a mid-gap LOST sample.
            img_gap = frames[20][0]
            tiles.append(_annotate_tile(img_gap, "fast_jump_recover f20 LOST (paper gone)", color=(70, 170, 255)))

        acc = _best_letter_accuracy(
            ctrl.locked_letters.letter_rows if ctrl.locked_letters else None,
            assets["example_1_gt"],
        )
        found = ctrl.locked_search.found_count if ctrl.locked_search else 0
        rows.append(
            {
                "sequence": name,
                "frames": len(frames),
                "visible_frames": visible,
                "states_visited": "->".join(visited),
                "tracked_ok_frames": tracked_ok,
                "tracking_ok_pct": _round(100.0 * tracked_ok / max(1, visible), 2),
                "full_detections": ctrl.full_detection_count,
                "full_detection_pct": _round(100.0 * ctrl.full_detection_count / len(frames), 2),
                "reanchors": reanchors,
                "lost_frames": lost_frames,
                "recovered": recovered if name == "fast_jump_recover" else True,
                "search_runs": ctrl.search_run_count,
                "corner_err_mean_px": _round(float(np.mean(corner_errs)) if corner_errs else None, 3),
                "corner_err_p95_px": _round(float(np.percentile(corner_errs, 95)) if corner_errs else None, 3),
                "corner_err_max_px": _round(float(np.max(corner_errs)) if corner_errs else None, 3),
                "mean_reproj_err_px": _round(float(np.mean(reproj_errs)) if reproj_errs else None, 4),
                "min_inliers": int(min(inliers_list)) if inliers_list else 0,
                "median_inliers": int(round(float(np.median(inliers_list)))) if inliers_list else 0,
                "final_state": ctrl.state.value,
                "final_reader_acc": _round(acc, 4),
                "exact_words_found": found,
                "total_words": len(assets["example_1_words"]),
            }
        )

    _write_csv(results_dir / "t4_tracking_motion.csv", rows, MOTION_FIELDS)
    _save_tile_grid(tiles, results_dir / "contact_t4_tracking.png", cols=3)
    summary = {
        "sequences": len(rows),
        "all_states_exercised": any(r["lost_frames"] > 0 and r["recovered"] for r in rows),
        "mean_tracking_ok_pct": round(float(np.mean([float(r["tracking_ok_pct"]) for r in rows])), 2),
    }
    return rows, summary


# ----------------------------------------------------------- 3. blur & voting
def run_blur_and_voting(
    assets: dict[str, Any], snapshots_dir: Path, results_dir: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    entries = _load_scene_entries(snapshots_dir)
    thresh = float(DEFAULT_BLUR_THRESHOLD)

    # (a) Focus-score separation on all 10 snapshots (native-scale grid probe).
    for entry in entries:
        img = cv2.imread(str(snapshots_dir / entry["file"]), cv2.IMREAD_COLOR)
        pkt = preprocess_frame(img, index=0, detect_scale=0.5)
        det = detect_grid(pkt.gray, raw_gray=pkt.raw_gray, detect_input=pkt.detect_input, detect_scale=0.5)
        if det.found and det.corners is not None and det.warped is not None:
            score = grid_focus_score(
                pkt.raw_gray,
                det.corners,
                rows=det.rows,
                cols=det.cols,
                max_cell_px=det.cell_px,
                cached_warped=det.warped,
                cached_cell_px=det.cell_px,
            )
        else:
            score = 0.0
        rows.append(
            {
                "study": "snapshot_gate",
                "label": entry["condition"],
                "blur_length": int(entry.get("degradations", {}).get("motion_blur", {}).get("length_px", 0)),
                "blur_angle_deg": float(entry.get("degradations", {}).get("motion_blur", {}).get("angle_deg", 0.0)),
                "vote_frames_cfg": "",
                "focus_score": _round(score, 4),
                "threshold": thresh,
                "flagged_blurry": score < thresh,
                "frames": 1,
                "blur_frames_injected": "",
                "blur_frames_skipped": "",
                "reads_on_blur": "",
                "final_state": "",
                "reader_acc": "",
                "search_runs": "",
                "matrix_changes": "",
            }
        )

    # (b) Synthetic motion blur length sweep on snap_01 at source resolution
    # (scored with the same native-scale probe as the live tracking gate).
    snap1 = cv2.imread(str(snapshots_dir / "snap_01_frontal_even_near.png"), cv2.IMREAD_COLOR)
    p1 = preprocess_frame(snap1, index=0, detect_scale=0.5)
    det1 = detect_grid(p1.gray, raw_gray=p1.raw_gray, detect_input=p1.detect_input, detect_scale=0.5)
    assert det1.found and det1.corners is not None and det1.warped is not None
    for length in (0, 3, 5, 7, 11, 15, 19, 21, 31):
        for angle in ((0.0,) if length == 0 else (0.0, 45.0, 90.0)):
            blurred_src = snap1 if length == 0 else motion_blur(snap1, length, angle)
            pkt_b = preprocess_frame(blurred_src, index=0, detect_scale=0.5)
            sc = grid_focus_score(
                pkt_b.raw_gray,
                det1.corners,
                rows=det1.rows,
                cols=det1.cols,
                max_cell_px=det1.cell_px,
            )
            rows.append(
                {
                    "study": "blur_sweep",
                    "label": f"L{length}_a{int(angle)}",
                    "blur_length": length,
                    "blur_angle_deg": angle,
                    "vote_frames_cfg": "",
                    "focus_score": _round(sc, 4),
                    "threshold": thresh,
                    "flagged_blurry": sc < thresh,
                    "frames": 1,
                    "blur_frames_injected": "",
                    "blur_frames_skipped": "",
                    "reads_on_blur": "",
                    "final_state": "",
                    "reader_acc": "",
                    "search_runs": "",
                    "matrix_changes": "",
                }
            )

    # (c) Stream blur injection & voting comparison (vote_frames in {1, 3, 5}).
    # Inject blur on frames 3, 4 (during READ), 8 (during READ/TRACK), 15, 20 (during TRACK verify).
    blur_indices = {3, 4, 8, 15, 20}
    blurred_15 = motion_blur(snap1, 15, 0.0)
    blurred_19 = motion_blur(snap1, 19, 25.0)
    rng = np.random.default_rng(303)
    for vf in (1, 3, 5):
        cfg = RuntimeConfig(vote_frames=vf, redetect_interval=15, verify_every=5)
        ctrl = TrackingController(cfg, words=assets["example_1_words"])
        skipped = 0
        reads_on_blur = 0
        matrix_changes = 0
        for i in range(30):
            if i in blur_indices:
                src = blurred_15 if i in (3, 8, 15) else blurred_19
            else:
                src = add_gaussian_noise(snap1, 4.0, rng=rng)
            reads_before = ctrl.read_count
            info = ctrl.step(preprocess_frame(src, index=i, detect_scale=0.5), i, timer=StageTimer())
            if i in blur_indices:
                if info.skipped_blur:
                    skipped += 1
                reads_on_blur += ctrl.read_count - reads_before
            if info.letter_matrix_changed:
                matrix_changes += 1
        acc = _best_letter_accuracy(
            ctrl.locked_letters.letter_rows if ctrl.locked_letters else None,
            assets["example_1_gt"],
        )
        rows.append(
            {
                "study": "stream_voting",
                "label": f"vote_{vf}_blur_inject",
                "blur_length": 15,
                "blur_angle_deg": 0.0,
                "vote_frames_cfg": vf,
                "focus_score": _round(
                    grid_focus_score(
                        p1.raw_gray,
                        det1.corners,
                        rows=det1.rows,
                        cols=det1.cols,
                        max_cell_px=det1.cell_px,
                        cached_warped=det1.warped,
                        cached_cell_px=det1.cell_px,
                    ),
                    4,
                ),
                "threshold": thresh,
                "flagged_blurry": "",
                "frames": 30,
                "blur_frames_injected": len(blur_indices),
                "blur_frames_skipped": skipped,
                "reads_on_blur": reads_on_blur,
                "final_state": ctrl.state.value,
                "reader_acc": _round(acc, 4),
                "search_runs": ctrl.search_run_count,
                "matrix_changes": matrix_changes,
            }
        )

    _write_csv(results_dir / "t4_blur_voting.csv", rows, BLUR_GATE_FIELDS)
    gate_rows = [r for r in rows if r["study"] == "snapshot_gate"]
    sharp_snaps = [r for r in gate_rows if r["label"] != "motion_blur"]
    blur_snap = [r for r in gate_rows if r["label"] == "motion_blur"]
    vote_rows = [r for r in rows if r["study"] == "stream_voting"]
    summary = {
        "threshold": thresh,
        "sharp_snapshots_accepted": sum(not r["flagged_blurry"] for r in sharp_snaps),
        "sharp_snapshots_total": len(sharp_snaps),
        "motion_blur_snapshot_rejected": all(bool(r["flagged_blurry"]) for r in blur_snap),
        "reads_on_blur_default_vote3": next(
            int(r["reads_on_blur"]) for r in vote_rows if r["vote_frames_cfg"] == 3
        ),
        "skipped_blur_default_vote3": next(
            int(r["blur_frames_skipped"]) for r in vote_rows if r["vote_frames_cfg"] == 3
        ),
    }
    return rows, summary


# -------------------------------------------------------------- 4. sheet swap
def run_sheet_swap(
    assets: dict[str, Any], results_dir: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    bg = assets["background"]

    def render_page(key: str, roll: float = 0.0) -> np.ndarray:
        page = assets[key]
        outer = assets[f"{key}_outer"]
        H = _planar_homography(
            page.shape[1],
            page.shape[0],
            grid_center_page=_grid_center(outer),
            grid_outer_span_page=float(outer[2]),
            target_grid_px=500.0,
            roll_deg=roll,
        )
        return _compose_scene(page, bg, H, noise_sigma=2.5, rng=np.random.default_rng(505), shadow=True)

    f_ex1 = render_page("example_1", 0.0)
    f_ex1_90 = render_page("example_1", 90.0)
    f_12 = render_page("synth_12", 0.0)
    f_alt = render_page("alt_10", 0.0)

    scenarios = [
        ("unchanged_60", f_ex1, (10, 10), f_ex1, (10, 10), assets["example_1_gt"], assets["example_1_words"], 60, None),
        ("swap_10x10_to_12x12", f_ex1, (10, 10), f_12, (12, 12), assets["synth_12_gt"], assets["synth_12_words"], 50, 20),
        ("swap_same_size_10x10", f_ex1, (10, 10), f_alt, (10, 10), assets["alt_10_gt"], assets["alt_10_words"], 50, 20),
        ("swap_rotate_90", f_ex1, (10, 10), f_ex1_90, (10, 10), assets["example_1_gt"], assets["example_1_words"], 50, 20),
    ]
    rows: list[dict[str, Any]] = []
    for name, fa, sa, fb, sb, gt_b, words_b, total_frames, swap_at in scenarios:
        # Use union of words so the controller can find words before and after swap.
        if name == "unchanged_60":
            words = assets["example_1_words"]
        else:
            words = tuple(dict.fromkeys(list(assets["example_1_words"]) + list(words_b)))
        cfg = RuntimeConfig()
        ctrl = TrackingController(cfg, words=words)
        replaced_events = 0
        lost_events = 0
        relock_frame: int | None = None
        for i in range(total_frames):
            img = fa if (swap_at is None or i < swap_at) else fb
            info = ctrl.step(preprocess_frame(img, index=i, detect_scale=0.5), i, timer=StageTimer())
            if info.sheet_replaced:
                replaced_events += 1
            if info.state == TrackerState.LOST:
                lost_events += 1
            if swap_at is not None and i >= swap_at and relock_frame is None and info.state == TrackerState.TRACK and replaced_events > 0:
                relock_frame = i - swap_at
        final_rows = ctrl.locked_letters.letter_rows if ctrl.locked_letters else None
        acc = _best_letter_accuracy(final_rows, gt_b)
        final_found = (
            sum(1 for w in words_b if ctrl.locked_search.word(w).found)
            if ctrl.locked_search is not None
            else 0
        )
        rows.append(
            {
                "scenario": name,
                "frames": total_frames,
                "sheet_a_size": f"{sa[0]}x{sa[1]}",
                "sheet_b_size": f"{sb[0]}x{sb[1]}",
                "sheet_replaced_events": replaced_events,
                "sheet_replaced_detected": replaced_events > 0,
                "lost_events": lost_events,
                "search_runs": ctrl.search_run_count,
                "final_state": ctrl.state.value,
                "final_rows": ctrl.locked_letters.rows if ctrl.locked_letters else 0,
                "final_cols": ctrl.locked_letters.cols if ctrl.locked_letters else 0,
                "final_rotation_deg": ctrl.locked_rotation,
                "final_reader_acc": _round(acc, 4),
                "final_words_found": final_found,
                "final_total_words": len(words_b),
                "frames_to_relock": relock_frame if relock_frame is not None else "",
            }
        )
    _write_csv(results_dir / "t4_sheet_swap.csv", rows, SWAP_FIELDS)
    summary = {
        "unchanged_search_runs": int(rows[0]["search_runs"]),
        "unchanged_false_replace": bool(rows[0]["sheet_replaced_detected"]),
        "swap_10x10_to_12x12_detected": bool(rows[1]["sheet_replaced_detected"]),
        "swap_same_size_detected": bool(rows[2]["sheet_replaced_detected"]),
        "swap_rotate_90_detected": bool(rows[3]["sheet_replaced_detected"]),
    }
    return rows, summary


# ----------------------------------------------------------- 5. cell-size sweep
def run_cell_size_sweep(
    assets: dict[str, Any], results_dir: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cell_targets = (12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64)
    bg = assets["background"]
    rows: list[dict[str, Any]] = []
    tiles: list[np.ndarray] = []

    for sheet_key, grid_n, sigma in (
        ("example_1", 10, 0.0),
        ("example_1", 10, 3.0),
        ("synth_12", 12, 3.0),
    ):
        page = assets[sheet_key]
        outer = assets[f"{sheet_key}_outer"]
        inner = assets[f"{sheet_key}_inner"]
        gt_rows = assets[f"{sheet_key}_gt"]
        words = assets[f"{sheet_key}_words"]
        inner_corners = _bbox_corners(inner)

        for target_cell in cell_targets:
            # Avoid clipping out of 720p frame (max outer grid span <= 700 px).
            target_inner_px = float(target_cell * grid_n)
            target_outer_px = target_inner_px * (float(outer[2]) / float(inner[2]))
            if target_outer_px > 700.0:
                continue
            H = _planar_homography(
                page.shape[1],
                page.shape[0],
                grid_center_page=_grid_center(outer),
                grid_outer_span_page=float(outer[2]),
                target_grid_px=target_outer_px,
            )
            scene = _compose_scene(
                page, bg, H, noise_sigma=sigma, rng=np.random.default_rng(700 + target_cell)
            )
            gt_corners = _project_points(H, inner_corners)
            measured_cell = float(
                0.5 * (np.linalg.norm(gt_corners[1] - gt_corners[0]) + np.linalg.norm(gt_corners[3] - gt_corners[0])) / grid_n
            )
            pkt = preprocess_frame(scene, index=0, detect_scale=0.5)
            # Oracle direct warp from exact GT corners isolates reader resolution limit.
            oracle = grid_from_corners(pkt.raw_gray, gt_corners, rows=grid_n, cols=grid_n, cell_px=64, order=False)
            acc_direct = 0.0
            exact_direct = 0
            if oracle.found and oracle.warped is not None:
                lg = read_letter_grid(oracle.warped, rows=grid_n, cols=grid_n, cell_px=64)
                acc_direct = _best_letter_accuracy(lg.letter_rows, gt_rows)
                sr = search_with_orientation((lg,), words, tolerant=False)
                exact_direct = sr.found_count

            det = detect_grid(pkt.gray, raw_gray=pkt.raw_gray, detect_input=pkt.detect_input, detect_scale=0.5)
            size_ok = bool(det.found and det.rows == grid_n and det.cols == grid_n)
            ce = _best_corner_error(det.corners, gt_corners) if det.found else None
            sc = focus_score(det.warped) if det.found and det.warped is not None else 0.0
            acc_e2e = 0.0
            exact_e2e = 0
            tol_e2e = 0
            if size_ok and det.warped is not None:
                lg_e = read_letter_grid(det.warped, rows=grid_n, cols=grid_n, cell_px=64)
                acc_e2e = _best_letter_accuracy(lg_e.letter_rows, gt_rows)
                sr_ex = search_with_orientation((lg_e,), words, tolerant=False)
                sr_tol = search_with_orientation((lg_e,), words, tolerant=True)
                exact_e2e = sr_ex.found_count
                tol_e2e = sr_tol.found_count
            rows.append(
                {
                    "sheet": sheet_key,
                    "rows": grid_n,
                    "cols": grid_n,
                    "target_cell_px": target_cell,
                    "measured_cell_px": _round(measured_cell, 2),
                    "noise_sigma": sigma,
                    "grid_found": bool(det.found),
                    "detected_rows": det.rows if det.found else 0,
                    "detected_cols": det.cols if det.found else 0,
                    "size_correct": size_ok,
                    "corner_err_mean_px": _round(ce, 3),
                    "focus_score": _round(sc, 3),
                    "reader_acc_direct": _round(acc_direct, 4),
                    "reader_acc_e2e": _round(acc_e2e, 4),
                    "exact_words_direct": exact_direct,
                    "exact_words_e2e": exact_e2e,
                    "tolerant_words_e2e": tol_e2e,
                    "total_words": len(words),
                }
            )
            if sheet_key == "example_1" and sigma == 3.0 and target_cell in (12, 16, 20, 24, 32, 48):
                # Crop centered around the sheet so the difference in letter size is visible.
                cx, cy = 640, 360
                half = 260
                crop = scene[max(0, cy - half) : cy + half, max(0, cx - half) : cx + half]
                tiles.append(
                    _annotate_tile(
                        crop,
                        f"cell={target_cell}px det={'OK' if size_ok else 'NO'} acc={acc_e2e*100:.0f}%",
                        color=(120, 235, 120) if acc_e2e >= 0.95 else (70, 170, 255),
                    )
                )

    _write_csv(results_dir / "t4_cell_size_sweep.csv", rows, CELL_SIZE_FIELDS)
    _save_tile_grid(tiles, results_dir / "contact_t4_cell_size.png", cols=3)

    def smallest(sheet: str, sigma: float, min_acc: float) -> int | None:
        hits = [
            int(r["target_cell_px"])
            for r in rows
            if r["sheet"] == sheet
            and float(r["noise_sigma"]) == sigma
            and bool(r["size_correct"])
            and float(r["reader_acc_e2e"]) >= min_acc
        ]
        return min(hits) if hits else None

    summary = {
        "example_1_s3_smallest_ge95_px": smallest("example_1", 3.0, 0.95),
        "example_1_s3_smallest_ge90_px": smallest("example_1", 3.0, 0.90),
        "example_1_s0_smallest_ge95_px": smallest("example_1", 0.0, 0.95),
        "synth_12_s3_smallest_ge95_px": smallest("synth_12", 3.0, 0.95),
        "synth_12_s3_smallest_ge90_px": smallest("synth_12", 3.0, 0.90),
    }
    return rows, summary


# --------------------------------------------------------------- 6. tilt sweep
def run_tilt_sweep(
    assets: dict[str, Any], results_dir: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    page = assets["example_1"]
    outer = assets["example_1_outer"]
    inner = assets["example_1_inner"]
    gt_rows = assets["example_1_gt"]
    words = assets["example_1_words"]
    bg = assets["background"]
    inner_corners = _bbox_corners(inner)
    angles = (0, 10, 20, 30, 35, 40, 45, 50, 55, 60, 65, 70, 74, 76, 78, 80, 82, 85)
    rows: list[dict[str, Any]] = []
    tiles: list[np.ndarray] = []

    for axis in ("pitch", "yaw"):
        for deg in angles:
            H = _planar_homography(
                page.shape[1],
                page.shape[0],
                grid_center_page=_grid_center(outer),
                grid_outer_span_page=float(outer[2]),
                target_grid_px=520.0,
                pitch_deg=float(deg) if axis == "pitch" else 0.0,
                yaw_deg=float(deg) if axis == "yaw" else 0.0,
            )
            scene = _compose_scene(page, bg, H, noise_sigma=3.0, rng=np.random.default_rng(900 + deg), shadow=True)
            gt_corners = _project_points(H, inner_corners)
            if axis == "pitch":
                w_top = float(np.linalg.norm(gt_corners[1] - gt_corners[0]))
                w_bot = float(np.linalg.norm(gt_corners[2] - gt_corners[3]))
                ratio = min(w_top, w_bot) / max(w_top, w_bot, 1e-6)
                min_cell_span = float(
                    0.5 * (np.linalg.norm(gt_corners[3] - gt_corners[0]) + np.linalg.norm(gt_corners[2] - gt_corners[1])) / 10.0
                )
            else:
                h_left = float(np.linalg.norm(gt_corners[3] - gt_corners[0]))
                h_right = float(np.linalg.norm(gt_corners[2] - gt_corners[1]))
                ratio = min(h_left, h_right) / max(h_left, h_right, 1e-6)
                min_cell_span = float(
                    0.5 * (np.linalg.norm(gt_corners[1] - gt_corners[0]) + np.linalg.norm(gt_corners[2] - gt_corners[3])) / 10.0
                )

            pkt = preprocess_frame(scene, index=0, detect_scale=0.5)
            oracle = grid_from_corners(pkt.raw_gray, gt_corners, rows=10, cols=10, cell_px=64, order=False)
            acc_direct = 0.0
            exact_direct = 0
            if oracle.found and oracle.warped is not None:
                lg = read_letter_grid(oracle.warped, rows=10, cols=10, cell_px=64)
                acc_direct = _best_letter_accuracy(lg.letter_rows, gt_rows)
                exact_direct = search_with_orientation((lg,), words, tolerant=False).found_count

            det = detect_grid(pkt.gray, raw_gray=pkt.raw_gray, detect_input=pkt.detect_input, detect_scale=0.5)
            size_ok = bool(det.found and det.rows == 10 and det.cols == 10)
            ce = _best_corner_error(det.corners, gt_corners) if det.found else None
            sc = focus_score(det.warped) if det.found and det.warped is not None else 0.0
            acc_e2e = 0.0
            exact_e2e = 0
            tol_e2e = 0
            if size_ok and det.warped is not None:
                lg_e = read_letter_grid(det.warped, rows=10, cols=10, cell_px=64)
                acc_e2e = _best_letter_accuracy(lg_e.letter_rows, gt_rows)
                exact_e2e = search_with_orientation((lg_e,), words, tolerant=False).found_count
                tol_e2e = search_with_orientation((lg_e,), words, tolerant=True).found_count
            rows.append(
                {
                    "axis": axis,
                    "tilt_deg": deg,
                    "top_or_side_ratio": _round(ratio, 3),
                    "min_cell_span_px": _round(min_cell_span, 2),
                    "grid_found": bool(det.found),
                    "detected_rows": det.rows if det.found else 0,
                    "detected_cols": det.cols if det.found else 0,
                    "size_correct": size_ok,
                    "corner_err_mean_px": _round(ce, 3),
                    "focus_score": _round(sc, 3),
                    "reader_acc_direct": _round(acc_direct, 4),
                    "reader_acc_e2e": _round(acc_e2e, 4),
                    "exact_words_direct": exact_direct,
                    "exact_words_e2e": exact_e2e,
                    "tolerant_words_e2e": tol_e2e,
                    "total_words": len(words),
                }
            )
            if axis == "pitch" and deg in (0, 30, 45, 60, 74, 78):
                tiles.append(
                    _annotate_tile(
                        scene,
                        f"pitch={deg}deg det={'OK' if size_ok else 'NO'} acc={acc_e2e*100:.0f}%",
                        grid=det if det.found else None,
                        color=(120, 235, 120) if acc_e2e >= 0.95 else (70, 170, 255),
                    )
                )

    _write_csv(results_dir / "t4_tilt_sweep.csv", rows, TILT_FIELDS)
    _save_tile_grid(tiles, results_dir / "contact_t4_tilt.png", cols=3)

    def max_tilt(axis: str, min_acc: float) -> int | None:
        hits = [
            int(r["tilt_deg"])
            for r in rows
            if r["axis"] == axis and bool(r["size_correct"]) and float(r["reader_acc_e2e"]) >= min_acc
        ]
        return max(hits) if hits else None

    summary = {
        "pitch_max_deg_ge95": max_tilt("pitch", 0.95),
        "pitch_max_deg_ge90": max_tilt("pitch", 0.90),
        "yaw_max_deg_ge95": max_tilt("yaw", 0.95),
        "yaw_max_deg_ge90": max_tilt("yaw", 0.90),
    }
    return rows, summary


# --------------------------------------------------------------- 7. occlusion
def run_occlusion(
    assets: dict[str, Any], results_dir: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    page = assets["example_1"]
    outer = assets["example_1_outer"]
    inner = assets["example_1_inner"]
    bg = assets["background"]
    inner_corners = _bbox_corners(inner)
    gt_rows = assets["example_1_gt"]
    words = assets["example_1_words"]

    rows: list[dict[str, Any]] = []
    tiles: list[np.ndarray] = []

    configs = [
        ("hand_blob", "static", frac) for frac in (0.0, 0.10, 0.20, 0.25, 0.30, 0.40, 0.50)
    ] + [
        ("pen_bar", "static", frac) for frac in (0.10, 0.25, 0.35)
    ] + [
        ("hand_blob", "slow_pan", 0.25),
        ("pen_bar", "slow_pan", 0.25),
    ]

    for shape, motion, frac in configs:
        rng = np.random.default_rng(1200 + int(frac * 100))
        ctrl = TrackingController(RuntimeConfig(), words=words)
        # 8 clean frames to reach TRACK.
        for i in range(8):
            H0 = _planar_homography(
                page.shape[1], page.shape[0],
                grid_center_page=_grid_center(outer),
                grid_outer_span_page=float(outer[2]),
                target_grid_px=500.0,
            )
            f0 = _compose_scene(page, bg, H0, noise_sigma=2.5, rng=rng, shadow=True)
            ctrl.step(preprocess_frame(f0, index=i, detect_scale=0.5), i, timer=StageTimer())

        track_ok = 0
        in_track = 0
        false_replace = 0
        false_lost = 0
        reanchors = 0
        inliers_list: list[int] = []
        corner_errs: list[float] = []
        actual_fracs: list[float] = []
        sample_tile = None

        n_occ = 20
        for k in range(n_occ):
            i = 8 + k
            cx = 640.0 + (28.0 * math.sin(2.0 * math.pi * k / n_occ) if motion == "slow_pan" else 0.0)
            cy = 360.0 + (12.0 * math.sin(4.0 * math.pi * k / n_occ) if motion == "slow_pan" else 0.0)
            H = _planar_homography(
                page.shape[1], page.shape[0],
                center=(cx, cy),
                grid_center_page=_grid_center(outer),
                grid_outer_span_page=float(outer[2]),
                target_grid_px=500.0,
            )
            clean = _compose_scene(page, bg, H, noise_sigma=2.5, rng=rng, shadow=True)
            gt_corners = _project_points(H, inner_corners)
            occ_frame, af = _draw_occlusion(clean, gt_corners, shape=shape, target_frac=frac)
            actual_fracs.append(af)
            pkt = preprocess_frame(occ_frame, index=i, detect_scale=0.5)
            info = ctrl.step(pkt, i, timer=StageTimer())
            if info.tracking_ok:
                track_ok += 1
            if info.state == TrackerState.TRACK:
                in_track += 1
            if info.sheet_replaced:
                false_replace += 1
            if info.state == TrackerState.LOST:
                false_lost += 1
            if info.reanchored:
                reanchors += 1
            if info.inliers > 0:
                inliers_list.append(int(info.inliers))
            if pkt.grid is not None and pkt.grid.found:
                ce = _best_corner_error(pkt.grid.corners, gt_corners)
                if ce is not None:
                    corner_errs.append(ce)
            if k == 10 and (
                (motion == "static" and shape == "hand_blob" and frac in (0.10, 0.25, 0.40, 0.50))
                or (motion == "static" and shape == "pen_bar" and frac == 0.25)
                or (motion == "slow_pan" and shape == "hand_blob" and frac == 0.25)
            ):
                sample_tile = _annotate_tile(
                    occ_frame,
                    f"{shape} {motion} {af*100:.0f}% {info.state.value} inl={info.inliers}",
                    grid=pkt.grid,
                    info=info,
                    color=(120, 235, 120) if info.state == TrackerState.TRACK else (70, 170, 255),
                )
        if sample_tile is not None:
            tiles.append(sample_tile)

        acc_during = _best_letter_accuracy(
            ctrl.locked_letters.letter_rows if ctrl.locked_letters else None, gt_rows
        )
        # 10 clean frames after removing occlusion.
        for k in range(10):
            i = 28 + k
            H0 = _planar_homography(
                page.shape[1], page.shape[0],
                grid_center_page=_grid_center(outer),
                grid_outer_span_page=float(outer[2]),
                target_grid_px=500.0,
            )
            f0 = _compose_scene(page, bg, H0, noise_sigma=2.5, rng=rng, shadow=True)
            ctrl.step(preprocess_frame(f0, index=i, detect_scale=0.5), i, timer=StageTimer())
        acc_after = _best_letter_accuracy(
            ctrl.locked_letters.letter_rows if ctrl.locked_letters else None, gt_rows
        )

        rows.append(
            {
                "occ_shape": shape,
                "motion": motion,
                "target_occ_frac": frac,
                "actual_occ_frac": _round(float(np.mean(actual_fracs)), 3),
                "frames_occluded": n_occ,
                "track_ok_frames": track_ok,
                "track_ok_pct": _round(100.0 * track_ok / n_occ, 2),
                "stay_in_track_pct": _round(100.0 * in_track / n_occ, 2),
                "false_sheet_replaced": false_replace,
                "false_lost": false_lost,
                "reanchors": reanchors,
                "min_inliers": int(min(inliers_list)) if inliers_list else 0,
                "median_inliers": int(round(float(np.median(inliers_list)))) if inliers_list else 0,
                "corner_err_mean_px": _round(float(np.mean(corner_errs)) if corner_errs else None, 3),
                "corner_err_max_px": _round(float(np.max(corner_errs)) if corner_errs else None, 3),
                "locked_acc_during_occ": _round(acc_during, 4),
                "locked_acc_after": _round(acc_after, 4),
            }
        )

    _write_csv(results_dir / "t4_occlusion.csv", rows, OCCLUSION_FIELDS)
    _save_tile_grid(tiles, results_dir / "contact_t4_occlusion.png", cols=3)

    at_25 = [r for r in rows if abs(float(r["target_occ_frac"]) - 0.25) < 1e-6]
    summary = {
        "cases_at_25pct": len(at_25),
        "all_25pct_stay_in_track_100pct": all(float(r["stay_in_track_pct"]) == 100.0 for r in at_25),
        "min_track_ok_pct_at_25pct": min(float(r["track_ok_pct"]) for r in at_25),
        "max_corner_err_at_25pct_px": max(float(r["corner_err_mean_px"]) for r in at_25),
        "false_sheet_replaced_at_25pct": sum(int(r["false_sheet_replaced"]) for r in at_25),
    }
    return rows, summary


# --------------------------------------------------------------- 8. lighting
def _preprocess_with_mode(frame: np.ndarray, mode: str, index: int = 0):
    if mode == "adaptive_default":
        return preprocess_frame(frame, index=index, detect_scale=0.5, clahe=False)
    if mode == "adaptive_clahe":
        return preprocess_frame(frame, index=index, detect_scale=0.5, clahe=True)
    if mode == "bg_norm_adaptive":
        pkt = preprocess_frame(frame, index=index, detect_scale=0.5, clahe=False)
        norm_gray = _background_normalize(pkt.raw_gray, sigma=31.0)
        norm_bgr = cv2.cvtColor(norm_gray, cv2.COLOR_GRAY2BGR)
        norm_pkt = preprocess_frame(norm_bgr, index=index, detect_scale=0.5, clahe=False)
        return norm_pkt
    raise ValueError(f"Unknown lighting mode: {mode!r}")


def run_lighting(
    assets: dict[str, Any], results_dir: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    page = assets["example_1"]
    outer = assets["example_1_outer"]
    inner = assets["example_1_inner"]
    bg = assets["background"]
    gt_rows = assets["example_1_gt"]
    words = assets["example_1_words"]
    H0 = _planar_homography(
        page.shape[1], page.shape[0],
        grid_center_page=_grid_center(outer),
        grid_outer_span_page=float(outer[2]),
        target_grid_px=500.0,
    )
    base = _compose_scene(page, bg, H0, noise_sigma=4.0, rng=np.random.default_rng(1500), shadow=True)
    gt_corners = _project_points(H0, _bbox_corners(inner))

    conditions = (
        "even",
        "dim_0.35",
        "gradient_0.4_1.0",
        "shadow_half_0.45",
        "vignette_0.65",
        "mixed_warm",
        "harsh_shadow_0.25",
    )
    modes = ("adaptive_default", "adaptive_clahe", "bg_norm_adaptive")
    rows: list[dict[str, Any]] = []
    tiles: list[np.ndarray] = []

    for cond in conditions:
        img = _apply_lighting_condition(base, cond)
        for mode in modes:
            # Measure preprocessing time (median over 5 runs after 2 warmup; bg_norm is slow).
            for _ in range(2):
                _preprocess_with_mode(img, mode, 0)
            pre_times = []
            for _ in range(5):
                t0 = time.perf_counter()
                pkt = _preprocess_with_mode(img, mode, 0)
                pre_times.append((time.perf_counter() - t0) * 1000.0)
            pre_med = float(np.median(pre_times))

            det = detect_grid(pkt.gray, raw_gray=pkt.raw_gray, detect_input=pkt.detect_input, detect_scale=0.5)
            size_ok = bool(det.found and det.rows == 10 and det.cols == 10)
            ce = _best_corner_error(det.corners, gt_corners) if det.found else None
            sc = focus_score(det.warped) if det.found and det.warped is not None else 0.0
            acc = 0.0
            found_ex = 0
            if size_ok and det.warped is not None:
                lg = read_letter_grid(det.warped, rows=10, cols=10, cell_px=64)
                acc = _best_letter_accuracy(lg.letter_rows, gt_rows)
                found_ex = search_with_orientation((lg,), words, tolerant=False).found_count

            # 15-frame illumination drift test: lock on even, then ramp into `cond`.
            ctrl = TrackingController(RuntimeConfig(), words=words)
            for i in range(6):
                ctrl.step(_preprocess_with_mode(base, mode, i), i, timer=StageTimer())
            track_ok = 0
            in_track = 0
            for k in range(15):
                alpha = (k + 1) / 15.0
                blended = np.clip(
                    np.rint(base.astype(np.float32) * (1.0 - alpha) + img.astype(np.float32) * alpha),
                    0, 255,
                ).astype(np.uint8)
                info = ctrl.step(_preprocess_with_mode(blended, mode, 6 + k), 6 + k, timer=StageTimer())
                if info.tracking_ok:
                    track_ok += 1
                if info.state == TrackerState.TRACK:
                    in_track += 1

            rows.append(
                {
                    "condition": cond,
                    "mode": mode,
                    "grid_found": bool(det.found),
                    "size_correct": size_ok,
                    "corner_err_mean_px": _round(ce, 3),
                    "focus_score": _round(sc, 3),
                    "reader_acc_e2e": _round(acc, 4),
                    "exact_words_found": found_ex,
                    "total_words": len(words),
                    "track_ok_pct_15f": _round(100.0 * track_ok / 15.0, 2),
                    "stay_in_track_pct_15f": _round(100.0 * in_track / 15.0, 2),
                    "preprocess_ms_median": _round(pre_med, 2),
                }
            )
            if mode == "adaptive_default" and cond in ("even", "dim_0.35", "shadow_half_0.45", "vignette_0.65", "mixed_warm", "harsh_shadow_0.25"):
                tiles.append(
                    _annotate_tile(
                        img,
                        f"{cond} acc={acc*100:.0f}% trk={100.0*in_track/15.0:.0f}%",
                        grid=det if det.found else None,
                        color=(120, 235, 120) if (size_ok and acc >= 0.95) else (70, 170, 255),
                    )
                )

    _write_csv(results_dir / "t4_lighting.csv", rows, LIGHTING_FIELDS)
    _save_tile_grid(tiles, results_dir / "contact_t4_lighting.png", cols=3)

    by_mode: dict[str, dict[str, Any]] = {}
    for mode in modes:
        sub = [r for r in rows if r["mode"] == mode]
        by_mode[mode] = {
            "size_correct": sum(bool(r["size_correct"]) for r in sub),
            "conditions": len(sub),
            "mean_reader_acc": round(float(np.mean([float(r["reader_acc_e2e"]) for r in sub])), 4),
            "mean_track_ok_pct": round(float(np.mean([float(r["track_ok_pct_15f"]) for r in sub])), 2),
            "mean_preprocess_ms": round(float(np.mean([float(r["preprocess_ms_median"]) for r in sub])), 2),
        }
    return rows, by_mode


# ------------------------------------------------------------ 9. performance
def _bench_loop_memory(
    frames: Sequence[np.ndarray],
    words: Sequence[str],
    *,
    warmup: int = 10,
    timed: int = 120,
    label: str,
) -> dict[str, Any]:
    cfg = RuntimeConfig()
    ctrl = TrackingController(cfg, words=words)
    recorder = TimingRecorder(window=timed)
    n_src = len(frames)

    for i in range(warmup + timed):
        raw = frames[i % n_src]
        timer = StageTimer()
        with timer.stage("preprocess"):
            pkt = preprocess_frame(raw, index=i, detect_scale=cfg.downscale)
        ctrl.step(pkt, i, timer=timer)
        info = HudInfo(
            fps_instant=None,
            fps_median=None,
            frame_ms=None,
            stage_ms={},
            source_label=label,
            filter_label=f"{cfg.filter_name}(k{cfg.ksize})",
            threshold_label=f"{cfg.threshold_mode}(b{cfg.block_size},c{cfg.adaptive_c:g})",
            state_label=f"T4 {ctrl.state.value}",
        )
        with timer.stage("hud"):
            render_hud(raw, info)
        if i >= warmup:
            recorder.add(timer.snapshot())

    summary = recorder.overall_summary()
    return {
        "label": label,
        "warmup_frames": warmup,
        "timed_frames": timed,
        "full_detections_total": ctrl.full_detection_count,
        "full_detection_pct_total": round(100.0 * ctrl.full_detection_count / (warmup + timed), 2),
        "search_runs_total": ctrl.search_run_count,
        "reads_total": ctrl.read_count,
        "verifies_total": ctrl.verify_count,
        "processing_ms": summary.processing_ms.to_dict(),
        "frame_ms": summary.frame_ms.to_dict(),
        "fps": summary.fps.to_dict(),
        "stages_ms": {k: v.to_dict() for k, v in summary.stages_ms.items()},
        "meets_15fps_median": summary.fps.median >= TARGET_MIN_FPS,
    }


def run_performance(
    assets: dict[str, Any], snapshots_dir: Path, results_dir: Path
) -> dict[str, Any]:
    snap1 = cv2.imread(str(snapshots_dir / "snap_01_frontal_even_near.png"), cv2.IMREAD_COLOR)
    assert snap1 is not None
    pkt1 = preprocess_frame(snap1, index=0, detect_scale=0.5)
    det1 = detect_grid(pkt1.gray, raw_gray=pkt1.raw_gray, detect_input=pkt1.detect_input, detect_scale=0.5)
    assert det1.found and det1.corners is not None and det1.warped is not None

    # Micro-benchmarks.
    def _pair_dict(pair: tuple[float, float]) -> dict[str, float]:
        return {"median": round(float(pair[0]), 4), "p95": round(float(pair[1]), 4)}

    pose = PoseTracker()
    pts = pose.detect_features(pkt1.gray, det1.corners)
    track_stats = _pair_dict(_benchmark_ms(lambda: pose.track(pkt1.gray, pkt1.gray, pts, det1.corners), warmup=10, timed_runs=100))
    blur_stats = _pair_dict(_benchmark_ms(lambda: focus_score(det1.warped), warmup=10, timed_runs=100))
    native_blur_stats = _pair_dict(_benchmark_ms(
        lambda: grid_focus_score(
            pkt1.raw_gray,
            det1.corners,
            rows=det1.rows,
            cols=det1.cols,
            max_cell_px=det1.cell_px,
        ),
        warmup=10,
        timed_runs=100,
    ))
    warp_stats = _pair_dict(_benchmark_ms(
        lambda: grid_from_corners(pkt1.raw_gray, det1.corners, rows=10, cols=10, cell_px=64, order=False),
        warmup=10,
        timed_runs=100,
    ))
    read1_stats = _pair_dict(_benchmark_ms(
        lambda: read_letter_grid(det1.warped, rows=10, cols=10, cell_px=64, rotation_deg=0),
        warmup=10,
        timed_runs=60,
    ))

    # Full-loop steady-state static benchmark (in-memory, isolates algorithm cost).
    static_bench = _bench_loop_memory([snap1], assets["example_1_words"], warmup=10, timed=120, label="static_1280x720")

    # Moving smooth-pan benchmark (120 frames, closed loop back to center).
    pan_frames = [
        img for img, _gt in _render_motion_sequence(assets, "pan_smooth", n_frames=130)
    ]
    motion_bench = _bench_loop_memory(pan_frames, assets["example_1_words"], warmup=10, timed=120, label="pan_smooth_1280x720")

    # Full LiveLoop on disk folder (single static snapshot repeated via loop=True).
    single_dir = results_dir / "_tmp_static_bench"
    single_dir.mkdir(parents=True, exist_ok=True)
    try:
        cv2.imwrite(str(single_dir / "00.png"), snap1)
        cfg = RuntimeConfig(
            source=str(single_dir),
            words_path=str(DEFAULT_WORDS_FILE),
            no_display=True,
            loop=True,
            max_frames=130,
        )
        loop = LiveLoop(cfg)
        loop.run()
        # Discard first 10 frames for warmup-comparable numbers.
        all_frames = loop.recorder._all[10:]
        rec = TimingRecorder(window=120)
        for item in all_frames:
            rec.add(item)
        s = rec.overall_summary()
        liveloop_bench = {
            "label": "liveloop_static_folder_1280x720",
            "frames_timed": s.frames,
            "full_detections_total": loop.tracking.full_detection_count,
            "full_detection_pct_total": round(100.0 * loop.tracking.full_detection_count / 130.0, 2),
            "processing_ms": s.processing_ms.to_dict(),
            "frame_ms": s.frame_ms.to_dict(),
            "fps": s.fps.to_dict(),
            "stages_ms": {k: v.to_dict() for k, v in s.stages_ms.items()},
            "meets_15fps_median": s.fps.median >= TARGET_MIN_FPS,
        }
    finally:
        for p in single_dir.glob("*"):
            p.unlink(missing_ok=True)
        single_dir.rmdir()

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": environment_info(),
        "resolution": [1280, 720],
        "config": asdict(RuntimeConfig()),
        "target_min_fps": TARGET_MIN_FPS,
        "micro_ms": {
            "pose_track_klt_ransac": track_stats,
            "grid_from_corners_warp": warp_stats,
            "focus_score": blur_stats,
            "grid_focus_score_native_probe": native_blur_stats,
            "read_single_orientation_10x10": read1_stats,
        },
        "static_in_memory": static_bench,
        "pan_smooth_in_memory": motion_bench,
        "liveloop_static_folder": liveloop_bench,
        "caveat": (
            "Benchmarks are headless 1280x720 (no live webcam wait, no cv2.imshow); "
            "live webcam FPS is bounded by camera exposure and GUI overhead."
        ),
    }
    write_json(results_dir / "t4_performance.json", payload)
    return payload


# ----------------------------------------------------------------------- main
def build_summary(
    *,
    static_sum: Mapping[str, Any] | None,
    motion_sum: Mapping[str, Any] | None,
    blur_sum: Mapping[str, Any] | None,
    swap_sum: Mapping[str, Any] | None,
    cell_sum: Mapping[str, Any] | None,
    tilt_sum: Mapping[str, Any] | None,
    occ_sum: Mapping[str, Any] | None,
    light_sum: Mapping[str, Any] | None,
    perf: Mapping[str, Any] | None,
) -> dict[str, Any]:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": environment_info(),
        "config": {
            "vote_frames": DEFAULT_VOTE_FRAMES,
            "redetect_interval": DEFAULT_REDETECT_INTERVAL,
            "blur_threshold": DEFAULT_BLUR_THRESHOLD,
            "stable_motion_px": DEFAULT_STABLE_MOTION_PX,
            "verify_every": DEFAULT_VERIFY_EVERY,
            "grid_cell_px": DEFAULT_GRID_CELL_PX,
            "state_sequence": [s.value for s in STATE_SEQUENCE],
        },
        "static": static_sum,
        "motion": motion_sum,
        "blur_voting": blur_sum,
        "sheet_swap": swap_sum,
        "cell_size": cell_sum,
        "tilt": tilt_sum,
        "occlusion": occ_sum,
        "lighting": light_sum,
        "performance": perf,
        "honest_notes": [
            "Real camera snapshots/video remain 0/10; Set B scenes are synthetic fallbacks (source_kind='synthetic_scene').",
            "Motion, cell-size, tilt, occlusion, lighting and sheet-swap evaluations are deterministic synthetic sequences at 1280x720.",
            "Benchmarks are headless (no webcam wait or imshow overhead).",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run T4 tracking and robustness experiments.")
    parser.add_argument("--all", action="store_true", help="Run every T4 experiment.")
    parser.add_argument("--static", action="store_true")
    parser.add_argument("--motion", action="store_true")
    parser.add_argument("--blur", action="store_true")
    parser.add_argument("--swap", action="store_true")
    parser.add_argument("--cell-size", action="store_true")
    parser.add_argument("--tilt", action="store_true")
    parser.add_argument("--occlusion", action="store_true")
    parser.add_argument("--lighting", action="store_true")
    parser.add_argument("--performance", action="store_true")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--testdata-dir", type=Path, default=DEFAULT_TESTDATA_DIR)
    parser.add_argument("--snapshots-dir", type=Path, default=DEFAULT_SNAPSHOTS_DIR)
    parser.add_argument("--examples-dir", type=Path, default=DEFAULT_EXAMPLES_DIR)
    args = parser.parse_args(argv)

    run_all = args.all or not any(
        (
            args.static,
            args.motion,
            args.blur,
            args.swap,
            args.cell_size,
            args.tilt,
            args.occlusion,
            args.lighting,
            args.performance,
        )
    )
    args.results_dir.mkdir(parents=True, exist_ok=True)
    assets = _load_assets(args.testdata_dir, args.snapshots_dir, args.examples_dir)

    static_sum = motion_sum = blur_sum = swap_sum = None
    cell_sum = tilt_sum = occ_sum = light_sum = perf = None

    if run_all or args.static:
        print("[t4] static sequences ...")
        _r, static_sum = run_static_sequences(assets, args.snapshots_dir, args.results_dir)
        print("  ", static_sum)
    if run_all or args.motion:
        print("[t4] motion sequences ...")
        _r, motion_sum = run_motion_sequences(assets, args.results_dir)
        print("  ", motion_sum)
    if run_all or args.blur:
        print("[t4] blur gate & voting ...")
        _r, blur_sum = run_blur_and_voting(assets, args.snapshots_dir, args.results_dir)
        print("  ", blur_sum)
    if run_all or args.swap:
        print("[t4] sheet swap ...")
        _r, swap_sum = run_sheet_swap(assets, args.results_dir)
        print("  ", swap_sum)
    if run_all or args.cell_size:
        print("[t4] cell size sweep ...")
        _r, cell_sum = run_cell_size_sweep(assets, args.results_dir)
        print("  ", cell_sum)
    if run_all or args.tilt:
        print("[t4] tilt sweep ...")
        _r, tilt_sum = run_tilt_sweep(assets, args.results_dir)
        print("  ", tilt_sum)
    if run_all or args.occlusion:
        print("[t4] occlusion ...")
        _r, occ_sum = run_occlusion(assets, args.results_dir)
        print("  ", occ_sum)
    if run_all or args.lighting:
        print("[t4] lighting ...")
        _r, light_sum = run_lighting(assets, args.results_dir)
        print("  ", light_sum)
    if run_all or args.performance:
        print("[t4] performance ...")
        perf = run_performance(assets, args.snapshots_dir, args.results_dir)
        print(
            "   static proc:", round(perf["static_in_memory"]["processing_ms"]["median"], 2),
            "ms / FPS:", round(perf["static_in_memory"]["fps"]["median"], 1),
            "| pan proc:", round(perf["pan_smooth_in_memory"]["processing_ms"]["median"], 2),
            "ms / FPS:", round(perf["pan_smooth_in_memory"]["fps"]["median"], 1),
        )

    existing_summary: dict[str, Any] = {}
    summary_path = args.results_dir / "t4_summary.json"
    if not run_all and summary_path.is_file():
        existing_summary = json.loads(summary_path.read_text(encoding="utf-8"))

    summary = build_summary(
        static_sum=static_sum if static_sum is not None else existing_summary.get("static"),
        motion_sum=motion_sum if motion_sum is not None else existing_summary.get("motion"),
        blur_sum=blur_sum if blur_sum is not None else existing_summary.get("blur_voting"),
        swap_sum=swap_sum if swap_sum is not None else existing_summary.get("sheet_swap"),
        cell_sum=cell_sum if cell_sum is not None else existing_summary.get("cell_size"),
        tilt_sum=tilt_sum if tilt_sum is not None else existing_summary.get("tilt"),
        occ_sum=occ_sum if occ_sum is not None else existing_summary.get("occlusion"),
        light_sum=light_sum if light_sum is not None else existing_summary.get("lighting"),
        perf=perf if perf is not None else existing_summary.get("performance"),
    )
    write_json(summary_path, summary)
    print(f"[t4] wrote summary to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
