"""Run T5 experiments: AR projection accuracy, pose smoothing, occlusion masking, caching and full-stack speed.

Writes to ``data/results/``:

* ``t5_projection.csv``      — Set B snapshots, synth 12x12, example_2, mirror mode reproj errors
* ``t5_smoothing.csv``       — raw vs smoothed EMA jitter, lag and jump-snap comparison
* ``t5_occlusion.csv``       — IoU / precision / recall vs GT masks + false-positive rate across lighting
* ``t5_performance.json``    — headless 1280x720 micro + full T1-T5 end-to-end benchmarks
* ``t5_summary.json``        — aggregated metrics + honest caveats
* ``contact_t5_ar.png``      — 6-panel AR showcase (incl. bottom status bar, tilt, rot90, doubt, mirror)
* ``contact_t5_occlusion.png`` — side-by-side unmasked vs masked on hand/pen/shadow
* ``t5_ar_example_1.png`` / ``t5_ar_example_2.png`` / ``t5_ar_doubt_demo.png``

Usage::

    python experiments/run_t5_experiments.py --all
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
    DEFAULT_OCCLUSION_MASK,
    DEFAULT_SMOOTH_ALPHA,
    DEFAULT_SMOOTH_POSE,
    RuntimeConfig,
)
from ar_wordsearch.grid import detect_grid, grid_from_corners  # noqa: E402
from ar_wordsearch.hud import HudInfo, render_hud  # noqa: E402
from ar_wordsearch.overlay import (  # noqa: E402
    MISSING_COLOR_BGR,
    ARProjector,
    OcclusionMasker,
    PoseSmoother,
    build_overlay_canvas,
    corner_reprojection_error,
    word_color,
)
from ar_wordsearch.pipeline import LiveLoop  # noqa: E402
from ar_wordsearch.preprocess import preprocess_frame  # noqa: E402
from ar_wordsearch.reader import read_all_orientations  # noqa: E402
from ar_wordsearch.search import SearchResult, WordLocation, search_with_orientation  # noqa: E402
from ar_wordsearch.timing import StageTimer, TimingRecorder, environment_info, write_json  # noqa: E402
from ar_wordsearch.tracking import TrackerState, TrackingController, TrackingInfo  # noqa: E402
from experiments.run_t1_experiments import _benchmark_ms, _write_csv  # noqa: E402
from experiments.run_t2_experiments import _fit_tile, _load_scene_entries  # noqa: E402
from experiments.run_t4_experiments import (  # noqa: E402
    _apply_lighting_condition,
    _bbox_corners,
    _compose_scene,
    _grid_center,
    _load_assets,
    _planar_homography,
    _project_points,
    _render_motion_sequence,
    _save_tile_grid,
)

DEFAULT_TESTDATA_DIR = REPO_ROOT / "data" / "testdata"
DEFAULT_SNAPSHOTS_DIR = REPO_ROOT / "data" / "snapshots" / "live"
DEFAULT_EXAMPLES_DIR = REPO_ROOT / "Examples"
DEFAULT_RESULTS_DIR = REPO_ROOT / "data" / "results"
DEFAULT_WORDS_FILE = DEFAULT_EXAMPLES_DIR / "words.txt"

TARGET_MIN_FPS = 15.0

PROJ_FIELDS = [
    "case",
    "source_kind",
    "mirror",
    "grid_found",
    "rows",
    "cols",
    "words_found",
    "doubt_words",
    "total_words",
    "projected",
    "round_trip_reproj_px",
    "gt_corner_reproj_err_px",
    "occluded_fraction",
]

SMOOTH_FIELDS = [
    "scenario",
    "enabled",
    "min_alpha",
    "frames",
    "jitter_mean_px",
    "jitter_reduction_pct",
    "mean_lag_px",
    "max_lag_px",
    "jump_snap_err_px",
]

OCC_FIELDS = [
    "case",
    "kind",
    "gt_occ_frac",
    "pred_occ_frac",
    "precision",
    "recall",
    "iou",
    "false_pos_rate",
]


def _word_statuses(search: SearchResult | None, word_colors: Mapping[str, tuple[int, int, int]]):
    if search is None:
        return ()
    chips = []
    for idx, item in enumerate(search.words):
        if item.found and item.doubt:
            chips.append((f"{item.word}?", word_colors.get(item.word, word_color(idx, doubt=True)), "doubt"))
        elif item.found:
            chips.append((item.word, word_colors.get(item.word, word_color(idx)), "found"))
        else:
            chips.append((item.word, MISSING_COLOR_BGR, "missing"))
    return tuple(chips)


def _render_showcase_frame(
    frame_bgr: np.ndarray,
    det,
    search: SearchResult,
    *,
    state_label: str,
    fps_median: float = 24.0,
    projector: ARProjector | None = None,
) -> tuple[np.ndarray, Any]:
    proj = projector if projector is not None else ARProjector(RuntimeConfig())
    res = proj.project(frame_bgr, det, search, TrackingInfo(state=TrackerState.TRACK))
    info = HudInfo(
        fps_instant=fps_median,
        fps_median=fps_median,
        frame_ms=1000.0 / max(fps_median, 1.0),
        source_label="T5 demo",
        filter_label="median(k5)",
        threshold_label="adaptive(b51,c10)",
        state_label=state_label,
        word_statuses=_word_statuses(search, res.word_colors),
        bar_state_label="TRACK",
    )
    return render_hud(res.frame, info), res


def _draw_gt_occlusion(
    frame: np.ndarray,
    gt_corners: np.ndarray,
    case: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(occluded_bgr, gt_occ_mask_u8_in_image_space)``."""
    h, w = frame.shape[:2]
    occ = np.zeros((h, w), dtype=np.uint8)
    x0, y0 = gt_corners.min(axis=0)
    x1, y1 = gt_corners.max(axis=0)
    gw, gh = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    out = frame.copy()

    if case in ("hand_blob_25", "hand_blob_40"):
        scale = 0.56 if case == "hand_blob_25" else 0.72
        rx = int(round(gw * 0.52 * scale))
        ry = int(round(gh * 0.42 * scale))
        hx = int(round(x1 - rx * 0.35))
        hy = int(round(y1 - ry * 0.35))
        cv2.ellipse(occ, (hx, hy), (rx, ry), -25.0, 0.0, 360.0, 255, -1)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        base = np.array([128.0, 162.0, 206.0], dtype=np.float32)
        shading = 0.88 + 0.16 * np.sin((xx + yy) * 0.015)
        patch = np.clip(base[None, None, :] * shading[:, :, None], 0, 255).astype(np.uint8)
        m = occ > 0
        out[m] = patch[m]
    elif case in ("pen_bar_stripe_25", "pen_bar_matte_25"):
        p1 = (int(round(x0 - gw * 0.04)), int(round(cy + gh * 0.16)))
        p2 = (int(round(x1 + gw * 0.04)), int(round(cy - gh * 0.16)))
        cv2.line(occ, p1, p2, 255, thickness=int(round(gh * 0.25)))
        m = occ > 0
        out[m] = (34, 32, 30)
        if case == "pen_bar_stripe_25":
            cv2.line(out, p1, p2, (112, 104, 96), thickness=8)
    elif case == "colored_marker_20":
        p1 = (int(round(x0 + gw * 0.18)), int(round(y0 - gh * 0.03)))
        p2 = (int(round(x0 + gw * 0.38)), int(round(y1 + gh * 0.03)))
        cv2.line(occ, p1, p2, 255, thickness=int(round(gw * 0.20)))
        m = occ > 0
        out[m] = (185, 95, 35)
    else:
        raise ValueError(f"Unknown occlusion case: {case!r}")
    return out, occ


# --------------------------------------------------------------- 1. projection
def run_projection(
    assets: dict[str, Any], snapshots_dir: Path, examples_dir: Path, results_dir: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    tiles: list[np.ndarray] = []
    entries = _load_scene_entries(snapshots_dir)

    for entry in entries:
        cond = entry["condition"]
        img = cv2.imread(str(snapshots_dir / entry["file"]), cv2.IMREAD_COLOR)
        pkt = preprocess_frame(img, index=0, detect_scale=0.5)
        det = detect_grid(pkt.gray, raw_gray=pkt.raw_gray, detect_input=pkt.detect_input, detect_scale=0.5)
        h_page = np.asarray(entry["scene"]["homography_page_to_scene"], dtype=np.float64)
        gt_corners = _project_points(h_page, _bbox_corners(assets["example_1_inner"]))
        sr = None
        res = None
        if det.found and det.warped is not None:
            grids = read_all_orientations(det.warped, rows=det.rows, cols=det.cols, cell_px=det.cell_px)
            sr = search_with_orientation(grids, assets["example_1_words"], tolerant=True)
            proj = ARProjector(RuntimeConfig(smooth_pose=False))
            res = proj.project(img, det, sr, TrackingInfo(state=TrackerState.TRACK))
        gt_err = (
            corner_reprojection_error(res.smoothed_corners, gt_corners)
            if (res is not None and res.smoothed_corners is not None)
            else None
        )
        rows.append(
            {
                "case": cond,
                "source_kind": entry["source_kind"],
                "mirror": False,
                "grid_found": bool(det.found),
                "rows": det.rows if det.found else 0,
                "cols": det.cols if det.found else 0,
                "words_found": sr.found_count if sr else 0,
                "doubt_words": sr.doubtful_count if sr else 0,
                "total_words": len(assets["example_1_words"]),
                "projected": bool(res.projected) if res else False,
                "round_trip_reproj_px": round(res.corner_reproj_error_px, 6) if (res and res.corner_reproj_error_px is not None) else "",
                "gt_corner_reproj_err_px": round(gt_err, 4) if gt_err is not None else "",
                "occluded_fraction": round(res.occluded_fraction, 4) if res else 0.0,
            }
        )
        if cond in ("frontal_even_near", "rotated_90", "perspective_tilt_35", "side_light_half_shadow") and sr is not None:
            shown, _ = _render_showcase_frame(img, det, sr, state_label=f"T5 TRACK {det.rows}x{det.cols} {sr.found_count}/{sr.total_words}w")
            tiles.append(_fit_tile(shown, (426, 240)))
            if cond == "perspective_tilt_35":
                cv2.imwrite(str(results_dir / "t5_ar_snap_06_tilt.png"), shown)

    # Mirror check: simulate a mirrored webcam feed (horizontally flipped raw)
    # and apply the --mirror un-flip just like VideoSource(mirror=True).
    for cond in ("frontal_even_near", "perspective_tilt_35"):
        entry = next(e for e in entries if e["condition"] == cond)
        upright = cv2.imread(str(snapshots_dir / entry["file"]), cv2.IMREAD_COLOR)
        simulated_webcam_raw = cv2.flip(upright, 1)
        unmirrored = cv2.flip(simulated_webcam_raw, 1)
        h_page = np.asarray(entry["scene"]["homography_page_to_scene"], dtype=np.float64)
        gt_mir = _project_points(h_page, _bbox_corners(assets["example_1_inner"]))
        pkt = preprocess_frame(unmirrored, index=0, detect_scale=0.5)
        det = detect_grid(pkt.gray, raw_gray=pkt.raw_gray, detect_input=pkt.detect_input, detect_scale=0.5)
        grids = read_all_orientations(det.warped, rows=det.rows, cols=det.cols, cell_px=det.cell_px)
        sr = search_with_orientation(grids, assets["example_1_words"], tolerant=True)
        proj = ARProjector(RuntimeConfig(smooth_pose=False))
        res = proj.project(unmirrored, det, sr, TrackingInfo(state=TrackerState.TRACK))
        gt_err = corner_reprojection_error(res.smoothed_corners, gt_mir) if res.smoothed_corners is not None else None
        rows.append(
            {
                "case": f"{cond}_mirror",
                "source_kind": entry["source_kind"],
                "mirror": True,
                "grid_found": bool(det.found),
                "rows": det.rows,
                "cols": det.cols,
                "words_found": sr.found_count,
                "doubt_words": sr.doubtful_count,
                "total_words": len(assets["example_1_words"]),
                "projected": bool(res.projected),
                "round_trip_reproj_px": round(res.corner_reproj_error_px, 6) if res.corner_reproj_error_px is not None else "",
                "gt_corner_reproj_err_px": round(gt_err, 4) if gt_err is not None else "",
                "occluded_fraction": round(res.occluded_fraction, 4),
            }
        )
        if cond == "perspective_tilt_35":
            shown, _ = _render_showcase_frame(unmirrored, det, sr, state_label=f"T5 --mirror {det.rows}x{det.cols} {sr.found_count}/{sr.total_words}w")
            cv2.imwrite(str(results_dir / "t5_ar_mirror_check.png"), shown)
            tiles.append(_fit_tile(shown, (426, 240)))

    # Provided example_1 & example_2 qualitative overlays.
    for fname, out_name, kind in (
        ("example_1.png", "t5_ar_example_1.png", "provided_example"),
        ("example_2.jpg", "t5_ar_example_2.png", "provided_photo_no_gt"),
    ):
        img = cv2.imread(str(examples_dir / fname), cv2.IMREAD_COLOR)
        pkt = preprocess_frame(img, index=0, detect_scale=0.5)
        det = detect_grid(pkt.gray, raw_gray=pkt.raw_gray, detect_input=pkt.detect_input, detect_scale=0.5)
        grids = read_all_orientations(det.warped, rows=det.rows, cols=det.cols, cell_px=det.cell_px)
        sr = search_with_orientation(grids, assets["example_1_words"], tolerant=True)
        shown, res = _render_showcase_frame(img, det, sr, state_label=f"T5 TRACK {det.rows}x{det.cols} {sr.found_count}/{sr.total_words}w")
        cv2.imwrite(str(results_dir / out_name), shown)
        rows.append(
            {
                "case": Path(fname).stem,
                "source_kind": kind,
                "mirror": False,
                "grid_found": bool(det.found),
                "rows": det.rows,
                "cols": det.cols,
                "words_found": sr.found_count,
                "doubt_words": sr.doubtful_count,
                "total_words": len(assets["example_1_words"]),
                "projected": bool(res.projected),
                "round_trip_reproj_px": round(res.corner_reproj_error_px, 6) if res.corner_reproj_error_px is not None else "",
                "gt_corner_reproj_err_px": "",
                "occluded_fraction": round(res.occluded_fraction, 4),
            }
        )
        if fname == "example_2.jpg":
            tiles.append(_fit_tile(shown, (426, 240)))

    # Doubt rendering demo (explicitly simulated doubt=True on one word to verify dashed amber line + status chip).
    snap1 = cv2.imread(str(snapshots_dir / "snap_01_frontal_even_near.png"), cv2.IMREAD_COLOR)
    p1 = preprocess_frame(snap1, index=0, detect_scale=0.5)
    d1 = detect_grid(p1.gray, raw_gray=p1.raw_gray, detect_input=p1.detect_input, detect_scale=0.5)
    g1 = read_all_orientations(d1.warped, rows=d1.rows, cols=d1.cols, cell_px=d1.cell_px)
    sr1 = search_with_orientation(g1, assets["example_1_words"], tolerant=True)
    sim_words = tuple(
        WordLocation(word=w.word, found=w.found, start=w.start, direction=w.direction, cells=w.cells, doubt=True)
        if w.word == "CAMERA" else w
        for w in sr1.words
    )
    sr_doubt = SearchResult(words=sim_words, orientation_deg=sr1.orientation_deg, tolerant_enabled=True)
    doubt_frame, _ = _render_showcase_frame(snap1, d1, sr_doubt, state_label="T5 TRACK 10x10 8/9w (1 doubt)")
    cv2.imwrite(str(results_dir / "t5_ar_doubt_demo.png"), doubt_frame)

    _write_csv(results_dir / "t5_projection.csv", rows, PROJ_FIELDS)
    _save_tile_grid(tiles, results_dir / "contact_t5_ar.png", cols=3)

    gt_errs = [float(r["gt_corner_reproj_err_px"]) for r in rows if r["gt_corner_reproj_err_px"] != ""]
    rt_errs = [float(r["round_trip_reproj_px"]) for r in rows if r["round_trip_reproj_px"] != ""]
    # Exclude motion_blur when checking readable scenes.
    readable = [r for r in rows if r["case"] != "motion_blur"]
    summary = {
        "cases": len(rows),
        "projected_readable": sum(bool(r["projected"]) for r in readable),
        "readable_total": len(readable),
        "round_trip_max_px": round(max(rt_errs), 6) if rt_errs else None,
        "gt_reproj_mean_px": round(float(np.mean(gt_errs)), 4) if gt_errs else None,
        "gt_reproj_max_px": round(max(gt_errs), 4) if gt_errs else None,
        "mirror_gt_reproj_px": [
            round(float(r["gt_corner_reproj_err_px"]), 4) for r in rows if r["mirror"]
        ],
    }
    return rows, summary


# --------------------------------------------------------------- 2. smoothing
def run_smoothing(results_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base = np.array([[360.0, 90.0], [920.0, 90.0], [920.0, 630.0], [360.0, 630.0]], dtype=np.float64)
    rng = np.random.default_rng(42)
    static_seq = [base + rng.normal(0.0, 1.2, size=(4, 2)) for _ in range(60)]
    pan_seq = [
        base + np.array([85.0 * math.sin(2.0 * math.pi * i / 60.0), 40.0 * math.sin(4.0 * math.pi * i / 60.0)])
        for i in range(60)
    ]
    jump_seq = [base.copy() for _ in range(15)] + [base + np.array([120.0, 35.0]) for _ in range(15)]

    rows: list[dict[str, Any]] = []
    raw_jit = float(np.mean([np.linalg.norm(static_seq[i] - static_seq[i - 1], axis=1).mean() for i in range(1, 60)]))

    for scenario, seq in (("static_jitter", static_seq), ("pan_smooth", pan_seq), ("fast_jump", jump_seq)):
        for label, enabled, alpha in (
            (False, False, 1.0),
            (True, True, 0.20),
            (True, True, DEFAULT_SMOOTH_ALPHA),
            (True, True, 0.50),
            (True, True, 0.70),
        ):
            sm = PoseSmoother(min_alpha=alpha, max_alpha=max(alpha, 0.90), enabled=enabled)
            outs = [sm.update(c, 10, 10) for c in seq]
            jit = float(np.mean([np.linalg.norm(outs[i] - outs[i - 1], axis=1).mean() for i in range(1, len(outs))]))
            lags = [float(np.linalg.norm(outs[i] - seq[i], axis=1).mean()) for i in range(len(outs))]
            red = 100.0 * (1.0 - jit / max(raw_jit, 1e-9)) if scenario == "static_jitter" else 0.0
            snap_err = float(np.linalg.norm(outs[15] - seq[15], axis=1).mean()) if scenario == "fast_jump" else 0.0
            rows.append(
                {
                    "scenario": scenario,
                    "enabled": enabled,
                    "min_alpha": alpha,
                    "frames": len(seq),
                    "jitter_mean_px": round(jit, 4),
                    "jitter_reduction_pct": round(red, 2),
                    "mean_lag_px": round(float(np.mean(lags)), 4),
                    "max_lag_px": round(max(lags), 4),
                    "jump_snap_err_px": round(snap_err, 6),
                }
            )
    _write_csv(results_dir / "t5_smoothing.csv", rows, SMOOTH_FIELDS)
    def_row = next(r for r in rows if r["scenario"] == "static_jitter" and r["enabled"] and abs(float(r["min_alpha"]) - DEFAULT_SMOOTH_ALPHA) < 1e-6)
    pan_row = next(r for r in rows if r["scenario"] == "pan_smooth" and r["enabled"] and abs(float(r["min_alpha"]) - DEFAULT_SMOOTH_ALPHA) < 1e-6)
    jmp_row = next(r for r in rows if r["scenario"] == "fast_jump" and r["enabled"] and abs(float(r["min_alpha"]) - DEFAULT_SMOOTH_ALPHA) < 1e-6)
    return rows, {
        "default_min_alpha": DEFAULT_SMOOTH_ALPHA,
        "static_jitter_reduction_pct": def_row["jitter_reduction_pct"],
        "pan_mean_lag_px": pan_row["mean_lag_px"],
        "fast_jump_snap_err_px": jmp_row["jump_snap_err_px"],
    }


# --------------------------------------------------------------- 3. occlusion
def run_occlusion(
    assets: dict[str, Any], results_dir: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    page = assets["example_1"]
    outer = assets["example_1_outer"]
    inner = assets["example_1_inner"]
    bg = assets["background"]
    H0 = _planar_homography(
        page.shape[1], page.shape[0],
        grid_center_page=_grid_center(outer),
        grid_outer_span_page=float(outer[2]),
        target_grid_px=520.0,
    )
    clean = _compose_scene(page, bg, H0, noise_sigma=3.0, rng=np.random.default_rng(77), shadow=True)
    gt_corners = _project_points(H0, _bbox_corners(inner))
    pkt = preprocess_frame(clean, index=0, detect_scale=0.5)
    det = detect_grid(pkt.gray, raw_gray=pkt.raw_gray, detect_input=pkt.detect_input, detect_scale=0.5)
    assert det.found and det.homography is not None
    grids = read_all_orientations(det.warped, rows=det.rows, cols=det.cols, cell_px=det.cell_px)
    sr = search_with_orientation(grids, assets["example_1_words"], tolerant=True)
    masker = OcclusionMasker(enabled=True)
    rows: list[dict[str, Any]] = []
    tiles: list[np.ndarray] = []

    rect_w, rect_h = det.cols * det.cell_px, det.rows * det.cell_px
    for case in ("hand_blob_25", "hand_blob_40", "pen_bar_stripe_25", "pen_bar_matte_25", "colored_marker_20"):
        occ_img, gt_occ_src = _draw_gt_occlusion(clean, gt_corners, case)
        gt_occ_rect = cv2.warpPerspective(gt_occ_src, det.homography, (rect_w, rect_h), flags=cv2.INTER_NEAREST) > 127
        vis_mask, pred_frac = masker.compute_visible_mask(occ_img, det.homography, det.rows, det.cols, det.cell_px)
        pred_occ = vis_mask < 128
        tp = int(np.count_nonzero(pred_occ & gt_occ_rect))
        fp = int(np.count_nonzero(pred_occ & ~gt_occ_rect))
        fn = int(np.count_nonzero(~pred_occ & gt_occ_rect))
        tn = int(np.count_nonzero(~pred_occ & ~gt_occ_rect))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        iou = tp / max(1, tp + fp + fn)
        fpr = fp / max(1, fp + tn)
        rows.append(
            {
                "case": case,
                "kind": "occluded",
                "gt_occ_frac": round(float(np.mean(gt_occ_rect)), 4),
                "pred_occ_frac": round(pred_frac, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "iou": round(iou, 4),
                "false_pos_rate": round(fpr, 4),
            }
        )
        if case in ("hand_blob_25", "pen_bar_matte_25", "pen_bar_stripe_25"):
            unmasked = ARProjector(RuntimeConfig(smooth_pose=False, occlusion_mask=False)).project(
                occ_img, det, sr, TrackingInfo(state=TrackerState.TRACK)
            ).frame
            masked = ARProjector(RuntimeConfig(smooth_pose=False, occlusion_mask=True)).project(
                occ_img, det, sr, TrackingInfo(state=TrackerState.TRACK)
            ).frame
            cv2.rectangle(unmasked, (0, 0), (unmasked.shape[1], 36), (20, 22, 26), -1)
            cv2.putText(unmasked, f"{case}: unmasked (lines over occ)", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (70, 170, 255), 2, cv2.LINE_AA)
            cv2.rectangle(masked, (0, 0), (masked.shape[1], 36), (20, 22, 26), -1)
            cv2.putText(masked, f"{case}: masked (IoU={iou:.2f})", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (120, 235, 120), 2, cv2.LINE_AA)
            tiles.append(_fit_tile(unmasked, (426, 240)))
            tiles.append(_fit_tile(masked, (426, 240)))

    # Negative check across all 7 lighting conditions (no occluder -> FPR ~ 0%).
    for cond in ("even", "dim_0.35", "gradient_0.4_1.0", "shadow_half_0.45", "vignette_0.65", "mixed_warm", "harsh_shadow_0.25"):
        lit = _apply_lighting_condition(clean, cond)
        vis_lit, pred_frac = masker.compute_visible_mask(lit, det.homography, det.rows, det.cols, det.cell_px)
        fpr = float(np.mean(vis_lit < 128))
        rows.append(
            {
                "case": f"lighting_{cond}",
                "kind": "no_occlusion",
                "gt_occ_frac": 0.0,
                "pred_occ_frac": round(pred_frac, 4),
                "precision": "",
                "recall": "",
                "iou": "",
                "false_pos_rate": round(fpr, 4),
            }
        )

    _write_csv(results_dir / "t5_occlusion.csv", rows, OCC_FIELDS)
    _save_tile_grid(tiles, results_dir / "contact_t5_occlusion.png", cols=2)
    occ_only = [r for r in rows if r["kind"] == "occluded"]
    lit_only = [r for r in rows if r["kind"] == "no_occlusion"]
    return rows, {
        "mean_iou": round(float(np.mean([float(r["iou"]) for r in occ_only])), 4),
        "min_iou": round(min(float(r["iou"]) for r in occ_only), 4),
        "max_lighting_fpr": round(max(float(r["false_pos_rate"]) for r in lit_only), 4),
    }


# ------------------------------------------------------------ 4. performance
def _bench_e2e_memory(frames: Sequence[np.ndarray], words: Sequence[str], *, warmup: int = 10, timed: int = 120, label: str):
    cfg = RuntimeConfig()
    ctrl = TrackingController(cfg, words=words)
    proj = ARProjector(cfg)
    recorder = TimingRecorder(window=timed)
    n_src = len(frames)

    for i in range(warmup + timed):
        raw = frames[i % n_src]
        timer = StageTimer()
        with timer.stage("preprocess"):
            pkt = preprocess_frame(raw, index=i, detect_scale=cfg.downscale)
        ctrl.step(pkt, i, timer=timer)
        with timer.stage("ar"):
            ar = proj.project(raw, pkt.grid, pkt.search, pkt.tracking)
        info = HudInfo(
            fps_instant=None,
            fps_median=None,
            frame_ms=None,
            stage_ms={},
            source_label=label,
            filter_label=f"{cfg.filter_name}(k{cfg.ksize})",
            threshold_label=f"{cfg.threshold_mode}(b{cfg.block_size},c{cfg.adaptive_c:g})",
            state_label=f"T5 {ctrl.state.value}",
            word_statuses=_word_statuses(pkt.search, ar.word_colors),
            bar_state_label=ctrl.state.value,
        )
        with timer.stage("hud"):
            render_hud(ar.frame if ar.projected else raw, info)
        if i >= warmup:
            recorder.add(timer.snapshot())

    s = recorder.overall_summary()
    total_lookups = proj.cache.redraw_count + proj.cache.cache_hit_count
    return {
        "label": label,
        "warmup_frames": warmup,
        "timed_frames": timed,
        "full_detection_pct_total": round(100.0 * ctrl.full_detection_count / (warmup + timed), 2),
        "cache_redraws": proj.cache.redraw_count,
        "cache_hits": proj.cache.cache_hit_count,
        "cache_hit_pct": round(100.0 * proj.cache.cache_hit_count / max(1, total_lookups), 2),
        "processing_ms": s.processing_ms.to_dict(),
        "frame_ms": s.frame_ms.to_dict(),
        "fps": s.fps.to_dict(),
        "stages_ms": {k: v.to_dict() for k, v in s.stages_ms.items()},
        "meets_15fps_median": s.fps.median >= TARGET_MIN_FPS,
    }


def run_performance(
    assets: dict[str, Any], snapshots_dir: Path, results_dir: Path
) -> dict[str, Any]:
    snap1 = cv2.imread(str(snapshots_dir / "snap_01_frontal_even_near.png"), cv2.IMREAD_COLOR)
    p1 = preprocess_frame(snap1, index=0, detect_scale=0.5)
    d1 = detect_grid(p1.gray, raw_gray=p1.raw_gray, detect_input=p1.detect_input, detect_scale=0.5)
    g1 = read_all_orientations(d1.warped, rows=d1.rows, cols=d1.cols, cell_px=d1.cell_px)
    sr1 = search_with_orientation(g1, assets["example_1_words"], tolerant=True)

    proj = ARProjector(RuntimeConfig())
    proj.project(snap1, d1, sr1, TrackingInfo(state=TrackerState.TRACK))
    masker = OcclusionMasker(enabled=True)

    def _pair(pair: tuple[float, float]) -> dict[str, float]:
        return {"median": round(float(pair[0]), 4), "p95": round(float(pair[1]), 4)}

    micro = {
        "build_overlay_canvas": _pair(_benchmark_ms(lambda: build_overlay_canvas(d1.rows, d1.cols, d1.cell_px, sr1), warmup=10, timed_runs=60)),
        "occlusion_mask": _pair(_benchmark_ms(lambda: masker.compute_visible_mask(snap1, d1.homography, d1.rows, d1.cols, d1.cell_px), warmup=10, timed_runs=60)),
        "ar_project_cached": _pair(_benchmark_ms(lambda: proj.project(snap1, d1, sr1, TrackingInfo(state=TrackerState.TRACK)), warmup=10, timed_runs=60)),
    }

    static_bench = _bench_e2e_memory([snap1], assets["example_1_words"], warmup=10, timed=120, label="t5_static_1280x720")
    pan_frames = [img for img, _gt in _render_motion_sequence(assets, "pan_smooth", n_frames=130)]
    pan_bench = _bench_e2e_memory(pan_frames, assets["example_1_words"], warmup=10, timed=120, label="t5_pan_smooth_1280x720")

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": environment_info(),
        "resolution": [1280, 720],
        "config": asdict(RuntimeConfig()),
        "target_min_fps": TARGET_MIN_FPS,
        "micro_ms": micro,
        "static_in_memory": static_bench,
        "pan_smooth_in_memory": pan_bench,
        "caveat": (
            "Headless 1280x720 benchmarks (no webcam wait or imshow overhead). "
            "Validate camera-capped FPS and live window compositing separately."
        ),
    }
    write_json(results_dir / "t5_performance.json", payload)
    return payload


def build_summary(
    *,
    proj_sum: Mapping[str, Any] | None,
    smooth_sum: Mapping[str, Any] | None,
    occ_sum: Mapping[str, Any] | None,
    perf: Mapping[str, Any] | None,
) -> dict[str, Any]:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": environment_info(),
        "config": {
            "smooth_pose": DEFAULT_SMOOTH_POSE,
            "smooth_alpha": DEFAULT_SMOOTH_ALPHA,
            "occlusion_mask": DEFAULT_OCCLUSION_MASK,
        },
        "projection": proj_sum,
        "smoothing": smooth_sum,
        "occlusion": occ_sum,
        "performance": perf,
        "honest_notes": [
            "Real camera snapshots/video remain 0/10; Set B scenes are synthetic fallbacks (source_kind='synthetic_scene').",
            "Occlusion IoU masks are synthetic hand/pen renders; real skin tones, white/grey sleeves, and specular glare need live webcam verification.",
            "Benchmarks are headless 1280x720 without webcam wait or cv2.imshow.",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run T5 AR projection and integration experiments.")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--projection", action="store_true")
    parser.add_argument("--smoothing", action="store_true")
    parser.add_argument("--occlusion", action="store_true")
    parser.add_argument("--performance", action="store_true")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--testdata-dir", type=Path, default=DEFAULT_TESTDATA_DIR)
    parser.add_argument("--snapshots-dir", type=Path, default=DEFAULT_SNAPSHOTS_DIR)
    parser.add_argument("--examples-dir", type=Path, default=DEFAULT_EXAMPLES_DIR)
    args = parser.parse_args(argv)

    run_all = args.all or not any((args.projection, args.smoothing, args.occlusion, args.performance))
    args.results_dir.mkdir(parents=True, exist_ok=True)
    assets = _load_assets(args.testdata_dir, args.snapshots_dir, args.examples_dir)

    proj_sum = smooth_sum = occ_sum = perf = None
    if run_all or args.projection:
        print("[t5] projection & mirror ...")
        _r, proj_sum = run_projection(assets, args.snapshots_dir, args.examples_dir, args.results_dir)
        print("  ", proj_sum)
    if run_all or args.smoothing:
        print("[t5] pose smoothing ...")
        _r, smooth_sum = run_smoothing(args.results_dir)
        print("  ", smooth_sum)
    if run_all or args.occlusion:
        print("[t5] occlusion masking ...")
        _r, occ_sum = run_occlusion(assets, args.results_dir)
        print("  ", occ_sum)
    if run_all or args.performance:
        print("[t5] performance ...")
        perf = run_performance(assets, args.snapshots_dir, args.results_dir)
        print(
            "   static proc:", round(perf["static_in_memory"]["processing_ms"]["median"], 2),
            "ms / FPS:", round(perf["static_in_memory"]["fps"]["median"], 1),
            "| pan proc:", round(perf["pan_smooth_in_memory"]["processing_ms"]["median"], 2),
            "ms / FPS:", round(perf["pan_smooth_in_memory"]["fps"]["median"], 1),
            "| cache hit:", perf["static_in_memory"]["cache_hit_pct"], "%",
        )

    summary_path = args.results_dir / "t5_summary.json"
    existing: dict[str, Any] = {}
    if not run_all and summary_path.is_file():
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
    summary = build_summary(
        proj_sum=proj_sum if proj_sum is not None else existing.get("projection"),
        smooth_sum=smooth_sum if smooth_sum is not None else existing.get("smoothing"),
        occ_sum=occ_sum if occ_sum is not None else existing.get("occlusion"),
        perf=perf if perf is not None else existing.get("performance"),
    )
    write_json(summary_path, summary)
    print(f"[t5] wrote summary to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
