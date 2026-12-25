"""Unit tests for T5 AR overlay caching, pose smoothing, occlusion masking and projection."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from ar_wordsearch.config import RuntimeConfig
from ar_wordsearch.grid import grid_from_corners
from ar_wordsearch.overlay import (
    DOUBT_COLOR_BGR,
    MISSING_COLOR_BGR,
    ARProjector,
    OcclusionMasker,
    OverlayCanvasCache,
    PoseSmoother,
    build_overlay_canvas,
    corner_reprojection_error,
    word_color,
)
from ar_wordsearch.search import SearchResult, WordLocation
from ar_wordsearch.tracking import TrackerState, TrackingInfo


def _make_grid_bgr(rows: int = 4, cols: int = 6, cell: int = 64, margin: int = 80):
    border = 8
    inner_w, inner_h = cols * cell, rows * cell
    w = inner_w + 2 * border + 2 * margin
    h = inner_h + 2 * border + 2 * margin
    gray = np.full((h, w), 255, dtype=np.uint8)
    x0, y0 = margin, margin
    cv2.rectangle(gray, (x0, y0), (x0 + inner_w + 2 * border - 1, y0 + inner_h + 2 * border - 1), 0, -1)
    ix, iy = margin + border, margin + border
    cv2.rectangle(gray, (ix, iy), (ix + inner_w - 1, iy + inner_h - 1), 255, -1)
    rows_txt = ["CATDOG", "ABCDEF", "GHIJKL", "MNOPQR"]
    for r in range(rows):
        for c in range(cols):
            ch = rows_txt[r][c]
            (lw, lh), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 2)
            cx = ix + (c + 0.5) * cell
            cy = iy + (r + 0.5) * cell
            cv2.putText(gray, ch, (int(cx - lw / 2), int(cy + lh / 2)), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 2, cv2.LINE_AA)
    corners = np.array(
        [[ix, iy], [ix + inner_w - 1, iy], [ix + inner_w - 1, iy + inner_h - 1], [ix, iy + inner_h - 1]],
        dtype=np.float64,
    )
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), gray, corners


def _sample_search() -> SearchResult:
    return SearchResult(
        words=(
            WordLocation(word="CAT", found=True, start=(0, 0), direction=(0, 1), cells=((0, 0), (0, 1), (0, 2))),
            WordLocation(word="DOG", found=True, start=(0, 3), direction=(0, 1), cells=((0, 3), (0, 4), (0, 5)), doubt=True),
            WordLocation(word="NOPE", found=False),
        ),
        orientation_deg=0,
    )


def test_word_colors_and_overlay_cache_reuse():
    sr = _sample_search()
    assert word_color(0, found=True, doubt=False) != word_color(1, found=True, doubt=False)
    assert word_color(0, found=True, doubt=True) == DOUBT_COLOR_BGR
    assert word_color(0, found=False) == MISSING_COLOR_BGR

    cache = OverlayCanvasCache()
    c1, colors1, hit1 = cache.get(4, 6, 64, sr)
    c2, colors2, hit2 = cache.get(4, 6, 64, sr)
    assert hit1 is False and hit2 is True
    assert cache.redraw_count == 1 and cache.cache_hit_count == 1
    assert colors1 == colors2
    assert c1.shape == (4 * 64, 6 * 64, 4)
    np.testing.assert_array_equal(c1, c2)
    # Alpha along CAT line is semi-transparent (>0, <255); bottom row empty (=0).
    assert 0 < int(c1[32, 96, 3]) < 255
    assert int(c1[3 * 64 + 32, 32, 3]) == 0

    # Changing orientation or search triggers exactly one redraw.
    sr_rot = SearchResult(words=sr.words, orientation_deg=90)
    _c3, _colors3, hit3 = cache.get(4, 6, 64, sr_rot)
    assert hit3 is False and cache.redraw_count == 2

    # Dashed doubt stroke contains both drawn and gap pixels along its axis.
    canvas_d, _ = build_overlay_canvas(4, 6, 64, sr)
    dog_strip = canvas_d[32, 3 * 64 + 32 : 5 * 64 + 32, 3]
    assert np.any(dog_strip > 0) and np.any(dog_strip == 0)


def test_pose_smoother_damps_jitter_and_resets_on_large_jump():
    sm = PoseSmoother(min_alpha=0.35, max_alpha=0.90, low_px=2.0, high_px=20.0, jump_reset_px=45.0)
    base = np.array([[100.0, 100.0], [300.0, 100.0], [300.0, 260.0], [100.0, 260.0]])
    rng = np.random.default_rng(7)
    raw_seq = [base + rng.normal(0.0, 1.2, size=(4, 2)) for _ in range(30)]
    smooth_seq = [sm.update(c, 4, 6) for c in raw_seq]
    raw_jitter = float(np.mean([np.linalg.norm(raw_seq[i] - raw_seq[i - 1], axis=1).mean() for i in range(1, 30)]))
    sm_jitter = float(np.mean([np.linalg.norm(smooth_seq[i] - smooth_seq[i - 1], axis=1).mean() for i in range(1, 30)]))
    assert sm_jitter < raw_jitter * 0.65

    # Large jump snaps immediately (zero lag).
    jumped = base + np.array([120.0, 0.0])
    out = sm.update(jumped, 4, 6)
    np.testing.assert_allclose(out, jumped)

    # Disabled smoother passes raw corners directly.
    off = PoseSmoother(enabled=False)
    off.update(base, 4, 6)
    np.testing.assert_allclose(off.update(base + 1.0, 4, 6), base + 1.0)


def test_occlusion_masker_blocks_hand_and_dark_pen_but_ignores_shadow():
    bgr, gray, corners = _make_grid_bgr()
    det = grid_from_corners(gray, corners, rows=4, cols=6, cell_px=64, order=False)
    assert det.found and det.homography is not None
    masker = OcclusionMasker(enabled=True)

    # Clean frame: ~0% occluded.
    _vis_clean, frac_clean = masker.compute_visible_mask(bgr, det.homography, 4, 6, 64)
    assert frac_clean < 0.02

    # Smooth half-shadow (down to 30% brightness): still ~0% occluded.
    yy, xx = np.mgrid[0 : bgr.shape[0], 0 : bgr.shape[1]].astype(np.float32)
    shadow_factor = np.where(xx > bgr.shape[1] * 0.5, 0.35, 1.0).astype(np.float32)
    shadowed = np.clip(bgr.astype(np.float32) * shadow_factor[:, :, None], 0, 255).astype(np.uint8)
    _vis_sh, frac_sh = masker.compute_visible_mask(shadowed, det.homography, 4, 6, 64)
    assert frac_sh < 0.05

    # Skin-tone hand ellipse covering bottom-right cells.
    hand = bgr.copy()
    cv2.ellipse(hand, (int(corners[2, 0] - 40), int(corners[2, 1] - 40)), (95, 70), -20, 0, 360, (128, 162, 206), -1)
    vis_hand, frac_hand = masker.compute_visible_mask(hand, det.homography, 4, 6, 64)
    assert 0.10 <= frac_hand <= 0.45
    assert int(vis_hand[3 * 64 + 32, 5 * 64 + 32]) < 64  # covered corner masked out
    assert int(vis_hand[32, 32]) > 200  # top-left visible

    # Dark neutral pen bar across middle.
    pen = bgr.copy()
    p0 = (int(corners[0, 0] + 20), int(corners[0, 1] + 130))
    p1 = (int(corners[1, 0] - 20), int(corners[1, 1] + 120))
    cv2.line(pen, p0, p1, (40, 38, 36), thickness=34)
    vis_pen, frac_pen = masker.compute_visible_mask(pen, det.homography, 4, 6, 64)
    assert 0.10 <= frac_pen <= 0.45
    assert int(vis_pen[125, 3 * 64]) < 64


def test_ar_projector_projects_without_mutating_raw_and_stops_at_hand():
    bgr, gray, corners = _make_grid_bgr()
    det = grid_from_corners(gray, corners, rows=4, cols=6, cell_px=64, order=False)
    sr = _sample_search()
    proj = ARProjector(RuntimeConfig())
    before = bgr.copy()

    res1 = proj.project(bgr, det, sr, TrackingInfo(state=TrackerState.TRACK), return_mask=True)
    res2 = proj.project(bgr, det, sr, TrackingInfo(state=TrackerState.TRACK))
    np.testing.assert_array_equal(bgr, before)
    assert res1.projected is True and res1.cache_hit is False
    assert res2.cache_hit is True
    assert res1.corner_reproj_error_px is not None and res1.corner_reproj_error_px < 1e-3
    assert corner_reprojection_error(res1.smoothed_corners, corners) < 1e-6
    assert not np.array_equal(res1.frame, before)

    # Hand covering CAT's middle cell suppresses AR pixels there.
    hand = bgr.copy()
    cat_mid = (int(corners[0, 0] + 1.5 * 64), int(corners[0, 1] + 0.5 * 64))
    cv2.circle(hand, cat_mid, 38, (128, 162, 206), -1)
    res_occ = proj.project(hand, det, sr, TrackingInfo(state=TrackerState.TRACK))
    assert res_occ.occluded_fraction > 0.02
    # Center of the hand should stay unmodified (AR stopped at the hand).
    np.testing.assert_array_equal(res_occ.frame[cat_mid[1], cat_mid[0]], hand[cat_mid[1], cat_mid[0]])

    # reset() clears cache & smoother state.
    proj.reset()
    assert proj.cache.redraw_count == 0
    assert proj.cache.cache_hit_count == 0


def test_ar_projector_mirror_consistency():
    bgr, gray, corners = _make_grid_bgr()
    mirrored = cv2.flip(bgr, 1)
    mir_gray = cv2.flip(gray, 1)
    w = bgr.shape[1]
    mir_corners = np.array(
        [[w - 1 - corners[1, 0], corners[1, 1]],
         [w - 1 - corners[0, 0], corners[0, 1]],
         [w - 1 - corners[3, 0], corners[3, 1]],
         [w - 1 - corners[2, 0], corners[2, 1]]],
        dtype=np.float64,
    )
    det = grid_from_corners(mir_gray, mir_corners, rows=4, cols=6, cell_px=64, order=False)
    sr = _sample_search()
    proj = ARProjector(RuntimeConfig())
    res = proj.project(mirrored, det, sr, TrackingInfo(state=TrackerState.TRACK))
    assert res.projected is True
    assert res.corner_reproj_error_px is not None and res.corner_reproj_error_px < 1e-3
    # CAT covers top-left cells in the mirrored frame coords.
    cat_px = (int(mir_corners[0, 0] + 64), int(mir_corners[0, 1] + 32))
    assert not np.array_equal(res.frame[cat_px[1], cat_px[0]], mirrored[cat_px[1], cat_px[0]])
