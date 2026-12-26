"""Unit tests for T4 tracking, focus gate, temporal voting, and state machine."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from ar_wordsearch.config import RuntimeConfig
from ar_wordsearch.grid import grid_from_corners
from ar_wordsearch.preprocess import motion_blur, preprocess_frame
from ar_wordsearch.reader import LetterCandidate, LetterCell, LetterGrid
from ar_wordsearch.timing import StageTimer
from ar_wordsearch.tracking import (
    STATE_SEQUENCE,
    PoseTracker,
    TemporalVoter,
    TrackerState,
    TrackingController,
    TrackingInfo,
    draw_tracking_overlay,
    focus_probe_cell_px,
    focus_score,
    grid_focus_score,
    is_blurry,
    native_cell_px,
)


def _make_grid_bgr(
    rows: int = 4,
    cols: int = 6,
    letter_rows: list[str] | None = None,
    *,
    cell: int = 64,
    border: int = 8,
    margin: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(frame_bgr, outer_quad_corners)`` for a synthetic grid sheet."""
    if letter_rows is None:
        letter_rows = [
            "CATDOG",
            "ABCDEF",
            "GHIJKL",
            "MNOPQR",
        ]
    inner_w, inner_h = cols * cell, rows * cell
    width = inner_w + 2 * border + 2 * margin
    height = inner_h + 2 * border + 2 * margin
    gray = np.full((height, width), 255, dtype=np.uint8)
    x0, y0 = margin, margin
    x1, y1 = margin + inner_w + 2 * border - 1, margin + inner_h + 2 * border - 1
    cv2.rectangle(gray, (x0, y0), (x1, y1), 0, -1)
    ix, iy = margin + border, margin + border
    cv2.rectangle(gray, (ix, iy), (ix + inner_w - 1, iy + inner_h - 1), 255, -1)
    for r in range(rows):
        for c in range(cols):
            ch = letter_rows[r][c]
            (lw, lh), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 2)
            cx = ix + (c + 0.5) * cell
            cy = iy + (r + 0.5) * cell
            cv2.putText(
                gray,
                ch,
                (int(cx - lw / 2), int(cy + lh / 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                0,
                2,
                cv2.LINE_AA,
            )
    quad = np.array(
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        dtype=np.float64,
    )
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), quad


def _translate_frame(frame: np.ndarray, dx: float, dy: float) -> np.ndarray:
    h, w = frame.shape[:2]
    mat = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    return cv2.warpAffine(
        frame,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def _packet(frame: np.ndarray, index: int = 0):
    return preprocess_frame(frame, index=index, detect_scale=0.5)


def _make_letter_grid(
    rows_text: list[str],
    confidences: dict[tuple[int, int], float] | None = None,
    alt_candidates: dict[tuple[int, int], tuple[LetterCandidate, ...]] | None = None,
) -> LetterGrid:
    rows = len(rows_text)
    cols = len(rows_text[0])
    cells = []
    for r, row_str in enumerate(rows_text):
        for c, ch in enumerate(row_str):
            conf = 0.9 if confidences is None else confidences.get((r, c), 0.9)
            cands = (
                alt_candidates[(r, c)]
                if alt_candidates is not None and (r, c) in alt_candidates
                else (LetterCandidate(ch, conf),)
            )
            cells.append(LetterCell(row=r, col=c, letter=ch, confidence=conf, candidates=cands))
    return LetterGrid(rows=rows, cols=cols, cells=tuple(cells), rotation_deg=0, cell_px=64)


# ------------------------------------------------------------ focus / blur gate
def test_focus_score_rejects_motion_blur_and_tolerates_dim_lighting():
    frame, _quad = _make_grid_bgr()
    sharp = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dim = np.clip(sharp.astype(np.float32) * 0.4, 0, 255).astype(np.uint8)
    blurred_h = motion_blur(sharp, length=19, angle_deg=0.0)
    blurred_v = motion_blur(sharp, length=19, angle_deg=90.0)

    s_sharp = focus_score(sharp)
    s_dim = focus_score(dim)
    s_blur_h = focus_score(blurred_h)
    s_blur_v = focus_score(blurred_v)

    assert s_sharp > 1.25
    assert s_dim > 1.25
    assert abs(s_dim - s_sharp) / s_sharp < 0.15
    assert s_blur_h < s_sharp * 0.7
    assert s_blur_v < s_sharp * 0.7
    assert is_blurry(blurred_h, threshold=1.25) is True
    assert is_blurry(blurred_v, threshold=1.25) is True
    assert focus_score(np.full((120, 120), 128, dtype=np.uint8)) == 0.0


def test_native_cell_px_and_focus_probe_clamping():
    quad = np.array(
        [[10.0, 20.0], [370.0, 20.0], [370.0, 200.0], [10.0, 200.0]],
        dtype=np.float64,
    )
    assert native_cell_px(quad, rows=6, cols=12) == pytest.approx(30.0)
    assert focus_probe_cell_px(quad, rows=6, cols=12) == 30

    # Clamped to the readable cell floor and the reader cell cap.
    tiny = np.array(
        [[0.0, 0.0], [48.0, 0.0], [48.0, 24.0], [0.0, 24.0]],
        dtype=np.float64,
    )
    assert native_cell_px(tiny, rows=6, cols=12) == pytest.approx(4.0)
    assert focus_probe_cell_px(tiny, rows=6, cols=12) == 16
    huge = quad * 10.0
    assert focus_probe_cell_px(huge, rows=6, cols=12) == 64
    assert focus_probe_cell_px(huge, rows=6, cols=12, max_cell_px=32) == 32

    degenerate = np.zeros((4, 2), dtype=np.float64)
    assert native_cell_px(degenerate, rows=6, cols=12) == 0.0
    assert focus_probe_cell_px(degenerate, rows=6, cols=12) == 64
    with pytest.raises(ValueError):
        native_cell_px(quad, rows=0, cols=12)


def test_native_focus_probe_accepts_far_sharp_sheet_and_rejects_blur():
    # A sheet photographed at a far native cell (~28 px) is upsampled onto the
    # 64 px reader canvas, which softens its strokes and falsely trips a 64 px
    # focus gate; the native-scale probe must accept it.
    frame, quad = _make_grid_bgr(rows=4, cols=6, cell=28)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    old_warp = grid_from_corners(gray, quad, rows=4, cols=6, cell_px=64)
    assert old_warp.found and old_warp.warped is not None
    assert focus_score(old_warp.warped) < 1.25
    native_score = grid_focus_score(gray, quad, rows=4, cols=6)
    assert native_score >= 1.25

    probe = focus_probe_cell_px(quad, rows=4, cols=6)
    cached = grid_from_corners(gray, quad, rows=4, cols=6, cell_px=probe)
    assert cached.warped is not None
    cached_score = grid_focus_score(
        gray,
        quad,
        rows=4,
        cols=6,
        cached_warped=cached.warped,
        cached_cell_px=cached.cell_px,
    )
    assert cached_score == pytest.approx(native_score)

    blurred = motion_blur(frame, length=19, angle_deg=0.0)
    blurred_score = grid_focus_score(
        cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY), quad, rows=4, cols=6
    )
    assert blurred_score < 1.25
    assert blurred_score < native_score * 0.7


# ------------------------------------------------------------------ grid helper
def test_grid_from_corners_preserves_corner_order_and_rejects_degenerate():
    frame, quad = _make_grid_bgr()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    det = grid_from_corners(gray, quad, rows=4, cols=6, cell_px=32, order=False)
    assert det.found is True
    assert (det.rows, det.cols) == (4, 6)
    assert det.warped is not None and det.warped.shape == (4 * 32, 6 * 32)
    assert len(det.cells) == 24
    np.testing.assert_allclose(det.corners, quad)

    collapsed = np.array([[10, 10], [10, 10], [10, 10], [10, 10]], dtype=np.float64)
    bad = grid_from_corners(gray, collapsed, rows=4, cols=6, cell_px=32, order=False)
    assert bad.found is False


# ----------------------------------------------------------------- PoseTracker
def test_pose_tracker_recovers_translation_and_rejects_blank_frame():
    frame, quad = _make_grid_bgr()
    shifted = _translate_frame(frame, 14.0, -9.0)
    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(shifted, cv2.COLOR_BGR2GRAY)

    tracker = PoseTracker()
    pts = tracker.detect_features(prev_gray, quad)
    assert len(pts) >= 20

    res = tracker.track(prev_gray, curr_gray, pts, quad)
    assert res.ok is True
    assert res.reason == "ok"
    assert res.inliers >= 12
    assert res.reprojection_error_px is not None and res.reprojection_error_px < 1.5
    expected_quad = quad + np.array([14.0, -9.0])
    assert res.corners is not None
    assert float(np.mean(np.linalg.norm(res.corners - expected_quad, axis=1))) < 1.5

    blank = np.full_like(curr_gray, 255)
    lost = tracker.track(prev_gray, blank, pts, quad)
    assert lost.ok is False


def test_draw_tracking_overlay_draws_inliers_without_mutating_input():
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    before = frame.copy()
    info = TrackingInfo(
        points=np.array([[20.0, 30.0], [50.0, 60.0]], dtype=np.float32),
        inlier_mask=np.array([True, False]),
    )
    out = draw_tracking_overlay(frame, info)
    np.testing.assert_array_equal(frame, before)
    assert not np.array_equal(out, before)


# ---------------------------------------------------------------- TemporalVoter
def test_temporal_voter_soft_voting_and_confidence_guard():
    voter = TemporalVoter(1, 3)
    g1 = _make_letter_grid(
        ["OAB"],
        alt_candidates={
            (0, 0): (LetterCandidate("O", 0.56), LetterCandidate("Q", 0.54)),
        },
    )
    g2 = _make_letter_grid(
        ["QAB"],
        alt_candidates={
            (0, 0): (LetterCandidate("Q", 0.85), LetterCandidate("O", 0.45)),
        },
    )
    g3 = _make_letter_grid(
        ["QAB"],
        alt_candidates={
            (0, 0): (LetterCandidate("Q", 0.86), LetterCandidate("O", 0.42)),
        },
    )
    assert voter.update(g1) is True
    assert voter.matrix == ("OAB",)
    assert voter.update(g2) is True
    assert voter.update(g3) is False
    assert voter.matrix == ("QAB",)
    assert 0.0 < voter.agreement() <= 1.0

    # A weaker disagreeing verification frame cannot overwrite the reference.
    ref = voter.build_grid()
    noisy = _make_letter_grid(["XAB"], confidences={(0, 0): 0.60})
    assert voter.update(noisy, min_confidence=0.45, reference=ref, improve_margin=0.05) is False
    assert voter.matrix == ("QAB",)


# ----------------------------------------------------------- TrackingController
def test_state_machine_full_cycle_and_low_redetect_ratio():
    assert STATE_SEQUENCE == (
        TrackerState.SEARCH,
        TrackerState.LOCK,
        TrackerState.READ,
        TrackerState.TRACK,
        TrackerState.LOST,
    )
    frame, _quad = _make_grid_bgr()
    blank = np.full_like(frame, 255)
    cfg = RuntimeConfig(vote_frames=3, redetect_interval=15, verify_every=5)
    ctrl = TrackingController(cfg, words=("CAT", "DOG", "NOPE"))

    # 30 static frames -> full detections must stay <= 20% (expect 2/30).
    for i in range(30):
        timer = StageTimer()
        pkt = _packet(frame, index=i)
        info = ctrl.step(pkt, i, timer=timer)
        timings = timer.snapshot()
        assert all(v >= 0.0 for v in timings.values())
        if i == 0:
            assert info.state == TrackerState.SEARCH
            assert pkt.grid is not None and pkt.grid.found is True
            assert pkt.letters is None and pkt.search is None
        if i == 1:
            assert info.state == TrackerState.LOCK

    assert ctrl.state == TrackerState.TRACK
    assert ctrl.full_detection_fraction <= 0.20
    assert ctrl.full_detection_count == 2  # frame 0 and frame 15
    assert ctrl.search_run_count == 1  # unchanged matrix never re-runs search
    assert ctrl.locked_letters is not None
    assert ctrl.locked_letters.letter_rows[0] == "CATDOG"
    assert ctrl.locked_search is not None
    assert ctrl.locked_search.found_count == 2

    # Paper disappears -> LOST, then next frame -> SEARCH.
    pkt_lost = _packet(blank, index=30)
    info_lost = ctrl.step(pkt_lost, 30, timer=StageTimer())
    assert info_lost.state == TrackerState.LOST
    assert pkt_lost.grid is not None and pkt_lost.grid.found is False
    assert pkt_lost.letters is None and pkt_lost.search is None

    pkt_search = _packet(blank, index=31)
    info_search = ctrl.step(pkt_search, 31, timer=StageTimer())
    assert info_search.state == TrackerState.SEARCH

    seen = set(ctrl.state_history)
    assert seen == set(STATE_SEQUENCE)

    # reset() clears state, history, and counters.
    ctrl.reset()
    assert ctrl.state == TrackerState.SEARCH
    assert ctrl.frames_processed == 0
    assert ctrl.full_detection_count == 0
    assert ctrl.locked_letters is None
    assert ctrl.locked_search is None


def test_blur_frames_are_skipped_during_read_and_track():
    frame, _quad = _make_grid_bgr()
    moderate_blur = motion_blur(frame, length=19, angle_deg=0.0)
    heavy_blur = motion_blur(frame, length=21, angle_deg=0.0)
    cfg = RuntimeConfig(vote_frames=3, redetect_interval=15, verify_every=5)
    ctrl = TrackingController(cfg, words=("CAT", "DOG"))

    # Enter READ with 1 clean vote (frames 0..2).
    for i in range(3):
        ctrl.step(_packet(frame, index=i), i, timer=StageTimer())
    assert ctrl.state == TrackerState.READ
    votes_before = ctrl.vote_frames
    reads_before = ctrl.read_count

    # Moderate blur stays in READ, hits the blur gate, and skips reading/voting.
    info_mod = ctrl.step(_packet(moderate_blur, index=3), 3, timer=StageTimer())
    assert info_mod.state == TrackerState.READ
    assert info_mod.tracking_ok is True
    assert info_mod.blurry is True
    assert info_mod.skipped_blur is True
    assert ctrl.vote_frames == votes_before
    assert ctrl.read_count == reads_before

    # Severe blur may break KLT and fall back to LOCK relock, still without reading.
    info_heavy = ctrl.step(_packet(heavy_blur, index=4), 4, timer=StageTimer())
    assert info_heavy.state in (TrackerState.READ, TrackerState.LOCK)
    assert ctrl.read_count == reads_before
    if info_heavy.state == TrackerState.READ:
        assert info_heavy.skipped_blur is True
        assert ctrl.vote_frames == votes_before

    # Clean frames complete reading and enter TRACK.
    for i in range(5, 13):
        ctrl.step(_packet(frame, index=i), i, timer=StageTimer())
    assert ctrl.state == TrackerState.TRACK


def test_sheet_replacement_same_size_and_different_size_triggers_relock():
    sheet_a, _ = _make_grid_bgr(
        rows=4,
        cols=6,
        letter_rows=["CATDOG", "ABCDEF", "GHIJKL", "MNOPQR"],
    )
    sheet_b, _ = _make_grid_bgr(
        rows=4,
        cols=6,
        letter_rows=["ZYXWVU", "TSRQPO", "NMLKJI", "HGFEDC"],
    )
    sheet_c, _ = _make_grid_bgr(
        rows=3,
        cols=5,
        letter_rows=["HELLO", "WORLD", "ABCDE"],
    )
    cfg = RuntimeConfig(vote_frames=2, redetect_interval=15, verify_every=2)
    ctrl = TrackingController(cfg, words=("CAT", "WORLD"))

    # Lock & track sheet A.
    for i in range(6):
        ctrl.step(_packet(sheet_a, index=i), i, timer=StageTimer())
    assert ctrl.state == TrackerState.TRACK
    assert ctrl.locked_letters is not None and ctrl.locked_letters.letter_rows[0] == "CATDOG"

    # Replace with same-size sheet B: verification or redetection detects replacement.
    replaced = False
    for i in range(6, 12):
        info = ctrl.step(_packet(sheet_b, index=i), i, timer=StageTimer())
        if info.sheet_replaced:
            replaced = True
            break
    assert replaced is True

    # Recover onto sheet B, then swap to different-size sheet C (3x5).
    for i in range(12, 20):
        ctrl.step(_packet(sheet_b, index=i), i, timer=StageTimer())
    assert ctrl.locked_letters is not None and ctrl.locked_letters.letter_rows[0] == "ZYXWVU"

    replaced_diff = False
    for i in range(20, 38):
        info = ctrl.step(_packet(sheet_c, index=i), i, timer=StageTimer())
        if info.sheet_replaced:
            replaced_diff = True
            break
    assert replaced_diff is True


def test_tracking_survives_25_percent_occlusion():
    frame, quad = _make_grid_bgr(rows=4, cols=6)
    occluded = frame.copy()
    x0, y0 = quad[0]
    x1, y1 = quad[2]
    # Cover ~25% of the grid area with a solid hand-like rectangle.
    ox1 = int(x0 + 0.50 * (x1 - x0))
    oy1 = int(y0 + 0.50 * (y1 - y0))
    cv2.rectangle(occluded, (int(x0), int(y0)), (ox1, oy1), (120, 150, 195), -1)

    cfg = RuntimeConfig(vote_frames=2, redetect_interval=15, verify_every=3)
    ctrl = TrackingController(cfg, words=("CAT", "DOG"))
    for i in range(6):
        ctrl.step(_packet(frame, index=i), i, timer=StageTimer())
    assert ctrl.state == TrackerState.TRACK

    for i in range(6, 14):
        info = ctrl.step(_packet(occluded, index=i), i, timer=StageTimer())
        assert info.state == TrackerState.TRACK
        assert info.tracking_ok is True
    assert ctrl.locked_letters is not None
    assert ctrl.locked_letters.letter_rows[0] == "CATDOG"


def test_sudden_90_degree_rotation_triggers_relock_not_stuck_occluded():
    frame, _quad = _make_grid_bgr(
        rows=5,
        cols=5,
        letter_rows=["CATDO", "GHIJK", "LMNOP", "QRSTU", "VWXYZ"],
    )
    rot90 = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    cfg = RuntimeConfig(vote_frames=2, redetect_interval=15, verify_every=2)
    ctrl = TrackingController(cfg, words=("CAT", "VWXYZ"))

    for i in range(6):
        ctrl.step(_packet(frame, index=i), i, timer=StageTimer())
    assert ctrl.state == TrackerState.TRACK

    saw_replace = False
    for i in range(6, 18):
        info = ctrl.step(_packet(rot90, index=i), i, timer=StageTimer())
        if info.sheet_replaced:
            saw_replace = True
            break
    assert saw_replace is True
    for i in range(18, 28):
        ctrl.step(_packet(rot90, index=i), i, timer=StageTimer())
    assert ctrl.state == TrackerState.TRACK
    assert ctrl.locked_letters is not None
    assert ctrl.locked_rotation in (90, 270)
    assert ctrl.locked_search is not None and ctrl.locked_search.found_count == 2
    assert set("".join(ctrl.locked_letters.letter_rows)) == set(
        "CATDOGHIJKLMNOPQRSTUVWX" + "YZ"
    )
