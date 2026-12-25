"""Tests for the T4 experiment runner helpers and summary schema."""

from __future__ import annotations

import numpy as np

from experiments import run_t4_experiments as runner


def test_best_corner_error_handles_cyclic_shifts():
    base = np.array([[10.0, 20.0], [110.0, 20.0], [110.0, 120.0], [10.0, 120.0]])
    rolled = np.roll(base, 2, axis=0) + np.array([1.0, 0.0])
    err = runner._best_corner_error(rolled, base)
    assert err is not None
    assert abs(err - 1.0) < 1e-9
    assert runner._best_corner_error(None, base) is None


def test_best_letter_accuracy_is_rotation_invariant():
    gt = ["ABC", "DEF", "GHI"]
    rot90 = ["CFI", "BEH", "ADG"]
    assert runner._best_letter_accuracy(rot90, gt) == 1.0
    assert runner._best_letter_accuracy(["AXC", "DEF", "GHI"], gt) == 8.0 / 9.0
    assert runner._best_letter_accuracy(None, gt) == 0.0
    assert runner._best_letter_accuracy(["AB", "CD"], gt) == 0.0


def test_planar_homography_tilt_foreshortens_top_edge():
    h0 = runner._planar_homography(1240, 1754, target_grid_px=500.0, pitch_deg=0.0)
    h45 = runner._planar_homography(1240, 1754, target_grid_px=500.0, pitch_deg=45.0)
    pts = runner._bbox_corners((100, 250, 1040, 1040))
    q0 = runner._project_points(h0, pts)
    q45 = runner._project_points(h45, pts)
    w0_top = float(np.linalg.norm(q0[1] - q0[0]))
    w0_bot = float(np.linalg.norm(q0[2] - q0[3]))
    w45_top = float(np.linalg.norm(q45[1] - q45[0]))
    w45_bot = float(np.linalg.norm(q45[2] - q45[3]))
    assert abs(w0_top - w0_bot) < 1e-3
    assert min(w45_top, w45_bot) / max(w45_top, w45_bot) < 0.85


def test_draw_occlusion_hits_target_fraction_closely():
    frame = np.full((360, 480, 3), 240, dtype=np.uint8)
    corners = np.array([[100.0, 40.0], [380.0, 40.0], [380.0, 320.0], [100.0, 320.0]])
    for shape in ("hand_blob", "pen_bar"):
        occ, frac = runner._draw_occlusion(frame, corners, shape=shape, target_frac=0.25)
        assert occ.shape == frame.shape
        assert 0.20 <= frac <= 0.30
        assert not np.array_equal(occ, frame)


def test_background_normalize_flattens_gradient():
    ramp = np.linspace(0.35, 1.0, 240, dtype=np.float32)[None, :]
    img = np.clip(np.rint(np.full((120, 240), 220.0, dtype=np.float32) * ramp), 0, 255).astype(np.uint8)
    norm = runner._background_normalize(img, sigma=15.0)
    # Interior left/right brightness gap collapses after dividing by smooth background.
    raw_gap = float(img[:, -50:-30].mean() - img[:, 30:50].mean())
    norm_gap = float(norm[:, -50:-30].mean() - norm[:, 30:50].mean())
    assert abs(norm_gap) < abs(raw_gap) * 0.1


def test_build_summary_contains_all_sections_and_honest_notes():
    summary = runner.build_summary(
        static_sum={"all_under_20pct": True},
        motion_sum={"sequences": 5},
        blur_sum={"reads_on_blur_default_vote3": 0},
        swap_sum={"swap_same_size_detected": True},
        cell_sum={"example_1_s3_smallest_ge95_px": 24},
        tilt_sum={"pitch_max_deg_ge95": 45},
        occ_sum={"all_25pct_stay_in_track_100pct": True},
        light_sum={"adaptive_default": {"size_correct": 7}},
        perf={"static_in_memory": {"meets_15fps_median": True}},
    )
    assert summary["config"]["state_sequence"] == ["SEARCH", "LOCK", "READ", "TRACK", "LOST"]
    assert summary["static"]["all_under_20pct"] is True
    assert any("0/10" in note for note in summary["honest_notes"])
