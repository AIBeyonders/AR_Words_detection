"""Tests for T5 experiment runner helpers and summary schema."""

from __future__ import annotations

import numpy as np

from ar_wordsearch.search import SearchResult, WordLocation
from experiments import run_t5_experiments as runner


def test_word_statuses_formats_found_doubt_and_missing():
    sr = SearchResult(
        words=(
            WordLocation(word="CAT", found=True, cells=((0, 0), (0, 1), (0, 2))),
            WordLocation(word="DOG", found=True, cells=((0, 3), (0, 4), (0, 5)), doubt=True),
            WordLocation(word="ROBOT", found=False),
        )
    )
    chips = runner._word_statuses(sr, {"CAT": (1, 2, 3), "DOG": (4, 5, 6)})
    assert chips == (
        ("CAT", (1, 2, 3), "found"),
        ("DOG?", (4, 5, 6), "doubt"),
        ("ROBOT", runner.MISSING_COLOR_BGR, "missing"),
    )
    assert runner._word_statuses(None, {}) == ()


def test_draw_gt_occlusion_produces_nonempty_masks():
    frame = np.full((360, 480, 3), 240, dtype=np.uint8)
    corners = np.array([[100.0, 40.0], [380.0, 40.0], [380.0, 320.0], [100.0, 320.0]])
    for case in ("hand_blob_25", "hand_blob_40", "pen_bar_stripe_25", "pen_bar_matte_25", "colored_marker_20"):
        occ, mask = runner._draw_gt_occlusion(frame, corners, case)
        assert occ.shape == frame.shape
        assert mask.shape == frame.shape[:2]
        assert int(np.count_nonzero(mask)) > 1000
        assert not np.array_equal(occ, frame)


def test_build_summary_schema():
    s = runner.build_summary(
        proj_sum={"gt_reproj_mean_px": 0.4},
        smooth_sum={"static_jitter_reduction_pct": 50.0},
        occ_sum={"mean_iou": 0.9},
        perf={"static_in_memory": {"meets_15fps_median": True}},
    )
    assert s["projection"]["gt_reproj_mean_px"] == 0.4
    assert any("0/10" in note for note in s["honest_notes"])
