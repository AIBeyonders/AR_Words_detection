"""Tests for the on-frame HUD renderer."""

from __future__ import annotations

import numpy as np

from ar_wordsearch.hud import HudInfo, render_hud


def test_render_hud_returns_new_image_and_leaves_input_untouched():
    frame = np.full((360, 640, 3), 200, dtype=np.uint8)
    before = frame.copy()
    info = HudInfo(
        fps_instant=30.0,
        fps_median=29.5,
        frame_ms=33.4,
        stage_ms={"read": 0.2, "preprocess": 4.1, "hud": 0.8, "display": 0.3},
        source_label="camera:0",
        filter_label="gaussian(k3)",
        threshold_label="adaptive(b31,c5)",
        status_message="Saved snap_001_20261224_150000.png",
    )

    out = render_hud(frame, info)

    assert out.shape == frame.shape
    assert out.dtype == frame.dtype
    np.testing.assert_array_equal(frame, before)
    assert not np.array_equal(out, before)


def test_render_hud_handles_missing_stats_paused_and_debug():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    info = HudInfo(
        fps_instant=None,
        fps_median=None,
        frame_ms=None,
        paused=True,
        debug=True,
    )
    out = render_hud(frame, info)
    assert out.shape == frame.shape


def test_render_hud_grayscale_input_returns_bgr():
    frame = np.zeros((120, 160), dtype=np.uint8)
    out = render_hud(frame, HudInfo())
    assert out.shape == (120, 160, 3)


def test_render_hud_tiny_and_odd_sizes_do_not_crash():
    for shape in ((12, 20, 3), (30, 50, 3), (48, 64, 3)):
        frame = np.zeros(shape, dtype=np.uint8)
        out = render_hud(frame, HudInfo(status_message="Saved", paused=True))
        assert out.shape == shape


def test_render_hud_bottom_status_bar_draws_word_chips():
    frame = np.full((360, 640, 3), 220, dtype=np.uint8)
    before = frame.copy()
    info = HudInfo(
        fps_median=24.0,
        state_label="T4 TRACK 10x10 2/3w",
        bar_state_label="TRACK",
        word_statuses=(
            ("CAMERA", (255, 215, 45), "found"),
            ("KERNEL?", (0, 145, 255), "doubt"),
            ("ROBOT", (105, 105, 195), "missing"),
        ),
        status_message="Saved snap",
    )
    out = render_hud(frame, info)
    np.testing.assert_array_equal(frame, before)
    assert out.shape == frame.shape
    # Bottom status bar darkens the lower strip.
    assert float(out[-20:, :, :].mean()) < float(before[-20:, :, :].mean()) - 50.0
