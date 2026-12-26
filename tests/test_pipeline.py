"""Tests for key decoding and the LiveLoop (headless + simulated display keys)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch import pipeline as pipeline_mod
from ar_wordsearch.config import RuntimeConfig
from ar_wordsearch.pipeline import LiveLoop, decode_key
from ar_wordsearch.video_source import VideoSourceError

_ACTION_FIELDS = (
    "quit",
    "toggle_pause",
    "snapshot",
    "toggle_debug",
    "cycle_filter",
    "cycle_threshold",
    "reset_stats",
)


def _write_frames(folder: Path, count: int = 3, size: tuple[int, int] = (64, 48)) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    width, height = size
    for i in range(count):
        image = np.full((height, width, 3), 10 + 20 * i, dtype=np.uint8)
        image[:, :, 0] = 40 * i
        assert cv2.imwrite(str(folder / f"{i:02d}.png"), image)


@pytest.fixture
def fake_display(monkeypatch):
    """Replace GUI functions with a scripted key queue."""
    keys: list[int] = []
    shown: list[np.ndarray] = []

    def fake_imshow(_window: str, image: np.ndarray) -> None:
        shown.append(image.copy())

    def fake_waitkey(_delay: int) -> int:
        return keys.pop(0) if keys else -1

    monkeypatch.setattr(pipeline_mod.cv2, "imshow", fake_imshow)
    monkeypatch.setattr(pipeline_mod.cv2, "waitKey", fake_waitkey)
    monkeypatch.setattr(pipeline_mod.cv2, "destroyAllWindows", lambda: None)
    return keys, shown


# ------------------------------------------------------------------ key decode
@pytest.mark.parametrize(
    ("key", "expected_field"),
    [
        (ord("q"), "quit"),
        (ord("Q"), "quit"),
        (27, "quit"),
        (32, "toggle_pause"),
        (ord("s"), "snapshot"),
        (ord("S"), "snapshot"),
        (ord("d"), "toggle_debug"),
        (ord("f"), "cycle_filter"),
        (ord("t"), "cycle_threshold"),
        (ord("r"), "reset_stats"),
    ],
)
def test_decode_key_maps_action(key, expected_field):
    action = decode_key(key)
    assert getattr(action, expected_field) is True
    assert action.any is True
    active = [name for name in _ACTION_FIELDS if getattr(action, name)]
    assert active == [expected_field]


@pytest.mark.parametrize("key", [-1, 255, ord("z"), ord("1"), None])
def test_decode_key_ignores_unknown_codes(key):
    action = decode_key(key)
    assert action.any is False
    assert all(getattr(action, name) is False for name in _ACTION_FIELDS)


# -------------------------------------------------------------------- headless
def test_headless_run_processes_folder_and_records_stages(tmp_path: Path):
    frames_dir = tmp_path / "frames"
    _write_frames(frames_dir, 3)

    cfg = RuntimeConfig(
        source=str(frames_dir),
        no_display=True,
        loop=False,
        snapshot_dir=str(tmp_path / "snaps"),
    )
    loop = LiveLoop(cfg)
    assert loop.run() == 3
    assert loop.frames_processed == 3

    summary = loop.recorder.overall_summary()
    assert summary.frames == 3
    assert {"read", "preprocess", "detect", "hud", "display"}.issubset(summary.stages_ms)
    assert summary.frame_ms.median > 0
    assert summary.fps.median > 0
    assert loop._last_packet is not None
    assert loop._last_packet.binary is not None  # Phase 3: thresholding is active
    assert loop._last_packet.grid is not None   # T2: grid detection ran
    assert loop._last_packet.grid.found is False  # blank frames -> no grid
    assert loop._last_packet.tracking is not None
    assert loop._last_packet.tracking.state.value == "SEARCH"
    assert loop._hud_info().state_label == "T4 SEARCH NO GRID"

    # Source is released at the end of run().
    with pytest.raises(VideoSourceError):
        loop.source.read()


def test_max_frames_stops_early_on_looping_folder(tmp_path: Path):
    frames_dir = tmp_path / "frames"
    _write_frames(frames_dir, 3)

    cfg = RuntimeConfig(
        source=str(frames_dir),
        no_display=True,
        loop=True,
        max_frames=5,
        snapshot_dir=str(tmp_path / "snaps"),
    )
    loop = LiveLoop(cfg)
    assert loop.run() == 5
    assert loop.recorder.total_frames == 5


def test_timing_log_written_to_nested_path(tmp_path: Path):
    frames_dir = tmp_path / "frames"
    _write_frames(frames_dir, 2)
    log_path = tmp_path / "reports" / "nested" / "timings.json"

    cfg = RuntimeConfig(
        source=str(frames_dir),
        no_display=True,
        loop=False,
        snapshot_dir=str(tmp_path / "snaps"),
        log_timings=str(log_path),
    )
    loop = LiveLoop(cfg)
    assert loop.run() == 2

    data = json.loads(log_path.read_text(encoding="utf-8"))
    assert data["frames_processed"] == 2
    assert data["source"]["kind"] == "image_folder"
    assert data["source"]["is_live"] is False
    assert data["config"]["downscale"] == 0.5
    assert "opencv" in data["environment"]
    assert data["overall"]["fps"]["median"] > 0
    assert data["overall"]["stages_ms"]["preprocess"]["median"] >= 0
    assert data["rolling"]["frames"] == 2


# ------------------------------------------------------------- simulated keys
def test_snapshot_key_saves_raw_frame_and_manifest(tmp_path: Path, fake_display):
    keys, shown = fake_display
    frames_dir = tmp_path / "frames"
    _write_frames(frames_dir, 2)
    keys[:] = [ord("s"), ord("q")]

    snaps = tmp_path / "snaps"
    cfg = RuntimeConfig(source=str(frames_dir), loop=False, snapshot_dir=str(snaps))
    loop = LiveLoop(cfg, display=True)
    frames = loop.run()

    assert frames == 2  # frame 0 = snapshot, frame 1 = quit
    assert len(shown) == 2
    assert loop.snapshot_manager.count == 1
    entry = loop.snapshot_manager.entries[0]
    assert entry["file"].startswith("snap_001_")
    assert entry["frame_index"] == 0
    assert entry["source"] == str(frames_dir)
    assert entry["source_kind"] == "image_folder"
    assert entry["config"]["filter"] == "median"
    assert entry["config"]["threshold"] == "adaptive"
    assert entry["config"]["grid_cell_px"] == 64

    saved = cv2.imread(str(snaps / entry["file"]))
    raw = cv2.imread(str(frames_dir / "00.png"))
    np.testing.assert_array_equal(saved, raw)  # raw frame, no HUD baked in


def test_pause_resume_and_quit_keys(tmp_path: Path, fake_display):
    keys, shown = fake_display
    frames_dir = tmp_path / "frames"
    _write_frames(frames_dir, 3)
    keys[:] = [ord(" "), ord(" "), ord("q")]

    cfg = RuntimeConfig(
        source=str(frames_dir),
        loop=False,
        snapshot_dir=str(tmp_path / "snaps"),
    )
    loop = LiveLoop(cfg, display=True)
    frames = loop.run()

    # frame0 shown -> Space pauses; paused loop -> Space resumes; frame1 -> q quits.
    assert frames == 2
    assert loop.recorder.total_frames == 2
    assert len(shown) == 3  # frame0, paused frame, frame1


def test_snapshot_key_works_while_paused(tmp_path: Path, fake_display):
    keys, shown = fake_display
    frames_dir = tmp_path / "frames"
    _write_frames(frames_dir, 3)
    keys[:] = [ord(" "), ord("s"), ord("q")]

    cfg = RuntimeConfig(
        source=str(frames_dir),
        loop=False,
        snapshot_dir=str(tmp_path / "snaps"),
    )
    loop = LiveLoop(cfg, display=True)
    frames = loop.run()

    assert frames == 1
    assert loop.snapshot_manager.count == 1
    assert loop.snapshot_manager.entries[0]["frame_index"] == 0
    assert len(shown) == 3  # frame0, paused (snapshot), paused (quit)


def test_filter_and_threshold_toggle_keys_update_snapshot_config(tmp_path: Path, fake_display):
    keys, _shown = fake_display
    frames_dir = tmp_path / "frames"
    _write_frames(frames_dir, 3)
    keys[:] = [ord("f"), ord("t"), ord("s")]

    cfg = RuntimeConfig(
        source=str(frames_dir),
        loop=False,
        snapshot_dir=str(tmp_path / "snaps"),
        filter_name="gaussian",
        threshold_mode="adaptive",
    )
    loop = LiveLoop(cfg, display=True)
    frames = loop.run()

    assert frames == 3
    entry = loop.snapshot_manager.entries[0]
    assert entry["frame_index"] == 2
    assert entry["config"]["filter"] == "median"   # gaussian -> median
    assert entry["config"]["threshold"] == "otsu"  # adaptive -> otsu


def test_reset_stats_key_clears_recorded_frames(tmp_path: Path, fake_display):
    keys, _shown = fake_display
    frames_dir = tmp_path / "frames"
    _write_frames(frames_dir, 2)
    keys[:] = [ord("r"), ord("q")]

    cfg = RuntimeConfig(
        source=str(frames_dir),
        loop=False,
        snapshot_dir=str(tmp_path / "snaps"),
    )
    loop = LiveLoop(cfg, display=True)
    frames = loop.run()

    assert frames == 2
    # Frame 0 pressed r (reset, not recorded); frame 1 pressed q (recorded once).
    assert loop.recorder.total_frames == 1


def test_debug_key_toggles_view_without_crashing(tmp_path: Path, fake_display):
    keys, shown = fake_display
    frames_dir = tmp_path / "frames"
    _write_frames(frames_dir, 3)
    keys[:] = [ord("d"), ord("d"), ord("q")]

    cfg = RuntimeConfig(
        source=str(frames_dir),
        loop=False,
        snapshot_dir=str(tmp_path / "snaps"),
    )
    loop = LiveLoop(cfg, display=True)
    frames = loop.run()

    assert frames == 3
    assert loop._debug is False  # toggled on then off
    assert len(shown) == 3


# ------------------------------------------------------------ T2 integration
def _write_grid_frame(
    path: Path,
    rows: int = 4,
    cols: int = 6,
    letters: list[str] | None = None,
) -> None:
    rng = np.random.default_rng(5)
    cell, frame, margin = 64, 8, 60
    inner_w, inner_h = cols * cell, rows * cell
    width = inner_w + 2 * frame + 2 * margin
    height = inner_h + 2 * frame + 2 * margin
    image = np.full((height, width), 255, dtype=np.uint8)
    cv2.rectangle(
        image,
        (margin, margin),
        (margin + inner_w + 2 * frame - 1, margin + inner_h + 2 * frame - 1),
        0,
        -1,
    )
    ix, iy = margin + frame, margin + frame
    cv2.rectangle(image, (ix, iy), (ix + inner_w - 1, iy + inner_h - 1), 255, -1)
    for row in range(rows):
        for col in range(cols):
            if letters is not None:
                letter = letters[row][col]
            else:
                letter = chr(ord("A") + int(rng.integers(0, 26)))
            (lw, lh), _ = cv2.getTextSize(letter, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 2)
            cx = ix + (col + 0.5) * cell
            cy = iy + (row + 0.5) * cell
            cv2.putText(
                image,
                letter,
                (int(cx - lw / 2), int(cy + lh / 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                0,
                2,
                cv2.LINE_AA,
            )
    assert cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))


def test_pipeline_detects_grid_updates_hud_and_draws_debug_overlay(
    tmp_path: Path, fake_display
):
    keys, shown = fake_display
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    _write_grid_frame(frames_dir / "00.png")
    keys[:] = [ord("q")]

    cfg = RuntimeConfig(
        source=str(frames_dir),
        loop=False,
        debug=True,
        snapshot_dir=str(tmp_path / "snaps"),
    )
    loop = LiveLoop(cfg, display=True)
    assert loop.run() == 1

    packet = loop._last_packet
    assert packet is not None and packet.grid is not None
    assert packet.grid.found is True
    assert (packet.grid.rows, packet.grid.cols) == (4, 6)
    assert loop._hud_info().state_label == "T4 SEARCH 4x6"
    assert len(shown) == 1
    # Debug view renders the binary mask plus the drawn grid and tracking overlays.
    debug_view = loop._view_for(packet)
    assert debug_view.ndim == 3
    assert debug_view.shape[2] == 3
    assert "detect" in loop.recorder.overall_summary().stages_ms


# ------------------------------------------------------------ T3/T4 integration
def _write_static_grid_sequence(
    folder: Path,
    count: int = 5,
    *,
    rows: int = 4,
    cols: int = 6,
    letters: list[str] | None = None,
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    first = folder / "00.png"
    _write_grid_frame(first, rows=rows, cols=cols, letters=letters)
    raw = first.read_bytes()
    for index in range(1, count):
        (folder / f"{index:02d}.png").write_bytes(raw)


def test_pipeline_reads_letters_and_searches_words_with_orientation(
    tmp_path: Path, fake_display
):
    keys, _shown = fake_display
    frames_dir = tmp_path / "frames"
    _write_static_grid_sequence(
        frames_dir,
        count=6,
        letters=["CATDOG", "ABCDEF", "GHIJKL", "MNOPQR"],
    )
    words = tmp_path / "words.txt"
    words.write_text("CAT\nDOG\nABCDEF\nNOPE\n", encoding="utf-8")
    keys[:] = [-1, -1, -1, -1, -1, ord("q")]

    cfg = RuntimeConfig(
        source=str(frames_dir),
        words_path=str(words),
        loop=False,
        snapshot_dir=str(tmp_path / "snaps"),
    )
    loop = LiveLoop(cfg, display=True)
    assert loop.words == ("CAT", "DOG", "ABCDEF", "NOPE")
    assert loop.run() == 6

    packet = loop._last_packet
    assert packet is not None and packet.grid is not None
    assert packet.tracking is not None and packet.tracking.state.value == "TRACK"
    assert loop.tracking.full_detection_count == 1
    assert loop.tracking.search_run_count == 1
    assert packet.letters is not None
    assert packet.letters.rotation_deg == 0
    assert packet.letters.letter_rows == [
        "CATDOG",
        "ABCDEF",
        "GHIJKL",
        "MNOPQR",
    ]
    assert packet.search is not None
    assert packet.search.orientation_deg == 0
    assert (packet.search.total_words, packet.search.found_count) == (4, 3)
    assert packet.search.word("CAT").cells == ((0, 0), (0, 1), (0, 2))
    assert packet.search.word("NOPE").found is False
    assert loop._hud_info().state_label == "T4 TRACK 4x6 3/4w"

    stages = loop.recorder.overall_summary().stages_ms
    assert {"track", "detect", "letters", "search", "ar"}.issubset(stages)
    assert packet.ar is not None and packet.ar.projected is True
    assert loop.ar_projector.cache.redraw_count == 1
    assert loop.ar_projector.cache.cache_hit_count >= 1
    view = loop._view_for(packet)
    assert not np.array_equal(view, packet.raw)  # AR lines drawn on live frame
    snap_cfg = loop._snapshot_config()
    assert snap_cfg["words_path"] == str(words)
    assert snap_cfg["tolerant_search"] is True
    assert snap_cfg["vote_frames"] == cfg.vote_frames
    assert snap_cfg["redetect_interval"] == cfg.redetect_interval
    assert snap_cfg["blur_threshold"] == cfg.blur_threshold
    assert snap_cfg["stable_motion_px"] == cfg.stable_motion_px
    assert snap_cfg["verify_every"] == cfg.verify_every
    assert snap_cfg["smooth_pose"] == cfg.smooth_pose
    assert snap_cfg["smooth_alpha"] == cfg.smooth_alpha
    assert snap_cfg["occlusion_mask"] == cfg.occlusion_mask


def test_pipeline_without_words_still_reads_letters_but_skips_search(
    tmp_path: Path, fake_display
):
    keys, _shown = fake_display
    frames_dir = tmp_path / "frames"
    _write_static_grid_sequence(
        frames_dir,
        count=5,
        letters=["CATDOG", "ABCDEF", "GHIJKL", "MNOPQR"],
    )
    keys[:] = [-1, -1, -1, -1, ord("q")]

    cfg = RuntimeConfig(source=str(frames_dir), loop=False, snapshot_dir=str(tmp_path / "snaps"))
    loop = LiveLoop(cfg, display=True)
    assert loop.words == ()
    assert loop.run() == 5

    packet = loop._last_packet
    assert packet is not None
    assert packet.tracking is not None and packet.tracking.state.value == "TRACK"
    assert packet.letters is not None and packet.letters.letter_rows[0] == "CATDOG"
    assert packet.search is None
    assert loop._hud_info().state_label == "T4 TRACK 4x6"


def test_pipeline_no_tolerant_disables_tolerant_search(tmp_path: Path, fake_display):
    keys, _shown = fake_display
    frames_dir = tmp_path / "frames"
    _write_static_grid_sequence(
        frames_dir,
        count=5,
        letters=["CATDOG", "ABCDEF", "GHIJKL", "MNOPQR"],
    )
    words = tmp_path / "words.txt"
    words.write_text("CAT\nNOPE\n", encoding="utf-8")
    keys[:] = [-1, -1, -1, -1, ord("q")]

    cfg = RuntimeConfig(
        source=str(frames_dir),
        words_path=str(words),
        tolerant_search=False,
        loop=False,
        snapshot_dir=str(tmp_path / "snaps"),
    )
    loop = LiveLoop(cfg, display=True)
    assert loop.run() == 5
    packet = loop._last_packet
    assert packet is not None and packet.search is not None
    assert packet.search.tolerant_enabled is False
    assert packet.search.found_count == 1
    assert loop._snapshot_config()["tolerant_search"] is False


def test_live_like_far_example2_reaches_track_with_ar_overlays(tmp_path: Path):
    """Regression: 640x480 far sheet (native ~28 px cells) must not stall in LOCK."""
    from ar_wordsearch.grid import detect_grid
    from ar_wordsearch.preprocess import preprocess_frame
    from ar_wordsearch.tracking import TrackerState

    repo_root = Path(__file__).resolve().parents[1]
    sheet = cv2.imread(str(repo_root / "Examples" / "example_2.jpg"))
    assert sheet is not None
    sheet_pkt = preprocess_frame(sheet, index=0, detect_scale=0.5)
    sheet_det = detect_grid(
        sheet_pkt.gray,
        raw_gray=sheet_pkt.raw_gray,
        detect_input=sheet_pkt.detect_input,
        detect_scale=0.5,
    )
    assert sheet_det.found and sheet_det.corners is not None
    target = np.float32(
        [[160.5, 68.5], [479.0, 73.0], [477.6, 423.9], [162.0, 428.4]]
    )
    homography = cv2.getPerspectiveTransform(
        sheet_det.corners.astype(np.float32), target
    )
    live_like = cv2.warpPerspective(
        sheet,
        homography,
        (640, 480),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    assert live_like.shape == (480, 640, 3)

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    assert cv2.imwrite(str(frames_dir / "00.png"), live_like)
    words = tmp_path / "words.txt"
    words.write_text((repo_root / "Examples" / "words.txt").read_text(encoding="utf-8"))

    cfg = RuntimeConfig(
        source=str(frames_dir),
        words_path=str(words),
        no_display=True,
        loop=True,
        max_frames=12,
        snapshot_dir=str(tmp_path / "snaps"),
    )
    loop = LiveLoop(cfg)
    assert loop.run() == 12
    assert loop.tracking.state == TrackerState.TRACK
    assert loop.tracking.full_detection_count <= 2
    packet = loop._last_packet
    assert packet is not None
    assert packet.letters is not None
    assert packet.search is not None
    assert packet.tracking is not None
    assert packet.tracking.state == TrackerState.TRACK
    assert packet.search.found_count == 8  # 8 words present; ROBOT is absent
    # Grid and AR overlay projected onto the raw 640x480 frame with found chips.
    assert packet.ar is not None
    assert packet.ar.projected is True
    assert len(packet.ar.word_colors) == 9
    assert {w.word for w in packet.search.words if w.found} == set(
        packet.ar.word_colors
    ) - {"ROBOT"}
    hud = loop._hud_info()
    assert hud.state_label.startswith("T4 TRACK")
    assert any(kind == "found" for _word, _col, kind in hud.word_statuses)


def test_pipeline_frame0_defers_letters_and_search_until_locked_and_voted(
    tmp_path: Path, fake_display
):
    keys, _shown = fake_display
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    _write_grid_frame(
        frames_dir / "00.png",
        letters=["CATDOG", "ABCDEF", "GHIJKL", "MNOPQR"],
    )
    words = tmp_path / "words.txt"
    words.write_text("CAT\n", encoding="utf-8")
    keys[:] = [ord("q")]

    cfg = RuntimeConfig(
        source=str(frames_dir),
        words_path=str(words),
        loop=False,
        snapshot_dir=str(tmp_path / "snaps"),
    )
    loop = LiveLoop(cfg, display=True)
    assert loop.run() == 1
    packet = loop._last_packet
    assert packet is not None and packet.grid is not None and packet.grid.found is True
    assert packet.tracking is not None and packet.tracking.state.value == "SEARCH"
    assert packet.letters is None
    assert packet.search is None
    assert loop._hud_info().state_label == "T4 SEARCH 4x6"
