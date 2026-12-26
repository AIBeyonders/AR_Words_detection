"""Tests for the unified VideoSource (camera, video file, image folder)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch import video_source as vs
from ar_wordsearch.video_source import VideoSource, VideoSourceError


# --------------------------------------------------------------------- helpers
def _solid_image(color_bgr: tuple[int, int, int], size: tuple[int, int] = (30, 20)) -> np.ndarray:
    width, height = size
    return np.full((height, width, 3), color_bgr, dtype=np.uint8)


def _write_image(path: Path, image: np.ndarray) -> None:
    assert cv2.imwrite(str(path), image)


class FakeCapture:
    """Minimal stand-in for ``cv2.VideoCapture``."""

    def __init__(self, *, opened: bool = True, frames: list[np.ndarray] | None = None):
        self.opened = opened
        self.frames = list(frames or [])
        self.set_calls: list[tuple[int, float]] = []
        self.props: dict[int, float] = {}
        self.released = False
        self.release_count = 0

    def isOpened(self) -> bool:  # noqa: N802 - OpenCV API
        return self.opened

    def set(self, prop: int, value: float) -> bool:
        self.set_calls.append((prop, value))
        self.props[prop] = value
        return True

    def get(self, prop: int) -> float:
        return self.props.get(prop, 0.0)

    def read(self):
        if self.frames:
            return True, self.frames.pop(0)
        return False, None

    def release(self) -> None:
        self.released = True
        self.release_count += 1


# --------------------------------------------------------------- image folders
def test_image_folder_sorted_order_and_loops_by_default(tmp_path: Path):
    red = _solid_image((0, 0, 255))
    green = _solid_image((0, 255, 0))
    blue = _solid_image((255, 0, 0))
    # Written out of order and with a non-image file that must be ignored.
    _write_image(tmp_path / "b.png", green)
    _write_image(tmp_path / "a.png", red)
    _write_image(tmp_path / "c.png", blue)
    (tmp_path / "notes.txt").write_text("ignore me")

    with VideoSource(tmp_path) as source:
        assert source.kind == "image_folder"
        assert source.is_live is False
        assert source.image_count == 3
        assert source.fps_hint is None

        colors = []
        for _ in range(5):
            ok, frame = source.read()
            assert ok and frame is not None
            colors.append(tuple(int(v) for v in frame[0, 0]))

    assert colors == [
        (0, 0, 255),  # a.png
        (0, 255, 0),  # b.png
        (255, 0, 0),  # c.png
        (0, 0, 255),  # wraps to a.png
        (0, 255, 0),  # b.png
    ]


def test_image_folder_loop_false_stops_at_end(tmp_path: Path):
    for name in ("1.png", "2.png"):
        _write_image(tmp_path / name, _solid_image((10, 20, 30)))

    with VideoSource(tmp_path, loop=False) as source:
        for _ in range(2):
            ok, frame = source.read()
            assert ok and frame is not None
        ok, frame = source.read()
        assert ok is False
        assert frame is None


def test_image_folder_empty_raises(tmp_path: Path):
    (tmp_path / "readme.txt").write_text("no images here")
    with pytest.raises(VideoSourceError, match="No image files found"):
        VideoSource(tmp_path)


def test_missing_path_raises(tmp_path: Path):
    with pytest.raises(VideoSourceError, match="Source not found"):
        VideoSource(tmp_path / "does_not_exist.mp4")


def test_single_image_file_gives_clear_error(tmp_path: Path):
    image_path = tmp_path / "sheet.png"
    _write_image(image_path, _solid_image((1, 2, 3)))
    with pytest.raises(VideoSourceError, match="parent directory"):
        VideoSource(image_path)


# --------------------------------------------------------------------- mirror
def test_mirror_flips_frames(tmp_path: Path):
    original = np.zeros((10, 20, 3), dtype=np.uint8)
    original[:, :10] = (255, 0, 0)  # left half blue
    original[:, 10:] = (0, 255, 0)  # right half green
    _write_image(tmp_path / "frame.png", original)

    with VideoSource(tmp_path, mirror=True) as source:
        ok, frame = source.read()
        assert ok and frame is not None
        np.testing.assert_array_equal(frame, np.flip(original, axis=1))
        # First column is now green (was right half before flip).
        assert tuple(frame[0, 0]) == (0, 255, 0)


# ----------------------------------------------------------------- video files
def _write_test_video(path: Path, colors: list[tuple[int, int, int]], size: tuple[int, int] = (64, 48)) -> int:
    width, height = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (width, height))
    if not writer.isOpened():
        pytest.skip("MJPG VideoWriter is not available in this OpenCV build")
    for color in colors:
        writer.write(_solid_image(color, size=size))
    writer.release()
    return len(colors)


def test_video_file_reads_frames_then_eof(tmp_path: Path):
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]
    video_path = tmp_path / "clip.avi"
    _write_test_video(video_path, colors)

    with VideoSource(video_path, loop=False) as source:
        assert source.kind == "video_file"
        assert source.is_live is False
        assert source.fps_hint == pytest.approx(10.0, abs=0.5)
        for _ in colors:
            ok, frame = source.read()
            assert ok and frame is not None
            assert frame.shape == (48, 64, 3)
        assert source.read() == (False, None)


def test_video_file_loop_wraps_to_first_frame(tmp_path: Path):
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]
    video_path = tmp_path / "clip.avi"
    _write_test_video(video_path, colors)

    with VideoSource(video_path, loop=True) as source:
        ok, first = source.read()
        assert ok and first is not None
        for _ in range(len(colors) - 1):  # consume remaining frames, ending at EOF
            ok, _ = source.read()
            assert ok
        ok, wrapped = source.read()
        assert ok and wrapped is not None
        # MJPG is lossy, so compare mean colour rather than exact pixels.
        assert np.abs(wrapped.astype(np.int16) - first.astype(np.int16)).mean() < 25


def test_missing_video_like_path_raises(tmp_path: Path):
    with pytest.raises(VideoSourceError, match="Source not found"):
        VideoSource(str(tmp_path / "missing.avi"))


# -------------------------------------------------------- release / lifecycle
def test_release_is_idempotent_and_blocks_reads(tmp_path: Path):
    _write_image(tmp_path / "a.png", _solid_image((5, 6, 7)))
    source = VideoSource(tmp_path)
    source.release()
    source.release()  # must not raise
    with pytest.raises(VideoSourceError, match="released"):
        source.read()


def test_context_manager_releases_capture(monkeypatch):
    fake = FakeCapture(frames=[_solid_image((1, 1, 1))])
    monkeypatch.setattr(vs, "_create_capture", lambda _source: fake)

    with VideoSource("0", warmup_frames=0) as source:
        ok, frame = source.read()
        assert ok and frame is not None
    assert fake.released is True
    assert fake.release_count == 1


# --------------------------------------------------------------------- camera
def test_camera_requests_resolution_and_discards_warmup_frames(monkeypatch):
    frames = [_solid_image((i, i, i)) for i in range(8)]
    fake = FakeCapture(frames=frames)
    fake.props[cv2.CAP_PROP_FPS] = 30.0
    created: list[int | str] = []

    def factory(src):
        created.append(src)
        return fake

    monkeypatch.setattr(vs, "_create_capture", factory)

    with VideoSource("2", width=1280, height=720, warmup_frames=3) as source:
        assert created == [2]  # digit string parsed to camera index
        assert source.kind == "camera"
        assert source.is_live is True
        assert source.fps_hint == 30.0
        # Default MJPG must be requested before width/height (UVC ordering).
        assert fake.set_calls == [
            (cv2.CAP_PROP_FOURCC, float(cv2.VideoWriter_fourcc(*"MJPG"))),
            (cv2.CAP_PROP_FRAME_WIDTH, 1280),
            (cv2.CAP_PROP_FRAME_HEIGHT, 720),
        ]

        ok, frame = source.read()
        assert ok and frame is not None
        # Frames 0,1,2 were discarded as warmup; first returned frame is index 3.
        assert int(frame[0, 0, 0]) == 3

        ok, frame = source.read()
        assert ok and frame is not None
        assert int(frame[0, 0, 0]) == 4


def test_camera_fourcc_none_keeps_default_format(monkeypatch):
    fake = FakeCapture(frames=[_solid_image((1, 2, 3))])
    monkeypatch.setattr(vs, "_create_capture", lambda _source: fake)
    with VideoSource(0, warmup_frames=0, width=640, height=480, fourcc=None):
        props = [prop for prop, _ in fake.set_calls]
        assert cv2.CAP_PROP_FOURCC not in props
        assert props == [cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT]


def test_camera_open_failure_raises(monkeypatch):
    monkeypatch.setattr(vs, "_create_capture", lambda _source: FakeCapture(opened=False))
    with pytest.raises(VideoSourceError, match="Could not open camera"):
        VideoSource(0)


def test_camera_no_frames_during_warmup_raises(monkeypatch):
    fake = FakeCapture(frames=[])
    monkeypatch.setattr(vs, "_create_capture", lambda _source: fake)
    with pytest.raises(VideoSourceError, match="returned no frames"):
        VideoSource(0, warmup_frames=3)
    assert fake.released is True


def test_camera_read_failure_returns_false(monkeypatch):
    fake = FakeCapture(frames=[_solid_image((9, 9, 9))])
    monkeypatch.setattr(vs, "_create_capture", lambda _source: fake)
    with VideoSource(0, warmup_frames=0) as source:
        ok, frame = source.read()
        assert ok and frame is not None
        assert source.read() == (False, None)


def test_camera_fourcc_requested(monkeypatch):
    fake = FakeCapture(frames=[_solid_image((1, 2, 3))])
    monkeypatch.setattr(vs, "_create_capture", lambda _source: fake)
    with VideoSource(0, warmup_frames=0, fourcc="YUYV"):
        fourcc_calls = [
            (prop, value)
            for prop, value in fake.set_calls
            if prop == cv2.CAP_PROP_FOURCC
        ]
        assert fourcc_calls == [
            (cv2.CAP_PROP_FOURCC, float(cv2.VideoWriter_fourcc(*"YUYV")))
        ]
        props = [prop for prop, _ in fake.set_calls]
        assert props.index(cv2.CAP_PROP_FOURCC) < props.index(
            cv2.CAP_PROP_FRAME_WIDTH
        )
        assert vs.DEFAULT_CAMERA_FOURCC == "MJPG"


def test_invalid_arguments_rejected(tmp_path: Path):
    with pytest.raises(VideoSourceError, match="Camera index"):
        VideoSource(-1)
    with pytest.raises(VideoSourceError, match="positive"):
        VideoSource(0, width=0)
    with pytest.raises(VideoSourceError, match="4 characters"):
        VideoSource(0, fourcc="MJ")
    with pytest.raises(VideoSourceError, match="Source is empty"):
        VideoSource("   ")
