"""Unified video input: camera, video file, or image folder behind one interface.

All sources return BGR frames through ``read()``. When ``mirror=True`` the frame is
flipped horizontally at the source so every downstream stage sees one geometry.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
CAMERA_WARMUP_FRAMES = 5
# Default camera pixel format: requesting MJPG before resolution makes UVC
# webcams expose full 1280x720 (instead of falling back to 640x480 YUYV).
# Pass ``fourcc=None`` to leave the camera's default format untouched.
DEFAULT_CAMERA_FOURCC = "MJPG"


class VideoSourceError(RuntimeError):
    """Raised when a source cannot be opened, validated, or read."""


def _positive_or_none(value: float) -> float | None:
    try:
        return float(value) if value and value > 0 else None
    except (TypeError, ValueError):
        return None


def _create_capture(source: int | str) -> cv2.VideoCapture:  # pragma: no cover - thin wrapper
    return cv2.VideoCapture(source)


class VideoSource:
    """One interface over camera indices, video files, and image directories.

    Parameters
    ----------
    source:
        ``int`` (or digit-only ``str``) for a camera index; a path to a video file;
        or a directory containing images (read in sorted filename order).
    mirror:
        If True, every returned frame is horizontally flipped.
    width, height:
        Requested camera capture resolution (default 1280x720 per the project spec).
    warmup_frames:
        Camera frames to discard after opening so auto-exposure settles.
        ``None`` uses :data:`CAMERA_WARMUP_FRAMES`.
    loop:
        ``True`` loops at the end; ``False`` returns ``(False, None)``.
        ``None`` = auto: image folders loop, video files stop at EOF, cameras never loop.
    fourcc:
        Optional 4-character FOURCC requested for cameras (default ``"MJPG"``,
        requested before the capture resolution so UVC cameras expose
        1280x720).  Pass ``None`` to leave the camera's default format.
    """

    def __init__(
        self,
        source: int | str | Path,
        *,
        mirror: bool = False,
        width: int = 1280,
        height: int = 720,
        warmup_frames: int | None = None,
        loop: bool | None = None,
        fourcc: str | None = DEFAULT_CAMERA_FOURCC,
    ) -> None:
        if isinstance(source, bool):
            raise VideoSourceError("Source must be a camera index, video file, or image folder.")
        if width <= 0 or height <= 0:
            raise VideoSourceError(f"Capture size must be positive, got {width}x{height}.")
        if warmup_frames is not None and warmup_frames < 0:
            raise VideoSourceError(f"warmup_frames must be >= 0, got {warmup_frames}.")
        if fourcc is not None and len(fourcc) != 4:
            raise VideoSourceError(f"fourcc must be 4 characters, got {fourcc!r}.")

        self._mirror = bool(mirror)
        self._width = int(width)
        self._height = int(height)
        self._warmup_frames = warmup_frames
        self._fourcc = fourcc
        self._loop_arg = loop

        self._capture: cv2.VideoCapture | None = None
        self._released = False
        self._fps_hint: float | None = None
        self._image_paths: list[Path] = []
        self._image_index = 0
        self._loop = False

        resolved = self._resolve_source(source)
        if isinstance(resolved, int):
            self._kind = "camera"
            self._name = f"camera:{resolved}"
            self._open_camera(resolved)
        elif resolved.is_dir():
            self._kind = "image_folder"
            self._name = str(resolved)
            self._open_image_folder(resolved)
        else:
            self._kind = "video_file"
            self._name = str(resolved)
            self._open_video_file(resolved)

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _resolve_source(source: int | str | Path) -> int | Path:
        if isinstance(source, int):
            if source < 0:
                raise VideoSourceError(f"Camera index must be >= 0, got {source}.")
            return source
        if isinstance(source, (str, Path)):
            if isinstance(source, Path):
                path = source.expanduser()
                if not path.exists():
                    raise VideoSourceError(f"Source not found: {source}")
                return path
            stripped = source.strip()
            if not stripped:
                raise VideoSourceError("Source is empty.")
            if stripped.isdigit():
                return int(stripped)
            path = Path(stripped).expanduser()
            if not path.exists():
                raise VideoSourceError(f"Source not found: {source}")
            return path
        raise VideoSourceError(f"Unsupported source type: {type(source).__name__}")

    def _open_camera(self, index: int) -> None:
        cap = _create_capture(index)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            raise VideoSourceError(f"Could not open camera index {index}.")

        # Order matters on UVC cameras: selecting MJPG first lets the driver
        # accept the requested 1280x720 mode; setting size first can lock the
        # device into its default 640x480 YUYV stream.
        if self._fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self._fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)

        self._capture = cap
        self._fps_hint = _positive_or_none(cap.get(cv2.CAP_PROP_FPS))
        self._loop = False

        warmup = CAMERA_WARMUP_FRAMES if self._warmup_frames is None else int(self._warmup_frames)
        if warmup > 0:
            got_frame = False
            for _ in range(warmup):
                ok, frame = cap.read()
                if ok and frame is not None:
                    got_frame = True
            if not got_frame:
                cap.release()
                self._capture = None
                raise VideoSourceError(
                    f"Camera index {index} opened but returned no frames after {warmup} warmup attempts."
                )

    def _open_video_file(self, path: Path) -> None:
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            raise VideoSourceError(
                f"{path} is an image, not a video file. "
                "Pass its parent directory to read an image sequence."
            )
        cap = _create_capture(str(path))
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            raise VideoSourceError(f"Could not open video file: {path}")
        self._capture = cap
        self._fps_hint = _positive_or_none(cap.get(cv2.CAP_PROP_FPS))
        self._loop = bool(self._loop_arg) if self._loop_arg is not None else False

    def _open_image_folder(self, path: Path) -> None:
        files = sorted(
            p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise VideoSourceError(f"No image files found in directory: {path}")
        self._image_paths = files
        self._image_index = 0
        self._loop = bool(self._loop_arg) if self._loop_arg is not None else True

    # --------------------------------------------------------------- properties
    @property
    def kind(self) -> str:
        """One of ``"camera"``, ``"video_file"``, ``"image_folder"``."""
        return self._kind

    @property
    def name(self) -> str:
        return self._name

    @property
    def is_live(self) -> bool:
        return self._kind == "camera"

    @property
    def fps_hint(self) -> float | None:
        """Container/camera FPS hint when available, otherwise None."""
        return self._fps_hint

    @property
    def image_count(self) -> int:
        """Number of images in an image-folder source (0 for other kinds)."""
        return len(self._image_paths)

    # -------------------------------------------------------------------- read
    def read(self) -> tuple[bool, np.ndarray | None]:
        """Return ``(ok, frame)`` where frame is a BGR ``uint8`` array or None at EOF/failure."""
        if self._released:
            raise VideoSourceError("Cannot read from a released VideoSource.")

        if self._kind == "camera":
            assert self._capture is not None
            ok, frame = self._capture.read()
            if not ok or frame is None:
                return False, None
        elif self._kind == "video_file":
            ok, frame = self._read_video_frame()
            if not ok or frame is None:
                return False, None
        else:
            ok, frame = self._read_image_frame()
            if not ok or frame is None:
                return False, None

        if self._mirror:
            frame = cv2.flip(frame, 1)
        return True, frame

    def _read_video_frame(self) -> tuple[bool, np.ndarray | None]:
        assert self._capture is not None
        ok, frame = self._capture.read()
        if ok and frame is not None:
            return True, frame
        if self._loop:
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._capture.read()
            if ok and frame is not None:
                return True, frame
        return False, None

    def _read_image_frame(self) -> tuple[bool, np.ndarray | None]:
        count = len(self._image_paths)
        attempts = count
        while attempts > 0:
            if self._image_index >= count:
                if not self._loop:
                    return False, None
                self._image_index = 0
            path = self._image_paths[self._image_index]
            self._image_index += 1
            attempts -= 1
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is not None:
                return True, frame
        return False, None

    # ----------------------------------------------------------------- release
    def release(self) -> None:
        """Release the underlying capture; safe to call more than once."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self._released = True

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.release()
