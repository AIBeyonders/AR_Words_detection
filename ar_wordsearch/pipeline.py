"""Live video processing loop: source -> preprocess -> detect -> HUD -> display + controls."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import cv2

from .config import FILTER_CHOICES, THRESHOLD_CHOICES, RuntimeConfig
from .grid import draw_grid_overlay
from .hud import HudInfo, render_hud
from .overlay import ARProjector, MISSING_COLOR_BGR, word_color
from .packet import FramePacket
from .preprocess import preprocess_frame
from .search import load_words
from .snapshots import SnapshotError, SnapshotManager
from .timing import (
    StageTimer,
    TimingRecorder,
    TimingSummary,
    build_timing_report,
    write_json,
)
from .tracking import (
    TrackerState,
    TrackingController,
    draw_tracking_overlay,
)
from .video_source import VideoSource

STATUS_TTL_SECONDS = 2.5

_QUIT_KEYS = frozenset({ord("q"), ord("Q"), 27})
_PAUSE_KEYS = frozenset({ord(" ")})
_SNAPSHOT_KEYS = frozenset({ord("s"), ord("S")})
_DEBUG_KEYS = frozenset({ord("d"), ord("D")})
_FILTER_KEYS = frozenset({ord("f"), ord("F")})
_THRESHOLD_KEYS = frozenset({ord("t"), ord("T")})
_RESET_KEYS = frozenset({ord("r"), ord("R")})


@dataclass(frozen=True)
class KeyAction:
    quit: bool = False
    toggle_pause: bool = False
    snapshot: bool = False
    toggle_debug: bool = False
    cycle_filter: bool = False
    cycle_threshold: bool = False
    reset_stats: bool = False

    @property
    def any(self) -> bool:
        return (
            self.quit
            or self.toggle_pause
            or self.snapshot
            or self.toggle_debug
            or self.cycle_filter
            or self.cycle_threshold
            or self.reset_stats
        )


def decode_key(key: int | None) -> KeyAction:
    """Map an OpenCV ``waitKey`` code to a :class:`KeyAction` (pure function)."""
    if key is None or key < 0:
        return KeyAction()
    return KeyAction(
        quit=key in _QUIT_KEYS,
        toggle_pause=key in _PAUSE_KEYS,
        snapshot=key in _SNAPSHOT_KEYS,
        toggle_debug=key in _DEBUG_KEYS,
        cycle_filter=key in _FILTER_KEYS,
        cycle_threshold=key in _THRESHOLD_KEYS,
        reset_stats=key in _RESET_KEYS,
    )


class LiveLoop:
    """Interactive loop that reads, preprocesses, tracks/reads the grid, draws the HUD and handles keys.

    T5 stage timing names: ``read``, ``preprocess``, ``track``, ``detect``,
    ``letters``, ``search``, ``ar``, ``hud``, ``display``
    (``detect``/``letters``/``search`` run only in the state-machine steps that
    need them, plus ``snapshot`` on demand).
    """

    def __init__(
        self,
        config: RuntimeConfig,
        *,
        source: VideoSource | None = None,
        display: bool | None = None,
        window_name: str = "AR Word Search - T5",
    ) -> None:
        config.validate()
        self.config = config
        self.window_name = window_name
        self.words: tuple[str, ...] = (
            tuple(load_words(config.words_path)) if config.words_path else ()
        )
        self.tracking = TrackingController(config, self.words)
        self.ar_projector = ARProjector(config)
        self.display = (not config.no_display) if display is None else bool(display)
        self.source = source if source is not None else VideoSource(
            config.source,
            mirror=config.mirror,
            width=config.width,
            height=config.height,
            warmup_frames=config.warmup_frames,
            loop=config.loop,
        )
        self.recorder = TimingRecorder(window=60)
        self.snapshot_manager = SnapshotManager(config.snapshot_dir)
        self.frames_processed = 0
        self.summary: TimingSummary = self.recorder.overall_summary()

        self._filter_name = config.filter_name
        self._threshold_mode = config.threshold_mode
        self._debug = config.debug
        self._paused = False
        self._last_packet: FramePacket | None = None
        self._last_frame_total_ms: float | None = None
        self._status_message: str | None = None
        self._status_until = 0.0

    # ------------------------------------------------------------------- run
    def run(self) -> int:
        """Run the loop until the source ends, ``max_frames`` is reached, or the user quits."""
        cfg = self.config
        self._filter_name = cfg.filter_name
        self._threshold_mode = cfg.threshold_mode
        self._debug = cfg.debug
        self._paused = False
        frame_index = 0
        try:
            while True:
                if self._paused:
                    if not self._paused_iteration():
                        break
                    continue

                timer = StageTimer()
                with timer.stage("read"):
                    ok, raw = self.source.read()
                if not ok or raw is None:
                    break

                with timer.stage("preprocess"):
                    packet = preprocess_frame(
                        raw,
                        index=frame_index,
                        detect_scale=cfg.downscale,
                        filter_name=self._filter_name,
                        ksize=cfg.ksize,
                        bilateral_d=cfg.bilateral_d,
                        bilateral_sigma_color=cfg.bilateral_sigma_color,
                        bilateral_sigma_space=cfg.bilateral_sigma_space,
                        threshold_mode=self._threshold_mode,
                        block_size=cfg.block_size,
                        adaptive_c=cfg.adaptive_c,
                        clahe=cfg.clahe,
                    )
                # T4 state machine: SEARCH -> LOCK -> READ -> TRACK -> LOST
                # handles grid detection, KLT/RANSAC pose tracking, temporal
                # letter voting and search reruns inside their own stages.
                self.tracking.step(packet, frame_index, timer=timer)
                with timer.stage("ar"):
                    packet.ar = self.ar_projector.project(
                        packet.raw,
                        packet.grid,
                        packet.search,
                        packet.tracking,
                    )
                self._last_packet = packet

                info = self._hud_info()
                with timer.stage("hud"):
                    display_frame = render_hud(self._view_for(packet), info)

                key = -1
                with timer.stage("display"):
                    if self.display:
                        cv2.imshow(self.window_name, display_frame)
                        key = cv2.waitKey(1) & 0xFF

                action = decode_key(key)
                if action.snapshot:
                    with timer.stage("snapshot"):
                        self._safe_snapshot(packet)

                if action.reset_stats:
                    self.recorder.reset()
                    self.tracking.reset()
                    self.ar_projector.reset()
                    self._last_frame_total_ms = None
                    self._set_status("Timing stats, tracking and AR cache reset")
                else:
                    timings = timer.snapshot()
                    packet.timings_ms = timings
                    self.recorder.add(timings)
                    self._last_frame_total_ms = sum(timings.values())

                self._apply_toggles(action)
                frame_index += 1

                if action.toggle_pause:
                    self._paused = True
                if action.quit:
                    break
                if cfg.max_frames is not None and frame_index >= cfg.max_frames:
                    break
        finally:
            self.frames_processed = frame_index
            self._release_resources()

        self.summary = self.recorder.overall_summary()
        if cfg.log_timings:
            self._write_timing_log()
        return frame_index

    def _paused_iteration(self) -> bool:
        """Show the frozen frame and handle keys while paused. False = quit."""
        if self._last_packet is None:
            self._paused = False
            return True
        info = self._hud_info(paused=True)
        display_frame = render_hud(self._view_for(self._last_packet), info)
        key = -1
        if self.display:
            cv2.imshow(self.window_name, display_frame)
            key = cv2.waitKey(30) & 0xFF
        action = decode_key(key)
        if action.quit:
            return False
        if action.toggle_pause:
            self._paused = False
            self._set_status("Resumed")
        if action.snapshot:
            self._safe_snapshot(self._last_packet)
        if action.reset_stats:
            self.recorder.reset()
            self.tracking.reset()
            self.ar_projector.reset()
            self._last_frame_total_ms = None
            self._set_status("Timing stats, tracking and AR cache reset")
        self._apply_toggles(action)
        return True

    # -------------------------------------------------------------- controls
    def _apply_toggles(self, action: KeyAction) -> None:
        if action.toggle_debug:
            self._debug = not self._debug
            self._set_status(f"Debug view {'ON' if self._debug else 'OFF'}")
        if action.cycle_filter:
            index = FILTER_CHOICES.index(self._filter_name) if self._filter_name in FILTER_CHOICES else -1
            self._filter_name = FILTER_CHOICES[(index + 1) % len(FILTER_CHOICES)]
            self._set_status(f"Filter -> {self._filter_name}")
        if action.cycle_threshold:
            index = (
                THRESHOLD_CHOICES.index(self._threshold_mode)
                if self._threshold_mode in THRESHOLD_CHOICES
                else -1
            )
            self._threshold_mode = THRESHOLD_CHOICES[(index + 1) % len(THRESHOLD_CHOICES)]
            self._set_status(f"Threshold -> {self._threshold_mode}")

    def _view_for(self, packet: FramePacket):
        """AR-projected live frame normally; debug view (binary/gray + grid + KLT) when toggled."""
        if not self._debug:
            if packet.ar is not None and packet.ar.projected:
                return packet.ar.frame
            return packet.raw
        image = packet.binary if packet.binary is not None else packet.gray
        if image is None:
            return packet.raw
        if image.ndim == 2:
            view = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            view = image
        if packet.grid is not None and packet.grid.found:
            view = draw_grid_overlay(view, packet.grid)
        if packet.tracking is not None:
            view = draw_tracking_overlay(view, packet.tracking)
        return view

    # ------------------------------------------------------------------- HUD
    def _hud_info(self, *, paused: bool = False) -> HudInfo:
        summary = self.recorder.rolling_summary()
        has_frames = summary.frames > 0
        fps_median = summary.fps.median if has_frames else None
        frame_ms = summary.frame_ms.median if has_frames else None
        if has_frames and self._last_frame_total_ms and self._last_frame_total_ms > 0:
            fps_instant = 1000.0 / self._last_frame_total_ms
        else:
            fps_instant = None
        stage_ms = (
            {name: stats.median for name, stats in summary.stages_ms.items()}
            if has_frames
            else {}
        )
        return HudInfo(
            fps_instant=fps_instant,
            fps_median=fps_median,
            frame_ms=frame_ms,
            stage_ms=stage_ms,
            source_label=self.source.name,
            filter_label=self._filter_label(),
            threshold_label=self._threshold_label(),
            paused=paused,
            debug=self._debug,
            state_label=self._state_label(),
            status_message=self._active_status(),
            word_statuses=self._word_statuses(self._last_packet),
            bar_state_label=self.tracking.state.value,
        )

    def _word_statuses(
        self, packet: FramePacket | None
    ) -> tuple[tuple[str, tuple[int, int, int], str], ...]:
        """Build bottom status-bar chips (found in line colour, doubt amber, missing muted)."""
        if packet is not None and packet.search is not None:
            colors = packet.ar.word_colors if packet.ar is not None else {}
            chips: list[tuple[str, tuple[int, int, int], str]] = []
            for idx, item in enumerate(packet.search.words):
                if item.found and item.doubt:
                    col = colors.get(item.word, word_color(idx, found=True, doubt=True))
                    chips.append((f"{item.word}?", col, "doubt"))
                elif item.found:
                    col = colors.get(item.word, word_color(idx, found=True, doubt=False))
                    chips.append((item.word, col, "found"))
                else:
                    chips.append((item.word, MISSING_COLOR_BGR, "missing"))
            return tuple(chips)
        if self.words:
            # Words loaded, not searched yet (e.g. SEARCH/LOCK/READ).
            return tuple((word, MISSING_COLOR_BGR, "missing") for word in self.words)
        return ()

    def _state_label(self) -> str:
        packet = self._last_packet
        tracking = packet.tracking if packet is not None else None
        state = tracking.state if tracking is not None else self.tracking.state
        grid = packet.grid if packet is not None else None
        prefix = f"T4 {state.value}"
        if state == TrackerState.LOST:
            return prefix
        if grid is None or not grid.found:
            return f"{prefix} NO GRID"
        label = f"{prefix} {grid.rows}x{grid.cols}"
        if state == TrackerState.READ and tracking is not None:
            required = max(1, int(tracking.votes_required))
            shown = max(0, min(int(tracking.vote_frames), required))
            label += f" {shown}/{required}v"
        if packet is not None and packet.search is not None:
            label += f" {packet.search.found_count}/{packet.search.total_words}w"
            if packet.search.doubtful_count:
                label += f" ({packet.search.doubtful_count} doubt)"
            if packet.search.orientation_deg:
                label += f" rot{packet.search.orientation_deg}"
        return label

    def _filter_label(self) -> str:
        if self._filter_name in ("gaussian", "median"):
            return f"{self._filter_name}(k{self.config.ksize})"
        if self._filter_name == "bilateral":
            return f"bilateral(d{self.config.bilateral_d})"
        return "none"

    def _threshold_label(self) -> str:
        if self._threshold_mode == "adaptive":
            return f"adaptive(b{self.config.block_size},c{self.config.adaptive_c:g})"
        return self._threshold_mode

    def _set_status(self, text: str) -> None:
        self._status_message = text
        self._status_until = time.perf_counter() + STATUS_TTL_SECONDS

    def _active_status(self) -> str | None:
        if self._status_message is None:
            return None
        if time.perf_counter() >= self._status_until:
            self._status_message = None
            return None
        return self._status_message

    # ------------------------------------------------------------- snapshots
    def _safe_snapshot(self, packet: FramePacket) -> None:
        cfg = self.config
        try:
            entry = self.snapshot_manager.save(
                packet.raw,
                frame_index=packet.index,
                source_name=self.source.name,
                source_kind=self.source.kind,
                is_live=self.source.is_live,
                mirror=cfg.mirror,
                config=self._snapshot_config(),
            )
        except SnapshotError as exc:
            self._set_status(f"Snapshot failed: {exc}")
            return
        self._set_status(f"Saved {entry['file']}")

    def _snapshot_config(self) -> dict[str, object]:
        cfg = self.config
        return {
            "filter": self._filter_name,
            "ksize": cfg.ksize,
            "bilateral_d": cfg.bilateral_d,
            "bilateral_sigma_color": cfg.bilateral_sigma_color,
            "bilateral_sigma_space": cfg.bilateral_sigma_space,
            "threshold": self._threshold_mode,
            "block_size": cfg.block_size,
            "adaptive_c": cfg.adaptive_c,
            "clahe": cfg.clahe,
            "downscale": cfg.downscale,
            "grid_cell_px": cfg.grid_cell_px,
            "tolerant_search": cfg.tolerant_search,
            "words_path": cfg.words_path,
            "vote_frames": cfg.vote_frames,
            "redetect_interval": cfg.redetect_interval,
            "blur_threshold": cfg.blur_threshold,
            "stable_motion_px": cfg.stable_motion_px,
            "verify_every": cfg.verify_every,
            "smooth_pose": cfg.smooth_pose,
            "smooth_alpha": cfg.smooth_alpha,
            "occlusion_mask": cfg.occlusion_mask,
        }

    # ---------------------------------------------------------- cleanup/logs
    def _release_resources(self) -> None:
        try:
            self.source.release()
        finally:
            if self.display:
                try:
                    cv2.destroyAllWindows()
                except cv2.error:
                    pass

    def _write_timing_log(self) -> None:
        cfg = self.config
        if not cfg.log_timings:
            return
        report = build_timing_report(
            source_name=self.source.name,
            source_kind=self.source.kind,
            is_live=self.source.is_live,
            config=asdict(cfg),
            recorder=self.recorder,
        )
        write_json(cfg.log_timings, report)
