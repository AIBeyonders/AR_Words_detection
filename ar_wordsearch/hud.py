"""On-frame HUD overlay: FPS, per-stage timing, settings, pause banner, status."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

_FONT = cv2.FONT_HERSHEY_SIMPLEX

HUD_BG = (22, 24, 28)
HUD_TEXT = (238, 240, 242)
HUD_ACCENT = (255, 205, 90)   # light blue (BGR)
HUD_GOOD = (120, 235, 120)    # green
HUD_WARN = (70, 170, 255)     # orange
HUD_MUTED = (175, 180, 186)
HUD_BORDER = (72, 78, 86)


@dataclass
class HudInfo:
    fps_instant: float | None = None
    fps_median: float | None = None
    frame_ms: float | None = None
    stage_ms: dict[str, float] = field(default_factory=dict)
    source_label: str = ""
    filter_label: str = ""
    threshold_label: str = ""
    paused: bool = False
    debug: bool = False
    state_label: str = "T2"
    status_message: str | None = None


def _fit_scale(text: str, max_width: int, scale: float, thickness: int = 1) -> float:
    (text_w, _), _ = cv2.getTextSize(text, _FONT, scale, thickness)
    if max_width > 0 and text_w > max_width:
        return max(0.25, scale * (max_width / float(text_w)))
    return scale


def _put_text_fit(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    *,
    max_width: int,
    scale: float,
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    fitted = _fit_scale(text, max_width, scale, thickness)
    cv2.putText(img, text, org, _FONT, fitted, color, thickness, cv2.LINE_AA)


def _blend_rect(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    alpha: float,
) -> bool:
    h, w = img.shape[:2]
    x1 = max(0, min(w, x1))
    y1 = max(0, min(h, y1))
    x2 = max(0, min(w, x2))
    y2 = max(0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return False
    roi = img[y1:y2, x1:x2]
    overlay = np.empty_like(roi)
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, roi)
    return True


def render_hud(frame: np.ndarray, info: HudInfo) -> np.ndarray:
    """Return a BGR copy of ``frame`` with the HUD drawn on top.

    ``frame`` itself is never modified so raw snapshots stay clean.
    """
    if frame.ndim == 2:
        out = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    else:
        out = frame.copy()
    h, w = out.shape[:2]

    small = h < 160 or w < 480
    strip_h = min(h, 42 if small else 58)
    _blend_rect(out, 0, 0, w, strip_h, HUD_BG, 0.78)
    if strip_h > 0:
        cv2.line(out, (0, strip_h - 1), (w - 1, strip_h - 1), HUD_BORDER, 1)

    margin = 8
    max_text_w = max(1, w - 2 * margin)

    fps_now = "--" if info.fps_instant is None else f"{info.fps_instant:.1f}"
    fps_med = "--" if info.fps_median is None else f"{info.fps_median:.1f}"
    frame_ms = "--" if info.frame_ms is None else f"{info.frame_ms:.1f}"
    if info.stage_ms:
        stage_txt = "  ".join(f"{name.upper()} {value:.1f}" for name, value in info.stage_ms.items())
    else:
        stage_txt = "no timings yet"
    line1 = f"FPS {fps_now} | medFPS {fps_med} | frame {frame_ms} ms | {stage_txt}"

    debug_tag = " DEBUG" if info.debug else ""
    line2 = (
        f"{info.state_label}{debug_tag} | src={info.source_label} | "
        f"filter={info.filter_label} | thr={info.threshold_label} | "
        "q quit  Space pause  s snap  d dbg  f filt  t thr  r reset"
    )

    if h >= 18 and w >= 60:
        if small:
            y1 = min(16, strip_h - 3)
            y2 = min(35, strip_h - 3) if strip_h >= 34 else None
            scale1, scale2 = 0.42, 0.34
        else:
            y1, y2 = 23, 47
            scale1, scale2 = 0.58, 0.46
        fps_color = HUD_TEXT
        if info.fps_median is not None and info.fps_median < 15.0:
            fps_color = HUD_WARN
        _put_text_fit(out, line1, (margin, y1), max_width=max_text_w, scale=scale1, color=fps_color)
        if y2 is not None and w >= 240:
            _put_text_fit(out, line2, (margin, y2), max_width=max_text_w, scale=scale2, color=HUD_MUTED)

    if info.status_message and h >= 40:
        sc = _fit_scale(info.status_message, max_text_w, 0.5, 1)
        (_, th), base = cv2.getTextSize(info.status_message, _FONT, sc, 1)
        box_h = th + base + 12
        y0 = max(strip_h, h - box_h)
        _blend_rect(out, 0, y0, w, h, HUD_BG, 0.72)
        _put_text_fit(
            out,
            info.status_message,
            (margin, h - base - 5),
            max_width=max_text_w,
            scale=0.5,
            color=HUD_GOOD,
        )

    if info.paused and h >= 60 and w >= 120:
        text = "PAUSED - press Space to resume"
        sc = _fit_scale(text, w - 40, 0.7, 2)
        (tw, th), base = cv2.getTextSize(text, _FONT, sc, 2)
        cy = h // 2
        x1 = max(0, (w - tw) // 2 - 14)
        y1 = max(strip_h, cy - th // 2 - 10)
        x2 = min(w, x1 + tw + 28)
        y2 = min(h, y1 + th + base + 20)
        if _blend_rect(out, x1, y1, x2, y2, HUD_BG, 0.75):
            cv2.putText(
                out,
                text,
                (x1 + 14, y1 + 10 + th),
                _FONT,
                sc,
                HUD_ACCENT,
                2,
                cv2.LINE_AA,
            )

    return out
