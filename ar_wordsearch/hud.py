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
    state_label: str = "T5"
    status_message: str | None = None
    # T5 bottom status bar: tuple of (display_text, BGR color, status_kind)
    # where status_kind in {"found", "doubt", "missing"}.
    word_statuses: tuple[tuple[str, tuple[int, int, int], str], ...] = ()
    bar_state_label: str | None = None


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

    # T5 bottom status bar: found words in line colours, missing words muted,
    # current state and FPS directly on the live frame.
    status_bar_h = 0
    if info.word_statuses and h >= 72 and w >= 160:
        bar_scale = 0.42 if small else 0.50
        bar_thick = 1
        pad_x = 10
        chip_gap = 8
        line_h = 18 if small else 24
        prefix_text = f"{info.bar_state_label or info.state_label} | FPS {fps_med}"
        prefix_w, _ = cv2.getTextSize(prefix_text, _FONT, bar_scale, bar_thick)[0]
        cur_x = margin + prefix_w + 16
        rows_layout: list[list[tuple[str, tuple[int, int, int], str, int, int]]] = [[]]
        for word_text, color_bgr, kind in info.word_statuses:
            tw = cv2.getTextSize(word_text, _FONT, bar_scale, bar_thick)[0][0]
            chip_w = tw + (18 if not small else 14)
            if cur_x + chip_w > w - margin and rows_layout[-1]:
                if len(rows_layout) >= 2:
                    # Keep bar compact (at most 2 rows) and shrink only if needed.
                    break
                rows_layout.append([])
                cur_x = margin
            rows_layout[-1].append((word_text, color_bgr, kind, cur_x, chip_w))
            cur_x += chip_w + chip_gap
        status_bar_h = len(rows_layout) * line_h + 10
        y_top = max(strip_h, h - status_bar_h)
        _blend_rect(out, 0, y_top, w, h, HUD_BG, 0.80)
        cv2.line(out, (0, y_top), (w - 1, y_top), HUD_BORDER, 1)
        first_baseline = y_top + 6 + (12 if small else 15)
        state_col = HUD_GOOD
        if info.fps_median is not None and info.fps_median < 15.0:
            state_col = HUD_WARN
        cv2.putText(
            out,
            prefix_text,
            (margin, first_baseline),
            _FONT,
            bar_scale,
            state_col,
            bar_thick,
            cv2.LINE_AA,
        )
        for row_idx, chips in enumerate(rows_layout):
            baseline = first_baseline + row_idx * line_h
            for word_text, color_bgr, kind, cx, cw in chips:
                swatch_r = 4 if not small else 3
                swatch_x = cx + swatch_r + 1
                swatch_y = baseline - (5 if not small else 4)
                if kind == "missing":
                    cv2.line(
                        out,
                        (cx, swatch_y),
                        (cx + cw - 4, swatch_y),
                        (90, 90, 145),
                        1,
                        cv2.LINE_AA,
                    )
                    text_col = color_bgr
                else:
                    cv2.circle(out, (swatch_x, swatch_y), swatch_r, color_bgr, -1, cv2.LINE_AA)
                    if kind == "doubt":
                        cv2.circle(out, (swatch_x, swatch_y), swatch_r + 1, HUD_TEXT, 1, cv2.LINE_AA)
                    text_col = color_bgr
                cv2.putText(
                    out,
                    word_text,
                    (cx + swatch_r * 2 + 5, baseline),
                    _FONT,
                    bar_scale,
                    text_col,
                    bar_thick,
                    cv2.LINE_AA,
                )

    if info.status_message and h >= 40:
        sc = _fit_scale(info.status_message, max_text_w, 0.5, 1)
        (_, th), base = cv2.getTextSize(info.status_message, _FONT, sc, 1)
        box_h = th + base + 12
        y_end = max(strip_h, h - status_bar_h)
        y0 = max(strip_h, y_end - box_h)
        _blend_rect(out, 0, y0, w, y_end, HUD_BG, 0.72)
        _put_text_fit(
            out,
            info.status_message,
            (margin, y_end - base - 5),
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
