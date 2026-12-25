"""Generate deterministic T1 test data (Phase 4).

Two datasets are produced:

* **Set A — degraded rectified sheets** (``--out``, default ``data/testdata``):
  clean rectified 10x10 and 12x12 sheets rendered at 1280x720, annotated cell
  boxes in ``sheets.json``, and seeded noise / lighting / motion-blur variants
  listed in ``manifest.json``.  These feed the Phase 5 filter / threshold /
  motion-blur experiments.
* **Set B — synthetic in-scene snapshots** (``--scenes-out``, default
  ``data/snapshots/live``): the 10 condition coverage cases required by the
  PDF (near/far, rotations, perspective tilt, dim/side/warm lighting, motion
  blur) rendered by warping the printed sheet into a 1280x720 table scene.

The synthetic Set B scenes are an honest fallback while no camera is available.
Each manifest entry is marked ``source_kind="synthetic_scene"`` and must be
replaced/supplemented with ~10 real camera snapshots before evaluation.

Usage::

    python experiments/make_test_data.py --all
    python experiments/make_test_data.py --sheets
    python experiments/make_test_data.py --scenes
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ar_wordsearch.config import RuntimeConfig  # noqa: E402
from ar_wordsearch.degrade import (  # noqa: E402
    add_gaussian_noise,
    add_salt_pepper_noise,
    apply_illumination_gradient,
    apply_shadow,
    apply_vignette,
    low_contrast,
)
from ar_wordsearch.preprocess import motion_blur  # noqa: E402
from ar_wordsearch.readability import grid_cell_boxes  # noqa: E402

# ------------------------------------------------------------------- constants
CANONICAL_SIZE = (1280, 720)  # (width, height)
GRID_RENDER_SIZE = 680
GRID_ORIGIN = (300, 20)  # top-left of rendered grid frame on canonical canvas
GENERATOR_VERSION = "1.0"

# Measured geometry of Examples/example_1.png (1240x1754).
EXAMPLE_1_SIZE = (1240, 1754)
EXAMPLE_1_OUTER_BBOX = (89, 239, 1062, 1062)  # x, y, w, h (includes frame border)
EXAMPLE_1_INNER_BBOX = (100, 250, 1040, 1040)  # x, y, w, h (cells region)
EXAMPLE_1_BORDER_PX = 11
EXAMPLE_1_ROWS = 10
EXAMPLE_1_COLS = 10

SYNTH_SHEET_SIZE = (1240, 1754)
SYNTH_SHEET_ROWS = 12
SYNTH_SHEET_COLS = 12
SYNTH_SHEET_SEED = 42
SYNTH_PAGE_REL = "sheets/sheet_12x12.png"

EXAMPLE_1_REL = "Examples/example_1.png"
EXAMPLE_2_REL = "Examples/example_2.jpg"
WORDS_REL = "Examples/words.txt"

DEFAULT_OUT_DIR = "data/testdata"
DEFAULT_SCENES_OUT_DIR = "data/snapshots/live"

DIRECTIONS_8: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, -1),
    (1, 0),
    (-1, 0),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
)


# --------------------------------------------------------------------- helpers
def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"OpenCV failed to write image: {path}")


def _display_path(path: Path) -> str:
    """Prefer a repo-relative POSIX path for manifests."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _round_list(values: Sequence[float], digits: int = 4) -> list[float]:
    return [round(float(v), digits) for v in values]


def load_words(path: Path) -> list[str]:
    """Load uppercase target words (one per line, ignores blanks/comments)."""
    words: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        word = raw_line.strip().upper()
        if word and not word.startswith("#"):
            words.append(word)
    return words


def generate_word_search_grid(
    rows: int,
    cols: int,
    words: Sequence[str],
    *,
    seed: int = 0,
    max_attempts: int = 200,
) -> tuple[list[list[str]], list[dict[str, Any]]]:
    """Place ``words`` in a ``rows x cols`` grid deterministically (8 directions).

    Returns ``(grid, placements)`` where each placement records the word start,
    end, and direction.  Unused cells are filled with seeded random letters.
    """
    cleaned = [w.strip().upper() for w in words if w.strip()]
    if rows <= 0 or cols <= 0:
        raise ValueError("rows and cols must be positive")
    for word in cleaned:
        if len(word) > max(rows, cols):
            raise ValueError(f"Word {word!r} does not fit in a {rows}x{cols} grid")
    for attempt in range(max_attempts):
        rng = np.random.default_rng(seed + attempt)
        grid: list[list[str | None]] = [[None] * cols for _ in range(rows)]
        placements: list[dict[str, Any]] = []
        order = list(cleaned)
        rng.shuffle(order)
        success = True
        for word in order:
            options: list[tuple[int, list[tuple[int, int]], int, int]] = []
            length = len(word)
            for r in range(rows):
                for c in range(cols):
                    for dr, dc in DIRECTIONS_8:
                        end_r = r + dr * (length - 1)
                        end_c = c + dc * (length - 1)
                        if not (0 <= end_r < rows and 0 <= end_c < cols):
                            continue
                        cells = [(r + dr * i, c + dc * i) for i in range(length)]
                        if all(grid[rr][cc] in (None, ch) for (rr, cc), ch in zip(cells, word)):
                            overlap = sum(grid[rr][cc] is not None for rr, cc in cells)
                            options.append((overlap, cells, dr, dc))
            if not options:
                success = False
                break
            min_overlap = min(item[0] for item in options)
            best = [item for item in options if item[0] == min_overlap]
            _, cells, dr, dc = best[int(rng.integers(0, len(best)))]
            for (rr, cc), ch in zip(cells, word):
                grid[rr][cc] = ch
            placements.append(
                {
                    "word": word,
                    "start": [cells[0][0], cells[0][1]],
                    "end": [cells[-1][0], cells[-1][1]],
                    "direction": [dr, dc],
                }
            )
        if success:
            for r in range(rows):
                for c in range(cols):
                    if grid[r][c] is None:
                        grid[r][c] = chr(ord("A") + int(rng.integers(0, 26)))
            return [[str(cell) for cell in row] for row in grid], placements
    raise RuntimeError(f"Could not place all words in a {rows}x{cols} grid after retries")


# ------------------------------------------------------------- rectified bases
def render_canonical_sheet(
    source_image: np.ndarray,
    *,
    rows: int,
    cols: int,
    outer_bbox: Sequence[int] = EXAMPLE_1_OUTER_BBOX,
    inner_bbox: Sequence[int] = EXAMPLE_1_INNER_BBOX,
    grid_render_size: int = GRID_RENDER_SIZE,
    origin: Sequence[int] = GRID_ORIGIN,
    canvas_size: Sequence[int] = CANONICAL_SIZE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Crop the grid frame and render it at 1280x720 with annotation metadata.

    ``source_image`` may be grayscale or BGR; the canonical output is always
    single-channel grayscale (what preprocessing operates on).
    """
    gray = source_image if source_image.ndim == 2 else cv2.cvtColor(source_image, cv2.COLOR_BGR2GRAY)
    ox, oy, outer_w, outer_h = (int(v) for v in outer_bbox)
    ix, iy, inner_w, inner_h = (int(v) for v in inner_bbox)
    width, height = (int(v) for v in canvas_size)
    gx, gy = (int(v) for v in origin)

    if outer_w != outer_h:
        raise ValueError(f"Expected a square grid frame, got {outer_w}x{outer_h}")
    if gray.shape[0] < oy + outer_h or gray.shape[1] < ox + outer_w:
        raise ValueError("Grid bbox falls outside the source image")

    crop = gray[oy : oy + outer_h, ox : ox + outer_w]
    resized = cv2.resize(crop, (grid_render_size, grid_render_size), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width), 255, dtype=np.uint8)
    if gx < 0 or gy < 0 or gx + grid_render_size > width or gy + grid_render_size > height:
        raise ValueError(f"Grid at ({gx}, {gy}) size {grid_render_size} does not fit {width}x{height}")
    canvas[gy : gy + grid_render_size, gx : gx + grid_render_size] = resized

    scale_x = grid_render_size / float(outer_w)
    scale_y = grid_render_size / float(outer_h)
    rendered_inner = (
        gx + (ix - ox) * scale_x,
        gy + (iy - oy) * scale_y,
        inner_w * scale_x,
        inner_h * scale_y,
    )
    cells = grid_cell_boxes(rows, cols, rendered_inner)
    meta: dict[str, Any] = {
        "rows": rows,
        "cols": cols,
        "frame_size": [width, height],
        "source_grid_outer_bbox": [ox, oy, outer_w, outer_h],
        "source_grid_inner_bbox": [ix, iy, inner_w, inner_h],
        "grid_outer_bbox": [gx, gy, grid_render_size, grid_render_size],
        "grid_inner_bbox": _round_list(rendered_inner),
        "cell_size_px": [round(rendered_inner[2] / cols, 4), round(rendered_inner[3] / rows, 4)],
        "cells": [
            {"row": cell.row, "col": cell.col, "x": cell.x, "y": cell.y, "w": cell.w, "h": cell.h}
            for cell in cells
        ],
    }
    return canvas, meta


def render_synthetic_sheet_page(
    grid: Sequence[Sequence[str]],
    words: Sequence[str],
    *,
    size: Sequence[int] = SYNTH_SHEET_SIZE,
    title: str = "WORD SEARCH",
) -> np.ndarray:
    """Render a printable word-search page (grayscale, same frame geometry as example_1)."""
    width, height = (int(v) for v in size)
    page = np.full((height, width), 255, dtype=np.uint8)
    ox, oy, outer_w, outer_h = EXAMPLE_1_OUTER_BBOX
    ix, iy, inner_w, inner_h = EXAMPLE_1_INNER_BBOX

    # Title.
    title_scale = 1.65
    title_thickness = 4
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, title_scale, title_thickness)
    cv2.putText(
        page,
        title,
        ((width - tw) // 2, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        title_scale,
        0,
        title_thickness,
        cv2.LINE_AA,
    )

    # Grid frame (11 px thick, matching example_1: frame covers x=89..1150).
    cv2.rectangle(page, (ox, oy), (ox + outer_w - 1, oy + outer_h - 1), 0, EXAMPLE_1_BORDER_PX)

    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    if rows == 0 or cols == 0:
        raise ValueError("Grid must be non-empty")
    cell_w = inner_w / float(cols)
    cell_h = inner_h / float(rows)
    target_letter_h = cell_h * 0.56
    thickness = max(2, int(round(cell_h * 0.045)))
    for r in range(rows):
        for c in range(cols):
            letter = str(grid[r][c]).upper()[:1] or "A"
            (lw, lh), _ = cv2.getTextSize(letter, cv2.FONT_HERSHEY_SIMPLEX, 1.0, thickness)
            font_scale = target_letter_h / max(float(lh), 1.0)
            (lw, lh), _ = cv2.getTextSize(letter, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            cx = ix + (c + 0.5) * cell_w
            cy = iy + (r + 0.5) * cell_h
            org = (int(round(cx - lw / 2.0)), int(round(cy + lh / 2.0)))
            cv2.putText(
                page, letter, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 0, thickness, cv2.LINE_AA
            )

    # Word list below the grid.
    heading = "FIND THESE WORDS"
    cv2.putText(page, heading, (ix, 1380), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 0, 2, cv2.LINE_AA)
    list_words = [w.upper() for w in words]
    if list_words:
        columns = 3
        row_step = 58
        col_step = 340
        for i, word in enumerate(list_words):
            col = i % columns
            row = i // columns
            x = ix + col * col_step
            y = 1445 + row * row_step
            cv2.putText(page, word, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, 0, 2, cv2.LINE_AA)
    return page


def generate_base_sheets(
    out_dir: str | Path,
    *,
    examples_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Create ``sheets.json``, canonical clean sheets, and the 12x12 printable page."""
    out = Path(out_dir)
    examples = Path(examples_dir) if examples_dir is not None else REPO_ROOT / "Examples"
    out.mkdir(parents=True, exist_ok=True)

    ex1_path = examples / "example_1.png"
    ex2_path = examples / "example_2.jpg"
    words_path = examples / "words.txt"
    if not ex1_path.is_file():
        raise FileNotFoundError(f"Missing example sheet: {ex1_path}")

    ex1_img = cv2.imread(str(ex1_path), cv2.IMREAD_GRAYSCALE)
    if ex1_img is None:
        raise OSError(f"Could not read {ex1_path}")
    if ex1_img.shape[::-1] != EXAMPLE_1_SIZE:
        # Geometry constants are measured for the provided 1240x1754 example.
        raise ValueError(
            f"Expected {ex1_path.name} to be {EXAMPLE_1_SIZE[0]}x{EXAMPLE_1_SIZE[1]}, "
            f"got {ex1_img.shape[1]}x{ex1_img.shape[0]}"
        )

    sheet10, meta10 = render_canonical_sheet(
        ex1_img,
        rows=EXAMPLE_1_ROWS,
        cols=EXAMPLE_1_COLS,
    )
    _write_image(out / "rectified" / "sheet10_clean.png", sheet10)

    words = load_words(words_path) if words_path.is_file() else []
    if len(words) < 1:
        words = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION", "MATRIX", "EDGE", "ROBOT"]
    grid, placements = generate_word_search_grid(
        SYNTH_SHEET_ROWS,
        SYNTH_SHEET_COLS,
        words,
        seed=SYNTH_SHEET_SEED,
    )
    page12 = render_synthetic_sheet_page(grid, words)
    page12_path = out / SYNTH_PAGE_REL
    _write_image(page12_path, page12)
    sheet12, meta12 = render_canonical_sheet(
        page12,
        rows=SYNTH_SHEET_ROWS,
        cols=SYNTH_SHEET_COLS,
    )
    _write_image(out / "rectified" / "sheet12_clean.png", sheet12)

    ex2_meta: dict[str, Any] = {
        "id": "example_2_12x12",
        "title": "Example 2 (provided) — perspective paper photo",
        "source": EXAMPLE_2_REL,
        "source_size": [1280, 960],
        "rows": 12,
        "cols": 12,
        "frame_size": None,
        "is_perspective": True,
        "cells": None,
        "rendered": None,
        "notes": (
            "Perspective photo on a table; visually 12x12 cells but not rectified. "
            "Kept as a qualitative reference / T2 sample; no cell annotations here."
        ),
    }
    if ex2_path.is_file():
        ex2 = cv2.imread(str(ex2_path), cv2.IMREAD_GRAYSCALE)
        if ex2 is not None:
            ex2_meta["source_size"] = [int(ex2.shape[1]), int(ex2.shape[0])]

    payload: dict[str, Any] = {
        "version": 1,
        "generator": "experiments/make_test_data.py",
        "generator_version": GENERATOR_VERSION,
        "notes": (
            "Cell boxes annotate the rendered 1280x720 canonical frames "
            "(file paths are relative to this directory)."
        ),
        "sheets": [
            {
                "id": "example_1_10x10",
                "title": "Example 1 (provided) — 10x10 grid",
                "source": EXAMPLE_1_REL,
                "source_size": list(EXAMPLE_1_SIZE),
                "is_perspective": False,
                "rendered": "rectified/sheet10_clean.png",
                "notes": (
                    "Grid frame cropped from Examples/example_1.png (bbox 89,239,1062,1062), "
                    "resized to 680x680 with INTER_AREA and placed at (300,20) on 1280x720."
                ),
                **meta10,
            },
            {
                "id": "synth_12x12",
                "title": "Generated 12x12 word-search sheet (unknown-size test sheet)",
                "source": SYNTH_PAGE_REL,
                "source_size": list(SYNTH_SHEET_SIZE),
                "is_perspective": False,
                "rendered": "rectified/sheet12_clean.png",
                "seed": SYNTH_SHEET_SEED,
                "placed_words": placements,
                "grid_letters": ["".join(row) for row in grid],
                "words": words,
                "notes": (
                    "Deterministic 12x12 sheet rendered with OpenCV Hershey font and the "
                    "same frame geometry as example_1; print this page for unknown-size tests."
                ),
                **meta12,
            },
            ex2_meta,
        ],
    }
    _write_json(out / "sheets.json", payload)
    return payload


# ------------------------------------------------------------- Set A variants
@dataclass(frozen=True)
class VariantSpec:
    label: str
    kind: str
    params: Mapping[str, Any]
    seed: int | None = None
    sheet_id: str = "example_1_10x10"


def build_variant_specs() -> list[VariantSpec]:
    """Deterministic list of Set A degradations (noise, lighting, motion blur)."""
    specs: list[VariantSpec] = [
        VariantSpec("clean", "clean", {}),
        VariantSpec("gaussian_s5", "gaussian_noise", {"sigma": 5.0}, 101),
        VariantSpec("gaussian_s10", "gaussian_noise", {"sigma": 10.0}, 102),
        VariantSpec("gaussian_s20", "gaussian_noise", {"sigma": 20.0}, 103),
        VariantSpec("salt_pepper_1pct", "salt_pepper", {"amount": 0.01}, 111),
        VariantSpec("salt_pepper_2pct", "salt_pepper", {"amount": 0.02}, 112),
        VariantSpec("illumination_gradient", "illumination_gradient", {"start": 0.5, "end": 1.0}),
        VariantSpec("vignette", "vignette", {"strength": 0.6}),
        VariantSpec("shadow", "shadow", {"strength": 0.5}),
        VariantSpec("low_contrast", "low_contrast", {"factor": 0.4}),
    ]
    seed = 200
    for length in (5, 11, 21, 31):
        for angle in (0, 45, 90, 135):
            specs.append(
                VariantSpec(
                    f"motion_blur_L{length}_a{angle}",
                    "motion_blur",
                    {"length": length, "angle_deg": angle, "noise_sigma": 0.0},
                )
            )
    for length in (5, 11, 21, 31):
        for angle in (0, 45, 90, 135):
            specs.append(
                VariantSpec(
                    f"motion_blur_L{length}_a{angle}_g10",
                    "motion_blur",
                    {"length": length, "angle_deg": angle, "noise_sigma": 10.0},
                    seed=seed,
                )
            )
            seed += 1
    return specs


def apply_variant(image: np.ndarray, spec: VariantSpec) -> np.ndarray:
    """Apply one :class:`VariantSpec` to a grayscale (or color) image."""
    params = spec.params
    kind = spec.kind
    if kind == "clean":
        return image.copy()
    if kind == "gaussian_noise":
        rng = np.random.default_rng(spec.seed)
        return add_gaussian_noise(image, float(params["sigma"]), rng=rng)
    if kind == "salt_pepper":
        rng = np.random.default_rng(spec.seed)
        return add_salt_pepper_noise(image, float(params["amount"]), rng=rng)
    if kind == "illumination_gradient":
        return apply_illumination_gradient(
            image, start=float(params["start"]), end=float(params["end"])
        )
    if kind == "vignette":
        return apply_vignette(image, strength=float(params["strength"]))
    if kind == "shadow":
        return apply_shadow(image, strength=float(params["strength"]))
    if kind == "low_contrast":
        return low_contrast(image, factor=float(params["factor"]))
    if kind == "motion_blur":
        out = motion_blur(image, int(params["length"]), float(params["angle_deg"]))
        noise_sigma = float(params.get("noise_sigma", 0.0))
        if noise_sigma > 0:
            rng = np.random.default_rng(spec.seed)
            out = add_gaussian_noise(out, noise_sigma, rng=rng)
        return out
    raise ValueError(f"Unknown variant kind: {kind!r}")


def generate_rectified_dataset(
    out_dir: str | Path,
    *,
    examples_dir: str | Path | None = None,
    variants: Sequence[VariantSpec] | None = None,
    always_base_sheets: bool = True,
) -> dict[str, Any]:
    """Generate Set A images + ``manifest.json``; returns the manifest payload."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if always_base_sheets:
        generate_base_sheets(out, examples_dir=examples_dir)

    clean_path = out / "rectified" / "sheet10_clean.png"
    base = cv2.imread(str(clean_path), cv2.IMREAD_GRAYSCALE)
    if base is None:
        raise FileNotFoundError(f"Missing canonical base sheet: {clean_path} (run base sheet generation first)")
    if base.shape != (CANONICAL_SIZE[1], CANONICAL_SIZE[0]):
        raise ValueError(f"Expected canonical base {CANONICAL_SIZE}, got {base.shape[1]}x{base.shape[0]}")

    specs = list(variants) if variants is not None else build_variant_specs()
    entries: list[dict[str, Any]] = []
    for spec in specs:
        rel_file = f"rectified/sheet10_{spec.label}.png"
        if spec.kind == "clean":
            image = base.copy()
        else:
            image = apply_variant(base, spec)
        _write_image(out / rel_file, image)
        entries.append(
            {
                "file": rel_file,
                "sheet_id": spec.sheet_id,
                "label": spec.label,
                "kind": spec.kind,
                "params": dict(spec.params),
                "seed": spec.seed,
                "size": [int(image.shape[1]), int(image.shape[0])],
                "channels": 1 if image.ndim == 2 else int(image.shape[2]),
            }
        )

    manifest: dict[str, Any] = {
        "version": 1,
        "generator": "experiments/make_test_data.py",
        "generator_version": GENERATOR_VERSION,
        "frame_size": list(CANONICAL_SIZE),
        "sheets_file": "sheets.json",
        "variants": entries,
    }
    _write_json(out / "manifest.json", manifest)
    return manifest


# ------------------------------------------------------ Set B synthetic scenes
@dataclass(frozen=True)
class SceneSpec:
    index: int
    condition: str
    description: str
    rotation_deg: float
    distance: str
    lighting: str
    page_height: float = 600.0
    center: tuple[int, int] = (640, 360)
    perspective_tilt_deg: float | None = None
    tilt_top_ratio: float = 0.62
    motion_blur_length: int = 0
    motion_blur_angle_deg: float = 0.0
    noise_sigma: float = 3.0
    seed: int = 1000


SCENE_SPECS: tuple[SceneSpec, ...] = (
    SceneSpec(
        index=1,
        condition="frontal_even_near",
        description="frontal, even lighting, near (baseline)",
        rotation_deg=0.0,
        distance="near",
        lighting="even",
        page_height=690.0,
        seed=1001,
    ),
    SceneSpec(
        index=2,
        condition="frontal_even_far",
        description="frontal, even lighting, far (small letters)",
        rotation_deg=0.0,
        distance="far",
        lighting="even",
        page_height=330.0,
        seed=1002,
    ),
    SceneSpec(
        index=3,
        condition="rotated_plus20",
        description="rotated +20 deg (counter-clockwise), even lighting",
        rotation_deg=20.0,
        distance="medium",
        lighting="even",
        page_height=560.0,
        seed=1003,
    ),
    SceneSpec(
        index=4,
        condition="rotated_minus30",
        description="rotated -30 deg (clockwise), even lighting",
        rotation_deg=-30.0,
        distance="medium",
        lighting="even",
        page_height=540.0,
        seed=1004,
    ),
    SceneSpec(
        index=5,
        condition="rotated_90",
        description="rotated 90 deg, even lighting",
        rotation_deg=90.0,
        distance="medium",
        lighting="even",
        page_height=540.0,
        seed=1005,
    ),
    SceneSpec(
        index=6,
        condition="perspective_tilt_35",
        description="perspective tilt ~35 deg (trapezoidal page)",
        rotation_deg=0.0,
        distance="medium",
        lighting="even",
        perspective_tilt_deg=35.0,
        tilt_top_ratio=0.62,
        noise_sigma=4.0,
        seed=1006,
    ),
    SceneSpec(
        index=7,
        condition="dim_lighting",
        description="dim lighting",
        rotation_deg=0.0,
        distance="near",
        lighting="dim",
        page_height=600.0,
        noise_sigma=6.0,
        seed=1007,
    ),
    SceneSpec(
        index=8,
        condition="side_light_half_shadow",
        description="side light with half-page shadow",
        rotation_deg=0.0,
        distance="near",
        lighting="side_light_shadow",
        page_height=600.0,
        noise_sigma=5.0,
        seed=1008,
    ),
    SceneSpec(
        index=9,
        condition="mixed_warm_lighting",
        description="mixed/warm lighting with gradient",
        rotation_deg=-8.0,
        distance="near",
        lighting="mixed_warm",
        page_height=600.0,
        noise_sigma=6.0,
        seed=1009,
    ),
    SceneSpec(
        index=10,
        condition="motion_blur",
        description="hand motion blur during capture",
        rotation_deg=10.0,
        distance="near",
        lighting="even",
        page_height=620.0,
        motion_blur_length=19,
        motion_blur_angle_deg=25.0,
        noise_sigma=5.0,
        seed=1010,
    ),
)


def _preprocess_config_metadata() -> dict[str, Any]:
    cfg = RuntimeConfig()
    return {
        "filter_name": cfg.filter_name,
        "ksize": cfg.ksize,
        "bilateral_d": cfg.bilateral_d,
        "bilateral_sigma_color": cfg.bilateral_sigma_color,
        "bilateral_sigma_space": cfg.bilateral_sigma_space,
        "threshold_mode": cfg.threshold_mode,
        "block_size": cfg.block_size,
        "adaptive_c": cfg.adaptive_c,
        "clahe": cfg.clahe,
    }


def _table_background(width: int, height: int, *, seed: int) -> np.ndarray:
    """Deterministic warm wooden-table-style BGR background."""
    rng = np.random.default_rng(seed + 7000)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    base_bgr = np.array([62.0, 94.0, 128.0], dtype=np.float32)  # warm brown
    grain = (
        1.0
        + 0.055 * np.sin(yy * 0.33 + 2.2 * np.sin(xx * 0.006 + 0.4))
        + 0.03 * np.sin(yy * 0.075 + xx * 0.002)
    )
    streaks = rng.normal(0.0, 7.0, size=(height, width)).astype(np.float32)
    streaks = cv2.GaussianBlur(streaks, (61, 3), sigmaX=18.0, sigmaY=1.2)
    texture = rng.normal(0.0, 1.5, size=(height, width)).astype(np.float32)
    lum = grain * 1.0 + (streaks + texture) / 128.0
    img = np.empty((height, width, 3), dtype=np.float32)
    for ch in range(3):
        img[:, :, ch] = base_bgr[ch] * lum
    # Gentle vignette so the frame corners are darker.
    nx = (xx - (width - 1) / 2.0) / max((width - 1) / 2.0, 1.0)
    ny = (yy - (height - 1) / 2.0) / max((height - 1) / 2.0, 1.0)
    factor = 1.0 - 0.32 * ((nx * nx + ny * ny) / 2.0)
    img *= factor[:, :, None]
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _page_transform_matrix(page_width: int, page_height: int) -> np.ndarray:
    """Canonical base pixel coords -> Example 1 page pixel coords (3x3)."""
    ox, oy, outer_w, _ = EXAMPLE_1_OUTER_BBOX
    gx, gy = GRID_ORIGIN
    scale = GRID_RENDER_SIZE / float(outer_w)
    # base = scale * page + (origin - crop_origin * scale)
    return np.array(
        [
            [scale, 0.0, gx - ox * scale],
            [0.0, scale, gy - oy * scale],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _scene_homography(
    spec: SceneSpec, page_width: int, page_height: int
) -> np.ndarray:
    """Homography mapping page pixels -> scene pixels for one scene spec."""
    src = np.array(
        [
            [0.0, 0.0],
            [page_width - 1.0, 0.0],
            [page_width - 1.0, page_height - 1.0],
            [0.0, page_height - 1.0],
        ],
        dtype=np.float32,
    )
    if spec.perspective_tilt_deg is not None:
        cx, cy = spec.center
        bottom_y = 660.0
        top_y = 90.0
        bottom_w = 560.0
        top_w = bottom_w * spec.tilt_top_ratio
        top_shift = 30.0
        dst = np.array(
            [
                [cx - top_w / 2.0 + top_shift, top_y],
                [cx + top_w / 2.0 + top_shift, top_y],
                [cx + bottom_w / 2.0, bottom_y],
                [cx - bottom_w / 2.0, bottom_y],
            ],
            dtype=np.float32,
        )
        if spec.rotation_deg:
            rot = cv2.getRotationMatrix2D((cx, cy), spec.rotation_deg, 1.0)
            ones = np.ones((4, 1), dtype=np.float32)
            dst = (rot @ np.hstack([dst, ones]).T).T.astype(np.float32)
        return cv2.getPerspectiveTransform(src, dst).astype(np.float64)

    scale = spec.page_height / float(page_height)
    rot = cv2.getRotationMatrix2D((page_width / 2.0, page_height / 2.0), spec.rotation_deg, scale)
    rot[0, 2] += spec.center[0] - page_width / 2.0
    rot[1, 2] += spec.center[1] - page_height / 2.0
    homography = np.vstack([rot, [0.0, 0.0, 1.0]]).astype(np.float64)
    return homography


def _scale_bgr(image: np.ndarray, gains_bgr: Sequence[float]) -> np.ndarray:
    out = image.astype(np.float32) * np.asarray(gains_bgr, dtype=np.float32)[None, None, :]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _apply_scene_lighting(scene: np.ndarray, lighting: str) -> np.ndarray:
    height, width = scene.shape[:2]
    if lighting == "even":
        return scene
    if lighting == "dim":
        return _scale_bgr(scene, (0.38, 0.38, 0.38))
    if lighting == "side_light_shadow":
        out = apply_illumination_gradient(scene, start=1.0, end=0.52)
        out = apply_shadow(
            out,
            strength=0.45,
            center=(width * 0.68, height * 0.55),
            axes=(width * 0.36, height * 0.62),
        )
        return out
    if lighting == "mixed_warm":
        out = _scale_bgr(scene, (0.80, 0.94, 1.14))
        out = apply_illumination_gradient(out, start=1.0, end=0.66)
        return out
    raise ValueError(f"Unknown scene lighting: {lighting!r}")


def render_synthetic_scene(
    page_bgr: np.ndarray,
    spec: SceneSpec,
    *,
    canvas_size: Sequence[int] = CANONICAL_SIZE,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Render one synthetic table scene; returns ``(scene_bgr, geometry_info)``."""
    width, height = (int(v) for v in canvas_size)
    page_h, page_w = page_bgr.shape[:2]
    homography = _scene_homography(spec, page_w, page_h)

    background = _table_background(width, height, seed=spec.seed)
    alpha = cv2.warpPerspective(
        np.full((page_h, page_w), 255, dtype=np.uint8),
        homography,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    warped = cv2.warpPerspective(
        page_bgr,
        homography,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    # Soft drop shadow behind the paper.
    alpha_f = alpha.astype(np.float32) / 255.0
    shadow = cv2.GaussianBlur(alpha_f, (41, 41), sigmaX=14.0, sigmaY=14.0)
    shift = np.float32([[1, 0, 10], [0, 1, 14]])
    shadow = cv2.warpAffine(shadow, shift, (width, height))
    bg_f = background.astype(np.float32) * (1.0 - 0.30 * shadow)[:, :, None]
    scene = bg_f * (1.0 - alpha_f[:, :, None]) + warped.astype(np.float32) * alpha_f[:, :, None]
    scene_u8 = np.clip(np.rint(scene), 0, 255).astype(np.uint8)

    scene_u8 = _apply_scene_lighting(scene_u8, spec.lighting)
    if spec.motion_blur_length > 0:
        scene_u8 = motion_blur(
            scene_u8, spec.motion_blur_length, spec.motion_blur_angle_deg
        )
    if spec.noise_sigma > 0:
        scene_u8 = add_gaussian_noise(
            scene_u8, spec.noise_sigma, rng=np.random.default_rng(spec.seed)
        )

    page_corners = np.array(
        [[0.0, 0.0], [page_w - 1.0, 0.0], [page_w - 1.0, page_h - 1.0], [0.0, page_h - 1.0]],
        dtype=np.float64,
    )
    quad = cv2.perspectiveTransform(page_corners.reshape(-1, 1, 2), homography).reshape(-1, 2)

    t_base_from_page = _page_transform_matrix(page_w, page_h)
    homography_scene_to_base = t_base_from_page @ np.linalg.inv(homography)
    homography_scene_to_base = homography_scene_to_base / homography_scene_to_base[2, 2]

    geometry = {
        "page_quad": [_round_list(point, 2) for point in quad],
        "homography_page_to_scene": [[round(float(v), 8) for v in row] for row in homography],
        "homography_scene_to_canonical": [
            [round(float(v), 8) for v in row] for row in homography_scene_to_base
        ],
        "canonical_size": [width, height],
    }
    return scene_u8, geometry


def _load_scene_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read scene manifest {path}: {exc}") from exc
    entries = data.get("snapshots", []) if isinstance(data, dict) else []
    return [dict(item) for item in entries if isinstance(item, dict)]


def generate_synthetic_scenes(
    scenes_out: str | Path,
    *,
    examples_dir: str | Path | None = None,
    specs: Sequence[SceneSpec] | None = None,
) -> dict[str, Any]:
    """Generate synthetic Set B scenes + manifest (preserves existing real snapshots)."""
    out = Path(scenes_out)
    examples = Path(examples_dir) if examples_dir is not None else REPO_ROOT / "Examples"
    out.mkdir(parents=True, exist_ok=True)
    page_path = examples / "example_1.png"
    page_bgr = cv2.imread(str(page_path), cv2.IMREAD_COLOR)
    if page_bgr is None:
        raise FileNotFoundError(f"Could not read example page: {page_path}")

    wanted = list(specs) if specs is not None else list(SCENE_SPECS)
    saved_at = datetime.now().astimezone().isoformat(timespec="seconds")
    config_meta = _preprocess_config_metadata()
    new_entries: list[dict[str, Any]] = []
    for spec in wanted:
        scene, geometry = render_synthetic_scene(page_bgr, spec)
        filename = f"snap_{spec.index:02d}_{spec.condition}.png"
        _write_image(out / filename, scene)
        degradations: dict[str, Any] = {"noise_sigma": float(spec.noise_sigma)}
        if spec.motion_blur_length > 0:
            degradations["motion_blur"] = {
                "length_px": int(spec.motion_blur_length),
                "angle_deg": float(spec.motion_blur_angle_deg),
            }
        entry: dict[str, Any] = {
            "file": filename,
            "saved_at": saved_at,
            "frame_index": int(spec.index - 1),
            "source": f"synthetic_scene:{_display_path(page_path)}",
            "source_kind": "synthetic_scene",
            "is_live": False,
            "mirror": False,
            "resolution": [int(scene.shape[1]), int(scene.shape[0])],
            "condition": spec.condition,
            "notes": (
                "SYNTHETIC FALLBACK (no camera): " + spec.description
                + ". Replace/supplement with real camera snapshots before evaluation."
            ),
            "rotation_deg": float(spec.rotation_deg),
            "perspective_tilt_deg": (
                float(spec.perspective_tilt_deg)
                if spec.perspective_tilt_deg is not None
                else None
            ),
            "distance": spec.distance,
            "lighting": spec.lighting,
            "sheet_id": "example_1_10x10",
            "page_source": _display_path(page_path),
            "degradations": degradations,
            "config": config_meta,
            "scene": geometry,
        }
        new_entries.append(entry)

    manifest_path = out / "manifest.json"
    existing = _load_scene_manifest(manifest_path)
    preserved = [item for item in existing if item.get("source_kind") != "synthetic_scene"]
    merged = sorted(
        preserved + new_entries,
        key=lambda item: (str(item.get("file", "")), int(item.get("frame_index", 0))),
    )
    manifest = {
        "version": 1,
        "updated_at": saved_at,
        "snapshots": merged,
    }
    _write_json(manifest_path, manifest)
    return manifest


# ------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate deterministic T1 test data (Set A sheets + Set B synthetic scenes)."
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT_DIR,
        help=f"Set A output directory (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--scenes-out",
        default=DEFAULT_SCENES_OUT_DIR,
        help=f"Set B synthetic snapshot directory (default: {DEFAULT_SCENES_OUT_DIR}).",
    )
    parser.add_argument(
        "--examples",
        default=str(REPO_ROOT / "Examples"),
        help="Directory containing example_1.png / example_2.jpg / words.txt.",
    )
    mode = parser.add_argument_group("modes (default: --all if none given)")
    mode.add_argument("--all", action="store_true", help="Generate Set A and Set B synthetic scenes.")
    mode.add_argument("--sheets", action="store_true", help="Generate Set A rectified sheets only.")
    mode.add_argument("--scenes", action="store_true", help="Generate Set B synthetic scenes only.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    do_sheets = bool(args.sheets or args.all)
    do_scenes = bool(args.scenes or args.all)
    if not do_sheets and not do_scenes:
        do_sheets = do_scenes = True

    examples = Path(args.examples)
    if do_sheets:
        manifest = generate_rectified_dataset(args.out, examples_dir=examples)
        print(
            f"Set A: wrote {len(manifest['variants'])} variants + sheets.json under {Path(args.out)}"
        )
    if do_scenes:
        scene_manifest = generate_synthetic_scenes(args.scenes_out, examples_dir=examples)
        synthetic = [
            e for e in scene_manifest["snapshots"] if e.get("source_kind") == "synthetic_scene"
        ]
        print(
            f"Set B: wrote {len(synthetic)} synthetic scenes under {Path(args.scenes_out)} "
            f"(manifest entries total: {len(scene_manifest['snapshots'])})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
