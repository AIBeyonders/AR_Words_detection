"""Letter templates and normalized glyph features for the T3 reader.

The reader is purely classical: every A-Z template is rendered with OpenCV's
Hershey vector fonts (five distinct font faces), separated from the background,
normalised to a canonical centred bitmap and compared with normalized
cross-correlation (template matching).  No OCR engine or learned model is used.

Glyph representation
--------------------
* A glyph mask is cropped to its ink bounding box, resized preserving aspect
  ratio so its longer side fits in ``GLYPH_INNER`` pixels and centred in a
  ``GLYPH_SIZE x GLYPH_SIZE`` float32 canvas (ink=1, background=0).
* Secondary shape features (``aspect = width / height``, enclosed ``holes``
  count and ink density) are measured on the same normalised bitmap.
* ``TemplateLibrary`` stores the 26 x 5 templates both as bitmaps and as
  zero-mean unit-norm vectors, so one glyph's scores against all templates are
  computed by a single matrix multiplication.  This is mathematically the same
  normalized cross-correlation (TM_CCOEFF_NORMED) returned by
  :func:`cv2.matchTemplate` for same-sized single-window patches; the scalar
  helper :func:`match_template_score` exposes the OpenCV call directly and is
  checked for agreement in the test-suite.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Sequence

import cv2
import numpy as np

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GLYPH_SIZE = 28
GLYPH_INNER = 24

# At least four distinct font faces are required by the project description;
# five OpenCV Hershey faces keep the library self-contained and deterministic.
TEMPLATE_FONTS: tuple[tuple[str, int], ...] = (
    ("simplex", cv2.FONT_HERSHEY_SIMPLEX),
    ("plain", cv2.FONT_HERSHEY_PLAIN),
    ("duplex", cv2.FONT_HERSHEY_DUPLEX),
    ("complex", cv2.FONT_HERSHEY_COMPLEX),
    ("triplex", cv2.FONT_HERSHEY_TRIPLEX),
)

TEMPLATE_CANVAS = 192
TEMPLATE_FONT_SCALE = 4.0
TEMPLATE_THICKNESS = 4

# Relative weights of the secondary shape features in ``combined`` scoring.
# The template NCC dominates; aspect ratio and hole count act as tie-breakers
# for similar letter shapes (O/Q, D/O, I/L, U/V, ...).
ASPECT_WEIGHT = 0.08
HOLES_WEIGHT = 0.05
SCORING_MODES = ("template", "aspect", "holes", "combined")


@dataclass(frozen=True)
class GlyphFeatures:
    """Shape descriptors measured on a normalised glyph bitmap."""

    aspect: float
    holes: int
    ink_ratio: float


@dataclass(frozen=True)
class LetterTemplate:
    letter: str
    font: str
    bitmap: np.ndarray
    features: GlyphFeatures


@dataclass
class TemplateLibrary:
    """All A-Z templates from several fonts plus precomputed scorer arrays."""

    templates: tuple[LetterTemplate, ...]
    size: int = GLYPH_SIZE
    _vectors: np.ndarray = field(init=False, repr=False)
    _font_names: tuple[str, ...] = field(init=False, repr=False)
    _aspects: np.ndarray = field(init=False, repr=False)
    _holes: np.ndarray = field(init=False, repr=False)
    _letter_indices: dict[str, np.ndarray] = field(init=False, repr=False)
    _letter_features: dict[str, tuple[GlyphFeatures, ...]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.templates:
            raise ValueError("TemplateLibrary requires at least one template")
        size = int(self.templates[0].bitmap.shape[0])
        for item in self.templates:
            if item.bitmap.shape != (size, size):
                raise ValueError("All templates must share one square bitmap shape")
        self.size = size
        # Group templates contiguously by alphabet letter so per-letter maxima
        # are a single vectorized reduceat call.
        alphabet_order = {ch: i for i, ch in enumerate(ALPHABET)}
        ordered = sorted(
            enumerate(self.templates),
            key=lambda pair: (alphabet_order.get(pair[1].letter, 99), pair[0]),
        )
        self.templates = tuple(item for _idx, item in ordered)
        groups: list[tuple[str, int, int]] = []
        start = 0
        while start < len(self.templates):
            letter = self.templates[start].letter
            end = start + 1
            while end < len(self.templates) and self.templates[end].letter == letter:
                end += 1
            groups.append((letter, start, end))
            start = end
        self._vectors = np.stack([glyph_vector(item.bitmap) for item in self.templates]).astype(
            np.float32
        )
        self._font_names = tuple(item.font for item in self.templates)
        self._aspects = np.asarray(
            [item.features.aspect for item in self.templates], dtype=np.float64
        )
        self._holes = np.asarray([item.features.holes for item in self.templates], dtype=np.int32)
        self._letter_indices = {
            letter: np.arange(start, end, dtype=np.int64) for letter, start, end in groups
        }
        self._letter_starts = np.asarray([start for _letter, start, _end in groups], dtype=np.int64)
        self._letter_features = {
            letter: tuple(item.features for item in self.templates[start:end])
            for letter, start, end in groups
        }
        # Ensure columns exist for every alphabet letter even if a library
        # omitted some (with the default library all 26 are present).
        self._group_letters = tuple(letter for letter, _start, _end in groups)
        self._column_of_letter = {
            letter: idx for idx, letter in enumerate(self._group_letters)
        }

    @property
    def fonts(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self._font_names))

    @property
    def letters(self) -> tuple[str, ...]:
        return tuple(self._letter_indices.keys())

    @property
    def n_templates(self) -> int:
        return len(self.templates)

    @property
    def template_scores(self) -> np.ndarray:
        """``(n_templates, D)`` zero-mean unit-norm template vectors."""
        return self._vectors

    def letter_feature_variants(self, letter: str) -> tuple[GlyphFeatures, ...]:
        return self._letter_features.get(letter.upper(), ())

    def _reduce_letters(self, template_scores: np.ndarray) -> np.ndarray:
        """Max-reduce contiguous letter groups into ``(N, len(groups))``."""
        return np.maximum.reduceat(template_scores, self._letter_starts, axis=1).astype(
            np.float32
        )

    def score_vectors(
        self,
        vectors: np.ndarray,
        aspects: np.ndarray | None = None,
        holes: np.ndarray | None = None,
        *,
        mode: str = "combined",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Score normalised glyph vectors against all templates.

        ``vectors`` has shape ``(N, D)`` with zero-mean unit-norm rows.  Returns
        ``(letter_scores, template_ncc)`` where ``letter_scores`` has shape
        ``(N, 26)`` (columns follow ``ALPHABET``) and ``template_ncc`` shape
        ``(N, n_templates)`` in ``[-1, 1]``.

        Modes
        -----
        ``"template"``
            Best raw template NCC per letter (no shape features).
        ``"aspect"`` / ``"holes"``
            NCC clipped to ``[0, 1]`` multiplied by an aspect-ratio or
            hole-count similarity factor.
        ``"combined"``
            Both similarity factors; a second feature set used to separate
            look-alike letters (holes for F/P or O/Q, aspect for I/L or U/V).
        """
        if mode not in SCORING_MODES:
            raise ValueError(f"mode must be one of {SCORING_MODES}, got {mode!r}")
        q = np.asarray(vectors, dtype=np.float32)
        if q.ndim != 2 or q.shape[1] != self._vectors.shape[1]:
            raise ValueError(
                f"vectors must have shape (N, {self._vectors.shape[1]}), got {q.shape}"
            )
        ncc = np.clip(q @ self._vectors.T, -1.0, 1.0)
        if mode == "template":
            letter_grouped = self._reduce_letters(ncc)
            return self._alphabet_columns(letter_grouped, fill=-1.0), ncc

        n = q.shape[0]
        if aspects is None or holes is None:
            raise ValueError(f"{mode!r} scoring requires aspects and holes arrays")
        aspect_arr = np.asarray(aspects, dtype=np.float32).reshape(n, 1)
        hole_arr = np.asarray(holes, dtype=np.int32).reshape(n, 1)
        base = np.clip(ncc, 0.0, 1.0)
        tpl_aspects = self._aspects.astype(np.float32, copy=False)
        ratio = np.minimum(aspect_arr, tpl_aspects[None, :]) / np.maximum(
            aspect_arr, tpl_aspects[None, :]
        )
        ratio = np.nan_to_num(ratio, nan=0.0, posinf=0.0, neginf=0.0)
        hole_sim = (hole_arr == self._holes[None, :]).astype(np.float32)
        aw = ASPECT_WEIGHT if mode in ("aspect", "combined") else 0.0
        hw = HOLES_WEIGHT if mode in ("holes", "combined") else 0.0
        penalty = 1.0 - aw * (1.0 - ratio) - hw * (1.0 - hole_sim)
        tpl_scores = base * penalty.astype(np.float32, copy=False)
        letter_grouped = self._reduce_letters(tpl_scores)
        return self._alphabet_columns(letter_grouped, fill=0.0), ncc

    def _alphabet_columns(self, grouped: np.ndarray, *, fill: float) -> np.ndarray:
        """Place grouped columns into the fixed 26-column alphabet order."""
        if (
            len(self._group_letters) == len(ALPHABET)
            and self._group_letters == tuple(ALPHABET)
        ):
            return grouped.astype(np.float32, copy=False)
        out = np.full((grouped.shape[0], len(ALPHABET)), fill, dtype=np.float32)
        for letter, col in self._column_of_letter.items():
            out[:, ALPHABET.index(letter)] = grouped[:, col]
        return out


def glyph_bounding_box(bitmap: np.ndarray, threshold: float = 0.5) -> tuple[int, int, int, int] | None:
    """Return ``(x, y, w, h)`` of ink inside a normalised glyph bitmap."""
    arr = np.asarray(bitmap)
    if arr.ndim != 2 or arr.size == 0:
        return None
    mask = arr > threshold
    if not bool(mask.any()):
        return None
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    if w <= 0 or h <= 0:
        return None
    return int(x), int(y), int(w), int(h)


def count_holes(bitmap: np.ndarray, threshold: float = 0.5) -> int:
    """Count enclosed background regions (letter holes) in a glyph bitmap."""
    mask = np.asarray(bitmap) > threshold
    if not np.any(mask):
        return 0
    background = (~mask).astype(np.uint8)
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        background, connectivity=4
    )
    if count <= 2:
        return 0
    areas = stats[:, cv2.CC_STAT_AREA]
    interior = areas >= 2
    interior[0] = False
    # Labels touching the bitmap border are exterior background, not holes.
    border_labels = np.unique(
        np.concatenate(
            (background[0, :], background[-1, :], background[:, 0], background[:, -1])
        )
    )
    interior[border_labels[border_labels > 0]] = False
    return int(np.count_nonzero(interior))


def features_from_bitmap(bitmap: np.ndarray) -> GlyphFeatures:
    """Measure aspect ratio, hole count and ink density on a canonical bitmap."""
    arr = np.asarray(bitmap, dtype=np.float32)
    bbox = glyph_bounding_box(arr)
    if bbox is None:
        return GlyphFeatures(aspect=0.0, holes=0, ink_ratio=0.0)
    _x, _y, w, h = bbox
    aspect = float(w) / float(max(h, 1))
    holes = count_holes(arr)
    ink_ratio = float(np.clip(arr, 0.0, 1.0).mean())
    return GlyphFeatures(aspect=aspect, holes=holes, ink_ratio=ink_ratio)


def _count_canonical_holes(bitmap: np.ndarray) -> int:
    """Fast hole count for a canonical glyph bitmap.

    Equivalent to :func:`count_holes` on the normalised 28x28 canvas (which
    always has at least one background pixel border and no artefact smaller
    than 2.5 contour-area units).  ``findContours`` with ``RETR_CCOMP`` exposes
    holes as child contours and is roughly 3x faster than a second connected
    components pass over the tiny canvas.
    """
    mask = (np.asarray(bitmap) > 0.5).astype(np.uint8)
    if not mask.any():
        return 0
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or len(contours) <= 1:
        return 0
    return int(
        sum(
            1
            for idx, hierarchy_row in enumerate(hierarchy[0])
            if hierarchy_row[3] != -1
            and cv2.contourArea(contours[idx]) >= 2.5
        )
    )


def _place_glyph_crop(
    crop: np.ndarray,
    *,
    size: int = GLYPH_SIZE,
    inner: int = GLYPH_INNER,
) -> tuple[np.ndarray, GlyphFeatures]:
    """Scale one cropped binary glyph into the canonical canvas and measure it."""
    h, w = crop.shape
    binary = np.asarray(crop, dtype=np.float32)
    scale = float(inner) / float(max(w, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(binary, (new_w, new_h), interpolation=interpolation)
    np.clip(resized, 0.0, 1.0, out=resized)
    canvas = np.zeros((size, size), dtype=np.float32)
    x0 = (size - new_w) // 2
    y0 = (size - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized

    # The crop is a tight component bounding box, so the resized ink extent
    # can be measured directly without a second full-bitmap boundingRect pass.
    ink_mask = np.asarray(resized > 0.5, dtype=np.uint8)
    if bool(ink_mask.any()):
        _x, _y, bbox_w, bbox_h = cv2.boundingRect(ink_mask)
        aspect = float(bbox_w) / float(max(bbox_h, 1))
    else:
        aspect = 0.0
    ink_ratio = float(resized.sum(dtype=np.float64)) / float(size * size)
    return canvas, GlyphFeatures(
        aspect=aspect,
        holes=_count_canonical_holes(canvas),
        ink_ratio=ink_ratio,
    )


def normalize_glyph_mask(
    mask: np.ndarray,
    *,
    size: int = GLYPH_SIZE,
    inner: int = GLYPH_INNER,
) -> tuple[np.ndarray, GlyphFeatures] | None:
    """Crop, scale preserving aspect and centre one binary glyph mask.

    Returns ``(float32_bitmap, features)`` in ``[0, 1]`` or ``None`` if the
    mask is empty.
    """
    arr = np.asarray(mask)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("mask must be a non-empty 2-D array")
    binary = (arr > 0).astype(np.uint8)
    bbox = glyph_bounding_box(binary, threshold=0.5)
    if bbox is None:
        return None
    x, y, w, h = bbox
    return _place_glyph_crop(binary[y : y + h, x : x + w], size=size, inner=inner)


def glyph_vector(bitmap: np.ndarray) -> np.ndarray:
    """Zero-mean unit-norm flattened vector (TM_CCOEFF_NORMED factor)."""
    vector = np.asarray(bitmap, dtype=np.float32).reshape(-1).copy()
    vector -= float(vector.mean())
    norm = float(np.linalg.norm(vector))
    if norm > 1e-8:
        vector /= norm
    return vector


def glyph_vectors(bitmaps: np.ndarray) -> np.ndarray:
    """Vectorized zero-mean unit-norm flattening for a batch of glyph bitmaps."""
    arr = np.asarray(bitmaps, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"bitmaps must have shape (M, H, W), got {arr.shape}")
    flat = arr.reshape(arr.shape[0], -1).copy()
    flat -= flat.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    safe = np.where(norms > 1e-8, norms, 1.0)
    return flat / safe


def match_template_score(image: np.ndarray, template: np.ndarray) -> float:
    """Single normalized-cross-correlation score via ``cv2.matchTemplate``.

    Both inputs must have the same shape (a single patch); returns a float in
    ``[-1, 1]``.
    """
    img = np.asarray(image, dtype=np.float32)
    tpl = np.asarray(template, dtype=np.float32)
    if img.shape != tpl.shape or img.ndim != 2:
        raise ValueError(
            f"image and template must be same-shape 2-D arrays, got {img.shape} and {tpl.shape}"
        )
    result = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
    value = float(result[0, 0])
    if not np.isfinite(value):
        return 0.0
    return float(np.clip(value, -1.0, 1.0))


def render_glyph_template(
    letter: str,
    font_id: int,
    *,
    canvas: int = TEMPLATE_CANVAS,
    font_scale: float = TEMPLATE_FONT_SCALE,
    thickness: int = TEMPLATE_THICKNESS,
    size: int = GLYPH_SIZE,
    inner: int = GLYPH_INNER,
) -> tuple[np.ndarray, GlyphFeatures] | None:
    """Render one uppercase letter with an OpenCV Hershey font and normalise it."""
    if len(letter) != 1 or not letter.isalpha():
        raise ValueError(f"Expected a single alphabetic letter, got {letter!r}")
    ch = letter.upper()
    page = np.full((canvas, canvas), 255, dtype=np.uint8)
    (tw, th), base = cv2.getTextSize(ch, font_id, font_scale, thickness)
    x = max(0, (canvas - tw) // 2)
    y = max(th, (canvas + th) // 2 - base // 2)
    cv2.putText(page, ch, (x, y), font_id, font_scale, 0, thickness, cv2.LINE_AA)
    mask = (page < 128).astype(np.uint8)
    return normalize_glyph_mask(mask, size=size, inner=inner)


def build_template_library(
    *,
    alphabet: str = ALPHABET,
    fonts: Sequence[tuple[str, int]] = TEMPLATE_FONTS,
    size: int = GLYPH_SIZE,
    inner: int = GLYPH_INNER,
) -> TemplateLibrary:
    """Render A-Z for each font face and build a :class:`TemplateLibrary`."""
    templates: list[LetterTemplate] = []
    for letter in alphabet:
        for font_name, font_id in fonts:
            rendered = render_glyph_template(
                letter, font_id, size=size, inner=inner
            )
            if rendered is None:
                continue
            bitmap, features = rendered
            templates.append(
                LetterTemplate(
                    letter=letter,
                    font=font_name,
                    bitmap=bitmap,
                    features=features,
                )
            )
    if not templates:
        raise RuntimeError("No letter templates could be rendered")
    return TemplateLibrary(tuple(templates), size=size)


@lru_cache(maxsize=1)
def default_library() -> TemplateLibrary:
    """Return the cached default A-Z x 5-font template library."""
    return build_template_library()
