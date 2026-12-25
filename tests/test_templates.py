"""Tests for T3 templates: normalized glyphs, feature library and NCC scoring."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from ar_wordsearch.templates import (
    ALPHABET,
    GLYPH_INNER,
    GLYPH_SIZE,
    SCORING_MODES,
    TEMPLATE_FONTS,
    TemplateLibrary,
    build_template_library,
    count_holes,
    default_library,
    features_from_bitmap,
    glyph_bounding_box,
    glyph_vector,
    glyph_vectors,
    match_template_score,
    normalize_glyph_mask,
    render_glyph_template,
)


def test_default_library_has_five_fonts_and_full_alphabet():
    lib = default_library()
    assert len(TEMPLATE_FONTS) >= 4
    assert lib.fonts == tuple(name for name, _fid in TEMPLATE_FONTS)
    assert len(lib.fonts) == 5
    assert lib.letters == tuple(ALPHABET)
    assert lib.n_templates == 26 * 5
    assert lib.size == GLYPH_SIZE
    assert lib.template_scores.shape == (130, GLYPH_SIZE * GLYPH_SIZE)
    for template in lib.templates:
        assert template.bitmap.shape == (GLYPH_SIZE, GLYPH_SIZE)
        assert template.bitmap.dtype == np.float32
        assert 0.0 <= float(template.bitmap.min()) <= float(template.bitmap.max()) <= 1.0
        assert template.features.holes >= 0
        assert template.features.aspect > 0


def test_build_template_library_custom_subset_and_empty_rejected():
    lib = build_template_library(
        alphabet="AB",
        fonts=(("simplex", cv2.FONT_HERSHEY_SIMPLEX),),
        size=28,
        inner=24,
    )
    assert lib.n_templates == 2
    assert lib.letters == ("A", "B")
    vectors = np.stack([glyph_vector(item.bitmap) for item in lib.templates])
    scores, ncc = lib.score_vectors(vectors, mode="template")
    assert scores.shape == (2, len(ALPHABET))
    assert int(np.argmax(scores[0])) == ALPHABET.index("A")
    assert int(np.argmax(scores[1])) == ALPHABET.index("B")
    # Absent letters are filled with -1 in template mode.
    assert scores[0, ALPHABET.index("C")] == -1.0
    assert ncc.shape == (2, 2)

    with pytest.raises(ValueError, match="at least one template"):
        TemplateLibrary(())


def test_normalize_glyph_mask_crops_scales_centers_and_measures():
    mask = np.zeros((60, 80), dtype=np.uint8)
    mask[10:30, 20:70] = 1  # 50x20 ink block -> wide aspect 2.5
    result = normalize_glyph_mask(mask, size=28, inner=24)
    assert result is not None
    bitmap, features = result
    assert bitmap.shape == (28, 28)
    assert bitmap.dtype == np.float32
    bbox = glyph_bounding_box(bitmap)
    assert bbox is not None
    x, y, w, h = bbox
    assert max(w, h) in (GLYPH_INNER - 1, GLYPH_INNER)
    assert abs((x + (w - 1) / 2.0) - 13.5) <= 1.0
    assert abs((y + (h - 1) / 2.0) - 13.5) <= 1.0
    assert features.aspect > 2.0
    assert features.holes == 0
    assert 0.0 < features.ink_ratio < 1.0

    # Empty mask cannot be normalized; invalid input raises.
    assert normalize_glyph_mask(np.zeros((10, 10), dtype=np.uint8)) is None
    with pytest.raises(ValueError, match="non-empty"):
        normalize_glyph_mask(np.zeros((0, 0), dtype=np.uint8))


def test_glyph_features_holes_and_bounding_box():
    # Draw a ring-like glyph with one hole and a filled rectangle with none.
    ring = np.zeros((40, 40), dtype=np.uint8)
    cv2.rectangle(ring, (8, 4), (31, 35), 255, -1)
    cv2.rectangle(ring, (14, 11), (25, 28), 0, -1)
    assert count_holes(ring) == 1
    features = features_from_bitmap(ring)
    assert features.holes == 1
    assert features.aspect > 0.5

    two_holes = np.zeros((40, 40), dtype=np.uint8)
    cv2.rectangle(two_holes, (4, 4), (35, 35), 255, -1)
    cv2.rectangle(two_holes, (8, 8), (16, 16), 0, -1)
    cv2.rectangle(two_holes, (23, 23), (31, 31), 0, -1)
    assert count_holes(two_holes) == 2

    block = np.zeros((40, 40), dtype=np.uint8)
    block[10:30, 5:35] = 255
    assert glyph_bounding_box(block) == (5, 10, 30, 20)
    assert glyph_bounding_box(np.zeros((5, 5), dtype=np.uint8)) is None
    assert count_holes(np.zeros((5, 5), dtype=np.uint8)) == 0
    assert features_from_bitmap(np.zeros((5, 5), dtype=np.uint8)).holes == 0


def test_rendered_templates_have_expected_lookalike_features():
    lib = default_library()
    holes_of = {ch: {f.holes for f in lib.letter_feature_variants(ch)} for ch in ALPHABET}
    assert holes_of["F"] == {0}
    assert holes_of["P"] == {1}
    assert holes_of["O"] == {1}
    assert holes_of["B"] == {2}
    assert 0 in holes_of["C"] and 0 in holes_of["G"]
    assert holes_of["D"] == {1}
    # Aspect ratio separates narrow I from wider L/U/V letters.
    i_asp = max(f.aspect for f in lib.letter_feature_variants("I"))
    l_asp = min(f.aspect for f in lib.letter_feature_variants("L"))
    assert i_asp < l_asp
    rendered = render_glyph_template("A", cv2.FONT_HERSHEY_SIMPLEX)
    assert rendered is not None
    bitmap, features = rendered
    assert bitmap.shape == (GLYPH_SIZE, GLYPH_SIZE)
    assert features.holes == 1
    with pytest.raises(ValueError, match="single alphabetic"):
        render_glyph_template("AB", cv2.FONT_HERSHEY_SIMPLEX)


def test_glyph_vectors_are_zero_mean_unit_norm_and_batched():
    lib = default_library()
    sample = np.stack([item.bitmap for item in lib.templates[:6]])
    batch = glyph_vectors(sample)
    assert batch.shape == (6, GLYPH_SIZE * GLYPH_SIZE)
    for index in range(6):
        single = glyph_vector(sample[index])
        np.testing.assert_allclose(batch[index], single, atol=1e-6)
        assert abs(float(single.mean())) < 1e-5
        assert abs(float(np.linalg.norm(single)) - 1.0) < 1e-5
    with pytest.raises(ValueError, match="shape"):
        glyph_vectors(np.zeros((2, 4), dtype=np.float32))


def test_match_template_helper_agrees_with_vector_ncc():
    lib = default_library()
    template = lib.templates[0]
    own = match_template_score(template.bitmap, template.bitmap)
    assert own == pytest.approx(1.0, abs=1e-5)

    rng = np.random.default_rng(0)
    patch = template.bitmap + rng.normal(0, 0.15, template.bitmap.shape).astype(np.float32)
    patch = patch.astype(np.float32)
    score = match_template_score(patch, template.bitmap)
    vectors = glyph_vectors(np.stack([patch, template.bitmap]))
    expected = float(np.dot(vectors[0], vectors[1]))
    assert score == pytest.approx(expected, abs=1e-4)

    # Scorer with template mode reproduces the raw NCC value.
    letter_scores, ncc = lib.score_vectors(vectors[:1], mode="template")
    assert float(ncc[0, 0]) == pytest.approx(score, abs=1e-4)
    assert letter_scores.shape == (1, 26)
    with pytest.raises(ValueError, match="same-shape"):
        match_template_score(np.zeros((4, 4)), np.zeros((3, 3)))


def test_score_vectors_modes_and_validation():
    lib = default_library()
    glyphs = [render_glyph_template(ch, cv2.FONT_HERSHEY_SIMPLEX) for ch in "FPOQAB"]
    assert all(item is not None for item in glyphs)
    bitmaps = np.stack([item[0] for item in glyphs])
    aspects = np.asarray([item[1].aspect for item in glyphs], dtype=np.float32)
    holes = np.asarray([item[1].holes for item in glyphs], dtype=np.int32)
    vectors = glyph_vectors(bitmaps)

    assert set(SCORING_MODES) == {"template", "aspect", "holes", "combined"}
    template_scores, ncc = lib.score_vectors(vectors, mode="template")
    for index, ch in enumerate("FPOQAB"):
        assert int(np.argmax(template_scores[index])) == ALPHABET.index(ch)
        assert float(template_scores[index, ALPHABET.index(ch)]) == pytest.approx(
            float(ncc[index].max()), abs=1e-5
        )

    for mode in ("aspect", "holes", "combined"):
        scores, _ = lib.score_vectors(vectors, aspects, holes, mode=mode)
        assert scores.shape == (6, 26)
        assert float(scores.min()) >= 0.0
        for index, ch in enumerate("FPOQAB"):
            assert int(np.argmax(scores[index])) == ALPHABET.index(ch)

    # Combined shape similarity reduces a wrong-hole lookalike relative to NCC.
    f_vec = vectors[:1]
    f_aspect = aspects[:1]
    f_holes = holes[:1]
    wrong_holes = np.array([2], dtype=np.int32)  # F has 0 holes; 2 is maximally wrong
    plain, _ = lib.score_vectors(f_vec, f_aspect, f_holes, mode="template")
    penalized, _ = lib.score_vectors(f_vec, f_aspect, wrong_holes, mode="combined")
    assert float(penalized[0, ALPHABET.index("F")]) < float(plain[0, ALPHABET.index("F")])

    with pytest.raises(ValueError, match="N, 784"):
        lib.score_vectors(np.zeros((1, 10), dtype=np.float32))
    with pytest.raises(ValueError, match="requires aspects and holes"):
        lib.score_vectors(vectors, mode="combined")
    with pytest.raises(ValueError, match="mode must be one of"):
        lib.score_vectors(vectors, mode="bogus")
