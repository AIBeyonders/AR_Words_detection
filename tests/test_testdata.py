"""Tests for Phase 4 test-data generation (sheets, degradations, synthetic scenes)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.preprocess import sharpness
from ar_wordsearch.readability import evaluate_readability, grid_cell_boxes
from experiments import make_test_data as td

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "Examples"


def test_base_sheets_annotations_and_clean_proxy(tmp_path: Path):
    payload = td.generate_base_sheets(tmp_path, examples_dir=EXAMPLES)
    sheets = {sheet["id"]: sheet for sheet in payload["sheets"]}
    assert set(sheets) == {"example_1_10x10", "synth_12x12", "example_2_12x12"}

    ex1 = sheets["example_1_10x10"]
    assert (ex1["rows"], ex1["cols"]) == (10, 10)
    assert len(ex1["cells"]) == 100
    assert ex1["frame_size"] == [1280, 720]
    assert ex1["is_perspective"] is False
    clean = cv2.imread(str(tmp_path / ex1["rendered"]), cv2.IMREAD_GRAYSCALE)
    assert clean.shape == (720, 1280) and clean.dtype == np.uint8
    # Clean sheet is fully readable under the proxy (both thresholds).
    from ar_wordsearch.preprocess import binarize

    for mode in ("otsu", "adaptive"):
        result = evaluate_readability(binarize(clean, mode), ex1)
        assert result.score == pytest.approx(1.0)

    # Explicit cell boxes equal the derived grid boxes.
    derived = grid_cell_boxes(10, 10, ex1["grid_inner_bbox"])
    assert [
        (c.row, c.col, c.x, c.y, c.w, c.h) for c in derived
    ] == [
        (c["row"], c["col"], c["x"], c["y"], c["w"], c["h"]) for c in ex1["cells"]
    ]

    syn = sheets["synth_12x12"]
    assert (syn["rows"], syn["cols"]) == (12, 12)
    assert len(syn["cells"]) == 144
    assert len(syn["placed_words"]) == len(syn["words"]) == 9
    # Every placed word really appears in the grid letters along its placement.
    grid = syn["grid_letters"]
    for placement in syn["placed_words"]:
        r, c = placement["start"]
        dr, dc = placement["direction"]
        spelled = "".join(grid[r + dr * i][c + dc * i] for i in range(len(placement["word"])))
        assert spelled == placement["word"]
    syn_img = cv2.imread(str(tmp_path / syn["rendered"]), cv2.IMREAD_GRAYSCALE)
    assert syn_img.shape == (720, 1280)
    syn_result = evaluate_readability(binarize(syn_img, "adaptive"), syn)
    assert syn_result.score == pytest.approx(1.0)

    ex2 = sheets["example_2_12x12"]
    assert ex2["is_perspective"] is True
    assert ex2["cells"] is None
    assert (ex2["rows"], ex2["cols"]) == (12, 12)

    on_disk = json.loads((tmp_path / "sheets.json").read_text(encoding="utf-8"))
    assert on_disk["sheets"][0]["id"] == "example_1_10x10"


def test_base_sheet_generation_is_deterministic(tmp_path: Path):
    first = td.generate_base_sheets(tmp_path / "a", examples_dir=EXAMPLES)
    second = td.generate_base_sheets(tmp_path / "b", examples_dir=EXAMPLES)
    assert first == second
    for rel in ("rectified/sheet10_clean.png", "rectified/sheet12_clean.png", "sheets/sheet_12x12.png"):
        a = cv2.imread(str(tmp_path / "a" / rel), cv2.IMREAD_UNCHANGED)
        b = cv2.imread(str(tmp_path / "b" / rel), cv2.IMREAD_UNCHANGED)
        assert a is not None and b is not None
        np.testing.assert_array_equal(a, b)


def test_variant_specs_and_determinism(tmp_path: Path):
    specs = td.build_variant_specs()
    labels = [spec.label for spec in specs]
    assert len(labels) == len(set(labels)) == 42
    for expected in (
        "clean",
        "gaussian_s5",
        "gaussian_s10",
        "gaussian_s20",
        "salt_pepper_1pct",
        "salt_pepper_2pct",
        "illumination_gradient",
        "vignette",
        "shadow",
        "low_contrast",
        "motion_blur_L11_a0",
        "motion_blur_L31_a135_g10",
    ):
        assert expected in labels
    # Random variants must carry explicit fixed seeds.
    for spec in specs:
        if spec.kind in ("gaussian_noise", "salt_pepper"):
            assert isinstance(spec.seed, int)
        if spec.kind == "motion_blur" and spec.params["noise_sigma"] > 0:
            assert isinstance(spec.seed, int)

    base = np.full((96, 128), 230, dtype=np.uint8)
    cv2.rectangle(base, (30, 20), (90, 76), 0, 5)
    by_label = {spec.label: spec for spec in specs}
    for label in ("gaussian_s10", "salt_pepper_2pct", "motion_blur_L11_a0_g10"):
        spec = by_label[label]
        a = td.apply_variant(base, spec)
        b = td.apply_variant(base, spec)
        np.testing.assert_array_equal(a, b)
        assert a.shape == base.shape and a.dtype == np.uint8
        assert not np.array_equal(a, base)

    # Different seeds produce different Gaussian noise.
    other = td.VariantSpec("gaussian_s10_other", "gaussian_noise", {"sigma": 10.0}, 999)
    assert not np.array_equal(
        td.apply_variant(base, by_label["gaussian_s10"]), td.apply_variant(base, other)
    )

    # Illumination gradient darkens the left side more than the right.
    grad = td.apply_variant(base, by_label["illumination_gradient"])
    assert grad[:, :20].mean() < grad[:, -20:].mean()
    # Motion blur reduces sharpness monotonically with length.
    sharpness_values = [
        sharpness(td.apply_variant(base, by_label[f"motion_blur_L{length}_a0"]))
        for length in (5, 11, 21, 31)
    ]
    assert sharpness_values == sorted(sharpness_values, reverse=True)


def test_rectified_dataset_manifest_and_subset_generation(tmp_path: Path):
    wanted = {
        "clean",
        "gaussian_s10",
        "illumination_gradient",
        "low_contrast",
        "motion_blur_L11_a0",
        "motion_blur_L11_a0_g10",
    }
    subset = [spec for spec in td.build_variant_specs() if spec.label in wanted]
    manifest = td.generate_rectified_dataset(tmp_path, examples_dir=EXAMPLES, variants=subset)
    assert len(manifest["variants"]) == len(wanted)
    assert manifest["frame_size"] == [1280, 720]
    assert (tmp_path / "sheets.json").is_file()

    on_disk = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk == manifest
    by_label = {item["label"]: item for item in manifest["variants"]}
    for label, item in by_label.items():
        image = cv2.imread(str(tmp_path / item["file"]), cv2.IMREAD_GRAYSCALE)
        assert image is not None, label
        assert image.shape == (720, 1280)
        assert item["size"] == [1280, 720] and item["channels"] == 1
    assert by_label["gaussian_s10"]["params"] == {"sigma": 10.0}
    assert by_label["gaussian_s10"]["seed"] == 102
    assert by_label["motion_blur_L11_a0_g10"]["params"]["length"] == 11
    assert isinstance(by_label["motion_blur_L11_a0_g10"]["seed"], int)

    # Re-running with the same specs is byte-for-byte deterministic on images.
    manifest2 = td.generate_rectified_dataset(tmp_path / "again", examples_dir=EXAMPLES, variants=subset)
    assert manifest2 == manifest
    for item in manifest["variants"]:
        a = cv2.imread(str(tmp_path / item["file"]), cv2.IMREAD_GRAYSCALE)
        b = cv2.imread(str(tmp_path / "again" / item["file"]), cv2.IMREAD_GRAYSCALE)
        np.testing.assert_array_equal(a, b)


def test_synthetic_scenes_manifest_schema_and_rerun(tmp_path: Path):
    out = tmp_path / "live"
    out.mkdir()
    # Pre-existing real snapshot entry must be preserved across synthetic runs.
    real_entry = {
        "file": "snap_99_real.png",
        "source": "camera:0",
        "source_kind": "camera",
        "is_live": True,
    }
    (out / "manifest.json").write_text(
        json.dumps({"version": 1, "updated_at": "x", "snapshots": [real_entry]}), encoding="utf-8"
    )

    manifest = td.generate_synthetic_scenes(out, examples_dir=EXAMPLES)
    assert manifest["version"] == 1
    entries = manifest["snapshots"]
    synthetic = [e for e in entries if e["source_kind"] == "synthetic_scene"]
    real = [e for e in entries if e["source_kind"] == "camera"]
    assert len(synthetic) == 10 and len(real) == 1
    assert real[0]["file"] == "snap_99_real.png"

    expected_conditions = [
        "frontal_even_near",
        "frontal_even_far",
        "rotated_plus20",
        "rotated_minus30",
        "rotated_90",
        "perspective_tilt_35",
        "dim_lighting",
        "side_light_half_shadow",
        "mixed_warm_lighting",
        "motion_blur",
    ]
    for index, entry in enumerate(synthetic, start=1):
        assert entry["file"] == f"snap_{index:02d}_{expected_conditions[index - 1]}.png"
        assert entry["condition"] == expected_conditions[index - 1]
        for key in (
            "rotation_deg",
            "distance",
            "lighting",
            "notes",
            "source",
            "resolution",
            "saved_at",
            "config",
        ):
            assert key in entry
        assert entry["resolution"] == [1280, 720]
        assert entry["is_live"] is False
        assert entry["source"].startswith("synthetic_scene:")
        image = cv2.imread(str(out / entry["file"]))
        assert image is not None and image.shape == (720, 1280, 3)
        assert float(image.std()) > 5.0
    by_condition = {entry["condition"]: entry for entry in synthetic}
    assert by_condition["rotated_plus20"]["rotation_deg"] == 20.0
    assert by_condition["rotated_minus30"]["rotation_deg"] == -30.0
    assert by_condition["rotated_90"]["rotation_deg"] == 90.0
    assert by_condition["frontal_even_far"]["distance"] == "far"
    assert by_condition["dim_lighting"]["lighting"] == "dim"
    assert by_condition["motion_blur"]["degradations"]["motion_blur"]["length_px"] == 19

    # Homography stored in the manifest rectifies the baseline scene well enough
    # for the readability proxy (ground-truth warp, not T2 detection).
    from ar_wordsearch.preprocess import binarize, denoise, to_gray

    out_sheets = tmp_path / "testdata"
    td.generate_base_sheets(out_sheets, examples_dir=EXAMPLES)
    spec10 = json.loads((out_sheets / "sheets.json").read_text(encoding="utf-8"))["sheets"][0]
    baseline = cv2.imread(str(out / by_condition["frontal_even_near"]["file"]))
    homography = np.array(
        by_condition["frontal_even_near"]["scene"]["homography_scene_to_canonical"],
        dtype=np.float64,
    )
    rectified = cv2.warpPerspective(baseline, homography, (1280, 720), flags=cv2.INTER_LINEAR)
    gray = denoise(to_gray(rectified), "gaussian", ksize=3)
    result = evaluate_readability(
        binarize(gray, "adaptive", block_size=31, adaptive_c=5.0), spec10
    )
    assert result.score >= 0.8

    # Rerunning must replace synthetic entries instead of duplicating them.
    manifest_again = td.generate_synthetic_scenes(out, examples_dir=EXAMPLES)
    synthetic_again = [
        e for e in manifest_again["snapshots"] if e["source_kind"] == "synthetic_scene"
    ]
    assert len(synthetic_again) == 10
    assert len(manifest_again["snapshots"]) == 11


def test_cli_parser_modes():
    parser = td.build_parser()
    default_args = parser.parse_args([])
    assert default_args.all is False and default_args.sheets is False and default_args.scenes is False
    assert parser.parse_args(["--scenes"]).scenes is True
    assert parser.parse_args(["--all"]).all is True
    assert parser.parse_args(["--out", "x", "--scenes-out", "y"]).out == "x"
    # Malformed paths still fail clearly when generating.
    with pytest.raises(FileNotFoundError):
        td.generate_base_sheets(Path("/tmp") / "nonexistent-ar-testdata", examples_dir=Path("/nonexistent"))
