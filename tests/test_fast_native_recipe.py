import hashlib
import itertools
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from rastermoves.errors import UpscaleError
from rastermoves.refinement.disk_backed_field import (
    ASSEMBLY_PROFILE,
    apply_detail,
    assemble_structure_triplet,
    overlap_assemble,
    overlap_assemble_quantized,
    quantize,
    spectral_metrics,
    tile_plan,
)
from rastermoves.refinement.fast_native_recipe import (
    CAMERA_PROFILE,
    LEGACY_PROFILE,
    PROFILE,
    SweptNativeFieldGeometry,
    apply_structure_residual,
    assemble_native_stage,
    fast_native_depth_recipe,
    plan_native_fast_field,
    run_native_tile_batch,
    structure_condition_tile,
)
from rastermoves.refinement.overscan import OverscanGeometry, band_limited_detail


def test_exact_original_ramps_and_8k_geometry_budget():
    rows = [fast_native_depth_recipe(i) for i in range(1, 18)]
    assert rows[0]["profile"] == PROFILE and rows[0]["camera_profile"] == CAMERA_PROFILE
    old = fast_native_depth_recipe(1, profile=LEGACY_PROFILE)
    assert old["camera_profile"] == "raised-cosine-2beat-v1" and "camera_target_policy" not in old
    assert [r["structure"]["requested_strength"] for r in rows[:7]] == [
        0.05,
        0.15,
        0.25,
        0.375,
        0.5,
        0.625,
        0.75,
    ]
    assert [r["detail"]["prompt_weight"] for r in rows[:7]] == [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.75]
    assert rows[0]["structure"]["timesteps"] == [199.0]
    assert rows[0]["structure"]["static_source_residual_weight"] == 0.25
    assert rows[1]["structure"]["static_source_residual_weight"] == pytest.approx(0.75)
    assert rows[-1]["structure"]["timesteps"] == [749.0, 499.0, 249.0]
    assert rows[-1]["detail"]["band_gain"] == 1.35
    geom = OverscanGeometry.for_fast_output(1, (0.0, 0.0, 1.0, 9 / 16), (3840, 2160))
    args = {
        "structure_prompt": "synthetic structure",
        "detail_prompt": "synthetic details",
        "parent_sha256": "a" * 64,
        "model_identity": {"synthetic": True},
        "structure_seed": 1,
        "detail_seed": 1001,
        "max_disk_bytes": 100 * 1024**3,
        "max_working_bytes": 4 * 1024**3,
    }
    plan = plan_native_fast_field(geom, 1, **args)
    assert plan["geometry"]["nominal_size"] == [7680, 4320]
    assert plan["geometry"]["output_size"] == [15360, 8640]
    assert plan["tile_count"] == 299 and plan["coverage_max_error"] == 0
    assert not plan["accepted"] and plan["geometry_only"]
    with pytest.raises(UpscaleError, match="budget"):
        plan_native_fast_field(geom, 1, **{**args, "max_disk_bytes": 1})


@pytest.mark.parametrize("size", [(96, 64), (64, 96)])
def test_streaming_overlap_and_fft_match_actual_oracle(tmp_path, size):
    w, h = size
    _yy, xx = np.indices((h, w))
    base = np.full((h, w, 3), 120, np.uint8)
    candidate = np.uint8(np.rint(120 + 12 * np.sin(2 * np.pi * 0.33 * xx)))[..., None].repeat(3, -1)
    _xs, _ys, err = tile_plan(w, h, 32, 8)
    assert err <= 2e-7
    full, err = overlap_assemble(
        w, h, lambda i, x, y: candidate[y : y + 32, x : x + 32], tmp_path / "float", 32, 8
    )
    own = quantize(full, tmp_path / "rgb")
    np.testing.assert_array_equal(own, candidate)
    out, clipped = apply_detail(base, candidate, tmp_path / "scratch", tmp_path / "out")
    expected, metrics = band_limited_detail(
        Image.fromarray(base), Image.fromarray(candidate), nominal_size=(w // 2, h // 2)
    )
    np.testing.assert_array_equal(out, np.asarray(expected))
    assert clipped == 0
    stats = spectral_metrics(base, out, tmp_path / "stats")
    assert stats["band_energy_fraction"] == pytest.approx(metrics["band_energy_fraction"], abs=1e-6)


def test_native_current_stage_mock_receipts_no_replay_and_no_acceptance(tmp_path, monkeypatch):
    import rastermoves.refinement.overscan as over

    def save(im, path):
        im.save(path)
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    monkeypatch.setattr(over, "save_image", save)
    geom = OverscanGeometry(1, (0.0, 0.0, 1.0, 1.0), (432, 432))
    plan = plan_native_fast_field(
        geom,
        1,
        structure_prompt="synthetic structure",
        detail_prompt="synthetic detail",
        parent_sha256="a" * 64,
        model_identity={"synthetic": True},
        structure_seed=1,
        detail_seed=10,
        max_disk_bytes=2 * 1024**3,
        max_working_bytes=2 * 1024**3,
        profile=LEGACY_PROFILE,
    )

    class Fake:
        def __init__(self):
            self.inventory = {"synthetic": True}
            self.calls = 0

        def predict(self, image, **kwargs):
            self.calls += 1
            assert kwargs == {"seed": 1, "strength": 0.2, "steps": 5}
            return Image.new("RGB", image.size, (130, 130, 130)), {
                "model": self.inventory,
                "kind": "sd-turbo-img2img-native",
                "native_config": "published-unchanged",
                "safety_checker_present": False,
                "safety_flagged": None,
                "configured_steps": 5,
                "strength": 0.2,
                "guidance": 0,
                "prompt_weight": 1.0,
                "prompt_sha256": hashlib.sha256(b"synthetic structure").hexdigest(),
                "timesteps": [199.0],
                "executed_denoising_steps": 1,
            }

    b = Fake()

    def provider(row):
        return Image.new("RGB", (864, 864), (120, 120, 120)), {
            "parent_sha256": "a" * 64,
            "learned_baseline_sha256": "b" * 64,
            "span_weight_sha256": "7478c40953a5902efd785ef1fe8e07a8bb7e7ee9b1977273550813ceefae6348",
        }

    def g(row):
        return None

    progress = run_native_tile_batch(
        plan, "structure", tmp_path / "structure", provider, b, g, max_new_tiles=1
    )
    assert progress["native_complete"] and not progress["accepted"] and b.calls == 1
    assert (
        run_native_tile_batch(plan, "structure", tmp_path / "structure", provider, b, g, max_new_tiles=1)
        == progress
    )
    assert b.calls == 1
    result = assemble_native_stage(plan, "structure", tmp_path / "structure", progress, tmp_path / "assembly")
    assert not result["accepted"] and result["size"] == [864, 864]
    assert result["assembly_profile"] == ASSEMBLY_PROFILE
    assert result["stripe_rows"] == 512
    assert not (tmp_path / "assembly" / "overlap.float32").exists()
    assert (tmp_path / "assembly" / "field.rgb8").read_bytes() == bytes([130]) * (864 * 864 * 3)
    with pytest.raises(UpscaleError, match="review"):
        run_native_tile_batch(plan, "detail", tmp_path / "detail", provider, b, g, max_new_tiles=1)
    (tmp_path / "structure" / "00000.receipt.json").unlink()
    with pytest.raises(UpscaleError, match="receipt"):
        run_native_tile_batch(plan, "structure", tmp_path / "structure", provider, b, g, max_new_tiles=1)
    assert b.calls == 1


def test_registered_guide_adjunct_and_static_mapping(tmp_path):
    base = Image.new("RGB", (32, 32), (100,) * 3)
    guide = Image.new("RGB", (16, 16), (115,) * 3)
    prior = Image.new("RGB", (16, 16), (105,) * 3)
    condition = structure_condition_tile(base, (0, 0, 32, 32), (64, 64), guide=guide, guide_baseline=prior)
    assert np.asarray(condition).min() == 110
    raw = np.full((32, 32, 3), 130, np.uint8)
    out = apply_structure_residual(np.asarray(condition), raw, tmp_path / "out", weight=0.25)
    assert out.min() == 115


@pytest.mark.parametrize(
    "w,h,t,overlap,rows,weight",
    [
        (113, 81, 32, 8, 17, 0.75),
        (81, 113, 32, 8, 1, 1.0),
        (96, 64, 32, 8, 31, 0.35),
    ],
)
def test_exact_striped_native_assembly_matches_full_accumulators(tmp_path, w, h, t, overlap, rows, weight):
    xs, ys, _ = tile_plan(w, h, t, overlap)
    from rastermoves.refinement.disk_backed_field import axis_weight

    def load(i, x, y):
        rng = np.random.default_rng(1729 + i)
        return tuple(rng.integers(0, 256, (t, t, 3), dtype=np.uint8) for _ in range(3))

    raw, err = overlap_assemble(w, h, lambda i, x, y: load(i, x, y)[2], tmp_path / "float", t, overlap)
    old = quantize(raw, tmp_path / "old")
    calls = []
    new, stripe_error = overlap_assemble_quantized(
        w,
        h,
        lambda i, x, y: load(i, x, y)[2],
        tmp_path / "new",
        t,
        overlap,
        stripe_rows=rows,
        guard=lambda lo, hi: calls.append((lo, hi)),
    )
    assert err == stripe_error
    np.testing.assert_array_equal(old, new)
    assert calls[0][0] == 0 and calls[-1][1] == h
    assert all(a[1] == b[0] for a, b in itertools.pairwise(calls))
    accum = [np.zeros((h, w, 3), np.float32) for _ in range(3)]
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            baseline, condition, native = (v.astype(np.float32) for v in load(iy * len(xs) + ix, x, y))
            ww = axis_weight(ys, iy, t)[:, None] * axis_weight(xs, ix, t)[None, :]
            for dst, src in zip(accum, (baseline, condition, condition + weight * (native - condition))):
                dst[y : y + t, x : x + t] += src * ww[..., None]
    paths = [tmp_path / f"triplet-{i}" for i in range(3)]
    actual, _ = assemble_structure_triplet(
        w,
        h,
        load,
        paths,
        weight=weight,
        tile=t,
        overlap=overlap,
        stripe_rows=rows,
    )
    for a, b in zip(actual, accum):
        np.testing.assert_array_equal(a, np.rint(np.clip(b, 0, 255)).astype(np.uint8))
    with pytest.raises(UpscaleError, match="Existing"):
        assemble_structure_triplet(w, h, load, paths, weight=weight, tile=t, overlap=overlap)


def test_striped_assembly_guard_and_immutable_scratch(tmp_path):
    dest = tmp_path / "guarded"
    calls = []

    def guard(lo, hi):
        calls.append((lo, hi))
        raise RuntimeError("live admission held")

    with pytest.raises(RuntimeError, match="held"):
        overlap_assemble_quantized(
            96, 64, lambda *_: np.zeros((32, 32, 3), np.uint8), dest, 32, 8, stripe_rows=16, guard=guard
        )
    assert calls == [(0, 16)]
    # Partial workspace is evidence, not replayable as a successful assembly.
    with pytest.raises(UpscaleError, match="Existing"):
        overlap_assemble_quantized(96, 64, lambda *_: np.zeros((32, 32, 3), np.uint8), dest, 32, 8)

def test_camera_first_native_swept_field_geometry_and_receipt():
    from rastermoves.refinement.api import digest

    base = OverscanGeometry(2, (.25,.25,.5,.5), (1024,1024))
    geometry = SweptNativeFieldGeometry(base,(4,2,6,8),(0.,0.,1.,1.),(2048,2048))
    row=geometry.to_dict()
    assert row["output_size"] == [2058,2058]
    box=row["parent_source_crop"]
    assert row["output_size"] == [2*(box[2]-box[0]),2*(box[3]-box[1])]
    args = {"structure_prompt":"synthetic structure","detail_prompt":"synthetic details",
                "parent_sha256":"a"*64,"model_identity":{"synthetic":True},"structure_seed":1,
                "detail_seed":1001,"max_disk_bytes":4*1024**3,"max_working_bytes":2*1024**3}
    receipt={"schema":"framerudiments.smooth-fast-pan-sweep/1","geometry_only":True,
             "camera":{"profile":CAMERA_PROFILE},"dense_samples_per_frame":100,
             "exposure_samples":920,"dense_samples":10101,
             "fields":[{}, {}, {"ordinal":2,"zoom":row["zoom"],
                        "required_full_bounds":row["full_bounds"],
                        "required_output_size":row["output_size"],
                        "required_nominal_crop":row["nominal_crop"]}]}
    receipt["receipt_sha256"]=digest(receipt)
    with pytest.raises(UpscaleError,match="sweep"):
        plan_native_fast_field(geometry,2,**args)
    result=plan_native_fast_field(geometry,2,sweep_receipt=receipt,**args)
    assert result["camera_sweep_receipt_sha256"]==receipt["receipt_sha256"]
    assert result["geometry"]["parent_source_crop"] == list(box)
    assert result["recipe"]["structure"]["requested_strength"]==.15
    assert result["accepted"] is False
    bad=SweptNativeFieldGeometry(base,(4,2,6,8),(.25,.25,.5,.5),(1024,1024))
    with pytest.raises(UpscaleError,match="coverage"):
        bad.validate()
