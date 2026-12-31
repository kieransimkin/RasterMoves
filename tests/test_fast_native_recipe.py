import hashlib
from pathlib import Path
import numpy as np
import pytest
from PIL import Image

from rastermoves.errors import UpscaleError
from rastermoves.refinement.overscan import OverscanGeometry, band_limited_detail
from rastermoves.refinement.fast_native_recipe import (
    fast_native_depth_recipe,
    plan_native_fast_field,
    run_native_tile_batch,
    assemble_native_stage,
    structure_condition_tile,
    apply_structure_residual,
)
from rastermoves.refinement.disk_backed_field import (
    tile_plan,
    overlap_assemble,
    quantize,
    apply_detail,
    spectral_metrics,
)


def test_exact_original_ramps_and_8k_geometry_budget():
    rows = [fast_native_depth_recipe(i) for i in range(1, 18)]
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
    args = dict(
        structure_prompt="synthetic structure",
        detail_prompt="synthetic details",
        parent_sha256="a" * 64,
        model_identity={"synthetic": True},
        structure_seed=1,
        detail_seed=1001,
        max_disk_bytes=100 * 1024**3,
        max_working_bytes=4 * 1024**3,
    )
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
    yy, xx = np.indices((h, w))
    base = np.full((h, w, 3), 120, np.uint8)
    candidate = np.uint8(np.rint(120 + 12 * np.sin(2 * np.pi * 0.33 * xx)))[..., None].repeat(3, -1)
    xs, ys, err = tile_plan(w, h, 32, 8)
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
    )

    class Fake:
        inventory = {"synthetic": True}
        calls = 0

        def predict(self, image, **kwargs):
            self.calls += 1
            assert kwargs == {"seed": 1, "strength": 0.2, "steps": 5}
            return Image.new("RGB", image.size, (130, 130, 130)), dict(
                model=self.inventory,
                kind="sd-turbo-img2img-native",
                native_config="published-unchanged",
                safety_checker_present=False,
                safety_flagged=None,
                configured_steps=5,
                strength=0.2,
                guidance=0,
                prompt_weight=1.0,
                prompt_sha256=hashlib.sha256(b"synthetic structure").hexdigest(),
                timesteps=[199.0],
                executed_denoising_steps=1,
            )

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
