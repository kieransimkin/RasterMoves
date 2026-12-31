"""Optional explicit Turbo structure tests; all inference mocked."""

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from test_semantic_pyramid import review, synthetic as synthetic
from rastermoves.refinement import overscan as o
from rastermoves.refinement import semantic_pyramid as pyramid
from PIL import Image

from rastermoves.errors import UpscaleError
from rastermoves.refinement.native_turbo import NativeTurbo
from rastermoves.refinement.overscan import OverscanGeometry, OverscanOptions
from rastermoves.refinement.semantic_pyramid import plan_pyramid


@pytest.mark.parametrize("size", [(768, 432), (432, 768)])
def test_turbo_explicit_ramps_and_same_prompt_policy(tmp_path, size):
    p = tmp_path / "root.png"
    Image.new("RGB", size).save(p)
    bounds = [0, 0, size[0] / max(size), size[1] / max(size)]
    spec = {
        "parent_zoom": 1,
        "parent_bounds": bounds,
        "base_options": {
            "structure_backend": "sd-turbo-img2img",
            "structure_edge": 512,
            "structure_steps": 8,
            "allow_repeated_structure_prompt": True,
        },
        "layers": [
            {
                "structure_prompt": "same semantic motif",
                "detail_prompt": "same fine detail",
            }
        ]
        * 2,
        "ramps": {
            "structure_strength": [0.375, 0.75],
            "structure_prompt_weight": [0.8, 1],
            "detail_prompt_weight": [0.65, 0.75],
        },
    }
    plan = plan_pyramid(p, spec)
    assert [x["options"]["structure_strength"] for x in plan["depths"]] == [0.375, 0.75]
    assert [x["options"]["structure_prompt_weight"] for x in plan["depths"]] == [0.8, 1]
    geo = OverscanGeometry(1, tuple(bounds), size)
    with pytest.raises(UpscaleError, match="no ControlNet"):
        OverscanOptions(
            "a",
            "b",
            structure_backend="sd-turbo-img2img",
            structure_strength=0.5,
            structure_steps=4,
            structure_control_scale=1,
        ).validate(geo)
    legacy = OverscanOptions("a", "b")
    assert "structure_backend" not in legacy.receipt_options()
    assert legacy.structure_recipe()["guidance"] == 4.5


def test_native_loader_never_overrides_checker_and_callbacks():
    torch = MagicMock()
    pipe = MagicMock()
    pipe.safety_checker = None
    pipeline_type = MagicMock()
    pipeline_type.from_pretrained.return_value = pipe
    image = Image.new("RGB", (64, 32))

    def infer(**kw):
        assert kw["guidance_scale"] == 0
        for index, t in enumerate((999.0, 749.0, 499.0)):
            kw["callback_on_step_end"](pipe, index, t, {})
        return SimpleNamespace(images=[image.copy()], nsfw_content_detected=None)

    pipe.side_effect = infer
    with (
        patch.dict(
            sys.modules,
            {
                "torch": torch,
                "diffusers": SimpleNamespace(StableDiffusionImg2ImgPipeline=pipeline_type),
            },
        ),
        patch("rastermoves.refinement.native_turbo.identity", return_value={"exact": True}),
        patch(
            "rastermoves.refinement.native_turbo.select_device",
            return_value=("cuda:0", "fp16"),
        ),
    ):
        provider = NativeTurbo(
            Path("synthetic"),
            device="cuda",
            offload="model",
            prompt="motif",
            prompt_weight=0.75,
        )
        assert "safety_checker" not in pipeline_type.from_pretrained.call_args.kwargs
        out, report = provider.predict(image, seed=1, strength=0.375, steps=8)
        assert report["native_config"] == "published-unchanged"
        assert report["executed_denoising_steps"] == 3 and report["safety_flagged"] is None
        out.close()
        pipe.side_effect = lambda **kw: SimpleNamespace(images=[image.copy()], nsfw_content_detected=[True])
        pipe.safety_checker = object()
        with pytest.raises(UpscaleError, match="flagged"):
            provider.predict(image, seed=1, strength=0.375, steps=8)
        provider.close()
    image.close()


def test_explicit_turbo_two_layer_native_dispatch_and_resume(tmp_path, synthetic, monkeypatch):
    calls = []

    class Predictor:
        def __init__(self, *args, **kw):
            self.prompt = kw["prompt"]
            self.weight = kw["prompt_weight"]

        def predict(self, image, *, seed, strength=0.5, steps=2):
            calls.append((self.prompt, image.size, strength, steps))
            raw = np.asarray(image, dtype=np.float32).copy()
            if steps == 2:
                raw += 30 * np.sin(2 * np.pi * 0.3125 * np.arange(raw.shape[1])[None, :])[..., None]
            result = Image.fromarray(np.rint(np.clip(raw, 0, 255)).astype(np.uint8))
            n = int(strength * steps)
            return result, dict(
                kind="sd-turbo-img2img-native",
                native_config="published-unchanged",
                model={"synthetic": True},
                prompt_sha256=hashlib.sha256(self.prompt.encode()).hexdigest(),
                prompt_weight=self.weight,
                executed_denoising_steps=n,
                timesteps=[499.0] if steps == 2 else list(range(n, 0, -1)),
                strength=strength,
                configured_steps=steps,
                guidance=0.0,
                safety_checker_present=False,
                safety_flagged=None,
            )

        def close(self):
            pass

    class Learned:
        last_report = {
            "weight_sha256": o.SPAN_SHA256,
            "device": "cpu",
            "model_id": o.SPAN_MODEL,
        }

        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def upscale_image(self, image, *, width, **kw):
            return image.resize((width, round(width * image.height / image.width)))

    monkeypatch.setattr("rastermoves.refinement.native_turbo.NativeTurbo", Predictor)
    monkeypatch.setattr(o, "Upscaler", Learned)
    monkeypatch.setattr(
        o,
        "transport_structure",
        lambda base, target, **kw: (
            target.copy(),
            {"bidirectional_consistency": [1.0, 1.0]},
        ),
    )
    monkeypatch.setattr(o, "_native_structure", lambda *a: pytest.fail("unexpected Canny route"))
    monkeypatch.setattr(o, "TurboDetail", lambda *a, **kw: pytest.fail("unexpected legacy route"))
    root = tmp_path / "root.png"
    Image.new("RGB", (96, 64), (128, 128, 128)).save(root)
    ws = tmp_path / "ws"
    model = tmp_path / "model"
    model.mkdir()
    spec = {
        "parent_zoom": 1,
        "parent_bounds": [0, 0, 0.75, 0.5],
        "base_options": {
            "structure_backend": "sd-turbo-img2img",
            "structure_steps": 8,
            "allow_repeated_structure_prompt": True,
            "detail_tile": 128,
            "detail_overlap": 32,
        },
        "ramps": {
            "structure_strength": [0.375, 0.75],
            "detail_prompt_weight": [0.65, 0.75],
        },
        "layers": [
            {
                "structure_prompt": "recurring motif",
                "detail_prompt": "distinct microdetail",
            }
        ]
        * 2,
    }
    first = pyramid.advance_pyramid(root, ws, spec, turbo_root=model)
    assert first["status"] == "review_required"
    assert pyramid.record_pyramid_review(root, ws, review(first["layer"]))["status"] == "generate"
    second = pyramid.advance_pyramid(root, ws, spec, turbo_root=model, resume=True)
    assert pyramid.record_pyramid_review(root, ws, review(second["layer"]))["status"] == "reviewed"
    assert [x[2:] for x in calls if x[0] == "recurring motif"] == [
        (0.375, 8),
        (0.75, 8),
    ]
    before = len(calls)
    assert pyramid.advance_pyramid(root, ws, spec, turbo_root=model, resume=True)["status"] == "reviewed"
    assert len(calls) == before
