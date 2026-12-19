"""Real tiny random SD/SDXL guided refinement; no pretrained assets are fetched."""
from collections import OrderedDict

from PIL import Image
import numpy as np
import pytest

from rastermoves.conditioning import ControlNetSelection
from rastermoves.refinement import Refiner, RefineOptions
from rastermoves.refinement import diffusers_backend as db
from rastermoves.refinement.specs import BUILTINS
from test_conditioning_runtime import _pipeline, runtime as runtime


@pytest.mark.parametrize("family", ["sd15", "sdxl"])
@pytest.mark.parametrize("multiple", [False, True])
def test_tiny_guided_refiner_preserves_noise_prompts_alpha_and_mask(
    tmp_path, monkeypatch, runtime, family, multiple,
):
    torch, _, _ = runtime
    pipe = _pipeline(tmp_path, runtime, family, "edit", multiple=multiple)
    backend = db.DiffusersTileBackend.__new__(db.DiffusersTileBackend)
    backend.pipe, backend.torch, backend.device, backend.precision = pipe, torch, "cpu", "fp32"
    backend._prompt_cache = OrderedDict()
    backend.spec = BUILTINS[f"{family}-tile"]
    selections = (ControlNetSelection(f"{family}-canny", scale=1, end=.5),)
    if multiple:
        selections += (ControlNetSelection(f"{family}-tile", scale=.4),)
    backend.controlnet_models = tuple(selection.model for selection in selections)
    backend.inventory = []
    constructors = []

    def construct(spec, **kwargs):
        constructors.append(kwargs)
        return backend

    monkeypatch.setattr(db, "DiffusersTileBackend", construct)
    source = Image.new("RGBA", (64, 64), (80, 110, 160, 127))
    mask = Image.new("L", source.size)
    mask.paste(255, (0, 0, 16, 64))
    guides = [Image.new("RGB", source.size, (50 + 100 * index, 90, 120)) for index in range(len(selections))]
    options = RefineOptions(
        controlnets=selections, steps=4, strength=.5, guidance=5., seed=9.25, tile=64, overlap=16,
        prompt="fractal", prompt_to="knot", prompt_mix=.5, prompt_strength=.4,
    )
    with Refiner(f"{family}-tile", options=options, device="cpu") as refiner:
        output = refiner.refine_image(source, protect_mask=mask, control_images=guides)
        assert output.size == source.size and output.mode == "RGBA"
        pixels = np.asarray(output)
        np.testing.assert_array_equal(pixels[:, :16], np.asarray(source)[:, :16])
        assert np.all(pixels[:, :, 3] == 127)
        report = refiner.last_report
        assert report["metrics"]["executed_denoising_steps"] == 2
        assert report["metrics"]["tiles"][0]["seed_mix"] == .25
        assert report["metrics"]["tiles"][0]["blended_noise_draws"] > 0
        assert len(report["conditioning"]["controls"]) == len(selections)
        assert constructors[0]["controlnets"] == selections
