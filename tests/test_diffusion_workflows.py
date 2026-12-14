"""Offline diffusion contracts. No weights or actual diffusion runtime required."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import json

import pytest
from PIL import Image

from rastermoves import diffusion as d
from rastermoves.errors import DownloadCancelled, UpscaleError


class Generator:
    def __init__(self, device):
        assert device == "cpu"

    def manual_seed(self, seed):
        self.seed = seed
        return self


class FakePipeline:
    def __init__(self):
        self.calls = []

    def __call__(self, **kw):
        self.calls.append(kw)
        kw["callback_on_step_end"](self, 0, 0, {})
        size = kw["image"].size if "image" in kw else (kw["width"], kw["height"])
        return SimpleNamespace(images=[Image.new("RGB", size, "blue")])


@pytest.fixture
def pipeline(monkeypatch):
    pipe = FakePipeline()
    unavailable = SimpleNamespace(is_available=lambda: False)
    torch = SimpleNamespace(Generator=Generator, inference_mode=nullcontext,
                            cuda=unavailable, backends=SimpleNamespace(mps=unavailable))
    monkeypatch.setattr(d, "_load_pipeline", lambda *a, **k: (torch, pipe, "cpu", "fp32", {"fake": True}))
    monkeypatch.setattr(d, "runtime_versions", lambda: {})
    return pipe


def test_generate_new_image_and_report(tmp_path, pipeline):
    options = d.DiffusionOptions(prompt="a blue square", width=96, height=64, seed=27)
    out = d.run_diffusion(options, tmp_path / "out.png")
    with Image.open(out) as image:
        assert image.size == (96, 64)
        assert image.getpixel((0, 0)) == (0, 0, 255)
    assert "image" not in pipeline.calls[0]
    assert pipeline.calls[0]["generator"].seed == 27
    report = json.loads(out.with_suffix(".png.json").read_text())
    assert report["pipeline"] == "StableDiffusionPipeline"
    assert report["executed_denoising_steps"] == 1
    assert report["output_sha256"] == d.sha256_file(out)
    with pytest.raises(UpscaleError, match="already exists"):
        d.run_diffusion(options, out)


def test_edit_full_frame_keeps_dimensions_and_alpha(tmp_path, pipeline):
    source = tmp_path / "source.png"
    Image.new("RGBA", (67, 73), (255, 0, 0, 92)).save(source)
    options = d.DiffusionOptions(mode="edit", model="sdxl", prompt="blue", strength=0.5)
    out, report = d.render(options, source=source)
    assert out.size == (67, 73)
    assert out.getpixel((0, 0)) == (0, 0, 255, 92)
    assert len(pipeline.calls) == 1
    assert pipeline.calls[0]["image"].size == (72, 80)
    assert "mask_image" not in pipeline.calls[0]
    assert report["pipeline"] == "StableDiffusionXLImg2ImgPipeline"


def test_repaint_preserves_black_mask_pixels(tmp_path, pipeline):
    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (67, 73), "red").save(source)
    image = Image.new("L", (67, 73))
    image.paste(255, (10, 10, 20, 20))
    image.save(mask)
    options = d.DiffusionOptions(mode="repaint", prompt="blue square")
    result, report = d.render(options, source=source, mask=mask)
    assert result.size == (67, 73)
    assert result.getpixel((0, 0)) == (255, 0, 0)
    assert result.getpixel((15, 15)) == (0, 0, 255)
    assert pipeline.calls[0]["mask_image"].size == (72, 80)
    assert report["pipeline"] == "StableDiffusionInpaintPipeline"
    assert d.model_component(options) == d.INPAINT["sd15"]
    assert all(not name.endswith(".bin") for name in d._files(options, d.model_component(options)))
    with pytest.raises(UpscaleError, match="must not be an input"):
        d.run_diffusion(options, source, source=source, mask=mask, overwrite=True)
    with pytest.raises(UpscaleError, match="must not be an input"):
        d.run_diffusion(options, mask, source=source, mask=mask, overwrite=True)


def test_validate_before_loading(tmp_path, monkeypatch):
    def unexpected(*args, **kw):
        pytest.fail("must not load model")
    monkeypatch.setattr(d, "_load_pipeline", unexpected)
    with pytest.raises(UpscaleError, match="nonempty prompt"):
        d.render(d.DiffusionOptions())
    with pytest.raises(UpscaleError, match="multiples of eight"):
        d.render(d.DiffusionOptions(prompt="test", width=513))
    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (64, 64)).save(source)
    Image.new("L", (63, 64), 255).save(mask)
    options = d.DiffusionOptions(mode="repaint", prompt="test")
    with pytest.raises(UpscaleError, match="dimensions"):
        d.render(options, source=source, mask=mask)
    Image.new("L", (64, 64), 0).save(mask)
    with pytest.raises(UpscaleError, match="white pixel"):
        d.render(options, source=source, mask=mask)
    with pytest.raises(DownloadCancelled):
        d.render(d.DiffusionOptions(prompt="test"), cancelled=lambda: True)


def test_cancel_during_sampling_does_not_publish(tmp_path, pipeline):
    def cancelled():
        return bool(pipeline.calls)
    out = tmp_path / "out.png"
    with pytest.raises(DownloadCancelled):
        d.run_diffusion(d.DiffusionOptions(prompt="test"), out, cancelled=cancelled)
    assert not out.exists()
    assert not out.with_suffix(".png.json").exists()


@pytest.mark.parametrize("command,extra", [
    ("generate", []), ("edit", ["input.png"]), ("repaint", ["input.png", "--mask", "mask.png"]),
])
def test_cli_arguments_dispatch(command, extra, monkeypatch, tmp_path):
    # Test the canonical CLI parser and dispatcher in the full checkout.
    from rastermoves.cli import parser, run
    captured = {}
    def fake(options, output, **kw):
        captured.update(options=options, output=output, **kw)
        return output
    monkeypatch.setattr(d, "run_diffusion", fake)
    args = parser().parse_args(["--cache-dir", str(tmp_path), command, *extra, "-o", "out.png",
                                "--prompt", "test", "-m", "sdxl", "--offline"])
    assert run(args) == 0
    assert captured["options"].mode == command
    assert captured["options"].model == "sdxl"
    assert captured["offline"]
    assert captured["output"] == Path("out.png")
    assert captured["source"] == (None if command == "generate" else Path("input.png"))
    assert captured["mask"] == (Path("mask.png") if command == "repaint" else None)


def test_all_six_workflow_classes_and_base_reuse():
    assert len(set(d.CLASSES.values())) == 6
    for family in d.MODELS:
        for mode in ("generate", "edit"):
            options = d.DiffusionOptions(mode=mode, model=family, prompt="test")
            assert d.model_component(options) == d.BUILTINS[family + "-tile"].base
        options = d.DiffusionOptions(mode="repaint", model=family, prompt="test")
        assert d.model_component(options) != d.BUILTINS[family + "-tile"].base
        assert len(d.model_component(options).revision) == 40
