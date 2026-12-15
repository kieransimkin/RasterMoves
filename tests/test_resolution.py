"""Resolution planning and both inference dispatch paths without model downloads."""
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import argparse

import numpy as np
import pytest
from PIL import Image

from rastermoves import diffusion as d
from rastermoves import native_backend as n
from rastermoves.errors import UpscaleError
from rastermoves.resolution import plan_resolution, working_images, restore_resolution


@pytest.fixture
def fake_diffusers(monkeypatch):
    calls = []
    class Generator:
        def __init__(self, device):
            assert device == "cpu"
        def manual_seed(self, seed):
            return self
    class Pipe:
        num_timesteps = 1
        def __call__(self, **kwargs):
            calls.append(kwargs)
            kwargs["callback_on_step_end"](self, 0, 0, {})
            size = kwargs["image"].size if "image" in kwargs else (kwargs["width"], kwargs["height"])
            return SimpleNamespace(images=[Image.new("RGB", size, "blue")])
    unavailable = SimpleNamespace(is_available=lambda: False)
    torch = SimpleNamespace(Generator=Generator, inference_mode=nullcontext,
        cuda=unavailable, backends=SimpleNamespace(mps=unavailable))
    monkeypatch.setattr(d, "choose_engine", lambda *args: ("diffusers", None))
    monkeypatch.setattr(d, "_load_pipeline", lambda *a, **k: (torch, Pipe(), "cpu", "fp32", {}))
    monkeypatch.setattr(d, "runtime_versions", lambda: {})
    return calls


def test_4000px_sdxl_edit(tmp_path, fake_diffusers):
    source = tmp_path / "source.png"
    Image.new("RGBA", (4000, 3000), (255, 0, 0, 92)).save(source)
    options = d.DiffusionOptions(mode="edit", model="sdxl", prompt="blue")
    out, report = d.render(options, source=source)
    assert fake_diffusers[0]["image"].size == (1024, 768)
    assert out.size == (4000, 3000) and out.getpixel((0, 0)) == (0, 0, 255, 92)
    assert report["source_size"] == [4000, 3000]
    assert report["working_size"] == [1024, 768]
    assert report["output_size"] == [4000, 3000]
    assert report["output_resampling"] == "lanczos"
    assert report["source_alpha_preserved"]


def test_large_generation_and_explicit_override(fake_diffusers):
    opts = d.DiffusionOptions(model="sdxl", prompt="blue", width=4000, height=3000)
    image, report = d.render(opts)
    assert (fake_diffusers[0]["width"], fake_diffusers[0]["height"]) == (1024, 768)
    assert image.size == (4000, 3000) and report["source_size"] is None
    image, report = d.render(replace(opts, width=800, height=640, working_edge=768))
    assert report["working_size"] == [768, 616]
    assert image.size == (800, 640)
    with pytest.raises(UpscaleError, match="Working long edge"):
        replace(opts, working_edge=32).validate()


def test_large_repaint_preserves_exact_pixels_and_thin_selection(tmp_path, fake_diffusers):
    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    original = Image.new("RGBA", (4000, 3000), (255, 0, 0, 92))
    original.save(source)
    selection = Image.new("L", original.size)
    selection.putpixel((3901, 41), 255)
    selection.save(mask)
    opts = d.DiffusionOptions(mode="repaint", model="sdxl", prompt="blue")
    image, report = d.render(opts, source=source, mask=mask)
    assert fake_diffusers[0]["image"].size == (1024, 1024)
    assert fake_diffusers[0]["mask_image"].getbbox() is not None
    assert report["working_region"] == [2976, 0, 4000, 1024]
    assert image.size == original.size
    assert image.getpixel((3901, 41)) == (0, 0, 255, 92)
    expected = original.copy()
    expected.putpixel((3901, 41), (0, 0, 255, 92))
    assert image.tobytes() == expected.tobytes()


def test_disjoint_thin_mask_survives_reduction():
    color = Image.new("RGB", (4000, 2000), "red")
    mask = Image.new("L", color.size)
    mask.putpixel((1, 1), 255)
    mask.putpixel((3998, 1998), 255)
    plan = plan_resolution(color.size, edge=1024, multiple=8, mask_bbox=mask.getbbox())
    work, reduced = working_images(plan, color, mask)
    assert work.size == reduced.size == (1024, 512)
    assert reduced.histogram()[255] == 2
    image = restore_resolution(plan, Image.new("RGB", work.size, "blue"), color, None, mask)
    assert image.getpixel((1, 1)) == (0, 0, 255)
    assert image.getpixel((3998, 1998)) == (0, 0, 255)
    assert image.getpixel((1, 2)) == (255, 0, 0)


@pytest.mark.parametrize("size,edge,multiple", [((4000, 3000), 1024, 8), ((16384, 1), 1000, 16),
    ((5000, 4999), 777, 32), ((67, 73), 1024, 16), ((32, 1), 64, 32)])
def test_padding_budget(size, edge, multiple):
    plan = plan_resolution(size, edge=edge, multiple=multiple)
    assert max(plan.padded_size) <= edge
    assert all(n >= 64 and n % multiple == 0 for n in plan.padded_size)
    assert all(1 <= a <= b for a, b in zip(plan.inference_size, size))


def test_native_path_receives_bounded_canvas(monkeypatch, tmp_path):
    # Exercise the actual native renderer through its command constructor and
    # file I/O, substituting only executable probing, weight acquisition and execution.
    source = tmp_path / "input.png"
    Image.new("RGBA", (4200, 2800), (255, 0, 0, 85)).save(source)
    exe = tmp_path / "sd-cli"
    weight = tmp_path / "checkpoint.safetensors"
    weight.write_bytes(b"fixture")
    monkeypatch.setattr(d, "choose_engine", lambda *_: ("sd.cpp", exe))
    monkeypatch.setattr(n, "inspect_runtime", lambda *_: {"device": "CUDA0", "version": "fixture"})
    monkeypatch.setattr(n, "acquire_asset", lambda *a, **k: (weight, {}, n._stamp(weight)))
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        w = int(command[command.index("-W") + 1]); h = int(command[command.index("-H") + 1])
        assert max(w, h) <= 1024
        with Image.open(command[command.index("--init-img") + 1]) as im:
            assert im.size == (w, h)
        Image.new("RGB", (w, h), "blue").save(command[command.index("-o") + 1])
        return 1
    monkeypatch.setattr(n, "run_process", run)
    opts = d.DiffusionOptions(mode="edit", model="sdxl", prompt="blue", backend="sd.cpp")
    image, report = d.render(opts, source=source, cache_dir=tmp_path / "models")
    assert calls and report["backend"] == "sd.cpp" and report["working_size"] == [1024, 688]
    assert image.size == (4200, 2800) and image.getpixel((0, 0)) == (0, 0, 255, 85)
    assert report["source_alpha_preserved"]


def test_cli_working_edge(monkeypatch, tmp_path):
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default=str(tmp_path))
    d.add_arguments(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["edit", "input.png", "-m", "sdxl", "--prompt", "blue", "-o", "out.png", "--working-edge", "768"])
    seen = []
    monkeypatch.setattr(d, "run_diffusion", lambda opts, output, **kw: seen.append(opts) or output)
    assert d.run_command(args) == 0
    assert seen[0].working_edge == 768
