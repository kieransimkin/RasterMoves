"""Offline native integration tests; no pretrained weights or GPU required."""
from dataclasses import replace
import argparse
import hashlib
import os
from pathlib import Path
import sys
import time

import pytest
from PIL import Image

from rastermoves import diffusion as d
from rastermoves import native_backend as n
from rastermoves.errors import DownloadCancelled, UpscaleError
from rastermoves.native_catalog import NATIVE, NATIVE_ONLY, Asset
from rastermoves.special_diffusion import SPECIAL, _allowed, _validate_manifest, pipeline_name


@pytest.mark.parametrize("model", d.MODELS)
def test_all_model_defaults_and_workflows(model):
    assert any((model, mode) in d.WORKFLOWS for mode in d.MODES)
    for mode in d.MODES:
        options = d.DiffusionOptions(model=model, mode=mode, prompt="test")
        if (model, mode) in d.WORKFLOWS:
            options.validate()
        else:
            with pytest.raises(UpscaleError):
                options.validate()
    if model in NATIVE or model in SPECIAL:
        spec = NATIVE.get(model) or SPECIAL[model]
        assert spec.strengths and spec.weaknesses and spec.hardware


def test_auto_prefers_native_and_preserves_diffusers(monkeypatch, tmp_path):
    exe = tmp_path / "sd-cli"
    monkeypatch.setattr(n, "find_executable", lambda _: exe)
    opts = d.DiffusionOptions(prompt="test")
    assert n.choose_engine(opts) == ("sd.cpp", exe)
    assert n.choose_engine(replace(opts, backend="diffusers"))[0] == "diffusers"
    assert n.choose_engine(replace(opts, mode="repaint"))[0] == "diffusers"
    assert n.choose_engine(replace(opts, precision="fp16"))[0] == "diffusers"
    assert n.choose_engine(replace(opts, loras=(object(),)))[0] == "diffusers"
    assert n.choose_engine(replace(opts, model="sana-sprint-0.6b"))[0] == "diffusers"
    monkeypatch.setattr(n, "find_executable", lambda _: None)
    assert n.choose_engine(opts)[0] == "diffusers"
    with pytest.raises(UpscaleError, match="Install the stable-diffusion.cpp"):
        n.choose_engine(replace(opts, model="z-image-turbo"))


def test_cli_backend_options_and_model_filter():
    p = argparse.ArgumentParser()
    d.add_arguments(p.add_subparsers(dest="command"))
    a = p.parse_args(["generate", "-m", "z-image-turbo", "--prompt", "test", "--backend", "sd.cpp", "--vram-gb", "7", "-o", "test.png"])
    assert a.backend == "sd.cpp" and a.vram_gb == 7
    with pytest.raises(SystemExit):
        p.parse_args(["repaint", "input.png", "--mask", "mask.png", "-m", "z-image-turbo", "--prompt", "test", "-o", "test.png"])


def test_lightning_exact_schedule_and_native_flags():
    opts = d.DiffusionOptions(model="sdxl-lightning-4step", prompt="blue", vram_gb=7).validate()
    command = n.build_command(Path("sd-cli"), NATIVE[opts.model], opts, {"device": "CUDA0"},
                              [("--model", Path("model.safetensors"))], Path("out.png"), (768,768))
    assert command[command.index("--max-vram")+1] == "7"
    assert command[command.index("--auto-fit")+1] == "on"
    sigmas = list(map(float, command[command.index("--sigmas")+1].split(",")))
    assert len(sigmas) == 5 and sigmas[-1] == 0 and all(a>b for a,b in zip(sigmas,sigmas[1:]))
    with pytest.raises(UpscaleError):
        replace(opts, steps=8).validate()


def test_native_gpu_choice(monkeypatch, tmp_path):
    def probe(exe, args):
        if args == ["--version"]:
            return "sd.cpp test"
        if args == ["--help"]:
            return "--backend --auto-fit --max-vram --list-devices --attn-type --vae-tiling --ref-image"
        return "CPU\tCPU\nVulkan0\tGPU\nCUDA0\tGPU\n"
    monkeypatch.setattr(n, "_probe", probe)
    assert n.inspect_runtime(tmp_path / "sd-cli", "auto")["device"] == "CUDA0"
    assert n.inspect_runtime(tmp_path / "sd-cli", "vulkan")["device"] == "Vulkan0"
    with pytest.raises(UpscaleError, match="unavailable"):
        n.inspect_runtime(tmp_path / "sd-cli", "cuda:1")


def test_local_asset_checksum_and_offline(tmp_path):
    root = tmp_path / "checkpoints"
    root.mkdir()
    file = root / "sample.gguf"
    file.write_bytes(b"GGUF-test")
    asset = Asset("--diffusion-model", "test/model", file.name, sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    kw = dict(offline=True, strict=True, status=lambda s: None, byte_progress=lambda *a, **k: lambda a,b: None,
              tqdm_class=lambda a: None, cancel=lambda: None)
    path, report, _ = n.acquire_asset(asset, tmp_path, **kw)
    assert path == file and report["content_address_verified"]
    file.write_bytes(b"GGUF-wrong")
    with pytest.raises(UpscaleError, match="Checksum mismatch"):
        n.acquire_asset(asset, tmp_path, **kw)


@pytest.mark.skipif(os.name == "nt", reason="POSIX test executable; command tests are platform independent")
def test_native_cli_process_output_and_mask(monkeypatch, tmp_path):
    fake = tmp_path / "sd-cli"
    fake.write_text(f"#!{sys.executable}\n" + '''import sys
from PIL import Image
a = sys.argv
if '--version' in a: print('fake sd-cli'); sys.exit(0)
if '--help' in a: print('--backend --auto-fit --max-vram --list-devices --attn-type --vae-tiling --ref-image'); sys.exit(0)
if '--list-devices' in a: print('CUDA0\\tGPU'); sys.exit(0)
assert '--mask' in a and '--init-img' in a
print('sampling', flush=True)
print('1/2', flush=True)
print('2/2', flush=True)
Image.new('RGB', (int(a[a.index('-W')+1]),int(a[a.index('-H')+1])), 'blue').save(a[a.index('-o')+1])
''')
    fake.chmod(0o755)
    monkeypatch.setenv("RASTERMOVES_SD_CPP", str(fake))
    model_file = tmp_path / "fixture.gguf"
    model_file.write_bytes(b"GGUF")
    monkeypatch.setattr(n, "acquire_asset", lambda *a,**kw: (model_file, {"sha256": "test"}, n._stamp(model_file)))
    source = tmp_path / "input.png"
    mask = tmp_path / "mask.png"
    Image.new("RGBA", (65,67), (255,0,0,92)).save(source)
    im = Image.new("L", (65,67)); im.paste(255,(10,10,20,20)); im.save(mask)
    options = d.DiffusionOptions(mode="repaint", model="flux1-fill-dev", prompt="blue", steps=2, strength=1)
    result, report = d.render(options, source=source, mask=mask, cache_dir=tmp_path / "models", offline=True)
    assert report["backend"] == "sd.cpp" and report["executed_denoising_steps"] == 2
    assert result.size == (65,67) and result.getpixel((0,0)) == (255,0,0,92) and result.getpixel((15,15)) == (0,0,255,92)
    assert not list((tmp_path/"models").glob("native-run-*"))


def test_native_cancel_terminates_child(tmp_path):
    start = time.monotonic()
    def cancel():
        if time.monotonic() - start > 0.2:
            raise DownloadCancelled("cancelled")
    with pytest.raises(DownloadCancelled):
        n.run_process([sys.executable, "-c", "import time; time.sleep(30)"], cwd=tmp_path, status=lambda *a: None, cancel=cancel)
    assert time.monotonic() - start < 8


def test_special_recipe_is_data_only():
    for name in ("../script.py", "transformer/pytorch_model.bin", "other/model.safetensors", "tokenizer/../../config.json", "transformer/loader.py"):
        assert not _allowed(name)
    assert _allowed("model_index.json") and _allowed("transformer/diffusion_pytorch_model-00001-of-00002.safetensors")
    assert pipeline_name("z-image-base-diffusers", "repaint") == "ZImageInpaintPipeline"
    assert pipeline_name("sana-sprint-0.6b", "generate") == "SanaSprintPipeline"
    spec = SPECIAL["sana-sprint-0.6b"]
    with pytest.raises(UpscaleError):
        _validate_manifest(spec, {"repo":spec.repo, "revision":"0"*40, "files":[{"filename":"evil.py", "sha256":"0"*64}]})
