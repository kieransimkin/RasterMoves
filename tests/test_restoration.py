"""Restoration route contract tests with synthetic images and external CLI fixtures."""
from dataclasses import replace
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import pytest
from PIL import Image

from rastermoves import diffusion as d, restoration as r
from rastermoves.native_backend import build_command
from rastermoves.native_catalog import NATIVE
from rastermoves.errors import UpscaleError, DownloadCancelled


def test_sd_turbo_recipe_and_schedule():
    opts = d.DiffusionOptions(model="sd-turbo", prompt="test").validate()
    assert opts.dimensions() == (512, 512) and opts.steps == 2 and opts.guidance == 1
    for steps in (1, 2, 3, 4):
        args = build_command(Path("sd-cli"), NATIVE[opts.model], replace(opts, steps=steps).validate(),
                             {"device": "CUDA0"}, [("--model", Path("sd_turbo.safetensors"))],
                             Path("output.png"), (512, 512))
        sigmas = list(map(float, args[args.index("--sigmas") + 1].split(",")))
        assert len(sigmas) == steps + 1 and sigmas[-1] == 0
        assert all(a > b for a, b in zip(sigmas, sigmas[1:]))
        assert args[args.index("--prediction") + 1] == "eps"
    for changes in ({"steps": 5}, {"negative_prompt": "bad"}, {"mode": "repaint"}):
        with pytest.raises(UpscaleError):
            replace(opts, **changes).validate()


def test_restoration_registry_and_cli():
    p = argparse.ArgumentParser()
    r.add_arguments(p.add_subparsers(dest="command"))
    args = p.parse_args(["restore", "input.png", "-m", "seedvr2-7b-sharp-int8", "--factor", "3", "-o", "out.png"])
    assert args.factor == 3
    assert all(spec.strengths and spec.weaknesses and spec.hardware for spec in r.RESTORATION.values())
    a, b = r.RESTORATION["seedvr2-3b-int8"], r.RESTORATION["seedvr2-7b-sharp-int8"]
    assert a.assets[0].sha256 != b.assets[0].sha256 and a.assets[1] == b.assets[1]
    for options in (r.RestorationOptions(factor=0), r.RestorationOptions(seed=-1),
                    r.RestorationOptions(model="supir-v0q"),
                    r.RestorationOptions(model="supir-v0q", accept_supir_terms=True, device="cpu")):
        with pytest.raises(UpscaleError):
            options.validate()


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable fixture")
@pytest.mark.parametrize("model", ["seedvr2-3b-int8", "seedvr2-7b-sharp-int8"])
def test_seedvr2_real_subprocess_and_publication(tmp_path, monkeypatch, model):
    fake = tmp_path / "sd-cli"
    fake.write_text(f"#!{sys.executable}\n" + '''import sys
from PIL import Image
a = sys.argv
if '--version' in a: print('fake sd-cli'); sys.exit(0)
if '--help' in a: print('--backend --auto-fit --max-vram --list-devices --attn-type --vae-tiling --ref-image --script --dgl-arg --autodl'); sys.exit(0)
if '--list-devices' in a: print('CUDA0\\tGPU'); sys.exit(0)
assert a[a.index('-M')+1] == 'dgl' and a[a.index('--autodl')+1] == 'off'
assert 'seedvr2::positive_embedding' in open(a[a.index('--script')+1], encoding='utf8').read()
if '--check' in a: sys.exit(0)
params = dict(a[i+1].split('=',1) for i in range(len(a)-1) if a[i]=='--dgl-arg')
with Image.open(params['input_path']) as im:
    size = tuple(n*int(params['factor']) for n in im.size)
Image.new('RGB', size, 'blue').save(params['output_path'])
print('sampling', flush=True); print('1/1', flush=True)
''', encoding="utf-8")
    fake.chmod(0o755)
    monkeypatch.setenv("RASTERMOVES_SD_CPP", str(fake))
    cache = tmp_path / "models"
    cache.mkdir()
    model_path = cache / "fixture.safetensors"
    model_path.write_bytes(b"fixture")
    calls = []
    def acquire(asset, cache, **kwargs):
        calls.append((asset, kwargs))
        return model_path, {"filename": asset.filename, "sha256": asset.sha256}, r._stamp(model_path)
    monkeypatch.setattr(r, "acquire_asset", acquire)
    source = tmp_path / "source.png"
    Image.new("RGBA", (67, 73), (255,0,0,92)).save(source)
    output = tmp_path / "result.png"
    opts = r.RestorationOptions(model=model, factor=2, vram_gb=7)
    assert r.run_restoration(opts, output, source=source, cache_dir=cache, offline=True, strict_checksums=True) == output
    with Image.open(output) as image:
        assert image.size == (134, 146) and image.getpixel((0, 0)) == (0, 0, 255, 92)
    report = json.loads(output.with_suffix(".png.json").read_text())
    assert report["backend"] == "sd.cpp" and report["executed_denoising_steps"] == 1
    assert report["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert calls[0][0] == r.RESTORATION[model].assets[0] and calls[0][1]["offline"] and calls[0][1]["strict"]
    assert not list(cache.glob("restore-run-*"))
    with pytest.raises(UpscaleError, match="must not be an input"):
        r.run_restoration(opts, source, source=source, cache_dir=cache, overwrite=True)


def test_seedvr2_size_guard_before_runtime(tmp_path, monkeypatch):
    source = tmp_path / "large.png"
    Image.new("RGB", (1024,1024)).save(source)
    monkeypatch.setattr(r, "find_executable", lambda *_: pytest.fail("should fail before invoking runtime"))
    with pytest.raises(UpscaleError, match="working size"):
        r.render_restoration(r.RestorationOptions(factor=3), source=source, cache_dir=tmp_path)


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_supir_local_setup_and_command(tmp_path, monkeypatch, newline):
    pytest.importorskip("yaml")
    root = tmp_path / "supir"
    root.mkdir()
    script = root / "test.py"
    b = b"# synthetic SUPIR runner\n"
    script.write_bytes(b.replace(b"\n", newline))
    monkeypatch.setattr(r, "SUPIR_TEST_BLOB", hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest())
    (root / "options").mkdir()
    (root / "options/SUPIR_v0.yaml").write_text("SDXL_CKPT: sdxl.safetensors\nSUPIR_CKPT_Q: quality.ckpt\nSUPIR_CKPT_F: fidelity.ckpt\nSUPIR_CKPT: null\n")
    (root / "CKPT_PTH.py").write_text("SDXL_CLIP1_PATH = 'clip'\nSDXL_CLIP2_CKPT_PTH = 'clip.bin'\n")
    (root / "clip").mkdir()
    for name in ("sdxl.safetensors", "quality.ckpt", "fidelity.ckpt", "clip.bin", "clip/config.json", "clip/vocab.json", "clip/merges.txt", "clip/model.safetensors"):
        (root / name).write_bytes(b"fixture")
    monkeypatch.setenv("RASTERMOVES_SUPIR_ROOT", str(root))
    monkeypatch.setenv("RASTERMOVES_SUPIR_PYTHON", sys.executable)
    opts = r.RestorationOptions(model="supir-v0f", accept_supir_terms=True, factor=1, steps=5)
    setup = r.supir_setup(opts, tmp_path, False, lambda *_: None, lambda: None)
    assert setup[3]["HF_HUB_OFFLINE"] == "1" and setup[3]["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] == "1"
    assert "fidelity.ckpt" in [x["filename"] for x in setup[4]] and "quality.ckpt" not in [x["filename"] for x in setup[4]]
    args = r.supir_command(setup[1], setup[2], tmp_path / "in", tmp_path / "out", opts)
    assert args[args.index("--SUPIR_sign")+1] == "F" and "--no_llava" in args and "--use_tile_vae" in args
    with pytest.raises(UpscaleError, match="strict checksums"):
        r.supir_setup(opts, tmp_path, True, lambda *_: None, lambda: None)
    script.write_text("changed")
    with pytest.raises(UpscaleError, match="does not match"):
        r.supir_setup(opts, tmp_path, False, lambda *_: None, lambda: None)


def test_supir_render_worker_contract(tmp_path, monkeypatch):
    opts = r.RestorationOptions(model="supir-v0q", accept_supir_terms=True, factor=1, steps=5)
    calls = []
    monkeypatch.setattr(r, "supir_setup", lambda *a: (tmp_path, Path(sys.executable), tmp_path / "test.py", {"HF_HUB_OFFLINE":"1"}, [], []))
    def run(args, **kw):
        calls.append(args)
        if "-c" not in args:
            with Image.open(Path(args[args.index("--img_dir")+1]) / "source.png") as im:
                Image.new("RGB", im.size, "green").save(Path(args[args.index("--save_dir")+1]) / "source_0.png")
        return 5
    monkeypatch.setattr(r, "run_process", run)
    source = tmp_path / "in.png"
    Image.new("RGBA", (64, 64), (255,0,0,71)).save(source)
    image, report = r.render_restoration(opts, source=source, cache_dir=tmp_path / "models")
    assert len(calls) == 2 and image.getpixel((0,0)) == (0,128,0,71)
    assert report["backend"] == "supir" and report["working_size"] == [1024,1024]


def test_new_realesr_manifests():
    directory = Path(d.__file__).parent / "models"
    ids = ["2x-realesrgan-x2plus", "4x-realesrgan-x4plus", "4x-realesrgan-x4plus-anime-6b", "4x-realesrnet-x4plus", "4x-realesr-general-x4v3", "4x-realesr-general-wdn-x4v3", "4x-realesr-animevideo-v3"]
    for mid in ids:
        manifest = json.loads((directory / (mid + ".json")).read_text())
        assert manifest["id"] == mid and manifest["scale"] == int(mid[0])
        assert "Hardware:" in manifest["description"] and "Weaknesses:" in manifest["description"]
        assert manifest["resources"][0]["backend"] == "spandrel"
        assert len(manifest["resources"][0]["sha256"]) == 64
        assert manifest["resources"][0]["size"] > 0
        assert manifest["resources"][0]["urls"][0].startswith("https://github.com/xinntao/Real-ESRGAN/releases/download/")
        if mid == "4x-realesr-general-x4v3":
            assert manifest["architecture"] == "compact"
            assert manifest["resources"][0]["size"] == 4885111
            assert manifest["resources"][0]["sha256"] == "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292"


def test_tk_restore_route(tmp_path, monkeypatch):
    from rastermoves import wizard
    try:
        root = wizard.tk.Tk()
    except wizard.tk.TclError:
        pytest.skip("Tk display unavailable")
    errors = []
    monkeypatch.setattr(wizard.messagebox, "showerror", lambda _, message, **kw: errors.append(message))
    source = tmp_path / "source.png"
    Image.new("RGB", (64, 64), "red").save(source)
    def fake(options, output, **kw):
        assert options.model == "seedvr2-3b-int8" and options.factor == 2
        Image.new("RGB", (128, 128), "blue").save(output)
        return output
    monkeypatch.setattr(wizard, "run_restoration", fake)
    try:
        app = wizard.WorkflowWizard(root, project_dir=tmp_path, input_path=source)
        app.open_mode("restore")
        active = app.active
        assert active.pages == ["source", "model", "prompt", "result"]
        active.next()
        assert set(active.model_selector["values"]) == set(r.RESTORATION)
        active.next()
        assert active.page == "prompt" and active.next_button.cget("text") == "Go!"
        active.next()
        deadline = time.monotonic() + 5
        while active.busy and time.monotonic() < deadline:
            root.update(); time.sleep(.01)
        assert not active.busy and not errors and active.output.is_file()
        assert active.original_label.cget("image") and active.result_label.cget("image")
        active.back()
        assert active.page == "prompt"
    finally:
        root.destroy()
        import gc
        gc.collect()
