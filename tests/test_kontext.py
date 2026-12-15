"""Kontext routing, pinned model selection, native API contract and Tk workflow."""
import argparse
import hashlib
import json
import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from PIL import Image

from rastermoves import diffusion as d, flux
from rastermoves.errors import UpscaleError
from rastermoves.lora import LoraSelection


def options(**kwargs):
    return d.DiffusionOptions(**{"mode": "edit", "model": flux.KONTEXT_MODEL,
                                 "prompt": "Make the sky golden", **kwargs})


def test_defaults_and_model_identity():
    opts = options().validate()
    assert opts.effective_guidance() == 2.5
    assert opts.effective_offload() == "group"
    assert opts.size_multiple() == 16 and opts.strength is None
    assert d.CLASSES[flux.KONTEXT_MODEL, "edit"] == "FluxKontextPipeline"
    assert (flux.KONTEXT_MODEL, "generate") not in d.CLASSES
    assert (flux.KONTEXT_MODEL, "repaint") not in d.CLASSES
    assert d.model_component(opts) == flux.KONTEXT_REPO
    assert flux.flux_spec(flux.KONTEXT_MODEL).gguf_sha256 != flux.GGUF_SHA256
    assert flux.flux_spec(flux.KONTEXT_MODEL).gguf_filename != flux.GGUF_FILENAME
    assert set(n for n in d._files(opts, flux.KONTEXT_REPO) if n.startswith("transformer/")) == {"transformer/config.json"}
    for kw in ({"mode": "generate"}, {"mode": "repaint"}, {"strength": 0.65},
               {"device": "cpu"}, {"precision": "fp16"}, {"offload": "sequential"},
               {"loras": (LoraSelection("sd.safetensors", 1),)}, {"checkpoint": "bad.safetensors"}):
        with pytest.raises(UpscaleError):
            options(**kw).validate()
    assert d.DiffusionOptions(mode="edit", prompt="x").validate().strength == 0.65
    assert d.DiffusionOptions(mode="edit", model=flux.FLUX_MODEL, prompt="x").validate().effective_guidance() == 3.5


def test_cli_edit_only_and_strength(monkeypatch, tmp_path):
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir")
    d.add_arguments(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(["--cache-dir", str(tmp_path), "edit", "input.png", "-m", flux.KONTEXT_MODEL,
                              "--prompt", "make it golden", "-o", "out.png"])
    calls = []
    monkeypatch.setattr(d, "run_diffusion", lambda opts, output, **kw: calls.append((opts.validate(), kw)) or output)
    assert d.run_command(args) == 0
    opts, kw = calls[0]
    assert opts.strength is None and opts.effective_guidance() == 2.5
    assert kw["source"].name == "input.png"
    args.strength = 0.2
    with pytest.raises(UpscaleError, match="strength does not apply"):
        d.run_command(args)
    with pytest.raises(SystemExit):
        parser.parse_args(["generate", "-m", flux.KONTEXT_MODEL, "--prompt", "x", "-o", "out.png"])
    with pytest.raises(SystemExit):
        parser.parse_args(["repaint", "input.png", "--mask", "mask.png", "-m", flux.KONTEXT_MODEL,
                           "--prompt", "x", "-o", "out.png"])
    # Keep the original SD CLI's repaint strength default.
    args = parser.parse_args(["repaint", "input.png", "--mask", "mask.png", "--prompt", "x", "-o", "out.png"])
    assert d.run_command(args) == 0 and calls[-1][0].strength == 0.85


def write_config(root):
    (root / "transformer").mkdir(parents=True)
    index = {"_class_name": "FluxKontextPipeline", "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
             "text_encoder": ["transformers", "CLIPTextModel"], "text_encoder_2": ["transformers", "T5EncoderModel"],
             "tokenizer": ["transformers", "CLIPTokenizer"], "tokenizer_2": ["transformers", "T5TokenizerFast"],
             "transformer": ["diffusers", "FluxTransformer2DModel"], "vae": ["diffusers", "AutoencoderKL"],
             "image_encoder": [None, None], "feature_extractor": [None, None]}
    config = {"_class_name": "FluxTransformer2DModel", "in_channels": 64,
              "joint_attention_dim": 4096, "guidance_embeds": True}
    (root / "model_index.json").write_text(json.dumps(index))
    (root / "transformer/config.json").write_text(json.dumps(config))
    return index


def test_kontext_config_identity_and_null_components(tmp_path):
    index = write_config(tmp_path)
    flux.validate_flux_config(tmp_path, model=flux.KONTEXT_MODEL)
    with pytest.raises(UpscaleError, match="configuration"):
        flux.validate_flux_config(tmp_path, model=flux.FLUX_MODEL)
    index["image_encoder"] = ["custom", "RemotePython"]
    (tmp_path / "model_index.json").write_text(json.dumps(index))
    with pytest.raises(UpscaleError, match="Unapproved"):
        flux.validate_flux_config(tmp_path, model=flux.KONTEXT_MODEL)


def test_download_only_kontext_auxiliary_files(monkeypatch, tmp_path):
    import huggingface_hub as hub
    root = tmp_path / "snapshot"
    write_config(root)
    files = list(flux.FLUX_FILES)
    for name in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(b"fixture")
    calls = []
    monkeypatch.setattr(hub, "try_to_load_from_cache", lambda *a, **kw: None)
    def download(repo, name, **kwargs):
        assert repo == flux.KONTEXT_REPO.repo_id
        assert kwargs["revision"] == flux.KONTEXT_REPO.revision and kwargs["local_files_only"]
        calls.append(name)
        return str(root / name)
    monkeypatch.setattr(hub, "hf_hub_download", download)
    monkeypatch.setattr(d, "_verify_hub_file", lambda path, comp, name, **kw:
                        {"filename": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "content_address_verified": True})
    found, inventory = d.download_pipeline(options(), cache_dir=tmp_path / "models", offline=True,
                                           strict_checksums=True)
    assert found == root and calls == files
    assert inventory["repo_id"] == flux.KONTEXT_REPO.repo_id
    assert inventory["revision"] == flux.KONTEXT_REPO.revision


def test_kontext_gguf_exact_local_or_pinned_download(monkeypatch, tmp_path):
    import huggingface_hub as hub
    model = flux.KONTEXT_MODEL
    spec = flux.flux_spec(model)
    payload = b"GGUFkontext-fixture"
    monkeypatch.setattr(flux, "KONTEXT_GGUF_SIZE", len(payload))
    monkeypatch.setattr(flux, "KONTEXT_GGUF_SHA256", hashlib.sha256(payload).hexdigest())
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    local = folder / spec.gguf_filename
    local.write_bytes(payload)
    # A separate dev file must never be mistaken for Kontext.
    (folder / flux.GGUF_FILENAME).write_bytes(b"GGUFdev")
    calls = []
    kw = dict(model=model, offline=True, status=lambda _: None,
              byte_progress=lambda *a, **kw: lambda *_: None, tqdm_class=lambda _: None, cancel=lambda: None)
    monkeypatch.setattr(hub, "try_to_load_from_cache", lambda *a, **kw: None)
    downloaded = tmp_path / "downloaded.gguf"
    downloaded.write_bytes(payload)
    def download(repo, name, **kwargs):
        assert (repo, name) == (spec.gguf_repo, spec.gguf_filename)
        assert kwargs["revision"] == spec.gguf_revision and kwargs["local_files_only"]
        calls.append(name)
        return str(downloaded)
    monkeypatch.setattr(hub, "hf_hub_download", download)
    path, record, _ = flux.acquire_gguf(tmp_path, **kw)
    assert path == local and not calls and record["source"] == "local-checkpoint"
    local.write_bytes(b"GGUF" + b"x" * (len(payload) - 4))
    with pytest.raises(UpscaleError, match="SHA-256"):
        flux.acquire_gguf(tmp_path, **kw)
    assert not calls
    local.unlink()
    path, record, _ = flux.acquire_gguf(tmp_path, **kw)
    assert path == downloaded and calls == [spec.gguf_filename]
    assert record["repo_id"] == spec.gguf_repo and record["revision"] == spec.gguf_revision


def test_pipeline_assembly_dispatch_and_group_offload(monkeypatch, tmp_path):
    root = tmp_path / "snapshot"
    root.mkdir()
    file = tmp_path / "model.gguf"
    file.write_bytes(b"GGUFfixture")
    calls = []
    transformer = object()
    pipe = SimpleNamespace(transformer=transformer, text_encoder=object(), text_encoder_2=object(),
                           vae=SimpleNamespace(enable_tiling=lambda: None), set_progress_bar_config=lambda **kw: None)
    def load_transformer(path, **kw):
        assert path == str(file) and kw["config"] == str(root / "transformer")
        assert kw["quantization_config"].compute_dtype == "bf16" and kw["local_files_only"]
        calls.append("transformer")
        return transformer
    def load_pipe(path, **kw):
        assert path == str(root) and kw["transformer"] is transformer and kw["local_files_only"]
        calls.append("kontext")
        return pipe
    runtime = SimpleNamespace(FluxTransformer2DModel=SimpleNamespace(from_single_file=load_transformer),
                              GGUFQuantizationConfig=SimpleNamespace,
                              FluxKontextPipeline=SimpleNamespace(from_pretrained=load_pipe))
    torch = SimpleNamespace(bfloat16="bf16", device=lambda x: x,
                            cuda=SimpleNamespace(device=lambda _: nullcontext(), is_bf16_supported=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "diffusers", runtime)
    monkeypatch.setitem(sys.modules, "gguf", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "sentencepiece", SimpleNamespace())
    monkeypatch.setattr(d, "select_device", lambda *a: ("cuda:0", "fp32"))
    monkeypatch.setattr(d, "download_pipeline", lambda opts, **kw: (root, {"repo_id": d.model_component(opts).repo_id}))
    def acquire(*args, **kw):
        assert kw["model"] == flux.KONTEXT_MODEL and kw["offline"]
        return file, {"sha256": "fixture", "repo_id": flux.KONTEXT_GGUF_REPO}, file.stat()
    monkeypatch.setattr(d, "acquire_gguf", acquire)
    hooks = []
    monkeypatch.setitem(sys.modules, "diffusers.hooks", SimpleNamespace(apply_group_offloading=lambda mod, **kw: hooks.append((mod, kw))))
    _, loaded, device, precision, inventory = d._load_pipeline(options(), cache_dir=tmp_path, offline=True,
                                                               strict_checksums=True, progress=None, cancelled=None)
    assert loaded is pipe and calls == ["transformer", "kontext"]
    assert (device, precision) == ("cuda:0", "bf16")
    assert inventory["repo_id"] == flux.KONTEXT_REPO.repo_id
    assert inventory["transformer"]["repo_id"] == flux.KONTEXT_GGUF_REPO
    assert inventory["offload"] == "group" and len(hooks) == 4
    assert all(kw["offload_type"] == "leaf_level" and kw["onload_device"] == "cuda:0" for _, kw in hooks)


@pytest.mark.parametrize("negative,scale", [("", 1.0), ("blur", 2.0)])
def test_native_kontext_reference_conditioning_and_geometry(monkeypatch, tmp_path, negative, scale):
    source = tmp_path / "source.png"
    Image.new("RGBA", (67, 91), (255, 0, 0, 92)).save(source)
    class Generator:
        def __init__(self, device):
            assert device == "cpu"
        def manual_seed(self, seed):
            assert seed == 27
            return self
    class Pipe:
        num_timesteps = 3
        # Deliberately model the native signature; **kwargs would hide stray strength.
        def __call__(self, *, image, prompt, width, height, max_area, _auto_resize,
                     guidance_scale, true_cfg_scale, num_inference_steps, generator,
                     callback_on_step_end, output_type, negative_prompt=None):
            assert image.size == (80, 96) and (width, height) == image.size
            assert max_area == 80 * 96 and _auto_resize is False
            assert prompt == "Make the sky golden" and num_inference_steps == 3
            assert guidance_scale == 2.5 and true_cfg_scale == scale
            assert negative_prompt == (negative or None)
            for i in range(3):
                callback_on_step_end(self, i, i, {})
            return SimpleNamespace(images=[Image.new("RGB", image.size, "blue")])
    torch = SimpleNamespace(Generator=Generator, inference_mode=nullcontext,
                            cuda=SimpleNamespace(is_available=lambda: False),
                            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setattr(d, "_load_pipeline", lambda *a, **kw: (torch, Pipe(), "cuda:0", "bf16", {}))
    image, report = d.render(options(steps=3, seed=27, negative_prompt=negative), source=source)
    assert image.size == (67, 91) and image.getpixel((0, 0)) == (0, 0, 255, 92)
    assert report["pipeline"] == "FluxKontextPipeline"
    assert report["options"]["strength"] is None and report["executed_denoising_steps"] == 3
    assert report["reference_conditioning"] == {"max_area": 7680, "auto_resize": False, "strength_applies": False}
    assert report["true_cfg_scale"] == scale


def test_gui_edit_route_and_model_switch(tmp_path):
    tk = pytest.importorskip("tkinter")
    from rastermoves.wizard import DiffusionWizard
    source = tmp_path / "source.png"
    Image.new("RGB", (96, 80)).save(source)
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    try:
        app = DiffusionWizard(root, "edit", project_dir=tmp_path, input_path=source, home=lambda: None)
        app.next()
        assert app.page == "model" and flux.KONTEXT_MODEL in app.model_selector["values"]
        app.model.set(flux.KONTEXT_MODEL)
        app.model_changed()
        assert app.guidance.get() == "2.5" and app.device.get() == "cuda"
        assert "FluxKontextPipeline" in app.model_description.cget("text")
        app.next()
        assert app.page == "loras" and not app.lora_entries
        app.next()
        assert app.page == "prompt"
        def descendants(widget):
            for child in widget.winfo_children():
                yield child
                yield from descendants(child)
        from tkinter import ttk
        labels = [w.cget("text") for w in descendants(app.body) if isinstance(w, ttk.Label)]
        assert "Editing instruction" in labels and "Denoise strength" not in labels
        app.prompt_box.insert("1.0", "Make it golden")
        app.save_prompt()
        assert app.options().strength is None and app.options().effective_guidance() == 2.5
        app.back()
        app.back()
        app.model.set(flux.FLUX_MODEL)
        app.model_changed()
        assert app.guidance.get() == "3.5"
        app.model.set("sdxl")
        app.model_changed()
        assert app.guidance.get() == "7.5" and app.device.get() == "auto"
        app.next()
        app.next()
        labels = [w.cget("text") for w in descendants(app.body) if isinstance(w, ttk.Label)]
        assert "Denoise strength" in labels
    finally:
        root.destroy()


@pytest.mark.live
def test_pretrained_kontext_cuda(tmp_path):
    """Opt-in, cached weights only; run on the user's CUDA host after first use."""
    if os.environ.get("RASTERMOVES_KONTEXT_LIVE") != "1":
        pytest.skip("Set RASTERMOVES_KONTEXT_LIVE=1 with a populated Kontext model cache")
    source = tmp_path / "input.png"
    Image.new("RGB", (512, 512), "blue").save(source)
    output = d.run_diffusion(options(steps=2, device="cuda"), tmp_path / "result.png",
                             source=source, offline=True)
    with Image.open(output) as image:
        assert image.size == (512, 512)
    report = json.loads(output.with_suffix(".png.json").read_text())
    assert report["pipeline"] == "FluxKontextPipeline" and report["device"].startswith("cuda:")
    assert report["component"]["transformer"]["sha256"] == flux.KONTEXT_GGUF_SHA256
