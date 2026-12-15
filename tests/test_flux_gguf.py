"""Offline FLUX contracts; no gated downloads, CUDA, or real pretrained weights."""
import argparse
import hashlib
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from PIL import Image

from rastermoves import diffusion as d, flux
from rastermoves.errors import UpscaleError
from rastermoves.lora import LoraSelection


def test_defaults_and_supported_routes():
    options = d.DiffusionOptions(model=flux.FLUX_MODEL, prompt="garden").validate()
    assert options.dimensions() == (1024, 1024)
    assert options.effective_guidance() == 3.5
    assert options.effective_offload() == "group"
    sd = d.DiffusionOptions(prompt="garden").validate()
    assert (sd.effective_guidance(), sd.effective_offload()) == (7.5, "none")
    for kw in ({"mode": "repaint"}, {"loras": (LoraSelection("sd.safetensors", 1),)},
               {"precision": "fp16"}, {"offload": "sequential"}, {"device": "cpu"},
               {"checkpoint": "not-gguf.safetensors"}, {"width": 520}):
        with pytest.raises(UpscaleError):
            d.DiffusionOptions(model=flux.FLUX_MODEL, prompt="garden", **kw).validate()
    assert d.CLASSES[flux.FLUX_MODEL, "edit"] == "FluxImg2ImgPipeline"
    assert (flux.FLUX_MODEL, "repaint") not in d.CLASSES
    assert set(n for n in flux.FLUX_FILES if n.startswith("transformer/")) == {"transformer/config.json"}


def test_cli_filter_and_defaults(monkeypatch, tmp_path):
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir")
    d.add_arguments(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(["--cache-dir", str(tmp_path), "generate", "-m", flux.FLUX_MODEL,
                              "--prompt", "garden", "-o", "out.png"])
    seen = []
    monkeypatch.setattr(d, "run_diffusion", lambda opts, output, **kw: seen.append(opts.validate()) or output)
    assert d.run_command(args) == 0
    assert seen[0].effective_offload() == "group"
    with pytest.raises(SystemExit):
        parser.parse_args(["repaint", "input.png", "--mask", "mask.png", "-m", flux.FLUX_MODEL,
                           "--prompt", "garden", "-o", "out.png"])


def acquire_options():
    return dict(offline=True, status=lambda _: None, byte_progress=lambda *a, **kw: lambda *_: None,
                tqdm_class=lambda _: None, cancel=lambda: None)


def test_local_gguf_checksum_and_no_network(tmp_path, monkeypatch):
    path = tmp_path / "checkpoints" / flux.GGUF_FILENAME
    path.parent.mkdir()
    payload = b"GGUF" + b"tiny-test-weights"
    path.write_bytes(payload)
    monkeypatch.setattr(flux, "GGUF_SIZE", len(payload))
    monkeypatch.setattr(flux, "GGUF_SHA256", hashlib.sha256(payload).hexdigest())
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **kw: pytest.fail("unexpected download"))
    result, record, stamp = flux.acquire_gguf(tmp_path, **acquire_options())
    assert result == path and record["source"] == "local-checkpoint"
    assert record["content_address_verified"] and record["quantization"] == "Q5_K_S"
    path.write_bytes(b"GGUF" + b"x" * (len(payload) - 4))
    with pytest.raises(UpscaleError, match="SHA-256"):
        flux.acquire_gguf(tmp_path, **acquire_options())
    path.write_bytes(b"partial")
    with pytest.raises(UpscaleError, match="wrong size"):
        flux.acquire_gguf(tmp_path, **acquire_options())


def test_gguf_download_pinned_and_offline(tmp_path, monkeypatch):
    import huggingface_hub
    path = tmp_path / "fixture.gguf"
    payload = b"GGUFtest"
    path.write_bytes(payload)
    monkeypatch.setattr(flux, "GGUF_SIZE", len(payload))
    monkeypatch.setattr(flux, "GGUF_SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *a, **kw: None)
    def download(repo, filename, **kw):
        assert (repo, filename) == (flux.GGUF_REPO, flux.GGUF_FILENAME)
        assert kw["revision"] == flux.GGUF_REVISION and kw["local_files_only"]
        return str(path)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    result, record, _ = flux.acquire_gguf(tmp_path, **acquire_options())
    assert result == path and record["source"] == "huggingface"


def test_pipeline_assembly_and_group_offload(tmp_path, monkeypatch):
    path = tmp_path / "fixture.gguf"
    path.write_bytes(b"GGUFtest")
    root = tmp_path / "snapshot"
    root.mkdir()
    transformer = object()
    def load_transformer(filename, **kw):
        assert filename == str(path) and kw["local_files_only"]
        assert kw["config"] == str(root / "transformer")
        assert kw["quantization_config"].compute_dtype == "bf16"
        return transformer
    pipe = SimpleNamespace(transformer=transformer, text_encoder=object(), text_encoder_2=object(),
                           vae=SimpleNamespace(enable_tiling=lambda: None))
    def load_pipe(folder, **kw):
        assert folder == str(root) and kw["transformer"] is transformer
        assert kw["local_files_only"] and kw["use_safetensors"]
        return pipe
    runtime = SimpleNamespace(FluxTransformer2DModel=SimpleNamespace(from_single_file=load_transformer),
                              GGUFQuantizationConfig=SimpleNamespace)
    assert flux.assemble_flux(SimpleNamespace(from_pretrained=load_pipe), runtime, None, root,
                              path, path.stat(), "bf16", status=lambda _: None, cancel=lambda: None) is pipe
    hooks = []
    monkeypatch.setitem(sys.modules, "diffusers.hooks", SimpleNamespace(apply_group_offloading=lambda module, **kw: hooks.append((module, kw))))
    flux.configure_flux_memory(pipe, SimpleNamespace(device=lambda d: d), "cuda:0", "group", lambda _: None, lambda: None)
    assert [module for module, _ in hooks] == [pipe.transformer, pipe.text_encoder, pipe.text_encoder_2, pipe.vae]
    assert all(kw["onload_device"] == "cuda:0" and kw["offload_device"] == "cpu" and kw["offload_type"] == "leaf_level" for _, kw in hooks)


def test_flux_edit_padding_and_prompt(tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    Image.new("RGBA", (67, 73), (255, 0, 0, 92)).save(source)
    class Generator:
        def __init__(self, device):
            assert device == "cpu"
        def manual_seed(self, seed):
            return self
    class Pipe:
        num_timesteps = 1
        def __call__(self, **kw):
            assert kw["image"].size == (80, 80) == (kw["width"], kw["height"])
            assert kw["guidance_scale"] == 3.5 and kw["true_cfg_scale"] == 2.0
            assert "mask_image" not in kw
            kw["callback_on_step_end"](self, 0, 0, {})
            return SimpleNamespace(images=[Image.new("RGB", (80, 80), "blue")])
    fake_torch = SimpleNamespace(Generator=Generator, inference_mode=nullcontext,
                                 cuda=SimpleNamespace(is_available=lambda: False),
                                 backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setattr(d, "_load_pipeline", lambda *a, **kw: (fake_torch, Pipe(), "cuda:0", "bf16", {}))
    opts = d.DiffusionOptions(model=flux.FLUX_MODEL, mode="edit", prompt="garden", negative_prompt="blur")
    image, report = d.render(opts, source=source)
    assert image.size == (67, 73) and image.getpixel((0, 0)) == (0, 0, 255, 92)
    assert report["working_size"] == [80, 80] and report["true_cfg_scale"] == 2.0


def test_gui_model_choice_and_skip_loras(tmp_path):
    tk = pytest.importorskip("tkinter")
    from rastermoves.wizard import DiffusionWizard
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    try:
        app = DiffusionWizard(root, "generate", project_dir=tmp_path, home=lambda: None)
        assert flux.FLUX_MODEL in app.model_selector["values"]
        app.model.set(flux.FLUX_MODEL)
        app.model_changed()
        assert "GGUF Q5_K_S" in app.model_description.cget("text")
        assert app.guidance.get() == "3.5" and app.device.get() == "cuda"
        app.next()
        assert app.page == "loras" and not app.lora_entries
        assert "not supported" in app.lora_status.cget("text")
        app.next()
        assert app.page == "prompt"
        app.prompt = "garden"
        assert app.options().effective_offload() == "group"
    finally:
        root.destroy()


def test_flux_config_accepts_standard_components_rejects_custom(tmp_path):
    (tmp_path / "transformer").mkdir()
    config = {"_class_name": "FluxTransformer2DModel", "in_channels": 64,
              "joint_attention_dim": 4096, "guidance_embeds": True}
    (tmp_path / "transformer/config.json").write_text(json.dumps(config))
    index = {"_class_name": "FluxPipeline", "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
             "text_encoder": ["transformers", "CLIPTextModel"], "text_encoder_2": ["transformers", "T5EncoderModel"],
             "tokenizer": ["transformers", "CLIPTokenizer"], "tokenizer_2": ["transformers", "T5TokenizerFast"],
             "transformer": ["diffusers", "FluxTransformer2DModel"], "vae": ["diffusers", "AutoencoderKL"]}
    (tmp_path / "model_index.json").write_text(json.dumps(index))
    flux.validate_flux_config(tmp_path)
    index["custom_component"] = ["custom", "CustomModel"]
    (tmp_path / "model_index.json").write_text(json.dumps(index))
    with pytest.raises(UpscaleError, match="Unapproved"):
        flux.validate_flux_config(tmp_path)


def test_flux_generate_without_negative_prompt(monkeypatch):
    class Generator:
        def __init__(self, device):
            assert device == "cpu"
        def manual_seed(self, seed):
            return self
    class Pipe:
        num_timesteps = 1
        def __call__(self, **kw):
            assert kw["width"] == 64 and kw["height"] == 80
            assert kw["guidance_scale"] == 3.5 and kw["true_cfg_scale"] == 1.0
            assert "negative_prompt" not in kw and "image" not in kw
            kw["callback_on_step_end"](self, 0, 0, {})
            return SimpleNamespace(images=[Image.new("RGB", (64, 80), "blue")])
    fake_torch = SimpleNamespace(Generator=Generator, inference_mode=nullcontext,
                                 cuda=SimpleNamespace(is_available=lambda: False),
                                 backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setattr(d, "_load_pipeline", lambda *a, **kw: (fake_torch, Pipe(), "cuda:0", "bf16", {}))
    opts = d.DiffusionOptions(model=flux.FLUX_MODEL, prompt="garden", width=64, height=80)
    image, report = d.render(opts)
    assert image.size == (64, 80) and report["true_cfg_scale"] == 1.0
