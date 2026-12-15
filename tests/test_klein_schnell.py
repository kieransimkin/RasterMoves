"""Image-only catalogue and native pipeline call contracts, without large downloads."""
import argparse
import hashlib
import json
import re
import sys
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
from PIL import Image

from rastermoves import diffusion as d, flux
from rastermoves.errors import UpscaleError

MODELS = (flux.SCHNELL_MODEL, *flux.KLEIN_MODELS)


@pytest.mark.parametrize("model", MODELS)
def test_catalogue_and_defaults(model):
    spec = flux.flux_spec(model)
    base = model in (flux.KLEIN_BASE_4B, flux.KLEIN_BASE_9B)
    assert re.fullmatch(r"[0-9a-f]{64}", spec.gguf_sha256)
    assert spec.gguf_filename.endswith("Q5_K_S.gguf")
    for mode in ("generate", "edit"):
        opts = d.DiffusionOptions(model=model, mode=mode, prompt="garden").validate()
        assert opts.steps == (50 if base else 4)
        assert opts.effective_guidance() == (4 if base else 0 if model == flux.SCHNELL_MODEL else 1)
        assert opts.effective_offload() == "group"
        assert opts.size_multiple() == 16
        assert opts.strength is None if model in flux.KLEIN_MODELS else opts.strength == 0.65
    with pytest.raises(UpscaleError):
        d.DiffusionOptions(model=model, mode="repaint", prompt="garden").validate()
    with pytest.raises(UpscaleError, match="Negative prompt"):
        d.DiffusionOptions(model=model, prompt="garden", negative_prompt="blur").validate()
    names = flux.flux_files(model)
    assert set(n for n in names if n.startswith("transformer/")) == {"transformer/config.json"}
    assert ("text_encoder_2/config.json" in names) == (model == flux.SCHNELL_MODEL)


def test_cli_has_only_image_routes_and_distinct_weights():
    parser = argparse.ArgumentParser()
    d.add_arguments(parser.add_subparsers(dest="command", required=True))
    specs = [flux.flux_spec(m) for m in MODELS]
    assert len({s.gguf_filename for s in specs}) == len(MODELS)
    assert len({s.gguf_sha256 for s in specs}) == len(MODELS)
    for m in MODELS:
        assert parser.parse_args(["generate", "-m", m, "--prompt", "x", "-o", "out.png"]).model == m
        assert parser.parse_args(["edit", "in.png", "-m", m, "--prompt", "x", "-o", "out.png"]).model == m
        with pytest.raises(SystemExit):
            parser.parse_args(["repaint", "in.png", "--mask", "mask.png", "-m", m, "--prompt", "x", "-o", "out.png"])
    with pytest.raises(SystemExit):
        parser.parse_args(["generate", "-m", "Qwen3", "--prompt", "x", "-o", "out.png"])


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("mode", ("generate", "edit"))
def test_native_call_and_image_geometry(monkeypatch, tmp_path, model, mode):
    source = tmp_path / "source.png"
    Image.new("RGBA", (67, 91), (255, 0, 0, 92)).save(source)
    opts = d.DiffusionOptions(model=model, mode=mode, prompt="golden garden",
                              width=80 if mode == "generate" else None,
                              height=96 if mode == "generate" else None)
    class Pipe:
        num_timesteps = opts.steps
        def __call__(self, **kw):
            assert kw["width"] == 80 and kw["height"] == 96
            assert kw["prompt"] == opts.prompt
            assert kw["num_inference_steps"] == opts.steps
            assert "negative_prompt" not in kw
            assert ("image" in kw) == (mode == "edit")
            if mode == "edit":
                assert kw["image"].size == (80, 96)
            if model in flux.KLEIN_MODELS:
                assert "strength" not in kw and "true_cfg_scale" not in kw
                assert ("guidance_scale" in kw) == (model != flux.KLEIN_KV)
            else:
                assert kw["max_sequence_length"] == 256 and kw["true_cfg_scale"] == 1.0
                assert ("strength" in kw) == (mode == "edit")
            for i in range(opts.steps):
                kw["callback_on_step_end"](self, i, i, {})
            return SimpleNamespace(images=[Image.new("RGB", (80, 96), "blue")])
    torch = SimpleNamespace(Generator=lambda **kw: SimpleNamespace(manual_seed=lambda _: None),
                            inference_mode=nullcontext,
                            cuda=SimpleNamespace(is_available=lambda: False),
                            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setattr(d, "_load_pipeline", lambda *a, **kw: (torch, Pipe(), "cuda:0", "bf16", {}))
    image, report = d.render(opts, source=source if mode == "edit" else None)
    assert image.size == ((67, 91) if mode == "edit" else (80, 96))
    assert report["executed_denoising_steps"] == opts.steps
    if mode == "edit":
        assert image.getpixel((0, 0)) == (0, 0, 255, 92)


def test_kv_official_pin_reused_offline(monkeypatch, tmp_path):
    import huggingface_hub
    calls = []
    def info(self, repo_id, **kw):
        calls.append(repo_id)
        return SimpleNamespace(sha="a" * 40)
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", info)
    with pytest.raises(UpscaleError, match="not yet been pinned"):
        flux.resolve_flux_component(flux.KLEIN_KV, tmp_path, offline=True)
    comp = flux.resolve_flux_component(flux.KLEIN_KV, tmp_path)
    assert comp.revision == "a" * 40
    assert comp == flux.resolve_flux_component(flux.KLEIN_KV, tmp_path, offline=True)
    assert calls == ["black-forest-labs/FLUX.2-klein-9b-kv"]


@pytest.mark.parametrize("model", MODELS)
def test_exact_local_transformer_and_checksum(monkeypatch, tmp_path, model):
    spec = flux.flux_spec(model)
    payload = b"GGUFtiny fixture"
    actual = replace(spec, gguf_sha256=hashlib.sha256(payload).hexdigest(), gguf_size=len(payload))
    monkeypatch.setattr(flux, "flux_spec", lambda _: actual)
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    file = folder / spec.gguf_filename
    file.write_bytes(payload)
    kw = dict(model=model, offline=True, status=lambda _: None,
              byte_progress=lambda *a, **kw: lambda *_: None, tqdm_class=lambda _: None, cancel=lambda: None)
    path, record, _ = flux.acquire_gguf(tmp_path, **kw)
    assert path == file and record["source"] == "local-checkpoint" and record["content_address_verified"]
    file.write_bytes(b"GGUF" + b"x" * (len(payload) - 4))
    with pytest.raises(UpscaleError, match="SHA-256"):
        flux.acquire_gguf(tmp_path, **kw)


def test_klein_assembly_group_offload(monkeypatch, tmp_path):
    file = tmp_path / "model.gguf"
    file.write_bytes(b"GGUF")
    transformer = SimpleNamespace(parameters=lambda: [])
    hooks = []
    pipe = SimpleNamespace(transformer=transformer, text_encoder=object(),
                           vae=SimpleNamespace(enable_tiling=lambda: None))
    def load_transformer(path, **kw):
        assert path == str(file) and kw["local_files_only"]
        assert kw["quantization_config"] == "quant"
        return transformer
    def load_pipeline(path, **kw):
        assert kw["transformer"] is transformer and kw["local_files_only"] and kw["is_distilled"]
        return pipe
    runtime = SimpleNamespace(Flux2Transformer2DModel=SimpleNamespace(from_single_file=load_transformer),
                              GGUFQuantizationConfig=lambda **kw: "quant")
    result = flux.assemble_flux(SimpleNamespace(from_pretrained=load_pipeline), runtime, None, tmp_path,
                                file, file.stat(), "bf16", status=lambda _: None, cancel=lambda: None,
                                model=flux.KLEIN_4B)
    assert result is pipe
    monkeypatch.setitem(sys.modules, "diffusers.hooks", SimpleNamespace(apply_group_offloading=lambda mod, **kw: hooks.append((mod, kw))))
    flux.configure_flux_memory(pipe, SimpleNamespace(device=lambda x: x), "cuda:0", "group", lambda _: None, lambda: None)
    assert len(hooks) == 3 and all(kw["offload_type"] == "leaf_level" for _, kw in hooks)


def test_klein_gui_modes(tmp_path):
    tk = pytest.importorskip("tkinter")
    from rastermoves.wizard import DiffusionWizard
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    source = tmp_path / "input.png"
    Image.new("RGB", (80, 96)).save(source)
    try:
        app = DiffusionWizard(root, "edit", project_dir=tmp_path, input_path=source, home=lambda: None)
        app.next()
        assert set(MODELS).issubset(app.model_selector["values"])
        app.model.set(flux.KLEIN_4B)
        app.model_changed()
        assert app.steps.get() == "4" and float(app.guidance.get()) == 1
        app.next()
        app.next()
        assert app.page == "prompt"
        app.prompt_box.insert("1.0", "Make the garden golden")
        app.save_prompt()
        options = app.options()
        assert options.model == flux.KLEIN_4B and options.strength is None and options.steps == 4
    finally:
        root.destroy()


@pytest.mark.parametrize("model", flux.KLEIN_MODELS)
def test_klein_config_validation(tmp_path, model):
    small = model in (flux.KLEIN_4B, flux.KLEIN_BASE_4B)
    base = model in (flux.KLEIN_BASE_4B, flux.KLEIN_BASE_9B)
    index = {"_class_name": flux.flux_spec(model).snapshot_class,
             "is_distilled": not base,
             "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
             "text_encoder": ["transformers", "Qwen3ForCausalLM"],
             "tokenizer": ["transformers", "Qwen2TokenizerFast"],
             "transformer": ["diffusers", "Flux2Transformer2DModel"],
             "vae": ["diffusers", "AutoencoderKLFlux2"]}
    cfg = {"_class_name": "Flux2Transformer2DModel", "in_channels": 128,
           "joint_attention_dim": 7680 if small else 12288,
           "num_layers": 5 if small else 8,
           "num_single_layers": 20 if small else 24, "guidance_embeds": False}
    (tmp_path / "model_index.json").write_text(json.dumps(index), encoding="utf-8")
    (tmp_path / "transformer").mkdir()
    p = tmp_path / "transformer/config.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    flux.validate_flux_config(tmp_path, model=model)
    cfg["joint_attention_dim"] = 4096
    p.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(UpscaleError, match="selected size"):
        flux.validate_flux_config(tmp_path, model=model)
