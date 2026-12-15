"""Frozen-GGUF FLUX training and adapter handoff contracts, without model downloads."""
import argparse
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from rastermoves import diffusion as d, flux, flux_training as ft, training as t, training_cli as cli
from rastermoves.errors import UpscaleError, DownloadCancelled
from rastermoves.lora import LoraSelection, inspect_lora, prepare_loras, describe_selected_loras
from rastermoves.native_backend import choose_engine

STEM = "transformer.transformer_blocks.0.attn.to_q"
NAME = "transformer_blocks.0.attn.to_q"


def make_adapter(path, model, trigger="token", *, extra=None):
    from safetensors.numpy import save_file
    save_file({STEM + ".lora_A.weight": np.ones((2, 4), dtype=np.float32),
               STEM + ".lora_B.weight": np.ones((4, 2), dtype=np.float32)}, str(path),
              metadata=ft.flux_lora_metadata(model, trigger, **(extra or {})))


@pytest.fixture
def dataset(tmp_path):
    cache = tmp_path / "models"
    folder = t.create_dataset("style", cache, trigger="myart")
    image = tmp_path / "source.png"
    Image.new("RGB", (128, 96), "blue").save(image)
    image.with_suffix(".txt").write_text("A blue painting with textured brushwork", encoding="utf-8")
    t.import_images("style", [image], cache)
    return cache, folder


@pytest.mark.parametrize("model", flux.FLUX_MODELS)
def test_supported_routes_and_training_identity(model, tmp_path, monkeypatch):
    if model == flux.KLEIN_KV:
        component = flux.Component("base", flux.flux_spec(model).official_repo, "a" * 40, "test")
        monkeypatch.setattr(t, "resolve_flux_component", lambda *a, **kw: component)
    mode = "edit" if model == flux.KONTEXT_MODEL else "generate"
    options = t.TrainingOptions(model=model, mode=mode).validate()
    assert options.resolution == 512
    assert t.training_supported(model, "edit") and not t.training_supported(model, "repaint")
    assert t.training_supported(model, "generate") == (model != flux.KONTEXT_MODEL)
    identity = t.target_identity(model, None, mode, tmp_path)
    assert identity["gguf_sha256"] == flux.flux_spec(model).gguf_sha256
    assert identity == t.target_identity(model, None, "edit", tmp_path)
    with pytest.raises(UpscaleError):
        replace(options, precision="fp16").validate()
    with pytest.raises(UpscaleError):
        replace(options, checkpoint="local.safetensors").validate()
    with pytest.raises(UpscaleError):
        replace(options, mode="repaint").validate()


@pytest.mark.parametrize("model", [flux.FLUX_MODEL, flux.KLEIN_BASE_4B, flux.KONTEXT_MODEL, flux.KLEIN_KV])
def test_publish_and_reuse_exact_dataset_weights(dataset, monkeypatch, model):
    cache, folder = dataset
    if model == flux.KLEIN_KV:
        component = flux.Component("base", flux.flux_spec(model).official_repo, "a" * 40, "test")
        monkeypatch.setattr(t, "resolve_flux_component", lambda *a, **kw: component)
    mode = "edit" if model == flux.KONTEXT_MODEL else "generate"
    assert t.ready_adapter("style", model, None, mode, cache) is None
    def train(options, items, output, *, trigger, cancel, **kw):
        cancel()
        assert options.model == model and len(items) == 1
        make_adapter(output, model, trigger)
        return {"objective": "fixture"}
    monkeypatch.setattr(ft, "train_flux_lora", train)
    ref = t.train_dataset("style", t.TrainingOptions(model=model, mode=mode, steps=1), cache)
    assert t.ready_adapter("style", model, None, "edit", cache) == ref
    other = flux.FLUX_MODEL if model != flux.FLUX_MODEL else flux.SCHNELL_MODEL
    assert t.ready_adapter("style", other, None, "edit", cache) is None
    opts = d.DiffusionOptions(model=model, mode="edit", prompt="myart", loras=(LoraSelection(ref, 0.75),)).validate()
    assert choose_engine(opts, cache) == ("diffusers", None)
    info = prepare_loras(opts, cache)[0][1]
    assert info.path.is_relative_to(folder / "runs") and info.components == ("transformer",)
    assert not (cache / "lora").exists()
    assert describe_selected_loras(opts.loras, cache, family=model, mode="edit", allow_online=True)[0][1].trigger_words == ("myart",)
    with pytest.raises(UpscaleError, match="another model"):
        t.resolve_trained_adapter(ref, cache, family=other, mode="edit")
    with pytest.raises(UpscaleError, match="checksum changed"):
        with info.path.open("ab") as out:
            out.write(b"bad")
        prepare_loras(opts, cache)


def test_flux_header_rejects_wrong_model_and_invalid_tensor_pairs(tmp_path):
    path = tmp_path / "adapter.safetensors"
    make_adapter(path, flux.FLUX_MODEL)
    assert inspect_lora(path).family == flux.FLUX_MODEL
    make_adapter(path, flux.FLUX_MODEL, extra={"rastermoves.gguf_sha256": "0" * 64})
    with pytest.raises(UpscaleError, match="exact supported"):
        inspect_lora(path)
    from safetensors.numpy import save_file
    save_file({STEM + ".lora_A.weight": np.ones((2, 4), dtype=np.float32)}, str(path),
              metadata=ft.flux_lora_metadata(flux.FLUX_MODEL))
    with pytest.raises(UpscaleError, match="Incomplete"):
        inspect_lora(path)


def test_reject_incompatible_backend_and_external_adapter():
    for kwargs in ({"loras": (LoraSelection("sd.safetensors"),)},
                   {"loras": (LoraSelection("training:style/" + "a" * 32),), "backend": "sd.cpp"}):
        with pytest.raises(UpscaleError):
            d.DiffusionOptions(model=flux.FLUX_MODEL, prompt="x", **kwargs).validate()


def test_real_torch_flow_gradient_frozen_base_export_and_weighted_reload():
    torch = pytest.importorskip("torch")
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            block = torch.nn.Module()
            block.attn = torch.nn.Module()
            block.attn.to_q = torch.nn.Linear(4, 4)
            self.transformer_blocks = torch.nn.ModuleList([block])
            self.config = SimpleNamespace(guidance_embeds=True)
        def forward(self, *, hidden_states, timestep, guidance, **kw):
            assert timestep.shape == guidance.shape == (1,)
            assert 0 <= timestep.item() < 1
            return (self.transformer_blocks[0].attn.to_q(hidden_states),)
    model = Tiny()
    old = {k: v.detach().clone() for k, v in model.state_dict().items()}
    wrappers = ft.install_trainable_loras(model, 2, torch)
    params = [p for p in model.parameters() if p.requires_grad]
    assert len(params) == 2
    assert not wrappers[NAME].base.weight.requires_grad
    data = [(torch.zeros(1, 2, 4), torch.ones(1, 1, 4), torch.zeros(1, 4), torch.zeros(1, 3), torch.zeros(2, 3))]
    messages = []
    opts = t.TrainingOptions(model=flux.FLUX_MODEL, steps=4, learning_rate=0.001)
    assert ft.optimize_flow(model, data, params, opts, torch, "cpu", torch.float32,
                            torch.Generator().manual_seed(0), lambda p, s: messages.append(s), lambda: None) == 4
    assert "4/4" in messages[-1]
    assert torch.equal(wrappers[NAME].base.weight, old[NAME + ".weight"])
    assert torch.equal(wrappers[NAME].base.bias, old[NAME + ".bias"])
    state = ft.export_loras(wrappers)
    assert state[STEM + ".lora_B.weight"].abs().sum() > 0
    other = Tiny()
    other.load_state_dict(old)
    x = torch.randn(1, 2, 4)
    original = other.get_submodule(NAME)(x)
    attached = {}
    ft.apply_adapter_tensors(other, state, [NAME], 0.25, attached, torch, torch.float32)
    ft.apply_adapter_tensors(other, state, [NAME], 0.75, attached, torch, torch.float32)
    actual = other.get_submodule(NAME)(x)
    expected = model.get_submodule(NAME)(x)
    assert torch.allclose(actual, expected, atol=1e-6)
    assert torch.allclose(actual - original, expected - original, atol=1e-6)
    assert not any(p.requires_grad for pair in attached[NAME].pairs for p in pair.parameters())
    broken = dict(state)
    broken[STEM + ".lora_B.weight"] = torch.ones((3, 2))
    with pytest.raises(UpscaleError, match="do not match"):
        ft.apply_adapter_tensors(other, broken, [NAME], 1, attached, torch, torch.float32)
    assert len(attached[NAME].pairs) == 2


def test_flux_cli_and_gui_train_if_missing(dataset, monkeypatch):
    cache, folder = dataset
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default=cache)
    cmds = parser.add_subparsers(dest="command")
    cli.add_arguments(cmds)
    d.add_arguments(cmds)
    model = flux.KLEIN_BASE_4B
    assert parser.parse_args(["training", "run", "style", "-m", model]).model == model
    args = parser.parse_args(["generate", "-m", model, "--dataset", "style", "0.8", "--prompt", "x", "-o", "x.png"])
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False)
    with pytest.raises(UpscaleError, match="--train-missing"):
        cli.select_datasets(args, model, None)
    tk = pytest.importorskip("tkinter")
    from rastermoves import wizard, lora_ui, training_ui
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    def fake(options, items, output, *, trigger, **kw):
        make_adapter(output, options.model, trigger)
        return {"fixture": True}
    monkeypatch.setattr(ft, "train_flux_lora", fake)
    monkeypatch.setattr(lora_ui.messagebox, "askyesno", lambda *a, **kw: True)
    try:
        app = wizard.DiffusionWizard(root, "generate", project_dir=cache.parent, home=lambda *_: None)
        app.model.set(model)
        app.model_changed()
        app.next()
        assert app.page == "loras" and "not trained" in app.dataset_list.get(0)
        app.dataset_list.selection_set(0)
        app.next()
        dialog = app.training_dialog
        assert isinstance(dialog, training_ui.TrainingDialog) and dialog.target == (model, None, "generate")
        dialog.next()
        assert dialog.options().resolution == 512
        ref = t.train_dataset("style", replace(dialog.options(), steps=1), cache)
        callback = dialog.on_success
        dialog.window.destroy()
        callback(ref)
        assert app.page == "lora_weights" and app.lora_selected == (ref,)
        app.next()
        assert app.page == "prompt"
        app.prompt = "myart"
        assert app.options().loras[0].name == ref
    finally:
        root.destroy()


def test_published_adapter_loader_rechecks_digest(dataset, monkeypatch):
    torch = pytest.importorskip("torch")
    from rastermoves.downloads import sha256_file
    cache, _ = dataset
    model_id = flux.FLUX_MODEL
    def train(options, items, output, *, trigger, **kw):
        make_adapter(output, model_id, trigger)
        return {}
    monkeypatch.setattr(ft, "train_flux_lora", train)
    ref = t.train_dataset("style", t.TrainingOptions(model=model_id, steps=1), cache)
    opts = d.DiffusionOptions(model=model_id, prompt="myart", loras=(LoraSelection(ref, 0.5),)).validate()
    items = prepare_loras(opts, cache)
    def pipeline():
        transformer = torch.nn.Module()
        block = torch.nn.Module()
        block.attn = torch.nn.Module()
        block.attn.to_q = torch.nn.Linear(4, 4, bias=False)
        torch.nn.init.zeros_(block.attn.to_q.weight)
        transformer.transformer_blocks = torch.nn.ModuleList([block])
        return SimpleNamespace(transformer=transformer)
    pipe = pipeline()
    records = ft.load_flux_loras(pipe, model_id, items, cache_dir=cache, dtype=torch.float32,
                               status=lambda _: None, hash_file=lambda path, _: sha256_file(path), cancel=lambda: None)
    assert records[0]["weight"] == 0.5 and records[0]["format"] == ft.FORMAT
    assert torch.equal(pipe.transformer.get_submodule(NAME)(torch.ones(1, 4)), torch.full((1, 4), 4.0))
    with items[0][1].path.open("ab") as f:
        f.write(b"changed")
    with pytest.raises(UpscaleError, match="checksum changed"):
        ft.load_flux_loras(pipeline(), model_id, items, cache_dir=cache, dtype=torch.float32,
                           status=lambda _: None, hash_file=lambda path, _: sha256_file(path), cancel=lambda: None)


def test_upstream_gguf_linear_backprop_without_weights_download():
    # Exercises the exact pinned runtime when installed; no gated downloads.
    torch = pytest.importorskip("torch")
    gguf = pytest.importorskip("gguf")
    pytest.importorskip("diffusers")
    from diffusers.quantizers.gguf.utils import GGUFLinear, GGUFParameter
    quant_type = gguf.GGMLQuantizationType.Q8_0
    rng = np.random.default_rng(5)
    packed = gguf.quantize(rng.normal(size=(32, 32)).astype(np.float32), quant_type)
    base = GGUFLinear(32, 32, bias=False, compute_dtype=torch.float32, device="cpu")
    base.weight = GGUFParameter(torch.from_numpy(packed.copy()), quant_type=quant_type)
    base.forward = base.forward_native
    wrapper = ft._linear_wrapper(torch, base)
    pair = ft._pair(torch, 32, 32, 2, "cpu", torch.float32)
    wrapper.pairs.append(pair)
    wrapper.scales.append(1.0)
    x = torch.randn(1, 3, 32, requires_grad=True)
    wrapper(x).square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert pair[0].weight.grad is not None and pair[1].weight.grad is not None
    assert base.weight.grad is None
    assert np.array_equal(base.weight.as_tensor().detach().numpy(), packed)
