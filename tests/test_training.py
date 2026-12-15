"""Dataset lifecycle, training publication, CLI and wizard regressions."""
from dataclasses import replace
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from rastermoves import training as t, training_cli as cli, training_backend as backend
from rastermoves.errors import UpscaleError, DownloadCancelled
from rastermoves.lora import resolve_lora, prepare_loras, LoraSelection, describe_selected_loras


@pytest.fixture
def dataset(tmp_path):
    cache = tmp_path / "models"
    folder = t.create_dataset("portraits", cache, trigger="myportrait")
    source = tmp_path / "original.png"
    Image.new("RGB", (64, 48), "red").save(source)
    source.with_suffix(".txt").write_text("A portrait in soft daylight", encoding="utf-8")
    names = t.import_images("portraits", [source], cache)
    return cache, folder, source, names[0]


def fake_trainer(options, items, output, *, trigger, progress, cancel, **kwargs):
    from safetensors.numpy import save_file
    cancel()
    dim = 768 if options.model == "sd15" else 2048
    stem = "unet.down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k"
    save_file({stem + ".lora_A.weight": np.ones((2, dim), dtype=np.float32),
               stem + ".lora_B.weight": np.ones((4, 2), dtype=np.float32)}, str(output),
              metadata={"rastermoves.trigger_words": json.dumps([trigger])})
    progress(100, "Completed fixture training")
    return {"fixture": True}


def test_original_bytes_captions_and_private_location(dataset):
    cache, folder, source, name = dataset
    assert folder == cache.parent / "training" / "portraits"
    assert (folder / "images" / name).read_bytes() == source.read_bytes()
    assert t.samples(folder)[0].caption == "A portrait in soft daylight"
    assert t.datasets(cache) == ["portraits"]
    assert not (cache / "lora").exists()
    with pytest.raises(UpscaleError):
        t.create_dataset("PORTRAITS", cache)
    with pytest.raises(UpscaleError):
        t.create_dataset("../escape", cache)
    t.set_caption("portraits", name, "", cache)
    with pytest.raises(UpscaleError, match="Caption every image"):
        t.train_dataset("portraits", t.TrainingOptions(steps=1), cache)
    assert not list((folder / "runs").iterdir())


def test_model_specific_run_and_inference_reuse(dataset, monkeypatch):
    cache, folder, _, name = dataset
    monkeypatch.setattr(backend, "train_sd_lora", fake_trainer)
    opts = t.TrainingOptions(steps=1)
    ref = t.train_dataset("portraits", opts, cache)
    assert t.ready_adapter("portraits", "sd15", None, "generate", cache) == ref
    assert t.ready_adapter("portraits", "sd15", None, "edit", cache) == ref
    assert t.ready_adapter("portraits", "sd15", None, "repaint", cache) is None
    assert t.ready_adapter("portraits", "sdxl", None, "generate", cache) is None
    info = resolve_lora(ref, cache, family="sd15", mode="edit")
    assert info.path.is_relative_to(folder / "runs") and info.trigger_words == ("myportrait",)
    assert info.path.name == "adapter.safetensors"
    assert not (cache / "lora").exists()
    path = t.resolve_trained_adapter(ref, cache, family="sd15", mode="edit", verify_target=True)
    assert path == info.path
    record = json.loads((path.parent / "run.json").read_text())
    assert record["status"] == "complete" and record["image_count"] == 1
    assert (path.parent / "training.log").is_file() and (path.parent / "captions.json").is_file()
    # Generated adapters must not be sent to external trigger lookup or mutated.
    import rastermoves.lora as lora
    monkeypatch.setattr(lora, "ensure_trigger_words", lambda *_a, **_kw: pytest.fail("online lookup"))
    assert describe_selected_loras([LoraSelection(ref)], cache, family="sd15", mode="edit", allow_online=True)[0][1].path == path
    t.set_caption("portraits", name, "A different caption", cache)
    assert t.ready_adapter("portraits", "sd15", None, "edit", cache) is None
    # Older explicitly selected runs remain usable.
    assert t.resolve_trained_adapter(ref, cache, family="sd15", mode="edit", verify_target=True) == path
    with pytest.raises(UpscaleError):
        t.resolve_trained_adapter(ref, cache, family="sdxl", mode="edit")
    path.write_bytes(b"changed")
    with pytest.raises(UpscaleError, match="checksum changed"):
        t.resolve_trained_adapter(ref, cache, family="sd15", mode="edit", verify_target=True)


def test_cancel_and_failed_run_never_publish(dataset, monkeypatch):
    cache, folder, _, _ = dataset
    with pytest.raises(DownloadCancelled):
        t.train_dataset("portraits", t.TrainingOptions(steps=1), cache, cancelled=lambda: True)
    def broken(*args, **kwargs):
        fake_trainer(*args, **kwargs)
        raise RuntimeError("fixture error")
    monkeypatch.setattr(backend, "train_sd_lora", broken)
    with pytest.raises(RuntimeError, match="fixture error"):
        t.train_dataset("portraits", t.TrainingOptions(steps=1), cache)
    records = [json.loads(p.read_text()) for p in (folder / "runs").glob("*/run.json")]
    assert {r["status"] for r in records} == {"cancelled", "failed"}
    assert not list((folder / "runs").glob("*/*.safetensors"))
    assert t.ready_adapter("portraits", "sd15", None, "generate", cache) is None


def test_local_checkpoint_identity(dataset, monkeypatch):
    cache, folder, _, _ = dataset
    from safetensors.numpy import save_file
    from rastermoves.checkpoints import checkpoint_dir
    path = checkpoint_dir(cache) / "local.safetensors"
    def write(val):
        save_file({"model.diffusion_model.input_blocks.0.0.weight": np.full((1, 4, 1, 1), val, np.float32),
                   "model.diffusion_model.middle_block.1.transformer_blocks.0.attn2.to_k.weight": np.zeros((1, 768), np.float32),
                   "first_stage_model.dummy": np.zeros(1, np.float32),
                   "cond_stage_model.transformer.dummy": np.zeros(1, np.float32)}, str(path))
    write(0)
    monkeypatch.setattr(backend, "train_sd_lora", fake_trainer)
    ref = t.train_dataset("portraits", t.TrainingOptions(checkpoint=path.name, steps=1), cache)
    assert t.ready_adapter("portraits", "sd15", path.name, "edit", cache) == ref
    assert t.ready_adapter("portraits", "sd15", None, "edit", cache) is None
    write(1)
    assert t.ready_adapter("portraits", "sd15", path.name, "edit", cache) is None
    with pytest.raises(UpscaleError, match="different or changed"):
        t.resolve_trained_adapter(ref, cache, family="sd15", mode="edit", checkpoint=path.name, verify_target=True)


def test_cli_train_if_missing(dataset, monkeypatch):
    cache, _, _, _ = dataset
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default=cache)
    commands = parser.add_subparsers(dest="command")
    cli.add_arguments(commands)
    from rastermoves.diffusion import add_arguments
    add_arguments(commands)
    args = parser.parse_args(["generate", "-m", "sd15", "--dataset", "portraits", "0.7", "--prompt", "a portrait", "-o", "out.png"])
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False)
    with pytest.raises(UpscaleError, match="--train-missing"):
        cli.select_datasets(args, "sd15", None)
    monkeypatch.setattr(backend, "train_sd_lora", fake_trainer)
    args.train_missing = True
    selections = cli.select_datasets(args, "sd15", None)
    assert selections[0].weight == 0.7 and selections[0].name.startswith("training:portraits/")
    args.train_missing = False
    assert cli.select_datasets(args, "sd15", None) == selections
    assert parser.parse_args(["training", "run", "portraits", "--steps", "2"]).steps == 2


@pytest.mark.parametrize("repaint", [False, True])
def test_real_torch_optimizer_steps(repaint):
    torch = pytest.importorskip("torch")
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.adapter = torch.nn.Conv2d(9 if repaint else 4, 4, 1)
        def forward(self, x, timestep, **kwargs):
            return SimpleNamespace(sample=self.adapter(x))
    unet = Tiny()
    scheduler = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=10, prediction_type="epsilon"),
                                add_noise=lambda clean, noise, timestep: clean + noise)
    clean = torch.zeros((1, 4, 8, 8))
    data = [(clean, torch.zeros((1, 2, 8)), None, None,
             torch.ones((1, 1, 8, 8)) if repaint else None, clean if repaint else None)]
    before = unet.adapter.weight.detach().clone()
    opts = t.TrainingOptions(steps=3, learning_rate=0.001)
    messages = []
    assert backend.optimize_lora(unet, scheduler, data, list(unet.parameters()), opts, torch,
                                "cpu", torch.float32, torch.Generator().manual_seed(1),
                                lambda pct, msg: messages.append(msg), lambda: None) == 3
    assert not torch.equal(before, unet.adapter.weight)
    assert "3/3" in messages[-1]


def test_wizard_train_missing_returns_to_weights(dataset, monkeypatch):
    tk = pytest.importorskip("tkinter")
    from rastermoves import wizard, lora_ui, training_ui
    cache, folder, _, _ = dataset
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    try:
        monkeypatch.setattr(backend, "train_sd_lora", fake_trainer)
        monkeypatch.setattr(lora_ui.messagebox, "askyesno", lambda *a, **kw: True)
        app = wizard.DiffusionWizard(root, "generate", project_dir=cache.parent, home=lambda *_a: None)
        app.next()
        assert app.page == "loras"
        assert "not trained" in app.dataset_list.get(0)
        app.dataset_list.selection_set(0)
        app.next()
        assert app.page == "loras" and isinstance(app.training_dialog, training_ui.TrainingDialog)
        dialog = app.training_dialog
        assert dialog.dataset.get() == "portraits" and dialog.target == ("sd15", None, "generate")
        # Exercise real wizard navigation and publish a fixture run, then the
        # same callback used when the worker successfully exits.
        dialog.next()
        assert dialog.page == "settings"
        assert dialog.options().model == "sd15"
        ref = t.train_dataset("portraits", replace(dialog.options(), steps=1), cache)
        callback = dialog.on_success
        dialog.window.destroy()
        callback(ref)
        assert app.page == "lora_weights" and app.lora_selected == (ref,)
        assert app.selected_loras()[0].weight == 1
        app.next()
        assert app.page == "prompt"
    finally:
        root.destroy()
