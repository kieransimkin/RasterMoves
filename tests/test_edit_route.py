"""End-to-end Edit wizard regression with real Tk, local headers and fake inference."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import hashlib
import importlib.metadata
import json
import sys
import time

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("tkinter")
pytest.importorskip("PIL.ImageTk")
from rastermoves import diffusion, wizard
from rastermoves.checkpoints import checkpoint_dir
from rastermoves.lora import lora_dir


@pytest.fixture
def root():
    try:
        window = wizard.tk.Tk()
    except wizard.tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    try:
        yield window
    finally:
        window.destroy()


def write_checkpoint(cache, name, family, channels=4):
    save_file = pytest.importorskip("safetensors.numpy").save_file
    dim = 768 if family == "sd15" else 2048
    state = {
        "model.diffusion_model.input_blocks.0.0.weight": np.zeros((1, channels, 1, 1), np.float32),
        "model.diffusion_model.middle_block.1.transformer_blocks.0.attn2.to_k.weight": np.zeros((1, dim), np.float32),
        "first_stage_model.dummy": np.zeros(1, np.float32),
    }
    if family == "sd15":
        state["cond_stage_model.transformer.dummy"] = np.zeros(1, np.float32)
    else:
        for index in range(2):
            state[f"conditioner.embedders.{index}.dummy"] = np.zeros(1, np.float32)
    path = checkpoint_dir(cache) / name
    save_file(state, str(path))
    return path


def write_lora(cache, name, dim, *, channels=None, trigger=None):
    save_file = pytest.importorskip("safetensors.numpy").save_file
    key = "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_k"
    state = {key + ".lora_down.weight": np.zeros((2, dim), np.float32),
             key + ".lora_up.weight": np.zeros((8, 2), np.float32)}
    if channels:
        state.update({"lora_unet_conv_in.lora_down.weight": np.zeros((2, channels, 3, 3), np.float32),
                      "lora_unet_conv_in.lora_up.weight": np.zeros((8, 2, 1, 1), np.float32)})
    metadata = {"ss_activation_tags": trigger} if trigger else None
    save_file(state, str(lora_dir(cache) / name), metadata=metadata)


def test_edit_from_chooser_through_weighted_lora_inference(root, tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    # Odd dimensions and an alpha channel exercise the real img2img preparation.
    Image.new("RGBA", (67, 73), (255, 0, 0, 92)).save(source)
    original = source.read_bytes()
    cache = tmp_path / "models"
    write_checkpoint(cache, "custom-xl.safetensors", "sdxl")
    write_checkpoint(cache, "inpaint-xl.safetensors", "sdxl", 9)
    write_lora(cache, "style.safetensors", 2048, trigger="glass garden")
    write_lora(cache, "light.safetensors", 2048, trigger="soft lighting")
    write_lora(cache, "sd15.safetensors", 768)
    write_lora(cache, "inpaint.safetensors", 2048, channels=9)
    errors, calls, loaded = [], [], []
    monkeypatch.setattr(wizard.messagebox, "showerror", lambda title, message, **kw: errors.append(message))
    monkeypatch.setattr(wizard.filedialog, "askopenfilename", lambda **kw: str(source))

    class Generator:
        def __init__(self, device):
            self.device = device
        def manual_seed(self, seed):
            self.seed = seed
            return self

    class Pipe:
        num_timesteps = 1
        def __init__(self):
            self.adapters = []
            self.active = None
            self.device = None
        def load_lora_weights(self, path, *, adapter_name, **kwargs):
            assert kwargs == {"weight_name": Path(path).name, "local_files_only": True, "use_safetensors": True}
            assert self.device is None  # Load adapters before moving the model.
            self.adapters.append(adapter_name)
        def get_list_adapters(self):
            return {"unet": self.adapters}
        def set_adapters(self, names, adapter_weights):
            self.active = (names, adapter_weights)
        def enable_vae_tiling(self):
            pass
        def to(self, device):
            self.device = device
        def set_progress_bar_config(self, **kwargs):
            pass
        def __call__(self, **kwargs):
            calls.append(kwargs)
            kwargs["callback_on_step_end"](self, 0, 0, {})
            return SimpleNamespace(images=[Image.new("RGB", kwargs["image"].size, "blue")])

    unavailable = SimpleNamespace(is_available=lambda: False)
    torch = SimpleNamespace(Generator=Generator, inference_mode=nullcontext,
                            float32="float32", float16="float16",
                            cuda=unavailable, backends=SimpleNamespace(mps=unavailable))
    pipe = Pipe()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(StableDiffusionXLImg2ImgPipeline=Pipe))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace())
    real_version = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.17.1" if name == "peft" else real_version(name))
    monkeypatch.setattr(diffusion, "select_device", lambda *args: ("cpu", "fp32"))

    def fake_load(cls, options, kwargs, **runtime):
        assert cls is Pipe
        loaded.append(options)
        return pipe, {"checkpoint": options.checkpoint}

    monkeypatch.setattr(diffusion, "_load_local_checkpoint", fake_load)
    monkeypatch.setattr(diffusion, "runtime_versions", lambda: {})
    chooser = wizard.WorkflowWizard(root, project_dir=tmp_path)
    chooser.show_improve()
    next(child for child in chooser.frame.winfo_children()
         if isinstance(child, wizard.ttk.Button) and child.cget("text") == "Edit").invoke()
    app = chooser.active
    assert app.page == "source"
    app.next()
    assert app.page == "source" and errors.pop() == "Choose an image first."
    app.browse_source()
    assert app.source == source and app.mask is None
    assert "67 × 73" in app.source_label.cget("text")
    app.next()
    assert app.page == "model"
    assert "image-to-image" in app.heading.cget("text")
    assert set(app.model_selector["values"]) == {m for m in diffusion.MODELS if (m, "edit") in diffusion.WORKFLOWS} | {"local:custom-xl.safetensors"}
    app.model.set("local:custom-xl.safetensors")
    app.model_changed()
    assert "StableDiffusionXLImg2ImgPipeline" in app.model_description.cget("text")
    app.next()
    assert app.page == "loras"
    assert [item.name for item in app.lora_entries] == ["light.safetensors", "style.safetensors"]
    app.lora_list.selection_set(0, 1)
    app.next()
    assert app.page == "lora_weights"
    app.lora_weights["light.safetensors"].set("0.4")
    app.lora_weights["style.safetensors"].set("0.8")
    app.next()
    assert app.page == "prompt"
    assert app.prompt_canvas.winfo_exists()
    assert {info.trigger_words for _, info, _ in app.lora_descriptions} == {("soft lighting",), ("glass garden",)}
    app.prompt_box.insert("1.0", "glass garden, soft lighting")
    app.negative.set("blur")
    app.strength.set("0.4")
    app.device.set("cpu")
    app.seed.set("42")
    app.back()
    assert app.page == "lora_weights"
    assert app.lora_weights["style.safetensors"].get() == "0.8"
    app.next()
    assert app.prompt_box.get("1.0", "end-1c") == "glass garden, soft lighting"
    app.next()
    deadline = time.monotonic() + 5
    while app.busy and time.monotonic() < deadline:
        root.update()
        time.sleep(0.01)
    assert not app.busy and not errors, errors
    assert app.page == "result" and app.output.is_file()
    assert app.original_label.cget("image") and app.result_label.cget("image")
    assert len(calls) == len(loaded) == 1
    options, kwargs = loaded[0], calls[0]
    assert (options.mode, options.model, options.checkpoint) == ("edit", "sdxl", "custom-xl.safetensors")
    assert options.width is None and options.height is None
    assert [selection.weight for selection in options.loras] == [0.4, 0.8]
    assert pipe.active == (["rastermoves_lora_1", "rastermoves_lora_2"], [0.4, 0.8])
    assert pipe.device == "cpu"
    assert kwargs["image"].size == (72, 80)
    assert kwargs["image"].getpixel((0, 0)) == (255, 0, 0)
    assert "mask_image" not in kwargs and "width" not in kwargs and "height" not in kwargs
    assert kwargs["strength"] == 0.4 and kwargs["negative_prompt"] == "blur"
    assert kwargs["generator"].seed == 42
    with Image.open(app.output) as edited:
        assert edited.size == (67, 73) and edited.getpixel((0, 0)) == (0, 0, 255, 92)
    report = json.loads(app.output.with_suffix(".png.json").read_text())
    assert report["pipeline"] == "StableDiffusionXLImg2ImgPipeline"
    assert report["source_sha256"] == hashlib.sha256(original).hexdigest()
    assert report["mask_sha256"] is None
    assert [item["weight"] for item in report["component"]["loras"]] == [0.4, 0.8]
    assert source.read_bytes() == original


def test_edit_checkpoint_removed_and_no_lora_navigation(root, tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    Image.new("RGB", (64, 64), "green").save(source)
    checkpoint = write_checkpoint(tmp_path / "models", "custom.safetensors", "sd15")
    errors = []
    monkeypatch.setattr(wizard.messagebox, "showerror", lambda title, message, **kw: errors.append(message))
    app = wizard.DiffusionWizard(root, "edit", project_dir=tmp_path, input_path=source, home=lambda *_: None)
    app.next()
    app.model.set("local:custom.safetensors")
    checkpoint.unlink()
    app.refresh_checkpoints()
    assert app.model.get() == ""
    app.next()
    assert app.page == "model" and errors
    app.model.set("sd15")
    app.model_changed()
    assert "StableDiffusionImg2ImgPipeline" in app.model_description.cget("text")
    app.next()
    assert app.page == "loras"
    app.next()
    assert app.page == "prompt"
    app.back()
    assert app.page == "loras"
    app.back()
    assert app.page == "model"
    app.back()
    assert app.page == "source" and app.source == source
