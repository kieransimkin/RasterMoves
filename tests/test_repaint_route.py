"""Repaint selection geometry and a full Tk route with simulated diffusion."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import hashlib
import importlib.metadata
import json
import sys
import time

import pytest
from PIL import Image

pytest.importorskip("tkinter")
pytest.importorskip("PIL.ImageTk")
from rastermoves import diffusion, wizard
from rastermoves.errors import UpscaleError
from rastermoves.mask_editor import MaskHistory, apply_selection, brush_segment, read_mask, source_point
from test_edit_route import write_checkpoint, write_lora, root


def test_source_coordinate_mapping_and_selection_geometry():
    assert source_point(50, 25, (100, 50), (400, 200)) == (200, 100)
    assert source_point(-100, 1000, (100, 50), (400, 200)) == (0, 199)
    mask = Image.new("L", (100, 100))
    assert apply_selection(mask, "Rectangle", [(40, 50), (10, 20)], 255)
    assert mask.getbbox() == (10, 20, 41, 51)
    assert apply_selection(mask, "Ellipse", [(15, 25), (35, 45)], 0)
    assert mask.getpixel((25, 35)) == 0 and mask.getpixel((15, 25)) == 255
    assert apply_selection(mask, "Freehand lasso", [(60, 60), (80, 60), (70, 80)], 255)
    assert mask.getpixel((70, 65)) == 255 and mask.getpixel((60, 80)) == 0
    before = mask.tobytes()
    assert not apply_selection(mask, "Freehand lasso", [(2, 2), (3, 3)], 255)
    assert mask.tobytes() == before
    assert set(mask.tobytes()) == {0, 255}


def test_brush_erase_history_and_redo_invalidation():
    single = Image.new("L", (64, 64))
    brush_segment(single, (1, 1), (1, 1), 1, 255)
    assert single.getbbox() == (1, 1, 2, 2)
    mask = Image.new("L", (64, 64))
    history = MaskHistory()
    history.remember(mask)
    brush_segment(mask, (2, 12), (40, 12), 5, 255)
    assert all(mask.getpixel((x, 12)) == 255 for x in range(2, 41))
    painted = mask.tobytes()
    history.remember(mask)
    brush_segment(mask, (16, 12), (24, 12), 3, 0)
    assert mask.getpixel((20, 12)) == 0
    erased = mask.tobytes()
    mask = history.undo(mask)
    assert mask.tobytes() == painted
    mask = history.redo(mask)
    assert mask.tobytes() == erased
    mask = history.undo(mask)
    history.remember(mask)
    apply_selection(mask, "Rectangle", [(50, 50), (55, 55)], 255)
    assert not history.redo_stack
    for _ in range(25):
        history.remember(mask)
    assert len(history.undo_stack) == 20


def test_import_masks_binary_and_reject_transparency(tmp_path):
    path = tmp_path / "mask.png"
    image = Image.new("L", (12, 10), 127)
    image.putpixel((5, 5), 128)
    image.save(path)
    assert read_mask(path, (12, 10)).getbbox() == (5, 5, 6, 6)
    with pytest.raises(UpscaleError, match="dimensions"):
        read_mask(path, (11, 10))
    Image.new("RGBA", (12, 10), (255, 255, 255, 0)).save(path)
    with pytest.raises(UpscaleError, match="opaque"):
        read_mask(path, (12, 10))
    image.save(path, transparency=127)
    with pytest.raises(UpscaleError, match="opaque"):
        read_mask(path, (12, 10))


def drag(app, *points):
    def event(point):
        return SimpleNamespace(x=point[0], y=point[1])
    app.paint_start(event(points[0]))
    for point in points[1:-1]:
        app.paint_move(event(point))
    app.paint_release(event(points[-1]))


def test_tk_selection_tools_and_history_persist(root, tmp_path, monkeypatch):
    first, second = tmp_path / "one.png", tmp_path / "two.png"
    Image.new("RGB", (120, 90), "green").save(first)
    Image.new("RGB", (80, 100), "blue").save(second)
    app = wizard.DiffusionWizard(root, "repaint", project_dir=tmp_path, input_path=first, home=lambda *_: None)
    app.next()
    app.mask_zoom.set("100%")
    app.set_mask_zoom()
    root.update_idletasks()
    app.mask_tool.set("Rectangle")
    drag(app, (5, 5), (55, 45))
    assert app.mask.getbbox() == (5, 5, 56, 46)
    original = app.mask.tobytes()
    app.mask_tool.set("Ellipse")
    app.eraser.set(True)
    drag(app, (15, 15), (35, 35))
    assert app.mask.getpixel((25, 25)) == 0
    app.undo_mask()
    assert app.mask.tobytes() == original
    app.redo_mask()
    assert app.mask.getpixel((25, 25)) == 0
    app.mask_tool.set("Freehand lasso")
    app.eraser.set(False)
    drag(app, (70, 50), (100, 50), (85, 75), (70, 50))
    assert app.mask.getpixel((85, 60)) == 255
    app.mask_tool.set("Brush")
    app.brush.set(3)
    drag(app, (3, 70), (40, 70))
    assert app.mask.getpixel((20, 70)) == 255
    before = app.mask.tobytes()
    app.next()
    assert app.page == "model"
    app.back()
    assert app.page == "mask" and app.mask.tobytes() == before
    app.undo_mask()
    assert app.mask.getpixel((20, 70)) == 0
    app.select_all_mask()
    assert app.mask.getextrema() == (255, 255)
    app.invert_mask()
    assert not app.mask.getbbox()
    app.undo_mask()
    assert app.mask.getextrema() == (255, 255)
    app.back()
    monkeypatch.setattr(wizard.filedialog, "askopenfilename", lambda **kw: str(second))
    app.browse_source()
    app.next()
    assert app.mask.size == (80, 100) and not app.mask.getbbox()
    assert not app.mask_history.undo_stack and not app.mask_history.redo_stack


def test_actual_size_scroll_coordinates(root, tmp_path):
    source = tmp_path / "large.png"
    Image.new("RGB", (1400, 1100), "green").save(source)
    root.geometry("850x650")
    app = wizard.DiffusionWizard(root, "repaint", project_dir=tmp_path, input_path=source, home=lambda *_: None)
    app.next()
    app.mask_zoom.set("100%")
    app.set_mask_zoom()
    root.update_idletasks()
    app.canvas.xview_moveto(0.2)
    app.canvas.yview_moveto(0.25)
    origin = (int(app.canvas.canvasx(0)), int(app.canvas.canvasy(0)))
    assert min(origin) > 0
    app.mask_tool.set("Rectangle")
    drag(app, (5, 5), (15, 15))
    assert app.mask.getbbox() == (origin[0]+5, origin[1]+5, origin[0]+16, origin[1]+16)


def test_repaint_from_chooser_through_masked_weighted_inference(root, tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    Image.new("RGBA", (67, 73), (255, 0, 0, 92)).save(source)
    original = source.read_bytes()
    cache = tmp_path / "models"
    write_checkpoint(cache, "base-xl.safetensors", "sdxl")
    write_checkpoint(cache, "paint-xl.safetensors", "sdxl", 9)
    write_lora(cache, "light.safetensors", 2048, trigger="soft lighting")
    write_lora(cache, "paint-style.safetensors", 2048, channels=9, trigger="cobalt glass")
    write_lora(cache, "base-only.safetensors", 2048, channels=4)
    write_lora(cache, "sd15.safetensors", 768)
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
            assert self.device is None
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
            # Deliberately return blue everywhere to test RasterMoves' compositing.
            return SimpleNamespace(images=[Image.new("RGB", kwargs["image"].size, "blue")])

    unavailable = SimpleNamespace(is_available=lambda: False)
    torch = SimpleNamespace(Generator=Generator, inference_mode=nullcontext,
                            float32="float32", float16="float16", cuda=unavailable,
                            backends=SimpleNamespace(mps=unavailable))
    pipe = Pipe()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(StableDiffusionXLInpaintPipeline=Pipe))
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
         if isinstance(child, wizard.ttk.Button) and child.cget("text") == "Repaint").invoke()
    app = chooser.active
    assert app.page == "source"
    app.next()
    assert errors.pop() == "Choose an image first."
    app.browse_source()
    app.next()
    assert app.page == "mask"
    app.next()
    assert errors.pop() == "Select a nonempty area to repaint."
    app.mask_zoom.set("100%")
    app.set_mask_zoom()
    root.update_idletasks()
    app.mask_tool.set("Rectangle")
    drag(app, (10, 10), (30, 35))
    app.eraser.set(True)
    app.mask_tool.set("Ellipse")
    drag(app, (16, 16), (24, 24))
    expected = app.mask.copy()
    assert expected.getpixel((12, 12)) == 255 and expected.getpixel((20, 20)) == 0
    app.next()
    assert app.page == "model" and "inpainting" in app.heading.cget("text")
    assert set(app.model_selector["values"]) == {m for m in diffusion.MODELS if (m, "repaint") in diffusion.WORKFLOWS} | {"local:paint-xl.safetensors"}
    app.model.set("local:paint-xl.safetensors")
    app.model_changed()
    assert "StableDiffusionXLInpaintPipeline" in app.model_description.cget("text")
    app.next()
    assert [entry.name for entry in app.lora_entries] == ["light.safetensors", "paint-style.safetensors"]
    app.lora_list.selection_set(0, 1)
    app.next()
    assert app.page == "lora_weights"
    app.lora_weights["light.safetensors"].set("0.4")
    app.lora_weights["paint-style.safetensors"].set("0.8")
    app.next()
    assert app.page == "prompt"
    assert {info.trigger_words for _, info, _ in app.lora_descriptions} == {("soft lighting",), ("cobalt glass",)}
    app.prompt_box.insert("1.0", "cobalt glass, soft lighting")
    app.negative.set("blur")
    app.strength.set("0.85")
    app.device.set("cpu")
    app.offline.set(True)
    app.next()
    deadline = time.monotonic() + 5
    while app.busy and time.monotonic() < deadline:
        root.update()
        time.sleep(0.01)
    assert not app.busy and not errors, errors
    assert app.page == "result" and app.output.is_file()
    assert app.original_label.cget("image") and app.result_label.cget("image")
    assert len(calls) == len(loaded) == 1
    assert loaded[0].checkpoint == "paint-xl.safetensors"
    assert pipe.active == (["rastermoves_lora_1", "rastermoves_lora_2"], [0.4, 0.8])
    kwargs = calls[0]
    assert kwargs["image"].size == kwargs["mask_image"].size == (72, 80)
    assert kwargs["mask_image"].crop((0, 0, 67, 73)).tobytes() == expected.tobytes()
    assert kwargs["strength"] == 0.85 and kwargs["prompt"] == "cobalt glass, soft lighting"
    saved_mask = app.output.parent / "mask.png"
    with Image.open(saved_mask) as mask:
        assert mask.mode == "L" and mask.tobytes() == expected.tobytes()
    with Image.open(app.output) as result:
        assert result.size == (67, 73)
        for y in range(result.height):
            for x in range(result.width):
                assert result.getpixel((x, y)) == ((0, 0, 255, 92) if expected.getpixel((x, y)) else (255, 0, 0, 92))
    report = json.loads(app.output.with_suffix(".png.json").read_text())
    assert report["pipeline"] == "StableDiffusionXLInpaintPipeline"
    assert report["source_sha256"] == hashlib.sha256(original).hexdigest()
    assert report["mask_sha256"] == hashlib.sha256(saved_mask.read_bytes()).hexdigest()
    assert [item["weight"] for item in report["component"]["loras"]] == [0.4, 0.8]
    assert source.read_bytes() == original
