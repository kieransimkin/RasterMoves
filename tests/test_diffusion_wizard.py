"""Headless-capable Tk route and preview smoke tests, using synthetic data."""
import time
from types import SimpleNamespace

import pytest
from PIL import Image

pytest.importorskip("tkinter")
pytest.importorskip("PIL.ImageTk")
from rastermoves import wizard


@pytest.fixture
def root():
    try:
        root = wizard.tk.Tk()
    except wizard.tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    try:
        yield root
    finally:
        try:
            root.destroy()
        except wizard.tk.TclError:
            pass


def test_workflow_chooser_and_repaint_mask(root, tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    Image.new("RGB", (96, 80), "green").save(source)
    app = wizard.WorkflowWizard(root, project_dir=tmp_path, input_path=source)
    assert any(child.cget("text") == "Improve existing image or generate a new one"
               for child in app.frame.winfo_children() if isinstance(child, wizard.ttk.Label))
    app.show_improve()
    app.open_mode("repaint")
    active = app.active
    assert active.page == "source"
    active.next()
    assert active.page == "mask"
    active.paint_start(SimpleNamespace(x=40, y=40))
    assert active.mask.getbbox()
    active.next()
    assert active.page == "model"
    active.next()
    assert active.page == "loras"
    active.next()
    assert active.page == "prompt"
    active.go_home()
    assert app.active is None
    assert app.frame.winfo_exists()


def test_generate_preview_without_download(root, tmp_path, monkeypatch):
    def fake(options, output, **kw):
        assert options.mode == "generate"
        assert options.prompt == "a blue square"
        assert kw["source"] is None
        Image.new("RGB", (64, 64), "blue").save(output)
        return output
    monkeypatch.setattr(wizard, "run_diffusion", fake)
    app = wizard.WorkflowWizard(root, project_dir=tmp_path)
    app.open_mode("generate")
    active = app.active
    assert active.page == "model"
    active.next()
    assert active.page == "loras"
    active.next()
    active.prompt_box.insert("1.0", "a blue square")
    active.next()
    deadline = time.monotonic() + 5
    while active.busy and time.monotonic() < deadline:
        root.update()
        time.sleep(0.01)
    assert not active.busy
    assert active.page == "result"
    assert active.output.is_file()
    assert active.result_label.cget("image")
    active.back()
    assert active.page == "prompt"
    assert active.prompt_box.get("1.0", "end-1c") == "a blue square"


def test_upscale_wizard_reuses_controls(root, tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGB", (64, 64), "green").save(source)
    app = wizard.WorkflowWizard(root, project_dir=tmp_path, input_path=source)
    app.open_mode("upscale")
    active = app.active
    assert active._wizard_index == 0
    assert not active.run_button.winfo_manager()
    active._wizard_next()
    assert active._wizard_index == 1
    active._wizard_next()
    assert active._wizard_index == 2
    assert active.run_button.winfo_manager() == "pack"
    active._wizard_back()
    active._wizard_back()
    active._wizard_back()
    assert app.active is None


def test_result_progress_switches_modes_and_shows_elapsed(root, tmp_path):
    app = wizard.WorkflowWizard(root, project_dir=tmp_path)
    app.open_mode("generate")
    active = app.active
    active.index = len(active.pages) - 1
    active.show_page()
    active.started_at = time.monotonic() - 65
    active.show_progress(45.5, "Downloading unet/model.safetensors")
    assert str(active.progress["mode"]) == "determinate"
    assert float(active.progress["value"]) == 45.5
    assert "45.5%" in active.progress_detail.cget("text")
    assert "Downloading" in active.result_label.cget("text")
    active.show_progress(None, "Moving loaded model to cuda:0")
    assert str(active.progress["mode"]) == "indeterminate"
    assert "cuda:0" in active.result_label.cget("text")
    assert "No measurable percentage" in active.progress_detail.cget("text")
    assert "Elapsed 01:05" in active.progress_detail.cget("text")
    active.stop.set()
    active.update_progress_detail()
    assert "Cancellation requested" in active.result_label.cget("text")


def test_animate_an_image_opens_filtered_video_wizard(root, tmp_path, monkeypatch):
    from rastermoves import video_generation_ui
    from rastermoves.video_generation import IMAGE_VIDEO_MODELS

    source = tmp_path / "rocket.png"
    Image.new("RGB", (128, 128)).save(source)
    opened = []
    dialog_class = video_generation_ui.VideoGenerationDialog

    def capture(*args, **kwargs):
        opened.append(dialog_class(*args, **kwargs))

    monkeypatch.setattr(video_generation_ui, "VideoGenerationDialog", capture)
    app = wizard.WorkflowWizard(root, project_dir=tmp_path, input_path=source)
    button = next(widget for widget in app.frame.winfo_children()
                  if isinstance(widget, wizard.ttk.Button) and widget.cget("text") == "Animate an image")
    button.invoke()
    dialog, = opened
    assert dialog.model_choices == IMAGE_VIDEO_MODELS
    assert dialog.source.get() == str(source)
    assert dialog.model.get() == "svd"
    assert str(dialog.prompt.cget("state")) == "disabled"
    dialog.model.set("i2vgen-xl")
    dialog.model_defaults()
    assert str(dialog.prompt.cget("state")) == "normal"
    assert str(dialog.dataset_picker.cget("state")) == "disabled"
    dialog.close()
