"""Conditioning selection and wizard handoff use synthetic, local-only inputs."""
import time
from types import SimpleNamespace

import pytest
from PIL import Image

pytest.importorskip("tkinter")
pytest.importorskip("PIL.ImageTk")
from rastermoves import conditioning_ui, wizard
from rastermoves.conditioning import ControlNetSelection
from rastermoves.conditioning_ui import ConditioningDialog, ConditioningState, ControlImageEntry
from rastermoves.errors import UpscaleError
from rastermoves.flux import KLEIN_MODELS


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


@pytest.fixture
def images(tmp_path):
    result = []
    for index, color in enumerate(("red", "blue", "green", "yellow")):
        path = tmp_path / f"synthetic-{index}.png"
        Image.new("RGB", (64, 64), color).save(path)
        result.append(path)
    return result


def test_ordered_request_is_an_immutable_path_snapshot(images):
    a, b, c, d = images
    state = ConditioningState(
        controls=[ControlImageEntry(ControlNetSelection("sd15-canny", scale=0.7), a),
                  ControlImageEntry(ControlNetSelection("sd15-depth", start=0.2, end=0.8), b)],
        references=[d, c], reference_adapter="sd15-plus-face", reference_scale=0.45)
    options, inputs = state.request("sd15", "repaint", "auto")
    state.controls.reverse()
    state.references.clear()
    assert tuple(choice.model for choice in options["controlnets"]) == ("sd15-canny", "sd15-depth")
    assert inputs == {"control_images": (a, b), "reference_images": (d, c)}
    assert options["reference_scale"] == 0.45
    assert options["reference_adapter"] == "sd15-plus-face"


def test_switching_models_does_not_silently_drop_guides_or_references(images):
    state = ConditioningState(controls=[ControlImageEntry(ControlNetSelection("sd15-canny"), images[0])])
    with pytest.raises(UpscaleError):
        state.request("sdxl", "generate", "auto")
    with pytest.raises(UpscaleError, match="does not support ControlNet"):
        state.request(next(iter(KLEIN_MODELS)), "edit", "auto")
    state.controls.clear()
    state.references.append(images[1])
    state.reference_adapter = "sd15-plus-face"
    with pytest.raises(UpscaleError, match="matching"):
        state.request("sdxl", "repaint", "auto")
    with pytest.raises(UpscaleError, match="Extra references"):
        state.request("sd-turbo", "edit", "auto")
    assert state.references == [images[1]]


def test_klein_references_do_not_acquire_an_sd_image_adapter(images):
    state = ConditioningState(references=images[:2])
    options, inputs = state.request(next(iter(KLEIN_MODELS)), "edit", "diffusers")
    assert options["reference_adapter"] is None
    assert inputs["reference_images"] == tuple(images[:2])
    with pytest.raises(UpscaleError, match="Extra references"):
        state.request(next(iter(KLEIN_MODELS)), "generate", "auto")


def test_programmatic_state_rejects_reference_strength_without_adapter(images):
    state = ConditioningState(references=images[:1], reference_scale=0.75)
    with pytest.raises(UpscaleError, match="requires an IP-Adapter"):
        state.request(next(iter(KLEIN_MODELS)), "edit", "diffusers")


@pytest.mark.parametrize("klein", [False, True])
def test_dialog_resets_inapplicable_reference_strength_on_apply(images, klein):
    accepted, closed = [], []
    dialog = SimpleNamespace(
        state=ConditioningState(references=images[:1] if klein else [], reference_scale=0.75),
        model=next(iter(KLEIN_MODELS)) if klein else "sd15", mode="edit", backend="auto",
        reference_adapter=SimpleNamespace(get=lambda: conditioning_ui.NATIVE_REFERENCE if klein else "sd15-plus-face"),
        reference_scale=SimpleNamespace(get=lambda: pytest.fail("An inapplicable strength field must not be read")),
        on_apply=accepted.append, close=lambda: closed.append(True),
    )
    ConditioningDialog.apply(dialog)
    state, = accepted
    assert state.reference_adapter is None
    assert state.reference_scale == 0.6
    assert closed == [True]


def test_native_backend_and_missing_files_fail_before_worker(images):
    state = ConditioningState(references=[images[0]], reference_adapter="sd15-plus-face")
    with pytest.raises(UpscaleError, match="Diffusers"):
        state.request("sd15", "edit", "sd.cpp")
    images[0].unlink()
    with pytest.raises(UpscaleError, match="existing conditioning image"):
        state.request("sd15", "edit", "auto")


def test_dialog_edit_order_and_apply_preserve_original_until_accept(root, images, monkeypatch):
    original = ConditioningState()
    accepted = []
    dialog = ConditioningDialog(root, original, model="sd15", mode="edit", backend="auto", on_apply=accepted.append)
    for model, path in zip(("sd15-canny", "sd15-depth"), images[:2]):
        dialog.control_model.set(model)
        dialog.control_image.set(str(path))
        dialog.save_control(False)
    dialog.control_list.selection_set("1")
    dialog.move_control(-1)
    dialog.select_control()
    dialog.control_scale.set("0.65")
    dialog.save_control(True)
    monkeypatch.setattr(conditioning_ui.filedialog, "askopenfilenames", lambda **_kw: tuple(map(str, images[2:])))
    dialog.add_references()
    dialog.reference_list.selection_set(1)
    dialog.move_reference(-1)
    assert not original.controls and not original.references
    dialog.apply()
    state, = accepted
    options, runtime = state.request("sd15", "edit", "auto")
    assert [item.model for item in options["controlnets"]] == ["sd15-depth", "sd15-canny"]
    assert options["controlnets"][0].scale == 0.65
    assert runtime["control_images"] == (images[1], images[0])
    assert runtime["reference_images"] == (images[3], images[2])
    assert not original.controls and not original.references


def test_cancel_leaves_the_original_selection_untouched(root, images):
    state = ConditioningState(references=[images[0]], reference_adapter="sd15-plus-face")
    dialog = ConditioningDialog(root, state, model="sd15", mode="generate", backend="auto",
                                on_apply=lambda _state: pytest.fail("Cancel must not apply"))
    dialog.state.references.append(images[1])
    dialog.close()
    assert state.references == [images[0]]


def test_wizard_passes_selected_models_and_images_to_shared_runner(root, tmp_path, images, monkeypatch):
    calls = []
    def fake(options, output, **runtime):
        calls.append((options, runtime))
        Image.new("RGB", (64, 64), "blue").save(output)
        return output
    monkeypatch.setattr(wizard, "run_diffusion", fake)
    app = wizard.DiffusionWizard(root, "generate", project_dir=tmp_path, home=lambda **_kw: None)
    app.conditioning = ConditioningState(
        controls=[ControlImageEntry(ControlNetSelection("sd15-canny", scale=0.8), images[0])],
        references=images[1:3], reference_adapter="sd15-plus-face", reference_scale=0.55)
    app.prompt = "a synthetic blue square"
    app.width.set("64")
    app.height.set("64")
    app.start_run()
    deadline = time.monotonic() + 5
    while app.busy and time.monotonic() < deadline:
        root.update()
        time.sleep(0.01)
    assert not app.busy
    options, runtime = calls[0]
    assert options.controlnets == (ControlNetSelection("sd15-canny", scale=0.8),)
    assert options.reference_adapter == "sd15-plus-face" and options.reference_scale == 0.55
    assert runtime["control_images"] == (images[0],)
    assert runtime["reference_images"] == tuple(images[1:3])
    assert app.output.is_file()


def test_incompatible_model_change_blocks_run_before_output_folder(root, tmp_path, images):
    app = wizard.DiffusionWizard(root, "generate", project_dir=tmp_path, home=lambda **_kw: None)
    app.conditioning = ConditioningState(controls=[ControlImageEntry(ControlNetSelection("sd15-depth"), images[0])])
    app.model.set("sdxl")
    app.prompt = "a synthetic blue square"
    before = set(tmp_path.iterdir())
    with pytest.raises(UpscaleError):
        app.start_run()
    assert not app.busy and app.worker is None
    assert set(tmp_path.iterdir()) == before


@pytest.mark.parametrize("reference_count,native_vram,match", [(9, "0", "eight"), (1, "4", "VRAM")])
def test_shared_input_preflight_blocks_worker_and_output_creation(
        tmp_path, images, reference_count, native_vram, match):
    # Exercise the real pre-worker boundary even on hosts without a Tk display.
    options = wizard.DiffusionOptions(model="sd15", prompt="a synthetic blue square",
        reference_adapter="sd15-plus-face", vram_gb=float(native_vram))
    app = SimpleNamespace(mode="generate", options=lambda: options,
        conditioning=ConditioningState(references=[images[0]] * reference_count,
                                       reference_adapter="sd15-plus-face"), busy=False, worker=None)
    before = set(tmp_path.iterdir())
    with pytest.raises(UpscaleError, match=match):
        wizard.DiffusionWizard.start_run(app)
    assert not app.busy and app.worker is None
    assert set(tmp_path.iterdir()) == before
