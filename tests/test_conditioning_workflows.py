"""Synthetic public conditioning contracts: no model downloads or real portraits."""
import json
import os
import sys
from contextlib import nullcontext
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from rastermoves import diffusion as d
from rastermoves import flux
from rastermoves.conditioning import ControlNetSelection
from rastermoves.errors import DownloadCancelled, UpscaleError


def _copy_images(value):
    """Keep independent assertions after the renderer has released its buffers."""
    if isinstance(value, Image.Image):
        return value.copy()
    if isinstance(value, (tuple, list)):
        return [_copy_images(item) for item in value]
    return value


def _images(value):
    if isinstance(value, Image.Image):
        return [value]
    return [image for item in value for image in _images(item)]


def _values(value):
    return list(value) if isinstance(value, (tuple, list)) else [value]


class RecordingPipeline:
    def __init__(self):
        self.calls = []
        self.before_result = None

    def __call__(self, **kwargs):
        self.calls.append({name: _copy_images(value) for name, value in kwargs.items()})
        if self.before_result is not None:
            self.before_result()
        kwargs["callback_on_step_end"](self, 0, 0, {})
        if "width" in kwargs:
            size = (kwargs["width"], kwargs["height"])
        else:
            size = _images(kwargs["image"])[0].size
        return SimpleNamespace(images=[Image.new("RGB", size, "blue")])


@pytest.fixture
def pipeline(monkeypatch):
    unavailable = SimpleNamespace(is_available=lambda: False)
    runtime = SimpleNamespace(
        Generator=lambda **_: SimpleNamespace(manual_seed=lambda seed: seed),
        inference_mode=nullcontext, cuda=unavailable,
        backends=SimpleNamespace(mps=unavailable),
    )
    pipeline = RecordingPipeline()
    monkeypatch.setattr(d, "_load_pipeline", lambda *a, **kw: (runtime, pipeline, "cpu", "fp32", {}))
    monkeypatch.setattr(d, "runtime_versions", dict)
    monkeypatch.setattr(d, "publish_bitmap", lambda *a, **kw: None)
    return pipeline


@pytest.mark.parametrize("family", ("sd15", "sdxl"))
@pytest.mark.parametrize("mode", ("generate", "edit", "repaint"))
def test_controlnet_reaches_each_pipeline_with_source_and_mask_semantics(pipeline, family, mode):
    generating = mode == "generate"
    size = (80, 96) if generating else (67, 91)
    source = Image.new("RGBA", size, (255, 0, 0, 92))
    mask = Image.new("L", size)
    ImageDraw.Draw(mask).rectangle((15, 20, 35, 40), fill=255)
    control = Image.new("RGB", size, "green")
    options = d.DiffusionOptions(
        mode=mode, model=family, prompt="a synthetic blue region", backend="diffusers",
        width=size[0] if generating else None, height=size[1] if generating else None,
        controlnets=(ControlNetSelection(f"{family}-canny", scale=0.7, start=0.1, end=0.8),),
    )
    result, report = d.render(
        options, source=None if generating else source,
        mask=mask if mode == "repaint" else None, control_images=[control],
    )
    call, = pipeline.calls
    expected_class = {
        ("sd15", "generate"): "StableDiffusionControlNetPipeline",
        ("sd15", "edit"): "StableDiffusionControlNetImg2ImgPipeline",
        ("sd15", "repaint"): "StableDiffusionControlNetInpaintPipeline",
        ("sdxl", "generate"): "StableDiffusionXLControlNetPipeline",
        ("sdxl", "edit"): "StableDiffusionXLControlNetImg2ImgPipeline",
        ("sdxl", "repaint"): "StableDiffusionXLControlNetInpaintPipeline",
    }[family, mode]
    assert report["pipeline"] == expected_class
    assert result.size == size
    controls = _images(call["image" if generating else "control_image"])
    assert len(controls) == 1
    assert controls[0].size == ((80, 96) if generating else (72, 96))
    assert controls[0].getpixel((0, 0)) == (0, 128, 0)
    assert _values(call["controlnet_conditioning_scale"]) == [0.7]
    assert _values(call["control_guidance_start"]) == [0.1]
    assert _values(call["control_guidance_end"]) == [0.8]
    assert ("mask_image" in call) == (mode == "repaint")
    if not generating:
        assert call["image"].getpixel((0, 0)) == (255, 0, 0)
        assert result.getpixel((20, 25)) == (0, 0, 255, 92)
    if mode == "repaint":
        assert result.getpixel((0, 0)) == (255, 0, 0, 92)
        assert d.model_component(options) == d.INPAINT[family]


def test_multiple_controls_and_identity_references_remain_distinct(pipeline):
    source = Image.new("RGB", (80, 96), "red")
    mask = Image.new("L", source.size, 255)
    controls = [Image.new("RGB", source.size, "green"), Image.new("RGB", source.size, "white")]
    references = [Image.new("RGB", (50, 70), "purple"), Image.new("RGB", (70, 50), "yellow")]
    options = d.DiffusionOptions(
        mode="repaint", prompt="repair a synthetic face", backend="diffusers",
        controlnets=(
            ControlNetSelection("sd15-canny", scale=0.55, start=0.0, end=0.65),
            ControlNetSelection("sd15-depth", scale=0.8, start=0.2, end=1.0),
        ), reference_adapter="sd15-plus-face", reference_scale=0.72,
    )
    result, report = d.render(
        options, source=source, mask=mask, control_images=controls, reference_images=references,
    )
    call, = pipeline.calls
    assert [image.getpixel((0, 0)) for image in _images(call["control_image"])] == [
        (0, 128, 0), (255, 255, 255),
    ]
    assert call["controlnet_conditioning_scale"] == [0.55, 0.8]
    assert call["control_guidance_start"] == [0.0, 0.2]
    assert call["control_guidance_end"] == [0.65, 1.0]
    assert [image.getpixel((0, 0)) for image in _images(call["ip_adapter_image"])] == [
        (128, 0, 128), (255, 255, 0),
    ]
    assert result.size == source.size
    assert report["options"]["reference_adapter"] == "sd15-plus-face"
    assert report["options"]["reference_scale"] == 0.72
    # Public provenance must remain JSON data; input images do not belong in options.
    json.dumps(report)


def test_control_map_tracks_face_region_and_nearest_semantic_labels(pipeline):
    source = Image.new("RGB", (1024, 768), "red")
    mask = Image.new("L", source.size)
    mask.paste(255, (600, 400, 700, 500))
    control = Image.new("RGB", source.size, (17, 33, 65))
    control.paste((129, 5, 201), (600, 0, 1024, 768))
    control.paste((9, 243, 21), (0, 450, 1024, 768))
    before = control.tobytes()
    options = d.DiffusionOptions(
        mode="repaint", prompt="repair a synthetic face", backend="diffusers", working_edge=256,
        controlnets=(ControlNetSelection("sd15-segmentation"),),
    )
    result, report = d.render(options, source=source, mask=mask, control_images=[control])
    call, = pipeline.calls
    conditioned, = _images(call["control_image"])
    # The 100px face selection receives 128px context on each side, then fits 256px.
    expected = control.crop((472, 272, 828, 628)).resize((256, 256), Image.Resampling.NEAREST)
    assert report["working_region"] == [472, 272, 828, 628]
    assert conditioned.size == (256, 256)
    assert conditioned.tobytes() == expected.tobytes()
    assert set(map(tuple, np.unique(np.asarray(conditioned).reshape(-1, 3), axis=0))) == {
        (17, 33, 65), (129, 5, 201), (9, 243, 21),
    }
    assert control.tobytes() == before
    assert result.size == source.size
    assert result.getpixel((599, 450)) == (255, 0, 0)
    assert result.getpixel((650, 450)) == (0, 0, 255)
    assert result.getpixel((700, 450)) == (255, 0, 0)


def test_references_keep_independent_geometry_when_face_region_is_cropped(pipeline):
    source = Image.new("RGB", (1024, 768), "red")
    mask = Image.new("L", source.size)
    mask.paste(255, (600, 400, 700, 500))
    reference = Image.new("RGB", (800, 1600), "purple")
    reference.paste("yellow", (0, 0, 800, 400))
    reference.paste("green", (0, 1200, 800, 1600))
    options = d.DiffusionOptions(
        mode="repaint", prompt="repair a synthetic face", backend="diffusers", working_edge=256,
        reference_adapter="sd15-plus-face",
    )
    _, report = d.render(options, source=source, mask=mask, reference_images=[reference])
    call, = pipeline.calls
    prepared, = _images(call["ip_adapter_image"])
    assert report["working_region"] == [472, 272, 828, 628]
    assert prepared.height == prepared.width * 2
    assert max(prepared.size) <= 256
    assert prepared.getpixel((prepared.width // 2, 0)) == (255, 255, 0)
    assert prepared.getpixel((prepared.width // 2, prepared.height - 1)) == (0, 128, 0)
    assert reference.size == (800, 1600)


@pytest.mark.parametrize("model", (flux.KLEIN_4B, flux.KLEIN_BASE_4B))
def test_klein_source_precedes_ordered_independently_bounded_references(pipeline, model):
    source = Image.new("RGBA", (67, 91), (255, 0, 0, 92))
    first = Image.new("RGB", (120, 60), "green")
    second = Image.new("RGB", (400, 800), "purple")
    originals = [(image.size, image.tobytes()) for image in (source, first, second)]
    options = d.DiffusionOptions(
        mode="edit", model=model, prompt="keep the scene and match the reference face",
        backend="diffusers", working_edge=96,
    )
    result, report = d.render(options, source=source, reference_images=[first, second])
    call, = pipeline.calls
    images = _images(call["image"])
    assert len(images) == 3
    assert [image.getpixel((0, 0)) for image in images] == [(255, 0, 0), (0, 128, 0), (128, 0, 128)]
    assert images[0].size == (80, 96)
    assert images[1].width == images[1].height * 2
    assert images[2].height == images[2].width * 2
    assert all(max(image.size) <= 96 for image in images)
    assert "strength" not in call and "ip_adapter_image" not in call
    assert (call["width"], call["height"]) == (80, 96)
    assert result.size == (67, 91)
    assert result.getpixel((0, 0)) == (0, 0, 255, 92)
    assert originals == [(image.size, image.tobytes()) for image in (source, first, second)]
    json.dumps(report)


@pytest.mark.parametrize("input_kind", ("path", "pil", "stream"))
def test_reference_and_control_input_forms_use_same_pixels(tmp_path, pipeline, input_kind):
    originals = [Image.new("RGB", (80, 96), color) for color in ("red", "green", "purple")]
    inputs = []
    for index, image in enumerate(originals):
        if input_kind == "path":
            value = tmp_path / f"input-{index}.png"
            image.save(value)
        elif input_kind == "stream":
            value = BytesIO()
            image.save(value, format="PNG")
            value.seek(0)
        else:
            value = image
        inputs.append(value)
    options = d.DiffusionOptions(
        mode="edit", prompt="synthetic scene", backend="diffusers",
        controlnets=(ControlNetSelection("sd15-canny"),), reference_adapter="sd15-plus-face",
    )
    result, _ = d.render(options, source=inputs[0], control_images=[inputs[1]], reference_images=[inputs[2]])
    call, = pipeline.calls
    assert call["image"].getpixel((0, 0)) == (255, 0, 0)
    assert _images(call["control_image"])[0].getpixel((0, 0)) == (0, 128, 0)
    assert _images(call["ip_adapter_image"])[0].getpixel((0, 0)) == (128, 0, 128)
    assert result.size == (80, 96)
    if input_kind == "stream":
        assert all(not stream.closed for stream in inputs)
        for stream in inputs:
            stream.seek(0)
            with Image.open(stream) as reopened:
                assert reopened.size == (80, 96)


@pytest.mark.parametrize("problem", (
    "missing-control", "extra-control", "control-size", "wrong-family", "references-without-adapter",
    "adapter-without-references", "adapter-family", "native-controls", "native-references",
    "klein-generate-references", "unsupported-reference-model", "unsupported-control-model",
))
def test_invalid_conditioning_fails_before_loading(monkeypatch, problem):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid conditioning must be rejected before model acquisition/loading")
    monkeypatch.setattr(d, "_load_pipeline", unexpected)
    image = Image.new("RGB", (80, 96), "green")
    runtime = {}
    settings = {"prompt": "synthetic scene", "width": 80, "height": 96, "backend": "diffusers"}
    if problem in {"missing-control", "extra-control", "control-size", "wrong-family", "native-controls"}:
        settings["controlnets"] = (ControlNetSelection("sdxl-canny" if problem == "wrong-family" else "sd15-canny"),)
        runtime["control_images"] = [] if problem == "missing-control" else [image, image] if problem == "extra-control" else [Image.new("RGB", (96, 80))] if problem == "control-size" else [image]
        if problem == "native-controls":
            settings["backend"] = "sd.cpp"
    elif problem == "unsupported-control-model":
        settings.update(model=flux.KLEIN_4B, controlnets=(ControlNetSelection("sd15-canny"),))
        runtime["control_images"] = [image]
    else:
        runtime["reference_images"] = [image]
        if problem == "adapter-without-references":
            settings["reference_adapter"] = "sd15-plus-face"
            runtime["reference_images"] = []
        elif problem == "adapter-family":
            settings["reference_adapter"] = "sdxl-plus-face"
        elif problem == "native-references":
            settings.update(reference_adapter="sd15-plus-face", backend="sd.cpp")
        elif problem == "klein-generate-references":
            settings["model"] = flux.KLEIN_4B
        elif problem == "unsupported-reference-model":
            settings["model"] = flux.SCHNELL_MODEL
    with pytest.raises(UpscaleError):
        d.render(d.DiffusionOptions(**settings), **runtime)


@pytest.mark.parametrize("role", ("control", "reference"))
@pytest.mark.parametrize("destination", ("output", "report"))
@pytest.mark.parametrize("alias", ("same-path", "hardlink"))
def test_additional_input_files_cannot_be_overwritten_even_with_overwrite(
    tmp_path, pipeline, role, destination, alias,
):
    output = tmp_path / "result.png"
    protected = output if destination == "output" else output.with_suffix(".png.json")
    source = protected if alias == "same-path" else tmp_path / "private-input.png"
    Image.new("RGB", (80, 96), "green").save(source, format="PNG")
    if alias == "hardlink":
        try:
            os.link(source, protected)
        except OSError as exc:
            pytest.skip(f"Hardlinks unavailable: {exc}")
    original = source.read_bytes()
    settings = {"prompt": "synthetic scene", "width": 80, "height": 96, "backend": "diffusers"}
    if role == "control":
        settings["controlnets"] = (ControlNetSelection("sd15-canny"),)
        runtime = {"control_images": [source]}
    else:
        settings["reference_adapter"] = "sd15-plus-face"
        runtime = {"reference_images": [source]}
    with pytest.raises(UpscaleError, match="[Ii]nput|[Pp]ath"):
        d.run_diffusion(d.DiffusionOptions(**settings), output, overwrite=True, **runtime)
    assert not pipeline.calls
    assert source.read_bytes() == original


@pytest.mark.parametrize("role", ("control", "reference"))
def test_changed_conditioning_file_prevents_publication(tmp_path, pipeline, role):
    private = tmp_path / "private-input.png"
    Image.new("RGB", (80, 96), "green").save(private)
    output = tmp_path / "result.png"
    settings = {"prompt": "synthetic scene", "width": 80, "height": 96, "backend": "diffusers"}
    if role == "control":
        settings["controlnets"] = (ControlNetSelection("sd15-canny"),)
        runtime = {"control_images": [private]}
    else:
        settings["reference_adapter"] = "sd15-plus-face"
        runtime = {"reference_images": [private]}
    pipeline.before_result = lambda: Image.new("RGB", (80, 96), "purple").save(private)
    with pytest.raises(UpscaleError, match="changed"):
        d.run_diffusion(d.DiffusionOptions(**settings), output, **runtime)
    assert len(pipeline.calls) == 1
    assert not output.exists()
    assert not output.with_suffix(".png.json").exists()
    assert not list(tmp_path.glob(".rastermoves-*.png"))


def test_cancellation_during_conditioned_sampling_does_not_publish(tmp_path, pipeline):
    options = d.DiffusionOptions(
        prompt="synthetic scene", width=80, height=96, backend="diffusers",
        controlnets=(ControlNetSelection("sd15-canny"),),
        reference_adapter="sd15-plus-face",
    )
    output = tmp_path / "result.png"
    with pytest.raises(DownloadCancelled):
        d.run_diffusion(
            options, output, control_images=[Image.new("RGB", (80, 96), "green")],
            reference_images=[Image.new("RGB", (60, 60), "purple")],
            cancelled=lambda: bool(pipeline.calls),
        )
    assert not output.exists()
    assert not output.with_suffix(".png.json").exists()


def test_canny_uses_resized_region_before_alignment_padding(pipeline):
    cv2 = pytest.importorskip("cv2")
    control = Image.new("RGB", (101, 73))
    ImageDraw.Draw(control).rectangle((20, 10, 70, 60), fill="white")
    options = d.DiffusionOptions(
        mode="edit", prompt="synthetic scene", backend="diffusers", working_edge=80,
        controlnets=(ControlNetSelection("sd15-canny", preprocessor="canny", canny_low=100, canny_high=200),),
    )
    d.render(options, source=control, control_images=[control])
    call, = pipeline.calls
    actual, = _images(call["control_image"])
    assert actual.size == (80, 64)
    # Original 101x73 -> 80x58 before padding. The last six rows extend the last edge-map row.
    prepared = control.resize((80, 58), Image.Resampling.LANCZOS)
    gray = cv2.cvtColor(np.asarray(prepared), cv2.COLOR_RGB2GRAY)
    expected = cv2.Canny(gray, 100, 200)
    actual_gray = np.asarray(actual.convert("L"))
    assert np.array_equal(actual_gray[:58], expected)
    assert np.array_equal(actual_gray[58:], np.repeat(expected[-1:], 6, axis=0))


@pytest.mark.parametrize("family,pipeline_prefix", (
    ("sd15", "StableDiffusionControlNet"), ("sdxl", "StableDiffusionXLControlNet"),
))
@pytest.mark.parametrize("mode,pipeline_suffix", (
    ("generate", "Pipeline"), ("edit", "Img2ImgPipeline"), ("repaint", "InpaintPipeline"),
))
@pytest.mark.parametrize("device", ("cpu", "cuda:0"))
def test_loader_constructs_real_controlnet_class_and_attaches_identity_adapter(
    monkeypatch, tmp_path, family, pipeline_prefix, mode, pipeline_suffix, device,
):
    """Exercise the real loader dispatch, independently from report names."""
    expected_name = pipeline_prefix + pipeline_suffix
    calls = []
    controlnet = object()
    options = d.DiffusionOptions(
        mode=mode, model=family, prompt="synthetic scene", backend="diffusers", device=device,
        controlnets=(ControlNetSelection(f"{family}-canny"),),
        reference_adapter=f"{family}-plus-face", reference_scale=0.72,
    )

    class Pipeline:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls.append(("pipeline", cls.__name__, path, kwargs))
            return cls()

        def enable_vae_tiling(self):
            calls.append(("vae-tiling",))

        def to(self, device):
            calls.append(("device", device))

        def enable_sequential_cpu_offload(self, *, gpu_id):
            calls.append(("sequential-offload", gpu_id))

        def enable_model_cpu_offload(self, *, gpu_id):
            calls.append(("model-offload", gpu_id))

        def set_progress_bar_config(self, **kwargs):
            pass

    # Deliberately expose only the correct conditional class: the unconditioned
    # loader cannot succeed by reporting a new name after constructing the old one.
    pipeline_class = type(expected_name, (Pipeline,), {})
    torch = SimpleNamespace(float32="float32")
    diffusers = SimpleNamespace(**{expected_name: pipeline_class})
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    monkeypatch.setattr(d, "prepare_loras", lambda *a, **kw: ())
    monkeypatch.setattr(d, "select_device", lambda *a, **kw: (device, "fp32"))

    def base_download(selected, **runtime):
        assert selected is options
        calls.append(("base", d.model_component(selected), runtime))
        return tmp_path / "base", {"base": "synthetic"}

    def load_controls(selected, **runtime):
        assert selected is options
        assert runtime["torch"] is torch and runtime["diffusers"] is diffusers
        assert runtime["dtype"] == "float32"
        calls.append(("controls", runtime))
        return controlnet, [{"model": f"{family}-canny"}]

    def load_references(pipe, selected, **runtime):
        assert isinstance(pipe, pipeline_class)
        assert selected.reference_scale == 0.72
        calls.append(("references", runtime))
        return {"model": f"{family}-plus-face"}

    monkeypatch.setattr(d, "download_pipeline", base_download)
    monkeypatch.setattr(d, "load_controlnets", load_controls)
    monkeypatch.setattr(d, "load_reference_adapter", load_references)
    _, loaded, actual_device, precision, inventory = d._load_pipeline(
        options, cache_dir=tmp_path / "cache", offline=True, strict_checksums=True,
        progress=None, cancelled=None,
    )
    assert type(loaded) is pipeline_class
    assert (actual_device, precision) == (device, "fp32")
    if device.startswith("cuda"):
        assert ("sequential-offload", 0) in calls
        assert not any(call[0] in {"device", "model-offload"} for call in calls)
        assert inventory["offload"] == "sequential"
    else:
        assert ("device", "cpu") in calls
        assert not any(call[0].endswith("-offload") for call in calls)
        assert inventory["offload"] == "none"
    pipeline_call, = [call for call in calls if call[0] == "pipeline"]
    assert pipeline_call[1:3] == (expected_name, str(tmp_path / "base"))
    assert pipeline_call[3]["controlnet"] is controlnet
    assert pipeline_call[3]["local_files_only"] is True
    assert pipeline_call[3]["use_safetensors"] is True
    assert inventory["controlnets"] == [{"model": f"{family}-canny"}]
    assert inventory["reference_adapter"] == {"model": f"{family}-plus-face"}
    base_call, = [call for call in calls if call[0] == "base"]
    assert base_call[1] == (d.INPAINT[family] if mode == "repaint" else d.BUILTINS[f"{family}-tile"].base)
    for call in calls:
        if call[0] in {"controls", "references"}:
            assert call[1]["offline"] is True
            assert call[1]["strict_checksums"] is True
            assert call[1]["cache_dir"] == tmp_path / "cache"


def test_integer_control_strength_and_timing_are_normalized_for_diffusers(pipeline):
    options = d.DiffusionOptions(
        prompt="synthetic", width=64, height=64, backend="diffusers",
        controlnets=(ControlNetSelection("sd15-canny", scale=1, start=0, end=1),),
    )
    d.render(options, control_images=[Image.new("RGB", (64, 64))])
    call, = pipeline.calls
    for name in ("controlnet_conditioning_scale", "control_guidance_start", "control_guidance_end"):
        assert type(call[name]) is float


@pytest.mark.parametrize("role", ("control", "reference"))
@pytest.mark.parametrize("destination", ("output", "report", "lock"))
@pytest.mark.parametrize("form", ("stream", "pil-from-stream"))
def test_named_file_backed_conditioning_is_protected(
    tmp_path, pipeline, role, destination, form,
):
    output = tmp_path / "result.png"
    protected = {"output": output, "report": output.with_suffix(".png.json"),
                 "lock": output.with_suffix(".png.lock")}[destination]
    Image.new("RGB", (64, 64), "purple").save(protected, format="PNG")
    original = protected.read_bytes()
    settings = {"prompt": "synthetic", "width": 64, "height": 64, "backend": "diffusers"}
    if role == "control":
        settings["controlnets"] = (ControlNetSelection("sd15-canny"),)
    else:
        settings["reference_adapter"] = "sd15-plus-face"
    with protected.open("rb") as stream:
        image = Image.open(stream) if form == "pil-from-stream" else None
        try:
            value = image if image is not None else stream
            runtime = {"control_images" if role == "control" else "reference_images": [value]}
            with pytest.raises(UpscaleError, match="must not be an input"):
                d.run_diffusion(d.DiffusionOptions(**settings), output, overwrite=True, **runtime)
        finally:
            if image is not None:
                image.close()
    assert not pipeline.calls
    assert protected.read_bytes() == original


@pytest.mark.parametrize("form", ("stream", "pil-from-stream"))
def test_unnamed_file_backed_reference_requires_path_for_publication(tmp_path, pipeline, form):
    source = tmp_path / "reference.png"
    Image.new("RGB", (64, 64), "purple").save(source)
    output = tmp_path / "result.png"
    options = d.DiffusionOptions(
        prompt="synthetic", width=64, height=64, backend="diffusers", reference_adapter="sd15-plus-face",
    )
    with source.open("rb") as original, os.fdopen(os.dup(original.fileno()), "rb") as unnamed:
        image = Image.open(unnamed) if form == "pil-from-stream" else None
        try:
            value = image if image is not None else unnamed
            with pytest.raises(UpscaleError, match="Cannot protect an unnamed file-backed image"):
                d.run_diffusion(options, output, reference_images=[value])
            assert not pipeline.calls
            # The in-memory API can still consume the same borrowed object.
            result, _ = d.render(options, reference_images=[value])
            assert result.size == (64, 64)
        finally:
            if image is not None:
                image.close()
    assert not output.exists()
    assert not output.with_suffix(".png.json").exists()
