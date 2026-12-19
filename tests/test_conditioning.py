"""Conditioning contracts with synthetic configuration and mocked model loaders."""
import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from rastermoves import conditioning as c
from rastermoves.errors import DownloadCancelled, UpscaleError


def options(**kwargs):
    return SimpleNamespace(**{"model": "sd15", "backend": "auto", "device": "cpu", "controlnets": (),
                              "reference_adapter": None, "reference_scale": 0.6, **kwargs})


def control_config(family="sd15"):
    return {"_class_name": "ControlNetModel", "in_channels": 4, "conditioning_channels": 3,
            "cross_attention_dim": 768 if family == "sd15" else 2048}


def encoder_config():
    return {"architectures": ["CLIPVisionModelWithProjection"], "model_type": "clip_vision_model",
            "hidden_size": 1280, "projection_dim": 1024, "image_size": 224, "num_channels": 3}


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    calls = []
    state = SimpleNamespace(calls=calls, config_override=None, missing=False, split_snapshot=False)

    def download(repo, name, *, revision, cache_dir, local_files_only, tqdm_class=None):
        calls.append((repo, name, {"revision": revision, "cache_dir": cache_dir,
                                  "local_files_only": local_files_only}))
        if state.missing:
            raise FileNotFoundError("synthetic missing cache")
        snapshot = tmp_path / repo.replace("/", "__") / revision
        if state.split_snapshot and len(calls) > 1:
            snapshot = snapshot / "different"
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith("config.json"):
            config = (state.config_override if state.config_override is not None
                      else encoder_config() if repo == "h94/IP-Adapter"
                      else control_config("sdxl" if "sdxl" in repo else "sd15"))
            path.write_text(json.dumps(config))
        else:
            path.write_bytes(b"synthetic weights, no private media")
        return str(path)

    def verified(path, component, filename, *, progress=None):
        if progress:
            progress(1, 1)
        return {"filename": filename, "sha256": "0" * 64, "size": path.stat().st_size,
                "content_address_verified": True}

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        hf_hub_download=download, try_to_load_from_cache=lambda *a, **k: None))
    monkeypatch.setattr(c, "_verify_hub_file", verified)
    return state


@pytest.fixture
def fake_runtime():
    events = []

    class Control:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            events.append(("control", path, kwargs))
            return SimpleNamespace(path=path, kwargs=kwargs)

        @classmethod
        def from_config(cls, config):
            events.append(("control-config", config))
            return cls()

        def load_state_dict(self, state, strict):
            events.append(("state", state, strict))

        def to(self, **kwargs):
            events.append(("to", kwargs))
            return self

        def eval(self):
            events.append(("eval",))
            return self

    return SimpleNamespace(events=events, torch=SimpleNamespace(float16="fp16", float32="fp32"),
                           diffusers=SimpleNamespace(ControlNetModel=Control))


def load(opts, tmp_path, fake_runtime, **kwargs):
    return c.load_controlnets(opts, cache_dir=tmp_path / "models", torch=fake_runtime.torch,
                             diffusers=fake_runtime.diffusers, dtype="fp16", **kwargs)


def test_catalogue_has_pinned_families_and_safe_weight_formats():
    assert len(c.CONTROLNETS) == 16
    assert {x.condition for x in c.CONTROLNETS.values()} >= {
        "canny", "depth", "openpose", "lineart", "softedge", "normal", "scribble", "segmentation",
        "mlsd", "tile", "lineart-anime"}
    for spec in (*c.CONTROLNETS.values(), *c.REFERENCE_ADAPTERS.values()):
        assert re.fullmatch(r"[0-9a-f]{40}", spec.revision)
        assert spec.homepage == f"https://huggingface.co/{spec.repo_id}"
        assert spec.family in {"sd15", "sdxl"}
    assert c.CONTROLNETS["sd15-tile"].format == "restricted-bin"
    assert all(x.weight_name.endswith(".safetensors") for x in c.REFERENCE_ADAPTERS.values())
    assert {x.image_encoder_folder for x in c.REFERENCE_ADAPTERS.values()} == {"models/image_encoder"}


@pytest.mark.parametrize("field,value", [("scale", float("nan")), ("scale", float("inf")),
                                       ("scale", True), ("scale", -1), ("scale", 2.1),
                                       ("start", -0.1), ("start", 1), ("end", 0), ("end", 1.1),
                                       ("start", "0"), ("canny_low", True), ("canny_high", 256),
                                       ("canny_low", 200)])
def test_invalid_control_parameters_fail_without_runtime(field, value):
    with pytest.raises(UpscaleError):
        replace(c.ControlNetSelection("sd15-canny"), **{field: value}).validate()


def test_family_and_preprocessor_compatibility():
    with pytest.raises(UpscaleError, match="requires sd15"):
        c.ControlNetSelection("sd15-depth").validate("sdxl")
    with pytest.raises(UpscaleError, match="Canny preprocessing requires"):
        c.ControlNetSelection("sd15-depth", preprocessor="canny").validate()
    c.ControlNetSelection("sdxl-scribble", preprocessor="canny").validate("sdxl")
    with pytest.raises(UpscaleError, match="listed"):
        c.ControlNetSelection("untrusted/custom-controlnet").validate()


@pytest.mark.parametrize("changes,match", [
    ({"model": "flux-dev"}, "SD1.5 or SDXL"),
    ({"backend": "sd.cpp"}, "require Diffusers"),
    ({"device": "vulkan"}, "require Diffusers"),
    ({"reference_adapter": "sdxl-plus-face"}, "does not match"),
    ({"reference_adapter": "custom"}, "listed reference"),
    ({"reference_scale": float("nan")}, "Reference scale"),
    ({"controlnets": ("sd15-depth",)}, "ordered sequence"),
])
def test_invalid_conditioning_combinations(changes, match):
    with pytest.raises(UpscaleError, match=match):
        c.validate_conditioning_options(options(controlnets=(c.ControlNetSelection("sd15-depth"),), **changes)
                                        if "controlnets" not in changes else options(**changes))


def test_unconditioned_other_models_remain_available():
    request = options(model="flux-dev")
    assert c.validate_conditioning_options(request) is request


@pytest.mark.parametrize("model", ["sd15", "sdxl", "flux-dev"])
def test_nondefault_reference_scale_requires_adapter(model):
    with pytest.raises(UpscaleError, match="requires a reference adapter"):
        c.validate_conditioning_options(options(model=model, reference_scale=0.8))


def test_prepared_semantic_map_keeps_colours():
    pixels = np.array([[[0, 42, 153], [150, 2, 13]], [[7, 9, 2], [254, 100, 0]]], dtype=np.uint8)
    image = Image.fromarray(pixels)
    result = c.preprocess_control(image, c.ControlNetSelection("sd15-segmentation"))
    assert result.mode == "RGB"
    assert result.tobytes() == image.tobytes()


def test_canny_is_explicit_and_passes_thresholds(monkeypatch):
    calls = []
    def gray(image, kind):
        assert kind == "RGB2GRAY"
        calls.append(image.shape)
        return image[:, :, 0]
    def edges(image, low, high):
        calls.append((low, high))
        return np.full(image.shape, 255, dtype=np.uint8)
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(COLOR_RGB2GRAY="RGB2GRAY", cvtColor=gray,
                                                          Canny=edges))
    result = c.preprocess_control(Image.new("RGB", (8, 5)),
                                  c.ControlNetSelection("sd15-canny", preprocessor="canny",
                                                        canny_low=20, canny_high=140))
    assert calls == [(5, 8, 3), (20, 140)]
    assert result.mode == "RGB" and result.getpixel((0, 0)) == (255, 255, 255)


def test_canny_missing_optional_dependency_has_setup_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    with pytest.raises(UpscaleError, match=r"rastermoves\[controlnet\]"):
        c.preprocess_control(Image.new("RGB", (8, 8)),
                             c.ControlNetSelection("sd15-canny", preprocessor="canny"))


def test_controlnet_load_is_local_safe_pinned_and_ordered(tmp_path, fake_hub, fake_runtime):
    request = options(controlnets=(c.ControlNetSelection("sd15-depth", scale=.5),
                                  c.ControlNetSelection("sd15-canny", start=.2, end=.8),
                                  c.ControlNetSelection("sd15-depth", scale=.7)))
    models, records = load(request, tmp_path, fake_runtime, offline=True, strict_checksums=True)
    assert len(models) == 3 and models[0] is models[2]
    assert [r["id"] for r in records] == [x.model for x in request.controlnets]
    assert [r["selection"]["scale"] for r in records] == [.5, 1., .7]
    assert len(fake_hub.calls) == 4  # same checkpoint is fetched/loaded only once
    for repo, filename, kwargs in fake_hub.calls:
        assert kwargs["local_files_only"] is True
        assert kwargs["revision"] in {c.CONTROLNETS[x.model].revision for x in request.controlnets}
        assert kwargs["cache_dir"] == str(tmp_path / "models" / "diffusion-hub")
        assert filename in {"config.json", "diffusion_pytorch_model.fp16.safetensors"}
    for event in fake_runtime.events:
        assert event[0] == "control"
        assert event[2] == {"torch_dtype": "fp16", "local_files_only": True,
                            "use_safetensors": True, "variant": "fp16"}


def test_sdxl_uses_published_nonvariant_weights(tmp_path, fake_hub, fake_runtime):
    model, records = load(options(model="sdxl", controlnets=(c.ControlNetSelection("sdxl-openpose"),)),
                          tmp_path, fake_runtime)
    assert model.path
    assert records[0]["variant"] is None
    assert fake_hub.calls[1][1] == "diffusion_pytorch_model.safetensors"
    assert "variant" not in fake_runtime.events[0][2]


@pytest.mark.parametrize("config", [control_config("sdxl"), {**control_config(), "_class_name": "EvilModel"},
                                    {**control_config(), "auto_map": {"custom": "remote.py"}}])
def test_control_architecture_rejected_before_weights(tmp_path, fake_hub, fake_runtime, config):
    fake_hub.config_override = config
    with pytest.raises(UpscaleError, match="architecture|custom code"):
        load(options(controlnets=(c.ControlNetSelection("sd15-canny"),)), tmp_path, fake_runtime)
    assert [x[1] for x in fake_hub.calls] == ["config.json"]
    assert not fake_runtime.events


def test_split_snapshot_rejected(tmp_path, fake_hub, fake_runtime):
    fake_hub.split_snapshot = True
    with pytest.raises(UpscaleError, match="different snapshots"):
        load(options(controlnets=(c.ControlNetSelection("sd15-depth"),)), tmp_path, fake_runtime)
    assert not fake_runtime.events


def test_strict_checksum_requires_verified_content(tmp_path, fake_hub, fake_runtime, monkeypatch):
    monkeypatch.setattr(c, "_verify_hub_file", lambda *a, **k: {"content_address_verified": False})
    with pytest.raises(UpscaleError, match="No verifiable content address"):
        load(options(controlnets=(c.ControlNetSelection("sd15-depth"),)), tmp_path, fake_runtime,
             strict_checksums=True)
    assert len(fake_hub.calls) == 1
    assert not fake_runtime.events


def test_missing_offline_files_never_request_online(tmp_path, fake_hub, fake_runtime):
    fake_hub.missing = True
    with pytest.raises(UpscaleError, match="offline cache"):
        load(options(controlnets=(c.ControlNetSelection("sd15-depth"),)), tmp_path, fake_runtime,
             offline=True)
    assert fake_hub.calls[0][2]["local_files_only"] is True
    assert not fake_runtime.events


def test_cancel_before_download_and_during_hash(tmp_path, fake_hub, fake_runtime, monkeypatch):
    request = options(controlnets=(c.ControlNetSelection("sd15-depth"),))
    with pytest.raises(DownloadCancelled):
        load(request, tmp_path, fake_runtime, cancelled=lambda: True)
    assert not fake_hub.calls

    cancelled = False
    def hash_file(*args, progress=None):
        nonlocal cancelled
        cancelled = True
        progress(1, 2)
        pytest.fail("hashing must stop immediately")
    monkeypatch.setattr(c, "_verify_hub_file", hash_file)
    with pytest.raises(DownloadCancelled):
        load(request, tmp_path, fake_runtime, cancelled=lambda: cancelled)
    assert len(fake_hub.calls) == 1 and not fake_runtime.events


def test_tile_uses_restricted_loader_without_pretrained_pickle(tmp_path, fake_hub, fake_runtime, monkeypatch):
    state = {"synthetic_weight": object()}
    loads = []
    def restricted(path, torch):
        loads.append(path.name)
        return state
    monkeypatch.setattr(c, "restricted_state_dict", restricted)
    model, records = load(options(controlnets=(c.ControlNetSelection("sd15-tile"),)),
                          tmp_path, fake_runtime)
    assert model is not None and records[0]["format"] == "restricted-bin"
    assert loads == ["diffusion_pytorch_model.bin"]
    assert [e[0] for e in fake_runtime.events] == ["control-config", "state", "to", "eval"]
    assert fake_runtime.events[1] == ("state", state, True)


def test_reference_adapter_uses_correct_encoder_and_registers_before_loading(tmp_path, fake_hub, monkeypatch):
    events = []
    encoder = object()
    def from_pretrained(path, **kwargs):
        events.append(("encoder", path, kwargs))
        return encoder
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        CLIPVisionModelWithProjection=SimpleNamespace(from_pretrained=from_pretrained)))
    pipe = SimpleNamespace(register_modules=lambda **kwargs: events.append(("register", kwargs)),
                           load_ip_adapter=lambda path, **kwargs: events.append(("adapter", path, kwargs)),
                           set_ip_adapter_scale=lambda scale: events.append(("scale", scale)))
    record = c.load_reference_adapter(pipe, options(model="sdxl", reference_adapter="sdxl-plus-face"),
                                      cache_dir=tmp_path / "models", offline=True, strict_checksums=True,
                                      dtype="fp16")
    assert record["image_encoder_folder"] == "models/image_encoder"
    assert record["role"] == "ip_adapter"
    assert [e[0] for e in events] == ["encoder", "register", "adapter", "scale"]
    assert Path(events[0][1]).parts[-2:] == ("models", "image_encoder")
    assert events[0][2] == {"torch_dtype": "fp16", "use_safetensors": True, "local_files_only": True}
    assert events[1][1]["image_encoder"] is encoder
    assert events[2][2] == {"subfolder": "sdxl_models", "image_encoder_folder": None,
                             "weight_name": "ip-adapter-plus-face_sdxl_vit-h.safetensors",
                             "local_files_only": True}
    assert {r[2]["revision"] for r in fake_hub.calls} == {c.REFERENCE_ADAPTERS["sdxl-plus-face"].revision}
    assert all(r[2]["local_files_only"] for r in fake_hub.calls)


def test_big_g_encoder_rejected_before_reference_weights(tmp_path, fake_hub):
    fake_hub.config_override = {**encoder_config(), "hidden_size": 1664}
    with pytest.raises(UpscaleError, match="ViT-H"):
        c.load_reference_adapter(None, options(reference_adapter="sd15-plus-face"),
                                 cache_dir=tmp_path / "models", dtype="fp16")
    assert len(fake_hub.calls) == 1
