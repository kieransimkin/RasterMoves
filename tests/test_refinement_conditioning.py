"""Source-aligned refinement conditioning without pretrained models or downloads."""
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from rastermoves import conditioning
from rastermoves.conditioning import ControlNetSelection
from rastermoves.errors import UpscaleError
from rastermoves.refinement import Refiner, RefineOptions
from rastermoves.refinement import api, diffusers_backend as db
from rastermoves.refinement.specs import BUILTINS
from rastermoves.refinement.tiles import tile_seed
from test_refinement_backend import adapter_env as adapter_env, make_bundle


@pytest.fixture
def fake(monkeypatch):
    state = SimpleNamespace(constructions=[], calls=[], closed=0, instances=[])

    class Backend:
        device, precision = "synthetic-cpu", "fp32"

        def __init__(self, spec, *, controlnets=(), **runtime):
            state.constructions.append(tuple(selection.model for selection in controlnets))
            state.instances.append(self)
            self.inventory = [{"role": "controlnet", "id": selection.model,
                               "selection": selection.to_dict(), "files": [{"sha256": "a" * 64}]}
                              for selection in controlnets]

        def predict(self, image, *, options, seed, next_seed=None, control_images=()):
            pixels = np.asarray(image).copy()
            state.calls.append(dict(image=pixels, controls=[np.asarray(guide).copy() for guide in control_images],
                                    options=options, seed=seed, next_seed=next_seed))
            return Image.fromarray(np.uint8(np.clip(pixels.astype(np.int16) + 20, 0, 255))), {
                "executed_denoising_steps": 1,
            }

        def close(self):
            state.closed += 1

    monkeypatch.setattr(db, "DiffusersTileBackend", Backend)
    return state


def options(*selections, **kwargs):
    return RefineOptions(controlnets=selections or (ControlNetSelection("sd15-tile"),),
                         tile=64, overlap=16, **kwargs)


def pattern(size):
    w, h = size
    y, x = np.mgrid[:h, :w]
    return Image.fromarray(np.uint8(np.stack((x % 180, y % 180, (x + y) % 180), axis=-1)))


def test_json_normalization_and_family_validation():
    authored = [{"model": "sd15-canny", "scale": .7, "end": .8, "preprocessor": "canny"}]
    value = RefineOptions(controlnets=authored).validate(BUILTINS["sd15-tile"])
    authored[0]["scale"] = .1
    assert isinstance(value.controlnets, tuple) and value.controlnets[0].scale == .7
    assert RefineOptions(controlnets=[]).controlnets == ()
    assert RefineOptions(**json.loads(json.dumps(value.to_dict()))) == value
    with pytest.raises(UpscaleError, match="requires sd15"):
        value.validate(BUILTINS["sdxl-tile"])


@pytest.mark.parametrize("selection", [None, "sd15-tile", {"model": "sd15-tile"}, [None],
                                        [{"model": "missing"}], [{"model": "sd15-tile", "unknown": 1}],
                                        [{"model": "sd15-tile", "scale": True}]])
def test_bad_selection_rejected(selection):
    with pytest.raises(UpscaleError):
        RefineOptions(controlnets=selection)


@pytest.mark.parametrize("size", [(91, 79), (51, 75), (37, 29)])
def test_guides_share_frozen_crops_edge_padding_and_fractional_seeds(fake, size):
    source = pattern(size)
    guide_a, guide_b = source.copy(), Image.fromarray(255 - np.asarray(source))
    originals = [np.asarray(guide).copy() for guide in (guide_a, guide_b)]
    opts = options(ControlNetSelection("sd15-canny"), ControlNetSelection("sd15-depth"), seed=7.25)
    with Refiner(options=opts) as refiner:
        output = refiner.refine_image(source, control_images=[guide_a, guide_b])
        assert output.size == size
        rows = refiner.last_report["metrics"]["tiles"]
        assert len(rows) == len(fake.calls)
        for row, call in zip(rows, fake.calls, strict=True):
            x, y, w, h = (row[key] for key in ("x", "y", "width", "height"))
            ph, pw = call["image"].shape[:2]
            for original, observed in zip(originals, call["controls"], strict=True):
                expected = np.pad(original[y:y + h, x:x + w], ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")
                np.testing.assert_array_equal(observed, expected)
            assert call["seed"] == tile_seed(7, x, y)
            assert call["next_seed"] == tile_seed(8, x, y)
            assert row["seed_mix"] == .25
        assert fake.constructions == [("sd15-canny", "sd15-depth")]
    for original, guide in zip(originals, (guide_a, guide_b), strict=True):
        np.testing.assert_array_equal(guide, original)


def test_canny_preprocessing_runs_once_on_whole_source_before_tiling(fake, monkeypatch):
    source = pattern((91, 79)).convert("RGBA")
    source.putalpha(127)
    calls = []

    def preprocess(image, selection):
        calls.append((image.size, image.mode, selection))
        return Image.fromarray(255 - np.asarray(image))

    monkeypatch.setattr(conditioning, "preprocess_control", preprocess)
    selection = ControlNetSelection("sd15-canny", preprocessor="canny", canny_low=20, canny_high=90)
    with Refiner(options=options(selection)) as refiner:
        out = refiner.refine_image(source)
        assert calls == [(source.size, "RGB", selection)]
        assert len(fake.calls) > 1
        assert out.getchannel("A").getextrema() == (127, 127)
        for row, call in zip(refiner.last_report["metrics"]["tiles"], fake.calls, strict=True):
            x, y, w, h = (row[k] for k in ("x", "y", "width", "height"))
            expected = 255 - np.asarray(source.convert("RGB"))[y:y + h, x:x + w]
            np.testing.assert_array_equal(call["controls"][0][:h, :w], expected)
        record = refiner.last_report["conditioning"]["controls"][0]
        assert record["source"] == "source-image"
        assert record["input_pixel_sha256"] != record["prepared_pixel_sha256"]


@pytest.mark.parametrize("model", ["sd15-canny", "sd15-depth", "sd15-openpose", "sd15-segmentation"])
def test_semantic_maps_are_not_invented_from_rgb(fake, model):
    with Refiner(options=options(ControlNetSelection(model))) as refiner:
        with pytest.raises(UpscaleError, match="requires a prepared control image"):
            refiner.refine_image(pattern((64, 64)))
    assert not fake.constructions


@pytest.mark.parametrize("guides", [None, Image.new("RGB", (64, 64)), ["map.png"],
                                    [Image.new("RGB", (65, 64))], [Image.new("RGBA", (64, 64))],
                                    [Image.new("I", (64, 64))], [Image.new("RGB", (64, 64))] * 2])
def test_invalid_guides_fail_before_loading(fake, guides):
    with Refiner(options=options()) as refiner, pytest.raises(UpscaleError):
        refiner.refine_image(pattern((64, 64)), control_images=guides)
    assert not fake.constructions


def test_explicit_guides_require_explicit_selections(fake):
    source = pattern((64, 64))
    with Refiner() as refiner, pytest.raises(UpscaleError, match="exactly one"):
        refiner.refine_image(source, control_images=[source])
    assert not fake.constructions


def test_exif_source_and_guide_keep_same_orientation_and_caller_ownership(fake):
    source = pattern((51, 75))
    source.getexif()[274] = 6
    guide = source.copy()
    guide.getexif()[274] = 6
    with Refiner(options=options()) as refiner:
        result = refiner.refine_image(source, control_images=[guide])
        assert result.size == (75, 51)
        for call in fake.calls:
            np.testing.assert_array_equal(call["image"], call["controls"][0])
    assert source.size == guide.size == (51, 75)
    assert source.getpixel((0, 0)) == guide.getpixel((0, 0))


@pytest.mark.parametrize("reason", ["strength", "blend", "white-mask", "transparent"])
def test_noop_controlled_refinement_keeps_model_lazy(fake, reason):
    source = pattern((79, 71)).convert("RGBA")
    source.putalpha(0 if reason == "transparent" else 180)
    kwargs = {reason: 0} if reason in {"strength", "blend"} else {}
    mask = Image.new("L", source.size, 255) if reason == "white-mask" else None
    with Refiner(options=options(**kwargs)) as refiner:
        np.testing.assert_array_equal(source, refiner.refine_image(source, protect_mask=mask))
        assert not refiner.last_report["generative"]
        assert refiner.last_report["components"] == []
    assert not fake.constructions


def test_protection_alpha_blend_and_colour_match_with_explicit_controls(fake):
    source = Image.new("RGBA", (79, 71), (40, 50, 60, 180))
    mask = Image.new("L", source.size)
    mask.paste(255, (0, 0, 25, 71))
    with Refiner(options=options(blend=.5, mask_feather=3)) as refiner:
        output = np.asarray(refiner.refine_image(source, protect_mask=mask))
        np.testing.assert_array_equal(output[:, :25], np.asarray(source)[:, :25])
        assert np.all(output[:, :, 3] == 180)
        assert np.all(output[:, 65:, :3] == (50, 60, 70))
        refiner.options = replace(refiner.options, color_match=True)
        np.testing.assert_array_equal(source, refiner.refine_image(source, protect_mask=mask))


def test_model_order_changes_reload_but_weights_timing_and_prompts_reuse(fake):
    source = pattern((64, 64))
    tile, canny = ControlNetSelection("sd15-tile"), ControlNetSelection("sd15-canny")
    with Refiner(options=options(tile)) as refiner:
        refiner.refine_image(source)
        refiner.options = replace(refiner.options, prompt="new", seed=4.5,
                                  controlnets=(replace(tile, scale=.4, start=.1, end=.8),))
        refiner.refine_image(source)
        assert len(fake.constructions) == 1
        assert refiner.last_report["components"][0]["selection"]["scale"] == .4
        for selections in ((canny,), (canny, tile), (tile, canny), ()):
            refiner.options = replace(refiner.options, controlnets=selections)
            refiner.refine_image(source, control_images=[source] * len(selections))
        assert fake.constructions == [("sd15-tile",), ("sd15-canny",),
                                      ("sd15-canny", "sd15-tile"), ("sd15-tile", "sd15-canny"), ()]
    assert fake.closed == 5


def test_reports_are_snapshots_of_selected_models_settings_and_pixels(fake):
    source = pattern((64, 64))
    selection = ControlNetSelection("sd15-canny", scale=.7)
    with Refiner(options=options(selection)) as refiner:
        refiner.refine_image(source, control_images=[source])
        report = refiner.last_report
        record = report["conditioning"]["controls"][0]
        assert record["model"]["revision"] == conditioning.CONTROLNETS[selection.model].revision
        assert record["input_pixel_sha256"] == record["prepared_pixel_sha256"] == api._image_digest(source)
        assert record["selection"] == selection.to_dict()
        assert report["config"]["spec"]["components"][1]["id"] == "sd15-canny"
        serialized = json.dumps(report, sort_keys=True)
        fake.instances[0].inventory[0]["files"][0]["sha256"] = "b" * 64
        refiner.options = replace(refiner.options, controlnets=(replace(selection, scale=.2),))
        source.putpixel((0, 0), (99, 98, 97))
        refiner.refine_image(source, control_images=[source])
        assert json.dumps(report, sort_keys=True) == serialized
        current = refiner.last_report["conditioning"]["controls"][0]
        assert current["input_pixel_sha256"] != record["input_pixel_sha256"]
        assert current["selection"]["scale"] == .2


def test_external_plugin_keeps_old_contract_and_rejects_new_features(monkeypatch):
    calls = []

    class Plugin:
        def __init__(self, spec, **runtime):
            assert "controlnets" not in runtime

        def predict(self, image, *, options, seed):
            calls.append(seed)
            return image.copy(), {"executed_denoising_steps": 1}

        def close(self):
            pass

    monkeypatch.setattr(api, "get_spec", lambda *a, **kw: (BUILTINS["sd15-tile"], Plugin))
    with Refiner() as refiner:
        refiner.refine_image(pattern((64, 64)))
        assert calls
        refiner.options = options()
        with pytest.raises(UpscaleError, match="built-in Refiner"):
            refiner.refine_image(pattern((64, 64)))
    with pytest.raises(UpscaleError, match="built-in Refiner"):
        Refiner(options=options())


def test_base_only_bundle_does_not_fetch_unused_tile(tmp_path, monkeypatch):
    spec, roots = make_bundle(tmp_path, "sdxl")
    calls = []

    def download(repo, filename, *, revision, cache_dir, local_files_only):
        assert repo == spec.base.repo_id
        assert revision == spec.base.revision and local_files_only
        calls.append(filename)
        path = roots["base"] / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(b"synthetic component")
        return str(path)

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    bundle, inventory = db.download_bundle(spec, offline=True, cache_dir=tmp_path / "cache",
                                           include_controlnet=False)
    assert bundle == {"base": roots["base"]}
    assert [record["role"] for record in inventory] == ["base"]
    assert "config.json" not in calls


@pytest.mark.parametrize("multiple", [False, True])
def test_backend_uses_pinned_selected_loader_and_float_schedules(adapter_env, monkeypatch, multiple):
    spec, state = adapter_env
    selections = (ControlNetSelection("sdxl-canny", scale=1, end=.8),)
    if multiple:
        selections += (ControlNetSelection("sdxl-tile", scale=.4, start=.2),)
    native_download = db.download_bundle
    downloads, loads = [], []
    selected = [object(), object()] if multiple else object()

    def download(*args, **kwargs):
        downloads.append(kwargs)
        return native_download(*args, **kwargs)

    def load(options, **kwargs):
        loads.append((options, kwargs))
        return selected, [{"role": "controlnet", "id": selection.model} for selection in selections]

    monkeypatch.setattr(db, "download_bundle", download)
    monkeypatch.setattr(conditioning, "load_controlnets", load)
    backend = db.DiffusersTileBackend(spec, device="cpu", controlnets=selections)
    source = pattern((64, 64))
    guides = tuple(source.copy() for _ in selections)
    try:
        backend.predict(source, options=RefineOptions(controlnets=selections, control_scale=1.8),
                        seed=12, control_images=guides)
        assert downloads[0]["include_controlnet"] is False
        assert loads[0][0].model == "sdxl" and loads[0][0].controlnets == selections
        assert next(record for record in state["construct"] if record[0] == "base")[2]["controlnet"] is selected
        assert not [record for record in state["construct"] if record[0] == "control"]
        call = state["calls"][0]
        assert call["image"] is source
        assert call["control_image"] == (list(guides) if multiple else guides[0])
        scales = call["controlnet_conditioning_scale"] if multiple else [call["controlnet_conditioning_scale"]]
        assert scales == ([1., .4] if multiple else [1.])
        assert all(type(value) is float for value in scales)
        assert call["control_guidance_end"] == ([.8, 1.] if multiple else .8)
    finally:
        backend.close()
