"""Small-video recipe regression tests. No pretrained downloads."""
from pathlib import Path
import argparse
import json

from PIL import Image
import pytest

from rastermoves import video_generation as vg
from rastermoves.errors import UpscaleError, DownloadCancelled


def test_model_defaults_and_routes():
    fast = vg.VideoGenerationOptions(prompt="A kite in the wind").validate()
    assert (fast.steps, fast.guidance, fast.frames, fast.fps, fast.effective_offload) == (4, 1, 16, 8, "model")
    for name, stride in (("wan21-1.3b", 4), ("ltx-2b-095", 8)):
        opts = vg.VideoGenerationOptions(model=name, prompt="Clouds drifting").validate()
        assert opts.effective_offload == "group"
        assert (opts.frames - 1) % stride == 0
        assert opts.width * opts.height <= 832 * 480
    vg.VideoGenerationOptions(model="ltx-2b-095", prompt="Move").validate(Path("source.png"))


@pytest.mark.parametrize("model,changes,source", [
    ("wan21-1.3b", {"frames": 26}, None),
    ("wan21-1.3b", {"height": 289}, None),
    ("wan21-1.3b", {"width": 1280, "height": 720}, None),
    ("wan21-1.3b", {}, Path("image.png")),
    ("ltx-2b-095", {"frames": 29}, None),
    ("ltx-2b-095", {"device": "cpu"}, None),
    (vg.LIGHTNING, {"steps": 8}, None),
    (vg.LIGHTNING, {"guidance": 2}, None),
    (vg.LIGHTNING, {"negative_prompt": "blur"}, None),
    (vg.LIGHTNING, {"frames": 17}, None),
    (vg.LIGHTNING, {"offload": "group"}, None),
    ("ltx-2b-095", {"guidance": float("nan")}, None),
])
def test_invalid_requests_rejected_before_model_load(model, changes, source):
    with pytest.raises(UpscaleError):
        vg.VideoGenerationOptions(model=model, prompt="Motion", **changes).validate(source)


@pytest.mark.parametrize("model,expected", [
    ("svd", []),
    ("svd-xt", []),
    ("i2vgen-xl", ["tiling", "slicing"]),
])
def test_video_decoder_only_enables_supported_memory_options(model, expected):
    from types import SimpleNamespace

    calls = []
    vae = SimpleNamespace(enable_tiling=lambda: calls.append("tiling"),
                          enable_slicing=lambda: calls.append("slicing"))
    vg._configure_video_decoder(SimpleNamespace(vae=vae), vg.VIDEO_MODELS[model])
    assert calls == expected


@pytest.mark.parametrize("name", ["wan21-1.3b", "ltx-2b-095", "cogvideox-2b"])
def test_snapshot_index_allowlist(tmp_path, name):
    record = {"_class_name": vg.VIDEO_MODELS[name].pipeline, **vg._expected_index(name)}
    index = tmp_path / "model_index.json"
    index.write_text(json.dumps(record))
    vg._validate_index(name, tmp_path)
    record["transformer"] = ["evil", "CustomCode"]
    index.write_text(json.dumps(record))
    with pytest.raises(UpscaleError):
        vg._validate_index(name, tmp_path)


@pytest.mark.parametrize("steps", [2, 4, 8])
def test_lightning_checkpoint_pins_are_independent(tmp_path, steps):
    model = f"animatediff-lightning-{steps}step"
    options = vg.VideoGenerationOptions(model=model, prompt="Flying paper kite").validate()
    assert options.steps == steps
    filename = f"animatediff_lightning_{steps}step_diffusers.safetensors"
    pin = tmp_path / "native-manifests" / f"{model}.json"
    pin.parent.mkdir()
    record = {"repo": options.spec.repo, "filename": filename, "revision": "1" * 40,
              "sha256": "2" * 64, "size": 20}
    pin.write_text(json.dumps(record))
    assert vg._motion_manifest(tmp_path, True, lambda: None, model) == record
    pin.write_text(json.dumps({**record, "filename": "other.safetensors"}))
    with pytest.raises(UpscaleError, match="Invalid pinned motion"):
        vg._motion_manifest(tmp_path, True, lambda: None, model)
    with pytest.raises(UpscaleError, match=f"requires {steps} steps"):
        vg.VideoGenerationOptions(model=model, prompt="Kite", steps=steps + 1).validate()


@pytest.mark.parametrize("model", ["animatediff-lightning-2step", "animatediff-lightning-8step", "cogvideox-2b"])
def test_generation_only_models_reject_training_and_conditioning(model):
    from rastermoves.training import TRAINABLE
    from rastermoves.video_training import select_video_datasets

    assert model not in TRAINABLE
    with pytest.raises(UpscaleError, match="does not support dataset adapters"):
        select_video_datasets([("portraits", 0.8)], model, train_missing=True)
    options = vg.VideoGenerationOptions(model=model, prompt="Kite")
    with pytest.raises(UpscaleError, match="text-to-video only"):
        options.validate(Path("input.png"))
    kwargs = vg._inference_kwargs(options.validate(), None, object(), None)
    assert kwargs["num_inference_steps"] == options.spec.steps
    if model == "cogvideox-2b":
        assert not {"frame_rate", "decode_timestep", "decode_chunk_size"} & kwargs.keys()
    else:
        assert kwargs["guidance_scale"] == 1 and kwargs["decode_chunk_size"] == 2


def test_inference_kwargs_match_architecture():
    image, generator, callback = object(), object(), object()
    ltx = vg.VideoGenerationOptions(model="ltx-2b-095", prompt="Wind", fps=24)
    kwargs = vg._inference_kwargs(ltx, image, generator, callback)
    assert kwargs["image"] is image and kwargs["frame_rate"] == 24
    assert kwargs["decode_timestep"] == 0.05
    assert kwargs["callback_on_step_end_tensor_inputs"] == []
    wan = vg.VideoGenerationOptions(model="wan21-1.3b", prompt="Rain", negative_prompt="blur")
    kwargs = vg._inference_kwargs(wan, None, generator, callback)
    assert kwargs["negative_prompt"] == "blur" and "image" not in kwargs and "frame_rate" not in kwargs
    fast = vg._inference_kwargs(vg.VideoGenerationOptions(prompt="Sky"), None, generator, callback)
    assert fast["num_inference_steps"] == 4 and fast["decode_chunk_size"] == 2
    assert "negative_prompt" not in fast


def test_cli_arguments_and_model_list(capsys, monkeypatch):
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir")
    vg.add_arguments(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(["video-models"])
    assert vg.run_command(args) == 0
    assert {item["id"] for item in json.loads(capsys.readouterr().out)} == set(vg.TEXT_VIDEO_MODELS)
    called = {}
    def run(options, output, **kwargs):
        called.update(options=options, output=output, **kwargs)
        return output
    monkeypatch.setattr(vg, "generate_video", run)
    args = parser.parse_args(["--cache-dir", "models", "generate-video", "-m", "ltx-2b-095",
                              "--image", "in.png", "--prompt", "Motion", "-o", "out.mp4", "--offline"])
    assert vg.run_command(args) == 0
    assert called["options"].model == "ltx-2b-095" and called["source"] == Path("in.png")
    assert called["offline"] and called["cache_dir"] == "models"


def test_frame_encoding_and_moves(tmp_path, monkeypatch):
    av = pytest.importorskip("av")
    frames = [Image.new("RGB", (128, 128), (i * 20, 60, 100)) for i in range(9)]
    opts = vg.VideoGenerationOptions(prompt="Fixture", width=128, height=128, frames=9).validate()
    emitted = []
    monkeypatch.setattr(vg, "publish_bitmap", lambda bitmap, stage, **fields: emitted.append((bitmap.size, stage, fields)))
    output = tmp_path / "clip.mp4"
    vg._encode_frames(frames, output, opts, None, lambda: None)
    with av.open(str(output)) as reader:
        stream = reader.streams.video[0]
        assert stream.average_rate == opts.fps and stream.width == stream.height == 128
        assert len(list(reader.decode(stream))) == 9
    assert [x[2]["frame_index"] for x in emitted] == list(range(9))
    assert all(x[1] == "video-generation-frame" for x in emitted)


def test_encoder_rejects_wrong_count(tmp_path, monkeypatch):
    from rastermoves import video
    monkeypatch.setattr(video, "_av", lambda: object())
    opts = vg.VideoGenerationOptions(prompt="Fixture", frames=9).validate()
    with pytest.raises(UpscaleError, match="expected 9"):
        vg._encode_frames([], tmp_path / "bad.mp4", opts, None, lambda: None)


def test_job_guards_and_cancellation(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from rastermoves import video, moves
    import sys
    from types import SimpleNamespace
    monkeypatch.setattr(moves, "ensure_service", lambda: None)
    monkeypatch.setattr(video, "_av", lambda: object())
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace())
    monkeypatch.setattr(vg, "_load_pipeline", lambda *a: pytest.fail("Model load should not run"))
    options = vg.VideoGenerationOptions(prompt="Motion")
    output = tmp_path / "existing.mp4"
    output.write_bytes(b"preserve")
    with pytest.raises(UpscaleError, match="already exists"):
        vg.generate_video(options, output, cache_dir=tmp_path / "models")
    assert output.read_bytes() == b"preserve"
    cancelled = tmp_path / "cancel.mp4"
    with pytest.raises(DownloadCancelled):
        vg.generate_video(options, cancelled, cache_dir=tmp_path / "models", cancelled=lambda: True)
    assert not cancelled.exists() and not cancelled.with_suffix(".mp4.json").exists()


@pytest.mark.parametrize(("model", "conditioned", "generator_device"), [
    (vg.DEFAULT_VIDEO_MODEL, False, "cpu"),
    ("ltx-2b-095", False, "cpu"),
    ("ltx-2b-095", True, "cuda:1"),
])
def test_full_job_with_fake_pipeline(tmp_path, monkeypatch, model, conditioned, generator_device):
    torch = pytest.importorskip("torch")
    from rastermoves import video, moves
    import sys
    from types import SimpleNamespace
    monkeypatch.setattr(moves, "ensure_service", lambda: None)
    monkeypatch.setattr(video, "_av", lambda: object())
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace())
    options = vg.VideoGenerationOptions(model=model, prompt="Synthetic", width=128, height=128,
                                        frames=9, steps=4, seed=123)
    source = tmp_path / "conditioning.png" if conditioned else None
    if source is not None:
        Image.new("RGB", (128, 128)).save(source)
    cpu_generator = torch.Generator

    def create_generator(*, device):
        assert device == generator_device
        return cpu_generator(device="cpu")

    monkeypatch.setattr(torch, "Generator", create_generator)
    class Pipe:
        def __call__(self, **kwargs):
            assert kwargs["generator"].initial_seed() == 123
            assert kwargs["num_frames"] == 9
            assert ("image" in kwargs) == conditioned
            for step in range(4):
                assert kwargs["callback_on_step_end"](self, step, None, {}) == {}
            return SimpleNamespace(frames=[[Image.new("RGB", (128, 128)) for _ in range(9)]])
    monkeypatch.setattr(vg, "_load_pipeline", lambda *a: (Pipe(), {"revision": "fixture"}, "cuda:1", "torch.float16"))
    def encoder(frames, stage, opts, progress, cancel):
        assert len(frames) == opts.frames
        cancel()
        stage.write_bytes(b"fixture-not-a-real-video")
    monkeypatch.setattr(vg, "_encode_frames", encoder)
    progress = []
    output = tmp_path / "result.mp4"
    assert vg.generate_video(options, output, source=source, cache_dir=tmp_path / "models",
                             progress=lambda p, m: progress.append((p, m))) == output
    report = json.loads(output.with_suffix(".mp4.json").read_text())
    assert report["options"]["seed"] == 123 and report["model_inventory"]["revision"] == "fixture"
    assert report["duration_seconds"] == 9 / options.fps
    assert any("Denoising step 4/4" in m for _, m in progress)


@pytest.mark.parametrize("model", ["svd", "svd-xt", "i2vgen-xl"])
def test_image_only_recipes_require_image_and_pin_fp16(model, tmp_path):
    from rastermoves.special_diffusion import _validate_manifest

    prompt = "Move" if model == "i2vgen-xl" else ""
    options = vg.VideoGenerationOptions(model=model, prompt=prompt)
    with pytest.raises(UpscaleError, match="requires an input image"):
        options.validate()
    source = tmp_path / "source.png"
    options.validate(source)
    args = vg._inference_kwargs(options, source, object(), None)
    assert args["image"] == source
    if model == "i2vgen-xl":
        assert args["target_fps"] == options.fps and args["prompt"] == "Move"
        assert "callback_on_step_end" not in args
    else:
        assert args["fps"] == options.fps and args["max_guidance_scale"] == options.guidance
        assert "prompt" not in args and "guidance_scale" not in args
        with pytest.raises(UpscaleError, match="without text prompts"):
            vg.VideoGenerationOptions(model=model, prompt="Move").validate(source)
    spec = options.spec
    record = {"repo": spec.repo, "revision": spec.snapshot_revision,
              "files": [{"filename": name, "sha256": "b" * 64} for name in spec.snapshot_files]}
    _validate_manifest(spec, record)
    record["files"].pop()
    with pytest.raises(UpscaleError, match="Incomplete"):
        _validate_manifest(spec, record)


def test_dedicated_image_to_video_cli(tmp_path, capsys, monkeypatch):
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir")
    vg.add_arguments(parser.add_subparsers(dest="command", required=True))
    assert vg.run_command(parser.parse_args(["image-to-video-models"])) == 0
    models = json.loads(capsys.readouterr().out)
    assert {item["id"] for item in models} == set(vg.IMAGE_VIDEO_MODELS)
    assert next(item for item in models if item["id"] == "svd")["accepts_prompt"] is False
    with pytest.raises(SystemExit):
        parser.parse_args(["image-to-video", "-o", "out.mp4"])
    source = tmp_path / "source.png"
    Image.new("RGB", (128, 128)).save(source)
    output = tmp_path / "out.mp4"
    call = {}
    def run(options, destination, **kwargs):
        call.update(options=options, destination=destination, **kwargs)
        return destination
    monkeypatch.setattr(vg, "generate_video", run)
    args = parser.parse_args(["image-to-video", "--image", str(source), "-o", str(output), "--offline"])
    assert vg.run_command(args) == 0
    assert call["options"].model == "svd" and call["source"] == source and call["offline"]
