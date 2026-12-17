"""No pretrained downloads: actual Torch adapter updates and dataset contracts."""
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

from rastermoves import training as t, video_training as vt, video_generation as vg
from rastermoves.errors import DownloadCancelled, UpscaleError


@pytest.mark.parametrize("model", vg.TRAINABLE_VIDEO_MODELS)
def test_training_settings(model):
    options = t.TrainingOptions(model=model).validate()
    assert options.resolution == 256 and options.video_frames == 9
    assert t.training_supported(model, "generate")
    assert not t.training_supported(model, "edit")
    assert not t.training_supported(model, "repaint")
    with pytest.raises(UpscaleError):
        t.TrainingOptions(model=model, precision="fp16").validate()
    with pytest.raises(UpscaleError):
        t.TrainingOptions(model=model, video_frames=34).validate()
    with pytest.raises(UpscaleError):
        t.TrainingOptions(model=model, resolution=768).validate()


def test_same_dataset_stills_clips_and_fingerprints(tmp_path, monkeypatch):
    from rastermoves import video
    cache = tmp_path / "models"
    folder = t.create_dataset("subject", cache, trigger="subjectx")
    source = tmp_path / "still.png"
    Image.new("RGB", (32, 24), "red").save(source)
    source.with_suffix(".txt").write_text("A red object", encoding="utf-8")
    t.import_images("subject", [source], cache)
    original = t.dataset_stamp(folder, full=True)
    assert t.dataset_stamp(folder, full=True, include_video=True) == original
    clip = tmp_path / "motion.mp4"
    clip.write_bytes(b"synthetic-video-fixture")
    clip.with_suffix(".txt").write_text("Moving left", encoding="utf-8")
    monkeypatch.setattr(video, "poster", lambda path: Image.new("RGB", (32, 24)))
    name, = t.import_images("subject", [clip], cache)
    assert (folder / "images" / name).read_bytes() == clip.read_bytes()
    assert len(t.require_captioned(folder)) == 1
    assert len(t.require_captioned(folder, include_video=True)) == 2
    assert t.dataset_stamp(folder, full=True) == original
    mixed = t.dataset_stamp(folder, full=True, include_video=True)
    assert mixed != original
    t.set_caption("subject", name, "Moving right", cache)
    assert t.dataset_stamp(folder, full=True) == original
    assert t.dataset_stamp(folder, full=True, include_video=True) != mixed
    t.set_caption("subject", name, "", cache)
    assert t.require_captioned(folder)
    with pytest.raises(UpscaleError, match="image/clip"):
        t.require_captioned(folder, include_video=True)


def _identity(model):
    return {"family": model, "mode": "generate", "repo_id": "fixture", "revision": "a" * 40}


def _stem(model):
    prefix = "blocks.0" if model == vt.WAN else "transformer_blocks.0" if model == vt.LTX else "down_blocks.0.attentions.0.transformer_blocks.0"
    return prefix + ".attn1.to_q"


def _adapter_metadata(model):
    return {"rastermoves.format": vt.FORMAT, "rastermoves.video_model": model,
            "rastermoves.video_identity": json.dumps(_identity(model), sort_keys=True),
            "rastermoves.trigger_words": '["subjectx"]'}


def _tensors(model, torch):
    stem = vt.component_name(model) + "." + _stem(model)
    return {stem + ".lora_A.weight": torch.ones(2, 4), stem + ".lora_B.weight": torch.ones(4, 2)}


@pytest.mark.parametrize("model", vg.TRAINABLE_VIDEO_MODELS)
def test_publish_reuse_exact_model_and_caption_change(tmp_path, monkeypatch, model):
    torch = pytest.importorskip("torch")
    sf = pytest.importorskip("safetensors.torch")
    from rastermoves.lora import inspect_lora
    cache = tmp_path / "models"
    folder = t.create_dataset("subject", cache, trigger="subjectx")
    source = tmp_path / "still.png"
    Image.new("RGB", (16, 16), "red").save(source)
    source.with_suffix(".txt").write_text("A red object", encoding="utf-8")
    image, = t.import_images("subject", [source], cache)
    monkeypatch.setattr(vt, "video_identity", lambda model, *a, **kw: _identity(model))
    def train(opts, items, output, **kwargs):
        assert len(items) == 1 and items[0].caption == "A red object"
        sf.save_file(_tensors(opts.model, torch), str(output), metadata=_adapter_metadata(opts.model))
        return {"optimizer_steps": opts.steps}
    monkeypatch.setattr(vt, "train_video_lora", train)
    ref = t.train_dataset("subject", t.TrainingOptions(model=model, steps=1), cache, offline=True)
    assert t.ready_adapter("subject", model, None, "generate", cache) == ref
    path = t.resolve_trained_adapter(ref, cache, family=model, mode="generate", verify_target=True)
    assert path.parent.parent == folder / "runs"
    assert inspect_lora(path).supports(model, "generate")
    assert t.ready_adapter("subject", next(m for m in vg.TRAINABLE_VIDEO_MODELS if m != model), None, "generate", cache) is None
    t.set_caption("subject", image, "A red object in motion", cache)
    assert t.ready_adapter("subject", model, None, "generate", cache) is None
    assert t.resolve_trained_adapter(ref, cache, family=model, mode="generate", verify_target=True) == path
    path.write_bytes(b"corrupt")
    with pytest.raises(UpscaleError, match="checksum"):
        t.resolve_trained_adapter(ref, cache, family=model, mode="generate", verify_target=True)


def test_video_training_cancel_publishes_no_weights(tmp_path, monkeypatch):
    cache = tmp_path / "models"
    folder = t.create_dataset("subject", cache)
    source = tmp_path / "still.png"
    Image.new("RGB", (16, 16)).save(source)
    source.with_suffix(".txt").write_text("A picture", encoding="utf-8")
    t.import_images("subject", [source], cache)
    monkeypatch.setattr(vt, "video_identity", lambda model, *a, **kw: _identity(model))
    def train(opts, items, output, **kwargs):
        output.write_bytes(b"partial")
        raise DownloadCancelled("fixture cancelled")
    monkeypatch.setattr(vt, "train_video_lora", train)
    with pytest.raises(DownloadCancelled):
        t.train_dataset("subject", t.TrainingOptions(model=vt.WAN, steps=1), cache, offline=True)
    manifest, = (folder / "runs").glob("*/run.json")
    assert json.loads(manifest.read_text())["status"] == "cancelled"
    assert not list((folder / "runs").glob("*/*.safetensors"))


@pytest.mark.parametrize("model", [vt.WAN, vt.LTX, vg.LIGHTNING])
def test_real_torch_optimizer_and_weighted_reload(model):
    torch = pytest.importorskip("torch")
    nn = torch.nn
    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            # Create the same nested module path as the real transformer/UNet.
            node = self
            for element in _stem(model).split(".")[:-1]:
                sub = nn.Module()
                node.add_module(element, sub)
                node = sub
            node.add_module("to_q", nn.Linear(4, 4, bias=False))
        def forward(self, sample=None, timestep=None, encoder_hidden_states=None, return_dict=False, hidden_states=None, **kwargs):
            x = sample if hidden_states is None else hidden_states
            return (self.get_submodule(_stem(model))(x),)
    torch.manual_seed(12)
    denoiser = Toy()
    original = {k: v.detach().clone() for k, v in denoiser.state_dict().items()}
    wrappers = vt.install_trainable(denoiser, model, 2, torch)
    parameters = [p for p in denoiser.parameters() if p.requires_grad]
    assert len(parameters) == 2
    clean = torch.randn(1, 2, 4)
    condition = torch.randn(1, 3, 4)
    mask = torch.ones(1, 3)
    options = t.TrainingOptions(model=model, steps=4, rank=2, learning_rate=.01)
    class Scheduler:
        config = SimpleNamespace(num_train_timesteps=1000, prediction_type="epsilon")
        def add_noise(self, clean, noise, t):
            return clean + noise
    gen = torch.Generator().manual_seed(12)
    assert vt.optimize_video(denoiser, [(clean, condition, mask, (1, 1, 2))], parameters,
                             options, torch, "cpu", torch.float32, gen, lambda *_: None, lambda: None,
                             scheduler=Scheduler(), rope=(1., 1., 1.)) == 4
    state = vt.export_adapters(wrappers, model)
    assert all(torch.isfinite(v).all() for v in state.values())
    assert any(torch.count_nonzero(v).item() for k, v in state.items() if k.endswith("lora_B.weight"))
    assert torch.equal(wrappers[_stem(model)].base.weight, original[_stem(model) + ".weight"])
    fresh = Toy()
    fresh.load_state_dict(original)
    base_out = fresh(clean)[0].detach()
    loaded = {}
    vt.apply_adapter(fresh, model, state, [_stem(model)], 0.3, loaded, torch, torch.float32)
    vt.apply_adapter(fresh, model, state, [_stem(model)], 0.7, loaded, torch, torch.float32)
    trained_out = denoiser(clean)[0].detach()
    assert not torch.allclose(trained_out, base_out)
    assert torch.allclose(fresh(clean)[0], trained_out, atol=1e-6)


def test_header_and_flow_target(tmp_path):
    torch = pytest.importorskip("torch")
    sf = pytest.importorskip("safetensors.torch")
    from safetensors import safe_open
    path = tmp_path / "adapter.safetensors"
    state = _tensors(vt.WAN, torch)
    sf.save_file(state, str(path), metadata=_adapter_metadata(vt.WAN))
    with safe_open(str(path), framework="pt") as reader:
        assert vt.inspect_video_header(reader, reader.metadata()) == (vt.WAN, [_stem(vt.WAN)])
    invalid = dict(state)
    invalid.pop(next(k for k in invalid if k.endswith("lora_B.weight")))
    sf.save_file(invalid, str(path), metadata=_adapter_metadata(vt.WAN))
    with safe_open(str(path), framework="pt") as reader, pytest.raises(UpscaleError):
        vt.inspect_video_header(reader, reader.metadata())
    clean, noise = torch.zeros(1, 2, 3), torch.ones(1, 2, 3)
    noisy, target = vt.flow_pair(clean, noise, torch.tensor([.25]))
    assert torch.allclose(noisy, torch.full_like(clean, .25)) and torch.equal(target, noise)


def test_lightning_motion_module_targets_excluded():
    assert vt.is_target(vg.LIGHTNING, _stem(vg.LIGHTNING))
    assert not vt.is_target(vg.LIGHTNING, "down_blocks.0.motion_modules.0.transformer_blocks.0.attn1.to_q")


def test_missing_video_selection_requires_permission(tmp_path, monkeypatch):
    cache = tmp_path / "models"
    t.create_dataset("subject", cache)
    source = tmp_path / "still.png"
    Image.new("RGB", (16, 16)).save(source)
    source.with_suffix(".txt").write_text("A still", encoding="utf-8")
    t.import_images("subject", [source], cache)
    monkeypatch.setattr(t, "ready_adapter", lambda *a: None)
    calls = []
    monkeypatch.setattr(t, "train_dataset", lambda name, opts, cache, **kw: calls.append(opts) or "training:subject/" + "a" * 32)
    with pytest.raises(UpscaleError, match="train-if-missing"):
        vt.select_video_datasets([("subject", .8)], vt.WAN, cache)
    assert calls == []
    selection, = vt.select_video_datasets([("subject", .8)], vt.WAN, cache, train_missing=True)
    assert selection.weight == .8 and calls[0].model == vt.WAN


def test_still_single_frame_and_motion_sampling(tmp_path, monkeypatch):
    from rastermoves import video
    from fractions import Fraction
    still = tmp_path / "still.png"
    Image.new("RGB", (64, 48), "red").save(still)
    result = vt._read_sample(t.Sample(still, "Still"), 32, 9, 16, lambda: None)
    assert len(result) == 1 and result[0].size == (32, 32)
    class Frame:
        rotation = 0
        interlaced_frame = False
        time_base = Fraction(1, 32)
        def __init__(self, pts):
            self.pts = pts
        def to_image(self):
            return Image.new("RGB", (64, 48), (self.pts, 0, 0))
    class Reader:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def decode(self, stream): return iter(Frame(i) for i in range(17))
    monkeypatch.setattr(video, "_av", lambda: SimpleNamespace(open=lambda p: Reader()))
    monkeypatch.setattr(video, "_video_stream", lambda c: object())
    frames = vt._read_sample(t.Sample(tmp_path / "motion.mp4", "Motion"), 32, 9, 16, lambda: None)
    assert [im.getpixel((0, 0))[0] for im in frames] == list(range(0, 17, 2))
