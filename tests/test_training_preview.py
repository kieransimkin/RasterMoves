"""Training previews: exact optimizer continuation and private inference routing."""
from dataclasses import replace
import hashlib
import json
import random
import sys
import threading
from types import SimpleNamespace, ModuleType
import weakref

import pytest
from PIL import Image

from rastermoves import training_checkpoint as cp, training_preview as preview
from rastermoves.errors import DownloadCancelled, UpscaleError

# Reuse the real tiny optimizer fixtures (all seven distinct training loops).
from test_training_continuation import tiny, params, dataset, optimize, noop


@pytest.mark.parametrize("route,model_id,peft", [
    ("sd", "sd15", True), ("sd", "sdxl", True),
    ("flux", "flux2-klein-base-4b-q5-k-s", False),
    ("wan", "wan21-1.3b", False), ("ltx", "ltx-2b-095", False),
    ("lightning", "animatediff-lightning-4step", False),
    ("sana", "sana-0.6b-512", True), ("sana", "sana-0.6b-512", False),
    ("z-base", "z-image-base-diffusers", True),
    ("pixart", "pixart-alpha-512-diffusers", False),
    ("sprint", "sana-sprint-0.6b", False), ("turbo", "z-image-turbo-diffusers", False),
])
@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("lr_schedule,warmup", [("constant", 0), ("cosine", 3)])
def test_preview_boundaries_preserve_exact_optimizer_state(tmp_path, route, model_id, peft, batch_size, lr_schedule, warmup):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from rastermoves.training import TrainingOptions
    options = TrainingOptions(model=model_id, steps=5, rank=1, checkpoint_every=4, gradient_accumulation=batch_size,
                              lr_schedule=lr_schedule, warmup_steps=warmup)

    def train(run, config):
        run.mkdir()
        restored, seen, encoded = False, [], []
        random.seed(13)
        while True:
            torch.manual_seed(17)
            net, wrappers = tiny(torch, route, peft)
            gen = torch.Generator().manual_seed(options.seed)
            boundary_step = None
            def encode():
                encoded.append(True)
                return dataset(torch, route)
            try:
                with preview.scope(config), cp.scope(run, "identity", options.checkpoint_every, resumed=restored):
                    data = cp.prepare_data(encode, torch, noop, noop)
                    optimize(torch, route, net, wrappers, options, data, gen)
            except preview.PreviewBoundary as boundary:
                boundary_step = boundary.step
            if boundary_step is None:
                break
            seen.append(boundary_step)
            assert cp.peek(run / cp.STATE, "identity")["step"] == boundary_step
            # Simulate a completely independent sampling pipeline and its RNG.
            torch.randn(100)
            random.random()
            restored = True
        assert len(encoded) == 1
        state, _ = cp._read(run / cp.STATE, "state", "identity", torch)
        return state, seen

    baseline, no_pauses = train(tmp_path / "baseline", None)
    actual, pauses = train(tmp_path / "preview", {"every": 2})
    assert no_pauses == [] and pauses == [2, 4]
    assert actual["step"] == baseline["step"] == 5
    assert actual["optimizer"]["param_groups"] == baseline["optimizer"]["param_groups"]
    assert actual["order"] == baseline["order"]
    assert actual["shuffle_rng"] == baseline["shuffle_rng"]
    assert actual["python_rng"] == baseline["python_rng"]
    for key in ("torch_rng", "generator"):
        assert torch.equal(actual[key], baseline[key])
    assert all(torch.equal(tensor, baseline["weights"][key]) for key, tensor in actual["weights"].items())
    for index, saved in actual["optimizer"]["state"].items():
        assert all(torch.equal(tensor, baseline["optimizer"]["state"][index][key]) for key, tensor in saved.items())


def test_preview_configuration_and_legacy_binding(tmp_path):
    from rastermoves.training import TrainingOptions
    opts = TrainingOptions(model="sd15", steps=5)
    item = SimpleNamespace(path=tmp_path / "source.png", caption="portrait")
    assert preview.configure(opts, [item], "myperson", "generate") is None
    cfg = preview.configure(opts, [item], "myperson", "generate", 2)
    assert cfg["prompt"] == "myperson, portrait" and cfg["seed"] == opts.seed
    assert [step for step in range(6) if preview.due(cfg, step, 5)] == [2, 4, 5]
    assert preview.configure(opts, [item], "myperson", "repaint", 2, "a held-out scene")["source_image"] == "source.png"
    with pytest.raises(UpscaleError, match="recovery checkpoints"):
        preview.configure(replace(opts, checkpoint_every=0), [item], "", "generate", 2)
    with pytest.raises(UpscaleError, match="Enable training previews"):
        preview.configure(opts, [item], "", "generate", 0, "prompt")
    with pytest.raises(UpscaleError):
        preview.configure(opts, [item], "", "generate", True)
    with pytest.raises(UpscaleError):
        preview.validate(dict(cfg, seed=999), opts, [item], "generate")
    manifest = dict(dataset="x", run_id="a" * 32, dataset_sha256="b" * 64, target={}, options={})
    assert cp.binding(manifest) == hashlib.sha256(cp._json(manifest).encode()).hexdigest()
    assert cp.binding(dict(manifest, preview=cfg)) != cp.binding(manifest)


@pytest.mark.parametrize("failure", [None, "inference", "cancel"])
def test_preview_lifecycle(tmp_path, monkeypatch, failure):
    torch = pytest.importorskip("torch")
    sf = pytest.importorskip("safetensors.torch")
    from rastermoves import training as t, special_training as st, lora, moves, linear_lora
    cache = tmp_path / "models"
    model_id = "sana-0.6b-512"
    monkeypatch.setattr(t, "target_identity", lambda model, *_a, **_k:
                        {"family": model, "mode": "generate", "repo_id": "fixture", "revision": "a" * 40})
    monkeypatch.setattr(lora, "inspect_lora", lambda path: SimpleNamespace(supports=lambda *_: True))
    monkeypatch.setattr(lora, "LoraSelection", lambda name, weight: SimpleNamespace(name=name, weight=weight), raising=False)
    folder = t.create_dataset("portraits", cache, trigger="myperson")
    img = tmp_path / "source.png"
    Image.new("RGB", (32, 32), "green").save(img)
    img.with_suffix(".txt").write_text("portrait", encoding="utf-8")
    t.import_images("portraits", [img], cache)
    encoded, references, preview_calls, emitted, model_refs = [], [], [], [], []
    first_failure = [failure]

    def trainer(options, items, output, *, progress, cancel, **kwargs):
        torch.manual_seed(17)
        net, wrappers = tiny(torch, "sana")
        model_refs.append(weakref.ref(net))
        gen = torch.Generator().manual_seed(options.seed)
        def encode():
            encoded.append(True)
            return dataset(torch, "sana")
        data = cp.prepare_data(encode, torch, progress, cancel)
        optimize(torch, "sana", net, wrappers, options, data, gen, progress, cancel)
        sf.save_file(linear_lora.export_adapters(wrappers, "transformer"), str(output))
        return {"optimizer_steps": options.steps}
    monkeypatch.setattr(st, "train_special_lora", trainer)

    fake = ModuleType("rastermoves.diffusion")
    fake.DiffusionOptions = lambda **kw: SimpleNamespace(steps=20, **kw)
    def render(inference, output, **kw):
        assert all(ref() is None for ref in model_refs), "trainer retained a model during inference"
        assert inference.prompt == "myperson in a garden" and inference.seed == 42
        assert inference.offload == "sequential" and kw["offline"] is True
        assert inference.width == inference.height == 256
        ref = inference.loras[0].name
        references.append(ref)
        path = t.resolve_trained_adapter(ref, cache, family=model_id, mode="generate", verify_target=True)
        assert path.name == "private-preview.safetensors"
        assert set(sf.load_file(str(path))) == {"transformer.projection.lora_A.weight", "transformer.projection.lora_B.weight"}
        # The ordinary picker never exposes the private reference; another
        # thread and a different cache cannot resolve it either.
        assert t.ready_adapter("portraits", model_id, None, "generate", cache) is None
        blocked = []
        def external():
            try:
                t._adapter_record(ref, cache)
            except UpscaleError:
                blocked.append(True)
        thread = threading.Thread(target=external)
        thread.start()
        thread.join()
        assert blocked == [True]
        with pytest.raises(UpscaleError, match="different model cache"):
            t._adapter_record(ref, tmp_path / "elsewhere" / "models")
        preview_calls.append(ref)
        Image.new("RGB", (256, 256), "blue").save(output)
        output.with_suffix(".png.json").write_text("{}", encoding="utf-8")
        error = first_failure.pop() if first_failure else None
        if error == "inference":
            raise RuntimeError("injected inference failure")
        if error == "cancel":
            raise DownloadCancelled("cancelled preview")
        torch.rand(7)
        random.random()
    fake.run_diffusion = render
    monkeypatch.setitem(sys.modules, "rastermoves.diffusion", fake)
    monkeypatch.setattr(moves, "bitmap_job", lambda *_a, **_k: lambda fn: fn)
    monkeypatch.setattr(moves, "publish_bitmap", lambda image, stage, **meta: emitted.append((stage, meta)))
    opts = t.TrainingOptions(model=model_id, steps=5, rank=1, checkpoint_every=4)
    if failure == "cancel":
        with pytest.raises(DownloadCancelled):
            t.train_dataset("portraits", opts, cache, offline=True, preview_every=2, preview_prompt="myperson in a garden")
        row, = t.training_runs("portraits", cache)
        assert row["status"] == "cancelled" and row["checkpoint_step"] == 2 and row["resumable"]
        run = folder / "runs" / row["run_id"]
        assert not (run / "previews" / "step-000002").exists()
        assert not (run / "adapter.safetensors").exists()
        ref = t.resume_dataset("portraits", row["run_id"], cache, offline=True)
        assert len(preview_calls) == 4  # retry cancelled step 2, then 4 and 5
    else:
        ref = t.train_dataset("portraits", opts, cache, offline=True, preview_every=2, preview_prompt="myperson in a garden")
        assert len(preview_calls) == 3
    run = folder / "runs" / ref.split("/")[-1]
    records = [json.loads((run / "previews" / f"step-{step:06d}" / "preview.json").read_text()) for step in (2, 4, 5)]
    assert [record["optimizer_step"] for record in records] == [2, 4, 5]
    assert [record["status"] for record in records] == (["failed", "complete", "complete"] if failure == "inference" else ["complete"] * 3)
    for record in records:
        path = run / "previews" / f"step-{record['optimizer_step']:06d}"
        assert (path / "sample.png").exists() == (record["status"] == "complete")
        if record["status"] == "complete":
            assert hashlib.sha256((path / "sample.png").read_bytes()).hexdigest() == record["sha256"]
    assert [meta["optimizer_step"] for stage, meta in emitted] == ([4, 5] if failure == "inference" else [2, 4, 5])
    assert len(encoded) == 1
    assert not list(run.rglob("private-preview.safetensors"))
    assert not (run / cp.STATE).exists() and not (run / cp.CACHE).exists()
    assert t.ready_adapter("portraits", model_id, None, "generate", cache) == ref
    for private in references:
        with pytest.raises(UpscaleError):
            t._adapter_record(private, cache)


def test_video_preview_uses_fixed_short_clip(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from rastermoves import training as t, video_generation as vg, lora
    cache = tmp_path / "models"
    folder = t.create_dataset("portraits", cache)
    run = folder / "runs" / ("a" * 32)
    run.mkdir()
    stage = run / "result"
    stage.mkdir()
    opts = t.TrainingOptions(model="wan21-1.3b", steps=1)
    config = preview.configure(opts, [SimpleNamespace(path=tmp_path / "source.png", caption="a person")], "", "generate", 1)
    manifest = {"dataset": "portraits", "run_id": run.name, "target": {"family": opts.model, "mode": "generate"}}
    monkeypatch.setattr(preview, "_snapshot", lambda *args: args[-2].write_bytes(b"test"))
    monkeypatch.setattr(lora, "LoraSelection", lambda name, weight: SimpleNamespace(name=name, weight=weight), raising=False)
    def generate(inference, output, **kwargs):
        assert inference.frames == 9 and inference.width == inference.height == 256
        assert inference.seed == 42 and kwargs["offline"] is True
        assert t._adapter_record(inference.loras[0].name, cache)[1].exists()
        output.write_bytes(b"fake MP4")
    monkeypatch.setattr(vg, "generate_video", generate)
    video = ModuleType("rastermoves.video")
    video.poster = lambda path: Image.new("RGB", (256, 256), "red")
    monkeypatch.setitem(sys.modules, "rastermoves.video", video)
    record = preview._render(folder, run, manifest, opts, config, [], 1, stage, cache, noop, noop)
    assert record["kind"] == "video" and record["file"] == "sample.mp4" and record["thumbnail"] == "poster.png"
    assert not (run / "private-preview.safetensors").exists()
    assert (stage / "poster.png").is_file()
