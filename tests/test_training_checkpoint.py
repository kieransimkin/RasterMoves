"""No-download recovery tests: real AdamW updates, exact continuation and publication."""
from types import SimpleNamespace
import json
import random

import pytest
from PIL import Image

from rastermoves import training_checkpoint as cp
from rastermoves.errors import DownloadCancelled, UpscaleError


def noop(*_args):
    pass


def stop():
    raise DownloadCancelled("interrupted")


class Scheduler:
    config = SimpleNamespace(num_train_timesteps=1000, prediction_type="epsilon")

    def add_noise(self, clean, noise, timestep):
        return clean + noise * (0.1 + timestep.float().reshape(-1, *([1] * (clean.ndim - 1))) / 1000)


def toy(torch, route):
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.frozen = torch.nn.Parameter(torch.tensor(0.2), requires_grad=False)
            self.adapter = torch.nn.Parameter(torch.tensor(0.1))
            self.config = SimpleNamespace(timestep_scale=0.5, guidance_embeds=False, guidance_embeds_scale=0.1)
            self.flag = SimpleNamespace(suspended=False)

        def forward(self, *args, **kwargs):
            scale = self.frozen + (0 if self.flag.suspended else self.adapter)
            # Exercise both the explicit noise generator and the ambient Torch RNG.
            jitter = torch.rand(()) * 0.01
            if route in {"turbo", "z-base"}:
                return ([x * scale + jitter for x in args[0]],)
            if route == "sd":
                return SimpleNamespace(sample=args[0] * scale + jitter)
            x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            y = x * scale + jitter
            if route == "pixart":
                y = torch.cat([y, torch.zeros_like(y)], dim=1)
            return (y,)
    return Tiny()


def objective(torch, route, model, options, data, generator, progress, cancel):
    from rastermoves import training_backend as sd, flux_training as flux, video_training as vt
    from rastermoves import special_training as st, sprint_training as sprint, turbo_training as turbo
    p = [model.adapter]
    args = (torch, "cpu", torch.float32, generator, progress, cancel)
    if route == "sd":
        return sd.optimize_lora(model, Scheduler(), data, p, options, *args)
    if route == "flux":
        return flux.optimize_flow(model, data, p, options, *args)
    if route in {"wan", "ltx", "lightning"}:
        return vt.optimize_video(model, data, p, options, *args,
                                 scheduler=Scheduler() if route == "lightning" else None,
                                 rope=(1., 1., 1.) if route == "ltx" else None)
    if route == "pixart":
        return st.optimize_pixart(model, Scheduler(), data, p, options, *args)
    if route == "sprint":
        return sprint.optimize_sprint(model, {"test": model.flag}, data, p, options, *args)
    if route == "turbo":
        return turbo.optimize_turbo(model, {"test": model.flag}, data, p, options, ((1., .5), (.5, 0.)), *args)
    return st.optimize_special(model, data, p, options, *args)


def dataset(torch, route):
    data = []
    for i in range(3):
        clean = torch.full((1, 4, 2, 2), 0.1 + i * 0.2)
        emb, mask = torch.ones(1, 3, 4), torch.ones(1, 3)
        if route == "sd":
            sample = (clean, emb, None, None, None, None)
        elif route == "flux":
            sample = (clean.reshape(1, 4, 4), emb, None, torch.zeros(3, 3), torch.zeros(4, 3))
        elif route in {"wan", "ltx", "lightning"}:
            latent = clean.unsqueeze(2) if route != "ltx" else clean.reshape(1, 4, 4)
            sample = (latent, emb, mask if route == "ltx" else None, (1, 2, 2))
        elif route in {"turbo", "z-base"}:
            sample = (clean, [emb[0]], None)
        else:
            sample = (clean, emb, mask)
        data.append(sample)
    return data


@pytest.mark.parametrize("route,model_id", [
    ("sd", "sd15"), ("flux", "flux2-klein-base-4b-q5-k-s"),
    ("wan", "wan21-1.3b"), ("ltx", "ltx-2b-095"), ("lightning", "animatediff-lightning-4step"),
    ("sana", "sana-0.6b-512"), ("z-base", "z-image-base-diffusers"),
    ("pixart", "pixart-alpha-512-diffusers"), ("sprint", "sana-sprint-0.6b"),
    ("turbo", "z-image-turbo-diffusers"),
])
def test_interrupted_optimizer_matches_uninterrupted(tmp_path, route, model_id):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from rastermoves.training import TrainingOptions
    opts = TrainingOptions(model=model_id, steps=6, checkpoint_every=2)
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    full.mkdir(); resumed.mkdir()
    identity = "a" * 64
    def run(path, resume, interrupted=False):
        torch.manual_seed(17 if not resume else 999)
        random.seed(23 if not resume else 888)
        net = toy(torch, route)
        gen = torch.Generator().manual_seed(31 if not resume else 777)
        def encode():
            assert not resume, "must reuse the original encoded data"
            torch.rand((), generator=gen)
            return dataset(torch, route)
        def progress(pct, _text):
            if interrupted and pct is not None and pct >= 100 * 2 / opts.steps:
                stop()
        with cp.scope(path, identity, opts.checkpoint_every, resumed=resume):
            data = cp.prepare_data(encode, torch, noop, noop)
            objective(torch, route, net, opts, data, gen, progress, noop)
        return net
    expected = run(full, False)
    with pytest.raises(DownloadCancelled):
        run(resumed, False, True)
    assert cp.peek(resumed / cp.STATE, identity)["step"] == 2
    got = run(resumed, True)
    assert torch.equal(got.adapter, expected.adapter)
    assert torch.equal(got.frozen, expected.frozen)
    a, _ = cp._read(full / cp.STATE, "state", identity, torch)
    b, _ = cp._read(resumed / cp.STATE, "state", identity, torch)
    assert a["order"] == b["order"] and a["shuffle_rng"] == b["shuffle_rng"]
    assert torch.equal(a["generator"], b["generator"])
    assert torch.equal(a["torch_rng"], b["torch_rng"])
    for key, value in a["optimizer"]["state"][0].items():
        assert torch.equal(value, b["optimizer"]["state"][0][key])


def test_atomic_failure_preserves_previous_checkpoint(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    path = tmp_path / cp.STATE
    cp._write(path, "state", "a", {"x": torch.ones(2)}, torch, step=1)
    old = path.read_bytes()
    def fail(*_args):
        raise OSError("injected rename failure")
    monkeypatch.setattr(cp.os, "replace", fail)
    with pytest.raises(OSError):
        cp._write(path, "state", "a", {"x": torch.zeros(2)}, torch, step=2)
    assert path.read_bytes() == old
    assert not list(tmp_path.glob(".recovery-*"))


def test_corruption_and_wrong_binding(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    path = tmp_path / cp.STATE
    cp._write(path, "state", "a", {"x": torch.ones(2)}, torch, step=1)
    with pytest.raises(UpscaleError):
        cp.peek(path, "b")
    damaged = bytearray(path.read_bytes()); damaged[-1] ^= 1; path.write_bytes(damaged)
    with pytest.raises(UpscaleError, match="checksum"):
        cp._read(path, "state", "a", torch)


def test_cache_recovery_and_disabled_mode(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    identity = "a"
    with cp.scope(tmp_path, identity, 0):
        assert cp.prepare_data(lambda: [1], torch, noop, noop) == [1]
    assert not list(tmp_path.iterdir())
    with cp.scope(tmp_path, identity, 2):
        cp.prepare_data(lambda: [(torch.ones(2, dtype=torch.bfloat16), None, [1, 2])], torch, noop, noop)
    digest = cp._file_digest(tmp_path / cp.CACHE)
    cp._write(tmp_path / cp.STATE, "state", identity, {"x": torch.ones(1)}, torch, step=0, cache_sha256=digest)
    with cp.scope(tmp_path, identity, 2, resumed=True):
        data = cp.prepare_data(stop, torch, noop, noop)
        assert data[0][0].dtype == torch.bfloat16
        assert data[0][1:] == (None, [1, 2])
    with (tmp_path / cp.CACHE).open("ab") as f:
        f.write(b"corruption")
    with cp.scope(tmp_path, identity, 2, resumed=True), pytest.raises(UpscaleError, match="checksum"):
        cp.prepare_data(stop, torch, noop, noop)


def test_run_lifecycle_resume_and_identity(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    sf = pytest.importorskip("safetensors.torch")
    from rastermoves import training as t, special_training as st
    from rastermoves import lora
    cache = tmp_path / "models"
    model_id = "sana-0.6b-512"
    revision = ["a" * 40]
    def identity(model, *_args, **_kwargs):
        return {"family": model, "mode": "generate", "repo_id": "fixture", "revision": revision[0]}
    monkeypatch.setattr(t, "target_identity", identity)
    monkeypatch.setattr(lora, "inspect_lora", lambda path: SimpleNamespace(supports=lambda *_: True))
    folder = t.create_dataset("portraits", cache)
    img = tmp_path / "fixture.png"
    Image.new("RGB", (32, 32), "green").save(img)
    img.with_suffix(".txt").write_text("subject", encoding="utf-8")
    t.import_images("portraits", [img], cache)
    opts = t.TrainingOptions(model=model_id, steps=4, checkpoint_every=1)
    interrupt = [True]
    def trainer(options, items, output, *, progress, cancel, **_kwargs):
        torch.manual_seed(42)
        net = toy(torch, "sana")
        gen = torch.Generator().manual_seed(options.seed)
        data = cp.prepare_data(lambda: dataset(torch, "sana"), torch, progress, cancel)
        def report(pct, msg):
            progress(pct, msg)
            if interrupt[0] and pct == 50:
                stop()
        objective(torch, "sana", net, options, data, gen, report, cancel)
        sf.save_file({"adapter": net.adapter.detach().reshape(1)}, str(output))
        return {"optimizer_steps": options.steps}
    monkeypatch.setattr(st, "train_special_lora", trainer)
    with pytest.raises(DownloadCancelled):
        t.train_dataset("portraits", opts, cache, offline=True)
    row, = t.training_runs("portraits", cache)
    run_id = row["run_id"]
    run = folder / "runs" / run_id
    assert row["resumable"] and row["checkpoint_step"] == 2
    assert row["status"] == "cancelled" and t.ready_adapter("portraits", model_id, None, "generate", cache) is None
    assert not (run / "adapter.safetensors").exists()
    old_manifest = (run / "run.json").read_bytes()
    revision[0] = "b" * 40
    with pytest.raises(UpscaleError, match="changed"):
        t.resume_dataset("portraits", run_id, cache, offline=True)
    assert (run / "run.json").read_bytes() == old_manifest
    revision[0] = "a" * 40
    sample = t.samples(folder)[0]
    t.set_caption("portraits", sample.path.name, "different", cache)
    with pytest.raises(UpscaleError, match="changed"):
        t.resume_dataset("portraits", run_id, cache, offline=True)
    t.set_caption("portraits", sample.path.name, "subject", cache)
    interrupt[0] = False
    ref = t.resume_dataset("portraits", run_id, cache, offline=True)
    assert ref == f"training:portraits/{run_id}"
    assert t.ready_adapter("portraits", model_id, None, "generate", cache) == ref
    assert not (run / cp.STATE).exists() and not (run / cp.CACHE).exists()
    assert json.loads((run / "run.json").read_text())["status"] == "complete"
    with pytest.raises(UpscaleError, match="incomplete"):
        t.resume_dataset("portraits", run_id, cache, offline=True)
