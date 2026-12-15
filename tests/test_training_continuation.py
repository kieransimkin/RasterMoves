"""Warm-start tests with tiny real optimizers, no model downloads."""
import hashlib
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from rastermoves import linear_lora, training_checkpoint as cp, training_continuation as tc
from rastermoves.errors import DownloadCancelled, UpscaleError


def noop(*_args):
    pass


def tiny(torch, route, peft=False):
    class PeftLike(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base_layer = torch.nn.Linear(1, 1, bias=False)
            self.base_layer.requires_grad_(False)
            self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(1, 1, bias=False)})
            self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(1, 1, bias=False)})

        def forward(self, x):
            return self.base_layer(x) + self.lora_B["default"](self.lora_A["default"](x))

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = PeftLike() if peft else torch.nn.Linear(1, 1, bias=False)
            base = self.projection.base_layer if peft else self.projection
            with torch.no_grad():
                base.weight.fill_(0.2)
            self.config = SimpleNamespace(timestep_scale=0.5, guidance_embeds=False, guidance_embeds_scale=0.1)

        def forward(self, *args, **kwargs):
            scale = self.projection(torch.ones(1, 1)).reshape(())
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

    net = Tiny()
    wrappers = {} if peft else linear_lora.install_trainable(net, 1, torch, is_target=lambda n: n == "projection")
    return net, wrappers


def params(net):
    return [p for p in net.parameters() if p.requires_grad]


def tensor_fixture(torch, model_id):
    if model_id in {"sd15", "sdxl"}:
        names = ("unet.projection.lora.down.weight", "unet.projection.lora.up.weight")
    else:
        prefix = "unet" if model_id == "animatediff-lightning-4step" else "transformer"
        names = (f"{prefix}.projection.lora_A.weight", f"{prefix}.projection.lora_B.weight")
    return {names[0]: torch.tensor([[0.6]]), names[1]: torch.tensor([[0.4]])}


class Scheduler:
    config = SimpleNamespace(num_train_timesteps=1000, prediction_type="epsilon")

    def add_noise(self, clean, noise, timestep):
        return clean + noise * (0.1 + timestep.float().reshape(-1, *([1] * (clean.ndim - 1))) / 1000)


def dataset(torch, route):
    samples = []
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
        samples.append(sample)
    return samples


def optimize(torch, route, net, wrappers, options, data, gen, progress=noop, cancel=noop):
    from rastermoves import training_backend as sd, flux_training as flux, video_training as vt
    from rastermoves import special_training as st, sprint_training as sprint, turbo_training as turbo
    p = params(net)
    args = (torch, "cpu", torch.float32, gen, progress, cancel)
    if route == "sd":
        return sd.optimize_lora(net, Scheduler(), data, p, options, *args)
    if route == "flux":
        return flux.optimize_flow(net, data, p, options, *args)
    if route in {"wan", "ltx", "lightning"}:
        return vt.optimize_video(net, data, p, options, *args,
                                 scheduler=Scheduler() if route == "lightning" else None,
                                 rope=(1., 1., 1.) if route == "ltx" else None)
    if route == "pixart":
        return st.optimize_pixart(net, Scheduler(), data, p, options, *args)
    if route == "sprint":
        return sprint.optimize_sprint(net, wrappers, data, p, options, *args)
    if route == "turbo":
        return turbo.optimize_turbo(net, wrappers, data, p, options, ((1., .5), (.5, 0.)), *args)
    return st.optimize_special(net, data, p, options, *args)


@pytest.mark.parametrize("route,model_id,peft", [
    ("sd", "sd15", True), ("sd", "sdxl", True),
    ("flux", "flux2-klein-base-4b-q5-k-s", False),
    ("wan", "wan21-1.3b", False), ("ltx", "ltx-2b-095", False),
    ("lightning", "animatediff-lightning-4step", False),
    ("sana", "sana-0.6b-512", True), ("sana", "sana-0.6b-512", False),
    ("z-base", "z-image-base-diffusers", True), ("z-base", "z-image-base-diffusers", False),
    ("pixart", "pixart-alpha-512-diffusers", False),
    ("sprint", "sana-sprint-0.6b", False), ("turbo", "z-image-turbo-diffusers", False),
])
@pytest.mark.parametrize("batch_size", [1, 4])
def test_warm_start_matches_manually_initialized_optimizer(tmp_path, route, model_id, peft, batch_size):
    torch = pytest.importorskip("torch")
    from rastermoves.training import TrainingOptions
    options = TrainingOptions(model=model_id, steps=3, rank=1, checkpoint_every=0, gradient_accumulation=batch_size)
    source = tensor_fixture(torch, model_id)

    def run(warm):
        torch.manual_seed(17)
        net, wrappers = tiny(torch, route, peft)
        gen = torch.Generator().manual_seed(23)
        if not warm:
            # Independent reference: known A/B matrix values, not our loader.
            a, b = params(net)
            with torch.no_grad():
                a.fill_(0.6)
                b.fill_(0.4)
        before = {n: p.detach().clone() for n, p in net.named_parameters() if not p.requires_grad}
        with cp.scope(tmp_path, "a", 0, warm_start=source if warm else None):
            data = cp.prepare_data(lambda: dataset(torch, route), torch, noop, noop)
            assert optimize(torch, route, net, wrappers, options, data, gen) == 3
        for name, p in net.named_parameters():
            if name in before:
                assert torch.equal(p, before[name])
        return [p.detach().clone() for p in params(net)]

    expected = run(False)
    actual = run(True)
    assert all(torch.equal(a, b) for a, b in zip(expected, actual))
    assert not list(tmp_path.iterdir())  # warm start works with checkpointing disabled
    assert [v.item() for v in source.values()] == pytest.approx([0.6, 0.4])


@pytest.mark.parametrize("fault", ["missing", "extra", "rank", "nan", "duplicate", "component"])
def test_validate_all_parent_weights_before_mutation(fault):
    torch = pytest.importorskip("torch")
    net, _ = tiny(torch, "sd", True)
    source = tensor_fixture(torch, "sd15")
    key = "unet.projection.lora.up.weight"
    if fault == "missing":
        source.pop(key)
    elif fault == "extra":
        source["unet.other.lora.down.weight"] = torch.ones(1, 1)
    elif fault == "rank":
        source[key] = torch.ones(1, 2)
    elif fault == "nan":
        source[key] = torch.full((1, 1), float("nan"))
    elif fault == "duplicate":
        source["unet.projection.lora_B.weight"] = source[key]
    else:
        source["transformer.projection.lora_B.weight"] = source.pop(key)
    before = [p.detach().clone() for p in params(net)]
    with pytest.raises(UpscaleError):
        tc.initialize(net, params(net), source, SimpleNamespace(model="sd15"), torch)
    assert all(torch.equal(a, b) for a, b in zip(before, params(net)))


def test_parent_integrity(tmp_path):
    torch = pytest.importorskip("torch")
    sf = pytest.importorskip("safetensors.torch")
    path = tmp_path / "adapter.safetensors"
    state = tensor_fixture(torch, "sd15")
    sf.save_file(state, str(path))
    raw = path.read_bytes()
    record = {"adapter_sha256": hashlib.sha256(raw).hexdigest(), "adapter_size": len(raw)}
    got = tc.read_parent(path, record, noop)
    assert all(torch.equal(got[k], v) for k, v in state.items())
    damaged = bytearray(raw)
    damaged[-1] ^= 1
    path.write_bytes(damaged)
    with pytest.raises(UpscaleError, match="checksum"):
        tc.read_parent(path, record, noop)
    path.write_bytes(raw[:-1])
    with pytest.raises(UpscaleError, match="size"):
        tc.read_parent(path, record, noop)


def test_scope_must_consume_parent(tmp_path):
    with pytest.raises(UpscaleError, match="did not initialize"):
        with cp.scope(tmp_path, "a", 0, warm_start={}):
            pass
    with pytest.raises(UpscaleError, match="Resume"):
        with cp.scope(tmp_path, "a", 1, resumed=True, warm_start={}):
            pass


def test_continuation_lineage_and_resume_child(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    sf = pytest.importorskip("safetensors.torch")
    from rastermoves import training as t, special_training as st, lora
    cache = tmp_path / "models"
    model_id = "sana-0.6b-512"
    revision = ["a" * 40]
    monkeypatch.setattr(t, "target_identity", lambda model, *_a, **_k:
                        {"family": model, "mode": "generate", "repo_id": "fixture", "revision": revision[0]})
    monkeypatch.setattr(lora, "inspect_lora", lambda path: SimpleNamespace(supports=lambda *_: True))
    folder = t.create_dataset("portraits", cache)
    img = tmp_path / "fixture.png"
    Image.new("RGB", (32, 32), "green").save(img)
    img.with_suffix(".txt").write_text("subject", encoding="utf-8")
    t.import_images("portraits", [img], cache)
    interrupt = [False]
    encoded = []

    def trainer(options, items, output, *, progress, cancel, **_kwargs):
        torch.manual_seed(17)
        net, wrappers = tiny(torch, "sana")
        gen = torch.Generator().manual_seed(options.seed)

        def encode():
            encoded.append(tuple(s.caption for s in items))
            return dataset(torch, "sana")

        data = cp.prepare_data(encode, torch, progress, cancel)

        def report(pct, msg):
            progress(pct, msg)
            if interrupt[0] and pct is not None and pct >= 50:
                raise DownloadCancelled("interrupted child")

        optimize(torch, "sana", net, wrappers, options, data, gen, report, cancel)
        sf.save_file(linear_lora.export_adapters(wrappers, "transformer"), str(output))
        return {"optimizer_steps": options.steps}

    monkeypatch.setattr(st, "train_special_lora", trainer)
    parent_ref = t.train_dataset("portraits", t.TrainingOptions(model=model_id, steps=2, rank=1), cache, offline=True)
    parent_id = parent_ref.split("/")[-1]
    parent = folder / "runs" / parent_id
    parent_bytes = {p.name: p.read_bytes() for p in parent.iterdir() if p.is_file()}
    sample = t.samples(folder)[0]
    t.set_caption("portraits", sample.path.name, "new caption", cache)
    assert t.ready_adapter("portraits", model_id, None, "generate", cache) is None
    revision[0] = "b" * 40
    with pytest.raises(UpscaleError, match="base identity changed"):
        t.continue_dataset("portraits", parent_id, cache, steps=4, offline=True)
    assert len(t.training_runs("portraits", cache)) == 1
    revision[0] = "a" * 40
    interrupt[0] = True
    with pytest.raises(DownloadCancelled):
        t.continue_dataset("portraits", parent_id, cache, steps=4, learning_rate=0.00005,
                           checkpoint_every=1, gradient_accumulation=4, lr_schedule="linear",
                           warmup_steps=2, min_lr_ratio=0.2, offline=True)
    rows = t.training_runs("portraits", cache)
    old, child = rows
    assert old["continuable"] and not old["resumable"]
    assert child["resumable"] and not child["continuable"] and child["checkpoint_step"] == 2
    assert child["total_optimizer_steps"] is None
    assert child["continuation"]["parent_run_id"] == parent_id
    child_id = child["run_id"]
    child_path = folder / "runs" / child_id
    assert not (child_path / "adapter.safetensors").exists()
    assert t.ready_adapter("portraits", model_id, None, "generate", cache) is None
    assert encoded == [("subject",), ("new caption",)]
    with pytest.raises(UpscaleError, match="not a completed run"):
        t.continue_dataset("portraits", child_id, cache, steps=2, offline=True)
    manifest = json.loads((child_path / "run.json").read_text())
    original_binding = cp.binding(manifest)
    changed = dict(manifest, continuation=dict(manifest["continuation"], parent_run_id="0" * 32))
    assert cp.binding(changed) != original_binding
    # A checkpoint contains the actual child weights, so resume needs no parent reload.
    with monkeypatch.context() as resumed:
        resumed.setattr(tc, "read_parent", lambda *_: pytest.fail("resume must not read parent"))
        interrupt[0] = False
        child_ref = t.resume_dataset("portraits", child_id, cache, offline=True)
    assert child_ref.endswith("/" + child_id)
    assert len(encoded) == 2
    assert not (child_path / cp.STATE).exists() and not (child_path / cp.CACHE).exists()
    assert t.ready_adapter("portraits", model_id, None, "generate", cache) == child_ref
    record = json.loads((child_path / "run.json").read_text())
    assert record["total_optimizer_steps"] == 6
    assert record["options"]["learning_rate"] == 0.00005
    assert record["options"]["gradient_accumulation"] == 4
    assert record["options"]["lr_schedule"] == "linear"
    assert record["options"]["warmup_steps"] == 2 and record["options"]["min_lr_ratio"] == 0.2
    assert record["continuation"]["parent_adapter_sha256"] == hashlib.sha256(parent_bytes["adapter.safetensors"]).hexdigest()
    assert {p.name: p.read_bytes() for p in parent.iterdir() if p.is_file()} == parent_bytes
    assert t.resolve_trained_adapter(parent_ref, cache, family=model_id, mode="generate", verify_target=True) == parent / "adapter.safetensors"
    child_bytes = {p.name: p.read_bytes() for p in child_path.iterdir() if p.is_file()}
    grandchild_ref = t.continue_dataset("portraits", child_id, cache, steps=3, checkpoint_every=0, offline=True)
    grandchild_path = folder / "runs" / grandchild_ref.split("/")[-1]
    grandchild = json.loads((grandchild_path / "run.json").read_text())
    assert grandchild["total_optimizer_steps"] == 9
    assert grandchild["continuation"]["prior_optimizer_steps"] == 6
    assert grandchild["options"]["learning_rate"] == 0.00005
    assert grandchild["options"]["checkpoint_every"] == 0
    assert grandchild["options"]["gradient_accumulation"] == 4
    assert grandchild["options"]["lr_schedule"] == "linear"
    assert grandchild["options"]["warmup_steps"] == 2 and grandchild["options"]["min_lr_ratio"] == 0.2
    assert t.ready_adapter("portraits", model_id, None, "generate", cache) == grandchild_ref
    assert {p.name: p.read_bytes() for p in child_path.iterdir() if p.is_file()} == child_bytes
    assert {p.name: p.read_bytes() for p in parent.iterdir() if p.is_file()} == parent_bytes


def test_legacy_completed_options_and_wrong_base(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    sf = pytest.importorskip("safetensors.torch")
    from rastermoves import training as t, lora, special_training as st
    cache = tmp_path / "models"
    folder = t.create_dataset("portraits", cache)
    img = tmp_path / "fixture.png"
    Image.new("RGB", (16, 16), "blue").save(img)
    img.with_suffix(".txt").write_text("subject", encoding="utf-8")
    t.import_images("portraits", [img], cache)
    parent_id = "a" * 32
    parent = folder / "runs" / parent_id
    parent.mkdir()
    model_id = "sana-0.6b-512"
    options = t.TrainingOptions(model=model_id, steps=7, rank=1).__dict__.copy()
    options.pop("checkpoint_every")  # completed before recovery support
    for key in ("gradient_accumulation", "lr_schedule", "warmup_steps", "min_lr_ratio"):
        options.pop(key)
    identity = {"family": model_id, "mode": "generate", "repo_id": "fixture", "revision": "a" * 40}
    adapter = parent / "adapter.safetensors"
    sf.save_file(tensor_fixture(torch, model_id), str(adapter))
    record = {"dataset": "portraits", "run_id": parent_id, "status": "complete", "target": identity,
              "options": options, "adapter_size": adapter.stat().st_size,
              "adapter_sha256": hashlib.sha256(adapter.read_bytes()).hexdigest()}
    (parent / "run.json").write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(t, "target_identity", lambda *_a, **_k: identity)
    monkeypatch.setattr(lora, "inspect_lora", lambda path: SimpleNamespace(supports=lambda *_: True))
    def trainer(opts, items, output, *, progress, cancel, **_kwargs):
        assert opts.checkpoint_every == 25 and opts.rank == 1 and opts.steps == 2
        assert opts.gradient_accumulation == 1
        assert opts.lr_schedule == "constant" and opts.warmup_steps == 0
        net, wrappers = tiny(torch, "sana")
        gen = torch.Generator().manual_seed(opts.seed)
        data = cp.prepare_data(lambda: dataset(torch, "sana"), torch, progress, cancel)
        optimize(torch, "sana", net, wrappers, opts, data, gen, progress, cancel)
        sf.save_file(linear_lora.export_adapters(wrappers, "transformer"), str(output))
        return {"optimizer_steps": opts.steps}
    monkeypatch.setattr(st, "train_special_lora", trainer)
    ref = t.continue_dataset("portraits", parent_id, cache, steps=2, offline=True)
    child = json.loads((folder / "runs" / ref.split("/")[-1] / "run.json").read_text())
    assert child["total_optimizer_steps"] == 9
    assert child["continuation"]["prior_optimizer_steps"] == 7
    assert json.loads((parent / "run.json").read_text()) == record


def test_real_sd_peft_export_warm_start():
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    peft = pytest.importorskip("peft")
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft.utils import get_peft_model_state_dict

    def model():
        net = diffusers.UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4,
            layers_per_block=1, block_out_channels=(32,), down_block_types=("CrossAttnDownBlock2D",),
            up_block_types=("CrossAttnUpBlock2D",), cross_attention_dim=16, attention_head_dim=4)
        net.requires_grad_(False)
        net.add_adapter(peft.LoraConfig(r=2, lora_alpha=2, init_lora_weights="gaussian",
                                       target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
        return net

    parent, child = model(), model()
    with torch.no_grad():
        for p in params(parent):
            p.fill_(0.125)
    state = {f"unet.{k}": v.detach().clone() for k, v in
             convert_state_dict_to_diffusers(get_peft_model_state_dict(parent)).items()}
    tc.initialize(child, params(child), state, SimpleNamespace(model="sd15"), torch)
    reloaded = convert_state_dict_to_diffusers(get_peft_model_state_dict(child))
    assert set(state) == {f"unet.{k}" for k in reloaded}
    assert all(torch.equal(v, state[f"unet.{k}"]) for k, v in reloaded.items())
