"""No-download SDXL-Lightning training, recovery and adapter regression tests."""
from dataclasses import replace
from types import SimpleNamespace
import json

import pytest

from rastermoves import lightning as sl, lightning_training as lt, linear_lora, training_memory, training_checkpoint as cp
from rastermoves.errors import UpscaleError, DownloadCancelled
from rastermoves.training import TrainingOptions

MODELS = tuple(sl.LIGHTNING_MODELS)
TARGET = "down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q"


def noop(*args):
    pass


def tiny(torch):
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.down_blocks = torch.nn.ModuleList([torch.nn.Module()])
            block = self.down_blocks[0]
            block.attentions = torch.nn.ModuleList([torch.nn.Module()])
            block.attentions[0].transformer_blocks = torch.nn.ModuleList([torch.nn.Module()])
            tr = block.attentions[0].transformer_blocks[0]
            tr.attn1 = torch.nn.Module()
            tr.attn1.to_q = torch.nn.Linear(4, 4)
            tr.ff = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.SiLU(), torch.nn.Linear(4, 4))
            self.requires_grad_(False)
        def forward(self, sample, timestep, **kwargs):
            tr = self.down_blocks[0].attentions[0].transformer_blocks[0]
            x = sample.permute(0, 2, 3, 1)
            return (tr.ff(tr.attn1.to_q(x)).permute(0, 3, 1, 2),)
    return Tiny()


def data(torch):
    return [(torch.full((1, 4, 2, 2), i * 0.1), torch.ones(1, 3, 4), torch.ones(1, 4),
             torch.ones(1, 6), None, None) for i in (1, 2, 3)]


class Euler:
    config = SimpleNamespace(prediction_type="epsilon", timestep_spacing="trailing")
    def set_timesteps(self, n, device="cpu"):
        import torch
        self.timesteps = torch.arange(n, 0, -1, dtype=torch.float32) * 100 - 1
        self.sigmas = torch.arange(n, -1, -1, dtype=torch.float32) / 2


@pytest.mark.parametrize("model", MODELS)
def test_identity_and_adapter_header(model, tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors import safe_open
    from safetensors.torch import save_file
    target = sl.identity(model)
    assert target["inference_steps"] == sl.LIGHTNING_MODELS[model]
    assert target["unet_repo"] == sl.REPO and len(target["unet_sha256"]) == 64
    state = {f"unet.{TARGET}.lora_A.weight": torch.ones(2, 4),
             f"unet.{TARGET}.lora_B.weight": torch.ones(4, 2)}
    p = tmp_path / "weights.safetensors"
    meta = sl.metadata(model, target, "portrait", 10)
    save_file(state, str(p), metadata=meta)
    with safe_open(str(p), framework="pt") as r:
        assert sl.inspect_header(r, r.metadata()) == (model, [TARGET])
        wrong = {**target, "unet_sha256": "0" * 64}
        with pytest.raises(UpscaleError):
            sl.inspect_header(r, {**meta, "rastermoves.lightning_identity": json.dumps(wrong)})
    save_file({next(iter(state)): next(iter(state.values()))}, str(p), metadata=meta)
    with safe_open(str(p), framework="pt") as r:
        with pytest.raises(UpscaleError):
            sl.inspect_header(r, r.metadata())


@pytest.mark.parametrize("model", MODELS)
def test_schedule_and_noise(model):
    torch = pytest.importorskip("torch")
    grid = lt.transitions(Euler(), model, torch)
    assert len(grid) == sl.LIGHTNING_MODELS[model] and grid[-1][-1] == 0
    clean, noise = torch.tensor([1.]), torch.tensor([2.])
    sigma = torch.tensor(3.)
    assert torch.allclose(lt.noisy_input(clean, noise, sigma), torch.tensor([7 / 10**0.5]))
    fit, anchor = lt.losses(noise, noise + 1, noise, torch.tensor(2.), torch.tensor(4.), torch)
    assert fit.item() == 0 and anchor.item() == 1
    wrong = Euler(); wrong.config = SimpleNamespace(prediction_type="sample", timestep_spacing="trailing")
    with pytest.raises(UpscaleError):
        lt.transitions(wrong, model, torch)


def run(torch, model, wrappers, opts, dataset, generator, progress=noop):
    return lt.optimize(model, wrappers, dataset, [p for p in model.parameters() if p.requires_grad],
                       opts, lt.transitions(Euler(), opts.model, torch), torch, "cpu", torch.float32,
                       generator, progress, noop)


def fresh(torch):
    torch.manual_seed(123)
    root = tiny(torch)
    wrappers = linear_lora.install_trainable(root, 2, torch, is_target=sl.is_target)
    return root, wrappers


@pytest.mark.parametrize("model", MODELS)
def test_training_streaming_and_resume(model, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    options = TrainingOptions(model=model, rank=2, steps=4, gradient_accumulation=2,
                              lr_schedule="cosine", warmup_steps=1, checkpoint_every=1)
    dataset = data(torch)
    root, wrappers = fresh(torch)
    frozen = wrappers[TARGET].base.weight.detach().clone()
    g = torch.Generator().manual_seed(42)
    run(torch, root, wrappers, options, dataset, g)
    expected = linear_lora.export_adapters(wrappers, "unet")
    expected_rng = g.get_state()
    assert expected[f"unet.{TARGET}.lora_B.weight"].abs().sum() > 0
    assert torch.equal(frozen, wrappers[TARGET].base.weight)
    # Streaming uses the same frozen master and gradient path, here on CPU.
    stream, sw = fresh(torch)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (8*2**30, 8*2**30))
    # Select from the unwrapped base to match production staging order.
    raw = tiny(torch)
    names, report = training_memory.plan(raw, model, [TARGET], 2, torch, "cuda:0", torch.float32, "linear")
    assert TARGET in names and report["streamed_projections"] == 3
    training_memory.install(stream, names, sw, torch)
    run(torch, stream, sw, options, dataset, torch.Generator().manual_seed(42))
    for key, value in linear_lora.export_adapters(sw, "unet").items():
        torch.testing.assert_close(value, expected[key], rtol=1e-6, atol=1e-7)
    # A complete optimizer boundary can resume exactly, even with LR decay and
    # accumulation. This also tests the existing private safetensors format.
    interrupted, iw = fresh(torch)
    def stop(pct, message):
        if "Training SDXL Lightning" in message and pct == 50:
            raise DownloadCancelled("test interruption")
    with pytest.raises(DownloadCancelled):
        with cp.scope(tmp_path, "lightning-test", 1):
            cp.prepare_data(lambda: dataset, torch, noop, noop)
            run(torch, interrupted, iw, options, dataset, torch.Generator().manual_seed(42), stop)
    assert cp.peek(tmp_path / cp.STATE, "lightning-test")["step"] == 2
    resumed, rw = fresh(torch)
    generator = torch.Generator().manual_seed(999)
    with cp.scope(tmp_path, "lightning-test", 1, resumed=True):
        cached = cp.prepare_data(lambda: pytest.fail("re-encoded on resume"), torch, noop, noop)
        run(torch, resumed, rw, options, cached, generator)
    for key, value in linear_lora.export_adapters(rw, "unet").items():
        assert torch.equal(value, expected[key])
    assert torch.equal(generator.get_state(), expected_rng)
    # The same exported matrices warm-start a new continuation and can be
    # attached independently for inference, without changing the frozen base.
    from rastermoves.training_continuation import initialize
    child, cw = fresh(torch)
    initialize(child, [p for p in child.parameters() if p.requires_grad], expected, options, torch)
    for key, value in linear_lora.export_adapters(cw, "unet").items():
        assert torch.equal(value, expected[key])
    torch.manual_seed(123)
    inference = tiny(torch)
    weights = {}
    linear_lora.apply_adapter(inference, expected, [TARGET], 1.0, weights, torch, torch.float32,
                              component="unet", is_target=sl.is_target)
    x = torch.ones(1, 4, 2, 2)
    torch.testing.assert_close(inference(x, torch.ones(1))[0], root(x, torch.ones(1))[0])


@pytest.mark.parametrize("model", MODELS)
def test_optional_real_euler_schedule(model):
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    sched = diffusers.EulerDiscreteScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                                               timestep_spacing="trailing", prediction_type="epsilon")
    grid = lt.transitions(sched, model, torch)
    for t, sigma, _next in grid:
        x, eps = torch.tensor([1.]), torch.tensor([0.2])
        sched.set_timesteps(sl.LIGHTNING_MODELS[model], device="cpu")
        scaled = sched.scale_model_input(x + sigma * eps, torch.tensor(t))
        torch.testing.assert_close(scaled, lt.noisy_input(x, eps, torch.tensor(sigma)))


def test_recipe_public_integration():
    """Full-checkout test (no downloads): CLI defaults and exact model identity."""
    from rastermoves.diffusion import DiffusionOptions, MODELS as INFERENCE_MODELS
    from rastermoves.training import TRAINABLE, training_supported, target_identity
    from rastermoves.native_catalog import NATIVE_ONLY
    from rastermoves.lora import LoraSelection
    for model, n in sl.LIGHTNING_MODELS.items():
        assert model in TRAINABLE and model in INFERENCE_MODELS and model not in NATIVE_ONLY
        assert training_supported(model) and not training_supported(model, "edit")
        assert target_identity(model, None, "generate", offline=True) == sl.identity(model)
        opts = TrainingOptions(model=model, training_offload="linear").validate()
        assert opts.resolution == 512
        inference = DiffusionOptions(model=model, prompt="test").validate()
        assert inference.steps == n and inference.guidance == 0 and inference.effective_offload() == "sequential"
        for invalid in ({"steps": n+1}, {"guidance": 1}, {"backend": "sd.cpp"},
                        {"negative_prompt": "bad"}, {"loras": (LoraSelection("external.safetensors", 1),)}):
            with pytest.raises(UpscaleError):
                replace(inference, **invalid).validate()
