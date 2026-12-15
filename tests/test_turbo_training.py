"""No-download tests for the schedule-aware Z-Image Turbo LoRA recipe."""
from types import SimpleNamespace

import pytest

from rastermoves import linear_lora, special_training as st, turbo_training as turbo, training as t
from rastermoves.errors import DownloadCancelled, UpscaleError

TARGET = "layers.0.attention.to_q"


class FlowMatchEulerDiscreteScheduler:
    """Independent small fixture matching the publisher's static flow schedule."""
    def __init__(self, torch, **changes):
        self.torch = torch
        self.config = SimpleNamespace(**{"num_train_timesteps": 1000,
            "use_dynamic_shifting": False, "stochastic_sampling": False,
            "invert_sigmas": False, **changes})
        self.sigma_min = 0.001
        self.shift = 3.0

    def set_timesteps(self, n, device):
        x = self.torch.linspace(1, self.sigma_min, n, device=device)
        s = self.shift * x / (1 + (self.shift - 1) * x)
        self.timesteps = s * 1000
        self.sigmas = self.torch.cat((s, s.new_zeros(1)))


def tiny(torch):
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Module()])
            self.layers[0].attention = torch.nn.Module()
            self.layers[0].attention.to_q = torch.nn.Linear(4, 4, bias=False)
            self.calls = []

        def forward(self, images, time, embeds, return_dict):
            projection = self.get_submodule(TARGET)
            self.calls.append((time.detach().clone(), torch.is_grad_enabled(),
                               getattr(projection, "suspended", False)))
            assert len(embeds) == len(images)
            return ([projection(image.movedim(0, -1)).movedim(-1, 0) for image in images],)
    return Tiny()


def test_shifted_schedule_and_zero_length_step():
    torch = pytest.importorskip("torch")
    s = FlowMatchEulerDiscreteScheduler(torch)
    pairs = turbo.training_transitions(s, torch)
    expected = [3 * (1 - i / 8) / (1 + 2 * (1 - i / 8)) for i in range(9)]
    assert s.sigma_min == 0 and len(pairs) == 8
    for i, (hi, lo) in enumerate(pairs):
        assert hi == pytest.approx(expected[i])
        assert lo == pytest.approx(expected[i+1])
        assert hi > lo
    assert turbo.objective_record(pairs)["sigma_transitions"] == [list(x) for x in pairs]


@pytest.mark.parametrize("change", [{"use_dynamic_shifting": True}, {"stochastic_sampling": True},
                                     {"invert_sigmas": True}, {"num_train_timesteps": 999}])
def test_reject_wrong_schedule(change):
    torch = pytest.importorskip("torch")
    with pytest.raises(UpscaleError, match="static deterministic"):
        turbo.training_transitions(FlowMatchEulerDiscreteScheduler(torch, **change), torch)


def test_euler_anchor_math():
    torch = pytest.importorskip("torch")
    clean = torch.zeros(2, 4, 2, 2)
    noise = torch.ones_like(clean)
    velocity = noise * 2
    base = noise * 0.5
    sigma = torch.tensor([0.9, 0.3]).view(-1, 1, 1, 1)
    delta = torch.tensor([0.2, 0.1])
    norm = delta.square().mean()
    fit, anchor = turbo.update_losses(velocity, base, clean, noise, delta, norm, torch)
    x = sigma * noise
    expected = ((x-delta.view(-1,1,1,1)*velocity)-(x-delta.view(-1,1,1,1)*base)).square().mean()/norm
    assert fit.item() == pytest.approx(1.0)
    assert anchor.item() == pytest.approx(expected.item())
    assert turbo.update_losses(base, base, clean, noise, delta, norm, torch)[1].item() == 0


def test_optimizer_and_frozen_reference_weighted_reload():
    torch = pytest.importorskip("torch")
    torch.manual_seed(11)
    net = tiny(torch)
    original = {n: x.clone() for n, x in net.state_dict().items()}
    wrappers = linear_lora.install_trainable(net, 2, torch, is_target=lambda n: st.is_target(turbo.MODEL, n))
    parameters = [p for p in net.parameters() if p.requires_grad]
    clean = torch.randn(1, 4, 3, 3)
    embeds = [torch.randn(2, 4)]
    data = [(clean, embeds, None)]
    pairs = turbo.training_transitions(FlowMatchEulerDiscreteScheduler(torch), torch)
    opts = t.TrainingOptions(model=turbo.MODEL, rank=2, steps=4, learning_rate=0.01).validate()
    logs = []
    assert turbo.optimize_turbo(net, wrappers, data, parameters, opts, pairs, torch, "cpu", torch.float32,
        torch.Generator().manual_seed(8), lambda *a: logs.append(a), lambda: None) == 4
    assert len(logs) == 4 and logs[-1][0] == 100 and "Euler anchor" in logs[-1][1]
    assert len(net.calls) == 8
    for reference, student in zip(net.calls[::2], net.calls[1::2]):
        assert reference[1:] == (False, True) and student[1:] == (True, False)
        assert torch.equal(reference[0], student[0])
    assert torch.equal(wrappers[TARGET].base.weight, original[TARGET + ".weight"])
    assert wrappers[TARGET].base.weight.grad is None
    assert not wrappers[TARGET].suspended
    state = linear_lora.export_adapters(wrappers, "transformer")
    assert torch.count_nonzero(state[f"transformer.{TARGET}.lora_B.weight"])
    fresh = tiny(torch)
    fresh.load_state_dict(original)
    sigma = torch.tensor([0.5])
    with torch.no_grad():
        base = turbo.predict_velocity(fresh, clean, sigma, embeds, torch)
        adapted = turbo.predict_velocity(net, clean, sigma, embeds, torch)
        loaded = {}
        for weight in (0.25, 0.5):
            linear_lora.apply_adapter(fresh, state, [TARGET], weight, loaded, torch, torch.float32,
                component="transformer", is_target=lambda n: st.is_target(turbo.MODEL, n))
        result = turbo.predict_velocity(fresh, clean, sigma, embeds, torch)
    assert torch.allclose(result, base + 0.75 * (adapted-base), atol=1e-6)
    assert net.calls[-1][0].item() == pytest.approx(0.5)


def test_cancellation_restores_reference_state():
    torch = pytest.importorskip("torch")
    net = tiny(torch)
    wrappers = linear_lora.install_trainable(net, 2, torch, is_target=lambda n: st.is_target(turbo.MODEL, n))
    opts = t.TrainingOptions(model=turbo.MODEL, rank=2, steps=2)
    params = [p for p in net.parameters() if p.requires_grad]
    before = [p.detach().clone() for p in params]
    calls = 0
    def cancel():
        nonlocal calls
        calls += 1
        if calls == 2:
            raise DownloadCancelled("stop")
    with pytest.raises(DownloadCancelled):
        turbo.optimize_turbo(net, wrappers, [(torch.randn(1,4,2,2), [torch.ones(2,4)], None)],
            params, opts, ((1.0, 0.0),), torch, "cpu", torch.float32,
            torch.Generator().manual_seed(1), lambda *a: None, cancel)
    assert all(not w.suspended for w in wrappers.values())
    assert all(torch.equal(p, old) for p, old in zip(params, before))


def test_memory_preflight_counts_optimizer_and_reports_limit(monkeypatch):
    torch = pytest.importorskip("torch")
    model = tiny(torch)
    # 16 BF16 weights (32 bytes), 16 rank-2 FP32 adapter params times 16 bytes.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1000, 2000))
    record = turbo.check_training_memory(model, [TARGET], 2, torch, "cuda:0", torch.bfloat16)
    assert record["minimum_static_bytes"] == 288
    assert record["excludes_activations_and_workspace"]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (287, 2000))
    with pytest.raises(UpscaleError, match="before activations"):
        turbo.check_training_memory(model, [TARGET], 2, torch, "cuda:0", torch.bfloat16)


def test_real_diffusers_schedule_and_tiny_model():
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    scheduler = diffusers.FlowMatchEulerDiscreteScheduler(shift=3.0, use_dynamic_shifting=False)
    pairs = turbo.training_transitions(scheduler, torch)
    assert len(pairs) == 8
    model = diffusers.ZImageTransformer2DModel(in_channels=4, dim=32, n_layers=1,
        n_refiner_layers=1, n_heads=1, n_kv_heads=1, cap_feat_dim=16,
        axes_dims=[8,12,12], axes_lens=[64,64,64])
    wrappers = linear_lora.install_trainable(model, 2, torch, is_target=lambda n: st.is_target(turbo.MODEL, n))
    model.enable_gradient_checkpointing()
    params = [p for p in model.parameters() if p.requires_grad]
    opts = t.TrainingOptions(model=turbo.MODEL, rank=2, steps=1)
    turbo.optimize_turbo(model, wrappers, [(torch.randn(1,4,4,4), [torch.randn(32,16)], None)],
        params, opts, pairs, torch, "cpu", torch.float32, torch.Generator().manual_seed(1), lambda *a: None, lambda: None)
    assert any(torch.count_nonzero(x) for n,x in linear_lora.export_adapters(wrappers,"transformer").items()
               if n.endswith("lora_B.weight"))
