"""No-download tests for SANA Sprint scheduler-aware captioned LoRAs."""
import math
from types import SimpleNamespace

import pytest

from rastermoves import linear_lora, special_training as st, sprint_training as sprint, training as t
from rastermoves.errors import DownloadCancelled, UpscaleError


TARGET = "transformer_blocks.0.attn1.to_q"


def tiny(torch):
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(guidance_embeds=True, guidance_embeds_scale=0.1)
            self.transformer_blocks = torch.nn.ModuleList([torch.nn.Module()])
            self.transformer_blocks[0].attn1 = torch.nn.Module()
            self.transformer_blocks[0].attn1.to_q = torch.nn.Linear(4, 4, bias=False)
            self.last = None

        def forward(self, hidden_states, timestep, encoder_hidden_states, encoder_attention_mask, guidance, return_dict):
            self.last = (hidden_states.detach(), timestep.detach(), guidance.detach(), torch.is_grad_enabled())
            assert encoder_attention_mask.shape == encoder_hidden_states.shape[:2]
            return (self.get_submodule(TARGET)(hidden_states.movedim(1, -1)).movedim(-1, 1),)
    return Tiny()


@pytest.mark.parametrize("steps", (1, 2, 3, 4))
def test_training_angles_cover_fast_schedule(steps):
    kwargs = sprint.inference_schedule(steps)
    assert kwargs["max_timesteps"] == math.pi / 2
    if steps == 2:
        assert kwargs["intermediate_timesteps"] == 1.3
        expected = [math.pi / 2, 1.3]
    else:
        assert kwargs["intermediate_timesteps"] is None
        expected = [math.pi / 2 * (steps - i) / steps for i in range(steps)]
    assert all(any(abs(a - b) < 1e-7 for b in sprint.training_angles()) for a in expected)


@pytest.mark.parametrize("steps", (0, 5, True, 2.5))
def test_invalid_schedule(steps):
    with pytest.raises(UpscaleError, match="one to four"):
        sprint.inference_schedule(steps)


def test_endpoint_matches_official_scheduler_equations():
    torch = pytest.importorskip("torch")
    net = tiny(torch)
    torch.manual_seed(4)
    sample = torch.randn(4, 4, 2, 2)
    theta = torch.tensor([0., math.pi / 8, 1.3, math.pi / 2])
    embeds, mask = torch.ones(4, 3, 4), torch.ones(4, 3)
    x0 = sprint.predict_endpoint(net, sample, theta, embeds, mask, torch.float32, torch)
    fm, u, guide, _ = net.last
    assert torch.allclose(u, theta.sin() / (theta.cos().clamp_min(0) + theta.sin()))
    assert torch.allclose(guide, torch.full((4,), 0.45))
    # Independently compute the original pipeline + SCMScheduler transform,
    # including sigma_data, rather than testing the simplified formula against itself.
    s = u.reshape(-1, 1, 1, 1)
    q = s.square() + (1 - s).square()
    raw = net.get_submodule(TARGET)(fm.movedim(1, -1)).movedim(-1, 1)
    sigma_data = 0.5
    velocity = ((1 - 2 * s) * fm + q * raw) / q.sqrt() * sigma_data
    angle = theta.reshape(-1, 1, 1, 1)
    expected = (angle.cos() * (sample * sigma_data) - angle.sin() * velocity) / sigma_data
    assert torch.allclose(x0, expected, atol=1e-6)
    assert torch.equal(x0[0], sample[0])
    assert torch.allclose(sprint.noisy_sample(sample, sample * 2, theta)[-1], sample[-1] * 2)


def test_sprint_caption_signature_and_pipeline_validation():
    class SCMScheduler:
        config = SimpleNamespace(prediction_type="trigflow", sigma_data=0.5)

    class Pipe:
        scheduler = SCMScheduler()
        transformer = SimpleNamespace(config=SimpleNamespace(guidance_embeds=True, guidance_embeds_scale=0.1))

        def __call__(self, *, clean_caption=False, complex_human_instruction=("template",)):
            pass

        def encode_prompt(self, prompt, *, device, clean_caption, complex_human_instruction):
            assert (prompt, device, clean_caption, complex_human_instruction) == ("portrait", "cpu", False, ("template",))
            return "embeds", "mask"

    pipe = Pipe()
    sprint.validate_pipeline(pipe)
    assert sprint.encode_prompt(pipe, "portrait") == ("embeds", "mask")
    pipe.scheduler = SimpleNamespace(config=SimpleNamespace(prediction_type="epsilon", sigma_data=0.5))
    with pytest.raises(UpscaleError, match="TrigFlow"):
        sprint.validate_pipeline(pipe)
    pipe.scheduler = SCMScheduler()
    pipe.transformer.config.guidance_embeds = False
    with pytest.raises(UpscaleError, match="embedded-guidance"):
        sprint.validate_pipeline(pipe)


def train_tiny(torch, model):
    torch.manual_seed(7)
    net = tiny(torch)
    base = {name: value.detach().clone() for name, value in net.state_dict().items()}
    wrappers = linear_lora.install_trainable(net, 2, torch, is_target=lambda name: st.is_target(model, name))
    params = [p for p in net.parameters() if p.requires_grad]
    data = [(torch.randn(1, 4, 3, 3), torch.ones(1, 3, 4), torch.ones(1, 3))]
    opts = t.TrainingOptions(model=model, rank=2, steps=4, learning_rate=0.01)
    assert opts.validate() is opts
    logs = []
    assert sprint.optimize_sprint(net, wrappers, data, params, opts, torch, "cpu", torch.float32,
        torch.Generator().manual_seed(8), lambda *args: logs.append(args), lambda: None) == 4
    assert logs[-1][0] == 100 and "consistency" in logs[-1][1] and "anchor" in logs[-1][1]
    assert torch.equal(wrappers[TARGET].base.weight, base[TARGET + ".weight"])
    assert wrappers[TARGET].base.weight.grad is None
    assert not wrappers[TARGET].suspended
    state = linear_lora.export_adapters(wrappers, "transformer")
    assert torch.count_nonzero(state[f"transformer.{TARGET}.lora_B.weight"])
    return net, wrappers, base, state, data, opts


@pytest.mark.parametrize("model", sprint.SPRINT_MODELS)
def test_real_optimizer_frozen_anchor_and_weighted_reload(model):
    torch = pytest.importorskip("torch")
    net, wrappers, base, state, data, opts = train_tiny(torch, model)
    clean, embeds, mask = data[0]
    angles = torch.tensor([1.3])
    fresh = tiny(torch)
    fresh.load_state_dict(base)
    reference = sprint.predict_endpoint(fresh, clean, angles, embeds, mask, torch.float32, torch)
    trained = sprint.predict_endpoint(net, clean, angles, embeds, mask, torch.float32, torch)
    assert not torch.allclose(trained, reference)
    with pytest.raises(RuntimeError, match="interrupted"):
        with linear_lora.suspend_adapters(wrappers):
            assert torch.equal(sprint.predict_endpoint(net, clean, angles, embeds, mask, torch.float32, torch), reference)
            with linear_lora.suspend_adapters(wrappers):
                assert wrappers[TARGET].suspended
            assert wrappers[TARGET].suspended
            raise RuntimeError("interrupted")
    assert not wrappers[TARGET].suspended
    assert torch.equal(sprint.predict_endpoint(net, clean, angles, embeds, mask, torch.float32, torch), trained)
    loaded = {}
    for weight in (0.25, 0.75):
        linear_lora.apply_adapter(fresh, state, [TARGET], weight, loaded, torch, torch.float32,
                                  component="transformer", is_target=lambda n: st.is_target(model, n))
    assert torch.allclose(sprint.predict_endpoint(fresh, clean, angles, embeds, mask, torch.float32, torch), trained, atol=1e-6)
    # Cancel specifically between detached reference and student passes.
    count = 0
    def cancel():
        nonlocal count
        count += 1
        if count == 2:
            raise DownloadCancelled("stop")
    with pytest.raises(DownloadCancelled):
        sprint.optimize_sprint(net, wrappers, data, [p for p in net.parameters() if p.requires_grad], opts,
            torch, "cpu", torch.float32, torch.Generator().manual_seed(1), lambda *_: None, cancel)
    assert not wrappers[TARGET].suspended


def test_pinned_scm_scheduler_integration():
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    for steps in range(1, 5):
        scheduler = diffusers.SCMScheduler()
        scheduler.set_timesteps(steps, device="cpu", **sprint.inference_schedule(steps))
        assert len(scheduler.timesteps) == steps + 1
        assert scheduler.timesteps[-1].item() == 0
        assert all(any(abs(t.item() - a) < 1e-6 for a in sprint.training_angles()) for t in scheduler.timesteps[:-1])


def test_pinned_sana_guidance_tiny_transformer():
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    net = diffusers.SanaTransformer2DModel(in_channels=4, out_channels=4, num_attention_heads=2,
        attention_head_dim=8, num_layers=1, num_cross_attention_heads=2,
        cross_attention_head_dim=8, cross_attention_dim=16, caption_channels=16,
        sample_size=4, guidance_embeds=True, guidance_embeds_scale=0.1)
    model = sprint.SPRINT_MODELS[0]
    wrappers = linear_lora.install_trainable(net, 2, torch, is_target=lambda name: st.is_target(model, name))
    net.enable_gradient_checkpointing()
    data = [(torch.randn(1, 4, 4, 4), torch.randn(1, 4, 16), torch.ones(1, 4))]
    sprint.optimize_sprint(net, wrappers, data, [p for p in net.parameters() if p.requires_grad],
        t.TrainingOptions(model=model, rank=2, steps=1), torch, "cpu", torch.float32,
        torch.Generator().manual_seed(7), lambda *_: None, lambda: None)
    assert any(torch.count_nonzero(value).item() for key, value in linear_lora.export_adapters(wrappers, "transformer").items()
               if key.endswith("lora_B.weight"))
