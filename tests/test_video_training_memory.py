"""Video frozen-weight streaming: no pretrained model downloads."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from rastermoves import training_memory as tm, video_training as vt
from rastermoves.errors import UpscaleError
from rastermoves.training import TrainingOptions

MODELS = (vt.WAN, vt.LTX, vt.LIGHTNING)


def paths(model):
    if model == vt.WAN:
        return "blocks.0.attn1.to_q", "blocks.0.ffn.net.0.proj"
    if model == vt.LTX:
        return "transformer_blocks.0.attn1.to_q", "transformer_blocks.0.ff.net.0.proj"
    return ("down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q",
            "mid_block.motion_modules.0.transformer_blocks.0.attn1.to_q")


def toy(torch, model, dtype=None):
    nn = torch.nn
    target, frozen = paths(model)

    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            for path, inp, out in ((target, 4, 8), (frozen, 8, 4)):
                owner = self
                parts = path.split(".")
                for part in parts[:-1]:
                    if part not in owner._modules:
                        owner.add_module(part, nn.Module())
                    owner = owner._modules[part]
                owner.add_module(parts[-1], nn.Linear(inp, out, dtype=dtype))
            self.output = nn.Linear(4, 4, dtype=dtype)

        def forward(self, sample=None, timestep=None, encoder_hidden_states=None,
                    return_dict=False, hidden_states=None, **kwargs):
            value = sample if hidden_states is None else hidden_states
            return (self.output(self.get_submodule(frozen)(
                self.get_submodule(target)(value).tanh())),)

    return Toy().requires_grad_(False)


@pytest.mark.parametrize("model", MODELS)
def test_video_memory_plans(model, monkeypatch):
    torch = pytest.importorskip("torch")
    net = toy(torch, model)
    target, frozen = paths(model)
    assert set(tm.candidates(net, model, torch)) == {target, frozen}
    assert vt.is_target(model, target)
    assert not vt.is_target(model, frozen)
    assert TrainingOptions(model=model, training_offload="linear").validate().training_offload == "linear"
    # Two eligible matrices (40 and 36 scalars), plus 20 resident output
    # scalars, BF16 compute; FP32 A/B + gradient + two Adam moments.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (4096, 8192))
    names, resident = tm.plan(net, model, [target], 2, torch, "cuda:0", torch.bfloat16, "auto")
    assert names == () and resident["resident_static_bytes"] == 2 * 96 + 16 * 24
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (520, 1000))
    names, streamed = tm.plan(net, model, [target], 2, torch, "cuda:0", torch.bfloat16, "auto")
    assert set(names) == {target, frozen}
    assert streamed["streamed_frozen_bytes"] == 152
    assert streamed["minimum_static_bytes"] == 504
    assert streamed["excludes_activations_and_workspace"]
    with pytest.raises(UpscaleError, match="before activations"):
        tm.plan(net, model, [target], 2, torch, "cuda:0", torch.bfloat16, "none")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (503, 1000))
    with pytest.raises(UpscaleError, match="before activations"):
        tm.plan(net, model, [target], 2, torch, "cuda:0", torch.bfloat16, "linear")


@pytest.mark.parametrize("model", MODELS)
def test_streamed_video_optimizer_and_reload(model):
    torch = pytest.importorskip("torch")
    target, frozen = paths(model)
    base = toy(torch, model)
    resident, streamed = deepcopy(base), deepcopy(base)
    torch.manual_seed(72)
    rw = vt.install_trainable(resident, model, 2, torch)
    torch.manual_seed(72)
    sw = vt.install_trainable(streamed, model, 2, torch)
    tm.install(streamed, (target, frozen), sw, torch)
    # Both A and B must receive gradients; use a nonzero initial B.
    with torch.no_grad():
        rw[target].pairs[0][1].weight.fill_(.03)
        sw[target].pairs[0][1].weight.fill_(.03)
    options = TrainingOptions(model=model, steps=3, rank=2, learning_rate=.001)
    clean, embed = torch.randn(1, 2, 4), torch.randn(1, 3, 4)
    mask = torch.ones(1, 3)

    class Scheduler:
        config = SimpleNamespace(num_train_timesteps=1000, prediction_type="epsilon")

        def add_noise(self, clean, noise, t):
            return clean + noise

    for net in (resident, streamed):
        parameters = [p for p in net.parameters() if p.requires_grad]
        assert len(parameters) == 2
        gen = torch.Generator().manual_seed(42)
        assert vt.optimize_video(net, [(clean, embed, mask, (1, 1, 2))], parameters,
                                 options, torch, "cpu", torch.float32, gen,
                                 lambda *_: None, lambda: None,
                                 scheduler=Scheduler(), rope=(1., 1., 1.)) == 3
    a, b = vt.export_adapters(rw, model), vt.export_adapters(sw, model)
    assert a.keys() == b.keys()
    for key in a:
        torch.testing.assert_close(a[key], b[key])
    assert torch.count_nonzero(b[next(k for k in b if k.endswith("lora_B.weight"))])
    for name in (target, frozen):
        weight = sw[name].base.weight if name in sw else streamed.get_submodule(name).weight
        assert weight.grad is None and torch.equal(weight, base.get_submodule(name).weight)
    fresh = deepcopy(base)
    loaded = {}
    for weight in (.2, .8):
        vt.apply_adapter(fresh, model, b, [target], weight, loaded, torch, torch.float32)
    torch.testing.assert_close(fresh(clean)[0], streamed(clean)[0], atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("model", MODELS)
def test_checkpoint_replay_and_input_gradient(model):
    torch = pytest.importorskip("torch")
    from torch.utils.checkpoint import checkpoint
    target, frozen = paths(model)
    base = toy(torch, model)
    resident, streamed = deepcopy(base), deepcopy(base)
    torch.manual_seed(17)
    rw = vt.install_trainable(resident, model, 2, torch)
    torch.manual_seed(17)
    sw = vt.install_trainable(streamed, model, 2, torch)
    tm.install(streamed, (target, frozen), sw, torch)
    x = torch.randn(2, 3, 4, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    a = checkpoint(lambda value: resident(value)[0], x, use_reentrant=False)
    b = checkpoint(lambda value: streamed(value)[0], y, use_reentrant=False)
    torch.testing.assert_close(a, b)
    a.square().mean().backward()
    b.square().mean().backward()
    torch.testing.assert_close(x.grad, y.grad)
    for left, right in zip(rw[target].pairs[0].parameters(), sw[target].pairs[0].parameters()):
        torch.testing.assert_close(left.grad, right.grad)


def test_video_plan_preserves_fp32_sensitive_weights(monkeypatch):
    torch = pytest.importorskip("torch")
    net = toy(torch, vt.WAN, dtype=torch.bfloat16)
    target, frozen = paths(vt.WAN)
    net.get_submodule(frozen).float()  # a precision-sensitive projection
    net.output.float()
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (4096, 8192))
    names, record = tm.plan(net, vt.WAN, [target], 2, torch, "cuda:0", torch.bfloat16,
                            "linear", preserve_dtype=True)
    assert names == (target,)
    assert record["streamed_frozen_bytes"] == 80
    assert record["resident_static_bytes"] == 80 + 4 * (36 + 20) + 16 * 24
    assert net.get_submodule(frozen).weight.dtype == torch.float32


def test_video_candidates_reject_custom_or_hooked_linear():
    torch = pytest.importorskip("torch")
    net = toy(torch, vt.WAN)
    target, frozen = paths(vt.WAN)
    a = net.get_submodule(target)
    b = net.get_submodule(frozen)
    a._hf_hook = object()
    b.forward = b.forward
    assert not tm.candidates(net, vt.WAN, torch)


@pytest.mark.parametrize("model", MODELS)
def test_video_cuda_streaming_placement(model):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 CUDA hardware required")
    target, frozen = paths(model)
    net = toy(torch, model, dtype=torch.bfloat16)
    names = tuple(tm.candidates(net, model, torch))
    wrappers = vt.install_trainable(net, model, 2, torch)
    tm.install(net, names, wrappers, torch)
    net.to(device="cuda:0")
    assert wrappers[target].base.weight.device.type == "cpu"
    assert net.get_submodule(frozen).weight.device.type == "cpu"
    assert net.output.weight.device.type == "cuda"
    params = [p for p in net.parameters() if p.requires_grad]
    assert all(p.device.type == "cuda" and p.dtype == torch.float32 for p in params)
    x = torch.randn(1, 4, 4, device="cuda:0", dtype=torch.bfloat16, requires_grad=True)
    result, = net(x)
    result.float().square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in params)
    assert wrappers[target].base.weight.grad is None


@pytest.mark.parametrize("model", MODELS)
def test_tiny_pinned_diffusers_video_backward(model):
    """Check actual module paths and checkpointing without fetching weights."""
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    if model == vt.WAN:
        net = diffusers.WanTransformer3DModel(patch_size=(1, 2, 2), num_attention_heads=1,
            attention_head_dim=32, in_channels=4, out_channels=4, text_dim=16,
            freq_dim=16, ffn_dim=64, num_layers=1, rope_max_seq_len=16)
        args = {"hidden_states": torch.randn(1, 4, 2, 4, 4), "timestep": torch.tensor([500.]),
                "encoder_hidden_states": torch.randn(1, 4, 16), "return_dict": False}
    elif model == vt.LTX:
        net = diffusers.LTXVideoTransformer3DModel(in_channels=4, out_channels=4,
            num_attention_heads=1, attention_head_dim=24, cross_attention_dim=24,
            caption_channels=16, num_layers=1)
        args = {"hidden_states": torch.randn(1, 8, 4), "timestep": torch.tensor([500.]),
                "encoder_hidden_states": torch.randn(1, 4, 16), "encoder_attention_mask": torch.ones(1, 4),
                "num_frames": 2, "height": 2, "width": 2, "rope_interpolation_scale": (1., 1., 1.),
                "return_dict": False}
    else:
        net = diffusers.UNetMotionModel(sample_size=8, in_channels=4, out_channels=4,
            down_block_types=("CrossAttnDownBlockMotion",), up_block_types=("CrossAttnUpBlockMotion",),
            block_out_channels=(32,), layers_per_block=1, cross_attention_dim=16,
            num_attention_heads=4, motion_num_attention_heads=4, norm_num_groups=4)
        args = {"sample": torch.randn(1, 4, 2, 8, 8), "timestep": torch.tensor([500]),
                "encoder_hidden_states": torch.randn(2, 4, 16), "return_dict": False}
    net.requires_grad_(False)
    names = tuple(tm.candidates(net, model, torch))
    assert names and any(vt.is_target(model, name) for name in names)
    if model == vt.LIGHTNING:
        assert any(".motion_modules." in name for name in names)
    wrappers = vt.install_trainable(net, model, 2, torch)
    tm.install(net, names, wrappers, torch)
    net.enable_gradient_checkpointing()
    net.train()
    result = net(**args)[0]
    result.float().square().mean().backward()
    assert any(p.grad is not None and torch.count_nonzero(p.grad)
               for p in net.parameters() if p.requires_grad)
