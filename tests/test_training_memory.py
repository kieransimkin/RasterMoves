"""No-download numerical checks for the host-streamed training backend."""
from copy import deepcopy

import pytest

from rastermoves import linear_lora, training_memory as tm
from rastermoves.errors import UpscaleError

MODEL = "z-image-turbo-diffusers"
TARGET = "layers.0.attention.to_q"
FEED = "layers.0.feed_forward.w1"


def toy(torch):
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Module()])
            self.layers[0].attention = torch.nn.Module()
            self.layers[0].attention.to_q = torch.nn.Linear(8, 16)
            self.layers[0].feed_forward = torch.nn.Module()
            self.layers[0].feed_forward.w1 = torch.nn.Linear(16, 8, bias=False)
            self.output = torch.nn.Linear(8, 8)

        def forward(self, x):
            return self.output(self.layers[0].feed_forward.w1(
                input=self.layers[0].attention.to_q(x).tanh()))

    return Net().requires_grad_(False)


def setup_models(torch, device="cpu", dtype=None):
    dtype = dtype or torch.float32
    base = toy(torch).to(dtype=dtype)
    resident, streamed = deepcopy(base), deepcopy(base)
    is_target = lambda name: name == TARGET
    torch.manual_seed(72)
    rw = linear_lora.install_trainable(resident, 2, torch, is_target=is_target)
    torch.manual_seed(72)
    sw = linear_lora.install_trainable(streamed, 2, torch, is_target=is_target)
    # Nonzero B tests gradients through both low-rank matrices and the frozen
    # projection following the trainable one.
    with torch.no_grad():
        rw[TARGET].pairs[0][1].weight.fill_(0.03)
        sw[TARGET].pairs[0][1].weight.copy_(rw[TARGET].pairs[0][1].weight)
    tm.install(streamed, [TARGET, FEED], sw, torch)
    resident.to(device=device)
    streamed.to(device=device)
    return resident, streamed, rw, sw


@pytest.mark.parametrize("checkpointed", [False, True])
@pytest.mark.parametrize("shape", [(3, 8), (2, 3, 8)])
def test_equivalent_forward_backward_and_frozen_state(checkpointed, shape):
    torch = pytest.importorskip("torch")
    from torch.utils.checkpoint import checkpoint
    resident, streamed, rw, sw = setup_models(torch)
    snapshots = {name: p.detach().clone() for name, p in streamed.named_parameters() if not p.requires_grad}
    x = torch.randn(shape, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    def run(model, data):
        return checkpoint(model, data, use_reentrant=False) if checkpointed else model(data)
    a, b = run(resident, x), run(streamed, y)
    torch.testing.assert_close(a, b)
    a.square().mean().backward()
    b.square().mean().backward()
    torch.testing.assert_close(x.grad, y.grad)
    for left, right in zip(rw[TARGET].pairs[0].parameters(), sw[TARGET].pairs[0].parameters()):
        torch.testing.assert_close(left.grad, right.grad)
        assert torch.count_nonzero(right.grad)
    # Exercise an actual optimizer step and confirm exact frozen bytes.
    opt = torch.optim.AdamW([p for p in streamed.parameters() if p.requires_grad], lr=.01)
    opt.step()
    for name, p in streamed.named_parameters():
        if name in snapshots:
            assert p.grad is None and torch.equal(p, snapshots[name])
    assert sw[TARGET].base.weight.device.type == "cpu"
    assert streamed.get_submodule(FEED).weight.device.type == "cpu"
    with torch.no_grad(), linear_lora.suspend_adapters(sw):
        result = streamed(y)
    with torch.no_grad(), linear_lora.suspend_adapters(rw):
        torch.testing.assert_close(result, resident(x))


def test_autocast_preserves_input_gradient_dtype():
    torch = pytest.importorskip("torch")
    resident, streamed, rw, sw = setup_models(torch, dtype=torch.bfloat16)
    x = torch.randn(2, 3, 8, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        a, b = resident(x), streamed(y)
    assert a.dtype == b.dtype == torch.bfloat16
    torch.testing.assert_close(a, b)
    a.float().square().mean().backward()
    b.float().square().mean().backward()
    assert y.grad.dtype == torch.float32
    torch.testing.assert_close(x.grad, y.grad, atol=2e-4, rtol=.03)
    for a, b in zip(rw[TARGET].pairs[0].parameters(), sw[TARGET].pairs[0].parameters()):
        assert b.dtype == torch.float32
        torch.testing.assert_close(a.grad, b.grad, atol=2e-4, rtol=.03)


def test_plan_selects_only_eligible_frozen_projections(monkeypatch):
    torch = pytest.importorskip("torch")
    net = toy(torch)
    assert set(tm.candidates(net, MODEL, torch)) == {TARGET, FEED}
    # Base in BF16: 144+128+72 params = 688 bytes; adapter: 48 FP32
    # parameters * 16 bytes = 768. Streaming saves 544 bytes and needs 288
    # transient bytes for the largest projection, for a 1200-byte bound.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (10000, 20000))
    names, record = tm.plan(net, MODEL, [TARGET], 2, torch, "cuda:0", torch.bfloat16, "auto")
    assert names == () and record["resident_static_bytes"] == 1456
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (1300, 2000))
    names, record = tm.plan(net, MODEL, [TARGET], 2, torch, "cuda:0", torch.bfloat16, "auto")
    assert set(names) == {TARGET, FEED}
    assert record["minimum_static_bytes"] == 1200
    assert record["streamed_frozen_bytes"] == 544
    assert record["excludes_activations_and_workspace"]
    with pytest.raises(UpscaleError, match="before activations"):
        tm.plan(net, MODEL, [TARGET], 2, torch, "cuda:0", torch.bfloat16, "none")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (1199, 2000))
    with pytest.raises(UpscaleError, match="before activations"):
        tm.plan(net, MODEL, [TARGET], 2, torch, "cuda:0", torch.bfloat16, "linear")


def test_tied_weights_and_hooks_are_not_streamed():
    torch = pytest.importorskip("torch")
    net = toy(torch)
    net.alias = net.get_submodule(TARGET)
    handle = net.get_submodule(FEED).register_forward_hook(lambda *a: None)
    try:
        assert not tm.candidates(net, MODEL, torch)
    finally:
        handle.remove()
    assert set(tm.candidates(net, MODEL, torch)) == {FEED}


def test_training_options_guard():
    from rastermoves.training import TrainingOptions
    assert TrainingOptions(model=MODEL, training_offload="linear").validate().training_offload == "linear"
    assert TrainingOptions().validate().training_offload == "auto"
    with pytest.raises(UpscaleError, match="Frozen-linear training streaming is supported for"):
        TrainingOptions(model="sd15", training_offload="linear").validate()
    with pytest.raises(UpscaleError, match="Choose training offload"):
        TrainingOptions(training_offload="bad").validate()


def test_cuda_streaming_really_keeps_master_on_cpu_and_updates_adapters():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 CUDA hardware required")
    device = "cuda:0"
    resident, streamed, rw, sw = setup_models(torch, device=device, dtype=torch.bfloat16)
    assert sw[TARGET].base.weight.device.type == "cpu"
    assert sw[TARGET].pairs[0][0].weight.device.type == "cuda"
    assert streamed.output.weight.device.type == "cuda"
    x = torch.randn(2, 3, 8, device=device, dtype=torch.bfloat16, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    saved = []
    def pack(t):
        saved.append((t.device.type, t.data_ptr()))
        return t
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a = resident(x)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            b = streamed(y)
    torch.testing.assert_close(a, b, atol=.01, rtol=.02)
    a.float().square().mean().backward()
    b.float().square().mean().backward()
    torch.testing.assert_close(x.grad, y.grad, atol=.002, rtol=.05)
    for a, b in zip(rw[TARGET].pairs[0].parameters(), sw[TARGET].pairs[0].parameters()):
        torch.testing.assert_close(a.grad, b.grad, atol=.002, rtol=.05)
    assert ("cpu", sw[TARGET].base.weight.data_ptr()) in saved
    assert sw[TARGET].base.weight.grad is None


def test_tiny_real_z_image_checkpoint_backward():
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    from rastermoves import special_training as st, turbo_training as turbo
    model = diffusers.ZImageTransformer2DModel(in_channels=4, dim=32, n_layers=1,
        n_refiner_layers=1, n_heads=1, n_kv_heads=1, cap_feat_dim=16,
        axes_dims=[8,12,12], axes_lens=[64,64,64]).requires_grad_(False)
    names = list(tm.candidates(model, MODEL, torch))
    assert names
    wrappers = linear_lora.install_trainable(model, 2, torch, is_target=lambda n: st.is_target(MODEL, n))
    tm.install(model, names, wrappers, torch)
    model.enable_gradient_checkpointing()
    sigma = torch.tensor([.4])
    result = turbo.predict_velocity(model, torch.randn(1,4,4,4), sigma, [torch.randn(32,16)], torch)
    result.float().square().mean().backward()
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in model.parameters() if p.requires_grad)


def test_checkpoint_with_frozen_latent_inputs():
    torch = pytest.importorskip("torch")
    from torch.utils.checkpoint import checkpoint
    resident, streamed, rw, sw = setup_models(torch)
    # The real latent/text inputs are cached, not trainable. Non-reentrant
    # checkpoint replay must still produce gradients for adapter parameters.
    latent = torch.randn(2, 3, 8)
    a = checkpoint(resident, latent, use_reentrant=False)
    b = checkpoint(streamed, latent, use_reentrant=False)
    torch.testing.assert_close(a, b)
    a.square().mean().backward()
    b.square().mean().backward()
    for left, right in zip(rw[TARGET].pairs[0].parameters(), sw[TARGET].pairs[0].parameters()):
        assert right.grad is not None and torch.count_nonzero(right.grad)
        torch.testing.assert_close(left.grad, right.grad)


def test_cuda_allocated_frozen_weights_are_not_resident():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 CUDA hardware required")
    device = "cuda:0"
    base = torch.nn.Sequential(*[torch.nn.Linear(1024, 1024, bias=False, dtype=torch.bfloat16)
                                 for _ in range(4)]).requires_grad_(False)
    resident, streamed = deepcopy(base), deepcopy(base)
    # Use a leaf-only fixture for allocation accounting, independent of model
    # discovery: streamed base weights must never become resident GPU params.
    tm.install(streamed, [str(i) for i in range(4)], {}, torch)
    before = torch.cuda.memory_allocated(device)
    resident.to(device)
    resident_bytes = torch.cuda.memory_allocated(device) - before
    before = torch.cuda.memory_allocated(device)
    streamed.to(device)
    assert torch.cuda.memory_allocated(device) == before
    assert resident_bytes >= 4 * 1024 * 1024 * 2
    x = torch.randn(1, 1024, device=device, dtype=torch.bfloat16, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    a, b = resident(x), streamed(y)
    torch.testing.assert_close(a, b, atol=.01, rtol=.02)
    a.float().sum().backward()
    b.float().sum().backward()
    torch.testing.assert_close(x.grad, y.grad, atol=.01, rtol=.02)
    assert all(p.device.type == "cpu" and p.grad is None for p in streamed.parameters())
