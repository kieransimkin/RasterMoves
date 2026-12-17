"""Download-free packed FLUX host-streaming, with optional real GGUF tests."""
from types import SimpleNamespace

import pytest

from rastermoves import flux_training as ft, flux_training_memory as fm
from rastermoves.errors import UpscaleError

Q = "transformer_blocks.0.attn.to_q"
MLP = "single_transformer_blocks.0.attn.to_qkv_mlp_proj"
DENSE = "single_transformer_blocks.0.proj_out"


def synthetic_backend(torch):
    # A small packed four-bit fixture, NOT an implementation of Q5_K. It
    # exercises transfer, metadata reconstruction and autograd without importing
    # Diffusers. Separate tests below exercise the actual pinned GGUF decoder.
    class Packed(torch.nn.Parameter):
        def __new__(cls, raw, quant_type="fixture"):
            result = torch.Tensor._make_subclass(cls, raw, False)
            result.quant_type = quant_type
            result.quant_shape = (raw.shape[0], raw.shape[1] * 2)
            return result

        def as_tensor(self):
            return torch.Tensor._make_subclass(torch.Tensor, self, False)

    def decode(weight):
        assert weight.quant_type == "fixture"
        raw = weight.as_tensor()
        return torch.stack((raw & 15, raw >> 4), dim=-1).flatten(1).float() / 16 - .5

    class PackedLinear(torch.nn.Linear):
        def __init__(self, inputs, outputs, bias=True, compute_dtype=torch.float32):
            super().__init__(inputs, outputs, bias=bias, dtype=compute_dtype)
            raw = torch.randint(0, 256, (outputs, inputs // 2), dtype=torch.uint8)
            self.weight = Packed(raw)
            self.compute_dtype = compute_dtype
            self.requires_grad_(False)

        def forward(self, x):
            return torch.nn.functional.linear(x, decode(self.weight).to(self.compute_dtype), self.bias)

    return PackedLinear, Packed, decode


def make_toy(torch, layer, dtype):
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = torch.nn.ModuleList([torch.nn.Module()])
            self.transformer_blocks[0].attn = torch.nn.Module()
            self.transformer_blocks[0].attn.to_q = layer(32, 32, compute_dtype=dtype)
            self.single_transformer_blocks = torch.nn.ModuleList([torch.nn.Module()])
            self.single_transformer_blocks[0].attn = torch.nn.Module()
            self.single_transformer_blocks[0].attn.to_qkv_mlp_proj = layer(32, 64, compute_dtype=dtype)
            self.single_transformer_blocks[0].proj_out = torch.nn.Linear(64, 32, dtype=dtype)
            self.output = torch.nn.Linear(32, 32, dtype=dtype)
            self.requires_grad_(False)

        def forward(self, x):
            x = self.transformer_blocks[0].attn.to_q(x).tanh()
            x = self.single_transformer_blocks[0].attn.to_qkv_mlp_proj(x)
            return self.output(self.single_transformer_blocks[0].proj_out(x))

    return Toy()


@pytest.mark.parametrize("checkpointed", [False, True])
@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_packed_forward_gradients_and_optimizer(checkpointed, dtype_name):
    torch = pytest.importorskip("torch")
    from torch.utils.checkpoint import checkpoint
    layer, packed, decode = synthetic_backend(torch)
    dtype = getattr(torch, dtype_name)
    torch.manual_seed(123)
    resident = make_toy(torch, layer, dtype)
    torch.manual_seed(123)
    streamed = make_toy(torch, layer, dtype)
    torch.manual_seed(124)
    rw = ft.install_trainable_loras(resident, 2, torch)
    torch.manual_seed(124)
    sw = ft.install_trainable_loras(streamed, 2, torch)
    assert set(sw) == set(rw) == {Q, MLP}
    for name in sw:
        with torch.no_grad():
            rw[name].pairs[0][1].weight.fill_(.03)
            sw[name].pairs[0][1].weight.fill_(.03)
    frozen = {name: wrapper.base.weight.as_tensor().clone() for name, wrapper in sw.items()}
    fm.install(streamed, (Q, MLP), (DENSE,), sw, torch, layer, packed, decode)
    streamed.to(device="cpu")
    x = torch.randn(2, 3, 32, dtype=dtype, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    run = lambda model, inp: checkpoint(model, inp, use_reentrant=False) if checkpointed else model(inp)
    a, b = run(resident, x), run(streamed, y)
    torch.testing.assert_close(a, b)
    a.float().square().mean().backward()
    b.float().square().mean().backward()
    torch.testing.assert_close(x.grad, y.grad)
    for name in sw:
        for left, right in zip(rw[name].pairs[0].parameters(), sw[name].pairs[0].parameters()):
            torch.testing.assert_close(left.grad, right.grad)
            assert torch.count_nonzero(right.grad)
        assert sw[name].base.weight.grad is None
        assert sw[name].base.weight.device.type == "cpu"
    opt = torch.optim.AdamW([p for p in streamed.parameters() if p.requires_grad], lr=.01)
    opt.step()
    for name, wrapper in sw.items():
        assert torch.equal(wrapper.base.weight.as_tensor(), frozen[name])
        assert wrapper.base.weight.quant_type == "fixture"
    state = ft.export_loras(sw)
    # Inference loader uses the existing unmodified format and fresh base.
    torch.manual_seed(123)
    reloaded = make_toy(torch, layer, dtype)
    ft.apply_adapter_tensors(reloaded, state, tuple(sw), 1., {}, torch, torch.float32)
    torch.testing.assert_close(reloaded(y), streamed(y))


def test_saved_weight_is_packed_not_materialized():
    torch = pytest.importorskip("torch")
    layer, packed, decode = synthetic_backend(torch)
    net = make_toy(torch, layer, torch.float32)
    master = net.get_submodule(Q).weight
    raw_ptr = master.as_tensor().data_ptr()
    fm.install(net, (Q,), (), {}, torch, layer, packed, decode)
    saved = []
    x = torch.randn(3, 32, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(
            lambda t: saved.append((t.device.type, t.dtype, t.shape, t.data_ptr())) or t, lambda t: t):
        y = net.get_submodule(Q)(x)
    assert saved == [("cpu", torch.uint8, (32, 16), raw_ptr)]
    y.sum().backward()
    assert x.grad is not None
    assert master.grad is None


def test_planner_distinguishes_packed_and_logical_bytes(monkeypatch):
    torch = pytest.importorskip("torch")
    layer, packed, _ = synthetic_backend(torch)
    net = make_toy(torch, layer, torch.bfloat16)
    quant, dense = fm.candidates(net, torch, layer, packed)
    assert set(quant) == {Q, MLP} and set(dense) == {DENSE}
    by_layer = lambda m: sum(p.numel() * p.element_size() for p in m.parameters())
    streamed = sum(by_layer(m) for m in (*quant.values(), *dense.values()))
    gguf = sum(by_layer(m) for m in quant.values())
    base = sum(p.numel() * p.element_size() for p in net.parameters())
    adapter = 16 * 2 * ((32 + 32) + (32 + 64))
    largest = 64 * 32 * 2
    transient = by_layer(quant[MLP]) + largest
    lower = base + adapter - streamed + transient
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (lower + 32, 100000))
    q, d, record = fm.plan(net, (Q, MLP), 2, torch, "cuda:0", torch.bfloat16, "auto", layer, packed)
    assert set(q) == {Q, MLP} and set(d) == {DENSE}
    assert record["streamed_gguf_bytes"] == gguf
    assert record["streamed_frozen_bytes"] == streamed
    assert record["largest_dequantized_projection_bytes"] == largest
    assert record["minimum_static_bytes"] == lower
    with pytest.raises(UpscaleError, match="before activations"):
        fm.plan(net, (Q, MLP), 2, torch, "cuda:0", torch.bfloat16, "none", layer, packed)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (lower - 1, 100000))
    with pytest.raises(UpscaleError, match="before activations"):
        fm.plan(net, (Q, MLP), 2, torch, "cuda:0", torch.bfloat16, "linear", layer, packed)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (10**9, 10**9))
    q, d, record = fm.plan(net, (Q, MLP), 2, torch, "cuda:0", torch.bfloat16, "auto", layer, packed)
    assert q == d == () and record["training_offload"] == "none"


def test_alias_hook_and_invalid_shape_guards():
    torch = pytest.importorskip("torch")
    layer, packed, decode = synthetic_backend(torch)
    net = make_toy(torch, layer, torch.float32)
    net.alias = net.get_submodule(Q)
    h = net.get_submodule(MLP).register_forward_hook(lambda *a: None)
    try:
        q, d = fm.candidates(net, torch, layer, packed)
        assert not q and set(d) == {DENSE}
    finally:
        h.remove()
    q, _ = fm.candidates(net, torch, layer, packed)
    assert set(q) == {MLP}
    net.get_submodule(MLP).weight.quant_shape = (64, 64)
    with pytest.raises(UpscaleError, match="logical shape"):
        fm.install(net, (MLP,), (), {}, torch, layer, packed, decode)


def test_training_offload_guard_all_flux_models():
    from rastermoves.training import TrainingOptions
    from rastermoves.flux import FLUX_MODELS, KONTEXT_MODEL
    for name in FLUX_MODELS:
        assert TrainingOptions(model=name, mode="edit" if name == KONTEXT_MODEL else "generate",
                               training_offload="linear").validate().training_offload == "linear"
    with pytest.raises(UpscaleError, match="Frozen-linear training streaming is supported for"):
        TrainingOptions(model="sd15", training_offload="linear").validate()


def real_gguf_backend():
    pytest.importorskip("diffusers")
    gguf = pytest.importorskip("gguf")
    from diffusers.quantizers.gguf.utils import GGUFLinear, GGUFParameter, dequantize_gguf_tensor
    return gguf, GGUFLinear, GGUFParameter, dequantize_gguf_tensor


def real_projection(torch, gguf, cls, param, quantization, dtype):
    # Build valid small packed rows with finite half scales, no model download.
    kind = getattr(gguf.GGMLQuantizationType, quantization)
    block, size = gguf.GGML_QUANT_SIZES[kind]
    raw = torch.randint(0, 16, (4, size), dtype=torch.uint8)
    raw[:, :2] = torch.tensor([.03125], dtype=torch.float16).view(torch.uint8)
    if quantization == "Q5_K":
        raw[:, 2:4] = 0  # dmin
    projection = cls(block, 4, bias=True, compute_dtype=dtype)
    projection.weight = param(raw, quant_type=kind)
    projection.bias.data = projection.bias.data.to(dtype)
    projection.requires_grad_(False)
    return projection, raw


@pytest.mark.parametrize("quantization", ["Q8_0", "Q5_K"])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_real_pinned_gguf_projection(quantization, device):
    torch = pytest.importorskip("torch")
    if device.startswith("cuda") and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        pytest.skip("BF16 CUDA hardware required")
    gguf, cls, param, decode = real_gguf_backend()
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    projection, raw = real_projection(torch, gguf, cls, param, quantization, dtype)
    master = projection.weight
    host = fm._host_gguf_type(torch, param, decode)(projection).to(device=device)
    assert host.weight.device.type == "cpu"
    x = torch.randn(2, projection.in_features, device=device, dtype=dtype, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    dense = decode(master).to(device=device, dtype=dtype)
    expected = torch.nn.functional.linear(x, dense, projection.bias.to(device))
    actual = host(y)
    torch.testing.assert_close(expected, actual, rtol=.01, atol=.01)
    expected.float().square().mean().backward()
    actual.float().square().mean().backward()
    torch.testing.assert_close(x.grad, y.grad, rtol=.02, atol=.005)
    assert host.weight.grad is None and torch.equal(host.weight.as_tensor(), raw)
    assert host.weight.quant_type == master.quant_type
