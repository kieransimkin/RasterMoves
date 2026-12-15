"""Packed GGUF host streaming for training the pinned FLUX.1/2 recipes.

The custom first-order backward re-materializes just the current projection.
It saves the packed CPU tensor, not a dense GPU weight or input activation.
The original Diffusers GGUF inference representation is never changed on disk.
"""
from __future__ import annotations

import re

from .errors import UpscaleError
from .training_memory import MODES, install as install_dense

# Qualify only the linear leaves actually called in the pinned Flux/Flux2
# transformer blocks. Leave embeddings, output, global modulation and any
# unknown or shared layers resident. The fused Klein QKV/MLP is included.
_BLOCK = re.compile(r"(?:transformer_blocks|single_transformer_blocks)\.\d+\."
                    r"(?:(?:attn|ff|ff_context|norm1|norm1_context|norm)\..+|proj_mlp|proj_out)\Z")


def _packed_bytes(tensor):
    return tensor.numel() * tensor.element_size()


def _quantized(layer, gguf_linear):
    return type(layer) is gguf_linear


def _check_quantized(layer, gguf_parameter):
    weight = layer.weight
    if (not isinstance(weight, gguf_parameter) or not hasattr(weight, "quant_type")
            or tuple(weight.quant_shape) != (layer.out_features, layer.in_features)
            or weight.element_size() != 1 or weight.requires_grad
            or (layer.bias is not None and (not layer.bias.is_floating_point()
                                            or hasattr(layer.bias, "quant_type")))):
        raise UpscaleError("Unexpected GGUF projection weight, bias or logical shape in FLUX training.")


def candidates(root, torch, gguf_linear, gguf_parameter):
    """Return distinct packed and dense, frozen, unhooked CPU linear leaves."""
    counts = {}
    for _, parameter in root.named_parameters(remove_duplicate=False):
        counts[id(parameter)] = counts.get(id(parameter), 0) + 1
    quantized, dense = {}, {}
    for name, layer in root.named_modules():
        if not _BLOCK.fullmatch(name) or type(layer) not in (torch.nn.Linear, gguf_linear):
            continue
        if (layer._forward_hooks or layer._forward_pre_hooks or layer._backward_hooks
                or layer._backward_pre_hooks or tuple(layer.children()) or tuple(layer.buffers())
                or any(p.requires_grad or p.device.type != "cpu" or counts[id(p)] != 1
                       for p in layer.parameters())):
            continue
        if _quantized(layer, gguf_linear):
            _check_quantized(layer, gguf_parameter)
            quantized[name] = layer
        elif layer.weight.is_floating_point() and not hasattr(layer.weight, "quant_type"):
            dense[name] = layer
    return quantized, dense


def plan(root, targets, rank, torch, device, dtype, mode, gguf_linear, gguf_parameter):
    """Account for packed bytes separately from transient dequantization.

    Like the dense planner this is a static estimate, not a fit guarantee.
    Quantized weight expansion uses logical matrix dimensions, not packed
    byte shapes. Activation/checkpoint, dequantization scratch and allocator
    workspace are deliberately excluded and must be measured on real hardware.
    """
    if mode not in MODES:
        raise UpscaleError("Choose training offload auto, none or linear.")
    if any(p.device.type != "cpu" or p.is_meta for p in root.parameters()):
        raise UpscaleError("FLUX training memory planning requires the frozen CPU transformer.")
    quantized, dense = candidates(root, torch, gguf_linear, gguf_parameter)
    all_quantized = [m for m in root.modules() if isinstance(m, gguf_linear)]
    if not all_quantized:
        raise UpscaleError("Expected a genuinely quantized GGUF transformer for FLUX training.")
    compute_bytes = torch.empty((), dtype=dtype).element_size()
    for layer in all_quantized:
        _check_quantized(layer, gguf_parameter)
    by_layer = {name: sum(_packed_bytes(p) for p in layer.parameters())
                for name, layer in {**quantized, **dense}.items()}
    streamed = sum(by_layer.values())
    packed = sum(by_layer[n] for n in quantized)
    base = sum(_packed_bytes(p) for p in root.parameters()) + sum(_packed_bytes(b) for b in root.buffers())
    # FP32 A/B, gradients, two AdamW moments. Model placement does not cast
    # quantized bytes or FP32 LoRA parameters.
    adapter = 16 * sum(rank * (root.get_submodule(n).in_features + root.get_submodule(n).out_features)
                       for n in targets)
    largest_dense = max((m.in_features * m.out_features * compute_bytes for m in all_quantized), default=0)
    # The resident path also needs a transient dequantized matrix. For host
    # streaming, account for packed transfer and dense expansion together.
    # Include the dense cast case even if the original checkpoint dtype differs.
    largest_streamed = max([largest_dense] + [
        by_layer[n] + m.in_features * m.out_features * compute_bytes
        for n, m in quantized.items()] + [
        max(by_layer[n], (m.in_features * m.out_features + (m.out_features if m.bias is not None else 0)) * compute_bytes)
        for n, m in dense.items()])
    free, total = torch.cuda.mem_get_info(device)
    resident_static = base + adapter
    reserve = min(2 * 2**30, total // 4)
    enabled = mode == "linear" or (mode == "auto" and resident_static + largest_dense + reserve > free
                                    and bool(quantized or dense))
    if enabled and not (quantized or dense):
        raise UpscaleError("No eligible frozen FLUX projections for training streaming.")
    minimum = resident_static - streamed + largest_streamed if enabled else resident_static + largest_dense
    if minimum > free:
        raise UpscaleError(f"FLUX training static GPU estimate {minimum / 2**30:.2f} GiB exceeds "
                           f"{free / 2**30:.2f} GiB free, before activations and dequantization workspace. "
                           "Try --training-offload linear, lower rank, or a smaller GGUF model/larger GPU.")
    report = {"training_offload_requested": mode, "training_offload": "linear" if enabled else "none",
              "resident_static_bytes": resident_static,
              "minimum_static_bytes": minimum,
              "streamed_frozen_bytes": streamed if enabled else 0,
              "streamed_gguf_bytes": packed if enabled else 0,
              "streamed_projections": len(by_layer) if enabled else 0,
              "streamed_gguf_projections": len(quantized) if enabled else 0,
              "largest_streamed_projection_bytes": largest_streamed if enabled else 0,
              "largest_dequantized_projection_bytes": largest_dense,
              "free_cuda_bytes_at_preflight": free, "total_cuda_bytes": total,
              "excludes_activations_and_workspace": True}
    return (tuple(quantized), tuple(dense), report) if enabled else ((), (), report)


def _host_gguf_type(torch, gguf_parameter, dequantize):
    """Build a training-only leaf using the pinned GGUF runtime."""
    from torch.autograd.function import once_differentiable

    def materialize(packed, quant_type, device, dtype):
        # Transfer the plain packed bytes, then explicitly reconstruct quant
        # metadata on the compute device. Do not rely on tensor subclass .to()
        # or cast the compressed bytes to BF16/FP32.
        local = gguf_parameter(packed.to(device=device), quant_type=quant_type)
        return dequantize(local).to(dtype=dtype)

    class HostGGUFFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inputs, packed, bias, quant_type, compute_dtype):
            device = inputs.device
            if torch.is_autocast_enabled(device.type):
                compute_dtype = torch.get_autocast_dtype(device.type)
            ctx.input_dtype = inputs.dtype
            ctx.compute_dtype = compute_dtype
            ctx.quant_type = quant_type
            ctx.save_for_backward(packed)  # plain packed CPU tensor, never dense
            with torch.autocast(device_type=device.type, enabled=False):
                weight = materialize(packed, quant_type, device, compute_dtype)
                b = None if bias is None else bias.to(device=device, dtype=compute_dtype)
                return torch.nn.functional.linear(inputs.to(compute_dtype), weight, b)

        @staticmethod
        @once_differentiable
        def backward(ctx, grad_output):
            if not ctx.needs_input_grad[0]:
                return None, None, None, None, None
            (packed,) = ctx.saved_tensors
            with torch.autocast(device_type=grad_output.device.type, enabled=False):
                weight = materialize(packed, ctx.quant_type, grad_output.device, ctx.compute_dtype)
                grad = torch.nn.functional.linear(grad_output.to(ctx.compute_dtype), weight.transpose(0, 1))
            return grad.to(ctx.input_dtype), None, None, None, None

    class FrozenHostGGUFLinear(torch.nn.Linear):
        def __init__(self, base):
            torch.nn.Module.__init__(self)
            self.in_features, self.out_features = base.in_features, base.out_features
            self.weight, self.bias = base.weight, base.bias
            self.compute_dtype = base.compute_dtype
            self.train(base.training)

        def _apply(self, fn, recurse=True):
            # Parent .to(cuda) leaves the registered packed CPU master intact.
            return self

        def forward(self, inputs):
            if (self.weight.device.type != "cpu" or self.weight.requires_grad
                    or (self.bias is not None and (self.bias.device.type != "cpu" or self.bias.requires_grad))):
                raise UpscaleError("Frozen GGUF projection has invalid placement or trainability.")
            return HostGGUFFunction.apply(inputs, self.weight.as_tensor(), self.bias,
                                          self.weight.quant_type, self.compute_dtype)

    return FrozenHostGGUFLinear


def install(root, quantized_names, dense_names, wrappers, torch, gguf_linear, gguf_parameter, dequantize):
    """Install CPU masters beneath any existing FP32 LoRA residual wrappers."""
    host_type = _host_gguf_type(torch, gguf_parameter, dequantize)
    pending = []
    for name in quantized_names:
        parent, _, attr = name.rpartition(".")
        owner = wrappers.get(name)
        if owner is None:
            owner = root.get_submodule(parent)
        else:
            attr = "base"
        base = getattr(owner, attr)
        if type(base) is not gguf_linear or any(p.device.type != "cpu" or p.requires_grad for p in base.parameters()):
            raise UpscaleError(f"Invalid frozen GGUF streaming target: {name}")
        _check_quantized(base, gguf_parameter)
        pending.append((owner, attr, host_type(base)))
    install_dense(root, dense_names, wrappers, torch)
    for owner, attr, layer in pending:
        setattr(owner, attr, layer)
