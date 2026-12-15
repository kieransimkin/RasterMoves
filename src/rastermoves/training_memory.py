"""Training-only host streaming of frozen dense projections.

Unlike inference offload hooks, each custom autograd linear saves only the
CPU master weight and explicitly reloads it for its input gradient. Ordinary
trainable LoRA leaves stay on the compute device. No base weight is optimized,
quantized, fused or written to disk. This is a first-order, synchronous path.
"""
from __future__ import annotations

import re
from .errors import UpscaleError

MODES = ("auto", "none", "linear")
# Only qualify ordinary dense projections inside known transformer blocks.
# Leave embeddings, patch convolutions, timestep networks, normalization and
# architecture-specific parameters resident. Never stream arbitrary subclasses.
_Z_BLOCK = re.compile(r"(?:layers|noise_refiner|context_refiner)\.\d+\.(?:attention|feed_forward|adaLN_modulation)\..+")
_DIT_BLOCK = re.compile(r"transformer_blocks\.\d+\.(?:attn1|attn2|ff)\..+")
_SD35_BLOCK = re.compile(r"transformer_blocks\.\d+\.(?:attn|attn2|ff|ff_context|norm1|norm1_context)\..+")
_WAN_BLOCK = re.compile(r"blocks\.\d+\.(?:attn1|attn2|ffn)\..+")
# AnimateDiff's motion transformers are frozen, including their temporal
# attention/MLP weights. Stream their ordinary linear projections, but do not
# add temporal LoRAs. Convolutions and time embeddings remain resident.
_MOTION_BLOCK = re.compile(r"(?:down_blocks\.\d+|mid_block|up_blocks\.\d+)\."
                           r"(?:attentions|motion_modules)\.\d+\."
                           r"(?:transformer_blocks\.\d+\.(?:attn1|attn2|ff)\..+|proj_in|proj_out)")


def candidates(root, model, torch):
    from .lightning import LIGHTNING_MODELS
    if model.startswith("z-image-"):
        pattern = _Z_BLOCK
    elif model.startswith(("sana-", "pixart-")) or model == "ltx-2b-095":
        pattern = _DIT_BLOCK
    elif model == "sd35-medium-diffusers":
        pattern = _SD35_BLOCK
    elif model == "wan21-1.3b":
        pattern = _WAN_BLOCK
    elif model == "animatediff-lightning-4step" or model in LIGHTNING_MODELS:
        pattern = _MOTION_BLOCK
    else:
        raise UpscaleError("Frozen-linear training streaming is not qualified for this model.")
    result = {}
    # Do not stream shared weights/modules: the same parameter could be used
    # directly elsewhere in the model. The approved recipes have no such ties.
    counts = {}
    for _, p in root.named_parameters(remove_duplicate=False):
        counts[id(p)] = counts.get(id(p), 0) + 1
    for name, layer in root.named_modules():
        if (type(layer) is torch.nn.Linear and pattern.fullmatch(name)
                and layer.weight.device.type == "cpu" and layer.weight.is_floating_point()
                and all(not p.requires_grad and counts[id(p)] == 1 for p in layer.parameters())
                and not layer._forward_hooks and not layer._forward_pre_hooks
                and not layer._backward_hooks
                and not hasattr(layer, "_hf_hook")
                and "forward" not in layer.__dict__):
            result[name] = layer
    return result


def _bytes(tensor, compute_bytes):
    return tensor.numel() * (compute_bytes if tensor.is_floating_point() else tensor.element_size())


def plan(root, model, targets, rank, torch, device, dtype, mode, *, preserve_dtype=False):
    """Estimate static GPU lower bounds, not activation/allocator fit guarantees.

    Video loaders can intentionally keep sensitive resident weights/buffers
    in FP32. Count their actual storage rather than assuming a global cast.
    Only projections already at the training dtype may be streamed on that path.
    """
    if mode not in MODES:
        raise UpscaleError("Choose training offload auto, none or linear.")
    compute_bytes = torch.empty((), dtype=dtype).element_size()
    layers = candidates(root, model, torch)
    if preserve_dtype:
        layers = {name: layer for name, layer in layers.items()
                  if all(p.dtype == dtype for p in layer.parameters())}
    def storage_bytes(tensor):
        return tensor.numel() * tensor.element_size() if preserve_dtype else _bytes(tensor, compute_bytes)
    by_layer = {name: sum(storage_bytes(p) for p in layer.parameters())
                for name, layer in layers.items()}
    streamed = sum(by_layer.values())
    largest = max(by_layer.values(), default=0)
    base = sum(storage_bytes(p) for p in root.parameters()) + sum(
        storage_bytes(b) for b in root.buffers())
    # FP32 A/B, gradients, and two AdamW moments. Optimizer workspaces and
    # checkpointed activations are extra; the largest live projection is extra.
    adapter = 16 * sum(rank * (root.get_submodule(n).in_features + root.get_submodule(n).out_features)
                       for n in targets)
    free, total = torch.cuda.mem_get_info(device)
    resident_min = base + adapter
    # Leave headroom for activations whenever possible. This is only a heuristic;
    # actual memory and speed must be measured on the target CUDA hardware.
    reserve = min(2 * 2**30, total // 4)
    enabled = mode == "linear" or (mode == "auto" and resident_min + reserve > free and bool(layers))
    if enabled and not layers:
        raise UpscaleError("No eligible frozen dense projections for training streaming.")
    minimum = resident_min - streamed + largest if enabled else resident_min
    if minimum > free:
        raise UpscaleError(f"Training static GPU lower bound {minimum / 2**30:.2f} GiB exceeds "
                           f"{free / 2**30:.2f} GiB free, before activations. "
                           "Try --training-offload linear, lower rank, or a smaller model/larger GPU.")
    report = {"training_offload_requested": mode, "training_offload": "linear" if enabled else "none",
              "resident_static_bytes": resident_min, "minimum_static_bytes": minimum,
              "streamed_frozen_bytes": streamed if enabled else 0,
              "largest_streamed_projection_bytes": largest if enabled else 0,
              "streamed_projections": len(layers) if enabled else 0,
              "free_cuda_bytes_at_preflight": free, "total_cuda_bytes": total,
              "excludes_activations_and_workspace": True}
    return tuple(layers) if enabled else (), report


def install(root, names, wrappers, torch):
    """Replace frozen dense leaves on CPU, then caller can move the rest to CUDA.

    Registered CPU parameters remain visible in state_dict/named_parameters;
    the training-only leaf intentionally ignores parent .to() calls. Only the
    current projection is materialized on the input's device, never saved there.
    This is not an inference representation and must not be exported as a model.
    """
    from torch.autograd.function import once_differentiable

    class HostLinearFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inputs, weight, bias):
            device = inputs.device
            compute_dtype = inputs.dtype
            if inputs.dtype != torch.float64 and torch.is_autocast_enabled(device.type):
                compute_dtype = torch.get_autocast_dtype(device.type)
            ctx.input_dtype = inputs.dtype
            ctx.compute_dtype = compute_dtype
            ctx.save_for_backward(weight)  # CPU only; no input activation needed
            with torch.autocast(device_type=device.type, enabled=False):
                w = weight.to(device=device, dtype=compute_dtype)
                b = None if bias is None else bias.to(device=device, dtype=compute_dtype)
                return torch.nn.functional.linear(inputs.to(compute_dtype), w, b)

        @staticmethod
        @once_differentiable
        def backward(ctx, grad_output):
            if not ctx.needs_input_grad[0]:
                return None, None, None
            (weight,) = ctx.saved_tensors
            with torch.autocast(device_type=grad_output.device.type, enabled=False):
                w = weight.to(device=grad_output.device, dtype=ctx.compute_dtype)
                grad = torch.nn.functional.linear(grad_output.to(ctx.compute_dtype), w.transpose(0, 1))
            return grad.to(ctx.input_dtype), None, None

    class FrozenHostLinear(torch.nn.Linear):
        def __init__(self, base):
            # Reuse the registered parameters, without initializing another copy.
            torch.nn.Module.__init__(self)
            self.in_features, self.out_features = base.in_features, base.out_features
            self.weight, self.bias = base.weight, base.bias
            self.train(base.training)

        def _apply(self, fn, recurse=True):
            # The enclosing denoiser moves only the ordinary leaves. Master
            # weights remain CPU and retain their explicitly prepared dtype.
            return self

        def forward(self, inputs):
            if self.weight.device.type != "cpu" or self.weight.requires_grad or (
                    self.bias is not None and self.bias.requires_grad):
                raise UpscaleError("Frozen host projection has invalid placement or trainability.")
            return HostLinearFunction.apply(inputs, self.weight, self.bias)

    # Validate everything before changing any layer. Adapter wrappers hold the
    # original projection under .base; their A/B leaves must not be streamed.
    pending = []
    for name in names:
        wrapper = wrappers.get(name)
        parent, _, attr = name.rpartition(".")
        owner = wrapper if wrapper is not None else root.get_submodule(parent)
        attr = "base" if wrapper is not None else attr
        base = getattr(owner, attr)
        if (type(base) is not torch.nn.Linear or any(
                p.device.type != "cpu" or p.requires_grad for p in base.parameters())):
            raise UpscaleError(f"Invalid frozen linear streaming target: {name}")
        pending.append((owner, attr, base))
    for owner, attr, base in pending:
        setattr(owner, attr, FrozenHostLinear(base))
