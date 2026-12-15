"""Weighted rank=alpha linear residuals for denoisers without a PEFT loader.

Keep the original projection as a registered frozen child. Adapters are separate
leaves so Accelerate CPU offload can stage them alongside the base. This module
never imports Torch at dataset-discovery time or merges weights into a base.
"""
from __future__ import annotations

import math
from contextlib import contextmanager

from .errors import UpscaleError


def _wrapper(torch, base):
    class Residual(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            self.pairs = torch.nn.ModuleList()
            self.scales = []
            self.suspended = False
            self.in_features = base.in_features
            self.out_features = base.out_features

        @property
        def weight(self):
            return self.base.weight

        @property
        def bias(self):
            return self.base.bias

        def forward(self, inputs):
            result = self.base(inputs)
            if self.suspended:
                return result
            for pair, scale in zip(self.pairs, self.scales):
                residual = pair[1](pair[0](inputs.to(dtype=pair[0].weight.dtype)))
                result = result + residual.to(result.dtype) * scale
            return result
    return Residual()


def _pair(torch, base, rank, dtype):
    pair = torch.nn.ModuleList([
        torch.nn.Linear(base.in_features, rank, bias=False, device=base.weight.device, dtype=dtype),
        torch.nn.Linear(rank, base.out_features, bias=False, device=base.weight.device, dtype=dtype),
    ])
    torch.nn.init.normal_(pair[0].weight, std=1 / rank)
    torch.nn.init.zeros_(pair[1].weight)
    return pair


def _replace(root, name, module):
    parent, _, child = name.rpartition(".")
    setattr(root.get_submodule(parent), child, module)


def install_trainable(root, rank, torch, *, is_target):
    if type(rank) is not int or not 1 <= rank <= 128:
        raise UpscaleError("LoRA rank must be 1–128.")
    root.requires_grad_(False)
    wrappers = {}
    for name, base in list(root.named_modules()):
        if isinstance(base, torch.nn.Linear) and is_target(name):
            wrapper = _wrapper(torch, base)
            wrapper.pairs.append(_pair(torch, base, rank, torch.float32))
            wrapper.scales.append(1.0)  # alpha = rank
            _replace(root, name, wrapper)
            wrappers[name] = wrapper
    if not wrappers:
        raise UpscaleError("No compatible attention projections in the denoiser.")
    return wrappers


def export_adapters(wrappers, component):
    prefix = component
    state = {}
    for name, wrapper in wrappers.items():
        for index, suffix in enumerate(("lora_A.weight", "lora_B.weight")):
            state[f"{prefix}.{name}.{suffix}"] = wrapper.pairs[0][index].weight.detach().float().cpu().contiguous()
    return state


def apply_adapter(root, tensors, names, weight, wrappers, torch, dtype, *, component, is_target):
    """Add validated weighted residuals before any inference offload hooks."""
    if (not math.isfinite(weight) or not names or len(set(names)) != len(names)
            or len(tensors) != 2 * len(names)):
        raise UpscaleError("Invalid adapter weight or tensor count.")
    pending = []
    for name in names:
        if not is_target(name):
            raise UpscaleError(f"Invalid adapter projection: {name}")
        try:
            base = wrappers.get(name) or root.get_submodule(name)
            stem = f"{component}.{name}"
            a, b = tensors[stem + ".lora_A.weight"], tensors[stem + ".lora_B.weight"]
        except (AttributeError, KeyError) as exc:
            raise UpscaleError(f"Adapter target does not exist: {name}") from exc
        if ((name not in wrappers and not isinstance(base, torch.nn.Linear))
                or a.ndim != 2 or b.ndim != 2 or not 1 <= a.shape[0] <= 128
                or a.shape != (a.shape[0], base.in_features) or b.shape != (base.out_features, a.shape[0])
                or not a.is_floating_point() or not b.is_floating_point()
                or not torch.isfinite(a).all() or not torch.isfinite(b).all()):
            raise UpscaleError(f"Invalid adapter tensor: {name}")
        # Fail rather than overflowing a trained FP32 matrix into inference dtype.
        a, b = a.to(dtype=dtype), b.to(dtype=dtype)
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise UpscaleError(f"Adapter exceeds inference precision: {name}")
        pending.append((name, base, a, b))
    for name, base, a, b in pending:
        if name not in wrappers:
            wrappers[name] = _wrapper(torch, base)
            _replace(root, name, wrappers[name])
        wrapper = wrappers[name]
        pair = _pair(torch, wrapper.base, a.shape[0], dtype)
        with torch.no_grad():
            pair[0].weight.copy_(a)
            pair[1].weight.copy_(b)
        pair.requires_grad_(False).eval()
        wrapper.pairs.append(pair)
        wrapper.scales.append(weight)


@contextmanager
def suspend_adapters(wrappers):
    """Temporarily expose the frozen base, without copying its tensors.

    Restore prior state even on cancellation, and allow nested use. Call only
    for detached reference predictions, before the checkpointed student forward.
    """
    saved = [(wrapper, wrapper.suspended) for wrapper in wrappers.values()]
    try:
        for wrapper, _ in saved:
            wrapper.suspended = True
        yield
    finally:
        for wrapper, suspended in saved:
            wrapper.suspended = suspended
