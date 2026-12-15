"""Warm-start a fresh training stage from a completed, checksum-bound LoRA.

Only the learned A/B matrices are carried forward. A new optimizer, RNG
sequence and encoded dataset belong to the child run. The parent is read-only.
"""
from __future__ import annotations

import hashlib
import re

from .errors import UpscaleError

METHOD = "weights-only-fresh-adamw-v1"
_RESIDUAL = re.compile(r"(.+)\.pairs\.0\.([01])\.weight\Z")
_PEFT = re.compile(r"(.+)\.lora_([AB])(?:\.default)?\.weight\Z")
_SAVED = re.compile(r"(.+)\.lora_([AB])\.weight\Z")
_SD = re.compile(r"(.+)\.lora\.(down|up)\.weight\Z")


def read_parent(path, record, cancel):
    """Hash the very bytes we deserialize, rather than a separate file read."""
    from safetensors.torch import load

    if path.is_symlink() or not path.is_file():
        raise UpscaleError("Completed parent adapter is missing or unsafe.")
    size, expected = record.get("adapter_size"), record.get("adapter_sha256")
    if (type(size) is not int or size <= 0 or not isinstance(expected, str)
            or not re.fullmatch(r"[0-9a-f]{64}", expected)):
        raise UpscaleError("Completed parent has no valid adapter checksum or size.")
    before = path.stat()
    if before.st_size != size:
        raise UpscaleError("Completed parent adapter size changed.")
    digest = hashlib.sha256()
    # No pickle or arbitrary code, and never open a parent for writing.
    chunks = []
    with path.open("rb") as stream:
        remaining = size
        while remaining:
            cancel()
            block = stream.read(min(1024 * 1024, remaining))
            if not block:
                raise UpscaleError("Completed parent adapter was truncated.")
            chunks.append(block)
            digest.update(block)
            remaining -= len(block)
        if stream.read(1):
            raise UpscaleError("Completed parent adapter grew during reading.")
    after = path.stat()
    if (path.is_symlink() or digest.hexdigest() != expected
            or (before.st_size, before.st_mtime_ns, before.st_ino)
            != (after.st_size, after.st_mtime_ns, after.st_ino)):
        raise UpscaleError("Completed parent adapter checksum changed; refusing continuation.")
    cancel()
    raw = b"".join(chunks)
    del chunks
    try:
        return load(raw)
    except Exception as exc:
        raise UpscaleError(f"Cannot read completed parent adapter: {exc}") from exc


def _live_key(name, component):
    match = _RESIDUAL.fullmatch(name)
    if match:
        path, index = match.groups()
        return f"{component}.{path}.lora_{'AB'[int(index)]}.weight"
    match = _PEFT.fullmatch(name)
    if match:
        path, letter = match.groups()
        return f"{component}.{path}.lora_{letter}.weight"
    raise UpscaleError(f"Unsupported trainable parameter for continuation: {name}")


def _saved_key(name, component, sd):
    prefix = component + "."
    if not name.startswith(prefix):
        raise UpscaleError(f"Unexpected parent adapter component: {name}")
    match = _SAVED.fullmatch(name)
    if match:
        return name
    # SD1.5/SDXL save through Diffusers' conversion utility, which maps
    # PEFT to the established .lora.down/.lora.up suffixes for attention.
    match = _SD.fullmatch(name) if sd else None
    if match:
        path, direction = match.groups()
        return f"{path}.lora_{'A' if direction == 'down' else 'B'}.weight"
    raise UpscaleError(f"Unsupported completed adapter tensor: {name}")


def initialize(model, parameters, tensors, options, torch):
    """Map exported A/B keys to already-installed trainable leaves.

    PEFT and RasterMoves residual leaves use different live names but the
    same rank=alpha matrices. This also supports changing placement between
    those implementations when the exact projection inventory still matches.
    Validate the entire mapping before copying any values.
    """
    from .lightning import LIGHTNING_MODELS
    sd = options.model in {"sd15", "sdxl"}
    component = "unet" if sd or options.model in LIGHTNING_MODELS or options.model == "animatediff-lightning-4step" else "transformer"
    live = {id(p): name for name, p in model.named_parameters() if p.requires_grad}
    params = list(parameters)
    if (not params or len(live) != len(params) or len({id(p) for p in params}) != len(params)
            or any(id(p) not in live for p in params)):
        raise UpscaleError("Continuation requires a unique trainable adapter inventory.")
    expected = {}
    for param in params:
        key = _live_key(live[id(param)], component)
        if key in expected:
            raise UpscaleError("Ambiguous live adapter projection.")
        expected[key] = param
    supplied = {}
    for name, tensor in tensors.items():
        key = _saved_key(name, component, sd)
        if key in supplied:
            raise UpscaleError("Duplicate parent adapter projection.")
        supplied[key] = tensor
    if set(expected) != set(supplied):
        raise UpscaleError("Parent adapter projection inventory differs from the trainer; start a new run instead.")
    for key, param in expected.items():
        tensor = supplied[key]
        if (not isinstance(tensor, torch.Tensor) or tensor.ndim != 2 or tensor.shape != param.shape
                or not tensor.is_floating_point() or not torch.isfinite(tensor).all().item()
                or not param.is_floating_point() or not torch.isfinite(tensor.to(param.dtype)).all().item()):
            raise UpscaleError(f"Parent adapter shape, rank or values are incompatible: {key}")
    with torch.no_grad():
        for key, param in expected.items():
            param.copy_(supplied[key])
