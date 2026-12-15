"""Discover complete, local Stable Diffusion checkpoints without loading tensors."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from .errors import UpscaleError
from .paths import cache_dir as resolve_cache


@dataclass(frozen=True)
class LocalCheckpoint:
    name: str
    path: Path
    family: str
    inpaint: bool

    def supports(self, mode):
        return mode in (("repaint",) if self.inpaint else ("generate", "edit"))


def checkpoint_dir(cache_dir=None):
    root = resolve_cache(cache_dir) / "checkpoints"
    if root.is_symlink():
        raise UpscaleError("The checkpoints directory must not be a symlink.")
    root.mkdir(parents=True, exist_ok=True)
    return root


def inspect_checkpoint(path, name=None):
    """Read safetensors keys/shapes only; don't trust filenames or model metadata."""
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.suffix != ".safetensors":
        raise UpscaleError("Select a regular .safetensors checkpoint file (not a symlink).")
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise UpscaleError("Install rastermoves[refine] to inspect local checkpoints.") from exc
    try:
        with safe_open(str(path), framework="np") as reader:
            keys = set(reader.keys())
            prefix = "model.diffusion_model."
            input_key = prefix + "input_blocks.0.0.weight"
            if input_key not in keys:
                raise UpscaleError("Not a complete SD1.5/SDXL single-file checkpoint (UNet missing).")
            shape = reader.get_slice(input_key).get_shape()
            if len(shape) != 4 or shape[1] not in (4, 9):
                raise UpscaleError("Unsupported UNet input channels (expected four or nine).")
            dims = set()
            for key in keys:
                if key.startswith(prefix) and key.endswith("attn2.to_k.weight"):
                    attention = reader.get_slice(key).get_shape()
                    if len(attention) == 2:
                        dims.add(attention[1])
            family = {frozenset({768}): "sd15", frozenset({2048}): "sdxl"}.get(frozenset(dims))
            if family is None:
                raise UpscaleError("Unsupported or ambiguous UNet cross-attention architecture.")
            required = ["first_stage_model."]
            required += (["cond_stage_model.transformer."] if family == "sd15" else
                         ["conditioner.embedders.0.", "conditioner.embedders.1."])
            if any(not any(k.startswith(p) for k in keys) for p in required):
                raise UpscaleError("Checkpoint is missing VAE or text encoder weights; use a complete model.")
    except UpscaleError:
        raise
    except Exception as exc:
        raise UpscaleError(f"Cannot read safetensors header: {path.name} ({type(exc).__name__}).") from exc
    return LocalCheckpoint(name or path.name, path, family, shape[1] == 9)


def resolve_checkpoint(name, cache_dir=None, *, mode=None):
    root = checkpoint_dir(cache_dir)
    relative = Path(name)
    if (relative.is_absolute() or relative.drive or not relative.parts or
            ".." in relative.parts or relative.suffix != ".safetensors"):
        raise UpscaleError("Use a relative .safetensors filename inside models/checkpoints.")
    path = root
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise UpscaleError("Symlinks are not supported in the checkpoints folder.")
    result = inspect_checkpoint(path, relative.as_posix())
    if mode is not None and not result.supports(mode):
        raise UpscaleError(f"{result.name} does not support {mode}: repaint requires a nine-channel inpainting checkpoint; generate/edit require four channels.")
    return result


def discover_checkpoints(cache_dir=None, *, mode=None):
    """Return compatible entries and diagnostics; ignore non-model files and symlinks."""
    root = checkpoint_dir(cache_dir)
    found, skipped = [], []
    for folder, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not (Path(folder) / d).is_symlink())
        for filename in sorted(files):
            path = Path(folder) / filename
            if path.suffix != ".safetensors" or path.is_symlink():
                continue
            name = path.relative_to(root).as_posix()
            try:
                info = inspect_checkpoint(path, name)
                if mode is None or info.supports(mode):
                    found.append(info)
                else:
                    skipped.append((name, "inpainting only" if info.inpaint else "generate/edit only"))
            except UpscaleError as exc:
                skipped.append((name, str(exc)))
    return sorted(found, key=lambda c: c.name.casefold()), skipped
