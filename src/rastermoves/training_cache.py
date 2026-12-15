"""Dataset-local, content-addressed encoded training samples.

This cache is disposable and distinct from private per-run optimizer recovery.
All callers hold the existing dataset lock. Never publish an adapter here.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
from importlib.metadata import PackageNotFoundError, version
import platform
from pathlib import Path
import random
import re

from .errors import UpscaleError

POLICIES = ("reuse", "refresh", "off")
DIRECTORY = "encoded-cache"
KIND = "shared-encoded-v1"
# Bump this (or a caller's recipe version) when preprocessing or its RNG
# contract changes. Do not reuse data from an unqualified encoder recipe.
SCHEMA = 1
_ENTRY = re.compile(r"[0-9a-f]{64}\.safetensors\Z")
_ACTIVE = ContextVar("rastermoves_encoded_cache", default=None)


def validate_policy(policy):
    if policy not in POLICIES:
        raise UpscaleError("Choose encoded cache reuse, refresh or off.")
    return policy


def _directory(folder, *, create=False):
    root = Path(folder) / DIRECTORY
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        raise UpscaleError("Encoded cache must be an ordinary dataset-local directory.")
    if create:
        root.mkdir(exist_ok=True)
    return root


@dataclass
class _Scope:
    folder: Path
    manifest: dict
    policy: str
    verify: object


@contextmanager
def scope(folder, manifest, *, policy="reuse", verify=lambda: None):
    """Bind a cache lookup to the dataset lock and verified run identity."""
    validate_policy(policy)
    token = _ACTIVE.set(None if policy == "off" else _Scope(Path(folder), manifest, policy, verify))
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def _runtime(torch, device, dtype, recipe):
    from .training_checkpoint import _runtime as recovery_runtime
    result = recovery_runtime(torch, device, dtype, recipe)
    for name in ("rastermoves", "numpy", "Pillow", "tokenizers", "sentencepiece", "av", "safetensors"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    result.update(python=platform.python_version(), system=platform.system(), machine=platform.machine(),
                  deterministic=torch.are_deterministic_algorithms_enabled(),
                  matmul_precision=torch.get_float32_matmul_precision())
    if torch.device(device).type == "cuda":
        result.update(tf32=torch.backends.cuda.matmul.allow_tf32,
                      cudnn_tf32=torch.backends.cudnn.allow_tf32,
                      cudnn_deterministic=torch.backends.cudnn.deterministic,
                      cudnn_benchmark=torch.backends.cudnn.benchmark)
    return result


def _key(active, torch, device, dtype, recipe, generator):
    from .training_checkpoint import _json, _tensor_digest
    opts = active.manifest["options"]
    # Include only preprocessing settings, not optimizer settings, preview
    # settings, adapter lineage or run ID. Dataset SHA includes captions,
    # trigger, filenames and full source-file content (videos where relevant).
    config = {"schema": SCHEMA, "recipe": recipe,
              "dataset_sha256": active.manifest["dataset_sha256"],
              "target": active.manifest["target"],
              "preprocessing": {key: opts.get(key) for key in
                                ("model", "mode", "resolution", "video_frames", "seed")},
              "runtime": _runtime(torch, device, dtype, recipe),
              "generator_device": str(generator.device),
              "generator_start": _tensor_digest(generator.get_state(), torch)}
    return hashlib.sha256(_json(config).encode()).hexdigest(), config


def _count(active):
    return active.manifest["image_count"] + active.manifest.get("video_count", 0)


def _validate_data(active, data):
    if not isinstance(data, list) or not data or len(data) != _count(active):
        raise UpscaleError("Encoded cache sample count does not match the dataset.")


def _encode_isolated(encode, torch, device, seed):
    # Use a stable global RNG environment for frozen preprocessing, separate
    # from the optimizer's RNG. The explicit VAE generator is still consumed
    # normally and its post-encoding state is saved/restored by the cache.
    device = torch.device(device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    py_state = random.getstate()
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(devices[0]):
                    torch.cuda.manual_seed(seed)
            return encode()
    finally:
        random.setstate(py_state)


def prepare(encode, torch, progress, cancel, *, generator, device, dtype, recipe):
    """Return cached data or encode it; keep training RNG identical on a hit."""
    active = _ACTIVE.get()
    if active is None or recipe is None:
        return encode()
    from safetensors import SafetensorError
    from .training_checkpoint import _read, _write
    cancel()
    key, config = _key(active, torch, device, dtype, recipe, generator)
    path = _directory(active.folder, create=True) / (key + ".safetensors")
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise UpscaleError("Unsafe encoded cache entry; remove it manually before retrying.")
    if active.policy == "reuse" and path.is_file():
        progress(None, f"Checking reusable encoded cache · {key[:12]}")
        initial = generator.get_state()
        try:
            payload, header = _read(path, KIND, key, torch)
            if header.get("cache_config") != config:
                raise UpscaleError("Encoded cache identity changed.")
            data = payload["data"]
            _validate_data(active, data)
            state = payload["generator_after"]
            if (not isinstance(state, torch.Tensor) or state.dtype != torch.uint8
                    or state.ndim != 1 or state.device.type != "cpu"):
                raise UpscaleError("Invalid encoded cache RNG state.")
            generator.set_state(state)
        except (OSError, UpscaleError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            generator.set_state(initial)
            progress(None, f"Encoded cache invalid; rebuilding ({exc})")
        else:
            cancel()
            progress(None, f"Reused {len(data)} cached latent/caption samples · {key[:12]}")
            return data
    progress(None, f"Preparing reusable encoded cache · {key[:12]}")
    data = _encode_isolated(encode, torch, device, active.manifest["options"]["seed"])
    _validate_data(active, data)
    cancel()
    # Never publish a shared entry if sources/base changed while preprocessing.
    # The existing final run validation is not sufficient: a failed run could
    # otherwise leave poisoned shared data behind.
    active.verify()
    cancel()
    try:
        _write(path, KIND, key, {"data": data, "generator_after": generator.get_state()},
               torch, cache_config=config)
    except (OSError, SafetensorError) as exc:
        # A disposable cache write is not a condition for training. The
        # independent optimizer recovery writer retains its stricter behavior.
        progress(None, f"Could not save reusable encoded cache; using RAM data ({exc})")
    else:
        progress(None, f"Saved {len(data)} reusable latent/caption samples · {key[:12]}")
    cancel()
    return data


def cache_info(folder):
    """Header-only inventory, no tensor materialization or model imports."""
    from .training_checkpoint import _header
    root = _directory(folder)
    entries = []
    if not root.exists():
        return entries
    for path in sorted(root.iterdir()):
        if not _ENTRY.fullmatch(path.name) or path.is_symlink() or not path.is_file():
            continue
        row = {"key": path.stem, "bytes": path.stat().st_size}
        try:
            from safetensors import safe_open
            with safe_open(str(path), framework="np") as reader:
                config = _header(reader, path.stem, KIND)["cache_config"]
                row.update(model=config["target"]["family"], preprocessing=config["preprocessing"],
                           dataset_sha256=config["dataset_sha256"], header_valid=True)
        except Exception as exc:
            row.update(header_valid=False, error=str(exc))
        entries.append(row)
    return entries


def clear_cache(folder):
    """Delete only managed entries. Caller must hold the dataset lock."""
    root = _directory(folder)
    removed = 0
    if root.exists():
        for path in root.iterdir():
            if _ENTRY.fullmatch(path.name) and not path.is_symlink() and path.is_file():
                path.unlink()
                removed += 1
    return removed
