"""Private, atomic optimizer recovery. No pickle, base weights or inference adapters.

A scope belongs to one dataset-locked training run and one worker context. All
checkpoint tensors are detached CPU tensors. Recovery stores the exact cached
conditioning/latents and successful optimizer boundary, not an in-flight graph.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import random

from .errors import DownloadCancelled, UpscaleError
from .temporary import allocate_file

STATE = "checkpoint-state.safetensors"
CACHE = "checkpoint-cache.safetensors"
FORMAT = "rastermoves-training-recovery-v1"
_ACTIVE = ContextVar("rastermoves_training_recovery", default=None)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def binding(manifest):
    # Do not bind mutable timestamps/status or the quick mtime-based stamp.
    identity = {key: manifest[key] for key in ("dataset", "run_id", "dataset_sha256", "target", "options")}
    if "continuation" in manifest:
        identity["continuation"] = manifest["continuation"]
    if "preview" in manifest:
        identity["preview"] = manifest["preview"]
    return hashlib.sha256(_json(identity).encode()).hexdigest()


def _file_digest(path, cancel=lambda: None):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            cancel()
            h.update(block)
    return h.hexdigest()


def _tensor_digest(tensor, torch):
    # Byte view works for BF16 as well as ordinary NumPy-compatible dtypes.
    data = tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(data)).hexdigest()


def _regular(path):
    if path.is_symlink() or not path.is_file():
        raise UpscaleError(f"Missing or unsafe recovery file: {path.name}")


def _encode(value, torch, tensors, seen_storage):
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided:
            raise UpscaleError("Recovery supports only dense tensors.")
        tensor = value.detach().to(device="cpu").contiguous()
        if tensor.numel():
            ptr = tensor.untyped_storage().data_ptr()
            if ptr in seen_storage:
                tensor = tensor.clone()
            seen_storage.add(tensor.untyped_storage().data_ptr())
        key = f"t{len(tensors)}"
        tensors[key] = tensor
        return ["tensor", key]
    if value is None or type(value) in (str, bool, int, float):
        return ["scalar", value]
    if type(value) in (tuple, list):
        return [type(value).__name__, [_encode(v, torch, tensors, seen_storage) for v in value]]
    if type(value) is dict:
        if any(type(k) not in (str, int) for k in value):
            raise UpscaleError("Unsupported recovery dictionary key.")
        return ["dict", [[k, _encode(v, torch, tensors, seen_storage)] for k, v in value.items()]]
    raise UpscaleError(f"Unsupported recovery value: {type(value).__name__}")


def _decode(node, tensors, used):
    if not isinstance(node, list) or len(node) != 2:
        raise ValueError("invalid recovery tree")
    kind, value = node
    if kind == "tensor":
        if not isinstance(value, str) or value in used:
            raise ValueError("invalid or repeated recovery tensor")
        used.add(value)
        return tensors[value]
    if kind == "scalar" and (value is None or type(value) in (str, bool, int, float)):
        if type(value) is float and not math.isfinite(value):
            raise ValueError("nonfinite recovery scalar")
        return value
    if kind in ("tuple", "list") and isinstance(value, list):
        items = [_decode(v, tensors, used) for v in value]
        return tuple(items) if kind == "tuple" else items
    if kind == "dict" and isinstance(value, list):
        out = {}
        for key, child in value:
            if type(key) not in (str, int) or key in out:
                raise ValueError("invalid recovery dictionary")
            out[key] = _decode(child, tensors, used)
        return out
    raise ValueError("unknown recovery tree node")


def _write(path, kind, identity, payload, torch, **extra):
    from safetensors.torch import save_file
    if path.is_symlink():
        raise UpscaleError(f"Unsafe recovery destination: {path.name}")
    tensors = {}
    tree = _encode(payload, torch, tensors, set())
    header = {"format": FORMAT, "kind": kind, "binding": identity, **extra,
              "tree": tree, "digests": {k: _tensor_digest(v, torch) for k, v in tensors.items()}}
    fd, scratch = allocate_file(path.parent, prefix=".recovery-", suffix=".safetensors")
    os.close(fd)
    try:
        save_file(tensors, str(scratch), metadata={"rastermoves.recovery": _json(header)})
        with scratch.open("rb+") as stream:
            os.fsync(stream.fileno())
        os.replace(scratch, path)
    finally:
        Path(scratch).unlink(missing_ok=True)


def _header(reader, identity, kind):
    header = json.loads((reader.metadata() or {})["rastermoves.recovery"])
    if (header.get("format") != FORMAT or header.get("binding") != identity
            or header.get("kind") != kind or set(header["digests"]) != set(reader.keys())):
        raise ValueError("wrong format, run identity or tensor inventory")
    if kind == "state" and (type(header.get("step")) is not int or header["step"] < 0):
        raise ValueError("invalid completed step")
    return header


def peek(path, identity):
    """Header-only status for the run picker; full integrity is checked on resume."""
    _regular(path)
    try:
        from safetensors import safe_open
        with safe_open(str(path), framework="pt", device="cpu") as reader:
            return _header(reader, identity, "state")
    except Exception as exc:
        raise UpscaleError(f"Invalid recovery checkpoint {path.name}: {exc}") from exc


def _read(path, kind, identity, torch):
    from safetensors import safe_open
    _regular(path)
    try:
        with safe_open(str(path), framework="pt", device="cpu") as reader:
            header = _header(reader, identity, kind)
            tensors = {k: reader.get_tensor(k) for k in reader.keys()}
        for key, tensor in tensors.items():
            if _tensor_digest(tensor, torch) != header["digests"][key]:
                raise ValueError(f"checksum mismatch for {key}")
        used = set()
        value = _decode(header["tree"], tensors, used)
        if used != set(tensors):
            raise ValueError("unreferenced tensors")
        return value, header
    except Exception as exc:
        raise UpscaleError(f"Cannot restore {path.name}: {exc}") from exc


@dataclass
class _Scope:
    run: Path
    identity: str
    every: int
    resumed: bool
    cache_digest: str | None = None
    warm_start: dict | None = None


@contextmanager
def scope(run, identity, every, *, resumed=False, warm_start=None):
    if resumed and (not every or warm_start is not None):
        raise UpscaleError("Resume must restore its own optimizer checkpoint, not a parent adapter.")
    active = (_Scope(Path(run), identity, every, resumed, warm_start=warm_start)
              if every or warm_start is not None else None)
    token = _ACTIVE.set(active)
    try:
        yield
        if active is not None and active.warm_start is not None:
            raise UpscaleError("Trainer did not initialize from the completed parent adapter.")
    finally:
        _ACTIVE.reset(token)


def prepare_data(encode, torch, progress, cancel, *, generator=None, device=None, dtype=None, recipe=None,
                 items=None, seed=None, trigger=""):
    """Recovery takes priority over the disposable shared encoded cache."""
    from . import training_cache

    def prepare():
        if items is not None:
            return training_cache.prepare_samples(encode, items, torch, progress, cancel,
                generator=generator, device=device, dtype=dtype, recipe=recipe, seed=seed, trigger=trigger)
        return training_cache.prepare(encode, torch, progress, cancel, generator=generator,
                                      device=device, dtype=dtype, recipe=recipe)

    active = _ACTIVE.get()
    if active is None or not active.every:
        return prepare()
    path = active.run / CACHE
    cancel()
    if active.resumed:
        header = peek(active.run / STATE, active.identity)
        _regular(path)
        progress(None, "Verifying private cached training data for recovery")
        active.cache_digest = _file_digest(path, cancel)
        if active.cache_digest != header.get("cache_sha256"):
            raise UpscaleError("Recovery cache checksum changed; start a new training run.")
        data, _ = _read(path, "cache", active.identity, torch)
    else:
        data = prepare()
        cancel()
        if not isinstance(data, list) or not data:
            raise UpscaleError("No encoded training samples to checkpoint.")
        progress(None, "Saving private encoded training data for recovery")
        _write(path, "cache", active.identity, data, torch)
        active.cache_digest = _file_digest(path, cancel)
    if not isinstance(data, list) or not data:
        raise UpscaleError("Invalid encoded recovery cache.")
    cancel()
    return data


def _runtime(torch, device, dtype, objective):
    d = torch.device(device)
    result = {"torch": str(torch.__version__), "device": str(d), "dtype": str(dtype), "objective": objective}
    for name in ("diffusers", "peft", "transformers", "gguf", "accelerate"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    if d.type == "cuda":
        result.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(d),
                      capability=list(torch.cuda.get_device_capability(d)))
    return result


class _Disabled:
    step = attempts = 0

    def commit(self, step, *, attempts=None, cancel=lambda: None):
        pass


class _Recovery:
    def __init__(self, active, model, optimizer, parameters, options, rng, order, generator,
                 torch, device, dtype, objective, progress, scaler):
        self.active, self.optimizer, self.options = active, optimizer, options
        self.rng, self.order, self.generator = rng, order, generator
        self.torch, self.device, self.scaler, self.progress = torch, torch.device(device), scaler, progress
        self.runtime = _runtime(torch, device, dtype, objective)
        lookup = {id(p): name for name, p in model.named_parameters() if p.requires_grad}
        if len(lookup) != len(parameters) or len({id(p) for p in parameters}) != len(parameters) or any(id(p) not in lookup for p in parameters):
            raise UpscaleError("Recovery requires a unique, named trainable parameter inventory.")
        self.named = [(lookup[id(p)], p) for p in parameters]
        self.step = self.attempts = 0
        if not active.cache_digest:
            raise UpscaleError("Recovery requires the original encoded sample cache.")
        if active.resumed:
            self.restore()
        else:
            self.save(0, 0)

    def save(self, step, attempts):
        torch = self.torch
        payload = {"weights": {name: param for name, param in self.named},
                   "optimizer": self.optimizer.state_dict(), "step": step, "attempts": attempts,
                   "order": self.order, "shuffle_rng": self.rng.getstate(), "python_rng": random.getstate(),
                   "generator": self.generator.get_state(), "torch_rng": torch.get_rng_state(),
                   "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
                   "scaler": self.scaler.state_dict() if self.scaler is not None else None,
                   "runtime": self.runtime, "parameter_order": [name for name, _ in self.named]}
        _write(self.active.run / STATE, "state", self.active.identity, payload, torch,
               step=step, cache_sha256=self.active.cache_digest)
        self.step, self.attempts = step, attempts

    def restore(self):
        torch = self.torch
        state, header = _read(self.active.run / STATE, "state", self.active.identity, torch)
        try:
            step, attempts = state["step"], state["attempts"]
            if (type(step) is not int or not 0 <= step <= self.options.steps or step != header["step"]
                    or type(attempts) is not int or attempts < step
                    or header.get("cache_sha256") != self.active.cache_digest
                    or state["runtime"] != self.runtime):
                raise ValueError("step, cache or training runtime changed")
            if state["parameter_order"] != [name for name, _ in self.named] or set(state["weights"]) != {name for name, _ in self.named}:
                raise ValueError("adapter layout changed (use the same runtime and training placement)")
            order = state["order"]
            if not isinstance(order, list) or any(type(v) is not int for v in order) or sorted(order) != list(range(len(self.order))):
                raise ValueError("sample order changed")
            for name, param in self.named:
                source = state["weights"][name]
                if source.shape != param.shape or source.dtype != param.dtype or not torch.isfinite(source).all().item():
                    raise ValueError(f"invalid adapter tensor {name}")
            current = self.optimizer.state_dict()
            saved = state["optimizer"]
            # Validate every optimizer setting, including the exact scheduled
            # rate used at the saved successful-update boundary. The next rate
            # is derived from the restored step; no mutable scheduler counter.
            from .training_schedule import checkpoint_groups
            if saved["param_groups"] != checkpoint_groups(current["param_groups"], self.options, step):
                raise ValueError("optimizer settings, scheduled learning rate or parameter ordering changed")
            ids = [i for group in saved["param_groups"] for i in group["params"]]
            if len(ids) != len(self.named) or not set(saved["state"]).issubset(set(ids)):
                raise ValueError("invalid optimizer state inventory")
            for pid, (_, param) in zip(ids, self.named):
                moment = saved["state"].get(pid, {})
                for key, value in moment.items():
                    if key not in {"step", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"} or not isinstance(value, torch.Tensor) or not torch.isfinite(value).all().item():
                        raise ValueError("invalid AdamW recovery state")
                    if key == "step":
                        if value.numel() != 1 or not 0 <= value.item() <= step:
                            raise ValueError("invalid AdamW step")
                    elif value.shape != param.shape or value.dtype != param.dtype:
                        raise ValueError("invalid AdamW moment shape or dtype")
            if (self.scaler is None) != (state["scaler"] is None):
                raise ValueError("loss scaler layout changed")
            if (self.device.type == "cuda") != (state["cuda_rng"] is not None):
                raise ValueError("CUDA RNG layout changed")
            # Restore before entering the next iteration, after model and adapter
            # initialization (which may themselves consume random numbers).
            with torch.no_grad():
                for name, param in self.named:
                    param.copy_(state["weights"][name])
            self.optimizer.load_state_dict(saved)
            if self.scaler is not None:
                self.scaler.load_state_dict(state["scaler"])
            self.order[:] = order
            self.rng.setstate(state["shuffle_rng"])
            random.setstate(state["python_rng"])
            self.generator.set_state(state["generator"])
            torch.set_rng_state(state["torch_rng"])
            if self.device.type == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"], self.device)
            self.step, self.attempts = step, attempts
        except (KeyError, TypeError, ValueError, RuntimeError, AttributeError) as exc:
            raise UpscaleError(f"Cannot resume optimizer state: {exc}") from exc
        self.progress(100 * self.step / self.options.steps,
                      f"Resuming optimizer from step {self.step}/{self.options.steps}")

    def commit(self, step, *, attempts=None, cancel=lambda: None):
        attempts = step if attempts is None else attempts
        # Save a fully completed step even if cancellation was requested while
        # it was executing. Mid-step cancellations keep the previous snapshot.
        try:
            cancel()
        except (DownloadCancelled, KeyboardInterrupt):
            self.save(step, attempts)
            raise
        from . import training_preview
        pause = training_preview.pause_due(step, self.options.steps)
        if pause or step == 1 or step == self.options.steps or step % self.active.every == 0:
            self.save(step, attempts)
        if pause:
            # Unwind the trainer before allocating an inference pipeline.
            raise training_preview.PreviewBoundary(step)


def begin(model, optimizer, parameters, options, rng, order, generator, torch, device, dtype,
          objective, progress, *, scaler=None):
    active = _ACTIVE.get()
    if active is None:
        return _Disabled()
    if active.warm_start is not None:
        from .training_continuation import initialize
        if optimizer.state:
            raise UpscaleError("Continuation requires a fresh optimizer.")
        initialize(model, parameters, active.warm_start, options, torch)
        active.warm_start = None
        progress(None, "Initialized learned A/B matrices from completed parent; starting fresh optimizer")
    if not active.every:
        return _Disabled()
    return _Recovery(active, model, optimizer, parameters, options, rng, order, generator,
                     torch, device, dtype, objective, progress, scaler)
