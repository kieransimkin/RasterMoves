"""Pinned SDXL-Lightning Diffusers UNets, independent of the native recipes.

Only the publisher's epsilon-predicting 2/4/8-step checkpoints are supported.
Keep exact identity and dataset adapters separate from ordinary SDXL and from
native all-in-one checkpoints. No downloads occur at module import time.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path
import re

from .errors import UpscaleError

REPO = "ByteDance/SDXL-Lightning"
REVISION = "d724fe0c9a115e737b3cfc5ae571a4903e63c56f"
_SHA256 = {
    2: "15a96a3b213b8b4d6ea720b4fa5bf6723cd877170bd1a90f58e34da2968ef854",
    4: "39a90a8a2a25c1372633c1e8eb1a96f85eab937bcb58cfc6ec9baf66242ec23c",
    8: "471d8260fda0b17b8906feb24573ce64933d4b6b99ba7a1fa43ca051b994e869",
}
LIGHTNING_MODELS = {f"sdxl-lightning-{n}step-diffusers": n for n in _SHA256}
FORMAT = "rastermoves-sdxl-lightning-lora-v1"
_TARGET = re.compile(r"(?:down_blocks\.\d+|mid_block|up_blocks\.\d+)\.attentions\.\d+\."
                     r"transformer_blocks\.\d+\.attn[12]\.to_(?:q|k|v|out\.0)")


def is_target(name):
    return bool(_TARGET.fullmatch(name))


def identity(model):
    from .refinement.specs import BUILTINS
    n = LIGHTNING_MODELS[model]
    base = BUILTINS["sdxl-tile"].base
    return {"family": model, "mode": "generate", "repo_id": base.repo_id,
            "revision": base.revision, "unet_repo": REPO, "unet_revision": REVISION,
            "unet_file": f"sdxl_lightning_{n}step_unet.safetensors", "unet_sha256": _SHA256[n],
            "inference_steps": n, "prediction_type": "epsilon", "timestep_spacing": "trailing"}


def metadata(model, target, trigger, steps):
    if target != identity(model):
        raise UpscaleError("Lightning adapter does not identify the exact pinned UNet.")
    return {"rastermoves.format": FORMAT, "rastermoves.lightning_model": model,
            "rastermoves.lightning_identity": json.dumps(target, sort_keys=True),
            "rastermoves.trigger_words": json.dumps([trigger] if trigger else []),
            "rastermoves.training_steps": str(steps)}


def inspect_header(reader, meta):
    model = meta.get("rastermoves.lightning_model")
    try:
        if (meta.get("rastermoves.format") != FORMAT or model not in LIGHTNING_MODELS
                or json.loads(meta["rastermoves.lightning_identity"]) != identity(model)):
            raise ValueError("wrong pinned model")
    except (ValueError, TypeError, KeyError) as exc:
        raise UpscaleError("Invalid Lightning adapter identity.") from exc
    keys, used, names = set(reader.keys()), set(), []
    for key in sorted(keys):
        if not key.startswith("unet.") or not key.endswith(".lora_A.weight"):
            continue
        name = key[len("unet."):-len(".lora_A.weight")]
        partner = f"unet.{name}.lora_B.weight"
        if not is_target(name) or partner not in keys:
            raise UpscaleError("Invalid Lightning adapter projection or missing pair.")
        a, b = reader.get_slice(key), reader.get_slice(partner)
        ash, bsh = a.get_shape(), b.get_shape()
        if (len(ash) != 2 or len(bsh) != 2 or not 1 <= ash[0] <= 128 or ash[0] != bsh[1]
                or min(ash[1], bsh[0]) < 1 or a.get_dtype() not in {"F32", "F16", "BF16"}
                or b.get_dtype() not in {"F32", "F16", "BF16"}):
            raise UpscaleError("Invalid Lightning adapter matrix shape or dtype.")
        used.update((key, partner))
        names.append(name)
    if not names or keys != used:
        raise UpscaleError("Unexpected or missing Lightning adapter tensors.")
    return model, names


def load_pipeline(model, *, cache_dir, offline, strict_checksums=False, progress=None,
                  cancelled=None, torch, diffusers, dtype):
    """Load only the pinned SDXL conditioning components and distilled UNet."""
    from accelerate import init_empty_weights
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from .diffusion import DiffusionOptions, download_pipeline, _cancel, _status, _byte_progress, _hub_progress_class
    from .downloads import Downloader, sha256_file

    target = identity(model)
    cache = Downloader(cache_dir, offline=offline)
    root, inventory = download_pipeline(DiffusionOptions(model="sdxl"), cache_dir=cache.root,
        offline=cache.offline, strict_checksums=strict_checksums, progress=progress,
        cancelled=cancelled, without_unet_weights=True)
    _cancel(cancelled)
    label = target["unet_file"]
    _status(progress, f"Checking pinned Lightning UNet · {label}")
    kwargs = dict(revision=REVISION, cache_dir=str(cache.root / "diffusion-hub"), local_files_only=cache.offline, safety_checker=None)
    if progress is not None and not cache.offline and "tqdm_class" in inspect.signature(hf_hub_download).parameters:
        kwargs["tqdm_class"] = _hub_progress_class(_byte_progress(progress, f"Downloading {label}", rate=True))
    try:
        path = Path(hf_hub_download(REPO, label, **kwargs))
    except Exception as exc:
        raise UpscaleError(f"Cannot obtain the pinned Lightning UNet {label}.") from exc
    before = path.stat()
    byte_progress = _byte_progress(progress, f"Verifying {label}")
    def check_bytes(done, total):
        _cancel(cancelled)
        byte_progress(done, total)
    digest = sha256_file(path, progress=check_bytes)
    if digest != target["unet_sha256"]:
        raise UpscaleError("Lightning UNet checksum mismatch; repair the pinned cache.")
    _cancel(cancelled)
    # Use meta construction plus assignment to avoid another initialized 5 GB UNet.
    with init_empty_weights():
        unet = diffusers.UNet2DConditionModel.from_config(str(root / "unet"))
    weights = load_file(str(path), device="cpu")
    unet.load_state_dict(weights, strict=True, assign=True)
    del weights
    unet.requires_grad_(False).eval().to(dtype=dtype)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise UpscaleError("Lightning UNet changed during loading.")
    _cancel(cancelled)
    pipe = diffusers.StableDiffusionXLPipeline.from_pretrained(str(root), unet=unet,
        torch_dtype=dtype, local_files_only=True, use_safetensors=True)
    pipe.scheduler = diffusers.EulerDiscreteScheduler.from_config(pipe.scheduler.config,
        timestep_spacing="trailing", prediction_type="epsilon")
    inventory["lightning_unet"] = {**target, "size": before.st_size, "sha256": digest,
                                   "content_address_verified": True}
    _cancel(cancelled)
    return pipe, inventory


def load_adapters(pipe, model, items, *, cache_dir, status, hash_file, cancel, torch, dtype):
    """Use validated independent residuals; never fuse into the pinned UNet."""
    from safetensors import safe_open
    from safetensors.torch import load_file
    from . import linear_lora
    from .training import _adapter_record

    wrappers, records = {}, []
    for selection, info in items:
        cancel()
        if info.path.is_symlink():
            raise UpscaleError("Lightning adapter became a symlink.")
        before = info.path.stat()
        digest = hash_file(info.path, info.name)
        _, path, record = _adapter_record(selection.name, cache_dir)
        if path != info.path or record.get("adapter_sha256") != digest or record.get("target") != identity(model):
            raise UpscaleError("Lightning adapter checksum or pinned base changed.")
        with safe_open(str(path), framework="pt", device="cpu") as reader:
            family, names = inspect_header(reader, reader.metadata() or {})
        if family != model:
            raise UpscaleError("Lightning adapter uses a different few-step checkpoint.")
        tensors = load_file(str(path), device="cpu")
        after = path.stat()
        if path.is_symlink() or (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise UpscaleError("Lightning adapter changed while loading.")
        status(f"Loading Lightning adapter {selection.name} · weight {selection.weight:g}")
        linear_lora.apply_adapter(pipe.unet, tensors, names, selection.weight, wrappers, torch, dtype,
                                  component="unet", is_target=is_target)
        records.append({"name": selection.name, "family": model, "weight": selection.weight,
                        "sha256": digest, "components": ["unet"], "target": identity(model)})
    return records
