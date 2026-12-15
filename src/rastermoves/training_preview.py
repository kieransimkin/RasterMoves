"""Opt-in fixed-seed training validation at committed optimizer boundaries.

Never run a second denoiser alongside training. A preview interrupts the trainer
only after a recoverable checkpoint is committed, then uses the normal inference
routes with a context-local, private snapshot. The next training segment restores
its own optimizer/RNG/cache. No incomplete run is published as an adapter.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import gc
import json
from pathlib import Path
import random
import uuid

from .errors import DownloadCancelled, UpscaleError

_ACTIVE = ContextVar("rastermoves_training_preview", default=None)
_PRIVATE = ContextVar("rastermoves_private_preview_adapter", default=None)
RESOLUTION = 256
VIDEO_FRAMES = 9


class PreviewBoundary(BaseException):
    """Internal control flow; not a failed or cancelled training run."""

    def __init__(self, step):
        super().__init__(step)
        self.step = step


def configure(options, items, trigger, route, every=0, prompt=None):
    if type(every) is not int or not 0 <= every <= 100000:
        raise UpscaleError("Preview interval must be 0–100000 optimizer steps (0 disables previews).")
    if prompt is not None and (not isinstance(prompt, str) or len(prompt) > 4096):
        raise UpscaleError("Preview prompt must be text of at most 4096 characters.")
    if not every:
        if prompt and prompt.strip():
            raise UpscaleError("Enable training previews to use a preview prompt.")
        return None
    if not options.checkpoint_every:
        raise UpscaleError("Training previews require recovery checkpoints; choose a nonzero checkpoint interval.")
    if not items:
        raise UpscaleError("Training previews require a captioned dataset.")
    caption = items[0].caption
    if not prompt or not prompt.strip():
        prompt = caption
        if trigger and trigger.casefold() not in prompt.casefold():
            prompt = f"{trigger}, {prompt}"
    source = items[0].path.name if route in {"edit", "repaint"} else None
    config = {"version": 1, "every": every, "prompt": prompt.strip(), "seed": options.seed,
              "resolution": RESOLUTION, "mode": route, "source_image": source}
    return validate(config, options, items, route)


def validate(config, options, items, route):
    if config is None:
        return None
    keys = {"version", "every", "prompt", "seed", "resolution", "mode", "source_image"}
    if (not isinstance(config, dict) or set(config) != keys or config["version"] != 1
            or type(config["every"]) is not int or not 1 <= config["every"] <= 100000
            or not isinstance(config["prompt"], str) or not config["prompt"].strip()
            or len(config["prompt"]) > 4096 or type(config["seed"]) is not int
            or config["seed"] != options.seed or config["resolution"] != RESOLUTION
            or config["mode"] != route or not options.checkpoint_every):
        raise UpscaleError("Invalid or incompatible saved training preview configuration.")
    if route in {"edit", "repaint"}:
        from .training import IMAGE_SUFFIXES
        if not any(s.path.name == config["source_image"] and s.path.suffix.lower() in IMAGE_SUFFIXES for s in items):
            raise UpscaleError("The fixed training preview source is no longer in the dataset.")
    elif config["source_image"] is not None:
        raise UpscaleError("Text-to-image/video previews do not use a source image.")
    return config


@contextmanager
def scope(config):
    token = _ACTIVE.set(config)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def due(config, step, total):
    return config is not None and 0 < step <= total and (step == total or step % config["every"] == 0)


def pause_due(step, total):
    # The final checkpoint is already saved by the ordinary trainer. Generate
    # that preview after it returns, without reloading the trainer a final time.
    return step < total and due(_ACTIVE.get(), step, total)


@contextmanager
def _private_reference(folder, path, manifest, cache_dir):
    from .downloads import sha256_file
    from .paths import cache_dir as resolve_cache
    from .training import TRAINING_PREFIX
    # A random reference not present in runs/ is usable only in this worker
    # context. Normal CLI/GUI scans and other threads cannot resolve it.
    ref_id = uuid.uuid4().hex
    name = f"{TRAINING_PREFIX}{manifest['dataset']}/{ref_id}"
    record = dict(manifest, run_id=ref_id, status="complete", adapter_size=path.stat().st_size,
                  adapter_sha256=sha256_file(path))
    token = _PRIVATE.set((name, resolve_cache(cache_dir).resolve(), folder, path, record))
    try:
        yield name, record["adapter_sha256"]
    finally:
        _PRIVATE.reset(token)


def private_record(name, cache_dir):
    active = _PRIVATE.get()
    if active is None or name != active[0]:
        return None
    from .paths import cache_dir as resolve_cache
    if resolve_cache(cache_dir).resolve() != active[1]:
        raise UpscaleError("Private preview adapter belongs to a different model cache.")
    folder, path, record = active[2:]
    if path.is_symlink() or not path.is_file():
        raise UpscaleError("Private preview snapshot is missing or unsafe.")
    return folder, path, record


def _snapshot(run, manifest, options, step, path, torch):
    """Export only the committed named A/B tensors, never optimizer or base state."""
    from safetensors.torch import save_file
    from . import training_checkpoint as cp
    from .training_continuation import _live_key
    from .training import FLUX_MODELS, VIDEO_MODELS
    from .lora import inspect_lora

    state, header = cp._read(run / cp.STATE, "state", cp.binding(manifest), torch)
    if header["step"] != step or state["step"] != step:
        raise UpscaleError("Preview checkpoint does not match the requested optimizer step.")
    from . import lightning
    model = options.model
    sd = model in {"sd15", "sdxl"}
    component = "unet" if sd or model in lightning.LIGHTNING_MODELS or model == "animatediff-lightning-4step" else "transformer"
    tensors = {}
    for name, tensor in state["weights"].items():
        key = _live_key(name, component)
        if sd:
            key = key.replace(".lora_A.weight", ".lora.down.weight").replace(".lora_B.weight", ".lora.up.weight")
        if key in tensors or tensor.ndim != 2 or not tensor.is_floating_point() or not torch.isfinite(tensor).all().item():
            raise UpscaleError("Invalid or duplicate preview adapter projection.")
        tensors[key] = tensor.detach().float().cpu().contiguous()
    if not tensors:
        raise UpscaleError("Preview checkpoint contains no adapter weights.")
    trigger = manifest.get("trigger", "")
    if model in FLUX_MODELS:
        from .flux_training import flux_lora_metadata
        metadata = flux_lora_metadata(model, trigger, **{"rastermoves.training_steps": str(step)})
    elif model in VIDEO_MODELS:
        from .video_training import FORMAT
        metadata = {"rastermoves.format": FORMAT, "rastermoves.video_model": model,
                    "rastermoves.video_identity": json.dumps(manifest["target"], sort_keys=True),
                    "rastermoves.trigger_words": json.dumps([trigger] if trigger else []),
                    "rastermoves.training_steps": str(step)}
    elif model in lightning.LIGHTNING_MODELS:
        metadata = lightning.metadata(model, manifest["target"], trigger, step)
    elif sd:
        metadata = {"modelspec.architecture": "stable-diffusion-v1/lora" if model == "sd15" else "stable-diffusion-xl-v1-base/lora",
                    "rastermoves.training_steps": str(step),
                    "rastermoves.trigger_words": json.dumps([trigger] if trigger else [])}
    else:
        from .special_training import adapter_metadata
        metadata = adapter_metadata(model, manifest["target"], trigger, step)
    metadata["rastermoves.private_preview"] = "true"
    save_file(tensors, str(path), metadata=metadata)
    if not inspect_lora(path).supports(model, options.mode):
        raise UpscaleError("Preview snapshot is incompatible with the training recipe.")


def _prepare_source(config, items, stage):
    from PIL import Image, ImageDraw, ImageOps
    if config["source_image"] is None:
        return None, None
    from .pipeline import _prepare
    sample = next(s for s in items if s.path.name == config["source_image"])
    source = stage / "source.png"
    with Image.open(sample.path) as opened:
        color, _, _ = _prepare(opened)
        image = ImageOps.fit(color.convert("RGB"), (RESOLUTION, RESOLUTION), Image.Resampling.LANCZOS)
        image.save(source)
    mask = None
    if config["mode"] == "repaint":
        mask = stage / "mask.png"
        image = Image.new("L", (RESOLUTION, RESOLUTION), 0)
        ImageDraw.Draw(image).rectangle((64, 64, 191, 191), fill=255)
        image.save(mask)
    return source, mask


def _render(folder, run, manifest, options, config, items, step, stage, cache_dir, progress, cancel):
    import torch
    from .lora import LoraSelection
    from .training import FLUX_MODELS, VIDEO_MODELS
    from .downloads import sha256_file

    snapshot = stage.parent / "private-preview.safetensors"
    _snapshot(run, manifest, options, step, snapshot, torch)
    source, mask = _prepare_source(config, items, stage)
    is_video = options.model in VIDEO_MODELS
    output = stage / ("sample.mp4" if is_video else "sample.png")
    def cancelled():
        cancel()
        return False
    def status(_percent, message):
        progress(None, f"Preview {step}: {message}")
    # Keep the fixed seed independent of all training RNGs, including the
    # process-global Python state. The checkpoint also restores training RNGs.
    python_state = random.getstate()
    index = torch.device(options.device).index
    devices = [torch.cuda.current_device() if index is None else index] if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices), _private_reference(folder, snapshot, manifest, cache_dir) as (ref, digest):
            selection = (LoraSelection(ref, 1.0),)
            if is_video:
                from .video_generation import VideoGenerationOptions, generate_video
                from .video import poster
                inference = VideoGenerationOptions(model=options.model, prompt=config["prompt"],
                    width=RESOLUTION, height=RESOLUTION, frames=VIDEO_FRAMES, seed=config["seed"],
                    device=options.device, loras=selection)
                generate_video(inference, output, cache_dir=cache_dir, offline=True,
                               progress=status, cancelled=cancelled)
                with poster(output) as image:
                    image.save(stage / "poster.png")
                bitmap = stage / "poster.png"
            else:
                from .diffusion import DiffusionOptions, run_diffusion
                dimensions = {"width": RESOLUTION, "height": RESOLUTION} if config["mode"] == "generate" else {}
                inference = DiffusionOptions(model=options.model, mode=config["mode"], prompt=config["prompt"],
                    checkpoint=options.checkpoint, seed=config["seed"], device=options.device,
                    backend="diffusers", offload="group" if options.model in FLUX_MODELS else "sequential",
                    loras=selection, working_edge=RESOLUTION, **dimensions)
                run_diffusion(inference, output, source=source, mask=mask, cache_dir=cache_dir,
                              offline=True, progress=status, cancelled=cancelled)
                bitmap = output
        cancel()
        # The normal inference route already emits bitmaps/frames. Emit a final
        # labelled thumbnail too, so VibeFlow can identify the optimizer boundary.
        # Publish only after the directory has been committed, in render_if_due.
        return {"file": output.name, "thumbnail": bitmap.name, "sha256": sha256_file(output),
                "adapter_sha256": digest, "inference_steps": inference.steps,
                "kind": "video" if is_video else "image"}
    finally:
        random.setstate(python_state)
        snapshot.unlink(missing_ok=True)


def _publish(path, manifest, step, total, model):
    from PIL import Image
    from . import moves
    @moves.bitmap_job("training-preview")
    def emit():
        with Image.open(path) as opened:
            moves.publish_bitmap(opened.convert("RGB"), "training-preview",
                                 training_run_id=manifest["run_id"], optimizer_step=step,
                                 optimizer_steps=total, model_id=model)
    emit()


def render_if_due(folder, run, manifest, options, items, step, cache_dir, progress, cancel):
    """Render one optional sample; keep a durable per-step receipt, fail soft.

    Called only after the trainer stack has unwound. A cancelled preview leaves
    the checkpoint intact. A committed receipt makes retries idempotent.
    """
    from .network import atomic_json
    from .temporary import TemporaryDirectory

    config = manifest.get("preview")
    if not due(config, step, options.steps):
        return
    cancel()
    root = run / "previews"
    dest = root / f"step-{step:06d}"
    try:
        if root.is_symlink() or dest.is_symlink():
            raise UpscaleError("Unsafe training preview directory.")
        root.mkdir(exist_ok=True)
        if dest.exists():
            receipt = dest / "preview.json"
            if not dest.is_dir() or receipt.is_symlink() or not receipt.is_file():
                raise UpscaleError("Invalid existing training preview receipt.")
            previous = json.loads(receipt.read_text(encoding="utf-8"))
            if (not isinstance(previous, dict) or previous.get("run_id") != manifest["run_id"]
                    or previous.get("optimizer_step") != step or previous.get("settings") != config
                    or previous.get("status") not in {"complete", "failed"}):
                raise UpscaleError("Existing training preview receipt has a different identity.")
            return
    except (OSError, ValueError, UpscaleError) as exc:
        progress(None, f"Preview {step} storage unavailable; training will continue: {exc}")
        return
    progress(None, f"Training preview at optimizer step {step}/{options.steps} · training model released")
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    record = {"version": 1, "run_id": manifest["run_id"], "optimizer_step": step,
              "cumulative_step": manifest.get("continuation", {}).get("prior_optimizer_steps", 0) + step,
              "model": options.model, "target": manifest["target"], "settings": config}
    try:
        with TemporaryDirectory(prefix=".preview-", dir=root) as scratch:
            stage = Path(scratch) / "result"
            stage.mkdir()
            try:
                result = _render(folder, run, manifest, options, config, items, step, stage,
                                 cache_dir, progress, cancel)
            except (DownloadCancelled, KeyboardInterrupt):
                raise
            except Exception as exc:
                # Never publish a partial image, video or adapter on failure.
                progress(None, f"Preview {step} failed; training will continue: {exc}")
                stage = Path(scratch) / "failed"
                stage.mkdir()
                record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            else:
                record.update(status="complete", **result)
            cancel()
            atomic_json(stage / "preview.json", record)
            stage.rename(dest)
        if record["status"] == "complete":
            progress(None, f"Saved training preview {step}: {dest / record['file']}")
            try:
                _publish(dest / record["thumbnail"], manifest, step, options.steps, options.model)
            except Exception as exc:
                # IPC is optional; the saved preview remains valid.
                progress(None, f"Preview notification unavailable: {exc}")
    except (DownloadCancelled, KeyboardInterrupt):
        raise
    except OSError as exc:
        # A preview is optional; publication/storage failures must not throw
        # away an otherwise recoverable optimizer boundary.
        progress(None, f"Preview {step} could not be saved; training will continue: {exc}")
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    cancel()
