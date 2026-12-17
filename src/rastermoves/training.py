"""Project-local, captioned training datasets and immutable adapter run records.

Only successful, matching runs are offered for inference. All private data stays
in training/<dataset>/; the inference weight cache is never used for the outputs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from rastermoves.temporary import allocate_file
import uuid

from filelock import FileLock
from PIL import Image

from .checkpoints import resolve_checkpoint
from .downloads import sha256_file
from .errors import DownloadCancelled, UpscaleError
from .network import atomic_json
from .paths import cache_dir as resolve_cache

from .flux import FLUX_MODELS, KONTEXT_MODEL, flux_spec, resolve_flux_component
from .video_generation import VIDEO_MODELS, LIGHTNING, TRAINABLE_VIDEO_MODELS
from .special_training import SPECIAL_TRAINABLE, supports_training as special_supports_training
from .lightning import LIGHTNING_MODELS

TRAINABLE = ("sd15", "sdxl", *FLUX_MODELS, *TRAINABLE_VIDEO_MODELS, *SPECIAL_TRAINABLE, *LIGHTNING_MODELS)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_SUFFIXES = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}
TRAINING_PREFIX = "training:"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}\Z")
_RUN = re.compile(r"[0-9a-f]{32}\Z")
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _name(name):
    if not isinstance(name, str) or not _NAME.fullmatch(name) or name.upper() in _RESERVED:
        raise UpscaleError("Dataset names must be 1–80 letters, numbers, hyphens or underscores (no spaces or paths).")
    return name


def _plain(path):
    if path.is_symlink():
        raise UpscaleError(f"Symlinks are not supported in training datasets: {path.name}")
    return path


def training_root(cache_dir=None):
    # The GUI passes the selected project's models directory; the CLI uses the
    # same convention even when --cache-dir is supplied.
    root = _plain(resolve_cache(cache_dir).resolve().parent / "training")
    root.mkdir(parents=True, exist_ok=True)
    return root


def _read_json(path):
    try:
        data = json.loads(_plain(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("expected object")
        return data
    except (OSError, ValueError) as exc:
        raise UpscaleError(f"Cannot read training record: {path.name}") from exc


def _lock(root):
    return FileLock(str(_plain(root / ".dataset.lock")), timeout=0)


def _write_text(path, text):
    _plain(path)
    fd, temp = allocate_file(path.parent, prefix=".caption-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as out:
            out.write(text.strip() + "\n" if text.strip() else "")
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def create_dataset(name, cache_dir=None, *, trigger=""):
    name = _name(name)
    root = training_root(cache_dir)
    with FileLock(str(_plain(root / ".create.lock")), timeout=10):
        if any(p.name.casefold() == name.casefold() for p in root.iterdir()):
            raise UpscaleError(f"Dataset already exists: {name}")
        folder = root / name
        folder.mkdir()
        try:
            (folder / "images").mkdir()
            (folder / "runs").mkdir()
            atomic_json(folder / "dataset.json", {"version": 1, "name": name, "trigger": trigger.strip(), "created_at": _now()})
        except BaseException:
            shutil.rmtree(folder)
            raise
    return folder


def dataset_dir(name, cache_dir=None):
    folder = _plain(training_root(cache_dir) / _name(name))
    if not folder.is_dir():
        raise UpscaleError(f"Unknown dataset: {name}")
    record = _read_json(folder / "dataset.json")
    if record.get("version") != 1 or record.get("name") != name or not isinstance(record.get("trigger"), str):
        raise UpscaleError(f"Invalid dataset manifest: {name}")
    for part in ("images", "runs"):
        if not _plain(folder / part).is_dir():
            raise UpscaleError(f"Dataset is missing its {part} folder: {name}")
    return folder


def datasets(cache_dir=None):
    found = []
    for path in sorted(training_root(cache_dir).iterdir(), key=lambda p: p.name.casefold()):
        if not path.is_symlink() and path.is_dir() and _NAME.fullmatch(path.name) and (path / "dataset.json").is_file():
            try:
                dataset_dir(path.name, cache_dir)
            except UpscaleError:
                continue
            found.append(path.name)
    return found


@dataclass(frozen=True)
class Sample:
    path: Path
    caption: str

    @property
    def caption_path(self):
        return self.path.with_name(self.path.name + ".txt")


def samples(folder, *, include_video=False):
    allowed = IMAGE_SUFFIXES | VIDEO_SUFFIXES if include_video else IMAGE_SUFFIXES
    result = []
    for path in sorted(_plain(folder / "images").iterdir(), key=lambda p: p.name.casefold()):
        if path.suffix.lower() not in allowed:
            continue
        if not _plain(path).is_file():
            raise UpscaleError(f"Invalid training image: {path.name}")
        caption_path = _plain(path.with_name(path.name + ".txt"))
        try:
            caption = caption_path.read_text(encoding="utf-8-sig").strip() if caption_path.exists() else ""
        except (OSError, UnicodeError) as exc:
            raise UpscaleError(f"Cannot read caption for {path.name}; save it as UTF-8 text.") from exc
        result.append(Sample(path, caption))
    return result


def import_images(name, paths, cache_dir=None):
    folder = dataset_dir(name, cache_dir)
    imported = []
    with _lock(folder):
        for path in map(Path, paths):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES | VIDEO_SUFFIXES:
                raise UpscaleError(f"Choose a supported image or video: {path.name}")
            try:
                if path.suffix.lower() in VIDEO_SUFFIXES:
                    from .video import poster
                    poster(path)  # verify a decodable video track before copying
                else:
                    with Image.open(path) as image:
                        if getattr(image, "n_frames", 1) != 1:
                            raise UpscaleError(f"Training requires a still image or video file: {path.name}")
                        image.verify()
            except (OSError, ValueError) as exc:
                raise UpscaleError(f"Cannot read training media: {path.name}") from exc
            caption = ""
            for candidate in (path.with_name(path.name + ".txt"), path.with_suffix(".txt")):
                if candidate.is_file():
                    caption = candidate.read_text(encoding="utf-8-sig").strip()
                    break
            # Preserve original bytes, but use portable unique names (including
            # when two different source folders contain the same filename).
            stem = re.sub(r"[^A-Za-z0-9_-]", "_", path.stem)[:70] or "image"
            dest = folder / "images" / f"{stem}-{uuid.uuid4().hex[:12]}{path.suffix.lower()}"
            fd, temp = allocate_file(dest.parent, prefix=".image-")
            os.close(fd)
            try:
                shutil.copyfile(path, temp)
                _write_text(dest.with_name(dest.name + ".txt"), caption)
                os.replace(temp, dest)
            finally:
                Path(temp).unlink(missing_ok=True)
            imported.append(dest.name)
    return imported


def set_caption(name, image, caption, cache_dir=None):
    folder = dataset_dir(name, cache_dir)
    with _lock(folder):
        sample = next((s for s in samples(folder, include_video=True) if s.path.name == image), None)
        if sample is None:
            raise UpscaleError(f"No such image in dataset: {image}")
        _write_text(sample.caption_path, caption)


def set_trigger(name, trigger, cache_dir=None):
    folder = dataset_dir(name, cache_dir)
    with _lock(folder):
        manifest = _read_json(folder / "dataset.json")
        manifest["trigger"] = trigger.strip()
        atomic_json(folder / "dataset.json", manifest)


def dataset_stamp(folder, *, full=False, cancel=lambda: None, include_video=False):
    """Fast scan for UI; cryptographic image fingerprint for training/publication."""
    trigger = _read_json(folder / "dataset.json")["trigger"]
    digest = hashlib.sha256()
    for sample in samples(folder, include_video=include_video):
        cancel()
        stat = sample.path.stat()
        image = sha256_file(sample.path, progress=lambda *_: cancel()) if full else [stat.st_size, stat.st_mtime_ns]
        digest.update(json.dumps([sample.path.name, sample.caption, image], ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    digest.update(trigger.encode("utf-8"))
    return digest.hexdigest()


def require_captioned(folder, *, include_video=False):
    items = samples(folder, include_video=include_video)
    if not items:
        raise UpscaleError("Import at least one training image or clip first." if include_video else "Import at least one training image first.")
    missing = [s.path.name for s in items if not s.caption]
    if missing:
        raise UpscaleError(f"Caption every {'image/clip' if include_video else 'image'} before training ({len(missing)} missing): {', '.join(missing[:3])}")
    return items


def training_supported(model, mode="generate"):
    # Only recipes with both a trainer and a compatible inference loader.
    if model in LIGHTNING_MODELS:
        return mode == "generate"
    if model in SPECIAL_TRAINABLE:
        return special_supports_training(model, mode)
    if model in VIDEO_MODELS:
        return mode == "generate"
    if model in FLUX_MODELS:
        return mode == "edit" or (mode == "generate" and model != KONTEXT_MODEL)
    return model in {"sd15", "sdxl"} and mode in {"generate", "edit", "repaint"}


def training_route(model, mode):
    if model in SPECIAL_TRAINABLE:
        return "generate"  # Z-Image uses one concept adapter for all three workflows.
    return "edit" if model == KONTEXT_MODEL else "repaint" if mode == "repaint" else "generate"


def training_resolution(model):
    # Keep training at a conservative starting size on consumer GPUs.
    if model in LIGHTNING_MODELS or model in SPECIAL_TRAINABLE:
        return 512
    if model in VIDEO_MODELS:
        return 256
    return 512 if model == "sd15" or model in FLUX_MODELS else 768


def target_identity(model, checkpoint, mode, cache_dir=None, *, full=False, cancel=lambda: None, offline=False):
    if not training_supported(model, mode):
        raise UpscaleError(f"No training provider and compatible adapter loader for {model} / {mode} yet.")
    route = training_route(model, mode)
    if model in LIGHTNING_MODELS:
        if checkpoint:
            raise UpscaleError("Lightning training requires its pinned distilled UNet.")
        from .lightning import identity
        cancel()
        return identity(model)
    if model in SPECIAL_TRAINABLE:
        if checkpoint:
            raise UpscaleError("SANA/Z-Image/PixArt training requires the pinned catalogued base.")
        from .special_training import special_identity
        return special_identity(model, cache_dir, offline=offline or not full, cancel=cancel)
    if model in VIDEO_MODELS:
        if checkpoint:
            raise UpscaleError("Video training requires the pinned catalogued recipe.")
        from .video_training import video_identity
        return video_identity(model, cache_dir, offline=offline or not full, cancel=cancel)
    if model in FLUX_MODELS:
        if checkpoint:
            raise UpscaleError("FLUX training uses the exact catalogued GGUF transformer, not a local SD checkpoint.")
        spec = flux_spec(model)
        # In a selector, never resolve a mutable branch over the network. The
        # first actual training run may establish the official auxiliary pin.
        base = resolve_flux_component(model, cache_dir, offline=offline or not full)
        return {"family": model, "mode": route, "repo_id": base.repo_id, "revision": base.revision,
                "gguf_repo": spec.gguf_repo, "gguf_revision": spec.gguf_revision,
                "gguf_sha256": spec.gguf_sha256}
    if checkpoint:
        info = resolve_checkpoint(checkpoint, cache_dir, mode=route)
        if info.family != model:
            raise UpscaleError("Checkpoint architecture does not match the training model.")
        stat = info.path.stat()
        record = {"family": model, "mode": route, "checkpoint": info.name,
                  "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        if full:
            record["sha256"] = sha256_file(info.path, progress=lambda *_: cancel())
        return record
    from .diffusion import DiffusionOptions, model_component
    base = model_component(DiffusionOptions(mode=route, model=model))
    return {"family": model, "mode": route, "repo_id": base.repo_id, "revision": base.revision}


def _matches(stored, expected):
    return all(stored.get(key) == value for key, value in expected.items())


def _adapter_record(name, cache_dir=None):
    if not isinstance(name, str) or not name.startswith(TRAINING_PREFIX):
        raise UpscaleError("Expected a training adapter reference.")
    parts = name[len(TRAINING_PREFIX):].split("/")
    if len(parts) != 2 or not _RUN.fullmatch(parts[1]):
        raise UpscaleError("Invalid training adapter reference.")
    # Private previews use an unlisted, context-local reference. Normal
    # inference and dataset discovery still require a completed run on disk.
    from .training_preview import private_record
    private = private_record(name, cache_dir)
    if private is not None:
        return private
    folder = dataset_dir(parts[0], cache_dir)
    run = _plain(folder / "runs" / parts[1])
    manifest = _read_json(run / "run.json")
    path = _plain(run / "adapter.safetensors")
    if (manifest.get("status") != "complete" or manifest.get("run_id") != parts[1]
            or manifest.get("dataset") != parts[0] or not path.is_file()):
        raise UpscaleError("Training adapter is not a completed run.")
    return folder, path, manifest


def resolve_trained_adapter(name, cache_dir=None, *, family, mode, checkpoint=None, verify_target=False):
    _folder, path, record = _adapter_record(name, cache_dir)
    target = record.get("target", {})
    if target.get("family") != family or target.get("mode") != training_route(family, mode) or not training_supported(family, mode):
        raise UpscaleError("Training adapter is for another model or workflow.")
    if verify_target:
        # Explicit old run references remain usable for reproducibility; the
        # dataset selector itself only selects runs matching current data.
        expected = target_identity(family, checkpoint, mode, cache_dir, full=True, offline=True)
        if not _matches(target, expected):
            raise UpscaleError("Training adapter is for a different or changed base checkpoint. Select the dataset to train again.")
        if sha256_file(path) != record.get("adapter_sha256"):
            raise UpscaleError("Trained adapter checksum changed; retrain the dataset.")
    return path


def ready_adapter(name, model, checkpoint, mode, cache_dir=None):
    folder = dataset_dir(name, cache_dir)
    # Avoid resolving an unpinned auxiliary snapshot when there is no prior run.
    runs = list((folder / "runs").iterdir())
    if not any(run.is_dir() and not run.is_symlink() and (run / "run.json").is_file() for run in runs):
        return None
    try:
        expected = target_identity(model, checkpoint, mode, cache_dir)
    except UpscaleError:
        if model in FLUX_MODELS and flux_spec(model).component is None:
            return None  # KV's auxiliary pin can be established by training.
        if model in (*VIDEO_MODELS, *SPECIAL_TRAINABLE):
            return None  # No usable pinned identity; training must resolve/validate it.
        raise
    stamp = dataset_stamp(folder, include_video=model in VIDEO_MODELS)
    ready = []
    for run in runs:
        if run.is_symlink() or not run.is_dir() or not _RUN.fullmatch(run.name):
            continue
        ref = f"{TRAINING_PREFIX}{name}/{run.name}"
        try:
            _, path, record = _adapter_record(ref, cache_dir)
            if (record.get("dataset_stamp") == stamp and _matches(record.get("target", {}), expected)
                    and path.stat().st_size == record.get("adapter_size")):
                ready.append((record.get("completed_at", ""), ref))
        except (OSError, UpscaleError):
            continue
    return max(ready)[1] if ready else None


@dataclass(frozen=True)
class TrainingOptions:
    model: str = "sd15"
    checkpoint: str | None = None
    mode: str = "generate"
    steps: int = 600
    rank: int = 8
    resolution: int | None = None
    learning_rate: float = 0.0001
    seed: int = 42
    device: str = "cuda"
    precision: str = "auto"
    video_frames: int | None = None
    training_offload: str = "auto"
    checkpoint_every: int = 25  # 0 disables private interruption recovery
    gradient_accumulation: int = 1  # physical batch remains one sample
    lr_schedule: str = "constant"
    warmup_steps: int = 0
    min_lr_ratio: float = 0.1

    def __post_init__(self):
        if self.model in VIDEO_MODELS and self.video_frames is None:
            object.__setattr__(self, "video_frames", 9)
        if self.resolution is None:
            object.__setattr__(self, "resolution", training_resolution(self.model))

    def validate(self):
        if not training_supported(self.model, self.mode):
            raise UpscaleError("No supported LoRA training recipe for this model/workflow.")
        from .training_batch import size
        size(self)
        if type(self.checkpoint_every) is not int or not 0 <= self.checkpoint_every <= 100000:
            raise UpscaleError("Checkpoint interval must be 0–100000 optimizer steps (0 disables recovery).")
        if self.training_offload not in {"auto", "none", "linear"}:
            raise UpscaleError("Choose training offload auto, none or linear.")
        if self.training_offload == "linear" and self.model not in (*SPECIAL_TRAINABLE, *FLUX_MODELS, *VIDEO_MODELS, *LIGHTNING_MODELS):
            raise UpscaleError("Frozen-linear training streaming is currently supported only for SANA, Z-Image, PixArt, SD3.5, FLUX GGUF, video and SDXL Lightning recipes.")
        if self.model in LIGHTNING_MODELS and (self.checkpoint or self.precision not in {"auto", "bf16"}):
            raise UpscaleError("Lightning training requires its pinned distilled base and BF16-capable CUDA.")
        if self.model in SPECIAL_TRAINABLE:
            if self.checkpoint or self.precision not in {"auto", "bf16"}:
                raise UpscaleError("SANA/Z-Image/PixArt/SD3.5 training requires the pinned base and BF16-capable CUDA.")
        if self.model in VIDEO_MODELS:
            spec = VIDEO_MODELS[self.model]
            if self.checkpoint or self.precision not in {"auto", "bf16"}:
                raise UpscaleError("Video training requires the pinned base and BF16-capable CUDA.")
            maximum = 16 if self.model == LIGHTNING else 33
            if type(self.video_frames) is not int or not 9 <= self.video_frames <= maximum or (self.video_frames - 1) % spec.frame_stride:
                raise UpscaleError(f"Video training clip frames must be 9–{maximum}, of the form 1 + n×{spec.frame_stride}.")
            if type(self.resolution) is not int or not 256 <= self.resolution <= 512:
                raise UpscaleError("Video training uses 256–512px square crops; start at 256px on 8 GB.")
        elif self.video_frames is not None:
            raise UpscaleError("--video-frames applies only to video training recipes.")
        if self.model in FLUX_MODELS and (self.checkpoint or self.precision == "fp16"):
            raise UpscaleError("FLUX GGUF training uses the exact catalogued base and auto/BF16/FP32 precision.")
        if type(self.steps) is not int or not 1 <= self.steps <= 100000:
            raise UpscaleError("Training steps must be 1–100000.")
        if type(self.rank) is not int or not 1 <= self.rank <= 128:
            raise UpscaleError("LoRA rank must be 1–128.")
        if type(self.resolution) is not int or not 256 <= self.resolution <= 1536 or self.resolution % 64:
            raise UpscaleError("Training resolution must be a multiple of 64 between 256 and 1536.")
        if not math.isfinite(self.learning_rate) or not 0 < self.learning_rate <= 0.01:
            raise UpscaleError("Learning rate must be positive and no greater than 0.01.")
        from .training_schedule import validate as validate_schedule
        validate_schedule(self)
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise UpscaleError("Seed must be a nonnegative integer below 2^63.")
        if not re.fullmatch(r"cuda(?::[0-9]+)?", self.device) or self.precision not in {"auto", "bf16", "fp16", "fp32"}:
            raise UpscaleError("Training requires CUDA and auto, BF16, FP16 or FP32 precision.")
        return self


def training_runs(name, cache_dir=None):
    """List run metadata without materializing private checkpoint tensors."""
    from .training_checkpoint import STATE, CACHE, binding, peek
    folder = dataset_dir(name, cache_dir)
    result = []
    for run in sorted((folder / "runs").iterdir()):
        if run.is_symlink() or not run.is_dir() or not _RUN.fullmatch(run.name):
            continue
        try:
            record = _read_json(run / "run.json")
            if record.get("dataset") != name or record.get("run_id") != run.name:
                continue
            opts = record.get("options", {})
            if not isinstance(opts, dict):
                continue
            row = {"run_id": run.name, "status": record.get("status"), "model": opts.get("model"),
                   "steps": opts.get("steps"), "checkpoint_step": None, "resumable": False,
                   "continuable": False, "total_optimizer_steps": (record.get("total_optimizer_steps", opts.get("steps"))
                       if record.get("status") == "complete" else None),
                   "continuation": record.get("continuation"), "started_at": record.get("started_at", "")}
            if row["status"] == "complete":
                adapter = _plain(run / "adapter.safetensors")
                row["continuable"] = (adapter.is_file() and adapter.stat().st_size == record.get("adapter_size"))
            if row["status"] in {"running", "failed", "cancelled"} and (run / STATE).exists():
                try:
                    header = peek(run / STATE, binding(record))
                    row.update(checkpoint_step=header["step"], resumable=(run / CACHE).is_file() and not (run / CACHE).is_symlink())
                except (OSError, ValueError, KeyError, UpscaleError) as exc:
                    row["checkpoint_error"] = str(exc)
            result.append(row)
        except (OSError, ValueError, UpscaleError):
            continue
    return sorted(result, key=lambda row: row["started_at"])


def resume_dataset(name, run_id, cache_dir=None, *, offline=False, progress=None, cancelled=None):
    """Continue the same incomplete run with its original immutable options."""
    return train_dataset(name, None, cache_dir, offline=offline, progress=progress,
                         cancelled=cancelled, resume_run=run_id)


def continue_dataset(name, run_id, cache_dir=None, *, steps, learning_rate=None, checkpoint_every=None,
                     offline=False, progress=None, cancelled=None, preview_every=0, preview_prompt=None,
                     encoded_cache=None, gradient_accumulation=None, lr_schedule=None,
                     warmup_steps=None, min_lr_ratio=None):
    """Start a new stage from a completed adapter, using the current dataset.

    The original optimizer is not retained after completion. Only the trained
    A/B weights are inherited. Model, base identity, rank and workflow cannot
    be changed. Other training options are inherited unless explicitly allowed.
    """
    return train_dataset(name, None, cache_dir, offline=offline, progress=progress,
                         cancelled=cancelled, parent_run=run_id, additional_steps=steps,
                         learning_rate=learning_rate, checkpoint_every=checkpoint_every,
                         preview_every=preview_every, preview_prompt=preview_prompt, encoded_cache=encoded_cache,
                         gradient_accumulation=gradient_accumulation, lr_schedule=lr_schedule,
                         warmup_steps=warmup_steps, min_lr_ratio=min_lr_ratio)


def train_dataset(name, options, cache_dir=None, *, offline=False, progress=None, cancelled=None,
                  resume_run=None, parent_run=None, additional_steps=None, learning_rate=None,
                  checkpoint_every=None, preview_every=0, preview_prompt=None, encoded_cache=None,
                  gradient_accumulation=None, lr_schedule=None, warmup_steps=None, min_lr_ratio=None):
    """Create, resume or warm-start a run; publish only after successful checks."""
    from .training_backend import train_sd_lora
    from .lightning_training import train_lightning_lora
    from .flux_training import train_flux_lora
    from .video_training import train_video_lora
    from .special_training import train_special_lora
    from .lora import inspect_lora
    from . import training_cache, training_checkpoint, training_continuation, training_preview
    if encoded_cache is not None:
        training_cache.validate_policy(encoded_cache)
    folder = dataset_dir(name, cache_dir)

    def cancel():
        if cancelled and cancelled():
            raise DownloadCancelled("Training cancelled. No adapter was published.")

    with _lock(folder):
        resumed = resume_run is not None
        continuing = parent_run is not None
        if (resumed and continuing) or (not continuing and any(v is not None for v in
                (additional_steps, learning_rate, checkpoint_every, gradient_accumulation,
                 lr_schedule, warmup_steps, min_lr_ratio))):
            raise UpscaleError("Choose either resume or continuation; continuation settings need a completed parent.")
        warm_start = lineage = parent_target = None
        if resumed:
            if options is not None or preview_every != 0 or preview_prompt is not None or encoded_cache is not None:
                raise UpscaleError("Resume uses the original run settings; overrides are not allowed.")
            if not isinstance(resume_run, str) or not _RUN.fullmatch(resume_run):
                raise UpscaleError("Choose an exact training run ID (32 lowercase hexadecimal characters).")
            run_id = resume_run
            run = _plain(folder / "runs" / run_id)
            manifest = _read_json(run / "run.json")
            if (manifest.get("version") != 1 or manifest.get("dataset") != name
                    or manifest.get("run_id") != run_id or manifest.get("status") not in {"running", "failed", "cancelled"}):
                raise UpscaleError("Only incomplete runs belonging to this dataset can be resumed.")
            try:
                options = TrainingOptions(**manifest["options"]).validate()
                # Older manifests imply constant LR, no warmup and batch one
                # when those settings are absent. Do not rewrite their binding.
                saved_options = {"gradient_accumulation": 1, "lr_schedule": "constant",
                                 "warmup_steps": 0, "min_lr_ratio": 0.1, **manifest["options"]}
                if options.checkpoint_every == 0 or saved_options != asdict(options):
                    raise ValueError("checkpoint settings changed")
                training_checkpoint.peek(run / training_checkpoint.STATE, training_checkpoint.binding(manifest))
            except (KeyError, TypeError, ValueError) as exc:
                raise UpscaleError("Invalid saved run settings or missing checkpoint identity.") from exc
        elif continuing:
            if options is not None or not isinstance(parent_run, str) or not _RUN.fullmatch(parent_run):
                raise UpscaleError("Choose an exact completed parent run ID from this dataset.")
            _, source, parent = _adapter_record(f"{TRAINING_PREFIX}{name}/{parent_run}", cache_dir)
            try:
                parent_options = TrainingOptions(**parent["options"]).validate()
                parent_target = parent["target"]
                previous_steps = parent.get("total_optimizer_steps", parent_options.steps)
                if type(previous_steps) is not int or previous_steps < parent_options.steps:
                    raise ValueError("invalid cumulative step count")
                options = replace(parent_options, steps=additional_steps,
                                  learning_rate=parent_options.learning_rate if learning_rate is None else learning_rate,
                                  checkpoint_every=parent_options.checkpoint_every if checkpoint_every is None else checkpoint_every,
                                  gradient_accumulation=(parent_options.gradient_accumulation if gradient_accumulation is None
                                                         else gradient_accumulation),
                                  lr_schedule=parent_options.lr_schedule if lr_schedule is None else lr_schedule,
                                  warmup_steps=parent_options.warmup_steps if warmup_steps is None else warmup_steps,
                                  min_lr_ratio=parent_options.min_lr_ratio if min_lr_ratio is None else min_lr_ratio).validate()
            except (KeyError, TypeError, ValueError) as exc:
                raise UpscaleError("Invalid completed parent settings or continuation options.") from exc
            cancel()
            expected = target_identity(options.model, options.checkpoint, options.mode, cache_dir,
                                       full=True, cancel=cancel, offline=True)
            if parent_target != expected:
                raise UpscaleError("Completed parent's exact base identity changed; continuation is not allowed.")
            if not inspect_lora(source).supports(options.model, options.mode):
                raise UpscaleError("Completed parent adapter is incompatible with its recorded model or workflow.")
            warm_start = training_continuation.read_parent(source, parent, cancel)
            lineage = {"method": training_continuation.METHOD, "parent_run_id": parent_run,
                       "parent_adapter_sha256": parent["adapter_sha256"], "prior_optimizer_steps": previous_steps}
        else:
            options.validate()
        is_video = options.model in VIDEO_MODELS
        items = require_captioned(folder, include_video=is_video)
        route = training_route(options.model, options.mode)
        if resumed:
            preview = training_preview.validate(manifest.get("preview"), options, items, route)
        else:
            trigger = _read_json(folder / "dataset.json")["trigger"]
            preview = training_preview.configure(options, items, trigger, route, preview_every, preview_prompt)
        if not resumed:
            run_id = uuid.uuid4().hex
            run = folder / "runs" / run_id
            run.mkdir()
            manifest = {"version": 1, "dataset": name, "run_id": run_id, "status": "running",
                        "started_at": _now(), "options": asdict(options),
                        "encoded_cache_policy": "reuse" if encoded_cache is None else encoded_cache}
            if continuing:
                manifest["continuation"] = lineage
            if preview is not None:
                manifest["preview"] = preview
            atomic_json(run / "run.json", manifest)
        started = not resumed
        partial = _plain(run / "adapter.partial.safetensors")
        final = _plain(run / "adapter.safetensors")
        def report(percent, message):
            with (run / "training.log").open("a", encoding="utf-8") as out:
                out.write(f"{_now()} {message}\n")
            if progress:
                progress(percent, message)
        try:
            cancel()
            report(None, f"Training run {run_id} · fingerprinting captioned dataset and selected base checkpoint")
            stamp = dataset_stamp(folder, include_video=is_video)
            fingerprint = dataset_stamp(folder, full=True, cancel=cancel, include_video=is_video)
            target = target_identity(options.model, options.checkpoint, options.mode, cache_dir, full=True, cancel=cancel, offline=offline or resumed or continuing)
            if continuing and target != parent_target:
                raise UpscaleError("Pinned base changed after parent validation.")
            trigger = _read_json(folder / "dataset.json")["trigger"]
            if resumed:
                # Validate before changing the original manifest or deleting any
                # unfinished output. Dataset mtimes may differ but content may not.
                if manifest.get("dataset_sha256") != fingerprint or manifest.get("target") != target:
                    raise UpscaleError("Training data or pinned base changed; create a new run instead of resuming.")
                manifest.update(status="running", resumed_at=_now())
                manifest.pop("ended_at", None)
                manifest.pop("error", None)
            manifest.update(target=target, dataset_stamp=stamp, dataset_sha256=fingerprint,
                            image_count=sum(s.path.suffix.lower() in IMAGE_SUFFIXES for s in items),
                            video_count=sum(s.path.suffix.lower() in VIDEO_SUFFIXES for s in items), trigger=trigger)
            atomic_json(run / "run.json", manifest)
            started = True
            # Snapshot the exact caption set for audit/reproduction; originals
            # remain in images/ (no copies of trained weights outside this run).
            atomic_json(run / "captions.json", [{"image": s.path.name, "caption": s.caption} for s in items])
            trainer = (train_lightning_lora if options.model in LIGHTNING_MODELS else
                       train_special_lora if options.model in SPECIAL_TRAINABLE else
                       train_video_lora if is_video else train_flux_lora if options.model in FLUX_MODELS else train_sd_lora)
            def verify_encoded_sources():
                if (dataset_stamp(folder, full=True, cancel=cancel, include_video=is_video) != fingerprint
                        or target_identity(options.model, options.checkpoint, options.mode, cache_dir,
                                           full=True, cancel=cancel, offline=True) != target):
                    raise UpscaleError("Training data or pinned base changed during encoding; cache was not saved.")

            # A preview is an opt-in checkpoint boundary. Unwind the trainer,
            # generate using the private snapshot, then restore the exact same
            # run. On a crash during a preview, retry it before resuming.
            restoring = resumed
            if restoring and preview is not None:
                step = training_checkpoint.peek(run / training_checkpoint.STATE,
                                                training_checkpoint.binding(manifest))["step"]
                training_preview.render_if_due(folder, run, manifest, options, items, step,
                                               cache_dir, report, cancel)
            while True:
                pause_at = None
                try:
                    # Resume/preview reload always uses its private run cache.
                    policy = "off" if restoring else manifest.get("encoded_cache_policy", "reuse")
                    with training_cache.scope(folder, manifest, policy=policy, verify=verify_encoded_sources), \
                            training_preview.scope(preview), training_checkpoint.scope(
                            run, training_checkpoint.binding(manifest), options.checkpoint_every,
                            resumed=restoring, warm_start=warm_start):
                        warm_start = None  # Scope owns the source tensors until initialization.
                        inventory = trainer(options, items, partial, trigger=trigger, cache_dir=cache_dir,
                                            offline=offline, progress=report, cancel=cancel)
                except training_preview.PreviewBoundary as boundary:
                    if preview is None or not training_preview.due(preview, boundary.step, options.steps):
                        raise
                    pause_at = boundary.step
                # Do not keep the exception/traceback alive while rendering:
                # it holds the denoiser, optimizer and all their CUDA tensors.
                if pause_at is None:
                    break
                training_preview.render_if_due(folder, run, manifest, options, items, pause_at,
                                               cache_dir, report, cancel)
                restoring = True
            cancel()
            if preview is not None:
                training_preview.render_if_due(folder, run, manifest, options, items, options.steps,
                                               cache_dir, report, cancel)
            cancel()
            report(None, "Validating trained adapter and dataset identity")
            if (dataset_stamp(folder, include_video=is_video) != stamp or dataset_stamp(folder, full=True, cancel=cancel, include_video=is_video) != fingerprint
                    or target_identity(options.model, options.checkpoint, options.mode, cache_dir, full=True, cancel=cancel, offline=True) != target):
                raise UpscaleError("Training data or base weights changed during the run; train again.")
            info = inspect_lora(partial)
            if not info.supports(options.model, options.mode):
                raise UpscaleError("Trained adapter failed the compatibility check.")
            digest = sha256_file(partial, progress=lambda *_: cancel())
            cancel()
            os.replace(partial, final)
            prior = manifest.get("continuation", {}).get("prior_optimizer_steps", 0)
            manifest.update(status="complete", completed_at=_now(), adapter_sha256=digest,
                            adapter_size=final.stat().st_size, base_inventory=inventory,
                            total_optimizer_steps=prior + options.steps)
            atomic_json(run / "run.json", manifest)
        except BaseException as exc:
            if not started:
                raise
            partial.unlink(missing_ok=True)
            final.unlink(missing_ok=True)
            manifest.update(status="cancelled" if isinstance(exc, (DownloadCancelled, KeyboardInterrupt)) else "failed",
                            ended_at=_now(), error=str(exc))
            atomic_json(run / "run.json", manifest)
            raise
        # A committed, complete run must not be downgraded by cleanup failure.
        for filename in (training_checkpoint.STATE, training_checkpoint.CACHE):
            try:
                (run / filename).unlink(missing_ok=True)
            except OSError:
                pass
        return f"{TRAINING_PREFIX}{name}/{run_id}"
