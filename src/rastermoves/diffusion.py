"""Native, local text-to-image, full-frame img2img and masked inpainting.

The existing ControlNet Tile refiner remains a separate workflow. Importing this
module does not import PyTorch or Diffusers or download any weights.
"""
from __future__ import annotations

import gc
import inspect
import json
import math
import os
import re
import shutil
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path, PurePosixPath

from filelock import FileLock
from PIL import Image, ImageOps

from rastermoves.temporary import TemporaryDirectory, allocate_file

from . import __version__, lightning
from .checkpoints import resolve_checkpoint
from .conditioning import (
    CONTROLNETS,
    REFERENCE_ADAPTERS,
    ControlNetSelection,
    load_controlnets,
    load_reference_adapter,
    preprocess_control,
    validate_conditioning_options,
)
from .downloads import Downloader, sha256_file
from .errors import DownloadCancelled, UpscaleError
from .flux import (
    FIXED_GUIDANCE_MODELS,
    FLUX_MODEL,
    FLUX_MODELS,
    KLEIN_KV,
    KLEIN_MODELS,
    KONTEXT_MODEL,
    NO_NEGATIVE_PROMPT,
    REFERENCE_MODELS,
    SCHNELL_MODEL,
    acquire_gguf,
    assemble_flux,
    configure_flux_memory,
    flux_files,
    flux_spec,
    resolve_flux_component,
    validate_flux_config,
)
from .lora import LoraSelection, load_loras, prepare_loras, validate_selections
from .moves import bitmap_job, publish_bitmap
from .native_backend import ENGINES, choose_engine, render_native
from .native_catalog import NATIVE, NATIVE_ONLY
from .network import atomic_json
from .pipeline import _high_bit_depth, _prepare
from .refinement.diffusers_backend import _verify_hub_file, component_files, runtime_versions, select_device
from .refinement.specs import BUILTINS, Component
from .resolution import (
    check_source_size,
    plan_resolution,
    restore_resolution,
    validate_working_edge,
    working_images,
)
from .special_diffusion import SPECIAL, load_special, pipeline_name

MODES = ("generate", "edit", "repaint")
MODELS = ("sd15", "sdxl", *FLUX_MODELS, *NATIVE_ONLY, *SPECIAL, *lightning.LIGHTNING_MODELS)
INPAINT = {
    "sd15": Component("base", "stable-diffusion-v1-5/stable-diffusion-inpainting",
                      "8a4288a76071f7280aedbdb3253bdb9e9d5d84bb", "CreativeML-OpenRAIL-M"),
    "sdxl": Component("base", "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
                      "115134f363124c53c7d878647567d04daf26e41e", "CreativeML-OpenRAIL++-M"),
}
CLASSES = {
    ("sd15", "generate"): "StableDiffusionPipeline",
    ("sd15", "edit"): "StableDiffusionImg2ImgPipeline",
    ("sd15", "repaint"): "StableDiffusionInpaintPipeline",
    ("sdxl", "generate"): "StableDiffusionXLPipeline",
    ("sdxl", "edit"): "StableDiffusionXLImg2ImgPipeline",
    ("sdxl", "repaint"): "StableDiffusionXLInpaintPipeline",
    (FLUX_MODEL, "generate"): "FluxPipeline",
    (FLUX_MODEL, "edit"): "FluxImg2ImgPipeline",
    (KONTEXT_MODEL, "edit"): "FluxKontextPipeline",
    (SCHNELL_MODEL, "generate"): "FluxPipeline",
    (SCHNELL_MODEL, "edit"): "FluxImg2ImgPipeline",
    **{(model, mode): flux_spec(model).snapshot_class
       for model in KLEIN_MODELS for mode in ("generate", "edit")},
}
CLASSES.update({(mid, mode): pipeline_name(mid, mode) for mid, spec in SPECIAL.items() for mode in spec.modes})
CLASSES.update({(mid, "generate"): "StableDiffusionXLPipeline" for mid in lightning.LIGHTNING_MODELS})
CONTROLNET_CLASSES = {
    ("sd15", "generate"): "StableDiffusionControlNetPipeline",
    ("sd15", "edit"): "StableDiffusionControlNetImg2ImgPipeline",
    ("sd15", "repaint"): "StableDiffusionControlNetInpaintPipeline",
    ("sdxl", "generate"): "StableDiffusionXLControlNetPipeline",
    ("sdxl", "edit"): "StableDiffusionXLControlNetImg2ImgPipeline",
    ("sdxl", "repaint"): "StableDiffusionXLControlNetInpaintPipeline",
}
WORKFLOWS = {**CLASSES, **{(mid, mode): "stable-diffusion.cpp"
                             for mid in NATIVE_ONLY for mode in NATIVE[mid].modes}}
# Whole-frame workflows deliberately have a stricter bound than tiled upscaling.
MAX_PIXELS = 4096 * 4096


@dataclass(frozen=True)
class DiffusionOptions:
    mode: str = "generate"
    model: str = "sd15"
    prompt: str = ""
    negative_prompt: str = ""
    width: int | None = None
    height: int | None = None
    strength: float | None = None
    steps: int | None = None
    guidance: float | None = None
    seed: int = 0
    device: str = "auto"
    precision: str = "auto"
    offload: str = "auto"
    checkpoint: str | None = None
    loras: tuple[LoraSelection, ...] = ()
    backend: str = "auto"
    vram_gb: float = 0.0
    working_edge: int = 0  # model default; output dimensions are independent
    controlnets: tuple[ControlNetSelection, ...] = ()
    reference_adapter: str | None = None
    reference_scale: float = 0.6

    def __post_init__(self):
        if self.model in lightning.LIGHTNING_MODELS:
            if self.guidance is None:
                object.__setattr__(self, "guidance", 0.0)
            if self.steps is None:
                object.__setattr__(self, "steps", lightning.LIGHTNING_MODELS[self.model])
        if self.guidance is None:
            object.__setattr__(self, "guidance", flux_spec(self.model).guidance if self.model in FLUX_MODELS else NATIVE[self.model].guidance if self.model in NATIVE_ONLY else SPECIAL[self.model].guidance if self.model in SPECIAL else 7.5)
        if self.steps is None:
            object.__setattr__(self, "steps", flux_spec(self.model).steps if self.model in FLUX_MODELS else NATIVE[self.model].steps if self.model in NATIVE_ONLY else SPECIAL[self.model].steps if self.model in SPECIAL else 30)
        if self.strength is None and not self.is_reference():
            object.__setattr__(self, "strength", 0.65)

    def is_reference(self):
        return self.model in REFERENCE_MODELS or (self.model in NATIVE_ONLY and NATIVE[self.model].reference)

    def validate(self):
        validate_selections(self.loras)
        validate_conditioning_options(self)
        validate_working_edge(self.working_edge)
        if self.backend not in ENGINES:
            raise UpscaleError("Choose auto, sd.cpp or diffusers backend.")
        if isinstance(self.vram_gb, bool) or not isinstance(self.vram_gb, (int, float)) or not math.isfinite(self.vram_gb) or self.vram_gb < 0:
            raise UpscaleError("VRAM budget must be a finite nonnegative number of GiB (0 = automatic).")
        if self.mode not in MODES or self.model not in MODELS or (self.model, self.mode) not in WORKFLOWS:
            raise UpscaleError("Choose a model supporting the requested diffusion workflow.")
        if self.model in NATIVE_ONLY:
            recipe = NATIVE[self.model]
            if self.backend == "diffusers" or self.checkpoint or self.loras:
                raise UpscaleError("This model requires its native recipe; custom SD checkpoints and LoRAs are not supported.")
            if self.precision != "auto" or self.offload not in {"auto", "none"}:
                raise UpscaleError("Native recipes require auto precision and auto/none offload.")
            if recipe.fixed_guidance and self.guidance != recipe.guidance:
                raise UpscaleError(f"This model requires guidance {recipe.guidance:g}.")
            if self.model.startswith("sdxl-lightning-") and self.steps != recipe.steps:
                raise UpscaleError(f"Select the {recipe.steps}-step checkpoint with exactly {recipe.steps} steps.")
            if not recipe.negative and self.negative_prompt.strip():
                raise UpscaleError("Negative prompt text is not supported by this model recipe.")
        elif self.model in lightning.LIGHTNING_MODELS:
            from .training import TRAINING_PREFIX
            if self.backend == "sd.cpp" or self.checkpoint or any(
                    not selection.name.startswith(TRAINING_PREFIX) for selection in self.loras):
                raise UpscaleError("Lightning Diffusers uses its pinned UNet and matching trained dataset adapters only.")
            if (self.steps != lightning.LIGHTNING_MODELS[self.model] or self.guidance != 0
                    or not isinstance(self.negative_prompt, str) or self.negative_prompt.strip()):
                raise UpscaleError("Lightning Diffusers requires its exact step count, guidance 0 and no negative prompt.")
            if self.device != "auto" and not re.fullmatch(r"cuda(?::[0-9]+)?", self.device):
                raise UpscaleError("Lightning Diffusers requires CUDA.")
            if self.precision not in {"auto", "fp16", "fp32"} or self.offload not in {"auto", "none", "model", "sequential"}:
                raise UpscaleError("Use FP16/FP32 and model or sequential CPU offload for Lightning Diffusers.")
        elif self.model in SPECIAL:
            spec = SPECIAL[self.model]
            if self.backend == "sd.cpp" or self.checkpoint:
                raise UpscaleError("This model uses its official Diffusers pipeline; local SD checkpoints do not apply.")
            if self.loras:
                from .special_training import supports_training
                from .training import TRAINING_PREFIX
                if not supports_training(self.model, self.mode) or any(
                        not selection.name.startswith(TRAINING_PREFIX) for selection in self.loras):
                    raise UpscaleError("This model accepts only its own compatible trained dataset adapters.")
                if self.device.startswith(("vulkan", "metal")):
                    raise UpscaleError("Trained special-image LoRAs require the Diffusers backend, not a native GPU device.")
            if self.precision not in {"auto", "bf16", "fp32"} or self.offload not in {"auto", "model", "sequential", "none"}:
                raise UpscaleError("Use BF16/FP32 and CUDA model or sequential offload for this model.")
            if not spec.negative and self.negative_prompt.strip():
                raise UpscaleError("Negative prompt text is not supported by this model recipe.")
            if spec.fixed_guidance and self.guidance != spec.guidance:
                raise UpscaleError(f"This model requires guidance {spec.guidance:g}.")
        elif self.model in FLUX_MODELS:
            if self.checkpoint is not None:
                raise UpscaleError("Select the built-in FLUX GGUF model; place the exact published GGUF in models/checkpoints if available.")
            if self.loras:
                from .training import TRAINING_PREFIX
                if any(not selection.name.startswith(TRAINING_PREFIX) for selection in self.loras):
                    raise UpscaleError("FLUX currently accepts its own trained dataset LoRAs only; SD and unverified external adapters are incompatible.")
                if self.backend == "sd.cpp" or self.device.startswith(("vulkan", "metal")):
                    raise UpscaleError("Trained FLUX LoRAs require the CUDA Diffusers backend; choose auto or diffusers.")
            if self.backend != "sd.cpp" and self.device not in {"auto", "cuda"} and not self.device.startswith("cuda:") and not (self.backend == "auto" and self.device.startswith(("vulkan", "metal"))):
                raise UpscaleError("FLUX GGUF currently requires NVIDIA CUDA.")
            if self.offload == "sequential":
                raise UpscaleError("FLUX GGUF requires group offload rather than sequential CPU offload.")
            if self.precision == "fp16":
                raise UpscaleError("Choose auto (BF16), bf16 or fp32 for FLUX GGUF.")
        elif self.precision == "bf16" or self.offload == "group":
            raise UpscaleError("BF16 and group offload are currently available only for FLUX GGUF.")
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise UpscaleError("Enter a nonempty prompt.")
        if not isinstance(self.negative_prompt, str):
            raise UpscaleError("Negative prompt must be text.")
        if self.model in NO_NEGATIVE_PROMPT and self.negative_prompt.strip():
            raise UpscaleError("Negative prompt text is not supported for this FLUX model.")
        if self.model in FIXED_GUIDANCE_MODELS and self.guidance != flux_spec(self.model).guidance:
            raise UpscaleError(f"This distilled FLUX model uses fixed guidance {flux_spec(self.model).guidance:g}.")
        if type(self.steps) is not int or not 1 <= self.steps <= 1000:
            raise UpscaleError("Steps must be an integer from 1 to 1000.")
        if self.model.startswith("sana-sprint-"):
            from .sprint_training import inference_schedule
            inference_schedule(self.steps)
        if self.model == "pixart-alpha-512-diffusers" and self.steps < 2:
            raise UpscaleError("PixArt Alpha with DPM-Solver requires at least two inference steps.")
        if self.model == "sd-turbo" and self.steps > 4:
            raise UpscaleError("SD-Turbo supports one to four sampling steps.")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise UpscaleError("Seed must be an integer from 0 to 2**63-1.")
        if not math.isfinite(self.effective_guidance()) or self.effective_guidance() < 0:
            raise UpscaleError("Guidance must be finite and nonnegative.")
        if self.is_reference():
            if self.strength is not None:
                raise UpscaleError("This model uses reference-image conditioning; --strength does not apply.")
        else:
            if not math.isfinite(self.strength) or not 0 < self.strength <= 1:
                raise UpscaleError("Strength must be greater than zero and at most one.")
            if self.mode != "generate" and int(self.steps * self.strength) < 1:
                raise UpscaleError("Strength and steps must permit at least one denoising step.")
        if self.mode != "generate" and (self.width is not None or self.height is not None):
            raise UpscaleError("Edit/repaint preserve source dimensions; resize the input explicitly first.")
        if self.mode == "generate":
            width, height = self.dimensions()
            multiple = self.size_multiple()
            if any(type(n) is not int or n < 64 or n % multiple for n in (width, height)):
                if multiple == 8:
                    raise UpscaleError("Generation dimensions must be multiples of eight, at least 64 pixels.")
                raise UpscaleError(f"Generation dimensions must be multiples of {multiple}, at least 64 pixels.")
            check_source_size(width, height)
        if self.offload not in {"auto", "none", "model", "sequential", "group"}:
            raise UpscaleError("Choose auto, none, model, sequential or group CPU offload.")
        if self.precision not in {"auto", "fp16", "fp32", "bf16"}:
            raise UpscaleError("Choose auto, fp16, fp32 or bf16 precision.")
        return self

    def effective_guidance(self):
        return self.guidance if self.guidance is not None else (flux_spec(self.model).guidance if self.model in FLUX_MODELS else NATIVE[self.model].guidance if self.model in NATIVE_ONLY else SPECIAL[self.model].guidance if self.model in SPECIAL else 7.5)

    def effective_offload(self):
        return self.offload if self.offload != "auto" else ("group" if self.model in FLUX_MODELS else "sequential" if self.model in lightning.LIGHTNING_MODELS else "none")

    def size_multiple(self):
        return SPECIAL[self.model].multiple if self.model in SPECIAL else NATIVE[self.model].multiple if self.model in NATIVE_ONLY else 16 if self.model in FLUX_MODELS else 8

    def effective_working_edge(self):
        if self.working_edge:
            return self.working_edge
        if self.model in NATIVE_ONLY:
            return NATIVE[self.model].resolution
        if self.model in SPECIAL:
            return SPECIAL[self.model].resolution
        return 512 if self.model == "sd15" else 1024

    def dimensions(self):
        default = NATIVE[self.model].resolution if self.model in NATIVE_ONLY else 512 if self.model == "sd15" else 1024
        return (default if self.width is None else self.width,
                default if self.height is None else self.height)


def pipeline_class_name(options):
    """Report the actual structural-conditioning pipeline, not just its base."""
    classes = CONTROLNET_CLASSES if options.controlnets else CLASSES
    return classes[options.model, options.mode]


def _check_size(w, h):
    if min(w, h) < 1 or max(w, h) > 4096 or w * h > MAX_PIXELS:
        raise UpscaleError("Whole-image diffusion is limited to 4096 pixels on either axis; resize first.")


def model_component(options, *, cache_dir=None, offline=False, status=lambda _message: None):
    if options.model in FLUX_MODELS:
        return resolve_flux_component(options.model, cache_dir, offline=offline, status=status)
    return INPAINT[options.model] if options.mode == "repaint" else BUILTINS[options.model + "-tile"].base


def _variant(options):
    # This specific SD1.5 inpainting mirror only publishes safetensors in fp16.
    # The loader casts to the requested inference dtype, including fp32 on CPU.
    return "fp16" if options.mode == "repaint" and options.model == "sd15" else None


def _files(options, component):
    if options.model in FLUX_MODELS:
        return flux_files(options.model)
    names = component_files(component, options.model)
    if _variant(options):
        names = [name.replace(".safetensors", ".fp16.safetensors") for name in names]
    return names


def _validate_config(options, root):
    if options.model in FLUX_MODELS:
        return validate_flux_config(root, model=options.model)
    index = json.loads((root / "model_index.json").read_text(encoding="utf-8"))
    unet = json.loads((root / "unet/config.json").read_text(encoding="utf-8"))
    expected_class = CLASSES[options.model, "repaint" if options.mode == "repaint" else "generate"]
    if index.get("_class_name") != expected_class:
        raise UpscaleError(f"Expected {expected_class}, not a custom pipeline.")
    required = {
        "vae": ["diffusers", "AutoencoderKL"],
        "unet": ["diffusers", "UNet2DConditionModel"],
        "text_encoder": ["transformers", "CLIPTextModel"],
        "tokenizer": ["transformers", "CLIPTokenizer"],
    }
    if options.model == "sdxl":
        required.update(text_encoder_2=["transformers", "CLIPTextModelWithProjection"],
                        tokenizer_2=["transformers", "CLIPTokenizer"])
    else:
        required.update(feature_extractor=["transformers", "CLIPImageProcessor"],
                        safety_checker=["stable_diffusion", "StableDiffusionSafetyChecker"])
    if any(index.get(key) != value for key, value in required.items()):
        raise UpscaleError("Diffusion model has missing or unapproved components.")
    schedulers = {"DDIMScheduler", "PNDMScheduler", "EulerDiscreteScheduler", "DPMSolverMultistepScheduler"}
    scheduler = index.get("scheduler")
    if (not isinstance(scheduler, list) or len(scheduler) != 2 or scheduler[0] != "diffusers"
            or scheduler[1] not in schedulers):
        raise UpscaleError("Unapproved diffusion scheduler.")
    if any(isinstance(value, list) and key not in {*required, "scheduler"} for key, value in index.items()):
        raise UpscaleError("Unapproved additional pipeline component.")
    if (unet.get("in_channels") != (9 if options.mode == "repaint" else 4)
            or unet.get("cross_attention_dim") != (768 if options.model == "sd15" else 2048)):
        raise UpscaleError("Incompatible diffusion UNet; repaint requires a dedicated nine-channel model.")


def _cancel(cancelled):
    if cancelled and cancelled():
        raise DownloadCancelled("Diffusion cancelled; no new output was published.")


def _status(progress, message, percent=None):
    if progress is not None:
        progress(percent, message)


def _bytes_text(done, total):
    # Explicit units, and no invented total or transfer percentage.
    done_mib = done / 1024**2
    if total and total > 0:
        return f"{done_mib:,.1f} / {total / 1024**2:,.1f} MiB"
    return f"{done_mib:,.1f} MiB (total unknown)"


def _byte_progress(progress, label, *, rate=False):
    """Throttle real byte counts; progress is local to the named operation."""
    last_time = None
    started = None
    initial = None

    def update(done, total):
        nonlocal last_time, initial, started
        now = time.monotonic()
        if initial is None:
            initial = done
            started = now
        complete = bool(total and done >= total)
        if last_time is not None and now - last_time < 0.25 and not complete:
            return
        last_time = now
        percent = min(100.0, 100.0 * done / total) if total and total > 0 else None
        detail = _bytes_text(done, total)
        elapsed = now - started
        if rate and elapsed > 0.5 and done > initial:
            speed = (done - initial) / elapsed
            detail += f" · {speed / 1024**2:.1f} MiB/s"
            if total and total > done:
                detail += f" · ETA {math.ceil((total - done) / speed)}s"
        _status(progress, f"{label}: {detail}", percent)

    return update


def _hub_progress_class(update):
    """Per-call Hub tqdm adapter, including HTTP and Xet callbacks.

    Never monkeypatch global tqdm, and don't disable counting to suppress output.
    The CLI and GUI already own presentation of the same progress events.
    """
    from io import StringIO

    from tqdm.auto import tqdm

    class ReportingTqdm(tqdm):
        def __init__(self, *args, **kwargs):
            kwargs.pop("name", None)
            kwargs["disable"] = False
            kwargs["file"] = StringIO()
            super().__init__(*args, **kwargs)
            update(self.n, self.total)

        def display(self, *args, **kwargs):
            pass

        def update(self, n=1):
            result = super().update(n)
            update(self.n, self.total)
            return result

    return ReportingTqdm


def download_pipeline(options, *, cache_dir=None, offline=False, strict_checksums=False,
                      progress=None, cancelled=None, config_only=False, without_unet_weights=False):
    """Download pinned files, optionally omitting weights replaced by a distilled UNet."""
    if without_unet_weights and (options.model, options.mode) != ("sdxl", "generate"):
        raise UpscaleError("UNet replacement requires the pinned SDXL Generate configuration.")
    from huggingface_hub import hf_hub_download, try_to_load_from_cache
    dl = Downloader(cache_dir, offline=offline)
    _cancel(cancelled)
    component = model_component(options, cache_dir=dl.root, offline=dl.offline,
                                status=lambda message: _status(progress, message))
    names = _files(options, component)
    if without_unet_weights:
        names = [n for n in names if not (n.startswith("unet/") and n.endswith(".safetensors"))]
    if config_only:
        names = [n for n in names if not n.endswith(".safetensors") or n.startswith("safety_checker/")]
    first = ["model_index.json", "transformer/config.json" if options.model in FLUX_MODELS else "unet/config.json"]
    names = first + [n for n in names if n not in first]
    hub_cache = str(dl.root / "diffusion-hub")
    # Older supported Hub versions do not expose the per-download tqdm hook.
    # Keep their file-count progress and explicitly say byte progress is unavailable.
    supports_bytes = "tqdm_class" in inspect.signature(hf_hub_download).parameters
    root = None
    inventory = []
    _status(progress, f"Checking {component.repo_id} · {len(names)} required files")
    for index, name in enumerate(names):
        _cancel(cancelled)
        context = f"{index + 1}/{len(names)} · {name} ({index} files verified)"
        _status(progress, f"Checking local cache · {context}")
        cached = try_to_load_from_cache(component.repo_id, name, revision=component.revision,
                                        cache_dir=hub_cache)
        if isinstance(cached, (str, Path)) and Path(cached).is_file():
            path = Path(cached)
            source = "Cached file"
        else:
            source = "Retrieved file"
            if dl.offline:
                _status(progress, f"Looking up offline file · {context}")
            else:
                detail = "" if supports_bytes else " · byte progress unavailable in this Hub version"
                _status(progress, f"Requesting model file · {context} · contacting Hub / waiting for cache lock{detail}")
            kwargs = {"revision": component.revision, "cache_dir": hub_cache, "local_files_only": dl.offline}
            if progress is not None and supports_bytes and not dl.offline:
                kwargs["tqdm_class"] = _hub_progress_class(
                    _byte_progress(progress, f"Downloading · {context}", rate=True))
            try:
                path = Path(hf_hub_download(component.repo_id, name, **kwargs))
            except Exception as exc:
                hint = (f" Accept {component.repo_id} terms on Hugging Face and authenticate with HF_TOKEN if needed."
                        if options.model in FLUX_MODELS else "")
                raise UpscaleError(f"Cannot obtain {component.repo_id}/{name}. Check cache, network and model access.{hint}") from exc
        _cancel(cancelled)
        found = path.parents[len(PurePosixPath(name).parts) - 1]
        if root is not None and root != found:
            raise UpscaleError("Model files resolved to different snapshots.")
        root = found
        _status(progress, f"{source} · verifying SHA-256 · {context}")
        report_bytes = _byte_progress(progress, f"Verifying SHA-256 · {context}")

        def verify_progress(done, total, report_bytes=report_bytes):
            _cancel(cancelled)
            report_bytes(done, total)

        record = _verify_hub_file(path, component, name, progress=verify_progress)
        if strict_checksums and not record["content_address_verified"]:
            raise UpscaleError(f"No verifiable content address for {name}.")
        if index == 1:
            _status(progress, "Validating model configuration and architecture")
            _validate_config(options, root)
        inventory.append(record)
        _status(progress, f"Verified model files: {index + 1}/{len(names)} · {name}",
                100.0 * (index + 1) / len(names))
    _cancel(cancelled)
    return root, {**component.to_dict(), "files": inventory, "variant": _variant(options)}


def _pad(image, size):
    """Edge-extend (no resize) so the VAE can accept arbitrary input dimensions."""
    import numpy as np
    w, h = image.size
    arr = np.asarray(image)
    pads = [(0, size[1] - h), (0, size[0] - w)] + ([(0, 0)] if arr.ndim == 3 else [])
    return Image.fromarray(np.pad(arr, pads, mode="edge"))


class _BorrowedStream:
    """Let Pillow close its reader without closing a caller-owned stream."""
    def __init__(self, stream):
        self.stream = stream

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def close(self):
        pass


@contextmanager
def _input_image(value):
    """Paths, Pillow images and seekable streams share one non-owning boundary."""
    if isinstance(value, Image.Image):
        yield value
        return
    stream = not isinstance(value, (str, os.PathLike))
    position = None
    try:
        if stream:
            position = value.tell()
        with Image.open(_BorrowedStream(value) if stream else value) as opened:
            yield opened
    except (AttributeError, OSError, TypeError, ValueError) as exc:
        if isinstance(exc, UpscaleError):
            raise
        raise UpscaleError("Cannot read image input; use a valid image path, Pillow image or seekable stream.") from exc
    finally:
        if position is not None:
            value.seek(position)


def _image_sequence(value, name):
    if value is None or isinstance(value, (str, os.PathLike, Image.Image)) or hasattr(value, "read"):
        raise UpscaleError(f"{name} must be an ordered sequence of images (use [] for none).")
    try:
        return tuple(value)
    except TypeError as exc:
        raise UpscaleError(f"{name} must be an ordered sequence of images.") from exc


def validate_conditioning_inputs(options, control_images, reference_images):
    """Check capability and input counts before opening files or acquiring models."""
    control_images = _image_sequence(control_images, "control_images")
    reference_images = _image_sequence(reference_images, "reference_images")
    if len(control_images) != len(options.controlnets):
        raise UpscaleError("Provide exactly one control image per ControlNet selection, in the same order.")
    if len(reference_images) > 8:
        raise UpscaleError("Use at most eight additional reference images to bound the conditioning workload.")
    if options.reference_adapter and not reference_images:
        raise UpscaleError("A reference adapter requires at least one reference image.")
    if reference_images:
        if options.model in {"sd15", "sdxl"}:
            if not options.reference_adapter:
                raise UpscaleError("SD reference images require a matching reference adapter (for example sd15-plus-face).")
        elif options.model not in KLEIN_MODELS or options.mode != "edit":
            raise UpscaleError("Additional reference images require SD1.5/SDXL with IP-Adapter or Klein Edit.")
    if control_images or reference_images:
        if options.backend == "sd.cpp" or options.device.startswith(("vulkan", "metal")):
            raise UpscaleError("ControlNet and additional reference images require the Diffusers backend; select auto or diffusers.")
        if options.vram_gb:
            raise UpscaleError("Conditioning uses Diffusers; use CPU offload instead of the native VRAM budget.")
    return control_images, reference_images


def _prepare_conditioning(options, plan, control_images, reference_images, cancelled=None):
    controls, references, control_records, reference_records = [], [], [], []
    for value, selection in zip(control_images, options.controlnets):
        _cancel(cancelled)
        with _input_image(value) as opened:
            check_source_size(*opened.size)
            if (getattr(opened, "n_frames", 1) != 1 or _high_bit_depth(opened)
                    or "A" in opened.getbands() or "transparency" in opened.info):
                raise UpscaleError("Control images must be single opaque 8-bit maps or photographs.")
            # Do not colour-manage semantic normal/segmentation/depth maps.
            control = ImageOps.exif_transpose(opened).convert("RGB")
        if control.size != plan.output_size:
            raise UpscaleError("Control image dimensions must match the oriented source (or requested generation dimensions).")
        control = control.crop(plan.region)
        if plan.resized:
            control = control.resize(plan.inference_size, Image.Resampling.LANCZOS
                                     if selection.preprocessor == "canny" else Image.Resampling.NEAREST)
        control = preprocess_control(control, selection)
        controls.append(_pad(control, plan.padded_size))
        control_records.append({"model": selection.model, "input_size": list(plan.output_size),
                                "working_region": list(plan.region), "working_size": list(plan.padded_size),
                                "preprocessor": selection.preprocessor})
    for value in reference_images:
        _cancel(cancelled)
        with _input_image(value) as opened:
            check_source_size(*opened.size)
            reference, _, _ = _prepare(opened)
        original_size = reference.size
        # References are independent examples, never cropped to the source mask.
        reference.thumbnail((plan.edge, plan.edge), Image.Resampling.LANCZOS)
        references.append(reference)
        reference_records.append({"input_size": list(original_size), "working_size": list(reference.size)})
    return tuple(controls), tuple(references), {"controls": control_records, "references": reference_records}


def prepare_inputs(options, source=None, mask=None):
    """Use the canonical 8-bit/sRGB preparation; white mask pixels are repaintable."""
    options.validate()
    if options.mode == "generate":
        if source is not None or mask is not None:
            raise UpscaleError("Generate does not accept an input image or mask.")
        return None, None, None, options.dimensions(), options.dimensions()
    if source is None or (options.mode == "repaint") != (mask is not None):
        raise UpscaleError("Edit needs an image; repaint needs an image and a mask.")
    with _input_image(source) as opened:
        check_source_size(*opened.size)
        color, alpha, _ = _prepare(opened)
    size = color.size
    multiple = options.size_multiple()
    padded = tuple(max(64, (n + multiple - 1) // multiple * multiple) for n in size)
    check_source_size(*size)
    binary = None
    if mask is not None:
        with _input_image(mask) as opened:
            check_source_size(*opened.size)
            if (getattr(opened, "n_frames", 1) != 1 or opened.mode not in {"1", "L", "RGB"}
                    or "transparency" in opened.info):
                raise UpscaleError("Use a single opaque grayscale/RGB mask.")
            binary = ImageOps.exif_transpose(opened).convert("L").point(lambda v: 255 if v >= 128 else 0)
        if binary.size != size:
            raise UpscaleError("Mask dimensions must match the oriented input image.")
        if not binary.getbbox():
            raise UpscaleError("Paint at least one white pixel in the repaint mask.")
    return color, alpha, binary, size, padded


def _load_local_checkpoint(cls, options, kwargs, *, cache_dir, offline, strict_checksums,
                           progress, cancelled):
    if strict_checksums:
        raise UpscaleError("A standalone local checkpoint has no pinned publisher checksum. Disable strict checksums for a trusted local file.")
    checkpoint = resolve_checkpoint(options.checkpoint, cache_dir, mode=options.mode)
    if checkpoint.family != options.model:
        raise UpscaleError("Selected model family does not match the local checkpoint architecture.")
    path = checkpoint.path
    before = path.stat()
    _status(progress, f"Local checkpoint selected · {checkpoint.name} · {checkpoint.family}")
    report_bytes = _byte_progress(progress, f"Hashing local checkpoint · {checkpoint.name}")

    def hash_progress(done, total):
        _cancel(cancelled)
        report_bytes(done, total)

    digest = sha256_file(path, progress=hash_progress)
    _cancel(cancelled)
    _status(progress, "Preparing pinned configuration/tokenizers (not base model weights)")
    root, config = download_pipeline(options, cache_dir=cache_dir, offline=offline,
                                     progress=progress, cancelled=cancelled, config_only=True)
    # Keep the checkpoint loader isolated from any previously cached base UNet,
    # VAE or CLIP weights: an incomplete checkpoint must fail, not silently mix models.
    with TemporaryDirectory(prefix="checkpoint-config-", dir=Downloader(cache_dir, offline=offline).root) as temp:
        config_root = Path(temp)
        for record in config["files"]:
            name = record["filename"]
            if name.endswith(".safetensors"):
                continue
            dest = config_root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, dest)
        if options.model == "sd15":
            from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
            _status(progress, "Loading pinned SD1.5 safety checker")
            checker_args = {key: value for key, value in kwargs.items() if key != "controlnet"}
            checker_args["use_safetensors"] = True
            if _variant(options):
                checker_args["variant"] = _variant(options)
            kwargs = dict(kwargs, safety_checker=StableDiffusionSafetyChecker.from_pretrained(
                str(root / "safety_checker"), **checker_args))
        _cancel(cancelled)
        _status(progress, f"Loading local checkpoint · {checkpoint.name} · {cls.__name__}")
        pipe = cls.from_single_file(str(path), config=str(config_root), **kwargs)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise UpscaleError("Local checkpoint changed during loading; retry after it finishes downloading.")
    return pipe, {"source": "local-checkpoint", "checkpoint": checkpoint.name,
                  "family": checkpoint.family, "sha256": digest, "size": before.st_size,
                  "content_address_verified": False, "configuration": config}


def _load_pipeline(options, *, cache_dir, offline, strict_checksums, progress, cancelled):
    if options.model in SPECIAL:
        return load_special(options, cache_dir=cache_dir, offline=offline, strict_checksums=strict_checksums, progress=progress, cancelled=cancelled)
    if options.loras:
        _status(progress, "Checking selected local LoRA adapters and base-model identity")
    _cancel(cancelled)
    loras = prepare_loras(options, cache_dir, strict_checksums=strict_checksums)
    _cancel(cancelled)
    _status(progress, "Importing PyTorch and Diffusers (first startup may take a while)")
    try:
        import diffusers
        import torch
        cls = getattr(diffusers, pipeline_class_name(options))
    except (ImportError, AttributeError, RuntimeError) as exc:
        raise UpscaleError("Install a working rastermoves[refine] runtime (PyTorch and Diffusers).") from exc
    _status(progress, "Detecting available devices and selecting inference precision")
    is_flux = options.model in FLUX_MODELS
    is_lightning = options.model in lightning.LIGHTNING_MODELS
    if is_flux:
        device, _ = select_device(torch, "cuda" if options.device == "auto" else options.device, "fp32")
        precision = "bf16" if options.precision == "auto" else options.precision
        if precision == "bf16":
            with torch.cuda.device(device):
                if not torch.cuda.is_bf16_supported():
                    raise UpscaleError("FLUX auto precision requires BF16-capable CUDA; choose fp32 if enough RAM is available.")
        try:
            import gguf  # noqa: F401 - required by Diffusers' GGUF loader
            import sentencepiece  # noqa: F401 - T5 tokenizer runtime
        except ImportError as exc:
            raise UpscaleError("Install the updated rastermoves[refine] extra for FLUX GGUF and T5 tokenizers.") from exc
    else:
        device, precision = select_device(torch, "cuda" if is_lightning and options.device == "auto" else options.device, options.precision)
    offload = options.effective_offload()
    if (options.offload == "auto" and device.startswith("cuda")
            and (options.controlnets or options.reference_adapter)):
        # Conditioning adds resident networks and an image encoder. Preserve
        # the ordinary SD defaults, but make its conditioned Auto route usable
        # on constrained GPUs without inheriting native auto-fit assumptions.
        offload = "sequential"
    _status(progress, f"Selected {device} · {precision} · {pipeline_class_name(options)} · offload={offload}")
    _cancel(cancelled)
    if offload != "none" and not device.startswith("cuda"):
        raise UpscaleError("CPU offload requires CUDA; select offload=none otherwise.")
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16 if precision == "fp16" else torch.float32
    kwargs = {"torch_dtype": dtype, "local_files_only": True}
    control_inventory = None
    if options.controlnets:
        kwargs["controlnet"], control_inventory = load_controlnets(
            options, cache_dir=cache_dir, offline=offline, strict_checksums=strict_checksums,
            progress=progress, cancelled=cancelled, torch=torch, diffusers=diffusers, dtype=dtype)
    if is_flux:
        # Validate access to the small pinned config files first, before the large GGUF.
        root, inventory = download_pipeline(options, cache_dir=cache_dir, offline=offline,
                                            strict_checksums=strict_checksums, progress=progress, cancelled=cancelled)
        gguf_path, gguf_record, stamp = acquire_gguf(
            cache_dir, offline=offline, status=lambda text: _status(progress, text),
            byte_progress=lambda label, **kw: _byte_progress(progress, label, **kw),
            tqdm_class=_hub_progress_class, cancel=lambda: _cancel(cancelled), model=options.model)
        pipe = assemble_flux(cls, diffusers, torch, root, gguf_path, stamp, dtype,
                             status=lambda text: _status(progress, text), cancel=lambda: _cancel(cancelled),
                             model=options.model)
        inventory["transformer"] = gguf_record
    elif is_lightning:
        pipe, inventory = lightning.load_pipeline(options.model, cache_dir=cache_dir, offline=offline,
            strict_checksums=strict_checksums, progress=progress, cancelled=cancelled,
            torch=torch, diffusers=diffusers, dtype=dtype)
    elif options.checkpoint is not None:
        pipe, inventory = _load_local_checkpoint(cls, options, kwargs, cache_dir=cache_dir,
                                                 offline=offline, strict_checksums=strict_checksums,
                                                 progress=progress, cancelled=cancelled)
    else:
        root, inventory = download_pipeline(options, cache_dir=cache_dir, offline=offline,
                                            strict_checksums=strict_checksums, progress=progress, cancelled=cancelled)
        _status(progress, f"Loading {cls.__name__} from verified local weights into memory · {precision}")
        kwargs["use_safetensors"] = True
        if _variant(options):
            kwargs["variant"] = _variant(options)
        pipe = cls.from_pretrained(str(root), **kwargs)
    try:
        _cancel(cancelled)
        if control_inventory is not None:
            inventory["controlnets"] = control_inventory
        if options.reference_adapter:
            inventory["reference_adapter"] = load_reference_adapter(
                pipe, options, cache_dir=cache_dir, offline=offline, strict_checksums=strict_checksums,
                progress=progress, cancelled=cancelled, torch=torch, diffusers=diffusers, dtype=dtype)
        if loras:
            from importlib.metadata import version

            def hash_lora(path, label):
                report_bytes = _byte_progress(progress, f"Hashing {label}")

                def on_bytes(done, total):
                    _cancel(cancelled)
                    report_bytes(done, total)

                return sha256_file(path, progress=on_bytes)

            if is_flux:
                from .flux_training import load_flux_loras
                inventory["loras"] = load_flux_loras(pipe, options.model, loras, dtype=dtype, cache_dir=cache_dir,
                    status=lambda message: _status(progress, message), hash_file=hash_lora,
                    cancel=lambda: _cancel(cancelled))
            elif is_lightning:
                inventory["loras"] = lightning.load_adapters(pipe, options.model, loras, cache_dir=cache_dir,
                    status=lambda message: _status(progress, message), hash_file=hash_lora,
                    cancel=lambda: _cancel(cancelled), torch=torch, dtype=dtype)
            else:
                inventory["loras"] = load_loras(pipe, loras, status=lambda message: _status(progress, message),
                                               hash_file=hash_lora, cancel=lambda: _cancel(cancelled))
                inventory["peft_version"] = version("peft")
        _status(progress, "Configuring VAE tiling and inference memory settings")
        if is_flux:
            configure_flux_memory(pipe, torch, device, offload, lambda text: _status(progress, text),
                                  lambda: _cancel(cancelled))
        elif offload == "model":
            pipe.enable_vae_tiling()
            _status(progress, f"Installing model CPU-offload hooks for {device}")
            pipe.enable_model_cpu_offload(gpu_id=int(device.split(":")[1]))
        elif offload == "sequential":
            pipe.enable_vae_tiling()
            _status(progress, f"Installing sequential CPU-offload hooks for {device}")
            pipe.enable_sequential_cpu_offload(gpu_id=int(device.split(":")[1]))
        else:
            pipe.enable_vae_tiling()
            _status(progress, f"Moving loaded model to {device} · {precision}")
            pipe.to(device)
        pipe.set_progress_bar_config(disable=True)
        _cancel(cancelled)
        inventory["offload"] = offload
        _status(progress, f"Model ready · {device} · {precision}")
    except BaseException:
        del pipe
        raise
    return torch, pipe, device, precision, inventory


@bitmap_job("diffusion")
def render(options, *, source=None, mask=None, cache_dir=None, offline=False, strict_checksums=False,
           progress=None, cancelled=None, control_images=(), reference_images=()):
    """Plan a bounded canvas before either backend loads any model weights."""
    _status(progress, "Validating request and preparing image / mask")
    options.validate()
    control_images, reference_images = validate_conditioning_inputs(options, control_images, reference_images)
    original, alpha, full_mask, size, _ = prepare_inputs(options, source, mask)
    _cancel(cancelled)
    plan = plan_resolution(size, edge=options.effective_working_edge(),
                           multiple=options.size_multiple(),
                           mask_bbox=full_mask.getbbox() if full_mask is not None else None)
    color, binary = working_images(plan, original, full_mask)
    controls, references, conditioning = _prepare_conditioning(
        options, plan, control_images, reference_images, cancelled)
    if plan.cropped or plan.resized:
        _status(progress, f"Output {size[0]}×{size[1]} · "
                         f"inference {plan.padded_size[0]}×{plan.padded_size[1]}"
                         + (" · selected region plus context" if plan.cropped else " · resized working image"))
    _cancel(cancelled)
    # Small images keep their established exact compositing/alpha behaviour.
    # Larger images are reconstructed once at the outer boundary; both engines
    # receive only the bounded working image and its associated binary mask.
    transformed = plan.cropped or plan.resized
    extra = {"control_images": controls, "reference_images": references} if controls or references else {}
    image, report = _render_prepared(options, color, None if transformed else alpha,
                                    binary, plan.inference_size, plan.padded_size,
                                    cache_dir=cache_dir, offline=offline,
                                    strict_checksums=strict_checksums, progress=progress,
                                    cancelled=cancelled, **extra)
    _cancel(cancelled)
    if transformed:
        publish_bitmap(image, "working", phase=options.mode, model_id=options.model)
        _status(progress, "Restoring requested output size and exact unselected source pixels")
        image = restore_resolution(plan, image, original, alpha, full_mask)
    _cancel(cancelled)
    report.update(output_size=list(size), working_size=list(plan.padded_size),
                  inference_size=list(plan.inference_size),
                  padded_working_size=list(plan.padded_size),
                  source_size=list(size) if original is not None else None,
                  working_region=list(plan.region) if original is not None else None,
                  working_edge=plan.edge, resized_for_inference=plan.resized,
                  output_resampling="lanczos" if plan.resized else "none",
                  source_alpha_preserved=alpha is not None)
    if controls or references:
        report["conditioning"] = conditioning
    publish_bitmap(image, "final", phase=options.mode, model_id=options.model)
    return image, report


def _render_prepared(options, color, alpha, binary, size, padded, *, cache_dir=None,
                     offline=False, strict_checksums=False, progress=None, cancelled=None,
                     control_images=(), reference_images=()):
    """Run either inference engine on a prepared, model-aligned bounded canvas."""
    _check_size(*padded)
    engine, executable = ("diffusers", None) if reference_images else choose_engine(options, cache_dir)
    if engine == "sd.cpp":
        return render_native(options, executable, color=color, alpha=alpha, binary=binary,
                             size=size, padded=padded, cache_dir=cache_dir, offline=offline,
                             strict_checksums=strict_checksums, progress=progress, cancelled=cancelled)
    if options.vram_gb:
        raise UpscaleError("An explicit VRAM budget is supported only by the native sd.cpp backend.")
    _status(progress, "Using Diffusers backend" + (" (native unavailable or incompatible with requested settings)" if options.backend == "auto" else ""))
    torch = pipe = None
    steps = 0
    try:
        torch, pipe, device, precision, inventory = _load_pipeline(
            options, cache_dir=cache_dir, offline=offline, strict_checksums=strict_checksums,
            progress=progress, cancelled=cancelled)
        _cancel(cancelled)
        def callback(_pipe, _index, _timestep, values):
            nonlocal steps
            _cancel(cancelled)
            steps += 1
            # Diffusers exposes the actual loop length after strength/scheduler
            # truncation. The requested steps are not necessarily that length.
            total = getattr(_pipe, "num_timesteps", None)
            if isinstance(total, int) and total >= steps > 0:
                _status(progress, f"Denoising · {steps}/{total} steps · {device}", 100.0 * steps / total)
                if steps == total:
                    _status(progress, "Decoding latents with the VAE and finishing inference")
            else:
                _status(progress, f"Denoising · {steps} steps completed · {device}")
            return values
        kwargs = {"prompt": options.prompt, "negative_prompt": options.negative_prompt,
                  "num_inference_steps": options.steps, "guidance_scale": options.effective_guidance(),
                  "generator": torch.Generator(device="cpu").manual_seed(options.seed),
                  "callback_on_step_end": callback, "output_type": "pil"}
        if options.mode == "generate":
            kwargs.update(width=padded[0], height=padded[1])
        elif options.model in KLEIN_MODELS:
            # The reference image is a conditioning input, not an img2img latent
            # to be noised. Explicit output dimensions keep the Edit contract.
            images = [_pad(color, padded), *reference_images]
            kwargs.update(image=images if reference_images else images[0], width=padded[0], height=padded[1])
        elif options.model == KONTEXT_MODEL:
            # Kontext creates new latents conditioned on the source, not noisy
            # source latents. the pipeline otherwise rounds output toward max_area
            # (default 1 MP) and resizes the reference to a preferred bucket.
            # Retain the existing edit contract: no resampling, pad then crop.
            kwargs.update(image=_pad(color, padded), width=padded[0], height=padded[1],
                          max_area=padded[0] * padded[1], _auto_resize=False)
        else:
            kwargs.update(image=_pad(color, padded), strength=options.strength)
            if options.model in FLUX_MODELS:
                kwargs.update(width=padded[0], height=padded[1])
            if binary is not None:
                kwargs.update(mask_image=_pad(binary, padded), width=padded[0], height=padded[1])
        if options.controlnets:
            multiple_controls = len(options.controlnets) > 1
            kwargs["image" if options.mode == "generate" else "control_image"] = (
                list(control_images) if multiple_controls else control_images[0])
            for argument, field in (("controlnet_conditioning_scale", "scale"),
                                    ("control_guidance_start", "start"), ("control_guidance_end", "end")):
                values = [float(getattr(selection, field)) for selection in options.controlnets]
                kwargs[argument] = values if multiple_controls else values[0]
        if options.reference_adapter:
            # One adapter, multiple independent reference images. The outer
            # list indexes adapters; the inner list indexes image examples.
            kwargs["ip_adapter_image"] = [list(reference_images)]
        if options.model in SPECIAL:
            if options.model.startswith("pixart-"):
                # PixArt 0.38 uses the legacy callback (step, timestep, latents),
                # not callback_on_step_end. Keep cancellation/progress and exact size.
                kwargs.pop("callback_on_step_end")
                def pixart_callback(index, timestep, latents):
                    callback(pipe, index, timestep, {})
                kwargs.update(callback=pixart_callback, callback_steps=1,
                              use_resolution_binning=False, clean_caption=False)
            if options.model.startswith("sana-"):
                kwargs["use_resolution_binning"] = False
            if options.model.startswith("sana-sprint-"):
                from .sprint_training import inference_schedule
                kwargs.pop("negative_prompt")
                kwargs.update(inference_schedule(options.steps))
            if options.model.startswith("z-image-"):
                kwargs.update(width=padded[0], height=padded[1])
        if options.model in KLEIN_MODELS:
            kwargs.pop("negative_prompt")
            if options.model == KLEIN_KV:
                kwargs.pop("guidance_scale")  # KV pipeline has no guidance argument.
        elif options.model in FLUX_MODELS:
            # FLUX.1 only applies a negative prompt with true CFG > 1.
            kwargs["true_cfg_scale"] = 2.0 if options.negative_prompt.strip() else 1.0
            if not options.negative_prompt.strip():
                kwargs.pop("negative_prompt")
            if options.model == SCHNELL_MODEL:
                kwargs["max_sequence_length"] = 256
        _status(progress, f"Encoding prompt and preparing {'initial latents' if options.mode == 'generate' else 'source image / latents'} · {device}")
        with torch.inference_mode():
            result = pipe(**kwargs)
        _cancel(cancelled)
        _status(progress, "Checking result, restoring original dimensions and compositing pixels")
        if any(getattr(result, "nsfw_content_detected", None) or []):
            raise UpscaleError("The base model safety checker flagged the image; output was not saved.")
        if not steps:
            raise UpscaleError("Diffusion executed no denoising steps.")
        image = result.images[0].convert("RGB")
        if image.size != padded:
            raise UpscaleError(f"Unexpected diffusion output size {image.size}; expected {padded}.")
        publish_bitmap(image, "inference", phase=options.mode, model_id=options.model, backend="diffusers")
        image = image.crop((0, 0, *size))
        if binary is not None:
            # Exact preservation outside the white repaint mask, even if VAE changes it.
            image = Image.composite(image, color, binary)
        if alpha is not None:
            image.putalpha(alpha)
        report = {"software": "RasterMoves", "software_version": __version__, "options": asdict(options),
                  "device": device, "precision": precision, "backend": "diffusers", "component": inventory,
                  "pipeline": pipeline_class_name(options), "output_size": list(size),
                  "working_size": list(padded), "executed_denoising_steps": steps,
                  "runtime_versions": runtime_versions()}
        report["options"]["guidance"] = options.effective_guidance()
        if "true_cfg_scale" in kwargs:
            report["true_cfg_scale"] = kwargs["true_cfg_scale"]
        if options.model in KLEIN_MODELS and options.mode == "edit":
            report["reference_conditioning"] = {"strength_applies": False,
                                                "pipeline_may_resize_reference": True,
                                                "additional_images": len(reference_images),
                                                "source_first": True}
        elif options.reference_adapter:
            report["reference_conditioning"] = {"adapter": options.reference_adapter,
                                                "scale": options.reference_scale,
                                                "additional_images": len(reference_images)}
        if options.model == KONTEXT_MODEL:
            report["reference_conditioning"] = {"max_area": kwargs["max_area"], "auto_resize": False,
                                                "strength_applies": False}
        return image, report
    except UpscaleError:
        raise
    except Exception as exc:
        raise UpscaleError(f"Diffusion {options.mode} failed ({type(exc).__name__}): {exc}. "
                           "For memory errors, reduce the image size or use CUDA CPU offload.") from exc
    finally:
        if pipe is not None:
            _status(progress, "Releasing model and device memory")
            del pipe
        gc.collect()
        if torch is not None:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif torch.backends.mps.is_available():
                torch.mps.empty_cache()


def run_diffusion(options, output, *, source=None, mask=None, overwrite=False, **runtime):
    """Publish lossless PNG and provenance, protecting every conditioning input."""
    return _run_image_workflow(render, options, output, source=source, mask=mask,
                               overwrite=overwrite, **runtime)


def _input_path(value):
    if isinstance(value, (str, os.PathLike)):
        return Path(value).expanduser()
    # An open file or Pillow image can still alias a path being published.
    candidates = (value, getattr(value, "fp", None), getattr(value, "_fp", None))
    for candidate in candidates:
        for field in ("filename", "name"):
            name = getattr(candidate, field, None)
            if isinstance(name, (str, os.PathLike)) and str(name):
                return Path(name).expanduser()
    for candidate in candidates:
        try:
            os.fstat(candidate.fileno())
        except (AttributeError, OSError, ValueError):
            continue
        raise UpscaleError("Cannot protect an unnamed file-backed image during output publication; "
                           "pass its input path, or use render() for an in-memory result.")
    return None


def _run_image_workflow(render_image, options, output, *, source=None, mask=None, overwrite=False, **runtime):
    """Shared lossless result publication contract for local image workflows."""
    output = Path(output).expanduser()
    source = Path(source).expanduser() if isinstance(source, (str, os.PathLike)) else source
    mask = Path(mask).expanduser() if isinstance(mask, (str, os.PathLike)) else mask
    if output.suffix.lower() != ".png":
        raise UpscaleError("Diffusion output must be PNG (lossless).")
    sidecar = output.with_suffix(output.suffix + ".json")
    groups = {"source": [source], "mask": [mask]}
    for key in ("control_images", "reference_images"):
        groups[key] = _image_sequence(runtime.get(key, ()), key)
        if key in runtime:
            runtime[key] = groups[key]
    input_paths = {key: [_input_path(value) for value in values] for key, values in groups.items()}
    inputs = [path for paths in input_paths.values() for path in paths if path is not None]
    lock_path = Path(str(output) + ".lock")
    for dest in (output, sidecar, lock_path):
        if dest.is_symlink() or dest.is_dir() or any(dest.resolve() == p.resolve() or (
                dest.exists() and p.exists() and os.path.samefile(dest, p)) for p in inputs):
            raise UpscaleError("Output/report must not be an input, mask, control, reference, symlink or directory.")
        if dest != lock_path and dest.exists() and not overwrite:
            raise UpscaleError(f"Output already exists: {dest}. Use --overwrite explicitly.")
    progress = runtime.get("progress")
    _status(progress, "Checking output paths and input fingerprints")
    fingerprints = [sha256_file(p) for p in inputs]
    hashes = dict(zip(inputs, fingerprints))
    image, report = render_image(options, source=source, mask=mask, **runtime)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = allocate_file(output.parent, suffix=".png", prefix=".rastermoves-")
    os.close(fd)
    temp = Path(temp_name)
    try:
        _status(progress, "Encoding lossless PNG and calculating output checksum")
        image.save(temp, format="PNG")
        report.update(source_sha256=hashes.get(input_paths["source"][0]),
                      mask_sha256=hashes.get(input_paths["mask"][0]),
                      output_sha256=sha256_file(temp))
        for key, field in (("control_images", "control_sha256"), ("reference_images", "reference_sha256")):
            if input_paths[key]:
                report[field] = [hashes.get(path) for path in input_paths[key]]
        _status(progress, "Waiting for output lock, then saving image and provenance")
        with FileLock(str(lock_path), timeout=600):
            _cancel(runtime.get("cancelled"))
            if fingerprints != [sha256_file(p) for p in inputs]:
                raise UpscaleError("Input, mask, control or reference changed during processing.")
            for dest in (output, sidecar):
                if dest.is_symlink() or dest.is_dir() or any(dest.resolve() == p.resolve() or (
                        dest.exists() and p.exists() and os.path.samefile(dest, p)) for p in inputs):
                    raise UpscaleError("Output/report path changed during processing.")
                if dest.exists() and not overwrite:
                    raise UpscaleError(f"Output appeared during processing: {dest}")
            os.replace(temp, output)
            atomic_json(sidecar, report)
    finally:
        temp.unlink(missing_ok=True)
        image.close()
    _status(progress, f"Finished · saved {output}", 100.0)
    return output


def add_arguments(commands):
    for name, help_text in (("controlnet-models", "List structural ControlNet models and immutable sources."),
                            ("reference-adapters", "List IP-Adapter image/face reference models.")):
        catalogue = commands.add_parser(name, help=help_text)
        catalogue.add_argument("--family", choices=("sd15", "sdxl"))
        catalogue.add_argument("--json", action="store_true")
    for mode in MODES:
        p = commands.add_parser(mode, help={"generate": "Generate an image from text.",
                                             "edit": "Edit the entire source image with img2img.",
                                             "repaint": "Inpaint white mask areas with a dedicated model."}[mode])
        if mode != "generate":
            p.add_argument("input", type=Path)
        if mode == "repaint":
            p.add_argument("--mask", type=Path, required=True, help="White = repaint; black = preserve.")
        p.add_argument("-o", "--output", type=Path, required=True)
        p.add_argument("-m", "--model", choices=tuple(m for m in MODELS if (m, mode) in WORKFLOWS), help="Compatible built-in model (default sd15; inferred for local safetensors checkpoints).")
        p.add_argument("--checkpoint", help="Relative .safetensors filename in the active cache/checkpoints folder.")
        p.add_argument("--lora", nargs=2, action="append", default=[], metavar=("FILE", "WEIGHT"),
                       help="Local .safetensors path relative to models/lora and independent weight; repeat to combine.")
        p.add_argument("--dataset", nargs=2, action="append", default=[], metavar=("NAME", "WEIGHT"),
                       help="Use the latest matching trained dataset adapter (repeatable).")
        p.add_argument("--train-missing", action="store_true", help="Explicitly authorise default training for missing dataset adapters.")
        p.add_argument("--controlnet", nargs=2, action="append", default=[], metavar=("MODEL", "IMAGE"),
                       help="Structural guide: catalogue model ID and aligned image; repeat to combine controls.")
        for flag, kind, description in (("scale", float, "strength (0–2; default 1)"),
                                         ("start", float, "starting fraction (default 0)"),
                                         ("end", float, "ending fraction (default 1)")):
            p.add_argument(f"--control-{flag}", action="append", type=kind,
                           help=f"ControlNet {description}; one value applies to all, or repeat in model order.")
        p.add_argument("--control-preprocessor", action="append", choices=("none", "canny"),
                       help="none = prepared map (default); canny = edges from photo. One for all, or one per guide.")
        p.add_argument("--canny-low", action="append", type=int,
                       help="Canny low threshold (default 100); one for all, or one per guide.")
        p.add_argument("--canny-high", action="append", type=int,
                       help="Canny high threshold (default 200); one for all, or one per guide.")
        p.add_argument("--reference-image", type=Path, action="append", default=[],
                       help="Independent reference image; repeat in order (at most eight). Klein Edit or SD with an adapter.")
        p.add_argument("--reference-adapter", choices=tuple(REFERENCE_ADAPTERS),
                       help="Required for SD reference images; choose a matching family. Klein uses native image conditioning.")
        p.add_argument("--reference-scale", type=float,
                       help="IP-Adapter influence from 0 to 2 (default 0.6); does not apply to Klein references.")
        p.add_argument("--prompt", required=True)
        p.add_argument("--negative-prompt", default="")
        if mode == "generate":
            p.add_argument("--width", type=int)
            p.add_argument("--height", type=int)
        else:
            p.add_argument("--strength", type=float, help="Default 0.65 for img2img, 0.85 for repaint; not applicable to Kontext/Klein.")
        p.add_argument("--working-edge", type=int, default=0,
                       help="Maximum inference long edge; 0 uses model default. Final output size is independent.")
        p.add_argument("--steps", type=int, help="Model default: 4 for Schnell/distilled Klein, 50 for Klein Base, 30 otherwise.")
        p.add_argument("--guidance", type=float, help="Model default: SD 7.5, Dev 3.5, Kontext 2.5, Schnell 0, Klein distilled 1, Klein Base 4.")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default="auto")
        p.add_argument("--precision", choices=["auto", "fp16", "fp32", "bf16"], default="auto")
        p.add_argument("--offload", choices=["auto", "none", "model", "sequential", "group"], default="auto",
                       help="Auto = group for FLUX; sequential for conditioned SD on CUDA; none for ordinary SD.")
        p.add_argument("--backend", choices=ENGINES, default="auto",
                       help="Prefer installed sd.cpp for compatible recipes; use diffusers to override.")
        p.add_argument("--vram-gb", type=float, default=0, help="Native GPU memory budget in GiB; 0 uses live available VRAM.")
        p.add_argument("--offline", action="store_true")
        p.add_argument("--strict-checksums", action="store_true")
        p.add_argument("--overwrite", action="store_true")


def _cli_controls(args):
    pairs = getattr(args, "controlnet", ())
    count = len(pairs)
    values = {}
    for name, default in (("control_scale", 1.0), ("control_start", 0.0), ("control_end", 1.0),
                          ("control_preprocessor", "none"), ("canny_low", 100), ("canny_high", 200)):
        selected = getattr(args, name, None) or []
        if selected and (not count or len(selected) not in {1, count}):
            raise UpscaleError(f"--{name.replace('_', '-')} requires --controlnet and either one value or one per guide.")
        values[name] = selected * count if len(selected) == 1 else selected or [default] * count
    selections = tuple(ControlNetSelection(model, values["control_scale"][i], values["control_start"][i],
                                          values["control_end"][i], values["control_preprocessor"][i],
                                          values["canny_low"][i], values["canny_high"][i])
                       for i, (model, _) in enumerate(pairs))
    return selections, tuple(Path(path).expanduser() for _, path in pairs)


def run_command(args):
    import sys
    if args.command in {"controlnet-models", "reference-adapters"}:
        catalogue = CONTROLNETS if args.command == "controlnet-models" else REFERENCE_ADAPTERS
        entries = [spec for spec in catalogue.values() if not args.family or spec.family == args.family]
        if args.json:
            print(json.dumps([spec.to_dict() for spec in entries], indent=2))
        else:
            for spec in entries:
                print(f"{spec.id:24} {spec.name} · {spec.license}\n  {spec.homepage}")
        return 0
    checkpoint = getattr(args, "checkpoint", None)
    model = args.model
    if checkpoint is not None:
        local = resolve_checkpoint(checkpoint, args.cache_dir, mode=args.command)
        if model is not None and model != local.family:
            raise UpscaleError("--model does not match the local checkpoint architecture.")
        model = local.family
    try:
        loras = tuple(LoraSelection(name, float(weight)) for name, weight in getattr(args, "lora", ()))
    except ValueError as exc:
        raise UpscaleError("--lora requires FILE and a finite numeric WEIGHT.") from exc
    controls, control_images = _cli_controls(args)
    references = tuple(getattr(args, "reference_image", ()))
    reference_scale = getattr(args, "reference_scale", None)
    if reference_scale is not None and not getattr(args, "reference_adapter", None):
        raise UpscaleError("--reference-scale requires --reference-adapter; native Klein references have no scale control.")
    strength = getattr(args, "strength", None)
    if strength is None and args.command == "repaint":
        strength = 0.85
    options = DiffusionOptions(mode=args.command, model=model or "sd15", checkpoint=checkpoint,
        loras=loras, **{key: getattr(args, key) for key in (
        "prompt", "negative_prompt", "steps", "guidance", "seed", "device", "precision", "offload")},
        width=getattr(args, "width", None), height=getattr(args, "height", None),
        strength=strength, backend=getattr(args, "backend", "auto"), vram_gb=getattr(args, "vram_gb", 0),
        working_edge=getattr(args, "working_edge", 0), controlnets=controls,
        reference_adapter=getattr(args, "reference_adapter", None),
        reference_scale=0.6 if reference_scale is None else reference_scale)
    options.validate()
    validate_conditioning_inputs(options, control_images, references)
    from .training_cli import select_datasets
    loras += select_datasets(args, model or "sd15", checkpoint)
    options = replace(options, loras=loras)
    def progress(percent, message):
        prefix = f"[{percent:5.1f}%] " if percent is not None else ""
        print(prefix + message, file=sys.stderr, flush=True)
    print(run_diffusion(options, args.output, source=getattr(args, "input", None), mask=getattr(args, "mask", None),
                        control_images=control_images, reference_images=references,
                        cache_dir=args.cache_dir, offline=args.offline, strict_checksums=args.strict_checksums,
                        overwrite=args.overwrite, progress=progress))
    return 0
