"""Native, local text-to-image, full-frame img2img and masked inpainting.

The existing ControlNet Tile refiner remains a separate workflow. Importing this
module does not import PyTorch or Diffusers or download any weights.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import inspect
import json
import math
from pathlib import Path, PurePosixPath
import os
import shutil
import tempfile
import time

from PIL import Image, ImageOps
from filelock import FileLock

from . import __version__
from .checkpoints import resolve_checkpoint
from .downloads import Downloader, sha256_file
from .errors import UpscaleError, DownloadCancelled
from .lora import LoraSelection, validate_selections, prepare_loras, load_loras
from .network import atomic_json
from .pipeline import _prepare
from .refinement.diffusers_backend import component_files, _verify_hub_file, select_device, runtime_versions
from .refinement.specs import BUILTINS, Component

MODES = ("generate", "edit", "repaint")
MODELS = ("sd15", "sdxl")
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
}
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
    strength: float = 0.65
    steps: int = 30
    guidance: float = 7.5
    seed: int = 0
    device: str = "auto"
    precision: str = "auto"
    offload: str = "none"
    checkpoint: str | None = None
    loras: tuple[LoraSelection, ...] = ()

    def validate(self):
        validate_selections(self.loras)
        if self.mode not in MODES or self.model not in MODELS or (self.model, self.mode) not in CLASSES:
            raise UpscaleError("Choose generate, edit or repaint, and sd15 or sdxl.")
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise UpscaleError("Enter a nonempty prompt.")
        if not isinstance(self.negative_prompt, str):
            raise UpscaleError("Negative prompt must be text.")
        if type(self.steps) is not int or not 1 <= self.steps <= 1000:
            raise UpscaleError("Steps must be an integer from 1 to 1000.")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise UpscaleError("Seed must be an integer from 0 to 2**63-1.")
        if not math.isfinite(self.guidance) or self.guidance < 0:
            raise UpscaleError("Guidance must be finite and nonnegative.")
        if not math.isfinite(self.strength) or not 0 < self.strength <= 1:
            raise UpscaleError("Strength must be greater than zero and at most one.")
        if self.mode != "generate" and int(self.steps * self.strength) < 1:
            raise UpscaleError("Strength and steps must permit at least one denoising step.")
        if self.mode != "generate" and (self.width is not None or self.height is not None):
            raise UpscaleError("Edit/repaint preserve source dimensions; resize the input explicitly first.")
        if self.mode == "generate":
            width, height = self.dimensions()
            if any(type(n) is not int or n < 64 or n % 8 for n in (width, height)):
                raise UpscaleError("Generation dimensions must be multiples of eight, at least 64 pixels.")
            _check_size(width, height)
        if self.offload not in {"none", "model", "sequential"}:
            raise UpscaleError("Choose none, model or sequential CPU offload.")
        if self.precision not in {"auto", "fp16", "fp32"}:
            raise UpscaleError("Choose auto, fp16 or fp32 precision.")
        return self

    def dimensions(self):
        default = 512 if self.model == "sd15" else 1024
        return (default if self.width is None else self.width,
                default if self.height is None else self.height)


def _check_size(w, h):
    if min(w, h) < 1 or max(w, h) > 4096 or w * h > MAX_PIXELS:
        raise UpscaleError("Whole-image diffusion is limited to 4096 pixels on either axis; resize first.")


def model_component(options):
    return INPAINT[options.model] if options.mode == "repaint" else BUILTINS[options.model + "-tile"].base


def _variant(options):
    # This specific SD1.5 inpainting mirror only publishes safetensors in fp16.
    # The loader casts to the requested inference dtype, including fp32 on CPU.
    return "fp16" if options.mode == "repaint" and options.model == "sd15" else None


def _files(options, component):
    names = component_files(component, options.model)
    if _variant(options):
        names = [name.replace(".safetensors", ".fp16.safetensors") for name in names]
    return names


def _validate_config(options, root):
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
                      progress=None, cancelled=None, config_only=False):
    """Download pinned files, or only config/tokenizers and SD1.5 safety checker."""
    from huggingface_hub import hf_hub_download, try_to_load_from_cache
    component = model_component(options)
    dl = Downloader(cache_dir, offline=offline)
    names = _files(options, component)
    if config_only:
        names = [n for n in names if not n.endswith(".safetensors") or n.startswith("safety_checker/")]
    names = ["model_index.json", "unet/config.json"] + [
        n for n in names if n not in {"model_index.json", "unet/config.json"}]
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
            kwargs = dict(revision=component.revision, cache_dir=hub_cache, local_files_only=dl.offline)
            if progress is not None and supports_bytes and not dl.offline:
                kwargs["tqdm_class"] = _hub_progress_class(
                    _byte_progress(progress, f"Downloading · {context}", rate=True))
            try:
                path = Path(hf_hub_download(component.repo_id, name, **kwargs))
            except Exception as exc:
                raise UpscaleError(f"Cannot obtain {component.repo_id}/{name}. Check cache, network and model access.") from exc
        _cancel(cancelled)
        found = path.parents[len(PurePosixPath(name).parts) - 1]
        if root is not None and root != found:
            raise UpscaleError("Model files resolved to different snapshots.")
        root = found
        _status(progress, f"{source} · verifying SHA-256 · {context}")
        report_bytes = _byte_progress(progress, f"Verifying SHA-256 · {context}")

        def verify_progress(done, total):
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


def prepare_inputs(options, source=None, mask=None):
    """Use the canonical 8-bit/sRGB preparation; white mask pixels are repaintable."""
    options.validate()
    if options.mode == "generate":
        if source is not None or mask is not None:
            raise UpscaleError("Generate does not accept an input image or mask.")
        return None, None, None, options.dimensions(), options.dimensions()
    if source is None or (options.mode == "repaint") != (mask is not None):
        raise UpscaleError("Edit needs an image; repaint needs an image and a mask.")
    with Image.open(source) as opened:
        _check_size(*opened.size)
        color, alpha, _ = _prepare(opened)
    size = color.size
    padded = tuple(max(64, (n + 7) // 8 * 8) for n in size)
    _check_size(*padded)
    binary = None
    if mask is not None:
        with Image.open(mask) as opened:
            _check_size(*opened.size)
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
    with tempfile.TemporaryDirectory(prefix="checkpoint-config-", dir=Downloader(cache_dir, offline=offline).root) as temp:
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
            checker_args = dict(kwargs, use_safetensors=True)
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
    if options.loras:
        _status(progress, "Checking selected local LoRA adapters and PEFT runtime")
    _cancel(cancelled)
    loras = prepare_loras(options, cache_dir, strict_checksums=strict_checksums)
    _cancel(cancelled)
    _status(progress, "Importing PyTorch and Diffusers (first startup may take a while)")
    try:
        import torch
        import diffusers
        cls = getattr(diffusers, CLASSES[options.model, options.mode])
    except (ImportError, AttributeError, RuntimeError) as exc:
        raise UpscaleError("Install a working rastermoves[refine] runtime (PyTorch and Diffusers).") from exc
    _status(progress, "Detecting available devices and selecting inference precision")
    device, precision = select_device(torch, options.device, options.precision)
    _status(progress, f"Selected {device} · {precision} · {CLASSES[options.model, options.mode]}")
    _cancel(cancelled)
    if options.offload != "none" and not device.startswith("cuda"):
        raise UpscaleError("CPU offload requires CUDA; select offload=none otherwise.")
    kwargs = {"torch_dtype": torch.float16 if precision == "fp16" else torch.float32,
              "local_files_only": True}
    if options.checkpoint is not None:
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
        if loras:
            from importlib.metadata import version

            def hash_lora(path, label):
                report_bytes = _byte_progress(progress, f"Hashing {label}")

                def on_bytes(done, total):
                    _cancel(cancelled)
                    report_bytes(done, total)

                return sha256_file(path, progress=on_bytes)

            inventory["loras"] = load_loras(pipe, loras, status=lambda message: _status(progress, message),
                                           hash_file=hash_lora, cancel=lambda: _cancel(cancelled))
            inventory["peft_version"] = version("peft")
        _status(progress, "Configuring VAE tiling and inference memory settings")
        pipe.enable_vae_tiling()
        if options.offload == "model":
            _status(progress, f"Installing model CPU-offload hooks for {device}")
            pipe.enable_model_cpu_offload(gpu_id=int(device.split(":")[1]))
        elif options.offload == "sequential":
            _status(progress, f"Installing sequential CPU-offload hooks for {device}")
            pipe.enable_sequential_cpu_offload(gpu_id=int(device.split(":")[1]))
        else:
            _status(progress, f"Moving loaded model to {device} · {precision}")
            pipe.to(device)
        pipe.set_progress_bar_config(disable=True)
        _cancel(cancelled)
        _status(progress, f"Model ready · {device} · {precision}")
    except BaseException:
        del pipe
        raise
    return torch, pipe, device, precision, inventory


def render(options, *, source=None, mask=None, cache_dir=None, offline=False, strict_checksums=False,
           progress=None, cancelled=None):
    """Return an image and provenance. No spatial tiles: edit/repaint see the full frame."""
    _status(progress, "Validating request and preparing image / mask")
    color, alpha, binary, size, padded = prepare_inputs(options, source, mask)
    _cancel(cancelled)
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
        kwargs = dict(prompt=options.prompt, negative_prompt=options.negative_prompt,
                      num_inference_steps=options.steps, guidance_scale=options.guidance,
                      generator=torch.Generator(device="cpu").manual_seed(options.seed),
                      callback_on_step_end=callback, output_type="pil")
        if options.mode == "generate":
            kwargs.update(width=padded[0], height=padded[1])
        else:
            kwargs.update(image=_pad(color, padded), strength=options.strength)
            if binary is not None:
                kwargs.update(mask_image=_pad(binary, padded), width=padded[0], height=padded[1])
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
        image = image.crop((0, 0, *size))
        if binary is not None:
            # Exact preservation outside the white repaint mask, even if VAE changes it.
            image = Image.composite(image, color, binary)
        if alpha is not None:
            image.putalpha(alpha)
        report = {"software": "RasterMoves", "software_version": __version__, "options": asdict(options),
                  "device": device, "precision": precision, "component": inventory,
                  "pipeline": CLASSES[options.model, options.mode], "output_size": list(size),
                  "working_size": list(padded), "executed_denoising_steps": steps,
                  "runtime_versions": runtime_versions()}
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
    """Publish lossless PNG and provenance, never overwrite an input or mask."""
    output = Path(output).expanduser()
    source = Path(source).expanduser() if source is not None else None
    mask = Path(mask).expanduser() if mask is not None else None
    if output.suffix.lower() != ".png":
        raise UpscaleError("Diffusion output must be PNG (lossless).")
    sidecar = output.with_suffix(output.suffix + ".json")
    inputs = [Path(p).expanduser() for p in (source, mask) if p is not None]
    for dest in (output, sidecar):
        if dest.is_symlink() or dest.is_dir() or any(dest.resolve() == p.resolve() or (
                dest.exists() and p.exists() and os.path.samefile(dest, p)) for p in inputs):
            raise UpscaleError("Output/report must not be an input, mask, symlink or directory.")
        if dest.exists() and not overwrite:
            raise UpscaleError(f"Output already exists: {dest}. Use --overwrite explicitly.")
    progress = runtime.get("progress")
    _status(progress, "Checking output paths and input fingerprints")
    fingerprints = [sha256_file(p) for p in inputs]
    image, report = render(options, source=source, mask=mask, **runtime)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(suffix=".png", prefix=".rastermoves-", dir=output.parent)
    os.close(fd)
    temp = Path(temp_name)
    try:
        _status(progress, "Encoding lossless PNG and calculating output checksum")
        image.save(temp, format="PNG")
        report.update(source_sha256=fingerprints[0] if source is not None else None,
                      mask_sha256=fingerprints[-1] if mask is not None else None,
                      output_sha256=sha256_file(temp))
        _status(progress, "Waiting for output lock, then saving image and provenance")
        with FileLock(str(output) + ".lock", timeout=600):
            _cancel(runtime.get("cancelled"))
            if fingerprints != [sha256_file(p) for p in inputs]:
                raise UpscaleError("Input or mask changed during processing.")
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
    for mode in MODES:
        p = commands.add_parser(mode, help={"generate": "Generate an image from text.",
                                             "edit": "Edit the entire source image with img2img.",
                                             "repaint": "Inpaint white mask areas with a dedicated model."}[mode])
        if mode != "generate":
            p.add_argument("input", type=Path)
        if mode == "repaint":
            p.add_argument("--mask", type=Path, required=True, help="White = repaint; black = preserve.")
        p.add_argument("-o", "--output", type=Path, required=True)
        p.add_argument("-m", "--model", choices=MODELS, help="Built-in model family (default sd15; inferred for local checkpoints).")
        p.add_argument("--checkpoint", help="Relative .safetensors filename in the active cache/checkpoints folder.")
        p.add_argument("--lora", nargs=2, action="append", default=[], metavar=("FILE", "WEIGHT"),
                       help="Local .safetensors path relative to models/lora and independent weight; repeat to combine.")
        p.add_argument("--prompt", required=True)
        p.add_argument("--negative-prompt", default="")
        if mode == "generate":
            p.add_argument("--width", type=int)
            p.add_argument("--height", type=int)
        else:
            p.add_argument("--strength", type=float, default=0.65 if mode == "edit" else 0.85)
        p.add_argument("--steps", type=int, default=30)
        p.add_argument("--guidance", type=float, default=7.5)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default="auto")
        p.add_argument("--precision", choices=["auto", "fp16", "fp32"], default="auto")
        p.add_argument("--offload", choices=["none", "model", "sequential"], default="none")
        p.add_argument("--offline", action="store_true")
        p.add_argument("--strict-checksums", action="store_true")
        p.add_argument("--overwrite", action="store_true")


def run_command(args):
    import sys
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
    options = DiffusionOptions(mode=args.command, model=model or "sd15", checkpoint=checkpoint,
        loras=loras, **{key: getattr(args, key) for key in (
        "prompt", "negative_prompt", "steps", "guidance", "seed", "device", "precision", "offload")},
        width=getattr(args, "width", None), height=getattr(args, "height", None),
        strength=getattr(args, "strength", 0.65))
    def progress(percent, message):
        prefix = f"[{percent:5.1f}%] " if percent is not None else ""
        print(prefix + message, file=sys.stderr, flush=True)
    print(run_diffusion(options, args.output, source=getattr(args, "input", None), mask=getattr(args, "mask", None),
                        cache_dir=args.cache_dir, offline=args.offline, strict_checksums=args.strict_checksums,
                        overwrite=args.overwrite, progress=progress))
    return 0
