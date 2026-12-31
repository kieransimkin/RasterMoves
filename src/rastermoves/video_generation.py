"""Short, low-memory video generation; separate from the existing video upscaler.

All checkpoints are local safetensors snapshots. No custom pipeline or remote
Python is executed. GPU memory requirements depend on clip size and runtime.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import argparse
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
from rastermoves.temporary import TemporaryDirectory

from PIL import Image, ImageOps

from .errors import DownloadCancelled, UpscaleError
from .moves import bitmap_job, publish_bitmap


@dataclass(frozen=True)
class VideoModel:
    repo: str
    label: str
    pipeline: str
    image_pipeline: str | None
    multiple: int
    frame_stride: int
    frames: int
    steps: int
    fps: int
    guidance: float
    offload: str
    license: str
    note: str
    motion_adapter: str | None = None
    trainable: bool = True
    snapshot_revision: str | None = None
    snapshot_files: tuple[str, ...] = ()

    @property
    def image_only(self):
        return self.pipeline == self.image_pipeline

    @property
    def accepts_prompt(self):
        return self.pipeline != SVD_PIPELINE


SVD_PIPELINE = "StableVideoDiffusionPipeline"
I2VGEN_PIPELINE = "I2VGenXLPipeline"
IMAGE_FP16_FILES = (
    "model_index.json", "feature_extractor/preprocessor_config.json",
    "image_encoder/config.json", "image_encoder/model.fp16.safetensors",
    "scheduler/scheduler_config.json", "unet/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors", "vae/config.json",
    "vae/diffusion_pytorch_model.fp16.safetensors",
)
I2VGEN_FP16_FILES = (*IMAGE_FP16_FILES, "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
                    "tokenizer/merges.txt", "tokenizer/vocab.json", "tokenizer/tokenizer_config.json",
                    "tokenizer/special_tokens_map.json")


VIDEO_MODELS = {
    "wan21-1.3b": VideoModel(
        "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "Wan 2.1 T2V 1.3B", "WanPipeline", None,
        16, 4, 25, 30, 16, 5.0, "group", "Apache-2.0",
        "General text-to-video; short 288p previews first, 480p for quality."),
    "ltx-2b-095": VideoModel(
        "Lightricks/LTX-Video-0.9.5", "LTX-Video 2B v0.9.5", "LTXPipeline", "LTXImageToVideoPipeline",
        32, 8, 25, 30, 24, 3.0, "group", "LTX model-specific license",
        "Text-to-video or animate an image; compact temporal latents. Non-distilled checkpoint."),
    "animatediff-lightning-4step": VideoModel(
        "ByteDance/AnimateDiff-Lightning", "AnimateDiff-Lightning 4-step (SD1.5)", "AnimateDiffPipeline", None,
        8, 1, 16, 4, 8, 1.0, "model", "Motion adapter and SD1.5 base licenses apply",
        "Fast storyboard/animation previews; lower motion fidelity, fixed four-step CFG-free recipe.",
        motion_adapter="animatediff_lightning_4step_diffusers.safetensors"),
    "animatediff-lightning-2step": VideoModel(
        "ByteDance/AnimateDiff-Lightning", "AnimateDiff-Lightning 2-step (SD1.5)", "AnimateDiffPipeline", None,
        8, 1, 16, 2, 8, 1.0, "model", "Motion adapter and SD1.5 base licenses apply",
        "Two-step storyboard previews with the matching distilled motion checkpoint.",
        motion_adapter="animatediff_lightning_2step_diffusers.safetensors", trainable=False),
    "animatediff-lightning-8step": VideoModel(
        "ByteDance/AnimateDiff-Lightning", "AnimateDiff-Lightning 8-step (SD1.5)", "AnimateDiffPipeline", None,
        8, 1, 16, 8, 8, 1.0, "model", "Motion adapter and SD1.5 base licenses apply",
        "Eight-step preview recipe with the matching distilled motion checkpoint.",
        motion_adapter="animatediff_lightning_8step_diffusers.safetensors", trainable=False),
    "cogvideox-2b": VideoModel(
        "zai-org/CogVideoX-2b", "CogVideoX-2B", "CogVideoXPipeline", None,
        16, 4, 25, 50, 8, 6.0, "group", "Apache-2.0",
        "Text-to-video with a 2B denoiser and a separate T5-XXL encoder.", trainable=False),
    "svd": VideoModel(
        "stabilityai/stable-video-diffusion-img2vid", "Stable Video Diffusion", SVD_PIPELINE, SVD_PIPELINE,
        8, 1, 14, 25, 7, 3.0, "model", "Stability AI model terms",
        "Image-only motion with a 14-frame reference recipe. Prompts are unavailable.",
        trainable=False, snapshot_revision="9cf024d5bfa8f56622af86c884f26a52f6676f2e",
        snapshot_files=IMAGE_FP16_FILES),
    "svd-xt": VideoModel(
        "stabilityai/stable-video-diffusion-img2vid-xt", "Stable Video Diffusion XT", SVD_PIPELINE, SVD_PIPELINE,
        8, 1, 25, 25, 7, 3.0, "model", "Stability AI model terms",
        "Image-only motion with a 25-frame reference recipe. Prompts are unavailable.",
        trainable=False, snapshot_revision="9e43909513c6714f1bc78bcb44d96e733cd242aa",
        snapshot_files=IMAGE_FP16_FILES),
    "i2vgen-xl": VideoModel(
        "ali-vilab/i2vgen-xl", "I2VGen-XL", I2VGEN_PIPELINE, I2VGEN_PIPELINE,
        32, 1, 16, 30, 16, 9.0, "model", "MIT (publisher model card)",
        "Animate a still with a motion prompt. Uses CLIP for both text and image conditioning.",
        trainable=False, snapshot_revision="39e1979ea27be737b0278c06755e321f2b4360d5",
        snapshot_files=I2VGEN_FP16_FILES),
}
TEXT_VIDEO_MODELS = tuple(name for name, spec in VIDEO_MODELS.items() if not spec.image_only)
IMAGE_VIDEO_MODELS = tuple(name for name, spec in VIDEO_MODELS.items() if spec.image_pipeline)
DEFAULT_IMAGE_VIDEO_MODEL = "svd"
DEFAULT_VIDEO_MODEL = "animatediff-lightning-4step"
LIGHTNING = DEFAULT_VIDEO_MODEL
TRAINABLE_VIDEO_MODELS = tuple(name for name, spec in VIDEO_MODELS.items() if spec.trainable)


@dataclass(frozen=True)
class VideoGenerationOptions:
    model: str = DEFAULT_VIDEO_MODEL
    prompt: str = ""
    negative_prompt: str = ""
    width: int = 512
    height: int = 288
    frames: int | None = None
    steps: int | None = None
    fps: int | None = None
    guidance: float | None = None
    seed: int = 0
    device: str = "cuda"
    offload: str = "auto"
    loras: tuple = ()  # LoraSelection records referencing completed dataset runs

    def __post_init__(self):
        spec = VIDEO_MODELS.get(self.model)
        if spec is not None:
            for name in ("frames", "steps", "fps", "guidance"):
                if getattr(self, name) is None:
                    object.__setattr__(self, name, getattr(spec, name))

    @property
    def spec(self):
        try:
            return VIDEO_MODELS[self.model]
        except KeyError as exc:
            raise UpscaleError(f"Unknown video generation model: {self.model}") from exc

    @property
    def effective_offload(self):
        return self.spec.offload if self.offload == "auto" else self.offload

    def validate(self, source=None):
        spec = self.spec
        if self.loras:
            if not spec.trainable:
                raise UpscaleError(f"{spec.label} does not support dataset adapters.")
            from .lora import validate_selections
            from .training import TRAINING_PREFIX
            validate_selections(self.loras)
            if any(not item.name.startswith(TRAINING_PREFIX) for item in self.loras):
                raise UpscaleError("Video LoRAs must reference RasterMoves training runs.")
        if source is None and spec.image_only:
            raise UpscaleError(f"{spec.label} requires an input image.")
        if source is not None and not spec.image_pipeline:
            raise UpscaleError(f"{spec.label} supports text-to-video only. Choose an image-to-video model.")
        if not isinstance(self.prompt, str) or not isinstance(self.negative_prompt, str):
            raise UpscaleError("Video prompts must be text.")
        if spec.accepts_prompt and not self.prompt.strip():
            raise UpscaleError("Enter a video prompt.")
        if not spec.accepts_prompt and (self.prompt.strip() or self.negative_prompt.strip()):
            raise UpscaleError(f"{spec.label} uses the input image without text prompts.")
        if any(type(v) is not int or not 128 <= v <= 1280 or v % spec.multiple
               for v in (self.width, self.height)) or self.width * self.height > 832 * 480:
            raise UpscaleError(f"Use dimensions divisible by {spec.multiple}, 128–1280 per axis, at most 832×480 pixels total.")
        if type(self.frames) is not int or not 9 <= self.frames <= 81 or (self.frames - 1) % spec.frame_stride:
            raise UpscaleError(f"Use 9–81 frames of the form 1 + n×{spec.frame_stride} (e.g. {spec.frames}).")
        if spec.image_only and self.frames > spec.frames:
            raise UpscaleError(f"{spec.label} is limited to {spec.frames} preview frames.")
        if spec.motion_adapter and not 9 <= self.frames <= 16:
            raise UpscaleError("AnimateDiff-Lightning preview clips are limited to 16 frames.")
        if type(self.steps) is not int or not 1 <= self.steps <= 100:
            raise UpscaleError("Use 1–100 inference steps.")
        if type(self.fps) is not int or not 1 <= self.fps <= 60:
            raise UpscaleError("Use 1–60 frames per second.")
        if isinstance(self.guidance, bool) or not isinstance(self.guidance, (int, float)) or not math.isfinite(self.guidance) or not 1 <= self.guidance <= 20:
            raise UpscaleError("Guidance must be between 1 and 20.")
        if self.negative_prompt.strip() and self.guidance <= 1:
            raise UpscaleError("Negative prompting requires guidance greater than 1.")
        if spec.motion_adapter and (self.steps != spec.steps or self.guidance != 1):
            raise UpscaleError(f"This Lightning motion adapter requires {spec.steps} steps and guidance 1.")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise UpscaleError("Seed must be an integer in 0..2^63-1.")
        if not isinstance(self.device, str) or not re.fullmatch(r"cuda(?::[0-9]+)?", self.device):
            raise UpscaleError("Video generation currently requires NVIDIA CUDA (cuda or cuda:N).")
        if self.offload not in {"auto", "group", "model", "sequential", "none"}:
            raise UpscaleError("Choose auto, group, model, sequential or none offload.")
        if (spec.motion_adapter or spec.image_only) and self.effective_offload == "group":
            raise UpscaleError(f"Use model or sequential offload for {spec.label}.")
        return self


def _expected_index(model):
    pipeline = VIDEO_MODELS[model].pipeline
    if pipeline in {SVD_PIPELINE, I2VGEN_PIPELINE}:
        components = {
            "feature_extractor": ["transformers", "CLIPImageProcessor"],
            "image_encoder": ["transformers", "CLIPVisionModelWithProjection"],
        }
        if pipeline == SVD_PIPELINE:
            return {**components, "scheduler": ["diffusers", "EulerDiscreteScheduler"],
                    "unet": ["diffusers", "UNetSpatioTemporalConditionModel"],
                    "vae": ["diffusers", "AutoencoderKLTemporalDecoder"]}
        return {**components, "scheduler": ["diffusers", "DDIMScheduler"],
                "text_encoder": ["transformers", "CLIPTextModel"],
                "tokenizer": ["transformers", "CLIPTokenizer"],
                "unet": ["diffusers", "I2VGenXLUNet"],
                "vae": ["diffusers", "AutoencoderKL"]}
    scheduler, transformer, vae = {
        "WanPipeline": ("UniPCMultistepScheduler", "WanTransformer3DModel", "AutoencoderKLWan"),
        "LTXPipeline": ("FlowMatchEulerDiscreteScheduler", "LTXVideoTransformer3DModel", "AutoencoderKLLTXVideo"),
        "CogVideoXPipeline": ("CogVideoXDDIMScheduler", "CogVideoXTransformer3DModel", "AutoencoderKLCogVideoX"),
    }[pipeline]
    wan = pipeline == "WanPipeline"
    return {
        "scheduler": ["diffusers", scheduler],
        "text_encoder": ["transformers", "UMT5EncoderModel" if wan else "T5EncoderModel"],
        "tokenizer": ["transformers", "T5TokenizerFast" if wan else "T5Tokenizer"],
        "transformer": ["diffusers", transformer],
        "vae": ["diffusers", vae],
    }


def _validate_index(model, root):
    expected = _expected_index(model)
    index = json.loads((root / "model_index.json").read_text(encoding="utf-8"))
    if (index.get("_class_name") != VIDEO_MODELS[model].pipeline
            or any(index.get(k) != v for k, v in expected.items())
            or any(k not in expected and not k.startswith("_") for k in index)):
        raise UpscaleError("Unexpected video model pipeline or component configuration.")


def _motion_manifest(cache, offline, cancel, model=LIGHTNING):
    from filelock import FileLock
    from .network import atomic_json

    spec = VIDEO_MODELS[model]
    repo, filename = spec.repo, spec.motion_adapter
    pin = cache / "native-manifests" / f"{model}.json"
    pin.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(pin) + ".lock", timeout=60):
        cancel()
        if pin.exists():
            record = json.loads(pin.read_text(encoding="utf-8"))
        elif offline:
            raise UpscaleError("Offline: no pinned AnimateDiff motion adapter. Download once online.")
        else:
            from huggingface_hub import HfApi
            info = HfApi().model_info(repo, files_metadata=True)
            file = next((s for s in info.siblings if s.rfilename == filename), None)
            if file is None or file.lfs is None:
                raise UpscaleError("Publisher did not provide a verifiable motion adapter.")
            record = {"repo": repo, "revision": info.sha, "filename": filename,
                      "sha256": file.lfs.sha256, "size": file.size}
        if (record.get("repo") != repo or record.get("filename") != filename
                or not re.fullmatch(r"[0-9a-f]{40}", record.get("revision") or "")
                or not re.fullmatch(r"[0-9a-f]{64}", record.get("sha256") or "")
                or type(record.get("size")) is not int or record["size"] <= 0):
            raise UpscaleError("Invalid pinned motion adapter manifest.")
        if not pin.exists():
            atomic_json(pin, record)
    return record


def _motion_adapter(model, cache, offline, progress, cancel, dtype, diffusers):
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from .downloads import sha256_file
    from .diffusion import _byte_progress, _hub_progress_class
    record = _motion_manifest(cache, offline, cancel, model)
    repo = record["repo"]
    if progress:
        progress(None, "Checking/downloading AnimateDiff-Lightning motion adapter")
    kwargs = dict(revision=record["revision"], cache_dir=str(cache / "diffusion-hub"), local_files_only=offline)
    if not offline and "tqdm_class" in inspect.signature(hf_hub_download).parameters:
        kwargs["tqdm_class"] = _hub_progress_class(_byte_progress(progress, "Motion adapter", rate=True))
    path = Path(hf_hub_download(repo, record["filename"], **kwargs))
    cancel()
    report = _byte_progress(progress, "Verifying motion adapter")
    if path.stat().st_size != record["size"] or sha256_file(path, progress=lambda a, b: (cancel(), report(a, b))) != record["sha256"]:
        raise UpscaleError("Motion adapter checksum/size mismatch.")
    adapter = diffusers.MotionAdapter().to(dtype=dtype)
    adapter.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    return adapter, record


def _configure_video_decoder(pipe, spec):
    # The SVD temporal decoder exposes these mixin methods but cannot use
    # either of them. SVD already limits VAE memory with decode_chunk_size.
    if spec.pipeline == SVD_PIPELINE:
        return
    for method in ("enable_tiling", "enable_slicing"):
        enable = getattr(pipe.vae, method, None)
        if callable(enable):
            enable()


def _load_pipeline(options, source, cache, offline, progress, cancelled, torch, *, training=False):
    from .diffusion import DiffusionOptions, download_pipeline, _byte_progress, _hub_progress_class
    from .refinement.diffusers_backend import select_device
    from .special_diffusion import acquire_data_snapshot
    import diffusers

    def status(message):
        if progress:
            progress(None, message)

    def cancel():
        if cancelled and cancelled():
            raise DownloadCancelled("Video generation cancelled.")

    device, _ = select_device(torch, options.device, "fp32")
    if not device.startswith("cuda:"):
        raise UpscaleError("CUDA is required for the current video recipes.")
    spec = options.spec
    fp16 = not training and (spec.motion_adapter or spec.image_only or spec.pipeline == "CogVideoXPipeline")
    with torch.cuda.device(device):
        if not fp16 and not torch.cuda.is_bf16_supported():
            raise UpscaleError("Video training, Wan and LTX require BF16-capable CUDA.")
    dtype = torch.float16 if fp16 else torch.bfloat16
    kwargs = dict(torch_dtype=dtype, local_files_only=True, use_safetensors=True, low_cpu_mem_usage=True, safety_checker=None)
    try:
        cls = getattr(diffusers, options.spec.image_pipeline if source is not None else options.spec.pipeline)
        if options.spec.motion_adapter:
            root, base = download_pipeline(DiffusionOptions(model="sd15", mode="generate"),
                                           cache_dir=cache, offline=offline, strict_checksums=True,
                                           progress=progress, cancelled=cancelled)
            adapter, motion = _motion_adapter(options.model, cache, offline, progress, cancel, dtype, diffusers)
            status("Loading SD1.5 with the verified Lightning motion adapter")
            pipe = cls.from_pretrained(str(root), motion_adapter=adapter, **kwargs)
            pipe.scheduler = diffusers.EulerDiscreteScheduler.from_config(
                pipe.scheduler.config, timestep_spacing="trailing", beta_schedule="linear")
            inventory = {"base": base, "motion": motion}
        else:
            root, inventory = acquire_data_snapshot(
                options.spec, cache, offline, validate=lambda path: _validate_index(options.model, path),
                status=status, byte_progress=lambda label, **kw: _byte_progress(progress, label, **kw),
                tqdm_class=_hub_progress_class, cancel=cancel)
            cancel()
            status(f"Loading {spec.label} in host memory")
            if spec.snapshot_files:
                kwargs["variant"] = "fp16"
            if spec.pipeline == "WanPipeline":
                vae = diffusers.AutoencoderKLWan.from_pretrained(str(root / "vae"), torch_dtype=torch.float32,
                                                                 local_files_only=True, use_safetensors=True)
                kwargs["vae"] = vae
            pipe = cls.from_pretrained(str(root), **kwargs)
        cancel()
        if spec.image_only:
            enable_chunking = getattr(pipe.unet, "enable_forward_chunking", None)
            if callable(enable_chunking):
                enable_chunking()
        _configure_video_decoder(pipe, spec)
        if training:
            # Training stages its own frozen encoder/VAE and does not install
            # inference offload hooks on the differentiable denoiser.
            if options.loras:
                raise UpscaleError("Video training starts from the pinned unadapted base.")
            return pipe, inventory, device, str(dtype)
        if options.loras:
            from .video_training import load_video_adapters
            inventory["loras"] = load_video_adapters(pipe, options.model, options.loras, cache,
                                                    torch=torch, dtype=dtype, cancel=cancel, progress=progress)
        offload = options.effective_offload
        status(f"Configuring {device} · {dtype} · {offload} offload")
        gpu_id = int(device.split(":")[1])
        if offload == "group":
            from diffusers.hooks import apply_group_offloading
            # No stream prefetch: do not duplicate a second layer group in VRAM.
            # Offload the large text encoder too; 8GB cannot hold UMT5/T5-XXL alone.
            for module in (pipe.text_encoder, pipe.transformer):
                apply_group_offloading(module, onload_device=torch.device(device),
                                       offload_device=torch.device("cpu"), offload_type="leaf_level", use_stream=False)
            pipe.vae.to(device)
        elif offload == "model":
            pipe.enable_model_cpu_offload(gpu_id=gpu_id)
        elif offload == "sequential":
            pipe.enable_sequential_cpu_offload(gpu_id=gpu_id)
        else:
            pipe.to(device)
        pipe.set_progress_bar_config(disable=True)
        return pipe, inventory, device, str(dtype)
    except (DownloadCancelled, UpscaleError, torch.cuda.OutOfMemoryError):
        raise
    except Exception as exc:
        raise UpscaleError(f"Could not prepare {options.spec.label}: {exc}") from exc


def _prepare_image(source, options):
    if source is None:
        return None
    from .pipeline import _prepare
    from .resolution import check_source_size
    with Image.open(source) as opened:
        check_source_size(*opened.size)
        color, _, _ = _prepare(opened)
        return ImageOps.fit(color.convert("RGB"), (options.width, options.height), Image.Resampling.LANCZOS)


def _inference_kwargs(options, image, generator, callback):
    spec = options.spec
    result = dict(height=options.height, width=options.width, num_frames=options.frames,
                  num_inference_steps=options.steps, generator=generator, output_type="pil")
    if spec.pipeline != I2VGEN_PIPELINE:
        result.update(callback_on_step_end=callback, callback_on_step_end_tensor_inputs=[])
    if spec.accepts_prompt:
        result.update(prompt=options.prompt, guidance_scale=options.guidance)
        if options.negative_prompt.strip():
            result["negative_prompt"] = options.negative_prompt
    else:
        result.update(max_guidance_scale=options.guidance, fps=options.fps, decode_chunk_size=2)
    if spec.pipeline == I2VGEN_PIPELINE:
        result.update(target_fps=options.fps, decode_chunk_size=1)
    if options.spec.pipeline == "LTXPipeline":
        result.update(frame_rate=options.fps, decode_timestep=0.05, decode_noise_scale=0.025)
    elif options.spec.motion_adapter:
        result["decode_chunk_size"] = 2
    if image is not None:
        result["image"] = image
    return result


def _encode_frames(frames, output, options, progress, cancel):
    from .video import _av
    av = _av()
    if len(frames) != options.frames:
        raise UpscaleError(f"Video pipeline returned {len(frames)} frames; expected {options.frames}.")
    with av.open(str(output), "w") as writer:
        stream = writer.add_stream("libx264", rate=options.fps)
        stream.width, stream.height = options.width, options.height
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "fast"}
        for i, frame in enumerate(frames):
            cancel()
            if not isinstance(frame, Image.Image) or frame.size != (options.width, options.height):
                raise UpscaleError("Video pipeline returned an unexpected frame format or dimensions.")
            frame = frame.convert("RGB")
            publish_bitmap(frame, "video-generation-frame", frame_index=i, frame_count=options.frames, fps=options.fps)
            for packet in stream.encode(av.VideoFrame.from_image(frame)):
                writer.mux(packet)
            if progress:
                progress(100 * (i + 1) / options.frames, f"Encoding frame {i + 1}/{options.frames}")
        for packet in stream.encode():
            writer.mux(packet)


@bitmap_job("generate-video")
def generate_video(options, output, *, source=None, cache_dir=None, offline=False, overwrite=False,
                   progress=None, cancelled=None):
    """Return a playable silent MP4 and reproducibility sidecar; never publish a partial video."""
    from .downloads import Downloader
    from .network import atomic_json
    from .video import _av
    options.validate(source)
    output = Path(output)
    report_path = output.with_suffix(output.suffix + ".json")
    if output.suffix.lower() != ".mp4" or output.is_symlink() or report_path.is_symlink():
        raise UpscaleError("Choose a regular .mp4 output and sidecar location.")
    if not overwrite and (output.exists() or report_path.exists()):
        raise UpscaleError(f"Output or its report already exists: {output}")
    if source is not None:
        source = Path(source)
        if source.resolve() in {output.resolve(), report_path.resolve()} or any(
                candidate.exists() and source.samefile(candidate) for candidate in (output, report_path)):
            raise UpscaleError("Input and output must be different files.")
    _av()  # fail before downloads if the existing video encoder is unavailable
    try:
        import torch
        import diffusers  # noqa: F401
    except Exception as exc:
        raise UpscaleError("Install a working CUDA rastermoves[refine,video] runtime.") from exc
    dl = Downloader(cache_dir, offline=offline)
    if options.loras:
        from .training import resolve_trained_adapter
        for selection in options.loras:
            resolve_trained_adapter(selection.name, dl.root, family=options.model, mode="generate", verify_target=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Probe the actual destination before starting costly downloads/inference.
    with TemporaryDirectory(dir=output.parent, prefix=".rastermoves-probe-") as probe:
        first = Path(probe) / "write-test"
        first.write_bytes(b"rastermoves")
        if first.read_bytes() != b"rastermoves":
            raise UpscaleError("Output directory preflight failed: readback mismatch.")
        first.rename(first.with_name("rename-test"))

    def cancel():
        if cancelled and cancelled():
            raise DownloadCancelled("Video generation cancelled.")

    cancel()
    image = _prepare_image(source, options)
    pipe = None
    try:
        pipe, inventory, device, dtype = _load_pipeline(options, source, dl.root, dl.offline, progress, cancelled, torch)
        def callback(_pipe, step, _timestep, values):
            cancel()
            if progress:
                progress(100 * (step + 1) / options.steps, f"Denoising step {step + 1}/{options.steps}")
            return values
        if progress:
            progress(0, f"Generating {options.frames} frames; VAE decoding follows denoising")
        # LTX image conditioning draws decode noise directly on the CUDA device.
        rng_device = device if image is not None and options.spec.pipeline == "LTXPipeline" else "cpu"
        generator = torch.Generator(device=rng_device).manual_seed(options.seed)
        with torch.inference_mode():
            frames = pipe(**_inference_kwargs(options, image, generator, callback)).frames[0]
        cancel()
        metadata = {"operation": "generate-video", "options": asdict(options), "device": device,
                    "dtype": dtype, "offload": options.effective_offload, "model_inventory": inventory,
                    "source": str(source) if source is not None else None, "audio": False,
                    "duration_seconds": options.frames / options.fps}
        with TemporaryDirectory(dir=output.parent, prefix=".rastermoves-video-") as scratch:
            stage = Path(scratch) / "result.mp4"
            sidecar = Path(scratch) / "result.mp4.json"
            _encode_frames(frames, stage, options, progress, cancel)
            atomic_json(sidecar, metadata)
            cancel()
            if overwrite:
                os.replace(stage, output)
                os.replace(sidecar, report_path)
            else:
                # Do not replace an output that appeared during inference.
                os.link(stage, output)
                try:
                    os.link(sidecar, report_path)
                except BaseException:
                    output.unlink()
                    raise
        if progress:
            progress(100, f"Saved {output}")
        return output
    except torch.cuda.OutOfMemoryError as exc:
        raise UpscaleError("CUDA ran out of memory. Close other GPU jobs, reduce frames/dimensions or use sequential offload.") from exc
    finally:
        del pipe
        torch.cuda.empty_cache()


def add_arguments(commands):
    commands.add_parser("video-models", help="List short-video generation recipes and defaults.")
    commands.add_parser("image-to-video-models", help="List recipes that animate an input image.")
    text = commands.add_parser("generate-video", help="Generate a short silent video from text or an LTX input image.")
    images = commands.add_parser("image-to-video", help="Animate an input image into a short silent MP4.")
    for parser, choices, default in ((text, TEXT_VIDEO_MODELS, DEFAULT_VIDEO_MODEL),
                                     (images, IMAGE_VIDEO_MODELS, DEFAULT_IMAGE_VIDEO_MODEL)):
        image_route = parser is images
        parser.add_argument("-m", "--model", choices=choices, default=default)
        parser.add_argument("--prompt", required=not image_route, default="",
                            help="Motion prompt for models that accept text.")
        parser.add_argument("--image", type=Path, required=image_route, help="Image to animate.")
        _add_video_settings(parser)


def _add_video_settings(p):
    p.add_argument("--negative-prompt", default="")
    p.add_argument("-o", "--output", required=True, type=Path)
    for name, default in (("width", 512), ("height", 288), ("frames", None), ("steps", None), ("fps", None), ("seed", 0)):
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--guidance", type=float)
    p.add_argument("--device", default="cuda")
    p.add_argument("--offload", choices=("auto", "group", "model", "sequential", "none"), default="auto")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dataset", action="append", nargs=2, default=[], metavar=("NAME", "WEIGHT"),
                   help="Use a matching trained video dataset adapter; repeat to combine.")
    p.add_argument("--lora", action="append", nargs=2, default=[], metavar=("TRAINING_REF", "WEIGHT"),
                   help="Use an exact training:NAME/RUN_ID reference; repeat to combine.")
    p.add_argument("--train-missing", action="store_true", help="Explicitly authorize training missing video adapters.")


def run_command(args: argparse.Namespace):
    if args.command in {"video-models", "image-to-video-models"}:
        names = IMAGE_VIDEO_MODELS if args.command == "image-to-video-models" else TEXT_VIDEO_MODELS
        print(json.dumps([{"id": name, **asdict(VIDEO_MODELS[name]),
                           "accepts_prompt": VIDEO_MODELS[name].accepts_prompt,
                           "requires_image": VIDEO_MODELS[name].image_only} for name in names], indent=2))
        return 0
    from dataclasses import replace
    explicit = ()
    if args.lora:
        from .lora import LoraSelection
        try:
            explicit = tuple(LoraSelection(name, float(weight)).validate() for name, weight in args.lora)
        except ValueError as exc:
            raise UpscaleError("Video LoRA weights must be finite numbers.") from exc
    options = VideoGenerationOptions(**{k: getattr(args, k) for k in VideoGenerationOptions.__dataclass_fields__
                                        if k != "loras"}, loras=explicit).validate(args.image)
    def progress(pct, message):
        print((f"[{pct:5.1f}%] " if pct is not None else "") + message, file=sys.stderr, flush=True)
    # Guard output before an explicitly authorized but expensive train-if-missing.
    if not args.overwrite and (args.output.exists() or args.output.with_suffix(args.output.suffix + ".json").exists()):
        raise UpscaleError(f"Output or its report already exists: {args.output}")
    if (args.command == "image-to-video" or args.dataset) and args.image is not None and not args.image.is_file():
        raise UpscaleError("Choose an existing first image.")
    if explicit:
        from .training import resolve_trained_adapter
        for selection in explicit:
            resolve_trained_adapter(selection.name, args.cache_dir, family=options.model, mode="generate", verify_target=True)
    selected = ()
    if args.dataset:
        if args.output.suffix.lower() != ".mp4" or args.output.is_symlink() or args.output.with_suffix(args.output.suffix + ".json").is_symlink():
            raise UpscaleError("Choose a regular .mp4 output and sidecar location.")
        from .video_training import select_video_datasets
        selected = select_video_datasets(args.dataset, options.model, args.cache_dir,
                                         train_missing=args.train_missing, offline=args.offline, device=options.device,
                                         progress=progress)
    options = replace(options, loras=explicit + selected).validate(args.image)
    print(generate_video(options, args.output, source=args.image, cache_dir=args.cache_dir,
                         offline=args.offline, overwrite=args.overwrite, progress=progress))
    return 0
