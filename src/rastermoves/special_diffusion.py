"""Explicit image-only Diffusers recipes for Z-Image, SANA and PixArt.

Resolve and persist an immutable snapshot manifest before downloading. The
allowlist contains only data files and only known pipeline components.
"""
from dataclasses import dataclass
import hashlib
import inspect
import json
from pathlib import Path
import re

from filelock import FileLock

from .downloads import Downloader, sha256_file
from .errors import UpscaleError
from .network import atomic_json
from .native_backend import _get
from . import sd35


@dataclass(frozen=True)
class Special:
    repo: str
    label: str
    modes: tuple[str, ...]
    strengths: str
    weaknesses: str
    hardware: str
    steps: int
    guidance: float
    multiple: int
    negative: bool = True
    fixed_guidance: bool = False
    resolution: int = 1024
    default_weights_only: bool = False

    def describe(self):
        return (f"{self.label}\nStrengths: {self.strengths}\nLimitations: {self.weaknesses}\n"
                f"Hardware (estimated starting target): {self.hardware}\n"
                f"Default: {self.resolution} px, {self.steps} steps, guidance {self.guidance:g}.")


SPECIAL = {
    sd35.MODEL: Special(sd35.REPO, "SD3.5 Medium · Diffusers",
        ("generate",), "MMDiT-X with joint image/text and dual attention; captioned dataset LoRAs.",
        "Gated publisher snapshot, three text encoders and substantial host memory; generation only.",
        "8 GB training candidate with frozen-linear streaming; actual fit unqualified.",
        40, 4.5, 16, default_weights_only=True),
    "pixart-alpha-512-diffusers": Special("PixArt-alpha/PixArt-XL-2-512x512", "PixArt Alpha · 512px",
        ("generate",), "Compact 600M denoiser; captioned appearance LoRAs and low-resolution iteration.",
        "Large T5 text encoder, sequential CPU offload is slower.", "8 GB candidate; training VRAM unqualified.",
        20, 4.5, 16, resolution=512, default_weights_only=True),
    "pixart-sigma-diffusers": Special("PixArt-alpha/PixArt-Sigma-XL-2-1024-MS", "PixArt Sigma · 1024px",
        ("generate",), "Compact denoiser with higher-resolution composition and captioned LoRAs.",
        "Large T5 encoder; 1024px training activations can exceed 8 GB.", "Start training at 512px; VRAM unqualified.",
        20, 4.5, 16, default_weights_only=True),
    "sana-0.6b-512": Special("Efficient-Large-Model/Sana_600M_512px_diffusers", "SANA 600M · 512px",
        ("generate",), "Compact non-distilled generator; small attention LoRAs and quick iteration.",
        "Lower native resolution; less capable on complex scenes and text.",
        "8 GB starting target with model/sequential offload; training VRAM must be measured.",
        20, 4.5, 32, resolution=512, default_weights_only=True),
    "z-image-turbo-diffusers": Special("Tongyi-MAI/Z-Image-Turbo", "Z-Image Turbo · Diffusers BF16",
        ("generate", "edit", "repaint"), "Fast generation; conventional img2img and mask-limited repaint.",
        "Full precision weights require offloading; no negative prompt on the distilled variant.",
        "12–16 GB with CPU offload; 8 GB may need sequential offload and considerable RAM.", 9, 0, 16, False, True),
    "z-image-base-diffusers": Special("Tongyi-MAI/Z-Image", "Z-Image Base · Diffusers BF16",
        ("generate", "edit", "repaint"), "Creative control, negative prompts and img2img/inpainting.",
        "More steps and large full precision weights.", "12–16 GB with offload; 8 GB is a stretch.", 30, 5, 16),
}
for size in ("0.6", "1.6"):
    SPECIAL[f"sana-sprint-{size}b"] = Special(
        f"Efficient-Large-Model/Sana_Sprint_{size}B_1024px_diffusers", f"SANA Sprint {size}B",
        ("generate",), "Very fast one-to-four-step 1024px image generation.",
        "Fewer sampling controls; no negative prompt or editing in this recipe.",
        "8 GB with BF16 CPU offload; 12 GB more headroom.", 2, 4.5, 32, False)
for size in ("1.6", "4.8"):
    SPECIAL[f"sana-1-5-{size}b"] = Special(
        f"Efficient-Large-Model/SANA1.5_{size}B_1024px_diffusers", f"SANA 1.5 {size}B",
        ("generate",), "Efficient high-resolution generation with a compact latent space.",
        "Gemma encoder and full precision transformer consume memory; generation only.",
        "8–12 GB with offload." if size == "1.6" else "12–16 GB with offload; 8 GB sequential offload.", 20, 4.5, 32)


def pipeline_name(model, mode):
    if model == sd35.MODEL:
        return "StableDiffusion3Pipeline"
    if model.startswith("pixart-"):
        return "PixArtAlphaPipeline" if model == "pixart-alpha-512-diffusers" else "PixArtSigmaPipeline"
    if model.startswith("z-image-"):
        return {"generate": "ZImagePipeline", "edit": "ZImageImg2ImgPipeline", "repaint": "ZImageInpaintPipeline"}[mode]
    return "SanaSprintPipeline" if model.startswith("sana-sprint-") else "SanaPipeline"


def _allowed(name):
    # No alternative framework weights, scripts, remote pipeline definitions,
    # path traversal, or arbitrary subdirectories.
    if name == "model_index.json":
        return True
    return bool(re.fullmatch(r"(?:scheduler|text_encoder|tokenizer|transformer|vae)/[\w.-]+\.(?:json|txt|model|safetensors|spm)", name))


def _recipe_allowed(spec, filename):
    exact_files = getattr(spec, "snapshot_files", ())
    if exact_files:
        return filename in exact_files
    if spec.repo == sd35.REPO:
        return filename in sd35.FILES
    return _allowed(filename) and not (getattr(spec, "default_weights_only", False)
        and re.search(r"\.(?:fp16|bf16|fp32)(?:[.-]|$)", filename))


def _manifest(spec, cache, offline):
    p = cache / "native-manifests" / ("snapshot-" + hashlib.sha256(spec.repo.encode()).hexdigest() + ".json")
    p.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(p) + ".lock", timeout=60):
        if p.exists():
            record = json.loads(p.read_text(encoding="utf-8"))
        elif offline:
            raise UpscaleError("Offline: no pinned snapshot manifest. Download this model once online.")
        else:
            from huggingface_hub import HfApi
            revision = getattr(spec, "snapshot_revision", None)
            options = {"revision": revision} if revision else {}
            info = HfApi().model_info(spec.repo, files_metadata=True, **options)
            files = []
            for f in info.siblings:
                if _recipe_allowed(spec, f.rfilename):
                    lfs = _get(f, "lfs")
                    files.append({"filename": f.rfilename, "sha256": _get(lfs, "sha256") if lfs else None,
                                  "blob_id": _get(f, "blob_id"), "size": _get(f, "size")})
            record = {"repo": spec.repo, "revision": info.sha, "files": files}
        _validate_manifest(spec, record)
        if not p.exists():
            atomic_json(p, record)
    return record


def _validate_manifest(spec, record):
    if (record.get("repo") != spec.repo or not re.fullmatch(r"[0-9a-f]{40}", record.get("revision") or "")
            or not isinstance(record.get("files"), list)):
        raise UpscaleError("Invalid image model snapshot manifest.")
    names = set()
    for f in record["files"]:
        name = f.get("filename", "")
        if (not _recipe_allowed(spec, name) or name in names or not (re.fullmatch(r"[0-9a-f]{64}", f.get("sha256") or "")
                or (not name.endswith(".safetensors") and re.fullmatch(r"[0-9a-f]{40}", f.get("blob_id") or "")))):
            raise UpscaleError(f"Unsafe or unverifiable image model file: {name}")
        names.add(name)
    exact_files = getattr(spec, "snapshot_files", ())
    if exact_files:
        if names != set(exact_files) or record["revision"] != spec.snapshot_revision:
            raise UpscaleError("Incomplete or unexpected pinned model snapshot.")
        return
    if spec.repo == sd35.REPO and names != sd35.FILES:
        raise UpscaleError("Incomplete SD3.5 Medium three-encoder snapshot manifest.")
    if "model_index.json" not in names or any(not any(n.startswith(c + "/") for n in names)
            for c in ("scheduler", "text_encoder", "tokenizer", "transformer", "vae")):
        raise UpscaleError("Incomplete image model snapshot manifest.")


def validate_index(model, root):
    index = json.loads((root / "model_index.json").read_text(encoding="utf-8"))
    if model == sd35.MODEL:
        sd35.validate_index(index)
        return
    if model.startswith("pixart-"):
        expected = {"scheduler": ["diffusers", "DPMSolverMultistepScheduler"],
                    "text_encoder": ["transformers", "T5EncoderModel"],
                    "tokenizer": ["transformers", "T5Tokenizer"],
                    "vae": ["diffusers", "AutoencoderKL"],
                    "transformer": ["diffusers", "Transformer2DModel"]}
        # Official older checkpoints identify the original class by its legacy name.
        if index.get("transformer") == ["diffusers", "PixArtTransformer2DModel"]:
            expected["transformer"] = index["transformer"]
        if (index.get("_class_name") != pipeline_name(model, "generate")
                or any(index.get(k) != v for k, v in expected.items())
                or any(k not in expected and not k.startswith("_") for k in index)):
            raise UpscaleError("Unexpected PixArt pipeline or components in model_index.json.")
        return
    z = model.startswith("z-image-")
    sprint = model.startswith("sana-sprint-")
    expected = {"scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler" if z else "SCMScheduler" if sprint else "DPMSolverMultistepScheduler"],
                "text_encoder": ["transformers", "Qwen3Model" if z else "Gemma2Model"],
                "tokenizer": ["transformers", "Qwen2Tokenizer" if z else "GemmaTokenizerFast"],
                "transformer": ["diffusers", "ZImageTransformer2DModel" if z else "SanaTransformer2DModel"],
                "vae": ["diffusers", "AutoencoderKL" if z else "AutoencoderDC"]}
    if index.get("_class_name") != pipeline_name(model, "generate") or any(index.get(k) != v for k,v in expected.items()) or any(k not in expected and not k.startswith("_") for k in index):
        raise UpscaleError("Unexpected image pipeline or components in model_index.json.")


def acquire_snapshot(model, cache_dir, offline, *, status, byte_progress, tqdm_class, cancel):
    return acquire_data_snapshot(SPECIAL[model], cache_dir, offline, validate=lambda root: validate_index(model, root),
                                 status=status, byte_progress=byte_progress, tqdm_class=tqdm_class, cancel=cancel)


def acquire_data_snapshot(spec, cache_dir, offline, *, validate, status, byte_progress, tqdm_class, cancel):
    """Acquire a pinned, checksum-verified data-only diffusion snapshot."""
    from huggingface_hub import hf_hub_download, try_to_load_from_cache
    dl = Downloader(cache_dir, offline=offline)
    status(f"Resolving model snapshot · {spec.label}")
    receipt = _manifest(spec, dl.root, dl.offline)
    root = None
    inventory = []
    files = sorted(receipt["files"], key=lambda f: f["filename"] != "model_index.json")
    for i, f in enumerate(files, 1):
        cancel()
        name = f["filename"]
        args = dict(revision=receipt["revision"], cache_dir=str(dl.root / "diffusion-hub"))
        cached = try_to_load_from_cache(spec.repo, name, **args)
        if isinstance(cached, (str, Path)) and Path(cached).is_file():
            path = Path(cached)
        else:
            status(f"Checking/downloading component {i}/{len(files)} · {name}")
            args["local_files_only"] = dl.offline
            if not dl.offline and "tqdm_class" in inspect.signature(hf_hub_download).parameters:
                args["tqdm_class"] = tqdm_class(byte_progress(f"Downloading {name}", rate=True))
            path = Path(hf_hub_download(spec.repo, name, **args))
        candidate = path.parents[len(Path(name).parts) - 1]
        if root is not None and candidate != root:
            raise UpscaleError("Image snapshot files resolved to different roots.")
        root = candidate
        report = byte_progress(f"Verifying {name}")
        digest = sha256_file(path, progress=lambda a,b: (cancel(), report(a,b)))
        valid = digest == f["sha256"] if f["sha256"] else hashlib.sha1(f"blob {path.stat().st_size}\0".encode() + path.read_bytes()).hexdigest() == f["blob_id"]
        if not valid or (f["size"] is not None and path.stat().st_size != f["size"]):
            raise UpscaleError(f"Image model checksum or size mismatch: {name}")
        inventory.append({"filename": name, "sha256": digest, "content_address_verified": True})
        if name == "model_index.json":
            validate(root)
    return root, {"repo_id": spec.repo, "revision": receipt["revision"], "files": inventory}


def load_snapshot_pipeline(model, mode, root, dtype, diffusers):
    cls = getattr(diffusers, pipeline_name(model, mode))
    kwargs = dict(torch_dtype=dtype, local_files_only=True, use_safetensors=True, low_cpu_mem_usage=True)
    if model == sd35.MODEL:
        sd35.validate_config(root)
    if model.startswith("pixart-"):
        # The publisher index uses legacy Transformer2DModel. Instantiate the
        # known PixArt class explicitly, with the expected conditioning contract.
        cfg = json.loads((root / "transformer/config.json").read_text(encoding="utf-8"))
        sample_size = 64 if model == "pixart-alpha-512-diffusers" else 128
        if (cfg.get("_class_name") not in {"Transformer2DModel", "PixArtTransformer2DModel"}
                or cfg.get("sample_size") != sample_size or cfg.get("in_channels") != 4
                or cfg.get("out_channels") != 8 or cfg.get("patch_size") != 2
                or cfg.get("use_additional_conditions", False) is not False):
            raise UpscaleError("Unexpected PixArt latent, prediction or conditioning configuration.")
        kwargs["transformer"] = diffusers.PixArtTransformer2DModel.from_pretrained(
            str(root / "transformer"), **kwargs)
    return cls.from_pretrained(str(root), **kwargs)


def load_special(options, *, cache_dir, offline, strict_checksums, progress, cancelled):
    from .diffusion import _status, _byte_progress, _hub_progress_class, _cancel
    from .refinement.diffusers_backend import select_device
    from .lora import prepare_loras
    from .special_training import load_special_adapters
    prepare_loras(options, cache_dir, strict_checksums=strict_checksums)
    import torch
    import diffusers
    status = lambda s: _status(progress, s)
    cancel = lambda: _cancel(cancelled)
    device, _ = select_device(torch, options.device, "fp32")
    precision = "bf16" if options.precision == "auto" and device.startswith("cuda") else "fp32" if options.precision == "auto" else options.precision
    if precision == "bf16" and device.startswith("cuda"):
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise UpscaleError("BF16-capable CUDA required; select FP32 with sufficient RAM.")
    if precision not in ("bf16", "fp32"):
        raise UpscaleError("Use BF16 or FP32 for this image model.")
    # T5-XXL alone exceeds an 8GB card in BF16. Do not move the whole encoder
    # into VRAM by default; sequential offload is slower but much less demanding.
    automatic = ("sequential" if options.model.startswith("pixart-") or options.model == sd35.MODEL else "model") if device.startswith("cuda") else "none"
    offload = options.offload if options.offload != "auto" else automatic
    if offload not in ("none", "model", "sequential") or (offload != "none" and not device.startswith("cuda")):
        raise UpscaleError("This image model supports CUDA model/sequential offload or no offload.")
    root, inventory = acquire_snapshot(options.model, cache_dir, offline, status=status,
        byte_progress=lambda label, **kw: _byte_progress(progress, label, **kw), tqdm_class=_hub_progress_class, cancel=cancel)
    status(f"Loading {SPECIAL[options.model].label} · {precision}")
    pipe = load_snapshot_pipeline(options.model, options.mode, root,
                                  torch.bfloat16 if precision == "bf16" else torch.float32, diffusers)
    if options.loras:
        inventory["loras"] = load_special_adapters(pipe, options.model, options.loras, cache_dir,
            progress=progress, cancel=cancel, torch=torch, dtype=pipe.transformer.dtype)
    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    if offload == "model":
        pipe.enable_model_cpu_offload(device=device)
    elif offload == "sequential":
        pipe.enable_sequential_cpu_offload(device=device)
    else:
        pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return torch, pipe, device, precision, inventory
