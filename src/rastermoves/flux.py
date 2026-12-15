"""Pinned FLUX.1-dev / Kontext-dev Q5_K_S transformers and native Diffusers assembly.

No full-precision transformer or remote Python is loaded. The other components
are fetched through the existing verified diffusion snapshot downloader.
"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
import json
from pathlib import Path

from .checkpoints import checkpoint_dir
from .downloads import Downloader, sha256_file
from .errors import UpscaleError
from .refinement.specs import Component

FLUX_MODEL = "flux1-dev-q5-k-s"
FLUX_LABEL = "FLUX.1 Dev · GGUF Q5_K_S"
FLUX_REPO = Component("base", "black-forest-labs/FLUX.1-dev",
                      "45d95c497444bbaebe766e1528792fc9158c0c3a", "flux-1-dev-non-commercial-license")
GGUF_REPO = "city96/FLUX.1-dev-gguf"
GGUF_REVISION = "0578fc279c2080d4ea31909484512e2e1cdd8601"
GGUF_FILENAME = "flux1-dev-Q5_K_S.gguf"
GGUF_SIZE = 8285267232
GGUF_SHA256 = "aa76146ca0f1b09c67e0c3fcef18be3a375837ecd5aaa021d3e9ebc558bd68f9"

KONTEXT_MODEL = "flux1-kontext-dev-q5-k-s"
KONTEXT_LABEL = "FLUX.1 Kontext Dev · GGUF Q5_K_S"
KONTEXT_REPO = Component("base", "black-forest-labs/FLUX.1-Kontext-dev",
                         "5b73edc910e96f4bf9588a4708e2b9a6d0755123", "flux-1-dev-non-commercial-license")
KONTEXT_GGUF_REPO = "QuantStack/FLUX.1-Kontext-dev-GGUF"
KONTEXT_GGUF_REVISION = "3b11d70c676f5e015dd4b7c6fc2e60a0ccd15100"
KONTEXT_GGUF_FILENAME = "flux1-kontext-dev-Q5_K_S.gguf"
KONTEXT_GGUF_SIZE = 8276616480
KONTEXT_GGUF_SHA256 = "2148f87a91a55513448551511021d36632cbd3307b4086306a8c08e22615798e"
FLUX_MODELS = (FLUX_MODEL, KONTEXT_MODEL)


@dataclass(frozen=True)
class FluxSpec:
    label: str
    component: Component
    snapshot_class: str
    gguf_repo: str
    gguf_revision: str
    gguf_filename: str
    gguf_size: int
    gguf_sha256: str
    guidance: float


def flux_spec(model):
    """Keep each transformer's identity/configuration and checksum separate."""
    if model == FLUX_MODEL:
        return FluxSpec(FLUX_LABEL, FLUX_REPO, "FluxPipeline", GGUF_REPO, GGUF_REVISION,
                        GGUF_FILENAME, GGUF_SIZE, GGUF_SHA256, 3.5)
    if model == KONTEXT_MODEL:
        return FluxSpec(KONTEXT_LABEL, KONTEXT_REPO, "FluxKontextPipeline", KONTEXT_GGUF_REPO,
                        KONTEXT_GGUF_REVISION, KONTEXT_GGUF_FILENAME, KONTEXT_GGUF_SIZE,
                        KONTEXT_GGUF_SHA256, 2.5)
    raise UpscaleError(f"Unknown FLUX GGUF model: {model}")

# This is an exact allowlist from the pinned official Diffusers model. Never
# request the original transformer shards or the monolithic FP16 checkpoint.
FLUX_FILES = (
    "model_index.json", "transformer/config.json", "scheduler/scheduler_config.json",
    "text_encoder/config.json", "text_encoder/model.safetensors",
    "text_encoder_2/config.json", "text_encoder_2/model.safetensors.index.json",
    "text_encoder_2/model-00001-of-00002.safetensors",
    "text_encoder_2/model-00002-of-00002.safetensors",
    "tokenizer/merges.txt", "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json", "tokenizer/vocab.json",
    "tokenizer_2/special_tokens_map.json", "tokenizer_2/spiece.model",
    "tokenizer_2/tokenizer.json", "tokenizer_2/tokenizer_config.json",
    "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
)


def validate_flux_config(root, *, model=FLUX_MODEL):
    """Reject custom loaders or a snapshot for the wrong FLUX variant."""
    spec = flux_spec(model)
    index = json.loads((root / "model_index.json").read_text(encoding="utf-8"))
    expected = {
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "CLIPTextModel"],
        "text_encoder_2": ["transformers", "T5EncoderModel"],
        "tokenizer": ["transformers", "CLIPTokenizer"],
        "tokenizer_2": ["transformers", "T5TokenizerFast"],
        "transformer": ["diffusers", "FluxTransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
    }
    if index.get("_class_name") != spec.snapshot_class or any(index.get(k) != v for k, v in expected.items()):
        raise UpscaleError(f"Unexpected {spec.label} pipeline/component configuration.")
    # Kontext's official index declares optional IP-Adapter image components as
    # null. Permit only these known null entries, never a custom implementation.
    if any(isinstance(v, list) and k not in expected and
           not (k in {"image_encoder", "feature_extractor"} and v == [None, None])
           for k, v in index.items()):
        raise UpscaleError("Unapproved FLUX pipeline component.")
    cfg = json.loads((root / "transformer/config.json").read_text(encoding="utf-8"))
    if (cfg.get("_class_name") != "FluxTransformer2DModel" or cfg.get("in_channels") != 64
            or cfg.get("joint_attention_dim") != 4096 or cfg.get("guidance_embeds") is not True):
        raise UpscaleError("Expected the FLUX packed-latent transformer configuration.")


def acquire_gguf(cache_dir, *, offline, status, byte_progress, tqdm_class, cancel, model=FLUX_MODEL):
    """Reuse the exact published file if supplied locally, or fetch its pinned revision."""
    spec = flux_spec(model)
    dl = Downloader(cache_dir, offline=offline)
    local = checkpoint_dir(dl.root) / spec.gguf_filename
    cancel()
    if local.is_symlink():
        raise UpscaleError("The local FLUX GGUF must not be a symlink.")
    if local.exists():
        if not local.is_file():
            raise UpscaleError(f"Expected a regular file: {local}")
        path, source = local, "local-checkpoint"
        status(f"Using local {spec.gguf_filename}")
    else:
        from huggingface_hub import hf_hub_download, try_to_load_from_cache
        kwargs = dict(revision=spec.gguf_revision, cache_dir=str(dl.root / "diffusion-hub"))
        cached = try_to_load_from_cache(spec.gguf_repo, spec.gguf_filename, **kwargs)
        if isinstance(cached, (str, Path)) and Path(cached).is_file():
            path = Path(cached)
            status(f"Using cached {spec.gguf_filename}")
        else:
            status(f"Requesting {spec.gguf_filename} ({spec.gguf_size / 1e9:.2f} GB)" + (" from offline cache" if dl.offline else " from Hugging Face"))
            kwargs["local_files_only"] = dl.offline
            if "tqdm_class" in inspect.signature(hf_hub_download).parameters and not dl.offline:
                kwargs["tqdm_class"] = tqdm_class(byte_progress(f"Downloading {spec.gguf_filename}", rate=True))
            try:
                path = Path(hf_hub_download(spec.gguf_repo, spec.gguf_filename, **kwargs))
            except Exception as exc:
                raise UpscaleError(f"Cannot obtain {spec.gguf_filename}. Check network/cache or place the published file in models/checkpoints.") from exc
        source = "huggingface"
    cancel()
    before = path.stat()
    if before.st_size != spec.gguf_size:
        raise UpscaleError(f"{spec.gguf_filename} has the wrong size. Complete the download or replace the incorrect file.")
    with path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise UpscaleError("Invalid GGUF file header.")
    status(f"Verifying SHA-256 · {spec.gguf_filename}")
    update = byte_progress(f"Hashing {spec.gguf_filename}")
    def progress(done, total):
        cancel()
        update(done, total)
    digest = sha256_file(path, progress=progress)
    after = path.stat()
    if digest != spec.gguf_sha256 or (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise UpscaleError(f"{spec.gguf_filename} does not match the pinned publisher SHA-256 or changed during verification.")
    return path, {"repo_id": spec.gguf_repo, "revision": spec.gguf_revision, "filename": spec.gguf_filename,
                  "source": source, "sha256": digest, "size": before.st_size,
                  "quantization": "Q5_K_S", "content_address_verified": True}, after


def assemble_flux(cls, diffusers, torch, root, path, stamp, dtype, *, status, cancel, model=FLUX_MODEL):
    """Load the quantized transformer explicitly, then assemble local components."""
    status(f"Loading {flux_spec(model).label} transformer (quantized weights in RAM)")
    cancel()
    transformer = diffusers.FluxTransformer2DModel.from_single_file(
        str(path), config=str(root / "transformer"), local_files_only=True,
        quantization_config=diffusers.GGUFQuantizationConfig(compute_dtype=dtype),
        torch_dtype=dtype, low_cpu_mem_usage=True,
    )
    after = path.stat()
    if (stamp.st_size, stamp.st_mtime_ns, stamp.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise UpscaleError("GGUF changed during loading.")
    cancel()
    status(f"Loading {flux_spec(model).label} CLIP, T5, VAE and scheduler from verified local files")
    return cls.from_pretrained(str(root), transformer=transformer, torch_dtype=dtype,
                               local_files_only=True, use_safetensors=True, low_cpu_mem_usage=True)


def configure_flux_memory(pipe, torch, device, offload, status, cancel):
    """Group offload moves quantized tensors without Accelerate's parameter recreation.

    Do not combine group and sequential/model offload hooks. No device map or
    global pipeline .to(cuda) is used on the group path.
    """
    pipe.vae.enable_tiling()
    if offload == "group":
        from diffusers.hooks import apply_group_offloading
        for name in ("transformer", "text_encoder", "text_encoder_2", "vae"):
            cancel()
            status(f"Configuring leaf-level CUDA offload · FLUX {name}")
            apply_group_offloading(getattr(pipe, name), onload_device=torch.device(device),
                                    offload_device=torch.device("cpu"), offload_type="leaf_level",
                                    use_stream=False)
    elif offload == "model":
        status(f"Configuring whole-model CPU offload · {device} (requires substantial VRAM)")
        pipe.enable_model_cpu_offload(gpu_id=int(device.split(":")[1]))
    else:
        status(f"Moving all FLUX components to {device} (requires substantial VRAM)")
        pipe.to(device)
