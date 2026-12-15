"""Pinned FLUX.1-dev Q5_K_S transformer and native Diffusers assembly.

No full-precision transformer or remote Python is loaded. The other components
are fetched through the existing verified diffusion snapshot downloader.
"""
from __future__ import annotations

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


def validate_flux_config(root):
    """Reject custom pipeline/component loaders and non-dev transformer configs."""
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
    if index.get("_class_name") != "FluxPipeline" or any(index.get(k) != v for k, v in expected.items()):
        raise UpscaleError("Unexpected FLUX.1-dev pipeline/component configuration.")
    if any(isinstance(v, list) and k not in expected for k, v in index.items()):
        raise UpscaleError("Unapproved FLUX pipeline component.")
    cfg = json.loads((root / "transformer/config.json").read_text(encoding="utf-8"))
    if (cfg.get("_class_name") != "FluxTransformer2DModel" or cfg.get("in_channels") != 64
            or cfg.get("joint_attention_dim") != 4096 or cfg.get("guidance_embeds") is not True):
        raise UpscaleError("Expected the FLUX.1-dev packed-latent transformer configuration.")


def acquire_gguf(cache_dir, *, offline, status, byte_progress, tqdm_class, cancel):
    """Reuse the exact published file if supplied locally, or fetch its pinned revision."""
    dl = Downloader(cache_dir, offline=offline)
    local = checkpoint_dir(dl.root) / GGUF_FILENAME
    cancel()
    if local.is_symlink():
        raise UpscaleError("The local FLUX GGUF must not be a symlink.")
    if local.exists():
        if not local.is_file():
            raise UpscaleError(f"Expected a regular file: {local}")
        path, source = local, "local-checkpoint"
        status(f"Using local {GGUF_FILENAME}")
    else:
        from huggingface_hub import hf_hub_download, try_to_load_from_cache
        kwargs = dict(revision=GGUF_REVISION, cache_dir=str(dl.root / "diffusion-hub"))
        cached = try_to_load_from_cache(GGUF_REPO, GGUF_FILENAME, **kwargs)
        if isinstance(cached, (str, Path)) and Path(cached).is_file():
            path = Path(cached)
            status(f"Using cached {GGUF_FILENAME}")
        else:
            status(f"Requesting {GGUF_FILENAME} (8.29 GB)" + (" from offline cache" if dl.offline else " from Hugging Face"))
            kwargs["local_files_only"] = dl.offline
            if "tqdm_class" in inspect.signature(hf_hub_download).parameters and not dl.offline:
                kwargs["tqdm_class"] = tqdm_class(byte_progress(f"Downloading {GGUF_FILENAME}", rate=True))
            try:
                path = Path(hf_hub_download(GGUF_REPO, GGUF_FILENAME, **kwargs))
            except Exception as exc:
                raise UpscaleError(f"Cannot obtain {GGUF_FILENAME}. Check network/cache or place the published file in models/checkpoints.") from exc
        source = "huggingface"
    cancel()
    before = path.stat()
    if before.st_size != GGUF_SIZE:
        raise UpscaleError(f"{GGUF_FILENAME} has the wrong size. Complete the download or replace the incorrect file.")
    with path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise UpscaleError("Invalid GGUF file header.")
    status(f"Verifying SHA-256 · {GGUF_FILENAME}")
    update = byte_progress(f"Hashing {GGUF_FILENAME}")
    def progress(done, total):
        cancel()
        update(done, total)
    digest = sha256_file(path, progress=progress)
    after = path.stat()
    if digest != GGUF_SHA256 or (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise UpscaleError(f"{GGUF_FILENAME} does not match the pinned publisher SHA-256 or changed during verification.")
    return path, {"repo_id": GGUF_REPO, "revision": GGUF_REVISION, "filename": GGUF_FILENAME,
                  "source": source, "sha256": digest, "size": before.st_size,
                  "quantization": "Q5_K_S", "content_address_verified": True}, after


def assemble_flux(cls, diffusers, torch, root, path, stamp, dtype, *, status, cancel):
    """Load the quantized transformer explicitly, then assemble local components."""
    status("Loading FLUX.1-dev Q5_K_S GGUF transformer (quantized weights in RAM)")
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
    status("Loading FLUX CLIP, T5, VAE and scheduler from verified local files")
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
