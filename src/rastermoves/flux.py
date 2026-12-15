"""Pinned FLUX.1 and FLUX.2 Klein Q5_K_S transformers and native Diffusers assembly.

No full-precision transformer or remote Python is loaded. The other components
are fetched through the existing verified diffusion snapshot downloader.
"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
import json
import re
from pathlib import Path

from filelock import FileLock

from .checkpoints import checkpoint_dir
from .downloads import Downloader, sha256_file
from .errors import UpscaleError
from .network import atomic_json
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
SCHNELL_MODEL = "flux1-schnell-q5-k-s"
SCHNELL_REPO = Component("base", "black-forest-labs/FLUX.1-schnell",
                         "169573f54945f633efbe126a40a5676b4228363c", "apache-2.0")
KLEIN_4B = "flux2-klein-4b-q5-k-s"
KLEIN_9B = "flux2-klein-9b-q5-k-s"
KLEIN_BASE_4B = "flux2-klein-base-4b-q5-k-s"
KLEIN_BASE_9B = "flux2-klein-base-9b-q5-k-s"
KLEIN_KV = "flux2-klein-9b-kv-q5-k-s"
KLEIN_MODELS = (KLEIN_4B, KLEIN_9B, KLEIN_BASE_4B, KLEIN_BASE_9B, KLEIN_KV)
FLUX_MODELS = (FLUX_MODEL, KONTEXT_MODEL, SCHNELL_MODEL, *KLEIN_MODELS)
REFERENCE_MODELS = (KONTEXT_MODEL, *KLEIN_MODELS)
FIXED_GUIDANCE_MODELS = (SCHNELL_MODEL, KLEIN_4B, KLEIN_9B, KLEIN_KV)
# Klein's Base pipeline accepts negative embeddings, not negative_prompt text.
# Do not silently ignore an unsupported negative prompt in any of these routes.
NO_NEGATIVE_PROMPT = (SCHNELL_MODEL, *KLEIN_MODELS)


@dataclass(frozen=True)
class FluxSpec:
    label: str
    component: Component | None
    snapshot_class: str
    gguf_repo: str
    gguf_revision: str
    gguf_filename: str
    gguf_size: int | None
    gguf_sha256: str
    guidance: float
    steps: int = 30
    # A missing official commit is resolved exactly once in the project cache.
    official_repo: str | None = None
    official_license: str | None = None


def flux_spec(model):
    """Keep each transformer's identity/configuration and checksum separate."""
    if model == FLUX_MODEL:
        return FluxSpec(FLUX_LABEL, FLUX_REPO, "FluxPipeline", GGUF_REPO, GGUF_REVISION,
                        GGUF_FILENAME, GGUF_SIZE, GGUF_SHA256, 3.5)
    if model == KONTEXT_MODEL:
        return FluxSpec(KONTEXT_LABEL, KONTEXT_REPO, "FluxKontextPipeline", KONTEXT_GGUF_REPO,
                        KONTEXT_GGUF_REVISION, KONTEXT_GGUF_FILENAME, KONTEXT_GGUF_SIZE,
                        KONTEXT_GGUF_SHA256, 2.5)
    if model == SCHNELL_MODEL:
        return FluxSpec("FLUX.1 Schnell · GGUF Q5_K_S", SCHNELL_REPO, "FluxPipeline",
                        "city96/FLUX.1-schnell-gguf", "264dcdd64f102be1e844a8ed7336ce375454f692",
                        "flux1-schnell-Q5_K_S.gguf", 8263222304,
                        "19f63562d9a20d2123288dddd9abb3d5560554e5694ded951aaf6bfafe46b5df", 0.0, 4)
    if model in KLEIN_MODELS:
        return _klein_spec(model)
    raise UpscaleError(f"Unknown FLUX GGUF model: {model}")


def _klein_spec(model):
    # Verified publisher file hashes, not approximate size-based identification.
    # The two short immutable revision prefixes are expanded by the Hub before
    # downloading. The SHA-256 check remains mandatory even for a local file.
    rows = {
        KLEIN_4B: ("4B", "e7b7dc27f91deacad38e78976d1f2b499d76a294",
                   "a09d5bb51ac4000ccd9643d10e9db3ed14200508", None,
                   "8fe0746f3e92d80688ef8560f04196994b82464db0981992f40706f94c9b52c0"),
        KLEIN_9B: ("9B", "92196c8e11f7b6cf2b7493e037d8c5345c559216",
                   "6db9b2d", 6938220832,
                   "a3daca460b6f537a3e74d2db277396a5edbf1c6656fd007e1884fccc00a3a79f"),
        KLEIN_BASE_4B: ("base-4B", "a3b4f4849157f664bdbc776fd7453c2783562f4d",
                        "2ea5cccd7d42769c39a848d55a6ebe5987b97354", None,
                        "9c7f454c3242ee1839e2fb08585f6751e9e45f8c2020c782b5023d52396398ee"),
        KLEIN_BASE_9B: ("base-9B", "8e4154e4c94c6eb08644d0761d404e1c28d325c2",
                        "62ede6c", 6938089760,
                        "dd6eab2a22bf9924b4df18f2b371b5b699ba186f459ab095b3c4dd3db9a520f0"),
        KLEIN_KV: ("9b-kv", None, "2a84cc5bb05eb61830780e785a061a4594c80498", 6706747680,
                   "dac57cb21492445301ab557ea7645810fa538ed40429dd059ac94af61cf1a17e"),
    }
    variant, official_revision, revision, size, digest = rows[model]
    base = model in (KLEIN_BASE_4B, KLEIN_BASE_9B)
    license = "apache-2.0" if variant.endswith("4B") else "flux-non-commercial-license"
    repo = "black-forest-labs/FLUX.2-klein-" + variant
    component = Component("base", repo, official_revision, license) if official_revision else None
    if model == KLEIN_KV:
        gguf_repo = "QuantStack/FLUX.2-Klein-9B-KV-GGUF"
        filename = "Flux-2-Klein-9B-KV-Q5_K_S.gguf"
        pipeline = "Flux2KleinKVPipeline"
        label = "9B KV"
    else:
        gguf_repo = "unsloth/FLUX.2-klein-" + variant + "-GGUF"
        filename = "flux-2-klein-" + variant.lower() + "-Q5_K_S.gguf"
        pipeline = "Flux2KleinPipeline"
        label = variant.replace("base-", "Base ")
    return FluxSpec(f"FLUX.2 Klein {label} · GGUF Q5_K_S", component, pipeline,
                    gguf_repo, revision, filename, size, digest,
                    4.0 if base else 1.0, 50 if base else 4, repo, license)


def resolve_flux_component(model, cache_dir=None, *, offline=False, status=lambda _message: None):
    """Keep the unverified KV official revision out of the hard-coded catalogue.

    Resolve the official repository once and persist its immutable revision.
    All subsequent downloads and offline reuses are tied to that exact commit.
    """
    spec = flux_spec(model)
    if spec.component is not None:
        return spec.component
    dl = Downloader(cache_dir, offline=offline)
    pin = dl.root / "diffusion-hub" / "rastermoves-pins" / f"{model}.json"
    pin.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(pin) + ".lock", timeout=60):
        if pin.exists():
            data = json.loads(pin.read_text(encoding="utf-8"))
            if data.get("repo_id") != spec.official_repo:
                raise UpscaleError("The cached Klein repository pin does not match the selected model.")
            revision = data.get("revision")
        else:
            if dl.offline:
                raise UpscaleError("The Klein KV official repository has not yet been pinned. Run once online first.")
            from huggingface_hub import HfApi
            status(f"Resolving immutable official revision · {spec.official_repo}")
            try:
                revision = HfApi().model_info(spec.official_repo, revision="main", timeout=30).sha
            except Exception as exc:
                raise UpscaleError("Cannot pin the official Klein KV repository. Check Hugging Face access and HF_TOKEN.") from exc
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise UpscaleError("Invalid official Klein repository revision.")
        component = Component("base", spec.official_repo, revision, spec.official_license)
        if not pin.exists():
            atomic_json(pin, {"repo_id": component.repo_id, "revision": component.revision})
        return component


def flux_files(model):
    if model not in KLEIN_MODELS:
        return list(FLUX_FILES)
    shards = 2 if model in (KLEIN_4B, KLEIN_BASE_4B) else 4
    return ["model_index.json", "transformer/config.json", "scheduler/scheduler_config.json",
            "text_encoder/config.json", "text_encoder/generation_config.json",
            "text_encoder/model.safetensors.index.json",
            *(f"text_encoder/model-{i:05d}-of-{shards:05d}.safetensors" for i in range(1, shards + 1)),
            "tokenizer/added_tokens.json", "tokenizer/chat_template.jinja", "tokenizer/merges.txt",
            "tokenizer/special_tokens_map.json", "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json", "tokenizer/vocab.json",
            "vae/config.json", "vae/diffusion_pytorch_model.safetensors"]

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
    if model in KLEIN_MODELS:
        expected = {
            "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
            "text_encoder": ["transformers", "Qwen3ForCausalLM"],
            "tokenizer": ["transformers", "Qwen2TokenizerFast"],
            "transformer": ["diffusers", "Flux2Transformer2DModel"],
            "vae": ["diffusers", "AutoencoderKLFlux2"],
        }
        # KV's repository may advertise the generic Klein class; use the explicit
        # KV class regardless. Distillation and architecture must match the variant.
        classes = {spec.snapshot_class, "Flux2KleinPipeline"} if model == KLEIN_KV else {spec.snapshot_class}
        if index.get("_class_name") not in classes or any(index.get(k) != v for k, v in expected.items()):
            raise UpscaleError(f"Unexpected {spec.label} pipeline/component configuration.")
        if any(isinstance(v, list) and k not in expected for k, v in index.items()):
            raise UpscaleError("Unapproved Klein pipeline component.")
        distilled = model not in (KLEIN_BASE_4B, KLEIN_BASE_9B)
        if index.get("is_distilled", model == KLEIN_KV) is not distilled:
            raise UpscaleError("Klein distilled/base configuration mismatch.")
        cfg = json.loads((root / "transformer/config.json").read_text(encoding="utf-8"))
        small = model in (KLEIN_4B, KLEIN_BASE_4B)
        if (cfg.get("_class_name") != "Flux2Transformer2DModel" or cfg.get("in_channels") != 128
                or cfg.get("joint_attention_dim") != (7680 if small else 12288)
                or cfg.get("num_layers") != (5 if small else 8)
                or cfg.get("num_single_layers") != (20 if small else 24)
                or cfg.get("guidance_embeds") is not False):
            raise UpscaleError("Klein transformer configuration does not match the selected size.")
        return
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
            or cfg.get("joint_attention_dim") != 4096
            or cfg.get("guidance_embeds") is not (model != SCHNELL_MODEL)):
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
            size_label = f" ({spec.gguf_size / 1e9:.2f} GB)" if spec.gguf_size else ""
            status(f"Requesting {spec.gguf_filename}{size_label}" + (" from offline cache" if dl.offline else " from Hugging Face"))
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
    if spec.gguf_size is not None and before.st_size != spec.gguf_size:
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
    transformer_cls = diffusers.Flux2Transformer2DModel if model in KLEIN_MODELS else diffusers.FluxTransformer2DModel
    transformer = transformer_cls.from_single_file(
        str(path), config=str(root / "transformer"), local_files_only=True,
        quantization_config=diffusers.GGUFQuantizationConfig(compute_dtype=dtype),
        torch_dtype=dtype, low_cpu_mem_usage=True,
    )
    after = path.stat()
    if (stamp.st_size, stamp.st_mtime_ns, stamp.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise UpscaleError("GGUF changed during loading.")
    cancel()
    if model in KLEIN_MODELS:
        if any(p.is_meta for p in transformer.parameters()):
            raise UpscaleError("The Klein GGUF did not initialize every transformer parameter.")
        status(f"Loading {flux_spec(model).label} Qwen3 text encoder, VAE and scheduler from verified local files")
        return cls.from_pretrained(str(root), transformer=transformer, torch_dtype=dtype,
                                   local_files_only=True, use_safetensors=True, low_cpu_mem_usage=True,
                                   is_distilled=model not in (KLEIN_BASE_4B, KLEIN_BASE_9B))
    status(f"Loading {flux_spec(model).label} CLIP, T5, VAE and scheduler from verified local files")
    return cls.from_pretrained(str(root), transformer=transformer, torch_dtype=dtype,
                               local_files_only=True, use_safetensors=True, low_cpu_mem_usage=True)


def configure_flux_memory(pipe, torch, device, offload, status, cancel):
    """Group offload moves quantized tensors without Accelerate's parameter recreation.

    Do not combine group and sequential/model offload hooks. No device map or
    global pipeline .to(cuda) is used on the group path.
    """
    if callable(getattr(pipe.vae, "enable_tiling", None)):
        pipe.vae.enable_tiling()
    if offload == "group":
        from diffusers.hooks import apply_group_offloading
        for name in ("transformer", "text_encoder", "text_encoder_2", "vae"):
            module = getattr(pipe, name, None)
            if module is None:  # Klein has one Qwen encoder, not CLIP + T5.
                continue
            cancel()
            status(f"Configuring leaf-level CUDA offload · FLUX {name}")
            apply_group_offloading(module, onload_device=torch.device(device),
                                    offload_device=torch.device("cpu"), offload_type="leaf_level",
                                    use_stream=False)
    elif offload == "model":
        status(f"Configuring whole-model CPU offload · {device} (requires substantial VRAM)")
        pipe.enable_model_cpu_offload(gpu_id=int(device.split(":")[1]))
    else:
        status(f"Moving all FLUX components to {device} (requires substantial VRAM)")
        pipe.to(device)
