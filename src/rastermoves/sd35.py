"""Official SD3.5 Medium Diffusers data contract and training primitives.

The gated publisher snapshot is pinned by the existing snapshot manifest code.
Only the full three-encoder recipe is supported; no native/GGUF substitution.
"""
from __future__ import annotations

import json
import re

from .errors import UpscaleError

MODEL = "sd35-medium-diffusers"
REPO = "stabilityai/stable-diffusion-3.5-medium"
OBJECTIVE = "sd35-shifted-logit-normal-flow-v1"
MAX_SEQUENCE_LENGTH = 256
# Official default (non-variant) Diffusers component files. In particular do
# not fetch the original single-file checkpoint, fp16 duplicate variants,
# standalone text encoder bundles, workflows, or executable repository code.
FILES = frozenset({
    "model_index.json", "scheduler/scheduler_config.json",
    "transformer/config.json", "transformer/diffusion_pytorch_model.safetensors",
    "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
    "text_encoder/config.json", "text_encoder/model.safetensors",
    "text_encoder_2/config.json", "text_encoder_2/model.safetensors",
    "text_encoder_3/config.json", "text_encoder_3/model.safetensors.index.json",
    "text_encoder_3/model-00001-of-00002.safetensors", "text_encoder_3/model-00002-of-00002.safetensors",
    "tokenizer/merges.txt", "tokenizer/vocab.json", "tokenizer/tokenizer_config.json",
    "tokenizer/special_tokens_map.json", "tokenizer_2/merges.txt", "tokenizer_2/vocab.json",
    "tokenizer_2/tokenizer_config.json", "tokenizer_2/special_tokens_map.json",
    "tokenizer_3/tokenizer.json", "tokenizer_3/spiece.model", "tokenizer_3/tokenizer_config.json",
    "tokenizer_3/special_tokens_map.json",
})
INDEX = {
    "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    "transformer": ["diffusers", "SD3Transformer2DModel"],
    "vae": ["diffusers", "AutoencoderKL"],
    "text_encoder": ["transformers", "CLIPTextModelWithProjection"],
    "text_encoder_2": ["transformers", "CLIPTextModelWithProjection"],
    "text_encoder_3": ["transformers", "T5EncoderModel"],
    "tokenizer": ["transformers", "CLIPTokenizer"],
    "tokenizer_2": ["transformers", "CLIPTokenizer"],
    "tokenizer_3": ["transformers", "T5TokenizerFast"],
}
_TARGET = re.compile(r"transformer_blocks\.\d+\.(?:attn\.(?:to_[qkv]|to_out\.0|add_[qkv]_proj|to_add_out)|attn2\.(?:to_[qkv]|to_out\.0))")


def is_target(name):
    return bool(_TARGET.fullmatch(name))


def validate_index(index):
    if (index.get("_class_name") != "StableDiffusion3Pipeline"
            or any(index.get(k) != v for k, v in INDEX.items())
            or any(k not in INDEX and not k.startswith("_") and not (
                k in {"image_encoder", "feature_extractor"} and v == [None, None])
                for k, v in index.items())):
        raise UpscaleError("Unexpected SD3.5 Medium pipeline or conditioning components.")


def validate_config(root):
    cfg = json.loads((root / "transformer/config.json").read_text(encoding="utf-8"))
    expected = {"_class_name": "SD3Transformer2DModel", "in_channels": 16, "out_channels": 16,
                "patch_size": 2, "joint_attention_dim": 4096, "pooled_projection_dim": 2048,
                "num_layers": 24, "num_attention_heads": 24, "attention_head_dim": 64,
                "qk_norm": "rms_norm", "dual_attention_layers": list(range(13))}
    if any(cfg.get(k) != v for k, v in expected.items()):
        raise UpscaleError("Unexpected SD3.5 Medium transformer configuration.")
    # Reject arbitrary shard paths in the index even when using a local cache.
    index = json.loads((root / "text_encoder_3/model.safetensors.index.json").read_text(encoding="utf-8"))
    mapping = index.get("weight_map")
    if not isinstance(mapping, dict) or not mapping or set(mapping.values()) != {
            "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}:
        raise UpscaleError("Unexpected SD3.5 T5 shard inventory.")


def schedule_grid(scheduler, torch):
    """Use the scheduler's original *training* grid, not a shifted inference grid."""
    config = scheduler.config
    if (type(scheduler).__name__ != "FlowMatchEulerDiscreteScheduler"
            or config.num_train_timesteps != 1000
            or getattr(config, "use_dynamic_shifting", False)
            or getattr(config, "invert_sigmas", False)
            or getattr(config, "stochastic_sampling", False)):
        raise UpscaleError("SD3.5 training requires the static FlowMatch Euler training schedule.")
    t = scheduler.timesteps.detach().float().cpu()
    s = scheduler.sigmas.detach().float().cpu()
    if (t.shape != (1000,) or s.shape != (1000,) or not torch.isfinite(t).all().item()
            or not torch.isfinite(s).all().item() or not (s[:-1] > s[1:]).all().item()
            or not (s > 0).all().item() or not (s <= 1).all().item()
            or not torch.allclose(t, 1000 * s, rtol=1e-5, atol=1e-4)):
        raise UpscaleError("Invalid SD3.5 flow-matching training grid.")
    return torch.stack((t, s), dim=1)


def draw_time(grid, generator, torch, device, batch):
    # SD3 logit-normal timestep density; sample the publisher's shifted grid.
    indices = (torch.randn((batch,), generator=generator, device=device, dtype=torch.float32)
               .sigmoid() * len(grid)).long().clamp(0, len(grid) - 1)
    return grid[indices].unbind(dim=1)


def encode_samples(pipe, items, options, torch, device, dtype, progress, cancel, trigger, *, sample_seeds=None):
    """Stage three frozen caption encoders on CPU and VAE on CUDA separately."""
    import numpy as np
    from PIL import Image, ImageOps
    from .pipeline import _prepare
    from . import training_cache

    for encoder in (pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3):
        encoder.requires_grad_(False).eval().to(device="cpu", dtype=dtype)
    text = []
    with torch.no_grad():
        for i, sample in enumerate(items, 1):
            cancel()
            caption = sample.caption
            if trigger and trigger.casefold() not in caption.casefold():
                caption = f"{trigger}, {caption}"
            progress(100 * (i - 1) / len(items), f"Encoding SD3.5 caption {i}/{len(items)} · CLIP + CLIP + T5 on CPU")
            with training_cache.sample_rng(torch, "cpu", sample_seeds, sample, phase="caption"):
                embeds, _, pooled, _ = pipe.encode_prompt(prompt=caption, prompt_2=None, prompt_3=None,
                    device=torch.device("cpu"), num_images_per_prompt=1, do_classifier_free_guidance=False,
                    max_sequence_length=MAX_SEQUENCE_LENGTH)
            if (embeds.ndim != 3 or embeds.shape[0] != 1 or embeds.shape[-1] != 4096
                    or tuple(pooled.shape) != (1, 2048) or not torch.isfinite(embeds).all().item()
                    or not torch.isfinite(pooled).all().item()):
                raise UpscaleError("Unexpected SD3.5 caption conditioning.")
            text.append((embeds.detach().to(device="cpu", dtype=dtype), pooled.detach().to(device="cpu", dtype=dtype)))
    # The pipeline is training-only; no further prompt encoding is required.
    pipe.text_encoder = pipe.text_encoder_2 = pipe.text_encoder_3 = None
    del encoder
    vae = pipe.vae.requires_grad_(False).eval().to(device, dtype=torch.float32)
    if callable(getattr(vae, "enable_tiling", None)):
        vae.enable_tiling()
    result = []
    try:
        with torch.no_grad():
            for i, (sample, (embeds, pooled)) in enumerate(zip(items, text), 1):
                cancel()
                progress(100 * (i - 1) / len(items), f"Encoding SD3.5 image latent {i}/{len(items)}")
                with training_cache.sample_rng(torch, device, sample_seeds, sample) as generator:
                    with Image.open(sample.path) as opened:
                        color, _, _ = _prepare(opened)
                    crop = ImageOps.fit(color.convert("RGB"), (options.resolution, options.resolution), Image.Resampling.LANCZOS)
                    pixels = torch.from_numpy(np.asarray(crop, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None].to(device)
                    latent = vae.encode(pixels).latent_dist.sample(generator=generator)
                    clean = (latent - vae.config.shift_factor) * vae.config.scaling_factor
                    if clean.ndim != 4 or clean.shape[:2] != (1, 16) or not torch.isfinite(clean).all().item():
                        raise UpscaleError("Unexpected or non-finite SD3.5 VAE latent.")
                    result.append((clean.detach().to(device="cpu", dtype=dtype), embeds, pooled))
    finally:
        vae.to("cpu")
        torch.cuda.empty_cache()
    return result


def predict(transformer, noisy, timestep, embeds, pooled):
    return transformer(hidden_states=noisy, encoder_hidden_states=embeds,
                       pooled_projections=pooled, timestep=timestep, return_dict=False)[0]
