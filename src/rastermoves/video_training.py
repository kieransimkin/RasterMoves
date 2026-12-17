"""Captioned appearance and short-clip LoRA training for pinned video recipes.

No pretrained parameters are optimized or merged. Use the same dataset/run
records as image training. A single still is one frame, not fabricated motion.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import random
from rastermoves.temporary import TemporaryDirectory

from PIL import Image, ImageOps

from .errors import UpscaleError
from . import training_checkpoint, training_cache
from . import linear_lora, training_memory
from .video_generation import VIDEO_MODELS, LIGHTNING, TRAINABLE_VIDEO_MODELS

FORMAT = "rastermoves-video-lora-v1"
WAN = "wan21-1.3b"
LTX = "ltx-2b-095"
PROJECTIONS = (".attn1.to_q", ".attn1.to_k", ".attn1.to_v", ".attn1.to_out.0",
               ".attn2.to_q", ".attn2.to_k", ".attn2.to_v", ".attn2.to_out.0")


def video_identity(model, cache_dir=None, *, offline=True, cancel=lambda: None):
    """Resolve only manifests, never download model weights during selection."""
    from .downloads import Downloader
    from .special_diffusion import _manifest
    from .video_generation import _motion_manifest
    dl = Downloader(cache_dir, offline=offline)
    cancel()
    if model == LIGHTNING:
        from .diffusion import DiffusionOptions, model_component
        base = model_component(DiffusionOptions(model="sd15", mode="generate"))
        motion = _motion_manifest(dl.root, dl.offline, cancel)
        return {"family": model, "mode": "generate", "repo_id": base.repo_id,
                "revision": base.revision, "motion_repo": motion["repo"],
                "motion_revision": motion["revision"], "motion_sha256": motion["sha256"]}
    if model not in (WAN, LTX):
        raise UpscaleError(f"Unknown video training recipe: {model}")
    record = _manifest(VIDEO_MODELS[model], dl.root, dl.offline)
    return {"family": model, "mode": "generate", "repo_id": record["repo"],
            "revision": record["revision"]}


def component_name(model):
    return "unet" if model == LIGHTNING else "transformer"


def is_target(model, name):
    if not name.endswith(PROJECTIONS):
        return False
    if model == WAN:
        return name.startswith("blocks.")
    if model == LTX:
        return name.startswith("transformer_blocks.")
    # Freeze the distilled temporal motion modules. Learn spatial appearance.
    return (model == LIGHTNING and name.startswith(("down_blocks.", "mid_block.", "up_blocks."))
            and ".attentions." in name and ".motion_modules." not in name)


def inspect_video_header(reader, metadata):
    model = metadata.get("rastermoves.video_model")
    if metadata.get("rastermoves.format") != FORMAT or model not in TRAINABLE_VIDEO_MODELS:
        raise UpscaleError("Unknown RasterMoves video adapter format or model.")
    try:
        identity = json.loads(metadata["rastermoves.video_identity"])
        if not isinstance(identity, dict) or identity.get("family") != model or identity.get("mode") != "generate":
            raise ValueError("wrong target")
    except (KeyError, ValueError, TypeError) as exc:
        raise UpscaleError("Missing or invalid video adapter base identity.") from exc
    prefix = component_name(model) + "."
    keys = set(reader.keys())
    used = set()
    names = []
    for key in sorted(keys):
        if not key.startswith(prefix) or not key.endswith(".lora_A.weight"):
            continue
        stem = key.removesuffix(".lora_A.weight")
        name = stem.removeprefix(prefix)
        partner = stem + ".lora_B.weight"
        if not is_target(model, name) or partner not in keys:
            raise UpscaleError("Invalid video LoRA target or incomplete matrix pair.")
        a, b = reader.get_slice(key).get_shape(), reader.get_slice(partner).get_shape()
        if len(a) != 2 or len(b) != 2 or not 1 <= a[0] <= 128 or a[0] != b[1] or min(a[1], b[0]) < 1:
            raise UpscaleError("Invalid video LoRA tensor shape.")
        used.update((key, partner))
        names.append(name)
    if not names or used != keys:
        raise UpscaleError("Missing or unexpected video LoRA tensors.")
    return model, names


def install_trainable(root, model, rank, torch):
    return linear_lora.install_trainable(root, rank, torch, is_target=lambda name: is_target(model, name))


def export_adapters(wrappers, model):
    return linear_lora.export_adapters(wrappers, component_name(model))


def apply_adapter(root, model, tensors, names, weight, wrappers, torch, dtype):
    return linear_lora.apply_adapter(root, tensors, names, weight, wrappers, torch, dtype,
        component=component_name(model), is_target=lambda name: is_target(model, name))


def load_video_adapters(pipe, model, selections, cache_dir, *, torch, dtype, cancel, progress=None):
    from safetensors import safe_open
    from safetensors.torch import load_file
    from .downloads import sha256_file
    from .training import resolve_trained_adapter, _adapter_record
    identity = video_identity(model, cache_dir, offline=True, cancel=cancel)
    wrappers, records = {}, []
    for selection in selections:
        cancel()
        path = resolve_trained_adapter(selection.name, cache_dir, family=model, mode="generate", verify_target=True)
        _, _, manifest = _adapter_record(selection.name, cache_dir)
        before = path.stat()
        digest = sha256_file(path, progress=lambda *_: cancel())
        if digest != manifest.get("adapter_sha256"):
            raise UpscaleError("Video adapter checksum changed; retrain the dataset.")
        with safe_open(str(path), framework="pt", device="cpu") as reader:
            metadata = reader.metadata() or {}
            family, names = inspect_video_header(reader, metadata)
            if family != model or json.loads(metadata["rastermoves.video_identity"]) != identity:
                raise UpscaleError("Video adapter is for a different pinned base.")
        if progress:
            progress(None, f"Loading video adapter {selection.name} · weight {selection.weight:g}")
        tensors = load_file(str(path), device="cpu")
        after = path.stat()
        if path.is_symlink() or (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise UpscaleError("Video adapter changed during loading.")
        apply_adapter(getattr(pipe, component_name(model)), model, tensors, names, selection.weight, wrappers, torch, dtype)
        records.append({"name": selection.name, "weight": selection.weight, "sha256": digest, "target": identity,
                        "trigger_words": json.loads(metadata.get("rastermoves.trigger_words", "[]"))})
    return records


def _read_sample(sample, resolution, frames, fps, cancel):
    """Return RGB frames at the recipe's cadence. Still images stay single-frame."""
    from .training import VIDEO_SUFFIXES
    from .pipeline import _prepare
    def resize(image):
        color, _, _ = _prepare(image)
        return ImageOps.fit(color.convert("RGB"), (resolution, resolution), Image.Resampling.LANCZOS)
    if sample.path.suffix.lower() not in VIDEO_SUFFIXES:
        with Image.open(sample.path) as opened:
            return [resize(opened)]
    from .video import _av, _video_stream
    selected = []
    with _av().open(str(sample.path)) as container:
        stream = _video_stream(container)
        start = previous = None
        for frame in container.decode(stream):
            cancel()
            if frame.pts is None or frame.time_base is None or frame.rotation or frame.interlaced_frame:
                raise UpscaleError(f"Normalize timestamps, rotation and interlacing before importing {sample.path.name}.")
            t = float(frame.pts * frame.time_base)
            if previous is not None and t <= previous:
                raise UpscaleError(f"Video timestamps must be increasing: {sample.path.name}")
            previous = t
            if start is None:
                start = t
            # Select the first frame at/after each sample time; do not repeat
            # frames to fabricate motion. Low-FPS inputs may not cover enough.
            if t - start + 1e-7 >= len(selected) / fps:
                selected.append(resize(frame.to_image()))
                if len(selected) == frames:
                    return selected
    raise UpscaleError(f"{sample.path.name} is too short for {frames} sampled frames at {fps} fps. Reduce clip frames or use a longer clip.")


def _encode_dataset(pipe, items, options, torch, device, dtype, generator, progress, cancel, trigger, *, sample_seeds=None):
    import numpy as np
    from diffusers.hooks import apply_group_offloading
    model = options.model
    text = pipe.text_encoder.requires_grad_(False).eval()
    # The 4.7B/XXL encoder does not fit on 8 GB. Its inference-only leaf hooks
    # never touch the trainable denoiser. Cached tensors are ordinary no-grad
    # tensors, not inference-mode tensors that autograd cannot save.
    if model == LIGHTNING:
        text.to(device)
    else:
        apply_group_offloading(text, onload_device=torch.device(device), offload_device=torch.device("cpu"),
                               offload_type="leaf_level", use_stream=False)
    conditions = []
    with torch.no_grad():
        for i, sample in enumerate(items):
            cancel()
            progress(100 * i / len(items), f"Encoding video caption {i + 1}/{len(items)}")
            with training_cache.sample_rng(torch, device, sample_seeds, sample, phase="caption"):
                caption = sample.caption
                if trigger and trigger.casefold() not in caption.casefold():
                    caption = f"{trigger}, {caption}"
                if model == LIGHTNING:
                    out = pipe.encode_prompt(caption, device=device, num_images_per_prompt=1, do_classifier_free_guidance=False)
                else:
                    out = pipe.encode_prompt(caption, device=device, num_videos_per_prompt=1,
                                             do_classifier_free_guidance=False, max_sequence_length=128, dtype=dtype)
                conditions.append((out[0].detach().cpu(), out[1].detach().cpu() if model == LTX else None))
    if model == LIGHTNING:
        text.to("cpu")
    pipe.text_encoder = None
    del text
    gc.collect()
    torch.cuda.empty_cache()
    vae = pipe.vae.requires_grad_(False).eval().to(device)
    result = []
    with torch.no_grad():
        for i, (sample, (embed, mask)) in enumerate(zip(items, conditions)):
            cancel()
            progress(100 * i / len(items), f"Encoding video latents {i + 1}/{len(items)}")
            with training_cache.sample_rng(torch, device, sample_seeds, sample, generator) as sample_generator:
                frames = _read_sample(sample, options.resolution, options.video_frames, VIDEO_MODELS[model].fps, cancel)
                pixels = torch.from_numpy(np.stack([np.asarray(frame, dtype=np.float32) / 127.5 - 1 for frame in frames]))
                # [F,C,H,W] for SD VAE; [B,C,F,H,W] for video VAEs.
                pixels = pixels.permute(0, 3, 1, 2).contiguous().to(device=device, dtype=vae.dtype)
                if model == LIGHTNING:
                    encoded = [vae.encode(pixels[j:j + 1]).latent_dist.sample(generator=sample_generator) for j in range(len(frames))]
                    latent = torch.cat(encoded).permute(1, 0, 2, 3).unsqueeze(0) * vae.config.scaling_factor
                else:
                    latent = vae.encode(pixels.permute(1, 0, 2, 3).unsqueeze(0)).latent_dist.sample(generator=sample_generator)
                    if model == WAN:
                        mean = torch.tensor(vae.config.latents_mean, device=device, dtype=latent.dtype).view(1, -1, 1, 1, 1)
                        std = torch.tensor(vae.config.latents_std, device=device, dtype=latent.dtype).view(1, -1, 1, 1, 1)
                        latent = (latent - mean) / std
                    else:
                        latent = pipe._normalize_latents(latent, vae.latents_mean, vae.latents_std, vae.config.scaling_factor)
                shape = tuple(latent.shape[-3:])
                if model == LTX:
                    config = pipe.transformer.config
                    latent = pipe._pack_latents(latent, config.patch_size, config.patch_size_t)
                if not torch.isfinite(latent).all():
                    raise UpscaleError(f"Non-finite video latents: {sample.path.name}")
                result.append((latent.to(dtype).cpu(), embed, mask, shape))
    vae.to("cpu")
    pipe.vae = None
    del vae
    gc.collect()
    torch.cuda.empty_cache()
    return result


def flow_pair(clean, noise, sigma):
    """Rectified-flow target. Sigma is per sample in [0,1]."""
    sigma = sigma.reshape((clean.shape[0],) + (1,) * (clean.ndim - 1))
    return (1 - sigma) * clean + sigma * noise, noise - clean


def optimize_video(denoiser, data, parameters, options, torch, device, dtype, generator, progress, cancel,
                   *, scheduler=None, rope=None):
    from . import training_batch, training_schedule
    batch_size = training_batch.size(options)
    optimizer = torch.optim.AdamW(parameters, lr=options.learning_rate, weight_decay=0.01)
    rng = random.Random(options.seed)
    order = list(range(len(data)))
    resume = training_checkpoint.begin(denoiser, optimizer, parameters, options, rng, order, generator,
        torch, device, dtype, "video-v1", progress)
    for step in range(resume.step, options.steps):
        optimizer.zero_grad(set_to_none=True)
        batch_loss = 0.0
        for sample in training_batch.samples(data, order, rng, step, batch_size, cancel):
            clean, embed, mask, shape = sample
            clean, embed = clean.to(device, dtype), embed.to(device, dtype)
            noise = torch.randn(clean.shape, device=device, dtype=dtype, generator=generator)
            if options.model == LIGHTNING:
                t = torch.randint(0, scheduler.config.num_train_timesteps, (clean.shape[0],), device=device, generator=generator)
                noisy = scheduler.add_noise(clean, noise, t)
                prediction_type = scheduler.config.prediction_type
                if prediction_type == "epsilon":
                    target = noise
                elif prediction_type == "v_prediction":
                    target = scheduler.get_velocity(clean, noise, t)
                else:
                    raise UpscaleError("Unsupported AnimateDiff training prediction type.")

                prediction = denoiser(noisy, t, encoder_hidden_states=embed.repeat_interleave(shape[0], dim=0),
                                      return_dict=False)[0]
            else:
                # Continuous uniform time in the model's 0..1000 time convention.
                sigma = torch.rand((clean.shape[0],), device=device, generator=generator, dtype=torch.float32)
                noisy, target = flow_pair(clean, noise, sigma.to(dtype))
                t = sigma * 1000
                extra = {} if options.model == WAN else {"encoder_attention_mask": mask.to(device),
                    "num_frames": shape[0], "height": shape[1], "width": shape[2], "rope_interpolation_scale": rope}

                prediction = denoiser(hidden_states=noisy, timestep=t, encoder_hidden_states=embed,
                                      return_dict=False, **extra)[0]
            if prediction.shape != target.shape:
                raise UpscaleError("Video denoiser output shape does not match the training target.")
            loss = torch.nn.functional.mse_loss(prediction.float(), target.float())
            if not torch.isfinite(loss).item():
                raise UpscaleError("Non-finite video training loss; reduce learning rate.")
            training_batch.mean_contribution(loss, batch_size).backward()
            batch_loss += loss.item()
            del loss, prediction
        grad = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        if not torch.isfinite(grad).item():
            raise UpscaleError("Non-finite video LoRA gradients.")
        cancel()
        lr = training_schedule.apply(optimizer, options, step)
        optimizer.step()
        resume.commit(step + 1, cancel=cancel)
        progress(100 * (step + 1) / options.steps, f"Video LoRA · {step + 1}/{options.steps} optimizer steps · batch {batch_size} · lr {lr:.6g} · loss {batch_loss / batch_size:.5f}")
    return options.steps


def train_video_lora(options, items, output, *, trigger, cache_dir, offline, progress, cancel):
    from .video_generation import VideoGenerationOptions, _load_pipeline
    from .paths import cache_dir as resolve_cache
    from .refinement.diffusers_backend import select_device, runtime_versions
    try:
        import torch
        from diffusers import DDPMScheduler
        from safetensors.torch import save_file
    except Exception as exc:
        raise UpscaleError("Install a working CUDA rastermoves[refine,video] runtime for video training.") from exc
    device, _ = select_device(torch, options.device, "fp32")
    if not device.startswith("cuda:"):
        raise UpscaleError("Video LoRA training requires NVIDIA CUDA.")
    with torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported():
            raise UpscaleError("Video LoRA training requires BF16-capable CUDA.")
    dtype = torch.bfloat16
    cache = resolve_cache(cache_dir)
    # Check write/read/rename/cleanup before expensive model-backed work.
    with TemporaryDirectory(prefix=".video-train-probe-", dir=Path(output).parent) as probe:
        first = Path(probe) / "probe"
        first.write_bytes(b"rastermoves")
        if first.read_bytes() != b"rastermoves":
            raise UpscaleError("Video training output preflight failed.")
        first.rename(first.with_name("renamed"))
    model = options.model
    identity = video_identity(model, cache, offline=offline, cancel=cancel)
    inference = VideoGenerationOptions(model=model, prompt="training", device=device)
    pipe = None
    denoiser = None
    try:
        pipe, inventory, _, _ = _load_pipeline(inference, None, cache, offline, progress,
                                                lambda: _cancelled(cancel), torch, training=True)
        generator = torch.Generator(device=device).manual_seed(options.seed)
        with torch.random.fork_rng(devices=[int(device.split(":")[1])]):
            torch.random.default_generator.manual_seed(options.seed)
            with torch.cuda.device(device):
                torch.cuda.manual_seed(options.seed)
            denoiser = getattr(pipe, component_name(model)).requires_grad_(False)
            # Plan on the CPU before the potentially expensive caption/latent
            # preparation. Both training placements keep the exact same base
            # weights, targets and objective; only the frozen leaf residency differs.
            targets = [name for name, layer in denoiser.named_modules()
                       if isinstance(layer, torch.nn.Linear) and is_target(model, name)]
            if not targets:
                raise UpscaleError("No compatible video attention projections found.")
            stream_names, memory = training_memory.plan(denoiser, model, targets, options.rank,
                torch, device, dtype, options.training_offload, preserve_dtype=True)
            progress(None, f"Video training memory: {memory['training_offload']} · static lower bound "
                     f"{memory['minimum_static_bytes'] / 2**30:.2f} GiB plus activations; "
                     f"{memory['streamed_projections']} streamed projections")
            data = training_checkpoint.prepare_data(
                lambda subset, seeds: _encode_dataset(pipe, subset, options, torch, device, dtype, generator,
                    progress, cancel, trigger, sample_seeds=seeds),
                torch, progress, cancel, generator=generator, device=device, dtype=dtype,
                recipe="video-clip-v2", items=items, seed=options.seed, trigger=trigger)
            # A recovered cache bypasses the encoder staging and cleanup.
            pipe.text_encoder = None
            pipe.vae = None
            gc.collect()
            scheduler = DDPMScheduler.from_config(pipe.scheduler.config) if model == LIGHTNING else None
            rope = ((pipe.vae_temporal_compression_ratio / VIDEO_MODELS[model].fps,
                     pipe.vae_spatial_compression_ratio, pipe.vae_spatial_compression_ratio) if model == LTX else None)
            # Text/latent staging is finished. In particular, do not enable
            # inference group offload on a denoiser that will backpropagate.
            cancel()
            # Preserve publisher precision-sensitive weights, especially Wan's
            # FP32 time embedding/normalization; do not globally cast the base.
            # Recheck free memory after caching in case another GPU job started.
            stream_names, memory = training_memory.plan(denoiser, model, targets, options.rank,
                torch, device, dtype, options.training_offload, preserve_dtype=True)
            progress(None, f"Final video training placement: {memory['training_offload']} · "
                     f"{memory['streamed_frozen_bytes'] / 2**30:.2f} GiB frozen weights streamed")
            torch.cuda.reset_peak_memory_stats(device)
            if stream_names:
                # Install FP32 LoRAs on CPU first. The streamer replaces only
                # frozen bases, including .base underneath residual wrappers.
                wrappers = install_trainable(denoiser, model, options.rank, torch)
                training_memory.install(denoiser, stream_names, wrappers, torch)
                progress(None, "Moving video adapters and resident weights to CUDA; frozen projections stay in RAM")
                denoiser.to(device=device)
            else:
                progress(None, "Moving frozen video denoiser to CUDA (resident training)")
                denoiser.to(device=device)
                wrappers = install_trainable(denoiser, model, options.rank, torch)
            parameters = [p for p in denoiser.parameters() if p.requires_grad]
            if not parameters or any(p.device != torch.device(device) or p.dtype != torch.float32 for p in parameters):
                raise UpscaleError("Video LoRA parameters must be FP32 on the selected CUDA device.")
            denoiser.enable_gradient_checkpointing()
            denoiser.train()
            progress(None, "Optimizing video LoRA; base weights remain frozen")
            steps = optimize_video(denoiser, data, parameters, options, torch, device, dtype, generator,
                                   progress, cancel, scheduler=scheduler, rope=rope)
            cancel()
            state = export_adapters(wrappers, model)
            if not state or any(not torch.isfinite(v).all() for v in state.values()):
                raise UpscaleError("Video training did not produce finite adapter weights.")
            metadata = {"rastermoves.format": FORMAT, "rastermoves.video_model": model,
                        "rastermoves.video_identity": json.dumps(identity, sort_keys=True),
                        "rastermoves.trigger_words": json.dumps([trigger] if trigger else []),
                        "rastermoves.training_steps": str(steps)}
            save_file(state, str(output), metadata=metadata)
            return {"base": inventory, "optimizer_steps": steps, "device": device, "precision": "bf16",
                    "runtime_versions": runtime_versions(), "trainable_parameters": sum(p.numel() for p in parameters),
                    "sample_latent_shapes": [list(sample[3]) for sample in data],
                    "memory_preflight": memory,
                    "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
                    "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device)}
    except torch.cuda.OutOfMemoryError as exc:
        raise UpscaleError("Video training ran out of VRAM. Try --training-offload linear, reduce resolution, rank or video frames, close other GPU jobs, and retry.") from exc
    finally:
        del pipe, denoiser
        gc.collect()
        torch.cuda.empty_cache()


def _cancelled(cancel):
    cancel()
    return False


def select_video_datasets(requests, model, cache_dir=None, *, train_missing=False, offline=False, device="cuda",
                          progress=None, cancelled=None):
    """Resolve independent dataset weights; never train without permission."""
    if not requests:
        return ()
    if model not in TRAINABLE_VIDEO_MODELS:
        raise UpscaleError(f"{model} does not support dataset adapters.")
    from .training import TrainingOptions, dataset_dir, ready_adapter, require_captioned, train_dataset
    from .lora import LoraSelection
    names = [name for name, _ in requests]
    if len(set(names)) != len(names):
        raise UpscaleError("Select each video training dataset once.")
    try:
        selections = [LoraSelection(name, float(weight)).validate() for name, weight in requests]
    except (TypeError, ValueError) as exc:
        raise UpscaleError("Dataset weights must be finite numbers.") from exc
    # Prevalidate every requested dataset before beginning any training.
    for selection in selections:
        require_captioned(dataset_dir(selection.name, cache_dir), include_video=True)
    result = []
    for selection in selections:
        ref = ready_adapter(selection.name, model, None, "generate", cache_dir)
        if ref is None:
            if not train_missing:
                raise UpscaleError(f"{selection.name} has no current {model} adapter. Train it first or explicitly enable train-if-missing.")
            ref = train_dataset(selection.name, TrainingOptions(model=model, device=device), cache_dir,
                                offline=offline, progress=progress, cancelled=cancelled)
        result.append(LoraSelection(ref, selection.weight))
    return tuple(result)
