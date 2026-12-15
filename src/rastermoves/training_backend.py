"""SD1.5/SDXL UNet LoRA training with frozen text encoders and VAE.

This is a real noise-prediction optimisation loop, not a conversion of an
existing checkpoint. No pretrained files are modified. Other architectures
must supply their own trainer AND compatible inference adapter loader.
"""
from __future__ import annotations

from contextlib import nullcontext
import json
import random

from PIL import Image, ImageOps

from .errors import UpscaleError
from . import training_checkpoint, training_cache


def _encode_samples(pipe, items, options, torch, device, dtype, generator, progress, cancel, trigger, *, sample_seeds=None):
    import numpy as np
    from .pipeline import _prepare

    encoders = [pipe.text_encoder]
    if options.model == "sdxl":
        encoders.append(pipe.text_encoder_2)
    encoded = []
    for encoder in encoders:
        encoder.requires_grad_(False).eval().to(device)
    try:
        with torch.no_grad():
            for i, sample in enumerate(items, 1):
                cancel()
                with training_cache.sample_rng(torch, device, sample_seeds, sample, phase="caption"):
                    # Trigger prefix is explicit in dataset configuration, never a
                    # generated label pretending to describe the image.
                    caption = sample.caption
                    if trigger and trigger.casefold() not in caption.casefold():
                        caption = f"{trigger}, {caption}"
                    progress(100 * (i - 1) / len(items), f"Encoding captions · {i}/{len(items)}")
                    out = pipe.encode_prompt(caption, device=device, num_images_per_prompt=1,
                                             do_classifier_free_guidance=False)
                    encoded.append((out[0].detach().cpu(), out[2].detach().cpu() if options.model == "sdxl" else None))
    finally:
        for encoder in encoders:
            encoder.to("cpu")
        torch.cuda.empty_cache()
    pipe.vae.requires_grad_(False).eval().to(device, dtype=torch.float32)
    pipe.vae.enable_tiling()
    result = []
    resolution = options.resolution
    mask_rng = random.Random(options.seed)
    try:
        with torch.no_grad():
            for i, (sample, (embed, pooled)) in enumerate(zip(items, encoded), 1):
                cancel()
                progress(100 * (i - 1) / len(items), f"Encoding image latents · {i}/{len(items)}")
                with training_cache.sample_rng(torch, device, sample_seeds, sample, generator) as sample_generator:
                    sample_mask_rng = mask_rng if sample_seeds is None else random.Random(sample_seeds[sample.path.name])
                    with Image.open(sample.path) as opened:
                        color, _, _ = _prepare(opened)
                    ow, oh = color.size
                    # Resize shortest edge then centre crop; record the SDXL crop
                    # conditioning in (height, width) / (top, left) order.
                    scale = resolution / min(ow, oh)
                    rw, rh = max(resolution, round(ow * scale)), max(resolution, round(oh * scale))
                    left, top = (rw - resolution) // 2, (rh - resolution) // 2
                    # Resize only the source region that maps to the training crop.
                    # A very wide panorama must not create a huge resized temporary
                    # merely to throw away most of it. Preserve the SDXL crop IDs.
                    box = (left * ow / rw, top * oh / rh,
                           (left + resolution) * ow / rw, (top + resolution) * oh / rh)
                    crop = color.resize((resolution, resolution), Image.Resampling.LANCZOS, box=box)
                    pixels = torch.from_numpy(np.array(crop, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None].to(device)
                    def latent(image):
                        return (pipe.vae.encode(image).latent_dist.sample(generator=sample_generator)
                                * pipe.vae.config.scaling_factor).to(dtype)
                    clean = latent(pixels)
                    masked, mask = None, None
                    if options.mode == "repaint":
                        # Synthetic rectangle holes train the 9-channel inpaint
                        # objective from ordinary captioned images, no masks needed.
                        x0, y0 = sample_mask_rng.randrange(resolution // 2), sample_mask_rng.randrange(resolution // 2)
                        x1 = sample_mask_rng.randrange(x0 + resolution // 4, resolution + 1)
                        y1 = sample_mask_rng.randrange(y0 + resolution // 4, resolution + 1)
                        region = torch.zeros((1, 1, resolution, resolution), device=device, dtype=pixels.dtype)
                        region[:, :, y0:y1, x0:x1] = 1
                        masked = latent(pixels * (1 - region)).cpu()
                        mask = torch.nn.functional.interpolate(region, size=clean.shape[-2:], mode="nearest").to(dtype).cpu()
                    times = torch.tensor([[oh, ow, top, left, resolution, resolution]], dtype=dtype)
                    result.append((clean.cpu(), embed, pooled, times, mask, masked))
    finally:
        pipe.vae.to("cpu")
        torch.cuda.empty_cache()
    return result


def optimize_lora(unet, scheduler, data, parameters, options, torch, device, dtype, generator, progress, cancel):
    """Train on precomputed latents. Kept separate for tiny real-Torch tests."""
    from . import training_batch, training_schedule
    batch_size = training_batch.size(options)
    optimizer = torch.optim.AdamW(parameters, lr=options.learning_rate, weight_decay=0.01)
    # Base parameters are frozen at compute dtype; LoRA parameters/Adam moments
    # are FP32. FP16 uses dynamic loss scaling, BF16 does not need it.
    scaled = dtype == torch.float16 and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=scaled)
    order = list(range(len(data)))
    rng = random.Random(options.seed)
    rng.shuffle(order)
    resume = training_checkpoint.begin(unet, optimizer, parameters, options, rng, order, generator,
        torch, device, dtype, "sd-noise-v1", progress, scaler=scaler)
    step, attempts = resume.step, resume.attempts
    while step < options.steps:
        optimizer.zero_grad(set_to_none=True)
        batch_loss = 0.0
        for sample in training_batch.samples(data, order, rng, attempts, batch_size, cancel, first_shuffled=True):
            clean, embed, pooled, times, mask, masked = sample
            clean, embed = clean.to(device, dtype), embed.to(device, dtype)
            noise = torch.randn(clean.shape, generator=generator, device=device, dtype=dtype)
            timestep = torch.randint(0, scheduler.config.num_train_timesteps, (clean.shape[0],), generator=generator, device=device, dtype=torch.long)
            noisy = scheduler.add_noise(clean, noise, timestep)
            if mask is not None:
                noisy = torch.cat((noisy, mask.to(device, dtype), masked.to(device, dtype)), dim=1)
            if scheduler.config.prediction_type == "epsilon":
                target = noise
            elif scheduler.config.prediction_type == "v_prediction":
                target = scheduler.get_velocity(clean, noise, timestep)
            else:
                raise UpscaleError("Unsupported training scheduler prediction type.")
            extra = {} if pooled is None else {"added_cond_kwargs": {"text_embeds": pooled.to(device, dtype), "time_ids": times.to(device, dtype)}}
            autocast = (torch.autocast(device_type="cuda", dtype=dtype) if str(device).startswith("cuda") and dtype != torch.float32
                        else nullcontext())
            with autocast:
                prediction = unet(noisy, timestep, encoder_hidden_states=embed, **extra).sample
                loss = torch.nn.functional.mse_loss(prediction.float(), target.float())
            if not torch.isfinite(loss).item():
                raise UpscaleError("Non-finite training loss. Try BF16/FP32 or a lower learning rate.")
            scaler.scale(training_batch.mean_contribution(loss, batch_size)).backward()
            batch_loss += loss.item()
            del loss, prediction
        cancel()
        attempts += 1
        scaler.unscale_(optimizer)
        grad = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        if not scaled and not torch.isfinite(grad).item():
            raise UpscaleError("Non-finite training gradients. Try BF16/FP32 or a lower learning rate.")
        before = scaler.get_scale()
        lr = training_schedule.apply(optimizer, options, step)
        scaler.step(optimizer)
        scaler.update()
        if scaled and scaler.get_scale() < before:
            if attempts > options.steps * 2 + 32:
                raise UpscaleError("Too many FP16 overflow retries; try BF16.")
            progress(100 * step / options.steps, "FP16 gradient overflow; discarded accumulated batch; retrying with reduced loss scale")
            continue
        step += 1
        resume.commit(step, attempts=attempts, cancel=cancel)
        progress(100 * step / options.steps, f"Training LoRA · {step}/{options.steps} optimizer steps · batch {batch_size} · lr {lr:.6g} · loss {batch_loss / batch_size:.5f}")
    return step


def train_sd_lora(options, items, output, *, trigger, cache_dir, offline, progress, cancel):
    from .diffusion import DiffusionOptions, CLASSES, download_pipeline, _load_local_checkpoint, _variant
    from .refinement.diffusers_backend import select_device, runtime_versions
    try:
        import torch
        import diffusers
        from diffusers import DDPMScheduler
        from diffusers.utils import convert_state_dict_to_diffusers
        from peft import LoraConfig
        from peft.utils import get_peft_model_state_dict
        from safetensors.torch import save_file
    except (ImportError, RuntimeError, OSError) as exc:
        raise UpscaleError("Training requires the working CUDA rastermoves[refine] runtime (Diffusers and PEFT).") from exc
    device, _ = select_device(torch, options.device, "fp32")
    if not device.startswith("cuda:"):
        raise UpscaleError("LoRA training requires NVIDIA CUDA.")
    with torch.cuda.device(device):
        bf16 = torch.cuda.is_bf16_supported()
    precision = ("bf16" if bf16 else "fp16") if options.precision == "auto" else options.precision
    if precision == "bf16" and not bf16:
        raise UpscaleError("This CUDA device does not support BF16; use FP16 or FP32.")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
    mode = "repaint" if options.mode == "repaint" else "generate"
    inference = DiffusionOptions(model=options.model, mode=mode, checkpoint=options.checkpoint)
    cls = getattr(diffusers, CLASSES[options.model, mode])
    kwargs = {"torch_dtype": dtype, "local_files_only": True}
    progress(None, f"Loading frozen base model for training · {device} · {precision}")
    cancel()
    if options.checkpoint:
        pipe, inventory = _load_local_checkpoint(cls, inference, kwargs, cache_dir=cache_dir,
                                                 offline=offline, strict_checksums=False,
                                                 progress=progress, cancelled=lambda: _cancelled(cancel))
    else:
        root, inventory = download_pipeline(inference, cache_dir=cache_dir, offline=offline,
                                            progress=progress, cancelled=lambda: _cancelled(cancel))
        kwargs["use_safetensors"] = True
        if _variant(inference):
            kwargs["variant"] = _variant(inference)
        pipe = cls.from_pretrained(str(root), **kwargs)
    try:
        if pipe.unet.config.in_channels != (9 if mode == "repaint" else 4):
            raise UpscaleError("Base model UNet channels do not match the training route.")
        scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
        if scheduler.config.prediction_type not in {"epsilon", "v_prediction"}:
            raise UpscaleError("This base uses an unsupported training prediction objective.")
        generator = torch.Generator(device=device).manual_seed(options.seed)
        with torch.random.fork_rng(devices=[int(device.split(":")[1])]):
            # Reproducible adapter initialisation without changing the caller's
            # CPU RNG. No global inference RNG is relied on for sample noise.
            torch.random.default_generator.manual_seed(options.seed)
            data = training_checkpoint.prepare_data(
                lambda subset, seeds: _encode_samples(pipe, subset, options, torch, device, dtype, generator,
                    progress, cancel, trigger, sample_seeds=seeds),
                torch, progress, cancel, generator=generator, device=device, dtype=dtype,
                recipe="sd-image-v2", items=items, seed=options.seed, trigger=trigger)
            unet = pipe.unet
            unet.requires_grad_(False)
            unet.add_adapter(LoraConfig(r=options.rank, lora_alpha=options.rank,
                init_lora_weights="gaussian", target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
            unet.to(device, dtype=dtype)
            parameters = [p for p in unet.parameters() if p.requires_grad]
            if not parameters:
                raise UpscaleError("No trainable LoRA parameters were installed.")
            for parameter in parameters:
                parameter.data = parameter.data.float()
            unet.enable_gradient_checkpointing()
            unet.train()
            steps = optimize_lora(unet, scheduler, data, parameters, options, torch, device, dtype, generator, progress, cancel)
            cancel()
            state = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
            if not state:
                raise UpscaleError("Training produced no adapter tensors.")
            weights = {f"unet.{key}": value.detach().float().cpu().contiguous() for key, value in state.items()}
            metadata = {"modelspec.architecture": "stable-diffusion-v1/lora" if options.model == "sd15" else "stable-diffusion-xl-v1-base/lora",
                        "rastermoves.training_steps": str(steps), "rastermoves.trigger_words": json.dumps([trigger] if trigger else [])}
            progress(None, "Saving learned LoRA weights (safetensors)")
            save_file(weights, str(output), metadata=metadata)
            return {"base": inventory, "optimizer_steps": steps, "precision": precision, "device": device,
                    "runtime_versions": runtime_versions(), "trainable_parameters": sum(p.numel() for p in parameters)}
    finally:
        # Drop references, including those retained by local variables, before
        # reporting completion. Do not run Tk object finalizers on this thread.
        del pipe
        torch.cuda.empty_cache()


def _cancelled(cancel):
    # Existing model downloader accepts a bool callback. The caller's cancel()
    # raises DownloadCancelled, which propagates unchanged.
    cancel()
    return False
