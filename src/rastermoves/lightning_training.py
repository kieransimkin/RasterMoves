"""Experimental schedule-aware SDXL-Lightning LoRAs, not re-distillation."""
from __future__ import annotations

from dataclasses import replace
import gc
import random

from .errors import UpscaleError
from . import lightning, linear_lora, training_checkpoint, training_batch, training_schedule, training_memory

OBJECTIVE = "sdxl-lightning-euler-anchor-v1"
ANCHOR = 0.2


def transitions(scheduler, model, torch):
    """Use the actual pinned Euler inference grid, not uniform DDPM time."""
    n = lightning.LIGHTNING_MODELS[model]
    if (scheduler.config.prediction_type != "epsilon" or scheduler.config.timestep_spacing != "trailing"
            or getattr(scheduler.config, "s_churn", 0) != 0):
        raise UpscaleError("Lightning training requires trailing Euler epsilon prediction.")
    scheduler.set_timesteps(n, device="cpu")
    t = scheduler.timesteps.detach().float().cpu()
    s = scheduler.sigmas.detach().float().cpu()
    if (t.shape != (n,) or s.shape != (n + 1,) or not torch.isfinite(t).all().item()
            or not torch.isfinite(s).all().item() or s[-1].item() != 0
            or not (s[:-1] > s[1:]).all().item() or not (t[:-1] > t[1:]).all().item()):
        raise UpscaleError("Invalid Lightning inference schedule.")
    return tuple((float(t[i]), float(s[i]), float(s[i+1])) for i in range(n))


def noisy_input(clean, noise, sigma):
    """EulerDiscreteScheduler.scale_model_input applied to x0 + sigma*epsilon."""
    return (clean.float() + sigma * noise.float()) / (1 + sigma.square()).sqrt()


def losses(prediction, teacher, noise, delta, mean_delta_squared, torch):
    fit = torch.nn.functional.mse_loss(prediction.float(), noise.float())
    anchor = ((prediction.float() - teacher.float()).square() * delta.square()).mean() / mean_delta_squared
    return fit, anchor


def optimize(unet, wrappers, data, parameters, options, grid, torch, device, dtype, generator, progress, cancel):
    if not wrappers or not parameters or not data or not grid:
        raise UpscaleError("Lightning training requires cached samples, adapters and an inference schedule.")
    batch_size = training_batch.size(options)
    optimizer = torch.optim.AdamW(parameters, lr=options.learning_rate, weight_decay=0.01)
    order = list(range(len(data)))
    rng = random.Random(options.seed)
    nodes = torch.tensor(grid, dtype=torch.float32, device=device)
    mean_delta_squared = (nodes[:, 1] - nodes[:, 2]).square().mean()
    unet.eval()
    resume = training_checkpoint.begin(unet, optimizer, parameters, options, rng, order, generator,
        torch, device, dtype, OBJECTIVE, progress)
    for step in range(resume.step, options.steps):
        optimizer.zero_grad(set_to_none=True)
        batch_loss = 0.0
        for clean, embed, pooled, times, mask, masked in training_batch.samples(data, order, rng, step, batch_size, cancel):
            if pooled is None or times is None or mask is not None or masked is not None or clean.shape[0] != 1:
                raise UpscaleError("Lightning training requires SDXL image conditioning and physical batch one.")
            clean = clean.to(device, torch.float32)
            noise = torch.randn(clean.shape, generator=generator, device=device, dtype=torch.float32)
            i = torch.randint(len(grid), (1,), generator=generator, device=device)
            t, sigma, next_sigma = nodes[i].unbind(dim=1)
            sigma = sigma.reshape(1, 1, 1, 1)
            delta = sigma - next_sigma.reshape(1, 1, 1, 1)
            noisy = noisy_input(clean, noise, sigma).to(dtype)
            extra = {"encoder_hidden_states": embed.to(device, dtype),
                     "added_cond_kwargs": {"text_embeds": pooled.to(device, dtype), "time_ids": times.to(device, dtype)},
                     "return_dict": False}
            # Teacher is the exact same UNet with residuals suspended. Restore
            # them before the student forward AND any checkpoint recomputation.
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype,
                    enabled=str(device).startswith("cuda") and dtype == torch.bfloat16):
                with linear_lora.suspend_adapters(wrappers):
                    teacher = unet(noisy, t, **extra)[0]
            cancel()
            with torch.autocast(device_type="cuda", dtype=dtype,
                    enabled=str(device).startswith("cuda") and dtype == torch.bfloat16):
                prediction = unet(noisy, t, **extra)[0]
                if prediction.shape != noise.shape or teacher.shape != noise.shape:
                    raise UpscaleError("Lightning UNet prediction shape mismatch.")
                fit, anchor = losses(prediction, teacher, noise, delta, mean_delta_squared, torch)
                loss = fit + ANCHOR * anchor
            if not torch.isfinite(loss).item():
                raise UpscaleError("Non-finite Lightning training loss; lower the learning rate.")
            training_batch.mean_contribution(loss, batch_size).backward()
            batch_loss += loss.item()
            del loss, teacher, prediction, fit, anchor
        cancel()
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        if not torch.isfinite(norm).item():
            raise UpscaleError("Non-finite Lightning adapter gradients.")
        lr = training_schedule.apply(optimizer, options, step)
        optimizer.step()
        resume.commit(step + 1, cancel=cancel)
        progress(100 * (step + 1) / options.steps, f"Training SDXL Lightning · {step+1}/{options.steps} optimizer steps · batch {batch_size} · lr {lr:.6g} · loss {batch_loss/batch_size:.5f}")
    return options.steps


def train_lightning_lora(options, items, output, *, trigger, cache_dir, offline, progress, cancel):
    from .training_backend import _encode_samples
    from .refinement.diffusers_backend import select_device, runtime_versions
    try:
        import torch
        import diffusers
        from safetensors.torch import save_file
    except (ImportError, RuntimeError, OSError) as exc:
        raise UpscaleError("Install a working rastermoves[refine] CUDA runtime for Lightning training.") from exc
    options.validate()
    device, _ = select_device(torch, options.device, "fp32")
    with torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported():
            raise UpscaleError("Lightning training requires BF16-capable CUDA.")
    dtype = torch.bfloat16
    def cancelled():
        cancel()
        return False
    pipe = unet = None
    try:
        pipe, inventory = lightning.load_pipeline(options.model, cache_dir=cache_dir, offline=offline,
            progress=progress, cancelled=cancelled, torch=torch, diffusers=diffusers, dtype=dtype)
        grid = transitions(pipe.scheduler, options.model, torch)
        unet = pipe.unet.requires_grad_(False)
        targets = [name for name, module in unet.named_modules()
                   if type(module) is torch.nn.Linear and lightning.is_target(name)]
        if not targets:
            raise UpscaleError("No supported Lightning attention projections.")
        stream, memory = training_memory.plan(unet, options.model, targets, options.rank,
            torch, device, dtype, options.training_offload)
        progress(None, f"Lightning training placement: {memory['training_offload']} · {memory['minimum_static_bytes']/2**30:.2f} GiB static before activations")
        generator = torch.Generator(device=device).manual_seed(options.seed)
        with torch.random.fork_rng(devices=[int(device.split(":")[1])]):
            torch.random.default_generator.manual_seed(options.seed)
            with torch.cuda.device(device):
                torch.cuda.manual_seed(options.seed)
            # Reuse the exact SDXL caption, crop/time-ID and VAE preprocessing.
            sd = replace(options, model="sdxl", training_offload="auto")
            data = training_checkpoint.prepare_data(
                lambda subset, seeds: _encode_samples(pipe, subset, sd, torch, device, dtype, generator,
                    progress, cancel, trigger, sample_seeds=seeds),
                torch, progress, cancel, generator=generator, device=device, dtype=dtype,
                recipe="sdxl-lightning-image-v1", items=items, seed=options.seed, trigger=trigger)
            # Release both frozen text encoders and VAE before denoising.
            pipe = None
            gc.collect()
            torch.cuda.empty_cache()
            stream, memory = training_memory.plan(unet, options.model, targets, options.rank,
                torch, device, dtype, options.training_offload)
            wrappers = linear_lora.install_trainable(unet, options.rank, torch, is_target=lightning.is_target)
            training_memory.install(unet, stream, wrappers, torch)
            torch.cuda.reset_peak_memory_stats(device)
            unet.to(device=device)
            parameters = [p for p in unet.parameters() if p.requires_grad]
            if not parameters or any(p.device != torch.device(device) or p.dtype != torch.float32 for p in parameters):
                raise UpscaleError("Lightning adapter parameters must be FP32 on CUDA.")
            unet.enable_gradient_checkpointing()
            steps = optimize(unet, wrappers, data, parameters, options, grid, torch, device, dtype,
                             generator, progress, cancel)
            cancel()
            state = linear_lora.export_adapters(wrappers, "unet")
            if not state or not all(torch.isfinite(v).all().item() for v in state.values()):
                raise UpscaleError("Lightning training did not produce finite adapters.")
            save_file(state, str(output), metadata=lightning.metadata(options.model, lightning.identity(options.model), trigger, steps))
            memory.update(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                          peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device))
            return {"base": inventory, "optimizer_steps": steps, "device": device, "precision": "bf16",
                    "runtime_versions": runtime_versions(), "memory_preflight": memory,
                    "trainable_parameters": sum(p.numel() for p in parameters),
                    "objective": {"name": OBJECTIVE, "anchor_weight": ANCHOR, "grid": [list(x) for x in grid]}}
    except torch.OutOfMemoryError as exc:
        raise UpscaleError("Lightning training exceeded VRAM. Reduce resolution/rank or use --training-offload linear.") from exc
    finally:
        del pipe, unet
        gc.collect()
        torch.cuda.empty_cache()
