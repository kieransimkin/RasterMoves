"""Experimental schedule-aware Z-Image Turbo LoRA adaptation.

Optimize the existing distilled model on its native shifted Euler schedule.
A small frozen-base update anchor limits changes to the original sampler's
trajectory. This is not a reproduction of DMD, nor a guarantee of preserving
few-step quality. There is no second denoiser or inference hook during training.
"""
from __future__ import annotations

import math
import random

from .errors import UpscaleError
from . import training_checkpoint
from .linear_lora import suspend_adapters

MODEL = "z-image-turbo-diffusers"
OBJECTIVE = "z-image-turbo-shifted-euler-anchor-v1"
INFERENCE_STEPS = 9  # existing RasterMoves default, including the zero-sigma node
BASE_ANCHOR_WEIGHT = 0.2


def training_transitions(scheduler, torch):
    """Get actual inference nodes from the pinned scheduler, not a guessed grid.

    ZImagePipeline sets sigma_min=0 before set_timesteps; static shifting is
    independent of image dimensions. It normalizes model time by 1000. Reject
    other scheduler conventions rather than silently optimizing the wrong one.
    """
    cfg = scheduler.config
    if (type(scheduler).__name__ != "FlowMatchEulerDiscreteScheduler"
            or getattr(cfg, "num_train_timesteps", None) != 1000
            or getattr(cfg, "use_dynamic_shifting", False)
            or getattr(cfg, "stochastic_sampling", False)
            or getattr(cfg, "invert_sigmas", False)):
        raise UpscaleError("Z-Image Turbo training requires its static deterministic 1000-step flow scheduler.")
    shift = getattr(scheduler, "shift", None)
    if not isinstance(shift, (int, float)) or not math.isfinite(shift) or shift <= 0:
        raise UpscaleError("Invalid Z-Image Turbo scheduler shift.")
    scheduler.sigma_min = 0.0
    scheduler.set_timesteps(INFERENCE_STEPS, device="cpu")
    sigmas = scheduler.sigmas.detach().to(device="cpu", dtype=torch.float32)
    times = scheduler.timesteps.detach().to(device="cpu", dtype=torch.float32)
    if (sigmas.shape != (INFERENCE_STEPS + 1,) or times.shape != (INFERENCE_STEPS,)
            or not torch.isfinite(sigmas).all().item()
            or not torch.allclose(times, sigmas[:-1] * 1000, atol=1e-3, rtol=1e-5)
            or abs(sigmas[0].item() - 1) > 1e-5 or abs(sigmas[-1].item()) > 1e-6
            or torch.any(sigmas < 0).item() or torch.any(sigmas > 1).item()
            or torch.any(sigmas[1:] > sigmas[:-1]).item()):
        raise UpscaleError("Unexpected Z-Image Turbo inference sigma schedule.")
    # The published grid ends in zero; the scheduler appends another zero.
    # Zero-length Euler updates provide no learning signal for the anchor.
    pairs = tuple((float(high), float(low)) for high, low in zip(sigmas[:-1], sigmas[1:])
                  if high - low > 1e-7)
    if not pairs:
        raise UpscaleError("Z-Image Turbo schedule has no nonzero Euler transitions.")
    return pairs


def predict_velocity(transformer, noisy, sigma, embeds, torch):
    """Map Z-Image's reverse normalized time and raw sign into flow velocity."""
    images = list(noisy.unsqueeze(2).unbind(0))
    result = transformer(images, 1 - sigma, embeds, return_dict=False)[0]
    if len(result) != noisy.shape[0] or any(x.shape != y.shape for x, y in zip(result, images)):
        raise UpscaleError("Unexpected Z-Image flow prediction shape.")
    return -torch.stack(result, dim=0).squeeze(2)


def update_losses(prediction, base, clean, noise, delta, mean_delta_squared, torch):
    """Supervised velocity plus deviation of the actual Euler displacement.

    Normalizing by the schedule's mean squared step keeps the anchor's scale
    comparable to a velocity loss, with stronger protection on larger jumps.
    """
    fit = torch.nn.functional.mse_loss(prediction.float(), noise.float() - clean.float())
    displacement_error = delta.reshape(-1, 1, 1, 1) * (prediction.float() - base.float())
    anchor = displacement_error.square().mean() / mean_delta_squared
    return fit, anchor


def check_training_memory(denoiser, targets, rank, torch, device, dtype):
    """Conservative lower bound, before costly dataset encoding or GPU transfer.

    Count frozen parameters, buffers, FP32 adapter weights, their gradients and
    both AdamW moments. Activations, workspace, fragmentation and temporary
    casts require additional space. This is not a fit guarantee.
    """
    compute_bytes = torch.empty((), dtype=dtype).element_size()
    frozen = sum(p.numel() * (compute_bytes if p.is_floating_point() else p.element_size())
                 for p in denoiser.parameters())
    buffers = sum(b.numel() * (compute_bytes if b.is_floating_point() else b.element_size())
                  for b in denoiser.buffers())
    adapter_parameters = sum(rank * (denoiser.get_submodule(n).in_features
                                    + denoiser.get_submodule(n).out_features) for n in targets)
    minimum = frozen + buffers + 16 * adapter_parameters
    free, _total = torch.cuda.mem_get_info(device)
    if minimum > free:
        raise UpscaleError(f"Z-Image Turbo training needs at least {minimum / 2**30:.2f} GiB for frozen weights, "
                           f"adapters and AdamW state; only {free / 2**30:.2f} GiB is free, before activations. "
                           "Use a larger GPU or a smaller model (SANA Sprint 600M or PixArt Alpha). "
                           "Inference offload does not support backpropagation here.")
    return {"minimum_static_bytes": minimum, "free_cuda_bytes_at_preflight": free,
            "excludes_activations_and_workspace": True}


def optimize_turbo(transformer, wrappers, data, parameters, options, transitions, torch,
                   device, dtype, generator, progress, cancel):
    if not data or not parameters or not wrappers or not transitions:
        raise UpscaleError("Z-Image Turbo needs cached images, trainable adapters and an inference schedule.")
    from . import training_batch, training_schedule
    batch_size = training_batch.size(options)
    optimizer = torch.optim.AdamW(parameters, lr=options.learning_rate, weight_decay=0.01)
    rng = random.Random(options.seed)
    order = list(range(len(data)))
    pairs = torch.tensor(transitions, device=device, dtype=torch.float32)
    mean_delta_squared = (pairs[:, 0] - pairs[:, 1]).square().mean()
    # Disable dropout for the frozen reference and student. Diffusers gates
    # checkpointing on grad-enabled forward, not the module's training flag.
    transformer.eval()
    resume = training_checkpoint.begin(transformer, optimizer, parameters, options, rng, order, generator,
        torch, device, dtype, "turbo-anchor-v1", progress)
    for step in range(resume.step, options.steps):
        optimizer.zero_grad(set_to_none=True)
        batch_loss = 0.0
        batch_fit = 0.0
        batch_anchor = 0.0
        for sample in training_batch.samples(data, order, rng, step, batch_size, cancel):
            clean, embeds, mask = sample
            if mask is not None or not isinstance(embeds, list) or len(embeds) != clean.shape[0]:
                raise UpscaleError("Z-Image Turbo requires its list-shaped caption embeddings.")
            clean = clean.to(device=device, dtype=torch.float32)
            embeds = [e.to(device=device, dtype=dtype) for e in embeds]
            selected = pairs[torch.randint(len(pairs), (clean.shape[0],), generator=generator, device=device)]
            sigma = selected[:, 0]
            delta = sigma - selected[:, 1]
            scale = sigma.reshape(-1, 1, 1, 1)
            noise = torch.randn(clean.shape, generator=generator, device=device, dtype=torch.float32)
            noisy = ((1 - scale) * clean + scale * noise).to(dtype)

            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype,
                    enabled=str(device).startswith("cuda") and dtype == torch.bfloat16):
                with suspend_adapters(wrappers):
                    base = predict_velocity(transformer, noisy, sigma, embeds, torch).float()
            cancel()
            # Never suspend or alter residuals during backward/checkpoint replay.
            with torch.autocast(device_type="cuda", dtype=dtype,
                    enabled=str(device).startswith("cuda") and dtype == torch.bfloat16):
                prediction = predict_velocity(transformer, noisy, sigma, embeds, torch)
                fit, anchor = update_losses(prediction, base, clean, noise, delta, mean_delta_squared, torch)
                loss = fit + BASE_ANCHOR_WEIGHT * anchor
            if not torch.isfinite(loss).item():
                raise UpscaleError("Non-finite Z-Image Turbo loss; reduce learning rate or resolution.")
            training_batch.mean_contribution(loss, batch_size).backward()
            batch_loss += loss.item()
            batch_fit += fit.item()
            batch_anchor += anchor.item()
            del loss, fit, anchor, prediction, base
        grad = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        if not torch.isfinite(grad).item():
            raise UpscaleError("Non-finite Z-Image Turbo adapter gradients.")
        cancel()
        lr = training_schedule.apply(optimizer, options, step)
        optimizer.step()
        resume.commit(step + 1, cancel=cancel)
        progress(100 * (step + 1) / options.steps,
                 f"Training Z-Image Turbo LoRA · {step + 1}/{options.steps} · batch {batch_size} · lr {lr:.6g} · loss {batch_loss / batch_size:.5f} "
                 f"(velocity {batch_fit / batch_size:.5f}, Euler anchor {batch_anchor / batch_size:.5f})")
    return options.steps


def objective_record(transitions):
    return {"name": OBJECTIVE, "inference_steps": INFERENCE_STEPS,
            "sigma_transitions": [list(pair) for pair in transitions],
            "base_anchor_weight": BASE_ANCHOR_WEIGHT, "anchor": "normalized_euler_displacement",
            "guidance": 0.0, "full_distillation": False}
