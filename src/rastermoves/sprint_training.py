"""Captioned LoRA adaptation of the existing SANA Sprint consistency student.

This is an endpoint/paired-angle objective with a frozen-base anchor, not a
reimplementation of NVIDIA's continuous-time JVP + adversarial distillation.
No second denoiser, discriminator, optimizer for the base, or inference hooks.
"""
from __future__ import annotations

import inspect
import math
import random

from .errors import UpscaleError
from . import training_checkpoint
from .linear_lora import suspend_adapters

SPRINT_MODELS = ("sana-sprint-0.6b", "sana-sprint-1.6b")
OBJECTIVE = "sprint-endpoint-consistency-v1"
GUIDANCE = 4.5
MAX_ANGLE = math.pi / 2
INTERMEDIATE_ANGLE = 1.3
CONSISTENCY_WEIGHT = 0.1
BASE_ANCHOR_WEIGHT = 0.05


def inference_schedule(steps):
    """SCMScheduler's default intermediate angle is legal only for two steps."""
    if type(steps) is not int or not 1 <= steps <= 4:
        raise UpscaleError("SANA Sprint supports one to four inference steps.")
    return {"max_timesteps": MAX_ANGLE,
            "intermediate_timesteps": INTERMEDIATE_ANGLE if steps == 2 else None}


def training_angles():
    # Exactly the angles used by the 1/2/3/4-step default sampler. Emphasize
    # the initial pure-noise endpoint, which every one of those routes uses.
    return (MAX_ANGLE, MAX_ANGLE, INTERMEDIATE_ANGLE, math.pi / 3,
            math.pi / 6, 3 * math.pi / 8, math.pi / 4, math.pi / 8)


def validate_pipeline(pipe):
    scheduler = pipe.scheduler
    cfg = pipe.transformer.config
    if (type(scheduler).__name__ != "SCMScheduler"
            or getattr(scheduler.config, "prediction_type", None) != "trigflow"
            or not math.isfinite(getattr(scheduler.config, "sigma_data", float("nan")))
            or scheduler.config.sigma_data <= 0):
        raise UpscaleError("SANA Sprint requires its pinned TrigFlow consistency scheduler.")
    if (getattr(cfg, "guidance_embeds", False) is not True
            or not math.isfinite(getattr(cfg, "guidance_embeds_scale", float("nan")))
            or cfg.guidance_embeds_scale <= 0):
        raise UpscaleError("SANA Sprint requires the embedded-guidance transformer.")


def encode_prompt(pipe, caption):
    # Sprint has its own encode_prompt signature: no classifier-free-guidance
    # argument and just two return values. Match the inference caption template.
    params = inspect.signature(type(pipe).__call__).parameters
    return pipe.encode_prompt(caption, device="cpu",
                              clean_caption=params["clean_caption"].default,
                              complex_human_instruction=params["complex_human_instruction"].default)


def noisy_sample(clean, noise, angles):
    # The inference scheduler's sample is sigma_data times this normalized
    # latent. The common sigma_data cancels from the input/output transform.
    theta = angles.reshape(-1, 1, 1, 1)
    return theta.cos().clamp_min(0) * clean + theta.sin() * noise


def predict_endpoint(transformer, sample, angles, embeds, mask, dtype, torch, *, guidance=GUIDANCE):
    """Return the clean latent estimate in the *normalized* VAE latent space.

    For u = sin(t)/(cos(t)+sin(t)), the official input is x_FM = x_trig *
    sqrt(u² + (1-u)²). Substituting the official velocity conversion into
    SCMScheduler's clean prediction simplifies to x_FM - u*v_FM. The raw
    network must receive u, not 1000*u, and embedded (not CFG) guidance.
    """
    cosine, sine = angles.float().cos().clamp_min(0), angles.float().sin()
    u = sine / (cosine + sine)
    scale = u.reshape(-1, 1, 1, 1)
    fm = sample.float() * torch.sqrt(scale.square() + (1 - scale).square())
    guide = torch.full_like(u, guidance * transformer.config.guidance_embeds_scale).to(embeds.dtype)
    prediction = transformer(hidden_states=fm.to(dtype), timestep=u,
        encoder_hidden_states=embeds, encoder_attention_mask=mask,
        guidance=guide, return_dict=False)[0]
    if prediction.shape != sample.shape:
        raise UpscaleError("Unexpected SANA Sprint velocity prediction shape.")
    return fm - scale * prediction.float()


def optimize_sprint(transformer, wrappers, data, parameters, options, torch, device,
                    dtype, generator, progress, cancel):
    """Optimize paired endpoints of the same (clean, noise) path.

    The lower-angle estimate is stop-gradient. The original frozen model is
    also evaluated at the high angle with all residuals suspended; a small
    anchor discourages arbitrary changes without duplicating the denoiser.
    This is a pragmatic consistency-aware fine-tune, not full sCM/LADD.
    """
    if not data or not parameters or not wrappers:
        raise UpscaleError("SANA Sprint requires cached images and trainable adapters.")
    from . import training_batch, training_schedule
    batch_size = training_batch.size(options)
    optimizer = torch.optim.AdamW(parameters, lr=options.learning_rate, weight_decay=0.01)
    order = list(range(len(data)))
    rng = random.Random(options.seed)
    angles = training_angles()
    # Frozen model has no dropout in the supported snapshots. Eval keeps the
    # two detached passes deterministic; Diffusers gates checkpointing on grad.
    transformer.eval()
    resume = training_checkpoint.begin(transformer, optimizer, parameters, options, rng, order, generator,
        torch, device, dtype, "sprint-consistency-v1", progress)
    for step in range(resume.step, options.steps):
        optimizer.zero_grad(set_to_none=True)
        batch_loss = 0.0
        batch_fit = 0.0
        batch_consistency = 0.0
        batch_anchor = 0.0
        for sample in training_batch.samples(data, order, rng, step, batch_size, cancel):
            clean, embeds, mask = sample
            clean = clean.to(device=device, dtype=torch.float32)
            embeds = embeds.to(device=device, dtype=dtype)
            mask = mask.to(device)
            index = torch.randint(len(angles), (clean.shape[0],), generator=generator, device=device)
            t = torch.tensor(angles, device=device, dtype=torch.float32)[index]
            # A closer-to-clean point on the exact same supervised TrigFlow path.
            lower = t * 0.5
            noise = torch.randn(clean.shape, generator=generator, device=device, dtype=torch.float32)
            high_sample = noisy_sample(clean, noise, t)
            low_sample = noisy_sample(clean, noise, lower)

            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype,
                    enabled=str(device).startswith("cuda") and dtype == torch.bfloat16):
                with suspend_adapters(wrappers):
                    base = predict_endpoint(transformer, high_sample, t, embeds, mask, dtype, torch)
                cancel()
                low = predict_endpoint(transformer, low_sample, lower, embeds, mask, dtype, torch)
            cancel()
            # Do not change wrapper state or adapter weights from here until after
            # backward: gradient checkpointing recomputes the active forward.
            with torch.autocast(device_type="cuda", dtype=dtype,
                    enabled=str(device).startswith("cuda") and dtype == torch.bfloat16):
                high = predict_endpoint(transformer, high_sample, t, embeds, mask, dtype, torch)
                fit = torch.nn.functional.mse_loss(high, clean)
                consistency = torch.nn.functional.mse_loss(high, low)
                anchor = torch.nn.functional.mse_loss(high, base)
                loss = fit + CONSISTENCY_WEIGHT * consistency + BASE_ANCHOR_WEIGHT * anchor
            if not torch.isfinite(loss).item():
                raise UpscaleError("Non-finite SANA Sprint consistency loss; reduce learning rate or resolution.")
            training_batch.mean_contribution(loss, batch_size).backward()
            batch_loss += loss.item()
            batch_fit += fit.item()
            batch_consistency += consistency.item()
            batch_anchor += anchor.item()
            del loss, fit, consistency, anchor, high, low, base
        grad = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        if not torch.isfinite(grad).item():
            raise UpscaleError("Non-finite SANA Sprint adapter gradients.")
        cancel()
        lr = training_schedule.apply(optimizer, options, step)
        optimizer.step()
        resume.commit(step + 1, cancel=cancel)
        progress(100 * (step + 1) / options.steps,
                 f"Training Sprint LoRA · {step + 1}/{options.steps} · batch {batch_size} · lr {lr:.6g} · loss {batch_loss / batch_size:.5f} "
                 f"(endpoint {batch_fit / batch_size:.5f}, consistency {batch_consistency / batch_size:.5f}, anchor {batch_anchor / batch_size:.5f})")
    return options.steps


def objective_record():
    return {"name": OBJECTIVE, "guidance": GUIDANCE, "training_angles": list(training_angles()),
            "lower_angle_multiplier": 0.5, "consistency_weight": CONSISTENCY_WEIGHT,
            "base_anchor_weight": BASE_ANCHOR_WEIGHT,
            "full_distillation": False}
