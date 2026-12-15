"""Captioned LoRA recipes for SANA, SANA Sprint, Z-Image and PixArt checkpoints.

The project-local snapshot manifest is the source of model identity. SANA
predicts noise-minus-clean at scheduler time; Z-Image uses reverse time and
opposite velocity. PixArt uses DDPM epsilon prediction and a separate residual
loader because its pipeline lacks a PEFT loader. Training can stream frozen
dense weights from host RAM without inference offload hooks.
"""
from __future__ import annotations

import gc
import inspect
import json
import random
import re

from PIL import Image, ImageOps

from .errors import UpscaleError
from . import training_checkpoint, training_cache
from . import linear_lora, sprint_training, turbo_training, training_memory, sd35

SANA_MODELS = ("sana-0.6b-512", "sana-1-5-1.6b", "sana-1-5-4.8b")
Z_IMAGE = "z-image-base-diffusers"
Z_MODELS = (Z_IMAGE, turbo_training.MODEL)
PIXART_MODELS = ("pixart-alpha-512-diffusers", "pixart-sigma-diffusers")
SPRINT_MODELS = sprint_training.SPRINT_MODELS
RESIDUAL_MODELS = (*PIXART_MODELS, *SPRINT_MODELS, turbo_training.MODEL, sd35.MODEL)
SPECIAL_TRAINABLE = (*SANA_MODELS, *Z_MODELS, *PIXART_MODELS, *SPRINT_MODELS, sd35.MODEL)
FORMAT = "rastermoves-special-lora-v1"


def special_identity(model, cache_dir=None, *, offline=True, cancel=lambda: None):
    from .downloads import Downloader
    from .special_diffusion import SPECIAL, _manifest

    if model not in SPECIAL_TRAINABLE:
        raise UpscaleError(f"No supported special image trainer for {model}.")
    dl = Downloader(cache_dir, offline=offline)
    cancel()
    record = _manifest(SPECIAL[model], dl.root, dl.offline)
    cancel()
    return {"family": model, "mode": "generate", "repo_id": record["repo"],
            "revision": record["revision"]}


def supports_training(model, mode):
    return (model in (*SANA_MODELS, *PIXART_MODELS, *SPRINT_MODELS, sd35.MODEL) and mode == "generate") or (
        model in Z_MODELS and mode in {"generate", "edit", "repaint"})


def is_target(model, name):
    if model == sd35.MODEL:
        return sd35.is_target(name)
    if model in PIXART_MODELS:
        return bool(re.fullmatch(r"transformer_blocks\.\d+\.attn[12]\.to_(?:[qkv]|out\.0)", name))
    if model in (*SANA_MODELS, *SPRINT_MODELS):
        return bool(re.fullmatch(r"transformer_blocks\.\d+\.attn[12]\.to_[qkv]", name))
    if model in Z_MODELS:
        return bool(re.fullmatch(r"(?:layers|noise_refiner|context_refiner)\.\d+\.attention\.to_(?:[qkv]|out\.0)", name))
    return False


def inspect_special_header(reader, metadata):
    """Validate only header names, identity and matrix shapes, not tensor payloads."""
    model = metadata.get("rastermoves.special_model")
    if metadata.get("rastermoves.format") != FORMAT or model not in SPECIAL_TRAINABLE:
        raise UpscaleError("Unknown special image LoRA model or format.")
    try:
        target = json.loads(metadata["rastermoves.special_identity"])
        if (not isinstance(target, dict) or target.get("family") != model or target.get("mode") != "generate"
                or not isinstance(target.get("repo_id"), str)
                or (model == sd35.MODEL and target.get("repo_id") != sd35.REPO)
                or not re.fullmatch(r"[0-9a-f]{40}", target.get("revision", ""))):
            raise ValueError("incorrect identity")
    except (KeyError, TypeError, ValueError) as exc:
        raise UpscaleError("Invalid special image adapter base identity.") from exc
    keys, used, names = set(reader.keys()), set(), []
    for key in sorted(keys):
        if not key.startswith("transformer.") or not key.endswith(".lora_A.weight"):
            continue
        stem = key.removesuffix(".lora_A.weight")
        name = stem.removeprefix("transformer.")
        partner = stem + ".lora_B.weight"
        if not is_target(model, name) or partner not in keys:
            raise UpscaleError("Unsupported special image LoRA target or incomplete pair.")
        a, b = reader.get_slice(key).get_shape(), reader.get_slice(partner).get_shape()
        if len(a) != 2 or len(b) != 2 or not 1 <= a[0] <= 128 or a[0] != b[1] or min(a[1], b[0]) < 1:
            raise UpscaleError("Invalid special image LoRA matrix dimensions.")
        used.update((key, partner))
        names.append(name)
    if not names or keys != used:
        raise UpscaleError("Missing or unexpected special image LoRA tensors.")
    return model, names


def adapter_metadata(model, identity, trigger, steps):
    return {"rastermoves.format": FORMAT, "rastermoves.special_model": model,
            "rastermoves.special_identity": json.dumps(identity, sort_keys=True),
            "rastermoves.training_steps": str(steps),
            "rastermoves.trigger_words": json.dumps([trigger] if trigger else [])}


def load_special_adapters(pipe, model, selections, cache_dir, *, progress, cancel, torch, dtype):
    """Verify published dataset weights and load standard Diffusers/PEFT LoRAs.

    Adapters are not fused. Explicit names and independent finite weights retain
    the existing image workflow's multi-adapter semantics.
    """
    from safetensors import safe_open
    from safetensors.torch import load_file
    from .downloads import sha256_file
    from .training import resolve_trained_adapter, _adapter_record
    from .lora import validate_selections

    if not selections:
        return []
    validate_selections(selections)
    identity = special_identity(model, cache_dir, offline=True, cancel=cancel)
    records, adapter_names, weights = [], [], []
    wrappers = {}
    for i, selection in enumerate(selections, 1):
        cancel()
        path = resolve_trained_adapter(selection.name, cache_dir, family=model, mode="generate", verify_target=True)
        _, _, manifest = _adapter_record(selection.name, cache_dir)
        before = path.stat()
        digest = sha256_file(path, progress=lambda *_: cancel())
        if digest != manifest.get("adapter_sha256"):
            raise UpscaleError("Special image adapter checksum changed; retrain the dataset.")
        with safe_open(str(path), framework="pt", device="cpu") as reader:
            meta = reader.metadata() or {}
            family, names = inspect_special_header(reader, meta)
            if family != model or json.loads(meta["rastermoves.special_identity"]) != identity:
                raise UpscaleError("Special image adapter is for another pinned base.")
        state = load_file(str(path), device="cpu")
        after = path.stat()
        if path.is_symlink() or (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise UpscaleError("Special image adapter changed while loading.")
        if model in RESIDUAL_MODELS:
            if progress:
                progress(None, f"Loading {model} residual {selection.name} · weight {selection.weight:g}")
            linear_lora.apply_adapter(pipe.transformer, state, names, selection.weight, wrappers, torch, dtype,
                component="transformer", is_target=lambda name: is_target(model, name))
            records.append({"name": selection.name, "weight": selection.weight, "sha256": digest,
                            "family": model, "components": ["transformer"], "publisher_verified": False,
                            "target": identity})
            continue
        for name in names:
            try:
                projection = pipe.transformer.get_submodule(name)
                # PEFT may already have wrapped this projection for an earlier adapter.
                projection = projection.get_base_layer() if hasattr(projection, "get_base_layer") else projection
                a, b = (state[f"transformer.{name}.lora_{letter}.weight"] for letter in ("A", "B"))
                valid = (isinstance(projection, torch.nn.Linear) and a.shape[1] == projection.in_features
                         and b.shape[0] == projection.out_features and all(
                             tensor.is_floating_point() and torch.isfinite(tensor).all().item()
                             and torch.isfinite(tensor.to(dtype)).all().item() for tensor in (a, b)))
            except (AttributeError, KeyError) as exc:
                raise UpscaleError(f"Special image adapter projection not found: {name}") from exc
            if not valid:
                raise UpscaleError(f"Invalid special image adapter tensors: {name}")
        if progress:
            progress(None, f"Loading {selection.name} · weight {selection.weight:g}")
        adapter_name = f"rastermoves_special_{i}"
        # Load the checked tensor dictionary, not a path that could change after
        # verification. No arbitrary external adapter format or pickle fallback.
        pipe.load_lora_weights(state, adapter_name=adapter_name)
        if adapter_name not in pipe.get_list_adapters().get("transformer", ()):
            raise UpscaleError("Special image adapter was not loaded into the transformer.")
        records.append({"name": selection.name, "weight": selection.weight, "sha256": digest,
                        "adapter_name": adapter_name, "family": model, "components": ["transformer"],
                        "publisher_verified": False})
        adapter_names.append(adapter_name)
        weights.append(selection.weight)
    if adapter_names:
        pipe.set_adapters(adapter_names, adapter_weights=weights)
    return records


def _sana_prompt(pipe, text):
    # Match the inference pipeline's pinned prompt preprocessing rather than
    # inventing another caption template. Diffusers 0.38.0 exposes this default.
    instruction = inspect.signature(type(pipe).__call__).parameters["complex_human_instruction"].default
    return pipe.encode_prompt(text, device="cpu", do_classifier_free_guidance=False,
                              complex_human_instruction=instruction)


def encode_samples(pipe, items, options, torch, device, dtype, progress, cancel, trigger, *, sample_seeds=None):
    """Cache frozen caption features and architecture-specific latents on CPU."""
    if options.model == sd35.MODEL:
        return sd35.encode_samples(pipe, items, options, torch, device, dtype, progress, cancel, trigger,
                                   sample_seeds=sample_seeds)
    import numpy as np
    from .pipeline import _prepare

    z = options.model in Z_MODELS
    pixart = options.model in PIXART_MODELS
    sprint = options.model in SPRINT_MODELS
    encoder = pipe.text_encoder.requires_grad_(False).eval().to("cpu", dtype=dtype)
    text = []
    with torch.no_grad():
        for i, sample in enumerate(items, 1):
            cancel()
            with training_cache.sample_rng(torch, "cpu", sample_seeds, sample, phase="caption"):
                caption = sample.caption
                if trigger and trigger.casefold() not in caption.casefold():
                    caption = f"{trigger}, {caption}"
                progress(100 * (i - 1) / len(items), f"Encoding captions on CPU · {i}/{len(items)}")
                if z:
                    embeds, _ = pipe.encode_prompt(caption, device="cpu", do_classifier_free_guidance=False)
                    text.append(([e.detach().to(device="cpu", dtype=dtype) for e in embeds], None))
                elif pixart:
                    embeds, mask, _, _ = pipe.encode_prompt(caption, device="cpu",
                        do_classifier_free_guidance=False, clean_caption=False)
                    text.append((embeds.detach().to(device="cpu", dtype=dtype), mask.detach().cpu()))
                elif sprint:
                    embeds, mask = sprint_training.encode_prompt(pipe, caption)
                    text.append((embeds.detach().to(device="cpu", dtype=dtype), mask.detach().cpu()))
                else:
                    embeds, mask, _, _ = _sana_prompt(pipe, caption)
                    text.append((embeds.detach().to(device="cpu", dtype=dtype), mask.detach().cpu()))
    # Keep the large text encoder out of VRAM entirely (especially Qwen3).
    del encoder
    vae = pipe.vae.requires_grad_(False).eval()
    vae_dtype = torch.float32 if z or pixart else dtype
    vae.to(device, dtype=vae_dtype)
    if callable(getattr(vae, "enable_tiling", None)):
        vae.enable_tiling()
    result = []
    try:
        with torch.no_grad():
            for i, (sample, (embeds, mask)) in enumerate(zip(items, text), 1):
                cancel()
                progress(100 * (i - 1) / len(items), f"Encoding image latents · {i}/{len(items)}")
                with training_cache.sample_rng(torch, device, sample_seeds, sample):
                    with Image.open(sample.path) as opened:
                        color, _, _ = _prepare(opened)
                    crop = ImageOps.fit(color.convert("RGB"), (options.resolution, options.resolution), Image.Resampling.LANCZOS)
                    pixels = torch.from_numpy(np.array(crop, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None].to(device, vae_dtype)
                    encoded = vae.encode(pixels)
                    if z:
                        clean = (encoded.latent_dist.mode() - vae.config.shift_factor) * vae.config.scaling_factor
                    elif pixart:
                        clean = encoded.latent_dist.mode() * vae.config.scaling_factor
                    else:
                        clean = encoded.latent * vae.config.scaling_factor
                    if not torch.isfinite(clean).all().item():
                        raise UpscaleError("Non-finite image latents; the VAE or training precision is incompatible.")
                    result.append((clean.detach().to(device="cpu", dtype=dtype), embeds, mask))
    finally:
        vae.to("cpu")
        torch.cuda.empty_cache()
    return result


def predict_flow(transformer, model, noisy, sigma, embeds, mask, torch):
    """Map the shared continuous flow variable into each denoiser's convention."""
    if model in Z_MODELS:
        return turbo_training.predict_velocity(transformer, noisy, sigma, embeds, torch)
    return transformer(hidden_states=noisy, encoder_hidden_states=embeds,
                       encoder_attention_mask=mask,
                       timestep=sigma * 1000 * transformer.config.timestep_scale,
                       return_dict=False)[0]


def optimize_special(transformer, data, parameters, options, torch, device, dtype, generator, progress, cancel,
                     *, sd35_grid=None):
    """Real rectified flow optimization on cached latents; rank=alpha PEFT weights."""
    from . import training_batch, training_schedule
    batch_size = training_batch.size(options)
    optimizer = torch.optim.AdamW(parameters, lr=options.learning_rate, weight_decay=0.01)
    order = list(range(len(data)))
    rng = random.Random(options.seed)
    is_sd35 = options.model == sd35.MODEL
    if is_sd35:
        if sd35_grid is None:
            raise UpscaleError("SD3.5 requires the pinned training timestep grid.")
        sd35_grid = sd35_grid.to(device=device, dtype=torch.float32)
    resume = training_checkpoint.begin(transformer, optimizer, parameters, options, rng, order, generator,
        torch, device, dtype, sd35.OBJECTIVE if is_sd35 else "special-flow-v1", progress)
    for step in range(resume.step, options.steps):
        optimizer.zero_grad(set_to_none=True)
        batch_loss = 0.0
        for sample in training_batch.samples(data, order, rng, step, batch_size, cancel):
            clean, embeds, mask = sample
            clean = clean.to(device=device, dtype=dtype)
            embeds = [e.to(device=device, dtype=dtype) for e in embeds] if isinstance(embeds, list) else embeds.to(device=device, dtype=dtype)
            mask = mask.to(device) if mask is not None else None
            # Use FP32 times and interpolation; endpoints excluded. Uniform sigma
            # is a valid flow objective and does not depend on an inference solver.
            if is_sd35:
                timestep, sigma = sd35.draw_time(sd35_grid, generator, torch, device, clean.shape[0])
            else:
                sigma = torch.rand((clean.shape[0],), generator=generator, device=device, dtype=torch.float32).clamp(0.001, 0.999)
            noise = torch.randn(clean.shape, generator=generator, device=device, dtype=torch.float32)
            scale = sigma.view(-1, 1, 1, 1)
            noisy = ((1 - scale) * clean.float() + scale * noise).to(dtype)
            target = noise - clean.float()

            with torch.autocast(device_type="cuda", dtype=dtype, enabled=str(device).startswith("cuda") and dtype == torch.bfloat16):
                if is_sd35:
                    if mask is None:
                        raise UpscaleError("SD3.5 requires pooled CLIP conditioning.")
                    prediction = sd35.predict(transformer, noisy, timestep, embeds, mask.to(dtype))
                else:
                    prediction = predict_flow(transformer, options.model, noisy, sigma, embeds, mask, torch)
                if prediction.shape != target.shape:
                    raise UpscaleError("Unexpected special image training prediction shape.")
                loss = torch.nn.functional.mse_loss(prediction.float(), target)
            if not torch.isfinite(loss).item():
                raise UpscaleError("Non-finite special image training loss; lower rank/resolution or learning rate.")
            training_batch.mean_contribution(loss, batch_size).backward()
            batch_loss += loss.item()
            del loss, prediction
        grad = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        if not torch.isfinite(grad).item():
            raise UpscaleError("Non-finite special image training gradients.")
        cancel()
        lr = training_schedule.apply(optimizer, options, step)
        optimizer.step()
        resume.commit(step + 1, cancel=cancel)
        progress(100 * (step + 1) / options.steps, f"Training LoRA · {step + 1}/{options.steps} · batch {batch_size} · lr {lr:.6g} · loss {batch_loss / batch_size:.5f}")
    return options.steps


def predict_pixart(transformer, noisy, timesteps, embeds, mask):
    """Only epsilon is used by the pinned DPM-Solver inference recipes.

    The publisher's 4-channel latents have an 8-channel prediction (epsilon +
    variance). Do not train the variance half against a made-up noise target.
    Both selected checkpoints lack additional resolution/aspect conditioning.
    """
    prediction = transformer(hidden_states=noisy, encoder_hidden_states=embeds,
        encoder_attention_mask=mask, timestep=timesteps,
        added_cond_kwargs={"resolution": None, "aspect_ratio": None}, return_dict=False)[0]
    expected = (noisy.shape[0], 2 * noisy.shape[1], *noisy.shape[2:])
    if tuple(prediction.shape) != expected:
        raise UpscaleError("PixArt prediction must contain epsilon and variance channels.")
    return prediction[:, :noisy.shape[1]]


def optimize_pixart(transformer, scheduler, data, parameters, options, torch, device, dtype,
                    generator, progress, cancel):
    if scheduler.config.prediction_type != "epsilon":
        raise UpscaleError("PixArt requires an epsilon-prediction training scheduler.")
    from . import training_batch, training_schedule
    batch_size = training_batch.size(options)
    optimizer = torch.optim.AdamW(parameters, lr=options.learning_rate, weight_decay=0.01)
    order = list(range(len(data)))
    rng = random.Random(options.seed)
    resume = training_checkpoint.begin(transformer, optimizer, parameters, options, rng, order, generator,
        torch, device, dtype, "pixart-epsilon-v1", progress)
    for step in range(resume.step, options.steps):
        optimizer.zero_grad(set_to_none=True)
        batch_loss = 0.0
        for sample in training_batch.samples(data, order, rng, step, batch_size, cancel):
            clean, embeds, mask = sample
            clean = clean.to(device=device, dtype=torch.float32)
            embeds = embeds.to(device=device, dtype=dtype)
            mask = mask.to(device)
            timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (clean.shape[0],),
                generator=generator, device=device, dtype=torch.long)
            noise = torch.randn(clean.shape, generator=generator, device=device, dtype=torch.float32)
            noisy = scheduler.add_noise(clean, noise, timesteps).to(dtype)

            with torch.autocast(device_type="cuda", dtype=dtype,
                                enabled=str(device).startswith("cuda") and dtype == torch.bfloat16):
                prediction = predict_pixart(transformer, noisy, timesteps, embeds, mask)
                loss = torch.nn.functional.mse_loss(prediction.float(), noise)
            if not torch.isfinite(loss).item():
                raise UpscaleError("Non-finite PixArt epsilon loss.")
            training_batch.mean_contribution(loss, batch_size).backward()
            batch_loss += loss.item()
            del loss, prediction
        grad = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        if not torch.isfinite(grad).item():
            raise UpscaleError("Non-finite PixArt LoRA gradients.")
        cancel()
        lr = training_schedule.apply(optimizer, options, step)
        optimizer.step()
        resume.commit(step + 1, cancel=cancel)
        progress(100 * (step + 1) / options.steps, f"Training PixArt LoRA · {step + 1}/{options.steps} · batch {batch_size} · lr {lr:.6g} · loss {batch_loss / batch_size:.5f}")
    return options.steps


def train_special_lora(options, items, output, *, trigger, cache_dir, offline, progress, cancel):
    from .diffusion import _byte_progress, _hub_progress_class
    from .special_diffusion import SPECIAL, acquire_snapshot, load_snapshot_pipeline
    from .refinement.diffusers_backend import select_device, runtime_versions
    try:
        import torch
        import diffusers
        from peft import LoraConfig
        from peft.utils import get_peft_model_state_dict
        from safetensors.torch import save_file
    except (ImportError, RuntimeError, OSError) as exc:
        raise UpscaleError("Install a working CUDA rastermoves[refine] runtime with PEFT.") from exc

    options.validate()
    device, _ = select_device(torch, options.device, "fp32")
    if not device.startswith("cuda:"):
        raise UpscaleError("Special-image LoRA training requires CUDA.")
    with torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported():
            raise UpscaleError("Special-image training requires BF16-capable CUDA.")
    dtype = torch.bfloat16
    pipe = None
    try:
        identity = special_identity(options.model, cache_dir, offline=offline, cancel=cancel)
        root, inventory = acquire_snapshot(options.model, cache_dir, offline,
            status=lambda message: progress(None, message),
            byte_progress=lambda label, **kw: _byte_progress(progress, label, **kw),
            tqdm_class=_hub_progress_class, cancel=cancel)
        if (inventory.get("repo_id"), inventory.get("revision")) != (identity["repo_id"], identity["revision"]):
            raise UpscaleError("Pinned model snapshot changed during training preparation.")
        cancel()
        progress(None, f"Loading frozen {SPECIAL[options.model].label} on host · BF16")
        pipe = load_snapshot_pipeline(options.model, "generate", root, dtype, diffusers)
        # SANA DPMSolver checkpoints use flow prediction, never a DDPM target.
        if options.model in SANA_MODELS and pipe.scheduler.config.prediction_type != "flow_prediction":
            raise UpscaleError("SANA snapshot is not a flow-prediction checkpoint.")
        if options.model in Z_MODELS and type(pipe.scheduler).__name__ != "FlowMatchEulerDiscreteScheduler":
            raise UpscaleError("Z-Image snapshot is not a flow-matching checkpoint.")
        is_sd35 = options.model == sd35.MODEL
        sd35_grid = sd35.schedule_grid(pipe.scheduler, torch) if is_sd35 else None
        pixart = options.model in PIXART_MODELS
        sprint = options.model in SPRINT_MODELS
        turbo = options.model == turbo_training.MODEL
        if sprint:
            sprint_training.validate_pipeline(pipe)
        if turbo:
            transitions = turbo_training.training_transitions(pipe.scheduler, torch)
        if pixart:
            if pipe.scheduler.config.prediction_type != "epsilon":
                raise UpscaleError("PixArt snapshot is not an epsilon-prediction checkpoint.")
            scheduler = diffusers.DDPMScheduler.from_config(pipe.scheduler.config, variance_type="fixed_small")
        cancel()
        with torch.random.fork_rng(devices=[int(device.split(":")[1])]):
            torch.random.default_generator.manual_seed(options.seed)
            with torch.cuda.device(device):
                torch.cuda.manual_seed(options.seed)
            generator = torch.Generator(device=device).manual_seed(options.seed)
            denoiser = pipe.transformer.requires_grad_(False)
            targets = [name for name, layer in denoiser.named_modules()
                       if isinstance(layer, torch.nn.Linear) and is_target(options.model, name)]
            if not targets:
                raise UpscaleError("No compatible special-image attention projections found.")
            stream_names, memory = training_memory.plan(denoiser, options.model, targets, options.rank,
                torch, device, dtype, options.training_offload)
            progress(None, f"Training memory: {memory['training_offload']} · static lower bound "
                     f"{memory['minimum_static_bytes'] / 2**30:.2f} GiB plus activations; "
                     f"{memory['streamed_projections']} frozen projections streamed from host")
            data = training_checkpoint.prepare_data(
                lambda subset, seeds: encode_samples(pipe, subset, options, torch, device, dtype,
                    progress, cancel, trigger, sample_seeds=seeds),
                torch, progress, cancel, generator=generator, device=device, dtype=dtype,
                recipe="sd35-image-v1" if is_sd35 else "special-image-v2", items=items, seed=options.seed, trigger=trigger)
            if is_sd35:
                # Drop the three large encoders and VAE even on cache hits.
                pipe = None
                gc.collect()
                torch.cuda.empty_cache()
                stream_names, memory = training_memory.plan(denoiser, options.model, targets, options.rank,
                    torch, device, dtype, options.training_offload)
            cancel()
            use_residuals = bool(stream_names) or options.model in RESIDUAL_MODELS
            if stream_names:
                # Build the trainable FP32 leaves before moving anything to CUDA.
                # The non-streamed PEFT recipes use the same rank=alpha A/B keys,
                # so their exported adapters still load via the existing loader.
                denoiser.to(dtype=dtype)
                wrappers = linear_lora.install_trainable(denoiser, options.rank, torch,
                    is_target=lambda name: is_target(options.model, name))
                training_memory.install(denoiser, stream_names, wrappers, torch)
                progress(None, "Moving resident weights and FP32 adapters to CUDA; frozen dense masters stay on host")
                denoiser.to(device=device)
            else:
                progress(None, "Moving frozen denoiser to CUDA; encoder and VAE remain on host")
                denoiser.to(device, dtype=dtype)
                if use_residuals:
                    wrappers = linear_lora.install_trainable(denoiser, options.rank, torch,
                        is_target=lambda name: is_target(options.model, name))
                else:
                    denoiser.add_adapter(LoraConfig(r=options.rank, lora_alpha=options.rank,
                        init_lora_weights="gaussian", target_modules=targets))
            parameters = [p for p in denoiser.parameters() if p.requires_grad]
            if not parameters:
                raise UpscaleError("No trainable LoRA parameters were installed.")
            for p in parameters:
                p.data = p.data.float()
            torch.cuda.reset_peak_memory_stats(device)
            denoiser.enable_gradient_checkpointing()
            denoiser.train()
            if sprint:
                steps = sprint_training.optimize_sprint(denoiser, wrappers, data, parameters, options, torch, device,
                    dtype, generator, progress, cancel)
                state = linear_lora.export_adapters(wrappers, "transformer")
            elif turbo:
                steps = turbo_training.optimize_turbo(denoiser, wrappers, data, parameters, options, transitions,
                    torch, device, dtype, generator, progress, cancel)
                state = linear_lora.export_adapters(wrappers, "transformer")
            elif pixart:
                steps = optimize_pixart(denoiser, scheduler, data, parameters, options, torch, device,
                                        dtype, generator, progress, cancel)
                state = linear_lora.export_adapters(wrappers, "transformer")
            else:
                steps = optimize_special(denoiser, data, parameters, options, torch, device, dtype, generator, progress, cancel,
                                         sd35_grid=sd35_grid)
                state = (linear_lora.export_adapters(wrappers, "transformer") if use_residuals else
                         {f"transformer.{key}": value.detach().float().cpu().contiguous()
                          for key, value in get_peft_model_state_dict(denoiser).items()})
            cancel()
            if not state or not all(torch.isfinite(tensor).all().item() for tensor in state.values()):
                raise UpscaleError("Training did not produce finite LoRA tensors.")
            progress(None, "Saving learned attention adapter")
            metadata = adapter_metadata(options.model, identity, trigger, steps)
            if sprint:
                metadata["rastermoves.objective"] = sprint_training.OBJECTIVE
            elif turbo:
                metadata["rastermoves.objective"] = turbo_training.OBJECTIVE
            elif is_sd35:
                metadata["rastermoves.objective"] = sd35.OBJECTIVE
            save_file(state, str(output), metadata=metadata)
            report = {"base": inventory, "optimizer_steps": steps, "precision": "bf16", "device": device,
                      "runtime_versions": runtime_versions(), "trainable_parameters": sum(p.numel() for p in parameters),
                      "memory_preflight": memory, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)}
            if sprint:
                report["objective"] = sprint_training.objective_record()
            elif turbo:
                report["objective"] = turbo_training.objective_record(transitions)
            elif is_sd35:
                report["objective"] = {"name": sd35.OBJECTIVE, "training_grid_points": len(sd35_grid),
                                       "time_density": "logit-normal", "target": "noise-minus-clean"}
            return report
    except torch.cuda.OutOfMemoryError as exc:
        raise UpscaleError("Training exceeded CUDA memory. Try --training-offload linear, lower rank/resolution, a smaller model, or a larger GPU. Inference offload does not apply to training.") from exc
    finally:
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
