"""Frozen-GGUF FLUX concept/style LoRAs, with a non-merging inference loader.

Diffusers' GGUF weights are not trainable PEFT parameters. Keep their bytes
frozen, use the differentiable native dequantize/linear path during training,
and add ordinary low-rank residual modules. Inference uses the original GGUF
linear implementation plus the same residuals; no dequantized checkpoint or
merged model is written. This is captioned-image flow matching, not paired
instruction-edit training or re-distillation.
"""
from __future__ import annotations

import json
import random
import re

from PIL import Image, ImageOps

from .errors import UpscaleError
from . import training_checkpoint, training_cache
from .flux import FLUX_MODELS, KLEIN_MODELS, KONTEXT_MODEL, flux_spec

FORMAT = "rastermoves-flux-lora-v1"
# Only projections actually invoked by the pinned Flux/Flux2 attention blocks.
# Klein's single-stream block uses a fused QKV/MLP input projection.
_TARGET = re.compile(r"(?:transformer_blocks|single_transformer_blocks)\.\d+\.attn\."
                     r"(?:to_q|to_k|to_v|add_q_proj|add_k_proj|add_v_proj|to_out(?:\.0)?|to_add_out|to_qkv_mlp_proj)\Z")
_PREFIX = "transformer."
_A = ".lora_A.weight"
_B = ".lora_B.weight"


def flux_lora_metadata(model, trigger="", **extra):
    return {"rastermoves.format": FORMAT, "rastermoves.flux_model": model,
            "rastermoves.gguf_sha256": flux_spec(model).gguf_sha256,
            "rastermoves.trigger_words": json.dumps([trigger] if trigger else []), **extra}


def inspect_flux_header(reader, metadata):
    """Validate metadata and paired matrix shapes without reading tensor data."""
    model = metadata.get("rastermoves.flux_model")
    if (metadata.get("rastermoves.format") != FORMAT or model not in FLUX_MODELS
            or metadata.get("rastermoves.gguf_sha256") != flux_spec(model).gguf_sha256):
        raise UpscaleError("FLUX LoRA does not identify the exact supported GGUF base.")
    keys = set(reader.keys())
    stems = set()
    for key in keys:
        if key.startswith(_PREFIX) and key.endswith(_A):
            name = key[len(_PREFIX):-len(_A)]
            if not _TARGET.fullmatch(name):
                raise UpscaleError(f"Unsupported FLUX LoRA projection: {name}")
            other = _PREFIX + name + _B
            if other not in keys:
                raise UpscaleError("Incomplete FLUX LoRA A/B pair.")
            a, b = reader.get_slice(key), reader.get_slice(other)
            ash, bsh = a.get_shape(), b.get_shape()
            if (len(ash) != 2 or len(bsh) != 2 or not 1 <= ash[0] <= 128
                    or ash[0] != bsh[1] or min(ash[1], bsh[0]) < 1
                    or a.get_dtype() not in {"F32", "F16", "BF16"}
                    or b.get_dtype() not in {"F32", "F16", "BF16"}):
                raise UpscaleError("Invalid FLUX LoRA rank, shape or dtype.")
            stems.add(name)
    if not stems or keys != {_PREFIX + name + suffix for name in stems for suffix in (_A, _B)}:
        raise UpscaleError("Unexpected or unpaired FLUX LoRA tensors.")
    return model, tuple(sorted(stems))


def _linear_wrapper(torch, base):
    # Keep the quantized base as a separate module. Down/up are ordinary leaf
    # Linear modules, so Diffusers' leaf-level group offload can move them too.
    class ResidualLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            self.pairs = torch.nn.ModuleList()
            self.scales = []
            self.in_features = base.in_features
            self.out_features = base.out_features

        @property
        def weight(self):
            return self.base.weight

        @property
        def bias(self):
            return self.base.bias

        def forward(self, inputs):
            result = self.base(inputs)
            for pair, scale in zip(self.pairs, self.scales):
                if scale:
                    delta = pair[1](pair[0](inputs.to(pair[0].weight.dtype)))
                    result = result + delta.to(result.dtype) * scale
            return result

    return ResidualLinear()


def _pair(torch, in_features, out_features, rank, device, dtype):
    return torch.nn.ModuleList([
        torch.nn.Linear(in_features, rank, bias=False, device=device, dtype=dtype),
        torch.nn.Linear(rank, out_features, bias=False, device=device, dtype=dtype),
    ])


def _replace(root, name, child):
    parent, _, attr = name.rpartition(".")
    setattr(root.get_submodule(parent), attr, child)


def install_trainable_loras(transformer, rank, torch):
    """Freeze every base parameter and create FP32 rank=alpha residuals."""
    transformer.requires_grad_(False)
    wrappers = {}
    for name, module in list(transformer.named_modules()):
        if _TARGET.fullmatch(name) and isinstance(module, torch.nn.Linear):
            wrapper = _linear_wrapper(torch, module)
            pair = _pair(torch, module.in_features, module.out_features, rank,
                         module.weight.device, torch.float32)
            torch.nn.init.normal_(pair[0].weight, std=1 / rank)
            torch.nn.init.zeros_(pair[1].weight)
            wrapper.pairs.append(pair)
            wrapper.scales.append(1.0)  # alpha / rank = 1
            _replace(transformer, name, wrapper)
            wrappers[name] = wrapper
    if not wrappers:
        raise UpscaleError("No supported FLUX attention projections found in the base transformer.")
    return wrappers


def export_loras(wrappers):
    state = {}
    for name, wrapper in wrappers.items():
        for suffix, layer in zip((_A, _B), wrapper.pairs[0]):
            state[_PREFIX + name + suffix] = layer.weight.detach().float().cpu().contiguous()
    return state


def apply_adapter_tensors(transformer, state, names, weight, wrappers, torch, dtype):
    """Attach a validated adapter; never merge into quantized base parameters."""
    # Validate all shapes before modifying the transformer.
    prepared = []
    for name in names:
        module = wrappers.get(name)
        if module is None:
            try:
                module = transformer.get_submodule(name)
            except AttributeError as exc:
                raise UpscaleError(f"Missing FLUX adapter target: {name}") from exc
            if not isinstance(module, torch.nn.Linear):
                raise UpscaleError(f"Invalid FLUX adapter target: {name}")
        a, b = (state[_PREFIX + name + suffix] for suffix in (_A, _B))
        if (tuple(a.shape) != (a.shape[0], module.in_features)
                or tuple(b.shape) != (module.out_features, a.shape[0])
                or not torch.isfinite(a).all().item() or not torch.isfinite(b).all().item()):
            raise UpscaleError(f"FLUX adapter tensors do not match {name}.")
        pair = _pair(torch, module.in_features, module.out_features, a.shape[0], module.weight.device, dtype)
        with torch.no_grad():
            pair[0].weight.copy_(a)
            pair[1].weight.copy_(b)
        pair.requires_grad_(False)
        prepared.append((name, module, pair))
    for name, module, pair in prepared:
        if name not in wrappers:
            wrappers[name] = _linear_wrapper(torch, module)
            _replace(transformer, name, wrappers[name])
        wrappers[name].pairs.append(pair)
        wrappers[name].scales.append(float(weight))


def load_flux_loras(pipe, model, items, *, cache_dir, status, hash_file, cancel, dtype):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    from .training import _adapter_record
    wrappers, records = {}, []
    for selection, info in items:
        cancel()
        if info.path.is_symlink():
            raise UpscaleError(f"FLUX adapter became a symlink: {info.name}")
        before = info.path.stat()
        status(f"Loading trained FLUX LoRA · {info.name} · weight {selection.weight:g}")
        digest = hash_file(info.path, info.name)
        # Revalidate the published digest after the potentially long base
        # download/load; the earlier selection check is not a file lock.
        _, published, manifest = _adapter_record(selection.name, cache_dir)
        if published != info.path or digest != manifest.get("adapter_sha256"):
            raise UpscaleError("Trained FLUX adapter checksum changed; retrain the dataset.")
        cancel()
        with safe_open(str(info.path), framework="pt", device="cpu") as reader:
            family, names = inspect_flux_header(reader, reader.metadata() or {})
        if family != model:
            raise UpscaleError("FLUX adapter was trained for a different GGUF base.")
        state = load_file(str(info.path), device="cpu")
        apply_adapter_tensors(pipe.transformer, state, names, selection.weight, wrappers, torch, dtype)
        after = info.path.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise UpscaleError("FLUX adapter changed while loading; retry.")
        records.append({"name": info.name, "family": family, "weight": selection.weight,
                        "sha256": digest, "size": before.st_size, "components": ["transformer"],
                        "format": FORMAT, "publisher_verified": False,
                        "trigger_words": list(info.trigger_words)})
        cancel()
    return records


def _caption_device(pipe, options, torch, device):
    encoders = [pipe.text_encoder] if options.model in KLEIN_MODELS else [pipe.text_encoder, pipe.text_encoder_2]
    free, _ = torch.cuda.mem_get_info(device)
    encoder_bytes = sum(p.numel() * p.element_size() for e in encoders for p in e.parameters())
    # Full T5/Qwen encoders can exceed an 8 GB card by themselves. CPU text
    # encoding is a deliberate one-time fallback, not CPU denoising/training.
    return device if free > encoder_bytes + 2 * 1024**3 else "cpu"


def _encode_samples(pipe, options, items, torch, device, dtype, generator, progress, cancel, trigger, *, sample_seeds=None, text_device=None):
    """Stage frozen text encoders and VAE; keep embeddings and latents in RAM."""
    import numpy as np
    from .pipeline import _prepare
    klein = options.model in KLEIN_MODELS
    encoders = [pipe.text_encoder] if klein else [pipe.text_encoder, pipe.text_encoder_2]
    if text_device is None:
        text_device = _caption_device(pipe, options, torch, device)
    embeddings = []
    progress(None, f"Caching frozen caption embeddings · {text_device}")
    for encoder in encoders:
        encoder.requires_grad_(False).eval().to(text_device)
    try:
        with torch.no_grad():
            for i, item in enumerate(items, 1):
                cancel()
                with training_cache.sample_rng(torch, text_device, sample_seeds, item, phase="caption"):
                    caption = item.caption
                    if trigger and trigger.casefold() not in caption.casefold():
                        caption = f"{trigger}, {caption}"
                    progress(100 * (i - 1) / len(items), f"Encoding caption {i}/{len(items)} · {text_device}")
                    kw = {"device": torch.device(text_device), "num_images_per_prompt": 1}
                    # Match Schnell's supported prompt length.
                    from .flux import SCHNELL_MODEL
                    if options.model == SCHNELL_MODEL:
                        kw["max_sequence_length"] = 256
                    out = pipe.encode_prompt(caption, **kw)
                    embeddings.append(tuple(v.detach().cpu() for v in out))
    finally:
        for encoder in encoders:
            encoder.to("cpu")
        torch.cuda.empty_cache()
    # VAE encoding is not backpropagated. A bounded crop avoids a giant
    # temporary for a panoramic source; originals and captions stay unchanged.
    vae = pipe.vae.requires_grad_(False).eval().to(device, dtype=torch.float32)
    if callable(getattr(vae, "enable_tiling", None)):
        vae.enable_tiling()
    data = []
    try:
        with torch.no_grad():
            for i, (item, encoded) in enumerate(zip(items, embeddings), 1):
                cancel()
                progress(100 * (i - 1) / len(items), f"Caching FLUX image latents · {i}/{len(items)}")
                with training_cache.sample_rng(torch, device, sample_seeds, item, generator) as sample_generator:
                    with Image.open(item.path) as opened:
                        color, _, _ = _prepare(opened)
                    crop = ImageOps.fit(color, (options.resolution, options.resolution), Image.Resampling.LANCZOS)
                    pixels = torch.from_numpy(np.array(crop, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None].to(device)
                    if klein:
                        # Flux2 uses patchified latents and the VAE's BN statistics,
                        # NOT Flux1's shift_factor/scaling_factor convention.
                        latent = pipe._encode_vae_image(pixels, sample_generator)
                        ids = pipe._prepare_latent_ids(latent)
                        clean = pipe._pack_latents(latent)
                        embed, text_ids = encoded
                        pooled = None
                    else:
                        latent = (vae.encode(pixels).latent_dist.sample(generator=sample_generator)
                                  - vae.config.shift_factor) * vae.config.scaling_factor
                        b, c, h, w = latent.shape
                        ids = pipe._prepare_latent_image_ids(b, h // 2, w // 2, device, dtype)
                        clean = pipe._pack_latents(latent, b, c, h, w)
                        embed, pooled, text_ids = encoded
                    data.append((clean.to(dtype).cpu(), embed, pooled, text_ids, ids.cpu()))
    finally:
        vae.to("cpu")
        torch.cuda.empty_cache()
    return data


def optimize_flow(transformer, data, parameters, options, torch, device, dtype, generator, progress, cancel):
    """Rectified flow: x_t=(1-t)x+t*epsilon; predict epsilon-x, not DDPM noise."""
    from . import training_batch, training_schedule
    batch_size = training_batch.size(options)
    optimizer = torch.optim.AdamW(parameters, lr=options.learning_rate, weight_decay=0.01)
    order = list(range(len(data)))
    rng = random.Random(options.seed)
    guidance_value = flux_spec(options.model).guidance
    resume = training_checkpoint.begin(transformer, optimizer, parameters, options, rng, order, generator,
        torch, device, dtype, "flux-flow-v1", progress)
    for step in range(resume.step, options.steps):
        optimizer.zero_grad(set_to_none=True)
        batch_loss = 0.0
        for sample in training_batch.samples(data, order, rng, step, batch_size, cancel):
            clean, embed, pooled, text_ids, image_ids = sample
            clean = clean.to(device, dtype)
            noise = torch.randn(clean.shape, device=device, dtype=dtype, generator=generator)
            t = torch.rand((clean.shape[0],), device=device, dtype=torch.float32, generator=generator)
            mix = t.to(dtype).view(-1, 1, 1)
            noisy = clean * (1 - mix) + noise * mix
            extra = {"pooled_projections": pooled.to(device, dtype)} if pooled is not None else {}
            guidance = torch.full_like(t, guidance_value).to(dtype) if transformer.config.guidance_embeds else None

            prediction = transformer(hidden_states=noisy, timestep=t.to(dtype), guidance=guidance,
                                     encoder_hidden_states=embed.to(device, dtype), txt_ids=text_ids.to(device),
                                     img_ids=image_ids.to(device), return_dict=False, **extra)[0]
            loss = torch.nn.functional.mse_loss(prediction.float(), (noise.float() - clean.float()))
            if not torch.isfinite(loss).item():
                raise UpscaleError("Non-finite FLUX training loss; lower the learning rate or use FP32.")
            training_batch.mean_contribution(loss, batch_size).backward()
            batch_loss += loss.item()
            del loss, prediction
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        if not torch.isfinite(norm).item():
            raise UpscaleError("Non-finite FLUX training gradients; lower the learning rate.")
        cancel()
        lr = training_schedule.apply(optimizer, options, step)
        optimizer.step()
        resume.commit(step + 1, cancel=cancel)
        progress(100 * (step + 1) / options.steps,
                 f"Training FLUX LoRA · {step + 1}/{options.steps} optimizer steps · batch {batch_size} · lr {lr:.6g} · loss {batch_loss / batch_size:.5f}")
    return options.steps


def train_flux_lora(options, items, output, *, trigger, cache_dir, offline, progress, cancel):
    from .diffusion import DiffusionOptions, download_pipeline, _byte_progress, _hub_progress_class
    from .flux import acquire_gguf, assemble_flux
    from . import flux_training_memory as memory
    from .refinement.diffusers_backend import select_device, runtime_versions
    try:
        import torch
        import diffusers
        from diffusers.quantizers.gguf.utils import GGUFLinear, GGUFParameter, dequantize_gguf_tensor
        from safetensors.torch import save_file
    except (ImportError, RuntimeError, OSError) as exc:
        raise UpscaleError("FLUX training requires CUDA and the existing rastermoves[refine] GGUF runtime.") from exc
    device, _ = select_device(torch, options.device, "fp32")
    with torch.cuda.device(device):
        bf16 = torch.cuda.is_bf16_supported()
    precision = ("bf16" if bf16 else "fp32") if options.precision == "auto" else options.precision
    if precision == "bf16" and not bf16:
        raise UpscaleError("FLUX BF16 training requires a BF16-capable CUDA device.")
    dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    spec = flux_spec(options.model)
    mode = "edit" if options.model == KONTEXT_MODEL else "generate"
    inference = DiffusionOptions(model=options.model, mode=mode, prompt="training")
    def cancelled():
        cancel()
        return False
    status = lambda text: progress(None, text)
    root, inventory = download_pipeline(inference, cache_dir=cache_dir, offline=offline,
                                        progress=progress, cancelled=cancelled)
    path, record, stamp = acquire_gguf(cache_dir, offline=offline, status=status,
                                       byte_progress=lambda label, **kw: _byte_progress(progress, label, **kw),
                                       tqdm_class=_hub_progress_class, cancel=cancel, model=options.model)
    pipe = assemble_flux(getattr(diffusers, spec.snapshot_class), diffusers, torch, root, path, stamp, dtype,
                         status=status, cancel=cancel, model=options.model)
    transformer = None
    try:
        transformer = pipe.transformer.requires_grad_(False)
        targets = tuple(name for name, module in transformer.named_modules()
                        if _TARGET.fullmatch(name) and isinstance(module, torch.nn.Linear))
        if not targets:
            raise UpscaleError("No supported FLUX attention projections found in the base transformer.")
        # Plan against actual packed tensors and logical dense shapes before
        # caching the dataset. Recheck placement after staging auxiliaries.
        quantized_names, dense_names, memory_report = memory.plan(
            transformer, targets, options.rank, torch, device, dtype, options.training_offload,
            GGUFLinear, GGUFParameter)
        status(f"FLUX training placement: {memory_report['training_offload']} · "
               f"streaming {memory_report['streamed_frozen_bytes'] / 2**30:.2f} GiB · "
               f"static estimate {memory_report['minimum_static_bytes'] / 2**30:.2f} GiB before activations")
        generator = torch.Generator(device=device).manual_seed(options.seed)
        with torch.random.fork_rng(devices=[int(device.split(":")[1])]):
            torch.random.default_generator.manual_seed(options.seed)
            text_device = _caption_device(pipe, options, torch, device)
            data = training_checkpoint.prepare_data(
                lambda subset, seeds: _encode_samples(pipe, options, subset, torch, device, dtype, generator,
                    progress, cancel, trigger, sample_seeds=seeds, text_device=text_device),
                torch, progress, cancel, generator=generator, device=device, dtype=dtype,
                recipe=f"flux-packed-image-v2-{text_device}", items=items, seed=options.seed, trigger=trigger)
            transformer = pipe.transformer
            # Release the auxiliary modules before allocating the training base.
            del pipe
            pipe = None
            cancel()
            quantized_names, dense_names, memory_report = memory.plan(
                transformer, targets, options.rank, torch, device, dtype, options.training_offload,
                GGUFLinear, GGUFParameter)
            status(f"Installing rank {options.rank} attention residuals · "
                   f"{memory_report['training_offload']} training offload")
            # Create FP32 adapters on CPU first. The streaming leaf retains its
            # packed master while the rest of the denoiser moves to CUDA.
            wrappers = install_trainable_loras(transformer, options.rank, torch)
            memory.install(transformer, quantized_names, dense_names, wrappers, torch,
                           GGUFLinear, GGUFParameter, dequantize_gguf_tensor)
            for module in transformer.modules():
                if isinstance(module, GGUFLinear):
                    # Remaining resident GGUF projections use the differentiable
                    # native path, never an inference-only fused CUDA kernel.
                    module.forward = module.forward_native
            torch.cuda.reset_peak_memory_stats(device)
            transformer.to(device=device)  # Never cast quantized parameter bytes.
            parameters = [p for p in transformer.parameters() if p.requires_grad]
            transformer.enable_gradient_checkpointing()
            transformer.train()
            steps = optimize_flow(transformer, data, parameters, options, torch, device, dtype,
                                  generator, progress, cancel)
            cancel()
            memory_report.update(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                                 peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device))
            status("Saving FLUX attention LoRA (base GGUF remains unchanged)")
            save_file(export_loras(wrappers), str(output), metadata=flux_lora_metadata(
                options.model, trigger, **{"rastermoves.training_steps": str(steps)}))
            return {"base": inventory, "transformer": record, "optimizer_steps": steps,
                    "precision": precision, "device": device, "objective": "captioned rectified flow",
                    "runtime_versions": runtime_versions(), "trainable_parameters": sum(p.numel() for p in parameters),
                    "training_memory": memory_report}
    except torch.OutOfMemoryError as exc:
        raise UpscaleError("FLUX training ran out of VRAM. Try --training-offload linear, lower resolution/rank or Klein Base 4B. Streaming reduces frozen weight residency but does not bound activations or dequantization workspace.") from exc
    finally:
        del pipe, transformer
        torch.cuda.empty_cache()
