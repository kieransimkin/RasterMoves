# Generate, edit and repaint

These local, optional PyTorch/Diffusers workflows use the existing `refine` extra:

```sh
python -m pip install -e '.[refine,gui,torch]'
rastermoves doctor
```

| CLI command | Input | Diffusers workflow | Output |
|---|---|---|---|
| `generate` | Prompt | Text-to-image | New image |
| `edit` | Image + prompt | Full-frame img2img or Kontext/Klein reference-conditioned editing | Same dimensions as input |
| `repaint` | Image + mask + prompt | Dedicated nine-channel inpainting | Same dimensions as input; black mask pixels preserved |

Select `-m sd15` (default), `-m sdxl`, `-m flux1-dev-q5-k-s` (Generate/Edit), or
`-m flux1-kontext-dev-q5-k-s` (Edit only). The SD generation and edit commands reuse
exactly the base component revisions of `sd15-tile` and `sdxl-tile` without
loading ControlNet unless explicitly selected. Repaint selects separate inpainting checkpoints:

| Family | Repaint checkpoint (Hugging Face) | Pinned revision | Licence |
|---|---|---|---|
| SD1.5 | [stable-diffusion-v1-5/stable-diffusion-inpainting](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting) | `8a4288a76071f7280aedbdb3253bdb9e9d5d84bb` | CreativeML OpenRAIL-M |
| SDXL | [diffusers/stable-diffusion-xl-1.0-inpainting-0.1](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) | `115134f363124c53c7d878647567d04daf26e41e` | CreativeML OpenRAIL++-M |

Downloads are allowlisted, use only safetensors and pinned configs and remain in
`models/diffusion-hub`. The SD1.5 inpainting repository provides safetensors in
its fp16 variant; those weights are cast to the selected inference precision.
No downloaded Python, pickle checkpoint fallback or cloud inference is used.
The base model safety checker, where provided, remains active. Model component
terms apply separately from RasterMoves' own licence.

All three SD1.5/SDXL workflows can additionally load independently weighted
ControlNets and IP-Adapter image references. Klein Edit accepts additional
ordered references using its native image conditioning. See
[ControlNet and likeness inputs](CONDITIONING.md) for the catalogue, CLI/Python
contract, matching source geometry, preprocessing and memory policy. Existing
requests without conditioning retain their original pipelines and defaults.

## FLUX.1-dev GGUF Q5_K_S (CUDA)

Generate and Edit offer `flux1-dev-q5-k-s` / **FLUX.1 Dev · GGUF Q5_K_S**. This
is the city96 quantized FLUX.1-dev transformer, not a full pipeline file. It
uses the native Diffusers `FluxPipeline` or `FluxImg2ImgPipeline`, not llama.cpp.
Install/update the existing `refine` extra to obtain GGUF and SentencePiece.

```sh
python -m pip install -e '.[refine]'
rastermoves generate -m flux1-dev-q5-k-s --device cuda --width 768 --height 768 --prompt "A glass garden" -o flux.png
rastermoves edit input.png -m flux1-dev-q5-k-s --device cuda --strength 0.5 --prompt "A glass garden at dusk" -o flux-edit.png
```

The exact published [`flux1-dev-Q5_K_S.gguf`](https://huggingface.co/city96/FLUX.1-dev-gguf/blob/0578fc279c2080d4ea31909484512e2e1cdd8601/flux1-dev-Q5_K_S.gguf)
can be placed at the root of the active `models/checkpoints/` folder. Choose the
built-in FLUX entry (not `--checkpoint`, which selects full SD safetensors files).
Its byte size and publisher SHA-256 are checked; a wrong local file fails rather
than silently downloading a replacement. Otherwise the pinned GGUF downloads to
`models/diffusion-hub/`. Only the pinned official [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev/tree/45d95c497444bbaebe766e1528792fc9158c0c3a)
configs, scheduler, tokenizers, CLIP, two T5 shards and VAE are fetched separately;
no full-precision transformer shards are requested. Accept the official model
terms and authenticate with Hugging Face (`HF_TOKEN` or the Hub login) before
first use. Cached verified components can run offline. Model licence terms apply.

Q5_K_S alone is 8.29 GB (7.72 GiB); T5 alone adds about 9.52 GB on disk. Plan for
roughly 19 GB of downloads in total, plus cache/temporary space and substantial
system RAM. This is not an 8 GB fully resident GPU model. Auto selects NVIDIA
CUDA, BF16 compute, and leaf-level group offload (all four neural components);
keep `--offload auto` or `--offload group` on low-VRAM GPUs. Whole-model offload
or no offload require more VRAM. Sequential offload is rejected because the
Accelerate path can reconstruct GGUF parameters without their quantization type.
FLUX currently requires CUDA, with BF16 (auto) or explicit FP32 compute. It does
not silently fall back to CPU. The actual usable resolution and memory/speed
on any given GPU require live testing. Offload incurs PCIe transfers.

Default guidance is 3.5; a nonempty negative prompt enables true CFG at 2.0,
which adds a second denoising pass. Generate dimensions are multiples of 16;
Edit edge-pads to 16 then crops and preserves source dimensions/alpha. SD LoRAs
are incompatible. Dataset-trained FLUX adapters are supported through CUDA
Diffusers; arbitrary GGUF variants and third-party FLUX adapters are not.
Existing SD workflows keep their defaults. The output report
records the pinned GGUF SHA-256/quantization, auxiliary inventory, compute dtype,
actual offload mode and true CFG scale.

## FLUX.1 Kontext-dev GGUF Q5_K_S (Edit only)

Choose **Improve existing image → Edit**, select the source, and choose
`flux1-kontext-dev-q5-k-s`. Kontext [dev] is the local 12B instruction-based
editing model, not the hosted Pro/Max API or an ordinary img2img sampler. The
native Diffusers `FluxKontextPipeline` conditions on the reference image
and creates new latents; the prompt should describe the change and what to keep.
There is no denoise-strength slider or `--strength` option for this model. The
LoRA page accepts matching dataset-trained FLUX concept/style adapters. Repaint
and Generate do not offer this entry.

```sh
python -m pip install -e '.[refine]'
rastermoves edit input.png -m flux1-kontext-dev-q5-k-s --device cuda --prompt "Replace the blue car with a red car; preserve the background and camera angle" --seed 27 -o kontext.png
```

The exact [QuantStack Q5_K_S GGUF](https://huggingface.co/QuantStack/FLUX.1-Kontext-dev-GGUF/blob/3b11d70c676f5e015dd4b7c6fc2e60a0ccd15100/flux1-kontext-dev-Q5_K_S.gguf)
can be placed directly in `models/checkpoints/flux1-kontext-dev-Q5_K_S.gguf`.
Select the built-in Kontext ID, not `--checkpoint`. Its 8,276,616,480 bytes and
SHA-256 `2148f87a91a55513448551511021d36632cbd3307b4086306a8c08e22615798e`
are checked before loading. Otherwise the pinned file is downloaded; an incorrect
local file fails instead of being replaced or silently substituted with FLUX.1-dev.
The separate [official Kontext snapshot](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev/tree/5b73edc910e96f4bf9588a4708e2b9a6d0755123)
provides its own config, scheduler, tokenizers, CLIP, T5 and VAE. Accept the model
terms and authenticate before first use. Only these allowlisted auxiliary files
are fetched, not the full-precision Kontext transformer. Existing verified
Kontext files are reused offline. This version does not deduplicate auxiliary
files across the Dev and Kontext repositories, so allow separate cache space.
Both model weights are subject to the FLUX.1-dev licence. The separate BFL
Pixtral integrity-checker workflow is not included by this integration.

Defaults: 30 steps, guidance 2.5, CUDA BF16, and leaf-level group offload;
a nonempty negative prompt enables true CFG at 2.0. The input and output are
edge-padded to multiples of 16 (minimum 64 pixels), then cropped back to the
oriented source dimensions. Kontext's default automatic reference resizing and
1 MP output-area adjustment are overridden explicitly for this size-preserving
workflow. For best quality and lower memory usage, start with an image around
1 MP; very large or unusually small images are not quality/VRAM-qualified.
System RAM holds the offloaded weights and PCIe transfer overhead remains. The
report records the separate Kontext model/component pins, GGUF hash, reference
conditioning geometry, actual steps, resolved device/precision and offload.
Source alpha is restored; unlike Repaint, other source RGB pixels are not
guaranteed to stay unchanged. Use a saved result as the source for a later edit.

After populating the model cache, an opt-in offline CUDA smoke test is available
with `RASTERMOVES_KONTEXT_LIVE=1 python -m pytest -q tests/test_kontext.py -k pretrained_kontext_cuda`
(on PowerShell, set `$env:RASTERMOVES_KONTEXT_LIVE = "1"` first). It checks the
real output dimensions, device and transformer identity; it is not a visual
quality or minimum-VRAM benchmark.

## Schnell and Klein GGUF Q5_K_S

The following image-producing variants are available in Generate and Edit. Each
uses its own published Q5_K_S transformer, verified by SHA-256. None is a chat
or standalone language model. Schnell is ordinary image-to-image; Klein edits
use the image as a reference and accept instructions, without denoise strength.

| Model ID | Default steps | Guidance | Transformer file |
| --- | ---: | ---: | --- |
| `flux1-schnell-q5-k-s` | 4 | 0 (fixed) | `flux1-schnell-Q5_K_S.gguf` |
| `flux2-klein-4b-q5-k-s` | 4 | 1 (fixed) | `flux-2-klein-4b-Q5_K_S.gguf` |
| `flux2-klein-9b-q5-k-s` | 4 | 1 (fixed) | `flux-2-klein-9b-Q5_K_S.gguf` |
| `flux2-klein-base-4b-q5-k-s` | 50 | 4 | `flux-2-klein-base-4b-Q5_K_S.gguf` |
| `flux2-klein-base-9b-q5-k-s` | 50 | 4 | `flux-2-klein-base-9b-Q5_K_S.gguf` |
| `flux2-klein-9b-kv-q5-k-s` | 4 | 1 (fixed) | `Flux-2-Klein-9B-KV-Q5_K_S.gguf` |

Install the updated refinement dependencies (`pip install -e '.[refine]'`, or
use the GUI launcher). The runtime pin is Diffusers 0.38.0, with Transformers
>=4.57.1,<5. The old 0.35.2 runtime does not expose the required Klein pipelines.
The native `Flux2KleinPipeline` and `Flux2KleinKVPipeline` classes are used, not
FLUX.1 pipelines or a text LLM inference engine.

```sh
rastermoves generate -m flux1-schnell-q5-k-s --device cuda --prompt "A snowy observatory" -o schnell.png
rastermoves edit input.png -m flux2-klein-4b-q5-k-s --device cuda --prompt "Make the sky golden; keep the subject unchanged" -o klein.png
```

Choose a built-in model ID. Place its exact published GGUF in the project's
`models/checkpoints/` root to reuse a download. Otherwise RasterMoves fetches the
verified file from city96 (Schnell), unsloth (4B/9B and Base), or QuantStack (KV).
The official auxiliary snapshot is downloaded separately: CLIP/T5/VAE for
Schnell, Qwen3/VAE for Klein. Qwen3 is exclusively an internal prompt encoder.
Full-precision transformer weights are not requested. KV's official snapshot
revision is resolved once online and retained in the ignored project cache;
subsequent and offline runs use that immutable pin. Model access may require
accepting Hugging Face terms and authenticating via `HF_TOKEN`.

All these routes require NVIDIA CUDA and default to BF16 and layer-group CPU
offload. The GGUF transformer is only part of the memory footprint. The 9B
variants also need a large Qwen3 text encoder and appreciable host RAM and cache
space. 4B is the better starting point on memory-constrained GPUs. Offload and
quantization do not guarantee a particular GPU's VRAM or throughput target.
The 4B family and Schnell have Apache-2.0 model weights; check the official
9B variants' non-commercial terms before use. Each model has its own cache and
provenance. The references for the official repositories and exact GGUF files
are in `src/rastermoves/flux.py`.

Reference-conditioned edits retain the source output size and alpha, but Klein's
native pipeline may resize its conditioning image. Negative prompt text is not
accepted for these six models; Base uses configurable guidance. Matching
dataset-trained FLUX LoRAs use CUDA Diffusers. Third-party adapters, other GGUF
quantizations and arbitrary checkpoint formats remain outside this integration.
Live inference and VRAM performance require separate validation.

## Local checkpoints

Put complete SD1.5/SDXL `.safetensors` checkpoints in the active project's
`models/checkpoints/` directory (`--cache-dir` changes the parent). The wizard
lists compatible local models beside the built-ins, and its Refresh button rescans
without loading the weights. Four-channel checkpoints are offered for Generate/Edit;
nine-channel inpainting models are offered for Repaint. The CLI accepts
`--checkpoint "filename.safetensors"` or a relative path within that directory.
The model family is inferred; an explicit `--model` must match it.

The loader uses Diffusers `from_single_file` with standard pinned local config,
not a downloaded Python pipeline. It obtains only configuration/tokenizer files
and the pinned SD1.5 safety checker if missing; no built-in UNet, VAE or text
encoder weights are downloaded for the local model. Incomplete or incompatible
files fail rather than silently falling back. Offline mode requires those
ancillary files to be cached. Local checkpoint SHA-256, architecture, size and
config revision are recorded in output provenance. Strict checksum mode rejects
unmanifested local checkpoints. See [the checkpoint guide](../models/checkpoints/README.md)
for supported formats and examples.

## Local LoRA adapters

Use the `refine` extra (including PEFT 0.17.x). Place trusted standard Kohya or
Diffusers/PEFT SD1.5/SDXL `.safetensors` adapters under `models/lora/` in the active
project; subfolders are supported. The wizard creates this directory on first scan
and offers adapters after selecting either a built-in model or a local checkpoint.
Select multiple adapters in the list, then set each weight on the separate weights
page. With no selection, the weights page is skipped. Back/Refresh retains still
compatible selections and weights. Switching families removes incompatible choices.
No LoRA weights are downloaded or automatically activated.

Discovery examines safetensors headers, matching down/up pairs, cross-attention
input dimensions, second CLIP encoder targets and recognized architecture metadata.
An adapter targeting the input convolution must match the four- or nine-channel
pipeline. Ambiguous, mismatched, unsupported, or malformed files are reported as
skipped. Header compatibility is not a proof of all tensor shapes or target layers;
actual loading must succeed. Only standard named A/B or down/up tensor pairs are
supported; complete checkpoints, LoHa/LoKr/LyCORIS/DoRA, FLUX/SD3 and pickle files
are not offered. Some adapters without enough architecture evidence will be skipped.

```sh
rastermoves generate -m sdxl --lora style.safetensors 0.8 --lora lighting.safetensors 0.4 --prompt "A glass garden" -o garden.png
rastermoves edit input.png --checkpoint custom.safetensors --lora portraits/face.safetensors 0.7 --prompt "Portrait in soft lighting" -o edited.png
```

Each repeatable `--lora FILE WEIGHT` takes a relative filename and a finite float.
Default GUI weight is 1.0; weights are independent, not normalized, and zero means
no contribution. The loader uses Diffusers `load_lora_weights` with unique adapter
names and `set_adapters` before device placement/offload. It does not merge weights
into the checkpoint or retain adapters between runs. Selected file hashes, sizes,
weights, components and PEFT version are recorded in provenance. Existing progress
reports include validation, hashing, loading and activation. Local adapters require
no network; base or ancillary downloads retain their existing offline semantics.
The loader passes the selected file's explicit `weight_name` to Diffusers, which
requires it in local-only mode even when given the full file path.
Strict checksum mode rejects local LoRAs without publisher-pinned checksums, just
as it rejects unmanifested local checkpoints. Review each model's own licence.
All files under `models/lora/` remain ignored by Git.

## Examples

```sh
rastermoves generate -m sd15 --prompt "A copper observatory in a snowy forest" --width 768 --height 512 --seed 27 -o observatory.png
rastermoves edit observatory.png -m sd15 --prompt "An observatory in the same forest at sunset" --strength 0.55 --seed 27 -o sunset.png
rastermoves repaint sunset.png --mask mask.png -m sd15 --prompt "A cobalt blue telescope" --strength 0.85 -o telescope.png
rastermoves generate -m sdxl --prompt "A miniature glass garden" --device cuda --precision fp16 --offload model -o garden.png
```

`mask.png` must be an opaque grayscale or RGB image matching the oriented
source. Values of 128 or greater become white (regenerate), other values become
black (preserve). A black-only mask is rejected. The original RGB pixels outside
the mask and the original alpha channel are restored after inference. The GUI
also lets you paint or select a region directly over the image and saves that mask
in the run's output directory. This is hard-mask compositing, not feathering.

Commands expose `--negative-prompt` where supported, `--steps` and `--guidance` (model-specific defaults),
`--seed` (0), `--device`, `--precision`, `--offload`, `--offline`,
`--strict-checksums` and `--overwrite`. Ordinary img2img and repaint take `--strength`
(default 0.65 and 0.85 respectively); Kontext and Klein do not. Generation defaults to 512×512 for SD1.5
and 1024×1024 for SDXL/FLUX; explicit dimensions must be multiples of eight for SD or 16 for FLUX. The
existing global `--cache-dir` option precedes the subcommand. For example:

```sh
rastermoves --cache-dir ./models generate --offline --prompt "A glass garden" -o offline.png
```

Generate, Edit and Repaint separate output dimensions from inference dimensions.
Auto working resolution uses the model's recommended long edge (SD1.5: 512px,
SDXL: 1024px). Override with `--working-edge N` (64–4096, or 0 for Auto)
or the wizard's Working long edge field. Large images are reduced proportionally
and edge-padded to the model's alignment, with a minimum padded dimension of 64.
Small images retain their previous inference geometry. The cap includes padding.
For example, a 4000×3000 SDXL edit uses a 1024×768 working canvas by default;
the final PNG is resized to 4000×3000 using Lanczos. This is not neural upscaling
and cannot recover the detail discarded during working-image reduction.

Repaint on a large source crops around the full mask bounding box with context,
then reduces that region only if necessary. Disjoint selections share a region;
conservative mask reduction retains thin marks. After inference the result is
composited through the original full-resolution mask, preserving normalized RGB
pixels outside the selection and restoring the original alpha channel. A smaller
mask may therefore retain full source detail without processing the whole frame.

Source and output sizes are limited to 16384 pixels per axis and 64 Mi pixels;
working dimensions remain limited to 4096 pixels per axis. Only 8-bit still
inputs are accepted. Both sd.cpp and Diffusers use the same planner. The report
records source size, inference size, padded working size, working region, output
size, and whether Lanczos resampling was used. These are resolution budgets,
not measured GPU memory guarantees. The ordinary tiled upscaler, ControlNet
Tile refiner, and dedicated SeedVR2/SUPIR restoration limits are unchanged.
Training retains original images and resamples the selected crop directly into
its existing bounded training resolution without creating a large intermediate.
For SD, CUDA is preferred, then MPS, then CPU; automatic precision is FP16 on CUDA
and FP32 otherwise. CPU offload (`model` or `sequential`) is a CUDA-only option.
All FLUX GGUF models require CUDA and default to BF16 and group offload instead.
Use smaller dimensions or offload if a full frame does not fit. The GUI runs
inference in a worker and cancellation is cooperative between files and
sampling steps; it cannot interrupt a blocking model download immediately.

Output is a lossless PNG and `.png.json` report containing exact model revisions,
verified file hashes where available, prompts, settings, source/mask/result
hashes, runtime versions, resolved device and actual step counts. Seeds improve
repeatability on the same runtime but do not promise bitwise equality across
hardware. Output and report are separate atomic publications, not a single
filesystem transaction. Inputs are never deliberately overwritten.

## Desktop wizard

Open `rastermoves-gui` or `rastermoves gui`. The first screen asks **Improve
existing image or generate a new one**. Improve offers Upscale, Edit and Repaint.
Upscale guides you through source selection, models and the existing processing
settings, retaining the comparison view. Edit follows the full-frame img2img route:

1. Browse for a still image and check its preview and oriented dimensions.
2. Select SD1.5, SDXL or FLUX.1 Dev/Schnell img2img, FLUX.1 Kontext or FLUX.2 Klein instruction editing,
   or a compatible four-channel local SD checkpoint. Inpainting-only checkpoints
   are excluded. A removed selection must
   be explicitly replaced; it never silently falls back to downloading a built-in.
3. Select any compatible local LoRAs and set each independent weight (or skip).
4. Enter the desired edited image prompt, optional negative prompt and denoise
   strength for ordinary img2img. Kontext/Klein instead take an editing instruction and
   runs all requested steps without strength. The scrollable page displays any
   selected LoRA trigger words (SD models only) and settings. Lower img2img strength
   preserves more of the source; higher strength allows larger changes. Output size
   and alpha follow the oriented source.
5. Run and compare the original and the edited image side by side. The original
   file is not overwritten; the result and provenance are saved to a new folder.

Repaint follows a separate masked image-to-image route:

1. Browse for the source still image and confirm its preview and oriented dimensions.
2. Mark the area to replace using the mask editor. Brush strokes have an adjustable
   diameter in source pixels. Drag a rectangle or ellipse to select its interior, or
   trace a closed region with Freehand lasso (release to close it). Yellow outlines
   preview additions; cyan outlines preview subtraction. The red overlay shows the
   committed mask. Subtract/erase works with every tool. Select all, Invert, Clear,
   Undo and Redo apply to the whole mask, and Load mask accepts an existing opaque
   black/white image. Fit zoom and scrollable 100% zoom both map to the original
   pixels. Mask history retains up to 20 operations subject to a 64 MiB snapshot
   budget. Going Back preserves the mask and history; choosing a different source
   resets them. At least one selected pixel is required.
3. Choose a dedicated SD1.5/SDXL inpainting pipeline or a compatible nine-channel
   local checkpoint; four-channel checkpoints are excluded.
4. Select any compatible LoRAs and their independent weights. The same trigger-word
   panel, offline rules and local adapter loader are used as in Generate and Edit.
5. Describe the desired replacement, optionally enter a negative prompt, and set
   denoise strength (default 0.85), seed and runtime options on the scrollable page.
6. Run and compare the original and repainted image. `mask.png` is saved at the
   oriented source dimensions beside `result.png` and its provenance. Black-mask
   pixels are restored exactly in the normalized RGB image, and source alpha and
   dimensions are preserved. The original input is never overwritten.

Generate starts directly with model selection. All use the same pipeline, LoRA
discovery and loading contracts as the CLI. Use Back to change settings, Run again
for another saved attempt, or New workflow to return to the initial chooser.

## Progress and cancellation

The result page and CLI report the active operation, not a guessed overall
percentage. During first-use model preparation you can see the exact file
being requested, whether it was cached, how many files have been verified,
and SHA-256 verification bytes. Hugging Face Hub versions with the per-file
`tqdm_class` hook report transferred bytes, file percentage when the total is
known, transfer rate and estimated remaining time. Older supported Hub
versions explicitly report that byte-level transfer progress is unavailable;
file-count and verification progress still work. The Hub's metadata requests,
cache locks, pipeline deserialization, device transfers and VAE decoding do
not expose a reliable percentage and therefore use an indeterminate bar.
The GUI displays elapsed time and time since the last progress update even
during these blocking operations. Denoising uses the pipeline's actual
timestep count, including strength/scheduler adjustments, when available.
Cancellation is cooperative: SHA-256 checks and sampling check for cancellation
as they advance, while a blocking Hub transfer or runtime load may need to
finish before returning.

## Validation

The offline regression tests use a fake inference pipeline to verify argument
routing, full-frame geometry, mask preservation, cancellation, and output
provenance without downloading checkpoints. The GUI tests require a graphical
display (or Xvfb). Native package self-test checks imports for all six pipeline
classes. Full pretrained inference on each model and rebuilt native packages
must be qualified separately; offline tests do not establish model quality or
hardware memory requirements.

```sh
pytest -q tests/test_diffusion_workflows.py
xvfb-run -a pytest -q tests/test_diffusion_wizard.py
```
