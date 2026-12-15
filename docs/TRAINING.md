# Captioned datasets and LoRA training

The Training branch of the desktop workflow and the `rastermoves training` CLI
share the same dataset store and trainer. The first supported recipes are SD1.5
and SDXL UNet-attention LoRAs, including trusted four-channel local checkpoints
and separate nine-channel inpainting checkpoints. Generate and Edit share the
same base-model run; Repaint uses its own run with synthetic rectangular masks.
FLUX.1 Dev, Schnell and Kontext, plus FLUX.2 Klein 4B/9B, Base 4B/9B and
9B KV have a separate frozen-GGUF attention LoRA trainer. Kontext supports
Edit only; other FLUX.1/2 entries support Generate and Edit. These train concepts
and styles from captioned images, not paired instruction edits or masks.
Wan 2.1 1.3B and LTX 2B v0.9.5 use video flow-matching LoRAs; AnimateDiff-Lightning
uses a spatial appearance LoRA on the frozen SD1.5 + Lightning motion model.
Choose Generate in Training; these reuse the exact same dataset folders. See
[video training and generation](VIDEO_GENERATION.md#train-from-an-existing-dataset).
SANA 600M (512px), SANA 1.5 1.6B/4.8B and Z-Image Base (Diffusers) also have
captioned attention LoRA training. Z-Image reuses its concept/style adapter in
Generate, Edit and Repaint; this is not paired-edit or mask-specific training.
SANA supports Generate. PixArt Alpha 512 and Sigma 1024 now also support Generate
with captioned LoRAs on the explicit Diffusers recipes. SANA Sprint 600M and 1.6B
now offer experimental consistency-aware captioned LoRAs. Z-Image Turbo also
supports experimental schedule-aware concept/style LoRAs. SDXL Lightning 2/4/8-step
Diffusers recipes support experimental schedule-aware attention LoRAs. SD3.5
Medium supports captioned joint-attention LoRAs on a separate Diffusers recipe.
FLUX.3, FLUX Fill,
native-only recipes and restoration models still need appropriate trainers or
compatible adapter routes.
Full-weight fine-tuning and other methods are not implemented in this milestone.

## SD3.5 Medium: flow-matching LoRAs

Use the Generate-only `sd35-medium-diffusers` recipe. It loads the official
[Stability AI snapshot](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium)
with all three frozen text encoders, the VAE and the 24-block MMDiT-X transformer.
Accept the model terms and authenticate with Hugging Face before the first
online run. RasterMoves does not accept terms on your behalf. The existing
native checkpoint recipe is separate and does not load these trained adapters.

```sh
rastermoves training run portraits -m sd35-medium-diffusers --steps 10 --rank 4 --resolution 256 --training-offload linear
rastermoves generate -m sd35-medium-diffusers --dataset portraits 0.7 --prompt "myportrait in a garden" -o sd35.png
```

The first online access pins a publisher snapshot and its file checksums.
Only the complete default Diffusers component set is acquired, not duplicate
precision variants or the original single-file checkpoint. Config and T5 shard
inventory checks reject incompatible model layouts. The two CLIP encoders and
T5-XXL encode captions on CPU with a 256-token T5 limit. The pooled CLIP features
are passed separately to MMDiT-X. VAE posteriors are sampled with per-sample RNG,
then shifted/scaled using the VAE configuration. Training samples a logit-normal
index into the original shifted FlowMatch Euler training grid and minimizes
MSE against noise-minus-clean (without EDM output preconditioning or extra loss
weighting). Joint image/text and dual self-attention projection LoRAs are FP32;
base weights remain frozen. Eligible attention, MLP and modulation linears can
stream from host RAM with the existing autograd path. The three encoders and VAE
are released before optimizer work, including on encoded-cache hits.

The model uses the same recovery, continuation, incremental cache, preview,
gradient accumulation and LR schedule contracts. Inference uses independent
weighted residuals on the exact pinned transformer, not merged weights. The
initial inference settings are 40 steps and guidance 4.5, with sequential CUDA
offload by default. This is standard CFG rather than the optional publisher
skip-layer-guidance recipe. BF16 CUDA training is required; start at 256–512px
and rank 4–8. Neither 8 GB GPU fit nor 32 GB host fit, speed or trained image
quality is qualified. The gated model files have not been loaded in offline tests.

See the [pinned SD3 LoRA example](https://github.com/huggingface/diffusers/blob/v0.38.0/examples/dreambooth/train_dreambooth_lora_sd3.py).

## SDXL Lightning: experimental few-step LoRAs

Select `sdxl-lightning-2step-diffusers`, `sdxl-lightning-4step-diffusers` or
`sdxl-lightning-8step-diffusers`. Each Generate-only recipe uses its exact
publisher UNet safetensors SHA-256 at the pinned ByteDance snapshot and the
existing pinned SDXL Base CLIP encoders, VAE and configuration. It does not
download the replaced ordinary SDXL UNet. The original `sdxl-lightning-Nstep`
native all-in-one checkpoint routes are unchanged and cannot load these adapters.

```sh
rastermoves training run portraits -m sdxl-lightning-4step-diffusers --steps 10 --rank 4 --resolution 256 --learning-rate 0.00005 --training-offload linear
rastermoves generate -m sdxl-lightning-4step-diffusers --dataset portraits 0.7 --prompt "myportrait in a garden" --steps 4 --guidance 0 -o lightning.png
```

Training samples the exact trailing Euler inference grid, scaling noisy latent
`x0 + sigma * noise` by `sqrt(1 + sigma^2)` as in the scheduler. The epsilon
MSE is supplemented by 0.2 times a normalized squared Euler-update deviation
from the same frozen UNet with all residuals suspended. No duplicate teacher
UNet is retained. This is an experimental regularized subject/style adaptation,
not the original progressive adversarial distillation. Few-step quality must be
checked on held-out prompts at the exact 2/4/8-step inference setting (guidance 0).
The 1-step x0-prediction checkpoint is not supported.

BF16 CUDA training supports automatic or forced frozen-linear streaming of
eligible UNet transformer attention/MLP projections. Convolutions and other
non-streamed weights remain resident. FP16/FP32 CUDA inference uses the
existing CPU offload controls. Start at 256px/rank 4; full pretrained CUDA fit,
throughput and quality are not yet qualified. Per-sample caches, optimizer
recovery, continuation, previews, gradient accumulation and LR schedules use
the shared training infrastructure. See the [publisher's model card](https://huggingface.co/ByteDance/SDXL-Lightning).

## SANA Sprint: experimental consistency-aware LoRAs

Select the existing `sana-sprint-0.6b` or `sana-sprint-1.6b` Generate recipe.
Reuse the same captioned image dataset and exact pinned checkpoint identity:

```sh
rastermoves training run portraits -m sana-sprint-0.6b --steps 10 --rank 8 --resolution 512 --learning-rate 0.00005
rastermoves generate -m sana-sprint-0.6b --dataset portraits 0.6 --prompt "myportrait in a garden" --steps 2 -o sprint.png
```

The existing frozen VAE and CPU caption cache are reused. Sprint requires
`SCMScheduler` with TrigFlow and embedded guidance; the training prompt encoder
uses the Sprint-specific two-value signature. The normalized latent path is
`x(t) = cos(t) * clean + sin(t) * noise`. With `u = sin(t)/(cos(t)+sin(t))`, the
network receives `x_FM = x(t)*sqrt(u*u+(1-u)*(1-u))`, time `u` and embedded
guidance 4.5 (scaled by the pinned model configuration). The SCM clean-endpoint
prediction simplifies to `x_FM - u * velocity`. No ordinary DDPM noise loss or
SANA 1.5 timestep scaling is applied.

Training samples angles from the one-to-four-step inference schedules, including
the initial pure-noise angle. The loss combines supervised clean endpoint MSE,
0.1 times the MSE against a detached lower-angle prediction on the same noise
path, and 0.05 times the MSE against the original frozen model at the high
angle. Temporarily suspending the residuals provides that frozen reference
without allocating a second denoiser. Only the high-angle student pass retains
a gradient graph. These fixed coefficients and the objective version are
recorded in the run inventory. This is a practical consistency-aware fine-tune,
**not** a recreation of the original continuous-time JVP and adversarial
distillation algorithm. It aims to limit degradation; it does not guarantee
preservation of the original one-step quality. Evaluate held-out prompts with
and without the adapter at 1, 2 and 4 steps, including a fixed seed.

The model continues to use the SCM sampler: two steps use the published
intermediate angle 1.3; one, three and four steps disable that special argument.
Inference accepts independent weights for multiple exact-model datasets.
Start with Sprint 600M at 256–512px and rank 8 on 8 GB CUDA; training takes
three forward passes per optimizer step and supports frozen-linear streaming.
No pretrained CUDA memory, speed or image-quality qualification has been run.
See [SANA-Sprint](https://hanlab.mit.edu/projects/sana-sprint) and the pinned
[Diffusers implementation](https://github.com/huggingface/diffusers/blob/v0.38.0/src/diffusers/pipelines/sana/pipeline_sana_sprint.py).

## Low-VRAM training

SANA, SANA Sprint, Z-Image Base/Turbo, PixArt, SD3.5 Medium, the eight
FLUX.1/2 GGUF recipes, SDXL Lightning and Wan/LTX/AnimateDiff support an
experimental training-specific
frozen-linear streaming path. `--training-offload auto`
is the default. It chooses the resident path when the static estimate fits
with heuristic activation headroom, otherwise it streams eligible frozen
linear projections from host RAM. Use `--training-offload none` for resident
training or `--training-offload linear` to force streaming. The desktop
Training wizard exposes the same setting. Other model families retain their
existing training paths; explicitly requesting `linear` for them is rejected.

```sh
rastermoves training run portraits -m z-image-turbo-diffusers --steps 10 --rank 4 --resolution 256 --learning-rate 0.00005 --training-offload linear
rastermoves training run portraits -m flux2-klein-base-4b-q5-k-s --steps 10 --rank 4 --resolution 256 --training-offload linear
rastermoves training run portraits -m wan21-1.3b --steps 10 --rank 4 --resolution 256 --video-frames 9 --training-offload linear
```

This is not inference offload. A training-only autograd linear function keeps
its frozen master on the CPU and materializes the current weight on the input
GPU for forward and for the input-gradient calculation during backward. No
full GPU weight is saved for backward. The FP32 trainable A/B LoRA matrices,
gradients and AdamW state remain on CUDA; non-streamed convolutions, embeddings,
normalization and other parameters also stay resident. Only eligible dense or
GGUF linear projections in the supported transformer blocks are streamed; tied
weights and hooked layers are excluded. Gradient checkpointing remains enabled.
FLUX copies the original packed bytes to CUDA without a dtype conversion,
reconstructs the quantization metadata, and dequantizes the current projection
with the pinned Diffusers decoder. The backward function saves the packed CPU
master rather than the dense GPU matrix, and repeats dequantization for input
gradients. Both FLUX attention and eligible feed-forward projections are
included, including Klein's fused QKV/MLP. Remaining resident GGUF projections
use the native differentiable path, not the optional inference-only fused kernel.
Video recipes stream eligible attention/MLP projections in Wan and LTX and
spatial/temporal transformers in AnimateDiff. The pretrained video weights
keep their original compute/storage precision, including Wan's sensitive
FP32 parameters. Temporal AnimateDiff weights remain frozen, and its saved
LoRAs still target spatial attention only. Video memory placement is checked
again after caption/latent preparation. The run records allocated and reserved
CUDA peaks during denoiser placement and optimization.
Adapters retain the existing rank=alpha tensor keys, pinned base identity and
weighted inference loaders; frozen base weights are never modified or exported.

Before caption encoding, the memory planner counts frozen parameters, buffers,
FP32 adapter weights/gradients/AdamW moments and the largest staged projection.
Auto compares the resident estimate plus up to 2 GiB heuristic headroom with
free CUDA memory. The completed run inventory records requested and selected
placement, the static lower bound, streamed bytes/projection count and peak
CUDA allocation through training (including denoiser placement for FLUX).
FLUX accounts separately for packed bytes, the largest logical dense matrix,
and the packed transfer plus its expansion. These figures
exclude some activation/workspace/allocator costs and are not a fit guarantee.
Host RAM, PCIe transfers and checkpoint recomputation can substantially slow
training. Start with 256px and a low rank; test actual memory and output quality
before long runs. No pretrained 8 GB fit or speed has been measured. CPU tests
compare outputs and gradients with resident training; FLUX also has synthetic
packed-weight tests and optional real Q5_K/Q8_0 decoder and CUDA tests. These
require the corresponding pinned runtime and hardware. Video tests cover
resident/streamed optimizer equivalence and optional tiny Diffusers denoisers.
SD1.5/SDXL image UNet training does not use this streaming path yet.

## Z-Image Turbo: experimental schedule-aware LoRAs

The existing `z-image-turbo-diffusers` recipe supports captioned subject/style
LoRAs. The frozen 6B BF16 denoiser alone exceeds 8 GB in resident mode.
Auto training offload can stream eligible frozen projections, but actual
8 GB fit remains unqualified. The native recipe does not load these adapters.

```sh
rastermoves training run portraits -m z-image-turbo-diffusers --steps 10 --rank 8 --resolution 512 --learning-rate 0.00005
rastermoves generate -m z-image-turbo-diffusers --dataset portraits 0.6 --prompt "myportrait in a garden" --steps 9 -o turbo.png
```

Training uses the exact pinned FlowMatchEulerDiscreteScheduler: static shift,
1000 training timestep convention, and the existing nine-node inference grid.
As in the official pipeline, the minimum sigma is zero; repeated zero-length
Euler updates are excluded. Z-Image's reversed normalized time and prediction
sign, frozen VAE shift/scale, and list-shaped text embeddings remain unchanged.
The objective is ordinary flow velocity MSE at sampled inference nodes plus
0.2 times the normalized squared deviation of the actual Euler update from
that of the frozen base. A detached base forward temporarily suspends the
same residuals, avoiding a second denoiser. The per-transition schedule and
objective version are recorded in the completed run. This is schedule-aware
regularization, not a reproduction of distribution-matching distillation or a
quality guarantee. Test held-out prompts at the original nine-step setting.

Before preparing the caption/latent cache and moving the denoiser to CUDA, the
[training memory planner](#low-vram-training) estimates resident or streamed
static memory. Inference CPU offload is not backpropagation offload. Start with
smaller SANA Sprint or PixArt models if memory is limited. The trained adapter
is checksum-bound to its
exact Turbo checkpoint and existing dataset run; Generate/Edit/Repaint share
subject/style weights, not paired-edit or masked-repaint training. The native
Turbo recipe and existing Base adapters remain independent.

See the [official Z-Image-Turbo model card](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)
and [pinned Diffusers scheduler](https://github.com/huggingface/diffusers/blob/v0.38.0/src/diffusers/schedulers/scheduling_flow_match_euler_discrete.py).

## SANA and Z-Image training

Use the existing dataset directly. No image or caption copies are needed:

```sh
rastermoves training run portraits -m sana-0.6b-512 --steps 10 --rank 8 --resolution 512
rastermoves generate -m sana-0.6b-512 --dataset portraits 0.8 --prompt "myportrait in a garden" -o sana.png
rastermoves training run portraits -m sana-1-5-1.6b --steps 600 --rank 8 --resolution 512
# On a larger GPU:
rastermoves training run portraits -m z-image-base-diffusers --steps 600 --rank 8 --resolution 512
rastermoves edit input.png -m z-image-base-diffusers --dataset portraits 0.8 --prompt "myportrait in a garden" -o edit.png
```

The four non-distilled recipes train FP32 LoRA A/B matrices with rank=alpha,
AdamW, BF16 CUDA, batch size one and gradient checkpointing. Frozen caption
encoders run on the CPU; their features and frozen VAE image latents are cached
in host RAM. SANA uses flow velocity `noise - clean` at the model's scaled
scheduler time. Z-Image uses reverse normalized time and negates the model's
prediction before the same loss, with its VAE shift/scaling and list-shaped
latents. Model revisions are pinned via the same verified snapshot manifests
used for inference. The standard paired safetensors are additionally bound to
the exact dataset run and model revision; arbitrary external special-image
adapters are not accepted. Multiple selected datasets retain independent weights.

On an 8 GB RTX 4060 Ti, start with SANA 600M or 1.6B at 256–512px/rank 8.
These are starting targets, not measured VRAM guarantees. The 4.8B SANA and
6B Z-Image denoisers alone exceed 8 GB in resident BF16 mode. Experimental
[frozen-linear streaming](#low-vram-training) lowers static GPU requirements,
but actual fit and throughput remain unqualified. Inference CPU offload is
not training offload.
The 600M recipe downloads default checkpoint files only (no duplicate FP16
variants); model files remain in `models/`. All training outputs remain in
`training/<dataset>/runs/`. See the upstream
[SANA example](https://github.com/huggingface/diffusers/blob/v0.38.0/examples/dreambooth/train_dreambooth_lora_sana.py)
and [Z-Image example](https://github.com/huggingface/diffusers/blob/v0.38.0/examples/dreambooth/train_dreambooth_lora_z_image.py).
Full pretrained CUDA training and inference quality require target hardware validation.

## PixArt training

Two compact PixArt text-to-image denoisers are available: Alpha 512 and Sigma 1024.
They are distinct from the native `pixart-sigma` recipe. Use the same dataset:

```sh
rastermoves training run portraits -m pixart-alpha-512-diffusers --steps 10 --rank 8 --resolution 512
rastermoves generate -m pixart-alpha-512-diffusers --dataset portraits 0.8 --prompt "myportrait in a garden" -o pixart.png
rastermoves training run portraits -m pixart-sigma-diffusers --steps 600 --rank 8 --resolution 512
rastermoves generate -m pixart-sigma-diffusers --dataset portraits 0.8 --prompt "myportrait in a garden" -o sigma.png
```

The official [Alpha](https://huggingface.co/PixArt-alpha/PixArt-XL-2-512x512) and
[Sigma](https://huggingface.co/PixArt-alpha/PixArt-Sigma-XL-2-1024-MS) snapshots use
DPM-Solver epsilon prediction with four-channel latents and eight output channels.
Training reconstructs the DDPM noise schedule from the pinned scheduler; only
its epsilon half is optimized. Variance channels are not trained to predict noise.
Frozen T5 captions and VAE latents are cached on host, and rank=alpha attention
residuals are trained with AdamW, BF16 compute and gradient checkpointing.
The same weighted residual implementation used for video models loads adapters
before inference offload. No full base weight changes or PEFT pipeline loader
are required for PixArt. The exact model revision and adapter checksum must match.

The T5 encoder dominates download and host memory. Default snapshots omit duplicate
precision variants; inference defaults to sequential CPU offload on CUDA because
BF16 T5-XXL is too large for 8 GB. Expect CPU caption preparation and offloading to
be slow. Start with 512px/rank 8 and a ten-step smoke test; smaller 256px training
is an option. 1024px activation memory, actual speed and quality remain unqualified
on 8 GB. Existing image/video datasets and previously trained weights are unchanged.

## Resumable training checkpoints

SD1.5/SDXL, SDXL Lightning, SD3.5 Medium, FLUX GGUF, SANA, SANA Sprint,
Z-Image Base/Turbo, PixArt and all three video trainers share a private optimizer recovery mechanism. It is on by
default: save at step zero (after encoding and adapter initialization), the
first successful optimizer step, every 25 steps and the final step. Use
`--checkpoint-every N` to change the interval, or `0` to disable recovery.

```sh
rastermoves training run portraits -m sana-0.6b-512 --steps 600 --checkpoint-every 10
rastermoves training runs portraits
rastermoves training resume portraits RUN_ID --offline
```

The desktop Training dialog exposes the interval and **Resume interrupted
run…**. Choose an incomplete run ID. Resume uses the original options, not
new hyperparameters or a new run ID. A dataset lock prevents overlapping
training and caption edits. A crash during a step can lose work since the
last committed optimizer boundary; cancellation during a completed step
saves that boundary when possible. An interruption before the initial
checkpoint has no resumable optimizer state.

Each recoverable run contains `checkpoint-state.safetensors` and
`checkpoint-cache.safetensors`. The cache stores the exact original encoded
latents, conditioning and masks. State stores named trainable parameters,
AdamW moments, completed steps, SD overflow attempts and GradScaler state,
sample order and local/global Python, Torch CPU, selected CUDA and explicit
Torch generator RNG state. The files use safetensors and JSON metadata, not
pickle. Writes replace the previous checkpoint atomically; tensor checksums
and the cache file digest detect corruption. They never contain a complete
pretrained denoiser. A recovery file is not a published LoRA.

Resume checks the full dataset fingerprint, exact pinned model identity,
original options, objective version, training parameter layout and runtime
versions/device/precision. Changes to these can require a new run. In
particular, SANA/Z-Image `auto` offload may select a different adapter layout
if available VRAM changes; keep the same training placement/environment.
Identical CPU continuation is tested, but exact reproducibility across GPU
kernels, driver changes and hardware is not guaranteed. Recovery may require
reloading base models; encoded samples are reused rather than re-encoded.

Only successful validation publishes `adapter.safetensors` and marks the
run complete. Private recovery files are removed after successful publication
(best-effort cleanup). Failed/cancelled/crashed runs retain their last valid
checkpoint. Large datasets can consume significant host RAM and disk space
for the encoded cache and atomic replacement. A corrupt checkpoint fails
closed; it is not automatically interpreted as an inference adapter.

## Periodic training previews

Previews are opt-in on new and continued runs for every supported trainer.
Choose an interval and a fixed prompt (prefer a held-out scene that uses the
activation phrase). With a blank prompt the first dataset caption and trigger
are used, which is a training-example preview, not an independent validation set.

```sh
rastermoves training run portraits -m flux2-klein-base-4b-q5-k-s --steps 600 --resolution 256 --rank 4 --training-offload linear --preview-every 100 --preview-prompt "myportrait walking through a garden"
rastermoves training continue portraits RUN_ID --steps 200 --preview-every 50 --preview-prompt "myportrait walking through a garden"
```

The desktop Training dialog has **Preview interval (0 = off)** and **Fixed
preview prompt (optional)**. The continued-training dialog also offers previews.
A resumed run retains its saved preview settings. Recovery must be enabled
(`--checkpoint-every` greater than zero). Previews run at positive multiples of
the requested interval and at the final optimizer step, including a final step
that is not a multiple. The fixed seed is the run seed; the size is 256x256;
video previews are nine frames. The catalogued inference step/guidance defaults
are retained, including distilled models. Generate-compatible models use text
conditioning; Kontext uses the first fixed dataset image as reference, and SD
inpainting uses that image with a fixed central mask. Images and masks used for
these conditional previews are retained next to the sample.

There is never a second denoiser intentionally resident on CUDA alongside the
trainer. A preview forces an atomic private optimizer checkpoint, unwinds the
training stack and uses the normal verified inference loaders in a context-local
scope with a temporary adapter containing only the checkpoint's learned A/B
weights. The private reference is not in the dataset's completed-run inventory
and cannot be resolved by ordinary callers. The snapshot is deleted after the
preview. The next segment restores the same optimizer, sample order, encoded
cache and random-number states. Inference uses local cached models only; FLUX
uses group offload and other image recipes use sequential offload. This incurs
model reload/transfer overhead, and actual peak VRAM and latency still require
qualification on the target GPU. Prefer a large preview interval on 8 GB and
explicit training placement if auto selection changes as memory availability
changes. No extra training step or optimizer update is made for a preview.

Each `training/NAME/runs/RUN_ID/previews/step-000100/` contains a committed
`preview.json`, a `sample.png` or `sample.mp4` and its inference report (video
also has `poster.png`). Receipts record step, cumulative step, model identity,
fixed prompt/seed, adapter digest and sample digest. The temporary preview
adapter reference in an inference report is intentionally not a published
adapter. Historical outputs remain available, but the discarded intermediate
weights are not recoverable after completion. A `training-preview` bitmap
notification includes run ID, model and optimizer step through the `moves`
service (VibeFlow); normal video frame notifications are also emitted. No
external upload is performed. Inference failure records a failed preview and
continues training; cancellation preserves the recovery checkpoint. On resume,
a missing preview at the saved boundary is attempted again, but an already
committed receipt is not overwritten or generated twice. No numerical quality
score or automated overfitting decision is implied by these visual samples.

## Continue training a completed adapter

Use this workflow to refine a finished LoRA, including after adding or
recaptioning images or clips in the same dataset. It works with all existing
training recipes, including streamed and resident denoisers. It is distinct
from `training resume`, which restores the exact optimizer state of an
interrupted run.

```sh
rastermoves training runs portraits
rastermoves training continue portraits RUN_ID --steps 200 --learning-rate 0.00005
```

The desktop Training dialog has **Continue completed adapter…**; select a
completed run and the number of additional steps. The CLI optionally overrides
the learning rate and recovery interval; model, base revision/checkpoint,
workflow, rank, resolution, video clip length, seed and placement settings are
inherited. The current dataset is fingerprinted and encoded anew. Revisions
and adapter SHA-256/size are verified before loading; a mismatched base,
missing tensor, different rank or incompatible projection inventory fails
closed. SD's exported Diffusers down/up names and the other trainers' A/B
names are mapped onto the existing trainable PEFT or residual parameters.
No weights are merged into the frozen denoiser.

The child has its own new run ID, fresh AdamW moments, original seed setting
and fresh sample order/noise sequence. The completed parent is never modified;
its original adapter reference remains usable. The child records the parent's
run ID, adapter SHA-256, inherited step count and method, and records the new
cumulative optimizer step count on completion. A continuation of a continuation
inherits the cumulative count. The usual private recovery snapshots (including
step zero after warm initialization) let you resume the child without reading
the parent again; the recovery identity includes its lineage. Set
`--checkpoint-every 0` to disable recovery for the new stage only. A failed or
cancelled child is never published. Completed runs from earlier versions can
be continued if their original adapter and exact base identity still validate.

Optimizer/RNG continuity across **completed** runs is intentionally not claimed:
those recovery files were deleted on successful publication. New training uses
fresh optimization, not an exact extension of the old optimizer trajectory.
The latest compatible completed run remains the default automatic dataset
selection; explicit older run references preserve reproducibility. Compare
held-out prompts before choosing a continuation over its parent.

## Reusable encoded training data

All current training recipes cache frozen caption embeddings, image/video latents
and associated masks/conditioning **per sample** in `training/<dataset>/encoded-cache/`.
The disposable, content-addressed files are independent of `runs/` and remain
available after publication. New and continued runs reuse them by default, even
with optimizer recovery disabled. Only missing/changed samples are encoded;
all misses share a single text-encoder/VAE staging pass. The original sorted
dataset order is preserved when assembling the training data.

```sh
rastermoves training run portraits -m sana-0.6b-512 --steps 600
rastermoves training import portraits another-image.png
# Caption the new image (if not imported with an adjacent caption), then train:
rastermoves training run portraits -m sana-0.6b-512 --steps 300 --rank 4 --learning-rate 0.00005
rastermoves training cache-info portraits
rastermoves training cache-clear portraits
```

`--encoded-cache reuse` is the default; `refresh` rebuilds the current samples
atomically per entry, and `off` skips shared caching entirely. The Training dialog
has the same selector. Resume and preview reload always use their exact private
per-run recovery cache, never the shared cache. Clearing shared data does not
remove recovery checkpoints, previews, images or published adapters.

Keys include the media SHA-256, filename, caption and trigger hashes, exact
model identity, model/workflow, resolution, frame count, seed, generator identity,
actual compute device/dtype, runtime versions and explicit encoding recipe version.
FLUX also binds the selected CPU/CUDA caption-encoder placement. LoRA rank,
learning-rate schedule, batch size, optimizer steps, preview settings and parent
run ID are not encoding inputs. Adding/deleting one sample does not invalidate
other samples. Recaptioning a sample rebuilds that sample's combined conditioning
and latent tuple (not separate caption-only and image-only caches). Changing the
trigger, base or encoding configuration invalidates all affected entries. The
actual sample list is checked against the dataset fingerprint, and the sources
and base are rechecked before publishing any new cache entries. Changes to the
encoder/preprocessing implementation require a recipe/schema version bump.

New runs use independently seeded caption and VAE streams per sample, with a
sample-specific seed for SD repaint masks. These streams leave the training
RNG untouched. Cache hits, partial hits, refresh and off use the same new encoding
contract. Earlier whole-dataset caches used sequential VAE sampling and cannot
be safely split into independent entries; the first new run rebuilds them.
`cache-info` labels those old entries `legacy-dataset`; `cache-clear` removes
both formats. Existing private recovery data and completed adapters are unchanged.
Identical results across different GPU kernels/hardware are not promised.

Entries contain only safetensors and JSON metadata, with per-tensor checksums;
corrupt samples are individually rebuilt and invalid paths rejected. Atomic
replacement and the dataset lock protect writes and deletion. A failure writing
an optional cache entry need not discard in-memory data; private recovery keeps
its original stricter checks. Old versions of changed samples remain disposable
until cleared. No cross-model sharing, automatic eviction or network upload is
performed. This avoids repeated encoder/VAE compute, not loading the base model
or holding encoded training data in host RAM. Cache files can consume substantial
disk space, especially video; keep them under the ignored training dataset.

## Gradient accumulation and effective batch size

All existing image and video training recipes accept `--gradient-accumulation N`
(or `--effective-batch-size N`), with N from 1 to 64, default 1. The desktop
Training dialog exposes **Effective batch size (1–64)**. The physical batch
remains one cached image or clip; the trainer backpropagates each sample's mean
loss divided by N before clipping gradients and making a single AdamW update.
Different-length video clips contribute equally per sample, not per frame or
latent element. The sample stream reshuffles at dataset epoch boundaries, even
inside an accumulation group; no trailing samples are dropped.

```sh
rastermoves training run portraits -m flux2-klein-base-4b-q5-k-s --steps 100 --gradient-accumulation 4 --rank 8 --resolution 256 --training-offload linear
rastermoves training continue portraits RUN_ID --steps 100 --effective-batch-size 8
```

The first command performs 100 optimizer updates using 400 sample evaluations.
Larger groups take proportionally more forward/backward work per update. They
do not concatenate images or clips or retain all their autograd graphs. Peak
activation memory still depends on the individual sample, and gradients,
optimizer state and frozen weights must fit; this is not an 8 GB fit guarantee.
The learning rate follows its configured schedule per optimizer update, not per
microbatch. Loss reporting averages all microbatch losses (including Sprint/Turbo
component losses).

Checkpoints, previews, continuation lineage and progress count successful
optimizer updates. SD FP16 overflow discards the entire group's gradients and
retries using the reduced scale; skipped attempts do not advance the successful
step counter. Recovery stores the attempt cursor, sample permutation and RNG
state at complete boundaries. If interrupted midway through an accumulation
group, uncommitted gradients are discarded and that group is replayed from the
last saved boundary. Old recovery manifests without a batch setting are treated
as batch one without rewriting their checksum-bound options. New runs persist
the batch size in `run.json`; a completed adapter's new continuation stage may
change it, but resuming an interrupted run may not. Batch changes do not change
the shared encoded-cache key. No model weights are merged or overwritten.

## Learning-rate schedules and warmup

All current image and video trainers support `--lr-schedule constant|linear|cosine`,
`--warmup-steps N` and `--min-lr-ratio R`. Use `--learning-rate` for the base/peak
learning rate. The defaults (`constant`, `0`, `0.1`) retain the previous constant
AdamW rate exactly. The minimum ratio is ignored in constant mode.

```sh
rastermoves training run portraits -m flux2-klein-base-4b-q5-k-s --steps 600 --gradient-accumulation 4 --lr-schedule cosine --warmup-steps 30 --min-lr-ratio 0.1 --learning-rate 0.0001 --training-offload linear
rastermoves training continue portraits RUN_ID --steps 200 --lr-schedule linear --warmup-steps 10 --min-lr-ratio 0.2
```

In warmup, update `i` (one-based) uses `base_lr * i / N` for `1 <= i <= N`.
Warmup may be zero or as long as the run. After warmup, constant holds the base
rate. Linear and cosine interpolate from the base at the first post-warmup update
through the chosen ratio of the base on the final update (including zero if
explicitly requested). If only one post-warmup update remains, it uses the base
rate. A cosine curve uses `(1 + cos(pi * progress)) / 2` as the interpolation factor.
These are schedule choices, not validated per-model quality recommendations.

`--steps` and warmup count successful optimizer updates, not microbatches.
An FP16 overflow retry reuses the same scheduled LR. The current rate is logged
alongside loss and effective batch size. Checkpoints preserve the exact last
applied rate in AdamW's groups and validate it against the saved options and
completed-step cursor; the next rate is derived from that cursor. Preview pauses,
interrupted accumulation groups and recovery therefore need no independent
mutable scheduler counter. Resuming may not override the schedule. Legacy
manifests without these settings imply constant/no warmup without rewriting
checksum-bound options. Continued completed adapters start a fresh schedule for
the additional steps and inherit settings unless overridden. If inherited warmup
exceeds the new stage length, choose a shorter warmup explicitly. The desktop
Training dialog exposes schedule, warmup and minimum ratio for new and continued
runs. These optimizer-only options do not invalidate reusable encoded caches.

## Dataset storage

```
RasterMoves/
  training/
    my-subject/
      dataset.json
      images/
        portrait-<unique-id>.png
        portrait-<unique-id>.png.txt
        motion-<unique-id>.mp4          # optional video source
        motion-<unique-id>.mp4.txt      # motion caption
      runs/
        <run-id>/
          run.json
          captions.json
          training.log
          adapter.safetensors
```

Every imported source is copied byte-for-byte, never moved. Video training includes
both stills and clips; image trainers ignore clips and keep their existing image-only
fingerprints. Clip originals and captions remain in the existing `images/` folder. A UTF-8 caption
adjacent to the original (`portrait.txt` or `portrait.png.txt`) is imported if
present; otherwise the caption is blank until reviewed. Every image must have a
nonempty caption before training. The editor shows each image and its caption;
write specific, accurate descriptions rather than filenames or generic tags.
Optional trigger phrases are included during training and written into adapter
metadata. Nothing automatically captions images or uploads them to an external
service. Dataset folders and their learned weights are ignored by Git. The base
models still use the normal `models/` cache. A selected project (or a CLI
`--cache-dir` pointing at its `models/` directory) determines the project root.

Each training attempt receives an independent run directory; completed runs are
never overwritten. Records include data fingerprints, exact base checkpoint
identity, options, logs and an adapter SHA-256. Failed or cancelled runs retain
logs but publish no usable weights. Editing a caption or source image invalidates
automatic selection of an old run. An exact previous run can still be requested
explicitly, provided its base identity and adapter checksum match. Keep backups
of private datasets; the run records do not duplicate every original image.

## Desktop

1. Choose **Training** from the initial chooser, then create/select a named dataset.
2. Import images and review their captions using the image preview. Optionally
   specify an activation phrase. Save captions or navigate to the next page.
3. Select SD1.5/SDXL, FLUX.1/2 or a compatible local SD checkpoint, workflow, rank, resolution,
   optimizer steps, learning rate, seed and CUDA compute precision. Click Train.
4. In Generate, Edit or Repaint, select any dataset in the LoRA step. An untrained
   or outdated dataset prompts for training and opens the same wizard, with model
   and dataset fixed. When training completes, return to the LoRA weight page;
   multiple datasets and independent ordinary adapters can be combined.

## CLI

```sh
rastermoves training create portraits --trigger myportrait
rastermoves training import portraits ./photos
rastermoves training show portraits
rastermoves training caption portraits <imported-filename> "A portrait in soft daylight, facing the camera"
rastermoves training run portraits -m sd15 --steps 600 --rank 8 --resolution 512
rastermoves generate -m sd15 --dataset portraits 0.8 --prompt "myportrait, standing in a garden" -o portrait.png
rastermoves edit input.png -m sd15 --dataset portraits 0.6 --prompt "myportrait, studio lighting" -o edited.png
rastermoves training run portraits -m sdxl --steps 600 --rank 8 --resolution 768
rastermoves training run portraits -m sd15 --mode repaint --steps 600
rastermoves training run portraits -m flux2-klein-base-4b-q5-k-s --steps 600 --rank 8 --resolution 512
rastermoves generate -m flux2-klein-base-4b-q5-k-s --dataset portraits 0.8 --prompt "myportrait in a garden" -o klein.png
```

`training list`, `training show`, `training caption` and `training trigger` allow
inspection and editing. Run accepts `--checkpoint` relative to `models/checkpoints`,
`--offline` and device/precision settings. `--dataset NAME WEIGHT` can be repeated
with other datasets or existing `--lora` selections. Interactive CLI inference
asks before training a missing adapter with displayed defaults. Noninteractive
runs fail with instructions unless `--train-missing` explicitly authorises
training. The CLI `--lora training:NAME/RUN_ID WEIGHT` selects a specific prior run.
The GUI instead offers the latest matching completed run by default. A dataset
trained for one checkpoint cannot accidentally be applied to another. Training
adapters require Diffusers for inference; Auto chooses it when adapters are
selected. Publisher-only strict checksum mode does not accept local adapters.

## FLUX training

The quantized transformer is frozen, not dequantized into a second full checkpoint.
The trainer uses differentiable native GGUF linear operations, rectified-flow loss,
FP32 rank-sized attention residuals, AdamW and gradient checkpointing. FLUX.2
uses its own patchified, batch-normalized latent representation. Text embeddings
and image latents are prepared once; text encoders can run on CPU when necessary.
Only the residual matrices are saved inside the dataset run. The adapter identifies
the exact GGUF hash and model revision; it is not a general third-party FLUX LoRA.
Inference loads these residuals with independent weights through CUDA Diffusers;
Auto selects Diffusers when adapters are present. No native merge is attempted.

Start with Klein Base 4B, rank 4–8 and 256–512 pixels. `--training-offload linear`
forces host streaming of eligible packed and dense projections; `auto` chooses
placement based on the static memory estimate. The remaining resident weights,
activations, dequantization workspace and gradients must fit in GPU memory.
This is not inference-only CPU group-offload. 8 GB is not a qualified minimum,
and the 9B/12B variants may still need more VRAM or system RAM.
Use BF16 or FP32. Distilled models may lose their few-step quality; prefer Base
for training. A captioned-image objective is not instruction-pair editing training
or re-distillation, even when the resulting adapter is used in Edit.

## Training settings and constraints

CUDA and the existing `refine` extra (PyTorch, Diffusers, PEFT) are required.
The SD trainer freezes VAE/text encoders and stages their encoding separately on the
GPU. It trains only UNet attention LoRA parameters with AdamW, batch size one,
gradient checkpointing, mixed precision (BF16 preferred, FP16 loss scaling) and
noise-prediction loss, using the source model's DDPM configuration. Inpainting
uses fixed synthetic masks for each sample. Inputs are resized and centre-cropped
to the chosen square resolution; encoded tensors are kept in host RAM. The
trainer does not fine-tune text encoders or rewrite original weights. Start at
rank 8 and 512 pixels for 8 GB GPUs, 768 pixels for SDXL on larger GPUs. 600 steps
and LR 1e-4 are starting points, not guaranteed quality or VRAM bounds. Larger
datasets, resolution and rank increase memory requirements. For high-resolution
images consider curating crops that retain the relevant subject. Interrupted
optimizer runs can be explicitly resumed as described above. There is no
automatic caption model in this implementation. Local training adapter hashes
are not sent to Civitai.

Synthetic dataset, model identity, cancellation and actual small Torch optimizer
tests exercise the implementation without downloads. Pretrained CUDA training,
real quantized FLUX/SD adapter loading and VRAM measurements require separate
qualification on the target machine. No training or large model downloads occur
merely by installing the patch.
