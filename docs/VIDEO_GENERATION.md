# Local short-video generation

RasterMoves has two separate video workflows: `video` upscales existing footage;
`generate-video` generates new silent H.264 MP4 clips. The desktop chooser also
has **Generate video** and **Animate an image**. The video generator is an optional Diffusers workflow,
not a change to the existing image generation, training or upscaler paths.

## Model selection for 8 GB NVIDIA CUDA GPUs

| Model ID | Recipe | Preview defaults | Tradeoffs |
|---|---|---|---|
| `animatediff-lightning-2step` | SD1.5 + 2-step Lightning checkpoint | 512×288, 16 frames, 8 fps, 2 steps, CFG 1 | Quick storyboard previews, T2V only |
| `animatediff-lightning-8step` | SD1.5 + 8-step Lightning checkpoint | 512×288, 16 frames, 8 fps, 8 steps, CFG 1 | More denoising steps for previews, T2V only |
| `cogvideox-2b` | Official CogVideoX-2B Diffusers | 512×288, 25 frames, 8 fps, 50 steps, CFG 6 | T2V only. The upstream checkpoint uses about 13 GB of disk including T5-XXL |
| `animatediff-lightning-4step` | SD1.5 + ByteDance AnimateDiff-Lightning | 512×288, 16 frames, 8 fps, 4 steps, CFG 1 | Fast storyboard/animation previews; limited motion fidelity; T2V only |
| `wan21-1.3b` | Official Wan 2.1 T2V 1.3B | 512×288, 25 frames, 16 fps, 30 steps, CFG 5 | General text-to-video; much slower than the four-step preview model |
| `ltx-2b-095` | Official LTX-Video 2B 0.9.5 (non-distilled) | 512×288, 25 frames, 24 fps, 30 steps, CFG 3 | Text-to-video and first-image conditioning; more temporally compressed latents |

These are conservative **starting settings, not measured VRAM guarantees**.
The publisher reports 8.19 GB for the Wan 1.3B model under its own reference
configuration; that is not a promise that a stock Diffusers pipeline fits in
8 GiB. Wan and LTX use BF16 with leaf-level group CPU offload for both the
large text encoder and transformer by default, plus VAE tiling where supported.
Lightning uses FP16 and whole-model CPU offload. CogVideoX uses FP16 and
leaf-level group CPU offload with VAE tiling. All recipes offer sequential CPU
offload for a lower-memory, slower fallback. BF16-capable CUDA is required
for Wan/LTX. Close other GPU workloads, use short clips and start at the preview
size. Even though the denoisers are small, T5/UMT5 text encoders require substantial
host RAM and several GB of disk; allow at least 32 GB RAM, ideally more.

## Installation and usage

Install the matching CUDA PyTorch runtime and RasterMoves' optional extras:

```sh
pip install -e '.[refine,video]'
rastermoves video-models
rastermoves generate-video -m animatediff-lightning-4step --prompt "A bright paper kite flying in a gentle breeze" -o preview.mp4
rastermoves generate-video -m animatediff-lightning-2step --prompt "A bright paper kite flying in a gentle breeze" -o quick.mp4
rastermoves generate-video -m animatediff-lightning-8step --prompt "A bright paper kite flying in a gentle breeze" -o eight-step.mp4
rastermoves generate-video -m cogvideox-2b --prompt "The sun rises over a calm ocean, a slow camera pan" -o cogvideox.mp4
rastermoves generate-video -m wan21-1.3b --prompt "The sun rises over a calm ocean, a slow camera pan" -o wan.mp4
rastermoves generate-video -m ltx-2b-095 --image cover.png --prompt "Slow cinematic push in, subtle movement in the clouds" -o animated.mp4
rastermoves generate-video -m ltx-2b-095 --frames 17 --width 384 --height 256 --offload sequential --prompt "A train rolls past" -o low-memory.mp4
```

Use the project chooser or global `--cache-dir` (before the command) to place
weights in that project's `models/` directory. The first online use resolves a
publisher revision and records a manifest; subsequent runs use that same
revision. Wan, LTX and CogVideoX snapshots and each Lightning motion adapter are verified against
their pinned file digests. Lightning reuses RasterMoves' pinned, checksum-verified
SD1.5 base. Only approved pipeline/component types and safetensors weights load;
remote code and pickle weights are not used. `--offline` (or `RASTERMOVES_OFFLINE`)
requires the existing pin and cached files. The model licenses are separate from
RasterMoves' license; review the exact model-card terms before redistribution or
commercial use.

`--seed` controls the local generator. `--width` and `--height` must be divisible
by 16 for Wan or CogVideoX, 32 for LTX, and 8 for Lightning. The initial integration limits
total pixels per frame to 832×480 and each side to 128–1280 pixels. Wan and
CogVideoX frame counts must be `4n+1`, LTX `8n+1`, between 9 and 81; Lightning permits 9–16 frames.
FPS controls playback duration (and LTX's frame-rate conditioning). LTX fits the
source image to the requested aspect ratio using a centered crop. Lightning is
fixed to the chosen checkpoint's step count and guidance 1. Negative prompts
require CFG > 1, available with Wan, LTX and CogVideoX.

The output has no audio. An adjacent `.mp4.json` records the effective recipe,
seed, dimensions, frame count, FPS, precision, device, offload and pinned model
inventory. By default the generator refuses to overwrite an MP4 or its sidecar.
Use `--overwrite` explicitly to replace them. The desktop dialog offers the same
settings, shows download/denoising/encode progress and allows cancellation at
safe boundaries. Decoded bitmap frames are published to the `moves` IPC group
as they are passed to the MP4 encoder. Diffusers decodes the clip as a batch;
this does not expose intermediate latents as bitmap previews. Use the existing
`rastermoves video` command to upscale a generated clip if needed.

## Animate a still image

The **Animate an image** wizard and `image-to-video` command require a source
image. Both use the same prepared centre crop, CUDA options, MP4 writer and
provenance sidecar as `generate-video`. The output is generated from the image
conditioning. A model can redraw the first frame.

| ID | Conditioning | Defaults at 512×288 |
|---|---|---|
| `svd` (default) | Image only | 14 frames, 7 fps, 25 steps |
| `svd-xt` | Image only | 25 frames, 7 fps, 25 steps |
| `i2vgen-xl` | Image and motion prompt | 16 frames, 16 fps, 30 steps |
| `ltx-2b-095` | Image and motion prompt | 25 frames, 24 fps, 30 steps |

The SVD recipes use the supplied FPS as conditioning and cap the preview at
their reference frame counts. I2VGen-XL uses FPS as a motion condition and
offers cancellation before and after its inference call. Diffusers 0.38.0
does not expose a per-step callback for that pipeline. LTX retains the
dataset adapter workflow. The three new recipes use pinned FP16 safetensors
and model offload. Use sequential offload for a smaller GPU footprint.

```sh
rastermoves image-to-video-models
rastermoves image-to-video --image cover.png -o motion.mp4
rastermoves image-to-video -m svd-xt --image cover.png -o motion-xt.mp4
rastermoves image-to-video -m i2vgen-xl --image cover.png --prompt "Slow camera push toward the rocket" -o guided.mp4
```

First-run downloads are about 4.5 GB for either SVD checkpoint and 5.0 GB
for I2VGen-XL. Review the publisher terms for [SVD](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid),
[SVD-XT](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt)
and [I2VGen-XL](https://huggingface.co/ali-vilab/i2vgen-xl). LTX
`generate-video --image` remains supported.

## Further models and qualification

LTX-Video 2B 0.9.8 distilled (including FP8) and Wan VACE 1.3B are attractive
next candidates. The official LTX 0.9.8 2B weights are combined single-file
checkpoints, so they are not silently substituted for the verified 0.9.5
Diffusers-format snapshot. Add and qualify a dedicated conversion/loader and
scheduler recipe before advertising the distilled model. Wan 2.2 TI2V 5B and
larger 14B models are excluded from this first small-model milestone.

Model references:

- [Wan 2.1 T2V 1.3B Diffusers](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers)
- [LTX-Video 2B v0.9.5](https://huggingface.co/Lightricks/LTX-Video-0.9.5)
- [CogVideoX-2B](https://huggingface.co/zai-org/CogVideoX-2b)
- [AnimateDiff-Lightning](https://huggingface.co/ByteDance/AnimateDiff-Lightning)
- [LTX official checkpoint catalogue](https://github.com/Lightricks/LTX-Video)

Offline tests cover settings, pipeline argument construction, verified component
allowlisting, encoded frames, cancellation and output guards using synthetic
inputs; real pretrained CUDA inference requires explicit validation on target
hardware. No model downloads or video inference run automatically in tests.

## Train from an existing dataset

Use the same **Training** chooser, dataset name, trigger phrase and captions as
for SD/FLUX. Choose Generate and Wan, LTX or 4-step Lightning. CogVideoX and the
2-step and 8-step Lightning checkpoints support generation only. No dataset migration
or re-import is required. Each model receives independent run records and learned
weights under `training/<dataset>/runs/<run-id>/adapter.safetensors`. Existing
image-model adapters cannot be substituted for video-model adapters.

```sh
# Reuse a captioned image dataset already named portraits.
rastermoves training run portraits -m wan21-1.3b --steps 10 --rank 8 --resolution 256
rastermoves training run portraits -m ltx-2b-095 --steps 10 --rank 8 --resolution 256
rastermoves training run portraits -m animatediff-lightning-4step --steps 10 --rank 4 --resolution 256 --learning-rate 0.00001
rastermoves generate-video -m wan21-1.3b --dataset portraits 0.8 --prompt "myportrait walking through a park" -o walking.mp4
rastermoves generate-video -m ltx-2b-095 --image portrait.png --dataset portraits 0.7 --prompt "myportrait turns towards the camera" -o turn.mp4
```

The ten-step run is a smoke test, not a quality training recipe. Increase steps
only after validating memory and output on the target hardware. Start with rank
4–8 and 256px. BF16-capable CUDA is required for all video training, including
Lightning. The text encoder is frozen, caption embeddings and VAE latents are
cached in host RAM, and only FP32 attention LoRA matrices are optimized. The
frozen BF16 denoiser uses training-aware memory placement and gradient
checkpointing. `--training-offload auto` (default) chooses resident or streamed
linear weights based on a static CUDA memory estimate. `linear` forces eligible
frozen projections to remain in system RAM, with a temporary GPU copy for both
forward and input-gradient calculation. `none` keeps the frozen base resident.
Wan/LTX attention and feed-forward projections and AnimateDiff spatial and
frozen temporal transformer linear projections are eligible; convolutions and
other parameters remain resident. AnimateDiff still trains spatial adapters only.
The inference offload modes are not used for denoiser backpropagation.
The run inventory records the final static estimate and peak allocated/reserved
CUDA memory from denoiser placement onward, not caption/latent encoding. Actual
activation and workspace costs and throughput remain hardware-dependent.

For a short smoke test on an 8 GB CUDA card (no measured fit guarantee):

```sh
rastermoves training run portraits -m wan21-1.3b --steps 10 --rank 4 --resolution 256 --video-frames 9 --training-offload linear
rastermoves training run portraits -m ltx-2b-095 --steps 10 --rank 4 --resolution 256 --video-frames 9 --training-offload linear
rastermoves training run portraits -m animatediff-lightning-4step --steps 10 --rank 4 --resolution 256 --video-frames 9 --training-offload linear
```

Stills still use one frame; the clip-frame option applies to actual video clips.
Streaming trades system RAM and PCIe transfers for lower GPU weight residency.
See [low-VRAM training](TRAINING.md#low-vram-training).
Wan and LTX use rectified flow matching; Lightning uses the SD noise prediction
objective with spatial attention projections only (the motion modules remain
frozen). Lightning is not re-distilled, so even a learned appearance adapter may
reduce four-step quality; use a low learning rate and modest inference weight.
LTX adapters are trained in the text-conditioned route and can be reused with
first-image conditioning, not trained as paired instruction edits.

### Optional real motion clips

Still images are encoded as single frames, learning subjects and styles without
inventing motion. For temporal learning with Wan/LTX, import short MP4, MKV, MOV,
AVI, M4V or WebM clips with adjacent UTF-8 captions (e.g. `walk.mp4.txt`). They
are copied unchanged into the same dataset `images/` directory and caption
editor; the preview shows the first frame. Image trainers ignore clips, including
in their fingerprints. Video trainers include both images and clips; captions
are required for all selected media. A video-only collection can train a video
model but cannot train an image model.

```sh
rastermoves training import portraits ./walk.mp4 ./turn.mp4
rastermoves training show portraits
rastermoves training run portraits -m wan21-1.3b --video-frames 9 --rank 8 --resolution 256 --steps 600
```

The trainer samples the beginning of each real clip at the recipe FPS (Wan 16,
LTX 24, Lightning 8), without generating artificial frames. Clips must contain
sufficient increasing-timestamp progressive frames after that sampling. Set
`--video-frames` to 9–33 with `4n+1` for Wan or `8n+1` for LTX; Lightning permits
9–16 frames. Start at 9; higher lengths and resolution increase VRAM. Audio is
ignored. This first implementation uses one fixed crop and clip segment per item
and captions truncated to 128 tokens on the video transformers. It does not
train audio, paired edits, camera control or a separate temporal Lightning adapter.

### Reuse and selection

`generate-video --dataset NAME WEIGHT` is repeatable; selected adapters have
independent weights. Use `--train-missing` to explicitly authorize training with
default settings if a current matching adapter is absent, or use the desktop
Generate video dialog's dataset selector and confirmation. The desktop supports
one dataset at a time; CLI supports multiple. For exact reproducibility,
`--lora training:NAME/RUN_ID WEIGHT` loads a particular successful run. Adapters
are safe tensor A/B residual pairs with RasterMoves video format metadata. They
are bound to the pinned base revision (and Lightning motion-adapter revision
and SHA-256); they are not advertised as a general external LoRA import format.
Changed captions or source bytes invalidate auto-selection; successful past
runs remain selectable by exact reference if their base and checksum still match.
The output sidecar records selected adapter references, digests and weights.

CPU tests exercise actual small Torch optimization, format and weighted-residual
validation, captioned datasets and run publication, and mocked model integration.
Real pretrained CUDA training, inference with loaded adapters, and peak VRAM on
8 GB hardware require separate qualification. No model downloads run in these tests.
