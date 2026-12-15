# Local short-video generation

RasterMoves has two separate video workflows: `video` upscales existing footage;
`generate-video` generates new silent H.264 MP4 clips. The desktop chooser also
has **Generate video**. The video generator is an optional Diffusers workflow,
not a change to the existing image generation, training or upscaler paths.

## Model selection for 8 GB NVIDIA CUDA GPUs

| Model ID | Recipe | Preview defaults | Tradeoffs |
|---|---|---|---|
| `animatediff-lightning-4step` | SD1.5 + ByteDance AnimateDiff-Lightning | 512×288, 16 frames, 8 fps, 4 steps, CFG 1 | Fast storyboard/animation previews; limited motion fidelity; T2V only |
| `wan21-1.3b` | Official Wan 2.1 T2V 1.3B | 512×288, 25 frames, 16 fps, 30 steps, CFG 5 | General text-to-video; much slower than the four-step preview model |
| `ltx-2b-095` | Official LTX-Video 2B 0.9.5 (non-distilled) | 512×288, 25 frames, 24 fps, 30 steps, CFG 3 | Text-to-video and first-image conditioning; more temporally compressed latents |

These are conservative **starting settings, not measured VRAM guarantees**.
The publisher reports 8.19 GB for the Wan 1.3B model under its own reference
configuration; that is not a promise that a stock Diffusers pipeline fits in
8 GiB. Wan and LTX use BF16 with leaf-level group CPU offload for both the
large text encoder and transformer by default, plus VAE tiling where supported.
Lightning uses FP16 and whole-model CPU offload. All three offer sequential
CPU offload for a lower-memory, slower fallback. BF16-capable CUDA is required
for Wan/LTX. Close other GPU workloads, use short clips and start at the preview
size. Even though the denoisers are small, T5/UMT5 text encoders require substantial
host RAM and several GB of disk; allow at least 32 GB RAM, ideally more.

## Installation and usage

Install the matching CUDA PyTorch runtime and RasterMoves' optional extras:

```sh
pip install -e '.[refine,video]'
rastermoves video-models
rastermoves generate-video -m animatediff-lightning-4step --prompt "A bright paper kite flying in a gentle breeze" -o preview.mp4
rastermoves generate-video -m wan21-1.3b --prompt "The sun rises over a calm ocean, a slow camera pan" -o wan.mp4
rastermoves generate-video -m ltx-2b-095 --image cover.png --prompt "Slow cinematic push in, subtle movement in the clouds" -o animated.mp4
rastermoves generate-video -m ltx-2b-095 --frames 17 --width 384 --height 256 --offload sequential --prompt "A train rolls past" -o low-memory.mp4
```

Use the project chooser or global `--cache-dir` (before the command) to place
weights in that project's `models/` directory. The first online use resolves a
publisher revision and records a manifest; subsequent runs use that same
revision. Wan/LTX snapshots and the Lightning motion adapter are verified against
their pinned file digests. Lightning reuses RasterMoves' pinned, checksum-verified
SD1.5 base. Only approved pipeline/component types and safetensors weights load;
remote code and pickle weights are not used. `--offline` (or `RASTERMOVES_OFFLINE`)
requires the existing pin and cached files. The model licenses are separate from
RasterMoves' license; review the exact model-card terms before redistribution or
commercial use.

`--seed` controls the local generator. `--width` and `--height` must be divisible
by 16 for Wan, 32 for LTX, and 8 for Lightning. The initial integration limits
total pixels per frame to 832×480 and each side to 128–1280 pixels. Wan frame
counts must be `4n+1`, LTX `8n+1`, between 9 and 81; Lightning permits 9–16 frames.
FPS controls playback duration (and LTX's frame-rate conditioning). LTX fits the
source image to the requested aspect ratio using a centered crop. Lightning is
fixed to four inference steps and guidance 1; negative prompts are not supported
for that CFG-free recipe. Wan and LTX support negative prompting with CFG > 1.

The output has no audio. An adjacent `.mp4.json` records the effective recipe,
seed, dimensions, frame count, FPS, precision, device, offload and pinned model
inventory. By default the generator refuses to overwrite an MP4 or its sidecar.
Use `--overwrite` explicitly to replace them. The desktop dialog offers the same
settings, shows download/denoising/encode progress and allows cancellation at
safe boundaries. Decoded bitmap frames are published to the `moves` IPC group
as they are passed to the MP4 encoder. Diffusers decodes the clip as a batch;
this does not expose intermediate latents as bitmap previews. Use the existing
`rastermoves video` command to upscale a generated clip if needed.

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
- [AnimateDiff-Lightning](https://huggingface.co/ByteDance/AnimateDiff-Lightning)
- [LTX official checkpoint catalogue](https://github.com/Lightricks/LTX-Video)

Offline tests cover settings, pipeline argument construction, verified component
allowlisting, encoded frames, cancellation and output guards using synthetic
inputs; real pretrained CUDA inference requires explicit validation on target
hardware. No model downloads or video inference run automatically in tests.
