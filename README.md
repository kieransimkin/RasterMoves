# RasterMoves

[![RasterMoves logo](https://raw.githubusercontent.com/kieransimkin/RasterMoves/v0.3.3/docs/branding/logo.png)](https://kieransimkin.co.uk/danceflow/)

By **[Kieran Simkin](https://kieransimkin.co.uk/)** · [DanceFlow ecosystem](https://kieransimkin.co.uk/danceflow/) · [Vector logo and usage guide](docs/branding/README.md).

Local image upscaling with PyTorch/ONNX model plugins and optional refinement. https://kieransimkin.co.uk/


A modular Python CLI and library for **local image upscaling with OpenModelDB models**,
plus local text-to-image generation, whole-image editing and masked diffusion repainting.
Each model is an independent plugin, normally a small JSON manifest. Shared PyTorch/Spandrel
and ONNX Runtime backends handle architecture loading and inference. Weights are fetched
from the model's recorded sources only when needed, verified, and cached for later use.

**Source version:** 0.9.1. Distribution name: `rastermoves`. See [releases](https://github.com/kieransimkin/RasterMoves/releases)
for published builds and [release setup](docs/RELEASING.md)
for PyPI, TestPyPI, GitHub Releases and container publishing.
It is an independent implementation, not an official OpenModelDB product.

**Seeds:** For a seed-aware upscaler, use `--upscale-seed` (or the Python
`upscale_image(seed=...)` argument). The refiner's independent diffusion
seed is still `--seed`. Built-in ONNX/Spandrel adapters report that the
upscaler seed does not apply. See the [backend seed contract](docs/PLUGINS.md#per-call-seed-support-for-upscalers).

## Live bitmap pub/sub

Every running CLI or desktop instance exposes a PID-specific local IPC endpoint by default.
Python library operations start the same process-wide service on first use. Subscribe to the
Socket.IO `moves` group to receive full binary PNG attachments from inference, tiles, stitched
canvases and final outputs as they are generated. There is no TCP listener or model download.
Windows uses `\\.\pipe\RasterMoves-<PID>`; Linux/macOS use a Unix-domain socket in
`/tmp/rastermoves-<UID>/`. See the [wire protocol and discovery guide](docs/MOVES.md).

```sh
python examples/watch_moves.py live-bitmaps
```

### Desktop bitmap notifications (Windows, macOS, Linux)

The desktop monitor is now [VibeFlow](https://github.com/kieransimkin/VibeFlow), an independent
[DanceFlow](https://kieransimkin.co.uk/danceflow/) application. RasterMoves imports the exact
released `danceflow-vibeflow==0.3.4` package and starts the account-wide tray automatically.
RasterMoves retains its own producer identity and PID-specific endpoint; VibeFlow 0.3.4
provides reusable progress cards alongside the animated tray and separate Pondle history.
RasterMoves continues to publish bitmap `moves`, not Pondles.
Install the verified release before migrating RasterMoves. To start it manually:

```sh
vibeflow
```

The tray automatically subscribes to all local RasterMoves instances, displays actual image
thumbnails as popups, and archives original PNGs plus their metadata for later inspection.
Choose all images, final images only, or pause notifications without stopping reception.
Open **Workflow images** from the tray menu to inspect assembled tile canvases,
registered parent/child image trees, and world coverage at each zoom depth.
The [workflow registration API](docs/MOVES_TRAY.md#registration-api-compatible-wire-extension)
allows FrameRudiments and other callers to annotate logical image nodes and fragments.
A shared `tray.pid` and interprocess election lock prevent duplicate trays. Renderers poll the
tray's own authenticated IPC heartbeat and replace it only if no new heartbeat arrives for
over 60 seconds and the recorded owner process is gone. Set `VIBEFLOW_AUTOSTART=0`
on headless machines to disable tray auto-launch while retaining the producer socket.
The legacy `RASTERMOVES_TRAY_AUTOSTART=0` alias still works.
See the [migration and compatibility guide](docs/MOVES_TRAY.md) and [VibeFlow releases](https://github.com/kieransimkin/VibeFlow/releases) for the archive, demo, desktop requirements and independent native builds.

## Upscale a video

Install the video extra alongside your neural backend. For example, to process a clip with an ONNX model:

```sh
pip install 'rastermoves[video,onnx]'
rastermoves --cache-dir ./models video clip.mp4 -o clip-4x.mkv --model-file ./model.onnx --native-scale 4
```

The CLI and desktop app stream frames through one loaded image model. Each output frame uses the source presentation timestamp, including for variable-frame-rate footage. Audio tracks are copied into the output container. Choose Matroska if MP4 cannot carry a source audio codec. Use `--width`, `--height`, `--long-edge` or `--scale` for a different final size. Existing outputs require `--overwrite`.

Output is 8-bit H.264 for progressive SDR footage. Only the first video track and audio tracks are included. Subtitles, chapters, alpha, HDR and temporal enhancement are outside this mode. Normalize rotated or interlaced footage first. In the desktop app, browse or drop a clip, select one model, set refinement to None and run. The comparison shows the first frame and the activity log gives the saved MKV path.

[Watch the 60 fps model output from a synthetic test pattern](docs/media/video-upscale.mp4).

## Before every new workflow

Check the latest stable official release and the actual installed/imported version before starting; do not infer currency from a directory name or a development checkout. Read the current release notes, tagged capability documentation and relevant Potential problems. Use the [DanceFlow release preflight](https://github.com/kieransimkin/DanceFlow/blob/main/docs/workflows/release-preflight.md) and [complete capability references](https://github.com/kieransimkin/DanceFlow/blob/main/docs/capabilities/index.md).

People and agents should consider the full ecosystem, use all capabilities that materially serve the task, compose supported files/APIs, and improve a demonstrated reusable gap in its canonical tool. Record why no worthwhile change is justified when that is the result. Keep independent tool identities, compatibility, source clocks, privacy, model/download costs and publication/deployment permissions intact. Store weights and model-specific caches in the owning project's ignored `models/`.

## Find your route

[Install](#install) · [First upscale](#first-upscale) · [Desktop GUI](#desktop-gui) · [Model plugins and the OpenModelDB catalogue](#model-plugins-and-the-openmodeldb-catalogue) · [Compare every model](#compare-every-model) · [Memory, tiling and image handling](#memory-tiling-and-image-handling) · [Optional generative detail refinement](#optional-generative-detail-refinement) · [Downloads, verification and offline use](#downloads-verification-and-offline-use) · [Timing and resource traces](#timing-and-resource-traces)

## Install

For a desktop installation without a separate Python environment, use the native
downloads on the [release page](https://github.com/kieransimkin/RasterMoves/releases):
Windows x64 installers and Linux x86-64 AppImages each have **CPU** and **NVIDIA CUDA 13**
editions; Apple Silicon macOS has a native `.pkg` with CPU/MPS support. Model weights
are downloaded separately into your chosen project's `models/` folder. These packages
include the current image/video GUI and its PyAV codecs. See the
[native desktop guide](docs/NATIVE-DESKTOP.md) for system requirements, large CUDA
download pieces, signing status and the CI acceptance checks.

Python/source installations require Python 3.10 or newer; Python 3.11 or 3.12 is a practical choice for broad
runtime wheel availability. Extract the source archive and run these commands inside
its `rastermoves` directory:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell, instead:
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -e ".[torch,onnx,gdrive]"
rastermoves --version
rastermoves doctor
```

This installs the two inference backends and optional Google Drive downloader. For a
smaller installation, choose only the required extras:

```bash
python -m pip install -e ".[torch]"        # PyTorch / Spandrel
python -m pip install -e ".[onnx]"         # ONNX Runtime CPU, without PyTorch
python -m pip install -e .                # Catalogue and downloads only
```

For NVIDIA acceleration, first install matching PyTorch and torchvision builds using
the [official PyTorch installer](https://pytorch.org/get-started/locally/), then install
this project's `torch` extra. The ONNX CUDA alternative is `.[onnx-gpu]`; **do not
install `onnxruntime` and `onnxruntime-gpu` together**. CUDA/cuDNN compatibility is governed
by the chosen runtime. PyTorch also supports Apple MPS when that device is available.
`doctor` reports the runtimes and devices it can actually discover.

For a complete NVIDIA development environment after installing the matching CUDA
PyTorch build, install every compatible optional feature explicitly. This uses the GPU
ONNX runtime instead of the conflicting CPU package:

```powershell
python -m pip install -e ".[torch,onnx-gpu,refine,trace,gdrive,extra-arches,dev]"
python -m pip check
rastermoves doctor
python -m pytest -q
```

This path was verified on 3 October 2026 with Python 3.13.14, PyTorch
2.14.1+cu126, torchvision 0.29.1+cu126, ONNX Runtime GPU 1.30.0,
Diffusers 0.35.2 and an NVIDIA RTX 4060 Ti. `doctor` found CUDA through PyTorch
and TensorRT/CUDA/CPU ONNX providers; the local suite passed 347 tests with five
explicitly opt-in pretrained/download tests skipped. These versions describe that
verified environment, not a universal lockfile. Model weights are still downloaded
on demand and retain their own licences and storage requirements.

Dependencies have compatibility floors, not a lockfile. Keep inference dependencies
updated, especially PyTorch. The core local tests were run on Python 3.13.5; that does
not imply all optional third-party runtimes were installed or tested on that version.

## First upscale

```bash
rastermoves upscale input.png -o output.png
```

The default plugin is `4x-realesr-general-x4v3`. The first run fetches its weights;
subsequent runs use the verified cache. Images are processed locally and are not
uploaded to the model host. By default, inference is FP32 and automatically selects
CUDA, then MPS, then CPU for PyTorch; ONNX selects CUDA when available, otherwise CPU.

```bash
# Explicit model and CUDA device; save a provenance sidecar
rastermoves upscale input.png -o output.png -m 4x-realesrgan-x4plus --device cuda --report

# A Hugging Face-hosted model (review its non-commercial licence)
rastermoves upscale input.png -o sharp.png -m 4x-UltraSharpV2

# An ONNX-only starter model
rastermoves upscale input.png -o span.png -m 4x-SPANkendata --backend onnx --device cpu

# Resize to a particular width AFTER the native neural upscale
rastermoves upscale cover.png -o cover-3000.png --width 3000

# Batch processing, including subdirectories; retain transparency in PNG output
rastermoves upscale ./originals -o ./upscaled --recursive --report
```

`--scale`, `--width`, `--height`, and `--long-edge` specify the final size while preserving
aspect ratio. Only one may be selected. The neural model still runs at its native
integer scale; a final Lanczos resize produces the requested size. Targets larger
than native scale emit a warning: the extra enlargement is not another neural pass.

## Generate, edit and repaint with diffusion

**Native acceleration is preferred.** RasterMoves now defaults to `--backend auto`,
which uses an installed stable-diffusion.cpp (`sd-cli`) build for compatible
image-generation/editing recipes. Existing Diffusers routes remain available
for unsupported features and when the native executable is absent. Select an
engine explicitly in the wizard or use `--backend sd.cpp` / `--backend diffusers`.
Install the CUDA/Vulkan/Metal binary and set `RASTERMOVES_SD_CPP` to its path, or
place it under `tools/stable-diffusion.cpp/`. The native engine uses automatic
memory fitting; `--vram-gb` optionally limits the GPU budget (0 = live auto-fit).
The model chooser describes strengths, limitations and estimated hardware needs.
See [Native diffusion setup, full catalogue and compatibility](docs/NATIVE_DIFFUSION.md)
for installation, additional Z-Image, SANA, MOSS, FLUX, Qwen, SD3.5, Lightning,
PixArt and Iris image models, license notes and test limitations.

**Short video generation:** the desktop **Generate video** chooser and
`rastermoves generate-video` support Wan 2.1 T2V 1.3B, LTX-Video 2B v0.9.5
(text or first-image conditioning), CogVideoX-2B (text-to-video), and SD1.5
AnimateDiff-Lightning with 2-step, 4-step and 8-step motion checkpoints. The
4-step preset remains the default. LTX first-image decoding uses the selected
CUDA device for seeded noise. The default presets target short clips on 8 GB CUDA GPUs using CPU
offload, but actual VRAM and speed require qualification. Run
`rastermoves video-models` for defaults and see [video generation](docs/VIDEO_GENERATION.md)
for setup and CLI examples. Existing `rastermoves video` still upscales footage.

**Animate an image:** choose **Animate an image** in the desktop wizard or run
`rastermoves image-to-video --image still.png -o clip.mp4`. The picker offers
Stable Video Diffusion and SVD-XT for image-only motion, plus I2VGen-XL and LTX
for a motion prompt. Use `rastermoves image-to-video-models` for supported IDs
and defaults. The existing `generate-video --image` LTX command still works.
The image-to-video recipes use local CUDA and reuse the project model cache.
For native installations, use the Windows console launcher or pass `--cli`
on Linux and macOS. See [commands from the installer](docs/NATIVE-DESKTOP.md#run-commands-from-the-installer).
Train Wan/LTX video LoRAs or AnimateDiff-Lightning appearance LoRAs from the same
captioned datasets in **Training**, including optional captioned video clips.
Use `rastermoves generate-video --dataset NAME WEIGHT` to reuse matching weights on Wan, LTX or the 4-step AnimateDiff preset.
Video training starts at 256px / 9 clip frames / rank 8 on BF16-capable CUDA;
8 GB training is a target, not a guaranteed memory bound.

SD-Turbo adds native one-to-four-step generation and editing. **Restore / generative
upscale** offers SeedVR2 3B/7B Sharp INT8 through stable-diffusion.cpp DGL and
SUPIR v0Q/v0F through an explicitly configured local CUDA runtime. Ordinary Upscale
adds the Real-ESRGAN x2plus, anime, RealESRNet and compact WDN/AnimeVideo
variants, retaining x4plus and General x4v3. See [restoration models, strengths, limitations and
setup](docs/RESTORATION.md), including estimated hardware targets and SUPIR licensing.

**Training:** create or import captioned image and video collections using the Training wizard
or `rastermoves training`. Every dataset is self-contained under
`training/<name>/`, including original images, captions, run manifests, logs and
learned `.safetensors` weights. SD1.5/SDXL LoRA training supports base, local and
inpainting checkpoints using CUDA. FLUX.1 Dev/Schnell/Kontext and FLUX.2 Klein
variants support captioned-image concept/style LoRAs on frozen GGUF bases;
training requires more VRAM than inference. SANA 600M (512px), SANA 1.5 1.6B/4.8B
and Z-Image Base also support captioned concept/style LoRAs using their official
Diffusers checkpoints. The new 600M model is the smallest SANA training option;
4.8B and Z-Image Base exceed an 8 GB card in resident BF16 training mode.
PixArt Alpha 512 and PixArt Sigma 1024 also offer captioned dataset LoRAs on
separate Diffusers recipes with compact denoisers and CPU caption encoding.
Start with Alpha at 512px/rank 8; actual training VRAM remains unqualified.
The native `pixart-sigma` recipe is unchanged and cannot load these adapters.
SANA Sprint 600M and 1.6B now offer experimental, consistency-aware LoRA
fine-tuning with clean-endpoint, paired-angle and frozen-base anchor losses.
The original one-to-four-step inference schedule is retained; trained image
quality and VRAM use must be qualified on the target GPU.
Z-Image Turbo also offers experimental schedule-aware LoRA adaptation on its
existing nine-step Diffusers recipe. An Euler-update anchor limits departure
from the frozen distilled base. Few-step quality is unqualified.
SANA (including Sprint), Z-Image, PixArt, all eight pinned FLUX GGUF trainers,
and Wan/LTX/AnimateDiff video trainers can stream eligible frozen projections
from system RAM during forward and backward. AnimateDiff temporal weights
can be streamed, but only its spatial attention adapters are trained.
FLUX preserves packed GGUF bytes in RAM and dequantizes one streamed projection
at a time; its existing learned adapter format and inference route are unchanged.
`--training-offload auto` (the default) selects streaming based on a static
CUDA memory estimate; `linear` forces it and `none` keeps the base resident.
GPU activation memory and transfer overhead still matter; actual 8 GB fit is
not qualified. See [training memory](docs/TRAINING.md#low-vram-training).
Select a dataset on the inference LoRA page
(or `--dataset NAME WEIGHT`): a missing or stale adapter opens the training flow;
completed weights are reused from their dataset, never copied into `models/lora/`.
All trainers save private recovery checkpoints by default (every 25 successful
optimizer steps, configurable with `--checkpoint-every`). List interrupted runs
with `rastermoves training runs NAME` and continue the same run with
`rastermoves training resume NAME RUN_ID`, or use **Resume interrupted run…**
in the Training dialog. The original dataset, base, options and runtime must
match; incomplete weights never appear as finished adapters. Recovery caches
consume additional project-local disk space until a run completes.
Use `rastermoves training continue NAME RUN_ID --steps 200` or **Continue
completed adapter…** to refine an already published LoRA in a new run, including
new or recaptioned dataset material. This inherits the learned matrices, not
its discarded optimizer state; the parent remains immutable and the exact base,
model and rank must match. New runs record their parent and cumulative steps.
Opt in to fixed-seed training previews with `--preview-every 100` and an optional
`--preview-prompt "my subject in a garden"`, or set the Training dialog fields.
PNG/short MP4 samples and receipts are saved under each run’s `previews/` and
labelled thumbnails are published through VibeFlow. The trainer pauses at a
saved optimizer boundary, releases its GPU memory and restores after preview
inference; this costs model reload time but never publishes unfinished LoRAs.
Frozen caption embeddings, image/video latents and conditioning are cached per
sample within the dataset and exact encoding configuration. Adding or recaptioning
one sample encodes only the changed material; other samples are reused. The shared
`encoded-cache/` is separate from private recovery data; use `--encoded-cache
refresh` or `off` on new/continued runs, `rastermoves training cache-info NAME`
to inspect sizes, and `rastermoves training cache-clear NAME` to reclaim disk.
All trainers support `--gradient-accumulation N` (alias `--effective-batch-size`),
1–64 samples per optimizer update with a physical batch of one. The default is
one. Training steps, checkpoints and previews count completed optimizer updates;
training reports the mean microbatch loss. Continued adapters inherit the setting
unless explicitly overridden; older recovery manifests remain batch-one compatible.
All trainers also support constant, linear and cosine learning-rate schedules
(`--lr-schedule`), linear warmup (`--warmup-steps`) and a final decay floor
(`--min-lr-ratio`, default 0.1). Constant without warmup is the default. Rates
advance only on successful optimizer updates and recover from the saved step;
continuation starts a fresh schedule. The desktop wizard exposes the same controls.
SDXL Lightning 2/4/8-step Diffusers recipes now support experimental captioned
LoRA training on the publisher's pinned distilled UNets, with trailing Euler
schedule-aware epsilon loss and a frozen-base anchor. Use
`sdxl-lightning-4step-diffusers` (or the corresponding 2/8-step ID) for training
and generation. Fixed inference steps, guidance 0, BF16 CUDA training and
training-aware frozen-linear streaming are supported. The original native
Lightning recipes remain separate; few-step quality and 8 GB fit are unqualified.
SD3.5 Medium (`sd35-medium-diffusers`) supports captioned concept/style LoRAs
on its official three-encoder snapshot, with shifted flow matching and frozen
MMDiT-X projection streaming. Inference defaults to 40 steps, guidance 4.5 and
sequential CUDA offload. Accept the gated publisher terms before downloading.
The native recipe is unchanged; training fit and quality remain unqualified.
See [training workflows](docs/TRAINING.md) for commands, hardware guidance and
supported model families. Training files are ignored by Git.

Install the existing diffusion extra (`pip install "rastermoves[refine]"`) and use
SD1.5 (`sd15`) or SDXL (`sdxl`) locally. SD generation and edit reuse the pinned base
weights used by ControlNet Tile; repaint uses dedicated inpainting weights.
Generate and Edit also offer **FLUX.1 Dev · GGUF Q5_K_S** (`flux1-dev-q5-k-s`),
with CUDA BF16 compute and low-VRAM group CPU offload by default. This loads the
8.29 GB quantized transformer and separately verified official CLIP/T5/VAE
components (first-use Hugging Face access required), not the full-precision
transformer. See the [FLUX guide](docs/DIFFUSION.md#flux1-dev-gguf-q5_k_s-cuda)
for setup, licence and memory requirements. Dataset-trained FLUX adapters use CUDA
Diffusers, not native GGUF merging. Third-party FLUX adapters and FLUX Fill training
are not implemented.
Edit additionally offers **FLUX.1 Kontext Dev · GGUF Q5_K_S**
(`flux1-kontext-dev-q5-k-s`), a reference-image-conditioned instruction editor.
Choose an image, select Kontext, and describe what should change (and what should
stay the same). It uses a separate verified 8.28 GB transformer, official Kontext
configuration and auxiliary weights, and the same CUDA BF16/group-offload runtime.
Kontext does not use denoise strength; output dimensions and source alpha are retained.
See the [Kontext guide](docs/DIFFUSION.md#flux1-kontext-dev-gguf-q5_k_s-edit-only).

Generate and Edit also support **FLUX.1 Schnell and FLUX.2 Klein 4B, 9B, Base 4B,
Base 9B and 9B KV**, each with a verified Q5_K_S GGUF transformer. Schnell and
step-distilled Klein default to four steps; Klein Base defaults to 50. Klein
edits use reference-image instructions rather than denoise strength. These are
image-output workflows only; the Qwen3 encoder is an internal component, not a
text-generation option. The updated `refine` extra requires Diffusers 0.38.0 and
Transformers 4.57.1 or newer (below 5). See the [Schnell and Klein guide](docs/DIFFUSION.md#schnell-and-klein-gguf-q5_k_s)
for model IDs, download sizes, licences and CUDA memory guidance.

```sh
rastermoves generate -m flux2-klein-4b-q5-k-s --device cuda --prompt "A moonlit glass garden" -o klein.png
```

```sh
rastermoves edit input.png -m flux1-kontext-dev-q5-k-s --device cuda --prompt "Make the sky golden; keep the subject unchanged" -o kontext.png
```

```bash
rastermoves generate -m sd15 --prompt "A copper observatory in a snowy forest" -o generated.png
rastermoves generate -m flux1-dev-q5-k-s --device cuda --prompt "A copper observatory" -o flux.png
rastermoves edit generated.png -m sdxl --prompt "The same observatory at dawn" --strength 0.55 -o edited.png
rastermoves repaint edited.png --mask mask.png -m sd15 --prompt "A blue telescope" -o repainted.png
```

Edit uses a bounded, aspect-ratio-preserving diffusion canvas; Repaint processes
large selections with surrounding context and keeps unselected source pixels
exactly (white mask = regenerate, black = keep). Generate, Edit and Repaint use
the model's default working long edge (512px for SD1.5, 1024px for SDXL, or the
other model's recommended resolution) unless explicitly overridden. Final output
size is independent; resizing back uses Lanczos, not an extra neural pass.
Use the wizard's Working long edge setting or CLI `--working-edge 768` to reduce
memory further. Outputs are lossless PNG plus a JSON
provenance sidecar; see [diffusion workflows](docs/DIFFUSION.md) for model pins,
settings, memory requirements, and examples. The CLI and diffusion wizard report
cache checks, per-file downloads and checksum verification, model loading, device
placement, actual denoising steps, and output saving. The wizard shows the current
stage and elapsed time; percentages describe the named operation, not total runtime.

To use a downloaded model, place a complete SD1.5 or SDXL `.safetensors` file in
`models/checkpoints/` in the active project. The Generate, Edit and Repaint
model selectors discover compatible checkpoints and offer them as local choices;
use Refresh local checkpoints after adding a file. On the CLI, select one with
`rastermoves generate --checkpoint "my-model.safetensors" --prompt "A glass garden" -o garden.png`.
Local weights are reused; pinned configuration/tokenizer files and the SD1.5
safety checker may still need downloading. Only the [checkpoint guide](models/checkpoints/README.md)
is tracked under `models/`; all other model files remain ignored.

Put standard SD1.5/SDXL `.safetensors` LoRA adapters in `models/lora/` (created on
first scan). After choosing a built-in or local checkpoint, the diffusion wizard
lists compatible LoRAs. Select any number, then set each weight independently on
the next page (default 1.0). Continue without selecting any to skip the weights page.
The CLI takes repeatable `--lora FILE WEIGHT` options, relative to the active cache's
`lora/` directory, for example:

```sh
rastermoves generate -m sdxl --lora style.safetensors 0.8 --lora lighting.safetensors 0.4 --prompt "A glass garden" -o garden.png
```

Adapters remain local; every file in `models/lora/` is Git-ignored. The `refine`
extra now includes PEFT. Family detection is based on tensor structure and recognized
metadata, not filenames; loading still checks actual compatibility. Unrecognized or
nonstandard formats are not offered. Local LoRA loading passes the explicit weight
filename to Diffusers, including in offline mode. Opt-in Civitai trigger discovery
updates only the safetensors metadata header without importing PyTorch,
preserving the exact tensor payload and using an atomic replacement.
See [diffusion workflows](docs/DIFFUSION.md#local-lora-adapters).

### ControlNet guides and likeness reference images

Generate, Edit and Repaint accept **multiple independently weighted ControlNet
guides** with SD1.5 or SDXL, including compatible local checkpoints and LoRAs.
Each guide has its own conditioning strength and start/end fraction. Choose
**ControlNet and reference images…** on the desktop prompt page, or use the
CLI/Python interfaces below. Conditioned runs use Diffusers; Auto selects
sequential CPU offload on CUDA to reduce resident memory. Explicit `sd.cpp`,
Vulkan/Metal devices and native VRAM-budget settings reject these inputs.

| Base | Included ControlNet presets |
| --- | --- |
| SD1.5 | Canny, depth, OpenPose, lineart, softedge, normals, scribble, segmentation, MLSD, tile, anime lineart |
| SDXL | Canny, depth, OpenPose, scribble/anyline, tile |

List the exact IDs, model-card links and immutable source revisions without
downloading weights:

```sh
rastermoves controlnet-models --family sd15
rastermoves controlnet-models --json
rastermoves reference-adapters --json
python -m pip install -e '.[controlnet]'
```

The `controlnet` extra includes the existing diffusion runtime and optional
OpenCV Canny preprocessing. Prepared maps need only the `refine` extra.
Source GUI launchers and native installer builds include the Canny dependency.
Depth, pose, normals and segmentation inputs must already be the appropriate
maps; choosing a model does not run a detector. The guide must match the oriented
source dimensions, or the requested generation dimensions. Guides follow the
source's crop/resize/padding, including repaint's bounded face/context region.

```sh
# Preserve structure using a Canny guide calculated from the source photograph.
rastermoves edit source.png -m sd15 --prompt "A portrait in soft window light" --controlnet sd15-canny source.png --control-preprocessor canny --control-scale 0.7 --control-end 0.8 --device cuda -o guided.png

# Combine independent prepared pose and depth maps.
rastermoves generate -m sdxl --prompt "A dancer on a theatre stage" --controlnet sdxl-openpose pose.png --controlnet sdxl-depth depth.png --control-scale 0.8 --control-scale 0.5 --device cuda -o dancer.png

# A masked face repair with an independent portrait reference and optional identity LoRA.
rastermoves repaint source.png --mask face-mask.png -m sd15 --prompt "A natural portrait of the reference person" --reference-image portrait.png --reference-adapter sd15-plus-face --reference-scale 0.6 --lora identity.safetensors 0.8 --device cuda -o repaired.png
```

Additional **ordered reference images** support two routes: SD1.5/SDXL use
IP-Adapter Plus or Plus Face (`sd15-plus`, `sd15-plus-face`, `sdxl-plus`,
`sdxl-plus-face`); Klein Edit uses its own image conditioning and keeps the
source first, followed by up to eight references. References keep independent
geometry and never inherit the source's repaint crop. IP-Adapter Plus Face is
image-based guidance, not a FaceID embedding or a guarantee of exact identity.

```sh
rastermoves edit source.png -m flux2-klein-4b-q5-k-s --prompt "Keep the scene and match the person in the additional reference images" --reference-image front.png --reference-image profile.png --device cuda -o klein-repair.png
```

For LikenessForge and other callers, `render()` now accepts paths, open seekable
streams or Pillow images for `source`, `mask`, `control_images` and
`reference_images`. Image objects remain outside `DiffusionOptions`, so reports
contain settings, dimensions and file hashes without embedding private media.
LikenessForge remains responsible for detection, segmentation, face crops and
feathered final compositing. Its earlier migration pinned to RasterMoves 0.8.1
must update that dependency and forward references to use this API; upgrading
RasterMoves alone does not remove LikenessForge's existing reference restriction.
See [the complete conditioning guide](docs/CONDITIONING.md) and the runnable
[face-crop integration example](examples/likeness_conditioning.py).

Model acquisition uses pinned publisher files, project-local caches, offline
checks and cancellation. Synthetic tests cover routing, image alignment and
input protection. Full checkpoint quality and memory use on an 8 GB GPU require
hardware qualification; start with one SD1.5 guide at a 512-pixel working edge.

## Desktop GUI

The desktop opens a wizard asking **Improve existing image or generate a new one**.
Improve leads to **Upscale**, **Edit** (full-frame img2img), or **Repaint** (inpainting
with brush/selection tools or an imported mask). Upscale keeps the existing model catalogue, settings,
comparison and video processing, organized into input, model and processing steps.
Generation asks for a model and prompt/settings, then previews the saved result.
Edit starts with an image and its dimensions/preview, then offers SD1.5/SDXL img2img
models and compatible local checkpoints, optional multiple LoRAs and their weights,
and a scrollable prompt/settings page with trigger words and denoise strength.
The result compares the original and edited image side by side at the source size;
no repaint mask or upscale pass is used.
Repaint starts with the source image, then offers a full-resolution mask editor with
brush/eraser, rectangle, ellipse and freehand lasso tools, additive/subtractive selections,
undo/redo, fit or 100% zoom and mask import. Choose a dedicated SD1.5/SDXL inpainting
model or compatible local checkpoint, optional weighted LoRAs, and the replacement
prompt and denoise settings. The result compares the original and repainted image,
saves the binary mask alongside the result, and preserves unselected RGB pixels and
source alpha. All routes use the CLI's engines and preserve the original input file.

```bash
python -m pip install "rastermoves[torch,gui,refine]"
rastermoves-gui --project-dir /path/to/your/project
# Equivalent entry points:
rastermoves gui image.png --project-dir /path/to/your/project
python -m rastermoves.gui --project-dir /path/to/your/project
```

For a source checkout, the easiest option is one of the self-contained launchers:

```text
Windows:          double-click start_gui.bat
PowerShell:       .\start_gui.ps1
Linux / macOS:    ./start_gui.sh
```

The launchers bootstrap Astral's `uv` when it is missing, ask `uv` to install a
managed Python 3.12 when needed, create a project-local `.venv`, and install/update
the complete RasterMoves GUI stack (`all`, `refine`, `extra-arches`, and `gui`)
before starting `rastermoves-gui`. No separately installed system Python or manual
`pip` setup is required. The first launch therefore needs internet access and can
take a while because PyTorch, diffusion dependencies, and selected model weights are
large; subsequent launches reuse `.venv` and the gitignored project `models/` folder.
Extra command-line arguments supplied to any launcher are passed through to the GUI.

Source launchers use uv's `--torch-backend=auto` to choose a driver-compatible
PyTorch build. They test an actual CUDA tensor operation before launching the GUI.
If an NVIDIA GPU is visible but an existing CPU-only PyTorch installation is found,
the launcher replaces torch/torchvision once with the appropriate backend and checks
again. It reports an actionable error rather than silently using CPU on that machine
if the GPU still cannot be used. Without a detected NVIDIA GPU, the existing automatic
MPS/CPU selection remains available. If GPU detection fails, check `nvidia-smi`.
Set `UV_TORCH_BACKEND=cpu` to opt out of the NVIDIA startup requirement, or set a
specific supported CUDA backend such as `cu128` when needed. In the GUI choose Device
`auto` (prefers GPU) or `cuda` explicitly and Precision `auto` (FP16 for CUDA diffusion).
For an intentional CPU run choose Device `cpu`. The backend setting selects the
package index; it does not force an already installed, working GPU runtime to CPU.
On low-VRAM GPUs, select CUDA CPU offload `model` if the diffusion model does not fit.
This changes source launchers only, not native installers or the ONNX runtime.
If uv does not support `--torch-backend`, update uv before restarting.

Choose the project, open an image, select one or more models and click **Upscale / compare**.
Missing weights are downloaded, verified and installed automatically under that project's
`models/weights/`; provider caches and partial downloads also stay below `models/`.
**Download selected models** prefetches weights without requiring an image. Live progress
shows bytes, total size when known, transfer speed and the selected model. Unknown-length
transfers use an indeterminate indicator. Only the default upscaler is selected initially.

On the Upscale path, search the local catalogue, inspect the recorded licence, choose backend/device/precision,
set a final scale or dimension, and optionally enable post-diffusion refinement. Every run
uses a fresh result folder and retains the source, output images, provenance sidecars and
`summary.json`. The original and each successful result appear side by side with dimensions;
refinement exposes the baseline and final result separately. **Offline** reuses verified
weights; **Require publisher checksums** rejects models without a publisher checksum.

The window stays responsive during downloads. **Cancel** stops HTTP transfers between
chunks and while waiting for a model lock. Hugging Face/Google Drive transfers finish their
current blocking provider call before cancellation takes effect. During inference, **Stop
after model** retains the completed model before stopping. Closing the window waits for
the worker to return safely. Failures and interrupted runs are recorded accurately.

![RasterMoves 0.4.1 desktop GUI comparing an original synthetic fixture with a real upscaled result](https://raw.githubusercontent.com/kieransimkin/RasterMoves/v0.4.1/docs/media/rastermoves-gui.png)

Actual Windows interface and SPANkendata ONNX output using an original synthetic
fixture. See the [desktop guide and recorded demonstration](https://github.com/kieransimkin/RasterMoves/blob/v0.4.1/docs/GUI.md) for setup,
model storage, download behaviour, and native test commands.

`tkinterdnd2` is optional and only supplies native drag/drop; the file-open dialog works
without it. The GUI uses the same processing, provenance, verification, resume-safe
workflow code, and model directory as the CLI rather than maintaining a second engine.

## Model plugins and the OpenModelDB catalogue

Twelve independently addressable manifests are bundled. No weights are included.
The licence and source details below refer to OpenModelDB or the original Real-ESRGAN releases;
consult the linked record and original author before using or redistributing a model.

| Plugin ID | Native scale | Architecture / format | Recorded model licence |
| --- | --- | --- | --- |
| [4x-realesr-general-x4v3](https://openmodeldb.info/models/4x-realesr-general-x4v3) | 4x | Compact / PTH | BSD-3-Clause |
| [4x-realesr-animevideo-v3](https://openmodeldb.info/models/4x-realesr-animevideo-v3) | 4x | Compact / PTH | BSD-3-Clause |
| [4x-realesrgan-x4plus](https://openmodeldb.info/models/4x-realesrgan-x4plus) | 4x | ESRGAN / PTH | BSD-3-Clause |
| [2x-realesrgan-x2plus](https://openmodeldb.info/models/2x-realesrgan-x2plus) | 2x | ESRGAN / PTH | BSD-3-Clause |
| [4x-realesrgan-x4plus-anime-6b](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.2.4) | 4x | ESRGAN / PTH | BSD-3-Clause |
| [4x-realesrnet-x4plus](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.1.1) | 4x | ESRGAN / PTH | BSD-3-Clause |
| [4x-realesr-general-wdn-x4v3](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0) | 4x | Compact / PTH | BSD-3-Clause |
| [4x-UltraSharpV2](https://openmodeldb.info/models/4x-UltraSharpV2) | 4x | DAT / safetensors, ONNX | CC-BY-NC-SA-4.0 |
| [4x-Remacri](https://openmodeldb.info/models/4x-Remacri) | 4x | ESRGAN / PTH | CC-BY-NC-SA-4.0 |
| [4x-SPANkendata](https://openmodeldb.info/models/4x-SPANkendata) | 4x | SPAN / ONNX | CC-BY-SA-4.0 |
| [4x-LexicaHAT](https://openmodeldb.info/models/4x-LexicaHAT) | 4x | HAT / PTH | CC-BY-4.0 |
| [2x-NomosUni-span-multijpg](https://openmodeldb.info/models/2x-NomosUni-span-multijpg) | 2x | SPAN / PTH, Google Drive | CC-BY-4.0 |

```bash
rastermoves models
rastermoves models --tag photo
rastermoves models --architecture span --scale 2
rastermoves info 4x-UltraSharpV2

# Import the current catalogue metadata, not every model's weights
rastermoves sync
rastermoves models --json > catalogue.json
```

`sync` consumes OpenModelDB's exported JSON catalogue, with its official repository
archive as a fallback. Every valid model entry becomes a separate data-driven plugin.
The importer retains its architecture, channels, native scale, tags, source URLs,
formats, byte sizes, and checksums. Unsupported formats remain visible rather than
being mislabeled as runnable. The catalogue endpoint and remote downloads were not exercised in this release
validation; local schema and fallback fixtures were tested.

For an unbundled model, pass the exact OpenModelDB ID or model-page URL. It is fetched
individually on first use, without requiring a full sync:

```bash
rastermoves info https://openmodeldb.info/models/4x-LexicaHAT
rastermoves upscale input.png -o output.png -m https://openmodeldb.info/models/4x-LexicaHAT

# Import from a local OpenModelDB checkout, useful offline or with a pinned revision
rastermoves sync --source /path/to/open-model-database/data/models --offline
```

**Catalogue coverage is not universal inference compatibility.** A model must have a
supported resource, a working source, and an architecture understood by the installed
backend. New architectures, unsupported hosts, face-alignment workflows, multi-input
models, video models, and archive-only packages can require an additional plugin.
No remote repository Python code is loaded or installed automatically.

## Compare every model

```bash
# All registered models: bundled, previously synced, and your custom plugins.
rastermoves upscale input.png --all-models -o comparison

# Refresh the full OpenModelDB catalogue first, then attempt every entry.
rastermoves upscale input.png --all-models --sync-models -o full-comparison

# Inspect the planned models, licences and filenames without downloading weights.
rastermoves upscale input.png --all-models --sync-models --dry-run -o full-comparison

# Retry failures/interrupted models; reuse only checksum-verified matching results.
rastermoves upscale input.png --all-models --resume -o full-comparison
```

Each model runs sequentially and is released before the next one. Successful models
produce `model-MODEL_ID.png` and a provenance sidecar. `summary.json` records every
selected model's success, failure or interruption and is updated as the run proceeds.
Failures do not stop later models; the command exits **1** if any model fails, **130**
on Ctrl+C, or **0** when all models succeed or are reused.

`--all-models` by itself does **not** refresh metadata or secretly download the entire
remote catalogue. Add `--sync-models` (or run `rastermoves sync`) for that. A fresh
installation knows twelve model plugins. Full-catalogue comparisons can download many
large checkpoints. Catalogue membership is not a guarantee of runtime compatibility:
unsupported architectures, unavailable hosts and missing runtimes are recorded as
failures, not presented as successful results. Each model's licence still applies.

Use a new output folder, `--resume`, or `--overwrite` explicitly. Standard tile,
precision, device, final-size, format, alpha, offline and checksum options also apply.
One device and precision apply to the whole sweep. If only particular models reject
that combination, keep the original `summary.json` and rerun those model IDs into a
separate folder with compatible settings and the same final-size option; changing
device or precision is not a valid `--resume` of the original comparison.
See [all-model comparisons](docs/ALL_MODELS.md) for details and resume boundaries.

## Memory, tiling and image handling

```bash
# Smaller tiles to reduce inference VRAM requirements
rastermoves upscale input.png -o output.png --tile 128 --overlap 24 --tile-pad 16

# Whole-image inference, when memory permits
rastermoves upscale input.png -o output.png --tile 0

# CUDA half precision only for PyTorch models that explicitly support it
rastermoves upscale input.png -o output.png --device cuda --precision fp16
```

Tiles overlap and are feather-blended, with an additional context halo to reduce
boundary artifacts. Sizes are in input-image pixels. Overlap must be smaller than
the tile size. Spandrel's descriptor handles model-specific input padding and cropping;
ONNX constraints can be supplied in a manifest. GPU out-of-memory failures during
supported tiled inference trigger smaller-tile retries. Model loading failures and
host RAM exhaustion do not receive that recovery.

Global-context models can behave differently on tiles. The tool respects a Spandrel
model's discouraged/internal tiling guidance and runs a whole-image pass unless
`--force-tiling` is supplied. That override may trade image consistency for lower VRAM.
There is no promise that feathering eliminates every neural-model boundary artifact.

Tiling limits inference VRAM, **not total output RAM**. Native-scale results are
accumulated in host memory before final resizing. The default native AND final output
limit is 64 megapixels; increase `--max-output-mp` only with sufficient memory. A
3000x3000 input at 4x produces a 144-megapixel intermediate even when the final target
is 3000 pixels wide, so it exceeds the default limit. The float RGB accumulation
buffer plus weights alone uses about 16 bytes per native output pixel, before other
arrays, inference workspaces and encoded output.

Input PNG, JPEG, WebP, BMP and TIFF are supported via Pillow. Output supports PNG,
lossless WebP, JPEG quality 95 and TIFF. The pipeline applies EXIF orientation and
converts embedded profiles to sRGB. Alpha is handled separately using Lanczos by
default; `--alpha model` sends the alpha channel through the model too. Transparent
JPEG output is rejected rather than silently flattened. Input files are never
replaced in place; overwriting an existing destination requires `--overwrite`.

This version is an **8-bit still-image tool**. HDR/high-bit-depth input, animated
images and multi-page inputs are rejected. EXIF metadata is intentionally not copied:
orientation has been applied and stale dimensions/GPS fields are omitted. Neural
upscaling can invent or alter detail; it is not forensic reconstruction.

## Optional generative detail refinement

The reusable Python refiner also accepts the [ControlNet catalogue](docs/CONDITIONING.md#source-structure-guidance-in-tiled-refinement)
in source version 0.9.1. Add `RefineOptions(controlnets=(ControlNetSelection("sd15-canny",
scale=0.75, end=0.85, preprocessor="canny"),))` to anchor generated detail to the
current image's edges. It builds the edge map before splitting the image into
overlapping tiles; source and guide receive identical crops and padding.
Explicit selections replace the implicit Tile network, so a single Canny model
does not load an unused Tile model. Tile + Canny and externally prepared maps
are also supported. Omitted selections keep existing refinement behaviour.
Fractional seeds, prompt morphs, source alpha, protection masks and colour
matching still use the same reusable session. See the
[runnable example](examples/source_structure_refinement.py).

Blend model-encoded prompts with `--prompt-to` and `--prompt-mix`.
For diffusion refinement, `--seed 1842.5` starts halfway between the noise
of seeds 1842 and 1843. [See the settings](docs/REFINEMENT.md#fractional-refinement-seeds)
or [watch the actual noise change at 60 fps](docs/noise-path.mp4).

RasterMoves can now **upscale, then refine at the same dimensions**, or refine an
already enlarged image. The independent `sd15-tile` and `sdxl-tile` workflows use
ControlNet Tile with image-to-image diffusion. This synthesises plausible detail;
it is **not verified recovery of information**. Refinement is always opt-in on
`upscale`. Ordinary upscaling, model IDs and existing defaults are unchanged.

```bash
# Add the separate diffusion extra. Install the appropriate PyTorch build for your hardware.
python -m pip install -e ".[refine,trace]"

rastermoves refiners
rastermoves upscale input.png -o enhanced.png --refiner sd15-tile --seed 123 --trace
rastermoves refine already-upscaled.png -o enhanced.png --refiner sdxl-tile --seed 123

# White mask pixels protect lettering/faces; mask dimensions must match the working image.
rastermoves refine already-upscaled.png -o enhanced.png --protect-mask protected.png

# Preview without weight downloads, or resume a verified result / interrupted workflow.
rastermoves refine already-upscaled.png -o enhanced.png --dry-run
rastermoves refine already-upscaled.png -o enhanced.png --resume
```

Every workflow saves **`enhanced.baseline.png`** and its report before attempting
refinement, plus **`enhanced.png.json`** with component revisions, checksums, seeds,
parameters and actual denoising-step counts. Failed refinement preserves the baseline;
`--resume` verifies hashes and can reuse it. Outputs must be lossless PNG/WebP/TIFF.
Transparency is retained and fully protected pixels are restored from the baseline.

Weights are **multi-gigabyte, first-use downloads**, pinned to specific Hugging Face
commits. No repository Python code is downloaded/executed. The SD1.5 Tile checkpoint
uses restricted tensor-only loading; other components require safetensors. Full-precision
files are downloaded and cast for inference; low GPU precision does not reduce download
size. Component licences apply separately. `--offline` requires all pinned files cached.

`--refine-tile` and `--refine-overlap` control diffusion independently of existing
upscaler tiles. On CUDA, `--refine-offload model` trades speed for reduced resident GPU
memory. Existing `--trace` records refinement stages, with CUDA allocator peaks included
in refinement reports when applicable. CPU/MPS routes exist but hardware performance is
not promised. Tiling bounds inference work, not total output-buffer RAM.

The heavy `refine` extra is intentionally **not part of `all`, default dependencies,
or the default CPU container**. Use `.[all,refine]` explicitly for both toolsets.
`upscale --all-models --refiner sd15-tile` applies just that refiner to every selected
upscaler; there is no implicit refiner/seed cross product. See the
[complete refinement guide](docs/REFINEMENT.md) for presets, masks, caching, resume,
plugins, test limitations, and the Python API.

## Downloads, verification and offline use

Hugging Face sources use `huggingface_hub.hf_hub_download`. Other supported sources
include GitHub releases/raw files and ordinary HTTPS file links. Individual Google
Drive file links use the optional `gdrive` extra. Listed mirrors are tried in order
of provider preference: Hugging Face, direct HTTPS, then Google Drive. It does not
search for similarly named models and silently substitute third-party weights.

```bash
rastermoves download 4x-realesr-general-x4v3 --strict-checksums
rastermoves upscale input.png -o output.png --offline

# Global flags go BEFORE the subcommand
rastermoves --cache-dir ./model-cache download 4x-UltraSharpV2 --backend spandrel
rastermoves --cache-dir ./model-cache upscale input.png -o output.png -m 4x-UltraSharpV2 --offline
```

By default, model data is kept in `models/` at the RasterMoves source-project root,
so downloaded and partially downloaded weights stay with the checkout instead of an
opaque global system cache. `/models/` is gitignored. For an installed package where
no source checkout can be located, the fallback is `./models` in the current working
directory. `RASTERMOVES_CACHE` or `--cache-dir` still overrides this location, and
`RASTERMOVES_PROJECT_ROOT` can explicitly identify the project root.
`RASTERMOVES_OFFLINE=1` disables network use through the tool. The model directory
contains `weights`, `huggingface`, `diffusion-hub`, `catalog.json`, and
`imported-models` as needed. Hugging Face's own cache and the verified weight copy can
consume duplicate disk space. Once the verified copy exists, inference needs only that
copy.

A publisher SHA-256, when supplied, is checked on every cache use. Files without a
publisher checksum get a local integrity receipt, which detects later corruption
but does not authenticate their origin. `--strict-checksums` rejects those files.
Partial or failed downloads are not published as complete cached weights; file locks
protect concurrent writes. The tool rejects HTML error pages and Git LFS pointers.
A checksum mismatch is an error, not permission to use the changed file.

Use `HF_TOKEN` for a Hugging Face account when necessary. The token is handled by the
Hub library, never attached to arbitrary HTTP model sources. Public models usually
do not require an account. Gated models may require accepting their terms first.

Mega links, pCloud share pages, Drive folders, and compressed archive resources are
not automatically resolved. Download those manually through their normal provider,
then use a local file:

```bash
rastermoves upscale input.png -o output.png --model-file /path/to/model.safetensors
rastermoves upscale input.png -o output.png --model-file /path/to/model.onnx --native-scale 4
```

Adding `-m MODEL_ID` to a local-file run verifies matching manifest checksums and
metadata when available. Standalone local ONNX defaults to RGB NCHW; nonstandard
layout/channel contracts need a manifest. TorchScript is deliberately unsupported.

## Timing and resource traces

```bash
python -m pip install -e ".[trace]"  # Also included in .[all] and .[dev]

# A single image: output.png.trace.json (a new numbered file if it already exists).
rastermoves upscale input.png -o output.png --trace

# One timeline for an entire model comparison, with per-model metrics in summary.json.
rastermoves upscale input.png --all-models -o comparison --trace

# Named trace; --trace-file enables recording even without --trace.
rastermoves upscale input.png -o output.png --trace-file timings/run-01.json --trace-interval 0.1
```

Traces contain wall time, process CPU time/utilization, resident/virtual memory and
thread counts, plus system available-memory context. Timed stages distinguish model
loading, downloads/cache verification, inference, postprocessing and output writing.
Open the **Chrome JSON** trace in [Perfetto](https://ui.perfetto.dev/) to inspect the
stage timeline alongside resource counters, or read the JSON directly. A concise
run summary is printed to stderr. Batch/all-model defaults are `OUTPUT_DIR/trace.json`.

This is **process-level sampling**, not GPU profiling or exact allocation tracking:
100% CPU means one logical CPU, multi-core use can exceed 100%, and memory peaks are
sampled estimates that include runtime/allocator memory. Tracing is off by default;
no sampler, trace files or psutil import are used until enabled. See the
[tracing guide](docs/PROFILING.md) for fields, limitations, failure handling, resume and
Python API usage.

## Python API

```python
from rastermoves import Upscaler

with Upscaler("4x-realesr-general-x4v3", device="auto") as upscaler:
    upscaler.upscale_file(
        "input.png", "output.png",
        tile=256, overlap=32, tile_pad=16,
        report=True,
    )
    print(upscaler.last_report)
```

The same session can process many images without reloading the model. `upscale_image`
accepts and returns a Pillow image. Sessions are not thread-safe; use separate sessions
or external serialization. See `examples/batch_api.py` and [the plugin guide](docs/PLUGINS.md).

## Part of DanceFlow

**RasterMoves** is the image-upscaling and enhancement component of the DanceFlow
family, alongside **KeywordMoves**, **StemLab**, **DanceMoves**, and **DanceRudiments**.
It runs as a standalone Python library or command-line tool; it does not require those
other components to be installed. The package, Python import, and executable all use
`rastermoves`.

Version 0.1.1 renamed the original UpscaleLab package. See the
[migration guide](docs/MIGRATION.md) for import, command, plugin, environment-variable,
and existing-cache changes, and the [changelog](CHANGELOG.md) for release details.

## Agent skill: use and improve RasterMoves

The repository includes the discoverable
[`$use-and-improve-rastermoves`](.agents/skills/use-and-improve-rastermoves/SKILL.md)
skill for image-upscaling work. It wraps the existing CLI and API guidance in a
continuous improvement loop: verify the image and provenance, capture friction from
the real run, make the smallest reusable improvement, test it, document it here, then
commit and verify the focused patch on GitHub.

![Six-step RasterMoves loop from intentional image run through verification, workflow improvement, documentation and verified GitHub commit](docs/assets/rastermoves-improvement-loop.png)

The loop keeps image results and reusable tool changes connected without committing
private inputs, model weights or unsupported claims.

Example requests:

```text
Use $use-and-improve-rastermoves to upscale this cover to 3000 pixels wide, preserve
transparency, verify the output, and improve any reusable part of the workflow you find.

Use $use-and-improve-rastermoves to compare suitable photo models on this image, explain
the visible trade-offs, and turn the clearest workflow gap into a tested patch.
```

Each resulting improvement adds a concise reproducible command or API example to this
README. Add a labelled before/after screenshot or equal-coordinate 100% crops under
`docs/assets/` only when they materially demonstrate a visual change, comparison, or
diagnostic; text-only changes and private source images do not need screenshots. The
skill's [evaluation checklist](.agents/skills/use-and-improve-rastermoves/references/evaluation-checklist.md)
defines the evidence, visual checks, and screenshot standard.

The skill does not make generative detail factual, waive model licences, permit private
inputs to be committed, or turn a local commit into proof that GitHub received it.

## Validation and development

```bash
python -m pip install -e ".[dev]"
python -m pytest -q

# Download and run two actual small models: requires both runtimes and network access
python -m pip install -e ".[torch,onnx,dev]"
# Linux / macOS:
RASTERMOVES_LIVE=1 python -m pytest -q tests/test_live.py
# Windows PowerShell, instead:
# $env:RASTERMOVES_LIVE = "1"
# python -m pytest -q tests/test_live.py
```

The supplied local verification covers cache integrity, catalogue parsing, safe
checkpoint loading, image processing, tiled inference, backend contracts and CLI
behavior. **Real pretrained-model smoke tests were not run in the build environment**,
where the Spandrel and ONNX runtimes are not installed. This rename validation
did not download weights or attempt live pretrained inference.
See [TESTING.md](docs/TESTING.md) for the exact results and distinctions between real
PyTorch operations, stubbed adapters, and unrun live integrations.

```bash
python -m build
```

A GitHub Actions workflow is included for offline tests and an opt-in manual live
smoke-test job. No repository was created and no release was published automatically.

## Automated releases and containers

The [Release workflow](.github/workflows/release.yml) tests the tagged source, builds
and validates its wheel/source distribution, then publishes to **PyPI**, **GitHub
Releases**, and **GHCR**. **TestPyPI** and a **Docker Hub** mirror are optional.
Configure Trusted Publishing once, then push a tag matching both version declarations:

```bash
git tag -a v0.2.0 -m "RasterMoves 0.2.0"
git push origin v0.2.0
```

Production uploads do not run on ordinary branch pushes or pull requests. The
repository must contain the workflow at the tagged commit. See
[RELEASING.md](docs/RELEASING.md) for exact setup fields, first-release instructions,
TestPyPI rehearsals, failure recovery, and Docker commands. Neither the wheel nor the
container includes pretrained weights; they download on demand. The supplied
`linux/amd64` container includes CPU PyTorch/Spandrel and ONNX Runtime; GPU use remains
available through the native Python installation.

After a successful production publication:

```bash
python -m pip install "rastermoves[all]"
docker run --rm ghcr.io/kieransimkin/rastermoves:0.2.0 --version
```

## Agents and contributors

Agents using RasterMoves should inspect its available capabilities, use them fully where they fit the task, and look for useful improvements wherever possible. When a required feature is missing, or a reusable reliability, usability, performance or documentation gap is found, improve this tool rather than maintaining a separate workaround. If no worthwhile change is justified, explain why.

Submit every improvement as a pull request to [RasterMoves](https://github.com/kieransimkin/RasterMoves/pulls), with relevant tests, documentation and a reproducible example. Follow [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md) for the contribution and validation workflow.

Project website: [https://kieransimkin.co.uk/danceflow/](https://kieransimkin.co.uk/danceflow/).

## Licence and references

Project source: GPL-3.0-only. Model weights retain their own licences and are not
included or relicensed. In particular, UltraSharpV2 and Remacri are recorded as
non-commercial models. A model being downloadable does not grant commercial rights.
Review the creator's terms separately. See `LICENSE`, `THIRD_PARTY_NOTICES.md`,
[SECURITY.md](docs/SECURITY.md), and [SOURCES.md](docs/SOURCES.md).


## Reliable Python tests on Windows

Run focused tests through `pwsh ./scripts/Invoke-Tests.ps1 <test-path> [...]`.
The wrapper probes create/read/atomic-rename/delete access before collection,
uses a unique per-run root beneath `%LOCALAPPDATA%/<project>/pytest-tmp` on
Windows, redirects Python process temporary files, pytest's `--basetemp` and cache,
then removes only that run's directory and restores the caller's environment.
This avoids stale or sandbox-altered `%TEMP%\pytest-of-*` ACLs and prevents
parallel checkouts from sharing a pytest root.

Repository text is stored and checked out as LF through `.gitattributes`;
declared binary media, archives, fonts and model formats remain byte-exact.

An omitted test selection fails closed. Use `-FullSuite` only for an explicit
release or whole-environment diagnostic; routine local work should select the
affected tests, while GitHub Actions owns the complete platform matrix.

This is a command-line environment-isolation contract, so screenshots or video
would not add reliable evidence. The probe messages, selected test output and
process exit code are the verification evidence.


Developer setup: see [cross-platform repository hygiene](docs/repository-hygiene.md).

### Model acquisition progress

The existing download progress callback now reports waiting for a model cache lock (with elapsed time and no invented byte total), including while another process is acquiring weights. Cancellation and verified-cache semantics remain intact.

### Registered overscan zoom layers (native structure + high-band detail)

For continuous zooms, `overscan-layer` creates one 2× larger full RGB layer
whose world bounds equal the preceding **accepted nominal crop**, not the
display-blended frame. Its exact central crop is the next layer's nominal
image. The separate structure/detail recipe is explicit and leaves ordinary
upscale/refine defaults unchanged.

Install the optional `rastermoves[overscan]` runtime (CUDA for diffusion;
CPU ONNX for SPAN). Place the exact SD-Turbo FP16 snapshot and pinned SD1.5,
Canny ControlNet and SPAN assets in local caches first. The command uses
offline-only assets, validates their identity and fails rather than swapping
model families or falling back to CPU diffusion.

```sh
rastermoves --cache-dir ./models overscan-layer parent.png -o depth-01 \
  --parent-zoom 1 --parent-bounds 0 0 1 1 \
  --structure-prompt "continuous engraved contours" \
  --detail-prompt "fine etched lines and tiny geometric ornament" \
  --turbo-root ./models/sd-turbo --device cuda:0
```

The native API and CLI report one VibeFlow progress card per real invocation,
with measured, coalesced verified tile counts. A newly accepted nominal crop
is published once, after the final receipt is written. Nested structure previews
are suppressed for this workflow to avoid duplicate tile popups; cached
acceptance is verified without republishing the bitmap. Headless
`VIBEFLOW_AUTOSTART=0` retains the producer socket. Use a matching VibeFlow
0.3.4 tray: earlier running trays with a different registry cannot discover the
new producer, and notification publication is best-effort, not delivery proof.

Use `--dry-run` to validate geometry without inference; `--max-new-tiles N`
and `--resume` to continue only completed, verified tile boundaries in the
same workspace. An unmatched native intent fails closed. The JSON acceptance
record `final.json` binds the exact parent and geometry, whole-field receipt,
tile receipts, full image and nominal crop. A failed quality gate produces
no accepted final record. If RGB gamut clipping alone spoils the high-band
acceptance, a bounded deterministic projection of the same generated residual
may restore it without new inference; passing original results remain unchanged.
See [registered overscan details](docs/REFINEMENT.md#registered-overscan-zoom)
and [the Python example](examples/registered_overscan.py).

Native fast-field assembly defaults to bounded 512-row float32 overlap stripes, directly quantized into a disk-backed RGB8 field in the same global tile-addition order. See [native fast-field recipe](docs/fast-native-full-field-recipe.md); raw tiles, model identity, manual review and physical admission remain independent.
