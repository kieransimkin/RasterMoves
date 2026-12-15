# Native image diffusion (stable-diffusion.cpp)

RasterMoves prefers an installed compatible native engine in **Auto** mode. It
continues to use Diffusers for SD and dataset-trained FLUX LoRAs, existing dedicated SD inpainting, Klein KV,
and the explicit SANA/Z-Image/PixArt Diffusers variants. If a native run fails, it reports
that failure instead of silently starting an alternative multi-GB download.
Only image-output recipes are exposed. Language/vision encoders are components,
not additional model-picker entries. Existing upscaling and refinement routes are unchanged.

## Setup

Install the existing RasterMoves application and dependencies normally. Download
an appropriate `sd-cli` binary and matching backend libraries from the official
[stable-diffusion.cpp releases](https://github.com/leejet/stable-diffusion.cpp/releases),
or build the source revision used for the command-line contract:

```powershell
git clone https://github.com/leejet/stable-diffusion.cpp.git tools/stable-diffusion.cpp
cd tools/stable-diffusion.cpp
git checkout bb5af6a8ae0eb55b76586a1b0874e11dfdd701b3
git submodule update --init --recursive
cmake -S . -B build -DSD_CUDA=ON
cmake --build build --config Release -j 8
cd ../..
$env:RASTERMOVES_SD_CPP = (Resolve-Path tools/stable-diffusion.cpp/build/bin/Release/sd-cli.exe).Path
```

The exact executable output directory varies by CMake generator; point the
variable at the actual `sd-cli.exe` (or `sd-cli` on Linux/macOS). Keep the required
shared libraries beside the executable. See the upstream build guide for the
CUDA toolkit, Visual Studio C++ toolchain, Vulkan or Metal requirements. A CUDA
build is recommended on NVIDIA GPUs. RasterMoves checks the executable's
`--version`, `--help` and `--list-devices` before downloading weights. No binary is
silently downloaded or executed from model repositories.

```powershell
rastermoves generate -m z-image-turbo --backend auto --device cuda --prompt "A photo of a mountain lake" --width 768 --height 768 -o z.png
rastermoves edit source.png -m flux3-image-klein --backend sd.cpp --device cuda --prompt "Make the sky golden" -o edit.png
rastermoves repaint source.png --mask mask.png -m flux1-fill-dev --backend sd.cpp --device cuda --prompt "A green garden" -o fill.png
rastermoves generate -m sana-sprint-0.6b --backend diffusers --device cuda --prompt "A blue ceramic vase" -o sana.png
```

## Hardware and memory

The native CLI chooses a GPU automatically (CUDA, Vulkan, Metal in that order)
when Device is Auto. Choose `cpu` explicitly if desired; absence of a GPU does
not silently start a native CPU render. Use Auto offload and a zero VRAM budget
for automatic memory fitting, or set `--vram-gb 7` on an 8 GiB card, `11` on 12 GiB,
or `15` on 16 GiB cards as initial budgets. These limits are passed to the native
memory manager, not guarantees about peak allocations. VAE tiling and automatic
attention selection are enabled. Explicit `none` disables auto-fit. Choose a
smaller output or stronger weight quantization when a recipe exceeds memory.
The first implementation pins a specific weight variant per recipe; it does not
substitute lower-quality quantization behind the user's back.

All new native components are pinned to immutable Hub revisions and checked
against published SHA-256/Git blob digests on first use, with receipts stored in
the project's ignored `models/native-manifests/`. Downloaded files use the same
project-local Hub cache. Exact named local files under `models/checkpoints/`
can be reused; absent a pinned receipt, trusted local-only files are hashed but
not publisher-verified, and strict checksum mode rejects them. Offline mode
requires local files or a previously resolved manifest and cached weights.
Review the model card and license for every model and encoder, especially gated
FLUX, SD3.5, Qwen and Gemma components. HF_TOKEN and accepted model terms may be
required. GPU budget estimates assume sufficient system RAM and disk space;
16–32 GB of RAM or more is advisable with large quantized models. Full BF16
SANA/Z-Image checkpoints and 20B models may need more. Native SD1.5 does not
include the Diffusers safety checker; choose Diffusers for that existing pipeline.
Native LoRA support is not yet integrated; SD and dataset-trained FLUX LoRA workflows stay on
Diffusers. PixArt Alpha/Sigma dataset training uses separate explicit Diffusers
recipes; the native PixArt Sigma recipe remains unchanged. Native Qwen 2.1 generation preserves alpha if the engine returns RGBA;
editing preserves the input alpha, consistent with the current wizard.

## Model catalogue

The following deployment targets are estimates, not measured minimum VRAM.
Model-specific settings and available workflows are in the model chooser. The
original FLUX variants retain their verified Q5_K_S transformer files; native
recipes use compatible separate conditioning components. Q5_K_S may still be
large for an 8 GB card. See the model-card links before using weights commercially.

| Model ID | Engine / workflow | Strengths | Limitations | Estimated GPU target |
|---|---|---|---|---|
| `sd15` | Native: generate, edit | Small, fast, enormous checkpoint and LoRA ecosystem. | Lower native resolution and weaker text rendering; native backend does not include Diffusers' SD1.5 safety checker. | 4–8 GB; start at 512 px. |
| `sdxl` | Native: generate, edit | Mature 1024 px ecosystem, good detail and style range. | Slower than distilled models; text and complex instructions can fail. | 8–12 GB; auto-fit or CPU weight residency on 8 GB. |
| `flux1-dev-q5-k-s` | Native: generate, edit | Good prompt adherence and photorealism. | Large transformer; many steps and T5 overhead. | 12–16 GB preferred; 8 GB needs aggressive offload. |
| `flux1-kontext-dev-q5-k-s` | Native: edit | Instruction-based edits and reference consistency. | Can alter unrequested details; no exact mask preservation. | 12–16 GB preferred; 8 GB with offload. |
| `flux1-schnell-q5-k-s` | Native: generate, edit | Four-step, permissively licensed generation. | Less fine control than Dev and still a large transformer. | 8–16 GB with offload. |
| `flux2-klein-4b-q5-k-s` | Native: generate, edit | Fast four-step generation and reference editing. | Less detail and fidelity than 9B in demanding scenes. | 8 GB with Q5/Q4 encoder and auto-fit. |
| `flux2-klein-9b-q5-k-s` | Native: generate, edit | Better detail and reference consistency than 4B. | Larger text encoder and greater memory use. | 12–16 GB preferred; 8 GB offload. |
| `flux2-klein-base-4b-q5-k-s` | Native: generate, edit | Greater sampling and creative control than distilled 4B. | Many more steps. | 8–12 GB with offload. |
| `flux2-klein-base-9b-q5-k-s` | Native: generate, edit | Flexible high-quality reference generation. | Long sampling and heavy encoders. | 12–16 GB; substantial RAM. |
| `z-image-turbo` | Native: generate | Eight-step photorealistic generation, good prompt adherence and text. | Less flexible than Base; native recipe is generation only. | 8 GB starting target; 12–16 GB more headroom. |
| `z-image-base` | Native: generate | More flexible, diverse sampling and negative prompts. | Slower than Turbo; native recipe is generation only. | 8–12 GB with offload; 16 GB gives more headroom. |
| `moss-image-base` | Native: generate | Detailed text rendering, graphic design and composition. | Heavy 9B conditioning encoder; specialist layout and HQ editing inputs not wired in this recipe. | 8–16 GB with native offload; 16–32 GB system RAM or more. |
| `moss-image-sft` | Native: generate | Detailed text rendering, graphic design and composition. | Heavy 9B conditioning encoder; specialist layout and HQ editing inputs not wired in this recipe. | 8–16 GB with native offload; 16–32 GB system RAM or more. |
| `flux3-image-klein` | Native: generate, edit | Reference-aware editing, typography and strong visual consistency. | New architecture; multi-reference and layout-box controls are not exposed by this single-image wizard. | 12–16 GB preferred; 8 GB may require substantial CPU offload. |
| `flux3-image-klein-base` | Native: generate, edit | Reference-aware editing, typography and strong visual consistency. | New architecture; multi-reference and layout-box controls are not exposed by this single-image wizard. | 12–16 GB preferred; 8 GB may require substantial CPU offload. |
| `qwen-image-2-1` | Native: generate, edit | Typography, instruction edits and RGBA output. | Vision encoder is large; editing needs a matching vision projector. | 12–16 GB preferred; 8 GB requires significant offload. |
| `qwen-image-2512` | Native: generate | Strong text rendering, realism and complex compositions. | 20B transformer; slow and RAM-heavy below 16 GB. | 16 GB recommended; 32 GB system RAM or more; 8 GB not recommended. |
| `qwen-image-edit-2511` | Native: edit | Instruction editing with subject and identity consistency. | Large 20B transformer and vision encoder, no precise mask guarantee. | 16 GB recommended, 32 GB or more RAM; heavy offload on smaller cards. |
| `sd35-medium` | Native: generate | Efficient general-purpose generation and composition. | Three encoders increase memory; community support less mature than SDXL. | 8–12 GB with offload, more RAM for T5. |
| `sd35-large-turbo` | Native: generate | Four-step generation and strong prompt adherence. | Large transformer and three encoders; distilled guidance is fixed. | 12–16 GB with offload; 8 GB may be slow. |
| `pixart-sigma` | Native: generate | Efficient high-resolution composition and low denoiser memory. | T5 encoder dominates memory; generation only. | 8 GB with offload; 12–16 GB comfortable target. |
| `iris-3b` | Native: generate | Pixel-space image generation without a VAE. | Large pixel tensors and newer, less-tested ecosystem; short captions. | 8–12 GB starting target at moderate resolutions; 16 GB more headroom. |
| `flux1-fill-dev` | Native: repaint | Dedicated high-quality masked inpainting, strong contextual completion. | Large model, slower than SD inpainting; FLUX licence terms apply. | 12–16 GB recommended with quantized weights; 8 GB heavy offload. |
| `instruct-pix2pix` | Native: edit | Lightweight instruction-based image edits. | Older model, limited high-resolution fidelity and identity consistency. | 4–8 GB; 512 px starting target. |
| `sdxl-lightning-2step` | Native: generate | Very fast 1024 px generation, useful for iterative visual design. | Fixed distilled schedule and guidance; less flexible than SDXL Base. | 8 GB with auto-fit; 12 GB gives more room for full-resolution sampling. |
| `sdxl-lightning-4step` | Native: generate | Very fast 1024 px generation, useful for iterative visual design. | Fixed distilled schedule and guidance; less flexible than SDXL Base. | 8 GB with auto-fit; 12 GB gives more room for full-resolution sampling. |
| `sdxl-lightning-8step` | Native: generate | Very fast 1024 px generation, useful for iterative visual design. | Fixed distilled schedule and guidance; less flexible than SDXL Base. | 8 GB with auto-fit; 12 GB gives more room for full-resolution sampling. |
| `z-image-turbo-diffusers` | Diffusers: generate, edit, repaint | Fast generation; conventional img2img and mask-limited repaint. | Full precision weights require offloading; no negative prompt on the distilled variant. | 12–16 GB with CPU offload; 8 GB may need sequential offload and considerable RAM. |
| `z-image-base-diffusers` | Diffusers: generate, edit, repaint | Creative control, negative prompts and img2img/inpainting. | More steps and large full precision weights. | 12–16 GB with offload; 8 GB is a stretch. |
| `sana-sprint-0.6b` | Diffusers: generate | Very fast one-to-four-step 1024px image generation. | Fewer sampling controls; no negative prompt or editing in this recipe. | 8 GB with BF16 CPU offload; 12 GB more headroom. |
| `sana-sprint-1.6b` | Diffusers: generate | Very fast one-to-four-step 1024px image generation. | Fewer sampling controls; no negative prompt or editing in this recipe. | 8 GB with BF16 CPU offload; 12 GB more headroom. |
| `sana-1-5-1.6b` | Diffusers: generate | Efficient high-resolution generation with a compact latent space. | Gemma encoder and full precision transformer consume memory; generation only. | 8–12 GB with offload. |
| `sana-1-5-4.8b` | Diffusers: generate | Efficient high-resolution generation with a compact latent space. | Gemma encoder and full precision transformer consume memory; generation only. | 12–16 GB with offload; 8 GB sequential offload. |

SDXL Lightning uses its corresponding 2/4/8-step full checkpoint and explicit
Euler trailing sigmas. InstructPix2Pix requires a trusted converted single-file
checkpoint named `instruct-pix2pix.safetensors`; its upstream Diffusers directory
is not a native single-file checkpoint. A local file in this slot is not silently
substituted with a different model. Reference editing accepts one image in the
current wizard. Dedicated mask repaint always restores unselected pixels.

### Deferred routes

SD-Turbo is now a native Generate/Edit recipe. SeedVR2 and the separately
configured SUPIR runtime use the dedicated [restoration workflow](RESTORATION.md),
not this diffusion picker. Iris Turbo, FLUX Canny/Depth/Redux and other specialist
restoration, structural conditioning, multi-reference and layout-box inputs are
not included as runnable recipes. They need separate input/output contracts and integration
tests. Upstream architecture support alone does not establish a RasterMoves
workflow or performance. No unsupported placeholder entries appear in the picker.

### Qualification

The native command contract is based on upstream commit
`bb5af6a8ae0eb55b76586a1b0874e11dfdd701b3`. Regression tests use a fake CLI and
synthetic files/images to test dispatch, argument construction, cancellation,
checksums, output validation, compositing and GUI navigation. This patch does
not establish actual pretrained CUDA/Vulkan/Metal inference, benchmark speed,
VRAM requirements, native packaging or output quality. Use `--backend diffusers`
for an existing route if the native engine is not suitable, and compare output
and performance on the target GPU before declaring the native route superior.
