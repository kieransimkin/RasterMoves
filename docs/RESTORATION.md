# Generative restoration and Real-ESRGAN

Choose **Improve existing image → Restore / generative upscale** for SeedVR2
or SUPIR. Browse for a still image, select a model, choose 1–4× scale and run
with **Go!**. The wizard compares the original and the restored image. The
ordinary **Upscale** workflow and `upscale` command continue to use the tiled
Spandrel/ONNX model catalogue, including Real-ESRGAN. No restoration model is
silently used as a generic tiled upscaler, and no video route is implied.

| Model ID | Strengths | Limitations | Estimated VRAM starting target |
| --- | --- | --- | --- |
| `sd-turbo` | Native 512 px, 1–4 steps, rapid generation/img2img | Weaker detail and prompt adherence; no negative prompt/LoRAs | 4–8 GB |
| `seedvr2-3b-int8` | Single-step detail recovery, no text encoder | Can invent detail, whole-frame processing | 8–12 GB |
| `seedvr2-7b-sharp-int8` | Larger, sharper detail recovery | Higher memory use, can invent texture | 12–16 GB |
| `supir-v0q` | Quality-oriented restoration for degraded photos | Can hallucinate detail; external runtime; restricted licence | 16 GB or more |
| `supir-v0f` | Fidelity-oriented restoration for light degradation | Less aggressive; external runtime; restricted licence | 16 GB or more |
| `2x-realesrgan-x2plus` | Native 2× photo enlargement | GAN texture artifacts possible | 2–4 GB tiled |
| `4x-realesrgan-x4plus` | General-purpose sharp 4× photo enlargement | Can oversharpen | 2–4 GB tiled |
| `4x-realesrgan-x4plus-anime-6b` | Small anime/illustration RRDB model | Less suitable for photos | 2–4 GB tiled |
| `4x-realesrnet-x4plus` | MSE-oriented, smoother photo enlargement | Can oversmooth | 2–4 GB tiled |
| `4x-realesr-general-x4v3` | Very small, fast general SR | Less powerful denoise/deblur | 2–4 GB tiled |
| `4x-realesr-general-wdn-x4v3` | Weaker denoising preserves grain | Residual noise | 2–4 GB tiled |
| `4x-realesr-animevideo-v3` | Small, fast animation frame SR | No temporal model; limited photographic quality | 2–4 GB tiled |

These are estimated starting targets, not measured VRAM requirements. Source
resolution, GPU backend, tile size and weight placement affect memory use.
SeedVR2/SUPIR can synthesize plausible details that were not in the original.

## SD-Turbo and Real-ESRGAN

SD-Turbo uses its published single-file checkpoint and an epsilon-prediction
Euler trailing sigma schedule. Native CFG 1 means no classifier-free guidance;
this corresponds to Diffusers' guidance 0 for SD-Turbo. Choose 1–4 steps; two
steps and strength 0.65 are the defaults. A one-step edit needs strength 1.
SD-Turbo is not SD1.5/SDXL and does not load their LoRAs.

```powershell
rastermoves generate -m sd-turbo --prompt "A snowy landscape" --steps 2 -o turbo.png
rastermoves edit input.png -m sd-turbo --steps 4 --strength 0.5 --prompt "A warmer photograph" -o edit.png
rastermoves upscale input.png -m 2x-realesrgan-x2plus --device cuda --precision fp16 --report -o esr.png
```

Real-ESRGAN variants use the existing restricted PyTorch/Spandrel backend and
official versioned release URLs. The existing x4plus entry keeps its published
checksum. The four restored variants have pinned sizes and SHA-256 values cross-checked
against public checkpoint records (the publisher releases do not expose digests).
The downloader verifies the actual bytes at acquisition, including in offline reuse. No new unrestricted pickle loading is introduced. WDN is a separate
weak-denoise checkpoint, not a continuous denoise slider. See the upstream
[model zoo](https://github.com/xinntao/Real-ESRGAN/blob/master/docs/model_zoo.md).

### Pinned Real-ESRGAN checkpoint evidence

Official [release assets](https://github.com/xinntao/Real-ESRGAN/releases) provide the
filenames, URLs and exact byte sizes. The new manifest digests are corroborated by
these checkpoint records; no model weights are included or loaded by the catalogue
regression tests.

- [x2plus conversion provenance](https://huggingface.co/skillsafe-ai/realesrgan-x2plus)
- [Anime 6B checkpoint](https://huggingface.co/Marne/Real-ESRGAN/blob/main/RealESRGAN_x4plus_anime_6B.pth)
- [RealESRNet x4plus checkpoint](https://huggingface.co/leonelhs/realesrgan/blob/202572d83c120aca8bd247f1b7698f37feddec20/RealESRNet_x4plus.pth)
- [Weak-denoise checkpoint](https://huggingface.co/leonelhs/realesrgan/blob/202572d83c120aca8bd247f1b7698f37feddec20/realesr-general-wdn-x4v3.pth)

## SeedVR2 (native)

Install a DGL-capable `sd-cli` from the documented stable-diffusion.cpp version
(or a compatible newer build); see [native setup](NATIVE_DIFFUSION.md). The
[upstream SeedVR2 image DGL workflow](https://github.com/leejet/stable-diffusion.cpp/blob/bb5af6a8ae0eb55b76586a1b0874e11dfdd701b3/dgl-templates/seedvr2/seedvr2-3b-image-upscale.dgl)
is adapted to one still frame, using the same one-step Euler restoration,
causal VAE, positive embedding and task mask. The native runtime checks the
script before inference. It is not a general text-to-image model.

The [Comfy-Org/SeedVR2](https://huggingface.co/Comfy-Org/SeedVR2) INT8 3B
(3.46 GB) or 7B Sharp (8.33 GB) and shared VAE (501 MB) are fetched into the
project cache with explicit SHA-256 checks. To reuse local weights put the exact
published files `seedvr2_3b_int8_convrot.safetensors`,
`seedvr2_7b_sharp_int8_convrot.safetensors` and
`seedvr2_ema_vae_fp16.safetensors` directly in `models/checkpoints/`.
Only the selected model and VAE are needed. The 3B and 7B recipes share the VAE.
The DGL command itself has automatic downloading disabled.

```powershell
rastermoves restore input.png -m seedvr2-3b-int8 --factor 2 --device cuda --vram-gb 7 -o restored.png
rastermoves restore input.png -m seedvr2-7b-sharp-int8 --factor 2 --device cuda --offline -o sharp.png
```

Native auto-fit is enabled; `--vram-gb 0` uses live automatic fitting. The
whole-frame restoration route has a 4 MP working-image limit (4096 pixels per
axis) to bound intermediate allocations; start smaller. It supports still
images only. Alpha is resized separately with Lanczos. Output is a new PNG
plus provenance, and the original file is never overwritten.

## SUPIR (separate explicitly configured runtime)

[SUPIR](https://github.com/Fanghua-Yu/SUPIR/tree/bda91af2000042f8bedfec8897d92917e67c1d88)
has a non-commercial restriction; use only if your use complies or you have
permission. This integration does not install the external source or alter its
licence, nor silently download any of its legacy weights. Unlike SeedVR2, SUPIR
is not a stable-diffusion.cpp model. Keep the original code in its own environment:

1. Check out upstream commit `bda91af2000042f8bedfec8897d92917e67c1d88` and follow
   its dependency instructions in a separate Python/CUDA environment. Do not
   install its legacy pinned dependencies into RasterMoves' `.venv`. A working
   PyTorch >=2.6 CUDA runtime with BF16, compatible torchvision, xformers and
   the upstream SUPIR dependencies is required. This dependency combination
   requires local qualification; no successful installation is asserted here.
2. Configure the upstream `options/SUPIR_v0.yaml` with local `SDXL_CKPT`
   (the specified SDXL base/0.9 VAE single safetensors checkpoint),
   `SUPIR_CKPT_Q` and/or `SUPIR_CKPT_F` (trusted complete official state dictionaries
   or full safetensors conversions). Leave `SUPIR_CKPT: null`. Do not substitute
   a pruned ComfyUI checkpoint without proving compatible tensor coverage.
3. Configure `CKPT_PTH.py` with local `SDXL_CLIP1_PATH` (directory containing
   `config.json`, `vocab.json`, `merges.txt`, `model.safetensors`, tokenizer
   configuration) and `SDXL_CLIP2_CKPT_PTH` (the upstream OpenCLIP state dictionary,
   usually `open_clip_pytorch_model.bin`; use safetensors only if your OpenCLIP
   version supports that format). Use only trusted weights. The runtime forces
   PyTorch weights-only loading, requires PyTorch >=2.6, and sets Hub/Transformers
   offline environment flags. The upstream process is trusted external code,
   not a sandbox. Keep model files under the project's ignored models directory.
4. Set the following environment variables in the shell that launches RasterMoves:

```powershell
$env:RASTERMOVES_SUPIR_ROOT = 'Z:\GitHub\SUPIR'
$env:RASTERMOVES_SUPIR_PYTHON = 'Z:\GitHub\SUPIR\.venv\Scripts\python.exe'
rastermoves restore input.png -m supir-v0f --factor 1 --device cuda --steps 30 --accept-supir-terms -o faithful.png
```

The external runtime uses the upstream `test.py` (its canonical Git blob is
checked), half model loading, tiled VAE, FP16 diffusion and BF16 autoencoder.
The original runner's optional LLaVA captioning is disabled. Your prompt is the
upstream additive restoration prompt. The upstream environment may still
need LLaVA dependencies to import its modules. SUPIR requires local weight
configuration, even on a first online run. It hashes local files for provenance
but cannot claim publisher verification, so `--strict-checksums` is rejected.
The upstream runner expands the working size to at least 1024 px on the short
edge and resizes to the requested output; that working size counts toward the
4 MP limit. No automatic promise of running on an 8 GB card is made.

## Validation boundary

The integration tests exercise recipe selection, exact component identities,
input/output sizing, safe path handling, cancellation, fake external process
execution and Tk navigation. Run actual pinned native/legacy GPU inference
separately on the intended machine; model quality, CUDA/Vulkan performance,
peak VRAM, real SUPIR environment compatibility and native installer builds
are not established by those synthetic tests.
