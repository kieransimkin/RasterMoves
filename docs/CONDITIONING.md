# ControlNet and likeness inputs

RasterMoves 0.9.0 adds structural guidance and independent reference images to
the existing local diffusion workflows. These are separate inputs: a ControlNet
map specifies spatial structure, while an IP-Adapter portrait or native Klein
reference supplies image appearance. Both can accompany a compatible identity
LoRA. LikenessForge owns its face detection, segmentation and final composite;
RasterMoves owns image generation and model acquisition.

## Installation and compatibility

```sh
python -m pip install -e '.[controlnet]'
rastermoves controlnet-models --json
rastermoves reference-adapters --json
```

For already prepared maps, `.[refine]` suffices. The `controlnet` extra adds
OpenCV for local Canny preprocessing. It does not install pose, depth or face
detectors, and discovery never downloads model weights.

| Base and workflow | ControlNet | Extra image references | Can retain matching LoRAs? |
| --- | --- | --- | --- |
| SD1.5 Generate / Edit / Repaint | One or multiple SD1.5 presets | SD1.5 IP-Adapter Plus / Plus Face | Yes |
| SDXL Generate / Edit / Repaint | One or multiple SDXL presets | SDXL IP-Adapter Plus / Plus Face | Yes |
| Klein Edit, including Base and KV variants | Unsupported | Native ordered images, source first | Existing matching dataset LoRAs |
| Klein Generate, Kontext, Schnell and other model families | Unsupported | Additional references unsupported | Existing model-specific behavior |

All new conditioning runs use the pinned Diffusers 0.38.0 runtime. With backend
Auto, conditioning selects Diffusers even if `sd-cli` is installed. Explicit
`sd.cpp`, Vulkan/Metal selections and `vram_gb` reject new conditioning; they are
not silently ignored. CPU and Apple MPS can use the SD routes where supported by
their installed runtime. Klein retains its existing CUDA/GGUF requirements.

On CUDA, SD conditioning with offload Auto uses **sequential CPU offload**.
Ordinary unconditioned SD keeps its old Auto behavior; Klein keeps group offload.
CPU/MPS do not receive CUDA offload hooks. Explicit `none` or `model` remains
available on suitable hardware. ControlNet networks and the ViT-H image encoder
add memory and transfer costs; this is not a measured 8 GB fit guarantee. On an
8 GB RTX 4060 Ti, a 512-pixel SD1.5 job with one guide is a sensible first
qualification case. Multiple networks or SDXL need separate measurement.

## Included structural models

| IDs | Expected input |
| --- | --- |
| `sd15-canny`, `sdxl-canny` | White edge map on black; optional Canny from a photograph |
| `sd15-depth`, `sdxl-depth` | Prepared depth map using the publisher's convention |
| `sd15-openpose`, `sdxl-openpose` | Prepared pose skeleton map |
| `sd15-lineart`, `sd15-lineart-anime` | Prepared line drawing in the selected model's convention |
| `sd15-softedge` | Prepared soft edge map |
| `sd15-normal` | Prepared three-channel surface-normal map |
| `sd15-scribble` | Prepared scribble map |
| `sdxl-scribble` | Prepared scribble/lineart/edge map supported by Xinsir's anyline model |
| `sd15-segmentation` | Prepared segmentation map with the publisher's semantic palette |
| `sd15-mlsd` | Prepared straight-line map |
| `sd15-tile`, `sdxl-tile` | RGB detail/reference guide for the tile-trained ControlNet |

SD1.5 presets use the official [ControlNet 1.1 publisher](https://huggingface.co/lllyasviel/control_v11p_sd15_canny).
SDXL presets use [Xinsir's models](https://huggingface.co/xinsir). The catalogue
records full immutable commit hashes, licences and publisher URLs. Run
`rastermoves controlnet-models --json` for exact records. These standard
`ControlNetModel` pipelines do not load ControlNet Union or arbitrary custom
architectures. The separate tiled refinement workflow is unchanged.

Choose preprocessing **none** when supplying a finished map. Canny is explicitly
available for Canny presets and SDXL Scribble. It runs after the guide receives
the same source crop and working resize, before model padding. Thresholds are
integers with `0 <= low < high <= 255`, defaulting to 100 and 200. Other
preprocessors are not inferred or downloaded. A raw portrait is not a depth,
pose or segmentation map.

## CLI

Each `--controlnet MODEL IMAGE` adds one guide. Its image must match the
**oriented full source size**, or the explicitly requested generation size.
The engine applies the same region/crop/resize/padding used for the source.
Prepared maps resize with nearest-neighbour sampling so semantic labels are not
blended; photographs selected for Canny resize with Lanczos first.

```sh
rastermoves edit scene.png -m sd15 --prompt "Warm evening light" \
  --controlnet sd15-canny scene.png --control-preprocessor canny \
  --control-scale 0.7 --control-start 0 --control-end 0.8 \
  --canny-low 100 --canny-high 200 --device cuda -o guided.png

rastermoves generate -m sdxl --width 1024 --height 1024 --prompt "A dancer on stage" \
  --controlnet sdxl-openpose pose.png --controlnet sdxl-depth depth.png \
  --control-scale 0.8 --control-scale 0.5 \
  --control-start 0 --control-end 0.85 --device cuda -o dancer.png
```

For each repeated setting, omitted means its default; one value applies to all
guides; otherwise supply exactly one value per guide in selection order. Defaults
are scale 1, start 0, end 1 and preprocessing none. Scale accepts 0–2. Timing
requires `0 <= start < end <= 1` and uses Diffusers' normalized denoising window,
not seconds. Orphan settings or mismatched lists fail before loading/training.

### Independent image references

The included [IP-Adapter](https://huggingface.co/h94/IP-Adapter) variants are
`sd15-plus`, `sd15-plus-face`, `sdxl-plus` and `sdxl-plus-face`. All use the
publisher's ViT-H image encoder. The SDXL presets deliberately use
`models/image_encoder`, rather than its incompatible bigG encoder folder.
Plus Face is image guidance; it does not compute FaceID/InsightFace embeddings.
Likeness and output quality still depend on the base model, reference and prompt.

```sh
rastermoves repaint source.png --mask face-mask.png -m sd15 \
  --prompt "A natural portrait matching the reference person" \
  --controlnet sd15-canny source.png --control-preprocessor canny --control-scale 0.45 \
  --reference-image front.png --reference-image profile.png \
  --reference-adapter sd15-plus-face --reference-scale 0.6 \
  --lora identity.safetensors 0.8 --device cuda -o repaired.png

rastermoves edit source.png -m flux2-klein-4b-q5-k-s \
  --prompt "Keep the scene, matching the face in the additional reference images" \
  --reference-image front.png --reference-image profile.png \
  --device cuda -o klein-repaired.png
```

Use up to eight extra references. Each is independently bounded by the working
long edge, preserving aspect ratio. References never receive the source's face
crop. Klein receives `[source, reference_1, reference_2, ...]`; it has no separate
reference-weight or denoise-strength control. SD uses one chosen IP-Adapter with
an ordered collection of image references and an overall scale from 0–2,
default 0.6. Do not pass `--reference-adapter` to Klein. An adapter without
reference images, or SD references without a matching adapter, is an error.

## Python and the LikenessForge handoff

The same entry points accept paths, Pillow images and open seekable image
streams. The caller retains ownership of its images/streams. Image pixels are
not placed inside serializable `DiffusionOptions`.

```python
from PIL import Image
from rastermoves.conditioning import ControlNetSelection
from rastermoves.diffusion import DiffusionOptions, render

options = DiffusionOptions(
    mode="repaint", model="sd15", prompt="A natural portrait of the reference person",
    backend="diffusers", working_edge=512, device="cuda",
    controlnets=(ControlNetSelection("sd15-canny", scale=0.45, end=0.8,
                                    preprocessor="canny"),),
    reference_adapter="sd15-plus-face", reference_scale=0.6,
)
with Image.open("face-crop.png") as crop, Image.open("mask.png") as mask:
    repaired, report = render(
        options, source=crop, mask=mask, control_images=[crop],
        reference_images=["front.png", "profile.png"], cache_dir="models",
    )
repaired.save("candidate.png")
repaired.close()
```

For file publication with output/input protections and a provenance sidecar,
use `run_diffusion(options, "candidate.png", ...)`. See the runnable
[likeness crop example](../examples/likeness_conditioning.py).

`control_images` is one ordered image per `options.controlnets` selection.
`reference_images` is an independent ordered sequence. Source and mask retain
their existing hard-mask meaning: white regenerates; outside-mask normalized
RGB and original alpha are restored exactly. LikenessForge can perform its
own feather/dilate/opacity final blend without moving that logic into RasterMoves.
Existing `LoraSelection` and trained-dataset adapters can accompany conditioning.

LikenessForge's earlier 0.5.0 source migration pins RasterMoves 0.8.1 and explicitly
rejects extra references. This RasterMoves change provides the required input
contract; that adapter and dependency pin must be updated together before its
CLI/GUI can expose the new routes. No existing LikenessForge installation is
silently changed by installing this source update.

## Storage, provenance and verification

Models stay under the selected project's `models/diffusion-hub`. Configs and
allowlisted files come from one immutable publisher snapshot. Safetensors are
used throughout except the official SD1.5 Tile weights, which retain the
existing restricted `torch.load(weights_only=True)` tensor-only path. No custom
repository code or unsafe pickle fallback is enabled. `--offline`, strict
content checks, progress callbacks and cooperative cancellation apply to all
new components. The base safety checker remains active where provided.

Reports contain the actual pipeline class, selected recipes, strengths/timing,
source revisions, component integrity records, guide/reference dimensions and
working regions. Path-based inputs also receive `control_sha256` and
`reference_sha256` arrays; pure in-memory inputs have null file hashes. Private
image bytes and input paths are not embedded in these fields. Output, report
and lock paths cannot alias source, mask, guide or reference files, including
hardlinks. Input files are rechecked before publication.
For an open file represented only by an unnamed descriptor, use its original
path with the output writer, or use `render()` for an in-memory result; the
writer cannot verify a destination alias without an input path. Caller-owned
seekable streams retain their position and remain open.

Tests use synthetic images, mocked loaders and tiny randomly initialized
Diffusers networks. They exercise all six SD/SDXL ControlNet pipeline routes,
multiple guides, reference ordering, masked geometry, compatibility rejection,
output protection and cancellation. Real pretrained checkpoints, Windows GUI
acceptance, visual likeness and Dragon's GPU memory/speed need separate live
qualification; no production weights are required by the offline test suite.

### Primary API references

- [Diffusers 0.38 ControlNet](https://huggingface.co/docs/diffusers/v0.38.0/en/api/pipelines/controlnet)
- [Diffusers 0.38 SDXL ControlNet](https://huggingface.co/docs/diffusers/v0.38.0/api/pipelines/controlnet_sdxl)
- [Diffusers 0.38 IP-Adapter](https://huggingface.co/docs/diffusers/v0.38.0/en/using-diffusers/ip_adapter)
- [Official IP-Adapter model and encoder mapping](https://huggingface.co/h94/IP-Adapter)
