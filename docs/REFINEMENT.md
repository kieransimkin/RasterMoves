# Generative refinement — RasterMoves 0.3.0

**Important large-image recipe:** [Very large upscales with prompted detail in-fill](VERY_LARGE_PROMPTED_INFILL.md) records the proven 8K overlap/structure settings and the separately calibrated 16K streaming workflow.

## What this release implements

Two native Diffusers image-to-image workflows, `sd15-tile` and `sdxl-tile`, use a
matching ControlNet Tile to add plausible detail **without changing image dimensions**.
They are separate from the existing scale-changing upscaler model/backend interfaces.
The base image supplies both img2img initial latents and ControlNet image conditioning.

This is optional generative enhancement, not a faithful reconstruction guarantee.
Faces, geometry, small objects and lettering can change. Always compare the saved
non-generative baseline. Protection masks provide exact compositing protection, rather
than assuming diffusion will reproduce important text or identities.

This release does **not** implement SeedVR2, VOSR, PiSA-SR, FiDeSR, SUPIR, HYPIR, FLUX,
a ComfyUI bridge, the SDXL refiner checkpoint, a shared-latent MultiDiffusion solver,
or a separate seam-fixing diffusion pass. Those remain separate future integrations,
not aliases that secretly execute this pipeline. No pretrained visual-quality claims
are made by the offline tests supplied with this patch.

## Install

Use Python 3.10 or newer. Install the PyTorch build appropriate to your accelerator,
then, from the source checkout:

```bash
python -m pip install -e ".[refine,trace]"
rastermoves doctor
rastermoves refiners
```

Existing upscaler runtimes are unchanged. For a fresh installation needing both all
existing upscalers and diffusion, explicitly select `.[all,refine]`. The `refine`
extra is not included in `all`, `dev`, base dependencies or the default CPU container.
A published wheel supports the equivalent `rastermoves[refine,trace]` extra once the
maintainer publishes this version; this patch does not publish it.

Diffusers is now pinned to 0.38.0 for the Schnell/Klein image workflows.
Transformers is constrained to >=4.57.1,<5 and Accelerate below 2. The original
refinement validation used 0.35.2. The updated dependency set requires rerunning
the real runtime tests and a full checkpoint smoke test before claiming validation
of pretrained execution.
The tested entry-point semantics were checked against upstream 0.35.2 source; local
pretrained execution is not represented as verified when the runtime was unavailable.

## Commands

```bash
# Refine an already upscaled file. No additional enlargement occurs.
rastermoves refine upscaled.png -o refined.png --refiner sd15-tile --seed 123 --trace

# Select the larger SDXL workflow.
rastermoves refine upscaled.png -o refined-xl.png --refiner sdxl-tile --seed 123

# Existing upscaler, final resizing, then same-size refinement.
rastermoves upscale input.png -o cover.png -m 4x-realesr-general-x4v3 \
  --width 3000 --refiner sd15-tile --refine-strength 0.22 --seed 123 --trace

# Process a directory, preserving its relative structure.
rastermoves refine originals -o refined --recursive --continue-on-error

# Inspect configuration/outputs without weight downloads or inference.
rastermoves refine upscaled.png -o refined.png --refiner sdxl-tile --dry-run

# Apply exactly one selected refiner after each registered upscaler.
rastermoves upscale input.png --all-models -o comparison --refiner sd15-tile --trace
```

Add `--sync-models` only to explicitly refresh a full all-model catalogue. Refiners are
not imported from OpenModelDB scale-model manifests. `--all-models` does not silently
try every refiner or every seed. Failed attempts are recorded and remaining models run.
An entire catalogue sweep with diffusion may be extremely expensive. Start with one
input/model or use dry-run first. Use `--width` to give differently scaled upscalers a
common target when comparing them with a single fixed-size protection mask.

Global flags such as `--cache-dir` and `--external-plugins` precede the subcommand.
On `upscale`, supplying refinement-specific options without `--refiner` is an error,
not a silently ignored request. `refine` selects `sd15-tile` by default because the
command itself explicitly requests refinement.

### Controls and defaults

| Flag | Default | Meaning |
|---|---|---|
| `--refiner` | `sd15-tile` on `refine`; none on `upscale` | Pinned workflow |
| `--refine-strength` | 0.22 | Img2img noise strength in [0,1] |
| `--refine-steps` | 40 | Scheduler steps before strength truncation |
| `--refine-guidance` | 5 | Classifier-free guidance scale |
| `--refine-control-scale` | 1 | ControlNet conditioning weight |
| `--seed` | 0 | Root refinement seed. A fraction moves toward the next seed before diffusion. |
| `--refine-prompt` / `--prompt` | empty | Optional content description |
| `--refine-negative-prompt` / `--negative-prompt` | empty | Optional negative prompt |
| `--refine-tile` | 512 for SD1.5; 1024 for SDXL | Independent diffusion tile in working-image pixels |
| `--refine-overlap` | 64 | Overlap between diffusion crops, less than tile size |
| `--refine-blend` | 1 | Generated/baseline RGB blend in [0,1] |
| `--refine-color-match` | off | Match global RGB means before final compositing |
| `--protect-mask` | none | White protects; black allows changes |
| `--refine-mask-feather` | 0 | Outward mask feather radius in working pixels |
| `--refine-device` | auto | CUDA, else MPS, else CPU; explicit cuda:N supported |
| `--refine-precision` | auto | FP16 on CUDA, FP32 otherwise; CPU FP16 rejected |
| `--refine-offload` | none | none/model/sequential; offload requires CUDA |
| `--refine-scheduler` | ddim | ddim or euler |
| `--refine-no-vae-tiling` | absent | Disable otherwise-enabled VAE tiling |
| `--max-output-mp` | 64 | Reject an image over the pixel limit |

These defaults are conservative starting parameters, not visually benchmarked quality
presets. Positive strength must give `int(strength * steps) >= 1`. For example, a
40-step schedule at strength 0.22 executes a shortened schedule, not 40 denoising
iterations. The report counts real callback invocations separately for each tile.

Strength zero, blend zero or a fully protected image skips runtime/model loading and
returns the baseline. This is useful for testing I/O, masks and trace plumbing without
downloading models. It is **not** a demonstration of successful diffusion inference.

### Tiling and memory

Each crop comes from the same immutable baseline. A stable SHA-256-derived seed based
on `(root_seed,x,y)` avoids dependence on skipped tiles or Python's randomised hash.
Crops are edge-padded to a multiple of eight and at least 64 pixels, then cropped back.
Generated RGB tiles are accumulated using positive feather weights. The final image
is composited with the baseline, blend factor and protection mask. It is never resized
inside refinement. In a chained workflow the existing upscaler owns final resizing.

This is **spatial overlap/blend img2img**, not shared-latent MultiDiffusion. Independent
crops may disagree in texture, lighting or semantics; overlap reduces but cannot
eliminate seams. ControlNet Tile is a conditioning model, not an automatic diffusion
memory scheduler. VAE tiling handles encode/decode memory separately. There is no
hidden pre-downscale, automatic OOM retile or seed change. An OOM reports an error and
retains the baseline; change settings explicitly before rerunning with `--overwrite`
or a new output path because changed settings intentionally invalidate `--resume`.

```bash
rastermoves refine upscaled.png -o refined.png --refiner sdxl-tile \
  --refine-device cuda --refine-tile 512 --refine-overlap 64 --refine-offload model
```

Smaller-than-training tiles can reduce useful context/quality. Model offload trades
transfer overhead for resident GPU memory; sequential offload is more aggressive.
No universal minimum VRAM or speed is promised. CPU is likely unsuitable for large
comparisons. Full-image float32 accumulation buffers remain in host RAM even when
using small tiles. Feed-forward and diffusion weights are not intentionally kept on
the GPU together: the upscaler closes before refinement, and a previous refinement
session closes before a new upscaler in a batch. In standalone batches a refiner is
reused to avoid repeated loading.

## Output contract, masks and alpha

For `-o enhanced.png`, the workflow writes:

```text
enhanced.baseline.png       lossless, pre-refinement working image
enhanced.baseline.png.json  source/upscaler provenance
enhanced.png                final refined image
enhanced.png.json           mandatory workflow journal and detailed provenance
enhanced.png.trace.json     optional --trace output (numbered if already present)
```

Outputs must be PNG, lossless WebP or TIFF. JPEG is rejected to avoid claiming exact
pixel protection after a lossy re-encode. Baselines are always PNG. Inputs follow the
existing 8-bit sRGB preparation: EXIF orientation is applied; colour profiles are
converted; unsupported HDR/high-bit-depth and animated inputs are rejected. “Exact
protected pixels” means the normalised/upscaled baseline pixels, not unchanged file
bytes or original CMYK values. The original input file is never overwritten.

Protection masks must be opaque 8-bit grayscale/RGB and match the **working/final
baseline size**, not necessarily the original low-resolution source. No implicit mask
resizing occurs. A dimension mismatch is an error before diffusion model loading.
White (255) restores baseline RGB exactly; intermediate values blend continuously;
black (0) permits refinement. Feathering expands protection outward while keeping
original white pixels white. Colour matching and global blending happen before exact
white-pixel restoration. All-protected tiles skip inference without affecting seeds
elsewhere. The baseline alpha channel is copied unchanged. Fully transparent pixels
are protected automatically; diffusion never generates a replacement alpha channel.

```bash
rastermoves refine cover-upscaled.png -o cover-refined.png \
  --protect-mask lettering-mask.png --refine-mask-feather 4 --refine-strength 0.2
```

Use a lossless PNG result for easiest pixel-by-pixel comparisons. No separate raw,
unblended diffusion image is exported in this version; rerun under another name with
blend=1 and colour matching off to compare that setting. Do not describe the saved
baseline as an unblended generative result: it is the non-generative input to refinement.

## Pinned downloads, offline use and model terms

Use `rastermoves refiners --json` for the exact machine-readable component descriptors.
The built-ins pin these revisions:

| Workflow | Role and repository | Revision |
|---|---|---|
| sd15-tile | base: stable-diffusion-v1-5/stable-diffusion-v1-5 | 451f4fe16113bff5a5d2269ed5ad43b0592e9a14 |
| sd15-tile | controlnet: lllyasviel/control_v11f1e_sd15_tile | 3f877705c37010b7221c3d10743307d6b5b6efac |
| sdxl-tile | base: stabilityai/stable-diffusion-xl-base-1.0 | 462165984030d82259a11f4367a4eed129e94a7b |
| sdxl-tile | controlnet: xinsir/controlnet-tile-sdxl-1.0 | 1ae8d9529efe58f7362a987363ff86a7904dc84f |

Each workflow contains its own VAE, text encoder(s), tokenizer(s), scheduler and
ControlNet, not just one checkpoint. Downloads go under RasterMoves' existing cache
root in `diffusion-hub/`, using Hugging Face's file cache and lock handling. Only an
allowlist of required data/weight files is downloaded. First validate the base class,
UNet and ControlNet configuration, then download weights. SD1.5 and SDXL components
cannot be mixed. All subsequent pipeline loading is local-only and uses explicit
Diffusers pipeline classes; repository Python and custom loader classes are not used.

All base and SDXL ControlNet weights use safetensors. The original SD1.5 Tile repository
publishes `.bin`; it is pinned to publisher SHA-256
`eb05b4c3665bd76dad70a90652014a9b3aab391abd8a5bb484e860330f9492fb`
and loaded with `torch.load(weights_only=True)` then checked for named tensors only.
There is no unrestricted pickle fallback. Cached SHA-256/LFS and Git-blob content
addresses are verified when available; `--strict-checksums` requires every file to
have a verifiable content address. Systems with copied rather than symlinked HF cache
files may lack that address information for some files, causing strict mode to fail
rather than pretending those hashes have been independently verified. Reports always
record the computed file hashes. Pinned source/integrity checks reduce risk but are not
a sandbox for native parsers or locally installed third-party packages.

```bash
rastermoves --cache-dir ./model-cache download-refiner sd15-tile
rastermoves --cache-dir ./model-cache download-refiner sdxl-tile
rastermoves --cache-dir ./model-cache refine upscaled.png -o refined.png --offline
```

`HF_TOKEN` is handled by huggingface_hub; do not put tokens in model IDs or command-line
prompts. An upstream gated/private model may require account access/terms acceptance.
`RASTERMOVES_OFFLINE` remains honoured through the existing downloader. Offline mode
requires all exact pinned files. Full-precision safetensors are downloaded and may be
cast for FP16 inference; GPU precision is not a download-size setting. No automatic
model revision upgrades or repository-code installs occur.

Base SD1.5 is CreativeML OpenRAIL-M, base SDXL CreativeML OpenRAIL++-M, the original
SD1.5 Tile model is labelled OpenRAIL, and the selected Xinsir model is Apache-2.0.
These are component metadata, not a blanket commercial-use/legal clearance for the
whole workflow. Read the actual model cards and licence texts; RasterMoves' code
licence does not replace them. Model-card links are included in `refiners` JSON and
[SOURCES.md](SOURCES.md). The SD1.5 base safety checker remains enabled. A flagged tile
fails the refinement workflow rather than saving a black tile as a successful result.

## Provenance, resume and failure handling

The output JSON is mandatory, even without `--report`. It fingerprints source bytes,
mask bytes, software version, workflow/component pins, prompts, root seed, scheduler,
all refinement settings, requested runtime settings and installed dependency versions.
Chained workflows also include the selected upscaler manifest, local weight hash when
applicable, and upscaler processing settings. Component inventories include actual
file hashes/sizes. Refiner reports show resolved device/precision and per-tile seeds,
geometry, configured steps and actual executed steps.

Fixed seeds improve repeatability on a consistent software/hardware stack; bitwise
reproducibility across GPUs, devices or dependency versions is not promised. The resume
fingerprint includes requested device selection, not a fingerprint of all installed
hardware or every external plugin's source code. Use an explicit device and a fresh
output folder after changing hardware or third-party plugin implementations.

```bash
rastermoves refine upscaled.png -o refined.png --seed 123 --resume
```

Resume checks the journal and hashes of the baseline, baseline report and final result.
A completed verified result is reused without fake new inference timings. After a
failed/interrupted refinement, an intact baseline is reused and refinement is retried.
It resumes at the stage/image level, **not** from partially generated tiles or denoising
latents. A changed input, mask, setting, model pin, package/runtime version requires
`--overwrite` or a new path; no implicit stale result reuse occurs. Changing only tracing,
cache location or offline permission does not invalidate an otherwise matching run.
In all-model mode the overall summary also checks artifact hashes; an explicitly
tracked corrupted result is rebuilt. Upgrading 0.2.1 to 0.3.0 changes comparison identity.

Existing unrelated outputs, baselines, reports, directories or symlinks are not silently
overwritten. The workflow has a single-writer lock, image writes are atomic, and Python
exceptions/Ctrl+C update its journal. An OS kill, disk error or hardware failure can
leave an incomplete journal or temporary files; it is not a transactional filesystem.
Traces are independently named and never overwritten by image `--overwrite`.
The input and protection-mask files are rechecked before final publication to detect
edits during a long run. Reports contain local paths and prompts: review them before
sharing; they do not intentionally store HF credentials.

## Resource measurements

`--trace` / `--trace-file` / `--trace-interval` are available unchanged. Added spans
include workflow baseline preparation, component downloads/verification, refinement
loading, image preparation, tiles, VAE encode, denoising, VAE decode, compositing,
writing and cleanup. Process CPU/RSS/VMS remain sampled by the existing tracer.

The native refinement backend synchronises GPU work at stage boundaries. It does not
synchronise every denoising callback. Per-tile reports include wall/process-CPU seconds
and VAE/denoising durations. CUDA reports add peak PyTorch allocated and reserved bytes,
reset per tile. These are process allocator measurements including model weights,
not NVML device-wide utilisation, total VRAM, or per-layer allocation attribution.
They do not instrument the existing feed-forward CUDA backend or external workers.
MPS/CPU do not receive invented CUDA counters. Measurements carry instrumentation
overhead. A resumed result marks reuse; its prior timings remain historical.

## Python API and extension layer

```python
from rastermoves.refinement import Refiner, RefineOptions

options = RefineOptions(strength=0.22, steps=40, seed=123)
with Refiner("sd15-tile", options=options, device="auto") as refiner:
    refiner.refine_file("upscaled.png", "enhanced.png", protect_mask="protect.png")
    print(refiner.last_report)
```

For chaining, use `run_workflow(source, output, refiner, upscaler=upscaler,
image_options={...})`; it closes the upscaler before loading diffusion. A reusable
`Upscaler` reloads lazily if used afterwards. See `examples/refine_api.py`.
Use `refine_image(PIL_image, protect_mask=PIL_mask)` for an in-memory result; in this
case callers own file writes, baseline retention and resume. Sessions are not thread-safe.

Installed Python extensions register in `rastermoves.refiners` and must be explicitly
enabled with `--external-plugins`. Their factory returns `(RefinerSpec, backend_factory)`;
see [PLUGINS.md](PLUGINS.md). This first schema models SD1.5/SDXL same-size refiners,
not arbitrary original-input restoration workflows. Existing `rastermoves.models`
and `rastermoves.backends` interfaces remain unchanged.

## Verification

Run `python -m pytest -q` for offline regression tests. A separate CI job installs the
`refine` extra and executes tiny randomly initialised real SD1.5/SDXL Diffusers pipelines
on CPU with no checkpoint downloads. It sets `RASTERMOVES_REQUIRE_DIFFUSERS=1` so a
missing runtime cannot silently pass by skipping. These runtime tests still do not
validate the full published checkpoints or image quality.

Optional full pretrained smoke tests download multi-GB models only when explicitly
requested:

```bash
# POSIX shell; select one family before downloading both.
RASTERMOVES_REFINE_LIVE=1 RASTERMOVES_REFINE_DEVICE=cuda \
  python -m pytest -q tests/test_refinement_live.py -k sd15
```

In PowerShell, set the two environment variables with `$env:NAME="value"`, then run
pytest normally. See [TESTING.md](TESTING.md) for what was and was not actually executed
for this patch. None of the synthetic/no-op tests is a visual quality benchmark.

### Fractional refinement seeds

Use a whole seed to reproduce its normal noise stream. For an intermediate
sample, use a decimal. These two calls use the same input and model.

```bash
rastermoves refine upscaled.png -o quarter.png --refiner sd15-tile --seed 1842.25
rastermoves refine upscaled.png -o half.png --refiner sd15-tile --seed 1842.5
```

![One channel of the actual CPU noise at the two anchors and halfway](noise-path.png)

[Watch 121 samples at 60 fps](noise-path.mp4). The centre moves from
1842 to 1843 over two seconds. The outer panels show the endpoints.
The silent test displays one noise channel before diffusion. The numbers
below it measure correlation and standard deviation.

`RefineOptions(seed=1842.25)` gives the same position in Python.
The integer part selects the first root. RasterMoves derives the two
tile seeds independently at the same coordinates. For fraction *t*,
the two normal draws get weights cos(πt/2) and sin(πt/2). Their squared
weights sum to one, preserving expected noise variance through the middle.
Each requested sample runs the full refinement. The model can still
change shapes abruptly. Keep the input, scheduler, prompts, dimensions
and tile layout fixed when comparing seeds.

Whole seeds from 0 through 2⁶³ − 1 keep the original generator call. Use
smaller numbers for fractional control because floating-point precision
decreases at large magnitudes. The upscaler's separate `--upscale-seed`
remains integral. For fractional refinement, external backend implementations
must accept the additional `next_seed` keyword and use the fraction from
`options.seed`. Tile reports record `seed`, `next_seed` and `seed_mix`.
The built-in backend records `blended_noise_draws` and rejects a fractional
run if the model never consumes the mixed stream.

### Morph between two prompts

Use `--prompt "fractal" --prompt-to "knot" --prompt-mix 0.5` with either
built-in Tile refiner. The same fields are available on `RefineOptions` as
`prompt`, `prompt_to` and `prompt_mix`. Optionally supply
`--negative-prompt-to`; otherwise the original negative prompt is inherited.
The model encodes each endpoint separately with its own tokenizer and encoders.
Interior samples interpolate the conditioning tensors (including SDXL pooled
conditioning); 0 and 1 use the equivalent ordinary text inputs. Current
refiner, prompt endpoints, seed and mix are recorded in the normal report.
This does not accept external embedding files, and smoothing conditioning
does not guarantee temporally coherent images.

Use `--prompt-strength 0.8 --prompt-to-strength 0.4` to set independent
positive text strengths. Unset values inherit `1 − prompt_mix` and
`prompt_mix` respectively. The two coefficients scale contributions relative
to the encoder's empty positive prompt; they are not renormalized. This
allows both to rise together, or both to drop to zero, without changing CFG,
negative conditioning, or img2img denoising strength.

## Registered overscan zoom

For new fast AI zooms, use `rastermoves fast-overscan-plan --parent-zoom 1
--parent-bounds 0 0 1 1 --output-size W H` to plan the real native source and
complete overscan layer at the default 2x linear viewport supersampling.
Preserve the actual source world aspect (square artwork remains square for a
rectangular output). The output resolution is explicit, never the preview
size by default. For generation, give `overscan-layer --fast-output-size W H`
the accepted parent with its actual native pixels; the route verifies source
size/aspect rather than silently enlarging an undersized source. Explicit
`--supersample` overrides 2x. `fast-overscan-plan` is geometry-only and reports
whether the existing native pixel limit is sufficient. It does not change
that limit, load models, infer a new structure recipe, or authorize generation.
Existing explicit geometry and non-fast workflows retain their previous
behavior. The established separate structure/SD-Turbo detail stages and QA
remain unchanged.

The explicit `overscan-layer` command and
`rastermoves.refinement.run_overscan_layer` API own one doubling. Provide
previous accepted nominal RGB, normalized parent world bounds **xywh**,
parent zoom, and distinct structure/detail prompts. Both nominal dimensions
must be even and at least 64. The full output is twice each nominal dimension
and covers exactly the parent's nominal bounds. Its central pixel crop
`[w/2,h/2,3w/2,3h/2]` covers the centered half-width/half-height world bounds.
Only that unblended crop is the next parent. No display blend is an input.

* **Structure:** a single aligned SD1.5 Canny ControlNet img2img field
  (Canny 30/90, conditioning 1.2, strength .15, DDIM 20 configured / 3
  executed, guidance 4.5, native ControlNet forwards recorded). Explicit
  Canny replaces default Tile, never attached to SD-Turbo. Exact CPU
  `4x-SPANkendata` ONNX transport upscales both the prior and generated
  structure; a bidirectional TV-L1 flow confidence gate registers inherited
  fine detail across the whole field. The structure records flow metrics
  and refuses insufficient bidirectional consistency.
* **Detail:** the exact published `stabilityai/sd-turbo` FP16 snapshot
  revision `b261bac6fd2cf515557d5d0707481eafa0485ec2` (12 pinned files).
  Native img2img with prompt embedding interpolation .8, strength .5,
  two configured / one active timestep 499, guidance zero, explicit CUDA.
  Default overlapping 800px tiles / 192px overlap, deterministic coordinate
  seeds on the same frozen structure. The native SD-Turbo snapshot has no
  safety checker; no checker is removed, and any native safety flag aborts. A new tile receipt
  records `safety_checker_present: false` and `safety_flagged: null` for this
  absence, not a screening pass. Older receipts with explicit absence and
  `safety_flagged: false` remain readable as historical no-flag markers only.
  A supplied native checker must return an explicit unflagged result; missing
  presence or contradictory flags hold the tile.
* **Acceptance:** normalized overlap blending precedes rectangular FFT
  filtering. Only a smoothly tapered new spatial band at .25–.4 cycles
  per output pixel is transferred onto structure, gain 1.35. A Hann-windowed
  luminance residual must have at least 90% energy in that band and at least
  12/16 regions RMS ≥ .5. If a meaningful initial residual fails the spectral
  gate after gamut clipping, project the unquantized realizable RGB residual
  back into the same tapered band for at most eight deterministic iterations.
  Accept the first quantized result that meets the unchanged band and regional
  gates and overall luminance RMS ≥ 1; otherwise keep the original failed
  result and refuse acceptance. This never re-applies gain, changes the base,
  synthesizes new detail, or reruns native tiles. Initial passing outputs stay
  byte-identical, and accepted prior receipts are never recomputed. The
  `detail_qa.gamut_projection` record reports attempted iterations when used.
  Generative detail is plausible synthesis, not
  recovered ground truth. Numerical gates do not prove subjective quality.

Keep local model files in the owning project's model cache. No automatic
downloads, remote code, or model/CPU diffusion fallback. The local SD-Turbo
snapshot must match every pinned file. Install `rastermoves[overscan]` for
the optional dependencies. Large rectangular output/overlap/FFT buffers
also consume host RAM; tile size limits diffusion work, not full-canvas RAM.

The dedicated output directory has immutable `plan.json`, one
`structure.intent.json` and `structure.receipt.json`, per-tile intent,
PNG and terminal receipt, then `full.png`, `nominal.png`, and final
acceptance `final.json`. Parent bytes and pixels, exact config and model
identity are checked before resume; reused images are verified against
raw and pixel hashes. `--max-new-tiles` is a bounded clean checkpoint
mechanism, not a retry policy. A crash after intent and before matching
terminal is not safely replayable: preserve that workspace and start a new
explicit job if appropriate. Never treat a partially populated workspace as
accepted. Retain only one workspace per needed depth; each contains the
structure, tile cache, final full image and nominal crop.

The reference recipe was validated in the originating real render; this
reusable implementation has separate model-free regression/integration
tests, not an additional GPU run or pixel-exact match to that render.


### Native notifications

One VibeFlow 0.3.4 progress card reports the actual invocation's whole-field
stage, verified tile counts and final assembly/acceptance. An intentionally
bounded successful invocation ends with the real partial count and explicit
"incomplete/checkpoint" summary; a later resume has a new operation ID.
Failures/cancellations report terminal state, never manufactured completion.
The new accepted nominal crop is published once after the final receipt, with
no per-tile bitmap flood, repeated cache notification, or display-blend
preview. A workflow caller registering the nominal image should use the
nominal world bounds in its workflow scope. The IPC endpoint remains active
in headless mode; tray auto-start is separately controlled by
`VIBEFLOW_AUTOSTART=0`. Notification transport or subscriber failure does not
invalidate image receipts. Older source-development producer APIs get only
ordinary start/terminal CUEs; upgrade producer and tray to matching 0.3.4
for live progress cards and registry compatibility. No tray is restarted by
the overscan operation.


## Generic reviewed semantic image pyramid

Use `semantic-pyramid-plan`, `semantic-pyramid-advance` and
`semantic-pyramid-review` (or `rastermoves.refinement.plan_pyramid`,
`advance_pyramid`, `record_pyramid_review`) for a new recursive image zoom.
Start from an actual opaque accepted root at the required native resolution
and normalized world bounds. Each child is a full 2x registered layer; only
its exact central unblended crop can become the next parent. No cube, UV,
synthetic overlay, spatial opacity or future-detail input is assumed.

The local JSON spec contains `parent_zoom`, `parent_bounds`, a `layers` array
of distinct authored `structure_prompt` and `detail_prompt` strings, optional
`base_options`, and explicit `ramps` mapping eligible settings to `[first,last]`
values. For example, a synthetic recipe can vary `structure_strength`,
`structure_control_scale`, `structure_guidance`, `detail_prompt_weight`, or
`detail_gain`; a depth can explicitly override any permitted OverscanOptions
setting. `structure_steps`, Canny thresholds, negative prompt and optional
parent-derived Canny blur are native opt-in settings. No automatic higher
strength or ramp is represented as qualified; native scheduler/callback counts,
component identity, transport registration and detail QA remain mandatory.
Existing omitted overrides serialize identically to prior layer plans.

```
rastermoves semantic-pyramid-plan --root accepted-root.png --spec local-spec.json
rastermoves semantic-pyramid-advance --root accepted-root.png --spec local-spec.json --workspace fresh-pyramid --turbo-root exact-local-turbo
rastermoves semantic-pyramid-review --root accepted-root.png --workspace fresh-pyramid --review actual-review.json
```

Each `advance` invocation generates at most one native child and can be bounded
with `--max-new-tiles`. Use explicit `--resume` for the exact existing plan.
Technical output acceptance does not establish recognizable new motif content.
Review actual full-field continuity and intended new structures before any
further depth. Supply a genuine review JSON with the returned exact
`final_sha256`, `full_sha256`, `nominal_sha256`, boolean `accepted`,
`motif_recognized`, `registration_preserved`, and a meaningful `observation`.
A rejected layer holds the chain; never replay or silently use it as a parent.
The complete `pyramid.final.json` is sealed only when all layers pass actual
review and exact artifact/crop validation. FrameRudiments can then consume the
registered chain. Planning and synthetic fixture tests are not native semantic
quality, production resolution or visual acceptance evidence.

### Optional full-field semantic contour

Per-depth `structure_guide` explicitly references a full-field grayscale PNG
contour at the native working dimensions. Its record includes `path`, `sha256`,
`pixel_sha256` (RasterMoves image digest), `size`, `full_bounds`, `source_kind`,
`source_path`, `source_sha256`. Supported kinds are `authored-layout-contour`
and `reviewed-native-concept-contour`; the latter additionally supplies
`source_review_path` and `source_review_sha256` binding accepted source hash
and actual observation. Use only genuine authorized reviewed sources, not a
rejected candidate. The caller owns the rasterization/provenance evidence.
The exact map is united with the immediate parent's own Canny contour at the
full working field before native ControlNet consumption. It is never RGB
pasted into output or faded over a viewport; source bytes, parent contour,
combined guide and overlap counts are recorded and the native reported guide
hash must match. This is an optional new recipe, not a default or proof that
any given concept will appear. Semantic review still decides whether to use
its unblended child as the next parent.
