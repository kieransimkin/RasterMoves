# Very large upscales with prompted detail in-fill

**Important reusable workflow.** Use this for detailed cover artwork and other
large canvases (8K, 16K, and larger) where a learned upscale alone is
insufficient, but the original composition, typography, signature, symbols,
colour scheme and negative space must survive. The detail model adds plausible
new structure; it is not recovery of verified original information.

## Workflow at a glance

1. Preserve and hash the original. Select final dimensions first. Save and
   independently decode the complete non-generative baseline at that resolution.
2. Run a learned upscaler before the final geometry resize. Use native CUDA
   when it is available and explicitly admitted; never silently fall back to CPU.
3. Make the protection mask in source coordinates, then map it to the exact
   final-resolution canvas. Protect signatures, logos, text, important contours,
   glyphs, highlights and deliberate black/negative-space margins. White = locked;
   black = editable. Feather protection **outwards only**, never weaken a white
   lock or expand the editable area through feathering.
4. Calibrate the prompted diffusion detail on representative crops taken from
   the *final-resolution baseline*. Compare the actual native output with the
   same baseline, not a scaled-up lower-resolution preview.
5. Perform native same-size, prompted detail in-fill at the final dimensions.
   Use globally positioned overlapping tiles and a bounded streaming assembly,
   not independently processed large chunks with discontinuous borders.
6. Apply the seam-suppression high-frequency delta transfer described below,
   composite with overlap-normalized weights, and restore locked pixels exactly.
7. Decode and verify the full lossless output. Keep the original, baseline,
   masks, model/source hashes, final settings, and per-tile receipts. Deliver
   verified final artwork separately; do not represent a partial preview as final.

**Do not** refine at 8K and then interpolate the refined result to 16K. New
prompted structure must be produced at 16K when 16K is the requested master.

## Recommended starting settings

These are starting settings, not universal model guarantees. There are two
independent sets of tiles; do not confuse the learned-upscale tiles with
diffusion tiles.

| Stage | Settings / reason |
|---|---|
| Learned upscale | Real-ESRGAN General x4v3, native CUDA (Spandrel FP16 offline); input tile 128px, overlap 24px, context pad 16px. |
| Final geometry | Resize the learned model result to the exact target width/height, before any diffusion. A native x4 model followed by geometry resize is not an x13 or x16 learned model. |
| Native detail | SD1.5 ControlNet Tile, matching baseline, 512px tile; exact pinned base and ControlNet weights, Diffusers 0.38 CUDA FP16, model CPU offload, DDIM. |
| Diffusion overlap | **128px** (one quarter of tile size) for aggressive large artwork; start from 112px if reproducing the proven 8K recipe. Compare against the actual crop. Do not increase tile size unless measured VRAM and context quality justify it. |
| Tile positioning | A single global grid, nominal stride 384px for 512/128. Use endpoint-aligned positions for exact coverage; derive fixed per-position seeds. |
| Mask transition | At final resolution, outward-only Gaussian protection feather around 24px. Combine with the original hard mask using pixelwise maximum. Restore all hard-white pixels after final compositing. |
| Semantic strength | Prompt for the actual desired structure (e.g. connected fine neural graph lattices, tiny synaptic junctions, recursive branching/fractal geometry, repeated geometric eye icons). Preserve the original palette and intentional empty space. |
| Detail calibration | Start with strength 0.80, 22 scheduler steps, guidance/CFG 8.2, ControlNet scale 0.35 and end 0.95, calibrated native blend approximately 0.877 for the stronger LOOK BOTH WAYS profile. These are crop-calibrated example settings, not defaults for every image. Reduce/change prompt strength when overproduction or palette drift is observed. |
| Seam suppression | Use high-frequency *generated delta* transfer with a 15px Gaussian low-frequency component, then normalized overlap blending and exact restoration of the protected baseline. |

The 8K Five Alive run used 512px diffusion tiles with **112px overlap** and
preserved the protected pixels. That earlier successful seam treatment
increased overlap rather than tile size. A higher 128px overlap is the
recommended next profile for more aggressive 16K prompted in-fill; the full
16K result is not yet qualified until the whole image is decoded and checked.

### Example calibrated semantic prompt

```text
Dense interconnected neural network graph lattice, dozens of delicate linked
synaptic junctions, geometric polygon wireframe mesh, recursively branching
fractal spirals within circuit cells, repeating tiny geometric eye-symbol line
icons, intricate microscopic luminous amber-gold filaments etched into deep
black vellum, crisp fine metallic traces, dark negative space
```

This is an artwork-specific example. Specify equivalent structures and colour
constraints for other images; check tokenizer truncation. Increasing denoising
alone is not equivalent to strengthening semantic guidance. The initial
semantic crop used 17 actual denoising steps out of 22 configured per tile.
Use a fixed root seed plus deterministic global tile coordinates/IDs; record
each actual model seed and output digest.

## High-frequency delta transfer

A strong prompt and higher denoising can generate a low-frequency colour or
brightness shift that differs between tiles. A narrow overlap then exposes
block boundaries. Do not repair this by globally blurring the artwork or
discarding the generated high-frequency detail.

For a baseline crop B and the native generated result G, use float arithmetic
before clipping:

- D = G - B, modulated by the approved editable mask.
- L = GaussianBlur(G, radius=15) - GaussianBlur(B, radius=15), computed on
  the same aligned, mask-adjusted crops.
- Refined crop = B + gain × D - low-frequency-suppression × L.

For Five Alive, the verified 8K implementation used gain 0.88 and
suppression 0.74. In the stronger 16K seam calibration, the proposed
parameters are gain 0.96 and suppression 0.65 with the low-frequency
correction restricted by the feathered editable mask. The 16K crop's adjusted
pixel difference remains derived from actual native diffusion. This is a
local seam/palette correction, not additional model inference.

The exact 16K preview treatment of a preblended native crop rescales its
delta by the new editable fraction divided by the old editable fraction
(where the old fraction is positive), computes the blurred difference from
that feathered result, and uses
B + 0.96 D - 0.65 L × (new editable fraction). Never divide by zero;
fully locked pixels are set exactly to the baseline afterwards.

Blend neighbouring tile contributions by their actual taper weights divided
by accumulated weight, not by an unnormalized sum. Never paint arbitrary
squared chunk boundaries; feather and normalize globally. The final compositor
must preserve a complete hard protection mask, including any safety-held
regions, after every delta calculation.

## Streaming, checkpointing and resource guards

At 16384² there are 268,435,456 pixels: one RGB uint8 buffer is about 768 MiB,
one float32 RGB buffer about 3 GiB, and a float32 weight map about 1 GiB.
Several full-size float buffers are unsafe on a 32 GiB workstation under load.
A 72MP per-refinement-call limit is not a reason to lift all allocation
guards and pass the whole 268MP canvas to a single in-memory operation.

- Use bounded native 512px calls with a globally frozen plan. Store actual
  settled tile receipts/results in an output-specific directory; assemble
  in bounded strips/chunks with overlap halos or disk-backed arrays.
- Use one global coordinate system independent of compositor chunk geometry.
  Chunk cores are merely storage/assembly boundaries, not independent model
  inference regions. A 2048px core with ~256px halo is an example memory
  partition; avoid duplicated native inference for the same global tile.
- Freeze a configuration fingerprint over source, baseline, mask, model
  and component identities, prompt, seed/coordinates, sampler, strength,
  guidance, tile/overlap, feather, blend and delta transfer. Changing a
  parameter requires a new explicitly named plan; do not silently combine
  evidence or replay unsettled dispatches.
- Journal dispatch before execution, then atomically commit each settled
  output and digest. On interruption reconcile dispatch vs terminal receipt;
  never replay an uncertain or safety-rejected tile. Retain checkpoints and
  resume only eligible unattempted regions under the same pinned profile.
- Preflight actual free RAM, model placement/VRAM, GPU temperature, disk
  reserve and expected artifact sizes. Keep guard thresholds appropriate
  to the device and concurrent workloads; stop or wait rather than force
  allocation, silently reduce quality or purge unrelated assets.
- Check the installed native producer runtime (VibeFlow plus required IPC
  dependencies: the verified working local setup was VibeFlow 0.3.0,
  aiohttp 3.14.5, python-socketio 5.20.0, and python-engineio 4.15.3).
  Reuse the installed compatible environment; avoid changing a live process. Preserve its real socket emissions; a headless caller
  must not suppress the producer. A registered socket is not proof of
  displayed previews; verify a subscriber/receipt when available.

## Safety and verification

### Example measured admission guards (Dragon-specific)

For the 16K profile on the RTX 4060 Ti 8GB workstation: initial host RAM
at least 8 GiB, CUDA-reported free ≥4 GiB, driver physical free ≥3400 MiB,
temperature below 75°C and utilization below 90%; before each native tile
available RAM ≥3.7 GiB, live RAM ≥3 GiB, free VRAM ≥900 MiB and temperature
below 80°C. Z: initial free reserve ≥800 MiB, live reserve ≥600 MiB,
C: reserve ≥3 GiB, and assembly RAM ≥5 GiB after unloading the model.
These are actual conservative starting gates for this machine, not promises
about other devices or permission to reduce guards. Wait for admission
rather than closing unrelated user workloads.

If the native model safety checker rejects a tile, leave the entire affected
baseline rectangle permanently protected, including overlap. Record the
rejection and no-output receipt, and do not retry it under different prompts,
seeds, strengths or other parameters to bypass the check. Continue only
untouched, admitted areas with the checker active if the remaining coverage
can still satisfy the requested result. Stop and report if rejections
materially compromise quality; never claim complete detail in held areas.

Before full dispatch, inspect multiple representative final-scale crops:
flat/dark areas, edges and adjacent tile seams, iconic small features, and
dense/fractal areas. Compare actual native generated detail and
seam-corrected output. Keep a hard-white mask test; a feathered edge may
change only permitted pixels. Do not judge only a global change magnitude:
visual recognizability, palette, black level, line contrast, and absence of
blockiness are required.

Final acceptance checklist:

- Dimensions are exact (e.g. 8192² or 16384²); full lossless file decodes.
- Original hash unchanged; original and learned baseline separately retained.
- Native-generated change is non-zero in admitted editable regions; actual
  native denoising counts and settled tile result hashes recorded.
- Every hard-locked pixel and every safety-held region is byte-identical to
  the baseline, including alpha where present.
- No visible tile-edge blocks, colour steps, doubled borders or halo seams
  in full-image preview and native-resolution boundary crops; overlapping
  weights normalize without gaps.
- Exact final settings, source, baseline, masks, output hashes, held
  rectangles and counts are preserved. Report incomplete coverage explicitly.
- The user receives the verified master and preview, with no accidental
  replacement of the original.

## Observed provenance and status

- **Five Alive, 20 December 2026:** 1254² original to 8192², CUDA
  Real-ESRGAN x4v3 128/24/16; SD-Turbo FP16 prompted refinement 512/112,
  158 native tiles, 320.2s. Gaussian15 delta coefficients 0.88/0.74,
  source mask softened with Gaussian19; protected pixels identical. Final
  lossless file verified. This is the proven large-upscale precedent.
- **LOOK BOTH WAYS, 26 December 2026:** source 1254², verified 16384²
  baseline directly from the original using learned CUDA upscale and exact
  geometry resize. Baseline SHA-256
  `65561a5601bdebdcd26524fb0cb040d01b7ce8bfcd7017ebcaf4ec2eb84fafcd`.
  Native 16K-scale semantic crop at strength 0.80/guidance 8.2, 512px
  tiles, native blend approximately 0.877, stronger lattice/fractal prompt;
  exact 230,965 locked crop pixels. The earlier crop with 96px overlap
  showed blockiness; outward-only feather24 and Gaussian15 delta correction
  were tested on the actual native crop. Move to 128px overlap for the
  full 16K streaming workflow. Full streaming uses the 128px overlap and the globally frozen tile plan; held regions remain source-only. The full 16K final image and seam acceptance
  are still in progress; do not mark this new configuration fully qualified
  until the completed render passes the final checklist.

For the 16K run, the native checker remains active. Its declared stop gate
is at least 12 safety holds, or over 10% after 20 attempted editable tiles,
or safety-adjacent exclusions over 8% of the initial editable area. These
thresholds protect truthful reporting rather than alter the classifier.

At 21:30 UTC the 128px-overlap global stream was admitted: 1,849 planned
512px positions and 854 initially editable tiles, after fully preserving
and excluding overlap with the prior source-only safety-held rectangle.
One untouched native tile was dispatched. The seam-corrected calibration
crop preserved every hard lock; the low-frequency correction reduced its
mean RGB deviation from 1.95 to 1.19, suppressing block tone changes without
inventing or smoothing away the actual native high-frequency structure.
Actual adjacent-tile seam QA, full output and final acceptance remain pending.
