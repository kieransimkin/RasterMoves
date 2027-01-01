# Named fast native full-resolution recipe

`raised-cosine-2beat-native-detail-swept-pan-v2` generation binds the FrameRudiments
`raised-cosine-2beat-smooth-pan-v2` camera, genuine 2x internal output, genuine 2x world
overscan, historic integrated registered target taper and unlocked detail
target planning. This paired recipe is the **canonical starting point for
every newly authored AI fast zoom**, not merely an example or alternative.
Discover and resolve the complete pair through
[WorkflowMoves fast AI zoom guidance](https://github.com/kieransimkin/WorkflowMoves/blob/main/workflows/framerudiments-fast-ai-zoom.md)
and the [FrameRudiments camera recipe](https://github.com/kieransimkin/FrameRudiments/blob/main/docs/eased-fast-zoom-replay.md)
before setting up a new shot. Clone the resolved defaults; record intentional
project deviations, reason and bounded review in the project manifest.
Existing standalone Canny, whole-field Turbo and frozen explicit options
are unchanged. Caller supplies actual prompts, source/checkpoint identity,
registered parent/target extent, reviewed guide if any, seeds and resource
admission. Do not reuse incompatible descendants or change native checker
configuration.

`fast_native_depth_recipe(depth)` freezes original requested structure ramp
.05/.15/.25/.375/.50/.625/.75 then plateau. The first two map to actual native
.2 strength, five configured steps, t199, and static new source residual
weight .25/.75, respectively. Later exact native steps and timesteps are
included in the recipe. Detail embedding .50/.55/.60/.65/.70/.75/plateau with
native .5 strength, two configured steps and t499, guidance zero. Structure
and detail each use the published unchanged SD Turbo provider. No Canny
attached. Detail gain1.35 and existing .25–.40 band projection; gain or
visual exceptions must be explicitly scoped, never silently promoted.

## Camera-first smooth pan and real swept native fields

The default v2 pair retains native structure/detail ramps, 2x oversampling,
216-degree shutter, registered taper, and exact bounded assembly. Existing
frozen explicit `raised-cosine-2beat-native-detail-v1` remains available via
`profile="raised-cosine-2beat-native-detail-v1"`, preserving its exact recipe
and plan fields. Existing workspaces are never silently migrated.

Choose real image targets and pin the independent time-quintic camera
(37/60 s proposed pan window, unchanged zoom). Plan every positive fractional
contributor and the dense 100 samples/frame sweep before actual final native
inference. Pass the exact selected geometry-only receipt into
`plan_native_fast_field(..., sweep_receipt=receipt)`. The new recipe may be
inspected without a receipt but actual native tile dispatch requires it.
For reusing old fields only, explicitly prove the approved wide time-quintic
reference or bounded C2 depth-Hermite alternative, with independent visual
review; otherwise generate the real required extensions.

`SweptNativeFieldGeometry(base, extension_pixels_ltrb, parent_source_bounds,
parent_source_size, registered_full_bounds=...)` describes the actual
integer parent-aligned expansion, unchanged nominal crop and native density.
Bind exact sweep receipt and accepted registered parent full-image hash,
including the exact integer parent source crop; structure providers must
report these with learned baseline identity. Never fill fictitious padding
or use resized previews. Generate native structure and native detail over
the entire real expanded field. The existing exact complementary native
tile partition must still be possible; choose a sufficient real source
field size if a tiny preview would violate that requirement. Verify actual
field hashes and full camera geometry in FrameRudiments before encoding.

## Real high-resolution tile route

`plan_native_fast_field` requires actual registered geometry, prompts,
parent/checkpoint identity, seeds and explicit disk/working-array budgets.
Native nominal 7680×4320 for 4K output means full-field 15360×8640,
23×13=299 genuine 864×864 native structure tiles and independently 299
detail tiles, minimum overlap192, complementary distributed positions.
Do not raise the monolithic 64MP gate. Full-field stage uses a separate
bounded disk-backed API; lower-res preview or semantic guide is not 8K
native structure. No production quality qualification follows from planning.

`learned_parent_tile` takes the actual learned CPU SPAN 4x backend and
contextual accepted parent crop, produces the exact 2x registered tile
with 16 source-pixel context. Bind the actual SPAN checkpoint report.
Optional `structure_condition_tile` adds a reviewed same-world global
preview semantic residual (guide minus its exact baseline) to each native
condition. Generate each actual new full native structure tile, then
complementary overlap assembly; `apply_structure_residual` performs the
fixed static whole-field source change, not spatial patch opacity. Review
full structure and original geometry/temporal requirements; no native
detail dispatch before actual matching reviewed structure receipt.

Call `create_native_fast_backend` only after live resource/model admission.
`run_native_tile_batch` uses the actual provider and exact supplied condition
tiles with mandatory live guard, immutable per-tile intent/output/terminal,
and bounded dispatch count. Confirm structure input lineage, learned SPAN
checkpoint and exact guide pair; detail input must match reviewed actual
full structure field and receipt. Unmatched native intent holds, never
retry or overwrite. Stage completion means only all native receipts exist,
not artistic acceptance. `assemble_native_stage` validates exact terminal
chain, decodes native tile bytes and writes disk-backed full field. Preserve
original source, exact parent, plan and rejected evidence. Call existing
accepted-checkpoint notification adapter for actual progress.

Use `disk_backed_field.apply_detail` for the actual full-field residual band
projection (row/column separable FFT, float accumulation, one quantized
output), `spectral_metrics` to check actual post-quantization quality. Model
free proof matches the existing full-field FFT on arbitrary aspect synthetic
inputs; hold on failed post-quantization QA, do not lower thresholds. Separate
full-field actual geometry/native motif/temporal/visual admission and exact
registered crop extraction are required. The working-array estimate is not
an overall RAM or CUDA guarantee. No fresh model download, native fallback,
or uncontrolled storage cleanup.

Tests run model-free: exact 299-tile physical coverage and resource bounds,
two aspect overlap/FFT RGB equivalence, structure guide adjunct and static
residual mapping, mock pinned native tile receipt/assembly, positive residual,
no replay and no auto acceptance. Actual full native production remains
separately proven by its own source and receipt chain.


## Bounded assembly default

`assemble_native_stage` verifies the same immutable raw tile receipts and emits a byte-equivalent `field.rgb8` directly, in 512-row float32 stripes, without writing the full float32 accumulation map. Every positive tile contribution uses the existing complementary weighting and global row-major order; quantization remains round-to-nearest/clamp/uint8. The lower-level `overlap_assemble_quantized` and `assemble_structure_triplet` APIs also support this behavior for raw fields and matched baseline/condition/static structure respectively. The triplet residual is applied before overlap, never to separately quantized fields. A live `guard(lo, hi)` may stop any stripe, leaving immutable partial evidence rather than an accepted output. Receipts record the profile, stripe height and accumulator bound, not a blanket host-memory or model-residency guarantee.

At 15360x8640 full overscan, three old simultaneous full float32 RGB accumulators occupy 4,777,574,400 bytes; three 512-row accumulators occupy at most 283,115,520 bytes. In a separately measured full-size existing native field reconstruction, all five full-output and technical-review hashes were identical, with observed peak process working set approximately 3.41 GiB. This is evidence for that measured runtime and geometry, not an unconditional admission threshold for other machines, stages or backends. Keep live GPU/CPU/disk/owner checks, exact source provenance and actual visual/temporal review. Existing sealed jobs remain unchanged. Source-level tests compare byte equality across different stripe boundaries and reject resumed partial scratch.
