# Explicit whole-field Turbo structure route

The generic recursive semantic pyramid keeps the existing Canny default.
A new job may explicitly select structure_backend="sd-turbo-img2img" and
supply structure_strength, structure_steps, and optional structure_prompt_weight.
The working grid must be multiples of eight; use a compatible structure_edge.
This route has native zero guidance, no ControlNet/negative prompt options,
uses the same pinned local SD-Turbo snapshot for a separate whole-field
structure pass and detail tiles, and leaves its published native model
configuration unchanged. Actual native callbacks and model/checker report
are retained; the learned CPU SPAN transport and original high-band QA
remain required. No model downloads, fallback, or reuse from a mismatched plan.

Use the existing semantic-pyramid-plan/advance/review commands with base_options,
per-depth options and explicit ramps for structure_strength,
structure_prompt_weight and detail_prompt_weight. The default distinct-prompt
guard is retained. Authors intentionally repeating a motif at successive scales
can explicitly set allow_repeated_structure_prompt=true; actual new-scale
motif visibility and registration must still be separately reviewed before the
next depth. Direct overscan-layer also supports explicit backend/structure
strength/steps/prompt weight and detail prompt weight.

No native visual defaults or production quality are established by this source
contract or its mocked tests. Use only a reviewed actual source and qualified
native route; keep held outputs separate.
