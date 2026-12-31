# Independent semantic child scenes

The existing recursive overscan remains unchanged. For independently generated
child scenes, the separate registration gate uses real padded source pixels,
mutual ORB/RANSAC correspondence, reciprocal corner error, complete bilinear
source support and low-band/edge/motion gates. No model or checker is invoked
here. Use `python -m rastermoves.refinement.child_registration --help`.

Call `prepare_child_registration` with an exact parent, independently generated
candidate, `OverscanGeometry`, actual candidate XYWH world bounds, native receipt
path and SHA-256, and explicit named-form review bound to the candidate and receipt.
The normalized native receipt binds artifact_sha256, model_identity,
prompt_sha256, seed, and actual native safety_checker_present / safety_flagged
observations; absent checker is null flag, not a screening pass. Do not fabricate
provenance or reuse rejected native results. Registration may hold where imagery
has insufficient correspondence, real density or compatible motion. Generate and
review new intermediate scenes instead of using fades or pasted patches.

Use `record_registered_child_review` to seal exact image/registration hashes and
explicit motif/continuity visual approval. Default output is working-size only;
true full-field native geometry requires adequate actual candidate pixel density
and explicit full output size. Only reviewed full-field output receives the exact
nominal crop for the next child. No visual recipe or native model capability is
qualified by synthetic geometry tests.
