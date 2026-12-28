# Agent instructions for RasterMoves

- Read README.md, docs/ and CLI help. Inspect pipelines, model manifests, backends, tiling, caching and supported image formats before duplicating an image operation.
- Use the relevant existing capabilities as fully as the task warrants. Always look for a useful improvement to this tool. Fix a reusable gap here rather than copying its engine or carrying a private workaround; record why no change is justified when that is the result.
- Submit improvements as PRs to https://github.com/kieransimkin/RasterMoves/pulls. Never leave a completed reusable improvement only in a local fork. Keep changes focused and preserve the tool's identity and compatibility contracts.
- Add relevant regression coverage, documentation and a reproducible example when behaviour changes. Follow docs/RELEASING.md and scripts/release_tools.py; run the relevant pipeline, model, CLI and package tests in .github/workflows/tests.yml.
- Keep credentials, account data, private media and rights records out of source, fixtures, logs and packages. Use synthetic fixtures or explicitly authorised public examples and preserve their provenance/licences.
- Use [CONTRIBUTING.md](CONTRIBUTING.md) for review. Maintainers publish accepted, validated improvements as a fresh matching GitHub release and verify configured registry destinations. Preserve existing tags and release assets; publication and deployment remain subject to applicable authorisation.
- Website: https://kieransimkin.co.uk/danceflow/

## Keep README documentation current

- Whenever a feature is added or changed, update the relevant README.md in the same change to reflect the resulting behaviour. This applies to every feature addition or modification, including APIs, commands, configuration, defaults, integrations and removals.
- Update affected feature descriptions, usage instructions, options, examples and limitations. For tools or packages with their own README.md, update that README as well as the repository README when its overview or usage is affected.
- Check the README against the implemented and verified behaviour before committing, opening or merging a PR, publishing a release or handing off the work. A feature change is incomplete until its README documentation is current; a changelog or other documentation does not replace this requirement.

## Full ecosystem and release preflight

Before every new workflow run, check the latest stable official release and observe the actual runtime used by the job. Follow [the shared preflight](https://github.com/kieransimkin/DanceFlow/blob/main/docs/workflows/release-preflight.md) and this project's [people-and-agent guide](docs/ECOSYSTEM.md). Review the complete relevant capability inventory rather than only a familiar command. Consider every DanceFlow component against the actual task; use and compose all applicable supported capabilities, and improve a concrete reusable gap in its canonical repository. Record why existing capabilities suffice when no change is justified. No catalogue checklist expands the task, authorises model downloads/training, or proves integration. Preserve exact source/package identity, clocks, model-local storage, privacy, costs, immutable releases and separate deployment gates.

## Preflight temporary-directory access

Before any long, costly, model-backed, media-rendering, build, test, packaging or release command that creates private or atomic temporary directories, run a disposable preflight with the exact runtime, user or sandbox, and intended output parent. The probe must create a unique directory, write and read a file, atomically rename it, then remove the file and directory.

Keep temporary data and caches under the owning project on `Z:`; model weights and model-specific caches remain under that project's ignored `models/`. If the probe returns `WinError 5`, access denied, a rename failure or a cleanup failure, stop before the expensive command. Preserve the exact error and use the documented narrowly approved unrestricted recovery from the outset only when the task requires it. Use a fresh output directory and do not repeat the already-failing full job in the restricted shell.

After any unrestricted recovery, verify that the final output is readable and writable from the normal managed environment. If it is not, copy the completed bytes into a pre-created project-local directory that passed the probe, verify hashes, and retain the original failure and recovery evidence. Do not edit global ACLs, switch caches to `C:`, terminate unrelated processes or claim the underlying permission problem is fixed. Repositories that own temporary-directory creation should provide and test a reusable preflight helper rather than relying only on this instruction.

## Observable long-running operations (shared DanceFlow standard)

- Treat every remote-host operation (including loopback services), model load/download/inference, CPU/GPU-heavy task, large disk scan/copy/hash/archive, subprocess, and retry/polling wait as potentially slow. Announce the actual phase before starting; emit elapsed-time heartbeats during indeterminate waits (aim for 10–15 seconds), and real byte/item/frame/step counts when known. Do not fabricate percentages, ETAs, or completion.
- Preserve existing native progress callbacks and job IDs. CLI progress belongs on stderr (or the documented opt-in diagnostic stream); MCP/JSON stdout remains protocol-only. GUI work must stay off the UI thread, marshal progress safely to the UI, display a meaningful phase and elapsed time, and expose cancellation only where supported. Stop heartbeat/timers on success, failure and cancellation.
- Report the safe service/operation, retry attempt, reason/status, remaining deadline and next delay when applicable. Never log credentials, signed URLs, request bodies, private input names or raw sensitive upstream errors. Preserve explicit network/model/paid-use consent, bounded retry/timeouts and cancellation; never add an automatic retry of a billable or non-idempotent request merely to report progress.
- Keep durable artifacts, exact source/runtime identity, review and registry gates distinct from progress. Reuse the canonical component APIs and project-local ignored model caches. Before expensive temporary-file work, verify create/write/read/rename/delete in the intended parent under the actual runtime; do not weaken security settings or move existing caches silently.
- Update README and relevant tests for behavior changes. Use synthetic/mocked slow operations to verify early progress, monotonic elapsed time, clean machine-readable output, and truthful success/failure/cancellation. For GUI changes verify real rendered feedback and responsiveness where the host is available; distinguish unverified host acceptance from passing unit tests.
