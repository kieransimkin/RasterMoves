# Changelog

## 0.9.1 — source update

- Extend reusable tiled refinement with the same pinned SD1.5/SDXL ControlNet catalogue used by image generation. Explicit selections replace the implicit Tile network; omitted selections retain the existing result and call contract.
- Derive Tile and Canny guidance from each current source image, or accept aligned prepared maps. Preprocess once before identical source/guide tile cropping and padding. Preserve fractional seeds, prompt interpolation, alpha, protection masks and colour matching.
- Reuse resident models for scale/schedule changes, reload on model changes, and record guide identities. This supports source structure guidance in FrameRudiments' AI zoom and AI effect nodes.

## 0.9.0 — source update

- Add 16 pinned SD1.5/SDXL ControlNet presets across Generate, Edit and Repaint, with multiple ordered guides, independent strengths/timing, optional Canny preparation, and compatible checkpoint/LoRA loading.
- Add IP-Adapter Plus/Plus Face reference images for SD1.5/SDXL and ordered native image references for Klein Edit. Expose the source, mask, structural guide and portrait inputs needed by LikenessForge through paths, Pillow images and seekable streams.
- Keep control maps aligned through source-region cropping, resize and padding; bound portrait references independently and preserve source alpha and unselected repaint pixels.
- Add matching CLI options, model catalogues and a desktop conditioning editor. CUDA Auto uses sequential offload for conditioned SD pipelines; unsupported engines and families reject before model work.
- Record conditioning recipes, geometry and file hashes; protect reference/control inputs from output/report aliases and changes during inference. Add synthetic loader/geometry tests and real tiny-model Diffusers API checks without production model downloads.

## 0.8.1

- Pass a fractional seed to a diffusion refiner to generate an intermediate noise pattern. Integer seeds keep their original tile streams. [Watch the noise change](docs/noise-path.mp4).

## 0.8.0

- Run RasterMoves CLI commands from native installers with RasterMovesCLI on Windows and the --cli switch on Linux and macOS.
- Add a dedicated image-to-video wizard and CLI with Stable Video Diffusion, SVD-XT, I2VGen-XL and first-image LTX conditioning.

## 0.7.0

- Add local CogVideoX-2B text-to-video and 2-step and 8-step AnimateDiff-Lightning checkpoints to the CLI and desktop. Keep the 4-step preset and its adapter cache as the default.
- Fix LTX first-image decode noise on CUDA and AnimateDiff frozen-linear LoRA training.
- Add SD3.5 Medium Diffusers generation and dataset LoRA training from the post-0.6.0 development branch.

## 0.6.0

- Update LoRA trigger metadata without PyTorch or tensor conversion; validate the SUPIR source pin consistently for LF and CRLF checkouts. Compare path and handle file identities separately on Windows.
- Remove the duplicate, unpinned AnimeVideo manifest while retaining the existing checksum-pinned model ID.

- Add configurable gradient accumulation (effective batch size 1–64) across image and video trainers, including continuation, checkpoint recovery and the desktop training dialog.
- Restore the four missing pinned Real-ESRGAN manifests, retain the existing AnimeVideo identifier and prevent the project model-cache ignore rule from hiding catalogue JSON.
- Validate all twelve manifests in wheel and source distributions; include safetensors in the model-free development dependencies and test the full diffusion pipeline inventory.

- Use the separately released VibeFlow 0.3.0 package for live bitmap IPC, workflow reconstruction and desktop monitoring; retain the RasterMoves producer identity, legacy imports and shared tray startup. Bundle the animated tray assets in native installers.
- Add frozen-GGUF FLUX.1/FLUX.2 Klein dataset LoRA training and independently weighted CUDA Diffusers inference adapters.
- Bound Generate/Edit/Repaint inference resolution independently of final dimensions for both engines; crop large repaint masks with context, preserve unselected pixels, and avoid oversized training crop intermediates.
- Add private captioned training datasets, CUDA SD1.5/SDXL LoRA training, CLI and modal wizard with train-if-missing inference selection; keep all learned weights and provenance within each dataset.
- Add native SD-Turbo, four additional Real-ESRGAN variants and updated descriptions for existing models and a dedicated SeedVR2/SUPIR still-image restoration wizard and CLI with model descriptions and provenance.
- Add image generation and editing with FLUX.1 Schnell and FLUX.2 Klein 4B, 9B, Base 4B, Base 9B and 9B KV GGUF Q5_K_S, model-specific sampling defaults and Diffusers 0.38.0.
- Add FLUX.1 Kontext-dev GGUF Q5_K_S instruction-based Edit in the CLI and wizard, with pinned model-specific weights, group offload and source-size output.
- Add FLUX.1-dev GGUF Q5_K_S for Generate and Edit with pinned weights, local-file reuse, CUDA BF16 and group offload.
- Add local `generate`, `edit` and `repaint` commands using explicit SD1.5/SDXL Diffusers pipelines, with dedicated masked inpainting checkpoints, pinned downloads and provenance.
- Start the desktop with a workflow wizard; preserve existing upscale/video comparison in guided steps and add generation, whole-image editing, brush-mask repainting and result previews.
- Discover compatible local SD1.5/SDXL LoRAs from `models/lora/`, select multiple adapters and individual weights in the wizard or CLI, and report adapter loading and provenance.

## 0.5.0 - 2026-12-11

- Build standalone Windows x64 installers and Linux x86-64 AppImages in separate CPU/CUDA 13 editions, plus an Apple Silicon macOS CPU/MPS installer package.
- Freeze the exact tested wheel with Python, PyTorch, ONNX Runtime, drag/drop and refinement dependencies; download model weights into the user's selected project instead of the installation folder.
- Validate installed/extracted packages after removing the builder environment, including real PyTorch/ONNX upscales, a native GUI run, integrity reports and project preservation during Windows uninstall.
- Gate production publication on the complete native matrix, attach all installers and SHA-256 manifests, and support Windows signatures and Apple signing/notarization when repository credentials exist.
- Split oversized AppImages into verified release pieces with a reassembly downloader; use native Inno Setup data slices for large Windows editions.
- Include the current video GUI, PyAV codecs and native-library dependencies; verify packaged video upscaling, timestamps, audio and poster previews.

## 0.4.1 - 2026-12-11

- Upscale video through the CLI or desktop app with one model session, source frame timestamps and audio stream copying.

## 0.4.0 - 2026-12-10

- Extend the Python/Tk desktop GUI with a project chooser, searchable multi-model selection, backend/device/precision controls, aspect-preserving final sizing and unique output folders.
- Automatically download and verify selected weights in the chosen project's `models/` directory before processing; add manual prefetch, byte/speed progress, unknown-length indication, offline and publisher-checksum controls.
- Observe Hugging Face and Google Drive transfer bytes without modifying global provider progress bars. HTTP cancellation stops at chunk boundaries; blocking provider transfers finish before cancellation is applied.
- Keep controls/input snapshots stable during work, wait for active workers before closing, preserve partial-run reports, and compare original/upscaled/refined images with dimensions and activity diagnostics.
- Add `rastermoves gui [IMAGE] --project-dir PATH`, a Windows GUI executable, native Tk integration checks and a reproducible synthetic demonstration.

## 0.3.5 - 2026-11-02

- Isolate Windows pytest process, fixture and cache paths in a probed unique LocalAppData run root with cleanup.
- Normalize Git text to LF across platforms while retaining CRLF for Windows command scripts.

## 0.3.4 - 2026-10-08

- Add explicit agent capability, improvement, validation and upstream PR guidance to the README and contributor instructions.

## 0.3.3 - 2026-10-08

- Apply the reviewed capability description and author website to OCI container labels as well as language packages. Preserve previously published versions and original logo bytes.


## 0.3.2 - 2026-10-08

- Add an original tool-specific vector logo and PNG companion in the shared DanceFlow visual style.
- Clarify package descriptions from reviewed documentation and KeywordMoves literal-source evidence, without claims of measured search demand.
- Link package descriptions and READMEs to Kieran Simkin’s website and retain branding files in installable packages.


## 0.3.1 - 2026-10-08

- Include the reviewed use-and-improve workflow, evaluation checklist and improvement-loop diagram.
- Document mixed-runtime comparison recovery and clarify the current optional model routes.
- No image-processing algorithm or default-model changes.

## 0.3.0 — 2026-10-02

- Add optional same-size SD1.5/SDXL ControlNet Tile img2img workflows, with pinned
  Hugging Face component revisions, safe checkpoint loading and explicit offline prefetch.
- Add `refiners`, `download-refiner`, standalone `refine`, and `upscale --refiner`.
- Keep original upscaler plugins/defaults unchanged; the heavyweight `refine` extra
  is separate from base, `all` and the published CPU container.
- Use frozen-input spatial tiles, independent diffusion tile controls and coordinate-derived
  seeds; report actual denoising steps instead of implying configured steps all execute.
- Preserve lossless baselines, alpha and protected pixels; add outward mask feathering,
  explicit blending and optional global RGB mean matching.
- Add hash-verified resume, per-workflow journals, failure/interruption baseline retention,
  output collision guards and explicit one-refiner all-model comparisons.
- Extend stage traces with VAE encode/decode, denoising and compositing; record CUDA
  allocator peaks when running the native CUDA refinement backend.
- Add local refiner entry points, offline tests, optional random-weight Diffusers runtime
  CI, opt-in pretrained smoke tests, and installed-artifact workflow smoke checks.
- This is the first ControlNet Tile implementation, not MultiDiffusion/shared-latent
  inference or a SeedVR2/VOSR/SUPIR restoration integration.

## 0.2.1 — 2026-10-02

- Add opt-in `--trace`, `--trace-file` and `--trace-interval` options for single-image,
  batch, all-model and dry-run commands.
- Stream Chrome JSON timelines with nested stage durations, process CPU seconds /
  utilization, RSS/VMS and thread counters, plus system available-memory context.
- Include per-model metrics in comparison summaries; preserve failure/interruption
  traces, mark resumed results as reused rather than inventing new inference timings.
- Distinguish download/cache verification, backend load, inference attempts (including
  OOM retry markers), postprocessing, writes and cleanup.
- Add a lazy optional `trace` dependency extra (`psutil`), also included in `all`/`dev`.
- Never overwrite existing traces; choose numbered defaults on subsequent runs.
- Add tracing documentation, regression tests and installed-artifact tracing smoke tests.
- No model/plugin interface, checkpoint source, architecture or publication-credential changes.

## 0.2.0 — 2026-10-02

- Add `upscale --all-models -o DIRECTORY`, with `--sync-models` for the full
  OpenModelDB catalogue and `--dry-run` to inspect the selection before downloading.
- Process models sequentially with isolated failures, deterministic per-model
  filenames, provenance sidecars and an incremental `summary.json`.
- Add checksum-validated `--resume`, folder locking, explicit overwrite controls,
  interruption recording and nonzero exit codes for incomplete comparisons.
- Add tag-driven CI/CD for PyPI Trusted Publishing, GitHub Release assets/checksums,
  GHCR CPU containers, optional TestPyPI rehearsals and optional Docker Hub mirroring.
- Gate publication on Linux/Windows/macOS tests, optional-runtime tests, wheel/sdist
  validation and isolated-install smoke checks; smoke-test containers before pushing.
- Pin third-party Actions to verified commit SHAs and configure Dependabot updates.
- Add version/tag guards, deterministic source archives, release documentation,
  Dockerfile, and package/repository/author metadata.


## 0.1.1 — 2026-10-02

### RasterMoves rename

- Rename the UpscaleLab distribution, executable, and Python package to `rastermoves`.
- Identify RasterMoves as the image-upscaling component of the DanceFlow family.
- Rename Python plugin entry-point groups to `rastermoves.models` and
  `rastermoves.backends`; update imports, plugin documentation, and examples.
- Rename environment variables to `RASTERMOVES_CACHE`, `RASTERMOVES_PLUGIN_PATH`,
  `RASTERMOVES_OFFLINE`, and `RASTERMOVES_LIVE`.
- Use RasterMoves-specific default cache/config directories, temporary output prefixes,
  HTTP user agent, CLI help, diagnostics, and test workflow settings.
- Include the tool name and version in JSON output provenance reports.
- Add rename regression tests and a migration guide, including reuse of existing
  downloaded weights without requiring another download.

The eight bundled model definitions, model IDs, publisher checksums, source URLs,
licences, supported backends, and image-processing options are unchanged. This is a
local source/wheel release, not a publication to PyPI or GitHub. Legacy command/import
aliases are not installed; see [MIGRATION.md](docs/MIGRATION.md).

## 0.1.0 — 2026-10-02

Initial implementation under the working name UpscaleLab: per-model JSON plugins,
OpenModelDB catalogue import, automatic downloads and caching, Spandrel/PyTorch and
ONNX adapters, tiled inference, CLI and Python API, and regression tests.
