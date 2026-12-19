# RasterMoves desktop upscaler

RasterMoves 0.4.0 uses Python's Tk interface and the existing download, checksum,
upscale and comparison engines. It does not require a web server.

![Actual RasterMoves desktop interface with a synthetic source and its neural upscale](media/rastermoves-gui.png)

Actual Windows capture. Source artwork is an original synthetic demonstration fixture;
the output is produced by the [SPANkendata](https://openmodeldb.info/models/4x-SPANkendata)
ONNX model by crustaceous-d, whose recorded model licence is CC-BY-SA-4.0.

## Launch and choose a project

```bash
python -m pip install "rastermoves[torch,gui]"
rastermoves-gui --project-dir ./my-project
# Or use the CLI/module entry point:
rastermoves gui ./image.png --project-dir ./my-project
python -m rastermoves.gui --project-dir ./my-project
```

Source checkouts also include `start_gui.bat`, `start_gui.ps1`, and `start_gui.sh`.
These existing convenience launchers bootstrap Python and install the complete optional
stack; the smaller installation above is enough for ordinary PyTorch upscaling.
Tk must be available in Python. Linux distributions commonly provide `python3-tk`;
drag and drop additionally uses `tkinterdnd2`, installed by the `gui` extra.
Without that extra, Browse still works. Install `onnx`/`onnx-gpu` for the chosen ONNX
backend or `refine` when using diffusion refinement.

The project defaults to `RASTERMOVES_PROJECT_ROOT`, a source checkout, or the current
working directory for a packaged installation. **Choose project** changes the visible
models directory. An explicit GUI project always uses `PROJECT/models/`; the CLI's
separate cache override does not redirect that GUI selection. Keep `models/` ignored
in the project's version control. No image is uploaded for inference.

## Download and install selected models

1. Search the locally registered catalogue and select the models you need. Only
   `4x-realesr-general-x4v3` is selected initially. Filtering preserves selections,
   including selected models temporarily hidden by the filter.
2. Review the displayed model licence; catalogue presence does not establish backend
   compatibility or permission for every use. The CLI's `info MODEL` shows sources
   and full metadata. `rastermoves --cache-dir PROJECT/models sync` explicitly imports
   more catalogue metadata, then restart the GUI to load it.
3. Use **Download selected models** to prefetch weights, or open an image and click
   **Upscale / compare** to download missing weights automatically before inference.

Weights use content-addressed filenames below `models/weights/`. Integrity receipts,
Hugging Face caches, Google Drive partial files and refinement component caches stay
inside the same project models directory. Existing weights are verified before reuse.
No checkpoint, model repository or Python dependency is silently installed globally.
Model downloads install data; backend dependencies remain normal Python extras.

The progress area reports byte counts, known totals, transfer speed and current model.
An unknown total stays indeterminate until completion. Hugging Face and Google Drive
byte counts are observed from this resource's transfer files without replacing global
provider progress bars; refinement reports component-file progress. A cached-file marker
means a file exists, with integrity checked when used. Publisher checksums are enforced
when selected; otherwise a model without one retains a local integrity receipt.

**Cancel** stops HTTP downloads at a received-chunk boundary and cancels waits for
another process's model lock. A blocking Hugging Face/Google Drive call must return
before cancellation is applied. Completed weights remain cached; the uncommitted
weight `.part` is removed. A provider may retain its resumable cache below `models/`.
The window keeps running while it waits and does not claim the transfer already stopped.

## Process and compare

Choose **Backend**, **Device** and **Precision**; use fp32 on CPU. Final **Scale**,
**Width**, **Height** or **Long edge** preserves aspect ratio. The native neural pass
still runs at the model's own integer scale, followed by the canonical Lanczos resize.
Select **Native model scale** to use that native size.

An empty output parent saves beside the input. Every run creates a new numbered folder,
so neither an original nor an earlier comparison is silently overwritten. It contains
`model-MODEL_ID.png`, a provenance JSON sidecar and `summary.json`. Failed models are
isolated and their diagnostics remain in the activity pane and summary. Downloads are
completed before inference, which runs offline against those installed weights.

The result selector compares the original with each successful output and displays
dimensions. Optional refinement synthesises detail and needs additional large model
components; it preserves both a pure-upscale baseline and the refined image.
Review actual output for lettering, faces, alpha and invented detail before using it.

The GUI snapshots settings and disables project/input/model changes while a worker is
active. During processing **Stop after model** waits for the active model, preserving
its result and recording the interruption. Window closure waits for owned work to
return before destroying Tk. Previews honour EXIF orientation; closing or opening a
different source clears stale result selections.

## Actual demonstration and verification

[Play the recorded desktop demonstration](media/rastermoves-gui-demo.mp4).

The silent recording shows the real GUI's model-download and comparison workflow on
the synthetic fixture, with native progress and the resulting image dimensions.
The interface text provides its transcript: choose project/image/model, download
weights, run the upscale, then select a result. No private release artwork is used.
Capture requested 60 fps; the retained 1920×1350 recording measured 55.78 fps on this
Windows host under disk load. A smaller-window retry also fell below the target.
The recording preserves actual capture timestamps rather than padding duplicate frames.

Reproduce the fixture and launch the interface:

```bash
python examples/gui_demo.py --project-dir ./demo-project
# Reproduce native integration checks on a headless Linux host:
xvfb-run -a python -m pytest -q tests/test_gui.py tests/test_gui_desktop.py
```

Native tests exercise automatic download, manual prefetch, project-local cache paths,
checksum reuse offline, responsive Tk callbacks, immutable input/setting snapshots,
cancellation cleanup, safe closure and a real canonical image/comparison pipeline with
a synthetic test backend. Download tests also observe incremental provider bytes.
These controlled fixtures establish GUI/engine integration; the captured demonstration
separately exercises the selected real pretrained model. They do not qualify every
catalogue model, accelerator, provider account or optional refiner.

### Video input

Browse or drop a video and choose one model with refinement set to None. The original and result panes show the first frame. The output folder contains the upscaled MKV with its compatible audio tracks. Cancel stops at a frame boundary. See the [CLI example and demonstration](../README.md#upscale-a-video).

## ControlNet guides and extra reference images

In **Generate**, **Edit** or **Repaint**, choose your model and open **ControlNet and
reference images…** from the prompt/settings page. The dialog edits a temporary
selection; **Apply** accepts it and **Cancel** keeps your previous selection. The
prompt page remains scrollable at the minimum window size.

For SD1.5 or SDXL, the **ControlNet guides** tab lets you add several guides, each
with its own image, matching model, strength and start/end fraction of denoising.
Select a row to update it, or remove and reorder guides with the list buttons.
The guide order is the model order passed to inference. Controls are validated
against the selected base family before the worker starts.

Use **none** preprocessing for an already prepared pose, depth, line, normal,
segmentation or edge map. **Canny** creates an edge guide from a photograph for a
compatible Canny model; its low/high thresholds are editable. Choosing a depth
or pose model does not itself estimate depth or pose. For Edit and Repaint, guide
images must match the oriented source dimensions; the engine applies the same
working crop, resize and padding to the source and its guides. For Generate,
guides must match the requested output dimensions.

The **Reference images** tab accepts multiple images in a visible, reorderable
list. SD1.5 and SDXL use a matching **IP-Adapter**; choose Plus Face for face
references or Plus for broader image reference conditioning, then set its
strength. A face reference guides appearance and does not guarantee identity.
Klein **Edit** uses its own image conditioning: the source comes first and these
extra references follow in the displayed order. Extra references retain their
own framing instead of receiving the source's repaint crop. IP-Adapter strength
does not apply to Klein.

ControlNet and extra references currently use **Diffusers**. **Auto** chooses
that backend for these inputs; an explicit incompatible backend or retained
selection after a model change produces a clear error before model work.
Unsupported model choices disable adding new conditioning, while existing
selections remain accessible so you can remove them. Restoration and video
workflows keep their existing input routes.

For conditioned SD1.5/SDXL on CUDA, **Auto** memory offload uses sequential CPU
offload. CPU and MPS do not receive CUDA offload hooks. More guides and reference
images still increase memory use and runtime, so an 8 GB GPU is not a universal
fit guarantee. The shared preflight also rejects more than eight extra references
or a native VRAM budget with conditioning before the worker creates any output.

The wizard passes the same `DiffusionOptions`, ordered control images and ordered
reference images as the CLI and Python API. It does not load a second inference
engine or download weights when the conditioning dialog opens. Synthetic GUI
tests cover ordering, editing, cancellation, model-change validation and the
handoff to the shared runner; they do not establish GPU memory usage or likeness
quality for pretrained models.
