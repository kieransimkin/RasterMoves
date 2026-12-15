"""Tk desktop interface to the canonical RasterMoves download/comparison engines."""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from PIL import ImageTk
except ImportError:
    tk = None  # Headless CLI/container installations can still inspect --version/help.

from . import __version__
from .downloads import Downloader
from .errors import DownloadCancelled, UpscaleError
from .moves import ensure_service
from .paths import cache_dir, project_root
from .pipeline import DEFAULT_MODEL, Upscaler
from .video import VIDEO_SUFFIXES, poster, upscale_video
from .refinement.specs import BUILTINS
from .registry import Registry
from .specs import ModelSpec
from .sweep import _validate, run_all_models

SUPPORTED_INPUTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def comparison_entries(summary: dict, output_dir: Path, source: Path) -> list[tuple[str, Path]]:
    """Return the original plus every successful baseline/final image in display order."""
    entries = [("Original", source)]
    for row in summary.get("results", []):
        if row.get("status") not in {"success", "reused"}:
            continue
        model_id = row.get("model_id", "model")
        baseline = (row.get("refinement_artifacts") or {}).get("baseline", {}).get("file")
        if baseline and (output_dir / baseline).is_file():
            entries.append((f"{model_id} — upscale baseline", output_dir / baseline))
        final = output_dir / row["output"]
        if final.is_file():
            entries.append((f"{model_id} — post-diffusion" if baseline else model_id, final))
    return entries


def unique_output_dir(source: Path, parent: Path | None = None) -> Path:
    parent = parent or source.parent
    base = parent / f"{source.stem}-rastermoves"
    if not base.exists():
        return base
    index = 2
    while (candidate := parent / f"{source.stem}-rastermoves-{index}").exists():
        index += 1
    return candidate


def download_detail(done: int, total: int | None, elapsed: float) -> str:
    amount = f"{done / 1024**2:.1f}"
    amount += f" / {total / 1024**2:.1f} MiB" if total else " MiB (size unknown)"
    if done and elapsed > 0:
        amount += f" · {done / 1024**2 / elapsed:.1f} MiB/s"
    return amount


def image_options(mode: str, value: str) -> dict:
    if mode == "Native model scale":
        return {}
    keys = {"Scale": "scale", "Width": "width", "Height": "height", "Long edge": "long_edge"}
    try:
        number = float(value) if mode == "Scale" else int(value)
    except ValueError as exc:
        raise UpscaleError("Enter a positive number for the final size (whole pixels for dimensions).") from exc
    if not math.isfinite(number) or number <= 0:
        raise UpscaleError("Final size must be finite and positive.")
    return {keys[mode]: number}


@dataclass(frozen=True)
class RunRequest:
    """Values captured on the Tk thread; workers never read live widgets/state."""
    specs: tuple[ModelSpec, ...]
    registry: Registry
    cache: Path
    source: Path | None
    output: Path | None
    backend: str
    device: str
    precision: str
    offline: bool
    strict_checksums: bool
    image_options: dict
    refiner: str


class RasterMovesGUI:
    def __init__(self, root: tk.Tk, *, project_dir=None, input_path=None, wizard_home=None):
        self.root = root
        self.wizard_home = wizard_home
        self._wizard_pages = []
        self._wizard_index = 0
        root.title(f"RasterMoves {__version__}")
        root.geometry("1320x900")
        root.minsize(960, 680)
        self.events: queue.Queue = queue.Queue()
        self.cancel_event = threading.Event()
        self.busy = False
        self.closing = False
        self.worker = None
        self.source = None
        self.output_dir = None
        self.entries = []
        self.original_photo = self.result_photo = None
        self.resize_timer = None
        self.controls = []
        self.selected_ids = {DEFAULT_MODEL}
        self.project_dir = Path(project_dir or project_root()).expanduser().resolve()
        self.cache = cache_dir(self.project_dir / "models")
        self._bind_model_caches()
        self.registry = Registry(self.cache)
        self.specs = self.registry.search()
        self.visible_specs = []
        self._build()
        from .desktop import build_info
        native = build_info()
        if native:
            edition = native["edition"].upper()
            root.title(f"RasterMoves {__version__} — {edition}")
        self._install_drop_target()
        self._refresh_models()
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.poll_timer = root.after(16, self._drain_events)
        if input_path:
            self.set_source(Path(input_path))

    def _track(self, widget, state="normal"):
        self.controls.append((widget, state))
        return widget

    def _bind_model_caches(self):
        for name, relative in {"HF_HOME": "huggingface", "TORCH_HOME": "torch",
                               "CUDA_CACHE_PATH": "cuda", "TRITON_CACHE_DIR": "triton",
                               "TORCHINDUCTOR_CACHE_DIR": "torchinductor"}.items():
            os.environ[name] = str(self.cache / relative)

    def _build(self):
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Title.TLabel", font=("TkDefaultFont", 20, "bold"))
        style.configure("Section.TLabel", font=("TkDefaultFont", 10, "bold"))
        style.configure("Run.TButton", padding=(12, 8))
        outer = ttk.Frame(self.root, padding=14)
        self._wizard_outer = outer
        outer.pack(fill="both", expand=True)
        header = ttk.Frame(outer)
        header.pack(fill="x", pady=(0, 12))
        ttk.Label(header, text="RasterMoves", style="Title.TLabel").pack(side="left")
        ttk.Label(header, text=f"  {__version__}   ·   Local image and video upscaling").pack(side="left")
        project = ttk.Frame(outer)
        project.pack(fill="x", pady=(0, 12))
        self.project_label = ttk.Label(project, text=f"Models: {self.cache}", anchor="w")
        self.project_label.pack(side="left", fill="x", expand=True)
        self._track(ttk.Button(project, text="Choose project…", command=self.choose_project)).pack(side="right")

        body = ttk.Panedwindow(outer, orient="horizontal")
        body.pack(fill="both", expand=True)
        # Scrollable controls remain reachable on smaller displays.
        left = ttk.Frame(body, width=370)
        body.add(left, weight=0)
        scroller = tk.Canvas(left, width=370, highlightthickness=0)
        bar = ttk.Scrollbar(left, orient="vertical", command=scroller.yview)
        scroller.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        scroller.pack(side="left", fill="both", expand=True)
        controls = ttk.Frame(scroller, padding=(0, 0, 10, 0))
        window = scroller.create_window(0, 0, window=controls, anchor="nw")
        controls.bind("<Configure>", lambda _e: scroller.configure(scrollregion=scroller.bbox("all")))
        scroller.bind("<Configure>", lambda e: scroller.itemconfigure(window, width=e.width))

        self._wizard_parent = controls
        self._wizard_scroller = scroller
        controls = self._wizard_section()
        ttk.Label(controls, text="1   INPUT MEDIA", style="Section.TLabel").pack(anchor="w")
        self.drop = ttk.Label(controls, text="Drop an image or video here", anchor="center", relief="groove", padding=12)
        self.drop.pack(fill="x", pady=(6, 4))
        self._track(ttk.Button(controls, text="Browse…", command=self.browse)).pack(fill="x")
        self.input_label = ttk.Label(controls, text="PNG, JPEG, WebP, BMP or TIFF", wraplength=330)
        self.input_label.pack(anchor="w", pady=(5, 12))

        controls = self._wizard_section()
        ttk.Label(controls, text="2   SELECT MODELS", style="Section.TLabel").pack(anchor="w")
        self.search = tk.StringVar()
        self._track(ttk.Entry(controls, textvariable=self.search)).pack(fill="x", pady=(6, 4))
        self.search.trace_add("write", lambda *_: self._refresh_models())
        models_frame = ttk.Frame(controls)
        models_frame.pack(fill="x")
        self.model_list = self._track(tk.Listbox(models_frame, selectmode=tk.MULTIPLE, height=7,
                                                exportselection=False, activestyle="dotbox"))
        scrollbar = ttk.Scrollbar(models_frame, command=self.model_list.yview)
        self.model_list.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.model_list.pack(side="left", fill="both", expand=True)
        self.model_list.bind("<<ListboxSelect>>", self._selection_changed)
        row = ttk.Frame(controls)
        row.pack(fill="x", pady=4)
        self._track(ttk.Button(row, text="Select shown", command=self.select_shown)).pack(side="left")
        self._track(ttk.Button(row, text="Clear", command=self.clear_selection)).pack(side="left", padx=4)
        self._track(ttk.Button(row, text="Refresh", command=self._refresh_models)).pack(side="right")
        self.model_details = tk.StringVar()
        ttk.Label(controls, textvariable=self.model_details, wraplength=330).pack(anchor="w", pady=(0, 10))

        controls = self._wizard_section()
        ttk.Label(controls, text="3   OUTPUT & PROCESSING", style="Section.TLabel").pack(anchor="w")
        options = ttk.Frame(controls)
        options.pack(fill="x", pady=(6, 0))
        options.columnconfigure(1, weight=1)
        self.backend = tk.StringVar(value="auto")
        self.device = tk.StringVar(value="auto")
        self.precision = tk.StringVar(value="fp32")
        self.size_mode = tk.StringVar(value="Native model scale")
        self.size_value = tk.StringVar(value="2")
        self.refiner = tk.StringVar(value="None")
        for index, (label, variable, values) in enumerate([
            ("Backend", self.backend, ["auto", "spandrel", "onnx"]),
            ("Device", self.device, ["auto", "cuda", "mps", "cpu"]),
            ("Precision", self.precision, ["fp32", "fp16"]),
            ("Final size", self.size_mode, ["Native model scale", "Scale", "Width", "Height", "Long edge"]),
        ]):
            ttk.Label(options, text=label).grid(row=index, column=0, sticky="w", pady=2)
            self._track(ttk.Combobox(options, textvariable=variable, values=values,
                                     width=20, state="readonly"), "readonly").grid(
                row=index, column=1, sticky="ew", padx=(8, 0), pady=2)
        ttk.Label(options, text="Size / pixels").grid(row=4, column=0, sticky="w", pady=2)
        self._track(ttk.Entry(options, textvariable=self.size_value, width=20)).grid(
            row=4, column=1, sticky="ew", padx=(8, 0), pady=2)
        ttk.Label(options, text="Refinement").grid(row=5, column=0, sticky="w", pady=2)
        self._track(ttk.Combobox(options, textvariable=self.refiner, state="readonly",
                                 values=["None", *BUILTINS], width=20), "readonly").grid(
            row=5, column=1, sticky="ew", padx=(8, 0), pady=2)
        ttk.Label(controls, text="Optional refinement synthesises detail and downloads additional components.",
                  wraplength=330).pack(anchor="w", pady=(4, 8))
        self.output_parent = tk.StringVar()
        output = ttk.Frame(controls)
        output.pack(fill="x")
        self._track(ttk.Entry(output, textvariable=self.output_parent)).pack(side="left", fill="x", expand=True)
        self._track(ttk.Button(output, text="Folder…", command=self.choose_output)).pack(side="right", padx=(4, 0))
        ttk.Label(controls, text="Output parent; blank saves beside the input. Each run gets a new folder.",
                  wraplength=330).pack(anchor="w", pady=(4, 6))
        self.offline = tk.BooleanVar(value=False)
        self.strict = tk.BooleanVar(value=False)
        self._track(ttk.Checkbutton(controls, text="Offline: use cached weights only", variable=self.offline)).pack(anchor="w")
        self._track(ttk.Checkbutton(controls, text="Require publisher checksums", variable=self.strict)).pack(anchor="w")

        viewer = ttk.Frame(body, padding=(12, 0, 0, 0))
        body.add(viewer, weight=1)
        viewer.columnconfigure(0, weight=1)
        viewer.columnconfigure(1, weight=1)
        viewer.rowconfigure(2, weight=1)
        ttk.Label(viewer, text="COMPARE AGAINST THE ORIGINAL", style="Section.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w")
        self.result_choice = tk.StringVar()
        self.result_box = ttk.Combobox(viewer, textvariable=self.result_choice, state="readonly")
        self.result_box.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(7, 8))
        self.result_box.bind("<<ComboboxSelected>>", lambda _e: self._render_comparison())
        self.original_canvas = tk.Canvas(viewer, background="#202a35", highlightthickness=0)
        self.result_canvas = tk.Canvas(viewer, background="#202a35", highlightthickness=0)
        self.original_canvas.grid(row=2, column=0, sticky="nsew", padx=(0, 3))
        self.result_canvas.grid(row=2, column=1, sticky="nsew", padx=(3, 0))
        for canvas in (self.original_canvas, self.result_canvas):
            canvas.bind("<Configure>", self._schedule_preview)
        self.original_caption = ttk.Label(viewer, text="Original", anchor="center")
        self.original_caption.grid(row=3, column=0, sticky="ew", pady=5)
        self.result_caption = ttk.Label(viewer, text="Result", anchor="center")
        self.result_caption.grid(row=3, column=1, sticky="ew", pady=5)
        ttk.Label(viewer, text="ACTIVITY", style="Section.TLabel").grid(row=4, column=0, columnspan=2, sticky="w", pady=(8, 4))
        self.log = tk.Text(viewer, height=5, wrap="word", state="disabled", relief="flat", padx=8, pady=6)
        self.log.grid(row=5, column=0, columnspan=2, sticky="ew")

        footer = ttk.Frame(outer)
        footer.pack(fill="x", pady=(12, 0))
        self.download_button = self._track(ttk.Button(footer, text="Download selected models", command=self.download_selected))
        self.download_button.pack(side="left")
        self.run_button = self._track(ttk.Button(footer, text="Upscale / compare", style="Run.TButton", command=self.run_suite))
        self.run_button.pack(side="left", padx=8)
        self.cancel_button = ttk.Button(footer, text="Cancel", command=self.cancel, state="disabled")
        self.cancel_button.pack(side="left")
        self.progress = ttk.Progressbar(footer, maximum=100)
        self.progress.pack(side="right", fill="x", expand=True, padx=(16, 0))
        self.status = tk.StringVar(value="Choose an image or video and model. Missing weights download automatically when you run.")
        ttk.Label(outer, textvariable=self.status, wraplength=1180).pack(anchor="w", pady=(8, 0))

        if self.wizard_home is not None:
            self._wizard_nav = ttk.Frame(self._wizard_parent)
            self._wizard_nav.pack(fill="x", pady=(12, 0))
            self._wizard_back_button = self._track(ttk.Button(self._wizard_nav, text="Back", command=self._wizard_back))
            self._wizard_back_button.pack(side="left")
            self._wizard_next_button = self._track(ttk.Button(self._wizard_nav, text="Next", command=self._wizard_next))
            self._wizard_next_button.pack(side="right")
            self._wizard_show()

    def _wizard_section(self):
        if self.wizard_home is None:
            return self._wizard_parent
        page = ttk.Frame(self._wizard_parent)
        self._wizard_pages.append(page)
        return page

    def _wizard_show(self):
        for page in self._wizard_pages:
            page.pack_forget()
        self._wizard_pages[self._wizard_index].pack(fill="x", before=self._wizard_nav)
        self._wizard_scroller.yview_moveto(0)
        self.download_button.pack_forget()
        self.run_button.pack_forget()
        if self._wizard_index >= 1:
            self.download_button.pack(side="left", before=self.cancel_button)
        if self._wizard_index == 2:
            self.run_button.pack(side="left", padx=8, before=self.cancel_button)
        self._wizard_next_button.configure(state="disabled" if self._wizard_index == 2 else "normal")
        self._wizard_back_button.configure(text="New workflow" if self._wizard_index == 0 else "Back")

    def _wizard_next(self):
        if self.busy or self._wizard_index == 2:
            return
        if self._wizard_index == 0 and self.source is None:
            messagebox.showinfo("RasterMoves", "Choose an input image or video first.", parent=self.root)
            return
        if self._wizard_index == 1 and not self._selected_specs():
            messagebox.showinfo("RasterMoves", "Select at least one model.", parent=self.root)
            return
        self._wizard_index += 1
        self._wizard_show()

    def _wizard_back(self):
        if self.busy or (self.worker and self.worker.is_alive()):
            return
        if self._wizard_index:
            self._wizard_index -= 1
            self._wizard_show()
            return
        if self.resize_timer:
            self.root.after_cancel(self.resize_timer)
        self.root.after_cancel(self.poll_timer)
        self._wizard_outer.destroy()
        self.wizard_home(self.project_dir, self.source)

    def _install_drop_target(self):
        try:
            from tkinterdnd2 import DND_FILES
            self.drop.drop_target_register(DND_FILES)
            self.drop.dnd_bind("<<Drop>>", self._on_drop)
        except (ImportError, AttributeError, tk.TclError):
            self.drop.configure(text="Choose an image or video with Browse\nInstall the gui extra for drag and drop")

    def _on_drop(self, event):
        if not self.busy:
            paths = self.root.tk.splitlist(event.data)
            if paths:
                self.set_source(Path(paths[0]))

    def browse(self):
        name = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff"),
                                               ("Videos", " ".join("*" + ext for ext in sorted(VIDEO_SUFFIXES)))])
        if name:
            self.set_source(Path(name))

    def set_source(self, path: Path):
        if self.busy:
            return
        path = path.expanduser().resolve()
        try:
            if path.suffix.lower() in VIDEO_SUFFIXES:
                poster(path).close()
            elif path.suffix.lower() not in SUPPORTED_INPUTS:
                raise UpscaleError("Select a supported image file.")
            else:
                with Image.open(path) as image:
                    image.verify()
        except (OSError, ValueError, UpscaleError) as exc:
            messagebox.showerror("RasterMoves", str(exc), parent=self.root)
            return
        self.source = path
        self.input_label.configure(text=str(path))
        self.entries = [("Original", path)]
        self.result_box.configure(values=[])
        self.result_choice.set("")
        self.result_caption.configure(text="Result")
        self._render_comparison()

    def choose_project(self):
        name = filedialog.askdirectory(initialdir=self.project_dir, title="Project containing the models folder")
        if not name:
            return
        try:
            project = Path(name).resolve()
            cache = cache_dir(project / "models")
            registry = Registry(cache)
            specs = registry.search()
        except (OSError, UpscaleError) as exc:
            messagebox.showerror("RasterMoves", str(exc), parent=self.root)
            return
        self.project_dir, self.cache, self.registry, self.specs = project, cache, registry, specs
        self._bind_model_caches()
        self.project_label.configure(text=f"Models: {cache}")
        self._refresh_models()

    def choose_output(self):
        name = filedialog.askdirectory(title="Parent folder for new result folders")
        if name:
            self.output_parent.set(name)

    def _selected_specs(self):
        return [spec for spec in self.specs if spec.id in self.selected_ids]

    def _selection_changed(self, _event=None):
        self.selected_ids.difference_update(spec.id for spec in self.visible_specs)
        self.selected_ids.update(self.visible_specs[i].id for i in self.model_list.curselection())
        self._describe_selection()

    def select_shown(self):
        self.model_list.selection_set(0, tk.END)
        self._selection_changed()

    def clear_selection(self):
        self.selected_ids.clear()
        self.model_list.selection_clear(0, tk.END)
        self._describe_selection()

    def _refresh_models(self):
        if self.busy:
            return
        query = self.search.get().casefold()
        self.visible_specs = [spec for spec in self.specs if query in
                              f"{spec.id} {spec.name} {spec.architecture} {' '.join(spec.tags)}".casefold()]
        self.model_list.delete(0, tk.END)
        dl = Downloader(self.cache)
        for i, spec in enumerate(self.visible_specs):
            resources = self.registry.get(spec.id).resources()
            cached = any(dl.target(resource).is_file() for resource in resources)
            self.model_list.insert(tk.END, f"{'●' if cached else '↓'}  {spec.id}  ({spec.scale}×)")
            if spec.id in self.selected_ids:
                self.model_list.selection_set(i)
        self._describe_selection()

    def _describe_selection(self):
        selected = self._selected_specs()
        if not selected:
            self.model_details.set("Select a model. ● cached file · ↓ download needed. Files are verified before use.")
            return
        first = selected[0]
        self.model_details.set(f"{len(selected)} selected · {first.architecture}\n"
                               f"{first.id}: {first.license or 'licence unspecified'}\n"
                               f"{first.description}\n"
                               "● cached file · ↓ download needed; verified before use.")

    def _set_busy(self, value: bool):
        self.busy = value
        for widget, normal in self.controls:
            widget.configure(state="disabled" if value else normal)
        self.cancel_button.configure(state="normal" if value else "disabled", text="Cancel")
        if not value:
            if self.wizard_home is not None and self._wizard_index == 2:
                self._wizard_next_button.configure(state="disabled")
            self.progress.stop()
            self.progress.configure(mode="determinate")
            self._refresh_models()
            if self.closing:
                self.root.after_idle(self.close)

    def _request(self, processing: bool) -> RunRequest:
        specs = tuple(self._selected_specs())
        if not specs:
            raise UpscaleError("Select at least one model.")
        if processing and self.source is None:
            raise UpscaleError("Choose an input image or video first.")
        if processing and self.source.suffix.lower() in VIDEO_SUFFIXES:
            if len(specs) != 1 or self.refiner.get() != "None":
                raise UpscaleError("For video, select one upscale model and set refinement to None.")
        if processing and self.device.get() == "cpu" and self.precision.get() == "fp16":
            raise UpscaleError("Choose fp32 for CPU processing.")
        parent = (Path(self.output_parent.get()).expanduser().resolve()
                  if processing and self.output_parent.get().strip() else None)
        if parent and (not parent.is_dir()):
            raise UpscaleError("Choose an existing output parent folder.")
        return RunRequest(specs, self.registry, self.cache, self.source,
                          unique_output_dir(self.source, parent) if processing else None,
                          self.backend.get(), self.device.get(), self.precision.get(),
                          self.offline.get(), self.strict.get(),
                          image_options(self.size_mode.get(), self.size_value.get()) if processing else {},
                          self.refiner.get())

    def download_selected(self):
        self._start_worker(False)

    def run_suite(self):
        self._start_worker(True)

    def _start_worker(self, processing: bool):
        if self.busy:
            return
        try:
            request = self._request(processing)
        except UpscaleError as exc:
            messagebox.showinfo("RasterMoves", str(exc), parent=self.root)
            return
        self.cancel_event.clear()
        self._set_busy(True)
        self.progress.configure(value=0)
        self.status.set("Checking selected weights…")
        self._append_log(f"Models folder: {request.cache}")
        self.worker = threading.Thread(target=self._worker_wrapper, args=(request, processing),
                                       name="rastermoves-gui-worker", daemon=False)
        self.worker.start()

    def _worker_wrapper(self, request, processing):
        try:
            self._download_models(request, processing)
        except DownloadCancelled as exc:
            self.events.put(("status", str(exc)))
        except Exception as exc:
            self.events.put(("error", f"{type(exc).__name__}: {exc}"))
        finally:
            self.events.put(("busy", False))

    def _check_cancelled(self):
        if self.cancel_event.is_set():
            raise DownloadCancelled("Cancelled. Completed models and results are retained.")

    def _download_models(self, request, run_after):
        video = run_after and request.source.suffix.lower() in VIDEO_SUFFIXES
        if run_after and not video:
            _validate(request.source, request.output, "png", request.image_options)
        failures = 0
        for index, spec in enumerate(request.specs, 1):
            self._check_cancelled()
            resources = request.registry.get(spec.id).resources(request.backend)
            errors = []
            started, last_event = time.monotonic(), 0.0

            def progress(done, expected, label, index=index, model=spec.id, started=started):
                nonlocal last_event
                now = time.monotonic()
                terminal = label in {"complete", "cached"}
                if not terminal and now - last_event < 0.05:
                    return
                last_event = now
                fraction = 1.0 if terminal else min(0.99, done / expected) if expected else None
                pct = ((index - 1 + fraction) / len(request.specs) * 100) if fraction is not None else None
                detail = "Verified cached weights" if label == "cached" else download_detail(done, expected, now - started)
                self.events.put(("progress", pct, f"{model}: {detail} · {label}"))

            dl = Downloader(request.cache, offline=request.offline, strict_checksums=request.strict_checksums,
                            progress=progress, cancelled=self.cancel_event.is_set)
            for resource in resources:
                try:
                    self.events.put(("status", f"Preparing {spec.id} ({index}/{len(request.specs)})…"))
                    path = dl.get(resource)
                    self.events.put(("log", f"Ready: {spec.id} → {path}"))
                    break
                except UpscaleError as exc:
                    if isinstance(exc, DownloadCancelled):
                        raise
                    errors.append(str(exc))
            else:
                failures += 1
                self.events.put(("log", f"{spec.id}: {'; '.join(errors) or 'No matching weight resource.'}"))
            self.events.put(("progress", index / len(request.specs) * 100,
                             f"Prepared {index}/{len(request.specs)} models · {failures} failed"))
        if video:
            if failures:
                raise UpscaleError("Video model preparation failed. See the download log.")
            self._run_video(request)
        elif run_after:
            self._run_sweep(request)
        else:
            self.events.put(("status", f"Model preparation finished: {len(request.specs) - failures} ready, "
                             f"{failures} failed. Folder: {request.cache}"))

    def _run_video(self, request):
        self._check_cancelled()
        request.output.mkdir()
        output = request.output / (request.source.stem + "-upscaled.mkv")

        def progress(index, total):
            self._check_cancelled()
            if index == 1 or index % 10 == 0:
                self.events.put(("progress", index / total * 100 if total else None, f"Frame {index}"))

        with Upscaler(request.specs[0].id, registry=request.registry, cache_dir=request.cache,
                      offline=True, strict_checksums=request.strict_checksums, device=request.device,
                      backend=request.backend, precision=request.precision) as up:
            upscale_video(request.source, output, up, on_frame=progress, **request.image_options)
        self.events.put(("video_complete", output))

    def _run_sweep(self, request):
        self._check_cancelled()
        refinement = None
        if request.refiner != "None":
            from .refinement.diffusers_backend import download_bundle
            from .refinement.specs import get_spec
            spec, _ = get_spec(request.refiner)

            def refiner_progress(done, total, role, name, state):
                self._check_cancelled()
                self.events.put(("progress", done / total * 100 if total else None,
                                 f"{request.refiner}: {state} {role}/{name} ({done}/{total} files)"))

            download_bundle(spec, cache_dir=request.cache, offline=request.offline,
                            strict_checksums=request.strict_checksums, progress=refiner_progress)
            refinement = {"refiner": request.refiner, "options": {}, "cache_dir": str(request.cache),
                          "offline": True, "device": request.device, "precision": request.precision,
                          "offload": "none", "vae_tiling": True, "scheduler": "ddim",
                          "strict_checksums": request.strict_checksums, "external_plugins": False}
        self.events.put(("phase", "Stop after model"))
        self.events.put(("log", f"Results: {request.output}"))

        def progress(index, total, model, state):
            self._check_cancelled()
            done = index if state in {"success", "failed", "reused"} else index - 1
            self.events.put(("progress", done / total * 100, f"{model}: {state} ({index}/{total})"))

        try:
            summary = run_all_models(request.source, request.output, request.specs,
                                     session_options={"cache_dir": request.cache, "device": request.device,
                                                      "backend": request.backend, "precision": request.precision,
                                                      "offline": True, "strict_checksums": request.strict_checksums},
                                     image_options=request.image_options, registry=request.registry,
                                     progress=progress, refinement=refinement)
        except DownloadCancelled:
            summary = json.loads((request.output / "summary.json").read_text(encoding="utf-8"))
        self.events.put(("complete", summary, request.output, request.source))

    def cancel(self):
        if self.busy:
            self.cancel_event.set()
            self.cancel_button.configure(state="disabled")
            self.status.set("Stopping safely. Waiting for the current provider transfer or processing model to return…")

    def close(self):
        if self.busy:
            self.closing = True
            self.cancel()
            return
        if self.worker and self.worker.is_alive():
            self.root.after(16, self.close)
            return
        if self.resize_timer:
            self.root.after_cancel(self.resize_timer)
        self.root.after_cancel(self.poll_timer)
        self.root.destroy()

    def _append_log(self, text):
        self.log.configure(state="normal")
        self.log.insert(tk.END, text + "\n")
        self.log.see(tk.END)
        self.log.configure(state="disabled")

    def _drain_events(self):
        try:
            # Bound one drain so download chatter cannot starve Tk input/painting.
            for _ in range(100):
                event = self.events.get_nowait()
                kind = event[0]
                if kind == "progress":
                    if event[1] is None:
                        if str(self.progress["mode"]) != "indeterminate":
                            self.progress.configure(mode="indeterminate")
                            self.progress.start(16)
                    else:
                        self.progress.stop()
                        self.progress.configure(mode="determinate", value=event[1])
                    self.status.set(event[2])
                elif kind in {"status", "error"}:
                    self.status.set(event[1])
                    self._append_log(event[1])
                    if kind == "error" and not self.closing:
                        messagebox.showerror("RasterMoves", event[1], parent=self.root)
                elif kind == "log":
                    self._append_log(event[1])
                elif kind == "phase":
                    self.cancel_button.configure(text=event[1])
                elif kind == "busy":
                    self._set_busy(event[1])
                elif kind == "video_complete":
                    output = event[1]
                    self.entries.append(("Upscaled video", output))
                    self.output_dir = output.parent
                    self.result_box.configure(values=["Upscaled video"])
                    self.result_choice.set("Upscaled video")
                    self.status.set(f"Finished: {output}")
                    self._append_log(f"Finished: {output}")
                    self.progress.stop()
                    self.progress.configure(mode="determinate", value=100)
                    self._render_comparison()
                elif kind == "complete":
                    _, summary, output_dir, source = event
                    self.output_dir = output_dir
                    self.entries = comparison_entries(summary, output_dir, source)
                    labels = [label for label, _ in self.entries[1:]]
                    self.result_box.configure(values=labels)
                    self.result_choice.set(labels[0] if labels else "")
                    failed = summary.get("counts", {}).get("failed", 0)
                    state = "Stopped" if summary.get("status") == "interrupted" else "Finished"
                    text = f"{state}: {len(labels)} result(s), {failed} failed model(s). {output_dir}"
                    self.status.set(text)
                    self._append_log(text + " · See summary.json for details.")
                    self.progress.stop()
                    self.progress.configure(mode="determinate", value=100 if state == "Finished" else 0)
                    self._render_comparison()
        except queue.Empty:
            pass
        self.poll_timer = self.root.after(16, self._drain_events)

    def _schedule_preview(self, _event=None):
        if self.resize_timer:
            self.root.after_cancel(self.resize_timer)
        self.resize_timer = self.root.after(120, self._render_comparison)

    @staticmethod
    def _photo(path, width, height):
        if width < 20 or height < 20:
            return None, ""
        with (poster(path) if path.suffix.lower() in VIDEO_SUFFIXES else Image.open(path)) as opened:
            image = ImageOps.exif_transpose(opened)
            dimensions = f"{image.width} × {image.height}"
            image.thumbnail((width - 20, height - 20), Image.Resampling.LANCZOS)
            return ImageTk.PhotoImage(image.convert("RGBA")), dimensions

    def _render_comparison(self):
        self.resize_timer = None
        for canvas in (self.original_canvas, self.result_canvas):
            canvas.delete("all")
        if not self.entries:
            for canvas, text in [(self.original_canvas, "Your original image"),
                                 (self.result_canvas, "Upscaled results appear here")]:
                canvas.create_text(canvas.winfo_width() / 2, canvas.winfo_height() / 2,
                                   text=text, fill="#cad6e2", width=250)
            return
        selected = next((p for label, p in self.entries[1:] if label == self.result_choice.get()), None)
        for path, canvas, attr, caption, label in [
            (self.entries[0][1], self.original_canvas, "original_photo", self.original_caption, "Original"),
            (selected, self.result_canvas, "result_photo", self.result_caption, self.result_choice.get()),
        ]:
            if path:
                try:
                    photo, size = self._photo(path, canvas.winfo_width(), canvas.winfo_height())
                    setattr(self, attr, photo)
                    if photo:
                        canvas.create_image(canvas.winfo_width() / 2, canvas.winfo_height() / 2, image=photo)
                    caption.configure(text=f"{label}\n{size}")
                except (OSError, ValueError) as exc:
                    self._append_log(f"Preview unavailable: {exc}")


def create_root():
    try:
        from tkinterdnd2 import TkinterDnD
    except ImportError:
        return tk.Tk()
    return TkinterDnD.Tk()


def main(argv=None, *, require_project=False) -> int:
    parser = argparse.ArgumentParser(description="RasterMoves desktop upscale, generate, edit and repaint wizard.")
    parser.add_argument("input", type=Path, nargs="?", help="Optional image to open.")
    parser.add_argument("--project-dir", type=Path, help="Project root; weights and provider caches use its models/ folder.")
    parser.add_argument("--version", action="version", version=f"RasterMoves {__version__}")
    args = parser.parse_args(argv)
    ensure_service()
    if tk is None:
        parser.error("Tkinter is required for the desktop window. Install Python's Tk support (python3-tk on Linux).")
    try:
        root = create_root()
    except tk.TclError as exc:
        parser.exit(1, f"Cannot open the RasterMoves desktop window: {exc}\n")
    try:
        from .wizard import WorkflowWizard
        WorkflowWizard(root, project_dir=args.project_dir, input_path=args.input,
                       require_project=require_project)
        root.mainloop()
    except (OSError, UpscaleError) as exc:
        messagebox.showerror("RasterMoves startup", str(exc), parent=root)
        root.destroy()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
