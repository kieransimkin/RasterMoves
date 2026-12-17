"""Tk frontend for the small video recipes; inference stays on a worker thread."""
from pathlib import Path
from dataclasses import replace
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .errors import UpscaleError, DownloadCancelled
from .video_generation import (
    DEFAULT_IMAGE_VIDEO_MODEL, DEFAULT_VIDEO_MODEL, IMAGE_VIDEO_MODELS, TEXT_VIDEO_MODELS,
    VIDEO_MODELS, VideoGenerationOptions, generate_video,
)


class VideoGenerationDialog:
    def __init__(self, parent, cache, input_path=None, *, image_route=False):
        self.parent = parent
        self.cache = cache
        self.image_route = image_route
        self.model_choices = IMAGE_VIDEO_MODELS if image_route else TEXT_VIDEO_MODELS
        self.action = "Animate an image" if image_route else "Generate video"
        self.window = tk.Toplevel(parent)
        self.window.title(f"RasterMoves · {self.action}")
        self.window.transient(parent)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.geometry("830x790")
        self.window.minsize(700, 630)
        # Modal while open: the existing workflow must not start a second GPU job.
        self.window.grab_set()
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.worker = None
        self.busy = False
        self.closing = False
        self.timer = None
        self.fields = {}
        self.controls = []
        default_model = DEFAULT_IMAGE_VIDEO_MODEL if image_route else DEFAULT_VIDEO_MODEL
        self.model = tk.StringVar(self.window, default_model)
        source = str(input_path) if input_path and Path(input_path).suffix.lower() in {
            ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"} else ""
        if source and not image_route:
            self.model.set("ltx-2b-095")
        self.source = tk.StringVar(self.window, source)
        self.output = tk.StringVar(self.window)
        self.offline = tk.BooleanVar(self.window, False)
        self.dataset = tk.StringVar(self.window)
        self.dataset_weight = tk.StringVar(self.window, "0.8")
        self.status = tk.StringVar(self.window, "Ready")
        self.description = tk.StringVar(self.window)
        self._build()
        self.model_defaults()

    def _track(self, widget):
        self.controls.append((widget, str(widget.cget("state"))))
        return widget

    def _build(self):
        frame = ttk.Frame(self.window, padding=16)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text=self.action, font=("TkDefaultFont", 17, "bold")).pack(anchor="w")
        ttk.Label(frame, text="8 GB preview presets · silent MP4 · NVIDIA CUDA · project-local model cache",
                  wraplength=760).pack(anchor="w", pady=(4, 10))
        picker = self._track(ttk.Combobox(frame, textvariable=self.model, values=self.model_choices, state="readonly"))
        picker.pack(fill="x")
        picker.bind("<<ComboboxSelected>>", lambda _event: self.model_defaults())
        ttk.Label(frame, textvariable=self.description, wraplength=760, justify="left").pack(anchor="w", pady=6)
        ttk.Label(frame, text="Motion / scene prompt").pack(anchor="w")
        self.prompt = self._track(tk.Text(frame, height=3, wrap="word"))
        self.prompt.pack(fill="x", pady=(0, 5))
        self.negative = tk.StringVar(self.window)
        self.negative_entry = self._track(ttk.Entry(frame, textvariable=self.negative))
        self.negative_entry.pack(fill="x")
        ttk.Label(frame, text="Negative prompt (optional, guidance above 1)").pack(anchor="w")
        source_label = "Input image (required)" if self.image_route else "First image (optional, LTX)"
        for label, var, browse in ((source_label, self.source, self.browse_source),
                                   ("Output MP4", self.output, self.browse_output)):
            row = ttk.Frame(frame)
            row.pack(fill="x", pady=4)
            ttk.Label(row, text=label, width=30).pack(side="left")
            self._track(ttk.Entry(row, textvariable=var)).pack(side="left", fill="x", expand=True)
            self._track(ttk.Button(row, text="Browse…", command=browse)).pack(side="right", padx=(6, 0))
        from .training import datasets
        adapters = ttk.Frame(frame)
        adapters.pack(fill="x", pady=4)
        ttk.Label(adapters, text="Training dataset (optional)", width=30).pack(side="left")
        self.dataset_picker = self._track(ttk.Combobox(adapters, textvariable=self.dataset,
                                                       values=("", *datasets(self.cache)), state="readonly"))
        self.dataset_picker.pack(side="left", fill="x", expand=True)
        self.dataset_weight_entry = self._track(ttk.Entry(adapters, textvariable=self.dataset_weight, width=6))
        self.dataset_weight_entry.pack(side="left", padx=5)
        self.refresh_datasets = self._track(ttk.Button(adapters, text="Refresh", command=lambda: self.dataset_picker.configure(
            values=("", *datasets(self.cache)))))
        self.refresh_datasets.pack(side="left")
        settings = ttk.Frame(frame)
        settings.pack(fill="x", pady=5)
        for index, (key, label) in enumerate((("width", "Width"), ("height", "Height"), ("frames", "Frames"),
                                               ("fps", "FPS"), ("steps", "Steps"), ("guidance", "Guidance"),
                                               ("seed", "Seed"), ("device", "Device"), ("offload", "Offload"))):
            var = self.fields[key] = tk.StringVar(self.window)
            row, col = divmod(index, 3)
            ttk.Label(settings, text=label).grid(row=row, column=col * 2, sticky="w", padx=3, pady=4)
            widget = (ttk.Combobox(settings, textvariable=var, values=("auto", "group", "model", "sequential", "none"),
                                   state="readonly", width=12) if key == "offload" else
                      ttk.Entry(settings, textvariable=var, width=12))
            self._track(widget).grid(row=row, column=col * 2 + 1, sticky="ew", padx=(0, 12), pady=4)
            settings.columnconfigure(col * 2 + 1, weight=1)
        self._track(ttk.Checkbutton(frame, text="Offline — use pinned cached weights only", variable=self.offline)).pack(anchor="w")
        nav = ttk.Frame(frame)
        nav.pack(side="bottom", fill="x", pady=(8, 0))
        self.run_button = self._track(ttk.Button(nav, text=self.action, command=self.start))
        self.run_button.pack(side="right")
        self.cancel_button = ttk.Button(nav, text="Cancel", command=self.close, state="normal")
        self.cancel_button.pack(side="left")
        self.progress = ttk.Progressbar(frame, maximum=100, mode="determinate")
        self.progress.pack(fill="x", pady=(8, 3))
        ttk.Label(frame, textvariable=self.status, wraplength=760).pack(anchor="w")
        self.log = tk.Text(frame, height=6, state="disabled", wrap="word")
        self.log.pack(fill="both", expand=True)

    def model_defaults(self):
        spec = VIDEO_MODELS[self.model.get()]
        options = VideoGenerationOptions(model=self.model.get())
        for key, var in self.fields.items():
            var.set(str(getattr(options, key)))
        self.description.set(f"{spec.label} — {spec.note}\nDefault: {spec.frames} frames / {spec.fps} fps, {spec.steps} steps; {spec.offload} offload. Not a guaranteed VRAM bound.")
        self._apply_model_controls()

    def _apply_model_controls(self):
        spec = VIDEO_MODELS[self.model.get()]
        for widget in (self.prompt, self.negative_entry):
            widget.configure(state="normal" if spec.accepts_prompt else "disabled")
        self.dataset_picker.configure(state="readonly" if spec.trainable else "disabled")
        for widget in (self.dataset_weight_entry, self.refresh_datasets):
            widget.configure(state="normal" if spec.trainable else "disabled")

    def browse_source(self):
        path = filedialog.askopenfilename(parent=self.window, filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff")])
        if path:
            self.source.set(path)
            if not VIDEO_MODELS[self.model.get()].image_pipeline:
                self.model.set("ltx-2b-095")
                self.model_defaults()

    def browse_output(self):
        path = filedialog.asksaveasfilename(parent=self.window, defaultextension=".mp4", filetypes=[("MP4 video", "*.mp4")])
        if path:
            self.output.set(path)

    def start(self):
        if self.busy:
            return
        try:
            source = Path(self.source.get()) if self.source.get().strip() else None
            if self.image_route and source is None:
                raise UpscaleError("Choose an input image.")
            if source is not None and not source.is_file():
                raise UpscaleError("Choose an existing first image.")
            if not self.output.get().strip():
                raise UpscaleError("Choose an MP4 output file.")
            output = Path(self.output.get())
            if output.suffix.lower() != ".mp4" or output.is_symlink() or output.with_suffix(output.suffix + ".json").is_symlink():
                raise UpscaleError("Choose a regular .mp4 output and sidecar location.")
            model = self.model.get()
            spec = VIDEO_MODELS[model]
            options = VideoGenerationOptions(model=model,
                                             prompt=self.prompt.get("1.0", "end-1c") if spec.accepts_prompt else "",
                                             negative_prompt=self.negative.get() if spec.accepts_prompt else "",
                                             **{k: int(v.get()) for k, v in self.fields.items()
                                                if k not in {"guidance", "device", "offload"}},
                                             guidance=float(self.fields["guidance"].get()), device=self.fields["device"].get(),
                                             offload=self.fields["offload"].get()).validate(source)
            overwrite = output.exists() or output.with_suffix(output.suffix + ".json").exists()
            if overwrite and not messagebox.askyesno("Overwrite?", "Replace existing video and its report?", parent=self.window):
                return
            offline = self.offline.get()
            requests, train_missing = (), False
            if spec.trainable and self.dataset.get():
                from .training import ready_adapter, dataset_dir, require_captioned, TrainingOptions
                from .lora import LoraSelection
                selection = LoraSelection(self.dataset.get(), float(self.dataset_weight.get())).validate()
                require_captioned(dataset_dir(selection.name, self.cache), include_video=True)
                requests = ((selection.name, selection.weight),)
                if not ready_adapter(selection.name, options.model, None, "generate", self.cache):
                    defaults = TrainingOptions(model=options.model, device=options.device)
                    train_missing = messagebox.askyesno("Train video dataset?",
                        f"{selection.name} has no matching video adapter. Train now with {defaults.steps} steps, "
                        f"{defaults.resolution}px, rank {defaults.rank}, {defaults.video_frames} clip frames? "
                        "Use Training on the main menu to customize these settings. Training may take considerable time.",
                        parent=self.window)
                    if not train_missing:
                        return
        except (ValueError, OSError, UpscaleError) as exc:
            messagebox.showerror("RasterMoves", str(exc), parent=self.window)
            return
        self.busy = True
        self.stop.clear()
        for widget, _ in self.controls:
            widget.configure(state="disabled")
        self.cancel_button.configure(text="Cancel run")
        self.progress["value"] = 0
        self.status.set("Preparing video model…")

        def work():
            try:
                from .video_training import select_video_datasets
                selected = select_video_datasets(requests, options.model, self.cache, train_missing=train_missing,
                    offline=offline, device=options.device, progress=lambda pct, msg: self.events.put(("progress", pct, msg)),
                    cancelled=self.stop.is_set)
                result = generate_video(replace(options, loras=selected), output, source=source, cache_dir=self.cache,
                                        offline=offline, overwrite=overwrite,
                                        progress=lambda pct, msg: self.events.put(("progress", pct, msg)),
                                        cancelled=self.stop.is_set)
                self.events.put(("done", None, str(result)))
            except DownloadCancelled:
                self.events.put(("cancelled", None, "Cancelled; no partial MP4 was published."))
            except Exception as exc:
                self.events.put(("error", None, str(exc)))
        self.worker = threading.Thread(target=work, name="rastermoves-video-generation")
        self.worker.start()
        self.timer = self.window.after(80, self.poll)

    def poll(self):
        self.timer = None
        try:
            while True:
                kind, pct, msg = self.events.get_nowait()
                self.status.set(msg)
                self.log.configure(state="normal")
                self.log.insert("end", msg + "\n")
                # Bound the text log during download byte updates.
                if int(self.log.index("end-1c").split(".")[0]) > 250:
                    self.log.delete("1.0", "51.0")
                self.log.see("end")
                self.log.configure(state="disabled")
                if kind == "progress":
                    if pct is None:
                        if str(self.progress.cget("mode")) != "indeterminate":
                            self.progress.configure(mode="indeterminate")
                            self.progress.start(15)
                    else:
                        self.progress.stop()
                        self.progress.configure(mode="determinate", value=pct)
                    continue
                self.progress.stop()
                self.progress.configure(mode="determinate", value=100 if kind == "done" else 0)
                self.busy = False
                for widget, state in self.controls:
                    widget.configure(state=state)
                self._apply_model_controls()
                self.cancel_button.configure(text="Close")
                if self.closing:
                    self.close()
                    return
                if kind == "error":
                    messagebox.showerror("RasterMoves", msg, parent=self.window)
                elif kind == "done":
                    messagebox.showinfo("Video complete", msg, parent=self.window)
        except queue.Empty:
            pass
        if self.busy:
            self.timer = self.window.after(80, self.poll)

    def close(self):
        if self.busy:
            self.stop.set()
            self.closing = True
            self.cancel_button.configure(state="disabled")
            self.status.set("Cancellation requested; waiting for the current model operation to finish…")
            return
        if self.timer is not None:
            self.window.after_cancel(self.timer)
        self.window.grab_release()
        self.window.destroy()
