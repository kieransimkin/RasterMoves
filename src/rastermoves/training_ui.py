"""Modal dataset editor and training wizard, shared by home and inference."""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from PIL import Image, ImageOps, ImageTk

from .checkpoints import discover_checkpoints, resolve_checkpoint
from .errors import DownloadCancelled, UpscaleError
from .training import (TRAINABLE, TrainingOptions, create_dataset, dataset_dir, datasets,
                       import_images, require_captioned, samples, set_caption, set_trigger,
                       train_dataset, training_supported, training_resolution, training_runs, resume_dataset, continue_dataset,
                       VIDEO_SUFFIXES, _read_json)
from .video_generation import VIDEO_MODELS


class TrainingDialog:
    def __init__(self, parent, cache, *, dataset=None, target=None, offline=False,
                 on_success=None, on_close=None):
        self.cache, self.target = cache, target
        self.locked_dataset = dataset
        self.on_success, self.on_close = on_success, on_close
        self.window = tk.Toplevel(parent)
        self.window.title("RasterMoves — Training")
        self.window.geometry("850x700")
        self.window.minsize(700, 570)
        self.window.transient(parent)
        self.window.grab_set()
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.dataset = tk.StringVar(self.window, dataset or "")
        self.trigger = tk.StringVar(self.window)
        self.status = tk.StringVar(self.window)
        self.model = tk.StringVar(self.window, "sd15")
        self.mode = tk.StringVar(self.window, "generate")
        self.offline = tk.BooleanVar(self.window, offline)
        self.steps = tk.StringVar(self.window, "600")
        self.gradient_accumulation = tk.StringVar(self.window, "1")
        self.rank = tk.StringVar(self.window, "8")
        self.resolution = tk.StringVar(self.window, "512")
        self.video_frames = tk.StringVar(self.window, "9")
        self.rate = tk.StringVar(self.window, "0.0001")
        self.lr_schedule = tk.StringVar(self.window, "constant")
        self.warmup_steps = tk.StringVar(self.window, "0")
        self.min_lr_ratio = tk.StringVar(self.window, "0.1")
        self.seed = tk.StringVar(self.window, "42")
        self.device = tk.StringVar(self.window, "cuda")
        self.precision = tk.StringVar(self.window, "auto")
        self.training_offload = tk.StringVar(self.window, "auto")
        self.checkpoint_every = tk.StringVar(self.window, "25")
        self.preview_every = tk.StringVar(self.window, "0")
        self.preview_prompt = tk.StringVar(self.window, "")
        self.encoded_cache = tk.StringVar(self.window, "reuse")
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.worker = None
        self.busy = False
        self.pending = None
        self.page = "dataset"
        self.current = None
        self.active_dataset = None
        self.photo = None
        self.frame = ttk.Frame(self.window, padding=16)
        self.frame.pack(fill="both", expand=True)
        self.heading = ttk.Label(self.frame, font=("TkDefaultFont", 17, "bold"))
        self.heading.pack(anchor="w", pady=(0, 12))
        self.nav = ttk.Frame(self.frame)
        self.nav.pack(side="bottom", fill="x", pady=(8, 0))
        self.close_button = ttk.Button(self.nav, text="Close", command=self.close)
        self.close_button.pack(side="left")
        self.back_button = ttk.Button(self.nav, text="Back", command=self.back)
        self.back_button.pack(side="left", padx=5)
        self.next_button = ttk.Button(self.nav, text="Next", command=self.next)
        self.next_button.pack(side="right")
        ttk.Label(self.frame, textvariable=self.status, wraplength=680, justify="left").pack(side="bottom", anchor="w")
        self.body = None
        if target:
            family, checkpoint, mode = target
            self.model.set("local:" + checkpoint if checkpoint else family)
            self.mode.set(mode)
            self.resolution.set(str(training_resolution(family)))
        self.show_dataset()

    def guarded(self, fn):
        try:
            return fn()
        except (OSError, ValueError, UpscaleError) as exc:
            messagebox.showerror("Training", str(exc), parent=self.window)
            return None
        except Exception as exc:
            # FileLock timeout and dependency problems need visible feedback too.
            messagebox.showerror("Training", f"{type(exc).__name__}: {exc}", parent=self.window)
            return None

    def replace_body(self, title, page):
        if self.body is not None:
            self.body.destroy()
        self.page = page
        self.heading.configure(text=title)
        self.status.set("")
        self.body = ttk.Frame(self.frame)
        self.body.pack(fill="both", expand=True)

    def show_dataset(self):
        self.replace_body("1 / 2 — Dataset and captions", "dataset")
        self.back_button.configure(state="disabled")
        self.next_button.configure(text="Training settings →", state="normal")
        ttk.Label(self.body, text="Every image or clip needs a meaningful caption. Describe the subject, style, viewpoint and (for clips) motion.", wraplength=740).pack(anchor="w", pady=(0, 8))
        bar = ttk.Frame(self.body)
        bar.pack(fill="x", pady=4)
        self.dataset_picker = ttk.Combobox(bar, textvariable=self.dataset, state="disabled" if self.locked_dataset else "readonly")
        self.dataset_picker.pack(side="left", fill="x", expand=True)
        self.dataset_picker.bind("<<ComboboxSelected>>", lambda _e: self.guarded(self.change_dataset))
        if not self.locked_dataset:
            ttk.Button(bar, text="New dataset…", command=lambda: self.guarded(self.new_dataset)).pack(side="right", padx=4)
        row = ttk.Frame(self.body)
        row.pack(fill="x", pady=4)
        ttk.Label(row, text="Trigger phrase (optional)").pack(side="left")
        ttk.Entry(row, textvariable=self.trigger).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(row, text="Save trigger", command=lambda: self.guarded(self.save_trigger)).pack(side="right")
        ttk.Button(self.body, text="Import images / clips and adjacent captions…", command=lambda: self.guarded(self.import_files)).pack(anchor="w", pady=5)
        if not self.target:
            ttk.Button(self.body, text="Resume interrupted run…", command=lambda: self.guarded(self.choose_resume)).pack(anchor="w", pady=2)
            ttk.Button(self.body, text="Continue completed adapter…", command=lambda: self.guarded(self.choose_continue)).pack(anchor="w", pady=2)
        panes = ttk.Panedwindow(self.body, orient="horizontal")
        panes.pack(fill="both", expand=True, pady=4)
        left, right = ttk.Frame(panes), ttk.Frame(panes)
        panes.add(left, weight=1)
        panes.add(right, weight=2)
        scroll = ttk.Scrollbar(left, orient="vertical")
        self.image_list = tk.Listbox(left, exportselection=False, yscrollcommand=scroll.set)
        scroll.configure(command=self.image_list.yview)
        scroll.pack(side="right", fill="y")
        self.image_list.pack(side="left", fill="both", expand=True)
        self.image_list.bind("<<ListboxSelect>>", lambda _e: self.guarded(self.select_image))
        self.preview = ttk.Label(right, anchor="center", text="Select an imported image")
        self.preview.pack(fill="both", expand=True)
        ttk.Label(right, text="Caption (UTF-8 text)").pack(anchor="w")
        self.caption = tk.Text(right, height=5, wrap="word")
        self.caption.pack(fill="x")
        ttk.Button(right, text="Save caption", command=lambda: self.guarded(self.save_caption)).pack(anchor="e", pady=4)
        self.current = None
        self.active_dataset = None
        self.dataset_picker.configure(values=datasets(self.cache))
        if not self.dataset.get() and self.dataset_picker["values"]:
            self.dataset.set(self.dataset_picker["values"][0])
        self.guarded(self.change_dataset)

    def choose_resume(self):
        self.save_current()
        if not self.dataset.get():
            raise UpscaleError("Select a dataset first.")
        runs = [row for row in training_runs(self.dataset.get(), self.cache) if row["resumable"]]
        if not runs:
            raise UpscaleError("No interrupted runs with a recovery checkpoint for this dataset.")
        details = "\n".join(f"{row['run_id']} · {row['model']} · {row['checkpoint_step']}/{row['steps']}" for row in runs)
        run_id = simpledialog.askstring("Resume training", "Enter the run ID to resume with its original settings:\n\n" + details,
                                        parent=self.window, initialvalue=runs[-1]["run_id"])
        if run_id:
            run_id = run_id.strip()
            if run_id not in {row["run_id"] for row in runs}:
                raise UpscaleError("Select one of the listed resumable runs.")
            self.start(resume_run=run_id)

    def choose_continue(self):
        self.save_current()
        if not self.dataset.get():
            raise UpscaleError("Select a dataset first.")
        runs = [row for row in training_runs(self.dataset.get(), self.cache) if row["continuable"]]
        if not runs:
            raise UpscaleError("No completed adapters available to continue in this dataset.")
        details = "\n".join(f"{row['run_id']} · {row['model']} · {row['total_optimizer_steps']} total steps" for row in runs)
        run_id = simpledialog.askstring("Continue completed adapter",
            "Choose a completed run ID. Its learned weights will initialize a new run with a fresh optimizer; the original is preserved.\n\n" + details,
            parent=self.window, initialvalue=runs[-1]["run_id"])
        if not run_id:
            return
        run_id = run_id.strip()
        if run_id not in {row["run_id"] for row in runs}:
            raise UpscaleError("Select one of the listed completed runs.")
        steps = simpledialog.askinteger("Additional training", "Number of additional optimizer steps (original settings otherwise inherited):",
                                        parent=self.window, initialvalue=200, minvalue=1, maxvalue=100000)
        if steps is not None:
            batch = simpledialog.askinteger("Effective batch size",
                "Samples per optimizer update (0 = inherit parent setting):",
                parent=self.window, initialvalue=0, minvalue=0, maxvalue=64)
            if batch is None:
                return
            every = simpledialog.askinteger("Training previews", "Generate a fixed-seed validation sample every N steps (0 = off):",
                                            parent=self.window, initialvalue=0, minvalue=0, maxvalue=100000)
            if every is None:
                return
            prompt = None
            if every:
                prompt = simpledialog.askstring("Preview prompt", "Fixed validation prompt (blank = first caption):", parent=self.window)
                if prompt is None:
                    return
            schedule = simpledialog.askstring("Learning-rate schedule",
                "New stage schedule (constant, linear, cosine; blank = inherit parent settings):", parent=self.window)
            if schedule is None:
                return
            schedule = schedule.strip().lower()
            warmup = floor = None
            if schedule:
                if schedule not in ("constant", "linear", "cosine"):
                    raise UpscaleError("Choose constant, linear or cosine.")
                warmup = simpledialog.askinteger("Warmup", "Warmup optimizer steps:", parent=self.window,
                    initialvalue=0, minvalue=0, maxvalue=steps)
                if warmup is None:
                    return
                floor = simpledialog.askfloat("Final learning rate", "Minimum LR ratio (0–1; ignored for constant):",
                    parent=self.window, initialvalue=0.1, minvalue=0, maxvalue=1)
                if floor is None:
                    return
            self.start(parent_run=run_id, additional_steps=steps, preview_every=every, preview_prompt=prompt,
                       gradient_accumulation=batch or None, lr_schedule=schedule or None,
                       warmup_steps=warmup, min_lr_ratio=floor)

    def new_dataset(self):
        self.save_current()
        name = simpledialog.askstring("New dataset", "Dataset name (letters, numbers, hyphens, underscores)", parent=self.window)
        if name:
            create_dataset(name.strip(), self.cache)
            self.dataset_picker.configure(values=datasets(self.cache))
            self.dataset.set(name.strip())
            self.change_dataset()

    def save_trigger(self):
        if self.active_dataset:
            old = _read_json(dataset_dir(self.active_dataset, self.cache) / "dataset.json")["trigger"]
            if old != self.trigger.get().strip():
                set_trigger(self.active_dataset, self.trigger.get(), self.cache)

    def save_current(self):
        if self.page == "dataset" and self.active_dataset:
            self.save_trigger()
            self.save_caption(refresh=False)

    def change_dataset(self):
        self.save_current()
        name = self.dataset.get()
        self.active_dataset = name or None
        self.current = None
        self.trigger.set(_read_json(dataset_dir(name, self.cache) / "dataset.json")["trigger"] if name else "")
        self.reload_images()

    def reload_images(self, select=None):
        self.items = samples(dataset_dir(self.active_dataset, self.cache), include_video=True) if self.active_dataset else []
        self.image_list.delete(0, tk.END)
        self.caption.delete("1.0", tk.END)
        self.current = None
        self.photo = None
        self.preview.configure(image="", text="Select an imported image")
        for i, sample in enumerate(self.items):
            self.image_list.insert(tk.END, ("✓ " if sample.caption else "! ") + sample.path.name)
            if sample.path.name == select:
                self.image_list.selection_set(i)
        self.status.set(f"{sum(bool(s.caption) for s in self.items)} / {len(self.items)} media captioned · {self.active_dataset or 'Create a dataset'}")
        if select is not None:
            self.select_image()

    def import_files(self):
        if not self.active_dataset:
            raise UpscaleError("Create or select a dataset first.")
        self.save_current()
        paths = filedialog.askopenfilenames(parent=self.window, filetypes=[("Images and clips", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff *.mp4 *.mkv *.mov *.avi *.m4v *.webm")])
        if paths:
            names = import_images(self.active_dataset, paths, self.cache)
            self.reload_images(names[0])

    def save_caption(self, refresh=True):
        if self.current is None:
            return
        name = self.current.path.name
        text = self.caption.get("1.0", "end-1c").strip()
        if text != self.current.caption:
            set_caption(self.active_dataset, name, text, self.cache)
            from .training import Sample
            self.current = Sample(self.current.path, text)
        if refresh:
            self.reload_images(name)

    def select_image(self):
        selected = self.image_list.curselection()
        if not selected:
            return
        index = selected[0]
        name = self.items[index].path.name
        if self.current and self.current.path.name == name:
            return
        self.save_caption(refresh=False)
        # Refresh completion markers without losing the requested selection.
        self.items = samples(dataset_dir(self.active_dataset, self.cache), include_video=True)
        for i, item in enumerate(self.items):
            self.image_list.delete(i)
            self.image_list.insert(i, ("✓ " if item.caption else "! ") + item.path.name)
        self.image_list.selection_clear(0, tk.END)
        self.image_list.selection_set(index)
        self.current = self.items[index]
        self.caption.delete("1.0", tk.END)
        self.caption.insert("1.0", self.current.caption)
        if self.current.path.suffix.lower() in VIDEO_SUFFIXES:
            from .video import poster
            thumbnail = ImageOps.contain(poster(self.current.path).convert("RGB"), (390, 260))
        else:
            with Image.open(self.current.path) as image:
                thumbnail = ImageOps.contain(ImageOps.exif_transpose(image).convert("RGB"), (390, 260))
        self.photo = ImageTk.PhotoImage(thumbnail, master=self.window)
        self.preview.configure(image=self.photo, text="")
        self.status.set(f"{sum(bool(s.caption) for s in self.items)} / {len(self.items)} media captioned")

    def show_settings(self):
        self.replace_body("2 / 2 — Model and training settings", "settings")
        self.back_button.configure(state="normal")
        self.next_button.configure(text="Train!", state="normal")
        ttk.Label(self.body, text=f"Dataset: {self.dataset.get()} · outputs remain inside its runs/ folder", wraplength=740).pack(anchor="w", pady=4)
        ttk.Label(self.body, text="Train SD, FLUX, SANA, Z-Image, PixArt or video attention LoRAs on CUDA. Start with SANA 600M, SANA Sprint 600M or PixArt Alpha at 512px/rank 8. Sprint and Z-Image Turbo few-step LoRAs are experimental; verify the original inference schedules after training; video at 256px/9 frames. Real clips teach motion; AnimateDiff adapts appearance only. Auto streams eligible frozen SANA/Z-Image/PixArt/SD3.5/SDXL Lightning, video and packed FLUX GGUF projections from RAM when GPU memory is tight. Actual fit and speed are unqualified.", wraplength=740).pack(anchor="w", pady=(0, 8))
        fields = ttk.Frame(self.body)
        fields.pack(fill="x")
        fields.columnconfigure(1, weight=1)
        self.model_picker = ttk.Combobox(fields, textvariable=self.model, state="disabled" if self.target else "readonly")
        self.mode_picker = ttk.Combobox(fields, textvariable=self.mode, values=("generate", "edit", "repaint"), state="disabled" if self.target else "readonly")
        self.mode_picker.bind("<<ComboboxSelected>>", lambda _e: self.guarded(self.refresh_models))
        self.model_picker.bind("<<ComboboxSelected>>", lambda _e: self.guarded(self.model_defaults))
        rows = [("Workflow", self.mode_picker), ("Base model", self.model_picker)]
        for label, var, choices in [("Optimizer steps", self.steps, None), ("LoRA rank", self.rank, None),
                                    ("Effective batch size (1–64)", self.gradient_accumulation, None),
                                    ("Square training resolution", self.resolution, None), ("Video clip frames", self.video_frames, None),
                                    ("Learning rate", self.rate, None),
                                    ("Seed", self.seed, None), ("CUDA device", self.device, None),
                                    ("Precision", self.precision, ("auto", "bf16", "fp16", "fp32")),
                                    ("Training weight offload", self.training_offload, ("auto", "none", "linear")),
                                    ("Shared encoded cache", self.encoded_cache, ("reuse", "refresh", "off")),
                                    ("Recovery interval (0 = off)", self.checkpoint_every, None),
                                    ("Preview interval (0 = off)", self.preview_every, None),
                                    ("Fixed preview prompt (optional)", self.preview_prompt, None)]:
            widget = (ttk.Entry(fields, textvariable=var) if choices is None else
                      ttk.Combobox(fields, textvariable=var, values=choices, state="readonly"))
            if label == "Precision":
                self.precision_picker = widget
            elif label == "Video clip frames":
                self.video_frames_entry = widget
            elif label == "Training weight offload":
                self.training_offload_picker = widget
            rows.append((label, widget))
        lr_controls = ttk.Frame(fields)
        ttk.Combobox(lr_controls, textvariable=self.lr_schedule, values=("constant", "linear", "cosine"),
                     state="readonly", width=10).pack(side="left")
        ttk.Label(lr_controls, text="Warmup steps").pack(side="left", padx=(8, 3))
        ttk.Entry(lr_controls, textvariable=self.warmup_steps, width=7).pack(side="left")
        ttk.Label(lr_controls, text="Min ratio").pack(side="left", padx=(8, 3))
        ttk.Entry(lr_controls, textvariable=self.min_lr_ratio, width=6).pack(side="left")
        # Keep the schedule adjacent to the existing learning rate field.
        rows.insert(next(i for i, (label, _) in enumerate(rows) if label == "Learning rate") + 1,
                    ("Learning-rate schedule", lr_controls))
        for i, (label, widget) in enumerate(rows):
            ttk.Label(fields, text=label).grid(row=i, column=0, sticky="w", padx=(0, 8), pady=4)
            widget.grid(row=i, column=1, sticky="ew", pady=4)
        ttk.Checkbutton(self.body, text="Offline: use cached base model only", variable=self.offline).pack(anchor="w", pady=8)
        self.guarded(self.refresh_models)

    def refresh_models(self):
        found, _ = discover_checkpoints(self.cache, mode=self.mode.get())
        choices = (*(family for family in TRAINABLE if training_supported(family, self.mode.get())),
                   *("local:" + info.name for info in found if training_supported(info.family, self.mode.get())))
        self.model_picker.configure(values=choices)
        if not self.target and self.model.get() not in choices:
            self.model.set("sd15")
            self.model_defaults()
        self.update_precision_choices()

    def update_precision_choices(self):
        from .flux import FLUX_MODELS
        from .special_training import SPECIAL_TRAINABLE
        from .lightning import LIGHTNING_MODELS
        is_video = self.model.get() in VIDEO_MODELS
        choices = ("auto", "bf16") if is_video or self.model.get() in (*SPECIAL_TRAINABLE, *LIGHTNING_MODELS) else ("auto", "bf16", "fp32") if self.model.get() in FLUX_MODELS else ("auto", "bf16", "fp16", "fp32")
        self.video_frames_entry.configure(state="normal" if is_video else "disabled")
        can_stream = self.model.get() in (*SPECIAL_TRAINABLE, *FLUX_MODELS, *VIDEO_MODELS, *LIGHTNING_MODELS)
        self.training_offload_picker.configure(state="readonly" if can_stream else "disabled")
        if not can_stream:
            self.training_offload.set("auto")
        self.precision_picker.configure(values=choices)
        if self.precision.get() not in choices:
            self.precision.set("auto")

    def model_defaults(self):
        family = self.model.get()
        if family.startswith("local:"):
            family = resolve_checkpoint(family[6:], self.cache, mode=self.mode.get()).family
        self.resolution.set(str(training_resolution(family)))
        self.update_precision_choices()

    def options(self):
        family, checkpoint, mode = (self.target if self.target else (self.model.get(), None, self.mode.get()))
        if not self.target and family.startswith("local:"):
            checkpoint = family[6:]
            family = resolve_checkpoint(checkpoint, self.cache, mode=mode).family
        return TrainingOptions(model=family, checkpoint=checkpoint, mode=mode, steps=int(self.steps.get()), rank=int(self.rank.get()),
                               resolution=int(self.resolution.get()), learning_rate=float(self.rate.get()), seed=int(self.seed.get()),
                               device=self.device.get(), precision=self.precision.get(),
                               video_frames=int(self.video_frames.get()) if family in VIDEO_MODELS else None,
                               training_offload=self.training_offload.get(),
                               checkpoint_every=int(self.checkpoint_every.get()),
                               gradient_accumulation=int(self.gradient_accumulation.get()),
                               lr_schedule=self.lr_schedule.get(), warmup_steps=int(self.warmup_steps.get()),
                               min_lr_ratio=float(self.min_lr_ratio.get())).validate()

    def next(self):
        if self.busy:
            return
        if self.page == "dataset":
            def advance():
                self.save_current()
                if not samples(dataset_dir(self.dataset.get(), self.cache), include_video=True):
                    raise UpscaleError("Import at least one training image or clip first.")
                self.show_settings()
            self.guarded(advance)
        elif self.page == "settings":
            self.guarded(self.start)
        else:
            self.show_dataset()

    def back(self):
        if not self.busy:
            self.show_dataset()

    def start(self, resume_run=None, parent_run=None, additional_steps=None, preview_every=0, preview_prompt=None,
              gradient_accumulation=None, lr_schedule=None, warmup_steps=None, min_lr_ratio=None):
        options = self.options() if resume_run is None and parent_run is None else None
        name, offline = self.dataset.get(), self.offline.get()
        encoded_cache = self.encoded_cache.get()
        if options is not None:
            preview_every = int(self.preview_every.get())
            preview_prompt = self.preview_prompt.get().strip() or None
        if options is not None:
            require_captioned(dataset_dir(name, self.cache), include_video=options.model in VIDEO_MODELS)
        self.replace_body("Training — learned weights will stay in the dataset", "running")
        self.busy = True
        self.stop.clear()
        self.pending = None
        self.close_button.configure(text="Cancel training")
        self.next_button.configure(state="disabled")
        self.back_button.configure(state="disabled")
        self.progress = ttk.Progressbar(self.body, maximum=100, mode="indeterminate")
        self.progress.pack(fill="x", pady=8)
        self.progress.start(15)
        self.log = tk.Text(self.body, height=18, wrap="word", state="disabled")
        self.log.pack(fill="both", expand=True)
        def work():
            try:
                kwargs = dict(offline=offline, progress=lambda pct, text: self.events.put(("progress", pct, text)),
                              cancelled=self.stop.is_set)
                if parent_run is not None:
                    ref = continue_dataset(name, parent_run, self.cache, steps=additional_steps,
                                           preview_every=preview_every, preview_prompt=preview_prompt,
                                           encoded_cache=encoded_cache, gradient_accumulation=gradient_accumulation,
                                           lr_schedule=lr_schedule, warmup_steps=warmup_steps, min_lr_ratio=min_lr_ratio,
                                           **kwargs)
                elif resume_run is not None:
                    ref = resume_dataset(name, resume_run, self.cache, **kwargs)
                else:
                    ref = train_dataset(name, options, self.cache, preview_every=preview_every,
                                        preview_prompt=preview_prompt, encoded_cache=encoded_cache, **kwargs)
                self.events.put(("success", ref))
            except DownloadCancelled as exc:
                self.events.put(("cancelled", str(exc)))
            except Exception as exc:
                self.events.put(("error", f"{type(exc).__name__}: {exc}"))
        import gc
        gc.collect()  # Release discarded Tk widgets on the UI thread.
        self.worker = threading.Thread(target=work, name="rastermoves-training", daemon=False)
        self.worker.start()
        self.window.after(50, self.poll)

    def poll(self):
        try:
            for _ in range(100):
                event = self.events.get_nowait()
                if event[0] == "progress":
                    _, pct, text = event
                    if pct is None:
                        if str(self.progress["mode"]) != "indeterminate":
                            self.progress.configure(mode="indeterminate")
                            self.progress.start(15)
                    else:
                        self.progress.stop()
                        self.progress.configure(mode="determinate", value=pct)
                    self.status.set(text)
                    self.log.configure(state="normal")
                    self.log.insert(tk.END, text + "\n")
                    self.log.see(tk.END)
                    self.log.configure(state="disabled")
                else:
                    self.pending = event
        except queue.Empty:
            pass
        if self.worker.is_alive() or not self.events.empty():
            self.window.after(50, self.poll)
            return
        self.busy = False
        self.progress.stop()
        kind, value = self.pending or ("error", "Training ended without publishing an adapter.")
        self.close_button.configure(text="Close", state="normal")
        self.back_button.configure(state="normal")
        self.next_button.configure(state="normal", text="Back to datasets")
        self.page = "result"
        self.status.set(value)
        if kind == "success":
            self.progress.configure(mode="determinate", value=100)
            if self.on_success:
                callback = self.on_success
                self.window.destroy()
                callback(value)
        else:
            self.progress.configure(mode="determinate", value=0)
            if kind == "error":
                messagebox.showerror("Training failed", value, parent=self.window)

    def close(self):
        if self.busy:
            self.stop.set()
            self.close_button.configure(state="disabled")
            self.status.set("Cancellation requested. Waiting for the current operation to finish safely.")
            return
        try:
            self.save_current()
        except (OSError, ValueError, UpscaleError) as exc:
            messagebox.showerror("Training", str(exc), parent=self.window)
            return
        self.window.destroy()
        if self.on_close:
            self.on_close()
