"""Desktop conditioning selection over the shared diffusion input contract."""
from __future__ import annotations

import math
import tkinter as tk
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .conditioning import CONTROLNETS, REFERENCE_ADAPTERS, ControlNetSelection
from .errors import UpscaleError
from .flux import KLEIN_MODELS

IMAGE_TYPES = [("Images", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff")]
NATIVE_REFERENCE = "Klein references (no IP-Adapter)"


def conditioning_support(model, mode):
    """Return independent structural-guide and reference-image capabilities."""
    stable = model in {"sd15", "sdxl"} and mode in {"generate", "edit", "repaint"}
    return stable, stable or (model in KLEIN_MODELS and mode == "edit")


@dataclass(frozen=True)
class ControlImageEntry:
    selection: ControlNetSelection
    image: Path


@dataclass
class ConditioningState:
    controls: list[ControlImageEntry] = field(default_factory=list)
    references: list[Path] = field(default_factory=list)
    reference_adapter: str | None = None
    reference_scale: float = 0.6

    def copy(self):
        return ConditioningState(list(self.controls), list(self.references),
                                 self.reference_adapter, self.reference_scale)

    def summary(self):
        if not self.controls and not self.references:
            return "No structural guides or extra reference images selected."
        return (f"{len(self.controls)} ControlNet guide(s), {len(self.references)} extra reference image(s). "
                "These inputs use Diffusers; Auto selects it when needed.")

    def request(self, model, mode, backend):
        """Snapshot settings and path order on the Tk thread before starting work."""
        controls_supported, references_supported = conditioning_support(model, mode)
        if self.controls and not controls_supported:
            raise UpscaleError("The selected model does not support ControlNet. Remove the guides or select SD1.5/SDXL.")
        if self.references and not references_supported:
            raise UpscaleError("Extra references need SD1.5/SDXL with IP-Adapter, or Klein Edit. Remove them or change model.")
        if (self.controls or self.references) and backend == "sd.cpp":
            raise UpscaleError("ControlNet and extra reference images require Auto or Diffusers backend.")
        for entry in self.controls:
            entry.selection.validate(model)
        if self.references and model in {"sd15", "sdxl"}:
            spec = REFERENCE_ADAPTERS.get(self.reference_adapter)
            if spec is None or spec.family != model:
                raise UpscaleError("Choose an IP-Adapter matching the selected SD model for the reference images.")
        elif self.reference_adapter is not None:
            raise UpscaleError("An IP-Adapter requires SD1.5/SDXL reference images. Clear it in the reference settings.")
        if (type(self.reference_scale) not in {int, float} or not math.isfinite(self.reference_scale)
                or not 0 <= self.reference_scale <= 2):
            raise UpscaleError("Reference strength must be a finite number between 0 and 2.")
        if self.reference_adapter is None and self.reference_scale != 0.6:
            raise UpscaleError("Reference strength requires an IP-Adapter; use the default for native Klein references.")
        control_images = tuple(Path(entry.image).expanduser().resolve() for entry in self.controls)
        reference_images = tuple(Path(path).expanduser().resolve() for path in self.references)
        for path in (*control_images, *reference_images):
            if not path.is_file():
                raise UpscaleError(f"Choose an existing conditioning image: {path}")
        options = {"controlnets": tuple(entry.selection for entry in self.controls),
                   "reference_adapter": self.reference_adapter, "reference_scale": self.reference_scale}
        images = {"control_images": control_images, "reference_images": reference_images}
        return options, images


class ConditioningDialog:
    """A transactional editor; Cancel leaves the wizard's selections intact."""

    def __init__(self, root, state, *, model, mode, backend, on_apply):
        self.state = state.copy()
        self.model, self.mode, self.backend, self.on_apply = model, mode, backend, on_apply
        self.controls_supported, self.references_supported = conditioning_support(model, mode)
        self.window = tk.Toplevel(root)
        self.window.title("ControlNet and reference images")
        self.window.geometry("920x670")
        self.window.minsize(760, 620)
        self.window.transient(root)
        self.window.grab_set()
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        outer = ttk.Frame(self.window, padding=12)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text=f"{model} · {mode.title()}", font=("TkDefaultFont", 13, "bold")).pack(anchor="w")
        ttk.Label(outer, text="Structural guides follow the source crop and resize. Extra references keep their own "
                  "framing and order. All conditioning is processed locally through Diffusers.", wraplength=820).pack(anchor="w", pady=(4, 10))
        ttk.Label(outer, text="With SD conditioning on CUDA, Auto memory offload uses sequential CPU offload. "
                  "More guides and references still increase memory and processing time; 8 GB fit depends on the workload.",
                  wraplength=820).pack(anchor="w", pady=(0, 10))
        buttons = ttk.Frame(outer)
        buttons.pack(side="bottom", fill="x", pady=(10, 0))
        ttk.Button(buttons, text="Cancel", command=self.close).pack(side="right")
        ttk.Button(buttons, text="Apply", command=self.apply).pack(side="right", padx=8)
        notebook = ttk.Notebook(outer)
        notebook.pack(fill="both", expand=True)
        controls = ttk.Frame(notebook, padding=10)
        references = ttk.Frame(notebook, padding=10)
        notebook.add(controls, text="ControlNet guides")
        notebook.add(references, text="Reference images")
        self.build_controls(controls)
        self.build_references(references)
        self.refresh_controls()
        self.refresh_references()

    def build_controls(self, parent):
        explanation = ("Add one image for each ControlNet. Prepared maps use preprocessing 'none'. "
                       "Canny converts a photograph to edges; other maps must already contain the selected guide.")
        if not self.controls_supported:
            explanation = "This model does not support ControlNet. Existing guides can be removed here; choose SD1.5 or SDXL to add guides."
        ttk.Label(parent, text=explanation, wraplength=790).pack(anchor="w", pady=(0, 8))
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        columns = ("model", "image", "scale", "range", "preprocess")
        self.control_list = ttk.Treeview(frame, columns=columns, show="headings", selectmode="browse", height=5)
        for column, label, width in zip(columns, ("Model", "Image", "Strength", "Start–end", "Preprocess"), (170, 240, 70, 80, 90)):
            self.control_list.heading(column, text=label)
            self.control_list.column(column, width=width, minwidth=45, stretch=column == "image")
        scrollbar = ttk.Scrollbar(frame, command=self.control_list.yview)
        self.control_list.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.control_list.pack(side="left", fill="both", expand=True)
        self.control_list.bind("<<TreeviewSelect>>", self.select_control)
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=5)
        ttk.Button(row, text="Remove", command=self.remove_control).pack(side="left")
        ttk.Button(row, text="Move up", command=lambda: self.move_control(-1)).pack(side="left", padx=4)
        ttk.Button(row, text="Move down", command=lambda: self.move_control(1)).pack(side="left")
        form = ttk.LabelFrame(parent, text="Add or update selected guide", padding=8)
        form.pack(fill="x", pady=4)
        form.columnconfigure(1, weight=1)
        models = tuple(key for key, spec in CONTROLNETS.items() if spec.family == self.model)
        self.control_model = tk.StringVar(self.window, models[0] if models else "")
        self.control_image = tk.StringVar(self.window)
        self.control_scale = tk.StringVar(self.window, "1")
        self.control_start = tk.StringVar(self.window, "0")
        self.control_end = tk.StringVar(self.window, "1")
        self.control_preprocessor = tk.StringVar(self.window, "none")
        self.canny_low = tk.StringVar(self.window, "100")
        self.canny_high = tk.StringVar(self.window, "200")
        state = "readonly" if self.controls_supported else "disabled"
        ttk.Label(form, text="Model").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Combobox(form, values=models, textvariable=self.control_model, state=state).grid(row=0, column=1, columnspan=2, sticky="ew")
        ttk.Label(form, text="Guide image").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Entry(form, textvariable=self.control_image).grid(row=1, column=1, sticky="ew")
        ttk.Button(form, text="Browse…", command=self.browse_control,
                   state="normal" if self.controls_supported else "disabled").grid(row=1, column=2, padx=(4, 0))
        settings = ttk.Frame(form)
        settings.grid(row=2, column=0, columnspan=3, sticky="ew", pady=5)
        for column, (label, variable, choices) in enumerate((
                ("Strength", self.control_scale, None), ("Start", self.control_start, None),
                ("End", self.control_end, None), ("Preprocess", self.control_preprocessor, ("none", "canny")),
                ("Canny low", self.canny_low, None), ("Canny high", self.canny_high, None))):
            settings.columnconfigure(column, weight=1)
            ttk.Label(settings, text=label).grid(row=0, column=column, sticky="w")
            widget = (ttk.Combobox(settings, textvariable=variable, values=choices, state=state, width=10)
                      if choices else ttk.Entry(settings, textvariable=variable, width=8,
                                               state="normal" if self.controls_supported else "disabled"))
            widget.grid(row=1, column=column, sticky="ew", padx=(0, 6))
        actions = ttk.Frame(form)
        actions.grid(row=3, column=0, columnspan=3, sticky="w", pady=(4, 0))
        state = "normal" if self.controls_supported else "disabled"
        ttk.Button(actions, text="Add guide", command=lambda: self.save_control(False), state=state).pack(side="left")
        ttk.Button(actions, text="Update selected", command=lambda: self.save_control(True), state=state).pack(side="left", padx=6)

    def build_references(self, parent):
        stable = self.model in {"sd15", "sdxl"}
        text = ("SD references use an image adapter. Plus Face is intended for face references; it does not guarantee identity. "
                "You can combine references, ControlNet guides and compatible LoRAs." if stable else
                "Klein Edit receives the source image first, followed by these independent references in the displayed order.")
        if not self.references_supported:
            text = "This model does not accept extra reference images. Remove existing references or choose SD1.5/SDXL or Klein Edit."
        ttk.Label(parent, text=text, wraplength=790).pack(anchor="w", pady=(0, 8))
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        self.reference_list = tk.Listbox(frame, height=8, selectmode="browse", exportselection=False)
        bar = ttk.Scrollbar(frame, command=self.reference_list.yview)
        self.reference_list.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.reference_list.pack(side="left", fill="both", expand=True)
        actions = ttk.Frame(parent)
        actions.pack(fill="x", pady=8)
        ttk.Button(actions, text="Add images…", command=self.add_references,
                   state="normal" if self.references_supported else "disabled").pack(side="left")
        ttk.Button(actions, text="Remove", command=self.remove_reference).pack(side="left", padx=5)
        ttk.Button(actions, text="Move up", command=lambda: self.move_reference(-1)).pack(side="left")
        ttk.Button(actions, text="Move down", command=lambda: self.move_reference(1)).pack(side="left", padx=5)
        choices = tuple(key for key, spec in REFERENCE_ADAPTERS.items() if spec.family == self.model) if stable else (NATIVE_REFERENCE,)
        default = self.state.reference_adapter or (f"{self.model}-plus-face" if stable else NATIVE_REFERENCE)
        self.reference_adapter = tk.StringVar(self.window, default)
        self.reference_scale = tk.StringVar(self.window, str(self.state.reference_scale))
        form = ttk.Frame(parent)
        form.pack(fill="x", pady=6)
        ttk.Label(form, text="Reference method").grid(row=0, column=0, sticky="w", padx=(0, 8))
        ttk.Combobox(form, textvariable=self.reference_adapter, values=choices, width=38,
                     state="readonly" if self.references_supported else "disabled").grid(row=0, column=1, sticky="ew")
        ttk.Label(form, text="IP-Adapter strength (0–2)").grid(row=1, column=0, sticky="w", pady=8, padx=(0, 8))
        ttk.Entry(form, textvariable=self.reference_scale,
                  state="normal" if stable else "disabled").grid(row=1, column=1, sticky="ew")
        form.columnconfigure(1, weight=1)

    def refresh_controls(self, selected=None):
        self.control_list.delete(*self.control_list.get_children())
        for index, entry in enumerate(self.state.controls):
            choice = entry.selection
            self.control_list.insert("", "end", iid=str(index), values=(choice.model, str(entry.image),
                f"{choice.scale:g}", f"{choice.start:g}–{choice.end:g}", choice.preprocessor))
        if selected is not None:
            self.control_list.selection_set(str(selected))
            self.control_list.see(str(selected))

    def select_control(self, _event=None):
        selection = self.control_list.selection()
        if not selection:
            return
        entry = self.state.controls[int(selection[0])]
        self.control_model.set(entry.selection.model)
        self.control_image.set(str(entry.image))
        for variable, name in ((self.control_scale, "scale"), (self.control_start, "start"),
                               (self.control_end, "end"), (self.control_preprocessor, "preprocessor"),
                               (self.canny_low, "canny_low"), (self.canny_high, "canny_high")):
            variable.set(str(getattr(entry.selection, name)))

    def browse_control(self):
        path = filedialog.askopenfilename(parent=self.window, filetypes=IMAGE_TYPES)
        if path:
            self.control_image.set(path)

    def save_control(self, update):
        try:
            selection = self.control_list.selection()
            if update and not selection:
                raise UpscaleError("Select a guide to update.")
            choice = ControlNetSelection(model=self.control_model.get(), scale=float(self.control_scale.get()),
                start=float(self.control_start.get()), end=float(self.control_end.get()),
                preprocessor=self.control_preprocessor.get(), canny_low=int(self.canny_low.get()),
                canny_high=int(self.canny_high.get())).validate(self.model)
            path = Path(self.control_image.get()).expanduser().resolve()
            if not path.is_file():
                raise UpscaleError("Choose an existing guide image.")
            entry = ControlImageEntry(choice, path)
            index = int(selection[0]) if update else len(self.state.controls)
            if update:
                self.state.controls[index] = entry
            else:
                self.state.controls.append(entry)
            self.refresh_controls(index)
        except (OSError, ValueError, UpscaleError) as exc:
            messagebox.showerror("ControlNet guide", str(exc), parent=self.window)

    def remove_control(self):
        selection = self.control_list.selection()
        if selection:
            del self.state.controls[int(selection[0])]
            self.refresh_controls()

    def move_control(self, offset):
        selection = self.control_list.selection()
        if selection:
            index = int(selection[0])
            target = index + offset
            if 0 <= target < len(self.state.controls):
                self.state.controls[index], self.state.controls[target] = self.state.controls[target], self.state.controls[index]
                self.refresh_controls(target)

    def refresh_references(self, selected=None):
        self.reference_list.delete(0, "end")
        for path in self.state.references:
            self.reference_list.insert("end", str(path))
        if selected is not None:
            self.reference_list.selection_set(selected)
            self.reference_list.see(selected)

    def add_references(self):
        paths = filedialog.askopenfilenames(parent=self.window, filetypes=IMAGE_TYPES)
        self.state.references.extend(Path(path).expanduser().resolve() for path in paths)
        self.refresh_references()

    def remove_reference(self):
        selection = self.reference_list.curselection()
        if selection:
            del self.state.references[selection[0]]
            self.refresh_references()

    def move_reference(self, offset):
        selection = self.reference_list.curselection()
        if selection:
            index, target = selection[0], selection[0] + offset
            if 0 <= target < len(self.state.references):
                self.state.references[index], self.state.references[target] = self.state.references[target], self.state.references[index]
                self.refresh_references(target)

    def apply(self):
        try:
            adapter = self.reference_adapter.get()
            self.state.reference_adapter = adapter if self.state.references and adapter != NATIVE_REFERENCE else None
            self.state.reference_scale = float(self.reference_scale.get()) if self.state.reference_adapter else 0.6
            self.state.request(self.model, self.mode, self.backend)
            self.on_apply(self.state)
            self.close()
        except (OSError, ValueError, UpscaleError) as exc:
            messagebox.showerror("Conditioning inputs", str(exc), parent=self.window)

    def close(self):
        self.window.grab_release()
        self.window.destroy()
