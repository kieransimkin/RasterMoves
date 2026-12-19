"""Tk workflow chooser and diffusion wizard. Existing upscaling UI is reused."""
from __future__ import annotations

from pathlib import Path
import gc
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from PIL import Image, ImageOps, ImageTk

from . import __version__
from .diffusion import (CLASSES, WORKFLOWS, DiffusionOptions, MODELS, run_diffusion, _check_size,
                        validate_conditioning_inputs)
from .native_catalog import NATIVE, NATIVE_ONLY, model_description
from .lightning import LIGHTNING_MODELS
from .special_diffusion import SPECIAL
from .native_backend import find_executable
from .checkpoints import discover_checkpoints, resolve_checkpoint
from .conditioning_ui import ConditioningDialog, ConditioningState, conditioning_support
from .errors import UpscaleError, DownloadCancelled
from .flux import FLUX_MODELS, KLEIN_MODELS, REFERENCE_MODELS, FIXED_GUIDANCE_MODELS, NO_NEGATIVE_PROMPT, flux_spec
from .lora_ui import LoraPages
from .mask_editor import MaskPages
from .paths import cache_dir, project_root
from .pipeline import _prepare
from .resolution import check_source_size
from .restoration import RESTORATION, SUPIR_PROMPT, RestorationOptions, run_restoration


class WorkflowWizard:
    """First question is always the workflow, even with a supplied input path."""
    def __init__(self, root, *, project_dir=None, input_path=None, require_project=False):
        self.root = root
        self.project_dir = Path(project_dir).resolve() if project_dir else None
        self.input_path = Path(input_path) if input_path else None
        self.require_project = require_project
        self.active = None
        root.title(f"RasterMoves {__version__}")
        root.geometry("1100x800")
        root.minsize(850, 650)
        self.show_home()

    def _choice(self, title, choices, back=None):
        if getattr(self, "frame", None) is not None:
            self.frame.destroy()
        self.frame = ttk.Frame(self.root, padding=40)
        self.frame.pack(fill="both", expand=True)
        ttk.Label(self.frame, text="RasterMoves", font=("TkDefaultFont", 24, "bold")).pack(anchor="w", pady=(0, 28))
        ttk.Label(self.frame, text=title, font=("TkDefaultFont", 17, "bold"), wraplength=780).pack(anchor="w", pady=(0, 20))
        for label, explanation, command in choices:
            ttk.Button(self.frame, text=label, command=command).pack(fill="x", pady=(10, 4), ipady=10)
            ttk.Label(self.frame, text=explanation, wraplength=780).pack(anchor="w", pady=(0, 12))
        if back:
            ttk.Button(self.frame, text="Back", command=back).pack(anchor="w", pady=20)

    def show_home(self, project_dir=None, input_path=None):
        if project_dir is not None:
            self.project_dir = Path(project_dir)
        if input_path is not None:
            self.input_path = Path(input_path)
        self.active = None
        self.root.protocol("WM_DELETE_WINDOW", self.root.destroy)
        self._choice("Improve existing image or generate a new one", [
            ("Improve existing image", "Upscale, restore, edit the full image, or repaint selected areas.", self.show_improve),
            ("Generate a new one", "Create an original image from a text prompt.", lambda: self.open_mode("generate")),
            ("Generate video", "Create short videos from a text prompt.", lambda: self.open_mode("generate-video")),
            ("Animate an image", "Use a still image as the starting point for a short video.", lambda: self.open_mode("image-to-video")),
            ("Training", "Create captioned datasets and train model-specific LoRAs.", lambda: self.open_mode("training")),
        ])

    def show_improve(self):
        self._choice("How would you like to improve the image?", [
            ("Upscale", "Enlarge or enhance an image or video using the existing model catalogue.", lambda: self.open_mode("upscale")),
            ("Restore / generative upscale", "Recover photographic detail with SeedVR2 or SUPIR; compare original and restored images.", lambda: self.open_mode("restore")),
            ("Edit", "Run the entire image through a diffusion image-to-image model.", lambda: self.open_mode("edit")),
            ("Repaint", "Mark an area to replace with a dedicated diffusion inpainting model.", lambda: self.open_mode("repaint")),
        ], back=self.show_home)

    def open_mode(self, mode):
        try:
            if self.project_dir is None:
                if self.require_project:
                    from .desktop import select_project
                    selected = select_project(self.root)
                    if selected is None:
                        return
                    self.project_dir = Path(selected)
                else:
                    self.project_dir = Path(project_root())
            # Resolve and validate the project before replacing the chooser.
            cache = cache_dir(self.project_dir / "models")
            if mode in {"generate-video", "image-to-video"}:
                from .video_generation_ui import VideoGenerationDialog
                VideoGenerationDialog(self.root, cache, input_path=self.input_path, image_route=mode == "image-to-video")
                return
            if mode == "training":
                from .training_ui import TrainingDialog
                TrainingDialog(self.root, cache)
                return
            self.frame.destroy()
            self.frame = None
            if mode == "upscale":
                from .gui import RasterMovesGUI
                self.active = RasterMovesGUI(self.root, project_dir=self.project_dir,
                                             input_path=self.input_path, wizard_home=self.show_home)
            else:
                self.active = DiffusionWizard(self.root, mode, project_dir=self.project_dir,
                                              input_path=self.input_path, home=self.show_home)
        except (OSError, ValueError, UpscaleError) as exc:
            messagebox.showerror("RasterMoves", str(exc), parent=self.root)
            # Any partially constructed widgets should not remain visible.
            if self.frame is None:
                for child in self.root.winfo_children():
                    child.destroy()
                self.show_home()


class DiffusionWizard(LoraPages, MaskPages):
    def __init__(self, root, mode, *, project_dir, input_path=None, home):
        self.root, self.mode, self.project, self.home = root, mode, Path(project_dir), home
        self.cache = cache_dir(self.project / "models")
        import os
        for name, relative in {"HF_HOME": "huggingface", "TORCH_HOME": "torch",
                               "CUDA_CACHE_PATH": "cuda", "TRITON_CACHE_DIR": "triton",
                               "TORCHINDUCTOR_CACHE_DIR": "torchinductor"}.items():
            os.environ[name] = str(self.cache / relative)
        self.source = None
        self.source_image = None
        self.mask = None
        self.output = None
        self.model = tk.StringVar(root, "seedvr2-3b-int8" if mode == "restore" else "sd15")
        self._model_family = self.model.get()
        self.restore_factor = tk.StringVar(root, "2")
        self.accept_supir_terms = tk.BooleanVar(root, False)
        self.restore_prompt = SUPIR_PROMPT
        self.restore_negative = tk.StringVar(root)
        self.restore_steps = tk.StringVar(root, "50")
        self.restore_guidance = tk.StringVar(root, "4.0")
        self.local_models = {}
        self.init_loras()
        self.conditioning = ConditioningState()
        self.prompt = ""
        self.negative = tk.StringVar(root)
        self.width = tk.StringVar(root, "512")
        self.height = tk.StringVar(root, "512")
        self.strength = tk.StringVar(root, "0.85" if mode == "repaint" else "0.65")
        self.steps = tk.StringVar(root, "30")
        self.guidance = tk.StringVar(root, "7.5")
        self.seed = tk.StringVar(root, "0")
        self.device = tk.StringVar(root, "auto")
        self.precision = tk.StringVar(root, "auto")
        self.offload = tk.StringVar(root, "auto")
        self.backend = tk.StringVar(root, "auto")
        self.vram_gb = tk.StringVar(root, "0")
        self.working_edge = tk.StringVar(root, "0")
        self.offline = tk.BooleanVar(root, False)
        self.strict = tk.BooleanVar(root, False)
        self.output_parent = tk.StringVar(root)
        self.brush = tk.IntVar(root, 40)
        self.eraser = tk.BooleanVar(root, False)
        self.status = tk.StringVar(root)
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.worker = None
        self.busy = self.closing = False
        self.timer = None
        self.photo = None
        self.init_mask_editor()
        self.pages = ((["source"] if mode != "generate" else []) + (["mask"] if mode == "repaint" else [])
                      + ["model", "loras", "lora_weights", "prompt", "result"])
        if mode == "restore":
            self.pages = ["source", "model", "prompt", "result"]
        self.index = 0
        self.frame = ttk.Frame(root, padding=18)
        self.frame.pack(fill="both", expand=True)
        self.heading = ttk.Label(self.frame, font=("TkDefaultFont", 18, "bold"))
        self.heading.pack(anchor="w", pady=(0, 6))
        ttk.Label(self.frame, text=f"Models: {self.cache}", wraplength=1000).pack(anchor="w", pady=(0, 8))
        self.nav = ttk.Frame(self.frame)
        self.nav.pack(side="bottom", fill="x", pady=(10, 0))
        self.home_button = ttk.Button(self.nav, text="New workflow", command=self.go_home)
        self.home_button.pack(side="left")
        self.back_button = ttk.Button(self.nav, text="Back", command=self.back)
        self.back_button.pack(side="left", padx=8)
        self.next_button = ttk.Button(self.nav, text="Next", command=self.next)
        self.next_button.pack(side="right")
        self.cancel_button = ttk.Button(self.nav, text="Cancel run", command=self.cancel, state="disabled")
        self.cancel_button.pack(side="right", padx=8)
        ttk.Label(self.frame, textvariable=self.status, wraplength=1000).pack(side="bottom", anchor="w")
        self.body = None
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        if mode != "generate" and input_path:
            try:
                self.set_source(input_path)
            except (OSError, ValueError, UpscaleError):
                # The user may have launched with a video. They can browse for an image.
                pass
        self.show_page()

    @property
    def page(self):
        return self.pages[self.index]

    def show_page(self):
        if self.body is not None:
            self.body.destroy()
        self.body = ttk.Frame(self.frame)
        self.body.pack(fill="both", expand=True)
        titles = {"source": "Choose the source image", "mask": "Select the area to replace",
                  "model": {"edit": "Choose an image-to-image model", "repaint": "Choose an inpainting model",
                            "restore": "Choose a restoration model"}.get(
                      self.mode, "Choose a diffusion model"),
                  "loras": "Choose optional LoRA adapters",
                  "lora_weights": "Set LoRA weights", "prompt": "Restoration settings" if self.mode == "restore" else "Describe the image and settings",
                  "result": "Result"}
        self.heading.configure(text=f"{self.mode.title()} — {self.index + 1}/{len(self.pages)} — {titles[self.page]}")
        self.status.set("")
        self.back_button.configure(state="normal" if self.index else "disabled")
        self.next_button.configure(text=("Go!" if self.page == "prompt" else
                                         "Run again" if self.page == "result" else "Next"), state="normal")
        getattr(self, "page_" + self.page)()

    def page_source(self):
        if self.mode == "edit":
            ttk.Label(self.body, text="Choose the image to edit. The entire image is used as conditioning, "
                                     "without a repaint mask or an upscale pass.", wraplength=760).pack(anchor="w", pady=(0, 5))
        if self.mode == "repaint":
            ttk.Label(self.body, text="Choose a source image. On the next page, mark the areas you want replaced; "
                                     "everything outside the mask will be preserved.", wraplength=760).pack(anchor="w", pady=(0, 5))
        ttk.Button(self.body, text="Browse for image…", command=self.browse_source).pack(anchor="w", pady=5)
        self.source_label = ttk.Label(self.body, text=self.source_description(), wraplength=760)
        self.source_label.pack(anchor="w")
        self.source_preview = ttk.Label(self.body, anchor="center")
        self.source_preview.pack(fill="both", expand=True, pady=8)
        self.preview_source()

    def source_description(self):
        if self.source_image is None:
            return "No image selected"
        return f"{self.source} · {self.source_image.width} × {self.source_image.height} pixels"

    def set_source(self, path):
        path = Path(path).expanduser().resolve()
        # Generative restoration has its own stricter whole-frame contract.
        check = _check_size if self.mode == "restore" else check_source_size
        with Image.open(path) as opened:
            check(*opened.size)
            color, _, _ = _prepare(opened)
        check(*color.size)
        self.source, self.source_image = path, color
        self.mask = Image.new("L", color.size) if self.mode == "repaint" else None
        self.reset_mask_editor()
        self.output = None

    def browse_source(self):
        name = filedialog.askopenfilename(parent=self.root, filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff")])
        if name:
            try:
                self.set_source(name)
                self.source_label.configure(text=self.source_description())
                self.preview_source()
            except (OSError, ValueError, UpscaleError) as exc:
                messagebox.showerror("RasterMoves", str(exc), parent=self.root)

    def preview_source(self):
        if self.source_image:
            preview = ImageOps.contain(self.source_image, (880, 480))
            self.photo = ImageTk.PhotoImage(preview, master=self.root)
            self.source_preview.configure(image=self.photo)

    def page_model(self):
        if self.mode == "restore":
            self.page_restore_model()
            return
        message = ("Choose an img2img-capable base model or a compatible local checkpoint. "
                   "Dedicated inpainting checkpoints are available only in Repaint."
                   if self.mode == "edit" else "Choose a built-in model or start from a local checkpoint.")
        if self.mode == "repaint":
            message = ("Choose a dedicated nine-channel SD1.5 or SDXL inpainting model, or a compatible local "
                       "inpainting checkpoint. Ordinary text-to-image checkpoints are excluded.")
        ttk.Label(self.body, text=message, wraplength=760).pack(anchor="w", pady=(0, 8))
        if self.mode in {"edit", "repaint"}:
            ttk.Label(self.body, text=self.source_description(), wraplength=760).pack(anchor="w", pady=(0, 5))
        if self.mode == "repaint":
            ttk.Label(self.body, text=self.mask_description()).pack(anchor="w", pady=(0, 5))
        self.model_selector = ttk.Combobox(self.body, textvariable=self.model, state="readonly", width=75)
        self.model_selector.pack(fill="x", pady=6)
        self.model_selector.bind("<<ComboboxSelected>>", lambda _e: self.model_changed())
        self.model_description = ttk.Label(self.body, wraplength=850, justify="left")
        self.model_description.pack(anchor="w", pady=6)
        ttk.Label(self.body, text=f"Local checkpoint folder: {self.cache / 'checkpoints'}",
                  wraplength=850).pack(anchor="w", pady=(10, 3))
        ttk.Button(self.body, text="Refresh local checkpoints", command=self.refresh_checkpoints).pack(anchor="w")
        self.checkpoint_status = ttk.Label(self.body, wraplength=850, justify="left")
        self.checkpoint_status.pack(anchor="w", pady=6)
        self.refresh_checkpoints()

    def refresh_checkpoints(self):
        try:
            found, skipped = discover_checkpoints(self.cache, mode=self.mode)
        except (OSError, UpscaleError) as exc:
            found, skipped = [], [("Local checkpoint scan", str(exc))]
        builtins = tuple(model for model in MODELS if (model, self.mode) in WORKFLOWS)
        self.local_models = {"local:" + info.name: info for info in found
                             if (info.family, self.mode) in WORKFLOWS}
        values = (*builtins, *self.local_models)
        self.model_selector.configure(values=values)
        # A removed checkpoint must not silently turn into a base-model download.
        if self.model.get() not in values:
            self.model.set("")
        self.describe_model()
        text = f"{len(found)} compatible local checkpoint(s). Drop complete .safetensors files into the folder, then refresh."
        text += " Built-in recipes also reuse named GGUF/components from this folder; see the selected model description."
        if skipped:
            text += f"\n{len(skipped)} incompatible/unreadable checkpoint(s): " + "; ".join(
                f"{name}: {reason}" for name, reason in skipped[:3])
            if len(skipped) > 3:
                text += f"; and {len(skipped) - 3} more"
        self.checkpoint_status.configure(text=text)

    def describe_model(self):
        selected = self.model.get()
        info = self.local_models.get(selected)
        family = info.family if info else selected
        if (family, self.mode) not in WORKFLOWS:
            self.model_description.configure(text="Select a compatible model to continue.")
            return
        title = (flux_spec(family).label + " — native ~1 megapixel." if family in FLUX_MODELS else
                 "Stable Diffusion 1.5 — native 512 px." if family == "sd15" else "Stable Diffusion XL — native 1024 px.")
        if family in LIGHTNING_MODELS:
            text = f"SDXL Lightning — {LIGHTNING_MODELS[family]} fixed Euler steps, guidance 0. Pinned Diffusers UNet; exact-model dataset LoRAs and training-aware weight streaming supported."
        elif family in NATIVE_ONLY:
            text = model_description(family)
        elif family in SPECIAL:
            text = SPECIAL[family].describe() + "\nOfficial Diffusers pipeline; native route is not qualified."
            from .special_training import supports_training
            if supports_training(family, self.mode):
                text += "\nCaptioned dataset LoRAs supported on this exact Diffusers recipe; Training supports streaming eligible frozen projections; remaining weights and activations must fit on CUDA."
        elif family in FLUX_MODELS:
            spec = flux_spec(family)
            size = f"{spec.gguf_size / 1e9:.2f} GB " if spec.gguf_size else ""
            auxiliary = "Qwen3/VAE" if family in KLEIN_MODELS else "CLIP/T5/VAE"
            text = (title + "\n" + model_description(family) + "\nDiffusers: NVIDIA CUDA required, BF16 and layer-group CPU offload. "
                    f"The {size}quantized transformer is reused or downloaded ({spec.gguf_filename}), along with "
                    f"separate {auxiliary} components. Default: {spec.steps} steps. Captioned dataset LoRAs use Diffusers CUDA; masked Repaint and arbitrary external LoRAs are unsupported.")
        elif info:
            text = f"Local checkpoint: {info.name}\n{title}\n" + model_description(family)
        else:
            text = title + "\n" + model_description(family)
        if family in NATIVE and self.mode in NATIVE[family].modes:
            try:
                installed = find_executable(self.cache) is not None
                text += "\nBackend: stable-diffusion.cpp preferred (installed)." if installed else "\nBackend: install sd-cli for native acceleration; see docs/NATIVE_DIFFUSION.md."
            except UpscaleError as exc:
                text += f"\nNative setup: {exc}"
            if family in NATIVE_ONLY:
                text += " This recipe requires sd-cli."
            else:
                text += " Auto retains Diffusers when the native executable or requested features are unavailable."
            if family not in FLUX_MODELS:
                text += " Components: " + ", ".join(a.local_name for a in NATIVE[family].assets if not a.edit_only or self.mode == "edit")
        elif family not in SPECIAL:
            text += "\nBackend: Diffusers for this workflow."
        if self.mode == "edit":
            text += (f"\nImage-to-image pipeline: {WORKFLOWS[family, self.mode]}. "
                     "Output retains the oriented source dimensions and alpha channel.")
        elif self.mode == "repaint":
            text += (f"\nInpainting pipeline: {WORKFLOWS[family, self.mode]}. "
                     "Only selected pixels are replaced; dimensions and alpha are preserved.")
        self.model_description.configure(text=text)

    def selected_model(self):
        """Revalidate the selection before advancing or starting any inference."""
        if self.mode == "restore":
            if self.model.get() not in RESTORATION:
                raise UpscaleError("Choose a restoration model.")
            return self.model.get(), None
        selected = self.model.get()
        checkpoint = None
        if selected.startswith("local:"):
            checkpoint = resolve_checkpoint(selected[len("local:"):], self.cache, mode=self.mode)
        family = checkpoint.family if checkpoint else selected
        if (family, self.mode) not in WORKFLOWS:
            raise UpscaleError(f"Choose a compatible diffusion model for {self.mode}.")
        return family, checkpoint

    def model_changed(self):
        selected = self.model.get()
        info = self.local_models.get(selected)
        family = info.family if info else selected
        default = str(NATIVE[family].resolution) if family in NATIVE_ONLY else "512" if family == "sd15" else "1024"
        self.width.set(default)
        self.height.set(default)
        if family != self._model_family:
            if family in MODELS:
                defaults = DiffusionOptions(mode=self.mode, model=family)
                self.guidance.set(str(defaults.guidance))
                self.steps.set(str(defaults.steps))
                self.device.set("cuda" if family in FLUX_MODELS else "auto")
                self.precision.set("auto")
                self.offload.set("auto")
                self.backend.set("auto")
                self.vram_gb.set("0")
            self._model_family = family
        self.describe_model()

    def page_prompt(self):
        if self.mode == "restore":
            self.page_restore_settings()
            return
        # Multiple LoRAs can make this page taller than the minimum window size.
        # Keep all prompt, inference and output settings reachable by scrolling.
        canvas = tk.Canvas(self.body, highlightthickness=0,
                           background=ttk.Style(self.root).lookup("TFrame", "background"))
        bar = ttk.Scrollbar(self.body, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        content = ttk.Frame(canvas, padding=(0, 0, 12, 4))
        window = canvas.create_window(0, 0, window=content, anchor="nw")
        content.bind("<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(window, width=event.width))
        self.prompt_canvas = canvas
        family = self.selected_model()[0]
        is_reference = family in REFERENCE_MODELS or (family in NATIVE_ONLY and NATIVE[family].reference)
        is_flux = family in FLUX_MODELS
        native_only = family in NATIVE_ONLY
        special = family in SPECIAL
        native = family in NATIVE and self.mode in NATIVE[family].modes
        recipe = NATIVE[family] if native_only else SPECIAL.get(family)
        no_negative = family in (*NO_NEGATIVE_PROMPT, *LIGHTNING_MODELS) or (recipe is not None and not recipe.negative)
        fixed_guidance = family in (*FIXED_GUIDANCE_MODELS, *LIGHTNING_MODELS) or (recipe is not None and recipe.fixed_guidance)
        if self.mode == "edit":
            ttk.Label(content, text=self.source_description(), wraplength=740).pack(anchor="w", pady=(0, 5))
            guidance = ("Describe the change as an instruction, e.g. 'Change the sky to sunset; keep the subject "
                        "and composition unchanged.' This model conditions on the reference image and runs all steps; "
                        "there is no denoise strength. Around 1 megapixel is recommended." if is_reference else
                        "Describe the desired edited image. Lower denoise strength retains more "
                        "of the source; higher strength allows larger changes.")
            ttk.Label(content, text=guidance, wraplength=740).pack(anchor="w", pady=(0, 8))
        if self.mode == "repaint":
            ttk.Label(content, text=self.source_description(), wraplength=740).pack(anchor="w", pady=(0, 5))
            ttk.Label(content, text=self.mask_description(), wraplength=740).pack(anchor="w", pady=(0, 5))
            ttk.Label(content, text="Describe what should replace the selected region. Lower denoise strength "
                                    "retains more of its original content; higher strength allows a larger change. "
                                    "Unselected pixels stay unchanged.", wraplength=740).pack(anchor="w", pady=(0, 8))
        ttk.Label(content, text="Editing instruction" if is_reference and self.mode == "edit" else "Prompt").pack(anchor="w")
        self.prompt_box = tk.Text(content, height=4, wrap="word")
        self.prompt_box.insert("1.0", self.prompt)
        self.prompt_box.pack(fill="x", pady=(3, 8))
        if is_flux:
            spec = flux_spec(family)
            hint = f"Default: {spec.steps} steps, guidance {spec.guidance:g}. Auto offload uses CUDA layer groups."
            if family not in NO_NEGATIVE_PROMPT:
                hint += " A nonempty negative prompt enables true CFG at scale 2.0, adding a second pass."
            else:
                hint += " This model does not accept negative prompt text in RasterMoves."
            ttk.Label(content, text=hint, wraplength=740).pack(anchor="w", pady=(0, 6))
        if not no_negative:
            ttk.Label(content, text="Negative prompt (optional)").pack(anchor="w")
            ttk.Entry(content, textvariable=self.negative).pack(fill="x", pady=(3, 8))
        self.page_prompt_loras(parent=content)
        conditioning = ttk.LabelFrame(content, text="Structural guides and extra references", padding=8)
        conditioning.pack(fill="x", pady=(0, 8))
        supported = any(conditioning_support(family, self.mode))
        retained = bool(self.conditioning.controls or self.conditioning.references)
        ttk.Button(conditioning, text="ControlNet and reference images…", command=self.edit_conditioning,
                   state="normal" if supported or retained else "disabled").pack(anchor="w")
        self.conditioning_summary = ttk.Label(conditioning, text=self.conditioning.summary(), wraplength=740)
        self.conditioning_summary.pack(anchor="w", pady=(4, 0))
        if not supported:
            ttk.Label(conditioning, text="Choose SD1.5/SDXL for ControlNet or IP-Adapter; Klein Edit supports extra references.",
                      wraplength=740).pack(anchor="w", pady=(4, 0))
        fields = ttk.Frame(content)
        fields.pack(fill="x")
        fields.columnconfigure(1, weight=1)
        fields.columnconfigure(3, weight=1)
        device_choices = (("auto", "cuda", "vulkan", "metal", "cpu") if native_only else
                          ("auto", "cuda", "vulkan", "metal", "cpu", "mps") if native else
                          ("auto", "cuda") if is_flux or family in LIGHTNING_MODELS else ("auto", "cuda", "mps", "cpu"))
        backend_choices = ("auto", "sd.cpp") if native_only else ("auto", "sd.cpp", "diffusers") if native else ("auto", "diffusers")
        precision_choices = ("auto",) if native_only else ("auto", "bf16", "fp32") if is_flux or special else ("auto", "fp16", "fp32")
        offload_choices = ("auto", "none") if native_only else ("auto", "group", "model", "none") if is_flux else ("auto", "none", "model", "sequential")
        ttk.Label(content, text="Auto prefers installed stable-diffusion.cpp when the selected model and settings support it. "
                  "Native auto-fit manages VRAM; 0 GiB uses available memory. Select Diffusers explicitly to override.",
                  wraplength=740).pack(anchor="w", pady=(0, 6))
        options = [("Steps", self.steps, None), ("Guidance", self.guidance, None), ("Seed", self.seed, None),
                   ("Backend", self.backend, backend_choices), ("Device", self.device, device_choices),
                   ("Precision", self.precision, precision_choices), ("Memory offload", self.offload, offload_choices)]
        options.append(("Working long edge (0=auto)", self.working_edge, None))
        default_edge = DiffusionOptions(mode=self.mode, model=family).effective_working_edge()
        ttk.Label(content, text=f"Auto inference long edge: {default_edge}px. Large outputs are resized back "
                  "with Lanczos (not a neural upscale). Repaint uses the selected region plus context "
                  "when the source is large, and keeps all unselected source pixels.",
                  wraplength=740).pack(anchor="w", pady=(2, 6))
        if native:
            options.append(("Native VRAM GiB (0=auto)", self.vram_gb, None))
        if fixed_guidance:
            options = [item for item in options if item[0] != "Guidance"]
        if family in LIGHTNING_MODELS:
            self.steps.set(str(LIGHTNING_MODELS[family]))
            options = [item for item in options if item[0] != "Steps"]
        if self.mode == "generate":
            options = [("Output width", self.width, None), ("Output height", self.height, None)] + options
        elif not is_reference:
            options.insert(0, ("Denoise strength", self.strength, None))
        for i, (label, var, choices) in enumerate(options):
            row, col = divmod(i, 2)
            col *= 2
            ttk.Label(fields, text=label).grid(row=row, column=col, sticky="w", padx=(0, 8), pady=3)
            widget = ttk.Combobox(fields, textvariable=var, values=choices, state="readonly") if choices else ttk.Entry(fields, textvariable=var)
            widget.grid(row=row, column=col+1, sticky="ew", padx=(0, 16), pady=3)
        ttk.Checkbutton(content, text="Offline: use cached weights only", variable=self.offline).pack(anchor="w", pady=(8, 0))
        ttk.Checkbutton(content, text="Require verifiable model checksums", variable=self.strict).pack(anchor="w")
        ttk.Label(content, text="Output parent folder (blank = project for generation; beside input otherwise)").pack(anchor="w", pady=(8, 0))
        row = ttk.Frame(content)
        row.pack(fill="x")
        ttk.Entry(row, textvariable=self.output_parent).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Folder…", command=self.choose_output).pack(side="right", padx=5)

    def page_restore_model(self):
        ttk.Label(self.body, text=self.source_description(), wraplength=760).pack(anchor="w", pady=5)
        ttk.Label(self.body, text="Choose a whole-frame generative restoration model. These may invent details; use ordinary Upscale for non-diffusion models.", wraplength=760).pack(anchor="w", pady=5)
        selector = ttk.Combobox(self.body, textvariable=self.model, values=tuple(RESTORATION), state="readonly")
        selector.pack(fill="x", pady=8)
        self.model_selector = selector
        self.model_description = ttk.Label(self.body, wraplength=760, justify="left")
        self.model_description.pack(anchor="w", pady=6)
        def describe(_event=None):
            spec = RESTORATION[self.model.get()]
            if self._model_family != self.model.get():
                self.device.set("auto")
                self.vram_gb.set("0")
                self._model_family = self.model.get()
            self.model_description.configure(text=spec.describe())
        selector.bind("<<ComboboxSelected>>", describe)
        describe()
        ttk.Label(self.body, text="SeedVR2: installed DGL-capable sd-cli, automatic verified model downloads. SUPIR: separately configured trusted local runtime; see docs/RESTORATION.md.", wraplength=760).pack(anchor="w", pady=5)

    def page_restore_settings(self):
        spec = RESTORATION[self.model.get()]
        is_supir = spec.backend == "supir"
        ttk.Label(self.body, text=spec.label, wraplength=760).pack(anchor="w", pady=5)
        ttk.Label(self.body, text=self.source_description(), wraplength=760).pack(anchor="w")
        ttk.Label(self.body, text="Whole-frame restoration: maximum 4 MP working image, 4096 px per axis. Smaller inputs and 1–2× are recommended for limited VRAM.", wraplength=760).pack(anchor="w", pady=5)
        fields = ttk.Frame(self.body)
        fields.pack(fill="x", pady=5)
        fields.columnconfigure(1, weight=1)
        fields.columnconfigure(3, weight=1)
        values = [("Scale", self.restore_factor, ("1", "2", "3", "4")), ("Seed", self.seed, None),
                  ("Device", self.device, ("auto", "cuda") if is_supir else ("auto", "cuda", "vulkan", "metal", "cpu"))]
        if is_supir:
            values += [("EDM steps", self.restore_steps, None), ("Guidance", self.restore_guidance, None)]
        else:
            values += [("VRAM GiB (0=auto)", self.vram_gb, None)]
        for i, (label, variable, choices) in enumerate(values):
            row, col = divmod(i, 2)
            col *= 2
            ttk.Label(fields, text=label).grid(row=row, column=col, sticky="w", padx=(0, 8), pady=3)
            widget = ttk.Combobox(fields, textvariable=variable, values=choices, state="readonly") if choices else ttk.Entry(fields, textvariable=variable)
            widget.grid(row=row, column=col+1, sticky="ew", padx=(0, 12), pady=3)
        if is_supir:
            ttk.Label(self.body, text="Restoration prompt (SUPIR only)").pack(anchor="w")
            self.prompt_box = tk.Text(self.body, height=3, wrap="word")
            self.prompt_box.insert("1.0", self.restore_prompt)
            self.prompt_box.pack(fill="x", pady=4)
            ttk.Label(self.body, text="Negative prompt (optional)").pack(anchor="w")
            ttk.Entry(self.body, textvariable=self.restore_negative).pack(fill="x", pady=4)
            ttk.Checkbutton(self.body, text="I confirm my SUPIR use complies with its non-commercial terms or I have permission", variable=self.accept_supir_terms).pack(anchor="w")
            ttk.Label(self.body, text="SUPIR runs local-only, without LLaVA; strict publisher verification is unavailable for manually configured weights.", wraplength=760).pack(anchor="w", pady=4)
        else:
            ttk.Label(self.body, text="SeedVR2 uses its fixed one-step sampler; no text prompt or LoRA applies.", wraplength=760).pack(anchor="w", pady=4)
            ttk.Checkbutton(self.body, text="Offline: use cached weights only", variable=self.offline).pack(anchor="w")
        ttk.Checkbutton(self.body, text="Require verifiable model checksums", variable=self.strict).pack(anchor="w")
        ttk.Label(self.body, text="Output parent folder (blank = beside input)").pack(anchor="w", pady=(8, 0))
        row = ttk.Frame(self.body)
        row.pack(fill="x")
        ttk.Entry(row, textvariable=self.output_parent).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Folder…", command=self.choose_output).pack(side="right", padx=5)

    def choose_output(self):
        path = filedialog.askdirectory(parent=self.root, initialdir=self.project)
        if path:
            self.output_parent.set(path)

    def edit_conditioning(self):
        if self.busy:
            return
        family, _ = self.selected_model()
        def accept(state):
            self.conditioning = state
            self.conditioning_summary.configure(text=state.summary())
        return ConditioningDialog(self.root, self.conditioning, model=family, mode=self.mode,
                                  backend=self.backend.get(), on_apply=accept)

    def save_prompt(self):
        if self.page == "prompt":
            if self.mode == "restore":
                if RESTORATION[self.model.get()].backend == "supir":
                    self.restore_prompt = self.prompt_box.get("1.0", "end-1c")
            else:
                self.prompt = self.prompt_box.get("1.0", "end-1c")

    def options(self):
        family, checkpoint = self.selected_model()
        if self.mode == "restore":
            is_supir = RESTORATION[family].backend == "supir"
            return RestorationOptions(model=family, factor=int(self.restore_factor.get()),
                device=self.device.get(), seed=int(self.seed.get()),
                vram_gb=0.0 if is_supir else float(self.vram_gb.get()),
                prompt=self.restore_prompt if is_supir else "",
                negative_prompt=self.restore_negative.get() if is_supir else "",
                steps=int(self.restore_steps.get()) if is_supir else 1,
                guidance=float(self.restore_guidance.get()) if is_supir else 1.0,
                accept_supir_terms=self.accept_supir_terms.get() if is_supir else False).validate()
        recipe = NATIVE[family] if family in NATIVE_ONLY else SPECIAL.get(family)
        no_negative = family in (*NO_NEGATIVE_PROMPT, *LIGHTNING_MODELS) or (recipe is not None and not recipe.negative)
        fixed = 0.0 if family in LIGHTNING_MODELS else flux_spec(family).guidance if family in FIXED_GUIDANCE_MODELS else recipe.guidance if recipe and recipe.fixed_guidance else None
        reference = family in REFERENCE_MODELS or (family in NATIVE_ONLY and NATIVE[family].reference)
        conditioning, _ = self.conditioning.request(family, self.mode, self.backend.get())
        return DiffusionOptions(mode=self.mode, model=family,
                                checkpoint=checkpoint.name if checkpoint else None, prompt=self.prompt,
                                loras=self.selected_loras(),
                                negative_prompt="" if no_negative else self.negative.get(),
                                steps=int(self.steps.get()),
                                guidance=fixed if fixed is not None else float(self.guidance.get()),
                                seed=int(self.seed.get()),
                                strength=None if reference else float(self.strength.get()),
                                device=self.device.get(),
                                precision=self.precision.get(), offload=self.offload.get(),
                                backend=self.backend.get(), vram_gb=float(self.vram_gb.get()),
                                working_edge=int(self.working_edge.get()),
                                width=int(self.width.get()) if self.mode == "generate" else None,
                                height=int(self.height.get()) if self.mode == "generate" else None,
                                **conditioning).validate()

    def page_result(self):
        result_parent = self.body
        wraplength = 850
        if self.mode in {"edit", "repaint", "restore"}:
            comparison = ttk.Frame(self.body)
            comparison.pack(fill="both", expand=True)
            comparison.columnconfigure(0, weight=1, uniform="comparison")
            comparison.columnconfigure(1, weight=1, uniform="comparison")
            comparison.rowconfigure(0, weight=1)
            original = ttk.LabelFrame(comparison, text="Original image", padding=6)
            original.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
            result_parent = ttk.LabelFrame(comparison, text={"edit": "Edited image", "repaint": "Repainted image", "restore": "Restored image"}[self.mode], padding=6)
            result_parent.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
            self.original_label = ttk.Label(original, anchor="center")
            self.original_label.pack(fill="both", expand=True)
            if self.source_image is not None:
                preview = ImageOps.contain(self.source_image, (360, 420))
                self.original_photo = ImageTk.PhotoImage(preview, master=self.root)
                self.original_label.configure(image=self.original_photo)
                ttk.Label(original, text=f"{self.source_image.width} × {self.source_image.height}").pack()
            wraplength = 330
        self.result_label = ttk.Label(result_parent, text="Ready to start inference", anchor="center",
                                      justify="center", wraplength=wraplength)
        self.result_label.pack(fill="both", expand=True)
        self.result_path = ttk.Label(self.body, wraplength=960)
        self.result_path.pack(anchor="w")
        self.progress = ttk.Progressbar(self.body, maximum=100)
        self.progress.pack(fill="x", pady=8)
        self.progress_detail = ttk.Label(self.body, text="", anchor="w")
        self.progress_detail.pack(fill="x")
        if self.output is not None and self.output.is_file():
            self.display_result(self.output)

    def display_result(self, path):
        with Image.open(path) as image:
            preview = ImageOps.contain(image, (360, 420) if self.mode in {"edit", "repaint", "restore"} else (920, 485))
            dimensions = f"{image.width} × {image.height}"
            self.photo = ImageTk.PhotoImage(preview, master=self.root)
        self.result_label.configure(image=self.photo, text="")
        detail = f"Saved {dimensions}: {path}"
        if self.mode == "repaint":
            detail += f"\nMask: {Path(path).parent / 'mask.png'}"
        self.result_path.configure(text=detail)

    def back(self):
        if self.busy or not self.index:
            return
        self.save_prompt()
        if self.page == "loras":
            self.save_lora_selection()
        self.index -= 1
        if self.page == "lora_weights" and not self.lora_selected:
            self.index -= 1
        self.show_page()

    def next(self):
        if self.busy:
            return
        try:
            if self.page == "source" and self.source is None:
                raise UpscaleError("Choose an image first.")
            if self.page == "mask" and (self.mask is None or not self.mask.getbbox()):
                raise UpscaleError("Select a nonempty area to repaint.")
            if self.page == "model":
                self.selected_model()
            if self.page == "loras":
                self.save_lora_selection()
                if not self.prepare_dataset_selection():
                    return
            if self.page == "lora_weights":
                self.selected_loras()  # validate before proceeding
            if self.page in {"prompt", "result"}:
                self.save_prompt()
                self.start_run()
            else:
                self.index += 1
                if self.page == "lora_weights" and not self.lora_selected:
                    self.index += 1
                self.show_page()
        except (OSError, ValueError, UpscaleError) as exc:
            messagebox.showerror("RasterMoves", str(exc), parent=self.root)

    def start_run(self):
        from .gui import unique_output_dir
        options = self.options()
        conditioning_images = ({} if self.mode == "restore" else
                               self.conditioning.request(options.model, self.mode, options.backend)[1])
        if self.mode != "restore":
            validate_conditioning_inputs(options, **conditioning_images)
        if self.mode != "generate" and (self.source is None or not self.source.is_file()):
            raise UpscaleError("Choose an existing input image before running.")
        if self.mode == "repaint" and (self.mask is None or self.source_image is None
                                       or self.mask.size != self.source_image.size or not self.mask.getbbox()):
            raise UpscaleError("Select a nonempty repaint mask matching the source image before running.")
        parent = (Path(self.output_parent.get()).expanduser().resolve() if self.output_parent.get().strip()
                  else self.source.parent if self.source else self.project)
        if not parent.is_dir():
            raise UpscaleError("Choose an existing output parent folder.")
        # Each attempt gets its own directory, even when the seed is unchanged.
        folder = unique_output_dir(self.source or (parent / "generated.png"), parent)
        folder.mkdir()
        mask_path = None
        if self.mode == "repaint":
            mask_path = folder / "mask.png"
            self.mask.save(mask_path)
        output = folder / "result.png"
        offline, strict, source = self.offline.get(), self.strict.get(), self.source
        self.index = len(self.pages) - 1
        self.output = None
        self.show_page()
        self.busy = True
        self.stop.clear()
        self.pending = None
        for button in (self.home_button, self.back_button, self.next_button):
            button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.started_at = self.last_progress_at = time.monotonic()
        self.current_percent = None
        self.current_stage = "Starting restoration worker" if self.mode == "restore" else "Starting diffusion worker"
        self.show_progress(None, self.current_stage)
        def progress(percent, text):
            self.events.put(("progress", percent, text))
        runner = run_restoration if self.mode == "restore" else run_diffusion
        def work():
            try:
                path = runner(options, output, source=source, mask=mask_path, cache_dir=self.cache,
                                     offline=offline, strict_checksums=strict, progress=progress,
                                     cancelled=self.stop.is_set, **conditioning_images)
                self.events.put(("success", path))
            except DownloadCancelled as exc:
                self.events.put(("cancelled", str(exc)))
            except Exception as exc:
                self.events.put(("error", f"{type(exc).__name__}: {exc}"))
        self.worker = threading.Thread(target=work, name="rastermoves-diffusion", daemon=False)
        # Collect discarded Tk pages/variables on the UI thread before diffusion
        # can run its own garbage collection on the inference worker.
        gc.collect()
        self.worker.start()
        self.timer = self.root.after(40, self.poll)

    def show_progress(self, percent, text):
        """Tk-thread only. Each percentage applies to the named stage, not the entire run."""
        self.current_percent = percent
        self.current_stage = text
        self.last_progress_at = time.monotonic()
        if percent is None:
            if str(self.progress["mode"]) != "indeterminate":
                self.progress.stop()
                self.progress.configure(mode="indeterminate", value=0)
                self.progress.start(16)
        else:
            self.progress.stop()
            self.progress.configure(mode="determinate", value=percent)
        self.update_progress_detail()

    def update_progress_detail(self):
        now = time.monotonic()
        elapsed = int(now - self.started_at)
        since = int(now - self.last_progress_at)
        measure = (f"{self.current_percent:.1f}% of current operation"
                   if self.current_percent is not None else "No measurable percentage for this stage")
        clock = f"Elapsed {elapsed // 60:02d}:{elapsed % 60:02d} · Last update {since}s ago"
        stopping = " · Cancellation requested" if self.stop.is_set() else ""
        self.result_label.configure(text=self.current_stage + stopping)
        self.status.set(self.current_stage + stopping)
        self.progress_detail.configure(text=f"{measure} · {clock}{stopping}")

    def poll(self):
        self.timer = None
        terminal = None
        try:
            for _ in range(100):
                event = self.events.get_nowait()
                if event[0] == "progress":
                    _, percent, text = event
                    self.show_progress(percent, text)
                else:
                    terminal = event
        except queue.Empty:
            pass
        if terminal is not None:
            self.pending = terminal
        if self.worker.is_alive():
            self.update_progress_detail()
            self.timer = self.root.after(40, self.poll)
            return
        # A final event may have arrived after the drain and before thread exit.
        if not self.events.empty():
            self.timer = self.root.after(1, self.poll)
            return
        self.busy = False
        self.progress.stop()
        kind, value = getattr(self, "pending", None) or ("error", "Worker ended without a result.")
        self.pending = None
        if self.closing:
            self.close()
            return
        for button in (self.home_button, self.back_button, self.next_button):
            button.configure(state="normal")
        self.cancel_button.configure(state="disabled")
        self.progress.configure(mode="determinate", value=100 if kind == "success" else 0)
        elapsed = int(time.monotonic() - self.started_at)
        self.progress_detail.configure(text=f"{'Complete' if kind == 'success' else kind.title()} · Total elapsed {elapsed // 60:02d}:{elapsed % 60:02d}")
        if kind == "success":
            self.output = value
            try:
                self.display_result(value)
                self.status.set("Finished")
            except (OSError, ValueError, tk.TclError) as exc:
                self.status.set(f"Saved {value}; preview failed: {exc}")
        else:
            self.status.set(str(value))
            self.result_label.configure(text="No new result was published.")
            if kind == "error":
                messagebox.showerror("RasterMoves", str(value), parent=self.root)

    def cancel(self):
        self.stop.set()
        self.cancel_button.configure(state="disabled")
        self.update_progress_detail()
        self.status.set("Cancellation requested. Waiting for the current blocking operation to return safely…")

    def go_home(self):
        if self.busy:
            return
        self.frame.destroy()
        self.home(self.project, self.source)

    def close(self):
        if self.busy:
            self.closing = True
            self.cancel()
        else:
            if self.timer is not None:
                self.root.after_cancel(self.timer)
            self.root.destroy()
