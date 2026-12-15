"""LoRA wizard pages; the main wizard owns navigation and runtime options."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from .checkpoints import resolve_checkpoint
from .errors import UpscaleError
from .flux import FLUX_MODELS
from .native_catalog import NATIVE_ONLY
from .special_diffusion import SPECIAL
from .lora import LoraSelection, describe_selected_loras, discover_loras


class LoraPages:
    def init_loras(self):
        self.lora_selected = ()
        self.lora_entries = []
        self.lora_weights = {}
        self.lora_descriptions = []

    def lora_family(self):
        model = self.model.get()
        if model.startswith("local:"):
            return resolve_checkpoint(model[len("local:"):], self.cache, mode=self.mode).family
        return model

    def page_loras(self):
        ttk.Label(self.body, text="Choose any compatible LoRA adapters (optional). Select multiple or leave all unchecked.",
                  wraplength=850).pack(anchor="w", pady=(0, 8))
        ttk.Label(self.body, text=f"LoRA folder: {self.cache / 'lora'}", wraplength=850).pack(anchor="w")
        row = ttk.Frame(self.body)
        row.pack(fill="both", expand=True, pady=6)
        self.lora_list = tk.Listbox(row, selectmode=tk.MULTIPLE, exportselection=False, height=12)
        bar = ttk.Scrollbar(row, command=self.lora_list.yview)
        self.lora_list.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.lora_list.pack(side="left", fill="both", expand=True)
        self.lora_list.bind("<<ListboxSelect>>", lambda _event: self.save_lora_selection())
        self.lora_entries = []
        ttk.Button(self.body, text="Refresh local LoRAs", command=self.refresh_loras).pack(anchor="w")
        self.lora_status = ttk.Label(self.body, wraplength=850, justify="left")
        self.lora_status.pack(anchor="w", pady=6)
        self.refresh_loras()

    def save_lora_selection(self):
        if self.lora_entries:
            self.lora_selected = tuple(self.lora_entries[i].name for i in self.lora_list.curselection())
        for name in self.lora_selected:
            if name not in self.lora_weights:
                self.lora_weights[name] = tk.StringVar(self.root, "1.0")

    def refresh_loras(self):
        self.save_lora_selection()
        try:
            family = self.lora_family()
            if family in (*FLUX_MODELS, *NATIVE_ONLY, *SPECIAL):
                self.lora_entries = []
                self.lora_selected = ()
                self.lora_list.delete(0, tk.END)
                self.lora_status.configure(text="LoRA adapters are not supported by this model recipe yet. Continue without adapters.")
                return
            found, skipped = discover_loras(self.cache, family=family, mode=self.mode)
        except (OSError, UpscaleError) as exc:
            found, skipped = [], [("LoRA scan", str(exc))]
            family = self.model.get()
        self.lora_entries = found
        available = {entry.name for entry in found}
        self.lora_selected = tuple(name for name in self.lora_selected if name in available)
        self.lora_list.delete(0, tk.END)
        for i, entry in enumerate(found):
            self.lora_list.insert(tk.END, f"{entry.name}  ·  {entry.family}  ·  {', '.join(entry.components)}")
            if entry.name in self.lora_selected:
                self.lora_list.selection_set(i)
        self.save_lora_selection()
        text = f"{len(found)} compatible adapter(s) for {family}. Drop .safetensors files into the folder, then refresh."
        if skipped:
            text += f"\n{len(skipped)} incompatible/unrecognized file(s): " + "; ".join(
                f"{name}: {reason}" for name, reason in skipped[:3])
            if len(skipped) > 3:
                text += f"; and {len(skipped) - 3} more"
        self.lora_status.configure(text=text)

    def page_lora_weights(self):
        ttk.Label(self.body, text="Set the strength of each selected adapter. 1.0 = normal, 0 = no contribution. "
                                 "Values are independent, not normalized.", wraplength=850).pack(anchor="w", pady=(0, 8))
        frame = ttk.Frame(self.body)
        frame.pack(fill="both", expand=True)
        canvas = tk.Canvas(frame, highlightthickness=0)
        bar = ttk.Scrollbar(frame, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        rows = ttk.Frame(canvas, padding=8)
        window = canvas.create_window(0, 0, window=rows, anchor="nw")
        rows.bind("<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(window, width=event.width))
        rows.columnconfigure(0, weight=1)
        for i, name in enumerate(self.lora_selected):
            ttk.Label(rows, text=name, wraplength=600).grid(row=i, column=0, sticky="w", pady=7)
            ttk.Entry(rows, textvariable=self.lora_weights[name], width=12).grid(row=i, column=1, sticky="e", padx=8)

    def page_prompt_loras(self, *, parent=None):
        if not self.lora_selected:
            return
        group = ttk.LabelFrame(self.body if parent is None else parent, text="Selected LoRA trigger words", padding=10)
        group.pack(fill="x", pady=(8, 10))
        ttk.Label(group, text="RasterMoves reads embedded trigger metadata where available. Use the button below to look up any missing trigger words online and save them back into the .safetensors file metadata for future offline use.",
                  wraplength=740, justify="left").pack(anchor="w")
        row = ttk.Frame(group)
        row.pack(fill="x", pady=(6, 6))
        ttk.Button(row, text="Fetch missing trigger words online",
                   command=lambda: self.refresh_prompt_loras(fetch_online=True)).pack(side="left")
        self.lora_prompt_status = ttk.Label(group, wraplength=740, justify="left")
        self.lora_prompt_status.pack(anchor="w", pady=(0, 4))
        self.lora_prompt_rows = ttk.Frame(group)
        self.lora_prompt_rows.pack(fill="x")
        self.refresh_prompt_loras(fetch_online=False)

    def refresh_prompt_loras(self, *, fetch_online=False):
        if not self.lora_selected:
            return
        for child in self.lora_prompt_rows.winfo_children():
            child.destroy()
        try:
            selections = self.selected_loras()
            self.lora_descriptions = describe_selected_loras(selections, self.cache,
                                                             family=self.lora_family(), mode=self.mode,
                                                             allow_online=bool(fetch_online and not self.offline.get()))
        except (OSError, UpscaleError) as exc:
            self.lora_prompt_status.configure(text=str(exc))
            return
        updated = 0
        lines = []
        if fetch_online and self.offline.get():
            lines.append("Offline mode is enabled, so online trigger lookup is disabled.")
        for selection, info, wrote in self.lora_descriptions:
            updated += int(bool(wrote))
            frame = ttk.Frame(self.lora_prompt_rows)
            frame.pack(fill="x", anchor="w", pady=(2, 6))
            ttk.Label(frame, text=f"{info.name} · weight {selection.weight:g}").pack(anchor="w")
            if info.trigger_words:
                label = "Trigger words" if info.trigger_source != "inferred" else "Suggested tags"
                ttk.Label(frame, text=f"{label}: {', '.join(info.trigger_words)}", wraplength=710, justify="left").pack(anchor="w", padx=(16, 0))
                source = {"embedded": "Embedded in safetensors metadata.", "inferred": "Inferred from training tag frequencies.", "civitai": "Fetched from Civitai and cached into the safetensors metadata."}.get(info.trigger_source, info.trigger_source)
                if source:
                    ttk.Label(frame, text=source, wraplength=710, justify="left").pack(anchor="w", padx=(16, 0))
            else:
                ttk.Label(frame, text="No trigger words found in local metadata.", wraplength=710, justify="left").pack(anchor="w", padx=(16, 0))
        if updated:
            lines.append(f"Saved online trigger metadata into {updated} LoRA file(s).")
        elif fetch_online and not lines:
            lines.append("No additional online trigger words were found.")
        elif not lines:
            lines.append("Review these trigger words while composing your prompt. They are shown for convenience and are not automatically inserted.")
        self.lora_prompt_status.configure(text="\n".join(lines))

    def selected_loras(self):
        result = []
        for name in self.lora_selected:
            try:
                weight = float(self.lora_weights[name].get())
            except ValueError as exc:
                raise UpscaleError(f"Enter a finite numeric weight for {name}.") from exc
            result.append(LoraSelection(name, weight).validate())
        return tuple(result)
