"""LoRA wizard pages; the main wizard owns navigation and runtime options."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from .checkpoints import resolve_checkpoint
from .errors import UpscaleError
from .lora import LoraSelection, discover_loras


class LoraPages:
    def init_loras(self):
        self.lora_selected = ()
        self.lora_entries = []
        self.lora_weights = {}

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

    def selected_loras(self):
        result = []
        for name in self.lora_selected:
            try:
                weight = float(self.lora_weights[name].get())
            except ValueError as exc:
                raise UpscaleError(f"Enter a finite numeric weight for {name}.") from exc
            result.append(LoraSelection(name, weight).validate())
        return tuple(result)
