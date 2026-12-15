"""Source-resolution, binary repaint masks and a small Tk selection editor."""
from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw, ImageOps, ImageTk

from .errors import UpscaleError

TOOLS = ("Brush", "Rectangle", "Ellipse", "Freehand lasso")


def source_point(x, y, preview_size, source_size):
    """Map preview coordinates to source pixels, including clipped drag endpoints."""
    pw, ph = preview_size
    w, h = source_size
    return (min(w - 1, max(0, int(x * w / pw))),
            min(h - 1, max(0, int(y * h / ph))))


def brush_segment(mask, start, end, diameter, fill):
    """Draw a continuous stroke with rounded endpoints and a source-pixel diameter."""
    draw = ImageDraw.Draw(mask)
    if start != end:
        draw.line((start, end), fill=fill, width=diameter)
    if diameter == 1:
        draw.point((start, end), fill=fill)
        return
    before, after = (diameter - 1) // 2, diameter // 2
    for x, y in (start, end):
        draw.ellipse((x - before, y - before, x + after, y + after), fill=fill)


def apply_selection(mask, tool, points, fill):
    """Fill a closed selection in place. Return False for an unfinished gesture."""
    if tool == "Freehand lasso":
        if len(set(points)) < 3:
            return False
        ImageDraw.Draw(mask).polygon(points, fill=fill)
    elif tool in {"Rectangle", "Ellipse"}:
        if len(points) < 2 or points[0] == points[-1]:
            return False
        (x0, y0), (x1, y1) = points[0], points[-1]
        bounds = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        draw = ImageDraw.Draw(mask)
        if x0 == x1 or y0 == y1:
            draw.line((points[0], points[-1]), fill=fill, width=1)
        else:
            (draw.rectangle if tool == "Rectangle" else draw.ellipse)(bounds, fill=fill)
    else:
        raise ValueError(f"Unknown selection tool: {tool}")
    return True


class MaskHistory:
    """Bound memory to 64 MiB of source-resolution L-mode snapshots, at most 20."""

    def __init__(self):
        self.undo_stack = []
        self.redo_stack = []

    def remember(self, mask):
        self.redo_stack.clear()
        limit = max(1, min(20, (64 * 1024**2) // (mask.width * mask.height)))
        self.undo_stack.append(mask.copy())
        del self.undo_stack[:-limit]

    def undo(self, mask):
        if not self.undo_stack:
            return mask
        self.redo_stack.append(mask.copy())
        return self.undo_stack.pop()

    def redo(self, mask):
        if not self.redo_stack:
            return mask
        self.undo_stack.append(mask.copy())
        return self.redo_stack.pop()


def read_mask(path, size):
    """Use the same opacity, orientation and threshold rules as diffusion input."""
    with Image.open(path) as opened:
        if (getattr(opened, "n_frames", 1) != 1 or opened.mode not in {"1", "L", "RGB"}
                or "transparency" in opened.info):
            raise UpscaleError("Choose a single opaque grayscale or RGB mask.")
        if opened.size not in {size, size[::-1]}:
            raise UpscaleError("Mask must match the oriented source dimensions.")
        mask = ImageOps.exif_transpose(opened).convert("L")
    if mask.size != size:
        raise UpscaleError("Mask must match the oriented source dimensions.")
    return mask.point(lambda v: 255 if v >= 128 else 0)


class MaskPages:
    """Repaint-only UI mixin; the wizard retains ownership of the source and mask."""

    def init_mask_editor(self):
        self.mask_tool = tk.StringVar(self.root, "Brush")
        self.mask_zoom = tk.StringVar(self.root, "Fit")
        self.mask_history = MaskHistory()
        self._mask_gesture = None

    def reset_mask_editor(self):
        self.mask_history = MaskHistory()
        self._mask_gesture = None
        self.mask_zoom.set("Fit")

    def mask_description(self):
        if self.mask is None:
            return "No mask selected"
        count = self.mask.histogram()[255]
        total = self.mask.width * self.mask.height
        return f"{count:,} of {total:,} source pixels selected ({100 * count / total:.1f}%)"

    def page_mask(self):
        self._mask_gesture = None
        ttk.Label(self.body, text="Select the area to replace. Red means regenerate; unmarked pixels are kept. "
                  "Drag the brush, a rectangle, an ellipse or a freehand lasso; release to finish a selection.",
                  wraplength=760).pack(anchor="w", pady=(0, 6))
        tools = ttk.Frame(self.body)
        tools.pack(fill="x", pady=(0, 4))
        ttk.Label(tools, text="Tool").pack(side="left")
        ttk.Combobox(tools, textvariable=self.mask_tool, values=TOOLS, state="readonly", width=16).pack(side="left", padx=6)
        ttk.Checkbutton(tools, text="Subtract / erase", variable=self.eraser).pack(side="left")
        ttk.Label(tools, text="Brush (source px)").pack(side="left", padx=(10, 0))
        ttk.Spinbox(tools, from_=1, to=1000, textvariable=self.brush, width=6).pack(side="left", padx=4)
        ttk.Label(tools, text="Zoom").pack(side="left", padx=(10, 0))
        zoom = ttk.Combobox(tools, textvariable=self.mask_zoom, values=("Fit", "100%"), state="readonly", width=6)
        zoom.pack(side="left", padx=4)
        zoom.bind("<<ComboboxSelected>>", lambda _event: self.set_mask_zoom())
        actions = ttk.Frame(self.body)
        actions.pack(fill="x", pady=(0, 4))
        self.undo_mask_button = ttk.Button(actions, text="Undo", command=self.undo_mask)
        self.undo_mask_button.pack(side="left")
        self.redo_mask_button = ttk.Button(actions, text="Redo", command=self.redo_mask)
        self.redo_mask_button.pack(side="left", padx=(4, 8))
        ttk.Button(actions, text="Select all", command=self.select_all_mask).pack(side="left")
        ttk.Button(actions, text="Invert", command=self.invert_mask).pack(side="left", padx=4)
        ttk.Button(actions, text="Clear", command=self.clear_mask).pack(side="left")
        ttk.Button(actions, text="Load mask…", command=self.load_mask).pack(side="right")
        self.mask_status = ttk.Label(self.body, wraplength=760)
        self.mask_status.pack(anchor="w", pady=(0, 4))
        viewport = ttk.Frame(self.body)
        viewport.pack(fill="both", expand=True)
        viewport.columnconfigure(0, weight=1)
        viewport.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(viewport, width=760, height=400, highlightthickness=0,
                                background="#202a35", cursor="crosshair")
        hbar = ttk.Scrollbar(viewport, orient="horizontal", command=self.canvas.xview)
        vbar = ttk.Scrollbar(viewport, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=hbar.set, yscrollcommand=vbar.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        hbar.grid(row=1, column=0, sticky="ew")
        vbar.grid(row=0, column=1, sticky="ns")
        self.canvas.bind("<ButtonPress-1>", self.paint_start)
        self.canvas.bind("<B1-Motion>", self.paint_move)
        self.canvas.bind("<ButtonRelease-1>", self.paint_release)
        self.canvas.bind("<Escape>", lambda _event: self.cancel_selection())
        self.set_mask_zoom()

    def set_mask_zoom(self):
        self.cancel_selection(redraw=False)
        self.mask_preview = (self.source_image if self.mask_zoom.get() == "100%" else
                             ImageOps.contain(self.source_image, (760, 400)))
        w, h = self.mask_preview.size
        self.canvas.configure(scrollregion=(0, 0, w, h))
        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)
        self.draw_mask()

    def draw_mask(self):
        size = self.mask_preview.size
        alpha = self.mask.resize(size, Image.Resampling.NEAREST).point(lambda v: 122 if v else 0)
        overlay = Image.composite(Image.new("RGB", size, "red"), self.mask_preview, alpha)
        self.photo = ImageTk.PhotoImage(overlay, master=self.root)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.mask_status.configure(text=self.mask_description())
        self.undo_mask_button.configure(state="normal" if self.mask_history.undo_stack else "disabled")
        self.redo_mask_button.configure(state="normal" if self.mask_history.redo_stack else "disabled")

    def _canvas_point(self, event):
        return self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)

    def _source_point(self, point):
        return source_point(*point, self.mask_preview.size, self.mask.size)

    def paint_start(self, event):
        self.cancel_selection()
        self.canvas.focus_set()
        point = self._canvas_point(event)
        w, h = self.mask_preview.size
        if not (0 <= point[0] < w and 0 <= point[1] < h):
            return  # No drawing in the blank area beyond the image.
        tool = self.mask_tool.get()
        fill = 0 if self.eraser.get() else 255
        try:
            diameter = max(1, min(1000, self.brush.get())) if tool == "Brush" else 1
        except tk.TclError:
            self.mask_status.configure(text="Enter a valid brush diameter.")
            return
        self._mask_gesture = {"tool": tool, "fill": fill, "diameter": diameter, "points": [point]}
        if tool == "Brush":
            self.mask_history.remember(self.mask)
            pos = self._source_point(point)
            brush_segment(self.mask, pos, pos, diameter, fill)
            self.draw_mask()

    def paint_move(self, event):
        gesture = self._mask_gesture
        if gesture is None:
            return
        point = self._canvas_point(event)
        w, h = self.mask_preview.size
        point = (min(w - 1, max(0, point[0])), min(h - 1, max(0, point[1])))
        points = gesture["points"]
        tool = gesture["tool"]
        if tool == "Brush":
            start, end = self._source_point(points[-1]), self._source_point(point)
            if start != end:
                brush_segment(self.mask, start, end, gesture["diameter"], gesture["fill"])
                self.draw_mask()
            points[:] = [point]
        else:
            if tool == "Freehand lasso":
                if points[-1] != point:
                    points.append(point)
            else:
                points[:] = [points[0], point]
            self.canvas.delete("selection_outline")
            color = "#f2cb4d" if gesture["fill"] == 255 else "#47dcff"
            if tool == "Freehand lasso":
                if len(points) >= 2:
                    self.canvas.create_line(*points, points[0], fill=color, dash=(4, 3),
                                            width=2, tags="selection_outline")
            else:
                draw = self.canvas.create_rectangle if tool == "Rectangle" else self.canvas.create_oval
                draw(*points[0], *point, outline=color, dash=(4, 3), width=2, tags="selection_outline")

    def paint_release(self, event):
        if self._mask_gesture is None:
            return
        self.paint_move(event)
        gesture = self._mask_gesture
        self._mask_gesture = None
        if gesture["tool"] != "Brush":
            points = [self._source_point(point) for point in gesture["points"]]
            candidate = self.mask.copy()
            if apply_selection(candidate, gesture["tool"], points, gesture["fill"]):
                self.mask_history.remember(self.mask)
                self.mask = candidate
        self.draw_mask()

    def cancel_selection(self, *, redraw=True):
        # Brush strokes are committed continuously; an unfinished shape is discarded.
        self._mask_gesture = None
        if redraw:
            self.canvas.delete("selection_outline")

    def _replace_mask(self, mask):
        self.cancel_selection()
        self.mask_history.remember(self.mask)
        self.mask = mask
        self.draw_mask()

    def clear_mask(self):
        self._replace_mask(Image.new("L", self.source_image.size))

    def select_all_mask(self):
        self._replace_mask(Image.new("L", self.source_image.size, 255))

    def invert_mask(self):
        self._replace_mask(ImageOps.invert(self.mask))

    def undo_mask(self):
        self.cancel_selection()
        self.mask = self.mask_history.undo(self.mask)
        self.draw_mask()

    def redo_mask(self):
        self.cancel_selection()
        self.mask = self.mask_history.redo(self.mask)
        self.draw_mask()

    def load_mask(self):
        name = filedialog.askopenfilename(parent=self.root, filetypes=[("Images", "*.png *.jpg *.bmp *.tif *.tiff")])
        if not name:
            return
        try:
            self._replace_mask(read_mask(name, self.source_image.size))
        except (OSError, ValueError, UpscaleError) as exc:
            messagebox.showerror("RasterMoves", str(exc), parent=self.root)
