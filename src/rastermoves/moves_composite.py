"""Reconstruct previews from archived fragments, without changing producer pixels.

A logical workflow node and a model inference pass are different things. In
particular, a retry, alpha pass, different canvas size or nested model call must
never be pasted into another pass. The producer's stitched image wins over a
provisional mosaic; the workflow's declared output wins over model outputs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import sqrt

from PIL import Image

MAX_PREVIEW = 2_000_000
MAX_EXPORT = 64_000_000


def run_key(frame):
    m = frame.metadata
    w = m.get("workflow")
    return "run/" + w["id"] if w else "job/" + m["instance_id"] + ":" + m["job_id"]


def group_key(frame):
    m = frame.metadata
    w = m.get("workflow")
    node = w["node"] if w else "job"
    if w and m.get("workflow_role") in {"output", "cached", "fragment"}:
        return (node, "registered", tuple(m["canvas"]))
    base = (node, m["instance_id"], m["job_id"])
    if m.get("pass_id"):
        return (*base, "pass", m["pass_id"], m.get("attempt", 0), m.get("stream", "rgb"), tuple(m["canvas"]))
    # Non-tiled outputs are distinct stages. An untagged inference result must
    # not overwrite a different phase's final or an RGB/alpha pass.
    return (*base, m.get("phase", m["operation"]), m["stage"], m.get("stream", "rgb"), tuple(m["canvas"]))


@dataclass
class Canvas:
    key: tuple
    size: tuple
    title: str
    fragments: dict = field(default_factory=dict)
    complete: object = None
    last_id: int = 0
    expected: int = 0
    count: int = 0
    output_fragments: bool = False

    def add(self, frame):
        m = frame.metadata
        self.last_id = max(self.last_id, frame.id)
        self.count += 1
        whole = m["rect"] == [0, 0, *self.size]
        role = m.get("workflow_role")
        if role in {"output", "cached"} and not whole:
            if not self.output_fragments:
                self.fragments.clear()
                self.expected = 0
                self.output_fragments = True
            self.complete = None
        elif self.output_fragments and role == "fragment":
            return
        self.expected = max(self.expected, m.get("tile_count", 0))
        if whole and (role in {"output", "cached"} or (role != "fragment" and m["stage"] in {"stitched", "final", "inference", "working"})):
            self.complete = frame
            self.fragments.clear()
        elif self.complete is None:
            # Spatial key, not sequence: reconnects/repeated coordinates replace
            # the old preview contribution, but all original bytes stay archived.
            self.fragments[tuple(m.get("core", m["rect"]))] = frame

    @property
    def status(self):
        if self.complete:
            return "Producer output" + (" (cached)" if self.complete.metadata.get("workflow_role") == "cached" else "")
        prefix = "Producer output fragments" if self.output_fragments else "Provisional mosaic"
        return f"{prefix} · {len(self.fragments)} fragments" + (f" / {self.expected}" if self.expected else "")


@dataclass
class Node:
    id: str
    title: str
    kind: str
    parents: tuple
    zoom: float | None
    world: tuple | None
    groups: dict = field(default_factory=dict)

    def preferred(self):
        registered = [c for k, c in self.groups.items() if k[1] == "registered"]
        if registered:
            return max(registered, key=lambda c: (bool(c.complete), c.last_id))
        # Never report a child model final as the registered workflow output.
        return max(self.groups.values(), key=lambda c: c.last_id, default=None)


@dataclass
class Tree:
    nodes: dict = field(default_factory=dict)
    label: str = "RasterMoves job"
    last_id: int = 0

    def add(self, frame):
        m = frame.metadata
        w = m.get("workflow")
        if w:
            self.label = w["label"]
            name, title, kind = w["node"], w["title"], w["kind"]
            parents, zoom = tuple(w["parents"]), w.get("zoom")
            world = tuple(w["world_xywh"]) if "world_xywh" in w else None
        else:
            name, title, kind, parents, zoom, world = "job", m["operation"], "job", (), None, None
        node = self.nodes.get(name)
        if node is None:
            node = self.nodes[name] = Node(name, title, kind, parents, zoom, world)
        key = group_key(frame)
        if key not in node.groups:
            if key[1] == "registered":
                desc = "Registered canvas"
            elif "pass" in key:
                desc = f"{m['operation']} · {m.get('stream', 'rgb')} · attempt {m.get('attempt', 0)} · {m['pass_id'][:8]}"
            else:
                desc = f"{m.get('phase', m['operation'])} · {m['stage']} · {m['job_id'][:8]}"
            node.groups[key] = Canvas(key, tuple(m["canvas"]), desc)
        node.groups[key].add(frame)
        self.last_id = max(self.last_id, frame.id)

    @classmethod
    def read(cls, history, key):
        tree = cls()
        for frame in history.workflow_frames(key):
            tree.add(frame)
        return tree


def bounded_size(size, bounds=(1600, 1000), *, max_pixels=MAX_PREVIEW):
    w, h = size
    if bounds is None:
        if w * h > max_pixels:
            raise ValueError("Canvas exceeds native export budget; use the archived producer output or a preview")
        return w, h
    scale = min(1., bounds[0] / w, bounds[1] / h, sqrt(max_pixels / (w * h)))
    return max(1, round(w * scale)), max(1, round(h * scale))


def compose(canvas, bounds=(1600, 1000)):
    """Render the virtual canvas at view size; unknown areas are transparent.

    Clip halos using the core rectangle. Overlap uses last received core in a
    provisional mosaic, NOT the model's feather/FFT/residual algorithm. Once
    available, the authoritative stitched/final bitmap replaces the mosaic.
    No full-sized float accumulation buffer is allocated by the tray.
    """
    w, h = canvas.size
    size = bounded_size((w, h), bounds, max_pixels=MAX_EXPORT if bounds is None else MAX_PREVIEW)
    if canvas.complete:
        with Image.open(canvas.complete.path) as original:
            if original.size != canvas.size:
                raise ValueError("Archived producer bitmap has wrong dimensions")
            return original.convert("RGBA").resize(size, Image.Resampling.LANCZOS)
    out = Image.new("RGBA", size)
    sx, sy = size[0] / w, size[1] / h
    for frame in sorted(canvas.fragments.values(), key=lambda f: f.id):
        m = frame.metadata
        x, y, bw, bh = m["rect"]
        cx, cy, cw, ch = m.get("core", m["rect"])
        l, t, r, b = max(0, x, cx), max(0, y, cy), min(w, x+bw, cx+cw), min(h, y+bh, cy+ch)
        dest = (round(l*sx), round(t*sy), round(r*sx), round(b*sy))
        if l >= r or t >= b or dest[0] >= dest[2] or dest[1] >= dest[3]:
            continue
        with Image.open(frame.path) as original:
            if original.size != (bw, bh):
                continue
            piece = original.crop((l-x, t-y, r-x, b-y)).convert("RGBA")
            piece = piece.resize((dest[2]-dest[0], dest[3]-dest[1]), Image.Resampling.LANCZOS)
            out.paste(piece, dest[:2])
    return out


def world_preview(tree, zoom, bounds=(1600, 1000)):
    """Registered same-depth coverage, spatially aligned in world coordinates.

    Model jobs/working windows are not independent atlas layers. Only anchor,
    atlas, pan, and join nodes with registered canvases are placed. Anchor
    cores appear last, reflecting their priority in the zoom example; this is
    a coverage inspection view, not the renderer's final temporal blend.
    """
    nodes = [n for n in tree.nodes.values() if n.zoom == zoom and n.world and
             n.kind in {"anchor", "atlas", "pan", "join"} and
             n.preferred() and n.preferred().key[1] == "registered"]
    if not nodes:
        return Image.new("RGBA", (1, 1)), "No registered canvas at this depth"
    x0, y0 = min(n.world[0] for n in nodes), min(n.world[1] for n in nodes)
    x1, y1 = max(n.world[0]+n.world[2] for n in nodes), max(n.world[1]+n.world[3] for n in nodes)
    factor = min(bounds[0]/(x1-x0), bounds[1]/(y1-y0), sqrt(MAX_PREVIEW/((x1-x0)*(y1-y0))))
    size = max(1, round((x1-x0)*factor)), max(1, round((y1-y0)*factor))
    out = Image.new("RGBA", size)
    for node in sorted(nodes, key=lambda n: (n.kind == "anchor", n.preferred().last_id)):
        x,y,w,h = node.world
        dest = (round((x-x0)*factor), round((y-y0)*factor), round((x+w-x0)*factor), round((y+h-y0)*factor))
        if dest[2] <= dest[0] or dest[3] <= dest[1]:
            continue
        im = compose(node.preferred(), (dest[2]-dest[0], dest[3]-dest[1]))
        im = im.resize((dest[2]-dest[0], dest[3]-dest[1]), Image.Resampling.LANCZOS)
        out.alpha_composite(im, dest[:2])
    return out, f"{zoom:g}× · {len(nodes)} registered regions · coverage preview (not final render)"
