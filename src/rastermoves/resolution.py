"""Bound diffusion workload separately from source and final image geometry.

Geometry is shared by the native and PyTorch diffusion engines. Keep full-size
source pixels and masks in host memory; never feed a large full-size frame to a
model merely because the input/output has that resolution.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from PIL import Image

from .errors import UpscaleError

MAX_SOURCE_EDGE = 16384
MAX_SOURCE_PIXELS = 64 * 1024 * 1024
MAX_WORK_EDGE = 4096


def check_source_size(width, height):
    if min(width, height) < 1 or max(width, height) > MAX_SOURCE_EDGE or width * height > MAX_SOURCE_PIXELS:
        raise UpscaleError("Source/output is limited to 16384 pixels per axis and 64 Mi pixels; resize first.")


def validate_working_edge(edge):
    if type(edge) is not int or (edge != 0 and not 64 <= edge <= MAX_WORK_EDGE):
        raise UpscaleError("Working long edge must be 0 (model default) or an integer from 64 to 4096.")


@dataclass(frozen=True)
class ResolutionPlan:
    output_size: tuple[int, int]
    region: tuple[int, int, int, int]
    inference_size: tuple[int, int]
    padded_size: tuple[int, int]
    edge: int

    @property
    def region_size(self):
        return self.region[2] - self.region[0], self.region[3] - self.region[1]

    @property
    def resized(self):
        return self.inference_size != self.region_size

    @property
    def cropped(self):
        return self.region != (0, 0, *self.output_size)


def _context_interval(start, end, extent, edge):
    # Include the whole selection, plus at least 128px or a quarter of its
    # extent on each side, where available. For tiny selections, prefer a
    # model-sized window to retain context and avoid excessive enlargement.
    margin = max(128, math.ceil((end - start) / 4))
    length = min(extent, max(edge, end - start + 2 * margin))
    left = max(0, min(extent - length, (start + end - length) // 2))
    return left, left + length


def plan_resolution(size, *, edge, multiple, mask_bbox=None):
    """Fit the region within an aligned long-edge limit; never upscale inputs."""
    check_source_size(*size)
    validate_working_edge(edge)
    if not edge or type(multiple) is not int or not 1 <= multiple <= 64 or 64 % multiple:
        raise UpscaleError("Invalid resolved working size or model alignment.")
    # Padding must fit the same limit, including if the user entered 1000px.
    limit = (edge // multiple) * multiple
    w, h = size
    region = (0, 0, w, h)
    if mask_bbox is not None:
        x0, y0, x1, y1 = mask_bbox
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise UpscaleError("Repaint mask must select pixels inside the source image.")
        # Keep established full-frame behaviour for already small images.
        if max(size) > limit:
            left, right = _context_interval(x0, x1, w, limit)
            top, bottom = _context_interval(y0, y1, h, limit)
            region = (left, top, right, bottom)
    rw, rh = region[2] - region[0], region[3] - region[1]
    ratio = min(1.0, limit / max(rw, rh))
    work = (max(1, round(rw * ratio)), max(1, round(rh * ratio)))
    padded = tuple(max(64, math.ceil(n / multiple) * multiple) for n in work)
    if max(padded) > limit:
        raise UpscaleError("Padded diffusion dimensions exceed the working limit.")
    return ResolutionPlan(size, region, work, padded, limit)


def working_images(plan, color, binary):
    """Reduce RGB and binary mask together without losing thin selections."""
    if color is None:
        return None, None
    if plan.cropped:
        color = color.crop(plan.region)
        if binary is not None:
            binary = binary.crop(plan.region)
    if plan.resized:
        color = color.resize(plan.inference_size, Image.Resampling.LANCZOS)
        if binary is not None:
            # Max-pool source bins rather than nearest-neighbour decimation:
            # every white source pixel affects a working pixel, even if its
            # selection is only one source pixel wide. Exact compositing uses
            # the original full-resolution mask after inference.
            import numpy as np
            pixels = np.asarray(binary)
            w, h = plan.inference_size
            ys = np.arange(h, dtype=np.int64) * pixels.shape[0] // h
            xs = np.arange(w, dtype=np.int64) * pixels.shape[1] // w
            reduced = np.maximum.reduceat(np.maximum.reduceat(pixels, ys, axis=0), xs, axis=1)
            binary = Image.fromarray(reduced)
    return color, binary


def restore_resolution(plan, result, original=None, alpha=None, binary=None):
    """Map the unpadded model output back; preserve source pixels outside mask."""
    if result.size != plan.inference_size:
        raise UpscaleError(f"Unexpected diffusion result size {result.size}; expected {plan.inference_size}.")
    if plan.resized:
        result = result.resize(plan.region_size, Image.Resampling.LANCZOS)
    if binary is not None:
        # Avoid upscaling/compositing the whole source if only a crop was run.
        if plan.cropped:
            output = original.copy()
            output.paste(result.convert("RGB"), plan.region[:2], binary.crop(plan.region))
            result = output
        else:
            result = Image.composite(result.convert("RGB"), original, binary)
    if alpha is not None:
        result.putalpha(alpha)
    return result
