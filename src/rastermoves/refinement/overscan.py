"""Registered 2× overscan generation: whole-field structure, then resumable high-band detail.

No prior/future display blend is an input. Geometry is caller-owned, not inferred from pixels.
The optional new workflow never changes the existing upscale/refine defaults.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from filelock import FileLock
from PIL import Image

from .. import __version__
from ..downloads import sha256_file
from ..errors import UpscaleError
from ..moves import bitmap_job
from ..native_checker_receipt import native_checker_receipt_valid
from ..network import atomic_json
from ..notifications import OverscanProgress, suppress_intermediate_bitmaps
from ..pipeline import Upscaler
from ..temporary import TemporaryDirectory
from .api import Refiner, _image_digest, digest, save_image
from .diffusers_backend import runtime_versions
from .overscan_turbo import TurboDetail
from .overscan_turbo import identity as turbo_identity
from .specs import RefineOptions
from .tiles import _weight, positions, tile_seed

SCHEMA = "rastermoves.registered-overscan/v1"
FAST_SUPERSAMPLE = 2
DEFAULT_MAX_OUTPUT_MP = 64.0
SPAN_MODEL = "4x-SPANkendata"
SPAN_SHA256 = "7478c40953a5902efd785ef1fe8e07a8bb7e7ee9b1977273550813ceefae6348"
CANNY_SHA256 = "9ed3a7f834aca0d2b26f9c7f186b3ee29465de1d13e152459e8c9cbb25a0c0bc"
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


@dataclass(frozen=True)
class OverscanGeometry:
    """One doubling, normalized xywh world coordinates; full region is previous nominal."""

    parent_zoom: float
    parent_nominal_bounds: tuple[float, float, float, float]
    nominal_size: tuple[int, int]

    @classmethod
    def for_fast_output(
        cls,
        parent_zoom,
        parent_nominal_bounds,
        output_size,
        *,
        supersample=FAST_SUPERSAMPLE,
    ):
        """Plan real native pixels for a complete overscan fast zoom, not an upscale.

        Preserve the source world's aspect (e.g. square artwork for 16:9 footage).
        The nominal parent must cover the supersampled viewport; the actual accepted
        root must be authored at this size or larger before generation. No pixels
        are created, and resource validation remains separate.
        """
        if (
            not isinstance(output_size, (tuple, list))
            or len(output_size) != 2
            or any(type(n) is not int or n <= 0 for n in output_size)
            or type(supersample) is not int
            or not 1 <= supersample <= 4
        ):
            raise UpscaleError("Fast output needs positive integer dimensions and supersampling 1..4.")
        bounds = tuple(parent_nominal_bounds)
        cls(parent_zoom, bounds, (64, 64)).validate()
        ratio = bounds[2] / bounds[3]
        aspect = Fraction(ratio).limit_denominator(4096)
        if not math.isclose(float(aspect), ratio, rel_tol=1e-8):
            raise UpscaleError("Choose exact representable source aspect for a registered fast zoom.")
        x, y = aspect.numerator, aspect.denominator
        scale = max(
            (output_size[0] * supersample + x - 1) // x,
            (output_size[1] * supersample + y - 1) // y,
            (64 + x - 1) // x,
            (64 + y - 1) // y,
        )
        scale += scale % 2  # both nominal dimensions must be even
        return cls(parent_zoom, bounds, (x * scale, y * scale)).validate()

    def validate(self):
        if len(self.nominal_size) != 2 or any(
            type(n) is not int or n < 64 or n % 2 for n in self.nominal_size
        ):
            raise UpscaleError("Overscan nominal dimensions must be even integers >=64.")
        if (
            type(self.parent_zoom) not in (int, float)
            or not math.isfinite(self.parent_zoom)
            or self.parent_zoom <= 0
        ):
            raise UpscaleError("Parent zoom must be positive and finite.")
        if not math.isfinite(self.parent_zoom * 2):
            raise UpscaleError("Child zoom exceeds finite geometry.")
        if len(self.parent_nominal_bounds) != 4 or any(
            type(n) not in (int, float) or not math.isfinite(n) for n in self.parent_nominal_bounds
        ):
            raise UpscaleError("Parent normalized bounds must be finite xywh.")
        x, y, w, h = self.parent_nominal_bounds
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > 1 or y + h > 1:
            raise UpscaleError("Parent bounds must lie within the normalized world.")
        return self

    def to_dict(self):
        self.validate()
        x, y, w, h = self.parent_nominal_bounds
        nw, nh = self.nominal_size
        return {
            "parent_zoom": self.parent_zoom,
            "zoom": self.parent_zoom * 2,
            "parent_nominal_bounds": list(self.parent_nominal_bounds),
            "full_bounds": list(self.parent_nominal_bounds),
            "nominal_bounds": [x + w / 4, y + h / 4, w / 2, h / 2],
            "nominal_size": [nw, nh],
            "output_size": [2 * nw, 2 * nh],
            "nominal_crop": [nw // 2, nh // 2, 3 * nw // 2, 3 * nh // 2],
        }


@dataclass(frozen=True)
class OverscanOptions:
    """Recipe defaults reproduce the validated Canny + SD-Turbo separation."""

    structure_prompt: str
    detail_prompt: str
    seed: int = 2047
    structure_edge: int = 768
    detail_tile: int = 800
    detail_overlap: int = 192
    detail_prompt_weight: float = 0.8
    detail_gain: float = 1.35
    flow_edge: int = 384
    max_output_mp: float = DEFAULT_MAX_OUTPUT_MP
    device: str = "cuda"
    turbo_offload: str = "model"
    # Explicit new-run structure overrides; None preserves prior exact plans.
    structure_strength: float | None = None
    structure_steps: int | None = None
    structure_guidance: float | None = None
    structure_control_scale: float | None = None
    structure_canny_low: int | None = None
    structure_canny_high: int | None = None
    structure_canny_blur_sigma: float | None = None
    structure_negative_prompt: str | None = None
    structure_guide: dict | None = None
    structure_backend: str | None = None
    structure_prompt_weight: float | None = None
    allow_repeated_structure_prompt: bool | None = None

    def structure_recipe(self):
        if self.structure_backend == "sd-turbo-img2img":
            return dict(
                strength=self.structure_strength,
                steps=self.structure_steps,
                guidance=0.0,
                prompt_weight=1.0 if self.structure_prompt_weight is None else self.structure_prompt_weight,
            )
        defaults = dict(
            strength=0.15,
            steps=20,
            guidance=4.5,
            control_scale=1.2,
            canny_low=30,
            canny_high=90,
            canny_blur_sigma=0.0,
            negative_prompt="",
        )
        return {
            k: defaults[k] if getattr(self, "structure_" + k) is None else getattr(self, "structure_" + k)
            for k in defaults
        }

    def receipt_options(self):
        # Frozen historical plans omit unset new fields. Do not invalidate old resumes.
        return {k: v for k, v in asdict(self).items() if v is not None}

    def validate(self, geo: OverscanGeometry):
        geo.validate()
        if any(not isinstance(v, str) or not v.strip() for v in (self.structure_prompt, self.detail_prompt)):
            raise UpscaleError("Supply distinct non-empty structure and detail prompts.")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise UpscaleError("Overscan seed must be an integer in [0, 2**63).")
        if type(self.structure_edge) is not int or not 64 <= self.structure_edge <= 1024:
            raise UpscaleError("Whole-field working edge must be 64–1024 pixels.")
        if type(self.flow_edge) is not int or not 64 <= self.flow_edge <= 512:
            raise UpscaleError("Flow grid edge must be 64–512.")
        if (
            type(self.detail_tile) is not int
            or self.detail_tile < 64
            or self.detail_tile % 8
            or type(self.detail_overlap) is not int
            or not 0 < self.detail_overlap < self.detail_tile
        ):
            raise UpscaleError("Detail requires overlapping tiles, tile multiples of 8 and positive overlap.")
        if any(
            type(x) not in (int, float) or not math.isfinite(x)
            for x in (self.detail_prompt_weight, self.detail_gain, self.max_output_mp)
        ):
            raise UpscaleError("Overscan weights and output limit must be finite.")
        if not 0 < self.detail_prompt_weight <= 1 or not 0 < self.detail_gain <= 4 or self.max_output_mp <= 0:
            raise UpscaleError("Detail weight/gain and output limit must be positive and bounded.")
        if not (self.device == "cuda" or self.device.startswith("cuda:") and self.device[5:].isdigit()):
            raise UpscaleError("Specify CUDA for native structure/detail; no CPU fallback.")
        if self.structure_backend not in (None, "sd15-canny", "sd-turbo-img2img"):
            raise UpscaleError("Unknown explicit structure backend.")
        if (
            self.allow_repeated_structure_prompt is not None
            and type(self.allow_repeated_structure_prompt) is not bool
        ):
            raise UpscaleError("Repeated structure prompt policy must be explicit boolean.")
        recipe = self.structure_recipe()
        if self.structure_backend == "sd-turbo-img2img":
            if (
                any(
                    getattr(self, "structure_" + name) is not None
                    for name in (
                        "control_scale",
                        "canny_low",
                        "canny_high",
                        "canny_blur_sigma",
                        "guide",
                        "negative_prompt",
                    )
                )
                or self.structure_guidance not in (None, 0)
                or type(recipe["steps"]) is not int
                or not 1 <= recipe["steps"] <= 1000
                or type(recipe["strength"]) not in (int, float)
                or not 0 < recipe["strength"] <= 1
                or int(recipe["steps"] * recipe["strength"]) < 1
                or type(recipe["prompt_weight"]) not in (int, float)
                or not 0 < recipe["prompt_weight"] <= 1
                or any(n % 8 for n in _grid_size(geo.nominal_size, self.structure_edge))
            ):
                raise UpscaleError(
                    "Explicit Turbo needs zero guidance, compatible whole-field dimensions, authored strength/steps/weight, no ControlNet options."
                )
            if (
                self.turbo_offload not in {"none", "model", "sequential"}
                or math.prod(geo.to_dict()["output_size"]) > self.max_output_mp * 1e6
            ):
                raise UpscaleError("Invalid Turbo offload or output resource limit.")
            return self
        if self.structure_prompt_weight is not None:
            raise UpscaleError("Structure prompt weight requires explicit native Turbo backend.")
        for key, low, high in (
            ("strength", 0.001, 1),
            ("guidance", 0, 30),
            ("control_scale", 0.001, 2),
            ("canny_blur_sigma", 0, 8),
        ):
            v = recipe[key]
            if type(v) not in (int, float) or not math.isfinite(v) or not low <= v <= high:
                raise UpscaleError(f"Invalid whole-field structure {key}.")
        if (
            type(recipe["steps"]) is not int
            or not 1 <= recipe["steps"] <= 1000
            or int(recipe["steps"] * recipe["strength"]) < 1
        ):
            raise UpscaleError("Structure strength and steps must execute at least one native step.")
        if (
            type(recipe["canny_low"]) is not int
            or type(recipe["canny_high"]) is not int
            or not 0 <= recipe["canny_low"] < recipe["canny_high"] <= 255
            or not isinstance(recipe["negative_prompt"], str)
        ):
            raise UpscaleError("Invalid whole-field structure Canny thresholds or negative prompt.")
        if self.structure_guide is not None:
            with _semantic_guide(
                self.structure_guide,
                geo,
                _grid_size(geo.nominal_size, self.structure_edge),
            ):
                pass
        if self.turbo_offload not in {"none", "model", "sequential"}:
            raise UpscaleError("Invalid SD-Turbo offload policy.")
        if math.prod(geo.to_dict()["output_size"]) > self.max_output_mp * 1e6:
            raise UpscaleError("Overscan output exceeds pixel limit.")
        return self


def _grid_size(size, edge):
    w, h = size
    scale = min(1.0, edge / max(w, h))
    return max(8, round(w * scale)), max(8, round(h * scale))


def _semantic_guide(record, geo, size):
    """Exact caller-authored contour registered to the full child field.

    The guide is a single-channel map, never an RGB source image or patch;
    source and optional native-concept review are caller-supplied provenance.
    """
    required = {
        "path",
        "sha256",
        "pixel_sha256",
        "size",
        "full_bounds",
        "source_kind",
        "source_path",
        "source_sha256",
    }
    optional = {"source_review_path", "source_review_sha256"}
    if (
        not isinstance(record, dict)
        or not required <= set(record)
        or set(record) - required - optional
        or record["source_kind"] not in {"authored-layout-contour", "reviewed-native-concept-contour"}
        or record["size"] != list(size)
        or record["full_bounds"] != geo.to_dict()["full_bounds"]
    ):
        raise UpscaleError(
            "Semantic guide needs exact full-field dimensions/bounds and declared contour provenance."
        )

    def pinned(path, expected):
        if not isinstance(path, str) or not isinstance(expected, str):
            raise UpscaleError("Semantic guide provenance requires explicit path and SHA-256 strings.")
        p = Path(path)
        if not p.is_absolute() or p.is_symlink() or not p.is_file() or sha256_file(p) != expected:
            raise UpscaleError("Semantic guide/source provenance hash differs.")
        return p

    pinned(record["source_path"], record["source_sha256"])
    if record["source_kind"] == "reviewed-native-concept-contour":
        if not optional <= set(record):
            raise UpscaleError("Native concept contour needs reviewed source provenance.")
        review = _json(pinned(record["source_review_path"], record["source_review_sha256"]))
        if (
            review.get("accepted") is not True
            or review.get("source_sha256") != record["source_sha256"]
            or not isinstance(review.get("observation"), str)
            or len(review["observation"].strip()) < 12
        ):
            raise UpscaleError("Native concept source has no matching accepted review.")
    elif set(record) & optional:
        raise UpscaleError("Authored contour provenance must not imply a native concept review.")
    path = pinned(record["path"], record["sha256"])
    with Image.open(path) as image:
        if (
            image.format != "PNG"
            or getattr(image, "n_frames", 1) != 1
            or image.mode != "L"
            or image.size != tuple(size)
            or _image_digest(image) != record["pixel_sha256"]
        ):
            raise UpscaleError(
                "Semantic guide must be one exact registered grayscale PNG contour, not RGB source pixels."
            )
        lo, hi = image.getextrema()
        if lo != 0 or hi == 0:
            raise UpscaleError("Semantic guide must contain nonempty contours and background.")
        return image.copy()


def _structure_control_map(work, geo, options, *, return_report=False):
    """Whole-field parent Canny plus optional registered semantic contour union."""
    import cv2

    recipe = options.structure_recipe()
    gray = cv2.cvtColor(np.asarray(work), cv2.COLOR_RGB2GRAY)
    if recipe["canny_blur_sigma"] > 0:
        gray = cv2.GaussianBlur(gray, (0, 0), recipe["canny_blur_sigma"])
    edges = cv2.Canny(gray, recipe["canny_low"], recipe["canny_high"])
    with Image.fromarray(edges) as parent_map:
        parent_sha = _image_digest(parent_map)
    parent_pixels = int(np.count_nonzero(edges))
    semantic_pixels = overlap_pixels = 0
    if options.structure_guide is not None:
        with _semantic_guide(options.structure_guide, geo, work.size) as guide:
            # Both contours occupy the same full field. No RGB blending or local opacity.
            semantic = np.asarray(guide)
            semantic_pixels = int(np.count_nonzero(semantic))
            overlap_pixels = int(np.count_nonzero((edges > 0) & (semantic > 0)))
            edges = np.maximum(edges, semantic)
    image = Image.fromarray(edges).convert("RGB")
    report = {
        "algorithm": "parent-canny-max-contour-union/v1",
        "size": list(work.size),
        "full_bounds": geo.to_dict()["full_bounds"],
        "parent_contour_pixel_sha256": parent_sha,
        "combined_control_pixel_sha256": _image_digest(image),
        "parent_contour_pixels": parent_pixels,
        "semantic_contour_pixels": semantic_pixels,
        "overlap_pixels": overlap_pixels,
        "combined_contour_pixels": int(np.count_nonzero(edges)),
        "semantic_guide_sha256": options.structure_guide["sha256"] if options.structure_guide else None,
    }
    return (image, report) if return_report else image


def _resize_array(a, size):
    # Float luminance, not encoded/color-managed data.
    with Image.fromarray(np.asarray(a, np.float32)) as im:
        with im.resize(size, Image.Resampling.BILINEAR) as out:
            return np.asarray(out, np.float32).copy()


def _flow(source, target, edge):
    from scipy.ndimage import gaussian_filter as G
    from scipy.ndimage import map_coordinates
    from skimage.registration import optical_flow_tvl1

    gw, gh = _grid_size((source.shape[1], source.shape[0]), edge)

    def local(a):
        t = G(_resize_array(a @ LUMA, (gw, gh)), 1)
        dev = t - G(t, 11)
        return np.clip(0.5 + dev / (20 + 4 * G(abs(dev), 7)), 0, 1).astype(np.float32)

    a, b = local(source), local(target)
    v, u = optical_flow_tvl1(b, a, attachment=14, tightness=0.3, num_warp=6, num_iter=12, prefilter=True)
    iv, iu = optical_flow_tvl1(a, b, attachment=14, tightness=0.3, num_warp=6, num_iter=12, prefilter=True)
    gy, gx = np.indices(v.shape, dtype=np.float32)
    iy = map_coordinates(iv, (gy + v, gx + u), order=1, mode="nearest")
    ix = map_coordinates(iu, (gy + v, gx + u), order=1, mode="nearest")
    error = np.hypot(v + iy, u + ix)
    ry = map_coordinates(v, (gy + iv, gx + iu), order=1, mode="nearest")
    rx = map_coordinates(u, (gy + iv, gx + iu), order=1, mode="nearest")
    reverse_error = np.hypot(iv + ry, iu + rx)
    return v, u, error, reverse_error


def transport_structure(source: Image.Image, target: Image.Image, *, flow_edge=384):
    """Transport inherited high band to the global generation with a flow confidence gate.

    The accepted whole-field generation defines the geometry; inherited fine detail is
    warped from the original parent baseline, not pasted as a central rectangle.
    """
    from scipy.ndimage import gaussian_filter as G
    from scipy.ndimage import map_coordinates

    if source.size != target.size or source.mode != "RGB" or target.mode != "RGB":
        raise UpscaleError("Registered transport requires equal-size opaque RGB images.")
    old, new = np.asarray(source, np.float32), np.asarray(target, np.float32)
    v, u, err, rev = _flow(old, new, flow_edge)
    h, w = old.shape[:2]
    gh, gw = v.shape
    y, x = np.indices((h, w), dtype=np.float32)
    # Rectangular, exact endpoint grid; scale components independently.
    yy = np.clip(y + _resize_array(v, (w, h)) * h / gh, 0, h - 1)
    xx = np.clip(x + _resize_array(u, (w, h)) * w / gw, 0, w - 1)
    warped = np.empty_like(old)
    band = np.empty_like(old)
    for k in range(3):
        warped[..., k] = map_coordinates(old[..., k], (yy, xx), order=1, mode="nearest")
        bp = map_coordinates(old[..., k] - G(old[..., k], 20), (yy, xx), order=1, mode="nearest")
        band[..., k] = bp - G(bp, 24)
    ol, tl = G(warped @ LUMA, 14), G(new @ LUMA, 14)
    a, b = np.gradient(ol)
    c, d = np.gradient(tl)
    corr = (G(a * c + b * d, 14) + 0.18 / 4) / (
        np.sqrt(G(a * a + b * b, 14) * G(c * c + d * d, 14)) + 0.18 / 4
    )
    full_err = _resize_array(err, (w, h))
    gate = G(np.clip((corr + 0.15) / 1.05, 0, 1) * np.exp(-((full_err / 2) ** 2)), 6)
    for k in range(3):
        extra = 1.05 * gate * band[..., k]
        new[..., k] += extra - G(extra, 28)
    # Quantify inherited edge alignment and low-frequency displacement before acceptance.
    from scipy.ndimage import binary_dilation

    og, tg = (
        np.hypot(*np.gradient(G(warped @ LUMA, 2))),
        np.hypot(*np.gradient(G(new @ LUMA, 2))),
    )
    old_edges = og > max(1.0, float(np.percentile(og, 85)))
    target_edges = tg > max(1.0, float(np.percentile(tg, 85)))
    recall = float((old_edges & binary_dilation(target_edges, iterations=3)).sum() / max(1, old_edges.sum()))
    low = abs(G(warped @ LUMA, 14) - G(new @ LUMA, 14))
    return Image.fromarray(np.rint(np.clip(new, 0, 255)).astype(np.uint8)), {
        "inherited_edge_recall": recall,
        "lowfrequency_mean_luma_error": float(low.mean()),
        "flow_grid": [gw, gh],
        "bidirectional_consistency": [
            float((err <= 2).mean()),
            float((rev <= 2).mean()),
        ],
        "mean_transport_gate": float(gate.mean()),
    }


def _smoothstep(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def band_limited_detail(base: Image.Image, candidate: Image.Image, *, nominal_size, gain=1.35):
    """Transfer only generated delta in the next resolvable spatial octave.

    Independent frequency axes and reflect padding work for square or rectangular
    canvases. Channelwise FFTs avoid holding three full complex spectra.
    """
    if (
        base.size != candidate.size
        or base.mode != "RGB"
        or candidate.mode != "RGB"
        or base.size != (2 * nominal_size[0], 2 * nominal_size[1])
    ):
        raise UpscaleError("Detail transport requires registered 2× identical RGB canvas geometry.")
    original = np.asarray(base)
    generated = np.asarray(candidate)
    h, w = original.shape[:2]
    cx, cy = nominal_size[0] / (2 * w), nominal_size[1] / (2 * h)
    pad = min(64, h - 1, w - 1)
    hp, wp = h + 2 * pad, w + 2 * pad
    q = np.maximum(np.abs(np.fft.fftfreq(hp))[:, None] / cy, np.fft.rfftfreq(wp)[None, :] / cx)
    taper = _smoothstep((q - 1) / 0.1) * _smoothstep((1.6 - q) / 0.22)

    def project(delta):
        residual = np.pad(delta, pad, mode="reflect")
        return np.fft.irfft2(np.fft.rfft2(residual) * taper, s=(hp, wp), axes=(0, 1))[
            pad : pad + h, pad : pad + w
        ]

    def quantized_metrics(pixels, clipped):
        delta = pixels.astype(np.float32) @ LUMA - original.astype(np.float32) @ LUMA
        spectrum = abs(np.fft.rfft2(delta * np.hanning(h)[:, None] * np.hanning(w)[None, :])) ** 2
        freqs = np.maximum(np.abs(np.fft.fftfreq(h))[:, None] / cy, np.fft.rfftfreq(w)[None, :] / cx)
        energy = float(spectrum.sum())
        regions = [
            float(np.sqrt(np.mean(v * v)))
            for row in np.array_split(delta, 4, axis=0)
            for v in np.array_split(row, 4, axis=1)
        ]
        return {
            "band_energy_fraction": float(spectrum[(freqs >= 1) & (freqs <= 1.6)].sum() / energy)
            if energy > 0
            else 0.0,
            "luma_rms": float(np.sqrt(np.mean(delta * delta))),
            "region_rms": regions,
            "clipped_channel_fraction": clipped / original.size,
            "cutoff_frequency_xy": [cx, cy],
            "band_upper_xy": [1.6 * cx, 1.6 * cy],
        }

    result = np.empty_like(original)
    clipped = 0
    for k in range(3):
        fine = project(generated[..., k].astype(np.float32) - original[..., k])
        mixed = original[..., k] + gain * fine
        clipped += int(np.count_nonzero((mixed < 0) | (mixed > 255)))
        result[..., k] = np.rint(np.clip(mixed, 0, 255)).astype(np.uint8)
    stats = quantized_metrics(result, clipped)
    # Preserve the original result and receipt on every previously accepted
    # path. Gamut clipping can otherwise create out-of-band residual even when
    # the pre-clipping float delta was in-band. Repair only that failure mode.
    if clipped == 0 or stats["band_energy_fraction"] >= 0.90 or stats["luma_rms"] < 1.0:
        return Image.fromarray(result), stats

    # Alternating projections on the SAME generated residual: project the
    # realizable (unquantized) RGB delta back through the identical band.
    # Never apply gain again, add new detail, change the structure, retry
    # inference, or lower the post-quantization acceptance gates.
    feasible = np.empty(original.shape, dtype=np.float32)
    trial = np.empty_like(original)
    for k in range(3):
        fine = project(generated[..., k].astype(np.float32) - original[..., k])
        feasible[..., k] = np.clip(original[..., k] + gain * fine, 0, 255) - original[..., k]
    history = []
    for iteration in range(1, 9):
        trial_clipped = 0
        for k in range(3):
            mixed = original[..., k] + project(feasible[..., k])
            trial_clipped += int(np.count_nonzero((mixed < 0) | (mixed > 255)))
            attainable = np.clip(mixed, 0, 255)
            feasible[..., k] = attainable - original[..., k]
            trial[..., k] = np.rint(attainable).astype(np.uint8)
        metrics = quantized_metrics(trial, trial_clipped)
        history.append(
            {
                "iteration": iteration,
                "band_energy_fraction": metrics["band_energy_fraction"],
                "luma_rms": metrics["luma_rms"],
                "clipped_channel_fraction": metrics["clipped_channel_fraction"],
            }
        )
        accepted = (
            metrics["band_energy_fraction"] >= 0.90
            and metrics["luma_rms"] >= 1.0
            and sum(v >= 0.5 for v in metrics["region_rms"]) >= 12
        )
        if accepted:
            metrics["gamut_projection"] = {
                "accepted": True,
                "initial": stats,
                "attempts": history,
            }
            return Image.fromarray(trial), metrics
        if metrics["luma_rms"] < 1.0:
            break
    # Keep the original failing output/metrics so the caller's unchanged gate
    # refuses acceptance. Report the bounded repair attempts for diagnosis.
    stats["gamut_projection"] = {"accepted": False, "attempts": history}
    return Image.fromarray(result), stats


def _rgb_file(path):
    with Image.open(path) as raw:
        if getattr(raw, "n_frames", 1) != 1 or raw.mode != "RGB" or "transparency" in raw.info:
            raise UpscaleError("Registered overscan inputs must be single opaque RGB images.")
        if raw.getexif().get(274, 1) != 1:
            raise UpscaleError("Register the oriented source first; no silent EXIF rotation.")
        return raw.copy()


def _save(image, path):
    if path.exists() or path.is_symlink():
        raise UpscaleError(f"Immutable artifact already exists: {path.name}.")
    return {
        "file": path.name,
        "sha256": save_image(image, path),
        "pixel_sha256": _image_digest(image),
        "size": list(image.size),
        "mode": image.mode,
    }


def _read_image(root, record, size):
    path = root / record["file"]
    if (
        path.parent != root
        or path.is_symlink()
        or not path.is_file()
        or sha256_file(path) != record["sha256"]
    ):
        raise UpscaleError("Overscan artifact hash/path mismatch; no replay.")
    image = _rgb_file(path)
    if (
        image.size != size
        or list(size) != record["size"]
        or record["mode"] != "RGB"
        or _image_digest(image) != record["pixel_sha256"]
    ):
        image.close()
        raise UpscaleError("Overscan artifact geometry/pixel digest mismatch.")
    return image


def _record(path, value):
    if path.exists() or path.is_symlink():
        raise UpscaleError(f"Immutable receipt already exists: {path.name}.")
    atomic_json(path, value)


def _json(path):
    if path.is_symlink() or not path.is_file():
        raise UpscaleError(f"Missing/unsafe receipt: {path.name}.")
    return json.loads(path.read_text(encoding="utf-8"))


def _native_structure(parent, geo, options, cache_dir, progress):
    from ..conditioning import ControlNetSelection

    size = tuple(geo.to_dict()["output_size"])
    work_size = _grid_size(parent.size, options.structure_edge)
    if progress:
        progress("Run exact CPU SPAN learned upscaler")
    with Upscaler(
        SPAN_MODEL,
        cache_dir=cache_dir,
        device="cpu",
        backend="onnx",
        precision="fp32",
        offline=True,
        strict_checksums=True,
    ) as up:
        base = up.upscale_image(parent, width=size[0], max_output_mp=options.max_output_mp)
        base_report = up.last_report
    recipe = options.structure_recipe()
    control_map_report = None
    with parent.resize(work_size, Image.Resampling.LANCZOS) as work:
        prepared = recipe["canny_blur_sigma"] > 0 or options.structure_guide is not None
        cfg = RefineOptions(
            prompt=options.structure_prompt,
            seed=options.seed,
            negative_prompt=recipe["negative_prompt"],
            strength=recipe["strength"],
            steps=recipe["steps"],
            guidance=recipe["guidance"],
            tile=max(64, ((max(work_size) + 7) // 8) * 8),
            overlap=0,
            color_match=False,
            controlnets=(
                ControlNetSelection(
                    "sd15-canny",
                    scale=recipe["control_scale"],
                    preprocessor="none" if prepared else "canny",
                    canny_low=recipe["canny_low"],
                    canny_high=recipe["canny_high"],
                ),
            ),
        )
        with Refiner(
            "sd15-tile",
            options=cfg,
            cache_dir=cache_dir,
            offline=True,
            strict_checksums=True,
            device=options.device,
            precision="fp16",
            offload="sequential",
            scheduler="ddim",
        ) as ref:
            if progress:
                progress("Run one whole-field SD1.5 Canny ControlNet structure pass")
            if prepared:
                guide, control_map_report = _structure_control_map(work, geo, options, return_report=True)
                with guide:
                    global_image = ref.refine_image(work, control_images=(guide,))
            else:
                global_image = ref.refine_image(work)
            structure_report = ref.last_report
            if control_map_report is not None:
                controls = structure_report.get("conditioning", {}).get("controls", [])
                pin = control_map_report["combined_control_pixel_sha256"]
                if (
                    len(controls) != 1
                    or controls[0].get("source") != "provided"
                    or controls[0].get("input_pixel_sha256") != pin
                    or controls[0].get("prepared_pixel_sha256") != pin
                ):
                    raise UpscaleError(
                        "Native structure did not consume the exact registered prepared contour."
                    )
    if progress:
        progress("Run exact CPU SPAN learned upscaler")
    with Upscaler(
        SPAN_MODEL,
        cache_dir=cache_dir,
        device="cpu",
        backend="onnx",
        precision="fp32",
        offline=True,
        strict_checksums=True,
    ) as up:
        with global_image:
            target = up.upscale_image(global_image, width=size[0], max_output_mp=options.max_output_mp)
        target_report = up.last_report
    if target.size != size:
        corrected = target.resize(size, Image.Resampling.LANCZOS)
        target.close()
        target = corrected
    for report in (base_report, target_report):
        if (
            report["weight_sha256"] != SPAN_SHA256
            or report["device"] != "cpu"
            or report["model_id"] != SPAN_MODEL
        ):
            raise UpscaleError("Exact CPU SPAN learned transport is required, no model fallback.")
    metric = structure_report["metrics"]
    expected_steps = int(recipe["steps"] * recipe["strength"])
    if (
        metric["tile_count"] != 1
        or metric["executed_denoising_steps"] != expected_steps
        or metric["tiles"][0].get("controlnet_forward_calls") != expected_steps
    ):
        raise UpscaleError(
            "Whole-field Canny native structure did not execute the exact planned steps/forwards."
        )
    components = structure_report["components"]
    matches = [
        f
        for component in components
        if component.get("repo_id") == "lllyasviel/control_v11p_sd15_canny"
        for f in component.get("files", [])
        if f.get("sha256") == CANNY_SHA256
    ]
    if len(matches) != 1 or not all(
        f.get("content_address_verified") for component in components for f in component.get("files", [])
    ):
        raise UpscaleError("Canny and SD1.5 component identity is not the verified native recipe.")
    if progress:
        progress("Register full-world inherited detail using bidirectional optical flow")
    with base, target:
        transported, flow_report = transport_structure(base, target, flow_edge=options.flow_edge)
        if min(flow_report["bidirectional_consistency"]) < 0.75:
            transported.close()
            raise UpscaleError("Global registered structure failed the bidirectional flow gate.")
    return transported, {
        "kind": "whole-field-sd15-canny-registered-transport",
        "parent_baseline": base_report,
        "whole_field": structure_report,
        "generated_upscale": target_report,
        "flow": flow_report,
        **({"prepared_control_map": control_map_report} if control_map_report is not None else {}),
    }


def _native_turbo_structure(parent, geo, options, turbo_root, cache_dir, progress):
    """Whole-field native Turbo then same learned full-world transport as Canny."""
    from .native_turbo import NativeTurbo

    size = tuple(geo.to_dict()["output_size"])
    work_size = _grid_size(parent.size, options.structure_edge)
    recipe = options.structure_recipe()
    backend = NativeTurbo(
        turbo_root,
        device=options.device,
        offload=options.turbo_offload,
        prompt=options.structure_prompt,
        prompt_weight=recipe["prompt_weight"],
        progress=progress,
    )
    try:
        with parent.resize(work_size, Image.Resampling.LANCZOS) as work:
            generated, report = backend.predict(
                work,
                seed=options.seed,
                strength=recipe["strength"],
                steps=recipe["steps"],
            )
    finally:
        backend.close()
    with (
        generated,
        Upscaler(
            SPAN_MODEL,
            cache_dir=cache_dir,
            device="cpu",
            backend="onnx",
            precision="fp32",
            offline=True,
            strict_checksums=True,
        ) as up,
    ):
        base = up.upscale_image(parent, width=size[0], max_output_mp=options.max_output_mp)
        base_report = up.last_report
        target = up.upscale_image(generated, width=size[0], max_output_mp=options.max_output_mp)
        target_report = up.last_report
    if target.size != size:
        corrected = target.resize(size, Image.Resampling.LANCZOS)
        target.close()
        target = corrected
    with base, target:
        for rec in (base_report, target_report):
            if rec["weight_sha256"] != SPAN_SHA256 or rec["device"] != "cpu" or rec["model_id"] != SPAN_MODEL:
                raise UpscaleError("Exact CPU SPAN learned transport is required.")
        transported, flow = transport_structure(base, target, flow_edge=options.flow_edge)
    if min(flow["bidirectional_consistency"]) < 0.75:
        transported.close()
        raise UpscaleError("Global registered structure failed the bidirectional flow gate.")
    return transported, {
        "kind": "whole-field-sd-turbo-registered-transport",
        "parent_baseline": base_report,
        "whole_field": report,
        "generated_upscale": target_report,
        "flow": flow,
    }


def _tile_rows(size, options):
    w, h = size
    return [
        {
            "index": i,
            "x": x,
            "y": y,
            "width": min(options.detail_tile, w - x),
            "height": min(options.detail_tile, h - y),
            "seed": tile_seed(options.seed, x, y),
        }
        for i, (y, x) in enumerate(
            (y, x)
            for y in positions(h, options.detail_tile, options.detail_overlap)
            for x in positions(w, options.detail_tile, options.detail_overlap)
        )
    ]


def _tile_input(structure, row):
    x, y, w, h = (row[k] for k in ("x", "y", "width", "height"))
    with structure.crop((x, y, x + w, y + h)) as core:
        return Image.fromarray(
            np.pad(
                np.asarray(core),
                (
                    (0, max(64, (h + 7) // 8 * 8) - h),
                    (0, max(64, (w + 7) // 8 * 8) - w),
                    (0, 0),
                ),
                mode="edge",
            )
        )


def _verified_tile(root, row, structure, plan_sha, inventory, *, native_config=False):
    name = f"{row['index']:05d}"
    intent_path, receipt_path, image_path = (
        root / (name + s) for s in (".intent.json", ".receipt.json", ".png")
    )
    with _tile_input(structure, row) as tile:
        intent = {
            "schema": SCHEMA,
            "plan_sha256": plan_sha,
            "tile": row,
            "input_pixel_sha256": _image_digest(tile),
            "input_size": list(tile.size),
        }
    if not any(p.exists() or p.is_symlink() for p in (intent_path, receipt_path, image_path)):
        return intent, None
    if _json(intent_path) != intent:
        raise UpscaleError("Tile intent differs from the frozen source or plan.")
    receipt = _json(receipt_path)
    if (
        receipt.get("intent_sha256") != digest(intent)
        or receipt.get("plan_sha256") != plan_sha
        or receipt.get("artifact", {}).get("file") != image_path.name
    ):
        raise UpscaleError("Tile terminal does not bind the native intent.")
    report = receipt["report"]
    if (
        report.get("model") != inventory
        or report.get("kind") != "sd-turbo-img2img-native"
        or report.get("executed_denoising_steps") != 1
        or report.get("timesteps") != [499.0]
        or not native_checker_receipt_valid(report)
        or native_config
        and report.get("native_config") != "published-unchanged"
    ):
        raise UpscaleError("Tile native receipt is incomplete or incompatible.")
    with _read_image(root, receipt["artifact"], (row["width"], row["height"])):
        pass
    return intent, receipt


@bitmap_job("overscan_layer")
def run_overscan_layer(
    parent_path,
    workspace,
    geometry: OverscanGeometry,
    options: OverscanOptions,
    *,
    turbo_root,
    cache_dir=None,
    resume=False,
    max_new_tiles=None,
    progress: Callable[[str], None] | None = None,
):
    """Generate one registered layer from the previous accepted unblended nominal RGB.

    Only verified completed tile receipts are reused. An unmatched native intent
    is preserved and fails closed (no silent replay). The caller may deliberately
    bound the number of new tiles and resume in a fresh process.
    """
    notice = OverscanProgress()
    notice.emit("Preparing registered overscan layer")
    try:
        result = _run_overscan_layer(
            parent_path,
            workspace,
            geometry,
            options,
            turbo_root=turbo_root,
            cache_dir=cache_dir,
            resume=resume,
            max_new_tiles=max_new_tiles,
            progress=progress,
            notice=notice,
        )
    except KeyboardInterrupt:
        notice.emit(
            "Overscan invocation cancelled; no new accepted layer reported",
            state="cancelled",
        )
        raise
    except Exception:
        notice.emit("Overscan invocation failed; no new accepted layer reported", state="failed")
        raise
    if result["status"] == "incomplete":
        notice.emit(
            f"Checkpoint saved: {result['completed_tiles']}/{result['total_tiles']} tiles; layer incomplete",
            state="completed",
        )
    else:
        notice.emit(
            "Registered nominal crop accepted"
            if notice.produced
            else "Existing accepted nominal crop verified; no regeneration",
            state="completed",
        )
    return result


def _run_overscan_layer(
    parent_path,
    workspace,
    geometry,
    options,
    *,
    turbo_root,
    cache_dir,
    resume,
    max_new_tiles,
    progress,
    notice,
):
    options.validate(geometry)
    if max_new_tiles is not None and (type(max_new_tiles) is not int or max_new_tiles < 1):
        raise UpscaleError("max_new_tiles must be a positive integer.")
    parent_path = Path(parent_path).expanduser().resolve(strict=True)
    workspace = Path(workspace).expanduser().absolute()
    turbo_root = Path(turbo_root).expanduser().resolve(strict=True)
    if (
        workspace.is_symlink()
        or parent_path.is_relative_to(workspace.resolve())
        or turbo_root.is_relative_to(workspace.resolve())
    ):
        raise UpscaleError("Workspace must not contain an input or model.")
    workspace.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=workspace.parent) as tmp:
        p = Path(tmp) / "probe"
        p.write_bytes(b"overscan")
        q = p.with_name("renamed")
        p.rename(q)
        if q.read_bytes() != b"overscan":
            raise UpscaleError("Workspace preflight readback failed.")
        q.unlink()
    if workspace.exists() and not resume:
        raise UpscaleError("Workspace exists; use explicit resume or a new workspace.")
    if resume and not workspace.is_dir():
        raise UpscaleError("Resume requires an existing workspace.")
    workspace.mkdir(exist_ok=resume)
    geo = geometry.to_dict()
    size = tuple(geo["output_size"])
    with (
        FileLock(str(workspace / "overscan.lock"), timeout=0),
        _rgb_file(parent_path) as parent,
    ):
        if parent.size != geometry.nominal_size:
            raise UpscaleError("Parent must be exact accepted nominal size.")
        identity = turbo_identity(turbo_root, progress)
        plan = {
            "schema": SCHEMA,
            "software_version": __version__,
            "geometry": geo,
            "options": options.receipt_options(),
            "parent": {
                "file_sha256": sha256_file(parent_path),
                "pixel_sha256": _image_digest(parent),
            },
            "turbo": identity,
            "structure": {
                "span_model": SPAN_MODEL,
                "span_sha256": SPAN_SHA256,
                "canny_sha256": CANNY_SHA256,
                "runtime_versions": runtime_versions(),
                "working_size": list(_grid_size(parent.size, options.structure_edge)),
            },
            "tiles": _tile_rows(size, options),
        }
        use_native_turbo = options.structure_backend == "sd-turbo-img2img"
        if use_native_turbo:
            plan["structure"].pop("canny_sha256")
            plan["structure"].update(
                backend="sd-turbo-img2img",
                model=identity,
                native_config="published-unchanged",
            )
        plan_sha = digest(plan)
        plan_path = workspace / "plan.json"
        if resume:
            if _json(plan_path) != plan:
                raise UpscaleError("Workspace plan/source/model/settings changed; no replay.")
        else:
            _record(plan_path, plan)
        intent = {"schema": SCHEMA, "plan_sha256": plan_sha, "parent": plan["parent"]}
        ip, rp = (
            workspace / "structure.intent.json",
            workspace / "structure.receipt.json",
        )
        if any(p.exists() or p.is_symlink() for p in (ip, rp, workspace / "structure.png")):
            if _json(ip) != intent:
                raise UpscaleError("Whole-field intent mismatch.")
            receipt = _json(rp)
            if (
                receipt.get("intent_sha256") != digest(intent)
                or receipt.get("artifact", {}).get("file") != "structure.png"
            ):
                raise UpscaleError("Whole-field native receipt mismatch.")
        else:
            _record(ip, intent)
            notice.emit(
                "Generating whole-field native Turbo structure"
                if use_native_turbo
                else "Generating whole-field ControlNet structure"
            )
            with suppress_intermediate_bitmaps():
                transformed, report = (
                    _native_turbo_structure(parent, geometry, options, turbo_root, cache_dir, progress)
                    if use_native_turbo
                    else _native_structure(parent, geometry, options, cache_dir, progress)
                )
            with transformed:
                if transformed.size != size or transformed.mode != "RGB":
                    raise UpscaleError("Whole-field stage returned invalid geometry.")
                receipt = {
                    "intent_sha256": digest(intent),
                    "artifact": _save(transformed, workspace / "structure.png"),
                    "report": report,
                }
            _record(rp, receipt)
        expected_kind = (
            "whole-field-sd-turbo-registered-transport"
            if use_native_turbo
            else "whole-field-sd15-canny-registered-transport"
        )
        if use_native_turbo:
            whole = receipt["report"].get("whole_field", {})
            recipe = options.structure_recipe()
            if (
                whole.get("model") != identity
                or whole.get("native_config") != "published-unchanged"
                or not native_checker_receipt_valid(whole)
                or whole.get("configured_steps") != recipe["steps"]
                or whole.get("prompt_sha256")
                != hashlib.sha256(options.structure_prompt.encode("utf-8")).hexdigest()
                or whole.get("prompt_weight") != recipe["prompt_weight"]
                or whole.get("strength") != recipe["strength"]
                or whole.get("guidance") != 0
                or whole.get("executed_denoising_steps") != int(recipe["steps"] * recipe["strength"])
            ):
                raise UpscaleError("Native Turbo structure receipt differs from explicit recipe.")
        if receipt["report"].get("kind") != expected_kind:
            raise UpscaleError("Whole-field native report absent.")
        tiles_root = workspace / "tiles"
        tiles_root.mkdir(exist_ok=True)
        if tiles_root.is_symlink():
            raise UpscaleError("Unsafe tile directory.")
        with _read_image(workspace, receipt["artifact"], size) as structure:
            rows = plan["tiles"]
            notice.tiles(0, len(rows))
            matches = []
            backend = None
            new_count = 0
            try:
                for row in rows:
                    ti, tr = _verified_tile(
                        tiles_root,
                        row,
                        structure,
                        plan_sha,
                        identity,
                        native_config=use_native_turbo,
                    )
                    if tr is None and (max_new_tiles is None or new_count < max_new_tiles):
                        if backend is None:
                            if use_native_turbo:
                                from .native_turbo import NativeTurbo

                                detail_backend = NativeTurbo
                            else:
                                detail_backend = TurboDetail
                            backend = detail_backend(
                                turbo_root,
                                device=options.device,
                                offload=options.turbo_offload,
                                prompt=options.detail_prompt,
                                prompt_weight=options.detail_prompt_weight,
                                progress=progress,
                            )
                        if progress:
                            progress(f"Native SD-Turbo detail tile {row['index'] + 1}/{len(rows)}")
                        stem = tiles_root / f"{row['index']:05d}"
                        _record(stem.with_suffix(".intent.json"), ti)
                        with _tile_input(structure, row) as source:
                            generated, native = backend.predict(source, seed=row["seed"])
                            with generated:
                                if generated.size != source.size or generated.mode != "RGB":
                                    raise UpscaleError("Native SD-Turbo produced invalid geometry.")
                                with generated.crop((0, 0, row["width"], row["height"])) as core:
                                    artifact = _save(core, stem.with_suffix(".png"))
                        tr = {
                            "schema": SCHEMA,
                            "plan_sha256": plan_sha,
                            "intent_sha256": digest(ti),
                            "artifact": artifact,
                            "report": native,
                        }
                        _record(stem.with_suffix(".receipt.json"), tr)
                        _, tr = _verified_tile(
                            tiles_root,
                            row,
                            structure,
                            plan_sha,
                            identity,
                            native_config=use_native_turbo,
                        )
                        new_count += 1
                    if tr is not None:
                        matches.append((row, tr))
                        notice.tiles(len(matches), len(rows))
            finally:
                if backend is not None:
                    backend.close()
            if len(matches) != len(rows):
                return {
                    "status": "incomplete",
                    "plan_sha256": plan_sha,
                    "completed_tiles": len(matches),
                    "total_tiles": len(rows),
                    "geometry": geo,
                }
            final_path = workspace / "final.json"
            structure_sha = digest(receipt)
            tile_receipts = [digest(tr) for _, tr in matches]
            if final_path.exists() or final_path.is_symlink():
                result = _json(final_path)
                if (
                    result.get("schema") != SCHEMA
                    or result.get("parent") != plan["parent"]
                    or result.get("plan_sha256") != plan_sha
                    or result.get("geometry") != geo
                    or result.get("structure_receipt_sha256") != structure_sha
                    or result.get("tile_receipts_sha256") != tile_receipts
                    or result.get("status") != "accepted"
                    or result.get("full", {}).get("file") != "full.png"
                    or result.get("nominal", {}).get("file") != "nominal.png"
                ):
                    raise UpscaleError("Final artifact lineage mismatch.")
                with (
                    _read_image(workspace, result["full"], size) as full,
                    _read_image(workspace, result["nominal"], geometry.nominal_size) as nominal,
                    full.crop(geo["nominal_crop"]) as crop,
                ):
                    if _image_digest(crop) != _image_digest(nominal):
                        raise UpscaleError("Nominal crop no longer equals registered full layer.")
                return result
            if any((workspace / name).exists() for name in ("full.png", "nominal.png")):
                raise UpscaleError("Incomplete final publication; preserve artifacts, no overwrite.")
            notice.emit("Assembling verified tiles and checking high-frequency detail")
            if progress:
                progress(
                    "Assemble verified overlapping tiles and transfer only the registered high-frequency band"
                )
            w, h = size
            acc = np.zeros((h, w, 3), np.float32)
            weights = np.zeros((h, w), np.float32)
            for row, tr in matches:
                x, y, cw, ch = (row[k] for k in ("x", "y", "width", "height"))
                weight = (
                    _weight(ch, y, h, options.detail_overlap)[:, None]
                    * _weight(cw, x, w, options.detail_overlap)[None, :]
                )
                with _read_image(tiles_root, tr["artifact"], (cw, ch)) as tile:
                    acc[y : y + ch, x : x + cw] += np.asarray(tile, np.float32) * weight[..., None]
                weights[y : y + ch, x : x + cw] += weight
            if np.any(weights <= 0):
                raise UpscaleError("Uncovered output pixels in detail grid.")
            acc /= weights[..., None]
            with Image.fromarray(np.rint(np.clip(acc, 0, 255)).astype(np.uint8)) as blended:
                del acc, weights
                full, qa = band_limited_detail(
                    structure,
                    blended,
                    nominal_size=geometry.nominal_size,
                    gain=options.detail_gain,
                )
            with full:
                if qa["band_energy_fraction"] < 0.90 or sum(v >= 0.5 for v in qa["region_rms"]) < 12:
                    raise UpscaleError(
                        "High-band detail fails energy or regional coverage gate; not accepted."
                    )
                full_artifact = _save(full, workspace / "full.png")
                with full.crop(geo["nominal_crop"]) as crop:
                    nominal_artifact = _save(crop, workspace / "nominal.png")
                result = {
                    "schema": SCHEMA,
                    "status": "accepted",
                    "plan_sha256": plan_sha,
                    "geometry": geo,
                    "parent": plan["parent"],
                    "structure_receipt_sha256": structure_sha,
                    "tile_receipts_sha256": tile_receipts,
                    "completed_tiles": len(matches),
                    "total_tiles": len(rows),
                    "full": full_artifact,
                    "nominal": nominal_artifact,
                    "detail_qa": qa,
                    "warning": "Generative detail is plausible synthesis, not recovered ground truth.",
                }
                _record(final_path, result)
                notice.accepted_bitmap(full, geo["nominal_crop"])
                return result
