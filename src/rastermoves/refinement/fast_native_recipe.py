"""Named fast native generation recipe and bounded full-resolution tile stage.

Planning never loads a model. Native stage calls need a supplied pinned
NativeTurbo provider, actual registered input tiles and live admission guard.
Nothing here declares an artistic or temporal pass.
"""

from __future__ import annotations

import hashlib
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from filelock import FileLock
from PIL import Image

from ..downloads import sha256_file
from ..errors import UpscaleError
from ..native_checker_receipt import native_checker_receipt_valid
from .api import digest
from .disk_backed_field import (
    ASSEMBLY_PROFILE,
    ASSEMBLY_STRIPE_ROWS,
    COLS,
    OVERLAP,
    ROWS,
    TILE,
    _newmap,
    overlap_assemble_quantized,
    req,
    tile_plan,
)
from .overscan import OverscanGeometry, _image_digest, _json, _read_image, _record, _save

LEGACY_PROFILE = "raised-cosine-2beat-native-detail-v1"
PROFILE = "raised-cosine-2beat-native-detail-swept-pan-v2"
CAMERA_PROFILE = "raised-cosine-2beat-smooth-pan-v2"


def _is_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


STRUCTURE = (0.05, 0.15, 0.25, 0.375, 0.50, 0.625, 0.75)
NATIVE_STRENGTH = (0.2, 0.2, 0.25, 0.375, 0.5, 0.625, 0.75)
NATIVE_STEPS = (5, 5, 4, 8, 4, 8, 4)
NATIVE_TIMESTEPS = (
    (199.0,),
    (199.0,),
    (249.0,),
    (374.0, 249.0, 124.0),
    (499.0, 249.0),
    (624.0, 499.0, 374.0, 249.0, 124.0),
    (749.0, 499.0, 249.0),
)
DETAIL_WEIGHTS = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.75)
SPAN_SHA256 = "7478c40953a5902efd785ef1fe8e07a8bb7e7ee9b1977273550813ceefae6348"


def fast_native_depth_recipe(depth, *, overrides=None, profile=PROFILE):
    """Exact original native ramp, static low-strength mapping, no scene prompt default."""
    req(type(depth) is int and 1 <= depth <= 40, "Expected depth 1..40")
    req(profile in (PROFILE, LEGACY_PROFILE), "Unknown native fast profile")
    i = min(depth - 1, 6)
    result = {
        "profile": profile,
        "camera_profile": CAMERA_PROFILE if profile == PROFILE else "raised-cosine-2beat-v1",
        "display_profile": "historic-parent-matched-registered-target-taper-v2",
        "target_policy": "detail-following-unless-authored-or-locked",
        "depth": depth,
        "structure": {
            "requested_strength": STRUCTURE[i],
            "strength": NATIVE_STRENGTH[i],
            "steps": NATIVE_STEPS[i],
            "timesteps": list(NATIVE_TIMESTEPS[i]),
            "static_source_residual_weight": STRUCTURE[i] / NATIVE_STRENGTH[i],
            "prompt_weight": 1.0,
            "guidance": 0.0,
        },
        "detail": {
            "strength": 0.5,
            "steps": 2,
            "timesteps": [499.0],
            "prompt_weight": DETAIL_WEIGHTS[i],
            "guidance": 0.0,
            "band_gain": 1.35,
            "band": [0.25, 0.4],
        },
        "structure_backend": "sd-turbo-img2img",
        "detail_backend": "sd-turbo-img2img",
        "native_config": "published-unchanged",
        "linear_world_overscan": 2,
        "composite_supersample": 2,
        "tile": TILE,
        "minimum_overlap": OVERLAP,
        "learned_parent": {
            "model": "4x-SPANkendata",
            "weight_sha256": SPAN_SHA256,
            "device": "cpu",
            "tile": 192,
            "overlap": 20,
            "context": 16,
        },
        "structure_scope": "actual-full-resolution-native-tiles",
        "guide_role": "optional registered semantic conditioning only",
        "requires_actual_review": True,
    }
    if profile == PROFILE:
        result["camera_target_policy"] = {
            "preferred": "independent-time-quintic-v1", "window_seconds": 37 / 60,
            "plan_real_swept_coverage_before_final_inference": True,
            "verified_reuse": ["verified-wide-time-quintic-reuse-v1", "verified-bounded-depth-hermite-reuse-v1"],
            "explicit_visual_review": True, "no_legacy_fallback": True,
        }
    if overrides:
        req(
            isinstance(overrides, dict) and set(overrides) <= {"structure", "detail"},
            "Only explicit scoped stage overrides",
        )
        for stage, changes in overrides.items():
            req(
                isinstance(changes, dict) and set(changes) <= set(result[stage]),
                "Unknown explicit stage setting",
            )
            result[stage] = {**result[stage], **changes}
        result["explicit_overrides"] = overrides
    for stage in ("structure", "detail"):
        row = result[stage]
        req(
            type(row["steps"]) is int
            and row["steps"] >= 1
            and 0 < row["strength"] <= 1
            and 0 < row["prompt_weight"] <= 1
            and row["guidance"] == 0
            and len(row["timesteps"]) == int(row["steps"] * row["strength"]) >= 1
            and all(math.isfinite(v) for v in row["timesteps"])
            and all(a > b for a, b in zip(row["timesteps"], row["timesteps"][1:])),
            "Invalid stage native scheduler recipe",
        )
    req(
        0 < result["structure"]["static_source_residual_weight"] <= 1
        and 0 < result["detail"]["band_gain"] <= 4
        and result["detail"]["band"] == [0.25, 0.4],
        "Invalid static residual or unsupported spectral band",
    )
    return result



def validate_swept_field_receipt(geometry, depth, receipt):
    """Bind a FrameRudiments geometry-only camera sweep to the exact native field."""
    req(isinstance(receipt, dict) and receipt.get("schema") == "framerudiments.smooth-fast-pan-sweep/1"
        and receipt.get("geometry_only") is True
        and receipt.get("camera", {}).get("profile") == CAMERA_PROFILE
        and type(receipt.get("dense_samples_per_frame")) is int and receipt["dense_samples_per_frame"] >= 100
        and receipt.get("exposure_samples", 0) > 0 and receipt.get("dense_samples", 0) > 0
        and receipt.get("receipt_sha256") == digest({k:v for k,v in receipt.items() if k != "receipt_sha256"}),
        "Exact camera-first sweep geometry receipt required")
    fields = receipt.get("fields", [])
    req(depth < len(fields), "Swept receipt has no actual depth")
    field = fields[depth]
    req(field["ordinal"] == depth and field["zoom"] == geometry["zoom"]
        and field["required_full_bounds"] == geometry["full_bounds"]
        and field["required_output_size"] == geometry["output_size"]
        and field["required_nominal_crop"] == geometry["nominal_crop"],
        "Native field must match exact camera-first swept geometry")


@dataclass(frozen=True)
class SweptNativeFieldGeometry:
    """Actual expanded registered field, preserving nominal resolution and parent density.

    The base may be centered or adaptive. Parent is the accepted registered full
    image, not a fabricated padded nominal crop. Native generation providers
    must read the exact integer parent_source_crop, bound to parent_sha256.
    """
    base: OverscanGeometry
    extension_pixels_ltrb: tuple[int, int, int, int]
    parent_source_bounds: tuple[float, float, float, float]
    parent_source_size: tuple[int, int]
    registered_full_bounds: tuple[float, float, float, float] | None = None

    def validate(self):
        self.to_dict()
        return self

    def to_dict(self):
        g = self.base.to_dict()
        left, top, right, bottom = self.extension_pixels_ltrb
        req(all(type(x) is int and x >= 0 and x % 2 == 0 for x in (left,top,right,bottom)),
            "Swept expansions must be parent-pixel aligned")
        x,y,w,h = g["full_bounds"]
        dw,dh = g["output_size"]
        px,py = dw/w,dh/h
        sx0,sy0 = x-left/px,y-top/py
        full = [sx0,sy0,(x+w+right/px)-sx0,(y+h+bottom/py)-sy0]
        if self.registered_full_bounds is not None:
            canonical = list(self.registered_full_bounds)
            req(len(canonical) == 4 and all(math.isfinite(v) for v in canonical)
                and all(abs(a-b) <= 2*max(math.ulp(a),math.ulp(b)) for a,b in zip(full,canonical,strict=True)),
                "Canonical swept bounds are not the same native grid")
            full=canonical
        size = [dw+left+right,dh+top+bottom]
        sx,sy,sw,sh = self.parent_source_bounds
        pw,ph = self.parent_source_size
        req(all(math.isfinite(v) for v in self.parent_source_bounds) and sw > 0 and sh > 0
            and all(type(n) is int and n > 0 for n in (pw,ph)),
            "Actual registered parent source geometry required")
        actual = ((full[0]-sx)*pw/sw,(full[1]-sy)*ph/sh,
                  (full[0]+full[2]-sx)*pw/sw,(full[1]+full[3]-sy)*ph/sh)
        box = tuple(round(v) for v in actual)
        req(all(math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-7) for a,b in zip(actual,box,strict=True))
            and 0 <= box[0] < box[2] <= pw and 0 <= box[1] < box[3] <= ph
            and size == [2*(box[2]-box[0]),2*(box[3]-box[1])],
            "Expanded native field lacks exact real parent source coverage")
        crop = g["nominal_crop"]
        return {**g, "full_bounds": full, "output_size": size,
                "nominal_crop": [crop[0]+left,crop[1]+top,crop[2]+left,crop[3]+top],
                "extension_pixels_ltrb": list(self.extension_pixels_ltrb),
                "parent_source_bounds": list(self.parent_source_bounds),
                "parent_source_size": list(self.parent_source_size),
                "parent_source_crop": list(box),
                "swept_registered_geometry": True}


def plan_native_fast_field(
    geometry,
    depth,
    *,
    structure_prompt,
    detail_prompt,
    parent_sha256,
    model_identity,
    structure_seed,
    detail_seed,
    max_disk_bytes,
    max_working_bytes,
    guide=None,
    overrides=None,
    profile=PROFILE,
    sweep_receipt=None,
):
    """Actual disk-backed full native field plan; monolithic 64MP gate unchanged."""
    geometry.validate()
    geo = geometry.to_dict()
    w, h = geo["output_size"]
    recipe = fast_native_depth_recipe(depth, overrides=overrides, profile=profile)
    if sweep_receipt is not None:
        req(profile == PROFILE, "Swept camera receipt requires the new native profile")
        validate_swept_field_receipt(geo, depth, sweep_receipt)
    if isinstance(geometry, SweptNativeFieldGeometry):
        req(profile == PROFILE and sweep_receipt is not None,
            "Expanded native field requires explicit camera-first sweep receipt")
    xs, ys, error = tile_plan(w, h)
    count = len(xs) * len(ys)
    req(
        all(
            isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)
            for x in [parent_sha256]
        ),
        "Exact accepted parent source SHA required",
    )
    req(
        isinstance(model_identity, dict) and bool(model_identity),
        "Exact supplied native model identity required",
    )
    req(
        all(isinstance(x, str) and x.strip() for x in (structure_prompt, detail_prompt)),
        "Caller-authored prompts required",
    )
    req(
        all(type(x) is int and 0 <= x < 2**63 - count for x in (structure_seed, detail_seed)),
        "Explicit disjoint stage seeds required",
    )
    req(
        abs(structure_seed - detail_seed) >= count, "Native structure and detail seed ranges must not overlap"
    )
    if guide is not None:
        req(
            isinstance(guide, dict)
            and set(guide) == {"guide_sha256", "baseline_sha256", "full_bounds"}
            and list(guide["full_bounds"]) == list(geo["full_bounds"])
            and all(
                isinstance(guide[k], str)
                and len(guide[k]) == 64
                and all(c in "0123456789abcdef" for c in guide[k])
                for k in ("guide_sha256", "baseline_sha256")
            ),
            "Optional preview guide must bind real same-world field and baseline",
        )
    # Budget intentionally conservative: actual raw tile artifacts for both stages,
    # conservative legacy disk reserve (including three float RGB accumulators),
    # six full RGB maps, one padded complex128 FFT,
    # one projected float64 plane, atomic full-file write headroom.
    pixels = w * h
    tile_bytes = TILE * TILE * 3
    fft = 16 * (h + 128) * ((w + 128) // 2 + 1)
    disk = count * 5 * (tile_bytes + 1048576) + pixels * (36 + 18 + 8 + 6) + fft + 256 * 1024**2
    # Host working-array bound, not CUDA/overall process residency guarantee.
    working = (
        max(
            ROWS * (w + 128) * 64,
            COLS * (h + 128) * 96,
            16_000_000 * 3 * 4,
            min(h, ASSEMBLY_STRIPE_ROWS) * w * 3 * 4 * 3,
        )
        + 256 * 1024**2
    )
    req(
        type(max_disk_bytes) is int
        and type(max_working_bytes) is int
        and max_disk_bytes >= disk
        and max_working_bytes >= working,
        "Explicit disk/working-array budget below conservative actual tile/FFT bound",
    )
    tiles = [
        {"index": iy * len(xs) + ix, "rect": [x, y, x + TILE, y + TILE]}
        for iy, y in enumerate(ys)
        for ix, x in enumerate(xs)
    ]
    return {
        "schema": "rastermoves.fast-native-full-field/1",
        "geometry": geo,
        "recipe": recipe,
        **({"camera_sweep_receipt_sha256": sweep_receipt["receipt_sha256"] if sweep_receipt else None,
            "camera_sweep_preflight": "planned" if sweep_receipt else "required-before-final-inference"}
           if profile == PROFILE else {}),
        "parent_sha256": parent_sha256,
        "model_identity": model_identity,
        "guide": guide,
        "prompts": {"structure": structure_prompt, "detail": detail_prompt},
        "seeds": {"structure": structure_seed, "detail": detail_seed},
        "tiles": tiles,
        "coverage_max_error": error,
        "tile_count": count,
        "resources": {
            "required_disk_bytes": disk,
            "required_working_array_bytes": working,
            "max_disk_bytes": max_disk_bytes,
            "max_working_bytes": max_working_bytes,
            "requires_live_gpu_memory_disk_admission": True,
        },
        "geometry_only": True,
        "accepted": False,
    }


def structure_condition_tile(learned_baseline, rect, full_size, *, guide=None, guide_baseline=None):
    """Global same-world semantic residual adjunct, never substituted for native structure."""
    x, y, right, bottom = rect
    req(
        learned_baseline.mode == "RGB" and learned_baseline.size == (right - x, bottom - y),
        "Actual learned native tile required",
    )
    if guide is None and guide_baseline is None:
        return learned_baseline.copy()
    req(
        guide is not None
        and guide_baseline is not None
        and guide.mode == guide_baseline.mode == "RGB"
        and guide.size == guide_baseline.size,
        "Exact same-world guide pair",
    )
    w, h = full_size
    req(0 <= x < right <= w and 0 <= y < bottom <= h, "Tile outside world")
    gw, gh = guide.size
    box = (x * gw / w, y * gh / h, right * gw / w, bottom * gh / h)
    with (
        guide.resize(learned_baseline.size, Image.Resampling.LANCZOS, box=box) as g,
        guide_baseline.resize(learned_baseline.size, Image.Resampling.LANCZOS, box=box) as b,
    ):
        return Image.fromarray(
            np.uint8(
                np.rint(
                    np.clip(
                        np.asarray(learned_baseline, np.float32)
                        + np.asarray(g, np.float32)
                        - np.asarray(b, np.float32),
                        0,
                        255,
                    )
                )
            )
        )


def apply_structure_residual(condition, native, path, *, weight):
    """Whole-field static source change from actual new native tile assembly."""
    req(
        condition.shape == native.shape
        and condition.ndim == 3
        and condition.shape[-1] == 3
        and 0 < weight <= 1,
        "Exact same-world condition/native field and explicit weight required",
    )
    out = _newmap(path, np.uint8, condition.shape)
    for y in range(0, condition.shape[0], ROWS):
        c = np.asarray(condition[y : y + ROWS], np.float32)
        n = np.asarray(native[y : y + ROWS], np.float32)
        out[y : y + ROWS] = np.uint8(np.rint(np.clip(c + weight * (n - c), 0, 255)))
    out.flush()
    return out


def run_native_tile_batch(
    plan, stage, workspace, load_condition, backend, guard, *, max_new_tiles, structure_review=None
):
    """One bounded actual native stage. Caller owns resource and manual acceptance.

    load_condition(row) returns (actual full native RGB tile, evidence dict)
    from exact learned parent+optional guide for structure, or actual reviewed
    assembled structure for detail. No resize or downscale here. A durable
    unmatched intent is an explicit stop; accepted receipts can be read only.
    """
    req(
        plan.get("schema") == "rastermoves.fast-native-full-field/1" and stage in ("structure", "detail"),
        "Exact native tiled plan/stage required",
    )
    if plan["recipe"]["profile"] == PROFILE:
        req(plan.get("camera_sweep_preflight") == "planned" and _is_sha(plan.get("camera_sweep_receipt_sha256")),
            "New native fast inference requires the exact planned camera-first sweep before dispatch")
    req(
        type(max_new_tiles) is int and max_new_tiles > 0 and callable(guard),
        "Bounded tile dispatch and live guard required",
    )
    req(
        getattr(backend, "inventory", None) == plan["model_identity"],
        "Pinned native backend identity differs",
    )
    if stage == "detail":
        req(
            isinstance(structure_review, dict)
            and structure_review.get("accepted") is True
            and structure_review.get("plan_sha256") == digest(plan)
            and isinstance(structure_review.get("receipt_sha256"), str)
            and len(structure_review["receipt_sha256"]) == 64,
            "Detail requires exact actual structure and visual review receipt",
        )
        review_path = Path(structure_review.get("receipt_path", ""))
        req(
            review_path.is_file()
            and not review_path.is_symlink()
            and sha256_file(review_path) == structure_review["receipt_sha256"],
            "Structure review receipt file/hash differs",
        )
        reviewed = _json(review_path)
        req(
            reviewed.get("accepted") is True
            and reviewed.get("plan_sha256") == digest(plan)
            and _is_sha(reviewed.get("field_sha256")),
            "Actual structure review has not accepted this plan",
        )
    ws = Path(workspace)
    req(not ws.is_symlink(), "Unsafe native workspace")
    ws.mkdir(parents=True, exist_ok=True)
    req(
        shutil.disk_usage(ws).free >= plan["resources"]["required_disk_bytes"],
        "Insufficient live disk for explicit native field plan",
    )
    with FileLock(str(ws / "stage.lock"), timeout=0):
        identity = {"plan_sha256": digest(plan), "stage": stage, "structure_review": structure_review}
        p = ws / "plan.json"
        if p.exists():
            req(_json(p) == identity, "Changed stage plan; no replay")
        else:
            _record(p, identity)
        completed = []
        new = 0
        recipe = plan["recipe"][stage]
        for row in plan["tiles"]:
            i = row["index"]
            stem = ws / f"{i:05d}"
            ip = stem.with_suffix(".intent.json")
            rp = stem.with_suffix(".receipt.json")
            ap = stem.with_suffix(".png")
            if new >= max_new_tiles and not any(x.exists() or x.is_symlink() for x in (ip, rp, ap)):
                break
            inp, r = load_condition(row)
            with inp:
                req(
                    inp.mode == "RGB" and inp.size == (TILE, TILE),
                    "Full actual native tile condition required",
                )
                req(
                    isinstance(r, dict)
                    and (
                        r.get("parent_sha256") == plan["parent_sha256"]
                        if stage == "structure"
                        else r.get("structure_receipt_sha256") == structure_review["receipt_sha256"]
                    ),
                    "Exact input lineage required",
                )
                if stage == "structure":
                    if plan["geometry"].get("swept_registered_geometry"):
                        geo = plan["geometry"]
                        req(all(r.get(k) == geo[k] for k in ("parent_source_crop","parent_source_bounds","parent_source_size")),
                            "Exact real expanded parent source crop lineage required")
                    req(
                        r.get("span_weight_sha256") == SPAN_SHA256
                        and _is_sha(r.get("learned_baseline_sha256")),
                        "Exact learned parent tile and SPAN checkpoint evidence required",
                    )
                    if plan["guide"] is not None:
                        req(
                            r.get("guide_sha256") == plan["guide"]["guide_sha256"]
                            and r.get("guide_baseline_sha256") == plan["guide"]["baseline_sha256"],
                            "Actual same-world guide pair evidence differs",
                        )
                else:
                    req(
                        r.get("structure_field_sha256") == reviewed["field_sha256"],
                        "Reviewed actual full structure field differs",
                    )
                intent = {
                    "plan_sha256": identity["plan_sha256"],
                    "stage": stage,
                    "tile": row,
                    "condition_pixel_sha256": _image_digest(inp),
                    "condition_evidence": r,
                    "seed": plan["seeds"][stage] + i,
                    "recipe": recipe,
                }
                if any(x.exists() or x.is_symlink() for x in (ip, rp, ap)):
                    req(
                        all(x.is_file() and not x.is_symlink() for x in (ip, rp, ap)),
                        "Incomplete native tile intent/receipt/artifact; no replay",
                    )
                    try:
                        req(_json(ip) == intent, "Changed actual tile intent")
                        rec = _json(rp)
                    except FileNotFoundError as exc:
                        raise UpscaleError("Incomplete native tile intent/receipt; no replay") from exc
                    req(
                        rec.get("intent_sha256") == digest(intent) and rec.get("native_residual_rms", 0) > 0,
                        "Native tile terminal not bound",
                    )
                    with _read_image(ws, rec["artifact"], (TILE, TILE)):
                        pass
                    validate_native_report(rec["native"], plan, stage)
                elif new < max_new_tiles:
                    guard(row)
                    _record(ip, intent)
                    image, report = backend.predict(
                        inp, seed=intent["seed"], strength=recipe["strength"], steps=recipe["steps"]
                    )
                    with image:
                        validate_native_report(report, plan, stage)
                        req(
                            image.mode == "RGB" and image.size == inp.size,
                            "Actual native tile geometry differs",
                        )
                        residual = np.asarray(image, np.float32) - np.asarray(inp, np.float32)
                        rms = float(np.sqrt(np.mean(residual**2)))
                        req(rms > 0, "Native tile has no actual new residual")
                        rec = {
                            "intent_sha256": digest(intent),
                            "artifact": _save(image, ap),
                            "native": report,
                            "native_residual_rms": rms,
                        }
                        _record(rp, rec)
                    new += 1
                else:
                    break
                completed.append(digest(rec))
        return {
            "schema": "rastermoves.native-field-stage-progress/1",
            "stage": stage,
            "plan_sha256": identity["plan_sha256"],
            "completed_tiles": len(completed),
            "total_tiles": plan["tile_count"],
            "receipt_sha256": completed,
            "native_complete": len(completed) == plan["tile_count"],
            "accepted": False,
            "requires_actual_assembly_and_review": True,
        }


def validate_native_report(report, plan, stage):
    recipe = plan["recipe"][stage]
    req(
        report.get("model") == plan["model_identity"]
        and report.get("kind") == "sd-turbo-img2img-native"
        and report.get("native_config") == "published-unchanged"
        and native_checker_receipt_valid(report)
        and report.get("configured_steps") == recipe["steps"]
        and report.get("strength") == recipe["strength"]
        and report.get("guidance") == 0
        and report.get("prompt_weight") == recipe["prompt_weight"]
        and report.get("prompt_sha256") == hashlib.sha256(plan["prompts"][stage].encode()).hexdigest()
        and report.get("timesteps") == recipe["timesteps"]
        and report.get("executed_denoising_steps") == len(recipe["timesteps"]),
        "Actual native report differs from exact required stage recipe",
    )


def create_native_fast_backend(plan, stage, turbo_root, *, device="cuda", offload="model", progress=None):
    """Actual native provider; caller must perform live model/resource admission first."""
    from .native_turbo import NativeTurbo

    b = NativeTurbo(
        turbo_root,
        device=device,
        offload=offload,
        prompt=plan["prompts"][stage],
        prompt_weight=plan["recipe"][stage]["prompt_weight"],
        progress=progress,
    )
    if b.inventory != plan["model_identity"]:
        b.close()
        raise UpscaleError("Actual native backend does not match frozen plan")
    return b


def learned_parent_tile(parent, rect, loaded, *, progress=None):
    """Actual learned CPU SPAN parent tile, exact contextual source crop then 2x grid."""
    from ..pipeline import upscale_array

    x, y, right, bottom = rect
    req(
        parent.mode == "RGB" and loaded.device == "cpu" and loaded.scale == 4,
        "Exact CPU learned 4x parent provider required",
    )
    req(
        0 <= x < right <= 2 * parent.width and 0 <= y < bottom <= 2 * parent.height,
        "Native tile outside actual parent world",
    )
    px0 = max(0, x // 2 - 16)
    py0 = max(0, y // 2 - 16)
    px1 = min(parent.width, (right + 1) // 2 + 16)
    py1 = min(parent.height, (bottom + 1) // 2 + 16)
    with parent.crop((px0, py0, px1, py1)) as region:
        array = np.asarray(region, np.float32) / 255.0
        up = upscale_array(
            array,
            loaded,
            tile=192,
            overlap=20,
            pad=16,
            max_output_pixels=16_000_000,
            force_tiling=True,
            progress=progress,
        )
        with (
            Image.fromarray(np.rint(np.clip(up, 0, 1) * 255).astype(np.uint8)) as learned4,
            learned4.resize((region.width * 2, region.height * 2), Image.Resampling.LANCZOS) as learned2,
        ):
            return learned2.crop((x - 2 * px0, y - 2 * py0, right - 2 * px0, bottom - 2 * py0))


def assemble_native_stage(plan, stage, workspace, progress, output_directory, *, guard=None):
    """Verify every native terminal, assemble actual tile bytes on disk, never auto-accept."""

    ws = Path(workspace)
    output = Path(output_directory)
    req(
        progress.get("native_complete") is True
        and progress.get("stage") == stage
        and progress.get("plan_sha256") == digest(plan)
        and len(progress.get("receipt_sha256", [])) == plan["tile_count"],
        "Complete exact native stage required",
    )
    identity = _json(ws / "plan.json")
    req(
        identity.get("plan_sha256") == digest(plan) and identity.get("stage") == stage,
        "Native stage identity differs",
    )
    output.mkdir(exist_ok=False)

    def load(i, x, y):
        row = plan["tiles"][i]
        req(row["rect"] == [x, y, x + TILE, y + TILE], "Tile extent differs")
        stem = ws / f"{i:05d}"
        intent = _json(stem.with_suffix(".intent.json"))
        rec = _json(stem.with_suffix(".receipt.json"))
        req(
            intent.get("tile") == row
            and intent.get("stage") == stage
            and intent.get("plan_sha256") == digest(plan)
            and digest(rec) == progress["receipt_sha256"][i]
            and rec.get("intent_sha256") == digest(intent),
            "Actual native tile receipt/lineage differs",
        )
        validate_native_report(rec["native"], plan, stage)
        with _read_image(ws, rec["artifact"], (TILE, TILE)) as im:
            return np.array(im)

    w, h = plan["geometry"]["output_size"]
    result, error = overlap_assemble_quantized(w, h, load, output / "field.rgb8", guard=guard)
    del result
    receipt = {
        "schema": "rastermoves.native-field-assembly/1",
        "plan_sha256": digest(plan),
        "stage": stage,
        "ordered_native_receipts": progress["receipt_sha256"],
        "size": [w, h],
        "field_sha256": sha256_file(output / "field.rgb8"),
        "coverage_error": error,
        "assembly_profile": ASSEMBLY_PROFILE,
        "stripe_rows": min(h, ASSEMBLY_STRIPE_ROWS),
        "max_float_accumulator_bytes": min(h, ASSEMBLY_STRIPE_ROWS) * w * 3 * 4,
        "accepted": False,
    }
    _record(output / "assembly.json", receipt)
    return receipt
