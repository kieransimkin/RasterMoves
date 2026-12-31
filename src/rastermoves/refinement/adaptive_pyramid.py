"""Bounded adaptive recursive native scale planner and exact accepted lineage.

A held transition inserts a genuine new scale, never reuses its held output.
This module is intentionally a distinct route; a caller must supply authored
motif/ramp and genuine visual/temporal evidence. No stochastic success promise.
"""

from __future__ import annotations
from dataclasses import fields
import math
from pathlib import Path
from filelock import FileLock
from .overscan import (
    AdaptiveOverscanGeometry,
    OverscanOptions,
    _tile_rows,
    run_overscan_layer,
    _json,
    _record,
)
from .semantic_pyramid import _source, _verify_layer
from ..downloads import sha256_file
from ..errors import UpscaleError
from .api import digest
from ..moves import bitmap_job
from .. import moves
from .overscan import _read_image

SCHEMA = "rastermoves.adaptive-native-pyramid/1"


def require(ok, message):
    if not ok:
        raise UpscaleError(message)


def _finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def plan_adaptive(root_path, spec):
    root = _source(root_path)
    required = {
        "parent_zoom",
        "parent_bounds",
        "anchor",
        "target_log_depths",
        "motifs",
        "base_options",
        "min_log_step",
        "max_subdivisions",
        "max_native_calls",
        "max_structure_steps",
        "temporal_policy_sha256",
    }
    require(
        isinstance(spec, dict) and set(spec) == required,
        "Explicit adaptive geometry, motifs, subdivision and native call budgets required.",
    )
    require(
        isinstance(spec["temporal_policy_sha256"], str)
        and len(spec["temporal_policy_sha256"]) == 64
        and all(c in "0123456789abcdef" for c in spec["temporal_policy_sha256"]),
        "Freeze exact caller-calibrated temporal policy before dispatch.",
    )
    ts = spec["target_log_depths"]
    minimum = spec["min_log_step"]
    require(
        isinstance(ts, list)
        and 1 <= len(ts) <= 160
        and _finite(minimum)
        and 0 < minimum <= 1
        and all(_finite(t) for t in ts)
        and all(minimum - 1e-12 <= b - a <= 1 + 1e-12 for a, b in zip([0.0] + ts, ts))
        and ts[-1] <= 40,
        "Target intervals must be monotone actual logarithmic scales within explicit bounds.",
    )
    require(
        type(spec["max_subdivisions"]) is int
        and 0 <= spec["max_subdivisions"] <= 5
        and type(spec["max_native_calls"]) is int
        and 1 <= spec["max_native_calls"] <= 100000
        and type(spec["max_structure_steps"]) is int
        and 1 <= spec["max_structure_steps"] <= 1000,
        "Invalid adaptive resource budget.",
    )
    motifs = spec["motifs"]
    keys = {"log_depth", "structure_prompt", "detail_prompt", "structure_strength", "detail_prompt_weight"}
    require(
        isinstance(motifs, list)
        and len(motifs) >= 2
        and all(isinstance(x, dict) and set(x) == keys for x in motifs)
        and motifs[0]["log_depth"] == 0
        and motifs[-1]["log_depth"] == ts[-1]
        and all(
            _finite(m["log_depth"])
            and isinstance(m["structure_prompt"], str)
            and m["structure_prompt"].strip()
            and isinstance(m["detail_prompt"], str)
            and m["detail_prompt"].strip()
            and _finite(m["structure_strength"])
            and 0 < m["structure_strength"] <= 1
            and _finite(m["detail_prompt_weight"])
            and 0 < m["detail_prompt_weight"] <= 1
            for m in motifs
        )
        and all(a["log_depth"] < b["log_depth"] for a, b in zip(motifs, motifs[1:])),
        "Explicit motif keyframes and normalized log-depth ramps required.",
    )
    base = spec["base_options"]
    names = {f.name for f in fields(OverscanOptions)}
    require(
        isinstance(base, dict)
        and set(base)
        <= names
        - {
            "structure_prompt",
            "detail_prompt",
            "structure_strength",
            "detail_prompt_weight",
            "structure_guide",
        }
        and type(base.get("structure_steps")) is int
        and 1 <= base["structure_steps"] <= spec["max_structure_steps"],
        "Specify reusable native base options and explicit structure step ceiling.",
    )
    geo = AdaptiveOverscanGeometry(
        spec["parent_zoom"],
        tuple(spec["parent_bounds"]),
        tuple(root["size"]),
        spec["parent_zoom"] * 2 ** ts[0],
        tuple(spec["anchor"]),
    )
    geo.validate()
    return {"schema": SCHEMA, "root": root, "spec": spec}


def _recipe(spec, start, end, attempt):
    motifs = spec["motifs"]
    a, b = next((a, b) for a, b in zip(motifs, motifs[1:]) if a["log_depth"] <= end <= b["log_depth"])
    u = (end - a["log_depth"]) / (b["log_depth"] - a["log_depth"])

    def interpolate(key):
        return a[key] + u * (b[key] - a[key])

    macro = interpolate("structure_strength")
    h = end - start
    strength = 1 - (1 - macro) ** h
    steps = max(spec["base_options"]["structure_steps"], math.ceil(1 / strength))
    require(
        steps <= spec["max_structure_steps"],
        "Adaptive interval needs more native steps than explicit budget.",
    )
    values = {
        **spec["base_options"],
        "structure_prompt": b["structure_prompt"],
        "detail_prompt": b["detail_prompt"],
        "structure_strength": strength,
        "structure_steps": steps,
        "detail_prompt_weight": interpolate("detail_prompt_weight"),
        "seed": spec["base_options"].get("seed", 2047) + attempt - 1,
    }
    return OverscanOptions(**values)


def next_candidate(plan, history):
    """Deterministically replay reviewed decisions, not failed native outputs."""
    spec = plan["spec"]
    queue = [(float(x), 0) for x in spec["target_log_depths"]]
    parent = {k: plan["root"][k] for k in ("file_sha256", "pixel_sha256")}
    bounds = spec["parent_bounds"]
    start = 0.0
    calls = 0
    for number in range(1, len(history) + 2):
        if not queue:
            return {"status": "reviewed", "native_calls_reserved": calls}
        end, level = queue[0]
        geo = AdaptiveOverscanGeometry(
            spec["parent_zoom"] * 2**start,
            tuple(bounds),
            tuple(plan["root"]["size"]),
            spec["parent_zoom"] * 2**end,
            tuple(spec["anchor"]),
        )
        try:
            opts = _recipe(spec, start, end, number)
            opts.validate(geo)
        except UpscaleError as err:
            return {"status": "hold", "reason": str(err), "native_calls_reserved": calls}
        g = geo.to_dict()
        need = 1 + len(_tile_rows(tuple(g["output_size"]), opts))
        if calls + need > spec["max_native_calls"]:
            return {
                "status": "hold",
                "reason": "Native call budget exhausted; no silent replay.",
                "native_calls_reserved": calls,
            }
        candidate = {
            "attempt": number,
            "from_log_depth": start,
            "to_log_depth": end,
            "subdivision": level,
            "parent": parent,
            "geometry": g,
            "options": opts.receipt_options(),
            "native_calls_reserved": need,
        }
        if number > len(history):
            return {"status": "generate", "candidate": candidate, "native_calls_reserved": calls + need}
        result = history[number - 1]
        require(result["candidate"] == candidate, "Adaptive attempt history/lineage changed.")
        calls += need
        if result["accepted"] is True:
            require(isinstance(result.get("nominal"), dict), "Missing exact accepted nominal receipt.")
            parent = {
                "file_sha256": result["nominal"]["sha256"],
                "pixel_sha256": result["nominal"]["pixel_sha256"],
            }
            start = end
            bounds = g["nominal_bounds"]
            queue.pop(0)
        else:
            require(result["accepted"] is False, "Unreviewed candidate cannot advance.")
            if result.get("hold_kind") != "temporal_or_visual":
                return {
                    "status": "hold",
                    "reason": "Native or unmatched attempt requires diagnosis; no subdivision or replay.",
                    "native_calls_reserved": calls,
                }
            half = (end - start) / 2
            if level >= spec["max_subdivisions"] or half < spec["min_log_step"] - 1e-12:
                return {
                    "status": "hold",
                    "reason": "Transition failed at explicit minimum scale/subdivision bound; revise actual creative generation or review.",
                    "native_calls_reserved": calls,
                }
            queue[:1] = [(start + half, level + 1), (end, level + 1)]
    raise UpscaleError("Adaptive history could not be replayed.")


def _state(root_path, workspace, spec=None):
    root = Path(root_path)
    ws = Path(workspace)
    plan = _json(ws / "adaptive-plan.json")
    require(
        plan == plan_adaptive(root, plan["spec"]) and (spec is None or spec == plan["spec"]),
        "Adaptive plan/source changed.",
    )
    history = []
    parent_path = root
    for n in range(1, 10001):
        d = ws / f"attempt-{n:04d}"
        if not d.exists():
            break
        require(d.is_dir() and not d.is_symlink(), "Unsafe attempt workspace.")
        intent = _json(d / "intent.json")
        expected = next_candidate(plan, history)
        require(expected.get("candidate") == intent, "Adaptive candidate intent differs.")
        if not (d / "review.json").is_file():
            return plan, history, parent_path, expected, d
        review = _json(d / "review.json")
        if review["accepted"]:
            layer = _verify_layer(
                ws,
                {
                    "depth": n,
                    "directory": f"attempt-{n:04d}/native",
                    "geometry": intent["geometry"],
                    "options": intent["options"],
                },
                intent["parent"],
            )
            _verify_review(d, review, layer, plan["spec"]["temporal_policy_sha256"])
            parent_path = d / "native" / "nominal.png"
            history.append({"candidate": intent, "accepted": True, "nominal": layer["nominal"]})
        else:
            layer = None
            if review.get("hold_kind") == "temporal_or_visual":
                layer = _verify_layer(
                    ws,
                    {
                        "depth": n,
                        "directory": f"attempt-{n:04d}/native",
                        "geometry": intent["geometry"],
                        "options": intent["options"],
                    },
                    intent["parent"],
                )
            _verify_review(d, review, layer, plan["spec"]["temporal_policy_sha256"])
            history.append({"candidate": intent, "accepted": False, "hold_kind": review["hold_kind"]})
    return plan, history, parent_path, next_candidate(plan, history), None


def _verify_review(d, review, layer, temporal_policy_sha256):
    require(
        type(review.get("accepted")) is bool
        and isinstance(review.get("observation"), str)
        and len(review["observation"].strip()) >= 12,
        "Explicit actual reviewed observation required.",
    )
    evidence = Path(review["evidence_path"])
    require(
        evidence.is_file()
        and not evidence.is_symlink()
        and sha256_file(evidence) == review["evidence_sha256"],
        "Adaptive review evidence changed.",
    )
    record = _json(evidence)
    if review["accepted"] is False:
        require(
            record.get("accepted") is False
            and record.get("attempt_intent_sha256") == sha256_file(d / "intent.json")
            and review.get("hold_kind") in {"temporal_or_visual", "native_or_unmatched"},
            "Actual hold evidence must bind immutable candidate intent.",
        )
        if review["hold_kind"] == "temporal_or_visual":
            require(
                layer is not None and record.get("candidate_sha256") == layer["full"]["sha256"],
                "Only a technically accepted actual candidate may subdivide for temporal or visual hold.",
            )
    else:
        require(
            review["accepted"] is True
            and review.get("final_sha256") == layer["final_sha256"]
            and review.get("full_sha256") == layer["full"]["sha256"]
            and record.get("candidate_sha256") == layer["full"]["sha256"]
            and record.get("geometry_pass") is True
            and record.get("visual_pass") is True
            and record.get("measurement", {}).get("schema") == "framerudiments.clean-camera-temporal/1"
            and record["measurement"].get("measured_pass") is True
            and digest(record["measurement"].get("policy")) == temporal_policy_sha256
            and bool(record["measurement"].get("rows")),
            "Actual accepted transition and visual evidence required.",
        )


def advance_adaptive(root_path, workspace, spec, *, turbo_root, cache_dir=None, progress=None):
    """One bounded real native candidate; review is always a separate action."""
    ws = Path(workspace)
    ws.mkdir(parents=True, exist_ok=True)
    with FileLock(str(ws / "adaptive.lock"), timeout=0):
        p = ws / "adaptive-plan.json"
        if not p.exists():
            _record(p, plan_adaptive(root_path, spec))
        plan, history, parent, state, waiting = _state(root_path, ws, spec)
        if waiting is not None:
            return {
                "status": "review_required",
                "attempt": state["candidate"]["attempt"],
                "directory": str(waiting),
            }
        if state["status"] != "generate":
            return state
        c = state["candidate"]
        d = ws / f"attempt-{c['attempt']:04d}"
        d.mkdir()
        _record(d / "intent.json", c)
        g = c["geometry"]
        geo = AdaptiveOverscanGeometry(
            g["parent_zoom"],
            tuple(g["parent_nominal_bounds"]),
            tuple(g["nominal_size"]),
            g["zoom"],
            tuple(g["anchor"]),
        )
        # No retries/old artifact replay: an interrupted or held attempt remains an immutable intent.
        run_overscan_layer(
            parent,
            d / "native",
            geo,
            OverscanOptions(**c["options"]),
            turbo_root=turbo_root,
            cache_dir=cache_dir,
            progress=progress,
        )
        return {"status": "review_required", "attempt": c["attempt"], "directory": str(d)}


@bitmap_job("adaptive_review")
def review_adaptive(root_path, workspace, review):
    ws = Path(workspace)
    with FileLock(str(ws / "adaptive.lock"), timeout=0):
        plan, history, parent, state, d = _state(root_path, ws)
        require(d is not None, "No awaiting adaptive candidate.")
        c = state["candidate"]
        layer = None
        if review.get("accepted") is True or review.get("hold_kind") == "temporal_or_visual":
            layer = _verify_layer(
                ws,
                {
                    "depth": c["attempt"],
                    "directory": f"attempt-{c['attempt']:04d}/native",
                    "geometry": c["geometry"],
                    "options": c["options"],
                },
                c["parent"],
            )
        _verify_review(d, review, layer, plan["spec"]["temporal_policy_sha256"])
        _record(d / "review.json", review)
        _, history, _, result, _ = _state(root_path, ws)
        if result["status"] == "reviewed":
            pins = []
            for n, item in enumerate(history, 1):
                attempt = ws / f"attempt-{n:04d}"
                pins.append(
                    {
                        "attempt": n,
                        "accepted": item["accepted"],
                        "intent_sha256": sha256_file(attempt / "intent.json"),
                        "review_sha256": sha256_file(attempt / "review.json"),
                    }
                )
            _record(
                ws / "adaptive-final.json",
                {
                    "schema": SCHEMA,
                    "status": "reviewed",
                    "plan_sha256": sha256_file(ws / "adaptive-plan.json"),
                    "attempts": pins,
                    "native_calls_reserved": result["native_calls_reserved"],
                },
            )
        if layer is not None and review["accepted"] is True and moves.has_subscribers():
            with _read_image(
                d / "native", layer["nominal"], tuple(c["geometry"]["nominal_size"])
            ) as accepted:
                moves.publish_bitmap(
                    accepted,
                    "preview",
                    stream="adaptive-accepted-nominal",
                    phase="adaptive_semantic_review",
                    frame_index=c["attempt"],
                )
        return result


def main(argv=None):
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "advance", "review"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, required=True)
        if name != "review":
            p.add_argument("--spec", type=Path, required=True)
        if name != "plan":
            p.add_argument("--workspace", type=Path, required=True)
        if name == "advance":
            p.add_argument("--turbo-root", type=Path, required=True)
            p.add_argument("--cache-dir", type=Path)
        if name == "review":
            p.add_argument("--review", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            result = plan_adaptive(args.root, _json(args.spec))
        elif args.command == "advance":
            result = advance_adaptive(
                args.root,
                args.workspace,
                _json(args.spec),
                turbo_root=args.turbo_root,
                cache_dir=args.cache_dir,
            )
        else:
            result = review_adaptive(args.root, args.workspace, _json(args.review))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (UpscaleError, ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
