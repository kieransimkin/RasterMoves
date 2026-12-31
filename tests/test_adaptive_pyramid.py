"""Model-free adaptive native scale, budget and actual reviewed lineage fixtures."""

import json
import math
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from test_semantic_pyramid import synthetic as synthetic
from rastermoves.errors import UpscaleError
from rastermoves.refinement.overscan import AdaptiveOverscanGeometry, accepted_nominal_image
from rastermoves.refinement.adaptive_pyramid import (
    plan_adaptive,
    next_candidate,
    advance_adaptive,
    review_adaptive,
)
from rastermoves.downloads import sha256_file
from rastermoves.refinement.api import digest


def spec(size=(96, 64)):
    w, h = size
    return {
        "parent_zoom": 1,
        "temporal_policy_sha256": digest({"fixture": "synthetic policy"}),
        "parent_bounds": [0, 0, w / max(size), h / max(size)],
        "anchor": [0.27, 0.63],
        "target_log_depths": [0.5, 1.0],
        "min_log_step": 0.25,
        "max_subdivisions": 1,
        "max_native_calls": 100,
        "max_structure_steps": 80,
        "base_options": {"structure_steps": 20, "detail_tile": 128, "detail_overlap": 32},
        "motifs": [
            {
                "log_depth": 0.0,
                "structure_prompt": "abstract harbour",
                "detail_prompt": "fine marks",
                "structure_strength": 0.3,
                "detail_prompt_weight": 0.6,
            },
            {
                "log_depth": 1.0,
                "structure_prompt": "recognizable distinct structures",
                "detail_prompt": "fine structure",
                "structure_strength": 0.7,
                "detail_prompt_weight": 0.9,
            },
        ],
    }


@pytest.mark.parametrize("size", [(96, 64), (64, 96)])
def test_exact_supported_fractional_crop_and_scale(size, tmp_path):
    w, h = size
    x, y = np.meshgrid(np.arange(2 * w), np.arange(2 * h))
    arr = np.stack([x % 256, y % 256, (x + y) % 256], axis=2).astype(np.uint8)
    with Image.fromarray(arr) as image:
        g = AdaptiveOverscanGeometry(
            1, (0, 0, w / max(size), h / max(size)), size, math.sqrt(2), (0.27, 0.63)
        ).to_dict()
        with accepted_nominal_image(image, g) as crop:
            assert crop.size == size and np.asarray(crop).shape == (h, w, 3)
            box = g["nominal_crop"]
            assert box[2] - box[0] > w and box[3] - box[1] > h
            assert (
                abs(
                    np.asarray(crop)[h // 2, w // 2, 0]
                    - (box[0] + (w // 2 + 0.5) * (box[2] - box[0]) / w - 0.5)
                )
                < 2
            )
        bad = {**g, "nominal_crop": [0, 0, w / 2, h / 2]}
        with pytest.raises(UpscaleError, match="never enlargement"):
            accepted_nominal_image(image, bad)


def test_hold_subdivides_budget_and_distinct_parent(tmp_path):
    root = tmp_path / "root.png"
    Image.new("RGB", (96, 64)).save(root)
    p = plan_adaptive(root, spec())
    c = next_candidate(p, [])["candidate"]
    assert c["to_log_depth"] == 0.5
    rejected = {"candidate": c, "accepted": False, "hold_kind": "temporal_or_visual"}
    mid = next_candidate(p, [rejected])["candidate"]
    assert mid["to_log_depth"] == 0.25 and mid["options"]["seed"] != c["options"]["seed"]
    assert (
        next_candidate(
            p, [rejected, {"candidate": mid, "accepted": False, "hold_kind": "temporal_or_visual"}]
        )["status"]
        == "hold"
    )
    new = {"candidate": mid, "accepted": True, "nominal": {"sha256": "a" * 64, "pixel_sha256": "b" * 64}}
    end = next_candidate(p, [rejected, new])["candidate"]
    assert (
        end["to_log_depth"] == 0.5
        and end["parent"]["file_sha256"] == "a" * 64
        and end["geometry"]["parent_zoom"] == 2**0.25
    )
    limited = spec()
    limited["max_native_calls"] = 1
    assert next_candidate(plan_adaptive(root, limited), [])["status"] == "hold"


def test_native_candidate_review_hold_and_exact_resume(tmp_path, synthetic):
    root = tmp_path / "root.png"
    display = tmp_path / "display.png"
    Image.new("RGB", (192, 128), (120, 130, 140)).save(display)
    Image.open(display).resize((96, 64), Image.Resampling.LANCZOS).save(root)
    model = tmp_path / "model"
    model.mkdir()
    ws = tmp_path / "ws"
    s = spec()
    first = advance_adaptive(root, ws, s, turbo_root=model)
    assert first["status"] == "review_required"
    d = Path(first["directory"])
    # A known held result is retained and may never serve as new parent.
    evidence = tmp_path / "hold.json"
    evidence.write_text(
        json.dumps(
            {
                "accepted": False,
                "attempt_intent_sha256": sha256_file(d / "intent.json"),
                "candidate_sha256": json.loads((d / "native" / "final.json").read_text())["full"]["sha256"],
            }
        )
    )
    review = {
        "accepted": False,
        "hold_kind": "temporal_or_visual",
        "observation": "Synthetic held transition, no native artistic acceptance.",
        "evidence_path": str(evidence),
        "evidence_sha256": sha256_file(evidence),
    }
    state = review_adaptive(root, ws, review)
    assert state["candidate"]["to_log_depth"] == 0.25
    second = advance_adaptive(root, ws, s, turbo_root=model)
    d2 = Path(second["directory"])
    assert d2 != d and len(synthetic) == 2
    assert (
        json.loads((d2 / "intent.json").read_text())["parent"]
        == json.loads((d / "intent.json").read_text())["parent"]
    )
    native = d2 / "native"
    f = json.loads((native / "final.json").read_text())
    ev = tmp_path / "pass.json"
    ev.write_text(
        json.dumps(
            {
                "candidate_sha256": f["full"]["sha256"],
                "geometry_pass": True,
                "visual_pass": True,
                "measurement": {
                    "schema": "framerudiments.clean-camera-temporal/1",
                    "measured_pass": True,
                    "policy": {"fixture": "synthetic policy"},
                    "rows": [{"frame": 1}],
                },
            }
        )
    )
    review = {
        "accepted": True,
        "observation": "Synthetic approved transition fixture only.",
        "final_sha256": sha256_file(native / "final.json"),
        "full_sha256": f["full"]["sha256"],
        "evidence_path": str(ev),
        "evidence_sha256": sha256_file(ev),
    }
    next_ = review_adaptive(root, ws, review)
    assert next_["candidate"]["parent"]["file_sha256"] == f["nominal"]["sha256"]
    third = advance_adaptive(root, ws, s, turbo_root=model)
    assert third["status"] == "review_required" and len(synthetic) == 3
    again = advance_adaptive(root, ws, s, turbo_root=model)
    assert again == third and len(synthetic) == 3

    for idx in (3, 4):
        path = ws / f"attempt-{idx:04d}" / "native"
        f = json.loads((path / "final.json").read_text())
        ev = tmp_path / f"pass-{idx}.json"
        ev.write_text(
            json.dumps(
                {
                    "candidate_sha256": f["full"]["sha256"],
                    "geometry_pass": True,
                    "visual_pass": True,
                    "measurement": {
                        "schema": "framerudiments.clean-camera-temporal/1",
                        "measured_pass": True,
                        "policy": {"fixture": "synthetic policy"},
                        "rows": [{"frame": 1}],
                    },
                }
            )
        )
        accepted = {
            "accepted": True,
            "observation": "Synthetic approved transition fixture only.",
            "final_sha256": sha256_file(path / "final.json"),
            "full_sha256": f["full"]["sha256"],
            "evidence_path": str(ev),
            "evidence_sha256": sha256_file(ev),
        }
        result = review_adaptive(root, ws, accepted)
        if idx == 3:
            advance_adaptive(root, ws, s, turbo_root=model)
    assert result["status"] == "reviewed" and (ws / "adaptive-final.json").is_file()
    # Optional linked source-tree integration (FR is not a runtime dependency of RM).
    import importlib.util

    try:
        linked = importlib.util.find_spec("framerudiments.adaptive_zoom")
    except ModuleNotFoundError:
        linked = None
    if linked is not None:
        from framerudiments.adaptive_zoom import open_reviewed_adaptive

        with open_reviewed_adaptive(root, display, sha256_file(display), ws) as comp:
            proof = comp.prepare_fast_camera((48, 32))
            assert len(proof.frames) == 253
            assert len(comp.plan.depths) == 4

        path = ws / "attempt-0001" / "review.json"
        path.write_text(path.read_text() + " ")
        with pytest.raises(ValueError, match="attempt proof changed"):
            open_reviewed_adaptive(root, display, sha256_file(display), ws)
