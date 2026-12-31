"""Model-free native recursive pyramid orchestration and exact lineage guard."""

import json

import numpy as np
import pytest
from PIL import Image

from rastermoves.errors import UpscaleError
from rastermoves.refinement import overscan as o
from rastermoves.refinement import semantic_pyramid as p


@pytest.fixture
def synthetic(monkeypatch):
    from danceflow_vibeflow import cues

    from rastermoves import moves

    monkeypatch.setattr(moves, "ensure_service", lambda **kw: None)
    monkeypatch.setattr(moves, "has_subscribers", lambda **kw: False)
    monkeypatch.setattr(cues, "publish_cue", lambda **kw: True)
    calls = []
    inventory = {"synthetic": True}
    monkeypatch.setattr(o, "turbo_identity", lambda *_: inventory)

    def structure(parent, geo, options, *args):
        calls.append(
            (
                o._image_digest(parent),
                options.structure_prompt,
                options.structure_recipe()["strength"],
            )
        )
        return parent.resize(tuple(geo.to_dict()["output_size"])), {
            "kind": "whole-field-sd15-canny-registered-transport"
        }

    monkeypatch.setattr(o, "_native_structure", structure)

    class Predictor:
        def __init__(self, *args, **kw):
            pass

        def predict(self, image, *, seed):
            raw = np.asarray(image, dtype=np.float32).copy()
            x = np.arange(raw.shape[1])[None, :]
            raw += 30 * np.sin(2 * np.pi * 0.3125 * x)[..., None]
            return Image.fromarray(np.rint(np.clip(raw, 0, 255)).astype(np.uint8)), dict(
                kind="sd-turbo-img2img-native",
                model=inventory,
                executed_denoising_steps=1,
                timesteps=[499.0],
                safety_checker_present=False,
                safety_flagged=None,
            )

        def close(self):
            pass

    monkeypatch.setattr(o, "TurboDetail", Predictor)
    return calls


def spec():
    return {
        "parent_zoom": 1,
        "parent_bounds": [0, 0, 0.75, 0.5],
        "base_options": {"detail_tile": 128, "detail_overlap": 32},
        "ramps": {
            "structure_strength": [0.25, 0.45],
            "detail_prompt_weight": [0.7, 0.9],
            "structure_control_scale": [1.0, 0.6],
        },
        "layers": [
            {
                "structure_prompt": "branching crystalline paths",
                "detail_prompt": "small facets",
            },
            {
                "structure_prompt": "distinct nested angular chambers",
                "detail_prompt": "fine grain",
            },
        ],
    }


def review(layer, accepted=True):
    return {
        "final_sha256": layer["final_sha256"],
        "full_sha256": layer["full"]["sha256"],
        "nominal_sha256": layer["nominal"]["sha256"],
        "accepted": accepted,
        "motif_recognized": accepted,
        "registration_preserved": accepted,
        "observation": "Synthetic test acceptance only, not a native visual result.",
    }


@pytest.mark.parametrize("pattern", ["gradient", "stripes"])
def test_complete_reviewed_pyramid_immediate_parent_and_no_replay(tmp_path, synthetic, pattern):
    a = np.full((64, 96, 3), 128, np.uint8)
    if pattern == "gradient":
        a[:, :, 0] = np.arange(96)[None, :] + 80
    else:
        a[:, :, 1] = 100 + (np.arange(96)[None, :] % 4) * 12
    root = tmp_path / "source.png"
    Image.fromarray(a).save(root)
    turbo = tmp_path / "turbo"
    turbo.mkdir()
    w = tmp_path / "job"
    s = spec()
    plan = p.plan_pyramid(root, s)
    assert plan["depths"][1]["options"]["structure_strength"] == 0.45
    assert not w.exists()
    first = p.advance_pyramid(root, w, s, turbo_root=turbo)
    assert first["status"] == "review_required" and len(synthetic) == 1
    again = p.advance_pyramid(root, w, s, turbo_root=turbo, resume=True)
    assert again == first and len(synthetic) == 1
    bad = review(first["layer"])
    bad["full_sha256"] = "wrong"
    with pytest.raises(UpscaleError, match="Review must bind"):
        p.record_pyramid_review(root, w, bad)
    assert p.record_pyramid_review(root, w, review(first["layer"]))["status"] == "generate"
    second = p.advance_pyramid(root, w, s, turbo_root=turbo, resume=True)
    assert second["status"] == "review_required" and len(synthetic) == 2
    assert synthetic[1][0] == first["layer"]["nominal"]["pixel_sha256"]
    result = p.record_pyramid_review(root, w, review(second["layer"]))
    assert result["status"] == "reviewed" and len(result["layers"]) == 2
    assert p.advance_pyramid(root, w, s, turbo_root=turbo, resume=True) == result and len(synthetic) == 2
    (w / "depth-001" / "nominal.png").write_bytes(b"bad")
    with pytest.raises(UpscaleError, match="hash"):
        p.advance_pyramid(root, w, s, turbo_root=turbo, resume=True)
    assert len(synthetic) == 2


def test_rejected_or_changed_spec_stops(tmp_path, synthetic):
    root = tmp_path / "x.png"
    Image.new("RGB", (96, 64), (120, 130, 140)).save(root)
    turbo = tmp_path / "turbo"
    turbo.mkdir()
    w = tmp_path / "job"
    s = spec()
    first = p.advance_pyramid(root, w, s, turbo_root=turbo)
    assert p.record_pyramid_review(root, w, review(first["layer"], False))["status"] == "rejected"
    assert (
        p.advance_pyramid(root, w, s, turbo_root=turbo, resume=True)["status"] == "rejected"
        and len(synthetic) == 1
    )
    s["layers"][1]["structure_prompt"] = "other motif"
    with pytest.raises(UpscaleError, match="spec changed"):
        p.advance_pyramid(root, w, s, turbo_root=turbo, resume=True)
    assert len(synthetic) == 1


def test_legacy_options_and_invalid_ramp(tmp_path):
    opts = o.OverscanOptions("a", "b")
    assert "structure_strength" not in opts.receipt_options() and opts.structure_recipe()["strength"] == 0.15
    s = spec()
    s["layers"][1]["structure_prompt"] = s["layers"][0]["structure_prompt"]
    with pytest.raises(UpscaleError, match="distinct"):
        p.depth_options(s)
    opts = o.OverscanOptions("a", "b", structure_strength=0.01, structure_steps=2)
    with pytest.raises(UpscaleError, match="native step"):
        opts.validate(o.OverscanGeometry(1, (0, 0, 1, 1), (64, 64)))


def test_semantic_contour_guide_exact_provenance_and_parent_union(tmp_path):

    source = tmp_path / "layout.svg"
    source.write_text("synthetic layout vector", encoding="utf-8")
    guidepath = tmp_path / "contour.png"
    guide = np.zeros((64, 96), np.uint8)
    guide[10:20, 5:7] = 255
    image = Image.fromarray(guide)
    image.save(guidepath)
    g = o.OverscanGeometry(1, (0, 0, 0.75, 0.5), (96, 64))
    record = {
        "path": str(guidepath),
        "sha256": o.sha256_file(guidepath),
        "pixel_sha256": o._image_digest(image),
        "size": [96, 64],
        "full_bounds": [0, 0, 0.75, 0.5],
        "source_kind": "authored-layout-contour",
        "source_path": str(source),
        "source_sha256": o.sha256_file(source),
    }
    options = o.OverscanOptions("a", "b", structure_guide=record)
    options.validate(g)
    parent = np.zeros((64, 96, 3), np.uint8)
    parent[:, 48:] = 255
    with Image.fromarray(parent) as work:
        combined, proof = o._structure_control_map(work, g, options, return_report=True)
        with (
            combined,
            o._structure_control_map(work, g, o.OverscanOptions("a", "b")) as coarse,
        ):
            assert np.array_equal(
                np.asarray(combined)[:, :, 0],
                np.maximum(np.asarray(coarse)[:, :, 0], guide),
            )
            assert proof["combined_control_pixel_sha256"] == o._image_digest(combined)
            assert (
                proof["combined_contour_pixels"]
                == proof["parent_contour_pixels"] + proof["semantic_contour_pixels"] - proof["overlap_pixels"]
            )
            assert proof["semantic_guide_sha256"] == record["sha256"]
    root = tmp_path / "source.png"
    Image.fromarray(parent).save(root)
    s = spec()
    s["layers"][0]["structure_guide"] = record
    assert p.plan_pyramid(root, s)["depths"][0]["options"]["structure_guide"] == record
    wrong = {**record, "full_bounds": [0, 0, 0.5, 0.5]}
    with pytest.raises(UpscaleError, match="dimensions/bounds"):
        o.OverscanOptions("a", "b", structure_guide=wrong).validate(g)
    source.write_text("changed provenance")
    with pytest.raises(UpscaleError, match="provenance hash"):
        options.validate(g)


def test_geometry_only_cli(tmp_path):
    import subprocess
    import sys

    root = tmp_path / "source.png"
    Image.new("RGB", (96, 64)).save(root)
    s = tmp_path / "spec.json"
    s.write_text(json.dumps(spec()))
    v = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-m",
                "rastermoves",
                "semantic-pyramid-plan",
                "--root",
                str(root),
                "--spec",
                str(s),
            ]
        )
    )
    assert v["schema"] == p.PYRAMID_SCHEMA and v["depths"][1]["geometry"]["zoom"] == 4
