"""Synthetic arbitrary scenes; not native semantic qualification."""

import json
import math

import numpy as np
import pytest
from PIL import Image, ImageDraw

from rastermoves.downloads import sha256_file
from rastermoves.errors import UpscaleError
from rastermoves.refinement.child_registration import (
    prepare_child_registration,
    record_registered_child_review,
    register_independent_child,
)
from rastermoves.refinement.overscan import OverscanGeometry

cv2 = pytest.importorskip("cv2")

W, H, M = 768, 432, 48


def scene(kind, child=False):
    im = Image.new(
        "RGB",
        (W + 2 * M, H + 2 * M),
        (36, 55, 70) if kind == "harbour" else (53, 76, 42),
    )
    d = ImageDraw.Draw(im)

    def off(x, y):
        return (x + M, y + M)

    def rect(b, **kw):
        return d.rectangle((b[0] + M, b[1] + M, b[2] + M, b[3] + M), **kw)

    rng = np.random.default_rng(21 if kind == "harbour" else 41)
    if kind == "harbour":
        # recognizable geometric harbour silhouette, stable high-frequency feature landmarks.
        rect((0, 300, W, 432), fill=(35, 91, 113))
        rect((0, 289, W, 302), fill=(142, 139, 100))
        for i, x in enumerate(range(32, 730, 90)):
            h = 95 + (i % 4) * 29
            rect(
                (x, 289 - h, x + 70, 288),
                fill=(65 + 8 * i, 78 + 3 * i, 94 + 4 * i),
                outline=(175, 180, 165),
                width=3,
            )
            for yy in range(300 - h, 275, 21):
                for xx in range(x + 8, x + 62, 18):
                    rect((xx, yy, xx + 7, yy + 9), fill=(206, 184, 107))
        # shared small landmarks across all source bounds and scene objects
        for i in range(100):
            x = int(rng.integers(-25, W + 25))
            y = int(rng.integers(-25, H + 25))
            c = tuple(int(z) for z in rng.integers(70, 200, 3))
            d.ellipse((x + M, y + M, x + M + 4, y + M + 4), fill=c)
        if child:
            # distinct small new recognizable dockside cranes/gantry rails at resolvable scale
            for x, y in [(270, 282), (370, 280), (470, 282)]:
                d.line(
                    [
                        off(x, y),
                        off(x, y - 13),
                        off(x + 11, y - 13),
                        off(x + 15, y - 9),
                    ],
                    fill=(200, 192, 142),
                    width=1,
                )
                d.line(
                    [off(x + 12, y - 12), off(x + 12, y - 2)],
                    fill=(200, 192, 142),
                    width=1,
                )
    else:
        # unrelated leaf structure with independently redrawn geometric ribs.
        d.ellipse(
            (130 + M, 25 + M, 640 + M, 410 + M),
            fill=(50, 132, 72),
            outline=(171, 205, 105),
            width=4,
        )
        d.line([off(385, 30), off(385, 410)], fill=(184, 212, 92), width=4)
        for y in range(65, 390, 30):
            d.line([off(385, y), off(155, y - 35)], fill=(147, 191, 90), width=3)
            d.line([off(385, y), off(615, y + 22)], fill=(147, 191, 90), width=3)
        for i in range(100):
            x = int(rng.integers(-25, W + 25))
            y = int(rng.integers(-25, H + 25))
            c = tuple(int(z) for z in rng.integers(70, 200, 3))
            d.ellipse((x + M, y + M, x + M + 5, y + M + 5), fill=c)
        if child:
            # deliberately incompatible large new bloom; visible semantic form, unsafe transition
            d.ellipse(
                (220 + M, 82 + M, 555 + M, 365 + M),
                fill=(187, 56, 120),
                outline=(248, 202, 170),
                width=10,
            )
            for k in range(8):
                th = 2 * math.pi * k / 8
                x = 386 + 105 * math.cos(th)
                y = 223 + 83 * math.sin(th)
                d.ellipse(
                    (x - 45 + M, y - 42 + M, x + 45 + M, y + 42 + M),
                    fill=(238, 127, 171),
                )
    return np.asarray(im)


def inputs(kind):
    parent = scene(kind, False)[M : M + H, M : M + W]
    raw = scene(kind, True)
    transform = cv2.getRotationMatrix2D((raw.shape[1] / 2, raw.shape[0] / 2), 1.2, 1.005)
    transform[:, 2] += [4, -3]
    child = cv2.warpAffine(
        raw,
        transform,
        (raw.shape[1], raw.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    return Image.fromarray(parent), Image.fromarray(child)


@pytest.mark.parametrize("kind,passes", [("harbour", True), ("plant", False)])
def test_generic_actual_correspondence_and_motion_hold(kind, passes):
    parent, candidate = inputs(kind)
    geo = OverscanGeometry(1, (0, 0, 1, H / W), (W, H))
    bounds = (-M / W, -M / W, (W + 2 * M) / W, (H + 2 * M) / W)
    with parent, candidate:
        result, report = register_independent_child(parent, candidate, geo, bounds)
        assert report["registration"] is True and report["actual_coverage_fraction"] == 1
        assert report["geometry_motion"]["hard_pass"] is passes
        assert (result is not None) is passes
        if result is not None:
            result.close()
        with pytest.raises(UpscaleError, match="density"):
            register_independent_child(parent, candidate, geo, bounds, output_size=(2 * W, 2 * H))


def test_separate_named_form_and_post_registration_review(tmp_path):
    parent, candidate = inputs("harbour")
    pa = tmp_path / "parent.png"
    ch = tmp_path / "child.png"
    geo = OverscanGeometry(1, (0, 0, 1, H / W), (W, H))
    bounds = (-M / W, -M / W, (W + 2 * M) / W, (H + 2 * M) / W)
    with parent, candidate:
        parent.save(pa)
        candidate.save(ch)
    native = tmp_path / "native.json"
    native.write_text(
        json.dumps(
            {
                "artifact_sha256": sha256_file(ch),
                "model_identity": "synthetic fixture only",
                "prompt_sha256": "a" * 64,
                "seed": 1,
                "safety_checker_present": True,
                "safety_flagged": False,
            }
        )
    )
    first = {
        "candidate_sha256": sha256_file(ch),
        "native_receipt_sha256": sha256_file(native),
        "accepted": True,
        "recognizable_forms": ["synthetic cranes"],
        "observation": "Model-free fixture observation only.",
    }
    ws = tmp_path / "registration"
    receipt = prepare_child_registration(
        pa,
        ch,
        ws,
        geo,
        bounds,
        native_receipt_path=native,
        native_receipt_sha256=sha256_file(native),
        candidate_review=first,
    )
    assert receipt["registration"]["status"] == "registered_candidate_review_required"
    assert receipt["registration"]["native_full_geometry"] is False
    bad = {
        "registration_sha256": "bad",
        "registered_sha256": receipt["registered"]["sha256"],
        "accepted": True,
        "motif_recognized": True,
        "registration_preserved": True,
        "observation": "Model-free fixture registration observation.",
    }
    with pytest.raises(UpscaleError, match="exact image"):
        record_registered_child_review(ws, bad)
    bad["registration_sha256"] = sha256_file(ws / "registration.json")
    result = record_registered_child_review(ws, bad)
    assert (
        result["status"] == "reviewed_working_registration" and not (ws / "registered-nominal.png").exists()
    )
    with pytest.raises(UpscaleError, match="already exists"):
        record_registered_child_review(ws, bad)
