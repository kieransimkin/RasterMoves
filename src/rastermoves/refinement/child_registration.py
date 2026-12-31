"""Independent child-scene registration; no inference or image patch blending.

A real reviewed child concept can enter a separate geometric transition gate.
Failed correspondence/motion is a hold for new actual semantic keyframes,
never permission to paste, fade, reflect borders or fabricate coverage.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from ..downloads import sha256_file
from ..errors import UpscaleError
from .api import _image_digest
from .overscan import (
    DEFAULT_MAX_OUTPUT_MP,
    OverscanGeometry,
    _grid_size,
    _json,
    _read_image,
    _record,
    _rgb_file,
    _save,
)

CHILD_SCHEMA = "rastermoves.independent-child-registration/1"


def _require(condition, message):
    if not condition:
        raise UpscaleError(message)


def _attrs(image):
    _require(
        isinstance(image, Image.Image) and image.mode == "RGB" and min(image.size) >= 32,
        "Registration requires actual opaque RGB images.",
    )


def _pair_matches(a, b):
    import cv2

    def gray(im):
        return cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)

    detector = cv2.ORB_create(nfeatures=2500, edgeThreshold=8, patchSize=19, fastThreshold=8)
    ka, da = detector.detectAndCompute(gray(a), None)
    kb, db = detector.detectAndCompute(gray(b), None)
    if da is None or db is None or len(da) < 12 or len(db) < 12:
        return [], []
    match = cv2.BFMatcher(cv2.NORM_HAMMING)

    def good(x, y):
        return [
            row[0]
            for row in match.knnMatch(x, y, k=2)
            if len(row) == 2 and row[0].distance < 0.75 * row[1].distance
        ]

    back = {m.queryIdx: m.trainIdx for m in good(db, da)}
    pairs = sorted(
        [m for m in good(da, db) if back.get(m.trainIdx) == m.queryIdx],
        key=lambda m: m.distance,
    )[:500]
    return np.float32([ka[m.queryIdx].pt for m in pairs]), np.float32([kb[m.trainIdx].pt for m in pairs])


def _estimate(a, b):
    import cv2

    pa, pb = _pair_matches(a, b)
    matches = len(pa)
    report = {
        "matches": matches,
        "registration": False,
        "method": "mutual-orb-ransac-affine-partial-v1",
    }
    if matches < 12:
        return None, report
    kwargs = dict(method=cv2.RANSAC, ransacReprojThreshold=2.3, maxIters=3000, confidence=0.99)
    matrix, inliers = cv2.estimateAffinePartial2D(pa, pb, **kwargs)
    if matrix is None or inliers is None or not np.isfinite(matrix).all():
        return None, report
    sel = inliers.ravel() > 0
    count = int(sel.sum())
    ratio = float(sel.mean())
    report.update(inliers=count, inlier_fraction=ratio)
    if count < 12 or ratio < 0.5:
        return None, report
    reverse, _ = cv2.estimateAffinePartial2D(pb[sel], pa[sel], **kwargs)
    if reverse is None or not np.isfinite(reverse).all():
        return None, report
    h, w = a.shape[:2]
    corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    moved = cv2.transform(corners[None], matrix)
    back = cv2.transform(moved, reverse)[0]
    error = float(np.max(np.linalg.norm(back - corners, axis=1)))
    report.update(reciprocal_corner_error_px=error, working_affine=matrix.tolist())
    if error > 2:
        return None, report
    report["registration"] = True
    return matrix, report


def _pixel_matrix(src_size, dst_size):
    sx, sy = (d / s for d, s in zip(dst_size, src_size))
    # Exact pixel-centre coordinates for resized decoded rasters.
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]], np.float64)


def measure_transition(parent, registered):
    """Measure low-band/edge and moving-view residual diagnostic, not semantic quality."""
    import cv2

    w, h = parent.size
    scale = min(384 / w, 216 / h)
    aw = max(16, round(w * scale))
    ah = max(16, round(h * scale))
    a = np.asarray(parent)
    b = np.asarray(registered)

    def gray(im):
        return cv2.cvtColor(cv2.resize(im, (aw, ah)), cv2.COLOR_RGB2GRAY)

    aa, bb = gray(a), gray(b)
    low = abs(
        cv2.GaussianBlur(aa.astype(np.float32), (0, 0), 3)
        - cv2.GaussianBlur(bb.astype(np.float32), (0, 0), 3)
    )

    def edge(x):
        return cv2.Canny(x, 25, 75) > 0

    ea, eb = edge(aa), edge(bb)
    near = cv2.dilate(np.uint8(eb), np.ones((5, 5), np.uint8)) > 0
    recall = float((ea & near).sum() / max(1, ea.sum()))
    ys = np.linspace(0, ah, 9, dtype=int)
    xs = np.linspace(0, aw, 9, dtype=int)

    def patch(x):
        return max(float(x[y0:y1, x0:x1].mean()) for y0, y1 in zip(ys, ys[1:]) for x0, x1 in zip(xs, xs[1:]))

    def view(im, z):
        ih, iw = im.shape[:2]
        yy, xx = np.mgrid[:ah, :aw].astype(np.float32)
        mx = np.float32((xx - (aw - 1) / 2) * (iw / aw) / z + (iw - 1) / 2)
        my = np.float32((yy - (ah - 1) / 2) * (ih / ah) / z + (ih - 1) / 2)
        return cv2.GaussianBlur(
            cv2.cvtColor(
                cv2.remap(
                    im.astype(np.float32),
                    mx,
                    my,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                ),
                cv2.COLOR_RGB2GRAY,
            ),
            (0, 0),
            3,
        )

    before = None
    motion = 0.0
    for z in 2 ** np.linspace(0, 1, 46):
        residual = view(b, z) - view(a, z)
        if before is not None:
            motion = max(motion, patch(abs(residual - before)))
        before = residual
    outer = np.ones(low.shape, bool)
    outer[ys[1] : ys[-2], xs[1] : xs[-2]] = False
    lm, lp, om = float(low.mean()), patch(low), float(low[outer].mean())
    return dict(
        low_mean=lm,
        low_patch=lp,
        outer_mean=om,
        edge_recall=recall,
        motion=motion,
        hard_pass=bool(lm <= 8 and lp <= 18 and om <= 8 and recall >= 0.75 and motion <= 3),
    )


def register_independent_child(parent, candidate, geometry, candidate_bounds, *, output_size=None):
    """Register actual padded child pixels; return (image or None, report).

    By default registration is at the parent's working size. Explicit native
    full-field size requires sufficient real candidate density, never an
    interpolation fallback. Both results require actual post-registration review.
    """
    import cv2

    _attrs(parent)
    _attrs(candidate)
    g = geometry.to_dict()
    _require(
        parent.size == tuple(g["nominal_size"])
        and math.isclose(
            parent.width / parent.height,
            g["full_bounds"][2] / g["full_bounds"][3],
            rel_tol=1e-8,
        ),
        "Immediate parent nominal geometry differs.",
    )
    output = tuple(parent.size if output_size is None else output_size)
    full = tuple(g["output_size"])
    px, py, pw, ph = g["full_bounds"]
    _require(
        len(output) == 2
        and all(type(n) is int and n >= 32 for n in output)
        and all(a <= b for a, b in zip(output, full))
        and math.isclose(output[0] / output[1], pw / ph, rel_tol=1e-8)
        and math.prod(output) <= DEFAULT_MAX_OUTPUT_MP * 1e6,
        "Registration output size/aspect or existing resource cap invalid.",
    )
    _require(
        isinstance(candidate_bounds, (tuple, list))
        and len(candidate_bounds) == 4
        and all(type(n) in (int, float) and math.isfinite(n) for n in candidate_bounds),
        "Candidate needs actual finite padded world bounds.",
    )
    x, y, w, h = candidate_bounds
    cw, ch = candidate.size
    _require(
        w > 0
        and h > 0
        and math.isclose(cw / ch, w / h, rel_tol=1e-8)
        and x <= px
        and y <= py
        and x + w >= px + pw
        and y + h >= py + ph
        and min(cw / w / (output[0] / pw), ch / h / (output[1] / ph)) >= 1 - 1e-8,
        "Candidate has insufficient actual world coverage or native pixel density.",
    )
    work = _grid_size(parent.size, 768)
    target_work = (round(work[0] * w / pw), round(work[1] * h / ph))
    _require(
        min(target_work) >= 32 and all(a <= b for a, b in zip(target_work, candidate.size)),
        "Candidate has insufficient real working pixels.",
    )
    with (
        parent.resize(work, Image.Resampling.LANCZOS) as pa,
        candidate.resize(target_work, Image.Resampling.LANCZOS) as pb,
    ):
        matrix, report = _estimate(np.asarray(pa), np.asarray(pb))
    report.update(
        working_size=list(work),
        candidate_working_size=list(target_work),
        candidate_bounds=list(candidate_bounds),
        output_size=list(output),
        native_full_geometry=output == full,
    )
    if matrix is None:
        return None, {
            **report,
            "status": "hold",
            "reason": "Insufficient reciprocal actual feature correspondence.",
        }
    m = np.vstack([matrix, [0, 0, 1]])
    native = (np.linalg.inv(_pixel_matrix(candidate.size, target_work)) @ m @ _pixel_matrix(output, work))[:2]
    # Actual bilinear footprint must lie within real padded source pixels.
    mask = cv2.warpAffine(
        np.ones((ch, cw), np.float32),
        native,
        output,
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
    )
    support = mask >= 1 - 1e-6
    report.update(native_affine=native.tolist(), actual_coverage_fraction=float(support.mean()))
    if not support.all():
        return None, {
            **report,
            "registration": False,
            "status": "hold",
            "reason": "Registered viewport lacks genuine full source support.",
        }
    a = cv2.warpAffine(
        np.asarray(candidate),
        native,
        output,
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
    )
    image = Image.fromarray(a)
    qa = measure_transition(parent, image)
    report["geometry_motion"] = qa
    if not qa["hard_pass"]:
        image.close()
        return None, {
            **report,
            "status": "hold",
            "reason": "Semantic macro change exceeds geometry/motion gate; requires actual registered intermediate scenes or a new reviewed candidate.",
        }
    return image, {
        **report,
        "status": "registered_candidate_review_required",
        "reason": None,
    }


def _native_provenance(path, expected_sha, child_sha, review):
    path = Path(path)
    _require(
        path.is_file() and not path.is_symlink() and sha256_file(path) == expected_sha,
        "Native child receipt hash differs.",
    )
    native = _json(path)
    _require(
        native.get("artifact_sha256") == child_sha
        and isinstance(native.get("model_identity"), str)
        and native["model_identity"].strip()
        and isinstance(native.get("prompt_sha256"), str)
        and len(native["prompt_sha256"]) == 64
        and type(native.get("seed")) is int,
        "Native child receipt must bind actual artifact, model, prompt and seed.",
    )
    # This records the supplied pipeline's actual result; no checker invocation or override.
    present, flag = native.get("safety_checker_present"), native.get("safety_flagged")
    _require(
        (present is True and flag is False) or (present is False and flag is None),
        "Native child flag is rejected or unknown.",
    )
    _require(
        isinstance(review, dict)
        and review.get("candidate_sha256") == child_sha
        and review.get("native_receipt_sha256") == expected_sha
        and review.get("accepted") is True
        and isinstance(review.get("recognizable_forms"), list)
        and bool(review["recognizable_forms"])
        and all(isinstance(x, str) and x.strip() for x in review["recognizable_forms"])
        and isinstance(review.get("observation"), str)
        and len(review["observation"].strip()) >= 12,
        "Independent child requires exact actual named-form review before registration.",
    )
    return native


def prepare_child_registration(
    parent_path,
    candidate_path,
    workspace,
    geometry,
    candidate_bounds,
    *,
    native_receipt_path,
    native_receipt_sha256,
    candidate_review,
    output_size=None,
):
    """Seal actual registered candidate or hold; never generate or auto-accept it."""
    parent_path = Path(parent_path)
    candidate_path = Path(candidate_path)
    workspace = Path(workspace).absolute()
    _require(
        not workspace.exists()
        and not workspace.is_symlink()
        and parent_path.is_file()
        and candidate_path.is_file()
        and not parent_path.is_symlink()
        and not candidate_path.is_symlink(),
        "Registration needs fresh workspace and actual images.",
    )
    child_sha = sha256_file(candidate_path)
    native = _native_provenance(native_receipt_path, native_receipt_sha256, child_sha, candidate_review)
    with _rgb_file(parent_path) as parent, _rgb_file(candidate_path) as candidate:
        result, proof = register_independent_child(
            parent, candidate, geometry, candidate_bounds, output_size=output_size
        )
        receipt = {
            "schema": CHILD_SCHEMA,
            "geometry": geometry.to_dict(),
            "parent": {
                "file_sha256": sha256_file(parent_path),
                "pixel_sha256": _image_digest(parent),
            },
            "candidate": {
                "file_sha256": child_sha,
                "pixel_sha256": _image_digest(candidate),
                "native_receipt_sha256": native_receipt_sha256,
                "native": native,
                "review": candidate_review,
            },
            "registration": proof,
        }
        workspace.mkdir(parents=True, exist_ok=False)
        if result is not None:
            with result:
                receipt["registered"] = _save(result, workspace / "registered.png")
        _record(workspace / "registration.json", receipt)
    return receipt


def record_registered_child_review(workspace, review):
    """Second actual visual/motion acceptance; working-only output is never a native layer."""
    from filelock import FileLock

    workspace = Path(workspace).absolute()
    _require(
        workspace.is_dir() and not workspace.is_symlink(),
        "Unsafe registration workspace.",
    )
    with FileLock(str(workspace / "registration.lock"), timeout=0):
        _require(
            not (workspace / "registration.review.json").exists(),
            "Registered review already exists; no replay.",
        )
        return _record_review(workspace, review)


def _record_review(workspace, review):
    receipt = _json(workspace / "registration.json")
    proof = receipt.get("registration", {})
    artifact = receipt.get("registered", {})
    _require(
        receipt.get("schema") == CHILD_SCHEMA
        and proof.get("status") == "registered_candidate_review_required"
        and proof.get("registration") is True
        and proof.get("geometry_motion", {}).get("hard_pass") is True
        and proof.get("actual_coverage_fraction") == 1
        and artifact.get("file") == "registered.png",
        "Registration did not pass actual geometric gates.",
    )
    _require(
        isinstance(review, dict)
        and review.get("registration_sha256") == sha256_file(workspace / "registration.json")
        and review.get("registered_sha256") == artifact.get("sha256")
        and type(review.get("accepted")) is bool
        and type(review.get("registration_preserved")) is bool
        and type(review.get("motif_recognized")) is bool
        and isinstance(review.get("observation"), str)
        and len(review["observation"].strip()) >= 12,
        "Post-registration review must bind exact image/receipt and observation.",
    )
    if review["accepted"]:
        _require(
            review["registration_preserved"] and review["motif_recognized"],
            "Accepted registration needs motif and continuity approval.",
        )
    with _read_image(workspace, artifact, tuple(proof["output_size"])) as image:
        result = {
            "schema": CHILD_SCHEMA,
            "registration_sha256": review["registration_sha256"],
            "review": review,
            "status": "rejected",
        }
        if review["accepted"]:
            result["status"] = "reviewed_working_registration"
            if (
                proof.get("native_full_geometry") is True
                and list(image.size) == receipt["geometry"]["output_size"]
            ):
                with image.crop(receipt["geometry"]["nominal_crop"]) as crop:
                    result["nominal"] = _save(crop, workspace / "registered-nominal.png")
                result["status"] = "reviewed_full_registration"
        _record(workspace / "registration.review.json", result)
    return result


def main(argv=None):
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    register = sub.add_parser("register")
    register.add_argument("--parent", type=Path, required=True)
    register.add_argument("--candidate", type=Path, required=True)
    register.add_argument("--workspace", type=Path, required=True)
    register.add_argument("--parent-zoom", type=float, required=True)
    register.add_argument("--parent-bounds", type=float, nargs=4, required=True)
    register.add_argument("--candidate-bounds", type=float, nargs=4, required=True)
    register.add_argument("--output-size", type=int, nargs=2)
    register.add_argument("--native-receipt", type=Path, required=True)
    register.add_argument("--native-receipt-sha256", required=True)
    register.add_argument("--candidate-review", type=Path, required=True)
    review = sub.add_parser("review")
    review.add_argument("--workspace", type=Path, required=True)
    review.add_argument("--review", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "register":
            with _rgb_file(args.parent) as image:
                geo = OverscanGeometry(args.parent_zoom, tuple(args.parent_bounds), image.size)
            result = prepare_child_registration(
                args.parent,
                args.candidate,
                args.workspace,
                geo,
                args.candidate_bounds,
                native_receipt_path=args.native_receipt,
                native_receipt_sha256=args.native_receipt_sha256,
                candidate_review=_json(args.candidate_review),
                output_size=args.output_size,
            )
        else:
            result = record_registered_child_review(args.workspace, _json(args.review))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (UpscaleError, OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
