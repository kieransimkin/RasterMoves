"""One supervised full-field coarse residual correction, never an acceptance gate."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..downloads import sha256_file
from ..errors import UpscaleError


def _require(ok, message):
    if not ok:
        raise UpscaleError(message)


def project_coarse_residual(baseline, candidate):
    """Fixed DCT-II correction at QA-equivalent sigma 3/384 per axis.

    Accept same registered RGB8 field; no crop, mask, fade, or RGB paste.
    Return the quantized corrected field and diagnostic retention metrics.
    """
    from scipy.fft import dctn, idctn

    a, v = np.asarray(baseline), np.asarray(candidate)
    _require(a.dtype == v.dtype == np.uint8 and a.shape == v.shape
             and a.ndim == 3 and a.shape[-1] == 3 and min(a.shape[:2]) >= 8,
             "Require same full registered RGB8 fields.")
    h, w = a.shape[:2]
    # The exact published QA reference uses Gaussian sigma 3 at 384x384.
    fy = np.arange(h, dtype=np.float32) / (2*h)
    fx = np.arange(w, dtype=np.float32) / (2*w)
    response = np.exp(-2*np.pi**2*((fy[:, None]*(3*h/384))**2
                                  + (fx[None, :]*(3*w/384))**2))
    gain = 1 - .75*response
    high = response <= .05
    base = a.astype(np.float32)
    residual = v.astype(np.float32) - base
    # Match the proven OpenCV DCT for even registered fields; scipy supports odd fields.
    if h % 2 == 0 and w % 2 == 0:
        import cv2

        def forward(value):
            return np.stack([cv2.dct(value[..., j]) for j in range(3)], axis=-1)

        def inverse(value):
            return np.stack([cv2.idct(value[..., j]) for j in range(3)], axis=-1)
    else:
        def forward(value):
            return dctn(value, type=2, axes=(0, 1), norm="ortho")

        def inverse(value):
            return idctn(value, type=2, axes=(0, 1), norm="ortho")
    before = forward(residual)
    old_hi = float(np.sum(before[high]**2))
    old_total = float(np.sum(before**2))
    _require(old_hi > 0 and old_total > 0, "No actual mid/high source residual to preserve.")
    projected = inverse(before*gain[..., None])
    result = np.uint8(np.rint(np.clip(base+projected, 0, 255)))
    after = forward(result.astype(np.float32)-base)
    metrics = {
        "actual_mid_high_energy_retained": float(np.sum(after[high]**2))/old_hi,
        "actual_mid_high_projection": float(np.sum(before[high]*after[high]))/old_hi,
        "total_residual_energy_retained": float(np.sum(after**2))/old_total,
    }
    metrics["retention_pass"] = metrics["actual_mid_high_energy_retained"] >= .90
    return result, metrics


def prepare_reviewed_coarse_candidate(*, baseline_path, candidate_path, evidence,
                                      output_directory):
    """Produce one separately journaled correction for a genuine held candidate.

    Evidence states are supplied by the caller's existing hard gates and visual
    review, not inferred by this helper. Evidence files and all source hashes
    are bound before work. A pre-existing sibling output directory is a hold:
    no overwriting, retrying or replacing the original. Never implies acceptance.
    """
    required = {"baseline_sha256", "candidate_sha256", "native_receipt",
                "geometry_hold", "temporal_receipt", "visual_review",
                "native_matched", "native_flagged", "temporal_pass",
                "inherited_edge_recall", "visual_motif_accepted", "failed_gates"}
    _require(isinstance(evidence, dict) and set(evidence) == required,
             "Complete explicit correction admission evidence required.")
    _require(evidence["native_matched"] is True
             and (evidence["native_flagged"] is False or evidence["native_flagged"] is None)
             and evidence["temporal_pass"] is True
             and type(evidence["inherited_edge_recall"]) in (float, int)
             and .75 <= evidence["inherited_edge_recall"] <= 1
             and evidence["visual_motif_accepted"] is True
             and isinstance(evidence["failed_gates"], list)
             and bool(evidence["failed_gates"])
             and all(isinstance(x, str) and x in {"coarse", "flow"}
                     for x in evidence["failed_gates"]),
             "Correction admitted only for actual visually approved, matched native "
             "candidate with temporal pass, inherited edges and coarse/flow-only hold.")
    baseline_path, candidate_path = Path(baseline_path), Path(candidate_path)
    _require(sha256_file(baseline_path) == evidence["baseline_sha256"]
             and sha256_file(candidate_path) == evidence["candidate_sha256"],
             "Source hash mismatch.")
    for name in ("native_receipt", "geometry_hold", "temporal_receipt", "visual_review"):
        item = evidence[name]
        _require(isinstance(item, dict) and set(item) == {"path", "sha256"}
                 and sha256_file(Path(item["path"])) == item["sha256"],
                 f"Missing or changed {name}.")
    output = Path(output_directory)
    _require(output.resolve().parent == candidate_path.resolve().parent,
             "Correction must be a distinct sibling in the original depth directory.")
    # Atomically reserve exactly one correction location for this depth.
    _require(output.name == "coarse-projection-correction", "Use the reserved correction directory.")
    try:
        output.mkdir()
    except FileExistsError as exc:
        raise UpscaleError("Correction already attempted; preserve the original and stop.") from exc
    (output / "intent.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    with Image.open(baseline_path) as a, Image.open(candidate_path) as v:
        _require(a.mode == v.mode == "RGB", "Require actual registered RGB fields.")
        corrected, metrics = project_coarse_residual(np.asarray(a), np.asarray(v))
    result = output / "candidate.png"
    Image.fromarray(corrected).save(result)
    receipt = {"schema": "rastermoves.coarse-residual-correction/1",
               "candidate_sha256": sha256_file(result),
               "intent_sha256": sha256_file(output / "intent.json"),
               **metrics, "accepted": False,
               "requires": ["unchanged-hard-geometry", "unchanged-temporal-policy",
                            "new-visual-motif-review"]}
    (output / "candidate.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt
