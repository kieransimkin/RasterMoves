import hashlib
import numpy as np
import pytest
from PIL import Image
from rastermoves.errors import UpscaleError
from rastermoves.refinement.coarse_correction import (
    prepare_reviewed_coarse_candidate, project_coarse_residual,
)


@pytest.mark.parametrize("shape", [(160, 256), (257, 161)])
def test_registered_full_field_frequency_preservation(shape):
    y, x = np.indices(shape)
    base = np.full((*shape, 3), 120, np.uint8)
    wave = 20*np.cos(x*np.pi/2)*np.cos(y*np.pi/2)
    before = np.uint8(np.rint(120+24+wave))[..., None].repeat(3, axis=-1)
    result, m = project_coarse_residual(base, before)
    assert m["retention_pass"] and m["actual_mid_high_energy_retained"] >= .90
    assert abs(float(result.mean())-126) < 1
    assert np.array_equal(base, np.full_like(base, 120))
    assert abs(float(before.mean())-144) < 1


def test_no_mid_high_and_wrong_geometry_hold():
    a = np.full((64, 96, 3), 120, np.uint8)
    with pytest.raises(UpscaleError, match="No actual"):
        project_coarse_residual(a, a)
    with pytest.raises(UpscaleError, match="same full"):
        project_coarse_residual(a, a[:, :-1])


def test_single_immutable_supervised_attempt(tmp_path):
    from rastermoves.downloads import sha256_file
    y, x = np.indices((160, 256))
    a = np.full((160, 256, 3), 120, np.uint8)
    b = np.uint8(np.rint(144+20*np.cos(x*np.pi/2)*np.cos(y*np.pi/2)))[..., None].repeat(3, -1)
    pa, pb = tmp_path/"base.png", tmp_path/"native.png"
    Image.fromarray(a).save(pa)
    Image.fromarray(b).save(pb)
    e = {"baseline_sha256": sha256_file(pa), "candidate_sha256": sha256_file(pb),
         "native_matched": True, "native_flagged": None, "temporal_pass": True,
         "inherited_edge_recall": .8, "visual_motif_accepted": True,
         "failed_gates": ["coarse", "flow"]}
    for name in ("native_receipt", "geometry_hold", "temporal_receipt", "visual_review"):
        p = tmp_path/f"{name}.json"
        p.write_text(name)
        e[name] = {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    out = tmp_path/"coarse-projection-correction"
    for bad in ({"temporal_pass": False}, {"native_flagged": True},
                {"failed_gates": ["edge"]}, {"visual_motif_accepted": False}):
        with pytest.raises(UpscaleError, match="Correction admitted"):
            prepare_reviewed_coarse_candidate(baseline_path=pa, candidate_path=pb,
                evidence={**e, **bad}, output_directory=out)
    assert not out.exists()
    r = prepare_reviewed_coarse_candidate(baseline_path=pa, candidate_path=pb,
        evidence=e, output_directory=out)
    assert r["retention_pass"] and r["accepted"] is False
    assert sha256_file(pa) == e["baseline_sha256"] and sha256_file(pb) == e["candidate_sha256"]
    with pytest.raises(UpscaleError, match="already attempted"):
        prepare_reviewed_coarse_candidate(baseline_path=pa, candidate_path=pb,
            evidence=e, output_directory=out)
