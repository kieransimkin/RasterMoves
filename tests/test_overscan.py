import numpy as np
from PIL import Image
import pytest

from rastermoves.refinement import overscan as o
from rastermoves.errors import UpscaleError


def test_registered_rectangle():
    g=o.OverscanGeometry(4,(.25,.125,.5,.75),(96,64)).to_dict()
    assert g["zoom"]==8 and g["full_bounds"]==[.25,.125,.5,.75]
    assert g["nominal_bounds"]==[.375,.3125,.25,.375]
    assert g["output_size"]==[192,128] and g["nominal_crop"]==[48,32,144,96]


def test_rectangular_band_removes_low_frequency():
    h,w=128,192
    x=np.arange(w)[None,:]
    base=np.full((h,w,3),128,np.uint8)
    candidate=np.broadcast_to((128+35*np.sin(2*np.pi*.3125*x)+20*np.sin(2*np.pi*.0625*x))[...,None],base.shape).astype(np.uint8)
    with Image.fromarray(base) as a,Image.fromarray(candidate) as b:
        result,qa=o.band_limited_detail(a,b,nominal_size=(96,64))
        with result:
            d=np.asarray(result,dtype=np.float32)-base
            assert qa["band_energy_fraction"]>.95
            assert qa["cutoff_frequency_xy"]==[.25,.25]
            assert min(qa["region_rms"])>.5
            assert abs(d.mean())<2


@pytest.fixture
def fake(tmp_path,monkeypatch):
    src=tmp_path/"parent.png"; root=tmp_path/"turbo"; root.mkdir()
    Image.new("RGB",(96,64),(100,130,160)).save(src)
    calls=[]
    inventory={"fake":True}
    monkeypatch.setattr(o,"turbo_identity",lambda *_:inventory)
    def structure(parent,geo,opts,cache,progress):
        calls.append("structure")
        return parent.resize(tuple(geo.to_dict()["output_size"])),{"kind":"whole-field-sd15-canny-registered-transport"}
    monkeypatch.setattr(o,"_native_structure",structure)
    class Predictor:
        def __init__(self,*a,**k): pass
        def predict(self,image,*,seed):
            calls.append(seed)
            data=np.asarray(image,np.float32)
            x=np.arange(data.shape[1])[None,:]
            data+=30*np.sin(2*np.pi*.3125*x)[...,None]
            return Image.fromarray(np.rint(np.clip(data,0,255)).astype(np.uint8)),{
                "kind":"sd-turbo-img2img-native","model":inventory,"executed_denoising_steps":1,
                "timesteps":[499.0],"safety_flagged":False}
        def close(self): pass
    monkeypatch.setattr(o,"TurboDetail",Predictor)
    geo=o.OverscanGeometry(1,(0,0,1,1),(96,64))
    opts=o.OverscanOptions("structure","detail",detail_tile=128,detail_overlap=32)
    return src,tmp_path/"work",geo,opts,root,calls


def test_real_entrypoint_resumes_only_missing(fake):
    src,work,geo,opts,root,calls=fake
    r=o.run_overscan_layer(src,work,geo,opts,turbo_root=root,max_new_tiles=1)
    assert r["status"]=="incomplete" and not (work/"final.json").exists()
    assert len(calls)==2
    r=o.run_overscan_layer(src,work,geo,opts,turbo_root=root,resume=True)
    assert r["status"]=="accepted" and r["completed_tiles"]==2
    assert len(calls)==3
    with Image.open(work/"full.png") as full,Image.open(work/"nominal.png") as nominal:
        assert full.crop((48,32,144,96)).tobytes()==nominal.tobytes()
    assert o.run_overscan_layer(src,work,geo,opts,turbo_root=root,resume=True)==r
    assert len(calls)==3
    (work/"tiles/00000.png").write_bytes(b"bad")
    with pytest.raises(UpscaleError,match="hash"):
        o.run_overscan_layer(src,work,geo,opts,turbo_root=root,resume=True)
    assert len(calls)==3


def test_unmatched_intent_no_native_retry(fake):
    src,work,geo,opts,root,calls=fake
    o.run_overscan_layer(src,work,geo,opts,turbo_root=root,max_new_tiles=1)
    (work/"tiles/00000.receipt.json").unlink()
    with pytest.raises(UpscaleError,match="receipt"):
        o.run_overscan_layer(src,work,geo,opts,turbo_root=root,resume=True)
    assert len(calls)==2


def test_cli_geometry_only(fake,monkeypatch,capsys):
    from rastermoves import cli
    import json
    src,work,geo,opts,root,calls=fake
    monkeypatch.setattr(cli,"ensure_service",lambda:None)
    assert cli.main(["overscan-layer",str(src),"-o",str(work),"--parent-zoom","1",
        "--parent-bounds","0","0","1","1","--structure-prompt","structure",
        "--detail-prompt","detail","--turbo-root",str(root),"--dry-run"])==0
    assert json.loads(capsys.readouterr().out)["geometry"]["output_size"]==[192,128]
    assert not work.exists() and calls==[]


def test_actual_cpu_flow_registered_rectangular():
    pytest.importorskip("skimage")
    h,w=128,192
    y,x=np.indices((h,w))
    a=(120+25*np.sin(x/7)+25*np.cos(y/5)+10*np.sin(x*2)).astype(np.uint8)
    arr=np.repeat(a[...,None],3,axis=2)
    with Image.fromarray(arr) as source,Image.fromarray(arr) as target:
        result,qa=o.transport_structure(source,target,flow_edge=64)
        with result:
            assert result.size==(w,h)
            assert min(qa["bidirectional_consistency"])>.99
            assert qa["inherited_edge_recall"]>.95
            assert qa["lowfrequency_mean_luma_error"]<4


@pytest.mark.parametrize("module", ["rastermoves.conditioning","rastermoves.pipeline","rastermoves.cli"])
def test_import_order_and_lazy_public_api(module):
    import subprocess,sys
    subprocess.run([sys.executable,"-B","-c",
        f"import {module}; from rastermoves.refinement import OverscanGeometry, OverscanOptions, run_overscan_layer; "
        "import sys; assert not any(n in sys.modules for n in ('torch','diffusers','transformers','accelerate'))"],
        check=True)


def _saturated_fixture(edge):
    y,x=np.indices((128,192))
    a=np.repeat(np.where((x//32)%2,edge,255-edge).astype(np.uint8)[...,None],3,axis=2)
    b=np.clip(a.astype(float)+20*np.sin(x*2*np.pi*.3125)[...,None],0,255).astype(np.uint8)
    return Image.fromarray(a),Image.fromarray(b)


def test_gamut_projection_repairs_real_saturation_without_lowering_gate():
    a,b=_saturated_fixture(5)
    with a,b:
        result,qa=o.band_limited_detail(a,b,nominal_size=(96,64))
    with result:
        assert result.size==(192,128)
        projection=qa["gamut_projection"]
        assert projection["accepted"] and len(projection["attempts"])==1
        assert .88<projection["initial"]["band_energy_fraction"]<.90
        assert projection["initial"]["clipped_channel_fraction"]>.40
        assert qa["band_energy_fraction"]>.94
        assert qa["luma_rms"]>=1
        assert sum(v>=.5 for v in qa["region_rms"])>=12


def test_gamut_projection_does_not_launder_unrepairable_residual():
    a,b=_saturated_fixture(0)
    with a,b:
        result,qa=o.band_limited_detail(a,b,nominal_size=(96,64))
    with result:
        assert qa["band_energy_fraction"]<.9
        assert not qa["gamut_projection"]["accepted"]
        assert 1<=len(qa["gamut_projection"]["attempts"])<=8


def test_gamut_projection_preserves_original_passing_output():
    import hashlib
    h,w=128,192
    x=np.arange(w)[None,:]
    base=np.full((h,w,3),128,np.uint8)
    candidate=np.broadcast_to((128+35*np.sin(2*np.pi*.3125*x)+20*np.sin(2*np.pi*.0625*x))[...,None],base.shape).astype(np.uint8)
    with Image.fromarray(base) as a,Image.fromarray(candidate) as b:
        result,qa=o.band_limited_detail(a,b,nominal_size=(96,64))
    with result:
        assert "gamut_projection" not in qa
        # Hash of exact original merged native implementation on this input.
        assert hashlib.sha256(result.tobytes()).hexdigest()=="6d4f509a35ee5be27fd189168501d87949cdbcd02096cbb775e2e698723eb384"


def test_passing_clipped_output_is_not_reprojected():
    import hashlib
    a,b=_saturated_fixture(6)
    with a,b:
        result,qa=o.band_limited_detail(a,b,nominal_size=(96,64))
    with result:
        assert qa["band_energy_fraction"]>=.90 and qa["clipped_channel_fraction"]>.40
        assert "gamut_projection" not in qa
        assert hashlib.sha256(result.tobytes()).hexdigest()=="37331dbefd7355000053d90e0fdb8e5dc2463b6db49400fa353c003b093f3ab4"
