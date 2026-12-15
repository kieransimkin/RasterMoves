"""Model-free tests for the durable archive, logical hierarchy and virtual canvases."""
from io import BytesIO
import time

import numpy as np
from PIL import Image
import pytest

from rastermoves import moves
from rastermoves.moves_composite import Tree, compose, group_key, run_key, world_preview
from rastermoves.moves_receiver import History


class Publisher:
    def __init__(self, history, instance="a" * 32):
        self.history, self.instance, self.seq = history, instance, 0

    def add(self, im, *, stage="tile", workflow=None, role=None, **fields):
        self.seq += 1
        out = BytesIO()
        im.save(out, "PNG")
        m = dict(schema=1, encoding="png", instance_id=self.instance, pid=42, sequence=self.seq,
                 timestamp_ns=time.time_ns(), width=im.width, height=im.height, mode=im.mode,
                 canvas=list(im.size), rect=[0,0,*im.size], job_id="b"*32,
                 operation="upscale", stage=stage, **{})
        m.update(fields)
        if workflow:
            m.update(workflow=workflow, workflow_role=role)
        return self.history.put(dict(instance_id=self.instance,pid=42), m, out.getvalue())


def wf(node, *, run="zoom-run", kind="anchor", zoom=1, world=(0,0,1,1), parents=()):
    return dict(schema=1,id=run,node=node,label="FrameRudiments · Generative zoom",title=node,
                kind=kind,zoom=zoom,world_xywh=list(world),parents=list(parents))


def test_core_clips_halos_and_missing_regions(tmp_path):
    h=History(tmp_path/"archive"); p=Publisher(h)
    # Bright halo/padded margin must never leak into neighboring core.
    im=Image.new("RGB",(6,4),"red")
    im.paste((0,255,0),(1,0,4,3))
    a=p.add(im,canvas=[6,3],rect=[0,0,6,4],core=[1,0,3,3],pass_id="one",attempt=1)
    tree=Tree.read(h,run_key(a)); c=tree.nodes["job"].preferred()
    mosaic=compose(c,None)
    assert mosaic.size==(6,3)
    assert mosaic.getpixel((1,1))==(0,255,0,255)
    assert mosaic.getpixel((0,0))[3]==0 and mosaic.getpixel((4,1))[3]==0
    assert "Provisional" in c.status
    b=p.add(Image.new("RGB",(6,3),"blue"),stage="stitched",pass_id="one",attempt=1)
    c=Tree.read(h,run_key(b)).nodes["job"].preferred()
    assert compose(c,None).getpixel((0,0))==(0,0,255,255)
    assert c.complete==b and not c.fragments


def test_retry_stream_and_model_jobs_are_independent(tmp_path):
    h=History(tmp_path/"archive"); p=Publisher(h)
    a=p.add(Image.new("RGB",(2,2)),canvas=[4,4],pass_id="first",attempt=1,stream="rgb")
    p.add(Image.new("RGB",(2,2)),canvas=[4,4],pass_id="first",attempt=2,stream="rgb")
    p.add(Image.new("RGB",(2,2)),canvas=[4,4],pass_id="first",attempt=2,stream="alpha")
    p.add(Image.new("RGB",(2,2)),canvas=[4,4],pass_id="second",attempt=1,stream="rgb")
    tree=Tree.read(h,run_key(a)); assert len(tree.nodes["job"].groups)==4
    assert all(len(g.fragments)==1 for g in tree.nodes["job"].groups.values())


def test_registered_tree_cross_process_and_world_placement(tmp_path):
    h=History(tmp_path/"archive"); p=Publisher(h); p2=Publisher(h,"c"*32)
    root=p.add(Image.new("RGB",(8,8),"black"),stage="final",workflow=wf("root"),role="output")
    left=wf("left",zoom=2,world=(0,0,.5,.5),parents=("root",))
    right=wf("right",zoom=2,world=(.5,0,.5,.5),parents=("root",))
    l=p.add(Image.new("RGB",(4,4),"red"),stage="final",workflow=left,role="output")
    p2.add(Image.new("RGB",(4,4),"blue"),stage="final",workflow=right,role="cached")
    # A model final inside the workflow isn't a registered image replacement.
    p.add(Image.new("RGB",(4,4),"white"),stage="final",workflow=left)
    p2.add(Image.new("RGB",(4,4),"green"),stage="final",workflow=wf("right",run="other"),role="output")
    tree=Tree.read(h,run_key(root)); assert set(tree.nodes)=={"root","left","right"}
    assert tree.nodes["left"].parents==("root",)
    assert tree.nodes["left"].preferred().complete==l
    image,note=world_preview(tree,2,bounds=(8,4))
    assert image.size==(8,4)
    assert image.getpixel((1,1))==(255,0,0,255) and image.getpixel((6,1))==(0,0,255,255)
    assert "2 registered regions" in note
    assert len(h.workflow_keys())==2
    assert set(h.get(l.id).metadata["workflow"])==set(left)


def test_output_chunks_replace_provisional_and_survive_reopen(tmp_path):
    h=History(tmp_path/"archive"); p=Publisher(h); w=wf("pan",kind="pan",zoom=4)
    a=p.add(Image.new("RGB",(4,4),"red"),workflow=w,role="fragment",canvas=[8,4])
    p.add(Image.new("RGB",(4,4),"blue"),workflow=w,role="output",canvas=[8,4],tile_index=1,tile_count=2)
    p.add(Image.new("RGB",(4,4),"green"),workflow=w,role="output",canvas=[8,4],rect=[4,0,4,4],tile_index=2,tile_count=2)
    tree=Tree.read(History(h.root),run_key(a)); c=tree.nodes["pan"].preferred(); im=compose(c,None)
    assert c.output_fragments and len(c.fragments)==2 and c.expected==2
    assert im.getpixel((0,0))==(0,0,255,255) and im.getpixel((7,3))==(0,128,0,255)
    assert "Producer output fragments" in c.status


def test_virtual_canvas_does_not_allocate_native_size(tmp_path):
    h=History(tmp_path/"archive"); p=Publisher(h)
    a=p.add(Image.new("RGB",(4,4)),canvas=[1_000_000,1_000_000],workflow=wf("pan",kind="pan"),role="fragment")
    c=Tree.read(h,run_key(a)).nodes["pan"].preferred()
    assert compose(c,(100,100)).size==(100,100)
    with pytest.raises(ValueError,match="native export budget"):
        compose(c,None)


def test_scope_nesting_and_independent_jobs(monkeypatch):
    monkeypatch.setenv("RASTERMOVES_MOVES","0")
    @moves.bitmap_job("a")
    def job():
        return moves._job.get(), moves._workflow.get()
    assert moves._workflow.get() is None
    with moves.workflow_scope("run","parent",label="zoom",title="parent",world_xywh=(0,0,1,1)):
        one, meta=job(); two, _=job()
        assert one!=two and meta["node"]=="parent"
        with moves.workflow_scope("run","child",label="zoom",title="child",parents=("parent",)):
            assert job()[1]["parents"]==["parent"]
        assert job()[1]["node"]=="parent"
    assert moves._workflow.get() is None and moves._job.get() is None


def test_malformed_registration_never_creates_workflow(tmp_path):
    h=History(tmp_path/"archive"); p=Publisher(h)
    w=wf("../outside"); f=p.add(Image.new("RGB",(4,4)),workflow=w,role="output")
    assert "workflow" not in f.metadata
    assert run_key(f).startswith("job/")
