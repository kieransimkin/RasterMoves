import numpy as np
import pytest
from danceflow_vibeflow.cues import publish_cue as real_publish_cue
from PIL import Image

from rastermoves.errors import UpscaleError
from rastermoves.refinement import overscan as o


@pytest.fixture(autouse=True)
def fake_notifications(monkeypatch):
    from danceflow_vibeflow import cues

    from rastermoves import moves

    messages, bitmaps, starts = [], [], []
    monkeypatch.setattr(moves, "ensure_service", lambda **_kw: starts.append(True))
    monkeypatch.setattr(moves, "has_subscribers", lambda **_kw: True)
    monkeypatch.setattr(
        moves,
        "publish_bitmap",
        lambda image, stage, **fields: bitmaps.append((image.size, image.tobytes(), stage, fields)),
    )
    monkeypatch.setattr(cues, "publish_cue", lambda **fields: messages.append(fields))
    return messages, bitmaps, starts


def test_fast_native_layout_is_not_preview_or_interpolated_geometry():
    square = o.OverscanGeometry.for_fast_output(1, (0, 0, 1, 1), (384, 216)).to_dict()
    assert square["nominal_size"] == [768, 768] and square["output_size"] == [
        1536,
        1536,
    ]
    wide = o.OverscanGeometry.for_fast_output(1, (0, 0, 1, 0.5625), (3840, 2160)).to_dict()
    assert wide["nominal_size"] == [7680, 4320] and wide["output_size"] == [15360, 8640]
    native = o.OverscanGeometry.for_fast_output(1, (0, 0, 1, 1), (384, 216), supersample=1).to_dict()
    assert native["nominal_size"] == [384, 384]
    with pytest.raises(UpscaleError):
        o.OverscanGeometry.for_fast_output(1, (0, 0, 1, 1), (384, 216), supersample=0)
    # Planning is not resource approval; existing generation limit remains intact.
    with pytest.raises(UpscaleError, match="pixel limit"):
        o.OverscanOptions("a", "b").validate(
            o.OverscanGeometry.for_fast_output(1, (0, 0, 1, 0.5625), (3840, 2160))
        )


def test_fast_native_geometry_cli_and_parent_guard(tmp_path):
    import json
    import subprocess
    import sys

    argv = [
        sys.executable,
        "-m",
        "rastermoves",
        "fast-overscan-plan",
        "--parent-zoom",
        "1",
        "--parent-bounds",
        "0",
        "0",
        "1",
        "1",
        "--output-size",
        "384",
        "216",
    ]
    r = json.loads(subprocess.check_output(argv))
    assert r["composite_size"] == [768, 432] and r["geometry"]["output_size"] == [
        1536,
        1536,
    ]
    assert r["status"] == "geometry-only" and r["within_default_layer_limit"]
    parent = tmp_path / "parent.png"
    Image.new("RGB", (64, 64)).save(parent)
    args = [
        sys.executable,
        "-m",
        "rastermoves",
        "overscan-layer",
        str(parent),
        "-o",
        str(tmp_path / "new"),
        "--parent-zoom",
        "1",
        "--parent-bounds",
        "0",
        "0",
        "1",
        "1",
        "--structure-prompt",
        "a",
        "--detail-prompt",
        "b",
        "--turbo-root",
        str(tmp_path / "weights"),
        "--fast-output-size",
        "384",
        "216",
        "--dry-run",
    ]
    failed = subprocess.run(args, capture_output=True)
    assert failed.returncode != 0 and not (tmp_path / "new").exists()


def test_registered_rectangle():
    g = o.OverscanGeometry(4, (0.25, 0.125, 0.5, 0.75), (96, 64)).to_dict()
    assert g["zoom"] == 8 and g["full_bounds"] == [0.25, 0.125, 0.5, 0.75]
    assert g["nominal_bounds"] == [0.375, 0.3125, 0.25, 0.375]
    assert g["output_size"] == [192, 128] and g["nominal_crop"] == [48, 32, 144, 96]


def test_rectangular_band_removes_low_frequency():
    h, w = 128, 192
    x = np.arange(w)[None, :]
    base = np.full((h, w, 3), 128, np.uint8)
    candidate = np.broadcast_to(
        (128 + 35 * np.sin(2 * np.pi * 0.3125 * x) + 20 * np.sin(2 * np.pi * 0.0625 * x))[..., None],
        base.shape,
    ).astype(np.uint8)
    with Image.fromarray(base) as a, Image.fromarray(candidate) as b:
        result, qa = o.band_limited_detail(a, b, nominal_size=(96, 64))
        with result:
            d = np.asarray(result, dtype=np.float32) - base
            assert qa["band_energy_fraction"] > 0.95
            assert qa["cutoff_frequency_xy"] == [0.25, 0.25]
            assert min(qa["region_rms"]) > 0.5
            assert abs(d.mean()) < 2


@pytest.fixture
def fake(tmp_path, monkeypatch):
    src = tmp_path / "parent.png"
    root = tmp_path / "turbo"
    root.mkdir()
    Image.new("RGB", (96, 64), (100, 130, 160)).save(src)
    calls = []
    inventory = {"fake": True}
    monkeypatch.setattr(o, "turbo_identity", lambda *_: inventory)

    def structure(parent, geo, opts, cache, progress):
        calls.append("structure")
        # Production native SPAN/Refiner use the same policy for previews.
        from rastermoves.notifications import publish_bitmap

        publish_bitmap(parent, "tile")
        return parent.resize(tuple(geo.to_dict()["output_size"])), {
            "kind": "whole-field-sd15-canny-registered-transport"
        }

    monkeypatch.setattr(o, "_native_structure", structure)

    class Predictor:
        def __init__(self, *a, **k):
            pass

        def predict(self, image, *, seed):
            calls.append(seed)
            data = np.asarray(image, np.float32)
            x = np.arange(data.shape[1])[None, :]
            data += 30 * np.sin(2 * np.pi * 0.3125 * x)[..., None]
            return Image.fromarray(np.rint(np.clip(data, 0, 255)).astype(np.uint8)), {
                "kind": "sd-turbo-img2img-native",
                "model": inventory,
                "executed_denoising_steps": 1,
                "timesteps": [499.0],
                "safety_checker_present": False,
                "safety_flagged": None,
            }

        def close(self):
            pass

    monkeypatch.setattr(o, "TurboDetail", Predictor)
    geo = o.OverscanGeometry(1, (0, 0, 1, 1), (96, 64))
    opts = o.OverscanOptions("structure", "detail", detail_tile=128, detail_overlap=32)
    return src, tmp_path / "work", geo, opts, root, calls


def test_real_entrypoint_resumes_only_missing(fake):
    src, work, geo, opts, root, calls = fake
    r = o.run_overscan_layer(src, work, geo, opts, turbo_root=root, max_new_tiles=1)
    assert r["status"] == "incomplete" and not (work / "final.json").exists()
    assert len(calls) == 2
    r = o.run_overscan_layer(src, work, geo, opts, turbo_root=root, resume=True)
    assert r["status"] == "accepted" and r["completed_tiles"] == 2
    assert len(calls) == 3
    with (
        Image.open(work / "full.png") as full,
        Image.open(work / "nominal.png") as nominal,
    ):
        assert full.crop((48, 32, 144, 96)).tobytes() == nominal.tobytes()
    assert o.run_overscan_layer(src, work, geo, opts, turbo_root=root, resume=True) == r
    assert len(calls) == 3
    (work / "tiles/00000.png").write_bytes(b"bad")
    with pytest.raises(UpscaleError, match="hash"):
        o.run_overscan_layer(src, work, geo, opts, turbo_root=root, resume=True)
    assert len(calls) == 3


def test_unmatched_intent_no_native_retry(fake):
    src, work, geo, opts, root, calls = fake
    o.run_overscan_layer(src, work, geo, opts, turbo_root=root, max_new_tiles=1)
    (work / "tiles/00000.receipt.json").unlink()
    with pytest.raises(UpscaleError, match="receipt"):
        o.run_overscan_layer(src, work, geo, opts, turbo_root=root, resume=True)
    assert len(calls) == 2


def test_cli_geometry_only(fake, monkeypatch, capsys):
    import json

    from rastermoves import cli

    src, work, geo, opts, root, calls = fake
    monkeypatch.setattr(cli, "ensure_service", lambda: None)
    assert (
        cli.main(
            [
                "overscan-layer",
                str(src),
                "-o",
                str(work),
                "--parent-zoom",
                "1",
                "--parent-bounds",
                "0",
                "0",
                "1",
                "1",
                "--structure-prompt",
                "structure",
                "--detail-prompt",
                "detail",
                "--turbo-root",
                str(root),
                "--dry-run",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["geometry"]["output_size"] == [192, 128]
    assert not work.exists() and calls == []


def test_actual_cpu_flow_registered_rectangular():
    pytest.importorskip("skimage")
    h, w = 128, 192
    y, x = np.indices((h, w))
    a = (120 + 25 * np.sin(x / 7) + 25 * np.cos(y / 5) + 10 * np.sin(x * 2)).astype(np.uint8)
    arr = np.repeat(a[..., None], 3, axis=2)
    with Image.fromarray(arr) as source, Image.fromarray(arr) as target:
        result, qa = o.transport_structure(source, target, flow_edge=64)
        with result:
            assert result.size == (w, h)
            assert min(qa["bidirectional_consistency"]) > 0.99
            assert qa["inherited_edge_recall"] > 0.95
            assert qa["lowfrequency_mean_luma_error"] < 4


@pytest.mark.parametrize("module", ["rastermoves.conditioning", "rastermoves.pipeline", "rastermoves.cli"])
def test_import_order_and_lazy_public_api(module):
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            f"import {module}; from rastermoves.refinement import OverscanGeometry, OverscanOptions, run_overscan_layer; "
            "import sys; assert not any(n in sys.modules for n in ('torch','diffusers','transformers','accelerate'))",
        ],
        check=True,
    )


def _saturated_fixture(edge):
    y, x = np.indices((128, 192))
    a = np.repeat(np.where((x // 32) % 2, edge, 255 - edge).astype(np.uint8)[..., None], 3, axis=2)
    b = np.clip(a.astype(float) + 20 * np.sin(x * 2 * np.pi * 0.3125)[..., None], 0, 255).astype(np.uint8)
    return Image.fromarray(a), Image.fromarray(b)


def test_gamut_projection_repairs_real_saturation_without_lowering_gate():
    a, b = _saturated_fixture(5)
    with a, b:
        result, qa = o.band_limited_detail(a, b, nominal_size=(96, 64))
    with result:
        assert result.size == (192, 128)
        projection = qa["gamut_projection"]
        assert projection["accepted"] and len(projection["attempts"]) == 1
        assert 0.88 < projection["initial"]["band_energy_fraction"] < 0.90
        assert projection["initial"]["clipped_channel_fraction"] > 0.40
        assert qa["band_energy_fraction"] > 0.94
        assert qa["luma_rms"] >= 1
        assert sum(v >= 0.5 for v in qa["region_rms"]) >= 12


def test_gamut_projection_does_not_launder_unrepairable_residual():
    a, b = _saturated_fixture(0)
    with a, b:
        result, qa = o.band_limited_detail(a, b, nominal_size=(96, 64))
    with result:
        assert qa["band_energy_fraction"] < 0.9
        assert not qa["gamut_projection"]["accepted"]
        assert 1 <= len(qa["gamut_projection"]["attempts"]) <= 8


def test_gamut_projection_preserves_original_passing_output():
    import hashlib

    h, w = 128, 192
    x = np.arange(w)[None, :]
    base = np.full((h, w, 3), 128, np.uint8)
    candidate = np.broadcast_to(
        (128 + 35 * np.sin(2 * np.pi * 0.3125 * x) + 20 * np.sin(2 * np.pi * 0.0625 * x))[..., None],
        base.shape,
    ).astype(np.uint8)
    with Image.fromarray(base) as a, Image.fromarray(candidate) as b:
        result, qa = o.band_limited_detail(a, b, nominal_size=(96, 64))
    with result:
        assert "gamut_projection" not in qa
        # Hash of exact original merged native implementation on this input.
        assert (
            hashlib.sha256(result.tobytes()).hexdigest()
            == "6d4f509a35ee5be27fd189168501d87949cdbcd02096cbb775e2e698723eb384"
        )


def test_passing_clipped_output_is_not_reprojected():
    import hashlib

    a, b = _saturated_fixture(6)
    with a, b:
        result, qa = o.band_limited_detail(a, b, nominal_size=(96, 64))
    with result:
        assert qa["band_energy_fraction"] >= 0.90 and qa["clipped_channel_fraction"] > 0.40
        assert "gamut_projection" not in qa
        assert (
            hashlib.sha256(result.tobytes()).hexdigest()
            == "37331dbefd7355000053d90e0fdb8e5dc2463b6db49400fa353c003b093f3ab4"
        )


def test_native_notification_acceptance_and_checkpoint(fake, fake_notifications, monkeypatch):
    from danceflow_vibeflow import cues

    if not hasattr(cues, "checked_progress"):
        pytest.skip("progress card API requires VibeFlow 0.3.4")
    messages, bitmaps, starts = fake_notifications
    src, work, geo, opts, root, calls = fake
    o.run_overscan_layer(src, work, geo, opts, turbo_root=root, max_new_tiles=1)
    assert not bitmaps and starts
    group1 = [x["progress"] for x in messages]
    assert len({x["update_id"] for x in group1}) == 1
    assert group1[-1]["state"] == "completed" and group1[-1]["value"] == 1 and group1[-1]["maximum"] == 2
    assert "layer incomplete" in messages[-1]["summary"]
    messages.clear()
    # Observe the exact publication boundary, not an unsealed preview.
    from rastermoves import moves

    publish = moves.publish_bitmap

    def check_sealed(image, stage, **fields):
        assert (work / "final.json").is_file()
        publish(image, stage, **fields)

    monkeypatch.setattr(moves, "publish_bitmap", check_sealed)
    r = o.run_overscan_layer(src, work, geo, opts, turbo_root=root, resume=True)
    assert r["status"] == "accepted" and len(bitmaps) == 1
    with Image.open(work / "nominal.png") as nominal:
        assert bitmaps[0][:3] == (nominal.size, nominal.tobytes(), "final")
    assert bitmaps[0][3]["stream"] == "accepted_nominal"
    group2 = [x["progress"] for x in messages]
    assert len({x["update_id"] for x in group2}) == 1
    assert group2[0]["update_id"] != group1[0]["update_id"]
    assert [x["revision"] for x in group2] == sorted({x["revision"] for x in group2})
    assert group2[-1]["state"] == "completed" and group2[-1]["value"] == 2
    assert all(x["producer"] == "RasterMoves" for x in messages)
    assert not any(str(src) in repr(x) or str(work) in repr(x) for x in messages)
    assert o.run_overscan_layer(src, work, geo, opts, turbo_root=root, resume=True) == r
    assert len(bitmaps) == 1


def test_legacy_producer_fallback_and_no_subscriber(fake, fake_notifications, monkeypatch):
    from danceflow_vibeflow import cues

    from rastermoves import moves

    monkeypatch.delattr(cues, "checked_progress", raising=False)
    monkeypatch.setattr(moves, "has_subscribers", lambda **kw: False)
    src, work, geo, opts, root, calls = fake
    messages, bitmaps, starts = fake_notifications
    r = o.run_overscan_layer(src, work, geo, opts, turbo_root=root)
    assert r["status"] == "accepted" and starts and not bitmaps
    assert len(messages) == 2 and all("progress" not in m for m in messages)
    assert messages[-1]["details"]["status"] == "completed"


def test_transport_unavailable_does_not_affect_acceptance(fake, monkeypatch):
    from danceflow_vibeflow import cues

    from rastermoves import moves

    def unavailable(*a, **k):
        raise OSError("private socket path")

    monkeypatch.setattr(cues, "publish_cue", unavailable)
    monkeypatch.setattr(moves, "publish_bitmap", unavailable)
    src, work, geo, opts, root, calls = fake
    assert o.run_overscan_layer(src, work, geo, opts, turbo_root=root)["status"] == "accepted"


def test_progress_failure_is_terminal_not_accepted(fake, fake_notifications):
    src, work, geo, opts, root, calls = fake
    messages, bitmaps, starts = fake_notifications
    with pytest.raises(UpscaleError):
        o.run_overscan_layer(src, work, geo, opts, turbo_root=root, max_new_tiles=0)
    assert not bitmaps
    assert (
        messages[-1].get("progress", {}).get("state", messages[-1].get("details", {}).get("status"))
        == "failed"
    )


def test_progress_coalesces_fast_tiles(fake_notifications, monkeypatch):
    from danceflow_vibeflow import cues

    from rastermoves import notifications as n

    if not hasattr(cues, "checked_progress"):
        pytest.skip("progress card API requires VibeFlow 0.3.4")
    monkeypatch.setattr(n.time, "monotonic", lambda: 0.0)
    notice = n.OverscanProgress()
    for count in range(101):
        notice.tiles(count, 100)
    messages, _, _ = fake_notifications
    assert len(messages) == 21
    assert [x["progress"]["value"] for x in messages] == list(range(0, 101, 5))


def test_actual_released_cue_schema_with_fake_queue(fake_notifications, monkeypatch):
    from danceflow_vibeflow import cues

    from rastermoves import notifications as n

    if not hasattr(cues, "checked_progress"):
        pytest.skip("progress card API requires VibeFlow 0.3.4")
    events = []

    class FakeQueue:
        unfinished_tasks = 0

        def put_nowait(self, event):
            events.append(event)

    class FakeWorker:
        def is_alive(self):
            return True

    monkeypatch.setattr(cues, "publish_cue", real_publish_cue)
    monkeypatch.setattr(cues, "_queue", FakeQueue())
    monkeypatch.setattr(cues, "_worker", FakeWorker())
    monkeypatch.delenv("VIBEFLOW_CUES", raising=False)
    job = n.OverscanProgress()
    job.emit("Preparing registered layer")
    job.tiles(2, 3)
    job.emit("Stopped at checkpoint", state="completed")
    assert len(events) == 3
    assert all(cues.checked_content(e) == e for e in events)
    assert [e["details"]["progress"]["revision"] for e in events] == [0, 1, 2]
    assert events[-1]["details"]["progress"]["value"] == 2
