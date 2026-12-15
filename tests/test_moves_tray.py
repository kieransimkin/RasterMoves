"""Tray archive, real IPC and Qt smoke checks; no model weights or GPU."""
import asyncio
from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from PIL import Image
import pytest

from rastermoves import moves
from rastermoves import moves_receiver as r
from rastermoves.moves_tray import describe, details


def bitmap(size=(4, 3), color=(20, 40, 60)):
    stream = BytesIO()
    Image.new("RGB", size, color).save(stream, "PNG")
    return stream.getvalue()


def event(sequence=1, *, record=None, stage="tile", size=(4, 3), **extra):
    record = record or {"pid": 42, "instance_id": "a" * 32, "token": "never-store-this"}
    metadata = {"schema": 1, "encoding": "png", "instance_id": record["instance_id"], "pid": record["pid"],
                "sequence": sequence, "timestamp_ns": time.time_ns(), "width": size[0], "height": size[1],
                "canvas": list(size), "rect": [0, 0, *size], "job_id": "b" * 32, "operation": "upscale",
                "stage": stage, "mode": "RGB", **extra}
    return record, metadata, bitmap(size)


def wait_for(condition, timeout=8):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return
        time.sleep(.025)
    pytest.fail("Timed out waiting for tray state")


def test_archive_exact_bytes_and_restart(tmp_path):
    history = r.History(tmp_path / "archive")
    record, metadata, payload = event(1, stage="final", token="must-not-persist")
    frame = history.put(record, metadata, payload)
    assert frame.path.read_bytes() == payload
    assert "token" not in frame.metadata
    assert history.put(record, metadata, payload).id == frame.id
    fresh = r.History(history.root)
    assert fresh.get(frame.id) == frame
    assert fresh.stats() == (1, len(payload))
    assert "Final" in describe(frame) and "Position:" in details(frame)
    assert frame.path.parent.name == record["instance_id"]
    if os.name != "nt":
        assert frame.path.stat().st_mode & 0o077 == 0
        assert history.root.stat().st_mode & 0o077 == 0


def test_reject_bad_attachments_and_path_traversal(tmp_path):
    h = r.History(tmp_path / "archive")
    record, m, payload = event()
    bad = [(record, m, "not binary"), (record, {**m, "width": 100}, payload),
           (record, {**m, "pid": 43}, payload), (record, {**m, "sequence": -1}, payload),
           (record, m, payload[:-12]), (record, {**m, "rect": [-1, 0, 4, 3]}, payload),
           (record, {**m, "canvas": [1, 1]}, payload),
           ({**record, "instance_id": "../../bad"}, {**m, "instance_id": "../../bad"}, payload)]
    for args in bad:
        with pytest.raises(ValueError):
            h.put(*args)
    assert h.stats() == (0, 0)


def test_padded_refinement_edge_tile(tmp_path):
    h = r.History(tmp_path / "archive")
    frame = h.put(*event(size=(64, 64), canvas=[35, 20], rect=[0, 0, 64, 64], core=[0, 0, 35, 20]))
    assert frame.metadata["core"] == [0, 0, 35, 20]
    assert frame.metadata["rect"] == [0, 0, 64, 64]


def test_same_pid_different_instances_and_history_pagination(tmp_path):
    h = r.History(tmp_path / "archive")
    for n in range(1, 26):
        h.put(*event(n, stage="final" if n % 5 == 0 else "tile"))
    h.put(*event(1, record={"pid": 42, "instance_id": "c" * 32}))
    assert h.stats()[0] == 26
    assert h.get(1).path != h.get(26).path
    page = h.recent(limit=5)
    assert [f.id for f in page] == [26, 25, 24, 23, 22]
    assert h.recent(before=page[-1].id, limit=1)[0].id == 21
    high, frames, skipped = h.since(0, limit=3)
    assert high == 26 and skipped == 23 and [f.id for f in frames] == [24, 25, 26]
    assert [f.id for f in h.since(0, final_only=True)[1]] == [5, 10, 15, 20, 25]
    assert h.since(high) == (high, [], 0)
    # Burst coalescing in the presentation layer does not delete images.
    assert all(h.get(n).path.is_file() for n in range(1, 27))


def test_failed_write_not_indexed(tmp_path, monkeypatch):
    h = r.History(tmp_path / "archive")
    def fail(*_):
        raise OSError("disk full")
    monkeypatch.setattr(r.os, "replace", fail)
    with pytest.raises(OSError):
        h.put(*event())
    assert h.stats() == (0, 0)
    assert not list(h.images.rglob("*.tmp"))


def test_receiver_discovers_multiple_and_reconnects(tmp_path, monkeypatch):
    h = r.History(tmp_path / "archive")
    records = [{"pid": 71, "instance_id": "a" * 32}, {"pid": 72, "instance_id": "b" * 32}]
    attempts = {}
    monkeypatch.setattr(r, "discover", lambda _: list(records))

    async def watch(record, history, update, error):
        key = record["instance_id"]
        attempts[key] = attempts.get(key, 0) + 1
        if key == "a" * 32 and attempts[key] == 1:
            raise OSError("stale socket")
        update(record, True)
        try:
            history.put(*event(record=record))
            await asyncio.Event().wait()
        finally:
            update(record, False)

    monkeypatch.setattr(r, "watch_instance", watch)
    receiver = r.Receiver(h, interval=.03).start()
    try:
        wait_for(lambda: receiver.status().pids == (71, 72))
        wait_for(lambda: h.stats()[0] == 2)
        assert attempts["a" * 32] >= 2
        records.pop(0)
        wait_for(lambda: receiver.status().pids == (72,))
        records.append({"pid": 71, "instance_id": "c" * 32})
        wait_for(lambda: receiver.status().pids == (71, 72))
        wait_for(lambda: h.stats()[0] == 3)
    finally:
        assert receiver.close()
    assert receiver.status().pids == ()


def test_live_socketio_archive(tmp_path):
    pytest.importorskip("socketio")
    pytest.importorskip("aiohttp")
    # Short AF_UNIX path for macOS. The actual Windows named pipe connector
    # is exercised by this same test on a Windows runner.
    with tempfile.TemporaryDirectory(prefix="rmtray-", dir="/tmp" if os.name != "nt" else None) as scratch:
        registry = Path(scratch) / "ipc"
        history = r.History(tmp_path / "archive")
        service = moves.MovesService(registry).start()
        receiver = r.Receiver(history, registry, interval=.05).start()
        try:
            wait_for(lambda: receiver.status().pids == (os.getpid(),))
            image = Image.new("RGB", (32, 24), "red")
            service.publish(image, "tile")
            service.publish(image, "final")
            wait_for(lambda: history.stats()[0] == 2)
            assert [f.metadata["stage"] for f in history.recent()] == ["final", "tile"]
            with Image.open(history.recent()[0].path) as decoded:
                assert decoded.size == (32, 24) and decoded.getpixel((0, 0)) == (255, 0, 0)
            service.close()
            wait_for(lambda: not receiver.status().pids)
        finally:
            assert receiver.close()
            service.close()


def test_qt_offscreen_popup_smoke(tmp_path):
    pytest.importorskip("PySide6")
    h = r.History(tmp_path / "archive")
    h.put(*event(stage="final"))
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    env["PYTHONPATH"] = str(Path(r.__file__).resolve().parents[1]) + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run([sys.executable, "-m", "rastermoves.moves_tray", "--history-dir", str(h.root),
                    "--show-history", "--smoke-test"], env=env, timeout=25, check=True)
