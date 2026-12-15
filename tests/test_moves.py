"""No models or GPUs required. Real Socket.IO IPC exercised in a subprocess."""
import asyncio
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import tempfile
import sys
import time

import numpy as np
from PIL import Image
import pytest

from rastermoves import moves


def test_png_normalized_pixels_and_no_mutation():
    source = np.array([[[0, .5, 1], [1.1, -.1, .25]]], dtype=np.float32)
    copy = source.copy()
    payload, width, height, mode = moves._encode(source)
    with Image.open(BytesIO(payload)) as result:
        assert result.size == (width, height) == (2, 1)
        assert result.mode == mode == "RGB"
        assert np.asarray(result).tolist() == [[[0, 128, 255], [255, 0, 64]]]
    np.testing.assert_array_equal(source, copy)


def test_png_alpha_and_no_exif():
    image = Image.new("RGBA", (2, 2), (10, 20, 30, 40))
    exif = image.getexif()
    exif[270] = "private source description"
    image.info["exif"] = exif.tobytes()
    payload, *_ = moves._encode(image)
    with Image.open(BytesIO(payload)) as decoded:
        assert decoded.getpixel((0, 0)) == (10, 20, 30, 40)
        assert not decoded.getexif()
    assert image.getexif()[270] == "private source description"


def test_no_subscriber_no_encode(monkeypatch, tmp_path):
    service = moves.MovesService(tmp_path)
    monkeypatch.setattr(moves, "_encode", lambda _: pytest.fail("unexpected encode"))
    service.publish(object(), "tile")
    assert service.sequence == 0


def test_job_context_nested_and_reset(monkeypatch):
    monkeypatch.setenv("RASTERMOVES_MOVES", "0")
    @moves.bitmap_job("inner")
    def inner():
        return moves._job.get()

    @moves.bitmap_job("outer")
    def outer():
        assert moves._job.get() == inner()
        return inner()

    one = outer()
    two = outer()
    assert one[0] != two[0] and one[1] == two[1] == "outer"
    assert moves._job.get() is None


def test_registry_contract(tmp_path):
    directory = tmp_path / "registry"
    directory.mkdir(mode=0o700)
    pid = os.getpid()
    data = {"schema": 1, "pid": pid, "endpoint": moves.endpoint(pid, directory),
            "instance_id": "test", "token": "a" * 32,
            "transport": "named-pipe" if os.name == "nt" else "unix"}
    (directory / f"{pid}.json").write_text(json.dumps(data))
    (directory / "garbage.json").write_text("{")
    assert moves.discover(directory) == [data]
    assert str(pid) in data["endpoint"]
    if os.name != "nt":
        directory.chmod(0o755)
        with pytest.raises(PermissionError):
            moves.discover(directory)


def test_actual_ipc_binary_group_and_cleanup(tmp_path):
    socketio = pytest.importorskip("socketio")
    aiohttp = pytest.importorskip("aiohttp")
    # macOS limits Unix socket paths to around 104 bytes; keep this fixture short.
    scratch = tempfile.TemporaryDirectory(prefix="rm-ipc-", dir="/tmp") if os.name != "nt" else None
    directory = (Path(scratch.name) if scratch else tmp_path) / "ipc"
    # Use a separate PID even if another test has already started the singleton.
    script = r'''
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from rastermoves import moves
service = moves.MovesService(Path(sys.argv[1])).start()
moves._service = service
@moves.bitmap_job("synthetic")
def generate():
    for stage in ("tile", "stitched", "final"):
        moves.publish_bitmap(Image.new("RGB", (3, 2), (11, 22, 33)), stage)
    pixels = np.random.default_rng(1).integers(0, 256, (1400, 1400, 3), dtype=np.uint8)
    moves.publish_bitmap(Image.fromarray(pixels), "final")
try:
    for line in sys.stdin:
        if line.strip() == "generate":
            generate()
        elif line.strip() == "quit":
            break
finally:
    service.close()
'''
    env = os.environ.copy()
    source_root = Path(moves.__file__).resolve().parents[1]
    env["PYTHONPATH"] = str(source_root) + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("RASTERMOVES_MOVES", None)
    child = subprocess.Popen([sys.executable, "-c", script, str(directory)], stdin=subprocess.PIPE,
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, env=env)
    def command(line):
        child.stdin.write(line + "\n")
        child.stdin.flush()

    async def exchange(record):
        factory = aiohttp.NamedPipeConnector if os.name == "nt" else aiohttp.UnixConnector
        async with aiohttp.ClientSession(connector=factory(path=record["endpoint"])) as session:
            bad = socketio.AsyncClient(http_session=session, reconnection=False)
            with pytest.raises(socketio.exceptions.ConnectionError):
                await bad.connect("http://localhost", transports=["websocket"], auth={"token": "bad"})
            if bad.connected:
                await bad.disconnect()
        async with aiohttp.ClientSession(connector=factory(path=record["endpoint"])) as session:
            sio = socketio.AsyncClient(http_session=session, reconnection=False,
                                       websocket_extra_options={"max_msg_size": 0})
            frames = []
            ready = asyncio.Event()

            @sio.on("moves")
            async def receive(metadata, payload):
                frames.append((metadata, payload))
                if len(frames) == 4:
                    ready.set()
                return {"ok": True}

            await sio.connect("http://localhost", transports=["websocket"], auth={"token": record["token"]})
            try:
                reply = await sio.call("subscribe", "unknown", timeout=5)
                assert not reply["ok"]
                reply = await sio.call("subscribe", "moves", timeout=5)
                assert reply["ok"] and reply["instance_id"] == record["instance_id"]
                command("generate")
                await asyncio.wait_for(ready.wait(), timeout=15)
                assert [m["stage"] for m, _ in frames] == ["tile", "stitched", "final", "final"]
                assert [m["sequence"] for m, _ in frames] == [1, 2, 3, 4]
                assert len({m["job_id"] for m, _ in frames}) == 1
                for metadata, payload in frames[:3]:
                    assert metadata["pid"] == child.pid
                    assert metadata["rect"] == [0, 0, 3, 2]
                    assert isinstance(payload, bytes)
                    with Image.open(BytesIO(payload)) as decoded:
                        assert decoded.getpixel((0, 0)) == (11, 22, 33)
                assert len(frames[3][1]) > 4 * 1024 * 1024
                with Image.open(BytesIO(frames[3][1])) as decoded:
                    assert decoded.size == (1400, 1400)
                assert (await sio.call("unsubscribe", "moves", timeout=5))["ok"]
                command("generate")
                await asyncio.sleep(.25)
                assert len(frames) == 4
            finally:
                await sio.disconnect()

    try:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            candidates = moves.discover(directory)
            if candidates:
                break
            assert child.poll() is None, child.stderr.read() if child.poll() is not None else ""
            time.sleep(.05)
        else:
            pytest.fail("IPC descriptor never appeared")
        asyncio.run(exchange(candidates[0]))
        command("quit")
        assert child.wait(timeout=10) == 0
        assert moves.discover(directory) == []
        if os.name != "nt":
            assert not Path(candidates[0]["endpoint"]).exists()
    finally:
        if child.poll() is None:
            child.kill()
        child.communicate(timeout=10)
        if scratch is not None:
            scratch.cleanup()


def test_tiled_inference_placement_and_final(monkeypatch):
    from rastermoves import tiling

    monkeypatch.setenv("RASTERMOVES_MOVES", "0")
    seen = []
    monkeypatch.setattr(tiling, "publish_bitmap", lambda bitmap, stage, **meta:
                        seen.append((stage, bitmap.shape, meta)))

    class Model:
        scale = 2
        input_channels = output_channels = 3
        tiling = "supported"
        def predict(self, image):
            return image.repeat(2, axis=0).repeat(2, axis=1)

    image = np.ones((6, 8, 3), dtype=np.float32) * .25
    result = tiling.upscale_array(image, Model(), tile=4, overlap=1, pad=1)
    assert result.shape == (12, 16, 3)
    assert all(stage == "tile" for stage, _, _ in seen[:-1])
    assert seen[-1][0] == "stitched"
    assert len({meta["pass_id"] for _, _, meta in seen}) == 1
    for stage, shape, meta in seen[:-1]:
        assert meta["canvas"] == [16, 12]
        assert meta["rect"][2:] == [shape[1], shape[0]]
        assert meta["core"][2:] == [8, 8]
    assert seen[-1][2]["canvas"] == [16, 12]


def test_oom_restarts_bitmap_pass(monkeypatch):
    from rastermoves import tiling
    from rastermoves.errors import BackendOOM

    monkeypatch.setenv("RASTERMOVES_MOVES", "0")
    seen = []
    monkeypatch.setattr(tiling, "publish_bitmap", lambda bitmap, stage, **meta:
                        seen.append((stage, meta)))

    class Model:
        scale = 1
        input_channels = output_channels = 3
        tiling = "supported"
        calls = 0

        def predict(self, image):
            self.calls += 1
            if self.calls == 2:
                raise BackendOOM("synthetic retry")
            return image.copy()

        def clear_cache(self):
            pass

    image = np.ones((48, 48, 3), dtype=np.float32) * .5
    result = tiling.upscale_array(image, Model(), tile=32, overlap=4, pad=2)
    np.testing.assert_allclose(result, image)
    first = seen[0][1]
    assert first["attempt"] == 1
    assert all(meta["attempt"] == 2 for _, meta in seen[1:])
    assert all(meta["pass_id"] != first["pass_id"] for _, meta in seen[1:])
    assert len({meta["pass_id"] for _, meta in seen[1:]}) == 1
    assert seen[-1][0] == "stitched"
