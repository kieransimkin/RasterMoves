"""Authenticated IPC subscriber and durable, local bitmap history (no Qt imports)."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import struct
import threading
import time
from typing import Callable
import uuid

from .moves import GROUP, SCHEMA, _private_directory, discover
from .moves_workflow import ROLES, checked_workflow

log = logging.getLogger(__name__)
# 64 MP RGBA (the normal producer limit) fits comfortably; do not accept an
# unbounded WebSocket or allow a tiny PNG to declare unbounded dimensions.
MAX_MESSAGE = 512 * 1024 * 1024
MAX_PIXELS = 128_000_000
# A virtual canvas is only placement metadata; previews never allocate it at native size.
MAX_CANVAS_PIXELS = 1_000_000_000_000
HEX_ID = re.compile(r"[0-9a-f]{32}\Z")
PNG_HEADER = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"


def history_directory() -> Path:
    from platformdirs import user_data_dir
    return Path(user_data_dir("RasterMoves", appauthor=False)) / "tray"


def _positive_int(value, *, maximum=2**63 - 1):
    return type(value) is int and 0 < value <= maximum


def validated_event(record, metadata, payload) -> dict:
    """Validate the wire envelope before writing; image decoding is UI-side.

    Never use untrusted names for paths or archive connection credentials.
    The producer authenticates this client; match its instance as well.
    """
    if not isinstance(metadata, dict) or type(payload) is not bytes:
        raise ValueError("Expected metadata and a binary PNG attachment")
    if (metadata.get("schema") != SCHEMA or metadata.get("encoding") != "png" or
            metadata.get("instance_id") != record["instance_id"] or metadata.get("pid") != record["pid"]):
        raise ValueError("Mismatched producer or schema")
    instance = metadata["instance_id"]
    if not isinstance(instance, str) or not HEX_ID.fullmatch(instance):
        raise ValueError("Invalid instance ID")
    if not all(_positive_int(metadata.get(k)) for k in ("pid", "sequence", "timestamp_ns")):
        raise ValueError("Invalid event identity")
    width, height = metadata.get("width"), metadata.get("height")
    if (not _positive_int(width, maximum=MAX_PIXELS) or not _positive_int(height, maximum=MAX_PIXELS)
            or width * height > MAX_PIXELS):
        raise ValueError("Bitmap exceeds the receiver dimension limit")
    if (not 33 <= len(payload) <= MAX_MESSAGE or not payload.startswith(PNG_HEADER)
            or struct.unpack_from(">II", payload, 16) != (width, height)
            or payload[-12:] != b"\x00\x00\x00\x00IEND\xaeB`\x82"):
        raise ValueError("Invalid PNG envelope or dimensions")
    canvas, rect = metadata.get("canvas"), metadata.get("rect")
    if (not isinstance(canvas, list) or len(canvas) != 2
            or not all(_positive_int(v, maximum=MAX_PIXELS) for v in canvas)
            or canvas[0] * canvas[1] > MAX_CANVAS_PIXELS):
        raise ValueError("Invalid canvas")
    if (not isinstance(rect, list) or len(rect) != 4 or any(type(v) is not int for v in rect)
            or rect[0] < 0 or rect[1] < 0 or rect[2:] != [width, height]
            or rect[0] >= canvas[0] or rect[1] >= canvas[1]):
        raise ValueError("Invalid bitmap placement")
    clean = {k: metadata[k] for k in ("schema", "encoding", "instance_id", "pid", "sequence",
                                     "timestamp_ns", "width", "height", "canvas", "rect")}
    for key in ("job_id", "operation", "stage", "mode"):
        value = metadata.get(key)
        if not isinstance(value, str) or not value or len(value) > 512:
            raise ValueError("Invalid event label")
        clean[key] = value
    for key in ("pass_id", "phase", "stream", "model_id", "backend"):
        value = metadata.get(key)
        if isinstance(value, str) and len(value) <= 512:
            clean[key] = value
    for key in ("attempt", "tile_index", "tile_count"):
        value = metadata.get(key)
        if type(value) is int and 0 <= value < 2**63:
            clean[key] = value
    core = metadata.get("core")
    if isinstance(core, list) and len(core) == 4 and all(type(v) is int for v in core):
        x, y, w, h = core
        if x >= 0 and y >= 0 and w > 0 and h > 0 and x + w <= canvas[0] and y + h <= canvas[1]:
            clean["core"] = core
    # Reject a malformed core even when the attached bitmap is within canvas.
    if "core" in clean:
        x, y, w, h = clean["core"]
        if x < rect[0] or y < rect[1] or x + w > rect[0] + width or y + h > rect[1] + height:
            clean.pop("core")
    workflow = checked_workflow(metadata.get("workflow"))
    if workflow is not None:
        clean["workflow"] = workflow
        role = metadata.get("workflow_role")
        if isinstance(role, str) and role in ROLES:
            clean["workflow_role"] = role
    # Refinement pads edge tiles beyond the logical canvas, but its core
    # must be inside both the canvas and the attached bitmap.
    if rect[0] + width > canvas[0] or rect[1] + height > canvas[1]:
        if clean["stage"] != "tile" or "core" not in clean:
            raise ValueError("Unexpected out-of-canvas bitmap")
        x, y, w, h = clean["core"]
        if x < rect[0] or y < rect[1] or x + w > rect[0] + width or y + h > rect[1] + height:
            raise ValueError("Invalid padded tile core")
    return clean


@dataclass(frozen=True)
class Frame:
    id: int
    received_ns: int
    metadata: dict
    path: Path
    size_bytes: int


class History:
    """One PNG per event plus a SQLite index, queryable without loading pixels.

    Writes are serialized; files are committed before acknowledgement. A crash
    between file rename and SQLite commit can leave an unindexed PNG (a retry
    of that event safely replaces it). No automatic deletion of received images.
    """
    def __init__(self, root: Path):
        self.root = Path(root).expanduser().absolute()
        _private_directory(self.root)
        self.images = self.root / "images"
        _private_directory(self.images)
        self.db = self.root / "history.sqlite3"
        if self.db.is_symlink():
            raise OSError("History database must not be a symbolic link")
        self._lock = threading.Lock()
        with self._connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS frames (
                id INTEGER PRIMARY KEY AUTOINCREMENT, received_ns INTEGER NOT NULL,
                instance_id TEXT NOT NULL, sequence INTEGER NOT NULL,
                stage TEXT NOT NULL, metadata TEXT NOT NULL, relative_path TEXT NOT NULL,
                size_bytes INTEGER NOT NULL, UNIQUE(instance_id, sequence))""")
            db.execute("CREATE INDEX IF NOT EXISTS workflow_lookup ON frames("
                       "json_extract(metadata, '$.workflow.id'), id)")
            db.execute("CREATE INDEX IF NOT EXISTS workflow_node_lookup ON frames("
                       "json_extract(metadata, '$.workflow.id'), json_extract(metadata, '$.workflow.node'), id)")
            db.execute("CREATE INDEX IF NOT EXISTS job_lookup ON frames(instance_id, "
                       "json_extract(metadata, '$.job_id'), id)")
        # The parent is already private; also limit the database itself on Unix.
        if os.name != "nt":
            self.db.chmod(0o600)

    @contextmanager
    def _connection(self):
        db = sqlite3.connect(self.db, timeout=2.0)
        try:
            with db:
                yield db
        finally:
            db.close()

    def _frame(self, row):
        return Frame(row[0], row[1], json.loads(row[2]), self.root / row[3], row[4])

    def put(self, record, metadata, payload) -> Frame:
        clean = validated_event(record, metadata, payload)
        instance, sequence = clean["instance_id"], clean["sequence"]
        directory = self.images / instance
        path = directory / f"{sequence:020d}.png"
        with self._lock:
            with self._connection() as db:
                existing = db.execute("SELECT id, received_ns, metadata, relative_path, size_bytes FROM frames "
                                      "WHERE instance_id=? AND sequence=?", (instance, sequence)).fetchone()
                if existing is not None and path.is_file():
                    return self._frame(existing)
                _private_directory(directory)
                scratch = directory / f".{uuid.uuid4().hex}.tmp"
                try:
                    fd = os.open(scratch, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    with os.fdopen(fd, "wb") as stream:
                        stream.write(payload)
                    os.replace(scratch, path)
                finally:
                    scratch.unlink(missing_ok=True)
                received = time.time_ns()
                relative = path.relative_to(self.root).as_posix()
                if existing is not None:
                    db.execute("UPDATE frames SET metadata=?, size_bytes=? WHERE id=?",
                               (json.dumps(clean), len(payload), existing[0]))
                    return Frame(existing[0], existing[1], clean, path, len(payload))
                row = db.execute("INSERT INTO frames(received_ns,instance_id,sequence,stage,metadata,"
                                 "relative_path,size_bytes) VALUES (?,?,?,?,?,?,?)",
                                 (received, instance, sequence, clean["stage"], json.dumps(clean),
                                  relative, len(payload)))
                return Frame(row.lastrowid, received, clean, path, len(payload))

    def recent(self, *, before=None, limit=100, final_only=False) -> list[Frame]:
        """Newest first, keyset pagination (bounded even with years of history)."""
        limit = max(1, min(int(limit), 500))
        clauses, args = [], []
        if before is not None:
            clauses.append("id < ?")
            args.append(before)
        if final_only:
            clauses.append("stage = 'final'")
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self._connection() as db:
            rows = db.execute("SELECT id,received_ns,metadata,relative_path,size_bytes FROM frames" +
                              where + " ORDER BY id DESC LIMIT ?", (*args, limit)).fetchall()
        return [self._frame(row) for row in rows]

    def latest_id(self) -> int:
        with self._connection() as db:
            return db.execute("SELECT COALESCE(MAX(id),0) FROM frames").fetchone()[0]

    def since(self, cursor: int, *, limit=20, final_only=False) -> tuple[int, list[Frame], int]:
        """Take newest notification candidates, with explicit overflow count.

        Archive rows are never dropped; skip only popup animations on bursts.
        All queries share a read snapshot to avoid advancing past unseen rows.
        """
        limit = max(1, min(int(limit), 500))
        with self._connection() as db:
            db.execute("BEGIN")
            high = db.execute("SELECT COALESCE(MAX(id),0) FROM frames").fetchone()[0]
            high = max(high, cursor)
            where = " WHERE id>? AND id<=?" + (" AND stage='final'" if final_only else "")
            args = (cursor, high)
            total = db.execute("SELECT COUNT(*) FROM frames" + where, args).fetchone()[0]
            rows = db.execute("SELECT id,received_ns,metadata,relative_path,size_bytes FROM frames" +
                              where + " ORDER BY id DESC LIMIT ?", (*args, limit)).fetchall()
        return high, [self._frame(row) for row in reversed(rows)], total - len(rows)

    def get(self, frame_id: int) -> Frame | None:
        with self._connection() as db:
            row = db.execute("SELECT id,received_ns,metadata,relative_path,size_bytes FROM frames WHERE id=?",
                             (frame_id,)).fetchone()
        return self._frame(row) if row else None

    def workflow_keys(self, *, limit=100):
        """Recently active registered workflows and ordinary standalone jobs."""
        with self._connection() as db:
            rows = db.execute("""SELECT COALESCE('run/' || json_extract(metadata,'$.workflow.id'),
                                 'job/' || instance_id || ':' || json_extract(metadata,'$.job_id')) AS run,
                                 MAX(id) FROM frames GROUP BY run ORDER BY MAX(id) DESC LIMIT ?""",
                              (max(1, min(int(limit), 500)),)).fetchall()
        return [(key, self.get(last)) for key, last in rows]

    def workflow_frames(self, key):
        """Stream all frame metadata for a run, including frames skipped by popups."""
        with self._connection() as db:
            cols = "SELECT id,received_ns,metadata,relative_path,size_bytes FROM frames "
            if key.startswith("job/"):
                instance, job = key[4:].split(":", 1)
                rows = db.execute(cols + "WHERE instance_id=? AND json_extract(metadata,'$.job_id')=? "
                                  "AND json_extract(metadata,'$.workflow.id') IS NULL ORDER BY id", (instance, job))
            else:
                rows = db.execute(cols + "WHERE json_extract(metadata,'$.workflow.id')=? ORDER BY id", (key[4:],))
            for row in rows:
                yield self._frame(row)

    def related_frames(self, frame):
        """Limit live popup reconstruction to the relevant node or model job."""
        m = frame.metadata
        w = m.get("workflow")
        cols = "SELECT id,received_ns,metadata,relative_path,size_bytes FROM frames "
        with self._connection() as db:
            if w and m.get("workflow_role") in {"fragment", "output", "cached"}:
                rows = db.execute(cols + "WHERE json_extract(metadata,'$.workflow.id')=? AND "
                                  "json_extract(metadata,'$.workflow.node')=? ORDER BY id", (w["id"], w["node"]))
            else:
                rows = db.execute(cols + "WHERE instance_id=? AND json_extract(metadata,'$.job_id')=? ORDER BY id",
                                  (m["instance_id"], m["job_id"]))
            for row in rows:
                yield self._frame(row)

    def stats(self) -> tuple[int, int]:
        with self._connection() as db:
            return db.execute("SELECT COUNT(*), COALESCE(SUM(size_bytes),0) FROM frames").fetchone()


async def watch_instance(record, history: History, on_connection: Callable, on_error: Callable):
    """One real Socket.IO connection over the platform-specific IPC connector."""
    import aiohttp
    import socketio

    connector = (aiohttp.NamedPipeConnector if record["transport"] == "named-pipe"
                 else aiohttp.UnixConnector)
    # No environment proxies or network fallback: connector selects the pipe/socket.
    async with aiohttp.ClientSession(connector=connector(path=record["endpoint"]), trust_env=False) as session:
        sio = socketio.AsyncClient(http_session=session, reconnection=False,
                                   websocket_extra_options={"max_msg_size": MAX_MESSAGE})
        lost = asyncio.Event()
        announced = False
        ingest_lock = asyncio.Lock()

        @sio.event
        async def disconnect(*_):
            lost.set()

        @sio.on(GROUP)
        async def receive(metadata, payload):
            # Keep decode/display off the ACK path. Return a binary transport ACK
            # only after the original PNG and index are committed. A failed write
            # is made visible; this protocol has no replay/negative-ACK recovery.
            try:
                async with ingest_lock:
                    await asyncio.to_thread(history.put, record, metadata, payload)
                return {"ok": True}
            except Exception as exc:
                on_error(f"PID {record['pid']}: bitmap not saved ({type(exc).__name__})")
                log.warning("Bitmap archive failed for PID %s (%s)", record["pid"], type(exc).__name__)
                return {"ok": False}

        try:
            await asyncio.wait_for(sio.connect("http://localhost", transports=["websocket"],
                                               auth={"token": record["token"]}), timeout=8)
            reply = await sio.call("subscribe", GROUP, timeout=5)
            if (not isinstance(reply, dict) or not reply.get("ok") or reply.get("schema") != SCHEMA
                    or reply.get("instance_id") != record["instance_id"]):
                raise ValueError("Subscription was not confirmed")
            on_connection(record, True)
            announced = True
            await lost.wait()
        finally:
            if announced:
                on_connection(record, False)
            if sio.connected:
                try:
                    await asyncio.wait_for(sio.disconnect(), timeout=3)
                except (OSError, asyncio.TimeoutError, socketio.exceptions.SocketIOError):
                    pass


@dataclass(frozen=True)
class ReceiverStatus:
    pids: tuple[int, ...]
    last_error: str | None
    error_count: int


class Receiver:
    """Discover all processes, retry with bounded backoff, stop from any thread.

    Only tiny connection/status records cross into the GUI. The UI polls the
    archive and never queues large binary attachments on its event thread.
    """
    def __init__(self, history: History, registry: Path | None = None, *, interval=1.0):
        self.history, self.registry, self.interval = history, registry, interval
        self._mutex = threading.Lock()
        self._connected = {}
        self._error = None
        self._errors = 0
        self._stop = threading.Event()
        self._loop = None
        self._wake = None
        self._thread = threading.Thread(target=self._run, name="rastermoves-tray-receiver", daemon=True)

    def status(self) -> ReceiverStatus:
        with self._mutex:
            return ReceiverStatus(tuple(sorted(self._connected.values())), self._error, self._errors)

    def _connection(self, record, connected):
        with self._mutex:
            if connected:
                self._connected[record["instance_id"]] = record["pid"]
            else:
                self._connected.pop(record["instance_id"], None)

    def _report(self, message):
        with self._mutex:
            self._error = message
            self._errors += 1

    def start(self):
        self._thread.start()
        return self

    def close(self, timeout=8):
        self._stop.set()
        loop, wake = self._loop, self._wake
        if loop is not None and wake is not None:
            try:
                loop.call_soon_threadsafe(wake.set)
            except RuntimeError:
                pass
        if self._thread.is_alive():
            self._thread.join(timeout)
        return not self._thread.is_alive()

    def _run(self):
        # aiohttp NamedPipeConnector explicitly requires a Proactor loop.
        loop = asyncio.ProactorEventLoop() if os.name == "nt" else asyncio.new_event_loop()
        self._loop = loop
        try:
            asyncio.set_event_loop(loop)
            loop.run_until_complete(self._supervise())
        except Exception as exc:
            self._report(f"Receiver stopped ({type(exc).__name__})")
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.run_until_complete(loop.shutdown_default_executor())
            loop.close()
            with self._mutex:
                self._connected.clear()

    async def _supervise(self):
        self._wake = asyncio.Event()
        tasks = {}
        retry = {}
        failures = {}

        async def connect(record, key):
            def update(rec, up):
                if up:
                    failures[key] = 0
                self._connection(rec, up)
            try:
                await watch_instance(record, self.history, update, self._report)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Stale discovery descriptors are expected. Do not log tokens,
                # endpoint data or arbitrary exception bodies.
                log.debug("IPC connection unavailable for PID %s (%s)", record["pid"], type(exc).__name__)
            finally:
                failures[key] = failures.get(key, 0) + 1
                retry[key] = time.monotonic() + min(30, 2 ** min(failures[key] - 1, 5))

        try:
            while not self._stop.is_set():
                try:
                    records = {r["instance_id"]: r for r in discover(self.registry)
                               if HEX_ID.fullmatch(r["instance_id"])}
                except OSError as exc:
                    self._report(f"Discovery unavailable ({type(exc).__name__})")
                    records = None
                for key, (task, old) in list(tasks.items()):
                    if task.done() or (records is not None and records.get(key) != old):
                        if not task.done():
                            task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                        del tasks[key]
                        if records is not None and records.get(key) != old:
                            retry.pop(key, None)
                            failures.pop(key, None)
                if records is not None:
                    for key in set(retry) - set(records):
                        retry.pop(key, None)
                        failures.pop(key, None)
                    now = time.monotonic()
                    for key, record in records.items():
                        if key not in tasks and now >= retry.get(key, 0):
                            tasks[key] = (asyncio.create_task(connect(record, key)), record)
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=self.interval)
                except asyncio.TimeoutError:
                    pass
                self._wake.clear()
        finally:
            for task, _ in tasks.values():
                task.cancel()
            await asyncio.gather(*(task for task, _ in tasks.values()), return_exceptions=True)
