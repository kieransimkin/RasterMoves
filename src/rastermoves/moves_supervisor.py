"""Account-wide tray election and an authenticated, GUI-driven IPC heartbeat.

The pidfile is state, not a mutex. The separate OS-backed FileLock serializes
all launches, claims and cleanup; never unlink the lock inode while in use.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
import importlib.util
import json
import logging
import os
from pathlib import Path
import secrets
import shutil
import stat
import subprocess
import sys
import threading
import time
import uuid

from filelock import FileLock
import psutil

from .moves import _private_directory, registry_dir

log = logging.getLogger(__name__)
HEARTBEAT_TIMEOUT = 60.0
HEARTBEAT_INTERVAL = 5.0
LAUNCH_ID = "RASTERMOVES_TRAY_LAUNCH_ID"


def heartbeat_endpoint(pid, directory):
    if os.name == "nt":
        return rf"\\.\pipe\RasterMovesTray-{pid}"
    return str(directory / f"tray-{pid}.sock")


def new_record(pid, directory, *, instance_id=None, pending=False):
    return {"schema": 1, "pid": pid, "process_created": psutil.Process(pid).create_time(),
            "instance_id": instance_id or uuid.uuid4().hex, "token": secrets.token_urlsafe(32),
            "endpoint": heartbeat_endpoint(pid, directory), "pending": pending}


def owner_alive(record):
    """Unknown/permission denied is treated as alive; never kill a process."""
    try:
        process = psutil.Process(record["pid"])
        return (process.create_time() == record["process_created"] and
                process.status() not in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD))
    except psutil.NoSuchProcess:
        return False
    except (psutil.AccessDenied, OSError):
        return True


class Registry:
    def __init__(self, directory=None):
        self.directory = Path(directory) if directory is not None else registry_dir()
        self.pidfile = self.directory / "tray.pid"
        self.lockfile = self.directory / "tray-start.lock"

    @contextmanager
    def locked(self):
        _private_directory(self.directory)
        if self.lockfile.is_symlink():
            raise OSError("Unexpected tray lock path")
        with FileLock(str(self.lockfile), timeout=3, mode=0o600):
            yield

    def read(self):
        try:
            info = self.pidfile.lstat()
        except FileNotFoundError:
            return None
        if (not stat.S_ISREG(info.st_mode) or info.st_size > 4096 or
                (os.name != "nt" and (info.st_uid != os.getuid() or info.st_mode & 0o077))):
            raise ValueError("Unsafe tray pidfile")
        record = json.loads(self.pidfile.read_text(encoding="utf-8"))
        if (not isinstance(record, dict) or record.get("schema") != 1 or
                type(record.get("pid")) is not int or record["pid"] <= 0 or
                type(record.get("process_created")) not in (int, float) or
                not 0 < record["process_created"] < float("inf") or
                not isinstance(record.get("instance_id"), str) or
                len(record["instance_id"]) != 32 or
                any(c not in "0123456789abcdef" for c in record["instance_id"]) or
                not isinstance(record.get("token"), str) or not record["token"].isascii() or
                not 32 <= len(record["token"]) <= 128 or
                type(record.get("pending")) is not bool or
                record.get("endpoint") != heartbeat_endpoint(record["pid"], self.directory)):
            raise ValueError("Invalid tray pidfile")
        return record

    def write(self, record):
        scratch = self.directory / (".tray-" + uuid.uuid4().hex + ".tmp")
        try:
            fd = os.open(scratch, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(record, stream)
            os.replace(scratch, self.pidfile)
        finally:
            scratch.unlink(missing_ok=True)

    def clear(self, record):
        """Caller owns the lock and has proved this is the old/departing owner."""
        if self.read() != record:
            return False
        if os.name != "nt":
            path = Path(record["endpoint"])
            try:
                info = path.lstat()
            except FileNotFoundError:
                pass
            else:
                if stat.S_ISSOCK(info.st_mode) and info.st_uid == os.getuid():
                    path.unlink()
        self.pidfile.unlink(missing_ok=True)
        return True


def launch_command():
    override = os.environ.get("RASTERMOVES_TRAY_EXECUTABLE")
    if override:
        path = Path(override).expanduser()
        if not path.is_absolute() or not path.is_file():
            raise OSError("RASTERMOVES_TRAY_EXECUTABLE must be an absolute executable path")
        return [str(path)]
    if not getattr(sys, "frozen", False):
        if importlib.util.find_spec("PySide6") is not None:
            executable = Path(sys.executable)
            if os.name == "nt" and executable.with_name("pythonw.exe").is_file():
                executable = executable.with_name("pythonw.exe")
            return [str(executable), "-m", "rastermoves.moves_tray"]
    else:
        # Independent native tray distribution; never run the frozen renderer
        # with Python's -m switch. Prefer sibling installs and app bundles.
        parent = Path(sys.executable).resolve().parent
        name = "RasterMovesTray.exe" if os.name == "nt" else "RasterMovesTray"
        for root in (parent, parent.parent, parent.parent.parent, parent.parent.parent.parent):
            for candidate in (root / name, root / "RasterMovesTray" / name,
                              root / "RasterMovesTray.app" / "Contents" / "MacOS" / name):
                if candidate.is_file():
                    return [str(candidate)]
    found = shutil.which("rastermoves-tray") or shutil.which("RasterMovesTray")
    if found:
        return [found]
    if getattr(sys, "frozen", False):
        # The normal desktop bundle includes Qt via the gui extra. A fresh
        # invocation of its tray-only entry point never loads model weights.
        # AppImage must be relaunched from the durable file, not its mount.
        executable = Path(os.environ.get("APPIMAGE", sys.executable))
        return [str(executable), "--bitmap-tray"]
    raise OSError("Install rastermoves[tray] or set RASTERMOVES_TRAY_EXECUTABLE")


def launch(registry):
    """Called with the election lock held; reserve the spawned PID immediately."""
    command = launch_command()
    nonce = uuid.uuid4().hex
    env = dict(os.environ, **{LAUNCH_ID: nonce})
    # PyInstaller children must be independent of a frozen parent's lifetime.
    env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
    options = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
               "stderr": subprocess.DEVNULL, "env": env, "close_fds": True}
    if os.name == "nt":
        options["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        options["start_new_session"] = True
    child = subprocess.Popen(command, **options)
    try:
        record = new_record(child.pid, registry.directory, instance_id=nonce, pending=True)
        registry.write(record)
    except BaseException:
        # Do not leave an unregistered child on failure. This is only the
        # brand-new child we launched, never an existing tray or unrelated PID.
        # The child may already have exited; Popen guards its own identity.
        if child.poll() is None:
            child.terminate()
        raise
    return record, child


async def probe(record):
    """Read the tray's heartbeat over its own local pipe/socket, never TCP."""
    import aiohttp

    factory = aiohttp.NamedPipeConnector if os.name == "nt" else aiohttp.UnixConnector
    async with aiohttp.ClientSession(connector=factory(path=record["endpoint"]), trust_env=False,
                                     timeout=aiohttp.ClientTimeout(total=2)) as session:
        async with session.get("http://localhost/heartbeat", allow_redirects=False,
                               headers={"Authorization": "Bearer " + record["token"]}) as response:
            if response.status != 200:
                return None
            raw = bytearray()
            async for chunk in response.content.iter_chunked(1024):
                raw.extend(chunk)
                if len(raw) > 4096:
                    return None
            data = json.loads(raw)
            if (isinstance(data, dict) and data.get("instance_id") == record["instance_id"] and
                    data.get("pid") == record["pid"] and type(data.get("heartbeat")) is int and
                    data["heartbeat"] > 0):
                return data["heartbeat"]
    return None


class TrayMonitor:
    """One supervisor per renderer; a shared lock makes election race-free."""
    def __init__(self, directory=None, *, interval=HEARTBEAT_INTERVAL, timeout=HEARTBEAT_TIMEOUT,
                 clock=time.monotonic, spawn=launch, alive=owner_alive):
        self.registry = Registry(directory)
        self.interval, self.timeout = interval, timeout
        self.clock, self.spawn, self.alive = clock, spawn, alive
        self.record = None
        self.last_heartbeat = None
        self.last_seen = 0.0
        self.next_launch = 0.0
        self.warned = False
        self.stop = threading.Event()
        self.first_check = threading.Event()
        self.child = None
        self.thread = threading.Thread(target=self._run, name="rastermoves-tray-watchdog", daemon=True)

    def _observe(self, record):
        if record != self.record:
            self.record = record
            self.last_heartbeat = None
            self.last_seen = self.clock()
            self.warned = False

    def _start_missing(self):
        if self.clock() < self.next_launch:
            return None
        try:
            record, self.child = self.spawn(self.registry)
            self.next_launch = 0.0
            log.info("Started RasterMoves Tray (PID %s)", record["pid"])
            return record
        except Exception as exc:
            self.next_launch = self.clock() + self.timeout
            log.warning("Cannot start RasterMoves Tray (%s). Install rastermoves[tray] or configure "
                        "RASTERMOVES_TRAY_EXECUTABLE; bitmap processing continues.", type(exc).__name__)
            return None

    async def check(self, read_heartbeat=probe):
        # Reap only our own finished child, without waiting or terminating it.
        if self.child is not None and self.child.poll() is not None:
            self.child = None
        with self.registry.locked():
            record = self.registry.read()
            if record is None:
                record = self._start_missing()
            self._observe(record)
        if record is None:
            return
        try:
            heartbeat = await read_heartbeat(record)
        except Exception:
            heartbeat = None
        if heartbeat is not None and (self.last_heartbeat is None or heartbeat > self.last_heartbeat):
            self.last_heartbeat = heartbeat
            self.last_seen = self.clock()
            self.warned = False
        if self.clock() - self.last_seen <= self.timeout:
            return
        # Re-read under the election lock: another producer may have recovered
        # it, or a launch reservation may have become a real tray process.
        with self.registry.locked():
            current = self.registry.read()
            if current != record:
                self._observe(current)
                return
            if self.alive(record):
                if not self.warned:
                    log.warning("RasterMoves Tray PID %s has missed heartbeats for over %s seconds; "
                                "process still exists, so no duplicate will be started", record["pid"], self.timeout)
                    self.warned = True
                return
            log.info("RasterMoves Tray PID %s is gone; replacing its stale registration", record["pid"])
            self.registry.clear(record)
            self.next_launch = 0.0
            self._observe(self._start_missing())

    def _run(self):
        loop = asyncio.ProactorEventLoop() if os.name == "nt" else asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            while not self.stop.is_set():
                try:
                    loop.run_until_complete(self.check())
                except Exception as exc:
                    if not self.warned:
                        log.warning("RasterMoves tray supervision unavailable (%s); not replacing an "
                                    "unverified owner", type(exc).__name__)
                        self.warned = True
                finally:
                    self.first_check.set()
                self.stop.wait(self.interval)
        finally:
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()

    def start(self):
        self.thread.start()
        # A short-lived CLI invocation must at least attempt the initial
        # election. Do not wait for Qt or for a bitmap subscription.
        self.first_check.wait(6)
        return self

    def close(self):
        self.stop.set()
        if self.thread.is_alive() and threading.current_thread() is not self.thread:
            self.thread.join(timeout=6)
        # Tray lifetime is independent of the renderer; never terminate it here.


class TrayOwner:
    """The tray claims the global PID file and serves a separate heartbeat pipe."""
    def __init__(self, directory=None):
        self.registry = Registry(directory)
        self.record = None
        self.counter = 0
        self.counter_lock = threading.Lock()
        self.loop = None
        self.stop = None
        self.ready = threading.Event()
        self.error = None
        self.thread = None
        self.closed = False

    def claim(self):
        nonce = os.environ.pop(LAUNCH_ID, None)
        with self.registry.locked():
            old = self.registry.read()
            if old is not None:
                reserved = old["pending"] and nonce == old["instance_id"]
                if not reserved and owner_alive(old):
                    return False
                self.registry.clear(old)
            self.record = new_record(os.getpid(), self.registry.directory, instance_id=nonce if old and reserved else None)
            self.registry.write(self.record)
        return True

    def beat(self):
        # Called by a Qt timer on the GUI thread, not by the server thread.
        # A wedged GUI cannot look healthy just because its pipe still responds.
        with self.counter_lock:
            self.counter += 1

    async def _serve(self):
        from aiohttp import web

        self.stop = asyncio.Event()
        record = self.record

        async def heartbeat(request):
            supplied = request.headers.get("Authorization", "")
            if not supplied.isascii() or not secrets.compare_digest(supplied, "Bearer " + record["token"]):
                raise web.HTTPUnauthorized()
            with self.counter_lock:
                counter = self.counter
            return web.json_response({"pid": record["pid"], "instance_id": record["instance_id"],
                                      "heartbeat": counter})

        app = web.Application(client_max_size=4096)
        app.router.add_get("/heartbeat", heartbeat)
        runner = web.AppRunner(app, access_log=None, shutdown_timeout=1)
        try:
            await runner.setup()
            if os.name == "nt":
                site = web.NamedPipeSite(runner, record["endpoint"])
            else:
                path = Path(record["endpoint"])
                if path.exists() or path.is_symlink():
                    raise OSError("Unexpected tray heartbeat socket already exists")
                site = web.UnixSite(runner, str(path))
            await site.start()
            if os.name != "nt":
                os.chmod(record["endpoint"], 0o600)
            self.ready.set()
            if not self.closed:
                await self.stop.wait()
        finally:
            await runner.cleanup()

    def _run(self):
        loop = asyncio.ProactorEventLoop() if os.name == "nt" else asyncio.new_event_loop()
        self.loop = loop
        try:
            asyncio.set_event_loop(loop)
            loop.run_until_complete(self._serve())
        except Exception as exc:
            self.error = exc
            log.warning("Tray heartbeat endpoint failed (%s)", type(exc).__name__)
        finally:
            self.ready.set()
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()

    def start(self):
        if self.record is None:
            raise RuntimeError("Claim the tray PID file before starting its heartbeat")
        self.thread = threading.Thread(target=self._run, name="rastermoves-tray-heartbeat", daemon=True)
        self.thread.start()
        if not self.ready.wait(8) or self.error is not None:
            raise RuntimeError("Cannot start RasterMoves Tray heartbeat endpoint")
        return self

    def close(self):
        self.closed = True
        if self.loop is not None and self.stop is not None:
            try:
                self.loop.call_soon_threadsafe(self.stop.set)
            except RuntimeError:
                pass
        if self.thread is not None:
            self.thread.join(timeout=4)
            if self.thread.is_alive():
                # Do not allow a second tray while this endpoint still lives.
                return
        if self.record is not None:
            try:
                with self.registry.locked():
                    self.registry.clear(self.record)
            except Exception as exc:
                log.warning("Could not clear tray PID file (%s); watchdog will check the old PID", type(exc).__name__)
            self.record = None
