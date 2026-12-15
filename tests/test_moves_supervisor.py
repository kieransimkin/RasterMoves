"""Model-free tray singleton, election, crash recovery and heartbeat regressions."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

import pytest

from rastermoves import moves_supervisor as s


class Clock:
    now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def setup_monitor(tmp_path, *, alive=lambda _: False):
    clock = Clock()
    launches = []

    def spawn(registry):
        record = s.new_record(os.getpid(), registry.directory, pending=True)
        launches.append(record)
        registry.write(record)
        return record, None

    monitor = s.TrayMonitor(tmp_path / "ipc", clock=clock, spawn=spawn, alive=alive)
    return monitor, clock, launches


async def missing(_):
    return None


def check(monitor, heartbeat=missing):
    asyncio.run(monitor.check(heartbeat))


def test_missing_pidfile_launches_and_reserves_immediately(tmp_path):
    m, clock, launches = setup_monitor(tmp_path)
    check(m)
    assert len(launches) == 1
    assert m.registry.pidfile.is_file()
    assert m.registry.read() == launches[0]
    check(m)
    assert len(launches) == 1
    clock.advance(60)
    check(m)
    assert len(launches) == 1  # strictly more than a minute
    clock.advance(1)
    check(m)
    assert len(launches) == 2
    assert m.registry.read() == launches[1]


def test_live_owner_never_replaced_even_with_frozen_heartbeat(tmp_path):
    calls = []
    m, clock, launches = setup_monitor(tmp_path, alive=lambda record: calls.append(record) or True)
    async def frozen(_):
        return 1
    check(m, frozen)
    clock.advance(60)
    check(m, frozen)
    assert not calls
    clock.advance(1)
    check(m, frozen)
    assert len(calls) == 1 and len(launches) == 1
    clock.advance(120)
    check(m, frozen)
    assert len(launches) == 1


def test_advancing_heartbeat_resets_deadline(tmp_path):
    m, clock, launches = setup_monitor(tmp_path)
    seq = 1
    async def healthy(_):
        return seq
    check(m, healthy)
    for i in range(1, 5):
        clock.advance(40)
        seq += 1
        check(m, healthy)
    assert len(launches) == 1
    clock.advance(59)
    check(m)
    assert len(launches) == 1
    clock.advance(2)
    check(m)
    assert len(launches) == 2


def test_new_pidfile_owner_resets_watchdog(tmp_path):
    m, clock, launches = setup_monitor(tmp_path)
    check(m)
    old = launches[0]
    clock.advance(61)
    new = s.new_record(os.getpid(), m.registry.directory)
    # Another producer won election while our heartbeat probe was in flight.
    async def concurrent_replacement(_):
        with m.registry.locked():
            m.registry.clear(old)
            m.registry.write(new)
        return None
    check(m, concurrent_replacement)
    assert len(launches) == 1
    assert m.registry.read() == new
    assert m.record == new
    assert m.last_seen == clock.now


def test_concurrent_startup_and_recovery_elect_exactly_one(tmp_path):
    m, clock, launches = setup_monitor(tmp_path)
    monitors = [s.TrayMonitor(m.registry.directory, clock=clock, spawn=m.spawn, alive=m.alive)
                for _ in range(8)]
    def burst():
        barrier = threading.Barrier(len(monitors))
        def run(monitor):
            barrier.wait(timeout=5)
            check(monitor)
        with ThreadPoolExecutor(max_workers=len(monitors)) as pool:
            list(pool.map(run, monitors))
    burst()
    assert len(launches) == 1
    clock.advance(61)
    burst()
    assert len(launches) == 2
    assert m.registry.read() == launches[-1]


def test_live_pid_creation_time_and_reused_pid(tmp_path):
    record = s.new_record(os.getpid(), tmp_path)
    assert s.owner_alive(record)
    assert not s.owner_alive({**record, "process_created": record["process_created"] - 100})


def test_pidfile_cleanup_does_not_remove_replacement(tmp_path):
    owner = s.TrayOwner(tmp_path / "ipc")
    assert owner.claim()
    original = owner.record
    assert not s.TrayOwner(owner.registry.directory).claim()
    replacement = s.new_record(os.getpid(), owner.registry.directory)
    with owner.registry.locked():
        owner.registry.write(replacement)
    owner.close()
    assert owner.registry.read() == replacement
    with owner.registry.locked():
        assert not owner.registry.clear(original)
        assert owner.registry.clear(replacement)
    assert not owner.registry.pidfile.exists()
    with owner.registry.locked():
        assert owner.registry.lockfile.exists()


def test_reservation_handoff_and_graceful_exit(tmp_path, monkeypatch):
    owner = s.TrayOwner(tmp_path / "ipc")
    record = s.new_record(os.getpid(), owner.registry.directory, pending=True)
    with owner.registry.locked():
        owner.registry.write(record)
    monkeypatch.setenv(s.LAUNCH_ID, record["instance_id"])
    assert owner.claim()
    assert owner.record["instance_id"] == record["instance_id"]
    assert not owner.record["pending"]
    assert s.LAUNCH_ID not in os.environ
    owner.close()
    assert not owner.registry.pidfile.exists()
    with owner.registry.locked():
        assert owner.registry.lockfile.exists()


def test_malformed_pidfile_is_not_removed(tmp_path):
    m, _, launches = setup_monitor(tmp_path)
    with m.registry.locked():
        m.registry.pidfile.write_text("not json", encoding="utf-8")
        if os.name != "nt":
            m.registry.pidfile.chmod(0o600)
    with pytest.raises(ValueError):
        check(m)
    assert not launches
    assert m.registry.pidfile.read_text() == "not json"


def test_real_local_heartbeat_authentication_and_cleanup():
    pytest.importorskip("aiohttp")
    # macOS AF_UNIX path length is short; Windows uses the real named pipe.
    with tempfile.TemporaryDirectory(prefix="rmhb-", dir="/tmp" if os.name != "nt" else None) as scratch:
        owner = s.TrayOwner(Path(scratch) / "ipc")
        assert owner.claim()
        try:
            owner.start()
            owner.beat()
            loop = asyncio.ProactorEventLoop() if os.name == "nt" else asyncio.new_event_loop()
            try:
                assert loop.run_until_complete(s.probe(owner.record)) == 1
                assert loop.run_until_complete(s.probe({**owner.record, "token": "wrong"})) is None
                owner.beat()
                assert loop.run_until_complete(s.probe(owner.record)) == 2
            finally:
                loop.close()
        finally:
            owner.close()
        assert not owner.registry.pidfile.exists()
        if os.name != "nt":
            assert not list(owner.registry.directory.glob("*.sock"))


def test_actual_dead_process_detection():
    with tempfile.TemporaryDirectory(prefix="rm-pid-") as scratch:
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            record = s.new_record(child.pid, Path(scratch))
            assert s.owner_alive(record)
        finally:
            child.terminate()
            child.wait(timeout=5)
        assert not s.owner_alive(record)


def test_failed_launch_backoff(tmp_path):
    m, clock, launches = setup_monitor(tmp_path)
    def fail(registry):
        launches.append(True)
        raise OSError("missing tray")
    m.spawn = fail
    check(m)
    assert len(launches) == 1 and not m.registry.pidfile.exists()
    clock.advance(59)
    check(m)
    assert len(launches) == 1
    clock.advance(1)
    check(m)
    assert len(launches) == 2


def test_actual_detached_launch_crash_and_restart(monkeypatch):
    pytest.importorskip("aiohttp")
    # A real independent child claims the launch reservation, starts the pipe,
    # and emits heartbeats. No Qt or model libraries are necessary.
    code = '''
import sys, time
from pathlib import Path
from rastermoves.moves_supervisor import TrayOwner
owner = TrayOwner(Path(sys.argv[1]))
if not owner.claim():
    raise SystemExit(1)
try:
    owner.start()
    while True:
        owner.beat()
        time.sleep(0.1)
finally:
    owner.close()
'''
    with tempfile.TemporaryDirectory(prefix="rmwatch-", dir="/tmp" if os.name != "nt" else None) as scratch:
        directory = Path(scratch) / "ipc"
        monkeypatch.setenv("PYTHONPATH", str(Path(s.__file__).resolve().parents[1]) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        monkeypatch.setattr(s, "launch_command", lambda: [sys.executable, "-c", code, str(directory)])
        clock = Clock()
        monitor = s.TrayMonitor(directory, clock=clock)
        children = []

        def await_ready():
            end = time.monotonic() + 12
            while time.monotonic() < end:
                check(monitor, s.probe)
                if monitor.record and not monitor.record["pending"] and monitor.last_heartbeat:
                    return monitor.record
                time.sleep(.05)
            pytest.fail("Detached tray did not claim its reservation and heartbeat")

        try:
            check(monitor)
            children.append(monitor.child)
            first = await_ready()
            child = children[-1]
            child.kill()  # Simulate a crash with a stale pidfile.
            child.wait(timeout=5)
            assert monitor.registry.read() == first
            clock.advance(60)
            check(monitor)
            assert monitor.registry.read() == first
            clock.advance(1)
            check(monitor)
            children.append(monitor.child)
            second = await_ready()
            assert second["instance_id"] != first["instance_id"]
            assert s.owner_alive(second)
            monitor.close()
            assert s.owner_alive(second)  # Closing a renderer leaves its tray running.
        finally:
            for child in children + [monitor.child]:
                if child is not None and child.poll() is None:
                    child.kill()
                    child.wait(timeout=5)


def test_producer_supervises_by_default_and_only_once(monkeypatch, tmp_path):
    from rastermoves import moves
    events = []
    class Service:
        directory = tmp_path
        tray_monitor = None
        def start(self):
            events.append("service")
            return self
        def close(self):
            pass
    class Monitor:
        def __init__(self, directory):
            assert directory == tmp_path
        def start(self):
            events.append("monitor")
            return self
    monkeypatch.setattr(moves, "_service", None)
    monkeypatch.setattr(moves, "_failed", False)
    monkeypatch.setattr(moves, "MovesService", Service)
    monkeypatch.setattr(moves.atexit, "register", lambda _: None)
    monkeypatch.setattr(s, "TrayMonitor", Monitor)
    monkeypatch.delenv("RASTERMOVES_TRAY_AUTOSTART", raising=False)
    monkeypatch.delenv("RASTERMOVES_MOVES", raising=False)
    first = moves.ensure_service()
    assert first is moves.ensure_service()
    assert isinstance(first.tray_monitor, Monitor)
    assert events == ["service", "monitor"]
