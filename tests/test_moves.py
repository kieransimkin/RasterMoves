"""RasterMoves must delegate to one exact released VibeFlow implementation."""
import importlib
from importlib.metadata import version

import pytest


@pytest.mark.parametrize("module", ["moves", "moves_receiver", "moves_supervisor",
    "moves_composite", "moves_workflow", "moves_tree_ui", "moves_tray"])
def test_legacy_import_is_the_released_module(module):
    assert importlib.import_module(f"rastermoves.{module}") is importlib.import_module(f"danceflow_vibeflow.{module}")


def test_exact_release():
    from danceflow_vibeflow import __version__
    assert __version__ == version("danceflow-vibeflow") == "0.3.4"


def test_shared_service_and_context(monkeypatch):
    from rastermoves import moves as legacy
    from danceflow_vibeflow import moves as canonical
    monkeypatch.setenv("VIBEFLOW_AUTOSTART", "0")
    marker = object()
    monkeypatch.setattr(canonical, "_service", marker)
    assert legacy._service is marker
    assert legacy.workflow_scope is canonical.workflow_scope
    assert legacy.bitmap_job is canonical.bitmap_job


@pytest.mark.parametrize("autostart", [True, False])
def test_rastermoves_owns_service_and_uses_shared_tray(monkeypatch, tmp_path, autostart):
    from rastermoves import moves as legacy
    from danceflow_vibeflow import moves as canonical, moves_supervisor
    started, monitors = [], []

    def start(service):
        started.append(service)
        return service

    class Monitor:
        def __init__(self, directory):
            self.directory = directory

        def start(self):
            monitors.append(self)
            return self

    monkeypatch.setattr(canonical, "_service", None)
    monkeypatch.setattr(canonical, "_failed", False)
    monkeypatch.setattr(canonical, "registry_dir", lambda: tmp_path)
    # 0.3.4 retains separate legacy-compatible tray election state.
    monkeypatch.setattr(canonical, "election_dir", lambda: tmp_path / "election")
    monkeypatch.setattr(canonical.MovesService, "start", start)
    monkeypatch.setattr(moves_supervisor, "TrayMonitor", Monitor)
    monkeypatch.delenv("VIBEFLOW_MOVES", raising=False)
    monkeypatch.delenv("RASTERMOVES_MOVES", raising=False)
    monkeypatch.delenv("RASTERMOVES_TRAY_AUTOSTART", raising=False)
    monkeypatch.setenv("VIBEFLOW_AUTOSTART", "1" if autostart else "0")

    service = legacy.ensure_service()
    assert service is canonical.ensure_service(producer="RasterMoves")
    assert service.producer == "RasterMoves"
    assert service.path == canonical.endpoint(service.pid, tmp_path, producer="RasterMoves")
    assert started == [service]
    assert len(monitors) == int(autostart)
    if autostart:
        assert service.tray_monitor is monitors[0]
        assert service.tray_monitor.directory == tmp_path / "election"
    else:
        assert service.tray_monitor is None


def test_released_tray_animation_resources():
    from danceflow_vibeflow.tray_icon import FRAME_COUNT, SIZES, load_frames

    for size in SIZES:
        frames = list(load_frames(size))
        assert len(frames) == FRAME_COUNT
        assert all(frame.size == (size, size) for frame in frames)
