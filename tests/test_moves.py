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
    assert __version__ == version("danceflow-vibeflow") == "0.1.0"


def test_shared_service_and_context(monkeypatch):
    from rastermoves import moves as legacy
    from danceflow_vibeflow import moves as canonical
    monkeypatch.setenv("VIBEFLOW_AUTOSTART", "0")
    marker = object()
    monkeypatch.setattr(canonical, "_service", marker)
    assert legacy._service is marker
    assert legacy.workflow_scope is canonical.workflow_scope
    assert legacy.bitmap_job is canonical.bitmap_job
