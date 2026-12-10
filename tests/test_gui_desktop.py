"""Actual Tk interactions; run with xvfb-run on headless Linux."""
import hashlib
import json
from pathlib import Path
import threading
import time

from PIL import Image
import pytest

tk = pytest.importorskip("tkinter")

from rastermoves.downloads import Downloader, sha256_file
from rastermoves.gui import RasterMovesGUI
from rastermoves.specs import ModelSpec, Resource

pytestmark = pytest.mark.gui


@pytest.fixture
def app(tmp_path, monkeypatch):
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable; run xvfb-run -a python -m pytest tests/test_gui_desktop.py")
    monkeypatch.setattr("rastermoves.gui.messagebox.showerror", lambda *a, **k: pytest.fail(str(a)))
    instance = RasterMovesGUI(root, project_dir=tmp_path)
    root.update()
    yield instance
    if instance.worker:
        instance.cancel_event.set()
        instance.worker.join(5)
        assert not instance.worker.is_alive()
    try:
        root.update()
        instance.close()
    except tk.TclError:
        pass


def wait_for_worker(app):
    deadline = time.monotonic() + 10
    while app.busy and time.monotonic() < deadline:
        app.root.update()
        time.sleep(0.005)
    app.root.update()
    assert not app.busy, "GUI worker did not finish"
    app.worker.join(1)
    assert not app.worker.is_alive()


def install_fixture(app, monkeypatch):
    blob = b"original synthetic test checkpoint" * 100
    resource = Resource(format="pth", urls=("https://example.org/gui-fixture.pth",),
                        size=len(blob), sha256=hashlib.sha256(blob).hexdigest())
    spec = ModelSpec(id="fixture-2x", name="Synthetic GUI test", scale=2, license="CC0-1.0",
                     resources=(resource,))
    app.registry._add(spec)
    app.specs = [spec]
    app.selected_ids = {spec.id}
    app._refresh_models()
    calls = []

    def fetch(downloader, url, destination, _resource):
        calls.append(url)
        with destination.open("wb") as stream:
            for start in range(0, len(blob), 100):
                stream.write(blob[start:start + 100])
                stream.flush()
                downloader._progress(min(start + 100, len(blob)), len(blob), "example.org")
                time.sleep(0.003)

    monkeypatch.setattr(Downloader, "_fetch", fetch)
    return resource, calls


def test_one_default_model_and_filter_preserves_selection(app):
    assert len(app._selected_specs()) == 1
    selected = app._selected_specs()[0].id
    app.search.set("this-filter-hides-every-model")
    assert app.model_list.size() == 0
    assert app._selected_specs()[0].id == selected
    app.search.set("")
    assert len(app.model_list.curselection()) == 1


def test_download_button_and_automatic_upscale_use_project_models(app, monkeypatch, repeat_model, tmp_path):
    resource, calls = install_fixture(app, monkeypatch)
    monkeypatch.setattr("rastermoves.plugins.find_spec", lambda _name: object())
    monkeypatch.setattr("rastermoves.plugins.backend_factories", lambda **_k: {"spandrel": lambda *a, **k: repeat_model})
    source = tmp_path / "image.png"
    Image.new("RGB", (16, 12), "#478ac9").save(source)
    before = sha256_file(source)
    app.set_source(source)
    heartbeat = []

    def tick():
        heartbeat.append(True)
        if app.busy:
            app.root.after(5, tick)

    app.run_button.invoke()
    app.root.after(5, tick)
    assert app.busy
    assert str(app.model_list["state"]) == "disabled"
    assert str(app.run_button["state"]) == "disabled"
    app.set_source(tmp_path / "different.png")
    assert app.source == source
    wait_for_worker(app)
    assert len(heartbeat) > 1  # Painting/input loop ran while model bytes arrived.
    assert len(calls) == 1
    cached = Downloader(tmp_path / "models", offline=True).target(resource)
    assert cached.is_file()
    assert cached.is_relative_to(tmp_path / "models")
    assert sha256_file(source) == before
    assert len(app.entries) == 2
    output = app.entries[1][1]
    with Image.open(output) as result:
        assert result.size == (32, 24)
    summary = json.loads((app.output_dir / "summary.json").read_text())
    assert summary["counts"]["success"] == 1
    assert summary["config"]["session_options"]["backend"] == "auto"
    first = app.output_dir
    app.offline.set(True)
    app.run_button.invoke()
    wait_for_worker(app)
    assert app.output_dir != first
    assert len(calls) == 1  # Second run reuses verified installed weights offline.


def test_manual_download_does_not_require_an_image(app, monkeypatch, tmp_path):
    resource, calls = install_fixture(app, monkeypatch)
    app.output_parent.set(str(tmp_path / "unneeded-output-folder"))
    app.download_button.invoke()
    wait_for_worker(app)
    assert len(calls) == 1
    assert Downloader(tmp_path / "models").target(resource).is_file()
    assert app.output_dir is None
    assert "1 ready, 0 failed" in app.status.get()


def test_cancel_cleans_partial_and_leaves_gui_usable(app, monkeypatch, tmp_path):
    resource, calls = install_fixture(app, monkeypatch)
    app.download_button.invoke()
    app.root.after(15, app.cancel_button.invoke)
    wait_for_worker(app)
    assert not Downloader(tmp_path / "models").target(resource).exists()
    assert not list((tmp_path / "models" / "weights").glob("*.part"))
    assert "cancelled" in app.status.get().lower()
    assert str(app.run_button["state"]) == "normal"


def test_close_waits_for_active_worker_to_return(app, monkeypatch):
    install_fixture(app, monkeypatch)
    entered, release = threading.Event(), threading.Event()

    def blocked(_request, _processing):
        entered.set()
        assert release.wait(2)

    monkeypatch.setattr(app, "_download_models", blocked)
    app.download_button.invoke()
    assert entered.wait(1)
    app.close()
    assert app.root.winfo_exists()
    assert app.cancel_event.is_set()
    release.set()
    app.worker.join(2)
    assert not app.worker.is_alive()


def test_worker_values_are_snapshotted(app, monkeypatch):
    install_fixture(app, monkeypatch)
    request = app._request(False)
    original = request.cache
    app.cache = Path("different-project/models")
    app.backend.set("onnx")
    assert request.cache == original
    assert request.backend == "auto"
