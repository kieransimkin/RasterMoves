"""Source launcher policy tests; no network, GPU, or real installs required."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prepare_gui_environment", ROOT / "scripts/prepare_gui_environment.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def runtime(*, cuda=False, build=None, error=None, mps=False):
    return {"torch": "2.8.0", "cuda_build": build, "hip_build": None,
            "cuda_ready": cuda, "gpu": "NVIDIA Test" if cuda else None,
            "mps_ready": mps, "error": error}


def setup(monkeypatch, names, results):
    calls = []
    monkeypatch.setattr(launcher, "nvidia_devices", lambda: names)
    monkeypatch.setattr(launcher, "install", lambda uv, backend, repair=False: calls.append((uv, backend, repair)))
    probes = iter(results)
    monkeypatch.setattr(launcher, "probe_torch", lambda: next(probes))
    return calls


def test_nvidia_cpu_wheel_is_repaired(monkeypatch):
    calls = setup(monkeypatch, ["RTX"], [runtime(), runtime(cuda=True, build="12.8")])
    assert launcher.prepare("uv")["cuda_ready"]
    assert calls == [("uv", "auto", False), ("uv", "auto", True)]


def test_working_cuda_is_not_reinstalled(monkeypatch):
    calls = setup(monkeypatch, ["RTX"], [runtime(cuda=True, build="12.8")])
    launcher.prepare("uv")
    assert calls == [("uv", "auto", False)]


def test_nvidia_failure_is_not_silently_accepted(monkeypatch):
    calls = setup(monkeypatch, ["RTX"], [runtime(), runtime()])
    with pytest.raises(RuntimeError, match="CUDA verification failed"):
        launcher.prepare("uv")
    assert len(calls) == 2


def test_driver_problem_is_reported_without_reinstall_loop(monkeypatch):
    calls = setup(monkeypatch, ["RTX"], [runtime(build="12.8", error="driver unavailable")])
    with pytest.raises(RuntimeError, match="driver unavailable"):
        launcher.prepare("uv")
    assert len(calls) == 1


def test_explicit_cuda_is_required_even_without_smi(monkeypatch):
    calls = setup(monkeypatch, [], [runtime(), runtime(cuda=True, build="12.8")])
    launcher.prepare("uv", "cu128")
    assert calls[-1] == ("uv", "cu128", True)


@pytest.mark.parametrize("backend,mps", [("auto", False), ("auto", True), ("cpu", False)])
def test_non_nvidia_or_cpu_opt_out(monkeypatch, backend, mps):
    calls = setup(monkeypatch, [], [runtime(mps=mps)])
    launcher.prepare("uv", backend)
    assert calls == [("uv", backend, False)]


def test_install_uses_current_python_and_gpu_backend(monkeypatch):
    seen = []
    monkeypatch.setattr(launcher.subprocess, "run", lambda args, **kw: seen.append((args, kw)))
    launcher.install("uv path", "auto", repair=True)
    args, kw = seen[0]
    assert args[:6] == ["uv path", "pip", "install", "--python", launcher.sys.executable, "--torch-backend"]
    assert args[6:] == ["auto", "--reinstall-package", "torch", "--reinstall-package", "torchvision", "-e", launcher.EXTRAS]
    assert kw["check"] and kw["cwd"] == ROOT


def test_probe_runs_in_separate_process(monkeypatch):
    import json
    seen = []
    def run(args, **kw):
        seen.append(args)
        return SimpleNamespace(returncode=0, stdout=json.dumps(runtime(cuda=True, build="12.8")), stderr="")
    monkeypatch.setattr(launcher.subprocess, "run", run)
    assert launcher.probe_torch()["cuda_ready"]
    assert seen[0][0] == launcher.sys.executable
    assert 'torch.cuda.synchronize()' in seen[0][2]


@pytest.mark.parametrize("name", ["start_gui.bat", "start_gui.ps1", "start_gui.sh"])
def test_launchers_use_shared_preparation(name):
    script = (ROOT / name).read_text()
    assert "prepare_gui_environment.py" in script
    assert "pip install --python .venv" not in script
