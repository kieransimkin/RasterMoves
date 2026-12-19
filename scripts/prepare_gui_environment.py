"""Install the source GUI stack and verify acceleration in the same virtualenv."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
EXTRAS = ".[all,refine,controlnet,extra-arches,gui]"
PROBE = """
import json
result = {"torch": None, "cuda_build": None, "hip_build": None,
          "cuda_ready": False, "gpu": None, "mps_ready": False, "error": None}
try:
    import torch
    result.update(torch=str(torch.__version__), cuda_build=torch.version.cuda,
                  hip_build=getattr(torch.version, "hip", None))
    result["mps_ready"] = torch.backends.mps.is_available()
    if torch.cuda.is_available():
        # A real allocation and kernel, not just a driver presence check.
        value = torch.ones(1, device="cuda") + 1
        torch.cuda.synchronize()
        if value.item() != 2:
            raise RuntimeError("CUDA arithmetic probe failed")
        result.update(cuda_ready=True, gpu=torch.cuda.get_device_name())
except Exception as exc:
    result["error"] = f"{type(exc).__name__}: {exc}"
print(json.dumps(result))
"""


def say(message):
    print(f"[RasterMoves] {message}", flush=True)


def nvidia_devices():
    """Find visible NVIDIA GPUs, including standard Windows/WSL tool locations."""
    candidates = [shutil.which("nvidia-smi")]
    if os.name == "nt":
        candidates.extend([
            Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/nvidia-smi.exe",
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation/NVSMI/nvidia-smi.exe",
        ])
    else:
        candidates.append(Path("/usr/lib/wsl/lib/nvidia-smi"))
    for command in candidates:
        if not command:
            continue
        try:
            result = subprocess.run([str(command), "--query-gpu=name", "--format=csv,noheader"],
                                    capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0:
            names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
            if names:
                return names
    return []


def probe_torch():
    # Keep torch imports in a child: Windows cannot replace loaded DLLs.
    result = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, timeout=120)
    if result.stderr.strip():
        say(result.stderr.strip())
    if result.returncode:
        raise RuntimeError(f"PyTorch probe exited with code {result.returncode}.")
    try:
        return json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
        raise RuntimeError("PyTorch probe did not return valid diagnostics.") from exc


def install(uv, backend, *, repair=False):
    args = [uv, "pip", "install", "--python", sys.executable, "--torch-backend", backend]
    if repair:
        args.extend(["--reinstall-package", "torch", "--reinstall-package", "torchvision"])
    args.extend(["-e", EXTRAS])
    say(f"{'Repairing PyTorch GPU installation' if repair else 'Installing/updating GUI dependencies'} (backend: {backend})...")
    subprocess.run(args, cwd=ROOT, check=True)


def prepare(uv, backend="auto"):
    names = nvidia_devices() if backend == "auto" or backend.startswith("cu") else []
    require_cuda = backend.startswith("cu") or (backend == "auto" and bool(names))
    if names:
        say("Detected NVIDIA GPU(s): " + ", ".join(names))
    install(uv, backend)
    say("Testing installed PyTorch acceleration...")
    info = probe_torch()
    if require_cuda and not (info["cuda_build"] and info["cuda_ready"]):
        if not info["cuda_build"]:
            say("NVIDIA CUDA is required but the installed PyTorch is not a CUDA build; reinstalling the matching wheels.")
            install(uv, backend, repair=True)
            info = probe_torch()
        if not (info["cuda_build"] and info["cuda_ready"]):
            raise RuntimeError(
                f"NVIDIA CUDA verification failed (torch={info['torch']}, CUDA build={info['cuda_build']}, "
                f"detail={info['error'] or 'CUDA is not available'}). Check nvidia-smi and the NVIDIA driver, "
                "update uv if necessary, and retry with a supported CUDA backend. "
                "Set UV_TORCH_BACKEND=cpu only for an intentional CPU fallback."
            )
    if not info["torch"] or info["error"]:
        raise RuntimeError(f"PyTorch runtime check failed: {info['error'] or 'PyTorch unavailable'}")
    say(f"PyTorch {info['torch']} | CUDA build: {info['cuda_build'] or 'none'}")
    if info["cuda_ready"]:
        say(f"GPU verified: {info['gpu']} ({'CUDA' if info['cuda_build'] else 'PyTorch accelerator'}).")
    elif info["mps_ready"]:
        say("Apple MPS available.")
    else:
        say("WARNING: no usable GPU detected by PyTorch. Automatic diffusion device selection will use CPU.")
    return info


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        raise SystemExit("Usage: prepare_gui_environment.py PATH_TO_UV")
    try:
        prepare(argv[0], os.environ.get("UV_TORCH_BACKEND") or "auto")
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        say(f"ERROR: {exc}")
        say("If uv rejected --torch-backend, update uv and retry.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
