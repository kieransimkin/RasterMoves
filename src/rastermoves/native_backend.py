"""Run a local stable-diffusion.cpp CLI using explicit image-only recipes.

No shell, server, Python from model repositories, or model-name guessing.
A missing executable is reported before any multi-gigabyte download. Once the
native backend is selected, a failure is not silently retried on Diffusers.
"""
from __future__ import annotations

import codecs
from collections import deque
import hashlib
import inspect
import json
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
from rastermoves.temporary import TemporaryDirectory
import threading

from filelock import FileLock
from PIL import Image

from . import __version__
from .checkpoints import resolve_checkpoint, checkpoint_dir
from .downloads import Downloader, sha256_file
from .errors import UpscaleError
from .flux import FLUX_MODELS, acquire_gguf
from .native_catalog import NATIVE, NATIVE_ONLY, UPSTREAM_COMMIT
from .network import atomic_json
from .moves import publish_bitmap
from .paths import project_root


ENGINES = ("auto", "sd.cpp", "diffusers")


def find_executable(cache=None):
    """Only discover an explicit, installed executable; never fetch executable code."""
    override = os.environ.get("RASTERMOVES_SD_CPP")
    if override:
        path = Path(override).expanduser()
        if not path.is_file():
            raise UpscaleError("RASTERMOVES_SD_CPP must name an installed sd-cli executable.")
        return path.resolve()
    name = "sd-cli.exe" if os.name == "nt" else "sd-cli"
    roots = [project_root()]
    if cache is not None:
        roots.insert(0, Path(cache).expanduser().resolve().parent)
    for root in roots:
        home = root / "tools" / "stable-diffusion.cpp"
        for directory in (home, home / "bin", home / "build" / "bin" / "Release", home / "build" / "bin"):
            path = directory / name
            if path.is_file():
                return path.resolve()
    found = shutil.which(name)
    return Path(found).resolve() if found else None


def native_eligible(options):
    recipe = NATIVE.get(options.model)
    return (recipe is not None and options.mode in recipe.modes and not options.loras
            and not getattr(options, "controlnets", ()) and not getattr(options, "reference_adapter", None)
            and options.precision == "auto" and options.offload in {"auto", "none"}
            and not (options.negative_prompt.strip() and not recipe.negative)
            and (not options.checkpoint or options.model in {"sd15", "sdxl"}))


def choose_engine(options, cache=None):
    """Prefer native for compatible installed recipes; don't downgrade a run."""
    if options.backend == "diffusers":
        if options.device.startswith(("vulkan", "metal")):
            raise UpscaleError("Vulkan/Metal device selection requires the native backend (use mps for Diffusers).")
        if options.model in NATIVE_ONLY:
            raise UpscaleError("This model requires the stable-diffusion.cpp backend.")
        return "diffusers", None
    eligible = native_eligible(options)
    required = options.backend == "sd.cpp" or options.model in NATIVE_ONLY
    if not eligible:
        if required or options.device.startswith(("vulkan", "metal")):
            raise UpscaleError("No compatible native recipe/settings. Native recipes require auto precision, auto/none offload and no LoRA selections. Use Diffusers for supported alternatives.")
        return "diffusers", None
    exe = find_executable(cache)
    if exe is None:
        if required or options.device.startswith(("vulkan", "metal")):
            raise UpscaleError("Install the stable-diffusion.cpp sd-cli binary (CUDA/Vulkan build) and set RASTERMOVES_SD_CPP to its full path, or place it in tools/stable-diffusion.cpp/. See docs/NATIVE_DIFFUSION.md.")
        return "diffusers", None
    return "sd.cpp", exe


def _probe(exe, args):
    try:
        proc = subprocess.run([str(exe), *args], cwd=str(exe.parent), stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                              timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise UpscaleError(f"Cannot run the installed sd-cli ({type(exc).__name__}). Check its DLLs and GPU drivers.") from exc
    if proc.returncode:
        raise UpscaleError(f"sd-cli {' '.join(args)} failed (exit {proc.returncode}): {proc.stdout[-500:]}")
    return proc.stdout


def inspect_runtime(exe, device):
    version = _probe(exe, ["--version"]).strip()
    help_text = _probe(exe, ["--help"])
    required = ("--backend", "--auto-fit", "--max-vram", "--list-devices", "--attn-type", "--vae-tiling", "--ref-image")
    if any(flag not in help_text for flag in required):
        raise UpscaleError(f"sd-cli is too old for this backend. Build/update to the documented revision {UPSTREAM_COMMIT[:12]} or a compatible newer build.")
    devices = _probe(exe, ["--list-devices"])
    available = {line.split("\t", 1)[0].strip().casefold(): line.split("\t", 1)[0].strip()
                 for line in devices.splitlines() if "\t" in line}
    if not available:
        raise UpscaleError("sd-cli did not report any devices. Check its backend build.")
    if device == "auto":
        candidates = sorted(available, key=lambda name: (
            0 if name.startswith("cuda") else 1 if name.startswith("vulkan") else 2 if name.startswith("metal") else 3, name))
        name = candidates[0]
        if not name.startswith(("cuda", "vulkan", "metal")):
            raise UpscaleError("No native GPU device reported. Install a CUDA/Vulkan/Metal build or explicitly select CPU.")
    else:
        requested = device.casefold().replace(":", "")
        if requested == "mps":
            requested = "metal"
        if requested in available:
            name = requested
        else:
            choices = [x for x in available if x.startswith(requested) and (requested in {"cuda", "vulkan", "metal"})]
            if not choices:
                raise UpscaleError(f"Native device {device} unavailable. sd-cli reports: {', '.join(available)}")
            name = sorted(choices)[0]
    return {"version": version[:2000], "device": available[name], "help": help_text}


def _get(record, key, default=None):
    return record.get(key, default) if isinstance(record, dict) else getattr(record, key, default)


def _stamp(path):
    st = path.stat()
    return st.st_size, st.st_mtime_ns, st.st_ino


def _pin(asset, cache, offline, status):
    """Resolve only the named publisher file, store immutable revision and digest.

    On first use we trust the selected publisher's Hub metadata, not a mutable
    'main' download. Offline runs never resolve a missing manifest over the wire.
    """
    key = hashlib.sha256(f"{asset.repo}\0{asset.filename}\0{asset.revision or ''}\0{asset.sha256 or ''}".encode()).hexdigest()
    path = cache / "native-manifests" / (key + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock", timeout=60):
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
        elif offline:
            return None
        else:
            from huggingface_hub import HfApi
            status(f"Resolving exact model file · {asset.repo}/{asset.filename}")
            try:
                info = HfApi().model_info(asset.repo, revision=asset.revision, files_metadata=True)
                file = next(x for x in info.siblings if x.rfilename == asset.filename)
                lfs = _get(file, "lfs")
                data = {"repo": asset.repo, "filename": asset.filename, "revision": info.sha,
                        "sha256": _get(lfs, "sha256") if lfs else None,
                        "blob_id": _get(file, "blob_id"), "size": _get(file, "size")}
            except Exception as exc:
                raise UpscaleError(f"Cannot resolve {asset.repo}/{asset.filename}. Check model access or place the named component in models/checkpoints.") from exc
            _validate_pin(asset, data)
            atomic_json(path, data)
        _validate_pin(asset, data)
        return data


def _validate_pin(asset, data):
    if (not isinstance(data, dict) or data.get("repo") != asset.repo or data.get("filename") != asset.filename
            or not re.fullmatch(r"[0-9a-f]{40}", data.get("revision") or "")
            or (asset.revision and not data["revision"].startswith(asset.revision))
            or not (re.fullmatch(r"[0-9a-f]{64}", data.get("sha256") or "")
                    or re.fullmatch(r"[0-9a-f]{40}", data.get("blob_id") or ""))
            or (asset.sha256 and data.get("sha256") != asset.sha256)):
        raise UpscaleError(f"Invalid pinned manifest for {asset.filename}.")


def acquire_asset(asset, cache, *, offline, strict, status, byte_progress, tqdm_class, cancel, local_only=False):
    # Pre-existing trusted model files can be used offline; strict mode requires a
    # publisher digest. Remote files always require a pinned integrity manifest.
    cache = Path(cache)
    local = checkpoint_dir(cache) / asset.local_name
    cancel()
    if local.is_symlink() or (local.exists() and not local.is_file()):
        raise UpscaleError(f"Expected a regular local model component: {local}")
    pin = _pin(asset, cache, offline or local.exists() or local_only, status)
    if local.is_file():
        path, source = local, "local-checkpoint"
        status(f"Using local component · {local.name}")
    else:
        if local_only:
            raise UpscaleError(f"Install a trusted converted {asset.local_name} in models/checkpoints; see {asset.repo}.")
        if pin is None:
            raise UpscaleError(f"Offline: no pinned manifest for {asset.filename}. Download once online or provide the local component.")
        from huggingface_hub import hf_hub_download, try_to_load_from_cache
        args = dict(revision=pin["revision"], cache_dir=str(cache / "diffusion-hub"))
        cached = try_to_load_from_cache(asset.repo, asset.filename, **args)
        if isinstance(cached, (str, Path)) and Path(cached).is_file():
            path = Path(cached)
        else:
            status(f"Downloading · {asset.filename}" if not offline else f"Checking offline cache · {asset.filename}")
            args["local_files_only"] = offline
            if not offline and "tqdm_class" in inspect.signature(hf_hub_download).parameters:
                args["tqdm_class"] = tqdm_class(byte_progress(f"Downloading {asset.filename}", rate=True))
            try:
                path = Path(hf_hub_download(asset.repo, asset.filename, **args))
            except Exception as exc:
                raise UpscaleError(f"Cannot obtain {asset.repo}/{asset.filename}. Check Hugging Face access, disk space and offline settings.") from exc
        source = "huggingface"
    before = _stamp(path)
    status(f"Verifying component · {asset.filename}")
    report = byte_progress(f"Hashing {asset.filename}")
    def update(done, total):
        cancel()
        report(done, total)
    digest = sha256_file(path, progress=update)
    expected = asset.sha256 or (pin or {}).get("sha256")
    verified = bool(expected and expected == digest)
    if expected and not verified:
        raise UpscaleError(f"Checksum mismatch for {asset.filename}; remove/replace the incorrect file.")
    if pin and pin.get("size") is not None and before[0] != pin["size"]:
        raise UpscaleError(f"Size mismatch for {asset.filename}.")
    if pin and not expected:
        # Ordinary Git blobs (such as tokenizer JSON) are small; stream rather
        # than loading untrusted metadata of arbitrary size into memory.
        h = hashlib.sha1(f"blob {before[0]}\0".encode())
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                cancel()
                h.update(block)
        verified = h.hexdigest() == pin.get("blob_id")
        if not verified:
            raise UpscaleError(f"Git object checksum mismatch for {asset.filename}.")
    if source == "huggingface" and not verified or strict and not verified:
        raise UpscaleError(f"No verified publisher digest for {asset.filename}.")
    if _stamp(path) != before:
        raise UpscaleError(f"Model file changed while hashing: {asset.filename}")
    if asset.filename.endswith(".gguf"):
        with path.open("rb") as f:
            if f.read(4) != b"GGUF":
                raise UpscaleError(f"Invalid GGUF file: {asset.filename}")
    return path, {"repo_id": asset.repo, "filename": asset.filename, "source": source,
                  "revision": (pin or {}).get("revision"), "sha256": digest, "size": before[0],
                  "content_address_verified": verified}, before


def build_command(exe, recipe, options, runtime, assets, output, size, *, source=None, mask=None):
    args = [str(exe), "-p", options.prompt, "-o", str(output), "-W", str(size[0]), "-H", str(size[1]),
            "--seed", str(options.seed), "--steps", str(options.steps), "--rng", "cpu",
            "--backend", runtime["device"], "--auto-fit", "on" if options.offload == "auto" else "off",
            "--max-vram", str(options.vram_gb), "--attn-type", "auto",
            "--vae-tiling", "--sampling-method", "euler", "--log-level", "info"]
    if recipe.flux_guidance:
        args += ["--guidance", str(options.guidance), "--cfg-scale", "2" if options.negative_prompt.strip() else "1"]
    else:
        args += ["--cfg-scale", str(options.guidance)]
    if options.negative_prompt.strip():
        args += ["-n", options.negative_prompt]
    for flag, path in assets:
        args += [flag, str(path)]
    if source is not None:
        if recipe.reference:
            args += ["-r", str(source)]
        else:
            args += ["--init-img", str(source), "--strength", str(options.strength)]
    if mask is not None:
        args += ["--mask", str(mask)]
    if recipe.id.startswith("sdxl-lightning-") or recipe.id == "sd-turbo":
        # Euler trailing timesteps, from the published scaled-linear training schedule.
        import math
        alpha = 1.0
        sigmas = []
        for i in range(1000):
            beta = (math.sqrt(0.00085) + i / 999 * (math.sqrt(0.012) - math.sqrt(0.00085))) ** 2
            alpha *= 1 - beta
            sigmas.append(math.sqrt((1 - alpha) / alpha))
        trailing = [sigmas[round(1000 - i * 1000 / options.steps) - 1] for i in range(options.steps)]
        args += ["--sigmas", ",".join(f"{v:.9g}" for v in (*trailing, 0.0))]
    args += list(recipe.extra)
    return args


_SAMPLE = re.compile(r"(?<![\d/])(\d+)\s*/\s*(\d+)(?![\d/])")


def run_process(args, *, cwd, status, cancel, env=None, engine_label="sd.cpp"):
    """Drain native stdout/stderr concurrently, even during slow GPU transfers."""
    lines = queue.Queue()
    tail = deque(maxlen=20)
    try:
        proc = subprocess.Popen(args, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, shell=False, env=env,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError as exc:
        raise UpscaleError(f"Cannot start inference executable: {exc}") from exc
    def reader():
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        pending = ""
        try:
            for chunk in iter(lambda: proc.stdout.read1(4096), b""):
                pending += decoder.decode(chunk)
                parts = re.split(r"[\r\n]", pending)
                pending = parts.pop()
                for line in parts:
                    if line.strip():
                        lines.put(line.strip())
                if len(pending) > 8192:
                    lines.put(pending[:8192])
                    pending = ""
            pending += decoder.decode(b"", final=True)
            if pending.strip():
                lines.put(pending.strip())
        finally:
            lines.put(None)
    worker = threading.Thread(target=reader, name="rastermoves-sd-cli-output", daemon=True)
    worker.start()
    sampling = False
    completed = None
    try:
        while True:
            cancel()
            try:
                line = lines.get(timeout=0.1)
            except queue.Empty:
                continue
            if line is None:
                break
            # Avoid forwarding the prompt or giant native debug lines verbatim.
            # Native output contains status and paths; never publish it externally.
            line = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", line)[:500]
            tail.append(line)
            lower = line.lower()
            if "sampling" in lower or "denoising" in lower:
                sampling = True
            if "decode" in lower or "saving" in lower:
                sampling = False
            match = _SAMPLE.search(line) if sampling else None
            if match and 0 < int(match[2]) <= 1000 and 0 <= int(match[1]) <= int(match[2]):
                done, total = map(int, match.groups())
                completed = done
                label = "Native" if engine_label == "sd.cpp" else engine_label
                status(f"{label} sampling · {done}/{total} · {line}", 100 * done / total)
            else:
                status(f"{engine_label} · {line}", None)
        while proc.poll() is None:
            cancel()
            try:
                proc.wait(timeout=0.1)
            except subprocess.TimeoutExpired:
                pass
        cancel()
        if proc.returncode:
            raise UpscaleError(f"Inference executable failed (exit {proc.returncode}). " + " | ".join(tail)[-1600:])
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        worker.join(timeout=2)
        proc.stdout.close()
    return completed


def render_native(options, exe, *, color, alpha, binary, size, padded, cache_dir, offline,
                  strict_checksums, progress, cancelled):
    # Import these lazily to avoid a cycle with the shared diffusion engine.
    from .diffusion import _status, _cancel, _byte_progress, _hub_progress_class, _pad
    recipe = NATIVE[options.model]
    cancel = lambda: _cancel(cancelled)
    status = lambda message, pct=None: _status(progress, message, pct)
    report_bytes = lambda label, **kw: _byte_progress(progress, label, **kw)
    cache = Downloader(cache_dir, offline=offline)
    cancel()
    status("Checking stable-diffusion.cpp binary and GPU devices")
    runtime = inspect_runtime(exe, options.device)
    cancel()
    status(f"Using stable-diffusion.cpp · {runtime['device']} · native automatic memory fit")
    assets, inventory, stamps = [], [], []
    if options.model in FLUX_MODELS:
        path, record, stamp = acquire_gguf(cache.root, offline=cache.offline, status=status,
                                          byte_progress=report_bytes, tqdm_class=_hub_progress_class,
                                          cancel=cancel, model=options.model)
        assets.append(("--diffusion-model", path.resolve()))
        inventory.append(record)
        stamps.append((path, (stamp.st_size, stamp.st_mtime_ns, stamp.st_ino)))
    for asset in recipe.assets:
        if asset.edit_only and options.mode != "edit":
            continue
        if options.checkpoint and asset.flag == "--model":
            info = resolve_checkpoint(options.checkpoint, cache.root, mode=options.mode)
            if info.family != options.model:
                raise UpscaleError("Local checkpoint architecture does not match the model.")
            if strict_checksums:
                raise UpscaleError("Local SD checkpoint has no pinned publisher digest.")
            path = info.path
            stamp = _stamp(path)
            local_progress = report_bytes("Hashing local checkpoint")
            digest = sha256_file(path, progress=lambda a, b: (cancel(), local_progress(a, b)))
            record = {"filename": info.name, "sha256": digest, "size": stamp[0], "source": "local-checkpoint", "content_address_verified": False}
        else:
            path, record, stamp = acquire_asset(asset, cache.root, offline=cache.offline,
                strict=strict_checksums, status=status, byte_progress=report_bytes, tqdm_class=_hub_progress_class,
                cancel=cancel, local_only=recipe.local_only)
        assets.append((asset.flag, path.resolve()))
        inventory.append(record)
        stamps.append((path, stamp))
    with TemporaryDirectory(prefix="native-run-", dir=cache.root) as name:
        work = Path(name).resolve()
        source = mask = None
        if color is not None:
            source = work / "input.png"
            _pad(color, padded).save(source)
        if binary is not None:
            mask = work / "mask.png"
            _pad(binary, padded).save(mask)
        output = work / "native.png"
        command = build_command(exe, recipe, options, runtime, assets, output, padded, source=source, mask=mask)
        status(f"Starting native inference · {recipe.label} · {runtime['device']}")
        steps = run_process(command, cwd=work, status=status, cancel=cancel)
        if not output.is_file() or output.is_symlink():
            raise UpscaleError("Native inference completed without the expected PNG output.")
        for path, stamp in stamps:
            if _stamp(path) != stamp:
                raise UpscaleError(f"Model component changed during inference: {path.name}")
        with Image.open(output) as result:
            if result.size != padded or getattr(result, "n_frames", 1) != 1:
                raise UpscaleError(f"Unexpected native output dimensions {result.size}; expected {padded}.")
            image = result.convert("RGBA" if options.mode == "generate" and "A" in result.getbands() else "RGB")
            publish_bitmap(image, "inference", phase=options.mode, model_id=options.model, backend="sd.cpp")
            image = image.crop((0, 0, *size))
        if binary is not None:
            image = Image.composite(image, color, binary)
        if alpha is not None:
            image.putalpha(alpha)
        cancel()
    from dataclasses import asdict
    return image, {"software": "RasterMoves", "software_version": __version__, "options": asdict(options),
                   "backend": "sd.cpp", "runtime_versions": {"stable-diffusion.cpp": runtime["version"]},
                   "device": runtime["device"], "precision": "native weight format", "component": {"files": inventory},
                   "pipeline": "stable-diffusion.cpp", "output_size": list(size), "working_size": list(padded),
                   "executed_denoising_steps": steps, "native_contract_revision": UPSTREAM_COMMIT,
                   "vram_budget_gb": options.vram_gb, "source_alpha_preserved": alpha is not None}
