"""Whole-frame generative restoration, separate from the tiled SR engine.

SeedVR2 uses the pinned upstream sd.cpp DGL image workflow. SUPIR is an
explicitly configured external runtime, not a dependency of RasterMoves.
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import hashlib
import math
import os
from pathlib import Path
from rastermoves.temporary import TemporaryDirectory

from PIL import Image

from . import __version__
from .downloads import Downloader, sha256_file
from .errors import UpscaleError
from .native_catalog import Asset, UPSTREAM_COMMIT
from .native_backend import acquire_asset, find_executable, inspect_runtime, run_process, _stamp
from .pipeline import _prepare
from .moves import bitmap_job, publish_bitmap

SUPIR_REVISION = "bda91af2000042f8bedfec8897d92917e67c1d88"
SUPIR_TEST_BLOB = "2ff3b1e11c0db7222d22b3b0ab458ce4ce0c25bc"
SEEDVR_REPO = "Comfy-Org/SeedVR2"
SEEDVR_VAE = Asset("--vae", SEEDVR_REPO, "vae/seedvr2_ema_vae_fp16.safetensors",
                    sha256="20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1")
MAX_PIXELS = 4096 * 1024
SUPIR_PROMPT = "Photorealistic, natural detail, preserve composition and identity"


@dataclass(frozen=True)
class RestoreModel:
    label: str
    backend: str
    strengths: str
    weaknesses: str
    hardware: str
    assets: tuple[Asset, ...] = ()
    sign: str = ""

    def describe(self):
        return (f"{self.label}\nStrengths: {self.strengths}\nLimitations: {self.weaknesses}\n"
                f"Hardware (estimated target, not a benchmark): {self.hardware}")


RESTORATION = {
    "seedvr2-3b-int8": RestoreModel(
        "SeedVR2 3B · INT8", "sd.cpp", "One-step generative detail recovery, no text encoder.",
        "Can invent fine details; whole-frame image inference, no temporal consistency or prompt control here.",
        "8–12 GB starting target with auto-fit; 16 GB gives more headroom; 3.46 GB transformer and 0.50 GB VAE.",
        (Asset("--diffusion-model", SEEDVR_REPO, "diffusion_models/seedvr2_3b_int8_convrot.safetensors",
               sha256="c3dec8bcc5916843a8a858572970597462e1f2dc598d6dfd818f6cd40f53a157"), SEEDVR_VAE)),
    "seedvr2-7b-sharp-int8": RestoreModel(
        "SeedVR2 7B Sharp · INT8", "sd.cpp", "Larger detail-recovery network with sharp photographic textures.",
        "Slower, greater memory pressure and potential hallucinated detail; no text prompt.",
        "12–16 GB starting target with auto-fit; 8.33 GB transformer and 0.50 GB VAE; substantial host RAM.",
        (Asset("--diffusion-model", SEEDVR_REPO, "diffusion_models/seedvr2_7b_sharp_int8_convrot.safetensors",
               sha256="db48be2f1cc7e36b01a2aa529810f5d9c6a971edd29be225cf1b0eb18d51c366"), SEEDVR_VAE)),
    "supir-v0q": RestoreModel(
        "SUPIR v0Q · Quality", "supir", "Photorealistic restoration of strongly degraded photos.",
        "May invent texture; slow; external trusted local SUPIR installation; non-commercial terms apply.",
        "CUDA, BF16-capable GPU; 16 GB+ recommended, more may be necessary. Separate legacy Python environment.", sign="Q"),
    "supir-v0f": RestoreModel(
        "SUPIR v0F · Fidelity", "supir", "Preserves existing detail when degradation is mild.",
        "Less aggressive recovery; external trusted local SUPIR installation; non-commercial terms apply.",
        "CUDA, BF16-capable GPU; 16 GB+ recommended, more may be necessary. Separate legacy Python environment.", sign="F"),
}


@dataclass(frozen=True)
class RestorationOptions:
    model: str = "seedvr2-3b-int8"
    factor: int = 2
    seed: int = 0
    device: str = "auto"
    vram_gb: float = 0.0
    prompt: str | None = None
    negative_prompt: str = ""
    steps: int | None = None
    guidance: float | None = None
    accept_supir_terms: bool = False

    def __post_init__(self):
        is_supir = self.model in RESTORATION and RESTORATION[self.model].backend == "supir"
        if self.prompt is None:
            object.__setattr__(self, "prompt", SUPIR_PROMPT if is_supir else "")
        if self.steps is None:
            object.__setattr__(self, "steps", 50 if is_supir else 1)
        if self.guidance is None:
            object.__setattr__(self, "guidance", 4.0 if is_supir else 1.0)

    def validate(self):
        if self.model not in RESTORATION:
            raise UpscaleError("Select a supported restoration model.")
        if type(self.factor) is not int or not 1 <= self.factor <= 4:
            raise UpscaleError("Choose an integer restoration scale from 1 to 4.")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise UpscaleError("Restoration seed must be an integer from 0 to 2**32-1.")
        if isinstance(self.vram_gb, bool) or not isinstance(self.vram_gb, (int, float)) or not math.isfinite(self.vram_gb) or self.vram_gb < 0:
            raise UpscaleError("VRAM budget must be finite and nonnegative (0 = automatic).")
        if not isinstance(self.prompt, str) or not isinstance(self.negative_prompt, str):
            raise UpscaleError("Restoration prompts must be text.")
        if RESTORATION[self.model].backend == "supir":
            if not self.accept_supir_terms:
                raise UpscaleError("SUPIR is non-commercial only without permission. Confirm that your use complies with its terms.")
            if self.device not in {"auto", "cuda"} or self.vram_gb:
                raise UpscaleError("SUPIR uses its configured CUDA device and does not support native VRAM budgets.")
            if type(self.steps) is not int or not 1 <= self.steps <= 100 or not math.isfinite(self.guidance) or self.guidance < 1:
                raise UpscaleError("SUPIR requires 1–100 steps and finite guidance of at least 1.")
        elif self.prompt.strip() or self.negative_prompt.strip() or self.steps != 1 or self.guidance != 1:
            raise UpscaleError("SeedVR2 uses one fixed sampling step; prompt and guidance controls apply only to SUPIR.")
        return self


# Image-only adaptation of the MIT-licensed upstream
# dgl-templates/seedvr2/seedvr2-3b-image-upscale.dgl at UPSTREAM_COMMIT.
# Keep the causal 1-frame latent geometry, task mask and one-step Euler flow.
# All paths/values are supplied through typed --dgl-arg variables, not source interpolation.
SEEDVR_DGL = '''# version: 0.0.0
var {
    dit_path = "model.safetensors"
    vae_path = "vae.safetensors"
    input_path = "input.png"
    output_path = "output.png"
    seed = 0
    factor = 2
}
fn main() {
    dit = load_dit(dit_path)
    vae = load_vae(vae_path)
    image = image::load(input_path, channels = 3)
    frames = tensor::unsqueeze(image, axis = 3)
    shape = tensor::shape(frames)
    width = shape[1] * factor
    height = shape[2] * factor
    aligned_width = math::ceil_div(width, 16) * 16
    aligned_height = math::ceil_div(height, 16) * 16
    planar = tensor::permute(tensor::cast(frames, "f32"), axes = [1, 2, 3, 0])
    pixels = tensor::div(planar, 255.0)
    scaled = tensor::clamp(tensor::interpolate(pixels, [width, height], mode = "bicubic"), min = 0, max = 1)
    padded = tensor::pad(scaled, [0, aligned_width - width, 0, aligned_height - height])
    input_pixels = tensor::reshape(padded, [aligned_width, aligned_height, 1, 3, 1])
    rng = make_rng("cpu", seed = seed)
    embedding = seedvr2::positive_embedding(dit)
    encoded = vae_encode(vae, input_pixels, rng = rng, posterior = "mode")
    condition_latent = vae_to_dit_latents(vae, encoded)
    encoded_shape = tensor::shape(condition_latent)
    mask = tensor::full([encoded_shape[0], encoded_shape[1], encoded_shape[2], 1, encoded_shape[4]], 1)
    condition = {crossattn = embedding, concat = tensor::concat([condition_latent, mask], axis = 3)}
    noise = tensor::randn_like(condition_latent, rng = rng)
    predict = predictor(dit, condition)
    latent = sample(noise, tensor::vector([1.0, 0.0]), predict = predict, method = "euler", rng = rng)
    decoded = vae_decode(vae, dit_to_vae_latents(vae, latent), dtype = "f32")
    cropped = tensor::crop(decoded, axes = [0, 1, 2], start = [0, 0, 0], size = [width, height, 1])
    rgb = tensor::reshape(cropped, [width, height, 1, 3])
    output = tensor::cast(tensor::mul(tensor::permute(rgb, axes = [3, 0, 1, 2]), 255.0), "u8")
    saved_path = image::save(output_path, output[:, :, :, 0])
    return {output_path = saved_path}
}
'''


def seedvr_command(exe, runtime, script, model, vae, source, output, options):
    return [str(exe), "-M", "dgl", "--script", str(script), "--autodl", "off",
            "--backend", runtime["device"], "--auto-fit", "on", "--max-vram", str(options.vram_gb),
            "--attn-type", "auto", "--log-level", "info",
            *[part for key, value in (("dit_path", model), ("vae_path", vae), ("input_path", source),
                                       ("output_path", output), ("seed", options.seed), ("factor", options.factor))
              for part in ("--dgl-arg", f"{key}={value}")]]


def _local_path(value, root, label, *, directory=False, suffix=None):
    if not isinstance(value, str) or not value.strip():
        raise UpscaleError(f"Configure a local {label} path in SUPIR; automatic external downloads are disabled.")
    path = (root / Path(value).expanduser()).resolve()
    if not (path.is_dir() if directory else path.is_file()) or (suffix and path.suffix.lower() not in ((suffix,) if isinstance(suffix, str) else suffix)):
        raise UpscaleError(f"Missing or incompatible local SUPIR {label}: {path}")
    return path


def supir_setup(options, cache, strict, status, cancel):
    """Trust only a separately installed, explicitly configured upstream runtime.

    Refuse strict mode: the upstream local weights have no publisher manifest in
    RasterMoves. Record hashes of the weights/configuration without claiming authenticity.
    """
    if strict:
        raise UpscaleError("SUPIR local runtime weights are not publisher-pinned by RasterMoves; strict checksums cannot be satisfied.")
    root = _local_path(os.environ.get("RASTERMOVES_SUPIR_ROOT"), Path.cwd(), "checkout", directory=True)
    # Do not resolve the final symlink of a POSIX venv Python executable:
    # executing the base interpreter would bypass pyvenv.cfg.
    python_value = os.environ.get("RASTERMOVES_SUPIR_PYTHON")
    if not python_value:
        raise UpscaleError("Set RASTERMOVES_SUPIR_PYTHON to the separate SUPIR environment interpreter.")
    python = Path(python_value).expanduser().absolute()
    if not python.is_file():
        raise UpscaleError(f"SUPIR Python executable not found: {python}")
    script = _local_path("test.py", root, "test script")
    raw = script.read_bytes()
    # Windows Git may have checked out CRLF. Compare the canonical Git blob.
    normalized = raw.replace(b"\r\n", b"\n")
    if hashlib.sha1(b"blob " + str(len(normalized)).encode() + b"\0" + normalized).hexdigest() != SUPIR_TEST_BLOB:
        raise UpscaleError(f"SUPIR test.py does not match the documented revision {SUPIR_REVISION}; use the pinned checkout.")
    config = _local_path("options/SUPIR_v0.yaml", root, "configuration")
    ckpt_config = _local_path("CKPT_PTH.py", root, "CLIP configuration")
    try:
        import yaml
        settings = yaml.safe_load(config.read_text(encoding="utf-8"))
        # Parse configuration assignments without executing the user's external Python.
        assignments = {}
        for node in ast.parse(ckpt_config.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                assignments[node.targets[0].id] = ast.literal_eval(node.value)
    except (ImportError, OSError, ValueError, SyntaxError) as exc:
        raise UpscaleError("Cannot read local SUPIR configuration. See docs/RESTORATION.md.") from exc
    if not isinstance(settings, dict):
        raise UpscaleError("Invalid SUPIR configuration mapping.")
    weights = [_local_path(settings.get("SDXL_CKPT"), root, "SDXL checkpoint", suffix=".safetensors"),
               _local_path(settings.get("SUPIR_CKPT_" + RESTORATION[options.model].sign), root,
                           "restoration checkpoint", suffix=(".safetensors", ".ckpt"))]
    if settings.get("SUPIR_CKPT") is not None:
        raise UpscaleError("Set SUPIR_CKPT to null and configure the separate Q/F checkpoint paths.")
    clip1 = _local_path(assignments.get("SDXL_CLIP1_PATH"), root, "CLIP-1 directory", directory=True)
    clip2 = _local_path(assignments.get("SDXL_CLIP2_CKPT_PTH"), root, "CLIP-2 checkpoint", suffix=(".bin", ".safetensors"))
    # The configured runtime is trusted. Legacy official state dictionaries
    # are read only in a PyTorch >=2.6 process with forced weights-only mode.
    # Require a local safetensors CLIP-1 export and its tokenizer.
    for filename in ("config.json", "vocab.json", "merges.txt", "model.safetensors"):
        weights.append(_local_path(filename, clip1, "CLIP-1 " + filename))
    for filename in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"):
        if (clip1 / filename).is_file():
            weights.append(clip1 / filename)
    weights.extend((clip2, config, ckpt_config, script))
    records, stamps = [], []
    for path in weights:
        cancel()
        before = _stamp(path)
        status(f"Hashing SUPIR local component · {path.name}")
        digest = sha256_file(path, progress=lambda *_: cancel())
        if _stamp(path) != before:
            raise UpscaleError(f"SUPIR component changed during verification: {path.name}")
        records.append({"filename": path.name, "sha256": digest, "size": before[0], "publisher_verified": False})
        stamps.append((path, before))
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"):
        env.pop(key, None)
    env.update(TORCH_FORCE_WEIGHTS_ONLY_LOAD="1", PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               HF_HOME=str(cache / "huggingface"), TORCH_HOME=str(cache / "torch"),
               PYTHONUNBUFFERED="1")
    return root, python, script, env, records, stamps


def supir_command(python, script, source_dir, output_dir, options):
    return [str(python), str(script), "--img_dir", str(source_dir), "--save_dir", str(output_dir),
            "--SUPIR_sign", RESTORATION[options.model].sign, "--upscale", str(options.factor),
            "--min_size", "1024", "--seed", str(options.seed), "--edm_steps", str(options.steps),
            "--s_cfg", str(options.guidance), "--num_samples", "1", "--a_prompt", options.prompt,
            "--n_prompt", options.negative_prompt, "--no_llava", "--loading_half_params",
            "--use_tile_vae", "--ae_dtype", "bf16", "--diff_dtype", "fp16"]


@bitmap_job("restoration")
def render_restoration(options, *, source=None, mask=None, cache_dir=None, offline=False,
                       strict_checksums=False, progress=None, cancelled=None):
    from .diffusion import _status, _cancel, _byte_progress, _hub_progress_class
    options.validate()
    if source is None or mask is not None:
        raise UpscaleError("Restoration needs one still image and no mask.")
    recipe = RESTORATION[options.model]
    status = lambda text, pct=None: _status(progress, text, pct)
    cancel = lambda: _cancel(cancelled)
    cancel()
    with Image.open(source) as im:
        if im.width * im.height > MAX_PIXELS or max(im.size) > 4096:
            raise UpscaleError("Restoration input exceeds the current whole-frame limit (4 MP / 4096 px).")
        color, alpha, icc = _prepare(im)
    target = tuple(n * options.factor for n in color.size)
    internal = tuple(math.ceil(n / 16) * 16 for n in target)
    if recipe.backend == "supir":
        # The upstream runner expands small inputs to at least 1024, then resizes back.
        ratio = max(1, 1024 / min(target))
        internal = tuple(math.ceil(n * ratio / 64) * 64 for n in target)
    if min(internal) < 16 or max(internal) > 4096 or math.prod(internal) > MAX_PIXELS:
        raise UpscaleError("Restoration working size exceeds 4 MP / 4096 px. Reduce scale or resize the input; this route does not tile the diffusion model.")
    dl = Downloader(cache_dir, offline=offline)
    cache = dl.root.resolve()
    with TemporaryDirectory(prefix="restore-run-", dir=cache) as dirname:
        work = Path(dirname).resolve()
        source_dir, output_dir = work / "input", work / "output"
        source_dir.mkdir(); output_dir.mkdir()
        input_path = source_dir / "source.png"
        color.save(input_path)
        # Preflight the actual private workspace before launching costly inference.
        probe = work / ".probe"
        probe.write_bytes(b"restore")
        if probe.read_bytes() != b"restore":
            raise UpscaleError("Restoration workspace readback failed.")
        os.replace(probe, work / ".probe-renamed")
        (work / ".probe-renamed").unlink()
        if recipe.backend == "sd.cpp":
            exe = find_executable(cache)
            if exe is None:
                raise UpscaleError("Install a DGL-capable stable-diffusion.cpp build; see docs/NATIVE_DIFFUSION.md.")
            runtime = inspect_runtime(exe, options.device)
            if not all(x in runtime["help"] for x in ("--script", "--dgl-arg", "--autodl")):
                raise UpscaleError("Installed sd-cli lacks the required DGL workflow options.")
            output = output_dir / "restored.png"
            script = work / "seedvr2.dgl"
            script.write_text(SEEDVR_DGL, encoding="utf-8")
            paths, records, stamps = [], [], []
            for asset in recipe.assets:
                path, record, stamp = acquire_asset(asset, cache, offline=dl.offline, strict=strict_checksums,
                    status=status, byte_progress=lambda label, **kw: _byte_progress(progress, label, **kw),
                    tqdm_class=_hub_progress_class, cancel=cancel)
                paths.append(path.resolve()); records.append(record); stamps.append((path, stamp))
            command = seedvr_command(exe, runtime, script, *paths, input_path, output, options)
            status(f"Validating SeedVR2 DGL · {runtime['device']}")
            run_process([*command, "--check"], cwd=work, status=status, cancel=cancel)
            status(f"Restoring with {recipe.label} · {runtime['device']}")
            steps = run_process(command, cwd=work, status=status, cancel=cancel)
            version, device, precision = runtime["version"], runtime["device"], "INT8 transformer / FP16 VAE"
        else:
            root, python, script, env, records, stamps = supir_setup(options, cache, strict_checksums, status, cancel)
            status("Checking external SUPIR CUDA / restricted checkpoint runtime")
            run_process([str(python), "-c", "import torch; "
                "assert tuple(map(int, torch.__version__.split('+')[0].split('.')[:2])) >= (2, 6), 'SUPIR requires PyTorch >=2.6 for restricted checkpoint loading'; "
                "assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'SUPIR requires CUDA with BF16 support'; "
                "print(torch.__version__, torch.cuda.get_device_name(0))"],
                cwd=root, status=status, cancel=cancel, env=env, engine_label="SUPIR preflight")
            output = output_dir / "source_0.png"
            status(f"Restoring with {recipe.label} · external CUDA runtime (no LLaVA)")
            steps = run_process(supir_command(python, script, source_dir, output_dir, options),
                                cwd=root, status=status, cancel=cancel, env=env, engine_label="SUPIR")
            version, device, precision = SUPIR_REVISION, "CUDA (external runtime)", "FP16 diffusion / BF16 VAE"
        cancel()
        if not output.is_file() or output.is_symlink():
            raise UpscaleError("Restoration executable did not produce the expected PNG.")
        for path, stamp in stamps:
            if _stamp(path) != stamp:
                raise UpscaleError(f"Restoration component changed during processing: {path.name}")
        with Image.open(output) as result:
            if result.size != target or getattr(result, "n_frames", 1) != 1:
                raise UpscaleError(f"Unexpected restoration dimensions {result.size}; expected {target}.")
            image = result.convert("RGB")
            publish_bitmap(image, "inference", phase="restoration", model_id=options.model)
        if alpha is not None:
            image.putalpha(alpha.resize(target, Image.Resampling.LANCZOS))
        if icc:
            image.info["icc_profile"] = icc
        cancel()
    publish_bitmap(image, "final", phase="restoration", model_id=options.model)
    return image, {"software": "RasterMoves", "software_version": __version__, "options": asdict(options),
                   "backend": recipe.backend, "runtime_versions": {recipe.backend: version}, "device": device,
                   "precision": precision, "pipeline": "seedvr2-image-dgl" if recipe.backend == "sd.cpp" else "SUPIR-test.py",
                   "contract_revision": UPSTREAM_COMMIT if recipe.backend == "sd.cpp" else SUPIR_REVISION,
                   "component": {"files": records}, "input_size": list(color.size), "output_size": list(target),
                   "working_size": list(internal), "executed_denoising_steps": steps,
                   "source_alpha_resized": alpha is not None}


def run_restoration(options, output, **kwargs):
    from .diffusion import _run_image_workflow
    return _run_image_workflow(render_restoration, options, output, **kwargs)


def add_arguments(commands):
    p = commands.add_parser("restore", help="Whole-frame generative restoration with SeedVR2 or local SUPIR.")
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", required=True, type=Path)
    p.add_argument("-m", "--model", choices=tuple(RESTORATION), default="seedvr2-3b-int8")
    p.add_argument("--factor", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--vram-gb", type=float, default=0)
    p.add_argument("--prompt", help="SUPIR only.")
    p.add_argument("--negative-prompt", default="", help="SUPIR only.")
    p.add_argument("--steps", type=int, help="SUPIR default 50; SeedVR2 uses one step.")
    p.add_argument("--guidance", type=float, help="SUPIR only, default 4.")
    p.add_argument("--accept-supir-terms", action="store_true")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--strict-checksums", action="store_true")
    p.add_argument("--overwrite", action="store_true")


def run_command(args):
    import sys
    options = RestorationOptions(**{key: getattr(args, key) for key in RestorationOptions.__dataclass_fields__})
    def progress(percent, message):
        print((f"[{percent:5.1f}%] " if percent is not None else "") + message, file=sys.stderr, flush=True)
    print(run_restoration(options, args.output, source=args.input, cache_dir=args.cache_dir,
                          offline=args.offline, strict_checksums=args.strict_checksums,
                          overwrite=args.overwrite, progress=progress))
    return 0
