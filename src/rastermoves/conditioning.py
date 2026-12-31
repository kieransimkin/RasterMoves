"""Pinned structural and reference-image conditioning for SD1.5 and SDXL.

The catalogue contains ordinary Diffusers ControlNetModel checkpoints, not
ControlNet Union or FaceID architectures. All model code comes from the installed
runtime. Configuration is checked before weights, and every file in a component
uses the same immutable publisher revision. Importing this module fetches nothing.
"""
from __future__ import annotations

import inspect
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

from PIL import Image

from .downloads import Downloader
from .errors import DownloadCancelled, UpscaleError
from .refinement.diffusers_backend import _verify_hub_file, restricted_state_dict
from .refinement.specs import Component


@dataclass(frozen=True)
class ControlNetSpec:
    id: str
    name: str
    family: str
    repo_id: str
    revision: str
    license: str
    condition: str
    format: str = "safetensors"
    fp16_variant: bool = True

    @property
    def homepage(self):
        return f"https://huggingface.co/{self.repo_id}"

    def to_dict(self):
        return {**asdict(self), "homepage": self.homepage}


def _sd15(kind, suffix, revision, *, condition=None, format="safetensors"):
    return ControlNetSpec(f"sd15-{kind}", f"SD1.5 {kind.replace('-', ' ').title()}", "sd15",
                          f"lllyasviel/{suffix}", revision, "CreativeML-OpenRAIL-M", condition or kind,
                          format, format == "safetensors")


def _sdxl(kind, revision):
    return ControlNetSpec(f"sdxl-{kind}", f"SDXL {kind.title()}", "sdxl",
                          f"xinsir/controlnet-{kind}-sdxl-1.0", revision, "Apache-2.0", kind,
                          fp16_variant=False)


# Publisher revisions and small configuration files verified 2026-12-19.
# The SD1.5 Tile publisher supplies a tensor-only .bin; its existing restricted
# loader and publisher checksum are retained rather than permitting pickle code.
CONTROLNETS = {spec.id: spec for spec in (
    _sd15("canny", "control_v11p_sd15_canny", "115a470d547982438f70198e353a921996e2e819"),
    _sd15("depth", "control_v11f1p_sd15_depth", "539f99181d33db39cf1af2e517cd8056785f0a87"),
    _sd15("openpose", "control_v11p_sd15_openpose", "9ae9f970358db89e211b87c915f9535c6686d5ba"),
    _sd15("lineart", "control_v11p_sd15_lineart", "8a158f547e031c5b8fbca19ead09a74767ff4db0"),
    _sd15("softedge", "control_v11p_sd15_softedge", "b5bcad0c48e9b12f091968cf5eadbb89402d6bc9"),
    _sd15("normal", "control_v11p_sd15_normalbae", "cb7296e6587a219068e9d65864e38729cd862aa8"),
    _sd15("scribble", "control_v11p_sd15_scribble", "3564ec7b87dd706d5fc760d21c9e90bb160d1e9f"),
    _sd15("segmentation", "control_v11p_sd15_seg", "210682041b41097834006a910b8773f423343900"),
    _sd15("mlsd", "control_v11p_sd15_mlsd", "f6d481b1e7346b5067de10288329e64cb4d39537"),
    _sd15("tile", "control_v11f1e_sd15_tile", "3f877705c37010b7221c3d10743307d6b5b6efac",
          format="restricted-bin"),
    _sd15("lineart-anime", "control_v11p_sd15s2_lineart_anime", "9c03a1c4f055643faa78f5b6869189642b5b8f66"),
    _sdxl("canny", "1271357eda52d54b857c650cacb5b51144643ccb"),
    _sdxl("depth", "961552fa2913e3aa82cdfb32cb51bf182d95207c"),
    _sdxl("openpose", "23f966cd5cfdd3f7729c903e243d87152162d2b7"),
    _sdxl("scribble", "0bed4973b80c2329f76e0abf4196c51dfbf9108c"),
    _sdxl("tile", "1ae8d9529efe58f7362a987363ff86a7904dc84f"),
)}


@dataclass(frozen=True)
class ReferenceAdapterSpec:
    id: str
    name: str
    family: str
    subfolder: str
    weight_name: str
    repo_id: str = "h94/IP-Adapter"
    revision: str = "018e402774aeeddd60609b4ecdb7e298259dc729"
    license: str = "Apache-2.0"
    # All selected adapters use ViT-H. sdxl_models/image_encoder is the
    # incompatible bigG encoder and must not be selected by subfolder guessing.
    image_encoder_folder: str = "models/image_encoder"

    @property
    def role(self):
        return "ip_adapter"

    @property
    def homepage(self):
        return f"https://huggingface.co/{self.repo_id}"

    def to_dict(self):
        return {**asdict(self), "homepage": self.homepage, "role": self.role, "format": "safetensors"}


REFERENCE_ADAPTERS = {spec.id: spec for spec in (
    ReferenceAdapterSpec("sd15-plus-face", "SD1.5 IP-Adapter Plus Face", "sd15", "models",
                         "ip-adapter-plus-face_sd15.safetensors"),
    ReferenceAdapterSpec("sdxl-plus-face", "SDXL IP-Adapter Plus Face", "sdxl", "sdxl_models",
                         "ip-adapter-plus-face_sdxl_vit-h.safetensors"),
    ReferenceAdapterSpec("sd15-plus", "SD1.5 IP-Adapter Plus", "sd15", "models",
                         "ip-adapter-plus_sd15.safetensors"),
    ReferenceAdapterSpec("sdxl-plus", "SDXL IP-Adapter Plus", "sdxl", "sdxl_models",
                         "ip-adapter-plus_sdxl_vit-h.safetensors"),
)}


def _number(value, low, high):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and low <= value <= high)


@dataclass(frozen=True)
class ControlNetSelection:
    model: str
    scale: float = 1.0
    start: float = 0.0
    end: float = 1.0
    preprocessor: str = "none"
    canny_low: int = 100
    canny_high: int = 200

    def validate(self, family: str | None = None):
        if not isinstance(self.model, str) or self.model not in CONTROLNETS:
            raise UpscaleError("Choose a listed ControlNet model (see conditioning catalogue).")
        spec = CONTROLNETS[self.model]
        if family is not None and spec.family != family:
            raise UpscaleError(f"ControlNet {self.model} requires {spec.family}; selected base is {family}.")
        if not _number(self.scale, 0, 2):
            raise UpscaleError("ControlNet scale must be a finite number from 0 to 2.")
        if not _number(self.start, 0, 1) or not _number(self.end, 0, 1) or self.start >= self.end:
            raise UpscaleError("ControlNet timing requires 0 <= start < end <= 1.")
        if self.preprocessor not in {"none", "canny"}:
            raise UpscaleError("ControlNet preprocessing must be none (prepared map) or canny.")
        if (type(self.canny_low) is not int or type(self.canny_high) is not int
                or not 0 <= self.canny_low < self.canny_high <= 255):
            raise UpscaleError("Canny thresholds require integers 0 <= low < high <= 255.")
        if (self.preprocessor == "canny" and spec.condition != "canny"
                and self.model != "sdxl-scribble"):
            raise UpscaleError("Canny preprocessing requires a Canny model or SDXL Scribble (anyline).")
        return self

    def to_dict(self):
        return asdict(self)


def validate_conditioning_options(options):
    """Reject unsupported combinations before loading any model or private input."""
    selections = getattr(options, "controlnets", ())
    adapter = getattr(options, "reference_adapter", None)
    if not isinstance(selections, (tuple, list)) or any(
            not isinstance(selection, ControlNetSelection) for selection in selections):
        raise UpscaleError("ControlNets must be an ordered sequence of ControlNetSelection values.")
    reference_scale = getattr(options, "reference_scale", 0.6)
    if not _number(reference_scale, 0, 2):
        raise UpscaleError("Reference scale must be a finite number from 0 to 2.")
    if adapter is None and reference_scale != 0.6:
        raise UpscaleError("Reference scale requires a reference adapter; native Klein references have no scale control.")
    if not selections and adapter is None:
        return options
    if getattr(options, "model", None) not in {"sd15", "sdxl"}:
        raise UpscaleError("ControlNet and IP-Adapter currently require an SD1.5 or SDXL base model.")
    if (getattr(options, "backend", "auto") == "sd.cpp"
            or getattr(options, "device", "auto").startswith(("vulkan", "metal"))):
        raise UpscaleError("ControlNet and IP-Adapter require Diffusers; use auto or diffusers and a supported device.")
    for selection in selections:
        selection.validate(options.model)
    if adapter is not None:
        if not isinstance(adapter, str) or adapter not in REFERENCE_ADAPTERS:
            raise UpscaleError("Choose a listed reference adapter.")
        if REFERENCE_ADAPTERS[adapter].family != options.model:
            raise UpscaleError(f"Reference adapter {adapter} does not match the {options.model} base model.")
    return options


def preprocess_control(image: Image.Image, selection: ControlNetSelection) -> Image.Image:
    """Keep prepared RGB control maps intact; Canny is an explicit optional step."""
    selection.validate()
    if not isinstance(image, Image.Image):
        raise UpscaleError("A ControlNet input must be a decoded Pillow image.")
    rgb = image.convert("RGB")
    if selection.preprocessor == "none":
        return rgb
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise UpscaleError("Canny preprocessing requires opencv-python-headless. Install rastermoves[controlnet] "
                           "or supply a prepared map with preprocessor=none.") from exc
    gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, selection.canny_low, selection.canny_high)
    return Image.fromarray(edges).convert("RGB")


def _cancel(cancelled):
    if cancelled is not None and cancelled():
        raise DownloadCancelled("Conditioning preparation cancelled.")


def _status(progress, message, percent=None):
    if progress is not None:
        progress(percent, message)


def _config(path):
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UpscaleError(f"Cannot read conditioning configuration {path.name}.") from exc
    if not isinstance(result, dict) or "auto_map" in result:
        raise UpscaleError("Conditioning requires an ordinary configuration without custom code.")
    return result


def _validate_control_config(path, family):
    config = _config(path)
    dimension = 768 if family == "sd15" else 2048
    if (config.get("_class_name") != "ControlNetModel" or config.get("in_channels") != 4
            or config.get("cross_attention_dim") != dimension
            or config.get("conditioning_channels", 3) != 3):
        raise UpscaleError(f"ControlNet configuration does not match the selected {family} architecture.")


def _validate_encoder_config(path):
    config = _config(path)
    if (config.get("architectures") != ["CLIPVisionModelWithProjection"]
            or config.get("model_type") != "clip_vision_model"
            or config.get("hidden_size") != 1280 or config.get("projection_dim") != 1024
            or config.get("image_size") != 224 or config.get("num_channels", 3) != 3):
        raise UpscaleError("Reference adapter requires its pinned CLIP ViT-H image encoder.")


def _download_component(component, names, *, cache_dir, offline, strict_checksums, progress, cancelled,
                        validate_config):
    """Use the existing verified Hub cache and progress protocol, config first."""
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    # Lazy to avoid coupling catalogue import/CLI discovery to diffusion loading.
    from .diffusion import _byte_progress, _hub_progress_class

    dl = Downloader(cache_dir, offline=offline)
    root = None
    records = []
    cache = str(dl.root / "diffusion-hub")
    supports_bytes = "tqdm_class" in inspect.signature(hf_hub_download).parameters
    for index, name in enumerate(names):
        _cancel(cancelled)
        context = f"{component.role} · {index + 1}/{len(names)} · {name}"
        _status(progress, f"Checking conditioning file · {context}")
        kwargs = {"revision": component.revision, "cache_dir": cache}
        cached = try_to_load_from_cache(component.repo_id, name, **kwargs)
        if isinstance(cached, (str, Path)) and Path(cached).is_file():
            path = Path(cached)
        else:
            kwargs["local_files_only"] = dl.offline
            report_download = _byte_progress(progress, f"Downloading · {context}", rate=True)

            def download_progress(done, total, report=report_download):
                _cancel(cancelled)
                report(done, total)

            if not dl.offline and supports_bytes:
                kwargs["tqdm_class"] = _hub_progress_class(download_progress)
            try:
                path = Path(hf_hub_download(component.repo_id, name, **kwargs))
            except DownloadCancelled:
                raise
            except Exception as exc:
                _cancel(cancelled)
                raise UpscaleError(f"Cannot obtain conditioning file {component.repo_id}/{name}. "
                                   "Check model access, disk space and the exact offline cache.") from exc
        _cancel(cancelled)
        found = path.parents[len(PurePosixPath(name).parts) - 1]
        if root is not None and root != found:
            raise UpscaleError("Conditioning files resolved to different snapshots.")
        root = found
        before = path.stat()
        report_hash = _byte_progress(progress, f"Verifying conditioning · {context}")

        def hash_progress(done, total, report=report_hash):
            _cancel(cancelled)
            report(done, total)

        record = _verify_hub_file(path, component, name, progress=hash_progress)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (
                after.st_size, after.st_mtime_ns, after.st_ino):
            raise UpscaleError(f"Conditioning file changed while hashing: {name}.")
        if strict_checksums and not record["content_address_verified"]:
            raise UpscaleError(f"No verifiable content address for conditioning file {name}.")
        _cancel(cancelled)
        if index == 0:
            validate_config(path)
        records.append(record)
        _status(progress, f"Verified conditioning file · {context}", 100.0 * (index + 1) / len(names))
    return root, {**component.to_dict(), "files": records}


def load_controlnets(options, *, cache_dir=None, offline=False, strict_checksums=False, progress=None,
                     cancelled=None, torch, diffusers, dtype):
    """Return one model or an ordered list, with matching per-input provenance."""
    validate_conditioning_options(options)
    loaded, inventory, shared = [], [], {}
    for selection in getattr(options, "controlnets", ()):
        _cancel(cancelled)
        spec = CONTROLNETS[selection.model]
        variant = "fp16" if spec.fp16_variant and dtype == torch.float16 else None
        key = spec.id, variant
        if key not in shared:
            component = Component("controlnet", spec.repo_id, spec.revision, spec.license, spec.format)
            extension = "bin" if spec.format == "restricted-bin" else "safetensors"
            filename = "diffusion_pytorch_model" + (f".{variant}" if variant else "") + f".{extension}"
            root, record = _download_component(
                component, ["config.json", filename], cache_dir=cache_dir, offline=offline,
                strict_checksums=strict_checksums, progress=progress, cancelled=cancelled,
                validate_config=lambda path, family=spec.family: _validate_control_config(path, family))
            _cancel(cancelled)
            _status(progress, f"Loading {spec.name}")
            if spec.format == "restricted-bin":
                model = diffusers.ControlNetModel.from_config(_config(root / "config.json"))
                model.load_state_dict(restricted_state_dict(root / filename, torch), strict=True)
                model = model.to(dtype=dtype).eval()
            else:
                kwargs = {"torch_dtype": dtype, "local_files_only": True, "safety_checker": None, "use_safetensors": True}
                if variant:
                    kwargs["variant"] = variant
                model = diffusers.ControlNetModel.from_pretrained(str(root), **kwargs)
            _cancel(cancelled)
            shared[key] = model, {**record, "id": spec.id, "family": spec.family,
                                  "condition": spec.condition, "variant": variant}
        model, record = shared[key]
        loaded.append(model)
        inventory.append({**record, "selection": selection.to_dict()})
    return (loaded[0] if len(loaded) == 1 else loaded or None), inventory


def load_reference_adapter(pipe, options, *, cache_dir=None, offline=False, strict_checksums=False,
                           progress=None, cancelled=None, torch=None, diffusers=None, dtype):
    """Attach the pinned ViT-H encoder and IP-Adapter before device/offload setup."""
    validate_conditioning_options(options)
    adapter_id = getattr(options, "reference_adapter", None)
    if adapter_id is None:
        return None
    _cancel(cancelled)
    spec = REFERENCE_ADAPTERS[adapter_id]
    encoder = spec.image_encoder_folder
    names = [f"{encoder}/config.json", f"{encoder}/model.safetensors",
             f"{spec.subfolder}/{spec.weight_name}"]
    root, record = _download_component(
        spec, names, cache_dir=cache_dir, offline=offline, strict_checksums=strict_checksums,
        progress=progress, cancelled=cancelled, validate_config=_validate_encoder_config)
    _cancel(cancelled)
    from transformers import CLIPVisionModelWithProjection
    _status(progress, f"Loading reference encoder · {spec.name}")
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        str(root / encoder), torch_dtype=dtype, use_safetensors=True, local_files_only=True)
    _cancel(cancelled)
    pipe.register_modules(image_encoder=image_encoder)
    # An explicitly registered encoder prevents Diffusers from guessing the
    # incompatible SDXL bigG folder. Safetensors filename disables pickle paths.
    pipe.load_ip_adapter(str(root), subfolder=spec.subfolder, weight_name=spec.weight_name,
                         image_encoder_folder=None, local_files_only=True)
    pipe.set_ip_adapter_scale(float(options.reference_scale))
    _cancel(cancelled)
    return {**record, "id": spec.id, "family": spec.family,
            "image_encoder_folder": encoder, "scale": float(options.reference_scale)}
