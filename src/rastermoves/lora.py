"""Local, standard SD1.5/SDXL LoRA discovery and weighted adapter loading."""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path

from .errors import UpscaleError
from .paths import cache_dir as resolve_cache


@dataclass(frozen=True)
class LoraSelection:
    name: str
    weight: float = 1.0

    def validate(self):
        if not isinstance(self.name, str) or not self.name:
            raise UpscaleError("Choose a local LoRA filename.")
        if isinstance(self.weight, bool) or not isinstance(self.weight, (int, float)) or not math.isfinite(self.weight):
            raise UpscaleError(f"LoRA weight must be a finite number: {self.name}")
        return self


@dataclass(frozen=True)
class LocalLora:
    name: str
    path: Path
    family: str
    input_channels: int | None
    components: tuple[str, ...]

    def supports(self, family, mode):
        return self.family == family and self.input_channels in (None, 9 if mode == "repaint" else 4)


def lora_dir(cache_dir=None):
    root = resolve_cache(cache_dir) / "lora"
    if root.is_symlink():
        raise UpscaleError("The LoRA directory must not be a symlink.")
    root.mkdir(parents=True, exist_ok=True)
    return root


# Support ordinary Kohya and Diffusers/PEFT A/B pairs. No arbitrary Python,
# pickle, LyCORIS, DoRA or architecture conversion is performed here.
_PAIRS = ((".lora_down.weight", ".lora_up.weight"),
          (".lora_A.weight", ".lora_B.weight"),
          (".lora.down.weight", ".lora.up.weight"),
          (".lora_linear_layer.down.weight", ".lora_linear_layer.up.weight"))


def _component(stem):
    if stem.startswith(("lora_unet_", "unet.")):
        return "unet"
    if stem.startswith(("lora_te2_", "text_encoder_2.")):
        return "text_encoder_2"
    if stem.startswith(("lora_te_", "lora_te1_", "text_encoder.")):
        return "text_encoder"
    raise UpscaleError("Unsupported LoRA target; expected UNet or CLIP text encoder.")


def _metadata_family(metadata):
    evidence = set()
    for key in ("modelspec.architecture", "ss_base_model_version"):
        value = metadata.get(key, "").lower()
        if value.startswith(("stable-diffusion-xl-v1", "sdxl_base_v1", "sdxl_v1", "sdxl-base")):
            evidence.add("sdxl")
        elif value.startswith(("stable-diffusion-v1", "sd_v1", "sd1.5", "sd15")):
            evidence.add("sd15")
        elif any(x in value for x in ("flux", "sdxl_refiner", "xl-refiner", "stable-diffusion-v2", "stable-diffusion-v3", "sd_v2", "sd_v3", "pony-v7")):
            raise UpscaleError("Adapter metadata declares an unsupported model family.")
    if metadata.get("ss_v2", "").lower() == "true":
        raise UpscaleError("Stable Diffusion 2 adapters are unsupported.")
    return evidence


def inspect_lora(path, name=None):
    """Inspect tensor names/shapes and metadata only, never materialize weights."""
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.suffix != ".safetensors":
        raise UpscaleError("Select a regular .safetensors LoRA file, not a symlink.")
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise UpscaleError("Install rastermoves[refine] to inspect local LoRAs.") from exc
    try:
        with safe_open(str(path), framework="np") as reader:
            keys = set(reader.keys())
            evidence = _metadata_family(reader.metadata() or {})
            consumed, components, channels = set(), set(), set()
            count = 0
            for key in sorted(keys):
                for down, up in _PAIRS:
                    if key.endswith(down):
                        break
                else:
                    continue
                stem = key[:-len(down)]
                partner = stem + up
                if partner not in keys:
                    raise UpscaleError("Incomplete LoRA down/up tensor pair.")
                component = _component(stem)
                a = reader.get_slice(key).get_shape()
                b = reader.get_slice(partner).get_shape()
                if len(a) not in (2, 4) or len(b) != len(a) or a[0] < 1 or a[0] != b[1]:
                    raise UpscaleError("Invalid or unsupported LoRA tensor rank/shape.")
                if component == "unet":
                    # Cross-attention keys/values expose the actual conditioning dimension.
                    normalized = stem.replace(".", "_")
                    if "attn2_to_k" in normalized or "attn2_to_v" in normalized:
                        family = {768: "sd15", 2048: "sdxl"}.get(a[1])
                        if family is None:
                            raise UpscaleError("Unsupported UNet cross-attention dimension.")
                        evidence.add(family)
                    if normalized.endswith("_conv_in"):
                        if a[1] not in (4, 9):
                            raise UpscaleError("Unsupported input convolution channels.")
                        channels.add(a[1])
                elif component == "text_encoder_2":
                    evidence.add("sdxl")
                components.add(component)
                consumed.update((key, partner))
                if stem + ".alpha" in keys:
                    consumed.add(stem + ".alpha")
                count += 1
            if not count or consumed != keys:
                raise UpscaleError("Not a supported standard LoRA (unexpected or unpaired tensors).")
            if len(evidence) != 1 or len(channels) > 1:
                raise UpscaleError("Unknown or conflicting SD1.5/SDXL architecture; need cross-attention shapes or recognized base-model metadata.")
    except UpscaleError:
        raise
    except Exception as exc:
        raise UpscaleError(f"Cannot read LoRA header: {path.name} ({type(exc).__name__}).") from exc
    return LocalLora(name or path.name, path, evidence.pop(), next(iter(channels), None), tuple(sorted(components)))


def resolve_lora(name, cache_dir=None, *, family, mode):
    root = lora_dir(cache_dir)
    relative = Path(name)
    if (relative.is_absolute() or relative.drive or not relative.parts or ".." in relative.parts
            or relative.suffix != ".safetensors" or "\\" in str(name) or ":" in str(name)):
        raise UpscaleError("Use a relative .safetensors filename inside models/lora (use / for subfolders).")
    path = root
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise UpscaleError("Symlinks are not supported in the LoRA folder.")
    info = inspect_lora(path, relative.as_posix())
    if not info.supports(family, mode):
        raise UpscaleError(f"LoRA {info.name} is incompatible with {family} / {mode}.")
    return info


def discover_loras(cache_dir=None, *, family, mode):
    root = lora_dir(cache_dir)
    found, skipped = [], []
    for folder, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not (Path(folder) / d).is_symlink())
        for filename in sorted(files):
            path = Path(folder) / filename
            if path.is_symlink() or path.suffix != ".safetensors":
                continue
            name = path.relative_to(root).as_posix()
            try:
                info = inspect_lora(path, name)
                if info.supports(family, mode):
                    found.append(info)
                else:
                    skipped.append((name, f"{info.family} or incompatible input channels"))
            except UpscaleError as exc:
                skipped.append((name, str(exc)))
    return sorted(found, key=lambda item: item.name.casefold()), skipped


def validate_selections(selections):
    names = set()
    for item in selections:
        if not isinstance(item, LoraSelection):
            raise UpscaleError("LoRAs must be LoraSelection records.")
        item.validate()
        if item.name in names:
            raise UpscaleError(f"Duplicate LoRA: {item.name}")
        names.add(item.name)


def prepare_loras(options, cache_dir, *, strict_checksums=False):
    """Fail before base downloads for incompatible selections or missing PEFT."""
    if not options.loras:
        return []
    validate_selections(options.loras)
    if strict_checksums:
        raise UpscaleError("Local LoRAs have no pinned publisher checksum. Disable strict checksums for trusted local files.")
    items = [(selection, resolve_lora(selection.name, cache_dir, family=options.model, mode=options.mode))
             for selection in options.loras]
    if len({info.path.resolve() for _, info in items}) != len(items):
        raise UpscaleError("The same LoRA file was selected more than once.")
    try:
        import peft  # noqa: F401 - required by Diffusers adapter loading
    except Exception as exc:
        raise UpscaleError("LoRA support requires a working PEFT runtime; reinstall rastermoves[refine].") from exc
    return items


def load_loras(pipe, items, *, status, hash_file, cancel):
    """Load into the fresh pipeline before device placement/offload; do not fuse."""
    if not items:
        return []
    records, names, weights = [], [], []
    for i, (selection, info) in enumerate(items, 1):
        cancel()
        # Check the selected path and detect changes while hashing/loading.
        before = info.path.stat()
        if info.path.is_symlink():
            raise UpscaleError(f"LoRA became a symlink: {info.name}")
        label = f"LoRA {i}/{len(items)} · {info.name}"
        status(f"Hashing {label}")
        digest = hash_file(info.path, label)
        cancel()
        adapter = f"rastermoves_lora_{i}"
        status(f"Loading {label} · weight {selection.weight:g}")
        try:
            pipe.load_lora_weights(str(info.path), adapter_name=adapter,
                                   local_files_only=True, use_safetensors=True)
            loaded = pipe.get_list_adapters()
            if any(adapter not in loaded.get(component, ()) for component in info.components):
                raise UpscaleError("Adapter was not loaded into every declared model component.")
        except Exception as exc:
            raise UpscaleError(f"Cannot load LoRA {info.name}: {exc}") from exc
        after = info.path.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise UpscaleError(f"LoRA changed while loading: {info.name}")
        records.append({"name": info.name, "family": info.family, "weight": selection.weight,
                        "sha256": digest, "size": before.st_size, "adapter_name": adapter,
                        "components": list(info.components), "publisher_verified": False})
        names.append(adapter)
        weights.append(selection.weight)
        cancel()
    status(f"Activating {len(names)} weighted LoRA adapter(s)")
    pipe.set_adapters(names, adapter_weights=weights)
    return records
