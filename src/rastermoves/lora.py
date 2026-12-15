"""Local, standard SD1.5/SDXL LoRA discovery, trigger discovery and weighted adapter loading."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import shutil
import stat
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .errors import UpscaleError
from .paths import cache_dir as resolve_cache
from .temporary import allocate_file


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
    trigger_words: tuple[str, ...] = ()
    trigger_source: str = ""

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
_TRIGGER_KEYS = ("rastermoves.trigger_words", "ss_activation_tags", "modelspec.trigger_phrase", "ss_trained_words")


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


def _unique_words(words):
    result = []
    seen = set()
    for raw in words:
        word = str(raw).strip().strip("\"'")
        if not word:
            continue
        key = word.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(word)
    return tuple(result)


def _split_words(value):
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        return _unique_words(value)
    text = str(value).strip()
    if not text:
        return ()
    if text.startswith("["):
        try:
            data = json.loads(text)
        except Exception:
            pass
        else:
            if isinstance(data, list):
                return _unique_words(data)
    words = []
    for piece in text.replace("\n", ",").split(","):
        piece = piece.strip()
        if piece:
            words.append(piece)
    return _unique_words(words)


def _inferred_words(metadata):
    raw = metadata.get("ss_tag_frequency")
    if not raw:
        return ()
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return ()
    totals = {}

    def add_map(data):
        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, dict):
                    add_map(value)
                else:
                    try:
                        number = int(value)
                    except Exception:
                        continue
                    word = str(key).strip()
                    if word:
                        totals[word] = totals.get(word, 0) + number

    add_map(parsed)
    ignore = {"1girl", "1boy", "solo", "masterpiece", "best quality", "high quality", "rating_safe"}
    ranked = [word for word, _count in sorted(totals.items(), key=lambda item: (-item[1], item[0].casefold()))
              if word.casefold() not in ignore and len(word.strip()) > 1]
    return _unique_words(ranked[:8])


def _extract_trigger_words(metadata):
    for key in _TRIGGER_KEYS:
        words = _split_words(metadata.get(key))
        if words:
            return words, "embedded"
    words = _inferred_words(metadata)
    if words:
        return words, "inferred"
    return (), ""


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
            metadata = reader.metadata() or {}
            keys = set(reader.keys())
            trigger_words, trigger_source = _extract_trigger_words(metadata)
            if metadata.get("rastermoves.format") == "rastermoves-sdxl-lightning-lora-v1":
                from .lightning import inspect_header
                family, _targets = inspect_header(reader, metadata)
                return LocalLora(name or path.name, path, family, 4, ("unet",), trigger_words, trigger_source)
            if metadata.get("rastermoves.format") == "rastermoves-special-lora-v1":
                from .special_training import inspect_special_header
                family, _targets = inspect_special_header(reader, metadata)
                return LocalLora(name or path.name, path, family, None, ("transformer",), trigger_words, trigger_source)
            if metadata.get("rastermoves.format") == "rastermoves-video-lora-v1":
                from .video_training import inspect_video_header, component_name
                family, _targets = inspect_video_header(reader, metadata)
                return LocalLora(name or path.name, path, family, None, (component_name(family),), trigger_words, trigger_source)
            if metadata.get("rastermoves.format") == "rastermoves-flux-lora-v1":
                from .flux_training import inspect_flux_header
                family, _targets = inspect_flux_header(reader, metadata)
                return LocalLora(name or path.name, path, family, None, ("transformer",), trigger_words, trigger_source)
            evidence = _metadata_family(metadata)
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
    return LocalLora(name or path.name, path, evidence.pop(), next(iter(channels), None), tuple(sorted(components)), trigger_words, trigger_source)


def resolve_lora(name, cache_dir=None, *, family, mode):
    from .training import TRAINING_PREFIX, resolve_trained_adapter
    if name.startswith(TRAINING_PREFIX):
        path = resolve_trained_adapter(name, cache_dir, family=family, mode=mode)
        info = inspect_lora(path, name)
        if not info.supports(family, mode):
            raise UpscaleError(f"Training adapter is incompatible with {family} / {mode}.")
        return info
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


def _sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _lookup_civitai_trained_words(path, timeout=20):
    digest = _sha256(path)
    url = f"https://civitai.com/api/v1/model-versions/by-hash/{digest.upper()}"
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "RasterMoves/trigger-discovery"})
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        if exc.code == 404:
            return (), {"sha256": digest, "status": 404}
        raise UpscaleError(f"Civitai lookup failed for {Path(path).name}: HTTP {exc.code}.") from exc
    except URLError as exc:
        raise UpscaleError(f"Civitai lookup failed for {Path(path).name}: {exc.reason}.") from exc
    except Exception as exc:
        raise UpscaleError(f"Civitai lookup failed for {Path(path).name}: {type(exc).__name__}.") from exc
    words = _split_words(payload.get("trainedWords"))
    return words, {"sha256": digest, "model_version_id": payload.get("id"), "model_id": payload.get("modelId")}


def _write_trigger_metadata(path, words, details):
    """Rewrite only the validated safetensors header, preserving every tensor byte.

    No framework tensor loader is needed, including for BF16 and FP8 adapters.
    Stream the data region into a destination-local exclusive temporary file.
    """
    if not words:
        return
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise UpscaleError("Install rastermoves[refine] to update LoRA metadata.") from exc
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.suffix != ".safetensors":
        raise UpscaleError("Select a regular .safetensors LoRA file, not a symlink.")

    def identity(info):
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    # Windows path stat and descriptor fstat can report different file IDs
    # for the very same file. Compare each API only with its own baseline.
    original_path = path.stat()
    with path.open("rb") as source:
        original = os.fstat(source.fileno())
    if not stat.S_ISREG(original.st_mode):
        raise UpscaleError("Select a regular .safetensors LoRA file, not a symlink.")
    # Native validation checks tensor descriptors, offsets, and data length
    # without materialising tensors. Release the mapping before replacing on Windows.
    with safe_open(str(path), framework="np") as reader:
        metadata = dict(reader.metadata() or {})
    metadata["rastermoves.trigger_words"] = json.dumps(list(words), ensure_ascii=False)
    metadata["rastermoves.trigger_source"] = "civitai"
    if details.get("sha256"):
        metadata["rastermoves.trigger_sha256"] = details["sha256"]
    if details.get("model_version_id") is not None:
        metadata["rastermoves.civitai_model_version_id"] = str(details["model_version_id"])
    if details.get("model_id") is not None:
        metadata["rastermoves.civitai_model_id"] = str(details["model_id"])

    temp = None
    try:
        with path.open("rb") as source:
            if identity(os.fstat(source.fileno())) != identity(original):
                raise UpscaleError("LoRA changed before updating metadata.")
            size = int.from_bytes(source.read(8), "little")
            # safetensors uses an eight-byte length followed by a bounded JSON
            # header; data_offsets are relative to the following data region.
            if not 0 < size <= 100_000_000 or size > original.st_size - 8:
                raise UpscaleError("Invalid safetensors header length.")
            header = json.loads(source.read(size))
            header["__metadata__"] = metadata
            encoded = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            encoded += b" " * (-len(encoded) % 8)
            if len(encoded) > 100_000_000:
                raise UpscaleError("Updated safetensors header exceeds the size limit.")
            fd, temp = allocate_file(path.parent, prefix="lora-meta-", suffix=".safetensors")
            with os.fdopen(fd, "wb") as target:
                target.write(len(encoded).to_bytes(8, "little"))
                target.write(encoded)
                shutil.copyfileobj(source, target, length=1024 * 1024)
                target.flush()
                os.fsync(target.fileno())
            if identity(os.fstat(source.fileno())) != identity(original):
                raise UpscaleError("LoRA changed while updating metadata.")
        with safe_open(str(temp), framework="np") as reader:
            if reader.metadata() != metadata:
                raise UpscaleError("Updated LoRA metadata failed validation.")
        if os.name != "nt":
            temp.chmod(stat.S_IMODE(original.st_mode) & 0o777)
        if path.is_symlink() or identity(path.stat()) != identity(original_path):
            raise UpscaleError("LoRA changed before replacing metadata.")
        # Reopen the selected path and compare descriptor identities. Close
        # the handle before atomic replacement (required on Windows).
        with path.open("rb") as current:
            if identity(os.fstat(current.fileno())) != identity(original):
                raise UpscaleError("LoRA changed before replacing metadata.")
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def ensure_trigger_words(info, *, allow_online=False):
    if info.trigger_words or not allow_online:
        return info, False
    words, details = _lookup_civitai_trained_words(info.path)
    if not words:
        return info, False
    _write_trigger_metadata(info.path, words, details)
    refreshed = inspect_lora(info.path, info.name)
    if not refreshed.trigger_words:
        refreshed = replace(refreshed, trigger_words=words, trigger_source="civitai")
    return refreshed, True


def describe_selected_loras(selections, cache_dir=None, *, family, mode, allow_online=False):
    items = []
    for selection in selections:
        info = resolve_lora(selection.name, cache_dir, family=family, mode=mode)
        # Trained adapter metadata is private and checksum-bound. Do not send
        # its fingerprint to Civitai or mutate the published weights.
        from .training import TRAINING_PREFIX
        info, updated = (info, False) if selection.name.startswith(TRAINING_PREFIX) else ensure_trigger_words(info, allow_online=allow_online)
        items.append((selection, info, updated))
    return items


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
    from .training import TRAINING_PREFIX, resolve_trained_adapter
    for selection in options.loras:
        if selection.name.startswith(TRAINING_PREFIX):
            resolve_trained_adapter(selection.name, cache_dir, family=options.model, mode=options.mode,
                                    checkpoint=options.checkpoint, verify_target=True)
    items = [(selection, resolve_lora(selection.name, cache_dir, family=options.model, mode=options.mode))
             for selection in options.loras]
    if len({info.path.resolve() for _, info in items}) != len(items):
        raise UpscaleError("The same LoRA file was selected more than once.")
    from .flux import FLUX_MODELS
    from .lightning import LIGHTNING_MODELS
    if options.model not in (*FLUX_MODELS, *LIGHTNING_MODELS):
        try:
            import peft  # noqa: F401 - required by SD Diffusers adapter loading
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
            # Diffusers 0.35.2 guesses the weight name before checking the local
            # file, and rejects that guess in offline mode. Specify it explicitly.
            pipe.load_lora_weights(str(info.path), weight_name=info.path.name,
                                   adapter_name=adapter, local_files_only=True, use_safetensors=True)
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
                        "components": list(info.components), "publisher_verified": False,
                        "trigger_words": list(info.trigger_words), "trigger_source": info.trigger_source})
        names.append(adapter)
        weights.append(selection.weight)
        cancel()
    status(f"Activating {len(names)} weighted LoRA adapter(s)")
    pipe.set_adapters(names, adapter_weights=weights)
    return records
