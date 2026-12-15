"""Per-sample cache, exact subset RNG and real encoder staging without downloads."""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace, ModuleType

import pytest
from PIL import Image

from rastermoves import training_cache as cache, training_checkpoint as cp
from rastermoves.errors import DownloadCancelled, UpscaleError


def noop(*args, **kwargs):
    pass


@dataclass(frozen=True)
class Item:
    path: Path
    caption: str


def item(folder, name, caption=None, color=(20, 40, 60)):
    path = folder / name
    Image.new("RGB", (48, 40), color).save(path)
    return Item(path, caption or name)


def manifest(items, *, seed=42, trigger="subject", model="sd15", mode="generate"):
    # Independent reproduction of dataset_stamp(full=True), not a cache helper.
    h = hashlib.sha256()
    for sample in items:
        h.update(json.dumps([sample.path.name, sample.caption,
                             hashlib.sha256(sample.path.read_bytes()).hexdigest()], ensure_ascii=False).encode())
        h.update(b"\n")
    h.update(trigger.encode())
    return {"dataset": "test", "run_id": "one", "dataset_sha256": h.hexdigest(),
            "target": {"family": model, "mode": mode, "revision": "a" * 40},
            "options": {"model": model, "mode": mode, "resolution": 32, "video_frames": None,
                        "seed": seed, "rank": 8, "steps": 10},
            "image_count": len(items), "video_count": 0, "trigger": trigger}


@pytest.fixture
def torch():
    pytest.importorskip("safetensors")
    return pytest.importorskip("torch")


def equal(torch, a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(equal(torch, x, y) for x, y in zip(a, b))
    return a == b


def prepare(folder, m, items, torch, calls, *, policy="reuse", encode=None, verify=noop, cancel=noop, recipe="test-v2"):
    gen = torch.Generator().manual_seed(m["options"]["seed"])
    before = gen.get_state().clone(), torch.get_rng_state().clone(), random.getstate()

    def synthetic(subset, seeds):
        calls.append([s.path.name for s in subset])
        result = []
        for s in subset:
            with cache.sample_rng(torch, "cpu", seeds, s, phase="caption"):
                text = torch.rand(3) + random.random()
            with cache.sample_rng(torch, "cpu", seeds, s) as vae:
                latent = torch.randn(3, generator=vae) + torch.rand(()) + random.random()
            result.append((latent, [text], s.caption))
        return result

    with cache.scope(folder, m, policy=policy, verify=verify):
        data = cp.prepare_data(encode or synthetic, torch, noop, cancel, generator=gen, device="cpu",
                               dtype=torch.float32, recipe=recipe, items=items, seed=m["options"]["seed"], trigger=m["trigger"])
    assert torch.equal(gen.get_state(), before[0])
    assert torch.equal(torch.get_rng_state(), before[1]) and random.getstate() == before[2]
    return data


def test_add_remove_and_recaption_encode_only_misses(tmp_path, torch):
    a, b = item(tmp_path, "a.png"), item(tmp_path, "b.png")
    calls = []
    first = prepare(tmp_path, manifest([a, b]), [a, b], torch, calls)
    c = item(tmp_path, "c.png")
    second = prepare(tmp_path, manifest([a, b, c]), [a, b, c], torch, calls)
    assert calls == [["a.png", "b.png"], ["c.png"]]
    assert equal(torch, first, second[:2])
    recaptioned = Item(b.path, "new caption")
    third = prepare(tmp_path, manifest([recaptioned, c]), [recaptioned, c], torch, calls)
    assert calls[-1] == ["b.png"] and equal(torch, third[1], second[2])
    assert torch.equal(third[0][0], first[1][0])  # media seed unchanged on recaption
    assert third[0][-1] == "new caption"
    assert len(cache.cache_info(tmp_path)) == 4
    assert equal(torch, third, prepare(tmp_path, manifest([recaptioned, c]), [recaptioned, c], torch, calls, policy="off"))
    assert cache.clear_cache(tmp_path) == 4


@pytest.mark.parametrize("change", ["trigger", "seed", "base", "resolution", "recipe", "frames"])
def test_config_changes_invalidate_all(tmp_path, torch, change):
    samples = [item(tmp_path, "a.png"), item(tmp_path, "b.png")]
    calls = []
    m = manifest(samples)
    prepare(tmp_path, m, samples, torch, calls)
    other, recipe = deepcopy(m), "test-v2"
    if change == "trigger":
        other = manifest(samples, trigger="different")
    elif change == "seed":
        other = manifest(samples, seed=99)
    elif change == "base":
        other["target"]["revision"] = "b" * 40
    elif change == "resolution":
        other["options"]["resolution"] = 64
    elif change == "recipe":
        recipe = "test-v3"
    else:
        other["options"]["video_frames"] = 9
    prepare(tmp_path, other, samples, torch, calls, recipe=recipe)
    assert calls == [["a.png", "b.png"], ["a.png", "b.png"]]


def test_media_change_corruption_refresh_and_optimizer_settings(tmp_path, torch):
    a, b = item(tmp_path, "a.png"), item(tmp_path, "b.png")
    calls = []
    samples = [a, b]
    initial = prepare(tmp_path, manifest(samples), samples, torch, calls)
    record = manifest(samples)
    record["options"].update(rank=4, steps=3, learning_rate=0.001, gradient_accumulation=4, lr_schedule="cosine")
    assert equal(torch, initial, prepare(tmp_path, record, samples, torch, calls))
    assert len(calls) == 1
    damaged = next(r for r in cache.cache_info(tmp_path) if r["sample"] == "b.png")
    (tmp_path / cache.DIRECTORY / (damaged["key"] + ".safetensors")).write_bytes(b"broken")
    assert equal(torch, initial, prepare(tmp_path, record, samples, torch, calls))
    assert calls[-1] == ["b.png"]
    item(tmp_path, "a.png", color=(220, 20, 20))
    modified = prepare(tmp_path, manifest(samples), samples, torch, calls)
    assert calls[-1] == ["a.png"] and equal(torch, initial[1], modified[1])
    refreshed = prepare(tmp_path, manifest(samples), samples, torch, calls, policy="refresh")
    assert calls[-1] == ["a.png", "b.png"] and equal(torch, modified, refreshed)
    assert all(r["header_valid"] and r["kind"] == "sample" for r in cache.cache_info(tmp_path))


def test_verify_cancel_and_mismatched_inventory(tmp_path, torch):
    samples = [item(tmp_path, "a.png")]
    m = manifest(samples)
    def changed():
        raise UpscaleError("source changed during encoding")
    with pytest.raises(UpscaleError, match="source changed"):
        prepare(tmp_path, m, samples, torch, [], verify=changed)
    assert not cache.cache_info(tmp_path)
    def cancelled(*args):
        raise DownloadCancelled("interrupted encoder")
    with pytest.raises(DownloadCancelled):
        prepare(tmp_path, m, samples, torch, [], encode=cancelled)
    assert not cache.cache_info(tmp_path)
    with pytest.raises(UpscaleError, match="inventory changed"):
        prepare(tmp_path, m, [Item(samples[0].path, "changed")], torch, [])


def test_legacy_whole_dataset_and_private_resume(tmp_path, torch):
    samples = [item(tmp_path, "a.png")]
    m = manifest(samples)
    gen = torch.Generator().manual_seed(42)
    with cache.scope(tmp_path, m):
        cp.prepare_data(lambda: [(torch.rand(2, generator=gen),)], torch, noop, noop,
                        generator=gen, device="cpu", dtype=torch.float32, recipe="legacy-v1")
    assert cache.cache_info(tmp_path)[0]["kind"] == "legacy-dataset"
    run = tmp_path / "run"
    run.mkdir()
    gen = torch.Generator().manual_seed(42)
    with cache.scope(tmp_path, m), cp.scope(run, "run-binding", 10):
        a = cp.prepare_data(lambda subset, seeds: [(torch.tensor([123.0]),)] * len(subset), torch, noop, noop,
                            generator=gen, device="cpu", dtype=torch.float32, recipe="new-v2", items=samples,
                            seed=42, trigger=m["trigger"])
        cp._write(run / cp.STATE, "state", "run-binding", {"step": 0}, torch,
                  step=0, cache_sha256=cp._file_digest(run / cp.CACHE))
    assert cache.clear_cache(tmp_path) == 2
    with cache.scope(tmp_path, m, policy="refresh"), cp.scope(run, "run-binding", 10, resumed=True):
        b = cp.prepare_data(lambda *args: pytest.fail("private recovery must win"), torch, noop, noop,
                            generator=gen, device="cpu", dtype=torch.float32, recipe="new-v2", items=samples,
                            seed=42, trigger=m["trigger"])
    assert equal(torch, a, b) and not cache.cache_info(tmp_path)


@pytest.mark.parametrize("route", ["sd15", "sdxl", "sd15-repaint", "flux1", "flux2", "wan", "ltx", "lightning", "sana", "pixart", "z-image", "sprint"])
def test_real_encoder_functions_subset_equivalence(tmp_path, torch, monkeypatch, route):
    """Exercise actual encoder orchestration with small synthetic pipelines."""
    pytest.importorskip("numpy")
    from rastermoves import training_backend as sd, flux_training as flux, video_training as video, special_training as special
    from rastermoves import pipeline
    monkeypatch.setattr(pipeline, "_prepare", lambda image: (image.convert("RGB"), None, None))
    # No real Diffusers required for video: only its encoder offload registration is stubbed.
    hooks = ModuleType("diffusers.hooks")
    hooks.apply_group_offloading = noop
    monkeypatch.setitem(sys.modules, "diffusers.hooks", hooks)
    monkeypatch.setattr(video, "_read_sample", lambda s, *_: [Image.open(s.path).convert("RGB")] * (2 if s.path.name == "b.png" else 1))
    a, b = item(tmp_path, "a.png"), item(tmp_path, "b.png")
    samples = [a, b]
    model = {"sd15-repaint": "sd15", "flux1": "flux1-dev-q5-k-s", "flux2": "flux2-klein-base-4b-q5-k-s",
             "wan": video.WAN, "ltx": video.LTX, "lightning": video.LIGHTNING,
             "sana": special.SANA_MODELS[0], "pixart": special.PIXART_MODELS[0],
             "z-image": special.Z_IMAGE, "sprint": special.SPRINT_MODELS[0]}.get(route, route)
    mode = "repaint" if route.endswith("repaint") else "generate"
    options = SimpleNamespace(model=model, mode=mode, resolution=32, seed=42, video_frames=9)
    calls = []

    class VAE(torch.nn.Module):
        dtype = torch.float32
        config = SimpleNamespace(shift_factor=0.1, scaling_factor=0.7, latents_mean=[0.1], latents_std=[0.5])
        latents_mean, latents_std = 0.1, 0.5
        def enable_tiling(self):
            pass
        def encode(self, pixels):
            x = pixels[:, :1, ..., ::8, ::8].clone()
            return SimpleNamespace(latent=x + torch.rand(()), latent_dist=SimpleNamespace(
                sample=lambda generator: x + torch.rand(x.shape, generator=generator), mode=lambda: x + torch.rand(())))

    class Pipe:
        def __init__(self):
            self.text_encoder = torch.nn.Linear(1, 1)
            self.text_encoder_2 = torch.nn.Linear(1, 1)
            self.vae = VAE()
            self.transformer = SimpleNamespace(config=SimpleNamespace(patch_size=1, patch_size_t=1))
        def encode_prompt(self, caption, **kwargs):
            x = torch.rand(1, 2, 4) + random.random()
            ids = torch.ones(2, dtype=torch.long)
            if route in {"flux2", "z-image"}:
                return ([x[0]], None) if route == "z-image" else (x, ids)
            if route == "flux1":
                return x, x.mean(dim=1), ids
            return x, torch.ones(1, 2), x.mean(dim=1), None
        def _encode_vae_image(self, pixels, generator):
            return self.vae.encode(pixels).latent_dist.sample(generator)
        def _prepare_latent_ids(self, latent):
            return torch.ones(1, 3)
        def _prepare_latent_image_ids(self, *args):
            return torch.ones(1, 3)
        def _pack_latents(self, latent, *args):
            return latent.flatten(2)
        def _normalize_latents(self, latent, *args):
            return latent * 0.9
    monkeypatch.setattr(special, "_sana_prompt", lambda p, c: p.encode_prompt(c))
    monkeypatch.setattr(special.sprint_training, "encode_prompt", lambda p, c: p.encode_prompt(c)[:2])
    if route in {"wan", "ltx", "lightning"}:
        # Real video specs have fps; keep this fake pipeline independent of that catalog.
        monkeypatch.setitem(video.VIDEO_MODELS, model, SimpleNamespace(fps=8))
    train_gen = torch.Generator().manual_seed(42)
    def encode(subset, seeds):
        calls.append([s.path.name for s in subset])
        pipe = Pipe()
        args = (torch, "cpu", torch.float32)
        if route.startswith("sd"):
            return sd._encode_samples(pipe, subset, options, *args, train_gen, noop, noop, "subject", sample_seeds=seeds)
        if route.startswith("flux"):
            return flux._encode_samples(pipe, options, subset, *args, train_gen, noop, noop, "subject", sample_seeds=seeds, text_device="cpu")
        if route in {"wan", "ltx", "lightning"}:
            return video._encode_dataset(pipe, subset, options, *args, train_gen, noop, noop, "subject", sample_seeds=seeds)
        return special.encode_samples(pipe, subset, options, *args, noop, noop, "subject", sample_seeds=seeds)
    full = prepare(tmp_path, manifest(samples, model=model, mode=mode), samples, torch, calls, policy="off", encode=encode)
    prepare(tmp_path, manifest([a], model=model, mode=mode), [a], torch, calls, encode=encode)
    partial = prepare(tmp_path, manifest(samples, model=model, mode=mode), samples, torch, calls, encode=encode)
    assert calls == [["a.png", "b.png"], ["a.png"], ["b.png"]]
    assert equal(torch, full, partial)
    assert torch.equal(train_gen.get_state(), torch.Generator().manual_seed(42).get_state())
