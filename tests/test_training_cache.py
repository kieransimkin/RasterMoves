"""No-download cache tests using actual Torch tensors and optimizer updates."""
from copy import deepcopy
import random

import pytest

from rastermoves import training_cache as cache, training_checkpoint as cp
from rastermoves.errors import UpscaleError, DownloadCancelled


def noop(*args):
    pass


def manifest():
    return {"dataset": "portraits", "run_id": "one", "dataset_sha256": "a" * 64,
            "target": {"family": "sd15", "mode": "generate", "revision": "b" * 40},
            "options": {"model": "sd15", "mode": "generate", "resolution": 512,
                        "video_frames": None, "seed": 42, "rank": 8, "steps": 600,
                        "learning_rate": 1e-4}, "image_count": 2, "video_count": 0}


@pytest.fixture
def torch():
    pytest.importorskip("safetensors")
    return pytest.importorskip("torch")


def encoded(torch, gen):
    # Simulate a stochastic VAE plus structured prompt/mask conditioning.
    return [(torch.randn(2, generator=gen).to(torch.bfloat16),
             [torch.rand(3), torch.tensor([random.random()])], None) for _ in range(2)]


def prepare(folder, m, torch, gen, fn, *, policy="reuse", recipe="test-encoder-v1", verify=noop, dtype=None, progress=noop):
    with cache.scope(folder, m, policy=policy, verify=verify):
        return cp.prepare_data(fn, torch, progress, noop, generator=gen, device="cpu",
                               dtype=dtype or torch.float32, recipe=recipe)


def compare(torch, a, b):
    for (x, masks, tail), (y, other, end) in zip(a, b):
        assert torch.equal(x, y) and tail is end is None
        assert all(torch.equal(z, w) for z, w in zip(masks, other))


def test_shared_hit_preserves_optimizer_noise_and_global_rng(tmp_path, torch):
    m = manifest()
    calls = []
    def run(m):
        torch.random.default_generator.manual_seed(777)
        random.seed(888)
        gen = torch.Generator().manual_seed(42)
        before = torch.get_rng_state().clone(), random.getstate()
        def encode():
            calls.append(1)
            return encoded(torch, gen)
        data = prepare(tmp_path, m, torch, gen, encode)
        assert torch.equal(torch.get_rng_state(), before[0])
        assert random.getstate() == before[1]
        # A real optimizer consumes noise from the explicit generator and
        # ambient RNG. Changing the cache status must not change training.
        w = torch.nn.Parameter(torch.tensor(0.25))
        optimizer = torch.optim.AdamW([w], lr=0.01)
        for step in range(5):
            optimizer.zero_grad()
            x = data[step % 2][0].float() + torch.randn(2, generator=gen) + torch.rand(())
            (x * w - 1).square().mean().backward()
            optimizer.step()
        return data, w.detach(), optimizer.state[w]["exp_avg"].clone(), gen.get_state()
    old = random.getstate()
    try:
        a = run(m)
        other = deepcopy(m)
        other["run_id"] = "two"
        other["options"].update(rank=4, steps=100, learning_rate=0.005, gradient_accumulation=8,
                                lr_schedule="cosine", warmup_steps=5, min_lr_ratio=0.2)
        other["continuation"] = {"parent": "one"}
        b = run(other)
    finally:
        random.setstate(old)
    assert len(calls) == 1
    compare(torch, a[0], b[0])
    assert all(torch.equal(x, y) for x, y in zip(a[1:], b[1:]))
    entries = cache.cache_info(tmp_path)
    assert len(entries) == 1 and entries[0]["header_valid"] and entries[0]["bytes"] > 0


@pytest.mark.parametrize("change", ["dataset", "base", "mode", "resolution", "seed", "video_frames", "dtype", "recipe", "generator"])
def test_encoding_inputs_invalidate(tmp_path, torch, change):
    original = manifest()
    g = torch.Generator().manual_seed(42)
    prepare(tmp_path, original, torch, g, lambda: encoded(torch, g))
    m = deepcopy(original)
    recipe, dtype, initial = "test-encoder-v1", torch.float32, 42
    if change == "dataset":
        m["dataset_sha256"] = "c" * 64
    elif change == "base":
        m["target"]["revision"] = "c" * 40
    elif change == "mode":
        m["options"]["mode"] = "repaint"
    elif change == "resolution":
        m["options"]["resolution"] = 256
    elif change == "seed":
        m["options"]["seed"] = 99
    elif change == "video_frames":
        m["options"]["video_frames"] = 9
    elif change == "dtype":
        dtype = torch.bfloat16
    elif change == "recipe":
        recipe = "test-encoder-v2"
    else:
        initial = 43
    g = torch.Generator().manual_seed(initial)
    called = []
    def encode():
        called.append(True)
        return encoded(torch, g)
    prepare(tmp_path, m, torch, g, encode, dtype=dtype, recipe=recipe)
    assert called and len(cache.cache_info(tmp_path)) == 2


def test_off_refresh_corruption_and_clear(tmp_path, torch):
    m = manifest()
    calls = []
    def run(policy="reuse"):
        g = torch.Generator().manual_seed(42)
        def encode():
            calls.append(1)
            return encoded(torch, g)
        return prepare(tmp_path, m, torch, g, encode, policy=policy)
    run("off")
    assert not (tmp_path / cache.DIRECTORY).exists()
    a = run()
    b = run("refresh")
    compare(torch, a, b)
    entry = next((tmp_path / cache.DIRECTORY).glob("*.safetensors"))
    # Destroy the header; a disposable cache may be regenerated, unlike recovery.
    entry.write_bytes(b"corrupt")
    assert not cache.cache_info(tmp_path)[0]["header_valid"]
    c = run()
    compare(torch, a, c)
    assert len(calls) == 4 and cache.cache_info(tmp_path)[0]["header_valid"]
    unknown = entry.parent / "unrelated.safetensors"
    unknown.write_bytes(b"leave me alone")
    run_folder = tmp_path / "runs" / "test"
    run_folder.mkdir(parents=True)
    for name in (cp.STATE, cp.CACHE, "adapter.safetensors"):
        (run_folder / name).write_bytes(b"preserve")
    assert cache.clear_cache(tmp_path) == 1
    assert unknown.exists() and len(list(run_folder.iterdir())) == 3


def test_changed_source_and_cancel_never_publish(tmp_path, torch):
    m = manifest()
    g = torch.Generator().manual_seed(42)
    def changed():
        raise UpscaleError("source changed")
    with pytest.raises(UpscaleError, match="source changed"):
        prepare(tmp_path, m, torch, g, lambda: encoded(torch, g), verify=changed)
    assert not cache.cache_info(tmp_path)
    def stopped():
        raise DownloadCancelled("cancelled")
    g = torch.Generator().manual_seed(42)
    with pytest.raises(DownloadCancelled):
        prepare(tmp_path, m, torch, g, stopped)
    assert not cache.cache_info(tmp_path)


def test_atomic_refresh_failure_keeps_old_entry(tmp_path, torch, monkeypatch):
    m = manifest()
    g = torch.Generator().manual_seed(42)
    a = prepare(tmp_path, m, torch, g, lambda: encoded(torch, g))
    p = next((tmp_path / cache.DIRECTORY).glob("*.safetensors"))
    digest = cp._file_digest(p)
    def fail(*args, **kwargs):
        raise OSError("disk full")
    with monkeypatch.context() as ctx:
        ctx.setattr(cp.os, "replace", fail)
        g = torch.Generator().manual_seed(42)
        b = prepare(tmp_path, m, torch, g, lambda: encoded(torch, g), policy="refresh")
    compare(torch, a, b)
    assert cp._file_digest(p) == digest
    assert list(p.parent.iterdir()) == [p]


def test_symlink_refused(tmp_path, torch):
    root = tmp_path / cache.DIRECTORY
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        root.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation unavailable")
    g = torch.Generator().manual_seed(42)
    with pytest.raises(UpscaleError, match="ordinary"):
        prepare(tmp_path, manifest(), torch, g, lambda: encoded(torch, g))
    with pytest.raises(UpscaleError, match="ordinary"):
        cache.clear_cache(tmp_path)
    assert not list(outside.iterdir())


def test_private_recovery_takes_precedence(tmp_path, torch):
    m = manifest()
    run = tmp_path / "runs" / "one"
    run.mkdir(parents=True)
    g = torch.Generator().manual_seed(42)
    with cache.scope(tmp_path, m), cp.scope(run, "run-binding", 10):
        original = cp.prepare_data(lambda: encoded(torch, g), torch, noop, noop,
                                   generator=g, device="cpu", dtype=torch.float32, recipe="test-encoder-v1")
        # A real recovery state contains a reference to the private encoded file.
        cp._write(run / cp.STATE, "state", "run-binding", {"step": 0}, torch,
                  step=0, cache_sha256=cp._file_digest(run / cp.CACHE))
    assert cache.clear_cache(tmp_path) == 1
    def unexpected():
        pytest.fail("resume must not encode or load a shared cache")
    with cache.scope(tmp_path, m, policy="refresh"), cp.scope(run, "run-binding", 10, resumed=True):
        restored = cp.prepare_data(unexpected, torch, noop, noop,
                                   generator=g, device="cpu", dtype=torch.float32, recipe="test-encoder-v1")
    compare(torch, original, restored)
    assert not cache.cache_info(tmp_path)
