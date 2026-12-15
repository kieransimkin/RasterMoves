"""Local checkpoint discovery and loader routing, using real tiny safetensors."""
from pathlib import Path
import argparse
import hashlib

import numpy as np
import pytest

from rastermoves import diffusion as d
from rastermoves.checkpoints import checkpoint_dir, discover_checkpoints, resolve_checkpoint
from rastermoves.errors import UpscaleError


@pytest.fixture
def make_checkpoint(tmp_path):
    save = pytest.importorskip("safetensors.numpy").save_file

    def make(name, family="sd15", channels=4, complete=True):
        root = checkpoint_dir(tmp_path)
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        prefix = "model.diffusion_model."
        tensors = {prefix + "input_blocks.0.0.weight": np.zeros((1, channels, 1, 1), np.float32),
                   prefix + "middle_block.1.transformer_blocks.0.attn2.to_k.weight":
                       np.zeros((1, {"sd15": 768, "sdxl": 2048, "sd2": 1024}[family]), np.float32)}
        if complete:
            tensors["first_stage_model.dummy"] = np.zeros(1, np.float32)
            if family == "sd15":
                tensors["cond_stage_model.transformer.dummy"] = np.zeros(1, np.float32)
            else:
                tensors["conditioner.embedders.0.dummy"] = np.zeros(1, np.float32)
                tensors["conditioner.embedders.1.dummy"] = np.zeros(1, np.float32)
        save(tensors, str(path))
        return path
    return make


def test_discovery_filters_architecture_and_mode(tmp_path, make_checkpoint):
    make_checkpoint("not-an-xl-name.safetensors", "sdxl")
    make_checkpoint("sub/sd15.safetensors")
    make_checkpoint("repaint.safetensors", "sdxl", 9)
    make_checkpoint("sd2.safetensors", "sd2")
    make_checkpoint("partial.safetensors", complete=False)
    root = checkpoint_dir(tmp_path)
    (root / "broken.safetensors").write_bytes(b"not safetensors")
    (root / "old.ckpt").write_bytes(b"ignored")
    (root / "README.md").write_text("ignored")
    found, skipped = discover_checkpoints(tmp_path, mode="generate")
    assert [(c.name, c.family) for c in found] == [("not-an-xl-name.safetensors", "sdxl"), ("sub/sd15.safetensors", "sd15")]
    assert {n for n, _ in skipped} == {"repaint.safetensors", "sd2.safetensors", "partial.safetensors", "broken.safetensors"}
    found, _ = discover_checkpoints(tmp_path, mode="repaint")
    assert [c.name for c in found] == ["repaint.safetensors"]
    with pytest.raises(UpscaleError, match="does not support"):
        resolve_checkpoint("repaint.safetensors", tmp_path, mode="edit")


def test_checkpoint_cannot_escape_folder(tmp_path, make_checkpoint):
    path = make_checkpoint("valid.safetensors")
    for name in (str(path), "../valid.safetensors", "valid.ckpt"):
        with pytest.raises(UpscaleError, match="relative"):
            resolve_checkpoint(name, tmp_path)
    alias = path.with_name("alias.safetensors")
    try:
        alias.symlink_to(path)
    except OSError:
        pytest.skip("Symlinks unavailable")
    with pytest.raises(UpscaleError, match="Symlinks"):
        resolve_checkpoint(alias.name, tmp_path)
    assert [c.name for c in discover_checkpoints(tmp_path)[0]] == [path.name]


def test_cli_selects_local_model_family(tmp_path, make_checkpoint, monkeypatch):
    path = make_checkpoint("xl.safetensors", "sdxl")
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path)
    d.add_arguments(parser.add_subparsers(dest="command"))
    calls = []
    monkeypatch.setattr(d, "run_diffusion", lambda options, output, **kw: calls.append(options) or output)
    argv = ["--cache-dir", str(tmp_path), "generate", "--checkpoint", path.name, "--prompt", "test", "-o", "out.png"]
    assert d.run_command(parser.parse_args(argv)) == 0
    assert calls[0].model == "sdxl" and calls[0].checkpoint == path.name
    assert calls[0].dimensions() == (1024, 1024)
    with pytest.raises(UpscaleError, match="does not match"):
        d.run_command(parser.parse_args(argv + ["-m", "sd15"]))


def test_local_load_uses_only_checkpoint_and_pinned_config(tmp_path, make_checkpoint, monkeypatch):
    path = make_checkpoint("myxl.safetensors", "sdxl")
    config = tmp_path / "snapshot"
    config.mkdir()
    (config / "model_index.json").write_text("{}")
    (config / "cached-base.safetensors").write_bytes(b"base weights must not be used")
    seen = []

    def download(options, **kw):
        assert kw["config_only"] and kw["offline"]
        return config, {"revision": "pinned", "files": [{"filename": "model_index.json"}]}

    class Pipeline:
        @classmethod
        def from_single_file(cls, filename, **kw):
            assert Path(filename) == path
            assert kw["local_files_only"]
            root = Path(kw["config"])
            assert root != config
            assert sorted(p.name for p in root.iterdir()) == ["model_index.json"]
            seen.append(root)
            return cls()

    monkeypatch.setattr(d, "download_pipeline", download)
    options = d.DiffusionOptions(model="sdxl", checkpoint=path.name, prompt="test")
    kwargs = dict(cache_dir=tmp_path, offline=True, strict_checksums=False, progress=None, cancelled=None)
    pipe, report = d._load_local_checkpoint(Pipeline, options, {"local_files_only": True}, **kwargs)
    assert isinstance(pipe, Pipeline)
    assert report["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert not report["content_address_verified"]
    assert report["configuration"]["revision"] == "pinned"
    assert not seen[0].exists()
    with pytest.raises(UpscaleError, match="publisher checksum"):
        d._load_local_checkpoint(Pipeline, options, {}, **dict(kwargs, strict_checksums=True))


def test_config_only_does_not_download_builtin_model_weights(tmp_path, monkeypatch):
    import huggingface_hub as hub
    names = ["model_index.json", "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
             "text_encoder/model.safetensors", "vae/diffusion_pytorch_model.safetensors",
             "tokenizer/vocab.json", "safety_checker/model.safetensors"]
    root = tmp_path / "snapshot"
    requested = []
    for name in names:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"fixture")
    def download(repo, name, **kw):
        requested.append(name)
        return str(root / name)
    monkeypatch.setattr(hub, "try_to_load_from_cache", lambda *args, **kw: None)
    monkeypatch.setattr(hub, "hf_hub_download", download)
    monkeypatch.setattr(d, "_files", lambda *args: names)
    monkeypatch.setattr(d, "_validate_config", lambda *args: None)
    monkeypatch.setattr(d, "_verify_hub_file", lambda path, component, name, **kw: {"filename": name})
    d.download_pipeline(d.DiffusionOptions(prompt="test"), cache_dir=tmp_path, config_only=True)
    assert requested == ["model_index.json", "unet/config.json", "tokenizer/vocab.json", "safety_checker/model.safetensors"]


def test_wizard_offers_local_checkpoint(tmp_path, make_checkpoint):
    tk = pytest.importorskip("tkinter")
    from rastermoves.wizard import DiffusionWizard
    # Create under the selected project's cache root, not the test's outer directory.
    path = make_checkpoint("my-xl.safetensors", "sdxl")
    project = tmp_path / "project"
    root_dir = checkpoint_dir(project / "models")
    path.rename(root_dir / path.name)
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    try:
        app = DiffusionWizard(root, "generate", project_dir=project, home=lambda: None)
        assert "local:my-xl.safetensors" in app.model_selector["values"]
        app.model.set("local:my-xl.safetensors")
        app.model_changed()
        app.next()
        app.prompt = "test"
        options = app.options()
        assert options.checkpoint == "my-xl.safetensors" and options.model == "sdxl"
        assert options.dimensions() == (1024, 1024)
    finally:
        root.destroy()
