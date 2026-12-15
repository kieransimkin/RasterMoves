"""Synthetic safetensors, adapter dispatch, and real Tk page contracts."""
from types import SimpleNamespace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from rastermoves import lora
from rastermoves.errors import UpscaleError


def write_adapter(cache, name, dim=768, *, channels=None, text_only=False, metadata=None):
    save_file = pytest.importorskip("safetensors.numpy").save_file
    path = lora.lora_dir(cache) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    key = ("lora_te2_text_model_encoder_layers_0_self_attn_k_proj" if text_only
           else "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_k")
    state = {key + ".lora_down.weight": np.zeros((2, dim), np.float32),
             key + ".lora_up.weight": np.zeros((8, 2), np.float32)}
    if channels:
        state.update({"lora_unet_conv_in.lora_down.weight": np.zeros((2, channels, 3, 3), np.float32),
                      "lora_unet_conv_in.lora_up.weight": np.zeros((8, 2, 1, 1), np.float32)})
    save_file(state, str(path), metadata=metadata)
    return path


def test_scan_filters_family_and_inpaint_channels(tmp_path):
    write_adapter(tmp_path, "a.safetensors", 768)
    write_adapter(tmp_path, "nested/b.safetensors", 2048)
    write_adapter(tmp_path, "paint.safetensors", 768, channels=9)
    write_adapter(tmp_path, "wrong.safetensors", 1024)
    write_adapter(tmp_path, "contradiction.safetensors", 768, metadata={"ss_base_model_version": "sdxl_base_v1-0"})
    (lora.lora_dir(tmp_path) / "broken.safetensors").write_bytes(b"bad")
    (lora.lora_dir(tmp_path) / "ignored.ckpt").write_bytes(b"pickle")
    found, skipped = lora.discover_loras(tmp_path, family="sd15", mode="generate")
    assert [i.name for i in found] == ["a.safetensors"]
    assert len(skipped) == 5
    found, _ = lora.discover_loras(tmp_path, family="sd15", mode="repaint")
    assert [i.name for i in found] == ["a.safetensors", "paint.safetensors"]
    found, _ = lora.discover_loras(tmp_path, family="sdxl", mode="edit")
    assert [i.name for i in found] == ["nested/b.safetensors"]


def test_invalid_paths_weights_and_duplicates(tmp_path):
    write_adapter(tmp_path, "a.safetensors")
    for name in ("../a.safetensors", "/a.safetensors", "C:/a.safetensors", "a.ckpt"):
        with pytest.raises(UpscaleError):
            lora.resolve_lora(name, tmp_path, family="sd15", mode="generate")
    for value in (float("nan"), float("inf"), True, "0.5"):
        with pytest.raises(UpscaleError):
            lora.LoraSelection("a.safetensors", value).validate()
    with pytest.raises(UpscaleError, match="Duplicate"):
        lora.validate_selections([lora.LoraSelection("a.safetensors"), lora.LoraSelection("a.safetensors")])
    options = SimpleNamespace(loras=(lora.LoraSelection("a.safetensors"),), model="sd15", mode="generate")
    with pytest.raises(UpscaleError, match="publisher"):
        lora.prepare_loras(options, tmp_path, strict_checksums=True)


def test_load_multiple_and_keep_independent_weights(tmp_path, monkeypatch):
    first = write_adapter(tmp_path, "first.safetensors", 2048)
    second = write_adapter(tmp_path, "nested/second adapter.safetensors", 1280, text_only=True)
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace())
    options = SimpleNamespace(loras=(lora.LoraSelection(first.name, 0.7),
                                     lora.LoraSelection("nested/second adapter.safetensors", 1.2)),
                              model="sdxl", mode="generate")
    items = lora.prepare_loras(options, tmp_path)
    class Pipe:
        def __init__(self):
            self.adapters = {}
            self.calls = []
        def load_lora_weights(self, path, **kw):
            # Match the pinned Diffusers offline filename requirement. Previously
            # this fake accepted calls that the real loader would reject.
            if kw.get("local_files_only") and not kw.get("weight_name"):
                raise ValueError("When using the offline mode, you must specify a `weight_name`.")
            assert kw["weight_name"] == Path(path).name
            self.calls.append((path, kw))
            component = "unet" if path == str(first) else "text_encoder_2"
            self.adapters.setdefault(component, []).append(kw["adapter_name"])
        def get_list_adapters(self):
            return self.adapters
        def set_adapters(self, names, adapter_weights):
            self.active = (names, adapter_weights)
    pipe = Pipe()
    statuses = []
    records = lora.load_loras(pipe, items, status=statuses.append,
                              hash_file=lambda p, _: hashlib.sha256(p.read_bytes()).hexdigest(), cancel=lambda: None)
    assert pipe.active == (["rastermoves_lora_1", "rastermoves_lora_2"], [0.7, 1.2])
    assert all(kw["local_files_only"] and kw["use_safetensors"] for _, kw in pipe.calls)
    assert [(path, kw["weight_name"]) for path, kw in pipe.calls] == [
        (str(first), first.name), (str(second), second.name),
    ]
    assert records[0]["sha256"] == hashlib.sha256(first.read_bytes()).hexdigest()
    assert [r["weight"] for r in records] == [0.7, 1.2]
    assert "Activating 2" in statuses[-1]


def test_no_adapters_does_not_require_peft(tmp_path):
    assert lora.prepare_loras(SimpleNamespace(loras=()), tmp_path, strict_checksums=True) == []


def test_cli_multiple_loras(monkeypatch, tmp_path):
    from rastermoves import diffusion as d
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir")
    d.add_arguments(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(["--cache-dir", str(tmp_path), "generate", "-m", "sdxl", "--prompt", "test",
                              "--lora", "one.safetensors", "0.5", "--lora", "two.safetensors", "1.3", "-o", "out.png"])
    captured = []
    monkeypatch.setattr(d, "run_diffusion", lambda opts, output, **kw: captured.append(opts.validate()) or output)
    assert d.run_command(args) == 0
    assert captured[0].loras == (lora.LoraSelection("one.safetensors", 0.5), lora.LoraSelection("two.safetensors", 1.3))


def test_wizard_pages_multi_selection_and_back(tmp_path):
    tk = pytest.importorskip("tkinter")
    from tkinter import ttk
    from rastermoves.lora_ui import LoraPages
    write_adapter(tmp_path, "a.safetensors")
    write_adapter(tmp_path, "b.safetensors")
    write_adapter(tmp_path, "xl.safetensors", 2048)
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    try:
        page = LoraPages()
        page.root, page.cache, page.mode = root, tmp_path, "generate"
        page.model = tk.StringVar(root, "sd15")
        page.body = ttk.Frame(root)
        page.init_loras()
        page.page_loras()
        assert [entry.name for entry in page.lora_entries] == ["a.safetensors", "b.safetensors"]
        page.lora_list.selection_set(0, 1)
        page.save_lora_selection()
        page.body.destroy()
        page.body = ttk.Frame(root)
        page.page_lora_weights()
        page.lora_weights["a.safetensors"].set("0.6")
        page.lora_weights["b.safetensors"].set("1.2")
        assert [item.weight for item in page.selected_loras()] == [0.6, 1.2]
        page.body.destroy()
        page.body = ttk.Frame(root)
        page.page_loras()
        assert page.lora_list.curselection() == (0, 1)
        assert [item.weight for item in page.selected_loras()] == [0.6, 1.2]
        page.model.set("sdxl")
        page.refresh_loras()
        assert [entry.name for entry in page.lora_entries] == ["xl.safetensors"]
        assert page.selected_loras() == ()
    finally:
        root.destroy()


def test_full_wizard_uses_local_checkpoint_family_and_weights(tmp_path):
    tk = pytest.importorskip("tkinter")
    save_file = pytest.importorskip("safetensors.numpy").save_file
    from rastermoves.checkpoints import checkpoint_dir
    from rastermoves.wizard import DiffusionWizard
    cache = tmp_path / "models"
    checkpoint = checkpoint_dir(cache) / "custom.safetensors"
    save_file({"model.diffusion_model.input_blocks.0.0.weight": np.zeros((1, 4, 1, 1), np.float32),
               "model.diffusion_model.middle_block.1.transformer_blocks.0.attn2.to_k.weight": np.zeros((1, 2048), np.float32),
               "first_stage_model.dummy": np.zeros(1, np.float32),
               "conditioner.embedders.0.dummy": np.zeros(1, np.float32),
               "conditioner.embedders.1.dummy": np.zeros(1, np.float32)}, str(checkpoint))
    write_adapter(cache, "a.safetensors", 2048)
    write_adapter(cache, "b.safetensors", 2048)
    write_adapter(cache, "sd15.safetensors", 768)
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    try:
        app = DiffusionWizard(root, "generate", project_dir=tmp_path, home=lambda: None)
        app.model.set("local:custom.safetensors")
        app.model_changed()
        app.next()
        assert app.page == "loras"
        assert [entry.name for entry in app.lora_entries] == ["a.safetensors", "b.safetensors"]
        app.lora_list.selection_set(0, 1)
        app.next()
        assert app.page == "lora_weights"
        app.lora_weights["a.safetensors"].set("0.3")
        app.lora_weights["b.safetensors"].set("1.1")
        app.next()
        assert app.page == "prompt"
        app.prompt = "test"
        options = app.options()
        assert options.model == "sdxl" and options.checkpoint == "custom.safetensors"
        assert [item.weight for item in options.loras] == [0.3, 1.1]
        app.back()
        assert app.page == "lora_weights"
        app.back()
        assert app.page == "loras" and app.lora_list.curselection() == (0, 1)
        app.lora_list.selection_clear(0, tk.END)
        app.next()
        assert app.page == "prompt"  # no adapter weights page needed
        app.back()
        assert app.page == "loras"
    finally:
        root.destroy()


def test_trigger_words_from_metadata_and_inference(tmp_path):
    write_adapter(tmp_path, "meta.safetensors", metadata={"ss_activation_tags": "hero_style, glass castle"})
    write_adapter(tmp_path, "infer.safetensors", metadata={"ss_tag_frequency": json.dumps({"set": {"my_trigger": 9, "solo": 12, "other": 5}})})
    direct = lora.resolve_lora("meta.safetensors", tmp_path, family="sd15", mode="generate")
    inferred = lora.resolve_lora("infer.safetensors", tmp_path, family="sd15", mode="generate")
    assert direct.trigger_words == ("hero_style", "glass castle")
    assert direct.trigger_source == "embedded"
    assert inferred.trigger_words[:2] == ("my_trigger", "other")
    assert inferred.trigger_source == "inferred"


def test_online_trigger_lookup_is_written_back(tmp_path, monkeypatch):
    # No optional Torch runtime may be required for discovery or metadata writes.
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "safetensors.torch", None)
    path = write_adapter(tmp_path, "online.safetensors", metadata={"keep": "original"})
    before = path.read_bytes()
    info = lora.resolve_lora("online.safetensors", tmp_path, family="sd15", mode="generate")
    monkeypatch.setattr(lora, "_lookup_civitai_trained_words",
                        lambda path: (("alpha trigger", "beta style"), {"sha256": "abc", "model_version_id": 42, "model_id": 7}))
    updated, wrote = lora.ensure_trigger_words(info, allow_online=True)
    assert wrote
    assert updated.trigger_words == ("alpha trigger", "beta style")
    again = lora.resolve_lora("online.safetensors", tmp_path, family="sd15", mode="generate")
    assert again.trigger_words == ("alpha trigger", "beta style")
    assert again.trigger_source == "embedded"
    after = path.read_bytes()
    old_end = 8 + int.from_bytes(before[:8], "little")
    new_end = 8 + int.from_bytes(after[:8], "little")
    assert after[new_end:] == before[old_end:]
    metadata = json.loads(after[8:new_end])["__metadata__"]
    assert metadata["keep"] == "original"
    assert metadata["rastermoves.civitai_model_version_id"] == "42"


@pytest.mark.parametrize("dtype,data", [("BF16", b"\x80\x3f\x00\x40"),
                                        ("F16", b"\x00\x3c\x00\x40")])
def test_metadata_rewrite_preserves_raw_tensor_format(tmp_path, monkeypatch, dtype, data):
    # A raw fixture avoids using a framework to create or read BF16 tensors.
    safetensors = pytest.importorskip("safetensors")
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "safetensors.torch", None)
    header = json.dumps({"tensor": {"dtype": dtype, "shape": [2],
                                    "data_offsets": [0, len(data)]}}).encode()
    header += b" " * (-len(header) % 8)
    path = tmp_path / "mixed.safetensors"
    path.write_bytes(len(header).to_bytes(8, "little") + header + data)
    lora._write_trigger_metadata(path, ("trigger",), {})
    raw = path.read_bytes()
    end = 8 + int.from_bytes(raw[:8], "little")
    assert json.loads(raw[8:end])["tensor"] == json.loads(header)["tensor"]
    assert raw[end:] == data
    with safetensors.safe_open(str(path), framework="np") as reader:
        assert reader.metadata()["rastermoves.trigger_words"] == '["trigger"]'
    assert list(tmp_path.iterdir()) == [path]


def test_failed_metadata_replace_keeps_original(tmp_path, monkeypatch):
    path = write_adapter(tmp_path, "original.safetensors")
    before = path.read_bytes()
    def denied(*args):
        raise PermissionError("synthetic denied replace")
    # Patch only the replacement call, not the temporary allocator.
    monkeypatch.setattr(lora.os, "replace", denied)
    with pytest.raises(PermissionError, match="synthetic denied replace"):
        lora._write_trigger_metadata(path, ("trigger",), {})
    assert path.read_bytes() == before
    assert list(path.parent.iterdir()) == [path]


def test_metadata_rewrite_compares_path_and_handle_ids_separately(tmp_path, monkeypatch):
    path = write_adapter(tmp_path, "identity.safetensors")
    before = path.read_bytes()
    real_stat = Path.stat

    class AlternateFileId:
        def __init__(self, info):
            self.info = info
            self.st_ino = info.st_ino + 1
            self.st_dev = info.st_dev + 1

        def __getattr__(self, name):
            return getattr(self.info, name)

    def alternate_stat(self, *args, **kwargs):
        result = real_stat(self, *args, **kwargs)
        return AlternateFileId(result) if self == path else result

    # Reproduce the Windows discrepancy without depending on a particular FS.
    monkeypatch.setattr(Path, "stat", alternate_stat)
    lora._write_trigger_metadata(path, ("trigger",), {})
    after = path.read_bytes()
    old_end = 8 + int.from_bytes(before[:8], "little")
    new_end = 8 + int.from_bytes(after[:8], "little")
    assert before[old_end:] == after[new_end:]
    assert json.loads(after[8:new_end])["__metadata__"]["rastermoves.trigger_words"] == '["trigger"]'


def test_metadata_rewrite_refuses_replaced_source(tmp_path, monkeypatch):
    safetensors = pytest.importorskip("safetensors")
    path = write_adapter(tmp_path, "original.safetensors")
    replacement = write_adapter(tmp_path, "replacement.safetensors", metadata={"other": "keep"})
    replacement_bytes = replacement.read_bytes()
    real_open = safetensors.safe_open

    def swap_during_validation(filename, *args, **kwargs):
        if Path(filename).name.startswith("lora-meta-"):
            replacement.replace(path)
        return real_open(filename, *args, **kwargs)

    monkeypatch.setattr(safetensors, "safe_open", swap_during_validation)
    with pytest.raises(UpscaleError, match="changed before replacing"):
        lora._write_trigger_metadata(path, ("trigger",), {})
    assert path.read_bytes() == replacement_bytes
    assert list(path.parent.iterdir()) == [path]
