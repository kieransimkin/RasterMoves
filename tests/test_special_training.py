"""Offline training contracts and real Torch optimizer tests for SANA/Z-Image."""
import json
from types import SimpleNamespace

from PIL import Image
import pytest

from rastermoves import training as t, special_training as st
from rastermoves.errors import DownloadCancelled, UpscaleError


def identity(model):
    return {"family": model, "mode": "generate", "repo_id": st.sd35.REPO if model == st.sd35.MODEL else "test/pinned", "revision": "a" * 40}


def projection(model):
    if model == st.sd35.MODEL:
        return "transformer_blocks.0.attn.to_q"
    return "layers.0.attention.to_q" if model in st.Z_MODELS else "transformer_blocks.0.attn1.to_q"


def tensors(model, torch):
    name = "transformer." + projection(model)
    return {name + ".lora_A.weight": torch.ones(2, 4), name + ".lora_B.weight": torch.ones(4, 2)}


@pytest.mark.parametrize("model", st.SPECIAL_TRAINABLE)
def test_model_settings(model):
    assert model in t.TRAINABLE
    assert t.TrainingOptions(model=model).validate().resolution == 512
    assert t.training_supported(model, "edit") == (model in st.Z_MODELS)
    assert t.training_supported(model, "repaint") == (model in st.Z_MODELS)
    for invalid in ({"checkpoint": "sd.safetensors"}, {"precision": "fp16"}, {"video_frames": 9}):
        with pytest.raises(UpscaleError):
            t.TrainingOptions(model=model, **invalid).validate()


@pytest.mark.parametrize("model", ("z-image-turbo", "z-image-base", "pixart-sigma"))
def test_unqualified_recipes_not_offered(model):
    assert not t.training_supported(model)
    with pytest.raises(UpscaleError):
        t.TrainingOptions(model=model).validate()


@pytest.mark.parametrize("model", st.SPECIAL_TRAINABLE)
def test_publish_and_select_exact_dataset(tmp_path, monkeypatch, model):
    torch = pytest.importorskip("torch")
    sf = pytest.importorskip("safetensors.torch")
    from rastermoves.lora import inspect_lora
    cache = tmp_path / "models"
    folder = t.create_dataset("portraits", cache, trigger="subjectx")
    source = tmp_path / "portrait.png"
    Image.new("RGB", (32, 32), "blue").save(source)
    source.with_suffix(".txt").write_text("A blue object", encoding="utf-8")
    filename, = t.import_images("portraits", [source], cache)
    monkeypatch.setattr(st, "special_identity", lambda family, *a, **kw: identity(family))

    def trainer(opts, items, output, **kwargs):
        assert items[0].caption == "A blue object"
        sf.save_file(tensors(opts.model, torch), str(output),
                     metadata=st.adapter_metadata(opts.model, identity(opts.model), kwargs["trigger"], 1))
        return {"optimizer_steps": 1}

    monkeypatch.setattr(st, "train_special_lora", trainer)
    ref = t.train_dataset("portraits", t.TrainingOptions(model=model, steps=1), cache, offline=True)
    assert t.ready_adapter("portraits", model, None, "generate", cache) == ref
    path = t.resolve_trained_adapter(ref, cache, family=model, mode="generate", verify_target=True)
    assert path.parent.parent == folder / "runs"
    assert inspect_lora(path).supports(model, "generate")
    if model in st.Z_MODELS:
        assert t.ready_adapter("portraits", model, None, "edit", cache) == ref
        assert t.ready_adapter("portraits", model, None, "repaint", cache) == ref
    other = next(m for m in st.SPECIAL_TRAINABLE if m != model)
    assert t.ready_adapter("portraits", other, None, "generate", cache) is None
    with pytest.raises(UpscaleError):
        t.resolve_trained_adapter(ref, cache, family=other, mode="generate", verify_target=True)
    t.set_caption("portraits", filename, "Changed caption", cache)
    assert t.ready_adapter("portraits", model, None, "generate", cache) is None
    # Explicit old run is still reproducible, unless its base pin/bytes change.
    assert t.resolve_trained_adapter(ref, cache, family=model, mode="generate", verify_target=True) == path
    with path.open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(UpscaleError, match="checksum"):
        t.resolve_trained_adapter(ref, cache, family=model, mode="generate", verify_target=True)


@pytest.mark.parametrize("model", st.SPECIAL_TRAINABLE)
def test_header_matrix_allowlist(tmp_path, model):
    torch = pytest.importorskip("torch")
    sf = pytest.importorskip("safetensors.torch")
    from safetensors import safe_open
    path = tmp_path / "adapter.safetensors"
    meta = st.adapter_metadata(model, identity(model), "test", 1)
    good = tensors(model, torch)
    sf.save_file(good, str(path), metadata=meta)
    with safe_open(str(path), framework="pt") as reader:
        assert st.inspect_special_header(reader, reader.metadata()) == (model, [projection(model)])
    for invalid in ({next(iter(good)): torch.ones(2, 4)}, {**good, "unknown": torch.ones(1)},
                    {**good, "transformer." + projection(model) + ".lora_B.weight": torch.ones(4, 3)}):
        sf.save_file(invalid, str(path), metadata=meta)
        with safe_open(str(path), framework="pt") as reader, pytest.raises(UpscaleError):
            st.inspect_special_header(reader, reader.metadata())


@pytest.mark.parametrize("model", (st.SANA_MODELS[0], st.Z_IMAGE))
def test_flow_time_sign_and_gradients(model):
    torch = pytest.importorskip("torch")

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.frozen = torch.nn.Parameter(torch.tensor(0.2), requires_grad=False)
            self.adapter = torch.nn.Parameter(torch.tensor(0.1))
            self.config = SimpleNamespace(timestep_scale=0.5)
            self.time = None

        def forward(self, *args, **kwargs):
            if args:
                images, time, _ = args
                self.time = time.detach()
                return ([image * (self.frozen + self.adapter) for image in images],)
            self.time = kwargs["timestep"].detach()
            return (kwargs["hidden_states"] * (self.frozen + self.adapter),)

    denoiser = Tiny()
    clean = torch.ones((1, 4, 2, 2))
    embeds = [torch.ones(4, 4)] if model in st.Z_MODELS else torch.ones(1, 4, 4)
    mask = None if model in st.Z_MODELS else torch.ones(1, 4)
    prediction = st.predict_flow(denoiser, model, clean, torch.tensor([0.25]), embeds, mask, torch)
    expected = -0.3 if model in st.Z_MODELS else 0.3
    assert torch.allclose(prediction, torch.full_like(clean, expected))
    assert denoiser.time.item() == pytest.approx(0.75 if model in st.Z_MODELS else 125.0)
    opts = t.TrainingOptions(model=model, steps=3, learning_rate=0.001)
    frozen, before = denoiser.frozen.detach().clone(), denoiser.adapter.detach().clone()
    reports = []
    assert st.optimize_special(denoiser, [(clean, embeds, mask)], [denoiser.adapter], opts,
        torch, "cpu", torch.float32, torch.Generator().manual_seed(42), lambda *a: reports.append(a), lambda: None) == 3
    assert torch.equal(denoiser.frozen, frozen) and not torch.equal(denoiser.adapter, before)
    assert len(reports) == 3 and reports[-1][0] == 100
    def cancel():
        raise DownloadCancelled("stop")
    with pytest.raises(DownloadCancelled):
        st.optimize_special(denoiser, [(clean, embeds, mask)], [denoiser.adapter], opts,
            torch, "cpu", torch.float32, torch.Generator().manual_seed(42), lambda *a: None, cancel)


@pytest.mark.parametrize("model", (st.SANA_MODELS[0], st.Z_IMAGE))
def test_pinned_diffusers_tiny_model_peft(model):
    """Real model/PEFT qualification without a model download (optional runtime)."""
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    peft = pytest.importorskip("peft")
    from peft.utils import get_peft_model_state_dict
    if model in st.Z_MODELS:
        denoiser = diffusers.ZImageTransformer2DModel(in_channels=4, dim=32, n_layers=1,
            n_refiner_layers=1, n_heads=1, n_kv_heads=1, cap_feat_dim=16,
            axes_dims=[8, 12, 12], axes_lens=[64, 64, 64])
        embeds, mask = [torch.randn(32, 16)], None
    else:
        denoiser = diffusers.SanaTransformer2DModel(in_channels=4, out_channels=4,
            num_attention_heads=2, attention_head_dim=8, num_layers=1, num_cross_attention_heads=2,
            cross_attention_head_dim=8, cross_attention_dim=16, caption_channels=16, sample_size=4)
        embeds, mask = torch.randn(1, 4, 16), torch.ones(1, 4)
    denoiser.requires_grad_(False)
    targets = [name for name, layer in denoiser.named_modules() if isinstance(layer, torch.nn.Linear) and st.is_target(model, name)]
    assert targets
    denoiser.add_adapter(peft.LoraConfig(r=2, lora_alpha=2, init_lora_weights="gaussian", target_modules=targets))
    denoiser.enable_gradient_checkpointing()
    denoiser.train()
    params = [p for p in denoiser.parameters() if p.requires_grad]
    clean = torch.randn(1, 4, 4, 4)
    st.optimize_special(denoiser, [(clean, embeds, mask)], params, t.TrainingOptions(model=model, steps=1),
        torch, "cpu", torch.float32, torch.Generator().manual_seed(42), lambda *a: None, lambda: None)
    state = get_peft_model_state_dict(denoiser)
    assert any(torch.count_nonzero(v).item() for k, v in state.items() if k.endswith("lora_B.weight"))


def test_weighted_loader_checks_identity_shapes_and_bytes(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    sf = pytest.importorskip("safetensors.torch")
    from rastermoves.lora import LoraSelection
    cache = tmp_path / "models"
    source = tmp_path / "portrait.png"
    Image.new("RGB", (16, 16), "red").save(source)
    source.with_suffix(".txt").write_text("red", encoding="utf-8")
    model = st.SANA_MODELS[0]
    monkeypatch.setattr(st, "special_identity", lambda family, *a, **kw: identity(family))

    def train(opts, items, output, **kwargs):
        sf.save_file(tensors(model, torch), str(output), metadata=st.adapter_metadata(model, identity(model), "", 1))
        return {"optimizer_steps": 1}

    monkeypatch.setattr(st, "train_special_lora", train)
    refs = []
    for dataset in ("one", "two"):
        t.create_dataset(dataset, cache)
        t.import_images(dataset, [source], cache)
        refs.append(t.train_dataset(dataset, t.TrainingOptions(model=model, steps=1), cache, offline=True))

    class Pipe:
        def __init__(self):
            self.transformer = torch.nn.Module()
            block = torch.nn.Module()
            block.attn1 = torch.nn.Module()
            block.attn1.to_q = torch.nn.Linear(4, 4)
            self.transformer.transformer_blocks = torch.nn.ModuleList([block])
            self.loaded = []
            self.weights = None

        def load_lora_weights(self, state, adapter_name):
            assert set(state) == set(tensors(model, torch))
            self.loaded.append(adapter_name)

        def get_list_adapters(self):
            return {"transformer": self.loaded}

        def set_adapters(self, names, adapter_weights):
            assert names == self.loaded
            self.weights = adapter_weights

    selections = [LoraSelection(refs[0], 0.3), LoraSelection(refs[1], 0.7)]
    pipe = Pipe()
    records = st.load_special_adapters(pipe, model, selections, cache, torch=torch, dtype=torch.float32,
                                      progress=None, cancel=lambda: None)
    assert len(records) == 2 and pipe.weights == [0.3, 0.7]
    pipe = Pipe()
    pipe.transformer.transformer_blocks[0].attn1.to_q = torch.nn.Linear(3, 4)
    with pytest.raises(UpscaleError, match="tensors"):
        st.load_special_adapters(pipe, model, selections, cache, torch=torch, dtype=torch.float32,
                                 progress=None, cancel=lambda: None)
    assert not pipe.loaded
    monkeypatch.setattr(st, "special_identity", lambda family, *a, **kw: {**identity(family), "revision": "b" * 40})
    with pytest.raises(UpscaleError, match="different or changed base"):
        st.load_special_adapters(Pipe(), model, selections, cache, torch=torch, dtype=torch.float32,
                                 progress=None, cancel=lambda: None)
