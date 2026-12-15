"""Offline PixArt training tests and optional real Diffusers qualification."""
import json
from types import SimpleNamespace

from PIL import Image
import pytest

from rastermoves import linear_lora, special_training as st, training as t
from rastermoves.errors import DownloadCancelled, UpscaleError


PROJECTION = "transformer_blocks.0.attn1.to_q"


def _toy(torch):
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = torch.nn.ModuleList([torch.nn.Module()])
            self.transformer_blocks[0].attn1 = torch.nn.Module()
            self.transformer_blocks[0].attn1.to_q = torch.nn.Linear(4, 4, bias=False)
            self.variance = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, hidden_states, encoder_hidden_states, encoder_attention_mask,
                    timestep, added_cond_kwargs, return_dict):
            assert timestep.dtype == torch.long
            assert added_cond_kwargs == {"resolution": None, "aspect_ratio": None}
            assert encoder_attention_mask.shape == encoder_hidden_states.shape[:2]
            epsilon = self.get_submodule(PROJECTION)(hidden_states.movedim(1, -1)).movedim(-1, 1)
            variance = torch.full_like(epsilon, 1000) * self.variance
            return (torch.cat([epsilon, variance], dim=1),)
    return Tiny()


class Scheduler:
    config = SimpleNamespace(prediction_type="epsilon", num_train_timesteps=1000)

    def add_noise(self, clean, noise, timesteps):
        assert clean.dtype == noise.dtype
        assert timesteps.ndim == 1
        return 0.8 * clean + 0.6 * noise


def _train_tiny(torch, model):
    torch.manual_seed(11)
    net = _toy(torch)
    base = {name: value.clone() for name, value in net.state_dict().items()}
    wrappers = linear_lora.install_trainable(net, 2, torch, is_target=lambda n: st.is_target(model, n))
    params = [p for p in net.parameters() if p.requires_grad]
    assert len(params) == 2
    sample = (torch.randn(1, 4, 4, 4), torch.randn(1, 3, 16), torch.ones(1, 3))
    opts = t.TrainingOptions(model=model, steps=3, rank=2, learning_rate=0.01)
    reports = []
    assert st.optimize_pixart(net, Scheduler(), [sample], params, opts, torch, "cpu", torch.float32,
                             torch.Generator().manual_seed(8), lambda *a: reports.append(a), lambda: None) == 3
    assert reports[-1][0] == 100 and len(reports) == 3
    assert torch.equal(wrappers[PROJECTION].base.weight, base[PROJECTION + ".weight"])
    assert net.variance.grad is None and torch.equal(net.variance, base["variance"])
    state = linear_lora.export_adapters(wrappers, "transformer")
    assert torch.count_nonzero(state[f"transformer.{PROJECTION}.lora_B.weight"])
    return net, base, state, sample


@pytest.mark.parametrize("model", st.PIXART_MODELS)
def test_epsilon_optimization_and_residual_roundtrip(model):
    torch = pytest.importorskip("torch")
    net, base, state, (clean, embeds, mask) = _train_tiny(torch, model)
    fresh = _toy(torch)
    fresh.load_state_dict(base)
    times = torch.tensor([250])
    untrained = st.predict_pixart(fresh, clean, times, embeds, mask)
    trained = st.predict_pixart(net, clean, times, embeds, mask)
    assert trained.shape == clean.shape
    assert not torch.allclose(untrained, trained)
    wrappers = {}
    for weight in (0.25, 0.75):
        linear_lora.apply_adapter(fresh, state, [PROJECTION], weight, wrappers, torch, torch.float32,
                                  component="transformer", is_target=lambda n: st.is_target(model, n))
    assert torch.allclose(st.predict_pixart(fresh, clean, times, embeds, mask), trained, atol=1e-6)
    assert torch.equal(wrappers[PROJECTION].base.weight, base[PROJECTION + ".weight"])
    assert not st.is_target(model, "proj_out")
    with pytest.raises(UpscaleError, match="prediction"):
        st.predict_pixart(lambda **_: (clean,), clean, times, embeds, mask)
    class WrongScheduler(Scheduler):
        config = SimpleNamespace(prediction_type="v_prediction", num_train_timesteps=1000)
    with pytest.raises(UpscaleError, match="epsilon"):
        st.optimize_pixart(net, WrongScheduler(), [(clean, embeds, mask)], [], t.TrainingOptions(model=model),
            torch, "cpu", torch.float32, torch.Generator(), lambda *_: None, lambda: None)
    def cancel():
        raise DownloadCancelled("stop")
    with pytest.raises(DownloadCancelled):
        st.optimize_pixart(net, Scheduler(), [(clean, embeds, mask)],
            [p for p in net.parameters() if p.requires_grad], t.TrainingOptions(model=model),
            torch, "cpu", torch.float32, torch.Generator(), lambda *_: None, cancel)


@pytest.mark.parametrize("model", st.PIXART_MODELS)
def test_dataset_loader_reuses_exact_weighted_residuals(tmp_path, monkeypatch, model):
    torch = pytest.importorskip("torch")
    sf = pytest.importorskip("safetensors.torch")
    from rastermoves.lora import LoraSelection
    trained, base, state, (clean, embeds, mask) = _train_tiny(torch, model)
    def identity(family, *_args, **_kw):
        return {"family": family, "mode": "generate", "repo_id": "test/pinned", "revision": "a" * 40}
    monkeypatch.setattr(st, "special_identity", identity)
    def trainer(opts, items, output, **kwargs):
        sf.save_file(state, str(output), metadata=st.adapter_metadata(opts.model, identity(opts.model), "subject", 3))
        return {"optimizer_steps": 3}
    monkeypatch.setattr(st, "train_special_lora", trainer)
    cache = tmp_path / "models"
    img = tmp_path / "sample.png"
    Image.new("RGB", (32, 32), "green").save(img)
    img.with_suffix(".txt").write_text("Green subject", encoding="utf-8")
    refs = []
    for name in ("one", "two"):
        folder = t.create_dataset(name, cache)
        t.import_images(name, [img], cache)
        ref = t.train_dataset(name, t.TrainingOptions(model=model, steps=3), cache, offline=True)
        assert t.ready_adapter(name, model, None, "generate", cache) == ref
        assert t.resolve_trained_adapter(ref, cache, family=model, mode="generate").parent.parent == folder / "runs"
        refs.append(ref)
    pipe = SimpleNamespace(transformer=_toy(torch))  # deliberately no PEFT pipeline API
    pipe.transformer.load_state_dict(base)
    selected = [LoraSelection(refs[0], 0.4), LoraSelection(refs[1], 0.6)]
    records = st.load_special_adapters(pipe, model, selected, cache, progress=None,
                                     cancel=lambda: None, torch=torch, dtype=torch.float32)
    assert len(records) == 2 and [r["weight"] for r in records] == [0.4, 0.6]
    times = torch.tensor([200])
    assert torch.allclose(st.predict_pixart(pipe.transformer, clean, times, embeds, mask),
                          st.predict_pixart(trained, clean, times, embeds, mask), atol=1e-6)
    with pytest.raises(UpscaleError):
        st.load_special_adapters(SimpleNamespace(transformer=_toy(torch)),
            next(m for m in st.PIXART_MODELS if m != model), selected, cache,
            progress=None, cancel=lambda: None, torch=torch, dtype=torch.float32)


@pytest.mark.parametrize("model", st.PIXART_MODELS)
def test_snapshot_legacy_class_allowlist(tmp_path, model):
    from rastermoves.special_diffusion import SPECIAL, validate_index, pipeline_name, _recipe_allowed, load_snapshot_pipeline
    spec = SPECIAL[model]
    assert _recipe_allowed(spec, "text_encoder/model.safetensors.index.json")
    assert not _recipe_allowed(spec, "text_encoder/model.safetensors.index.fp16.json")
    assert not _recipe_allowed(spec, "text_encoder/model.fp16-00001-of-00002.safetensors")
    index = {"_class_name": pipeline_name(model, "generate"),
             "scheduler": ["diffusers", "DPMSolverMultistepScheduler"],
             "text_encoder": ["transformers", "T5EncoderModel"],
             "tokenizer": ["transformers", "T5Tokenizer"],
             "transformer": ["diffusers", "Transformer2DModel"],
             "vae": ["diffusers", "AutoencoderKL"]}
    path = tmp_path / "model_index.json"
    path.write_text(json.dumps(index))
    validate_index(model, tmp_path)
    path.write_text(json.dumps({**index, "transformer": ["evil", "CustomTransformer"]}))
    with pytest.raises(UpscaleError, match="PixArt"):
        validate_index(model, tmp_path)
    path.write_text(json.dumps(index))
    (tmp_path / "transformer").mkdir()
    cfg = {"_class_name": "Transformer2DModel", "sample_size": 64 if model == st.PIXART_MODELS[0] else 128,
           "in_channels": 4, "out_channels": 8, "patch_size": 2}
    config = tmp_path / "transformer" / "config.json"
    config.write_text(json.dumps(cfg))
    calls = []
    transformer = object()
    def from_transformer(path, **kw):
        calls.append((path, kw))
        return transformer
    def from_pipeline(path, **kw):
        calls.append((path, kw))
        return kw["transformer"]
    module = SimpleNamespace(PixArtTransformer2DModel=SimpleNamespace(from_pretrained=from_transformer))
    setattr(module, pipeline_name(model, "generate"), SimpleNamespace(from_pretrained=from_pipeline))
    assert load_snapshot_pipeline(model, "generate", tmp_path, "bf16", module) is transformer
    assert len(calls) == 2 and all(kw["local_files_only"] and kw["use_safetensors"] for _, kw in calls)
    config.write_text(json.dumps({**cfg, "out_channels": 4}))
    with pytest.raises(UpscaleError, match="configuration"):
        load_snapshot_pipeline(model, "generate", tmp_path, "bf16", module)
    assert len(calls) == 2


def test_real_tiny_diffusers_pixart():
    """No downloads: exercise the actual pinned model class if installed."""
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    denoiser = diffusers.PixArtTransformer2DModel(num_attention_heads=2, attention_head_dim=8,
        in_channels=4, out_channels=8, num_layers=1, cross_attention_dim=16, caption_channels=16,
        sample_size=8, patch_size=2, use_additional_conditions=False)
    model = st.PIXART_MODELS[0]
    wrappers = linear_lora.install_trainable(denoiser, 2, torch, is_target=lambda n: st.is_target(model, n))
    denoiser.enable_gradient_checkpointing()
    denoiser.train()
    data = [(torch.randn(1, 4, 8, 8), torch.randn(1, 4, 16), torch.ones(1, 4))]
    scheduler = diffusers.DDPMScheduler(prediction_type="epsilon")
    st.optimize_pixart(denoiser, scheduler, data, [p for p in denoiser.parameters() if p.requires_grad],
        t.TrainingOptions(model=model, steps=1), torch, "cpu", torch.float32,
        torch.Generator().manual_seed(7), lambda *_: None, lambda: None)
    assert any(torch.count_nonzero(tensor) for key, tensor in linear_lora.export_adapters(wrappers, "transformer").items()
               if key.endswith("lora_B.weight"))
