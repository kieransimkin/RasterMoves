"""SD3.5 Medium training and verified snapshot contracts, without downloads."""
from types import SimpleNamespace
import json

import pytest

from rastermoves import sd35, special_training as st, training_memory, linear_lora
from rastermoves import training_checkpoint as cp
from rastermoves.errors import UpscaleError, DownloadCancelled
from rastermoves.training import TrainingOptions

MODEL = sd35.MODEL
TARGET = "transformer_blocks.0.attn.to_q"


def noop(*args):
    pass


class FlowMatchEulerDiscreteScheduler:
    config = SimpleNamespace(num_train_timesteps=1000, use_dynamic_shifting=False)

    def __init__(self, torch):
        u = torch.arange(1000, 0, -1, dtype=torch.float32) / 1000
        self.sigmas = 3 * u / (1 + 2 * u)
        self.timesteps = self.sigmas * 1000


def test_schedule_and_density():
    torch = pytest.importorskip("torch")
    scheduler = FlowMatchEulerDiscreteScheduler(torch)
    grid = sd35.schedule_grid(scheduler, torch)
    g = torch.Generator().manual_seed(72)
    t, sigma = sd35.draw_time(grid, g, torch, "cpu", 8)
    assert torch.equal(t, sigma * 1000)
    assert all(x in grid[:, 0] for x in t)
    scheduler.config = SimpleNamespace(num_train_timesteps=1000, use_dynamic_shifting=True)
    with pytest.raises(UpscaleError):
        sd35.schedule_grid(scheduler, torch)
    scheduler.config = SimpleNamespace(num_train_timesteps=1000)
    scheduler.timesteps = scheduler.timesteps.flip(0)
    with pytest.raises(UpscaleError):
        sd35.schedule_grid(scheduler, torch)


def test_manifest_and_index(tmp_path):
    from rastermoves import special_diffusion as d
    spec = d.SPECIAL[MODEL]
    assert spec.repo == sd35.REPO and spec.modes == ("generate",)
    assert spec.steps == 40 and spec.guidance == 4.5
    assert d.pipeline_name(MODEL, "generate") == "StableDiffusion3Pipeline"
    files = [{"filename": n, "sha256": "a" * 64} for n in sorted(sd35.FILES)]
    manifest = {"repo": spec.repo, "revision": "b" * 40, "files": files}
    d._validate_manifest(spec, manifest)
    assert not d._recipe_allowed(spec, "text_encoders/t5xxl_fp16.safetensors")
    assert not d._recipe_allowed(spec, "text_encoder_3/model.fp16-00001-of-00002.safetensors")
    assert not d._recipe_allowed(d.SPECIAL[st.SANA_MODELS[0]], "text_encoder_3/config.json")
    with pytest.raises(UpscaleError):
        d._validate_manifest(spec, {**manifest, "files": files[:-1]})
    with pytest.raises(UpscaleError):
        d._validate_manifest(spec, {**manifest, "files": files + [{"filename": "pipeline.py", "sha256": "a" * 64}]})
    index = {"_class_name": "StableDiffusion3Pipeline", **sd35.INDEX}
    (tmp_path / "model_index.json").write_text(json.dumps(index))
    d.validate_index(MODEL, tmp_path)
    with pytest.raises(UpscaleError):
        sd35.validate_index({**index, "text_encoder_3": [None, None]})
    with pytest.raises(UpscaleError):
        sd35.validate_index({**index, "image_encoder": ["transformers", "Unknown"]})
    sd35.validate_index({**index, "image_encoder": [None, None], "feature_extractor": [None, None]})


def test_config_and_shards(tmp_path):
    (tmp_path / "transformer").mkdir()
    (tmp_path / "text_encoder_3").mkdir()
    cfg = {"_class_name": "SD3Transformer2DModel", "in_channels": 16, "out_channels": 16,
           "patch_size": 2, "joint_attention_dim": 4096, "pooled_projection_dim": 2048,
           "num_layers": 24, "num_attention_heads": 24, "attention_head_dim": 64,
           "qk_norm": "rms_norm", "dual_attention_layers": list(range(13))}
    path = tmp_path / "transformer/config.json"
    path.write_text(json.dumps(cfg))
    shard = tmp_path / "text_encoder_3/model.safetensors.index.json"
    good = {"weight_map": {"x": "model-00001-of-00002.safetensors", "y": "model-00002-of-00002.safetensors"}}
    shard.write_text(json.dumps(good))
    sd35.validate_config(tmp_path)
    shard.write_text(json.dumps({"weight_map": {"x": "../evil.safetensors"}}))
    with pytest.raises(UpscaleError):
        sd35.validate_config(tmp_path)
    shard.write_text(json.dumps(good))
    path.write_text(json.dumps({**cfg, "dual_attention_layers": []}))
    with pytest.raises(UpscaleError):
        sd35.validate_config(tmp_path)


def test_header_and_training_settings(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors import safe_open
    from safetensors.torch import save_file
    from rastermoves.training import training_supported, TRAINABLE
    assert MODEL in TRAINABLE and training_supported(MODEL)
    assert not training_supported(MODEL, "edit") and not training_supported(MODEL, "repaint")
    assert TrainingOptions(model=MODEL, training_offload="linear").validate().resolution == 512
    for name in (TARGET, "transformer_blocks.1.attn.add_q_proj", "transformer_blocks.1.attn.to_add_out",
                 "transformer_blocks.2.attn2.to_k", "transformer_blocks.2.attn2.to_out.0"):
        assert st.is_target(MODEL, name)
    assert not st.is_target(MODEL, "transformer_blocks.1.ff.net.0.proj")
    identity = {"family": MODEL, "mode": "generate", "repo_id": sd35.REPO, "revision": "a" * 40}
    meta = st.adapter_metadata(MODEL, identity, "portrait", 4)
    path = tmp_path / "adapter.safetensors"
    weights = {f"transformer.{TARGET}.lora_A.weight": torch.ones(2, 4),
               f"transformer.{TARGET}.lora_B.weight": torch.ones(4, 2)}
    save_file(weights, str(path), metadata=meta)
    with safe_open(str(path), framework="pt") as r:
        assert st.inspect_special_header(r, r.metadata()) == (MODEL, [TARGET])
        with pytest.raises(UpscaleError):
            st.inspect_special_header(r, {**meta, "rastermoves.special_identity": json.dumps({**identity, "repo_id": "other/model"})})


def tiny(torch):
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            block = torch.nn.Module()
            block.attn = torch.nn.Module()
            block.attn.to_q = torch.nn.Linear(4, 4)
            block.attn.add_q_proj = torch.nn.Linear(4, 4)
            block.attn2 = torch.nn.Module()
            block.attn2.to_q = torch.nn.Linear(4, 4)
            block.ff_context = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.SiLU())
            block.ff = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.SiLU())
            block.norm1 = torch.nn.Module()
            block.norm1.linear = torch.nn.Linear(4, 4)
            self.transformer_blocks = torch.nn.ModuleList([block])
            self.requires_grad_(False)

        def forward(self, hidden_states, encoder_hidden_states, pooled_projections, timestep, return_dict):
            b = self.transformer_blocks[0]
            x = hidden_states.permute(0, 2, 3, 1)
            c = b.ff_context(b.attn.add_q_proj(encoder_hidden_states.mean(1)))
            t = b.norm1.linear(pooled_projections) + timestep[:, None] / 1000
            return (b.ff(b.attn2.to_q(b.attn.to_q(x) + (c + t)[:, None, None, :])).permute(0, 3, 1, 2),)
    return Tiny()


def fresh(torch, streamed=False):
    torch.manual_seed(123)
    root = tiny(torch)
    names = tuple(training_memory.candidates(root, MODEL, torch))
    assert len(names) == 6
    wrappers = linear_lora.install_trainable(root, 2, torch, is_target=sd35.is_target)
    if streamed:
        training_memory.install(root, names, wrappers, torch)
    return root, wrappers


def run(torch, root, options, data, generator, progress=noop):
    return st.optimize_special(root, data, [p for p in root.parameters() if p.requires_grad], options,
        torch, "cpu", torch.float32, generator, progress, noop,
        sd35_grid=sd35.schedule_grid(FlowMatchEulerDiscreteScheduler(torch), torch))


def test_training_streaming_resume_and_continuation(tmp_path):
    torch = pytest.importorskip("torch")
    options = TrainingOptions(model=MODEL, steps=4, rank=2, gradient_accumulation=2,
                              lr_schedule="cosine", warmup_steps=1, checkpoint_every=1)
    data = [(torch.full((1,4,2,2), i/10), torch.ones(1,3,4), torch.ones(1,4)) for i in (1,2,3)]
    root, wrappers = fresh(torch)
    frozen = {n: p.clone() for n,p in root.named_parameters() if not p.requires_grad}
    g = torch.Generator().manual_seed(42)
    run(torch, root, options, data, g)
    expected = linear_lora.export_adapters(wrappers, "transformer")
    assert any(v.abs().sum() > 0 for k,v in expected.items() if k.endswith("lora_B.weight"))
    assert all(torch.equal(p,frozen[n]) for n,p in root.named_parameters() if not p.requires_grad)
    streamed, sw = fresh(torch, True)
    run(torch, streamed, options, data, torch.Generator().manual_seed(42))
    for k,v in linear_lora.export_adapters(sw, "transformer").items():
        torch.testing.assert_close(v, expected[k], rtol=1e-6, atol=1e-7)
    interrupted, _ = fresh(torch)
    def stop(pct, msg):
        if pct == 50 and "Training LoRA" in msg:
            raise DownloadCancelled("interrupt")
    with pytest.raises(DownloadCancelled):
        with cp.scope(tmp_path, "sd35-test", 1):
            cp.prepare_data(lambda: data, torch, noop, noop)
            run(torch, interrupted, options, data, torch.Generator().manual_seed(42), stop)
    resumed, rw = fresh(torch)
    rg = torch.Generator().manual_seed(999)
    with cp.scope(tmp_path, "sd35-test", 1, resumed=True):
        cached = cp.prepare_data(lambda: pytest.fail("re-encoded"), torch, noop, noop)
        run(torch, resumed, options, cached, rg)
    assert torch.equal(rg.get_state(), g.get_state())
    for k,v in linear_lora.export_adapters(rw, "transformer").items():
        assert torch.equal(v, expected[k])
    from rastermoves.training_continuation import initialize
    child, cw = fresh(torch)
    initialize(child, [p for p in child.parameters() if p.requires_grad], expected, options, torch)
    assert all(torch.equal(v, expected[k]) for k,v in linear_lora.export_adapters(cw, "transformer").items())


def test_encoder_contract_and_subset_determinism(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from PIL import Image
    from rastermoves import pipeline
    monkeypatch.setattr(pipeline, "_prepare", lambda image: (image.copy(), None, None))
    path = tmp_path / "one.png"
    Image.new("RGB", (8,8), "red").save(path)
    sample = SimpleNamespace(path=path, caption="red photo")
    class VAE(torch.nn.Module):
        config = SimpleNamespace(shift_factor=0.5, scaling_factor=2)
        def encode(self, pixels):
            return SimpleNamespace(latent_dist=SimpleNamespace(sample=lambda generator: torch.randn(
                (1,16,2,2), generator=generator)))
    class Pipe:
        def __init__(self):
            self.text_encoder = torch.nn.Linear(1,1)
            self.text_encoder_2 = torch.nn.Linear(1,1)
            self.text_encoder_3 = torch.nn.Linear(1,1)
            self.vae = VAE()
        def encode_prompt(self, **kwargs):
            assert kwargs["prompt"] == "portrait, red photo"
            assert kwargs["prompt_2"] is None and kwargs["prompt_3"] is None
            assert kwargs["max_sequence_length"] == 256 and not kwargs["do_classifier_free_guidance"]
            return torch.randn(1,333,4096), None, torch.randn(1,2048), None
    options = SimpleNamespace(model=MODEL, resolution=32)
    seed = {path.name: 11}
    pipe, other = Pipe(), Pipe()
    old = torch.get_rng_state()
    data = st.encode_samples(pipe, [sample], options, torch, "cpu", torch.float32, noop, noop, "portrait", sample_seeds=seed)
    repeated = st.encode_samples(other, [sample], options, torch, "cpu", torch.float32, noop, noop, "portrait", sample_seeds=seed)
    assert torch.equal(torch.get_rng_state(), old)
    for a,b in zip(data[0], repeated[0]):
        assert torch.equal(a,b)
    expected = (torch.randn((1,16,2,2), generator=torch.Generator().manual_seed(11)) - 0.5) * 2
    assert torch.equal(data[0][0],expected)


def test_optional_tiny_diffusers_sd3_backward():
    torch = pytest.importorskip("torch")
    diffusers = pytest.importorskip("diffusers")
    scheduler = diffusers.FlowMatchEulerDiscreteScheduler(shift=3)
    grid = sd35.schedule_grid(scheduler, torch)
    root = diffusers.SD3Transformer2DModel(sample_size=4, patch_size=2, in_channels=16,
        num_layers=2, attention_head_dim=8, num_attention_heads=2, joint_attention_dim=32,
        caption_projection_dim=16, pooled_projection_dim=16, out_channels=16, pos_embed_max_size=8,
        dual_attention_layers=(0,), qk_norm="rms_norm").requires_grad_(False)
    names = list(training_memory.candidates(root, MODEL, torch))
    wrappers = linear_lora.install_trainable(root, 2, torch, is_target=sd35.is_target)
    training_memory.install(root, names, wrappers, torch)
    root.enable_gradient_checkpointing()
    options = TrainingOptions(model=MODEL, steps=2, rank=2)
    st.optimize_special(root, [(torch.ones(1,16,4,4), torch.ones(1,3,32), torch.ones(1,16))],
        [p for p in root.parameters() if p.requires_grad], options, torch, "cpu", torch.float32,
        torch.Generator().manual_seed(42), noop, noop, sd35_grid=grid)
    assert any(v.abs().sum() > 0 for k,v in linear_lora.export_adapters(wrappers, "transformer").items() if k.endswith("lora_B.weight"))
