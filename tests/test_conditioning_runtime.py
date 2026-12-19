"""Real CPU conditioning APIs with tiny random weights and synthetic images.

These tests do not download pretrained assets or assess likeness quality. CI's
RASTERMOVES_REQUIRE_DIFFUSERS gate turns missing optional dependencies into a
failure; minimal installations can skip this runtime suite.
"""
import json
import os

import pytest
from PIL import Image

from rastermoves import diffusion as d
from rastermoves.conditioning import ControlNetSelection


@pytest.fixture
def runtime(monkeypatch):
    try:
        import diffusers
        import torch
        import transformers
        from transformers import CLIPTextModel, CLIPVisionModelWithProjection
    except ImportError:
        if os.environ.get("RASTERMOVES_REQUIRE_DIFFUSERS") == "1":
            raise
        pytest.skip("Optional Diffusers runtime not installed")
    assert CLIPTextModel and CLIPVisionModelWithProjection
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setattr(d, "publish_bitmap", lambda *a, **kw: None)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield torch, diffusers, transformers
    torch.set_num_threads(threads)


def _pipeline(tmp_path, runtime, family, mode, *, multiple=False):
    _, diffusers, transformers = runtime
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps({"<|startoftext|>": 0, "<|endoftext|>": 1}), encoding="utf-8")
    merges = tmp_path / "merges.txt"
    merges.write_text("#version: 0.2\n", encoding="utf-8")
    tokenizer = transformers.CLIPTokenizer(
        vocab_file=str(vocab), merges_file=str(merges), model_max_length=16,
    )
    text_config = transformers.CLIPTextConfig(
        vocab_size=2, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, max_position_embeddings=16, bos_token_id=0,
        eos_token_id=1, pad_token_id=1, projection_dim=16,
    )
    architecture = {
        "sample_size": 32, "out_channels": 4, "layers_per_block": 1,
        "block_out_channels": (16, 32), "norm_num_groups": 8,
        "down_block_types": ("DownBlock2D", "CrossAttnDownBlock2D"),
        "up_block_types": ("CrossAttnUpBlock2D", "UpBlock2D"),
        "cross_attention_dim": 32 if family == "sdxl" else 16, "attention_head_dim": 2,
    }
    if family == "sdxl":
        architecture.update(
            addition_embed_type="text_time", addition_time_embed_dim=8,
            projection_class_embeddings_input_dim=64,
        )
    conditioning_unet = diffusers.UNet2DConditionModel(in_channels=4, **architecture)
    control = diffusers.ControlNetModel.from_unet(
        conditioning_unet, conditioning_embedding_out_channels=(8, 16),
    )
    # Production repaint bases have nine channels (latent + mask + masked latent),
    # while the structural ControlNet still receives a four-channel latent.
    unet = (
        diffusers.UNet2DConditionModel(in_channels=9, **architecture)
        if mode == "repaint" else conditioning_unet
    )
    vae = diffusers.AutoencoderKL(
        in_channels=3, out_channels=3, latent_channels=4, layers_per_block=1,
        block_out_channels=(16, 32), norm_num_groups=8, sample_size=64,
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
    )
    # Repeating the same model intentionally covers shared weights with two
    # independent structural inputs, as the acquisition owner can deduplicate it.
    components = {
        "vae": vae, "unet": unet, "controlnet": [control, control] if multiple else control,
        "text_encoder": transformers.CLIPTextModel(text_config), "tokenizer": tokenizer,
        "scheduler": diffusers.DDIMScheduler(clip_sample=False),
    }
    if family == "sdxl":
        components.update(
            text_encoder_2=transformers.CLIPTextModelWithProjection(text_config),
            tokenizer_2=tokenizer, add_watermarker=False,
        )
    else:
        # No trained safety checker exists for random tiny test components.
        # Production model loading retains its canonical safety checker.
        components.update(safety_checker=None, feature_extractor=None, requires_safety_checker=False)
    cls = getattr(diffusers, d.CONTROLNET_CLASSES[family, mode])
    pipe = cls(**components)
    pipe.set_progress_bar_config(disable=True)
    assert pipe.unet.config.in_channels == (9 if mode == "repaint" else 4)
    assert control.config.in_channels == 4
    return pipe


def _attach_tiny_plus_adapter(tmp_path, runtime, pipe):
    """Load local safetensors through Diffusers' actual IP-Adapter Plus path."""
    torch, _, transformers = runtime
    from diffusers.models.embeddings import IPAdapterPlusImageProjection
    from safetensors.torch import save_file

    cross_dim = pipe.unet.config.cross_attention_dim
    projection = IPAdapterPlusImageProjection(
        embed_dims=16, output_dims=cross_dim, hidden_dims=16, heads=1, num_queries=4,
    )
    projection_state = projection.state_dict()
    original_format = {}
    for key, value in projection_state.items():
        if not key.startswith("layers."):
            original_format[key] = value
            continue
        _, index, suffix = key.split(".", 2)
        prefix = f"layers.{index}"
        if suffix == "attn.to_k.weight":
            original_format[f"{prefix}.0.to_kv.weight"] = torch.cat(
                [value, projection_state[f"{prefix}.attn.to_v.weight"]], dim=0,
            )
        elif suffix == "attn.to_v.weight":
            continue
        else:
            for old, new in (
                ("ln0.", "0.norm1."), ("ln1.", "0.norm2."),
                ("attn.to_q.", "0.to_q."), ("attn.to_out.0.", "0.to_out."),
                ("ff.0.", "1.0."), ("ff.1.net.0.proj.", "1.1."), ("ff.1.net.2.", "1.3."),
            ):
                if suffix.startswith(old):
                    suffix = new + suffix[len(old):]
                    break
            original_format[f"{prefix}.{suffix}"] = value
    weights = {f"image_proj.{key}": value for key, value in original_format.items()}
    key_id = 1
    for name in pipe.unet.attn_processors:
        if name.endswith("attn1.processor"):
            continue
        attention = pipe.unet.get_submodule(name.removesuffix(".processor"))
        weights[f"ip_adapter.{key_id}.to_k_ip.weight"] = torch.randn_like(attention.to_k.weight)
        weights[f"ip_adapter.{key_id}.to_v_ip.weight"] = torch.randn_like(attention.to_v.weight)
        key_id += 2
    target = tmp_path / "tiny-random-ip-adapter.safetensors"
    save_file(weights, target)
    vision_config = transformers.CLIPVisionConfig(
        image_size=32, patch_size=16, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, projection_dim=16,
    )
    pipe.register_modules(
        image_encoder=transformers.CLIPVisionModelWithProjection(vision_config),
        feature_extractor=transformers.CLIPImageProcessor(size=32, crop_size=32),
    )
    pipe.load_ip_adapter(
        str(tmp_path), subfolder="", weight_name=target.name, image_encoder_folder=None,
        local_files_only=True, low_cpu_mem_usage=False,
    )
    pipe.set_ip_adapter_scale(0.6)
    assert isinstance(pipe.unet.encoder_hid_proj.image_projection_layers[0], IPAdapterPlusImageProjection)


def _render(monkeypatch, runtime, pipe, family, mode, *, multiple=False, references=False):
    torch, _, _ = runtime
    monkeypatch.setattr(d, "_load_pipeline", lambda *a, **kw: (torch, pipe, "cpu", "fp32", {}))
    source = Image.new("RGBA", (64, 64), (180, 50, 90, 125))
    mask = Image.new("L", source.size)
    mask.paste(255, (16, 16, 48, 48))
    controls = [Image.new("RGB", source.size, (50, 100, 150))]
    selections = [ControlNetSelection(f"{family}-canny", scale=0.7)]
    if multiple:
        controls.append(Image.new("RGB", source.size, (150, 100, 50)))
        selections.append(ControlNetSelection(f"{family}-canny", scale=0.4, start=0.0, end=0.5))
    options = d.DiffusionOptions(
        mode=mode, model=family, prompt="synthetic", negative_prompt="", backend="diffusers",
        device="cpu", offload="none", working_edge=64, steps=2, guidance=5.0, strength=1.0,
        width=64 if mode == "generate" else None, height=64 if mode == "generate" else None,
        controlnets=tuple(selections), reference_adapter=f"{family}-plus-face" if references else None,
    )
    result, report = d.render(
        options, source=source if mode != "generate" else None,
        mask=mask if mode == "repaint" else None, control_images=controls,
        reference_images=[Image.new("RGB", (45, 60), "red"), Image.new("RGB", (60, 45), "green")]
        if references else (),
    )
    assert result.size == (64, 64)
    assert report["pipeline"] == type(pipe).__name__
    assert report["executed_denoising_steps"] == 2
    if mode != "generate":
        assert result.getchannel("A").getextrema() == (125, 125)
    if mode == "repaint":
        assert result.getpixel((0, 0)) == (180, 50, 90, 125)
        assert result.getpixel((63, 63)) == (180, 50, 90, 125)
    return result, report


@pytest.mark.parametrize("family", ("sd15", "sdxl"))
@pytest.mark.parametrize("mode", ("generate", "edit", "repaint"))
def test_real_controlnet_pipeline_with_tiny_random_components(tmp_path, monkeypatch, runtime, family, mode):
    pipe = _pipeline(tmp_path, runtime, family, mode)
    _render(monkeypatch, runtime, pipe, family, mode)


@pytest.mark.parametrize("family", ("sd15", "sdxl"))
def test_real_multiple_controls_with_shared_weights(tmp_path, monkeypatch, runtime, family):
    pipe = _pipeline(tmp_path, runtime, family, "repaint", multiple=True)
    assert pipe.controlnet.nets[0] is pipe.controlnet.nets[1]
    _render(monkeypatch, runtime, pipe, family, "repaint", multiple=True)


@pytest.mark.parametrize("family", ("sd15", "sdxl"))
@pytest.mark.parametrize("mode", ("generate", "edit", "repaint"))
def test_real_controlnet_plus_ip_adapter_with_two_reference_images(
    tmp_path, monkeypatch, runtime, family, mode,
):
    pipe = _pipeline(tmp_path, runtime, family, mode)
    _attach_tiny_plus_adapter(tmp_path, runtime, pipe)
    _render(monkeypatch, runtime, pipe, family, mode, references=True)
