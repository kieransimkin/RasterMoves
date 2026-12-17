"""Real Diffusers CPU API smoke tests with tiny RANDOM weights, no model downloads.

Runs when the optional runtime is installed. CI sets REQUIRE_DIFFUSERS to turn a
missing/broken installation into failure rather than a skip. This is not a quality
benchmark and does not validate the published full-size checkpoints.
"""
from collections import OrderedDict
import json
import os

import pytest
from PIL import Image

from rastermoves.refinement.diffusers_backend import DiffusersTileBackend
from rastermoves.refinement.specs import BUILTINS, RefineOptions


@pytest.mark.parametrize('family',['sd15','sdxl'])
@pytest.mark.parametrize('mix,weight',[(0,None),(.5,None),(.5,.8)])
def test_tiny_real_diffusers(tmp_path, family, mix, weight):
    try:
        import torch
        from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
        from diffusers import (AutoencoderKL, ControlNetModel, DDIMScheduler, UNet2DConditionModel,
                               StableDiffusionControlNetImg2ImgPipeline, StableDiffusionXLControlNetImg2ImgPipeline)
    except ImportError:
        if os.environ.get('RASTERMOVES_REQUIRE_DIFFUSERS') == '1': raise
        pytest.skip('Optional Diffusers runtime not installed')
    torch.manual_seed(42)
    torch.set_num_threads(2)
    vocab=tmp_path/'vocab.json';vocab.write_text(json.dumps({'<|startoftext|>':0,'<|endoftext|>':1}))
    merges=tmp_path/'merges.txt';merges.write_text('#version: 0.2\n')
    tokenizer=CLIPTokenizer(vocab_file=str(vocab),merges_file=str(merges),model_max_length=16)
    text_config=CLIPTextConfig(vocab_size=2,hidden_size=16,intermediate_size=32,num_hidden_layers=1,
                              num_attention_heads=2,max_position_embeddings=16,bos_token_id=0,eos_token_id=1,
                              pad_token_id=1,projection_dim=16)
    extra=dict(addition_embed_type='text_time',addition_time_embed_dim=8,
               projection_class_embeddings_input_dim=64) if family=='sdxl' else {}
    unet=UNet2DConditionModel(sample_size=32,in_channels=4,out_channels=4,layers_per_block=1,
                              block_out_channels=(16,32),norm_num_groups=8,
                              down_block_types=('DownBlock2D','CrossAttnDownBlock2D'),
                              up_block_types=('CrossAttnUpBlock2D','UpBlock2D'),
                              cross_attention_dim=32 if family=='sdxl' else 16,attention_head_dim=2,**extra)
    vae=AutoencoderKL(in_channels=3,out_channels=3,latent_channels=4,layers_per_block=1,
                      block_out_channels=(16,32),norm_num_groups=8,sample_size=64,
                      down_block_types=('DownEncoderBlock2D','DownEncoderBlock2D'),
                      up_block_types=('UpDecoderBlock2D','UpDecoderBlock2D'))
    cn=ControlNetModel.from_unet(unet,conditioning_embedding_out_channels=(8,16))
    components=dict(vae=vae,unet=unet,controlnet=cn,text_encoder=CLIPTextModel(text_config),
                    tokenizer=tokenizer,scheduler=DDIMScheduler(clip_sample=False))
    if family=='sdxl':
        pipe=StableDiffusionXLControlNetImg2ImgPipeline(**components,text_encoder_2=CLIPTextModelWithProjection(text_config),
                tokenizer_2=tokenizer,add_watermarker=False)
    else:
        # No safety model exists for these random tiny test weights. Production
        # loading retains and checks the actual SD1.5 safety checker.
        pipe=StableDiffusionControlNetImg2ImgPipeline(**components,safety_checker=None,
                feature_extractor=None,requires_safety_checker=False)
    pipe.set_progress_bar_config(disable=True)
    backend=DiffusersTileBackend.__new__(DiffusersTileBackend)
    backend.pipe,backend.torch,backend.device,backend.precision=pipe,torch,'cpu','fp32'
    backend._prompt_cache=OrderedDict()
    backend.spec=BUILTINS[family+'-tile']
    try:
        output,stats=backend.predict(Image.new('RGB',(64,64),(80,100,160)),
                options=RefineOptions(steps=4,strength=0.5,guidance=5.0, prompt="fractal",
                                      prompt_to="knot", prompt_mix=mix, prompt_strength=weight),seed=99)
        assert output.mode=='RGB' and output.size==(64,64)
        assert stats['executed_denoising_steps']==2
        assert stats['refine_vae_encode_seconds']>=0
        assert stats['refine_vae_decode_seconds']>=0
        assert stats['refine_denoising_seconds']>=0
    finally:
        backend.close()


def test_tiny_cogvideox_encodes_playable_video(tmp_path):
    try:
        import av
        import torch
        from diffusers import (
            AutoencoderKLCogVideoX, CogVideoXDDIMScheduler, CogVideoXPipeline,
            CogVideoXTransformer3DModel,
        )
    except ImportError:
        if os.environ.get("RASTERMOVES_REQUIRE_DIFFUSERS") == "1":
            raise
        pytest.skip("Optional Diffusers or video runtime not installed")

    from rastermoves.video_generation import VideoGenerationOptions, _encode_frames, _inference_kwargs

    torch.set_num_threads(2)
    torch.manual_seed(17)
    transformer = CogVideoXTransformer3DModel(
        num_attention_heads=2, attention_head_dim=16, in_channels=4, out_channels=4,
        time_embed_dim=32, text_embed_dim=32, num_layers=1, sample_width=20,
        sample_height=16, sample_frames=13, max_text_seq_length=8,
    )
    vae = AutoencoderKLCogVideoX(block_out_channels=(8, 8, 8, 8), layers_per_block=1,
                                norm_num_groups=4, latent_channels=4, sample_height=128, sample_width=128)
    pipe = CogVideoXPipeline(tokenizer=None, text_encoder=None, vae=vae, transformer=transformer,
                             scheduler=CogVideoXDDIMScheduler())
    pipe.set_progress_bar_config(disable=True)
    options = VideoGenerationOptions(model="cogvideox-2b", prompt="Synthetic", width=128, height=128,
                                     frames=9, steps=2, guidance=1).validate()
    steps_seen = []

    def callback(_pipe, step, _timestep, fields):
        steps_seen.append(step)
        return fields

    kwargs = _inference_kwargs(options, None, torch.Generator().manual_seed(options.seed), callback)
    # Frozen prompt embeddings let the real video stack run without T5-XXL weights.
    kwargs.update(prompt=None, prompt_embeds=torch.randn(1, 8, 32))
    with torch.inference_mode():
        frames = pipe(**kwargs).frames[0]
    assert steps_seen == [0, 1]
    output = tmp_path / "synthetic.mp4"
    _encode_frames(frames, output, options, None, lambda: None)
    with av.open(str(output)) as reader:
        stream = reader.streams.video[0]
        assert (stream.width, stream.height, stream.average_rate) == (128, 128, 8)
        assert len(list(reader.decode(stream))) == 9
