"""Exact local SD-Turbo img2img detail stage, independent of SD1.5 ControlNet."""
from __future__ import annotations

import gc
import json
from pathlib import Path
from PIL import Image
from ..downloads import sha256_file
from ..errors import UpscaleError
from .diffusers_backend import select_device, runtime_versions

REPO = "stabilityai/sd-turbo"
REVISION = "b261bac6fd2cf515557d5d0707481eafa0485ec2"
# The validated published FP16 snapshot; no model-family or checkpoint fallback.
FILES = {
    "model_index.json": "679fe7c2a03a419a046f4330bb2e32570d96e7a6da51b7df147d4a87bc7f775c",
    "scheduler/scheduler_config.json": "5599066c725fc2747a201fa3165ad7c8c3de3be629ce325451752e8f94c0d1ae",
    "text_encoder/config.json": "9f6935d3d41bf8ce49b1d7ed912b29e770649d1aa3f3972215284f9397cd97d2",
    "text_encoder/model.fp16.safetensors": "bc1827c465450322616f06dea41596eac7d493f4e95904dcb51f0fc745c4e13f",
    "tokenizer/merges.txt": "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
    "tokenizer/special_tokens_map.json": "c2d0fb8b86ad86b1f46134d4a5f93fd1e688c932a78efc8d149087c33a53ad06",
    "tokenizer/tokenizer_config.json": "516314ccab66918d7cb647480ac27abd3520d14e1e5825aac99f50c851c16071",
    "tokenizer/vocab.json": "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
    "unet/config.json": "ca09d494527ebe13343006e22b4468d45bf12aa34e76cf03639b6dbba1fb5c6d",
    "unet/diffusion_pytorch_model.fp16.safetensors": "40ec400881e27d1376c7c95c5bd495f407b33756e80eb6365e301c33a07af6e5",
    "vae/config.json": "699a58ef7ecf3bffa201a507a3eaa3eed7efabab457ac547bf82df798b52a9be",
    "vae/diffusion_pytorch_model.fp16.safetensors": "3e4c08995484ee61270175e9e7a072b66a6e4eeb5f0c266667fe1f45b90daf9a",
}


def identity(root: Path, progress=None) -> dict:
    """Verify every exact file; local-only, no remote code or downloads."""
    root = Path(root).expanduser()
    records = []
    for index, (name, expected) in enumerate(FILES.items(), 1):
        path = root / name
        if progress:
            progress(f"Verify SD-Turbo component {index}/{len(FILES)}")
        if not path.is_file() or sha256_file(path) != expected:
            raise UpscaleError(f"SD-Turbo {REVISION}: missing or mismatched pinned file {name}.")
        records.append({"filename": name, "sha256": expected, "size": path.stat().st_size})
    config = json.loads((root / "unet/config.json").read_text(encoding="utf-8"))
    if config.get("cross_attention_dim") != 1024 or config.get("in_channels") != 4:
        raise UpscaleError("SD-Turbo requires its pinned SD2.1 UNet, not SD1.5 or SDXL.")
    return {"repo_id": REPO, "revision": REVISION, "variant": "fp16", "files": records,
            "runtime_versions": runtime_versions()}


class TurboDetail:
    """Own the verified SD-Turbo pipeline for a limited batch of same-size tiles."""
    def __init__(self, root: Path, *, device: str, offload: str, prompt: str,
                 prompt_weight: float, progress=None):
        self.inventory = identity(root, progress)
        import torch
        from diffusers import StableDiffusionImg2ImgPipeline
        self.torch = torch
        self.device, self.precision = select_device(torch, device, "fp16")
        if not self.device.startswith("cuda") or offload not in {"model", "sequential", "none"}:
            raise UpscaleError("SD-Turbo detail requires explicit CUDA with model/sequential/none offload.")
        self.offload = offload
        # Explicit class and exact metadata/weights: never supply safety_checker=None.
        self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            str(root), variant="fp16", torch_dtype=torch.float16, local_files_only=True,
            use_safetensors=True,
        )
        index = int(self.device.split(":")[1])
        if offload == "model":
            self.pipe.enable_model_cpu_offload(gpu_id=index)
        elif offload == "sequential":
            self.pipe.enable_sequential_cpu_offload(gpu_id=index)
        else:
            self.pipe.to(self.device)
        self.pipe.enable_vae_tiling()
        self.pipe.set_progress_bar_config(disable=True)
        with torch.inference_mode():
            empty = self.pipe.encode_prompt("", device=self.device, num_images_per_prompt=1,
                                            do_classifier_free_guidance=False)[0]
            positive = self.pipe.encode_prompt(prompt, device=self.device, num_images_per_prompt=1,
                                               do_classifier_free_guidance=False)[0]
            self.embeds = empty.lerp(positive, prompt_weight)

    def predict(self, image: Image.Image, *, seed: int) -> tuple[Image.Image, dict]:
        if image.mode != "RGB" or image.width % 8 or image.height % 8:
            raise UpscaleError("SD-Turbo tile must be opaque RGB and multiples of 8.")
        steps = []

        def callback(_pipe, _step, timestep, values):
            steps.append(float(timestep.item() if hasattr(timestep, "item") else timestep))
            return values

        with self.torch.inference_mode():
            result = self.pipe(
                prompt_embeds=self.embeds, image=image, strength=0.5, num_inference_steps=2,
                guidance_scale=0.0, generator=self.torch.Generator(device="cpu").manual_seed(seed),
                callback_on_step_end=callback, output_type="pil",
            )
        if any(getattr(result, "nsfw_content_detected", None) or []):
            raise UpscaleError("The SD-Turbo pipeline safety checker flagged a tile.")
        if steps != [499.0]:
            raise UpscaleError(f"SD-Turbo native timestep differs from the validated schedule: {steps}.")
        out = result.images[0]
        if not isinstance(out, Image.Image) or out.size != image.size or out.mode != "RGB":
            raise UpscaleError("SD-Turbo returned invalid tile geometry/mode.")
        return out, {"kind": "sd-turbo-img2img-native", "model": self.inventory,
                     "device": self.device, "precision": self.precision, "offload": self.offload,
                     "executed_denoising_steps": 1, "timesteps": steps, "configured_steps": 2,
                     "strength": 0.5, "guidance": 0.0,
                     "safety_checker_present": getattr(self.pipe, "safety_checker", None) is not None,
                     "safety_flagged": False}

    def close(self):
        self.embeds = None
        self.pipe = None
        gc.collect()
        with self.torch.cuda.device(self.device):
            self.torch.cuda.empty_cache()
