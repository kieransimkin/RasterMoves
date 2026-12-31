"""Pinned SD-Turbo whole-field or detail inference, native model config untouched."""

from __future__ import annotations

import gc
import hashlib
import math

from PIL import Image

from ..errors import UpscaleError
from ..native_checker_receipt import native_checker_report
from .diffusers_backend import select_device
from .overscan_turbo import identity


class NativeTurbo:
    """Explicit new-run provider. Uses published native metadata with no overrides."""

    def __init__(self, root, *, device, offload, prompt, prompt_weight, progress=None):
        self.inventory = identity(root, progress)
        import torch
        from diffusers import StableDiffusionImg2ImgPipeline

        self.torch = torch
        self.device, self.precision = select_device(torch, device, "fp16")
        if not self.device.startswith("cuda") or offload not in {
            "model",
            "sequential",
            "none",
        }:
            raise UpscaleError("Explicit CUDA SD-Turbo and valid offload required.")
        self.offload = offload
        self.prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        self.prompt_weight = prompt_weight
        self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            str(root),
            variant="fp16",
            torch_dtype=torch.float16,
            local_files_only=True,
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
            empty = self.pipe.encode_prompt(
                "",
                device=self.device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=False,
            )[0]
            positive = self.pipe.encode_prompt(
                prompt,
                device=self.device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=False,
            )[0]
            self.embeds = empty.lerp(positive, prompt_weight)

    def predict(self, image, *, seed, strength=0.5, steps=2):
        if image.mode != "RGB" or image.width % 8 or image.height % 8:
            raise UpscaleError("SD-Turbo requires actual RGB dimensions divisible by 8.")
        expected = int(steps * strength)
        if expected < 1:
            raise UpscaleError("Explicit Turbo recipe needs at least one actual native step.")
        actual = []

        def callback(_pipe, _step, timestep, values):
            actual.append(float(timestep.item() if hasattr(timestep, "item") else timestep))
            return values

        with self.torch.inference_mode():
            result = self.pipe(
                prompt_embeds=self.embeds,
                image=image,
                strength=strength,
                num_inference_steps=steps,
                guidance_scale=0.0,
                generator=self.torch.Generator(device="cpu").manual_seed(seed),
                callback_on_step_end=callback,
                output_type="pil",
            )
        checker = native_checker_report(self.pipe, result)
        if (
            len(actual) != expected
            or not all(math.isfinite(x) for x in actual)
            or any(a <= b for a, b in zip(actual, actual[1:]))
            or (steps == 2 and strength == 0.5 and actual != [499.0])
        ):
            raise UpscaleError("Native SD-Turbo denoising callbacks differ from planned recipe.")
        out = result.images[0]
        if not isinstance(out, Image.Image) or out.size != image.size or out.mode != "RGB":
            raise UpscaleError("Native SD-Turbo returned invalid actual geometry.")
        return out, {
            "kind": "sd-turbo-img2img-native",
            "native_config": "published-unchanged",
            "model": self.inventory,
            "prompt_sha256": self.prompt_sha256,
            "prompt_weight": self.prompt_weight,
            "device": self.device,
            "precision": self.precision,
            "offload": self.offload,
            "executed_denoising_steps": expected,
            "timesteps": actual,
            "configured_steps": steps,
            "strength": strength,
            "guidance": 0.0,
            **checker,
        }

    def close(self):
        self.embeds = None
        self.pipe = None
        gc.collect()
        with self.torch.cuda.device(self.device):
            self.torch.cuda.empty_cache()
