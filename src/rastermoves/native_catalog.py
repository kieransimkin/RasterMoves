"""Image-only stable-diffusion.cpp recipes and model-specific deployment guidance.

The upstream API contract used here is bb5af6a8ae0eb55b76586a1b0874e11dfdd701b3.
The VRAM descriptions are starting targets, not RasterMoves benchmarks.
"""
from dataclasses import dataclass
from .flux import (FLUX_MODELS, FLUX_MODEL, KONTEXT_MODEL, SCHNELL_MODEL,
                   KLEIN_4B, KLEIN_9B, KLEIN_BASE_4B, KLEIN_BASE_9B, KLEIN_KV, flux_spec)

UPSTREAM = "https://github.com/leejet/stable-diffusion.cpp"
UPSTREAM_COMMIT = "bb5af6a8ae0eb55b76586a1b0874e11dfdd701b3"


@dataclass(frozen=True)
class Asset:
    flag: str
    repo: str
    filename: str
    # Local filenames are explicit; the downloader never picks a different variant.
    local: str | None = None
    revision: str | None = None
    sha256: str | None = None
    edit_only: bool = False

    @property
    def local_name(self):
        return self.local or self.filename.rsplit('/', 1)[-1]


@dataclass(frozen=True)
class Model:
    id: str
    label: str
    modes: tuple[str, ...]
    strengths: str
    weaknesses: str
    hardware: str
    assets: tuple[Asset, ...] = ()
    steps: int = 30
    guidance: float = 7.5
    resolution: int = 1024
    multiple: int = 16
    reference: bool = False
    negative: bool = True
    fixed_guidance: bool = False
    extra: tuple[str, ...] = ()
    source: str = ""
    flux_guidance: bool = False
    # For models whose component names vary with distribution, local files are
    # accepted only at these precise slots; the recipe is not a filename guess.
    local_only: bool = False

    def describe(self):
        return (f"{self.label}\nStrengths: {self.strengths}\nLimitations: {self.weaknesses}\n"
                f"Hardware (estimated starting target): {self.hardware}\n"
                f"Default: {self.resolution} px, {self.steps} steps, guidance {self.guidance:g}.")


def A(flag, repo, file, **kw):
    return Asset(flag, repo, file, **kw)


def link(doc):
    return f"{UPSTREAM}/blob/{UPSTREAM_COMMIT}/docs/models/{doc}.md"


# Shared encoders are downloaded once into the Hub cache, even across recipes.
# The T5/Qwen GGUF files are conditioning components, never selectable models.
FLUX_VAE = A("--vae", "black-forest-labs/FLUX.1-schnell", "ae.safetensors", local="flux1-ae.safetensors")
FLUX_CLIP = A("--clip_l", "comfyanonymous/flux_text_encoders", "clip_l.safetensors")
FLUX_T5 = A("--t5xxl", "comfyanonymous/flux_text_encoders", "t5xxl_fp16.safetensors")
FLUX_AUX = (FLUX_VAE, FLUX_CLIP, FLUX_T5)
FLUX2_VAE = A("--vae", "black-forest-labs/FLUX.2-dev", "ae.safetensors", local="flux2-ae.safetensors")
QWEN4 = A("--llm", "unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf")
QWEN8 = A("--llm", "unsloth/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf")
QWEN4_INST = A("--llm", "unsloth/Qwen3-4B-Instruct-2507-GGUF", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
QWEN_VL4 = A("--llm", "Qwen/Qwen3-VL-4B-Instruct-GGUF", "Qwen3VL-4B-Instruct-Q4_K_M.gguf")
# Qwen's published file is uppercase VL; keep the recipe's actual name.
QWEN_VL8 = A("--llm", "Qwen/Qwen3-VL-8B-Instruct-GGUF", "Qwen3VL-8B-Instruct-Q4_K_M.gguf")
QWEN_VL8_VISION = A("--llm_vision", "Qwen/Qwen3-VL-8B-Instruct-GGUF", "mmproj-Qwen3VL-8B-Instruct-F16.gguf", edit_only=True)
QWEN25 = A("--llm", "mradermacher/Qwen2.5-VL-7B-Instruct-GGUF", "Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf")
QWEN25_EDIT = A("--llm", "Comfy-Org/Qwen-Image_ComfyUI", "split_files/text_encoders/qwen_2.5_vl_7b.safetensors")
QWEN_VAE = A("--vae", "Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors")
QWEN21_VAE = A("--vae", "Comfy-Org/Qwen-Image-2.1", "vae/qwen_image_2.1_vae_bf16.safetensors")
MOSS_AUX = (A("--llm", "unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf"),
            A("--tokenizer", "OpenMOSS-Team/MOSS-Image-Base", "tokenizer/tokenizer.json", local="moss-tokenizer.json"),
            A("--vae", "Comfy-Org/MOSS-Image", "vae/flux2-vae.safetensors"))
SD3_AUX = (A("--clip_l", "Comfy-Org/stable-diffusion-3.5-fp8", "text_encoders/clip_l.safetensors"),
           A("--clip_g", "Comfy-Org/stable-diffusion-3.5-fp8", "text_encoders/clip_g.safetensors"),
           A("--t5xxl", "Comfy-Org/stable-diffusion-3.5-fp8", "text_encoders/t5xxl_fp16.safetensors"))
G = ("generate",)
GE = ("generate", "edit")
E = ("edit",)
R = ("repaint",)

# Native alternatives for existing models. Dedicated SD inpainting and the
# existing SD LoRA route stay on Diffusers unless explicitly extended later.
NATIVE = {
    "sd15": Model("sd15", "Stable Diffusion 1.5", GE,
        "Small, fast, enormous checkpoint and LoRA ecosystem.",
        "Lower native resolution and weaker text rendering; native backend does not include Diffusers' SD1.5 safety checker.",
        "4–8 GB; start at 512 px.",
        (A("--model", "stable-diffusion-v1-5/stable-diffusion-v1-5", "v1-5-pruned-emaonly.safetensors",
           revision="f03de327dd89b501a01da37fc5240cf4fdba85a1", sha256="6ce0161689b3853acaa03779ec93eafe75a02f4ced659bee03f50797806fa2fa"),),
        resolution=512, multiple=8, source=link("sd")),
    "sdxl": Model("sdxl", "Stable Diffusion XL", GE,
        "Mature 1024 px ecosystem, good detail and style range.", "Slower than distilled models; text and complex instructions can fail.",
        "8–12 GB; auto-fit or CPU weight residency on 8 GB.",
        (A("--model", "stabilityai/stable-diffusion-xl-base-1.0", "sd_xl_base_1.0.safetensors"),), multiple=8, source=link("sd")),
}
FLUX_HINTS = {
    FLUX_MODEL: ("Good prompt adherence and photorealism.", "Large transformer; many steps and T5 overhead.", "12–16 GB preferred; 8 GB needs aggressive offload."),
    KONTEXT_MODEL: ("Instruction-based edits and reference consistency.", "Can alter unrequested details; no exact mask preservation.", "12–16 GB preferred; 8 GB with offload."),
    SCHNELL_MODEL: ("Four-step, permissively licensed generation.", "Less fine control than Dev and still a large transformer.", "8–16 GB with offload."),
    KLEIN_4B: ("Fast four-step generation and reference editing.", "Less detail and fidelity than 9B in demanding scenes.", "8 GB with Q5/Q4 encoder and auto-fit."),
    KLEIN_9B: ("Better detail and reference consistency than 4B.", "Larger text encoder and greater memory use.", "12–16 GB preferred; 8 GB offload."),
    KLEIN_BASE_4B: ("Greater sampling and creative control than distilled 4B.", "Many more steps.", "8–12 GB with offload."),
    KLEIN_BASE_9B: ("Flexible high-quality reference generation.", "Long sampling and heavy encoders.", "12–16 GB; substantial RAM."),
    KLEIN_KV: ("Reference KV caching can reduce repeated reference computation.", "Native CLI KV recipe is not qualified; use existing Diffusers pipeline.", "12–16 GB; more RAM for multiple references."),
}
for mid in FLUX_MODELS:
    spec = flux_spec(mid)
    if mid == KLEIN_KV:  # do not substitute an ordinary Klein model for KV
        continue
    klein = mid in (KLEIN_4B, KLEIN_9B, KLEIN_BASE_4B, KLEIN_BASE_9B)
    reference = klein or mid == KONTEXT_MODEL
    strengths, weaknesses, hardware = FLUX_HINTS[mid]
    NATIVE[mid] = Model(mid, spec.label, E if mid == KONTEXT_MODEL else GE,
                        strengths, weaknesses, hardware,
                        (FLUX2_VAE, QWEN4 if mid in (KLEIN_4B, KLEIN_BASE_4B) else QWEN8) if klein else FLUX_AUX,
                        steps=spec.steps, guidance=spec.guidance, reference=reference,
                        negative=mid not in (SCHNELL_MODEL, KLEIN_4B, KLEIN_9B),
                        fixed_guidance=mid in (SCHNELL_MODEL, KLEIN_4B, KLEIN_9B),
                        flux_guidance=not klein, source=link("flux2" if klein else "kontext" if mid == KONTEXT_MODEL else "flux"))


def add(mid, label, modes, strengths, weaknesses, hardware, assets, **kw):
    NATIVE[mid] = Model(mid, label, modes, strengths, weaknesses, hardware, tuple(assets), **kw)


add("sd-turbo", "SD-Turbo · SD 2.1 distilled", GE,
    "Fast 512 px text-to-image and img2img previews in one to four steps.",
    "Less detailed and weaker prompt adherence than newer models; no negative prompts or SD1.5/SDXL LoRAs.",
    "4–8 GB VRAM starting target with native automatic fitting; larger images need more memory.",
    (A("--model", "stabilityai/sd-turbo", "sd_turbo.safetensors",
       sha256="3f067a1b943cf162f2b8f8588f6cf5824bd5b4c7d1d88d87164b9ca123616549"),),
    steps=2, guidance=1, resolution=512, multiple=8, negative=False, fixed_guidance=True,
    extra=("--prediction", "eps"), source="https://huggingface.co/stabilityai/sd-turbo")

add("z-image-turbo", "Z-Image Turbo · Q4_K", G,
    "Eight-step photorealistic generation, good prompt adherence and text.", "Less flexible than Base; native recipe is generation only.",
    "8 GB starting target; 12–16 GB more headroom.",
    (A("--diffusion-model", "leejet/Z-Image-Turbo-GGUF", "z_image_turbo-Q4_K.gguf"), FLUX_VAE, QWEN4_INST),
    steps=8, guidance=1, fixed_guidance=True, negative=False, source=link("z_image"))
add("z-image-base", "Z-Image Base · Q4_K_M", G,
    "More flexible, diverse sampling and negative prompts.", "Slower than Turbo; native recipe is generation only.",
    "8–12 GB with offload; 16 GB gives more headroom.",
    (A("--diffusion-model", "unsloth/Z-Image-GGUF", "z-image-Q4_K_M.gguf"), FLUX_VAE, QWEN4_INST),
    guidance=5, source=link("z_image"))
for variant in ("base", "sft"):
    add(f"moss-image-{variant}", f"MOSS-Image {variant.upper()} · INT8", G,
        "Detailed text rendering, graphic design and composition.",
        "Heavy 9B conditioning encoder; specialist layout and HQ editing inputs not wired in this recipe.",
        "8–16 GB with native offload; 16–32 GB system RAM or more.",
        (A("--diffusion-model", "Comfy-Org/MOSS-Image", f"diffusion_models/moss_image_{variant}_int8_convrot.safetensors"), *MOSS_AUX),
        steps=20, guidance=3, source=link("moss_image"))
for base in (False, True):
    suffix = "-base" if base else ""
    # Exact official filename, with native runtime quantization below. Local
    # Q4 weights can be provided only through the documented custom recipe path.
    add(f"flux3-image-klein{suffix}", f"FLUX.3 Image Klein{' Base' if base else ''}", GE,
        "Reference-aware editing, typography and strong visual consistency.",
        "New architecture; multi-reference and layout-box controls are not exposed by this single-image wizard.",
        "12–16 GB preferred; 8 GB may require substantial CPU offload.",
        (A("--diffusion-model", f"leejet/flux-3-image-klein{suffix}-GGUF", f"flux3-image-klein{suffix}-Q4_K.gguf"), QWEN_VL4, FLUX2_VAE),
        steps=20 if base else 16, guidance=3.5 if base else 1, reference=True,
        negative=base, fixed_guidance=not base, source=link("flux3"))
add("qwen-image-2-1", "Qwen-Image 2.1 · INT8", GE,
    "Typography, instruction edits and RGBA output.", "Vision encoder is large; editing needs a matching vision projector.",
    "12–16 GB preferred; 8 GB requires significant offload.",
    (A("--diffusion-model", "Comfy-Org/Qwen-Image-2.1", "diffusion_models/qwen_image_2.1_int8_convrot.safetensors"), QWEN21_VAE, QWEN_VL8, QWEN_VL8_VISION),
    steps=20, guidance=6, reference=True, source=link("qwen_image_2.1"))
add("qwen-image-2512", "Qwen-Image 2512 · Q4_K_M", G,
    "Strong text rendering, realism and complex compositions.", "20B transformer; slow and RAM-heavy below 16 GB.",
    "16 GB recommended; 32 GB system RAM or more; 8 GB not recommended.",
    (A("--diffusion-model", "unsloth/Qwen-Image-2512-GGUF", "qwen-image-2512-Q4_K_M.gguf"), QWEN_VAE, QWEN25),
    steps=30, guidance=2.5, extra=("--flow-shift", "3"), source=link("qwen_image"))
add("qwen-image-edit-2511", "Qwen-Image-Edit 2511 · Q4_K_M", E,
    "Instruction editing with subject and identity consistency.", "Large 20B transformer and vision encoder, no precise mask guarantee.",
    "16 GB recommended, 32 GB or more RAM; heavy offload on smaller cards.",
    (A("--diffusion-model", "unsloth/Qwen-Image-Edit-2511-GGUF", "qwen-image-edit-2511-Q4_K_M.gguf"), QWEN_VAE, QWEN25_EDIT),
    steps=30, guidance=2.5, reference=True, extra=("--model-args", "qwen_image_zero_cond_t=true", "--flow-shift", "3"), source=link("qwen_image_edit"))
add("sd35-medium", "Stable Diffusion 3.5 Medium", G,
    "Efficient general-purpose generation and composition.", "Three encoders increase memory; community support less mature than SDXL.",
    "8–12 GB with offload, more RAM for T5.",
    (A("--model", "stabilityai/stable-diffusion-3.5-medium", "sd3.5_medium.safetensors"), *SD3_AUX),
    steps=30, guidance=4.5, multiple=16, source=link("sd3"))
add("sd35-large-turbo", "Stable Diffusion 3.5 Large Turbo", G,
    "Four-step generation and strong prompt adherence.", "Large transformer and three encoders; distilled guidance is fixed.",
    "12–16 GB with offload; 8 GB may be slow.",
    (A("--model", "stabilityai/stable-diffusion-3.5-large-turbo", "sd3.5_large_turbo.safetensors"), *SD3_AUX),
    steps=4, guidance=1, fixed_guidance=True, negative=False, extra=("--type", "q4_0"), source=link("sd3"))
add("pixart-sigma", "PixArt Sigma XL/2 1024", G,
    "Efficient high-resolution composition and low denoiser memory.", "T5 encoder dominates memory; generation only.",
    "8 GB with offload; 12–16 GB comfortable target.",
    (A("--diffusion-model", "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS", "transformer/diffusion_pytorch_model.safetensors", local="pixart-sigma.safetensors"),
     A("--vae", "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS", "vae/diffusion_pytorch_model.safetensors", local="pixart-sigma-vae.safetensors"), FLUX_T5),
    steps=20, guidance=4.5, source=link("pixart"))
add("iris-3b", "Iris-3B", G,
    "Pixel-space image generation without a VAE.", "Large pixel tensors and newer, less-tested ecosystem; short captions.",
    "8–12 GB starting target at moderate resolutions; 16 GB more headroom.",
    (A("--diffusion-model", "speridlabs/iris-3b", "model.safetensors", local="iris-3b.safetensors"), QWEN_VL4),
    steps=20, guidance=3, source=link("iris"))
add("flux1-fill-dev", "FLUX.1 Fill Dev", R,
    "Dedicated high-quality masked inpainting, strong contextual completion.", "Large model, slower than SD inpainting; FLUX licence terms apply.",
    "12–16 GB recommended with quantized weights; 8 GB heavy offload.",
    (A("--diffusion-model", "YarvixPA/FLUX.1-Fill-dev-GGUF", "flux1-fill-dev-Q4_K_S.gguf"), *FLUX_AUX),
    steps=30, guidance=30, flux_guidance=True, negative=False, source=link("flux"))
add("instruct-pix2pix", "InstructPix2Pix · SD1.5", E,
    "Lightweight instruction-based image edits.", "Older model, limited high-resolution fidelity and identity consistency.",
    "4–8 GB; 512 px starting target.",
    (A("--model", "timbrooks/instruct-pix2pix", "instruct-pix2pix-00-22000.safetensors", local="instruct-pix2pix.safetensors"),),
    steps=10, guidance=7.5, resolution=512, multiple=8, reference=True,
    extra=("--img-cfg-scale", "1.5"), source=f"{UPSTREAM}/blob/{UPSTREAM_COMMIT}/docs/guides/edit.md", local_only=True)

for steps in (2, 4, 8):
    add(f"sdxl-lightning-{steps}step", f"SDXL Lightning · {steps} steps", G,
        "Very fast 1024 px generation, useful for iterative visual design.",
        "Fixed distilled schedule and guidance; less flexible than SDXL Base.",
        "8 GB with auto-fit; 12 GB gives more room for full-resolution sampling.",
        (A("--model", "ByteDance/SDXL-Lightning", f"sdxl_lightning_{steps}step.safetensors"),),
        steps=steps, guidance=1, multiple=8, fixed_guidance=True, negative=False,
        source="https://huggingface.co/ByteDance/SDXL-Lightning")

# These are descriptions for the already-present, non-native-qualified variants.
# New native-only IDs have their own recipe. No unsupported model is advertised
# as runnable simply because a file appears in a directory.
NATIVE_ONLY = tuple(mid for mid in NATIVE if mid not in ("sd15", "sdxl", *FLUX_MODELS))


def model_description(mid):
    if mid in NATIVE:
        return NATIVE[mid].describe()
    if mid in FLUX_HINTS:
        a, b, c = FLUX_HINTS[mid]
        return f"Strengths: {a}\nLimitations: {b}\nHardware (estimated): {c}"
    return "Custom checkpoint: capabilities depend on its base family and training."
