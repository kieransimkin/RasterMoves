# PyInstaller 6.22.3; freeze the tested installed wheel, never a copied private engine.
from pathlib import Path
import importlib.metadata
import os
import sys
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata

root = Path(SPECPATH).parent
generated = Path(os.environ["RASTERMOVES_DESKTOP_GENERATED"])
datas = [(str(generated / "_desktop_build.json"), "rastermoves"),
         (str(root / "LICENSE"), "licenses/rastermoves"),
         (str(root / "THIRD_PARTY_NOTICES.md"), "licenses/rastermoves")]
datas += [(str(generated / "licenses"), "licenses")]
datas += collect_data_files("rastermoves", includes=["models/*.json", "py.typed"])
# The released VibeFlow tray loads its APNG frames via importlib.resources.
datas += collect_data_files("danceflow_vibeflow", includes=["tray_assets/*.png"])
datas += collect_data_files("tkinterdnd2")
datas += collect_data_files("diffusers")
datas += collect_data_files("transformers")
datas += collect_data_files("av")
for distribution in importlib.metadata.distributions():
    name = distribution.metadata.get("Name")
    if name:
        datas += copy_metadata(name)
hidden = collect_submodules("rastermoves") + collect_submodules("spandrel") + collect_submodules("av")
hidden += collect_submodules("peft") + collect_submodules("gguf")
# Freeze the installed released dependency, not a vendored tray implementation.
hidden += collect_submodules("danceflow_vibeflow")
hidden += collect_submodules("socketio") + collect_submodules("engineio")
hidden += ["engineio.async_drivers.aiohttp"]
hidden += ["diffusers.pipelines.wan.pipeline_wan", "diffusers.pipelines.ltx.pipeline_ltx",
           "diffusers.pipelines.ltx.pipeline_ltx_image2video", "diffusers.pipelines.animatediff.pipeline_animatediff",
           "diffusers.models.transformers.transformer_wan", "diffusers.models.transformers.transformer_ltx",
           "diffusers.models.autoencoders.autoencoder_kl_wan", "diffusers.models.autoencoders.autoencoder_kl_ltx",
           "diffusers.models.unets.unet_motion_model", "diffusers.schedulers.scheduling_unipc_multistep",
           "transformers.models.umt5.modeling_umt5", "ftfy"]
hidden += ["diffusers.pipelines.stable_video_diffusion.pipeline_stable_video_diffusion",
           "diffusers.pipelines.deprecated.i2vgen_xl.pipeline_i2vgen_xl",
           "diffusers.models.unets.unet_spatio_temporal_condition", "diffusers.models.unets.unet_i2vgen_xl",
           "diffusers.models.autoencoders.autoencoder_kl_temporal_decoder"]
hidden += ["diffusers.pipelines.cogvideo.pipeline_cogvideox",
           "diffusers.models.transformers.cogvideox_transformer_3d",
           "diffusers.models.autoencoders.autoencoder_kl_cogvideox", "diffusers.schedulers.scheduling_ddim_cogvideox"]
hidden += ["diffusers.pipelines.flux.pipeline_flux", "diffusers.pipelines.flux.pipeline_flux_img2img",
           "diffusers.pipelines.flux.pipeline_flux_kontext",
           "diffusers.pipelines.flux2.pipeline_flux2_klein", "diffusers.pipelines.flux2.pipeline_flux2_klein_kv",
           "diffusers.models.transformers.transformer_flux2", "diffusers.models.autoencoders.autoencoder_kl_flux2",
           "transformers.models.qwen3.modeling_qwen3", "transformers.models.qwen2.tokenization_qwen2_fast",
           "diffusers.models.transformers.transformer_flux", "diffusers.quantizers.gguf.gguf_quantizer",
           "diffusers.quantizers.gguf.utils", "diffusers.hooks.group_offloading",
           "diffusers.schedulers.scheduling_flow_match_euler_discrete", "transformers.models.t5.modeling_t5",
           "transformers.models.t5.tokenization_t5", "transformers.models.t5.tokenization_t5_fast", "sentencepiece"]
hidden += ["diffusers.pipelines.z_image.pipeline_z_image", "diffusers.pipelines.z_image.pipeline_z_image_img2img",
           "diffusers.pipelines.z_image.pipeline_z_image_inpaint", "diffusers.models.transformers.transformer_z_image",
           "diffusers.pipelines.sana.pipeline_sana", "diffusers.pipelines.sana.pipeline_sana_sprint",
           "diffusers.models.transformers.sana_transformer", "diffusers.models.autoencoders.autoencoder_dc",
           "diffusers.schedulers.scheduling_scm", "transformers.models.gemma2.modeling_gemma2",
           "transformers.models.gemma.tokenization_gemma_fast"]
hidden += ["diffusers.pipelines.pixart_alpha.pipeline_pixart_alpha",
           "diffusers.pipelines.pixart_alpha.pipeline_pixart_sigma",
           "diffusers.models.transformers.pixart_transformer_2d",
           "diffusers.schedulers.scheduling_dpmsolver_multistep", "diffusers.schedulers.scheduling_ddpm"]
hidden += ["diffusers.loaders.lora_pipeline", "diffusers.loaders.lora_base", "diffusers.loaders.peft",
           "diffusers.loaders.ip_adapter", "cv2",
           "diffusers.pipelines.controlnet.pipeline_controlnet",
           "diffusers.pipelines.controlnet.pipeline_controlnet_img2img",
           "diffusers.pipelines.controlnet.pipeline_controlnet_inpaint",
           "diffusers.pipelines.controlnet.pipeline_controlnet_sd_xl",
           "diffusers.pipelines.controlnet.pipeline_controlnet_sd_xl_img2img",
           "diffusers.pipelines.controlnet.pipeline_controlnet_inpaint_sd_xl",
           "diffusers.models.controlnets.multicontrolnet",
           "diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion",
           "diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_img2img",
           "diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_inpaint",
           "diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl",
           "diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl_img2img",
           "diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl_inpaint",
           "diffusers.loaders.single_file", "diffusers.loaders.single_file_utils",
           "diffusers.pipelines.stable_diffusion.safety_checker",
           "diffusers.schedulers.scheduling_pndm",
           "diffusers.models.controlnets.controlnet", "diffusers.models.autoencoders.autoencoder_kl",
           "diffusers.models.unets.unet_2d_condition", "diffusers.schedulers.scheduling_ddim",
           "diffusers.schedulers.scheduling_euler_discrete", "transformers.models.clip.modeling_clip",
           "transformers.models.clip.image_processing_clip",
           "transformers.models.clip.tokenization_clip", "transformers.models.clip.tokenization_clip_fast",
           "onnxruntime", "gdown", "tkinterdnd2", "PIL.ImageTk", "PIL._imagingtk", "PIL._tkinter_finder"]
binaries = collect_dynamic_libs("onnxruntime")
# Torchvision 0.29 loads _C_stable by filename; the upstream hook still names _C.
# Include its native libraries at their original paths, including stable-ABI PYDs.
binaries += collect_dynamic_libs("torchvision", search_patterns=["*.dll", "*.pyd", "*.so", "*.dylib"])
binaries += collect_dynamic_libs("av", search_patterns=["*.dll", "*.pyd", "*.so", "*.so.*", "*.dylib"])
if sys.platform == "win32":
    for name in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "concrt140.dll"):
        library = Path(os.environ["WINDIR"]) / "System32" / name
        if library.is_file():
            binaries.append((str(library), "."))
a = Analysis([str(root / "packaging/frozen_main.py")], pathex=[], binaries=binaries, datas=datas,
             hiddenimports=hidden, hookspath=[str(root / "packaging/hooks")],
             runtime_hooks=[str(root / "packaging/hooks/rthook-rastermoves-cuda.py")],
             excludes=["pytest", "IPython", "tensorflow", "jax", "flax"], noarchive=False)
pyz = PYZ(a.pure)
icon = generated / ("RasterMoves.icns" if sys.platform == "darwin" else "RasterMoves.ico")
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="RasterMoves", debug=False,
          strip=False, upx=False, console=sys.platform.startswith("linux"),
          icon=str(icon) if sys.platform in {"darwin", "win32"} else None,
          codesign_identity=os.environ.get("MACOS_APPLICATION_IDENTITY") or None,
          entitlements_file=str(root / "packaging/macos.entitlements.plist") if sys.platform == "darwin" else None)
executables = [exe]
if sys.platform == "win32":
    cli = EXE(pyz, a.scripts, [], exclude_binaries=True, name="RasterMovesCLI",
              debug=False, strip=False, upx=False, console=True, icon=str(icon))
    executables.append(cli)
coll = COLLECT(*executables, a.binaries, a.datas, strip=False, upx=False, name="RasterMoves")
if sys.platform == "darwin":
    app = BUNDLE(coll, name="RasterMoves.app", icon=str(icon),
                 bundle_identifier="uk.co.kieransimkin.RasterMoves",
                 codesign_identity=os.environ.get("MACOS_APPLICATION_IDENTITY") or None,
                 entitlements_file=str(root / "packaging/macos.entitlements.plist"),
                 info_plist={"CFBundleShortVersionString": importlib.metadata.version("rastermoves"),
                             "CFBundleVersion": importlib.metadata.version("rastermoves"),
                             "LSMinimumSystemVersion": "14.0",
                             "NSHighResolutionCapable": True})
