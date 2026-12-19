"""Native desktop bootstrap and bounded installer acceptance checks.

The image/model engines remain in pipeline.py, downloads.py and gui.py.
"""
from __future__ import annotations

import argparse
from importlib import resources
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
import time

from platformdirs import user_config_path

from . import __version__


def build_info() -> dict | None:
    path = resources.files("rastermoves").joinpath("_desktop_build.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def settings_path() -> Path:
    return Path(user_config_path("rastermoves")) / "desktop.json"


def select_project(root, *, config: Path | None = None) -> Path | None:
    """Choose user-owned storage; never put weights in Program Files or an AppImage."""
    from tkinter import filedialog, messagebox
    from .paths import cache_dir
    from .network import atomic_json
    config = config or settings_path()
    try:
        previous = Path(json.loads(config.read_text(encoding="utf-8"))["project_dir"])
        if previous.is_dir():
            cache_dir(previous / "models")
            return previous
    except (OSError, ValueError, KeyError, TypeError):
        pass
    root.withdraw()
    while True:
        selected = filedialog.askdirectory(parent=root, title="Choose a project folder for model downloads")
        if not selected:
            return None
        project = Path(selected).expanduser().resolve()
        try:
            cache_dir(project / "models")
        except OSError as exc:
            messagebox.showerror("RasterMoves", f"Cannot use this project folder: {exc}", parent=root)
            continue
        try:
            atomic_json(config, {"project_dir": str(project)})
        except OSError:
            pass  # The chosen project remains usable when preferences are read-only.
        root.deiconify()
        return project


def _video_frames(path):
    import av
    with av.open(str(path)) as container:
        return [(frame.pts * frame.time_base, frame.width, frame.height)
                for frame in container.decode(video=0)]


def _audio_packets(path):
    import av
    import hashlib
    with av.open(str(path)) as container:
        return [(packet.pts * packet.time_base, hashlib.sha256(bytes(packet)).hexdigest())
                for packet in container.demux(audio=0) if packet.size]


def _image_to_video_wizard_probe(root, project, source):
    from tkinter import ttk

    from .video_generation import IMAGE_VIDEO_MODELS
    from .wizard import WorkflowWizard

    wizard = WorkflowWizard(root, project_dir=project, input_path=source)
    button = next(widget for widget in wizard.frame.winfo_children()
                  if isinstance(widget, ttk.Button) and widget.cget("text") == "Animate an image")
    button.invoke()
    root.update()
    dialog = root.grab_current()
    assert dialog is not None and dialog.winfo_viewable()
    assert dialog.title() == "RasterMoves · Animate an image"
    form, = dialog.winfo_children()
    picker, = (widget for widget in form.winfo_children() if isinstance(widget, ttk.Combobox))
    assert tuple(picker.cget("values")) == IMAGE_VIDEO_MODELS and picker.get() == "svd"
    return list(IMAGE_VIDEO_MODELS)


def _video_probe(project, models, registry):
    from fractions import Fraction
    import av
    from PIL import Image
    from .downloads import sha256_file
    from .pipeline import DEFAULT_MODEL, Upscaler
    from .video import poster, upscale_video
    source, destination = project / "synthetic-video.mp4", project / "native-video.mp4"
    with av.open(str(source), "w") as writer:
        video = writer.add_stream("libx264", rate=60)
        video.width, video.height = 48, 36
        video.codec_context.time_base = Fraction(1, 60)
        video.options = {"tune": "zerolatency"}
        audio = writer.add_stream("aac", rate=48000)
        silence = av.AudioFrame(format="fltp", layout="stereo", samples=4096)
        silence.sample_rate, silence.pts = 48000, 0
        for plane in silence.planes:
            plane.update(bytes(plane.buffer_size))
        for packet in [*audio.encode(silence), *audio.encode(None)]:
            writer.mux(packet)
        for index in range(4):
            frame = av.VideoFrame.from_image(Image.new("RGB", (48, 36), (index * 60, 40, 80)))
            frame.pts, frame.time_base = index, Fraction(1, 60)
            for packet in video.encode(frame):
                writer.mux(packet)
        for packet in video.encode(None):
            writer.mux(packet)
    before = sha256_file(source)
    with Upscaler(DEFAULT_MODEL, cache_dir=models, registry=registry, device="cpu", offline=True,
                  strict_checksums=True) as up:
        upscale_video(source, destination, up)
    frames, expected = _video_frames(destination), _video_frames(source)
    assert len(frames) == 4 and [f[0] for f in frames] == [f[0] for f in expected]
    assert all(f[1:] == (192, 144) for f in frames)
    assert _audio_packets(source) == _audio_packets(destination)
    assert sha256_file(source) == before
    with poster(destination) as image:
        assert image.size == (192, 144)
    return {"status": "passed", "frames": 4, "source_fps": 60, "dimensions": [192, 144],
            "timestamps_preserved": True, "audio_packets_preserved": True,
            "source_sha256": before, "output_sha256": sha256_file(destination)}


def self_test(project: Path, report: Path, *, gui=False, screenshot: Path | None = None,
              live_model=False) -> int:
    """Test the installed/frozen application without depending on a host Python."""
    result = {"version": __version__, "frozen": bool(getattr(sys, "frozen", False)),
              "platform": platform.system(), "architecture": platform.machine(),
              "build": build_info(), "status": "failed"}
    try:
        import certifi
        import numpy as np
        import torch  # Preload matching CUDA/cuDNN libraries before ONNX Runtime.
        import onnxruntime as ort
        import spandrel
        from PIL import Image, ImageDraw
        from .downloads import sha256_file
        from .pipeline import DEFAULT_MODEL, Upscaler
        from .registry import Registry
        project = project.resolve()
        models = project / "models"
        project.mkdir(parents=True, exist_ok=True)
        registry = Registry(models)
        result["model_manifests"] = len(registry.search())
        result["packages"] = {name: version(name) for name in (
            "rastermoves", "torch", "torchvision", "spandrel", "safetensors", "Pillow",
            "numpy", "huggingface-hub", "diffusers", "transformers", "accelerate", "peft", "gguf", "sentencepiece", "gdown", "tkinterdnd2", "av")}
        from danceflow_vibeflow import __version__ as vibeflow_version
        from danceflow_vibeflow.tray_icon import SIZES, load_frames
        assert version("danceflow-vibeflow") == vibeflow_version == "0.3.0"
        for size in SIZES:
            assert next(load_frames(size)).size == (size, size)
        result["packages"]["danceflow-vibeflow"] = vibeflow_version
        result["vibeflow_tray_assets"] = True
        result["torch_cuda"] = torch.version.cuda
        result["cuda_hardware_available"] = torch.cuda.is_available()
        result["mps_hardware_available"] = torch.backends.mps.is_available()
        result["onnx_providers"] = ort.get_available_providers()
        assert Path(certifi.where()).is_file(), "Bundled HTTPS certificates are missing"
        assert callable(spandrel.ModelLoader)
        assert torch.ones(2).sum().item() == 2
        assert np.zeros((2, 2)).sum() == 0
        from torchvision.ops import nms
        assert nms(torch.tensor([[0., 0., 2., 2.], [0., 0., 2., 2.]]),
                   torch.tensor([0.9, 0.8]), 0.5).tolist() == [0]
        result["torchvision_native_ops"] = True
        info = result["build"]
        if info:
            assert info["version"] == __version__ == version("rastermoves")
            if info["edition"] == "cuda":
                assert str(torch.version.cuda).startswith("13."), "Wrong CUDA runtime"
                assert "CUDAExecutionProvider" in result["onnx_providers"]
            elif platform.system() != "Darwin":
                assert torch.version.cuda is None, "CPU edition unexpectedly bundles CUDA"
        # Import the exact supported refinement families; no diffusion weights/downloads.
        from diffusers import (AutoencoderKL, ControlNetModel, DDIMScheduler,
                               StableDiffusionControlNetImg2ImgPipeline,
                               StableDiffusionXLControlNetImg2ImgPipeline)
        from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
        assert all(callable(cls) for cls in (AutoencoderKL, ControlNetModel, DDIMScheduler,
                   StableDiffusionControlNetImg2ImgPipeline, StableDiffusionXLControlNetImg2ImgPipeline,
                   CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer))
        result["refinement_imports"] = True
        import diffusers
        import peft
        from .diffusion import CLASSES, CONTROLNET_CLASSES
        from diffusers import FluxTransformer2DModel, GGUFQuantizationConfig
        from diffusers.hooks import apply_group_offloading
        from transformers import T5EncoderModel, T5TokenizerFast
        import gguf
        import sentencepiece
        assert all(callable(x) for x in (FluxTransformer2DModel, GGUFQuantizationConfig, apply_group_offloading,
                                         T5EncoderModel, T5TokenizerFast, gguf.GGUFReader,
                                         sentencepiece.SentencePieceProcessor))
        result["flux_imports"] = True
        assert all(callable(getattr(diffusers, name)) for name in CLASSES.values())
        assert callable(peft.LoraConfig)
        assert all(callable(getattr(getattr(diffusers, name), "load_lora_weights", None))
                   and callable(getattr(getattr(diffusers, name), "set_adapters", None)) for (family, _), name in CLASSES.items()
                   if family in {"sd15", "sdxl"})
        result["diffusion_workflow_imports"] = True
        from transformers import CLIPVisionModelWithProjection
        import cv2
        assert callable(CLIPVisionModelWithProjection)
        assert all(callable(getattr(diffusers, name))
                   and callable(getattr(getattr(diffusers, name), "load_ip_adapter", None))
                   for name in CONTROLNET_CLASSES.values())
        assert cv2.Canny(np.zeros((8, 8), dtype=np.uint8), 100, 200).shape == (8, 8)
        result["conditioning_imports"] = True
        from .video_generation import VIDEO_MODELS
        assert all(callable(getattr(diffusers, name)) for spec in VIDEO_MODELS.values()
                   for name in (spec.pipeline, spec.image_pipeline) if name)
        assert callable(diffusers.MotionAdapter)
        result["video_generation_imports"] = True
        result["lora_imports"] = True
        image = Image.new("RGB", (48, 36), "#18384c")
        ImageDraw.Draw(image).ellipse((6, 6, 28, 28), fill="#f5ce85")
        source = project / "synthetic-source.png"
        if source.exists():
            raise ValueError("Use a fresh self-test project directory")
        image.save(source)
        before = sha256_file(source)
        if live_model:
            with Upscaler(DEFAULT_MODEL, cache_dir=models, device="cpu", registry=registry,
                          strict_checksums=True) as up:
                destination = project / "native-upscaled.png"
                up.upscale_file(source, destination, report=True)
                with Image.open(destination) as output:
                    assert output.size == (192, 144)
                result["live_model"] = {"model": DEFAULT_MODEL, "output_sha256": sha256_file(destination),
                                        "dimensions": [192, 144]}
            with Upscaler("4x-SPANkendata", cache_dir=models, device="cpu", backend="onnx", registry=registry,
                          strict_checksums=True) as up:
                destination = project / "native-onnx-upscaled.png"
                up.upscale_file(source, destination, report=True)
                with Image.open(destination) as output:
                    assert output.size == (192, 144)
                result["onnx_model"] = {"model": "4x-SPANkendata", "output_sha256": sha256_file(destination),
                                        "dimensions": [192, 144]}
            result["video"] = _video_probe(project, models, registry)
        assert sha256_file(source) == before
        result["source_unchanged"] = True
        if gui:
            from .gui import RasterMovesGUI, create_root
            from tkinter import messagebox
            errors = []
            # A package diagnostic must report a GUI error instead of waiting for a human dialog.
            messagebox.showerror = lambda title, message, **_k: errors.append(str(message))
            messagebox.showinfo = lambda title, message, **_k: errors.append(str(message))
            root = create_root()
            root.report_callback_exception = lambda kind, error, _trace: errors.append(f"{kind.__name__}: {error}")
            app = RasterMovesGUI(root, project_dir=project, input_path=source)
            root.update()
            assert not errors, "; ".join(errors)
            assert root.winfo_viewable()
            assert "Drop an image" in app.drop["text"], "Native drag/drop did not register"
            result["tkdnd"] = str(root.tk.call("package", "present", "tkdnd"))
            if live_model:
                app.device.set("cpu")
                app.offline.set(True)
                app.run_suite()
                deadline = time.monotonic() + 180
                while app.busy and not errors and time.monotonic() < deadline:
                    root.update()
                    time.sleep(0.01)
                assert not errors, "; ".join(errors)
                assert not app.busy, "Frozen GUI processing timed out"
                assert len(app.entries) == 2
                result["gui_processing"] = True
            if screenshot:
                try:
                    from PIL import ImageGrab
                    root.update_idletasks()
                    if sys.platform == "win32":
                        import ctypes
                        hwnd = ctypes.windll.user32.GetParent(root.winfo_id()) or root.winfo_id()
                        capture = ImageGrab.grab(window=hwnd)
                    else:
                        capture = ImageGrab.grab(bbox=(root.winfo_rootx(), root.winfo_rooty(),
                            root.winfo_rootx() + root.winfo_width(), root.winfo_rooty() + root.winfo_height()))
                    from PIL import ImageStat
                    if sum(ImageStat.Stat(capture.convert("RGB")).stddev) < 1:
                        raise OSError("Host returned an empty/blank window capture")
                    screenshot.parent.mkdir(parents=True, exist_ok=True)
                    capture.save(screenshot)
                    result["screenshot"] = screenshot.name
                except (OSError, ImportError) as exc:
                    result["screenshot_unavailable"] = f"{type(exc).__name__}: {exc}"
            if live_model:
                app.set_source(project / "synthetic-video.mp4")
                app.run_suite()
                deadline = time.monotonic() + 180
                while app.busy and not errors and time.monotonic() < deadline:
                    root.update()
                    time.sleep(0.01)
                assert not errors, "; ".join(errors)
                assert not app.busy, "Frozen GUI video processing timed out"
                assert len(app.entries) == 2
                frames = _video_frames(app.entries[1][1])
                assert len(frames) == 4 and all(f[1:] == (192, 144) for f in frames)
                assert [p[1] for p in _audio_packets(project / "synthetic-video.mp4")] == [
                    p[1] for p in _audio_packets(app.entries[1][1])]
                result["gui_video_processing"] = True
            app.close()
            result["gui"] = True
            root = create_root()
            try:
                result["image_to_video_wizard"] = _image_to_video_wizard_probe(root, project, source)
                assert not errors, "; ".join(errors)
            finally:
                root.destroy()
        result["status"] = "passed"
    except Exception as exc:
        import traceback
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
    finally:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0 if result["status"] == "passed" else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--self-test" in argv:
        parser = argparse.ArgumentParser(description="Native RasterMoves package acceptance")
        parser.add_argument("--self-test", action="store_true")
        parser.add_argument("--project-dir", type=Path, required=True)
        parser.add_argument("--report", type=Path, required=True)
        parser.add_argument("--smoke-gui", action="store_true")
        parser.add_argument("--screenshot", type=Path)
        parser.add_argument("--live-model", action="store_true")
        args = parser.parse_args(argv)
        return self_test(args.project_dir, args.report, gui=args.smoke_gui,
                         screenshot=args.screenshot, live_model=args.live_model)
    from .gui import main as gui_main
    return gui_main(argv, require_project=True)


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    raise SystemExit(main())
