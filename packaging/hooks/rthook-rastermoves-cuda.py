# Match ONNX Runtime's documented PyTorch CUDA/cuDNN preload route.
import json
from pathlib import Path
import sys

info = Path(sys._MEIPASS) / "rastermoves" / "_desktop_build.json"
if info.is_file() and json.loads(info.read_text(encoding="utf-8"))["edition"] == "cuda":
    import torch
