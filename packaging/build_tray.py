"""Build and archive the native tray app; run on the destination platform."""
from pathlib import Path
import os
import plistlib
import platform
import shutil
import subprocess
import sys
import tarfile


ROOT = Path(__file__).resolve().parents[1]


def main():
    dist = ROOT / "dist-tray"
    work = ROOT / "build-tray"
    work.mkdir(parents=True, exist_ok=True)
    dist.mkdir(parents=True, exist_ok=True)
    excluded = [arg for name in ("torch", "torchvision", "onnxruntime", "spandrel", "diffusers",
                                 "transformers", "peft", "gguf", "av", "tkinter")
                for arg in ("--exclude-module", name)]
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed",
                    "--name", "RasterMovesTray", "--distpath", str(dist), "--workpath", str(work),
                    "--specpath", str(work), "--collect-submodules", "socketio",
                    "--collect-submodules", "engineio", "--hidden-import", "engineio.async_drivers.aiohttp",
                    *excluded, str(ROOT / "packaging" / "tray_main.py")], check=True, cwd=ROOT)
    if sys.platform == "darwin":
        bundle = dist / "RasterMovesTray.app"
        plist = bundle / "Contents" / "Info.plist"
        data = plistlib.loads(plist.read_bytes())
        data["LSUIElement"] = True  # menu-bar agent, no separate Dock icon
        plist.write_bytes(plistlib.dumps(data))
        subprocess.run(["codesign", "--force", "--deep", "--sign", "-", str(bundle)], check=True)
        binary = bundle / "Contents" / "MacOS" / "RasterMovesTray"
    else:
        bundle = dist / "RasterMovesTray"
        binary = bundle / ("RasterMovesTray.exe" if os.name == "nt" else "RasterMovesTray")
    # Exercise the frozen application, including its Qt platform plugin, without
    # writing to the user's normal archive or needing a real desktop session.
    import tempfile
    from PIL import Image
    from io import BytesIO
    import time
    from rastermoves.moves_receiver import History
    with tempfile.TemporaryDirectory(prefix="rm-tray-smoke-", dir=work) as scratch:
        history = History(Path(scratch) / "archive")
        record = {"pid": 1, "instance_id": "a" * 32}
        stream = BytesIO()
        Image.new("RGB", (32, 24), "blue").save(stream, "PNG")
        history.put(record, {**record, "schema": 1, "sequence": 1, "timestamp_ns": time.time_ns(),
                             "encoding": "png", "width": 32, "height": 24, "mode": "RGB",
                             "canvas": [32, 24], "rect": [0, 0, 32, 24], "job_id": "synthetic",
                             "stage": "final", "operation": "packaging-smoke"}, stream.getvalue())
        subprocess.run([str(binary), "--history-dir", str(history.root), "--smoke-test", "--show-history"],
                       env={**os.environ, "QT_QPA_PLATFORM": "offscreen"}, check=True, timeout=60)
    output = dist / f"RasterMovesTray-{platform.system().lower()}-{platform.machine().lower()}"
    if os.name == "nt":
        shutil.make_archive(str(output), "zip", root_dir=dist, base_dir=bundle.name)
    else:
        # Tar retains executable modes and macOS bundle/framework symlinks.
        with tarfile.open(str(output) + ".tar.gz", "w:gz") as archive:
            archive.add(bundle, arcname=bundle.name)
    print(f"Tray artifact built: {output}")


if __name__ == "__main__":
    main()
