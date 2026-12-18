"""Native package composition; all formats consume the same frozen RasterMoves GUI."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import urllib.request

from desktop_artifacts import describe, split_asset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rastermoves.temporary import TemporaryDirectory

WORK = ROOT / ".desktop-build"
OUTPUT = ROOT / "native-dist"
TOOLS = json.loads((ROOT / "packaging/toolchain.json").read_text(encoding="utf-8"))


def run(command, *, env=None, timeout=1200, cwd=None):
    print("Running:", " ".join(map(str, command[:3])), flush=True)
    return subprocess.run([str(x) for x in command], check=True, env=env, timeout=timeout, cwd=cwd)


def preflight(parent: Path):
    with TemporaryDirectory(prefix="probe-", dir=parent) as scratch:
        probe = Path(scratch)
        first = probe / "first"
        first.write_bytes(b"native package probe")
        if first.read_bytes() != b"native package probe":
            raise RuntimeError("Temporary directory readback failed")
        first.replace(probe / "renamed")
        (probe / "renamed").unlink()


def remove_owned(path: Path):
    """Only a named generated child of this checkout, resolved before recursive deletion."""
    resolved = path.resolve()
    if resolved == ROOT or not resolved.is_relative_to(ROOT) or path.is_symlink():
        raise ValueError("Refusing cleanup outside the owned checkout")
    if path.name not in {".desktop-venv", "frozen", "work", "installer-test", "RasterMoves.AppDir"}:
        raise ValueError("Not an owned generated cleanup directory")
    if path.exists():
        shutil.rmtree(path)


def free_ci_space(required_gib: float):
    """Fresh hosted machines only; never a self-hosted runner or a developer workstation."""
    before = shutil.disk_usage(ROOT).free
    removed = []
    if before < required_gib * 1024**3 and os.environ.get("RASTERMOVES_RUNNER_ENVIRONMENT") == "github-hosted":
        candidates = (["/usr/local/lib/android", "/opt/ghc", "/usr/share/dotnet", "/opt/hostedtoolcache/CodeQL"]
                      if sys.platform.startswith("linux") else
                      [r"C:\Program Files\Android", r"C:\Program Files\dotnet", r"C:\hostedtoolcache\windows\CodeQL",
                       r"C:\Program Files\Microsoft Visual Studio"]
                      if sys.platform == "win32" else [])
        for name in candidates:
            target = Path(name)
            if not target.exists() or target.is_symlink() or os.path.normcase(str(target.resolve())) != os.path.normcase(name):
                continue
            try:
                shutil.rmtree(target)
            except PermissionError:
                if sys.platform.startswith("linux"):
                    run(["sudo", "rm", "-rf", "--", name])
                else:
                    raise
            removed.append(name)
            if shutil.disk_usage(ROOT).free >= required_gib * 1024**3:
                break
    after = shutil.disk_usage(ROOT).free
    WORK.mkdir(exist_ok=True)
    (WORK / "disk-preflight.json").write_text(json.dumps({"before": before, "after": after,
        "required_gib": required_gib, "removed_hosted_sdk_directories": removed}, indent=2), encoding="utf-8")
    if after < required_gib * 1024**3:
        raise RuntimeError(f"Need {required_gib:g} GiB free for this native build; found {after / 1024**3:.1f}")


def download_tool(spec: dict, name: str) -> Path:
    target = WORK / "tools" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with urllib.request.urlopen(spec["url"], timeout=60) as response, target.open("xb") as stream:
            shutil.copyfileobj(response, stream)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != spec["sha256"]:
        raise ValueError(f"Packaging tool checksum mismatch: {name}")
    return target


def identity(edition: str) -> dict:
    version = metadata.version("rastermoves")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    native_platform = {"win32": "Windows", "darwin": "macOS"}.get(sys.platform, "Linux")
    architecture = "arm64" if sys.platform == "darwin" else "x64" if sys.platform == "win32" else "x86_64"
    if edition == "cuda" and sys.platform == "darwin":
        raise ValueError("CUDA is not a macOS target")
    if sys.platform == "darwin" and platform.machine() != "arm64":
        raise ValueError("macOS package must be built natively on Apple Silicon")
    installed = Path(importlib.util.find_spec("rastermoves").origin).parent
    for source in (ROOT / "src/rastermoves").rglob("*.py"):
        if source.read_bytes() != (installed / source.relative_to(ROOT / "src/rastermoves")).read_bytes():
            raise ValueError(f"Installed wheel differs from the checked-out source: {source.name}")
    return {"schema": 1, "version": version, "commit": commit, "platform": native_platform,
            "architecture": architecture, "edition": edition, "python": platform.python_version(),
            "toolchain": TOOLS}


def icons(generated: Path):
    from PIL import Image
    logo = ROOT / "docs/branding/logo.png"
    with Image.open(logo) as image:
        image.save(generated / "RasterMoves.ico", sizes=[(16,16), (24,24), (32,32), (48,48), (64,64), (128,128), (256,256)])
    # ICNS with the existing 256px PNG chunk: no raster enlargement or replacement logo.
    png = logo.read_bytes()
    (generated / "RasterMoves.icns").write_bytes(struct.pack(">4sI4sI", b"icns", len(png) + 16, b"ic08", len(png) + 8) + png)


def licences(generated: Path):
    directory = generated / "licenses"
    directory.mkdir()
    rows = []
    for distribution in metadata.distributions():
        name = distribution.metadata.get("Name", "unknown")
        rows.append({"name": name, "version": distribution.version,
                     "license": distribution.metadata.get("License-Expression") or distribution.metadata.get("License"),
                     "source": distribution.metadata.get("Home-page"),
                     "project_urls": distribution.metadata.get_all("Project-URL") or []})
        for item in distribution.files or []:
            if not any(key in str(item).lower() for key in ("license", "licence", "copying", "notice")):
                continue
            original = Path(distribution.locate_file(item))
            if not original.is_file() or original.suffix.lower() in {".py", ".pyc", ".so", ".dll", ".pyd"}:
                continue
            destination = directory / name / str(item).replace("..", "_").replace(":", "_")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, destination)
    (directory / "COMPONENTS.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    shutil.copy2(ROOT / "LICENSE", directory / "RasterMoves-GPL-3.0.txt")
    shutil.copy2(ROOT / "THIRD_PARTY_NOTICES.md", directory / "RasterMoves-notices.md")


def freeze(edition: str):
    preflight(WORK)
    generated = WORK / "generated"
    generated.mkdir()
    info = identity(edition)
    (generated / "_desktop_build.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    icons(generated)
    licences(generated)
    env = dict(os.environ, RASTERMOVES_DESKTOP_GENERATED=str(generated))
    env.pop("PYTHONPATH", None)
    run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--distpath", WORK / "frozen",
         "--workpath", WORK / "work", ROOT / "packaging/rastermoves.spec"], env=env, timeout=3600)
    print(json.dumps(info), flush=True)


def prefix(info):
    return f"RasterMoves-{info['version']}-{info['platform']}-{info['architecture']}-{info['edition'].upper()}"


def native_info():
    return json.loads((WORK / "generated/_desktop_build.json").read_text(encoding="utf-8"))


def windows_package(info):
    bootstrap = download_tool(TOOLS["inno_setup"], "inno-setup.exe")
    compiler_dir = WORK / "tools/inno"
    run([bootstrap, "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/SP-", f"/DIR={compiler_dir}"], timeout=180)
    compiler = compiler_dir / "ISCC.exe"
    command = [compiler, f"/DAppVersion={info['version']}", f"/DEdition={info['edition'].upper()}",
         f"/DOutputDirectory={OUTPUT}", f"/DBundleDirectory={WORK / 'frozen/RasterMoves'}",
         f"/DIconFile={WORK / 'generated/RasterMoves.ico'}", f"/DLicenseFile={ROOT / 'LICENSE'}",
         ROOT / "packaging/windows.iss"]
    run(command, timeout=2400)
    files = sorted(OUTPUT.glob(prefix(info) + "-Setup*"))
    if any(p.suffix == ".exe" and p.stat().st_size >= 2 * 1024**3 for p in files):
        run([*command[:-1], "/DSpanData=yes", command[-1]], timeout=2400)
        files = sorted(OUTPUT.glob(prefix(info) + "-Setup*"))
    signed = False
    certificate = os.environ.get("WINDOWS_SIGNING_PFX_PATH")
    if certificate:
        password = os.environ["WINDOWS_SIGNING_PFX_PASSWORD"]
        executable = next(path for path in files if path.suffix == ".exe")
        # Secret arguments are never echoed by this helper.
        subprocess.run(["signtool", "sign", "/fd", "SHA256", "/td", "SHA256", "/tr",
                        "http://timestamp.digicert.com", "/f", certificate, "/p", password,
                        str(executable)], check=True, timeout=180)
        run(["signtool", "verify", "/pa", "/all", executable])
        signed = True
    return files, {"windows_authenticode": signed}


def linux_package(info):
    appdir = WORK / "RasterMoves.AppDir"
    appdir.mkdir()
    (appdir / "usr").mkdir()
    shutil.move(str(WORK / "frozen/RasterMoves"), appdir / "usr/RasterMoves")
    (appdir / "usr/bin").mkdir()
    (appdir / "usr/bin/RasterMoves").symlink_to("../RasterMoves/RasterMoves")
    (appdir / "AppRun").write_text('#!/bin/sh\nHERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)\nexec "$HERE/usr/RasterMoves/RasterMoves" "$@"\n', encoding="utf-8")
    (appdir / "AppRun").chmod(0o755)
    shutil.copy2(ROOT / "docs/branding/logo.png", appdir / "rastermoves.png")
    (appdir / "rastermoves.desktop").write_text(
        "[Desktop Entry]\nType=Application\nName=RasterMoves " + info["edition"].upper() +
        "\nExec=RasterMoves\nIcon=rastermoves\nTerminal=false\nCategories=Graphics;Photography;\n", encoding="utf-8")
    tool = download_tool(TOOLS["appimagetool"], "appimagetool.AppImage")
    runtime = download_tool(TOOLS["appimage_runtime"], "runtime-x86_64")
    tool.chmod(0o755)
    target = OUTPUT / (prefix(info) + ".AppImage")
    env = dict(os.environ, ARCH="x86_64", APPIMAGE_EXTRACT_AND_RUN="1")
    run([tool, "--comp", "zstd", "--runtime-file", runtime, "--no-appstream", appdir, target], env=env, timeout=2400)
    target.chmod(0o755)
    return [target], {"appimage_signed": False}


def macos_package(info):
    target = OUTPUT / (prefix(info) + ".pkg")
    app = WORK / "frozen/RasterMoves.app"
    run(["codesign", "--verify", "--deep", "--strict", app])
    command = ["pkgbuild", "--component", app, "--install-location", "/Applications",
               "--identifier", "uk.co.kieransimkin.RasterMoves", "--version", info["version"]]
    identity = os.environ.get("MACOS_INSTALLER_IDENTITY")
    if identity:
        command += ["--sign", identity]
    run([*command, target], timeout=1800)
    notarized = False
    if os.environ.get("APPLE_ID"):
        if not identity or not os.environ.get("MACOS_APPLICATION_IDENTITY"):
            raise ValueError("Notarization requires both Developer ID application and installer identities")
        subprocess.run(["xcrun", "notarytool", "submit", str(target), "--apple-id", os.environ["APPLE_ID"],
                        "--password", os.environ["APPLE_APP_SPECIFIC_PASSWORD"], "--team-id", os.environ["APPLE_TEAM_ID"],
                        "--wait"], check=True, timeout=1800)
        run(["xcrun", "stapler", "staple", target])
        run(["spctl", "--assess", "--type", "install", "--verbose=4", target])
        notarized = True
    return [target], {"macos_application_developer_id": bool(os.environ.get("MACOS_APPLICATION_IDENTITY")),
                      "macos_installer_developer_id": bool(identity), "macos_notarized": notarized}


def package():
    preflight(OUTPUT)
    info = native_info()
    files, signing = (windows_package(info) if sys.platform == "win32" else
                      macos_package(info) if sys.platform == "darwin" else linux_package(info))
    (WORK / "package.json").write_text(json.dumps({"identity": info, "files": [str(p) for p in files],
                                                  "signing": signing}, indent=2), encoding="utf-8")


def validate_native_cli(command, environment, version):
    def output(*arguments):
        return subprocess.check_output([str(part) for part in (*command, *arguments)], env=environment,
                                       text=True, encoding="utf-8", timeout=120)

    if output("--version").strip() != f"RasterMoves {version}":
        raise RuntimeError("The installed CLI reported the wrong release version")
    models = [model["id"] for model in json.loads(output("image-to-video-models"))]
    if not {"svd", "svd-xt", "i2vgen-xl", "ltx-2b-095"}.issubset(models):
        raise RuntimeError(f"The installed CLI is missing image-to-video models: {models}")
    help_text = output("image-to-video", "--help")
    if "image-to-video" not in help_text or "--image" not in help_text:
        raise RuntimeError("The installed CLI is missing the image-to-video command")
    return {"version": version, "image_to_video_models": models}


def validate():
    data = json.loads((WORK / "package.json").read_text(encoding="utf-8"))
    info = data["identity"]
    smoke = ROOT / ".desktop-smoke"
    preflight(smoke)
    project = smoke / "project"
    report = OUTPUT / (prefix(info) + ".smoke.json")
    screenshot = OUTPUT / (prefix(info) + ".png")
    arguments = ["--self-test", "--project-dir", str(project), "--report", str(report),
                 "--smoke-gui", "--screenshot", str(screenshot), "--live-model"]
    environment = dict(os.environ)
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        environment.pop(name, None)
    environment.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    installer = None
    if sys.platform == "win32":
        installer = next(Path(p) for p in data["files"] if p.endswith(".exe"))
        destination = smoke / "installer-test"
        run([installer, "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/SP-",
             f"/DIR={destination}", f"/LOG={smoke / 'install.log'}"], timeout=1200)
        executable = destination / "RasterMoves.exe"
        cli_command = [destination / "RasterMovesCLI.exe"]
        try:
            run([executable, *arguments], env=environment, timeout=600)
        except subprocess.CalledProcessError:
            if report.is_file():
                print(report.read_text(encoding="utf-8"), flush=True)
            raise
    elif sys.platform == "darwin":
        installer = Path(data["files"][0])
        run(["sudo", "installer", "-pkg", installer, "-target", "/"], timeout=600)
        executable = Path("/Applications/RasterMoves.app/Contents/MacOS/RasterMoves")
        run([executable, *arguments], env=environment, timeout=600)
        cli_command = [executable, "--cli"]
    else:
        image = Path(data["files"][0])
        environment["APPIMAGE_EXTRACT_AND_RUN"] = "1"
        run(["xvfb-run", "-a", image, *arguments], env=environment, timeout=600)
        cli_command = [image, "--cli"]
    result = json.loads(report.read_text(encoding="utf-8"))
    if (result.get("status") != "passed" or not result.get("frozen")
            or not result.get("gui_processing") or not result.get("image_to_video_wizard")):
        raise RuntimeError(json.dumps(result, indent=2))
    result["cli"] = validate_native_cli(cli_command, environment, info["version"])
    if sys.platform == "win32":
        run([smoke / "installer-test/unins000.exe", "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"], timeout=180)
        if not (project / "models/weights").is_dir():
            raise RuntimeError("Uninstall removed the user's project models")
        result["uninstall_preserves_project"] = True
    report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    files = []
    for name in data["files"]:
        files += split_asset(Path(name), repository="kieransimkin/RasterMoves", tag="v" + info["version"])
    files += [report]
    if screenshot.exists():
        files.append(screenshot)
    manifest = {**info, "signing": data["signing"], "validation": result,
                "files": [describe(p) for p in files]}
    (OUTPUT / (prefix(info) + ".build.json")).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Native installer acceptance passed:", prefix(info), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["space", "freeze", "package", "validate", "remove-build-env", "remove-frozen"])
    parser.add_argument("--edition", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.action == "space":
        free_ci_space(28 if args.edition == "cuda" else 10)
    elif args.action == "freeze":
        freeze(args.edition)
    elif args.action == "package":
        package()
    elif args.action == "validate":
        validate()
    elif args.action == "remove-build-env":
        remove_owned(ROOT / ".desktop-venv")
    else:
        remove_owned(WORK / "frozen")
        remove_owned(WORK / "RasterMoves.AppDir")


if __name__ == "__main__":
    main()
