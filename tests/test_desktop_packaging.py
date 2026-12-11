import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import desktop_artifacts as artifacts
import build_desktop as builder


def test_large_native_asset_roundtrips_and_retains_format(tmp_path):
    path = tmp_path / "RasterMoves-0.5.0-Linux-x86_64-CUDA.AppImage"
    payload = b"original-native-binary" * 100
    path.write_bytes(payload)
    files = artifacts.split_asset(path, repository="kieransimkin/RasterMoves", tag="v0.5.0", piece_size=128, limit=256)
    assert not path.exists()
    parts = sorted(p for p in files if ".part" in p.name and p.suffix != ".json")
    assert b"".join(p.read_bytes() for p in parts) == payload
    assert all(p.stat().st_size <= 128 for p in parts)
    manifest = json.loads(path.with_name(path.name + ".parts.json").read_text())
    assert manifest["file"]["sha256"] == hashlib.sha256(payload).hexdigest()
    shell = shutil.which("sh")
    if shell and sys.platform != "win32":
        script = path.with_name(path.name + ".download.sh")
        subprocess.run([shell, script.name], cwd=tmp_path, check=True, capture_output=True)
        assert path.read_bytes() == payload
        path.write_bytes(b"preserve an existing user file")
        result = subprocess.run([shell, script.name], cwd=tmp_path, capture_output=True)
        assert result.returncode != 0
        assert path.read_bytes() == b"preserve an existing user file"


def test_split_does_not_replace_existing_pieces(tmp_path):
    path = tmp_path / "test.AppImage"
    path.write_bytes(b"a" * 100)
    previous = tmp_path / "test.AppImage.part001"
    previous.write_bytes(b"retain")
    with pytest.raises(FileExistsError):
        artifacts.split_asset(path, repository="owner/repo", tag="v1.0.0", limit=50, piece_size=25)
    assert previous.read_bytes() == b"retain"
    assert path.read_bytes() == b"a" * 100


def make_matrix(root):
    for target, arch, edition in artifacts.EXPECTED:
        name = f"RasterMoves-0.5.0-{target}-{arch}-{edition.upper()}"
        suffix = ".exe" if target == "Windows" else ".pkg" if target == "macOS" else ".AppImage"
        file = root / (name + suffix)
        file.write_bytes(b"synthetic native asset")
        manifest = {"version": "0.5.0", "commit": "a" * 40, "platform": target, "architecture": arch,
                    "edition": edition, "signing": {"signed": False},
                    "validation": {"status": "passed", "frozen": True, "gui_processing": True,
                                   "video": {"status": "passed"}, "gui_video_processing": True,
                                   "onnx_model": {"passed": True}, "torch_cuda": "13.0" if edition == "cuda" else None},
                    "files": [artifacts.describe(file)]}
        (root / (name + ".build.json")).write_text(json.dumps(manifest))


def test_release_requires_all_five_verified_native_editions(tmp_path):
    make_matrix(tmp_path)
    result = artifacts.aggregate(tmp_path, version="0.5.0", commit="a" * 40)
    assert len(result["builds"]) == 5
    checksums = (tmp_path / "SHA256SUMS").read_text()
    assert "NATIVE-BUILDS.json" in checksums
    for path in tmp_path.glob("*.build.json"):
        assert path.name in checksums
    first = next(tmp_path.glob("*.build.json"))
    first.unlink()
    with pytest.raises(ValueError, match="Incomplete native matrix"):
        artifacts.aggregate(tmp_path, version="0.5.0", commit="a" * 40)


def test_release_rejects_source_drift_and_changed_native_bytes(tmp_path):
    make_matrix(tmp_path)
    with pytest.raises(ValueError, match="identity/source"):
        artifacts.aggregate(tmp_path, version="0.5.0", commit="b" * 40)
    file = next(tmp_path.glob("*.AppImage"))
    file.write_bytes(b"modified after acceptance")
    with pytest.raises(ValueError, match="integrity"):
        artifacts.aggregate(tmp_path, version="0.5.0", commit="a" * 40)


def test_release_rejects_packages_without_video_acceptance(tmp_path):
    make_matrix(tmp_path)
    manifest = next(tmp_path.glob("*.build.json"))
    data = json.loads(manifest.read_text())
    data["validation"].pop("video")
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="video codec/GUI"):
        artifacts.aggregate(tmp_path, version="0.5.0", commit="a" * 40)


def test_cleanup_is_limited_to_owned_generated_directories(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    owned = tmp_path / ".desktop-venv"
    owned.mkdir()
    (owned / "temporary").write_text("x")
    builder.remove_owned(owned)
    assert not owned.exists()
    with pytest.raises(ValueError):
        builder.remove_owned(tmp_path)
    with pytest.raises(ValueError):
        builder.remove_owned(tmp_path.parent / ".desktop-venv")
    with pytest.raises(ValueError):
        builder.remove_owned(tmp_path / "private-media")


def test_native_icons_preserve_the_original_raster_size(tmp_path):
    from PIL import Image
    builder.icons(tmp_path)
    with Image.open(tmp_path / "RasterMoves.icns") as icon:
        assert icon.size == (256, 256)
    with Image.open(tmp_path / "RasterMoves.ico") as icon:
        assert icon.size == (256, 256)


def test_native_workflow_tests_installed_artifacts_without_the_build_environment():
    workflow = yaml.load((ROOT / ".github/workflows/desktop.yml").read_text(), Loader=yaml.BaseLoader)
    job = workflow["jobs"]["build"]
    matrix = job["strategy"]["matrix"]["include"]
    assert {(m["platform"], m["arch"], m["edition"]) for m in matrix} == artifacts.EXPECTED
    actions = [s.get("run", "") for s in job["steps"]]
    clean = next(i for i, action in enumerate(actions) if "remove-build-env" in action)
    package = next(i for i, action in enumerate(actions) if "build_desktop.py package" in action)
    acceptance = next(i for i, action in enumerate(actions) if "build_desktop.py validate" in action)
    assert clean < package < acceptance
    assert job["env"]["WINDOWS_SIGNING_PFX_BASE64"].startswith("${{ inputs.sign")


def test_publication_waits_for_native_acceptance_and_preserves_testpypi():
    workflow = yaml.load((ROOT / ".github/workflows/release.yml").read_text(), Loader=yaml.BaseLoader)
    jobs = workflow["jobs"]
    for name in ("pypi", "github-release", "ghcr"):
        assert "desktop" in jobs[name]["needs"]
    assert jobs["testpypi"]["needs"] == ["prepare", "checks"]
    assert workflow["concurrency"]["cancel-in-progress"] == "false"
