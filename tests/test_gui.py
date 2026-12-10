from pathlib import Path

import pytest

from rastermoves.gui import comparison_entries, unique_output_dir


def test_comparison_entries_include_original_baseline_and_refined(tmp_path):
    source = tmp_path / "input.png"
    source.write_bytes(b"original")
    output = tmp_path / "comparison"
    output.mkdir()
    (output / "model-demo.baseline.png").write_bytes(b"baseline")
    (output / "model-demo.png").write_bytes(b"final")
    summary = {
        "results": [{
            "model_id": "demo",
            "status": "success",
            "output": "model-demo.png",
            "refinement_artifacts": {"baseline": {"file": "model-demo.baseline.png"}},
        }]
    }
    assert comparison_entries(summary, output, source) == [
        ("Original", source),
        ("demo — upscale baseline", output / "model-demo.baseline.png"),
        ("demo — post-diffusion", output / "model-demo.png"),
    ]


def test_unique_output_dir_never_reuses_existing_folder(tmp_path):
    source = tmp_path / "photo.png"
    source.write_bytes(b"x")
    first = tmp_path / "photo-rastermoves"
    first.mkdir()
    second = tmp_path / "photo-rastermoves-2"
    second.mkdir()
    assert unique_output_dir(source) == tmp_path / "photo-rastermoves-3"


def test_output_parent_and_size_validation(tmp_path):
    from rastermoves.gui import image_options
    assert unique_output_dir(Path("photo.png"), tmp_path) == tmp_path / "photo-rastermoves"
    assert image_options("Native model scale", "ignored") == {}
    assert image_options("Scale", "1.5") == {"scale": 1.5}
    assert image_options("Long edge", "3840") == {"long_edge": 3840}
    from rastermoves.errors import UpscaleError
    for mode, value in [("Width", "1.5"), ("Scale", "nan"), ("Height", "0"), ("Scale", "-1")]:
        with pytest.raises(UpscaleError):
            image_options(mode, value)


def test_unknown_download_size_is_not_a_fake_percentage():
    from rastermoves.gui import download_detail
    assert "size unknown" in download_detail(1024**2, None, 1)
    assert "1.0 MiB/s" in download_detail(1024**2, None, 1)
    assert "1.0 / 2.0 MiB" in download_detail(1024**2, 2 * 1024**2, 1)


def test_cli_opens_gui_with_captured_arguments(monkeypatch, tmp_path):
    from rastermoves import cli, gui
    captured = []
    monkeypatch.setattr(gui, "main", lambda args: captured.extend(args) or 0)
    assert cli.main(["gui", "image.png", "--project-dir", str(tmp_path)]) == 0
    assert captured == ["image.png", "--project-dir", str(tmp_path)]
