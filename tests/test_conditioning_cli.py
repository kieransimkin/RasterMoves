"""Public conditioning CLI, including early validation before training/inference."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from rastermoves import cli, training_cli
from rastermoves import diffusion as d
from rastermoves.conditioning import CONTROLNETS, REFERENCE_ADAPTERS, ControlNetSelection
from rastermoves.errors import UpscaleError
from rastermoves.flux import KLEIN_4B


def arguments(tmp_path, *extra, mode="generate"):
    inputs = [] if mode == "generate" else ["source.png"]
    if mode == "repaint":
        inputs += ["--mask", "mask.png"]
    return ["--cache-dir", str(tmp_path / "models"), mode, *inputs,
            "--output", "result.png", "--prompt", "synthetic portrait", *extra]


@pytest.fixture
def capture_work(monkeypatch):
    events = []

    def datasets(args, model, checkpoint):
        events.append(("datasets", args, model, checkpoint))
        return ()

    def inference(options, output, **kwargs):
        events.append(("inference", options, output, kwargs))
        return output

    monkeypatch.setattr(training_cli, "select_datasets", datasets)
    monkeypatch.setattr(d, "run_diffusion", inference)
    return events


@pytest.fixture
def no_work(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid conditioning must be rejected before training or inference")
    monkeypatch.setattr(training_cli, "select_datasets", unexpected)
    monkeypatch.setattr(d, "run_diffusion", unexpected)
    monkeypatch.setattr(d, "download_pipeline", unexpected)
    monkeypatch.setattr(d, "load_controlnets", unexpected)
    monkeypatch.setattr(d, "load_reference_adapter", unexpected)


@pytest.mark.parametrize("command,catalogue", [
    ("controlnet-models", CONTROLNETS), ("reference-adapters", REFERENCE_ADAPTERS),
])
@pytest.mark.parametrize("family", [None, "sd15", "sdxl"])
def test_catalogue_json_and_family_filter(command, catalogue, family, no_work, capsys):
    argv = [command, "--json"] + (["--family", family] if family else [])
    assert cli.run(cli.parser().parse_args(argv)) == 0
    items = json.loads(capsys.readouterr().out)
    expected = [spec for spec in catalogue.values() if not family or spec.family == family]
    assert {item["id"] for item in items} == {spec.id for spec in expected}
    assert all(len(item["revision"]) == 40 for item in items)
    assert all(item["homepage"].startswith("https://huggingface.co/") for item in items)
    assert all(item["license"] for item in items)


@pytest.mark.parametrize("command,catalogue", [
    ("controlnet-models", CONTROLNETS), ("reference-adapters", REFERENCE_ADAPTERS),
])
def test_catalogue_text_includes_names_and_sources(command, catalogue, no_work, capsys):
    assert cli.run(cli.parser().parse_args([command, "--family", "sdxl"])) == 0
    output = capsys.readouterr().out
    for spec in catalogue.values():
        if spec.family == "sdxl":
            assert spec.id in output and spec.name in output and spec.homepage in output
        else:
            assert spec.id not in output


def test_catalogue_discovery_never_imports_heavy_runtime_or_connects(tmp_path):
    """A clean interpreter catches accidental imports hidden by the test process."""
    code = textwrap.dedent("""\
        import importlib.abc
        import json
        import socket
        import sys
        from contextlib import redirect_stdout
        from io import StringIO

        class NoHeavyRuntime(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'torch', 'diffusers', 'transformers', 'cv2'}:
                    raise AssertionError('Catalogue imported a heavy runtime: ' + fullname)

        def no_network(*args, **kwargs):
            raise AssertionError('Catalogue attempted a network connection')

        sys.meta_path.insert(0, NoHeavyRuntime())
        socket.socket.connect = no_network
        socket.create_connection = no_network
        from rastermoves.cli import parser, run
        counts = []
        for command in ('controlnet-models', 'reference-adapters'):
            output = StringIO()
            with redirect_stdout(output):
                assert run(parser().parse_args([command, '--json'])) == 0
            counts.append(len(json.loads(output.getvalue())))
        print(json.dumps(counts))
    """)
    environment = dict(os.environ, PYTHONPATH=str(Path(d.__file__).resolve().parent.parent),
                       VIBEFLOW_AUTOSTART="0", RASTERMOVES_TEMP_ROOT=str(tmp_path))
    process = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=environment,
                             capture_output=True, text=True, timeout=30, check=False)
    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout) == [len(CONTROLNETS), len(REFERENCE_ADAPTERS)]


@pytest.mark.parametrize("mode", ["generate", "edit", "repaint"])
def test_repeated_controlnet_keeps_model_image_pairs_and_defaults(tmp_path, capture_work, mode):
    args = cli.parser().parse_args(arguments(
        tmp_path, "--controlnet", "sd15-depth", "depth map.png",
        "--controlnet", "sd15-openpose", "pose.png", mode=mode))
    assert cli.run(args) == 0
    assert [event[0] for event in capture_work] == ["datasets", "inference"]
    _, options, output, runtime = capture_work[-1]
    assert options.mode == mode and options.model == "sd15"
    assert options.controlnets == (ControlNetSelection("sd15-depth"), ControlNetSelection("sd15-openpose"))
    assert runtime["control_images"] == (Path("depth map.png"), Path("pose.png"))
    assert runtime["reference_images"] == ()
    assert output == Path("result.png")
    assert runtime["source"] == (None if mode == "generate" else Path("source.png"))
    assert runtime["mask"] == (Path("mask.png") if mode == "repaint" else None)


def test_one_parameter_value_broadcasts_to_every_control(tmp_path, capture_work):
    args = cli.parser().parse_args(arguments(
        tmp_path, "--controlnet", "sd15-canny", "first.png",
        "--controlnet", "sd15-canny", "second.png", "--control-scale", "0.7",
        "--control-start", "0.2", "--control-end", "0.8", "--control-preprocessor", "canny",
        "--canny-low", "30", "--canny-high", "190"))
    assert cli.run(args) == 0
    selections = capture_work[-1][1].controlnets
    expected = ControlNetSelection("sd15-canny", scale=.7, start=.2, end=.8,
                                   preprocessor="canny", canny_low=30, canny_high=190)
    assert selections == (expected, expected)


def test_per_control_parameter_lists_keep_independent_order(tmp_path, capture_work):
    args = cli.parser().parse_args(arguments(
        tmp_path, "--controlnet", "sd15-depth", "depth.png",
        "--controlnet", "sd15-canny", "photo.png", "--controlnet", "sd15-openpose", "pose.png",
        "--control-scale", "0.25", "--control-scale", "0.75", "--control-scale", "1.25",
        "--control-start", "0", "--control-start", "0.1", "--control-start", "0.25",
        "--control-end", "0.7", "--control-end", "0.9", "--control-end", "1",
        "--control-preprocessor", "none", "--control-preprocessor", "canny", "--control-preprocessor", "none",
        "--canny-low", "10", "--canny-low", "30", "--canny-low", "50",
        "--canny-high", "100", "--canny-high", "150", "--canny-high", "250"))
    assert cli.run(args) == 0
    selections = capture_work[-1][1].controlnets
    assert selections == (
        ControlNetSelection("sd15-depth", .25, 0., .7, "none", 10, 100),
        ControlNetSelection("sd15-canny", .75, .1, .9, "canny", 30, 150),
        ControlNetSelection("sd15-openpose", 1.25, .25, 1., "none", 50, 250),
    )
    assert capture_work[-1][3]["control_images"] == (Path("depth.png"), Path("photo.png"), Path("pose.png"))


def test_reference_images_adapter_and_strength_forward_together(tmp_path, capture_work):
    args = cli.parser().parse_args(arguments(
        tmp_path, "--model", "sdxl", "--reference-image", "face one.png", "--reference-image", "face two.png",
        "--reference-adapter", "sdxl-plus-face", "--reference-scale", "0.72",
        "--controlnet", "sdxl-depth", "depth.png", "--offline", "--strict-checksums", mode="repaint"))
    assert cli.run(args) == 0
    _, options, _, runtime = capture_work[-1]
    assert options.reference_adapter == "sdxl-plus-face" and options.reference_scale == .72
    assert runtime["reference_images"] == (Path("face one.png"), Path("face two.png"))
    assert runtime["control_images"] == (Path("depth.png"),)
    assert runtime["offline"] and runtime["strict_checksums"]
    assert options.strength == .85  # independent repaint default, not reference strength


def test_klein_accepts_additional_references_without_ip_adapter(tmp_path, capture_work):
    args = cli.parser().parse_args(arguments(
        tmp_path, "--model", KLEIN_4B, "--reference-image", "first.png", "--reference-image", "second.png",
        mode="edit"))
    assert cli.run(args) == 0
    assert capture_work[-1][1].reference_adapter is None
    assert capture_work[-1][3]["reference_images"] == (Path("first.png"), Path("second.png"))


def test_reference_adapter_defaults_to_point_six(tmp_path, capture_work):
    args = cli.parser().parse_args(arguments(
        tmp_path, "--reference-adapter", "sd15-plus-face", "--reference-image", "face.png"))
    assert cli.run(args) == 0
    assert capture_work[-1][1].reference_scale == 0.6


@pytest.mark.parametrize("mode,extra", [
    ("generate", []),
    ("edit", ["--model", KLEIN_4B, "--reference-image", "face.png"]),
])
@pytest.mark.parametrize("scale", ["0.6", "0.8"])
def test_explicit_reference_scale_requires_adapter(tmp_path, no_work, mode, extra, scale):
    args = cli.parser().parse_args(arguments(
        tmp_path, *extra, "--reference-scale", scale, "--dataset", "synthetic", "1", "--train-missing",
        mode=mode))
    with pytest.raises(UpscaleError, match="--reference-scale requires --reference-adapter"):
        cli.run(args)


@pytest.mark.parametrize("flag,value", [("--control-scale", ".5"), ("--control-start", ".1"),
                                       ("--control-end", ".9"), ("--control-preprocessor", "none"),
                                       ("--canny-low", "40"), ("--canny-high", "180")])
def test_orphan_control_flags_fail_before_training(tmp_path, no_work, flag, value):
    args = cli.parser().parse_args(arguments(tmp_path, flag, value, "--dataset", "synthetic", "1",
                                            "--train-missing"))
    with pytest.raises(UpscaleError, match="requires --controlnet"):
        cli.run(args)


@pytest.mark.parametrize("flag,value", [("--control-scale", ".5"), ("--control-start", ".1"),
                                       ("--control-end", ".9"), ("--control-preprocessor", "none"),
                                       ("--canny-low", "40"), ("--canny-high", "180")])
def test_unmatched_parameter_counts_fail_before_training(tmp_path, no_work, flag, value):
    args = cli.parser().parse_args(arguments(
        tmp_path, "--controlnet", "sd15-depth", "depth.png", "--controlnet", "sd15-canny", "canny.png",
        *([flag, value] * 3), "--dataset", "synthetic", "1", "--train-missing"))
    with pytest.raises(UpscaleError, match="one value or one per guide"):
        cli.run(args)


@pytest.mark.parametrize("extra,match", [
    (["--controlnet", "unlisted", "guide.png"], "listed ControlNet"),
    (["--controlnet", "sdxl-depth", "guide.png"], "requires sdxl"),
    (["--model", d.SCHNELL_MODEL, "--controlnet", "sd15-canny", "guide.png"], "SD1.5 or SDXL"),
    (["--controlnet", "sd15-canny", "guide.png", "--backend", "sd.cpp"], "require Diffusers"),
    (["--controlnet", "sd15-canny", "guide.png", "--device", "vulkan"], "require Diffusers"),
    (["--controlnet", "sd15-canny", "guide.png", "--control-scale", "nan"], "finite number"),
    (["--controlnet", "sd15-canny", "guide.png", "--control-start", ".8", "--control-end", ".2"], "timing"),
    (["--controlnet", "sd15-depth", "guide.png", "--control-preprocessor", "canny"], "Canny preprocessing"),
    (["--controlnet", "sd15-canny", "guide.png", "--canny-low", "250", "--canny-high", "20"], "thresholds"),
    (["--reference-image", "face.png"], "matching reference adapter"),
    (["--reference-adapter", "sd15-plus-face"], "at least one reference image"),
    (["--reference-image", "face.png", "--reference-adapter", "sdxl-plus-face"], "does not match"),
    (["--reference-image", "face.png", "--reference-adapter", "sd15-plus-face", "--reference-scale", "inf"],
     "Reference scale"),
    (["--reference-image", "face.png", "--reference-adapter", "sd15-plus-face", "--backend", "sd.cpp"],
     "require Diffusers"),
    (["--reference-image", "face.png", "--reference-adapter", "sd15-plus-face", "--vram-gb", "6"],
     "CPU offload"),
])
def test_invalid_requests_fail_before_training_or_inference(tmp_path, no_work, extra, match):
    args = cli.parser().parse_args(arguments(tmp_path, *extra, "--dataset", "synthetic", "1", "--train-missing"))
    with pytest.raises(UpscaleError, match=match):
        cli.run(args)


@pytest.mark.parametrize("extra", [
    ["--reference-adapter", "nonexistent"], ["--model", "nonexistent"],
    ["--control-preprocessor", "depth"], ["--canny-low", "1.5"], ["--controlnet", "sd15-canny"],
])
def test_parser_rejects_invalid_choices_and_incomplete_pairs(tmp_path, no_work, extra):
    with pytest.raises(SystemExit) as error:
        cli.parser().parse_args(arguments(tmp_path, *extra))
    assert error.value.code == 2


def test_reference_count_limit_precedes_training(tmp_path, no_work):
    args = cli.parser().parse_args(arguments(
        tmp_path, "--reference-adapter", "sd15-plus-face",
        *[arg for i in range(9) for arg in ("--reference-image", f"face-{i}.png")],
        "--dataset", "synthetic", "1", "--train-missing"))
    with pytest.raises(UpscaleError, match="at most eight"):
        cli.run(args)
