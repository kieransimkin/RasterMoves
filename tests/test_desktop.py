import json

import pytest

from rastermoves import desktop


class Root:
    def __init__(self):
        self.hidden = False
    def withdraw(self):
        self.hidden = True
    def deiconify(self):
        self.hidden = False


def dialogs(monkeypatch, answers):
    pytest.importorskip("tkinter")
    from tkinter import filedialog, messagebox
    choices = iter(answers)
    monkeypatch.setattr(filedialog, "askdirectory", lambda **_k: next(choices))
    monkeypatch.setattr(messagebox, "showerror", lambda *a, **k: None)


def test_native_project_choice_keeps_weights_outside_installation(tmp_path, monkeypatch):
    project = tmp_path / "chosen project"
    project.mkdir()
    config = tmp_path / "preferences" / "desktop.json"
    dialogs(monkeypatch, [str(project)])
    root = Root()
    assert desktop.select_project(root, config=config) == project
    assert (project / "models").is_dir()
    assert json.loads(config.read_text())["project_dir"] == str(project)
    assert not root.hidden


def test_saved_project_is_reused_without_opening_a_dialog(tmp_path, monkeypatch):
    project = tmp_path / "saved"
    project.mkdir()
    config = tmp_path / "desktop.json"
    config.write_text(json.dumps({"project_dir": str(project)}))
    dialogs(monkeypatch, [])
    assert desktop.select_project(Root(), config=config) == project
    assert (project / "models").is_dir()


def test_cancel_first_launch_creates_no_model_directory(tmp_path, monkeypatch):
    config = tmp_path / "preferences" / "desktop.json"
    dialogs(monkeypatch, [""])
    assert desktop.select_project(Root(), config=config) is None
    assert not config.exists()
    assert not (tmp_path / "models").exists()


def test_invalid_saved_project_prompts_again(tmp_path, monkeypatch):
    config = tmp_path / "desktop.json"
    config.write_text('{"project_dir":"/path/that/does/not/exist/for-rastermoves"}')
    project = tmp_path / "new"
    project.mkdir()
    dialogs(monkeypatch, [str(project)])
    assert desktop.select_project(Root(), config=config) == project


def test_native_version_does_not_open_a_window(monkeypatch, capsys):
    from rastermoves import gui
    monkeypatch.setattr(gui, "create_root", lambda: pytest.fail("Opened a window for --version"))
    with pytest.raises(SystemExit) as result:
        desktop.main(["--version"])
    assert result.value.code == 0
    assert "RasterMoves" in capsys.readouterr().out


def test_source_install_has_no_fabricated_native_build_metadata():
    assert desktop.build_info() is None
