"""Isolated user-owned scratch paths for every pytest file and directory."""

from __future__ import annotations

import hashlib
import os
import re
import sys
import tempfile
from pathlib import Path

import pytest

from rastermoves.temporary import TemporaryDirectory, create_directory

_FACTORY = pytest.StashKey["WorkspaceTempFactory"]()


class WorkspaceTempFactory:
    """The public getbasetemp/mktemp fixture contract without mkdir(0700) on Windows."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def getbasetemp(self) -> Path:
        return self.root

    def mktemp(self, basename: str, numbered: bool = True) -> Path:
        if (
            not isinstance(basename, str)
            or not re.fullmatch(r"[A-Za-z0-9._-]{1,48}", basename)
            or basename in {".", ".."}
        ):
            raise ValueError("Temporary basename must be a bounded relative path component")
        if numbered:
            return Path(TemporaryDirectory(prefix=basename + "-", dir=self.root).name)
        path = self.root / basename
        path.mkdir(mode=0o777 if os.name == "nt" else 0o700)
        return path


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    supplied = config.option.basetemp
    configured = os.environ.get("RASTERMOVES_TEMP_ROOT") or os.environ.get("PYTEST_DEBUG_TEMPROOT")
    checkout = Path(__file__).parent.resolve()
    checkout_key = hashlib.sha256(str(checkout).casefold().encode("utf-8")).hexdigest()[:12]
    # Linux AF_UNIX paths are capped at 108 bytes. GitHub's long checkout path
    # plus two private fixture generations can exceed that bound. On CI only,
    # place the still-unique, mode-0700 scratch tree directly under /tmp.
    # Explicit --basetemp and RASTERMOVES_TEMP_ROOT always take precedence.
    parent = (
        Path(supplied).absolute()
        if supplied
        else Path(configured).absolute()
        if configured
        else Path("/tmp")
        if sys.platform.startswith("linux") and os.environ.get("GITHUB_ACTIONS") == "true"
        else Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        / "rastermoves"
        / "pytest-tmp"
        if os.name == "nt"
        else checkout / ".test-tmp"
    )
    parent = create_directory(parent)
    # Windows needs the checkout identity because all worktrees share the
    # project LocalAppData parent. Linux CI already uses /tmp and AF_UNIX has a
    # 108-byte path ceiling, so keep that unique prefix deliberately short.
    owner_prefix = f"rm-pytest-{checkout_key}-" if os.name == "nt" else "rm-pytest-"
    owner = TemporaryDirectory(prefix=owner_prefix, dir=parent)
    base = create_directory(Path(owner.name) / "run")
    config.option.basetemp = str(base)
    config.stash[_FACTORY] = WorkspaceTempFactory(base)
    # Cache writes must inherit the same tested parent ACL, including v/cache.
    cache = create_directory(Path(owner.name) / "cache" / "v" / "cache").parents[1]
    config._inicache["cache_dir"] = str(cache)
    process = create_directory(Path(owner.name) / "process")
    env_names = ("TEMP", "TMP", "TMPDIR")
    previous = {name: os.environ.get(name) for name in env_names}
    previous_tempdir = tempfile.tempdir
    for name in env_names:
        os.environ[name] = str(process)
    tempfile.tempdir = str(process)

    def cleanup() -> None:
        tempfile.tempdir = previous_tempdir
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        owner.cleanup()

    config.add_cleanup(cleanup)


@pytest.fixture(scope="session")
def tmp_path_factory(request: pytest.FixtureRequest) -> WorkspaceTempFactory:
    return request.config.stash[_FACTORY]


@pytest.fixture
def tmp_path(tmp_path_factory: WorkspaceTempFactory, request: pytest.FixtureRequest) -> Path:
    name = re.sub(r"[^A-Za-z0-9._-]", "_", request.node.name)[:12] or "test"
    return tmp_path_factory.mktemp(name)
