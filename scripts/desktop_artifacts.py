"""Checksummed native assets, including bounded pieces for GitHub's <2 GiB limit."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

LIMIT = 2 * 1024**3
PIECE = 1_500_000_000
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]*$")
EXPECTED = {("Windows", "x64", "cpu"), ("Windows", "x64", "cuda"),
            ("Linux", "x86_64", "cpu"), ("Linux", "x86_64", "cuda"), ("macOS", "arm64", "cpu")}


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            value.update(block)
    return value.hexdigest()


def describe(path: Path) -> dict:
    if not NAME.fullmatch(path.name) or not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Invalid/empty desktop asset: {path.name}")
    return {"name": path.name, "size": path.stat().st_size, "sha256": sha256(path)}


def split_asset(path: Path, *, repository: str, tag: str, piece_size=PIECE, limit=LIMIT) -> list[Path]:
    """Keep the actual format; split only oversize files and supply a verified downloader."""
    if path.stat().st_size < limit:
        return [path]
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repository) or not re.fullmatch(r"v[\w.-]+", tag):
        raise ValueError("Invalid release destination")
    if not NAME.fullmatch(path.name) or not 0 < piece_size < limit:
        raise ValueError("Invalid asset name or piece size")
    whole = describe(path)
    pieces = []
    with path.open("rb") as source:
        index = 1
        while True:
            block = source.read(min(1024**2, piece_size))
            if not block:
                break
            part = path.with_name(f"{path.name}.part{index:03}")
            with part.open("xb") as target:
                target.write(block)
                remaining = piece_size - len(block)
                while remaining:
                    block = source.read(min(1024**2, remaining))
                    if not block:
                        break
                    target.write(block)
                    remaining -= len(block)
            pieces.append(part)
            index += 1
    rows = [describe(p) for p in pieces]
    manifest = path.with_name(path.name + ".parts.json")
    manifest.write_text(json.dumps({"schema": 1, "file": whole, "parts": rows}, indent=2) + "\n", encoding="utf-8")
    commands = [f"fetch '{row['name']}' '{row['sha256']}'" for row in rows]
    operands = " ".join("'" + row["name"] + "'" for row in rows)
    script = path.with_name(path.name + ".download.sh")
    script.write_text("\n".join([
        "#!/bin/sh", "# Download only this release's pieces, verify each and reassemble the native package.",
        "set -eu", "umask 077", f"base='https://github.com/{repository}/releases/download/{tag}'",
        f"target='{path.name}'", f"expected='{whole['sha256']}'",
        "digest() { if command -v sha256sum >/dev/null 2>&1; then sha256sum \"$1\" | cut -d' ' -f1; else shasum -a 256 \"$1\" | cut -d' ' -f1; fi; }",
        "if [ -e \"$target\" ]; then [ \"$(digest \"$target\")\" = \"$expected\" ] || { echo 'Existing target differs; preserve it and use another folder.' >&2; exit 1; }; echo \"Already verified: $target\"; exit 0; fi",
        "tmp=", "trap '[ -z \"$tmp\" ] || rm -f -- \"$tmp\"' EXIT HUP INT TERM",
        "fetch() {",
        "  name=$1; wanted=$2",
        "  if [ -e \"$name\" ]; then [ \"$(digest \"$name\")\" = \"$wanted\" ] || { echo \"Existing piece differs: $name\" >&2; exit 1; }; return; fi",
        "  tmp=\"$name.partial.$$\"; (set -C; : > \"$tmp\")",
        "  curl --fail --location --proto '=https' --tlsv1.2 \"$base/$name\" --output \"$tmp\"",
        "  [ \"$(digest \"$tmp\")\" = \"$wanted\" ] || { echo \"Checksum failed: $name\" >&2; exit 1; }",
        "  ln \"$tmp\" \"$name\"; rm -- \"$tmp\"; tmp=",
        "}", *commands,
        "tmp=\"$target.partial.$$\"; (set -C; : > \"$tmp\")",
        f"cat -- {operands} > \"$tmp\"",
        "[ \"$(digest \"$tmp\")\" = \"$expected\" ] || { echo 'Whole-file checksum failed.' >&2; exit 1; }",
        "ln \"$tmp\" \"$target\"; rm -- \"$tmp\"; tmp=",
        "chmod +x \"$target\"" if path.suffix == ".AppImage" else ":",
        "echo \"Created and verified: $target\"", ""
    ]), encoding="utf-8")
    # Pieces and original were independently hashed; publishing never keeps an oversize file.
    rebuilt = hashlib.sha256()
    for part in pieces:
        with part.open("rb") as stream:
            for block in iter(lambda: stream.read(1024**2), b""):
                rebuilt.update(block)
    if rebuilt.hexdigest() != whole["sha256"]:
        raise ValueError("Split bytes differ from original")
    path.unlink()
    return [*pieces, manifest, script]


def aggregate(directory: Path, *, version: str, commit: str) -> dict:
    manifests = sorted(directory.glob("RasterMoves-*.build.json"))
    results, identities, described = [], set(), set()
    for path in manifests:
        data = json.loads(path.read_text(encoding="utf-8"))
        identity = (data["platform"], data["architecture"], data["edition"])
        if identity in identities or data["version"] != version or data["commit"] != commit:
            raise ValueError("Native package identity/source mismatch")
        if data["validation"]["status"] != "passed" or not data["validation"]["frozen"]:
            raise ValueError("Native package lacks frozen runtime acceptance")
        if not data["validation"].get("gui_processing") or not data["validation"].get("onnx_model"):
            raise ValueError("Native package lacks GUI/ONNX processing acceptance")
        if data["validation"].get("video", {}).get("status") != "passed" or not data["validation"].get("gui_video_processing"):
            raise ValueError("Native package lacks video codec/GUI acceptance")
        if data["edition"] == "cuda" and not str(data["validation"].get("torch_cuda")).startswith("13."):
            raise ValueError("CUDA edition has the wrong runtime")
        identities.add(identity)
        for row in data["files"]:
            if not NAME.fullmatch(row["name"]) or row["name"] in described:
                raise ValueError("Duplicate or unsafe native asset name")
            current = describe(directory / row["name"])
            if current != row or current["size"] >= LIMIT:
                raise ValueError("Native asset integrity/size mismatch")
            described.add(row["name"])
        described.add(path.name)
        results.append(data)
    if identities != EXPECTED:
        raise ValueError(f"Incomplete native matrix: {EXPECTED - identities}")
    index = {"schema": 1, "version": version, "commit": commit, "builds": results}
    (directory / "NATIVE-BUILDS.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    files = sorted(p for p in directory.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    if any(not NAME.fullmatch(p.name) or p.stat().st_size >= LIMIT for p in files):
        raise ValueError("Unsafe or oversize release asset")
    allowed = described | {"NATIVE-BUILDS.json"}
    if any(p.name not in allowed and not p.name.endswith((".whl", ".tar.gz")) for p in files):
        raise ValueError("Unregistered release file")
    (directory / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.name}\n" for p in files), encoding="utf-8")
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    result = aggregate(args.directory, version=args.version, commit=args.commit)
    print(f"Verified {len(result['builds'])} native editions and generated the complete SHA256SUMS")
