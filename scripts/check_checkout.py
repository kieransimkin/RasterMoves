"""Check Git's text normalization without changing global Git settings."""
from pathlib import Path
import subprocess
import sys


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    output = subprocess.check_output(["git", "ls-files", "--eol", "-z"], cwd=root)
    failures = []
    for entry in output.split(b"\0"):
        if not entry:
            continue
        metadata, path = entry.split(b"\t", 1)
        index, worktree, *attributes = metadata.split()
        attr = b" ".join(attributes)
        if b"attr/-text" in attr or index == b"i/-text":
            continue
        if index in {b"i/crlf", b"i/mixed"}:
            failures.append((path, b"index must be LF"))
        if b"eol=lf" in attr and worktree in {b"w/crlf", b"w/mixed"}:
            failures.append((path, b"checkout must be LF"))
        if b"eol=crlf" in attr and worktree == b"w/mixed":
            failures.append((path, b"mixed Windows command script"))
    for path, reason in failures:
        print(f"{path.decode(errors='replace')}: {reason.decode()}", file=sys.stderr)
    if failures:
        print("Review git add --renormalize . and refresh the affected checkout files.", file=sys.stderr)
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
