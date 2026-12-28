from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlencode, urlparse, urlunparse

from filelock import FileLock, Timeout

from .errors import DownloadCancelled, DownloadError, IntegrityError
from .network import atomic_json, stream_download
from .paths import cache_dir
from .specs import Resource
from .tracing import current_trace, traced

log = logging.getLogger(__name__)


def sha256_file(path: Path, *, progress=None) -> str:
    h = hashlib.sha256()
    total = path.stat().st_size if progress is not None else None
    done = 0
    if progress is not None:
        progress(done, total)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
            if progress is not None:
                done += len(block)
                progress(done, total)
    return h.hexdigest()


def huggingface_parts(url: str):
    p = urlparse(url)
    parts = p.path.strip("/").split("/")
    if p.hostname not in {"huggingface.co", "www.huggingface.co"}:
        return None
    repo_type = "model"
    if parts and parts[0] in {"datasets", "spaces"}:
        repo_type = {"datasets": "dataset", "spaces": "space"}[parts.pop(0)]
    if len(parts) < 5 or parts[2] not in {"resolve", "blob"}:
        raise DownloadError("Hugging Face sources must point to one file, not a repository or folder.")
    return "/".join(parts[:2]), unquote(parts[3]), unquote("/".join(parts[4:])), repo_type


def source_kind(url: str) -> str:
    p = urlparse(url)
    host = p.hostname or ""
    if host in {"huggingface.co", "www.huggingface.co"}:
        return "huggingface"
    if host == "drive.google.com":
        return "manual" if "/folders/" in p.path else "gdrive"
    if host in {"mega.nz", "mega.co.nz", "u.pcloud.link", "icedrive.net", "1drv.ms"} or "sharepoint.com" in host:
        return "manual"
    if p.path.lower().endswith((".zip", ".7z", ".rar", ".tar", ".gz")):
        return "manual"
    return "https"


def normalize_url(url: str) -> str:
    p = urlparse(url)
    if p.hostname == "github.com" and "/blob/" in p.path:
        return url.replace("/blob/", "/raw/", 1)
    if p.hostname in {"dropbox.com", "www.dropbox.com"}:
        q = parse_qs(p.query)
        q["dl"] = ["1"]
        return urlunparse(p._replace(query=urlencode(q, doseq=True)))
    return url


class Downloader:
    """Content-addressed model cache. Verified on every read, locked and atomically published."""
    def __init__(self, cache=None, *, offline=False, strict_checksums=False,
                 max_bytes=4 * 1024**3, progress=None, cancelled=None):
        self.root = cache_dir(cache)
        self.offline = offline or os.environ.get("RASTERMOVES_OFFLINE", "").lower() in {"1", "true", "yes"}
        self.strict_checksums = strict_checksums
        self.max_bytes = max_bytes
        self.progress = progress
        self.cancelled = cancelled
        if max_bytes <= 0:
            raise DownloadError("max_bytes must be positive.")

    def _progress(self, done: int, total: int | None, label: str) -> None:
        self._check_cancelled()
        if self.progress:
            self.progress(done, total, label)

    def _check_cancelled(self):
        if self.cancelled and self.cancelled():
            raise DownloadCancelled("Download cancelled. Completed cached models are retained.")

    @contextmanager
    def _locked(self, path):
        lock = FileLock(str(path) + ".lock", timeout=600)
        if not self.cancelled and not self.progress:
            with lock:
                yield
            return
        started = time.monotonic()
        deadline = started + 600
        next_report = started
        while True:
            self._check_cancelled()
            now = time.monotonic()
            if now >= next_report:
                self._progress(0, None, f"waiting for model download lock ({now-started:.0f}s elapsed)")
                next_report = now + 10
            try:
                lock.acquire(timeout=min(0.1, max(0, deadline-now)))
                break
            except Timeout:
                if time.monotonic() >= deadline:
                    raise DownloadError("Another process is still using this model's download lock.") from None
        try:
            yield
        finally:
            lock.release()

    @contextmanager
    def _provider_progress(self, location: Path, total: int | None, label: str, *, hub=False):
        """Observe only this resource's provider files; never patch global progress bars.

        HF/gdown do not expose a byte callback on every supported version. Their
        blocking transfer finishes before cancellation is applied; HTTP checks each chunk.
        """
        stop = threading.Event()
        # gdown writes a uniquely suffixed temporary file before renaming output.
        # Ignore older failed transfers belonging to this resource's prefix.
        previous = set(location.parent.glob(location.name + "*")) if self.progress and not hub else set()

        def observe():
            while not stop.wait(0.1):
                try:
                    paths = (location.rglob("*.incomplete") if hub else
                             (p for p in location.parent.glob(location.name + "*") if p not in previous))
                    done = sum(p.stat().st_size for p in paths if p.is_file())
                    self._progress(done, total, label)
                except DownloadCancelled:
                    return
                except OSError:
                    continue  # Provider may rename a file between stat calls.

        thread = None
        if self.progress:
            thread = threading.Thread(target=observe, name="rastermoves-download-progress", daemon=True)
            thread.start()
        try:
            yield
        finally:
            stop.set()
            if thread:
                thread.join()

    def target(self, r: Resource) -> Path:
        key = r.sha256 or hashlib.sha256(json.dumps(r.urls).encode()).hexdigest()
        return self.root / "weights" / f"{key}.{r.format}"

    @traced("verify_weights")
    def _verify(self, path: Path, r: Resource, *, cached=False) -> str:
        self._check_cancelled()
        n = path.stat().st_size
        if n == 0 or n > self.max_bytes or (r.size is not None and n != r.size):
            raise IntegrityError("Model file size does not match the manifest or configured limit.")
        with path.open("rb") as f:
            prefix = f.read(256).lstrip().lower()
        if prefix.startswith((b"<!doctype html", b"<html", b"version https://git-lfs.github.com/spec")):
            raise IntegrityError("Received HTML or a Git LFS pointer instead of model weights.")
        digest = sha256_file(path)
        if r.sha256 and digest != r.sha256:
            raise IntegrityError("Model SHA-256 does not match the model manifest.")
        if cached and not r.sha256:
            receipt = path.with_suffix(path.suffix + ".json")
            try:
                expected = json.loads(receipt.read_text(encoding="utf-8"))["sha256"]
            except (OSError, ValueError, KeyError) as e:
                raise IntegrityError("Unverified cached file has no valid integrity receipt.") from e
            if digest != expected:
                raise IntegrityError("Cached file differs from its original download.")
        return digest

    @traced("weights")
    def get(self, r: Resource) -> Path:
        self._check_cancelled()
        if self.strict_checksums and not r.sha256:
            raise IntegrityError("No publisher checksum available; strict checksum mode refuses this model.")
        if r.size and r.size > self.max_bytes:
            raise DownloadError("Model exceeds the configured download limit.")
        path = self.target(r)
        trace = current_trace()
        if trace:
            trace.protect_paths([path, path.with_suffix(path.suffix + ".json")])
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._locked(path):
            if path.exists():
                try:
                    self._verify(path, r, cached=True)
                    self._progress(path.stat().st_size, path.stat().st_size, "cached")
                    return path
                except IntegrityError:
                    if self.offline:
                        raise
                    log.warning("Cached weights failed verification; downloading a fresh copy.")
            if self.offline:
                raise DownloadError("Weights are not cached. Run 'rastermoves download MODEL' online first.")
            if not r.sha256:
                log.warning("This model has no publisher checksum; using a local integrity receipt only.")
            errors = []
            temp = path.with_suffix(path.suffix + ".part")
            for url in sorted(r.urls, key=lambda u: {"huggingface": 0, "https": 1, "gdrive": 2, "manual": 3}[source_kind(u)]):
                try:
                    temp.unlink(missing_ok=True)
                    self._fetch(url, temp, r)
                    self._check_cancelled()
                    digest = self._verify(temp, r)
                    self._check_cancelled()
                    os.replace(temp, path)
                    atomic_json(path.with_suffix(path.suffix + ".json"), {
                        "sha256": digest, "publisher_verified": bool(r.sha256), "size": path.stat().st_size,
                        "source_host": urlparse(url).hostname,
                    })
                    self._progress(path.stat().st_size, path.stat().st_size, "complete")
                    return path
                except (DownloadError, OSError) as e:
                    errors.append(f"{urlparse(url).hostname}: {e}")
                finally:
                    temp.unlink(missing_ok=True)
            raise DownloadError("No usable model source. " + "; ".join(errors or ["No URLs listed."]) +
                                " Supply a local checkpoint with --model-file or add an explicit mirror to a plugin.")

    @traced("download")
    def _fetch(self, url: str, dest: Path, r: Resource):
        kind = source_kind(url)
        host = urlparse(url).hostname or kind
        log.info("Downloading weights from %s", host)
        self._progress(0, r.size, host)
        if kind == "manual":
            raise DownloadError("This host, archive or folder needs a direct file mirror/manual download.")
        if kind == "huggingface":
            from huggingface_hub import hf_hub_download
            repo, revision, filename, repo_type = huggingface_parts(url)
            try:
                # HF_TOKEN is read by huggingface_hub; never passed to other hosts.
                # Isolate observation to this single resource, including resumed partials.
                key = hashlib.sha256(json.dumps(r.urls).encode()).hexdigest()
                hub_cache = self.root / "huggingface" / key
                with self._provider_progress(hub_cache, r.size, host, hub=True):
                    source = Path(hf_hub_download(repo_id=repo, filename=filename, revision=revision,
                                  repo_type=repo_type, cache_dir=hub_cache,
                                  local_files_only=self.offline))
                self._check_cancelled()
                if source.stat().st_size > self.max_bytes:
                    raise DownloadError("Hugging Face file exceeds the configured size limit.")
                shutil.copyfile(source, dest)
                self._progress(source.stat().st_size, r.size or source.stat().st_size, host)
            except (DownloadError, DownloadCancelled):
                raise
            except Exception as e:
                raise DownloadError(f"Hugging Face download failed ({type(e).__name__}). Check access and HF_TOKEN.") from e
        elif kind == "gdrive":
            try:
                import gdown
            except ImportError as e:
                raise DownloadError("Install the gdrive extra from the source directory: python -m pip install -e '.[gdrive]'.") from e
            try:
                with self._provider_progress(dest, r.size, host):
                    result = gdown.download(url=url, output=str(dest), quiet=True, fuzzy=True, use_cookies=False)
                self._check_cancelled()
                if result is None or not dest.exists():
                    raise DownloadError("Google Drive file unavailable or over quota.")
                self._progress(dest.stat().st_size, r.size or dest.stat().st_size, host)
            except (DownloadError, DownloadCancelled):
                raise
            except Exception as e:
                raise DownloadError(f"Google Drive download failed ({type(e).__name__}).") from e
        else:
            stream_download(normalize_url(url), dest, max_bytes=min(self.max_bytes, r.size or self.max_bytes),
                            progress=lambda done, total: self._progress(done, total or r.size, host))
