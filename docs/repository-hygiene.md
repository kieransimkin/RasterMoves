# Cross-platform repository hygiene

Ported from Potbot's Windows/POSIX scratch policy, with the repository-specific
changes below. Never solve permissions problems by granting broad access,
changing global Git settings or deleting shared `%TEMP%` folders.

- Git normalizes source/configuration/patches to LF; `.bat` and `.cmd` check out
  with CRLF. Explicit binary attributes protect media, wheels and model weights.
  Run `python scripts/check_checkout.py` before release. If the index needs
  normalization, review `git add --renormalize .` separately; do not commit
  unrelated working-tree changes.
- Run `python -m pytest` normally, or on Windows use
  `powershell -ExecutionPolicy Bypass -File scripts/Invoke-Tests.ps1 -FullSuite`
  (or pass focused test paths). This wrapper is for testing, not production.
- The pytest plugin allocates a fresh owned run directory under LocalAppData on
  Windows, `/tmp` on Linux CI (short Unix socket paths), and `.test-tmp` locally
  elsewhere. `--basetemp`, `RASTERMOVES_TEMP_ROOT` and
  `PYTEST_DEBUG_TEMPROOT` can select the parent. A new child is always allocated;
  the supplied parent is never removed. Cache and child temp variables are
  isolated and restored. A failed cleanup names the retained tree.
- Runtime scratch uses inherited Windows ACLs, private POSIX permissions,
  exclusive sibling-file allocation for atomic replacements, and bounded
  sharing-violation retries. Stop child writers before cleanup. Explicit
  destination-local roots remain on the same filesystem.
- CI must exercise the temporary-file lifecycle and child readback on Windows,
  Linux and macOS. These fixes do not change production secret-vault ACLs,
  GPU drivers or model dependencies.
