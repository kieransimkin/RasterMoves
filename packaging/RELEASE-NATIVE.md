This release includes standalone desktop packages:

- Windows x64: CPU installer; CUDA 13 installer plus all matching `.bin` files.
- Linux x86-64: CPU and CUDA 13 AppImages. If the CUDA image exceeds GitHub's per-file limit, use its `.AppImage.download.sh` helper to fetch and verify the pieces and reconstruct the AppImage.
- macOS 14+ Apple Silicon: native `.pkg` with CPU/MPS support.

Model weights download into your chosen project's `models/` folder. No separate Python installation is needed. Signature/notarization states and the exact source/runtime checks are recorded in each `.build.json` and `NATIVE-BUILDS.json`; packages without configured signing credentials are unsigned. `SHA256SUMS` covers every release file.

See `docs/NATIVE-DESKTOP.md` in the tagged source for requirements, installation, signing and acceptance limits. The CUDA builds' hosted-runner checks establish packaged runtime/provider availability and CPU fallback; they do not claim a real NVIDIA hardware benchmark.
