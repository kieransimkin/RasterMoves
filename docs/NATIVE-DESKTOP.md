# Native desktop downloads

RasterMoves native releases include Python, the GUI and its processing libraries.
Choose the operating system and runtime edition on the
[release page](https://github.com/kieransimkin/RasterMoves/releases).
Pretrained model weights remain separate, downloaded on demand into the chosen
project's `models/` folder with the same progress/integrity controls as the Python GUI.

![Native release pipeline from a tested wheel to five installed-package checks](media/native-release-pipeline.svg)

Generated contract diagram. Native acceptance reports and actual GUI captures are
published with the installers; a configured workflow alone is not a successful build.

| System | Edition | Download |
| --- | --- | --- |
| Windows 10/11 x64 | CPU | `RasterMoves-VERSION-Windows-x64-CPU-Setup.exe` |
| Windows 10/11 x64 with a compatible NVIDIA driver | CUDA 13 | `…-CUDA-Setup.exe` and **every** matching `…-Setup-*.bin` slice |
| Linux x86-64, glibc 2.35+ | CPU | `RasterMoves-VERSION-Linux-x86_64-CPU.AppImage` |
| Linux x86-64, glibc 2.35+ with a compatible NVIDIA driver | CUDA 13 | `…-CUDA.AppImage`, or its verified pieces/downloader when larger than GitHub's limit |
| macOS 14+ on Apple Silicon | CPU / Apple MPS | `RasterMoves-VERSION-macOS-arm64-CPU.pkg` |

CUDA builds include matching CUDA/cuDNN user-space libraries for PyTorch and ONNX
Runtime. The host still supplies its NVIDIA driver. CPU builds avoid NVIDIA runtime
dependencies. The macOS build uses Apple's native arm64 libraries; an Intel/universal
Mac package is not produced by this matrix.

Native builders pin PyTorch 2.14.1, torchvision 0.29.1 and ONNX Runtime 1.30.0.
The CUDA 13 build pair follows ONNX Runtime's documented CUDA/cuDNN compatibility;
source/Python installations retain their existing dependency ranges.

## Install and choose model storage

On Windows, keep the CUDA setup executable and all matching `.bin` files together,
then run the setup executable. CPU and CUDA editions have separate installation and
Start-menu entries. Installations are per-user and do not install a system Python.
The uninstaller removes application files and preserves the separate project/models.

On Linux, make the AppImage executable and launch it:

```sh
chmod +x RasterMoves-*-Linux-x86_64-CPU.AppImage
./RasterMoves-0.5.0-Linux-x86_64-CPU.AppImage
```

If FUSE is unavailable, the AppImage runtime supports `--appimage-extract-and-run`.
For an oversized CUDA AppImage, download its `…AppImage.download.sh` helper and run
`sh FILE.download.sh` in the intended download folder. It fetches only that release's
pieces over HTTPS, verifies each piece and the complete original AppImage, then makes
it executable. It preserves existing conflicting files and never launches the result
automatically. This path needs `curl` and `sha256sum` (or `shasum`), not Python.

On Apple Silicon macOS, open the `.pkg` to install `RasterMoves.app` in Applications.
The native executable's first launch asks for a project folder and remembers it for
later launches. Weights, provider caches and partial downloads are stored under that
project's `models/`; they are not written into Program Files, Applications or the
read-only AppImage. An explicit `--project-dir` remains available for controlled use.

## Run commands from the installer

On Windows, run `RasterMovesCLI.exe` from the installation directory. The CUDA
edition normally installs to the path shown below. Keep the project cache
outside the application directory.

~~~powershell
& "$env:LOCALAPPDATA\Programs\RasterMoves\CUDA\RasterMovesCLI.exe" image-to-video-models
& "$env:LOCALAPPDATA\Programs\RasterMoves\CUDA\RasterMovesCLI.exe" --cache-dir "./models" image-to-video --image still.png -o clip.mp4
~~~

On Linux, pass `--cli` to the AppImage. On macOS, pass it to the executable inside
the application bundle.

~~~sh
./RasterMoves-0.8.0-Linux-x86_64-CUDA.AppImage --cli image-to-video-models
/Applications/RasterMoves.app/Contents/MacOS/RasterMoves --cli image-to-video-models
~~~

The wizard and CLI catalogue are available in all editions. Running the current
image-to-video models requires a compatible NVIDIA GPU and the CUDA edition.

## Signing and published state

Every native `.build.json` records the exact source, format, runtime edition,
signature/notarization state, files and hashes. `NATIVE-BUILDS.json` combines the five
builds, and `SHA256SUMS` covers Python distributions, installers, data pieces, reports
and available screenshots. Files are kept below GitHub's 2 GiB per-asset limit.

Without signing credentials the Windows installer and macOS installer are unsigned;
the Apple Silicon application retains PyInstaller's ad-hoc signing. Windows/macOS
may therefore show their normal unrecognized-developer checks. No workflow disables
SmartScreen or Gatekeeper. Signing credentials are optional publication inputs, and
their absence is recorded rather than described as a signed/notarized release.

Repository secrets for optional signing:

| Windows | Apple Developer ID / notarization |
| --- | --- |
| `WINDOWS_SIGNING_PFX_BASE64` | `MACOS_CERTIFICATE_BASE64` (P12 containing both identities) |
| `WINDOWS_SIGNING_PFX_PASSWORD` | `MACOS_CERTIFICATE_PASSWORD` |
| | `MACOS_APPLICATION_IDENTITY`, `MACOS_INSTALLER_IDENTITY` |
| | `APPLE_ID`, `APPLE_TEAM_ID`, `APPLE_APP_SPECIFIC_PASSWORD` |

Only production release calls enable signing. Pull-request candidate builds do not
receive signing credentials. Certificates are imported into a temporary runner
location/keychain, used for the native package, then removed. Acquiring certificates,
accounts or paid services is not automated.

## Build and acceptance contract

`desktop-ci.yml` builds candidate installers for pull requests/manual runs.
`release.yml` invokes the same reusable `desktop.yml` on the exact tagged commit.
It freezes the wheel produced by the existing package checks, using pinned PyInstaller,
CPU/CUDA runtimes and checksum-pinned AppImage/Inno tools. The AppImage runtime is
pinned separately; Linux packages use the tool's supported Zstandard compression.

Each matrix job removes its isolated builder environment, generates its native
distribution, removes the unpackaged runtime, then tests the installed/extracted
artifact. Acceptance verifies HTTPS certificates, bundled metadata/manifests, PyTorch
and ONNX inference on original synthetic fixtures, native Torchvision operators, refinement-family imports,
native drag/drop, image/video GUI processing and clean closure. PyAV's bundled codecs
encode/decode a tiny 60 fps fixture, upscale it through the real model, and verify
source timestamps and copied audio packets in MP4. The GUI's Matroska output also
passes frame/dimension and audio-packet checks. The tests use small public
checksum-pinned models; neither those weights nor private song assets enter installers.
Windows acceptance also checks that uninstall preserves the external model project.
Each job retains a small `native-proof-*` artifact with its reports and any actual
GUI capture, so reviewers can inspect acceptance without downloading a large installer.

CUDA compilation/provider availability is checked on the hosted CPU runners. The
reports distinguish those checks from real NVIDIA hardware availability; a successful
CPU-host test does not establish GPU-driver performance. Optional refiners are
import-qualified without downloading multi-gigabyte diffusion checkpoints.

Production PyPI, GitHub and GHCR publication waits for all five native jobs. Failed
native builds retain bounded diagnostics and block publication. Optional TestPyPI
rehearsals preserve their Python-only route. Published tags/assets remain immutable;
recovery uses the same tested artifacts and reruns failed jobs, never replacement bytes.

The existing [actual GUI demonstration](https://github.com/kieransimkin/RasterMoves/blob/v0.4.0/docs/GUI.md)
shows version 0.4.0's download/comparison interface. Native 0.5.0 builds use that
interface with an edition label and project chooser; their CI captures/reports provide
the distinct native-package evidence.

Build references: [PyInstaller](https://pyinstaller.org/en/stable/usage.html),
[AppImage runtime](https://docs.appimage.org/user-guide/troubleshooting/fuse.html),
[Inno Setup disk spanning](https://jrsoftware.org/inno-setup/documentation/topic_setup_diskspanning.htm),
[Apple notarization](https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution),
[GitHub asset limits](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases).
