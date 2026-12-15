# RasterMoves Tray

An independent desktop companion for the [local `moves` bitmap protocol](MOVES.md).
It does not load models, call a GPU, expose a TCP listener or upload images.
The tray discovers every running RasterMoves process under the current account,
connects to its native Windows named pipe or Unix-domain socket with Socket.IO,
and authenticates and subscribes automatically. It works across unrelated jobs
and projects, not just instances launched from the tray.

## Install and run

From a RasterMoves source checkout containing the bitmap IPC and tray changes:

```sh
python -m pip install -e '.[tray]'
rastermoves-tray
```

`python -m rastermoves.moves_tray` is equivalent. The extra uses Qt Widgets via
PySide6 Essentials. No PyTorch, ONNX Runtime or model download is required by the
tray itself. Windows uses the notification area, macOS the menu bar and Linux
a desktop-provided system tray. On Linux install your distribution's Qt/XCB
runtime libraries if needed; some GNOME/Wayland sessions require an AppIndicator
or system-tray extension. When no tray is available, the history window opens
instead; the notification controls and Quit button are available there too.

Normal RasterMoves CLI/GUI entry and first library image operation now attempt
to launch the tray automatically if it is absent. Install the `tray` extra for
CLI/library installations (the `gui` extra includes it), or configure an
absolute standalone tray executable via `RASTERMOVES_TRAY_EXECUTABLE`. The tray
stays running after the renderer exits. Starting it manually before a job is
still recommended when the very first bitmap matters: discovery is asynchronous
and there is no producer-side replay.

For a model-free visual test, launch the tray, then in another terminal run:

```sh
python examples/demo_tray.py
```

This emits four synthetic tiles, a stitched canvas and a final image over the
actual IPC server. They should all appear in history, with image previews.

## Account-wide singleton and heartbeat

The existing account-wide discovery directory also contains `tray.pid` (a
private JSON record containing the tray PID, process creation time, instance
identity, endpoint and authentication token) and `tray-start.lock` (a separate
OS-backed election lock managed by FileLock). Never manually remove the
election lock file during use. All
renderers and manually launched trays share this singleton, including across
projects and custom archive directories. Different OS accounts do not share private
bitmap streams; the tray uses the desktop session in which it was started.

- No PID file: immediately elect and launch a detached tray; a pending PID
  reservation prevents concurrent renderers from starting duplicate children.
- Existing PID file: connect to the tray's own endpoint, `\\.\pipe\RasterMovesTray-<PID>`
  on Windows or `tray-<PID>.sock` in the discovery directory on Linux/macOS.
  The authenticated local HTTP `/heartbeat` response supplies the owner's
  identity and a counter advanced every five seconds by its Qt event loop.
  No TCP listener is created; bitmap transfer continues over producer Socket.IO.
- Over 60 seconds without a new heartbeat: inspect the recorded process ID and
  creation time. A dead process or reused PID permits clearing the stale PID
  file/socket and launching a new tray under the election lock. A live process
  (including a hung or inaccessible process) is never killed or duplicated.
  The watchdog retries the check periodically and logs a warning.
- Graceful tray exit clears only its own PID file. If a renderer is still
  running, it automatically relaunches the tray at the next check. Set
  `RASTERMOVES_TRAY_AUTOSTART=0` on renderers to disable the watchdog (useful on
  headless servers or in tests); this does not disable the bitmap IPC service.
  `RASTERMOVES_MOVES=0` disables both. An invalid/unsafe PID file is not blindly
  removed; inspect it locally before removing it with every tray stopped.

The native desktop build can start its own tray-only entry point; a separately
installed standalone tray can be selected with the executable override. A
usable desktop session is required to display notifications. Missing tray
software, launch failures or IPC permission errors are logged without stopping
image processing. Failed launch attempts are rate-limited to one per minute
per supervising renderer; a stale PID reservation also observes the heartbeat
timeout. No automatic download or installation is performed.

## Notifications and history

- The tray icon opens a menu with connected PIDs, bitmap history, the archive
  folder, notification mode and Quit. Clicking the icon opens history on
  desktops that deliver tray activation events.
- A non-activating Qt popup displays the actual image thumbnail, stage, tile
  number (when available), dimensions and PID. It normally appears near the
  taskbar/menu bar. Click **View in history** to inspect the corresponding image,
  **×** to dismiss the current popup or **Pause popups** to silence them.
- **All bitmap notifications** is the default; **Final image notifications only**
  and **Pause notifications (keep receiving)** change the presentation, not the
  subscription or archive. The preference persists in Qt settings. The CLI
  supports `--show-history`, `--no-popups` and `--history-dir PATH`.
- Each preview appears for up to five seconds; in a burst it may be replaced
  by the next preview. The popup scheduler shows at most about 1.3 updates per
  second, retains at most 20 pending popup records, and coalesces older popup
  candidates during bursts. The history status reports coalesced previews.
  **The archive does not drop successfully received images when previews are
  coalesced.** It stores tiles, inference, working, stitched and final images.
- History supports following new images, paginating older entries, filtering
  final images, inspecting placement/sequence/model metadata and opening the
  original PNG in the system viewer. Uncheck Follow latest to inspect an older
  image without being pulled back to new frames. Preview decoding is performed
  in a single bounded worker; only QPixmap presentation occurs on the GUI thread.
- These are rich application-drawn notifications, not OS notification-center
  attachments: Windows, macOS and Linux notification APIs differ substantially
  in support for large images. Some compositors (especially Wayland) may ignore
  popup positioning, always-on-top or focus hints; the history remains usable.
  Native notification bubbles are used for receiver errors where supported.

## Archive and privacy

The original binary PNG bytes are preserved, without transcoding or downscaling.
The private archive defaults to the platform's RasterMoves user-data directory
with a `tray/` suffix (for example `%LOCALAPPDATA%\\RasterMoves\\tray` on Windows,
`~/Library/Application Support/RasterMoves/tray` on macOS,
`~/.local/share/RasterMoves/tray` on Linux). Each instance has its own
`images/<instance-id>/<sequence>.png` directory/file, independent of PID reuse.
`history.sqlite3` contains the metadata index. Only one tray runs per account, irrespective of the selected archive. A custom directory must be private to the current account.

There is no automatic eviction: monitor disk usage, especially when monitoring
many large tiles. To start a fresh archive, quit the tray and move the entire
archive directory (including SQLite files and `images/`) to a safe location, or
choose a new `--history-dir`. Do not delete individual images while a tray is
running if you want its index to remain complete. Windows profile permissions
and POSIX owner-only directory/file permissions keep the archive local to the
account. No discovery tokens are archived. Do not place private history in a
public/shared folder. An archive write failure is surfaced in the tray; producer
ACK flow control cannot recover a failed/missed event because schema 1 has no
replay. A crash between atomic PNG rename and DB commit may leave an unindexed
PNG; the file is still on disk and a duplicate event safely replaces it.

PNG messages have a 512 MiB receive limit and a 128 MP dimension limit. The
client validates envelope, identity, dimensions and placement before storage;
refinement tiles may include padding outside their logical canvas. Full pixel
decoding is deferred to the preview worker. Acknowledgements are returned after
file and index writes, not after preview rendering. Very slow disks or large
messages can exceed the producer's five-second ACK deadline; reconnects will
receive new events only. The producer service itself controls which bitmaps
are emitted, including its existing lack of private external-engine previews.

The tray connects only within its own OS/account IPC namespace. For example, a
native Windows tray cannot directly open a Unix socket in WSL; a Linux tray must
run in that environment or a separately designed authenticated relay is needed.

## Native builds and CI

Install the optional tray dependencies and PyInstaller, then build on the
platform you want to distribute to:

```sh
python -m pip install -e '.[tray]' 'pyinstaller>=6.12,<7'
python packaging/build_tray.py
```

The standalone build includes Qt and the IPC receiver, not neural-model
frameworks or weights. Outputs in `dist-tray/` are Windows ZIP, macOS `.app`
inside a tar.gz, or Linux executable directory inside a tar.gz. Extract the
whole archive before launching; the Linux executable needs a compatible desktop
and system libraries. macOS is an ad-hoc-signed menu-bar app, not notarized;
Windows is unsigned. Builds target the native architecture of the build runner.
The **Bitmap tray** GitHub Actions workflow runs the real pipe/socket and Qt
smoke tests, builds on Windows, macOS and Linux, and publishes downloadable
workflow artifacts. It does not publish releases or installers automatically.

```sh
python -m pytest -q tests/test_moves.py tests/test_moves_tray.py tests/test_moves_supervisor.py
```

The tray-specific tests cover exact binary archival, metadata filtering, PID
reuse, padded edge tiles, disk failures, history pagination, notification burst
coalescing, discovery/reconnect, real authenticated IPC, and offscreen Qt popup
rendering. The final two require the socket and Qt dependencies to be installed.

## Workflow image trees and assembled previews

Open **Open workflow images** from the tray menu, or **View workflow** on a
bitmap popup. The run selector includes normal RasterMoves jobs and explicitly
registered multi-process workflows. Expand a logical image node to inspect its
model calls, inference passes and separate RGB/alpha streams. Failed/retried
passes are separate canvases, never blended into the successful attempt.

Tile popups show the current assembled pass rather than just the last fragment.
The workflow window reconstructs all recorded fragments, including those whose
notifications were coalesced. Halos/padded borders are clipped to `core`; unknown
regions are transparent. Overlaps in a provisional preview use the most recent
core, not the producer's proprietary/model-specific blending or residual filter.
A stitched image or declared workflow output replaces that preview. Very large
outputs may be delivered as disjoint authoritative chunks. All original PNGs
remain in the archive. Select a canvas to export its native-resolution PNG up to
64 megapixels, or open the archived original for larger single-image outputs.
Preview rendering is bounded to 1600 × 1000 (2 MP maximum) and runs off the GUI
thread. The world coverage view places registered anchor/pan/atlas regions at
one selected zoom using normalized source coordinates; it is a diagnostic view,
not a recreation of FrameRudiments' camera, temporal opacity or seam algorithm.

### Registration API (compatible wire extension)

```python
from rastermoves.moves import workflow_scope, publish_bitmap

with workflow_scope("unique-render-run", "pan:32x", label="FrameRudiments zoom",
                    title="32× pan expansion", kind="pan", zoom=32,
                    parents=("anchor:left:16x",), world_xywh=(.25, .2, .1, .05)):
    # Existing nested RasterMoves calls automatically inherit the node metadata.
    # When the caller actually constructs a registered fragment:
    publish_bitmap(tile, "tile", workflow_role="fragment",
                   canvas=[4096, 2048], rect=[1024, 0, 512, 512])
    publish_bitmap(stitched, "final", workflow_role="output")
```

`workflow` is an optional object (`schema: 1`, `id`, `node`, `label`, `title`,
`kind`, `parents`, optional `zoom` and `world_xywh`). `id` identifies a particular
run, not a project name; `node` identifies the logical registered image. The
same ID can be explicitly shared by multiple cooperating producer processes.
The existing `job_id`, `pass_id`, `attempt`, `stream`, `canvas` and `rect` remain
local to each inference. `workflow_role` is `fragment`, `output`, `cached` or
`intermediate`; only the first three target the logical registered canvas.
A full `output`/`cached` image replaces the assembled fragments. Disjoint output
chunks use the same canvas and `tile_index`/`tile_count`; the last may have stage
`final`. No protocol version bump is necessary; older clients ignore the new
fields. No producer replay is added. Use a new run ID for a new generation, and
start the tray before beginning a render or importing checked cached outputs.
