# Live bitmap pub/sub (`moves`)

RasterMoves delegates the service to its pinned release of [VibeFlow](https://github.com/kieransimkin/VibeFlow). It starts one Socket.IO 5 (Socket.IO protocol v5 / Engine.IO v4)
server with the RasterMoves producer identity per process, not per model or job. Other
DanceFlow producers in the same process use their own endpoints. VibeFlow 0.3.0
retains the legacy RasterMoves endpoint names and shared tray supervision. The CLI and desktop start it at entry;
Python callers start it on their first bitmap-producing operation. It listens
only on local IPC, never on a TCP port. A failure to start is logged and does
not prevent image processing. For headless use, set `VIBEFLOW_AUTOSTART=0`:
this disables the desktop tray launcher without disabling producer IPC.
With the corresponding VibeFlow producer update, remove any old
`RASTERMOVES_MOVES` or `VIBEFLOW_MOVES` overrides; they no longer suppress
the socket.

| Platform | Endpoint | Discovery descriptor |
|---|---|---|
| Windows | `\\.\pipe\RasterMoves-<PID>` | `%LOCALAPPDATA%\RasterMoves\ipc\<PID>.json` |
| Linux/macOS | `/tmp/rastermoves-<UID>/<PID>.sock` | `/tmp/rastermoves-<UID>/<PID>.json` |

The Windows pipe name is in the machine-wide named pipe namespace; POSIX uses
full-duplex Unix sockets rather than one-way FIFOs. Discovery is per account
so images and credentials are not shared with other logged-in users. On
Windows the descriptor inherits the account profile ACL; on POSIX the
registry is owner-only (0700), sockets and descriptors are 0600. Each
instance also requires a random token from its descriptor to authenticate a
Socket.IO connection. Do not expose descriptors to other users, print their
tokens or forward the IPC endpoint over the network. A normal process exit
removes its descriptor and POSIX socket. A killed process can leave a stale
descriptor; clients should attempt connection and verify the instance ID,
not assume a matching PID identifies the same process.

## Connect

Use `rastermoves.moves.discover()` to enumerate candidates. Each descriptor
contains `schema`, `pid`, `instance_id`, `endpoint`, `transport`, `token`,
`started_ns`. Use `aiohttp.NamedPipeConnector` on Windows (Proactor event
loop), `aiohttp.UnixConnector` on Linux/macOS, and a `socketio.AsyncClient`
with that session. Connect to `http://localhost` with
`transports=["websocket"]` and `auth={"token": descriptor["token"]}`.
This URL is an HTTP Host header; the connector opens the pipe/socket, not TCP.
Call `subscribe` with argument `"moves"`; a successful ACK returns `ok`,
`schema`, `instance_id`. `unsubscribe` with `"moves"` leaves the group.

Run the included monitor alongside a CLI or GUI job:

```sh
python examples/watch_moves.py live-bitmaps
```

It discovers and reconnects to running instances, retains all received PNGs,
and prints their sequence and placement. The example is a file receiver,
not a compositor or an application GUI. Install the updated package first.
The client explicitly raises its WebSocket receive-size limit for large PNGs.

For graphical image notifications and a persistent history, use `vibeflow` (the legacy `rastermoves-tray` command is an alias).
See the [Windows/macOS/Linux tray companion](MOVES_TRAY.md) for setup and limitations.

## Event contract (schema 1)

The `moves` group receives a Socket.IO event named `moves` with two arguments:

1. A JSON metadata object:
   - `schema`, `pid`, `instance_id`, `job_id`, `operation`, `sequence`,
     `timestamp_ns`, `stage`, `encoding` (`png`), `width`, `height`, `mode`.
   - `canvas`: `[width, height]`; `rect`: `[x, y, width, height]` in canvas
     pixels. These identify the bitmap's placement in the current stage's canvas.
   - Tiled passes include `pass_id`, `attempt`, `stream`, `tile_index`,
     `tile_count`, and where applicable `core` (canvas-space core rectangle).
     The halo/padded inference is attached in full. Clip to `core` to preview
     useful tile pixels; final feathered stitching may differ at overlaps.
   - Working-size diffusion events describe their own canvas. The final image
     is in requested output dimensions. Never assume that intermediate sizes
     match the final canvas.
2. Binary PNG attachment, **not** base64, filename, path, URL or a tensor.
   Normalized floating-point model outputs are rounded/clamped to 8-bit
   display pixels. Source metadata (e.g. EXIF) is not included.

Acknowledge each `moves` event after receiving it (Python Socket.IO returns
an ACK from the handler; JavaScript clients invoke the ACK callback). A
non-acknowledging subscriber is disconnected after five seconds. One frame
is in flight at a time, with at most eight subscribers. Healthy subscribers
receive frames in process-sequence order; there is no replay or durable
queue. A slow client can briefly delay processing, but cannot create an
unbounded producer queue. With no subscribers, the hot path skips encoding
and copying. If a subscriber joins mid-job it sees subsequent bitmaps only.

Stages: `inference`, `tile`, `stitched`, `working`, `final`. Raw decoded
inference bitmaps, halo/padded tiles, stitched outputs and final postprocessed
images are emitted at shared pipeline boundaries. Upscale RGB and alpha
passes are separate streams; a new `pass_id`/`attempt` after an OOM retry
invalidates the previous attempt's partial canvas. Refinement uses its own
pass and emits generated tiles (fully protected skipped tiles are not generated).
Each video frame is an independent upscale job. A chained refinement workflow
shares one job ID across its stages. Intermediate GPU latents are not bitmaps;
RasterMoves does not decode them solely for telemetry, nor does it observe
private intermediate buffers inside external restoration executables or
third-party models. Only validated model outputs are published (including
existing model safety checks). Source image loads, temporary mask preparation,
GUI thumbnails, and cached/reused files are not newly generated output bitmaps.
