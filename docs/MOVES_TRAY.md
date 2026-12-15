# VibeFlow desktop monitoring

The bitmap IPC server, subscriber, history, workflow compositor, tree UI, tray and watchdog are maintained in [VibeFlow](https://github.com/kieransimkin/VibeFlow), an independently released DanceFlow application. See the [project website](https://kieransimkin.co.uk/danceflow/), [VibeFlow releases](https://github.com/kieransimkin/VibeFlow/releases) and [full tray guide](https://github.com/kieransimkin/VibeFlow/blob/v0.1.0/docs/MOVES_TRAY.md).

RasterMoves requires exactly `danceflow-vibeflow==0.1.0`. Install the verified VibeFlow release before updating RasterMoves. There is no package download during renderer startup. The tray starts automatically; existing history, schema 1, registry, PID election, authenticated heartbeat and preferences retain their old paths. The frozen RasterMoves app launches its bundled released dependency via `--vibeflow`; `--bitmap-tray` remains supported. Manual launch: `vibeflow`. The previous `rastermoves-tray` command remains an alias. Configure `VIBEFLOW_EXECUTABLE` for an independently installed native executable, or set `VIBEFLOW_AUTOSTART=0` for headless use. Legacy RasterMoves environment variables remain valid.

## Registration API (compatible wire extension)

Existing RasterMoves and FrameRudiments imports remain source-compatible. The `rastermoves.moves`, `moves_receiver`, `moves_supervisor`, `moves_composite`, `moves_workflow`, `moves_tree_ui` and `moves_tray` modules alias the same VibeFlow module objects, so there is only one process-local service, context and implementation. New independent consumers can import `danceflow_vibeflow.moves`. Workflow schemas and metadata are specified in the [VibeFlow guide](https://github.com/kieransimkin/VibeFlow/blob/v0.1.0/docs/MOVES_TRAY.md#registration-api-compatible-wire-extension).

Start VibeFlow before running `python examples/demo_tray.py` to see synthetic bitmaps. During migration stop the old producers, quit the old tray, then launch RasterMoves again. No private archive migration is necessary. Native VibeFlow build and release verification are performed in VibeFlow CI; RasterMoves retains integration checks.
