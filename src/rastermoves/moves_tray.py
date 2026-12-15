"""Compatibility alias: implementation is owned by the released VibeFlow package."""
import sys
from danceflow_vibeflow import moves_tray as _implementation

if __name__ == "__main__":
    raise SystemExit(_implementation.main())

sys.modules[__name__] = _implementation
