"""Compatibility alias: implementation is owned by the released VibeFlow package."""
import sys
from danceflow_vibeflow import moves_receiver as _implementation

sys.modules[__name__] = _implementation
