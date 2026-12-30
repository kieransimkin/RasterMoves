"""Best-effort RasterMoves notification policy; never an inference gate."""
from contextlib import contextmanager
from contextvars import ContextVar
import logging
import time
from uuid import uuid4

from . import moves

log = logging.getLogger(__name__)
_suppress = ContextVar("rastermoves_suppress_nested_bitmaps", default=False)


@contextmanager
def suppress_intermediate_bitmaps():
    """Suppress nested previews only in this operation, not its producer socket."""
    token = _suppress.set(True)
    try:
        yield
    finally:
        _suppress.reset(token)


def publish_bitmap(bitmap, stage, **fields):
    if not _suppress.get():
        moves.publish_bitmap(bitmap, stage, **fields)


class OverscanProgress:
    """One stable measured progress card per invocation (including resume)."""

    def __init__(self):
        self.id = uuid4().hex
        self.revision = 0
        self.value = self.maximum = None
        self.last_value = None
        self.last_time = time.monotonic()
        self.produced = False

    def emit(self, summary, *, state="running"):
        try:
            from danceflow_vibeflow import cues
            args = dict(producer="RasterMoves", kind="overscan.progress",
                        subject="Registered overscan layer", summary=summary,
                        evidence="measurement" if self.value is not None else "metadata")
            if hasattr(cues, "checked_progress"):
                args["progress"] = dict(update_id=self.id, revision=self.revision,
                                        state=state, value=self.value, maximum=self.maximum)
            else:
                # Source checkout with an older producer: ordinary start and
                # terminal CUE only. Never simulate a progress card or flood a
                # legacy tray with per-tile popups.
                if self.revision and state == "running":
                    return
                args["details"] = {"status": state}
            cues.publish_cue(**args)
        except Exception as exc:
            log.debug("Overscan progress notification unavailable (%s)", type(exc).__name__)
        finally:
            self.revision += 1

    def tiles(self, count, total):
        self.value, self.maximum = count, total
        # Counts become visible only after the corresponding receipt is
        # verified. Coalesce fast cache checks and tiny consecutive tiles.
        now = time.monotonic()
        if (self.last_value is None or count == total or count-self.last_value >= 5
                or now-self.last_time >= 10):
            self.emit(f"Verified detail tiles: {count}/{total}")
            self.last_value, self.last_time = count, now

    def accepted_bitmap(self, full, crop_box):
        """One actual newly sealed nominal crop; never duplicate a cached final."""
        self.produced = True
        try:
            if moves.has_subscribers():
                with full.crop(crop_box) as nominal:
                    # This is the accepted nominal image, not a full overscan
                    # frame or a presentation blend. No large duplicate preview.
                    moves.publish_bitmap(nominal, "final", phase="registered_overscan",
                                         stream="accepted_nominal", workflow_role="output")
        except Exception as exc:
            log.debug("Overscan bitmap notification unavailable (%s)", type(exc).__name__)
