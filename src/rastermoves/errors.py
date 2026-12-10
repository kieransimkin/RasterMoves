class UpscaleError(Exception):
    """An actionable, user-facing error."""

class DownloadError(UpscaleError):
    pass

class DownloadCancelled(UpscaleError):
    """A caller cancelled a download; never retry another mirror automatically."""

class IntegrityError(DownloadError):
    pass

class UnsupportedModelError(UpscaleError):
    pass

class BackendOOM(UpscaleError):
    """Device memory exhaustion; the tiler may retry with smaller tiles."""
