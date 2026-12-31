"""Optional generative refinement. Importing this module does not import Diffusers."""
from .api import Refiner, run_workflow
from .specs import Component, RefineOptions, RefinerSpec

__all__ = ["Refiner", "RefineOptions", "RefinerSpec", "Component", "run_workflow"]

# Lazy exports preserve import order for conditioning and core upscale users.
__all__ += ["OverscanGeometry", "OverscanOptions", "run_overscan_layer", "plan_pyramid", "advance_pyramid", "record_pyramid_review"]


def __getattr__(name):
    if name in {"OverscanGeometry", "OverscanOptions", "run_overscan_layer"}:
        from . import overscan
        return getattr(overscan, name)
    if name in {"plan_pyramid", "advance_pyramid", "record_pyramid_review"}:
        from . import semantic_pyramid
        return getattr(semantic_pyramid, name)
    raise AttributeError(name)
