"""Mix the two independent CPU noise streams used by a diffusion tile."""
from __future__ import annotations

import math
from contextlib import contextmanager

from ..errors import UpscaleError


@contextmanager
def mix_noise(torch, generator, next_seed: int, position: float):
    """Apply an equal-power crossfade only to draws from this tile's generator.

    Diffusers calls randn_tensor for the VAE posterior, initial noise and
    stochastic scheduler draws. Follow each matching draw in order, preserving
    dtype, shape and device. Other generators and other threads are untouched.
    """
    if not 0 < position < 1:
        raise UpscaleError("Noise interpolation requires a fractional seed.")
    other = torch.Generator(device="cpu").manual_seed(next_seed)
    a, b = math.cos(position * math.pi / 2), math.sin(position * math.pi / 2)

    class TileNoise(torch.overrides.TorchFunctionMode):
        draws = 0

        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            value = func(*args, **kwargs)
            if func is not torch.randn or kwargs.get("generator") is not generator:
                return value
            if kwargs.get("out") is not None:
                raise UpscaleError("Unsupported in-place diffusion noise draw.")
            second = func(*args, **{**kwargs, "generator": other})
            self.draws += 1
            return value.mul(a).add_(second, alpha=b)

    with TileNoise() as mode:
        yield mode
    if not mode.draws:
        raise UpscaleError("The diffusion runtime did not use the requested noise interpolation.")
