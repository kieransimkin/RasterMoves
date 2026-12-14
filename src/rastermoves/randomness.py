"""Explicit local seed contracts; never reseed the process RNG."""
from hashlib import sha256

from .errors import UpscaleError

MAX_SEED = 2**63 - 1


def validate_seed(seed):
    if seed is not None and (type(seed) is not int or not 0 <= seed <= MAX_SEED):
        raise UpscaleError("Seed must be an integer from 0 through 2**63-1.")
    return seed


def seed_behavior(model, seed):
    """Report whether the loaded backend actually consumes the requested seed."""
    validate_seed(seed)
    if seed is None:
        return "not-requested"
    if callable(getattr(model, "predict_seeded", None)):
        return "local-generator"
    if getattr(model, "accepts_inference_seed", None) is False:
        return "not-applicable"
    raise UpscaleError("This backend has no seed contract. Use a deterministic model, "
                       "omit the seed, or choose a backend implementing predict_seeded.")


def tile_seed(seed, x, y, stream):
    data = f"rastermoves-upscale-v1:{seed}:{stream}:{x}:{y}".encode("ascii")
    return int.from_bytes(sha256(data).digest()[:8], "big") & MAX_SEED
