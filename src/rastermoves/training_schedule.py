"""Deterministic learning-rate schedules for successful optimizer updates.

The step cursor already persisted by training recovery is the scheduler state.
Apply the rate immediately before AdamW (or GradScaler.step), not per sample.
No scheduler object, RNG, or stateful counter is needed.
"""
from __future__ import annotations

import math

from .errors import UpscaleError

SCHEDULES = ("constant", "linear", "cosine")
DEFAULT_MIN_RATIO = 0.1


def validate(options):
    schedule = getattr(options, "lr_schedule", "constant")
    warmup = getattr(options, "warmup_steps", 0)
    floor = getattr(options, "min_lr_ratio", DEFAULT_MIN_RATIO)
    if schedule not in SCHEDULES:
        raise UpscaleError("Choose learning-rate schedule constant, linear or cosine.")
    if type(warmup) is not int or not 0 <= warmup <= options.steps:
        raise UpscaleError("Warmup steps must be an integer between zero and total optimizer steps.")
    if type(floor) not in (int, float) or not math.isfinite(floor) or not 0 <= floor <= 1:
        raise UpscaleError("Minimum learning-rate ratio must be finite and between 0 and 1.")
    return schedule, warmup, floor


def rate(options, completed_steps):
    """Rate for the *next* update, indexed by the number already completed.

    Warmup uses (i+1)/warmup, reaching the base rate on its last update.
    Decay starts at the base and reaches the requested floor at the last
    update when there are at least two post-warmup updates. A single remaining
    update uses the base, including a one-step run. Constant ignores the floor.
    """
    schedule, warmup, floor = validate(options)
    if type(completed_steps) is not int or not 0 <= completed_steps < options.steps:
        raise UpscaleError("Learning-rate step cursor is outside the training run.")
    base = options.learning_rate
    if completed_steps < warmup:
        return base * ((completed_steps + 1) / warmup)
    remaining = options.steps - warmup
    if schedule == "constant" or remaining <= 1 or completed_steps == warmup:
        return base
    if completed_steps == options.steps - 1:
        return base * floor
    fraction = (completed_steps - warmup) / (remaining - 1)
    decay = 1 - fraction if schedule == "linear" else (1 + math.cos(math.pi * fraction)) / 2
    return base * (floor + (1 - floor) * decay)


def apply(optimizer, options, completed_steps):
    """Set all current AdamW groups to the scheduled rate; retry uses same rate."""
    lr = rate(options, completed_steps)
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def checkpoint_groups(groups, options, completed_steps):
    """Expected saved groups at a complete boundary, without mutating optimizer.

    All trainers initialize a single-rate AdamW optimizer. At step zero the
    initial group rate is the base (the schedule has not run). At later
    boundaries it is the rate of the last successful update. This keeps old
    constant-rate checkpoint validation strict, while accepting scheduled LRs.
    """
    lr = options.learning_rate if completed_steps == 0 else rate(options, completed_steps - 1)
    return [{**group, "lr": lr} for group in groups]
