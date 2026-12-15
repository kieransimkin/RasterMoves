"""Single-sample microbatches with deterministic effective batch boundaries.

The recovery cursor counts complete optimizer attempts, not microbatches. A
cancelled, incomplete group is never checkpointed. Each sample contributes an
equally weighted mean loss, even when video clips have different frame counts.
"""
from .errors import UpscaleError

MAX_ACCUMULATION = 64


def size(options):
    count = getattr(options, "gradient_accumulation", 1)
    if type(count) is not int or not 1 <= count <= MAX_ACCUMULATION:
        raise UpscaleError(f"Gradient accumulation must be 1–{MAX_ACCUMULATION} samples per optimizer step.")
    return count


def samples(data, order, rng, attempt, count, cancel, *, first_shuffled=False):
    """Yield a full group, reshuffling at sample-level epoch boundaries.

    SD historically shuffles before recovery initialization; the other trainers
    shuffle at the first sample. Keep both conventions for old checkpoints.
    """
    if not data or len(data) != len(order):
        raise UpscaleError("Training requires a nonempty, matching sample inventory.")
    for index in range(attempt * count, (attempt + 1) * count):
        cancel()
        if index % len(order) == 0 and (index or not first_shuffled):
            rng.shuffle(order)
        yield data[order[index % len(order)]]


def mean_contribution(loss, count):
    # Preserve the exact original graph in the default single-sample case.
    return loss if count == 1 else loss / count
