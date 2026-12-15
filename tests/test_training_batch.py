"""Effective-batch settings and sample cursor contracts, without model downloads."""
from dataclasses import asdict
import random
from types import SimpleNamespace

import pytest

from rastermoves import training_batch as batch
from rastermoves.errors import UpscaleError


@pytest.mark.parametrize("invalid", [0, -1, 65, 1.5, True, "4", None])
def test_invalid_size(invalid):
    with pytest.raises(UpscaleError, match="accumulation"):
        batch.size(SimpleNamespace(gradient_accumulation=invalid))
    from rastermoves.training import TrainingOptions
    with pytest.raises(UpscaleError, match="accumulation"):
        TrainingOptions(gradient_accumulation=invalid).validate()


def test_default_and_maximum():
    from rastermoves.training import TrainingOptions
    assert batch.size(SimpleNamespace()) == 1
    assert TrainingOptions().validate().gradient_accumulation == 1
    assert TrainingOptions(gradient_accumulation=64).validate().gradient_accumulation == 64
    assert asdict(TrainingOptions())["gradient_accumulation"] == 1


@pytest.mark.parametrize("first_shuffled", [False, True])
def test_sampler_crosses_epochs_without_dropping_samples(first_shuffled):
    def sequence(count):
        data = list(range(3))
        order = data.copy()
        rng = random.Random(42)
        if first_shuffled:
            rng.shuffle(order)
        out = []
        for attempt in range(12 // count):
            out.extend(batch.samples(data, order, rng, attempt, count, lambda: None,
                                     first_shuffled=first_shuffled))
        return out, rng.getstate(), order
    expected = sequence(1)
    assert sequence(4) == expected
    assert all(sorted(expected[0][start:start + 3]) == [0, 1, 2] for start in range(0, 12, 3))


def test_cli_alias_and_resume_cannot_override():
    import argparse
    from rastermoves.training_cli import add_arguments
    parser = argparse.ArgumentParser()
    add_arguments(parser.add_subparsers(dest="command", required=True))
    assert parser.parse_args(["training", "run", "portraits"]).gradient_accumulation == 1
    assert parser.parse_args(["training", "run", "portraits", "--effective-batch-size", "4"]).gradient_accumulation == 4
    assert parser.parse_args(["training", "continue", "portraits", "id", "--steps", "10"]).gradient_accumulation is None
    assert parser.parse_args(["training", "continue", "portraits", "id", "--steps", "10",
                              "--gradient-accumulation", "8"]).gradient_accumulation == 8
    with pytest.raises(SystemExit):
        parser.parse_args(["training", "resume", "portraits", "id", "--gradient-accumulation", "4"])
