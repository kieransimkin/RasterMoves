"""Seed contracts cover tiled and whole-image prediction without process RNG."""
import argparse

import numpy as np
import pytest

from rastermoves.cli import parser
from rastermoves.errors import UpscaleError
from rastermoves.randomness import MAX_SEED, seed_behavior, tile_seed
from rastermoves.tiling import upscale_array


class Deterministic:
    scale = 2
    input_channels = output_channels = 1
    tiling = 'supported'
    accepts_inference_seed = False

    def predict(self, image):
        return np.repeat(np.repeat(image, self.scale, axis=0), self.scale, axis=1)


class Seeded(Deterministic):
    accepts_inference_seed = True

    def __init__(self):
        self.seeds = []

    def predict_seeded(self, image, *, seed):
        self.seeds.append(seed)
        return self.predict(image) * .8 + np.random.default_rng(seed).random() * .2


@pytest.mark.parametrize('tile', [0, 8])
def test_local_seed_is_repeatable_and_never_changes_global_rng(tile):
    model = Seeded()
    source = np.zeros((17, 22, 1), dtype=np.float32)
    before = np.random.get_state()
    first = upscale_array(source, model, tile=tile, overlap=2, pad=2, seed=MAX_SEED)
    first_tokens = model.seeds[:]
    model.seeds.clear()
    repeat = upscale_array(source, model, tile=tile, overlap=2, pad=2, seed=MAX_SEED)
    assert np.array_equal(first, repeat)
    assert first_tokens == model.seeds
    assert len(set(model.seeds)) == len(model.seeds)
    different = upscale_array(source, model, tile=tile, overlap=2, pad=2, seed=MAX_SEED-1)
    assert not np.array_equal(first, different)
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]


def test_colour_and_alpha_have_separate_generators():
    assert tile_seed(0, 0, 0, 'rgb') != tile_seed(0, 0, 0, 'alpha')


def test_deterministic_or_undeclared_backend_is_never_silently_seeded():
    model = Deterministic()
    assert seed_behavior(model, 3) == 'not-applicable'
    source = np.ones((2, 2, 1),dtype=np.float32)
    assert np.array_equal(upscale_array(source, model), upscale_array(source, model, seed=300))
    model.accepts_inference_seed = None
    with pytest.raises(UpscaleError,match='no seed contract'):
        upscale_array(source,model,seed=1)
    with pytest.raises(UpscaleError,match='Seed'):
        upscale_array(source,model,seed=MAX_SEED+1)


def test_cli_distinguishes_refiner_seed_from_model_seed():
    args: argparse.Namespace = parser().parse_args(
        ['upscale','in.png','-o','out.png','--upscale-seed',str(MAX_SEED),
         '--refiner','sd15-tile','--seed','345'])
    assert args.upscale_seed == MAX_SEED
    assert args.seed == 345
    assert parser().parse_args(['video','in.mp4','-o','out.mp4','--upscale-seed','9']).upscale_seed == 9
