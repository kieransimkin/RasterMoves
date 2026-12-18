"""Fractional refinement seeds must change noise before the diffusion model runs."""
import math

import numpy as np
import pytest
from PIL import Image

from rastermoves.errors import UpscaleError
from rastermoves.refinement.cli import parse_seed
from rastermoves.refinement.noise import mix_noise
from rastermoves.refinement.specs import RefineOptions
from rastermoves.refinement.tiles import refine_tiles, tile_seed


def test_cli_seed_preserves_integer_precision_and_fractions():
    assert type(parse_seed("9223372036854775807")) is int
    assert parse_seed("9223372036854775807") == 2**63 - 1
    assert parse_seed("1842.25") == 1842.25


def test_tile_pairs_use_the_same_coordinates_even_after_a_masked_tile():
    image = Image.new("RGB", (128, 64))
    protect = np.zeros((64, 128), dtype=np.float32)
    protect[:, :64] = 1
    draws = []

    def sample(tile, *, options, seed, **kwargs):
        draws.append((seed, kwargs))
        return tile.copy(), {"executed_denoising_steps": 1}

    for value in (1842, 1842.0, 1842.25, 1842.75, 1843):
        _, report = refine_tiles(image, sample, RefineOptions(seed=value, overlap=0), tile=64, protection=protect)
        assert report["executed_denoising_steps"] == 1
        if value % 1:
            assert report["tiles"][1]["seed_mix"] == value % 1
            assert report["tiles"][1]["next_seed"] == tile_seed(1843, 64, 0)
    a, b = tile_seed(1842, 64, 0), tile_seed(1843, 64, 0)
    assert draws == [(a, {}), (a, {}), (a, {"next_seed": b}), (a, {"next_seed": b}), (b, {})]


@pytest.mark.parametrize("position", [.01, .25, .5, .75, .99])
def test_real_generator_streams_repeat_with_unit_variance_and_isolation(position):
    torch = pytest.importorskip("torch")
    def gen(seed):
        return torch.Generator(device="cpu").manual_seed(seed)
    def draw(g):
        return torch.randn((1, 4, 64, 64), generator=g)
    a, b, unrelated = gen(9), gen(10), gen(22)
    control_a, control_b, control_c = gen(9), gen(10), gen(22)
    with mix_noise(torch, a, 10, position) as mode:
        for _ in range(3):
            actual = draw(a)
            x = draw(control_a)
            y = draw(control_b)
            theta = position * math.pi / 2
            assert torch.allclose(actual, math.cos(theta)*x + math.sin(theta)*y, atol=1e-6)
            assert abs(actual.std().item() - 1) < .035
            assert torch.equal(draw(unrelated), draw(control_c))
            assert torch.equal(draw(b), y)
    assert mode.draws == 3
    assert torch.equal(draw(a), draw(control_a))


def test_no_silent_fallback_and_restore_on_failure():
    torch = pytest.importorskip("torch")
    driver = torch.Generator(device="cpu").manual_seed(12)
    with pytest.raises(UpscaleError, match="did not use"), mix_noise(torch, driver, 13, .3):
        pass
    with pytest.raises(RuntimeError, match="interrupted"), mix_noise(torch, driver, 13, .3):
        raise RuntimeError("interrupted")
    assert torch.equal(torch.randn(100, generator=driver),
                       torch.randn(100, generator=torch.Generator(device="cpu").manual_seed(12)))
