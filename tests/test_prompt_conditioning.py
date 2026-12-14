from collections import OrderedDict
from dataclasses import dataclass

import pytest

from rastermoves.errors import UpscaleError
from rastermoves.refinement.diffusers_backend import prompt_conditioning
from rastermoves.refinement.specs import BUILTINS, RefineOptions


@dataclass
class Value:
    v: float

    def __add__(self, other):
        return Value(self.v + other.v)

    def __sub__(self, other):
        return Value(self.v - other.v)

    def __mul__(self, weight):
        return Value(self.v * weight)

    def lerp(self, other, ratio):
        return Value(self.v * (1 - ratio) + other.v * ratio)


class Pipe:
    _execution_device = "cpu"

    def __init__(self, family):
        self.calls = []
        self.family = family

    def encode_prompt(self, *, prompt, negative_prompt, device, num_images_per_prompt,
                      do_classifier_free_guidance):
        self.calls.append((prompt, negative_prompt, do_classifier_free_guidance))
        v = {"": 2, "fractal": 6, "knot": 8}[prompt]
        n = Value(-1 if negative_prompt == "fog" else -5) if do_classifier_free_guidance else None
        result = Value(v), n
        return (*result, Value(v * 2), n) if self.family == "sdxl" else result


@pytest.mark.parametrize("family", ["sd15", "sdxl"])
def test_prompt_interpolation_uses_model_encoded_endpoints_and_pooled_xl(family):
    pipe = Pipe(family)
    cache = OrderedDict()
    kwargs = dict(prompt="fractal", prompt_to="knot", negative_prompt="fog", negative_prompt_to="blur")
    assert prompt_conditioning(pipe, family, RefineOptions(**kwargs), cache) == {
        "prompt": "fractal", "negative_prompt": "fog"
    }
    result = prompt_conditioning(pipe, family, RefineOptions(**kwargs, prompt_mix=.25), cache)
    assert result["prompt_embeds"] == Value(6.5)
    assert result["negative_prompt_embeds"] == Value(-2)
    if family == "sdxl":
        assert result["pooled_prompt_embeds"] == Value(13)
    result = prompt_conditioning(pipe, family, RefineOptions(**kwargs, prompt_mix=.75), cache)
    assert result["prompt_embeds"] == Value(7.5)
    assert len(pipe.calls) == 2
    no_cfg = prompt_conditioning(pipe, family, RefineOptions(**kwargs, prompt_mix=.5, guidance=1), cache)
    assert no_cfg["negative_prompt_embeds"] is None
    assert len(pipe.calls) == 4
    assert prompt_conditioning(pipe, family, RefineOptions(**kwargs, prompt_mix=1), cache) == {
        "prompt": "knot", "negative_prompt": "blur"
    }


def test_default_target_is_inherited_but_explicit_empty_negative_is_not():
    pipe = Pipe("sd15")
    actual = prompt_conditioning(
        pipe, "sd15", RefineOptions(prompt="fractal", negative_prompt="fog",
                                    negative_prompt_to="", prompt_mix=.5), OrderedDict())
    assert actual["prompt_embeds"] == Value(6)
    assert pipe.calls == [("fractal", "fog", True), ("fractal", "", True)]


@pytest.mark.parametrize("opts", [RefineOptions(prompt_mix=.5),
                                  RefineOptions(prompt_to="knot", prompt_mix=float("nan")),
                                  RefineOptions(prompt_to=12)])
def test_prompt_mix_rejects_invalid_options(opts):
    with pytest.raises(UpscaleError, match="[Pp]rompt"):
        opts.validate(BUILTINS["sd15-tile"])


@pytest.mark.parametrize("family", ["sd15", "sdxl"])
def test_independent_strengths_can_amplify_both_or_remove_both(family):
    pipe = Pipe(family)
    cache = OrderedDict()
    base = dict(prompt="fractal", prompt_to="knot", negative_prompt="fog", negative_prompt_to="blur",
                prompt_mix=.25)
    both = prompt_conditioning(pipe, family, RefineOptions(**base, prompt_strength=1,
                                                           prompt_to_strength=1), cache)
    neither = prompt_conditioning(pipe, family, RefineOptions(**base, prompt_strength=0,
                                                              prompt_to_strength=0), cache)
    # Empty prompt is 2; Fractal adds 4 and Knot adds 6, without renormalizing.
    assert both["prompt_embeds"] == Value(12)
    assert neither["prompt_embeds"] == Value(2)
    assert both["negative_prompt_embeds"] == neither["negative_prompt_embeds"] == Value(-2)
    if family == "sdxl":
        assert both["pooled_prompt_embeds"] == Value(24)
        assert neither["pooled_prompt_embeds"] == Value(4)
    scaled = prompt_conditioning(pipe, family, RefineOptions(**base, prompt_strength=.5), cache)
    assert scaled["prompt_embeds"] == Value(5.5)
    assert len(pipe.calls) == 3


@pytest.mark.parametrize("opts", [RefineOptions(prompt_strength=-.1),
                                  RefineOptions(prompt_to_strength=.5),
                                  RefineOptions(prompt_to="knot", prompt_to_strength=True)])
def test_invalid_strengths_are_rejected(opts):
    with pytest.raises(UpscaleError, match="strength"):
        opts.validate(BUILTINS["sd15-tile"])
