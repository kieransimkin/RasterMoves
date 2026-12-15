"""No-download schedule values, actual optimizer rates and boundary integrity."""
from dataclasses import replace
from types import SimpleNamespace
import math

import pytest

from rastermoves import training_schedule as schedule, training_checkpoint as cp
from rastermoves.errors import DownloadCancelled, UpscaleError
from test_training_checkpoint import ROUTES, toy, dataset, objective, noop, stop


@pytest.mark.parametrize("kind,expected", [
    ("constant", [0.5, 1, 1, 1, 1, 1]),
    ("linear", [0.5, 1, 1, 0.7, 0.4, 0.1]),
    ("cosine", [0.5, 1, 1, 0.775, 0.325, 0.1]),
])
def test_schedule_values(kind, expected):
    from rastermoves.training import TrainingOptions
    opts = TrainingOptions(steps=6, learning_rate=0.001, lr_schedule=kind, warmup_steps=2).validate()
    assert [schedule.rate(opts, i) for i in range(opts.steps)] == pytest.approx([0.001 * x for x in expected])


@pytest.mark.parametrize("kind", schedule.SCHEDULES)
def test_schedule_edges_and_legacy_defaults(kind):
    from rastermoves.training import TrainingOptions
    one = TrainingOptions(steps=1, lr_schedule=kind, min_lr_ratio=0).validate()
    assert schedule.rate(one, 0) == one.learning_rate
    all_warm = replace(one, steps=3, warmup_steps=3)
    assert [schedule.rate(all_warm, i) for i in range(3)] == pytest.approx([one.learning_rate / 3, 2 * one.learning_rate / 3, one.learning_rate])
    one_decay = replace(all_warm, warmup_steps=2)
    assert schedule.rate(one_decay, 2) == one.learning_rate
    no_warm = replace(all_warm, warmup_steps=0)
    assert schedule.rate(no_warm, 2) == (one.learning_rate if kind == "constant" else 0)
    flat = replace(no_warm, min_lr_ratio=1)
    assert all(schedule.rate(flat, i) == one.learning_rate for i in range(3))
    old = SimpleNamespace(steps=3, learning_rate=0.0001)
    assert [schedule.rate(old, i) for i in range(3)] == [old.learning_rate] * 3
    for index in (-1, 3, True, 1.2):
        with pytest.raises(UpscaleError, match="cursor"):
            schedule.rate(old, index)


@pytest.mark.parametrize("settings", [
    {"lr_schedule": "unknown"}, {"warmup_steps": -1}, {"warmup_steps": 7},
    {"warmup_steps": True}, {"warmup_steps": 1.5}, {"min_lr_ratio": -0.1},
    {"min_lr_ratio": 1.1}, {"min_lr_ratio": math.nan}, {"min_lr_ratio": math.inf},
    {"min_lr_ratio": True}, {"min_lr_ratio": "0.1"},
])
def test_invalid_settings(settings):
    from rastermoves.training import TrainingOptions
    with pytest.raises(UpscaleError):
        TrainingOptions(steps=6, **settings).validate()


@pytest.mark.parametrize("route,model_id", ROUTES)
@pytest.mark.parametrize("kind", schedule.SCHEDULES)
def test_all_optimizer_routes_use_actual_scheduled_rates(route, model_id, kind, monkeypatch):
    torch = pytest.importorskip("torch")
    from rastermoves.training import TrainingOptions
    opts = TrainingOptions(model=model_id, steps=6, gradient_accumulation=4, lr_schedule=kind, warmup_steps=2)
    original = torch.optim.AdamW
    used = []
    class RecordingAdamW(original):
        def step(self, *args, **kwargs):
            used.append(self.param_groups[0]["lr"])
            return super().step(*args, **kwargs)
    monkeypatch.setattr(torch.optim, "AdamW", RecordingAdamW)
    torch.manual_seed(17)
    model = toy(torch, route)
    gen = torch.Generator().manual_seed(31)
    reports = []
    assert objective(torch, route, model, opts, dataset(torch, route), gen,
                     lambda pct, msg: reports.append(msg), noop) == opts.steps
    expected = [schedule.rate(opts, i) for i in range(opts.steps)]
    assert used == expected
    assert len(reports) == len(expected)
    assert all(f"lr {rate:.6g}" in msg for rate, msg in zip(expected, reports))


def test_step_zero_recovery_and_wrong_saved_lr_rejected(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from rastermoves.training import TrainingOptions
    opts = TrainingOptions(model="sd15", steps=4, lr_schedule="cosine", warmup_steps=2, checkpoint_every=1)
    def run(resumed, cancel=noop):
        torch.manual_seed(17)
        net = toy(torch, "sd")
        gen = torch.Generator().manual_seed(31)
        with cp.scope(tmp_path, "identity", 1, resumed=resumed):
            data = cp.prepare_data(lambda: dataset(torch, "sd"), torch, noop, noop)
            return objective(torch, "sd", net, opts, data, gen, noop, cancel)
    # Stop before the first update; recovery must accept the untouched base LR.
    with pytest.raises(DownloadCancelled):
        run(False, stop)
    assert cp.peek(tmp_path / cp.STATE, "identity")["step"] == 0
    assert run(True) == opts.steps
    state, header = cp._read(tmp_path / cp.STATE, "state", "identity", torch)
    assert state["optimizer"]["param_groups"][0]["lr"] == schedule.rate(opts, opts.steps - 1)
    # A valid tensor/checksum container with an incorrect scheduled LR still fails.
    state["optimizer"]["param_groups"][0]["lr"] = opts.learning_rate
    cp._write(tmp_path / cp.STATE, "state", "identity", state, torch,
              step=header["step"], cache_sha256=header["cache_sha256"])
    with pytest.raises(UpscaleError, match="scheduled learning rate"):
        run(True)


def test_cli_schedule_defaults_and_continuation_options():
    import argparse
    from rastermoves.training_cli import add_arguments
    parser = argparse.ArgumentParser()
    add_arguments(parser.add_subparsers(dest="command", required=True))
    a = parser.parse_args(["training", "run", "portraits"])
    assert (a.lr_schedule, a.warmup_steps, a.min_lr_ratio) == ("constant", 0, 0.1)
    a = parser.parse_args(["training", "continue", "portraits", "id", "--steps", "10"])
    assert (a.lr_schedule, a.warmup_steps, a.min_lr_ratio) == (None, None, None)
    a = parser.parse_args(["training", "continue", "portraits", "id", "--steps", "10", "--lr-schedule", "cosine", "--warmup-steps", "2", "--min-lr-ratio", "0.2"])
    assert (a.lr_schedule, a.warmup_steps, a.min_lr_ratio) == ("cosine", 2, 0.2)
    with pytest.raises(SystemExit):
        parser.parse_args(["training", "resume", "portraits", "id", "--lr-schedule", "cosine"])
