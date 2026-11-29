from pathlib import Path

import numpy as np
import pytest
import yaml

from legged_runtime.commands.scheduler import CommandScheduler


DEFAULTS = {"velocity": [0.0, 0.0, 0.0], "height": 0.8}


def make_scheduler():
    sequence = [
        {"label": "standing", "duration": 0.04, "commands": {}},
        {"label": "walking", "duration": 0.06, "commands": {"velocity": [0.5, 0, 0]}},
        {"label": "lower", "duration": 0.02, "commands": {"height": 0.7}},
    ]
    return CommandScheduler(sequence, DEFAULTS, 0.02)


def test_boundaries_and_duration():
    scheduler = make_scheduler()
    assert scheduler.total_steps == 6
    assert scheduler.duration == pytest.approx(0.12)
    assert [scheduler.segment_index(step) for step in range(6)] == [0, 0, 1, 1, 1, 2]
    assert scheduler.label_at(2) == "walking"
    for step in (-1, 6, 1.5, True):
        with pytest.raises(IndexError):
            scheduler.commands_at(step)


def test_carry_forward_and_copy():
    scheduler = make_scheduler()
    assert scheduler.commands_at(0) == DEFAULTS
    assert scheduler.commands_at(2) == {"velocity": [0.5, 0, 0], "height": 0.8}
    assert scheduler.commands_at(5) == {"velocity": [0.5, 0, 0], "height": 0.7}
    command = scheduler.commands_at(2)
    command["velocity"][0] = 100
    assert scheduler.commands_at(2)["velocity"][0] == 0.5
    assert DEFAULTS["velocity"][0] == 0.0


def test_resolved_schedule_roundtrip():
    scheduler = make_scheduler()
    saved = yaml.safe_load(yaml.safe_dump(scheduler.to_config()))
    reconstructed = CommandScheduler(saved["sequence"], DEFAULTS, 0.02)
    assert reconstructed.to_config() == scheduler.to_config()
    for step in range(scheduler.total_steps):
        assert reconstructed.commands_at(step) == scheduler.commands_at(step)


@pytest.mark.parametrize("duration", [0, -1, float("nan"), float("inf"), 0.03, "2", True])
def test_invalid_duration(duration):
    with pytest.raises(ValueError):
        CommandScheduler([{"duration": duration, "commands": {}}], DEFAULTS, 0.02)


@pytest.mark.parametrize("commands", [
    {"unknown": 1}, {"velocity": [0.5]}, {"velocity": [0, 0, float("nan")]},
    {"height": "0.7"}, {"height": [0.7]}, {"height": True}, None,
])
def test_invalid_command(commands):
    with pytest.raises(ValueError):
        CommandScheduler([{"duration": 1.0, "commands": commands}], DEFAULTS, 0.02)


def test_empty_schedule():
    with pytest.raises(ValueError):
        CommandScheduler([], DEFAULTS, 0.02)


def test_different_embodiment_schema():
    defaults = {"gait_frequency": 2.0, "foot_targets": [[0, 0], [0, 0]]}
    sequence = [{"duration": 0.1, "commands": {"gait_frequency": 2.5}}]
    scheduler = CommandScheduler(sequence, defaults, 0.01)
    assert scheduler.total_steps == 10
    assert scheduler.commands_at(0)["gait_frequency"] == 2.5
    np.testing.assert_array_equal(scheduler.commands_at(0)["foot_targets"], defaults["foot_targets"])


@pytest.mark.parametrize("name, duration, steps", [
    ("velocity_transitions", 20, 1000), ("lateral_transitions", 20, 1000),
    ("whole_body_transitions", 15, 750),
])
def test_example_schedules(name, duration, steps):
    root = Path(__file__).resolve().parents[1]
    with (root / "configs/experiments" / f"{name}.yaml").open() as f:
        sequence = yaml.safe_load(f)["sequence"]
    defaults = {"velocity": [0, 0, 0], "whole_body": [0.2, 0.25, 0.15, 0.2, -0.25, 0.15, 0, 0, 0, 0.8]}
    scheduler = CommandScheduler(sequence, defaults, 0.02)
    assert scheduler.duration == pytest.approx(duration)
    assert scheduler.total_steps == steps
    assert scheduler.segment_index(steps - 1) == len(sequence) - 1
