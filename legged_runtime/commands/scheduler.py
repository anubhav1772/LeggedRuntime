from bisect import bisect_right
from collections.abc import Mapping
from copy import deepcopy
from math import isclose, isfinite
from numbers import Integral, Real

import numpy as np


class CommandScheduler:
    """Piecewise-constant numeric commands on an integer policy-step clock.

    Missing command fields carry forward from the preceding segment (or the
    deployment defaults for the first segment). The input schema is defined
    by default_commands, not by robot or policy type.
    """

    def __init__(self, sequence, default_commands, policy_dt):
        if isinstance(policy_dt, bool) or not isinstance(policy_dt, Real) or not isfinite(policy_dt) or policy_dt <= 0:
            raise ValueError("policy_dt must be finite and positive")
        if not isinstance(sequence, list) or not sequence:
            raise ValueError("Schedule sequence must be a nonempty list")
        if not isinstance(default_commands, Mapping) or not default_commands:
            raise ValueError("default_commands must be a nonempty mapping")

        self.policy_dt = float(policy_dt)
        current = {key: self._numeric(value, key) for key, value in default_commands.items()}
        shapes = {key: np.shape(value) for key, value in current.items()}
        self._segments = []
        self._end_steps = []
        total_steps = 0

        for index, segment in enumerate(sequence):
            if not isinstance(segment, Mapping) or set(segment) - {"duration", "commands", "label"}:
                raise ValueError(f"Invalid schedule segment {index}")
            duration = segment.get("duration")
            if isinstance(duration, bool) or not isinstance(duration, Real) or not isfinite(duration) or duration <= 0:
                raise ValueError(f"Segment {index}: duration must be finite and positive")
            ratio = duration / self.policy_dt
            if not isfinite(ratio):
                raise ValueError(f"Segment {index}: duration is too large")
            steps = round(ratio)
            if steps < 1 or not isclose(ratio, steps, rel_tol=0.0, abs_tol=1e-7):
                raise ValueError(f"Segment {index}: duration must be a multiple of policy_dt={self.policy_dt}")

            updates = segment.get("commands")
            if not isinstance(updates, Mapping):
                raise ValueError(f"Segment {index}: commands must be a mapping")
            for key, value in updates.items():
                if key not in shapes:
                    raise ValueError(f"Segment {index}: unknown command '{key}'")
                value = self._numeric(value, key)
                if np.shape(value) != shapes[key]:
                    raise ValueError(f"Segment {index}: command '{key}' must have shape {shapes[key]}")
                current[key] = value

            label = segment.get("label", f"segment_{index}")
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"Segment {index}: label must be a nonempty string")
            total_steps += steps
            self._end_steps.append(total_steps)
            self._segments.append({"label": label, "duration": steps * self.policy_dt, "commands": deepcopy(current)})

    @staticmethod
    def _numeric(value, key):
        """Validate finite numeric scalars or arrays and return YAML-safe values."""
        array = np.asarray(value)
        if array.dtype.kind not in "iuf" or array.size == 0 or not np.all(np.isfinite(array)):
            raise ValueError(f"Command '{key}' must contain finite numeric values")
        return array.tolist()

    @property
    def total_steps(self):
        return self._end_steps[-1]

    @property
    def duration(self):
        return self.total_steps * self.policy_dt

    def segment_index(self, step):
        if isinstance(step, bool) or not isinstance(step, Integral) or not 0 <= step < self.total_steps:
            raise IndexError(f"Policy step must be an integer in [0, {self.total_steps})")
        return bisect_right(self._end_steps, step)

    def commands_at(self, step):
        return deepcopy(self._segments[self.segment_index(step)]["commands"])

    def label_at(self, step):
        return self._segments[self.segment_index(step)]["label"]

    def to_config(self):
        """Return the full resolved schedule for reproducible experiment export."""
        return {"sequence": deepcopy(self._segments)}
