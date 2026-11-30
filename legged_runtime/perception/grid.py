"""Shared yaw-aligned terrain grid; no simulation or rendering dependencies."""
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import yaml


@dataclass(frozen=True)
class TerrainGrid:
    x_range: tuple = (-0.8, 0.8)
    y_range: tuple = (-0.5, 0.5)
    resolution: float = 0.1

    def __post_init__(self):
        r = float(self.resolution)
        if not np.isfinite(r) or r <= 0:
            raise ValueError("resolution must be finite and positive")
        object.__setattr__(self, "resolution", r)
        for name in ("x_range", "y_range"):
            bounds = np.asarray(getattr(self, name), dtype=float)
            if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[1] < bounds[0]:
                raise ValueError(f"{name} must contain two ordered finite bounds")
            n = (bounds[1] - bounds[0]) / r
            if not np.isfinite(n) or n > 10000 or not np.isclose(n, round(n), rtol=0, atol=1e-7):
                raise ValueError(f"{name} span must be an integer multiple of resolution")
            object.__setattr__(self, name, tuple(bounds.tolist()))
        if np.prod(self.shape) > 1000000:
            raise ValueError("Terrain grid is too large")

    @property
    def shape(self):
        return tuple(round((b[1] - b[0]) / self.resolution) + 1 for b in (self.x_range, self.y_range))

    @property
    def xy(self):
        x = np.linspace(*self.x_range, self.shape[0])
        y = np.linspace(*self.y_range, self.shape[1])
        return np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1)

    @classmethod
    def from_config(cls, cfg):
        return cls(**cfg)


@dataclass(frozen=True)
class GridFrame:
    """Origin in world coordinates, yaw in radians; z remains world vertical."""
    origin: np.ndarray
    yaw: float

    def __post_init__(self):
        p = np.asarray(self.origin, dtype=float).copy()
        if p.shape != (3,) or not np.isfinite(p).all() or not np.isfinite(self.yaw):
            raise ValueError("Invalid grid frame")
        p.setflags(write=False)
        object.__setattr__(self, "origin", p)
        object.__setattr__(self, "yaw", float(self.yaw))

    @property
    def rotation(self):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([[c, -s], [s, c]])

    def xy_to_world(self, xy):
        return np.asarray(xy) @ self.rotation.T + self.origin[:2]

    def xy_to_local(self, xy):
        return (np.asarray(xy) - self.origin[:2]) @ self.rotation

    @classmethod
    def from_body(cls, data, body_id):
        R = data.xmat[body_id].reshape(3, 3)
        if np.hypot(R[0, 0], R[1, 0]) < 1e-8:
            raise ValueError("Body forward axis is vertical; yaw is undefined")
        return cls(data.xpos[body_id], np.arctan2(R[1, 0], R[0, 0]))


def terrain_sample(grid, frame, heights, valid):
    """Common output convention for rays and maps. Invalid heights remain NaN."""
    h = np.asarray(heights, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    if h.shape != grid.shape or valid.shape != grid.shape or not np.isfinite(h[valid]).all():
        raise ValueError("Invalid height grid")
    h = np.where(valid, h, np.nan).astype(np.float32)
    return {"height_world": h, "height_relative": h - frame.origin[2], "valid": valid.copy(),
            "grid_xy": grid.xy, "grid_origin_w": frame.origin.copy(), "grid_yaw": frame.yaw}


def height_observation(sample, offset=0.0, clip=None, scale=1.0, missing_value=None):
    """Flatten x-major; base_z - terrain_z - offset, then clip and scale.

    Missing cells require an explicit final (post-normalization) fill value.
    Match offset, clipping, scale, order and missing convention to training.
    """
    h = -np.asarray(sample["height_relative"], dtype=float) - offset
    valid = np.asarray(sample["valid"], dtype=bool)
    if h.shape != valid.shape or not np.isfinite([offset, scale]).all() or not np.isfinite(h[valid]).all():
        raise ValueError("Invalid height observation")
    if clip is not None:
        if not np.isfinite(clip) or clip <= 0:
            raise ValueError("clip must be a positive symmetric bound")
        h = np.clip(h, -clip, clip)
    h *= scale
    if not valid.all():
        if missing_value is None or not np.isfinite(missing_value):
            raise ValueError("Missing heights: supply explicit missing_value or handle valid mask")
        h = np.where(valid, h, missing_value)
    return h.astype(np.float32).ravel(order="C")


def read_terrain_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, Mapping) or set(cfg) - {"reference_body", "robot_root", "grid", "raycast", "elevation_map"}:
        raise ValueError("Invalid terrain perception configuration")
    return cfg
