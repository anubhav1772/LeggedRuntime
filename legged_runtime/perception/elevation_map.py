"""Single-frame local elevation mapping from depth/point clouds (2.5D)."""
from numbers import Integral

import numpy as np

from .grid import terrain_sample
from .pointcloud import depth_to_pointcloud


class ElevationMapper:
    def __init__(self, grid, reduction="max", min_points=1):
        if reduction not in {"max", "mean"}:
            raise ValueError("reduction must be max or mean")
        if isinstance(min_points, bool) or not isinstance(min_points, Integral) or min_points < 1:
            raise ValueError("min_points must be a positive integer")
        self.grid, self.reduction, self.min_points = grid, reduction, int(min_points)

    def from_points(self, points_world, frame, time=None):
        """Bin world points into nearest grid centers; no interpolation or history."""
        p = np.asarray(points_world, dtype=float)
        if p.ndim != 2 or p.shape[1] != 3:
            raise ValueError("Expected Nx3 world-frame points")
        p = p[np.isfinite(p).all(axis=1)]
        xy = frame.xy_to_local(p[:, :2])
        nx, ny = self.grid.shape
        # Cell edges are half a resolution beyond the first/last center.
        lower = np.array([self.grid.x_range[0], self.grid.y_range[0]]) - self.grid.resolution / 2
        upper = lower + self.grid.resolution * np.array([nx, ny])
        inside = ((xy >= lower) & (xy < upper)).all(axis=1)
        xy, z = xy[inside], p[inside, 2]
        ij = np.floor((xy - lower) / self.grid.resolution).astype(np.int64)
        ij = np.minimum(ij, np.array([nx - 1, ny - 1]))  # floating-point boundary only
        ids = ij[:, 0] * ny + ij[:, 1]
        counts = np.bincount(ids, minlength=nx * ny)
        if self.reduction == "max":
            heights = np.full(nx * ny, -np.inf)
            np.maximum.at(heights, ids, z)
        else:
            heights = np.bincount(ids, weights=z, minlength=nx * ny) / np.maximum(counts, 1)
        valid = counts >= self.min_points
        sample = terrain_sample(self.grid, frame, heights.reshape(nx, ny), valid.reshape(nx, ny))
        sample["point_count"] = counts.reshape(nx, ny)
        if time is not None:
            sample["time"] = float(time)
        return sample

    def from_depth(self, frame_data, K, frame, max_depth=None, pixel_mask=None, stride=1):
        """Use camera.capture output at the SAME state as the grid frame."""
        depth = np.asarray(frame_data["depth"], dtype=float)
        if pixel_mask is not None:
            mask = np.asarray(pixel_mask, dtype=bool)
            if mask.shape != depth.shape:
                raise ValueError("pixel_mask must match depth image")
            depth = np.where(mask, depth, np.nan)
        points = depth_to_pointcloud(depth, K, transform=frame_data["T_world_optical"], max_depth=max_depth, stride=stride)
        return self.from_points(points, frame, time=frame_data.get("time"))


def geometry_pixel_mask(segmentation, geom_mask):
    """Keep selected geoms using MuJoCo (object ID, object type) segmentation."""
    import mujoco

    seg = np.asarray(segmentation)
    keep = np.asarray(geom_mask, dtype=bool)
    if seg.ndim != 3 or seg.shape[-1] != 2 or not np.issubdtype(seg.dtype, np.integer) or keep.ndim != 1:
        raise ValueError("Expected HxWx2 integer segmentation and 1D geom mask")
    ids = seg[..., 0]
    valid = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0) & (ids < len(keep))
    result = np.zeros(ids.shape, dtype=bool)
    result[valid] = keep[ids[valid]]
    return result


def compare_height_maps(reference, measured):
    """Compare only mutually valid cells; grids and frames must be identical."""
    for key in ("grid_xy", "grid_origin_w", "grid_yaw"):
        if not np.array_equal(reference[key], measured[key]):
            raise ValueError(f"Height maps differ in {key}")
    if "time" in reference and "time" in measured and reference["time"] != measured["time"]:
        raise ValueError("Height maps must be captured at the same simulation time")
    mask = reference["valid"] & measured["valid"]
    error = measured["height_world"][mask] - reference["height_world"][mask]
    return {"coverage": float(measured["valid"].mean()), "overlap_cells": int(mask.sum()),
            "rmse_m": float(np.sqrt(np.mean(error ** 2))) if error.size else None,
            "bias_m": float(np.mean(error)) if error.size else None}
