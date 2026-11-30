"""Privileged terrain height scans from MuJoCo geometry, without rendering."""
from numbers import Integral

import numpy as np

from .grid import GridFrame, TerrainGrid, terrain_sample


def body_subtree(model, root_id):
    """MuJoCo bodies are in parent-before-child order."""
    if not 0 < root_id < model.nbody:
        raise ValueError("Robot root must be a non-world body")
    mask = np.zeros(model.nbody, dtype=bool)
    mask[root_id] = True
    for i in range(root_id + 1, model.nbody):
        mask[i] = mask[model.body_parentid[i]]
    return mask


def environment_geom_mask(model, robot_root_id, geom_groups):
    """Validate groups instead of mutating geometry groups or hiding robot bodies."""
    groups = tuple(geom_groups)
    if not groups or any(isinstance(g, bool) or not isinstance(g, Integral) or not 0 <= g < 6 for g in groups):
        raise ValueError("geom_groups must contain indices 0..5")
    group_mask = np.zeros(6, dtype=np.uint8)
    group_mask[list(groups)] = 1
    selected = np.isin(model.geom_group, groups)
    robot_geom = body_subtree(model, robot_root_id)[model.geom_bodyid]
    if np.any(selected & robot_geom):
        raise ValueError("Selected geometry groups contain robot geoms. Use separate environment/robot geom groups in MJCF.")
    if not selected.any():
        raise ValueError("No environment geoms in selected groups")
    return group_mask, selected


class MujocoHeightScanner:
    def __init__(self, model, data, reference_body, grid=None, robot_root=None, geom_groups=(0,), start_offset=1.0, max_distance=4.0):
        import mujoco

        self.mj, self.model, self.data = mujoco, model, data
        self.grid = grid if grid is not None else TerrainGrid()
        self.body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, reference_body)
        root_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, robot_root or reference_body)
        if self.body_id <= 0 or root_id <= 0 or not body_subtree(model, root_id)[self.body_id]:
            raise ValueError("Reference body must belong to the configured robot subtree")
        self.group_mask, self.geom_mask = environment_geom_mask(model, root_id, geom_groups)
        self.start_offset, self.max_distance = float(start_offset), float(max_distance)
        if not np.isfinite([self.start_offset, self.max_distance]).all() or self.start_offset <= 0 or self.max_distance <= 0:
            raise ValueError("Ray start offset and distance must be positive and finite")
        self.direction = np.array([0., 0., -1.])

    @classmethod
    def from_config(cls, model, data, cfg):
        return cls(model, data, cfg["reference_body"], TerrainGrid.from_config(cfg["grid"]),
                   robot_root=cfg.get("robot_root"), **cfg.get("raycast", {}))

    def frame(self):
        return GridFrame.from_body(self.data, self.body_id)

    def read(self):
        """Read after mj_forward/kinematics; no stepping, no OpenGL context."""
        frame = self.frame()
        xy = frame.xy_to_world(self.grid.xy).reshape(-1, 2)
        start_z = frame.origin[2] + self.start_offset
        heights = np.full(len(xy), np.nan, dtype=np.float32)
        geom_ids = np.full(len(xy), -1, dtype=np.int32)
        hit = np.full(1, -1, dtype=np.int32)
        origin = np.array([0., 0., start_z])
        for i, point in enumerate(xy):
            origin[:2] = point
            hit[0] = -1
            # flg_static=True includes static AND dynamic geometry. -1 excludes no single body.
            distance = self.mj.mj_ray(self.model, self.data, origin, self.direction, self.group_mask, True, -1, hit)
            if 0 <= distance <= self.max_distance and 0 <= hit[0] < len(self.geom_mask) and self.geom_mask[hit[0]]:
                heights[i] = start_z - distance
                geom_ids[i] = hit[0]
        sample = terrain_sample(self.grid, frame, heights.reshape(self.grid.shape), (geom_ids >= 0).reshape(self.grid.shape))
        sample.update(time=float(self.data.time), geom_id=geom_ids.reshape(self.grid.shape))
        return sample
