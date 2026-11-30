"""Optional terrain markers for the passive MuJoCo viewer."""
import numpy as np

from .grid import GridFrame


def heightmap_markers(sample, radius=0.018, height_range=(0.0, 0.3)):
    """Return world positions and RGBA colors for valid cells only."""
    lo, hi = height_range
    if not np.isfinite([radius, lo, hi]).all() or radius <= 0 or hi <= lo:
        raise ValueError("Invalid marker radius or height range")
    frame = GridFrame(sample["grid_origin_w"], sample["grid_yaw"])
    heights = np.asarray(sample["height_world"])
    valid = np.asarray(sample["valid"], dtype=bool) & np.isfinite(heights)
    xy = frame.xy_to_world(sample["grid_xy"])
    positions = np.concatenate([xy, heights[..., None]], axis=-1)[valid]
    alpha = np.clip((positions[:, 2] - lo) / (hi - lo), 0.0, 1.0)
    colors = np.column_stack([alpha, 1.0 - alpha, np.full(len(alpha), 0.2), np.ones(len(alpha))])
    positions[:, 2] += radius
    return positions, colors.astype(np.float32)


def draw_heightmap(viewer, sample, radius=0.018, height_range=(0.0, 0.3)):
    """Replace the debug overlay; caller must sync the viewer afterwards."""
    import mujoco

    positions, colors = heightmap_markers(sample, radius, height_range)
    if not viewer.is_running():
        return
    with viewer.lock():
        scene = viewer.user_scn
        scene.ngeom = 0
        mat = np.eye(3).ravel()
        size = np.array([radius, radius, radius])
        for pos, rgba in zip(positions[:scene.maxgeom], colors[:scene.maxgeom]):
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], type=mujoco.mjtGeom.mjGEOM_SPHERE, size=size, pos=pos, mat=mat, rgba=rgba)
            scene.ngeom += 1
