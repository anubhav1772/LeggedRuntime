# Terrain perception

Two optional sensor interfaces use the same yaw-aligned, robot-centric grid:

- `MujocoHeightScanner`: privileged vertical ray casting against selected MuJoCo geometry. No camera, renderer or OpenGL context required.
- `ElevationMapper`: single-frame 2.5D elevation reconstruction from world-frame point clouds or metric camera depth. This is not a persistent mapping or SLAM system.

Both use the exact same `TerrainGrid` and `GridFrame` from `grid.py`. The modules have no policy-specific dependencies and do not alter `play.py`, the pretrained observation vector, or the ONNX wrapper.

## Configuration and coordinates

`configs/perception/g1.yaml` defines a 17 x 11 grid with inclusive sample centers, x in [-0.8, 0.8] m, y in [-0.5, 0.5] m, and 0.1 m resolution. `g1_forward.yaml` extends the grid ahead of the robot for a 21 x 11 scan. Grid axes follow reference-body yaw only, not pitch or roll. +x is forward and +y is left for G1; adapt the body/reference convention for other robots. Arrays use x as the first index and y as the second. C-order flattening makes y vary fastest. Each map cell has width `resolution` around its center; points outside the half-open outer boundaries are discarded.

`reference_body` defines the grid origin and yaw; `robot_root` defines the entire robot subtree for self-geometry exclusion. Choose geometry groups containing environment geometry only. G1 uses group 0 for environment, group 2 for visual robot geometry and group 3 for collision robot geometry. The scanner rejects selected groups that include any robot geom; if a different robot shares groups with terrain, assign separate groups in MJCF before using the scanner. No model properties are mutated by the scanner. Static obstacles and dynamic objects are included if they share selected groups; select other groups if a terrain-only scan is required. Ray casts see MuJoCo ray-visible geometry, not necessarily collision-only geometry. They return the first surface below the origin; overhead surfaces and the top of a box can be selected. Configure `start_offset` and `max_distance` appropriately for your scene. The implementation assumes world -Z is down. A vertical body-forward axis has undefined yaw and raises an error.

## Ray-only inspection

From repository root (no ONNX model required):

```bash
python scripts/inspect_terrain.py --output outputs/perception/g1_flat_scan
python scripts/inspect_terrain.py --scene configs/scenes/stairs.yaml --config configs/perception/g1_forward.yaml --output outputs/perception/g1_stairs_scan
python scripts/inspect_terrain.py --scene configs/scenes/ramp.yaml --config configs/perception/g1_forward.yaml --output outputs/perception/g1_ramp_scan
```

The default centered grid at the origin does not reach stairs starting at x=1 m. Use the forward grid or set `--base-xy 0.6 0.0` for a closer static snapshot. `--base-xy` is supported for free-joint robot roots; it changes x/y without solving for a collision-free standing pose. The script previews a static state (default MJCF initial state or `--keyframe`), not a closed-loop experiment. Ray latency is a static-state average.

## Camera-based mapping and comparison

```bash
MUJOCO_GL=egl python scripts/inspect_terrain.py \
    --scene configs/scenes/stairs.yaml \
    --config configs/perception/g1_forward.yaml \
    --mount configs/cameras/g1.yaml \
    --width 128 --height 96 \
    --output outputs/perception/g1_stairs_map
```

For a camera already present in MJCF, use `--camera NAME` or `--camera-id ID` instead of `--mount`. The inspection script acquires depth and segmentation at the same simulation state, removes background/robot/unselected geometry pixels using the IDs, and filters depths beyond the configured maximum. This segmentation-based mask is a **simulation-only oracle**, not a deployable real-robot segmentation method. For real hardware, use a calibrated sensor and robot self-filtering instead. Filtering pixels cannot recover terrain occluded by the robot or obstacles.

The point cloud is expressed in world coordinates using the camera's optical-axis depth, K and `T_world_optical`. Points are transformed into the shared local yaw frame for binning. Each cell reports its maximum world-Z by default; `reduction: mean` and `min_points` are configurable. Unknown cells remain NaN and have `valid=False`; no interpolation, hole filling, temporal fusion or ground/obstacle semantic classification is performed.

The output directory contains `terrain.npz`, `metrics.json`, `config.json`, and `height_maps.png` (Matplotlib optional). NPZ keys are prefixed `ray__`, `map__` or `camera__`. Metrics report coverage of all grid cells, overlapping valid cell count, RMSE and signed bias in meters over mutually valid cells. No overlap yields JSON null errors. The ray samples a cell center; the camera map aggregates points over a cell area, so differences on stair boundaries or slopes are expected even with exact calibration. Inspect coverage alongside RMSE; low error on a small visible subset is not reliable global reconstruction.

## Programmatic API

```python
from legged_runtime.perception import (
    MujocoHeightScanner, ElevationMapper, MujocoCamera,
    read_terrain_config, geometry_pixel_mask, height_observation,
)

cfg = read_terrain_config("configs/perception/g1.yaml")
scanner = MujocoHeightScanner.from_config(env.model, env.data, cfg)
mapper = ElevationMapper(scanner.grid, **cfg["elevation_map"])

# After mj_forward and before another simulation step:
scan = scanner.read()
heights = height_observation(scan, offset=0.5, clip=1.0, scale=1.0)

# Optional: if the model has the configured camera.
with MujocoCamera(env.model, env.data, "egocentric", 128, 96) as camera:
    frame = camera.capture(("depth", "segmentation"))
    mask = geometry_pixel_mask(frame["segmentation"], scanner.geom_mask)
    mapped = mapper.from_depth(frame, camera.get_intrinsics(), scanner.frame(),
                               max_depth=min(5., camera.far_depth * (1 - 1e-5)), pixel_mask=mask)
```

Instantiate scanner and camera once outside a future policy loop; call `read`/`capture` only at the desired observation frequency. Call after state kinematics have been updated (`mj_forward` or equivalent). Close camera after the rollout. Camera capture and grid pose must refer to the same physical state. The functions do not step physics. If using stale frames or temporal fusion, retain the capture-time extrinsics and explicitly transform the points into the desired current grid; do not assume timestamps align.

Shared sample fields:

| Key | Shape | Meaning |
|---|---|---|
| `height_world` | (nx, ny) | Terrain/surface world z (m) |
| `height_relative` | (nx, ny) | Terrain z minus reference-body z (m) |
| `valid` | (nx, ny) | Valid cells |
| `grid_xy` | (nx, ny, 2) | Local sample centers (m) |
| `grid_origin_w` | (3,) | Reference body position |
| `grid_yaw` | scalar | Reference yaw in radians |
| `time` | scalar | Simulation timestamp (if provided) |
| `geom_id` | (nx, ny) | Ray only: hit geom ID (-1 missing) |
| `point_count` | (nx, ny) | Map only: number of contributing points |

`height_observation` converts relative heights to clearance (`base_z - terrain_z - offset`), clips symmetrically if requested, scales, then flattens in x-major order. Missing cells raise an error unless the caller explicitly supplies a final normalized fill value. Preserve the mask separately when a trained policy expects it. The 0.5 m offset is illustrative (Legged Gym-style); match the exact training preprocessing, ordering, reference frame and observation dimensions before ONNX deployment.

## Tests

```bash
python -m pytest tests/test_terrain_perception.py -v
MUJOCO_GL=egl RUN_MUJOCO_RENDER_TESTS=1 python -m pytest tests/test_terrain_perception.py tests/test_camera.py -v
```

Includes pure NumPy tests for grid order, transforms, cell aggregation, invalid cells, depth unprojection and map comparisons, plus real MuJoCo tests for geometry filtering, ray heights/yaw and camera mapping. No new mandatory dependencies. Tested against the prior camera package in an isolated directory; MuJoCo/OpenGL integration tests require the local simulator installation.
