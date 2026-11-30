# Camera perception

Optional camera access for any compiled MuJoCo model. A camera is an MJCF `<camera>` element, not a native scalar sensor (`model.nsensor`). Discovery reports camera ID, name (which may be absent), parent body, mode and vertical field of view. A world or tracking camera is not necessarily a robot-mounted egocentric sensor. Choose the intended camera explicitly when there is more than one.

## Inspect and capture

```bash
python scripts/inspect_cameras.py
python scripts/inspect_cameras.py --model assets/robots/unitree_g1/scene_white.xml --mount configs/cameras/g1.yaml --scene configs/scenes/stairs.yaml --width 128 --height 96 --modalities rgb depth segmentation --frames 100 --output outputs/perception/g1_stairs
```

`--mount` adds one fixed body-mounted camera during scene compilation without modifying assets or changing robot joint dimensions. Omit it when the camera already exists, and select `--camera NAME` or `--camera-id ID`. The supplied G1 mount is illustrative, not a calibrated physical camera. Add `--keyframe stand` if you want the model's standing keyframe instead of its default state. This utility captures a static state; it does not run a policy or simulate motion. Its benchmark excludes model compilation, context creation, point-cloud processing, inference and physics. The `frame.npz` contains raw arrays, simulation timestamp, `T_world_optical`, and (when supported) `K` and `points_world`. PNG previews require Matplotlib; the depth PNG is a visualization, not metric data. New output directories are required.

On Linux, select the GL backend before importing MuJoCo, e.g. prefix the command with `MUJOCO_GL=egl` (GPU/headless), `MUJOCO_GL=osmesa` (CPU/software/headless, needs OSMesa), or use default GLFW with a working display. No renderer is constructed until capture. All rendering calls should be made on the owning thread. Close the reader when finished.

## Programmatic access

```python
from legged_runtime.envs.mujoco_env import MujocoEnv
from legged_runtime.perception import MujocoCamera, discover_cameras, read_mount, depth_to_pointcloud

env = MujocoEnv("assets/robots/unitree_g1/scene_white.xml", camera_mount=read_mount("configs/cameras/g1.yaml"))
print(discover_cameras(env.model))
try:
    with MujocoCamera(env.model, env.data, "egocentric", width=128, height=96) as camera:
        frame = camera.capture(("rgb", "depth"))
        points = depth_to_pointcloud(frame["depth"], camera.get_intrinsics(), frame["T_world_optical"], max_depth=5.0)
finally:
    env.close()
```

RGB is uint8 HWC, depth is optical-axis Z in meters (not Euclidean range), segmentation is an integer HxWx2 array of MuJoCo object ID and object type, not semantic labels. `T_world_optical` maps points from the optical convention (+X right, +Y down, +Z forward) into the world. MuJoCo camera axes are +X right, +Y up and -Z forward. Depth values at the far clipping plane represent background/no visible surface; the point-cloud helper supports an exclusive range cutoff. Ordinary centered perspective cameras use vertical fovy, square pixels and integer pixel-center coordinates for K. Orthographic and explicitly calibrated cameras are not supported by the automatic K helper; raw acquisition is still available, but verify depth conventions and supply appropriate calibration before unprojection. Lens distortion/noise are not modeled.

## Future policy integration

The existing `play.py`, recorder and ONNX wrapper are intentionally unchanged. To evaluate a camera-trained policy, construct the camera once after model creation, refresh derived state with `mj_forward` after physics steps as the current loop does, acquire before observation construction, preprocess exactly as in training, and feed the appropriate policy adapter. For 50 Hz policy and 10 Hz camera capture at steps 0,5,10,... and cache the previous frame. Reset the cache and recurrent hidden state at episode reset. Maintain the frame's timestamp and pose when using cached images. If recording images, use separate timestamped frame storage rather than repeating large arrays at every control step. Save mount configuration alongside the experiment if integrating it into play/replay. Do not append images to the original 1060-dimensional G1 actor.

No ray-cast height scanner or elevation mapping is included in this package; those are separate representations. The camera module can supply points to a future mapping pipeline.

## Tests

```bash
python -m pytest tests/test_camera.py -v
MUJOCO_GL=egl RUN_MUJOCO_RENDER_TESTS=1 python -m pytest tests/test_camera.py -v
```

The rendering test uses a synthetic downward camera observing a plane at a known distance. The non-rendering MuJoCo tests validate model compilation, discovery and pose. The numerical tests do not require MuJoCo.
