# Configurable simulation environments

The runtime composes a scene on top of the existing `model_path` MJCF without modifying robot assets. The original G1 flat-ground model is the unchanged default. Configured geometry is appended to the MuJoCo model using `MjSpec` (MuJoCo 3.3.5 or newer recommended). Scene composition assumes the original model contains a world-frame horizontal ground plane at z=0; it does not remove or replace that plane.

## Preview and evaluate

```bash
python scripts/simulate.py --scene configs/scenes/ramp.yaml --paused
python scripts/play.py --scene configs/scenes/ramp.yaml --vx 0.5 --duration 20
python scripts/play.py --scene configs/scenes/ramp.yaml --vx 0.5 --duration 20 --headless --record outputs/evaluations/g1_ramp
python scripts/plot_evaluation.py --input outputs/evaluations/g1_ramp
python scripts/render_evaluation.py --input outputs/evaluations/g1_ramp --distance 4.0
```

The paused preview shows the model's initial MJCF state without policy control. `play.py` initializes the configured nominal robot posture, then executes the policy. The `--scene` flag can be combined with `--schedule`; normal scheduler restrictions on `--duration` and velocity overrides still apply. Use a new record directory for each run.

```bash
python scripts/play.py --config outputs/evaluations/g1_ramp/config.yaml --vx 0.5 --duration 20 --headless --record outputs/evaluations/g1_ramp_repeat
```

For constant-command experiments the existing configuration does not preserve the CLI duration, so supply it again. Scheduled experiments obtain their duration from the embedded command schedule and must omit `--duration` and velocity overrides. The resolved scene configuration, including the random seed and geometry defaults, is saved under `scene` in `config.yaml`. `render_evaluation.py` automatically uses this configuration; the original external scene YAML is not required, but the base model and assets must still be available.

## Scene definitions

| File | Description |
|---|---|
| `flat.yaml` | Unchanged original model |
| `ramp.yaml` | 8-degree ascending ramp, level platform and descending ramp |
| `stairs.yaml` | Four ascending 6 cm steps followed by descending steps |
| `rough.yaml` | Seeded box tiles, up to 4 cm high |
| `wall.yaml` | Fixed wall |
| `tunnel.yaml` | Fixed overhead obstacle and side walls |
| `dynamic_objects.yaml` | Free-moving sphere and box |

All dimensions are meters; `angle_deg` is in degrees. Terrain starts at `start_x` and runs along world +X. `center_y` sets its lateral center. The examples begin away from the initial robot position. Ramp `length` is the horizontal run of one slope; `platform_length` is the flat top length. Stairs use `steps` ascending steps and `steps - 1` descending steps before ground level. Rough terrain uses discrete rectangular tiles, not a continuous heightfield. `rows` is the number of tiles along X, `cols` along Y.

Objects have `name`, `shape`, `pos`, `size`, optional `quat` (wxyz), `rgba`, `friction` (MuJoCo sliding, torsional, rolling coefficients), and `dynamic` (default false). Box sizes are half extents; sphere size is radius; cylinder and capsule sizes are radius and half-length. `mass` in kg applies only to dynamic objects. Contact friction also depends on the contacting geom's settings and MuJoCo's contact mixing rules. Objects and terrains can be combined in one configuration. Positions are world-frame centers, not bottom positions. Choose nonintersecting initial placements yourself.

## State and replay

Static terrain and obstacles add geometry without adding degrees of freedom. Each dynamic rigid body adds one free joint (7 generalized positions and 6 generalized velocities) and no policy actuator. Existing robot joint mappings are name-based. Full-model `qpos` and `qvel` already include dynamic-object states, so they can be reconstructed in offline replay without rerunning inference. The original model must be compatible and no mocap or externally driven object state is supported in this version.

## Metric caveat

Existing height metrics and height-based fall detection use absolute world Z. On elevated terrain, these are not terrain-relative clearance or a reliable standalone fall criterion. Tilt remains gravity-relative. Do not interpret torso height error on stairs or ramps as clearance error. The runtime emits a warning when recording nonflat or object scenes. Contact/sensor interfaces and terrain-aware height metrics are separate follow-up work. The G1 policy was initially evaluated on flat terrain; obstacle avoidance, stair climbing and interaction are not guaranteed.

## Tests

```bash
python -m pytest tests/test_scene.py -v
```

Pure configuration and geometry tests do not require MuJoCo. Integration tests require MuJoCo with `MjSpec`; G1-specific tests also require the repository assets. The tests check dimensions, joint/actuator preservation, keyframe extension for dynamic objects, free-body motion and reconstruction of recorded state.
