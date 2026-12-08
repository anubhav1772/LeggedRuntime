# LeggedRuntime — Runtime and Evaluation Guide

[Back to the project README](../README.md). Run all commands from the repository root.

## Installation

### Core runtime

Requirements: Python 3.10+, MuJoCo (3.3.5 or newer recommended for scene composition), ONNX Runtime, NumPy, and PyYAML.

```bash
git clone https://github.com/anubhav1772/LeggedRuntime.git
cd LeggedRuntime
python -m pip install -e .
```

### Visualization and video export

```bash
python -m pip install matplotlib imageio imageio-ffmpeg
```

The interactive evaluation viewer also requires Tkinter. Check its availability with:

```bash
python -m tkinter
```

If needed, install `python3-tk` for Ubuntu system Python or `tk` in a Conda-managed environment. Tkinter is not required for headless plot export or offline video generation.

## Usage

### Standalone Simulation

Launch the MuJoCo simulation without executing a learned policy:

```bash
python scripts/simulate.py
```

### Policy Deployment

Place the exported ONNX policy and its deployment metadata in the corresponding checkpoint directory:

```text
checkpoints/g1/flat/
├── policy.onnx
└── deployment_info.json
```

The deployment configuration, including body names, joint mappings, actuator parameters, observation settings, control frequencies, and evaluation criteria, is defined in `configs/g1_whole_body.yaml`.

### Execution Examples

```bash
# Standing and balance
python scripts/play.py --duration 20

# Forward and lateral locomotion
python scripts/play.py --vx 0.5
python scripts/play.py --vy 0.5

# Turning and combined velocity commands
python scripts/play.py --wz 0.5
python scripts/play.py --vx 0.3 --vy 0.2 --wz 0.3

# Headless execution
python scripts/play.py --headless --duration 20

# Custom deployment configuration
python scripts/play.py --config configs/g1_whole_body.yaml
```

#### Command-Line Arguments

| Argument | Description | Unit |
|---|---|---|
| `--config` | Deployment configuration file | — |
| `--vx` | Forward velocity command | m/s |
| `--vy` | Lateral velocity command | m/s |
| `--wz` | Yaw angular velocity command | rad/s |
| `--duration` | Constant-command simulation duration (default: 20 s) | s |
| `--schedule` | YAML command schedule; determines the rollout duration | — |
| `--scene` | YAML environment configuration (flat default) | — |
| `--sensors` | YAML contact and native sensor configuration for recording | — |
| `--terrain-config` | YAML terrain grid for the live ray-cast overlay | — |
| `--show-heightmap` | Display ray-cast height markers in the interactive viewer | — |
| `--headless` | Disable the interactive MuJoCo viewer | — |
| `--record` | Directory for trajectory and metric export | — |
| `--warmup` | Override the configured warmup duration excluded from tracking metrics | s |

### Programmatic Command Scheduling

Use a predefined sequence of commands to evaluate locomotion initiation, stopping, direction changes, history-dependent behavior, and whole-body command tracking within a continuous rollout. Unlike independent constant-command experiments, scheduled transitions preserve the robot state and observation history.

#### Schedule format

A schedule contains piecewise-constant command segments. For example:

```yaml
sequence:
  - label: standing
    duration: 3.0
    commands:
      velocity: [0.0, 0.0, 0.0]

  - label: forward
    duration: 4.0
    commands:
      velocity: [0.5, 0.0, 0.0]

  - label: stopping
    duration: 2.0
    commands:
      velocity: [0.0, 0.0, 0.0]
```

- `duration` is specified in seconds and must be a positive integer multiple of the policy control interval (`dt × decimation`; 0.02 s for the G1 configuration).
- `label` is optional and identifies the segment in the runtime logs.
- `commands` contains numeric fields defined by the deployment configuration. Omitted fields inherit their previous values (or deployment defaults in the first segment). Command names, shapes, and finite values are validated.
- Commands are applied before observation construction at integer policy-step boundaries. The total rollout duration is the sum of segment durations.
- Do not combine `--schedule` (or an embedded saved schedule) with `--duration`, `--vx`, `--vy`, or `--wz`.

The G1 adapter accepts `velocity: [vx, vy, wz]` and `whole_body: [left_x, left_y, left_z, right_x, right_y, right_z, roll, pitch, yaw, height]`. The scheduler itself is independent of these command semantics.

#### Included experiments

| Schedule | Duration | Purpose |
|---|---:|---|
| `velocity_transitions.yaml` | 20 s | Standing, forward, lateral, backward, combined locomotion, and stopping |
| `lateral_transitions.yaml` | 20 s | Compare low-speed lateral commands from standing and after higher-speed walking |
| `whole_body_transitions.yaml` | 15 s | Torso height and hand position command transitions during standing |

```bash
# Interactive scheduled execution
python scripts/play.py --schedule configs/experiments/velocity_transitions.yaml

# Record locomotion transitions
python scripts/play.py --schedule configs/experiments/velocity_transitions.yaml --headless --record outputs/evaluations/g1_velocity_transitions

# Investigate history-dependent lateral tracking
python scripts/play.py --schedule configs/experiments/lateral_transitions.yaml --headless --record outputs/evaluations/g1_lateral_transitions

# Evaluate whole-body command transitions
python scripts/play.py --schedule configs/experiments/whole_body_transitions.yaml --headless --record outputs/evaluations/g1_whole_body_transitions
```

#### Reproduce a recorded experiment

The resolved schedule is embedded under `command_schedule` in the saved `config.yaml`. Each scheduled trajectory also contains a zero-based `command_segment` index for every policy step. The original schedule file is not required to repeat the experiment:

```bash
python scripts/play.py --config outputs/evaluations/g1_velocity_transitions/config.yaml --headless --record outputs/evaluations/g1_velocity_transitions_repeat
```

Reproduction requires the compatible robot assets, policy checkpoint, deployment metadata, and runtime configuration. Use a new output directory for each run.

Existing tracking metrics summarize the full post-warmup trajectory, including command transitions. Segment-specific analysis can be performed using `command_segment`; automatic per-segment and transient-response metrics are not yet implemented.

### Configurable Simulation Environments

The original flat-ground MJCF remains the default. Additional geometry and dynamic objects are composed using MuJoCo `MjSpec` without modifying robot assets. Scene selection can be combined with constant commands or command schedules.

| Scene configuration | Environment |
|---|---|
| `flat.yaml` | Original flat terrain |
| `ramp.yaml` | Ascending and descending 8-degree ramps with a platform |
| `stairs.yaml` | Four ascending 6 cm steps and descending steps |
| `rough.yaml` | Seeded uneven box tiles |
| `wall.yaml` | Static wall |
| `tunnel.yaml` | Overhead obstacle and side walls |
| `dynamic_objects.yaml` | Free-moving ball and box |

```bash
# Inspect a scene without running a policy
python scripts/simulate.py --scene configs/scenes/stairs.yaml --paused

# Evaluate a policy on a configured terrain
python scripts/play.py --scene configs/scenes/ramp.yaml --vx 0.5 --duration 20 --headless --record outputs/evaluations/g1_ramp

# Combine terrain and scheduled commands
python scripts/play.py --scene configs/scenes/rough.yaml --schedule configs/experiments/velocity_transitions.yaml --headless --record outputs/evaluations/g1_rough_transitions

# Reconstruct the saved scene and trajectory in a diagnostic video
python scripts/render_evaluation.py --input outputs/evaluations/g1_ramp
```

The resolved scene is saved in `config.yaml`. Dynamic objects add free-joint state coordinates, not policy actuators; full-model recorded `qpos` and `qvel` preserve their motion for kinematic replay. Existing world-Z height metrics are not terrain-relative clearance metrics. The current G1 policy is not guaranteed to traverse the configured obstacles.

See [Configurable simulation environments](scenes.md).

### Contact Forces and Native Sensors

The optional sensor interface records body-level net world-frame contact forces, summed normal loads, contact counts, thresholded contact states and named native sensors (including G1 IMUs). Body selection and self-contact filtering are configurable.

```bash
python scripts/play.py --headless --duration 10 --sensors configs/sensors/g1.yaml --record outputs/evaluations/g1_contact_standing
python scripts/play.py --scene configs/scenes/stairs.yaml --vx 0.5 --duration 12 --headless --sensors configs/sensors/g1.yaml --record outputs/evaluations/g1_contact_stairs
python scripts/plot_evaluation.py --input outputs/evaluations/g1_contact_stairs
python scripts/inspect_contact_peak.py --input outputs/evaluations/g1_contact_stairs --body right_ankle_roll_link
python scripts/inspect_pre_fall_contacts.py --input outputs/evaluations/g1_contact_stairs --fall-time 2.82 --window 1.0
```

The plot viewer adds contact-force, contact-state and native-sensor tabs when data are available. Replay shows recorded contact summaries rather than recomputing the original solver forces. Contact measurements are post-step snapshots at the policy rate, not physics-substep impulses or true peak impact forces. They do not modify the policy observation vector.

See [Contact and native sensor interfaces](sensors.md).

### Exteroceptive Perception

The optional perception package provides robot-independent camera and terrain measurement utilities. These can be called programmatically by a future perceptive policy adapter. Existing cameras can be discovered by name or ID; a virtual camera can also be mounted on a configured robot body. Ordinary perspective cameras support RGB, metric optical-axis depth, object-ID segmentation, camera intrinsics and optical-frame extrinsics. Depth can be unprojected into camera- or world-frame point clouds.

```bash
# Detect compiled MJCF cameras
python scripts/inspect_cameras.py

# Mount a camera, inspect and export measurements
MUJOCO_GL=egl python scripts/inspect_cameras.py --mount configs/cameras/g1.yaml --scene configs/scenes/stairs.yaml --width 128 --height 96 --output outputs/perception/g1_stairs

# Benchmark depth acquisition (static state)
MUJOCO_GL=egl python scripts/inspect_cameras.py --mount configs/cameras/g1.yaml --modalities depth --frames 100

# Ray-cast terrain heights (no renderer required)
python scripts/inspect_terrain.py --scene configs/scenes/stairs.yaml --config configs/perception/g1_forward.yaml --output outputs/perception/g1_stairs_scan

# Compare ray-cast heights with camera-derived elevation
MUJOCO_GL=egl python scripts/inspect_terrain.py --scene configs/scenes/stairs.yaml --config configs/perception/g1_forward.yaml --mount configs/cameras/g1.yaml --width 128 --height 96 --output outputs/perception/g1_stairs_map

# Live ray-cast height markers during policy execution
python scripts/play.py --scene configs/scenes/stairs.yaml --vx 0.5 --terrain-config configs/perception/g1_forward.yaml --show-heightmap
```

The two terrain interfaces share a yaw-aligned grid: a privileged ray scanner samples the selected environment geometry, while the elevation mapper bins world-frame point clouds into a single-frame 2.5D map. Missing cells remain invalid. Simulation segmentation IDs can filter robot geometry; this is a privileged filtering mechanism, not a hardware perception solution. The camera mount and grid parameters must match the training-time observation conventions before deployment. The existing ONNX actor does not consume visual or height-map observations. Live height markers are visualization-only and do not affect physics; camera acquisition and raycasting are optional, not part of default policy execution.

See [Camera perception](perception.md) and [Terrain perception](terrain_perception.md).

### Policy Evaluation and Diagnostics

LeggedRuntime supports an offline analysis workflow that separates policy execution from subsequent visualization and replay:

```text
Command source → Policy execution → Trajectory recording → Quantitative metrics
                                            │
                                            ├─ Interactive evaluation viewer / PNG export
                                            └─ Synchronized simulation replay / MP4 export
```

#### 1. Record an evaluation

```bash
# Standing baseline
python scripts/play.py --headless --duration 20 --record outputs/evaluations/g1_standing

# Combined locomotion experiment
python scripts/play.py --headless --duration 20 --vx 0.3 --vy 0.2 --wz 0.3 --record outputs/evaluations/g1_combined
```

Each experiment saves `trajectory.npz`, `metrics.json`, and `config.yaml`. Use a new experiment directory for each run to avoid overwriting previous results. The saved configuration includes the effective constant velocity commands or the full resolved command schedule. Scheduled rollouts also record the active segment index alongside the applied commands.

| Evaluation category | Metrics |
|---|---|
| Velocity tracking | Component-wise RMSE, tracking bias, mean actual and commanded velocities |
| Base stability | Tilt and height statistics |
| Whole-body tracking | Torso height RMSE and bias (when applicable) |
| Failure detection | Configurable height and inclination thresholds, time to detected fall |
| Runtime performance | Inference latency statistics and real-time factor |

Metrics and fall criteria are configurable for each robot and task. Tracking metrics exclude the configured warmup interval, while fall detection covers all recorded samples.

#### 2. Interactive visualization and PNG export

```bash
# Open the interactive evaluation viewer and export PNG plots
python scripts/plot_evaluation.py --input outputs/evaluations/g1_combined

# Open the viewer without automatically exporting plots
python scripts/plot_evaluation.py --input outputs/evaluations/g1_combined --no-save

# Export publication-resolution plots without opening a GUI
python scripts/plot_evaluation.py --input outputs/evaluations/g1_combined --headless --dpi 300

# Inspect tracking across scheduled command transitions
python scripts/plot_evaluation.py --input outputs/evaluations/g1_velocity_transitions
```

The viewer provides a metrics summary and interactive tabs for commanded versus actual velocities, tracking errors, base stability, torso height tracking, XY trajectory, and inference latency. Available plots depend on the recorded trajectory fields. The GUI supports zooming, panning, switching experiments, and exporting plots to timestamped folders.

#### 3. Synchronized simulation replay and diagnostic video

Render the recorded robot motion alongside synchronized diagnostic plots, including velocity and torso height tracking, simulation time, control frequency, base tilt, and inference latency when available.

```bash
# Export a 720p diagnostic video for quick inspection
python scripts/render_evaluation.py --input outputs/evaluations/g1_combined --width 1280 --height 720 --fps 30

# Export a 1080p diagnostic video with a custom camera
python scripts/render_evaluation.py --input outputs/evaluations/g1_combined --width 1920 --height 1080 --fps 30 --distance 2.8 --azimuth 135 --elevation -15

# Export synchronized simulation and diagnostics for a scheduled rollout
python scripts/render_evaluation.py --input outputs/evaluations/g1_velocity_transitions
```

The replay engine restores recorded generalized positions and velocities, reconstructs robot motion in MuJoCo, and synchronizes the rendered frames with recorded diagnostics. It does not rerun the trained policy or advance physics, and does not require the ONNX checkpoint. The original compatible MuJoCo scene and robot assets must remain available.

| Argument | Description | Default |
|---|---|---|
| `--input` | Recorded experiment directory | Required |
| `--width` | Video width in pixels | 1920 |
| `--height` | Video height in pixels | 1080 |
| `--fps` | Video frame rate | 30 |
| `--distance` | Camera distance in meters | 2.8 |
| `--azimuth` | Camera azimuth in degrees | 135 |
| `--elevation` | Camera elevation in degrees | -15 |

The output is an H.264 MP4 and a PNG thumbnail suitable for research reports, presentations, and supplementary videos. Offscreen rendering requires a working OpenGL context. On compatible headless systems, select EGL for GPU rendering or OSMesa for software rendering, with the necessary system libraries installed:

```bash
MUJOCO_GL=egl python scripts/render_evaluation.py --input outputs/evaluations/g1_combined
```

Replay reconstructs recorded generalized states, including configured free-joint dynamic objects, but not the complete simulator state or solver history. More complex dynamic environments may require additional recorded state for faithful reconstruction.

#### Evaluation outputs

```text
outputs/evaluations/g1_combined/
├── config.yaml
├── metrics.json
├── trajectory.npz
├── plots/
│   └── YYYYMMDD_HHMMSS_ffffff/
│       ├── velocity_tracking.png
│       ├── velocity_error.png
│       ├── base_stability.png
│       ├── torso_height_tracking.png
│       ├── xy_trajectory.png
│       └── inference_latency.png
└── videos/
    └── YYYYMMDD_HHMMSS_ffffff/
        ├── evaluation.mp4
        └── thumbnail.png
```

Each plot or video export creates a separate timestamped directory, preserving earlier exports. Generated files depend on the available trajectory fields.

### Validation and Inspection

```bash
# Inspect robot joints and actuators
python scripts/inspect_robot.py

# Inspect ONNX policy inputs and outputs
python scripts/inspect_onnx_policy.py

# Validate nominal posture and position controller
python scripts/test_standing.py

# Run unit tests
python -m pytest tests/ -v

# Test command scheduling and segment boundaries
python -m pytest tests/test_scheduler.py -v
```

## Repository Structure

```text
LeggedRuntime/
├── assets/
│   ├── robots/
│   └── scenes/
├── checkpoints/
├── configs/
│   ├── g1_whole_body.yaml
│   ├── experiments/
│   ├── scenes/
│   ├── sensors/
│   ├── cameras/
│   └── perception/
├── legged_runtime/
│   ├── commands/
│   │   ├── __init__.py
│   │   └── scheduler.py
│   ├── controllers/
│   ├── envs/
│   │   ├── mujoco_env.py
│   │   ├── scene.py
│   │   └── sensors.py
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── recorder.py
│   │   ├── state_extractor.py
│   │   ├── visualization.py
│   │   └── replay.py
│   ├── perception/
│   │   ├── camera.py
│   │   ├── pointcloud.py
│   │   ├── grid.py
│   │   ├── raycaster.py
│   │   ├── elevation_map.py
│   │   └── terrain_visualizer.py
│   ├── policies/
│   │   └── adapters/
│   ├── robots/
│   └── utils/
├── scripts/
│   ├── simulate.py
│   ├── play.py
│   ├── plot_evaluation.py
│   ├── render_evaluation.py
│   ├── inspect_cameras.py
│   ├── inspect_terrain.py
│   ├── inspect_contact_peak.py
│   └── inspect_pre_fall_contacts.py
├── docs/
│   ├── scenes.md
│   ├── sensors.md
│   ├── perception.md
│   └── terrain_perception.md
├── tests/
├── outputs/                      # Generated evaluation artifacts
├── pyproject.toml
└── README.md
```

## Preliminary G1 Validation

The pretrained G1 whole-body policy was evaluated in MuJoCo at a physics frequency of 200 Hz and a policy frequency of 50 Hz. All three scheduled experiments completed without triggering the configured fall thresholds.

| Experiment | Duration (s) | Forward RMSE (m/s) | Lateral RMSE (m/s) | Yaw RMSE (rad/s) | Torso height RMSE (mm) | Fall detected |
|---|---:|---:|---:|---:|---:|---|
| Velocity transitions | 20 | 0.1364 | 0.0800 | 0.1326 | 7.25 | No |
| Lateral transitions | 20 | 0.0398 | 0.1169 | 0.0834 | 5.67 | No |
| Whole-body transitions | 15 | 0.0135 | 0.0025 | 0.0121 | 15.76 | No |

Metrics exclude the initial 2 s warmup. The repeated velocity-transition experiment, loaded directly from its exported configuration, produced identical reported tracking and base stability metrics; runtime timing varied. These are single-run preliminary simulation results, not a robustness benchmark or hardware validation. End-effector tracking accuracy and exact sample-by-sample reproducibility have not been established by these aggregate metrics.

### Environment and perception validation

Preliminary local G1 experiments with contact recording:

| Experiment | Duration (s) | Forward RMSE (m/s) | Max base tilt (deg) | Fall detected |
|---|---:|---:|---:|---|
| Standing | 10 | 0.0005 | 3.10 | No |
| Velocity transitions | 20 | 0.1364 | 5.99 | No |
| 6 cm stairs | 12 | 0.6923 | 146.07 | Yes (2.82 s) |
| Dynamic objects | 15 | 0.0620 | 6.33 | No |

Standing mean vertical foot loads sum to 327.08 N; velocity-transition tracking and stability metrics match the earlier run without contact recording. The stair failure illustrates the diagnostic workflow, not a successful stair-climbing policy. Contact partner identities and exact causes of force spikes are not established by body-level aggregate loads. Metrics include post-fall samples.

Static terrain perception measurements:

| Scene | Valid rays | Maximum measured elevation (m) | Mean scan time (ms) |
|---|---:|---:|---:|
| Flat | 187/187 | 0.000 | 1.535 |
| Stairs | 231/231 | 0.240 | 2.026 |
| Ramp | 231/231 | 0.141 | 1.871 |

The 128 × 96 camera-based stair map covers 141/231 cells (61.04%), with 8.93 mm RMSE and +8.79 mm bias over overlapping valid cells. The default max-reduction map and center-sampled rays need not agree at cell boundaries. Static depth rendering measured 0.465 ms/frame with EGL and 17.550 ms/frame with OSMesa on the local laptop. These are not end-to-end perceptive-policy latency measurements. The camera and terrain perception suite passed all 31 tests with EGL enabled; live ray-cast visualization was also verified locally. The complete combined regression suite has not been reported in these results. Closed-loop vision-conditioned inference, physical sensor calibration and hardware deployment remain future work.

