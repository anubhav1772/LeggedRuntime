# LeggedRuntime

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&amp;logoColor=white">
  <img alt="MuJoCo" src="https://img.shields.io/badge/Simulation-MuJoCo-202D40">
  <img alt="ONNX Runtime" src="https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED">
  <img alt="Unitree G1" src="https://img.shields.io/badge/Robot-Unitree%20G1-467B66">
</p>

**A lightweight runtime for sim-to-sim validation, quantitative evaluation and multimodal perception of learned robot policies.**

Execute pretrained locomotion and whole-body policies in MuJoCo, independently of their original training infrastructure. Run reproducible command-tracking experiments, inspect contact interactions and terrain measurements, and export synchronized diagnostic videos. Currently validated with the 29-DoF Unitree G1 humanoid.

<p align="center">
  <img src="media/leggedruntime_demo.gif" width="960" alt="Unitree G1 humanoid locomotion and whole-body policy execution with synchronized command-tracking diagnostics in MuJoCo">
  <br>
  <em>Pretrained G1 policy execution, whole-body command transitions and synchronized quantitative evaluation.</em>
</p>

[Quick start](#quick-start) · [Key features](#key-features) · [Validation](#selected-validation-results) · [Documentation](#documentation) · [Roadmap](#development-roadmap)

## Key Features

- **Policy runtime:** ONNX inference, Isaac Lab deployment metadata validation, configurable joint mappings, observation history, policy adapters and PD actuation with effort limits.
- **Reproducible experiments:** YAML-based command schedules for locomotion and whole-body transitions, headless evaluation, saved configurations and trajectory recording.
- **Configurable environments:** flat terrain, ramps, stairs, seeded rough terrain, walls, tunnels and free-moving rigid objects without modifying the original robot assets.
- **Contact and proprioceptive sensing:** body-level contact forces, normal loads, contact states and native IMU measurements, with configurable self-contact filtering.
- **Multimodal perception:** camera discovery and mounting, RGB-D, object-ID segmentation, camera calibration, point clouds, yaw-aligned ray-cast terrain scans and single-frame elevation maps with validity masks.
- **Evaluation and visualization:** command-tracking errors, base stability, fall detection, runtime metrics, live heightmap markers, interactive plots and synchronized simulation replay with MP4 export.

## Architecture

```text
       YAML configuration + pretrained policy + robot assets
                               |
         Command scheduler --> Policy adapter <--- Robot state
                               |                       ^
                          ONNX Runtime                 |
                               |                       |
                        Joint PD control --------> MuJoCo
                                                       |
                    +------------------+---------------+
                    |                  |               |
              Contact / IMU      Camera / depth    Terrain rays
                    |                  |               |
                    |            Point cloud           |
                    |                  |               |
                    |            Elevation map         |
                    +------------------+---------------+
                                       |
                        Measurement and diagnostics APIs
                                       |
                    Trajectory recording / metrics / replay
```

The policy execution path is separate from optional sensing and diagnostics. Contact measurements can be recorded during execution; camera and elevation-map acquisition are currently available through inspection scripts and programmatic APIs, not inputs to the pretrained actor. Replay uses recorded generalized states and does not rerun policy inference.

## Robot and Runtime Support

| Robot | Policy | Status |
|---|---|---|
| Unitree G1 (29 DoF) | Pretrained Ego-VCP whole-body control | Validated in MuJoCo |
| Unitree AlienGo | Quadruped locomotion | Planned |
| Other humanoids and quadrupeds | Policy-specific adapters | Planned |

**Current stack:** Python, MuJoCo, ONNX Runtime, NumPy and YAML. The G1 deployment runs physics at 200 Hz and policy inference at 50 Hz. ROS 2 is planned as an optional deployment layer; it is not required to run the current runtime.

## Selected Validation Results

Preliminary single-run evaluation of the pretrained G1 policy in MuJoCo:

| Experiment | Duration | Forward RMSE | Lateral RMSE | Yaw RMSE | Torso height RMSE | Fall detected |
|---|---:|---:|---:|---:|---:|---|
| Velocity transitions | 20 s | 0.1364 m/s | 0.0800 m/s | 0.1326 rad/s | 7.25 mm | No |
| Lateral transitions | 20 s | 0.0398 m/s | 0.1169 m/s | 0.0834 rad/s | 5.67 mm | No |
| Whole-body transitions | 15 s | 0.0135 m/s | 0.0025 m/s | 0.0121 rad/s | 15.76 mm | No |

Tracking metrics exclude the initial 2 s warmup. Repeating the velocity-transition experiment from its saved configuration reproduced the reported tracking and stability metrics (runtime timing varied).

### Terrain Perception and Failure Diagnostics

| Experiment | Measured result |
|---|---|
| Flat, stairs and ramp height scans | All grid rays valid; maximum heights match configured geometry |
| Forward terrain grid | 231 rays in approximately 2.0 ms (static-state benchmark) |
| RGB-D stair reconstruction, 128 × 96 | 61.04% grid coverage; 8.93 mm RMSE over valid overlapping cells |
| Camera / terrain perception tests | 31/31 passed with EGL rendering enabled |
| Live ray-cast heightmap visualization | Verified locally in the interactive viewer |
| Dynamic objects | No fall detected in one 15 s rollout |
| 6 cm stairs | Fall detected at 2.82 s; contact and stability diagnostics available |

These results are simulation-based, not a multi-seed robustness or hardware benchmark. The staircase failure is retained as a diagnostic case, not evidence of successful terrain traversal. The current policy is proprioceptive, and perception latency measurements are not end-to-end visual-policy timings. See the [extended validation results](docs/runtime_guide.md#preliminary-g1-validation).

## Quick Start

### Installation

Requirements: Python 3.10+, MuJoCo (3.3.5 or newer recommended for scene composition), ONNX Runtime, NumPy and PyYAML.

```bash
git clone https://github.com/anubhav1772/LeggedRuntime.git
cd LeggedRuntime
python -m pip install -e .
python -m pip install matplotlib imageio imageio-ffmpeg
```

The interactive plotting GUI also requires Tkinter. For headless video export, use a working EGL or OSMesa OpenGL backend. See the [runtime guide](docs/runtime_guide.md#installation) for details.

### 1. Run the simulator or a trained policy

```bash
# Inspect the model without a policy checkpoint
python scripts/simulate.py
```

For policy execution, supply a compatible exported checkpoint and deployment metadata:

```text
checkpoints/g1/flat/
├── policy.onnx
└── deployment_info.json
```

The G1 configuration is defined in [`configs/g1_whole_body.yaml`](configs/g1_whole_body.yaml). See the [policy deployment instructions](docs/runtime_guide.md#policy-deployment) and [upstream Ego-VCP project](https://github.com/HybridRobotics/Ego-VCP) for policy context.

```bash
python scripts/play.py --vx 0.5
python scripts/play.py --schedule configs/experiments/whole_body_transitions.yaml
```

### 2. Record and evaluate a reproducible experiment

```bash
python scripts/play.py \
    --schedule configs/experiments/velocity_transitions.yaml \
    --sensors configs/sensors/g1.yaml --headless \
    --record outputs/evaluations/g1_demo

python scripts/plot_evaluation.py --input outputs/evaluations/g1_demo

MUJOCO_GL=egl python scripts/render_evaluation.py \
    --input outputs/evaluations/g1_demo --width 1280 --height 720
```

Each evaluation saves `config.yaml`, `trajectory.npz` and `metrics.json`. Plot and MP4 exports are written to timestamped subdirectories. Use a fresh recording directory for each experiment. Reproduce scheduled experiments directly from their saved configuration.

### 3. Visualize terrain perception

```bash
python scripts/play.py \
    --scene configs/scenes/rough.yaml --vx 0.5 \
    --terrain-config configs/perception/g1_forward.yaml --show-heightmap
```

The height markers are visualization-only: they neither affect physics nor alter the policy input.

Compare ground-truth ray scans with camera-derived elevation measurements without loading a policy:

```bash
MUJOCO_GL=egl python scripts/inspect_terrain.py \
    --scene configs/scenes/stairs.yaml \
    --config configs/perception/g1_forward.yaml \
    --mount configs/cameras/g1.yaml --width 128 --height 96 \
    --output outputs/perception/g1_stairs_map
```

The exported maps preserve unknown cells as invalid. The simulation segmentation mask is an oracle for geometry filtering, not a physical-robot perception solution.

### 4. Run tests

```bash
python -m pytest tests/ -v

# Enable camera and terrain rendering integration tests
MUJOCO_GL=egl RUN_MUJOCO_RENDER_TESTS=1 \
    python -m pytest tests/test_camera.py tests/test_terrain_perception.py -v
```

## Documentation

| Guide | Contents |
|---|---|
| [Runtime and evaluation](docs/runtime_guide.md) | Installation, CLI, scheduling, recording, replay, repository layout and extended validation |
| [Simulation scenes](docs/scenes.md) | Terrain and obstacle configuration, dynamic objects and scene composition |
| [Contact and native sensors](docs/sensors.md) | Body-level forces, IMU acquisition and contact diagnostics |
| [Camera perception](docs/perception.md) | Camera discovery, mounting, RGB-D calibration and point clouds |
| [Terrain perception](docs/terrain_perception.md) | Ray casting, elevation mapping, coordinate conventions and validity masks |

## Repository Structure

```text
assets/                  # Robot and scene assets
checkpoints/             # Exported policy and deployment metadata
configs/                 # Runtime, schedules, scenes, sensors and perception
legged_runtime/
  commands/              # Policy-independent command scheduler
  controllers/           # Actuator control
  envs/                  # MuJoCo environments and contact / native sensors
  policies/              # Inference and policy-specific adapters
  perception/            # RGB-D, point clouds, ray scans and elevation mapping
  evaluation/            # Recording, metrics, plots and video replay
  robots/                # Robot interfaces and mapping
  utils/                 # Shared runtime utilities
scripts/                 # Execution, inspection and evaluation tools
tests/                   # Unit and integration tests
docs/                    # Technical documentation
media/                   # Curated README demonstrations
outputs/                 # Generated experiment data (local)
```

## Current Scope and Limitations

- Only the G1 whole-body policy is currently validated; other embodiments require compatible assets and policy adapters.
- Perception is independently validated; vision-conditioned closed-loop inference and persistent elevation mapping are not implemented.
- Contact forces are sampled at policy frequency, not physics-substep impact peaks. Existing world-Z height metrics are not terrain-relative clearance metrics.
- Hardware deployment, hard real-time guarantees and broad terrain robustness are not established.

## Development Roadmap

| Phase | Status | Scope |
|---|---|---|
| 1 — Core Runtime | Complete | MuJoCo, ONNX, PD control, metadata validation, G1 adapter |
| 2 — Policy Evaluation | Complete | Command scheduling, reproducible experiments, metrics and replay |
| 3 — Simulation Environments | Implemented | Configurable terrain, contact sensors, RGB-D, height scans, elevation mapping and live diagnostics |
| 4 — Deployment Infrastructure | Next | Optional ROS 2 integration, TF2, RViz and rosbag |
| 5 — Advanced Control | Planned | Hierarchical policies, high-level planners, world models and contact-rich whole-body evaluation |
| 6 — Policy and Robot Generalization | Planned | TorchScript, multi-input ONNX, recurrent inference and additional robot embodiments |

## Acknowledgements

LeggedRuntime builds on [MuJoCo](https://github.com/google-deepmind/mujoco), [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [Ego-VCP](https://github.com/HybridRobotics/Ego-VCP) (pretrained G1 whole-body policy), and [ONNX Runtime](https://github.com/microsoft/onnxruntime). Third-party assets and pretrained policies remain subject to their respective upstream licensing and attribution requirements.

Issues and feedback on policy deployment, reproducibility and evaluation are welcome.
