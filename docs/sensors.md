# Contact and sensor interfaces

This update builds on the configurable-scene implementation of Phase 3. It adds optional, read-only contact and native sensor measurements; it does not change the pretrained policy's observations, action dimensions, control frequency, or robot MJCF assets.

## Quick start

From the repository root, with the Phase 3 scene files already installed:

```bash
# Flat-ground standing test
python scripts/play.py --headless --duration 10 --sensors configs/sensors/g1.yaml --record outputs/evaluations/g1_contact_standing

# Scheduled locomotion with contact and IMU recording
python scripts/play.py --headless --schedule configs/experiments/velocity_transitions.yaml --sensors configs/sensors/g1.yaml --record outputs/evaluations/g1_contact_transitions

# Stair experiment (successful locomotion is not guaranteed)
python scripts/play.py --headless --scene configs/scenes/stairs.yaml --vx 0.5 --duration 12 --sensors configs/sensors/g1.yaml --record outputs/evaluations/g1_contact_stairs

# Inspect the recorded sensor data
python scripts/plot_evaluation.py --input outputs/evaluations/g1_contact_transitions
python scripts/render_evaluation.py --input outputs/evaluations/g1_contact_transitions

# Repeat using the embedded scene, commands and sensor configuration
python scripts/play.py --config outputs/evaluations/g1_contact_transitions/config.yaml --headless --record outputs/evaluations/g1_contact_transitions_repeat
```

Use a fresh output directory for each run. `--sensors` requires `--record`. The selected sensor configuration is embedded under `sensors` in the saved configuration. Older deployment and recorded configurations work unchanged. To enable sensors by default, copy the contents of the sensor YAML under a top-level `sensors:` mapping in your deployment YAML. An external sensor YAML overrides that mapping.

## Configuration

```yaml
contacts:
  robot_root: pelvis
  threshold_n: 5.0
  include_self_contacts: false
  bodies:
    - left_ankle_roll_link
    - right_ankle_roll_link
native:
  - imu-pelvis-angular-velocity
  - imu-pelvis-linear-acceleration
```

The supplied G1 configuration also monitors knees, wrist-yaw links, pelvis and torso, and reads both pelvis and torso IMUs. The configured bodies are exact MJCF bodies, not recursive link groups. A contact on an unlisted child body is not assigned to its parent. The root subtree is used only to classify robot self-collisions. With self-collisions disabled, contacts with any other robot link are excluded, even if that other link is not monitored. Contacts with floor, ramp, stairs, obstacles and free bodies are included. The configuration is independent of the scene; body and sensor names are resolved from the compiled model.

## Measurement conventions

MuJoCo gives one contact-frame wrench per solved contact via `mj_contactForce`. The first three components are force, the last three are torque. If `C` is the 3x3 contact frame with rows expressed in world coordinates, the force on geom 2 is `C.T @ wrench[:3]`, and the force on geom 1 is its negative. The forces of all included contacts involving a monitored body are summed with the appropriate sign. Normal loads are summed separately as nonnegative scalars. They do not cancel when two contacts point in opposite directions. A body's contact state is true when its summed normal load is at least the configured threshold. `contact_count` counts included solver-active contact points; it is not necessarily the number of loaded contacts, and one body can have several points on one surface. Self-collisions, if enabled, contribute to both monitored bodies with opposite force signs.

Native sensors are read by `sensor_adr` and `sensor_dim` from `data.sensordata`; they preserve their native units and frames. The G1 gyros are site-frame angular velocity in rad/s; the accelerometers report site-frame specific acceleration in m/s² (including the gravity-related support reading at rest). These are simulator readings, not a calibrated hardware IMU model. No additional noise, filtering, or latency is injected by this interface. Native sensor settings remain those in the original MJCF.

All measurements are taken after the control interval and `mj_forward`, at the recorded state time. For G1 this is 50 Hz, not the 200 Hz physics frequency. These are instantaneous forward-dynamics estimates at the resulting state, not forces integrated across the preceding control interval. Brief impacts may be missed. A sampled peak is not a physics-rate peak or an impact impulse. The interface does not include contact torques, contact partner identities, contact-point positions, terrain clearance, slip, center of pressure, or substep accumulation. These can be added when required by an experiment.

## Programmatic use

```python
from legged_runtime.envs.sensors import MujocoSensors, read_sensors

sensors = MujocoSensors(env.model, env.data, read_sensors("configs/sensors/g1.yaml"))
# After stepping, refresh the derived state, constraints and sensors.
mujoco.mj_forward(env.model, env.data)
sample = sensors.read()
```

The interface does not call `mj_step` or `mj_forward` itself. It is reusable outside `play.py`; use it only when the model and data correspond to the desired state and contact constraints have been evaluated.

## Recorded fields

For N samples and B selected bodies:

| NPZ key | Shape | Meaning |
|---|---|---|
| `contact_body_names` | (N, B) | Repeated fixed-width Unicode names, self-describing channel order |
| `contact_force_w` | (N, B, 3) | Net contact force on each body, world XYZ, N |
| `contact_normal_force` | (N, B) | Sum of individual compressive normal loads, N |
| `contact_count` | (N, B) | Included solver-active points |
| `contact_state` | (N, B) | Thresholded Boolean contact state |
| `sensor__<native-name>` | (N, sensor dimension) | Raw native sensor channels |

All arrays can be read with `allow_pickle=False`. No variable-length contact lists or object arrays are stored. The existing recorder's copy semantics ensure samples are not overwritten by later simulator updates.

```python
import numpy as np

with np.load("outputs/evaluations/g1_contact_transitions/trajectory.npz", allow_pickle=False) as data:
    names = data["contact_body_names"][0].tolist()
    i = names.index("left_ankle_roll_link")
    t = data["time"]
    force = data["contact_force_w"][:, i, :]
    contact = data["contact_state"][:, i]
    print("Recorded contact fraction:", contact.mean())
```

`metrics.json` contains per-body post-warmup contact fractions, mean normal force (including non-contact samples), maximum sampled normal force, mean world-Z force and mean active contact count. A contact fraction for a foot approximates its duty factor only when that contact represents support and the trajectory is representative of gait cycles; wall contacts should not be interpreted as foot-ground support. Contact statistics are omitted when no post-warmup samples exist.

The existing evaluation GUI automatically adds **Contact forces**, **Contact states**, and **Native sensors** tabs where the fields are available. PNG export is unchanged. Diagnostic replay displays the number of active monitored bodies and the largest instantaneous summed normal load. Replay reads recorded values rather than recomputing contacts from kinematic replay. Existing videos and plots without sensor data are unaffected.

## Validation

```bash
python -m pytest tests/test_sensors.py -v
python -m pytest tests/test_scene.py -v
```

A useful physics sanity check is a stationary supported body: its net vertical contact force should approximately balance gravity if no other external loads act. The tests include a 2 kg free sphere whose supported world-Z load should approach 19.62 N. The G1 standing trial provides a more realistic check: the sum of vertical loads on the two monitored ankle-roll links should be near the robot weight if only those links support it. On slopes and during dynamic locomotion this balance is not generally instantaneous, and other supports may contribute.

The existing torso-height and fall-height metrics remain in world Z, not terrain-relative coordinates. Do not interpret these as terrain clearance on stairs or ramps. Terrain-relative height should be defined separately with a clearly specified support surface convention.

See the MuJoCo documentation for contact-frame and native sensor conventions:

- https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-contactforce
- https://mujoco.readthedocs.io/en/stable/XMLreference.html#contact-pair
- https://mujoco.readthedocs.io/en/stable/XMLreference.html#sensor-accelerometer
