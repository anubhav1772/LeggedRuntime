import argparse
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np
import yaml

from legged_runtime.commands.scheduler import CommandScheduler
from legged_runtime.envs.mujoco_env import MujocoEnv
from legged_runtime.envs.scene import read_scene, resolve_scene
from legged_runtime.envs.sensors import MujocoSensors, read_sensors, resolve_sensors
from legged_runtime.controllers.position_controller import PositionController
from legged_runtime.policies.onnx_policy import ONNXPolicy
from legged_runtime.policies.adapters.whole_body import WholeBodyPolicyAdapter

from legged_runtime.evaluation.recorder import TrajectoryRecorder
from legged_runtime.evaluation.state_extractor import MujocoStateExtractor


ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser(description="Run a trained policy in MuJoCo.")
parser.add_argument("--config", type=str, default="configs/g1_whole_body.yaml")
parser.add_argument("--vx", type=float, default=None)
parser.add_argument("--vy", type=float, default=None)
parser.add_argument("--wz", type=float, default=None)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--duration", type=float, default=None, help="Constant-command rollout duration (default: 20 s).")
parser.add_argument("--scene", type=str, default=None, help="YAML scene configuration; overrides the embedded scene.")
parser.add_argument("--sensors", type=str, default=None, help="YAML sensor configuration for recorded evaluations.")
parser.add_argument("--terrain-config", type=str, default=None, help="YAML terrain grid for the heightmap overlay.")
parser.add_argument("--show-heightmap", action="store_true", help="Draw ray-cast terrain heights in the interactive viewer.")
parser.add_argument("--schedule", type=str, default=None, help="YAML command schedule; determines rollout duration.")
parser.add_argument("--record", type=str, default=None, help="Directory for saving evaluation results.")
parser.add_argument("--warmup", type=float, default=None, help="Warmup duration excluded from tracking metrics.")

args = parser.parse_args()


def validate_metadata(cfg, metadata):
    """Validate the configured joint mappings and controller parameters."""

    joint_cfg = cfg["actuators"]["joints"]

    assert cfg["observations"]["joint_names"] == metadata["observation_joint_names"]
    assert list(joint_cfg.keys()) == metadata["action_joint_names"]

    action_ids = np.asarray(metadata["action_joint_ids"], dtype=np.int32)

    params = np.asarray(list(joint_cfg.values()))

    for i, key in enumerate(["default_joint_pos", "stiffness", "damping", "effort_limits"]):
        expected = np.asarray(metadata[key])[action_ids]
        np.testing.assert_allclose(params[:, i], expected, atol=1e-6)

    np.testing.assert_allclose(cfg["simulation"]["dt"], metadata["physics_dt"])

    assert cfg["simulation"]["decimation"] == metadata["decimation"]
    assert cfg["policy"]["history_length"] == metadata["history_length"]
    assert cfg["policy"]["action_scale"] == metadata["action_scale"]
    assert cfg["policy"]["clip_actions"] == metadata["clip_actions"]
    assert cfg["policy"]["clip_observations"] == metadata["clip_observations"]
    assert cfg["observations"]["scales"] == metadata["observation_scales"]
    assert not metadata["action_delay"]["enabled"]

    print("[INFO] Deployment metadata validation passed.")


def main():
    if args.show_heightmap and args.headless:
        parser.error("--show-heightmap requires the interactive viewer")
    if args.show_heightmap != (args.terrain_config is not None):
        parser.error("--show-heightmap and --terrain-config must be supplied together")

    with open(ROOT / args.config) as f:
        cfg = yaml.safe_load(f)

    with open(ROOT / cfg["metadata_path"]) as f:
        metadata = json.load(f)

    validate_metadata(cfg, metadata)

    dt = cfg["simulation"]["dt"]
    decimation = cfg["simulation"]["decimation"]
    policy_dt = dt * decimation

    # A saved experiment configuration can also contain a resolved schedule.
    schedule_cfg = cfg.get("command_schedule")
    if args.schedule is not None:
        with open(ROOT / args.schedule) as f:
            schedule_cfg = yaml.safe_load(f)
        if not isinstance(schedule_cfg, dict):
            parser.error("Schedule must be a mapping containing sequence")

    scheduler = None
    if schedule_cfg is not None:
        if args.duration is not None or any(value is not None for value in (args.vx, args.vy, args.wz)):
            parser.error("--schedule (including a saved schedule) cannot be combined with --duration, --vx, --vy or --wz")
        try:
            scheduler = CommandScheduler(schedule_cfg["sequence"], cfg["commands"], policy_dt)
        except (KeyError, TypeError, ValueError) as exc:
            parser.error(f"Invalid command schedule: {exc}")
        total_steps = scheduler.total_steps
        cfg["command_schedule"] = scheduler.to_config()
        print(f"[INFO] Command schedule: {scheduler.duration:.2f} s, {total_steps} policy steps")
    else:
        duration = 20.0 if args.duration is None else args.duration
        if not math.isfinite(duration) or duration <= 0:
            parser.error("--duration must be finite and positive")
        ratio = duration / policy_dt
        if not math.isfinite(ratio):
            parser.error("--duration is too large")
        total_steps = max(1, math.ceil(ratio - 1e-9))

    if args.warmup is not None and (not math.isfinite(args.warmup) or args.warmup < 0):
        parser.error("--warmup must be finite and nonnegative")
    if args.record is not None and (ROOT / args.record).exists():
        parser.error(f"Output directory already exists: {ROOT / args.record}")

    try:
        scene = read_scene(ROOT / args.scene) if args.scene is not None else resolve_scene(cfg.get("scene"))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(f"Invalid scene: {exc}")
    cfg["scene"] = scene
    print(f"[INFO] Scene: {scene['name']} | Terrain: {scene['terrain']['type']} | Objects: {len(scene['objects'])}")
    if args.record is not None and (scene["terrain"]["type"] != "flat" or scene["objects"]):
        print("[WARNING] Height metrics and fall height thresholds use world Z, not local terrain clearance.")

    if args.sensors is not None and args.record is None:
        parser.error("--sensors requires --record")
    try:
        sensor_cfg = read_sensors(ROOT / args.sensors) if args.sensors is not None else resolve_sensors(cfg.get("sensors"))
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(f"Invalid sensor configuration: {exc}")
    if args.sensors is not None or "sensors" in cfg:
        cfg["sensors"] = sensor_cfg

    env = MujocoEnv(ROOT / cfg["model_path"], sim_dt=dt, scene=scene)

    scanner = None
    if args.show_heightmap:
        from legged_runtime.perception.raycaster import MujocoHeightScanner
        from legged_runtime.perception.grid import read_terrain_config
        from legged_runtime.perception.terrain_visualizer import draw_heightmap

        try:
            terrain_cfg = read_terrain_config(ROOT / args.terrain_config)
            scanner = MujocoHeightScanner.from_config(env.model, env.data, terrain_cfg)
        except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
            parser.error(f"Invalid terrain configuration: {exc}")
        print(f"[INFO] Heightmap overlay: {scanner.grid.shape}")

    controller = PositionController(env.model, env.data, cfg["actuators"])
    policy = ONNXPolicy(ROOT / cfg["policy_path"])
    adapter = WholeBodyPolicyAdapter(env.model, env.data, cfg)

    recorder = None
    state_extractor = None
    sensors = None

    if args.record is not None:
        evaluation_cfg = cfg["evaluation"]

        if args.warmup is not None:
            evaluation_cfg["warmup_s"] = args.warmup

        state_extractor = MujocoStateExtractor(env.model, env.data, cfg)
        recorder = TrajectoryRecorder(evaluation_cfg)
        if sensor_cfg["contacts"] is not None or sensor_cfg["native"]:
            sensors = MujocoSensors(env.model, env.data, sensor_cfg)
            print("[INFO] Sensor recording enabled (post-step snapshots at policy frequency)")

    if scheduler is None:
        # Override constant commands using CLI arguments.
        for i, value in enumerate([args.vx, args.vy, args.wz]):
            if value is not None:
                adapter.velocity_command[i] = value
        cfg["commands"]["velocity"] = adapter.velocity_command.tolist()
    else:
        # Apply the first segment before initial observation diagnostics.
        adapter.apply_commands(scheduler.commands_at(0))

    # Initialize robot.
    env.reset()

    # Resolve the robot's floating base instead of assuming qpos starts with it.
    base_id = adapter.base_id
    joint_id = env.model.body_jntadr[base_id]
    if env.model.body_jntnum[base_id] != 1 or env.model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("Configured base body must have a single free joint")
    base_adr = env.model.jnt_qposadr[joint_id]
    env.data.qpos[base_adr:base_adr + 3] = cfg["initial_state"]["base_pos"]
    env.data.qpos[base_adr + 3:base_adr + 7] = cfg["initial_state"]["base_quat"]

    controller.reset()
    adapter.reset()

    mujoco.mj_forward(env.model, env.data)

    # Validate policy dimensions.
    assert policy.obs_dim == cfg["policy"]["obs_dim"]
    assert policy.action_dim == cfg["policy"]["action_dim"]

    print("\n--- POLICY INFORMATION ---")
    print("Observation dimension:", policy.obs_dim)
    print("Action dimension:", policy.action_dim)
    print("Physics frequency:", 1.0 / dt)
    print("Policy frequency:", 1.0 / policy_dt)

    print("\n--- JOINT MAPPING ---")
    print("Observation qpos indices:", adapter.obs_mapping.qpos_ids)
    print("Observation qvel indices:", adapter.obs_mapping.qvel_ids)
    print("Action actuator indices:", controller.mapping.actuator_ids)

    # Verify the initial observation.
    obs = adapter.compute_current_observation()

    print("\n--- INITIAL OBSERVATION ---")
    print("Angular velocity:", obs[:3])
    print("Projected gravity:", obs[3:6])
    print("Velocity command:", obs[6:9])
    print("Whole-body command:", obs[9:19])
    print("Joint position error:", obs[19:48])
    print("Joint velocity error:", obs[48:77])
    print("Previous action:", obs[77:106])

    np.testing.assert_allclose(obs[3:6], [0, 0, -1], atol=1e-5)
    np.testing.assert_allclose(obs[19:77], 0.0, atol=1e-5)

    step = 0
    termination = "duration"
    active_segment = None
    rollout_start = time.perf_counter()

    try:
        if not args.headless:
            env.render()
            if scanner is not None and env.is_running:
                draw_heightmap(env.viewer, scanner.read())
                env.render()

        rollout_start = time.perf_counter()

        while step < total_steps:
            if not args.headless and not env.is_running:
                termination = "viewer_closed"
                break

            start = time.perf_counter()
            observation_time = env.data.time

            # Update only at segment boundaries, before constructing the observation.
            if scheduler is not None:
                segment = scheduler.segment_index(step)
                if segment != active_segment:
                    adapter.apply_commands(scheduler.commands_at(step))
                    active_segment = segment
                    print(f"[INFO] t={observation_time:.2f}s | Segment {segment}: {scheduler.label_at(step)}")

            # Construct policy observation.
            obs = adapter.compute_observation()

            # Measure inference latency.
            inference_start = time.perf_counter()
            action = policy(obs)
            inference_latency = (time.perf_counter() - inference_start) * 1000.0

            if not np.all(np.isfinite(action)):
                raise RuntimeError("Policy produced non-finite actions")

            target_pos = controller.process_action(
                action,
                scale=cfg["policy"]["action_scale"],
                clip=cfg["policy"]["clip_actions"]
            )

            # Advance simulation.
            controller.apply(target_pos)
            env.step(n_steps=decimation)

            # Refresh derived quantities for the resulting state.
            mujoco.mj_forward(env.model, env.data)

            adapter.update_action(action)

            # Record evaluation data.
            if recorder is not None:
                recorder.record(
                    observation_time=observation_time,
                    observation=obs,
                    action=action,
                    target_pos=target_pos,
                    inference_latency=inference_latency,
                    **({"command_segment": active_segment} if scheduler is not None else {}),
                    **adapter.get_evaluation_commands(),
                    **state_extractor.get_state(),
                    **(sensors.read() if sensors is not None else {})
                )

            if not args.headless:
                if scanner is not None and env.is_running:
                    # Yaw is undefined when the reference body's forward axis is vertical.
                    try:
                        sample = scanner.read()
                    except ValueError as exc:
                        if "yaw is undefined" not in str(exc):
                            raise
                        with env.viewer.lock():
                            env.viewer.user_scn.ngeom = 0
                    else:
                        draw_heightmap(env.viewer, sample)
                env.render()

            if step % 50 == 0:
                print(
                    f"Time: {env.data.time:.2f} | "
                    f"Height: {env.data.qpos[base_adr + 2]:.3f} | "
                    f"Action norm: {np.linalg.norm(action):.3f}"
                )

            step += 1

            if not args.headless:
                elapsed = time.perf_counter() - start

                if elapsed < policy_dt:
                    time.sleep(policy_dt - elapsed)

    except KeyboardInterrupt:
        termination = "interrupted"
        print("\n[INFO] Simulation interrupted by user.")

    finally:
        rollout_end = time.perf_counter()
        env.close()

    if recorder is not None and recorder.records:
        wall_time = rollout_end - rollout_start
        output_dir = ROOT / args.record

        recorder.save(output_dir, wall_time, termination=termination)

        # Preserve the deployment configuration used for this experiment.
        with open(output_dir / "config.yaml", "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)


if __name__ == "__main__":
    main()
