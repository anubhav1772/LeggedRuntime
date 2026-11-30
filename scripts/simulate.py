import argparse
import time
from pathlib import Path

import yaml

from legged_runtime.envs.mujoco_env import MujocoEnv
from legged_runtime.envs.scene import read_scene, resolve_scene


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Inspect a MuJoCo scene without policy inference.")
    parser.add_argument("--config", default="configs/g1_whole_body.yaml")
    parser.add_argument("--scene", default=None)
    parser.add_argument("--paused", action="store_true", help="Inspect the initial scene without advancing physics.")
    args = parser.parse_args()

    with open(ROOT / args.config) as f:
        cfg = yaml.safe_load(f)
    scene = read_scene(ROOT / args.scene) if args.scene is not None else resolve_scene(cfg.get("scene"))
    env = MujocoEnv(ROOT / cfg["model_path"], sim_dt=cfg["simulation"]["dt"], scene=scene)
    print(f"[INFO] Scene: {scene['name']} | nq={env.model.nq} nv={env.model.nv} nu={env.model.nu}")

    try:
        env.render()
        while env.is_running:
            start = time.perf_counter()
            if not args.paused:
                env.step()
            env.render()
            remaining = env.sim_dt - (time.perf_counter() - start)
            if remaining > 0:
                time.sleep(remaining)
    except KeyboardInterrupt:
        print("\n[INFO] Simulation interrupted by user.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
