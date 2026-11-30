"""List compiled cameras or capture a snapshot and benchmark offscreen rendering."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from legged_runtime.envs.scene import load_model, read_scene
from legged_runtime.perception import MujocoCamera, depth_to_pointcloud, discover_cameras, read_mount

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="assets/robots/unitree_g1/scene_white.xml", type=Path)
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--mount", type=Path, help="Optional body-mounted camera YAML")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--camera", help="Existing or mounted camera name")
    group.add_argument("--camera-id", type=int)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=96)
    parser.add_argument("--modalities", nargs="+", choices=["rgb", "depth", "segmentation"], default=["rgb", "depth"])
    parser.add_argument("--keyframe", help="Optional model keyframe for preview")
    parser.add_argument("--frames", type=int, default=1, help="Repeated captures of same state for timing")
    parser.add_argument("--output", type=Path, help="New directory for the snapshot (NPZ and optional PNG previews)")
    args = parser.parse_args()
    if args.frames < 1 or min(args.width, args.height) < 1:
        parser.error("frames and image dimensions must be positive")
    if args.output is not None and (ROOT / args.output).exists():
        parser.error("Output directory already exists")

    import mujoco

    scene = read_scene(ROOT / args.scene) if args.scene else None
    mount = read_mount(ROOT / args.mount) if args.mount else None
    model = load_model(ROOT / args.model, scene, camera_mount=mount)
    cameras = discover_cameras(model)
    print(f"Found {len(cameras)} compiled camera(s)")
    for info in cameras:
        print(json.dumps(info))
    if not cameras:
        print("No MJCF cameras found. Supply --mount to attach a virtual camera.")
        return
    selector = args.camera if args.camera is not None else args.camera_id
    if selector is None and mount is not None:
        selector = mount["name"]
    # List-only unless acquisition explicitly requested.
    if selector is None and args.output is None and args.frames == 1:
        return
    data = mujoco.MjData(model)
    if args.keyframe is not None:
        key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, args.keyframe)
        if key < 0:
            parser.error(f"Unknown keyframe: {args.keyframe}")
        mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)
    with MujocoCamera(model, data, selector, args.width, args.height) as camera:
        frame = camera.capture(args.modalities)  # context and renderer warmup
        start = perf_counter()
        for _ in range(args.frames):
            frame = camera.capture(args.modalities)
        elapsed = perf_counter() - start
        print(f"Capture: {1000 * elapsed / args.frames:.3f} ms/frame | {args.frames / elapsed:.2f} frames/s (static-state rendering only)")
        print(f"Timestamp: {frame['time']:.6f} s")
        for mode in args.modalities:
            value = frame[mode]
            print(f"{mode}: {value.shape} {value.dtype}")
        try:
            K = camera.get_intrinsics()
            frame["K"] = K
            print("K:\n", K)
            if "depth" in frame:
                frame["points_world"] = depth_to_pointcloud(frame["depth"], K, frame["T_world_optical"], max_depth=camera.far_depth * (1 - 1e-5))
                print(f"Valid world points: {len(frame['points_world'])}")
        except NotImplementedError as exc:
            print(f"Calibration/point cloud skipped: {exc}")
        if args.output is not None:
            out = ROOT / args.output
            out.mkdir(parents=True, exist_ok=False)
            np.savez_compressed(out / "frame.npz", **frame)
            (out / "camera.json").write_text(json.dumps({**camera.info, "width": args.width, "height": args.height, "far_depth_m": camera.far_depth, "mount": mount, "scene": scene}, indent=2))
            # NPZ is authoritative: previews are optional, not metric depth storage.
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                if "rgb" in frame:
                    plt.imsave(out / "rgb.png", frame["rgb"])
                if "depth" in frame:
                    depth = frame["depth"]
                    valid = np.isfinite(depth) & (depth > 0) & (depth < camera.far_depth * (1 - 1e-5))
                    if valid.any():
                        plt.imsave(out / "depth_preview.png", np.where(valid, depth, np.nan), cmap="viridis", vmin=0, vmax=max(float(np.percentile(depth[valid], 95)), 1e-6))
            except ImportError:
                print("Matplotlib unavailable; saved raw NPZ without PNG previews.")
            print(f"Saved {out}")


if __name__ == "__main__":
    main()
