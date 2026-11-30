"""Inspect ray-cast terrain heights and optionally compare a camera-derived map."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from legged_runtime.envs.scene import load_model, read_scene
from legged_runtime.perception import (ElevationMapper, MujocoCamera, MujocoHeightScanner, compare_height_maps,
                                       geometry_pixel_mask, read_mount, read_terrain_config)

ROOT = Path(__file__).resolve().parents[1]


def export_plots(out, scan, mapped, resolution):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xy = scan["grid_xy"]
    extent = [xy[0, 0, 0] - resolution / 2, xy[-1, 0, 0] + resolution / 2,
              xy[0, 0, 1] - resolution / 2, xy[0, -1, 1] + resolution / 2]
    panels = [("Ray-cast height", scan["height_world"])]
    if mapped is not None:
        panels += [("Camera elevation", mapped["height_world"]), ("Camera − ray", mapped["height_world"] - scan["height_world"])]
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4), squeeze=False, layout="constrained")
    values = np.concatenate([h[np.isfinite(h)] for _, h in panels[:2]])
    lo, hi = (float(values.min()), float(values.max())) if len(values) else (0., 1.)
    if hi - lo < 1e-6:
        lo, hi = lo - 0.01, hi + 0.01
    for i, (ax, (title, h)) in enumerate(zip(axes[0], panels)):
        cmap = plt.get_cmap("coolwarm" if i == 2 else "viridis").copy()
        cmap.set_bad("0.85")
        lim = max(float(np.max(np.abs(h[np.isfinite(h)]))), 1e-3) if np.isfinite(h).any() else 1.
        bounds = (-lim, lim) if i == 2 else (lo, hi)
        im = ax.imshow(h.T, origin="lower", extent=extent, cmap=cmap, vmin=bounds[0], vmax=bounds[1], interpolation="nearest")
        ax.set(title=title, xlabel="Forward x [m]", ylabel="Lateral y [m]", aspect="equal")
        fig.colorbar(im, ax=ax, label="Height [m]" if i != 2 else "Error [m]")
    fig.savefig(out / "height_maps.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("assets/robots/unitree_g1/scene_white.xml"))
    parser.add_argument("--config", type=Path, default=Path("configs/perception/g1.yaml"))
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--mount", type=Path, help="Mount camera and enable camera-based elevation mapping")
    cameras = parser.add_mutually_exclusive_group()
    cameras.add_argument("--camera", help="Existing camera name; enables camera mapping")
    cameras.add_argument("--camera-id", type=int, help="Existing camera ID; enables camera mapping")
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=96)
    parser.add_argument("--max-depth", type=float, default=5.0)
    parser.add_argument("--keyframe", help="Optional MJCF keyframe for preview")
    parser.add_argument("--base-xy", nargs=2, type=float, help="Optional free-root x y for snapshot")
    parser.add_argument("--frames", type=int, default=10, help="Repeated ray scans at same state for benchmark")
    parser.add_argument("--output", type=Path, help="New directory for maps and diagnostics")
    args = parser.parse_args()
    if args.frames < 1 or args.width < 1 or args.height < 1 or not np.isfinite(args.max_depth) or args.max_depth <= 0:
        parser.error("frames, image dimensions and max-depth must be positive")
    if args.output and (ROOT / args.output).exists():
        parser.error("Output directory already exists")

    import mujoco

    cfg = read_terrain_config(ROOT / args.config)
    scene = read_scene(ROOT / args.scene) if args.scene else None
    mount = read_mount(ROOT / args.mount) if args.mount else None
    model = load_model(ROOT / args.model, scene, camera_mount=mount)
    data = mujoco.MjData(model)
    if args.keyframe is not None:
        key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, args.keyframe)
        if key_id < 0:
            parser.error(f"Unknown keyframe: {args.keyframe}")
        mujoco.mj_resetDataKeyframe(model, data, key_id)
    if args.base_xy is not None:
        root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cfg.get("robot_root", cfg["reference_body"]))
        j = int(model.body_jntadr[root]) if root > 0 else -1
        if j < 0 or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE or not np.isfinite(args.base_xy).all():
            parser.error("--base-xy requires a free-joint robot root and finite coordinates")
        adr = model.jnt_qposadr[j]
        data.qpos[adr:adr + 2] = args.base_xy
    mujoco.mj_forward(model, data)
    scanner = MujocoHeightScanner.from_config(model, data, cfg)
    scan = scanner.read()  # warm up
    start = perf_counter()
    for _ in range(args.frames):
        scan = scanner.read()
    ms = 1000 * (perf_counter() - start) / args.frames
    stats = {"grid_shape": list(scanner.grid.shape), "ray_valid_cells": int(scan["valid"].sum()),
             "total_cells": int(scan["valid"].size), "ray_scan_ms": ms, "time_s": scan["time"]}
    if scan["valid"].any():
        stats.update(ray_min_height_m=float(np.nanmin(scan["height_world"])), ray_max_height_m=float(np.nanmax(scan["height_world"])))
    mapped = None
    camera_data = {}
    if mount is not None or args.camera is not None or args.camera_id is not None:
        selector = args.camera if args.camera is not None else args.camera_id
        if selector is None:
            selector = mount["name"]
        mapper = ElevationMapper(scanner.grid, **cfg.get("elevation_map", {}))
        with MujocoCamera(model, data, selector, args.width, args.height) as camera:
            frame = camera.capture(("depth", "segmentation"))
            K = camera.get_intrinsics()
            mask = geometry_pixel_mask(frame["segmentation"], scanner.geom_mask)
            max_depth = min(args.max_depth, camera.far_depth * (1 - 1e-5))
            mapped = mapper.from_depth(frame, K, scanner.frame(), max_depth=max_depth, pixel_mask=mask)
            stats["camera_comparison"] = compare_height_maps(scan, mapped)
            camera_data = {**frame, "K": K, "pixel_mask": mask}
    print(json.dumps(stats, indent=2))
    if args.output:
        out = ROOT / args.output
        out.mkdir(parents=True, exist_ok=False)
        arrays = {f"ray__{k}": v for k, v in scan.items()}
        if mapped is not None:
            arrays.update({f"map__{k}": v for k, v in mapped.items()})
            arrays.update({f"camera__{k}": v for k, v in camera_data.items()})
        np.savez_compressed(out / "terrain.npz", **arrays)
        (out / "metrics.json").write_text(json.dumps(stats, indent=2))
        (out / "config.json").write_text(json.dumps({"terrain_perception": cfg, "scene": scene, "camera_mount": mount,
                                                     "arguments": vars(args)}, indent=2, default=str))
        try:
            export_plots(out, scan, mapped, scanner.grid.resolution)
        except ImportError:
            print("Matplotlib unavailable; raw NPZ saved without plots.")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
