"""Compose reproducible terrain and objects with an existing MuJoCo scene.

Configuration and geometry generation are independent of MuJoCo. Only
load_model() imports MuJoCo. Distances are in meters, angles in degrees.
"""

import math
from collections.abc import Mapping
from pathlib import Path
import random

import yaml


TERRAIN_DEFAULTS = {
    "flat": {},
    "ramp": {"start_x": 1.0, "center_y": 0.0, "width": 2.0, "length": 2.0, "angle_deg": 8.0, "platform_length": 1.0, "thickness": 0.1},
    "stairs": {"start_x": 1.0, "center_y": 0.0, "width": 2.0, "step_depth": 0.3, "step_height": 0.06, "steps": 4},
    "rough": {"start_x": 1.0, "center_y": 0.0, "rows": 12, "cols": 8, "cell_size": 0.25, "max_height": 0.04, "seed": 42},
}
TERRAIN_COLOR = [0.72, 0.76, 0.80, 1.0]
SHAPE_DIMS = {"box": 3, "sphere": 1, "cylinder": 2, "capsule": 2}


def _mapping(value, name):
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return dict(value)


def _check_keys(value, allowed, name):
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {name} keys: {sorted(map(str, unknown))}")


def _number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    return float(value)


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _vector(value, length, name, *, positive=False):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{name} must contain {length} numbers")
    return [_number(v, name, positive=positive) for v in value]


def resolve_scene(scene=None):
    """Validate and return a fully specified, YAML-serializable scene mapping."""
    scene = {} if scene is None else _mapping(scene, "scene")
    _check_keys(scene, {"name", "terrain", "objects"}, "scene")
    name = scene.get("name", "flat")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("scene.name must be a nonempty string")
    terrain = _mapping(scene.get("terrain", {}), "terrain")
    kind = terrain.get("type", "flat")
    if not isinstance(kind, str) or kind not in TERRAIN_DEFAULTS:
        raise ValueError(f"Unsupported terrain type: {kind}")
    defaults = TERRAIN_DEFAULTS[kind]
    _check_keys(terrain, {"type", *defaults}, "terrain")
    terrain = {"type": kind, **defaults, **terrain}
    for key in defaults:
        if key in {"steps", "rows", "cols", "seed"}:
            terrain[key] = _integer(terrain[key], f"terrain.{key}", minimum=0 if key == "seed" else 1)
        else:
            terrain[key] = _number(terrain[key], f"terrain.{key}", positive=key not in {"start_x", "center_y"})
    if kind == "ramp" and not 0 < terrain["angle_deg"] < 60:
        raise ValueError("terrain.angle_deg must be in (0, 60)")
    if kind == "rough" and terrain["rows"] * terrain["cols"] > 4096:
        raise ValueError("Rough terrain is limited to 4096 tiles")
    if kind == "stairs" and terrain["steps"] > 100:
        raise ValueError("Stairs are limited to 100 ascending steps")

    raw_objects = scene.get("objects", [])
    if not isinstance(raw_objects, list):
        raise ValueError("scene.objects must be a list")
    objects, names = [], set()
    for item in raw_objects:
        obj = _mapping(item, "object")
        _check_keys(obj, {"name", "shape", "pos", "size", "quat", "rgba", "dynamic", "mass", "friction"}, "object")
        obj_name = obj.get("name")
        if not isinstance(obj_name, str) or not obj_name or not obj_name.replace("_", "").isalnum():
            raise ValueError("Object names must contain letters, digits or underscores")
        if obj_name in names:
            raise ValueError(f"Duplicate object name: {obj_name}")
        names.add(obj_name)
        shape = obj.get("shape", "box")
        if not isinstance(shape, str) or shape not in SHAPE_DIMS:
            raise ValueError(f"Unsupported object shape: {shape}")
        dynamic = obj.get("dynamic", False)
        if not isinstance(dynamic, bool):
            raise ValueError("object.dynamic must be a boolean")
        quat = _vector(obj.get("quat", [1, 0, 0, 0]), 4, "object.quat")
        norm = math.hypot(*quat)
        if norm == 0 or not math.isfinite(norm):
            raise ValueError("object.quat must be a nonzero quaternion")
        # Preserve already-normalized values on config round trips.
        if not math.isclose(norm, 1.0, rel_tol=1e-12, abs_tol=1e-12):
            quat = [v / norm for v in quat]
        rgba = _vector(obj.get("rgba", [0.35, 0.55, 0.80, 1.0]), 4, "object.rgba")
        if any(not 0 <= v <= 1 for v in rgba):
            raise ValueError("object.rgba values must be in [0, 1]")
        friction = _vector(obj.get("friction", [0.8, 0.005, 0.0001]), 3, "object.friction")
        if any(v < 0 for v in friction):
            raise ValueError("object.friction must be nonnegative")
        resolved = {"name": obj_name, "shape": shape, "pos": _vector(obj.get("pos"), 3, "object.pos"),
                    "size": _vector(obj.get("size"), SHAPE_DIMS[shape], "object.size", positive=True),
                    "quat": quat, "rgba": rgba, "dynamic": dynamic, "friction": friction}
        if dynamic:
            resolved["mass"] = _number(obj.get("mass", 1.0), "object.mass", positive=True)
        elif "mass" in obj:
            raise ValueError("object.mass is only valid for dynamic objects")
        objects.append(resolved)
    return {"name": name, "terrain": terrain, "objects": objects}


def read_scene(path):
    with open(path) as f:
        raw = yaml.safe_load(f)
    if raw is None:
        raise ValueError(f"Empty scene file: {path}")
    return resolve_scene(raw)


def terrain_geometries(terrain):
    """Return static boxes; the original ground plane is retained underneath."""
    t = resolve_scene({"terrain": terrain})["terrain"]
    kind = t["type"]
    if kind == "flat":
        return []
    x, y = t["start_x"], t["center_y"]
    geoms = []

    def box(name, pos, size, quat=(1, 0, 0, 0)):
        geoms.append({"name": name, "pos": list(pos), "size": list(size), "quat": list(quat)})

    if kind == "ramp":
        length, width, thickness = t["length"], t["width"], t["thickness"]
        angle = math.radians(t["angle_deg"])
        height = length * math.tan(angle)
        platform = t["platform_length"]
        for name, start, start_z, theta in (("up", x, 0.0, angle), ("down", x + length + platform, height, -angle)):
            # Top face midpoint minus half the thickness along its outward normal.
            center = [start + length / 2 + thickness / 2 * math.sin(theta), y,
                      start_z + length * math.tan(theta) / 2 - thickness / 2 * math.cos(theta)]
            quat = [math.cos(theta / 2), 0, -math.sin(theta / 2), 0]
            box(f"ramp_{name}", center, [length / (2 * math.cos(theta)), width / 2, thickness / 2], quat)
        box("ramp_platform", [x + length + platform / 2, y, height / 2], [platform / 2, width / 2, height / 2])
    elif kind == "stairs":
        depth, width, step_height, count = t["step_depth"], t["width"], t["step_height"], t["steps"]
        levels = list(range(1, count + 1)) + list(range(count - 1, 0, -1))
        for i, level in enumerate(levels):
            height = level * step_height
            box(f"step_{i}", [x + (i + 0.5) * depth, y, height / 2], [depth / 2, width / 2, height / 2])
    elif kind == "rough":
        rng = random.Random(t["seed"])
        cell = t["cell_size"]
        for i in range(t["rows"]):
            for j in range(t["cols"]):
                height = max(0.001 * t["max_height"], rng.random() * t["max_height"])
                box(f"tile_{i}_{j}", [x + (i + 0.5) * cell, y + (j + 0.5 - t["cols"] / 2) * cell, height / 2],
                    [cell / 2, cell / 2, height / 2])
    return geoms


def load_model(model_path, scene=None, camera_mount=None):
    """Load unchanged flat MJCF or compile a composed scene using MjSpec.

    Added static geoms do not change nq/nv; free bodies add 7/6 respectively.
    Existing assets and robot actuator definitions are never edited on disk.
    """
    import mujoco

    model_path = Path(model_path).resolve()
    cfg = resolve_scene(scene)
    terrain = terrain_geometries(cfg["terrain"])
    if not terrain and not cfg["objects"] and camera_mount is None:
        return mujoco.MjModel.from_xml_path(str(model_path))
    if not hasattr(mujoco, "MjSpec"):
        raise RuntimeError("Configurable scenes require MuJoCo with MjSpec support (recommended >= 3.3.5)")

    spec = mujoco.MjSpec.from_file(str(model_path))
    for geom in terrain:
        spec.worldbody.add_geom(name=f"lr_terrain_{geom['name']}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=geom["pos"], size=geom["size"], quat=geom["quat"], rgba=TERRAIN_COLOR)

    # A free joint is appended after existing worldbody children. Extend any
    # explicit keyframe state vectors to account for the appended free bodies.
    free_qpos = []
    for obj in cfg["objects"]:
        name = f"lr_object_{obj['name']}"
        shape = getattr(mujoco.mjtGeom, f"mjGEOM_{obj['shape'].upper()}")
        size = obj["size"] + [0.0] * (3 - len(obj["size"]))
        geom_args = dict(name=f"{name}_geom", type=shape, size=size, rgba=obj["rgba"], friction=obj["friction"])
        if obj["dynamic"]:
            body = spec.worldbody.add_body(name=name, pos=obj["pos"], quat=obj["quat"])
            body.add_freejoint(name=f"{name}_joint")
            body.add_geom(**geom_args, mass=obj["mass"])
            free_qpos.extend(obj["pos"] + obj["quat"])
        else:
            spec.worldbody.add_geom(**geom_args, pos=obj["pos"], quat=obj["quat"])
    if free_qpos:
        free_qvel = [0.0] * (6 * (len(free_qpos) // 7))
        for key in spec.keys:
            if len(key.qpos):
                key.qpos = list(key.qpos) + free_qpos
            if len(key.qvel):
                key.qvel = list(key.qvel) + free_qvel
    if camera_mount is not None:
        from legged_runtime.perception.camera import add_camera_mount
        add_camera_mount(spec, camera_mount)
    return spec.compile()
