"""Named MuJoCo cameras, optional body mounting and raw image acquisition."""
from collections.abc import Mapping
from numbers import Integral

import numpy as np
import yaml


def resolve_mount(cfg):
    """Return one normalized mount specification (body-local position, wxyz)."""
    if not isinstance(cfg, Mapping):
        raise ValueError("Camera mount must be a mapping")
    unknown = set(cfg) - {"name", "parent_body", "position", "quaternion", "fovy"}
    if unknown:
        raise ValueError(f"Unknown camera mount keys: {unknown}")
    for key in ("name", "parent_body"):
        if not isinstance(cfg.get(key), str) or not cfg[key].strip():
            raise ValueError(f"Camera {key} must be a nonempty string")
    pos = np.asarray(cfg.get("position", [0, 0, 0]), dtype=float)
    quat = np.asarray(cfg.get("quaternion", [1, 0, 0, 0]), dtype=float)
    if pos.shape != (3,) or quat.shape != (4,) or not np.isfinite(pos).all() or not np.isfinite(quat).all():
        raise ValueError("Expected finite position (3) and quaternion (4)")
    norm = np.linalg.norm(quat)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Camera quaternion must be nonzero")
    fovy = float(cfg.get("fovy", 75))
    if not 0 < fovy < 180:
        raise ValueError("Camera fovy must be in (0, 180) degrees")
    return {"name": cfg["name"], "parent_body": cfg["parent_body"], "position": pos.tolist(), "quaternion": (quat / norm).tolist(), "fovy": fovy}


def read_mount(path):
    with open(path) as f:
        return resolve_mount(yaml.safe_load(f))


def add_camera_mount(spec, cfg):
    """Attach a fixed camera before compilation; never edit the source MJCF."""
    import mujoco

    cfg = resolve_mount(cfg)
    if any(cam.name == cfg["name"] for cam in spec.cameras):
        raise ValueError(f"Camera already exists: {cfg['name']}")
    body = next((b for b in spec.bodies if b.name == cfg["parent_body"]), None)
    if body is None:
        raise ValueError(f"Unknown camera parent body: {cfg['parent_body']}")
    body.add_camera(name=cfg["name"], pos=cfg["position"], quat=cfg["quaternion"], fovy=cfg["fovy"], mode=mujoco.mjtCamLight.mjCAMLIGHT_FIXED)


def discover_cameras(model):
    """List compiled cameras, including unnamed and world-mounted cameras."""
    import mujoco

    cameras = []
    for i in range(model.ncam):
        body_id = int(model.cam_bodyid[i])
        cameras.append({"id": i, "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i),
                        "parent_body": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id),
                        "body_id": body_id, "body_mounted": body_id != 0, "mode": int(model.cam_mode[i]),
                        "fovy_deg": float(model.cam_fovy[i])})
    return cameras


def pinhole_intrinsics(width, height, fovy):
    """Centered perspective camera, square pixels, integer pixel-center indices."""
    if not isinstance(width, Integral) or not isinstance(height, Integral) or width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive integers")
    if not 0 < fovy < 180:
        raise ValueError("Invalid vertical field of view")
    f = height / (2 * np.tan(np.deg2rad(fovy) / 2))
    return np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1]], dtype=np.float64)


class MujocoCamera:
    """One camera reader. Caller owns physics updates and acquisition cadence."""

    def __init__(self, model, data, camera=None, width=128, height=96):
        import mujoco

        self.mj = mujoco
        self.model, self.data = model, data
        cameras = discover_cameras(model)
        if not cameras:
            raise ValueError("Model has no cameras; attach a camera before compilation")
        if camera is None:
            if len(cameras) != 1:
                raise ValueError("Multiple cameras found; select a camera name or ID")
            camera = cameras[0]["id"]
        if isinstance(camera, str):
            camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if isinstance(camera, bool) or not isinstance(camera, Integral) or not 0 <= camera < model.ncam:
            raise ValueError(f"Unknown camera: {camera}")
        self.id = int(camera)
        self.info = cameras[self.id]
        if any(isinstance(v, bool) or not isinstance(v, Integral) or v <= 0 for v in (width, height)):
            raise ValueError("Image dimensions must be positive integers")
        self.width, self.height = int(width), int(height)
        self.renderer = None
        self.closed = False

    def get_intrinsics(self):
        """K for ordinary fovy cameras; do not guess calibrated/orthographic K."""
        orthographic = getattr(self.model, "cam_orthographic", None)
        if orthographic is not None and orthographic[self.id]:
            raise NotImplementedError("Orthographic cameras need a different projection model")
        sensor_size = getattr(self.model, "cam_sensorsize", None)
        if sensor_size is not None and np.any(sensor_size[self.id] > 0):
            raise NotImplementedError("Explicitly calibrated cameras require their own intrinsic conversion")
        return pinhole_intrinsics(self.width, self.height, self.info["fovy_deg"])

    def get_extrinsics(self):
        """T_world_optical: x right, y down, z forward (OpenCV convention)."""
        transform = np.eye(4)
        rotation = self.data.cam_xmat[self.id].reshape(3, 3)
        transform[:3, :3] = rotation @ np.diag([1, -1, -1])
        transform[:3, 3] = self.data.cam_xpos[self.id]
        return transform

    @property
    def far_depth(self):
        return float(self.model.vis.map.zfar * self.model.stat.extent)

    def capture(self, modalities=("rgb", "depth")):
        """Read at current data.time; depth is optical-axis Z in meters.

        No physics stepping or mj_forward: call after the state is updated.
        Segmentation contains MuJoCo (object ID, object type), not semantic classes.
        """
        if self.closed:
            raise RuntimeError("Camera is closed")
        if isinstance(modalities, str):
            modalities = (modalities,)
        modalities = tuple(modalities)
        if not modalities or len(set(modalities)) != len(modalities) or set(modalities) - {"rgb", "depth", "segmentation"}:
            raise ValueError("Choose unique modalities: rgb, depth, segmentation")
        if self.renderer is None:
            self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, self.width)
            self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, self.height)
            self.renderer = self.mj.Renderer(self.model, height=self.height, width=self.width)
        self.renderer.update_scene(self.data, camera=self.id)
        result = {"time": float(self.data.time), "T_world_optical": self.get_extrinsics()}
        for mode in modalities:
            self.renderer.disable_depth_rendering()
            self.renderer.disable_segmentation_rendering()
            if mode == "depth":
                self.renderer.enable_depth_rendering()
            elif mode == "segmentation":
                self.renderer.enable_segmentation_rendering()
            result[mode] = self.renderer.render().copy()
        return result

    def read_rgb(self):
        return self.capture("rgb")["rgb"]

    def read_depth(self):
        return self.capture("depth")["depth"]

    def read_segmentation(self):
        return self.capture("segmentation")["segmentation"]

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
