"""Read rigid-body contact forces and named native MuJoCo sensors.

Call read() after mj_forward or a complete dynamics evaluation at the desired
state. This module does not step the simulator, add sensors, or change policy
observations.
"""

import math
import re
from pathlib import Path

import numpy as np
import yaml


def _names(values, label):
    if not isinstance(values, list) or any(not isinstance(v, str) or not v.strip() for v in values):
        raise ValueError(f"{label} must be a list of nonempty names")
    if len(set(values)) != len(values):
        raise ValueError(f"Duplicate names in {label}")
    return list(values)


def resolve_sensors(cfg=None):
    """Return a validated, serializable sensor configuration."""
    if cfg is None:
        cfg = {}
    if not isinstance(cfg, dict) or set(cfg) - {"contacts", "native"}:
        raise ValueError("Sensor configuration accepts only contacts and native")
    native = _names(cfg.get("native", []), "native")
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]+", name) for name in native):
        raise ValueError("Native sensor names must use letters, digits, _, ., or -")
    contacts = cfg.get("contacts")
    if contacts is None:
        return {"contacts": None, "native": native}
    allowed = {"robot_root", "bodies", "threshold_n", "include_self_contacts"}
    if not isinstance(contacts, dict) or set(contacts) - allowed:
        raise ValueError("Invalid contacts configuration")
    root = contacts.get("robot_root")
    if not isinstance(root, str) or not root.strip():
        raise ValueError("contacts.robot_root must name the robot's root body")
    bodies = _names(contacts.get("bodies"), "contacts.bodies")
    if not bodies:
        raise ValueError("contacts.bodies must not be empty")
    threshold = contacts.get("threshold_n", 5.0)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("contacts.threshold_n must be finite and positive")
    include_self = contacts.get("include_self_contacts", False)
    if not isinstance(include_self, bool):
        raise ValueError("contacts.include_self_contacts must be boolean")
    return {"contacts": {"robot_root": root, "bodies": bodies, "threshold_n": float(threshold),
                         "include_self_contacts": include_self}, "native": native}


def read_sensors(path):
    with Path(path).open() as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"Empty sensor configuration: {path}")
    return resolve_sensors(cfg)


def aggregate_contacts(contacts, body_ids, robot_ids, threshold_n, include_self_contacts=False):
    """Aggregate (body1, body2, frame, wrench) records into fixed-size arrays.

    frame rows are contact axes expressed in world coordinates; wrench[:3]
    is the force on body2 in the contact frame. Only direct body contacts are
    counted. A whole robot subtree is used to identify self-collisions.
    """
    index = {int(body): i for i, body in enumerate(body_ids)}
    robot_ids = set(robot_ids)
    force = np.zeros((len(index), 3), dtype=np.float64)
    normal = np.zeros(len(index), dtype=np.float64)
    count = np.zeros(len(index), dtype=np.int32)

    for b1, b2, frame, wrench in contacts:
        if b1 == b2 or (b1 not in index and b2 not in index):
            continue
        if not include_self_contacts and b1 in robot_ids and b2 in robot_ids:
            continue
        wrench = np.asarray(wrench, dtype=np.float64)
        force_w = np.asarray(frame, dtype=np.float64).reshape(3, 3).T @ wrench[:3]
        normal_force = max(0.0, float(wrench[0]))
        for body, sign in ((b1, -1), (b2, 1)):
            if body in index:
                i = index[body]
                force[i] += sign * force_w
                normal[i] += normal_force
                count[i] += 1

    return {"contact_force_w": force, "contact_normal_force": normal,
            "contact_count": count, "contact_state": normal >= threshold_n}


class ContactReader:
    """Contact snapshots for selected robot bodies, including environmental objects."""

    def __init__(self, model, data, cfg):
        import mujoco

        self.mj = mujoco
        self.model, self.data = model, data
        self.cfg = cfg
        self.names = tuple(cfg["bodies"])
        root = self._body_id(cfg["robot_root"])
        self.body_ids = tuple(self._body_id(name) for name in self.names)
        self.robot_ids = {root}
        # MuJoCo body indices follow a depth-first tree ordering.
        for body in range(root + 1, model.nbody):
            if int(model.body_parentid[body]) in self.robot_ids:
                self.robot_ids.add(body)
        if not set(self.body_ids).issubset(self.robot_ids):
            raise ValueError("All monitored bodies must belong to contacts.robot_root")
        self._body_set = set(self.body_ids)

    def _body_id(self, name):
        body_id = self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_BODY, name)
        if body_id <= 0:
            raise ValueError(f"Contact body not found or is world: {name}")
        return body_id

    def _contacts(self):
        wrench = np.zeros(6, dtype=np.float64)
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            # Gap-only/excluded contacts have no solver constraint force.
            if contact.efc_address < 0:
                continue
            g1, g2 = map(int, contact.geom)
            # This interface supports rigid geom contacts, not flex contacts.
            if g1 < 0 or g2 < 0:
                continue
            b1, b2 = int(self.model.geom_bodyid[g1]), int(self.model.geom_bodyid[g2])
            if b1 == b2 or (b1 not in self._body_set and b2 not in self._body_set):
                continue
            if not self.cfg["include_self_contacts"] and b1 in self.robot_ids and b2 in self.robot_ids:
                continue
            self.mj.mj_contactForce(self.model, self.data, i, wrench)
            yield b1, b2, contact.frame, wrench

    def read(self):
        sample = aggregate_contacts(self._contacts(), self.body_ids, self.robot_ids,
                                    self.cfg["threshold_n"], self.cfg["include_self_contacts"])
        # Fixed-width Unicode, not an object array: NPZ works with allow_pickle=False.
        sample["contact_body_names"] = np.asarray(self.names, dtype=str)
        return sample


class NativeSensorReader:
    """Read existing MJCF sensors by name, preserving native units and frames."""

    def __init__(self, model, data, names):
        import mujoco

        self.data = data
        self.channels = {}
        for name in names:
            sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
            if sensor_id < 0:
                raise ValueError(f"Native MuJoCo sensor not found: {name}")
            start = int(model.sensor_adr[sensor_id])
            dim = int(model.sensor_dim[sensor_id])
            if dim <= 0:
                raise ValueError(f"Invalid dimension for sensor: {name}")
            self.channels[name] = slice(start, start + dim)

    def read(self):
        return {f"sensor__{name}": self.data.sensordata[sl].copy() for name, sl in self.channels.items()}


class MujocoSensors:
    """Optional fixed-shape sensor interface for recording and future controllers."""

    def __init__(self, model, data, cfg=None):
        self.cfg = resolve_sensors(cfg)
        contacts = self.cfg["contacts"]
        self.contacts = ContactReader(model, data, contacts) if contacts is not None else None
        self.native = NativeSensorReader(model, data, self.cfg["native"]) if self.cfg["native"] else None

    def read(self):
        sample = self.contacts.read() if self.contacts is not None else {}
        if self.native is not None:
            sample.update(self.native.read())
        return sample
