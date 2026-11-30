"""Sensor interface unit tests and optional real MuJoCo integration tests."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from legged_runtime.envs.sensors import MujocoSensors, aggregate_contacts, read_sensors, resolve_sensors
from legged_runtime.evaluation.metrics import compute_contact_metrics, compute_metrics

ROOT = Path(__file__).resolve().parents[1]
CFG = {"contacts": {"robot_root": "base", "bodies": ["base"], "threshold_n": 5}}


def test_disabled():
    assert resolve_sensors() == {"contacts": None, "native": []}
    assert MujocoSensors(None, None).read() == {}


def test_example_config():
    cfg = read_sensors(ROOT / "configs/sensors/g1.yaml")
    assert resolve_sensors(yaml.safe_load(yaml.safe_dump(cfg))) == cfg
    assert len(cfg["contacts"]["bodies"]) == 8
    assert len(cfg["native"]) == 4


@pytest.mark.parametrize("cfg", [[], {"unknown": 1}, {"native": "imu"}, {"native": ["imu", "imu"]},
    {"native": ["a/b"]}, {"contacts": {}}, {"contacts": {"robot_root": "base", "bodies": []}},
    {"contacts": {**CFG["contacts"], "threshold_n": 0}}, {"contacts": {**CFG["contacts"], "threshold_n": float("nan")}},
    {"contacts": {**CFG["contacts"], "include_self_contacts": "false"}},
    {"contacts": {**CFG["contacts"], "bodies": ["base", "base"]}}])
def test_invalid_config(cfg):
    with pytest.raises(ValueError):
        resolve_sensors(cfg)


def test_force_rotation_sign_and_multiple_contacts():
    frame = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    wrench = np.array([10, 2, 3, 0, 0, 0])
    reverse_frame = frame * np.array([[-1], [1], [-1]])
    reverse_wrench = np.array([10, -2, 3, 0, 0, 0])
    contacts = [(0, 1, frame, wrench), (1, 0, reverse_frame, reverse_wrench), (0, 2, frame, wrench)]
    r = aggregate_contacts(contacts, [1, 2, 3], {1, 2, 3}, 15)
    np.testing.assert_allclose(r["contact_force_w"], [[4, 6, 20], [2, 3, 10], [0, 0, 0]])
    np.testing.assert_allclose(r["contact_normal_force"], [20, 10, 0])
    np.testing.assert_array_equal(r["contact_count"], [2, 1, 0])
    np.testing.assert_array_equal(r["contact_state"], [True, False, False])


def test_self_contact_excluded_even_for_unmonitored_robot_body():
    contacts = [(1, 2, np.eye(3), [10, 0, 0, 0, 0, 0]), (1, 3, np.eye(3), [20, 0, 0, 0, 0, 0])]
    r = aggregate_contacts(contacts, [1], {1, 2}, 5)
    np.testing.assert_allclose(r["contact_force_w"], [[-20, 0, 0]])
    assert r["contact_count"][0] == 1


def test_self_contact_optional_action_reaction():
    r = aggregate_contacts([(1, 2, np.eye(3), [10, 0, 0, 0, 0, 0])], [1, 2], {1, 2}, 5, True)
    np.testing.assert_allclose(r["contact_force_w"], [[-10, 0, 0], [10, 0, 0]])
    np.testing.assert_allclose(r["contact_normal_force"], [10, 10])


def test_opposing_contacts_do_not_cancel_contact_state():
    r = aggregate_contacts([(0, 1, np.eye(3), [10, 0, 0, 0, 0, 0]), (1, 0, np.eye(3), [10, 0, 0, 0, 0, 0])], [1], {1}, 5)
    np.testing.assert_allclose(r["contact_force_w"], [[0, 0, 0]])
    assert r["contact_normal_force"][0] == 20
    assert r["contact_state"][0]


def synthetic_trajectory():
    t = np.array([0.02, 0.04, 0.06])
    normal = np.array([[0, 100], [10, 0], [20, 10]], dtype=float)
    force = np.zeros((3, 2, 3))
    force[:, :, 2] = normal
    return {"time": t, "observation_time": t - 0.02, "contact_body_names": np.tile(["left", "right"], (3, 1)),
            "contact_force_w": force, "contact_normal_force": normal, "contact_count": (normal > 0).astype(int),
            "contact_state": normal >= 5, "sensor__imu-pelvis-angular-velocity": np.zeros((3, 3))}


def test_metrics_and_legacy_compatibility():
    data = synthetic_trajectory()
    cfg = {"warmup_s": 0.03, "fall_detection": {"enabled": False}, "metrics": dict.fromkeys(
        ["velocity_tracking", "base_stability", "torso_height_tracking", "real_time_factor", "inference_latency"], False)}
    result = compute_metrics(data, 0.01, cfg)["contacts"]
    assert result["left"]["contact_fraction"] == 1.0
    assert result["left"]["mean_normal_force_n"] == 15
    assert result["right"]["max_sampled_normal_force_n"] == 10
    assert result["right"]["contact_fraction"] == 0.5
    assert compute_contact_metrics({"time": data["time"]}, np.ones(3, bool)) is None


def test_sensor_plot_export(tmp_path):
    pytest.importorskip("matplotlib")
    from legged_runtime.evaluation.visualization import create_figures, export_figures, load_evaluation
    np.savez_compressed(tmp_path / "trajectory.npz", **synthetic_trajectory())
    data, metrics = load_evaluation(tmp_path)
    figures = create_figures(data, metrics)
    assert set(figures) == {"contact_forces", "contact_states", "native_sensors"}
    output = export_figures(figures, tmp_path, dpi=60)
    assert len(list(output.glob("*.png"))) == 3


@pytest.fixture
def physics():
    mj = pytest.importorskip("mujoco")
    model = mj.MjModel.from_xml_string('''<mujoco><option timestep=".002"/>
      <worldbody><geom name="floor" type="plane" size="0 0 .1"/>
        <body name="base" pos="0 0 .1"><freejoint/><geom type="sphere" size=".1" mass="2"/>
          <site name="imu" size=".01"/></body>
        <body name="object" pos="1 0 .1"><freejoint/><geom type="sphere" size=".1" mass="1"/></body>
      </worldbody><sensor><gyro name="gyro" site="imu"/><accelerometer name="accel" site="imu"/></sensor></mujoco>''')
    return mj, model, mj.MjData(model)


def test_physics_support_force_and_native_channels(physics):
    mj, model, data = physics
    sensors = MujocoSensors(model, data, {**CFG, "native": ["gyro", "accel"]})
    for _ in range(1500):
        mj.mj_step(model, data)
    mj.mj_forward(model, data)
    r = sensors.read()
    np.testing.assert_allclose(r["contact_force_w"][0], [0, 0, 2 * 9.81], atol=0.2)
    np.testing.assert_allclose(r["contact_normal_force"], [2 * 9.81], atol=0.2)
    assert r["contact_state"][0]
    assert r["sensor__gyro"].shape == (3,)
    np.testing.assert_allclose(r["sensor__accel"], [0, 0, 9.81], atol=0.2)
    old = r["sensor__gyro"].copy()
    data.sensordata[:] = 10
    np.testing.assert_array_equal(r["sensor__gyro"], old)


def test_physics_airborne(physics):
    mj, model, data = physics
    sensors = MujocoSensors(model, data, CFG)
    data.qpos[2] = 1
    mj.mj_forward(model, data)
    r = sensors.read()
    assert not r["contact_state"][0]
    np.testing.assert_array_equal(r["contact_force_w"], np.zeros((1, 3)))


def test_physics_reject_nonrobot_and_missing_channels(physics):
    _, model, data = physics
    with pytest.raises(ValueError, match="belong"):
        MujocoSensors(model, data, {"contacts": {**CFG["contacts"], "bodies": ["object"]}})
    with pytest.raises(ValueError, match="not found"):
        MujocoSensors(model, data, {"native": ["not_a_sensor"]})


def test_g1_sensor_names():
    mj = pytest.importorskip("mujoco")
    path = ROOT / "assets/robots/unitree_g1/scene_white.xml"
    if not path.exists():
        pytest.skip("G1 assets not available")
    model = mj.MjModel.from_xml_path(str(path))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    r = MujocoSensors(model, data, read_sensors(ROOT / "configs/sensors/g1.yaml")).read()
    assert r["contact_force_w"].shape == (8, 3)
    assert r["sensor__imu-torso-linear-acceleration"].shape == (3,)


def test_recorded_contact_replay_indicator():
    pytest.importorskip("matplotlib")
    from legged_runtime.evaluation.replay import DiagnosticFrame
    data = synthetic_trajectory()
    frame = DiagnosticFrame(data, {}, {}, data["time"], data["observation_time"], 640, 360)
    rgb = frame.render(np.zeros((160, 160, 3), dtype=np.uint8), 1)
    assert rgb.shape == (360, 640, 3)
    assert "Contact bodies: 1/2" in frame.contact_status.get_text()
    assert "10.0 N (left)" in frame.contact_status.get_text()
    legacy = DiagnosticFrame({"time": data["time"]}, {}, {}, data["time"], data["observation_time"], 640, 360)
    assert legacy.contact_status is None


def test_mocked_mujoco_binding_and_sensor_copy(monkeypatch):
    """Check Python-side name resolution, solver filtering and native slices."""
    import sys
    from types import SimpleNamespace as NS

    frame = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    body_names = {"base": 1, "foot": 2, "unmonitored": 3, "object": 4}
    model = NS(nbody=5, body_parentid=np.array([0, 0, 1, 1, 0]),
               geom_bodyid=np.array([0, 2, 3, 4]), sensor_adr=np.array([3]), sensor_dim=np.array([3]))
    data = NS(ncon=4, contact=[NS(geom=[0, 1], frame=frame, efc_address=0),
                              NS(geom=[2, 1], frame=frame, efc_address=3),
                              NS(geom=[0, 1], frame=frame, efc_address=-1),
                              NS(geom=[3, 1], frame=frame, efc_address=6)],
              sensordata=np.arange(8, dtype=float))
    calls = []

    def name2id(model, kind, name):
        return (body_names if kind == 1 else {"gyro": 0}).get(name, -1)

    def contact_force(model, data, i, out):
        calls.append(i)
        out[:] = [10, 0, 0, 0, 0, 0]

    monkeypatch.setitem(sys.modules, "mujoco", NS(mjtObj=NS(mjOBJ_BODY=1, mjOBJ_SENSOR=2),
                                                mj_name2id=name2id, mj_contactForce=contact_force))
    sensors = MujocoSensors(model, data, {"contacts": {"robot_root": "base", "bodies": ["foot"]}, "native": ["gyro"]})
    r = sensors.read()
    assert calls == [0, 3]
    np.testing.assert_allclose(r["contact_force_w"], [[0, 0, 20]])
    np.testing.assert_array_equal(r["sensor__gyro"], [3, 4, 5])
    data.sensordata[:] = 0
    np.testing.assert_array_equal(r["sensor__gyro"], [3, 4, 5])
