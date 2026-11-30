"""Configuration, geometry and optional MuJoCo integration tests."""

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from legged_runtime.envs.scene import load_model, read_scene, resolve_scene, terrain_geometries


ROOT = Path(__file__).resolve().parents[1]


def test_flat_is_default():
    assert resolve_scene() == {"name": "flat", "terrain": {"type": "flat"}, "objects": []}
    assert terrain_geometries({"type": "flat"}) == []


@pytest.mark.parametrize("name", ["flat", "ramp", "stairs", "rough", "wall", "tunnel", "dynamic_objects"])
def test_example_config_round_trip(name):
    cfg = read_scene(ROOT / f"configs/scenes/{name}.yaml")
    assert resolve_scene(yaml.safe_load(yaml.safe_dump(cfg))) == cfg


def test_ramp_surface_endpoints():
    t = resolve_scene({"terrain": {"type": "ramp", "angle_deg": 10, "length": 2}})["terrain"]
    geoms = terrain_geometries(t)
    height = 2 * math.tan(math.radians(10))
    for geom, expected_start, expected_end in ((geoms[0], [1, 0, 0], [3, 0, height]),
                                               (geoms[1], [4, 0, height], [6, 0, 0])):
        # Recover the rotation from the wxyz quaternion (rotation about Y).
        theta = -2 * math.atan2(geom["quat"][2], geom["quat"][0])
        axis = np.array([math.cos(theta), 0, math.sin(theta)])
        normal = np.array([-math.sin(theta), 0, math.cos(theta)])
        top = np.array(geom["pos"]) + geom["size"][2] * normal
        np.testing.assert_allclose(top - geom["size"][0] * axis, expected_start, atol=1e-12)
        np.testing.assert_allclose(top + geom["size"][0] * axis, expected_end, atol=1e-12)
    assert math.isclose(2 * geoms[2]["size"][2], height)


def test_stair_heights():
    geoms = terrain_geometries({"type": "stairs", "steps": 3, "step_height": 0.05})
    np.testing.assert_allclose([2 * g["size"][2] for g in geoms], [0.05, 0.1, 0.15, 0.1, 0.05])


def test_rough_terrain_repeatability():
    terrain = {"type": "rough", "rows": 3, "cols": 4, "max_height": 0.04, "seed": 12}
    a = terrain_geometries(terrain)
    assert a == terrain_geometries(terrain)
    assert a != terrain_geometries({**terrain, "seed": 13})
    assert len(a) == 12
    assert all(0 < 2 * g["size"][2] <= 0.04 for g in a)


def test_object_quaternion_and_mass():
    cfg = resolve_scene({"objects": [{"name": "ball", "shape": "sphere", "pos": [1, 0, 0.2], "size": [0.1],
                                      "dynamic": True, "mass": 0.5, "quat": [2, 0, 0, 0]}]})
    assert cfg["objects"][0]["quat"] == [1, 0, 0, 0]
    assert cfg["objects"][0]["mass"] == 0.5


OBJ = {"name": "box", "pos": [1, 0, 0.1], "size": [0.1, 0.1, 0.1]}


@pytest.mark.parametrize("cfg", [
    {"bad": 1}, {"terrain": {"type": "unknown"}}, {"terrain": {"type": "ramp", "angle_deg": 0}},
    {"terrain": {"type": "stairs", "steps": 2.5}}, {"terrain": {"type": "rough", "rows": 100, "cols": 100}},
    {"terrain": {"type": "ramp", "length": float("nan")}}, {"objects": [OBJ, OBJ]},
    {"objects": [{**OBJ, "size": [0.1]}]}, {"objects": [{**OBJ, "dynamic": "true"}]},
    {"objects": [{**OBJ, "dynamic": True, "mass": -1}]}, {"objects": [{**OBJ, "quat": [0, 0, 0, 0]}]},
    {"objects": [{**OBJ, "mass": 1}]}, {"objects": [{**OBJ, "rgba": [1, 2, 0, 1]}]},
])
def test_invalid_configs(cfg):
    with pytest.raises(ValueError):
        resolve_scene(cfg)


@pytest.fixture
def toy_model(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    if not hasattr(mujoco, "MjSpec"):
        pytest.skip("MjSpec unavailable")
    # Includes a keyframe and one robot joint/actuator, exercising free-body append.
    path = tmp_path / "toy.xml"
    path.write_text('''<mujoco><worldbody>
      <geom name="floor" type="plane" size="0 0 .1"/>
      <body name="base" pos="0 0 1"><freejoint name="root"/><geom type="sphere" size=".1"/>
        <body pos="0 0 .2"><joint name="hinge"/><geom type="sphere" size=".05"/></body>
      </body></worldbody><actuator><motor joint="hinge"/></actuator>
      <keyframe><key name="test" qpos="0 0 1 1 0 0 0 .2" qvel="0 0 0 0 0 0 .1"/></keyframe>
      </mujoco>''')
    return mujoco, path


def test_static_geometry_does_not_change_state_dimensions(toy_model):
    mj, path = toy_model
    a = load_model(path)
    b = load_model(path, {"terrain": {"type": "stairs"}})
    assert (a.nq, a.nv, a.nu) == (b.nq, b.nv, b.nu)
    assert b.ngeom == a.ngeom + 7
    np.testing.assert_array_equal(a.key_qpos, b.key_qpos)
    np.testing.assert_array_equal(a.jnt_qposadr, b.jnt_qposadr)


def test_dynamic_objects_and_keyframe(toy_model):
    mj, path = toy_model
    cfg = {"objects": [{"name": "ball", "shape": "sphere", "pos": [1, 0, 0.5], "size": [0.1],
                       "mass": 0.5, "dynamic": True}]}
    a, b = load_model(path), load_model(path, cfg)
    assert (b.nq, b.nv, b.nu) == (a.nq + 7, a.nv + 6, a.nu)
    np.testing.assert_allclose(b.key_qpos[0, :a.nq], a.key_qpos[0])
    np.testing.assert_allclose(b.key_qpos[0, a.nq:], [1, 0, 0.5, 1, 0, 0, 0])
    np.testing.assert_allclose(b.key_qvel[0, :a.nv], a.key_qvel[0])
    data = mj.MjData(b)
    mj.mj_forward(b, data)
    ball = mj.mj_name2id(b, mj.mjtObj.mjOBJ_BODY, "lr_object_ball")
    assert ball > 0
    assert math.isclose(b.body_mass[ball], 0.5)
    z = data.xpos[ball, 2]
    for _ in range(100):
        mj.mj_step(b, data)
    mj.mj_forward(b, data)
    assert data.xpos[ball, 2] < z
    state = data.qpos.copy()
    replay_model = load_model(path, resolve_scene(cfg))
    replay_data = mj.MjData(replay_model)
    replay_data.qpos[:] = state
    replay_data.qvel[:] = data.qvel
    mj.mj_forward(replay_model, replay_data)
    np.testing.assert_allclose(replay_data.xpos, data.xpos)


@pytest.mark.parametrize("name", ["flat", "ramp", "stairs", "rough", "wall", "tunnel", "dynamic_objects"])
def test_g1_scene_compilation(name):
    pytest.importorskip("mujoco")
    path = ROOT / "assets/robots/unitree_g1/scene_white.xml"
    if not path.exists():
        pytest.skip("G1 assets not available")
    base = load_model(path)
    model = load_model(path, read_scene(ROOT / f"configs/scenes/{name}.yaml"))
    extra = 2 if name == "dynamic_objects" else 0
    assert (model.nq, model.nv, model.nu) == (base.nq + 7 * extra, base.nv + 6 * extra, base.nu)
    np.testing.assert_array_equal(model.jnt_qposadr[:base.njnt], base.jnt_qposadr)
    np.testing.assert_array_equal(model.actuator_trnid, base.actuator_trnid)
