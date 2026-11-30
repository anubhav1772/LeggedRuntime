import numpy as np
import pytest

from legged_runtime.perception.camera import MujocoCamera, discover_cameras, pinhole_intrinsics, resolve_mount
from legged_runtime.perception.pointcloud import depth_to_pointcloud


def test_mount():
    cfg = resolve_mount({"name": "cam", "parent_body": "base", "quaternion": [2, 0, 0, 0]})
    assert cfg["quaternion"] == [1, 0, 0, 0]
    assert cfg["fovy"] == 75


@pytest.mark.parametrize("extra", [{"quaternion": [0, 0, 0, 0]}, {"fovy": 180}, {"position": [0, 1]}, {"oops": 1}, {"position": [0, 0, np.nan]}])
def test_invalid_mount(extra):
    with pytest.raises(ValueError):
        resolve_mount({"name": "cam", "parent_body": "base", **extra})


def test_pinhole():
    np.testing.assert_allclose(pinhole_intrinsics(8, 6, 90), [[3, 0, 3.5], [0, 3, 2.5], [0, 0, 1]])


def test_unproject():
    K = np.array([[2, 0, 1], [0, 2, 1], [0, 0, 1]])
    depth = np.full((3, 3), 2.)
    points = depth_to_pointcloud(depth, K)
    np.testing.assert_allclose(points[0], [-1, -1, 2])
    np.testing.assert_allclose(points[4], [0, 0, 2])
    np.testing.assert_allclose(points[-1], [1, 1, 2])


def test_filter_transform_stride():
    K = np.eye(3)
    depth = np.array([[2, np.nan, 4], [0, -1, 1], [3, np.inf, 100]])
    T = np.eye(4)
    T[:3, 3] = [1, 2, 3]
    points = depth_to_pointcloud(depth, K, T, max_depth=5, stride=2)
    np.testing.assert_allclose(points, [[1, 2, 5], [9, 2, 7], [1, 8, 6]])


@pytest.mark.parametrize("kwargs", [{"stride": 0}, {"max_depth": -1}, {"transform": np.eye(3)}])
def test_invalid_unprojection(kwargs):
    with pytest.raises(ValueError):
        depth_to_pointcloud(np.ones((2, 2)), np.eye(3), **kwargs)


XML = '''<mujoco><worldbody>
<geom type="plane" size="0 0 .1"/>
<body name="base" pos="0 0 2"><freejoint/><geom type="sphere" size=".1"/>
<camera name="down" pos="0 0 -.2" fovy="90"/></body>
</worldbody></mujoco>'''


def test_discovery_pose_and_mount(tmp_path):
    mj = pytest.importorskip("mujoco")
    from legged_runtime.envs.scene import load_model
    path = tmp_path / "model.xml"
    path.write_text(XML)
    model = load_model(path)
    assert discover_cameras(model)[0]["parent_body"] == "base"
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    with MujocoCamera(model, data, "down") as camera:
        assert camera.renderer is None
        np.testing.assert_allclose(camera.get_extrinsics()[:3, 3], [0, 0, 1.8])
        np.testing.assert_allclose(camera.get_extrinsics()[:3, 2], [0, 0, -1])
    mounted = load_model(path, camera_mount={"name": "new", "parent_body": "base"})
    assert mounted.ncam == 2
    assert (mounted.nq, mounted.nv, mounted.nu) == (model.nq, model.nv, model.nu)
    with pytest.raises(ValueError, match="Multiple cameras"):
        MujocoCamera(mounted, mj.MjData(mounted))
    with pytest.raises(ValueError, match="already exists"):
        load_model(path, camera_mount={"name": "down", "parent_body": "base"})


def test_no_cameras():
    mj = pytest.importorskip("mujoco")
    model = mj.MjModel.from_xml_string('<mujoco><worldbody><geom type="plane" size="0 0 .1"/></worldbody></mujoco>')
    assert discover_cameras(model) == []
    with pytest.raises(ValueError, match="no cameras"):
        MujocoCamera(model, mj.MjData(model))


def test_render_metric_depth():
    import os
    if os.environ.get("RUN_MUJOCO_RENDER_TESTS") != "1":
        pytest.skip("Set RUN_MUJOCO_RENDER_TESTS=1 with a working GL backend")
    mj = pytest.importorskip("mujoco")
    model = mj.MjModel.from_xml_string(XML)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    with MujocoCamera(model, data, "down", 64, 48) as camera:
        frame = camera.capture(("rgb", "depth", "segmentation"))
        assert frame["rgb"].shape == (48, 64, 3)
        assert frame["rgb"].dtype == np.uint8
        assert frame["depth"].shape == (48, 64)
        assert frame["segmentation"].shape == (48, 64, 2)
        np.testing.assert_allclose(frame["depth"], 1.8, atol=.002)
        points = depth_to_pointcloud(frame["depth"], camera.get_intrinsics(), frame["T_world_optical"])
        np.testing.assert_allclose(points[:, 2], 0, atol=.002)
        np.testing.assert_allclose(camera.read_depth(), frame["depth"], atol=.002)
