import os
from types import SimpleNamespace

import numpy as np
import pytest

from legged_runtime.perception import (ElevationMapper, GridFrame, MujocoHeightScanner, TerrainGrid,
                                       compare_height_maps, geometry_pixel_mask, height_observation)
from legged_runtime.perception.grid import terrain_sample
from legged_runtime.perception.raycaster import environment_geom_mask


def test_grid_shape_and_order():
    grid = TerrainGrid()
    assert grid.shape == (17, 11)
    xy = grid.xy.reshape(-1, 2)
    np.testing.assert_allclose(xy[[0, 10, 11, -1]], [[-.8, -.5], [-.8, .5], [-.7, -.5], [.8, .5]])


@pytest.mark.parametrize("kwargs", [{"resolution": 0}, {"x_range": (0, .15)}, {"y_range": (1, 0)}, {"resolution": float('nan')}, {"x_range": (0, 20000)}])
def test_invalid_grid(kwargs):
    with pytest.raises(ValueError):
        TerrainGrid(**kwargs)


def test_yaw_frame():
    frame = GridFrame([2, 3, .8], np.pi / 2)
    xy = np.array([[1, 0], [0, 1]])
    w = frame.xy_to_world(xy)
    np.testing.assert_allclose(w, [[2, 4], [1, 3]])
    np.testing.assert_allclose(frame.xy_to_local(w), xy, atol=1e-12)


def test_map_and_missing():
    grid = TerrainGrid((0, 1), (0, 1), 1)
    frame = GridFrame([2, 3, .8], np.pi / 2)
    xy = frame.xy_to_world([[0, 0], [.1, .1], [1, 0], [2, 0]])
    pts = np.column_stack([xy, [.1, .2, .3, 10]])
    sample = ElevationMapper(grid).from_points(pts, frame)
    np.testing.assert_allclose(sample['height_world'], [[.2, np.nan], [.3, np.nan]], equal_nan=True)
    np.testing.assert_array_equal(sample['point_count'], [[2, 0], [1, 0]])
    with pytest.raises(ValueError, match="Missing"):
        height_observation(sample)
    np.testing.assert_allclose(height_observation(sample, offset=.5, scale=2, missing_value=-9), [.2, -9, 0, -9], atol=1e-6)


def test_mean_and_minimum_points():
    grid = TerrainGrid((0, 1), (0, 1), 1)
    frame = GridFrame([0, 0, 1], 0)
    sample = ElevationMapper(grid, reduction="mean", min_points=2).from_points([[0, 0, .2], [.1, 0, .4], [1, 0, .5]], frame)
    np.testing.assert_allclose(sample['height_world'], [[.3, np.nan], [np.nan, np.nan]])


def test_empty_map_and_edges():
    grid = TerrainGrid((0, 1), (0, 1), 1)
    mapper = ElevationMapper(grid)
    frame = GridFrame([0, 0, 0], 0)
    sample = mapper.from_points(np.empty((0, 3)), frame)
    assert not sample['valid'].any()
    sample = mapper.from_points([[-.5, 0, 1], [.5, 0, 2], [1.5, 0, 9], [0, 0, np.nan]], frame)
    np.testing.assert_allclose(sample['height_world'], [[1, np.nan], [2, np.nan]])


def test_depth_to_map():
    grid = TerrainGrid((0, 1), (0, 0), 1)
    frame = GridFrame([0, 0, 2], 0)
    T = np.eye(4)
    T[:3, :3] = np.diag([1, -1, -1])
    T[2, 3] = 2
    data = {"depth": np.array([[1., 1.]]), "T_world_optical": T, "time": .2}
    sample = ElevationMapper(grid).from_depth(data, np.eye(3), frame, pixel_mask=[[True, False]])
    np.testing.assert_allclose(sample['height_world'], [[1], [np.nan]])
    assert sample['time'] == .2


def test_comparison():
    grid = TerrainGrid((0, 1), (0, 0), 1)
    f = GridFrame([0, 0, .8], 0)
    ref = terrain_sample(grid, f, [[0], [.2]], [[True], [True]])
    obs = terrain_sample(grid, f, [[.1], [0]], [[True], [False]])
    stats = compare_height_maps(ref, obs)
    assert stats['coverage'] == .5 and stats['overlap_cells'] == 1
    assert stats['rmse_m'] == pytest.approx(.1)
    obs['grid_yaw'] = 1
    with pytest.raises(ValueError):
        compare_height_maps(ref, obs)


def test_geom_groups():
    model = SimpleNamespace(nbody=4, body_parentid=np.array([0, 0, 1, 0]), geom_bodyid=np.array([0, 1, 2, 3]), geom_group=np.array([0, 2, 3, 0]))
    mask, selected = environment_geom_mask(model, 1, [0])
    np.testing.assert_array_equal(mask, [1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(selected, [True, False, False, True])
    with pytest.raises(ValueError, match="robot geoms"):
        environment_geom_mask(model, 1, [0, 3])


def fixture_model():
    mj = pytest.importorskip("mujoco")
    model = mj.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom name="floor" type="plane" size="5 5 .1"/>
      <geom name="step" type="box" pos="1 0 .1" size=".3 .3 .1"/>
      <camera name="top" pos="0 0 2" fovy="90"/>
      <body name="robot" pos="0 0 .8"><freejoint/><geom type="sphere" size=".1" group="2" mass="1"/>
       <body name="child" pos=".2 0 0"><geom type="sphere" size=".1" group="3" mass="1"/></body>
      </body></worldbody></mujoco>''')
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return mj, model, data


def test_real_rays():
    mj, model, data = fixture_model()
    grid = TerrainGrid((0, 1), (0, 0), .5)
    scanner = MujocoHeightScanner(model, data, "robot", grid)
    scan = scanner.read()
    np.testing.assert_allclose(scan['height_world'][:, 0], [0, 0, .2], atol=1e-6)
    np.testing.assert_allclose(height_observation(scan, offset=.5), [.3, .3, .1], atol=1e-6)
    data.qpos[3:7] = [np.sqrt(.5), 0, 0, np.sqrt(.5)]
    mj.mj_forward(model, data)
    np.testing.assert_allclose(scanner.read()['height_world'], 0, atol=1e-6)
    with pytest.raises(ValueError):
        MujocoHeightScanner(model, data, "robot", grid, geom_groups=[0, 2])


def test_real_segmentation_mask():
    mj, model, data = fixture_model()
    seg = np.array([[[0, int(mj.mjtObj.mjOBJ_GEOM)], [2, int(mj.mjtObj.mjOBJ_GEOM)], [-1, -1], [0, int(mj.mjtObj.mjOBJ_BODY)]]])
    keep = model.geom_group == 0
    np.testing.assert_array_equal(geometry_pixel_mask(seg, keep), [[True, False, False, False]])


@pytest.mark.skipif(os.getenv('RUN_MUJOCO_RENDER_TESTS') != '1', reason='Requires working GL backend')
def test_real_camera_map():
    from legged_runtime.perception import MujocoCamera
    mj, model, data = fixture_model()
    scanner = MujocoHeightScanner(model, data, "robot", TerrainGrid((-.5, .5), (-.5, .5), .25))
    scan = scanner.read()
    with MujocoCamera(model, data, "top", 128, 128) as cam:
        capture = cam.capture(("depth", "segmentation"))
        mask = geometry_pixel_mask(capture['segmentation'], scanner.geom_mask)
        mapped = ElevationMapper(scanner.grid).from_depth(capture, cam.get_intrinsics(), scanner.frame(), max_depth=3, pixel_mask=mask)
    stats = compare_height_maps(scan, mapped)
    assert stats['overlap_cells'] > 0
    assert stats['rmse_m'] < 1e-4
