import numpy as np

from legged_runtime.perception.grid import GridFrame, TerrainGrid, terrain_sample
from legged_runtime.perception.terrain_visualizer import heightmap_markers


def test_marker_coordinates_and_mask():
    grid = TerrainGrid((0, 1), (0, 0), 1)
    frame = GridFrame(np.array([2, 3, 0.8]), np.pi / 2)
    sample = terrain_sample(grid, frame, [[0.1], [0.2]], [[False], [True]])
    pos, rgba = heightmap_markers(sample, radius=0.02, height_range=(0, 0.4))
    np.testing.assert_allclose(pos, [[2, 4, 0.22]], atol=1e-7)
    np.testing.assert_allclose(rgba, [[0.5, 0.5, 0.2, 1]], atol=1e-7)


def test_empty_markers():
    grid = TerrainGrid((0, 0), (0, 0), 1)
    sample = terrain_sample(grid, GridFrame(np.zeros(3), 0), [[np.nan]], [[False]])
    pos, rgba = heightmap_markers(sample)
    assert pos.shape == (0, 3)
    assert rgba.shape == (0, 4)
