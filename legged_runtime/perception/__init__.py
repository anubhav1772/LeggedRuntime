"""Optional simulation perception; no rendering context is created on import."""
from .camera import MujocoCamera, discover_cameras, read_mount
from .pointcloud import depth_to_pointcloud
from .grid import GridFrame, TerrainGrid, height_observation, read_terrain_config
from .raycaster import MujocoHeightScanner
from .elevation_map import ElevationMapper, compare_height_maps, geometry_pixel_mask
