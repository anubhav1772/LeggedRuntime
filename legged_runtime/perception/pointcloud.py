"""Unproject metric optical-axis depth into 3D without additional dependencies."""
import numpy as np


def depth_to_pointcloud(depth, K, transform=None, max_depth=None, stride=1):
    """Return finite Nx3 points in the optical frame, or the supplied target frame.

    K uses integer pixel-center indices. transform maps optical -> target.
    max_depth is exclusive; use it to remove far-plane/background pixels.
    """
    depth = np.asarray(depth, dtype=float)
    K = np.asarray(K, dtype=float)
    if depth.ndim != 2 or K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("Expected HxW depth and valid 3x3 intrinsics")
    if not np.allclose(K[2], [0, 0, 1]) or not np.isclose(K[0, 1], 0) or not np.isclose(K[1, 0], 0):
        raise ValueError("Only zero-skew pinhole intrinsics are supported")
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError("stride must be a positive integer")
    if max_depth is not None and (not np.isfinite(max_depth) or max_depth <= 0):
        raise ValueError("max_depth must be finite and positive")
    v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    z = depth[::stride, ::stride]
    valid = np.isfinite(z) & (z > 0)
    if max_depth is not None:
        valid &= z < max_depth
    z, u, v = z[valid], u[valid], v[valid]
    points = np.column_stack(((u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z))
    if transform is not None:
        T = np.asarray(transform, dtype=float)
        if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1]):
            raise ValueError("Expected finite homogeneous 4x4 transform")
        points = points @ T[:3, :3].T + T[:3, 3]
    return points.astype(np.float32)
