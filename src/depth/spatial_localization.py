import numpy as np
import pyrealsense2 as rs


def measure_mask(depth_meters, intrinsics, mask):
    """Measure one object using the aligned depth pixels inside its mask."""
    if mask is None or mask.shape != depth_meters.shape:
        return {}
    ys, xs = np.nonzero(mask & np.isfinite(depth_meters) & (depth_meters > 0))
    if len(xs) < 30:
        return {}

    depths = depth_meters[ys, xs]
    median = float(np.median(depths))
    selected = np.abs(depths - median) <= max(0.001, median * 0.05)
    xs, ys = xs[selected], ys[selected]
    if not len(xs):
        return {"distance_m": median, "near_distance_m": float(np.percentile(depths, 10))}

    index = np.argmin((xs - np.median(xs)) ** 2 + (ys - np.median(ys)) ** 2)
    x, y = int(xs[index]), int(ys[index])
    point = rs.rs2_deproject_pixel_to_point(intrinsics, [x, y], float(depth_meters[y, x]))
    angle = float(np.degrees(np.arctan2(point[0], point[2])))
    position = "left" if angle < -10 else "right" if angle > 10 else "center"
    return {
        "distance_m": median,
        "near_distance_m": float(np.percentile(depths, 10)),
        "distance_3d_m": float(np.linalg.norm(point)),
        "position": position,
        "angle_deg": angle,
        "coordinates_3d": dict(zip(("x", "y", "z"), point)),
    }
