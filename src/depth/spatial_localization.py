
import pyrealsense2 as rs
import numpy as np


def get_3d_position(depth_frame, binary_mask):

    depth_image = np.asanyarray(
        depth_frame.get_data()
    )

    # Verification des dimensions
    if binary_mask.shape != depth_image.shape:
        return None

    # Selection des pixels valides
    valid_mask = binary_mask & (depth_image > 0)

    ys, xs = np.where(valid_mask)

    if len(xs) < 30:
        return None

    # Profondeurs des pixels de l'objet
    depths = depth_image[ys, xs].astype(np.float32)

    # Calcul de la profondeur mediane
    median_depth = np.median(depths)

    # Tolerance de 5 %
    tolerance = max(1, median_depth * 0.05)

    selected = (
        np.abs(depths - median_depth) <= tolerance
    )

    xs = xs[selected]
    ys = ys[selected]

    if len(xs) == 0:
        return None

    # Centre des pixels selectionnes
    center_x = np.median(xs)
    center_y = np.median(ys)

    # Trouver le pixel valide le plus proche du centre
    index = np.argmin(
        (xs - center_x) ** 2 +
        (ys - center_y) ** 2
    )

    x = int(xs[index])
    y = int(ys[index])

    # Recuperation de la profondeur en metres
    depth = depth_frame.get_distance(x, y)

    if depth <= 0:
        return None

    # Parametres intrinseques de la camera
    intrinsics = (
        depth_frame.profile
        .as_video_stream_profile()
        .intrinsics
    )

    # Conversion du pixel 2D vers un point 3D
    X, Y, Z = rs.rs2_deproject_pixel_to_point(
        intrinsics,
        [x, y],
        depth
    )

    # Distance euclidienne
    distance_3d = np.sqrt(
        X ** 2 + Y ** 2 + Z ** 2
    )

    # Angle horizontal
    angle = np.degrees(
        np.arctan2(X, Z)
    )

    # Position selon l'angle horizontal
    if angle < -10:
        position = "Left"
    elif angle > 10:
        position = "Right"
    else:
        position = "Center"

    return {
        "x": float(X),
        "y": float(Y),
        "z": float(Z),
        "distance_3d_m": float(distance_3d),
        "angle_deg": float(angle),
        "position": position,
        "pixel": (x, y)
    }
