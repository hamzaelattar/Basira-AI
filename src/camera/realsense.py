from dataclasses import dataclass

import cv2
import numpy as np
import pyrealsense2 as rs


@dataclass(frozen=True)
class RGBDSnapshot:
    image: np.ndarray
    depth_meters: np.ndarray
    intrinsics: rs.intrinsics


def capture_rgbd() -> RGBDSnapshot:
    """Capture one aligned RGB-D pair and release the camera."""
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    profile = pipeline.start(config)
    try:
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        align = rs.align(rs.stream.color)
        # Let the RGB sensor settle its auto-exposure before selecting the pair.
        warmup_frames = 30
        for index in range(warmup_frames + 15):
            frames = pipeline.wait_for_frames(timeout_ms=2500)
            if index < warmup_frames:
                continue
            aligned = align.process(frames)
            color = aligned.get_color_frame()
            depth = aligned.get_depth_frame()
            if color and depth:
                return RGBDSnapshot(
                    image=np.asanyarray(color.get_data()).copy(),
                    depth_meters=np.asanyarray(depth.get_data()).astype(np.float32) * scale,
                    intrinsics=depth.profile.as_video_stream_profile().intrinsics,
                )
        raise RuntimeError("La RealSense n'a pas fourni d'image avec une profondeur alignée.")
    finally:
        pipeline.stop()


def main():
    # Initialisation de la caméra
    pipeline = rs.pipeline()
    config = rs.config()

    # Configuration du flux RGB
    config.enable_stream(
        rs.stream.color, 640, 480, rs.format.bgr8, 30
    )

    # Configuration du flux Depth
    config.enable_stream(
        rs.stream.depth, 640, 480, rs.format.z16, 30
    )

    # Démarrage de la caméra
    pipeline.start(config)

    try:
        while True:
            # Acquisition des frames
            frames = pipeline.wait_for_frames()

            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()

            if not color_frame or not depth_frame:
                continue

            # Conversion en tableaux NumPy
            color_image = np.asanyarray(color_frame.get_data())
            depth_image = np.asanyarray(depth_frame.get_data())

            # Colorisation de la profondeur
            depth_colormap = cv2.applyColorMap(
                cv2.convertScaleAbs(depth_image, alpha=0.03),
                cv2.COLORMAP_JET
            )

            # Affichage des deux flux
            cv2.imshow("Basira AI - RGB", color_image)
            cv2.imshow("Basira AI - Depth", depth_colormap)

            # Quitter avec la touche Q
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
