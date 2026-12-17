
import pyrealsense2 as rs
import numpy as np
import cv2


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
