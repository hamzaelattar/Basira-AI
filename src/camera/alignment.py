
import pyrealsense2 as rs
import numpy as np
import cv2


def main():
    pipeline = rs.pipeline()
    config = rs.config()

    config.enable_stream(
        rs.stream.color, 640, 480, rs.format.bgr8, 30
    )

    config.enable_stream(
        rs.stream.depth, 640, 480, rs.format.z16, 30
    )

    pipeline.start(config)

    # Alignement de la profondeur vers RGB
    align = rs.align(rs.stream.color)

    # Colorisation automatique de la profondeur
    colorizer = rs.colorizer()

    try:
        while True:
            frames = pipeline.wait_for_frames()

            # Aligner les deux flux
            aligned_frames = align.process(frames)

            color_frame = aligned_frames.get_color_frame()
            depth_frame = aligned_frames.get_depth_frame()

            if not color_frame or not depth_frame:
                continue

            # Conversion en matrices NumPy
            color_image = np.asanyarray(
                color_frame.get_data()
            )

            depth_image = np.asanyarray(
                depth_frame.get_data()
            )

            # Améliorer la visualisation Depth
            depth_colormap = np.asanyarray(
                colorizer.colorize(depth_frame).get_data()
            )

            depth_colormap = cv2.cvtColor(
                depth_colormap, cv2.COLOR_RGB2BGR
            )

            # Superposition RGB et Depth
            overlay = cv2.addWeighted(
                color_image, 0.6,
                depth_colormap, 0.4, 0
            )

            # Affichage
            cv2.imshow("RGB", color_image)
            cv2.imshow("Aligned Depth", depth_colormap)
            cv2.imshow("RGB-D Overlay", overlay)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
