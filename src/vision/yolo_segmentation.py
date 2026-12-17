
import pyrealsense2 as rs
import numpy as np
import cv2

from ultralytics import YOLO


def main():

    # Charger le modèle YOLO
    model = YOLO("models/yolo/yolo11n-seg.pt")

    # Initialiser la caméra RealSense
    pipeline = rs.pipeline()
    config = rs.config()

    config.enable_stream(
        rs.stream.color,
        640, 480,
        rs.format.bgr8,
        30
    )

    pipeline.start(config)

    try:
        while True:

            # Acquisition RGB
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()

            if not color_frame:
                continue

            color_image = np.asanyarray(
                color_frame.get_data()
            )

            # Segmentation YOLO
            results = model.predict(
                source=color_image,
                conf=0.5,
                imgsz=640,
                verbose=False
            )

            # Affichage des masques et classes
            annotated_image = results[0].plot()

            cv2.imshow(
                "Basira AI - YOLO Segmentation",
                annotated_image
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
