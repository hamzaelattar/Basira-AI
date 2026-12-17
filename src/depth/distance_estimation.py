
import pyrealsense2 as rs
import numpy as np
import cv2


mouse_x, mouse_y = 320, 240


def mouse_callback(event, x, y, flags, param):
    global mouse_x, mouse_y

    if event == cv2.EVENT_MOUSEMOVE:
        mouse_x = x
        mouse_y = y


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

    align = rs.align(rs.stream.color)

    try:
        cv2.namedWindow("Basira AI - Distance")
        cv2.setMouseCallback(
            "Basira AI - Distance", mouse_callback
        )

        while True:
            frames = pipeline.wait_for_frames()
            frames = align.process(frames)

            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()

            if not color_frame or not depth_frame:
                continue

            color_image = np.asanyarray(
                color_frame.get_data()
            ).copy()

            x, y = mouse_x, mouse_y

            if 0 <= x < 640 and 0 <= y < 480:

                # Profondeur en mètres
                distance = depth_frame.get_distance(x, y)

                if distance > 0:
                    text = f"Distance: {distance:.2f} m"
                    color = (0, 255, 0)
                else:
                    text = "Invalid depth"
                    color = (0, 0, 255)

                cv2.drawMarker(
                    color_image,
                    (x, y),
                    color,
                    cv2.MARKER_CROSS,
                    20,
                    2
                )

                cv2.putText(
                    color_image,
                    text,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2
                )

            cv2.imshow(
                "Basira AI - Distance", color_image
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
