
import pyrealsense2 as rs
import numpy as np
import cv2
import time
import torch
import os

from pathlib import Path
from ultralytics import YOLO

from src.depth.spatial_localization import get_3d_position
from src.fusion.integration import yolo_object, bbox_depth, remove_duplicates
from src.fusion.vlm_worker import VLMWorker
from src.safety.decision import assess_danger


# ==========================================
# CONFIGURATION
# ==========================================

WIDTH = 640
HEIGHT = 480
FPS = 30

CONFIDENCE = float(os.getenv("YOLO_CONFIDENCE", "0.6"))

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = Path(os.getenv("YOLO_MODEL_PATH", str(
    PROJECT_ROOT / "models" / "yolo" / "yolo11n-seg.pt"
)))

DEVICE = 0 if torch.cuda.is_available() else "cpu"


# ==========================================
# AFFICHAGE DU TEXTE
# ==========================================

def draw_text(image, text, x, y, color):

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1

    height, width = image.shape[:2]

    (text_width, text_height), baseline = (
        cv2.getTextSize(
            text, font, scale, thickness
        )
    )

    x = max(0, min(x, width - text_width - 6))
    y = max(text_height + 4, min(y, height - baseline - 4))

    # Fond noir pour ameliorer la lisibilite
    cv2.rectangle(
        image,
        (x, y - text_height - 4),
        (x + text_width + 6, y + baseline + 2),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        image,
        text,
        (x + 3, y),
        font,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


# ==========================================
# PROGRAMME PRINCIPAL
# ==========================================

def main():

    print("Starting Basira AI...")
    print(f"Device: {DEVICE}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"YOLO model not found: {MODEL_PATH}. Set YOLO_MODEL_PATH or download the weights."
        )

    # Charger YOLO
    model = YOLO(str(MODEL_PATH))

    # Initialiser RealSense
    pipeline = rs.pipeline()
    config = rs.config()

    # Flux RGB
    config.enable_stream(
        rs.stream.color,
        WIDTH,
        HEIGHT,
        rs.format.bgr8,
        FPS
    )

    # Flux Depth
    config.enable_stream(
        rs.stream.depth,
        WIDTH,
        HEIGHT,
        rs.format.z16,
        FPS
    )

    # Demarrer la camera
    profile = pipeline.start(config)

    # Facteur de conversion de profondeur
    depth_sensor = (
        profile.get_device().first_depth_sensor()
    )

    depth_scale = depth_sensor.get_depth_scale()

    # Alignement Depth vers RGB
    align = rs.align(rs.stream.color)

    fps = 0.0
    frame_id = 0
    vlm_worker = None
    last_alert_at = float("-inf")
    vlm_status = "disabled"
    if os.getenv("ENABLE_VLM", "1").lower() not in {"0", "false", "no"}:
        try:
            from src.llm import VLM
            vlm_worker = VLMWorker(VLM(), float(os.getenv("VLM_INTERVAL_SECONDS", "5")))
        except Exception as exc:
            print(f"VLM disabled: {exc}")
            vlm_status = f"error:{type(exc).__name__}"

    print("Camera started successfully.")
    print("Press Q to quit.")

    try:

        while True:

            start_time = time.perf_counter()
            frame_id += 1
            frame_timestamp = time.time()

            # ==================================
            # 1. ACQUISITION RGB-D
            # ==================================

            frames = pipeline.wait_for_frames()

            aligned_frames = align.process(frames)

            color_frame = (
                aligned_frames.get_color_frame()
            )

            depth_frame = (
                aligned_frames.get_depth_frame()
            )

            if not color_frame or not depth_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())
            original_rgb = color_image.copy()

            depth_image = np.asanyarray(
                depth_frame.get_data()
            )

            # Conversion en metres
            depth_meters = (
                depth_image.astype(np.float32)
                * depth_scale
            )

            # ==================================
            # 2. SEGMENTATION YOLO
            # ==================================

            result = model.predict(
                source=color_image,
                conf=CONFIDENCE,
                imgsz=640,
                retina_masks=True,
                device=DEVICE,
                verbose=False
            )[0]

            # Affichage des masques sans labels
            annotated_image = result.plot(
                labels=False,
                boxes=False
            )

            detected_objects = []

            # ==================================
            # 3. FUSION RGB-D
            # ==================================

            if result.masks is not None:

                masks = (
                    result.masks.data.cpu().numpy()
                )

                boxes = result.boxes

                for i, mask in enumerate(masks):

                    # Masque binaire
                    binary_mask = mask > 0.5

                    if binary_mask.shape != depth_meters.shape:
                        continue

                    # Classe de l'objet
                    class_id = int(
                        boxes.cls[i].item()
                    )

                    class_name = model.names[class_id]

                    confidence = float(
                        boxes.conf[i].item()
                    )

                    # Bounding box
                    x1, y1, x2, y2 = (
                        boxes.xyxy[i]
                        .cpu()
                        .numpy()
                        .astype(int)
                    )

                    # Profondeurs de l'objet
                    object_depth = depth_meters[
                        binary_mask
                    ]

                    # Supprimer les valeurs invalides
                    valid_depth = object_depth[
                        np.isfinite(object_depth)
                        & (object_depth > 0)
                    ]

                    # Verification des mesures
                    if valid_depth.size < 30:
                        detected_objects.append(yolo_object(
                            class_name, [x1, y1, x2, y2], confidence,
                        ))

                        cv2.rectangle(
                            annotated_image,
                            (x1, y1),
                            (x2, y2),
                            (0, 0, 255),
                            2
                        )

                        draw_text(
                            annotated_image,
                            f"{class_name} | Invalid depth",
                            x1,
                            y1 + 20,
                            (0, 0, 255)
                        )

                        continue

                    # Profondeur mediane
                    distance = float(
                        np.median(valid_depth)
                    )

                    # Estimation de la partie proche
                    near_distance = float(
                        np.percentile(valid_depth, 10)
                    )

                    # ==================================
                    # 4. LOCALISATION SPATIALE 3D
                    # ==================================

                    coordinates = get_3d_position(
                        depth_frame,
                        binary_mask
                    )

                    if coordinates is None:
                        detected_objects.append(yolo_object(
                            class_name, [x1, y1, x2, y2], confidence,
                            distance_m=distance, near_distance_m=near_distance,
                        ))

                        draw_text(
                            annotated_image,
                            f"{class_name} | Z:{distance:.2f}m",
                            x1,
                            y1 + 20,
                            (0, 165, 255)
                        )

                        continue

                    X = coordinates["x"]
                    Y = coordinates["y"]
                    Z = coordinates["z"]

                    distance_3d = (
                        coordinates["distance_3d_m"]
                    )

                    angle = coordinates["angle_deg"]

                    position = coordinates["position"]

                    pixel = coordinates["pixel"]

                    # ==================================
                    # 5. COULEUR SELON LA PROXIMITE
                    # ==================================

                    if near_distance < 0.5:
                        color = (0, 0, 255)

                    elif near_distance < 1.0:
                        color = (0, 165, 255)

                    else:
                        color = (0, 255, 0)

                    # ==================================
                    # 6. AFFICHAGE
                    # ==================================

                    cv2.rectangle(
                        annotated_image,
                        (x1, y1),
                        (x2, y2),
                        color,
                        2
                    )

                    # Point utilise pour la localisation
                    cv2.circle(
                        annotated_image,
                        pixel,
                        5,
                        (0, 0, 255),
                        -1
                    )

                    label_y = max(
                        20,
                        min(y1 + 20, HEIGHT - 80)
                    )

                    # Classe et confiance
                    draw_text(
                        annotated_image,
                        f"{class_name} {confidence:.2f} | {position}",
                        x1,
                        label_y,
                        color
                    )

                    # Profondeur mediane et proche
                    draw_text(
                        annotated_image,
                        f"Depth:{distance:.2f}m Near:{near_distance:.2f}m",
                        x1,
                        label_y + 20,
                        color
                    )

                    # Coordonnees spatiales
                    draw_text(
                        annotated_image,
                        f"X:{X:.2f} Y:{Y:.2f} Z:{Z:.2f}m",
                        x1,
                        label_y + 40,
                        (0, 255, 255)
                    )

                    # Distance 3D et angle
                    draw_text(
                        annotated_image,
                        f"D:{distance_3d:.2f}m Angle:{angle:.1f}deg",
                        x1,
                        label_y + 60,
                        (0, 255, 255)
                    )

                    # ==================================
                    # 7. DONNEES STRUCTUREES
                    # ==================================

                    detected_objects.append(yolo_object(
                        class_name, [x1, y1, x2, y2], confidence,
                        distance_m=distance, near_distance_m=near_distance,
                        distance_3d_m=distance_3d, position=position.lower(),
                        angle_deg=angle, coordinates_3d={"x": X, "y": Y, "z": Z},
                    ))

            # A VLM box belongs to the RGB and depth captured together.
            vlm_objects = []
            if vlm_worker is not None:
                vlm_worker.submit(
                    frame_id, frame_timestamp, original_rgb, detected_objects,
                    depth_snapshot=(depth_frame, depth_meters),
                )
                result_vlm = vlm_worker.poll()
                if result_vlm is not None and result_vlm.depth_snapshot is not None:
                    vlm_status = result_vlm.status
                    snapshot_frame, snapshot_depth = result_vlm.depth_snapshot
                    for obj in remove_duplicates(result_vlm.objects, result_vlm.known):
                        vlm_objects.append({
                            **obj, **bbox_depth(snapshot_frame, snapshot_depth, obj["bbox"]),
                        })

            decision = assess_danger([*detected_objects, *vlm_objects])
            if decision.message and start_time - last_alert_at >= 2.0:
                print(decision.message)
                last_alert_at = start_time
            draw_text(annotated_image, f"Safety: {decision.level}", 10, 20, (255, 255, 255))

            # ==================================
            # 8. CALCUL DES FPS
            # ==================================

            elapsed = time.perf_counter() - start_time

            current_fps = 1.0 / max(elapsed, 0.000001)

            fps = (
                current_fps if fps == 0
                else 0.9 * fps + 0.1 * current_fps
            )

            draw_text(
                annotated_image,
                f"FPS: {fps:.1f}",
                10,
                HEIGHT - 35,
                (255, 255, 255)
            )

            draw_text(
                annotated_image,
                f"Localized objects: {len(detected_objects)}",
                10,
                HEIGHT - 12,
                (255, 255, 255)
            )

            # ==================================
            # 9. AFFICHAGE FINAL
            # ==================================

            cv2.imshow(
                "Basira AI - Spatial Localization",
                annotated_image
            )

            key = cv2.waitKey(1) & 0xFF

            # Appuyer sur P pour afficher les donnees
            if key == ord("p"):

                import json

                print(
                    json.dumps(
                        detected_objects,
                        indent=4
                    )
                )

            # Appuyer sur Q pour quitter
            if key == ord("q"):
                break

    finally:

        if vlm_worker is not None:
            vlm_worker.close()

        pipeline.stop()
        cv2.destroyAllWindows()

        print("Basira AI stopped.")


if __name__ == "__main__":
    main()
