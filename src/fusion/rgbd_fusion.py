"""YOLO, prompted segmentation and aligned depth for a single capture."""

from pathlib import Path

import cv2
import numpy as np

from src.depth.spatial_localization import measure_mask


class RGBDFusion:
    def __init__(self, yolo_path: Path, sam_path: str, confidence: float):
        import torch
        from ultralytics import YOLO

        if not yolo_path.is_file():
            raise FileNotFoundError(f"Poids YOLO introuvables : {yolo_path}")
        self.yolo = YOLO(str(yolo_path))
        self.sam_path = sam_path
        self.sam = None
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.confidence = confidence

    @staticmethod
    def _observe(snapshot, obj, mask):
        if mask is not None and mask.shape != snapshot.depth_meters.shape:
            mask = None
        return {
            **obj,
            "mask": mask,
            **measure_mask(snapshot.depth_meters, snapshot.intrinsics, mask),
        }

    def detect_yolo(self, snapshot):
        result = self.yolo.predict(
            source=snapshot.image, conf=self.confidence, imgsz=640,
            retina_masks=True, device=self.device, verbose=False,
        )[0]
        if result.boxes is None or not len(result.boxes):
            return []
        masks = result.masks.data.cpu().numpy() > 0.5 if result.masks is not None else []
        coordinates = result.boxes.xyxy.cpu().numpy().astype(int).tolist()
        classes = result.boxes.cls.int().tolist()
        confidences = result.boxes.conf.tolist()
        return [
            self._observe(
                snapshot,
                {"label": result.names[class_id], "source": "yolo", "bbox": box, "confidence": score},
                masks[index] if index < len(masks) else None,
            )
            for index, (box, class_id, score) in enumerate(zip(coordinates, classes, confidences))
        ]

    def segment_vlm(self, snapshot, candidates):
        if not candidates:
            return []
        if self.sam is None:
            from ultralytics import SAM

            self.sam = SAM(self.sam_path)

        def predict_masks(boxes):
            result = self.sam.predict(
                source=snapshot.image, bboxes=boxes, conf=0.0,
                device=self.device, verbose=False,
            )[0]
            return result.masks.data.cpu().numpy() > 0.5 if result.masks is not None else []

        masks = predict_masks([obj["bbox"] for obj in candidates])
        if len(masks) != len(candidates):
            # SAM may omit a prompt. Retry individually to preserve box/mask pairing.
            individual_masks = [predict_masks([obj["bbox"]]) for obj in candidates]
            masks = [result[0] if len(result) == 1 else None for result in individual_masks]
        return [self._observe(snapshot, obj, mask) for obj, mask in zip(candidates, masks)]


def annotate_scene(image, observations):
    annotated = image.copy()
    height, width = annotated.shape[:2]
    for index, obj in enumerate(observations, 1):
        color = (60, 205, 60) if obj["source"] == "yolo" else (230, 130, 40)
        mask = obj.get("mask")
        if mask is not None and mask.any():
            pixels = annotated[mask]
            annotated[mask] = np.round(0.65 * pixels + 0.35 * np.array(color)).astype(np.uint8)
        x1, y1, x2, y2 = obj["bbox"]
        x = max(0, min(x1, width - 120))
        y = max(16, min(y1, height - 4))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 1)
        distance = obj.get("near_distance_m", obj.get("distance_m"))
        text = f"#{index} {distance:.2f} m" if distance is not None else f"#{index} ?"
        cv2.putText(annotated, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(annotated, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return annotated


if __name__ == "__main__":
    from src.main import main

    raise SystemExit(main())
