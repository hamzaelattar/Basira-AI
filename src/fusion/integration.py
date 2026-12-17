"""Pure helpers used to merge YOLO, VLM and aligned RGB-D observations."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from src.depth.spatial_localization import get_3d_position
from src.llm.schemas import iou


def yolo_object(label: str, bbox: list[int], confidence: float, **data: Any) -> dict:
    """Return the common object schema while retaining RGB-D metadata."""
    return {
        "label": label,
        "object": label,
        "source": "yolo",
        "bbox": [int(v) for v in bbox],
        "confidence": float(confidence),
        **data,
    }


def bbox_mask(bbox: list[int], shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    x1, y1, x2, y2 = [int(v) for v in bbox]
    mask = np.zeros((h, w), dtype=bool)
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = True
    return mask


def bbox_depth(depth_frame: Any, depth_meters: np.ndarray, bbox: list[int]) -> dict:
    """Estimate depth for a bbox, then reuse the standard 3-D localization."""
    h, w = depth_meters.shape[:2]
    mask = bbox_mask(bbox, (h, w))
    valid = depth_meters[mask]
    valid = valid[np.isfinite(valid) & (valid > 0)]
    if valid.size == 0:
        return {"distance_m": None, "near_distance_m": None, "coordinates_3d": None,
                "angle_deg": None, "position": None}
    distance = float(np.median(valid))
    near_distance = float(np.percentile(valid, 10))
    coordinates = get_3d_position(depth_frame, mask)
    if coordinates is None:
        return {"distance_m": distance, "near_distance_m": near_distance,
                "coordinates_3d": None, "angle_deg": None, "position": None}
    return {
        "distance_m": distance,
        "near_distance_m": near_distance,
        "coordinates_3d": {k: coordinates[k] for k in ("x", "y", "z")},
        "angle_deg": coordinates["angle_deg"],
        "position": coordinates["position"].lower(),
    }


def remove_duplicates(candidates: list[dict], known: list[dict], threshold: float = .65) -> list[dict]:
    return [candidate for candidate in candidates if not any(
        iou(candidate["bbox"], item["bbox"]) > threshold for item in known
    )]


def draw_object(image: np.ndarray, obj: dict) -> None:
    color = (0, 255, 0) if obj["source"] == "yolo" else (255, 0, 0)
    x1, y1, x2, y2 = obj["bbox"]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    label = obj["label"]
    if obj.get("distance_m") is not None:
        label += f" {obj['distance_m']:.2f}m"
    if obj.get("position"):
        label += f" {obj['position']}"
    cv2.putText(image, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                .5, color, 2, cv2.LINE_AA)
