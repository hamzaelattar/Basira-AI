import time

import numpy as np

from src.fusion.integration import bbox_mask, remove_duplicates, yolo_object
from src.fusion.vlm_worker import VLMWorker
from src.llm.schemas import structure


def test_yolo_adapter_keeps_common_fields():
    obj = yolo_object("chair", [1, 2, 30, 40], .9)
    assert obj["label"] == obj["object"] == "chair"
    assert obj["source"] == "yolo" and obj["confidence"] == .9


def test_vlm_schema_normalizes_boxes_and_rejects_duplicates():
    known = [yolo_object("door", [10, 10, 100, 100], .8)]
    result = structure({"detections": [
        {"label": "door", "bbox_2d": [10, 10, 100, 100]},
        {"label": "stairs", "bbox_2d": [500, 200, 900, 900]},
    ]}, 640, 480, known)
    assert len(remove_duplicates(result, known)) == 1
    assert result[0]["bbox"][2] <= 640


def test_bbox_mask_is_clipped():
    mask = bbox_mask([-5, -5, 10, 10], (20, 20))
    assert mask.sum() == 100


class FailingDetector:
    def detect_missing_objects(self, frame, known):
        raise TimeoutError("simulated Groq timeout")


def test_vlm_errors_do_not_escape_worker():
    worker = VLMWorker(FailingDetector(), interval_s=0)
    try:
        assert worker.submit(1, time.time(), np.zeros((4, 4, 3), dtype=np.uint8), [])
        deadline = time.time() + 2
        result = None
        while result is None and time.time() < deadline:
            result = worker.poll()
            time.sleep(.01)
        assert result is not None
        assert result.status.startswith("error:")
    finally:
        worker.close()
