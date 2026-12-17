"""Bounded asynchronous VLM requests, keeping the RGB-D snapshot immutable."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class VLMResult:
    frame_id: int
    timestamp: float
    objects: list[dict]
    status: str
    image: Any
    known: list[dict]
    depth_snapshot: tuple[Any, Any] | None = None


class VLMWorker:
    def __init__(self, detector: Any, interval_s: float = 5.0, max_age_s: float = 5.0):
        self.detector = detector
        self.interval_s = interval_s
        self.max_age_s = max_age_s
        self._requests: queue.Queue = queue.Queue(maxsize=1)
        self._results: queue.Queue = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self._last_submit = 0.0
        self._thread = threading.Thread(target=self._run, name="basira-vlm", daemon=True)
        self._thread.start()

    def submit(self, frame_id: int, timestamp: float, image, known: list[dict],
               *, depth_snapshot: tuple[Any, Any] | None = None) -> bool:
        now = time.monotonic()
        if now - self._last_submit < self.interval_s or not self._requests.empty():
            return False
        item = (frame_id, timestamp, image.copy(), [dict(x) for x in known], depth_snapshot)
        try:
            self._requests.put_nowait(item)
        except queue.Full:
            return False
        self._last_submit = now
        return True

    def poll(self) -> VLMResult | None:
        try:
            result = self._results.get_nowait()
        except queue.Empty:
            return None
        if time.time() - result.timestamp > self.max_age_s:
            return None
        return result

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                frame_id, timestamp, image, known, depth_snapshot = self._requests.get(timeout=.1)
            except queue.Empty:
                continue
            try:
                objects = self.detector.detect_missing_objects(image, known)
                result = VLMResult(frame_id, timestamp, objects, "ok", image, known, depth_snapshot)
            except Exception as exc:  # API/network failures must not stop YOLO.
                result = VLMResult(frame_id, timestamp, [], f"error:{type(exc).__name__}", image, known)
            while not self._stop.is_set():
                try:
                    self._results.put_nowait(result)
                    break
                except queue.Full:
                    try:
                        self._results.get_nowait()
                    except queue.Empty:
                        break
