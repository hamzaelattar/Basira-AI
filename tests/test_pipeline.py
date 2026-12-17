import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pyrealsense2 as rs

from src.audio.vad import FRAME_SIZE, SpeechSegment, SpeechSegmenter
from src.camera.realsense import RGBDSnapshot
from src.fusion.rgbd_fusion import RGBDFusion
from src.llm.schemas import parse_scene_plan
from src.llm.vlm import DEFAULT_VISION_MODEL, VLM
from src.pipeline import build_pipeline


class PipelineTest(unittest.TestCase):
    def setUp(self):
        intrinsics = rs.intrinsics()
        intrinsics.width = intrinsics.height = 20
        intrinsics.fx = intrinsics.fy = 30
        intrinsics.ppx = intrinsics.ppy = 10
        self.depth = np.full((20, 20), 4, dtype=np.float32)
        self.mask = np.zeros((20, 20), dtype=bool)
        self.mask[6:14, 6:14] = True
        self.depth[self.mask] = 0.75
        self.snapshot = RGBDSnapshot(np.zeros((20, 20, 3), dtype=np.uint8), self.depth, intrinsics)

        self.capture = Mock(return_value=self.snapshot)
        self.vad = Mock()
        self.vad.listen_once.return_value = SpeechSegment(np.ones(512, dtype=np.float32), "silence")
        self.stt = Mock()
        self.question = "Où sont la porte et l'escalier ?"
        self.stt.transcribe.return_value = {"text": self.question, "language": "fr"}
        self.fusion = Mock()
        self.yolo_objects = [{"label": "door", "bbox": [1, 1, 5, 5], "source": "yolo",
                              "position": "left", "near_distance_m": 2.0}]
        self.fusion.detect_yolo.return_value = self.yolo_objects
        self.fusion.segment_vlm.side_effect = lambda snapshot, objects: [
            RGBDFusion._observe(snapshot, obj, self.mask) for obj in objects
        ]
        self.completions = Mock()
        self.completions.create.return_value = SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content=json.dumps({
                "detections": [{"id": "v1", "label": "stairs", "bbox_2d": [320, 320, 740, 740]}],
                "answer_template": (
                    "La porte est {{position:y1}} {{distance:y1}}. "
                    "L'escalier est {{position:v1}} {{distance:v1}}."
                ),
            }))),
        ])
        client = SimpleNamespace(chat=SimpleNamespace(completions=self.completions))
        with patch("src.llm.vlm.Groq", return_value=client):
            self.vlm = Mock(wraps=VLM("test-key", DEFAULT_VISION_MODEL))
        self.tts = Mock()
        self.graph = build_pipeline(
            capture=self.capture, vad=self.vad, stt=self.stt, fusion=self.fusion,
            vlm=self.vlm, tts=self.tts,
        )

    def test_same_capture_and_one_vlm_call_fill_both_requested_distances(self):
        result = self.graph.invoke({"language": "fr"})
        self.capture.assert_called_once_with()
        self.vad.listen_once.assert_called_once_with(wait_timeout_s=2.0)
        self.fusion.detect_yolo.assert_called_once_with(self.snapshot)
        raw_image, question, language, known = self.vlm.plan_response.call_args.args
        self.assertIs(raw_image, self.snapshot.image)
        self.assertEqual(question, self.question)
        self.assertEqual(language, "fr")
        self.assertEqual(known, [{**self.yolo_objects[0], "id": "y1"}])
        self.completions.create.assert_called_once()
        self.assertIs(self.fusion.segment_vlm.call_args.args[0], self.snapshot)
        self.assertTrue(np.any(result["annotated_image"] != raw_image))
        observations, decision = result["observations"], result["decision"]
        self.assertEqual(len(observations), 2)
        self.assertAlmostEqual(observations[1]["near_distance_m"], 0.75)
        self.assertEqual(decision.level, "danger")
        self.assertTrue(result["response"].startswith("Attention, escalier"))
        self.assertIn("La porte est à gauche à environ 2 mètres.", result["response"])
        self.assertIn("L'escalier est devant vous à environ 75 centimètres.", result["response"])
        self.tts.speak.assert_called_once_with(result["response"])

    def test_missing_speech_skips_vlm(self):
        self.vad.listen_once.return_value = None
        result = self.graph.invoke({"language": "fr"})
        self.stt.transcribe.assert_not_called()
        self.completions.create.assert_not_called()
        self.tts.speak.assert_called_once_with(result["response"])

    def test_browser_request_returns_audio_instead_of_direct_playback(self):
        self.tts.synthesize.return_value = b"RIFF test audio"
        result = self.graph.invoke({"language": "fr", "browser_audio": True})
        self.assertEqual(result["audio_wav"], b"RIFF test audio")
        self.tts.synthesize.assert_called_once_with(result["response"])
        self.tts.speak.assert_not_called()

    def test_local_warning_survives_vlm_failure(self):
        self.yolo_objects[0]["near_distance_m"] = 0.4
        self.completions.create.side_effect = TimeoutError("analysis")
        result = self.graph.invoke({"language": "fr"})
        self.assertEqual(result["decision"].level, "danger")
        self.assertEqual(len(result["errors"]), 1)
        self.assertIn("40 centimètres", result["response"])
        self.completions.create.assert_called_once()
        self.tts.speak.assert_called_once_with(result["response"])

    def test_failed_mask_preserves_known_measurement_and_reports_missing_depth(self):
        self.fusion.segment_vlm.side_effect = RuntimeError("unavailable")
        result = self.graph.invoke({"language": "fr"})
        self.assertEqual(result["decision"].level, "indeterminate")
        self.assertIn("La porte est à gauche à environ 2 mètres.", result["response"])
        self.assertIn("L'escalier est à une position indéterminée à une distance indéterminée.",
                      result["response"])
        self.completions.create.assert_called_once()


class SchemaTest(unittest.TestCase):
    def test_normalized_duplicate_uses_the_same_pixel_space_as_yolo(self):
        result = parse_scene_plan({
            "detections": [
                {"id": "v1", "label": "door", "bbox_2d": [100, 100, 400, 400]},
                {"id": "v2", "label": "stairs", "bbox_2d": [500, 200, 900, 900]},
                {"id": "v3", "label": "invalid", "bbox_2d": [0, 0, 2000, 999]},
            ],
            "answer_template": "La porte est {{distance:v1}}.",
        }, 101, 101, [{"id": "y1", "label": "door", "bbox": [10, 10, 40, 40]}])
        self.assertEqual(result.detections, [
            {"id": "v2", "label": "stairs", "bbox": [50, 20, 90, 90], "source": "vlm"}
        ])
        self.assertEqual(result.answer_template, "La porte est {{distance:y1}}.")


class ListeningTest(unittest.TestCase):
    def test_speech_ends_after_roughly_two_seconds_of_silence(self):
        segmenter = SpeechSegmenter(start_ms=32)
        silence = np.zeros(FRAME_SIZE, dtype=np.float32)
        self.assertEqual(segmenter.feed(np.ones_like(silence), 0.95), (True, None))
        for _ in range(62):
            self.assertEqual(segmenter.feed(silence, 0.02), (False, None))
        _, segment = segmenter.feed(silence, 0.02)
        self.assertEqual(segment.reason, "silence")
