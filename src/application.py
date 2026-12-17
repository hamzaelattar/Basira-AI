"""Shared hardware and model lifecycle for the terminal and web interfaces."""

import os
from pathlib import Path
from threading import Lock

from dotenv import load_dotenv

from src.audio.speech_player import PiperTTS
from src.audio.speech_to_text import SpeechToText
from src.audio.vad import RealTimeVAD
from src.camera.realsense import capture_rgbd
from src.fusion.rgbd_fusion import RGBDFusion
from src.llm.vlm import DEFAULT_VISION_MODEL, VLM
from src.pipeline import build_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class BasiraApplication:
    def __init__(self, graph, language):
        self.graph = graph
        self.language = language
        self._request_lock = Lock()

    def ask(self, *, browser_audio=False):
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError("Une demande est déjà en cours. Attends sa fin pour réessayer.")
        try:
            return self.graph.invoke({"language": self.language, "browser_audio": browser_audio})
        finally:
            self._request_lock.release()


def load_application() -> BasiraApplication:
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model = os.getenv("GROQ_MODEL", "").strip() or DEFAULT_VISION_MODEL
    if not api_key:
        raise ValueError("Renseigne GROQ_API_KEY dans .env.")

    confidence = float(os.getenv("YOLO_CONFIDENCE", "0.6"))
    if not 0 < confidence <= 1:
        raise ValueError("YOLO_CONFIDENCE doit être compris entre 0 (exclu) et 1.")

    stt = SpeechToText(model_size=os.getenv("WHISPER_MODEL", "medium"))
    stt.load_model()
    graph = build_pipeline(
        capture=capture_rgbd,
        vad=RealTimeVAD(),
        stt=stt,
        fusion=RGBDFusion(
            PROJECT_ROOT / os.getenv("YOLO_MODEL_PATH", "models/yolo/yolo11n-seg.pt"),
            str(PROJECT_ROOT / os.getenv("SAM_MODEL_PATH", "models/sam/sam2.1_t.pt")),
            confidence,
        ),
        vlm=VLM(api_key, model),
        tts=PiperTTS(PROJECT_ROOT / os.getenv("PIPER_MODEL_PATH", "models/piper/fr_FR-siwis-medium.onnx")),
    )
    return BasiraApplication(graph, os.getenv("BASIRA_LANGUAGE", "fr"))
