import base64
import json

import cv2
from groq import Groq

from .prompts import SCENE_PROMPT
from .schemas import ScenePlan, parse_scene_plan


DEFAULT_VISION_MODEL = "qwen/qwen3.8-27b"


class VLM:
    def __init__(self, api_key: str, model: str):
        self.client = Groq(api_key=api_key, timeout=15, max_retries=0)
        self.model = model

    def plan_response(self, frame, question, language, known) -> ScenePlan:
        ok, buffer = cv2.imencode(".jpg", frame)
        if not ok:
            raise ValueError("Impossible d'encoder l'image pour le VLM.")
        image = base64.b64encode(buffer.tobytes()).decode("ascii")
        height, width = frame.shape[:2]
        context = {
            "question": question, "language": language, "width": width, "height": height,
            "yolo_detections": [{field: obj[field] for field in ("id", "label", "bbox")} for obj in known],
        }
        data = json.dumps(context, ensure_ascii=False, allow_nan=False)
        messages = [{"role": "user", "content": [
            {"type": "text", "text": f"{SCENE_PROMPT}\n\nInput data (JSON)\n{data}"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}},
        ]}]
        options = {}
        if self.model == DEFAULT_VISION_MODEL:
            options.update(reasoning_effort="none", reasoning_format="hidden")
        response = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=0.6,
            max_completion_tokens=1200, response_format={"type": "json_object"}, **options,
        )
        content = response.choices[0].message.content
        if not content or not content.strip():
            raise ValueError("Le VLM a renvoyé une réponse vide.")
        return parse_scene_plan(json.loads(content), width, height, known)
