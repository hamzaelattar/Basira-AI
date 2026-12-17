"""One LangGraph run per user request."""

from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict

import numpy as np
from langgraph.graph import END, START, StateGraph

from src.audio.vad import SpeechSegment
from src.camera.realsense import RGBDSnapshot
from src.fusion.rgbd_fusion import annotate_scene
from src.llm.response import fill_measurements
from src.safety.decision import DangerDecision, assess_danger


class RequestState(TypedDict, total=False):
    language: str
    browser_audio: bool
    snapshot: RGBDSnapshot
    speech: SpeechSegment | None
    question: str
    observations: list[dict]
    planned_objects: list[dict]
    answer_template: str
    annotated_image: np.ndarray
    decision: DangerDecision
    response: str
    audio_wav: bytes
    errors: list[str]


def build_pipeline(*, capture, vad, stt, fusion, vlm, tts):
    def acquire(_state: RequestState):
        with ThreadPoolExecutor(max_workers=1) as pool:
            photo = pool.submit(capture)
            speech = vad.listen_once(wait_timeout_s=2.0)
            return {"snapshot": photo.result(), "speech": speech, "errors": []}

    def transcribe(state: RequestState):
        speech = state["speech"]
        if speech is None:
            return {"question": "", "response": "Je n'ai pas entendu de question. Réessaie."}
        if speech.reason == "max_duration":
            return {"question": "", "response": "Peux-tu répéter une question plus courte ?"}
        language = state["language"]
        result = stt.transcribe(speech.samples, language=None if language == "auto" else language)
        text = result["text"].strip()
        if not text:
            return {"question": "", "response": "Je n'ai pas compris la question. Réessaie."}
        return {"question": text, "language": result.get("language") or language}

    def detect_yolo(state: RequestState):
        objects = fusion.detect_yolo(state["snapshot"])
        return {"observations": [{**obj, "id": f"y{index}"} for index, obj in enumerate(objects, 1)]}

    def plan_response(state: RequestState):
        try:
            plan = vlm.plan_response(
                state["snapshot"].image, state["question"], state["language"], state["observations"],
            )
        except Exception as exc:
            return {
                "planned_objects": [],
                "answer_template": "Je n'ai pas pu générer la description demandée.",
                "errors": [f"Analyse VLM : {exc}"],
            }
        return {"planned_objects": plan.detections, "answer_template": plan.answer_template}

    def measure_missing_objects(state: RequestState):
        candidates = state["planned_objects"]
        if not candidates:
            return {}
        known = state["observations"]
        try:
            measured = fusion.segment_vlm(state["snapshot"], candidates)
        except Exception as exc:
            return {"observations": [*known, *candidates], "errors": [*state["errors"], f"Segmentation SAM : {exc}"]}
        return {"observations": [*known, *measured]}

    def compose_response(state: RequestState):
        observations = state["observations"]
        image = annotate_scene(state["snapshot"].image, observations)
        decision = assess_danger(observations)
        if state["errors"] and decision.level == "no_danger_detected":
            decision = DangerDecision("indeterminate", "incomplete_scene_analysis")
        answer = fill_measurements(state["answer_template"], observations, state["language"])
        response = " ".join(part for part in (decision.message, answer) if part)
        return {"annotated_image": image, "decision": decision, "response": response}

    def speak(state: RequestState):
        try:
            if state.get("browser_audio"):
                return {"audio_wav": tts.synthesize(state["response"])}
            tts.speak(state["response"])
        except Exception as exc:
            return {"errors": [*state["errors"], f"Synthèse vocale : {exc}"]}
        return {}

    graph = StateGraph(RequestState)
    graph.add_node("acquire", acquire)
    graph.add_node("transcribe", transcribe)
    graph.add_node("yolo", detect_yolo)
    graph.add_node("plan_response", plan_response)
    graph.add_node("measure_objects", measure_missing_objects)
    graph.add_node("compose_response", compose_response)
    graph.add_node("speak", speak)
    graph.add_edge(START, "acquire")
    graph.add_edge("acquire", "transcribe")
    graph.add_conditional_edges("transcribe", lambda state: "yolo" if state["question"] else "speak",
                                ["yolo", "speak"])
    graph.add_edge("yolo", "plan_response")
    graph.add_edge("plan_response", "measure_objects")
    graph.add_edge("measure_objects", "compose_response")
    graph.add_edge("compose_response", "speak")
    graph.add_edge("speak", END)
    return graph.compile()
