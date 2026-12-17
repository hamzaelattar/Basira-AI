from dataclasses import dataclass
import math
import re


MEASUREMENT_TOKEN = re.compile(r"\{\{\s*(distance|position)\s*:\s*([^{}\s]+)\s*\}\}", re.I)
NEW_OBJECT_ID = re.compile(r"v[1-9]\d?")


@dataclass(frozen=True)
class ScenePlan:
    detections: list[dict]
    answer_template: str


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    intersection = width * height
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0


def parse_scene_plan(result, width, height, known) -> ScenePlan:
    if not isinstance(result, dict) or not isinstance(result.get("detections"), list):
        raise ValueError("Réponse structurée du VLM invalide.")
    template = result.get("answer_template")
    if not isinstance(template, str) or not template.strip():
        raise ValueError("Le VLM n'a pas fourni de réponse à compléter.")

    detections = []
    aliases = {}
    seen_ids = set()
    for obj in result["detections"][:12]:
        if not isinstance(obj, dict):
            continue
        object_id, label, box = obj.get("id"), obj.get("label"), obj.get("bbox_2d")
        if not isinstance(object_id, str) or not NEW_OBJECT_ID.fullmatch(object_id):
            continue
        if object_id in seen_ids or not isinstance(label, str) or not label.strip():
            continue
        if not isinstance(box, list) or len(box) != 4:
            continue
        if not all(type(v) in (int, float) and 0 <= v <= 999 and math.isfinite(v) for v in box):
            continue
        pixels = [round(v / 999 * (size - 1)) for v, size in zip(box, (width, height, width, height))]
        if pixels[0] >= pixels[2] or pixels[1] >= pixels[3]:
            continue

        seen_ids.add(object_id)
        label = label.strip()[:80]
        duplicate = next((known_obj for known_obj in [*known, *detections]
                          if known_obj["label"].casefold() == label.casefold()
                          and iou(pixels, known_obj["bbox"]) > 0.65), None)
        if duplicate:
            aliases[object_id] = duplicate["id"]
        else:
            detections.append({"id": object_id, "label": label, "bbox": pixels, "source": "vlm"})

    def resolve_alias(match):
        field, object_id = match.groups()
        return "{{" + field.lower() + ":" + aliases.get(object_id.lower(), object_id.lower()) + "}}"

    return ScenePlan(detections, MEASUREMENT_TOKEN.sub(resolve_alias, template.strip()))
