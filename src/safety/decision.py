"""Assess navigation hazards from measured RGB-D observations."""

from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Literal, Mapping


@dataclass(frozen=True)
class DangerDecision:
    level: Literal["danger", "no_danger_detected", "indeterminate"]
    reason: str
    distance_m: float | None = None
    position: str | None = None
    label: str | None = None
    source: str | None = None
    message: str | None = None


# Initial prototype thresholds in metres, to validate with the camera.
FRONT_LIMIT_M = 1.0
SIDE_LIMIT_M = 0.5
STAIRS_LIMIT_M = 1.5
STAIRS_LABELS = {"stairs", "staircase", "stairway", "escalier", "escaliers"}
POSITION_TEXT = {"center": "devant vous", "left": "à gauche", "right": "à droite"}


def assess_danger(observations: Iterable[Mapping]) -> DangerDecision:
    closest_danger = None
    incomplete = False
    for observation in observations:
        position = observation.get("position")
        distance = observation.get("near_distance_m")
        if distance is None:
            distance = observation.get("distance_m")
        if position not in POSITION_TEXT or not isinstance(distance, (int, float)):
            incomplete = True
            continue
        if not isfinite(distance) or distance <= 0:
            incomplete = True
            continue

        label = str(observation.get("label") or "").strip().lower()
        stairs = label in STAIRS_LABELS
        limit = SIDE_LIMIT_M
        if position == "center":
            limit = STAIRS_LIMIT_M if stairs else FRONT_LIMIT_M
        if distance > limit:
            continue
        if closest_danger is not None and closest_danger.distance_m <= distance:
            continue

        hazard = "escalier" if stairs else "obstacle"
        direction = POSITION_TEXT[position]
        closest_danger = DangerDecision(
            level="danger",
            reason="stairs_within_limit" if stairs else "obstacle_within_limit",
            distance_m=distance,
            position=position,
            label=label or None,
            source=observation.get("source"),
            message=f"Attention, {hazard} {direction}, à {round(distance * 100)} centimètres.",
        )

    if closest_danger is not None:
        return closest_danger
    if incomplete:
        return DangerDecision("indeterminate", "missing_distance_or_position")
    return DangerDecision("no_danger_detected", "no_observation_within_limit")
