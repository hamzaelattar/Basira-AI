"""Fill the spoken response with measurements from this capture."""

from math import isfinite

from .schemas import MEASUREMENT_TOKEN


POSITIONS = {
    "fr": {"left": "à gauche", "center": "devant vous", "right": "à droite"},
    "en": {"left": "on your left", "center": "in front of you", "right": "on your right"},
    "ar": {"left": "على يسارك", "center": "أمامك", "right": "على يمينك"},
}
UNKNOWN = {
    "fr": ("à une distance indéterminée", "à une position indéterminée"),
    "en": ("at an unknown distance", "at an unknown position"),
    "ar": ("على مسافة غير محددة", "في موضع غير محدد"),
}


def distance_phrase(observation, language):
    for key in ("near_distance_m", "distance_m"):
        value = observation.get(key)
        if type(value) in (float, int) and isfinite(value) and value > 0:
            centimeters = max(1, round(value * 100))
            meters = f"{centimeters / 100:.2f}".rstrip("0").rstrip(".")
            if language == "en":
                return (f"about {centimeters} centimeter{'s' if centimeters != 1 else ''} away"
                        if centimeters < 100 else f"about {meters} meter{'s' if meters != '1' else ''} away")
            if language == "ar":
                return (f"على بُعد نحو {centimeters} سنتيمتر" if centimeters < 100
                        else f"على بُعد نحو {meters} متر")
            if centimeters < 100:
                return f"à environ {centimeters} centimètre{'s' if centimeters != 1 else ''}"
            return f"à environ {meters.replace('.', ',')} mètre{'s' if centimeters >= 200 else ''}"
    return UNKNOWN[language][0]


def fill_measurements(template, observations, language):
    locale = language.split("-")[0].lower()
    if locale not in POSITIONS:
        locale = "fr"
    by_id = {obj["id"]: obj for obj in observations}

    def substitute(match):
        field, object_id = match.groups()
        observation = by_id.get(object_id.lower(), {})
        if field.lower() == "position":
            return POSITIONS[locale].get(observation.get("position"), UNKNOWN[locale][1])
        return distance_phrase(observation, locale)

    return MEASUREMENT_TOKEN.sub(substitute, template)
