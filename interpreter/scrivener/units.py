"""Length normalization. One routine serves DISTANCE, RADIUS, ARC_LENGTH, CHORD_LENGTH, STRIP_WIDTH."""
from __future__ import annotations

import re
from typing import Optional

# feet per unit. Meters use the US survey foot (1200/3937 m).
FEET_PER = {
    "feet": 1.0, "foot": 1.0, "ft": 1.0, "ft.": 1.0, "'": 1.0,
    "inches": 1 / 12, "inch": 1 / 12, "in": 1 / 12, "in.": 1 / 12, '"': 1 / 12,
    "chains": 66.0, "chain": 66.0, "ch": 66.0, "ch.": 66.0,
    "links": 0.66, "link": 0.66, "lk": 0.66, "lks": 0.66,
    "rods": 16.5, "rod": 16.5, "rd": 16.5, "rds": 16.5,
    "poles": 16.5, "pole": 16.5, "perches": 16.5, "perch": 16.5,
    "meters": 3937 / 1200, "meter": 3937 / 1200, "m": 3937 / 1200,
}


def parse_number(text: str) -> Optional[float]:
    t = text.strip().replace(",", "")
    try:
        return float(t)
    except ValueError:
        return None


def unit_factor(text: str) -> Optional[float]:
    return FEET_PER.get(re.sub(r"\s+", " ", text.strip().lower()))


def to_feet(number_text: str, unit_text: str) -> Optional[float]:
    n, f = parse_number(number_text), unit_factor(unit_text)
    return None if n is None or f is None else n * f
