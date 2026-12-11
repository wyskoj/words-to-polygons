"""Which section line a reference names: "along the North line of said Section 3" -> ("N", 3).

Used to mark calls that run along, or end on, a section line (gunter SectionLine). Conservative: a
reference only counts when the whole phrase is "<side> line (of <section or aliquot part on that side>)".
Anything else (parallel to, centerlines, quarter lines, offsets, roads, lots, "common to Sections 34 and 35")
returns None.
"""
from __future__ import annotations

import re
from typing import Optional

from . import parse
from .aliquot import _DIVISION

_SIDE = {"n": "N", "s": "S", "e": "E", "w": "W"}
_SIDE_LINE = re.compile(
    r"\b(north|south|east|west)(?:erly|ern)?\s*(?:[-\s]\s*)?(?:(?:section|sec\.?)\s+)?line\b", re.I)
# Words that may precede the side without changing what the reference is.
_PREFIX_OK = {"along", "upon", "on", "to", "with", "the", "said", "aforesaid", "a", "point", "and", "in", "at",
              "thence", "section", "sec", "of", "being", "line", "also"}
_FILLER = re.compile(r"[\s,;]*(?:(?:of|the|said|aforesaid|in|being)\b[\s,;]*)*", re.I)
_SECTION = re.compile(r"(?:section|sec\.?)(?:\s*(\d{1,2})\b)?", re.I)
# Words that, as an extra tail, show the reference is more than the section line itself.
_TRAIL_OK = re.compile(r"[\s,;.)]*$")


def _fills_side(division_dir: str, side: str) -> bool:
    """An aliquot division touches the section's `side` boundary when its direction letters include it."""
    d = division_dir.lower()
    words = re.findall(r"north|south|east|west", d)
    letters = {w[0] for w in words} if words else set(re.sub(r"[^nsew]", "", d))
    return side.lower() in letters


def parse_section_line(ref: str) -> Optional[tuple[str, Optional[int], bool]]:
    """(side, section number or None, explicit) when `ref` names a section line, else None. `explicit` is False
    for a bare "said East line" or "the north line", which only counts when context names the section."""
    ref = " ".join(parse.words_to_digits(ref).split())  # "SECTION SEVEN (7)" -> "SECTION 7"
    m = _SIDE_LINE.search(ref)
    if m is None:
        return None
    prefix = ref[: m.start()]
    if re.search(r"\d", prefix) or any(w not in _PREFIX_OK for w in re.findall(r"[a-z]+", prefix.lower())):
        return None  # "parallel to", "33 feet south of", "centerline of ..."
    side = _SIDE[m.group(1).lower()[0]]
    rest = ref[m.end():]
    sec: Optional[int] = None
    pos = 0
    n_div = 0
    named = bool(re.search(r"\bsec(?:tion|\.)?\b", m.group(0), re.I))
    while True:
        pos = _FILLER.match(rest, pos).end()
        if (d := _DIVISION.match(rest, pos)) is not None:
            if not _fills_side(d.group("dir"), side):
                return None  # a quarter line or a line of an aliquot part inside the section
            n_div += 1
            named = True
            pos = d.end()
            continue
        if (s := _SECTION.match(rest, pos)) is not None:
            named = True
            if s.group(1):
                sec = int(s.group(1))
            pos = s.end()
            continue
        break
    if not _TRAIL_OK.match(rest, pos):
        return None  # "common to Sections 34 and 35", "of Lot 3", "of Elm Street"
    if sec is not None and not 1 <= sec <= 36:
        return None
    if n_div and "common" in ref.lower():
        return None
    return side, sec, named
