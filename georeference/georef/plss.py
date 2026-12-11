"""PLSS section geometry from the BLM National PLSS CadNSDI service.

A section is found in two steps. The township layer turns township, range and optional state and
meridian into a PLSSID. The section layer then returns the section polygon for that PLSSID. A bare
township and range is not unique (T3N R6E exists under about 30 principal meridians), so more than
one candidate raises Ambiguous instead of guessing.

Geometry is requested in NAD83 geographic (EPSG:4269) and projected locally to the State Plane zone.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import pyproj

from ._http import get_json
from .zones import SpcsZone, zone_for_point

SERVICE = "https://gis.blm.gov/arcgis/rest/services/Cadastral/BLM_Natl_PLSS_CadNSDI/MapServer"
TOWNSHIP_LAYER, SECTION_LAYER, INTERSECTED_LAYER = 1, 2, 3
NAD83_GEOGRAPHIC = 4269
SQM_PER_ACRE = 4046.8564224

_TWP_RNG = re.compile(r"^(\d{1,3})([NS])$"), re.compile(r"^(\d{1,3})([EW])$")


class PlssError(LookupError):
    pass


class NotFound(PlssError):
    pass


class Ambiguous(PlssError):
    def __init__(self, message: str, candidates: list["Township"]):
        super().__init__(message)
        self.candidates = candidates


@dataclass(frozen=True)
class Township:
    plssid: str
    state: str
    meridian_code: str
    meridian: str

    def __str__(self) -> str:
        return f"{self.state} {self.meridian or self.meridian_code} ({self.plssid})"


Ring = list[tuple[float, float]]


def _signed_area(ring: Ring) -> float:
    return 0.5 * sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]))


def _net_area(rings: list[Ring]) -> float:
    """Esri rings: exteriors run clockwise and holes counter-clockwise, so the signed sum is the net area."""
    return abs(sum(_signed_area(r) for r in rings))


@dataclass
class PlacedSection:
    """A section polygon in a State Plane zone, in metres."""
    zone: SpcsZone
    rings: list[Ring]
    plssid: str
    section: int

    @property
    def area_acres(self) -> float:
        return _net_area(self.rings) / SQM_PER_ACRE

    @property
    def crs(self) -> pyproj.CRS:
        return self.zone.crs


@dataclass
class PlssSection:
    township: Township
    section: int
    rings: list[Ring]  # lon/lat, NAD83
    flags: list[str] = field(default_factory=list)

    @property
    def centroid(self) -> tuple[float, float]:
        """Centre of the bounding box (lon, lat); only used to choose the State Plane zone."""
        xs = [x for r in self.rings for x, _ in r]
        ys = [y for r in self.rings for _, y in r]
        return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2

    def project(self, zone: Optional[SpcsZone] = None) -> PlacedSection:
        zone = zone or zone_for_point(*self.centroid)
        tf = pyproj.Transformer.from_crs(NAD83_GEOGRAPHIC, zone.epsg, always_xy=True)
        rings = [[tf.transform(x, y) for x, y in r] for r in self.rings]
        return PlacedSection(zone, rings, self.township.plssid, self.section)


def _split(value: str, pattern: re.Pattern, what: str) -> tuple[int, str]:
    m = pattern.match(value.strip().upper())
    if not m:
        raise ValueError(f"bad {what}: {value!r}")
    return int(m.group(1)), m.group(2)


def _meridian_key(text: str) -> str:
    t = re.sub(r"\b(the|principal|meridian|p\.?\s*m\.?)\b", " ", text.lower())
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


# BLM principal meridian codes (PRINMERCD) for the ways descriptions write them
_MER_ABBR = {"bm": "08", "wm": "33", "pmm": "20", "slm": "26", "slbm": "26", "slbandm": "26", "gsrbm": "14",
             "gandsrbandm": "14", "gsrbandm": "14", "gandsrbm": "14", "mdbm": "21", "mdbandm": "21", "mdm": "21",
             "sbbm": "27", "sbbandm": "27", "sbm": "27", "hm": "15", "hbm": "15", "nmpm": "23", "im": "17", "cm": "11"}
_MER_ORD = {"first": "01", "1st": "01", "1": "01", "second": "02", "2nd": "02", "2": "02", "third": "03", "3rd": "03",
            "3": "03", "fourth": "04", "4th": "04", "4": "04", "fifth": "05", "5th": "05", "5": "05", "sixth": "06",
            "6th": "06", "6": "06"}
_MER_NAMES = [("black hills", "07"), ("boise", "08"), ("chickasaw", "09"), ("choctaw", "10"), ("cimarron", "11"),
              ("copper river", "12"), ("fairbanks", "13"), ("gila", "14"), ("humboldt", "15"), ("huntsville", "16"),
              ("indian", "17"), ("louisiana", "18"), ("michigan", "19"), ("montana", "20"), ("mount diablo", "21"),
              ("mt diablo", "21"), ("navajo", "22"), ("new mexico", "23"), ("st helena", "24"), ("st stephens", "25"),
              ("salt lake", "26"), ("san bernardino", "27"), ("seward", "28"), ("tallahassee", "29"), ("uintah", "30"),
              ("ute", "31"), ("washington", "32"), ("willamette", "33"), ("wind river", "34"), ("umiat", "45")]
_MER_STOP = {"the", "principal", "meridian", "meridain", "base", "and", "of", "pm", "p", "m", "sic", "line"}


def meridian_code(text: str) -> Optional[str]:
    """'B.M.' -> '08', 'Fifth Principal Meridian' -> '05', 'G &amp; SRB &amp; M' -> '14', 'Salt Lake Base and
    Meridian' -> '26'. None when the text names no meridian this table knows."""
    t = re.sub(r"[^a-z0-9]+", " ", text.lower().replace("&amp;", " and ").replace("&", " and ")).strip()
    compact = t.replace(" ", "")
    if compact in _MER_ABBR:
        return _MER_ABBR[compact]
    key = " ".join(w for w in t.split() if w not in _MER_STOP)
    if key in _MER_ORD:
        return _MER_ORD[key]
    for name, code in _MER_NAMES:
        if key == name or key.startswith(name + " ") or (" " in name and name in key):
            return code
    return None


def _same_code(a: str, b: str) -> bool:
    return a.isdigit() and b.isdigit() and int(a) == int(b)


def find_townships(twp: str, rng: str, state: Optional[str] = None, meridian: Optional[str] = None) -> list[Township]:
    """Townships matching e.g. ("60N", "4W"), narrowed by two-letter state and meridian name when given.
    A meridian that matches none of the candidates (an abbreviation such as "B.M.") is not used to filter."""
    tn, td = _split(twp, _TWP_RNG[0], "township")
    rn, rd = _split(rng, _TWP_RNG[1], "range")
    where = (f"TWNSHPNO='{tn:03d}' AND TWNSHPDIR='{td}' AND RANGENO='{rn:03d}' AND RANGEDIR='{rd}'"
             " AND (TWNSHPFRAC='0' OR TWNSHPFRAC IS NULL) AND (RANGEFRAC='0' OR RANGEFRAC IS NULL)"
             " AND (TWNSHPDPCD='0' OR TWNSHPDPCD IS NULL)")
    if state:
        where += f" AND STATEABBR='{state.upper()}'"
    data = get_json(f"{SERVICE}/{TOWNSHIP_LAYER}/query", {
        "where": where, "outFields": "PLSSID,STATEABBR,PRINMERCD,PRINMER", "returnGeometry": "false"})
    found = [Township(a["PLSSID"], a["STATEABBR"], a["PRINMERCD"], a.get("PRINMER") or "")
             for a in (f["attributes"] for f in data["features"])]
    if meridian and len(found) > 1:
        code = meridian_code(meridian)
        narrowed = [t for t in found if code and _same_code(code, t.meridian_code)]
        if not narrowed:
            key = _meridian_key(meridian)
            narrowed = [t for t in found if key and key in _meridian_key(t.meridian)]
        found = narrowed or found
    return sorted(found, key=lambda t: t.plssid)


def fetch_section(twp: str, rng: str, sec: int, state: Optional[str] = None,
                  meridian: Optional[str] = None) -> PlssSection:
    candidates = find_townships(twp, rng, state, meridian)
    label = f"T{twp} R{rng} Sec {sec}" + (f" {state}" if state else "") + (f" {meridian}" if meridian else "")
    if not candidates:
        raise NotFound(f"no township for {label}")
    if len(candidates) > 1:
        raise Ambiguous(f"{label} matches {len(candidates)} townships; give a state or meridian: "
                        + "; ".join(str(c) for c in candidates[:6]) + (" ..." if len(candidates) > 6 else ""),
                        candidates)
    town = candidates[0]

    data = get_json(f"{SERVICE}/{SECTION_LAYER}/query", {
        "where": f"PLSSID='{town.plssid}' AND FRSTDIVNO='{int(sec):02d}'",
        "outFields": "FRSTDIVID,FRSTDIVTYP,FRSTDIVDUP", "returnGeometry": "true", "outSR": NAD83_GEOGRAPHIC})
    feats = data.get("features", [])
    if not feats:
        raise NotFound(f"{town} has no section {sec}")
    flags = []
    regular = [f for f in feats if f["attributes"].get("FRSTDIVTYP") == "SN"]
    if regular and len(regular) < len(feats):
        feats = regular
        flags.append("ignored non-regular first divisions with the same number")
    if len(feats) > 1:
        flags.append(f"{len(feats)} polygons share this section number; kept all")
    rings = [[tuple(p) for p in ring] for f in feats for ring in f["geometry"]["rings"]]
    return PlssSection(town, int(sec), rings, flags)


@dataclass
class SecondDivision:
    """A BLM second division: a quarter-quarter (kind "A", label like "NENW" = NE 1/4 of NW 1/4) or a
    government lot (kind "L", label the lot number). Rings are lon/lat, NAD83."""
    kind: str
    label: str
    rings: list[Ring]

    def project(self, zone: SpcsZone) -> list[Ring]:
        tf = pyproj.Transformer.from_crs(NAD83_GEOGRAPHIC, zone.epsg, always_xy=True)
        return [[tf.transform(x, y) for x, y in r] for r in self.rings]


def fetch_second_divisions(plssid: str, sec: int) -> list[SecondDivision]:
    """Quarter-quarters and government lots of a section from the PLSS Intersected layer. These are
    BLM's own protracted subdivision, used for government lots and as a check on computed parts."""
    data = get_json(f"{SERVICE}/{INTERSECTED_LAYER}/query", {
        "where": f"PLSSID='{plssid}' AND FRSTDIVNO='{int(sec):02d}' AND SECDIVTYP IN ('A','L')",
        "outFields": "SECDIVTYP,SECDIVNO,FRSTDIVTYP", "returnGeometry": "true", "outSR": NAD83_GEOGRAPHIC})
    feats = [f for f in data.get("features", []) if f["attributes"].get("FRSTDIVTYP") in ("SN", None)] \
        or data.get("features", [])
    out = []
    for f in feats:
        a = f["attributes"]
        label = (a.get("SECDIVNO") or "").strip().upper().lstrip("0") if a["SECDIVTYP"] == "L" else \
            (a.get("SECDIVNO") or "").strip().upper()
        out.append(SecondDivision(a["SECDIVTYP"], label, [[tuple(p) for p in r] for r in f["geometry"]["rings"]]))
    return out
