"""Aliquot parts, strips and acreage portions cut from real PLSS geometry, in zone metres.

A Tract is a polygon with its four named corners (NW, NE, SE, SW). Each division step cuts the
tract with straight lines through points on its sides and keeps the named part, so the outer
edges always follow the real section (or lot, or traverse) boundary.

Cut points follow the subdivision rules for a regular section. A quarter or half is cut at the
midpoint of the side chord, and the centre is where the two lines cross. In the north tier
(sections 1 to 6), a part that touches the north line of the section is cut at the nominal
distance from its south side (40 chains for the section, 20 for a quarter) and the excess or
deficiency is left in the north part. In the west tier (6, 7, 18, 19, 30, 31) the same is done
from the east side. A cut point within SNAP_M of a vertex of the side snaps to it, since the
BLM section outlines carry the monumented quarter and sixteenth corners as vertices.

Strips ("the East 200 feet") are cut by a line parallel to the chord of the named side. An
acreage strip ("the West 5 acres") moves that line until the area matches.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Optional

from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

FT_TO_M = 0.3048
CHAIN_M = 20.1168
SQM_PER_ACRE = 4046.8564224
SNAP_M = 30.0  # well under the 201 m between a quarter corner and the next sixteenth corner
BIG = 1.0e5  # half-plane extent, metres
NORTH_TIER = frozenset({1, 2, 3, 4, 5, 6})
WEST_TIER = frozenset({6, 7, 18, 19, 30, 31})

Point = tuple[float, float]
SIDES = {"N": ("NW", "NE"), "S": ("SW", "SE"), "E": ("SE", "NE"), "W": ("SW", "NW")}


class AliquotError(ValueError):
    pass


@dataclass
class Tract:
    geom: BaseGeometry
    corners: dict[str, Point]  # NW, NE, SE, SW
    flags: list[str] = field(default_factory=list)
    # Nominal size in chains (None when unknown: a lot or a traverse) and whether the tract still
    # touches a north or west tier line, for the 40-chain rule.
    ns_ch: Optional[float] = None
    ew_ch: Optional[float] = None
    north_tier_edge: bool = False
    west_tier_edge: bool = False
    vertices: tuple[Point, ...] = ()  # boundary vertices of the parent section, for snapping

    @property
    def area_acres(self) -> float:
        return self.geom.area / SQM_PER_ACRE


# ------------------------------------------------------------ geometry helpers --

def _lerp(a: Point, b: Point, t: float) -> Point:
    return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t


def _dist(a: Point, b: Point) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _along(a: Point, b: Point, d: float) -> Point:
    """Point at distance d from a towards b."""
    L = _dist(a, b)
    return _lerp(a, b, d / L) if L else a


def _cross(p1: Point, p2: Point, q1: Point, q2: Point) -> Point:
    """Intersection of the infinite lines p1-p2 and q1-q2."""
    d1 = (p2[0] - p1[0], p2[1] - p1[1])
    d2 = (q2[0] - q1[0], q2[1] - q1[1])
    det = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(det) < 1e-12:
        raise AliquotError("parallel cut lines")
    t = ((q1[0] - p1[0]) * d2[1] - (q1[1] - p1[1]) * d2[0]) / det
    return p1[0] + t * d1[0], p1[1] + t * d1[1]


def halfplane(p: Point, q: Point, left: bool) -> Polygon:
    """A large polygon on the left (or right) of the directed line p -> q."""
    L = _dist(p, q)
    if L == 0:
        raise AliquotError("degenerate cut line")
    ux, uy = (q[0] - p[0]) / L, (q[1] - p[1]) / L
    nx, ny = (-uy, ux) if left else (uy, -ux)
    a = (p[0] - ux * BIG, p[1] - uy * BIG)
    b = (p[0] + ux * BIG, p[1] + uy * BIG)
    return Polygon([a, b, (b[0] + nx * BIG, b[1] + ny * BIG), (a[0] + nx * BIG, a[1] + ny * BIG)])


def clean(geom: BaseGeometry, min_area_m2: float = 1.0) -> BaseGeometry:
    """Valid polygonal geometry with slivers (parts under min_area_m2) removed."""
    if not geom.is_valid:
        geom = geom.buffer(0)
    parts = [g for g in getattr(geom, "geoms", [geom]) if isinstance(g, Polygon) and g.area >= min_area_m2]
    if not parts:
        return Polygon()
    return parts[0] if len(parts) == 1 else MultiPolygon(parts)


def extreme_corners(geom: BaseGeometry, rotation_deg: float = 0.0) -> dict[str, Point]:
    """NE/NW/SE/SW as the extreme vertices in each diagonal direction of a frame rotated
    `rotation_deg` clockwise from grid north (the section's own north)."""
    t = math.radians(rotation_deg)
    c, s = math.cos(t), math.sin(t)
    pts = [p for g in getattr(geom, "geoms", [geom]) for p in g.exterior.coords]

    def pick(sx, sy):  # project onto the rotated east (c, -s) and north (s, c) axes
        return max(pts, key=lambda p: sx * (p[0] * c - p[1] * s) + sy * (p[0] * s + p[1] * c))

    return {"NE": pick(1, 1), "NW": pick(-1, 1), "SE": pick(1, -1), "SW": pick(-1, -1)}


def frame_rotation_deg(corners: dict[str, Point]) -> float:
    """Clockwise rotation of the tract's east-west lines from grid east (mean of the N and S chords)."""
    def az(a, b):
        return math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) % 360
    return (az(corners["NW"], corners["NE"]) + az(corners["SW"], corners["SE"])) / 2 - 90.0


def _vertices(geom: BaseGeometry) -> tuple[Point, ...]:
    return tuple(p for g in getattr(geom, "geoms", [geom]) for p in g.exterior.coords[:-1])


# ------------------------------------------------------------------ tracts --

def section_tract(geom: BaseGeometry, corners: dict[str, Point], section_no: int, flags=()) -> Tract:
    return Tract(clean(geom), {k: corners[k] for k in ("NW", "NE", "SE", "SW")}, list(flags),
                 ns_ch=80.0, ew_ch=80.0, north_tier_edge=section_no in NORTH_TIER,
                 west_tier_edge=section_no in WEST_TIER, vertices=_vertices(geom))


def free_tract(geom: BaseGeometry, rotation_deg: float = 0.0, flags=()) -> Tract:
    """A lot or a placed traverse: corners from the extreme vertices, no nominal size."""
    geom = clean(geom)
    if geom.is_empty:
        raise AliquotError("empty geometry")
    return Tract(geom, extreme_corners(geom, rotation_deg), list(flags))


def _snap(p: Point, t: Tract, a: Point, b: Point) -> Point:
    """Snap a cut point to a boundary vertex near it that lies on the side a-b."""
    if not t.vertices:
        return p
    L = _dist(a, b)
    best, bd = p, SNAP_M
    for v in t.vertices:
        d = _dist(p, v)
        if d < bd:
            # stay on this side: the vertex must be close to the chord and between its ends
            along = ((v[0] - a[0]) * (b[0] - a[0]) + (v[1] - a[1]) * (b[1] - a[1])) / (L * L)
            off = abs((v[0] - a[0]) * (b[1] - a[1]) - (v[1] - a[1]) * (b[0] - a[0])) / L
            if 0.05 < along < 0.95 and off < SNAP_M:
                best, bd = v, d
    return best


def _cut_point(t: Tract, side: str, measured_from: Optional[str], nominal_ch: Optional[float]) -> Point:
    """Where the dividing line meets `side`. `measured_from` is the corner the tier rule measures
    from; otherwise the cut is at the midpoint of the side chord."""
    a, b = (t.corners[k] for k in SIDES[side])
    if measured_from is not None and nominal_ch is not None:
        start = t.corners[measured_from]
        other = b if start == a else a
        d = nominal_ch / 2 * CHAIN_M
        if d < _dist(start, other) - CHAIN_M:  # leave at least one chain for the lotted part
            return _snap(_along(start, other, d), t, a, b)
        t.flags.append("tier_rule_skipped:side_too_short")
    return _snap(_lerp(a, b, 0.5), t, a, b)


def _ns_line(t: Tract) -> tuple[Point, Point]:
    """Points on the S and N sides where the line splitting east from west crosses."""
    west = t.west_tier_edge and t.ew_ch is not None
    s = _cut_point(t, "S", "SE" if west else None, t.ew_ch)
    n = _cut_point(t, "N", "NE" if west else None, t.ew_ch)
    return s, n


def _ew_line(t: Tract) -> tuple[Point, Point]:
    """Points on the W and E sides where the line splitting north from south crosses."""
    north = t.north_tier_edge and t.ns_ch is not None
    w = _cut_point(t, "W", "SW" if north else None, t.ns_ch)
    e = _cut_point(t, "E", "SE" if north else None, t.ns_ch)
    return w, e


def _cut(t: Tract, keep: BaseGeometry, corners: dict[str, Point], **state) -> Tract:
    geom = clean(t.geom.intersection(keep))
    if geom.is_empty:
        raise AliquotError("division left nothing of the tract")
    return replace(t, geom=geom, corners=corners, flags=list(t.flags), **state)


def divide(t: Tract, step: str) -> Tract:
    """One aliquot step: N2, S2, E2, W2, NE, NW, SE, SW."""
    c = t.corners
    half = lambda v: None if v is None else v / 2
    if step in ("E2", "W2"):
        s, n = _ns_line(t)
        if step == "E2":
            return _cut(t, halfplane(s, n, left=False), {"NW": n, "NE": c["NE"], "SE": c["SE"], "SW": s},
                        ew_ch=half(t.ew_ch), west_tier_edge=False)
        return _cut(t, halfplane(s, n, left=True), {"NW": c["NW"], "NE": n, "SE": s, "SW": c["SW"]},
                    ew_ch=half(t.ew_ch))
    if step in ("N2", "S2"):
        w, e = _ew_line(t)
        if step == "N2":
            return _cut(t, halfplane(w, e, left=True), {"NW": c["NW"], "NE": c["NE"], "SE": e, "SW": w},
                        ns_ch=half(t.ns_ch))
        return _cut(t, halfplane(w, e, left=False), {"NW": w, "NE": e, "SE": c["SE"], "SW": c["SW"]},
                    ns_ch=half(t.ns_ch), north_tier_edge=False)
    if step in ("NE", "NW", "SE", "SW"):
        s, n = _ns_line(t)
        w, e = _ew_line(t)
        ctr = _cross(s, n, w, e)
        north, east = step[0] == "N", step[1] == "E"
        keep = halfplane(s, n, left=not east).intersection(halfplane(w, e, left=north))
        corners = {
            "NE": {"NW": n, "NE": c["NE"], "SE": e, "SW": ctr},
            "NW": {"NW": c["NW"], "NE": n, "SE": ctr, "SW": w},
            "SE": {"NW": ctr, "NE": e, "SE": c["SE"], "SW": s},
            "SW": {"NW": w, "NE": ctr, "SE": s, "SW": c["SW"]},
        }[step]
        return _cut(t, keep, corners, ns_ch=half(t.ns_ch), ew_ch=half(t.ew_ch),
                    north_tier_edge=t.north_tier_edge and north, west_tier_edge=t.west_tier_edge and not east)
    raise AliquotError(f"unknown division {step!r}")


# ------------------------------------------------------------------- strips --

def _strip_at(t: Tract, side: str, width_m: float) -> tuple[BaseGeometry, dict[str, Point]]:
    """The part of the tract within width_m of the chord of `side`, measured square to it."""
    a, b = (t.corners[k] for k in SIDES[side])  # SIDES runs W->E or S->N
    L = _dist(a, b)
    ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
    # inward normal: south side -> north (left of W->E), north side -> south, west -> east, east -> west
    inward_left = side in ("S", "E")
    nx, ny = (-uy, ux) if inward_left else (uy, -ux)
    a2 = (a[0] + nx * width_m, a[1] + ny * width_m)
    b2 = (b[0] + nx * width_m, b[1] + ny * width_m)
    keep = halfplane(a2, b2, left=not inward_left)
    geom = clean(t.geom.intersection(keep))
    c = dict(t.corners)
    # the inner corners move to where the offset line crosses the two adjoining side chords
    adj = {"N": (("NW", "SW"), ("NE", "SE")), "S": (("SW", "NW"), ("SE", "NE")),
           "E": (("SE", "SW"), ("NE", "NW")), "W": (("SW", "SE"), ("NW", "NE"))}[side]
    for (outer, inner) in adj:
        try:
            c[inner] = _cross(a2, b2, t.corners[outer], t.corners[inner])
        except AliquotError:
            pass
    return geom, c


def strip(t: Tract, side: str, width_m: Optional[float] = None, area_m2: Optional[float] = None) -> Tract:
    """The strip along `side` (N/S/E/W) of fixed width, or of the width that gives `area_m2`."""
    if (width_m is None) == (area_m2 is None):
        raise AliquotError("give exactly one of width_m or area_m2")
    flags = list(t.flags)
    if area_m2 is not None:
        if area_m2 >= t.geom.area:
            flags.append("strip_area_exceeds_tract:whole_tract_used")
            return replace(t, flags=flags, ns_ch=None, ew_ch=None)
        a, b = (t.corners[k] for k in SIDES[side])
        hi = max(_line_offset(p, a, b) for p in _vertices(t.geom)) + 1.0
        lo = 0.0
        for _ in range(80):
            mid = (lo + hi) / 2
            if _strip_at(t, side, mid)[0].area < area_m2:
                lo = mid
            else:
                hi = mid
            if hi - lo < 1e-4:
                break
        width_m = (lo + hi) / 2
    geom, corners = _strip_at(t, side, width_m)
    if geom.is_empty:
        raise AliquotError("strip is empty")
    return Tract(geom, corners, flags, vertices=t.vertices)


def _line_offset(p: Point, a: Point, b: Point) -> float:
    L = _dist(a, b)
    return abs((p[0] - a[0]) * (b[1] - a[1]) - (p[1] - a[1]) * (b[0] - a[0])) / L


# --------------------------------------------------------------------- paths --

def resolve_path(t: Tract, path) -> Tract:
    """Apply aliquot steps outermost first. A step is a division code or an object with
    `acres` and `side` (Gunter's AcreStep)."""
    for step in path:
        if isinstance(step, str):
            t = divide(t, step)
        else:
            t = strip(t, step.side, area_m2=step.acres * SQM_PER_ACRE)
    return t


def tie_point(t: Tract, corner: str) -> Point:
    """A corner of the tract (NE, NW, SE, SW), the quarter corner on a side (N, S, E, W) where the
    tract's own subdivision would cut it, or its centre (C)."""
    if corner in t.corners:
        return t.corners[corner]
    s, n = _ns_line(t)
    w, e = _ew_line(t)
    if corner == "C":
        return _cross(s, n, w, e)
    return {"N": n, "S": s, "E": e, "W": w}[corner]


def union(tracts: list[Tract]) -> Tract:
    geom = clean(unary_union([t.geom for t in tracts]))
    flags = [f for t in tracts for f in t.flags]
    return Tract(geom, extreme_corners(geom, frame_rotation_deg(tracts[0].corners)), flags)


def difference(base: Tract, subtract: list[Tract]) -> Tract:
    geom = clean(base.geom.difference(unary_union([t.geom for t in subtract])))
    flags = list(base.flags) + [f for t in subtract for f in t.flags]
    if geom.is_empty:
        raise AliquotError("exceptions remove the whole tract")
    return Tract(geom, dict(base.corners), flags, vertices=base.vertices)


# ------------------------------------------------- check against BLM's subdivision --

def qq_labels(path) -> Optional[list[str]]:
    """The BLM quarter-quarter labels ("NENW" = NE 1/4 of NW 1/4) that together make up `path`, or None
    when the path is finer than a quarter-quarter or contains an acreage step."""
    x, y = (0.0, 4.0), (0.0, 4.0)  # columns from the west, rows from the south, in QQ units
    for step in path:
        if not isinstance(step, str):
            return None
        ns, ew = {"N2": ("N", None), "S2": ("S", None), "E2": (None, "E"), "W2": (None, "W")}.get(
            step, (step[0], step[1]))
        if ns:
            mid = sum(y) / 2
            y = (mid, y[1]) if ns == "N" else (y[0], mid)
        if ew:
            mid = sum(x) / 2
            x = (mid, x[1]) if ew == "E" else (x[0], mid)
        if x[1] - x[0] < 1 or y[1] - y[0] < 1:
            return None
    out = []
    for col in range(int(x[0]), int(x[1])):
        for row in range(int(y[0]), int(y[1])):
            outer = ("N" if row >= 2 else "S") + ("E" if col >= 2 else "W")
            inner = ("N" if row % 2 else "S") + ("E" if col % 2 else "W")
            out.append(inner + outer)
    return sorted(out)


__all__ = [
    "AliquotError", "Tract", "section_tract", "free_tract", "divide", "strip", "resolve_path",
    "tie_point", "union", "difference", "halfplane", "clean", "extreme_corners", "frame_rotation_deg",
    "qq_labels", "FT_TO_M", "CHAIN_M", "SQM_PER_ACRE",
]
