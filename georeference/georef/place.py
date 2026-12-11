"""Place a walked Gunter traverse on the real PLSS section.

Gunter walks in local feet from (0, 0) at the start tie. Here the tie is resolved to a point on the
section polygon (a section corner or quarter corner), the traverse is rotated so its north matches
the section's own frame, converted to metres and translated to the tie.

Section corners are taken as the extreme polygon vertices in each diagonal direction. Quarter
corners, the centre and the corners of a sub-division (a non-empty `path`, such as "the SW corner
of the NW 1/4") come from the same subdivision rules that cut aliquot parts (`aliquot.py`). That is
exact for a regular section and approximate for irregular ones (the result is flagged).

Basis of bearings (a monumented section line wins over a record distance). When calls name the
section line they run along (`LineCall.along`), the one with the longest record distance is held:
the whole traverse, POC calls included, is rotated about the tie so that call's record bearing
matches the measured bearing of that line. Without such a call the rotation is the section's mean
east-west frame (`section_rotation_deg`). The traverse is then re-walked call by call in zone
metres: a call along a section line follows the measured line for its record length, and a call to
a section line (`LineCall.to_line`) ends where it meets the line. A closing traverse still closes
on the POB.

The measured line of a side is the polyline corner -> quarter corner -> corner, with the corners
from `section_corners` and the quarter corner where a tie at it resolves (`tie_point`: the side's
midpoint snapped to an outline vertex, or the tier-rule point).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from .aliquot import AliquotError, resolve_path, section_tract, tie_point
from .plss import PlacedSection

FT_TO_M = 0.3048  # international foot; the 2 ppm difference from the US survey foot is far below POC accuracy

Point = tuple[float, float]


class Unsupported(ValueError):
    pass


def rings_polygon(rings):
    """Esri rings (projected) as a shapely geometry. Holes run opposite to exteriors and are dropped."""
    polys = [Polygon(r) for r in rings if len(r) >= 4]
    exteriors = [p for p in polys if not _is_hole(p)] or polys
    return unary_union([Polygon(p.exterior) for p in exteriors])


def section_polygon(placed: PlacedSection):
    """Section as a shapely geometry in the zone CRS."""
    return rings_polygon(placed.rings)


def _is_hole(p: Polygon) -> bool:
    return p.exterior.is_ccw  # Esri exteriors are clockwise


def is_irregular(geom) -> bool:
    """More than 5% of the minimum rotated rectangle is missing: a fractional or distorted section."""
    return abs(geom.area - geom.minimum_rotated_rectangle.area) / geom.area > 0.05


def resolve_tie(start, placed: PlacedSection) -> tuple[Point, list[str]]:
    """The tie point of a PlssCornerStart: a section corner, quarter corner or centre, or the same
    on the sub-division that `start.path` names."""
    tract = section_tract(section_polygon(placed), section_corners(placed), placed.section)
    try:
        if start.path:
            tract = resolve_path(tract, start.path)
        return tie_point(tract, start.corner), list(tract.flags)
    except AliquotError as e:
        raise Unsupported(f"cannot resolve the tie {start.corner} of {start.path}: {e}") from e


def section_corners(placed: PlacedSection) -> dict[str, Point]:
    """NE/NW/SE/SW from the largest exterior ring, then quarter corners (N/S/E/W) and centre (C)."""
    geom = section_polygon(placed)
    ring = max((g.exterior.coords for g in getattr(geom, "geoms", [geom])), key=len)
    pts = [(x, y) for x, y in ring]
    pick = lambda sx, sy: max(pts, key=lambda p: sx * p[0] + sy * p[1])
    c = {"NE": pick(1, 1), "NW": pick(-1, 1), "SE": pick(1, -1), "SW": pick(-1, -1)}
    mid = lambda a, b: ((c[a][0] + c[b][0]) / 2, (c[a][1] + c[b][1]) / 2)
    c["N"], c["S"], c["E"], c["W"] = mid("NW", "NE"), mid("SW", "SE"), mid("NE", "SE"), mid("NW", "SW")
    c["C"] = (sum(c[k][0] for k in ("NE", "NW", "SE", "SW")) / 4, sum(c[k][1] for k in ("NE", "NW", "SE", "SW")) / 4)
    return c


def section_rotation_deg(corners: dict[str, Point]) -> float:
    """Clockwise rotation taking grid north to the section's north (mean of the N and S line azimuths minus 90)."""
    def az(a: Point, b: Point) -> float:
        return math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) % 360

    east = (az(corners["NW"], corners["NE"]) + az(corners["SW"], corners["SE"])) / 2
    return east - 90.0


def rotate_ft_to_m(points: list[Point], origin: Point, rotation_cw_deg: float) -> list[Point]:
    """Local feet -> zone metres: rotate clockwise about (0, 0), scale, translate to `origin`."""
    t = math.radians(rotation_cw_deg)
    cos_t, sin_t = math.cos(t), math.sin(t)
    out = []
    for x, y in points:
        # clockwise rotation by t in a north-up frame
        xr, yr = x * cos_t + y * sin_t, -x * sin_t + y * cos_t
        out.append((origin[0] + xr * FT_TO_M, origin[1] + yr * FT_TO_M))
    return out


@dataclass
class Placement:
    points: list[Point]  # parcel ring in zone metres (closed or open as walked)
    tie_xy: Point
    rotation_deg: float
    pct_inside_section: Optional[float]
    flags: list[str] = field(default_factory=list)


def place_traverse(start, points: list[Point], placed: PlacedSection, rotate: bool = True,
                   node=None, walked=None,
                   section_for: Optional[Callable[[int], PlacedSection]] = None) -> Placement:
    """`start` is a Gunter PlssCornerStart, `points` the walked ring in local feet.

    With `node` (the TraverseNode) and `walked` (its TraverseResult), calls that name a section
    line set the basis of bearings and are snapped to the measured line (module docstring).
    `section_for(sec)` returns another section of the same township for a line of that section;
    without it such lines are skipped and flagged."""
    if start.ref != "plss_corner":
        raise Unsupported("start is not tied to a PLSS corner")
    corners = section_corners(placed)
    tie, flags = resolve_tie(start, placed)
    geom = section_polygon(placed)
    if is_irregular(geom):
        flags.append("irregular_section:corner_estimated")
    rot = section_rotation_deg(corners) if rotate else 0.0
    placed_pts = None
    if rotate and node is not None and walked is not None and _names_lines(node):
        placed_pts, rot = _place_on_lines(node, walked, tie, rot, placed, section_for, flags)
    if placed_pts is None:
        placed_pts = rotate_ft_to_m(points, tie, rot)
    pct = None
    if len(placed_pts) >= 4:
        parcel = Polygon(placed_pts)
        if parcel.is_valid and parcel.area > 0:
            pct = 100.0 * parcel.intersection(geom).area / parcel.area
            if pct < 99.0:
                flags.append("parcel_extends_outside_section")
    return Placement(placed_pts, tie, rot, pct, flags)


# ------------------------------------------------ basis of bearings and section-line snapping --

SIDE_ENDS = {"N": ("NW", "NE"), "S": ("SW", "SE"), "E": ("SE", "NE"), "W": ("SW", "NW")}
ALONG_START_TOL_M = 30.0  # an along call starting farther than this from its line is not on it
MAX_BASIS_SHIFT_DEG = 30.0  # more than this from the section frame is a misread call, not a basis
TO_LINE_SLACK = 0.2, 30.0  # a to_line call may end within max(20% of its length, 30 m) of its record end
EXTEND_M = 5000.0  # lines are extended past their corners by this much for intersections


@dataclass
class MeasuredLine:
    name: str  # "N_line_sec3"
    pts: list[Point]  # corner, quarter corner, corner in zone metres

    @property
    def cum(self) -> list[float]:
        out = [0.0]
        for a, b in zip(self.pts, self.pts[1:]):
            out.append(out[-1] + math.dist(a, b))
        return out

    def project(self, p: Point) -> tuple[float, float]:
        """(distance along the line, offset) of the nearest point; the end segments are extended."""
        cum, n, best = self.cum, len(self.pts) - 1, None
        for i in range(n):
            (ax, ay), (bx, by) = self.pts[i], self.pts[i + 1]
            L = cum[i + 1] - cum[i]
            ux, uy = (bx - ax) / L, (by - ay) / L
            t = (p[0] - ax) * ux + (p[1] - ay) * uy
            if i > 0:
                t = max(t, 0.0)
            if i < n - 1:
                t = min(t, L)
            d = math.dist(p, (ax + t * ux, ay + t * uy))
            if best is None or d < best[1]:
                best = (cum[i] + t, d)
        return best

    def point_at(self, s: float) -> Point:
        """Point at distance `s` along the line, extrapolated past either end."""
        cum, n = self.cum, len(self.pts) - 1
        i = next((k for k in range(n) if s <= cum[k + 1]), n - 1)
        (ax, ay), (bx, by) = self.pts[i], self.pts[i + 1]
        t = (s - cum[i]) / (cum[i + 1] - cum[i])
        return ax + (bx - ax) * t, ay + (by - ay) * t

    def extended(self) -> LineString:
        (ax, ay), (bx, by) = self.pts[0], self.pts[1]
        (cx, cy), (dx, dy) = self.pts[-2], self.pts[-1]
        L0, L1 = math.dist(self.pts[0], self.pts[1]), math.dist(self.pts[-2], self.pts[-1])
        head = (ax - (bx - ax) / L0 * EXTEND_M, ay - (by - ay) / L0 * EXTEND_M)
        tail = (dx + (dx - cx) / L1 * EXTEND_M, dy + (dy - cy) / L1 * EXTEND_M)
        return LineString([head, *self.pts, tail])

    def chord_unit(self) -> Point:
        (ax, ay), (bx, by) = self.pts[0], self.pts[-1]
        L = math.dist(self.pts[0], self.pts[-1])
        return (bx - ax) / L, (by - ay) / L


def measured_line(placed: PlacedSection, side: str) -> MeasuredLine:
    """The `side` (N/S/E/W) of a section as corner -> quarter corner -> corner, zone metres."""
    corners = section_corners(placed)
    tract = section_tract(section_polygon(placed), corners, placed.section)
    a, b = SIDE_ENDS[side]
    return MeasuredLine(f"{side}_line_sec{placed.section}", [corners[a], tie_point(tract, side), corners[b]])


def _names_lines(node) -> bool:
    return any(getattr(c, "along", None) or getattr(c, "to_line", None) for c in [*node.poc_calls, *node.calls])


def _az(a: Point, b: Point) -> float:
    return math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) % 360


def _unit(az_deg: float) -> Point:
    a = math.radians(az_deg)
    return math.sin(a), math.cos(a)


def _angle_diff(a: float, b: float) -> float:
    """a - b wrapped to [-180, 180)."""
    return (a - b + 180) % 360 - 180


def _local_calls(node, walked, flags: list[str]):
    """([(label, call, azimuth_deg, length_ft)], local vertices from the tie, straight) for the POC
    calls then the parcel calls as walked, closure-solved unknowns included. With a curve anywhere,
    only the POC calls are returned (their vertices are known) and `straight` is False."""
    from gunter.schema import LineCall
    from gunter.traverse import azimuth_of

    if not all(isinstance(c, LineCall) for c in node.poc_calls):
        flags.append("snapping_skipped:curve")
        return [], [(0.0, 0.0)], False
    calls = [(f"poc_call_{i}", c) for i, c in enumerate(node.poc_calls)]
    verts = [(0.0, 0.0)]
    for _, c in calls:
        ux, uy = _unit(azimuth_of(c.bearing))
        verts.append((verts[-1][0] + c.dist_ft * ux, verts[-1][1] + c.dist_ft * uy))
    straight = all(isinstance(c, LineCall) for c in node.calls)
    if not straight:
        flags.append("snapping_skipped:curve")
    elif (walked.pob is None or len(walked.corners) != len(node.calls) + 1
          or math.dist(verts[-1], walked.pob) > 1e-6):
        flags.append("snapping_skipped:walk_mismatch")
        straight = False
    else:
        calls += [(f"call_{i}", c) for i, c in enumerate(node.calls)]
        verts.extend(walked.corners[1:])
    local = [(label, c, _az(a, b), math.dist(a, b)) for (label, c), a, b in zip(calls, verts, verts[1:])]
    return local, verts, straight


def _resolve_lines(local, placed, section_for, flags) -> dict:
    """{(side, sec): MeasuredLine or None} for every line the calls name."""
    lines = {}
    for _, c, _, _ in local:
        for ref in (c.along, c.to_line):
            if ref is None:
                continue
            sec = ref.sec or placed.section
            if (ref.side, sec) in lines:
                continue
            line = None
            try:
                if sec == placed.section:
                    line = measured_line(placed, ref.side)
                elif section_for is not None:
                    line = measured_line(section_for(sec), ref.side)
                else:
                    flags.append(f"section_line_unavailable:{ref.side}_line_sec{sec}")
            except Exception as e:  # a failed neighbour fetch or a degenerate side: skip that line
                flags.append(f"section_line_unavailable:{ref.side}_line_sec{sec}({type(e).__name__})")
            lines[ref.side, sec] = line
    return lines


def _line_for(ref, lines, placed) -> Optional[MeasuredLine]:
    return None if ref is None else lines.get((ref.side, ref.sec or placed.section))


def _basis_rotation(local, verts, tie, fallback, lines, placed, flags) -> Optional[float]:
    """Rule 1: hold the along call with the longest record distance; its record bearing takes the
    measured bearing of the half line (corner to quarter corner) it mostly runs on. None if no
    along call can be held."""
    from gunter.traverse import azimuth_of

    prelim = rotate_ft_to_m(verts, tie, fallback)  # only to find where each call lies on its line
    cands = [(k, c, az, L) for k, (_, c, az, L) in enumerate(local) if _line_for(c.along, lines, placed)]
    cands.sort(key=lambda x: -(x[1].dist_ft or x[3]))
    for k, c, az, L in cands:
        label, line = local[k][0], _line_for(c.along, lines, placed)
        s0, off = line.project(prelim[k])
        if off > ALONG_START_TOL_M:
            flags.append(f"basis_of_bearings_rejected:{label}(start {off:.0f} m off {line.name})")
            continue
        s1, _ = line.project(prelim[k + 1])
        lo, hi = sorted((s0, s1))
        mid = line.cum[1]
        first, second = max(0.0, min(hi, mid) - lo), max(0.0, hi - max(lo, mid))
        half = (0 if hi <= mid else 1) if first == second == 0.0 else (0 if first >= second else 1)
        p, q = line.pts[half], line.pts[half + 1]
        if s1 < s0:
            p, q = q, p
        record_az = azimuth_of(c.bearing) if c.bearing is not None else az
        shift = _angle_diff(_az(p, q) - record_az, fallback)
        if abs(shift) > MAX_BASIS_SHIFT_DEG:
            flags.append(f"basis_of_bearings_rejected:{label}({shift:+.1f}deg from section frame)")
            continue
        flags.append(f"basis_of_bearings:{line.name}({shift:+.2f}deg)")
        return fallback + shift
    return None


def _points_of(g) -> list[Point]:
    if g.is_empty:
        return []
    if g.geom_type in ("Point", "LineString"):
        return [tuple(p) for p in g.coords]
    return [p for part in g.geoms for p in _points_of(part)]


def _ray_end(start: Point, u: Point, length: float, line: MeasuredLine) -> Optional[Point]:
    """Where the ray from `start` along `u` crosses `line`, nearest the record end; None if no
    crossing lies within the allowed slack of it."""
    slack = max(TO_LINE_SLACK[0] * length, TO_LINE_SLACK[1])
    reach = length + slack
    ray = LineString([start, (start[0] + u[0] * reach, start[1] + u[1] * reach)])
    best = None
    for pt in _points_of(ray.intersection(line.extended())):
        t = (pt[0] - start[0]) * u[0] + (pt[1] - start[1]) * u[1]
        if t > 1e-6 and abs(t - length) <= slack and (best is None or abs(t - length) < best[0]):
            best = abs(t - length), pt
    return None if best is None else best[1]


def _line_meet(a: MeasuredLine, b: MeasuredLine, near: Point, slack: float) -> Optional[Point]:
    """Where two section lines cross, if within `slack` of `near`."""
    pts = [p for p in _points_of(a.extended().intersection(b.extended())) if math.dist(p, near) <= slack]
    return min(pts, key=lambda p: math.dist(p, near)) if pts else None


def _place_on_lines(node, walked, tie, fallback, placed, section_for, flags):
    """Rules 1 and 2. Returns (placed points, or None for a plain rotation of the walk; rotation)."""
    local, verts, straight = _local_calls(node, walked, flags)
    lines = _resolve_lines(local, placed, section_for, flags)
    rot = _basis_rotation(local, verts, tie, fallback, lines, placed, flags)
    if rot is None:
        rot = fallback
        if any(getattr(c, "along", None) for c in [*node.poc_calls, *node.calls]):
            flags.append("basis_of_bearings_fallback:section_frame")
    if not straight:
        return None, rot

    n_poc, n = len(node.poc_calls), len(local)
    pos, snapped = tie, 0
    out = [pos] if n_poc == 0 else []
    for k, (label, c, az, L) in enumerate(local):
        u = _unit(az + rot)
        Lm = L * FT_TO_M
        end = (pos[0] + u[0] * Lm, pos[1] + u[1] * Lm)
        along, to = _line_for(c.along, lines, placed), _line_for(c.to_line, lines, placed)
        if node.closes and k == n - 1:
            end = out[0]  # the ring closes on the POB
        elif along is not None:
            s0, off = along.project(pos)
            if off > ALONG_START_TOL_M:
                flags.append(f"along_ignored:{label}(start {off:.0f} m off {along.name})")
            else:
                cu = along.chord_unit()
                sign = 1.0 if cu[0] * u[0] + cu[1] * u[1] >= 0 else -1.0
                end = along.point_at(s0 + sign * Lm)
                if to is not None and to is not along:
                    meet = _line_meet(along, to, end, max(TO_LINE_SLACK[0] * Lm, TO_LINE_SLACK[1]))
                    if meet is None:
                        flags.append(f"to_line_kept_record_length:{label}")
                    else:
                        end = meet
                snapped += 1
        elif to is not None:
            hit = _ray_end(pos, u, Lm, to)
            if hit is None:
                flags.append(f"to_line_kept_record_length:{label}")
            else:
                end, snapped = hit, snapped + 1
        pos = end
        out = [pos] if k == n_poc - 1 else [*out, pos]  # the POB starts the parcel ring
    if snapped:
        flags.append(f"snapped_to_line:{snapped}")
    return out, rot
