"""Traverse primitive for Gunter.

Walks a TraverseNode in local coordinates (x east, y north, feet) from its start tie:
POC calls first (placement only), then the parcel calls from the POB. If the parcel
calls contain up to two unknown scalars (a missing distance and/or bearing), they are
solved from closure. Georeferencing and boolean operations happen elsewhere.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from .schema import (
    CallReport,
    CardinalBearing,
    CurveCall,
    LineCall,
    LocalStart,
    QuadrantBearing,
    TraverseNode,
    TraverseReport,
    UnresolvedCall,
)

CARDINAL_AZ = {"N": 0, "NE": 45, "E": 90, "SE": 135, "S": 180, "SW": 225, "W": 270, "NW": 315}
SQFT_PER_ACRE = 43560.0
EPS = 1e-9
ARC_STEP_DEG = 0.5  # max angular step when densifying arcs


# ------------------------------------------------------------- bearings --

def quadrant_to_azimuth(b: QuadrantBearing) -> float:
    ang = b.d + b.m / 60 + b.s / 3600
    az = {"NE": ang, "SE": 180 - ang, "SW": 180 + ang, "NW": 360 - ang}[b.quad]
    return az % 360


def azimuth_of(b) -> float:
    if isinstance(b, QuadrantBearing):
        return quadrant_to_azimuth(b)
    if isinstance(b, CardinalBearing):
        return float(CARDINAL_AZ[b.dir])
    raise TypeError(b)


def azimuth_to_quadrant(az: float) -> QuadrantBearing:
    """Inverse of quadrant_to_azimuth, rounded to 0.01 second."""
    az %= 360
    if az <= 90:
        quad, ang = "NE", az
    elif az <= 180:
        quad, ang = "SE", 180 - az
    elif az <= 270:
        quad, ang = "SW", az - 180
    else:
        quad, ang = "NW", 360 - az
    total = round(ang * 3600, 2)
    d, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return QuadrantBearing(quad=quad, d=int(d), m=int(m), s=round(s, 2))


def _unit(az_deg: float) -> tuple[float, float]:
    a = math.radians(az_deg)
    return math.sin(a), math.cos(a)


def _az_of_vector(x: float, y: float) -> float:
    return math.degrees(math.atan2(x, y)) % 360


def _angle_diff(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


# ----------------------------------------------------------- single call --

class _Unwalkable(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class _Arc:
    radius: float
    delta: float  # radians
    right: bool
    t_start: float  # azimuth (deg) of the tangent at the start


@dataclass
class _Step:
    dx: float
    dy: float
    heading_out: float
    length: float
    arc: Optional[_Arc] = None


def _solve_curve(c: CurveCall, flags: list[str]) -> tuple[float, float]:
    """Return (radius_ft, delta_rad) from any two of radius/delta/arc/chord."""
    R, arc, chord = c.radius_ft, c.arc_ft, c.chord_ft
    delta = None
    if c.delta is not None:
        delta = math.radians(c.delta.d + c.delta.m / 60 + c.delta.s / 3600)
    if R is not None and delta is not None:
        pass
    elif R is not None and arc is not None:
        delta = arc / R
    elif R is not None and chord is not None:
        if chord > 2 * R + 0.01:
            raise _Unwalkable("curve_chord_longer_than_diameter")
        delta = 2 * math.asin(min(1.0, chord / (2 * R)))
    elif delta is not None and arc is not None:
        R = arc / delta
    elif delta is not None and chord is not None:
        R = chord / (2 * math.sin(delta / 2))
    elif arc is not None and chord is not None:
        if chord > arc:
            raise _Unwalkable("curve_chord_longer_than_arc")
        ratio = chord / arc  # sin(x)/x with x = delta/2
        lo, hi = 1e-12, math.pi
        for _ in range(200):
            mid = (lo + hi) / 2
            if math.sin(mid) / mid > ratio:
                lo = mid
            else:
                hi = mid
        delta = 2 * (lo + hi) / 2
        R = arc / delta
    else:
        raise _Unwalkable("curve_underdetermined")
    if delta is None or delta <= 0 or R is None or R <= 0:
        raise _Unwalkable("curve_degenerate")
    if arc is not None and abs(arc - R * delta) > 0.05:
        flags.append("curve_arc_mismatch")
    if chord is not None and abs(chord - 2 * R * math.sin(delta / 2)) > 0.05:
        flags.append("curve_chord_mismatch")
    return R, delta


def _step(call, heading_in: Optional[float], fill: dict, flags: list[str]) -> _Step:
    if isinstance(call, UnresolvedCall):
        raise _Unwalkable("unresolved_call")

    if isinstance(call, LineCall):
        az = fill.get("azimuth_deg")
        if az is None and call.bearing is not None:
            az = azimuth_of(call.bearing)
        dist = fill.get("dist_ft", call.dist_ft)
        if az is None or dist is None:
            raise _Unwalkable("unknown_line")
        ux, uy = _unit(az)
        return _Step(dist * ux, dist * uy, az, dist)

    R, delta = _solve_curve(call, flags)
    delta_deg = math.degrees(delta)
    sgn = 1 if call.dir == "right" else -1
    if call.tangent_bearing is not None:
        t = azimuth_of(call.tangent_bearing)
    elif call.tangent_to_previous:
        if heading_in is None:
            raise _Unwalkable("curve_heading_unknown")
        t = heading_in
    elif call.chord_bearing is not None:
        t = azimuth_of(call.chord_bearing) - sgn * delta_deg / 2
    else:
        raise _Unwalkable("curve_unoriented")
    chord_az = (t + sgn * delta_deg / 2) % 360
    if call.chord_bearing is not None and _angle_diff(chord_az, azimuth_of(call.chord_bearing)) > 0.05:
        flags.append("curve_chord_bearing_mismatch")
    chord_len = 2 * R * math.sin(delta / 2)
    ux, uy = _unit(chord_az)
    return _Step(
        chord_len * ux, chord_len * uy, (t + sgn * delta_deg) % 360, R * delta,
        _Arc(R, delta, call.dir == "right", t % 360),
    )


def _arc_points(start: tuple[float, float], arc: _Arc) -> list[tuple[float, float]]:
    """Interior and end points of an arc beginning at `start` (end point included)."""
    t = arc.t_start
    if arc.right:
        cx, cy = _unit(t + 90)
        phi0, sgn = t - 90, 1
    else:
        cx, cy = _unit(t - 90)
        phi0, sgn = t + 90, -1
    centre = (start[0] + arc.radius * cx, start[1] + arc.radius * cy)
    delta_deg = math.degrees(arc.delta)
    n = max(2, math.ceil(delta_deg / ARC_STEP_DEG))
    pts = []
    for k in range(1, n + 1):
        px, py = _unit(phi0 + sgn * delta_deg * k / n)
        pts.append((centre[0] + arc.radius * px, centre[1] + arc.radius * py))
    return pts


# --------------------------------------------------------- closure solver --

def _solve_closure(calls, heading0, flags: list[str]) -> dict[int, dict[str, float]]:
    """Solve up to two unknown scalars among `calls` so the traverse closes.

    Returns {call_index: {"dist_ft": ..., "azimuth_deg": ...}}; empty if nothing to solve
    or the problem cannot be solved (reason appended to `flags`).
    """
    sx = sy = 0.0
    heading = heading0
    unknown = []  # dicts: i, az (or None), dist (or None)
    for i, c in enumerate(calls):
        try:
            st = _step(c, heading, {}, [])
            sx += st.dx
            sy += st.dy
            heading = st.heading_out
        except _Unwalkable as e:
            if e.reason != "unknown_line":
                flags.append(f"cannot_solve:{e.reason}")
                return {}
            az = azimuth_of(c.bearing) if c.bearing is not None else None
            unknown.append({"i": i, "az": az, "dist": c.dist_ft})
            heading = None
    if not unknown:
        return {}
    n = sum((u["az"] is None) + (u["dist"] is None) for u in unknown)
    if n > 2:
        flags.append(f"underdetermined:{n}_unknowns")
        return {}
    wx, wy = -sx, -sy  # what the unknown calls must sum to
    W = math.hypot(wx, wy)

    def fail(reason):
        flags.append(f"cannot_solve:{reason}")
        return {}

    if len(unknown) == 1:
        u = unknown[0]
        i = u["i"]
        if u["az"] is None and u["dist"] is None:  # closing line
            if W < EPS:
                return fail("zero_length_closing_line")
            return {i: {"dist_ft": W, "azimuth_deg": _az_of_vector(wx, wy)}}
        if u["dist"] is None:  # distance only
            ux, uy = _unit(u["az"])
            d = wx * ux + wy * uy
            if d <= EPS:
                return fail("negative_distance")
            return {i: {"dist_ft": d}}
        if W < EPS:  # bearing only
            return fail("zero_closing_vector")
        return {i: {"azimuth_deg": _az_of_vector(wx, wy)}}

    a, b = unknown
    a_dist, b_dist = a["dist"] is None, b["dist"] is None

    if a_dist and b_dist:  # two distances, bearings known
        u1, u2 = _unit(a["az"]), _unit(b["az"])
        det = u1[0] * u2[1] - u1[1] * u2[0]
        if abs(det) < 1e-9:
            return fail("parallel_unknown_directions")
        d1 = (wx * u2[1] - wy * u2[0]) / det
        d2 = (u1[0] * wy - u1[1] * wx) / det
        if d1 <= EPS or d2 <= EPS:
            return fail("negative_distance")
        return {a["i"]: {"dist_ft": d1}, b["i"]: {"dist_ft": d2}}

    if a_dist != b_dist:  # one distance, one bearing
        dc, bc = (a, b) if a_dist else (b, a)
        u1 = _unit(dc["az"])
        L2 = bc["dist"]
        bq = wx * u1[0] + wy * u1[1]
        disc = bq * bq - (W * W - L2 * L2)
        if disc < -1e-6:
            return fail("no_solution")
        root = math.sqrt(max(disc, 0.0))
        roots = [r for r in (bq + root, bq - root) if r > EPS]
        if not roots:
            return fail("negative_distance")
        if len(roots) == 2 and root > 1e-6:
            flags.append("ambiguous_solution")
        d = max(roots)
        rx, ry = wx - d * u1[0], wy - d * u1[1]
        return {dc["i"]: {"dist_ft": d}, bc["i"]: {"azimuth_deg": _az_of_vector(rx, ry)}}

    # two bearings, distances known
    L1, L2 = a["dist"], b["dist"]
    if W < EPS or W > L1 + L2 + 1e-6 or W < abs(L1 - L2) - 1e-6:
        return fail("no_solution")
    along = (L1 * L1 - L2 * L2 + W * W) / (2 * W)
    h = math.sqrt(max(L1 * L1 - along * along, 0.0))
    ex, ey = wx / W, wy / W
    if h > 1e-6:
        flags.append("ambiguous_solution")
    v1 = (along * ex - h * ey, along * ey + h * ex)
    v2 = (wx - v1[0], wy - v1[1])
    return {a["i"]: {"azimuth_deg": _az_of_vector(*v1)}, b["i"]: {"azimuth_deg": _az_of_vector(*v2)}}


# ------------------------------------------------------------------ walk --

@dataclass
class TraverseResult:
    pob: Optional[tuple[float, float]]
    corners: list[tuple[float, float]]  # POB, then each parcel call's end point
    points: list[tuple[float, float]]  # corners with arcs densified
    perimeter_ft: Optional[float]
    area_sqft: Optional[float]
    report: TraverseReport
    flags: list[str] = field(default_factory=list)

    @property
    def area_acres(self) -> Optional[float]:
        return None if self.area_sqft is None else self.area_sqft / SQFT_PER_ACRE

    @property
    def complete(self) -> bool:
        return self.area_sqft is not None

    def polygon_wkt(self) -> Optional[str]:
        if not self.complete:
            return None
        ring = [*self.points, self.points[0]] if self.points[0] != self.points[-1] else self.points
        return "POLYGON((" + ", ".join(f"{x:.4f} {y:.4f}" for x, y in ring) + "))"


def _shoelace(pts: list[tuple[float, float]]) -> float:
    s = 0.0
    for (x1, y1), (x2, y2) in zip(pts, [*pts[1:], pts[0]]):
        s += x1 * y2 - x2 * y1
    return abs(s) / 2


def walk_traverse(node: TraverseNode, closure_tol_ratio: float = 1000.0) -> TraverseResult:
    flags: list[str] = []
    reports: list[CallReport] = []
    origin = (node.start.x_ft, node.start.y_ft) if isinstance(node.start, LocalStart) else (0.0, 0.0)

    def finish(pob, corners, points, perim, area, misclosure=None, ratio=None):
        return TraverseResult(
            pob, corners, points, perim, area,
            TraverseReport(misclosure_ft=misclosure, misclosure_ratio=ratio, calls=reports), flags,
        )

    # --- POC calls: placement only, no closure to solve unknowns against
    pos, heading = origin, None
    for i, c in enumerate(node.poc_calls):
        cf: list[str] = []
        try:
            st = _step(c, heading, {}, cf)
        except _Unwalkable as e:
            cf.append(f"unwalkable:{e.reason}")
            flags.append(f"poc_call_{i}:{e.reason}")
            reports.append(CallReport(index=i, role="poc", cls=c.cls, flags=cf))
            reports.extend(
                CallReport(index=j, role="area", cls=cc.cls) for j, cc in enumerate(node.calls)
            )
            return finish(None, [], [], None, None)
        reports.append(CallReport(index=i, role="poc", cls=c.cls, flags=cf))
        pos = (pos[0] + st.dx, pos[1] + st.dy)
        heading = st.heading_out
    pob = pos

    # --- parcel calls: solve unknowns from closure, then walk
    fill_by_call: dict[int, dict[str, float]] = {}
    if node.closes:
        fill_by_call = _solve_closure(node.calls, heading, flags)
    else:
        if any(isinstance(c, LineCall) and (c.bearing is None or c.dist_ft is None) for c in node.calls):
            flags.append("cannot_solve:open_traverse_with_unknowns")

    corners = [pob]
    points = [pob]
    perimeter = 0.0
    complete = True
    pos = pob
    for i, c in enumerate(node.calls):
        cf = []
        fill = fill_by_call.get(i, {})
        try:
            st = _step(c, heading, fill, cf)
        except _Unwalkable as e:
            cf.append(f"unwalkable:{e.reason}")
            flags.append(f"call_{i}:{e.reason}")
            reports.append(CallReport(index=i, role="area", cls=c.cls, flags=cf))
            reports.extend(
                CallReport(index=j, role="area", cls=cc.cls) for j, cc in enumerate(node.calls[i + 1:], i + 1)
            )
            complete = False
            break
        solved = {k: round(v, 4) for k, v in fill.items()}
        reports.append(CallReport(index=i, role="area", cls=c.cls, solved=solved, flags=cf))
        if st.arc is not None:
            points.extend(_arc_points(pos, st.arc))
        end = (pos[0] + st.dx, pos[1] + st.dy)
        if st.arc is None:
            points.append(end)
        else:
            points[-1] = end  # snap densified arc end to the exact chord end
        corners.append(end)
        perimeter += st.length
        pos, heading = end, st.heading_out

    if not complete:
        return finish(pob, corners, points, None, None)

    if not node.closes:
        return finish(pob, corners, points, perimeter, None)

    misclosure = math.hypot(pos[0] - pob[0], pos[1] - pob[1])
    ratio = perimeter / misclosure if misclosure > EPS else None
    if ratio is not None and ratio < closure_tol_ratio:
        flags.append("poor_closure")
    ring = points[:-1] if misclosure < EPS else points
    return finish(pob, corners, points, perimeter, _shoelace(ring), misclosure, ratio)
