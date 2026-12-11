"""Evaluate a whole Gunter Description into shapely geometry in one State Plane zone (metres).

Gunter keeps the schema and the traverse walk and never sees section geometry. Here each node
becomes a Tract (polygon plus named corners):

    traverse    walk_traverse, then placed on its PLSS tie (place.py)
    aliquot     cut from the section, or from a government lot fetched from BLM (aliquot.py)
    strip       cut from its `of` tract by width or by area
    union       inclusion
    difference  exception

The first section fetched fixes the zone; every later section is projected into it, so a
description that spans a zone line still lands in one CRS.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from shapely.geometry import Polygon
from shapely.ops import unary_union

from gunter.schema import (
    AliquotNode, Description, DifferenceNode, Section, StripNode, TraverseNode, UnionNode,
)
from gunter.traverse import TraverseResult, walk_traverse

from . import aliquot as A
from .place import Unsupported, is_irregular, place_traverse, rings_polygon, section_corners, section_polygon
from ._http import ServiceError
from .plss import PlacedSection, PlssError, PlssSection, SecondDivision, fetch_second_divisions, fetch_section
from .zones import SpcsZone, ZoneNotFound


class EvaluationError(ValueError):
    pass


@dataclass
class Evaluation:
    geom: object  # shapely Polygon or MultiPolygon, zone metres
    zone: SpcsZone
    flags: list[str] = field(default_factory=list)
    sections: list[str] = field(default_factory=list)  # "27-60N-4W"
    traverses: list[TraverseResult] = field(default_factory=list)
    checks: list[dict] = field(default_factory=list)  # agreement with BLM quarter-quarters
    section_geom: object = None  # union of every section fetched, zone metres
    rotations: list[float] = field(default_factory=list)  # one per placed traverse

    @property
    def crs(self):
        return self.zone.crs

    @property
    def area_acres(self) -> float:
        return self.geom.area / A.SQM_PER_ACRE

    @property
    def pct_inside_sections(self) -> Optional[float]:
        if self.section_geom is None or self.geom.area == 0:
            return None
        return 100.0 * self.geom.intersection(self.section_geom).area / self.geom.area


def _key(s: Section) -> tuple:
    return s.twp, s.rng, s.sec, s.state, s.mer


def _label(s: Section) -> str:
    return f"{s.sec}-{s.twp}-{s.rng}"


class Evaluator:
    def __init__(self, fetch: Callable = fetch_section, fetch_divisions: Callable = fetch_second_divisions,
                 check_blm: bool = True):
        self.fetch, self.fetch_divisions, self.check_blm = fetch, fetch_divisions, check_blm
        self.zone: Optional[SpcsZone] = None
        self._sections: dict[tuple, tuple[PlssSection, PlacedSection]] = {}
        self._divisions: dict[tuple, list[SecondDivision]] = {}
        self.flags: list[str] = []
        self.traverses: list[TraverseResult] = []
        self.checks: list[dict] = []
        self.used: list[str] = []
        self.rotations: list[float] = []

    # ------------------------------------------------------------ sources --
    def section(self, s: Section) -> tuple[PlssSection, PlacedSection]:
        k = _key(s)
        if k not in self._sections:
            try:
                plss = self.fetch(s.twp, s.rng, s.sec, s.state, s.mer)
                placed = plss.project(self.zone)
            except (PlssError, ServiceError, ZoneNotFound) as e:
                raise EvaluationError(f"section {_label(s)}: {e}") from e
            self.zone = self.zone or placed.zone
            self._sections[k] = plss, placed
            self.used.append(_label(s))
            self.flags.extend(f"section {_label(s)}: {f}" for f in plss.flags)
        return self._sections[k]

    def divisions(self, s: Section) -> list[SecondDivision]:
        k = _key(s)
        if k not in self._divisions:
            plss, _ = self.section(s)
            try:
                self._divisions[k] = self.fetch_divisions(plss.township.plssid, s.sec)
            except Exception as e:  # the check is optional; a lot lookup reports its own failure
                self.flags.append(f"blm second divisions unavailable for {_label(s)}: {e}")
                self._divisions[k] = []
        return self._divisions[k]

    def section_tract(self, s: Section) -> A.Tract:
        _, placed = self.section(s)
        geom = section_polygon(placed)
        flags = ["irregular_section:aliquot_on_estimated_corners"] if is_irregular(geom) else []
        return A.section_tract(geom, section_corners(placed), s.sec, flags)

    # -------------------------------------------------------------- nodes --
    def node(self, n) -> A.Tract:
        try:
            if isinstance(n, TraverseNode):
                return self._traverse(n)
            if isinstance(n, AliquotNode):
                return self._aliquot(n)
            if isinstance(n, StripNode):
                base = self.node(n.of)
                if n.width_ft is not None:
                    return A.strip(base, n.side, width_m=n.width_ft * A.FT_TO_M)
                return A.strip(base, n.side, area_m2=n.area_acres * A.SQM_PER_ACRE)
            if isinstance(n, UnionNode):
                parts = [self.node(i) for i in n.items]
                return A.union(parts)
            if isinstance(n, DifferenceNode):
                base = self.node(n.base)
                subs = [self.node(i) for i in n.subtract]
                for i, sub in enumerate(subs):
                    if not sub.geom.intersects(base.geom) or sub.geom.intersection(base.geom).area < 1.0:
                        self.flags.append(f"exception {i} lies outside the base tract")
                return A.difference(base, subs)
        except A.AliquotError as e:
            raise EvaluationError(f"{n.op}: {e}") from e
        raise EvaluationError(f"unknown node {n!r}")

    def _traverse(self, n: TraverseNode) -> A.Tract:
        walked = walk_traverse(n)
        if not walked.complete:
            raise EvaluationError(f"traverse did not complete: {walked.flags or 'open traverse'}")
        if n.start.ref != "plss_corner":
            raise EvaluationError("traverse has no PLSS tie")
        _, placed = self.section(n.start.section)

        def section_for(sec: int) -> PlacedSection:  # a line of a neighbouring section, same township
            return self.section(n.start.section.model_copy(update={"sec": sec}))[1]

        try:
            pl = place_traverse(n.start, walked.points, placed, node=n, walked=walked, section_for=section_for)
        except Unsupported as e:
            raise EvaluationError(str(e)) from e
        self.traverses.append(walked)
        self.rotations.append(pl.rotation_deg)
        # drop the arrival back at the POB, or the closing gap becomes a sliver that makes the polygon invalid
        ring = pl.points[:-1] if len(pl.points) > 3 else pl.points
        geom = Polygon(ring)
        flags = [*walked.flags, *pl.flags]
        if not geom.is_valid:
            flags.append("traverse_self_intersects:repaired")
        return A.free_tract(geom, pl.rotation_deg, flags)

    def _aliquot(self, n: AliquotNode) -> A.Tract:
        if n.govt_lot is None:
            t = self.section_tract(n.section)
        else:
            lots = [d for d in self.divisions(n.section) if d.kind == "L" and d.label == str(n.govt_lot)]
            if not lots:
                raise EvaluationError(f"government lot {n.govt_lot} of {_label(n.section)} is not in the BLM data")
            geom = unary_union([rings_polygon(d.project(self.zone)) for d in lots])
            sec = self.section_tract(n.section)
            t = A.free_tract(geom, A.frame_rotation_deg(sec.corners), ["govt_lot_from_blm"])
        t = A.resolve_path(t, n.path)
        if self.check_blm and n.govt_lot is None:
            self._check(n, t)
        return t

    def _check(self, n: AliquotNode, t: A.Tract) -> None:
        labels = A.qq_labels(n.path)
        if not labels:
            return
        have = {d.label: d for d in self.divisions(n.section) if d.kind == "A"}
        row = {"section": _label(n.section), "path": "/".join(n.path), "qq": len(labels)}
        if not all(l in have for l in labels):
            row["result"] = "no BLM reference (quarter-quarters missing or lotted)"
        else:
            ref = unary_union([rings_polygon(have[l].project(self.zone)) for l in labels])
            row.update(result="ok", iou=t.geom.intersection(ref).area / t.geom.union(ref).area,
                       hausdorff_m=t.geom.hausdorff_distance(ref))
        self.checks.append(row)


def evaluate(desc: Description, **kw) -> Evaluation:
    ev = Evaluator(**kw)
    t = ev.node(desc.root)
    if t.geom.is_empty:
        raise EvaluationError("empty result")
    flags = list(dict.fromkeys([*ev.flags, *t.flags]))
    sections = unary_union([section_polygon(p) for _, p in ev._sections.values()])
    return Evaluation(t.geom, ev.zone, flags, ev.used, ev.traverses, ev.checks, sections, ev.rotations)
