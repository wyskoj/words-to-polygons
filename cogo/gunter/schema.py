"""Gunter input/output contract.

Gunter executes a tree of five node types and never sees text:

    traverse   walk bearings/distances from a start tie (POC calls first, then the parcel calls)
    aliquot    a PLSS division path (and optional government lot) of a section
    strip      a side strip of another node, by width or by area
    union      combine nodes (inclusions)
    difference base minus one or more nodes (exceptions)

Scrivener is responsible for producing this structure from NER spans.
All lengths are feet; all angles are integer degrees/minutes with float seconds.
"""
from __future__ import annotations

from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, model_validator

SCHEMA_VERSION = "0.1"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- angles --

class DMS(_Model):
    """A plain angle (curve delta). 0-360 degrees."""
    d: int = Field(ge=0, le=360)
    m: int = Field(default=0, ge=0, le=59)
    s: float = Field(default=0.0, ge=0, lt=60)


class QuadrantBearing(_Model):
    """N 89°20'30\" W  ->  quad="NW", d=89, m=20, s=30."""
    kind: Literal["quadrant"] = "quadrant"
    quad: Literal["NE", "NW", "SE", "SW"]
    d: int = Field(ge=0, le=90)
    m: int = Field(default=0, ge=0, le=59)
    s: float = Field(default=0.0, ge=0, lt=60)

    @model_validator(mode="after")
    def _ninety_is_exact(self):
        if self.d == 90 and (self.m or self.s):
            raise ValueError("a quadrant bearing cannot exceed 90°00'00\"")
        return self


class CardinalBearing(_Model):
    """Direction word with no numeric angle ("thence East", "Northwesterly")."""
    kind: Literal["cardinal"] = "cardinal"
    dir: Literal["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


Bearing = Annotated[Union[QuadrantBearing, CardinalBearing], Field(discriminator="kind")]


# ----------------------------------------------------------------- calls --

CallClass = Literal[1, 2, 3]


class SectionLine(_Model):
    """A side of a PLSS section that a call names: "along the North line of said Section 3",
    "to the East line of Section 10". Gunter ignores it; placement uses it to hold the measured line
    (basis of bearings) and to end a call on the line (a monument wins over a distance)."""
    side: Literal["N", "S", "E", "W"]
    sec: Optional[int] = Field(default=None, ge=1, le=36)  # None: the section the traverse starts in


class LineCall(_Model):
    """Straight course. A null bearing or distance is an unknown (Class II)."""
    type: Literal["line"] = "line"
    bearing: Optional[Bearing] = None
    dist_ft: Optional[PositiveFloat] = None
    cls: CallClass = 1
    text: Optional[str] = None  # source phrase, for diagnostics only
    along: Optional[SectionLine] = None    # the course runs on this section line
    to_line: Optional[SectionLine] = None  # the course ends on this section line

    @model_validator(mode="after")
    def _class_1_is_fully_specified(self):
        if self.cls == 1 and (not isinstance(self.bearing, QuadrantBearing) or self.dist_ft is None):
            raise ValueError("a Class I line needs a quadrant bearing and a distance")
        return self


class CurveCall(_Model):
    """Circular arc. Give any two of radius/delta/arc/chord, plus an orientation."""
    type: Literal["curve"] = "curve"
    dir: Literal["left", "right"]  # turn direction in the direction of travel
    radius_ft: Optional[PositiveFloat] = None
    delta: Optional[DMS] = None
    arc_ft: Optional[PositiveFloat] = None
    chord_ft: Optional[PositiveFloat] = None
    chord_bearing: Optional[Bearing] = None
    tangent_bearing: Optional[QuadrantBearing] = None  # bearing of the tangent at the curve start
    tangent_to_previous: bool = False  # curve starts tangent to the previous call
    cls: CallClass = 1
    text: Optional[str] = None

    @model_validator(mode="after")
    def _class_1_is_determinate(self):
        if self.cls != 1:
            return self
        known = sum(v is not None for v in (self.radius_ft, self.delta, self.arc_ft, self.chord_ft))
        if known < 2:
            raise ValueError("a Class I curve needs at least two of radius, delta, arc, chord")
        oriented = (
            isinstance(self.chord_bearing, QuadrantBearing)
            or self.tangent_bearing is not None
            or self.tangent_to_previous
        )
        if not oriented:
            raise ValueError("a Class I curve needs chord_bearing, tangent_bearing, or tangent_to_previous")
        return self


class UnresolvedCall(_Model):
    """Call that needs external data (plat, ROW, lot lines). Always Class III."""
    type: Literal["unresolved"] = "unresolved"
    cls: Literal[3] = 3
    text: str


Call = Annotated[Union[LineCall, CurveCall, UnresolvedCall], Field(discriminator="type")]


# ---------------------------------------------------------------- starts --

class Section(_Model):
    twp: str = Field(pattern=r"^\d{1,3}[NS]$")  # three digits: North Dakota reaches T163N
    rng: str = Field(pattern=r"^\d{1,3}[EW]$")
    sec: int = Field(ge=1, le=36)
    mer: Optional[str] = None
    state: Optional[str] = Field(default=None, pattern=r"^[A-Z]{2}$")  # township/range alone is not unique


class AcreStep(_Model):
    """'the West 5 acres of ...': an acreage-defined portion, cut from `side`."""
    acres: PositiveFloat
    side: Literal["N", "S", "E", "W"]


Division = Literal["N2", "S2", "E2", "W2", "NE", "NW", "SE", "SW"]
AliquotStep = Union[Division, AcreStep]


class PlssCornerStart(_Model):
    """Start tie at a PLSS corner. `path` (outermost first) makes it a corner of a sub-division."""
    ref: Literal["plss_corner"] = "plss_corner"
    section: Section
    corner: Literal["NE", "NW", "SE", "SW", "N", "S", "E", "W", "C"]  # N/S/E/W = quarter corners, C = center
    path: list[AliquotStep] = []


class LocalStart(_Model):
    """Unreferenced local coordinates (unit tests, descriptions with no PLSS tie)."""
    ref: Literal["local"] = "local"
    x_ft: float = 0.0
    y_ft: float = 0.0


Start = Annotated[Union[PlssCornerStart, LocalStart], Field(discriminator="ref")]


# ----------------------------------------------------------------- nodes --

class TraverseNode(_Model):
    """`poc_calls` get you from the start tie to the POB and are not part of the parcel.
    `calls` form the parcel. If `closes` is true the last call arrives back at the POB."""
    op: Literal["traverse"] = "traverse"
    start: Start
    poc_calls: list[Call] = []
    calls: list[Call] = Field(min_length=1)
    closes: bool = True


class AliquotNode(_Model):
    """Section, optionally narrowed to a government lot, then divided by `path` (outermost first)."""
    op: Literal["aliquot"] = "aliquot"
    section: Section
    govt_lot: Optional[int] = Field(default=None, ge=1)
    path: list[AliquotStep] = []


class StripNode(_Model):
    """A strip along `side` of `of`, by fixed width or by area (offset adjusted until area matches)."""
    op: Literal["strip"] = "strip"
    of: Node
    side: Literal["N", "S", "E", "W"]
    width_ft: Optional[PositiveFloat] = None
    area_acres: Optional[PositiveFloat] = None

    @model_validator(mode="after")
    def _exactly_one_size(self):
        if (self.width_ft is None) == (self.area_acres is None):
            raise ValueError("give exactly one of width_ft or area_acres")
        return self


class UnionNode(_Model):
    op: Literal["union"] = "union"
    items: list[Node] = Field(min_length=2)


class DifferenceNode(_Model):
    op: Literal["difference"] = "difference"
    base: Node
    subtract: list[Node] = Field(min_length=1)


Node = Annotated[
    Union[TraverseNode, AliquotNode, StripNode, UnionNode, DifferenceNode],
    Field(discriminator="op"),
]

for _m in (StripNode, UnionNode, DifferenceNode):
    _m.model_rebuild()


# ----------------------------------------------------------- description --

def worst_class(node) -> int:
    """A description inherits the worst class of any call in it."""
    if isinstance(node, TraverseNode):
        return max(c.cls for c in [*node.poc_calls, *node.calls])
    if isinstance(node, AliquotNode):
        return 1
    if isinstance(node, StripNode):
        return worst_class(node.of)
    if isinstance(node, UnionNode):
        return max(worst_class(n) for n in node.items)
    if isinstance(node, DifferenceNode):
        return max(worst_class(n) for n in [node.base, *node.subtract])
    raise TypeError(node)


class Description(_Model):
    version: Literal["0.1"] = SCHEMA_VERSION
    id: str
    text: Optional[str] = None
    root: Node

    @property
    def cls(self) -> int:
        return worst_class(self.root)


# ---------------------------------------------------------------- output --

class CallReport(_Model):
    index: int
    role: Literal["poc", "area"]
    cls: CallClass
    solved: dict[str, float] = {}  # unknowns recovered from closure, e.g. {"dist_ft": 64.07}
    flags: list[str] = []


class TraverseReport(_Model):
    misclosure_ft: Optional[float] = None
    misclosure_ratio: Optional[float] = None  # perimeter / misclosure ("1 in N")
    calls: list[CallReport] = []


class Result(_Model):
    description_id: str
    cls: CallClass
    crs: Optional[str] = None
    geometry_wkt: Optional[str] = None
    area_acres: Optional[float] = None
    traverses: list[TraverseReport] = []
    flags: list[str] = []
