"""Spans to a Gunter Description.

The main clause is a metes-and-bounds traverse (line calls) when it has THENCE calls, otherwise one
or more aliquot parts or government lots (aliquot.py). EXCEPTION clauses become a difference and
INCLUSION clauses a union when they can be computed (a strip, an aliquot part or a traverse).

Input spans are the nested, hand-tagged labels (container spans such as POC, POB, TO_REF,
ALONG_REF and PLSS_CORNER enclose finer ones). Anything outside that (curves, meanders, clauses
that need more than the text, extra tracts) is reported in `warnings` and left out of the geometry.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

from gunter.schema import (
    Description, DifferenceNode, LineCall, LocalStart, PlssCornerStart, Section, TraverseNode, UnionNode,
    UnresolvedCall,
)

import re

from gunter.schema import SectionLine

from . import parse
from .sectionline import parse_section_line
from .states import state_abbr
from .units import to_feet

CONTAINERS = {"POC", "POB", "TO_REF", "ALONG_REF", "PLSS_CORNER", "EXCEPTION", "INCLUSION", "NON_DESCRIPTION"}
# Clauses that end the parcel traverse. NON_DESCRIPTION (footnotes, page stamps) interrupts but does not end it.
ENDS_TRAVERSE = {"INCLUSION", "EXCEPTION"}
CURVE_LABELS = {"RADIUS", "CENTRAL_ANGLE", "ARC_LENGTH", "CHORD_BEARING", "CHORD_LENGTH",
                "TANGENT_BEARING", "CURVE_TYPE", "CURVE_DIRECTION"}


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    label: str
    text: str

    def contains(self, o: "Span") -> bool:
        return self.start <= o.start and o.end <= self.end and (self.start, self.end) != (o.start, o.end)


@dataclass
class ScrivenerResult:
    description: Optional[Description]
    warnings: list[str] = field(default_factory=list)
    tied: bool = True  # False when the start could not be tied to a PLSS corner (local coordinates)


def spans_from_labels(text: str, labels: Iterable) -> list[Span]:
    """Master-file labels [start, end, label] to Spans, with stray edge whitespace trimmed."""
    out = []
    for s, e, lab in labels:
        raw = text[s:e]
        s += len(raw) - len(raw.lstrip())
        e -= len(raw) - len(raw.rstrip())
        out.append(Span(s, e, lab, text[s:e]))
    return sorted(out, key=lambda x: (x.start, -x.end))


def _parent_labels(sp: Span, spans: list[Span]) -> set[str]:
    return {o.label for o in spans if o.label in CONTAINERS and o.contains(sp)}


def _read_start(text: str, spans: list[Span], first_thence: int, default_section: Optional[Section],
                warnings: list[str]):
    corners = [s for s in spans if s.label == "PLSS_CORNER"]
    if corners:
        corner_text, origin = corners[0].text, corners[0].start
        region = text[origin:first_thence]
    else:
        # Some records leave the corner untagged and only mark the opening POC.
        pocs = [s for s in spans if s.label == "POC" and s.start < first_thence]
        if not pocs:
            warnings.append("no PLSS_CORNER or POC span; cannot tie the traverse")
            return None
        origin = pocs[0].start
        region = text[origin:first_thence]
        corner_text = region[: region.lower().find("corner") + 6] if "corner" in region.lower() else region
        warnings.append("PLSS_CORNER not tagged; corner read from the opening POC text")
    # Township, range and meridian often sit outside the PLSS_CORNER span, so read the opening clause.
    scope = [s for s in spans if origin <= s.start < first_thence]

    ref = parse.parse_corner_ref(region)
    if ref.corner is None:
        warnings.append(f"cannot tell which corner: {corner_text!r}")
        return None
    if ref.issue:
        warnings.append(f"{ref.issue}: {corner_text!r}")
        return None

    if not ref.names_section and not ref.path and any(
            a.label == "ALIQUOT_PART" and 0 <= origin - a.end <= 200 for a in spans):
        # "in the SW 1/4 of the NW 1/4 ... Commencing 200 FT North of the Southwest Corner": the corner
        # most likely belongs to that aliquot part, which would need a path the text does not give.
        warnings.append(f"bare corner right after an aliquot part is ambiguous: {corner_text!r}")
        return None

    earlier = []  # which parts had to come from before the corner phrase

    def find(label, parser):
        """Parsed value from the corner phrase, else from the nearest span before it ("said Section 7"
        usually refers back to a section/township/range given earlier in the text)."""
        for s in scope:  # a span may stop short of 'West', so read on to the end of the opening clause
            if s.label == label and (v := parser(s.text if label in ("MERIDIAN", "STATE") else text[s.start:first_thence])) is not None:
                return v
        for s in reversed([s for s in spans if s.label == label and s.end <= origin]):
            if (v := parser(s.text if label in ("MERIDIAN", "STATE") else text[s.start:min(origin, s.end + 25)])) is not None:
                earlier.append(label.lower())
                return v
        return None

    sec = find("SECTION", parse.parse_section)
    twp = find("TOWNSHIP", parse.parse_township)
    rng = find("RANGE", parse.parse_range)
    mer = find("MERIDIAN", lambda t: t.strip() or None)
    state = find("STATE", state_abbr)
    if None in (sec, twp, rng):
        if default_section is None:
            warnings.append(f"incomplete section/township/range in {corner_text!r} and no default section")
            return None
        section = default_section if default_section.state or not state else default_section.model_copy(
            update={"state": state})
    else:
        try:
            section = Section(twp=twp, rng=rng, sec=sec, mer=parse.parse_meridian(mer) if mer else None,
                              state=state)
        except ValueError as e:
            warnings.append(f"invalid section/township/range in {corner_text!r}: {e.errors()[0]['msg']}")
            return None
    if earlier:
        warnings.append(f"{', '.join(sorted(set(earlier)))} taken from earlier in the text; check it is the same land")
    return PlssCornerStart(section=section, corner=ref.corner, path=ref.path)


def _adjacent(text: str, a_end: int, b_start: int) -> bool:
    return all(not c.isalnum() for c in text[a_end:b_start])


_REF_FILLER = re.compile(r"[\s,;]*(?:(?:of|the|said|aforesaid|in)\b[\s,;]*)*$", re.I)
_REF_OPEN = re.compile(r"\b(?:of|the|said|aforesaid|line)\W*$", re.I)


_REF_OBJECTS = {"SECTION", "ALIQUOT_PART", "GOVT_LOT", "LOT", "BLOCK", "TRACT", "ADDITION", "SUBDIVISION", "ADJOINER",
                "RIGHT_OF_WAY", "EASEMENT", "WATER_FEATURE", "MONUMENT"}


def _ref_text(text: str, ref: Span, spans: list[Span]) -> str:
    """Text of an ALONG_REF/TO_REF, taking in the object (section, aliquot part, lot, road...) that follows
    it when flattening left that outside ("along the North line of said" + SECTION "Section 3"), so nested and
    flattened labels read the same."""
    end, last = ref.end, ref.label
    while True:
        so_far = text[ref.start:end]
        nxt = next((s for s in sorted(spans, key=lambda x: x.start)
                    if s.start >= end and s.label in _REF_OBJECTS
                    and _REF_FILLER.match(text[end:s.start])), None)
        if nxt is None:
            break
        after_aliquot = last == "ALIQUOT_PART" and "of" in text[end:nxt.start].lower().split()
        if not (_REF_OPEN.search(so_far) or after_aliquot):
            break
        end, last = nxt.end, nxt.label
    return text[ref.start:end]


_ANTECEDENT = re.compile(r"\b(north|south|east|west)(?:erly|ern)?\s+(?:section\s+)?line\s+of\s+"
                         r"(?:(?:said|the|aforesaid)\s+)?(?:section|sec\b\.?)\s*(\d{1,2})?", re.I)


def _section_lines(text: str, top: list[Span], spans: list[Span]) -> tuple[Optional[SectionLine], Optional[SectionLine]]:
    """(along, to_line) for one call from its own top-level ALONG_REF and TO_REF spans."""
    along = to_line = None
    for ref in top:
        if ref.label not in ("ALONG_REF", "TO_REF"):
            continue
        # A measurement inside the reference is an offset ("33 feet south of the North line"), not the line.
        if any(s.label in ("DISTANCE", "UNIT") and ref.contains(s) for s in spans):
            continue
        hit = parse_section_line(_ref_text(text, ref, spans))
        if hit is None:
            continue
        side, sec, explicit = hit
        if not explicit:
            # "along said East line": only a section line when a section line of that side was just named.
            ante = _ANTECEDENT.findall(text[max(0, ref.start - 300):ref.start])
            ante = [a for a in ante if a[0][0].upper() == side]
            if not ante:
                continue
            sec = int(ante[-1][1]) if ante[-1][1] else None
        line = SectionLine(side=side, sec=sec)
        if ref.label == "ALONG_REF" and along is None:
            along = line
        elif ref.label == "TO_REF" and to_line is None:
            to_line = line
    return along, to_line


def _read_call(text: str, seg: Span, spans: list[Span], idx: int, warnings: list[str]):
    inside = [s for s in spans if s.start >= seg.start and s.end <= seg.end]
    where = f"call {idx}"
    phrase = text[seg.start:seg.end].strip()

    if any(s.label in CURVE_LABELS for s in inside):
        warnings.append(f"{where}: curve call not handled in this slice")
        return UnresolvedCall(text=phrase)
    for a in (s for s in inside if s.label == "ALONG_REF"):
        if "meander" in a.text.lower():
            warnings.append(f"{where}: meander call is indeterminate")
            return UnresolvedCall(text=phrase)
        if any(w.label == "WATER_FEATURE" and a.contains(w) for w in inside):
            warnings.append(f"{where}: runs along a water feature; stated bearing/distance used as a straight line")

    # Spans nested in ALONG_REF/TO_REF etc. are offsets or references, not the call's own course.
    top = [s for s in inside if not _parent_labels(s, spans)]
    bearing, cls = None, 1
    # The call's own direction is the first one stated; later ones are references ("...which bears N 52 W").
    dirs = sorted((s for s in top if s.label in ("BEARING", "BEARING_CARDINAL")), key=lambda s: s.start)
    if dirs and dirs[0].label == "BEARING":
        try:
            bearing = parse.parse_bearing(dirs[0].text)
        except (parse.ParseError, ValueError) as e:
            warnings.append(f"{where}: {e}; left unknown (Class II)")
            cls = 2
    elif dirs:
        try:
            bearing = parse.parse_cardinal(dirs[0].text)
        except (parse.ParseError, ValueError) as e:
            warnings.append(f"{where}: {e}")
        cls = 2
        warnings.append(f"{where}: direction-only call (Class II)")
    else:
        cls = 2
        warnings.append(f"{where}: no bearing")

    # Adjacent DISTANCE/UNIT pairs (no words between them) sum into one length: "100 feet 8 inches".
    # A later, separate distance is a reference ("300 feet east of the point of beginning"), not the course.
    dists = [s for s in top if s.label == "DISTANCE"]
    units = [s for s in top if s.label == "UNIT"]
    total, ok, last_end = 0.0, bool(dists), None
    for i, d in enumerate(dists):
        if last_end is not None and not _adjacent(text, last_end, d.start):
            warnings.append(f"{where}: extra distance {d.text!r} not adjacent to the course distance; ignored")
            continue
        nxt = dists[i + 1].start if i + 1 < len(dists) else seg.end
        u = next((u for u in units if d.end <= u.start < nxt), None)
        ft = to_feet(d.text, u.text) if u else None
        if ft is None:
            warnings.append(f"{where}: cannot normalize {d.text!r} {u.text if u else '(no unit)'!r}")
            ok = False
        else:
            total += ft
            last_end = u.end
    dist = total if ok and total > 0 else None
    if dist is None:
        cls = 2
        if not dists:
            warnings.append(f"{where}: no distance")

    if bearing is None and dist is None:
        return UnresolvedCall(text=phrase)
    along, to_line = _section_lines(text, top, spans)
    return LineCall(bearing=bearing, dist_ft=dist, cls=cls, text=phrase[:200], along=along, to_line=to_line)


def _split_course_list(text: str, seg: Span, spans: list[Span]) -> list[Span]:
    """Split one THENCE segment that lists several courses without repeating THENCE:
    "...the following calls: N 89 E 166.92 feet to a point; S 68 E 136.93 feet to a point".

    A new course starts at a top-level bearing that follows a course distance. Two bearings with no
    distance between them are fragments of one bearing (OCR breaks), so they stay together. A bare
    direction word only starts a course when a semicolon precedes it. The cut goes after the last
    semicolon before the new bearing, so the previous course keeps its terminus ("to a point;").
    """
    top = sorted((s for s in spans if seg.start <= s.start and s.end <= seg.end
                  and not _parent_labels(s, spans)), key=lambda s: s.start)
    dirs = [s for s in top if s.label in ("BEARING", "BEARING_CARDINAL")]
    if len(dirs) < 2:
        return [seg]
    cuts, prev = [], dirs[0]
    for d in dirs[1:]:
        measures = [s for s in top if s.label in ("DISTANCE", "UNIT") and prev.end <= s.start and s.end <= d.start]
        if not any(s.label == "DISTANCE" for s in measures):
            continue
        gap_from = max(s.end for s in measures)
        gap = text[gap_from:d.start]
        if d.label == "BEARING_CARDINAL" and ";" not in gap:
            continue
        cuts.append(gap_from + gap.rfind(";") + 1 if ";" in gap else d.start)
        prev = d
    edges = [seg.start, *cuts, seg.end]
    return [Span(a, b, "CALL", "") for a, b in zip(edges, edges[1:])]


def _reversed_tie(text: str, spans: list[Span], first_thence: int) -> tuple[list[Span], list[Span]]:
    """Tie courses written before the corner they start from, with no THENCE and no POC:
    "beginning at a point that is N00 21 31 W 973.50 feet and N88 52 27 W 1061.45 feet ... from the East 1/4
    corner of said Section 25; thence ...". The courses run from the corner to the POB, in the order written.
    Needs a top-level POB before the first THENCE, then numeric bearings, then a PLSS_CORNER.
    Returns the course segments and the spans to read them with (nested records lose their POB wrapper)."""
    if any(s.label == "POC" and s.start < first_thence for s in spans):
        return [], spans
    pobs = [s for s in spans if s.label == "POB" and s.end <= first_thence and not _parent_labels(s, spans)]
    if not pobs:
        return [], spans
    opening = min(pobs, key=lambda s: s.start)
    # Hand-tagged (nested) records wrap the whole opening, courses and corner included, in one POB span.
    # Drop that wrapper so the spans inside it count as top-level, as they are in flattened labels.
    spans = [s for s in spans if s is not opening] if any(opening.contains(s) for s in spans) else spans
    corner = next((s for s in spans if s.label == "PLSS_CORNER" and s.start >= opening.start
                   and s.end <= first_thence), None)
    if corner is None:
        return [], spans
    region = Span(opening.start, corner.start, "CALL", "")
    top = sorted((s for s in spans if region.start <= s.start and s.end <= region.end
                  and not _parent_labels(s, spans)), key=lambda s: s.start)
    if not any(s.label == "DISTANCE" for s in top):
        return [], spans
    pieces = _tie_courses(region, top)
    # A tie that is there but cannot be read must not be dropped: starting at the corner would misplace the
    # parcel by the length of the tie. None tells the caller to leave the traverse untied instead.
    return (pieces, spans) if pieces else (None, spans)


def _tie_courses(region: Span, top: list[Span]) -> Optional[list[Span]]:
    """Courses of a tie written before its corner, each one direction plus one distance, in either order:
    "N00 21 31 W 973.50 feet and N88 52 27 W 1061.45 feet", "9.06 chains West and South 27 degrees West
    22.43 chains". A bare direction word in a tie is a due direction (walked as such, Class II). Returns
    None when the courses do not pair up one direction to one distance."""
    groups: list[list[Span]] = []
    for s in top:
        if s.label not in ("BEARING", "BEARING_CARDINAL", "DISTANCE"):
            continue
        kind = "dir" if s.label != "DISTANCE" else "dist"
        cur = groups[-1] if groups else None
        if cur is None or any(("dir" if x.label != "DISTANCE" else "dist") == kind for x in cur):
            groups.append([s])
        else:
            cur.append(s)
    if not groups or any(len(g) != 2 for g in groups):
        return None
    edges = [region.start, *(g[0].start for g in groups[1:]), region.end]
    return [Span(a, b, "CALL", "") for a, b in zip(edges, edges[1:])]


def scrivene(text: str, spans: list[Span], rec_id: str,
             default_section: Optional[Section] = None) -> ScrivenerResult:
    from . import aliquot as al

    main_end, clauses = al.clause_regions(text, spans)
    if any(s.label == "THENCE" and s.start < main_end for s in spans):
        res = _scrivene_traverse(text, spans, rec_id, default_section)
        if res.description is None:
            return res
        base, warnings, tied = res.description.root, res.warnings, res.tied
    else:
        warnings = []
        base = al.build_aliquot_main(text, spans, main_end, default_section, warnings)
        if base is None:
            if not any(s.label == "THENCE" for s in spans):
                warnings.append("no THENCE spans and no aliquot part; nothing to build")
            return ScrivenerResult(None, warnings or ["nothing to build"], False)
        tied = True

    def traverse_in(lo: int, hi: int, section: Optional[Section]):
        """(node, None) or (None, reason) for a traverse inside a clause."""
        inner = [s for s in spans if lo <= s.start and s.end <= hi and s.label not in al.CLAUSE_LABELS]
        sub = _scrivene_traverse(text, inner, f"{rec_id}_clause", section)
        if sub.description is None:
            return None, sub.warnings[-1] if sub.warnings else "no description"
        if not sub.tied:
            return None, next((w for w in sub.warnings if "PLSS_CORNER" in w or "corner" in w), "no PLSS tie")
        return sub.description.root, None

    add, subtract = [], []
    prev_end = main_end
    if base.op == "traverse" and clauses:
        # Another description between the traverse's closing call and the first clause ("(2) East 125 feet
        # of that part of Tract 3 ..., less and except the East 20 feet thereof"): the clause is its, not ours.
        first_thence = min(s.start for s in spans if s.label == "THENCE")
        closing = min((s.end for s in spans if s.label == "CLOSURE" and s.start > first_thence), default=None)
        if closing is not None and al._top(spans, closing, clauses[0][1], (
                "ALIQUOT_PART", "GOVT_LOT", "LOT", "ADDITION", "TRACT", "SUBDIVISION", "DISTANCE", "THENCE")):
            warnings.append("multiple tracts: another description follows the traverse; its clauses are not applied")
            clauses = []
    for kind, lo, hi in clauses:
        if al._top(spans, prev_end, lo, ("ALIQUOT_PART", "GOVT_LOT", "LOT")) or (
                any(s.label == "THENCE" and prev_end <= s.start < lo for s in spans) and prev_end > main_end):
            warnings.append(f"multiple tracts: another description starts before offset {lo}; "
                            "building only the first and its own clauses")
            break
        prev_end = hi
        node = al.build_clause(kind, text, spans, lo, hi, base, default_section, warnings, traverse_in)
        if node is not None:
            (add if kind == "INCLUSION" else subtract).append(node)
    root = base
    if add:
        root = UnionNode(items=[root, *add])
    if subtract:
        root = DifferenceNode(base=root, subtract=subtract)
    return ScrivenerResult(Description(id=rec_id, text=text, root=root), warnings, tied)


_ON_LINE = re.compile(r"\bon\s+((?:(?!,|\bwhich\b|\bthat\b).)*)", re.I | re.S)


def _mark_tie_line(text: str, spans: list[Span], tie_spans: list[Span], first_thence: int,
                   poc_calls: list) -> None:
    """A tie written before its corner whose opening says the start is "on the North line of said Section 3":
    a single tie course runs along that line, and with several courses the last one ends on it."""
    pobs = [s for s in spans if s.label == "POB" and s.end <= first_thence and not _parent_labels(s, spans)]
    if not pobs or not poc_calls:
        return
    opening = min(pobs, key=lambda s: s.start)
    first = min((s for s in tie_spans if s.label in ("BEARING", "BEARING_CARDINAL", "DISTANCE")
                 and s.start >= opening.start and not _parent_labels(s, tie_spans)), key=lambda s: s.start,
                default=None)
    if first is None or (m := _ON_LINE.search(text[opening.start:first.start])) is None:
        return
    hit = parse_section_line("on " + m.group(1))
    if hit is None or not hit[2]:
        return
    line = SectionLine(side=hit[0], sec=hit[1])
    k = 0 if len(poc_calls) == 1 else len(poc_calls) - 1
    if isinstance(poc_calls[k], LineCall):
        poc_calls[k] = poc_calls[k].model_copy(update={"along" if len(poc_calls) == 1 else "to_line": line})


def _scrivene_traverse(text: str, spans: list[Span], rec_id: str,
                       default_section: Optional[Section] = None) -> ScrivenerResult:
    warnings: list[str] = []
    thences = sorted((s for s in spans if s.label == "THENCE"), key=lambda s: s.start)
    if not thences:
        return ScrivenerResult(None, ["no THENCE spans; nothing to build"])

    start = _read_start(text, spans, thences[0].start, default_section, warnings)
    tied = start is not None
    if start is None:
        # Keep the shape: the traverse still validates and closes in local coordinates.
        warnings.append("untied: built in local coordinates; needs a PLSS tie from context")
        start = LocalStart()

    # A POC after the first THENCE begins a second tract (e.g. a description repeated in the text).
    limit = len(text)
    later_poc = [s for s in spans if s.label == "POC" and s.start > thences[0].start]
    if later_poc:
        limit = min(s.start for s in later_poc)
        warnings.append(f"multiple tracts: building only the first (text before offset {limit})")
    cut_points = [s.start for s in spans if s.label in ENDS_TRAVERSE and not _parent_labels(s, spans)]
    closings = sorted(s.end for s in spans if s.label == "CLOSURE" and s.start > thences[0].start)
    if closings and closings[0] < limit:
        if any(t.start >= closings[0] for t in thences):
            warnings.append("text continues with more calls after CLOSURE (second tract?); ignored")
        limit = closings[0]

    thences = [t for t in thences if t.start < limit]
    segments = []
    for i, t in enumerate(thences):
        end = thences[i + 1].start if i + 1 < len(thences) else limit
        cuts = [p for p in cut_points if t.start < p < end]
        seg = Span(t.start, min([end, *cuts]), "CALL", "")
        pieces = _split_course_list(text, seg, spans)
        if len(pieces) > 1:
            warnings.append(f"split a list of {len(pieces)} courses with no THENCE between them")
        segments.extend(pieces)

    # The first top-level POB after the first THENCE, with a POC before it, is the arrival at the true POB.
    has_poc = any(s.label == "POC" and s.start < thences[0].start for s in spans)
    arrival = None
    if has_poc:
        for s in spans:
            if (s.label == "POB" and thences[0].start < s.start < limit
                    and not _parent_labels(s, spans)):
                arrival = next((i for i, g in enumerate(segments) if g.start <= s.start < g.end), None)
                break
    closure = any(s.label == "CLOSURE" and thences[0].start < s.start < limit for s in spans)

    calls = [_read_call(text, g, spans, i, warnings) for i, g in enumerate(segments)]
    # Tie courses only matter when there is a PLSS corner to walk them from.
    tie, tie_spans = _reversed_tie(text, spans, thences[0].start) if (tied and not has_poc) else ([], spans)
    poc_calls = [_read_call(text, g, tie_spans, f"(tie) {i}", warnings) for i, g in enumerate(tie)] if tie else []
    if tie is None or any(getattr(c, "bearing", None) is None or getattr(c, "dist_ft", None) is None
                          for c in poc_calls):
        # A tie that is there but cannot be walked ("542.85 FEET EÁST"): starting at the corner instead would
        # misplace the parcel by the length of the tie, so leave it untied.
        warnings.append("tie courses written before the corner could not be read; left untied rather than "
                        "starting at the corner")
        node = TraverseNode(start=LocalStart(), poc_calls=[], calls=calls, closes=closure)
        return ScrivenerResult(Description(id=rec_id, text=text, root=node), warnings, False)
    if tie:
        _mark_tie_line(text, spans, tie_spans, thences[0].start, poc_calls)
        area_calls = calls
        warnings.append(f"read {len(tie)} tie course(s) written before the corner as POC calls, in order from the corner")
    elif arrival is None:
        poc_calls, area_calls = [], calls
        if has_poc:
            warnings.append("POC present but no arrival POB found; treating all calls as the parcel")
    else:
        poc_calls, area_calls = calls[: arrival + 1], calls[arrival + 1:]
    if not area_calls:
        return ScrivenerResult(None, warnings + ["no parcel calls after the POB"], tied)
    if not closure:
        warnings.append("no CLOSURE span; traverse treated as open")

    node = TraverseNode(start=start, poc_calls=poc_calls, calls=area_calls, closes=closure)
    return ScrivenerResult(Description(id=rec_id, text=text, root=node), warnings, tied)


def scrivene_flat(text: str, flat: Iterable, rec_id: str,
                  default_section: Optional[Section] = None) -> ScrivenerResult:
    """Same as `scrivene`, from flattened (innermost wins) labels such as the NER model emits."""
    from .nesting import rebuild_nesting

    return scrivene(text, rebuild_nesting(text, flat), rec_id, default_section)
