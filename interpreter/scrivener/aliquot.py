"""Aliquot descriptions, strips, inclusions and exceptions: spans to Gunter nodes.

A description is read as a main clause followed by EXCEPTION and INCLUSION clauses. Each clause
runs from its trigger to the next trigger, a footnote, or the end of the sentence.

    main clause    a traverse (build.py) when it has THENCE calls; otherwise the ALIQUOT_PART and
                   GOVT_LOT spans in it, each tied to the section named after it (or before it),
                   joined into a union when there are several ("... and ...")
    exception      a strip of the main tract ("the South 200 feet thereof"), an aliquot part,
                   or a traverse; anything else is reported and left out
    inclusion      an aliquot part or a traverse (land, not an easement); else reported and left out

Text inside an ALIQUOT_PART span (with a little context before it, for "the East 200 feet of")
is parsed by `parse_aliquot`. The text lists divisions innermost first, so paths are reversed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from gunter.schema import AcreStep, AliquotNode, DifferenceNode, Section, StripNode, UnionNode

from . import parse
from .states import state_abbr
from .units import to_feet

# --------------------------------------------------------------- text parser --

_DIR = r"(?:north\s*-?\s*east|north\s*-?\s*west|south\s*-?\s*east|south\s*-?\s*west|north|south|east|west|ne|nw|se|sw|n|s|e|w)"
# fractions, including OCR forms: "SE'A" and "SE’A" (a misread 1/4), "SWVíNEVi" and "NW1/iSE1/4" (more
# misread quarters), U+FFFD, "/4", "one-half"
_FRAC = (r"(?:half|qu\S?rter|fourth|one[\s-]*half|one[\s-]*quarter|1\s*/\s*2|1\s*/\s*[4i]|/\s*2|/\s*4|½|¼|�|"
         r"['’`]\s*a\b|v[ií](?-i:(?![a-z])))")  # "Ví" may run into the next capital, never a lower-case letter
_DIVISION = re.compile(rf"(?P<dir>{_DIR})\.?\s*(?:fractional\s+)?(?P<frac>{_FRAC})", re.I)
_MEASURE = re.compile(
    rf"(?P<dir>north|south|east|west|n|s|e|w)(?:erly|ern)?\.?\s+(?P<num>\d[\d,]*(?:\.\d+)?)\s*"
    r"(?P<unit>acres?|ac\.?|feet|foot|ft\.?|rods?|chains?|ch\.?)(?![a-z])", re.I)
# "the Northerly and Easterly 200 feet thereof": one width along two sides
_TWO_SIDES = re.compile(
    r"(?P<dir>north|south|east|west)(?:erly|ern)?\s+and\s+(?P<dir2>north|south|east|west)(?:erly|ern)?\s+"
    r"(?P<num>\d[\d,]*(?:\.\d+)?)\s*(?P<unit>feet|foot|ft\.?|rods?|chains?)(?![a-z])", re.I)
# no comma or semicolon: those separate parts ("the S 1/2 of the SE 1/4, the NW 1/4 of the SE 1/4")
_FILLER = re.compile(r"(?:[\s.]|\bof\b|\bthe\b|\bsaid\b|\ball\b|\bthat\b|\bthereof\b|\bfractional\b)*", re.I)
_PAREN = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")
# "the South 80 acres more or less, of said NE 1/4": an approximation after a measure is not the end of
# the chain, even with commas around it
_APPROX = re.compile(r"\s*,?\s*(?:more\s+or\s+less|m\.?\s*/\s*l\.?|approximately|approx\.?)(?![a-z])\s*,?", re.I)


class AliquotParseError(ValueError):
    pass


@dataclass
class ParsedPart:
    path: list = field(default_factory=list)  # outermost first; Division codes and AcreSteps
    strips: list = field(default_factory=list)  # [("S", 278.0), ("E", 295.0)] for "the South 278 feet of the East 295 feet of"
    thereof: bool = False  # "... thereof": relative to the main tract

    @property
    def strip(self) -> Optional[tuple[str, float]]:
        return self.strips[0] if self.strips else None


def _frac_kind(frac: str, d: str) -> Optional[str]:
    f = frac.lower()
    if "half" in f or re.fullmatch(r"1?\s*/\s*2", f) or f == "½":
        kind = "half"
    elif f == "�":
        kind = "quarter" if len(d) == 2 else "half"
    else:
        kind = "quarter"
    if kind == "quarter" and len(d) == 2:
        return d
    if kind == "half" and len(d) == 1:
        return d + "2"
    return None


def _dir_code(raw: str) -> str:
    words = re.findall(r"north|south|east|west", raw.lower())
    return "".join(w[0] for w in words).upper() if words else raw.upper()


def clean_text(text: str) -> str:
    """Drop parentheticals that repeat a part ("the Southeast Quarter (SE 1/4)") but keep a number
    written both ways ("Ten (10) acres" -> "10 acres")."""
    t = re.sub(r"[|¿¡^~*#_]", " ", text)  # OCR debris inside a part ("the Southwest | ¿Quarter")
    t = re.sub(r"\bone[\s-]*half\b", "1/2", t, flags=re.I)
    t = re.sub(r"\bone[\s-]*(?:quarter|fourth)\b", "1/4", t, flags=re.I)
    t = parse.words_to_digits(t)
    t = re.sub(r"\b([NS])\.\s?([EW])\.", r"\1\2", t, flags=re.I)  # "S.W. 1/4" -> "SW 1/4"
    # "NE/SW Quarter" (or "NE/SW") is shorthand for the NE 1/4 of the SW 1/4
    t = re.sub(r"\b([NS][EW])\s*/\s*([NS][EW])\b(?:\s*quarter)?", r"\1 1/4 of the \2 1/4", t, flags=re.I)
    return _PAREN.sub(" ", t)


def parse_aliquot(text: str) -> ParsedPart:
    """'the West 5 acres of the SE 1/4 of the SE 1/4' -> path [SE, SE, AcreStep(W, 5)];
    'the East 200 feet of the NE 1/4' -> path [NE], strip (E, 200). Reading stops at the first
    word that is not a division, a measure, or filler (such as 'Section' or 'and')."""
    t = clean_text(text)
    steps, strips, pos = [], [], 0
    while True:
        pos = _FILLER.match(t, pos).end()
        m = _MEASURE.match(t, pos)
        if m:
            d = m.group("dir")[0].upper()
            unit = m.group("unit").lower().rstrip(".")
            num = float(m.group("num").replace(",", ""))
            if unit.startswith("ac"):
                steps.append(AcreStep(acres=num, side=d))
            else:
                if steps:  # "the N 1/2 of the East 200 feet of ...": a width after a division
                    raise AliquotParseError(f"a width inside an aliquot chain is not supported: {m.group(0)!r}")
                ft = to_feet(str(num), unit if unit != "ch" else "chains")
                if ft is None:
                    raise AliquotParseError(f"unknown unit in {m.group(0)!r}")
                strips.append((d, ft))
            pos = m.end()
            a = _APPROX.match(t, pos)
            if a:
                pos = a.end()
            continue
        m = _DIVISION.match(t, pos)
        if not m:
            break
        code = _frac_kind(m.group("frac"), _dir_code(m.group("dir")))
        if code is None:
            raise AliquotParseError(f"unrecognized division {m.group(0)!r}")
        steps.append(code)
        pos = m.end()
    thereof = bool(re.search(r"\bthereof\b", t, re.I))
    if not steps and not strips:
        raise AliquotParseError(f"no aliquot part in {text!r}")
    rest = re.split(r"\bsec(?:tion|s?\.)?\b|\band\b|[,;]", t[pos:], maxsplit=1, flags=re.I)[0]  # this chain only
    if _DIVISION.search(rest) or re.search(r"\b(?:quarter|half)\b|\bacres?\b", rest, re.I):
        # stopping early would silently drop part of the chain ("the northeasterly 29 acres of ...")
        raise AliquotParseError(f"cannot read the whole part: {' '.join(rest.split())[:60]!r}")
    return ParsedPart(steps[::-1], strips, thereof)


_LOT_NUMBERS = re.compile(r"\d+")


def parse_govt_lots(text: str) -> tuple[list[int], ParsedPart]:
    """'Lots 1 and 2' -> [1, 2] with an empty part; 'the North Half of Lot Two (2)' -> [2] with path [N2];
    'the easterly 400 feet of Government Lot 2' -> [2] with strip (E, 400). Divisions after the lot
    number ('Lot 1 of the SW 1/4') only locate the lot and are dropped."""
    t = clean_text(text)
    m = re.search(r"\blots?\b", t, re.I)
    if not m:
        raise AliquotParseError(f"no lot in {text!r}")
    tail = re.split(r"\bof\b|\bin\b|\bsec", t[m.end():], maxsplit=1, flags=re.I)[0]
    lots = [int(x) for x in _LOT_NUMBERS.findall(tail)]
    if not lots:
        raise AliquotParseError(f"no lot number in {text!r}")
    head = re.sub(r"\b(?:government|gov't|govt\.?)\s*$", "", t[:m.start()], flags=re.I)
    part = parse_aliquot(head) if _DIVISION.search(head) or _MEASURE.search(head) else ParsedPart()
    return lots, part


# ------------------------------------------------------------- span helpers --

CLAUSE_LABELS = ("EXCEPTION", "INCLUSION")
LOCATOR_PARENTS = {"POC", "POB", "TO_REF", "ALONG_REF", "PLSS_CORNER", "NON_DESCRIPTION"}
_PLATTED = {"LOT", "BLOCK"}  # a named subdivision alone can be the aliquot part itself
_PART_OF = re.compile(r"\b(?:part|portion|parcel|tract|piece|strip)\s+(?:of\s+)?(?:land\s+)?(?:in|of|lying)?\s*(?:the\s+)?$", re.I)
_ABBREV = {"sec", "secs", "no", "twp", "rge", "ft", "ch", "inc", "co", "st", "mer", "pm", "ac"}


def _parents(sp, spans) -> set[str]:
    return {o.label for o in spans if o.contains(sp)}


_TRIGGER_ONLY = re.compile(r"\W*(?:save\s+and\s+except|less\s+and\s+except|excepting|except(?:\s+for)?|less|"
                           r"together\s+with|also|including)\W*$", re.I)


def clause_regions(text: str, spans) -> tuple[int, list[tuple[str, int, int]]]:
    """(end of the main clause, [(EXCEPTION|INCLUSION, start, end), ...]). Only outermost triggers
    count; an exception inside an exception belongs to it. A clause ends at the next trigger, a footnote,
    the end of the sentence, or just after 'thereof'. A hand-labeled clause span (more than its trigger
    words) ends where the span ends."""
    triggers = sorted((s for s in spans if s.label in CLAUSE_LABELS
                       and not (_parents(s, spans) & set(CLAUSE_LABELS))), key=lambda s: s.start)
    stops = sorted(s.start for s in spans if s.label == "NON_DESCRIPTION")
    regions = []
    for i, t in enumerate(triggers):
        end = triggers[i + 1].start if i + 1 < len(triggers) else len(text)
        end = min([end, *[p for p in stops if p > t.start]])
        if not _TRIGGER_ONLY.fullmatch(t.text):
            end = min(end, t.end)
        end = min(end, sentence_end(text, t.end, end))
        th = re.search(r"\bthereof\b\s*[;,.]?", text[t.end:end], re.I) if t.label == "EXCEPTION" else None
        if th:
            end = t.end + th.end()
        regions.append((t.label, t.start, end))
    main_end = triggers[0].start if triggers else len(text)
    return main_end, regions


_PART_MARK = re.compile(r"\b(?:part|portion|parcel|tract|piece|strip)\s+(?:or\s+(?:part|portion)\s+)?(?:of\s+)?",
                        re.I)


def _partial_ranges(text: str, spans, lo: int, hi: int) -> list[tuple[int, int]]:
    """'all that part or portion of the W 1/2 of the NW 1/4, and the N 1/2 of the SW 1/4 of Section 10 ...
    lying above the 7630 contour line': every part between the marker and a following 'lying ...'
    reference in the same sentence is only partly described."""
    out = []
    refs = sorted(s.start for s in spans if s.label == "ALONG_REF" and lo <= s.start < hi
                  and re.match(r"\s*lying\b", s.text, re.I))
    for m in _PART_MARK.finditer(text, lo, hi):
        stop = sentence_end(text, m.end(), min(hi, m.end() + 400))
        ref = next((r for r in refs if m.end() <= r < stop), None)
        if ref is not None:
            out.append((m.start(), ref))
    return out


def sentence_end(text: str, start: int, limit: int) -> int:
    """First '.' after `start` that ends a sentence: followed by a capital or the end, and not after an
    abbreviation or a single letter (T. 4 N., R. 1 W.)."""
    for m in re.finditer(r"\.(?=\s+[A-Z]|\s*$)", text[start:limit]):
        word = re.search(r"([A-Za-z]+|\d+)\s*$", text[start:start + m.start()])
        if word is None:
            continue
        w = word.group(1)
        if w.isdigit() or (len(w) > 2 and w.lower() not in _ABBREV):
            return start + m.end()
    return limit


def _top(spans, lo: int, hi: int, labels, ignore=CLAUSE_LABELS):
    """Spans with one of `labels` inside [lo, hi) that are not nested in a locator container."""
    out = []
    for s in spans:
        if s.label in labels and lo <= s.start and s.end <= hi:
            if not (_parents(s, spans) - set(ignore)) & LOCATOR_PARENTS:
                out.append(s)
    return sorted(out, key=lambda s: s.start)


_GAP = re.compile(r"(?:[\s,.]|\bof\b|\bthe\b|\bsaid\b|\d[\d,]*(?:\.\d+)?|\b(?:acres?|ac|feet|foot|ft|rods?|chains?|ch)\b)*",
                  re.I)


def _joined(text: str, a_end: int, b_start: int) -> bool:
    """Two part spans are one chain when only whitespace, a parenthetical, or 'of' (with 'the', or the rest
    of a measure) lies between them. The model splits 'the East 200 feet of the NE 1/4' around its
    DISTANCE and UNIT. A comma, semicolon or 'and' always separates parts ('..., the S 1/2 of the SE 1/4,
    the NW 1/4 of the SE 1/4 and ...')."""
    gap = _PAREN.sub(" ", text[a_end:b_start])
    if re.search(r"[,;:]", gap):
        return False
    if not re.search(r"[A-Za-z0-9]", gap):  # whitespace, or OCR debris such as " | ¿" inside one part
        return True
    # 'of' between the pieces, or only the rest of a measure ("540 feet", the 'of' then opens the next piece)
    return _GAP.fullmatch(gap) is not None and re.search(r"\bof\b|\d", gap, re.I) is not None


# --------------------------------------------------------------- section --

def _section_for(text, spans, part_end: int, lo: int, hi: int, default: Optional[Section],
                 warnings: list[str]) -> Optional[Section]:
    """The section named after the part (before the next part's own section), else the nearest before it."""
    secs = [s for s in spans if s.label == "SECTION"]
    after = [s for s in secs if part_end <= s.start < hi]
    before = [s for s in secs if s.end <= part_end and s.start >= lo]
    anchor = after[0] if after else (before[-1] if before else None)
    sec = parse.parse_section(anchor.text) if anchor else None
    if anchor is None and default is not None:
        return default

    def near(label, parser):
        cand = [s for s in spans if s.label == label]
        later = [s for s in cand if anchor is not None and s.start >= anchor.start]
        earlier = [s for s in cand if anchor is None or s.start < anchor.start]
        for s in [*later, *reversed(earlier)]:
            v = parser(text[s.start:s.end + 12] if label in ("TOWNSHIP", "RANGE") else s.text)
            if v is not None:
                return v
        return None

    twp = near("TOWNSHIP", parse.parse_township)
    rng = near("RANGE", parse.parse_range)
    mer = near("MERIDIAN", lambda t: t.strip() or None)
    state = near("STATE", state_abbr)
    if None in (sec, twp, rng):
        if default is not None:
            return default.model_copy(update={k: v for k, v in (("sec", sec),) if v is not None})
        warnings.append(f"incomplete section/township/range for the part ending at {part_end}")
        return None
    try:
        return Section(twp=twp, rng=rng, sec=sec, mer=parse.parse_meridian(mer) if mer else None, state=state)
    except ValueError as e:
        warnings.append(f"invalid section/township/range: {e}")
        return None


# ---------------------------------------------------------------- builders --

@dataclass
class Part:
    start: int
    end: int
    node: object  # AliquotNode, StripNode or UnionNode (several lots)
    thereof: bool = False


# A measure as written in raw text, number words and repeated numbers included: "North Ten (10) acres".
_MEASURE_RAW = re.compile(
    r"\b(?:north|south|east|west|n|s|e|w)(?:erly|ern)?\.?\s+(?:[a-z-]+\s*)?\(?\s*\d[\d,]*(?:\.\d+)?\s*\)?\s*"
    r"(?:acres?|ac\.?|feet|foot|ft\.?|rods?|chains?|ch\.?)(?![a-z])", re.I)


def _context_start(text: str, part_start: int, floor: int) -> int:
    """Where the phrase begins when a measure leads into the part ("the East 200 feet of the NE 1/4"),
    else the part's own start."""
    best = part_start
    for m in _MEASURE_RAW.finditer(text, max(floor, part_start - 60), part_start):
        if _FILLER.fullmatch(text[m.end():part_start]):
            best = min(best, m.start())
    return best


def _strip_or_path(parsed: ParsedPart, base_node):
    """Apply a parsed chain to a base node (an AliquotNode, or any node for a bare strip)."""
    node = base_node
    if parsed.path:
        if not isinstance(base_node, AliquotNode):
            raise AliquotParseError("an aliquot part of a tract that is not itself an aliquot part")
        node = base_node.model_copy(update={"path": [*base_node.path, *parsed.path]})
    for side, ft in reversed(parsed.strips):  # the last width in the text applies first
        node = StripNode(of=node, side=side, width_ft=ft)
    return node


def build_parts(text, spans, lo: int, hi: int, default: Optional[Section], warnings: list[str],
                where: str = "main clause") -> list[Part]:
    """Every ALIQUOT_PART / GOVT_LOT chain in [lo, hi) as a node of its own."""
    raw = _top(spans, lo, hi, ("ALIQUOT_PART", "GOVT_LOT"))
    chains: list[list] = []
    for s in raw:
        if chains and _joined(text, chains[-1][-1].end, s.start):
            if chains[-1][-1].label == "GOVT_LOT" and s.label == "ALIQUOT_PART":
                continue  # "Lot 1 of the SW 1/4": the quarter only locates the lot
            chains[-1].append(s)
        else:
            chains.append([s])
    parts = []
    floor = lo
    partial = _partial_ranges(text, spans, lo, hi)
    for chain in chains:
        a, b = chain[0].start, chain[-1].end
        ctx = _context_start(text, a, floor)
        floor = b
        before = text[max(lo, a - 40):a]
        if _PART_OF.search(clean_text(before)) or any(p <= a < q for p, q in partial):
            warnings.append(f"{where}: {text[a:b]!r} is only part of an aliquot part (needs more than the text); left out")
            continue
        section = _section_for(text, spans, b, lo, hi, default, warnings)
        if section is None:
            warnings.append(f"{where}: no section for {text[a:b]!r}; left out")
            continue
        try:
            if any(s.label == "GOVT_LOT" for s in chain):
                lots, prefix = parse_govt_lots(text[ctx:b])
                nodes = [_strip_or_path(prefix, AliquotNode(section=section, govt_lot=n)) for n in lots]
                node = nodes[0] if len(nodes) == 1 else UnionNode(items=nodes)
                thereof = False
            else:
                parsed = parse_aliquot(text[ctx:b])
                node = _strip_or_path(parsed, AliquotNode(section=section))
                thereof = parsed.thereof or re.match(r"\W*thereof\b", text[b:b + 15], re.I) is not None
        except (AliquotParseError, ValueError) as e:
            warnings.append(f"{where}: {e}; left out")
            continue
        parts.append(Part(a, b, node, thereof))
    return parts


def _union(nodes):
    return nodes[0] if len(nodes) == 1 else UnionNode(items=nodes)


def build_aliquot_main(text, spans, hi: int, default, warnings) -> Optional[object]:
    if _top(spans, 0, hi, _PLATTED):
        warnings.append("platted lot or block in the main clause; needs the plat, not built")
        return None
    parts = build_parts(text, spans, 0, hi, default, warnings)
    if not parts:
        return None
    return _union([p.node for p in parts])


def _base_section(node) -> Optional[Section]:
    if isinstance(node, AliquotNode):
        return node.section
    if isinstance(node, (UnionNode,)):
        return _base_section(node.items[0])
    if isinstance(node, (StripNode,)):
        return _base_section(node.of)
    if isinstance(node, DifferenceNode):
        return _base_section(node.base)
    start = getattr(node, "start", None)
    return getattr(start, "section", None)


def build_clause(kind: str, text, spans, lo: int, hi: int, base, default, warnings, build_traverse) -> Optional[object]:
    """One EXCEPTION or INCLUSION clause as a node, or None (reported) when it cannot be computed."""
    phrase = " ".join(text[lo:hi].split())[:90]
    where = f"{kind} clause {phrase!r}"
    section = _base_section(base) or default
    if kind == "INCLUSION" and (re.search(r"easement|right[\s-]+of[\s-]+way|ingress|egress|riparian|shore\s*lands?|"
                                          r"tide\s*lands?|appurten",
                                          text[lo:hi], re.I) or _top(spans, lo, hi, ("EASEMENT", "RIGHT_OF_WAY"))):
        warnings.append(f"{where}: an easement or right, or shore or tide lands that run to a water line "
                        "the text does not give; not added")
        return None
    thences = [s for s in spans if s.label == "THENCE" and lo <= s.start < hi]
    if thences:
        node, reason = build_traverse(lo, hi, section)
        if node is None:
            warnings.append(f"{where}: traverse could not be built ({reason}); left out")
        return node
    strip = _strip_thereof(text[lo:hi], base)
    if strip is not None:
        return strip
    parts = build_parts(text, spans, lo, hi, section, warnings, where)
    if parts:
        nodes = []
        for p in parts:
            if p.thereof and isinstance(p.node, (AliquotNode, StripNode)):
                rel = _rebase(p.node, base)
                if rel is None:
                    warnings.append(f"{where}: 'thereof' on a tract that is not a single aliquot part; left out")
                    return None
                nodes.append(rel)
            else:
                nodes.append(p.node)
        return _union(nodes)
    warnings.append(f"{where}: not a strip, aliquot part or traverse; left out")
    return None


_SIDE_WORD = r"(?:north|south|east|west)(?:erly|ern)?"
_STRIP_START = re.compile(rf"(?:the\s+)?{_SIDE_WORD}\s+(?:and\s+{_SIDE_WORD}\s+)?\d", re.I)
_STRIP_END = re.compile(r"\s*,?\s*(?:thereof|of\s+(?:said|the\s+above)\b)", re.I)


def _strip_thereof(clause: str, base):
    """Strips of the main tract, read from the clause text:
        'the South 200 feet thereof'                       one strip
        'the West 5 acres of said tract'                    by area
        'the Northerly and Easterly 200 feet thereof'       one width along two sides
        'the South 200 feet of the West 200 feet and the West 200 feet of the South 200 feet thereof'
                                                            a strip of a strip, and a list joined by 'and'
    Returns None when the clause is not of this form."""
    text = clean_text(clause)
    start = _STRIP_START.search(text)
    if not start or len(re.findall(r"[a-z]+", text[:start.start()], re.I)) > 4:  # only trigger words before
        return None
    end = _STRIP_END.search(text, start.start())
    if not end:
        return None
    body = text[start.start():end.start()]
    items = re.split(rf"\s+and\s+(?:the\s+)?(?={_SIDE_WORD}\s+\d)", body, flags=re.I)
    nodes, pending_sides = [], []
    for item in items:
        item = re.sub(r"^\s*the\s+", "", item.strip(), flags=re.I)
        if re.fullmatch(_SIDE_WORD, item, re.I):  # "Northerly and Easterly 200 feet": the width comes next
            pending_sides.append(item[0].upper())
            continue
        chain = re.split(r"\s+of\s+(?:the\s+)?", item, flags=re.I)
        steps = []
        for c in chain:
            m = _MEASURE.fullmatch(c.strip())
            if not m:
                return None
            unit = m.group("unit").lower().rstrip(".")
            num = float(m.group("num").replace(",", ""))
            if unit.startswith("ac"):
                steps.append((m.group("dir")[0].upper(), None, num))
            else:
                ft = to_feet(str(num), unit if unit != "ch" else "chains")
                if ft is None:
                    return None
                steps.append((m.group("dir")[0].upper(), ft, None))
        for side0 in [*pending_sides, steps[0][0]]:
            node = base  # the last measure in the text applies first: 'the South 200 feet of the West 200 feet'
            for side, ft, ac in reversed([(side0, *steps[0][1:]), *steps[1:]]):
                node = StripNode(of=node, side=side, width_ft=ft, area_acres=ac)
            nodes.append(node)
        pending_sides = []
    return _union(nodes) if nodes and not pending_sides else None


def _rebase(node, base):
    """'the NE 1/4 thereof' or 'the South 200 feet thereof': the same path or strip, relative to the base."""
    if isinstance(node, StripNode):
        inner = _rebase(node.of, base) if isinstance(node.of, AliquotNode) and node.of.path else base
        return None if inner is None else node.model_copy(update={"of": inner})
    if isinstance(node, AliquotNode):
        if not node.path:
            return base
        if not isinstance(base, AliquotNode):
            return None
        return base.model_copy(update={"path": [*base.path, *node.path]})
    return None
