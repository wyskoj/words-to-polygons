"""Text-to-value parsers for bearings and PLSS corner references."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from gunter.schema import CardinalBearing, QuadrantBearing

_QUAD = re.compile(r"^\s*(north|south|n|s)\W*?(\d.*?)\W*?(east|west|e|w)\W*$", re.I | re.S)
_NUM = re.compile(r"\d+(?:\.\d+)?")


class ParseError(ValueError):
    pass


def parse_bearing(text: str) -> QuadrantBearing:
    """'N76°22'W', 'North 89 degrees 20 minutes 30 seconds West', 'S89-48-00E'. Garbled symbols are tolerated."""
    m = _QUAD.match(text)
    if not m:
        raise ParseError(f"unrecognized bearing: {text!r}")
    ns, nums, ew = m.group(1)[0].upper(), _NUM.findall(m.group(2)), m.group(3)[0].upper()
    if not 1 <= len(nums) <= 3:
        raise ParseError(f"expected 1-3 numeric parts in bearing: {text!r}")
    d, mi, s = int(float(nums[0])), 0, 0.0
    if len(nums) > 1:
        mi = int(float(nums[1]))
    if len(nums) > 2:
        s = float(nums[2])
    if mi > 59 or s >= 60:
        raise ParseError(f"minutes/seconds out of range in bearing: {text!r}")
    if d > 90 or (d == 90 and (mi or s)):
        raise ParseError(f"bearing exceeds 90 degrees: {text!r}")
    return QuadrantBearing(quad=ns + ew, d=d, m=mi, s=s)


def parse_cardinal(text: str) -> CardinalBearing:
    """'East', 'Northwesterly', 'North (at right angle)'. Only the leading direction word counts, because
    a span can run on into text like 'Southwesterly, at right angles to the Northern Pacific right-of-way'."""
    t = re.sub(r"\(.*?\)", "", text.lower()).strip()
    m = re.match(r"\W*(north|south)?\W{0,2}(east|west)?", t)
    ns = {"north": "N", "south": "S"}.get(m.group(1) or "", "")
    ew = {"east": "E", "west": "W"}.get(m.group(2) or "", "")
    if not (ns or ew):
        raise ParseError(f"unrecognized direction: {text!r}")
    return CardinalBearing(dir=ns + ew)


_SECTION = re.compile(r"(\d{1,2})")
_TWP = re.compile(r"(?<!\d)(\d{1,3})\s*(?:st|nd|rd|th)?\W*(north|south|n|s)\b", re.I)
_RNG = re.compile(r"(?<!\d)(\d{1,3})\s*(?:st|nd|rd|th)?\W*(east|west|e|w)\b", re.I)

_UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
          "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
         "ninety": 90}
_NUMBER_WORD = re.compile(
    rf"\b(?:({'|'.join(_TENS)})(?:[\s-]+({'|'.join(_UNITS[1:10])}))?|({'|'.join(_UNITS)}))\b"
    r"(?:\s*\(\s*\d+\s*\))?", re.I)


def words_to_digits(text: str) -> str:
    """'Section Twelve (12)' -> 'Section 12', 'Thirty-nine North' -> '39 North'. A number written both
    ways keeps one copy."""
    def sub(m):
        if m.group(1):
            n = _TENS[m.group(1).lower()] + (_UNITS.index(m.group(2).lower()) if m.group(2) else 0)
        else:
            n = _UNITS.index(m.group(3).lower())
        return str(n)
    return _NUMBER_WORD.sub(sub, text)


def parse_section(text: str) -> Optional[int]:
    m = _SECTION.search(words_to_digits(text))
    return int(m.group(1)) if m else None


def parse_township(text: str) -> Optional[str]:
    m = _TWP.search(words_to_digits(text))
    return f"{int(m.group(1))}{m.group(2)[0].upper()}" if m else None


def parse_range(text: str) -> Optional[str]:
    m = _RNG.search(words_to_digits(text))
    return f"{int(m.group(1))}{m.group(2)[0].upper()}" if m else None


def parse_meridian(text: str) -> str:
    t = re.sub(r"^(the)\s+", "", text.strip(), flags=re.I)
    return re.sub(r"[,;]\s*$", "", t)


_DIR_WORD = r"(?:north\s*-?\s*east|north\s*-?\s*west|south\s*-?\s*east|south\s*-?\s*west|north|south|east|west)"
_DIR_ABBR = r"(?:ne|nw|se|sw|n|s|e|w)"
_ANY_DIR = re.compile(rf"\b({_DIR_WORD})\b|\b({_DIR_ABBR})\b")
_CENTER = re.compile(r"\bcent(?:er|re)\b")


def _dir_code(raw: str) -> str:
    return "".join(w[0] for w in re.findall(r"north|south|east|west", raw)).upper() or raw.upper()


def parse_corner(text: str) -> Optional[str]:
    """'the South quarter corner of Section 27' -> 'S'; 'northeast corner' -> 'NE'; 'center' -> 'C'.
    A single direction means a quarter corner; two mean a section corner. Only the direction just
    before the word 'corner' counts ("200 feet North of the Southwest Corner" is SW)."""
    t = text.lower()
    if _CENTER.search(t):
        return "C"
    i = t.find("corner")
    hits = list(_ANY_DIR.finditer(t[:i] if i >= 0 else t))
    if not hits:
        return common_corner(t)
    m = hits[-1]
    return _dir_code(m.group(1) or m.group(2))


def _sec_rc(n: int) -> tuple[int, int]:
    """Row (0 = north) and column (0 = west) of a section in a regular township (1-6 run east to west)."""
    row, idx = divmod(n - 1, 6)
    return row, (5 - idx if row % 2 == 0 else idx)


_COMMON = re.compile(r"\bcorner\s+common\s+to\s+(?:the\s+)?(?:sections?|secs?\.?)?\s*(?P<list>[\d\s,and&]+)")
_QUARTER_MARK = re.compile(r"(?:1\s*/\s*4|¼|/\s*4|\bqu\S?rter|\bv[i4í]\b|['’`]\s*a\b|�)\s*(?:section\s+)?corner")


def common_corner(t: str) -> Optional[str]:
    """'the 1/4 corner common to Sections 16 and 21' -> 'S' (21 lies south of 16): a quarter corner on the
    line two sections share, relative to the first one named. 'the corner common to Sections 15, 16, 21
    and 22' -> 'SE' of Section 15... of the first section named. Garbled quarter marks ('Vi corner') count.
    None when the sections are not neighbours in one regular township or the corner kind is unclear."""
    m = _COMMON.search(t)
    if not m:
        return None
    secs = [int(x) for x in re.findall(r"\d+", m.group("list")) if 1 <= int(x) <= 36]
    if len(secs) < 2:
        return None
    r0, c0 = _sec_rc(secs[0])
    offs = {(_sec_rc(n)[0] - r0, _sec_rc(n)[1] - c0) for n in secs[1:]}
    if any(abs(dr) > 1 or abs(dc) > 1 for dr, dc in offs):
        return None
    quarter = bool(_QUARTER_MARK.search(t[:m.start() + 7]))
    if quarter and len(secs) == 2:
        return {(1, 0): "S", (-1, 0): "N", (0, 1): "E", (0, -1): "W"}.get(next(iter(offs)))
    if not quarter and len(secs) == 4:
        ns = {1: "S", -1: "N"}.get(max((dr for dr, _ in offs), key=abs), "")
        ew = {1: "E", -1: "W"}.get(max((dc for _, dc in offs), key=abs), "")
        return ns + ew if ns and ew else None
    return None


# ------------------------------------------------- corner of a subdivision --

_FILLER = re.compile(r"[\s,\[\])]*(?:(?:(?:of|the|said|in|being|and)\b|\([^)]*\))[\s,\[\])]*)*")
_DIV = re.compile(
    rf"(?P<dir>{_DIR_WORD}|{_DIR_ABBR})(?![a-z])\s*(?:\([^)]*\)\s*|\[[^\]]*\]\s*)*"
    "(?P<frac>half|qu\\S?rter|1\\s*/\\s*2|1\\s*/\\s*4|/\\s*2|/\\s*4|½|¼|�)",
)
_NOT_REPRESENTABLE = re.compile(r"\b(?:(?:govt\.?|government)\s+)?lots?\b|\btracts?\b|\bacres?\b|\d\s*ac\b")
_SECTION_WORD = re.compile(r"\bsec(?:tion|s?\.|tions)?\b")


@dataclass
class CornerRef:
    corner: Optional[str] = None
    path: list = field(default_factory=list)  # outermost division first
    issue: Optional[str] = None
    names_section: bool = False  # the phrase itself says which section ("... of said Section 7")


def _division(direction: str, frac: str) -> Optional[str]:
    """'southeast' + 'quarter' -> 'SE'; 'east' + 'half' -> 'E2'. A garbled fraction mark (U+FFFD) after a
    diagonal reads as a quarter and after a single direction as a half. Anything else is not a division."""
    d = _dir_code(direction)
    if frac in ("half", "½") or re.fullmatch(r"1?\s*/\s*2", frac):
        kind = "half"
    elif frac == "�":
        kind = "quarter" if len(d) == 2 else "half"
    else:
        kind = "quarter"
    if kind == "quarter" and len(d) == 2:
        return d
    if kind == "half" and len(d) == 1:
        return d + "2"
    return None


def parse_corner_ref(region: str) -> CornerRef:
    """'the SW corner of the NE 1/4 of NW 1/4 of said Section 7' -> corner SW, path [NW, NE].

    The text lists divisions innermost first ("NE 1/4 of NW 1/4"), so the path is reversed to match
    the schema's outermost-first order. A lot, tract or acreage in the chain cannot be expressed as
    a path and is reported as an issue rather than dropped.
    """
    t = region.lower()
    corner = parse_corner(t)
    if corner is None:
        return CornerRef(issue="no corner designation")
    m = re.search(r"\bcorner\b", t) or _CENTER.search(t)
    tail = t[m.end():] if m else ""
    sec = _SECTION_WORD.search(tail)
    if sec:
        tail = tail[:sec.start()]
    names_section = sec is not None
    divisions, pos = [], 0
    while True:
        pos = _FILLER.match(tail, pos).end()
        d = _DIV.match(tail, pos)
        if not d:
            break
        div = _division(d.group("dir"), d.group("frac"))
        if div is None:
            return CornerRef(corner, issue=f"unrecognized division {d.group(0)!r}", names_section=names_section)
        divisions.append(div)
        pos = d.end()
    if _NOT_REPRESENTABLE.match(tail[pos:pos + 40].lstrip(" ,")) or _NOT_REPRESENTABLE.search(tail[pos:pos + 25]):
        return CornerRef(corner, issue="corner of a lot, tract or acreage portion; not representable as a path",
                         names_section=names_section)
    return CornerRef(corner, divisions[::-1], names_section=names_section)
