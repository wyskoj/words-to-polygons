"""Rebuild nesting from flattened (innermost wins) labels.

Training labels split a container span into same-label fragments around the finer entities
inside it ("to " + MONUMENT + " which is the true point of beginning"). This merges the
fragments back so containment (Span.contains) matches the original nested annotation.
"""
from __future__ import annotations

import unicodedata
from typing import Iterable

from .build import Span

# Labels that wrap other entities and get fragmented by flattening.
CONTAINER_LABELS = {"POB", "POC", "TO_REF", "ALONG_REF", "CLOSURE", "EXCEPTION", "INCLUSION", "PLSS_CORNER"}
# Labels that belong to the call structure and normally end a container.
BARRIER_LABELS = {"THENCE", "BEARING", "BEARING_CARDINAL", "DISTANCE", "UNIT"}

# Extra labels a given container may absorb between its fragments.
#
# A reference with fragments on both sides of a measurement ("along the road 30 feet from centerline",
# "to a point which bears N 52 W from the POB") holds that measurement as an offset or a reference
# bearing, not the call's own course. A THENCE between fragments always ends the container.
_MEASURES = {"BEARING", "BEARING_CARDINAL", "DISTANCE", "UNIT"}
ABSORBS = {
    "ALONG_REF": _MEASURES | {"POB", "POC"},
    "TO_REF": _MEASURES | {"POB", "POC"},  # also "300 feet east of the point of beginning"
}


def _filler(ch: str) -> bool:
    return ch.isspace() or unicodedata.category(ch).startswith("P")


def _absorbable(container: str, inner: str) -> bool:
    if inner in ABSORBS.get(container, ()):
        return True
    return inner not in CONTAINER_LABELS and inner not in BARRIER_LABELS


def _is_full_course(between: list[Span]) -> bool:
    """A bearing plus a distance between two references is a new call, not a reference measurement."""
    labels = {b.label for b in between}
    return bool(labels & {"BEARING", "BEARING_CARDINAL"}) and "DISTANCE" in labels


def _trim(text: str, flat: Iterable) -> list[Span]:
    out = []
    for s, e, lab in flat:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            out.append(Span(s, e, lab, text[s:e]))
    return sorted(out, key=lambda x: (x.start, -x.end))


def rebuild_nesting(text: str, flat: Iterable) -> list[Span]:
    spans = _trim(text, flat)
    merged: list[Span] = []
    i = 0
    while i < len(spans):
        cur = spans[i]
        nxt = i + 1  # first span not absorbed into `cur`
        if cur.label in CONTAINER_LABELS:
            k = nxt
            while k < len(spans):
                cand = spans[k]
                if cand.label == cur.label:
                    between = spans[nxt:k]
                    covered = {c for b in between for c in range(b.start, b.end)}
                    if all(_absorbable(cur.label, b.label) for b in between) and not _is_full_course(between) and all(
                        c in covered or _filler(text[c]) for c in range(cur.end, cand.start)
                    ):
                        merged.extend(between)
                        cur = Span(cur.start, cand.end, cur.label, text[cur.start:cand.end])
                        nxt = k = k + 1
                        continue
                    break
                if not _absorbable(cur.label, cand.label):
                    break
                k += 1
        merged.append(cur)
        i = nxt

    # A POB/POC that directly follows a TO_REF/ALONG_REF ("66 feet southwest of the point of beginning")
    # is a back-reference inside it. The true arrival POB starts its own fragment ("to an iron pin which is...").
    out = sorted(merged, key=lambda x: (x.start, -x.end))
    for n, s in enumerate(out):
        if s.label not in ("TO_REF", "ALONG_REF"):
            continue
        ref = next((o for o in out if o.label in ("POB", "POC") and o.start >= s.end
                    and all(_filler(text[c]) for c in range(s.end, o.start))), None)
        if ref is not None:
            out[n] = Span(s.start, ref.end, s.label, text[s.start:ref.end])

    # A PLSS_CORNER that runs straight into its SECTION includes it ("the NE corner of Section 5").
    for n, s in enumerate(out):
        if s.label != "PLSS_CORNER":
            continue
        sec = next((o for o in out if o.label == "SECTION" and o.start >= s.end
                    and all(_filler(text[c]) for c in range(s.end, o.start))), None)
        if sec is not None and sec.end > s.end:
            out[n] = Span(s.start, sec.end, s.label, text[s.start:sec.end])
    return sorted(out, key=lambda x: (x.start, -x.end))
