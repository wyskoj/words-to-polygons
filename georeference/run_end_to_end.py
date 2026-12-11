"""Usage:
    python run_end_to_end.py <master id> [...] [--out parcels.shp]
    python run_end_to_end.py --text-file a.txt [b.txt ...] [--state XX] [--out parcels.shp]

--state gives the state for sections the text does not place in one (a court opinion's own
jurisdiction, for instance). Township and range alone are not unique, so without a state or a
meridian such a section cannot be fetched.

Hand-tagged record (or raw text through the NER model) -> Scrivener -> Description -> evaluate
(traverse walk and placement, aliquot parts, strips, unions, differences on the real PLSS sections)
-> shapefile. Records that cannot be built, walked, cut or placed are reported and skipped. The first
State Plane zone goes to --out; any other zone in the same run goes to <out>_<EPSG>.shp."""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "cogo"))
sys.path.insert(0, str(HERE.parent / "interpreter"))

from georef import fetch_section  # noqa: E402
from georef.evaluate import EvaluationError, evaluate  # noqa: E402
from georef.output import write_parcels  # noqa: E402
from scrivener import scrivene, scrivene_flat, spans_from_labels  # noqa: E402

MASTER = HERE.parent / "annotation" / "master" / "annotations_master_89.jsonl"
VENV_PYTHON = Path(os.environ.get("W2P_NER_PYTHON", sys.executable))  # Python with torch (see README)


def _step(s) -> str:
    return s if isinstance(s, str) else f"{s.side}{s.acres:g}ac"


def process(desc_id: str, text: str, description, fetch=fetch_section, **kw):
    """Returns (row, "ok", crs) or (None, reason, None). `row` carries the geometry and attributes."""
    try:
        ev = evaluate(description, fetch=fetch, **kw)
    except EvaluationError as e:
        return None, str(e), None
    root = description.root
    is_trav = root.op == "traverse"
    ratios = [w.report.misclosure_ratio for w in ev.traverses if w.report.misclosure_ratio]
    checks = [c for c in ev.checks if c.get("result") == "ok"]
    tie = None
    if is_trav:
        s = root.start
        tie = s.corner + (" of " + "/".join(_step(p) for p in s.path) if s.path else "")
    pct = ev.pct_inside_sections
    return {
        "geometry": ev.geom, "desc_id": desc_id, "cls": description.cls, "kind": root.op,
        "sec": ",".join(ev.sections)[:254], "tie": tie,
        "calc_ft2": round(ev.traverses[0].area_sqft, 1) if is_trav else None,
        "close_1in": round(min(ratios)) if ratios else None,
        "rot_deg": round(ev.rotations[0], 3) if is_trav and ev.rotations else None,
        "in_sec_pct": None if pct is None else round(pct, 1),
        "blm_iou": round(min(c["iou"] for c in checks), 4) if checks else None,
        "flags": ";".join(ev.flags)[:254], "text": (text or "")[:254],
    }, "ok", ev.crs


def with_state(description, state: str):
    """Fill `state` on every Section in the tree that has none. Returns (description, n filled)."""
    filled = 0

    def fix(x):
        nonlocal filled
        if isinstance(x, dict):
            if {"twp", "rng", "sec"} <= x.keys() and not x.get("state"):
                filled += 1
                return {**x, "state": state}
            return {k: fix(v) for k, v in x.items()}
        if isinstance(x, list):
            return [fix(v) for v in x]
        return x
    d = type(description).model_validate(fix(description.model_dump()))
    return d, filled


def _model_spans(text: str) -> dict:
    proc = subprocess.run([str(VENV_PYTHON), str(HERE.parent / "interpreter" / "predict_spans.py"), text],
                          capture_output=True, text=True, encoding="utf-8")
    if proc.returncode:
        sys.exit(proc.stderr[-2000:])
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _describe(row) -> str:
    ac = row["geometry"].area / 4046.8564224
    extra = f", BLM QQ agreement (IoU) {row['blm_iou']}" if row["blm_iou"] is not None else ""
    return (f"placed {row['kind']}, {ac:.3f} ac, in section {row['in_sec_pct']}%{extra}, "
            f"flags {row['flags'] or '-'}")


def main(argv):
    out, state = HERE / "output" / "parcels.shp", None
    if "--out" in argv:
        i = argv.index("--out")
        out, argv = Path(argv[i + 1]), argv[:i] + argv[i + 2:]
    if "--state" in argv:
        i = argv.index("--state")
        state, argv = argv[i + 1].upper(), argv[:i] + argv[i + 2:]
    jobs = []  # (label, desc_id, text, ScrivenerResult)
    if argv[:1] == ["--text-file"]:
        for f in map(Path, argv[1:]):
            pred = _model_spans(f.read_text(encoding="utf-8"))
            res = scrivene_flat(pred["text"], pred["spans"], f.stem)
            jobs.append((f.name, f.stem, pred["text"], res))
    else:
        recs = {r["id"]: r for r in map(json.loads, MASTER.open(encoding="utf-8"))}
        for rid in map(int, argv):
            r = recs[rid]
            res = scrivene(r["text"], spans_from_labels(r["text"], r["label"]), f"master_{rid}")
            jobs.append((f"record {rid}", f"master_{rid}", r["text"], res))

    by_zone: dict = {}  # one shapefile holds one CRS, so each State Plane zone gets its own file
    for label, desc_id, text, res in jobs:
        for w in res.warnings:
            print(f"{label}: warn: {w}")
        if res.description is None:
            print(f"{label}: no description")
            continue
        desc, n = with_state(res.description, state) if state else (res.description, 0)
        if n:
            print(f"{label}: state {state} given for {n} section reference(s) that named none")
        row, why, row_crs = process(desc_id, text, desc)
        if row is None:
            print(f"{label}: skipped, {why}")
            continue
        left_out = sum(("left out" in w or "not added" in w) for w in res.warnings)
        extra = [f"state_given:{state}" if n else None, f"text_left_out:{left_out}" if left_out else None]
        row["flags"] = ";".join(filter(None, [*extra, row["flags"]]))
        by_zone.setdefault(row_crs.to_epsg(), (row_crs, []))[1].append(row)
        print(f"{label}: {_describe(row)}")
    for i, (epsg, (crs, rows)) in enumerate(by_zone.items()):
        path = out if i == 0 else out.with_name(f"{out.stem}_{epsg}{out.suffix}")
        write_parcels(rows, crs, path)
        print(f"wrote {len(rows)} parcel(s) to {path} ({crs.name})")


if __name__ == "__main__":
    main(sys.argv[1:])
