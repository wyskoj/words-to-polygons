import json, re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANN_DIR = HERE.parent / "annotation"
OUT = HERE / "flat_records.jsonl"
LABELS_FILE = ANN_DIR / "doccano_labels.json"
MASTER = HERE.parent / "annotation" / "master" / "annotations_master_89.jsonl"
EXCLUDE_FILE = HERE / "exclude_records.json"


def flatten(text, spans):
    """Longest spans painted first, so shorter (more specific) spans overwrite them."""
    chars = [None] * len(text)
    for s, e, lab in sorted(spans, key=lambda x: -(x[1] - x[0])):
        for i in range(s, e):
            chars[i] = lab
    runs, i = [], 0
    while i < len(chars):
        if chars[i] is None:
            i += 1
            continue
        j = i
        while j < len(chars) and chars[j] == chars[i]:
            j += 1
        runs.append([i, j, chars[i]])
        i = j
    return runs

EXCEPT_TRIGGER = re.compile(r"\s*(save\s+and\s+except|less\s+and\s+except|excepting|except)\b", re.I)

def trim_exceptions(spans, text):
    """Every EXCEPTION span keeps only its leading trigger words (EXCEPT, LESS AND EXCEPT,
    SAVE AND EXCEPT, EXCEPTING); the rest of the span is dropped, as are spans with no trigger."""
    keep = []
    for s, e, lab in spans:
        if lab == "EXCEPTION":
            m = EXCEPT_TRIGGER.match(text, s, e)
            if m:
                keep.append((m.start(1), m.end(1), lab))
            continue
        keep.append((s, e, lab))
    return keep

# Key by text so the same description tagged in two files is only counted once.
records = {}
per_file = Counter()
conflicts = []
exclude = set()
if EXCLUDE_FILE.exists():
    exclude = {(x["file"], x["id"]) for x in json.load(EXCLUDE_FILE.open(encoding="utf-8"))}
n_excluded = 0
for f in sorted(ANN_DIR.glob("*.jsonl")) + [MASTER]:
    if f.name.startswith("corpus"):
        continue
    for line in f.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if not r.get("label"):
            continue
        if (f.name, r.get("id")) in exclude:
            n_excluded += 1
            continue
        old = records.get(r["text"])
        if old and sorted(map(tuple, old[1]["label"])) != sorted(map(tuple, r["label"])):
            conflicts.append((old[0], f.name))
            a, b = set(map(tuple, old[1]["label"])), set(map(tuple, r["label"]))
            print(f"WARNING: same text, different labels: {old[0]} id {old[1].get('id')} vs "
                  f"{f.name} id {r.get('id')} -- keeping the latter. "
                  f"only in first: {sorted(a - b)}  only in second: {sorted(b - a)}")
        records[r["text"]] = (f.name, r)
        per_file[f.name] += 1

known = None
if LABELS_FILE.exists():
    known = {l["text"] for l in json.load(LABELS_FILE.open(encoding="utf-8"))}

label_counts, unknown, n_orig, n_flat = Counter(), Counter(), 0, 0
with OUT.open("w", encoding="utf-8") as out:
    for text, (fname, r) in records.items():
        spans = trim_exceptions([tuple(x) for x in r["label"]], text)
        runs = flatten(text, spans)
        n_orig += len(spans)
        n_flat += len(runs)
        for _, _, lab in runs:
            label_counts[lab] += 1
            if known and lab not in known:
                unknown[lab] += 1
        out.write(json.dumps({"source": fname, "text": text, "spans": runs}) + "\n")

print("records per file:", dict(per_file))
print(f"excluded records (exclude_records.json): {n_excluded} of {len(exclude)} listed")
print(f"same-text label conflicts: {len(conflicts)}")
print(f"unique records: {len(records)}")
print(f"original spans: {n_orig}  ->  flat spans: {n_flat}")
print("flat label counts:")
for lab, n in label_counts.most_common():
    print(f"  {lab:18s}{n}")
if unknown:
    print("UNKNOWN LABELS:", dict(unknown))