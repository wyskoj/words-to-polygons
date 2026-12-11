r"""Label a legal description with the trained model.

Usage (PowerShell, venv active):
    python .\ner\predict.py "Commencing at the northeast corner of said section; thence ..."
    Get-Content desc.txt -Raw | python .\ner\predict.py
"""
import os
import sys
from pathlib import Path
import unicodedata

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

MODEL_DIR = os.environ.get("W2P_MODEL_DIR", str(Path(__file__).resolve().parent.parent / "models" / "final_all"))

# Role spans wrap other entities; flattening for training splits them into fragments.
ROLE_LABELS = {"POB", "POC", "TO_REF", "ALONG_REF", "CLOSURE", "EXCEPTION"}
BARRIER_LABELS = {"THENCE", "BEARING", "DISTANCE", "UNIT"}   # never merge across these


def merge_spans(tokens):
    """tokens: list of (start, end, tag) sorted by start. Returns [(start, end, label)]."""
    spans, cur = [], None
    for s, e, tag in tokens:
        if tag == "O":
            if cur:
                spans.append(tuple(cur))
                cur = None
            continue
        prefix, label = tag.split("-", 1)
        if cur and prefix == "I" and label == cur[2]:
            cur[1] = e
        else:
            if cur:
                spans.append(tuple(cur))
            cur = [s, e, label]
    if cur:
        spans.append(tuple(cur))
    return spans


def _is_filler(ch):
    return ch.isspace() or unicodedata.category(ch).startswith("P")


def merge_role_spans(text, spans):
    """Merge same-label role fragments when the gap between them holds only other
    (non-role, non-barrier) entities, whitespace or punctuation. The entities in the
    gap stay as separate spans and end up nested inside the merged role span."""
    spans = sorted(spans)
    merged, i = [], 0
    while i < len(spans):
        s, e, lab = spans[i]
        j = i + 1                       # next span not absorbed into this one
        if lab in ROLE_LABELS:
            k = j
            while k < len(spans):
                ks, ke, klab = spans[k]
                if klab == lab:
                    between = spans[j:k]
                    covered = {c for bs, be, _ in between for c in range(bs, be)}
                    if all(c in covered or _is_filler(text[c]) for c in range(e, ks)):
                        merged.extend(between)
                        e, j, k = ke, k + 1, k + 1
                        continue
                    break
                if klab in ROLE_LABELS or klab in BARRIER_LABELS:
                    break
                k += 1
        merged.append((s, e, lab))
        i = j
    return merged


def build_tree(spans):
    """Nest spans by containment: returns [(start, end, label, children)]."""
    roots, stack = [], []
    for s, e, lab in sorted(spans, key=lambda x: (x[0], -x[1])):
        node = (s, e, lab, [])
        while stack and not (stack[-1][0] <= s and e <= stack[-1][1]):
            stack.pop()
        (stack[-1][3] if stack else roots).append(node)
        stack.append(node)
    return roots


def render(text, nodes, start, end):
    out, pos = [], start
    for s, e, lab, kids in nodes:
        out.append(text[pos:s])
        out.append(f"[{lab}: {render(text, kids, s, e)}]")
        pos = e
    out.append(text[pos:end])
    return "".join(out)


def print_entities(text, nodes, depth=0):
    for s, e, lab, kids in nodes:
        print(f"{'  ' * depth}{lab:18s}{text[s:e]}")
        print_entities(text, kids, depth + 1)


MAX_LEN, STRIDE = 256, 64   # window length including <s> and </s>; tokens shared by neighbouring windows


def window_bounds(n):
    """(start, end) token ranges that cover n tokens with overlapping windows (same as train.py).
    Cut by hand: with transformers 5.18 the tokenizer's return_overflowing_tokens gave only
    the first window plus one short overflow, so the rest of a long text was dropped."""
    body, a = MAX_LEN - 2, 0
    while True:
        b = min(a + body, n)
        yield a, b
        if b == n:
            return
        a = b - STRIDE


def predict(text, tok, model, device):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    best = {}                           # token index -> (distance from the window edge, tag)
    for a, b in window_bounds(len(ids)):
        window = torch.tensor([[tok.cls_token_id] + ids[a:b] + [tok.sep_token_id]], device=device)
        with torch.no_grad():
            pred = model(input_ids=window).logits[0].argmax(-1).tolist()
        for i in range(a, b):           # in an overlap, keep the window where the token sits deepest
            d = min(i - a, b - 1 - i)
            if i not in best or d > best[i][0]:
                best[i] = (d, model.config.id2label[pred[i - a + 1]])   # +1 skips <s>
    tokens = [(offsets[i][0], offsets[i][1], best[i][1]) for i in sorted(best)
              if offsets[i][0] != offsets[i][1]]
    return merge_spans(tokens)


def main():
    if len(sys.argv) > 1:               # arguments win, even when stdin is not a terminal
        text = " ".join(sys.argv[1:])
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        sys.exit(__doc__)
    text = " ".join(text.split())       # training texts are single-line

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR).eval().to(device)
    tree = build_tree(merge_role_spans(text, predict(text, tok, model, device)))

    print(render(text, tree, 0, len(text)))
    print("\n--- entities (nested entities indented) ---")
    print_entities(text, tree)


if __name__ == "__main__":
    main()
