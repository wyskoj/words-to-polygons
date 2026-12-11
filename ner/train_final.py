"""Train roberta-base on ALL records in flat_records.jsonl and save the model.
Run prep_data.py first so flat_records.jsonl is current."""
import json, os, time
from pathlib import Path

import torch
from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                          DataCollatorForTokenClassification, Trainer,
                          TrainingArguments)

HERE = Path(__file__).resolve().parent
ANN_DIR = HERE.parent / "annotation"
MODEL = "roberta-base"
OUT_DIR = Path(os.environ.get("W2P_MODEL_DIR", HERE.parent / "models" / "final_all"))
EPOCHS = 80            # Step 3 configuration (CV on 133 records, 2026-11-21: micro 0.801 / macro 0.639)
BATCH = 4
AUGMENT_CASE = True    # also train on UPPER and lower copies of every record
SEED = 42
torch.manual_seed(SEED)

label_names = [l["text"] for l in json.load((ANN_DIR / "doccano_labels.json").open(encoding="utf-8"))]
tags = ["O"] + [f"{p}-{l}" for l in label_names for p in ("B", "I")]
tag2id = {t: i for i, t in enumerate(tags)}
id2tag = {i: t for t, i in tag2id.items()}

records = [json.loads(l) for l in (HERE / "flat_records.jsonl").open(encoding="utf-8")]
tok = AutoTokenizer.from_pretrained(MODEL)
MAX_LEN, STRIDE = 256, 64   # window length including <s> and </s>; tokens shared by neighbouring windows


def window_bounds(n):
    """(start, end) token ranges that cover n tokens with overlapping windows (same as train.py).
    Cut by hand: with transformers 5.18 the tokenizer's return_overflowing_tokens gave only
    the first window plus one short overflow, so the rest of a long record was dropped."""
    body, a = MAX_LEN - 2, 0
    while True:
        b = min(a + body, n)
        yield a, b
        if b == n:
            return
        a = b - STRIDE


def encode(rec):
    text = rec["text"]
    char_run = [-1] * len(text)
    char_lab = ["O"] * len(text)
    for k, (s, e, lab) in enumerate(rec["spans"]):
        for i in range(s, e):
            char_run[i] = k
            char_lab[i] = lab
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    ids = enc["input_ids"]
    labels, prev_run = [], None             # BIO tags over the whole record, then cut into windows
    for s, e in enc["offset_mapping"]:
        run = char_run[s]
        if run == -1:
            labels.append(tag2id["O"])
            prev_run = -1
        else:
            prefix = "I" if run == prev_run else "B"
            labels.append(tag2id[f"{prefix}-{char_lab[s]}"])
            prev_run = run
    out = []
    for a, b in window_bounds(len(ids)):
        input_ids = [tok.cls_token_id] + ids[a:b] + [tok.sep_token_id]    # <s> ... </s>
        out.append({"input_ids": input_ids,
                    "attention_mask": [1] * len(input_ids),
                    "labels": [-100] + labels[a:b] + [-100]})    # -100 on <s> and </s>
    return out


train_recs = list(records)
if AUGMENT_CASE:   # case conversion keeps character offsets, so spans carry over
    for r in records:
        for t in (r["text"].upper(), r["text"].lower()):
            assert len(t) == len(r["text"])
            train_recs.append({"text": t, "spans": r["spans"]})
train_ds = [x for r in train_recs for x in encode(r)]
print(f"records: {len(records)} (+ case copies: {len(train_recs)}) | training windows: {len(train_ds)}"
      f" | batch {BATCH} | epochs {EPOCHS}")

model = AutoModelForTokenClassification.from_pretrained(
    MODEL, num_labels=len(tags), id2label=id2tag, label2id=tag2id)

args = TrainingArguments(
    output_dir=str(OUT_DIR),
    learning_rate=5e-5,
    per_device_train_batch_size=BATCH,
    num_train_epochs=EPOCHS,
    weight_decay=0.01,
    warmup_steps=20,
    save_strategy="no",
    logging_steps=50,
    bf16=True,
    report_to="none",
    seed=SEED,
)
trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                  data_collator=DataCollatorForTokenClassification(tok),
                  processing_class=tok)
t0 = time.time()
trainer.train()
print(f"training time {time.time() - t0:.0f}s")
trainer.save_model(str(OUT_DIR))
tok.save_pretrained(str(OUT_DIR))
print("saved to", OUT_DIR)
