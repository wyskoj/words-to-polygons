"""Run the NER model on one text and print {"text", "spans"} as JSON. Needs the torch venv.

    python predict_spans.py "text..."
"""
import importlib.util
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("predict_mod", HERE.parent / "ner" / "predict.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

text = " ".join(" ".join(sys.argv[1:]).split())  # training texts are single-line
tok = AutoTokenizer.from_pretrained(mod.MODEL_DIR)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForTokenClassification.from_pretrained(mod.MODEL_DIR).eval().to(device)
spans = mod.predict(text, tok, model, device)
sys.stdout.reconfigure(encoding="utf-8")
print(json.dumps({"text": text, "spans": [list(s) for s in spans]}))
