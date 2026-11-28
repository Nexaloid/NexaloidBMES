"""Probe an open-source Chinese NER model against our entity labels.

Runs a Hugging Face token-classification model over a label JSONL file
(``{"text": ..., "spans": [[start, end, type], ...]}``) and reports per-type
precision / recall / F1 plus throughput, so a candidate model can be judged on
our own finance data instead of its paper numbers.

Run it with an environment that has ``torch`` and ``transformers`` installed
(for example the copied HeraldGlyph runtime under ``F:\\Data\\CLS\\tools\\python``).
"""

from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer


def normalize_label(label: str) -> str | None:
    if label == "O" or label.startswith("I-"):
        return None
    return label[2:] if label[1:2] == "-" else label


def extract_spans(offsets, labels, type_map: dict[str, str], keep: set[str]):
    spans = []
    current = None
    for (start, end), label in zip(offsets, labels):
        if start == end:
            continue
        if label.startswith("B-"):
            if current:
                spans.append(current)
            current = [start, end, label[2:]]
        elif label.startswith("S-"):
            if current:
                spans.append(current)
                current = None
            spans.append([start, end, label[2:]])
        elif label.startswith("I-") and current and label[2:] == current[2]:
            current[1] = end
        else:
            if current:
                spans.append(current)
                current = None
    if current:
        spans.append(current)
    return [(s, e, type_map.get(t, t)) for s, e, t in spans if type_map.get(t, t) in keep]


def prf(tp: int, fp: int, fn: int):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe a NER model against our labels.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--types", default="ORG,LOC,PER", help="gold types to score")
    parser.add_argument("--type-map", default='{"company":"ORG","government":"ORG","organization":"ORG","name":"PER","address":"LOC","scene":"LOC"}')
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    keep = {item.strip() for item in args.types.split(",") if item.strip()}
    type_map = json.loads(args.type_map)

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(args.model).to(args.device).eval()
    id2label = model.config.id2label

    rows = [json.loads(line) for line in args.cases.read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = [row["text"] for row in rows]
    predictions: list[list[tuple[int, int, str]]] = []

    started = time.time()
    for index in range(0, len(texts), args.batch_size):
        batch = texts[index:index + args.batch_size]
        encoded = tokenizer(
            batch,
            return_offsets_mapping=True,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        offsets = encoded.pop("offset_mapping").tolist()
        encoded = {key: value.to(args.device) for key, value in encoded.items()}
        with torch.no_grad():
            logits = model(**encoded).logits
        for row_offsets, row_ids in zip(offsets, logits.argmax(-1).tolist()):
            labels = [id2label[value] for value in row_ids]
            predictions.append(extract_spans(row_offsets, labels, type_map, keep))
    elapsed = time.time() - started

    results = {}
    for entity_type in sorted(keep):
        tp = fp = fn = 0
        for row, predicted in zip(rows, predictions):
            gold = {(s, e) for s, e, t in row["spans"] if t == entity_type}
            got = {(s, e) for s, e, t in predicted if t == entity_type}
            tp += len(gold & got)
            fp += len(got - gold)
            fn += len(gold - got)
        results[entity_type] = dict(zip(("tp", "fp", "fn"), (tp, fp, fn)), **dict(zip(("precision", "recall", "f1"), prf(tp, fp, fn))))

    # Boundary-only agreement: how often the span is right even when the type differs.
    tp = fp = fn = 0
    for row, predicted in zip(rows, predictions):
        gold = {(s, e) for s, e, t in row["spans"]}
        got = {(s, e) for s, e, t in predicted}
        tp += len(gold & got)
        fp += len(got - gold)
        fn += len(gold - got)
    boundary = dict(zip(("tp", "fp", "fn"), (tp, fp, fn)), **dict(zip(("precision", "recall", "f1"), prf(tp, fp, fn))))

    summary = {
        "model": str(args.model),
        "cases": len(rows),
        "device": args.device,
        "sentences_per_second": round(len(rows) / elapsed, 1) if elapsed else None,
        "types": results,
        "boundary_any": boundary,
        "predicted_spans": sum(len(item) for item in predictions),
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        for entity_type, metrics in results.items():
            print(f"{entity_type}: tp={metrics['tp']} fp={metrics['fp']} fn={metrics['fn']} "
                  f"P={metrics['precision']:.3f} R={metrics['recall']:.3f} F1={metrics['f1']:.3f}")
        print(f"boundary-any: tp={boundary['tp']} fp={boundary['fp']} fn={boundary['fn']} "
              f"P={boundary['precision']:.3f} R={boundary['recall']:.3f} F1={boundary['f1']:.3f}")
        print(f"{summary['sentences_per_second']} sent/s on {args.device}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
