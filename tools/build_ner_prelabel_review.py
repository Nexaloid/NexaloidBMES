"""Build LLM review input from open-source NER pre-labels.

Runs a HF token-classification NER model over sentences and writes rows in the
``--review-input`` format consumed by ``label_entity_nouns_llm.py``:

    {"id": ..., "group_id": ..., "text": ..., "entities": [{"start","end","type","text"}]}

The review pass then corrects boundaries/types and adds entities the NER model
missed, which measured F1 0.61-0.65 (pre-label) -> 0.78-0.80 (after review) on
the frozen finance holdout.

Run with an environment that has ``torch`` and ``transformers`` (for example the
copied HeraldGlyph runtime under ``F:\\Data\\CLS\\tools\\python``).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

SENTENCE_BREAK = re.compile(r"(?<=[。！？!?；;])")
DATE_TIME_LABELS = {"TIME", "DATE"}


def split_sentences(text: str, min_chars: int, max_chars: int) -> list[str]:
    sentences = []
    for piece in SENTENCE_BREAK.split(text):
        sentence = " ".join(piece.split()).strip()
        if min_chars <= len(sentence) <= max_chars:
            sentences.append(sentence)
    return sentences


def spans_from_ids(offsets, labels, id2label, drop_labels):
    spans = []
    current = None
    for (start, end), label_id in zip(offsets, labels):
        label = id2label[label_id]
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
    return [span for span in spans if span[2] not in drop_labels]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build review input from NER pre-labels.")
    parser.add_argument("--model", type=Path, action="append", required=True,
                        help="one or more NER models; their spans are unioned")
    parser.add_argument("--input", type=Path, required=True, help="JSONL with text or title/content")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=1000, help="max sentences to emit")
    parser.add_argument("--min-chars", type=int, default=8)
    parser.add_argument("--max-chars", type=int, default=120)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--with-entities", type=int, default=0, help="cap on sentences that have NER spans (0 = no cap)")
    parser.add_argument("--without-entities", type=int, default=0, help="cap on sentences without NER spans")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model[0], use_fast=True)

    sentences: list[str] = []
    for raw in args.input.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        row = json.loads(raw)
        if "text" in row:
            sentences.append(str(row["text"]))
        else:
            text = " ".join(str(row.get(field) or "") for field in ("title", "content") if row.get(field))
            sentences.extend(split_sentences(text, args.min_chars, args.max_chars))

    union: list[set[tuple[int, int, str]]] = [set() for _ in sentences]
    for model_dir in args.model:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
        model = AutoModelForTokenClassification.from_pretrained(model_dir).to(args.device).eval()
        id2label = model.config.id2label
        for index in range(0, len(sentences), args.batch_size):
            batch = sentences[index:index + args.batch_size]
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
            for position_offset, (offset, row_ids) in enumerate(
                zip(offsets, logits.argmax(-1).tolist())
            ):
                position = index + position_offset
                for start, end, entity_type in spans_from_ids(offset, row_ids, id2label, DATE_TIME_LABELS):
                    union[position].add((start, end, entity_type))
    predictions = [sorted(spans) for spans in union]

    with_spans = [i for i, spans in enumerate(predictions) if spans]
    without = [i for i, spans in enumerate(predictions) if not spans]
    rng = random.Random(args.seed)
    chosen = []
    chosen.extend(rng.sample(with_spans, min(args.with_entities or len(with_spans), len(with_spans))))
    chosen.extend(rng.sample(without, min(args.without_entities, len(without))))
    chosen = chosen[: args.limit]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for index in chosen:
            text = sentences[index]
            entities = [
                {"start": s, "end": e, "type": t, "text": text[s:e]}
                for s, e, t in predictions[index]
            ]
            row = {"id": f"ner-{index}", "group_id": f"ner-{index}", "text": text, "entities": entities}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1

    print(json.dumps({
        "sentences": len(sentences),
        "with_entities": len(with_spans),
        "without_entities": len(without),
        "written": written,
        "out": str(args.out),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
