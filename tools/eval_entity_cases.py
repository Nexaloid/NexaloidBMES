"""Evaluate a trained entity model on an arbitrary JSONL case file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lexicon import load_lexicon
from train_entity_llm_perceptron import evaluate, load_cases, print_metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate an entity perceptron model on a case file.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--split", default="cases")
    args = parser.parse_args()

    model = json.loads(args.model.read_text(encoding="utf-8"))
    gazetteer = model.get("gazetteer") or {}
    lexicon_path = Path(gazetteer.get("path", ""))
    max_word_len = int(gazetteer["max_word_len"])
    lexicon = {word for word in load_lexicon(lexicon_path) if 2 <= len(word) <= max_word_len}
    entity_lexicon = set(gazetteer.get("training_entity_words", []))

    metrics = evaluate(
        model["weights"],
        load_cases(args.cases),
        generic=True,
        lexicon=lexicon,
        entity_lexicon=entity_lexicon,
        max_word_len=max_word_len,
    )
    print_metrics(args.split, metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
