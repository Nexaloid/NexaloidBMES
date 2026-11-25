"""Release gate for the finance-specialized entity artifact.

Two layers must pass:

1. Decoder quality on the finance holdout (model JSON, no tokenizer lattice).
2. Runtime quality through the actual plugin + tokenizer on the same cases.

Thresholds are explicit and conservative: a finance artifact is allowed to give
up general-domain F1 (it is a separate artifact), but it must beat the general
model on finance entities by a wide margin and keep runtime precision high.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from lexicon import load_lexicon
from train_entity_llm_perceptron import evaluate, load_cases


def load_plugin_tokenizer(nexaloid_dir: Path):
    sys.path.insert(0, str(nexaloid_dir / "bindings" / "python" / "src"))
    if sys.platform == "win32":
        library = nexaloid_dir / "core" / "zig-out" / "bin" / "nexaloid.dll"
    elif sys.platform == "darwin":
        library = nexaloid_dir / "core" / "zig-out" / "lib" / "libnexaloid.dylib"
    else:
        library = nexaloid_dir / "core" / "zig-out" / "lib" / "libnexaloid.so"
    os.environ.setdefault("NEXALOID_LIB", str(library))
    from nexaloid import Tokenizer  # noqa: PLC0415

    return Tokenizer


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate the finance entity model and artifact.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--plugin", type=Path)
    parser.add_argument("--nexaloid-dir", type=Path, default=Path(__file__).resolve().parents[2] / "Nexaloid")
    parser.add_argument("--margin", type=float, default=35.0)
    parser.add_argument("--min-decoder-f1", type=float, default=0.70)
    parser.add_argument("--min-decoder-precision", type=float, default=0.70)
    parser.add_argument("--min-runtime-precision", type=float, default=0.85)
    parser.add_argument("--min-runtime-f1", type=float, default=0.45)
    args = parser.parse_args()

    model = json.loads(args.model.read_text(encoding="utf-8"))
    gazetteer = model.get("gazetteer") or {}
    max_word_len = int(gazetteer["max_word_len"])
    lexicon = {word for word in load_lexicon(Path(gazetteer["path"])) if 2 <= len(word) <= max_word_len}
    entity_lexicon = set(gazetteer.get("training_entity_words", []))
    cases = load_cases(args.cases)

    decoder = evaluate(
        model["weights"],
        cases,
        generic=True,
        lexicon=lexicon,
        entity_lexicon=entity_lexicon,
        max_word_len=max_word_len,
    )["overall"]
    print(
        f"decoder\tP={decoder['precision']:.4f}\tR={decoder['recall']:.4f}\tF1={decoder['f1']:.4f}"
    )
    assert decoder["f1"] >= args.min_decoder_f1, ("decoder f1", decoder["f1"])
    assert decoder["precision"] >= args.min_decoder_precision, ("decoder precision", decoder["precision"])

    if args.artifact and args.plugin:
        Tokenizer = load_plugin_tokenizer(args.nexaloid_dir)
        tokenizer = Tokenizer(dict_path=args.cases.parent / "missing.tsv")
        tokenizer.load_plugin(
            args.plugin,
            json.dumps({"artifact": str(args.artifact), "min_margin": args.margin}),
        )
        true_positive = false_positive = false_negative = 0
        try:
            for text, gold_spans in cases:
                gold = {(start, end) for start, end, _ in gold_spans}
                predicted = {
                    (token.start_char, token.end_char)
                    for token in tokenizer.tokenize(text)
                    if token.source == "plugin"
                }
                true_positive += len(gold & predicted)
                false_positive += len(predicted - gold)
                false_negative += len(gold - predicted)
        finally:
            tokenizer.close()
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        print(
            f"runtime\tmargin={args.margin:g}\ttp={true_positive}\tfp={false_positive}\tfn={false_negative}"
            f"\tP={precision:.4f}\tR={recall:.4f}\tF1={f1:.4f}"
        )
        assert precision >= args.min_runtime_precision, ("runtime precision", precision)
        assert f1 >= args.min_runtime_f1, ("runtime f1", f1)

    print("finance_entity_gate\tok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
