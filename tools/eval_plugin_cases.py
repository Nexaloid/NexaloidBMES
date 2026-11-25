"""Evaluate a loaded entity plugin on JSONL cases, at one or more margins.

The cases file uses the BMES training shape: {"text": ..., "spans": [[s, e, type], ...]}.
Only plugin-emitted tokens are scored, so this isolates the runtime candidate path
(proposal gate + margin filter) from the Python decoder.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def load_cases(path: Path) -> list[tuple[str, set[tuple[int, int]]]]:
    cases = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        row = json.loads(raw)
        cases.append((row["text"], {(start, end) for start, end, _ in row["spans"]}))
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description="Score a plugin artifact on JSONL cases.")
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--plugin", type=Path, required=True)
    parser.add_argument("--nexaloid-dir", type=Path, default=Path(__file__).resolve().parents[2] / "Nexaloid")
    parser.add_argument("--margins", default="35,50,80")
    parser.add_argument("--score-per-char", type=float, default=3.0)
    parser.add_argument("--edge-penalty", type=float, default=10.0)
    parser.add_argument("--label", default="artifact")
    parser.add_argument(
        "--sources",
        choices=("plugin", "all"),
        default="plugin",
        help="score only plugin tokens, or every token span in the final stream",
    )
    parser.add_argument(
        "--base-dict",
        type=Path,
        help="base dictionary TSV; with --novel-only, score only spans absent from it",
    )
    parser.add_argument("--novel-only", action="store_true")
    args = parser.parse_args()

    python_src = args.nexaloid_dir / "bindings" / "python" / "src"
    sys.path.insert(0, str(python_src))
    if sys.platform == "win32":
        library = args.nexaloid_dir / "core" / "zig-out" / "bin" / "nexaloid.dll"
    elif sys.platform == "darwin":
        library = args.nexaloid_dir / "core" / "zig-out" / "lib" / "libnexaloid.dylib"
    else:
        library = args.nexaloid_dir / "core" / "zig-out" / "lib" / "libnexaloid.so"
    os.environ.setdefault("NEXALOID_LIB", str(library))

    from nexaloid import Tokenizer  # noqa: PLC0415

    cases = load_cases(args.cases)
    margins = [float(value) for value in args.margins.split(",") if value.strip()]

    base_words: set[str] = set()
    if args.novel_only:
        if not args.base_dict:
            raise SystemExit("--novel-only requires --base-dict")
        with args.base_dict.open(encoding="utf-8") as handle:
            for line in handle:
                if line and line[0] != "#":
                    base_words.add(line.split("\t", 1)[0])

    for margin in margins:
        tokenizer = Tokenizer(dict_path=args.cases.parent / "missing.tsv")
        tokenizer.load_plugin(
            args.plugin,
            json.dumps(
                {
                    "artifact": str(args.artifact),
                    "min_margin": margin,
                    "score_per_char": args.score_per_char,
                    "edge_penalty": args.edge_penalty,
                }
            ),
        )
        true_positive = false_positive = false_negative = 0
        try:
            for text, gold in cases:
                if args.novel_only:
                    gold = {(start, end) for start, end in gold if text[start:end] not in base_words}
                predicted = {
                    (token.start_char, token.end_char)
                    for token in tokenizer.tokenize(text)
                    if args.sources == "all" or token.source == "plugin"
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
            f"{args.label}\tmargin={margin:g}\ttp={true_positive}\tfp={false_positive}\tfn={false_negative}"
            f"\tP={precision:.4f}\tR={recall:.4f}\tF1={f1:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
