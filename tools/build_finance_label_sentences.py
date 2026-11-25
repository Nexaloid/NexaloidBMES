"""Build sentence-level labeling input from the frozen finance news corpus.

The labeler reads one row per sentence, so title and content are split
separately instead of being concatenated: joining them made a title without
terminal punctuation merge into the first content sentence and duplicated
entities inside one span unit.

Output rows keep the source document id so the labeler can group sentences from
the same article, which keeps later train/dev splits group-safe.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path


SENTENCE_BREAK = re.compile(r"(?<=[。！？!?；;])")
HAN_OR_WORD = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fffA-Za-z]")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_sentences(text: str, min_chars: int, max_chars: int) -> list[str]:
    out: list[str] = []
    for piece in SENTENCE_BREAK.split(text):
        sentence = " ".join(piece.split()).strip()
        if min_chars <= len(sentence) <= max_chars and HAN_OR_WORD.search(sentence):
            out.append(sentence)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract labelable finance news sentences.")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path(
            r"E:\Finowth\FinowthNexaloid\state\regression"
            r"\entity-finance-news-20260714T163347Z_20260715T163347Z.jsonl.gz"
        ),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest-out", type=Path)
    parser.add_argument("--min-chars", type=int, default=8)
    parser.add_argument("--max-chars", type=int, default=120)
    parser.add_argument("--max-docs", type=int, default=0)
    args = parser.parse_args()

    if not args.corpus.is_file():
        raise FileNotFoundError(args.corpus)

    seen: set[str] = set()
    rows: list[dict] = []
    documents = 0
    with gzip.open(args.corpus, "rt", encoding="utf-8") as handle:
        for raw in handle:
            row = json.loads(raw)
            documents += 1
            doc_key = f"{row.get('source_name', 'unknown')}:{row.get('external_id', documents)}"
            for field in ("title", "content"):
                for sentence in split_sentences(str(row.get(field, "")), args.min_chars, args.max_chars):
                    if sentence in seen:
                        continue
                    seen.add(sentence)
                    rows.append({"id": doc_key, "group_id": doc_key, "text": sentence})
            if args.max_docs and documents >= args.max_docs:
                break

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    manifest = {
        "schema": "nexaloid.finance_label_sentences.v1",
        "corpus": {"path": str(args.corpus), "sha256": sha256_file(args.corpus)},
        "documents": documents,
        "sentences": len(rows),
        "groups": len({row["group_id"] for row in rows}),
        "min_chars": args.min_chars,
        "max_chars": args.max_chars,
        "output": {"path": str(args.out), "sha256": sha256_file(args.out)},
    }
    if args.manifest_out:
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_out.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    print(f"documents\t{documents}")
    print(f"sentences\t{len(rows)}")
    print(f"groups\t{manifest['groups']}")
    print(f"wrote\t{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
