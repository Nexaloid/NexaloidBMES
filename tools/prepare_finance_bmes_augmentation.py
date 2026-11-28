"""Build a group-safe augmentation of the release entity dataset with finance labels.

The release dev/test splits stay byte-identical so results remain comparable; only
``train.jsonl`` gains finance rows. A deterministic group split reserves part of
the finance labels as an untouched ``finance_holdout.jsonl`` for measurement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from label_entity_nouns_llm import ENTITY_TYPES


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_row(value: object, location: str, stats: dict | None = None) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{location}: row must be an object")
    text = value.get("text")
    entities = value.get("entities")
    if entities is None and isinstance(value.get("spans"), list):
        entities = [
            {"start": span[0], "end": span[1], "type": span[2]}
            for span in value["spans"]
            if isinstance(span, list) and len(span) == 3
        ]
    group_id = str(value.get("group_id") or value.get("id") or "")
    if not isinstance(text, str) or not text:
        raise ValueError(f"{location}: text must be a non-empty string")
    if not group_id:
        raise ValueError(f"{location}: group_id must be non-empty")
    if not isinstance(entities, list):
        raise ValueError(f"{location}: entities must be a list")
    spans = []
    cursor = 0
    for index, entity in enumerate(entities):
        start, end = entity.get("start"), entity.get("end")
        kind = entity.get("type")
        if type(start) is not int or type(end) is not int or kind not in ENTITY_TYPES:
            raise ValueError(f"{location}: invalid entity {index}")
        # A model occasionally emits a span one character past the text or with
        # a mismatched surface form. Dropping that single entity keeps the rest
        # of the sentence usable instead of failing the whole build.
        if start < cursor or start >= end or end > len(text):
            if stats is None:
                raise ValueError(f"{location}: invalid span {start}:{end}")
            stats["invalid_spans"] = stats.get("invalid_spans", 0) + 1
            continue
        label_text = entity.get("text")
        if label_text is not None and text[start:end] != str(label_text):
            if stats is None:
                raise ValueError(f"{location}: entity text does not match span")
            stats["mismatched_spans"] = stats.get("mismatched_spans", 0) + 1
            continue
        spans.append([start, end, kind])
        cursor = end
    row = {"group_id": group_id, "text": text, "spans": spans}
    if value.get("source"):
        row["source"] = str(value["source"])
    return row


def holdout_group(group_id: str, percent: int) -> bool:
    digest = hashlib.sha256(group_id.encode("utf-8")).digest()
    return digest[0] % 100 < percent


def main() -> int:
    parser = argparse.ArgumentParser(description="Augment release entity data with finance labels.")
    parser.add_argument("--labels", type=Path, action="append", required=True, help="one or more label JSONL files")
    parser.add_argument("--anchors", type=Path, help="convention anchors appended to train only")
    parser.add_argument("--anchor-repeat", type=int, default=1, help="repeat anchors to keep them above noise")
    parser.add_argument("--base-dir", type=Path, default=Path("data/tasks/entity_release_combined"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--holdout-percent", type=int, default=10)
    args = parser.parse_args()

    rows = []
    label_files = []
    skip_stats: dict = {}
    for label_path in args.labels:
        label_files.append({"path": str(label_path), "sha256": sha256(label_path)})
        for line_number, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
            if raw.strip():
                rows.append(normalize_row(json.loads(raw), f"{label_path}:{line_number}", skip_stats))

    train_rows = [row for row in rows if not holdout_group(row["group_id"], args.holdout_percent)]
    holdout_rows = [row for row in rows if holdout_group(row["group_id"], args.holdout_percent)]
    if not train_rows or not holdout_rows:
        raise SystemExit("holdout split produced an empty side")

    anchors: list[dict] = []
    if args.anchors:
        for line_number, raw in enumerate(args.anchors.read_text(encoding="utf-8").splitlines(), 1):
            if raw.strip():
                anchors.append(normalize_row(json.loads(raw), f"{args.anchors}:{line_number}"))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("dev", "test"):
        shutil.copyfile(args.base_dir / f"{split}.jsonl", args.out_dir / f"{split}.jsonl")

    with (args.out_dir / "train.jsonl").open("w", encoding="utf-8", newline="\n") as out:
        for path in (args.base_dir / "train.jsonl",):
            out.write(path.read_text(encoding="utf-8"))
        for row in train_rows + anchors * max(1, args.anchor_repeat):
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    with (args.out_dir / "finance_holdout.jsonl").open("w", encoding="utf-8", newline="\n") as out:
        for row in holdout_rows:
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    def counts(items):
        return dict(sorted(Counter(kind for row in items for _, _, kind in row["spans"]).items()))

    manifest = {
        "schema": "nexaloid.finance_bmes_augmentation.v1",
        "base": {
            split: {"path": str(args.base_dir / f"{split}.jsonl"), "sha256": sha256(args.base_dir / f"{split}.jsonl")}
            for split in ("train", "dev", "test")
        },
        "finance_labels": {"files": label_files, "sentences": len(rows), "skipped": skip_stats},
        "finance_train": {"sentences": len(train_rows), "groups": len({row["group_id"] for row in train_rows}), "type_counts": counts(train_rows)},
        "anchors": {
            "path": str(args.anchors) if args.anchors else "",
            "count": len(anchors),
            "repeat": max(1, args.anchor_repeat),
            "positive": sum(1 for row in anchors if row["spans"]),
            "negative": sum(1 for row in anchors if not row["spans"]),
        },
        "finance_holdout": {
            "path": str(args.out_dir / "finance_holdout.jsonl"),
            "sha256": sha256(args.out_dir / "finance_holdout.jsonl"),
            "sentences": len(holdout_rows),
            "groups": len({row["group_id"] for row in holdout_rows}),
            "type_counts": counts(holdout_rows),
        },
        "holdout_percent": args.holdout_percent,
        "dev_test_unchanged": True,
    }
    with (args.out_dir / "augmentation.json").open("w", encoding="utf-8", newline="\n") as manifest_out:
        manifest_out.write(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(f"finance_train\t{len(train_rows)}")
    print(f"finance_holdout\t{len(holdout_rows)}")
    print(f"base_train\t{sum(1 for _ in (args.base_dir / 'train.jsonl').open(encoding='utf-8'))}")
    print(f"out\t{args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
