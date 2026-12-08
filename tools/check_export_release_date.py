#!/usr/bin/env python3
"""The release date in the manifest must be a function of the artifact, not of today.

Why this exists: the exporter used to stamp `datetime.date.today()`, so a rebuild that
produced byte-identical output still rewrote the manifest. The CI check
`git diff --exit-code -- data/releases/bmes-public` then failed on every day except the
day the manifest happened to be committed. That is a flaky gate, and the fix has to be
guarded by something that does not itself depend on today's date.

The cases below use synthetic digests and a temporary manifest, so the check is fast and
calendar-independent.

    python tools/check_export_release_date.py
"""

from __future__ import annotations

import datetime
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from export_nxbmes import release_date  # noqa: E402

TODAY = datetime.date.today().isoformat()
OLD = "2020-01-02"


def write_manifest(path: Path, digest: str, released: str) -> None:
    path.write_text(
        json.dumps({"artifact_sha256": digest, "released": released}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def main() -> int:
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="nxbmes-date-") as scratch:
        manifest = Path(scratch) / "manifest.json"

        # 1. Same artifact bytes: keep the recorded date, so a rebuild is a no-op.
        write_manifest(manifest, "aaa", OLD)
        kept = release_date(manifest, "aaa", None)
        if kept != OLD:
            failures.append(f"same digest kept {kept!r}, expected {OLD!r}")

        # 2. New artifact bytes: stamp today, because it is a new release.
        changed = release_date(manifest, "bbb", None)
        if changed != TODAY:
            failures.append(f"changed digest gave {changed!r}, expected {TODAY!r}")

        # 3. An explicit date always wins, including for an unchanged artifact.
        explicit = release_date(manifest, "aaa", "2021-03-04")
        if explicit != "2021-03-04":
            failures.append(f"explicit date gave {explicit!r}")

        # 4. No manifest yet: today.
        missing = Path(scratch) / "absent.json"
        fresh = release_date(missing, "ccc", None)
        if fresh != TODAY:
            failures.append(f"missing manifest gave {fresh!r}, expected {TODAY!r}")

        # 5. A corrupt manifest must not crash the exporter.
        manifest.write_text("{not json", encoding="utf-8")
        recovered = release_date(manifest, "ddd", None)
        if recovered != TODAY:
            failures.append(f"corrupt manifest gave {recovered!r}, expected {TODAY!r}")

    for failure in failures:
        print(f"FAIL {failure}")
    print("release-date rule " + ("PASS" if not failures else "FAIL"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())