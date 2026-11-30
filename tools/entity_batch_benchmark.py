"""Measure what declaring `thread_safe` buys the entity BFES provider.

The core serializes batch tokenization (`workers = 1`) unless every loaded plugin declares
thread_safe in its config. Before the provider was made stateless it could not declare it, so
asking for N threads produced a single-worker run; this tool keeps that claim honest by
measuring the three configurations side by side.

    python tools/entity_batch_benchmark.py --rounds 7
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import bmes_params  # noqa: E402


def plugin_name() -> str:
    if sys.platform == "win32":
        return "nexaloid_plugin_entity_bmes.dll"
    if sys.platform == "darwin":
        return "nexaloid_plugin_entity_bmes.dylib"
    return "nexaloid_plugin_entity_bmes.so"


def build_plugin(out_path: Path) -> None:
    subprocess.run(
        [
            "zig",
            "build-lib",
            "-O",
            "ReleaseFast",
            "-mcpu",
            "baseline",
            "-dynamic",
            "-lc",
            f"-femit-bin={out_path}",
            str(ROOT / "plugins" / "entity_bmes_plugin.zig"),
        ],
        check=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nexaloid-dir", type=Path, default=ROOT.parent / "Nexaloid")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--corpus", type=Path, default=None)
    args = parser.parse_args()

    corpus = args.corpus or args.nexaloid_dir / "data" / "entity"
    if not corpus.exists():
        raise SystemExit(f"corpus directory not found: {corpus}")

    sys.path.insert(0, str(args.nexaloid_dir / "bindings" / "python" / "src"))
    if sys.platform == "win32":
        os.environ.setdefault(
            "NEXALOID_LIB", str(args.nexaloid_dir / "core" / "zig-out" / "bin" / "nexaloid.dll")
        )
    from nexaloid import Tokenizer  # noqa: E402

    source = ROOT / "data" / "tasks" / "entity_release_combined" / "test.jsonl"
    texts = [json.loads(line)["text"] for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = texts * args.repeats
    chars = sum(len(text) for text in texts)
    print(f"corpus\t{len(texts)} texts\t{chars:,} chars\tthreads={args.threads}\trounds={args.rounds}")

    with tempfile.TemporaryDirectory() as tmp:
        plugin = Path(tmp) / plugin_name()
        build_plugin(plugin)

        def bench(config: dict | None) -> float:
            samples = []
            for _ in range(args.rounds):
                tokenizer = Tokenizer()
                try:
                    if config is not None:
                        tokenizer.load_plugin(plugin, json.dumps(config))
                    start = time.perf_counter()
                    tokenizer.tokenize_batch(texts, thread_count=args.threads)
                    samples.append(time.perf_counter() - start)
                finally:
                    tokenizer.close()
            return statistics.median(samples)

        base = {"artifact": str(bmes_params.ARTIFACT_PUBLIC)}
        no_plugin = bench(None)
        serialized = bench({**base, "thread_safe": False})
        parallel = bench({**base, "thread_safe": True})

    print(f"no plugin\tmedian={no_plugin * 1000:.1f} ms")
    print(f"plugin, thread_safe=false\tmedian={serialized * 1000:.1f} ms")
    print(f"plugin, thread_safe=true\tmedian={parallel * 1000:.1f} ms")
    print(f"speedup from thread_safe\t{serialized / parallel:.2f}x")
    print(f"overhead vs no plugin\t{parallel / no_plugin - 1:+.1%}")
    if parallel >= serialized * 0.98:
        print("NOTE\tthread_safe gave no measurable speedup on this machine")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())