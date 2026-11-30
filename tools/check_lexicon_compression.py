"""Prove the compressed-lexicon format (nxbmes.v3) is size-efficient and behavior-neutral.

The change only alters how the two lexicon blobs are stored, so decoding must be identical
to v2. That is asserted, not assumed: both artifacts are exported, loaded, and their token
streams compared on the real eval sentences. The tool also reports what the compression
actually bought, because the obvious target (quantizing the feature weights) turns out to be
worth ~1% while the lexicons are ~87% of the artifact.

    python tools/check_lexicon_compression.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEXALOID = ROOT.parent / "Nexaloid"
if sys.platform == "win32":
    os.environ.setdefault("NEXALOID_LIB", str(NEXALOID / "core" / "zig-out" / "bin" / "nexaloid.dll"))
elif sys.platform == "darwin":
    os.environ.setdefault("NEXALOID_LIB", str(NEXALOID / "core" / "zig-out" / "lib" / "libnexaloid.dylib"))
else:
    os.environ.setdefault("NEXALOID_LIB", str(NEXALOID / "core" / "zig-out" / "lib" / "libnexaloid.so"))
sys.path.insert(0, str(NEXALOID / "bindings" / "python" / "src"))
sys.path.insert(0, str(ROOT / "tools"))

SENTENCES = [
    "团队计划前往云海数据研究院开展调研。",
    "欧盟委员会发布公告。",
    "韩国财政部公布数据。",
    "美国国务院发表声明。",
    "阿强加入云海数据研究院",
    "【恒通股份在山东成立智力数据科技公司 注册资本5000万】天眼查App显示",
    "央行票据 支持财政部",
    "公司上涨实现季度增长",
    "南京市长江大桥限行通知",
    "患者服用二甲双胍500mg",
    "供应商应于2026年9月完成交付",
    "国家统计局公布三季度宏观经济数据",
]


def plugin_name() -> str:
    if sys.platform == "win32":
        return "nexaloid_plugin_entity_bmes.dll"
    if sys.platform == "darwin":
        return "nexaloid_plugin_entity_bmes.dylib"
    return "nexaloid_plugin_entity_bmes.so"


def export(out: Path, manifest: Path, compress: bool) -> dict:
    command = [
        sys.executable,
        str(ROOT / "tools" / "export_nxbmes.py"),
        "--model",
        str(ROOT / "data" / "tasks" / "entity_release_combined" / "entity_release_perceptron.json"),
        "--out",
        str(out),
        "--manifest",
        str(manifest),
        "--distribution",
        "internal",
    ]
    command.append("--compress-lexicons" if compress else "--no-compress-lexicons")
    subprocess.run(command, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return json.loads(manifest.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentences", type=Path, default=None)
    args = parser.parse_args()

    sentences = SENTENCES
    if args.sentences and args.sentences.is_file():
        sentences = [
            line.split("\t", 1)[0]
            for line in args.sentences.read_text(encoding="utf-8-sig").splitlines()
            if line.strip() and not line.startswith("#")
        ]

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        plugin = work / plugin_name()
        subprocess.run(
            [
                "zig", "build-lib", "-O", "ReleaseFast", "-mcpu", "baseline",
                "-dynamic", "-lc", f"-femit-bin={plugin}",
                str(ROOT / "plugins" / "entity_bmes_plugin.zig"),
            ],
            check=True,
        )

        v2_artifact, v2_manifest = work / "v2.nxbmes", work / "v2.json"
        v3_artifact, v3_manifest = work / "v3.nxbmes", work / "v3.json"
        v2_info = export(v2_artifact, v2_manifest, compress=False)
        v3_info = export(v3_artifact, v3_manifest, compress=True)

        assert v2_info["artifact_format"] == "nxbmes.v2", v2_info["artifact_format"]
        assert v3_info["artifact_format"] == "nxbmes.v3", v3_info["artifact_format"]
        assert v3_info["lexicon_compression"] == "zlib"

        from nexaloid import Tokenizer  # noqa: E402

        def run(artifact: Path) -> tuple[list, float]:
            tokenizer = Tokenizer()
            try:
                start = time.perf_counter()
                tokenizer.load_plugin(plugin, json.dumps({"artifact": str(artifact)}))
                elapsed = time.perf_counter() - start
                return [
                    [(t.text, t.start_char, t.end_char, t.flags) for t in tokenizer.tokenize(text)]
                    for text in sentences
                ], elapsed
            finally:
                tokenizer.close()

        v2_tokens, v2_load = run(v2_artifact)
        v3_tokens, v3_load = run(v3_artifact)

        v2_size = v2_artifact.stat().st_size
        v3_size = v3_artifact.stat().st_size
        print(f"v2\t{v2_size:,} bytes\tload {v2_load * 1000:.1f} ms")
        print(f"v3\t{v3_size:,} bytes\tload {v3_load * 1000:.1f} ms")
        print(f"reduction\t{1 - v3_size / v2_size:.1%}\t({v2_size / v3_size:.2f}x smaller)")
        for name in ("general", "entity"):
            raw = v3_info["lexicon_raw_bytes"][name]
            stored = v3_info["lexicon_stored_bytes"][name]
            print(f"  {name:<8}{raw:>10,} -> {stored:>10,}  ({stored / raw:.1%})")

        assert v3_tokens == v2_tokens, "v3 decoding diverged from v2"
        assert any(flag == 4 for tokens in v3_tokens for _, _, _, flag in tokens), "no entity fired"
        print(f"decode_identical\t{len(sentences)} sentences")
        print(
            f"feature_quantization_would_save\t"
            f"{v2_info['feature_count'] * 10:,} bytes"
            f"\t({v2_info['feature_count'] * 10 / v2_size:.1%} of v2)"
        )
        print("lexicon_compression_ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())