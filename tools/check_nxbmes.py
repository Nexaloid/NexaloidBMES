from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import zlib
from pathlib import Path

import bmes_params
from export_nxbmes import (
    FEATURE,
    HEADER,
    HEADER_V1,
    MAGIC,
    NGRAM_WEIGHTS,
    WEAK_PAIR_CONTEXT_DELTA,
    fnv1a64,
    gate_hash,
)


def plugin_defaults(source: Path) -> dict[str, object]:
    """Read the compiled-in runtime defaults straight out of the Zig plugin."""
    text = source.read_text(encoding="utf-8")
    patterns = {
        "score_per_char": r"const default_score_per_char: f32 = (-?[\d.]+);",
        "edge_penalty": r"const default_edge_penalty: f32 = (-?[\d.]+);",
        "min_margin": r"const default_min_margin: f32 = (-?[\d.]+);",
        "max_candidate_score": r"const max_candidate_score: f32 = (-?[\d.]+);",
        "min_chars": r"const default_min_chars: u32 = (\d+);",
        "max_chars": r"const default_max_chars: u32 = (\d+);",
        "flags": r"const default_flags: u16 = (\d+);",
        "abi_version": r"const abi_version = (\d+);",
    }
    found: dict[str, object] = {}
    for name, pattern in patterns.items():
        match = re.search(pattern, text)
        if match is None:
            raise SystemExit(f"check failed: {name} not found in {source}")
        found[name] = float(match.group(1)) if "." in match.group(1) else int(match.group(1))
    version = re.search(r'const plugin_version = "([\d.]+)";', text)
    if version is None:
        raise SystemExit(f"check failed: plugin version not found in {source}")
    found["plugin_version"] = version.group(1)
    # The provider may only be declared thread_safe while it holds no mutable instance
    # state. Decoder scratch used to live on the plugin, which is exactly the pattern this
    # catches if it ever comes back.
    found["holds_instance_scratch"] = bool(
        re.search(r"plugin\.scratch|scratch:\s*Scratch\s*=", text)
    )
    return found


LEXICON_BLOB_HEADER = struct.Struct("<II")


def inflate_lexicon(stored: bytes) -> bytes:
    """Decode one nxbmes.v3 lexicon section."""
    if len(stored) < 12:
        raise AssertionError("lexicon section too short")
    raw_len, compressed_len = LEXICON_BLOB_HEADER.unpack_from(stored, 0)
    if raw_len == 0 or compressed_len == 0 or 8 + compressed_len > len(stored):
        raise AssertionError("lexicon section header is inconsistent")
    raw = zlib.decompress(stored[8 : 8 + compressed_len])
    assert len(raw) == raw_len, (len(raw), raw_len)
    return raw


def check_nxdict(blob: bytes) -> int:
    if len(blob) < 20 or blob[:8] != b"NXDICT1\0":
        raise AssertionError("invalid embedded NXDICT")
    code_count, state_count, entry_count = struct.unpack_from("<III", blob, 8)
    minimum = 20 + code_count * 4 + state_count * 16
    assert code_count > 0 and entry_count > 0 and state_count > 0 and len(blob) >= minimum
    codepoints = struct.unpack_from(f"<{code_count}I", blob, 20)
    assert all(left < right for left, right in zip(codepoints, codepoints[1:]))
    assert codepoints[-1] <= 0x10FFFF
    base_offset = 20 + code_count * 4
    base = struct.unpack_from(f"<{state_count}I", blob, base_offset)
    check = struct.unpack_from(f"<{state_count}I", blob, base_offset + state_count * 4)
    for child, parent_plus_one in enumerate(check[1:], 1):
        if not parent_plus_one:
            continue
        assert parent_plus_one <= state_count
        parent_base = base[parent_plus_one - 1]
        assert parent_base < child <= parent_base + code_count
    nodes_offset = base_offset + state_count * 8
    for index in range(state_count):
        word_id, score = struct.unpack_from("<If", blob, nodes_offset + index * 8)
        assert word_id <= entry_count and math.isfinite(score)
    return entry_count


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact",
        type=Path,
        default=Path("data/releases/bmes/entity_bmes_perceptron.nxbmes"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/releases/bmes/entity_bmes_perceptron.manifest.json"),
    )
    parser.add_argument("--min-feature-count", type=int, default=70_000)
    parser.add_argument("--min-general-count", type=int, default=10_000)
    parser.add_argument("--min-entity-count", type=int, default=100)
    parser.add_argument("--plugin-source", type=Path, default=bmes_params.PLUGIN_SOURCE)
    args = parser.parse_args()

    payload = args.artifact.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    expected = args.artifact.with_suffix(args.artifact.suffix + ".sha256").read_text(
        encoding="utf-8"
    ).split()[0]
    assert digest == expected
    magic, version = struct.unpack_from("<8sI", payload, 0)
    assert magic == MAGIC and version in {1, 2, 3}
    if version == 1:
        header_size = struct.calcsize(HEADER_V1)
        _, _, count, max_len, general_len, entity_len, record_size = struct.unpack_from(
            HEADER_V1, payload, 0
        )
        gate_capacity = gate_count = 0
        entity_gate_count = entity_gate_min_chars = 0
        pair_capacity = pair_count = triple_capacity = triple_count = 0
    else:
        header_size = struct.calcsize(HEADER)
        (
            _,
            _,
            count,
            max_len,
            general_len,
            entity_len,
            record_size,
            gate_capacity,
            gate_count,
            entity_gate_count,
            entity_gate_min_chars,
            pair_capacity,
            pair_count,
            triple_capacity,
            triple_count,
        ) = struct.unpack_from(HEADER, payload, 0)
    assert count >= args.min_feature_count and max_len == 12
    assert record_size == struct.calcsize(FEATURE) == 32
    offset = header_size
    hashes = []
    wanted = {fnv1a64(name) for name in ("bias", "T=<START>", "lx=B", "ex=B")}
    found = set()
    for _ in range(count):
        record = struct.unpack_from(FEATURE, payload, offset)
        offset += record_size
        hashes.append(record[0])
        found.add(record[0])
        assert all(math.isfinite(value) for value in record[1:6])
    assert hashes == sorted(hashes) and len(hashes) == len(set(hashes))
    assert wanted <= found
    general_stored = payload[offset : offset + general_len]
    offset += general_len
    entity_stored = payload[offset : offset + entity_len]
    offset += entity_len
    # v3 stores each lexicon as [u32 raw_len][u32 compressed_len][zlib][padding], with the
    # header length covering the whole section. Decompress before validating the DAT.
    if version >= 3:
        general_stored = inflate_lexicon(general_stored)
        entity_stored = inflate_lexicon(entity_stored)
    general_count = check_nxdict(general_stored)
    entity_count = check_nxdict(entity_stored)
    if version >= 2:
        assert gate_capacity >= 2 and gate_capacity & (gate_capacity - 1) == 0
        gate_slots = struct.unpack_from(f"<{gate_capacity}Q", payload, offset)
        offset += gate_capacity * 8
        assert sum(slot != 0 for slot in gate_slots) == gate_count
        gate_firsts = set()
        for key in gate_slots:
            if not key:
                continue
            raw = key - 1
            value = raw & ~(1 << 63)
            gate_firsts.add(value >> 42 if raw & (1 << 63) else value >> 21)
        # The plugin stores one group per distinct first codepoint in a u16-indexed
        # table; a model above this bound cannot be loaded by the runtime.
        assert len(gate_firsts) <= 0xFFFF, len(gate_firsts)
        print(f"gate_first_groups\t{len(gate_firsts)}")
        for key in gate_slots:
            if not key:
                continue
            index = gate_hash(key) & (gate_capacity - 1)
            while gate_slots[index] != key:
                assert gate_slots[index] != 0
                index = (index + 1) & (gate_capacity - 1)
        ngram_tables = []
        for capacity, ngram_count in ((pair_capacity, pair_count), (triple_capacity, triple_count)):
            assert capacity >= 2 and capacity & (capacity - 1) == 0 and ngram_count <= capacity // 2
            table = struct.unpack_from(f"<{capacity}Q", payload, offset)
            offset += capacity * 8
            ngram_tables.append((table, ngram_count, capacity))
        for table, ngram_count, capacity in ngram_tables:
            assert sum(key != 0 for key in table) == ngram_count
            for key in table:
                if not key:
                    continue
                index = gate_hash(key) & (capacity - 1)
                while table[index] != key:
                    assert table[index] != 0
                    index = (index + 1) & (capacity - 1)
        ngram_weight_size = struct.calcsize(NGRAM_WEIGHTS)
        for capacity in (pair_capacity, triple_capacity):
            for index in range(capacity):
                weights = struct.unpack_from(NGRAM_WEIGHTS, payload, offset + index * ngram_weight_size)
                assert all(math.isfinite(value) for value in weights)
            offset += capacity * ngram_weight_size
        assert entity_gate_count > 0 and entity_gate_min_chars >= 2
        failure = struct.unpack_from(f"<{entity_gate_count}I", payload, offset)
        offset += entity_gate_count * 4
        outputs = payload[offset : offset + entity_gate_count]
        offset += entity_gate_count
        assert len(outputs) == entity_gate_count
        assert all(value < entity_gate_count for value in failure)
        assert set(outputs) <= {0, 1}
    assert offset == len(payload)
    assert general_count >= args.min_general_count
    assert entity_count >= args.min_entity_count

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    assert manifest["artifact_sha256"] == digest
    assert manifest["feature_count"] == count
    assert manifest["general_lexicon_size"] == general_count
    assert manifest["entity_lexicon_size"] == entity_count
    assert manifest["artifact_format"] == f"nxbmes.v{version}"
    if version >= 2:
        gate = manifest["proposal_gate"]
        assert gate["capacity"] == gate_capacity
        assert gate["pair_count"] + gate["triple_count"] == gate_count
        assert gate["strategy"] == "context-refined"
        assert gate["weak_pair_context_delta"] == WEAK_PAIR_CONTEXT_DELTA
        entity_gate = manifest["entity_gate"]
        assert entity_gate["state_count"] == entity_gate_count
        assert entity_gate["min_chars"] == entity_gate_min_chars
        ngrams = manifest["ngram_tables"]
        assert ngrams["weight_record_size"] == ngram_weight_size
        assert ngrams["pair_capacity"] == pair_capacity and ngrams["pair_count"] == pair_count
        assert ngrams["triple_capacity"] == triple_capacity and ngrams["triple_count"] == triple_count
    distribution = manifest["distribution"]
    assert distribution["scope"] in {"internal", "public"}
    if distribution["scope"] == "public":
        assert distribution["license_spdx"] != "NOASSERTION"

    # The manifest must describe the binary that ships with it. Before this block the
    # plugin defaults existed only as Zig constants, so docs, bindings and checks each
    # repeated literals and could drift silently.
    #
    # Version 1 artifacts predate the proposal gate and the current exporter, so their
    # manifests have no runtime block; only the shipped v2 format is held to it.
    runtime = manifest.get("runtime")
    if version == 1:
        print("artifact_version\t1\tlegacy format; runtime block not applicable")
        assert runtime is None, "a v1 manifest should not claim a v2 runtime block"
    else:
        assert runtime is not None, "manifest is missing the runtime block; re-run export_nxbmes.py"
        assert runtime == bmes_params.RUNTIME, "manifest runtime drifted from bmes_params.RUNTIME"
    if args.plugin_source.exists():
        defaults = plugin_defaults(args.plugin_source)
        for key in ("score_per_char", "edge_penalty", "min_margin", "max_candidate_score",
                    "min_chars", "max_chars", "flags", "abi_version", "plugin_version"):
            assert defaults[key] == bmes_params.RUNTIME[key], (
                f"plugin {key} {defaults[key]!r} != bmes_params.RUNTIME {bmes_params.RUNTIME[key]!r}"
            )
        assert not defaults["holds_instance_scratch"], (
            "the plugin holds mutable instance scratch, so it cannot be declared thread_safe"
        )
        assert bmes_params.RUNTIME["thread_safe"] is True
        print(
            f"plugin_defaults\tmin_margin={defaults['min_margin']}"
            f"\tabi_version={defaults['abi_version']}\tplugin_version={defaults['plugin_version']}"
            f"\tthread_safe={bmes_params.RUNTIME['thread_safe']}"
        )
    else:
        print(f"plugin_defaults\tskipped\t{args.plugin_source} not found")

    # The proposal gate's slot capacity is baked into the artifact; overflowing it turns
    # into an init failure, so surface the margin while there is still room to raise it.
    if version >= 2:
        gate = manifest["proposal_gate"]
        used = gate.get("slots_used", gate["pair_count"] + gate["triple_count"])
        headroom = (gate["capacity"] - used) / gate["capacity"]
        print(f"proposal_gate\tused={used}/{gate['capacity']}\theadroom={headroom:.2%}")
        if headroom < bmes_params.GATES["min_proposal_gate_headroom"]:
            print(
                f"WARNING\tproposal gate headroom {headroom:.2%} is below "
                f"{bmes_params.GATES['min_proposal_gate_headroom']:.0%}; raise the gate capacity "
                "at export time before adding more entity terms"
            )

    print("nxbmes_ok")
    print(f"sha256\t{digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
