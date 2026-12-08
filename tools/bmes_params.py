"""Canonical runtime parameters and gate floors for the entity BMES pipeline.

These are the values the shipped plugin actually uses. `export_nxbmes.py` writes them into
`manifest["runtime"]`, the bindings read them back to build a plugin config, and
`check_nxbmes.py` diffs them against the plugin's compiled-in constants so a packaged
artifact cannot advertise parameters the binary disagrees with.

Picking one source is not cosmetic: before this module the defaults existed only as Zig
constants, so every caller (docs, bindings, integration checks) either repeated literals or
silently drifted.

Constants that describe *what a good run looks like* live in GATES; constants that describe
*what the artifact is tuned to do* live in RUNTIME.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Plugin defaults, mirrored from plugins/entity_bmes_plugin.zig.
RUNTIME = {
    "score_per_char": 3.0,
    "edge_penalty": 10.0,
    "min_margin": 35.0,
    "min_chars": 2,
    "max_chars": 64,
    "flags": 4,
    "max_candidate_score": 400.0,
    "abi_version": 4,
    "plugin_version": "2026.12.01",
    # The provider holds no mutable state after init, so the host may run batch workers
    # in parallel. Passed to the core in the plugin config, not part of the plugin ABI.
    "thread_safe": True,
}

GATES = {
    # Model-level quality, measured on the release-safe combined splits.
    "min_dev_f1": 0.79,
    "min_test_f1": 0.86,
    # Artifact-level floors.
    "min_feature_count": 14000,
    "min_general_count": 74000,
    "min_entity_count": 6900,
    # Runtime precision/recall of the loaded plugin, measured by plugin_integration_check.
    # The design is deliberately precision-first (two conservative gates), which costs
    # recall: measured 0.1815 dev / 0.1946 test. Without a floor here a future tuning pass
    # could quietly turn the feature into a no-op and every other gate would stay green.
    "min_runtime_precision": 0.90,
    "min_runtime_recall": 0.15,
    "min_runtime_tp": 700,
    # Proposal-gate capacity headroom. The gate's slot capacity is baked into the artifact,
    # so running out is an export-time failure rather than a runtime error. Warn before it
    # gets close.
    "min_proposal_gate_headroom": 0.10,
}

ARTIFACT_PUBLIC = ROOT / "data" / "releases" / "bmes-public" / "entity_bmes_perceptron.nxbmes"
MANIFEST_PUBLIC = (
    ROOT / "data" / "releases" / "bmes-public" / "entity_bmes_perceptron.manifest.json"
)
MODEL = ROOT / "data" / "tasks" / "entity_release_combined" / "entity_release_perceptron.json"
DATA_DIR = ROOT / "data" / "tasks" / "entity_release_combined"
PLUGIN_SOURCE = ROOT / "plugins" / "entity_bmes_plugin.zig"