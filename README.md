# NexaloidBMES

Broad Chinese entity-noun annotation, BMES boundary training, evaluation, runtime artifact export, and the optional Nexaloid CandidateProvider plugin.

This repository owns the entity data and model lifecycle. The tokenizer core, language bindings, and package publishing stay in the sibling `Nexaloid` repository.

**English** · [中文](README.zh-CN.md)

## Public Release Model

- Task: generic entity boundary detection with `O/B/M/E/S`
- Sources: THUOCL (MIT), JD comments (Apache-2.0), deterministic synthesis
- Data: 37,757 sentences with group-safe train/dev/test splits
- Gazetteer: 74,543 THUOCL terms; 6,959 training entity terms
- Model: averaged structured perceptron with character and gazetteer features
- Quality: dev F1 `0.793487`, test F1 `0.864987`
- Artifact: `data/releases/bmes-public/entity_bmes_perceptron.nxbmes`

## Internal Research Model

- Task: generic entity boundary detection with `O/B/M/E/S`
- Labels: 20 broad entity types; types supervise annotation, while the runtime model predicts boundaries only
- Reviewed data: 1,600 sentences, 2,188 entity spans, 1,065 source-document groups
- Split: source-stratified, group-safe `1280/160/160`
- Model: averaged structured perceptron with character context and two gazetteer feature classes
- Quality: dev F1 `0.492013`, test F1 `0.487973`

The labels are LLM-assisted weak gold, not a production gold standard.

## Layout

```text
data/tasks/entity_llm/             initial LLM labels
data/tasks/entity_llm_reviewed/    earlier review snapshot
data/tasks/entity_llm_reconciled/  final reviewed labels used for training
data/tasks/entity_llm_bmes/        grouped splits and JSON training model
data/tasks/entity_hmm/             legacy PER/LOC/ORG baseline data
data/tasks/entity_release_*/       release-safe labels, splits, and model
data/resources/                    internal and THUOCL MIT gazetteers
data/releases/bmes/                internal research artifact
data/releases/bmes-public/         public Apache-2.0 artifact and notices
tools/                             label, build, train, quality, export
plugins/                           optional Zig BMES CandidateProvider
archive/                           legacy PER/LOC/ORG and lexicon baselines
include/                           Nexaloid plugin ABI header
```

## Verify Current Artifact

```powershell
python tools/check_entity_bmes_quality.py `
  --model data/tasks/entity_release_combined/entity_release_perceptron.json `
  --data-dir data/tasks/entity_release_combined `
  --min-dev-f1 0.79 --min-test-f1 0.86
python tools/check_nxbmes.py `
  --artifact data/releases/bmes-public/entity_bmes_perceptron.nxbmes `
  --manifest data/releases/bmes-public/entity_bmes_perceptron.manifest.json `
  --min-feature-count 14000 --min-general-count 74000 --min-entity-count 6900
python tools/plugin_integration_check.py --nexaloid-dir ..\Nexaloid
python tools/entity_batch_benchmark.py
python tools/check_lexicon_compression.py
```

`plugin_integration_check.py` builds the provider, asserts it is byte-identical to the copy in `Nexaloid/tools/`, checks precision and recall floors, and proves serial and 8-thread batch runs agree token for token. `entity_batch_benchmark.py` measures what `thread_safe` buys.

## Runtime Limits

The proposal gate stores one group per distinct first codepoint. The runtime
supports up to 65,535 groups; `check_nxbmes.py` prints `gate_first_groups`
and rejects artifacts above that bound. Models with a few hundred groups are
normal once the entity lexicon grows, so do not assume the older 255-group
ceiling.

The gate's **slot capacity** is separate and is fixed at export time: when the context-refined
pattern set outgrows it the provider fails to initialise rather than degrading. `check_nxbmes.py`
prints `proposal_gate used=N/capacity` and warns below 10% headroom. The public artifact currently
uses 16 of 32 slots.

## Rebuild Model

The checked-in combined splits and gazetteer are sufficient for deterministic
retraining; no external corpus is required for this step:

The manifest's `released` date is a function of the artifact, not of the day the exporter ran:
an export that reproduces the same bytes keeps the recorded date, and only new artifact bytes get
today's date (or `--released YYYY-MM-DD` when a release needs to pin it). Without that rule the CI
check `git diff --exit-code` failed on every day except the release day; `tools/check_export_release_date.py`
guards the rule with calendar-independent cases.

```powershell
python tools/train_entity_llm_perceptron.py `
  --data-dir data/tasks/entity_release_combined `
  --out data/tasks/entity_release_combined/entity_release_perceptron.json `
  --generic --epochs 15 --seed 23 --min-abs 0.10 `
  --gazetteer data/resources/lexicon_thuocl_mit.txt `
  --gazetteer-max-word-len 12 `
  --train-entity-gazetteer-min-count 2
python tools/export_nxbmes.py `
  --model data/tasks/entity_release_combined/entity_release_perceptron.json `
  --out data/releases/bmes-public/entity_bmes_perceptron.nxbmes `
  --manifest data/releases/bmes-public/entity_bmes_perceptron.manifest.json `
  --distribution public --license-spdx Apache-2.0
```

Regenerating the source labels and splits additionally requires a THUOCL
checkout. The default is `G:/WordHub/THUOCL`; use `--thuocl-root` elsewhere:

```powershell
python tools/build_release_safe_entity_data.py --thuocl-root G:/WordHub/THUOCL
python tools/build_entity_llm_bmes.py `
  --input-dir data/tasks/entity_release_labels `
  --out-dir data/tasks/entity_release_bmes
python tools/merge_release_safe_bmes.py
```

## LLM Annotation

`tools/label_entity_nouns_llm.py` supports DeepSeek JSON annotation, retry, resume, review, span repair, and source-group backfill. It requires `DEEPSEEK_API_KEY` for live annotation. Existing checked-in labels can be rebuilt and trained without API access.

Raw WordHub corpora are not copied into this repository. Their paths, hashes, source IDs, and license notes are recorded in label manifests.

## Build Plugin

```powershell
zig build-lib -O ReleaseFast -mcpu baseline -dynamic -lc --name nexaloid_plugin_entity_bmes plugins/entity_bmes_plugin.zig
```

Load it from Nexaloid:

```json
{"artifact":"data/entity/entity_bmes_perceptron.nxbmes","score_per_char":3.0,"edge_penalty":10.0,"min_margin":35.0,"min_chars":2,"max_chars":64,"flags":4,"thread_safe":true}
```

`manifest["runtime"]` carries these values, and the Python and Node bindings build the config for you (`entity_plugin_config()` / `entityPluginConfig()`), so callers should not repeat literals; `check_nxbmes.py` diffs that block against the plugin's compiled-in constants.

The provider also exports `nx_plugin_default_config_json`, so the correct keys are discoverable at
runtime instead of only in this README: `nx_plugin_default_config_at(engine, index, ...)` returns
them, and the Python binding surfaces the same through `Tokenizer.plugins()`.

Pass JSON rather than a bare artifact path: `thread_safe` can only be declared in the config. The provider holds no mutable state after init (the model is read-only and decoder scratch is per call), so it is safe to declare, and without it the core keeps batch tokenization on one worker — measured 1.26x slower on an 8-thread batch over 11,790 texts. `tools/entity_batch_benchmark.py` reproduces that number.

The plugin mmaps one self-contained `.nxbmes` containing hashed perceptron weights plus general/entity NXDICT tries. Candidates below `min_margin` or already present in the general lexicon are rejected; accepted scores use the normalized model margin rather than entity length and are capped at `400`. Unicode whitespace and punctuation are hard boundaries, except internal `·`, `-`, `‐`, `‑`, `&`, and `/` between letters or digits. It uses CandidateProvider ABI v2 to reuse the core scanner's character view.

The two conservative filters (`min_margin` and the proposal gate) make this a precision instrument: measured runtime precision is `0.9355`/`0.9204` (dev/test) with recall `0.1815`/`0.1946`, against a model whose own test F1 is `0.8650`. `plugin_integration_check.py` enforces a floor on both sides so the feature cannot silently decay into a no-op.

## Artifact Format and Size

The public artifact is `nxbmes.v3`: the two NXDICT lexicon blobs are stored as
`[u32 raw_len][u32 compressed_len][zlib bytes][padding to 8]`, and the header layout is
unchanged from v2. v2 artifacts still load, so already-published domain bundles keep working.

Measured on the release model:

| format | size | load |
|---|---:|---:|
| `nxbmes.v2` (raw lexicons) | 10,726,444 B | 68.7 ms |
| `nxbmes.v3` (zlib lexicons) | 2,781,044 B | 82.8 ms |

**74.1% smaller (3.86x)**, decoding identical token-for-token on the eval sentences, for +14 ms
of load time.

Where the bytes actually are matters for anyone optimizing this: the general lexicon is 80.5% of
the v2 artifact and the feature records only 4.2%, so quantizing weights to f16 would have saved
1.3%. Compressing the lexicons is the lever. `tools/check_lexicon_compression.py` re-measures all
of this and asserts the equivalence.

`--no-compress-lexicons` still emits v2 for tooling that predates v3.

## Release for Nexaloid

The release workflow publishes the immutable `bmes-public` artifact. It is
trained only from THUOCL (MIT), JD comments (Apache-2.0), and deterministic
synthetic examples. The same artifact, manifest, license, and third-party
notices are bundled directly in Nexaloid packages.

## Data Licensing

The Apache-2.0 `LICENSE` covers repository code only. Dataset and gazetteer licensing is source-specific; see [data/README.md](data/README.md). The current mixed-source training data and WordHub gazetteer must be treated as internal/non-commercial until every upstream source is cleared.
