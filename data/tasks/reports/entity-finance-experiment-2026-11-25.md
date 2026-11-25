# 金融实体数据增强实验（2026-11-25）

目标：用 500 句金融新闻 LLM 标签增强实体模型，在不回退通用质量的前提下提升金融实体识别。

结论：**金融数据不能并入通用模型**。通用 test 门（≥0.86）在全部增强配置下都无法保住，而金融收益很大——这指向「双模型」而不是「混合训练」。

## 数据

| 项 | 值 |
|---|---|
| 金融标签 | `data/tasks/entity_llm/finance_news_labels.jsonl`，500 句 / 1,150 实体 / 444 组 |
| 通用基线数据 | `data/tasks/entity_release_combined`（train 29,899 / dev / test） |
| 切分 | 金融标签按 group 哈希留出 10%：train 454 句 / holdout 46 句 |
| dev/test | **逐字节未改动**，保证可比 |

评估脚本：`tools/eval_entity_cases.py`；增强数据构建：`tools/prepare_finance_bmes_augmentation.py`。

## 结果

| 配置 | dev F1 | test F1 | 金融 holdout F1 |
|---|---:|---:|---:|
| 官方模型（基线） | 0.793487 | **0.864987** | 0.116959 |
| +454 金融行，epochs 15 | 0.824459 | 0.809512 | **0.619289** |
| +454 行，epochs 10 | 0.821928 | 0.806832 | 0.588832 |
| +454 行，epochs 8 | 0.818795 | 0.803105 | 0.588832 |
| +454 行，epochs 5 | 0.821309 | 0.801428 | 0.588832 |
| +300 行 | 0.838325 | 0.846831 | 0.567010 |
| +200 行 | 0.844702 | 0.786621 | 0.480874 |
| +100 行 | 0.823377 | 0.803146 | 0.360656 |
| +454 行 +10 条机构锚点 | 0.828982 | 0.813630 | 0.616162 |
| 基础数据 ×3 + 454 行 | 0.351410 | 0.325856 | 0.606383 |

控制组重训（base-only）与线上模型 **SHA 完全一致**（`6A0DEC…`），证明管线无误、差异来自数据。

## 观察

1. 金融收益随数据量单调上升：0.117 → 0.62（约 5 倍），说明标签有效、方向正确。
2. 任何金融增量都会把通用 test 拉低 2–6pp，且与 epoch 无关；降低 epoch、减少行数都救不回来。
3. 基础数据复制 ×3 会摧毁模型（dev 0.35）——复制改变了 gazetteer 特征分布，**不要再用复制来调权重**。
4. 机构边界会被无意破坏：`韩国财政部` 一度退化，加入 10 条机构锚点后恢复；但仍有边界误报（`双龙小计算所`）。

## 判定

- 通用/公开模型：**保持不动**。
- 金融模型：单独训练可以过导出与产物校验，但**过不了运行时集成检查**，不作为 release 产物提交。
- 训练数据与工具已入库，实验可复现。

## 下一步

1. 把金融实体数据扩到 2,000+ 句，优先覆盖机构/部委/公司全称的边界惯例。
2. 为已知边界失败补**负样本锚点**（与 HMM `boundary_guard_rows` 同思路）。
3. 建立金融专属评测集（当前 holdout 仅 46 句，方差太大）。
4. 在上述三点完成前，不上第二个实体产物；完成后再评估「金融专用 artifact + 下游切换」是否值得。

## 追加：扩到 1,500 句（同日）

- 标注扩到 **1,500 句 / 3,529 实体**（ORG 1,812、LOC 818、PER 294、TECH 146、PRODUCT 140…）。
- 金融 holdout 191 句；基座模型在新 holdout 上仍是 F1 **0.1146**。
- 加入 `data/tasks/entity_finance_anchors.jsonl`（12 条机构正例 + 8 条负例），并接入 `prepare_finance_bmes_augmentation.py --anchors`。

| 配置 | dev F1 | test F1 | 金融 holdout F1 |
|---|---:|---:|---:|
| 基座 | 0.793487 | 0.864987 | 0.114583 |
| +1,309 行 + 锚点（e15） | 0.815362 | 0.751130 | **0.650185** |

结论不变，且更明显：金融数据越多，金融收益越大、通用 test 越低。**双模型是唯一可行路线。**

### 新增阻塞：大模型的运行时加载失败

- 用 1,309 行训练的模型导出后，`export_nxbmes.py` 与 `check_nxbmes.py` 全部通过；
- 但 `nx_load_plugin` 返回 `plugin error`；
- 对照：51,086 特征的旧金融模型可正常加载，85,207 特征的新模型失败；
- 已排除的结构因素：特征哈希有序且无重复、gate/pair/triple 计数与声明一致、两个 DAT 无越界、artifact 尾部无冗余字节；
- 因此问题在**插件侧加载校验/解析**（疑似规模边界），需要单独排查，不能靠数据侧绕过。

在修复前，金融 artifact 不进入 release 目录，也不接下游。

## 修复：ProposalGate 组表容量（2026-11-25）

### 根因

插件把 proposal gate 按「首字符」分组，组表是固定数组且 BMP 索引只有一个字节：

```zig
groups: [256]Group,      // 最多 255 组
bmp_groups: []u8,        // 组索引 + 1 存 u8
```

`ensureGroup` 在组数达到 255 时返回 `error.BadArtifact`，核心侧统一报 `plugin error`。

组数由模型触发词的首字符决定，与特征数量级无关：

| artifact | gate 触发 | 首字符组数 | 旧插件 |
|---|---:|---:|---|
| 公开模型 | 238 | **15** | 可加载 |
| 金融 v2（1,309 行） | 708 | **405** | `BadArtifact` |

同一份数据在 500 句（51,086 特征）时只有 238 个触发、组数未超限，所以此前一直能加载——规模扩大后才暴露。

### 修复

`plugins/entity_bmes_plugin.zig`：

- `groups` 改为按触发数动态分配的 `[]Group`，`group_count` 升为 `u32`；
- BMP 组索引 `bmp_groups` 由 `u8` 升为 `u16`，`ensureGroup`/`groupIndex` 返回 `u32`；
- `deinit` 同步释放 `groups`；
- 组数上限随触发上限升到 65,535，`check_nxbmes.py` 增加 `gate_first_groups` 断言（≤ 0xFFFF）。

交付副本 `Nexaloid/tools/entity_bmes_plugin.zig` 已同步，两份 SHA-256 一致（`67079d70…`）。

### 验证

| 检查 | 结果 |
|---|---|
| 金融 v2（85,207 特征）加载 | ✅ 正常，可输出 plugin token |
| 公开模型 `plugin_integration_check` | ✅ dev precision 0.935526 / test 0.920386（与修复前逐位一致） |
| 金融 artifact `plugin_integration_check` | ✅ dev precision 0.964067 / test 0.917349 |
| `check_nxbmes`（公开 / 金融） | ✅ `gate_first_groups` 15 / 405，均通过 |
| `Nexaloid` 插件集成检查 | ✅ `plugin integration checks passed` |

修复后金融 artifact 已具备部署条件；是否启用金融专用产物与下游切换，另行决策。

## 扩到 3,000 句与最终模型（同日）

### 数据

标注扩到 **3,000 句 / 7,154 实体**（ORG 3,517、LOC 1,786、PER 647、TECH 286、PRODUCT 264…），
按 group 留出 10% 作金融 holdout（**364 句**），金融训练行 2,636，dev/test 逐字节未动。

### 锚点修正

首轮锚点里 `欧盟委员会`、`日本财务省`、`德国财政部`、`中国外交部`、`美国财政部`
的 span 偏移写成了 0–6，实际都是 5 字（0–5）。锚点重复 20 次后这个错误被放大，
模型开始输出 `欧盟委员会发`。修正偏移、并把锚点改成带 `text` 的实体格式后，
`prepare_finance_bmes_augmentation.py` 的校验可以挡住这类错误。

### 训练结果

| 配置 | dev F1 | test F1 | 金融 holdout F1 |
|---|---:|---:|---:|
| 基座 | 0.7935 | 0.8650 | 0.1146 |
| 1,309 行 + 锚点 | 0.8154 | 0.7511 | 0.6502 |
| 2,636 行 + 锚点（修正后） | 0.8194 | 0.8160 | **0.7275** |

### 运行时（真实插件）

| margin | P | R | F1 |
|---:|---:|---:|---:|
| 20 | 0.8164 | 0.4268 | 0.5605 |
| 35 | 0.8359 | 0.4053 | 0.5459 |
| 50 | 0.8754 | 0.3725 | 0.5226 |
| **80（生产口径）** | **0.9144** | **0.2563** | **0.4004** |

相对 1,500 句版本：margin 35 的 F1 由 0.4653 → 0.5459（+17%），margin 80 由 0.3053 → 0.4004（+31%）。

### 产物与门

| 项 | 值 |
|---|---|
| 模型 | `data/tasks/entity_finance/entity_finance_perceptron.json`（SHA `367e7dd5…`） |
| 产物 | `data/releases/bmes-finance/entity_bmes_finance.nxbmes`（SHA `6ee5a634…`，122,632 特征，714 组） |
| `plugin_integration_check` | ✅ dev precision 0.968641 / test 0.946458 |
| `check_finance_entity_quality` | ✅ decoder F1 0.7275 / runtime margin 80 P 0.9144 F1 0.4004 |
| `check_nxbmes` | ✅ `gate_first_groups` 714 |

产物目录被 `data/releases/*` 忽略，不入库；用 `data/tasks/entity_finance/manifest.json`
里的 `export_command` 可逐字节重建。

## 扩到全语料 7,500 句（v4）

冻结语料可抽句共 7,595 句，全部标完：**7,500 句 / 17,646 实体**（ORG 8,716、LOC 4,280、PER 1,600、
TECH 696、PRODUCT 650…），训练 6,603 / holdout 897。

| 配置 | dev F1 | test F1 | 金融 holdout F1 |
|---|---:|---:|---:|
| 基座 | 0.7935 | 0.8650 | 0.1146 |
| 2,636 行 | 0.8194 | 0.8160 | 0.7275 |
| **6,603 行（v4）** | 0.7961 | 0.8356 | **0.7648** |

运行时（v4，真实插件）：

| margin | P | R | F1 |
|---:|---:|---:|---:|
| 20 | 0.8402 | 0.4845 | 0.6146 |
| 35 | 0.8574 | 0.4750 | 0.6113 |
| 50 | 0.8737 | 0.4518 | 0.5956 |
| **80（生产口径）** | **0.9181** | **0.3955** | **0.5528** |

相对 2,636 行版本：margin 80 的 F1 由 0.4004 → 0.5528（+38%），召回 0.2563 → 0.3955。

### 集成检查修复：expected 计算改为分段

v4 首次跑 `plugin_integration_check` 时在 `团队计划前往\ufeff中国开展调研。` 上失败：
检查脚本用**全文本解码**计算 expected（BOM 被并进 span，起点 6），而运行时按硬边界分段解码（起点 7）。
这不是插件缺陷，是检查脚本的 expected 与运行时语义不一致。

修复：新增 `runtime_segments()`，按插件的硬边界规则切段，逐段构建特征、解码、再映射回全局偏移，
并删除已不再使用的 `HARD_BOUNDARY_FEATURE` 注入。

回归验证（修复前后对比）：

| artifact | 修复前 | 修复后 |
|---|---|---|
| 公开模型 | dev P 0.935526 / test P 0.920386 | **完全相同** |
| v3r2 金融 | dev P 0.968641 / test P 0.946458 | **完全相同** |
| v4 金融 | 失败（BOM 临界） | ✅ dev P 0.965606 / test P 0.930308 |

### v4 产物

| 项 | 值 |
|---|---|
| 模型 | `data/tasks/entity_finance/entity_finance_perceptron.json`（SHA `6924a486…`，9.5 MB） |
| 产物 | `entity_bmes_finance.nxbmes`（SHA `6c727bf5…`，34.7 MB，187,168 特征，1,010 组） |
| `check_finance_entity_quality` | ✅ decoder F1 0.7648；runtime margin 80 P 0.9181 / F1 0.5528 |
| `check_nxbmes` | ✅ `gate_first_groups` 1010 |




