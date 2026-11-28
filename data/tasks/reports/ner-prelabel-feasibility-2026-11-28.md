# 开源 NER 预标注 + LLM 复核：可行性验证（2026-11-28）

## 结论

**可行，且值得做**，但要把「全量预标注 → 全量 LLM 复核」改成**分档复核 + 弱标签**，
否则 LLM 仍然是瓶颈。

实测要点（897 句冻结 holdout，1,899 个 gold 实体）：

- 开源 NER 单模型：PER **F1 0.905**、LOC 0.711、ORG 0.617（ORG 精度 0.833、召回仅 0.489）；
- GPU 吞吐 **272–300 句/秒**（RTX 3060，batch 64）；
- 与自研 BMES v7 组成双源：**共识 span 精度 0.932**，并集覆盖 **64.7%** 的 gold span；
- 句子分档：**10.6% 可自动采纳**（精度 0.946）、54.8% 需复核、34.6% 无候选（只含 6.1% 实体）。

## 环境

HeraldGlyph 自带的独立运行时已复制到数据仓库：

```text
F:\Data\CLS\tools\python     Python 3.11.9 + torch 2.6.0+cu124（CUDA 可用）
                             + transformers 5.22.1 + onnxruntime 1.20.1
F:\Data\CLS\tools\models\    NER 模型目录（bert4ner-zh 等）
```

注意两点：

1. 系统 Python 3.9 装 `transformers` 会失败（`yaml.dumper` 缺失、dist 损坏），**不要用系统 Python**；
2. `huggingface_hub` 自带的 httpx2 解码器有 bug（`process() takes no keyword arguments`），
   HF 直连也不通；实际下载走 `curl -L` + `https://hf-mirror.com`。大文件务必用 `curl -C -` 续传
   （首次下载被截断到 110MB/406MB，续传后才可用）。

## 候选模型

| 模型 | 实体类型 | 许可 | 获取方式 | 兼容性 |
|---|---|---|---|---|
| `shibing624/bert4ner-base-chinese` | ORG / LOC / PER / TIME | Apache-2.0 | hf-mirror | transformers 直接加载 ✅ 已实测 |
| `uer/roberta-base-finetuned-cluener2020-chinese` | 10 类（company/government/scene/position…） | Apache-2.0（README） | hf-mirror | 直接加载，类型更贴近我们的 ORG/LOC |
| `damo/nlp_raner_named-entity-recognition_chinese-base-news` | PER / LOC / ORG | ModelScope | modelscope.cn | 需要 AdaSeq/CRF 框架，不能直接用 transformers |
| PaddleNLP `uie-base`（ERNIE-UIE） | 零样本、按 schema 抽 | Apache-2.0 | PaddleNLP | 需要 paddle，适合自定义类型但吞吐低 |
| HanLP 2.1 | 多任务 | Apache-2.0（代码） | pip hanlp | 备选 |

已实测的是第一个；它的类型刚好覆盖我们 gold 里 85% 的实体（ORG 1,030 / LOC 357 / PER 169）。

## 实测数据

### 单模型（bert4ner）

| 类型 | tp | fp | fn | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|
| PER | 158 | 22 | 11 | 0.878 | 0.935 | **0.905** |
| LOC | 259 | 113 | 98 | 0.696 | 0.725 | 0.711 |
| ORG | 504 | 101 | 526 | 0.833 | 0.489 | 0.617 |
| boundary-any | 940 | 217 | 959 | 0.812 | 0.495 | 0.615 |

ORG 的漏检集中在金融专有机构（交易所、监管机构、境外公司），正是我们 gold 数据的长处。

### 与自研 BMES v7 的互补（同一 holdout，margin 90）

| 组合 | tp | fp | fn | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|
| 双源共识（NER ∩ BMES） | 441 | 32 | 1458 | **0.932** | 0.232 | 0.372 |
| 仅 NER | 499 | 185 | 1400 | 0.730 | 0.263 | 0.386 |
| 仅 BMES | 288 | 48 | 1611 | 0.857 | 0.152 | 0.258 |
| 并集覆盖 gold | 1228 | – | – | – | **0.647** | – |

### 句子分档（决定 LLM 工作量）

| 档 | 句子占比 | 含 gold 占比 | 候选精度 | 建议处理 |
|---|---:|---:|---:|---|
| A 共识、无分歧 | 10.6% | 10.2% | 0.946 | 自动采纳，不进 LLM |
| B 有候选、有分歧 | 54.8% | 83.7% | 0.809 | LLM 复核候选 |
| C 完全没有候选 | 34.6% | 6.1% | – | 抽样 10–25% 兜底 |

## 推荐流水线

```
Stage 0  分句（已有：4.4M 句，来自 1.32M 篇）
Stage 1  NER 批量预标注（GPU，~300 句/秒 → 全量约 4–5 小时）
Stage 2  候选合并：NER ∪ BMES ∪ 词典，按 A/B/C 分档
Stage 3  LLM 复核：
           - A 档直接采纳
           - B 档整句复核（提示词只给候选，要求增删改）
           - C 档抽样 10–25%
Stage 4  训练：
           - 弱标签（NER 全量，不复核）预训练
           - gold + 复核结果微调
           - 在冻结 holdout 上评估，与 v7 对比
```

按 4.4M 句估算：

| 环节 | 规模 | 耗时 |
|---|---:|---:|
| NER 预标注 | 4.4M 句 | 4–5 h（单卡） |
| LLM 复核（只做 B 档） | 2.4M 句 | 不现实，需限量 |
| LLM 复核（本轮 5 万句） | 5 万 | 8–14 h |
| 弱标签训练 | 50–100 万句 | 1–2 h |

结论：**全量复核不现实**，正确姿势是「弱标签打底 + 小规模高质量复核校准」。
先做 5 万句复核，验证「复核型提示词」的吞吐与质量，再决定是否扩量。

## 风险

1. **类型覆盖**：开源模型只有 ORG/LOC/PER(/TIME)，TECH、PRODUCT、LAW、EVENT 等 15% 实体仍需 LLM 或规则；
2. **ORG 召回 0.49**：金融专有机构漏检多，弱标签训练能补一部分，但需要 gold 校准；
3. **噪声**：NER 单独当标签时精度约 0.8（ORG）/0.7（LOC），直接混入训练会拉低精度——要按置信度加权或只用于召回扩充；
4. **许可**：bert4ner 为 Apache-2.0；CCKS 金融数据集是 CC-BY-SA-NC（非商用）。按当前要求先不做合规取舍，但记录在案；
5. **环境**：必须用复制出来的 Python 3.11 运行时，系统 Python 已损坏。

## 下一步（建议顺序）

1. 用 `probe_open_source_ner.py` 把 UER CLUENER 模型也测一遍（10 类，更贴近我们的类型），确定主预标注模型；
2. 写「复核型提示词」：输入句子 + 候选 span，输出修正后的 span；用 200 句 gold 对比复核前后的质量；
3. 跑 5 万句 Tier B 复核，统计吞吐与错误类型；
4. 用 NER 弱标签训练 v8，与 v7 在同一 holdout 对比，再决定是否扩到 50 万句。

## 复现命令

```powershell
$py = 'F:\Data\CLS\tools\python\python.exe'
cd F:\Code\03_OpenCode\Nexaloid\NexaloidBMES
& $py tools/probe_open_source_ner.py `
  --model 'F:\Data\CLS\tools\models\bert4ner-zh' `
  --cases '<holdout_frozen.jsonl>' --device cuda
```

## 复核实测（同日）

### 两个模型的对比（897 句冻结 holdout，ORG/LOC/PER）

| 组合 | P | R | F1 |
|---|---:|---:|---:|
| bert4ner | 0.796 | 0.592 | 0.679 |
| uer-cluener | 0.795 | 0.664 | 0.723 |
| **并集** | 0.742 | **0.806** | **0.773** |
| 交集（高精度核心） | 0.913 | 0.450 | 0.603 |

分类型：bert4ner 的 PER F1 0.905 / ORG 0.617 / LOC 0.711；uer 的 PER 0.960 / ORG 0.772 / LOC 0.339。
两个模型互补明显——ORG 靠 uer、LOC 靠 bert4ner，所以**预标注用并集**。

### 预标注 → LLM 复核（同一 250 句，batch 8）

| 预标注 | 复核前 F1 | 复核后 F1 | 复核后 P | 复核后 R |
|---|---:|---:|---:|---:|
| bert4ner | 0.650 | 0.785 | 0.878 | 0.710 |
| **双模型并集** | 0.717 | **0.806** | 0.877 | 0.746 |

复核后分类型（并集预标注）：ORG F1 0.865、LOC 0.776、PER 0.991。
另测 50 句完全无候选的句子：复核补出 30 个 span、命中 25 个（这些句子 gold 共 33 个）。

### 吞吐

| batch | sentences/min | 备注 |
|---:|---:|---|
| 8 | 65.5 | 与现有全量标注速度相当 |
| 16 | **90.6** | 质量未降（F1 0.799） |

按 90 句/分钟：5 万句 ≈ 9.2 小时，10 万句 ≈ 18.4 小时。

### 结论

- 双模型并集预标注 + LLM 复核 = **F1 0.806 / P 0.877 / R 0.746**，比纯 NER 高 12–19 个点；
- 这条路径可以把「从零标注」换成「复核已有候选」，同等时间下产出更多数据；
- 推荐配置：预标注 = bert4ner ∪ uer-cluener（GPU 约 100–130 句/秒），复核 = --batch-size 16。

工具：	ools/probe_open_source_ner.py（模型评测）、	ools/build_ner_prelabel_review.py（预标注→复核输入）。