# NexaloidBMES

面向中文实体名词的宽口径标注、BMES 边界训练、评测、运行时产物导出，以及可选的 Nexaloid
CandidateProvider 插件。

本仓库负责实体数据与模型的生命周期；分词核心、语言绑定与包发布留在同级的 `Nexaloid` 仓库。

[English](README.md) · **中文**

## 公开发布模型

- 任务：通用的实体边界识别，标签集 `O/B/M/E/S`
- 来源：THUOCL（MIT）、JD 评论（Apache-2.0）、确定性合成
- 数据：37,757 句，train/dev/test 按来源分组切分，不跨组泄漏
- 词表：74,543 个 THUOCL 词条；6,959 个训练用实体词条
- 模型：字符特征 + 词表特征的平均结构化感知机
- 质量：dev F1 `0.793487`，test F1 `0.864987`
- 产物：`data/releases/bmes-public/entity_bmes_perceptron.nxbmes`

## 内部研究模型

- 任务：同上
- 标注：20 类宽口径实体类型；类型只用于指导标注，运行时模型只预测边界
- 受审数据：1,600 句、2,188 个实体跨度、1,065 个来源文档组
- 切分：按来源分层、按组安全切分为 `1280/160/160`
- 模型：字符上下文 + 两类词表特征的平均结构化感知机
- 质量：dev F1 `0.492013`，test F1 `0.487973`

这些标注是 LLM 辅助的**弱金标**，不是生产级金标。

## 目录

```text
data/tasks/entity_llm/             初始 LLM 标注
data/tasks/entity_llm_reviewed/    早期评审快照
data/tasks/entity_llm_reconciled/  最终受审标注（用于训练）
data/tasks/entity_llm_bmes/        分组切分与 JSON 训练模型
data/tasks/entity_hmm/             遗留的 PER/LOC/ORG 基线数据
data/tasks/entity_release_*/       可发布标注、切分与模型
data/resources/                    内部词表与 THUOCL MIT 词表
data/releases/bmes/                内部研究产物
data/releases/bmes-public/         公开 Apache-2.0 产物与声明
tools/                             标注、构建、训练、质量、导出
plugins/                           可选的 Zig BMES CandidateProvider
archive/                           遗留的 PER/LOC/ORG 与词表基线
include/                           Nexaloid 插件 ABI 头文件
```

## 校验当前产物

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

`plugin_integration_check.py` 会构建 provider、断言它与 `Nexaloid/tools/` 里的副本逐字节一致、
检查精确率与召回率下限，并证明串行与 8 线程批量逐 token 相同。`entity_batch_benchmark.py`
测 `thread_safe` 到底买到了什么。

## 运行时限制

proposal gate 为每个不同的首码点存一组。运行时支持最多 65,535 组；`check_nxbmes.py` 打印
`gate_first_groups` 并拒绝超过该上限的产物。实体词表长大之后，几百组的模型是常态，不要假定
旧的 255 组上限仍然成立。

gate 的**槽位容量**是另一回事，在导出时固定：当上下文精化后的模式集合超出容量，provider
会**初始化失败**而不是降级运行。`check_nxbmes.py` 打印 `proposal_gate used=N/capacity`，并在
余量低于 10% 时告警。公开产物当前用掉 32 个槽位中的 16 个。

## 重建模型

入库的组合切分与词表足以做确定性重训，这一步不需要外部语料：

manifest 的 `released` 日期是**产物的函数**，不是导出当天：若导出复现出相同字节，就保留已记录
的日期；只有产物字节变化时才写今天（或发布时用 `--released YYYY-MM-DD` 钉住）。没有这条规则时，
CI 的 `git diff --exit-code` 除了发布当天之外每天都会失败；
`tools/check_export_release_date.py` 用与日期无关的用例守住这条规则。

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

重新生成源标注与切分还需要一份 THUOCL 检出。默认 `G:/WordHub/THUOCL`，其它位置用
`--thuocl-root`：

```powershell
python tools/build_release_safe_entity_data.py --thuocl-root G:/WordHub/THUOCL
python tools/build_entity_llm_bmes.py `
  --input-dir data/tasks/entity_release_labels `
  --out-dir data/tasks/entity_release_bmes
python tools/merge_release_safe_bmes.py
```

## LLM 标注

`tools/label_entity_nouns_llm.py` 支持 DeepSeek JSON 标注、重试、断点续跑、评审、跨度修复与
来源分组回填。在线标注需要 `DEEPSEEK_API_KEY`；已入库的标注可以在无 API 的情况下重建与训练。

WordHub 原始语料不拷入本仓库；它们的路径、哈希、来源 ID 与许可说明记录在标注 manifest 里。

## 构建插件

```powershell
zig build-lib -O ReleaseFast -mcpu baseline -dynamic -lc --name nexaloid_plugin_entity_bmes plugins/entity_bmes_plugin.zig
```

从 Nexaloid 加载：

```json
{"artifact":"data/entity/entity_bmes_perceptron.nxbmes","score_per_char":3.0,"edge_penalty":10.0,"min_margin":35.0,"min_chars":2,"max_chars":64,"flags":4,"thread_safe":true}
```

`manifest["runtime"]` 携带这些值，Python 与 Node 绑定会替你生成配置
（`entity_plugin_config()` / `entityPluginConfig()`），调用方不必重复字面量；
`check_nxbmes.py` 会把该区块与插件编译进代码的常量做 diff。

provider 还导出 `nx_plugin_default_config_json`，所以正确的键在运行时就能查到，而不只存在于
这份 README：`nx_plugin_default_config_at(engine, index, ...)` 返回它们，Python 绑定通过
`Tokenizer.plugins()` 暴露同样的内容。

要传 JSON 而不是裸的产物路径：`thread_safe` 只能在配置里声明。provider 在初始化之后不持有
可变状态（模型只读，解码器 scratch 每次调用独立），所以声明它是安全的；没有它，核心会把批量
分词压在一个 worker 上——实测 11,790 条文本、8 线程批量慢 1.26 倍。
`tools/entity_batch_benchmark.py` 可复现该数字。

插件 mmap 一个自包含的 `.nxbmes`，内含哈希感知机权重与通用/实体两棵 NXDICT trie。低于
`min_margin` 的候选、以及已存在于通用词表的候选都会被拒绝；被接受的分数使用归一化的模型
margin 而非实体长度，并封顶在 `400`。Unicode 空白与标点是硬边界，例外是字母或数字之间的
`·`、`-`、`‐`、`‑`、`&`、`/`。它使用 CandidateProvider ABI v2 复用核心扫描器的字符视图。

两个保守过滤器（`min_margin` 与 proposal gate）使它成为一件**精确率工具**：实测运行时精确率
`0.9355`/`0.9204`（dev/test），召回率 `0.1815`/`0.1946`，而模型自身的 test F1 是 `0.8650`。
`plugin_integration_check.py` 对两侧都设了下限，防止这个特性悄悄退化成空操作。

## 产物格式与体积

公开产物是 `nxbmes.v3`：两个 NXDICT 词表块按
`[u32 raw_len][u32 compressed_len][zlib bytes][padding to 8]` 存放，头部布局与 v2 相同。v2
产物仍可加载，所以已发布的领域 bundle 继续可用。

在发布模型上实测：

| 格式 | 体积 | 加载 |
|---|---:|---:|
| `nxbmes.v2`（原始词表） | 10,726,444 B | 68.7 ms |
| `nxbmes.v3`（zlib 词表） | 2,781,044 B | 82.8 ms |

**小 74.1%（3.86 倍）**，在评测句上逐 token 解码一致，代价是加载多 14 ms。

字节究竟花在哪里，对任何想优化它的人都很重要：通用词表占 v2 产物的 80.5%，而特征记录只占
4.2%，所以把权重量化到 f16 只能省 1.3%——**压缩词表才是杠杆**。
`tools/check_lexicon_compression.py` 会重新测量这一切并断言等价性。

`--no-compress-lexicons` 仍然输出 v2，供早于 v3 的工具使用。

## 面向 Nexaloid 的发布

发布工作流产出不可变的 `bmes-public` 产物。它只用 THUOCL（MIT）、JD 评论（Apache-2.0）与
确定性合成样本训练。同一份产物、manifest、许可证与第三方声明直接打进 Nexaloid 的各个包。

## 数据许可

Apache-2.0 的 `LICENSE` 只覆盖仓库代码。数据集与词表的许可按来源而定，见
[data/README.md](data/README.md)。当前的混合来源训练数据与 WordHub 词表在每一个上游来源
澄清之前，必须按内部/非商用对待。
