# 下游接入验证：FinowthNexaloid（2026-11-29）

## 验证对象

| 项 | 旧 | 新（v9） |
|---|---|---|
| 金融词典 | `finance-2322-65b0e1c6`（2,322 词） | `finance-2494-d187c915`（2,494 词） |
| 实体产物 | crate 捆绑通用模型（0.2-m80） | `entity_bmes_finance.nxbmes` v9（m90） |
| 实体插件 DLL | 2026-07 构建（289 KB） | 当前源码构建（296 KB） |

下游契约在 `src/lib.rs` 中硬编码：词典 SHA256 pin、`ENTITY_MIN_MARGIN`、
`ENTITY_TOKENIZER_VERSION`，实体产物路径来自 `nexaloid::bundled_entity_artifact_path()`。

## 改动（下游本地分支 `validation/finance-v9-20261129`，提交 `bf2c064`）

1. `FINANCE_DICTIONARY_VERSION` → `finance-2494-d187c915`，`FINANCE_DICTIONARY_SHA256` → `d187c915…`；
2. `ENTITY_TOKENIZER_VERSION` → `0.1.30+entity-bmes-v9-m90`，`ENTITY_MIN_MARGIN` → `90.0`；
3. `TokenizerProfile` 增加 `entity_artifact`，支持环境变量
   `FINOWTH_NEXALOID_ENTITY_ARTIFACT` 覆盖捆绑产物路径（不设置时行为不变）；
4. `state/config/finance.tsv` 替换为新词典（旧文件备份为 `finance.tsv.bak-2322`）；
5. `target/debug/nexaloid_plugin_entity_bmes.dll` 替换为当前源码构建（旧文件备份为 `.bak-20260717`）。

## 验证结果

### 词典 pin

- 新词典通过 SHA 校验，服务正常启动；
- 旧词典被明确拒绝（`finance dictionary hash mismatch`），说明 pin 机制按预期工作。

### 分词与实体（10 段真实新闻，`analyze --mode accurate`）

| 配置 | tokens | unknown | plugin tokens | user_dict tokens |
|---|---:|---:|---:|---:|
| 新词典、无实体插件 | 1,072 | 180（16.8%） | 0 | 36 |
| 新词典 + v9 产物 | 1,052 | 178（16.9%） | **42** | 27 |

样例（含实体与词典效果）：

```text
赣锋锂业公告称，公司与中际旭创签订协议，美联储加息预期升温，亿纬锂能跟涨。
  -> 赣锋锂业/plugin  中际旭创/plugin  亿纬锂能/plugin  跟涨/user_dict
```

真实新闻片段：

```text
[博鳌论坛...]  博鳌论坛|博鳌亚洲论坛年会|海南|李克强|博鳌亚洲论坛|中国|十八大
[乌克兰...]    乌克兰|俄罗斯|英国|联合国|七国集团
[万洲国际...]  财联社|万洲国际|香港
```

漏检样例：`陈志武炮轰银监会` 中 `陈志武`、`银监会` 未识别——与 holdout 上 PER/ORG 的召回水平一致。

## 发现的两个阻塞点

1. **插件 DLL 必须同步更新**：2026-07 构建的 DLL 读取 v9 产物直接报 `plugin error`
   （v9 有 2,227 个 ProposalGate 分组，旧 DLL 仍是固定 256 组上限）。用当前源码重建后正常。
2. **crate 捆绑的通用产物与新插件不兼容**：`target/debug/nexaloid-data/entity/` 里的 7 月产物
   加载失败；我们当前导出的 public 产物可以正常加载。说明上线时捆绑产物也需要重新导出。

## 结论

- 金融词典与 v9 实体产物在下游**可用**，分词与实体输出符合预期；
- 上线不只是换产物文件，需要同时发布：
  - 新版 `nexaloid` crate（捆绑新插件 DLL + 重新导出的实体产物），或下游保留 artifact 覆盖；
  - 新的 `finance.tsv` 与对应的 SHA pin；
  - 触发索引重建（`dictionary_version` / `tokenizer_version` 变化会让旧索引失效）。
- 回滚路径：恢复 `src/lib.rs`、`finance.tsv.bak-2322`、`nexaloid_plugin_entity_bmes.dll.bak-20260717`。

## 复现命令

```powershell
cd E:\Finowth\FinowthNexaloid
cargo build --offline
$env:FINOWTH_NEXALOID_ENTITY_ARTIFACT = "F:\Code\03_OpenCode\Nexaloid\NexaloidBMES\data\releases\bmes-finance\entity_bmes_finance.nxbmes"
.\target\debug\finowth-nexaloid.exe --finance-dict state\config\finance.tsv --entity-plugin true `
  analyze --text "赣锋锂业公告称，美联储加息预期升温。" --mode accurate
```
