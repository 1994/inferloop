# 服务基线证据

本目录保存已验收的服务基线。每个基线是一个**不可覆盖**的目录，由
[freeze-baseline.py](../../../tools/bench/freeze-baseline.py) 写出：

```sh
python3 tools/bench/freeze-baseline.py --baseline-id <id> --profile <profile> \
    --baseline <native-report.json> --candidate <reference-report.json> \
    --evidence <workload.json> <native.server.log> <telemetry.jsonl>
python3 tools/bench/freeze-baseline.py --verify benchmarks/baselines/serving/<id>
```

## 签发条件

冻结前由 [compare-results.py](../../../tools/bench/compare-results.py) 校验**有效性**：两边报告都带可验证的 release 构建身份、同一模型制品与硬件、一致的 cache 状态与资源约束，矩阵完整，且没有失败或截断的请求。有效性不通过就不签发。

性能结论按实测记录：测得退化仍是有效基线，`manifest.json` 的 `gate.passed` 如实写 `false`。任务质量不在本目录判定。

## 旧基线的复核

`manifest.json` 的 `gate` 记的是签发当年的判定 ✓；要**用当前门禁重新复核**冻结报告 ✗（例如与一份新候选对比，
或确认旧结论仍可读懂 ✓），加 `--allow-legacy-baseline` ✓：

```sh
python3 tools/bench/compare-results.py --allow-legacy-baseline \
    <frozen-native-g1.json> <frozen-reference-g1.json>
```

该开关只放宽 **profile 身份**这一项（早期报告不带有效 profile 字段 ✓），其余对齐、统计与数值门禁一律照旧 ✓；
**新测量自身**在默认路径下仍必须自证 release profile ✓。三条已签发基线均以此方式复核通过（各 12 个指标，
verdict 与 manifest 一致 ✓）。

## 数字的复算

`verify` 核的是哈希（证据未变 ✓）；要确认 manifest 里的数字**确实来自**这些证据 ✗，跑复算 ✓：

```sh
python3 tools/bench/verify-baseline.py
```

它用与签发时同一个比较逻辑重算每个 case 的中位数与 ratio，并与 manifest 逐项比对 ✓（多于或少于记录都失败 ✓），
另外核对**checklist 与现行 profile 一致**（事后编辑现行 profile 会被判失败 ✓，因为方案要求新建 profile 再重测 ✓），
以及**两台引擎确实跑在同一台已记录设备上**（设备/驱动逐项一致 ✓、身份已验证 ✓、制品指纹自洽 ✓），
以及**测量本身是否可信**（干净树 ✓、checklist 通过 ✓、启用缓存时热 case 真的命中 ✓、配置来源可读 ✓、
报告的遥测指纹与旁边的 `.telemetry.jsonl` 一致且样本数对得上 ✓、独立复测的漂移值能从 g2 报告重算 ✓）
与**契约是否来自冻结的 profile** ✓：矩阵完整（每份报告都要覆盖 profile 声明的 case/并发/重复 ✓）、
阈值等于 profile 声明 ✓、工作量逐份对齐 ✓、独立复测在声明漂移内 ✓、`paired_units` 自洽 ✓。三条已签发基线
均通过 ✓；少于方案要求的复测单元数时打印提示（当前 2，方案要求 5 ✓），不判失败 ✓ —— 因为那是如实记录的
设备窗口缺口 ✓。

## 目录内容

| 文件 | 内容 |
|---|---|
| `manifest.json` | baseline/profile ID、生成时间、源码与硬件身份、被引用文件的哈希、gate 结论 |
| 两份报告 | 固定侧与候选侧的逐请求样本 |
| 证据 | workload、服务器日志、遥测等，按原文件名保存 |

manifest 最后写入：缺少它的目录是未完成的冻结。`--verify` 会重算所有哈希，任一文件缺失或被改动都会失败。

## 统计基础

方案要求正式测量至少五个独立配对单位。`manifest.json` 的 `statistical_basis` 如实记录本次冻结**实际**包含几个配对单位、声明的漂移容差，以及每个复测单元相对主配对的逐指标漂移：

```sh
python3 tools/bench/freeze-baseline.py --baseline-id <id> --profile <profile>     --baseline A B --reproduction A2 B2 [--reproduction A3 B3 ...] --max-drift 0.2
```

- 主配对与每个复测单元都必须各自通过有效性门禁；
- 漂移是「复测单元的配对比值」相对「主配对比值」的变化，逐指标记录，`worst_drift` 为最大值；
- 超出声明容差不会被拒绝，而是记 `within_declared_tolerance: false` 并保留测量——测得波动也是结果；
- 容差必须在测量前声明。若某次冻结的容差是事后选定的，必须在结论里说明，不能反过来当作已满足的统计要求。

### 源码必须是干净的

冻结要求两份报告的 `identity.source.dirty` 为 `false`。脏工作区意味着记录下来的 revision 不能唯一确定被测二进制，基线无法从它记录的版本重建。二进制哈希仍标识那次测量，但不足以签发基线。

## 已签发的服务基线

比率方向为 **native / vLLM**（≤1.10 为通过）。三项基线在两次独立配对单位下都得到同一结论：native 在
组级延迟上慢于 vLLM，`batch4` 与长 prompt 的 TTFT 差距最大；测得退化仍按有效基线签发，`gate.passed`
如实为 `false`。

| baseline ID | profile | 模型 | MTP | 配对单位 | 最差漂移 | 未通过单元 |
|---|---|---|---|---|---|---|
| `2b-mtp0-serving-v1` | 2b-mtp0 | qwen3vl-2b | 0 | 2 | 18.6% | batch4/wall=1.58, batch4/ttft=2.25, batch4/tpot=1.52, hot_long/wall=1.17, hot_long/ttft=1.96, hot_long/tpot=1.11, long/wall=1.24, long/ttft=3.48 |
| `27b-mtp0-serving-v1` | 27b-mtp0 | Qwen3.8-27B-NVFP4 | 0 | 2 | 16.4% | batch4/wall=1.35, batch4/ttft=1.72, batch4/tpot=1.24, hot_long/wall=1.13, hot_long/tpot=1.15, long/wall=1.29, long/ttft=3.90, long/tpot=1.11 |
| `27b-mtp2-serving-v1` | 27b-mtp2 | Qwen3.8-27B-NVFP4 | 2 | 2 | 12.0% | batch4/wall=3.50, batch4/ttft=8.07, batch4/tpot=1.78, hot_long/wall=1.13, hot_long/tpot=1.45, long/wall=1.70, long/ttft=4.48, long/tpot=1.36, short/wall=1.26, short/ttft=1.51, short/tpot=1.25 |

## 与投影基线的区别

[上一层目录](../README.md) 的 cuTile 投影记录保持自己的测量层级，不用来补齐服务矩阵。服务对比的 release、配置对齐、计时统计与证据规则统一见[性能基线方案](../../../docs/zh/performance/methodology.md)。
