# 第五部分 性能调优

[English](../../performance/README.md) | 简体中文

| 章 | 内容 |
|---|---|
| [27 性能测量方法](methodology.md) | 放行原则、配置对齐、计时统计、进程配对与任务质量非劣检验 |
| [28 CUDA 性能与调优](../../performance/cuda-tuning.md) | 加载期自动调优、推导项、新硬件与新模型检查表、诊断工具 |
| [29 已验证的结论与否决方案](../../performance/findings.md) | 瓶颈规律、有效手段、精度路线、容量与启动、否决档案 |
| [30 版本性能](results.md) | 各类模型的实测数据，与 SGLang、vLLM、llama.cpp 对照 |

迭代与发布门禁见[质量门禁](../engineering/quality-gates.md#263-迭代与发布分级)，CUDA 的分层与改动入口见 [CUDA 后端](../../backends/cuda.md)。新的调优结论在验证后写进第 29 章：写规律与原因，不写运行日志。
