# inferloop 设计与实践

本书说明 inferloop 的设计、使用方法与工程约定。各章描述当前实现的契约与边界；实现细节以源码为准，命令参数以 `--help` 为准。初次阅读建议从[第 1 章 概述](introduction.md)开始。

## 目录

**入门**

1. [概述](introduction.md)：定位、设计原则与整体结构
2. [构建与运行](getting-started.md)：构建、默认启动、CLI、原生 HTTP 接口、checkpoint 与测量

**第一部分 引擎架构**

3. [代码布局与依赖](architecture/layout.md)：crate 职责、依赖方向与调用链
4. [Runtime 执行与观测](architecture/runtime.md)：执行流水线、故障隔离与观测分层
5. [CPU 控制与资源生命周期](architecture/cpu-runtime.md)：owner、有界队列、内存与回收
6. [请求生命周期](architecture/request-lifecycle.md)：阶段、状态提交、取消与 checkpoint
7. [调度、队列与资源预算](architecture/scheduling.md)：准入、批次选择与成本模型
8. [KV Cache 与前缀复用](architecture/kv-manager.md)：页所有权、StateRecipe、COW 与前缀缓存
9. [推测解码](architecture/speculation.md)：算法与设备分层、验证提交协议与状态回滚
10. [诊断控制面与错误报告](architecture/diagnostics.md)：JSON-RPC 诊断、配置实验与面向人的失败报告

**第二部分 设备后端**

11. [后端契约与扩展](backends/overview.md)：能力、选择、执行契约、kernel ABI 与新增后端
12. [CUDA 后端](backends/cuda.md)：分层、kernel 来源与制品、改动入口
13. [Metal 后端](backends/metal.md)：执行模型、存储与平台层的分工
14. [多卡并行](backends/parallelism.md)：数据并行与 rank group 张量并行

**第三部分 模型**

15. [模型加载与执行](models/execution.md)：包格式、加载、精度、prefill/decode 与 MoE
16. [接入新模型](models/adding-a-model.md)：ModelFamily、正交 ModelSpec 与验证清单
17. [权重与 KV 编码](models/weight-formats.md)：GGUF、MLX、分组整数与低比特格式、KV 编码
18. [多模态](models/multimodal.md)：视觉路径、视频与服务限制

**第四部分 服务**

19. [OpenAI 兼容接口](serving/openai-api.md)：路由、参数、工具调用、Responses 与决策
20. [Responses 状态与存储](serving/responses-and-storage.md)：ResponseStore、记录原语与存储后端
21. [Agentic 服务层](serving/agentic.md)：工具循环、跨轮状态连续性与上下文策略
22. [Omni 与实时语音](serving/omni.md)：多阶段流水线、阶段间链路与全双工会话接口
23. [运行与运维](serving/operations.md)：故障半径、排队与过载、终态日志、CPU 放置

**第五部分 工程实践**

24. [构建与打包](engineering/build-and-packaging.md)：构建计划、跨平台打包与 CI
25. [测试组织](engineering/testing.md)：测试布局、资源分类与收集门禁
26. [质量门禁](engineering/quality-gates.md)：检查项、执行入口、CPU 分配门禁与验收口径

**第六部分 [性能调优](performance/README.md)**

27. [性能测量方法](performance/methodology.md)：放行原则、配置对齐、计时统计与质量非劣检验
28. [CUDA 性能与调优](performance/cuda-tuning.md)：自动调优、推导项、新硬件与新模型检查表
29. [已验证的结论与否决方案](performance/findings.md)：瓶颈规律、有效手段与否决档案

**附录**

- [A. 关键设计决策](appendix/design-decisions.md)
- [B. 演进方向](appendix/roadmap.md)

## 相关目录

- [工具导航](../tools/README.md)：门禁、参考导出与基准入口
- [Backend 分组说明](../crates/backend/README.md)：新增后端的目录与注册约定
- [基准与基线](../benchmarks/baselines/README.md)：可复用的测量数据

## 维护约定

- 本书只描述当前实现的契约、使用方法与已确定的设计方向，不记录进度、日期、PR 编号、实验日志或具体机器信息。这些内容属于提交历史、PR 描述与 `benchmarks/` 下的证据。
- 同一规则只在一章维护，其余章节链接引用。实现改变契约时，同一改动更新对应章节。
- 尚未实现的设计只写进[演进方向](appendix/roadmap.md)，并说明它与现有结构的关系；实现后移入对应章节。
- 删除或移动文档时修复链接，并运行 `python3 tools/check/layout.py`。
