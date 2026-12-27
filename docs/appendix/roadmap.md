# 附录 B 演进方向

本附录列出已确定方向、但尚未实现的设计，以及它们与现有结构的关系。实现后移入对应章节。任务状态与排期在 issue 与 PR 中跟踪，不写在这里。

## 执行与 kernel

- **AOT 覆盖与可移植目标。** 对稳定形状预编译 kernel，消除运行期 JIT 与冷启动的前端编译；能力判断改为按架构能力而不是架构名匹配，只有单一架构产物的 kernel 补齐多架构制品，让 CUDA 不依赖特定 GPU 验收过的路径。只支持旧 PTX JIT 的驱动环境只接受 SASS。
- **平台层收敛。** 把两个后端会写出相同语义的部分收进平台层：图回放策略、采样与并发推导；序列的物理状态留在各后端——Metal 的 `StateArena` 按张量持有缓冲，CUDA 的序列持有录制好的图、槽位与压缩 KV，二者共用的是 `SequenceRecord` 与其校验，不是显存布局；`StepPlan` 与任务列表仍是逻辑批，ragged 打包与图档位由后端在执行器内决定；CUDA 的参数改为从 `NodeArgs` 获取，capture 中剩余的手写融合匹配器迁移到 `FusedRun`。每迁一块就删掉后端里的对应实现，不长期并存两份。完成后新增后端（例如 ROCm）只需实现设备原语与 kernel。
- **图只解释一次。** 加载时把每个节点的决定（省略、被谁覆盖、哪种 lowering、哪个 kernel）算成一份 `LoweredGraph`；录制按它发射，派发审计与能力报告读同一份，不再各自重新匹配算子、重新调用 lowering。它建立在 `GraphWalk`（访问顺序）、算子视图（节点几何）与各算子族的 lowering（选择规则）之上，按捕获模式各存一份，只在加载与重新捕获时计算。
- **Kernel 目录接管选择。** 目录（见[Kernel 目录](../backends/overview.md#kernel-目录)）目前驱动能力报告、兼容性摘要、诊断、FlashInfer 的合格判断与注意力 prefill 的资格梯回退；注意力各阶段（prefill、split-KV decode、分组 verify、QSA）都已声明为 cell。后续按“先包装、再替换”推进，每步默认选择不变：decode / verify 的 lowering 改为读取解析出的 cell（单块 decode、lane 批量 decode 与 pooled verify 届时各自声明），pooled 注意力、投影与稀疏注意力的 scratch 随之改由 cell 声明的公式报价；派发审计读取调优结果，为实测决定的变体也报出 cell；随后 tuning 候选取自合格 cell，完整的实测证据进入解析规则（排在硬约束之后、声明顺序之前），制品摘要变化使旧证据失效；解析在加载期与 plan 期完成并固化进图，稳态回放不做选择；lowering 直接按编译器绑定的选择组解析 cell，取代 `KernelRegistration` 的占位优先级；投影补上行数档位以区分窄 prompt 布局；Metal 的 MSL 实现同样声明为 cell。之后 FA3 等架构特化的外部实现作为带 `Exactly` 目标与具名制品的 cell 接入，不同卡由同一份声明选出各自的实现，同一条链路的 prefill / decode / verify 可以来自不同来源并录进同一张图。
- **低比特格式的 CUDA 路径。** IQ / Q2_0 / MXFP4 等格式在 CUDA 专家 kernel 中解码原始 block 并乘每专家输出 scale；已有格式的 PTX 指令不变。
- **块量化 KV。** Q8_0 / Q4_0 KV 编码、K 与 V 分别选择，inspection 报告实际编码。

## 滑动窗口 KV

按窗口把 attention 层分组，所有组共用一个物理页池：每组 `S` 个层（`S` 为各类层数的最大公约数），物理上只有 `S` 个 KV 平面，一个物理页同一时间只属于一个组。窗口组的页表按逻辑块编号，窗口外的项标为无效并还页。attention kernel 本来只读窗口内的位置，所以数值逐位不变。页计算收进 state 层的 `PageModel`（`pages`、`growth`、`released`），取代各处的 `tokens.div_ceil(block_size)`；只有一组时与现状完全等价。前缀快照与 checkpoint 按组记录块列表。

## 会话状态分层与归档

- **会话保留。** `previous_response_id` 链告诉引擎“这一轮很可能马上续接”，提高该前缀的保留优先级；长时间等待（审批、慢工具）的会话转到主机内存，续接时预取；续接轮次在 scheduler 中按 TTFT 优先。提示由引擎签发并带 owner / index / generation，陈旧的提示被忽略。
- **快照捕获异步化。** decode 末快照与 prompt 末快照在完成路径上排入捕获，用 fence 保留源页与 recurrent 状态直到拷贝完成，owner 线程不等待设备；整页按引用共享，只把不足一页的尾部与 recurrent 状态拷进快照。
- **`StateArchive`。** 前缀与会话状态继续下沉到本地盘或远端：manifest 与索引写进记录原语，段数据写进新的大对象原语 `BlobStore`（写一次不可变、按范围读、提交前不可见、crc32c 校验）。读写转移 `IoBuffer` 的所有权——future 被丢弃时 store 持有缓冲直到底层 IO 结束，与“取消不证明完成”的规则一致；缓冲可以包装后端的 pinned 主机内存。恢复还是重算由 scheduler 比较“字节数 ÷ 实测读带宽”与 prefill 成本决定；spill 尽力而为，IO 池满时放弃，不阻塞准入。归档按租户划分命名空间，只有显式声明的公共前缀共享。

## Agentic 服务

- **服务端循环的单一 SSE 生命周期**：多轮共用一个流，序号由账本统一分配，终态事件在持久化之后发出；后台流式通过存储日志回放，读者先读已落盘的部分再切到内存环。
- **审批与 Conversations**：有副作用的工具默认需要审批，批准后通过续接恢复，期间状态 parked；`ConversationStore` 与 Responses 同构，建立在记录原语上。
- **上下文视图。** 长会话不压缩历史，而是为每一轮选择一个持久化的视图：记录无损，视图只决定渲染哪些 item 的原文，被省略的 item 换成机械生成的占位，模型用只读工具 `recall` 取回原文（追加到尾部，不改变前缀）。剪枝按水位批量进行：候选由 decision 在当前会话快照上打分（每个问题只 prefill 几十个 token），打分与按新视图的重算放到工具等待期间，双缓冲切换。视图一旦在位置 p 改变就从 p 重算，不在 KV 上挖洞。是否优于传统摘要压缩必须由质量评测证明。
- **MCP executor 与记忆检索**，按需另立设计。

## 推测解码

- DFlash2 / DSpine 的完整资源报价与状态回滚接入公共协议；按请求 / 轮次选择 provider。
- DSpine2（`Qwen4DSpine2DraftModel`）：共享目标 QSA KV 与 GDN 状态读取、零草稿 KV 环、`QSP-Bridge` 与 `CausalTailCorrector`，接入现有 `DraftStrategy` 与共享状态边界。
- 树形验证、从上下文复制起草（copy-from-context）、随机采样推测：前提分别是线性验证器稳定、布局与状态能力齐备、能导出实际提议分布。
- 同轮组合必须优于使用相同回滚策略的最佳单 provider。
- 普通 decode 的 output-only 与跨轮延迟 flush 会成为持久的序列状态，需要扩展 recipe、导出与前缀恢复契约。

## 多卡

TP 的设备集合通信、分片加载与单 rank 故障隔离在多卡实机上验收；PP 与 PD 分离（复用 `StateManifest` 做状态传输）之后再定。

## 服务运维

- OpenAI 接口的请求级 deadline（映射到已有的 `qos.deadline_us`）；资源报价超时改报 429 加 `Retry-After`。
- 按排队深度预测 TTFT 的早期拒绝；TTFT / TPOT SLO 从“参与排序”升级为强制执行。
- 引擎隔离后的进程内重建路径，以及排队位置 / ETA 的可见性。
- 过载 soak 测试：多客户端压满后断言拒绝率与 TTFT 分布。
