# 第 13 章 Metal 后端

Metal 后端（`infer-backend-metal`）在 Apple GPU 上执行与 CUDA 相同的模型图，和 CUDA 共用 `QuantizedPackage`、kernel ABI、`PrefixCache`、`KvPages` 与 `StateRecipe`。

## 13.1 执行模型

- **编译。** 着色器源码在加载时编译为 MSL pipeline，编译前按 `shaders.rs` 的顺序拼接共享头（`infer_abi.h`、`infer_math.h`、`infer_codebooks.h`、`infer_formats.h`、`common.metal`、`storage.metal`）与各算子族 `.metal` 文件；节点与不可变 buffer 在加载期预绑定，scratch 按 dataflow lifetime 分配。静态门禁（`tools/check/metal_lint.py`）校验 `shaders.rs`/`registry.rs` 一致性、禁止 `double` 与无原因诊断抑制、禁止覆盖共享辅助函数或跨文件重复定义 `kernel`/`inline` 函数、要求统一通过 `common.metal` 解码 BF16，并约束单文件 ≤ 600 行、单函数 ≤ 150 行、单行 ≤ 100 列、每行至多一条语句。
- **提交。** 每个 compute flight 独占共享 scratch，深度为 1；同一请求的步骤编码在同一个 command buffer 内。ticket 绑定 executor owner，完成后才能读取 shared output。
- **prompt 宽度。** 经 `execution_profile` 报告（默认 512 行），scheduler 的 prompt 量子据此设定，与 CUDA 走同一条推导。
- **计算精度。** activation、累加与 recurrent 状态使用 F32；KV 元素默认 F16，可在加载时选 F32（attention 都以 F32 累加）。
- **投影。** 不足 16 行用向量 kernel，单行与多行逐位一致；16 行及以上的 prefill 投影走 simdgroup 矩阵单元（F32 累加），超过 32 行时一个 threadgroup 覆盖 64 输出 × 64 token，让更多 token 分摊同一次权重解码；按数值容差验收。decode 的矩阵行由 SIMD group 归约。
- **注意力。** 头宽 64 / 128 / 256 的注意力走矩阵单元，一个 threadgroup 内的“查询行”共读同一段 KV：prompt 中是同一请求的 32 个连续 token，decode 中是共享一个 KV 头的最多 8 个查询头。其余形状走向量 kernel。
- **递归状态。** prompt 的 delta 规则每 16（或 8）个 token 为一块：状态只读一次、写一次，块内逐 token 的依赖用键与键、查询与键的内积在寄存器里解出；decode 逐 token 直接更新设备上的状态。
- **存储。** shared storage 用于 CPU / 设备可见数据，private storage 用于设备私有数据；raw pointer 与系统 selector 限制在设备 FFI 边界。
- **状态所有权。** 序列缓冲、页表、KV 池与前缀缓存由 `infer-executor` 的 `StateArena<D>` 持有，提交状态与 fence 生命周期由 `StepFlight`/`StepTicket` 持有，checkpoint 编排由 `infer-executor` 提供；`Executor<D>` 还持有设备、model/graph 绑定、arena、flight、readout/probe 池与贪心缓冲，Metal 通过它访问这些状态，自己提供 kernel 编码、blit 与设备 I/O。

## 13.2 权重

| 格式 | 处理 |
|---|---|
| F32 / BF16 / F16 | 从映射的分片直接上传，在 shader 中转换 |
| GGUF 分组整数（Q4_0…Q6_K）与低比特（IQ、Q2_0、MXFP4、NVFP4） | 保留原始 GGML block，投影与 embedding kernel 在 shader 中解码 |
| MLX 仿射量化（4/8 bit，组 32/64/128） | 上传时每组重排为 `[scale][bias][codes]` 块，复用同一套 kernel |
| FP8、safetensors NVFP4 | 无 kernel，加载时显式报错 |

## 13.3 KV 与前缀

每层 K / V plane 形状为 `[blocks, block_size, kv_width]`，序列用持久页表定位块；写入共享尾页时用 GPU blit 复制后原子切换页表（COW）。前缀命中时共享 KV、在 GPU 内恢复私有状态，最后一个 prompt token 重算以取得 logits。

快照要复制整份递归状态，所以只在有用处的块边界发布：运行时要求的对话断点、prompt 结尾之前，以及长 prompt 内每 2048 个 token。每多切一刀，剩下的几行也要把全部权重重读一遍，因此已有断点在前或刚经过断点的 chunk 不再切分。前缀缓存的预算默认取加载后剩余内存的八分之一。细节见 [KV Cache 与前缀复用](../architecture/kv-manager.md)。

## 13.4 观测

GPU profile 记录 command buffer 时间，OpTrace 记录 CPU encoding；`--device-timing node` 为每个节点使用一个带时间戳采样的 compute pass，节点之间不再重叠，只用于定位瓶颈。

## 13.5 与 CUDA 的差距

图像输入、MTP 与 DFlash2 推测解码已经实现，但只有小型合成 checkpoint 的测试覆盖，推测解码默认关闭。Metal 尚未提供：decode 末快照（`finish_state` 按释放处理并在能力中声明）、roofline 并发建议、部分算子（由 `tools/check/coverage.py` 列出）。缺口按 kernel ABI 补齐，执行器层面的共性逻辑向平台层收敛，见[演进方向](../zh/appendix/roadmap.md)。
