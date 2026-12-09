# 低比特 GGUF 编码（IQ1/IQ2/IQ3、Q2_0、MXFP4、NVFP4）

状态：L1–L3 已实现，Metal 解码已做第一轮优化，L4（CUDA）未开始（2026-12-09）。目标模型是 unsloth 的 Inkling-2-Mini UD-Q2_K_XL（`Mainline_Support/` 下的 mainline 布局，9.1 GB）。这是能放进 16 GB Mac（GPU 工作集约 10.7 GB）的最小一档；更高的档位 MLX 4bit 是 17.0 GB，Q4_K_M 是 17.5 GB，都放不下。

## 1. 现状与缺口

这个文件的张量名和已经支持的 ggml-org Q8_0 完全一致，差别只在编码和一组新张量：

| 张量 | 编码 | 体积 | 现状 |
|---|---|---|---|
| `ffn_gate_up_exps` | IQ1_S（6 层）、IQ2_XXS（5）、IQ2_XS（2）、IQ2_S（11） | 4.5 GB | 加载器不认识 |
| `ffn_down_exps` | Q2_0（ggml 类型 42，12 层）、NVFP4（40，11 层）、MXFP4（39，1 层） | 3.4 GB | 加载器归为 `Other` |
| `ffn_*_exps.scale` | F32，每层 `[128]`，第 0–19 层 | 很小 | 没有对应语义 |
| `attn_q`（3 层） | IQ3_XXS | 0.01 GB | 加载器不认识 |
| 其余 | Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS/F32/BF16 | 1.2 GB | 已支持 |

`.scale` 的语义取自 mainline llama.cpp（`create_tensor` 给 `MUL_MAT_ID` 权重挂 `scale`，`ggml_mul_mat_ext` 用它乘输出）：专家 `e` 的投影输出乘 `scale[e]`，也就是原始 NVFP4 checkpoint 里每个专家的全局 scale。gate_up 的 scale 在 `SoftcapGlu` 之前，所以不能折进路由权重。

## 2. 关键约束：低比特格式不能展开成"每值一个 code"

平台层现在把 GGML block 解成每值一个 code 加每组一个 f32 factor（`decode_span`），CUDA 的 dense 投影再重排成 tiled 布局。IQ 系列是向量量化：8 个值共用一个 8–11 位的码本索引，再加符号位。展开成 8-bit code 加 f32 factor 后约 9 bits/值，这个模型会从 9.1 GB 变成 35 GB 以上。因此：

- **专家权重保留原始 GGML block**，由 kernel 直接解码。CUDA 的专家 kernel 本来就读 raw GGML bank（`expert-ops` 已覆盖 Q8_0/K-quant/IQ4），Metal 的 `storage.metal` 也是按格式解原始 block。
- **dense 投影**里出现的新格式只有 3 个 IQ3_XXS `attn_q`（0.01 GB），走现有"解码 → 8-bit code"的路径，膨胀可以接受。
- 平台层的 `decode_span` 仍然要给每种新格式写一个分支：它是 CPU 参考和 dense 路径的唯一来源。

## 3. 方案

| 步骤 | 内容 | 验收 |
|---|---|---|
| L1 平台层 | `GroupedIntFormat` 增加 `Q2_0`、`Mxfp4`、`Nvfp4`、`Iq1S`、`Iq2Xxs`、`Iq2Xs`、`Iq2S`、`Iq3Xxs`，几何沿用"code + factor（+ bias）"模型（LUT 格式为 8-bit 有符号 code，IQ1_S 的 delta 用 bias 表示）；`decode_span` 各一个分支，码本表只在 `infer_format::gguf` 里定义一次；`GgufType` 认识类型 39/40/42；GGUF 的 `*.scale` 绑定为专家视图的输出 scale | 每种格式的解码与 `gguf-py`（llama.cpp 自带的 numpy 实现，独立参考）逐值一致；一个合成 tiny GGUF 包能加载 |
| L2 IR 与 CPU 参考 | 专家投影支持每专家输出 scale（缺省为 1），CPU 参考按 `scale[e] * (W_e x)` 实现；覆盖门禁不变（不新增算子） | reference-ops 测试 |
| L3 Metal | `storage.metal` 为每种格式加原始 block 解码（码本表作为 `constant` 数组，由 kernel-api 生成，避免手抄第二份）；专家 kernel 在输出上乘 scale；先保证正确，再按 profile 优化 IQ2 的 GEMV | tiny 包对照 CPU 参考；在 M4 上跑通 UD-Q2_K_XL，和 llama.cpp（Metal）比较输出与 TPOT |
| L4 CUDA | `expert-ops` 增加这些格式的 raw bank 解码和输出 scale；PTX 重新生成，已有格式的 PTX 指令不变 | device 测试对照 CPU 参考；在 5090 上和 llama.cpp 比较 TPOT 与 top-1 一致率 |

顺序：L1 → L2 → L3 → L4。L3 先于 L4，因为这次的目标平台是 Mac。

进度：L1 的格式部分已完成。`GroupedIntFormat` 新增 8 个变体，按 GGML 类型序排在 `ALL` 里（kernel ABI 的编码号随之重排，`infer_abi.h` 已重新生成）。码本表在 `infer_ir::ggml_codebooks`，由脚本从 ggml 源码转出，测试锁定它们的结构（每项只含该格式的取值、各项互不相同、符号掩码为偶校验）。各格式的解码由 `crates/model/format/tests/low_bit.rs` 对照 ggml 公式逐值验证。原计划用 `gguf-py` 生成参考数据，但执行下载的外部代码不在允许范围内，所以改成手工构造 block，期望值写成字面量。Metal 和 CUDA 只为自己在 `FORMATS` 里声明的格式建 pipeline 或跑 device 测试，新格式在 L3/L4 声明之前都会被显式拒绝。顺带发现一个 L4 要修的问题：CUDA dense 投影的多行 kernel 在"16 值一组 + 字节存 code"（IQ2_XS、IQ2_S、NVFP4）时结果错误；单行和其它组合正确。每专家 `.scale` 放在 L2 一起做。

## 4. 自审

- **为什么不在加载时把低比特格式转成已支持的格式？** 转成 Q4_K 之类会让专家体积翻倍，16 GB Mac 放不下，正是这次要解决的问题；转成 8-bit 更大。
- **为什么码本表要生成而不是手抄？** IQ1_S 的表有 2048 项、IQ2_S 有 1024 项。Rust 参考、MSL、CUDA 各抄一份，任何一处抄错都只会表现为"输出略差"，很难查。表只在 Rust 里定义一次，由 kernel-api 生成 MSL/CUDA 的 `constant` 数组；Rust 那份由 `gguf-py` 参考测试锁定。
- **为什么 `.scale` 不折进 block 的 factor？** NVFP4 的 block scale 是 UE4M3，乘上任意系数后无法精确表示；IQ 的 f16 `d` 乘系数会多一次舍入。单独保留每专家 scale，和 mainline 语义一致，也和 HF NVFP4 的全局 scale 是同一个概念。
- **质量**：专家只有约 2 bit，输出质量会明显下降。这一档用来验证能在 Mac 上跑通、测性能；准确性仍以 Q8_0/HF 为基准。
- **被否决**：专家 offload 到 SSD（这次不需要，而且引擎里还没有分层 offload 的基础设施）；支持 unsloth 根目录下的 "looped layout" 文件（只有 Unsloth 自己的 llama.cpp 能读，mainline 布局的内容逐字节相同）。

L2/L3 进展：每专家 scale 不改 IR 算子，作为权重元数据处理（和 HF NVFP4 的每专家 `amax` 同一类）。GGUF 存储层把任意 `X.scale`（`X.weight` 旁边的 F32 张量）映射到 `X.weight` 槽位的 `.output_scale`，专家 bank 按专家取对应元素绑定到 `DeviceWeight::GroupedInt::output_scale`；dense 权重带 scale 时显式拒绝。kernel ABI 的 `ExpertLinearArgs` 增加 `scaled`，后端绑定 scale 表（槽位 3）时置 1。Metal 为 8 种新格式实现了原始 block 解码；码本表由 kernel-api 生成为 `include/infer_codebooks.h`，MSL 和 CUDA 共用。四处实例化（GEMV、多行 GEMV、MMA、专家）统一从 `BLOCK_FORMATS` 清单展开。device 测试覆盖全部格式的 GEMV、embedding、MMA 和带 scale 的专家投影。实测（M4 16 GB）：Inkling-2-Mini UD-Q2_K_XL 加载并服务，中英文问答正确；单请求 TTFT 0.97 s，190 个输出 token，平均 TPOT 约 66 ms。新格式还是逐值查表解码，下一步按 profile 优化 IQ2 的专家 GEMV，并与 llama.cpp（Metal）对照。

L3 性能第一轮（M4 16 GB，同一请求 3 次，128 token）：TPOT 66 → 53.0 ms；llama.cpp（Homebrew build 12774，Metal）`llama-bench tg64` 为 18.5 tok/s，约 54 ms。

- 先给 Metal 补了节点级设备计时（`--device-timing node`，每个节点一个带时间戳采样的 compute pass，结果在 `/native/v1/device/timelines`）。优化前一个 decode step 的节点时间约 61 ms：专家投影 21.6 ms（IQ1_S/IQ2/Q2_0 只有 28–35 GB/s），dense 注意力投影约 17 ms（Q6_K 约 60 GB/s），`moe_route` 5 ms（每行单线程做 8 轮 × 128 次 sigmoid），lm_head 3.4 ms，norm 4.4 ms。
- `moe_route` 改为每行一个 SIMD group，并行取最大值，选择顺序（值降序、id 升序）不变：每层 105 µs 降到几微秒。
- 低比特格式的专家 GEMV 原先受 ALU 限制：每个 32 值 chunk 逐值查码本、逐值乘 scale，耗时几乎与字节数无关。现在每种格式提供向量化的 `accumulate`：每 8 个值读一次码本项，用 float4 点积，把 scale 和偏移（IQ1_S 的 delta、Q2_0 的 −1）提到求和之外（偏移项用 Σa）。微基准（16 个专家、激活 8 个，输入 2304/1152，输出 2304）：低比特格式快 8–41%；Q4_0/Q4_1/Q5_0/Q5_1 在 1152 输入下快 11–27%（激活放寄存器）；其余格式不变（±2%）。IQ4_NL/IQ4_XS 放寄存器反而慢约 10%，所以每种格式用 `preload()` 自己声明。
- 剩余瓶颈：专家仍接近 ALU 上限（每 chunk 约 120 条指令）；dense Q6_K 投影约 60 GB/s；约 2000 个节点，小 kernel 的固定开销合计数毫秒；每步 host 编码约 2–4 ms，和 GPU 串行。

第二轮（#402、#404）：
- 完成唤醒：Metal 实现 SPI 的 `set_waker`，step 完成时立刻唤醒 runtime，不再等退避轮询。
- 设备端 greedy：plain-greedy 任务在 GPU 上直接选出 token，只回读 token。
- Q6_K 解码：一次读两个值，输出逐位不变。

Inkling Q2 的 TPOT 降到约 51 ms（llama.cpp 54 ms）。剩下的瓶颈主要是约 2000 个小 kernel 的固定开销，这一项归入[架构 review](architecture-review.md) 的 AR1（融合 pass）。L4 之前先做 AR4（共用块格式解码）。
