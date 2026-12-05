# 可移植的 CUDA 目标：去掉 sm_120 写死

状态：问题已盘点，方案待实现。

CUDA 后端目前只在 RTX 5090（sm_120）上验收过。代码里有两类和架构绑定的地方：能力判断按架构名
匹配，部分预编译 kernel 只有 `compute_120` 一份产物。换到其他 GPU 时，前者会把能用的能力当成
不支持，后者直接无法加载。目标：能力从 compute capability 推导；产物按代码实际用到的特性选下限，
运行时选择不高于设备能力的最高产物；没有可用产物时返回明确的 Unsupported 错误。

## 1. 能力判断

`crates/backend/cuda-kernels/src/contract/target.rs` 的 `Arch` 方法逐个匹配 `Sm120`/`Sm90`：

| 方法 | 现状 | 方案 |
|---|---|---|
| `compute_dtypes` | FP8 只给 Sm120/Sm90，FP4 只给 Sm120 | FP8 tensor core 从 8.9 起，FP4 从 10.0 起，按计算能力推导 |
| `require_native_nvfp4` | 只放行 Sm120 | 计算能力 ≥ 10.0 放行；Hopper 维持现有 DecodedBf16 提示 |
| `has_simt_artifacts` | 只放行 Sm120 | 改为"存在适用于该设备的产物"，由第 2 节的选择函数回答 |
| `qualifies_fused_draft`、`qualifies_narrow_dense` | 只放行 Sm120 | 这是性能取舍，不是能力：改成加载期测量或从设备属性推导，见 [调优指南](../../guides/tuning-new-hardware-and-models.md) |
| `tensor_rates` | Sm120/Sm90 的白皮书数值 | 保留为有出处的事实表并补齐已知架构；缺失时并发估算已退回显存边界 |
| `image_kernel` | Portable 与 Sm120 两档 | 并入第 2 节的通用选择 |

## 2. 预编译 kernel 产物

`tools/cuda/kernels.json` 中以 `-arch=compute_120` 编译、通过 `include_str!` 嵌入的 nvcc PTX：

| 家族 | 嵌入位置 | 用到的特性 |
|---|---|---|
| `inkling-ops` | `cuda-kernels/src/tile/block_residual.rs` | FP32 标量、FP16/FP8 转换 |
| `expert-ops` | `cuda-kernels/src/tile/moe/packed.rs` | FP8 转换、BF16 `mma.sync`（≥ 8.0） |
| `grouped-int-dot` | `cuda-kernels/src/tile/projection/grouped_int_dot.rs` | `__dp4a` |
| `dense-gemv` | `cuda-kernels/src/tile/projection/dense_gemv.rs` | BF16 转换、`ld.global.cs`；SM 数与驻留 CTA 数在加载时查询 |
| `shared-attention`、`vector-attention`、`vector-attention-combined` | `cuda/src/resident/attention_oxide/` | FP8x2 转换、`ld.shared` |
| `oxide-attention` | `cuda/src/resident/attention_oxide.rs` | Rust oxide 编译器，`kernels.py` 中写死 `--arch sm_120` |

`inkling_depth_mix_cluster` 与 `inkling_attention_*_cluster` 用 thread block cluster 与分布式共享内存（≥ 9.0）。`inkling-ops`、`expert-ops`、`dense-gemv` 的每个入口以 `griddepcontrol.wait` 开头并以 programmatic stream serialization 启动（PDL，≥ 9.0）；低于 9.0 的档位需要去掉这两条指令并改用普通启动。

这些源码都没有 sm_120 专有指令。`compute_120` PTX 只能在计算能力 ≥ 12.0 的设备上 JIT，所以
Ada（8.9）、Hopper（9.0）、B200（10.0）都加载不了。FP8 转换从 8.9 起有硬件指令，更低架构由
`cuda_fp8.h` 走软件实现。

FA4 attention 的 cubin（sm90a/sm100a/sm103a/sm120）由 CuTe DSL 按架构生成，本来就是逐架构产物，
不在本方案范围内。

## 3. 方案

1. **通用选择。** 在 `target.rs` 增加一个产物描述（计算能力下限、所需驱动版本、PTX 文本）和选择
   函数：取下限不高于设备计算能力、且驱动足够新的最高一档；都不满足时返回 Unsupported，错误信息
   注明家族、设备计算能力和驱动版本。`ImageKernel` 改用它。
2. **按特性定下限。** 每个家族编两档：CUDA 13 的最低目标 `compute_75`（`expert-ops` 因 BF16
   `mma.sync` 为 `compute_80`），以及硬件 FP8 转换的 `compute_89`。`kernels.json` 每档一个条目，
   文件名按下限命名，不再出现 `sm120`；`kernels.py` 的 oxide 构建从条目读取目标。
3. **sm_120 不回退。** 先对比 `compute_89` 与 `compute_120` 的 PTX（忽略 `.target` 行）；若有差异，
   在 5090 上测 Qwen 与 Inkling 的 TTFT/TPOT。
4. **验证。** 在 5090 上强制加载每一档 portable PTX 跑同一组设备测试，验证正确性；其他架构的性能
   没有设备，只报告未测，不声称无回退。

## 4. 验收

- 所有家族在每一档产物上通过各自的设备测试（5090 上强制加载）。
- `target.rs` 之外不出现架构名分支；`tools/check/policy.py` 增加对应检查。
- sm_120 上 Qwen3.5-2B 与 Inkling-2-Mini 的 TTFT/TPOT 无回退（配对测量）。
- 在没有 FP4 的设备上加载 NVFP4 模型时，按 `PrecisionPolicy` 选择 DecodedBf16 或返回明确错误。
