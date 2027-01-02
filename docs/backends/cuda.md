# 第 12 章 CUDA 后端

CUDA 后端由三个 crate 组成：`infer-backend-cuda`（host：提交协议、常驻图、状态、调优）、`infer-cuda-kernels`（kernel 契约与预编译实现）和可选的 `infer-cuda-cutile`（同一契约的 cuTile 实现）。核心规则是：**设备事实归 CUDA，决策归 engine**；**kernel 只是实现，不决定页格式、workspace 或调度**。

## 12.1 分层

```text
DataflowGraph            模型语义；不含设备几何
  ▼
host lowering            (算子, 模式, 权重, tuning 结果) → Plan
                         负责图几何、KV、slot、融合；不出现 cuTile 类型
  ▼
Kernels { projection, attention, norm, … }
                         构造期选定实现；record(plan, buffers) 只录制不等待
  ▼
runtime                  submit / poll，不重建拓扑
```

| 决策 | 归属 | CUDA 只负责 |
|---|---|---|
| 逻辑页、引用、COW、淘汰 | `infer-state`（`KvPages`）/ scheduler | 物理块分配、拷贝、fence |
| 准入、建池、腾挪 | `infer-scheduler`（`decide_pool`、`next_room_step`） | 报价与物理事实，执行决定 |
| 推测提议、接受规则 | `infer-speculation` / `infer-workloads` | 草稿图、物理回滚、追赶 |
| 成本校准 | `CalibratedCosts` | 上报真实设备时间（`completion_timing`） |
| 融合、宽窄图、kernel 选择 | CUDA host，加载期定成 Plan | — |

## 12.2 目录

| 路径 | 职责 |
|---|---|
| `src/device.rs`、`src/device/` | 设备、stream、内存、能力查询；cuBLASLt、回读、上传、nvJPEG 图像预处理 |
| `src/buffers.rs` | launch 操作数：设备矩阵与设备内存到契约 `Buffer` 的借用视图，位于所有录制模块之下 |
| `src/executor/` | provider、owner、submit/poll、状态、池、前缀、profile |
| `src/launch/` | 每个 kernel 家族的发射器：能否在此设备运行、产物标识、录制；含能力清单。厂商库的 FFI（cuBLAS / cuBLASLt）属于 `src/device/` |
| `src/resident/` | 常驻图、capture、slot 批处理、attention / GEMM / MoE / 推测 / 卷积程序 |
| `src/loading/` | 权重、量化、workspace 预算、并发推导 |
| `src/tuning/` | 候选、测量、自动调优、缓存 |
| `src/vision/` | 视觉塔、MRoPE、图像会话 |
| `src/registry.rs`、`src/strategy.rs` | kernel 注册与能力声明、几何候选 |
| `baselines/tuning.json` | 按设备身份随包分发的实测配置 |
| `cuda-kernels/src/contract/` | host 可见契约：架构（`target.rs`）、Plan、Recording、算子族 trait |
| `cuda-cutile/src/tile/<family>` | cuTile kernel，仅 `cuda-tile` 构建 |
| `cuda-kernels/src/aot/<family>` | 驱动 launcher 与 `.cu` 源码 |
| `cuda-kernels/kernels/` | AOT 制品（PTX / cubin / `.so`）与清单 |

建议阅读顺序：`device.rs` → `registry.rs` 与 `contract/` → `executor/provider.rs`、`owner/`、`execution.rs` → `launch/` → `tuning/` → `resident/capture.rs`、`program.rs`、`batch.rs`。

## 12.3 Kernel 来源与选择

用五个正交维度组织 kernel，不按 CUDA 版本组织：

| 维度 | 取值 |
|---|---|
| Target | 架构（`sm_75`…）与设备类别，只在 `contract/target.rs` 出现 |
| Profile | `tile`（cuTile，运行期 JIT）/ `aot`（预编译，只需驱动） |
| Family | projection / attention / norm / rope / recurrent / moe / vision / state / sampling |
| Contract | 数值契约，如 `canonical-f32`、`bf16-f32acc`、`fp8-kv-f32acc` |
| Artifact | `(profile, arch, family, contract)` → 文件、hash、工具链 |

host 只看到 `(family, contract)`；矩阵在构造期解析成 `Kernels`，调用路径上没有版本或架构分支。可供选择的实现在 `contract/catalog.rs` 声明为 cell（见[Kernel 目录](overview.md#kernel-目录)），能力报告用 `Arch::admits(cell)` 只问架构；运行时准入一律用 `cell.runs_on(&device.cell_target())`，它同时核对架构、驱动、厂商库与本构建携带的制品，调用点不另拼制品或驱动判断；`target.rs` 的兼容性摘要按行引用 cell，不另写架构与驱动规则。放置规则由门禁检查：`cutile::` 只出现在 `tile/`，驱动符号只出现在 `aot/`，架构名只出现在 `target.rs`、`aot/<family>/<arch>.rs` 与 tuning 参数中；`tools/check/layout.py` 以只降不升的计数约束 host 对 cuTile 的残余引用。

语言按 kernel 类型选择：张量核心上的计算密集 kernel（prefill GEMM、prefill attention、大批量 MoE）以及需要跨代复用源码的用 cuTile；受带宽限制的 decode GEMV、小批解量化、控制流不规则的 kernel（MoE 路由、采样）用 CUDA C++ 编译成 PTX，经 driver API 加载并用 `Recording::foreign` 录进同一张 CUDA graph。已验收的 kernel 不为统一语言而重写。

## 12.4 制品与共享设备头

- 统一清单是 [tools/cuda/kernels.json](../../tools/cuda/kernels.json)；生成器包括 nvcc、cuda-oxide 与 CuTe DSL。
- 只通过 `tools/cuda/kernels.py` 生成与校验：重建只写新目录、拒绝覆盖，字节一致校验与 provenance 在 manifest；`make check-cuda-artifacts` 同时进入 `make check-rust`。
- 跨后端共享的 ABI、标量数学与权重/KV 编解码放在 `crates/backend/kernel-api/include/`（`infer_abi.h`、`infer_math.h`、`infer_codebooks.h`、`infer_formats.h`、`infer_kv_nvfp4.h`），并在清单的 `includes` 中登记；头文件改动后不重新生成 PTX 会被校验拦下。
- 仅面向 CUDA 的共享设备原语统一放在 `crates/backend/cuda-kernels/kernels/common/`（`namespace infer_cuda`，以 `#pragma once` 保护，构建时对全部目标架构做零 spill 编译检查，不额外嵌入 fatbin）：
  - `reduce.cuh`：满 warp XOR butterfly 归约（`16 -> 8 -> 4 -> 2 -> 1`，全 32 lane 参与，顺序固定且对所有 lane 按位一致），含 `warp_sum` / `warp_max` / `block_sum` / `block_max` 及循环可复用的 `block_sum_reusable`。
  - `order_key.cuh`：把“值，再按较小 id”编码成一个无符号整数键，top-k 与采样用一次取最大值的归约就能确定并列次序。
  - `convert.cuh`：BF16/FP16/FP8 E4M3/FP4 E2M1 转换与打包，显式区分 IEEE E4M3FN qNaN（`fp8_e4m3_to_f32`、`fp8x2_to_f32x2`、`fp8_e4m3_to_f32_sw`）、饱和 `±448`（`fp8_e4m3_to_f32_sat`）与扩展有限 `±480`（`fp8_e4m3_to_f32_ext`、`fp8x2_to_f32x2_ext`）语义；编码使用 RN-ties-to-even `satfinite`。兼容 CUDA 12.4+，不依赖 `<cuda_fp4.h>`。
  - `activation.cuh`：F32 / BF16 激活的 `load_act`、`store_act`、`load_quad`、`store_quad` 重载。按元素类型写成模板的 kernel 用它读写激活，累加始终在 F32。
  - `math.cuh`：与既有算子族求值顺序一致的 `sigmoid_f`、`silu_f`、`silu_f32`、`safe_exp2`。
  - `canonical_fp8.cuh`：供 4 组 `STRICT` canonical FP8 SIMT attention 内核共用的 `canonical_exp`、`widen_pair`、`paired_half`、`add_pair`、`weighted_value`、`key_layout`、`dot_eight`。
  - `mma.cuh`：按最低 SM 能力精确门控的 `smem_u32`、`paged_kv_row`、`cp.async`、`ldmatrix`、`mma.sync`（SM80+ BF16/FP16、SM89+ FP8）及 SM90a（`__CUDA_ARCH_FEAT_SM90_ALL`）`wgmma` 与 128B swizzle 描述符辅助。
  - `grouped_int.cuh`：分块整数权重（`CodePacking` / `GroupedIntLayout`）的编码展开，供 tensor-core 与一到四行 GEMV 两类投影核共用；`grouped_stage.cuh` 把一段权重解码进共享内存，供各种张量核 tile 使用。
  - `pdl.cuh`：SM90+ `griddepcontrol` 的 `wait_predecessor` / `release_dependents` / `await_predecessor`，旧架构为空操作。
- CUDA 静态门禁（`tools/cuda/check_cuda_lint.py` + `tools/cuda/cuda-lint-baseline.json`）以只降不升的基线约束五项规则：禁止 kernel 文件定义与 `kernels/common/` 同名的 `__device__` 辅助函数、禁止跨文件重复定义 `__device__` 辅助函数、单文件上限 600 行（大算子族按职责与算法域拆成语义化 `.cuh` 子模块，并由薄 `.cu` 编译单元按域编入独立 fatbin）、禁止 `_\d+\.cuh$` 数字分片文件名、单函数（`__device__` / `__global__`）上限 150 行。消减或拆分后通过 `--shrink-baseline` 收紧基线，工具拒绝任何新增或增长。
- 驱动 PTX JIT 版本有限的环境只接受 SASS cubin。

## 12.5 激活精度

`ActivationDtype::resolve` 在加载期按图与权重一次选定激活 arena 的元素类型：所有投影权重都是稠密 BF16、且每个算子都有 BF16 形式时用 BF16，否则整张图用 F32。常量、循环状态与归一化权重不随它改变。

合并核可以只产出量化编码而不写 F32 行，后面的投影直接读编码。`resident/walk.rs` 的 `GraphWalk` 记下这些没有写出的行，读它们的合并核不会打开，投影改走读编码的路径。槽位解码、prompt、验证与 ragged 四种捕获都经它按序访问节点：哪些节点被省略、已被前一个核覆盖、共用量化激活，以及 profile 边界，只在这里判断；各捕获只决定一个节点怎么录。

BF16 arena 里仍有一部分槽是 F32，由 `ActivationArena::wide_tensors` 从图推出，不按模型列举：

- logits；
- 专家算子之间传递的张量：路由分数、路由表（专家编号与权重写在同一行，编号不能舍入）、各专家投影及其门控乘积。

跨越这条边界的只有专家块的输入与合并后的输出：输入在录制时加宽到 arena 的桥接缓冲，输出合并后再收窄。桥接缓冲由 `bridge_elements_for` 按图报价，捕获前分配，捕获期间不再分配。

算子契约用 `FloatBuffer` 接收激活，同一次录制里的激活必须是同一种元素类型，混用会报错；AOT 实现按元素类型选对应入口。新增算子要进入 BF16 图，需要同时提供 BF16 入口并加入 `resolve` 的列表。

## 12.6 改动入口

| 要做的事 | 改这里 | 不要做 |
|---|---|---|
| 新增通用算子 | `cuda-kernels/src/aot/<family>/`（cuTile 版本在 `cuda-cutile/src/tile/<family>/`）；host 一个调用点；新操作才改 `registry.rs` | 在 host 里写 `#[cutile::module]` |
| 改 AOT kernel | `kernels/<name>/*.cu` 与清单；`kernels.py rebuild` 到新目录 | 覆盖已有制品或手改 hash |
| 接入新 kernel 或外部库 | `contract/catalog.rs` 声明 cell（契约、几何、目标、制品）；实现进 `aot/` 或 `tile/` 并经 `Kernels` 录制 | 在 host 按框架或型号分支、绕过目录自选实现 |
| 新增架构 | `target.rs`、新架构制品、tuning 候选与 baseline | 在 host 按 GPU 型号分支 |
| 改 KV / 状态 | `executor/state.rs`；逻辑生命周期在 `engine/state` | 在后端重建页表或前缀语义 |
| 改图 / capture | `resident/capture.rs`、`program.rs`、`arena.rs`、`planning/capacity.rs` | 复制第二套 slot 或图 |
| 改提交 / 资源 | `executor/provider.rs`、`owner/`、`submission.rs`、`execution.rs` | 绕过 `BackendProvider` 契约 |
| 改调优 | `tuning/**` | 用设备名或环境变量分派 |

新增 kernel 只注册真实可执行的精度与形状，未覆盖的显式 Unsupported。一次优化要么只改 cell（kernel、参数、制品），要么只改 host（图、融合、调度），不混在一个提交里。

构建与运行环境见 [CUDA README](../../crates/backend/cuda/README.md)，调优机制见 [CUDA 性能与调优](../performance/cuda-tuning.md)。
