# CUDA kernel 制品工程

本目录保存主机程序嵌入的 AOT 设备制品。通用 Rust/cuTile kernel 位于 `../src/`，
跟随 Cargo 构建；本目录通过统一的 [制品清单](../../../../tools/cuda/kernels.json) 管理。
开发工具入口是 [kernels.py](../../../../tools/cuda/kernels.py)，不进入服务运行依赖。

## 技术选择

| 职责 | 采用的实现 | 边界 |
|---|---|---|
| 设备生命周期、buffer、CUDA Graph、调度 | Rust + CUDA Rust host runtime | 共用 stream、内存和错误处理 |
| 通用 tile 算子、投影、融合 | cuTile Rust | 沿用现有 Cargo 工具链 |
| 必须控制 warp、共享内存、向量访存和运算顺序的 SIMT | CUDA C++ / nvcc Fatbin | 手写 SIMT 的唯一入口；构建期编成多架构 fatbin（原生 cubin + PTX 兜底），无 C++ host runtime |
| Attention tensor-core（Prefill / QSA） | Vendored FlashInfer v0.7.7 头文件 + C++ Wrapper (`nvcc --fatbin`) | `third_party/flashinfer` + `kernels/flashinfer-{prefill,qsa}` |
| Hopper 上 256 维 BF16 分页 prefill 候选 | Vendored FlashAttention-3 头文件（sgl-attn，按 commit 固定）+ C++ Wrapper | `third_party/flash-attention-3` + `kernels/flash-attention-3`；mainloop、epilogue 与 kernel 主体不改，只加读取设备侧长度的 tile 调度器 |
| Hopper 上块缩放 FP8 投影候选（BF16 输出） | Vendored DeepGEMM 头文件（按 commit 固定）+ C++ Wrapper | `third_party/deepgemm` + `kernels/deepgemm-sm90a`；只实例化上游 kernel 模板的几种 tile，核体不改 |
| 编码器双向 attention 候选 | Vendored CUTLASS v4.9.0 FMHA（SM80 `mma.sync` 前向核）+ C++ Wrapper | `third_party/cutlass` + `kernels/cutlass-fmha`；wrapper 只做参数装配，核体不改 |
| cuBLASLt 等厂商库 | 已有 Rust adapter | 使用库算法，不复制为新的自研 kernel 系统 |

`cuda-oxide`（`oxide-attention`）已退役，原有 canonical FP8 SIMT attention 及其变体
（`simt-attention`、`shared-attention`、`vector-attention`、`vector-attention-combined`）
全部以 CUDA C++ 源码维护，并在构建期编译为支持 `sm_80+`（Ampere / Ada / Hopper / Blackwell）
的压缩多架构 `.fatbin`。详见 [CUDA 后端](../../../../docs/backends/cuda.md#124-制品与共享设备头)。

不同 dtype、KV 布局、硬件能力和数值 profile 仍然需要不同算法。`shared`、`vector`、
`combined` 是同一 canonical 合同下的实现变体；FlashInfer（BF16 / FP16 prefill 与 FP8/BF16 QSA）是不同数值/调度合同。

## 两种交付方式

同一份[制品清单](../../../../tools/cuda/kernels.json)管理离线冻结制品，构建期 `build.rs`
直接编译活跃 `.cu` 源码：

| 交付 | 适用 | 制品 | 校验 |
|---|---|---|---|
| 构建期编译（CMake + Ninja + `build.rs`） | CUDA C++ 内核与第三方库 wrapper | 源码入库，Linux `fatbin` 构建时由 CMake + Ninja 调用 `nvcc --fatbin --compress-mode=size` 编入 `OUT_DIR` 并以 `include_bytes!` 嵌入（原生 SASS cubin 含 `sm_90a`/`sm_100a`/`sm_120a` + 便携 PTX 兜底） | 计算内核与 CUTLASS wrapper 使用硬件默认 FFMA 生产编译参数；5 组 pinned 数值内核保留严格 IEEE 开关；FlashInfer 显式传 `--use_fast_math`；`ptxas` 门禁强制 0 B spill 与静态 0 意外 FP64 |
| Sidecar（`sidecar`） | `pool_gemv_bf16` 及需要按架构独立加载的 AOT cubin | 源码位于 `kernels/`，cubin 是构建产物，不入库 | 最低工具链基线，加载时校验 manifest 与 digest |

活跃手写 CUDA C++ 内核与 FlashInfer / CUTLASS wrapper 通过 `crates/backend/cuda-kernels/CMakeLists.txt` + `Ninja`（由 `build.rs` 编排）在构建期由本机/CI 的 `nvcc --fatbin --compress-mode=size` 编译为压缩多架构 fatbin，仓库内严格禁止签入任何 `.ptx`、`.cubin`、`.fatbin` 或 `.so` 产物。

## 清单与验收

```sh
make list-cuda-kernels
make check-cuda-artifacts
make check-cuda-lint
make check-vendored
```

`tools/cuda/kernels.json` 登记空内嵌清单（禁止遗留静态 PTX）与 sidecar 构建入口；
`crates/backend/cuda-kernels/third_party/<library>/upstream.json` 登记每个 vendored 库的固定 commit、
头文件清单与 SHA256；构建期 `build.rs` 递归注册所有头文件的 `rerun-if-changed`。

所有平台检查源文件与 vendored 上游头文件哈希及 CUDA 静态 lint，不要求本机安装 CUDA Toolkit 或 GPU。
`make check-rust` 和 `make test-cuda-hosted` 都调用同一入口。

## 共享设备头文件与分层目录

`common/` 目录存放仅 CUDA 使用的共享设备原语（`reduce.cuh`、`convert.cuh`、`math.cuh`、`canonical_fp8.cuh`、`mma.cuh`、`pdl.cuh`），
跨后端（MSL + CUDA）的 ABI、数学与权重/KV 编解码仍放在 `../../kernel-api/include/`。
各算子族目录内按职责与算法域拆分为语义化 `.cuh` 子模块（禁止 `_\d+\.cuh$` 数字分片），
大型算子族（`core-ops/`、`attention-ops/`、`recurrent-ops/`、`projection-ops/`）进一步拆成多个薄 `.cu` 编译单元并行编译为独立 `.fatbin`，
跨单元共享的家族内常量与内联辅助函数置于具名命名空间头文件中。
数值归约顺序、舍入契约以及只降不升的重复/长度门禁见
[CUDA 后端文档](../../../../docs/backends/cuda.md#124-制品与共享设备头)。

## 重建与同步

`tools/cuda/sync_vendored.py` 为每个库（`flashinfer`、`flash-attention-3`、`deepgemm`、`cutlass`）登记上游地址、include 目录与所属路径；
升级或重同步时从该库 wrapper（`kernels/flashinfer-*/*.cu`、`kernels/cutlass-*/*.cu`）的 include 解析
完整头文件闭包并更新 `upstream.json`，校验时拒绝缺失、篡改或无 wrapper 引用的头文件（支持 `--check-latest`
检查新版、`--from-local` 离线同步及 `--compile-check` 本地 `nvcc` 冒烟）：

```sh
make check-vendored-latest
make update-vendored LIBRARY=flashinfer REV=v0.7.7
make update-vendored LIBRARY=flash-attention-3 REV=<commit>
make update-vendored LIBRARY=deepgemm REV=<commit>
make update-vendored LIBRARY=cutlass REV=v4.9.0
```

活跃手写 CUDA C++ 内核固定不使用 fast-math，见 [NVIDIA 浮点说明](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html)；
`flashinfer-prefill` 与 `flashinfer-qsa` 按 FlashInfer 合同由 `build.rs` 显式传入 `--use_fast_math`
与 `-std=c++17`，并在启动期通过 `tuning` 和算子数值门禁验证。`sm_90a` 的 FA3 制品（`flashinfer-fa3`、
`flash-attention-3`）再加 `-DNDEBUG`：设备侧 `assert` 是一次函数调用，`ptxas` 会因此把整个 kernel 的
异步张量核指令（`wgmma`）串行化（编译提示 C7510）。

## 修改与准入

1. 先修改源码及相应测试，登记/更新构建参数和数值合同。
2. 在新输出目录生成候选，保留完整日志。`rebuild` 用于复现冻结制品；源码改变时应在
   独立候选目录运行相应生成器，不把 `verify` 失败解释为可以刷新所有哈希。
3. 对候选进行独立数值、CUDA Graph、完整模型质量和服务性能验收；方法见
   [CUDA 性能指南](../../../../docs/performance/cuda-tuning.md)。
4. 审查源码、产物和新证据后更新 provenance/manifest，以及必要的运行时 fingerprint。

完整性校验与字节重建证明的是来源和复现能力。它们不会自动提升质量资格，也不能代替
硬件运行或证明新设备上的性能。
