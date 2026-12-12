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
| Attention tensor-core（Prefill / QSA） | Vendored FlashInfer v0.7.7 头文件 + C++ Wrapper (`nvcc --fatbin`) | `third_party/flashinfer` + `kernels/flashinfer-{prefill,qsa}`；通过 `tools/cuda/sync_flashinfer.py` 固定 commit 同步并校验 SHA256 |
| cuBLASLt 等厂商库 | 已有 Rust adapter | 使用库算法，不复制为新的自研 kernel 系统 |

`cuda-oxide`（`oxide-attention`）已退役，原有 canonical FP8 SIMT attention 及其变体
（`simt-attention`、`shared-attention`、`vector-attention`、`vector-attention-combined`）
全部以 CUDA C++ 源码维护，并在构建期编译为支持 `sm_80+`（Ampere / Ada / Hopper / Blackwell）
的压缩多架构 `.fatbin`。详见[技术选型复核](../../../../docs/research/cuda-kernel-engineering-2026-10-23.md#技术选型复核)。

不同 dtype、KV 布局、硬件能力和数值 profile 仍然需要不同算法。`shared`、`vector`、
`combined` 是同一 canonical 合同下的实现变体；FlashInfer（BF16 / FP16 prefill 与 FP8/BF16 QSA）是不同数值/调度合同。

## 两种交付方式

同一份[制品清单](../../../../tools/cuda/kernels.json)管理离线冻结制品，构建期 `build.rs`
直接编译活跃 `.cu` 源码：

| 交付 | 适用 | 制品 | 校验 |
|---|---|---|---|
| 构建期编译（`build.rs`） | `dense-gemv`、`encoder-ops`、`expert-ops`、`flashinfer-prefill`、`flashinfer-qsa`、`grouped-int-dot`、`hyper-ops`、`inkling-ops`、`image-preprocess`、`simt-attention`、`shared-attention`、`vector-attention`、`vector-attention-combined` | 源码入库，Linux `tile` 构建时由 `nvcc --fatbin --compress-mode=size` 编入 `OUT_DIR` 并以 `include_bytes!` 嵌入（含主流 SM 原生 SASS cubin + PTX 兜底） | 确定性浮点参数（FlashInfer 显式传 `--use_fast_math`）；vendored headers 由 `sync_flashinfer.py --verify` 逐文件校验 SHA256 |
| 冻结内嵌（`kernels`） | `image-preprocess-portable` | PTX 入库，编译时嵌入 | `kernels.py verify` 校验哈希、来源与便携 PTX ≤ 9.2 |
| Sidecar（`sidecar`） | `pool_gemv_bf16` 及需要按架构独立加载的 AOT cubin | 源码位于 `kernels/`，cubin 是构建产物，不入库 | 最低工具链基线，加载时校验 manifest 与 digest |

活跃手写 CUDA C++ 内核与 FlashInfer wrapper 通过 `crates/backend/cuda-kernels/build.rs` 在构建期直接由本机/CI 的 `nvcc --fatbin --compress-mode=size` 编译为压缩多架构 fatbin（内含 `sm_75`/`sm_80`～`sm_120` 原生 SASS cubin，零冷启动 JIT，并附带便携 PTX 作为未来架构兜底），不再签入 `.ptx`/`.so` 产物；Volta/AOT 兜底 `image-preprocess-portable` 仍保留冻结内嵌制品。

## 清单与验收

```sh
make list-cuda-kernels
make check-cuda-artifacts
make check-flashinfer
```

`tools/cuda/kernels.json` 登记便携兜底制品的生成器、源文件、PTX、目标架构、符号和数值 profile；
`crates/backend/cuda-kernels/third_party/flashinfer/upstream.json` 登记 vendored FlashInfer
头文件清单与 SHA256，并在构建期由 `build.rs` 递归注册所有头文件的 `rerun-if-changed` 与 `INFER_FLASHINFER_REV`。

所有平台检查源文件、PTX 与 vendored 上游头文件哈希，不要求本机安装 CUDA Toolkit 或 GPU。
`make check-rust` 和 `make test-cuda-hosted` 都调用同一入口。

## 重建与同步

升级或重同步上游 FlashInfer 时，`sync_flashinfer.py` 会从 `kernels/flashinfer-*/*.cu` 的
`#include <flashinfer/...>` 自动解析完整头文件依赖闭包并更新 `upstream.json`（支持 `--check-latest`
检查新版、`--from-local` 离线同步及 `--compile-check` 本地 `nvcc` 冒烟）：

```sh
make check-flashinfer-latest
make update-flashinfer FLASHINFER_REV=v0.7.7
```

活跃手写 CUDA C++ 内核固定不使用 fast-math，见 [NVIDIA 浮点说明](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html)；
`flashinfer-prefill` 与 `flashinfer-qsa` 按 FlashInfer 合同由 `build.rs` 显式传入 `--use_fast_math`
与 `-std=c++17`，并在启动期通过 `tuning` 和算子数值门禁验证。

## 修改与准入

1. 先修改源码及相应测试，登记/更新构建参数和数值合同。
2. 在新输出目录生成候选，保留完整日志。`rebuild` 用于复现冻结制品；源码改变时应在
   独立候选目录运行相应生成器，不把 `verify` 失败解释为可以刷新所有哈希。
3. 对候选进行独立数值、CUDA Graph、完整模型质量和服务性能验收；方法见
   [CUDA 性能指南](../../../../docs/guides/cuda-performance.md)。
4. 审查源码、产物和新证据后更新 provenance/manifest，以及必要的运行时 fingerprint。

完整性校验与字节重建证明的是来源和复现能力。它们不会自动提升质量资格，也不能代替
硬件运行或证明新设备上的性能。
