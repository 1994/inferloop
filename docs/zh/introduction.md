# 第 1 章 概述

[English](../introduction.md) | 简体中文

inferloop 是面向 NVIDIA CUDA 与 Apple Metal 的 GPU 推理引擎。它把模型、调度、状态、设备执行和服务协议分成边界清楚的层，在不牺牲数值契约与资源安全的前提下追求端到端性能。本章介绍引擎的定位、贯穿全书的设计原则和整体结构，后续各章逐层展开。

## 1.1 定位

- **GPU 是唯一的生产执行设备。** CUDA 与 Metal 是正式后端；CPU 算子只作为独立的数值参考，用于测试，不注册为推理后端。不支持的能力返回明确的错误，而不是静默选择一条回退路径。
- **单进程、强类型的引擎。** 模型拓扑、调度策略、KV 生命周期和设备执行都在同一个 Rust 进程中，以类型化契约衔接，没有跨进程的序列化与 GIL。
- **服务就在引擎旁边。** OpenAI 兼容接口、Responses 状态、服务端工具循环和诊断控制面都是引擎的上层，能直接利用前缀快照、精确位置的状态保留和调度优先级，这些能力是外置网关拿不到的。

## 1.2 设计原则

- **性能是验收标准。** 每项改动都评估吞吐、TTFT / TPOT、尾延迟、内存峰值与启动成本；正确性、数值契约与内存安全不拿来交换。
- **所有权单一，生命周期显式。** 取消、超时与断连都不证明设备完成，资源保留到 fence 与 reader 结束。
- **热路径只执行，不解析。** 扩展与配置在加载期解析成静态 program。
- **决策归 engine，事实归设备。** 两个后端会写出相同语义的代码，就属于平台层。
- **推导优先，实测其次，常数最后**；性能收益落成默认行为，不交付环境变量开关。
- **按能力选择，不按名称**；公共层不出现模型名、GPU 型号或算法分支。

完整的工程规则见根目录 [AGENTS.md](../../AGENTS.md)。

## 1.3 整体结构

```text
客户端  ── HTTP / SSE / JSON-RPC
  │
服务层   frontdoor（协议与连接） · agentic（Responses 生命周期、工具循环） · storage
  │
引擎层   runtime（请求所有权与阶段推进）
         ├─ scheduler（队列、公平、批次与成本模型）
         ├─ state（逻辑页、KV、前缀与 StateRecipe）
         └─ workloads（采样、embedding、rerank、decision、推测语义）
  │      BackendProvider / KernelProvider（SPI）
设备层   CUDA · Metal（物理 buffer、kernel 选择、图录制与执行）
  │
模型层   provider（拓扑、权重语义、位置编码、草稿图） → compiler（校验与降级）
基础层   core（ID、错误、生命周期） · ir（请求、模型、执行） · spi（扩展契约）
```

一次请求从 frontdoor 进入，经输入准备、准入、调度、设备提交与完成、CPU 输出，最后交付给客户端。模型 provider 决定计算图，compiler 校验并降级，backend 绑定权重并在设备上执行；runtime 从 backend 获取已绑定的图，从不自行重建拓扑。

完整目录见[文档首页](README.md)。
