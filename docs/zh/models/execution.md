# 第 15 章 模型加载与执行

[English](../../models/execution.md) | 简体中文

## 15.1 加载链

```text
ModelPackage::open_with(registry) → WeightLoadPlan → load_weights / WeightTarget
    → backend assemble / compile → Engine admission / schedule
    → prefill chunks / incremental decode → workload postprocess
```

公共加载器校验 config、shard index、safetensors header、参数绑定与 shape，生成描述源 / 目标精度、驻留与暂存预算的 `WeightLoadPlan`。`WeightTarget` 拥有设备分配与上传同步，公共加载器不持有设备 handle。`inspect-package` 只预检权重驻留，完整预算以后端 preflight 与准入为准。

- **内存映射。** safetensors 分片以只读 mmap 打开，打开时只校验 header，payload 按需读取；上传直接借用映射字节。包打开期间不能原地改写权重文件，替换要用 rename。暂存预算仍保守地同时计入输入与转换缓冲。
- **分组件目录。** 根目录没有 `config.json` 时，`PackageSource` 选出唯一被已注册 provider 认领的子目录作为模型；tokenizer 与模板先在根目录找，再到该组件目录找。
- **失败清理。** I/O、非有限值、分配或上传失败时释放已创建的 handle。不可变权重可共享，可变资源每次重建。

## 15.2 包格式

至少包含 `config.json` 与 `model.safetensors`（或索引及全部分片）。`tokenizer.json` 与 `tokenizer_config.json` / `chat_template.jinja` 启用文本接口；`generation_config.json` 提供采样默认值与 EOS。可选的 `readouts.safetensors` 启用 projection 工作负载：

| Tensor | Shape |
|---|---|
| `embedding.weight` | `[embedding_dim, hidden_size]` |
| `rank.weight` / `rank.bias` | `[1, hidden_size]` / `[1]` |
| `decision.weight` / `decision.bias` | `[decision_channels, hidden_size]` / `[decision_channels]` |

额外的 embedding / rank / decision projection 由 CPU workload postprocess 执行，设备只需提供对应 hidden。GGUF 与 MLX 包见[权重与 KV 编码](../../models/weight-formats.md)。

## 15.3 精度

权重存储 dtype 不等于中间计算 dtype。模型 provider 声明 `PrecisionPolicy`（例如 `[nvfp4, bf16]`），加载时按设备能力解析；后端按策略与执行配置选择 activation、累加、KV 与 recurrent 状态精度。NVFP4 → BF16 的加载转换不恢复原始精度，并增加显存。

## 15.4 Prefill 与 decode

- 编译图给出单 token 的 activation shape，后端将其扩展为连续 chunk 行，并按 lifetime slot 复用 scratch。
- 无状态节点一次处理全部行；attention 先写 KV，再按绝对位置读取并应用因果掩码；conv / delta 在独占的 channel / head 内顺序推进各行。
- LM head 只计算最终输出或前缀边界的最后一行；Generate 只保留一行 hidden，Full readout 保留历史并单独报价。
- 前缀启用时 chunk 在页边界截断，KV 与 recurrent 快照必须对齐。
- 提交前校验全部 token、frontier 与页需求；失败时回滚页表与 lease，copy pin 保留到设备 fence。

算子覆盖 embedding、RMSNorm / QK norm、partial RoPE / MRoPE、GQA 与 attention gate、causal conv、GatedDeltaNet、gated norm、SwiGLU、残差、LM head 与 MoE。每个算子在各后端的覆盖由 `python3 tools/check/coverage.py` 给出。

## 15.5 MoE

执行图包含路由、选中专家投影与加权合并；路由留在 GPU，只计算 top-k 专家，但所有专家权重常驻显存（top-k 减少计算，不按比例减少驻留）。支持 top-k 归一化开关、共享专家与 sigmoid 门控、部分层使用普通 MLP；专家可以是逐专家矩阵或合并的 expert bank，支持 BF16、按通道与按块 FP8、GGUF 原始 block。没有专家 CPU 卸载或专家并行。

完整权重超出单卡时，验证方法是保留计算结构与真实注意力头尺寸、缩小层数 / 隐藏维度 / 词表 / 专家数，与独立参考对照。`examples/qwen-moe-*` 与 `examples/qwen-next-moe-*` 是这类缩小模型，由 `tools/fixtures/export-moe-golden.py` 用 Transformers 的 F32 eager 前向生成 golden；设备检查入口是 `cuda-moe-check` 示例。缩小模型提供可重复的正确性回归，不提供大模型的容量、长上下文或性能结论。
