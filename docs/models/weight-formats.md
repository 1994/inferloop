# 第 17 章 权重与 KV 编码

权重格式只是存储方式。适配层把 GGUF、MLX 等格式翻译成普通的 HF 配置与规范张量名，之后的 provider、recipe、编译、后端、推测解码与服务路径与 safetensors 完全相同。某个后端能否执行某种格式，由 `BackendDescription::formats` 独立声明。

## 17.1 GGUF

平台代码在 `storage::gguf`，不出现模型名；架构适配器在 `infer-model-providers` 的 `<family>/gguf/`，由 `ModelRegistry` 登记。

| 归属 | 内容 |
|---|---|
| 平台 | 容器解析、分组整数编码、tokenizer（按 `tokenizer.ggml.pre` 选切分规则）、mmproj 发现 |
| 平台 | llama.cpp 共有的 block 字段名（`common_block_field`） |
| 平台 | 尾部 `nextn` block 拆成草稿头（`LayerPlan`） |
| 平台 | 值变换的逆运算（`1 + w` 的 norm、`-exp(A_log)`），在解码 float 张量时做（`ValueTransform`） |
| 平台 | 每个存储张量必须有去处；未知张量、重复名、对量化张量做值变换都显式报错 |
| 平台 | mmproj：时间维 patch 融合成 Conv3D、视觉槽位、按 `clip.projector_type` 选适配器 |
| 适配器 | 合成 HF 配置；本架构特有的张量名、变换与形状；架构级校验 |

```rust
pub trait GgufArchitecture: Sync {
    fn name(&self) -> &'static str;                       // general.architecture
    fn config(&self, text: &Metadata, tensors: &[TensorSpec], vision: Option<&Metadata>)
        -> Result<Vec<u8>>;                               // HF config.json
    fn tensor(&self, tensor: &TensorSpec, layers: &LayerPlan, text: &Metadata)
        -> Option<MappedTensor>;
    fn validate(&self, text: &Metadata, tensors: &[TensorSpec]) -> Result<()> { Ok(()) }
    fn accepts_vision(&self) -> bool { false }
}
```

`GgufProjector` 对视觉编码器做同样的事（几何、张量名、预处理配置）。未登记的架构或 projector 报 Unsupported 并列出已知名字。

新增一个架构：

1. 在 `crates/model/providers/src/<family>/gguf/` 写适配器并登记；
2. `config` 从 `{arch}.*` 元数据合成 provider 能导入的 HF 配置（层数用 `LayerPlan::backbone`，MTP 层数用 `LayerPlan::draft`；缺 `output.weight` 即 tie）；
3. `tensor` 先查 `common_block_field`，再映射本架构特有字段，对照 llama.cpp `convert_hf_to_gguf.py` 的 `modify_tensors` 写明转换器做了什么；
4. 转换器做了加载时无法还原的变换时，`validate` 显式 Unsupported；
5. 在 `crates/model/providers/tests/integration/gguf/` 用公开 API 测配置合成与张量映射；用 BF16 GGUF 逐张量对照 safetensors，greedy 输出一致后再测量化文件与 MTP。

## 17.2 分组整数格式

GGML 的 Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q5_K/Q6_K 走同一条路径，每个事实只有一个位置：

| 事实 | 唯一位置 |
|---|---|
| 格式标签与几何（code 位宽、group 大小、zero point / bias） | `infer_ir::GroupedIntFormat` |
| GGML block 的位布局 | `infer_format::gguf::grouped::decode_span`（CPU 参考 `dequantize` 也走它） |
| 设备布局（packing、tile、term 下标与存储形式） | `infer_cuda_kernels::contract::{CodePacking, GroupedIntLayout, TermForm}` |
| CUDA host 打包 | `loading::GroupedIntTiled`（按 packing 分支，不按格式） |
| 设备上已编译的编码组合（packing × 零点或 bias × group × 存储形式） | `infer_cuda_kernels::contract::GroupedIntKind` |
| CUDA kernel | 解码原语只在 `kernels/common/grouped_int.cuh`，按 `GroupedIntKind` 实例化，不按格式名分支 |

每种格式解码为每值一个无符号 code 加每组一个 factor（和 bias）。4-bit code 两个一字节；5/6-bit 的低 4 位同样打包，高 1–2 位放在 nibble 之后的高位平面；8-bit 按字节存放。

factor 与 bias 有两种存储形式（`TermForm`）。`Values` 每组直接存 F32。`Scaled` 保留 Q4_K / Q5_K / Q6_K 的两级缩放：每 256 值一个半精度基数，每组一个 8-bit 乘数，kernel 解码时相乘，得到的 F32 与 `Values` 逐位相同。Q4_K 因此从每权重 6 bit 降到 4.6 bit，Q6_K 从 8 bit 降到 6.6 bit。后端用 `ProjectionOps::term_form` 声明它的 kernel 读哪种形式，加载时只上传那一种。

CUDA 按激活行数选 kernel：单行走带宽型 GEMV，同一输入的多个投影（格式可以不同，可与 BF16 混排）合成一次启动，投影前的归一化与收尾投影后的残差加也并入同一次启动；两到四行走同一种带宽型 GEMV，code 只解码一次、与每行的激活各做一次 F32 乘加；再多几行走 8 或 16 行的 BF16 张量核 tile，块内每个 warp 各算一段输入列；这两类 kernel 同样把同一输入的多个分组整数投影合成一次启动。更多行走 32 / 64 行的张量核 tile，每个块把权重解码一次、供各行激活共用；由 tile 数能否铺满设备决定何时换到它。没有编译对应组合的格式由通用行 kernel 执行。

`GgufPackage` 只返回原始 block，由各后端自己打包，Metal 复用 `decode_span` 与 `GroupedIntFormat`。新增一个与现有 packing 兼容的格式只需：`GroupedIntFormat` 一个变体、`decode_span` 一个分支、后端声明一行。

## 17.3 低比特格式

IQ1/IQ2/IQ3、Q2_0、MXFP4、NVFP4 是向量量化或查表格式：几个值共用一个码本索引。展开成“每值一个 code”会让模型体积膨胀数倍，因此：

- **专家权重保留原始 GGML block**，由 kernel 直接解码（重排成 tile 布局会让 Q4_K 专家从约 4.5 bpw 涨到约 6 bpw）。选中的 pair 不到专家数约三分之一的批次每个 warp 算一个输出；更大的批次先按专家给路由排序，再用 BF16 张量核 tile 处理选中同一专家的 pair，每个 tile 只解码一次权重，gate、up 与 SiLU 在同一次启动里完成；选择规则在 `ExpertPlan::raw_form`；GGUF 的每专家输出 `*.scale` 绑定为专家视图的输出 scale，IR 与 CPU 参考按 `scale[e] * (W_e x)` 实现。
- **dense 投影**中出现的少量此类张量走“解码 → 8-bit code”路径。
- `decode_span` 仍为每种格式写一个分支，它是 CPU 参考与 dense 路径的唯一来源；码本表只在 `infer-ggml-tables` 定义一次，由 kernel-api 生成给 shader，不手抄第二份。

safetensors 的 NVFP4 专家（modelopt）是否还按 NVFP4 激活校准，由 checkpoint 是否带 `input_scale` 决定：带了就绑定为 `DeviceWeight::Nvfp4Amax { input: Some(..) }`，专家库的 `quantized_inputs` 随之置位，kernel 契约得到 `Nvfp4Inputs::Nvfp4`，CUDA 在有 FP4 张量核的设备上对 prompt 宽度的宽 tile 用每行动态 scale 量化输入并走 W4A4；否则一律以 BF16 激活计算。静态 `input_scale` 只作为声明，不参与量化。

### 加载时改用 FP8 或 NVFP4

`--quantize-projections fp8`（CUDA）把 checkpoint 以浮点保存、且较短边不小于 512 的投影在加载时重新编码为按输出通道缩放的 FP8，输入逐 token 量化。它会改变数值，换来更少的权重读取与 FP8 张量核，默认 `off`，由部署者选择。checkpoint 已经量化的权重、与词表共享的输出头、按 head 宽度补齐的投影和超过主机暂存上限（2 GiB）的单个权重保持原样，编码器模型拒绝这个选项；加载前的容量检查仍按 checkpoint 自身的字节数计算；超连接混合、路由器等窄投影保持原样，它们字节占比小而驱动门控，对粗码最敏感。规则只有一处：`loading::ProjectionQuantization`。

FP8 与 NVFP4 投影不改变激活的存储类型：BF16 激活的图照常使用 BF16 arena，投影直接从 BF16 行量化输入、把结果按 token 与通道两个系数缩放后写回 BF16。只有没有选到 cuBLASLt 算法的形状才经 F32 桥接缓冲走自研 kernel。单路请求的小验证批次不适合这个选项：默认的稠密 kernel 能一次算完共用输入的几个投影，FP8 则每个投影都要各自量化、相乘、缩放。


`--quantize-projections nvfp4` 更激进：同一批投影改存为 NVFP4（每 16 个值一个 E4M3 缩放），输入也量化为 NVFP4，由 cuBLASLt 直接从 FP4 码算出 BF16 行。输出头（块草稿与目标共用）以及一行不能整除成 16 值块的投影仍用 FP8。checkpoint 没有激活校准数据，所以输入的全局缩放取固定值，使幅值 1024 以内的激活不被截断；每块自己的缩放承担其余动态范围。损失主要来自 4 位激活，小模型更明显，换用前应在自己的任务上比对质量。

## 17.4 MLX

MLX 布局是数据，不写代码，照抄 `mlx_lm.models.<model_type>` 的 `sanitize`：

```rust
pub static ACME_MLX: MlxLayout = MlxLayout {
    model_type: "acme",
    renames: &[],                        // 规范名前缀 → 存储名前缀，第一条命中生效
    root: "",                            // 没有命中改名时加的前缀
    plus_one_norms: &[],                 // 存成 `1 + w` 的一维 norm 后缀
    stacked_experts: Some("switch_mlp"), // 路由专家堆叠到的模块
};
```

堆叠的专家库（data、scales、biases）由平台按专家切成视图绑定，绑定为 `DeviceWeight::MlxAffine`。只有 Metal 声明支持 MLX。

## 17.5 KV 编码

KV 编码是运行时策略，与权重编码无关，不写进 `WeightEncoding` 或 GGUF 元数据：

- `infer_ir::KvCacheEncoding`：`F32`、`F16`、`Bf16`、`Fp8E4m3`、`NvFp4`。选择顺序：`--kv-cache-dtype` > CUDA 按权重格式的默认（NVFP4 权重存 `NvFp4`，FP8 权重存 `Fp8E4m3`）> 包声明（checkpoint 的 `kv_cache_scheme`）> BF16。F16 不作为 CUDA 的默认，也不跟随 F16 checkpoint：16 位 KV 里只有 BF16 页有张量核 prompt kernel，且 attention 本就以 BF16 计算。包声明了后端存不了的编码时加载前报错。
- 页字节、前缀与 checkpoint 身份都包含 KV 编码，不同编码之间不复用页。编码以 `StorageUnit`（若干元素占若干字节）计价：标量编码一元素一单位，NVFP4 一单位是 16 个值占 9 字节；`StateRecipe` 的 KV 区域按整单位计 extent，一行不能切开一个块。
- CUDA 的 F16、FP8 与 NVFP4 共用同一条“窄 KV”通道（分页、slot 绑定、导出、前缀复制与预算），F16 使用单位 scale；Metal 存 F32 或 F16，以 F32 累加，checkpoint 以 F32 保存页，NVFP4 在 Metal 上报 Unsupported。
- K、V 分别选择与 Q8_0 / Q4_0 块量化 KV 尚未实现。

### NVFP4 KV

一行 `dim` 个值（`dim` 为 16 的倍数）先存 `dim / 2` 字节 E2M1 码（第 2i 个值在第 i 字节的低 4 位），后接 `dim / 16` 个 UE4M3 块 scale，每块覆盖相邻 16 个值，所以一行 `dim * 9 / 16` 字节（d256 为 144 字节，FP8 为 256 字节）。值等于 `E2M1 × 块 scale × g`，`g` 是每个张量的全局 scale，取 checkpoint 的 FP8 静态 KV scale 除以 6（E2M1 的最大值），以原有 `k_scale` / `v_scale` 传给 kernel。共享 codec 在 `kernel-api/include/infer_kv_nvfp4.h`。

- 写入：一个对齐的半 warp 量化一块，块 scale 为 `e4m3_rn(min(amax / (6g), 448))`，码按最近偶数舍入、在 6 处饱和；读取精确还原。
- decode、split、fast split（d128 / d256）与 pooled verify 直接读 NVFP4 页，各有独立的 `*_nvfp4` 入口，FP8 与 BF16 入口的寄存器与共享内存不受影响。
- 稀疏 attention 由 FlashInfer QSA kernel 直接读 NVFP4 页（块 scale 与码共用同一组 stride），其他形状走 `qsa_attend_nvfp4`。
- 稠密 prefill 在有 FP8 tensor core 的设备上先把页解码为 FP8 staging（值除以 8，2 的幂不引入舍入），再用恒等页表运行分页 FP8 FlashInfer kernel，scale 乘回 8；加载期调优按 FP8 夹具测量这一梯。
- CUDA 默认：在有 FP8 tensor core 的设备上，含 NVFP4 权重的 checkpoint 存 NVFP4 KV，含 FP8 权重的存 FP8 KV；没有 KV scale 时 scale 为 1。能不能用由 kernel 目录回答：图里每个读 KV 的 attention（稠密或稀疏）在 prefill 与 decode 阶段都要有声明了该编码与头宽的 cell，否则依次换更宽的编码，最后用包默认（BF16），并在日志写明原因。新增 kernel 或架构只需声明 cell，默认值随之改变。选择只读图和目录，不做测量；`--kv-cache-dtype` 可以覆盖，显式要求 `nvfp4` 而图不满足时报 Unsupported。独立的块草稿（DFlash2）只读目标的 fused feature，K/V 存在自己的环里，不影响目标 KV 的编码。
