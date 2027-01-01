# 第 18 章 多模态

[English](../../models/multimodal.md) | 简体中文

视觉路径由模型 provider 的模态声明（`ModalityPlan`）、图像 / 视频预处理、后端的视觉塔和文本侧位置编码组成。provider 声明权重、几何、模态与占位 token；通用 attention API 不包含模型名或硬件型号。目前视觉执行在 CUDA 上实现。

## 18.1 执行

- **视觉塔。** patch embed、LayerNorm、QKV / MLP / merger 投影、轴向 RoPE、按图 / 帧隔离的非因果 attention、tanh / erf GELU。视觉投影与 attention 使用补偿精度；head padding 必须配合 mask。
- **MRoPE。** 图像与视频位置来自合并后的 `(t, h, w)` 网格，decode 使用 rotary delta；普通文本三轴使用相同位置。
- **预处理。** 图像与视频共用一套 patch 布局：静帧在每个 temporal tap 上重复；视频按参考 processor 的 `fps` / `min_frames` / `max_frames` 抽帧、按整段像素预算缩放、补齐到 `temporal_patch_size` 的整数倍。RGB8 预处理对齐定点 bicubic、抗混叠与几何舍入。视频 prompt 的每个 temporal group 带 `<t seconds>` 与各自的 vision 边界，作为独立 media item 编码，与官方 processor 逐 token 一致。
- **融合 prefill。** 每个 media 行在设备流上拷入 lane 的外部 embedding 槽，embedding kernel 按每个 token 的 override 标志选择词表或外部向量，三轴位置写入 prefill 的 MRoPE 表。一个媒体 prompt 只需 `ceil(tokens / prefill_width)` 次图重放；没有 prompt 图时退回逐 token 路径，对齐合同不变。
- **槽位。** 媒体请求与文本请求共用槽位池：prompt 在池的 prompt 工作程序上重放，decode 与其他序列同批，三轴位置由每条 lane 自己给出。准入只为该请求的媒体行与编码峰值计费；放不进池旁边的显存、或上下文超过槽位容量时，才捕获私有执行图。
- **推测解码。** 块草稿只读目标模型的特征行，因此照常跟随媒体 prompt。草稿头要自己嵌入每个 prompt token，不能跟随：这样的序列在共享的验证步里只验证已提交的 token，其他序列照常成批起草。
- **前缀复用。** 媒体 token 以条目内容摘要派生的键参与前缀匹配，内容不同的 prompt 不会互相命中。前缀可以止于一个条目内部，后续的行与位置由新请求自己的 `MediaPlan` 给出。编码结果另按同一组键留在主机内存（空闲内存的 1/64，按最近使用淘汰），同一图片再次出现时不必重新编码。
- **DeepStack。** 视觉塔中 `deepstack_visual_indexes` 指定层的特征注入文本侧对应层的 media 行。
- **设备解码。** CUDA 检测到 nvJPEG 硬解能力时，支持的 JPEG 保留压缩字节在设备上解码，resize、归一化和 patch 布局也在设备上完成；其他图片在 CPU 工作池解码。

## 18.2 服务路径

OpenAI chat 的 `image_url` / `video_url` 与 Responses 的 `input_image` 进入服务路径：公开入口接受 `data:` 与 `http(s)`，拒绝 `file://` 与服务端绝对路径。每个 media item 随 `MediaPlan` 经过准入、调度与 `ExecutionTask`，在 prompt prefill 时编码；媒体 span、位置与 token 计数在编码前校验，不匹配时报错。

| 选项 | 说明 |
|---|---|
| `--limit-mm-per-prompt '{"image":N,"video":M}'` | 每个 prompt 的上限；全零只服务文本并跳过视觉塔；默认图片不限、视频 1 段 |
| `--mm-processor-kwargs` | 图片选项 JSON（`min_pixels` / `max_pixels` 或 `size`）；请求可用同名字段覆盖，`do_resize=false` 保留原尺寸（须能按 patch 与 merge 网格整除） |
| `--image-decoder auto\|cpu` | `auto` 在可用时用 nvJPEG；需要与 CPU 解码逐位一致时选 `cpu` |

限制（均为显式错误，不静默降级）：

- 同一 prompt 只支持一种媒体模态；
- media 状态存活期间拒绝 checkpoint；
- 视频解码依赖宿主 `ffmpeg` / `ffprobe`；
- 文本部署收到媒体时返回 `unsupported_feature`；
- 音频不在视觉路径范围内。

`cuda-multimodal-generate`、`cuda-multimodal-media`、`cuda-parity-2b` 是独立的数值与示例入口。
