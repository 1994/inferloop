# 18. Multimodal input

English | [简体中文](../zh/models/multimodal.md)

The vision path consists of the modality plan that a model provider declares (`ModalityPlan`), image and video preprocessing, the backend's vision tower and the position encoding on the text side. The provider declares weights, geometry, modalities and placeholder tokens; the common attention API contains no model names or hardware models. This chapter describes the CUDA implementation.

## 18.1 Execution

- **Vision tower.** Patch embedding, LayerNorm, QKV, MLP and merger projections, axial RoPE, non-causal attention isolated by image or frame, and tanh or erf GELU. Vision projections and attention use compensated precision, and head padding must be paired with a mask.
- **MRoPE.** Image and video positions come from the merged `(t, h, w)` grid, and decode uses the rotary delta. Plain text has the same position on all three axes.
- **Preprocessing.** Images and video share one patch layout. A still frame is repeated on every temporal tap. Video frames are sampled by the reference processor's `fps`, `min_frames` and `max_frames`, scaled to a pixel budget for the whole clip and padded to a multiple of `temporal_patch_size`. RGB8 preprocessing matches fixed-point bicubic scaling, antialiasing and geometric rounding. Each temporal group in a video prompt carries `<t seconds>` and its own vision boundaries and is encoded as a separate media item, token for token the same as the official processor.
- **Merged prefill.** Each media row is copied on the device stream into the lane's external embedding slot. The embedding kernel takes the vocabulary or the external vector according to each token's override flag, and three-axis positions are written to the prefill's MRoPE table. A media prompt needs only `ceil(tokens / prefill_width)` graph replays. Without a prompt graph it runs token by token under the same alignment contract.
- **Slots.** Media and text requests share one slot pool. The prompt replays on the pool's prompt program, and decode is batched with other sequences, each lane supplying its own three-axis positions. Admission charges a request only for its media rows and its encoding peak. A private graph is captured only when these do not fit in memory beside the pool, or when the context exceeds a slot.
- **Speculative decoding.** A block draft reads only the target model's feature rows, so it follows media prompts as usual. A draft head has to embed every prompt token itself and cannot follow: in the shared verification step such a sequence verifies only its committed token, while the others are still drafted in batch.
- **Prefix reuse.** Media tokens match prefixes by keys derived from a digest of the item's content, so prompts with different content never hit each other. A prefix may end inside an item; the new request's `MediaPlan` supplies the rows and positions that follow. Encodings are also kept in host memory under the same keys (1/64 of free memory, least recently used evicted first), so an image that appears again is not encoded again.
- **DeepStack.** Features from the vision tower layers named by `deepstack_visual_indexes` are injected into the media rows of the matching text layers.
- **Decoding on the device.** When CUDA reports nvJPEG hardware decoding, supported JPEGs stay compressed until they are decoded on the device, where resizing, normalization and patch layout also run. Other images are decoded in the CPU worker pool.

## 18.2 Serving

`image_url` and `video_url` in OpenAI chat, and `input_image` in Responses, enter the serving path. Public routes accept `data:` and `http(s)` and refuse `file://` and absolute paths on the server. Each media item passes admission, scheduling and `ExecutionTask` with its `MediaPlan` and is encoded during prompt prefill. Media spans, positions and token counts are validated before encoding, and a mismatch is an error.

| Option | Meaning |
|---|---|
| `--limit-mm-per-prompt '{"image":N,"video":M}'` | Limits per prompt. All zero serves text only and skips the vision tower. By default any number of images and one video |
| `--mm-processor-kwargs` | Image options as JSON (`min_pixels` and `max_pixels`, or `size`). A request can override them with fields of the same name. `do_resize=false` keeps the original size, which must be divisible by the patch and merge grid |
| `--image-decoder auto\|cpu` | `auto` uses nvJPEG when available; choose `cpu` when the result must match CPU decoding bit for bit |

Limits, all of them explicit errors rather than silent degradation:

- A prompt may contain only one media modality.
- Checkpoints are refused while media state is alive.
- Decoding video needs `ffmpeg` and `ffprobe` on the host.
- A text-only deployment answers media with `unsupported_feature`.
- Audio is not part of the vision path.

`cuda-multimodal-generate`, `cuda-multimodal-media` and `cuda-parity-2b` are separate entry points for numerics and examples.
