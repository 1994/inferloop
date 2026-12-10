use super::{DEFAULT_PREFILL_CHUNK_TOKENS, MetalBackend};
use crate::constants::{EXPERT_MATRIX_MAX_ROWS, EXPERT_MMA_TOKENS};
use infer_ir::{BackboneKind, FeedForward, ModelIr};

/// Default prefill rows for bidirectional encoder models, so standard long-context embeddings
/// run in one chunk without `--max-num-batched-tokens`.
const ENCODER_PREFILL_CHUNK_TOKENS: usize = 2048;
/// Token tiles of the grouped expert kernel one prefill chunk should give each expert on average.
/// With one tile per expert most tiles are partly empty and each expert's weights are decoded
/// for few tokens; on an M4, Inkling-2-Mini (128 experts, 8 active) prefills a ~2.5k-token prompt
/// in 21.8 s with 256-row chunks (one tile per expert) and 18.6 s with 512 (two).
const PREFILL_EXPERT_TILES: usize = 2;

impl MetalBackend {
    /// The prefill chunk rows to use for `model` when the operator does not set one.
    ///
    /// Dense decoders keep the default. A mixture-of-experts model raises it until a chunk gives
    /// every expert two token tiles of the grouped expert kernel on average, up to the rows the grouped
    /// expert kernel accepts; a longer chunk holds back concurrent decodes for longer, so only
    /// models whose prefill gains from it pay that. Encoders use a long chunk so one embedding
    /// request fits in a single pass.
    #[must_use]
    pub fn default_prefill_chunk_tokens(model: &ModelIr) -> usize {
        let mut rows = DEFAULT_PREFILL_CHUNK_TOKENS;
        if let FeedForward::Moe {
            experts, active, ..
        } = model.feed_forward
            && active > 0
        {
            let tile = usize::try_from(EXPERT_MMA_TOKENS).unwrap_or(usize::MAX);
            let limit = usize::try_from(EXPERT_MATRIX_MAX_ROWS).unwrap_or(usize::MAX);
            let wanted = experts
                .saturating_mul(PREFILL_EXPERT_TILES)
                .saturating_mul(tile)
                .div_ceil(active);
            rows = rows.max(wanted.min(limit));
        }
        if model.backbone == BackboneKind::Encoder {
            rows = rows.max(ENCODER_PREFILL_CHUNK_TOKENS);
        }
        rows
    }
}
