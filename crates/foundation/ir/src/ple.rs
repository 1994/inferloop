//! Per-Layer N-gram Embedding (PLE / Engram) model capability.
//!
//! PLE is orthogonal to decoder topology: any decoder or hybrid model (single-stream or
//! multi-stream hyper-connection) can attach a [`PleNgram`] specification on [`crate::ModelIr`]
//! to gather token-context n-gram embeddings from an offloaded or VRAM-resident table and inject
//! them into a target layer.
use infer_core::{Error, Result};
use serde::{Deserialize, Serialize};

/// Maximum n-gram window supported by [`PleNgram`].
pub const MAX_PLE_NGRAM: usize = 8;

/// Per-layer n-gram hash embedding (Engram / PLE) injected before a target decoder layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PleNgram {
    /// Zero-based layer index where PLE is injected.
    pub layer: usize,
    /// Maximum n-gram order (`>= 2`, e.g. `3` for bigrams and trigrams).
    pub ngram_size: usize,
    /// Hash heads per n-gram order (`n_heads = (ngram_size - 1) * heads_per_ngram`).
    pub heads_per_ngram: usize,
    /// Embedding width of each gathered table row (`ple_head_dim`, e.g. `128`).
    pub head_dim: usize,
    /// Depthwise causal conv kernel size (dilated by `ngram_size`).
    pub conv_kernel: usize,
    /// Token id that resets the n-gram predecessor window.
    pub eos_token_id: u32,
    /// Stand-in token id used for non-text / image positions when hashing.
    pub image_token_id: u32,
    /// 64-bit hash multipliers, length `ngram_size`.
    pub layer_multipliers: Vec<u64>,
    /// Table row offsets per hash head, length `n_heads`.
    pub head_offsets: Vec<u32>,
    /// Hash moduli per hash head, length `n_heads`.
    pub head_vocab_sizes: Vec<u32>,
}

impl PleNgram {
    /// Total number of hash heads gathered per token: `(ngram_size - 1) * heads_per_ngram`.
    #[must_use]
    pub const fn n_heads(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    /// Concatenated PLE embedding width per token: `n_heads() * head_dim`.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.n_heads() * self.head_dim
    }

    /// Number of historical frames retained by the dilated causal convolution:
    /// `(conv_kernel - 1) * ngram_size`.
    #[must_use]
    pub const fn conv_history(&self) -> usize {
        self.conv_kernel.saturating_sub(1) * self.ngram_size
    }

    /// Minimum number of rows required in the backing PLE embedding table.
    #[must_use]
    pub fn min_table_rows(&self) -> usize {
        self.head_offsets
            .iter()
            .zip(&self.head_vocab_sizes)
            .map(|(&offset, &size)| offset as usize + size as usize)
            .max()
            .unwrap_or(0)
    }

    /// Compute the `n_heads()` table row indices for `token` given its preceding tokens
    /// `prev_oldest_first` (at most `ngram_size - 1` predecessors; missing entries before sequence
    /// start or at/before `eos_token_id` are replaced with `eos_token_id`).
    pub fn row_indices(&self, token: u32, prev_oldest_first: &[u32], out: &mut [u32]) {
        let eos = self.eos_token_id;
        let n_gram = self.ngram_size;
        let per_gram = self.heads_per_ngram;
        let mut ctx = [eos; MAX_PLE_NGRAM];
        ctx[0] = token;
        let mut cut = false;
        for step in 1..n_gram.min(ctx.len()) {
            let prev = if cut || step > prev_oldest_first.len() {
                None
            } else {
                Some(prev_oldest_first[prev_oldest_first.len() - step])
            };
            match prev {
                Some(tok) if tok != eos => ctx[step] = tok,
                _ => {
                    cut = true;
                    ctx[step] = eos;
                }
            }
        }
        for order in 2..=n_gram {
            let mut mixed = u64::from(ctx[0]).wrapping_mul(self.layer_multipliers[0]);
            for (&tok, &mult) in ctx[1..order].iter().zip(&self.layer_multipliers[1..order]) {
                mixed ^= u64::from(tok).wrapping_mul(mult);
            }
            let base = (order - 2) * per_gram;
            for group in 0..per_gram {
                let head = base + group;
                let vocab = u64::from(self.head_vocab_sizes[head]);
                let offset = u64::from(self.head_offsets[head]);
                let row = (mixed % vocab) + offset;
                if let Some(slot) = out.get_mut(head) {
                    *slot = u32::try_from(row).unwrap_or(u32::MAX);
                }
            }
        }
    }

    /// # Errors
    /// Rejects malformed n-gram dimensions, out-of-range layer index, or mismatched hash tables.
    pub fn validate(&self, layers: usize) -> Result<()> {
        let n_heads = self.n_heads();
        if self.layer >= layers
            || self.ngram_size < 2
            || self.ngram_size > MAX_PLE_NGRAM
            || self.heads_per_ngram == 0
            || self.head_dim == 0
            || self.conv_kernel < 2
            || n_heads == 0
            || self.layer_multipliers.len() != self.ngram_size
            || self.head_offsets.len() != n_heads
            || self.head_vocab_sizes.len() != n_heads
            || self.head_vocab_sizes.contains(&0)
            || self
                .head_offsets
                .iter()
                .zip(&self.head_vocab_sizes)
                .any(|(&off, &sz)| off.checked_add(sz).is_none())
        {
            return Err(Error::invalid("invalid PLE n-gram specification"));
        }
        Ok(())
    }
}
