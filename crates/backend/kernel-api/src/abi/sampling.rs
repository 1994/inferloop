//! Per-row parameters and results of the device sampling kernel.
use super::SampleRow;
use infer_core::{Error, Result};
use infer_ir::Sampling;

/// Output words per sampled row: the token, then its [`SampleStatus`] code.
pub const SAMPLE_RESULT_WORDS: u32 = 2;

/// Most tokens one row's draft distribution lists; its block holds this many token ids, then as
/// many F32 probabilities.
pub const SAMPLE_DRAFT_TOKENS: u32 = 16;

/// What the sampling kernel decides for one row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleMode {
    /// Leave the row's output words untouched.
    Skip,
    /// Draw one token from the filtered distribution.
    Draw,
    /// Accept or replace a speculative candidate by exact rejection sampling.
    Verify,
}
impl SampleMode {
    pub(super) const ALL: [Self; 3] = [Self::Skip, Self::Draw, Self::Verify];
    /// The mode code kernels compare against.
    #[must_use]
    pub const fn code(self) -> u32 {
        self as u32
    }
    pub(super) const fn macro_name(self) -> &'static str {
        match self {
            Self::Skip => "INFER_SAMPLE_MODE_SKIP",
            Self::Draw => "INFER_SAMPLE_MODE_DRAW",
            Self::Verify => "INFER_SAMPLE_MODE_VERIFY",
        }
    }
}

/// How the sampling kernel decided one row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleStatus {
    /// A draw row's token.
    Drawn,
    /// A verify row accepted its candidate, which is the token.
    Accepted,
    /// A verify row rejected its candidate; the token comes from the residual distribution.
    Replaced,
    /// The decision reaches past the ranked prefix the kernel keeps; the token word is
    /// unspecified and the host decides from the full logits row.
    Fallback,
    /// A logit in the row is not finite; the token word is unspecified.
    Invalid,
}
impl SampleStatus {
    pub(super) const ALL: [Self; 5] = [
        Self::Drawn,
        Self::Accepted,
        Self::Replaced,
        Self::Fallback,
        Self::Invalid,
    ];
    /// The status code kernels write.
    #[must_use]
    pub const fn code(self) -> u32 {
        self as u32
    }
    /// The status a kernel wrote, or `None` for a code no kernel writes.
    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|status| status.code() == code)
    }
    pub(super) const fn macro_name(self) -> &'static str {
        match self {
            Self::Drawn => "INFER_SAMPLE_STATUS_DRAWN",
            Self::Accepted => "INFER_SAMPLE_STATUS_ACCEPTED",
            Self::Replaced => "INFER_SAMPLE_STATUS_REPLACED",
            Self::Fallback => "INFER_SAMPLE_STATUS_FALLBACK",
            Self::Invalid => "INFER_SAMPLE_STATUS_INVALID",
        }
    }
}

impl SampleRow {
    /// A row the kernel leaves untouched.
    #[must_use]
    pub fn skip() -> Self {
        Self::default()
    }

    /// A row that draws one token from `sampling`'s distribution at `uniform`.
    ///
    /// # Errors
    /// Rejects invalid sampling parameters, a uniform outside `[0, 1)`, and penalties, which the
    /// kernel does not apply.
    pub fn draw(sampling: &Sampling, uniform: f64) -> Result<Self> {
        let mut row = Self::filtered(sampling)?;
        row.mode = SampleMode::Draw.code();
        (row.uniform_low, row.uniform_high) = words(uniform)?;
        Ok(row)
    }

    /// A row that verifies `candidate`, chosen outright by the draft, against `sampling`'s
    /// distribution, with the acceptance and correction uniforms host verification draws.
    ///
    /// # Errors
    /// Rejects invalid sampling parameters, uniforms outside `[0, 1)`, and penalties, which the
    /// kernel does not apply.
    pub fn verify(
        sampling: &Sampling,
        candidate: u32,
        (acceptance, correction): (f64, f64),
    ) -> Result<Self> {
        let mut row = Self::filtered(sampling)?;
        row.mode = SampleMode::Verify.code();
        row.candidate = candidate;
        (row.uniform_low, row.uniform_high) = words(acceptance)?;
        (row.correction_low, row.correction_high) = words(correction)?;
        Ok(row)
    }

    /// This verify row for a candidate drawn from the leading `support` tokens of its draft block.
    ///
    /// # Errors
    /// Rejects an empty support and one past [`SAMPLE_DRAFT_TOKENS`].
    pub fn drawn_from(mut self, support: usize) -> Result<Self> {
        self.support = u32::try_from(support)
            .ok()
            .filter(|support| (1..=SAMPLE_DRAFT_TOKENS).contains(support))
            .ok_or_else(|| Error::unsupported("draft distribution past the sampling kernel's"))?;
        Ok(self)
    }

    fn filtered(sampling: &Sampling) -> Result<Self> {
        sampling.validate()?;
        if sampling.penalizes() {
            return Err(Error::unsupported(
                "device sampling does not apply penalties",
            ));
        }
        Ok(Self {
            // A bound past the token ABI keeps every token, as no truncation does.
            top_k: sampling
                .top_k
                .and_then(|k| u32::try_from(k).ok())
                .unwrap_or(0),
            temperature: sampling.temperature,
            top_p: sampling.top_p,
            min_p: sampling.min_p,
            ..Self::default()
        })
    }
}

/// An F64 uniform as its low and high bit words.
fn words(uniform: f64) -> Result<(u32, u32)> {
    if !(0.0..1.0).contains(&uniform) {
        return Err(Error::invalid("sampling uniform outside [0, 1)"));
    }
    let bits = uniform.to_bits();
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Splits the 64-bit pattern into its two 32-bit halves"
    )]
    Ok((bits as u32, (bits >> u32::BITS) as u32))
}
