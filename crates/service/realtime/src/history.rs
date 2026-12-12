//! Semantic conversation log serving as the single source of truth for full-duplex turns.
use crate::constants::TALKER_FRAME_DURATION_MS;
use crate::types::ReplyId;
use std::sync::Arc;

/// One emitted assistant token together with its decoded UTF-8 text piece.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssistantToken {
    /// Vocabulary token ID produced by thinker.
    pub token_id: u32,
    /// Decoded UTF-8 text piece emitted to the client for this token.
    pub text: String,
}

/// One committed conversation turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConversationTurn {
    /// User speech represented as 8 s segmented audio windows plus final tail segment.
    UserAudio {
        /// Complete 8 s (`WINDOW_SAMPLES_16K`) windows followed by optional trailing segment.
        segments: Vec<Arc<[i16]>>,
    },
    /// Explicit text turn submitted by the client.
    UserText(String),
    /// Committed (complete or truncated) assistant response.
    Assistant {
        /// Concatenated text of retained assistant tokens.
        text: String,
        /// Token IDs retained for recomputation on subsequent turns.
        token_ids: Vec<u32>,
        /// Whether this turn was truncated by interruption.
        interrupted: bool,
    },
}

/// Immutable point-in-time snapshot handed to the engine on `Extend` or `Generate`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConversationSnapshot {
    /// Chronological turns up to this prefill/generation point.
    pub turns: Vec<ConversationTurn>,
}

/// Metadata kept briefly after an interrupted turn in case a late `playback.position` arrives.
#[derive(Debug, Clone)]
struct PendingTruncation {
    reply_id: ReplyId,
    /// Index in `turns` if a non-empty truncated assistant turn was inserted, else `None`.
    turn_index: Option<usize>,
    tokens: Vec<AssistantToken>,
    emitted_audio_frames: usize,
    preamble_frames: usize,
}

/// Conversation log owning all committed user and assistant turns and playback-based truncation.
#[derive(Debug, Default, Clone)]
pub struct ConversationLog {
    turns: Vec<ConversationTurn>,
    pending_truncation: Option<PendingTruncation>,
}

impl ConversationLog {
    /// Read-only view of committed turns.
    #[must_use]
    pub fn turns(&self) -> &[ConversationTurn] {
        &self.turns
    }

    /// Snapshot all committed turns into an immutable engine request input.
    #[must_use]
    pub fn snapshot(&self) -> ConversationSnapshot {
        ConversationSnapshot {
            turns: self.turns.clone(),
        }
    }

    /// Snapshot committed turns plus in-progress complete 8 s user audio windows for `Extend`.
    #[must_use]
    pub fn snapshot_with_audio_windows(
        &self,
        completed_windows: &[Arc<[i16]>],
    ) -> ConversationSnapshot {
        let mut turns = self.turns.clone();
        if !completed_windows.is_empty() {
            turns.push(ConversationTurn::UserAudio {
                segments: completed_windows.to_vec(),
            });
        }
        ConversationSnapshot { turns }
    }

    /// Append a completed user audio turn and freeze any prior turn's late truncation.
    pub fn commit_user_audio(&mut self, segments: Vec<Arc<[i16]>>) {
        self.pending_truncation = None;
        self.turns.push(ConversationTurn::UserAudio { segments });
    }

    /// Append a user text turn and freeze any prior turn's late truncation.
    pub fn commit_user_text(&mut self, text: String) {
        self.pending_truncation = None;
        self.turns.push(ConversationTurn::UserText(text));
    }

    /// Append a fully completed assistant turn.
    pub fn commit_assistant_complete(&mut self, tokens: &[AssistantToken]) {
        self.pending_truncation = None;
        if let Some(turn) = build_assistant_turn(tokens, tokens.len(), false) {
            self.turns.push(turn);
        }
    }

    /// Commit an interrupted assistant reply truncated to the client's played audio position.
    ///
    /// Returns the number of assistant tokens retained in history.
    pub fn commit_assistant_interrupted(
        &mut self,
        reply_id: ReplyId,
        tokens: Vec<AssistantToken>,
        emitted_audio_frames: usize,
        preamble_frames: usize,
        played_ms: Option<u64>,
    ) -> usize {
        let kept = played_ms.map_or(0, |ms| {
            spoken_tokens_for_playback(ms, emitted_audio_frames, preamble_frames, tokens.len())
        });
        let turn_index = build_assistant_turn(&tokens, kept, true).map(|turn| {
            let idx = self.turns.len();
            self.turns.push(turn);
            idx
        });
        self.pending_truncation = Some(PendingTruncation {
            reply_id,
            turn_index,
            tokens,
            emitted_audio_frames,
            preamble_frames,
        });
        kept
    }

    /// Re-apply a late `playback.position` for the immediately preceding interrupted reply before
    /// the next user turn has committed. Returns `Some(kept_tokens)` when applied.
    pub fn apply_late_playback_position(
        &mut self,
        reply_id: ReplyId,
        played_ms: u64,
    ) -> Option<usize> {
        let pending = self.pending_truncation.as_mut()?;
        if pending.reply_id != reply_id {
            return None;
        }
        let kept = spoken_tokens_for_playback(
            played_ms,
            pending.emitted_audio_frames,
            pending.preamble_frames,
            pending.tokens.len(),
        );
        match (
            pending.turn_index,
            build_assistant_turn(&pending.tokens, kept, true),
        ) {
            (Some(idx), Some(updated)) => {
                self.turns[idx] = updated;
            }
            (Some(idx), None) => {
                let _ = self.turns.remove(idx);
                pending.turn_index = None;
            }
            (None, Some(inserted)) => {
                let idx = self.turns.len();
                self.turns.push(inserted);
                pending.turn_index = Some(idx);
            }
            (None, None) => {}
        }
        Some(kept)
    }
}

/// Map a client `played_ms` report to the number of spoken assistant tokens.
///
/// Each talker frame advances the text alignment by one token after `preamble_frames` lead-in
/// frames (`frame = floor(played_ms / 80)`, clamped to `emitted_audio_frames`).
#[must_use]
pub fn spoken_tokens_for_playback(
    played_ms: u64,
    emitted_audio_frames: usize,
    preamble_frames: usize,
    emitted_tokens: usize,
) -> usize {
    let raw_frames = played_ms / TALKER_FRAME_DURATION_MS;
    let played_frames = usize::try_from(raw_frames)
        .unwrap_or(usize::MAX)
        .min(emitted_audio_frames);
    played_frames
        .saturating_sub(preamble_frames)
        .min(emitted_tokens)
}

fn build_assistant_turn(
    tokens: &[AssistantToken],
    keep: usize,
    interrupted: bool,
) -> Option<ConversationTurn> {
    let kept = &tokens[..keep.min(tokens.len())];
    if kept.is_empty() {
        return None;
    }
    let total_text_bytes: usize = kept.iter().map(|t| t.text.len()).sum();
    let mut text = String::with_capacity(total_text_bytes);
    let mut token_ids = Vec::with_capacity(kept.len());
    for token in kept {
        text.push_str(&token.text);
        token_ids.push(token.token_id);
    }
    Some(ConversationTurn::Assistant {
        text,
        token_ids,
        interrupted,
    })
}
