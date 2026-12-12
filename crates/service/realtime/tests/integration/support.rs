use infer_core::{CancelSource, IdAllocator, RequestId, Result, SessionId};
use infer_realtime::{
    ConversationSnapshot, GenerationOptions, ReplyId, SessionEngine, VAD_FRAME_SAMPLES_16K,
};

#[derive(Debug, Clone, PartialEq)]
pub enum RecordedCall {
    Extend {
        request_id: RequestId,
        snapshot: ConversationSnapshot,
    },
    Generate {
        request_id: RequestId,
        reply_id: ReplyId,
        snapshot: ConversationSnapshot,
        speaker: String,
        generation: GenerationOptions,
    },
    Cancel {
        request_id: RequestId,
        source: CancelSource,
    },
}

#[derive(Default)]
pub struct MockEngine {
    ids: IdAllocator,
    pub calls: Vec<RecordedCall>,
}

impl SessionEngine for MockEngine {
    fn allocate_request_id(&mut self) -> Result<RequestId> {
        self.ids.allocate()
    }

    fn submit_extend(
        &mut self,
        request_id: RequestId,
        snapshot: ConversationSnapshot,
    ) -> Result<()> {
        self.calls.push(RecordedCall::Extend {
            request_id,
            snapshot,
        });
        Ok(())
    }

    fn submit_generate(
        &mut self,
        request_id: RequestId,
        reply_id: ReplyId,
        snapshot: ConversationSnapshot,
        speaker: &str,
        generation: &GenerationOptions,
    ) -> Result<()> {
        self.calls.push(RecordedCall::Generate {
            request_id,
            reply_id,
            snapshot,
            speaker: speaker.to_owned(),
            generation: generation.clone(),
        });
        Ok(())
    }

    fn cancel(&mut self, request_id: RequestId, source: CancelSource) -> Result<()> {
        self.calls.push(RecordedCall::Cancel { request_id, source });
        Ok(())
    }
}

pub fn silence_frames(frames: usize) -> Vec<i16> {
    vec![0i16; frames * VAD_FRAME_SAMPLES_16K]
}

pub fn speech_frames(frames: usize, amplitude: i16) -> Vec<i16> {
    vec![amplitude; frames * VAD_FRAME_SAMPLES_16K]
}

pub const fn test_session_id() -> SessionId {
    SessionId::ONE
}
