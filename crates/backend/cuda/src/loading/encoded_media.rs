//! Encoded media kept in host memory, so a later prompt with the same item skips the encoder.
use super::MediaEncoding;
use crate::device::host_memory::available_bytes;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

/// Share (`1 / 64`) of the memory the host can give that encoded media may take: with 64 GB
/// free, about thirty one-megapixel images.
const HOST_SHARE_DIVISOR: usize = 64;

/// Encoded items by their prompt identity keys, least recently used first.
///
/// The next turn of a conversation, and other prompts about the same image, read the item's rows
/// again whenever the prefix they reuse ends before or inside it.
pub(super) struct EncodedMedia {
    kept: Mutex<Kept>,
    budget: usize,
}

#[derive(Default)]
struct Kept {
    items: VecDeque<(Box<[u32]>, Arc<MediaEncoding>)>,
    bytes: usize,
}

impl EncodedMedia {
    /// A cache sized from the memory the host has free now; a host that does not say keeps none.
    pub(super) fn for_host() -> Self {
        Self::new(available_bytes().map_or(0, |bytes| bytes / HOST_SHARE_DIVISOR))
    }

    pub(super) fn new(budget: usize) -> Self {
        Self {
            kept: Mutex::default(),
            budget,
        }
    }

    /// The rows of the item with these identity keys, if kept.
    pub(super) fn get(&self, keys: &[u32]) -> Option<Arc<MediaEncoding>> {
        // The cache only saves time, so a poisoned lock reads as a miss.
        let mut kept = self.kept.lock().ok()?;
        let at = kept.items.iter().position(|(item, _)| **item == *keys)?;
        let entry = kept.items.remove(at)?;
        let encoded = Arc::clone(&entry.1);
        kept.items.push_back(entry);
        drop(kept);
        Some(encoded)
    }

    /// Keep an item's rows, giving up the least recently used ones past the budget.
    pub(super) fn keep(&self, keys: &[u32], encoded: &Arc<MediaEncoding>) {
        let bytes = encoded.retained_bytes();
        let Ok(mut kept) = self.kept.lock() else {
            return;
        };
        if bytes > self.budget || kept.items.iter().any(|(item, _)| **item == *keys) {
            return;
        }
        while kept.bytes.saturating_add(bytes) > self.budget {
            let Some((_, oldest)) = kept.items.pop_front() else {
                break;
            };
            kept.bytes = kept.bytes.saturating_sub(oldest.retained_bytes());
        }
        kept.bytes = kept.bytes.saturating_add(bytes);
        kept.items.push_back((keys.into(), Arc::clone(encoded)));
    }
}
