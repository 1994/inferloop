//! Admission quotes against the actual tensors allocated for small draft geometries.
use super::super::*;
use crate::device::device_error;

fn geometry() -> Geometry {
    Geometry {
        hidden: 512,
        intermediate: 1024,
        heads: 4,
        kv_heads: 2,
        head_dim: 128,
        vocabulary: 4096,
        block: 8,
        window: 100,
        rank: 16,
        top_k: 16,
        groups: 32,
        group_size: 16,
        mask_token: 0,
        epsilon: 1e-6,
        causal: false,
        spine: None,
    }
}

fn spine_geometry(block: usize) -> Geometry {
    Geometry {
        hidden: 512,
        intermediate: 1024,
        heads: 4,
        kv_heads: 2,
        head_dim: 128,
        vocabulary: 4096,
        block,
        window: 100,
        rank: 64,
        top_k: 8,
        groups: 0,
        group_size: 0,
        mask_token: 0,
        epsilon: 1e-6,
        causal: true,
        spine: Some(SpineGeometry {
            transfer_dim: 32,
            message_dim: 64,
            transfer_eps: 1e-6,
        }),
    }
}

#[test]
fn draft_quotes_reject_overflow_before_allocation() {
    let g = geometry();
    assert!(budget::fixed_bytes(&g, usize::MAX, usize::MAX).is_err());
    assert!(budget::pooled_bytes(&g, usize::MAX, 128).is_err());
    for block in [8, 16] {
        let ds = spine_geometry(block);
        assert!(budget::fixed_bytes(&ds, usize::MAX, usize::MAX).is_err());
        assert!(budget::pooled_bytes(&ds, usize::MAX, 128).is_err());
    }
}

#[test]
fn prompt_uploads_scales_with_runtime_prefill_width() {
    assert_eq!(prompt_uploads(0), 3);
    assert_eq!(prompt_uploads(64), 3);
    assert_eq!(prompt_uploads(1024), 6);
    assert_eq!(prompt_uploads(2048), 10);
    assert_eq!(prompt_uploads(3072), 14);
    assert_eq!(prompt_uploads(4096), 18);
    // Every chunk split at any internal prefix boundary must fit within the derived slot ring.
    for width in [32, 64, 128, 256, 512, 1024, 2048, 3072, 4096] {
        let slots = prompt_uploads(width);
        for boundary in [
            0,
            1,
            64.min(width),
            width / 2,
            width.saturating_sub(1),
            width,
        ] {
            let replays = boundary.div_ceil(PROMPT_ROWS) + (width - boundary).div_ceil(PROMPT_ROWS);
            assert!(
                replays <= slots,
                "width {width} boundary {boundary}: {replays} replays exceed {slots} slots"
            );
        }
    }
}

fn bytes<T: DType>(memory: &Allocation<T>) -> u64 {
    (memory.len() * size_of::<T>()) as u64
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run inside safe-run"]
fn draft_buffer_quotes_cover_allocated_tensors_at_every_width() -> Result<()> {
    let device = CudaDevice::new(0)?;
    for g in [geometry(), spine_geometry(8), spine_geometry(16)] {
        assert_quotes_match_allocations(&device, g)?;
    }
    Ok(())
}

fn assert_quotes_match_allocations(device: &CudaDevice, g: Geometry) -> Result<()> {
    let multiprocessors =
        usize::try_from(device.profile()?.multiprocessors).map_err(device_error)?;
    for slots in [1, 2, 4, 8] {
        let rows = slots * g.block;
        let work = Ingest::new(device, &g, rows)?;
        let ingestion = bytes(&work.meta)
            + bytes(&work.normed)
            + bytes(&work.k)
            + bytes(&work.v)
            + bytes(&work.k_normed)
            + bytes(&work.k_rotated)
            + work.mma_scratch.as_ref().map_or(0, bytes);
        let w = ProposeBuffers::new(device, &g, slots)?;
        let block_floats = w.block_draft.as_ref().map_or(0, |df| {
            bytes(&df.coefficients) + bytes(&df.conv) + bytes(&df.selector)
        });
        let spine_floats: u64 = w
            .spine
            .as_ref()
            .map_or(0, |ds| ds.iter_bytes().map(bytes).sum());
        let floats = [
            &w.stream[0],
            &w.stream[1],
            &w.normed,
            &w.q,
            &w.k,
            &w.v,
            &w.q_normed,
            &w.k_normed,
            &w.q_rotated,
            &w.k_rotated,
            &w.attention,
            &w.projected,
            &w.gate,
            &w.up,
            &w.activated,
            &w.logits,
            &w.partial_values,
            &w.unary,
        ]
        .into_iter()
        .map(bytes)
        .sum::<u64>()
            + block_floats
            + spine_floats;
        let ints = [&w.meta, &w.partial_ids, &w.candidates, &w.tokens]
            .into_iter()
            .map(bytes)
            .sum::<u64>()
            + w.exact_topk_ids.as_ref().map_or(0, bytes);
        let partials = w
            .partials
            .values()
            .map(|(buffer, ..)| bytes(buffer))
            .sum::<u64>()
            + w.mma_scratch.as_ref().map_or(0, bytes)
            + w.context.as_ref().map_or(0, |split| {
                bytes(&split.numerator) + bytes(&split.maxima) + bytes(&split.sums)
            });
        assert_eq!(
            budget::pooled_tensor_bytes(&g, slots, multiprocessors)?,
            ingestion + floats + ints + partials,
            "{slots} slots"
        );
    }
    Ok(())
}
