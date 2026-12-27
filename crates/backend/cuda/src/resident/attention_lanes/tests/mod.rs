//! Lane attention scratch covers every launch a pool records, whatever its width and layout.
use super::{geometries, launch_split, partial_rows, required_bytes};
use crate::device::DeviceProfile;
use infer_core::{Error, OpId, Result};
use infer_ir::{DataflowGraph, TensorNode, TensorOp};

/// Every launch of up to `slots` sequences of `table_group` lanes, stacked or per lane, fits the
/// pool's scratch.
#[test]
fn every_launch_fits_the_pool_scratch() -> Result<()> {
    // 27B DFlash2 (24/4, d256, 8 lanes), its plain decode, 2B MTP (8/2, d256, 3 lanes) and a d128
    // draft-like head.
    let shapes = [
        (24, 4, 256, 8),
        (24, 4, 256, 1),
        (8, 2, 256, 3),
        (32, 8, 128, 4),
    ];
    for multiprocessors in [132, 170] {
        for (heads, kv_heads, dim, table_group) in shapes {
            for slots in 1..=16 {
                let pool = partial_rows(
                    (heads, kv_heads, dim),
                    (slots, table_group),
                    multiprocessors,
                )
                .ok_or_else(|| Error::invariant("missing pool rows"))?;
                for active in 1..=slots {
                    let lanes = active * table_group;
                    for stacked in [false, true] {
                        let (_, rows) = launch_split(
                            (heads, kv_heads),
                            (lanes, table_group, stacked),
                            multiprocessors,
                        )
                        .ok_or_else(|| Error::invariant("missing launch split"))?;
                        assert!(
                            rows <= pool * kv_heads,
                            "{heads}/{kv_heads} d{dim} {active} of {slots} slots, stacked \
                             {stacked}: {rows} rows over {}",
                            pool * kv_heads
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

/// Catalog-driven lane attention quote equals the exact F32 buffer bytes `Workspace::new` allocates.
#[test]
fn lane_required_bytes_matches_allocated_partials_across_geometries() -> Result<()> {
    let mut graph = DataflowGraph::default();
    for (id, (q_heads, kv_heads, head_dim)) in
        [(1, (24, 4, 256)), (2, (8, 2, 128)), (3, (24, 4, 256))]
    {
        graph.nodes.push(TensorNode {
            id: OpId::new(id)?,
            layer: Some(usize::try_from(id).map_err(|_| Error::invariant("layer"))?),
            op: TensorOp::Attention {
                query_heads: q_heads,
                kv_heads,
                head_dim,
                window: None,
                bias: None,
                sinks: false,
                bidirectional: false,
                scale: None,
                sparse: None,
            },
            inputs: Vec::new(),
            outputs: Vec::new(),
            states: Vec::new(),
        });
    }
    let profile = DeviceProfile {
        name: "fixture".into(),
        architecture: "sm_120".into(),
        multiprocessors: 170,
        total_memory_bytes: 0,
        memory_clock_khz: 0,
        memory_bus_width_bits: 0,
        l2_cache_bytes: 0,
    };
    for width in [(4, 1), (4, 3), (8, 8)] {
        let expected: u64 = geometries(&graph, width, 170)
            .into_iter()
            .map(|((_, kv_heads, dim), (per_lane, stacked))| {
                let rows = (per_lane.max(stacked) * kv_heads) as u64;
                let numerator = rows * dim as u64 * size_of::<f32>() as u64;
                let maxima_and_sums = rows * 2 * size_of::<f32>() as u64;
                numerator + maxima_and_sums
            })
            .sum();
        assert_eq!(required_bytes(&graph, width, &profile)?, expected);
    }
    Ok(())
}
