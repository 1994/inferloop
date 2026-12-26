use super::*;

fn profile(total_memory_bytes: u64) -> DeviceProfile {
    DeviceProfile {
        name: "NVIDIA GeForce RTX 5090".to_owned(),
        architecture: "sm_120".to_owned(),
        multiprocessors: 170,
        total_memory_bytes,
        memory_clock_khz: 14_001_000,
        memory_bus_width_bits: 512,
        l2_cache_bytes: 128 * 1024 * 1024,
    }
}

#[test]
fn profile_derives_bandwidth_headroom_and_identity() {
    let device = profile(32 * 1024 * MIB);
    // 14.001 GHz memory clock, double data rate, 512-bit bus: 1.792 TB/s.
    assert_eq!(
        device.memory_bandwidth_bytes_per_second(),
        1_792_128_000_000
    );
    // A 32 GiB device keeps exactly 1 GiB of driver headroom and a 2 GiB arena budget.
    assert_eq!(device.device_headroom_bytes(), 1024 * MIB);
    assert_eq!(device.arena_budget_bytes(), 2048 * MIB);
    assert_eq!(profile(2 * 1024 * MIB).arena_budget_bytes(), 128 * MIB);
    assert_eq!(profile(4 * 1024 * MIB).arena_budget_bytes(), 256 * MIB);
    assert_eq!(profile(80 * 1024 * MIB).arena_budget_bytes(), 4096 * MIB);
    // Small devices keep the floor, huge ones stay bounded.
    assert_eq!(device_headroom(4 * 1024 * MIB), MIN_DEVICE_HEADROOM);
    assert_eq!(device_headroom(1024 * 1024 * MIB), MAX_DEVICE_HEADROOM);
    assert_eq!(device.identity(), "NVIDIA GeForce RTX 5090|sm_120|32768MiB");
    // Identities of different devices never collide.
    assert_ne!(device.identity(), profile(24 * 1024 * MIB).identity());
}

#[test]
fn profile_derives_unpaged_prefix_reserve_from_vram_and_snapshot() {
    let small = profile(8 * 1024 * MIB);
    let rtx5090 = profile(32 * 1024 * MIB);
    let h200 = profile(141 * 1024 * MIB);

    // Zero snapshot or zero funding disables the reserve.
    assert_eq!(h200.unpaged_prefix_reserve_bytes(95 * 1024 * MIB, 0), 0);
    assert_eq!(h200.unpaged_prefix_reserve_bytes(0, 127 * MIB), 0);

    // Small GPU (8 GiB, 2 GiB funding) clamps to funding / 8 = 256 MiB.
    assert_eq!(
        small.unpaged_prefix_reserve_bytes(2 * 1024 * MIB, 127 * MIB),
        256 * MIB
    );
    // Mid GPU (32 GiB RTX 5090, 4.8 GiB funding, 127 MiB snapshot) clamps to funding / 8.
    assert_eq!(
        rtx5090.unpaged_prefix_reserve_bytes(4_800 * MIB, 127 * MIB),
        600 * MIB
    );
    // Large GPU (141 GiB H200, 95 GiB funding, 127 MiB snapshot) targets 16 snapshots.
    assert_eq!(
        h200.unpaged_prefix_reserve_bytes(95 * 1024 * MIB, 127 * MIB),
        16 * 127 * MIB
    );
    // Huge snapshots cap at 8 GiB on H200-class GPUs and never exceed funding / 8.
    assert_eq!(
        h200.unpaged_prefix_reserve_bytes(95 * 1024 * MIB, 1024 * MIB),
        8 * 1024 * MIB
    );
    assert_eq!(
        h200.unpaged_prefix_reserve_bytes(16 * 1024 * MIB, 1024 * MIB),
        2 * 1024 * MIB
    );
    // Optional INT8 lm_head index headroom scales with VRAM and clamps to [2 GiB, 8 GiB].
    assert_eq!(small.lm_head_index_headroom_bytes(), 2 * 1024 * MIB);
    assert_eq!(rtx5090.lm_head_index_headroom_bytes(), 4 * 1024 * MIB);
    assert_eq!(h200.lm_head_index_headroom_bytes(), 8 * 1024 * MIB);
}

mod copy_runs;
#[cfg(feature = "cuda-tile")]
mod cublaslt;
mod device_primitives;
mod device_timer;
mod host_memory;
mod measured_products;
mod packed_readback;
mod step_clock;
#[cfg(feature = "cuda-tile")]
mod tensors;
mod toolkit_paths;
#[cfg(feature = "cuda-tile")]
mod transfer;
