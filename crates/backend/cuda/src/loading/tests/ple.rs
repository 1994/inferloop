use super::super::ple::{
    PleResidency, choose_ple_residency, effective_ple_vram_budget, gather_prev,
    ple_vram_reserve_bytes,
};
use crate::constants::GIB;
use crate::device::DeviceProfile;

fn sample_profile(total_gib: u64) -> DeviceProfile {
    DeviceProfile {
        name: "synthetic-gpu".to_owned(),
        architecture: "sm_90".to_owned(),
        multiprocessors: 128,
        total_memory_bytes: total_gib * GIB as u64,
        memory_clock_khz: 10_000_000,
        memory_bus_width_bits: 512,
        l2_cache_bytes: 64 * 1024 * 1024,
    }
}

#[test]
fn choose_ple_residency_promotes_to_device_when_vram_fits() {
    let profile = sample_profile(96);
    let reserve = ple_vram_reserve_bytes(&profile, None);
    let ple_bytes = 21 * GIB as u64;
    let free_after_backbone = 64 * GIB as u64;
    assert_eq!(
        choose_ple_residency(free_after_backbone, ple_bytes, reserve, true),
        PleResidency::Device
    );
}

#[test]
fn choose_ple_residency_falls_back_to_host_mmap_when_vram_is_tight() {
    let profile = sample_profile(32);
    let reserve = ple_vram_reserve_bytes(&profile, None);
    let ple_bytes = 21 * GIB as u64;
    let free_after_backbone = 6 * GIB as u64;
    assert_eq!(
        choose_ple_residency(free_after_backbone, ple_bytes, reserve, true),
        PleResidency::HostMmap
    );
}

#[test]
fn ple_vram_reserve_scales_with_large_gpu_budget() {
    let h200 = sample_profile(141);
    let gib = GIB as u64;
    let fixed_headroom = h200.device_headroom_bytes()
        + h200.graph_headroom_bytes()
        + h200.arena_budget_bytes()
        + h200.checkpoint_budget_bytes();
    assert_eq!(
        ple_vram_reserve_bytes(&h200, None),
        fixed_headroom + (141 * gib) / 5
    );
    assert_eq!(
        ple_vram_reserve_bytes(&h200, Some(100 * gib)),
        fixed_headroom + (100 * gib) / 5
    );
    assert_eq!(
        ple_vram_reserve_bytes(&h200, Some(200 * gib)),
        fixed_headroom + (141 * gib) / 5
    );
}

#[test]
fn effective_ple_vram_budget_caps_by_caller_budget_and_scratch() {
    let gib = GIB as u64;
    assert_eq!(
        effective_ple_vram_budget(None, 70 * gib, 2 * gib, 71 * gib),
        69 * gib
    );
    assert_eq!(
        effective_ple_vram_budget(Some(100 * gib), 70 * gib, 2 * gib, 71 * gib),
        28 * gib
    );
    assert_eq!(
        effective_ple_vram_budget(Some(60 * gib), 70 * gib, 2 * gib, 71 * gib),
        0
    );
    assert_eq!(
        effective_ple_vram_budget(Some(127 * gib), 50 * gib, 2 * gib, 40 * gib),
        38 * gib
    );
}

#[test]
fn h200_bf16_qwen4_keeps_ple_on_host_mmap_while_fp8_promotes_to_device() {
    let h200 = sample_profile(141);
    let gib = GIB as u64;
    let default_limit = 127 * gib;
    let scratch = 2 * gib;

    // 70 GiB BF16 backbone + 41 GiB BF16 PLE leaves only ~16 GiB KV under default budget if
    // promoted, below the 20% KV + runtime reserve, so PLE stays host mmap.
    let bf16_effective =
        effective_ple_vram_budget(Some(default_limit), 70 * gib, scratch, 71 * gib);
    let reserve = ple_vram_reserve_bytes(&h200, Some(default_limit));
    assert_eq!(
        choose_ple_residency(bf16_effective, 41 * gib, reserve, true),
        PleResidency::HostMmap
    );

    // 35 GiB FP8 backbone + 21 GiB FP8 PLE fits comfortably alongside >= 20% KV reserve.
    let fp8_effective =
        effective_ple_vram_budget(Some(default_limit), 35 * gib, scratch, 106 * gib);
    assert_eq!(
        choose_ple_residency(fp8_effective, 21 * gib, reserve, true),
        PleResidency::Device
    );

    // Tighter --gpu-memory-utilization falls back to HostMmap instead of breaching the budget.
    let tight_limit = 78 * gib;
    let tight_effective =
        effective_ple_vram_budget(Some(tight_limit), 35 * gib, scratch, 106 * gib);
    let tight_reserve = ple_vram_reserve_bytes(&h200, Some(tight_limit));
    assert_eq!(
        choose_ple_residency(tight_effective, 21 * gib, tight_reserve, true),
        PleResidency::HostMmap
    );
}

#[test]
fn choose_ple_residency_respects_boundary_format_and_overflow() {
    assert_eq!(
        choose_ple_residency(100, 40, 60, true),
        PleResidency::Device
    );
    assert_eq!(
        choose_ple_residency(99, 40, 60, true),
        PleResidency::HostMmap
    );
    assert_eq!(
        choose_ple_residency(100, 40, 60, false),
        PleResidency::HostMmap
    );
    assert_eq!(
        choose_ple_residency(100, 0, 60, true),
        PleResidency::HostMmap
    );
    assert_eq!(
        choose_ple_residency(u64::MAX, u64::MAX, 1, true),
        PleResidency::HostMmap
    );
}

#[test]
fn gather_prev_collects_oldest_first_across_history_prior_and_chunk() {
    let mut out = [0u32; 4];
    let len = gather_prev(&[10, 11], &[12], &[13, 14], 1, 3, &mut out);
    assert_eq!(len, 3);
    assert_eq!(&out[..len], &[11, 12, 13]);

    let short = gather_prev(&[], &[], &[99], 0, 2, &mut out);
    assert_eq!(short, 0);
}

mod gpu {
    use super::super::super::ple::{PLE_INACTIVE_ROW, PleBudget, PleResidency, PleUploader};
    use crate::device::CudaDevice;
    use crate::kernel_source::runtime::Allocation;
    use crate::resident::capture::ple::ple_staging_rows;
    use infer_cuda_kernels::contract::{PleGatherFormat, PleGatherPlan};
    use infer_format::{GgufType, dequantize};
    use infer_ir::PleNgram;
    use infer_models::PleHostTable;

    const HEAD_DIM: usize = 64;
    const TABLE_ROWS: usize = 8;
    /// A prompt chunk wider than every pooled verification batch.
    const WIDE_CHUNK: usize = 2048;
    const SCALE: f32 = 0.005_127;

    fn decode_fp8_ref(byte: u8) -> f32 {
        let sign = u32::from(byte >> 7);
        let exp = (byte >> 3) & 0x0f;
        let mant = byte & 0x07;
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign << 31);
            }
            let v = f32::from(mant) * (1.0 / 512.0);
            return if sign != 0 { -v } else { v };
        }
        if exp == 15 && mant == 7 {
            return f32::NAN;
        }
        f32::from_bits((sign << 31) | ((u32::from(exp) + 120) << 23) | (u32::from(mant) << 20))
    }

    fn run_gather(
        device: &CudaDevice,
        format: PleGatherFormat,
        raw_table: Vec<u8>,
        mut indices: Vec<u32>,
        max_count: usize,
        scale: f32,
    ) -> Vec<f32> {
        if indices.len() < max_count + 1 {
            indices.resize(max_count + 1, PLE_INACTIVE_ROW);
        }
        let dev_table: Allocation<u8> = device.runtime().upload(raw_table).unwrap();
        let dev_indices: Allocation<u32> = device.runtime().upload(indices).unwrap();
        let dev_out: Allocation<f32> = device.runtime().zeros(max_count * HEAD_DIM).unwrap();
        let kernels = device.kernels();
        let plan = PleGatherPlan {
            format,
            max_count,
            head_dim: HEAD_DIM,
            total_rows: TABLE_ROWS,
            scale,
        };
        let graph = device
            .runtime()
            .capture(|recording| {
                kernels.ple.ple_gather(
                    recording,
                    dev_out.buffer(),
                    dev_indices.buffer(),
                    dev_table.buffer(),
                    plan,
                )
            })
            .unwrap();
        device.runtime().submit(&graph).unwrap();
        device.runtime().read(&dev_out).unwrap()
    }

    fn gather_expected(rows: &[f32], indices: &[u32], max_count: usize, scale: f32) -> Vec<f32> {
        let mut expected = vec![0.0f32; max_count * HEAD_DIM];
        for (slot, &row) in indices[1..].iter().enumerate() {
            if row == PLE_INACTIVE_ROW {
                continue;
            }
            for d in 0..HEAD_DIM {
                expected[slot * HEAD_DIM + d] = rows[row as usize * HEAD_DIM + d] * scale;
            }
        }
        expected
    }

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "mismatch at {i}: actual={a} expected={e}"
            );
        }
    }

    fn verify_fp8_gather(device: &CudaDevice, indices: &[u32]) {
        let raw: Vec<u8> = (0..(TABLE_ROWS * HEAD_DIM))
            .map(|idx| {
                let code = u8::try_from((idx * 37 + 11) % 126).unwrap();
                code | if idx.is_multiple_of(3) { 0x80 } else { 0 }
            })
            .collect();
        let decoded: Vec<f32> = raw.iter().map(|&b| decode_fp8_ref(b)).collect();
        let actual = run_gather(
            device,
            PleGatherFormat::F8E4m3,
            raw,
            indices.to_vec(),
            6,
            SCALE,
        );
        assert_close(&actual, &gather_expected(&decoded, indices, 6, SCALE), 1e-6);
    }

    fn verify_bf16_gather(device: &CudaDevice, indices: &[u32]) {
        let mut raw = Vec::with_capacity(TABLE_ROWS * HEAD_DIM * 2);
        let mut decoded = Vec::with_capacity(TABLE_ROWS * HEAD_DIM);
        for idx in 0..(TABLE_ROWS * HEAD_DIM) {
            let v = (f32::from(u16::try_from(idx).unwrap()) - 200.0) * 0.031_25;
            let bits = u16::try_from(v.to_bits() >> 16).unwrap();
            raw.extend_from_slice(&bits.to_le_bytes());
            decoded.push(f32::from_bits(u32::from(bits) << 16));
        }
        let actual = run_gather(
            device,
            PleGatherFormat::Bf16,
            raw,
            indices.to_vec(),
            4,
            SCALE,
        );
        assert_close(&actual, &gather_expected(&decoded, indices, 4, SCALE), 1e-6);
    }

    fn verify_f16_gather(device: &CudaDevice, indices: &[u32]) {
        let mut raw = Vec::with_capacity(TABLE_ROWS * HEAD_DIM * 2);
        for idx in 0..(TABLE_ROWS * HEAD_DIM) {
            let delta = u16::try_from((idx * 17) % 1024).unwrap();
            raw.extend_from_slice(&0x3800u16.wrapping_add(delta).to_le_bytes());
        }
        let mut decoded = vec![0.0f32; TABLE_ROWS * HEAD_DIM];
        dequantize(GgufType::F16, &raw, &mut decoded).unwrap();
        let actual = run_gather(
            device,
            PleGatherFormat::F16,
            raw,
            indices.to_vec(),
            4,
            SCALE,
        );
        assert_close(&actual, &gather_expected(&decoded, indices, 4, SCALE), 1e-6);
    }

    fn verify_f32_gather(device: &CudaDevice, indices: &[u32]) {
        let mut raw = Vec::with_capacity(TABLE_ROWS * HEAD_DIM * 4);
        let mut decoded = Vec::with_capacity(TABLE_ROWS * HEAD_DIM);
        for idx in 0..(TABLE_ROWS * HEAD_DIM) {
            let v = f32::from(u16::try_from(idx).unwrap()).mul_add(0.125, -30.0);
            decoded.push(v);
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let actual = run_gather(
            device,
            PleGatherFormat::F32,
            raw,
            indices.to_vec(),
            4,
            SCALE,
        );
        assert_close(&actual, &gather_expected(&decoded, indices, 4, SCALE), 1e-6);
    }

    fn verify_q8_0_gather(device: &CudaDevice, indices: &[u32]) {
        let mut raw = Vec::with_capacity(TABLE_ROWS * 2 * 34);
        for row in 0..TABLE_ROWS {
            for blk in 0..2 {
                let d_bits = 0x3400u16 + u16::try_from(row * 2 + blk).unwrap() * 32;
                raw.extend_from_slice(&d_bits.to_le_bytes());
                for lane in 0..32 {
                    raw.push(u8::try_from((row * 13 + blk * 7 + lane * 5) & 0xff).unwrap());
                }
            }
        }
        let mut decoded = vec![0.0f32; TABLE_ROWS * HEAD_DIM];
        dequantize(GgufType::Q8_0, &raw, &mut decoded).unwrap();
        let actual = run_gather(
            device,
            PleGatherFormat::Q8_0,
            raw,
            indices.to_vec(),
            4,
            SCALE,
        );
        assert_close(&actual, &gather_expected(&decoded, indices, 4, SCALE), 1e-6);
    }

    fn verify_iq4_nl_gather(device: &CudaDevice, indices: &[u32]) {
        let mut raw = Vec::with_capacity(TABLE_ROWS * 2 * 18);
        for row in 0..TABLE_ROWS {
            for blk in 0..2 {
                let d_bits = 0x3200u16 + u16::try_from(row * 2 + blk).unwrap() * 24;
                raw.extend_from_slice(&d_bits.to_le_bytes());
                for byte in 0..16 {
                    raw.push(u8::try_from((row * 19 + blk * 11 + byte * 29) & 0xff).unwrap());
                }
            }
        }
        let mut decoded = vec![0.0f32; TABLE_ROWS * HEAD_DIM];
        dequantize(GgufType::Iq4Nl, &raw, &mut decoded).unwrap();
        let actual = run_gather(
            device,
            PleGatherFormat::Iq4Nl,
            raw,
            indices.to_vec(),
            4,
            SCALE,
        );
        assert_close(&actual, &gather_expected(&decoded, indices, 4, SCALE), 1e-6);
    }

    #[test]
    #[ignore = "cuda-device: requires a CUDA device"]
    fn device_ple_gather_matches_reference_across_all_formats() {
        let device = CudaDevice::new(0).unwrap();
        let indices = [4, 0, PLE_INACTIVE_ROW, 5, 7];
        verify_fp8_gather(&device, &indices);
        verify_bf16_gather(&device, &indices);
        verify_f16_gather(&device, &indices);
        verify_f32_gather(&device, &indices);
        verify_q8_0_gather(&device, &indices);
        verify_iq4_nl_gather(&device, &indices);
    }

    fn small_ple() -> PleNgram {
        PleNgram {
            layer: 1,
            ngram_size: 2,
            heads_per_ngram: 2,
            head_dim: 32,
            conv_kernel: 4,
            eos_token_id: 0,
            image_token_id: 1,
            layer_multipliers: vec![131, 257],
            head_offsets: vec![0, 16],
            head_vocab_sizes: vec![16, 16],
        }
    }

    fn small_table(ple: &PleNgram) -> PleHostTable {
        let total_rows = ple.min_table_rows();
        let data: Vec<f32> = (0..(total_rows * ple.head_dim))
            .map(|i| f32::from(u16::try_from(i).unwrap()).mul_add(0.25, -10.0))
            .collect();
        PleHostTable::from_f32(total_rows, ple.head_dim, data).unwrap()
    }

    /// Both places a table with a device gather kernel can live.
    const RESIDENCIES: [PleResidency; 2] = [PleResidency::Device, PleResidency::HostMmap];

    /// An uploader of `residency` over staging sized for prompt chunks of `prefill_width` rows.
    fn uploader(
        device: &CudaDevice,
        residency: PleResidency,
        ple: &PleNgram,
        table: &PleHostTable,
        prefill_width: usize,
    ) -> (PleUploader, Allocation<f32>) {
        let profile = device.profile().unwrap().clone();
        let staging: Allocation<f32> = device
            .runtime()
            .zeros(ple_staging_rows(prefill_width) * ple.width())
            .unwrap();
        // A spent budget keeps the table on the host.
        let memory_budget = (residency == PleResidency::HostMmap).then_some(0);
        let uploader = PleUploader::new(
            device,
            &profile,
            ple.clone(),
            table.clone(),
            &staging,
            PleBudget {
                memory_budget,
                ..PleBudget::default()
            },
        )
        .unwrap();
        assert_eq!(uploader.residency(), residency);
        (uploader, staging)
    }

    #[test]
    #[ignore = "cuda-device: requires a CUDA device"]
    fn ple_uploader_stages_every_row_of_a_wide_prompt_chunk() {
        let device = CudaDevice::new(0).unwrap();
        let ple = small_ple();
        let table = small_table(&ple);
        let width = ple.width();
        for residency in RESIDENCIES {
            let (mut uploader, staging) = uploader(&device, residency, &ple, &table, WIDE_CHUNK);
            // Unread chunks queue behind each other; each must keep its own rows and indices.
            for round in 0..3 {
                let chunk: Vec<u32> = (0..WIDE_CHUNK)
                    .map(|i| u32::try_from(2 + (i + round) % 13).unwrap())
                    .collect();
                uploader
                    .upload_chunk(&device, &staging, &[], &[], &chunk)
                    .unwrap();
                if round == 1 {
                    continue;
                }
                let got = device.runtime().read(&staging).unwrap();
                let mut expected = vec![0.0f32; WIDE_CHUNK * width];
                for (row, out) in expected.chunks_exact_mut(width).enumerate() {
                    let previous: &[u32] = if row == 0 { &[] } else { &chunk[row - 1..row] };
                    table.lookup_token(&ple, chunk[row], previous, out).unwrap();
                }
                assert_close(&got[..WIDE_CHUNK * width], &expected, 1e-6);
            }
        }
    }

    #[test]
    #[ignore = "cuda-device: requires a CUDA device"]
    fn pooled_and_verify_rows_match_host_lookup_for_either_residency() {
        let device = CudaDevice::new(0).unwrap();
        for residency in RESIDENCIES {
            check_pooled_and_verify_rows(&device, residency);
        }
    }

    fn check_pooled_and_verify_rows(device: &CudaDevice, residency: PleResidency) {
        let ple = small_ple();
        let table = small_table(&ple);
        let (mut uploader, staging) = uploader(device, residency, &ple, &table, 1);

        let entries: &[(usize, &[u32], u32)] = &[(0, &[3, 4], 5), (2, &[7], 8)];
        uploader.upload_slots(device, &staging, 3, entries).unwrap();
        let got = device.runtime().read(&staging).unwrap();
        let width = ple.width();
        let mut expected = vec![0.0f32; 3 * width];
        table
            .lookup_token(&ple, 5, &[4], &mut expected[0..width])
            .unwrap();
        table
            .lookup_token(&ple, 8, &[7], &mut expected[2 * width..3 * width])
            .unwrap();
        assert_close(&got[..3 * width], &expected, 1e-6);

        let verify_entries: &[(usize, &[u32], &[u32])] =
            &[(0, &[1, 2], &[3, 4, 5]), (1, &[9], &[10, 11])];
        uploader
            .upload_verify_lanes(device, &staging, 3, verify_entries)
            .unwrap();
        let got_verify = device.runtime().read(&staging).unwrap();
        let mut exp_verify = vec![0.0f32; 6 * width];
        table
            .lookup_token(&ple, 3, &[2], &mut exp_verify[0..width])
            .unwrap();
        table
            .lookup_token(&ple, 4, &[3], &mut exp_verify[width..2 * width])
            .unwrap();
        table
            .lookup_token(&ple, 5, &[4], &mut exp_verify[2 * width..3 * width])
            .unwrap();
        table
            .lookup_token(&ple, 10, &[9], &mut exp_verify[3 * width..4 * width])
            .unwrap();
        table
            .lookup_token(&ple, 11, &[10], &mut exp_verify[4 * width..5 * width])
            .unwrap();
        assert_close(&got_verify[..6 * width], &exp_verify, 1e-6);
    }
}
