//! Standalone Hopper `sm_90a` FA3 and CUTLASS FMHA verification & AB-BA benchmark.
//!
//! Verifies every `sm_90a` paged attention kernel against an independent F64 scalar reference
//! (shuffled page tables, GQA, causal masking with and without a sliding window, GPU-resident
//! `used`, launches sized for more rows than are in use, and base-e `logsumexp`), then runs paired
//! CUDA-Graph AB-BA timings against `FlashInfer` FA2 across `history = [0, 8192, 32768]`, and of the
//! wide-tile FA3 kernel, over the paged cache and over a gathered one, against the default one at
//! full prompt width up to 61440 cached tokens.

#[cfg(cuda_backend)]
mod bench {
    use infer_core::{Error, Result};
    use infer_cuda_kernels::aot::runtime::{
        Allocation, Argument, Attribute, Device, Function, LaunchSpec, Module, Samples, Timing,
        bf16, cutlass_fmha_sm90a_image, encode_tensor_map, f8e4m3fn, flash_attention_3_sm90a_image,
        flashinfer_fa3_sm90a_image, flashinfer_prefill_image,
    };
    use infer_cuda_kernels::contract::Owner;
    use infer_cuda_kernels::contract::catalog::{
        ATTENTION_PREFILL_CUTLASS_FMHA_SM90A, ATTENTION_PREFILL_FA3_BF16,
    };
    use infer_cuda_kernels::contract::fa3::{Fa3Kernel, Fa3Operands, Fa3Precision};
    use infer_cuda_kernels::contract::fa3_wide::{
        CacheRows, FA3_WIDE_HEAD_DIM, Fa3WideKernel, GatherOperands,
    };
    use infer_ir::kernel_catalog::CellTarget;
    use std::f64::consts::LN_2;
    use std::sync::Arc;
    use std::time::Duration;

    const CUTLASS_THREADS: u32 = 256;
    const CUTLASS_CTA_Q: u32 = 128;
    const FA2_THREADS: (u32, u32, u32) = (32, 4, 1);
    const FA2_CTA_Q: u32 = 64;
    const FA2_FP8_TILE_Q: u32 = 16;

    const CUTLASS_SMEM_64_64: u32 = 49_152;
    const CUTLASS_SMEM_128_128: u32 = 98_304;
    const CUTLASS_SMEM_192_128: u32 = 131_072;
    const FA2_BF16_SMEM_D64: u32 = 16_384;
    const FA2_BF16_SMEM_D128: u32 = 32_768;
    const FA2_BF16_SMEM_D256: u32 = 65_536;
    const FA2_FP8_SMEM_D128: u32 = 19_712;
    const FA2_FP8_SMEM_D256: u32 = 38_400;

    const BF16_ERR_LIMIT: f64 = 0.01;
    const BF16_LSE_LIMIT: f64 = 0.025;
    const FP8_ERR_LIMIT: f64 = 0.08;
    const FP8_LSE_LIMIT: f64 = 0.15;
    const MIN_SPEEDUP: f32 = 1.02;

    const BENCH_CAPACITY: usize = 32_768 + 1024;
    const BENCH_HEADS: usize = 16;
    const BENCH_KV_HEADS: usize = 2;
    const BENCH_LANES: usize = 1024;
    /// The wide-tile comparison runs one full prompt chunk of 24 query and 4 KV heads.
    const WIDE_LANES: usize = 4096;
    const WIDE_HEADS: usize = 24;
    const WIDE_KV_HEADS: usize = 4;
    const WIDE_PARITY_CAPACITY: usize = 1024;
    const WIDE_HISTORIES: [usize; 5] = [0, 4096, 12_288, 28_672, 61_440];
    const BENCH_HISTORIES: [usize; 3] = [0, 8192, 32_768];

    /// `q_len` rows are in use of the `lanes` a launch is sized for.
    #[derive(Clone, Copy)]
    struct CaseGeom {
        q_len: usize,
        lanes: usize,
        kv_len: usize,
        capacity: usize,
        page_size: usize,
        heads: usize,
        kv_heads: usize,
        qk_dim: usize,
        vo_dim: usize,
        window_left: i32,
    }

    struct LaunchShape {
        grid_x: u32,
        threads: (u32, u32, u32),
        smem: u32,
        args: Vec<Argument>,
    }

    /// An `sm_90a` kernel under check.
    #[derive(Clone)]
    enum Candidate {
        Fa3(Fa3Kernel, Arc<Function>),
        Wide(Fa3WideKernel, Arc<Function>),
        /// The wide tile after the launch that gathers the cache into the staging held here.
        Gathered(Fa3WideKernel, Arc<Function>, Gather),
        Cutlass(Arc<Function>, u32),
    }

    /// The gathering kernel and the contiguous keys and values it fills.
    #[derive(Clone)]
    struct Gather {
        function: Arc<Function>,
        keys: Arc<Allocation<bf16>>,
        values: Arc<Allocation<bf16>>,
    }

    impl Candidate {
        fn fa3(
            module: &Module,
            precision: Fa3Precision,
            dim: usize,
            windowed: bool,
        ) -> Result<Self> {
            let kernel = Fa3Kernel::new(precision, dim, windowed)
                .ok_or_else(|| Error::unsupported(format!("no FA3 {precision:?} d{dim}")))?;
            let function = load_fn(module, &kernel.symbol(), kernel.shared_memory())?;
            Ok(Self::Fa3(kernel, function))
        }

        fn wide(module: &Module, windowed: bool) -> Result<Self> {
            let kernel = Fa3WideKernel::new(windowed, CacheRows::Paged);
            let function = load_fn(module, kernel.symbol(), kernel.shared_memory())?;
            Ok(Self::Wide(kernel, function))
        }

        /// `capacity` is the cache's, in rows of each KV head.
        fn gathered(
            device: &Device,
            module: &Module,
            windowed: bool,
            capacity: usize,
        ) -> Result<Self> {
            let kernel = Fa3WideKernel::new(windowed, CacheRows::Gathered);
            let function = load_fn(module, kernel.symbol(), kernel.shared_memory())?;
            let elements = capacity * WIDE_KV_HEADS * FA3_WIDE_HEAD_DIM;
            // A masked row must not matter whatever an earlier launch left in it.
            let stale = || device.upload(vec![bf16::NAN; elements]).map(Arc::new);
            let gather = Gather {
                function: module.function(GatherOperands::SYMBOL).map(Arc::new)?,
                keys: stale()?,
                values: stale()?,
            };
            Ok(Self::Gathered(kernel, function, gather))
        }

        /// Base-e log-sum-exp of the rows in use, `[row][head]`: `FlashInfer`'s FA3 writes base 2,
        /// and the wide tile stores one head after another.
        fn natural_lse(&self, lse: &[f32], geom: CaseGeom) -> Vec<f64> {
            let base = match self {
                Self::Fa3(..) => LN_2,
                Self::Wide(..) | Self::Gathered(..) | Self::Cutlass(..) => 1.0,
            };
            (0..geom.q_len * geom.heads)
                .map(|index| {
                    let (row, head) = (index / geom.heads, index % geom.heads);
                    let stored = match self {
                        Self::Wide(..) | Self::Gathered(..) => head * geom.lanes + row,
                        Self::Fa3(..) | Self::Cutlass(..) => index,
                    };
                    f64::from(lse[stored]) * base
                })
                .collect()
        }

        fn launch(
            &self,
            device: &Device,
            ptrs: Ptrs,
            geom: CaseGeom,
            sm_scale: f32,
        ) -> Result<Vec<LaunchSpec>> {
            let lanes = u32_of(geom.lanes)?;
            let (heads, kv_heads) = (u32_of(geom.heads)?, u32_of(geom.kv_heads)?);
            let operands = Fa3Operands {
                query: ptrs.q,
                keys: ptrs.k,
                values: ptrs.v,
                pages: ptrs.table,
                output: ptrs.o,
                lse: ptrs.lse,
                used: ptrs.used,
                lanes,
                heads,
                kv_heads,
                capacity: u32_of(geom.capacity)?,
                window_left: geom.window_left,
                sm_scale,
            };
            let multiprocessors = device.attribute(Attribute::Multiprocessors)?;
            let mut specs = Vec::new();
            let spec = match self {
                Self::Wide(kernel, function) => {
                    let grid = kernel.grid(multiprocessors, &operands);
                    LaunchSpec::grid_1d(Arc::clone(function), grid, kernel.threads(), vec![])
                        .with_shared_mem(kernel.shared_memory())
                        .with_struct_argument(kernel.parameters(&operands, None))
                }
                Self::Gathered(kernel, function, gather) => {
                    let gathered = Fa3Operands {
                        keys: gather.keys.buffer().address(),
                        values: gather.values.buffer().address(),
                        pages: 0,
                        ..operands
                    };
                    specs.push(
                        gather
                            .launch(&operands, multiprocessors)
                            .pinned_to_stream(device.stream_id()),
                    );
                    let [keys, values] = kernel
                        .cache_maps(&gathered)
                        .ok_or_else(|| Error::invariant("gathered kernel without copies"))?;
                    let copies = [encode_tensor_map(&keys)?, encode_tensor_map(&values)?];
                    let grid = kernel.grid(multiprocessors, &gathered);
                    LaunchSpec::grid_1d(Arc::clone(function), grid, kernel.threads(), vec![])
                        .with_shared_mem(kernel.shared_memory())
                        .with_struct_argument(kernel.parameters(&gathered, Some(&copies)))
                }
                Self::Fa3(kernel, function) => {
                    let descriptor = encode_tensor_map(&kernel.query_map(&operands))?;
                    let grid = kernel.grid(multiprocessors, lanes, heads);
                    let launch =
                        LaunchSpec::grid_1d(Arc::clone(function), grid, kernel.threads(), vec![])
                            .with_shared_mem(kernel.shared_memory());
                    kernel
                        .parameters(&operands, &descriptor)
                        .into_iter()
                        .fold(launch, LaunchSpec::with_struct_argument)
                }
                Self::Cutlass(function, smem) => LaunchSpec::new(
                    Arc::clone(function),
                    (
                        (lanes * (heads / kv_heads)).div_ceil(CUTLASS_CTA_Q),
                        1,
                        kv_heads,
                    ),
                    (CUTLASS_THREADS, 1, 1),
                    hopper_args(ptrs, geom, sm_scale)?,
                )
                .with_shared_mem(*smem),
            };
            specs.push(spec.pinned_to_stream(device.stream_id()));
            Ok(specs)
        }
    }

    impl Gather {
        /// Gather the paged cache of `operands`.
        fn launch(&self, operands: &Fa3Operands, multiprocessors: u32) -> LaunchSpec {
            let shape = GatherOperands {
                source_capacity: operands.capacity,
                capacity: operands.capacity,
                kv_heads: operands.kv_heads,
            };
            LaunchSpec::grid_1d(
                Arc::clone(&self.function),
                shape.grid(multiprocessors),
                GatherOperands::THREADS,
                vec![
                    Argument::Address(operands.keys),
                    Argument::Address(operands.values),
                    Argument::Address(operands.pages),
                    Argument::Address(operands.used),
                    Argument::Address(self.keys.buffer().address()),
                    Argument::Address(self.values.buffer().address()),
                    Argument::U32(shape.source_capacity),
                    Argument::U32(shape.capacity),
                    Argument::U32(shape.kv_heads),
                    Argument::I32(operands.window_left),
                ],
            )
        }
    }

    struct Lcg(u64);
    impl Lcg {
        const fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0
        }

        fn next_f32(&mut self, scale: f32) -> f32 {
            // Keep 23 random bits so conversion to f32 is exact.
            let bits = u32::try_from(self.next_u64() >> 41).unwrap_or(0);
            #[expect(
                clippy::cast_precision_loss,
                reason = "23-bit mantissa fits exactly in IEEE-754 f32"
            )]
            let unit = (bits as f32) / 8_388_608.0_f32;
            unit.mul_add(2.0_f32, -1.0_f32) * scale
        }
    }

    fn u32_of(value: usize) -> Result<u32> {
        u32::try_from(value).map_err(|_| Error::invalid("dimension exceeds u32"))
    }

    fn i32_of(value: usize) -> Result<i32> {
        i32::try_from(value).map_err(|_| Error::invalid("dimension exceeds i32"))
    }

    fn isize_of(value: usize) -> Result<isize> {
        isize::try_from(value).map_err(|_| Error::invalid("dimension exceeds isize"))
    }

    fn usize_of(value: isize) -> Result<usize> {
        usize::try_from(value).map_err(|_| Error::invalid("index is negative"))
    }

    fn usize_from_i32(value: i32) -> Result<usize> {
        usize::try_from(value).map_err(|_| Error::invalid("page index is negative"))
    }

    fn sm_scale_for(dim: usize) -> Result<f32> {
        let dim_u16 = u16::try_from(dim).map_err(|_| Error::invalid("head dim exceeds u16"))?;
        Ok(1.0_f32 / f32::from(dim_u16).sqrt())
    }

    fn decode_e4m3(code: u8) -> f32 {
        let sign = if (code & 0x80) != 0 {
            -1.0_f32
        } else {
            1.0_f32
        };
        let exp = (code >> 3) & 0x0f;
        let mant = code & 0x07;
        if exp == 0 && mant == 0 {
            return 0.0;
        }
        let mag = if exp == 0 {
            f32::from(mant) * (1.0 / 512.0)
        } else {
            f32::from(mant).mul_add(0.125, 1.0) * 2.0_f32.powi(i32::from(exp) - 7)
        };
        sign * mag
    }

    fn encode_e4m3(value: f32) -> u8 {
        if !value.is_finite() || value == 0.0 {
            return if value.is_sign_negative() { 0x80 } else { 0x00 };
        }
        let sign = u8::from(value.is_sign_negative()) << 7;
        let abs = value.abs().min(448.0);
        if abs < 1.0 / 512.0 {
            return sign;
        }
        let mut best_code = 0u8;
        let mut best_diff = f32::INFINITY;
        for code in 0u8..0x7f {
            let diff = (abs - decode_e4m3(code)).abs();
            if diff < best_diff {
                best_diff = diff;
                best_code = code;
            }
        }
        sign | best_code
    }

    fn shuffled_page_table(capacity: usize, page_size: usize) -> Result<Vec<i32>> {
        let pages = capacity / page_size;
        let mut table = Vec::with_capacity(pages);
        for page in 0..pages {
            table.push(i32_of(page)?);
        }
        let mut rng = Lcg(0x9e37_79b9_7f4a_7c15);
        for idx in (1..pages).rev() {
            let swap_idx =
                usize::try_from(rng.next_u64() % u64::try_from(idx + 1).unwrap_or(1)).unwrap_or(0);
            table.swap(idx, swap_idx);
        }
        Ok(table)
    }

    fn ref_row_f64(
        query_row: &[f64],
        key: &[f64],
        value: &[f64],
        table: &[i32],
        geom: CaseGeom,
        (qp, kvh, sm_scale): (usize, usize, f64),
    ) -> Result<(Vec<f64>, f64)> {
        let shift = isize_of(geom.kv_len)? - isize_of(geom.q_len)?;
        let causal = (shift + isize_of(qp)?).min(isize_of(geom.kv_len)? - 1);
        let min_k = if geom.window_left >= 0 {
            (causal - isize_of(usize_from_i32(geom.window_left)?)?).max(0)
        } else {
            0
        };
        let mut scores = Vec::new();
        let mut rows = Vec::new();
        let mut max_score = f64::NEG_INFINITY;
        for kp in min_k..=causal {
            let kp_u = usize_of(kp)?;
            let page = usize_from_i32(table[kp_u / geom.page_size])?;
            let phys = page * geom.page_size + (kp_u % geom.page_size);
            let k_off = (kvh * geom.capacity + phys) * geom.qk_dim;
            let mut dot = 0.0_f64;
            for dim in 0..geom.qk_dim {
                dot = query_row[dim].mul_add(key[k_off + dim], dot);
            }
            let score = dot * sm_scale;
            max_score = max_score.max(score);
            scores.push(score);
            rows.push(phys);
        }
        let mut out_row = vec![0.0_f64; geom.vo_dim];
        if scores.is_empty() {
            return Ok((out_row, f64::NEG_INFINITY));
        }
        let mut sum_exp = 0.0_f64;
        for (&score, &phys) in scores.iter().zip(&rows) {
            let weight = (score - max_score).exp();
            sum_exp += weight;
            let v_off = (kvh * geom.capacity + phys) * geom.vo_dim;
            for dim in 0..geom.vo_dim {
                out_row[dim] = weight.mul_add(value[v_off + dim], out_row[dim]);
            }
        }
        let inv = 1.0 / sum_exp;
        for slot in &mut out_row {
            *slot *= inv;
        }
        Ok((out_row, max_score + sum_exp.ln()))
    }

    fn ref_attention_f64(
        query: &[f64],
        key: &[f64],
        value: &[f64],
        table: &[i32],
        geom: CaseGeom,
        sm_scale: f64,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let group = geom.heads / geom.kv_heads;
        let mut out = vec![0.0_f64; geom.q_len * geom.heads * geom.vo_dim];
        let mut lse = vec![f64::NEG_INFINITY; geom.q_len * geom.heads];
        for qp in 0..geom.q_len {
            for qh in 0..geom.heads {
                let q_off = (qp * geom.heads + qh) * geom.qk_dim;
                let (row_out, row_lse) = ref_row_f64(
                    &query[q_off..q_off + geom.qk_dim],
                    key,
                    value,
                    table,
                    geom,
                    (qp, qh / group, sm_scale),
                )?;
                let o_off = (qp * geom.heads + qh) * geom.vo_dim;
                out[o_off..o_off + geom.vo_dim].copy_from_slice(&row_out);
                lse[qp * geom.heads + qh] = row_lse;
            }
        }
        Ok((out, lse))
    }

    fn run_single(device: &Device, specs: Vec<LaunchSpec>, owners: Vec<Owner>) -> Result<()> {
        let graph =
            device.capture(|recording| LaunchSpec::record_sequence(specs, recording, owners))?;
        device.submit(&graph)?;
        device.synchronize()
    }

    fn max_err(actual: &[f64], expected: &[f64]) -> f64 {
        actual
            .iter()
            .zip(expected)
            .map(|(lhs, rhs)| (lhs - rhs).abs())
            .fold(0.0_f64, f64::max)
    }

    fn load_fn(module: &Module, sym: &str, smem: u32) -> Result<Arc<Function>> {
        module.function_with_shared_memory(sym, smem).map(Arc::new)
    }

    #[derive(Clone, Copy)]
    struct Ptrs {
        q: u64,
        k: u64,
        v: u64,
        table: u64,
        o: u64,
        lse: u64,
        used: u64,
    }

    fn hopper_args(ptrs: Ptrs, geom: CaseGeom, sm_scale: f32) -> Result<Vec<Argument>> {
        Ok(vec![
            Argument::Address(ptrs.q),
            Argument::Address(ptrs.k),
            Argument::Address(ptrs.v),
            Argument::Address(ptrs.table),
            Argument::Address(ptrs.o),
            Argument::Address(ptrs.lse),
            Argument::Address(ptrs.used),
            Argument::U32(u32_of(geom.capacity)?),
            Argument::I32(i32_of(geom.heads)?),
            Argument::I32(i32_of(geom.kv_heads)?),
            Argument::I32(geom.window_left),
            Argument::F32(sm_scale),
        ])
    }

    fn collect_owners(items: [Option<&Owner>; 7]) -> Vec<Owner> {
        items.into_iter().flatten().cloned().collect()
    }

    /// Rows past `q_len` are left out: the serving path zeroes them after the kernel.
    fn verify_parity_result(
        name: &str,
        o_err: f64,
        lse_err: f64,
        o_limit: f64,
        lse_limit: f64,
    ) -> Result<()> {
        let passed =
            o_err.is_finite() && lse_err.is_finite() && o_err < o_limit && lse_err < lse_limit;
        let status = if passed { "PASS" } else { "FAIL" };
        println!("PARITY {name:42} o_err={o_err:.6} lse_err={lse_err:.6} {status}");
        if !passed {
            return Err(Error::invalid(format!(
                "{name} failed parity: o_err={o_err}, lse_err={lse_err}"
            )));
        }
        Ok(())
    }

    fn check_bf16_kernel(
        device: &Device,
        name: &str,
        candidate: &Candidate,
        geom: CaseGeom,
    ) -> Result<()> {
        let seed = 0x1234_5678_9abc_def0 ^ (geom.qk_dim as u64) ^ (geom.page_size as u64);
        let mut rng = Lcg(seed);
        let q_host: Vec<bf16> = (0..geom.lanes * geom.heads * geom.qk_dim)
            .map(|_| bf16::from_f32(rng.next_f32(0.8)))
            .collect();
        let k_host: Vec<bf16> = (0..geom.capacity * geom.kv_heads * geom.qk_dim)
            .map(|_| bf16::from_f32(rng.next_f32(0.8)))
            .collect();
        let v_host: Vec<bf16> = (0..geom.capacity * geom.kv_heads * geom.vo_dim)
            .map(|_| bf16::from_f32(rng.next_f32(0.8)))
            .collect();
        let table_host = shuffled_page_table(geom.capacity, geom.page_size)?;
        let sm_scale = sm_scale_for(geom.qk_dim)?;
        let q_f64: Vec<f64> = q_host.iter().map(|val| f64::from(val.to_f32())).collect();
        let k_f64: Vec<f64> = k_host.iter().map(|val| f64::from(val.to_f32())).collect();
        let v_f64: Vec<f64> = v_host.iter().map(|val| f64::from(val.to_f32())).collect();
        let (ref_o, ref_lse) = ref_attention_f64(
            &q_f64,
            &k_f64,
            &v_f64,
            &table_host,
            geom,
            f64::from(sm_scale),
        )?;

        let q_dev = device.upload(q_host)?;
        let k_dev = device.upload(k_host)?;
        let v_dev = device.upload(v_host)?;
        let t_dev = device.upload(table_host)?;
        let o_dev: Allocation<bf16> = device.zeros(geom.lanes * geom.heads * geom.vo_dim)?;
        let lse_dev: Allocation<f32> = device.zeros(geom.lanes * geom.heads)?;
        let used_dev = device.upload(vec![i32_of(geom.q_len)?, i32_of(geom.kv_len)?])?;
        let specs = candidate.launch(
            device,
            Ptrs {
                q: q_dev.buffer().address(),
                k: k_dev.buffer().address(),
                v: v_dev.buffer().address(),
                table: t_dev.buffer().address(),
                o: o_dev.buffer().address(),
                lse: lse_dev.buffer().address(),
                used: used_dev.buffer().address(),
            },
            geom,
            sm_scale,
        )?;
        let owners = collect_owners([
            q_dev.buffer().owner(),
            k_dev.buffer().owner(),
            v_dev.buffer().owner(),
            t_dev.buffer().owner(),
            o_dev.buffer().owner(),
            lse_dev.buffer().owner(),
            used_dev.buffer().owner(),
        ]);
        run_single(device, specs, owners)?;
        let o_out: Vec<f64> = device
            .read(&o_dev)?
            .into_iter()
            .map(|val| f64::from(val.to_f32()))
            .collect();
        let lse_out = candidate.natural_lse(&device.read(&lse_dev)?, geom);
        verify_parity_result(
            name,
            max_err(&o_out, &ref_o),
            max_err(&lse_out, &ref_lse),
            BF16_ERR_LIMIT,
            BF16_LSE_LIMIT,
        )
    }

    fn check_fp8_kernel(
        device: &Device,
        name: &str,
        candidate: &Candidate,
        geom: CaseGeom,
    ) -> Result<()> {
        let seed = 0xfedc_ba98_7654_3210 ^ (geom.qk_dim as u64) ^ (geom.page_size as u64);
        let mut rng = Lcg(seed);
        let q_bytes: Vec<u8> = (0..geom.lanes * geom.heads * geom.qk_dim)
            .map(|_| encode_e4m3(rng.next_f32(1.0)))
            .collect();
        let k_bytes: Vec<u8> = (0..geom.capacity * geom.kv_heads * geom.qk_dim)
            .map(|_| encode_e4m3(rng.next_f32(1.0)))
            .collect();
        let v_bytes: Vec<u8> = (0..geom.capacity * geom.kv_heads * geom.vo_dim)
            .map(|_| encode_e4m3(rng.next_f32(1.0)))
            .collect();
        let table_host = shuffled_page_table(geom.capacity, geom.page_size)?;
        let sm_scale = sm_scale_for(geom.qk_dim)?;
        let q_f64: Vec<f64> = q_bytes.iter().map(|&c| f64::from(decode_e4m3(c))).collect();
        let k_f64: Vec<f64> = k_bytes.iter().map(|&c| f64::from(decode_e4m3(c))).collect();
        let v_f64: Vec<f64> = v_bytes.iter().map(|&c| f64::from(decode_e4m3(c))).collect();
        let (ref_o, ref_lse) = ref_attention_f64(
            &q_f64,
            &k_f64,
            &v_f64,
            &table_host,
            geom,
            f64::from(sm_scale),
        )?;

        let q_dev = device.upload(q_bytes.into_iter().map(f8e4m3fn).collect())?;
        let k_dev = device.upload(k_bytes.into_iter().map(f8e4m3fn).collect())?;
        let v_dev = device.upload(v_bytes.into_iter().map(f8e4m3fn).collect())?;
        let t_dev = device.upload(table_host)?;
        let o_dev: Allocation<bf16> = device.zeros(geom.lanes * geom.heads * geom.vo_dim)?;
        let lse_dev: Allocation<f32> = device.zeros(geom.lanes * geom.heads)?;
        let used_dev = device.upload(vec![i32_of(geom.q_len)?, i32_of(geom.kv_len)?])?;
        let specs = candidate.launch(
            device,
            Ptrs {
                q: q_dev.buffer().address(),
                k: k_dev.buffer().address(),
                v: v_dev.buffer().address(),
                table: t_dev.buffer().address(),
                o: o_dev.buffer().address(),
                lse: lse_dev.buffer().address(),
                used: used_dev.buffer().address(),
            },
            geom,
            sm_scale,
        )?;
        let owners = collect_owners([
            q_dev.buffer().owner(),
            k_dev.buffer().owner(),
            v_dev.buffer().owner(),
            t_dev.buffer().owner(),
            o_dev.buffer().owner(),
            lse_dev.buffer().owner(),
            used_dev.buffer().owner(),
        ]);
        run_single(device, specs, owners)?;
        let o_out: Vec<f64> = device
            .read(&o_dev)?
            .into_iter()
            .map(|val| f64::from(val.to_f32()))
            .collect();
        let lse_out = candidate.natural_lse(&device.read(&lse_dev)?, geom);
        verify_parity_result(
            name,
            max_err(&o_out, &ref_o),
            max_err(&lse_out, &ref_lse),
            FP8_ERR_LIMIT,
            FP8_LSE_LIMIT,
        )
    }

    fn bench_pair(
        device: &Device,
        label: &str,
        base_fn: &Arc<Function>,
        base: LaunchShape,
        candidate: Vec<LaunchSpec>,
        owners: &[Owner],
    ) -> Result<()> {
        let grid_z = u32_of(BENCH_KV_HEADS)?;
        let base_spec = LaunchSpec::new(
            Arc::clone(base_fn),
            (base.grid_x, 1, grid_z),
            base.threads,
            base.args,
        )
        .pinned_to_stream(device.stream_id())
        .with_shared_mem(base.smem);
        bench_specs(device, label, "fa2", vec![base_spec], candidate, owners)
    }

    fn bench_specs(
        device: &Device,
        label: &str,
        base_name: &str,
        baseline: Vec<LaunchSpec>,
        candidate: Vec<LaunchSpec>,
        owners: &[Owner],
    ) -> Result<()> {
        let g_base =
            device.capture(|r| LaunchSpec::record_sequence(baseline, r, owners.to_vec()))?;
        let g_cand =
            device.capture(|r| LaunchSpec::record_sequence(candidate, r, owners.to_vec()))?;
        let timing = Timing {
            warmup: Duration::from_millis(5),
            rep: Duration::from_millis(20),
            min_reps: 10,
            max_reps: 30,
            clear_l2: false,
        };
        let (b_fwd, c_fwd): (Samples, Samples) = device.time_paired(
            &timing,
            || device.submit(&g_base),
            || device.submit(&g_cand),
        )?;
        let (c_rev, b_rev): (Samples, Samples) = device.time_paired(
            &timing,
            || device.submit(&g_cand),
            || device.submit(&g_base),
        )?;
        let base_ms = f32::midpoint(b_fwd.median_ms(), b_rev.median_ms());
        let cand_ms = f32::midpoint(c_fwd.median_ms(), c_rev.median_ms());
        let speedup = base_ms / cand_ms;
        let tag = if speedup >= MIN_SPEEDUP {
            "FASTER"
        } else {
            "SLOWER"
        };
        println!(
            "BENCH  {label:42} {base_name}={base_ms:.4}ms cand={cand_ms:.4}ms speedup={speedup:.3}x {tag}"
        );
        Ok(())
    }

    fn run_parity_suite(device: &Device, fa3_mod: &Module, cut_mod: &Module) -> Result<()> {
        for (precision, dims) in [
            (Fa3Precision::Bf16, &[64_usize, 128, 256][..]),
            (Fa3Precision::Fp8, &[128, 256]),
        ] {
            for (&dim, (q_len, window_left)) in dims.iter().flat_map(|dim| {
                [(96_usize, 191), (96, -1), (200, 191), (200, -1), (1, -1)].map(|case| (dim, case))
            }) {
                let candidate = Candidate::fa3(fa3_mod, precision, dim, window_left >= 0)?;
                let geom = CaseGeom {
                    q_len,
                    lanes: 256,
                    kv_len: 288,
                    capacity: 320,
                    page_size: 32,
                    heads: 8,
                    kv_heads: 2,
                    qk_dim: dim,
                    vo_dim: dim,
                    window_left,
                };
                let name = format!("fa3_{precision:?}_d{dim}_q{q_len}_w{window_left}");
                match precision {
                    Fa3Precision::Bf16 => check_bf16_kernel(device, &name, &candidate, geom)?,
                    Fa3Precision::Fp8 => check_fp8_kernel(device, &name, &candidate, geom)?,
                }
            }
        }
        for &(qk, vo, smem) in &[
            (64usize, 64usize, CUTLASS_SMEM_64_64),
            (128, 128, CUTLASS_SMEM_128_128),
            (192, 128, CUTLASS_SMEM_192_128),
        ] {
            let sym = format!("cutlass_fmha_sm90a_paged_bf16_qk{qk}_vo{vo}");
            let candidate = Candidate::Cutlass(load_fn(cut_mod, &sym, smem)?, smem);
            let geom = CaseGeom {
                q_len: 160,
                lanes: 160,
                kv_len: 320,
                capacity: 384,
                page_size: 32,
                heads: 8,
                kv_heads: 2,
                qk_dim: qk,
                vo_dim: vo,
                window_left: 191,
            };
            check_bf16_kernel(device, &sym, &candidate, geom)?;
        }
        Ok(())
    }

    fn fa2_args(ptrs: Ptrs, sm_scale: f32) -> Result<Vec<Argument>> {
        Ok(vec![
            Argument::Address(ptrs.q),
            Argument::Address(ptrs.k),
            Argument::Address(ptrs.v),
            Argument::Address(ptrs.table),
            Argument::Address(ptrs.o),
            Argument::Address(ptrs.used),
            Argument::U32(u32_of(BENCH_CAPACITY)?),
            Argument::I32(i32_of(BENCH_HEADS)?),
            Argument::I32(i32_of(BENCH_KV_HEADS)?),
            Argument::I32(-1),
            Argument::F32(sm_scale),
        ])
    }

    const fn bench_geom(dim: usize, history: usize) -> CaseGeom {
        CaseGeom {
            q_len: BENCH_LANES,
            lanes: BENCH_LANES,
            kv_len: history + BENCH_LANES,
            capacity: BENCH_CAPACITY,
            page_size: 32,
            heads: BENCH_HEADS,
            kv_heads: BENCH_KV_HEADS,
            qk_dim: dim,
            vo_dim: dim,
            window_left: -1,
        }
    }

    const BF16_BENCH_CONFIGS: [(usize, u32, Option<u32>); 3] = [
        (64, FA2_BF16_SMEM_D64, Some(CUTLASS_SMEM_64_64)),
        (128, FA2_BF16_SMEM_D128, Some(CUTLASS_SMEM_128_128)),
        (256, FA2_BF16_SMEM_D256, None),
    ];

    fn bench_bf16_suite(
        device: &Device,
        fa2_mod: &Module,
        fa3_mod: &Module,
        cut_mod: &Module,
        table_dev: &Allocation<i32>,
        lse_dev: &Allocation<f32>,
    ) -> Result<()> {
        let group = BENCH_HEADS / BENCH_KV_HEADS;
        let gx_64 = u32_of(BENCH_LANES * group)?.div_ceil(FA2_CTA_Q);
        for (dim, fa2_smem, cut_smem) in BF16_BENCH_CONFIGS {
            let f_fa2 = load_fn(fa2_mod, &format!("fi_prefill_paged_bf16_d{dim}"), fa2_smem)?;
            let fa3 = Candidate::fa3(fa3_mod, Fa3Precision::Bf16, dim, false)?;
            let q_dev: Allocation<bf16> = device.zeros(BENCH_LANES * BENCH_HEADS * dim)?;
            let k_dev: Allocation<bf16> = device.zeros(BENCH_CAPACITY * BENCH_KV_HEADS * dim)?;
            let v_dev: Allocation<bf16> = device.zeros(BENCH_CAPACITY * BENCH_KV_HEADS * dim)?;
            let o_dev: Allocation<bf16> = device.zeros(BENCH_LANES * BENCH_HEADS * dim)?;
            let sm_scale = sm_scale_for(dim)?;
            for history in BENCH_HISTORIES {
                let used_dev =
                    device.upload(vec![i32_of(BENCH_LANES)?, i32_of(history + BENCH_LANES)?])?;
                let owners = collect_owners([
                    q_dev.buffer().owner(),
                    k_dev.buffer().owner(),
                    v_dev.buffer().owner(),
                    table_dev.buffer().owner(),
                    o_dev.buffer().owner(),
                    lse_dev.buffer().owner(),
                    used_dev.buffer().owner(),
                ]);
                let ptrs = Ptrs {
                    q: q_dev.buffer().address(),
                    k: k_dev.buffer().address(),
                    v: v_dev.buffer().address(),
                    table: table_dev.buffer().address(),
                    o: o_dev.buffer().address(),
                    lse: lse_dev.buffer().address(),
                    used: used_dev.buffer().address(),
                };
                let base_args = fa2_args(ptrs, sm_scale)?;
                let geom = bench_geom(dim, history);
                bench_pair(
                    device,
                    &format!("bf16_d{dim}_h{history}_fa3"),
                    &f_fa2,
                    LaunchShape {
                        grid_x: gx_64,
                        threads: FA2_THREADS,
                        smem: fa2_smem,
                        args: base_args.clone(),
                    },
                    fa3.launch(device, ptrs, geom, sm_scale)?,
                    &owners,
                )?;
                if let Some(csmem) = cut_smem {
                    let sym = format!("cutlass_fmha_sm90a_paged_bf16_qk{dim}_vo{dim}");
                    let cutlass = Candidate::Cutlass(load_fn(cut_mod, &sym, csmem)?, csmem);
                    bench_pair(
                        device,
                        &format!("bf16_d{dim}_h{history}_cutlass"),
                        &f_fa2,
                        LaunchShape {
                            grid_x: gx_64,
                            threads: FA2_THREADS,
                            smem: fa2_smem,
                            args: base_args,
                        },
                        cutlass.launch(device, ptrs, geom, sm_scale)?,
                        &owners,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn bench_fp8_suite(
        device: &Device,
        fa2_mod: &Module,
        fa3_mod: &Module,
        table_dev: &Allocation<i32>,
        lse_dev: &Allocation<f32>,
    ) -> Result<()> {
        let group = BENCH_HEADS / BENCH_KV_HEADS;
        let gx_16 = u32_of(BENCH_LANES * group)?.div_ceil(FA2_FP8_TILE_Q);
        for (dim, fa2_smem, warps_kv) in [
            (128usize, FA2_FP8_SMEM_D128, 2u32),
            (256, FA2_FP8_SMEM_D256, 4u32),
        ] {
            let f_fa2 = load_fn(fa2_mod, &format!("fi_prefill_paged_fp8_d{dim}"), fa2_smem)?;
            let fa3 = Candidate::fa3(fa3_mod, Fa3Precision::Fp8, dim, false)?;
            let q_dev: Allocation<f8e4m3fn> = device.zeros(BENCH_LANES * BENCH_HEADS * dim)?;
            let k_dev: Allocation<f8e4m3fn> =
                device.zeros(BENCH_CAPACITY * BENCH_KV_HEADS * dim)?;
            let v_dev: Allocation<f8e4m3fn> =
                device.zeros(BENCH_CAPACITY * BENCH_KV_HEADS * dim)?;
            let o_dev: Allocation<bf16> = device.zeros(BENCH_LANES * BENCH_HEADS * dim)?;
            let sm_scale = sm_scale_for(dim)?;
            for history in BENCH_HISTORIES {
                let used_dev =
                    device.upload(vec![i32_of(BENCH_LANES)?, i32_of(history + BENCH_LANES)?])?;
                let owners = collect_owners([
                    q_dev.buffer().owner(),
                    k_dev.buffer().owner(),
                    v_dev.buffer().owner(),
                    table_dev.buffer().owner(),
                    o_dev.buffer().owner(),
                    lse_dev.buffer().owner(),
                    used_dev.buffer().owner(),
                ]);
                let ptrs = Ptrs {
                    q: q_dev.buffer().address(),
                    k: k_dev.buffer().address(),
                    v: v_dev.buffer().address(),
                    table: table_dev.buffer().address(),
                    o: o_dev.buffer().address(),
                    lse: lse_dev.buffer().address(),
                    used: used_dev.buffer().address(),
                };
                let base_args = fa2_args(ptrs, sm_scale)?;
                let geom = bench_geom(dim, history);
                bench_pair(
                    device,
                    &format!("fp8_d{dim}_h{history}_fa3"),
                    &f_fa2,
                    LaunchShape {
                        grid_x: gx_16,
                        threads: (32, 1, warps_kv),
                        smem: fa2_smem,
                        args: base_args,
                    },
                    fa3.launch(device, ptrs, geom, sm_scale)?,
                    &owners,
                )?;
            }
        }
        Ok(())
    }

    /// The wide tile over the head counts it serves: chunks that end inside a tile, a page and a
    /// packed row group, with and without cached history and a window.
    fn wide_parity_suite(device: &Device, wide_mod: &Module) -> Result<()> {
        for window_left in [-1, 191] {
            let windowed = window_left >= 0;
            let candidates = [
                ("wide", Candidate::wide(wide_mod, windowed)?),
                (
                    "gathered",
                    Candidate::gathered(device, wide_mod, windowed, WIDE_PARITY_CAPACITY)?,
                ),
            ];
            for (q_len, kv_len) in [(256, 256), (1, 1), (21, 53), (107, 640), (256, 1000)] {
                let geom = CaseGeom {
                    q_len,
                    lanes: 256,
                    kv_len,
                    capacity: WIDE_PARITY_CAPACITY,
                    page_size: 32,
                    heads: WIDE_HEADS,
                    kv_heads: WIDE_KV_HEADS,
                    qk_dim: FA3_WIDE_HEAD_DIM,
                    vo_dim: FA3_WIDE_HEAD_DIM,
                    window_left,
                };
                for (label, candidate) in &candidates {
                    let name = format!("fa3_{label}_q{q_len}_kv{kv_len}_w{window_left}");
                    check_bf16_kernel(device, &name, candidate, geom)?;
                }
            }
        }
        Ok(())
    }

    /// The wide tile against the default FA3 kernel on the load a long prompt puts on one layer.
    fn bench_wide_suite(device: &Device, fa3_mod: &Module, wide_mod: &Module) -> Result<()> {
        let dim = FA3_WIDE_HEAD_DIM;
        let capacity = WIDE_HISTORIES.into_iter().max().unwrap_or(0) + WIDE_LANES;
        let default = Candidate::fa3(fa3_mod, Fa3Precision::Bf16, dim, false)?;
        let candidates = [
            ("wide", Candidate::wide(wide_mod, false)?),
            (
                "gathered",
                Candidate::gathered(device, wide_mod, false, capacity)?,
            ),
        ];
        let rows = WIDE_LANES * WIDE_HEADS;
        let queries: Allocation<bf16> = device.zeros(rows * dim)?;
        let keys: Allocation<bf16> = device.zeros(capacity * WIDE_KV_HEADS * dim)?;
        let values: Allocation<bf16> = device.zeros(capacity * WIDE_KV_HEADS * dim)?;
        let output: Allocation<bf16> = device.zeros(rows * dim)?;
        let lse: Allocation<f32> = device.zeros(rows)?;
        let table = device.upload(shuffled_page_table(capacity, 32)?)?;
        let sm_scale = sm_scale_for(dim)?;
        for history in WIDE_HISTORIES {
            let kv_len = history + WIDE_LANES;
            let used = device.upload(vec![i32_of(WIDE_LANES)?, i32_of(kv_len)?])?;
            let owners = collect_owners([
                queries.buffer().owner(),
                keys.buffer().owner(),
                values.buffer().owner(),
                table.buffer().owner(),
                output.buffer().owner(),
                lse.buffer().owner(),
                used.buffer().owner(),
            ]);
            let ptrs = Ptrs {
                q: queries.buffer().address(),
                k: keys.buffer().address(),
                v: values.buffer().address(),
                table: table.buffer().address(),
                o: output.buffer().address(),
                lse: lse.buffer().address(),
                used: used.buffer().address(),
            };
            let geom = CaseGeom {
                q_len: WIDE_LANES,
                lanes: WIDE_LANES,
                kv_len,
                capacity,
                page_size: 32,
                heads: WIDE_HEADS,
                kv_heads: WIDE_KV_HEADS,
                qk_dim: dim,
                vo_dim: dim,
                window_left: -1,
            };
            for (label, candidate) in &candidates {
                bench_specs(
                    device,
                    &format!("bf16_d{dim}_l{WIDE_LANES}_h{history}_{label}"),
                    "fa3",
                    default.launch(device, ptrs, geom, sm_scale)?,
                    candidate.launch(device, ptrs, geom, sm_scale)?,
                    &owners,
                )?;
            }
        }
        Ok(())
    }

    pub fn run() -> Result<()> {
        let (device, arch) = Device::open(0)?;
        let name = device.name()?;
        let target = CellTarget::cuda_architecture(arch.capability());
        println!(
            "DEVICE {name} arch={arch:?} fa3_admitted={} cutlass_admitted={}",
            ATTENTION_PREFILL_FA3_BF16.runs_on(&target),
            ATTENTION_PREFILL_CUTLASS_FMHA_SM90A.runs_on(&target)
        );
        if !ATTENTION_PREFILL_FA3_BF16.runs_on(&target) {
            return Err(Error::unsupported(
                "Hopper sm_90 required for FA3/CUTLASS sm_90a check",
            ));
        }
        let fa3_mod = device.load_image(
            flashinfer_fa3_sm90a_image().ok_or_else(|| Error::unsupported("no fa3 image"))?,
        )?;
        let cut_mod = device.load_image(
            cutlass_fmha_sm90a_image().ok_or_else(|| Error::unsupported("no cutlass image"))?,
        )?;
        let fa2_mod = device.load_image(
            flashinfer_prefill_image().ok_or_else(|| Error::unsupported("no fa2 image"))?,
        )?;
        let wide_mod = device.load_image(
            flash_attention_3_sm90a_image().ok_or_else(|| Error::unsupported("no wide image"))?,
        )?;
        run_parity_suite(&device, &fa3_mod, &cut_mod)?;
        wide_parity_suite(&device, &wide_mod)?;
        bench_wide_suite(&device, &fa3_mod, &wide_mod)?;
        let mut table = Vec::with_capacity(BENCH_CAPACITY / 32);
        for page in 0..(BENCH_CAPACITY / 32) {
            table.push(i32_of(page)?);
        }
        let table_dev = device.upload(table)?;
        let lse_dev: Allocation<f32> = device.zeros(BENCH_LANES * BENCH_HEADS)?;
        bench_bf16_suite(&device, &fa2_mod, &fa3_mod, &cut_mod, &table_dev, &lse_dev)?;
        bench_fp8_suite(&device, &fa2_mod, &fa3_mod, &table_dev, &lse_dev)?;
        println!("HOPPER_CHECK_COMPLETE PASS");
        Ok(())
    }
}

#[cfg(cuda_backend)]
use std::error::Error as StdError;

#[cfg(cuda_backend)]
fn main() -> Result<(), Box<dyn StdError>> {
    bench::run()?;
    Ok(())
}

#[cfg(not(cuda_backend))]
fn main() {
    eprintln!("This verification binary requires Linux or Windows and the cuda-aot feature.");
}
