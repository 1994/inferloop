//! The stacked tensor-core split-KV kernels against an independent scalar reference.
use super::nvfp4_reference;
use crate::aot::kernels;
use crate::aot::runtime::{Allocation, Device, bf16, f8e4m3fn};
use crate::contract::attention::{
    DecodeBf16Buffers, DecodeBuffers, DecodePlan, KvBuffers, KvCache, LanesDecodePlan, Partials,
    stacks_lanes,
};
use crate::contract::draft::{DraftAttention, DraftContextSplit};
use crate::contract::recording::Recording;
use infer_core::Result;
use infer_ir::KvCacheEncoding;

/// Tokens per KV page.
const PAGE: usize = 32;
/// Metadata fields per lane; the third holds the lane's position.
const META: usize = 4;
/// Absolute error the BF16 query and probability roundings stay within for these inputs.
const TOL: f32 = 6e-3;

/// A deterministic value in roughly `[-1, 1)` that varies with every index.
fn wave(index: usize, salt: usize) -> f32 {
    let bucket = u16::try_from((index * 2_654_435_761_usize).wrapping_add(salt * 977) % 251)
        .expect("bucket fits u16");
    (f32::from(bucket) - 125.0) / 125.0
}

fn round(value: f32) -> f32 {
    bf16::from_f32(value).to_f32()
}

fn run_graph(device: &Device, record: impl FnOnce(&Recording<'_>) -> Result<()>) {
    let graph = device.capture(record).expect("capture");
    device.submit(&graph).expect("submit");
    device.synchronize().expect("synchronize");
}

/// Softmax attention of one query row over keys `[lo, hi]` of `keys`/`values` rows.
fn reference_row(
    query: &[f32],
    (keys, values): (&[f32], &[f32]),
    (lo, hi): (usize, usize),
    dim: usize,
) -> Vec<f32> {
    let scale = 1.0 / f32::from(u16::try_from(dim).expect("dim fits")).sqrt();
    let scores: Vec<f32> = (lo..=hi)
        .map(|key| {
            let row = &keys[key * dim..(key + 1) * dim];
            query.iter().zip(row).map(|(a, b)| a * b).sum::<f32>() * scale
        })
        .collect();
    let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
    let total: f32 = weights.iter().sum();
    (0..dim)
        .map(|col| {
            weights
                .iter()
                .zip(lo..=hi)
                .map(|(w, key)| w * values[key * dim + col])
                .sum::<f32>()
                / total
        })
        .collect()
}

fn assert_row(got: &[f32], want: &[f32], label: &str) {
    for (col, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.is_finite() && (g - w).abs() <= TOL,
            "{label} col {col}: got {g}, want {w}"
        );
    }
}

struct Case {
    heads: usize,
    kv_heads: usize,
    dim: usize,
    /// Lanes per sequence.
    group: usize,
    /// Each sequence's first candidate position; negative leaves the sequence inactive.
    bases: &'static [i32],
    window: usize,
    parts: usize,
    bf16_io: bool,
    encoding: KvCacheEncoding,
}

/// Per-tensor scale of the FP8 test cache.
const FP8_SCALE: f32 = 0.25;
/// Per-tensor global scale of the NVFP4 test cache.
const NVFP4_GLOBAL: f32 = 0.25 / 6.0;
/// E4M3 codes below this have exponent fields up to 7, so magnitudes stay under 2.
const FP8_SMALL_CODES: usize = 0x40;
/// The sign bit of an E4M3 code.
const FP8_SIGN: u8 = 0x80;

/// Key and value pages of one encoding.
enum Pages {
    Bf16([Allocation<bf16>; 2]),
    Fp8([Allocation<f8e4m3fn>; 2]),
    NvFp4([Allocation<u8>; 2]),
}

impl Pages {
    fn buffers(&self) -> KvBuffers<'_> {
        match self {
            Self::Bf16([keys, values]) => KvBuffers::Bf16 {
                keys: keys.bf16_buffer(),
                values: values.bf16_buffer(),
            },
            Self::Fp8([keys, values]) => KvBuffers::Fp8 {
                keys: keys.operand(),
                values: values.operand(),
            },
            Self::NvFp4([keys, values]) => KvBuffers::NvFp4 {
                keys: keys.buffer().nvfp4_kv(),
                values: values.buffer().nvfp4_kv(),
            },
        }
    }
}

/// Host copies of one case's paged cache, positions and queries.
struct Fixture {
    longest: usize,
    table: Vec<i32>,
    metadata: Vec<i32>,
    query: Vec<f32>,
    /// Decoded keys and values, `[sequence][kv head][key][dim]`, scales applied.
    decoded: [Vec<f32>; 2],
}

impl Case {
    const fn lanes(&self) -> usize {
        self.bases.len() * self.group
    }

    const fn scale(&self) -> f32 {
        match self.encoding {
            KvCacheEncoding::Fp8E4m3 => FP8_SCALE,
            KvCacheEncoding::NvFp4 => NVFP4_GLOBAL,
            _ => 1.0,
        }
    }

    /// The stored bytes of one logical row and its decoded values, scale applied.
    fn encode_row(&self, row: usize, salt: usize) -> (Vec<u8>, Vec<f32>) {
        let dim = self.dim;
        let raw: Vec<f32> = (0..dim).map(|col| wave(row * dim + col, salt)).collect();
        match self.encoding {
            KvCacheEncoding::Fp8E4m3 => {
                let codes: Vec<u8> = (0..dim)
                    .map(|col| {
                        let hash = (row * dim + col) * 40_503 + salt * 7;
                        let code = u8::try_from(hash % FP8_SMALL_CODES).expect("code");
                        if hash.is_multiple_of(3) {
                            code | FP8_SIGN
                        } else {
                            code
                        }
                    })
                    .collect();
                let values = codes
                    .iter()
                    .map(|&code| nvfp4_reference::e4m3_signed(code) * FP8_SCALE)
                    .collect();
                (codes, values)
            }
            KvCacheEncoding::NvFp4 => {
                let bytes = nvfp4_reference::encode_row(&raw, NVFP4_GLOBAL);
                let values = nvfp4_reference::decode_row(&bytes, dim, NVFP4_GLOBAL);
                (bytes, values)
            }
            _ => {
                let halves: Vec<bf16> = raw.iter().map(|&v| bf16::from_f32(v)).collect();
                let bytes = halves
                    .iter()
                    .flat_map(|h| h.to_bits().to_le_bytes())
                    .collect();
                (bytes, halves.iter().map(|h| h.to_f32()).collect())
            }
        }
    }

    const fn row_bytes(&self) -> usize {
        match self.encoding {
            KvCacheEncoding::Fp8E4m3 => self.dim,
            KvCacheEncoding::NvFp4 => nvfp4_reference::row_bytes(self.dim),
            _ => self.dim * 2,
        }
    }

    fn fixture(&self) -> (Fixture, [Vec<u8>; 2]) {
        let sequences = self.bases.len();
        let longest = self
            .bases
            .iter()
            .filter_map(|&b| usize::try_from(b).ok())
            .max()
            .unwrap_or(0)
            + self.group;
        let pages = longest.div_ceil(PAGE);
        let capacity = sequences * pages * PAGE;
        // Sequence `s` owns physical pages in reverse, interleaved with the other sequences.
        let table: Vec<i32> = (0..sequences)
            .flat_map(|s| (0..pages).map(move |p| (pages - 1 - p) * sequences + s))
            .map(|page| i32::try_from(page).expect("page fits"))
            .collect();
        let row_bytes = self.row_bytes();
        let mut stored = [0, 1].map(|_| vec![0_u8; self.kv_heads * capacity * row_bytes]);
        let mut decoded =
            [0, 1].map(|_| Vec::with_capacity(sequences * self.kv_heads * longest * self.dim));
        for s in 0..sequences {
            for kv in 0..self.kv_heads {
                for key in 0..longest {
                    let page = usize::try_from(table[s * pages + key / PAGE]).expect("page");
                    let at = (kv * capacity + page * PAGE + key % PAGE) * row_bytes;
                    let logical = (s * self.kv_heads + kv) * longest + key;
                    for (side, (pages, values)) in stored.iter_mut().zip(&mut decoded).enumerate() {
                        let (bytes, row) = self.encode_row(logical, side + 1);
                        pages[at..at + row_bytes].copy_from_slice(&bytes);
                        values.extend(row);
                    }
                }
            }
        }
        let mut metadata = vec![0_i32; self.lanes() * META];
        for (s, &base) in self.bases.iter().enumerate() {
            for c in 0..self.group {
                // The last of several candidates is inactive, like a short draft.
                let pos = if base < 0 || (self.group > 1 && c + 1 == self.group) {
                    -1
                } else {
                    base + i32::try_from(c).expect("candidate")
                };
                metadata[(s * self.group + c) * META + 2] = pos;
            }
        }
        let fixture = Fixture {
            longest,
            table,
            metadata,
            query: (0..self.lanes() * self.heads * self.dim)
                .map(|i| wave(i, 3))
                .collect(),
            decoded,
        };
        (fixture, stored)
    }

    fn upload(&self, device: &Device, stored: [Vec<u8>; 2]) -> Pages {
        match self.encoding {
            KvCacheEncoding::Fp8E4m3 => Pages::Fp8(stored.map(|bytes| {
                let codes: Vec<f8e4m3fn> = bytes.into_iter().map(f8e4m3fn::from_bits).collect();
                device.upload(codes).expect("pages")
            })),
            KvCacheEncoding::NvFp4 => {
                Pages::NvFp4(stored.map(|bytes| device.upload(bytes).expect("pages")))
            }
            _ => Pages::Bf16(stored.map(|bytes| {
                let halves: Vec<bf16> = bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&pair| bf16::from_bits(u16::from_le_bytes(pair)))
                    .collect();
                device.upload(halves).expect("pages")
            })),
        }
    }

    fn run(&self, device: &Device, f: &Fixture, stored: [Vec<u8>; 2]) -> Vec<f32> {
        let pages = self.upload(device, stored);
        let cache = KvCache {
            buffers: pages.buffers(),
            groups: self.kv_heads,
            dim: self.dim,
            scales: [self.scale(); 2],
        };
        let decode = DecodePlan {
            heads: self.heads,
            kv_heads: self.kv_heads,
            dim: self.dim,
            window: i32::try_from(self.window).expect("window"),
            block: PAGE,
        };
        assert!(stacks_lanes(&decode, self.group, false, self.encoding));
        let plan = LanesDecodePlan {
            decode,
            parts: self.parts,
            lanes: self.lanes(),
            per_lane: false,
            table_rows: self.bases.len(),
            table_group: self.group,
            stacked: true,
        };
        // Sized for the stacked layout only: one row per query head, so the per-lane kernel's
        // padded rows would not fit and a pass proves the stacked kernel ran.
        let rows = self.lanes() * self.heads * self.parts;
        let numerator = device.zeros::<f32>(rows * self.dim).expect("numerator");
        let maxima = device.zeros::<f32>(rows).expect("maxima");
        let sums = device.zeros::<f32>(rows).expect("sums");
        let partials = Partials {
            numerator: numerator.buffer(),
            maxima: maxima.buffer(),
            sums: sums.buffer(),
        };
        let meta = device.upload(f.metadata.clone()).expect("metadata");
        let table = device.upload(f.table.clone()).expect("table");
        let attention = kernels(0).attention;
        let elements = self.lanes() * self.heads * self.dim;
        if self.bf16_io {
            let q = device
                .upload(
                    f.query
                        .iter()
                        .map(|&v| bf16::from_f32(v))
                        .collect::<Vec<_>>(),
                )
                .expect("query");
            let out = device.zeros::<bf16>(elements).expect("output");
            run_graph(device, |rec| {
                attention.decode_lanes_bf16(
                    rec,
                    plan,
                    partials,
                    DecodeBf16Buffers {
                        output: out.bf16_buffer(),
                        query: q.bf16_buffer(),
                        cache,
                        metadata: meta.buffer(),
                        table: table.buffer(),
                    },
                )
            });
            let got = device.read(&out).expect("read");
            got.iter().map(|v| v.to_f32()).collect()
        } else {
            let q = device.upload(f.query.clone()).expect("query");
            let out = device.zeros::<f32>(elements).expect("output");
            run_graph(device, |rec| {
                attention.decode_lanes(
                    rec,
                    plan,
                    partials,
                    DecodeBuffers {
                        output: out.buffer(),
                        query: q.buffer(),
                        cache,
                        metadata: meta.buffer(),
                        table: table.buffer(),
                    },
                )
            });
            device.read(&out).expect("read")
        }
    }

    fn check(&self, f: &Fixture, got: &[f32]) {
        let (heads, dim) = (self.heads, self.dim);
        let head_rows = f.longest * dim;
        for lane in 0..self.lanes() {
            let s = lane / self.group;
            for head in 0..heads {
                let at = (lane * heads + head) * dim;
                let slice = &got[at..at + dim];
                let Ok(pos) = usize::try_from(f.metadata[lane * META + 2]) else {
                    assert!(slice.iter().all(|&v| v == 0.0), "inactive lane {lane}");
                    continue;
                };
                let kv = head / (heads / self.kv_heads);
                let lo = if self.window > 0 && pos + 1 > self.window {
                    pos + 1 - self.window
                } else {
                    0
                };
                let from = (s * self.kv_heads + kv) * head_rows;
                let span = from..from + head_rows;
                let kv_rows = (&f.decoded[0][span.clone()], &f.decoded[1][span]);
                let q_row: Vec<f32> = f.query[at..at + dim].iter().map(|&v| round(v)).collect();
                let want = reference_row(&q_row, kv_rows, (lo, pos), dim);
                assert_row(
                    slice,
                    &want,
                    &format!("{:?} lane {lane} head {head}", self.encoding),
                );
            }
        }
    }
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn stacked_verify_matches_scalar_reference() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let cases = [
        // The 27B verify geometry: 8 candidates x a 6-head group, two sequences.
        Case {
            heads: 24,
            kv_heads: 4,
            dim: 256,
            group: 8,
            bases: &[301, 77],
            window: 0,
            parts: 4,
            bf16_io: false,
            encoding: KvCacheEncoding::Bf16,
        },
        Case {
            heads: 24,
            kv_heads: 4,
            dim: 256,
            group: 8,
            bases: &[150, -1],
            window: 0,
            parts: 16,
            bf16_io: true,
            encoding: KvCacheEncoding::Bf16,
        },
        // A full 96-row CTA at d256 (e.g., 16-wide verification x 6 query heads/KV head).
        Case {
            heads: 24,
            kv_heads: 4,
            dim: 256,
            group: 16,
            bases: &[256],
            window: 0,
            parts: 8,
            bf16_io: true,
            encoding: KvCacheEncoding::NvFp4,
        },
        // A full 64-row CTA at d128 with a sliding window.
        Case {
            heads: 16,
            kv_heads: 2,
            dim: 128,
            group: 8,
            bases: &[200],
            window: 45,
            parts: 8,
            bf16_io: false,
            encoding: KvCacheEncoding::Bf16,
        },
        // Splits outnumbering the context's pages leave empty parts.
        Case {
            heads: 8,
            kv_heads: 8,
            dim: 128,
            group: 3,
            bases: &[5, 64, 0],
            window: 0,
            parts: 64,
            bf16_io: true,
            encoding: KvCacheEncoding::Bf16,
        },
        // The default NVFP4 cache of NVFP4 checkpoints, and an FP8 cache under a window.
        Case {
            heads: 24,
            kv_heads: 4,
            dim: 256,
            group: 8,
            bases: &[400, 33],
            window: 0,
            parts: 8,
            bf16_io: true,
            encoding: KvCacheEncoding::NvFp4,
        },
        Case {
            heads: 16,
            kv_heads: 2,
            dim: 128,
            group: 4,
            bases: &[260, 90],
            window: 70,
            parts: 4,
            bf16_io: false,
            encoding: KvCacheEncoding::Fp8E4m3,
        },
    ];
    for case in &cases {
        let (fixture, stored) = case.fixture();
        let got = case.run(&device, &fixture, stored);
        case.check(&fixture, &got);
    }
}

/// Plain batched decode: one lane per sequence, over the narrow caches.
#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn stacked_decode_matches_scalar_reference() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let cases = [
        Case {
            heads: 24,
            kv_heads: 4,
            dim: 256,
            group: 1,
            bases: &[400, -1, 0, 33],
            window: 0,
            parts: 8,
            bf16_io: false,
            encoding: KvCacheEncoding::NvFp4,
        },
        Case {
            heads: 8,
            kv_heads: 2,
            dim: 256,
            group: 1,
            bases: &[17, 260],
            window: 100,
            parts: 4,
            bf16_io: true,
            encoding: KvCacheEncoding::Fp8E4m3,
        },
    ];
    for case in &cases {
        let (fixture, stored) = case.fixture();
        let got = case.run(&device, &fixture, stored);
        case.check(&fixture, &got);
    }
}

/// One block-draft attention: `block` rows per slot over a ring of `ring_rows` keys per slot.
struct DraftCase {
    kv_heads: usize,
    group: usize,
    dim: usize,
    block: usize,
    bases: &'static [i32],
    ring_rows: usize,
    window: usize,
    causal: bool,
    parts: usize,
}

impl DraftCase {
    /// BF16-rounded logical key (`salt` 1) or value (`salt` 2) of key `key` of slot `s`.
    fn logical(&self, (s, kv, key, col): (usize, usize, usize, usize), salt: usize) -> f32 {
        round(wave(
            ((s * self.kv_heads + kv) * 4096 + key) * self.dim + col,
            salt,
        ))
    }

    fn run(&self, device: &Device) -> (Vec<f32>, Vec<f32>) {
        let (slots, dim, kv_heads) = (self.bases.len(), self.dim, self.kv_heads);
        let rows = slots * self.block;
        let heads = kv_heads * self.group;
        // Slot `s` owns ring `slots - 1 - s`; each ring holds its slot's latest keys.
        let capacity = slots * self.ring_rows;
        let mut rings = [0, 1].map(|_| vec![bf16::from_f32(0.0); kv_heads * capacity * dim]);
        for (s, &base) in self.bases.iter().enumerate() {
            let Ok(base) = usize::try_from(base) else {
                continue;
            };
            let ring = slots - 1 - s;
            for kv in 0..kv_heads {
                for key in base.saturating_sub(self.ring_rows - self.block)..base + self.block {
                    let row = (kv * capacity + ring * self.ring_rows + key % self.ring_rows) * dim;
                    for col in 0..dim {
                        for (salt, cache) in rings.iter_mut().enumerate() {
                            cache[row + col] =
                                bf16::from_f32(self.logical((s, kv, key, col), salt + 1));
                        }
                    }
                }
            }
        }
        let queries: Vec<f32> = (0..rows * heads * dim).map(|i| wave(i, 5)).collect();
        let [keys, values] = rings.map(|ring| device.upload(ring).expect("ring"));
        let q = device.upload(queries.clone()).expect("queries");
        let out = device.zeros::<f32>(rows * heads * dim).expect("out");
        let bases = device.upload(self.bases.to_vec()).expect("bases");
        let slot_rings: Vec<i32> = (0..slots)
            .map(|s| i32::try_from(slots - 1 - s).expect("ring"))
            .collect();
        let slot_rings = device.upload(slot_rings).expect("rings");
        let partial_rows = rows * heads * self.parts;
        let numerator = device.zeros::<f32>(partial_rows * dim).expect("numerator");
        let maxima = device.zeros::<f32>(partial_rows).expect("maxima");
        let sums = device.zeros::<f32>(partial_rows).expect("sums");
        // Loading the kernel modules would invalidate a capture, so do it before one starts.
        let draft = kernels(0).draft;
        run_graph(device, |rec| {
            draft.attend(
                rec,
                DraftAttention {
                    out: out.buffer(),
                    queries: q.buffer(),
                    keys: keys.bf16_buffer(),
                    values: values.bf16_buffer(),
                    bases: bases.buffer(),
                    rings: slot_rings.buffer(),
                    rows,
                    kv_heads,
                    group: self.group,
                    dim,
                    capacity,
                    block: self.block,
                    ring_rows: self.ring_rows,
                    window: self.window,
                    causal: self.causal,
                    split: Some(DraftContextSplit {
                        partials: Partials {
                            numerator: numerator.buffer(),
                            maxima: maxima.buffer(),
                            sums: sums.buffer(),
                        },
                        parts: self.parts,
                    }),
                },
            )
        });
        (device.read(&out).expect("read"), queries)
    }

    fn check(&self, got: &[f32], queries: &[f32]) {
        let (dim, heads) = (self.dim, self.kv_heads * self.group);
        for (s, &base) in self.bases.iter().enumerate() {
            for b in 0..self.block {
                let row = s * self.block + b;
                for head in 0..heads {
                    let at = (row * heads + head) * dim;
                    let Ok(base) = usize::try_from(base) else {
                        assert!(got[at..at + dim].iter().all(|&v| v == 0.0), "inactive slot");
                        continue;
                    };
                    let kv = head / self.group;
                    let pos = base + b;
                    let lo = (pos + 1).saturating_sub(self.window);
                    let hi = if self.causal {
                        pos
                    } else {
                        base + self.block - 1
                    };
                    let [keys, values] = [1, 2].map(|salt| {
                        (0..=hi)
                            .flat_map(|key| (0..dim).map(move |col| (key, col)))
                            .map(|(key, col)| self.logical((s, kv, key, col), salt))
                            .collect::<Vec<_>>()
                    });
                    let q_row: Vec<f32> = queries[at..at + dim].iter().map(|&v| round(v)).collect();
                    let want = reference_row(&q_row, (&keys, &values), (lo, hi), dim);
                    assert_row(
                        &got[at..at + dim],
                        &want,
                        &format!("slot {s} row {b} head {head}"),
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn stacked_draft_matches_scalar_reference() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let cases = [
        // The DFlash2 draft geometry: 8 rows x a 4-head group at d128, full-context window.
        DraftCase {
            kv_heads: 8,
            group: 4,
            dim: 128,
            block: 8,
            bases: &[700, -1, 41],
            ring_rows: 1024,
            window: 1024,
            causal: false,
            parts: 16,
        },
        // A wrapped ring under a sliding window, causal inside the block, at d256.
        DraftCase {
            kv_heads: 2,
            group: 2,
            dim: 256,
            block: 8,
            bases: &[300],
            ring_rows: 128,
            window: 100,
            causal: true,
            parts: 4,
        },
    ];
    for case in &cases {
        let (got, queries) = case.run(&device);
        case.check(&got, &queries);
    }
}
