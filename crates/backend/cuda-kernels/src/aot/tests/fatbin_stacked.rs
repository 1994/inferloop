//! The stacked tensor-core split-KV kernels against an independent scalar reference.
use crate::aot::kernels;
use crate::aot::runtime::{Device, bf16};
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
}

/// Host copies of one case's paged cache, positions and queries.
struct Fixture {
    longest: usize,
    pages: usize,
    capacity: usize,
    table: Vec<i32>,
    metadata: Vec<i32>,
    query: Vec<f32>,
}

impl Case {
    const fn lanes(&self) -> usize {
        self.bases.len() * self.group
    }

    /// BF16-rounded logical key (`salt` 1) or value (`salt` 2) of a sequence's KV head.
    fn logical(
        &self,
        f: &Fixture,
        (s, kv, key, col): (usize, usize, usize, usize),
        salt: usize,
    ) -> f32 {
        round(wave(
            ((s * self.kv_heads + kv) * f.longest + key) * self.dim + col,
            salt,
        ))
    }

    fn fixture(&self) -> Fixture {
        let sequences = self.bases.len();
        let longest = self
            .bases
            .iter()
            .filter_map(|&b| usize::try_from(b).ok())
            .max()
            .unwrap_or(0)
            + self.group;
        let pages = longest.div_ceil(PAGE);
        // Sequence `s` owns physical pages in reverse, interleaved with the other sequences.
        let table = (0..sequences)
            .flat_map(|s| (0..pages).map(move |p| (pages - 1 - p) * sequences + s))
            .map(|page| i32::try_from(page).expect("page fits"))
            .collect();
        let mut metadata = vec![0_i32; self.lanes() * META];
        for (s, &base) in self.bases.iter().enumerate() {
            for c in 0..self.group {
                // The last candidate of every sequence is inactive, like a short draft.
                let pos = if base < 0 || c + 1 == self.group {
                    -1
                } else {
                    base + i32::try_from(c).expect("candidate")
                };
                metadata[(s * self.group + c) * META + 2] = pos;
            }
        }
        Fixture {
            longest,
            pages,
            capacity: sequences * pages * PAGE,
            table,
            metadata,
            query: (0..self.lanes() * self.heads * self.dim)
                .map(|i| wave(i, 3))
                .collect(),
        }
    }

    /// The paged BF16 key and value caches.
    fn caches(&self, f: &Fixture) -> [Vec<bf16>; 2] {
        let dim = self.dim;
        let mut caches =
            [0, 1].map(|_| vec![bf16::from_f32(0.0); self.kv_heads * f.capacity * dim]);
        for s in 0..self.bases.len() {
            for kv in 0..self.kv_heads {
                for key in 0..f.longest {
                    let page = usize::try_from(f.table[s * f.pages + key / PAGE]).expect("page");
                    let row = (kv * f.capacity + page * PAGE + key % PAGE) * dim;
                    for col in 0..dim {
                        for (salt, cache) in caches.iter_mut().enumerate() {
                            cache[row + col] =
                                bf16::from_f32(self.logical(f, (s, kv, key, col), salt + 1));
                        }
                    }
                }
            }
        }
        caches
    }

    fn run(&self, device: &Device, f: &Fixture) -> Vec<f32> {
        let [key_cache, value_cache] = self.caches(f);
        let keys = device.upload(key_cache).expect("keys");
        let values = device.upload(value_cache).expect("values");
        let cache = KvCache {
            buffers: KvBuffers::Bf16 {
                keys: keys.bf16_buffer(),
                values: values.bf16_buffer(),
            },
            groups: self.kv_heads,
            dim: self.dim,
            scales: [1.0, 1.0],
        };
        let decode = DecodePlan {
            heads: self.heads,
            kv_heads: self.kv_heads,
            dim: self.dim,
            window: i32::try_from(self.window).expect("window"),
            block: PAGE,
        };
        assert!(stacks_lanes(
            &decode,
            self.group,
            false,
            KvCacheEncoding::Bf16
        ));
        let plan = LanesDecodePlan {
            decode,
            parts: self.parts,
            lanes: self.lanes(),
            per_lane: false,
            table_rows: self.bases.len(),
            table_group: self.group,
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
                let [keys, values] = [1, 2].map(|salt| {
                    (0..f.longest * dim)
                        .map(|i| self.logical(f, (s, kv, i / dim, i % dim), salt))
                        .collect::<Vec<_>>()
                });
                let q_row: Vec<f32> = f.query[at..at + dim].iter().map(|&v| round(v)).collect();
                let want = reference_row(&q_row, (&keys, &values), (lo, pos), dim);
                assert_row(slice, &want, &format!("lane {lane} head {head}"));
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
        },
    ];
    for case in &cases {
        let fixture = case.fixture();
        let got = case.run(&device, &fixture);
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
        run_graph(device, |rec| {
            kernels(0).draft.attend(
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
