// =============================================================================
// File: nemochonk_draft.rs
// Description: Independent short-context DFlash2 layer control for Nano.
// Example: cargo test --release -p tenta-reference nano_draft_layers -- --ignored
// =============================================================================

use crate::safetensors::{ReferenceSafetensors, StoredType};
use sha2::{Digest, Sha256};
use std::io::Read;

const WIDTH: usize = 3072;
const HEAD: usize = 128;
const DRAFT_ROWS: usize = 16;
type Row = Vec<f64>;

/// Independent geometry read from the two model cards. A mixer readout is
/// the normalized input of a mixer. A block readout is its layer's output.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Readout {
    Block,
    Mixer,
}

impl Readout {
    fn taps(self) -> usize {
        match self {
            Self::Block => 4,
            Self::Mixer => 2,
        }
    }

    fn interval(self, prefix: usize, row: usize, count: usize) -> std::ops::Range<usize> {
        match self {
            Self::Block => {
                // The original TensorFold control uses a short, noncausal block.
                assert!(prefix + count <= 4096);
                0..prefix + count
            }
            Self::Mixer => {
                let end = prefix + row + 1;
                end.saturating_sub(2048)..end
            }
        }
    }
}

struct Layer<'a> {
    readout: Readout,
    source: &'a ReferenceSafetensors,
    index: usize,
}

fn normalize(x: &mut [f64], gain: &[f32]) {
    assert_eq!(x.len(), gain.len());
    let rms = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + 1e-6).sqrt();
    for (v, &scale) in x.iter_mut().zip(gain) {
        *v *= f64::from(scale) / rms;
    }
}

fn rotate(x: &mut [f64], position: usize) {
    let (a, b) = x.split_at_mut(HEAD / 2);
    for (i, (left, right)) in a.iter_mut().zip(b).enumerate() {
        let angle = position as f64 / 10000_f64.powf(i as f64 / 64.);
        let (sin, cos) = angle.sin_cos();
        (*left, *right) = (*left * cos - *right * sin, *right * cos + *left * sin);
    }
}

// Both the input and update filters use the original normalized row's
// coefficients. Their histories start at the first row of the speculative block.
fn filter(rows: &[Row], base: &[f32], coeff: &[Row], side: usize, taps: usize) -> Vec<Row> {
    (0..rows.len())
        .map(|t| {
            let mut y = vec![0.; WIDTH];
            for lag in 0..=t.min(taps - 1) {
                let kernel = side * taps + lag;
                for (i, v) in y.iter_mut().enumerate() {
                    *v += rows[t - lag][i]
                        * (f64::from(base[kernel * WIDTH + i]) + coeff[t][kernel * 192 + i / 16]);
                }
            }
            y
        })
        .collect()
}

impl Layer<'_> {
    fn weight(&self, suffix: &str, dims: &[usize]) -> Vec<f32> {
        let name = format!("layers.{}.{}", self.index, suffix);
        assert_eq!(self.source.tensor(&name).unwrap().stored, StoredType::Bf16);
        self.source.read(&name, dims).unwrap()
    }

    fn product(&self, name: &str, rows: &[Row], outputs: usize) -> Vec<Row> {
        let inputs = rows[0].len();
        let weights = self.weight(name, &[outputs, inputs]);
        let mut result = vec![Vec::with_capacity(outputs); rows.len()];
        for w in weights.chunks_exact(inputs) {
            for (row, y) in rows.iter().zip(&mut result) {
                assert_eq!(row.len(), inputs);
                y.push(row.iter().zip(w).map(|(x, &f)| x * f64::from(f)).sum());
            }
        }
        result
    }

    fn attention(&self, rows: &[Row], prefix: &[Row]) -> Vec<Row> {
        let (q_heads, kv_heads) = match self.readout {
            Readout::Block => (24, 8),
            Readout::Mixer => (16, 2),
        };
        let all = [prefix, rows].concat();
        let mut queries = self.product("self_attn.q_proj.weight", rows, q_heads * HEAD);
        let mut keys = self.product("self_attn.k_proj.weight", &all, kv_heads * HEAD);
        let values = self.product("self_attn.v_proj.weight", &all, kv_heads * HEAD);
        for (matrix, start, name) in [(&mut queries, prefix.len(), "q"), (&mut keys, 0, "k")] {
            let gain = self.weight(&format!("self_attn.{name}_norm.weight"), &[HEAD]);
            for (i, row) in matrix.iter_mut().enumerate() {
                for head in row.as_chunks_mut::<HEAD>().0 {
                    normalize(head, &gain);
                    if self.readout == Readout::Mixer || self.index < 4 {
                        rotate(head, start + i);
                    }
                }
            }
        }
        let mut output = vec![vec![0.; q_heads * HEAD]; rows.len()];
        for (row, (query, out)) in queries.iter().zip(&mut output).enumerate() {
            let at = self.readout.interval(prefix.len(), row, rows.len());
            let keys = &keys[at.clone()];
            let values = &values[at];
            for (h, q) in query.as_chunks::<HEAD>().0.iter().enumerate() {
                let col = h / (q_heads / kv_heads) * HEAD;
                let mut scores: Vec<_> = keys
                    .iter()
                    .map(|k| {
                        q.iter()
                            .zip(&k[col..col + HEAD])
                            .map(|(a, b)| a * b)
                            .sum::<f64>()
                            / (HEAD as f64).sqrt()
                    })
                    .collect();
                let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                for s in &mut scores {
                    *s = (*s - peak).exp();
                }
                let denom = scores.iter().sum::<f64>();
                for (s, v) in scores.iter().zip(values) {
                    for i in 0..HEAD {
                        out[h * HEAD + i] += s / denom * v[col + i];
                    }
                }
            }
        }
        self.product("self_attn.o_proj.weight", &output, WIDTH)
    }

    fn step(&self, hidden: &mut [Row], prefix: &[Row]) {
        for (kind, norm) in [("attention", "input"), ("mlp", "post_attention")] {
            let gain = self.weight(&format!("{norm}_layernorm.weight"), &[WIDTH]);
            let mut rows = hidden.to_vec();
            for x in &mut rows {
                normalize(x, &gain);
            }
            let taps = self.readout.taps();
            let base = self.weight(&format!("{kind}_conv.base_kernel"), &[2, taps, WIDTH]);
            let coeff = self.product(
                &format!("{kind}_conv.kernel_projection.weight"),
                &rows,
                2 * taps * (WIDTH / 16),
            );
            let x = filter(&rows, &base, &coeff, 0, taps);
            let update = if kind == "attention" {
                self.attention(&x, prefix)
            } else {
                let ff = match self.readout {
                    Readout::Block => 12288,
                    Readout::Mixer => 6144,
                };
                let gates = self.product("mlp.gate_proj.weight", &x, ff);
                let mut up = self.product("mlp.up_proj.weight", &x, ff);
                for (v, g) in up.iter_mut().flatten().zip(gates.iter().flatten()) {
                    *v *= g / (1. + (-g).exp());
                }
                self.product("mlp.down_proj.weight", &up, WIDTH)
            };
            for (v, delta) in hidden.iter_mut().flatten().zip(
                filter(&update, &base, &coeff, 1, taps)
                    .into_iter()
                    .flatten(),
            ) {
                *v += delta;
            }
        }
    }
}

#[test]
#[ignore = "reads the pinned Nano BF16 DFlash2 weights and NumPy layer fixture"]
fn nano_draft_layers() {
    let root = std::path::Path::new(tenta_test_models::path("dflash"));
    let mut file = std::fs::File::open(root.join("model.safetensors")).unwrap();
    let mut sha = Sha256::new();
    let mut buffer = vec![0; 1 << 20];
    loop {
        let n = file.read(&mut buffer).unwrap();
        if n == 0 {
            break;
        }
        sha.update(&buffer[..n]);
    }
    let hex = |digest: [u8; 32]| digest.map(|b| format!("{b:02x}")).concat();
    assert_eq!(
        hex(sha.finalize().into()),
        "7c0a4ac72bc969c3dcef2f78ad68e23997580f71423c361c5f7cb50af8c071e1"
    );
    assert!(
        !root
            .join("model.safetensors.index.json")
            .try_exists()
            .unwrap()
    );
    assert_eq!(
        hex(Sha256::digest(std::fs::read(root.join("config.json")).unwrap()).into()),
        "2e7da728c699d63ec70df78eb96647f78b66127209450f143bbd6351e3669045"
    );
    let source = ReferenceSafetensors::open(root).unwrap();
    let raw = std::fs::read(root.join("layers.bin")).unwrap();
    assert_eq!(raw.len(), (6 * DRAFT_ROWS + 2) * WIDTH * 8);
    assert_eq!(
        hex(Sha256::digest(&raw).into()),
        "2019b69cbf103e784f4740ec34382d2fd66121fd4d490119eb99123ab3aa833f"
    );
    let fixture: Vec<Row> = raw
        .as_chunks::<{ WIDTH * 8 }>()
        .0
        .iter()
        .map(|row| {
            row.as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(f64::from_le_bytes)
                .collect()
        })
        .collect();
    let mut hidden = fixture[..DRAFT_ROWS].to_vec();
    let (prefix, expected) = fixture[DRAFT_ROWS..].split_at(2);
    for (index, control) in expected.as_chunks::<DRAFT_ROWS>().0.iter().enumerate() {
        Layer {
            source: &source,
            readout: Readout::Block,
            index,
        }
        .step(&mut hidden, prefix);
        let mut peak = 0_f64;
        for (actual, want) in hidden.iter().flatten().zip(control.iter().flatten()) {
            let diff = (actual - want).abs();
            assert!(diff < 1e-8, "layer {index} error {diff}");
            peak = peak.max(diff);
        }
        eprintln!(
            "layer={index} values={} max_abs={peak:e}",
            DRAFT_ROWS * WIDTH
        );
    }
}

#[test]
fn a_mixer_query_sees_only_its_last_2048_keys_through_its_own_position() {
    let own = Readout::Mixer;
    assert_eq!(own.interval(0, 0, 16), 0..1);
    assert_eq!(own.interval(47, 15, 16), 0..63);
    assert_eq!(own.interval(2047, 0, 16), 0..2048);
    assert_eq!(own.interval(2048, 0, 16), 1..2049);
    assert_eq!(own.interval(2048, 1, 16), 2..2050);
    assert_eq!(own.interval(262128, 15, 16), 260096..262144);
    assert_eq!(Readout::Block.interval(0, 0, 16), 0..16);
}

fn finish(sha: Sha256) -> String {
    use std::fmt::Write;
    let mut text = String::with_capacity(64);
    for byte in sha.finalize() {
        write!(text, "{byte:02x}").unwrap();
    }
    text
}

// Scan the pinned release tables in constant space. The SHA covers exactly
// 262,144 rows in each table. Pinning the extent independently avoids using
// product admission, target packing, or the device's choice of vocabulary.
fn vocabulary(shard: usize, start: u64, digest: &str, mut visit: impl FnMut(usize, &Row)) {
    use std::io::{Seek, SeekFrom};
    let root = std::path::PathBuf::from(tenta_test_models::path("whole/release"));
    let path = root.join(format!("consolidated-{shard:05}-of-00004.safetensors"));
    let mut file = std::fs::File::open(path).unwrap();
    file.seek(SeekFrom::Start(start)).unwrap();
    let mut input = std::io::BufReader::with_capacity(WIDTH * 128, file);
    let mut sha = Sha256::new();
    let mut bytes = [0; WIDTH * 2];
    let mut row = vec![0.; WIDTH];
    for id in 0..262_144 {
        input.read_exact(&mut bytes).unwrap();
        sha.update(bytes.as_slice());
        for (pair, v) in bytes.as_chunks::<2>().0.iter().zip(&mut row) {
            *v = f64::from(f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16));
        }
        visit(id, &row);
    }
    assert_eq!(finish(sha), digest);
}

fn mixer_source() -> ReferenceSafetensors {
    let root = std::path::PathBuf::from(tenta_test_models::path(
        "drafters/tlwu-NemoChonk-Nano-95B-A7B-DFlash2",
    ));
    assert!(
        !root
            .join("model.safetensors.index.json")
            .try_exists()
            .unwrap()
    );
    for (name, expected) in [
        (
            "config.json",
            "4503db6fc925dc2df52ffd43067e93304b526c1e0c46a9d72ca1ab7c77bba2d3",
        ),
        (
            "model.safetensors",
            "928390b772c95b052c76b27d497ac7e5ba568f4556c11dc439517a38f58bcf53",
        ),
    ] {
        let mut file = std::fs::File::open(root.join(name)).unwrap();
        let mut sha = Sha256::new();
        let mut data = vec![0; 1 << 20];
        loop {
            let n = file.read(&mut data).unwrap();
            if n == 0 {
                break;
            }
            sha.update(&data[..n]);
        }
        assert_eq!(finish(sha), expected);
    }
    let source = ReferenceSafetensors::open(&root).unwrap();
    assert_eq!(source.names().count(), 81);
    assert!(
        source
            .names()
            .all(|n| source.tensor(n).unwrap().stored == StoredType::Bf16)
    );
    source
}

fn control_rows(rows: &[Row], expected: [[f64; 3]; 2]) {
    for (row, want) in [rows.first().unwrap(), rows.last().unwrap()]
        .into_iter()
        .zip(expected)
    {
        let got = [
            row.iter().sum::<f64>(),
            row.iter().map(|x| x * x).sum::<f64>().sqrt(),
            row[1391],
        ];
        for (v, w) in got.into_iter().zip(want) {
            assert!((v - w).abs() < 1e-8 * (1. + w.abs()), "control {v} vs {w}");
        }
    }
}

fn context_rows(source: &ReferenceSafetensors) -> Vec<Row> {
    let fc = source.read("fc.weight", &[WIDTH, WIDTH * 5]).unwrap();
    let norm = source.vector("hidden_norm.weight", WIDTH).unwrap();
    (0..2)
        .map(|p| {
            let features = (0..5)
                .flat_map(|t| {
                    (0..WIDTH).map(move |i| {
                        let digit = (i * (11 + 2 * t) + 73 * t + 29 * p) % 257;
                        (f64::from(digit as u16) - 128.) / 128.
                    })
                })
                .collect::<Row>();
            let mut projected = fc
                .as_chunks::<{ WIDTH * 5 }>()
                .0
                .iter()
                .map(|w| features.iter().zip(w).map(|(x, &y)| x * f64::from(y)).sum())
                .collect::<Row>();
            normalize(&mut projected, &norm);
            projected
        })
        .collect()
}

const SHORTLIST: usize = 32;

/// Each row scores every vocabulary entry. Break ties in token order, then
/// maximize the adjusted score conditional on the actual predecessor.
fn select(source: &ReferenceSafetensors, anchor: usize, rows: &[Row]) -> (Vec<usize>, Vec<usize>) {
    let mut top = vec![Vec::<(usize, f64)>::with_capacity(SHORTLIST + 1); rows.len()];
    vocabulary(
        4,
        12_849_768,
        "6c8d08f29f11bf0f67b9ab23ca9711079cfe15b9bcd2cd811066e351947f836d",
        |id, word| {
            for (x, list) in rows.iter().zip(&mut top) {
                let dot = word.iter().zip(x).map(|(a, b)| a * b).sum::<f64>();
                assert!(dot.is_finite());
                if list.len() < SHORTLIST || list.last().is_some_and(|&(_, v)| v < dot) {
                    let at = list.partition_point(|&(_, v)| v >= dot);
                    list.insert(at, (id, dot));
                    list.truncate(SHORTLIST);
                }
            }
        },
    );
    let factor = source
        .read("candidate_selector.hidden_projection.weight", &[256, WIDTH])
        .unwrap();
    let book = |kind: &str| {
        source
            .read(
                &format!("candidate_selector.{kind}_codebook"),
                &[262144, 256],
            )
            .unwrap()
    };
    let left = book("predecessor");
    let right = book("successor");
    let previous = left.as_chunks::<256>().0;
    let next = right.as_chunks::<256>().0;
    let mut parent = anchor;
    let mut selected = vec![];
    let mut unary = vec![];
    for (state, list) in rows.iter().zip(top) {
        let factors = factor
            .as_chunks::<WIDTH>()
            .0
            .iter()
            .zip(&previous[parent])
            .map(|(w, &f)| {
                state
                    .iter()
                    .zip(w)
                    .map(|(x, &y)| x * f64::from(y))
                    .sum::<f64>()
                    * f64::from(f)
            })
            .collect::<Row>();
        unary.push(list[0].0);
        let mut best = f64::NEG_INFINITY;
        for (id, score) in list {
            let edge = factors
                .iter()
                .zip(&next[id])
                .map(|(x, &y)| x * f64::from(y))
                .sum::<f64>();
            assert!(edge.is_finite());
            if score + edge > best {
                parent = id;
                best = score + edge;
            }
        }
        selected.push(parent);
    }
    (selected, unary)
}

#[test]
#[ignore = "reads the original Nano tables and the tlwu BF16 draft in full"]
fn the_mixer_readout_matches_independent_layers_and_the_conditional_chain() {
    // From evidence/TF-P02-142/nano_tlwu.py, using NumPy float64.
    let source = mixer_source();
    let prefix = context_rows(&source);
    control_rows(
        &prefix,
        [
            [82.350685213106, 61.569095729378, 0.068809592245607],
            [-23.576734027127, 61.617682607445, 0.22516309992512],
        ],
    );
    let anchor = 1043;
    let mut hidden = vec![vec![]; DRAFT_ROWS];
    vocabulary(
        3,
        1_372_164_484,
        "b3f42f3fb5c7bdb98093d5f9671498f423a0e6336fc6d79f918fae898e12ece3",
        |id, row| {
            if id == anchor {
                hidden[0].clone_from(row)
            }
            if id == 999 {
                hidden[1..].fill(row.clone())
            }
        },
    );
    let expected = [
        [
            [46526.029497373, 79699.82685626, 32.877409263377],
            [240916.98853913, 184209.56962375, -3465.5822135378],
        ],
        [
            [35642.646255551, 93243.556798467, -332.92954742698],
            [189995.22134118, 199809.46287341, -3504.5133464278],
        ],
        [
            [61692.310911404, 112253.60188531, 381.08058282504],
            [113059.6143824, 268311.13388127, 2593.4266628782],
        ],
        [
            [11143.69066245, 124841.13294623, 321.02685842823],
            [100915.57243962, 340145.2457524, -3530.325028626],
        ],
        [
            [-12853.408181077, 107725.04991543, 565.91054133334],
            [35298.561424428, 322042.20523224, -3170.2925947011],
        ],
    ];
    for (index, control) in expected.into_iter().enumerate() {
        Layer {
            source: &source,
            readout: Readout::Mixer,
            index,
        }
        .step(&mut hidden, &prefix);
        control_rows(&hidden, control);
    }
    let gain = source.vector("norm.weight", WIDTH).unwrap();
    let masks = &mut hidden[1..];
    for x in masks.iter_mut() {
        normalize(x, &gain)
    }
    control_rows(
        masks,
        [
            [88.122059352767, 96.167731009986, -0.41920541107489],
            [29.027310371095, 94.693921360574, -0.92927378120588],
        ],
    );
    let (path, unary) = select(&source, anchor, masks);
    assert_eq!(
        unary,
        [
            1032, 1032, 1032, 1032, 1912, 1032, 1032, 1032, 1032, 1032, 1032, 1032, 1032, 1032,
            1032
        ]
    );
    assert_eq!(
        path,
        [
            1049, 1047, 1032, 1050, 1097, 1032, 1050, 1097, 1032, 1050, 1097, 5630, 1316, 9443,
            1354
        ]
    );
}
