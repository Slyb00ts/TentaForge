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

struct Layer<'a> {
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
fn filter(rows: &[Row], base: &[f32], coeff: &[Row], side: usize) -> Vec<Row> {
    (0..rows.len())
        .map(|t| {
            let mut y = vec![0.; WIDTH];
            for lag in 0..=t.min(3) {
                let kernel = side * 4 + lag;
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
        // The entire prefix and block fit inside every sliding layer's window.
        assert!(prefix.len() + rows.len() <= 4096);
        let all = [prefix, rows].concat();
        let mut queries = self.product("self_attn.q_proj.weight", rows, WIDTH);
        let mut keys = self.product("self_attn.k_proj.weight", &all, 8 * HEAD);
        let values = self.product("self_attn.v_proj.weight", &all, 8 * HEAD);
        for (matrix, start, name) in [(&mut queries, prefix.len(), "q"), (&mut keys, 0, "k")] {
            let gain = self.weight(&format!("self_attn.{name}_norm.weight"), &[HEAD]);
            for (i, row) in matrix.iter_mut().enumerate() {
                for head in row.as_chunks_mut::<HEAD>().0 {
                    normalize(head, &gain);
                    if self.index < 4 {
                        rotate(head, start + i);
                    }
                }
            }
        }
        let mut output = vec![vec![0.; WIDTH]; rows.len()];
        for (query, out) in queries.iter().zip(&mut output) {
            for (h, q) in query.as_chunks::<HEAD>().0.iter().enumerate() {
                let col = h / 3 * HEAD;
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
                for (s, v) in scores.iter().zip(&values) {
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
            let base = self.weight(&format!("{kind}_conv.base_kernel"), &[2, 4, WIDTH]);
            let coeff = self.product(
                &format!("{kind}_conv.kernel_projection.weight"),
                &rows,
                1536,
            );
            let x = filter(&rows, &base, &coeff, 0);
            let update = if kind == "attention" {
                self.attention(&x, prefix)
            } else {
                let gates = self.product("mlp.gate_proj.weight", &x, 12288);
                let mut up = self.product("mlp.up_proj.weight", &x, 12288);
                for (v, g) in up.iter_mut().flatten().zip(gates.iter().flatten()) {
                    *v *= g / (1. + (-g).exp());
                }
                self.product("mlp.down_proj.weight", &up, WIDTH)
            };
            for (v, delta) in hidden
                .iter_mut()
                .flatten()
                .zip(filter(&update, &base, &coeff, 1).into_iter().flatten())
            {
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
