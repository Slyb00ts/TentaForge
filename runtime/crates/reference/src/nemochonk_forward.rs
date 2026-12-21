// =============================================================================
// File: nemochonk_forward.rs
// Description: Short-context, single-sequence CPU control for the pinned IQ2 target and MTP block.
// Example: cargo test --release -p tenta-reference full_target -- --ignored
// =============================================================================

use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};
use tenta_quant::NumericRegistry;

type Row = Vec<f64>;
type Streams = [Row; 3];
struct Tensor {
    code: u32,
    width: usize,
    rows: usize,
    offset: u64,
    stride: usize,
}
struct Weights {
    file: File,
    registry: NumericRegistry,
    table: BTreeMap<String, Tensor>,
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    for b in bytes {
        write!(out, "{b:02x}").unwrap();
    }
    out
}
impl Weights {
    fn open(
        root: &Path,
        file_name: &str,
        manifest: &str,
        count: usize,
        table_digest: &str,
        model_digest: &str,
    ) -> Self {
        let directory = std::fs::read_to_string(root.join(manifest)).unwrap();
        assert_eq!(hex(&Sha256::digest(directory.as_bytes())), table_digest);
        let table = directory
            .lines()
            .map(|line| {
                let mut f = line.split('\t');
                let name = f.next().unwrap().to_owned();
                let mut next = || f.next().unwrap().parse::<usize>().unwrap();
                (
                    name,
                    Tensor {
                        code: next() as u32,
                        width: next(),
                        rows: next(),
                        offset: next() as u64,
                        stride: next(),
                    },
                )
            })
            .collect::<BTreeMap<_, _>>();
        assert_eq!(table.len(), count);
        let mut file = File::open(root.join(file_name)).unwrap();
        let mut hash = Sha256::new();
        let mut buffer = vec![0; 1 << 20];
        loop {
            let n = file.read(&mut buffer).unwrap();
            if n == 0 {
                break;
            }
            hash.update(&buffer[..n]);
        }
        assert_eq!(hex(&hash.finalize()), model_digest);
        Self {
            file,
            table,
            registry: NumericRegistry::with_standard_formats().unwrap(),
        }
    }
    fn rows(&self, name: &str, start: usize, n: usize) -> Vec<f32> {
        let t = &self.table[name];
        assert!(start + n <= t.rows && n * t.width <= 4096 * 3072);
        let mut f = &self.file;
        f.seek(SeekFrom::Start(t.offset + (start * t.stride) as u64))
            .unwrap();
        let mut raw = vec![0; t.stride * n];
        f.read_exact(&mut raw).unwrap();
        let mut out = vec![0.; n * t.width];
        let decode = |src: &[u8], dst: &mut [f32]| {
            super::decode_weight_row(&self.registry, t.code, src, dst).unwrap()
        };
        if out.len() < 131072 {
            decode(&raw, &mut out);
        } else {
            std::thread::scope(|scope| {
                let step = n.div_ceil(8);
                for (src, dst) in raw
                    .chunks(step * t.stride)
                    .zip(out.chunks_mut(step * t.width))
                {
                    scope.spawn(move || decode(src, dst));
                }
            });
        }
        out
    }
    fn vector(&self, name: &str) -> Row {
        self.rows(name, 0, self.table[name].rows)
            .into_iter()
            .map(f64::from)
            .collect()
    }
    fn matrix(&self, name: &str, x: &[f64], expert: Option<usize>) -> Row {
        let t = &self.table[name];
        assert_eq!(x.len(), t.width);
        let n = if expert.is_some() {
            t.rows / 512
        } else {
            t.rows
        };
        let step = (4096 * 3072 / t.width).min(4096);
        let mut y = Vec::with_capacity(n);
        for start in (0..n).step_by(step) {
            let w = self.rows(name, expert.unwrap_or(0) * n + start, step.min(n - start));
            y.extend(w.chunks_exact(t.width).map(|row| {
                row.iter()
                    .zip(x)
                    .map(|(&a, b)| f64::from(a) * b)
                    .sum::<f64>()
            }));
        }
        y
    }
}
fn rms(x: &mut [f64], gain: &[f64]) {
    assert_eq!(x.len(), gain.len());
    let denom = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + 1e-5).sqrt();
    for (a, b) in x.iter_mut().zip(gain) {
        *a = *a / denom * b;
    }
}
fn read(streams: &Streams, weights: &[f64], gain: &[f64]) -> Row {
    let mut x = (0..3072)
        .map(|i| (0..3).map(|j| streams[j][i] * weights[j]).sum())
        .collect::<Row>();
    rms(&mut x, gain);
    x
}
fn write(streams: &Streams, mix: &[f64], gain: &[f64], update: &[f64]) -> Streams {
    std::array::from_fn(|o| {
        update
            .iter()
            .enumerate()
            .map(|(i, x)| (0..3).map(|j| mix[3 * o + j] * streams[j][i]).sum::<f64>() + gain[o] * x)
            .collect()
    })
}
#[derive(Default)]
struct State {
    history: Vec<Row>,
    heads: Vec<[[f64; 128]; 64]>,
    kv: Vec<(Row, Row)>,
}
struct Layer<'a> {
    w: &'a Weights,
    id: usize,
}
fn sigmoid(v: f64) -> f64 {
    1. / (1. + (-v).exp())
}
impl Layer<'_> {
    fn vec(&self, key: &str) -> Row {
        self.w.vector(&format!("blk.{}.{key}", self.id))
    }
    fn mat(&self, key: &str, x: &[f64]) -> Row {
        self.w
            .matrix(&format!("blk.{}.{key}.weight", self.id), x, None)
    }
    fn attention(&self, state: &mut State, x: &[f64]) -> Row {
        let q = self.mat("attn_q", x);
        let k = self.mat("attn_k", x);
        let v = self.mat("attn_v", x);
        let mut out = Vec::new();
        if q.len() == 4096 {
            // Every key is visible below the global sparse selection limit.
            state.kv.push((k, v));
            assert!(state.kv.len() <= 2048);
            for head in q.as_chunks::<256>().0 {
                let mut scores = state
                    .kv
                    .iter()
                    .map(|(k, _)| head.iter().zip(k).map(|(a, b)| a * b).sum::<f64>() / 16.)
                    .collect::<Row>();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                for s in &mut scores {
                    *s = (*s - max).exp();
                }
                let sum = scores.iter().sum::<f64>();
                out.extend((0..256).map(|j| {
                    state
                        .kv
                        .iter()
                        .zip(&scores)
                        .map(|((_, v), p)| v[j] * p / sum)
                        .sum::<f64>()
                }));
            }
        } else {
            state.history.push([q, k, v].concat());
            let conv = self.vec("ssm_conv1d.weight");
            let mixed = conv
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let z = c
                        .iter()
                        .rev()
                        .zip(state.history.iter().rev())
                        .map(|(a, r)| a * r[i])
                        .sum::<f64>();
                    z * sigmoid(z)
                })
                .collect::<Row>();
            if state.history.len() == 4 {
                state.history.remove(0);
            }
            let unit = |off: usize| {
                let row = &mixed[off..off + 128];
                let d = (row.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
                std::array::from_fn(|i| row[i] / d)
            };
            let beta = self.mat("ssm_beta", x);
            let alpha = self.mat("ssm_alpha", x);
            let bias = self.vec("ssm_dt.bias");
            let decay = self.vec("ssm_a.weight");
            let gate = self.mat("attn_gate", x);
            let norm = self.vec("ssm_norm.weight");
            state.heads.resize(24, [[0.; 128]; 64]);
            for h in 0..24 {
                let keys = std::array::from_fn(|r| unit(3072 + 128 * (24 * r + h)));
                let values = std::array::from_fn(|r| {
                    std::array::from_fn(|j| mixed[12288 + 64 * (24 * r + h) + j])
                });
                let rates = std::array::from_fn(|r| sigmoid(beta[24 * r + h]));
                let z = alpha[h] + bias[h];
                let g = decay[h] * (z.max(0.) + (-z.abs()).exp().ln_1p());
                let mut y = super::delta_step(
                    &mut state.heads[h],
                    &unit(128 * h),
                    &keys,
                    &values,
                    g,
                    rates,
                );
                for (i, t) in y.iter_mut().enumerate() {
                    let a = gate[h * 64 + i];
                    *t *= a * sigmoid(a);
                }
                rms(&mut y, &norm[h * 64..h * 64 + 64]);
                out.extend(y);
            }
        }
        self.mat("attn_output", &out)
    }
    fn ff(&self, x: &[f64], suffix: &str, expert: Option<usize>) -> Row {
        let project = |dir: &str, a: &[f64]| {
            self.w.matrix(
                &format!("blk.{}.ffn_{dir}{suffix}.weight", self.id),
                a,
                expert,
            )
        };
        let mut up = project("up", x);
        for a in &mut up {
            *a = (16. * (*a / 16.).tanh()).max(0.).powi(2);
        }
        project("down", &up)
    }
    fn experts(&self, x: &[f64], shortcut: &[f64]) -> Row {
        let gate = self
            .mat("ffn_gate_inp", shortcut)
            .into_iter()
            .map(sigmoid)
            .collect::<Row>();
        let bias = self.vec("exp_probs_b.bias");
        let mut order = (0..512).collect::<Vec<_>>();
        order.sort_by(|&a, &b| (gate[b] + bias[b]).total_cmp(&(gate[a] + bias[a])));
        order.truncate(10);
        let sum = order
            .iter()
            .map(|&i| gate[i])
            .sum::<f64>()
            .max(6.103515625e-5);
        let latent = self.mat("ffn_latent_down", shortcut);
        let mut routed = vec![0.; 768];
        for i in order {
            let out = self.ff(&latent, "_exps", Some(i));
            for (dst, v) in routed.iter_mut().zip(out) {
                *dst += v * gate[i] * f64::from(3.16f32) / sum;
            }
        }
        rms(&mut routed, &self.vec("ffn_routed_norm.weight"));
        let mut shared = self.ff(x, "_shexp", None);
        for (dst, v) in shared.iter_mut().zip(self.mat("ffn_latent_up", &routed)) {
            *dst += v;
        }
        shared
    }
    fn step(&self, streams: Streams, state: &mut State) -> Streams {
        let input = read(
            &streams,
            &self.vec("hc_attn_read.weight"),
            &self.vec("attn_norm.weight"),
        );
        let shortcut = self
            .w
            .table
            .contains_key(&format!("blk.{}.hc_moe_read.weight", self.id))
            .then(|| {
                read(
                    &streams,
                    &self.vec("hc_moe_read.weight"),
                    &self.vec("ffn_pre_exp_norm.weight"),
                )
            });
        let a = self.attention(state, &input);
        let streams = write(
            &streams,
            &self.vec("hc_attn_mix.weight"),
            &self.vec("hc_attn_write.weight"),
            &a,
        );
        if !self
            .w
            .table
            .contains_key(&format!("blk.{}.ffn_norm.weight", self.id))
        {
            return streams;
        }
        let x = read(
            &streams,
            &self.vec("hc_ffn_read.weight"),
            &self.vec("ffn_norm.weight"),
        );
        let y = match shortcut {
            Some(s) => self.experts(&x, &s),
            None => self.ff(&x, "", None),
        };
        write(
            &streams,
            &self.vec("hc_ffn_mix.weight"),
            &self.vec("hc_ffn_write.weight"),
            &y,
        )
    }
}
fn compare(token: usize, actual: &[f64], control: &[f64]) {
    assert_eq!(actual.len(), 262144);
    assert_eq!(actual.len(), control.len());
    assert!(actual.iter().chain(control).all(|x| x.is_finite()));
    let top = |values: &[f64]| {
        let mut order = (0..values.len()).collect::<Vec<_>>();
        order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
        order.truncate(5);
        order
    };
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let cosine = dot(actual, control) / (dot(actual, actual) * dot(control, control)).sqrt();
    let rmse = (actual
        .iter()
        .zip(control)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        / actual.len() as f64)
        .sqrt();
    let a = top(actual);
    let b = top(control);
    eprintln!(
        "token={token} reference={:?} control={:?} cosine={cosine:.8} rmse={rmse:.8}",
        a, b
    );
    // Diagnostic similarity only. This does not certify greedy equality.
    assert!(cosine >= 0.95 && a.contains(&b[0]) && b.contains(&a[0]));
}
#[test]
#[ignore = "reads the complete pinned Nano IQ2 model and external CPU logits"]
fn full_target() {
    let root = Path::new(tenta_test_models::path("whole"));
    let raw = std::fs::read(root.join("hello.bin")).unwrap();
    assert_eq!(raw.len(), 2 * 262144 * 4);
    assert_eq!(
        hex(&Sha256::digest(&raw)),
        "5c498cc499c21f34942b6814ae701c63438b0362c9d26025f6684f1651b17d9e"
    );
    let w = Weights::open(
        root,
        "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf",
        "weights.tsv",
        1048,
        "4f71ebe1bfae2c7942dfb4fb904b376487a9e3be8420d7a2db7c97f86e0a513b",
        "72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839",
    );
    let mut states = std::iter::repeat_with(State::default)
        .take(40)
        .collect::<Vec<_>>();
    for (pos, token) in [1, 35909].into_iter().enumerate() {
        let emb = w
            .rows("token_embd.weight", token, 1)
            .into_iter()
            .map(f64::from)
            .collect::<Row>();
        let mut streams = std::array::from_fn(|_| emb.clone());
        for (id, state) in states.iter_mut().enumerate() {
            streams = Layer { w: &w, id }.step(streams, state);
            assert!(streams.iter().flatten().all(|v| v.is_finite()));
            eprintln!("token={token} layer={id}");
        }
        let output = read(
            &streams,
            &w.vector("hc_head_read.weight"),
            &w.vector("output_norm.weight"),
        );
        let logits = w.matrix("output.weight", &output, None);

        let control = raw
            .as_chunks::<4>()
            .0
            .iter()
            .skip(pos * 262144)
            .take(262144)
            .map(|x| f64::from(f32::from_le_bytes(*x)))
            .collect::<Row>();
        compare(token, &logits, &control);
    }
}

#[test]
#[ignore = "reads the complete pinned Nano MTP sidecar and NumPy trajectory"]
fn three_mtp_proposals() {
    let root = Path::new(tenta_test_models::path("whole"));
    let w = Weights::open(
        root,
        "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
        "mtp.tsv",
        29,
        "20cb525cae2cbb7ae2e1668198e221cdae5093a4b7ba76e8af6f51c273d40db0",
        "36ce093d088dd22895b633231b15a126de621ebe18b4b9d68d5d222734b51b19",
    );
    let l = Layer { w: &w, id: 40 };
    let mut state = State::default();
    let mut token = 35909;
    let mut h = (0..3072)
        .map(|i| f64::from(i % 97 - 48) / 64.)
        .collect::<Row>();
    let bytes = std::fs::read(root.join("mtp.bin")).unwrap();
    assert_eq!(bytes.len(), 3 * (3072 + 262144) * 8);
    let mut expected = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b));
    for winner in [1058, 1268, 6330] {
        let mut e = w
            .rows("token_embd.weight", token, 1)
            .into_iter()
            .map(f64::from)
            .collect::<Row>();
        rms(&mut e, &l.vec("nextn.enorm.weight"));
        rms(&mut h, &l.vec("nextn.hnorm.weight"));
        e.extend(h);
        let mut x = l.mat("nextn.eh_proj", &e);
        let mut input = x.clone();
        rms(&mut input, &l.vec("attn_norm.weight"));
        let mut residual = l.attention(&mut state, &input);
        for (a, b) in residual.iter_mut().zip(&x) {
            *a += b;
        }
        let mut shared = residual.clone();
        rms(&mut shared, &l.vec("ffn_norm.weight"));
        rms(&mut x, &l.vec("ffn_pre_exp_norm.weight"));
        h = l.experts(&shared, &x);
        for (a, b) in h.iter_mut().zip(residual) {
            *a += b;
        }
        rms(&mut h, &l.vec("nextn.shared_head_norm.weight"));
        let logits = w.matrix("output.weight", &h, None);
        token = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(token, winner);
        let mut max = 0f64;
        for value in h.iter().chain(&logits) {
            let error = (value - expected.next().unwrap()).abs();
            assert!(error < 1e-9);
            max = max.max(error);
        }
        eprintln!("MTP proposal {token} maximum absolute error {max:e}");
    }
    assert_eq!(expected.next(), None);
}

// Eight patches in raster order, two columns by four rows.
fn rotary(rows: &mut [Row]) {
    for (i, row) in rows.iter_mut().enumerate() {
        for head in row.as_chunks_mut::<128>().0 {
            for (pair, xy) in head.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let axis = pair / 32;
                let position = [i / 2, i % 2][axis];
                let theta =
                    position as f64 * 10000f64.powf(-((2 * (pair % 32) + axis) as f64) / 64.);
                let (s, c) = theta.sin_cos();
                let [x, y] = *xy;
                *xy = [x * c - y * s, x * s + y * c];
            }
        }
    }
}
fn image_attention(mut q: Vec<Row>, mut k: Vec<Row>, v: Vec<Row>) -> Vec<Row> {
    rotary(&mut q);
    rotary(&mut k);
    let mut result = vec![vec![0.; 2048]; 8];
    for (row, dst) in q.iter().zip(&mut result) {
        for base in (0..2048).step_by(128) {
            let mut scores = k
                .iter()
                .map(|key| (base..base + 128).map(|d| row[d] * key[d]).sum::<f64>() / 128f64.sqrt())
                .collect::<Row>();
            let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for p in &mut scores {
                *p = (*p - m).exp();
            }
            let sum = scores.iter().sum::<f64>();
            for (p, value) in scores.iter().zip(&v) {
                for d in base..base + 128 {
                    dst[d] += p / sum * value[d];
                }
            }
        }
    }
    result
}
fn image_project(w: &Weights, key: &str, x: &[Row]) -> Vec<Row> {
    let t = &w.table[key];
    let weights = w.rows(key, 0, t.rows);
    x.iter()
        .map(|row| {
            assert_eq!(row.len(), t.width);
            weights
                .chunks_exact(t.width)
                .map(|r| r.iter().zip(row).map(|(&a, b)| f64::from(a) * b).sum())
                .collect()
        })
        .collect()
}
fn add_rows(x: &mut [Row], y: Vec<Row>) {
    for (a, b) in x.iter_mut().zip(y) {
        for (u, v) in a.iter_mut().zip(b) {
            *u += v;
        }
    }
}
#[test]
#[ignore = "reads the full ggml-org image projector and NumPy tower trajectory"]
fn aligned_rgb() {
    let root = Path::new(tenta_test_models::path("whole"));
    let w = Weights::open(
        root,
        "mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
        "vision.tsv",
        277,
        "dd3f7f57dca242c41c475602e298008736497615255855f84822dded4c851c21",
        "8684b6ce25ab0206fb4fdcf61d491ad9ae9d685c5f0282b580aee67778061345",
    );
    let data = std::fs::read(root.join("vision.bin")).unwrap();
    assert_eq!(data.len(), 8 * (30 * 8 * 2048 + 3 * 3072));
    let mut expected = data
        .as_chunks::<8>()
        .0
        .iter()
        .map(|x| f64::from_le_bytes(*x));
    let mean = [0x3ef6813a, 0x3eea685e, 0x3ed100ff].map(f32::from_bits);
    let std = [0x3e8989d0, 0x3e85c974, 0x3e8d32a8].map(f32::from_bits);
    let mut patches = vec![Vec::new(); 8];
    for (p, row) in patches.iter_mut().enumerate() {
        for c in 0..3 {
            for y in 0..14 {
                for x in 0..14 {
                    let index = ((p / 2 * 14 + y) * 28 + p % 2 * 14 + x) * 3 + c;
                    row.push(
                        ((index * 37 % 251) as f64 / 255. - f64::from(mean[c])) / f64::from(std[c]),
                    );
                }
            }
        }
    }
    let mut rows = image_project(&w, "v.patch_embd.weight", &patches);
    let pre = w.vector("v.pre_ln.weight");
    for row in &mut rows {
        rms(row, &pre);
    }
    let mut max = 0f64;
    for id in 0..30 {
        let key = |s: &str| format!("v.blk.{id}.{s}.weight");
        let project = |s: &str, x: &[Row]| image_project(&w, &key(s), x);
        let norm = |s: &str, x: &[Row]| {
            let gain = w.vector(&key(s));
            let mut z = x.to_vec();
            for row in &mut z {
                rms(row, &gain);
            }
            z
        };
        let z = norm("ln1", &rows);
        let attended = image_attention(
            project("attn_q", &z),
            project("attn_k", &z),
            project("attn_v", &z),
        );
        add_rows(&mut rows, project("attn_out", &attended));
        let z = norm("ln2", &rows);
        let mut hidden = project("ffn_up", &z);
        for (a, b) in hidden
            .iter_mut()
            .flatten()
            .zip(project("ffn_gate", &z).into_iter().flatten())
        {
            *a *= b * sigmoid(b);
        }
        add_rows(&mut rows, project("ffn_down", &hidden));
        for a in rows.iter().flatten() {
            let error = (a - expected.next().unwrap()).abs();
            assert!(error < 1e-8, "layer {id} error {error}");
            max = max.max(error);
        }
    }
    let f32s = |name: &str| {
        w.vector(name)
            .into_iter()
            .map(|v| v as f32)
            .collect::<Vec<_>>()
    };
    let mut merger = w.rows("mm.patch_merger.weight", 0, 1024);
    merger.extend(w.rows("mm.patch_merger.weight", 1024, 1024));
    let projection = super::sidecars::vision_projection(
        &rows.iter().flatten().map(|&v| v as f32).collect::<Vec<_>>(),
        2,
        &f32s("mm.input_norm.weight"),
        &merger,
        &f32s("mm.1.weight"),
        &f32s("mm.2.weight"),
        &f32s("v.token_embd.img_break"),
    )
    .unwrap();
    assert_eq!(projection.len(), 3 * 3072);
    let mut bridge_error = 0f64;
    for a in projection {
        let error = (a - expected.next().unwrap()).abs();
        assert!(error < 1e-8, "bridge error {error}");
        bridge_error = bridge_error.max(error);
    }
    assert_eq!(expected.next(), None);
    eprintln!("maximum error tower {max:e} bridge {bridge_error:e}");
}
