// =============================================================================
// File: nemochonk_forward.rs
// Description: Single-sequence CPU control for the pinned Nano targets and MTP block.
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
    member: usize,
    code: u32,
    width: usize,
    rows: usize,
    offset: u64,
    stride: usize,
}
struct Weights {
    files: Vec<File>,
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
        Self::open_set(
            root,
            &[(file_name, model_digest)],
            manifest,
            count,
            table_digest,
        )
    }

    fn open_set(
        root: &Path,
        sources: &[(&str, &str)],
        manifest: &str,
        count: usize,
        table_digest: &str,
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
                        member: if sources.len() == 1 { 0 } else { next() },
                    },
                )
            })
            .collect::<BTreeMap<_, _>>();
        assert_eq!(table.len(), count);
        let files = sources
            .iter()
            .map(|&(file_name, model_digest)| {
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
                file
            })
            .collect::<Vec<_>>();
        for entry in table.values() {
            let len = files[entry.member].metadata().unwrap().len();
            assert!(entry.offset + (entry.rows * entry.stride) as u64 <= len);
        }
        Self {
            files,
            table,
            registry: NumericRegistry::with_standard_formats().unwrap(),
        }
    }
    fn rows(&self, name: &str, start: usize, n: usize) -> Vec<f32> {
        let t = &self.table[name];
        assert!(start + n <= t.rows && n * t.width <= 4096 * 3072);
        let mut f = &self.files[t.member];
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
// Diagnostic storage round trips only. The arithmetic around them stays
// widened. No backend preference or admission is inferred from this test.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
enum ProbeCache {
    #[default]
    Wide,
    Unit,
    PerRow,
    MtpHalf,
}

impl ProbeCache {
    fn round(self, row: &mut [f64], index: bool) {
        use tenta_numerics::nvfp4::{e4m3_byte, e4m3_value};
        if self == Self::Wide {
            return;
        }
        let peak = row.iter().map(|x| (*x as f32).abs()).fold(0f32, f32::max);
        let scale = if self == Self::PerRow && peak > 0. {
            peak / 448.
        } else {
            1.
        };
        assert!(scale > 0. && scale.is_finite());
        for v in row {
            let input = *v as f32;
            assert!(input.is_finite());
            let rounded = if self == Self::MtpHalf && !index {
                crate::q8::f16_to_f32(crate::q8::f32_to_f16(input))
            } else {
                let code = e4m3_byte(input.abs() / scale) | u8::from(input.is_sign_negative()) << 7;
                e4m3_value(code) * scale
            };
            assert!(rounded.is_finite());
            *v = f64::from(rounded);
        }
    }
}

#[derive(Default)]
struct State {
    cache: ProbeCache,
    history: Vec<Row>,
    heads: Vec<[[f64; 128]; 64]>,
    kv: Vec<(Row, Row, [f64; 128])>,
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
    fn index_norm(&self, role: &str, x: &[f64]) -> Row {
        let mean = x.iter().sum::<f64>() / x.len() as f64;
        let var = x.iter().map(|a| (a - mean).powi(2)).sum::<f64>() / x.len() as f64;
        let gain = self.vec(&format!("indexer.{role}_norm.weight"));
        let bias = self.vec(&format!("indexer.{role}_norm.bias"));
        assert_eq!((gain.len(), bias.len()), (x.len(), x.len()));
        x.iter()
            .zip(gain)
            .zip(bias)
            .map(|((&a, g), b)| (a - mean) / (var + 1e-6).sqrt() * g + b)
            .collect()
    }
    fn sparse_rows(&self, state: &State, x: &[f64]) -> Vec<usize> {
        if state.kv.len() <= 2048 {
            return (0..state.kv.len()).collect();
        }
        let query = self.mat("indexer.attn_q_b", &self.index_norm("q", x));
        let (heads, tail) = query.as_chunks::<128>();
        assert!(tail.is_empty());
        let heads = heads.try_into().unwrap();
        let weights = self.mat("indexer.proj", x).try_into().unwrap();
        let scores = state
            .kv
            .iter()
            .map(|(_, _, key)| super::index_score(heads, key, weights).unwrap())
            .collect::<Row>();
        super::sparse_positions(&[&scores], state.kv.len()).unwrap()
    }
    fn attention(&self, state: &mut State, x: &[f64]) -> Row {
        let q = self.mat("attn_q", x);
        let k = self.mat("attn_k", x);
        let v = self.mat("attn_v", x);
        let mut out = Vec::new();
        if q.len() == 4096 {
            // Rollback drops the index and its K/V pair together.
            let mut index = self.index_norm("k", &self.mat("indexer.attn_k", x));
            let (mut k, mut v) = (k, v);
            let packed_input: [f32; 640] = k
                .iter()
                .chain(&v)
                .chain(&index)
                .map(|&x| x as f32)
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            state.cache.round(&mut k, false);
            state.cache.round(&mut v, false);
            state.cache.round(&mut index, true);
            use tenta_numerics::nano_cache::{mtp_row, read_mtp, read_target, target_row};
            let restored = match state.cache {
                ProbeCache::Unit => Some(read_target(&target_row(&packed_input).unwrap()).unwrap()),
                ProbeCache::MtpHalf => Some(read_mtp(&mtp_row(&packed_input).unwrap()).unwrap()),
                _ => None,
            };
            if let Some(restored) = restored {
                let mut host = k.iter_mut().chain(&mut v).chain(&mut index);
                for value in restored {
                    let expected = host.next().unwrap();
                    assert_eq!(expected.to_bits(), f64::from(value).to_bits());
                    *expected = f64::from(value);
                }
                assert!(host.next().is_none());
            }
            state.kv.push((k, v, index.try_into().unwrap()));
            let selected = self.sparse_rows(state, x);
            for head in q.as_chunks::<256>().0 {
                let mut scores = selected
                    .iter()
                    .map(|&i| {
                        head.iter()
                            .zip(&state.kv[i].0)
                            .map(|(a, b)| a * b)
                            .sum::<f64>()
                            / 16.
                    })
                    .collect::<Row>();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                for s in &mut scores {
                    *s = (*s - max).exp();
                }
                let sum = scores.iter().sum::<f64>();
                out.extend((0..256).map(|j| {
                    selected
                        .iter()
                        .zip(&scores)
                        .map(|(&i, p)| state.kv[i].1[j] * p / sum)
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
            // A value that is no number stays none: `max` alone would answer the other operand.
            if !a.is_nan() {
                *a = (16. * (*a / 16.).tanh()).max(0.).powi(2);
            }
        }
        project("down", &up)
    }
    fn experts(&self, x: &[f64], shortcut: &[f64], route: Option<&[usize; 10]>) -> Row {
        let gate = self
            .mat("ffn_gate_inp", shortcut)
            .into_iter()
            .map(sigmoid)
            .collect::<Row>();
        let bias = self.vec("exp_probs_b.bias");
        let mut order = (0..512).collect::<Vec<_>>();
        order.sort_by(|&a, &b| (gate[b] + bias[b]).total_cmp(&(gate[a] + bias[a])));
        order.truncate(10);
        if let Some(ids) = route {
            order.copy_from_slice(ids);
        }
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
        self.step_with_route(streams, state, None)
    }
    fn step_with_route(
        &self,
        streams: Streams,
        state: &mut State,
        route: Option<&[usize; 10]>,
    ) -> Streams {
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
            Some(s) => self.experts(&x, &s, route),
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
fn target_step(w: &Weights, states: &mut [State], token: usize) -> (Row, Row) {
    assert_eq!(states.len(), 40);
    let emb = w
        .rows("token_embd.weight", token, 1)
        .into_iter()
        .map(f64::from)
        .collect::<Row>();
    let output = target_embedding(w, states, &emb);
    (w.matrix("output.weight", &output, None), output)
}
fn target_embedding(w: &Weights, states: &mut [State], emb: &[f64]) -> Row {
    assert_eq!((states.len(), emb.len()), (40, 3072));
    let mut streams = std::array::from_fn(|_| emb.to_vec());
    for (id, state) in states.iter_mut().enumerate() {
        streams = Layer { w, id }.step(streams, state);
        assert!(streams.iter().flatten().all(|v| v.is_finite()));
    }
    read(
        &streams,
        &w.vector("hc_head_read.weight"),
        &w.vector("output_norm.weight"),
    )
}

fn compare(token: usize, actual: &[f64], control: &[f64]) -> (usize, usize) {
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
    (a[0], b[0])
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
    let w = iq2_weights(root);
    let mut states = std::iter::repeat_with(State::default)
        .take(40)
        .collect::<Vec<_>>();
    for (pos, token) in [1, 35909].into_iter().enumerate() {
        let (logits, _) = target_step(&w, &mut states, token);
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
#[ignore = "reads both pinned Nano UD-Q4_K_XL members and external CPU logits"]
fn split_target() {
    let root = Path::new(tenta_test_models::path("whole"));
    let w = split_weights(root);
    let mtp = mtp_weights(root);
    for (case, prompt, digest, expected_prefix, draft) in [
        (
            "split",
            35909,
            "2123333e39b0fce2f915d5f08fc2c06fcd6c7791704e5bb1b6bf31340a61ba8c",
            0,
            [1058, 67951, 1033],
        ),
        (
            "url",
            4559,
            "9a00341b98048bac07295ce11b7685d95d16d269f5c04a279a282ca877770ae4",
            2,
            [4514, 1046, 3103],
        ),
    ] {
        let mut raw = std::fs::read(root.join(format!("{case}.bin"))).unwrap();
        assert_eq!(hex(&Sha256::digest(&raw)), digest);
        let (shared, shared_prefix) = external_draft(root, &mtp, case, prompt, &raw);
        if prompt == 35909 {
            // The first mismatch is pinned below. Only compare the next row
            // against a fresh external replay of the actual Rust history.
            let branch = std::fs::read(root.join("branch.bin")).unwrap();
            assert_eq!(
                hex(&Sha256::digest(&branch)),
                "bc7bc1d7bfb5e491012b5f14df123afa9ff17e03c289e30824502740ec4e6188"
            );
            assert_eq!(branch[..4 * ROW_BYTES], raw[..4 * ROW_BYTES]);
            raw = branch;
        }
        let (generated, hidden) = continuation(&w, prompt, &raw);
        let (proposals, accepted) = check_target_draft(&mtp, prompt, &generated, &hidden, None);
        assert_eq!(accepted, expected_prefix);
        eprintln!("native={proposals:?} shared={shared:?}");
        assert_eq!(shared, draft);
        assert_eq!(shared_prefix, expected_prefix);
    }
}

fn external_draft(
    root: &Path,
    mtp: &Weights,
    case: &str,
    prompt: usize,
    raw: &[u8],
) -> (Vec<usize>, usize) {
    assert_eq!(raw.len(), 5 * ROW_BYTES);
    // Preserve the external greedy history before loading any forced replay.
    let mut external_ids = Vec::new();
    let mut external_hidden = Vec::new();
    for (i, row) in raw.as_chunks::<ROW_BYTES>().0.iter().enumerate() {
        let values = row
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f64::from(f32::from_le_bytes(*x)))
            .collect::<Row>();
        let (scores, hidden) = values.split_at(262144);
        assert!(values.iter().all(|v| v.is_finite()));
        if i != 0 {
            external_ids.push(argmax(scores));
        }
        external_hidden.push(hidden.to_vec());
    }
    let numpy = std::fs::read(root.join(format!("{case}-mtp.bin"))).unwrap();
    assert_eq!(numpy.len(), 3 * ROW_BYTES * 2);
    check_target_draft(mtp, prompt, &external_ids, &external_hidden, Some(&numpy))
}

const ROW_BYTES: usize = (262144 + 3072) * 4;
fn continuation(w: &Weights, prompt: usize, raw: &[u8]) -> (Vec<usize>, Vec<Row>) {
    assert_eq!(raw.len(), 5 * ROW_BYTES);
    let mut states = std::array::from_fn::<_, 40, _>(|_| State::default());
    let mut token = 1;
    let mut generated = Vec::new();
    let mut hidden = Vec::new();
    for (pos, row) in raw.as_chunks::<ROW_BYTES>().0.iter().enumerate() {
        let (actual, readout) = target_step(w, &mut states, token);

        let control = row
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f64::from(f32::from_le_bytes(*x)))
            .collect::<Row>();
        let (scores, external) = control.split_at(262144);
        let (winner, expected) = compare(token, &actual, scores);
        assert!(external.iter().all(|v| v.is_finite()));
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let similarity =
            dot(&readout, external) / (dot(&readout, &readout) * dot(external, external)).sqrt();
        eprintln!("token={token} readout_cosine={similarity:.8}");
        assert!(similarity >= 0.95);
        hidden.push(readout);
        if pos == 0 {
            token = prompt;
        } else {
            if (prompt, pos) == (35909, 3) {
                // Characterize the unresolved reversal, never count it as parity.
                assert_eq!((winner, expected), (4218, 27983));
                eprintln!(
                    "divergence rust_gap={} external_gap={}",
                    actual[winner] - actual[expected],
                    scores[expected] - scores[winner]
                );
            } else {
                assert_eq!(winner, expected, "greedy disagreement at position {pos}");
            }
            generated.push(winner);
            token = winner;
        }
    }
    eprintln!("generated={generated:?}");
    (generated, hidden)
}

fn mtp_weights(root: &Path) -> Weights {
    Weights::open(
        root,
        "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
        "mtp.tsv",
        29,
        "20cb525cae2cbb7ae2e1668198e221cdae5093a4b7ba76e8af6f51c273d40db0",
        "36ce093d088dd22895b633231b15a126de621ebe18b4b9d68d5d222734b51b19",
    )
}

fn mtp_step(w: &Weights, state: &mut State, token: usize, mut h: Row) -> Row {
    let l = Layer { w, id: 40 };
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
    let mut residual = l.attention(state, &input);
    for (a, b) in residual.iter_mut().zip(&x) {
        *a += b;
    }
    let mut shared = residual.clone();
    rms(&mut shared, &l.vec("ffn_norm.weight"));
    rms(&mut x, &l.vec("ffn_pre_exp_norm.weight"));
    h = l.experts(&shared, &x, None);
    for (a, b) in h.iter_mut().zip(residual) {
        *a += b;
    }
    rms(&mut h, &l.vec("nextn.shared_head_norm.weight"));

    assert!(h.iter().all(|v| v.is_finite()));
    h
}

fn argmax(logits: &[f64]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
        .unwrap()
        .0
}

// Grow a disposable proposal branch. The committed KV cache must use the
// preceding target hidden row even when a speculative token was accepted.
fn check_target_draft(
    w: &Weights,
    prompt: usize,
    generated: &[usize],
    hidden: &[Row],
    numpy: Option<&[u8]>,
) -> (Vec<usize>, usize) {
    let mut max_error = 0f64;
    let mut state = State::default();
    let mut prefix = vec![1, prompt];
    prefix.extend_from_slice(&generated[..3]);
    assert_eq!(prefix.len(), hidden.len());
    let mut previous = vec![0.; 3072];
    for (&token, row) in prefix[..2].iter().zip(hidden) {
        mtp_step(w, &mut state, token, previous);
        previous = row.clone();
    }
    let mut token = generated[0];
    let mut proposals = Vec::new();
    for step in 0..3 {
        previous = mtp_step(w, &mut state, token, previous);
        let logits = w.matrix("output.weight", &previous, None);
        assert!(logits.iter().all(|v| v.is_finite()));
        if let Some(data) = numpy {
            let row = &data.as_chunks::<{ ROW_BYTES * 2 }>().0[step];
            for (v, expected) in previous.iter().chain(&logits).zip(row.as_chunks::<8>().0) {
                let error = (v - f64::from_le_bytes(*expected)).abs();
                assert!(error < 1e-9);
                max_error = max_error.max(error);
            }
        }
        token = argmax(&logits);
        proposals.push(token);
    }
    if numpy.is_some() {
        eprintln!("shared_input_max_error={max_error:e}");
    }
    let accepted = proposals
        .iter()
        .zip(&generated[1..])
        .take_while(|(a, b)| a == b)
        .count();
    eprintln!("mtp={proposals:?} accepted_prefix={accepted}");
    assert_eq!(state.kv.len(), 5);
    state.kv.truncate(2);
    // Replay the committed history including any target corrections.
    for i in 2..prefix.len() {
        mtp_step(w, &mut state, prefix[i], hidden[i - 1].clone());
    }
    let mut clean = State::default();
    for (i, &id) in prefix.iter().enumerate() {
        let prior = if i == 0 {
            vec![0.; 3072]
        } else {
            hidden[i - 1].clone()
        };
        mtp_step(w, &mut clean, id, prior);
    }
    assert_eq!(state.kv, clean.kv);
    (proposals, accepted)
}

#[test]
#[ignore = "reads the complete pinned Nano MTP sidecar and NumPy trajectory"]
fn three_mtp_proposals() {
    let root = Path::new(tenta_test_models::path("whole"));
    let w = mtp_weights(root);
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
        h = mtp_step(&w, &mut state, token, h);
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
    aligned_projection(false);
}

fn aligned_projection(black: bool) -> Row {
    let root = Path::new(tenta_test_models::path("whole"));
    let w = Weights::open(
        root,
        "mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
        "vision.tsv",
        277,
        "dd3f7f57dca242c41c475602e298008736497615255855f84822dded4c851c21",
        "8684b6ce25ab0206fb4fdcf61d491ad9ae9d685c5f0282b580aee67778061345",
    );
    let data = std::fs::read(root.join(if black { "black.bin" } else { "vision.bin" })).unwrap();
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
                        ((if black { 0 } else { index * 37 % 251 }) as f64 / 255.
                            - f64::from(mean[c]))
                            / f64::from(std[c]),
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
    for &a in &projection {
        let error = (a - expected.next().unwrap()).abs();
        assert!(error < 1e-8, "bridge error {error}");
        bridge_error = bridge_error.max(error);
    }
    assert_eq!(expected.next(), None);
    eprintln!("maximum error tower {max:e} bridge {bridge_error:e}");
    projection
}

fn split_weights(root: &Path) -> Weights {
    Weights::open_set(
        root,
        &[
            (
                "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf",
                "acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d",
            ),
            (
                "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf",
                "c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4",
            ),
        ],
        "split.tsv",
        1048,
        "19edc0e5d47ac8ba9048128628573bddf683e3df432d7c6ea82c3579a4d4a55e",
    )
}

#[test]
#[ignore = "reads the split target, image projector and external CPU logits"]
fn image_conditioned_target() {
    let root = Path::new(tenta_test_models::path("whole"));
    let raw = std::fs::read(root.join("image.bin")).unwrap();
    assert_eq!(raw.len(), 2 * 262144 * 4);
    assert_eq!(
        hex(&Sha256::digest(&raw)),
        "10baec5cabcbf9e3b4d649cff1895c99a22586ce9c5f53b25cd9018e75d89959"
    );
    let projection = aligned_projection(false);
    let w = split_weights(root);
    let (actual, expected) = image_logits(&w, &projection, &raw);
    assert_eq!(compare(35909, &actual, &expected), (1266, 1266));
}

fn image_logits(w: &Weights, projection: &[f64], raw: &[u8]) -> (Row, Row) {
    assert_eq!(raw.len(), 2 * 262144 * 4);
    assert_eq!(projection.len(), 3 * 3072);
    let mut states = std::array::from_fn::<_, 40, _>(|_| State::default());
    let (bos, _) = target_step(w, &mut states, 1);
    let row = |i: usize| {
        raw.as_chunks::<4>()
            .0
            .iter()
            .skip(262144 * i)
            .take(262144)
            .map(|x| f64::from(f32::from_le_bytes(*x)))
            .collect::<Row>()
    };
    compare(1, &bos, &row(0));
    for input in projection.as_chunks::<3072>().0 {
        let emb = input.map(|v| f64::from(v as f32));
        target_embedding(w, &mut states, &emb);
    }
    let (actual, _) = target_step(w, &mut states, 35909);
    (actual, row(1))
}

// Compare each block both in the Rust trajectory and with its input replaced
// by the preceding external readout. Each path maintains independent history.
#[test]
#[ignore = "reads the split target and complete CPU residual stream capture"]
fn split_layer_trace() {
    const LAYER_BYTES: usize = 3 * 3072 * 4;
    const FRAME: usize = 40 * LAYER_BYTES + ROW_BYTES;
    let root = Path::new(tenta_test_models::path("whole"));
    let trace = std::fs::read(root.join("trace.bin")).unwrap();
    assert_eq!(trace.len(), 5 * FRAME);
    assert_eq!(
        hex(&Sha256::digest(&trace)),
        "62b1ba5877dd90a35d6887fc674eda3f39b57f99864d4187ccb09b689a146da7"
    );
    let mut sha = Sha256::new();
    for frame in trace.as_chunks::<FRAME>().0 {
        sha.update(&frame[40 * LAYER_BYTES..]);
    }
    assert_eq!(
        hex(&sha.finalize()),
        "2123333e39b0fce2f915d5f08fc2c06fcd6c7791704e5bb1b6bf31340a61ba8c"
    );
    let w = split_weights(root);
    let mut natural = std::array::from_fn::<_, 40, _>(|_| State::default());
    let mut isolated = std::array::from_fn::<_, 40, _>(|_| State::default());
    // Stop at the last common input, before the free histories diverge.
    for (pos, token) in [1, 35909, 21410, 27649].into_iter().enumerate() {
        let frame = &trace.as_chunks::<FRAME>().0[pos];
        let emb = w
            .rows("token_embd.weight", token, 1)
            .into_iter()
            .map(f64::from)
            .collect::<Row>();
        let mut streams: Streams = std::array::from_fn(|_| emb.clone());
        let mut previous = streams.clone();
        for (id, chunk) in frame[..40 * LAYER_BYTES]
            .as_chunks::<LAYER_BYTES>()
            .0
            .iter()
            .enumerate()
        {
            let l = Layer { w: &w, id };
            streams = l.step(streams, &mut natural[id]);
            let local = l.step(previous, &mut isolated[id]);
            let triples = chunk.as_chunks::<12>().0;
            let reference: Streams = std::array::from_fn(|s| {
                triples
                    .iter()
                    .map(|t| f64::from(f32::from_le_bytes(t.as_chunks::<4>().0[s])))
                    .collect()
            });
            let relative = |x: &Streams| {
                let mut err = 0.;
                let mut norm = 0.;
                for (a, b) in x.iter().flatten().zip(reference.iter().flatten()) {
                    err += (a - b).powi(2);
                    norm += b * b;
                }
                (err / norm).sqrt()
            };
            let propagated = relative(&streams);
            let conditioned = relative(&local);
            assert!(propagated.is_finite() && conditioned.is_finite());
            if id == 0 {
                assert_eq!(streams, local);
            }
            eprintln!(
                "trace pos={pos} layer={id} propagated={propagated:.9e} conditioned={conditioned:.9e}"
            );
            previous = reference;
        }
    }
}

#[test]
#[ignore = "reads both pinned Nano UD-Q4_K_XL members and the external expert trace"]
fn split_route_intervention() {
    let root = Path::new(tenta_test_models::path("whole"));
    let trace = std::fs::read_to_string(root.join("routes.tsv")).unwrap();
    assert_eq!(
        hex(&Sha256::digest(trace.as_bytes())),
        "8b58d23ff8c0d22a572fe9ffc0967d81bdb6f9772cc00c76eb381e8030e3471f"
    );
    let mut routes = BTreeMap::new();
    for line in trace.lines().skip(1) {
        let mut fields = line.split('\t');
        let mut index = || fields.next().unwrap().parse::<usize>().unwrap();
        let key = (index(), index());
        let ids: [usize; 10] = fields
            .next()
            .unwrap()
            .split(',')
            .map(|s| s.parse().unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        assert!(routes.insert(key, ids).is_none());
    }
    assert_eq!(routes.len(), 112);
    let w = split_weights(root);
    for forced in [false, true] {
        let mut states = std::array::from_fn::<_, 40, _>(|_| State::default());
        let mut seen = 0;
        for (pos, token) in [1, 35909, 21410, 27649].into_iter().enumerate() {
            let emb = w
                .rows("token_embd.weight", token, 1)
                .into_iter()
                .map(f64::from)
                .collect::<Row>();
            let mut streams = std::array::from_fn(|_| emb.clone());
            for (id, state) in states.iter_mut().enumerate() {
                let route = routes.get(&(pos, id));
                assert_eq!(
                    route.is_some(),
                    w.table
                        .contains_key(&format!("blk.{id}.hc_moe_read.weight"))
                );
                seen += usize::from(route.is_some());
                streams = Layer { w: &w, id }.step_with_route(
                    streams,
                    state,
                    if forced { route } else { None },
                );
            }
            if pos == 3 {
                let h = read(
                    &streams,
                    &w.vector("hc_head_read.weight"),
                    &w.vector("output_norm.weight"),
                );
                let scores = w.matrix("output.weight", &h, None);
                assert!(scores.iter().all(|v| v.is_finite()));
                let winner = argmax(&scores);
                let gap = scores[4218] - scores[27983];
                eprintln!("external_routes={forced} winner={winner} gap={gap}");
                if !forced {
                    assert_eq!(winner, 4218);
                }
            }
        }
        assert_eq!(seen, 112);
    }
}

fn single_target_draft(w: &Weights, case: &str, digest: &str) {
    let root = Path::new(tenta_test_models::path("whole"));
    let raw = std::fs::read(root.join(format!("{case}.bin"))).unwrap();
    assert_eq!(hex(&Sha256::digest(&raw)), digest);
    let mtp = mtp_weights(root);
    let (shared, shared_prefix) = external_draft(root, &mtp, case, 4559, &raw);
    let (generated, hidden) = continuation(w, 4559, &raw);
    let (native, accepted) = check_target_draft(&mtp, 4559, &generated, &hidden, None);
    eprintln!("native={native:?} shared={shared:?}");
    assert_eq!((accepted, shared_prefix), (2, 2));
    assert_eq!(native[..accepted], shared[..shared_prefix]);
    // The target rejects proposal three on both histories. Pin the disagreement
    // separately from the agreement check on identical MTP inputs above.
    if case == "iq2" {
        assert_eq!(generated, [2487, 4514, 1046, 1681]);
        assert_eq!(native, [4514, 1046, 1032]);
        assert_eq!(shared, [4514, 1046, 2]);
    } else {
        assert_eq!(generated, [2487, 4514, 1046, 6079]);
        assert_eq!(native, [4514, 1046, 3103]);
        assert_eq!(native, shared);
    }
}

#[test]
#[ignore = "reads the complete pinned Nano UD-Q3_K_XL model, MTP and external CPU logits"]
fn q3_target() {
    let w = Weights::open(
        Path::new(tenta_test_models::path("whole")),
        "NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf",
        "q3.tsv",
        1048,
        "e7a83b843d810afd166a5eabe3cff035b6be6d71c9bbe75d859c9e9fdf3dfc52",
        "47fc2bff47fa9bfa7298aac15229bb436e843fd4d1340b29928a1d7f48687821",
    );
    single_target_draft(
        &w,
        "q3",
        "896c81ca0c4e49d8d43538f13f4233ef55b8413a654e0fb9d02512667863e662",
    );
}

#[test]
#[ignore = "reads the complete pinned Nano MXFP4 model, MTP and external CPU logits"]
fn mxfp4_target() {
    let w = mxfp4_weights();
    single_target_draft(
        &w,
        "mxfp4",
        "843b58ecaf1ef5746cf19de7ec53d18fedd242968f8f915bc62a9454f64bc041",
    );
}

fn mxfp4_weights() -> Weights {
    Weights::open(
        Path::new(tenta_test_models::path("whole")),
        "NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
        "mxfp4.tsv",
        1048,
        "e133339ef3a37855522b2cdf594dfc00840f81d5de8df5f1ecfbf9d2b5689cf5",
        "ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347",
    )
}

#[test]
#[ignore = "reads the MXFP4 target, Pixtral tower and two external image controls"]
fn mxfp4_image_contrast() {
    let root = Path::new(tenta_test_models::path("whole"));
    let w = mxfp4_weights();
    let mut arms = Vec::new();
    for (black, file, digest) in [
        (
            false,
            "mxfp4-image.bin",
            "2091e264b858a66effa8a711c273d0448c7564e10738eba71dd8d9467b29dc58",
        ),
        (
            true,
            "mxfp4-black.bin",
            "28df678d0164209472ce8a00a622534cc9652f38aae84edf1a43107ac6ff701b",
        ),
    ] {
        let raw = std::fs::read(root.join(file)).unwrap();
        assert_eq!(hex(&Sha256::digest(&raw)), digest);
        let projection = aligned_projection(black);
        let (actual, expected) = image_logits(&w, &projection, &raw);
        assert_eq!(compare(35909, &actual, &expected), (1266, 1266));
        arms.push((actual, expected));
    }
    // Hold length, positions, text and image geometry fixed. Check the change
    // across the vocabulary even though both images have the same winner.
    let mut dot = 0.;
    let mut actual_norm = 0.;
    let mut expected_norm = 0.;
    for i in 0..262144 {
        let a = arms[0].0[i] - arms[1].0[i];
        let b = arms[0].1[i] - arms[1].1[i];
        actual_norm += a * a;
        expected_norm += b * b;
        dot += a * b;
    }
    let cosine = dot / (actual_norm * expected_norm).sqrt();
    eprintln!(
        "image delta cosine={cosine:.8} rms={} control={}",
        (actual_norm / 262144.).sqrt(),
        (expected_norm / 262144.).sqrt()
    );
    assert!(cosine >= 0.90);
}

fn iq2_weights(root: &Path) -> Weights {
    Weights::open(
        root,
        "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf",
        "weights.tsv",
        1048,
        "4f71ebe1bfae2c7942dfb4fb904b376487a9e3be8420d7a2db7c97f86e0a513b",
        "72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839",
    )
}

#[test]
#[ignore = "reads the complete pinned Nano UD-IQ2_XXS model, MTP and external CPU logits"]
fn iq2_target() {
    let w = iq2_weights(Path::new(tenta_test_models::path("whole")));
    single_target_draft(
        &w,
        "iq2",
        "e8de710474e2eecb62735057b9c28bd3ef83cdbdb4072ed5d1db37408d4e6136",
    );
}

#[test]
#[ignore = "reads the MXFP4 target and independent sparse layer reference"]
fn sparse_layer_crosses_selection_limit_and_replaces_last_row() {
    let weights = mxfp4_weights();
    let layer = Layer { w: &weights, id: 3 };
    let raw = std::fs::read(Path::new(tenta_test_models::path("whole")).join("sparse-layer.bin"))
        .unwrap();
    assert_eq!(
        hex(&Sha256::digest(&raw)),
        "e304012447112360b173f49ca2409047bd8dab94671a409206ceb9c3579fb924"
    );
    // Multiplication by a basis vector is a column read. Read each
    // projection once to avoid thousands of redundant GGUF decodes.
    let key = layer.vec("attn_k.weight");
    let value = layer.vec("attn_v.weight");
    let index = layer.vec("indexer.attn_k.weight");
    let modes = [ProbeCache::Wide, ProbeCache::Unit, ProbeCache::PerRow];
    assert_eq!(raw.len(), modes.len() * 3 * 32768);
    for (mode, raw) in modes.into_iter().zip(raw.as_chunks::<{ 3 * 32768 }>().0) {
        let mut state = State {
            cache: mode,
            ..State::default()
        };
        for i in 0..2048 {
            let column = |matrix: &[f64]| {
                matrix
                    .iter()
                    .skip(i)
                    .step_by(3072)
                    .copied()
                    .collect::<Row>()
            };
            let mut norm = layer.index_norm("k", &column(&index));
            let (mut k, mut v) = (column(&key), column(&value));
            mode.round(&mut k, false);
            mode.round(&mut v, false);
            mode.round(&mut norm, true);
            state.kv.push((k, v, norm.try_into().unwrap()));
        }
        let final_basis = state.kv.pop().unwrap();
        for (case, (length, seed)) in [(2048, 29), (2049, 29), (2049, 53)].into_iter().enumerate() {
            if case == 1 {
                state.kv.push(final_basis.clone());
            }
            assert_eq!(state.kv.len(), length - 1);
            let x = (0..3072)
                .map(|i| f64::from((i * seed + 11) % 97 - 48) / 32.)
                .collect::<Row>();
            let actual = layer.attention(&mut state, &x);
            let start = case * 32768;
            let (ids, expected) = raw[start..start + 32768].split_at(8192);
            let ids = ids
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| u32::from_le_bytes(b) as usize)
                .collect::<Vec<_>>();
            assert_eq!(layer.sparse_rows(&state, &x), ids);
            assert_eq!(actual.len(), 3072);
            let mut peak = 0f64;
            for (&v, &bytes) in actual.iter().zip(expected.as_chunks::<8>().0) {
                let error = (v - f64::from_le_bytes(bytes)).abs();
                assert!(error < 1e-10, "case {case} failed with {error}");
                peak = peak.max(error);
            }
            eprintln!(
                "mode={mode:?} length={length} seed={seed} ids={} max_error={peak:e}",
                ids.len()
            );
            state.kv.truncate(length - 1);
        }
    }
}

#[test]
#[ignore = "reads the MXFP4 target and MTP weights for cache precision controls"]
fn compare_target_cache_rounding() {
    let weights = mxfp4_weights();
    let draft = mtp_weights(Path::new(tenta_test_models::path("whole")));
    for mode in [ProbeCache::Wide, ProbeCache::Unit, ProbeCache::PerRow] {
        let mut states = std::array::from_fn::<_, 40, _>(|_| State {
            cache: mode,
            ..State::default()
        });
        let mut hidden = vec![];
        let mut generated = vec![];
        let mut token = 1;
        for i in 0..5 {
            let (scores, row) = target_step(&weights, &mut states, token);
            assert!(scores.iter().chain(&row).all(|x| x.is_finite()));
            hidden.push(row);
            token = if i == 0 { 4559 } else { argmax(&scores) };
            if i != 0 {
                generated.push(token);
            }
        }
        let mut mtp = State {
            cache: ProbeCache::MtpHalf,
            ..State::default()
        };
        mtp_step(&draft, &mut mtp, 1, vec![0.; 3072]);
        mtp_step(&draft, &mut mtp, 4559, hidden[0].clone());
        let mut previous = hidden[1].clone();
        let mut next = generated[0];
        let mut proposals = Vec::new();
        for _ in 0..3 {
            previous = mtp_step(&draft, &mut mtp, next, previous);
            let logits = draft.matrix("output.weight", &previous, None);
            assert!(logits.iter().all(|v| v.is_finite()));
            next = argmax(&logits);
            proposals.push(next);
        }
        let accepted = proposals
            .iter()
            .zip(&generated[1..])
            .take_while(|(a, b)| a == b)
            .count();
        eprintln!(
            "target={mode:?} generated={generated:?} half_mtp={proposals:?} accepted={accepted}"
        );
        assert_eq!(generated, [2487, 4514, 1046, 6079]);
        assert_eq!(proposals, [4514, 1046, 3103]);
        assert_eq!(accepted, 2);
        if mode == ProbeCache::Unit {
            // Discard the speculative history and rebuild all accepted rows
            // from target hidden inputs, including the corrected next token.
            assert_eq!(mtp.kv.len(), 5);
            mtp.kv.truncate(2);
            let mut fresh = State {
                cache: ProbeCache::MtpHalf,
                ..State::default()
            };
            mtp_step(&draft, &mut fresh, 1, vec![0.; 3072]);
            mtp_step(&draft, &mut fresh, 4559, hidden[0].clone());
            assert_eq!(mtp.kv, fresh.kv);
            for (i, &id) in generated.iter().enumerate() {
                let a = mtp_step(&draft, &mut mtp, id, hidden[i + 1].clone());
                let b = mtp_step(&draft, &mut fresh, id, hidden[i + 1].clone());
                assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
                assert_eq!(mtp.kv, fresh.kv);
            }
            assert_eq!(mtp.kv.len(), 6);
        }
    }
}
