// =============================================================================
// File: post_norm_device_tests.rs
// Description: The post-norm encoder engine on the card (ADR-0043 amendment of 2026-12-01): the converted Polish reranker cut, placed and sealed outside the plugin, its first hidden row of each of the 13 reference pairs through RoBERTa's head in f64 held to the frozen Hugging Face logits, each query's order kept. Opens /dev/kfd and is ignored by the gate.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib post_norm_device -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::post_norm::{AmdPostNormEngine, PostNormCut, PostNormRow};
use super::whisper_runner::WhisperRunner;
use crate::emitter::post_norm_program::{
    AttentionArguments, LinearArguments, LinearTile, POST_NORM_ATTENTION_TILE, PostNormKernel,
    attention_blocks,
};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use tenta_execution_artifact::{post_norm_layout, post_norm_resident_metadata};

/// **The converted reranker as the producer lays it out**: the engine sealed over its weights and
/// constants, the file's classifier and the file itself, for the definition.
pub(crate) struct Reranker {
    pub engine: AmdPostNormEngine,
    pub head: Head,
    file: Vec<u8>,
    spans: Vec<tenta_execution_artifact::PostNormSourceSpan>,
}

/// **RoBERTa's classification head in `f64`**, the host's (`FirstPositionClassifier`) written apart:
/// the file's `cls.*` tensors.
pub(crate) struct Head {
    dense: Vec<f64>,
    dense_bias: Vec<f64>,
    output: Vec<f64>,
    output_bias: f64,
}

impl Head {
    /// The head read off the converted file's bytes by its spans.
    pub(crate) fn of(file: &[u8], spans: &[tenta_execution_artifact::PostNormSourceSpan]) -> Self {
        let tensor = |name: &str| -> Vec<f64> {
            let span = spans.iter().find(|span| span.name == name).expect(name);
            file[span.offset as usize..(span.offset + span.length) as usize]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f64::from(f32::from_le_bytes(*word)))
                .collect()
        };
        Self {
            dense: tensor("cls.dense.weight"),
            dense_bias: tensor("cls.dense.bias"),
            output: tensor("cls.output.weight"),
            output_bias: tensor("cls.output.bias")[0],
        }
    }

    /// The logit over a first hidden row: `out · tanh(dense · h₀ + b) + b`, in `f64`.
    pub(crate) fn logit(&self, first: &[f32]) -> f64 {
        let h = first.len();
        let pooled: Vec<f64> = (0..h)
            .map(|r| {
                (self.dense_bias[r]
                    + (0..h)
                        .map(|c| self.dense[r * h + c] * f64::from(first[c]))
                        .sum::<f64>())
                .tanh()
            })
            .collect();
        self.output_bias + (0..h).map(|c| self.output[c] * pooled[c]).sum::<f64>()
    }
}

/// **The converted file**: its post-norm block, its source spans and its bytes.
pub(crate) fn converted() -> (
    tenta_execution_artifact::PostNormMetadata,
    Vec<tenta_execution_artifact::PostNormSourceSpan>,
    Vec<u8>,
) {
    use tenta_model_formats::{
        GgufDocument, GgufLimits, GgufReadConstruction, GgufReadInput, GgufReadOutcome,
    };
    let path = tenta_test_models::path("bench/polish-reranker-roberta-v3-f32.gguf");
    let mut read = GgufReadConstruction::<std::io::Empty>::holding(
        GgufReadInput::Path {
            path: path.to_owned().into(),
        },
        GgufLimits::default(),
    );
    GgufDocument::read(&mut read, None).expect("read");
    let GgufReadOutcome::Ready(ready) = read.into_ready() else {
        panic!("not read");
    };
    let document = ready.document();
    let block = tenta_serving::post_norm_artifact::post_norm_block(document).expect("block");
    let spans = tenta_serving::post_norm_artifact::post_norm_source_spans(document).expect("spans");
    (block, spans, std::fs::read(path).expect("the file"))
}

/// **The reference pairs**: `(query, document, logit, ids)` of each `rerank` line.
pub(crate) fn reference_pairs() -> Vec<(String, String, f64, Vec<u32>)> {
    include_str!(
        "../../../../../evidence/TF-P02-104/polish-reranker-reference-20261130/reference.txt"
    )
    .lines()
    .filter(|line| line.starts_with("rerank "))
    .map(|line| {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let logit = fields[4]
            .strip_prefix("logit=")
            .expect("logit")
            .parse()
            .expect("a number");
        let ids = fields[6]
            .strip_prefix("ids=")
            .expect("ids")
            .split(',')
            .map(|id| id.parse().expect("an id"))
            .collect();
        (fields[1].to_owned(), fields[2].to_owned(), logit, ids)
    })
    .collect()
}

/// **The reranker sealed on `context`'s card for sequences of up to `window` tokens.**
fn load(context: &NativeContext, window: u64) -> Reranker {
    let (block, spans, file) = converted();
    let hash = |domain: &str| {
        tenta_core_types::ContentHash::new(
            tenta_core_types::SchemaId::of_source(domain).expect("schema"),
            [4; 32],
        )
    };
    let metadata = post_norm_resident_metadata(
        block,
        hash("model-snapshot"),
        &hash("gguf-artifact"),
        &spans,
    )
    .expect("the metadata");
    let (_, constants_end) = post_norm_layout(&metadata).expect("the layout");
    let mut cut = PostNormCut::new(context, &metadata, window).expect("the cut");
    let mut constants = vec![0_u8; constants_end as usize];
    for source in &metadata.sources {
        let from = source.source_byte_offset as usize;
        let payload = &file[from..from + source.source_byte_length as usize];
        if source.destination_span == 0 {
            cut.place(source.destination_offset, payload)
                .expect("placed");
        } else {
            let to = source.destination_offset as usize;
            constants[to..to + payload.len()].copy_from_slice(payload);
        }
    }
    Reranker {
        engine: cut.finish(&constants).expect("the engine"),
        head: Head::of(&file, &spans),
        file,
        spans,
    }
}

impl Reranker {
    fn tensor(&self, name: &str) -> Vec<f64> {
        let span = self
            .spans
            .iter()
            .find(|span| span.name == name)
            .expect(name);
        self.file[span.offset as usize..(span.offset + span.length) as usize]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f64::from(f32::from_le_bytes(*word)))
            .collect()
    }

    /// **The stream after `layers` layers in `f64`**, written apart from the engine (the CPU oracle's
    /// definition): the embedding sum and its norm, then each layer's attention and feed-forward, each
    /// followed by its residual norm.
    fn definition(&self, tokens: &[u32], layers: usize) -> Vec<f64> {
        let shape = *self.engine.shape();
        let (h, heads, f) = (shape.hidden, shape.heads, shape.feed_forward);
        let d = h / heads;
        let eps = f64::from(shape.epsilon);
        let norm = |x: &mut [f64], prefix: &str| {
            let (w, b) = (
                self.tensor(&format!("{prefix}.weight")),
                self.tensor(&format!("{prefix}.bias")),
            );
            for row in x.chunks_exact_mut(h) {
                let mean = row.iter().sum::<f64>() / h as f64;
                let var = row.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / h as f64;
                for (i, value) in row.iter_mut().enumerate() {
                    *value = (*value - mean) / (var + eps).sqrt() * w[i] + b[i];
                }
            }
        };
        let linear = |x: &[f64], prefix: &str, rows: usize, columns: usize| -> Vec<f64> {
            let (w, b) = (
                self.tensor(&format!("{prefix}.weight")),
                self.tensor(&format!("{prefix}.bias")),
            );
            x.chunks_exact(columns)
                .flat_map(|row| {
                    (0..rows)
                        .map(|r| {
                            b[r] + w[r * columns..(r + 1) * columns]
                                .iter()
                                .zip(row)
                                .map(|(a, b)| a * b)
                                .sum::<f64>()
                        })
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        let n = tokens.len();
        let (table, positions) = (
            self.tensor("token_embd.weight"),
            self.tensor("position_embd.weight"),
        );
        let mut x: Vec<f64> = (0..n)
            .flat_map(|t| {
                let id = tokens[t] as usize;
                (0..h).map(move |i| (id, t, i))
            })
            .map(|(id, t, i)| table[id * h + i] + positions[t * h + i])
            .collect();
        norm(&mut x, "token_embd_norm");
        for layer in 0..layers {
            let p = |s: &str| format!("blk.{layer}.{s}");
            let (q, k, v) = (
                linear(&x, &p("attn_q"), h, h),
                linear(&x, &p("attn_k"), h, h),
                linear(&x, &p("attn_v"), h, h),
            );
            let mut context = vec![0.0; n * h];
            for head in 0..heads {
                for i in 0..n {
                    let scores: Vec<f64> = (0..n)
                        .map(|j| {
                            (0..d)
                                .map(|e| q[i * h + head * d + e] * k[j * h + head * d + e])
                                .sum::<f64>()
                                / (d as f64).sqrt()
                        })
                        .collect();
                    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                    let total: f64 = weights.iter().sum();
                    for e in 0..d {
                        context[i * h + head * d + e] = (0..n)
                            .map(|j| weights[j] * v[j * h + head * d + e])
                            .sum::<f64>()
                            / total;
                    }
                }
            }
            let attended = linear(&context, &p("attn_output"), h, h);
            for (x, a) in x.iter_mut().zip(&attended) {
                *x += a;
            }
            norm(&mut x, &p("attn_output_norm"));
            let up: Vec<f64> = linear(&x, &p("ffn_up"), f, h)
                .into_iter()
                .map(|u| 0.5 * u * (1.0 + erf(u / std::f64::consts::SQRT_2)))
                .collect();
            let down = linear(&up, &p("ffn_down"), h, f);
            for (x, a) in x.iter_mut().zip(&down) {
                *x += a;
            }
            norm(&mut x, &p("layer_output_norm"));
        }
        x
    }
}

/// `erf` in `f64` (Abramowitz and Stegun 7.1.26 is too coarse; this is the series and the continued
/// fraction, good to `1e-15`).
fn erf(x: f64) -> f64 {
    if x.abs() < 2.5 {
        // the Maclaurin series
        let mut sum = x;
        let mut term = x;
        let x2 = x * x;
        for k in 1..200 {
            term *= -x2 / k as f64;
            let next = term / (2 * k + 1) as f64;
            sum += next;
            if next.abs() < 1e-18 {
                break;
            }
        }
        sum * 2.0 / std::f64::consts::PI.sqrt()
    } else {
        // the continued fraction of erfc
        let a = x.abs();
        let mut fraction = 0.0;
        for k in (1..80).rev() {
            fraction = (k as f64 / 2.0) / (a + fraction);
        }
        let erfc = (-a * a).exp() / std::f64::consts::PI.sqrt() / (a + fraction);
        (1.0 - erfc).copysign(x)
    }
}

/// **Each stage against the definition**: the stream after the embedding and after the first two
/// layers of the first reference pair, every value within `1e-3` of the `f64` definition.
#[test]
#[ignore = "opens /dev/kfd and reads the converted Polish reranker from <test models>"]
fn the_first_layers_answer_the_f64_definition() {
    let context = NativeContext::open_primary().expect("the card");
    let mut reranker = load(&context, 512);
    let ids = reference_pairs().remove(0).3;
    for layers in 0..=2 {
        let got = reranker
            .engine
            .stream_after(&[&ids], layers)
            .expect("the stream");
        let want = reranker.definition(&ids, layers);
        let worst = got
            .iter()
            .zip(&want)
            .map(|(got, want)| (f64::from(*got) - want).abs())
            .fold(0.0, f64::max);
        let first_bad = got
            .iter()
            .zip(&want)
            .position(|(got, want)| (f64::from(*got) - want).abs() > 1e-3);
        println!(
            "post_norm_device layers={layers} worst={worst:.3e} first_bad={first_bad:?} \
             got[0..4]={:?} want[0..4]={:?}",
            &got[..4],
            &want[..4]
        );
        assert!(worst < 1e-3, "after {layers} layers: {worst}");
    }
}

/// **Sixteen sequences of 531 tokens**, the served cell's shape (8,496 rows): the reference pairs' ids
/// joined and cut, every id a real token.
pub(crate) fn served_cell_sequences() -> Vec<Vec<u32>> {
    let pool: Vec<u32> = reference_pairs()
        .into_iter()
        .flat_map(|pair| pair.3)
        .collect();
    (0..16)
        .map(|s| (0..531).map(|t| pool[(s * 97 + t) % pool.len()]).collect())
        .collect()
}

/// Each sequence asked for its first row.
pub(crate) fn firsts(sequences: &[Vec<u32>]) -> Vec<(&[u32], PostNormRow)> {
    sequences
        .iter()
        .map(|tokens| (tokens.as_slice(), PostNormRow::First))
        .collect()
}

/// **Where a served cell's time goes** (diagnostic, not a gate): the sixteen sequences of the served
/// cell through the engine at the served window, timed whole and then with every dispatch flushed
/// alone, its wall added to its program's and workgroups' entry.
#[test]
#[ignore = "opens /dev/kfd and reads the converted Polish reranker from <test models>"]
fn post_norm_profile_of_the_served_cell() {
    let context = NativeContext::open_primary().expect("the card");
    let mut reranker = load(&context, 8192);
    let sequences = served_cell_sequences();
    let h = reranker.engine.shape().hidden;
    let mut answers = vec![vec![0.0_f32; h]; sequences.len()];
    for round in 0..3 {
        let began = std::time::Instant::now();
        reranker
            .engine
            .encode_many(&firsts(&sequences), &mut answers)
            .expect("encoded");
        println!(
            "post_norm_profile round={round} sequences=16 rows={} wall_ms={:.2}",
            sequences.iter().map(Vec::len).sum::<usize>(),
            began.elapsed().as_secs_f64() * 1e3
        );
    }
    let lengths: Vec<Vec<Vec<u32>>> = [12, 64, 128, 256]
        .iter()
        .map(|n| vec![sequences[0][..*n].to_vec()])
        .collect();
    let mut cases = vec![(&sequences[..1], "1".to_string())];
    for one in &lengths {
        cases.push((&one[..], format!("1-of-{}", one[0].len())));
    }
    for (one, name) in cases {
        for round in 0..3 {
            let began = std::time::Instant::now();
            reranker
                .engine
                .encode_many(&firsts(one), &mut answers[..1])
                .expect("encoded");
            println!(
                "post_norm_profile round={round} sequences={name} rows={} wall_ms={:.2}",
                one[0].len(),
                began.elapsed().as_secs_f64() * 1e3
            );
        }
    }
    for asked in [1, sequences.len()] {
        reranker.engine.runner_mut().profile = Some(std::collections::BTreeMap::new());
        let began = std::time::Instant::now();
        reranker
            .engine
            .encode_many(&firsts(&sequences[..asked]), &mut answers[..asked])
            .expect("encoded");
        let profiled = began.elapsed().as_secs_f64() * 1e3;
        let profile = reranker
            .engine
            .runner_mut()
            .profile
            .take()
            .expect("profile");
        let (mut dispatches, mut total) = (0_u32, 0.0_f64);
        for ((kernel, groups), (count, seconds)) in &profile {
            dispatches += count;
            total += seconds;
            println!(
                "post_norm_profile sequences={asked} kernel={kernel:?} workgroups={groups} \
                 count={count} ms={:.2} each_us={:.1}",
                seconds * 1e3,
                seconds * 1e6 / f64::from(*count),
            );
        }
        println!(
            "post_norm_profile sequences={asked} profiled_wall_ms={profiled:.2} sum_ms={:.2} \
             dispatches={dispatches}",
            total * 1e3
        );
    }
}

/// **Each reference pair's logit within `2e-3` of the frozen Hugging Face one**, the first hidden row
/// through RoBERTa's head in `f64` as the host computes it, and each query's order the reference's; a
/// pair encoded again answers the same bits.
#[test]
#[ignore = "opens /dev/kfd and reads the converted Polish reranker from <test models>"]
fn the_reranker_answers_the_hugging_face_logits_on_the_card() {
    let context = NativeContext::open_primary().expect("the card");
    let mut reranker = load(&context, 512);
    let h = reranker.engine.shape().hidden;
    let mut by_query: std::collections::BTreeMap<String, Vec<(f64, f64)>> = Default::default();
    let mut worst = 0.0_f64;
    for (query, document, want, ids) in reference_pairs() {
        let mut first = vec![0.0_f32; h];
        let began = std::time::Instant::now();
        reranker
            .engine
            .encode(&ids, PostNormRow::First, &mut first)
            .expect("encoded");
        let seconds = began.elapsed().as_secs_f64();
        let got = reranker.head.logit(&first);
        worst = worst.max((got - want).abs());
        println!(
            "post_norm_device {query} {document} tokens={} logit={got:.6} reference={want:.6} \
             difference={:.2e} seconds={seconds:.4}",
            ids.len(),
            (got - want).abs()
        );
        assert!((got - want).abs() < 2e-3, "{query} {document}: {got}");
        let mut again = vec![0.0_f32; h];
        reranker
            .engine
            .encode(&ids, PostNormRow::First, &mut again)
            .expect("again");
        assert!(
            first
                .iter()
                .zip(&again)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        by_query.entry(query).or_default().push((got, want));
    }
    println!("post_norm_device worst={worst:.3e}");
    for pairs in by_query.values() {
        let order = |key: fn(&(f64, f64)) -> f64| {
            let mut index: Vec<usize> = (0..pairs.len()).collect();
            index.sort_by(|a, b| key(&pairs[*b]).total_cmp(&key(&pairs[*a])));
            index
        };
        assert_eq!(order(|pair| pair.0), order(|pair| pair.1));
    }
}

/// A deterministic stream of values in `[-1, 1)`.
fn values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1_u64 << 23) as f32) - 1.0
        })
        .collect()
}

fn card_buffer(context: &NativeContext, values: &[f32], extra: usize) -> MemoryBuffer {
    let bytes = ((values.len() + extra) * 4).max(4096) as u64;
    let mut buffer = MemoryBuffer::allocate(
        context,
        bytes.next_multiple_of(4096),
        MemoryKind::DeviceData,
    )
    .expect("a buffer");
    buffer.zero().expect("zeroed");
    buffer.write_f32(0, values).expect("written");
    buffer
}

/// **Both product tiles answer the definition bit for bit**: an output `acc = +0`, then
/// `fma(x[t][k], w[o][k], acc)` for `k` ascending, then the bias, then the residual, each rounded
/// once, on shapes that fill a tile, leave a partial one, write rows past their outputs (`q`, `k` and
/// `v` side by side) and carry a residual.
///
/// **Mutation caught.** A tile that walks a chunk's `k` in another order, or adds the bias first,
/// moves the bits of most outputs.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_two_product_tiles_answer_the_fma_definition_bit_for_bit() {
    let context = NativeContext::open_primary().expect("the card");
    let mut runner = WhisperRunner::<PostNormKernel>::open(&context).expect("the runner");
    for (case, &(rows, k, o, residual, stride)) in [
        (1_usize, 64_usize, 128_usize, false, 128_usize),
        (37, 64, 128, true, 128),
        (130, 128, 256, false, 768),
        (531, 1024, 1024, true, 1024),
        (777, 512, 512, true, 512),
        (300, 1024, 4096, false, 4096),
    ]
    .iter()
    .enumerate()
    {
        let seed = case as u64 * 4;
        let x = values(rows * k, seed + 1);
        let w = values(o * k, seed + 2);
        let bias = values(o, seed + 3);
        let res = values(rows * stride, seed + 4);
        let (xb, wb, bb, rb) = (
            card_buffer(&context, &x, 0),
            card_buffer(&context, &w, 0),
            card_buffer(&context, &bias, 0),
            card_buffer(&context, &res, 0),
        );
        let mut want = vec![0_u32; rows * o];
        for t in 0..rows {
            for out in 0..o {
                let mut acc = 0.0_f32;
                for kk in 0..k {
                    acc = x[t * k + kk].mul_add(w[out * k + kk], acc);
                }
                acc += bias[out];
                if residual {
                    acc += res[t * stride + out];
                }
                want[t * o + out] = acc.to_bits();
            }
        }
        for tile in [LinearTile::NARROW, LinearTile::SCALAR] {
            let cb = card_buffer(&context, &vec![f32::NAN; rows * stride], 0);
            let args = LinearArguments::with_tile(
                cb.va(),
                xb.va(),
                wb.va(),
                bb.va(),
                residual.then(|| rb.va()),
                rows as u64,
                k as u64,
                o as u64,
                tile,
            )
            .and_then(|args| args.with_stride(stride as u64))
            .expect("the arguments");
            runner
                .push(args.kernel(), args.workgroups(), &args.kernarg())
                .expect("pushed");
            runner.flush().expect("ran");
            let got = cb.read_f32(0, rows * stride).expect("read");
            let mut differing = 0;
            for t in 0..rows {
                for out in 0..o {
                    if got[t * stride + out].to_bits() != want[t * o + out] {
                        differing += 1;
                    }
                }
                // the row's values past its outputs are untouched
                assert!(
                    got[t * stride + o..(t + 1) * stride]
                        .iter()
                        .all(|v| v.is_nan())
                );
            }
            println!(
                "post_norm_linear rows={rows} k={k} o={o} residual={residual} stride={stride} \
                 tile={}x{} differing={differing}",
                tile.tokens, tile.outputs
            );
            assert_eq!(differing, 0, "{rows} {k} {o} {tile:?}");
        }
    }
}

/// **The GELU in the up product's epilogue is the graph chain's bits**: the product with its GELU
/// word against the same product then the chain program's `Mul(u, 1/√2)`, Erf-13, `Add 1`,
/// `Mul u`, `Mul 0.5` (the engine's road before the levers of 2026-12-02), every output, both tiles,
/// over sums that reach erf's near and far pieces, its saturation and the negative side.
///
/// **Mutation caught.** An epilogue that scales by `0.5` before the `· u`, or adds the one before the
/// erf, moves the bits.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_fused_gelu_answers_the_chain_programs_bits() {
    use crate::emitter::graph_program::{
        ChainArguments, ChainKind, GraphKernel, TranscendOperation,
    };
    let context = NativeContext::open_primary().expect("the card");
    let mut runner = WhisperRunner::<PostNormKernel>::open(&context).expect("the runner");
    let mut graph = WhisperRunner::<GraphKernel>::open(&context).expect("the graph runner");
    let (rows, k, o) = (300_usize, 256_usize, 512_usize);
    // sums spread over about [-6, 6]
    let x: Vec<f32> = values(rows * k, 91).iter().map(|v| v * 0.75).collect();
    let w: Vec<f32> = values(o * k, 92).iter().map(|v| v * 0.75).collect();
    let bias = values(o, 93);
    let (xb, wb, bb) = (
        card_buffer(&context, &x, 0),
        card_buffer(&context, &w, 0),
        card_buffer(&context, &bias, 0),
    );
    let scalars = card_buffer(&context, &[std::f32::consts::FRAC_1_SQRT_2, 1.0, 0.5], 0);
    let mut geometry =
        MemoryBuffer::allocate(&context, 4096, MemoryKind::DeviceData).expect("geometry");
    let ops = [
        (ChainKind::Mul, false),
        (ChainKind::Transcend(TranscendOperation::Erf), false),
        (ChainKind::Add, false),
        (ChainKind::Mul, false),
        (ChainKind::Mul, false),
    ];
    for tile in [LinearTile::NARROW, LinearTile::SCALAR] {
        let fused = card_buffer(&context, &vec![0.0; rows * o], 0);
        let chained = card_buffer(&context, &vec![0.0; rows * o], 0);
        let product = |dst: u64| {
            LinearArguments::with_tile(
                dst,
                xb.va(),
                wb.va(),
                bb.va(),
                None,
                rows as u64,
                k as u64,
                o as u64,
                tile,
            )
            .expect("the arguments")
        };
        let gelu = product(fused.va()).with_gelu().expect("the GELU");
        runner
            .push(gelu.kernel(), gelu.workgroups(), &gelu.kernarg())
            .expect("pushed");
        runner.flush().expect("ran");
        let plain = product(chained.va());
        runner
            .push(plain.kernel(), plain.workgroups(), &plain.kernarg())
            .expect("pushed");
        runner.flush().expect("ran");
        let (at, dims, s) = (chained.va(), [(rows * o) as u64], scalars.va());
        let operands: [(u64, &[u64]); 6] = [
            (at, &dims),
            (s, &[1]),
            (at, &dims),
            (s + 4, &[1]),
            (at, &dims),
            (s + 8, &[1]),
        ];
        let chain =
            ChainArguments::new(at, geometry.va(), &dims, &operands, &ops).expect("the chain");
        geometry
            .write(0, &chain.block().expect("the block"))
            .expect("written");
        graph
            .push(GraphKernel::Chain, chain.workgroups(), &chain.kernarg())
            .expect("pushed");
        graph.flush().expect("ran");
        let got = fused.read_f32(0, rows * o).expect("read");
        let want = chained.read_f32(0, rows * o).expect("read");
        let differing = got
            .iter()
            .zip(&want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let (low, high) = want
            .iter()
            .fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(*v), h.max(*v)));
        println!(
            "post_norm_gelu tile={}x{} outputs={} differing={differing} range=[{low:.3}, {high:.3}]",
            tile.tokens,
            tile.outputs,
            got.len()
        );
        assert_eq!(differing, 0);
    }
}

/// **The LayerNorm a lane a row is the graph LayerNorm's bits**: rows of 1,024 values (and one
/// row count that leaves a wave partly empty) through both programs, among them a row of one value
/// (no variance), a row with a NaN, a row of subnormals and a row of large values.
///
/// **Mutation caught.** A sum that adds a step's values in another order, or divides by the root's
/// reciprocal, moves the bits.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_layer_norm_answers_the_graph_layer_norms_bits() {
    use crate::emitter::graph_program::{GraphKernel, LayerNormArguments as GraphLayerNorm};
    use crate::emitter::post_norm_program::LayerNormArguments;
    let context = NativeContext::open_primary().expect("the card");
    let mut runner = WhisperRunner::<PostNormKernel>::open(&context).expect("the runner");
    let mut graph = WhisperRunner::<GraphKernel>::open(&context).expect("the graph runner");
    let n = 1024_usize;
    let epsilon = 1e-5_f32.to_bits();
    for rows in [531_usize, 77] {
        let mut x: Vec<f32> = values(rows * n, 51)
            .iter()
            .map(|v| v * 3.0 + 0.25)
            .collect();
        x[..n].fill(1.5);
        x[n + 17] = f32::NAN;
        for v in &mut x[2 * n..3 * n] {
            *v = f32::from_bits(v.to_bits() & 0x807f_ffff);
        }
        for v in &mut x[3 * n..4 * n] {
            *v *= 1e18;
        }
        let scale = values(n, 52);
        let bias = values(n, 53);
        let (xb, sb, bb) = (
            card_buffer(&context, &x, 0),
            card_buffer(&context, &scale, 0),
            card_buffer(&context, &bias, 0),
        );
        let lane = card_buffer(&context, &vec![0.0; rows * n], 0);
        let wave = card_buffer(&context, &vec![0.0; rows * n], 0);
        let own = LayerNormArguments::new(
            lane.va(),
            xb.va(),
            sb.va(),
            bb.va(),
            rows as u64,
            n as u64,
            epsilon,
        )
        .expect("the arguments");
        runner
            .push(PostNormKernel::LayerNorm, own.workgroups(), &own.kernarg())
            .expect("pushed");
        runner.flush().expect("ran");
        let theirs = GraphLayerNorm::new(
            wave.va(),
            xb.va(),
            sb.va(),
            Some(bb.va()),
            &[rows as u64, n as u64],
            epsilon,
        )
        .expect("the graph arguments");
        graph
            .push(
                GraphKernel::LayerNorm,
                theirs.workgroups(),
                &theirs.kernarg(),
            )
            .expect("pushed");
        graph.flush().expect("ran");
        let got = lane.read_f32(0, rows * n).expect("read");
        let want = wave.read_f32(0, rows * n).expect("read");
        let differing = got
            .iter()
            .zip(&want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!("post_norm_layer_norm rows={rows} n={n} differing={differing}");
        assert_eq!(differing, 0);
    }
}

/// **The attention within `2e-5` of an `f64` definition**, and every sequence the same bits alone as
/// packed beside the others in one dispatch: lengths 1, 31, 32, 33, 100, 531 and 2,100 of two heads,
/// `q`, `k` and `v` side by side in one row as the engine lays them.
///
/// **Mutation caught.** A tile whose keys start at the pass's first row rather than the
/// sequence's, or a key past the sequence weighed, moves the packed bits or the bound.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_attention_answers_its_definition_and_a_sequence_alone_and_packed() {
    let context = NativeContext::open_primary().expect("the card");
    let mut runner = WhisperRunner::<PostNormKernel>::open(&context).expect("the runner");
    let (heads, d) = (2_usize, 64_usize);
    let (h, stride) = (heads * d, 3 * heads * d);
    let scale = 1.0 / (d as f32).sqrt();
    let lengths = [1_usize, 31, 32, 33, 100, 531, 2100];
    let rows: usize = lengths.iter().sum();
    let qkv: Vec<f32> = values(rows * stride, 77)
        .into_iter()
        .map(|value| value * 2.0)
        .collect();
    let input = card_buffer(&context, &qkv, POST_NORM_ATTENTION_TILE as usize * stride);
    let run = |runner: &mut WhisperRunner<PostNormKernel>, spans: &[(u64, u64)]| -> Vec<f32> {
        let mut table =
            MemoryBuffer::allocate(&context, 1 << 16, MemoryKind::DeviceData).expect("table");
        let blocks = attention_blocks(spans);
        table.write(0, &blocks).expect("table written");
        let out = card_buffer(&context, &vec![f32::NAN; rows * h], 0);
        let args = AttentionArguments::new(
            out.va(),
            input.va(),
            input.va() + h as u64 * 4,
            input.va() + 2 * h as u64 * 4,
            table.va(),
            (blocks.len() / 16) as u64,
            rows as u64,
            stride as u64,
            h as u64,
            heads as u64,
            scale,
        )
        .expect("the arguments");
        runner
            .push(
                PostNormKernel::Attention,
                args.workgroups(),
                &args.kernarg(),
            )
            .expect("pushed");
        runner.flush().expect("ran");
        out.read_f32(0, rows * h).expect("read")
    };
    let mut spans = Vec::new();
    let mut first = 0_u64;
    for n in lengths {
        spans.push((first, n as u64));
        first += n as u64;
    }
    let packed = run(&mut runner, &spans);
    let mut worst = 0.0_f64;
    for &(first, n) in &spans {
        let (first, n) = (first as usize, n as usize);
        let alone = run(&mut runner, &[(first as u64, n as u64)]);
        for row in first..first + n {
            for c in 0..h {
                assert_eq!(
                    alone[row * h + c].to_bits(),
                    packed[row * h + c].to_bits(),
                    "length {n} row {row}"
                );
            }
        }
        for head in 0..heads {
            for i in first..first + n {
                let q = |e: usize| f64::from(qkv[i * stride + head * d + e]);
                let scores: Vec<f64> = (first..first + n)
                    .map(|j| {
                        (0..d)
                            .map(|e| q(e) * f64::from(qkv[j * stride + h + head * d + e]))
                            .sum::<f64>()
                            * f64::from(scale)
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                let total: f64 = weights.iter().sum();
                for e in 0..d {
                    let want = (first..first + n)
                        .zip(&weights)
                        .map(|(j, p)| p * f64::from(qkv[j * stride + 2 * h + head * d + e]))
                        .sum::<f64>()
                        / total;
                    let got = f64::from(packed[i * h + head * d + e]);
                    worst = worst.max((got - want).abs());
                }
            }
        }
        println!("post_norm_attention length={n} worst_so_far={worst:.3e}");
    }
    assert!(worst < 2e-5, "{worst}");
}

/// **A sequence's rows are the same bits alone and packed among sixteen and more**: the thirteen
/// reference pairs and the served cell's sixteen sequences in one pass, in either order, each
/// sequence's first and last rows against the sequence run alone.
#[test]
#[ignore = "opens /dev/kfd and reads the converted Polish reranker from <test models>"]
fn a_sequence_answers_the_same_bits_alone_and_packed() {
    let context = NativeContext::open_primary().expect("the card");
    let mut reranker = load(&context, 8192);
    let h = reranker.engine.shape().hidden;
    let mut sequences: Vec<Vec<u32>> = reference_pairs().into_iter().map(|pair| pair.3).collect();
    sequences.extend(served_cell_sequences());
    for reversed in [false, true] {
        let mut order = sequences.clone();
        if reversed {
            order.reverse();
        }
        let mut inputs = Vec::new();
        for tokens in &order {
            inputs.push((tokens.as_slice(), PostNormRow::First));
            inputs.push((tokens.as_slice(), PostNormRow::Last));
        }
        let mut packed = vec![vec![0.0_f32; h]; inputs.len()];
        reranker
            .engine
            .encode_many(&inputs, &mut packed)
            .expect("packed");
        for (input, row) in inputs.iter().zip(&packed) {
            let mut alone = vec![0.0_f32; h];
            reranker
                .engine
                .encode(input.0, input.1, &mut alone)
                .expect("alone");
            assert!(
                alone
                    .iter()
                    .zip(row)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "a sequence of {} tokens, reversed {reversed}",
                input.0.len()
            );
        }
        println!(
            "post_norm_packed sequences={} reversed={reversed} rows_same_bits={}",
            order.len(),
            packed.len()
        );
    }
}
