// =============================================================================
// File: post_norm_device_tests.rs
// Description: The post-norm encoder engine on the card (ADR-0043 amendment of 2026-12-01): the converted Polish reranker cut, placed and sealed outside the plugin, its first hidden row of each of the 13 reference pairs through RoBERTa's head in f64 held to the frozen Hugging Face logits, each query's order kept. Opens /dev/kfd and is ignored by the gate.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib post_norm_device -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::post_norm::{AmdPostNormEngine, PostNormCut, PostNormRow};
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
            tenta_core_types::SchemaId::new(domain, 1).expect("schema"),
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
            .stream_after(&ids, layers)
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
