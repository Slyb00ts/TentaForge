// =============================================================================
// File: post_norm_engine_tests.rs
// Description: The CPU post-norm encoder against an independent f64 definition of a seeded small encoder, its refusals, and (ignored) the converted Polish reranker against the frozen Hugging Face logits.
// Example: cargo test -p tenta-backend-cpu --lib post_norm_engine
// =============================================================================

use super::*;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{
    PostNormSourceSpan, post_norm_layout, post_norm_resident_metadata, post_norm_source_dimensions,
    post_norm_source_names,
};

fn hash(domain: &str) -> ContentHash {
    ContentHash::new(SchemaId::of_source(domain).expect("schema"), [4; 32])
}

/// **A sealed image of `block` over `file`**: the metadata of the spans `file`'s tensors take (each at its offset),
/// and the weights and constants spans the producer would lay out.
fn image(
    block: PostNormMetadata,
    spans: &[PostNormSourceSpan],
    file: &[u8],
) -> (ResidentMetadata, Arc<Vec<u8>>, Vec<u8>) {
    let metadata =
        post_norm_resident_metadata(block, hash("model-snapshot"), &hash("gguf-artifact"), spans)
            .expect("the metadata");
    let (weight_length, constants_end) = post_norm_layout(&metadata).expect("the layout");
    let mut weights = vec![0_u8; weight_length as usize];
    let mut constants = vec![0_u8; constants_end as usize];
    for source in &metadata.sources {
        let from = source.source_byte_offset as usize;
        let payload = &file[from..from + source.source_byte_length as usize];
        let to = source.destination_offset as usize;
        let span = if source.destination_span == 0 {
            &mut weights
        } else {
            &mut constants
        };
        span[to..to + payload.len()].copy_from_slice(payload);
    }
    (metadata, Arc::new(weights), constants)
}

/// A small encoder: width 32, two heads of 16, feed-forward 64, two layers, 12 positions, 40 words.
fn small() -> PostNormMetadata {
    PostNormMetadata {
        hidden: 32,
        heads: 2,
        feed_forward: 64,
        layers: 2,
        positions: 12,
        vocabulary: 40,
        epsilon_bits: 1e-5_f32.to_bits(),
        classes: 1,
    }
}

/// A seeded "file": its sources' spans, its bytes and each tensor's values by name.
type Seeded = (Vec<PostNormSourceSpan>, Vec<u8>, Vec<(String, Vec<f32>)>);

/// Every tensor of `block` with seeded values (norm weights near one), laid end to end in a "file".
fn seeded(block: PostNormMetadata) -> Seeded {
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 40) as f32 / (1_u64 << 24) as f32) - 0.5
    };
    let (mut spans, mut file, mut named) = (Vec::new(), Vec::new(), Vec::new());
    for name in post_norm_source_names(&block) {
        let dimensions = post_norm_source_dimensions(&block, &name).expect("dimensions");
        let count = dimensions.iter().product::<u64>() as usize;
        let values: Vec<f32> = (0..count)
            .map(|_| {
                let value = next();
                if name.ends_with("norm.weight") {
                    1.0 + 0.2 * value
                } else {
                    0.4 * value
                }
            })
            .collect();
        spans.push(PostNormSourceSpan {
            name: name.clone(),
            offset: file.len() as u64,
            length: (count * 4) as u64,
            dimensions,
            content_hash: hash("tentaforge-model-source"),
        });
        file.extend(values.iter().flat_map(|value| value.to_le_bytes()));
        named.push((name, values));
    }
    (spans, file, named)
}

/// **The definition in `f64`, written apart from the engine**: the embedding sum and its norm, then each layer's
/// attention and feed-forward, each followed by its residual norm.
fn definition(block: &PostNormMetadata, named: &[(String, Vec<f32>)], tokens: &[u32]) -> Vec<f64> {
    let get = |name: &str| -> Vec<f64> {
        named
            .iter()
            .find(|(n, _)| n == name)
            .expect(name)
            .1
            .iter()
            .map(|v| f64::from(*v))
            .collect()
    };
    let (h, heads) = (block.hidden as usize, block.heads as usize);
    let d = h / heads;
    let eps = f64::from(f32::from_bits(block.epsilon_bits));
    let norm = |x: &mut [f64], prefix: &str| {
        let (w, b) = (
            get(&format!("{prefix}.weight")),
            get(&format!("{prefix}.bias")),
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
            get(&format!("{prefix}.weight")),
            get(&format!("{prefix}.bias")),
        );
        x.chunks_exact(columns)
            .flat_map(|row| {
                (0..rows)
                    .map(|r| {
                        b[r] + (0..columns)
                            .map(|c| w[r * columns + c] * row[c])
                            .sum::<f64>()
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    };
    let n = tokens.len();
    let (table, positions) = (get("token_embd.weight"), get("position_embd.weight"));
    let mut x: Vec<f64> = (0..n)
        .flat_map(|t| {
            let id = tokens[t] as usize;
            (0..h).map(move |i| (id, t, i))
        })
        .map(|(id, t, i)| table[id * h + i] + positions[t * h + i])
        .collect();
    norm(&mut x, "token_embd_norm");
    let f = block.feed_forward as usize;
    for layer in 0..block.layers {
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
            .map(|u| 0.5 * u * (1.0 + crate::whisper_engine::erf(u / std::f64::consts::SQRT_2)))
            .collect();
        let down = linear(&up, &p("ffn_down"), h, f);
        for (x, a) in x.iter_mut().zip(&down) {
            *x += a;
        }
        norm(&mut x, &p("layer_output_norm"));
    }
    x
}

/// **The engine answers the definition**: every hidden value of a seeded small encoder within `1e-4` of the `f64`
/// definition, at every SIMD level the host has, with the same bits at every level; a sequence's rows are the same
/// bits on a second call.
///
/// **Mutation caught.** Dropping the position row, the attention scale, either residual, a bias, or computing the
/// tanh GELU moves a value far past the bound.
#[test]
fn the_engine_answers_the_f64_definition_at_every_level() {
    let block = small();
    let (spans, file, named) = seeded(block.clone());
    let (metadata, weights, constants) = image(block.clone(), &spans, &file);
    let mut model = PostNormModel::from_resident(&metadata, &weights, &constants).expect("model");
    let tokens = [0_u32, 7, 39, 3, 3, 21, 2];
    let expected = definition(&block, &named, &tokens);
    let mut answers = Vec::new();
    let detected = Isa::detect();
    for level in detected.available_levels() {
        let isa = detected.restricted_to(level).expect("an available level");
        model.isa = isa;
        let hidden = model.encode(&tokens).expect("encode");
        assert_eq!(hidden.len(), tokens.len() * 32);
        for (index, (got, want)) in hidden.iter().zip(&expected).enumerate() {
            assert!(
                (f64::from(*got) - want).abs() < 1e-4,
                "{isa:?} value {index}: {got} against {want}"
            );
        }
        answers.push(hidden.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    }
    assert!(answers.windows(2).all(|pair| pair[0] == pair[1]));
    let again = model.encode(&tokens).expect("again");
    assert_eq!(
        answers[0],
        again.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn the_engine_refuses_what_it_cannot_encode() {
    let block = small();
    let (spans, file, _) = seeded(block.clone());
    let (metadata, weights, constants) = image(block.clone(), &spans, &file);
    let model = PostNormModel::from_resident(&metadata, &weights, &constants).expect("model");
    assert!(model.encode(&[]).is_err());
    assert!(model.encode(&[1; 13]).is_err(), "past the position table");
    assert!(model.encode(&[40]).is_err(), "past the vocabulary");
    assert!(model.encode(&[1; 12]).is_ok());
    // an image without the block, a short constants span, or a width the lanes do not cut
    let mut blockless = metadata.clone();
    blockless.post_norm = None;
    assert!(PostNormModel::from_resident(&blockless, &weights, &constants).is_err());
    assert!(PostNormModel::from_resident(&metadata, &weights, &constants[..64]).is_err());
    let odd = PostNormMetadata {
        hidden: 24,
        heads: 2,
        ..small()
    };
    let (spans, file, _) = seeded(odd.clone());
    let (metadata, weights, constants) = image(odd, &spans, &file);
    assert!(
        PostNormModel::from_resident(&metadata, &weights, &constants)
            .err()
            .is_some_and(|refusal| refusal.to_string().contains("whole sixteens"))
    );
}

/// **The converted Polish reranker answers the frozen Hugging Face logits** (ignored: it reads the 1.77 GB file).
/// The reference is `transformers`' f32 CPU run of the release, one pair a call
/// (`evidence/TF-P02-104/polish-reranker-reference-20261130/reference.txt`, its token ids included); the classifier
/// runs here in `f64` over the hidden row of the first position, as the host's will. Every logit agrees within `1e-4` (3e-5 measured)
/// and the pairs' order within each query is the reference's.
#[test]
#[ignore = "reads the converted Polish reranker from <test models>"]
fn the_reranker_answers_the_hugging_face_logits() {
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
    let file = std::fs::read(path).expect("the file");
    let (metadata, weights, constants) = image(block.clone(), &spans, &file);
    let model = PostNormModel::from_resident(&metadata, &weights, &constants).expect("model");
    let tensor = |name: &str| -> Vec<f64> {
        let span = spans.iter().find(|span| span.name == name).expect(name);
        file[span.offset as usize..(span.offset + span.length) as usize]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f64::from(f32::from_le_bytes(*word)))
            .collect()
    };
    let (dense, dense_bias) = (tensor("cls.dense.weight"), tensor("cls.dense.bias"));
    let (output, output_bias) = (tensor("cls.output.weight"), tensor("cls.output.bias"));
    let reference = include_str!(
        "../../../../evidence/TF-P02-104/polish-reranker-reference-20261130/reference.txt"
    );
    let mut by_query: std::collections::BTreeMap<&str, Vec<(f64, f64)>> = Default::default();
    for line in reference.lines().filter(|line| line.starts_with("rerank ")) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let want: f64 = fields[4]
            .strip_prefix("logit=")
            .expect("logit")
            .parse()
            .expect("a number");
        let ids: Vec<u32> = fields[6]
            .strip_prefix("ids=")
            .expect("ids")
            .split(',')
            .map(|id| id.parse().expect("an id"))
            .collect();
        let hidden = model.encode(&ids).expect("encode");
        let first: Vec<f64> = hidden[..1024].iter().map(|v| f64::from(*v)).collect();
        let pooled: Vec<f64> = (0..1024)
            .map(|r| {
                (dense_bias[r]
                    + (0..1024)
                        .map(|c| dense[r * 1024 + c] * first[c])
                        .sum::<f64>())
                .tanh()
            })
            .collect();
        let got = output_bias[0] + (0..1024).map(|c| output[c] * pooled[c]).sum::<f64>();
        println!(
            "{} {} tokens={} logit={got:.6} reference={want:.6}",
            fields[1],
            fields[2],
            ids.len()
        );
        assert!((got - want).abs() < 1e-4, "{line}: {got}");
        by_query.entry(fields[1]).or_default().push((got, want));
    }
    assert!(!by_query.is_empty());
    for pairs in by_query.values() {
        let order = |key: fn(&(f64, f64)) -> f64| {
            let mut index: Vec<usize> = (0..pairs.len()).collect();
            index.sort_by(|a, b| key(&pairs[*b]).total_cmp(&key(&pairs[*a])));
            index
        };
        assert_eq!(order(|pair| pair.0), order(|pair| pair.1));
    }
}
