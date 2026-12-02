// =============================================================================
// File: post_norm_reranker.rs
// Description: The post-norm encoder on a card (the Polish reranker, profile kind 15): the frozen Hugging Face logits of
//              the 13 reference pairs through the first position and the host's f64 classifier, and a sequence's rows the
//              same bits alone and beside other sequences in one pass.
// Example: cargo test --release -p tenta-backend-nvidia --test post_norm_reranker -- --ignored
// =============================================================================

#![cfg(any(target_os = "linux", windows))]

use tenta_backend_nvidia::driver::Driver;
use tenta_backend_nvidia::engine::EngineError;
use tenta_backend_nvidia::loader::GgufFile;
use tenta_backend_nvidia::post_norm::{NvidiaPostNormEngine, NvidiaPostNormShape};
use tenta_backend_nvidia::vision::{VisionMatrix, VisionTensors};
use tenta_device::plugin::repr::{
    ENCODE_OUTPUT_FIRST_HIDDEN, ENCODE_OUTPUT_HIDDEN, ENCODE_OUTPUT_MEAN_HIDDEN,
};

/// The converted file's `F32` tensors by their GGUF names.
struct Source(GgufFile);

impl Source {
    fn values(&mut self, name: &str) -> Result<Vec<f32>, EngineError> {
        Ok(self
            .0
            .read_tensor(name)
            .map_err(|error| EngineError(format!("{name}: {error}")))?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect())
    }
}

impl VisionTensors for Source {
    fn matrix(&mut self, name: &str) -> Result<VisionMatrix, EngineError> {
        let dims = self.0.tensors[name].dims.clone();
        let values = self.values(name)?;
        Ok(VisionMatrix {
            rows: dims[1] as usize,
            columns: dims[0] as usize,
            values,
        })
    }

    fn vector(&mut self, name: &str) -> Result<Vec<f32>, EngineError> {
        self.values(name)
    }
}

/// The 13 pairs of the frozen reference: `(query, document, ids, logit)`.
fn reference() -> Vec<(String, String, Vec<u32>, f64)> {
    include_str!("../../../../evidence/TF-P02-104/polish-reranker-reference-20261130/reference.txt")
        .lines()
        .filter(|line| line.starts_with("rerank "))
        .map(|line| {
            let fields: Vec<&str> = line.split_whitespace().collect();
            let logit = fields[4]
                .strip_prefix("logit=")
                .and_then(|value| value.parse().ok())
                .expect("a logit");
            let ids = fields[6]
                .strip_prefix("ids=")
                .expect("ids")
                .split(',')
                .map(|id| id.parse().expect("an id"))
                .collect();
            (fields[1].to_owned(), fields[2].to_owned(), ids, logit)
        })
        .collect()
}

/// **The reranker answers the frozen logits, and a sequence's rows are its bits in any pass** (ignored: a card and the
/// 1.77 GB file).
///
/// - Each pair's first position, through RoBERTa's head in `f64` as the host computes it, is within `2e-3` of
///   `transformers`' f32 logit, and each query's documents keep the reference's order.
/// - The 13 pairs in one pass answer each pair's bits alone, first position, last position and mean alike; every final
///   row of a pair is its bits alone, beside the others in two orders.
/// - **Mutation caught.** A product, norm or attention that reads another sequence's rows, or whose order follows the
///   pass's row count, moves a row of the batched passes.
#[test]
#[ignore = "a card and the converted Polish reranker from <test models>"]
fn the_reranker_answers_the_reference_and_its_rows_in_any_pass() {
    let path = tenta_test_models::path("bench/polish-reranker-roberta-v3-f32.gguf");
    let mut source = Source(GgufFile::open(path).expect("the converted reranker"));
    let shape = NvidiaPostNormShape {
        hidden: 1024,
        heads: 16,
        feed_forward: 4096,
        layers: 24,
        positions: 8192,
        vocabulary: source.0.tensors["token_embd.weight"].dims[1] as usize,
        epsilon: 1e-5,
    };
    let (dense, dense_bias) = (
        source.values("cls.dense.weight").expect("dense"),
        source.values("cls.dense.bias").expect("dense bias"),
    );
    let (output, output_bias) = (
        source.values("cls.output.weight").expect("output"),
        source.values("cls.output.bias").expect("output bias")[0],
    );
    let head = tenta_serving::encoder_model::FirstPositionClassifier::new(
        1024,
        dense,
        dense_bias,
        output,
        output_bias,
    )
    .expect("the head");
    let card = Driver::load().expect("driver").open(0).expect("card");
    let mut engine =
        NvidiaPostNormEngine::from_tensors(&card, shape, &mut source, shape.pass_rows())
            .expect("engine");
    let pairs = reference();
    assert_eq!(pairs.len(), 13);
    let inputs: Vec<&[u32]> = pairs.iter().map(|pair| pair.2.as_slice()).collect();

    // the logits, each pair alone
    let mut worst = 0.0_f64;
    let mut by_query: std::collections::BTreeMap<&str, Vec<(f64, f64)>> = Default::default();
    let mut alone = Vec::new();
    for (query, document, ids, want) in &pairs {
        let first = engine
            .answers(&[ids], ENCODE_OUTPUT_FIRST_HIDDEN)
            .expect("first")
            .remove(0);
        let got = f64::from(head.score(&first).expect("score"));
        println!(
            "{query} {document} tokens={} logit={got:.6} reference={want:.6}",
            ids.len()
        );
        worst = worst.max((got - want).abs());
        assert!(
            (got - want).abs() <= 2e-3,
            "{query} {document}: {got} against {want}"
        );
        by_query.entry(query).or_default().push((got, *want));
        alone.push(first);
    }
    println!("worst difference {worst:.2e}");
    for pairs in by_query.values() {
        let order = |key: fn(&(f64, f64)) -> f64| {
            let mut index: Vec<usize> = (0..pairs.len()).collect();
            index.sort_by(|a, b| key(&pairs[*b]).total_cmp(&key(&pairs[*a])));
            index
        };
        assert_eq!(order(|pair| pair.0), order(|pair| pair.1));
    }

    // the answers of one pass are each pair's alone
    let bits = |rows: &[f32]| rows.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let batched = engine
        .answers(&inputs, ENCODE_OUTPUT_FIRST_HIDDEN)
        .expect("batched first");
    for (one, many) in alone.iter().zip(&batched) {
        assert_eq!(
            bits(one),
            bits(many),
            "a first position moved in a pass of 13"
        );
    }
    let every: Vec<Vec<f32>> = inputs
        .iter()
        .map(|ids| engine.all_rows(&[ids]).expect("rows").remove(0))
        .collect();
    for output in [ENCODE_OUTPUT_HIDDEN, ENCODE_OUTPUT_MEAN_HIDDEN] {
        let many = engine.answers(&inputs, output).expect("batched");
        for ((rows, ids), answer) in every.iter().zip(&inputs).zip(&many) {
            let alone = engine.answers(&[ids], output).expect("alone").remove(0);
            assert_eq!(
                bits(&alone),
                bits(answer),
                "output {output} moved in a pass of 13"
            );
            if output == ENCODE_OUTPUT_HIDDEN {
                assert_eq!(bits(&rows[rows.len() - 1024..]), bits(answer));
            }
        }
    }
    // every row, beside the others in two orders
    let reversed: Vec<&[u32]> = inputs.iter().rev().copied().collect();
    for (order, pass) in [(false, inputs.clone()), (true, reversed)] {
        let mut rows = engine.all_rows(&pass).expect("a pass of 13");
        if order {
            rows.reverse();
        }
        for (alone, beside) in every.iter().zip(&rows) {
            assert_eq!(
                bits(alone),
                bits(beside),
                "a row moved beside other sequences"
            );
        }
    }
}
