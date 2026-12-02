// =============================================================================
// File: post_norm_card_tests.rs
// Description: The Polish reranker (profile kind 15, the post-norm cross-encoder) through the AMD plugin's words on the card: loaded as the host produces it, each reference pair's first hidden row (ABI 68) through RoBERTa's head in f64 held to the frozen Hugging Face logit and each query's order kept, every row the same bits alone and beside the other pairs in one word, and the rows against the CPU plugin's through the same words. Opens /dev/kfd and is ignored by the gate.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib post_norm_card -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::vision_card_tests::{Host, Resident};
use crate::kernels::post_norm_device_tests::{Head, converted, reference_pairs};
use tenta_device::plugin::hosting::TrustedModelTransport;
use tenta_device::plugin::repr::{EncodeInput, EncodeOutput};
use tenta_device::plugin::status::Status;

/// The reranker's width.
const HIDDEN: usize = 1024;

/// **The reranker loaded through the words** on `host` (the card's or the CPU's), over two seats at a
/// window of 512 positions, as the host's producer uploads it.
fn load(host: &mut Host) -> Resident {
    use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
    use tenta_serving::producer::ManifestProducer;
    let path = tenta_test_models::path("bench/polish-reranker-roberta-v3-f32.gguf");
    let mut original = ModelAdmissionBody::prepare();
    assert!(
        AdmittedModel::admit(&mut original, std::path::Path::new(path)),
        "admitted: {:?}",
        original.refusal().map(|cause| cause.to_string())
    );
    let model = std::rc::Rc::clone(original.model().expect("the admitted model"));
    let snapshot =
        tenta_serving::post_norm_artifact::post_norm_load_snapshot(&model).expect("the snapshot");
    let schema = ManifestProducer::decoder_binding_schema().expect("decode-v1");
    let produced = ManifestProducer::produce(&model, &schema).expect("a manifest");
    host.load(produced.manifest(), &snapshot, 512, 4096, 2, 512, |write| {
        produced
            .upload(&model, |chunk| {
                write(
                    chunk.component,
                    chunk.offset,
                    chunk.bytes,
                    chunk.hash.clone(),
                )
            })
            .map(|_| ())
    })
}

/// The first hidden rows of `sequences` asked in one encode word on `slot`.
fn first_rows(
    host: &mut Host,
    resident: &Resident,
    slot: u32,
    sequences: &[&[u32]],
) -> Result<Vec<Vec<f32>>, Status> {
    let seat = host.seat(resident, slot);
    let inputs: Vec<EncodeInput<'_>> = sequences
        .iter()
        .map(|tokens| EncodeInput {
            tokens,
            output: EncodeOutput::FirstHidden,
        })
        .collect();
    let mut rows = vec![vec![f32::from_bits(0x7fc1_2345); HIDDEN]; inputs.len()];
    let mut outputs: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
    let written = host
        .adapter
        .encode(resident.executable, &seat, &inputs, &mut outputs)
        .map_err(|refusal| refusal.status())?;
    assert_eq!(written, inputs.len() as u64);
    Ok(rows)
}

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

/// **The reranker through the AMD words**: every reference pair's logit within `2e-3` of the frozen
/// Hugging Face one and each query's order the reference's; each pair's first row the same bits alone
/// (on either seat) and beside the twelve others in one word; and the largest difference of a first
/// row from the CPU plugin's through the same words, printed.
///
/// **Mutation caught.** A chain that answered the last row for the first-position code, or a score
/// group chosen by the word's inputs, moves a logit past the bound or a row's bits.
#[test]
#[ignore = "opens /dev/kfd and reads the converted Polish reranker from <test models>"]
fn the_reranker_answers_the_hugging_face_logits_through_the_words() {
    let pairs = reference_pairs();
    let (_, spans, file) = converted();
    let head = Head::of(&file, &spans);
    let sequences: Vec<&[u32]> = pairs.iter().map(|pair| pair.3.as_slice()).collect();

    let mut card = Host::open();
    let resident = load(&mut card);
    let began = std::time::Instant::now();
    let together = first_rows(&mut card, &resident, 0, &sequences).expect("the pairs");
    let seconds = began.elapsed().as_secs_f64();
    let tokens: usize = sequences.iter().map(|tokens| tokens.len()).sum();
    println!(
        "post_norm_card pairs={} tokens={tokens} seconds={seconds:.4}",
        pairs.len()
    );
    let mut worst = 0.0_f64;
    let mut by_query: std::collections::BTreeMap<&str, Vec<(f64, f64)>> = Default::default();
    for (index, ((query, document, want, ids), row)) in pairs.iter().zip(&together).enumerate() {
        let got = head.logit(row);
        worst = worst.max((got - want).abs());
        println!(
            "post_norm_card {query} {document} tokens={} logit={got:.6} reference={want:.6} \
             difference={:.2e}",
            ids.len(),
            (got - want).abs()
        );
        assert!((got - want).abs() < 2e-3, "{query} {document}: {got}");
        by_query.entry(query).or_default().push((got, *want));
        let alone = first_rows(&mut card, &resident, (index % 2) as u32, &[ids]).expect("alone");
        assert_eq!(bits(&alone[0]), bits(row), "{query} {document} alone");
    }
    println!("post_norm_card worst_logit_difference={worst:.3e}");
    for pairs in by_query.values() {
        let order = |key: fn(&(f64, f64)) -> f64| {
            let mut index: Vec<usize> = (0..pairs.len()).collect();
            index.sort_by(|a, b| key(&pairs[*b]).total_cmp(&key(&pairs[*a])));
            index
        };
        assert_eq!(order(|pair| pair.0), order(|pair| pair.1));
    }

    // the CPU plugin's rows through the same words
    let mut cpu = Host::open_cpu();
    let oracle = load(&mut cpu);
    let rows = first_rows(&mut cpu, &oracle, 0, &sequences).expect("the CPU's pairs");
    let hidden = together
        .iter()
        .flatten()
        .zip(rows.iter().flatten())
        .map(|(card, cpu)| (f64::from(*card) - f64::from(*cpu)).abs())
        .fold(0.0, f64::max);
    let logits = together
        .iter()
        .zip(&rows)
        .map(|(card, cpu)| (head.logit(card) - head.logit(cpu)).abs())
        .fold(0.0, f64::max);
    println!(
        "post_norm_card against_cpu max_hidden_difference={hidden:.3e} \
         max_logit_difference={logits:.3e}"
    );
    assert!(hidden < 1e-2, "{hidden}");
}
