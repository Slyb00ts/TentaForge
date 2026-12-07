// =============================================================================
// File: routed_card_tests.rs
// Description: OLMoE-1B-7B through the plugin ABI on card 0 (ADR-0066, the AMD design note's slice
//              S7): the routed-experts manifest loaded under schedule class 4, its greedy tokens
//              against the CPU oracle's and llama.cpp's, a prompt row's logits against the oracle's,
//              prompt rows and decode rows alone against inside batches of 2, 8 and 32, and every
//              verify row against its single step, bit for bit.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib plugin::routed_card_tests -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **What the routed engine promises through the words** (design note §6, slice S7):
//!
//! - The frozen OLMoE file, produced by `ManifestProducer::produce_routed` (every expert tensor
//!   transcoded plane by plane into the interleaved resident layout) and loaded through
//!   `begin_model_load` / `write_model_chunk` / `seal_model` under schedule class 4, answers the
//!   prompt `"The capital of France is"` with the eight greedy tokens the CPU oracle and llama.cpp
//!   b12102 chose ([`GREEDY`], `evidence/TF-P02-104/olmoe-cpu-oracle-20261105.md`).
//! - The prompt's last row is within [`LOGIT_BOUND`] of the CPU oracle's row, every one of the
//!   50,304 logits, when the oracle's row has been written to [`oracle_row_path`] by
//!   [`the_oracle_writes_the_prompts_last_row`] (a CPU test, run apart from the card).
//! - A prompt chunk's deciding row is the same bits alone and packed with other seats' chunks in one
//!   `prefill_rows` call of 2, 8 and 32 chunks; a decode row is the same bits alone and inside a
//!   `step_rows` call of 2, 8 and 32 seats; every `verify_rows` row is the bits of the single step
//!   of the same token at the same position.
//!
//! The tests are SKIPPED (they print so and pass) when the frozen file is absent.

use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Instant;

use super::executor;
use super::vision_card_tests::{Host, Resident, argmax, path};
use tenta_device::plugin::hosting::{BackendAdapter, TrustedModelTransport};
use tenta_device::plugin::repr::{
    BatchedStepRepr, CommitVerifiedRepr, PrefillChunkInput, VerifyRunInput,
};
use tenta_execution_artifact::BindingSchemaExpectation;
use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
use tenta_serving::producer::ManifestProducer;

/// The frozen OLMoE file (`releases::OLMOE_1B_7B_Q4_K_M`).
fn model_file() -> &'static str {
    tenta_test_models::path("olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf")
}
/// `"The capital of France is"` in OLMoE's vocabulary, as llama.cpp b12102 tokenizes it (no BOS).
const PROMPT: [u32; 5] = [510, 5347, 273, 6181, 310];
/// The CPU oracle's greedy tokens on [`PROMPT`], and llama.cpp b12102's: `" Paris.\n\nThe currency
/// of France"`.
const GREEDY: [u32; 8] = [7785, 15, 187, 187, 510, 14731, 273, 6181];
/// **The bound a prompt row's logits keep to the oracle's**: the largest absolute difference over
/// the row, relative to the largest absolute logit of the oracle's row. The card computes the
/// products over half-precision activations and caches the keys and values in half precision; the
/// oracle is single precision throughout (ADR-0066 §3: an agreement bound, not bit equality). The
/// first run measured 1.02e-3 (0.0149 of a peak of 14.57); the bound is five times that.
const LOGIT_BOUND: f64 = 5e-3;

/// **llama.cpp b12102's greedy answer to a prompt** (CPU, `-ngl 0`, `top_k = 1`, 16 tokens, its own
/// `/tokenize` without special tokens; recorded 2026-11-05 from
/// `llama-server`), and the gap between its two most likely tokens at
/// each step (`n_probs = 2`, a log-probability difference). A forensic reference (ADR-0066 §3): its
/// products quantize the activations to `Q8_K`, so a step it decides by less than
/// [`NEAR_TIE`] may go either way.
struct LlamaGreedy {
    prompt: &'static str,
    tokens: &'static [u32],
    greedy: [u32; 16],
    margins: [f32; 16],
}

/// The gap below which llama.cpp's choice is a near tie the card may decide otherwise.
const NEAR_TIE: f32 = 0.1;

const LLAMA_GREEDY: [LlamaGreedy; 8] = [
    LlamaGreedy {
        prompt: "The capital of France is",
        tokens: &[510, 5347, 273, 6181, 310],
        greedy: [
            7785, 15, 187, 187, 510, 14731, 273, 6181, 310, 14029, 15, 187, 187, 510, 3072, 273,
        ],
        margins: [
            3.131, 0.592, 0.400, 1.769, 1.087, 0.238, 2.289, 7.245, 8.306, 0.415, 0.849, 4.595,
            7.657, 1.178, 0.754, 6.248,
        ],
    },
    LlamaGreedy {
        prompt: "Water boils at a temperature of",
        tokens: &[26042, 1766, 3683, 387, 247, 3276, 273],
        greedy: [
            2233, 7759, 330, 1241, 3750, 313, 17223, 7759, 401, 39114, 23867, 10, 387, 2629, 22018,
            3473,
        ],
        margins: [
            3.537, 1.088, 3.596, 8.010, 11.332, 0.182, 7.075, 4.325, 7.513, 7.137, 12.310, 1.398,
            1.510, 1.307, 3.154, 8.764,
        ],
    },
    LlamaGreedy {
        prompt: "The three primary colors are",
        tokens: &[510, 1264, 3625, 9830, 403],
        greedy: [
            2502, 13, 4797, 13, 285, 8862, 15, 2053, 9830, 403, 908, 281, 2794, 512, 643, 9830,
        ],
        margins: [
            2.351, 6.548, 1.362, 2.618, 5.926, 4.215, 2.912, 1.144, 1.553, 1.555, 0.889, 1.538,
            2.043, 0.480, 0.694, 2.790,
        ],
    },
    LlamaGreedy {
        prompt: "In 1969, the first person to walk on the Moon was",
        tokens: &[
            688, 16648, 13, 253, 806, 1436, 281, 2940, 327, 253, 16363, 369,
        ],
        greedy: [
            26298, 29915, 15, 754, 12293, 562, 273, 253, 34197, 1903, 39761, 274, 30073, 285, 4830,
            253,
        ],
        margins: [
            4.303, 6.062, 0.900, 1.581, 1.096, 0.738, 4.136, 4.039, 0.869, 2.198, 0.175, 13.442,
            4.275, 1.158, 1.982, 7.313,
        ],
    },
    LlamaGreedy {
        prompt: "A haiku about autumn leaves:",
        tokens: &[34, 419, 38559, 670, 25986, 6505, 27],
        greedy: [
            187, 187, 4015, 3465, 2965, 751, 8762, 1258, 1582, 187, 2973, 641, 6890, 13, 10805,
            1066,
        ],
        margins: [
            5.147, 2.059, 0.338, 5.828, 1.638, 0.059, 0.866, 3.816, 11.038, 0.995, 0.220, 5.227,
            0.145, 1.889, 1.059, 0.964,
        ],
    },
    LlamaGreedy {
        prompt: "def fibonacci(n):",
        tokens: &[1545, 5713, 251, 42401, 9, 79, 2262],
        greedy: [
            187, 50274, 338, 295, 11049, 470, 27, 187, 50270, 2309, 470, 187, 50274, 44779, 295,
            2295,
        ],
        margins: [
            3.158, 3.229, 0.559, 7.940, 0.158, 1.032, 6.430, 5.332, 4.767, 4.735, 1.053, 5.417,
            9.458, 3.618, 10.185, 4.479,
        ],
    },
    LlamaGreedy {
        prompt: "The chemical symbol for gold is",
        tokens: &[510, 5793, 9484, 323, 5328, 310],
        greedy: [
            18940, 15, 7284, 310, 247, 5793, 3284, 342, 253, 13805, 1180, 11275, 285, 253, 13805,
            2801,
        ],
        margins: [
            1.250, 0.447, 0.854, 2.553, 2.887, 3.843, 8.391, 3.280, 2.707, 1.285, 8.591, 3.673,
            0.575, 2.613, 0.714, 0.001,
        ],
    },
    LlamaGreedy {
        prompt: "Translate to German: Good morning, how are you?",
        tokens: &[
            6189, 12579, 281, 5685, 27, 7088, 4131, 13, 849, 403, 368, 32,
        ],
        greedy: [
            187, 187, 8620, 4131, 13, 849, 403, 368, 32, 187, 187, 22353, 44546, 187, 187, 50208,
        ],
        margins: [
            1.025, 3.856, 0.020, 3.644, 3.673, 2.715, 7.121, 6.543, 5.120, 2.060, 3.349, 0.471,
            0.928, 2.249, 6.143, 0.259,
        ],
    },
];

/// Where the oracle's last prompt row is written and read.
fn oracle_row_path() -> PathBuf {
    path(
        "TENTA_OLMOE_ORACLE_ROW",
        tenta_test_models::path("a23-raw/olmoe-oracle-prompt-row.f32"),
    )
}

pub(super) fn model_path() -> Option<PathBuf> {
    let file = path("TENTA_OLMOE_GGUF", model_file());
    if file.exists() {
        Some(file)
    } else {
        println!("routed_card_tests SKIPPED: {} is not here", file.display());
        None
    }
}

/// **OLMoE loaded through the words over `seats` seats of `context` positions**: admitted,
/// produced under the `decode-routed` binding and uploaded chunk by chunk.
pub(super) fn load_olmoe(
    host: &mut Host,
    file: &Path,
    seats: u32,
    context: u64,
) -> (Resident, usize) {
    let (text, vocabulary, _) = load_olmoe_shaped(host, file, seats, context);
    (text, vocabulary)
}

/// [`load_olmoe`], with the shape the load began with.
fn load_olmoe_shaped(
    host: &mut Host,
    file: &Path,
    seats: u32,
    context: u64,
) -> (Resident, usize, tenta_device::plugin::repr::ModelShapeRepr) {
    let began = Instant::now();
    let mut original = ModelAdmissionBody::prepare();
    assert!(
        AdmittedModel::admit(&mut original, file),
        "{:?}",
        original.refusal()
    );
    let model = Rc::clone(original.model().expect("the admitted model"));
    let schema = ManifestProducer::routed_decoder_binding_schema().expect("the routed schema");
    let expected = BindingSchemaExpectation {
        id: schema.id().as_str().to_owned(),
        version: schema.version().get(),
        hash: schema.canonical_hash().clone(),
    };
    let resident =
        tenta_serving::moe_artifact::moe_resident_of(&model, &expected).expect("the metadata");
    let vocabulary = resident.metadata.shape.vocabulary;
    let snapshot = resident.load_snapshot().expect("the snapshot");
    let produced = ManifestProducer::produce_routed(&model, &schema).expect("the routed manifest");
    assert_eq!(produced.manifest().schedule_class, 4);
    println!(
        "routed load produced_s={:.1} weights={}",
        began.elapsed().as_secs_f64(),
        produced.weight_arena_bytes()
    );
    let text = host.load_spanning(
        produced.manifest(),
        &snapshot,
        context,
        vocabulary as u64 * 4,
        seats,
        crate::kernels::working::CHUNK_TOKENS as u64,
        false,
        |write| {
            produced
                .upload(&model, |chunk| -> Result<(), Box<dyn std::error::Error>> {
                    write(chunk.component, chunk.offset, chunk.bytes, chunk.hash)
                        .map_err(|error| format!("{error:?}"))?;
                    Ok(())
                })
                .expect("every chunk was written");
            Ok(())
        },
    );
    println!("routed load sealed_s={:.1}", began.elapsed().as_secs_f64());
    (text, vocabulary, snapshot.shape)
}

/// **OLMoE loaded through the words as a tensor group** (ADR-0049 amendment of 2026-12-07), over
/// the host's group (`tensor`: a span of the host's cards; an emulated host's ranks otherwise), with
/// three chat prompts in OLMoE's template: the loader the group twins read.
pub(super) fn try_load_olmoe_spanning(
    host: &mut Host,
    file: &Path,
    seats: u32,
    context: u64,
    tensor: bool,
) -> Result<super::async_card_tests::LoadedQwen, super::async_card_tests::SealRefused> {
    use tenta_serving::ports::{PromptEncoder, PromptText};
    let mut original = ModelAdmissionBody::prepare();
    assert!(
        AdmittedModel::admit(&mut original, file),
        "{:?}",
        original.refusal()
    );
    let model = Rc::clone(original.model().expect("the admitted model"));
    let schema = ManifestProducer::routed_decoder_binding_schema().expect("the routed schema");
    let expected = BindingSchemaExpectation {
        id: schema.id().as_str().to_owned(),
        version: schema.version().get(),
        hash: schema.canonical_hash().clone(),
    };
    let resident =
        tenta_serving::moe_artifact::moe_resident_of(&model, &expected).expect("the metadata");
    let vocabulary = resident.metadata.shape.vocabulary;
    let snapshot = resident.load_snapshot().expect("the snapshot");
    let produced = ManifestProducer::produce_routed(&model, &schema).expect("the routed manifest");
    let text = host.try_load_spanning(
        produced.manifest(),
        &snapshot,
        context,
        vocabulary as u64 * 4,
        seats,
        crate::kernels::working::CHUNK_TOKENS as u64,
        tensor,
        |write| {
            produced
                .upload(&model, |chunk| -> Result<(), Box<dyn std::error::Error>> {
                    write(chunk.component, chunk.offset, chunk.bytes, chunk.hash)
                        .map_err(|error| format!("{error:?}"))?;
                    Ok(())
                })
                .expect("every chunk was written");
            Ok(())
        },
    )?;
    let encoder = model.encoder_without_framing().expect("an encoder");
    let prompts = [
        "Explain in two sentences why the sky is blue at noon and red at sunset.",
        "Write a short poem about a lighthouse keeper who counts the waves every night.",
        "List three differences between a compiler and an interpreter, briefly.",
    ]
    .iter()
    .map(|question| {
        encoder
            .encode(&PromptText::markup(&format!(
                "<|endoftext|><|user|>\n{question}\n<|assistant|>\n"
            )))
            .expect("encoded")
    })
    .collect();
    Ok((text, vocabulary, prompts))
}

/// The device's reason for the last refusal (ABI 42), for a failed word's message.
fn reason(host: &mut Host) -> String {
    let device = host.device;
    match host.adapter.refusal_reason(device) {
        Ok(record) => String::from_utf8_lossy(
            record
                .detail
                .get(..record.detail_len as usize)
                .unwrap_or_default(),
        )
        .into_owned(),
        Err(error) => format!("no reason: {error:?}"),
    }
}

fn bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|value| value.to_bits()).collect()
}

fn step(slot: u32, token: u32, position: u64) -> BatchedStepRepr {
    BatchedStepRepr {
        struct_size: std::mem::size_of::<BatchedStepRepr>(),
        slot,
        token,
        position,
    }
}

/// `step_rows` of `steps`, every row.
fn step_rows(
    host: &mut Host,
    text: &Resident,
    steps: &[BatchedStepRepr],
    vocabulary: usize,
) -> Vec<Vec<f32>> {
    let mut rows = vec![vec![0.0_f32; vocabulary]; steps.len()];
    let mut presence = vec![0_u8; steps.len()];
    let seat = host.seat(text, 0);
    {
        let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        host.adapter
            .step_rows(text.executable, &seat, steps, &mut views, &mut presence)
            .expect("a step");
    }
    assert!(presence.iter().all(|mark| *mark == 1));
    rows
}

/// One `prefill_rows` call of `chunks` (slot, tokens), each from position zero and deciding.
fn prefill_rows(
    host: &mut Host,
    text: &Resident,
    chunks: &[(u32, &[u32])],
    vocabulary: usize,
) -> Vec<Vec<f32>> {
    let inputs: Vec<PrefillChunkInput<'_>> = chunks
        .iter()
        .map(|(slot, tokens)| PrefillChunkInput {
            slot: *slot,
            decides: true,
            decode_row: false,
            first_position: 0,
            tokens,
            prompt_end: tokens.len() as u64,
        })
        .collect();
    let mut rows = vec![vec![0.0_f32; vocabulary]; chunks.len()];
    let seat = host.seat(text, 0);
    {
        let mut views: Vec<&mut [f32]> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        host.adapter
            .prefill_rows(text.executable, &seat, &inputs, &mut views)
            .expect("a prefill");
    }
    rows
}

/// A prompt of `length` tokens for seat `index`: [`PROMPT`] and then ordinary tokens.
fn prompt_of(index: usize, length: usize) -> Vec<u32> {
    PROMPT
        .iter()
        .copied()
        .chain((0..).map(|at| 300 + ((index * 131 + at * 17) % 20_000) as u32))
        .take(length)
        .collect()
}

/// **The oracle's last prompt row**, written for the card test to read (a CPU test: no card). The
/// oracle's release build takes about six minutes on three threads.
#[test]
#[ignore = "reads the 4.2 GB OLMoE file and runs the CPU oracle (release build, about 6 minutes)"]
fn the_oracle_writes_the_prompts_last_row() {
    let Some(file) = model_path() else {
        return;
    };
    let began = Instant::now();
    let reference = tenta_reference::gguf::ReferenceGguf::open(&file).expect("the file");
    let workers = std::num::NonZeroUsize::new(3).expect("three");
    let model = tenta_reference::olmoe::OlmoeModel::load(&reference, workers).expect("the oracle");
    let mut session = model.session();
    let row = session.feed(&model, &PROMPT).expect("the prompt");
    let out = oracle_row_path();
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent).expect("the raw directory");
    }
    let raw: Vec<u8> = row.iter().flat_map(|value| value.to_le_bytes()).collect();
    std::fs::write(&out, raw).expect("written");
    println!(
        "routed oracle row argmax={} first={:?} written={} seconds={:.1}",
        argmax(&row),
        &row[..8],
        out.display(),
        began.elapsed().as_secs_f64()
    );
    assert_eq!(argmax(&row), GREEDY[0]);
}

/// **OLMoE through the plugin ABI, its greedy tokens and the oracle's row** (ADR-0066 test 8's
/// card side): the prompt prefilled, seven single steps, the eight tokens the oracle and llama.cpp
/// chose; the prompt's last row within [`LOGIT_BOUND`] of the oracle's when its row is on disk; the
/// decode speed of the eight steps printed (diagnostic).
///
/// **Mutation caught:** a routed layer read as a dense feed-forward, a router or an expert plane
/// read at the wrong offset, a per-head query norm in place of the whole-vector one, or the decode
/// attention's records naming another seat's row: each changes the tokens or moves the row past
/// the bound.
#[test]
#[ignore = "opens /dev/kfd and needs the 4.2 GB OLMoE file; card 0 under its lock"]
fn olmoe_answers_the_oracles_greedy_tokens_through_the_words() {
    let Some(file) = model_path() else {
        return;
    };
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open();
    // **What this process already holds on the card** before the load: the ledger's working set
    // is everything the process put on the card less this model's weights and cache, so memory an
    // earlier test of the same process keeps for the process's life (a peer-mapped buffer is never
    // freed, ADR-0032) is in it too. The plan predicts this model's own share; parked units are
    // counted where the ledger is read, since a load may retire them first.
    let card = crate::submit::NativeContext::open_primary().expect("the primary card");
    let parked_before = card.retention_report().parked_on_the_card();
    let held_before = card.resident().on_the_card() - parked_before;
    let (text, vocabulary, shape) = load_olmoe_shaped(&mut host, &file, 4, 4_096);
    // **The ledger holds what the placement words predicted** (design note test 5): the working
    // set the engine opened, read off the card, is the plan's figure for four seats over the window
    let ledger = host
        .adapter
        .get_placement_ledger(&host.seat(&text, 0))
        .expect("the ledger");
    let predicted = host
        .adapter
        .working_set(
            host.device,
            &shape,
            4,
            4_096,
            crate::kernels::working::CHUNK_TOKENS as u64,
        )
        .expect("the working set");
    println!(
        "routed ledger weights={} weights_on_card={} cache={} working={} predicted={} \
         predicted_allocations={} consistent={} held_before={held_before} parked={}",
        ledger.weights,
        ledger.weights_on_card,
        ledger.cache,
        ledger.working,
        predicted.bytes,
        predicted.allocations,
        ledger.consistent,
        ledger.parked_card
    );
    // (the card's figure is its weights, not its allocation: TF-P02-139)
    assert_eq!(
        ledger.weights_on_card, ledger.weights,
        "the model is whole on the card"
    );
    // **The arena's rounding is in the residue.** The weight arena is backed by whole pages and the
    // ledger names the card's part of it as its weights alone (TF-P02-139), so the bytes past the
    // arena's length, up to its page, are held on the card under no name and land in `working`.
    // This file's 4,202,809,344 bytes end 2,048 short of a page.
    let page = crate::memory::PAGE_BYTES;
    let arena_rounding = ledger.weights.next_multiple_of(page) - ledger.weights;
    assert_eq!(
        ledger.working,
        predicted.bytes + arena_rounding + held_before + ledger.parked_card,
        "the ledger's working set: the plan's figure and the weight arena's rounding beside what \
         the process held before the load"
    );
    host.fresh_seat(&text, 0, 64);
    let row = match host.prompt(&text, 0, &PROMPT, 256, vocabulary) {
        Ok(row) => row,
        Err(status) => panic!("the prompt: {status:?}: {}", reason(&mut host)),
    };
    let mut tokens = vec![argmax(&row)];
    let began = Instant::now();
    for index in 0..GREEDY.len() - 1 {
        let next = match host.step(
            &text,
            0,
            tokens[index],
            (PROMPT.len() + index) as u64,
            vocabulary,
        ) {
            Ok(row) => row,
            Err(status) => panic!("a step: {status:?}: {}", reason(&mut host)),
        };
        tokens.push(argmax(&next));
    }
    let seconds = began.elapsed().as_secs_f64();
    println!(
        "routed greedy={tokens:?} oracle={GREEDY:?} decode_tokens_per_s={:.1} (diagnostic, one \
         seat, a step a call with the whole row read back)",
        (GREEDY.len() - 1) as f64 / seconds
    );
    let mut ranked: Vec<usize> = (0..row.len()).collect();
    ranked.sort_by(|a, b| row[*b].total_cmp(&row[*a]).then(a.cmp(b)));
    println!(
        "routed prompt row first={:?} top5={:?}",
        &row[..8],
        ranked[..5]
            .iter()
            .map(|token| (*token, row[*token]))
            .collect::<Vec<_>>()
    );
    match std::fs::read(oracle_row_path()) {
        Ok(raw) => {
            let oracle: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect();
            assert_eq!(oracle.len(), vocabulary);
            let peak = oracle
                .iter()
                .map(|value| f64::from(*value).abs())
                .fold(0.0, f64::max);
            let (mut worst, mut at) = (0.0_f64, 0);
            for (index, (card, cpu)) in row.iter().zip(&oracle).enumerate() {
                let error = (f64::from(*card) - f64::from(*cpu)).abs();
                if error > worst {
                    (worst, at) = (error, index);
                }
            }
            println!(
                "routed prompt row vs oracle max_abs={worst:.6} at={at} peak={peak:.6} \
                 relative={:.3e} bound={LOGIT_BOUND:e}",
                worst / peak
            );
            assert!(worst / peak <= LOGIT_BOUND, "{worst} of {peak}");
        }
        Err(error) => println!(
            "routed prompt row vs oracle NOT COMPARED: {} ({error})",
            oracle_row_path().display()
        ),
    }
    assert_eq!(tokens, GREEDY.to_vec());
}

/// **Eight prompts' greedy answers against llama.cpp b12102's** (ADR-0066 test 8, forensic): each
/// prompt prefilled on a seat of its own and sixteen tokens chosen a step at a time; the tokens
/// must agree with [`LLAMA_GREEDY`] up to the first step llama.cpp decided by less than
/// [`NEAR_TIE`] (after it the two answers continue different texts), and the agreement over all
/// 128 tokens is printed.
///
/// **Mutation caught:** what the single-prompt test catches, on seven more prompts and sixteen
/// tokens each (code, a list, a translation).
#[test]
#[ignore = "opens /dev/kfd and needs the 4.2 GB OLMoE file; card 0 under its lock"]
fn olmoe_answers_llama_cpps_greedy_tokens_on_eight_prompts() {
    let Some(file) = model_path() else {
        return;
    };
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open();
    let (text, vocabulary) = load_olmoe(&mut host, &file, 8, 512);
    let (mut agreeing, mut total) = (0, 0);
    for (slot, case) in LLAMA_GREEDY.iter().enumerate() {
        let slot = slot as u32;
        host.fresh_seat(&text, slot, 64);
        let row = match host.prompt(&text, slot, case.tokens, 256, vocabulary) {
            Ok(row) => row,
            Err(status) => panic!("{}: {status:?}: {}", case.prompt, reason(&mut host)),
        };
        let mut tokens = vec![argmax(&row)];
        while tokens.len() < case.greedy.len() {
            let position = (case.tokens.len() + tokens.len() - 1) as u64;
            let next = host
                .step(
                    &text,
                    slot,
                    *tokens.last().expect("a token"),
                    position,
                    vocabulary,
                )
                .expect("a step");
            tokens.push(argmax(&next));
        }
        let decided = case
            .margins
            .iter()
            .position(|margin| *margin < NEAR_TIE)
            .unwrap_or(case.greedy.len());
        let same = tokens
            .iter()
            .zip(&case.greedy)
            .take_while(|(card, llama)| card == llama)
            .count();
        agreeing += tokens
            .iter()
            .zip(&case.greedy)
            .filter(|(card, llama)| card == llama)
            .count();
        total += tokens.len();
        println!(
            "routed llama.cpp prompt={:?} card={tokens:?} llama={:?} agreeing_prefix={same} \
             first_near_tie={decided}",
            case.prompt, case.greedy
        );
        assert!(
            same >= decided,
            "{:?}: the card left llama.cpp's answer at step {same}, before its first near tie at \
             {decided}",
            case.prompt
        );
    }
    println!("routed llama.cpp agreement={agreeing}/{total}");
}

/// **A row's bits are its own: a prompt chunk alone and packed with 2, 8 and 32 seats' chunks, a
/// decode row alone and inside steps of 2, 8 and 32 seats, and every verify row against its single
/// step** (ADR-0066 test 2 through the words; CLAUDE.md "One path, extended").
///
/// Thirty-two seats hold prompts of 5 to 160 tokens (each from position zero, a chunk a call):
/// alone, each answers a deciding row; then the same prompts, cut back to nothing, are prefilled
/// in calls of 2, 8 and 32 chunks and every row is compared. Each seat then steps its greedy token
/// alone (cut back to its prompt between), and inside steps of 2, 8 and 32 seats. Finally four
/// seats verify runs of 4 tokens in one call; each row equals the single step of that token at that
/// position after the earlier ones, and the commit keeps every token.
///
/// **Mutation caught:** a sort, gather or combine that lets a row read a neighbour, a grid that
/// moves with the routing, a decode record of another row, or a verify row attended at the run's
/// first position.
#[test]
#[ignore = "opens /dev/kfd and needs the 4.2 GB OLMoE file; card 0 under its lock"]
fn olmoe_rows_are_their_own_alone_in_batches_and_as_verify_rows() {
    const SEATS: usize = 32;
    let Some(file) = model_path() else {
        return;
    };
    let _lock = executor::plugin_lock();
    executor::reset();
    let mut host = Host::open();
    let (text, vocabulary) = load_olmoe(&mut host, &file, SEATS as u32, 512);
    let prompts: Vec<Vec<u32>> = (0..SEATS)
        .map(|index| prompt_of(index, 5 + (index * 37) % 156))
        .collect();
    let fresh = |host: &mut Host, slot: usize| {
        host.fresh_seat(&text, slot as u32, 256);
    };
    // ---- prompt rows alone ------------------------------------------------------------------
    let mut alone = Vec::with_capacity(SEATS);
    for (slot, prompt) in prompts.iter().enumerate() {
        fresh(&mut host, slot);
        let row = prefill_rows(&mut host, &text, &[(slot as u32, prompt)], vocabulary);
        alone.push(row.into_iter().next().expect("a row"));
    }
    // ---- prompt rows packed -----------------------------------------------------------------
    for count in [2_usize, 8, 32] {
        let chosen: Vec<usize> = (0..count)
            .map(|index| (index * 7 + count) % SEATS)
            .collect();
        let mut chosen = chosen;
        chosen.sort_unstable();
        chosen.dedup();
        for slot in &chosen {
            fresh(&mut host, *slot);
        }
        let chunks: Vec<(u32, &[u32])> = chosen
            .iter()
            .map(|slot| (*slot as u32, prompts[*slot].as_slice()))
            .collect();
        let rows = prefill_rows(&mut host, &text, &chunks, vocabulary);
        let differing: usize = chosen
            .iter()
            .zip(&rows)
            .map(|(slot, row)| {
                bits(row)
                    .iter()
                    .zip(bits(&alone[*slot]))
                    .filter(|(a, b)| **a != *b)
                    .count()
            })
            .sum();
        println!(
            "routed prompt rows packed={} differing={differing}",
            chosen.len()
        );
        assert_eq!(differing, 0, "a packed call of {} chunks", chosen.len());
    }
    // every seat stands at its prompt again (the last packed call wrote all 32)
    let next: Vec<u32> = alone.iter().map(|row| argmax(row)).collect();
    let at: Vec<u64> = prompts.iter().map(|prompt| prompt.len() as u64).collect();
    let rewind = |host: &mut Host, slot: usize| {
        host.adapter
            .truncate_seat(&host.seat(&text, slot as u32), at[slot])
            .expect("cut back to the prompt");
    };
    // ---- decode rows alone ------------------------------------------------------------------
    let mut stepped = Vec::with_capacity(SEATS);
    for slot in 0..SEATS {
        rewind(&mut host, slot);
        let row = step_rows(
            &mut host,
            &text,
            &[step(slot as u32, next[slot], at[slot])],
            vocabulary,
        );
        stepped.push(row.into_iter().next().expect("a row"));
    }
    // ---- decode rows inside steps -----------------------------------------------------------
    for count in [2_usize, 8, 32] {
        let chosen: Vec<usize> = (0..count).map(|index| (index * 5 + 3) % SEATS).collect();
        for slot in &chosen {
            rewind(&mut host, *slot);
        }
        let steps: Vec<BatchedStepRepr> = chosen
            .iter()
            .map(|slot| step(*slot as u32, next[*slot], at[*slot]))
            .collect();
        let began = Instant::now();
        let rows = step_rows(&mut host, &text, &steps, vocabulary);
        let seconds = began.elapsed().as_secs_f64();
        let differing: usize = chosen
            .iter()
            .zip(&rows)
            .map(|(slot, row)| {
                bits(row)
                    .iter()
                    .zip(bits(&stepped[*slot]))
                    .filter(|(a, b)| **a != *b)
                    .count()
            })
            .sum();
        println!(
            "routed decode rows step={count} differing={differing} step_ms={:.1} (diagnostic)",
            seconds * 1e3
        );
        assert_eq!(differing, 0, "a step of {count} seats");
    }
    // ---- verify rows against single steps ---------------------------------------------------
    let runs: Vec<(usize, Vec<u32>)> = [1_usize, 6, 13, 30]
        .iter()
        .map(|slot| {
            let run: Vec<u32> = std::iter::once(next[*slot])
                .chain((0..3).map(|at| 400 + (*slot * 11 + at * 101) as u32))
                .collect();
            (*slot, run)
        })
        .collect();
    let mut singles: Vec<Vec<f32>> = Vec::new();
    for (slot, run) in &runs {
        rewind(&mut host, *slot);
        for (offset, token) in run.iter().enumerate() {
            let row = step_rows(
                &mut host,
                &text,
                &[step(*slot as u32, *token, at[*slot] + offset as u64)],
                vocabulary,
            );
            singles.extend(row);
        }
        rewind(&mut host, *slot);
    }
    let inputs: Vec<VerifyRunInput<'_>> = runs
        .iter()
        .map(|(slot, run)| VerifyRunInput {
            slot: *slot as u32,
            first_position: at[*slot],
            tokens: run,
        })
        .collect();
    let mut verified = vec![vec![0.0_f32; vocabulary]; singles.len()];
    let seat = host.seat(&text, 0);
    {
        let mut views: Vec<&mut [f32]> = verified.iter_mut().map(Vec::as_mut_slice).collect();
        if let Err(error) = host
            .adapter
            .verify_rows(text.executable, &seat, &inputs, &mut views)
        {
            drop(views);
            panic!("verify_rows: {error:?}: {}", reason(&mut host));
        }
    }
    let differing: usize = verified
        .iter()
        .zip(&singles)
        .map(|(row, single)| {
            bits(row)
                .iter()
                .zip(bits(single))
                .filter(|(a, b)| **a != *b)
                .count()
        })
        .sum();
    println!(
        "routed verify rows={} differing={differing}",
        verified.len()
    );
    let commits: Vec<CommitVerifiedRepr> = runs
        .iter()
        .map(|(slot, run)| CommitVerifiedRepr {
            struct_size: std::mem::size_of::<CommitVerifiedRepr>(),
            slot: *slot as u32,
            reserved: 0,
            kept: run.len() as u64,
        })
        .collect();
    host.adapter
        .commit_verified(&seat, &commits)
        .expect("every run kept");
    assert_eq!(differing, 0, "a verify row differs from its single step");
}
