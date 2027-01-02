// =============================================================================
// File: real_model_tests.rs
// Description: The dense Metal engine on a real model through the plugin tables, on the M4: Bielik
//              7B loaded through group 13 and stepped through group 4 — the frozen tokens, the
//              step refusals that must not move the seat, the replay and watermark rules, and host
//              records that stay bounded however many steps are served (ADR-0036).
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu real_model -- --ignored
// =============================================================================

//! **Ignored, and loud when the file is missing.** The test reads a 4.5 GB model, so it runs only
//! when asked (`--ignored`); asked, it fails naming the path it looked for rather than passing
//! with nothing checked. The path is `bielik-7b-Q4_K_M.gguf` of the test models' directory.

use std::path::{Path, PathBuf};
use std::rc::Rc;

use crate::device_tests::DEVICE;
use crate::executor;
use crate::hosting;
use crate::plugin;
use tenta_device::plugin::api::{BackendCreateInfo, ExecuteInfoRepr};
use tenta_device::plugin::conformance::{self, ConformanceWorld};
use tenta_device::plugin::error::PluginResult;
use tenta_device::plugin::hosting::{
    BackendAdapter, ExecutionBuffers, InProcessAdapter, SourceModelBeginReply,
    SourceParentInstallReply, TrustedModelTransport,
};
use tenta_device::plugin::registry::AdapterRegistry;
use tenta_device::plugin::repr::{
    ArtifactRepr, BatchedStepRepr, ContentHashRepr, DeviceHandle, EventHandle, ExecutableHandle,
    ExecutionBufferRepr, ModelHandle, ModelLoadContextRepr, ModelShapeRepr, ModelSnapshotRepr,
    PrecisionRoleRepr, PrefixContextRepr, PrefixShareRepr, PrefixTransferRepr, ProfileRefRepr,
    STEP_PAYLOAD_MAGIC, STEP_PAYLOAD_SEAT_HEADER_BYTES, STEP_PAYLOAD_SEAT_MAGIC, SeatContextRepr,
    SecurityEnvelope, SliceRepr, SnapshotStoreRepr, SourceOperationContext, SourceParentEndpoint,
    SourceParentReply, SourceParentRequest, WorkspaceHandle, WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
use tenta_serving::model::AdmittedModel;
use tenta_serving::producer::ManifestProducer;

const LOAD_ENVELOPE: SecurityEnvelope = SecurityEnvelope {
    security_context: 1,
    tenant: 1,
};

/// The frozen record for `tenta run --prompt 512 --predict 4` on bielik-7b (the AMD engine's,
/// matched by this engine).
const FROZEN_7B: (u32, [u32; 4]) = (28708, [294, 424, 28717, 296]);

/// **The Qwen3-Reranker 4B kept as released** (`Qwen3Reranker4BBf16`: every matrix and the embedding BF16, the norms
/// F32), as the converter writes it, under the test models' directory.
const QWEN3_RERANKER_4B_BF16: &str = "hf-embed/converted/Qwen3-Reranker-4B-BF16.gguf";

/// **The Qwen3.5 hybrids' frozen tokens over the synthetic 512-token prompt**, decided by the f64
/// CPU reference (`tenta_reference::qwen35`, PLAYBOOK-MODEL §7):
/// `evidence/TF-P02-077/qwen35-cpu-reference-20261007.md`.
const FROZEN_QWEN35_08B: (u32, [u32; 4]) = (75, [198, 1, 248_046, 198]);
const FROZEN_QWEN35_4B: (u32, [u32; 4]) = (334, [29, 198, 1, 198]);

#[test]
#[ignore = "requires the Apple GPU and the canonical Nemotron/Gemma Q8 files"]
fn resident_encoders_run_group_20_and_preserve_refused_seats() {
    encoder_models(&[
        (
            "tf-encoders-20261008/llama-nemotron-embed-1b-v2-Q8_0.gguf",
            false,
        ),
        (
            "tf-encoders-20261008/llama-nemotron-rerank-1b-v2-Q8_0.gguf",
            false,
        ),
        (
            "tf-encoders-20261008/embeddinggemma-2-Q8_0-canonical.gguf",
            true,
        ),
    ]);
}

#[test]
#[ignore = "requires the Apple GPU and the pinned Qwen3/Jina Q8, affine and BF16 files"]
fn qwen3_encoders_run_group_20_and_preserve_refused_seats() {
    encoder_models(&[
        (
            "tf-encoders-20261008/jina-v5-small-retrieval-Q8_0.gguf",
            false,
        ),
        (
            "tf-encoders-20261008/jina-v5-small-text-matching-Q8_0.gguf",
            false,
        ),
        ("tf-encoders-20261008/jina-reranker-v3-Q8_0.gguf", false),
        ("tf-encoders-20261008/jina-reranker-v3-mlx-Q8_0.gguf", false),
        ("tf-encoders-20261008/Qwen3-Reranker-0.6B-Q8_0.gguf", false),
        ("tf-encoders-20261008/Qwen3-Reranker-4B-Q8_0.gguf", false),
        (
            "tf-encoders-20261008/jina-v5-small-retrieval-mlx-4bit.gguf",
            false,
        ),
        (
            "tf-encoders-20261008/jina-v5-small-retrieval-mlx-8bit.gguf",
            false,
        ),
        (QWEN3_RERANKER_4B_BF16, false),
    ]);
}

fn encoder_models(cases: &[(&str, bool)]) {
    use tenta_device::plugin::repr::{EncodeInput, EncodeOutput};
    let _plugin = executor::plugin_lock();
    let _device = DEVICE.lock().unwrap_or_else(|p| p.into_inner());
    for &(name, gemma) in cases {
        executor::reset();
        let path = PathBuf::from(tenta_test_models::path("")).join(name);
        assert!(path.is_file(), "missing canonical model {}", path.display());
        let mut loaded = Stepping::open_seated(
            &path,
            Seating::Bound {
                seats: 2,
                pool_positions: 2048,
            },
        );
        let seat = loaded.seat(1);
        let page = crate::platform::page_bytes().expect("device page");
        let buffers =
            crate::placement::engine_buffers(&loaded.shape, 2, 1024, 512).expect("encoder sizing");
        let predicted = (
            buffers.len(),
            buffers
                .iter()
                .map(|bytes| crate::placement::charged(*bytes, page))
                .sum::<u64>(),
        );
        assert_eq!(
            executor::backend()
                .engine_charge_of_the_one_model()
                .expect("one model"),
            predicted,
            "{name}: sealed allocator/placement"
        );

        let tokens: Vec<u32> = (0..17).map(|i| 100 + i * 31).collect();
        let input = EncodeInput {
            tokens: &tokens,
            output: if loaded.shape.head_dim == 128 {
                EncodeOutput::Hidden
            } else {
                EncodeOutput::MeanHidden
            },
        };
        let mut mean = vec![13.25; loaded.shape.hidden as usize];
        assert_eq!(
            loaded
                .adapter
                .encode(loaded.executable, &seat, &[input], &mut [&mut mean])
                .expect("mean encode"),
            1
        );
        assert!(mean.iter().all(|v| v.is_finite()));
        assert!(mean.iter().any(|v| v.abs() > 1e-5));
        let capacity = loaded.adapter.get_seat_capacity(&seat).expect("capacity");
        assert_eq!(capacity.0.held_blocks, 0);
        // ABI 68: the device declares the first position for the post-norm encoder alone; this engine lays out none
        // and refuses the code UNSUPPORTED before any work, the destination untouched
        let mut untouched = vec![13.25; mean.len()];
        let refusal = loaded
            .adapter
            .encode(
                loaded.executable,
                &seat,
                &[EncodeInput {
                    tokens: &tokens,
                    output: EncodeOutput::FirstHidden,
                }],
                &mut [&mut untouched],
            )
            .expect_err("no first position on this engine");
        assert_eq!(refusal.status(), Status::UNSUPPORTED, "{name}");
        assert!(untouched.iter().all(|v| v.to_bits() == 13.25_f32.to_bits()));
        let mut first = vec![0.0; mean.len()];
        let mut second = vec![0.0; mean.len()];
        assert_eq!(
            loaded
                .adapter
                .encode(
                    loaded.executable,
                    &seat,
                    &[input, input],
                    &mut [&mut first, &mut second]
                )
                .expect("batch encode"),
            2
        );
        assert_eq!(mean, first);
        assert_eq!(mean, second);
        let invalid = [loaded.shape.vocabulary as u32];
        let mut poison1 = vec![13.25; mean.len()];
        let mut poison2 = vec![13.25; mean.len()];
        let before = loaded.adapter.get_seat_capacity(&seat).expect("capacity");
        assert!(
            loaded
                .adapter
                .encode(
                    loaded.executable,
                    &seat,
                    &[
                        input,
                        EncodeInput {
                            tokens: &invalid,
                            output: input.output
                        }
                    ],
                    &mut [&mut poison1, &mut poison2]
                )
                .is_err()
        );
        assert!(
            poison1
                .iter()
                .chain(&poison2)
                .all(|v| v.to_bits() == 13.25_f32.to_bits())
        );
        assert_eq!(
            loaded
                .adapter
                .get_seat_capacity(&seat)
                .expect("capacity")
                .0
                .held_blocks,
            before.0.held_blocks
        );
        if gemma {
            let mut selected = [13.25];
            assert_eq!(
                executor::backend().encode(
                    loaded.executable,
                    &seat,
                    &[crate::executor::encode_words::MetalEncodeRequest {
                        tokens: tokens.clone(),
                        selected: vec![100],
                        output: 2
                    }],
                    &mut [&mut selected]
                ),
                Err(crate::refusal::AppleRefusal::NoEngine(
                    "this embedding schedule has no vocabulary head"
                ))
            );
            assert_eq!(selected, [13.25]);
        }
        let mut retry = vec![0.0; mean.len()];
        loaded
            .adapter
            .encode(loaded.executable, &seat, &[input], &mut [&mut retry])
            .expect("legal retry");
        assert_eq!(mean, retry);
        assert_eq!(
            executor::backend()
                .engine_charge_of_the_one_model()
                .expect("one model"),
            predicted,
            "{name}: settled encode allocator/placement"
        );
        eprintln!(
            "encoder model={name} live_buffers={} charged_bytes={} placement=exact",
            predicted.0, predicted.1
        );

        eprintln!(
            "encoder model={name} hidden={} batch=bit-identical scratch-held=0 refusal-canaries=unchanged verdict=pass",
            mean.len()
        );
    }
    executor::reset();
}

/// **The Qwen3 reranker's logits path runs** (`output == 2`: the vocabulary head product over the
/// last row of an input, read at the ids `selected` names, which is what `/v1/rerank` asks). The
/// head is a one-row product: when the scalar products were removed it was refused by name and
/// every rerank answered HTTP 500, which no test caught because the group-20 encoder test reads the
/// hidden state. Runs on `Qwen3-Reranker-0.6B-Q8_0.gguf` of `tf-encoders-20261008` of the test models' directory; a missing file is reported SKIPPED. The answer is finite, differs
/// between the two ids, repeats bit for bit, and an input alone gives the same bits as in a call
/// with another input beside it.
#[test]
#[ignore = "opens the Metal device"]
fn the_qwen3_reranker_answers_its_vocabulary_logits() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE.lock().unwrap_or_else(|p| p.into_inner());
    executor::reset();
    let path = {
        PathBuf::from(tenta_test_models::path(""))
            .join("tf-encoders-20261008/Qwen3-Reranker-0.6B-Q8_0.gguf")
    };
    if !path.is_file() {
        eprintln!("SKIPPED: the Qwen3 reranker is not at {}", path.display());
        return;
    }
    let loaded = Stepping::open_seated(
        &path,
        Seating::Bound {
            seats: 2,
            pool_positions: 2048,
        },
    );
    let seat = loaded.seat(1);
    let request = |tokens: Vec<u32>| crate::executor::encode_words::MetalEncodeRequest {
        tokens,
        selected: vec![9693, 2152],
        output: 2,
    };
    let first: Vec<u32> = (0..61).map(|i| 1_000 + i * 17).collect();
    let second: Vec<u32> = (0..23).map(|i| 5_000 + i * 31).collect();
    let run = |requests: &[crate::executor::encode_words::MetalEncodeRequest]| -> Vec<Vec<u32>> {
        let mut answers: Vec<Vec<f32>> = requests
            .iter()
            .map(|one| vec![13.25_f32; one.selected.len()])
            .collect();
        let mut destinations: Vec<&mut [f32]> =
            answers.iter_mut().map(|answer| &mut answer[..]).collect();
        assert_eq!(
            executor::backend().encode(loaded.executable, &seat, requests, &mut destinations),
            Ok(requests.len() as u64)
        );
        answers
            .iter()
            .map(|answer| answer.iter().map(|v| v.to_bits()).collect())
            .collect()
    };
    let alone = run(&[request(first.clone())]);
    let value = |bits: u32| f32::from_bits(bits);
    assert!(alone[0].iter().all(|bits| value(*bits).is_finite()));
    assert_ne!(alone[0][0], alone[0][1], "the two ids answer differently");
    assert_eq!(alone, run(&[request(first.clone())]), "repeats bit for bit");
    let beside = run(&[request(second.clone()), request(first.clone())]);
    assert_eq!(beside[1], alone[0], "an input alone and beside another");
    // Five inputs of different lengths, each with its own ids, in one call and in reverse: every
    // answer is the bits of the input alone.
    let many: Vec<_> = [61_u32, 23, 190, 7, 130]
        .iter()
        .enumerate()
        .map(|(n, length)| {
            let mut one = request(
                (0..*length)
                    .map(|i| 800 + n as u32 * 977 + i * 13)
                    .collect(),
            );
            one.selected = vec![9693 + n as u32, 2152, 100 + n as u32 * 7];
            one
        })
        .collect();
    let packed = run(&many);
    for (one, together) in many.iter().zip(&packed) {
        let own = {
            let mut answers = [vec![0.0_f32; one.selected.len()]];
            let mut into: Vec<&mut [f32]> = answers.iter_mut().map(|a| &mut a[..]).collect();
            assert_eq!(
                executor::backend().encode(
                    loaded.executable,
                    &seat,
                    std::slice::from_ref(one),
                    &mut into
                ),
                Ok(1)
            );
            answers[0].iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
        };
        assert_eq!(&own, together, "an input alone and in a pack of five");
    }
    let reversed: Vec<_> = many
        .iter()
        .rev()
        .map(|one| crate::executor::encode_words::MetalEncodeRequest {
            tokens: one.tokens.clone(),
            selected: one.selected.clone(),
            output: 2,
        })
        .collect();
    let back = run(&reversed);
    assert!(
        packed.iter().rev().zip(&back).all(|(a, b)| a == b),
        "the order of a pack does not change an answer"
    );
    // A lone token runs the same head.
    let lone = run(&[request(vec![1_000])]);
    assert!(lone[0].iter().all(|bits| value(*bits).is_finite()));
    executor::reset();
}

/// **A long input answers the bits of one pass when it runs as several** (the Qwen3 rerankers and embeddings,
/// `EncoderFamily::passes_long_inputs`): a pass holds 8,192 rows, and a longer input runs as passes of the engine's
/// rows over the keys the earlier passes wrote to its seat's cache. A 3,000-token input in one pass, then in passes
/// of 1,024 and of 64 rows, answers the same bits; a 9,000-token input, past one pass, answers finite logits and the
/// same bits in passes of 8,192 and of 4,096 rows. Runs on `Qwen3-Reranker-0.6B-Q8_0.gguf` of `tf-encoders-20261008`
/// of the test models' directory; a missing file is reported SKIPPED. The 4B kept as released in BF16 is held to the
/// same in [`the_bf16_reranker_keeps_its_bits_and_answers_the_q8_reranker`].
#[test]
#[ignore = "opens the Metal device"]
fn a_long_input_answers_the_bits_of_one_pass_in_several() {
    long_inputs_answer_the_bits_of_one_pass(&[
        "tf-encoders-20261008/Qwen3-Reranker-0.6B-Q8_0.gguf",
    ]);
}

/// The body of [`a_long_input_answers_the_bits_of_one_pass_in_several`] over the files `names` (under the test models'
/// directory).
fn long_inputs_answer_the_bits_of_one_pass(names: &[&str]) {
    struct PassRows;
    impl PassRows {
        fn set(rows: usize) {
            crate::encoder::PASS_ROWS_FOR_TEST.store(rows, std::sync::atomic::Ordering::Relaxed);
        }
    }
    impl Drop for PassRows {
        fn drop(&mut self) {
            Self::set(0);
        }
    }
    let _plugin = executor::plugin_lock();
    let _device = DEVICE.lock().unwrap_or_else(|p| p.into_inner());
    for &name in names {
        executor::reset();
        let path = PathBuf::from(tenta_test_models::path("")).join(name);
        if !path.is_file() {
            eprintln!("SKIPPED: the Qwen3 reranker is not at {}", path.display());
            continue;
        }
        let loaded = Stepping::open_seated(
            &path,
            Seating::Windowed {
                seats: 2,
                pool_positions: 16_384,
                window: 12_288,
            },
        );
        let seat = loaded.seat(1);
        let _restore = PassRows;
        let run = |tokens: &[u32], rows: usize| -> Vec<u32> {
            PassRows::set(rows);
            let request = crate::executor::encode_words::MetalEncodeRequest {
                tokens: tokens.to_vec(),
                selected: vec![9693, 2152],
                output: 2,
            };
            let mut answer = [vec![13.25_f32; 2]];
            let mut into: Vec<&mut [f32]> = answer.iter_mut().map(|a| &mut a[..]).collect();
            assert_eq!(
                executor::backend().encode(
                    loaded.executable,
                    &seat,
                    std::slice::from_ref(&request),
                    &mut into
                ),
                Ok(1)
            );
            PassRows::set(0);
            answer[0].iter().map(|v| v.to_bits()).collect()
        };
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 150_000 + 500) as u32
        };
        let medium: Vec<u32> = (0..3_000).map(|_| next()).collect();
        let one = run(&medium, 0);
        assert!(one.iter().all(|bits| f32::from_bits(*bits).is_finite()));
        assert_eq!(
            run(&medium, 1_024),
            one,
            "{name}: 3,000 tokens in passes of 1,024 rows"
        );
        assert_eq!(
            run(&medium, 64),
            one,
            "{name}: 3,000 tokens in passes of 64 rows"
        );
        let long: Vec<u32> = (0..9_000).map(|_| next()).collect();
        let past = run(&long, 0);
        assert!(past.iter().all(|bits| f32::from_bits(*bits).is_finite()));
        assert_ne!(past[0], past[1], "the two ids answer differently");
        assert_eq!(
            run(&long, 4_096),
            past,
            "{name}: 9,000 tokens in passes of 4,096 rows"
        );
        // passes under the long pass's rows (`MPP_LONG_PASS_COLUMNS`), and the tile band's (`NAX_TILE_BAND_TOKENS`)
        assert_eq!(
            run(&long, 1_024),
            past,
            "{name}: 9,000 tokens in passes of 1,024 rows"
        );
        eprintln!("encoder long input {name}: one pass = several passes, bit for bit");
    }
    executor::reset();
}

/// **An encoder input answers the same bits alone and in any pack** (the encoders put inputs of
/// up to 1,023 tokens in one pass): inputs of 60 to 1,000 tokens, each alone, then two, five and
/// twenty of them in one call, then the twenty reversed; every answer is the bytes the input gives
/// alone. Runs on the canonical Gemma and Qwen3 Q8 files of `tf-encoders-20261008` of the test models' directory; a file
/// that is not there is reported SKIPPED, not passed (the 4B kept as released in BF16 is held to the same in
/// [`the_bf16_reranker_keeps_its_bits_and_answers_the_q8_reranker`]). The same
/// check over HTTP on the catalogue models is `encoder_pack_identity_apple.py`; the model-free
/// half is `a_rows_bits_are_the_same_alone_and_in_any_batch`.
#[test]
#[ignore = "opens the Metal device"]
fn an_encoder_input_answers_the_same_alone_and_in_any_pack() {
    encoder_inputs_answer_the_same_alone_and_in_any_pack(&[
        "tf-encoders-20261008/embeddinggemma-2-Q8_0-canonical.gguf",
        "tf-encoders-20261008/jina-v5-small-retrieval-Q8_0.gguf",
    ]);
}

/// The body of [`an_encoder_input_answers_the_same_alone_and_in_any_pack`] over the files `names` (under the test models'
/// directory).
fn encoder_inputs_answer_the_same_alone_and_in_any_pack(names: &[&str]) {
    use tenta_device::plugin::repr::{EncodeInput, EncodeOutput};
    let _plugin = executor::plugin_lock();
    let _device = DEVICE.lock().unwrap_or_else(|p| p.into_inner());
    let mut checked = 0;
    for &name in names {
        executor::reset();
        let path = PathBuf::from(tenta_test_models::path("")).join(name);
        if !path.is_file() {
            eprintln!("SKIPPED: {name} is not at {}", path.display());
            continue;
        }
        let mut loaded = Stepping::open_seated(
            &path,
            Seating::Bound {
                seats: 2,
                pool_positions: 4096,
            },
        );
        let seat = loaded.seat(1);
        let hidden = loaded.shape.hidden as usize;
        let output = if loaded.shape.head_dim == 128 {
            EncodeOutput::Hidden
        } else {
            EncodeOutput::MeanHidden
        };
        let vocabulary = loaded.shape.vocabulary as u64;
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % (vocabulary - 1000) + 500) as u32
        };
        let lengths = [60_usize, 120, 190, 200, 340, 350, 500, 700, 900, 1000];
        let texts: Vec<Vec<u32>> = lengths
            .iter()
            .chain(&lengths)
            .map(|length| (0..*length).map(|_| next()).collect())
            .collect();
        let encode = |loaded: &mut Stepping, inputs: &[&Vec<u32>]| -> Vec<Vec<u32>> {
            let requests: Vec<EncodeInput<'_>> = inputs
                .iter()
                .map(|tokens| EncodeInput { tokens, output })
                .collect();
            let mut answers = vec![vec![13.25_f32; hidden]; inputs.len()];
            let mut destinations: Vec<&mut [f32]> =
                answers.iter_mut().map(|answer| &mut answer[..]).collect();
            assert_eq!(
                loaded
                    .adapter
                    .encode(loaded.executable, &seat, &requests, &mut destinations)
                    .expect("an encode"),
                inputs.len() as u64
            );
            answers
                .iter()
                .map(|answer| answer.iter().map(|v| v.to_bits()).collect())
                .collect()
        };
        let alone: Vec<Vec<u32>> = texts
            .iter()
            .map(|text| encode(&mut loaded, &[text]).remove(0))
            .collect();
        for count in [2_usize, 5, texts.len()] {
            let group: Vec<&Vec<u32>> = texts[..count].iter().collect();
            let packed = encode(&mut loaded, &group);
            for (index, answer) in packed.iter().enumerate() {
                assert_eq!(
                    answer, &alone[index],
                    "{name}: {count} in a call, input {index}"
                );
            }
        }
        let reversed: Vec<&Vec<u32>> = texts.iter().rev().collect();
        let packed = encode(&mut loaded, &reversed);
        for (index, answer) in packed.iter().enumerate() {
            assert_eq!(
                answer,
                &alone[texts.len() - 1 - index],
                "{name}: reversed, input {index}"
            );
        }
        checked += 1;
        eprintln!(
            "encoder model={name} pack=bit-identical inputs={}",
            texts.len()
        );
    }
    executor::reset();
    if checked == 0 {
        eprintln!("SKIPPED: no canonical encoder file on this machine");
    }
}

/// **The Qwen3-Reranker 4B kept as released in BF16 keeps the encoder's bits and answers the `Q8_0` file's margins**
/// (ignored: it loads the 8 GB BF16 file and the 4.3 GB `Q8_0` file). Its long inputs answer the bits of one pass in
/// several, and its inputs the same bits alone and in any pack (the bodies of the two tests above; the long inputs on the `Q8_0` file too, whose products
/// of 4,096 rows and more take their threadgroups in bands). Then three inputs
/// of 17, 600 and 3,000 tokens run on both files: each margin (`yes` less `no`, ids 9693 and 2152) of the BF16 file is
/// within 0.25 nat of the `Q8_0` file's, the `Q8_0` rounding of the same release being the only difference between them
/// (over eval set v2's rerank cases the served BF16 file is 0.0868 nat at most from the frozen `Q8_0` reference).
/// A wrong gather or head of the BF16 embedding answers no such margin. A missing file is reported SKIPPED.
#[test]
#[ignore = "requires the Apple GPU and the Qwen3-Reranker 4B BF16 and Q8_0 files"]
fn the_bf16_reranker_keeps_its_bits_and_answers_the_q8_reranker() {
    let q8 = "tf-encoders-20261008/Qwen3-Reranker-4B-Q8_0.gguf";
    let root = PathBuf::from(tenta_test_models::path(""));
    for name in [QWEN3_RERANKER_4B_BF16, q8] {
        if !root.join(name).is_file() {
            eprintln!("SKIPPED: {name} is not under {}", root.display());
            return;
        }
    }
    long_inputs_answer_the_bits_of_one_pass(&[QWEN3_RERANKER_4B_BF16, q8]);
    encoder_inputs_answer_the_same_alone_and_in_any_pack(&[QWEN3_RERANKER_4B_BF16]);
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % 150_000 + 500) as u32
    };
    let inputs: Vec<Vec<u32>> = [17_usize, 600, 3_000]
        .iter()
        .map(|&length| (0..length).map(|_| next()).collect())
        .collect();
    let margins = |name: &str| -> Vec<f32> {
        let _plugin = executor::plugin_lock();
        let _device = DEVICE.lock().unwrap_or_else(|p| p.into_inner());
        executor::reset();
        let loaded = Stepping::open_seated(
            &root.join(name),
            Seating::Windowed {
                seats: 2,
                pool_positions: 4_096,
                window: 4_096,
            },
        );
        let seat = loaded.seat(1);
        let answered = inputs
            .iter()
            .map(|tokens| {
                let request = crate::executor::encode_words::MetalEncodeRequest {
                    tokens: tokens.clone(),
                    selected: vec![9693, 2152],
                    output: 2,
                };
                let mut answer = [vec![13.25_f32; 2]];
                let mut into: Vec<&mut [f32]> = answer.iter_mut().map(|a| &mut a[..]).collect();
                assert_eq!(
                    executor::backend().encode(
                        loaded.executable,
                        &seat,
                        std::slice::from_ref(&request),
                        &mut into
                    ),
                    Ok(1)
                );
                assert!(answer[0].iter().all(|v| v.is_finite()), "{name}: finite");
                answer[0][0] - answer[0][1]
            })
            .collect();
        executor::reset();
        answered
    };
    let bf16 = margins(QWEN3_RERANKER_4B_BF16);
    let reference = margins(q8);
    for (index, (got, want)) in bf16.iter().zip(&reference).enumerate() {
        eprintln!("input {index}: BF16 margin {got:.6}, Q8_0 margin {want:.6}");
        assert!(
            (got - want).abs() <= 0.25,
            "input {index}: the BF16 margin {got} is not within 0.25 nat of the Q8_0 margin {want}"
        );
    }
}

#[test]
#[ignore = "requires the Apple GPU and the pinned Jina Q8 source; uploads the genuine producer three times"]
fn genuine_qwen3_metadata_cannot_be_sealed_against_another_closed_header_shape() {
    use tenta_device::plugin::repr::{EncodeInput, EncodeOutput};
    let _plugin = executor::plugin_lock();
    let _device = DEVICE.lock().unwrap_or_else(|p| p.into_inner());
    executor::reset();
    let path = PathBuf::from(tenta_test_models::path(""))
        .join("tf-encoders-20261008/jina-v5-small-retrieval-Q8_0.gguf");
    let mut legal = Stepping::open_placed(
        &path,
        Placing::ShapeSubstitution,
        Seating::Bound {
            seats: 1,
            pool_positions: 1024,
        },
    );
    let seat = legal.seat(0);
    let mut answer = vec![13.25; 1024];
    legal
        .adapter
        .encode(
            legal.executable,
            &seat,
            &[EncodeInput {
                tokens: &[100, 131, 162],
                output: EncodeOutput::Hidden,
            }],
            &mut [&mut answer],
        )
        .expect("following legal canonical embedding");
    assert!(answer.iter().all(|value| value.is_finite()));
    assert!(
        answer
            .iter()
            .any(|value| value.to_bits() != 13.25_f32.to_bits())
    );
    assert_eq!(
        legal
            .adapter
            .get_seat_capacity(&seat)
            .unwrap()
            .0
            .held_blocks,
        0
    );
    eprintln!("following original canonical model Hidden1024 verdict=pass");
    executor::reset();
}

#[test]
#[ignore = "requires the Apple GPU and the pinned Jina Q8 source; verifies actual parameter pins and release orders"]
#[allow(clippy::too_many_lines)]
fn real_model_binding_quota_and_both_release_orders_keep_exact_backing() {
    use crate::refusal::{AppleHandleKind, AppleRefusal};
    use tenta_device::plugin::repr::{EncodeInput, EncodeOutput};
    let _plugin = executor::plugin_lock();
    let _device = DEVICE.lock().unwrap_or_else(|p| p.into_inner());
    executor::reset();
    let counter = crate::device::MetalDevice::open_default().expect("physical buffer ledger");
    let path = PathBuf::from(tenta_test_models::path(""))
        .join("tf-encoders-20261008/jina-v5-small-retrieval-Q8_0.gguf");
    for order in 0..3 {
        let mut loaded = Stepping::open_seated(
            &path,
            Seating::Bound {
                seats: 1,
                pool_positions: 1024,
            },
        );
        let seat = loaded.seat(0);
        let input = EncodeInput {
            tokens: &[100, 131, 162],
            output: EncodeOutput::Hidden,
        };
        let mut expected = vec![0.0; 1024];
        loaded
            .adapter
            .encode(loaded.executable, &seat, &[input], &mut [&mut expected])
            .expect("legal original encode");
        let held = counter.ledger().allocated_bytes;
        let mut renewed = loaded.context;
        renewed.source_operation.operation_nonce += 128;
        assert_eq!(
            executor::backend()
                .seal_model(loaded.load, loaded.workspace, &renewed)
                .expect("live replay under another operation"),
            loaded.model
        );
        if order == 0 {
            let mut extra = Vec::new();
            for _ in 1..1024 {
                let executable = loaded
                    .adapter
                    .compile_region(loaded.device, &ArtifactRepr::NULL)
                    .expect("region");
                executor::backend()
                    .bind_model(executable, &seat)
                    .expect("bounded binding pin");
                extra.push(executable);
            }
            let excess = loaded
                .adapter
                .compile_region(loaded.device, &ArtifactRepr::NULL)
                .expect("excess candidate");
            assert_eq!(
                executor::backend().bind_model(excess, &seat),
                Err(AppleRefusal::StillHeld(AppleHandleKind::Model))
            );
            let mut retry = vec![13.25; 1024];
            loaded
                .adapter
                .encode(loaded.executable, &seat, &[input], &mut [&mut retry])
                .expect("existing pin after quota refusal");
            assert_eq!(retry, expected);
            loaded
                .adapter
                .unload_region(excess)
                .expect("refused binding candidate cleanup");
            for executable in extra {
                loaded
                    .adapter
                    .unload_region(executable)
                    .expect("extra pin cleanup");
            }
            executor::backend()
                .release_model(loaded.model, &renewed)
                .expect("raw host-model-first release");
            assert_eq!(
                counter.ledger().allocated_bytes,
                held,
                "bound executable retained actual parameters and engine"
            );
            let late = loaded
                .adapter
                .compile_region(loaded.device, &ArtifactRepr::NULL)
                .expect("late candidate");
            assert_eq!(
                executor::backend().bind_model(late, &seat),
                Err(AppleRefusal::ModelAlreadyReleased)
            );
            loaded
                .adapter
                .unload_region(late)
                .expect("late candidate cleanup");
            let mut retry = vec![13.25; 1024];
            loaded
                .adapter
                .encode(loaded.executable, &seat, &[input], &mut [&mut retry])
                .expect("existing raw-release pin with live workspace");
            assert_eq!(retry, expected);
            loaded
                .adapter
                .unload_region(loaded.executable)
                .expect("last executable pin");
            loaded
                .adapter
                .release_workspace(loaded.workspace, &renewed)
                .expect("independent workspace cleanup");
        } else if order == 1 {
            loaded
                .adapter
                .release_workspace(loaded.workspace, &renewed)
                .expect("typed workspace-first cleanup");
            loaded
                .adapter
                .release_model(loaded.model, &renewed)
                .expect("typed host reference release");
            assert_eq!(
                counter.ledger().allocated_bytes,
                held,
                "typed cleanup retained actual executable pin"
            );
            loaded
                .adapter
                .unload_region(loaded.executable)
                .expect("final typed executable drop");
        } else {
            loaded
                .adapter
                .unload_region(loaded.executable)
                .expect("executable-first drop");
            assert_eq!(
                counter.ledger().allocated_bytes,
                held,
                "live host reference retained actual backing"
            );
            loaded
                .adapter
                .release_workspace(loaded.workspace, &renewed)
                .expect("workspace cleanup");
            loaded
                .adapter
                .release_model(loaded.model, &renewed)
                .expect("final host reference drop");
        }
        assert_eq!(
            executor::backend().release_model(loaded.model, &renewed),
            Err(AppleRefusal::ModelAlreadyReleased)
        );
        assert_eq!(
            executor::backend().seal_model(loaded.load, loaded.workspace, &renewed),
            Err(AppleRefusal::ModelAlreadyReleased)
        );
        let page = crate::platform::page_bytes().expect("page");
        let abi =
            crate::placement::charged((STEP_PAYLOAD_SEAT_HEADER_BYTES + 4 * 1024) as u64, page)
                + crate::placement::charged(loaded.row_bytes as u64, page);
        assert_eq!(
            counter.ledger().allocated_bytes as u64,
            abi,
            "real model backing dropped before refund; only caller ABI buffers remain"
        );
        loaded
            .adapter
            .free(loaded.device, loaded.input)
            .expect("input drop");
        loaded
            .adapter
            .free(loaded.device, loaded.output)
            .expect("output drop");
        assert_eq!(counter.ledger().allocated_bytes, 0);
        if order == 0 {
            executor::backend()
                .close_device(loaded.device)
                .expect("raw lifecycle device cleanup");
        } else {
            loaded
                .adapter
                .close_device(loaded.device)
                .expect("typed lifecycle device cleanup");
        }
        eprintln!(
            "real lifecycle order={order} binding_quota=1024 actual_pins=retained final_owned_metal_bytes=0 terminal_release_and_seal=AlreadyReleased verdict=pass"
        );
    }
    executor::reset();
}

/// **Sealed slots recycle past the 1024 Begin quota on one open device** (the reclaim fix): more
/// than 1024 genuine begin/upload/seal/release cycles succeed on one device front. A released model
/// still pinned by a binding keeps its slot and its actual parameter backing; once the last pin
/// drops, its slot is the oldest reclaimable one. Every terminal handle answers exactly as before
/// until its slot is recycled, and a recycled handle names nothing — never the slot's new owner.
///
/// **Mutation.** Reclaim a pinned model's slot, reclaim newest-first, or reclaim on every release
/// instead of on demand: the pinned backing, victim-order or retained-answer assertions fail.
#[test]
#[ignore = "requires the Apple GPU and the canonical EmbeddingGemma2 Q8 file; seals it 1030 times"]
#[allow(clippy::too_many_lines)]
fn sealed_resident_slots_recycle_past_the_quota_and_keep_pinned_backing() {
    use crate::refusal::{AppleHandleKind, AppleRefusal};
    let _plugin = executor::plugin_lock();
    let _device = DEVICE.lock().unwrap_or_else(|p| p.into_inner());
    executor::reset();
    let counter = crate::device::MetalDevice::open_default().expect("physical buffer ledger");
    let path = {
        PathBuf::from(tenta_test_models::path(""))
            .join("tf-encoders-20261008/embeddinggemma-2-Q8_0-canonical.gguf")
    };
    assert!(path.is_file(), "missing canonical model {}", path.display());
    let mut original = tenta_serving::model::ModelAdmissionBody::prepare();
    assert!(AdmittedModel::admit(&mut original, &path), "admitted");
    let model = Rc::clone(original.model().expect("the admitted model"));
    let snapshot = snapshot_repr(&model.snapshot().expect("a snapshot")).expect("snapshot repr");
    let schema = tenta_plan::BindingSchema::seal(
        tenta_plan::BindingSchemaId::new("decode-v1").expect("an id"),
        tenta_plan::BindingSchemaVersion::new(1),
        Vec::new(),
        Vec::new(),
    )
    .expect("a schema");
    let produced = ManifestProducer::produce(&model, &schema).expect("a manifest");
    let manifest = produced.manifest().encode().expect("encoded");
    let hash = ContentHashRepr::of(produced.content_address()).expect("a hash");
    let admitted =
        hosting::register(&mut AdapterRegistry::new(), &plugin::tables()).expect("registered");
    let mut adapter = hosting::in_process_adapter(admitted.generation()).expect("an adapter");
    let backend = adapter
        .create(BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation: u32::try_from(adapter.generation()).expect("small"),
            security: LOAD_ENVELOPE,
        })
        .expect("created");
    let device = adapter
        .open_device(
            backend,
            hosting::default_physical_device().expect("the M4"),
            LOAD_ENVELOPE,
        )
        .expect("opened");
    static PARENT: u8 = 1;
    let endpoint = SourceParentEndpoint {
        struct_size: std::mem::size_of::<SourceParentEndpoint>(),
        revision: 1,
        reserved: 0,
        context: std::ptr::from_ref(&PARENT).cast_mut().cast(),
        callback: Some(source_parent),
    };
    let installation = SourceOperationContext {
        row_id: 0,
        row_incarnation: 0,
        operation_nonce: 0,
        ..source_context(1)
    };
    let mut install_reply: Option<SourceParentInstallReply> = None;
    adapter
        .install_source_parent(device, &endpoint, &installation, &mut install_reply)
        .expect("installed");
    let policy = WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_POSITIONS,
        pool_reserved: 0,
        pool_value: 1024,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: 1,
        seats_reserved: 0,
        selected_context: 1024,
        prefill_chunk_tokens: 512,
    };
    let context = |row: u64| ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: LOAD_ENVELOPE,
        device_incarnation: device.generation(),
        source_operation: source_context(row),
    };
    let baseline = counter.ledger().allocated_bytes;
    let cycle = |row: u64| {
        let owner = context(row);
        let pair = executor::backend()
            .begin_model_load(device, &owner, &manifest, hash, &snapshot, &policy)
            .expect("a Begin slot");
        produced
            .upload(&model, |chunk| -> Result<(), Box<dyn std::error::Error>> {
                executor::backend()
                    .write_model_chunk(
                        pair.load,
                        &owner,
                        chunk.component,
                        chunk.offset,
                        chunk.bytes,
                        ContentHashRepr::of(&chunk.hash)?,
                    )
                    .map_err(|refusal| format!("{refusal:?}"))?;
                Ok(())
            })
            .expect("uploaded");
        let sealed = executor::backend()
            .seal_model(pair.load, pair.workspace, &owner)
            .expect("sealed");
        (pair, sealed, owner)
    };
    let release = |pair: tenta_device::plugin::repr::ModelLoadWorkspacePairRepr,
                   sealed: ModelHandle,
                   owner: &ModelLoadContextRepr| {
        executor::backend()
            .release_model(sealed, owner)
            .expect("host reference release");
        executor::backend()
            .release_workspace(pair.workspace, owner)
            .expect("workspace release");
    };
    // Cycle 0: bound by an executable, then released by the host — its pin keeps the backing.
    let (first, first_model, first_owner) = cycle(2);
    let held_one = counter.ledger().allocated_bytes;
    let executable = adapter
        .compile_region(device, &ArtifactRepr::NULL)
        .expect("a region");
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: LOAD_ENVELOPE,
        device_incarnation: device.generation(),
        model: first_model,
        workspace: first.workspace,
        slot: 0,
        waiting: 0,
    };
    executor::backend()
        .bind_model(executable, &seat)
        .expect("binding pin");
    release(first, first_model, &first_owner);
    assert_eq!(
        counter.ledger().allocated_bytes,
        held_one,
        "the binding pin keeps the actual parameter backing"
    );
    let backings = executor::backend().resident_control_backings();
    let mut retained = Vec::new();
    for row in 3..(3 + 1023) {
        let (pair, sealed, owner) = cycle(row);
        release(pair, sealed, &owner);
        retained.push((pair, sealed, owner));
    }
    assert_eq!(
        counter.ledger().allocated_bytes,
        held_one,
        "1023 sealed models dropped their backing; only the pinned one remains"
    );
    let (second, second_model, second_owner) = retained[0];
    let (third, third_model, third_owner) = retained[1];
    // Before any recycling every terminal handle keeps its exact answer.
    assert_eq!(
        executor::backend().seal_model(second.load, second.workspace, &second_owner),
        Err(AppleRefusal::ModelAlreadyReleased)
    );
    // Begin 1025: the table is full; the oldest reclaimable slot is the second cycle's, since the
    // first is still pinned.
    let (pair, sealed, owner) = cycle(5000);
    assert_eq!(
        executor::backend().seal_model(first.load, first.workspace, &first_owner),
        Err(AppleRefusal::ModelAlreadyReleased),
        "the pinned slot was not recycled"
    );
    assert_eq!(
        executor::backend().release_model(first_model, &first_owner),
        Err(AppleRefusal::ModelAlreadyReleased)
    );
    assert_eq!(
        executor::backend().seal_model(second.load, second.workspace, &second_owner),
        Err(AppleRefusal::UnknownHandle(AppleHandleKind::Model)),
        "the recycled handle names nothing"
    );
    assert_eq!(
        executor::backend().release_model(second_model, &second_owner),
        Err(AppleRefusal::UnknownHandle(AppleHandleKind::Model))
    );
    assert_eq!(
        executor::backend().seal_model(third.load, third.workspace, &third_owner),
        Err(AppleRefusal::ModelAlreadyReleased),
        "the next terminal slot keeps its answer until it is recycled"
    );
    assert_eq!(
        executor::backend().release_model(third_model, &third_owner),
        Err(AppleRefusal::ModelAlreadyReleased)
    );
    assert_eq!(
        executor::backend()
            .seal_model(pair.load, pair.workspace, &owner)
            .expect("the new occupant's live replay"),
        sealed,
        "stale handles did not act on the new occupant"
    );
    release(pair, sealed, &owner);
    // The last pin drops: the backing goes, and the pinned slot becomes the oldest reclaimable.
    adapter
        .unload_region(executable)
        .expect("the last binding pin");
    assert_eq!(
        counter.ledger().allocated_bytes,
        baseline,
        "pinned backing dropped"
    );
    for row in 5001..5006 {
        let (pair, sealed, owner) = cycle(row);
        release(pair, sealed, &owner);
    }
    assert_eq!(
        executor::backend().seal_model(first.load, first.workspace, &first_owner),
        Err(AppleRefusal::UnknownHandle(AppleHandleKind::Model)),
        "the formerly pinned slot was recycled after its pin dropped"
    );
    assert_eq!(
        executor::backend().resident_control_backings(),
        backings,
        "recycling never grows or refunds the fixed backing"
    );
    assert_eq!(executor::backend().model_records(), (0, 0, 0));
    assert_eq!(counter.ledger().allocated_bytes, baseline);
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
    eprintln!(
        "sealed resident recycle cycles=1030 pinned_backing=retained victim=oldest_unpinned stale=UnknownHandle retained_terminal=AlreadyReleased backings={backings:?} verdict=pass"
    );
    executor::reset();
}

fn snapshot_repr(
    snapshot: &tenta_serving::model::AdmittedModelSnapshot,
) -> Result<ModelSnapshotRepr, Box<dyn std::error::Error>> {
    let shape = snapshot.shape();
    let recurrence = shape.recurrence;
    Ok(ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: ContentHashRepr::of(snapshot.source())?,
        source_artifact_length: snapshot.source_length(),
        profile: ProfileRefRepr::new(
            &snapshot.profile().name,
            snapshot.profile().version,
            ContentHashRepr::of(&snapshot.profile().body_hash)?,
            ContentHashRepr::of(&snapshot.profile().schema_ref)?,
        )?,
        shape_hash: ContentHashRepr::of(snapshot.shape_hash())?,
        shape: ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers: shape.layers as u64,
            hidden: shape.hidden as u64,
            feed_forward: shape.feed_forward as u64,
            query_heads: shape.query_heads as u64,
            kv_heads: shape.kv_heads as u64,
            head_dim: shape.head_dim as u64,
            kv_elements: shape.kv_elements as u64,
            rotary_dim: shape.rotary_dim as u64,
            rope_base_bits: shape.rope_base.to_bits(),
            epsilon_bits: shape.epsilon.to_bits(),
            context: shape.context as u64,
            vocabulary: shape.vocabulary as u64,
            recurrence_present: u32::from(recurrence.is_some()),
            recurrence_reserved: 0,
            gdp: recurrence.and_then(|r| r.gdp).map_or([0; 4], |g| g.words()),
            recurrence_state: recurrence.map_or(0, |it| it.state as u64),
            recurrence_key_heads: recurrence.map_or(0, |it| it.key_heads as u64),
            recurrence_value_heads: recurrence.map_or(0, |it| it.value_heads as u64),
            recurrence_conv_kernel: recurrence.map_or(0, |it| it.conv_kernel as u64),
            recurrence_full_attention_interval: recurrence
                .map_or(0, |it| it.full_attention_interval as u64),
            moe: ::tenta_device::plugin::repr::MoeShapeRepr::of(shape.moe.as_ref()),
            stream: ::tenta_device::plugin::repr::StreamShapeRepr::of(shape.stream.as_ref()),
            kv_layout: ::tenta_device::plugin::repr::KvLayoutRepr::of(shape.kv_layout.as_ref()),
            suppressed: ::tenta_device::plugin::repr::SuppressedTokensRepr::NONE,
        },
        pinned_model_hash: ContentHashRepr::of(snapshot.model_pin())?,
        pinned_processors_hash: ContentHashRepr::of(snapshot.processors_pin())?,
        pinned_configuration_hash: ContentHashRepr::of(snapshot.configuration_pin())?,
        snapshot_hash: ContentHashRepr::of(snapshot.hash())?,
    })
}

/// The source parent's endpoint. This backend never calls it; the ABI requires a callable one.
extern "C" fn source_parent(
    _context: *mut core::ffi::c_void,
    _request: *const SourceParentRequest,
    _reply: *mut SourceParentReply,
) -> Status {
    Status::INVALID
}

fn source_context(row: u64) -> SourceOperationContext {
    SourceOperationContext {
        struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
        revision: 1,
        reserved: 0,
        endpoint_id: 1,
        parent_incarnation: 1,
        row_id: row,
        row_incarnation: row,
        transport_incarnation: 1,
        operation_nonce: row,
    }
}

fn bielik_7b() -> PathBuf {
    let path = { PathBuf::from(tenta_test_models::path("")).join("bielik-7b-Q4_K_M.gguf") };
    assert!(
        path.is_file(),
        "the real-model test needs bielik-7b-Q4_K_M.gguf at {}: it checks \
         nothing without it and says so",
        path.display()
    );
    path
}

/// The 11B Bielik (v3.0 Instruct, `Q4_K_M`), at `bielik11/` of the test models' directory; the test says so when it is absent.
fn bielik_11b() -> PathBuf {
    let path = PathBuf::from(tenta_test_models::path(""))
        .join("bielik11/Bielik-11B-v3.0-Instruct.Q4_K_M.gguf");
    assert!(
        path.is_file(),
        "the real-model test needs Bielik-11B-v3.0-Instruct.Q4_K_M.gguf at {}: it checks \
         nothing without it and says so",
        path.display()
    );
    path
}

/// The file `<name>` of the test models' directory; the test says so when it is absent.
fn qwen35(name: &str) -> PathBuf {
    let path = PathBuf::from(tenta_test_models::path("")).join(name);
    assert!(
        path.is_file(),
        "the real-model test needs {name} at {}: it checks nothing without it and \
         says so",
        path.display()
    );
    path
}

/// One model loaded through group 13 and an executable bound over it through group 4.
struct Stepping {
    adapter: InProcessAdapter,
    /// The backend the adapter created (the lifecycle words name it).
    backend: tenta_device::plugin::repr::BackendHandle,
    device: DeviceHandle,
    executable: ExecutableHandle,
    world: ConformanceWorld,
    input: u64,
    output: u64,
    row_bytes: usize,
    /// The model's shape, as the placement words received it.
    shape: ModelShapeRepr,
    /// The sealed model and its workspace, which a seat context names (group 15).
    model: ModelHandle,
    workspace: WorkspaceHandle,
    load: tenta_device::plugin::repr::ModelLoadHandle,
    context: ModelLoadContextRepr,
    /// What the host's one-memory rule predicted for the load, when it streamed.
    ledger: Option<HostLedger>,
    /// The backend's answer to the load's compute-precision plan; empty for a load with none.
    plan_answers: Vec<PrecisionRoleRepr>,
}

/// **What the host's one-memory rule predicted** (ADR-0040 amendment of 2026-10-06), off this
/// backend's own reports: the resident weights it carved, the window and tail it charged beside
/// them, the engine's working set, and the report the prediction was made against.
#[derive(Clone, Copy, Debug)]
struct HostLedger {
    resident: u64,
    host_ceiling: u64,
    report: tenta_device::plugin::repr::PlacementCapabilitiesRepr,
}

/// How a test asks the model to be placed.
#[derive(Clone, Copy, Debug)]
enum Placing {
    /// Whole, the default fit on a device that holds it.
    Whole,
    /// A genuine producer load with a different legal closed header shape, refused before a legal retry.
    ShapeSubstitution,
    /// Through the host's rule (`tenta_serving::placement`): `--weights-on-card` this many bytes,
    /// or the default fit when `None`, with the device first held down to `free` bytes free.
    Host {
        ceiling: Option<u64>,
        free: Option<u64>,
    },
}

/// **How a test seats the model**: one seat stepped through `TFS1` by an unbound executable, or
/// `seats` seats over a pool of `pool_value` positions (`POOL_POSITIONS`) stepped through `TFS2`
/// and group 15's `decode_batched` by an executable bound to the model (TF-P02-077 slice S2).
#[derive(Clone, Copy, Debug)]
enum Seating {
    One,
    Bound {
        seats: u32,
        pool_positions: u64,
    },
    /// `Bound` with the positions a request may hold named (every other seating holds 1,024).
    Windowed {
        seats: u32,
        pool_positions: u64,
        window: u64,
    },
    /// ABI 50's `POOL_ONE_BUDGET`: `seats` ids under one budget of `bytes`.
    OneBudget {
        seats: u32,
        bytes: u64,
    },
    /// `OneBudget` with the positions a request may hold named.
    OneBudgetWindowed {
        seats: u32,
        bytes: u64,
        window: u64,
    },
}

/// **The prompt pass a test's workspace is opened with**, 512 rows unless a test narrows it (an operator chooses it, multiples
/// of 16 up to 512): read by [`Stepping::open_planned`]; [`NarrowPass`] sets it for one test, under the device lock, and
/// puts it back.
static PROMPT_PASS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(512);

/// **The disk directory a test's loads set** (group 46), none unless a test names one: read by
/// [`Stepping::open_planned`] after the begin; [`DiskDirectory`] sets it for one test, under the device lock, and clears
/// it.
static DISK_DIRECTORY: std::sync::Mutex<Option<PathBuf>> = std::sync::Mutex::new(None);

/// The disk directory of the loads a test opens while it lives.
struct DiskDirectory;

impl DiskDirectory {
    fn at(directory: &std::path::Path) -> Self {
        std::fs::create_dir_all(directory).expect("the test's disk directory");
        *DISK_DIRECTORY
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(directory.to_path_buf());
        Self
    }
}

impl Drop for DiskDirectory {
    fn drop(&mut self) {
        *DISK_DIRECTORY
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }
}

/// The prompt pass of the workspaces a test opens while it lives.
struct NarrowPass;

impl NarrowPass {
    fn to(rows: u64) -> Self {
        PROMPT_PASS.store(rows, std::sync::atomic::Ordering::Relaxed);
        Self
    }
}

impl Drop for NarrowPass {
    fn drop(&mut self) {
        PROMPT_PASS.store(512, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Seating {
    /// The positions one request may hold.
    fn window(&self) -> u64 {
        match self {
            Self::Windowed { window, .. } | Self::OneBudgetWindowed { window, .. } => *window,
            Self::One | Self::Bound { .. } | Self::OneBudget { .. } => 1024,
        }
    }
}

impl Stepping {
    fn open(model_path: &std::path::Path) -> Self {
        Self::open_with(model_path, Placing::Whole)
    }

    /// The model placed whole and seated as `seating` says.
    fn open_seated(model_path: &std::path::Path, seating: Seating) -> Self {
        Self::open_placed(model_path, Placing::Whole, seating)
    }

    /// [`Self::open`], and with `ceiling` the model's resident weights held to that many bytes by
    /// `--weights-on-card` and its top layers streamed from a spill file in the temporary
    /// directory: the window asked through group 19 and the tiers set before the first write, as
    /// the host's one-memory rule hands them (window and tail).
    fn open_with(model_path: &std::path::Path, placing: Placing) -> Self {
        Self::open_placed(model_path, placing, Seating::One)
    }

    fn open_placed(model_path: &std::path::Path, placing: Placing, seating: Seating) -> Self {
        Self::open_planned(model_path, placing, seating, &[], &[])
    }

    /// [`Self::open_seated`] with the compute-precision plan `plan` set between the begin and the
    /// first write (ADR-0050).
    fn open_seated_planned(
        model_path: &std::path::Path,
        seating: Seating,
        plan: &[PrecisionRoleRepr],
    ) -> Self {
        Self::open_planned(model_path, Placing::Whole, seating, plan, &[])
    }

    /// [`Self::open_planned`] with, before `plan`, the plan `refused` asked first and refused
    /// `INVALID` with no effect (an empty `refused` asks nothing).
    fn open_planned(
        model_path: &std::path::Path,
        placing: Placing,
        seating: Seating,
        plan: &[PrecisionRoleRepr],
        refused: &[PrecisionRoleRepr],
    ) -> Self {
        let (seats, pool_kind, pool_value) = match seating {
            Seating::One => (1, WorkspacePolicyRepr::POOL_WHOLE, 0),
            Seating::Bound {
                seats,
                pool_positions,
            }
            | Seating::Windowed {
                seats,
                pool_positions,
                ..
            } => (seats, WorkspacePolicyRepr::POOL_POSITIONS, pool_positions),
            Seating::OneBudget { seats, bytes }
            | Seating::OneBudgetWindowed { seats, bytes, .. } => {
                (seats, WorkspacePolicyRepr::POOL_ONE_BUDGET, bytes)
            }
        };
        let ceiling = match placing {
            Placing::Host { ceiling, .. } => ceiling,
            Placing::Whole | Placing::ShapeSubstitution => None,
        };
        let schema = tenta_plan::BindingSchema::seal(
            tenta_plan::BindingSchemaId::new("decode-v1").expect("an id"),
            tenta_plan::BindingSchemaVersion::new(1),
            Vec::new(),
            Vec::new(),
        )
        .expect("a schema");
        // the server's production for this backend: its product table (the Apple GPU's bridges), so a BF16 `qwen3`
        // encoder is produced as the server produces it
        let mut original = tenta_serving::producer::OriginalModelProduction::prepare(
            tenta_serving::moe_artifact::RoutedEngine::Absent {
                backend: "apple-gpu",
            },
            tenta_serving::products::ProductTable::of_backend(
                tenta_serving::graph::APPLE_GPU_REALIZATION_ID,
                tenta_serving::producer::WeightBridges {
                    fp8_channel_to_q8_0: true,
                    bf16_to_q8_0: true,
                },
            ),
        );
        assert!(
            ManifestProducer::admit_and_produce(&mut original, model_path, &schema),
            "admitted and produced: {:?}",
            original.refusal().map(|cause| cause.to_string())
        );
        let model = Rc::clone(original.model().expect("the admitted model"));
        // a Gemma 4 text file's load snapshot is its resident metadata's, as the server takes it, and so is a
        // `qwen4exp` member's
        let snapshot_repr = if model.recognised().family == tenta_serving::ModelFamily::Gemma4Text {
            tenta_serving::gemma4_artifact::gemma4_load_snapshot(&model).expect("a snapshot repr")
        } else if model.recognised().family == tenta_serving::ModelFamily::Qwen4Exp {
            tenta_serving::qwen4exp_artifact::qwen4exp_load_snapshot(&model)
                .expect("a snapshot repr")
        } else if model.recognised().family == tenta_serving::ModelFamily::NemoChonkNano {
            // the target's own snapshot, as the server takes it: the ordinary one is refused for this family
            snapshot_repr(&model.nano_target_snapshot().expect("a Nano snapshot"))
                .expect("a snapshot repr")
        } else {
            snapshot_repr(&model.snapshot().expect("a snapshot")).expect("a snapshot repr")
        };
        let produced = original.produced().expect("a manifest").clone();
        let manifest_bytes = produced.manifest().encode().expect("encoded");
        let artifact_hash = ContentHashRepr::of(produced.content_address()).expect("a hash");
        let admitted =
            hosting::register(&mut AdapterRegistry::new(), &plugin::tables()).expect("registered");
        let mut adapter = hosting::in_process_adapter(admitted.generation()).expect("an adapter");
        let backend = adapter
            .create(BackendCreateInfo {
                struct_size: std::mem::size_of::<BackendCreateInfo>(),
                abi_version: PLUGIN_ABI_VERSION,
                generation: u32::try_from(adapter.generation()).expect("small"),
                security: LOAD_ENVELOPE,
            })
            .expect("created");
        let physical = hosting::default_physical_device().expect("the M4");
        let device = adapter
            .open_device(backend, physical, LOAD_ENVELOPE)
            .expect("opened");
        static PARENT: u8 = 1;
        let endpoint = SourceParentEndpoint {
            struct_size: std::mem::size_of::<SourceParentEndpoint>(),
            revision: 1,
            reserved: 0,
            context: std::ptr::from_ref(&PARENT).cast_mut().cast(),
            callback: Some(source_parent),
        };
        let installation = SourceOperationContext {
            row_id: 0,
            row_incarnation: 0,
            operation_nonce: 0,
            ..source_context(1)
        };
        let mut install_reply: Option<SourceParentInstallReply> = None;
        adapter
            .install_source_parent(device, &endpoint, &installation, &mut install_reply)
            .expect("installed");
        let policy = WorkspacePolicyRepr {
            struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
            pool_kind,
            pool_reserved: 0,
            pool_value,
            weights_on_card_kind: if ceiling.is_some() {
                WorkspacePolicyRepr::WEIGHTS_AT_MOST
            } else {
                WorkspacePolicyRepr::WEIGHTS_FIT
            },
            weights_on_card_value: ceiling.unwrap_or(0),
            kv_in_host: 0,
            seats,
            seats_reserved: 0,
            selected_context: seating.window(),
            prefill_chunk_tokens: PROMPT_PASS.load(std::sync::atomic::Ordering::Relaxed),
        };
        let context = ModelLoadContextRepr {
            struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
            security: LOAD_ENVELOPE,
            device_incarnation: device.generation(),
            source_operation: source_context(4),
        };
        // **The host's rule over this backend's reports** (Q9 review M-1): the same doors `tenta`
        // places a model through, with the device first held down when the test asks.
        let mut ledger = None;
        let mut tiers = None;
        if let Placing::Host { ceiling, free } = placing {
            if let Some(free) = free {
                loop {
                    let report = adapter.placement_capabilities(device).expect("a report");
                    if report.device_free <= free {
                        break;
                    }
                    let hold = (report.device_free - free).min(1 << 30);
                    adapter.alloc(device, hold).expect("held");
                }
            }
            let report = adapter.placement_capabilities(device).expect("a report");
            let shape = snapshot_repr.shape;
            let blocks = adapter
                .kv_block_bytes(
                    device,
                    &shape,
                    tenta_device::plugin::repr::KvBlockBytesRepr::ENCODING_FP16,
                    tenta_device::plugin::repr::KvBlockBytesRepr::ENCODING_FP16,
                )
                .expect("a block");
            let working = adapter
                .working_set(device, &shape, 1, 1024, 512)
                .expect("a working set");
            let window = adapter
                .streaming_window(device, &shape, &manifest_bytes, artifact_hash, 2)
                .expect("a window");
            let arena = produced.weight_arena_bytes();
            let split = tenta_serving::placement::weights_split_of_reports(
                &report,
                &blocks,
                &working,
                1,
                tenta_serving::placement::WindowShape::new(
                    std::num::NonZeroUsize::new(report.block_positions as usize).expect("a block"),
                    std::num::NonZeroUsize::new(report.prefill_chunk_positions as usize)
                        .expect("a pass"),
                ),
                arena,
                ceiling.map_or(
                    tenta_serving::placement::WeightsOnCard::Fit,
                    tenta_serving::placement::WeightsOnCard::AtMost,
                ),
                tenta_serving::placement::KvPoolSize::Whole,
                0,
            )
            .expect("the host's split");
            let directory = std::env::temp_dir();
            let (tier, resolved) = tenta_serving::placement::disk_tier_of_reports(
                "m",
                &report,
                &tenta_serving::placement::SystemMemory::read(),
                split,
                Some(&window),
                None,
                0,
                0,
                None,
                || tenta_serving::placement::SpillDirectory::resolve(Some(&directory)),
            )
            .expect("the host's disk tier")
            .expect("the model streams");
            ledger = Some(HostLedger {
                resident: split
                    .carved(tier.host_ceiling())
                    .expect("room beside the window and the tail")
                    .on_device(),
                host_ceiling: tier.host_ceiling(),
                report,
            });
            tiers = Some(resolved.tiers(tier).expect("tiers"));
        }
        if matches!(placing, Placing::ShapeSubstitution) {
            let before = adapter
                .placement_capabilities(device)
                .expect("before hostile load");
            for raw in [false, true] {
                let mut changed = snapshot_repr;
                changed.shape.layers = 36;
                changed.shape.hidden = 2560;
                changed.shape.feed_forward = 9728;
                changed.shape.query_heads = 32;
                changed.shape.vocabulary = 151669;
                changed.shape.context = 40960;
                changed.shape.rope_base_bits = 1e6_f32.to_bits();
                assert_eq!(changed.snapshot_hash, snapshot_repr.snapshot_hash);
                assert_eq!(changed.shape_hash, snapshot_repr.shape_hash);
                let mut hostile_reply = None;
                let hostile = adapter
                    .begin_model_load(
                        device,
                        &context,
                        &manifest_bytes,
                        artifact_hash,
                        &changed,
                        &policy,
                        &mut hostile_reply,
                    )
                    .expect("legal other closed shape header");
                produced
                    .upload(&model, |chunk| -> Result<(), Box<dyn std::error::Error>> {
                        adapter.write_model_chunk(
                            hostile.load,
                            &context,
                            chunk.component,
                            chunk.offset,
                            chunk.bytes,
                            ContentHashRepr::of(&chunk.hash)?,
                        )?;
                        Ok(())
                    })
                    .expect("original genuine producer bytes unchanged");
                assert_eq!(executor::backend().model_records(), (1, 0, 1));
                if raw {
                    let mut canary = ModelHandle::new(777, 888);
                    let status = plugin::model_table().seal_model.expect("seal word")(
                        hostile.load,
                        hostile.workspace,
                        &context,
                        &mut canary,
                    );
                    assert_eq!(status, Status::INVALID);
                    assert_eq!(
                        canary,
                        ModelHandle::new(777, 888),
                        "refusal publishes no model handle"
                    );
                } else {
                    assert_eq!(
                        executor::backend().seal_model(hostile.load, hostile.workspace, &context),
                        Err(crate::refusal::AppleRefusal::ModelManifest(
                            "the decoded resident metadata shape differs from the load snapshot"
                                .to_owned()
                        ))
                    );
                }
                assert_eq!(executor::backend().model_records(), (0, 0, 1));
                assert!(
                    executor::backend()
                        .engine_charge_of_the_one_model()
                        .is_none()
                );
                assert_eq!(
                    adapter
                        .placement_capabilities(device)
                        .expect("refused backing returned")
                        .device_free,
                    before.device_free,
                    "the refused seal drops the actual arena before refund"
                );
                let mut wrong = context;
                wrong.source_operation.row_incarnation += 1;
                assert!(
                    executor::backend()
                        .abort_model_load(hostile.load, hostile.workspace, &wrong)
                        .is_err()
                );
                let mut renewed = context;
                renewed.source_operation.operation_nonce += 1;
                for _ in 0..2 {
                    executor::backend()
                        .abort_model_load(hostile.load, hostile.workspace, &renewed)
                        .expect("stable poisoned load abort");
                }
                executor::backend()
                    .release_workspace(hostile.workspace, &context)
                    .expect("the surviving workspace released");
                assert_eq!(executor::backend().model_records(), (0, 0, 0));
                eprintln!(
                    "genuine shape substitution raw={raw} expected_reason=metadata_shape INVALID no_engine no_model handle_canary=unchanged arena_refund=exact stable_abort original_operation_guard workspace=explicitly_released"
                );
            }
        }
        let mut reply: Option<SourceModelBeginReply> = None;
        let pair = adapter
            .begin_model_load(
                device,
                &context,
                &manifest_bytes,
                artifact_hash,
                &snapshot_repr,
                &policy,
                &mut reply,
            )
            .expect("begun");
        if let Some(tiers) = tiers {
            adapter
                .set_weight_tiers(pair.load, &context, &tiers)
                .expect("tiers set before the first write");
        }
        let directory = DISK_DIRECTORY
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(directory) = directory {
            let directory = tenta_device::plugin::repr::DiskDirectoryRepr::of(
                directory.to_str().expect("a UTF-8 directory"),
            )
            .expect("an absolute directory");
            let status = (plugin::disk_directory_table()
                .set_disk_directory
                .expect("group 46"))(pair.load, &context, &directory);
            assert_eq!(
                status,
                Status::OK,
                "the disk directory set before the first write"
            );
        }
        if !refused.is_empty() {
            let mut answers = vec![PrecisionRoleRepr::UNWRITTEN; refused.len()];
            let refusal = adapter
                .set_precision_plan(pair.load, &context, refused, &mut answers)
                .expect_err("a plan whose accounting is not the workspace's");
            assert!(
                matches!(
                    refusal,
                    tenta_device::plugin::error::PluginRefusal::PluginRefused {
                        status: tenta_device::plugin::status::Status::INVALID,
                        ..
                    }
                ),
                "{refusal:?}"
            );
        }
        let mut plan_answers = Vec::new();
        if !plan.is_empty() {
            plan_answers = vec![PrecisionRoleRepr::UNWRITTEN; plan.len()];
            adapter
                .set_precision_plan(pair.load, &context, plan, &mut plan_answers)
                .expect("the plan is set before the first write");
        }
        produced
            .upload(&model, |chunk| -> Result<(), Box<dyn std::error::Error>> {
                adapter.write_model_chunk(
                    pair.load,
                    &context,
                    chunk.component,
                    chunk.offset,
                    chunk.bytes,
                    ContentHashRepr::of(&chunk.hash)?,
                )?;
                Ok(())
            })
            .expect("uploaded");
        executor::backend().report_model_host_backings(pair.load, None);
        let sealed = adapter
            .seal_model(pair.load, pair.workspace, &context)
            .unwrap_or_else(|refused| panic!("sealed: {refused:?}: {}", last_reason()));
        executor::backend().report_model_host_backings(pair.load, Some(sealed));
        assert_eq!(
            adapter
                .seal_model(pair.load, pair.workspace, &context)
                .expect("live replay"),
            sealed
        );
        if crate::encoder_layout::EncoderFamily::of(&snapshot_repr.shape).is_some()
            && executor::backend().model_records().1 == 1
        {
            let working = adapter
                .working_set(
                    device,
                    &snapshot_repr.shape,
                    u64::from(seats),
                    seating.window(),
                    512,
                )
                .expect("matching non-KV prediction");
            let seat = SeatContextRepr {
                struct_size: std::mem::size_of::<SeatContextRepr>(),
                security: LOAD_ENVELOPE,
                device_incarnation: device.generation(),
                model: sealed,
                workspace: pair.workspace,
                slot: 0,
                waiting: 0,
            };
            let ledger = executor::backend()
                .get_placement_ledger(&seat)
                .expect("sole encoder before ABI buffers");
            let backings = executor::backend().resident_control_backings();
            eprintln!(
                "sole encoder model={} prediction_bytes={} budgeted={} allocations={} ledger_working={} unified_total={} parameter_backing={} cache={} card_says={} unaccounted={} host_control_raw={backings:?}",
                model_path.display(),
                working.bytes,
                working.budgeted,
                working.allocations,
                ledger.working,
                ledger.on_card_total,
                ledger.weights,
                ledger.cache,
                ledger.card_says,
                ledger.unaccounted
            );
            ledger
                .admit(0)
                .expect("whole owned backing ledger admitted");
            // the ledger's working figure holds the buffers in whole pages and the resident control tables, host memory the
            // device's working set leaves to the host's RAM line
            let page = crate::platform::page_bytes().expect("page");
            let control_charge = backings
                .iter()
                .map(|bytes| crate::placement::charged(*bytes as u64, page))
                .sum::<u64>();
            assert_eq!(
                working.budgeted + control_charge,
                ledger.working,
                "sole persistent encoder non-KV prediction equals actual ledger"
            );
            assert!(
                working.bytes <= working.budgeted,
                "the bytes within the pages"
            );
        }
        let executable = adapter
            .compile_region(device, &ArtifactRepr::NULL)
            .expect("a region from no artifact");
        let world = ConformanceWorld {
            security: LOAD_ENVELOPE,
            ..ConformanceWorld::fixed()
        };
        let row_bytes = usize::try_from(snapshot_repr.shape.vocabulary).expect("a width") * 4;
        // a one-budget workspace's id bound is no count of rows a batch writes: 64 rows, a call's most
        let seats = match seating {
            Seating::OneBudget { seats, .. } | Seating::OneBudgetWindowed { seats, .. } => {
                seats.min(64)
            }
            _ => seats,
        };
        let input = adapter
            .alloc(device, (STEP_PAYLOAD_SEAT_HEADER_BYTES + 4 * 1024) as u64)
            .expect("an input");
        // One row a seat: a batched decode writes every seat's row into the bound output.
        let output = adapter
            .alloc(device, (row_bytes * seats as usize) as u64)
            .expect("an output");
        let windows: &[ExecutionBufferRepr] = match seating {
            Seating::One => &[],
            Seating::Bound { .. }
            | Seating::Windowed { .. }
            | Seating::OneBudget { .. }
            | Seating::OneBudgetWindowed { .. } => &[ExecutionBufferRepr::new(
                output,
                0,
                (row_bytes * seats as usize) as u64,
                1,
                ExecutionBufferRepr::ACCESS_WRITE,
            )],
        };
        adapter
            .bind(executable, &conformance::bind_info(&world), windows)
            .expect("bound");
        let stepping = Self {
            adapter,
            backend,
            device,
            executable,
            world,
            input,
            output,
            row_bytes,
            shape: snapshot_repr.shape,
            model: sealed,
            workspace: pair.workspace,
            load: pair.load,
            context,
            ledger,
            plan_answers,
        };
        let mut stepping = stepping;
        if let Seating::Bound { .. }
        | Seating::Windowed { .. }
        | Seating::OneBudget { .. }
        | Seating::OneBudgetWindowed { .. } = seating
        {
            let seat = stepping.seat(0);
            stepping
                .adapter
                .bind_model(stepping.executable, &seat)
                .expect("the executable bound to the model");
        }
        stepping
    }

    /// The seat context of `slot` in this model's workspace.
    fn seat(&self, slot: u32) -> SeatContextRepr {
        SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: LOAD_ENVELOPE,
            device_incarnation: self.device.generation(),
            model: self.model,
            workspace: self.workspace,
            slot,
            waiting: 0,
        }
    }

    /// The prefix context of `slot`, for the prefix words.
    fn prefix(&self, slot: u32) -> PrefixContextRepr {
        PrefixContextRepr {
            struct_size: std::mem::size_of::<PrefixContextRepr>(),
            security: LOAD_ENVELOPE,
            device_incarnation: self.device.generation(),
            model: self.model,
            workspace: self.workspace,
            slot,
            reserved: 0,
            handle: 0,
            positions: 16,
            was_at: 0,
            at: 0,
        }
    }

    /// The group 28 share of `slot`: `handle` over `positions` under `scope`, owned by the request
    /// `(tenant, context)`.
    fn share(
        &self,
        slot: u32,
        handle: u64,
        positions: u64,
        scope: u32,
        owner: (u64, u64),
    ) -> PrefixShareRepr {
        PrefixShareRepr {
            struct_size: std::mem::size_of::<PrefixShareRepr>(),
            security: LOAD_ENVELOPE,
            device_incarnation: self.device.generation(),
            model: self.model,
            workspace: self.workspace,
            slot,
            scope,
            handle,
            positions,
            owner_tenant: owner.0,
            owner_context: owner.1,
        }
    }

    /// One `TFS2` execute of `slot` from `first`: the event, the row's greatest token and the row.
    fn seat_row(
        &mut self,
        slot: u32,
        first: u64,
        tokens: &[u32],
        intent: u64,
    ) -> PluginResult<(EventHandle, u32, Vec<u8>)> {
        let mut payload = Vec::new();
        payload.extend_from_slice(&STEP_PAYLOAD_SEAT_MAGIC.to_le_bytes());
        payload.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
        payload.extend_from_slice(&first.to_le_bytes());
        payload.extend_from_slice(&slot.to_le_bytes());
        payload.extend_from_slice(&0_u32.to_le_bytes());
        for token in tokens {
            payload.extend_from_slice(&token.to_le_bytes());
        }
        self.execute_payload(&payload, intent)
    }

    /// `slot`'s prompt and `continuations` greedy steps through `TFS2`: every row and the tokens.
    fn seat_rows(
        &mut self,
        slot: u32,
        prompt: &[u32],
        continuations: usize,
        intent: u64,
    ) -> (Vec<Vec<u8>>, Vec<u32>) {
        let (event, mut token, row) = self.seat_row(slot, 0, prompt, intent).expect("the prompt");
        self.adapter.wait_event(event, u64::MAX).expect("waited");
        let mut rows = vec![row];
        let mut tokens = vec![token];
        for step in 0..continuations {
            let (event, next, row) = self
                .seat_row(
                    slot,
                    (prompt.len() + step) as u64,
                    &[token],
                    intent + 1 + step as u64,
                )
                .expect("a continuation");
            self.adapter.wait_event(event, u64::MAX).expect("waited");
            rows.push(row);
            tokens.push(next);
            token = next;
        }
        (rows, tokens)
    }

    /// **One batched decode** (group 15): each `(slot, token, position)` a step, every row read
    /// back in submitted order.
    fn batched(&mut self, steps: &[(u32, u32, u64)]) -> PluginResult<Vec<Vec<u8>>> {
        let steps: Vec<BatchedStepRepr> = steps
            .iter()
            .map(|&(slot, token, position)| BatchedStepRepr {
                struct_size: std::mem::size_of::<BatchedStepRepr>(),
                slot,
                token,
                position,
            })
            .collect();
        let mut presence = vec![0_u8; steps.len()];
        let seat = self.seat(steps[0].slot);
        let written = self
            .adapter
            .decode_batched(self.executable, &seat, &steps, &mut presence)?;
        assert_eq!(written, steps.len() as u64, "a row a step");
        assert!(presence.iter().all(|mark| *mark == 1), "{presence:?}");
        let mut rows = vec![0_u8; self.row_bytes * steps.len()];
        let event = self
            .adapter
            .copy_to_host(self.device, self.output, 0, &mut rows)?;
        self.adapter.wait_event(event, u64::MAX)?;
        Ok(rows
            .chunks_exact(self.row_bytes)
            .map(<[u8]>::to_vec)
            .collect())
    }

    /// **One `step_rows`** (group 17): each `(slot, token, position)` a step, every row answered into
    /// the caller's own storage in submitted order, as the bytes `batched` reads back.
    fn rows_of(&mut self, steps: &[(u32, u32, u64)]) -> PluginResult<Vec<Vec<u8>>> {
        let steps: Vec<BatchedStepRepr> = steps
            .iter()
            .map(|&(slot, token, position)| BatchedStepRepr {
                struct_size: std::mem::size_of::<BatchedStepRepr>(),
                slot,
                token,
                position,
            })
            .collect();
        let mut presence = vec![0_u8; steps.len()];
        let seat = self.seat(steps[0].slot);
        let mut owned = vec![vec![f32::NAN; self.row_bytes / 4]; steps.len()];
        let mut destinations: Vec<&mut [f32]> = owned.iter_mut().map(Vec::as_mut_slice).collect();
        let written = self.adapter.step_rows(
            self.executable,
            &seat,
            &steps,
            &mut destinations,
            &mut presence,
        )?;
        assert_eq!(written, steps.len() as u64, "a row a step");
        assert!(presence.iter().all(|mark| *mark == 1), "{presence:?}");
        Ok(owned
            .iter()
            .map(|row| row.iter().flat_map(|value| value.to_le_bytes()).collect())
            .collect())
    }

    /// **One `step_greedy`** (group 33): the steps of [`Self::rows_of`] with a flag a step; the rows
    /// of the unflagged steps (bytes) and the picks of the flagged ones, each in step order.
    fn greedy_of(
        &mut self,
        steps: &[(u32, u32, u64)],
        flags: &[u8],
    ) -> PluginResult<(
        Vec<Vec<u8>>,
        Vec<tenta_device::plugin::repr::GreedyPickRepr>,
    )> {
        let steps: Vec<BatchedStepRepr> = steps
            .iter()
            .map(|&(slot, token, position)| BatchedStepRepr {
                struct_size: std::mem::size_of::<BatchedStepRepr>(),
                slot,
                token,
                position,
            })
            .collect();
        let mut presence = vec![0_u8; steps.len()];
        let seat = self.seat(steps[0].slot);
        let unflagged = flags.iter().filter(|flag| **flag == 0).count();
        let mut owned = vec![vec![f32::NAN; self.row_bytes / 4]; unflagged];
        let mut destinations: Vec<&mut [f32]> = owned.iter_mut().map(Vec::as_mut_slice).collect();
        let mut picks = vec![
            tenta_device::plugin::repr::GreedyPickRepr::of_row(&[0.0]);
            steps.len() - unflagged
        ];
        let written = self.adapter.step_greedy(
            self.executable,
            &seat,
            &steps,
            flags,
            &mut destinations,
            &mut picks,
            &mut presence,
        )?;
        assert_eq!(written, steps.len() as u64, "an answer a step");
        Ok((
            owned
                .iter()
                .map(|row| row.iter().flat_map(|value| value.to_le_bytes()).collect())
                .collect(),
            picks,
        ))
    }

    /// **One `prefill_greedy`** (group 33): the chunks of [`Self::prefill_rows`] with a flag a chunk
    /// (only a deciding chunk flagged); the unflagged deciding chunks' rows (bytes) and the flagged
    /// ones' picks, each in chunk order.
    fn prefill_greedy_of(
        &mut self,
        chunks: &[(u32, bool, u64, Vec<u32>)],
        flags: &[u8],
    ) -> PluginResult<(
        Vec<Vec<u8>>,
        Vec<tenta_device::plugin::repr::GreedyPickRepr>,
    )> {
        let inputs: Vec<tenta_device::plugin::repr::PrefillChunkInput<'_>> = chunks
            .iter()
            .map(
                |(slot, decides, first, tokens)| tenta_device::plugin::repr::PrefillChunkInput {
                    slot: *slot,
                    decides: *decides,
                    decode_row: false,
                    first_position: *first,
                    tokens,
                    prompt_end: *first + tokens.len() as u64,
                },
            )
            .collect();
        let picked = flags.iter().filter(|flag| **flag == 1).count();
        let unflagged = chunks.iter().filter(|chunk| chunk.1).count() - picked;
        let seat = self.seat(chunks[0].0);
        let (mut owned, mut picks) = self.greedy_buffers(unflagged, picked);
        let mut rows: Vec<&mut [f32]> = owned.iter_mut().map(Vec::as_mut_slice).collect();
        let written = self.adapter.prefill_greedy(
            self.executable,
            &seat,
            &inputs,
            flags,
            &mut rows,
            &mut picks,
        )?;
        assert_eq!(
            written as usize,
            unflagged + picked,
            "an answer a deciding chunk"
        );
        Ok((row_bytes(&owned), picks))
    }

    /// **One `verify_greedy`** (group 33): the runs of [`Self::verify`] with a flag a run; the
    /// unflagged runs' rows (bytes) and the flagged runs' picks, each in run then token order.
    fn verify_greedy_of(
        &mut self,
        runs: &[(u32, u64, Vec<u32>)],
        flags: &[u8],
    ) -> PluginResult<(
        Vec<Vec<u8>>,
        Vec<tenta_device::plugin::repr::GreedyPickRepr>,
    )> {
        let inputs: Vec<tenta_device::plugin::repr::VerifyRunInput<'_>> = runs
            .iter()
            .map(
                |(slot, first, tokens)| tenta_device::plugin::repr::VerifyRunInput {
                    slot: *slot,
                    first_position: *first,
                    tokens,
                },
            )
            .collect();
        let picked: usize = runs
            .iter()
            .zip(flags)
            .filter(|(_, flag)| **flag == 1)
            .map(|(run, _)| run.2.len())
            .sum();
        let total: usize = runs.iter().map(|run| run.2.len()).sum();
        let seat = self.seat(runs[0].0);
        let (mut owned, mut picks) = self.greedy_buffers(total - picked, picked);
        let mut rows: Vec<&mut [f32]> = owned.iter_mut().map(Vec::as_mut_slice).collect();
        let written = self.adapter.verify_greedy(
            self.executable,
            &seat,
            &inputs,
            flags,
            &mut rows,
            &mut picks,
        )?;
        assert_eq!(written as usize, total, "an answer a row");
        Ok((row_bytes(&owned), picks))
    }

    /// Row destinations full of NaN and pick destinations of a placeholder, for a greedy word.
    fn greedy_buffers(
        &self,
        rows: usize,
        picks: usize,
    ) -> (
        Vec<Vec<f32>>,
        Vec<tenta_device::plugin::repr::GreedyPickRepr>,
    ) {
        (
            vec![vec![f32::NAN; self.row_bytes / 4]; rows],
            vec![tenta_device::plugin::repr::GreedyPickRepr::of_row(&[0.0]); picks],
        )
    }

    /// **One `step_sampled`** (ABI 45 group 42): the steps of [`Self::rows_of`] with a kind and the
    /// sampling parameters a step; the rows of the kind-0 steps (bytes), the greedy picks of the
    /// kind-1 ones and the sampled picks of the kind-2 ones, each in step order.
    #[allow(clippy::type_complexity)]
    fn sampled_of(
        &mut self,
        steps: &[(u32, u32, u64)],
        kinds: &[u8],
        params: &[tenta_device::plugin::repr::SamplingParamsRepr],
    ) -> PluginResult<(
        Vec<Vec<u8>>,
        Vec<tenta_device::plugin::repr::GreedyPickRepr>,
        Vec<tenta_device::plugin::repr::SampledPickRepr>,
    )> {
        let steps: Vec<BatchedStepRepr> = steps
            .iter()
            .map(|&(slot, token, position)| BatchedStepRepr {
                struct_size: std::mem::size_of::<BatchedStepRepr>(),
                slot,
                token,
                position,
            })
            .collect();
        let mut presence = vec![0_u8; steps.len()];
        let seat = self.seat(steps[0].slot);
        let count = |wanted: u8| kinds.iter().filter(|kind| **kind == wanted).count();
        let (mut owned, mut greedy) = self.greedy_buffers(count(0), count(1));
        let mut sampled = vec![tenta_device::plugin::repr::SampledPickRepr::default(); count(2)];
        let mut destinations: Vec<&mut [f32]> = owned.iter_mut().map(Vec::as_mut_slice).collect();
        let written = self.adapter.step_sampled(
            self.executable,
            &seat,
            &steps,
            kinds,
            params,
            &mut destinations,
            &mut greedy,
            &mut sampled,
            &mut presence,
        )?;
        assert_eq!(written, steps.len() as u64, "an answer a step");
        Ok((row_bytes(&owned), greedy, sampled))
    }

    /// **One `verify_sampled`** (ABI 45 group 42): the runs of [`Self::verify`] with a kind and the
    /// sampling parameters a run; the answers by kind, in run then token order.
    #[allow(clippy::type_complexity)]
    fn verify_sampled_of(
        &mut self,
        runs: &[(u32, u64, Vec<u32>)],
        kinds: &[u8],
        params: &[tenta_device::plugin::repr::SamplingParamsRepr],
    ) -> PluginResult<(
        Vec<Vec<u8>>,
        Vec<tenta_device::plugin::repr::GreedyPickRepr>,
        Vec<tenta_device::plugin::repr::SampledPickRepr>,
    )> {
        let inputs: Vec<tenta_device::plugin::repr::VerifyRunInput<'_>> = runs
            .iter()
            .map(
                |(slot, first, tokens)| tenta_device::plugin::repr::VerifyRunInput {
                    slot: *slot,
                    first_position: *first,
                    tokens,
                },
            )
            .collect();
        let rows_of_kind = |wanted: u8| -> usize {
            runs.iter()
                .zip(kinds)
                .filter(|(_, kind)| **kind == wanted)
                .map(|(run, _)| run.2.len())
                .sum()
        };
        let total: usize = runs.iter().map(|run| run.2.len()).sum();
        let seat = self.seat(runs[0].0);
        let (mut owned, mut greedy) = self.greedy_buffers(rows_of_kind(0), rows_of_kind(1));
        let mut sampled =
            vec![tenta_device::plugin::repr::SampledPickRepr::default(); rows_of_kind(2)];
        let mut rows: Vec<&mut [f32]> = owned.iter_mut().map(Vec::as_mut_slice).collect();
        let written = self.adapter.verify_sampled(
            self.executable,
            &seat,
            &inputs,
            kinds,
            params,
            &mut rows,
            &mut greedy,
            &mut sampled,
        )?;
        assert_eq!(written as usize, total, "an answer a row");
        Ok((row_bytes(&owned), greedy, sampled))
    }

    /// **One `enqueue_step_rows` and its `collect_step`** (group 35): the same steps as
    /// [`Self::rows_of`], answered through a ticket.
    fn rows_through_a_ticket(
        &mut self,
        steps: &[(u32, u32, u64)],
        ticket: u64,
    ) -> PluginResult<Vec<Vec<u8>>> {
        let steps: Vec<BatchedStepRepr> = steps
            .iter()
            .map(|&(slot, token, position)| BatchedStepRepr {
                struct_size: std::mem::size_of::<BatchedStepRepr>(),
                slot,
                token,
                position,
            })
            .collect();
        let seat = self.seat(steps[0].slot);
        self.adapter
            .enqueue_step_rows(self.executable, &seat, &steps, ticket)?;
        // A poll never waits: it answers pending until the pass is done.
        let started = std::time::Instant::now();
        loop {
            let state = self.adapter.poll_step(self.executable, ticket)?.state;
            if state == tenta_device::plugin::repr::StepStateRepr::done().state {
                break;
            }
            assert_eq!(
                state,
                tenta_device::plugin::repr::StepStateRepr::pending().state,
                "a live step is pending or done"
            );
            assert!(
                started.elapsed().as_secs() < 60,
                "a step that never completes"
            );
            std::thread::yield_now();
        }
        let mut presence = vec![0_u8; steps.len()];
        let mut owned = vec![vec![f32::NAN; self.row_bytes / 4]; steps.len()];
        let mut destinations: Vec<&mut [f32]> = owned.iter_mut().map(Vec::as_mut_slice).collect();
        let written =
            self.adapter
                .collect_step(self.executable, ticket, &mut destinations, &mut presence)?;
        assert_eq!(written, steps.len() as u64, "a row a step");
        assert!(presence.iter().all(|mark| *mark == 1), "{presence:?}");
        Ok(owned
            .iter()
            .map(|row| row.iter().flat_map(|value| value.to_le_bytes()).collect())
            .collect())
    }

    /// One `TFS1` execute from `first`, under submission intent `intent`: the event, and the row's
    /// greatest token.
    fn step(
        &mut self,
        first: u64,
        tokens: &[u32],
        intent: u64,
    ) -> PluginResult<(EventHandle, u32)> {
        self.step_row(first, tokens, intent)
            .map(|(event, token, _)| (event, token))
    }

    /// [`Self::step`], with the whole logits row as the bytes the engine wrote.
    fn step_row(
        &mut self,
        first: u64,
        tokens: &[u32],
        intent: u64,
    ) -> PluginResult<(EventHandle, u32, Vec<u8>)> {
        let mut payload = Vec::new();
        payload.extend_from_slice(&STEP_PAYLOAD_MAGIC.to_le_bytes());
        payload.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
        payload.extend_from_slice(&first.to_le_bytes());
        for token in tokens {
            payload.extend_from_slice(&token.to_le_bytes());
        }
        self.execute_payload(&payload, intent)
    }

    /// One execute of `payload` under submission intent `intent`, its row read back.
    fn execute_payload(
        &mut self,
        payload: &[u8],
        intent: u64,
    ) -> PluginResult<(EventHandle, u32, Vec<u8>)> {
        let event = self
            .adapter
            .copy_from_host(self.device, self.input, 0, payload)?;
        self.adapter.wait_event(event, u64::MAX)?;
        let info = ExecuteInfoRepr {
            struct_size: std::mem::size_of::<ExecuteInfoRepr>(),
            identity: conformance::identity_for(&self.world, intent),
            exact_preconditions: SliceRepr::empty(),
            publication_contracts: SliceRepr::empty(),
            inputs: SliceRepr::empty(),
            outputs: SliceRepr::empty(),
        };
        let inputs = [ExecutionBufferRepr::new(
            self.input,
            0,
            payload.len() as u64,
            0,
            ExecutionBufferRepr::ACCESS_READ,
        )];
        let outputs = [ExecutionBufferRepr::new(
            self.output,
            0,
            self.row_bytes as u64,
            1,
            ExecutionBufferRepr::ACCESS_WRITE,
        )];
        let result = self.adapter.execute(
            self.executable,
            &info,
            &[conformance::requirement_for(2)],
            &[conformance::region_address()],
            &[],
            ExecutionBuffers::new(&inputs, &outputs),
        )?;
        let mut row = vec![0_u8; self.row_bytes];
        let event = self
            .adapter
            .copy_to_host(self.device, self.output, 0, &mut row)?;
        self.adapter.wait_event(event, u64::MAX)?;
        let mut best = (0_u32, f32::NEG_INFINITY);
        for (index, word) in row.as_chunks::<4>().0.iter().enumerate() {
            let value = f32::from_le_bytes(*word);
            if value > best.1 {
                best = (index as u32, value);
            }
        }
        Ok((result.event, best.0, row))
    }

    /// **One verify pass** (ABI 20 group 22) over `runs` of `(slot, first position, tokens)`:
    /// every row, in run order, as the bytes the engine wrote.
    fn verify(&mut self, runs: &[(u32, u64, Vec<u32>)]) -> PluginResult<Vec<Vec<u8>>> {
        let inputs: Vec<tenta_device::plugin::repr::VerifyRunInput<'_>> = runs
            .iter()
            .map(
                |(slot, first, tokens)| tenta_device::plugin::repr::VerifyRunInput {
                    slot: *slot,
                    first_position: *first,
                    tokens,
                },
            )
            .collect();
        let total: usize = runs.iter().map(|run| run.2.len()).sum();
        let width = self.row_bytes / 4;
        let mut buffers = vec![vec![0_f32; width]; total];
        let seat = self.seat(runs[0].0);
        let written = {
            let mut rows: Vec<&mut [f32]> = buffers.iter_mut().map(Vec::as_mut_slice).collect();
            self.adapter
                .verify_rows(self.executable, &seat, &inputs, &mut rows)?
        };
        assert_eq!(written as usize, total, "a row a token");
        Ok(buffers
            .iter()
            .map(|row| row.iter().flat_map(|value| value.to_le_bytes()).collect())
            .collect())
    }

    /// **One batched prefill** (ABI 30 group 31) over `chunks` of `(slot, decides, first, tokens)`:
    /// each deciding chunk's row, in chunk order, as the bytes the engine wrote.
    fn prefill_rows(
        &mut self,
        chunks: &[(u32, bool, u64, Vec<u32>)],
    ) -> PluginResult<Vec<Vec<u8>>> {
        self.prefill_rows_ending(chunks, &[])
    }

    /// [`Self::prefill_rows`] with chunk `i`'s prompt ending at `prompt_ends[i]` (ABI 48), at the
    /// chunk's own end where the slice names none.
    fn prefill_rows_ending(
        &mut self,
        chunks: &[(u32, bool, u64, Vec<u32>)],
        prompt_ends: &[Option<u64>],
    ) -> PluginResult<Vec<Vec<u8>>> {
        self.prefill_rows_marked(chunks, prompt_ends, &[])
    }

    /// [`Self::prefill_rows_ending`] with chunk `i` marked a decode row of its seat where `decode_rows[i]` (ABI 65), and
    /// unmarked where the slice names none.
    fn prefill_rows_marked(
        &mut self,
        chunks: &[(u32, bool, u64, Vec<u32>)],
        prompt_ends: &[Option<u64>],
        decode_rows: &[bool],
    ) -> PluginResult<Vec<Vec<u8>>> {
        let inputs: Vec<tenta_device::plugin::repr::PrefillChunkInput<'_>> = chunks
            .iter()
            .enumerate()
            .map(|(index, (slot, decides, first, tokens))| {
                tenta_device::plugin::repr::PrefillChunkInput {
                    slot: *slot,
                    decides: *decides,
                    decode_row: decode_rows.get(index).copied().unwrap_or(false),
                    first_position: *first,
                    tokens,
                    prompt_end: prompt_ends
                        .get(index)
                        .copied()
                        .flatten()
                        .unwrap_or(*first + tokens.len() as u64),
                }
            })
            .collect();
        let deciding = chunks.iter().filter(|chunk| chunk.1).count();
        let width = self.row_bytes / 4;
        let mut buffers = vec![vec![0_f32; width]; deciding];
        let seat = self.seat(chunks[0].0);
        let written = {
            let mut rows: Vec<&mut [f32]> = buffers.iter_mut().map(Vec::as_mut_slice).collect();
            self.adapter
                .prefill_rows(self.executable, &seat, &inputs, &mut rows)?
        };
        assert_eq!(written as usize, deciding, "a row a deciding chunk");
        Ok(buffers
            .iter()
            .map(|row| row.iter().flat_map(|value| value.to_le_bytes()).collect())
            .collect())
    }

    /// **One prompt chunk run** (ABI 72 group 48) over one seat's consecutive `chunks` of `(first, tokens)`, the last
    /// deciding, the prompt ending at the last chunk's end: the chunks written and the deciding row as the bytes the
    /// engine wrote.
    fn prefill_chunk_run(
        &mut self,
        slot: u32,
        chunks: &[(u64, Vec<u32>)],
    ) -> PluginResult<(u64, Vec<u8>)> {
        let end = chunks
            .last()
            .map_or(0, |(first, tokens)| first + tokens.len() as u64);
        let inputs: Vec<tenta_device::plugin::repr::PrefillChunkInput<'_>> = chunks
            .iter()
            .enumerate()
            .map(
                |(index, (first, tokens))| tenta_device::plugin::repr::PrefillChunkInput {
                    slot,
                    decides: index + 1 == chunks.len(),
                    decode_row: false,
                    first_position: *first,
                    tokens,
                    prompt_end: end,
                },
            )
            .collect();
        let mut row = vec![0_f32; self.row_bytes / 4];
        let seat = self.seat(slot);
        let mut completed = 0_u64;
        self.adapter.prefill_chunk_run(
            self.executable,
            &seat,
            &inputs,
            &mut [row.as_mut_slice()],
            &mut completed,
        )?;
        Ok((
            completed,
            row.iter().flat_map(|value| value.to_le_bytes()).collect(),
        ))
    }

    /// Ends the pending verify of every `(slot, kept)`.
    fn commit(&mut self, commits: &[(u32, u64)]) -> PluginResult<u64> {
        let reprs: Vec<tenta_device::plugin::repr::CommitVerifiedRepr> = commits
            .iter()
            .map(|&(slot, kept)| tenta_device::plugin::repr::CommitVerifiedRepr::new(slot, kept))
            .collect();
        let seat = self.seat(commits[0].0);
        self.adapter.commit_verified(&seat, &reprs)
    }

    /// The prompt and `continuations` greedy steps: every logits row, bit for bit, and the tokens.
    fn rows(&mut self, prompt: &[u32], continuations: usize) -> (Vec<Vec<u8>>, Vec<u32>) {
        let (event, mut token, row) = self.step_row(0, prompt, 5000).expect("the prompt");
        self.adapter.wait_event(event, u64::MAX).expect("waited");
        let mut rows = vec![row];
        let mut tokens = vec![token];
        for step in 0..continuations {
            let (event, next, row) = self
                .step_row((prompt.len() + step) as u64, &[token], 5001 + step as u64)
                .expect("a continuation");
            self.adapter.wait_event(event, u64::MAX).expect("waited");
            rows.push(row);
            tokens.push(next);
            token = next;
        }
        (rows, tokens)
    }
}

/// **The hybrid Qwen3.5 0.8B through group 33 on the M5**: over rounds of two seats with mixed flags,
/// a flagged step's pick is `GreedyPickRepr::of_row` of the row `step_rows` answers on an
/// identical twin, and an unflagged step's row is that row, bit for bit.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_step_greedy_answers_the_pick_of_the_row_step_rows_answers() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let seating = || Seating::Bound {
        seats: 2,
        pool_positions: 1024,
    };
    let mut direct = Stepping::open_seated(&path, seating());
    let mut greedy = Stepping::open_seated(&path, seating());
    let mut positions = [0_u64; 2];
    let mut tokens = [0_u32; 2];
    let mut intent = 9000_u64;
    for (seat, length) in [23_usize, 9].iter().enumerate() {
        let prompt: Vec<u32> = (0..*length)
            .map(|index| 1 + ((seat * 977 + index * 31) % 30_000) as u32)
            .collect();
        for stepping in [&mut direct, &mut greedy] {
            intent += 1;
            let (event, token, _) = stepping
                .seat_row(seat as u32, 0, &prompt, intent)
                .expect("a prompt");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            tokens[seat] = token;
        }
        positions[seat] = *length as u64;
    }
    for round in 0..8_usize {
        let steps: Vec<(u32, u32, u64)> = (0..2)
            .map(|seat| (seat as u32, tokens[seat], positions[seat]))
            .collect();
        let flags: [u8; 2] = match round % 4 {
            0 => [1, 1],
            1 => [1, 0],
            2 => [0, 1],
            _ => [0, 0],
        };
        let rows = direct.rows_of(&steps).expect("step_rows");
        let (kept, picks) = greedy.greedy_of(&steps, &flags).expect("step_greedy");
        let (mut kept, mut picks) = (kept.into_iter(), picks.into_iter());
        for (index, flag) in flags.iter().enumerate() {
            if *flag == 1 {
                let floats: Vec<f32> = rows[index]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word))
                    .collect();
                let expected = tenta_device::plugin::repr::GreedyPickRepr::of_row(&floats);
                let got = picks.next().expect("a pick");
                assert_eq!(
                    (got.token, got.candidates, got.value),
                    (expected.token, expected.candidates, expected.value),
                    "round {round}: seat {index}'s pick"
                );
                tokens[index] = got.token;
            } else {
                let got = kept.next().expect("a row");
                assert!(got == rows[index], "round {round}: seat {index}'s row");
                let mut best = (0_u32, f32::NEG_INFINITY);
                for (word, value) in got.as_chunks::<4>().0.iter().enumerate() {
                    let value = f32::from_le_bytes(*value);
                    if value > best.1 {
                        best = (word as u32, value);
                    }
                }
                tokens[index] = best.0;
            }
            positions[index] += 1;
        }
    }
}

/// The bytes of each row, as a word answers them.
fn row_bytes(rows: &[Vec<f32>]) -> Vec<Vec<u8>> {
    rows.iter()
        .map(|row| row.iter().flat_map(|value| value.to_le_bytes()).collect())
        .collect()
}

/// The floats of a row's bytes.
fn row_floats(row: &[u8]) -> Vec<f32> {
    row.as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

/// **Checks a greedy word's answers against the rows word's** on an identical twin: a flagged
/// entry's pick is `GreedyPickRepr::of_row` of the row the rows word answered (all 16 bytes), an
/// unflagged entry's row is that row bit for bit; and the host copied out of the device exactly
/// the unflagged rows and a 16-byte record a flagged row, never a flagged row's logits. Answers
/// the greedy token of every entry.
fn greedy_against_rows(
    what: &str,
    flags: &[bool],
    rows: &[Vec<u8>],
    answers: (
        Vec<Vec<u8>>,
        Vec<tenta_device::plugin::repr::GreedyPickRepr>,
    ),
    read_bytes: usize,
) -> Vec<u32> {
    let (kept, picks) = answers;
    let (mut kept, mut picks) = (kept.into_iter(), picks.into_iter());
    let mut tokens = Vec::with_capacity(flags.len());
    let mut expected_bytes = 0;
    for (index, (flag, row)) in flags.iter().zip(rows).enumerate() {
        let expected = tenta_device::plugin::repr::GreedyPickRepr::of_row(&row_floats(row));
        if *flag {
            let got = picks.next().expect("a pick");
            assert_eq!(
                (got.token, got.candidates, got.value, got.reserved),
                (
                    expected.token,
                    expected.candidates,
                    expected.value,
                    expected.reserved
                ),
                "{what}: entry {index}'s pick"
            );
            expected_bytes += 16;
        } else {
            let got = kept.next().expect("a row");
            assert!(&got == row, "{what}: entry {index}'s row");
            expected_bytes += row.len();
        }
        tokens.push(expected.token);
    }
    assert!(
        kept.next().is_none() && picks.next().is_none(),
        "{what}: every answer once"
    );
    assert_eq!(
        read_bytes, expected_bytes,
        "{what}: the host copied the unflagged rows and a record a flagged row, no flagged row"
    );
    tokens
}

/// **Every group 33 word answers a flagged row from the device pick** (`pick_rows_f32`), on a twin
/// stepped through the rows words: a batched prefill (a non-deciding chunk beside flagged deciding
/// chunks, then a mixed call), decode rounds of four seats fully flagged, mixed, unflagged, in
/// another order and of one seat alone, a verify of three runs with flagged and unflagged runs, a
/// commit and the round after it, and a lone flagged verify run. Each flagged pick equals
/// `GreedyPickRepr::of_row` of the twin's row, each unflagged row its row, and the host copies a
/// 16-byte record a flagged row and no flagged logits.
///
/// **Mutation.** Copy a flagged row's logits to the host, pick on the host, pick another row than
/// the one flagged, or answer the picks out of order: this fails.
fn run_greedy_words_answer_the_device_pick(path: &std::path::Path) {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let seating = || Seating::Bound {
        seats: 4,
        pool_positions: 2048,
    };
    let mut direct = Stepping::open_seated(path, seating());
    let mut greedy = Stepping::open_seated(path, seating());
    let prompts: Vec<Vec<u32>> = [23_usize, 9, 40, 17]
        .iter()
        .enumerate()
        .map(|(seat, length)| {
            (0..*length)
                .map(|index| 1 + ((seat * 977 + index * 31) % 30_000) as u32)
                .collect()
        })
        .collect();
    let mut tokens = [0_u32; 4];
    let mut positions = [0_u64; 4];
    // The prompts: seat 3's first chunk decides nothing beside two flagged deciding chunks; then a
    // mixed call (seat 2 unflagged, seat 3's last chunk flagged).
    // `(slot, decides, first, tokens)` chunks and a flag a chunk.
    type Call = (Vec<(u32, bool, u64, Vec<u32>)>, Vec<u8>);
    let calls: [Call; 2] = [
        (
            vec![
                (0, true, 0, prompts[0].clone()),
                (1, true, 0, prompts[1].clone()),
                (3, false, 0, prompts[3][..8].to_vec()),
            ],
            vec![1, 1, 0],
        ),
        (
            vec![
                (2, true, 0, prompts[2].clone()),
                (3, true, 8, prompts[3][8..].to_vec()),
            ],
            vec![0, 1],
        ),
    ];
    for (call, (chunks, flags)) in calls.iter().enumerate() {
        let rows = direct.prefill_rows(chunks).expect("prefill_rows");
        let _ = crate::platform::take_read_bytes();
        let answers = greedy
            .prefill_greedy_of(chunks, flags)
            .expect("prefill_greedy");
        let deciding: Vec<bool> = chunks
            .iter()
            .zip(flags)
            .filter(|(chunk, _)| chunk.1)
            .map(|(_, flag)| *flag == 1)
            .collect();
        let picked = greedy_against_rows(
            &format!("prefill call {call}"),
            &deciding,
            &rows,
            answers,
            crate::platform::take_read_bytes(),
        );
        for (chunk, token) in chunks.iter().filter(|chunk| chunk.1).zip(picked) {
            tokens[chunk.0 as usize] = token;
            positions[chunk.0 as usize] = chunk.2 + chunk.3.len() as u64;
        }
    }
    // Decode rounds: fully flagged, mixed, unflagged, another order, one seat alone.
    let rounds: [(&[usize], &[bool]); 6] = [
        (&[0, 1, 2, 3], &[true, true, true, true]),
        (&[0, 1, 2, 3], &[true, false, false, true]),
        (&[3, 2, 1, 0], &[false, true, true, false]),
        (&[0, 1, 2, 3], &[false, false, false, false]),
        (&[2], &[true]),
        (&[1, 3, 0, 2], &[true, true, false, true]),
    ];
    for (round, (order, flags)) in rounds.iter().enumerate() {
        let steps: Vec<(u32, u32, u64)> = order
            .iter()
            .map(|&seat| (seat as u32, tokens[seat], positions[seat]))
            .collect();
        let rows = direct.rows_of(&steps).expect("step_rows");
        let _ = crate::platform::take_read_bytes();
        let bytes: Vec<u8> = flags.iter().map(|flag| u8::from(*flag)).collect();
        let answers = greedy.greedy_of(&steps, &bytes).expect("step_greedy");
        let picked = greedy_against_rows(
            &format!("round {round}"),
            flags,
            &rows,
            answers,
            crate::platform::take_read_bytes(),
        );
        for (&seat, token) in order.iter().zip(picked) {
            tokens[seat] = token;
            positions[seat] += 1;
        }
    }
    // A verify of three runs, the middle one unflagged, then a commit on both twins.
    let runs: Vec<(u32, u64, Vec<u32>)> = [(0_usize, 3_usize), (2, 1), (3, 4)]
        .iter()
        .map(|&(seat, length)| {
            let mut run = vec![tokens[seat]];
            run.extend((1..length).map(|index| 100 + (seat * 53 + index * 17) as u32));
            (seat as u32, positions[seat], run)
        })
        .collect();
    let rows = direct.verify(&runs).expect("verify_rows");
    let _ = crate::platform::take_read_bytes();
    let run_flags = [1_u8, 0, 1];
    let answers = greedy
        .verify_greedy_of(&runs, &run_flags)
        .expect("verify_greedy");
    let per_row: Vec<bool> = runs
        .iter()
        .zip(run_flags)
        .flat_map(|(run, flag)| std::iter::repeat_n(flag == 1, run.2.len()))
        .collect();
    let picked = greedy_against_rows(
        "verify",
        &per_row,
        &rows,
        answers,
        crate::platform::take_read_bytes(),
    );
    let kept: Vec<(u32, u64)> = vec![(0, 2), (2, 1), (3, 3)];
    direct.commit(&kept).expect("a commit");
    greedy.commit(&kept).expect("a commit");
    let mut row = 0;
    for (run, &(seat, keep)) in runs.iter().zip(&kept) {
        tokens[seat as usize] = picked[row + keep as usize - 1];
        positions[seat as usize] += keep;
        row += run.2.len();
    }
    // The round after the commit, every seat flagged.
    let steps: Vec<(u32, u32, u64)> = (0..4)
        .map(|seat| (seat as u32, tokens[seat], positions[seat]))
        .collect();
    let rows = direct.rows_of(&steps).expect("step_rows");
    let _ = crate::platform::take_read_bytes();
    let answers = greedy
        .greedy_of(&steps, &[1, 1, 1, 1])
        .expect("step_greedy");
    let picked = greedy_against_rows(
        "after the commit",
        &[true; 4],
        &rows,
        answers,
        crate::platform::take_read_bytes(),
    );
    for (seat, token) in picked.into_iter().enumerate() {
        tokens[seat] = token;
        positions[seat] += 1;
    }
    // One flagged verify run alone.
    let lone = vec![(1_u32, positions[1], vec![tokens[1], 7, 11])];
    let rows = direct.verify(&lone).expect("verify_rows");
    let _ = crate::platform::take_read_bytes();
    let answers = greedy.verify_greedy_of(&lone, &[1]).expect("verify_greedy");
    greedy_against_rows(
        "a lone verify run",
        &[true; 3],
        &rows,
        answers,
        crate::platform::take_read_bytes(),
    );
}

#[test]
#[ignore = "reads the 4.5 GB Bielik 7B file; run with --ignored"]
fn bielik_7b_greedy_words_answer_the_device_pick_of_the_rows() {
    run_greedy_words_answer_the_device_pick(&bielik_7b());
}

#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_greedy_words_answer_the_device_pick_of_the_rows() {
    run_greedy_words_answer_the_device_pick(&qwen35("Qwen3.5-0.8B-Q4_K_M.gguf"));
}

/// **Checks a sampled word's answers against the rows word's** on an identical twin: a kind-2 row's
/// record is `SampledPickRepr::of_row` of the row the rows word answered under that row's own
/// parameters (all 16 bytes), a kind-1 row's record is `GreedyPickRepr::of_row` of it, a kind-0
/// row is that row bit for bit; and the host copied out of the device exactly the kind-0 rows and a
/// 16-byte record a picked row. Answers the token of every entry (the sampled or greedy one; a
/// kind-0 row answers its greedy token).
fn sampled_against_rows(
    what: &str,
    kinds: &[(u8, tenta_device::plugin::repr::SamplingParamsRepr)],
    rows: &[Vec<u8>],
    answers: (
        Vec<Vec<u8>>,
        Vec<tenta_device::plugin::repr::GreedyPickRepr>,
        Vec<tenta_device::plugin::repr::SampledPickRepr>,
    ),
    read_bytes: usize,
) -> Vec<u32> {
    let (kept, greedy, sampled) = answers;
    let (mut kept, mut greedy, mut sampled) =
        (kept.into_iter(), greedy.into_iter(), sampled.into_iter());
    let mut tokens = Vec::with_capacity(kinds.len());
    let mut expected_bytes = 0;
    for (index, ((kind, params), row)) in kinds.iter().zip(rows).enumerate() {
        let floats = row_floats(row);
        match kind {
            0 => {
                let got = kept.next().expect("a row");
                assert!(&got == row, "{what}: entry {index}'s row");
                expected_bytes += row.len();
                tokens.push(tenta_device::plugin::repr::GreedyPickRepr::of_row(&floats).token);
            }
            1 => {
                let expected = tenta_device::plugin::repr::GreedyPickRepr::of_row(&floats);
                let got = greedy.next().expect("a greedy pick");
                assert_eq!(
                    (got.token, got.candidates, got.value, got.reserved),
                    (
                        expected.token,
                        expected.candidates,
                        expected.value,
                        expected.reserved
                    ),
                    "{what}: entry {index}'s greedy pick"
                );
                expected_bytes += 16;
                tokens.push(expected.token);
            }
            _ => {
                let expected = tenta_device::plugin::repr::SampledPickRepr::of_row(&floats, params);
                let got = sampled.next().expect("a sampled pick");
                assert_eq!(
                    got, expected,
                    "{what}: entry {index}'s sampled pick {params:?}"
                );
                expected_bytes += 16;
                tokens.push(expected.token);
            }
        }
    }
    assert!(
        kept.next().is_none() && greedy.next().is_none() && sampled.next().is_none(),
        "{what}: every answer once"
    );
    assert_eq!(
        read_bytes, expected_bytes,
        "{what}: the host copied the kind-0 rows and a record a picked row, no picked row's logits"
    );
    tokens
}

/// **The sampled words (ABI 45 group 42) answer the definition's pick of the row the rows words
/// answer**, on a twin stepped through them: decode rounds of three seats with the three kinds
/// mixed (several temperatures, nucleus masses, top-k bounds and seeds, half of the sets under a
/// soft-cap of 30 or 4, ABI 71), in other orders and of one seat alone, and a verify of three runs
/// (each kind, one capped) whose rows draw at the run's counter plus their index, then a commit and
/// the capped round after it. Each sampled record is
/// `SampledPickRepr::of_row` of the twin's row under the entry's parameters; the host copies a
/// 16-byte record a picked row and no picked logits.
///
/// **Mutation.** Draw at the run's counter for every row, ignore the top-k bound, ignore the cap, refuse
/// a capped record, draw from another row, copy a sampled row's logits to the host or answer the
/// records out of order: this fails.
fn run_sampled_words_answer_the_definitions_pick(path: &std::path::Path) {
    use tenta_device::plugin::repr::SamplingParamsRepr;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let seating = || Seating::Bound {
        seats: 3,
        pool_positions: 2048,
    };
    let mut direct = Stepping::open_seated(path, seating());
    let mut sampling = Stepping::open_seated(path, seating());
    // the server asks a device's capabilities before its words: the host then admits a capped record where the device
    // declared `sampled-soft-cap`, and refuses it where it did not
    let declared = sampling
        .adapter
        .capabilities(sampling.device)
        .expect("the capabilities");
    assert_ne!(
        declared.predicate_bits()
            & tenta_device::plugin::groups::CapabilityPredicate::SampledSoftCap.mask(),
        0,
        "the device declares sampled-soft-cap"
    );
    let prompts: Vec<Vec<u32>> = [23_usize, 9, 40]
        .iter()
        .enumerate()
        .map(|(seat, length)| {
            (0..*length)
                .map(|index| 1 + ((seat * 977 + index * 31) % 30_000) as u32)
                .collect()
        })
        .collect();
    let mut tokens = [0_u32; 3];
    let mut positions = [0_u64; 3];
    let mut intent = 9100_u64;
    for (seat, prompt) in prompts.iter().enumerate() {
        for stepping in [&mut direct, &mut sampling] {
            intent += 1;
            let (event, token, _) = stepping
                .seat_row(seat as u32, 0, prompt, intent)
                .expect("a prompt");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            tokens[seat] = token;
        }
        positions[seat] = prompt.len() as u64;
    }
    // two of the four sets carry a soft-cap (ABI 71, `sampled-soft-cap`): the row is capped on the device before its draw
    let params =
        |temperature: f32, top_p: f32, top_k: u32, soft_cap: f32, seed: u64, position: u64| {
            SamplingParamsRepr {
                temperature,
                top_p,
                top_k,
                soft_cap,
                seed,
                position,
            }
        };
    let none = SamplingParamsRepr::default();
    let sets = [
        params(1.0, 0.95, 20, 0.0, 7, 0),
        params(0.7, 0.8, 0, 30.0, 11, 0),
        params(2.0, 1.0, 5, 0.0, 13, 0),
        params(1.0, 1.0, 1, 4.0, 17, 0),
    ];
    // Rounds: `(order, kinds)`; a kind-2 step draws under `sets[round % 4]` at its position.
    let rounds: [(&[usize], [u8; 3]); 6] = [
        (&[0, 1, 2], [2, 2, 2]),
        (&[0, 1, 2], [2, 0, 1]),
        (&[2, 1, 0], [1, 2, 0]),
        (&[0, 1, 2], [0, 0, 0]),
        (&[1], [2, 0, 0]),
        (&[1, 2, 0], [2, 1, 2]),
    ];
    for (round, (order, kinds)) in rounds.iter().enumerate() {
        let steps: Vec<(u32, u32, u64)> = order
            .iter()
            .map(|&seat| (seat as u32, tokens[seat], positions[seat]))
            .collect();
        let per_step: Vec<(u8, SamplingParamsRepr)> = order
            .iter()
            .zip(kinds)
            .map(|(&seat, &kind)| {
                if kind == 2 {
                    let set = sets[(round + seat) % 4];
                    (
                        kind,
                        params(
                            set.temperature,
                            set.top_p,
                            set.top_k,
                            set.soft_cap,
                            set.seed,
                            positions[seat],
                        ),
                    )
                } else {
                    (kind, none)
                }
            })
            .collect();
        let kinds_bytes: Vec<u8> = per_step.iter().map(|(kind, _)| *kind).collect();
        let wanted: Vec<SamplingParamsRepr> = per_step.iter().map(|(_, own)| *own).collect();
        let rows = direct.rows_of(&steps).expect("step_rows");
        let _ = crate::platform::take_read_bytes();
        let answers = sampling
            .sampled_of(&steps, &kinds_bytes, &wanted)
            .expect("step_sampled");
        let picked = sampled_against_rows(
            &format!("round {round}"),
            &per_step,
            &rows,
            answers,
            crate::platform::take_read_bytes(),
        );
        for (&seat, token) in order.iter().zip(picked) {
            tokens[seat] = token;
            positions[seat] += 1;
        }
    }
    // A verify of three runs, one of each kind, then a commit on both twins.
    let runs: Vec<(u32, u64, Vec<u32>)> = [(0_usize, 3_usize), (1, 1), (2, 4)]
        .iter()
        .map(|&(seat, length)| {
            let mut run = vec![tokens[seat]];
            run.extend((1..length).map(|index| 100 + (seat * 53 + index * 17) as u32));
            (seat as u32, positions[seat], run)
        })
        .collect();
    let run_kinds = [2_u8, 1, 2];
    let run_params = [
        params(1.0, 0.95, 20, 30.0, 21, positions[0]),
        none,
        params(0.8, 0.9, 40, 0.0, 23, positions[2]),
    ];
    let rows = direct.verify(&runs).expect("verify_rows");
    let _ = crate::platform::take_read_bytes();
    let answers = sampling
        .verify_sampled_of(&runs, &run_kinds, &run_params)
        .expect("verify_sampled");
    let per_row: Vec<(u8, SamplingParamsRepr)> = runs
        .iter()
        .zip(run_kinds.iter().zip(&run_params))
        .flat_map(|(run, (kind, own))| {
            (0..run.2.len() as u64).map(move |row| (*kind, own.at_row(row)))
        })
        .collect();
    let picked = sampled_against_rows(
        "verify",
        &per_row,
        &rows,
        answers,
        crate::platform::take_read_bytes(),
    );
    let kept: Vec<(u32, u64)> = vec![(0, 2), (1, 1), (2, 3)];
    direct.commit(&kept).expect("a commit");
    sampling.commit(&kept).expect("a commit");
    let mut row = 0;
    for (run, &(seat, keep)) in runs.iter().zip(&kept) {
        tokens[seat as usize] = picked[row + keep as usize - 1];
        positions[seat as usize] += keep;
        row += run.2.len();
    }
    // The round after the commit, every seat sampled.
    let steps: Vec<(u32, u32, u64)> = (0..3)
        .map(|seat| (seat as u32, tokens[seat], positions[seat]))
        .collect();
    let per_step: Vec<(u8, SamplingParamsRepr)> = (0..3)
        .map(|seat| {
            (
                2,
                params(1.0, 0.95, 20, 30.0, 29 + seat as u64, positions[seat]),
            )
        })
        .collect();
    let wanted: Vec<SamplingParamsRepr> = per_step.iter().map(|(_, own)| *own).collect();
    let rows = direct.rows_of(&steps).expect("step_rows");
    let _ = crate::platform::take_read_bytes();
    let answers = sampling
        .sampled_of(&steps, &[2, 2, 2], &wanted)
        .expect("step_sampled");
    sampled_against_rows(
        "after the commit",
        &per_step,
        &rows,
        answers,
        crate::platform::take_read_bytes(),
    );
}

#[test]
#[ignore = "reads the 4.5 GB Bielik 7B file; run with --ignored"]
fn bielik_7b_sampled_words_answer_the_definitions_pick_of_the_rows() {
    run_sampled_words_answer_the_definitions_pick(&bielik_7b());
}

#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_sampled_words_answer_the_definitions_pick_of_the_rows() {
    run_sampled_words_answer_the_definitions_pick(&qwen35("Qwen3.5-0.8B-Q4_K_M.gguf"));
}

/// The same on Gemma 4 E2B, the model whose own cap (30) every served sampled request carries: its engine's picks
/// (`engine/gemma4.rs`) cap and draw on the device.
#[test]
#[ignore = "reads the 3.2 GB Gemma 4 E2B file; run with --ignored"]
fn gemma4_e2b_sampled_words_answer_the_definitions_pick_of_the_rows() {
    run_sampled_words_answer_the_definitions_pick(&PathBuf::from(tenta_test_models::path(
        "bench/gemma-4-E2B_q4_0-it.gguf",
    )));
}

/// **The workspace-wide reads answer on a seat nobody acquired, and acquire nothing.** The host
/// reads capacity, snapshot store, prefix budget, precision plan, last-step occupancy and the
/// placement ledger through seat 0 before it has taken any seat (ADR-0067): each answers, the
/// supply still has every seat free afterwards, and after seat 0 is acquired the same words give
/// the same figures (a hybrid's seat 0 is the resident set, so the ledger does not move either).
///
/// **Mutation.** Make a figure read mark its seat live (an implicit acquire), refuse an unacquired
/// seat, or let the figure depend on the seat having been acquired: this fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_workspace_reads_answer_on_an_unacquired_seat_zero_without_acquiring_it() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let mut stepping = Stepping::open_seated(
        &path,
        Seating::Bound {
            seats: 4,
            pool_positions: 1024,
        },
    );
    let seat = stepping.seat(0);
    let read = |stepping: &mut Stepping| {
        let adapter = &mut stepping.adapter;
        (
            adapter.get_seat_capacity(&seat).expect("capacity"),
            adapter.get_snapshot_store(&seat).expect("snapshot store"),
            {
                let mut roles = [tenta_device::plugin::repr::PrecisionRoleRepr::UNWRITTEN;
                    tenta_device::plugin::repr::PRECISION_PLAN_MAX_ROLES];
                let count = adapter
                    .get_precision_plan(&seat, &mut roles)
                    .expect("precision plan") as usize;
                roles[..count].to_vec()
            },
            adapter.last_step_occupancy(&seat).expect("occupancy"),
            adapter.get_placement_ledger(&seat).expect("ledger"),
        )
    };
    let before = read(&mut stepping);
    adapter_supply_is_untouched(&mut stepping, &seat);
    let taken = stepping.adapter.acquire_seat(&seat).expect("a seat");
    assert_eq!(
        (taken.seat, taken.exhausted),
        (0, 0),
        "the reads took no seat"
    );
    let after = read(&mut stepping);
    assert_eq!(before, after, "the same words on an acquired seat 0");
}

fn adapter_supply_is_untouched(stepping: &mut Stepping, workspace: &SeatContextRepr) {
    let supply = stepping
        .adapter
        .get_seat_supply(workspace)
        .expect("a supply");
    assert_eq!((supply.free_seats, supply.id_bound), (4, 4));
}

/// **A pool with no seat to give answers `seat-ids` and takes nothing, and a retire gives it back
/// (ABI 41 group 38, at the plugin word, no HTTP)**: on a hybrid (Qwen3.5 0.8B: a seat's state is
/// cut when it is taken, so a seat costs `seat_acquire_bytes`) and on a dense model (Bielik 7B: a
/// seat costs none), the ids come lowest first, the acquire that finds none answers `NO_SEAT` with
/// `EXHAUSTED_SEAT_IDS` (twice, the same), the supply says zero free of the same bound, the
/// placement ledger's cache has not moved by a byte, a retire gives the seat's bytes back and the
/// next acquire is that id. The placement plan does not charge the range's recurrent state at the
/// cut (`the_working_set_charges_every_seat_a_table_row_and_the_hybrid_one_resident_state`): this
/// is the proof that zero supply is answered at the word, not assumed from the plan.
///
/// A missing file is reported SKIPPED. **Mutation.** Let the exhausted acquire take a byte, answer
/// another code, leave the supply above zero, or keep a retired seat's state: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn zero_seat_supply_is_answered_exhausted_and_takes_nothing_on_hybrid_and_dense() {
    use tenta_device::plugin::repr::SeatAcquireRepr;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let models = PathBuf::from(tenta_test_models::path(""));
    let from = |name: &str| models.join(name);
    let mut ran = 0;
    for (name, hybrid) in [
        ("Qwen3.5-0.8B-Q4_K_M.gguf", true),
        ("bielik-7b-Q4_K_M.gguf", false),
    ] {
        let path = from(name);
        if !path.is_file() {
            eprintln!("SKIPPED: {name} is not at {}", path.display());
            continue;
        }
        executor::reset();
        let mut stepping = Stepping::open_seated(
            &path,
            Seating::Bound {
                seats: 3,
                pool_positions: 1024,
            },
        );
        let workspace = stepping.seat(0);
        let supply = |stepping: &mut Stepping| {
            let supply = stepping
                .adapter
                .get_seat_supply(&workspace)
                .expect("a supply");
            (
                supply.free_seats,
                supply.id_bound,
                supply.seat_acquire_bytes,
            )
        };
        let cache = |stepping: &mut Stepping| {
            let seat = stepping.seat(0);
            stepping
                .adapter
                .get_placement_ledger(&seat)
                .expect("a ledger")
                .cache
        };
        let (free, bound, cost) = supply(&mut stepping);
        assert_eq!((free, bound), (3, 3), "{name}");
        assert_eq!(
            cost > 0,
            hybrid,
            "{name}: a hybrid seat costs its state, a dense one nothing"
        );
        let resident = cache(&mut stepping);
        for expected in 0..3_u32 {
            let taken = stepping.adapter.acquire_seat(&workspace).expect("a seat");
            assert_eq!((taken.seat, taken.exhausted), (expected, 0), "{name}");
            assert_eq!(
                cache(&mut stepping),
                resident + u64::from(expected) * cost,
                "{name}: seat {expected}"
            );
        }
        let full = cache(&mut stepping);
        for attempt in 0..2 {
            let none = stepping
                .adapter
                .acquire_seat(&workspace)
                .expect("an answer");
            assert_eq!(
                (none.seat, none.exhausted),
                (
                    SeatAcquireRepr::NO_SEAT,
                    SeatAcquireRepr::EXHAUSTED_SEAT_IDS
                ),
                "{name}: attempt {attempt}"
            );
            // the exhausted acquire's own record, the contract's sentence whole
            let reason = crate::reason::of_the_open_device();
            assert_eq!(
                (
                    reason.code,
                    std::str::from_utf8(&reason.detail[..reason.detail_len as usize])
                        .expect("text")
                ),
                (
                    tenta_device::plugin::repr::RefusalReasonRepr::OTHER,
                    "seat-ids: every id of the range is acquired"
                ),
                "{name}: attempt {attempt}"
            );
            assert_eq!(
                cache(&mut stepping),
                full,
                "{name}: an exhausted acquire took bytes"
            );
            assert_eq!(supply(&mut stepping).0, 0, "{name}: no seat is free");
        }
        let one = stepping.seat(1);
        stepping.adapter.retire_seat(&one).expect("retired");
        assert_eq!(
            cache(&mut stepping),
            full - cost,
            "{name}: a retire gives its state back"
        );
        assert_eq!(supply(&mut stepping).0, 1, "{name}");
        let again = stepping.adapter.acquire_seat(&workspace).expect("a seat");
        assert_eq!((again.seat, again.exhausted), (1, 0), "{name}");
        assert_eq!(
            cache(&mut stepping),
            full,
            "{name}: the seat is taken again"
        );
        let none = stepping
            .adapter
            .acquire_seat(&workspace)
            .expect("an answer");
        assert_eq!(
            none.exhausted,
            SeatAcquireRepr::EXHAUSTED_SEAT_IDS,
            "{name}"
        );
        ran += 1;
    }
    executor::reset();
    eprintln!("zero seat supply checked on {ran} model(s)");
}

/// **The dense engine's caches under `OneBudget(P)`** (the memory plan's S1a): Bielik 7B over a pool
/// of 64 blocks. Put under a budget of 20 blocks' bytes, the caches are cut to what it holds; put
/// under one of 40 they stay cut and the blocks the pool may hand out rise to what 40 blocks' bytes
/// back. A prompt past those blocks is refused (a pool without a budget serves it); one inside them
/// grows the caches, charged, and answers a pool without a budget's row; what the device allocated
/// stays within the charge.
///
/// **Mutation.** Hand out a block past the limit, or let a growth past the budget through: the long
/// prompt is served or the device holds more than the charge, and this fails.
#[test]
#[ignore = "reads the 4.4 GB Bielik 7B Q4_K_M file; run with --ignored"]
fn bielik_7b_one_budget_holds_the_caches_under_p() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = bielik_7b();
    let seating = || Seating::Bound {
        seats: 2,
        pool_positions: 1024,
    };
    let mut budgeted = Stepping::open_seated(&path, seating());
    let mut plain = Stepping::open_seated(&path, seating());
    let model = budgeted.seat(0).model.0.raw;
    let hold = |bytes: u64| {
        executor::backend()
            .with_engine(model, |engine, device, _| {
                engine.hold_under_budget(device, bytes)
            })
            .expect("an engine")
            .expect("an empty engine goes under a budget")
    };
    hold(u64::MAX / 2);
    let now = budget_within(model, "a probe");
    assert_eq!((now.committed, now.limit), (64, 64));
    let block_bytes = now.block_bytes;
    hold(20 * block_bytes);
    let cut = budget_within(model, "twenty blocks");
    // a budget of exactly twenty blocks' charge seats twenty (its buffers are whole pages)
    assert!(cut.committed <= cut.limit && cut.limit == 20, "{cut:?}");
    hold(40 * block_bytes);
    let now = budget_within(model, "forty blocks");
    let limit = now.limit;
    assert_eq!(now.committed, cut.committed, "a larger budget cuts nothing");
    assert!(limit == 40 && limit > cut.limit + 8, "{now:?}");
    let prompt = |length: usize| -> Vec<u32> {
        (0..length)
            .map(|index| 1 + ((index * 43) % 30_000) as u32)
            .collect()
    };
    let mut intent = 9950_u64;
    intent += 1;
    let long = prompt((limit + 1) * 16);
    assert!(
        budgeted.seat_row(0, 0, &long, intent).is_err(),
        "a prompt past the budget's blocks"
    );
    intent += 1;
    let (event, _, _) = plain
        .seat_row(1, 0, &long, intent)
        .expect("a pool without a budget serves it");
    plain.adapter.wait_event(event, u64::MAX).expect("waited");
    plain
        .adapter
        .release_seat(&plain.seat(1))
        .expect("released");
    let inside = prompt((limit - 1) * 16);
    let mut rows = Vec::new();
    for stepping in [&mut budgeted, &mut plain] {
        intent += 1;
        let (event, token, row) = stepping.seat_row(0, 0, &inside, intent).expect("a prompt");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        rows.push((token, row));
    }
    assert!(
        rows[0] == rows[1],
        "a row under the budget is the plain pool's"
    );
    let grown = budget_within(model, "a prompt inside the budget");
    assert!(
        grown.committed > cut.committed && grown.committed <= limit,
        "the caches grew, within the limit: {grown:?}"
    );
}

/// **What a seat and a cut cost under `OneBudget(P)` on the 27B** (the memory plan's S1a card figure,
/// 3.4: acquire latency and relocation stall, p50 and p99, before anything depends on them). Eight
/// seats of the Qwen 3.8 27B under a roomy budget: an acquire that makes a seat's recurrent buffers
/// (allocated and zeroed), an acquire that takes a retired seat's spare (zeroed), and a cut of the
/// caches down past their live blocks with their bytes copied. Printed, not asserted (a
/// measurement); every acquire is served.
#[test]
#[ignore = "reads the 16.8 GB Qwen 3.8 27B Q4_K_M file; run with --ignored --nocapture"]
fn qwen38_27b_one_budget_acquire_and_recut_latency() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = PathBuf::from(tenta_test_models::path("")).join("bench/qwen38-27b-Q4_K_M.gguf");
    assert!(path.is_file(), "the test needs {}", path.display());
    let mut stepping = Stepping::open_seated(
        &path,
        Seating::Bound {
            seats: 8,
            pool_positions: 16_384,
        },
    );
    let model = stepping.seat(0).model.0.raw;
    executor::backend()
        .with_engine(model, |engine, device, _| {
            engine.hold_under_budget(device, 24 << 30)
        })
        .expect("an engine")
        .expect("an empty engine goes under a budget");
    let workspace = stepping.seat(0);
    let quantiles = |label: &str, mut samples: Vec<f64>| {
        samples.sort_by(f64::total_cmp);
        let at = |q: f64| samples[((samples.len() - 1) as f64 * q).round() as usize];
        eprintln!(
            "one_budget {label}: n={} p50={:.3} ms p99={:.3} ms max={:.3} ms",
            samples.len(),
            at(0.5) * 1e3,
            at(0.99) * 1e3,
            samples.last().copied().unwrap_or(0.0) * 1e3
        );
    };
    // the resident seat first, so every later acquire makes or takes a state of its own
    let first = stepping.adapter.acquire_seat(&workspace).expect("a seat");
    assert_eq!(first.exhausted, 0);
    let mut fresh = Vec::new();
    let mut spare = Vec::new();
    for round in 0..16 {
        let started = std::time::Instant::now();
        let taken = stepping.adapter.acquire_seat(&workspace).expect("a seat");
        let seconds = started.elapsed().as_secs_f64();
        assert_eq!(taken.exhausted, 0, "round {round}");
        // the first round makes the buffers; every later one takes the spare the retire left
        if round == 0 {
            fresh.push(seconds);
        } else {
            spare.push(seconds);
        }
        let seat = SeatContextRepr {
            slot: taken.seat,
            ..workspace
        };
        stepping.adapter.retire_seat(&seat).expect("retired");
    }
    // fresh states: every spare given back first, then several seats held at once
    executor::backend()
        .with_engine(model, |engine, _, _| engine.release_budget_spares())
        .expect("an engine")
        .expect("spares given back");
    for _ in 0..4 {
        let mut held = Vec::new();
        for _ in 0..6 {
            let started = std::time::Instant::now();
            let taken = stepping.adapter.acquire_seat(&workspace).expect("a seat");
            let seconds = started.elapsed().as_secs_f64();
            assert_eq!(taken.exhausted, 0);
            held.push(taken.seat);
            fresh.push(seconds);
        }
        for slot in held {
            let seat = SeatContextRepr { slot, ..workspace };
            stepping.adapter.retire_seat(&seat).expect("retired");
        }
        executor::backend()
            .with_engine(model, |engine, _, _| engine.release_budget_spares())
            .expect("an engine")
            .expect("spares given back");
    }
    quantiles("acquire with a fresh state", fresh);
    quantiles("acquire from a spare", spare);
    // cuts of the caches: grown by a prompt, then cut past their live blocks
    let mut cuts = Vec::new();
    for round in 0..8_u64 {
        let tokens: Vec<u32> = (0..1008)
            .map(|index| 1 + (index * 7 + round as u32) % 30_000)
            .collect();
        let (event, _, _) = stepping
            .seat_row(0, 0, &tokens, 9990 + round)
            .unwrap_or_else(|why| panic!("round {round}: {why:?}"));
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        stepping
            .adapter
            .release_seat(&stepping.seat(0))
            .expect("released");
        let seconds = executor::backend()
            .with_engine(model, |engine, device, _| engine.cut_budget_caches(device))
            .expect("an engine")
            .expect("a cut");
        cuts.push(seconds);
    }
    quantiles("cut of the caches past their live blocks", cuts);
    // the engine and its account of the device's one budget go with the test, so no later test of the process sees a
    // 24 GiB `P` on the device's ledger
    drop(stepping);
    executor::reset();
}

/// **Under `OneBudget(P)` a snapshot page is a record of the one budget** (the memory plan's S5: on
/// unified memory the records are the only snapshot store). The 0.8B under a budget: a published
/// prefix charges its page as a record, the store answers its pages are on the device, a seat that
/// attaches the prefix answers the row of a seat that ran the prompt cold, and the drop gives the
/// charge back; under a budget with no room for a page the publication is a miss, and nothing is
/// shared.
///
/// **Mutation.** Leave the page uncharged, keep its charge past the drop, or answer the host's
/// residence under a budget: a figure moves and this fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_one_budget_snapshot_pages_are_records() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let seating = || Seating::Bound {
        seats: 2,
        pool_positions: 2048,
    };
    let mut budgeted = Stepping::open_seated(&path, seating());
    let mut plain = Stepping::open_seated(&path, seating());
    let mut tight = Stepping::open_seated(&path, seating());
    let model = budgeted.seat(0).model.0.raw;
    let tight_model = tight.seat(0).model.0.raw;
    let hold = |model: u64, bytes: u64| {
        executor::backend()
            .with_engine(model, |engine, device, _| {
                engine.hold_under_budget(device, bytes)
            })
            .expect("an engine")
            .expect("an empty engine goes under a budget")
    };
    hold(model, 2 << 30);
    // the operator's snapshot budget switches the store on (zero would switch it off); under the
    // pool's budget it does not bound the pages
    for stepping in [&mut budgeted, &mut tight] {
        stepping
            .adapter
            .set_snapshot_budget(&stepping.seat(0), 1)
            .expect("a snapshot budget");
    }
    let prompt: Vec<u32> = (0..256).map(|index| 1 + (index * 19) % 30_000).collect();
    let owner = (31, 7);
    let scope = PrefixShareRepr::SCOPE_CONTEXT;
    let mut intent = 9850_u64;
    let row = |stepping: &mut Stepping, slot: u32, first: u64, tokens: &[u32], intent: u64| {
        let (event, token, row) = stepping
            .seat_row(slot, first, tokens, intent)
            .expect("a pass");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        (token, row)
    };
    intent += 1;
    let (token, _) = row(&mut budgeted, 0, 0, &prompt, intent);
    let before = budget_within(model, "a prompt").records;
    let share = budgeted.share(0, 7, 256, scope, owner);
    assert_eq!(
        budgeted.adapter.publish_prefix(&share).expect("published"),
        1
    );
    let page_bytes = budgeted
        .adapter
        .get_snapshot_store(&budgeted.seat(0))
        .expect("the store");
    assert_eq!(
        page_bytes.residence,
        tenta_device::plugin::repr::SnapshotStoreRepr::RESIDENCE_DEVICE,
        "under a budget the pages are on the device"
    );
    let now = budget_within(model, "a publication");
    assert_eq!(
        now.records - before,
        page_bytes.page_bytes.next_multiple_of(16_384),
        "the page is charged as a record"
    );
    // a seat attaching the prefix answers the cold seat's next row
    let attach = budgeted.share(1, 7, 256, scope, owner);
    assert_eq!(
        budgeted.adapter.attach_prefix(&attach).expect("attached"),
        256
    );
    intent += 1;
    let attached = row(&mut budgeted, 1, 256, &[token], intent);
    intent += 1;
    let (cold_token, _) = row(&mut plain, 0, 0, &prompt, intent);
    assert_eq!(cold_token, token);
    intent += 1;
    let cold = row(&mut plain, 0, 256, &[token], intent);
    assert!(
        attached == cold,
        "the attached seat answers the cold seat's row"
    );
    // the drop gives the charge back
    // (the attached seat holds a state of its own beside the page)
    let with_page = budget_within(model, "an attach").records;
    let drop = budgeted.share(0, 7, 0, scope, owner);
    assert_eq!(budgeted.adapter.drop_prefix(&drop).expect("dropped"), 1);
    assert_eq!(
        budget_within(model, "a drop").records,
        with_page - page_bytes.page_bytes.next_multiple_of(16_384),
        "the drop gives the page's charge back"
    );
    // a budget with no room for a page: the publication is a miss (the budgeted model leaves its budget first: the device
    // holds one `P`)
    executor::backend()
        .with_engine(model, |engine, _, _| engine.leave_budget())
        .expect("an engine");
    hold(tight_model, u64::MAX / 2);
    let block_bytes = budget_within(tight_model, "a probe").block_bytes;
    // the cut caches and the resident state's record (the memory contract's C2.2), nothing more
    let resident = budget_within(tight_model, "a probe").records;
    hold(tight_model, 64 * block_bytes + resident);
    assert_eq!(budget_within(tight_model, "held").records, resident);
    intent += 1;
    row(&mut tight, 0, 0, &prompt, intent);
    let share = tight.share(0, 8, 256, scope, owner);
    assert_eq!(
        tight.adapter.publish_prefix(&share).expect("an answer"),
        0,
        "no room for a page: a miss"
    );
    assert_eq!(budget_within(tight_model, "a miss").records, resident);
    // and nothing was shared: the handle is unknown to an attach
    let attach = tight.share(1, 8, 256, scope, owner);
    assert_eq!(
        tight.adapter.attach_prefix(&attach).expect("an answer"),
        0,
        "a missed publication shares nothing"
    );
}

/// **A `POOL_ONE_BUDGET` workspace is cut under its `P` through the words** (ABI 50): the policy's
/// 1,024 ids over one budget of `P` give an engine whose pool's budget is `P` from the cut (no test
/// hook puts it there), whose caches and records stay within it, and whose seats answer the rows of
/// a pool without a budget, bit for bit, one seat alone and two in a batch.
///
/// **Mutation.** Cut a one-budget workspace with no budget, or with a pool the free figure fits:
/// there are no budget figures, or the 1,024 ids' pool is not the address range, and this fails.
fn run_one_budget_workspace(path: &std::path::Path, p: u64) {
    use tenta_device::plugin::repr::precision_role as role;
    const IDS: u32 = 1024;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let pass = PrecisionRoleRepr::request(
        role::PROMPT_PASS,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [512, 0, 0, 0],
    );
    let accounting = PrecisionRoleRepr::request(
        role::POOL_ACCOUNTING,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [1, 0, 0, 0],
    );
    // the one-budget load names the accounting; a plan without it is refused there first, and a
    // plan naming it is refused on the plain pool's load
    let mut budgeted = Stepping::open_planned(
        path,
        Placing::Whole,
        Seating::OneBudget {
            seats: IDS,
            bytes: p,
        },
        &[pass, accounting],
        &[pass],
    );
    let mut plain = Stepping::open_planned(
        path,
        Placing::Whole,
        Seating::Bound {
            seats: 2,
            pool_positions: 1024,
        },
        &[],
        &[pass, accounting],
    );
    assert_eq!(budgeted.plan_answers[1].parameters, [1, 0, 0, 0]);
    assert!(budgeted.plan_answers[1].honoured(), "the accounting echoed");
    let effective = |stepping: &mut Stepping| {
        let mut out = vec![PrecisionRoleRepr::UNWRITTEN; 32];
        let written = stepping
            .adapter
            .get_precision_plan(&stepping.seat(0), &mut out)
            .expect("an effective plan");
        out.truncate(usize::try_from(written).expect("small"));
        out.into_iter()
            .find(|entry| entry.role == role::POOL_ACCOUNTING)
    };
    let echoed = effective(&mut budgeted).expect("the one-budget load echoes its accounting");
    assert_eq!(
        (echoed.requirement, echoed.encoding, echoed.parameters),
        (
            PrecisionRoleRepr::REQUIRED,
            PrecisionRoleRepr::NATIVE,
            [1, 0, 0, 0]
        )
    );
    assert!(
        effective(&mut plain).is_none(),
        "the plain load has no accounting entry"
    );
    // **The plan prices the working set** (`plan_working_set_bytes`, no workspace): without the
    // role it is ABI 14's answer byte for byte; with it the one budget's, no slope in the seats but
    // the tables an id holds, and below the plain answer by exactly the records it leaves to `P`.
    let shape = budgeted.shape;
    let device = budgeted.device;
    let page = crate::platform::page_bytes().expect("a page");
    let word = |stepping: &mut Stepping, seats: u64, plan: &[PrecisionRoleRepr]| {
        stepping
            .adapter
            .plan_working_set(device, &shape, None, None, seats, 1024, plan)
            .expect("a planned working set")
    };
    for seats in [1, 2, 1024] {
        let plain_word = budgeted
            .adapter
            .working_set(device, &shape, seats, 1024, 512)
            .expect("ABI 14's working set");
        assert_eq!(
            word(&mut budgeted, seats, &[pass]),
            plain_word,
            "{seats} seats"
        );
        let pooled = word(&mut budgeted, seats, &[pass, accounting]);
        let mode = |mode| {
            crate::placement::working_set(mode, &shape, seats, 1024, 512, page)
                .expect("a working set")
                .budgeted
        };
        assert_eq!(
            plain_word.budgeted - pooled.budgeted,
            mode(crate::placement::PoolMode::Seats) - mode(crate::placement::PoolMode::OneBudget),
            "{seats} seats: the records left to the budget"
        );
    }
    let (many, one) = (
        word(&mut budgeted, 1024, &[pass, accounting]).budgeted,
        word(&mut budgeted, 1, &[pass, accounting]).budgeted,
    );
    let named =
        |seats| crate::placement::id_bound_table_bytes(seats, 1024, page).expect("the id tables");
    assert_eq!(many - one, named(1024) - named(1), "only the id tables");
    let model = budgeted.seat(0).model.0.raw;
    let now = budget_within(model, "the cut");
    assert_eq!(now.p, p, "the policy's budget, from the cut");
    let (capacity, report) = budgeted
        .adapter
        .get_seat_capacity(&budgeted.seat(0))
        .expect("capacity");
    assert_eq!(
        (report.asked_kind, report.asked_value),
        (WorkspacePolicyRepr::POOL_ONE_BUDGET, p),
        "the report names what the policy asked"
    );
    assert_eq!(report.blocks, capacity.pool_blocks);
    assert_eq!(
        capacity.pool_blocks,
        (u64::from(IDS) * 1024 / crate::placement::METAL_BLOCK_POSITIONS)
            .min(tenta_cache::capacity::BlockTable::MOST_ADDRESSABLE_BLOCKS as u64),
        "the pool is the ids' address range"
    );
    let prompt = |seed: usize| -> Vec<u32> {
        (0..300)
            .map(|index| 1 + ((index * 41 + seed) % 30_000) as u32)
            .collect()
    };
    let mut intent = 12_100_u64;
    // a seat's prompt and its three steps take four intents
    let mut last = Vec::new();
    for slot in 0..2_u32 {
        let taken = budgeted
            .adapter
            .acquire_seat(&budgeted.seat(0))
            .expect("a seat");
        assert_eq!((taken.seat, taken.exhausted), (slot, 0));
        intent += 4;
        let (rows, tokens) = budgeted.seat_rows(slot, &prompt(slot as usize), 3, intent);
        intent += 4;
        let (expected_rows, expected_tokens) =
            plain.seat_rows(slot, &prompt(slot as usize), 3, intent);
        assert_eq!(tokens, expected_tokens, "seat {slot}'s tokens");
        assert!(
            rows == expected_rows,
            "seat {slot}'s rows are a plain pool's"
        );
        budget_within(model, "a seat's prompt and steps");
        last.push(*tokens.last().expect("a token"));
    }
    // both seats in one batched step, each at its next position
    let steps = [(0, last[0], 303), (1, last[1], 303)];
    let batched = budgeted.batched(&steps).expect("a batch under one budget");
    let expected = plain.batched(&steps).expect("a plain batch");
    assert!(
        batched == expected,
        "a batch under one budget is a plain pool's"
    );
    budget_within(model, "a batch");
}

#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_a_one_budget_workspace_is_cut_under_its_budget() {
    run_one_budget_workspace(&qwen35("Qwen3.5-0.8B-Q4_K_M.gguf"), 2 << 30);
}

#[test]
#[ignore = "reads the 4.4 GB Bielik 7B Q4_K_M file; run with --ignored"]
fn bielik_7b_a_one_budget_workspace_is_cut_under_its_budget() {
    run_one_budget_workspace(&bielik_7b(), 2 << 30);
}

/// **The working set's parts are what the device holds** (ABI 51, the memory contract's C6): a model under `POOL_ONE_BUDGET`
/// at the server's pass, sealed, before any request, against `MTLDevice.currentAllocatedSize` and the backend's own ledger:
/// - the pass scratch the engine cut at the cut is what `plan_working_set_bytes` prices as `pass_scratch_bytes`, to the
///   byte (every role at its widest, in whole pages), and the parts add up to the whole charge (nothing `unattributed`);
/// - what the device allocated over a load, after a first load of the model has made what the process makes once (the Metal
///   library and pipelines and what Metal keeps for a device's queues, the driver's part, C1.6, which the host's device
///   probe reads), is the weights, the pool's mapped records, the parts and the test's own two ABI buffers, within four
///   pages;
/// - `budgeted` is what Metal allocates, past the buffers' `bytes`, so the host charges it and adds no granule an
///   allocation (`tenta_serving::placement::charged_working_set`);
/// - after a prompt of a whole pass and a batched step of every seat, the kept scratch is still its price: no pass grew a
///   role past it.
///
/// **Mutation.** Leave the pass scratch to the first pass, price the resident recurrent set in the working set as well as
/// in `P`, price a row role at less than the widest pass, answer `budgeted` as the bytes, or answer the parts zero: a figure
/// moves and this fails.
fn run_the_working_set_parts_are_what_the_device_holds(path: &std::path::Path) {
    run_the_working_set_parts(path, false);
}

/// [`run_the_working_set_parts_are_what_the_device_holds`], and with `drafter` a synthetic DFlash drafter of the
/// target's width attached once the load is measured (the serving composition: without one the test never saw the
/// drafter's part priced 0.33 GB past what it makes). Then also:
/// - the attach allocates the image, the slide stage, one ring (a record of `P`) and the passes' own buffers and the
///   capture at their widest (`dflash_working_bytes`), within four pages: the drafter's price is made at the attach;
/// - the pass scratch is still its price after a prompt pass and a batched step that captured for the drafter;
/// - the follow of the prompt pass with the rows it captured, the stash, and a draft pass of every seat are each what
///   the drafter's lists say and no more than its price (`dflash_working_bytes`, `dflash_fixed_past_image_bytes`);
/// - the detach gives the kept scratch back to the target's own price.
fn run_the_working_set_parts(path: &std::path::Path, drafter: bool) {
    use tenta_device::plugin::repr::precision_role as role;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let seats = 4_u32;
    let accounting = PrecisionRoleRepr::request(
        role::POOL_ACCOUNTING,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [1, 0, 0, 0],
    );
    let open = || {
        Stepping::open_planned(
            path,
            Placing::Whole,
            Seating::OneBudget {
                seats,
                bytes: 2 << 30,
            },
            &[accounting],
            &[],
        )
    };
    // **What the process makes once** (the driver's part, C1.6, which the host's device probe reads at the process's first
    // allocation): the Metal library and pipelines, and what Metal keeps for a device's queues once one has run. A first
    // load makes them and is given back; the second is measured.
    drop(open());
    executor::reset();
    let metal = crate::device::MetalDevice::open_default().expect("the device");
    let before = metal.device_allocated_bytes() as u64;
    let (classes_before, pooled_before) = (metal.class_backed(), metal.ledger().pooled_bytes);
    let mut stepping = Stepping::open_planned(
        path,
        Placing::Whole,
        Seating::OneBudget {
            seats,
            bytes: 2 << 30,
        },
        &[accounting],
        &[],
    );
    let held = metal.device_allocated_bytes() as u64 - before;
    // **the device's one ledger holds each part in its class** (ADR-0069 step 2a): what the load moved of each class
    // account, and the buffers the pool's own account holds
    let classes = metal.class_backed();
    let class_moved = (
        classes.0 - classes_before.0,
        classes.1 - classes_before.1,
        classes.2 - classes_before.2,
        classes.3 - classes_before.3,
    );
    let pooled = (metal.ledger().pooled_bytes - pooled_before) as u64;
    let page = crate::platform::page_bytes().expect("a page");
    let (shape, device) = (stepping.shape, stepping.device);
    let window = Seating::OneBudget { seats, bytes: 0 }.window();
    let working = stepping
        .adapter
        .plan_working_set(
            device,
            &shape,
            None,
            None,
            u64::from(seats),
            window,
            &[accounting],
        )
        .expect("the planned working set");
    let ledger = executor::backend()
        .get_placement_ledger(&stepping.seat(0))
        .expect("the ledger");
    let model = stepping.seat(0).model.0.raw;
    let kept = executor::backend()
        .with_engine(model, |engine, _, _| engine.pass_scratch_bytes())
        .expect("an engine")
        .expect("a text engine") as u64;
    // the test's own ABI buffers: a step payload and a row a seat for the answers
    let abi: u64 = [
        (STEP_PAYLOAD_SEAT_HEADER_BYTES + 4 * 1024) as u64,
        stepping.row_bytes as u64 * u64::from(seats.min(64)),
    ]
    .iter()
    .map(|bytes| bytes.next_multiple_of(page))
    .sum();
    let parts = working.attributed_bytes();
    let gap = i128::from(held)
        - i128::from(ledger.weights)
        - i128::from(ledger.cache)
        - i128::from(parts)
        - i128::from(abi);
    eprintln!(
        "{} memory_parts held={held} weights={} pool={} pass_scratch={} code={} graphs={} exchange={} budgeted={} kept_scratch={kept} \
         ledger_working={} abi={abi} gap={gap}",
        path.display(),
        ledger.weights,
        ledger.cache,
        working.pass_scratch_bytes,
        working.code_bytes,
        working.graph_bytes,
        working.exchange_bytes,
        working.budgeted,
        ledger.working,
    );
    eprintln!(
        "{} ledger_classes weights={} fixed={} graph={} ordinary={} pooled={pooled}",
        path.display(),
        class_moved.0,
        class_moved.1,
        class_moved.2,
        class_moved.3,
    );
    assert_eq!(
        class_moved,
        (ledger.weights, parts, 0, abi),
        "the weights arena is the Weights account's, the working set's fixed parts the Fixed account's, the test's ABI \
         buffers the Ordinary account's, and no graph is loaded"
    );
    assert_eq!(
        pooled, ledger.cache,
        "the buffers the pool's account holds are the pool's mapped bytes"
    );
    assert_eq!(
        kept, working.pass_scratch_bytes,
        "the pass scratch the cut cut is the priced one"
    );
    assert_eq!(
        parts, working.budgeted,
        "under one budget the parts are the whole charge"
    );
    assert!(
        working.bytes < working.budgeted,
        "the charge is what Metal allocates, past the buffers' bytes"
    );
    assert_eq!((working.graph_bytes, working.exchange_bytes), (0, 0));
    assert!(
        working.code_bytes > 0 && working.pass_scratch_bytes > 0,
        "both parts answered"
    );
    let slack = i128::from(page) * 4;
    assert!(
        gap.abs() <= slack,
        "the device holds {gap} B past the weights, the pool's records, the parts and the test's buffers"
    );
    let pass = PROMPT_PASS.load(std::sync::atomic::Ordering::Relaxed) as usize;
    // **with a drafter**: what its attach allocates past the load
    let buffer_page = |bytes: usize| bytes.max(4).next_multiple_of(16 << 10) as u64;
    let drafted = drafter.then(|| {
        use crate::dspine::{DFLASH_KEPT, DFLASH_RING};
        let (mut drafter_shape, image) = synthetic_dflash_of(
            shape.vocabulary as usize,
            SyntheticHead::Finite,
            shape.hidden as usize,
        );
        // the synthetic drafter's mask token is the Qwen vocabularies'; a smaller head takes its last row
        drafter_shape.mask_token = drafter_shape.mask_token.min(shape.vocabulary as u32 - 1);
        let before_attach = metal.device_allocated_bytes() as u64;
        executor::backend()
            .with_engine(model, |engine, device, _| {
                engine.attach_dflash_ring(
                    device,
                    &image,
                    &drafter_shape,
                    DFLASH_RING,
                    DFLASH_KEPT,
                )
            })
            .expect("an engine")
            .expect("the drafter attaches to an empty engine");
        let attached = metal.device_allocated_bytes() as u64 - before_attach;
        let row = drafter_shape.kv_width() * 2;
        let stage = buffer_page(DFLASH_KEPT * row);
        let ring = 2 * drafter_shape.layers as u64 * buffer_page(DFLASH_RING * row);
        // over a hybrid target the planned follows' stash is made at the attach too
        let stash = if shape.recurrence_present != 0 {
            buffer_page(crate::dspine::dflash_stash_bytes(
                drafter_shape.target_layers.len(),
                drafter_shape.model_dim,
            ) as usize)
        } else {
            0
        };
        // the second capture a dense target's follows behind its passes hold, made at the attach (the review of
        // 322714ac3, its first Medium)
        let spare = if shape.recurrence_present == 0 {
            buffer_page(crate::dspine::dflash_capture_bytes(&drafter_shape, pass))
        } else {
            0
        };
        // the capture a prompt pass cut by its layers writes (ABI 80), priced with the drafter
        let cut = crate::dspine::dflash_cut_capture_bytes(&drafter_shape, pass, 0);
        // the passes' own buffers and the capture at the widest pass, made at the attach as the charge prices them
        let working = crate::dspine::dflash_working_bytes(&drafter_shape, seats as usize, pass);
        let attach_gap = i128::from(attached)
            - i128::from(buffer_page(image.len()) + stage + ring + stash + spare + cut + working);
        eprintln!(
            "{} drafter_attach allocated={attached} image={} stage={stage} ring_record={ring} working={working} \
             gap={attach_gap}",
            path.display(),
            buffer_page(image.len()),
        );
        assert!(
            attach_gap.abs() <= slack,
            "the attach holds {attach_gap} B past the image, the stage, one ring and the passes' buffers"
        );
        (drafter_shape, stage)
    });
    // a prompt of a whole pass on the first seat, then a batched step of every seat
    let prompt: Vec<u32> = (0..pass)
        .map(|index| 1 + (index as u32 * 29) % 30_000)
        .collect();
    let mut intent = 9_500_u64;
    let mut tokens = Vec::new();
    for slot in 0..seats {
        let taken = stepping
            .adapter
            .acquire_seat(&stepping.seat(0))
            .expect("a seat");
        assert_eq!((taken.seat, taken.exhausted), (slot, 0));
    }
    for slot in 0..seats {
        intent += 1;
        let (event, token, _) = stepping
            .seat_row(
                slot,
                0,
                if slot == 0 { &prompt } else { &prompt[..16] },
                intent,
            )
            .expect("a prompt");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        tokens.push(token);
        // **with a drafter**: the follow of the whole prompt pass is its list, beside the rows the pass captured
        if let (0, Some((drafter_shape, _))) = (slot, drafted.as_ref()) {
            let (follow, ..) = executor::backend()
                .with_engine(model, |engine, _, _| engine.dflash_made())
                .expect("an engine")
                .expect("a drafter");
            let listed: Vec<u64> =
                std::iter::once(crate::dspine::dflash_capture_bytes(drafter_shape, pass))
                    .chain(crate::dspine::dflash_follow_buffer_bytes(
                        drafter_shape,
                        pass,
                    ))
                    .map(buffer_page)
                    .collect();
            assert_eq!(
                follow, listed,
                "the follow of a whole pass reads the captured rows and makes its list"
            );
            assert!(
                follow.iter().sum::<u64>()
                    <= crate::dspine::dflash_working_bytes(drafter_shape, seats as usize, pass),
                "the widest follow held more than the price"
            );
        }
    }
    let steps: Vec<(u32, u32, u64)> = tokens
        .iter()
        .enumerate()
        .map(|(slot, token)| {
            let held = if slot == 0 { pass } else { 16 };
            (slot as u32, *token, held as u64)
        })
        .collect();
    stepping.batched(&steps).expect("a batched step");
    let kept_after = executor::backend()
        .with_engine(model, |engine, _, _| engine.pass_scratch_bytes())
        .expect("an engine")
        .expect("a text engine") as u64;
    // a DFlash drafter keeps the capture role at the widest pass's rows from its attach, its charge where the target's
    // price holds the role's placeholder page
    let capture_kept = drafted.as_ref().map_or(0, |(drafter_shape, _)| {
        let rows = crate::placement::pass_rows(pass as u64) as usize;
        buffer_page(crate::dspine::dflash_capture_bytes(drafter_shape, rows)) - buffer_page(4)
    });
    assert_eq!(
        kept_after,
        working.pass_scratch_bytes + capture_kept,
        "no pass grew the scratch past its price"
    );
    // **with a drafter**: its passes are its lists and no more than its price
    if let Some((drafter_shape, stage)) = drafted {
        use crate::dspine::{
            dflash_draft_buffer_bytes, dflash_fixed_past_image_bytes, dflash_stash_bytes,
            dflash_working_bytes,
        };
        let want = drafter_shape.block_size - 1;
        let requests: Vec<(usize, u32)> = tokens.iter().copied().enumerate().collect();
        let proposals = executor::backend()
            .with_engine(model, |engine, device, arena| {
                engine.dflash_batch(device, arena, &requests, want)
            })
            .expect("an engine")
            .expect("a draft of every seat");
        assert_eq!(proposals.len(), seats as usize);
        let (follow, draft, stash, stage_held) = executor::backend()
            .with_engine(model, |engine, _, _| engine.dflash_made())
            .expect("an engine")
            .expect("a drafter");
        let stashes = shape.recurrence_present != 0;
        let working_price = dflash_working_bytes(&drafter_shape, seats as usize, pass);
        let (follow_peak, draft_peak) = (follow.iter().sum::<u64>(), draft.iter().sum::<u64>());
        eprintln!(
            "{} drafter_passes follow={follow_peak} draft={draft_peak} stash={stash} stage={stage_held} \
             working_price={working_price} fixed_past_image={}",
            path.display(),
            dflash_fixed_past_image_bytes(&drafter_shape, seats as usize, pass, stashes, !stashes),
        );
        assert_eq!(stage_held, stage);
        // the hybrid engine plans a short pass's follow in the stash; the dense engine follows at once and cuts none
        assert_eq!(
            stash,
            if stashes {
                dflash_stash_bytes(drafter_shape.target_layers.len(), drafter_shape.model_dim)
            } else {
                0
            },
            "the batched step's short pass cut the stash on the hybrid engine alone"
        );
        assert_eq!(
            draft,
            dflash_draft_buffer_bytes(
                &drafter_shape,
                shape.vocabulary as usize,
                seats as usize,
                want
            )
            .into_iter()
            .map(buffer_page)
            .collect::<Vec<_>>(),
            "the draft pass of every seat makes its list"
        );
        assert!(
            draft_peak.max(follow_peak) <= working_price,
            "a drafter pass held more than the price"
        );
        assert_eq!(
            dflash_fixed_past_image_bytes(&drafter_shape, seats as usize, pass, stashes, !stashes),
            stage
                + stash
                + working_price
                + if stashes {
                    0
                } else {
                    crate::dspine::dflash_behind_capture_bytes(&drafter_shape, pass)
                }
        );
        // **the detach gives back what the drafter grew** (the review of 2026-12-04: a drafter given back at a start that
        // could not hold it left its capture and its verifies' partials on the device, charged to nothing): the kept
        // scratch is the target's own price again
        executor::backend()
            .with_engine(model, |engine, device, _| engine.detach_drafter(device))
            .expect("an engine")
            .expect("detached");
        let kept_detached = executor::backend()
            .with_engine(model, |engine, _, _| engine.pass_scratch_bytes())
            .expect("an engine")
            .expect("a text engine") as u64;
        assert_eq!(
            kept_detached, working.pass_scratch_bytes,
            "the detach gave the drafter's growth back"
        );
    }
}

#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_the_working_set_parts_are_what_the_device_holds_beside_a_drafter() {
    run_the_working_set_parts(&qwen35("Qwen3.5-0.8B-Q4_K_M.gguf"), true);
}

#[test]
#[ignore = "reads the 4.4 GB Bielik 7B Q4_K_M file; run with --ignored"]
fn bielik_7b_the_working_set_parts_are_what_the_device_holds_beside_a_drafter() {
    run_the_working_set_parts(&bielik_7b(), true);
}

#[test]
#[ignore = "reads the 16.8 GB Qwen 3.8 27B Q4_K_M file; run with --ignored"]
fn qwen38_27b_the_working_set_parts_are_what_the_device_holds_beside_a_drafter() {
    let models = PathBuf::from(tenta_test_models::path(""));
    run_the_working_set_parts(&models.join("bench/qwen38-27b-Q4_K_M.gguf"), true);
}

#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_the_working_set_parts_are_what_the_device_holds() {
    run_the_working_set_parts_are_what_the_device_holds(&qwen35("Qwen3.5-0.8B-Q4_K_M.gguf"));
}

#[test]
#[ignore = "reads the 4.4 GB Bielik 7B Q4_K_M file; run with --ignored"]
fn bielik_7b_the_working_set_parts_are_what_the_device_holds() {
    run_the_working_set_parts_are_what_the_device_holds(&bielik_7b());
}

#[test]
#[ignore = "reads the 16.6 GB Qwen3.8 27B Q4_K_M file; run with --ignored"]
fn qwen38_27b_the_working_set_parts_are_what_the_device_holds() {
    let models = PathBuf::from(tenta_test_models::path(""));
    run_the_working_set_parts_are_what_the_device_holds(
        &models.join("bench/qwen38-27b-Q4_K_M.gguf"),
    );
}

/// **A map the device refuses shrinks the pool's one budget and never fails the device** (the memory
/// plan's 3.5: another process took the memory). The 0.8B under `POOL_ONE_BUDGET` of 2 GiB, the device
/// made to refuse every allocation of a seat's state buffers' size and to read nothing free:
/// - the second seat's `acquire_seat` answers `EXHAUSTED_STATE_PAGES` with nothing taken; `P_effective`
///   falls to what is mapped, the loss is `pool_shrunk`, and group 39 names the `pool_shrunk=` line;
/// - with the device giving again, the next acquire takes the memory back (`pool_shrunk` 0) and the
///   seat;
/// - with sixteen seats filling the caches as cut, a seventeenth seat's prompt, the device refusing
///   the grown buffers, is refused `BUSY` and shrinks the budget again, the caches as they were and the
///   seat holding no block past them; an eighteenth seat's growth past the shrunk budget is `BUSY`
///   too; with
///   the device giving, the same prompt grows them, takes the memory back and answers, as every seat
///   did, the rows of a pool without a budget.
///
/// **Mutation.** Let a refused map pass the budget untouched, or answer it `INVALID`: a figure moves
/// or the status is not `BUSY`, and this fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_a_map_the_device_refuses_shrinks_the_budget() {
    use tenta_device::plugin::repr::{SeatAcquireRepr, precision_role as role};
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let p = 2_u64 << 30;
    let accounting = PrecisionRoleRepr::request(
        role::POOL_ACCOUNTING,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [1, 0, 0, 0],
    );
    let mut budgeted = Stepping::open_planned(
        &path,
        Placing::Whole,
        Seating::OneBudget {
            seats: 20,
            bytes: p,
        },
        &[accounting],
        &[],
    );
    let mut plain = Stepping::open_seated(
        &path,
        Seating::Bound {
            seats: 17,
            pool_positions: 17 * 1024,
        },
    );
    let model = budgeted.seat(0).model.0.raw;
    let workspace = budgeted.seat(0);
    let smallest_state = executor::backend()
        .with_engine(model, |engine, _, _| engine.smallest_state_buffer())
        .expect("an engine");
    let first = budgeted.adapter.acquire_seat(&workspace).expect("a seat");
    assert_eq!((first.seat, first.exhausted), (0, 0), "the resident set");
    let before = budget_within(model, "one seat");
    assert_eq!((before.p_effective, before.shrunk), (p, 0));
    // **the device refuses the second seat's state** and reads nothing free
    {
        let _refusing = crate::device::refusals::refuse_from(smallest_state, 0);
        let refused = budgeted
            .adapter
            .acquire_seat(&workspace)
            .expect("an answer");
        assert_eq!(
            (refused.seat, refused.exhausted),
            (
                SeatAcquireRepr::NO_SEAT,
                SeatAcquireRepr::EXHAUSTED_STATE_PAGES
            )
        );
        // the exhausted acquire's own record: a shortage of the seat's state, the contract's sentence whole
        let reason = crate::reason::of_the_open_device();
        let detail =
            std::str::from_utf8(&reason.detail[..reason.detail_len as usize]).expect("text");
        let bytes = detail
            .strip_prefix("records-short bytes=")
            .and_then(|rest| rest.strip_suffix(" need=state"))
            .and_then(|bytes| bytes.parse::<u64>().ok());
        assert_eq!(
            reason.code,
            tenta_device::plugin::repr::RefusalReasonRepr::MEMORY,
            "{detail}"
        );
        assert!(bytes.is_some_and(|bytes| bytes >= 1), "{detail}");
        let now = budget_within(model, "a refused state");
        assert_eq!(now.records, before.records, "nothing taken");
        assert_eq!(
            now.p_effective, now.mapped,
            "P_effective falls to what is mapped"
        );
        assert_eq!(now.shrunk, p - now.mapped);
        // (the acquire's record is the contract's `records-short` sentence, asserted above; the pool's
        // `pool_shrunk=` line it stood in for is on stderr and in the record of a step the device refuses)
    }
    // **the device gives again**: the memory comes back and the seat is taken
    let again = budgeted.adapter.acquire_seat(&workspace).expect("a seat");
    assert_eq!((again.seat, again.exhausted), (1, 0));
    let back = budget_within(model, "recovered");
    assert_eq!((back.p_effective, back.shrunk), (p, 0));
    // **a growth the device refuses**: sixteen seats of a whole window fill the caches as cut
    // (`INITIAL_COMMIT_BLOCKS`), the seventeenth seat's first block passes them
    let committed = back.committed;
    assert_eq!(committed, 16 * 64, "the caches as cut hold sixteen windows");
    let prompt = |length: usize, seed: usize| -> Vec<u32> {
        (0..length)
            .map(|index| 1 + ((index * 29 + seed) % 30_000) as u32)
            .collect()
    };
    let next = prompt(48, 7);
    let row_of = |stepping: &mut Stepping, slot: u32, tokens: &[u32], intent: u64| {
        let (event, token, row) = stepping
            .seat_row(slot, 0, tokens, intent)
            .expect("a prompt");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        (token, row)
    };
    let mut filled = Vec::new();
    for slot in 0..16_u32 {
        let filling = prompt(1024, 100 * slot as usize);
        filled.push(row_of(
            &mut budgeted,
            slot,
            &filling,
            13_001 + u64::from(slot),
        ));
    }
    assert_eq!(
        budget_within(model, "filled").committed,
        committed,
        "no growth yet"
    );
    let grown_key_buffer = crate::seats::growth_buffer_bytes(committed, back.block_bytes, 12);
    // seat 16 takes its state now, so the refusal below meets the growth alone
    let sixteenth = budgeted.adapter.acquire_seat(&workspace).expect("a seat");
    assert_eq!((sixteenth.seat, sixteenth.exhausted), (16, 0));
    {
        let _refusing = crate::device::refusals::refuse_from(grown_key_buffer, 0);
        let refusal = budgeted
            .seat_row(16, 0, &next, 13_105)
            .expect_err("a growth the device refuses");
        assert!(
            matches!(
                refusal,
                tenta_device::plugin::error::PluginRefusal::PluginRefused {
                    status: tenta_device::plugin::status::Status::BUSY,
                    ..
                }
            ),
            "{refusal:?}"
        );
        let now = budget_within(model, "a refused growth");
        assert!(now.shrunk > 0 && now.p_effective < p, "{now:?}");
        assert_eq!(now.committed, committed, "the caches as they were");
        // the growth's charge went back before the budget shrank: what is mapped is the ceiling
        assert_eq!(now.p_effective, now.mapped, "{now:?}");
        // the refused pass gave back what it mapped past what seat 16 holds
        let (held, _) = budgeted
            .adapter
            .get_seat_capacity(&budgeted.seat(16))
            .expect("capacity");
        assert_eq!(
            held.held_blocks, 0,
            "no block stands past the caches as cut"
        );
        // another seat's growth meets the shrunk budget: a shortfall again, never `INVALID`
        let again = budgeted
            .seat_row(17, 0, &next, 13_106)
            .expect_err("a growth past the shrunk budget");
        assert!(
            matches!(
                again,
                tenta_device::plugin::error::PluginRefusal::PluginRefused {
                    status: tenta_device::plugin::status::Status::BUSY,
                    ..
                }
            ),
            "{again:?}"
        );
    }
    // the device gives again: the growth takes the memory back and the rows are a plain pool's
    let answered = row_of(&mut budgeted, 16, &next, 13_110);
    let after = budget_within(model, "grown");
    assert_eq!(after.shrunk, 0, "the growth took the memory back");
    assert!(after.committed > committed);
    for slot in 0..16_u32 {
        let filling = prompt(1024, 100 * slot as usize);
        assert!(
            row_of(&mut plain, slot, &filling, 13_200 + u64::from(slot)) == filled[slot as usize],
            "seat {slot}'s row"
        );
    }
    assert!(
        row_of(&mut plain, 16, &next, 13_330) == answered,
        "the row of a pool without a budget"
    );
}

/// **S3's warm-up readings, through the words** (`evidence/TF-P02-104/measured-pool-warmup-design-20261114.md`):
/// the 0.8B under `POOL_ONE_BUDGET` of 4 GiB, 1,024 ids.
/// - `get_seat_capacity`'s report carries `card_free`, read at each call: a device made to read
///   12,345 bytes free answers 12,345, and the real read otherwise;
/// - under one budget its `cache_bytes` is the pool's mapped bytes (the budget's own figure);
/// - the warm-up on a scratch seat (a prompt pass, a decode step, a verify round of 16 rows and its
///   commit), then the seat released and retired: what stays mapped (the spare state, the spare
///   checkpoint) is in `mapped1`, and the transient the formula derives is what the passes held past
///   the pool (Apple cuts its pass scratch at the seal: near nothing);
/// - **the guard** (macOS compresses or swaps instead of refusing a map): with the device reading
///   nothing free, an acquire that needs a state answers `EXHAUSTED_STATE_PAGES`, allocates nothing
///   and shrinks the budget; with the device giving again the next acquire takes it back.
///
/// **Mutation.** Cache `card_free` from the open, answer the caches' figure under one budget, or map a
/// state past what the device can give: a figure moves and this fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_the_warm_up_reads_the_mapped_pool_and_the_free_memory() {
    use tenta_device::plugin::repr::{SeatAcquireRepr, precision_role as role};
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let p = 4_u64 << 30;
    let accounting = PrecisionRoleRepr::request(
        role::POOL_ACCOUNTING,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [1, 0, 0, 0],
    );
    let mut stepping = Stepping::open_planned(
        &path,
        Placing::Whole,
        Seating::OneBudget {
            seats: 1024,
            bytes: p,
        },
        &[accounting],
        &[],
    );
    let model = stepping.seat(0).model.0.raw;
    let read = |stepping: &mut Stepping| {
        let (_, report) = stepping
            .adapter
            .get_seat_capacity(&stepping.seat(0))
            .expect("capacity");
        assert_eq!(
            report.card_free_present, 1,
            "the device's free memory is read"
        );
        let mapped = budget_within(model, "a reading").mapped;
        assert_eq!(
            report.cache_bytes, mapped,
            "under one budget: the mapped bytes"
        );
        let ledger = stepping
            .adapter
            .get_placement_ledger(&stepping.seat(0))
            .expect("the ledger");
        assert_eq!(
            ledger.cache, report.cache_bytes,
            "the ledger's cache is the report's"
        );
        (report.card_free, report.cache_bytes)
    };
    // `card_free` is read at the call
    {
        let _reading = crate::device::refusals::refuse_from(usize::MAX, 12_345);
        assert_eq!(read(&mut stepping).0, 12_345, "a fresh read");
    }
    let (free0, mapped0) = read(&mut stepping);
    assert_ne!(free0, 12_345);
    // the warm-up on a scratch seat
    let workspace = stepping.seat(0);
    let resident = stepping.adapter.acquire_seat(&workspace).expect("a seat");
    assert_eq!(
        (resident.seat, resident.exhausted),
        (0, 0),
        "the resident set"
    );
    let scratch = stepping.adapter.acquire_seat(&workspace).expect("a seat");
    assert_eq!(
        (scratch.seat, scratch.exhausted),
        (1, 0),
        "the scratch seat's own state"
    );
    let prompt: Vec<u32> = (0..512).map(|index| 1 + (index * 31) % 30_000).collect();
    let (_, tokens) = stepping.seat_rows(1, &prompt, 1, 14_001);
    stepping
        .batched(&[(1, tokens[1], 513)])
        .expect("a decode step");
    let run = vec![(1_u32, 514_u64, vec![tokens[1]; 16])];
    stepping.verify(&run).expect("a verify round");
    stepping.commit(&[(1, 1)]).expect("a commit");
    stepping
        .adapter
        .release_seat(&stepping.seat(1))
        .expect("the scratch seat released");
    stepping
        .adapter
        .retire_seat(&stepping.seat(1))
        .expect("the scratch seat retired");
    let (free1, mapped1) = read(&mut stepping);
    assert!(
        mapped1 > mapped0,
        "the spare state and checkpoint stay mapped: {mapped0} -> {mapped1}"
    );
    let transient = free0
        .saturating_sub(free1)
        .saturating_sub(mapped1 - mapped0);
    println!(
        "tenta warm-up free0={free0} free1={free1} mapped0={mapped0} mapped1={mapped1} transient={transient}"
    );
    // **the guard**: the device reads nothing free; no state is allocated, the budget shrinks
    let held = executor::backend()
        .with_engine(model, |engine, _, _| engine.allocated_request_bytes())
        .expect("an engine");
    {
        let _nothing_free = crate::device::refusals::refuse_from(usize::MAX, 0);
        let spare = stepping.adapter.acquire_seat(&workspace).expect("a seat");
        assert_eq!(
            (spare.seat, spare.exhausted),
            (1, 0),
            "the spare state is taken, no map"
        );
        // checkpoints and states are one table's records (ADR-0069 A4): the scratch seat's spare checkpoint backs
        // the next seat's state, with nothing mapped
        let checkpoint = stepping.adapter.acquire_seat(&workspace).expect("a seat");
        assert_eq!(
            (checkpoint.seat, checkpoint.exhausted),
            (2, 0),
            "the spare checkpoint's record is taken, no map"
        );
        let refused = stepping
            .adapter
            .acquire_seat(&workspace)
            .expect("an answer");
        assert_eq!(
            (refused.seat, refused.exhausted),
            (
                SeatAcquireRepr::NO_SEAT,
                SeatAcquireRepr::EXHAUSTED_STATE_PAGES
            )
        );
        let now = budget_within(model, "a guarded state");
        assert!(now.shrunk > 0, "{now:?}");
        let after = executor::backend()
            .with_engine(model, |engine, _, _| engine.allocated_request_bytes())
            .expect("an engine");
        assert_eq!(
            after, held,
            "nothing allocated past what the device can give"
        );
    }
    let again = stepping.adapter.acquire_seat(&workspace).expect("a seat");
    assert_eq!((again.seat, again.exhausted), (3, 0));
    assert_eq!(budget_within(model, "recovered").shrunk, 0);
    // **A spare of either kind starts as a fresh state** (`PoolRecords::take_mapped` zeroes a backed slot a seat did not
    // hold, `StateRecords::zero_record` clears it on the device): seat 1 on the spare state and seat 2 on the scratch
    // seat's spare checkpoint, which held that seat's live state, answer the rows of seat 3 on a freshly mapped record,
    // bit for bit
    let probe: Vec<u32> = (0..96).map(|index| 7 + (index * 17) % 20_000).collect();
    // each seat's prompt and two greedy steps; a refusal names the seat and the device's reason
    let rows_of = |stepping: &mut Stepping, seat: u32, intent: u64| {
        let mut rows = Vec::new();
        let mut token = None;
        for step in 0..3_u64 {
            let (first, tokens) = match token {
                None => (0, probe.clone()),
                Some(token) => (probe.len() as u64 + step - 1, vec![token]),
            };
            let (event, next, row) = stepping
                .seat_row(seat, first, &tokens, intent + step)
                .unwrap_or_else(|refused| {
                    panic!("seat {seat} at {first}: {refused:?}: {}", last_reason())
                });
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            rows.push(row);
            token = Some(next);
        }
        rows
    };
    let fresh = rows_of(&mut stepping, 3, 14_301);
    let on_state = rows_of(&mut stepping, 1, 14_311);
    let on_checkpoint = rows_of(&mut stepping, 2, 14_321);
    assert!(
        on_state == fresh,
        "a seat on a spare state record differs from one on a fresh record"
    );
    assert!(
        on_checkpoint == fresh,
        "a seat on a spare checkpoint record differs from one on a fresh record: the record was not cleared"
    );
}

/// **A seat engine's records under one budget, through the words** (ABI 50, the Whisper and vision
/// tests): `bytes` a seat's record, `p` the budget, room for two records and not three; `window` runs a
/// seat's first window, which makes its buffers; `allocated` is what the device holds for them.
///
/// **A record is charged at the window that makes it, never at `acquire_seat`** (the coordinator's decision
/// of 2026-12-06): three seats are taken and nothing is charged; two windows charge two records; the third
/// seat's window is refused `BUSY` with nothing taken and nothing made, and **asked again it is the same
/// answer with the same figures** (the host's road for an ordinary `BUSY` that moved nothing: the seat waits
/// seated and steps again, `busy_has_no_effect`); a retired seat gives its record back and the third seat's
/// window then takes it; every seat retired, nothing is held. The planned working set at 1,024 ids less its
/// answer at one is exactly the named id tables, and without the accounting it is ABI 14's.
fn records_under_one_budget(
    stepping: &mut Stepping,
    bytes: u64,
    p: u64,
    window: &mut dyn FnMut(
        &mut Stepping,
        u32,
    ) -> Result<(), tenta_device::plugin::error::PluginRefusal>,
) {
    use tenta_device::plugin::repr::precision_role as role;
    let model = stepping.seat(0).model.0.raw;
    let records = || budget_within(model, "records").records;
    let allocated = || {
        executor::backend()
            .with_engine(model, |engine, _, _| engine.allocated_request_bytes())
            .expect("an engine")
    };
    assert_eq!(
        budget_within(model, "the cut").p,
        p,
        "the policy's budget, from the cut"
    );
    assert_eq!(records(), 0, "an id nobody took holds nothing");
    let supply = stepping
        .adapter
        .get_seat_supply(&stepping.seat(0))
        .expect("a supply");
    assert_eq!(supply.seat_acquire_bytes, bytes, "a seat's record");
    let workspace = stepping.seat(0);
    for expected in 0..3_u32 {
        let taken = stepping.adapter.acquire_seat(&workspace).expect("a seat");
        assert_eq!((taken.seat, taken.exhausted), (expected, 0));
    }
    assert_eq!(records(), 0, "an acquire charges nothing");
    window(stepping, 0).expect("seat 0's window");
    window(stepping, 1).expect("seat 1's window");
    assert_eq!((records(), allocated()), (2 * bytes, 2 * bytes));
    for ask in ["a window past the budget", "the same window asked again"] {
        let refused = window(stepping, 2).expect_err(ask);
        assert!(
            matches!(
                refused,
                tenta_device::plugin::error::PluginRefusal::PluginRefused {
                    status: tenta_device::plugin::status::Status::BUSY,
                    ..
                }
            ),
            "{ask}: {refused:?}"
        );
        assert_eq!(
            (records(), allocated()),
            (2 * bytes, 2 * bytes),
            "{ask}: a refused window takes and makes nothing"
        );
    }
    stepping
        .adapter
        .retire_seat(&stepping.seat(1))
        .expect("seat 1 retired");
    assert_eq!(records(), bytes, "a retired seat's record is given back");
    window(stepping, 2).expect("seat 2's window, once the room is back");
    assert_eq!((records(), allocated()), (2 * bytes, 2 * bytes));
    for seat in [0, 2] {
        stepping
            .adapter
            .retire_seat(&stepping.seat(seat))
            .expect("retired");
    }
    assert_eq!((records(), allocated()), (0, 0), "every seat retired");
    // **The plan prices the working set** (no workspace): no slope but the id tables
    let accounting = PrecisionRoleRepr::request(
        role::POOL_ACCOUNTING,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [1, 0, 0, 0],
    );
    let pass = PrecisionRoleRepr::request(
        role::PROMPT_PASS,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [512, 0, 0, 0],
    );
    let (shape, device) = (stepping.shape, stepping.device);
    let page = crate::platform::page_bytes().expect("a page");
    let positions = shape.context.max(1);
    let mut word = |seats: u64, plan: &[PrecisionRoleRepr]| {
        stepping
            .adapter
            .plan_working_set(device, &shape, None, None, seats, positions, plan)
            .expect("a planned working set")
    };
    let (many, one) = (
        word(1024, &[pass, accounting]).budgeted,
        word(1, &[pass, accounting]).budgeted,
    );
    let named = |seats| {
        crate::placement::id_bound_table_bytes(seats, positions, page).expect("the id tables")
    };
    assert_eq!(many - one, named(1024) - named(1), "only the id tables");
    let unplanned = word(1024, &[pass]);
    let wire = stepping
        .adapter
        .working_set(device, &shape, 1024, positions, 512)
        .expect("ABI 14's working set");
    assert_eq!(unplanned, wire, "without the accounting, ABI 14's answer");
}

/// Tests: an engine's budget figures and what the device allocated for them, the one held within
/// the other within `P`.
fn budget_within(model: u64, when: &str) -> crate::seats::BudgetFigures {
    let (now, held) = executor::backend()
        .with_engine(model, |engine, _, _| {
            (engine.budget_figures(), engine.allocated_request_bytes())
        })
        .expect("an engine");
    let now = now.expect("a budget");
    assert!(
        now.mapped <= now.p,
        "{when}: {} mapped past {}",
        now.mapped,
        now.p
    );
    assert!(
        held <= now.mapped,
        "{when}: the device allocated {held} for what the budget charges {}",
        now.mapped
    );
    now
}

/// **Under `OneBudget(P)` a verify checkpoint and a drafter's rings are records too** (the memory
/// plan's S1a): the 0.8B with a synthetic DFlash drafter under a budget roomy enough for both. The
/// rings are records: one is cut at attach and charged, a second seat's prompt cuts and charges
/// another (S4b), and they are given back at detach; a verify charges its seat a checkpoint (a copy of its state, the
/// shadow) and its call the replay rows of its own rows (C3); a commit gives the checkpoint and, with the call's last
/// commit, its rows back to the spares (still charged: S4a, held for a round); the next verify of another seat takes both
/// spares (its three rows within the spare's four) and charges nothing new; the spares give their bytes back when asked;
/// every verify row equals a pool's without a budget.
///
/// **Mutation.** Leave the rings or the checkpoint uncharged, keep a committed seat's checkpoint as
/// its own, or charge a spare taken again: a figure moves and this fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_one_budget_charges_checkpoints_and_rings() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let seating = || Seating::Bound {
        seats: 4,
        pool_positions: 1024,
    };
    let mut budgeted = Stepping::open_seated(&path, seating());
    let mut plain = Stepping::open_seated(&path, seating());
    let model = budgeted.seat(0).model.0.raw;
    let twin = plain.seat(0).model.0.raw;
    executor::backend()
        .with_engine(model, |engine, device, _| {
            engine.hold_under_budget(device, 2 << 30)
        })
        .expect("an engine")
        .expect("an empty engine goes under a budget");
    // the one resident set of recurrent buffers is a record from the cut (the memory contract's C2.2)
    let resident = budget_within(model, "under the budget").records;
    assert!(resident > 0, "the resident set is charged");
    let vocabulary = executor::backend()
        .with_engine(model, |engine, _, _| engine.dflash_vocabulary())
        .expect("an engine");
    let (shape, image) = synthetic_dflash(vocabulary, SyntheticHead::Finite);
    for engine_model in [model, twin] {
        executor::backend()
            .with_engine(engine_model, |engine, device, _| {
                engine.attach_dflash_ring(device, &image, &shape, 2048, 1280)
            })
            .expect("an engine")
            .expect("the drafter attaches");
    }
    let rings = budget_within(model, "the drafter attached").records - resident;
    assert!(rings > 0, "the rings are charged");
    let rings_cut = || {
        executor::backend()
            .with_engine(model, |engine, _, _| engine.dflash_ring_of(0).1)
            .expect("an engine")
    };
    assert_eq!(
        rings_cut(),
        1,
        "under a budget one ring is cut at attach (S4b)"
    );
    let workspace = budgeted.seat(0);
    for expected in 0..2_u32 {
        let taken = budgeted.adapter.acquire_seat(&workspace).expect("a seat");
        assert_eq!((taken.seat, taken.exhausted), (expected, 0));
    }
    let state = budget_within(model, "two seats").records - rings - resident;
    assert!(state > 0, "the second seat's state is charged");
    let prompt: Vec<u32> = (0..40).map(|index| 1 + index * 31).collect();
    let mut intent = 9800_u64;
    let mut first = Vec::new();
    for stepping in [&mut budgeted, &mut plain] {
        intent += 1;
        let (event, token, _) = stepping.seat_row(0, 0, &prompt, intent).expect("a prompt");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        first.push(token);
    }
    assert_eq!(first[0], first[1]);
    let run = vec![(0_u32, 40_u64, vec![first[0], 7, 11, 13])];
    let rows = budgeted.verify(&run).expect("a verify");
    let expected = plain.verify(&run).expect("a verify");
    assert!(rows == expected, "the verify rows under the budget");
    let now = budget_within(model, "a verify");
    // the seat's checkpoint (a copy of its state, the shadow) and the call's replay rows of its four rows (C3)
    let rows_of = |rows: usize| {
        executor::backend()
            .with_engine(model, |engine, device, target| {
                engine.with_hybrid(device, target, |hybrid, _, _| {
                    Ok(hybrid.verify_rows_record_bytes(rows))
                })
            })
            .expect("an engine")
            .expect("a hybrid engine")
    };
    let (four, three) = (rows_of(4), rows_of(3));
    assert!(three > 0 && three < four, "{three} against {four}");
    let checkpoint = state;
    assert_eq!(
        now.records,
        resident + rings + state + checkpoint + four,
        "the checkpoint is a copy of a state and the call holds its four rows"
    );
    budgeted.commit(&[(0, 2)]).expect("a commit");
    plain.commit(&[(0, 2)]).expect("a commit");
    let now = budget_within(model, "a commit");
    assert_eq!(
        (now.records, now.spares),
        (resident + rings + state + checkpoint + four, 1),
        "the committed checkpoint and the call's rows are spares, still charged"
    );
    // a draft of the first seat writes its planned context into its ring before the pool grows
    let early: Vec<Vec<Vec<u32>>> = [model, twin]
        .into_iter()
        .map(|engine_model| {
            executor::backend()
                .with_engine(engine_model, |engine, device, arena| {
                    engine.dflash_batch(device, arena, &[(0, first[0])], 6)
                })
                .expect("an engine")
                .expect("a draft")
        })
        .collect();
    assert_eq!(early[0], early[1]);
    // the second seat's prompt cuts a second ring, charged as a record (S4b)
    let mut second = Vec::new();
    for stepping in [&mut budgeted, &mut plain] {
        intent += 1;
        let (event, token, _) = stepping.seat_row(1, 0, &prompt, intent).expect("a prompt");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        second.push(token);
    }
    assert_eq!(rings_cut(), 2, "a second seat's prompt cuts a second ring");
    // the drafts on the grown pool are the fixed pool's: the first seat's ring was copied into the
    // re-cut buffers, the second's is new, and no ring's rows moved
    let drafts: Vec<Vec<Vec<u32>>> = [model, twin]
        .into_iter()
        .map(|engine_model| {
            executor::backend()
                .with_engine(engine_model, |engine, device, arena| {
                    engine.dflash_batch(device, arena, &[(0, first[0]), (1, second[0])], 6)
                })
                .expect("an engine")
                .expect("a draft")
        })
        .collect();
    assert_eq!(second[0], second[1]);
    assert!(
        drafts[0] == drafts[1] && drafts[0].iter().all(|draft| !draft.is_empty()),
        "both seats' drafts on the grown pool"
    );
    let now = budget_within(model, "a second ring");
    let more_ring = now.records - (resident + rings + state + checkpoint + four);
    assert!(more_ring > 0, "the second ring is charged");
    let rings = rings + more_ring;
    // the second seat's first verify takes the spare: nothing new is charged
    let run = vec![(1_u32, 40_u64, vec![first[0], 5, 9])];
    let rows = budgeted.verify(&run).expect("a verify");
    let expected = plain.verify(&run).expect("a verify");
    assert!(
        rows == expected,
        "the second seat's verify rows under the budget"
    );
    let now = budget_within(model, "the second seat's verify");
    assert_eq!(
        (now.records, now.spares),
        (resident + rings + state + checkpoint + four, 0),
        "the spares were taken (the call's three rows within the spare's four), nothing charged again"
    );
    budgeted.commit(&[(1, 3)]).expect("a commit");
    plain.commit(&[(1, 3)]).expect("a commit");
    assert_eq!(
        budget_within(model, "the second commit").records,
        resident + rings + state + checkpoint + four,
        "the second call's rows are the spare again"
    );
    executor::backend()
        .with_engine(model, |engine, device, _| engine.detach_drafter(device))
        .expect("an engine")
        .expect("detached");
    assert_eq!(
        budget_within(model, "the drafter detached").records,
        resident + state + checkpoint + four
    );
    // the spares give their bytes back when asked
    executor::backend()
        .with_engine(model, |engine, _, _| engine.release_budget_spares())
        .expect("an engine")
        .expect("spares given back");
    let now = budget_within(model, "the spares given back");
    assert_eq!((now.records, now.spares), (resident + state, 0));
}

/// **Under `OneBudget(P)` the caches grow back to their live top, not to the highest block they
/// ever held** (the review of the memory plan's S1a): a long prompt takes the pool's high blocks and
/// gives them back; a second seat's state then needs those bytes, so the caches are cut down to
/// their live blocks; the next prompt, of a few blocks, grows them only as far as it reaches and is
/// served, its row a plain pool's.
///
/// **Mutation.** Grow the caches to the highest block ever handed out: the prompt is refused and
/// this fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_one_budget_grows_the_caches_from_their_live_top() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let seating = || Seating::Bound {
        seats: 2,
        pool_positions: 1024,
    };
    let mut budgeted = Stepping::open_seated(&path, seating());
    let mut plain = Stepping::open_seated(&path, seating());
    let model = budgeted.seat(0).model.0.raw;
    let workspace = budgeted.seat(0);
    let state = budgeted
        .adapter
        .get_seat_supply(&workspace)
        .expect("a supply")
        .seat_acquire_bytes;
    let hold = |bytes: u64| {
        executor::backend()
            .with_engine(model, |engine, device, _| {
                engine.hold_under_budget(device, bytes)
            })
            .expect("an engine")
            .expect("an empty engine goes under a budget")
    };
    hold(u64::MAX / 2);
    let block_bytes = budget_within(model, "a probe").block_bytes;
    // the resident state's record and half a state past the cut caches: the second seat's state needs the caches cut
    hold(64 * block_bytes + state + state / 2);
    let taken = budgeted.adapter.acquire_seat(&workspace).expect("a seat");
    assert_eq!((taken.seat, taken.exhausted), (0, 0));
    let prompt = |length: usize| -> Vec<u32> {
        (0..length)
            .map(|index| 1 + ((index * 41) % 30_000) as u32)
            .collect()
    };
    let mut intent = 9900_u64;
    intent += 1;
    let (event, _, _) = budgeted
        .seat_row(0, 0, &prompt(60 * 16), intent)
        .expect("a long prompt");
    budgeted
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    budgeted
        .adapter
        .release_seat(&budgeted.seat(0))
        .expect("released");
    // the second seat's state is past what the cut caches leave: they are cut to their live top
    let taken = budgeted.adapter.acquire_seat(&workspace).expect("a seat");
    assert_eq!((taken.seat, taken.exhausted), (1, 0));
    let now = budget_within(model, "the second seat");
    assert!(now.limit < 60 && now.committed <= now.limit, "{now:?}");
    let short = prompt(3 * 16);
    let mut rows = Vec::new();
    for stepping in [&mut budgeted, &mut plain] {
        intent += 1;
        let (event, token, row) = stepping.seat_row(0, 0, &short, intent).expect("a prompt");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        rows.push((token, row));
    }
    assert!(
        rows[0] == rows[1],
        "the short prompt's row under the budget"
    );
    budget_within(model, "the short prompt");
}

/// **A seat one model gives back returns its bytes to the other model of the device** (the memory plan's A12, for the room
/// broker). Two 0.8B workspaces share one `P`. When one model's seat is released, its caches are cut down past their live
/// blocks, the other model's `get_seat_capacity` reads the room in its free blocks at once, and a seat held across the cut
/// steps the plain engine's row.
///
/// **Mutation.** Leave the caches cut at their top after a release, read a stale limit, or lose a byte below the cut: this
/// fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_a_released_seat_returns_its_bytes_to_the_other_model() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let seating = || Seating::Windowed {
        seats: 2,
        pool_positions: 32_768,
        window: 16_384,
    };
    let mut idle = Stepping::open_seated(&path, seating());
    let mut busy = Stepping::open_seated(&path, seating());
    let mut plain = Stepping::open_seated(&path, seating());
    let idle_model = idle.seat(0).model.0.raw;
    let busy_model = busy.seat(0).model.0.raw;
    let state = idle
        .adapter
        .get_seat_supply(&idle.seat(0))
        .expect("a supply")
        .seat_acquire_bytes;
    let hold = |model: u64, bytes: u64| {
        executor::backend()
            .with_engine(model, |engine, device, _| {
                engine.hold_under_budget(device, bytes)
            })
            .expect("an engine")
            .expect("an empty engine goes under a budget")
    };
    // the block's bytes, read under a budget of the idle model's own, given back before the shared one
    hold(idle_model, u64::MAX / 2);
    let block_bytes = budget_within(idle_model, "a probe").block_bytes;
    executor::backend()
        .with_engine(idle_model, |engine, _, _| engine.leave_budget())
        .expect("an engine");
    // room for the idle model's grown caches beside the busy model's first cut and a few seats' states, below the address
    // range, so what the busy model reads is the budget's and not the range's
    let p = (1024 + 128) * block_bytes + 8 * state;
    // each model's first cut is cut down to nothing live before the next joins, so the two first cuts fit beside the growth
    let cut_down = |model: u64| {
        executor::backend()
            .with_engine(model, |engine, device, _| engine.cut_budget_caches(device))
            .expect("an engine")
            .expect("a cut");
    };
    hold(idle_model, p);
    cut_down(idle_model);
    hold(busy_model, p);
    cut_down(busy_model);
    let cut = |model: u64| budget_within(model, "a reading").committed;
    let free_blocks = |stepping: &mut Stepping| {
        stepping
            .adapter
            .get_seat_capacity(&stepping.seat(0))
            .expect("capacity")
            .1
            .free
    };
    // seat 1 holds a short prompt in the lowest blocks across the cut, on the idle model and on the plain one
    let short: Vec<u32> = (0..3 * 16)
        .map(|index| 7 + ((index * 13) % 30_000) as u32)
        .collect();
    let mut tokens = Vec::new();
    for (stepping, intent) in [(&mut idle, 9_000), (&mut plain, 9_000)] {
        let (event, token, _) = stepping
            .seat_row(1, 0, &short, intent)
            .expect("seat 1's prompt");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        tokens.push(token);
    }
    // the idle model serves a long prompt on seat 0: its caches grow past 600 blocks
    let prompt: Vec<u32> = (0..600 * 16)
        .map(|index| 1 + ((index * 41) % 30_000) as u32)
        .collect();
    for (chunk, part) in prompt.chunks(960).enumerate() {
        let (event, _, _) = idle
            .seat_row(0, chunk as u64 * 960, part, 9_001 + chunk as u64)
            .unwrap_or_else(|why| panic!("chunk {chunk}: {why:?}"));
        idle.adapter.wait_event(event, u64::MAX).expect("waited");
    }
    let grown = cut(idle_model);
    assert!(grown >= 600, "{grown}");
    let before = free_blocks(&mut busy);
    // it gives seat 0 back: its caches are cut down past the live blocks, seat 1's among them
    idle.adapter.release_seat(&idle.seat(0)).expect("released");
    assert_eq!(
        cut(idle_model),
        256,
        "cut down past the live blocks from {grown}"
    );
    let after = free_blocks(&mut busy);
    assert!(
        after as usize >= before as usize + (grown - 256) - 8,
        "the busy model reads the room the idle one gave back: {before} -> {after}"
    );
    // the cut kept every byte below it: seat 1's next step answers the plain engine's row
    let mut rows = Vec::new();
    for (stepping, intent) in [(&mut idle, 9_102), (&mut plain, 9_103)] {
        let (event, _, row) = stepping
            .seat_row(1, short.len() as u64, &[tokens[0]], intent)
            .expect("seat 1's step");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        rows.push(row);
    }
    assert_eq!(tokens[0], tokens[1]);
    assert!(rows[0] == rows[1], "seat 1's row after the cut");
    budget_within(idle_model, "after the cut");
    budget_within(busy_model, "beside it");
}

/// **A cached prefix above the blocks a drop freed moves below the cut, and their bytes reach the other model** (the
/// memory plan's A12; the M5 Max broker run of 2026-11-16, where the 0.8B's last cached 131K prefix sat above the one the
/// broker evicted, so the eviction gave the 27B nothing). Two 0.8B workspaces share one `P`. The idle model publishes
/// prefix A (900 blocks) and then B (300 blocks, above it), both seats released; dropping A moves B's blocks below the
/// cut, the caches are cut to 512 blocks (without the move they stay at B's top, past 1,200), the busy model reads the
/// room at once, and a seat attaching B after the move answers the row of a cold engine that wrote B itself.
///
/// **Mutation.** Cut at the held extent, copy a moved block into its old place, or leave the handle naming the old blocks:
/// this fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_a_cached_prefix_above_freed_blocks_moves_below_the_cut() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let seating = || Seating::Windowed {
        seats: 2,
        pool_positions: 32_768,
        window: 16_384,
    };
    let mut idle = Stepping::open_seated(&path, seating());
    let mut busy = Stepping::open_seated(&path, seating());
    let mut plain = Stepping::open_seated(&path, seating());
    let idle_model = idle.seat(0).model.0.raw;
    let busy_model = busy.seat(0).model.0.raw;
    let state = idle
        .adapter
        .get_seat_supply(&idle.seat(0))
        .expect("a supply")
        .seat_acquire_bytes;
    let hold = |model: u64, bytes: u64| {
        executor::backend()
            .with_engine(model, |engine, device, _| {
                engine.hold_under_budget(device, bytes)
            })
            .expect("an engine")
            .expect("an empty engine goes under a budget")
    };
    hold(idle_model, u64::MAX / 2);
    let block_bytes = budget_within(idle_model, "a probe").block_bytes;
    executor::backend()
        .with_engine(idle_model, |engine, _, _| engine.leave_budget())
        .expect("an engine");
    // room for the idle model's two prefixes and their pages beside the busy model's first cut, well below the 2,048 blocks
    // of the address range, so what the busy model reads is the budget's and not the range's
    let p = 1600 * block_bytes + 4 * state;
    let cut_down = |model: u64| {
        executor::backend()
            .with_engine(model, |engine, device, _| engine.cut_budget_caches(device))
            .expect("an engine")
            .expect("a cut");
    };
    hold(idle_model, p);
    cut_down(idle_model);
    hold(busy_model, p);
    cut_down(busy_model);
    let cut = |model: u64| budget_within(model, "a reading").committed;
    let free_blocks = |stepping: &mut Stepping| {
        stepping
            .adapter
            .get_seat_capacity(&stepping.seat(0))
            .expect("capacity")
            .1
            .free
    };
    for stepping in [&mut idle, &mut plain] {
        stepping
            .adapter
            .set_snapshot_budget(&stepping.seat(0), 1)
            .expect("a snapshot budget");
    }
    let owner = (31, 7);
    let scope = PrefixShareRepr::SCOPE_CONTEXT;
    let text = |blocks: usize, salt: usize| -> Vec<u32> {
        (0..blocks * 16)
            .map(|index| 1 + ((index * 41 + salt) % 30_000) as u32)
            .collect()
    };
    let (a, b) = (text(900, 3), text(300, 11));
    let mut intent = 9_400_u64;
    let mut write = |stepping: &mut Stepping, slot: u32, prompt: &[u32]| -> u32 {
        let mut token = 0;
        for (chunk, part) in prompt.chunks(960).enumerate() {
            intent += 1;
            let (event, picked, _) = stepping
                .seat_row(slot, chunk as u64 * 960, part, intent)
                .unwrap_or_else(|why| panic!("chunk {chunk}: {why:?}"));
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            token = picked;
        }
        token
    };
    // A on seat 0, then B on seat 1 above it, each published and its seat released
    write(&mut idle, 0, &a);
    let share_a = idle.share(0, 1, a.len() as u64, scope, owner);
    assert_eq!(idle.adapter.publish_prefix(&share_a).expect("published"), 1);
    idle.adapter.release_seat(&idle.seat(0)).expect("released");
    let token_b = write(&mut idle, 1, &b);
    let share_b = idle.share(1, 2, b.len() as u64, scope, owner);
    assert_eq!(idle.adapter.publish_prefix(&share_b).expect("published"), 1);
    idle.adapter.release_seat(&idle.seat(1)).expect("released");
    let grown = cut(idle_model);
    assert!(grown >= 1200, "{grown}");
    let before = free_blocks(&mut busy);
    // A goes: B moves below the cut and the caches are cut to its blocks
    let drop_a = idle.share(0, 1, 0, scope, owner);
    assert_eq!(idle.adapter.drop_prefix(&drop_a).expect("dropped"), 1);
    assert_eq!(
        cut(idle_model),
        512,
        "cut down past B's moved blocks from {grown}"
    );
    let after = free_blocks(&mut busy);
    assert!(
        after as usize >= before as usize + (grown - 512) - 8,
        "the busy model reads the room the drop gave back: {before} -> {after}"
    );
    // B attached after the move answers a cold engine's row
    let attach_b = idle.share(0, 2, b.len() as u64, scope, owner);
    assert_eq!(
        idle.adapter.attach_prefix(&attach_b).expect("attached"),
        b.len() as u64
    );
    let cold_token = write(&mut plain, 0, &b);
    assert_eq!(cold_token, token_b);
    let mut rows = Vec::new();
    for (stepping, step) in [(&mut idle, 9_901), (&mut plain, 9_902)] {
        let (event, _, row) = stepping
            .seat_row(0, b.len() as u64, &[token_b], step)
            .expect("the step after B");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        rows.push(row);
    }
    assert!(rows[0] == rows[1], "B's row after the move");
    budget_within(idle_model, "after the move");
    budget_within(busy_model, "beside it");
}

/// **Under `OneBudget(P)` everything a request holds is one budget, and nothing past it is mapped**
/// (the memory plan's S1a, `evidence/TF-P02-104/memory-plan-no-seat-counts-20261114.md` 3.1-3.4;
/// put under the budget by the test, as ABI 50's `POOL_ONE_BUDGET` cuts it). Four seats of the 0.8B over a pool
/// of 64 blocks, under a budget of the 64 blocks, the resident state and one and a half seat states:
/// - the resident state is a record from the cut (the memory contract's C2.2); the first seat takes it (nothing more
///   charged), the second a state of its own (charged);
/// - the third finds no room beside the cut caches, which are cut down past their live blocks, so it
///   is served, and the blocks the pool may hand out fall to what the budget leaves them;
/// - a prompt past those blocks is refused, one inside them answers the row a pool without a budget
///   answers;
/// - a retired seat's state stays charged as a spare, and a prompt that needs its bytes is served
///   once the spare gives way;
/// - a fourth seat beside the live blocks finds no room and takes nothing;
/// - at every step the bytes the budget charges stay within `P`, and what the device allocated for
///   them within what it charges.
///
/// **Mutation.** Leave a record out of the limit, keep the spare when a block wants its bytes, or
/// leave the resident set uncharged or charge it again for the first seat: a figure moves or a prompt is refused, and
/// this fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_one_budget_holds_the_caches_and_every_record_under_p() {
    use tenta_device::plugin::repr::SeatAcquireRepr;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let seating = || Seating::Bound {
        seats: 4,
        pool_positions: 1024,
    };
    let mut budgeted = Stepping::open_seated(&path, seating());
    let mut plain = Stepping::open_seated(&path, seating());
    let model = budgeted.seat(0).model.0.raw;
    let workspace = budgeted.seat(0);
    let state = budgeted
        .adapter
        .get_seat_supply(&workspace)
        .expect("a supply")
        .seat_acquire_bytes;
    let hold = |bytes: u64| {
        executor::backend()
            .with_engine(model, |engine, device, _| {
                engine.hold_under_budget(device, bytes)
            })
            .expect("an engine")
            .expect("an empty engine goes under a budget")
    };
    let figures = || {
        executor::backend()
            .with_engine(model, |engine, _, _| engine.budget_figures())
            .expect("an engine")
            .expect("a budget")
    };
    hold(u64::MAX / 2);
    let block_bytes = figures().block_bytes;
    let committed = figures().committed;
    assert_eq!(committed, 64, "the pool's 64 blocks, cut whole");
    let page = 16_384;
    let p = 64 * block_bytes + 2 * state + state / 2;
    hold(p);
    let resident = figures().records;
    assert!(
        resident >= state && resident < state + 2 * 18 * page,
        "the resident state, a record from the cut"
    );
    let allocated = || {
        executor::backend()
            .with_engine(model, |engine, _, _| engine.allocated_request_bytes())
            .expect("an engine")
    };
    let within = |when: &str| {
        let now = figures();
        let held = allocated();
        assert!(
            now.mapped <= now.p,
            "{when}: {} mapped past {}",
            now.mapped,
            now.p
        );
        assert!(
            held <= now.mapped,
            "{when}: the device allocated {held} for what the budget charges {}",
            now.mapped
        );
        now
    };
    // the first seat takes the resident state, the second its own
    for expected in 0..2_u32 {
        let taken = budgeted.adapter.acquire_seat(&workspace).expect("a seat");
        assert_eq!((taken.seat, taken.exhausted), (expected, 0));
    }
    let now = within("two seats");
    let state_charge = now.records - resident;
    assert!(state_charge >= state && state_charge < state + 2 * 18 * page);
    assert_eq!(
        (now.records, now.committed, now.limit),
        (resident + state_charge, 64, 64)
    );
    // the third: the caches are cut down past their (no) live blocks
    let taken = budgeted.adapter.acquire_seat(&workspace).expect("a seat");
    assert_eq!((taken.seat, taken.exhausted), (2, 0));
    let now = within("three seats");
    // the blocks whose buffers' charge fits what the records leave (a block of the 0.8B is whole pages a buffer)
    let limit =
        usize::try_from((now.p - resident - 2 * state_charge) / block_bytes).expect("blocks");
    assert_eq!(now.records, resident + 2 * state_charge);
    assert_eq!(now.limit, limit);
    assert!(limit < 64 && now.committed <= limit, "{now:?}");
    // a prompt past the blocks the budget leaves is refused; one inside them is the plain pool's row
    let mut intent = 9700_u64;
    let prompt = |length: usize| -> Vec<u32> {
        (0..length)
            .map(|index| 1 + ((index * 37) % 30_000) as u32)
            .collect()
    };
    intent += 1;
    assert!(
        budgeted
            .seat_row(0, 0, &prompt((limit + 1) * 16), intent)
            .is_err(),
        "a prompt past the budget's blocks"
    );
    let inside = (limit - 2) * 16;
    let row_of = |stepping: &mut Stepping, slot: u32, tokens: &[u32], intent: u64| {
        let (event, token, row) = stepping
            .seat_row(slot, 0, tokens, intent)
            .expect("a prompt");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        (token, row)
    };
    intent += 1;
    let first = row_of(&mut budgeted, 0, &prompt(inside), intent);
    intent += 1;
    let expected = row_of(&mut plain, 0, &prompt(inside), intent);
    assert!(
        first == expected,
        "a row under the budget is the plain pool's"
    );
    let now = within("a prompt");
    assert!(now.committed >= limit - 2);
    // a retired seat's state stays charged, a spare
    let third = budgeted.seat(2);
    budgeted.adapter.retire_seat(&third).expect("retired");
    let now = within("a retire");
    assert_eq!((now.records, now.spares), (resident + 2 * state_charge, 1));
    // a prompt of the second seat that needs the spare's bytes is served once it gives way
    let wanted = limit + 1 - (limit - 2) + 4;
    intent += 1;
    let second = row_of(&mut budgeted, 1, &prompt(wanted * 16), intent);
    intent += 1;
    let expected = row_of(&mut plain, 1, &prompt(wanted * 16), intent);
    assert!(second == expected, "the second seat's row under the budget");
    let now = within("the spare gave way");
    assert_eq!((now.records, now.spares), (resident + state_charge, 0));
    // a fourth seat beside the live blocks finds no room and takes nothing
    let room = now.p - now.records - (limit - 2 + wanted) as u64 * block_bytes;
    assert!(
        room < state_charge,
        "the live blocks leave no state's room: {now:?}"
    );
    let none = budgeted
        .adapter
        .acquire_seat(&workspace)
        .expect("an answer");
    assert_eq!(
        (none.seat, none.exhausted),
        (
            SeatAcquireRepr::NO_SEAT,
            SeatAcquireRepr::EXHAUSTED_STATE_PAGES
        )
    );
    assert_eq!(within("a refused seat").records, resident + state_charge);
}

/// **The hybrid Qwen3.5 0.8B's seats are taken and given back (ABI 41 group 38)**: the ids come
/// lowest first and run out as `seat-ids`, each seat past the resident set takes exactly the bytes
/// `get_seat_supply` named (the placement ledger's cache figure moves by them), a seat that holds
/// positions is `BUSY` to retire and a stranger `INVALID`, a retired seat's memory goes back and its
/// id is the next one taken, and the rows a seat answers are the rows a twin that never called the
/// group answers (a host that does not know the group is served as before).
///
/// **Mutation.** Allocate every seat's state at the cut, free nothing at a retire, hand out the
/// highest free id, or let a retired seat keep the state of its last request: this fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_seats_are_taken_and_given_back_and_their_rows_do_not_change() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let seating = || Seating::Bound {
        seats: 4,
        pool_positions: 1024,
    };
    let mut taking = Stepping::open_seated(&path, seating());
    let mut implicit = Stepping::open_seated(&path, seating());
    let refused_with = |result: PluginResult<()>, wanted: Status| {
        let error = result.expect_err("a refusal");
        assert!(
            matches!(
                error,
                tenta_device::plugin::error::PluginRefusal::PluginRefused { status, .. } if status == wanted
            ),
            "wanted {wanted:?}, got {error:?}"
        );
    };
    let workspace = taking.seat(0);
    let supply = taking
        .adapter
        .get_seat_supply(&workspace)
        .expect("a supply");
    assert_eq!((supply.free_seats, supply.id_bound), (4, 4));
    let cost = supply.seat_acquire_bytes;
    assert!(cost > 0, "a hybrid seat's recurrent state costs bytes");
    let cache_of = |stepping: &mut Stepping| {
        let seat = stepping.seat(0);
        stepping
            .adapter
            .get_placement_ledger(&seat)
            .expect("a ledger")
            .cache
    };
    let resident = cache_of(&mut taking);
    // The ids come lowest first, each beyond the resident set takes what the supply said.
    for expected in 0..3_u32 {
        let taken = taking.adapter.acquire_seat(&workspace).expect("a seat");
        assert_eq!((taken.seat, taken.exhausted), (expected, 0));
        assert_eq!(
            cache_of(&mut taking),
            resident + u64::from(expected) * cost,
            "seat {expected}"
        );
    }
    let supply = taking
        .adapter
        .get_seat_supply(&workspace)
        .expect("a supply");
    assert_eq!(supply.free_seats, 1);
    let last = taking.adapter.acquire_seat(&workspace).expect("a seat");
    assert_eq!((last.seat, last.exhausted), (3, 0));
    let none = taking.adapter.acquire_seat(&workspace).expect("an answer");
    assert_eq!(
        (none.seat, none.exhausted),
        (
            tenta_device::plugin::repr::SeatAcquireRepr::NO_SEAT,
            tenta_device::plugin::repr::SeatAcquireRepr::EXHAUSTED_SEAT_IDS
        )
    );
    // With every id taken the supply answers zero free seats: the figure the host reads before it
    // sends the word (ADR-0067 admission), and it is not an error.
    let supply = taking
        .adapter
        .get_seat_supply(&workspace)
        .expect("a supply");
    assert_eq!((supply.free_seats, supply.id_bound), (0, 4));
    // Rows: the seats the host took and the seats the twin used without taking agree bit for bit.
    let mut tokens = [0_u32; 2];
    let mut positions = [0_u64; 2];
    let mut intent = 9500_u64;
    for (seat, length) in [19_usize, 11].iter().enumerate() {
        let prompt: Vec<u32> = (0..*length)
            .map(|index| 1 + ((seat * 613 + index * 29) % 30_000) as u32)
            .collect();
        let mut firsts = Vec::new();
        for stepping in [&mut taking, &mut implicit] {
            intent += 1;
            let (event, token, row) = stepping
                .seat_row(seat as u32, 0, &prompt, intent)
                .expect("a prompt");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            firsts.push((token, row));
        }
        assert!(firsts[0] == firsts[1], "seat {seat}'s prompt row");
        tokens[seat] = firsts[0].0;
        positions[seat] = *length as u64;
    }
    for round in 0..4 {
        let steps: Vec<(u32, u32, u64)> = (0..2)
            .map(|seat| (seat as u32, tokens[seat], positions[seat]))
            .collect();
        let with = taking.rows_of(&steps).expect("rows");
        let without = implicit.rows_of(&steps).expect("rows");
        assert!(with == without, "round {round}: the rows of taken seats");
        for seat in 0..2 {
            let row: Vec<f32> = with[seat]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect();
            tokens[seat] = tenta_device::plugin::repr::GreedyPickRepr::of_row(&row).token;
            positions[seat] += 1;
        }
    }
    // A seat that holds positions is BUSY to retire; a stranger is INVALID; after the host ends its
    // request the retire is served, its memory goes back and its id is the next one taken.
    let seat_one = taking.seat(1);
    refused_with(taking.adapter.retire_seat(&seat_one), Status::BUSY);
    taking.adapter.release_seat(&seat_one).expect("released");
    let before = cache_of(&mut taking);
    taking.adapter.retire_seat(&seat_one).expect("retired");
    assert_eq!(
        cache_of(&mut taking),
        before - cost,
        "a retire gives its state back"
    );
    refused_with(taking.adapter.retire_seat(&seat_one), Status::INVALID);
    let again = taking.adapter.acquire_seat(&workspace).expect("a seat");
    assert_eq!((again.seat, again.exhausted), (1, 0));
    // The seat that was retired and taken again starts clean: the same prompt gives the first row.
    intent += 1;
    let prompt: Vec<u32> = (0..11_usize)
        .map(|index| 1 + ((613 + index * 29) % 30_000) as u32)
        .collect();
    let (event, _, row) = taking.seat_row(1, 0, &prompt, intent).expect("a prompt");
    taking.adapter.wait_event(event, u64::MAX).expect("waited");
    intent += 1;
    let (event, _, expected) = implicit.seat_row(2, 0, &prompt, intent).expect("a prompt");
    implicit
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    assert!(
        row == expected,
        "a retired and retaken seat carries nothing over"
    );
}

/// **The hybrid Qwen3.5 0.8B through group 35 on the M4**: over random rounds of one to four seats,
/// a ticket's rows are the rows `step_rows` answers on an identical twin, bit for bit.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_enqueue_and_collect_are_the_rows_step_rows_answers() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let seating = || Seating::Bound {
        seats: 4,
        pool_positions: 2048,
    };
    let mut direct = Stepping::open_seated(&path, seating());
    let mut ticketed = Stepping::open_seated(&path, seating());
    let lengths = [40_usize, 7, 130, 1];
    let mut intent = 8000_u64;
    let mut positions = [0_u64; 4];
    let mut tokens = [0_u32; 4];
    for (seat, length) in lengths.iter().enumerate() {
        let prompt: Vec<u32> = (0..*length)
            .map(|index| 1 + ((seat * 977 + index * 31) % 30_000) as u32)
            .collect();
        for stepping in [&mut direct, &mut ticketed] {
            intent += 1;
            let (event, token, _) = stepping
                .seat_row(seat as u32, 0, &prompt, intent)
                .expect("a prompt");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            tokens[seat] = token;
        }
        positions[seat] = *length as u64;
    }
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for round in 0..16_u64 {
        let count = 1 + (next() % 4) as usize;
        let first = (next() % 4) as usize;
        let order: Vec<usize> = (0..count).map(|k| (first + k) % 4).collect();
        let steps: Vec<(u32, u32, u64)> = order
            .iter()
            .map(|&seat| (seat as u32, tokens[seat], positions[seat]))
            .collect();
        let rows = direct.rows_of(&steps).expect("step_rows");
        let by_a_ticket = ticketed
            .rows_through_a_ticket(&steps, 50 + round)
            .expect("a ticket");
        for (index, &seat) in order.iter().enumerate() {
            assert!(
                rows[index] == by_a_ticket[index],
                "round {round}: seat {seat}'s ticket row differs from step_rows"
            );
            let mut best = (0_u32, f32::NEG_INFINITY);
            for (word, value) in rows[index].as_chunks::<4>().0.iter().enumerate() {
                let value = f32::from_le_bytes(*value);
                if value > best.1 {
                    best = (word as u32, value);
                }
            }
            tokens[seat] = best.0;
            positions[seat] += 1;
        }
    }
    executor::reset();
}

/// **Does the host's work between rounds overlap an enqueued step?** Bielik 7B, three seats of
/// 512 positions: the time of a `step_rows` round, then of that round followed by the same amount
/// of host work, then of an enqueue, the host work, and the collect. Prints the three; asserts the
/// rows equal and the overlapped pair is faster than the sequential one.
#[test]
#[ignore = "reads a 4.5 GB model file; run with --ignored on the Apple GPU"]
fn bielik_7b_host_work_overlaps_an_enqueued_step() {
    use std::time::{Duration, Instant};
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = bielik_7b();
    let mut stepping = Stepping::open_seated(
        &path,
        Seating::Bound {
            seats: 3,
            pool_positions: 2048,
        },
    );
    let prompt: Vec<u32> = (0..512).map(|index| 1 + index as u32).collect();
    let mut tokens = [0_u32; 3];
    for (slot, token) in tokens.iter_mut().enumerate() {
        let (event, first, _) = stepping
            .seat_row(slot as u32, 0, &prompt, 4000 + slot as u64)
            .expect("a prompt");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        *token = first;
    }
    let steps: Vec<(u32, u32, u64)> = (0..3).map(|s| (s as u32, tokens[s], 512)).collect();
    let spin = |wanted: Duration| {
        let start = Instant::now();
        let mut x = 1_u64;
        while start.elapsed() < wanted {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            std::hint::black_box(x);
        }
    };
    let rounds = 12_u32;
    // warm-up, and the device step
    stepping.rows_of(&steps).expect("warm");
    let start = Instant::now();
    let mut reference = Vec::new();
    for _ in 0..rounds {
        reference = stepping.rows_of(&steps).expect("step_rows");
    }
    let step = start.elapsed() / rounds;
    let start = Instant::now();
    for _ in 0..rounds {
        stepping.rows_of(&steps).expect("step_rows");
        spin(step);
    }
    let sequential = start.elapsed() / rounds;
    let start = Instant::now();
    let mut last = Vec::new();
    for round in 0..rounds {
        let ticket = 1000 + u64::from(round);
        let batch: Vec<BatchedStepRepr> = steps
            .iter()
            .map(|&(slot, token, position)| BatchedStepRepr {
                struct_size: std::mem::size_of::<BatchedStepRepr>(),
                slot,
                token,
                position,
            })
            .collect();
        let seat = stepping.seat(0);
        stepping
            .adapter
            .enqueue_step_rows(stepping.executable, &seat, &batch, ticket)
            .expect("enqueued");
        spin(step);
        let mut presence = vec![0_u8; 3];
        let mut owned = vec![vec![f32::NAN; stepping.row_bytes / 4]; 3];
        let mut destinations: Vec<&mut [f32]> = owned.iter_mut().map(Vec::as_mut_slice).collect();
        stepping
            .adapter
            .collect_step(
                stepping.executable,
                ticket,
                &mut destinations,
                &mut presence,
            )
            .expect("collected");
        last = owned;
    }
    let overlapped = start.elapsed() / rounds;
    for (a, b) in reference.iter().zip(&last) {
        let b: Vec<u8> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert!(*a == b, "the overlapped rows differ from step_rows");
    }
    println!(
        "async-step overlap, Bielik 7B x3 seats: device step {step:?}; step then {step:?} of host work {sequential:?}; enqueue, the same host work, collect {overlapped:?}"
    );
    assert!(
        overlapped < sequential,
        "no overlap: {overlapped:?} against {sequential:?}"
    );
    executor::reset();
}

/// **Bielik 7B through group 35 on the M4: `enqueue_step_rows` plus `collect_step` answer the rows
/// `step_rows` answers, bit for bit, over random rounds of one to three seats, and the ticket rules
/// hold** (a live number is `INVALID`, a second ticket on the executable `BUSY`, an unknown or
/// collected ticket `INVALID`, destinations of the wrong shape refused with the ticket kept).
///
/// **Mutations.** Return other rows from the book than the pass answered; admit a second ticket;
/// retire a ticket whose destinations were refused; forget to retire a collected one: this fails.
#[test]
#[ignore = "reads a 4.5 GB model file; run with --ignored on the Apple GPU"]
fn bielik_7b_enqueue_and_collect_are_the_rows_step_rows_answers() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = bielik_7b();
    let mut stepping = Stepping::open_seated(
        &path,
        Seating::Bound {
            seats: 3,
            pool_positions: 1536,
        },
    );
    let prompts: [Vec<u32>; 3] = [
        (0..40).map(|index| 1 + index as u32).collect(),
        (0..25).map(|index| 1000 + (index * 37) % 30_000).collect(),
        (0..33).map(|index| 5000 + (index * 11) % 20_000).collect(),
    ];
    let mut held = [0_u64; 3];
    let mut last = [0_u32; 3];
    for (slot, prompt) in prompts.iter().enumerate() {
        let (event, token, _) = stepping
            .seat_row(slot as u32, 0, prompt, 3000 + slot as u64)
            .expect("a prompt");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        held[slot] = prompt.len() as u64;
        last[slot] = token;
    }
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for round in 0..12_u64 {
        let seats = 1 + (next() % 3) as usize;
        let first = (next() % 3) as usize;
        let steps: Vec<(u32, u32, u64)> = (0..seats)
            .map(|k| {
                let slot = (first + k) % 3;
                (slot as u32, last[slot], held[slot])
            })
            .collect();
        // Both framings step from the same position: the second is a rewind of the first.
        let by_the_word = stepping.rows_of(&steps).expect("step_rows");
        let by_a_ticket = stepping
            .rows_through_a_ticket(&steps, 100 + round)
            .expect("a ticket");
        assert!(
            by_the_word == by_a_ticket,
            "round {round}: the ticket's rows differ from step_rows"
        );
        for (row, &(slot, _, _)) in by_a_ticket.iter().zip(&steps) {
            let slot = slot as usize;
            held[slot] += 1;
            let best = row
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .enumerate()
                .fold((0_usize, f32::MIN), |best, (index, value)| {
                    if value > best.1 { (index, value) } else { best }
                });
            last[slot] = best.0 as u32;
        }
    }

    // The ticket rules, on a one-seat step.
    let step = [BatchedStepRepr {
        struct_size: std::mem::size_of::<BatchedStepRepr>(),
        slot: 0,
        token: last[0],
        position: held[0],
    }];
    let seat = stepping.seat(0);
    let refused_with = |result: PluginResult<_>, wanted: Status| {
        let error = result.map(|_: ()| ()).expect_err("a refusal");
        assert!(
            matches!(
                error,
                tenta_device::plugin::error::PluginRefusal::PluginRefused { status, .. } if status == wanted
            ),
            "wanted {wanted:?}, got {error:?}"
        );
    };
    stepping
        .adapter
        .enqueue_step_rows(stepping.executable, &seat, &step, 900)
        .expect("accepted");
    refused_with(
        stepping
            .adapter
            .enqueue_step_rows(stepping.executable, &seat, &step, 900),
        Status::INVALID,
    );
    refused_with(
        stepping
            .adapter
            .enqueue_step_rows(stepping.executable, &seat, &step, 901),
        Status::BUSY,
    );
    refused_with(
        stepping
            .adapter
            .poll_step(stepping.executable, 902)
            .map(|_| ()),
        Status::INVALID,
    );
    // Destinations of another shape are refused and keep the ticket.
    let mut short = vec![0.0_f32; 3];
    let mut destinations: Vec<&mut [f32]> = vec![short.as_mut_slice()];
    let mut presence = [0_u8; 1];
    refused_with(
        stepping
            .adapter
            .collect_step(stepping.executable, 900, &mut destinations, &mut presence)
            .map(|_| ()),
        Status::INVALID,
    );
    let mut row = vec![0.0_f32; stepping.row_bytes / 4];
    let mut destinations: Vec<&mut [f32]> = vec![row.as_mut_slice()];
    stepping
        .adapter
        .collect_step(stepping.executable, 900, &mut destinations, &mut presence)
        .expect("collected");
    refused_with(
        stepping
            .adapter
            .collect_step(stepping.executable, 900, &mut destinations, &mut presence)
            .map(|_| ()),
        Status::INVALID,
    );
    // A ticket live when its executable is unloaded answers CANCELLED at its collect.
    let step = [BatchedStepRepr {
        position: held[0],
        ..step[0]
    }];
    stepping
        .adapter
        .enqueue_step_rows(stepping.executable, &seat, &step, 905)
        .expect("accepted");
    let handle = stepping.executable;
    executor::backend()
        .unload_region(handle)
        .expect("the executable unloads");
    assert_eq!(
        executor::collect_step(handle, 905, &mut [], &mut []),
        Err(Status::CANCELLED)
    );
    assert_eq!(
        executor::poll_step(handle, 905).err(),
        Some(Status::INVALID),
        "a collected ticket is gone"
    );
    executor::reset();
}

/// **Bielik 7B through group 4 on the M4: the frozen tokens, the refusals that leave the seat
/// where it was, the replay rule, and records that do not grow with the steps served.**
///
/// **Mutations.** Remove the engine's refusal of a step past what the seat holds; move the seat
/// before any one of the refusals; admit a request per execute and never retire it; keep an
/// execute's replay record after its event is waited on; record an execute's key among delivered
/// submissions; give each event its own record: this fails.
#[test]
#[ignore = "reads a 4.5 GB model file; run with --ignored on the Apple GPU"]
fn bielik_7b_gives_its_frozen_tokens_through_group_4() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = bielik_7b();
    let mut stepping = Stepping::open(&path);
    let prompt: Vec<u32> = (0..512).map(|index| 1 + index as u32).collect();

    let (event, first) = stepping.step(0, &prompt, 1000).expect("the prompt");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    assert_eq!(first, FROZEN_7B.0, "the first token");

    // **Every refusal leaves the seat where it was** (review 2, R2-1): the position is read after
    // each one. Through the ABI: a step past what the seat holds (the engine refuses), and one past
    // the selected context (the window check refuses).
    let held = || executor::backend().engine_held().expect("one engine");
    assert_eq!(held(), 512, "the prompt");
    assert!(
        stepping.step(520, &[first], 1001).is_err(),
        "a step from 520 of a seat holding 512 was answered"
    );
    assert_eq!(held(), 512, "a step past the seat moved it");
    assert!(
        stepping.step(1020, &[first; 8], 1002).is_err(),
        "a step past the selected context was answered"
    );
    assert_eq!(held(), 512, "a step past the window moved the seat");
    // And the engine's own refusals behind the ABI's checks, each one's position read: past the
    // seat, then — each asked as a rewind to 100, so a refusal that moved the seat to where the step
    // asks would show — no tokens, a pass of no tokens, past the engine's capacity.
    for (first_position, tokens, chunk, why) in [
        (513_usize, vec![first], 512_usize, "past the seat"),
        (100, Vec::new(), 512, "no tokens"),
        (100, vec![first], 0, "a pass of no tokens"),
        (100, vec![first; 1000], 512, "past the capacity"),
    ] {
        let (answer, after) =
            executor::backend().engine_step_directly(first_position, &tokens, chunk);
        assert!(answer.is_err(), "{why}: answered");
        assert_eq!(after, 512, "{why}: the refusal moved the seat");
    }

    let mut tokens = vec![first];
    let mut intent = 1100;
    for position in 512..516_u64 {
        intent += 1;
        let (event, next) = stepping
            .step(position, &[tokens[tokens.len() - 1]], intent)
            .expect("a continuation");
        // Before the wait, a repeat of the same submission is a replay: the same event, nothing
        // run again.
        let repeat = stepping
            .step(position, &[tokens[tokens.len() - 1]], intent)
            .expect("a replay");
        assert_eq!(
            repeat.0, event,
            "a repeat before the wait is the same event"
        );
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        // After it, the same submission is refused, never run twice.
        assert!(
            stepping
                .step(position, &[tokens[tokens.len() - 1]], intent)
                .is_err(),
            "a repeat after the wait ran again"
        );
        tokens.push(next);
    }
    assert_eq!(tokens[1..], FROZEN_7B.1, "the four continuations");

    // **Bounded records** (ADR-0036): many steps served, each waited on, leave what one leaves.
    let before = executor::backend().held_records();
    for position in 516..580_u64 {
        intent += 1;
        let (event, next) = stepping
            .step(position, &[tokens[tokens.len() - 1]], intent)
            .expect("a continuation");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        tokens.push(next);
    }
    let after = executor::backend().held_records();
    // **No request is left active by serving** (review 2, R2-3): an execute admits none, so after
    // every step waited on the lifecycle holds no request and no lease.
    {
        use tenta_device::plugin::error::ActiveResource;
        let state = executor::backend();
        assert_eq!(
            state.held(ActiveResource::Request),
            0,
            "a step left a request active"
        );
        assert_eq!(
            state.held(ActiveResource::Lease),
            0,
            "a step left a lease held"
        );
    }
    assert_eq!(after.1, 0, "a live execute record outlived its wait");
    assert_eq!(after.2, 0, "a replay record outlived its wait");
    assert_eq!(
        after.3, before.3,
        "execute keys were kept among delivered submissions"
    );
    assert!(
        after.0 <= before.0 + 1,
        "the event ledger grew from {} to {} entries over 64 steps",
        before.0,
        after.0
    );
    println!(
        "real_model bielik-7b first={first} produced={:?} records_before={before:?} \
         records_after={after:?}",
        &tokens[1..5]
    );
    executor::reset();
}

/// **Diagnostic: a verify's wall time deep in its seat's context** (one seat): at contexts of 2K, 8K and 32K, verifies of
/// 8, 16 and 32 rows, five each, a commit of one row after each; prints each case's median wall time of the verify word.
/// Not a gate: it reads what the pass's partials cost a verify (the evidence of the verify partials' pricing).
fn run_diagnostic_verify_time(path: &std::path::Path, label: &str) {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let mut stepping = Stepping::open_seated_cache(
        path,
        Seating::Windowed {
            seats: 1,
            pool_positions: 36_864,
            window: 34_816,
        },
        false,
    );
    let mut intent = 70_000_u64;
    let mut held = 0_usize;
    for context in [2048_usize, 8192, 32_768] {
        // the seat grows to `context` in calls of 960 (the harness's input takes 1,024 tokens a call), its tokens kept
        let grow: Vec<u32> = (held..context)
            .map(|index| 1 + ((index * 131) % 20_000) as u32)
            .collect();
        for chunk in grow.chunks(960) {
            intent += 1;
            let (event, _, _) = stepping
                .seat_row(0, held as u64, chunk, intent)
                .expect("a prompt chunk");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            held += chunk.len();
        }
        for rows in [8_usize, 16, 32] {
            let mut times = Vec::new();
            for _ in 0..5 {
                let run: Vec<u32> = (0..rows).map(|index| 7 + index as u32).collect();
                let start = std::time::Instant::now();
                stepping
                    .verify(&[(0, held as u64, run)])
                    .expect("a verify pass");
                times.push(start.elapsed().as_secs_f64() * 1e3);
                // keep one row, so the next verify starts one position further
                stepping.commit(&[(0, 1)]).expect("a commit");
                held += 1;
            }
            times.sort_by(f64::total_cmp);
            eprintln!(
                "VERIFYTIME model={label} context={context} rows={rows} median_ms={:.2} ms={times:.2?}",
                times[2]
            );
        }
    }
    stepping
        .adapter
        .release_seat(&stepping.seat(0))
        .expect("released");
    executor::reset();
}

#[test]
#[ignore = "diagnostic: reads a 4.5 GB model file and times verifies; run with --ignored --nocapture"]
fn diagnostic_bielik_7b_verify_time() {
    run_diagnostic_verify_time(&bielik_7b(), "bielik-7b");
}

#[test]
#[ignore = "diagnostic: reads the 0.5 GB Qwen3.5 0.8B file and times verifies; run with --ignored --nocapture"]
fn diagnostic_qwen35_verify_time() {
    run_diagnostic_verify_time(&qwen35("Qwen3.5-0.8B-Q4_K_M.gguf"), "qwen35-0.8b");
}

#[test]
#[ignore = "diagnostic: reads the 16 GB Qwen3.8 27B file and times verifies; run with --ignored --nocapture"]
fn diagnostic_qwen38_27b_verify_time() {
    run_diagnostic_verify_time(
        &PathBuf::from(tenta_test_models::path(QWEN38_27B_STOCK)),
        "qwen38-27b",
    );
}

#[test]
#[ignore = "diagnostic: reads the 3.2 GB Gemma 4 E2B file and times verifies; run with --ignored --nocapture"]
fn diagnostic_gemma4_e2b_verify_time() {
    run_diagnostic_verify_time(
        &PathBuf::from(tenta_test_models::path("bench/gemma-4-E2B_q4_0-it.gguf")),
        "gemma4-e2b",
    );
}

/// **A dense model's verify rows are the single steps' rows bit for bit, and a commit gives the
/// positions above `kept` back** (ABI 20 group 22, TF-P02-096): Bielik 7B.
#[test]
#[ignore = "reads a 4.5 GB model file; run with --ignored"]
fn bielik_7b_verify_rows_are_the_rows_single_steps_answer() {
    run_bielik_7b_verify_rows_are_the_rows_single_steps_answer(false);
}

#[test]
#[ignore = "reads a 4.5 GB model file; run with --ignored"]
fn bielik_7b_fp8_verify_rows_are_the_rows_single_steps_answer() {
    run_bielik_7b_verify_rows_are_the_rows_single_steps_answer(true);
}

fn run_bielik_7b_verify_rows_are_the_rows_single_steps_answer(fp8: bool) {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = bielik_7b();
    let mut stepping = Stepping::open_seated_cache(
        &path,
        Seating::Bound {
            seats: 2,
            pool_positions: 1536,
        },
        fp8,
    );
    for (scenario, rows_run) in [1_usize, 2, 5, 8, 9, 10].into_iter().enumerate() {
        let prompt: Vec<u32> = (0..64)
            .map(|index| 1 + index as u32 + 97 * scenario as u32)
            .collect();
        let base = 6000 + 1000 * scenario as u64;
        let (rows_ref, tokens_ref) = stepping.seat_rows(0, &prompt, 12, base);
        stepping
            .adapter
            .release_seat(&stepping.seat(0))
            .expect("the reference seat released");
        let at = prompt.len() as u64;
        let (event, token, row) = stepping
            .seat_row(1, 0, &prompt, base + 100)
            .expect("the prompt on seat 1");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        assert!(row == rows_ref[0], "the prompt row on seat 1");
        assert_eq!(token, tokens_ref[0]);
        let run: Vec<u32> = tokens_ref[..rows_run].to_vec();
        let rows = stepping.verify(&[(1, at, run)]).expect("a verify pass");
        for (index, row) in rows.iter().enumerate() {
            assert!(
                *row == rows_ref[index + 1],
                "{rows_run} rows: verify row {index} is not the single step's row"
            );
        }
        // Keep fewer rows than were run where there are some to give back.
        let kept = if rows_run > 3 { rows_run as u64 - 3 } else { 1 };
        assert_eq!(stepping.commit(&[(1, kept)]).expect("a commit"), 1);
        for step in 0..2_u64 {
            let next = kept + step;
            let (event, token, row) = stepping
                .seat_row(
                    1,
                    at + next,
                    &[tokens_ref[next as usize]],
                    base + 200 + step,
                )
                .expect("a step after the commit");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            assert!(
                row == rows_ref[next as usize + 1],
                "{rows_run} rows, {kept} kept: the step {step} after the commit differs"
            );
            assert_eq!(token, tokens_ref[next as usize + 1]);
        }
        stepping
            .adapter
            .release_seat(&stepping.seat(1))
            .expect("released");
    }
    executor::reset();
}

/// **A prompt call's marked one-token chunk answers its seat's decode step, bit for bit** (ABI 65, the
/// ADR-0013 amendment of 2026-11-21; ADR-0062's row differential): seat 0's two decode steps ride group 31 calls
/// that write seat 1's prompt, one beside a chunk that decides nothing and one beside the prompt's deciding chunk, and
/// each rider's row is the row its seat's lone step answers; seat 1's prompt row is its lone prefill's. The host may
/// send such a call whatever the mixed-round declaration says, so a family holds it before any declaration. The Apple
/// GPU has one algorithm for a one-token row (a lone `step_from`, the delta rule's one per-token kernel), so it reads
/// nothing of the mark (the amendment's rule 1): this holds that its prompt road's one-token row is the decode step's.
///
/// **Mutation.** Run and answer a call's chunks in reverse order (`planned.reverse()` in the group 31 entry: each row's
/// bits stay, the rider's row comes first), run the rider at another position, or let the marked chunk read the prompt
/// chunk's rows: this fails.
fn run_a_marked_chunk_answers_its_decode_step(path: &std::path::Path) {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let mut stepping = Stepping::open_seated_cache(
        path,
        Seating::Bound {
            seats: 2,
            pool_positions: 1536,
        },
        false,
    );
    let prompt_a: Vec<u32> = (0..300).map(|index| 1 + index as u32).collect();
    let prompt_b: Vec<u32> = (0..200).map(|index| 500 + 3 * index as u32).collect();
    let (rows_a, tokens_a) = stepping.seat_rows(0, &prompt_a, 2, 8000);
    let (rows_b, _) = stepping.seat_rows(1, &prompt_b, 0, 8100);
    for slot in [0, 1] {
        stepping
            .adapter
            .release_seat(&stepping.seat(slot))
            .expect("the reference seat released");
    }
    let prompt = stepping
        .prefill_rows(&[(0, true, 0, prompt_a.clone())])
        .expect("seat 0's prompt");
    assert!(prompt[0] == rows_a[0], "seat 0's prompt row");
    let at = prompt_a.len() as u64;
    // the rider beside a chunk that decides nothing: its row is the call's one row
    let first = stepping
        .prefill_rows_marked(
            &[
                (1, false, 0, prompt_b[..128].to_vec()),
                (0, true, at, vec![tokens_a[0]]),
            ],
            &[],
            &[false, true],
        )
        .expect("a rider beside a chunk that decides nothing");
    assert_eq!(first.len(), 1, "one row: the rider's");
    assert!(
        first[0] == rows_a[1],
        "the rider's row is seat 0's first decode step"
    );
    // the rider beside the prompt's deciding chunk: the prompt row first, then the rider's (chunk order)
    let second = stepping
        .prefill_rows_marked(
            &[
                (1, true, 128, prompt_b[128..].to_vec()),
                (0, true, at + 1, vec![tokens_a[1]]),
            ],
            &[],
            &[false, true],
        )
        .expect("a rider beside a deciding chunk");
    assert_eq!(second.len(), 2, "the prompt's row and the rider's");
    assert!(second[0] == rows_b[0], "seat 1's prompt row beside a rider");
    assert!(
        second[1] == rows_a[2],
        "the rider's row is seat 0's second decode step"
    );
}

/// [`run_a_marked_chunk_answers_its_decode_step`] on the dense engine (Bielik 7B).
#[test]
#[ignore = "reads a 4.5 GB model file; run with --ignored"]
fn bielik_7b_a_marked_chunk_answers_its_decode_step() {
    run_a_marked_chunk_answers_its_decode_step(&bielik_7b());
}

/// [`run_a_marked_chunk_answers_its_decode_step`] on the hybrid engine (Qwen3.5 0.8B: the delta rule and the
/// recurrent state beside attention).
#[test]
#[ignore = "reads a model file; run with --ignored"]
fn qwen35_a_marked_chunk_answers_its_decode_step() {
    run_a_marked_chunk_answers_its_decode_step(&qwen35("Qwen3.5-0.8B-Q4_K_M.gguf"));
}

/// **A dense model's `prefill_rows` leaves each seat, and answers each deciding row, bit for bit as
/// its own `execute` prefill does** (ABI 30 group 31, ADR-0058 section 7): Bielik 7B, a prompt cut
/// in chunks on two seats at once (one chunk not deciding), a call whose chunks decide nothing (no row lent, as the host
/// sends one for every chunk of a prompt but its last), a greedy continuation after each, the refusals that leave every
/// seat where it was; and a seat's two chunks as one `prefill_chunk_run` word (ABI 72 group 48), its row the lone
/// prefill's, a run with a gap refused.
///
/// **Mutation.** Answer a non-deciding chunk's row, skip a chunk, run the chunks from the wrong
/// first position, take a refusal's seats as moved, refuse a call that lends no row (`with_out_rows` of an empty
/// list), or join a run's chunks off their own pass boundaries: this fails.
#[test]
#[ignore = "reads a 4.5 GB model file; run with --ignored"]
fn bielik_7b_prefill_rows_are_the_rows_the_lone_prefill_answers() {
    run_bielik_7b_prefill_rows_are_the_rows_the_lone_prefill_answers(false);
}

#[test]
#[ignore = "reads a 4.5 GB model file; run with --ignored"]
fn bielik_7b_fp8_prefill_rows_are_the_rows_the_lone_prefill_answers() {
    run_bielik_7b_prefill_rows_are_the_rows_the_lone_prefill_answers(true);
}

fn run_bielik_7b_prefill_rows_are_the_rows_the_lone_prefill_answers(fp8: bool) {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = bielik_7b();
    let mut stepping = Stepping::open_seated_cache(
        &path,
        Seating::Bound {
            seats: 3,
            pool_positions: 1536,
        },
        fp8,
    );
    let prompt_a: Vec<u32> = (0..300).map(|index| 1 + index as u32).collect();
    let prompt_b: Vec<u32> = (0..70).map(|index| 500 + 3 * index as u32).collect();
    let (rows_a, tokens_a) = stepping.seat_rows(0, &prompt_a, 4, 7000);
    let (rows_b, tokens_b) = stepping.seat_rows(1, &prompt_b, 4, 7100);
    for slot in [0, 1] {
        stepping
            .adapter
            .release_seat(&stepping.seat(slot))
            .expect("the reference seat released");
    }
    // A refusal moves nothing: a seat named twice, a position past what the seat holds, a token
    // outside the vocabulary, and a seat left in the call by a mismatched row count.
    for refused in [
        vec![
            (0_u32, true, 0_u64, prompt_b.clone()),
            (0, true, 0, prompt_b.clone()),
        ],
        vec![(0, true, 10, prompt_b.clone())],
        vec![(0, true, 0, vec![u32::MAX])],
    ] {
        assert!(stepping.prefill_rows(&refused).is_err(), "a refused call");
    }
    // Seat 0: 300 tokens in two chunks; seat 1: 70 in one; the first call carries seat 0's first
    // chunk (it decides nothing, so it owes no row) beside seat 1's deciding one.
    let first = stepping
        .prefill_rows(&[
            (0, false, 0, prompt_a[..128].to_vec()),
            (1, true, 0, prompt_b.clone()),
        ])
        .expect("a deciding chunk beside a chunk that does not");
    assert!(first[0] == rows_b[0], "seat 1's prompt row");
    let second = stepping
        .prefill_rows(&[(0, true, 128, prompt_a[128..].to_vec())])
        .expect("the last chunk of seat 0");
    assert!(second[0] == rows_a[0], "seat 0's prompt row");
    // **a call whose chunks decide nothing lends no row and runs** (the host sends one for every chunk of a prompt but
    // its last): seat 2 takes seat 0's prompt through one, then its last chunk, whose row is the lone prefill's
    let none = stepping
        .prefill_rows(&[(2, false, 0, prompt_a[..128].to_vec())])
        .expect("a call that decides nothing");
    assert!(none.is_empty(), "no row owed");
    let last = stepping
        .prefill_rows(&[(2, true, 128, prompt_a[128..].to_vec())])
        .expect("the last chunk of seat 2");
    assert!(
        last[0] == rows_a[0],
        "seat 2's prompt row after a call that decided nothing"
    );
    // **one word of seat 2's chunks** (ABI 72 group 48): released, seat 2 takes prompt A again as one run of its two
    // chunks, whose deciding row is the lone prefill's; a run with a gap between its chunks is refused, nothing moved
    stepping
        .adapter
        .release_seat(&stepping.seat(2))
        .expect("seat 2 released");
    assert!(
        stepping
            .prefill_chunk_run(
                2,
                &[
                    (0, prompt_a[..100].to_vec()),
                    (128, prompt_a[128..].to_vec())
                ]
            )
            .is_err(),
        "a run with a gap"
    );
    let (completed, run_row) = stepping
        .prefill_chunk_run(
            2,
            &[
                (0, prompt_a[..128].to_vec()),
                (128, prompt_a[128..].to_vec()),
            ],
        )
        .expect("the run of seat 2");
    assert_eq!(completed, 2, "both chunks written");
    assert!(run_row == rows_a[0], "seat 2's prompt row from one run");
    // submission intents rise within a call's domain (ADR-0036), so the two seats share one run
    for step in 0..4_usize {
        let (event, token, row) = stepping
            .seat_row(
                0,
                (prompt_a.len() + step) as u64,
                &[tokens_a[step]],
                7200 + 2 * step as u64,
            )
            .unwrap_or_else(|why| panic!("a step {step} on seat 0: {why:?}"));
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        assert!(row == rows_a[step + 1], "seat 0 step {step}");
        assert_eq!(token, tokens_a[step + 1]);
        let (event, token, row) = stepping
            .seat_row(
                1,
                (prompt_b.len() + step) as u64,
                &[tokens_b[step]],
                7201 + 2 * step as u64,
            )
            .expect("a step on seat 1");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        assert!(row == rows_b[step + 1], "seat 1 step {step}");
        assert_eq!(token, tokens_b[step + 1]);
    }
}

/// **Two seats of Bielik 7B through group 15 give, interleaved, the rows each gives alone, bit for
/// bit** (TF-P02-077 slice S2): prompt A (the frozen record's 512 tokens) and prompt B (300 others)
/// each run alone on seat 0 with four greedy continuations through `TFS2`, the seat truncated to
/// nothing after each; then A on seat 1 and B on seat 0, and their continuations as batched decodes
/// naming seat 1 before seat 0. Seat 1 reads other physical blocks of the pool than seat 0 did, so
/// a row that differed would be a mapping that leaked between seats.
///
/// The same load checks the other words: the framings a bound executable refuses, a batch that
/// names a seat twice or steps past its seat (refused before any seat moves), the shortfall a
/// reservation answers and the blocks a truncation gives back, the capacity and placement figures
/// against the pool cut for 1536 positions, the ledger the ABI admits, the device time of a seat's
/// last step and its reset at release, and the prefix words' misses.
///
/// **Mutation.** Read seat 0's block-table row for seat 1, send no row after a mapping, map a
/// batch's seats before admitting all of them, or answer a shortfall as granted: this fails.
#[test]
#[ignore = "reads a 4.5 GB model file; run with --ignored on the Apple GPU"]
fn bielik_7b_two_seats_give_the_rows_each_gives_alone() {
    run_two_seats_give_the_rows_each_gives_alone(&bielik_7b(), Some(FROZEN_7B), false);
}

#[test]
#[ignore = "reads a 4.5 GB model file; run with --ignored on the Apple GPU"]
fn bielik_7b_fp8_two_seats_give_the_rows_each_gives_alone() {
    run_two_seats_give_the_rows_each_gives_alone(&bielik_7b(), Some(FROZEN_7B), true);
}

#[test]
#[ignore = "reads a 6.7 GB model file; run with --ignored"]
fn bielik_11b_two_seats_give_the_rows_each_gives_alone() {
    run_two_seats_give_the_rows_each_gives_alone(&bielik_11b(), None, false);
}

#[test]
#[ignore = "reads a 6.7 GB model file; run with --ignored"]
fn bielik_11b_fp8_two_seats_give_the_rows_each_gives_alone() {
    run_two_seats_give_the_rows_each_gives_alone(&bielik_11b(), None, true);
}

/// Two seats of a dense model give the rows each gives alone; `frozen` is the model's recorded first token and
/// continuations where it has one (the 7B), checked on A alone.
fn run_two_seats_give_the_rows_each_gives_alone(
    path: &Path,
    frozen: Option<(u32, [u32; 4])>,
    fp8: bool,
) {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    // 1536 positions: 96 blocks of 16, room for both prompts and their continuations at once
    // (33 + 19 blocks) but not for two whole windows of 64.
    let mut stepping = Stepping::open_seated_cache(
        path,
        Seating::Bound {
            seats: 2,
            pool_positions: 1536,
        },
        fp8,
    );
    let prompt_a: Vec<u32> = (0..512).map(|index| 1 + index as u32).collect();
    let prompt_b: Vec<u32> = (0..300).map(|index| 1000 + (index * 37) % 30_000).collect();

    // **Alone, on seat 0**: A's tokens are the frozen record.
    let (rows_a, tokens_a) = stepping.seat_rows(0, &prompt_a, 4, 2000);
    if let Some(frozen) = frozen {
        assert_eq!(tokens_a[0], frozen.0, "A's first token");
        assert_eq!(tokens_a[1..], frozen.1, "A's four continuations");
    }
    // 516 positions are 33 blocks.
    assert_eq!(
        stepping
            .adapter
            .truncate_seat(&stepping.seat(0), 0)
            .expect("truncated"),
        33
    );
    let (rows_b, tokens_b) = stepping.seat_rows(0, &prompt_b, 4, 2100);
    stepping
        .adapter
        .truncate_seat(&stepping.seat(0), 0)
        .expect("truncated");

    // **The framings a bound executable refuses**, and none moves a seat: `TFS1`, and a seat
    // outside the workspace.
    assert!(stepping.step(0, &prompt_b, 2200).is_err(), "TFS1 answered");
    assert!(
        stepping.seat_row(2, 0, &prompt_b, 2201).is_err(),
        "seat 2 of 2 answered"
    );

    // **Interleaved**: A on seat 1, B on seat 0, then batched decodes naming seat 1 first.
    let (event, first_a, row) = stepping
        .seat_row(1, 0, &prompt_a, 2300)
        .expect("A's prompt on seat 1");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    assert!(row == rows_a[0], "A's prompt row on seat 1 differs");
    let (event, first_b, row) = stepping
        .seat_row(0, 0, &prompt_b, 2301)
        .expect("B's prompt on seat 0");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    assert!(row == rows_b[0], "B's prompt row on seat 0 differs");
    assert_eq!((first_a, first_b), (tokens_a[0], tokens_b[0]));

    // Refused before any seat moves: a batch naming seat 0 twice, and one stepping seat 1 past the
    // 512 positions it holds after a good step for seat 0.
    assert!(
        stepping
            .batched(&[(0, tokens_b[0], 300), (0, tokens_b[0], 300)])
            .is_err()
    );
    assert!(
        stepping
            .batched(&[(0, tokens_b[0], 300), (1, tokens_a[0], 600)])
            .is_err()
    );
    for step in 0..4 {
        let rows = stepping
            .batched(&[
                (1, tokens_a[step], (512 + step) as u64),
                (0, tokens_b[step], (300 + step) as u64),
            ])
            .expect("a batched decode");
        assert!(
            rows[0] == rows_a[step + 1],
            "A's row {step} differs on seat 1"
        );
        assert!(
            rows[1] == rows_b[step + 1],
            "B's row {step} differs on seat 0"
        );
    }

    // **Figures**: 96 blocks; seat 1 holds 33 (516 positions), seat 0 holds 19 (304).
    let (capacity, report) = stepping
        .adapter
        .get_seat_capacity(&stepping.seat(1))
        .expect("figures");
    report.admit().expect("a placement report the ABI admits");
    assert_eq!(
        (capacity.held_blocks, capacity.pool_blocks, report.free),
        (33, 96, 96 - 33 - 19)
    );
    // A model without a recurrent state names its prefix block (16 positions) whether or not a
    // tier holds one; no tier budget is set here.
    assert_eq!(capacity.prefix_block_positions, 16);
    assert!(capacity.prefix_bytes_per_block > 0);
    assert_eq!(capacity.parked_prefix_capacity, 0, "no prefix budget");
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: LOAD_ENVELOPE,
        device_incarnation: stepping.device.generation(),
        source_operation: source_context(4),
    };
    let workspace = stepping
        .adapter
        .get_workspace_capacity(stepping.workspace, &context)
        .expect("the workspace's capacity");
    assert_eq!(
        (
            workspace.served_window,
            workspace.seats,
            workspace.pool_blocks
        ),
        (1024, 2, 96)
    );
    // Every layer's keys and values for 96 blocks of 16 positions of the key-value row in f16.
    let ledger = stepping
        .adapter
        .get_placement_ledger(&stepping.seat(0))
        .expect("a ledger");
    ledger.admit(0).expect("a ledger the ABI admits");
    let shape = stepping.shape;
    // An FP8 cache holds a code a byte and a four-byte scale a head of 128 (Bielik 7B's) a position.
    let row_bytes = if fp8 {
        shape.kv_elements + shape.kv_elements / 128 * 4
    } else {
        shape.kv_elements * 2
    };
    assert_eq!(
        ledger.cache,
        shape.layers * 2 * 96 * 16 * row_bytes,
        "{} layers of {} key-value elements",
        shape.layers,
        shape.kv_elements
    );
    assert_eq!(ledger.consistent, 1, "{ledger:?}");

    // **A shortfall is an answer**: seat 0 asks for its whole window, 45 more blocks, and 44 are
    // free; once seat 1 gives back its 33 the promise is kept.
    let short = stepping
        .adapter
        .reserve_seat(&stepping.seat(0), 1024)
        .expect("an answer");
    assert_eq!(
        (short.granted, short.blocks_wanted, short.blocks_available),
        (0, 45, 44)
    );
    let occupancy = stepping
        .adapter
        .last_step_occupancy(&stepping.seat(1))
        .expect("a device time");
    assert!(occupancy > 0 && occupancy < u64::MAX, "{occupancy}");
    assert_eq!(
        stepping
            .adapter
            .truncate_seat(&stepping.seat(1), 0)
            .expect("truncated"),
        33
    );
    let granted = stepping
        .adapter
        .reserve_seat(&stepping.seat(0), 1024)
        .expect("an answer");
    assert_eq!(granted.granted, 1);
    stepping
        .adapter
        .release_seat(&stepping.seat(1))
        .expect("released");
    assert_eq!(
        stepping
            .adapter
            .last_step_occupancy(&stepping.seat(1))
            .expect("no step since the release"),
        u64::MAX
    );

    // **Every prefix word is a miss** until the host gives the prefix store a budget.
    let prefix = stepping.prefix(0);
    assert_eq!(stepping.adapter.park_prefix(&prefix).expect("a miss"), 0);
    assert_eq!(stepping.adapter.unpark_prefix(&prefix).expect("a miss"), 0);
    stepping
        .adapter
        .set_prefix_store_budget(&stepping.seat(0), 1 << 20)
        .expect("accepted");
    println!(
        "real_model bielik-7b two seats: A {:?} B {:?} occupancy_ns={occupancy} layers={} \
         kv_elements={} ledger={ledger:?}",
        tokens_a, tokens_b, shape.layers, shape.kv_elements
    );
    executor::reset();
}

/// **A shared prefix gives the rows a cold prefill gives, and the pool counts it once** (ABI 26
/// group 28, ADR-0052). Bielik 7B, three seats. Seat 0 prefills a 512-token prompt; its first 256
/// positions are published; seat 1 attaches them and prefills only the other 256 tokens, and every
/// row it answers (the prompt's last row and four continuations) is bit for bit seat 0's. The pool
/// holds the 16 shared blocks once; a write into a shared block, a partial cut of one, an attach
/// into a seat that holds blocks, a handle published twice and a foreign context's attach are each
/// refused or a miss, and giving everything back returns every block.
///
/// **Mutations.** Copy no mapping on an attach (the seat reads zeros), map the tail over the shared
/// blocks, skip the frozen guard, count a shared block per row, or ignore the scope: this fails.
#[test]
#[ignore = "reads the 4.5 GB Bielik 7B file; run with --ignored"]
fn bielik_7b_a_shared_prefix_gives_the_rows_a_cold_prefill_gives() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = bielik_7b();
    // 3072 positions: 192 blocks of 16, room for three 516-position seats with 16 shared.
    let mut stepping = Stepping::open_seated(
        &path,
        Seating::Bound {
            seats: 3,
            pool_positions: 3072,
        },
    );
    let prompt: Vec<u32> = (0..512).map(|index| 1 + index as u32).collect();
    let free = |stepping: &mut Stepping, slot: u32| {
        let (capacity, report) = stepping
            .adapter
            .get_seat_capacity(&stepping.seat(slot))
            .expect("figures");
        (capacity.held_blocks, report.free)
    };
    let owner = (23, 11);

    // **Cold, on seat 0**: the reference rows.
    let (cold, cold_tokens) = stepping.seat_rows(0, &prompt, 4, 3000);
    assert_eq!(free(&mut stepping, 0), (33, 192 - 33));

    // **Published and attached.** The handle is the first 256 positions (16 blocks).
    let share = stepping.share(0, 7, 256, PrefixShareRepr::SCOPE_CONTEXT, owner);
    assert_eq!(
        stepping.adapter.publish_prefix(&share).expect("published"),
        1
    );
    assert!(
        stepping.adapter.publish_prefix(&share).is_err(),
        "a handle the host already published"
    );
    // A count that is not whole blocks, and one past what the seat holds, are misses.
    let odd = stepping.share(0, 8, 250, PrefixShareRepr::SCOPE_CONTEXT, owner);
    assert_eq!(stepping.adapter.publish_prefix(&odd).expect("a miss"), 0);
    let long = stepping.share(0, 9, 1024, PrefixShareRepr::SCOPE_CONTEXT, owner);
    assert_eq!(stepping.adapter.publish_prefix(&long).expect("a miss"), 0);

    // A foreign context's attach learns nothing an absent handle would not tell it.
    let foreign = stepping.share(1, 7, 256, PrefixShareRepr::SCOPE_CONTEXT, (23, 12));
    assert_eq!(stepping.adapter.attach_prefix(&foreign).expect("a miss"), 0);
    let other_tenant = stepping.share(1, 7, 256, PrefixShareRepr::SCOPE_TENANT, (24, 11));
    assert_eq!(
        stepping
            .adapter
            .attach_prefix(&other_tenant)
            .expect("a miss"),
        0
    );
    let unknown = stepping.share(1, 99, 256, PrefixShareRepr::SCOPE_CONTEXT, owner);
    assert_eq!(stepping.adapter.attach_prefix(&unknown).expect("a miss"), 0);
    // Past the handle's positions: a miss as well.
    let past = stepping.share(1, 7, 272, PrefixShareRepr::SCOPE_CONTEXT, owner);
    assert_eq!(stepping.adapter.attach_prefix(&past).expect("a miss"), 0);
    assert_eq!(
        free(&mut stepping, 1),
        (0, 192 - 33),
        "a miss moves nothing"
    );

    let attach = stepping.share(1, 7, 256, PrefixShareRepr::SCOPE_CONTEXT, owner);
    assert_eq!(
        stepping.adapter.attach_prefix(&attach).expect("attached"),
        256
    );
    // The 16 shared blocks cost nothing: seat 1 stands at 256 and the pool lost no block.
    assert_eq!(free(&mut stepping, 1), (16, 192 - 33));
    // A seat that holds blocks takes no attach.
    assert!(stepping.adapter.attach_prefix(&attach).is_err());

    // **Seat 1 prefills only the other 256 tokens**, then continues: every row is seat 0's.
    let (event, token, row) = stepping
        .seat_row(1, 256, &prompt[256..], 3100)
        .expect("the rest of the prompt");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    assert!(
        row == cold[0],
        "the prompt's last row differs after an attach"
    );
    assert_eq!(token, cold_tokens[0]);
    let mut next = token;
    for step in 0..4 {
        let (event, token, row) = stepping
            .seat_row(1, (512 + step) as u64, &[next], 3200 + step as u64)
            .expect("a continuation");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        assert!(row == cold[step + 1], "continuation {step} differs");
        next = token;
    }
    // 516 positions on each seat is 33 blocks, 16 of them one set of blocks: 50 distinct blocks.
    assert_eq!(free(&mut stepping, 1), (33, 192 - 50));

    // **A shared block is never written**: a pass from inside the frozen 256, on either seat.
    assert!(stepping.seat_row(1, 0, &prompt[..32], 3300).is_err());
    assert!(stepping.seat_row(0, 128, &prompt[128..160], 3301).is_err());
    assert_eq!(
        free(&mut stepping, 1),
        (33, 192 - 50),
        "a refusal moves nothing"
    );
    // A cut that keeps part of a frozen block is refused; one at the boundary is not.
    assert!(
        stepping
            .adapter
            .truncate_seat(&stepping.seat(1), 250)
            .is_err()
    );

    // **A third seat attaches too**, and the pool still counts the 16 blocks once.
    let third = stepping.share(2, 7, 256, PrefixShareRepr::SCOPE_CONTEXT, owner);
    assert_eq!(
        stepping.adapter.attach_prefix(&third).expect("attached"),
        256
    );
    assert_eq!(free(&mut stepping, 2), (16, 192 - 50));

    // **What a drop and a cut would free**: while seats map the blocks, the handle frees none.
    // A holding read and a drop name no positions.
    let share = stepping.share(0, 7, 0, PrefixShareRepr::SCOPE_CONTEXT, owner);
    let holding = stepping.adapter.get_prefix_holding(&share).expect("a read");
    assert_eq!(holding.handle_freeable, 0);
    assert_eq!(
        holding.seat_freeable, 17,
        "seat 0's own blocks, not the shared 16"
    );

    // **Everything given back returns every block**: the seats first, the handle last.
    for slot in 0..3 {
        stepping
            .adapter
            .release_seat(&stepping.seat(slot))
            .expect("released");
    }
    let holding = stepping.adapter.get_prefix_holding(&share).expect("a read");
    assert_eq!(
        holding.handle_freeable, 16,
        "only the handle holds them now"
    );
    assert_eq!(free(&mut stepping, 0), (0, 192 - 16));
    assert_eq!(stepping.adapter.drop_prefix(&share).expect("dropped"), 1);
    assert_eq!(stepping.adapter.drop_prefix(&share).expect("gone"), 0);
    assert_eq!(free(&mut stepping, 0), (0, 192));
    println!("real_model bielik-7b shared prefix: tokens {cold_tokens:?}");
    executor::reset();
}

/// **A snapshot of a hybrid seat gives the rows a cold prefill gives** (ABI 27 group 29,
/// ADR-0053). Qwen3.5 0.8B and 4B, three seats. Seat 0 prefills 256 tokens, publishes them with a
/// snapshot page of its recurrent state, prefills the other 256 and continues five steps; seat 1
/// attaches the handle and prefills only the other 256: its prompt row and five continuations are
/// bit for bit seat 0's, and so are those of seat 2, which attaches the same page after it, and of
/// seat 1 again after a cut to nothing and a second attach. The store counts its pages against the
/// budget, a snapshot is valid at one position only, a write under the frozen blocks is refused
/// with the state untouched, and giving everything back returns every block and every page.
///
/// **Mutations.** Attach the blocks and leave the state cleared (the seat reads the state of
/// position zero), copy the page of another position, take the page after the seat moved on, skip
/// the frozen guard on a restart at zero, or let a shorter attach through: this fails.
#[test]
#[ignore = "reads the 0.5 GB and 2.7 GB Qwen3.5 files; run with --ignored"]
fn qwen35_a_snapshot_gives_the_rows_a_cold_prefill_gives() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for name in ["Qwen3.5-0.8B-Q4_K_M.gguf", "Qwen3.5-4B-Q4_K_M.gguf"] {
        executor::reset();
        let mut stepping = Stepping::open_seated(
            &qwen35(name),
            Seating::Bound {
                seats: 3,
                pool_positions: 2048,
            },
        );
        let prompt: Vec<u32> = (0..512).map(|index| 1 + index as u32).collect();
        let owner = (23, 11);
        let scope = PrefixShareRepr::SCOPE_CONTEXT;
        let pool = stepping
            .adapter
            .get_seat_capacity(&stepping.seat(0))
            .expect("figures")
            .1
            .free;
        let free = |stepping: &mut Stepping, slot: u32| {
            let (capacity, report) = stepping
                .adapter
                .get_seat_capacity(&stepping.seat(slot))
                .expect("figures");
            (capacity.held_blocks, report.free)
        };
        let store_of = |stepping: &mut Stepping| {
            stepping
                .adapter
                .get_snapshot_store(&stepping.seat(0))
                .expect("the store")
        };

        // **The store**: one page costs every recurrent layer's state and window; nothing fits
        // before the host sets a budget.
        let store = store_of(&mut stepping);
        assert!(
            store.page_bytes > 0 && store.pages == 0 && store.held == 0,
            "{store:?}"
        );
        assert_eq!(store.grid_positions, 16);
        assert_eq!(store.residence, SnapshotStoreRepr::RESIDENCE_HOST);
        let page = store.page_bytes;

        // **Cold on seat 0**, in the host's chunks of 256: the reference rows.
        let step = |stepping: &mut Stepping, slot: u32, first: u64, tokens: &[u32], intent: u64| {
            let (event, token, row) = stepping
                .seat_row(slot, first, tokens, intent)
                .expect("a step");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            (token, row)
        };
        step(&mut stepping, 0, 0, &prompt[..256], 3000);
        let share = stepping.share(0, 7, 256, scope, owner);
        assert_eq!(
            stepping.adapter.publish_prefix(&share).expect("a miss"),
            0,
            "no budget, no snapshot"
        );
        stepping
            .adapter
            .set_snapshot_budget(&stepping.seat(0), 2 * page + 1)
            .expect("a budget of two pages");
        let store = store_of(&mut stepping);
        assert_eq!((store.pages, store.held), (2, 0));

        // Not whole blocks, and not where the seat stands: misses that move nothing.
        let odd = stepping.share(0, 8, 250, scope, owner);
        assert_eq!(stepping.adapter.publish_prefix(&odd).expect("a miss"), 0);
        let behind = stepping.share(0, 8, 128, scope, owner);
        assert_eq!(
            stepping.adapter.publish_prefix(&behind).expect("a miss"),
            0,
            "a recurrent seat is published where it stands, not behind"
        );
        assert_eq!(free(&mut stepping, 0), (16, pool - 16));
        assert_eq!(
            stepping.adapter.publish_prefix(&share).expect("published"),
            1
        );
        assert!(
            stepping.adapter.publish_prefix(&share).is_err(),
            "published twice"
        );
        // The budget holds two pages: a second handle fits, a third is a miss, a drop frees one.
        let second = stepping.share(0, 8, 256, scope, owner);
        assert_eq!(
            stepping.adapter.publish_prefix(&second).expect("published"),
            1
        );
        let third = stepping.share(0, 9, 256, scope, owner);
        assert_eq!(
            stepping.adapter.publish_prefix(&third).expect("a miss"),
            0,
            "the store is full"
        );
        assert_eq!(store_of(&mut stepping).held, 2);
        assert!(
            stepping
                .adapter
                .set_snapshot_budget(&stepping.seat(0), 0)
                .is_err(),
            "busy while a snapshot is held"
        );
        // A drop names no positions.
        let drop_second = stepping.share(0, 8, 0, scope, owner);
        assert_eq!(
            stepping.adapter.drop_prefix(&drop_second).expect("dropped"),
            1
        );
        assert_eq!(store_of(&mut stepping).held, 1);

        // Seat 0 goes on: the rest of the prompt and five steps.
        let (cold_token, cold_row) = step(&mut stepping, 0, 256, &prompt[256..], 3001);
        let mut cold = vec![(cold_token, cold_row)];
        let mut next = cold_token;
        for index in 0..5 {
            let (token, row) = step(&mut stepping, 0, 512 + index, &[next], 3010 + index);
            cold.push((token, row));
            next = token;
        }

        // **A snapshot is valid at one position**: a shorter attach, a longer one, a foreign
        // context's, another tenant's and an unknown handle's are each a miss that moves nothing.
        let shorter = stepping.share(1, 7, 240, scope, owner);
        assert_eq!(stepping.adapter.attach_prefix(&shorter).expect("a miss"), 0);
        let longer = stepping.share(1, 7, 272, scope, owner);
        assert_eq!(stepping.adapter.attach_prefix(&longer).expect("a miss"), 0);
        let foreign = stepping.share(1, 7, 256, scope, (23, 12));
        assert_eq!(stepping.adapter.attach_prefix(&foreign).expect("a miss"), 0);
        let tenant = stepping.share(1, 7, 256, PrefixShareRepr::SCOPE_TENANT, (24, 11));
        assert_eq!(stepping.adapter.attach_prefix(&tenant).expect("a miss"), 0);
        let unknown = stepping.share(1, 99, 256, scope, owner);
        assert_eq!(stepping.adapter.attach_prefix(&unknown).expect("a miss"), 0);
        assert_eq!(free(&mut stepping, 1).0, 0, "a miss moves nothing");

        // **Seats 1 and 2 attach the same page and answer seat 0's rows.**
        let rows_after = |stepping: &mut Stepping, slot: u32, base: u64| {
            let attach = stepping.share(slot, 7, 256, scope, owner);
            assert_eq!(
                stepping.adapter.attach_prefix(&attach).expect("attached"),
                256
            );
            assert_eq!(free(stepping, slot).0, 16);
            let (token, row) = step(stepping, slot, 256, &prompt[256..], base);
            assert!(
                row == cold[0].1,
                "slot {slot}: the prompt's last row differs"
            );
            assert_eq!(token, cold[0].0);
            let mut next = token;
            for index in 0..5 {
                let (token, row) = step(stepping, slot, 512 + index, &[next], base + 10 + index);
                assert!(
                    row == cold[1 + index as usize].1,
                    "slot {slot}: continuation {index} differs"
                );
                next = token;
            }
        };
        rows_after(&mut stepping, 1, 3100);
        rows_after(&mut stepping, 2, 3200);

        // **A write under the frozen blocks is refused with the state untouched**: a restart at
        // zero over the attached prefix, on either seat, and the next step is still seat 0's.
        assert!(stepping.seat_row(1, 0, &prompt[..32], 3300).is_err());
        assert!(stepping.seat_row(0, 0, &prompt[..32], 3301).is_err());
        let (token, row) = step(&mut stepping, 1, 517, &[next], 3302);
        let (cold_next, cold_next_row) = step(&mut stepping, 0, 517, &[next], 3303);
        assert!(
            row == cold_next_row && token == cold_next,
            "a refused restart moved the state"
        );

        // **A cut to nothing and a second attach** give the rows again: the page was copied, not
        // consumed.
        assert!(
            stepping.adapter.truncate_seat(&stepping.seat(1), 0).is_ok(),
            "a cut to nothing un-freezes the seat"
        );
        assert_eq!(free(&mut stepping, 1).0, 0);
        rows_after(&mut stepping, 1, 3400);

        // **Everything given back returns every block and every page.**
        for slot in 0..3 {
            stepping
                .adapter
                .release_seat(&stepping.seat(slot))
                .expect("released");
        }
        assert_eq!(free(&mut stepping, 0), (0, pool - 16));
        let drop_first = stepping.share(0, 7, 0, scope, owner);
        assert_eq!(
            stepping.adapter.drop_prefix(&drop_first).expect("dropped"),
            1
        );
        assert_eq!(free(&mut stepping, 0), (0, pool));
        assert_eq!(store_of(&mut stepping).held, 0);
        stepping
            .adapter
            .set_snapshot_budget(&stepping.seat(0), 0)
            .expect("an empty store takes a new budget");
        println!(
            "real_model {name} snapshot: page {page} bytes, tokens {:?}",
            cold.iter().map(|row| row.0).collect::<Vec<_>>()
        );
        executor::reset();
    }
}

/// **One window of a group 30 word.**
fn transfer_window(share: PrefixShareRepr, offset: u64, image_bytes: u64) -> PrefixTransferRepr {
    PrefixTransferRepr {
        struct_size: std::mem::size_of::<PrefixTransferRepr>(),
        share,
        offset,
        image_bytes,
    }
}

/// **A handle's whole image through the word**, in windows of `window` bytes: a query, then the
/// reads. `None` for a miss (the query answered 0).
fn export_image(stepping: &mut Stepping, share: PrefixShareRepr, window: usize) -> Option<Vec<u8>> {
    let length = stepping
        .adapter
        .export_prefix(&transfer_window(share, 0, 0), &mut [])
        .expect("a query");
    if length == 0 {
        return None;
    }
    let mut image = vec![0_u8; usize::try_from(length).expect("a length")];
    let mut offset = 0;
    while offset < image.len() {
        let end = (offset + window).min(image.len());
        let answered = stepping
            .adapter
            .export_prefix(
                &transfer_window(share, offset as u64, length),
                &mut image[offset..end],
            )
            .expect("a window");
        assert_eq!(answered, length, "a window of a staged image");
        offset = end;
    }
    Some(image)
}

/// **An image through the word**, in windows of `window` bytes into the empty seat the share
/// names: the answer of the completing window (0 on a miss, the positions on a hit).
fn import_image(
    stepping: &mut Stepping,
    share: PrefixShareRepr,
    image: &[u8],
    window: usize,
) -> PluginResult<u64> {
    let mut offset = 0;
    let mut answer = 0;
    while offset < image.len() {
        let end = (offset + window).min(image.len());
        answer = stepping.adapter.import_prefix(
            &transfer_window(share, offset as u64, image.len() as u64),
            &image[offset..end],
        )?;
        if end < image.len() {
            assert_eq!(answer, 0, "a window before the last answers 0");
        }
        offset = end;
    }
    Ok(answer)
}

/// **A prefix image leaves the pool and comes back as the rows a cold prefill gives** (ABI 28 group
/// 30, ADR-0054), for the dense engine (`hybrid == false`) and the hybrid engine (a snapshot page
/// beside the blocks). Three seats. Seat 0 prefills 256 tokens, publishes them, prefills the other
/// 256 and continues five steps (the cold rows). The handle is exported, in windows of two sizes
/// that give the same bytes, and dropped, and seat 0 given back. Seat 1 imports the image and
/// prefills only the other 256: its prompt row and five continuations are seat 0's. The seat is
/// published again, seat 2 attaches that handle and answers seat 0's rows too, and the republished
/// handle exports the very bytes the first one did. A foreign scope, a position that is not the
/// handle's, a dropped handle are misses (nothing is staged: a read needs no query before it); a header that is not this
/// model's layout (another engine, positions, state size, layer count) and a wrong image length are
/// misses that leave the seat empty; a window out of order and an import into a seat that holds
/// blocks are refused; giving everything back returns every block.
///
/// **Mutations.** Skip the page on an import, write the keys over the values, map no blocks for
/// the seat, accept any header, let a read answer another handle's image, or leave the
/// imported blocks frozen: this fails.
fn run_transfer_cycle(
    path: &std::path::Path,
    hybrid: bool,
    name: &str,
    plan: &[PrecisionRoleRepr],
) {
    let mut stepping = Stepping::open_seated_planned(
        path,
        Seating::Bound {
            seats: 3,
            pool_positions: 2048,
        },
        plan,
    );
    let prompt: Vec<u32> = (0..512).map(|index| 1 + index as u32).collect();
    let owner = (23, 11);
    let scope = PrefixShareRepr::SCOPE_CONTEXT;
    let pool = stepping
        .adapter
        .get_seat_capacity(&stepping.seat(0))
        .expect("figures")
        .1
        .free;
    let free = |stepping: &mut Stepping, slot: u32| {
        let (capacity, report) = stepping
            .adapter
            .get_seat_capacity(&stepping.seat(slot))
            .expect("figures");
        (capacity.held_blocks, report.free)
    };
    let step = |stepping: &mut Stepping, slot: u32, first: u64, tokens: &[u32], intent: u64| {
        let (event, token, row) = stepping
            .seat_row(slot, first, tokens, intent)
            .expect("a step");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        (token, row)
    };
    let page = if hybrid {
        let page = stepping_page(&mut stepping);
        stepping
            .adapter
            .set_snapshot_budget(&stepping.seat(0), 4 * page)
            .expect("a budget of four pages");
        page
    } else {
        0
    };

    // **Cold on seat 0**, published at 256: the reference rows.
    step(&mut stepping, 0, 0, &prompt[..256], 3000);
    let original = stepping.share(0, 7, 256, scope, owner);
    assert_eq!(
        stepping
            .adapter
            .publish_prefix(&original)
            .expect("published"),
        1
    );
    let (cold_token, cold_row) = step(&mut stepping, 0, 256, &prompt[256..], 3001);
    let mut cold = vec![(cold_token, cold_row)];
    let mut next = cold_token;
    for index in 0..5 {
        let (token, row) = step(&mut stepping, 0, 512 + index, &[next], 3010 + index);
        cold.push((token, row));
        next = token;
    }

    // **The export**: a header naming this engine and the positions, then the blocks (and the
    // page). Two window sizes read the same bytes.
    let image = export_image(&mut stepping, original, 1 << 20).expect("an image");
    assert_eq!(
        export_image(&mut stepping, original, 777).expect("an image"),
        image,
        "windows do not change the bytes"
    );
    assert_eq!(&image[..8], b"TFPXFER1");
    let engine = u32::from_le_bytes(image[12..16].try_into().expect("four bytes"));
    assert_eq!(
        engine,
        if hybrid {
            tenta_pool_runtime::transfer::ENGINE_MIXED
        } else {
            tenta_pool_runtime::transfer::ENGINE_DENSE
        }
    );
    assert_eq!(
        u64::from_le_bytes(image[16..24].try_into().expect("eight")),
        256
    );
    let state_bytes = u64::from_le_bytes(image[40..48].try_into().expect("eight"));
    assert_eq!(state_bytes, page, "a hybrid image carries exactly one page");
    let layers = u64::from(u32::from_le_bytes(image[56..60].try_into().expect("four")));
    let key_block = u64::from(u32::from_le_bytes(image[48..52].try_into().expect("four")));
    let value_block = u64::from(u32::from_le_bytes(image[52..56].try_into().expect("four")));
    assert_eq!(
        image.len() as u64,
        64 + layers * 16 * (key_block + value_block) + page,
        "header, keys and values of every layer's 16 blocks, then the page"
    );

    // **Misses move nothing**: a foreign context, another tenant, positions that are not the
    // handle's, a handle never published. Nothing is staged (a read below needs no query).
    for share in [
        stepping.share(0, 7, 256, scope, (23, 12)),
        stepping.share(0, 7, 256, PrefixShareRepr::SCOPE_TENANT, (24, 11)),
        stepping.share(0, 7, 240, scope, owner),
        stepping.share(0, 99, 256, scope, owner),
    ] {
        assert!(export_image(&mut stepping, share, 1 << 20).is_none());
    }
    // **Nothing is staged** (ADR-0069 A5): a read needs no query before it and answers its window from the handle
    // itself, whatever missed before it; a handle never published answers nothing
    let mut window = [0_u8; 64];
    let other = stepping.share(0, 99, 256, scope, owner);
    assert_eq!(
        stepping
            .adapter
            .export_prefix(&transfer_window(other, 0, image.len() as u64), &mut window)
            .expect("a read"),
        0,
        "a handle never published"
    );
    assert_eq!(
        stepping
            .adapter
            .export_prefix(
                &transfer_window(original, 0, image.len() as u64),
                &mut window
            )
            .expect("a read"),
        image.len() as u64
    );
    assert_eq!(&window[..], &image[..64]);
    assert_eq!(free(&mut stepping, 1), (0, pool - 33));

    // **The handle goes, and so does seat 0**: the image is all that is left of the prefix.
    assert_eq!(
        stepping
            .adapter
            .drop_prefix(&stepping.share(0, 7, 0, scope, owner))
            .expect("dropped"),
        1
    );
    assert!(
        export_image(&mut stepping, original, 1 << 20).is_none(),
        "a dropped handle has no image"
    );
    stepping
        .adapter
        .release_seat(&stepping.seat(0))
        .expect("released");
    assert_eq!(free(&mut stepping, 1), (0, pool));
    // **The blocks it held are overwritten**: the pool hands out its lowest blocks first, so a
    // different prompt on seat 2 lands on the very blocks the prefix had, and only an import that
    // writes every byte brings the prefix back.
    let other_prompt: Vec<u32> = (0..256).map(|index| 2000 + index as u32).collect();
    step(&mut stepping, 2, 0, &other_prompt, 3050);
    stepping
        .adapter
        .release_seat(&stepping.seat(2))
        .expect("released");
    assert_eq!(free(&mut stepping, 1), (0, pool));

    // **A header that is not this model's layout, a wrong length, a window out of order and a seat
    // that holds blocks**: each leaves the seat empty and the pool whole.
    let into = stepping.share(1, 8, 256, scope, owner);
    for (at, what) in [
        (12, "engine"),
        (16, "positions"),
        (40, "state bytes"),
        (56, "layers"),
    ] {
        let mut foreign = image.clone();
        foreign[at] ^= 1;
        assert_eq!(
            import_image(&mut stepping, into, &foreign, 1 << 20).expect("a miss"),
            0,
            "{what}"
        );
        assert_eq!(free(&mut stepping, 1), (0, pool), "{what} moved something");
    }
    assert_eq!(
        import_image(&mut stepping, into, &image[..image.len() - 1], 1 << 20).expect("a miss"),
        0,
        "an image a byte short"
    );
    let mut longer = image.clone();
    longer.push(0);
    assert_eq!(
        import_image(&mut stepping, into, &longer, 1 << 20).expect("a miss"),
        0,
        "an image a byte long"
    );
    assert_eq!(free(&mut stepping, 1), (0, pool));
    assert!(
        stepping
            .adapter
            .import_prefix(
                &transfer_window(into, 4096, image.len() as u64),
                &image[4096..8192],
            )
            .is_err(),
        "a first window that does not start at zero"
    );
    stepping
        .adapter
        .import_prefix(
            &transfer_window(into, 0, image.len() as u64),
            &image[..4096],
        )
        .expect("a first window");
    assert!(
        stepping
            .adapter
            .import_prefix(
                &transfer_window(into, 8192, image.len() as u64),
                &image[8192..12288],
            )
            .is_err(),
        "a window that skips bytes"
    );

    // **The import**: the seat stands at 256 on blocks of its own, and prefills only the rest.
    assert_eq!(
        import_image(&mut stepping, into, &image, 3 << 20).expect("imported"),
        256
    );
    assert_eq!(
        free(&mut stepping, 1),
        (16, pool - 16),
        "an import spends the blocks an attach shares"
    );
    assert!(
        import_image(&mut stepping, into, &image, 1 << 20).is_err(),
        "a seat that holds blocks takes no image"
    );
    // The imported blocks are the seat's own: a published handle is taken from them again, here
    // before the seat moves, so a hybrid seat stands exactly where its page was taken.
    let again = stepping.share(1, 9, 256, scope, owner);
    assert_eq!(
        stepping.adapter.publish_prefix(&again).expect("published"),
        1
    );
    assert_eq!(
        export_image(&mut stepping, again, 1 << 20).expect("an image"),
        image,
        "an imported prefix exports the bytes it was imported from"
    );
    let (token, row) = step(&mut stepping, 1, 256, &prompt[256..], 3100);
    assert!(
        row == cold[0].1,
        "the prompt's last row differs after an import"
    );
    assert_eq!(token, cold[0].0);
    let mut next = token;
    for index in 0..5 {
        let (token, row) = step(&mut stepping, 1, 512 + index, &[next], 3110 + index);
        assert!(
            row == cold[1 + index as usize].1,
            "continuation {index} differs after an import"
        );
        next = token;
    }

    // **A third seat attaches the republished handle** and answers the same rows.
    let attach = stepping.share(2, 9, 256, scope, owner);
    assert_eq!(
        stepping.adapter.attach_prefix(&attach).expect("attached"),
        256
    );
    let (token, row) = step(&mut stepping, 2, 256, &prompt[256..], 3200);
    assert!(
        row == cold[0].1,
        "the prompt's last row differs after an attach"
    );
    assert_eq!(token, cold[0].0);

    // **Everything given back returns every block and every page.**
    for slot in 0..3 {
        stepping
            .adapter
            .release_seat(&stepping.seat(slot))
            .expect("released");
    }
    assert_eq!(
        stepping
            .adapter
            .drop_prefix(&stepping.share(0, 9, 0, scope, owner))
            .expect("dropped"),
        1
    );
    assert_eq!(free(&mut stepping, 0), (0, pool));
    if hybrid {
        assert_eq!(
            stepping
                .adapter
                .get_snapshot_store(&stepping.seat(0))
                .expect("the store")
                .held,
            0
        );
    }
    println!(
        "real_model {name} transfer: image {} bytes (page {page}), tokens {:?}",
        image.len(),
        cold.iter().map(|row| row.0).collect::<Vec<_>>()
    );
}

/// **One window of a group 43 word** for `slot`'s positions `[start, start + len)`.
fn seat_image_window(
    stepping: &Stepping,
    slot: u32,
    (start, len): (u64, u64),
    offset: u64,
    image_bytes: u64,
) -> tenta_device::plugin::repr::SeatImageRepr {
    tenta_device::plugin::repr::SeatImageRepr {
        struct_size: std::mem::size_of::<tenta_device::plugin::repr::SeatImageRepr>(),
        seat: stepping.seat(slot),
        start,
        len,
        offset,
        image_bytes,
        flags: 0,
        reserved: 0,
    }
}

/// **A seat's image of `range` through the word**, in windows of `window` bytes: a query, then the
/// reads. `None` for a miss (the query answered 0).
fn export_seat_image(
    stepping: &mut Stepping,
    slot: u32,
    range: (u64, u64),
    window: usize,
) -> Option<Vec<u8>> {
    let length = stepping
        .adapter
        .export_seat(&seat_image_window(stepping, slot, range, 0, 0), &mut [])
        .expect("a query");
    if length == 0 {
        return None;
    }
    let mut image = vec![0_u8; usize::try_from(length).expect("a length")];
    let mut offset = 0;
    while offset < image.len() {
        let end = (offset + window).min(image.len());
        let answered = stepping
            .adapter
            .export_seat(
                &seat_image_window(stepping, slot, range, offset as u64, length),
                &mut image[offset..end],
            )
            .expect("a window");
        assert_eq!(answered, length, "a window of the seat's image");
        offset = end;
    }
    Some(image)
}

/// **An image through the word**, in windows of `window` bytes into `slot` at `range`: the answer
/// of the completing window. Every window before it answers nothing.
fn import_seat_image(
    stepping: &mut Stepping,
    slot: u32,
    range: (u64, u64),
    image: &[u8],
    window: usize,
) -> PluginResult<tenta_device::plugin::repr::SeatImageAnswerRepr> {
    let nothing = tenta_device::plugin::repr::SeatImageAnswerRepr::nothing();
    let mut offset = 0;
    let mut answer = nothing;
    while offset < image.len() {
        let end = (offset + window).min(image.len());
        answer = stepping.adapter.import_seat(
            &seat_image_window(stepping, slot, range, offset as u64, image.len() as u64),
            &image[offset..end],
        )?;
        if end < image.len() {
            assert_eq!(answer, nothing, "a window before the last answers nothing");
        }
        offset = end;
    }
    Ok(answer)
}

/// **An import that misses says why in the device's record** (group 39; 2026-11-19): the host reads it right after
/// the word, keeps a tier entry whose import missed only for want of room and forgets one that can never land. Three
/// seats over a pool of exactly two prefixes: seat 0 writes 256 positions, publishes and exports them; seat 1 fills
/// the rest of the pool; the image imported into seat 2 misses for room and the record is `MEMORY` with the room
/// sentence the host's `import_miss_was_for_room` reads (`the import waits: .. bytes_short=N`). Seat 1 gives its
/// blocks back, and an image whose header is another engine's misses with `OTHER` and its own sentence. Then the
/// image lands, and a word that succeeds leaves the last record as it was read.
///
/// **Mutation.** Answer a miss without a record (as before): the room case reads an older word's record, or none.
fn run_an_import_that_misses_says_why(path: &std::path::Path, hybrid: bool) {
    use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let mut stepping = Stepping::open_seated(
        path,
        Seating::Bound {
            seats: 3,
            pool_positions: 512,
        },
    );
    if hybrid {
        let page = stepping_page(&mut stepping);
        stepping
            .adapter
            .set_snapshot_budget(&stepping.seat(0), 4 * page)
            .expect("a budget of four pages");
    }
    let step = |stepping: &mut Stepping, slot: u32, tokens: &[u32], intent: u64| {
        let (event, _, _) = stepping.seat_row(slot, 0, tokens, intent).expect("a step");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
    };
    let prompt: Vec<u32> = (0..256).map(|index| 1 + index as u32).collect();
    let other: Vec<u32> = (0..256).map(|index| 2000 + index as u32).collect();
    let (owner, scope) = ((23, 11), PrefixShareRepr::SCOPE_CONTEXT);
    step(&mut stepping, 0, &prompt, 4000);
    let original = stepping.share(0, 7, 256, scope, owner);
    assert_eq!(
        stepping
            .adapter
            .publish_prefix(&original)
            .expect("published"),
        1
    );
    let image = export_image(&mut stepping, original, 1 << 20).expect("an image");
    step(&mut stepping, 1, &other, 4001);
    let free = stepping
        .adapter
        .get_seat_capacity(&stepping.seat(2))
        .expect("figures")
        .1
        .free;
    assert!(
        free < 16,
        "the pool has no room for the image's 16 blocks ({free} free)"
    );
    let record = || {
        let reason = crate::reason::of_the_open_device();
        (
            reason.code,
            String::from_utf8_lossy(&reason.detail[..reason.detail_len as usize]).into_owned(),
        )
    };
    // for want of room
    let into = stepping.share(2, 8, 256, scope, owner);
    assert_eq!(
        import_image(&mut stepping, into, &image, 1 << 20).expect("a miss"),
        0
    );
    let (code, detail) = record();
    assert_eq!(code, Reason::MEMORY, "{detail}");
    assert!(
        detail.starts_with(&format!(
            "the import waits: the pool cannot give the image's 16 blocks now ({free} free) bytes_short="
        )),
        "{detail}"
    );
    let short: u64 = detail
        .rsplit("bytes_short=")
        .next()
        .and_then(|figure| figure.parse().ok())
        .expect("the bytes short");
    assert!(short > 0 && short <= image.len() as u64, "{detail}");
    // for a reason no room cures: seat 1 gives its blocks back, and the header is another engine's
    stepping
        .adapter
        .release_seat(&stepping.seat(1))
        .expect("released");
    let mut foreign = image.clone();
    foreign[12] ^= 1;
    assert_eq!(
        import_image(&mut stepping, into, &foreign, 1 << 20).expect("a miss"),
        0
    );
    assert_eq!(
        record(),
        (
            Reason::OTHER,
            "import-missed: the image is not this model's layout for its positions".to_owned()
        )
    );
    // and the image itself lands
    assert_eq!(
        import_image(&mut stepping, into, &image, 1 << 20).expect("landed"),
        256
    );
    println!(
        "real_model import misses {}: room bytes_short={short} of an image of {} bytes",
        path.display(),
        image.len()
    );
}

#[test]
#[ignore = "reads the 4.5 GB Bielik 7B file; run with --ignored"]
fn bielik_7b_an_import_that_misses_says_why() {
    run_an_import_that_misses_says_why(&bielik_7b(), false);
}

#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_an_import_that_misses_says_why() {
    run_an_import_that_misses_says_why(&qwen35("Qwen3.5-0.8B-Q4_K_M.gguf"), true);
}

/// How [`run_an_import_that_never_fits`] bounds what the model can hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NeverFits {
    /// A pool cut at its size: its blocks are all it can ever hold, and there is no budget.
    PoolAtItsSize,
    /// One byte budget `P`.
    Budget,
    /// One byte budget with the model's account capped below it (`@budget`, ABI 52).
    Capped,
}

/// **An import whose image the model could never hold says so, and the largest one that fits lands** (the rule every
/// backend's import roads share, `tenta_pool_runtime::ImportFit`; AMD's `a6a047f92`). A target workspace is opened to
/// read what it can hold with every other holding gone, `can_hold` blocks (the pool's figures:
/// `SeatPool::import_fit`); a second, larger workspace of the same model writes a prompt and exports its prefix at
/// `can_hold` blocks and at one block more; the target is opened again as before, with nothing held:
/// - the image of `can_hold` blocks lands whole;
/// - the image of one block more is a miss whose record is `OTHER` and reads `import-never-fits: image_blocks=N+1
///   can_hold=N budget=.. fixed=.. store=0 card=N keep=0 block_bytes=.. over_bytes=<one block>`: never a wait, since
///   no release, truncation or dropped prefix changes a figure of it;
/// - the same context as a seat image (group 43) answers the blocks' code with nothing taken and writes the same
///   record; on the dense engine its raw prefix bytes restored into a seat and a parked prefix unparked (group 16)
///   answer nothing and write it too;
/// - with the landed seat still holding its blocks, the smaller image imported into another seat is a wait
///   (`MEMORY`, `the import waits: ..`): it would fit were the first seat gone.
///
/// **Mutation.** Leave the fixed part out of the hybrid engine's figures, read `P` where the account is capped, or
/// keep the old test (`blocks > pool_blocks`): the boundary moves or the record is a wait, and this fails.
///
/// With `drafter` a synthetic DFlash drafter is attached to the target: the ring it cuts at its attach is a record
/// of the budget no seat's release returns, so it is in the fixed part and the boundary is still exact.
fn run_an_import_that_never_fits(
    path: &std::path::Path,
    hybrid: bool,
    how: NeverFits,
    drafter: bool,
) {
    use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
    use tenta_device::plugin::repr::precision_role as role;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let accounting = |cap: u64| {
        PrecisionRoleRepr::request(
            role::POOL_ACCOUNTING,
            PrecisionRoleRepr::REQUIRED,
            PrecisionRoleRepr::NATIVE,
            [1, cap, 0, 0],
        )
    };
    let open = |budget: u64, cap: u64| match how {
        NeverFits::PoolAtItsSize => Stepping::open_seated(
            path,
            Seating::Bound {
                seats: 3,
                pool_positions: 384,
            },
        ),
        NeverFits::Budget | NeverFits::Capped => Stepping::open_planned(
            path,
            Placing::Whole,
            Seating::OneBudget {
                seats: 3,
                bytes: budget,
            },
            &[accounting(cap)],
            &[],
        ),
    };
    // the target's drafter, where the case has one: attached to the empty engine, one ring cut
    let attach = |stepping: &Stepping| {
        if !drafter {
            return;
        }
        let model = stepping.seat(0).model.0.raw;
        let (mut shape, image) = synthetic_dflash_of(
            stepping.shape.vocabulary as usize,
            SyntheticHead::Finite,
            stepping.shape.hidden as usize,
        );
        shape.mask_token = shape.mask_token.min(stepping.shape.vocabulary as u32 - 1);
        executor::backend()
            .with_engine(model, |engine, device, _| {
                engine.attach_dflash_ring(
                    device,
                    &image,
                    &shape,
                    crate::dspine::DFLASH_RING,
                    crate::dspine::DFLASH_KEPT,
                )
            })
            .expect("an engine")
            .expect("the drafter attaches to an empty engine");
    };
    let fit_of = |stepping: &Stepping, blocks: u64| {
        executor::backend()
            .with_engine(stepping.seat(0).model.0.raw, |engine, _, _| {
                engine.import_fit(blocks)
            })
            .expect("an engine")
    };
    // what a budget of two gigabytes says a block and the fixed part cost: the budget (or the cap) is then cut for
    // about thirty blocks, inside one seat's window
    let (budget, cap) = match how {
        NeverFits::PoolAtItsSize => (0, 0),
        NeverFits::Budget | NeverFits::Capped => {
            let probe = Stepping::open_planned(
                path,
                Placing::Whole,
                Seating::OneBudget {
                    seats: 3,
                    bytes: 2 << 30,
                },
                &[accounting(0)],
                &[],
            );
            attach(&probe);
            let fit = fit_of(&probe, 1);
            drop(probe);
            executor::reset();
            // on the hybrid engine room for a second seat's state too (about as many blocks again), so that a
            // retired seat's spare state can stand in the image's way
            let blocks = if hybrid { 55 } else { 30 };
            let small = fit.fixed + blocks * fit.block_bytes + (1 << 20);
            if how == NeverFits::Budget {
                (small, 0)
            } else {
                (2 << 30, small)
            }
        }
    };
    let target = open(budget, cap);
    attach(&target);
    let fit = fit_of(&target, 1);
    let can_hold = fit.can_hold() as u64;
    drop(target);
    executor::reset();
    assert!(
        (8..=62).contains(&can_hold),
        "the target holds {can_hold} blocks: {fit:?}"
    );
    assert_eq!(
        fit.budget.is_some(),
        how != NeverFits::PoolAtItsSize,
        "{fit:?}"
    );
    if how == NeverFits::Capped {
        // the account's cap, not the device's two gigabytes, is the most the model may ever hold
        let most = fit.budget.expect("a budget");
        assert!(most <= cap && most < 2 << 30, "{fit:?}");
    }
    assert_eq!(
        fit.fixed != 0,
        (hybrid || drafter) && how != NeverFits::PoolAtItsSize,
        "under a budget the fixed part is the hybrid engine's resident state and a drafter's first ring: {fit:?}"
    );

    // the images, from a larger workspace of the same model
    let (owner, scope) = ((23, 11), PrefixShareRepr::SCOPE_CONTEXT);
    let block = crate::placement::METAL_BLOCK_POSITIONS;
    let (fits, over) = (can_hold * block, (can_hold + 1) * block);
    let mut source = Stepping::open_seated(
        path,
        Seating::Bound {
            seats: 2,
            pool_positions: 2048,
        },
    );
    if hybrid {
        let page = stepping_page(&mut source);
        source
            .adapter
            .set_snapshot_budget(&source.seat(0), 4 * page)
            .expect("a budget of four pages");
    }
    let prompt: Vec<u32> = (0..over).map(|index| 1 + index as u32 % 30_000).collect();
    let mut images = Vec::new();
    let mut held = 0_u64;
    for (handle, positions) in [(7_u64, fits), (8, over)] {
        let (event, _, _) = source
            .seat_row(
                0,
                held,
                &prompt[held as usize..positions as usize],
                4_100 + handle,
            )
            .expect("a prompt");
        source.adapter.wait_event(event, u64::MAX).expect("waited");
        held = positions;
        let share = source.share(0, handle, positions, scope, owner);
        assert_eq!(source.adapter.publish_prefix(&share).expect("published"), 1);
        images.push(export_image(&mut source, share, 1 << 20).expect("an image"));
    }
    // the same context one block too large as a seat image (group 43) and, on the dense engine, as raw prefix bytes
    // (group 16; a seat that cannot rewind has none)
    let seat_image = export_seat_image(&mut source, 0, (0, over), 1 << 20).expect("a seat image");
    let raw = (!hybrid).then(|| {
        let (capacity, _) = source
            .adapter
            .get_seat_capacity(&source.seat(0))
            .expect("figures");
        // a second seat writes the prompt: the first seat's blocks are a published prefix's and are not parked
        let (event, _, _) = source
            .seat_row(1, 0, &prompt, 4_120)
            .expect("a prompt on the second seat");
        source.adapter.wait_event(event, u64::MAX).expect("waited");
        source
            .adapter
            .set_prefix_store_budget(&source.seat(0), 1 << 30)
            .expect("a park store");
        let mut parked = source.prefix(1);
        parked.handle = 21;
        parked.positions = over;
        assert_eq!(source.adapter.park_prefix(&parked).expect("parked"), 1);
        let mut raw = vec![0_u8; (capacity.prefix_bytes_per_block * (can_hold + 1)) as usize];
        assert_eq!(
            source
                .adapter
                .read_parked_prefix(&parked, &mut raw)
                .expect("read"),
            over
        );
        raw
    });
    drop(source);
    executor::reset();

    // the target again, as it was read, with nothing held
    let mut target = open(budget, cap);
    attach(&target);
    assert_eq!(fit_of(&target, 1), fit, "the target is as it was read");
    if hybrid {
        let page = stepping_page(&mut target);
        target
            .adapter
            .set_snapshot_budget(&target.seat(0), 4 * page)
            .expect("a budget of four pages");
    }
    let record = || {
        let reason = crate::reason::of_the_open_device();
        (
            reason.code,
            String::from_utf8_lossy(&reason.detail[..reason.detail_len as usize]).into_owned(),
        )
    };
    // one block more than the model could ever hold: named so, not a wait
    let into = target.share(0, 9, over, scope, owner);
    assert_eq!(
        import_image(&mut target, into, &images[1], 1 << 20).expect("a miss"),
        0
    );
    let expected = fit_of(&target, can_hold + 1);
    assert!(expected.never(), "{expected:?}");
    let (code, detail) = record();
    assert_eq!(code, Reason::OTHER, "{detail}");
    assert_eq!(
        detail,
        format!("import-never-fits: {}", expected.detail()),
        "the record is the shared rule's sentence"
    );
    assert!(
        detail.contains(&format!(
            "image_blocks={} can_hold={can_hold} ",
            can_hold + 1
        )) && detail.contains(&format!(" store=0 card={can_hold} keep=0 "))
            && detail.ends_with(&format!("over_bytes={}", expected.block_bytes)),
        "{detail}"
    );
    let never = format!("import-never-fits: {}", expected.detail());
    // a word that succeeds leaves the record standing, so each road below is given another record to write over:
    // an image whose header is another engine's
    let mut foreign = images[0].clone();
    foreign[12] ^= 1;
    let other_record = |target: &mut Stepping| {
        let into = target.share(0, 12, fits, scope, owner);
        assert_eq!(
            import_image(target, into, &foreign, 1 << 20).expect("a miss"),
            0
        );
        let (code, detail) = record();
        assert_eq!(code, Reason::OTHER, "{detail}");
        assert!(detail.starts_with("import-missed: "), "{detail}");
    };
    other_record(&mut target);
    // the same through group 43: the seat image answers the blocks' code with nothing taken, and the same record
    let taken = target
        .adapter
        .acquire_seat(&target.seat(0))
        .expect("a seat");
    assert_eq!(taken.exhausted, 0);
    let answer = import_seat_image(&mut target, taken.seat, (0, over), &seat_image, 1 << 20)
        .expect("a miss");
    assert_eq!(
        answer,
        tenta_device::plugin::repr::SeatImageAnswerRepr {
            exhausted: tenta_device::plugin::repr::SeatAcquireRepr::EXHAUSTED_BLOCKS,
            ..tenta_device::plugin::repr::SeatImageAnswerRepr::nothing()
        },
        "the seat image takes nothing and answers the pool's code"
    );
    assert_eq!(
        record(),
        (Reason::OTHER, never.clone()),
        "group 43's record"
    );
    target
        .adapter
        .retire_seat(&target.seat(taken.seat))
        .expect("retired");
    // and through group 16 on the dense engine: raw prefix bytes restored straight into a seat, and a parked prefix
    if let Some(raw) = &raw {
        other_record(&mut target);
        let mut straight = target.prefix(0);
        straight.positions = over;
        assert_eq!(
            target
                .adapter
                .restore_prefix_bytes(&straight, raw)
                .expect("a miss"),
            0
        );
        assert_eq!(
            record(),
            (Reason::OTHER, never.clone()),
            "group 16's record for restored bytes"
        );
        target
            .adapter
            .set_prefix_store_budget(&target.seat(0), 1 << 30)
            .expect("a park store");
        let mut parked = target.prefix(0);
        parked.handle = 22;
        parked.positions = over;
        assert_eq!(
            target
                .adapter
                .admit_parked_prefix(&parked, raw)
                .expect("admitted"),
            1
        );
        other_record(&mut target);
        assert_eq!(target.adapter.unpark_prefix(&parked).expect("a miss"), 0);
        assert_eq!(
            record(),
            (Reason::OTHER, never.clone()),
            "group 16's record for a parked prefix"
        );
        assert_eq!(
            target.adapter.drop_parked_prefix(&parked).expect("dropped"),
            1
        );
    }
    // **retired seats' spare states are nobody's**: under a budget the hybrid engine keeps a retired seat's state as
    // a spare, charged to the budget; one leaves no room for the image, which must land all the same
    if hybrid && how != NeverFits::PoolAtItsSize {
        let seats: Vec<u32> = (0..2)
            .map(|_| {
                let taken = target
                    .adapter
                    .acquire_seat(&target.seat(0))
                    .expect("a seat");
                assert_eq!(taken.exhausted, 0);
                taken.seat
            })
            .collect();
        for (index, slot) in seats.iter().enumerate().skip(1) {
            let (event, _, _) = target
                .seat_row(*slot, 0, &prompt[..16], 4_200 + index as u64)
                .expect("a short prompt");
            target.adapter.wait_event(event, u64::MAX).expect("waited");
            target
                .adapter
                .release_seat(&target.seat(*slot))
                .expect("released");
        }
        for slot in seats {
            target
                .adapter
                .retire_seat(&target.seat(slot))
                .expect("retired");
        }
    }
    // the largest image the model can hold lands
    let into = target.share(0, 10, fits, scope, owner);
    assert_eq!(
        import_image(&mut target, into, &images[0], 1 << 20).expect("landed"),
        fits,
        "an image of {can_hold} blocks lands: {fit:?}"
    );
    // and beside it the same image is a wait: it fits once the first seat is gone
    let beside = target.share(1, 11, fits, scope, owner);
    assert_eq!(
        import_image(&mut target, beside, &images[0], 1 << 20).expect("a miss"),
        0
    );
    let (code, detail) = record();
    assert_eq!(code, Reason::MEMORY, "{detail}");
    assert!(detail.starts_with("the import waits: "), "{detail}");
    println!(
        "real_model import never fits {} {how:?} drafter={drafter}: can_hold={can_hold} {}",
        path.display(),
        expected.detail()
    );
}

#[test]
#[ignore = "reads the 4.5 GB Bielik 7B file; run with --ignored"]
fn bielik_7b_an_import_that_never_fits_says_so() {
    for how in [
        NeverFits::PoolAtItsSize,
        NeverFits::Budget,
        NeverFits::Capped,
    ] {
        run_an_import_that_never_fits(&bielik_7b(), false, how, false);
    }
    run_an_import_that_never_fits(&bielik_7b(), false, NeverFits::Budget, true);
}

#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_an_import_that_never_fits_says_so() {
    for how in [
        NeverFits::PoolAtItsSize,
        NeverFits::Budget,
        NeverFits::Capped,
    ] {
        run_an_import_that_never_fits(&qwen35("Qwen3.5-0.8B-Q4_K_M.gguf"), true, how, false);
    }
    run_an_import_that_never_fits(
        &qwen35("Qwen3.5-0.8B-Q4_K_M.gguf"),
        true,
        NeverFits::Budget,
        true,
    );
}

/// **A verify whose checkpoint the one budget cannot back is the host's shortage, with nothing moved** (ADR-0069 B3, the
/// coordinator's rule of 2026-11-23): the 0.8B under a budget of what its prompt maps and half a checkpoint more. The
/// seat cannot back a shadow, so its drafter offers nothing; a verify sent all the same answers `BUSY` with the whole
/// sentence `records-short bytes=<N> need=shadow` (N one checkpoint's charge), and the seat still stands at 40: its next
/// step is a roomy twin's, bit for bit.
///
/// **Mutation.** Answer the shadow's shortage as `BudgetShort` (its own wording), or take the checkpoint after the pass
/// takes a buffer: the sentence or the step's bits differ and this fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_a_verify_whose_checkpoint_the_budget_cannot_back_is_a_shortage_that_moves_nothing() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    // a pool of four blocks: the prompt, the verify and the step fit, and no cut of the caches frees a checkpoint
    let seating = || Seating::Bound {
        seats: 4,
        pool_positions: 64,
    };
    let prompt: Vec<u32> = (0..40).map(|index| 1 + index * 31).collect();
    // what the prompt maps under a roomy budget, and one checkpoint's charge (one `P` a device: learnt first, then reset)
    let (mapped, checkpoint) = {
        let mut probe = Stepping::open_seated(&path, seating());
        let probe_model = probe.seat(0).model.0.raw;
        executor::backend()
            .with_engine(probe_model, |engine, device, _| {
                engine.hold_under_budget(device, 2 << 30)
            })
            .expect("an engine")
            .expect("a roomy budget");
        let (event, _, _) = probe.seat_row(0, 0, &prompt, 9900).expect("a prompt");
        probe.adapter.wait_event(event, u64::MAX).expect("waited");
        let mapped = budget_within(probe_model, "the roomy prompt").mapped;
        let checkpoint = executor::backend()
            .with_engine(probe_model, |engine, device, target| {
                engine.with_hybrid(device, target, |hybrid, _, _| {
                    Ok(hybrid.checkpoint_record_bytes())
                })
            })
            .expect("an engine")
            .expect("a hybrid engine");
        (mapped, checkpoint)
    };
    assert!(checkpoint > 0);
    executor::reset();
    let mut roomy = Stepping::open_seated(&path, seating());
    let (event, first, _) = roomy.seat_row(0, 0, &prompt, 9901).expect("a prompt");
    roomy.adapter.wait_event(event, u64::MAX).expect("waited");
    let mut tight = Stepping::open_seated(&path, seating());
    let model = tight.seat(0).model.0.raw;
    executor::backend()
        .with_engine(model, |engine, device, _| {
            engine.hold_under_budget(device, mapped + checkpoint / 2)
        })
        .expect("an engine")
        .expect("a tight budget");
    let (event, token, _) = tight.seat_row(0, 0, &prompt, 9902).expect("a prompt");
    tight.adapter.wait_event(event, u64::MAX).expect("waited");
    assert_eq!(token, first, "the prompt under the tight budget");
    let can_back = |model: u64| {
        executor::backend()
            .with_engine(model, |engine, device, target| {
                engine.with_hybrid(device, target, |hybrid, _, _| {
                    Ok(hybrid.can_back_a_shadow(0))
                })
            })
            .expect("an engine")
            .expect("a hybrid engine")
    };
    assert!(
        !can_back(model),
        "the tight seat backs no shadow, so it drafts nothing"
    );
    let run = vec![(0_u32, 40_u64, vec![first, 7, 11, 13])];
    let error = tight
        .verify(&run)
        .expect_err("a verify with no room for its checkpoint");
    assert!(
        matches!(
            error,
            tenta_device::plugin::error::PluginRefusal::PluginRefused { status, .. } if status == Status::BUSY
        ),
        "the shortage is BUSY: {error:?}"
    );
    let reason = crate::reason::last(tight.device.0.raw);
    assert_eq!(
        String::from_utf8_lossy(&reason.detail[..reason.detail_len as usize]),
        format!("records-short bytes={checkpoint} need=shadow")
    );
    // the seat stands where it stood: its next step is the roomy twin's
    let steps: Vec<u32> = [&mut roomy, &mut tight]
        .into_iter()
        .zip([9903, 9904])
        .map(|(stepping, intent)| {
            let (event, token, _) = stepping
                .seat_row(0, 40, &[first], intent)
                .expect("a step from 40");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            token
        })
        .collect();
    assert_eq!(steps[0], steps[1], "the refused verify moved nothing");
}

/// The detail of the last named miss or refusal of the device.
fn last_reason() -> String {
    let reason = crate::reason::of_the_open_device();
    String::from_utf8_lossy(&reason.detail[..reason.detail_len as usize]).into_owned()
}

/// **A seat's context leaves through a seat image and comes back as if it never left** (ABI 49
/// group 43), for the dense engine (`hybrid == false`, ranged) and the hybrid engine (whole, its
/// recurrent state beside the blocks).
///
/// - Seat 0 runs a 300-token prompt, then seat 2 runs it and five steps cold (the reference rows).
/// - Seat 0 is exported while its state is not the resident set, in windows of two sizes that give
///   the same bytes. The export leaves it as it was: its five steps are the reference's. With a
///   verify to commit it is `BUSY`.
/// - An acquired seat 1 imports the image (with a drafter section, which is skipped) and stands at
///   300 on blocks of its own. It exports the very bytes it was imported from, and its five steps
///   (the first in a batch beside seat 0) are the reference's.
/// - On the dense engine the tail `[256, 300)` is exported from seat 1 (its body the whole image's
///   last three blocks); seat 1 is cut back to 256, seat 2 takes one of the blocks it gave back,
///   and the tail imported onto seat 1 makes it stand at 300 again. On the hybrid engine any range
///   but the whole seat is a miss named `seat-image-range`.
/// - A foreign header (another version, engine, start, end, state size, drafter length) and a wrong
///   length are misses that take nothing, also in windows shorter than the header; an image the
///   pool cannot hold answers the blocks' pool code with nothing taken.
/// - A window out of order, an import into a seat that does not stand at the start, a window into
///   a seat released while its image was received, and a seat nobody acquired are refused, and a
///   refused import keeps nothing. The limits say what the engine moves.
/// - Giving everything back returns every block.
///
/// **Mutations.** Read a window from the wrong block, skip the state or a block on an import,
/// leave the seat at the start after the completing window, take blocks for a pool that answered
/// dry, write a window into blocks the seat gave back, or accept a foreign header: this fails.
fn run_seat_image_cycle(path: &std::path::Path, hybrid: bool, name: &str) {
    use tenta_device::plugin::repr::{
        PREFIX_TRANSFER_WINDOW_BYTES, SeatAcquireRepr, SeatImageAnswerRepr,
    };
    let mut stepping = Stepping::open_seated_planned(
        path,
        Seating::Bound {
            seats: 3,
            pool_positions: 2048,
        },
        &[],
    );
    let prompt: Vec<u32> = (0..300).map(|index| 1 + index as u32).collect();
    let nothing = SeatImageAnswerRepr::nothing();
    let pool = stepping
        .adapter
        .get_seat_capacity(&stepping.seat(0))
        .expect("figures")
        .1
        .free;
    let free = |stepping: &mut Stepping, slot: u32| {
        let (capacity, report) = stepping
            .adapter
            .get_seat_capacity(&stepping.seat(slot))
            .expect("figures");
        (capacity.held_blocks, report.free)
    };
    let step = |stepping: &mut Stepping, slot: u32, first: u64, tokens: &[u32], intent: u64| {
        let (event, token, row) = stepping
            .seat_row(slot, first, tokens, intent)
            .unwrap_or_else(|error| panic!("a step of seat {slot} at {first}: {error:?}"));
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        (token, row)
    };
    let continue_from = |stepping: &mut Stepping, slot: u32, first: u32, intent: u64| {
        let mut rows = Vec::new();
        let mut next = first;
        for index in 0..5_u64 {
            let (token, row) = step(stepping, slot, 300 + index, &[next], intent + index);
            rows.push((token, row));
            next = token;
        }
        rows
    };

    // **The limits.**
    let limits = stepping
        .adapter
        .get_seat_image_limits(&stepping.seat(0))
        .expect("the limits");
    assert_eq!(limits.window_bytes, PREFIX_TRANSFER_WINDOW_BYTES as u64);
    assert_eq!(
        (
            limits.ranged,
            limits.carries_drafter,
            limits.seat_reads_unfenced,
            limits.host_tier_reachable
        ),
        (u32::from(!hybrid), 0, 1, 0)
    );

    // **Seat 0 runs the prompt, then seat 2 runs it cold**: the reference rows. Seat 2 stepped
    // last, so seat 0's state is not the resident set when it is exported.
    let (token, row) = step(&mut stepping, 0, 0, &prompt, 4000);
    let (cold_token, cold_row) = step(&mut stepping, 2, 0, &prompt, 4001);
    let cold = continue_from(&mut stepping, 2, cold_token, 4010);
    assert!(token == cold_token && row == cold_row);

    // **Seat 0 is exported** at 300.
    let whole = (0, 300);
    let image = export_seat_image(&mut stepping, 0, whole, 1 << 20).expect("an image");
    assert!(image.len() as u64 <= limits.max_image_bytes);
    assert_eq!(
        export_seat_image(&mut stepping, 0, whole, 777).expect("an image"),
        image,
        "windows do not change the bytes"
    );
    // the shared form (TFSIAM01): the range's end, one card, its key/value bytes and its state bytes
    assert_eq!(&image[..8], b"TFSIAM01");
    let long = |at: usize| u64::from_le_bytes(image[at..at + 8].try_into().expect("eight"));
    assert_eq!((long(8), long(16), long(24)), (0, 300, 1), "end, one card");
    let (kv, page) = (long(32), long(40));
    assert!(
        image[48..192].iter().all(|byte| *byte == 0),
        "the rest of the header is zero"
    );
    assert_eq!(page != 0, hybrid, "a hybrid image carries the state page");
    assert_eq!(kv % 19, 0, "the keys and values of 19 blocks");
    assert_eq!(
        image.len() as u64,
        192 + kv + page,
        "header, keys and values of every layer's 19 blocks, then the state"
    );
    // A seat nobody acquired is refused; a range the seat cannot give is a miss.
    assert!(
        stepping
            .adapter
            .export_seat(&seat_image_window(&stepping, 1, whole, 0, 0), &mut [])
            .is_err(),
        "a seat nobody acquired"
    );
    for range in [
        (0, 301),
        (0, 200),
        if hybrid { (16, 284) } else { (7, 293) },
    ] {
        assert!(
            export_seat_image(&mut stepping, 0, range, 1 << 20).is_none(),
            "{range:?}"
        );
        assert!(last_reason().starts_with("seat-image-range"), "{range:?}");
    }
    // **An export leaves the seat as it was.**
    let rows = continue_from(&mut stepping, 0, token, 4110);
    assert!(rows == cold, "seat 0's steps differ after an export");
    // **A seat with a verify to commit is `BUSY`.**
    stepping
        .verify(&[(0, 305, vec![rows[4].0, 9, 11])])
        .expect("a verify");
    assert!(
        stepping
            .adapter
            .export_seat(&seat_image_window(&stepping, 0, (0, 305), 0, 0), &mut [])
            .is_err(),
        "a seat with a verify to commit"
    );
    stepping.commit(&[(0, 1)]).expect("a commit");

    // **An acquired seat 1**: misses take nothing.
    let acquired = stepping
        .adapter
        .acquire_seat(&stepping.seat(0))
        .expect("acquired");
    assert_eq!(
        (acquired.seat, acquired.exhausted),
        (1, SeatAcquireRepr::EXHAUSTED_NONE)
    );
    let before = free(&mut stepping, 1);
    assert_eq!(before.0, 0);
    for (at, what) in [
        (0, "magic"),
        (8, "a reserved byte"),
        (16, "end"),
        (24, "cards"),
        (32, "key/value bytes"),
        (40, "state bytes"),
        (48, "a second card"),
    ] {
        let mut foreign = image.clone();
        foreign[at] ^= 1;
        assert_eq!(
            import_seat_image(&mut stepping, 1, whole, &foreign, 1 << 20).expect("a miss"),
            nothing,
            "{what}"
        );
        assert_eq!(free(&mut stepping, 1), before, "{what} moved something");
    }
    assert_eq!(
        import_seat_image(&mut stepping, 1, whole, &image[..image.len() - 1], 1 << 20)
            .expect("a miss"),
        nothing,
        "an image a byte short"
    );
    // **An image the pool cannot hold** answers the blocks' pool with nothing taken.
    let pair = kv / 19;
    let mut too_large = image[..192].to_vec();
    too_large[16..24].copy_from_slice(&2048_u64.to_le_bytes());
    too_large[32..40].copy_from_slice(&(128 * pair).to_le_bytes());
    too_large.resize(192 + (128 * pair + page) as usize, 0);
    assert_eq!(
        import_seat_image(&mut stepping, 1, (0, 2048), &too_large, 32 << 20).expect("a dry pool"),
        SeatImageAnswerRepr {
            exhausted: SeatAcquireRepr::EXHAUSTED_BLOCKS,
            ..nothing
        }
    );
    drop(too_large);
    assert_eq!(free(&mut stepping, 1), before, "a dry pool took something");
    // A window out of order and a seat that does not stand at the start are refused.
    assert!(
        stepping
            .adapter
            .import_seat(
                &seat_image_window(&stepping, 1, whole, 4096, image.len() as u64),
                &image[4096..8192],
            )
            .is_err(),
        "a first window that does not start at zero"
    );
    stepping
        .adapter
        .import_seat(
            &seat_image_window(&stepping, 1, whole, 0, image.len() as u64),
            &image[..4096],
        )
        .expect("a first window");
    assert!(
        stepping
            .adapter
            .import_seat(
                &seat_image_window(&stepping, 1, whole, 8192, image.len() as u64),
                &image[8192..12288],
            )
            .is_err(),
        "a window that skips bytes"
    );
    assert_eq!(
        free(&mut stepping, 1),
        before,
        "a refused import keeps nothing"
    );
    assert!(
        import_seat_image(&mut stepping, 0, whole, &image, 1 << 20).is_err(),
        "seat 0 stands at 306, not at 0"
    );
    // **A seat released while its image is received** refuses the next window, and nothing is
    // written into the blocks it gave back.
    stepping
        .adapter
        .import_seat(
            &seat_image_window(&stepping, 1, whole, 0, image.len() as u64),
            &image[..4096],
        )
        .expect("a first window");
    assert_eq!(
        free(&mut stepping, 1).0,
        19,
        "the first window maps the range"
    );
    stepping
        .adapter
        .release_seat(&stepping.seat(1))
        .expect("released");
    assert!(
        stepping
            .adapter
            .import_seat(
                &seat_image_window(&stepping, 1, whole, 4096, image.len() as u64),
                &image[4096..8192],
            )
            .is_err(),
        "a window into a released seat"
    );
    assert_eq!(
        free(&mut stepping, 1),
        before,
        "a released import keeps nothing"
    );
    // **A header in short windows** is gathered before the import lands.
    assert_eq!(
        import_seat_image(&mut stepping, 1, whole, &image[..image.len() - 1], 33).expect("a miss"),
        nothing,
        "an image a byte short, in windows shorter than its header"
    );

    // **The import**: seat 1 stands at 300 on blocks of its own. The image carries a drafter
    // section another writer could have put there (the tail of the card's state part); this backend skips it.
    let mut with_drafter = image.clone();
    with_drafter[40..48].copy_from_slice(&(page + 4096).to_le_bytes());
    with_drafter.extend((0..4096).map(|index| (index % 251) as u8));
    assert_eq!(
        import_seat_image(&mut stepping, 1, whole, &with_drafter, 3 << 20).expect("imported"),
        SeatImageAnswerRepr {
            positions: 300,
            ..nothing
        }
    );
    assert_eq!(free(&mut stepping, 1), (19, before.1 - 19));
    assert_eq!(
        export_seat_image(&mut stepping, 1, whole, 5 << 20).expect("an image"),
        image,
        "an imported seat exports the bytes it was imported from"
    );
    if hybrid {
        assert_eq!(
            import_seat_image(&mut stepping, 1, (16, 284), &image, 1 << 20).expect("a miss"),
            nothing
        );
        assert!(last_reason().starts_with("seat-image-range"));
    } else {
        // **The tail moves alone**: its body is the whole image's last three blocks of every
        // layer, and imported onto the seat cut back to 256 it stands at 300 again.
        let tail = export_seat_image(&mut stepping, 1, (256, 44), 1 << 20).expect("the tail");
        assert_eq!(
            &tail[16..24],
            &300_u64.to_le_bytes(),
            "the tail ends at 300"
        );
        // a dense model's planes are every layer's keys then values, each one block of the same bytes
        let planes = 2 * stepping.shape.layers;
        assert_eq!(kv % (19 * planes), 0, "equal key and value planes");
        let plane = (kv / (19 * planes)) as usize;
        let mut at_whole = 192;
        let mut at_tail = 192;
        for _ in 0..planes {
            let skip = 16 * plane;
            assert_eq!(
                tail[at_tail..at_tail + 3 * plane],
                image[at_whole + skip..at_whole + skip + 3 * plane],
                "a tail block is the whole image's"
            );
            at_whole += 19 * plane;
            at_tail += 3 * plane;
        }
        assert_eq!(at_tail, tail.len());
        assert!(
            import_seat_image(&mut stepping, 1, (256, 44), &tail, 1 << 20).is_err(),
            "seat 1 stands at 300, not at 256"
        );
        stepping
            .adapter
            .truncate_seat(&stepping.seat(1), 256)
            .expect("cut back to 256");
        assert_eq!(free(&mut stepping, 1).0, 16);
        // Seat 2 takes one of the three blocks given back, so the tail lands on other blocks and
        // only a write of every byte brings it back.
        let past: Vec<u32> = (0..16).map(|index| 3000 + index).collect();
        step(&mut stepping, 2, 305, &past, 4300);
        assert_eq!(
            import_seat_image(&mut stepping, 1, (256, 44), &tail, 1 << 20).expect("the tail"),
            SeatImageAnswerRepr {
                positions: 300,
                ..nothing
            }
        );
        assert_eq!(free(&mut stepping, 1).0, 19);
    }
    // **Seat 1's first step rides in a batch beside seat 0**, the rest alone: every row is the
    // reference's.
    let batched = stepping
        .batched(&[(1, cold_token, 300), (0, 17, 306)])
        .expect("a batch");
    assert!(
        batched[0] == cold[0].1,
        "seat 1's row in a batch differs after an import"
    );
    let mut next = cold[0].0;
    for index in 1..5_u64 {
        let (token, row) = step(&mut stepping, 1, 300 + index, &[next], 4400 + index);
        assert!(
            (token, row) == cold[index as usize],
            "seat 1's step {index} differs after an import"
        );
        next = token;
    }

    // **Everything given back returns every block.**
    for slot in 0..3 {
        stepping
            .adapter
            .release_seat(&stepping.seat(slot))
            .expect("released");
    }
    assert_eq!(free(&mut stepping, 0), (0, pool));
    println!(
        "real_model {name} seat image: {} bytes (state {page}), tokens {:?}",
        image.len(),
        cold.iter().map(|row| row.0).collect::<Vec<_>>()
    );
}

/// **A hybrid seat leaves whole through a seat image and comes back as if it never left** (ABI 49
/// group 43), Qwen3.5 0.8B. See [`run_seat_image_cycle`].
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 file; run with --ignored"]
fn qwen35_a_seat_image_comes_back_as_if_the_seat_never_left() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let name = "Qwen3.5-0.8B-Q4_K_M.gguf";
    executor::reset();
    run_seat_image_cycle(&qwen35(name), true, name);
    executor::reset();
}

/// **A dense seat leaves through a seat image, whole and by its tail, and comes back as if it never
/// left** (ABI 49 group 43), Bielik 7B. See [`run_seat_image_cycle`].
#[test]
#[ignore = "reads the 4.5 GB Bielik 7B file; run with --ignored"]
fn bielik_7b_a_seat_image_comes_back_as_if_the_seat_never_left() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    run_seat_image_cycle(&bielik_7b(), false, "bielik-7b");
    executor::reset();
}

/// The bytes one snapshot page costs, as the store reports them.
fn stepping_page(stepping: &mut Stepping) -> u64 {
    stepping
        .adapter
        .get_snapshot_store(&stepping.seat(0))
        .expect("the store")
        .page_bytes
}

/// **A hybrid prefix image leaves the pool and comes back as a cold prefill's rows** (ABI 28 group
/// 30, ADR-0054), Qwen3.5 0.8B and 4B. See [`run_transfer_cycle`].
#[test]
#[ignore = "reads the 0.5 GB and 2.7 GB Qwen3.5 files; run with --ignored"]
fn qwen35_a_prefix_image_comes_back_as_the_rows_a_cold_prefill_gives() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for name in ["Qwen3.5-0.8B-Q4_K_M.gguf", "Qwen3.5-4B-Q4_K_M.gguf"] {
        executor::reset();
        run_transfer_cycle(&qwen35(name), true, name, &[]);
        executor::reset();
    }
}

/// **A dense prefix image leaves the pool and comes back as a cold prefill's rows** (ABI 28 group
/// 30, ADR-0054), Bielik 7B. See [`run_transfer_cycle`].
#[test]
#[ignore = "reads the 4.5 GB Bielik 7B file; run with --ignored"]
fn bielik_7b_a_prefix_image_comes_back_as_the_rows_a_cold_prefill_gives() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    run_transfer_cycle(&bielik_7b(), false, "bielik-7b", &[]);
    executor::reset();
}

/// **A seat swapped out into host memory and brought back goes on bit for bit** (ABI group 16,
/// ADR-0055), for the dense engine (`hybrid == false`) and the hybrid engine (parked whole, with the
/// snapshot page). Three seats. Seat 0 prefills 512 tokens and decodes nine steps (the reference
/// rows). Seat 1 does the same for three steps, is parked at the position it stands at (a seat that
/// rewinds through the block above it), given back to the pool, and its blocks overwritten by a
/// different prompt on seat 2; it is brought back into the empty seat, and its remaining six steps
/// are seat 0's rows, bit for bit. A park with no budget, one too small for it, a handle already
/// held, a count the seat does not stand at, a restore into a seat that holds blocks and a handle
/// never parked are each a miss or refused and move nothing. A dense prefix can also be read out as
/// raw bytes, admitted back under another handle and restored straight into a seat, and then goes
/// on as seat 0 does; a hybrid seat's state is no raw prefix and reads out as nothing.
///
/// **Mutations.** Park without the snapshot page, restore the keys over the values, leave the
/// parked copy untouched by a budget of zero, or let a restore into a seat that holds blocks
/// through: this fails.
fn run_swap_cycle(path: &std::path::Path, hybrid: bool, name: &str, plan: &[PrecisionRoleRepr]) {
    run_swap_cycle_placed(path, Placing::Whole, hybrid, name, plan);
}

/// [`run_swap_cycle`] with the model placed as `placing` says (whole, or its top layers streamed).
fn run_swap_cycle_placed(
    path: &std::path::Path,
    placing: Placing,
    hybrid: bool,
    name: &str,
    plan: &[PrecisionRoleRepr],
) {
    let mut stepping = Stepping::open_planned(
        path,
        placing,
        Seating::Bound {
            seats: 3,
            pool_positions: 2048,
        },
        plan,
        &[],
    );
    let prompt: Vec<u32> = (0..512).map(|index| 1 + index as u32).collect();
    let free = |stepping: &mut Stepping, slot: u32| {
        let (capacity, report) = stepping
            .adapter
            .get_seat_capacity(&stepping.seat(slot))
            .expect("figures");
        (capacity.held_blocks, report.free)
    };
    let step = |stepping: &mut Stepping, slot: u32, first: u64, tokens: &[u32], intent: u64| {
        let (event, token, row) = stepping
            .seat_row(slot, first, tokens, intent)
            .expect("a step");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        (token, row)
    };
    let pool = free(&mut stepping, 0).1;

    // **The store's figures**: a seat that rewinds names the prefix store's block; one that cannot
    // names none (it is parked whole, which is no prefix a tier can hold).
    let (capacity, _) = stepping
        .adapter
        .get_seat_capacity(&stepping.seat(0))
        .expect("figures");
    if hybrid {
        assert_eq!(
            (
                capacity.prefix_bytes_per_block,
                capacity.prefix_block_positions
            ),
            (0, 0)
        );
    } else {
        assert_eq!(capacity.prefix_block_positions, 16);
        assert!(capacity.prefix_bytes_per_block > 0);
        assert!(capacity.widest_parked_prefix_bytes >= capacity.prefix_bytes_per_block);
        assert_eq!(capacity.parked_prefix_capacity, 0, "no budget yet");
    }

    // **The reference**, on seat 0: the prompt in two chunks of 256, then nine decode steps.
    step(&mut stepping, 0, 0, &prompt[..256], 3000);
    let (token, _) = step(&mut stepping, 0, 256, &prompt[256..], 3001);
    let mut reference = Vec::new();
    let mut next = token;
    for index in 0..9_u64 {
        let (token, row) = step(&mut stepping, 0, 512 + index, &[next], 3010 + index);
        reference.push((token, row));
        next = token;
    }

    // **Seat 1 does the same for three steps**, then stands at 515.
    step(&mut stepping, 1, 0, &prompt[..256], 3100);
    let (token, _) = step(&mut stepping, 1, 256, &prompt[256..], 3101);
    let mut next = token;
    for index in 0..3_u64 {
        let (token, row) = step(&mut stepping, 1, 512 + index, &[next], 3110 + index);
        assert!(
            row == reference[index as usize].1,
            "step {index} before the swap"
        );
        next = token;
    }
    let held = free(&mut stepping, 1).0;
    assert_eq!(held, 33, "515 positions are 33 blocks");
    // A seat that rewinds is parked through the block above where it stands.
    let parked_at: u64 = if hybrid { 515 } else { 528 };
    let mut prefix = stepping.prefix(1);
    prefix.handle = 11;
    prefix.positions = parked_at;

    // **Misses move nothing**: no budget; a budget too small; a count the seat does not stand at.
    assert_eq!(
        stepping.adapter.park_prefix(&prefix).expect("a miss"),
        0,
        "no budget"
    );
    stepping
        .adapter
        .set_prefix_store_budget(&stepping.seat(0), 1024)
        .expect("a budget");
    assert_eq!(
        stepping.adapter.park_prefix(&prefix).expect("a miss"),
        0,
        "too small"
    );
    stepping
        .adapter
        .set_prefix_store_budget(&stepping.seat(0), 8 << 30)
        .expect("a budget");
    for wrong in [if hybrid { 528 } else { 515 }, 0, 4096] {
        let mut off = prefix;
        off.positions = wrong;
        assert_eq!(
            stepping.adapter.park_prefix(&off).expect("a miss"),
            0,
            "{wrong} positions"
        );
    }
    assert_eq!(free(&mut stepping, 1).0, 33);

    // **The park**, and a handle already held is a miss.
    assert_eq!(stepping.adapter.park_prefix(&prefix).expect("parked"), 1);
    assert_eq!(
        stepping.adapter.park_prefix(&prefix).expect("a miss"),
        0,
        "a handle already held"
    );
    // The ABI's rule: the budget does not change while anything is parked (`BUSY`).
    assert!(
        stepping
            .adapter
            .set_prefix_store_budget(&stepping.seat(0), 1 << 20)
            .is_err(),
        "a budget change with a prefix parked"
    );
    if !hybrid {
        let (capacity, _) = stepping
            .adapter
            .get_seat_capacity(&stepping.seat(0))
            .expect("figures");
        assert!(
            capacity.parked_prefix_capacity > 0 || capacity.widest_parked_prefix_bytes > 8 << 30
        );
    }

    // **The seat is given back and its blocks overwritten.**
    stepping
        .adapter
        .release_seat(&stepping.seat(1))
        .expect("released");
    assert_eq!(free(&mut stepping, 1), (0, pool - 33));
    let other_prompt: Vec<u32> = (0..256).map(|index| 2000 + index as u32).collect();
    step(&mut stepping, 2, 0, &other_prompt, 3200);
    stepping
        .adapter
        .release_seat(&stepping.seat(2))
        .expect("released");

    // **Refused**: a restore into a seat that holds blocks. A miss: a handle never parked.
    let mut onto_seat_0 = stepping.prefix(0);
    onto_seat_0.handle = 11;
    assert!(stepping.adapter.unpark_prefix(&onto_seat_0).is_err());
    let mut unknown = stepping.prefix(1);
    unknown.handle = 99;
    assert_eq!(stepping.adapter.unpark_prefix(&unknown).expect("a miss"), 0);

    // **The restore**: the seat stands where it was parked, the pool lends its blocks again, and
    // the rest of the answer is seat 0's.
    let mut back = stepping.prefix(1);
    back.handle = 11;
    assert_eq!(
        stepping.adapter.unpark_prefix(&back).expect("restored"),
        parked_at
    );
    if !hybrid {
        stepping
            .adapter
            .truncate_seat(&stepping.seat(1), 515)
            .expect("the positions above are cut again");
    }
    assert_eq!(free(&mut stepping, 1), (33, pool - 66));
    assert_eq!(
        stepping.adapter.drop_parked_prefix(&back).expect("dropped"),
        1
    );
    assert_eq!(stepping.adapter.drop_parked_prefix(&back).expect("gone"), 0);
    // Nothing is parked now: the budget may change again, and the next park honours it.
    stepping
        .adapter
        .set_prefix_store_budget(&stepping.seat(0), 8 << 30)
        .expect("a budget with nothing parked");
    for index in 3..9_u64 {
        let (token, row) = step(&mut stepping, 1, 512 + index, &[next], 3300 + index);
        assert!(
            row == reference[index as usize].1,
            "step {index} after the swap differs"
        );
        assert_eq!(token, reference[index as usize].0);
        next = token;
    }

    // **A dense prefix is raw bytes a tier can hold**: read out, admitted under another handle,
    // restored straight into a seat; a hybrid seat's state reads out as nothing.
    let mut again = stepping.prefix(1);
    again.handle = 12;
    again.positions = if hybrid { 521 } else { 528 };
    assert_eq!(stepping.adapter.park_prefix(&again).expect("parked"), 1);
    if hybrid {
        let mut buffer = vec![0_u8; 1 << 20];
        assert_eq!(
            stepping
                .adapter
                .read_parked_prefix(&again, &mut buffer)
                .expect("nothing"),
            0
        );
        assert_eq!(
            stepping
                .adapter
                .drop_parked_prefix(&again)
                .expect("dropped"),
            1
        );
    } else {
        let (capacity, _) = stepping
            .adapter
            .get_seat_capacity(&stepping.seat(0))
            .expect("figures");
        let bytes = (capacity.prefix_bytes_per_block * 33) as usize;
        let mut raw = vec![0_u8; bytes];
        assert_eq!(
            stepping
                .adapter
                .read_parked_prefix(&again, &mut raw)
                .expect("read"),
            528
        );
        assert!(
            stepping
                .adapter
                .read_parked_prefix(&again, &mut raw[..bytes - 1])
                .is_err(),
            "a buffer shorter than the prefix"
        );
        assert_eq!(
            stepping
                .adapter
                .drop_parked_prefix(&again)
                .expect("dropped"),
            1
        );
        let mut admit = again;
        admit.handle = 13;
        assert_eq!(
            stepping
                .adapter
                .admit_parked_prefix(&admit, &raw[..bytes - 16])
                .expect("a miss"),
            0,
            "bytes that are not this prefix's"
        );
        assert_eq!(
            stepping
                .adapter
                .admit_parked_prefix(&admit, &raw)
                .expect("admitted"),
            1
        );
        assert_eq!(
            stepping
                .adapter
                .admit_parked_prefix(&admit, &raw)
                .expect("a miss"),
            0,
            "a handle already held"
        );
        assert_eq!(
            stepping
                .adapter
                .drop_parked_prefix(&admit)
                .expect("dropped"),
            1
        );
        // Straight into seat 2, then cut to where seat 1 stood: its next step is seat 0's.
        let mut into = stepping.prefix(2);
        into.positions = 528;
        assert_eq!(
            stepping
                .adapter
                .restore_prefix_bytes(&into, &raw)
                .expect("restored"),
            1
        );
        assert!(
            stepping.adapter.restore_prefix_bytes(&into, &raw).is_err(),
            "a seat that holds blocks"
        );
        stepping
            .adapter
            .truncate_seat(&stepping.seat(2), 521)
            .expect("cut");
        let (token, row) = step(&mut stepping, 2, 521, &[next], 3400);
        let (reference_token, reference_row) = step(&mut stepping, 0, 521, &[next], 3401);
        assert!(
            row == reference_row && token == reference_token,
            "after restoring raw bytes"
        );
    }

    // **Everything given back returns every block.**
    for slot in 0..3 {
        stepping
            .adapter
            .release_seat(&stepping.seat(slot))
            .expect("released");
    }
    assert_eq!(free(&mut stepping, 0), (0, pool));
    println!(
        "real_model {name} swap: tokens {:?}",
        reference.iter().map(|row| row.0).collect::<Vec<_>>()
    );
}

/// **A hybrid seat swapped out and back goes on bit for bit** (ABI group 16, ADR-0055), Qwen3.5
/// 0.8B and 4B. See [`run_swap_cycle`].
#[test]
#[ignore = "reads the 0.5 GB and 2.7 GB Qwen3.5 files; run with --ignored"]
fn qwen35_a_swapped_seat_goes_on_as_if_it_never_left() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for name in ["Qwen3.5-0.8B-Q4_K_M.gguf", "Qwen3.5-4B-Q4_K_M.gguf"] {
        executor::reset();
        run_swap_cycle(&qwen35(name), true, name, &[]);
        executor::reset();
    }
}

/// **A dense seat swapped out and back goes on bit for bit** (ABI group 16, ADR-0055), Bielik 7B.
/// See [`run_swap_cycle`].
#[test]
#[ignore = "reads the 4.5 GB Bielik 7B file; run with --ignored"]
fn bielik_7b_a_swapped_seat_goes_on_as_if_it_never_left() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    run_swap_cycle(&bielik_7b(), false, "bielik-7b", &[]);
    executor::reset();
}

/// The plan that asks for the FP8 E4M3 cache pair, required (ADR-0050 roles 7 and 8).
impl Stepping {
    /// [`Self::open_seated`], over the FP8 cache plan when `fp8`.
    fn open_seated_cache(model_path: &std::path::Path, seating: Seating, fp8: bool) -> Self {
        if fp8 {
            Self::open_seated_planned(model_path, seating, &fp8_cache_plan())
        } else {
            Self::open_seated(model_path, seating)
        }
    }
}

fn fp8_cache_plan() -> Vec<PrecisionRoleRepr> {
    use tenta_device::plugin::repr::precision_role;
    [precision_role::KV_CACHE_KEY, precision_role::KV_CACHE_VALUE]
        .into_iter()
        .map(|role| {
            PrecisionRoleRepr::request(
                role,
                PrecisionRoleRepr::REQUIRED,
                tenta_core_types::encoding_code::PLAN_FP8_E4M3,
                [0; 4],
            )
        })
        .collect()
}

/// The logits `bytes` hold, as floats.
fn logits_of(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

/// **A load under the FP8 cache plan is answered as asked, cuts its pool in FP8 and stays close
/// to the half-precision model** (ADR-0050). The model is loaded twice, with no plan and with the
/// plan that requires the FP8 pair. The answer to every entry is honoured; `get_precision_plan`
/// lists every role the backend computes with the pair in FP8 and the pass at the policy's 512; the
/// pool's caches take about half the bytes; and the 512-token prompt's row and sixteen greedy
/// continuations are within a logits bound of the half-precision rows. The plan words refuse what
/// they must: a lossy role the backend does not compute, required, is `UNSUPPORTED` and, preferred,
/// is answered native; a second plan and a plan after the first write are refused; a prompt pass
/// shorter than the policy's cut is refused.
///
/// **Mutation.** Cut the pool in half precision whatever the plan says: the byte figure fails.
/// Write the half cache with the FP8 kernels' arguments or read it with the other format's
/// kernel: the logits bound fails.
fn run_fp8_plan(path: &std::path::Path, name: &str, dense: bool) {
    use tenta_device::plugin::repr::precision_role as role;
    let seating = Seating::Bound {
        seats: 1,
        pool_positions: 2048,
    };
    let prompt: Vec<u32> = (0..512).map(|index| 1 + index as u32).collect();
    let mut half = Stepping::open_seated(path, Seating::One);
    let (half_rows, half_tokens) = half.rows(&prompt, 16);
    let half_ledger = half
        .adapter
        .get_placement_ledger(&half.seat(0))
        .expect("a ledger");
    drop(half);
    executor::reset();
    let _ = seating;
    let plan = fp8_cache_plan();
    let mut fp8 = Stepping::open_seated_planned(path, Seating::One, &plan);
    assert_eq!(fp8.plan_answers.len(), 2);
    for answer in &fp8.plan_answers {
        assert_eq!(
            answer.encoding,
            tenta_core_types::encoding_code::PLAN_FP8_E4M3
        );
        assert_eq!(answer.reason, PrecisionRoleRepr::REASON_HONOURED);
        assert_eq!(answer.requirement, PrecisionRoleRepr::REQUIRED);
    }
    let mut effective = [PrecisionRoleRepr::UNWRITTEN; 32];
    let count = fp8
        .adapter
        .get_precision_plan(&fp8.seat(0), &mut effective)
        .expect("the effective plan") as usize;
    let effective = &effective[..count];
    let ids: Vec<u32> = effective.iter().map(|entry| entry.role).collect();
    assert_eq!(
        ids,
        [
            role::WEIGHT_STORAGE,
            role::PROMPT_ACTIVATION,
            role::DECODE_ACTIVATION,
            role::VOCABULARY_HEAD,
            role::ATTENTION_QK,
            role::ATTENTION_PV,
            role::KV_CACHE_KEY,
            role::KV_CACHE_VALUE,
            role::RECURRENT_STATE,
            role::PROMPT_PASS,
        ],
        "one entry for each role the backend computes, in increasing order"
    );
    for entry in effective {
        let (encoding, requirement) = match entry.role {
            role::KV_CACHE_KEY | role::KV_CACHE_VALUE => (
                tenta_core_types::encoding_code::PLAN_FP8_E4M3,
                PrecisionRoleRepr::REQUIRED,
            ),
            _ => (PrecisionRoleRepr::NATIVE, PrecisionRoleRepr::UNNAMED),
        };
        assert_eq!(entry.encoding, encoding, "role {}", entry.role);
        assert_eq!(entry.requirement, requirement, "role {}", entry.role);
        if entry.role == role::PROMPT_PASS {
            assert_eq!(entry.parameters[0], 512, "the policy's cut");
            assert_eq!(
                entry.parameters[1],
                crate::placement::METAL_REUSE_GRID,
                "the grid a reused prefix ends on"
            );
        }
    }
    let fp8_ledger = fp8
        .adapter
        .get_placement_ledger(&fp8.seat(0))
        .expect("a ledger");
    let ratio = fp8_ledger.cache as f64 / half_ledger.cache as f64;
    eprintln!(
        "{name}: cache {} B against {} B half ({ratio:.4}); ledger consistent {}",
        fp8_ledger.cache, half_ledger.cache, fp8_ledger.consistent
    );
    // A hybrid model's cache figure also holds its recurrent state (`f32`, not cut by the plan), so
    // only the dense model's whole figure is the key/value pool's: one byte a value and a scale a head.
    if dense {
        assert!((0.50..0.53).contains(&ratio), "{ratio}");
    } else {
        assert!(fp8_ledger.cache < half_ledger.cache, "{ratio}");
    }
    let (fp8_rows, fp8_tokens) = fp8.rows(&prompt, 16);
    let mut worst = 0.0_f64;
    let mut equal = 0;
    let mut compared = 0;
    for (index, (left, right)) in half_rows.iter().zip(&fp8_rows).enumerate() {
        let (left, right) = (logits_of(left), logits_of(right));
        let norm: f64 = left
            .iter()
            .map(|v| f64::from(*v).powi(2))
            .sum::<f64>()
            .sqrt();
        let diff: f64 = left
            .iter()
            .zip(&right)
            .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
            .sum::<f64>()
            .sqrt();
        let relative = diff / norm;
        eprintln!("{name}: row {index} relative {relative:.5}");
        worst = worst.max(relative);
        compared += 1;
        equal += usize::from(half_tokens[index] == fp8_tokens[index]);
        assert!(
            right.iter().all(|value| value.is_finite()),
            "row {index} is finite"
        );
        // Past the first token the two caches disagree on, the runs are fed different tokens and
        // their rows are of different contexts: the comparison ends with the row that chose it.
        if half_tokens[index] != fp8_tokens[index] {
            break;
        }
    }
    assert!(
        compared >= 8,
        "the runs agree on the first {compared} tokens only"
    );
    eprintln!(
        "{name}: logits relative error worst {worst:.5} over {compared} rows with the same context; \
         {equal} of {} greedy tokens equal",
        half_tokens.len()
    );
    assert!(
        worst < 0.05,
        "an FP8 cache stays within 5% of the half rows: {worst}"
    );
    assert_eq!(
        fp8_tokens[0], half_tokens[0],
        "the first token after the prompt is the half cache's"
    );
    assert!(
        fp8_rows.iter().zip(&half_rows).any(|(a, b)| a != b),
        "an FP8 cache is lossy: some row differs from the half rows"
    );
    drop(fp8);
    executor::reset();

    // **The words' refusals**, on a load that has begun: see `Stepping::open_planned` for the order.
    let request = |role: u32, requirement: u32, encoding: u32, parameters: [u64; 4]| {
        PrecisionRoleRepr::request(role, requirement, encoding, parameters)
    };
    let mut loaded = Stepping::open_seated(path, Seating::One);
    let device = loaded.device;
    let capabilities = loaded
        .adapter
        .precision_capabilities(device)
        .expect("the capability rows");
    assert_eq!(
        capabilities.iter().map(|row| row.role).collect::<Vec<_>>(),
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 18, 21],
        "the exchange is not a row of a one-memory backend; pool-accounting (18) is (ABI 50), kv-disk-store (21) \
         is listed and held for a model whose seats rewind too (ADR-0069's amendment of 2026-11-25)"
    );
    for row in &capabilities {
        row.admit().expect("a row admits itself");
        assert!(row.computes(PrecisionRoleRepr::NATIVE));
    }
    let kv = capabilities
        .iter()
        .find(|row| row.role == role::KV_CACHE_KEY)
        .expect("a key row");
    assert!(kv.computes(tenta_core_types::encoding_code::PLAN_FP8_E4M3));
    assert!(kv.computes(tenta_core_types::encoding_code::PLAN_FP16));
    assert!(!kv.computes(tenta_core_types::encoding_code::PLAN_MXFP4));
    // The working set under a plan is the working set the pass names: the FP8 cache adds no buffer.
    let shape = loaded.shape;
    let plain = loaded
        .adapter
        .plan_working_set(
            device,
            &shape,
            None,
            None,
            1,
            1024,
            &[request(
                role::PROMPT_PASS,
                PrecisionRoleRepr::PREFERRED,
                PrecisionRoleRepr::NATIVE,
                [512, 0, 0, 0],
            )],
        )
        .expect("a working set");
    let planned = loaded
        .adapter
        .plan_working_set(device, &shape, None, None, 1, 1024, &fp8_cache_plan())
        .expect("a working set under a plan");
    assert_eq!(planned.bytes, plain.bytes);
    assert!(
        loaded
            .adapter
            .plan_working_set(
                device,
                &shape,
                None,
                None,
                1,
                1024,
                &[request(
                    role::VOCABULARY_HEAD,
                    PrecisionRoleRepr::REQUIRED,
                    tenta_core_types::encoding_code::PLAN_MXFP4,
                    [16, 0, 0, 0],
                )],
            )
            .is_err(),
        "a required MXFP4 head is not computed"
    );
    // A plan on a load that is already written (this one is sealed): refused.
    let mut answered = [PrecisionRoleRepr::UNWRITTEN];
    assert!(
        loaded
            .adapter
            .set_precision_plan(
                loaded.load,
                &loaded.context,
                &[request(
                    role::KV_CACHE_KEY,
                    PrecisionRoleRepr::PREFERRED,
                    PrecisionRoleRepr::NATIVE,
                    [0; 4],
                )],
                &mut answered,
            )
            .is_err()
    );
    drop(loaded);
    executor::reset();
}

#[test]
#[ignore = "reads the 0.5 GB and 2.7 GB Qwen3.5 files; run with --ignored"]
fn qwen35_the_fp8_cache_plan_is_answered_cut_and_close_to_half() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for name in ["Qwen3.5-0.8B-Q4_K_M.gguf", "Qwen3.5-4B-Q4_K_M.gguf"] {
        executor::reset();
        run_fp8_plan(&qwen35(name), name, false);
        executor::reset();
    }
}

#[test]
#[ignore = "reads the 4.5 GB Bielik 7B file; run with --ignored"]
fn bielik_7b_the_fp8_cache_plan_is_answered_cut_and_close_to_half() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    run_fp8_plan(&bielik_7b(), "bielik-7b", true);
    executor::reset();
}

/// **The dense engine under the W8A8 plan holds no copy of its weights** (2026-12-07, Bielik 7B; the block product
/// reads each plane's own codes): sealed under the plan, the device's weights class holds what it holds without it; a
/// prompt pass under the plan adds nothing to it and answers finite rows that are not the half-precision product's.
///
/// **Mutation.** Make an int8 copy of the planes again: the weights class grows and the first check fails.
#[test]
#[ignore = "reads the 4.5 GB Bielik 7B file; run with --ignored"]
fn bielik_7b_under_a_w8a8_plan_holds_no_copy_of_its_weights() {
    use tenta_device::plugin::repr::precision_role as role;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = bielik_7b();
    let prompt: Vec<u32> = (0..512).map(|index| 1 + index as u32).collect();
    executor::reset();
    let metal = crate::device::MetalDevice::open_default().expect("the device");
    let before = metal.class_backed().0;
    let mut half = Stepping::open_seated(&path, Seating::One);
    let weights_without_the_plan = metal.class_backed().0 - before;
    let (half_rows, _) = half.rows(&prompt, 2);
    drop(half);
    executor::reset();
    let plan = [PrecisionRoleRepr::request(
        role::PROMPT_ACTIVATION,
        PrecisionRoleRepr::REQUIRED,
        tenta_core_types::encoding_code::PLAN_INT8,
        [0; 4],
    )];
    let mut w8a8 = Stepping::open_seated_planned(&path, Seating::One, &plan);
    // the block product reads the planes where they lie: no copy of the weights
    let priced = 0;
    let held = |metal: &crate::device::MetalDevice| {
        metal.class_backed().0 - before - weights_without_the_plan
    };
    assert_eq!(
        held(&metal),
        priced,
        "the sealed model holds no copy of its weights under the plan"
    );
    let (rows, _) = w8a8.rows(&prompt, 2);
    assert_eq!(held(&metal), priced, "a pass under the plan makes no copy");
    assert!(logits_of(&rows[0]).iter().all(|value| value.is_finite()));
    assert_ne!(
        rows[0], half_rows[0],
        "the prompt pass took the int8 product"
    );
    println!(
        "real_model bielik-7b w8a8 int8_copies={priced} weights_without_the_plan={weights_without_the_plan}"
    );
    drop(w8a8);
    executor::reset();
}

/// **A W8A8 plan runs the int8 prompt product, the same bits every load, and stays close to half**
/// (owner decision of 2026-11-09, `--prompt-precision w8a8`), Qwen3.5 0.8B on the hybrid engine:
/// the load's plan requires `int8` prompt activations and is answered honoured; the effective plan
/// answers `int8` for the prompt activation; the 512-token prompt's row differs from the
/// half-precision product's (the prompt pass took the int8 product) but stays within a loose logits
/// bound of it (the prompt is synthetic, the bound a guard against a broken product, not a quality
/// figure); two loads under the plan answer the same rows and tokens, bit for bit; every row is
/// finite. The digest printed (`w8a8 digest=`) is what the developer variable's road answered before
/// the option replaced it.
///
/// **Mutation.** Leave the engine's flag off: the rows equal the half rows and the first check
/// fails. Answer the prompt entry native: the effective-plan check fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_08b_a_w8a8_plan_runs_the_int8_prompt_product() {
    use tenta_device::plugin::repr::precision_role as role;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let prompt: Vec<u32> = (0..512).map(|index| 1 + index as u32).collect();
    executor::reset();
    let metal = crate::device::MetalDevice::open_default().expect("the device");
    let mut half = Stepping::open_seated(&path, Seating::One);
    let weights_without_the_plan = metal.class_backed().0;
    let (half_rows, half_tokens) = half.rows(&prompt, 8);
    drop(half);
    executor::reset();
    let plan = [PrecisionRoleRepr::request(
        role::PROMPT_ACTIVATION,
        PrecisionRoleRepr::REQUIRED,
        tenta_core_types::encoding_code::PLAN_INT8,
        [0; 4],
    )];
    let mut runs = Vec::new();
    for _ in 0..2 {
        let mut w8a8 = Stepping::open_seated_planned(&path, Seating::One, &plan);
        assert_eq!(w8a8.plan_answers.len(), 1);
        assert_eq!(
            (w8a8.plan_answers[0].encoding, w8a8.plan_answers[0].reason),
            (
                tenta_core_types::encoding_code::PLAN_INT8,
                PrecisionRoleRepr::REASON_HONOURED
            )
        );
        let mut effective = [PrecisionRoleRepr::UNWRITTEN; 32];
        let count = w8a8
            .adapter
            .get_precision_plan(&w8a8.seat(0), &mut effective)
            .expect("the effective plan") as usize;
        let prompt_entry = effective[..count]
            .iter()
            .find(|entry| entry.role == role::PROMPT_ACTIVATION)
            .expect("the prompt entry");
        assert_eq!(
            (prompt_entry.encoding, prompt_entry.requirement),
            (
                tenta_core_types::encoding_code::PLAN_INT8,
                PrecisionRoleRepr::REQUIRED
            )
        );
        // **No copy of the weights under the plan** (2026-12-07): the block product reads the planes where they lie, so
        // the weights class holds the arena alone at the seal and after a pass.
        // the block product reads the planes where they lie: no copy of the weights
        let priced = 0;
        assert_eq!(
            metal.class_backed().0 - weights_without_the_plan,
            priced,
            "the sealed model holds no copy of its weights under the plan"
        );
        runs.push(w8a8.rows(&prompt, 8));
        assert_eq!(
            metal.class_backed().0 - weights_without_the_plan,
            priced,
            "a pass under the plan makes no copy"
        );
        drop(w8a8);
        executor::reset();
    }
    let (rows, tokens) = &runs[0];
    assert_eq!(
        &runs[1], &runs[0],
        "two loads under the plan answer the same bits"
    );
    for (index, row) in rows.iter().enumerate() {
        assert!(
            logits_of(row).iter().all(|value| value.is_finite()),
            "row {index} is finite"
        );
    }
    assert_ne!(
        rows[0], half_rows[0],
        "the prompt pass took the int8 product: its row is not the half product's"
    );
    let (left, right) = (logits_of(&half_rows[0]), logits_of(&rows[0]));
    let norm: f64 = left
        .iter()
        .map(|v| f64::from(*v).powi(2))
        .sum::<f64>()
        .sqrt();
    let diff: f64 = left
        .iter()
        .zip(&right)
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
        .sum::<f64>()
        .sqrt();
    let relative = diff / norm;
    let mut digest = std::collections::hash_map::DefaultHasher::new();
    std::hash::Hash::hash(&runs[0], &mut digest);
    eprintln!(
        "w8a8 digest={:016x} prompt-row relative {relative:.5} tokens {tokens:?} half {half_tokens:?}",
        std::hash::Hasher::finish(&digest)
    );
    // measured on the M5 (2026-11-09): 0.279 on this synthetic prompt, with the digest
    // c4a97969ead18c53 the developer variable's road answered before the option replaced it
    assert!(
        relative < 0.35,
        "the W8A8 prompt row stays within 35% of the half row on a synthetic prompt: {relative}"
    );
}

/// **A hybrid prefix image of an FP8 cache leaves the pool and comes back as a cold prefill's
/// rows**: [`run_transfer_cycle`] under a plan that cuts the pool in FP8 E4M3, so the blocks the
/// image carries are codes with their scales and the restored seat is compared with the
/// uninterrupted FP8 seat, bit for bit.
#[test]
#[ignore = "reads the 0.5 GB and 2.7 GB Qwen3.5 files; run with --ignored"]
fn qwen35_an_fp8_prefix_image_comes_back_as_the_rows_a_cold_prefill_gives() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for name in ["Qwen3.5-0.8B-Q4_K_M.gguf", "Qwen3.5-4B-Q4_K_M.gguf"] {
        executor::reset();
        run_transfer_cycle(&qwen35(name), true, name, &fp8_cache_plan());
        executor::reset();
    }
}

/// **A dense prefix image of an FP8 cache comes back as a cold prefill's rows**, Bielik 7B. See
/// [`qwen35_an_fp8_prefix_image_comes_back_as_the_rows_a_cold_prefill_gives`].
#[test]
#[ignore = "reads the 4.5 GB Bielik 7B file; run with --ignored"]
fn bielik_7b_an_fp8_prefix_image_comes_back_as_the_rows_a_cold_prefill_gives() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    run_transfer_cycle(&bielik_7b(), false, "bielik-7b", &fp8_cache_plan());
    executor::reset();
}

/// **A hybrid seat of an FP8 cache swapped out and back goes on bit for bit.** See
/// [`run_swap_cycle`].
#[test]
#[ignore = "reads the 0.5 GB and 2.7 GB Qwen3.5 files; run with --ignored"]
fn qwen35_an_fp8_swapped_seat_goes_on_as_if_it_never_left() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for name in ["Qwen3.5-0.8B-Q4_K_M.gguf", "Qwen3.5-4B-Q4_K_M.gguf"] {
        executor::reset();
        run_swap_cycle(&qwen35(name), true, name, &fp8_cache_plan());
        executor::reset();
    }
}

/// **A dense seat of an FP8 cache swapped out and back goes on bit for bit**, Bielik 7B.
#[test]
#[ignore = "reads the 4.5 GB Bielik 7B file; run with --ignored"]
fn bielik_7b_an_fp8_swapped_seat_goes_on_as_if_it_never_left() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    run_swap_cycle(&bielik_7b(), false, "bielik-7b", &fp8_cache_plan());
    executor::reset();
}

/// **An attached seat's drafter proposes what a cold seat's does** (ABI 27 group 29, ADR-0053
/// decision 6). Qwen3.5 0.8B with a DFlash drafter of random weights (attention radius 100), two
/// seats. Seat 0 prefills 512 tokens in chunks of 256, publishing the first 256 with a snapshot;
/// seat 1 attaches it and prefills the other 256. Seat 1's drafter knows the seat (it does not
/// stay unknown for want of the first 256 positions) and its proposals, alone and batched, are
/// seat 0's: the drafter's window reaches 100 positions back and seat 1 ran 256.
///
/// **Mutation.** Start the attached seat's drafter context at zero instead of at the attach
/// position: the seat is unknown after its first pass and drafts nothing.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_an_attached_seats_drafter_proposes_what_a_cold_seats_does() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let mut stepping = Stepping::open_seated(
        &path,
        Seating::Bound {
            seats: 2,
            pool_positions: 2048,
        },
    );
    let model = stepping.seat(0).model.0.raw;
    let vocabulary = executor::backend()
        .with_engine(model, |engine, _, _| engine.dflash_vocabulary())
        .expect("an engine");
    let (shape, image) = synthetic_dflash(vocabulary, SyntheticHead::Finite);
    executor::backend()
        .with_engine(model, |engine, device, _| {
            engine.attach_dflash_ring(device, &image, &shape, 2048, 1280)
        })
        .expect("an engine")
        .expect("the drafter attaches to an empty engine");
    let can = |seat: usize| {
        executor::backend()
            .with_engine(model, |engine, _, _| engine.can_draft(seat))
            .expect("an engine")
    };
    let batch = |requests: &[(usize, u32)]| -> Vec<Vec<u32>> {
        executor::backend()
            .with_engine(model, |engine, device, arena| {
                engine.dflash_batch(device, arena, requests, 7)
            })
            .expect("an engine")
            .expect("a draft")
    };
    let prompt: Vec<u32> = (0..512).map(|index| 1 + index as u32).collect();
    let owner = (23, 11);
    let scope = PrefixShareRepr::SCOPE_CONTEXT;
    let step = |stepping: &mut Stepping, slot: u32, first: u64, tokens: &[u32], intent: u64| {
        let (event, token, _) = stepping
            .seat_row(slot, first, tokens, intent)
            .expect("a step");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        token
    };
    let page = stepping
        .adapter
        .get_snapshot_store(&stepping.seat(0))
        .expect("the store")
        .page_bytes;
    stepping
        .adapter
        .set_snapshot_budget(&stepping.seat(0), page)
        .expect("a budget");
    step(&mut stepping, 0, 0, &prompt[..256], 9000);
    let share = stepping.share(0, 7, 256, scope, owner);
    assert_eq!(
        stepping.adapter.publish_prefix(&share).expect("published"),
        1
    );
    let cold_token = step(&mut stepping, 0, 256, &prompt[256..], 9001);

    let attach = stepping.share(1, 7, 256, scope, owner);
    assert_eq!(
        stepping.adapter.attach_prefix(&attach).expect("attached"),
        256
    );
    assert!(
        can(1),
        "an attached seat's drafter stands at the attach position"
    );
    let attached_token = step(&mut stepping, 1, 256, &prompt[256..], 9002);
    assert_eq!(attached_token, cold_token);
    assert!(can(0) && can(1), "after the other 256 positions");

    let cold = batch(&[(0, cold_token)]);
    let attached = batch(&[(1, attached_token)]);
    assert_eq!(cold[0].len(), 7);
    assert_eq!(
        attached, cold,
        "an attached seat proposes what a cold one does"
    );
    let together = batch(&[(0, cold_token), (1, attached_token)]);
    assert_eq!(together[0], cold[0]);
    assert_eq!(together[1], cold[0], "in a batch as well");
    executor::reset();
}

/// **`step_rows` answers the rows `decode_batched` answers, into the caller's own storage**
/// (ADR-0038, group 17). Four seats of Qwen3.5 0.8B stepped in rounds over all four, a reversed
/// order, a subset and a single seat: each row is bit for bit the row the other engine reads back
/// from its bound allocation. A destination of the wrong width, a count that is not the steps',
/// a token outside the vocabulary and a seat named twice are each refused with every destination
/// untouched and the seats where they stood (the next round still agrees).
///
/// **Mutations.** Write the rows in another order, leave a row's tail unwritten, or step before
/// the destinations are checked: this fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_step_rows_gives_the_rows_a_batched_decode_gives() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let seating = || Seating::Bound {
        seats: 4,
        pool_positions: 2048,
    };
    let mut direct = Stepping::open_seated(&path, seating());
    let mut bound = Stepping::open_seated(&path, seating());
    let lengths = [40_usize, 7, 130, 1];
    let mut intent = 7000_u64;
    let mut positions = [0_u64; 4];
    let mut tokens = [0_u32; 4];
    for (seat, length) in lengths.iter().enumerate() {
        let prompt: Vec<u32> = (0..*length)
            .map(|index| 1 + ((seat * 977 + index * 31) % 30_000) as u32)
            .collect();
        for stepping in [&mut direct, &mut bound] {
            intent += 1;
            let (event, token, _) = stepping
                .seat_row(seat as u32, 0, &prompt, intent)
                .expect("a prompt");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            tokens[seat] = token;
        }
        positions[seat] = *length as u64;
    }
    let rounds: [&[usize]; 5] = [&[0, 1, 2, 3], &[3, 2, 1, 0], &[1, 3], &[2], &[2, 0, 1, 3]];
    for (round, order) in rounds.iter().enumerate() {
        let steps: Vec<(u32, u32, u64)> = order
            .iter()
            .map(|&seat| (seat as u32, tokens[seat], positions[seat]))
            .collect();
        let rows = direct.rows_of(&steps).expect("step_rows");
        let reference = bound.batched(&steps).expect("a batched decode");
        for (index, &seat) in order.iter().enumerate() {
            assert!(
                rows[index] == reference[index],
                "round {round}: seat {seat}'s row differs from the bound allocation's"
            );
            let mut best = (0_u32, f32::NEG_INFINITY);
            for (word, value) in rows[index].as_chunks::<4>().0.iter().enumerate() {
                let value = f32::from_le_bytes(*value);
                if value > best.1 {
                    best = (word as u32, value);
                }
            }
            tokens[seat] = best.0;
            positions[seat] += 1;
        }
        if round == 2 {
            // Refusals change nothing: the rounds after them still agree.
            let seat = direct.seat(0);
            let one = |slot: u32, token: u32, position: u64| BatchedStepRepr {
                struct_size: std::mem::size_of::<BatchedStepRepr>(),
                slot,
                token,
                position,
            };
            let width = direct.row_bytes / 4;
            let mut presence = [0xa5_u8; 2];
            let mut narrow = vec![1.5_f32; width - 1];
            let mut whole = vec![1.5_f32; width];
            let steps = [
                one(0, tokens[0], positions[0]),
                one(1, tokens[1], positions[1]),
            ];
            let mut short = [narrow.as_mut_slice(), whole.as_mut_slice()];
            assert!(
                direct
                    .adapter
                    .step_rows(direct.executable, &seat, &steps, &mut short, &mut presence)
                    .is_err(),
                "a destination one word short"
            );
            let mut only = [whole.as_mut_slice()];
            assert!(
                direct
                    .adapter
                    .step_rows(direct.executable, &seat, &steps, &mut only, &mut presence)
                    .is_err(),
                "one destination for two steps"
            );
            let mut a = vec![1.5_f32; width];
            let mut b = vec![1.5_f32; width];
            let mut pair = [a.as_mut_slice(), b.as_mut_slice()];
            let outside = [one(0, u32::MAX, positions[0]), steps[1]];
            assert!(
                direct
                    .adapter
                    .step_rows(direct.executable, &seat, &outside, &mut pair, &mut presence)
                    .is_err(),
                "a token outside the vocabulary"
            );
            let twice = [steps[0], one(0, tokens[0], positions[0])];
            assert!(
                direct
                    .adapter
                    .step_rows(direct.executable, &seat, &twice, &mut pair, &mut presence)
                    .is_err(),
                "a seat named twice"
            );
            assert!(
                a.iter().chain(b.iter()).all(|word| *word == 1.5),
                "untouched"
            );
            assert_eq!(presence, [0xa5, 0xa5], "presence untouched");
        }
    }
    executor::reset();
}

/// **Several seats in one pass give every seat the rows it gives alone** (TF-P02-096 S3b). Four
/// seats of Qwen3.5 0.8B (a hybrid) with prompts of 40, 7, 130 and 1 tokens: batched decode
/// rounds over all four, over a reversed order and over a subset, then one batched verify of
/// mixed run lengths and a commit of mixed prefixes, each row bit for bit what a second engine
/// returns stepping that seat alone.
///
/// **Mutations.** Give every run seat 0's recurrent state; address the attention of every run
/// with the first run's block table; take a run's rows from the wrong offset of the shared row
/// buffers: this fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_batched_seats_give_the_rows_each_gives_alone() {
    fn greatest(row: &[u8]) -> u32 {
        let mut best = (0_u32, f32::NEG_INFINITY);
        for (index, word) in row.as_chunks::<4>().0.iter().enumerate() {
            let value = f32::from_le_bytes(*word);
            if value > best.1 {
                best = (index as u32, value);
            }
        }
        best.0
    }
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let seating = || Seating::Bound {
        seats: 4,
        pool_positions: 2048,
    };
    let mut together = Stepping::open_seated(&path, seating());
    let mut alone = Stepping::open_seated(&path, seating());
    let lengths = [40_usize, 7, 130, 1];
    let mut intent = 6000_u64;
    let mut positions = [0_u64; 4];
    let mut tokens = [0_u32; 4];
    for (seat, length) in lengths.iter().enumerate() {
        let prompt: Vec<u32> = (0..*length)
            .map(|index| 1 + ((seat * 977 + index * 31) % 30_000) as u32)
            .collect();
        for stepping in [&mut together, &mut alone] {
            intent += 1;
            let (event, token, row) = stepping
                .seat_row(seat as u32, 0, &prompt, intent)
                .expect("a prompt");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            tokens[seat] = token;
            let _ = row;
        }
        positions[seat] = *length as u64;
    }
    // Decode rounds: all four, reversed, a subset, all four again.
    let rounds: [&[usize]; 4] = [&[0, 1, 2, 3], &[3, 2, 1, 0], &[1, 3], &[2, 0, 1, 3]];
    for (round, order) in rounds.iter().enumerate() {
        let steps: Vec<(u32, u32, u64)> = order
            .iter()
            .map(|&seat| (seat as u32, tokens[seat], positions[seat]))
            .collect();
        let batched = together.batched(&steps).expect("a batched decode");
        for (index, &seat) in order.iter().enumerate() {
            intent += 1;
            let (event, token, row) = alone
                .seat_row(seat as u32, positions[seat], &[tokens[seat]], intent)
                .expect("a step alone");
            alone.adapter.wait_event(event, u64::MAX).expect("waited");
            assert!(
                batched[index] == row,
                "round {round}: seat {seat} differs from its step alone"
            );
            assert_eq!(greatest(&batched[index]), token);
            tokens[seat] = token;
            positions[seat] += 1;
        }
    }
    // One verify over three seats with runs of 3, 1 and 5 tokens, then different prefixes kept.
    let runs: Vec<(u32, u64, Vec<u32>)> = [(0_usize, 3_usize), (2, 1), (3, 5)]
        .iter()
        .map(|&(seat, length)| {
            let drafted: Vec<u32> = (0..length)
                .map(|index| 100 + (seat * 53 + index * 17) as u32)
                .collect();
            let mut run = vec![tokens[seat]];
            run.extend(drafted.iter().take(length - 1));
            (seat as u32, positions[seat], run)
        })
        .collect();
    let together_rows = together.verify(&runs).expect("a batched verify");
    let mut at = 0;
    for run in &runs {
        let alone_rows = alone
            .verify(std::slice::from_ref(run))
            .expect("a verify alone");
        for (index, row) in alone_rows.iter().enumerate() {
            assert!(
                &together_rows[at + index] == row,
                "verify: seat {} row {index} differs from its verify alone",
                run.0
            );
        }
        at += alone_rows.len();
    }
    let kept: Vec<(u32, u64)> = runs
        .iter()
        .map(|run| (run.0, if run.2.len() > 1 { 2 } else { 1 }))
        .collect();
    together.commit(&kept).expect("a commit");
    alone.commit(&kept).expect("a commit alone");
    for &(seat, kept) in &kept {
        positions[seat as usize] += kept;
    }
    let steps: Vec<(u32, u32, u64)> = runs
        .iter()
        .map(|run| {
            (
                run.0,
                run.2[1.min(run.2.len() - 1)],
                positions[run.0 as usize],
            )
        })
        .collect();
    let batched = together.batched(&steps).expect("a decode after the commit");
    for (index, step) in steps.iter().enumerate() {
        intent += 1;
        let (event, _, row) = alone
            .seat_row(step.0, step.2, &[step.1], intent)
            .expect("a step alone");
        alone.adapter.wait_event(event, u64::MAX).expect("waited");
        assert!(
            batched[index] == row,
            "after the commit: seat {} differs from its step alone",
            step.0
        );
    }
}

/// **What a synthetic drafter's (an MTP head's or a DFlash drafter's) logits are.**
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SyntheticHead {
    /// Numbers on every row: norm weights of one.
    Finite,
    /// NaN on every row, whatever the input (norm weights of NaN): every row names no token.
    Nan,
}

/// **Attaches a synthetic MTP head of the engine's shape** (the 0.8B file has no real head): sane
/// scales, a pattern of quants, norm weights of one (of NaN for [`SyntheticHead::Nan`]). What it
/// drafts means nothing; the state it keeps is what the tests check.
fn attach_synthetic_mtp(model: u64, head: SyntheticHead) {
    let (shape, image) = synthetic_mtp_image(model, head);
    executor::backend()
        .with_engine(model, |engine, device, _| {
            engine.attach_drafter_image(
                device,
                &image,
                &crate::model_load::DrafterShape::Mtp(shape),
            )
        })
        .expect("an engine")
        .expect("the head attaches to an empty engine");
}

/// A synthetic MTP head image of `model`'s shape (see [`attach_synthetic_mtp`]).
fn synthetic_mtp_image(
    model: u64,
    head: SyntheticHead,
) -> (tenta_execution_artifact::MtpShape, Vec<u8>) {
    use tenta_execution_artifact::{MTP_ROLES, MtpFormat, MtpRole};
    let shape = executor::backend()
        .with_engine(model, |engine, _, _| engine.mtp_shape())
        .flatten()
        .expect("a hybrid engine");
    // A synthetic image: sane scales, a pattern of quants, norm weights of one.
    let mut payloads: Vec<(MtpRole, MtpFormat, u32, u32, Vec<u8>)> = Vec::new();
    for role in MTP_ROLES {
        let (rows, columns) = role.geometry(&shape).expect("a geometry");
        let format = match role {
            MtpRole::Value | MtpRole::FfnDown => MtpFormat::Q6K,
            MtpRole::EhProj
            | MtpRole::Query
            | MtpRole::Key
            | MtpRole::Output
            | MtpRole::FfnGate
            | MtpRole::FfnUp => MtpFormat::Q4K,
            _ => MtpFormat::F32,
        };
        let length = format.payload_bytes(rows, columns).expect("a length");
        let mut bytes = vec![0_u8; length];
        match format {
            MtpFormat::F32 => {
                let weight = match head {
                    SyntheticHead::Finite => 1.0_f32,
                    SyntheticHead::Nan => f32::NAN,
                };
                for word in bytes.as_chunks_mut::<4>().0 {
                    *word = weight.to_le_bytes();
                }
            }
            MtpFormat::Q4K | MtpFormat::Q6K => {
                let block = if format == MtpFormat::Q4K { 144 } else { 210 };
                for (index, byte) in bytes.iter_mut().enumerate() {
                    let inside = index % block;
                    *byte = if format == MtpFormat::Q6K && inside == 208 {
                        0x00
                    } else if format == MtpFormat::Q6K && inside == 209 {
                        0x04
                    } else if format == MtpFormat::Q6K && (192..208).contains(&inside) {
                        (((inside * 5) % 21) as i8 - 10) as u8
                    } else if format == MtpFormat::Q4K && matches!(inside, 0 | 2) {
                        0x00
                    } else if format == MtpFormat::Q4K && matches!(inside, 1 | 3) {
                        0x04
                    } else {
                        (inside as u8)
                            .wrapping_mul(37)
                            .wrapping_add((index / block) as u8)
                    };
                }
            }
        }
        payloads.push((role, format, rows, columns, bytes));
    }
    let records: Vec<(MtpRole, MtpFormat, u32, u32, &[u8])> = payloads
        .iter()
        .map(|(role, format, rows, columns, bytes)| {
            (*role, *format, *rows, *columns, bytes.as_slice())
        })
        .collect();
    let image = tenta_execution_artifact::encode_image(shape, &records).expect("an image");
    (shape, image)
}

/// **A drafter image read in place drafts what a copied one does, and the arena outlives whichever
/// holder lets go first** (TF-P02-114): the sealed drafter model's arena is shared with the engine
/// by reference count; the card holds the image once. The same synthetic image is attached by copy
/// and shared, over attach/detach cycles, with the record dropping first and with the engine
/// dropping first.
#[test]
#[ignore = "reads the Qwen3.5 0.8B file"]
fn qwen35_a_shared_dflash_image_drafts_as_a_copied_one_and_outlives_either_holder() {
    use std::sync::Arc;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let mut stepping = Stepping::open_seated(
        &path,
        Seating::Bound {
            seats: 2,
            pool_positions: 1536,
        },
    );
    let model = stepping.seat(0).model.0.raw;
    let vocabulary = executor::backend()
        .with_engine(model, |engine, _, _| engine.dflash_vocabulary())
        .expect("an engine");
    let (shape, image) = synthetic_dflash(vocabulary, SyntheticHead::Finite);
    let declared = crate::model_load::DrafterShape::DFlash(
        shape.clone(),
        tenta_execution_artifact::DFlashEncoding::Q8_0,
    );
    // The arena of a sealed drafter: the image at an offset past a word-aligned prefix.
    let arena_of = |device: &crate::platform::PlatformDevice| {
        let prefix = 64_usize;
        let mut buffer = device
            .allocate_as(crate::platform::HeldAs::Weights, prefix + image.len())
            .expect("an arena");
        buffer.bytes_mut()[prefix..prefix + image.len()].copy_from_slice(&image);
        (
            Arc::new(tenta_pool_runtime::weights::StreamArena::whole(buffer)),
            prefix,
        )
    };
    let shared_arena = || {
        executor::backend()
            .with_engine(model, |_, device, _| arena_of(device))
            .expect("an engine")
    };
    // By copy: the reference drafts.
    executor::backend()
        .with_engine(model, |engine, device, _| {
            engine.attach_dflash_ring(device, &image, &shape, 2048, 1280)
        })
        .expect("an engine")
        .expect("attached by copy");
    let prompt: Vec<u32> = (0..30).map(|index| 100 + index * 7).collect();
    let (event, token, _) = stepping.seat_row(0, 0, &prompt, 9001).expect("a prompt");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    let draft = || -> Vec<u32> {
        executor::backend()
            .with_engine(model, |engine, device, arena| {
                engine.dflash_batch(device, arena, &[(0, token)], 7)
            })
            .expect("an engine")
            .expect("a draft")
            .remove(0)
    };
    let copied = draft();
    assert_eq!(copied.len(), 7);

    let empty = |stepping: &mut Stepping| {
        stepping
            .adapter
            .truncate_seat(&stepping.seat(0), 0)
            .expect("truncated");
    };
    empty(&mut stepping);
    // Shared, with the record's reference dropped before the engine uses it.
    let weak = {
        let (arena, offset) = shared_arena();
        let weak = Arc::downgrade(&arena);
        executor::backend()
            .with_engine(model, |engine, device, target| {
                engine.detach_drafter(device).expect("detached");
                engine.attach_drafter_shared(
                    device,
                    target,
                    &arena,
                    (offset, image.len()),
                    &declared,
                )
            })
            .expect("an engine")
            .expect("attached shared");
        assert_eq!(
            Arc::strong_count(&arena),
            2,
            "the engine holds the arena beside the record"
        );
        weak
    };
    assert!(
        weak.upgrade().is_some(),
        "the engine keeps the arena after the record let go"
    );
    let (event, again, _) = stepping
        .seat_row(0, 0, &prompt, 9050)
        .expect("the seat starts again");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    assert_eq!(again, token);
    assert_eq!(
        draft(),
        copied,
        "a drafter read in place drafts what a copied one does"
    );

    // Detach and attach again, shared, three times; the old arena goes with the detach.
    for cycle in 0..3_u64 {
        empty(&mut stepping);
        executor::backend()
            .with_engine(model, |engine, device, _| engine.detach_drafter(device))
            .expect("an engine")
            .expect("detached");
        assert!(
            weak.upgrade().is_none(),
            "the last holder let go: the arena is released"
        );
        let (arena, offset) = shared_arena();
        executor::backend()
            .with_engine(model, |engine, device, target| {
                engine.attach_drafter_shared(
                    device,
                    target,
                    &arena,
                    (offset, image.len()),
                    &declared,
                )
            })
            .expect("an engine")
            .expect("attached shared again");
        let (event, again, _) = stepping
            .seat_row(0, 0, &prompt, 9100 + cycle)
            .expect("the seat starts again");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        assert_eq!(again, token);
        assert_eq!(draft(), copied);
    }

    // The engine goes first (the target is released) while the record still holds the arena.
    empty(&mut stepping);
    executor::backend()
        .with_engine(model, |engine, device, _| engine.detach_drafter(device))
        .expect("an engine")
        .expect("detached");
    let (arena, offset) = shared_arena();
    executor::backend()
        .with_engine(model, |engine, device, target| {
            engine.attach_drafter_shared(device, target, &arena, (offset, image.len()), &declared)
        })
        .expect("an engine")
        .expect("attached shared last");
    assert_eq!(Arc::strong_count(&arena), 2);
    drop(stepping);
    executor::reset();
    assert_eq!(
        Arc::strong_count(&arena),
        1,
        "the target let go; the record still has it"
    );
    assert_eq!(
        arena.resident().bytes()[offset..offset + image.len()],
        image[..]
    );
}

/// **Under the one byte budget a seat's MTP head cache is a record of `P`, cut for the rows it reaches** (the memory
/// contract's C2; it was cut for the whole window a seat, 2.1 GB on the 27B at 262,144 positions, and priced the host's
/// seats times that). Two 0.8B workspaces with the same synthetic head: one under a budget, reading the head in place from a
/// sealed drafter's arena (its attach allocates no copy of the matrices), one without a budget (cut for the window, as
/// before) and copying it. A 4,608-token prompt grows the budgeted seat's cache past its first 4,096 rows, copying the rows it
/// kept; its drafts are the unbudgeted head's, token for token; what the device allocated for the cache is what the budget
/// charges it, and both are far below the window's; the release gives the charge back.
///
/// **Mutation.** Regrow without copying the kept rows, or keep the charge past the release: this fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_one_budget_mtp_caches_are_records_cut_for_the_rows_they_reach() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let seating = || Seating::Windowed {
        seats: 2,
        pool_positions: 32_768,
        window: 16_384,
    };
    let mut budgeted = Stepping::open_seated(&path, seating());
    let mut plain = Stepping::open_seated(&path, seating());
    let model = budgeted.seat(0).model.0.raw;
    let plain_model = plain.seat(0).model.0.raw;
    executor::backend()
        .with_engine(model, |engine, device, _| {
            engine.hold_under_budget(device, 4 << 30)
        })
        .expect("an engine")
        .expect("an empty engine goes under a budget");
    // the budgeted engine reads the head in place from a sealed drafter's arena (the image past a word-aligned prefix);
    // the plain one copies it: the attach in place allocates no copy of the matrices
    let (shape, image) = synthetic_mtp_image(model, SyntheticHead::Finite);
    let declared = crate::model_load::DrafterShape::Mtp(shape);
    let (arena, prefix) = executor::backend()
        .with_engine(model, |_, device, _| {
            let prefix = 64_usize;
            let mut buffer = device
                .allocate_as(crate::platform::HeldAs::Weights, prefix + image.len())
                .expect("an arena");
            buffer.bytes_mut()[prefix..prefix + image.len()].copy_from_slice(&image);
            (
                std::sync::Arc::new(tenta_pool_runtime::weights::StreamArena::whole(buffer)),
                prefix,
            )
        })
        .expect("an engine");
    let attached = executor::backend()
        .with_engine(model, |engine, device, target| {
            let before = device.metal().device_allocated_bytes() as u64;
            engine
                .attach_drafter_shared(device, target, &arena, (prefix, image.len()), &declared)
                .map(|()| (device.metal().device_allocated_bytes() as u64).saturating_sub(before))
        })
        .expect("an engine")
        .expect("the head attaches in place");
    println!(
        "mtp-attach in_place_allocated={attached} image={}",
        image.len()
    );
    // past the head read in place, the target's kept partials a verify grows at the window (the drafter's charge,
    // the coordinator's ruling of 2026-12-04)
    let growth = executor::backend()
        .with_engine(model, |engine, _, _| engine.verify_partials_growth())
        .expect("an engine");
    assert!(
        attached.saturating_sub(growth) < 1 << 20,
        "the attach in place allocated {attached} B beside a {} B image and {growth} B of partials",
        image.len()
    );
    attach_synthetic_mtp(plain_model, SyntheticHead::Finite);
    let cache = |model: u64| {
        executor::backend()
            .with_engine(model, |engine, device, target| {
                engine.with_hybrid(device, target, |hybrid, _, _| Ok(hybrid.mtp_cache_bytes(0)))
            })
            .expect("an engine")
            .expect("a hybrid engine")
    };
    let draft = |model: u64, token: u32| -> Vec<u32> {
        executor::backend()
            .with_engine(model, |engine, device, arena| {
                engine.draft_tokens(device, arena, 0, token, 4)
            })
            .expect("an engine")
            .expect("a draft")
    };
    let before = budget_within(model, "the head attached").records;
    let prompt: Vec<u32> = (0..4608).map(|index| 100 + (index * 37) % 30_000).collect();
    let mut tokens = Vec::new();
    for (stepping, base) in [(&mut budgeted, 7_100_u64), (&mut plain, 7_200)] {
        let mut token = 0;
        for (chunk, part) in prompt.chunks(512).enumerate() {
            let (event, picked, _) = stepping
                .seat_row(0, chunk as u64 * 512, part, base + chunk as u64)
                .expect("a chunk");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            token = picked;
        }
        tokens.push(token);
    }
    assert_eq!(tokens[0], tokens[1]);
    let (allocated, charged) = cache(model);
    let (plain_allocated, plain_charged) = cache(plain_model);
    println!(
        "mtp-cache budgeted allocated={allocated} charged={charged} plain allocated={plain_allocated} charged={plain_charged}"
    );
    assert_eq!(
        allocated, charged,
        "the cache is charged what the device allocated for it"
    );
    assert!(
        budget_within(model, "the prompt").records - before >= charged,
        "the cache's charge is among the budget's records"
    );
    // 4,608 rows past the first 4,096: cut at twice that, 8,192 rows of keys and values, against the window's 16,384
    assert_eq!(
        charged * 2,
        plain_allocated,
        "{charged} against the window's {plain_allocated}"
    );
    assert_eq!(plain_charged, 0, "without a budget nothing is charged");
    // the rows kept across the growths: the budgeted head drafts what the head cut for the window drafts
    assert_eq!(
        draft(model, tokens[0]),
        draft(plain_model, tokens[1]),
        "the drafts after the growths"
    );
    let held = budget_within(model, "a draft").records;
    budgeted
        .adapter
        .release_seat(&budgeted.seat(0))
        .expect("released");
    assert_eq!(cache(model), (0, 0), "the release takes the cache");
    assert!(
        budget_within(model, "the release").records <= held - charged,
        "the release gives the cache's charge back"
    );
}

/// **A pass's kept working buffers hold nothing a pass reads** (the memory contract's C1.3: the hybrid pass keeps one
/// scratch a role from pass to pass instead of allocating a set every pass). Two 0.8B engines do the same work, without a
/// head and again with the same synthetic MTP head, but one fills every kept working buffer with `0xFF` (a NaN in every
/// float) before each pass takes it: prompts of 300, 40 and 700 tokens (a pass wider than every one before it, then narrower ones again), steps,
/// a batched step of two seats, a verify run with its commit and the head's drafts. Every row and every draft is the
/// clean engine's, bit for bit, so no kernel reads what an earlier pass left in its buffers.
///
/// **Mutation.** Keep a role whose kernel reads past what it writes (the tokens' tail, the logits of an unanswered row):
/// the poisoned engine answers NaN or another row and this fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_a_poisoned_pass_scratch_answers_the_clean_rows() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // without a head (the default road: an all-rows pass norms into the last normed rows) and with one (into the
    // post-norm rows the head follows)
    for with_head in [false, true] {
        poisoned_pass_scratch_answers_the_clean_rows(with_head);
    }
}

fn poisoned_pass_scratch_answers_the_clean_rows(with_head: bool) {
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let seating = || Seating::Bound {
        seats: 2,
        pool_positions: 4096,
    };
    let mut clean = Stepping::open_seated(&path, seating());
    let mut poisoned = Stepping::open_seated(&path, seating());
    let (clean_model, poisoned_model) = (clean.seat(0).model.0.raw, poisoned.seat(0).model.0.raw);
    if with_head {
        attach_synthetic_mtp(clean_model, SyntheticHead::Finite);
        attach_synthetic_mtp(poisoned_model, SyntheticHead::Finite);
    }
    executor::backend()
        .with_engine(poisoned_model, |engine, device, target| {
            engine.with_hybrid(device, target, |hybrid, _, _| {
                hybrid.poison_pass_scratch(true);
                Ok(())
            })
        })
        .expect("an engine")
        .expect("a hybrid engine");
    let draft = |model: u64, seat: usize, token: u32| -> Vec<u32> {
        if !with_head {
            return Vec::new();
        }
        executor::backend()
            .with_engine(model, |engine, device, arena| {
                engine.draft_tokens(device, arena, seat, token, 3)
            })
            .expect("an engine")
            .expect("a draft")
    };
    let text = |length: usize, salt: usize| -> Vec<u32> {
        (0..length)
            .map(|index| 100 + ((index * 37 + salt) % 30_000) as u32)
            .collect()
    };
    let mut answers: Vec<Vec<Vec<u8>>> = vec![Vec::new(), Vec::new()];
    let mut drafts: Vec<Vec<Vec<u32>>> = vec![Vec::new(), Vec::new()];
    for (which, (stepping, model)) in [(&mut clean, clean_model), (&mut poisoned, poisoned_model)]
        .into_iter()
        .enumerate()
    {
        let (rows, tokens) = stepping.seat_rows(0, &text(300, 1), 3, 8_000);
        answers[which].extend(rows);
        drafts[which].push(draft(model, 0, tokens[3]));
        let (rows, short) = stepping.seat_rows(1, &text(40, 2), 1, 8_100);
        answers[which].extend(rows);
        let batched = stepping
            .batched(&[(0, tokens[3], 303), (1, short[1], 41)])
            .expect("a batched step");
        answers[which].extend(batched);
        let verified = stepping
            .verify(&[(0, 304, vec![tokens[2], 11, 13, 17])])
            .expect("a verify");
        answers[which].extend(verified);
        stepping.commit(&[(0, 2)]).expect("a commit");
        drafts[which].push(draft(model, 0, 17));
        stepping
            .adapter
            .truncate_seat(&stepping.seat(1), 0)
            .expect("seat 1 cut to nothing");
        let (rows, long) = stepping.seat_rows(1, &text(700, 3), 2, 8_200);
        answers[which].extend(rows);
        drafts[which].push(draft(model, 1, long[2]));
    }
    assert_eq!(answers[0].len(), answers[1].len());
    for (index, (clean_row, poisoned_row)) in answers[0].iter().zip(&answers[1]).enumerate() {
        assert!(
            clean_row == poisoned_row,
            "answer {index}: the poisoned scratch answered another row"
        );
    }
    assert_eq!(drafts[0], drafts[1], "head {with_head}: the drafts");
}

/// **The dense pass's kept working buffers hold nothing a pass reads** (the memory contract's C1.3, step C: the dense pass
/// keeps one scratch a role from pass to pass instead of allocating a set every pass). Two Bielik 7B engines do the same
/// work, one filling every kept working buffer with `0xFF` (a NaN in every float) before each pass takes it: prompts of 300,
/// 40 and 700 tokens (a pass wider than every one before it, then narrower ones again), steps, a batched step of two seats,
/// a verify run with its commit. Every row is the clean engine's, bit for bit, so no kernel reads what an earlier pass left
/// in its buffers.
///
/// **Mutation.** Leave the uploaded tokens or rotary table unwritten, or keep the half copy's conversion state from the last
/// pass: the poisoned engine answers NaN or another row and this fails.
#[test]
#[ignore = "reads the 4.4 GB Bielik 7B file; run with --ignored"]
fn bielik_7b_a_poisoned_pass_scratch_answers_the_clean_rows() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = bielik_7b();
    let seating = || Seating::Bound {
        seats: 2,
        pool_positions: 4096,
    };
    let mut clean = Stepping::open_seated(&path, seating());
    let mut poisoned = Stepping::open_seated(&path, seating());
    let poisoned_model = poisoned.seat(0).model.0.raw;
    executor::backend()
        .with_engine(poisoned_model, |engine, _, _| {
            engine.poison_pass_scratch(true)
        })
        .expect("an engine")
        .expect("a text engine");
    let text = |length: usize, salt: usize| -> Vec<u32> {
        (0..length)
            .map(|index| 100 + ((index * 37 + salt) % 30_000) as u32)
            .collect()
    };
    let mut answers: Vec<Vec<Vec<u8>>> = vec![Vec::new(), Vec::new()];
    for (which, stepping) in [&mut clean, &mut poisoned].into_iter().enumerate() {
        let (rows, tokens) = stepping.seat_rows(0, &text(300, 1), 3, 8_000);
        answers[which].extend(rows);
        let (rows, short) = stepping.seat_rows(1, &text(40, 2), 1, 8_100);
        answers[which].extend(rows);
        let batched = stepping
            .batched(&[(0, tokens[3], 303), (1, short[1], 41)])
            .expect("a batched step");
        answers[which].extend(batched);
        let verified = stepping
            .verify(&[(0, 304, vec![tokens[2], 11, 13, 17])])
            .expect("a verify");
        answers[which].extend(verified);
        stepping.commit(&[(0, 2)]).expect("a commit");
        stepping
            .adapter
            .truncate_seat(&stepping.seat(1), 0)
            .expect("seat 1 cut to nothing");
        let (rows, _) = stepping.seat_rows(1, &text(700, 3), 2, 8_200);
        answers[which].extend(rows);
        // a pass no wider than every one before it allocates nothing: the kept scratch holds the same bytes after it
        let model = stepping.seat(0).model.0.raw;
        let kept = || {
            executor::backend()
                .with_engine(model, |engine, _, _| engine.pass_scratch_bytes())
                .expect("an engine")
                .expect("a dense engine")
        };
        let before = kept();
        stepping
            .adapter
            .truncate_seat(&stepping.seat(0), 0)
            .expect("seat 0 cut to nothing");
        let (rows, _) = stepping.seat_rows(0, &text(40, 4), 1, 8_300);
        answers[which].extend(rows);
        assert!(before > 0, "the kept scratch holds the passes' buffers");
        assert_eq!(kept(), before, "a narrower pass took the kept buffers");
    }
    assert_eq!(answers[0].len(), answers[1].len());
    for (index, (clean_row, poisoned_row)) in answers[0].iter().zip(&answers[1]).enumerate() {
        assert!(
            clean_row == poisoned_row,
            "answer {index}: the poisoned scratch answered another row"
        );
    }
}

/// **The MTP head follows the target across prefill, steps, a verify and its commit, a clear and
/// two seats** (TF-P02-096 S4a). A synthetic head image of Qwen3.5 0.8B's shape (the file has no
/// real head) is attached to the live engine; nothing is claimed of the tokens it drafts except
/// that they are in the vocabulary and the same twice, and that the state the head keeps is the
/// state the invariants say: it can draft exactly when it knows the seat's history to its last
/// position, never while a verify is pending, and not after the seat is cut to zero.
///
/// **Mutations.** Leave the pending hidden state when a pass completes; keep the verify's rows
/// after a commit; skip the reset on a cut to zero: this fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_mtp_head_follows_the_target_through_steps_verify_commit_and_clear() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let mut stepping = Stepping::open_seated(
        &path,
        Seating::Bound {
            seats: 2,
            pool_positions: 1024,
        },
    );
    let model = stepping.seat(0).model.0.raw;
    attach_synthetic_mtp(model, SyntheticHead::Finite);
    let can = |seat: usize| {
        executor::backend()
            .with_engine(model, |engine, _, _| engine.can_draft(seat))
            .expect("an engine")
    };
    let draft = |seat: usize, token: u32, depth: usize| -> Vec<u32> {
        executor::backend()
            .with_engine(model, |engine, device, arena| {
                engine.draft_tokens(device, arena, seat, token, depth)
            })
            .expect("an engine")
            .expect("a draft")
    };
    assert!(!can(0), "a head that has seen nothing cannot draft");

    let prompt: Vec<u32> = (0..20).map(|index| 100 + index * 7).collect();
    let (event, token, _) = stepping.seat_row(0, 0, &prompt, 7001).expect("a prompt");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    assert!(can(0), "after a prefill the head knows the seat");
    let first = draft(0, token, 3);
    assert_eq!(first.len(), 3);
    assert!(
        first
            .iter()
            .all(|t| (*t as usize) < 248_320 || (*t as usize) < 1_000_000)
    );
    assert_eq!(first, draft(0, token, 3), "a draft is the same twice");
    assert!(can(0), "a draft does not move the seat");

    let (event, next, _) = stepping
        .seat_row(0, prompt.len() as u64, &[token], 7002)
        .expect("a step");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    assert!(can(0), "after a step");
    assert_eq!(draft(0, next, 2).len(), 2);

    // A verify: pending seats cannot draft; a commit of a prefix gives the head back.
    let position = prompt.len() as u64 + 1;
    stepping
        .verify(&[(0, position, vec![next, 9, 11, 13])])
        .expect("a verify");
    assert!(!can(0), "a verify-pending seat cannot draft");
    stepping.commit(&[(0, 2)]).expect("a commit");
    assert!(can(0), "after a commit of a prefix");
    assert_eq!(draft(0, 5, 3).len(), 3);
    stepping
        .verify(&[(0, position + 2, vec![5, 6])])
        .expect("a second verify");
    stepping.commit(&[(0, 2)]).expect("a full commit");
    assert!(can(0), "after a full commit");

    // A second seat, stepped in a batch with the first.
    let (event, token_b, _) = stepping
        .seat_row(1, 0, &prompt[..9], 7003)
        .expect("a prompt on seat 1");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    assert!(can(1));
    let batch = stepping
        .batched(&[(0, 3, position + 4), (1, token_b, 9)])
        .expect("a batch");
    assert_eq!(batch.len(), 2);
    assert!(can(0) && can(1), "after a batched step");

    // A cut to zero forgets: the seat starts again and the head follows it from nothing.
    stepping
        .adapter
        .truncate_seat(&stepping.seat(0), 0)
        .expect("truncated");
    assert!(!can(0), "a cleared seat is not known");
    assert!(can(1), "the other seat is untouched");
    let (event, token_c, _) = stepping.seat_row(0, 0, &prompt[..5], 7004).expect("again");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    assert!(can(0), "known again from its new first pass");
    assert_eq!(draft(0, token_c, 1).len(), 1);

    // **Seats drafted in one pass are each seat's own draft, bit for bit.**
    let (event, token_d, _) = stepping
        .seat_row(1, 0, &prompt[..13], 7005)
        .expect("seat 1 again");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    let alone: Vec<Vec<u32>> = [(0, token_c), (1, token_d)]
        .iter()
        .map(|&(seat, token)| {
            executor::backend()
                .with_engine(model, |engine, device, arena| {
                    engine.mtp_batch(device, arena, &[(seat, token)], 3)
                })
                .expect("an engine")
                .expect("a draft")
                .remove(0)
        })
        .collect();
    let together = executor::backend()
        .with_engine(model, |engine, device, arena| {
            engine.mtp_batch(device, arena, &[(0, token_c), (1, token_d)], 3)
        })
        .expect("an engine")
        .expect("a batch draft");
    assert_eq!(
        together, alone,
        "a batch of seats drafts what each drafts alone"
    );
}

/// **A seat the gate let go is drafted no more by the MTP head, and its cache goes at its next pass** (ABI 86, the
/// review of `8bdb5ba7b`, High 5): Qwen3.5 0.8B with a synthetic MTP head and two seats. Seat 1 asks once and steps, so
/// seat 0's draft drafts ahead for it; let go, its draft made ahead is dropped, it cannot draft and its ask answers no
/// proposal; its next pass lets the head's cache of it go, and seat 0's drafts make nothing ahead for it; once its next
/// request starts from zero, the head follows and drafts it again.
///
/// **Mutation caught.** The word reaching the DFlash drafter alone (the adoption before the review): the head's draft
/// made ahead for seat 1 survives the word and this fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_an_mtp_seat_let_go_is_drafted_no_more() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let mut stepping = Stepping::open_seated(
        &path,
        Seating::Bound {
            seats: 2,
            pool_positions: 1024,
        },
    );
    let model = stepping.seat(0).model.0.raw;
    attach_synthetic_mtp(model, SyntheticHead::Finite);
    let can = |seat: usize| {
        executor::backend()
            .with_engine(model, |engine, _, _| engine.can_draft(seat))
            .expect("an engine")
    };
    let view = |seat: usize| {
        executor::backend()
            .with_engine(model, |engine, _, _| engine.mtp_seat_view(seat))
            .expect("an engine")
            .expect("an MTP head")
    };
    let draft = |seat: usize, token: u32, depth: usize| -> Vec<u32> {
        executor::backend()
            .with_engine(model, |engine, device, arena| {
                engine.draft_tokens(device, arena, seat, token, depth)
            })
            .expect("an engine")
            .expect("a draft")
    };
    let step = |stepping: &mut Stepping, seat: u32, first: u64, tokens: &[u32], intent: u64| {
        let (event, token, _) = stepping
            .seat_row(seat, first, tokens, intent)
            .expect("a pass");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        token
    };
    // the greedy token of each row of a batched step (only a batched step notes the target's choices for the head)
    let batch = |stepping: &mut Stepping, steps: &[(u32, u32, u64)]| -> Vec<u32> {
        stepping
            .batched(steps)
            .expect("a batched step")
            .iter()
            .map(|row| {
                let values: Vec<f32> = row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|bytes| f32::from_le_bytes(*bytes))
                    .collect();
                tenta_device::plugin::repr::GreedyPickRepr::of_row(&values)
                    .chosen()
                    .expect("a finite row")
            })
            .collect()
    };
    let prompt: Vec<u32> = (0..20).map(|index| 100 + index * 7).collect();
    let t0 = step(&mut stepping, 0, 0, &prompt, 7101);
    let t1 = step(&mut stepping, 1, 0, &prompt[..13], 7102);
    assert_eq!(draft(1, t1, 3).len(), 3, "seat 1 asks once");
    let picked = batch(&mut stepping, &[(0, t0, 20), (1, t1, 13)]);
    let (u0, u1) = (picked[0], picked[1]);
    assert_eq!(draft(0, u0, 3).len(), 3);
    assert!(
        view(1).0,
        "seat 0's draft drafted ahead for seat 1, so this says something"
    );

    executor::backend()
        .with_engine(model, |engine, _, _| engine.let_go_drafting(1))
        .expect("an engine")
        .expect("the seat let go");
    assert!(
        !view(1).0,
        "the draft made ahead for the seat let go was dropped"
    );
    assert!(!can(1), "a seat let go cannot draft");
    assert!(
        draft(1, u1, 3).is_empty(),
        "a seat let go is answered no proposal"
    );
    assert!(view(1).1 > 0, "nothing is settled at the word");

    let picked = batch(&mut stepping, &[(0, u0, 21), (1, u1, 14)]);
    assert_eq!(view(1).1, 0, "its next pass let the head's cache of it go");
    assert_eq!(draft(0, picked[0], 3).len(), 3);
    assert!(!view(1).0, "no draft is made ahead for a seat let go");

    stepping
        .adapter
        .truncate_seat(&stepping.seat(1), 0)
        .expect("truncated");
    let x1 = step(&mut stepping, 1, 0, &prompt[..9], 7106);
    assert!(can(1), "its next request is followed again");
    assert_eq!(draft(1, x1, 3).len(), 3, "and drafted again");
}

/// **A drafter whose rows name no token proposes nothing and changes no committed token** (the one
/// pick rule, `GreedyPickRepr::of_row`, on the drafter): Qwen3.5 0.8B with a synthetic MTP head, or
/// a synthetic DFlash drafter, whose every logit is NaN (norm weights of NaN) drafts an empty
/// proposal on every round, never a made-up token; and a twin without a drafter, run through the
/// same prompts and the same verify and commit rounds (each round verifying the drafter's proposal,
/// every other one with a run the test proposes beside it, a second seat stepping in the same pass,
/// so the drafter's record of the target's choices is written), commits the same tokens, round for
/// round.
///
/// **Mutation.** Answer token 0 (or any token) for a row of nothing but NaN, or let the drafter's
/// follow passes move the target's rows: this fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_an_mtp_head_of_nan_rows_proposes_nothing_and_commits_the_headless_tokens() {
    run_a_drafter_of_nan_rows_proposes_nothing(|model| {
        attach_synthetic_mtp(model, SyntheticHead::Nan);
    });
}

/// The DFlash twin of [`qwen35_an_mtp_head_of_nan_rows_proposes_nothing_and_commits_the_headless_tokens`]:
/// a synthetic DFlash drafter of NaN norm weights, attached with a whole ring.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_a_dflash_drafter_of_nan_rows_proposes_nothing_and_commits_the_headless_tokens() {
    run_a_drafter_of_nan_rows_proposes_nothing(|model| {
        let vocabulary = executor::backend()
            .with_engine(model, |engine, _, _| engine.dflash_vocabulary())
            .expect("an engine");
        let (shape, image) = synthetic_dflash(vocabulary, SyntheticHead::Nan);
        executor::backend()
            .with_engine(model, |engine, device, _| {
                engine.attach_dflash_ring(device, &image, &shape, 2048, 1280)
            })
            .expect("an engine")
            .expect("the drafter attaches to an empty engine");
    });
}

/// The body of the two tests above: `attach` gives the headed twin's model its drafter.
fn run_a_drafter_of_nan_rows_proposes_nothing(attach: impl FnOnce(u64)) {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let seating = || Seating::Bound {
        seats: 2,
        pool_positions: 1024,
    };
    let mut plain = Stepping::open_seated(&path, seating());
    let mut headed = Stepping::open_seated(&path, seating());
    let model = headed.seat(0).model.0.raw;
    attach(model);
    let draft = |seat: usize, token: u32, depth: usize| -> Vec<u32> {
        executor::backend()
            .with_engine(model, |engine, device, arena| {
                engine.draft_tokens(device, arena, seat, token, depth)
            })
            .expect("an engine")
            .expect("a draft")
    };
    let prompts: [Vec<u32>; 2] = [
        (0..20).map(|index| 100 + index * 7).collect(),
        (0..9).map(|index| 300 + index * 11).collect(),
    ];
    let mut tokens = [0_u32; 2];
    let mut positions = [0_u64; 2];
    let mut intent = 9100_u64;
    for (seat, prompt) in prompts.iter().enumerate() {
        let mut answered = Vec::new();
        for stepping in [&mut plain, &mut headed] {
            intent += 1;
            let (event, token, _) = stepping
                .seat_row(seat as u32, 0, prompt, intent)
                .expect("a prompt");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            answered.push(token);
        }
        assert_eq!(answered[0], answered[1], "seat {seat}: the prompt's token");
        tokens[seat] = answered[0];
        positions[seat] = prompt.len() as u64;
    }
    let mut committed = 0;
    for round in 0..6_usize {
        let proposal = draft(0, tokens[0], 3);
        assert!(
            proposal.is_empty(),
            "round {round}: a head whose rows hold no number proposed {proposal:?}"
        );
        // Seat 0 verifies the head's proposal behind its token; every other round the test
        // proposes three tokens of its own, so a multi-row verify and a partial commit run too.
        let mut run = vec![tokens[0]];
        run.extend(proposal);
        if round % 2 == 1 {
            run.extend([9, 11, 13]);
        }
        let runs = vec![
            (0_u32, positions[0], run.clone()),
            (1_u32, positions[1], vec![tokens[1]]),
        ];
        // Per twin: seat 0's picks of its accepted rows, then seat 1's pick.
        let mut rounds: Vec<(Vec<u32>, u32)> = Vec::new();
        for stepping in [&mut plain, &mut headed] {
            let (rows, picks) = stepping
                .verify_greedy_of(&runs, &[1, 1])
                .expect("verify_greedy");
            assert!(rows.is_empty(), "every run flagged");
            let picks: Vec<u32> = picks.iter().map(|pick| pick.token).collect();
            assert!(
                picks.iter().all(|token| (*token as usize) < 248_320),
                "round {round}: every target row names a token"
            );
            // The first row is accepted, then each whose proposal its previous row's pick names.
            let mut kept = 1;
            while kept < run.len() && run[kept] == picks[kept - 1] {
                kept += 1;
            }
            stepping
                .commit(&[(0, kept as u64), (1, 1)])
                .expect("a commit");
            rounds.push((picks[..kept].to_vec(), picks[run.len()]));
        }
        assert_eq!(
            rounds[0], rounds[1],
            "round {round}: the committed tokens with and without a head"
        );
        let (seat0, seat1) = &rounds[0];
        positions[0] += seat0.len() as u64;
        positions[1] += 1;
        tokens[0] = *seat0.last().expect("one accepted row");
        tokens[1] = *seat1;
        committed += seat0.len() + 1;
    }
    assert!(committed >= 12, "six rounds of two seats");
}

/// **A head started at a position follows the seat from there, and drafts from what it keeps**
/// (a seat attached to a snapshot or imported from an image never ran its first positions through
/// this engine). Qwen3.5 0.8B with the synthetic head: seat 0 follows a 40-token prompt from
/// zero; seat 1 runs the same first 32 tokens, has the head started at 32 (what an attach or an
/// import does), then runs the rest. The head cannot draft for seat 1 until the next pass has
/// given it a pending state; its rows from then on are seat 0's rows from position 32, bit for
/// bit, at physical rows from zero; and a draft reads only those rows (poisoning the cache from
/// the first tentative row on changes no proposal).
///
/// **Mutations.** Append the follow's rows at the logical position instead of the physical row;
/// read the attention history without the base; append the draft's rows at the logical position:
/// this fails. (Leaving the base set on a cut to zero is not caught: the next first pass clears it
/// as well.)
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_mtp_head_started_at_a_position_follows_from_there() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let mut stepping = Stepping::open_seated(
        &path,
        Seating::Bound {
            seats: 2,
            pool_positions: 1024,
        },
    );
    let model = stepping.seat(0).model.0.raw;
    attach_synthetic_mtp(model, SyntheticHead::Finite);
    let can = |seat: usize| {
        executor::backend()
            .with_engine(model, |engine, _, _| engine.can_draft(seat))
            .expect("an engine")
    };
    let draft = |seat: usize, token: u32| -> Vec<u32> {
        executor::backend()
            .with_engine(model, |engine, device, arena| {
                engine.draft_tokens(device, arena, seat, token, 3)
            })
            .expect("an engine")
            .expect("a draft")
    };
    let rows = |seat: usize| {
        executor::backend()
            .with_engine(model, |engine, _, _| engine.head_rows(seat))
            .expect("an engine")
            .expect("a head")
    };
    let mut intent = 7100_u64;
    let mut run = |stepping: &mut Stepping, seat: u32, first: u64, tokens: &[u32]| -> u32 {
        intent += 1;
        let (event, token, _) = stepping
            .seat_row(seat, first, tokens, intent)
            .expect("a pass");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        token
    };
    let prompt: Vec<u32> = (0..40).map(|index| 100 + index * 7).collect();

    // Seat 0 follows from zero: the prompt in two passes, then three steps.
    run(&mut stepping, 0, 0, &prompt[..32]);
    let mut next = run(&mut stepping, 0, 32, &prompt[32..]);
    let mut fed = Vec::new();
    for step in 0..3_u64 {
        fed.push(next);
        next = run(&mut stepping, 0, 40 + step, &[next]);
    }
    // Seat 1 runs the same first 32 positions, then the head is started there.
    run(&mut stepping, 1, 0, &prompt[..32]);
    executor::backend()
        .with_engine(model, |engine, _, _| engine.start_head_at(1, 32))
        .expect("an engine");
    assert!(!can(1), "a started head has no pending state yet");
    run(&mut stepping, 1, 32, &prompt[32..]);
    assert!(can(1), "the next pass gives it one");
    let mut again = next;
    for (step, token) in fed.iter().enumerate() {
        again = run(&mut stepping, 1, 40 + step as u64, &[*token]);
    }
    assert_eq!(again, next, "the target is the same on both seats");

    // The rows from position 32 are the same bytes, at physical rows from zero.
    let (base_a, len_a, keys_a, values_a) = rows(0);
    let (base_b, len_b, keys_b, values_b) = rows(1);
    assert_eq!((base_a, base_b), (0, 32));
    assert_eq!(
        len_a, len_b,
        "both heads know the seat to its last position"
    );
    assert_eq!(len_a, 42);
    let kv = keys_a.len() / len_a;
    assert_eq!(keys_b.len(), (len_b - 32) * kv);
    for (name, whole, tail) in [("keys", &keys_a, &keys_b), ("values", &values_a, &values_b)] {
        assert!(
            whole[32 * kv..]
                .iter()
                .zip(tail)
                .all(|(left, right)| left.to_bits() == right.to_bits()),
            "{name} from position 32 differ"
        );
    }

    // A draft reads only the rows it should: the tentative region and what lies beyond are
    // overwritten or unread, so poisoning them from the first tentative row changes nothing.
    let clean = draft(1, next);
    assert_eq!(clean.len(), 3);
    assert_eq!(clean, draft(1, next), "a draft is the same twice");
    executor::backend()
        .with_engine(model, |engine, _, _| {
            engine.poison_head_from(1, len_b - 32);
        })
        .expect("an engine");
    assert_eq!(
        draft(1, next),
        clean,
        "a draft read past the rows the head keeps"
    );

    // A cut to zero forgets the base: the seat starts again from nothing.
    stepping
        .adapter
        .truncate_seat(&stepping.seat(1), 0)
        .expect("truncated");
    assert!(!can(1));
    run(&mut stepping, 1, 0, &prompt[..9]);
    assert!(can(1));
    assert_eq!(rows(1).0, 0, "a cut to zero leaves no base");
}

/// **A DFlash drafter of random weights for the 0.8B target**: a shape and its sealed image, the
/// same bytes every time (norm weights of NaN for [`SyntheticHead::Nan`], so every row it drafts
/// names no token). It drafts nothing meaningful; its context and its determinism are what the
/// tests check.
fn synthetic_dflash(
    vocabulary: usize,
    head: SyntheticHead,
) -> (tenta_execution_artifact::DFlashShape, Vec<u8>) {
    synthetic_dflash_of(vocabulary, head, 1024)
}

/// [`synthetic_dflash`] for a target `model_dim` wide.
pub(crate) fn synthetic_dflash_of(
    vocabulary: usize,
    head: SyntheticHead,
    model_dim: usize,
) -> (tenta_execution_artifact::DFlashShape, Vec<u8>) {
    use tenta_execution_artifact::{
        DFlashLayout, DFlashShape, DFlashVector, dflash_q8_step_offset,
    };
    let shape = DFlashShape {
        model_dim,
        hidden_dim: 2 * model_dim,
        block_size: 8,
        mask_token: 248_070,
        target_layers: vec![3, 7, 11, 15, 19],
        layers: 2,
        heads: 8,
        kv_heads: 2,
        head_dim: 128,
        rope_base: 1.0e7,
        epsilon: 1e-6,
        conv_group: 16,
        radius: 100,
        vocabulary: vocabulary as u32,
        selector: None,
        windows: Vec::new(),
        never_proposed: Vec::new(),
    };
    let layout = DFlashLayout::of(&shape).expect("a layout");
    let mut image = vec![0_u8; layout.total_bytes()];
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for (_, _, placed) in layout.matrices() {
        let steps = placed.columns / 256;
        for row in 0..placed.rows {
            for step in 0..steps {
                let at = placed.offset + dflash_q8_step_offset(row, step, steps);
                for scale in 0..8 {
                    image[at + 2 * scale..at + 2 * scale + 2]
                        .copy_from_slice(&0x0C00_u16.to_le_bytes());
                }
                for byte in &mut image[at + 16..at + 272] {
                    *byte = (next() >> 24) as u8;
                }
            }
        }
    }
    for (kind, _, placed) in layout.vectors() {
        let value = match kind {
            DFlashVector::MixerPreConv
            | DFlashVector::MixerPostConv
            | DFlashVector::MlpPreConv
            | DFlashVector::MlpPostConv => 0.25_f32,
            _ if head == SyntheticHead::Nan => f32::NAN,
            _ => 1.0,
        };
        for element in 0..placed.elements {
            image[placed.offset + 4 * element..placed.offset + 4 * element + 4]
                .copy_from_slice(&value.to_le_bytes());
        }
    }
    (shape, image)
}

/// **A prompt's passes the DFlash ring will not hold at the prompt's end are passed over, and the
/// drafts after the prompt are the same** (ABI 48 `prompt_end`, TF-P02-104, 2026-11-14): a synthetic
/// DFlash drafter 5,120 wide on the 27B with a ring of 256 positions keeping 128; a prompt of 1,000
/// tokens through the `prefill_rows` word (seven chunks of 128 beside another seat's deciding prompt,
/// then a deciding one of 104, each told the prompt ends at 1,000) passes over the first five (each ends at least 256 positions before
/// 1,000) and follows the rest; drafted after it, and again after a step,
/// the proposals equal the same prompt followed whole.
#[test]
#[ignore = "reads the 16.8 GB Qwen 3.8 27B Q4_K_M file; run with --ignored"]
fn qwen38_27b_dflash_passes_over_what_its_ring_will_not_hold_at_the_prompts_end() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let run = |told: bool| -> (Vec<Vec<u32>>, usize) {
        executor::reset();
        let path = PathBuf::from(tenta_test_models::path("")).join("bench/qwen38-27b-Q4_K_M.gguf");
        assert!(path.is_file(), "the test needs {}", path.display());
        let mut stepping = Stepping::open_seated(
            &path,
            Seating::Bound {
                seats: 2,
                pool_positions: 2048,
            },
        );
        let model = stepping.seat(0).model.0.raw;
        let vocabulary = executor::backend()
            .with_engine(model, |engine, _, _| engine.dflash_vocabulary())
            .expect("an engine");
        let (shape, image) = synthetic_dflash_of(vocabulary, SyntheticHead::Finite, 5120);
        executor::backend()
            .with_engine(model, |engine, device, _| {
                engine.attach_dflash_ring(device, &image, &shape, 256, 128)
            })
            .expect("an engine")
            .expect("the drafter attaches to an empty engine");
        const PROMPT: usize = 1000;
        let prompt: Vec<u32> = (0..PROMPT as u32)
            .map(|index| 100 + (index * 7) % 5000)
            .collect();
        // Seat 0's prompt through `prefill_rows`, a chunk a call (a call holds one chunk a seat):
        // seven chunks of 128 that decide nothing, each beside a one-token deciding prompt of seat 1
        // (a call that decides nothing is refused), then the last 104 that decide; seat 0's chunks are
        // told the prompt ends at 1,000 (or at their own end).
        let told_end = told.then_some(PROMPT as u64);
        let mut rows = Vec::new();
        for (index, chunk) in prompt.chunks(128).enumerate() {
            let at = (index * 128) as u64;
            let last = (index + 1) * 128 >= PROMPT;
            let mut call = vec![(0, last, at, chunk.to_vec())];
            if !last {
                call.push((1, true, 0, vec![7]));
            }
            rows = stepping
                .prefill_rows_ending(&call, &[told_end])
                .unwrap_or_else(|why| panic!("prompt chunk {index} told={told}: {why:?}"));
        }
        let token = rows[0]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .enumerate()
            .fold((0_usize, f32::NEG_INFINITY), |best, (index, value)| {
                if value > best.1 { (index, value) } else { best }
            })
            .0 as u32;
        let batch = |requests: &[(usize, u32)], want: usize| -> Vec<Vec<u32>> {
            executor::backend()
                .with_engine(model, |engine, device, arena| {
                    engine.dflash_batch(device, arena, requests, want)
                })
                .expect("an engine")
                .expect("a draft")
        };
        let passed_over = executor::backend()
            .with_engine(model, |engine, _, _| engine.drafter_passed_over())
            .expect("an engine");
        assert_eq!(passed_over, if told { 5 } else { 0 }, "passes passed over");
        let mut drafted = batch(&[(0, token)], 7);
        let (event, next, _) = stepping
            .seat_row(0, PROMPT as u64, &[token], 9600)
            .expect("a step");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        drafted.extend(batch(&[(0, next)], 7));
        (drafted, next as usize)
    };
    let (whole, next_whole) = run(false);
    let (passed, next_passed) = run(true);
    assert_eq!(next_whole, next_passed, "the target answers alike");
    assert!(whole.iter().all(|tokens| tokens.len() == 7), "{whole:?}");
    assert_eq!(passed, whole, "passing over changed the drafts");
}

/// **A seat's prompt end is its prefill call's alone** (the review of 41714fdc0, its High; ABI 48): Gemma 4 E2B with a
/// synthetic DFlash drafter whose ring holds 256 positions. Seat 0 first takes a prompt of 1,000 tokens through the
/// `prefill_rows` word, told it ends at 1,000, so its follows skip the rows below 744; then, as a released and reacquired
/// seat, a prompt of 128 tokens from position zero through `TFS2`, which names no prompt end. That prompt's rows are
/// all followed, and the drafts after it, and the target's token, are those of a fresh seat given the same 128 tokens.
///
/// **Mutation.** Keep a call's note past it (`note_prompt_end(index, None)` left out of `seat_words`): the reused
/// seat's 128 rows are taken as below the first prompt's window, skipped, and its drafts read the ring's stale rows.
#[test]
#[ignore = "needs the Metal device and bench/gemma-4-E2B_q4_0-it.gguf of the test models"]
fn a_gemma4_seats_prompt_end_is_its_calls_alone() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let run = |reused: bool| -> (Vec<Vec<u32>>, u32) {
        executor::reset();
        let path =
            PathBuf::from(tenta_test_models::path("")).join("bench/gemma-4-E2B_q4_0-it.gguf");
        assert!(path.is_file(), "the test needs {}", path.display());
        let mut stepping = Stepping::open_seated(
            &path,
            Seating::Bound {
                seats: 2,
                pool_positions: 2048,
            },
        );
        let model = stepping.seat(0).model.0.raw;
        let (vocabulary, hidden) = executor::backend()
            .with_engine(model, |engine, _, _| {
                (engine.dflash_vocabulary(), engine.dflash_hidden())
            })
            .expect("an engine");
        let (shape, image) = synthetic_dflash_of(vocabulary, SyntheticHead::Finite, hidden);
        executor::backend()
            .with_engine(model, |engine, device, _| {
                engine.attach_dflash_ring(device, &image, &shape, 256, 128)
            })
            .expect("an engine")
            .expect("the drafter attaches to an empty engine");
        if reused {
            const FIRST: usize = 1000;
            let first: Vec<u32> = (0..FIRST as u32)
                .map(|index| 100 + (index * 11) % 5000)
                .collect();
            for (index, chunk) in first.chunks(128).enumerate() {
                let at = (index * 128) as u64;
                let last = (index + 1) * 128 >= FIRST;
                let mut call = vec![(0, last, at, chunk.to_vec())];
                if !last {
                    call.push((1, true, 0, vec![7]));
                }
                stepping
                    .prefill_rows_ending(&call, &[Some(FIRST as u64)])
                    .unwrap_or_else(|why| panic!("the first prompt's chunk {index}: {why:?}"));
            }
        }
        let prompt: Vec<u32> = (0..128_u32).map(|index| 300 + (index * 7) % 4000).collect();
        let (event, token, _) = stepping
            .seat_row(0, 0, &prompt, 9700)
            .expect("the second prompt");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        let drafted = executor::backend()
            .with_engine(model, |engine, device, arena| {
                engine.dflash_batch(device, arena, &[(0, token)], 7)
            })
            .expect("an engine")
            .expect("a draft");
        (drafted, token)
    };
    let (fresh, fresh_token) = run(false);
    let (reused, reused_token) = run(true);
    assert_eq!(reused_token, fresh_token, "the target answers alike");
    assert!(fresh.iter().all(|tokens| tokens.len() == 7), "{fresh:?}");
    assert_eq!(
        reused, fresh,
        "the reused seat's drafts read another prompt's end"
    );
}

/// **DFlash's rings are a pool, and which ring a seat holds moves no bit** (TF-P02-104, 2026-11-14):
/// three seats over a pool of two rings. Seats 0 and 1 take the two rings with their prompts; seat 2's
/// prompt finds the pool dry (both were followed just now) and is not followed, so it cannot draft.
/// Once seat 0 has been idle for `RING_RECLAIM_PASSES` target passes, a new prompt of seat 2 takes
/// seat 0's ring, and seat 0, its context forgotten, drafts no more. Seat 2's drafts on the reclaimed
/// ring, and seat 1's beside them, equal those of the same steps over a pool of three rings, where seat
/// 2 holds a ring of its own and nothing is reclaimed.
///
/// **Mutation.** Address a ring by its seat instead of by the ring the seat holds, or keep the
/// reclaimed seat's context: the drafts differ or seat 0 still drafts, and this fails.
#[test]
#[ignore = "needs the Metal device and bench/qwen38-27b-Q4_K_M.gguf of the test models"]
fn qwen38_27b_dflash_rings_are_a_pool_and_a_ring_moves_no_bit() {
    use tenta_pool_runtime::RING_RECLAIM_PASSES;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    type RingHolds = Vec<(Option<usize>, usize, Option<usize>)>;
    let run = |rings: usize| -> (Vec<Vec<u32>>, RingHolds) {
        executor::reset();
        let path = PathBuf::from(tenta_test_models::path("")).join("bench/qwen38-27b-Q4_K_M.gguf");
        assert!(path.is_file(), "the test needs {}", path.display());
        let mut stepping = Stepping::open_seated(
            &path,
            Seating::Bound {
                seats: 3,
                pool_positions: 1536,
            },
        );
        let model = stepping.seat(0).model.0.raw;
        let vocabulary = executor::backend()
            .with_engine(model, |engine, _, _| engine.dflash_vocabulary())
            .expect("an engine");
        let (shape, image) = synthetic_dflash_of(vocabulary, SyntheticHead::Finite, 5120);
        executor::backend()
            .with_engine(model, |engine, device, _| {
                engine.attach_dflash_pool(device, &image, &shape, (160, 112), rings)
            })
            .expect("an engine")
            .expect("the drafter attaches to an empty engine");
        let rings_of = |seat: usize| {
            executor::backend()
                .with_engine(model, |engine, _, _| engine.dflash_ring_of(seat))
                .expect("an engine")
        };
        let batch = |requests: &[(usize, u32)], want: usize| -> Vec<Vec<u32>> {
            executor::backend()
                .with_engine(model, |engine, device, arena| {
                    engine.dflash_batch(device, arena, requests, want)
                })
                .expect("an engine")
                .expect("a draft")
        };
        let can_draft = |seat: usize| {
            executor::backend()
                .with_engine(model, |engine, _, _| engine.can_draft(seat))
                .expect("an engine")
        };
        let prompt: Vec<u32> = (0..40).map(|index| 100 + index * 7).collect();
        let mut next = [0_u32; 3];
        let mut at = [0_u64; 3];
        let prompt_of = |stepping: &mut Stepping, seat: usize, length: usize, tag: u64| {
            let (event, token, _) = stepping
                .seat_row(seat as u32, 0, &prompt[..length], tag)
                .expect("a prompt");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            (token, length as u64)
        };
        let step = |stepping: &mut Stepping,
                    seat: usize,
                    next: &mut [u32; 3],
                    at: &mut [u64; 3],
                    tag: u64| {
            // a drafting seat's host asks its drafts (the shared idle rule lets a seat that asks nothing go)
            executor::backend()
                .with_engine(model, |engine, _, _| engine.note_dflash_asked(seat))
                .expect("an engine");
            let (event, token, _) = stepping
                .seat_row(seat as u32, at[seat], &[next[seat]], tag)
                .unwrap_or_else(|why| panic!("seat {seat} at {}: {why:?}", at[seat]));
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            next[seat] = token;
            at[seat] += 1;
        };
        let mut seen = Vec::new();
        for seat in 0..2 {
            (next[seat], at[seat]) =
                prompt_of(&mut stepping, seat, 20 + seat * 5, 9000 + seat as u64);
        }
        // seat 2's first prompt: dry over two rings (nothing idle yet), its own ring over three
        (next[2], at[2]) = prompt_of(&mut stepping, 2, 12, 9002);
        seen.push(rings_of(2));
        seen.push((Some(usize::from(can_draft(2))), 0, None));
        // seat 0 idles while seat 1 steps past the reclaim limit
        for tag in 0..=RING_RECLAIM_PASSES {
            step(&mut stepping, 1, &mut next, &mut at, 9100 + tag);
        }
        // seat 2 starts again from zero (its seat reused whole): it takes seat 0's ring where it must
        (next[2], at[2]) = prompt_of(&mut stepping, 2, 33, 9200);
        seen.push(rings_of(2));
        seen.push(rings_of(0));
        seen.push((Some(usize::from(can_draft(0))), 0, None));
        for tag in 0..6 {
            step(&mut stepping, 2, &mut next, &mut at, 9300 + 2 * tag);
            step(&mut stepping, 1, &mut next, &mut at, 9301 + 2 * tag);
        }
        let mut drafts = batch(&[(2, next[2])], 6);
        drafts.extend(batch(&[(1, next[1]), (2, next[2])], 6));
        (drafts, seen)
    };
    let (pooled, seen) = run(2);
    assert_eq!(
        seen[0],
        (None, 2, None),
        "seat 2 finds two rings held and none idle"
    );
    assert_eq!(seen[1].0, Some(0), "a seat no ring holds does not draft");
    assert_eq!(
        seen[2],
        (Some(0), 2, Some(33)),
        "seat 2 takes idle seat 0's ring"
    );
    assert_eq!(
        seen[3],
        (None, 2, None),
        "seat 0's context went with its ring"
    );
    assert_eq!(seen[4].0, Some(0), "and it drafts no more");
    let (own, seen) = run(3);
    assert_eq!(
        seen[0],
        (Some(2), 3, Some(12)),
        "over three rings seat 2 holds its own"
    );
    assert_eq!(
        seen[2],
        (Some(2), 3, Some(33)),
        "and keeps it again from zero"
    );
    assert_eq!(
        seen[3],
        (Some(0), 3, Some(20)),
        "seat 0 keeps its ring and its context"
    );
    assert_eq!(
        pooled, own,
        "a ring reclaimed and a ring of its own draft the same tokens"
    );
    assert!(pooled.iter().all(|draft| !draft.is_empty()));
}

/// **The DFlash drafter's planned follows draft what its direct follows draft** (TF-P02-104,
/// 2026-11-13): two seats take prompts, then 300 one-token steps in turn (short passes, captured into
/// the stash and followed together, crossing a full stash's flush), a verify that keeps a prefix and
/// commits (a rewrite of planned positions), and draft alone and together; the same with every
/// follow at once (`drafter_stash_off`) answers the same proposals, and the ring of a seat slides
/// (a ring of 160 positions keeping 112) on the way.
#[test]
#[ignore = "reads the 16.8 GB Qwen 3.8 27B Q4_K_M file; run with --ignored"]
fn qwen38_27b_dflash_planned_follows_draft_what_direct_follows_draft() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let run = |stash_off: bool| -> Vec<Vec<u32>> {
        executor::reset();
        let path = PathBuf::from(tenta_test_models::path("")).join("bench/qwen38-27b-Q4_K_M.gguf");
        assert!(path.is_file(), "the test needs {}", path.display());
        let mut stepping = Stepping::open_seated(
            &path,
            Seating::Bound {
                seats: 2,
                pool_positions: 1536,
            },
        );
        let model = stepping.seat(0).model.0.raw;
        let vocabulary = executor::backend()
            .with_engine(model, |engine, _, _| engine.dflash_vocabulary())
            .expect("an engine");
        let (shape, image) = synthetic_dflash_of(vocabulary, SyntheticHead::Finite, 5120);
        executor::backend()
            .with_engine(model, |engine, device, _| {
                engine.attach_dflash_ring(device, &image, &shape, 160, 112)?;
                engine.drafter_stash_off(stash_off);
                Ok::<(), crate::refusal::AppleRefusal>(())
            })
            .expect("an engine")
            .expect("the drafter attaches to an empty engine");
        let batch = |requests: &[(usize, u32)], want: usize| -> Vec<Vec<u32>> {
            executor::backend()
                .with_engine(model, |engine, device, arena| {
                    engine.dflash_batch(device, arena, requests, want)
                })
                .expect("an engine")
                .expect("a draft")
        };
        let prompt: Vec<u32> = (0..30).map(|index| 100 + index * 7).collect();
        let mut next = [0_u32; 2];
        let mut at = [0_u64; 2];
        for seat in 0..2_usize {
            let (event, token, _) = stepping
                .seat_row(seat as u32, 0, &prompt[..20 + seat * 5], 9000 + seat as u64)
                .expect("a prompt");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            next[seat] = token;
            at[seat] = (20 + seat * 5) as u64;
        }
        for step in 0..300_u64 {
            let seat = (step % 2) as usize;
            // a drafting seat's host asks its drafts (the shared idle rule lets a seat that asks nothing go)
            executor::backend()
                .with_engine(model, |engine, _, _| engine.note_dflash_asked(seat))
                .expect("an engine");
            let (event, token, _) = stepping
                .seat_row(seat as u32, at[seat], &[next[seat]], 9100 + step)
                .expect("a step");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            next[seat] = token;
            at[seat] += 1;
        }
        let planned_rows = executor::backend()
            .with_engine(model, |engine, _, _| engine.drafter_planned_rows())
            .expect("an engine");
        assert_eq!(
            planned_rows > 0,
            !stash_off,
            "the steps' follows are planned exactly when the stash is on ({planned_rows} rows)"
        );
        stepping
            .verify(&[(0, at[0], vec![next[0], 9, 11, 13])])
            .expect("a verify");
        stepping.commit(&[(0, 2)]).expect("a commit");
        let mut drafted = Vec::new();
        drafted.extend(batch(&[(0, 5)], 7));
        drafted.extend(batch(&[(1, next[1])], 7));
        drafted.extend(batch(&[(0, 5), (1, next[1])], 7));
        drafted
    };
    let planned = run(false);
    let direct = run(true);
    assert_eq!(planned.len(), 4);
    assert!(
        planned.iter().all(|tokens| tokens.len() == 7),
        "{planned:?}"
    );
    assert_eq!(
        planned, direct,
        "the planned follows drafted other proposals"
    );
}

/// **The DFlash drafter makes what its price lists** (the memory contract's C6 for the drafter's part; the flat 384 MiB
/// allowance the host charged priced the published Bielik drafter 0.33 GB past what its passes hold). Qwen3.5 0.8B under
/// one byte budget with a synthetic drafter:
/// - the attach allocates the image, the slide stage and one ring, the ring a record of `P`, each in whole pages;
/// - a context follow of a whole prompt pass makes exactly `dflash_follow_buffer_bytes` at the pass's rows, beside
///   the rows the pass captured (`dflash_capture_bytes`);
/// - the attach makes the stash (`dflash_stash_bytes`), which a short pass captures into;
/// - a draft pass of every seat, whole blocks, makes exactly `dflash_draft_buffer_bytes`;
/// - `dflash_working_bytes` is the two passes' sums together (both sets are kept from pass to pass) and
///   `dflash_fixed_past_image_bytes` the stage, the stash and that, to the byte;
/// - a second draft pass, and the follow of batched steps' rows with the draft after it, allocate no buffer.
///
/// **Mutation.** Add a role to a pass, widen one, price the follow without its capture, or put the allowance back: a
/// figure moves and this fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_a_dflash_drafter_makes_what_its_price_lists() {
    use crate::dspine::{
        DFLASH_KEPT, DFLASH_RING, dflash_capture_bytes, dflash_draft_buffer_bytes,
        dflash_fixed_past_image_bytes, dflash_follow_buffer_bytes, dflash_stash_bytes,
        dflash_working_bytes,
    };
    use tenta_device::plugin::repr::precision_role as role;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let seats = 4_u32;
    let accounting = PrecisionRoleRepr::request(
        role::POOL_ACCOUNTING,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [1, 0, 0, 0],
    );
    let mut stepping = Stepping::open_planned(
        &qwen35("Qwen3.5-0.8B-Q4_K_M.gguf"),
        Placing::Whole,
        Seating::OneBudget {
            seats,
            bytes: 2 << 30,
        },
        &[accounting],
        &[],
    );
    let model = stepping.seat(0).model.0.raw;
    let vocabulary = executor::backend()
        .with_engine(model, |engine, _, _| engine.dflash_vocabulary())
        .expect("an engine");
    let (shape, image) = synthetic_dflash(vocabulary, SyntheticHead::Finite);
    let metal = crate::device::MetalDevice::open_default().expect("the device");
    let page = |bytes: usize| bytes.max(4).next_multiple_of(16 << 10) as u64;
    let pages = |list: Vec<usize>| list.into_iter().map(page).collect::<Vec<u64>>();
    let made = || {
        executor::backend()
            .with_engine(model, |engine, _, _| engine.dflash_made())
            .expect("an engine")
            .expect("a drafter")
    };

    // the attach: the image, the stage, one ring and the passes' own buffers and the capture at their widest
    let before = metal.device_allocated_bytes() as u64;
    executor::backend()
        .with_engine(model, |engine, device, _| {
            engine.attach_dflash_ring(device, &image, &shape, DFLASH_RING, DFLASH_KEPT)
        })
        .expect("an engine")
        .expect("the drafter attaches to an empty engine");
    let attached = metal.device_allocated_bytes() as u64 - before;
    let row = shape.kv_width() * 2;
    let ring = 2 * shape.layers as u64 * page(DFLASH_RING * row);
    let (_, _, stash, stage) = made();
    // over a hybrid target the attach makes the planned follows' stash too (its charge, 2026-12-04)
    let stash_bytes = dflash_stash_bytes(shape.target_layers.len(), shape.model_dim);
    assert_eq!(
        (stash, stage),
        (stash_bytes, page(DFLASH_KEPT * row)),
        "the attach cuts the stage and the stash"
    );
    assert_eq!(
        attached,
        page(image.len())
            + stage
            + ring
            + page(stash_bytes as usize)
            + crate::dspine::dflash_working_bytes(
                &shape,
                seats as usize,
                PROMPT_PASS.load(std::sync::atomic::Ordering::Relaxed) as usize,
            )
            // the second capture, which a prompt pass cut by its layers writes its taps into
            + crate::dspine::dflash_cut_capture_bytes(
                &shape,
                PROMPT_PASS.load(std::sync::atomic::Ordering::Relaxed) as usize,
                0,
            ),
        "the attach allocates the image, the stage, one ring, the stash, the passes' buffers and the cut pass's capture"
    );

    // a whole prompt pass on the first seat: its follow and the rows the pass captured
    for slot in 0..seats {
        let taken = stepping
            .adapter
            .acquire_seat(&stepping.seat(0))
            .expect("a seat");
        assert_eq!((taken.seat, taken.exhausted), (slot, 0));
    }
    let pass = PROMPT_PASS.load(std::sync::atomic::Ordering::Relaxed) as usize;
    let prompt: Vec<u32> = (0..pass)
        .map(|index| 1 + (index as u32 * 29) % 30_000)
        .collect();
    let mut tokens = Vec::new();
    let (event, token, _) = stepping.seat_row(0, 0, &prompt, 9_701).expect("a prompt");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    tokens.push(token);
    let (follow, _, stash, _) = made();
    let (capture, follow) = (follow[0], follow[1..].to_vec());
    assert_eq!(
        follow,
        pages(dflash_follow_buffer_bytes(&shape, pass)),
        "the follow of a whole pass makes its list"
    );
    assert_eq!(
        stash, stash_bytes,
        "a whole pass captures into no stash: it stays as made"
    );
    assert_eq!(
        capture,
        page(dflash_capture_bytes(&shape, pass)),
        "the pass captured every drafter layer's rows for the follow"
    );

    // short prompts on the other seats cut the stash
    for slot in 1..seats {
        let (event, token, _) = stepping
            .seat_row(slot, 0, &prompt[..16], 9_701 + u64::from(slot))
            .expect("a prompt");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        tokens.push(token);
    }
    let (_, _, stash, _) = made();
    assert_eq!(
        stash,
        dflash_stash_bytes(shape.target_layers.len(), shape.model_dim),
        "the first short pass cut the stash"
    );

    // a draft pass of every seat, whole blocks
    let want = shape.block_size - 1;
    let requests: Vec<(usize, u32)> = tokens.iter().copied().enumerate().collect();
    let drafted = executor::backend()
        .with_engine(model, |engine, device, arena| {
            engine.dflash_batch(device, arena, &requests, want)
        })
        .expect("an engine")
        .expect("a draft");
    assert_eq!(drafted.len(), seats as usize);
    let (_, draft, _, _) = made();
    assert_eq!(
        draft,
        pages(dflash_draft_buffer_bytes(
            &shape,
            vocabulary,
            seats as usize,
            want
        )),
        "the draft pass of every seat makes its list"
    );

    // the price is those, to the byte
    let (follow_peak, draft_peak) = (
        follow.iter().sum::<u64>() + capture,
        draft.iter().sum::<u64>(),
    );
    let working = dflash_working_bytes(&shape, seats as usize, pass);
    println!(
        "dflash-price attached={attached} image={} stage={stage} ring={ring} stash={stash} follow={follow_peak} \
         capture={capture} draft={draft_peak} working={working}",
        page(image.len())
    );
    // the capture is the target's scratch role, whose placeholder page the target's own price holds
    assert_eq!(working, follow_peak + draft_peak - page(4));
    assert_eq!(
        dflash_fixed_past_image_bytes(&shape, seats as usize, pass, true, false),
        stage + stash + working
    );

    // **both sets are kept**: a second draft of every seat allocates nothing, and neither do the planned follows of
    // two batched steps of every seat and the draft after them
    let made = metal.buffers_made();
    let again = executor::backend()
        .with_engine(model, |engine, device, arena| {
            engine.dflash_batch(device, arena, &requests, want)
        })
        .expect("an engine")
        .expect("a draft");
    assert_eq!(
        again, drafted,
        "a draft over kept buffers is the same draft"
    );
    assert_eq!(
        metal.buffers_made(),
        made,
        "a second draft pass allocated a buffer"
    );
    let mut steps: Vec<(u32, u32, u64)> = tokens
        .iter()
        .enumerate()
        .map(|(slot, token)| {
            (
                slot as u32,
                *token,
                if slot == 0 { pass } else { 16 } as u64,
            )
        })
        .collect();
    stepping.batched(&steps).expect("a batched step");
    for step in &mut steps {
        step.2 += 1;
    }
    stepping.batched(&steps).expect("a batched step");
    // (the target's own pass beside a drafter cuts one buffer a step, measured and left on 2026-11-19: it is not
    // the drafter's)
    let planned = executor::backend()
        .with_engine(model, |engine, _, _| engine.drafter_planned_rows())
        .expect("an engine");
    assert!(
        planned > 0,
        "the batched steps planned their follows: the draft below runs them"
    );
    let made = metal.buffers_made();
    let after = executor::backend()
        .with_engine(model, |engine, device, arena| {
            engine.dflash_batch(device, arena, &requests, want)
        })
        .expect("an engine")
        .expect("a draft");
    assert_eq!(after.len(), seats as usize);
    assert_eq!(
        metal.buffers_made(),
        made,
        "the follow of two batched steps' rows and the draft after it allocated a buffer"
    );
}

/// **The DFlash drafter follows the target through steps, a verify and a commit, drafts the same
/// alone or beside another seat, and a slid ring drafts what a whole one does** (TF-P02-096 S4b).
/// Qwen3.5 0.8B with a synthetic drafter image: sane scales, a pattern of quants, norm weights of
/// one. The drafter's tokens mean nothing; what is checked is that its context is kept as the
/// target's seat is, that a draft changes nothing, that a batch of seats is each seat's own draft
/// bit for bit, and that sliding a seat's window past the attention's reach changes no proposal.
///
/// **Mutations.** Leave the window's base unmoved after a slide; let a draft append past the held
/// positions and keep them; read the neighbouring seat's ring; skip the reset on a cut to zero.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_dflash_drafter_follows_the_target_and_drafts_alone_or_in_a_batch() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let mut stepping = Stepping::open_seated(
        &path,
        Seating::Bound {
            seats: 2,
            pool_positions: 1536,
        },
    );
    let model = stepping.seat(0).model.0.raw;
    let vocabulary = executor::backend()
        .with_engine(model, |engine, _, _| engine.dflash_vocabulary())
        .expect("an engine");
    let (shape, image) = synthetic_dflash(vocabulary, SyntheticHead::Finite);
    let attach = |ring: usize, kept: usize| {
        executor::backend()
            .with_engine(model, |engine, device, _| {
                engine.attach_dflash_ring(device, &image, &shape, ring, kept)
            })
            .expect("an engine")
            .expect("the drafter attaches to an empty engine");
    };
    let can = |seat: usize| {
        executor::backend()
            .with_engine(model, |engine, _, _| engine.can_draft(seat))
            .expect("an engine")
    };
    let batch = |requests: &[(usize, u32)], want: usize| -> Vec<Vec<u32>> {
        executor::backend()
            .with_engine(model, |engine, device, arena| {
                engine.dflash_batch(device, arena, requests, want)
            })
            .expect("an engine")
            .expect("a draft")
    };
    attach(2048, 1280);

    // A prompt on each seat; both drafters know their seats.
    let prompt: Vec<u32> = (0..30).map(|index| 100 + index * 7).collect();
    let (event, token_a, _) = stepping.seat_row(0, 0, &prompt, 8001).expect("a prompt");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    let (event, token_b, _) = stepping
        .seat_row(1, 0, &prompt[..11], 8002)
        .expect("a prompt on seat 1");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    assert!(
        can(0) && can(1),
        "after a prefill the drafter knows the seat"
    );
    let alone_a = batch(&[(0, token_a)], 7);
    let alone_b = batch(&[(1, token_b)], 7);
    assert_eq!(alone_a[0].len(), 7);
    assert!(
        alone_a[0]
            .iter()
            .chain(&alone_b[0])
            .all(|token| (*token as usize) < vocabulary)
    );
    assert_eq!(
        alone_a,
        batch(&[(0, token_a)], 7),
        "a draft is the same twice"
    );
    let together = batch(&[(0, token_a), (1, token_b)], 7);
    assert_eq!(together[0], alone_a[0], "seat 0 drafts the same in a batch");
    assert_eq!(together[1], alone_b[0], "seat 1 drafts the same in a batch");
    let reversed = batch(&[(1, token_b), (0, token_a)], 7);
    assert_eq!(reversed[0], alone_b[0]);
    assert_eq!(reversed[1], alone_a[0]);
    assert!(can(0) && can(1), "a draft moves no seat");

    // A step, a verify and a commit keep the context the target's.
    let (event, next_a, _) = stepping
        .seat_row(0, prompt.len() as u64, &[token_a], 8003)
        .expect("a step");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    assert!(can(0), "after a step");
    assert_eq!(batch(&[(0, next_a)], 3)[0].len(), 3);
    let at = prompt.len() as u64 + 1;
    stepping
        .verify(&[(0, at, vec![next_a, 9, 11, 13])])
        .expect("a verify");
    assert!(!can(0), "a verify-pending seat cannot draft");
    stepping.commit(&[(0, 2)]).expect("a commit");
    assert!(can(0), "after a commit of a prefix");
    assert_eq!(batch(&[(0, 5)], 4)[0].len(), 4);

    // A cut to zero forgets; the seat starts again and the drafter follows it from nothing.
    stepping
        .adapter
        .truncate_seat(&stepping.seat(0), 0)
        .expect("truncated");
    let (event, token_c, _) = stepping.seat_row(0, 0, &prompt[..5], 8004).expect("again");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    assert!(can(0), "known again from its new first pass");
    assert_eq!(batch(&[(0, token_c)], 1)[0].len(), 1);

    // A slid window drafts what a whole one does: 1,000 positions through a ring of 640.
    let long: Vec<u32> = (0..1000)
        .map(|index| 1 + (index * 31 + 17) % 5000)
        .collect();
    let mut drafted: Vec<Vec<u32>> = Vec::new();
    for (ring, kept, base) in [(2048_usize, 1280_usize, 8100_u64), (640, 384, 8200)] {
        for seat in 0..2 {
            stepping
                .adapter
                .truncate_seat(&stepping.seat(seat), 0)
                .expect("truncated");
        }
        attach(ring, kept);
        let mut token = 0;
        for (index, piece) in long.chunks(250).enumerate() {
            let (event, answered, _) = stepping
                .seat_row(0, (index * 250) as u64, piece, base + index as u64)
                .unwrap_or_else(|error| panic!("piece {index} at ring {ring}: {error:?}"));
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            token = answered;
        }
        assert!(can(0), "known through the long prompt at ring {ring}");
        drafted.push(batch(&[(0, token)], 7).remove(0));
    }
    assert_eq!(
        drafted[0], drafted[1],
        "a window slid past the attention's reach changes no proposal"
    );
}

/// **A verify pass answers, row for row and bit for bit, what single steps answer, and a commit of
/// fewer rows leaves the recurrent seat exactly where decoding only those rows would** (ABI 20
/// group 22, TF-P02-096). Qwen3.5 0.8B, a hybrid: its recurrent state has to be checkpointed,
/// replayed and restored.
///
/// **Mutations.** Run the verify's products through the prefill kernel (rows differ in the last
/// bit); commit without the replay (the next step's row differs); restore the checkpoint but
/// replay one row too many.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_verify_rows_are_the_rows_single_steps_answer() {
    run_qwen35_verify_rows_are_the_rows_single_steps_answer(false);
}

#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_fp8_verify_rows_are_the_rows_single_steps_answer() {
    run_qwen35_verify_rows_are_the_rows_single_steps_answer(true);
}

/// **ONE path whatever the seat count** (owner rule, CLAUDE.md "there is one path"): the same prompt
/// and the same ten greedy steps on an engine built for one seat, for two and for four give the
/// same rows bit for bit, prompt row and every continuation. A kernel, tile or summation order
/// chosen by the number of seats (the hybrid engine once ran a lone seat on the vector product and
/// several on the matrix units) fails this.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_rows_do_not_depend_on_the_seat_count() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let prompt: Vec<u32> = (0..48)
        .map(|index| 1 + (index as u32 * 13) % 5000)
        .collect();
    let mut reference: Option<(Vec<Vec<u8>>, Vec<u32>)> = None;
    for seats in [1_u32, 2, 4] {
        executor::reset();
        let mut stepping = Stepping::open_seated(
            &path,
            Seating::Bound {
                seats,
                pool_positions: 1536,
            },
        );
        let (rows, tokens) = stepping.seat_rows(0, &prompt, 10, 9000);
        match &reference {
            None => reference = Some((rows, tokens)),
            Some((rows_ref, tokens_ref)) => {
                assert_eq!(&tokens, tokens_ref, "{seats} seats: the greedy tokens");
                for (index, row) in rows.iter().enumerate() {
                    assert!(
                        *row == rows_ref[index],
                        "{seats} seats: row {index} differs from the one-seat engine's"
                    );
                }
            }
        }
    }
}

fn run_qwen35_verify_rows_are_the_rows_single_steps_answer(fp8: bool) {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let mut stepping = Stepping::open_seated_cache(
        &path,
        Seating::Bound {
            seats: 2,
            pool_positions: 1536,
        },
        fp8,
    );
    for (scenario, rows_run) in [1_usize, 2, 5, 8, 10].into_iter().enumerate() {
        // A prompt of its own each scenario: the host answers an identical execute twice as a
        // duplicate. The reference is the prompt and ten greedy single steps on seat 0.
        let prompt: Vec<u32> = (0..64)
            .map(|index| 1 + index as u32 + 97 * scenario as u32)
            .collect();
        let base = 4000 + 1000 * scenario as u64;
        let (rows_ref, tokens_ref) = stepping.seat_rows(0, &prompt, 10, base);
        stepping
            .adapter
            .release_seat(&stepping.seat(0))
            .expect("the reference seat released");
        let at = prompt.len() as u64;
        // The prompt on seat 1, then one verify of the first `rows_run` reference tokens.
        let (event, token, row) = stepping
            .seat_row(1, 0, &prompt, base + 100)
            .expect("the prompt on seat 1");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        assert!(row == rows_ref[0], "the prompt row on seat 1");
        assert_eq!(token, tokens_ref[0]);
        let run: Vec<u32> = tokens_ref[..rows_run].to_vec();
        let rows = stepping.verify(&[(1, at, run)]).expect("a verify pass");
        for (index, row) in rows.iter().enumerate() {
            assert!(
                *row == rows_ref[index + 1],
                "{rows_run} rows: verify row {index} is not the single step's row"
            );
        }
        // Keep a prefix the run allows (the shortest being one row) and go on stepping.
        let kept: u64 = match rows_run {
            1 | 2 => 1,
            5 => 3,
            8 => 8,
            _ => 7,
        };
        assert_eq!(stepping.commit(&[(1, kept)]).expect("a commit"), 1);
        for step in 0..2_u64 {
            let next = kept + step;
            let (event, token, row) = stepping
                .seat_row(
                    1,
                    at + next,
                    &[tokens_ref[next as usize]],
                    base + 200 + step,
                )
                .expect("a step after the commit");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            assert!(
                row == rows_ref[next as usize + 1],
                "{rows_run} rows, {kept} kept: the step {step} after the commit differs"
            );
            assert_eq!(token, tokens_ref[next as usize + 1]);
        }
        stepping
            .adapter
            .release_seat(&stepping.seat(1))
            .expect("released");
    }
    // A seat with a verify to commit takes no step and no cut (BUSY), and a commit of more rows
    // than the verify ran, or of a seat with none pending, is refused; the release always works.
    let prompt: Vec<u32> = (0..64).map(|index| 7000 + index as u32).collect();
    let (event, token, _) = stepping
        .seat_row(1, 0, &prompt, 90_000)
        .expect("the prompt on seat 1");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    assert!(
        stepping.commit(&[(1, 1)]).is_err(),
        "a commit with no verify pending"
    );
    stepping
        .verify(&[(1, 64, vec![token, token, token])])
        .expect("a verify pass");
    assert!(
        stepping.seat_row(1, 67, &[token], 90_001).is_err(),
        "a step on a verify-pending seat"
    );
    assert!(
        stepping
            .adapter
            .truncate_seat(&stepping.seat(1), 0)
            .is_err(),
        "a cut of a verify-pending seat"
    );
    assert!(
        stepping.verify(&[(1, 67, vec![token])]).is_err(),
        "a second verify on a pending seat"
    );
    assert!(
        stepping.commit(&[(1, 4)]).is_err(),
        "a commit past the verified rows"
    );
    assert_eq!(stepping.commit(&[(1, 2)]).expect("a commit"), 1);
    stepping
        .adapter
        .release_seat(&stepping.seat(1))
        .expect("released");
    executor::reset();
}

/// **Two seats of Qwen3.5 0.8B through group 15 give, interleaved, the rows each gives alone, bit
/// for bit** (TF-P02-077 slice S3): the hybrid engine's attention caches are one pool shared by both
/// seats and each seat owns its recurrent states and windows. Prompt A (the frozen record's 512
/// tokens) and prompt B (300 others) each run alone on seat 0 with four greedy continuations, the
/// seat truncated to nothing after each; then A on seat 1 and B on seat 0 with batched decodes
/// naming seat 1 first. A state read or written for the other seat would change a row.
///
/// The same load checks the recurrent rules: a seat is cut to zero or to what it holds and to
/// nothing between, a batched step that rewinds a recurrent seat is refused before any seat moves,
/// and after a release the prompt from zero answers its first row again.
///
/// **Mutation.** Share one recurrent state between the seats, admit a batch before every step's
/// rewind is checked, or let a recurrent seat rewind to a middle position: this fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored on the Apple GPU"]
fn qwen35_two_seats_give_the_rows_each_gives_alone() {
    run_qwen35_two_seats_give_the_rows_each_gives_alone(false);
}

#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored on the Apple GPU"]
fn qwen35_fp8_two_seats_give_the_rows_each_gives_alone() {
    run_qwen35_two_seats_give_the_rows_each_gives_alone(true);
}

fn run_qwen35_two_seats_give_the_rows_each_gives_alone(fp8: bool) {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let mut stepping = Stepping::open_seated_cache(
        &path,
        Seating::Bound {
            seats: 2,
            pool_positions: 1536,
        },
        fp8,
    );
    let prompt_a: Vec<u32> = (0..512).map(|index| 1 + index as u32).collect();
    let prompt_b: Vec<u32> = (0..300).map(|index| 1000 + (index * 37) % 30_000).collect();

    let (rows_a, tokens_a) = stepping.seat_rows(0, &prompt_a, 4, 3000);
    assert_eq!(tokens_a[0], FROZEN_QWEN35_08B.0, "A's first token");
    assert_eq!(tokens_a[1..], FROZEN_QWEN35_08B.1, "A's four continuations");
    // **Zero or what it holds, and nothing between**: a cut to 100 of 516 is refused and moves
    // nothing; a cut to 516 gives nothing back; a cut to zero gives back the 33 blocks.
    assert!(
        stepping
            .adapter
            .truncate_seat(&stepping.seat(0), 100)
            .is_err(),
        "a recurrent seat was cut to a middle position"
    );
    assert_eq!(
        stepping
            .adapter
            .truncate_seat(&stepping.seat(0), 516)
            .expect("a cut to what it holds"),
        0
    );
    let (capacity, _) = stepping
        .adapter
        .get_seat_capacity(&stepping.seat(0))
        .expect("figures");
    assert_eq!((capacity.held_blocks, capacity.pool_blocks), (33, 96));
    assert_eq!(
        stepping
            .adapter
            .truncate_seat(&stepping.seat(0), 0)
            .expect("truncated"),
        33
    );
    let (rows_b, tokens_b) = stepping.seat_rows(0, &prompt_b, 4, 3100);
    stepping
        .adapter
        .release_seat(&stepping.seat(0))
        .expect("released");

    let (event, first_a, row) = stepping
        .seat_row(1, 0, &prompt_a, 3200)
        .expect("A's prompt on seat 1");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    assert!(row == rows_a[0], "A's prompt row on seat 1 differs");
    let (event, first_b, row) = stepping
        .seat_row(0, 0, &prompt_b, 3201)
        .expect("B's prompt on seat 0");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    assert!(
        row == rows_b[0],
        "B's prompt row on seat 0 differs after a release"
    );
    assert_eq!((first_a, first_b), (tokens_a[0], tokens_b[0]));
    // A batched step rewinding seat 1 to 100 is refused, and seat 0's good step beside it with it.
    assert!(
        stepping
            .batched(&[(0, tokens_b[0], 300), (1, tokens_a[0], 100)])
            .is_err()
    );
    for step in 0..4 {
        let rows = stepping
            .batched(&[
                (1, tokens_a[step], (512 + step) as u64),
                (0, tokens_b[step], (300 + step) as u64),
            ])
            .expect("a batched decode");
        assert!(
            rows[0] == rows_a[step + 1],
            "A's row {step} differs on seat 1"
        );
        assert!(
            rows[1] == rows_b[step + 1],
            "B's row {step} differs on seat 0"
        );
    }
    let ledger = stepping
        .adapter
        .get_placement_ledger(&stepping.seat(0))
        .expect("a ledger");
    ledger.admit(0).expect("a ledger the ABI admits");
    let occupancy = stepping
        .adapter
        .last_step_occupancy(&stepping.seat(0))
        .expect("a device time");
    assert!(occupancy > 0 && occupancy < u64::MAX, "{occupancy}");
    println!(
        "real_model qwen35-0.8b two seats: A {tokens_a:?} B {tokens_b:?} occupancy_ns={occupancy} \
         cache={}",
        ledger.cache
    );
    executor::reset();
}

#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored on the Apple GPU"]
fn a_batched_pool_shortage_refuses_before_any_seat_or_row_moves() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let mut stepping = Stepping::open_seated(
        &path,
        Seating::Bound {
            seats: 2,
            pool_positions: 16,
        },
    );
    let canary = vec![0xA5_u8; stepping.row_bytes * 2];
    let event = stepping
        .adapter
        .copy_from_host(stepping.device, stepping.output, 0, &canary)
        .expect("output canary");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    let steps = [0_u32, 1].map(|slot| BatchedStepRepr {
        struct_size: std::mem::size_of::<BatchedStepRepr>(),
        slot,
        token: 1,
        position: 0,
    });
    let mut presence = [0_u8; 2];
    assert!(
        stepping
            .adapter
            .decode_batched(
                stepping.executable,
                &stepping.seat(0),
                &steps,
                &mut presence
            )
            .is_err(),
        "two fresh seats fitted in one block"
    );
    assert_eq!(presence, [0, 0], "a refused batch published a row");
    let mut copied = vec![0_u8; canary.len()];
    let event = stepping
        .adapter
        .copy_to_host(stepping.device, stepping.output, 0, &mut copied)
        .expect("output read");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    assert_eq!(copied, canary, "a refused batch wrote logits");
    for slot in 0..2 {
        let (capacity, report) = stepping
            .adapter
            .get_seat_capacity(&stepping.seat(slot))
            .expect("unchanged figures");
        assert_eq!(
            (capacity.held_blocks, capacity.pool_blocks, report.free),
            (0, 1, 1)
        );
        assert_eq!(
            stepping
                .adapter
                .last_step_occupancy(&stepping.seat(slot))
                .expect("no dispatch"),
            u64::MAX
        );
    }
    let first = stepping.batched(&[(0, 1, 0)]).expect("one seat fits");
    stepping
        .adapter
        .release_seat(&stepping.seat(0))
        .expect("block returned");
    let second = stepping.batched(&[(1, 1, 0)]).expect("other seat fits");
    assert_eq!(first, second, "the refusal changed a seat's first row");
    executor::reset();
}

/// **The hybrid engine allocates on the device exactly the persistent buffers the placement words
/// count** (TF-P02-077 review M-3's M4 half; the second review's LOW 8): for Qwen3.5 0.8B and 4B
/// loaded whole with one seat of 1024 positions, the device ledger's live buffers — less the
/// arena and the ABI allocations — are every entry of `placement::engine_buffers` (the attention caches, the recurrent
/// states and windows, the vector arena, the block table and the two pick buffers, then the pass's kept scratch, cut with
/// the engine since the memory contract's C6), in number and in bytes charged by the page; and after a prompt pass they
/// are again, so a pass keeps no buffer the figures do not count and gives back every one it cut for itself.
///
/// **Mutation.** Allocate a recurrent state the figures do not count, size the caches by another
/// row, leave the scratch to the first pass, or keep a per-pass buffer: the figures and the ledger differ.
#[test]
#[ignore = "reads the 0.5 GB and 2.7 GB Qwen3.5 files; run with --ignored on the Apple GPU"]
fn the_hybrid_engines_buffers_are_the_placement_figures_on_the_device() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for name in ["Qwen3.5-0.8B-Q4_K_M.gguf", "Qwen3.5-4B-Q4_K_M.gguf"] {
        executor::reset();
        let mut stepping = Stepping::open(&qwen35(name));
        let page = crate::platform::page_bytes().expect("the page");
        let buffers = crate::placement::engine_buffers(&stepping.shape, 1, 1024, 512)
            .expect("the hybrid's buffers");
        let predicted = (
            buffers.len(),
            buffers
                .iter()
                .map(|bytes| crate::placement::charged(*bytes, page))
                .sum::<u64>(),
        );
        let charge = || {
            executor::backend()
                .engine_charge_of_the_one_model()
                .expect("one model")
        };
        assert_eq!(charge(), predicted, "{name}: sealed");
        let prompt: Vec<u32> = (0..64).map(|index| 1 + index as u32).collect();
        let _ = stepping.rows(&prompt, 1);
        assert_eq!(charge(), predicted, "{name}: after a pass");
        println!(
            "real_model {name} engine buffers={} bytes={} (the placement figures')",
            predicted.0, predicted.1
        );
        drop(stepping);
    }
    executor::reset();
}

/// **A hybrid model with its top layers streamed from disk answers the rows of the model held whole,
/// bit for bit** (TF-P02-104 slice S1, ADR-0040 on the mixed schedule): Qwen3.5 4B once whole, two
/// prompts stepped for the reference rows (a prompt of 300 in one pass and 70, four greedy
/// continuations each), then placed by the host's one-memory rule under `--weights-on-card 1 GiB`,
/// so most of its layers, recurrent and attention alike, stream through the two staging slots, the
/// pass cut at each slot reuse with the hidden rows and each seat's recurrent state and window
/// crossing the cut in the set. Streamed: each prompt's row and its continuations on a seat alone;
/// the two seats' continuations in batched steps (one read of a streamed layer for both rows);
/// verify runs of 1, 2, 5 and 9 rows, a commit that gives rows back (the recurrent state replayed to
/// the kept position) and the steps after it, and two seats' runs in one verify pass; and a byte
/// flipped in the spill file
/// refusing the next step by tensor and leaf, twice the same (the stream is poisoned), the seat
/// where it stood (the fault comes before the pass encodes anything) and the refused layer's slot
/// left zeros.
///
/// **Mutation.** Read a streamed plane at its arena offset, keep one command buffer across a slot
/// reuse, let a recurrent layer's state be read before the buffer that wrote it completes, or stage
/// a layer for the first row only: a row differs.
#[test]
#[ignore = "reads the 2.7 GB Qwen3.5 4B file twice; run with --ignored"]
fn qwen35_4b_streamed_from_disk_gives_the_rows_held_whole() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = qwen35("Qwen3.5-4B-Q4_K_M.gguf");
    let seating = Seating::Bound {
        seats: 2,
        pool_positions: 1536,
    };
    let prompts: [Vec<u32>; 2] = [
        (0..300).map(|index| 1 + index as u32).collect(),
        (0..70).map(|index| 500 + 3 * index as u32).collect(),
    ];
    executor::reset();
    let mut whole = Stepping::open_seated(&path, seating);
    let references: Vec<(Vec<Vec<u8>>, Vec<u32>)> = prompts
        .iter()
        .enumerate()
        .map(|(which, prompt)| {
            let answered = whole.seat_rows(0, prompt, 12, 6000 + 1000 * which as u64);
            whole
                .adapter
                .release_seat(&whole.seat(0))
                .expect("the reference seat released");
            answered
        })
        .collect();
    drop(whole);
    executor::reset();
    let mut streamed = Stepping::open_placed(
        &path,
        Placing::Host {
            ceiling: Some(1 << 30),
            free: None,
        },
        seating,
    );
    let on_disk = executor::backend().weights_on_disk_of_the_one_model();
    assert!(
        on_disk > 1 << 30,
        "{on_disk} bytes on disk: the run does not stream most of the arena"
    );
    // each prompt and its continuations on a seat alone
    for (which, prompt) in prompts.iter().enumerate() {
        let (rows, tokens) = streamed.seat_rows(0, prompt, 4, 20_000 + 1000 * which as u64);
        assert_eq!(
            tokens,
            references[which].1[..5],
            "prompt {which}: the tokens"
        );
        for (step, (row, reference)) in rows.iter().zip(&references[which].0).enumerate() {
            assert!(
                row == reference,
                "prompt {which} step {step}: the streamed row differs from the whole model's"
            );
        }
        streamed
            .adapter
            .release_seat(&streamed.seat(0))
            .expect("released");
    }
    // the two seats' continuations in batched steps
    for (slot, prompt) in prompts.iter().enumerate() {
        let (event, token, row) = streamed
            .seat_row(slot as u32, 0, prompt, 30_000 + slot as u64)
            .expect("the prompt, streamed");
        streamed
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        assert!(row == references[slot].0[0], "seat {slot}: the prompt row");
        assert_eq!(token, references[slot].1[0]);
    }
    for step in 0..4_usize {
        let steps: Vec<(u32, u32, u64)> = prompts
            .iter()
            .enumerate()
            .map(|(slot, prompt)| {
                (
                    slot as u32,
                    references[slot].1[step],
                    (prompt.len() + step) as u64,
                )
            })
            .collect();
        let rows = streamed
            .rows_of(&steps)
            .expect("two streamed seats in one step");
        for slot in 0..2 {
            assert!(
                rows[slot] == references[slot].0[step + 1],
                "batched step {step}, seat {slot}: the streamed row differs"
            );
        }
    }
    for slot in 0..2 {
        streamed
            .adapter
            .release_seat(&streamed.seat(slot))
            .expect("released");
    }
    // verify runs on one seat: every row the whole model's single step's, a commit that gives rows
    // back (the recurrent state replayed to the kept position) and the steps after it
    let (rows_ref, tokens_ref) = &references[1];
    let at = prompts[1].len() as u64;
    let mut intent = 40_000_u64;
    for rows_run in [1_usize, 2, 5, 9] {
        intent += 1;
        let (event, _, row) = streamed
            .seat_row(1, 0, &prompts[1], intent)
            .expect("the prompt, streamed");
        streamed
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        assert!(row == rows_ref[0], "the streamed prompt row");
        let rows = streamed
            .verify(&[(1, at, tokens_ref[..rows_run].to_vec())])
            .expect("a verify pass of a streamed hybrid run");
        for (index, row) in rows.iter().enumerate() {
            assert!(
                *row == rows_ref[index + 1],
                "{rows_run} rows: streamed verify row {index} is not the whole model's single \
                 step's row"
            );
        }
        let kept = if rows_run > 3 { rows_run as u64 - 3 } else { 1 };
        assert_eq!(streamed.commit(&[(1, kept)]).expect("a commit"), 1);
        for step in 0..2_u64 {
            let next = kept + step;
            intent += 1;
            let (event, token, row) = streamed
                .seat_row(1, at + next, &[tokens_ref[next as usize]], intent)
                .expect("a step after the commit");
            streamed
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            assert!(
                row == rows_ref[next as usize + 1],
                "{rows_run} rows, {kept} kept: the streamed step {step} after the commit differs"
            );
            assert_eq!(token, tokens_ref[next as usize + 1]);
        }
        streamed
            .adapter
            .release_seat(&streamed.seat(1))
            .expect("released");
    }
    // two seats' runs in one verify pass, each kept whole, then a step of seat 0
    for (slot, prompt) in prompts.iter().enumerate() {
        intent += 1;
        let (event, _, _) = streamed
            .seat_row(slot as u32, 0, prompt, intent)
            .expect("the prompt, streamed");
        streamed
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
    }
    let lengths = [5_usize, 8];
    let runs: Vec<(u32, u64, Vec<u32>)> = lengths
        .iter()
        .enumerate()
        .map(|(slot, length)| {
            (
                slot as u32,
                prompts[slot].len() as u64,
                references[slot].1[..*length].to_vec(),
            )
        })
        .collect();
    let rows = streamed
        .verify(&runs)
        .expect("two runs in one streamed pass");
    let mut answered = rows.iter();
    for (slot, length) in lengths.iter().enumerate() {
        for index in 0..*length {
            assert!(
                answered.next().expect("a row a token") == &references[slot].0[index + 1],
                "two runs: run {slot} row {index} is not the whole model's single step's row"
            );
        }
    }
    assert_eq!(
        streamed
            .commit(&[(0, lengths[0] as u64), (1, lengths[1] as u64)])
            .expect("both commits"),
        2
    );
    // the serving driver's road: a flagged verify (device picks), its commit, then a step through
    // `step_rows`
    let at1 = (prompts[1].len() + lengths[1]) as u64;
    let (_, picks) = streamed
        .verify_greedy_of(
            &[(1, at1, references[1].1[lengths[1]..lengths[1] + 3].to_vec())],
            &[1],
        )
        .unwrap_or_else(|refused| {
            panic!("a flagged streamed verify: {refused:?}: {}", last_reason())
        });
    assert_eq!(
        picks.iter().map(|pick| pick.token).collect::<Vec<_>>(),
        references[1].1[lengths[1] + 1..lengths[1] + 4],
        "the device picks of a streamed hybrid verify"
    );
    assert_eq!(streamed.commit(&[(1, 2)]).expect("a commit"), 1);
    let rows = streamed
        .rows_of(&[(1, references[1].1[lengths[1] + 2], at1 + 2)])
        .unwrap_or_else(|refused| {
            panic!(
                "a step after a flagged verify: {refused:?}: {}",
                last_reason()
            )
        });
    assert!(
        rows[0] == references[1].0[lengths[1] + 3],
        "the step after a flagged verify differs"
    );
    let at = (prompts[0].len() + lengths[0]) as u64;
    assert_eq!(executor::backend().engine_held(), Some(at as usize));
    let fault_token = references[0].1[lengths[0]];
    // a flipped byte of the first streamed unit refuses the step that stages it, twice the same
    let tensor = executor::backend()
        .corrupt_the_first_streamed_byte()
        .expect("a streamed unit to corrupt");
    for attempt in 0..2 {
        let (answer, held) =
            executor::backend().engine_step_directly(at as usize, &[fault_token], 512);
        match answer {
            Err(crate::refusal::AppleRefusal::ModelChunkMismatch {
                tensor: refused,
                leaf,
            }) => assert_eq!(
                (refused.as_str(), leaf),
                (tensor.as_str(), 0),
                "attempt {attempt}"
            ),
            other => panic!("attempt {attempt}: {other:?}"),
        }
        // the first unit is staged before the pass encodes anything, so the refusal moved no state:
        // the seat stands where it stood, and the poisoned stream answers before it is read again
        assert_eq!(
            held, at as usize,
            "attempt {attempt}: a pass refused before it ran moved the seat"
        );
        let zeroed = executor::backend().staging_slots_zeroed_of_the_one_engine();
        assert_eq!(zeroed.len(), 2, "two staging slots");
        assert!(
            zeroed[0],
            "attempt {attempt}: the refused layer's bytes stayed"
        );
    }
    println!(
        "real_model qwen35-4b streamed weights_on_disk={on_disk}: two prompts and their \
         continuations alone, both seats in batched steps, verify runs of 1, 2, 5 and 9 rows and two \
         seats' runs in one pass, a flipped \
         byte refused by tensor and leaf; every row the whole model's"
    );
    drop(streamed);
    executor::reset();
}

/// **Bielik 7B with its top layers streamed from disk gives the logits of the model held whole, bit
/// for bit** (TF-P02-077 Q9; ADR-0040 and its amendment of 2026-10-06): the same prompt of 512 and
/// four greedy continuations, once with the arena whole and once placed by the host's one-memory
/// rule under `--weights-on-card 2 GiB` — the window and the tail inside the ceiling, the resident
/// layers the rest — so more than half of the 4.4 GB arena streams through the two staging slots,
/// every leaf compared with the manifest before the GPU reads it. Streaming moves bytes and must
/// not change a value. The tokens are the frozen record and the seat reports the bytes on disk.
/// The printed times cover the same span in both runs — the five steps, not the load — and are a
/// diagnostic.
///
/// **Mutation.** Read a streamed plane at its arena offset rather than its slot offset, reuse a
/// slot before its command buffer completed, or skip a layer's staging: a row differs.
#[test]
#[ignore = "reads a 4.5 GB model file twice; run with --ignored on the Apple GPU"]
fn bielik_7b_streamed_from_disk_gives_the_logits_held_whole() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = bielik_7b();
    let prompt: Vec<u32> = (0..512).map(|index| 1 + index as u32).collect();
    executor::reset();
    let mut whole_model = Stepping::open(&path);
    let started = std::time::Instant::now();
    let (whole, whole_tokens) = whole_model.rows(&prompt, 4);
    let whole_seconds = started.elapsed().as_secs_f64();
    drop(whole_model);
    executor::reset();
    let mut streamed = Stepping::open_with(
        &path,
        Placing::Host {
            ceiling: Some(2 << 30),
            free: None,
        },
    );
    let on_disk = executor::backend().weights_on_disk_of_the_one_model();
    assert!(
        on_disk > 2 << 30,
        "{on_disk} bytes on disk: the run does not stream most of the arena"
    );
    let started = std::time::Instant::now();
    let (rows, tokens) = streamed.rows(&prompt, 4);
    let streamed_seconds = started.elapsed().as_secs_f64();
    assert_eq!(tokens[0], FROZEN_7B.0, "the first token");
    assert_eq!(tokens[1..], FROZEN_7B.1, "the four continuations");
    assert_eq!(tokens, whole_tokens);
    for (step, (left, right)) in whole.iter().zip(&rows).enumerate() {
        assert!(
            left == right,
            "step {step}: the streamed logits differ from the whole model's"
        );
    }
    println!(
        "real_model bielik-7b streamed weights_on_disk={on_disk} tokens={tokens:?} \
         steps_whole_seconds={whole_seconds:.2} steps_streamed_seconds={streamed_seconds:.2} \
         (prompt of 512 and 4 continuations, load excluded; diagnostic)"
    );
    drop(streamed);
    executor::reset();
}

/// **A dense seat whose leading blocks left for the key/value disk tier, reused below what it holds, answers the rows of
/// a pool that holds everything, bit for bit** (ADR-0069's amendment of 2026-11-25, the Apple GPU's dense engine under
/// the tier, decision 9's one depth): Bielik 7B on one seat under one budget, loaded twice. The reference holds every
/// block on the device; the tiered load names role 21 over a disk directory and a budget of a few hundred blocks, so the
/// seat's oldest blocks leave for the tier while its 3,000-token prompt runs. Then the seat is cut and reused three
/// times: 24 steps from 1,000 (inside block 62), a 400-token chunk from 496 (the start of block 31) and 24 steps after
/// it, 24 steps from 250 (inside block 15). A step whose base lies inside a block on the tier waits for that block's fill
/// (an ordinary `BUSY`, `a-transfer-in-flight`) and then writes it on the device; one whose base is a block boundary
/// fills nothing. Every row is compared, and after each reuse every block from the one it began in is the device's.
///
/// **The tier read in place** (the amendment's in-place read, a one-memory device): the unsealed tier's leading blocks
/// of a span are read through the tier file's mapping, the sealed tier's through the copy road, and the rows are the
/// same either way.
///
/// **Mutation.** Drop the ask from the dense pass (`pool_spill::write_ready`), or read a fill in flight as ready: the
/// first reuse's step is refused before any dispatch, since it would write a block that is on the tier. Name a block
/// read in place by its store id instead of its tier slot, or end the in-place part past a chunk boundary: the rows
/// differ. Map a sealed tier: the sealed test finds a mapping.
#[test]
#[ignore = "reads the 4.5 GB Bielik 7B file twice; run with --ignored"]
fn bielik_7b_a_seat_reused_below_its_blocks_on_the_tier_answers_the_resident_rows() {
    let (in_place, read) = dense_tier_reuses_answer_the_resident_rows(
        &bielik_7b(),
        256 << 20,
        tenta_device::plugin::repr::precision_role::KV_DISK_SEAL_NONE,
    );
    assert_eq!(
        in_place,
        Some(true),
        "an unsealed tier is mapped at the cut"
    );
    assert!(read > 0, "blocks of the tier were read in place: {read}");
}

/// [`bielik_7b_a_seat_reused_below_its_blocks_on_the_tier_answers_the_resident_rows`] over a sealed tier (`--nvme-seal
/// on`): no mapping exists, every block of the tier takes the copy road, and the rows are the same.
#[test]
#[ignore = "reads the 4.5 GB Bielik 7B file twice; run with --ignored"]
fn bielik_7b_a_seat_reused_below_its_blocks_on_a_sealed_tier_answers_the_resident_rows() {
    let (in_place, read) = dense_tier_reuses_answer_the_resident_rows(
        &bielik_7b(),
        256 << 20,
        tenta_device::plugin::repr::precision_role::KV_DISK_SEAL_AES_256_GCM,
    );
    assert_eq!(in_place, Some(false), "a sealed tier is never mapped");
    assert_eq!(read, 0, "nothing of a sealed tier is read in place");
}

/// The script of the tests above for the model at `path` under a tiered budget of `budget` bytes, over a tier sealed as
/// `seal` says: every row compared with a pool that holds everything. Answers whether the dense window read the tier in
/// place and the blocks it read so.
#[allow(clippy::too_many_lines)]
fn dense_tier_reuses_answer_the_resident_rows(
    path: &std::path::Path,
    budget: u64,
    seal: u64,
) -> (Option<bool>, u64) {
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = path.to_path_buf();
    let prompt: Vec<u32> = (0..3_000_u32)
        .map(|index| 1 + (index * 7) % 31_000)
        .collect();
    const BLOCK: usize = 16;
    /// What one load answered: every row, the waits each reuse met, and the seat's `(held, on the tier)` after each.
    struct Run {
        rows: Vec<Vec<u8>>,
        waits: Vec<usize>,
        seat: Vec<Option<(usize, usize)>>,
    }
    /// One step of seat 0 from `first`, asked again while the device answers the ordinary `BUSY` of a fill in flight.
    fn step(
        stepping: &mut Stepping,
        first: usize,
        tokens: &[u32],
        intent: &mut u64,
        waits: &mut usize,
    ) -> (u32, Vec<u8>) {
        let mut rooms = 0_usize;
        let rooms = &mut rooms;
        loop {
            *intent += 1;
            match stepping.seat_row(0, first as u64, tokens, *intent) {
                Ok((event, token, row)) => {
                    stepping
                        .adapter
                        .wait_event(event, u64::MAX)
                        .expect("waited");
                    return (token, row);
                }
                // a fill in flight (counted), or the room the pool's spills in flight are making (the host's retry of a
                // retryable room wait), asked again
                Err(tenta_device::plugin::error::PluginRefusal::PluginRefused {
                    status: Status::BUSY,
                    ..
                }) => {
                    let reason = last_reason();
                    if reason.contains("a-transfer-in-flight") {
                        *waits += 1;
                    } else {
                        assert!(
                            reason.contains("pool_room_short"),
                            "a step from {first}: {reason}"
                        );
                    }
                    *rooms += 1;
                    assert!(*rooms < 10_000, "a wait that never ends: {reason}");
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                Err(refused) => panic!("a step from {first}: {refused:?}: {}", last_reason()),
            }
        }
    }
    fn script(stepping: &mut Stepping, prompt: &[u32]) -> Run {
        let mut intent = 70_000_u64;
        let mut rows = Vec::new();
        let mut waits = Vec::new();
        let mut seat = Vec::new();
        let mut waited = 0;
        // the host's promise before the prompt (ADR-0055): the request's window, over the tier where the card lacks it
        let promise = stepping
            .adapter
            .reserve_seat(&stepping.seat(0), 4_096)
            .expect("an answer");
        assert_eq!(promise.granted, 1, "the window promised: {promise:?}");
        // the prompt in chunks of 512 (a payload's bound), then 4 greedy steps
        let mut token = 0;
        for at in (0..prompt.len()).step_by(512) {
            let end = (at + 512).min(prompt.len());
            let (next, row) = step(stepping, at, &prompt[at..end], &mut intent, &mut waited);
            rows.push(row);
            token = next;
        }
        for offset in 0..4 {
            let (next, row) = step(
                stepping,
                prompt.len() + offset,
                &[token],
                &mut intent,
                &mut waited,
            );
            rows.push(row);
            token = next;
        }
        waits.push(waited);
        seat.push(executor::backend().dense_seat_on_the_tier(0));
        // the three reuses below what the seat holds: (cut to, the tokens of the first pass)
        for (base, first) in [
            (1_000_usize, prompt[1_000..1_001].to_vec()),
            (496, prompt[496..896].to_vec()),
            (250, prompt[250..251].to_vec()),
        ] {
            stepping
                .adapter
                .truncate_seat(&stepping.seat(0), base as u64)
                .expect("the host's cut");
            let mut waited = 0;
            let (mut token, row) = step(stepping, base, &first, &mut intent, &mut waited);
            rows.push(row);
            for at in base + first.len()..base + first.len() + 24 {
                let (next, row) = step(stepping, at, &[token], &mut intent, &mut waited);
                rows.push(row);
                token = next;
            }
            waits.push(waited);
            seat.push(executor::backend().dense_seat_on_the_tier(0));
        }
        Run { rows, waits, seat }
    }
    let seating = |bytes: u64| Seating::OneBudgetWindowed {
        seats: 1,
        bytes,
        window: 4_096,
    };
    // a one-budget workspace's plan names its accounting (role 18)
    let accounting = Role::request(
        role::POOL_ACCOUNTING,
        Role::REQUIRED,
        Role::NATIVE,
        [1, 0, 0, 0],
    );
    executor::reset();
    let mut whole = Stepping::open_seated_planned(&path, seating(4 << 30), &[accounting]);
    let reference = script(&mut whole, &prompt);
    drop(whole);
    executor::reset();
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/apple-gpu-dense-tier-test");
    let _directory = DiskDirectory::at(&directory);
    let plan = [
        accounting,
        Role::request(
            role::KV_DISK_STORE,
            Role::REQUIRED,
            Role::NATIVE,
            [2 << 30, seal, 0, 0],
        ),
    ];
    let mut tiered = Stepping::open_seated_planned(&path, seating(budget), &plan);
    let read_before =
        crate::kv_stream::READ_IN_PLACE_BLOCKS.load(std::sync::atomic::Ordering::Relaxed);
    let run = script(&mut tiered, &prompt);
    let in_place = executor::backend().dense_tier_read_in_place();
    let read = crate::kv_stream::READ_IN_PLACE_BLOCKS.load(std::sync::atomic::Ordering::Relaxed)
        - read_before;
    drop(tiered);
    executor::reset();
    eprintln!(
        "real_model {} dense tier seal={seal}: reference waits={:?} seat={:?}; tiered waits={:?} seat={:?}; {} \
         rows; read_in_place={in_place:?} blocks_read_in_place={read}",
        path.display(),
        reference.waits,
        reference.seat,
        run.waits,
        run.seat,
        run.rows.len()
    );
    assert_eq!(run.rows.len(), reference.rows.len());
    for (index, (row, held)) in run.rows.iter().zip(&reference.rows).enumerate() {
        assert!(
            row == held,
            "row {index}: the tiered load differs from the pool that holds everything"
        );
    }
    assert!(
        reference.waits.iter().all(|&waits| waits == 0)
            && reference
                .seat
                .iter()
                .all(|seat| seat.is_some_and(|(_, tier)| tier == 0)),
        "the reference holds everything on the device and waits for nothing"
    );
    let (held, on_tier) = run.seat[0].expect("the dense engine");
    assert!(
        on_tier > 0 && held >= (prompt.len() + 4).div_ceil(BLOCK),
        "the prompt's oldest blocks left for the tier: {held} held, {on_tier} on the tier"
    );
    // after each reuse the blocks below the one its base lies inside stay on the tier and every block from it is the
    // device's; a base inside a block waited for that block's fill, one on a boundary filled nothing
    for (reuse, base) in [1_000_usize, 496, 250].into_iter().enumerate() {
        let (_, on_tier) = run.seat[reuse + 1].expect("the dense engine");
        assert_eq!(
            on_tier,
            base / BLOCK,
            "reuse {reuse} from {base}: the blocks below its base's block on the tier, none from it"
        );
        assert_eq!(
            run.waits[reuse + 1] > 0,
            base % BLOCK != 0,
            "reuse {reuse} from {base}: a fill waited for exactly where the base lies inside a block"
        );
    }
    (in_place, read)
}

/// **Gemma 4 E2B's ring seat past the device, reused at its end on the tier, answers the resident rows, bit for bit**
/// (ADR-0069 amendment of 2026-12-08 on the one-depth tier; `kv_stream::encode_gemma4_attention` by lane): the script
/// of [`gemma4_ring_tier_answers_the_resident_rows`] under a budget of 24 MiB, where E2B's full lane alone passes the
/// device, so the 3,600-token prompt's oldest full-lane blocks leave for the tier while the rings stay on the device.
/// The decode rows' partials take the tier's leading blocks in place.
///
/// **Mutation.** Bind a full lane's stream window to the layer's row instead of its lane slot, plan the rings as a
/// streamed lane, or bind a streamed lane's row in place of its card table: a row differs or a step is refused.
#[test]
#[ignore = "reads the Gemma 4 E2B file twice; run with --ignored"]
fn gemma4_e2b_a_ring_seat_reused_at_its_end_on_the_tier_answers_the_resident_rows() {
    let tier = gemma4_ring_tier_answers_the_resident_rows(
        &PathBuf::from(tenta_test_models::path("bench/gemma-4-E2B_q4_0-it.gguf")),
        24 << 20,
        tenta_device::plugin::repr::precision_role::KV_DISK_SEAL_NONE,
    );
    assert_eq!(
        tier.in_place,
        Some(true),
        "an unsealed tier is mapped at the cut"
    );
    assert!(
        tier.read > 0,
        "blocks of the tier were read in place: {}",
        tier.read
    );
}

/// [`gemma4_e2b_a_ring_seat_reused_at_its_end_on_the_tier_answers_the_resident_rows`] over a sealed tier: every block
/// of the tier takes the copy road, and the rows are the same.
#[test]
#[ignore = "reads the Gemma 4 E2B file twice; run with --ignored"]
fn gemma4_e2b_a_ring_seat_reused_at_its_end_on_a_sealed_tier_answers_the_resident_rows() {
    let tier = gemma4_ring_tier_answers_the_resident_rows(
        &PathBuf::from(tenta_test_models::path("bench/gemma-4-E2B_q4_0-it.gguf")),
        24 << 20,
        tenta_device::plugin::repr::precision_role::KV_DISK_SEAL_AES_256_GCM,
    );
    assert_eq!(tier.in_place, Some(false), "a sealed tier is never mapped");
    assert_eq!(tier.read, 0, "nothing of a sealed tier is read in place");
}

/// **A ring seat past the device by its whole need is served from the tier, its rings never leaving the device**
/// (ADR-0069 amendment of 2026-12-08, decision 2 on the one-depth tier, `BlockTable::reserve_together`): E2B under a
/// budget of 28 MiB (about 290 blocks of a lane's 96 KiB), where the request's full lane alone (4,096 positions, 256
/// blocks) is within the device's blocks but its rings and its full lane together are not. The seat's full lane is
/// promised the tier, its oldest blocks spill there, and every row is a resident start's, bit for bit.
///
/// **Mutation.** Tier a seat by one lane's need alone (`reserve_together`'s seat rule off): the promise is refused for
/// room (the window promised short), and this fails at the promise. Let a spill take a live ring: a ring lane holds a block on the
/// tier, and this fails.
#[test]
#[ignore = "reads the Gemma 4 E2B file twice; run with --ignored"]
fn gemma4_e2b_a_ring_seat_past_the_device_answers_the_resident_rows() {
    let tier = gemma4_ring_tier_answers_the_resident_rows(
        &PathBuf::from(tenta_test_models::path("bench/gemma-4-E2B_q4_0-it.gguf")),
        28 << 20,
        tenta_device::plugin::repr::precision_role::KV_DISK_SEAL_NONE,
    );
    assert!(
        tier.full_lane_within_the_card,
        "the full lane alone passes the device under this budget: the case is the seat's whole need"
    );
}

/// **An idle seat's ring on the tier is read back at the seat's own end, bit for bit** (`BlockTable::hold_ring_on_card`'s
/// doc: an idle ring moves with its seat; on a table whose store is the tier the room road takes an idle seat's keep
/// tail last, rings among its lanes, `SeatPool::card_room_for`): E2B under a budget of 24 MiB with two seats. Seat 0
/// writes a 1,200-token prompt and 4 greedy steps and goes idle (its promise lowered to nothing, its blocks kept); seat
/// 1 asks a window past the device and writes a 3,600-token prompt and 4 steps, and the room it takes spills seat 0's
/// full lane and then blocks of a ring onto the tier. Seat 1 is released, and seat 0 is promised again and reused at its
/// end: a row of a known token and 7 greedy steps, a 300-token turn and 8 steps, its ring lanes' tier blocks read
/// through the stream window by lane (`SeatPool::stream_blocks`: absolute positions, the head block below a ring's
/// origin) until the write road brings them back. Every row of both seats is a two-seat pool's that holds everything
/// (4 GiB).
///
/// **Mutation.** The room road's last class (an idle seat's tail on a table whose store is the tier) taken out: seat
/// 1's step waits for ever three blocks short (the table promised it those blocks). A ring's row sent while the shared
/// pool is lent read as a pool of one lane (`SeatPool::send` without its lent lanes): a spill writes the ring's store
/// ids below its origin and the reuse's step is refused, "table entry 75 names block 4294967295". Read a ring lane's
/// tier blocks by the lane's row index instead of absolute position (`stream_blocks` without the origin): a row of
/// seat 0's reuse differs.
#[test]
#[ignore = "reads the Gemma 4 E2B file twice; run with --ignored"]
fn gemma4_e2b_an_idle_seats_ring_on_the_tier_answers_the_resident_rows_at_its_end() {
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    const WINDOW: u64 = 4_096;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = PathBuf::from(tenta_test_models::path("bench/gemma-4-E2B_q4_0-it.gguf"));
    let first: Vec<u32> = (0..1_200_u32)
        .map(|index| 3 + (index * 11) % 30_500)
        .collect();
    let past: Vec<u32> = (0..3_600_u32)
        .map(|index| 1 + (index * 7) % 31_000)
        .collect();
    let turn: Vec<u32> = (0..300_u32)
        .map(|index| 19 + (index * 3) % 28_000)
        .collect();
    /// One step of `seat` from `at`, asked again while the device answers an ordinary `BUSY` (a fill or a rise in
    /// flight, or the room the pool's spills make).
    fn step(
        stepping: &mut Stepping,
        (seat, at): (u32, usize),
        tokens: &[u32],
        intent: &mut u64,
    ) -> (u32, Vec<u8>) {
        let mut waits = 0_usize;
        loop {
            *intent += 1;
            match stepping.seat_row(seat, at as u64, tokens, *intent) {
                Ok((event, token, row)) => {
                    stepping
                        .adapter
                        .wait_event(event, u64::MAX)
                        .expect("waited");
                    return (token, row);
                }
                Err(tenta_device::plugin::error::PluginRefusal::PluginRefused {
                    status: Status::BUSY,
                    ..
                }) => {
                    let reason = last_reason();
                    assert!(
                        reason.contains("a-transfer-in-flight")
                            || reason.contains("pool_room_short"),
                        "seat {seat}, a step from {at}: {reason}"
                    );
                    waits += 1;
                    assert!(waits < 10_000, "a wait that never ends: {reason}");
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                Err(refused) => {
                    panic!(
                        "seat {seat}, a step from {at}: {refused:?}: {}",
                        last_reason()
                    )
                }
            }
        }
    }
    /// `tokens` in passes of 512 from `at` and `steps` greedy steps after them, every row kept; answers the next
    /// position.
    fn write(
        stepping: &mut Stepping,
        (seat, at): (u32, usize),
        (tokens, steps): (&[u32], usize),
        intent: &mut u64,
        rows: &mut Vec<Vec<u8>>,
    ) -> usize {
        let mut token = 0;
        for from in (0..tokens.len()).step_by(512) {
            let end = (from + 512).min(tokens.len());
            let (next, row) = step(stepping, (seat, at + from), &tokens[from..end], intent);
            rows.push(row);
            token = next;
        }
        let mut position = at + tokens.len();
        for _ in 0..steps {
            let (next, row) = step(stepping, (seat, position), &[token], intent);
            rows.push(row);
            token = next;
            position += 1;
        }
        position
    }
    /// The rows of the script, and seat 0's lanes `(ring, on the tier)` before its reuse.
    fn script(
        stepping: &mut Stepping,
        (first, past, turn): (&[u32], &[u32], &[u32]),
    ) -> (Vec<Vec<u8>>, LanesOnTheTier) {
        let mut intent = 120_000_u64;
        let mut rows = Vec::new();
        let promise = |stepping: &mut Stepping, seat: u32, window: u64| {
            let answer = stepping
                .adapter
                .reserve_seat(&stepping.seat(seat), window)
                .expect("an answer");
            // a promise lowered to nothing is granted too: the seat keeps its blocks, idle
            assert_eq!(
                answer.granted, 1,
                "seat {seat} promised {window}: {answer:?}"
            );
        };
        // seat 0's request, then idle: its promise lowered to nothing, its blocks kept
        promise(stepping, 0, WINDOW / 2);
        let end = write(stepping, (0, 0), (first, 4), &mut intent, &mut rows);
        promise(stepping, 0, 0);
        // seat 1's request past the device takes the idle seat's blocks, rings among them
        promise(stepping, 1, WINDOW);
        write(stepping, (1, 0), (past, 4), &mut intent, &mut rows);
        stepping
            .adapter
            .release_seat(&stepping.seat(1))
            .expect("seat 1 released");
        let before_reuse = executor::backend().dense_lanes_on_the_tier(0);
        // seat 0 promised again and reused at its own end
        // (one row of a known token from the end, then 7 greedy steps: decode rows over the tier's ring blocks)
        promise(stepping, 0, WINDOW / 2);
        let position = write(stepping, (0, end), (&[7], 7), &mut intent, &mut rows);
        write(stepping, (0, position), (turn, 8), &mut intent, &mut rows);
        (rows, before_reuse)
    }
    let seating = |bytes: u64| Seating::OneBudgetWindowed {
        seats: 2,
        bytes,
        window: WINDOW,
    };
    let accounting = Role::request(
        role::POOL_ACCOUNTING,
        Role::REQUIRED,
        Role::NATIVE,
        [1, 0, 0, 0],
    );
    executor::reset();
    let mut whole = Stepping::open_seated_planned(&path, seating(4 << 30), &[accounting]);
    let (reference, held) = script(&mut whole, (&first, &past, &turn));
    drop(whole);
    executor::reset();
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/apple-gpu-gemma4-tier-test");
    let _directory = DiskDirectory::at(&directory);
    let plan = [
        accounting,
        Role::request(
            role::KV_DISK_STORE,
            Role::REQUIRED,
            Role::NATIVE,
            [2 << 30, role::KV_DISK_SEAL_NONE, 0, 0],
        ),
    ];
    let mut tiered = Stepping::open_seated_planned(&path, seating(24 << 20), &plan);
    let card = executor::backend()
        .dense_tier_card_blocks()
        .expect("the dense engine's tier");
    let (rows, before_reuse) = script(&mut tiered, (&first, &past, &turn));
    drop(tiered);
    executor::reset();
    eprintln!(
        "real_model {} gemma4 idle ring on the tier: tier_card_blocks={card}; reference lanes={held:?}; seat 0's lanes \
         before its reuse={before_reuse:?}; {} rows",
        path.display(),
        rows.len()
    );
    let (held, _) = held.expect("the dense engine");
    assert!(
        held.iter().all(|&(_, on_tier)| on_tier == 0),
        "the reference holds everything on the device"
    );
    let (lanes, _) = before_reuse.expect("the dense engine");
    assert!(
        lanes.iter().any(|&(ring, on_tier)| ring && on_tier > 0),
        "the idle seat's ring left for the tier before its reuse: {lanes:?}"
    );
    assert_eq!(rows.len(), reference.len());
    for (index, (row, held)) in rows.iter().zip(&reference).enumerate() {
        assert!(
            row == held,
            "row {index}: the tiered load differs from the pool that holds everything"
        );
    }
}

/// A seat's lanes `(ring, blocks on the tier)` and whether the table promises the tier now
/// (`dense_lanes_on_the_tier`).
type LanesOnTheTier = Option<(Vec<(bool, usize)>, bool)>;

/// What [`gemma4_ring_tier_answers_the_resident_rows`] answers: whether the window read the tier in place, the blocks it
/// read so, and whether the request's full lane alone was within the device's blocks.
struct RingTier {
    in_place: Option<bool>,
    read: u64,
    full_lane_within_the_card: bool,
}

/// **The ring tier's script** for the Gemma 4 model at `path` under a tiered budget of `budget` bytes, over a tier sealed
/// as `seal` says, every row compared with a pool that holds everything: seat 0 promised a window of 4,096 positions, a
/// prompt of 3,600 tokens in passes of 512, 4 greedy steps, a turn at its own end (a 400-token chunk and 24 steps: a
/// ring seat stands only at its end, decision 7 of 2026-12-05), then a new request from position zero (a 300-token
/// prompt and 8 steps). After every step no ring lane holds a block on the tier; after the prompt the table promises the
/// tier to a region and the full lane holds blocks there.
fn gemma4_ring_tier_answers_the_resident_rows(
    path: &std::path::Path,
    budget: u64,
    seal: u64,
) -> RingTier {
    use tenta_device::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    const WINDOW: usize = 4_096;
    const BLOCK: usize = 16;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let prompt: Vec<u32> = (0..3_600_u32)
        .map(|index| 1 + (index * 7) % 31_000)
        .collect();
    let turn: Vec<u32> = (0..400_u32)
        .map(|index| 11 + (index * 13) % 30_000)
        .collect();
    let again: Vec<u32> = (0..300_u32)
        .map(|index| 17 + (index * 5) % 29_000)
        .collect();
    /// One step of seat 0 from `first`, asked again while the device answers an ordinary `BUSY` (a fill in flight, or
    /// the room the pool's spills make); after it, no ring lane holds a block on the tier.
    fn step(
        stepping: &mut Stepping,
        first: usize,
        tokens: &[u32],
        intent: &mut u64,
    ) -> (u32, Vec<u8>) {
        let mut waits = 0_usize;
        loop {
            *intent += 1;
            match stepping.seat_row(0, first as u64, tokens, *intent) {
                Ok((event, token, row)) => {
                    stepping
                        .adapter
                        .wait_event(event, u64::MAX)
                        .expect("waited");
                    if let Some((lanes, _)) = executor::backend().dense_lanes_on_the_tier(0) {
                        assert!(
                            lanes.iter().all(|&(ring, on_tier)| !ring || on_tier == 0),
                            "a step from {first}: a ring left the device: {lanes:?}"
                        );
                    }
                    return (token, row);
                }
                Err(tenta_device::plugin::error::PluginRefusal::PluginRefused {
                    status: Status::BUSY,
                    ..
                }) => {
                    let reason = last_reason();
                    assert!(
                        reason.contains("a-transfer-in-flight")
                            || reason.contains("pool_room_short"),
                        "a step from {first}: {reason}"
                    );
                    waits += 1;
                    assert!(waits < 10_000, "a wait that never ends: {reason}");
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                Err(refused) => panic!("a step from {first}: {refused:?}: {}", last_reason()),
            }
        }
    }
    /// The rows of the script, and the seat's lanes `(ring, on the tier)` and the tier's promise after the prompt.
    fn script(
        stepping: &mut Stepping,
        (prompt, turn, again): (&[u32], &[u32], &[u32]),
    ) -> (Vec<Vec<u8>>, LanesOnTheTier) {
        let mut intent = 90_000_u64;
        let mut rows = Vec::new();
        let promise = stepping
            .adapter
            .reserve_seat(&stepping.seat(0), WINDOW as u64)
            .expect("an answer");
        assert_eq!(promise.granted, 1, "the window promised: {promise:?}");
        let decode = |stepping: &mut Stepping,
                      (from, token, steps): (usize, u32, usize),
                      intent: &mut u64,
                      rows: &mut Vec<Vec<u8>>| {
            let mut token = token;
            for at in from..from + steps {
                let (next, row) = step(stepping, at, &[token], intent);
                rows.push(row);
                token = next;
            }
        };
        // the prompt in passes of 512 (the ring word), then 4 greedy steps
        let mut token = 0;
        for at in (0..prompt.len()).step_by(512) {
            let end = (at + 512).min(prompt.len());
            let (next, row) = step(stepping, at, &prompt[at..end], &mut intent);
            rows.push(row);
            token = next;
        }
        decode(stepping, (prompt.len(), token, 4), &mut intent, &mut rows);
        let after_prompt = executor::backend().dense_lanes_on_the_tier(0);
        // a turn at the seat's own end
        let end = prompt.len() + 4;
        let (token, row) = step(stepping, end, turn, &mut intent);
        rows.push(row);
        decode(
            stepping,
            (end + turn.len(), token, 24),
            &mut intent,
            &mut rows,
        );
        // a new request from position zero on the same seat
        stepping
            .adapter
            .truncate_seat(&stepping.seat(0), 0)
            .expect("the host's cut to nothing");
        let (token, row) = step(stepping, 0, again, &mut intent);
        rows.push(row);
        decode(stepping, (again.len(), token, 8), &mut intent, &mut rows);
        (rows, after_prompt)
    }
    let seating = |bytes: u64| Seating::OneBudgetWindowed {
        seats: 1,
        bytes,
        window: WINDOW as u64,
    };
    let accounting = Role::request(
        role::POOL_ACCOUNTING,
        Role::REQUIRED,
        Role::NATIVE,
        [1, 0, 0, 0],
    );
    executor::reset();
    let mut whole = Stepping::open_seated_planned(path, seating(4 << 30), &[accounting]);
    let (reference, held) = script(&mut whole, (&prompt, &turn, &again));
    drop(whole);
    executor::reset();
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/apple-gpu-gemma4-tier-test");
    let _directory = DiskDirectory::at(&directory);
    let plan = [
        accounting,
        Role::request(
            role::KV_DISK_STORE,
            Role::REQUIRED,
            Role::NATIVE,
            [2 << 30, seal, 0, 0],
        ),
    ];
    let mut tiered = Stepping::open_seated_planned(path, seating(budget), &plan);
    let card = executor::backend()
        .dense_tier_card_blocks()
        .expect("the dense engine's tier");
    let read_before =
        crate::kv_stream::READ_IN_PLACE_BLOCKS.load(std::sync::atomic::Ordering::Relaxed);
    let (rows, after_prompt) = script(&mut tiered, (&prompt, &turn, &again));
    let in_place = executor::backend().dense_tier_read_in_place();
    let read = crate::kv_stream::READ_IN_PLACE_BLOCKS.load(std::sync::atomic::Ordering::Relaxed)
        - read_before;
    drop(tiered);
    executor::reset();
    eprintln!(
        "real_model {} gemma4 ring tier seal={seal} budget={budget}: tier_card_blocks={card}; reference lanes={held:?}; \
         tiered lanes after the prompt={after_prompt:?}; {} rows; read_in_place={in_place:?} blocks_read_in_place={read}",
        path.display(),
        rows.len()
    );
    assert_eq!(rows.len(), reference.len());
    for (index, (row, held)) in rows.iter().zip(&reference).enumerate() {
        assert!(
            row == held,
            "row {index}: the tiered load differs from the pool that holds everything"
        );
    }
    let (held, _) = held.expect("the dense engine");
    assert!(
        held.iter().all(|&(_, on_tier)| on_tier == 0),
        "the reference holds everything on the device"
    );
    let (lanes, tiered_now) = after_prompt.expect("the dense engine");
    assert!(tiered_now, "the seat past the device is promised the tier");
    assert!(
        lanes.iter().any(|&(ring, on_tier)| !ring && on_tier > 0),
        "the prompt's oldest full-lane blocks left for the tier: {lanes:?}"
    );
    RingTier {
        in_place,
        read,
        full_lane_within_the_card: WINDOW / BLOCK <= card,
    }
}

/// **A streamed dense model verifies speculative rows, and every row is the single step's of the
/// model held whole, bit for bit** (ABI 20 group 22 over ADR-0040): Bielik 7B once whole, two
/// prompts stepped token by token for the reference rows, then placed under `--weights-on-card
/// 2 GiB` so more than half of its arena streams. Streamed: verify runs of 1, 2, 5 and 9 rows on
/// one seat, a commit that gives rows back and the two single steps after it; two seats' runs in
/// one verify pass and their two steps in one batched step (each streamed layer staged once for
/// all the rows); and a flagged run's device picks. A verify is the cheapest a streamed token
/// gets: the pass reads each streamed layer once for every row of the run.
///
/// **Mutation.** Stage a layer for the first row only, read a verify row's plane from the other
/// staging slot, or let a second run's rows start at the first run's offset: a row differs.
#[test]
#[ignore = "reads a 4.5 GB model file twice; run with --ignored"]
fn bielik_7b_streamed_verify_rows_are_the_rows_the_whole_models_single_steps_answer() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = bielik_7b();
    let seating = Seating::Bound {
        seats: 3,
        pool_positions: 1536,
    };
    let prompts: Vec<Vec<u32>> = (0..2_u32)
        .map(|which| (0..64).map(|index| 1 + index + 97 * which).collect())
        .collect();
    executor::reset();
    let mut whole = Stepping::open_seated(&path, seating);
    let references: Vec<(Vec<Vec<u8>>, Vec<u32>)> = prompts
        .iter()
        .enumerate()
        .map(|(which, prompt)| {
            let answered = whole.seat_rows(0, prompt, 12, 6000 + 1000 * which as u64);
            whole
                .adapter
                .release_seat(&whole.seat(0))
                .expect("the reference seat released");
            answered
        })
        .collect();
    drop(whole);
    executor::reset();
    let mut streamed = Stepping::open_placed(
        &path,
        Placing::Host {
            ceiling: Some(2 << 30),
            free: None,
        },
        seating,
    );
    let on_disk = executor::backend().weights_on_disk_of_the_one_model();
    assert!(
        on_disk > 2 << 30,
        "{on_disk} bytes on disk: the run does not stream most of the arena"
    );
    let at = prompts[0].len() as u64;
    // every execute of the streamed model under a rising intent (the adapter's watermark)
    let intent = std::cell::Cell::new(20_000_u64);
    let next_intent = || {
        intent.set(intent.get() + 1);
        intent.get()
    };
    // A prompt on `slot`, its row the whole model's.
    let seat_prompt = |streamed: &mut Stepping, slot: u32, which: usize| {
        let (event, token, row) = streamed
            .seat_row(slot, 0, &prompts[which], next_intent())
            .unwrap_or_else(|refused| {
                panic!("the prompt, streamed: {refused:?}: {}", last_reason())
            });
        streamed
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        assert!(row == references[which].0[0], "the streamed prompt row");
        assert_eq!(token, references[which].1[0]);
    };
    let (rows_ref, tokens_ref) = &references[0];
    for rows_run in [1_usize, 2, 5, 9] {
        seat_prompt(&mut streamed, 1, 0);
        let run: Vec<u32> = tokens_ref[..rows_run].to_vec();
        let rows = streamed
            .verify(&[(1, at, run)])
            .expect("a verify pass of a streamed run");
        for (index, row) in rows.iter().enumerate() {
            assert!(
                *row == rows_ref[index + 1],
                "{rows_run} rows: streamed verify row {index} is not the whole model's single \
                 step's row"
            );
        }
        let kept = if rows_run > 3 { rows_run as u64 - 3 } else { 1 };
        assert_eq!(streamed.commit(&[(1, kept)]).expect("a commit"), 1);
        for step in 0..2_u64 {
            let next = kept + step;
            let (event, token, row) = streamed
                .seat_row(1, at + next, &[tokens_ref[next as usize]], next_intent())
                .expect("a step after the commit");
            streamed
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            assert!(
                row == rows_ref[next as usize + 1],
                "{rows_run} rows, {kept} kept: the streamed step {step} after the commit differs"
            );
            assert_eq!(token, tokens_ref[next as usize + 1]);
        }
        streamed
            .adapter
            .release_seat(&streamed.seat(1))
            .expect("released");
    }
    // Two seats' runs in one pass, then their steps in one batched step.
    seat_prompt(&mut streamed, 1, 0);
    seat_prompt(&mut streamed, 2, 1);
    let lengths = [5_usize, 8];
    let runs: Vec<(u32, u64, Vec<u32>)> = lengths
        .iter()
        .enumerate()
        .map(|(which, length)| {
            (
                1 + which as u32,
                at,
                references[which].1[..*length].to_vec(),
            )
        })
        .collect();
    let rows = streamed
        .verify(&runs)
        .expect("two runs in one streamed pass");
    let mut answered = rows.iter();
    for (which, length) in lengths.iter().enumerate() {
        for index in 0..*length {
            assert!(
                answered.next().expect("a row a token") == &references[which].0[index + 1],
                "two runs: run {which} row {index} is not the whole model's single step's row"
            );
        }
    }
    assert_eq!(
        streamed
            .commit(&[(1, lengths[0] as u64), (2, lengths[1] as u64)])
            .expect("both commits"),
        2
    );
    let steps: Vec<(u32, u32, u64)> = lengths
        .iter()
        .enumerate()
        .map(|(which, length)| {
            (
                1 + which as u32,
                references[which].1[*length],
                at + *length as u64,
            )
        })
        .collect();
    let rows = streamed
        .rows_of(&steps)
        .expect("two streamed seats in one step");
    for (which, length) in lengths.iter().enumerate() {
        assert!(
            rows[which] == references[which].0[*length + 1],
            "the batched step of seat {which} after its verify differs"
        );
    }
    // A flagged run answers the device's picks of the same rows.
    let first = at + lengths[0] as u64 + 1;
    let run: Vec<u32> = tokens_ref[lengths[0] + 1..lengths[0] + 4].to_vec();
    let (rows, picks) = streamed
        .verify_greedy_of(&[(1, first, run)], &[1])
        .expect("a flagged streamed run");
    assert!(rows.is_empty(), "every row flagged");
    let picked: Vec<u32> = picks.iter().map(|pick| pick.token).collect();
    assert_eq!(
        picked,
        tokens_ref[lengths[0] + 2..lengths[0] + 5],
        "the device picks of a streamed verify"
    );
    println!(
        "real_model bielik-7b streamed verify weights_on_disk={on_disk}: runs of 1, 2, 5 and 9 \
         rows, two seats in one pass and in one batched step, three device picks, every row the \
         whole model's single step's"
    );
    drop(streamed);
    executor::reset();
}

/// **A DFlash drafter beside a streamed dense model drafts what it drafts beside the model held
/// whole** (TF-P02-104): Bielik 7B with a synthetic drafter 4,096 wide reading the residual rows of
/// layers 3, 7, 11, 15 and 19, once whole and once under `--weights-on-card 2 GiB`, where the
/// streamed run starts at layer 16 (asserted between 4 and 19), so layer 19's rows are captured from
/// a staging slot in a later command buffer of the pass than the resident layers' rows. The same words on both: a prompt on each of two seats, a draft of
/// each seat alone and of both together, a step and a draft, a verify of four rows with a commit of
/// two and a draft, a batched step of both seats and a draft of both. Every draft and every verify
/// row is the same. The drafter's tokens mean nothing; that its context is the target's rows does.
///
/// **Mutation.** Capture a layer's rows before the command buffer that wrote them, or drop the
/// capture of a layer past a cut: a draft differs.
#[test]
#[ignore = "reads a 4.5 GB model file twice; run with --ignored"]
fn bielik_7b_a_drafter_beside_the_streamed_model_drafts_as_beside_the_whole() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = bielik_7b();
    let seating = Seating::Bound {
        seats: 2,
        pool_positions: 1536,
    };
    // every draft and verify row of the sequence, in order
    let sequence = |stepping: &mut Stepping| -> (Vec<Vec<Vec<u32>>>, Vec<Vec<u8>>) {
        let model = stepping.seat(0).model.0.raw;
        let vocabulary = executor::backend()
            .with_engine(model, |engine, _, _| engine.dflash_vocabulary())
            .expect("an engine");
        let (mut shape, image) = synthetic_dflash_of(vocabulary, SyntheticHead::Finite, 4096);
        // (the synthetic image's mask token is a Qwen id; any id of this vocabulary serves)
        shape.mask_token = 4;
        executor::backend()
            .with_engine(model, |engine, device, _| {
                engine.attach_dflash_ring(device, &image, &shape, 2048, 1280)
            })
            .expect("an engine")
            .expect("the drafter attaches to an empty engine");
        let batch = |requests: &[(usize, u32)], want: usize| -> Vec<Vec<u32>> {
            executor::backend()
                .with_engine(model, |engine, device, arena| {
                    engine.dflash_batch(device, arena, requests, want)
                })
                .expect("an engine")
                .expect("a draft")
        };
        let prompts: [Vec<u32>; 2] = [
            (0..300).map(|index| 1 + index as u32).collect(),
            (0..70).map(|index| 500 + 3 * index as u32).collect(),
        ];
        let mut tokens = [0_u32; 2];
        for (slot, prompt) in prompts.iter().enumerate() {
            let (event, token, _) = stepping
                .seat_row(slot as u32, 0, prompt, 8001 + slot as u64)
                .expect("a prompt");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            tokens[slot] = token;
        }
        let mut drafts = vec![
            batch(&[(0, tokens[0])], 7),
            batch(&[(1, tokens[1])], 7),
            batch(&[(0, tokens[0]), (1, tokens[1])], 7),
        ];
        let at = prompts[0].len() as u64;
        let (event, next, _) = stepping
            .seat_row(0, at, &[tokens[0]], 8010)
            .expect("a step");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        drafts.push(batch(&[(0, next)], 5));
        let rows = stepping
            .verify(&[(0, at + 1, vec![next, 9, 11, 13])])
            .expect("a verify");
        stepping.commit(&[(0, 2)]).expect("a commit");
        drafts.push(batch(&[(0, 5)], 4));
        let both = stepping
            .rows_of(&[(0, 9, at + 3), (1, tokens[1], prompts[1].len() as u64)])
            .expect("a batched step");
        drafts.push(batch(&[(0, 17), (1, 23)], 6));
        let mut rows = rows;
        rows.extend(both);
        (drafts, rows)
    };
    executor::reset();
    let mut whole = Stepping::open_seated(&path, seating);
    let (drafts_whole, rows_whole) = sequence(&mut whole);
    drop(whole);
    executor::reset();
    let mut streamed = Stepping::open_placed(
        &path,
        Placing::Host {
            ceiling: Some(2 << 30),
            free: None,
        },
        seating,
    );
    let on_disk = executor::backend().weights_on_disk_of_the_one_model();
    let resident = executor::backend()
        .resident_layers_of_the_one_model()
        .expect("a streamed run");
    assert!(
        on_disk > 2 << 30,
        "{on_disk} bytes on disk: the run does not stream most of the arena"
    );
    // the test's premise: a captured layer lies in the streamed run (the last is 19), so its rows are
    // captured from a staging slot in a command buffer after the one that captured the resident ones
    let first = executor::backend()
        .first_streamed_layer_of_the_one_model()
        .expect("a streamed run");
    assert!(
        (4..=19).contains(&first),
        "the first streamed layer is {first}: no captured layer streams beside a resident one"
    );
    let (drafts, rows) = sequence(&mut streamed);
    assert!(
        drafts.iter().flatten().all(|draft| !draft.is_empty()),
        "every request drafted"
    );
    assert_eq!(drafts, drafts_whole, "the drafts beside the streamed model");
    assert_eq!(rows.len(), rows_whole.len());
    for (index, (row, reference)) in rows.iter().zip(&rows_whole).enumerate() {
        assert!(row == reference, "row {index} differs beside the drafter");
    }
    println!(
        "real_model bielik-7b streamed with a drafter weights_on_disk={on_disk} \
         resident_layers_bytes={resident} first_streamed_layer={first}: {} drafts and {} rows, each the whole model's",
        drafts.len(),
        rows.len()
    );
    drop(streamed);
    executor::reset();
}

/// **A streamed dense model's seat is swapped out and brought back as a resident one's is** (group
/// 16, and the image roads beside it): the swap cycle of `bielik_7b_...swap...` with the top layers
/// streamed. The engine's pass set holds two staging slots after the layers' caches, and the image
/// roads read and write the caches alone: read as a thirty-third layer's key and value planes, the
/// slots made every prefix image two planes a block too long (an export missed, a park carried
/// weight bytes and wrote them back into the slots).
///
/// **Mutation.** Hand the image roads every buffer of the set: the parked bytes are not the
/// layout's and the cycle fails.
#[test]
#[ignore = "reads a 4.5 GB model file; run with --ignored"]
fn bielik_7b_streamed_a_swapped_out_request_resumes_bit_for_bit() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    run_swap_cycle_placed(
        &bielik_7b(),
        Placing::Host {
            ceiling: Some(2 << 30),
            free: None,
        },
        false,
        "bielik-7b streamed",
        &[],
    );
    assert!(
        executor::backend().weights_on_disk_of_the_one_model() > 2 << 30,
        "the cycle ran on a model that streams"
    );
    executor::reset();
}

/// **How a drafter beside the 4B is attached and asked**, for [`qwen35_4b_drafters_beside_the_streamed_model_draft_as_beside_the_whole`].
#[derive(Clone, Copy)]
enum BesideDrafter {
    /// A synthetic DFlash image 2,560 wide reading layers 3, 7, 11, 15 and 19.
    DFlash,
    /// A synthetic MTP head of the model's shape.
    Mtp,
}

/// Every draft and every row of one fixed sequence of words on the 4B with `drafter` attached.
fn drafter_sequence(
    stepping: &mut Stepping,
    drafter: BesideDrafter,
) -> (Vec<Vec<u32>>, Vec<Vec<u8>>) {
    let model = stepping.seat(0).model.0.raw;
    match drafter {
        BesideDrafter::DFlash => {
            let vocabulary = executor::backend()
                .with_engine(model, |engine, _, _| engine.dflash_vocabulary())
                .expect("an engine");
            let (shape, image) = synthetic_dflash_of(vocabulary, SyntheticHead::Finite, 2560);
            executor::backend()
                .with_engine(model, |engine, device, _| {
                    engine.attach_dflash_ring(device, &image, &shape, 2048, 1280)
                })
                .expect("an engine")
                .expect("the drafter attaches to an empty engine");
        }
        BesideDrafter::Mtp => attach_synthetic_mtp(model, SyntheticHead::Finite),
    }
    let draft = |requests: &[(usize, u32)], want: usize| -> Vec<Vec<u32>> {
        executor::backend()
            .with_engine(model, |engine, device, arena| match drafter {
                BesideDrafter::DFlash => engine.dflash_batch(device, arena, requests, want),
                BesideDrafter::Mtp => requests
                    .iter()
                    .map(|&(seat, token)| engine.draft_tokens(device, arena, seat, token, want))
                    .collect(),
            })
            .expect("an engine")
            .expect("a draft")
    };
    let prompts: [Vec<u32>; 2] = [
        (0..300).map(|index| 1 + index as u32).collect(),
        (0..70).map(|index| 500 + 3 * index as u32).collect(),
    ];
    let mut tokens = [0_u32; 2];
    for (slot, prompt) in prompts.iter().enumerate() {
        let (event, token, _) = stepping
            .seat_row(slot as u32, 0, prompt, 8001 + slot as u64)
            .expect("a prompt");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        tokens[slot] = token;
    }
    let mut drafts = draft(&[(0, tokens[0])], 4);
    drafts.extend(draft(&[(1, tokens[1])], 4));
    drafts.extend(draft(&[(0, tokens[0]), (1, tokens[1])], 4));
    let at = prompts[0].len() as u64;
    let (event, next, _) = stepping
        .seat_row(0, at, &[tokens[0]], 8010)
        .expect("a step");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    drafts.extend(draft(&[(0, next)], 3));
    let mut rows = stepping
        .verify(&[(0, at + 1, vec![next, 9, 11, 13])])
        .expect("a verify");
    stepping.commit(&[(0, 2)]).expect("a commit");
    drafts.extend(draft(&[(0, 5)], 3));
    rows.extend(
        stepping
            .rows_of(&[(0, 9, at + 3), (1, tokens[1], prompts[1].len() as u64)])
            .expect("a batched step"),
    );
    drafts.extend(draft(&[(0, 17), (1, 23)], 3));
    (drafts, rows)
}

/// **A DFlash drafter and the MTP head beside a streamed hybrid model draft what they draft beside
/// the model held whole** (TF-P02-104, `apple-drafters-beside-streamed-hybrid-design-20261121.md`
/// step 1): Qwen3.5 4B with a synthetic DFlash image and, apart, a synthetic MTP head, each once
/// whole and once under `--weights-on-card 1 GiB`, where the streamed run starts below the last
/// captured layer (asserted), so captured rows come from staging slots in later command buffers of
/// a pass. The same words on both: prompts on two seats, drafts alone and together, a step and a
/// draft, a verify of four rows with a commit of two (the recurrent state replayed) and a draft, a
/// batched step and a draft of both seats. Every draft and every row is the same.
///
/// **Mutation.** Capture a layer's rows before the command buffer that wrote them, or follow the
/// head from a buffer a cut closed: a draft differs.
#[test]
#[ignore = "reads the 2.7 GB Qwen3.5 4B file four times; run with --ignored"]
fn qwen35_4b_drafters_beside_the_streamed_model_draft_as_beside_the_whole() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = qwen35("Qwen3.5-4B-Q4_K_M.gguf");
    let seating = Seating::Bound {
        seats: 2,
        pool_positions: 1536,
    };
    for drafter in [BesideDrafter::DFlash, BesideDrafter::Mtp] {
        executor::reset();
        let mut whole = Stepping::open_seated(&path, seating);
        let (drafts_whole, rows_whole) = drafter_sequence(&mut whole, drafter);
        drop(whole);
        executor::reset();
        let mut streamed = Stepping::open_placed(
            &path,
            Placing::Host {
                ceiling: Some(1 << 30),
                free: None,
            },
            seating,
        );
        let first = executor::backend()
            .first_streamed_layer_of_the_one_model()
            .expect("a streamed run");
        assert!(
            (4..=19).contains(&first),
            "the first streamed layer is {first}: no captured layer streams beside a resident one"
        );
        let (drafts, rows) = drafter_sequence(&mut streamed, drafter);
        assert!(
            drafts.iter().all(|draft| !draft.is_empty()),
            "every request drafted"
        );
        assert_eq!(drafts, drafts_whole, "the drafts beside the streamed model");
        assert_eq!(rows.len(), rows_whole.len());
        for (index, (row, reference)) in rows.iter().zip(&rows_whole).enumerate() {
            assert!(row == reference, "row {index} differs beside the drafter");
        }
        println!(
            "real_model qwen35-4b streamed from layer {first} beside {}: {} drafts and {} rows, each the whole model's",
            match drafter {
                BesideDrafter::DFlash => "a DFlash drafter",
                BesideDrafter::Mtp => "the MTP head",
            },
            drafts.len(),
            rows.len()
        );
        drop(streamed);
    }
    executor::reset();
}

/// **A dense model may stream every one of its layers** (the 3 GiB start of Bielik beside its DFlash
/// drafter, 2026-11-21): under `--weights-on-card` of the window and the tail and little more, no
/// layer stays below the streamed run, so the arena's part below it is empty. The load was refused
/// (`an allocation of zero bytes`); it now places the run from layer 0 and answers the whole model's
/// logits, the prompt and two continuations bit for bit.
///
/// **Mutation.** Allocate the empty part as it is: the load is refused.
#[test]
#[ignore = "reads a 4.5 GB model file twice; run with --ignored"]
fn bielik_7b_every_layer_streamed_gives_the_logits_held_whole() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = bielik_7b();
    let prompt: Vec<u32> = (0..64).map(|index| 1 + index as u32).collect();
    executor::reset();
    let mut whole = Stepping::open(&path);
    let (whole_rows, whole_tokens) = whole.rows(&prompt, 2);
    drop(whole);
    executor::reset();
    let mut streamed = Stepping::open_with(
        &path,
        Placing::Host {
            ceiling: Some(420 << 20),
            free: None,
        },
    );
    assert_eq!(
        executor::backend().first_streamed_layer_of_the_one_model(),
        Some(0),
        "every layer streams"
    );
    let (rows, tokens) = streamed.rows(&prompt, 2);
    assert_eq!(tokens, whole_tokens);
    for (step, (row, reference)) in rows.iter().zip(&whole_rows).enumerate() {
        assert!(
            row == reference,
            "step {step}: the row differs with every layer streamed"
        );
    }
    drop(streamed);
    executor::reset();
}

/// **The host's ledger holds what this backend allocates on one memory** (TF-P02-077 Q9 review
/// M-1): Bielik 7B placed through the host's rule (`tenta_serving::placement`) over this backend's
/// own reports, once under `--weights-on-card 2 GiB` and once under the default fit on a device held
/// down to 3.5 GiB free. In both, the resident layers the backend placed are at most what the host
/// carved for them (the ceiling less the window and the tail; the fit less the working set, the
/// headroom, the smallest cache, the window and the tail), and after the seal and a step the device
/// still has its headroom free — nothing the host did not count was allocated.
///
/// **Mutation.** Let the backend take the whole ceiling, or drop the window and tail or the cache
/// from its fit: the resident layers pass the host's figure.
#[test]
#[ignore = "reads a 4.5 GB model file twice; run with --ignored on the Apple GPU"]
fn the_host_ledger_holds_what_the_backend_allocates_on_one_memory() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = bielik_7b();
    let prompt: Vec<u32> = (0..64).map(|index| 1 + index as u32).collect();
    for (name, placing) in [
        (
            "at most 2 GiB",
            Placing::Host {
                ceiling: Some(2 << 30),
                free: None,
            },
        ),
        (
            "fit, 3.5 GiB free",
            Placing::Host {
                ceiling: None,
                free: Some(7 << 29),
            },
        ),
    ] {
        executor::reset();
        let mut stepping = Stepping::open_with(&path, placing);
        let ledger = stepping.ledger.expect("the host's prediction");
        let resident = executor::backend()
            .resident_layers_of_the_one_model()
            .expect("a streamed run");
        assert!(
            resident <= ledger.resident,
            "{name}: the backend placed {resident} bytes of resident layers, the host carved \
             {}",
            ledger.resident
        );
        let (_, tokens) = stepping.rows(&prompt, 1);
        let after = stepping
            .adapter
            .placement_capabilities(stepping.device)
            .expect("a report");
        assert!(
            after.device_free >= ledger.report.driver_headroom,
            "{name}: {} bytes free after the step, below the {} the host left as headroom",
            after.device_free,
            ledger.report.driver_headroom
        );
        println!(
            "real_model ledger {name}: host_resident={} backend_resident={resident} \
             host_ceiling={} free_before={} free_after={} tokens={tokens:?}",
            ledger.resident, ledger.host_ceiling, ledger.report.device_free, after.device_free
        );
        drop(stepping);
    }
    executor::reset();
}

/// **A byte flipped in the spill file refuses the step that would read it, by tensor and leaf, and
/// every later step answers the same** (TF-P02-077 Q9 review M-2): Bielik 7B streamed, one prompt
/// pass, then the first byte of the first streamed unit's first tensor flipped in the spill file.
/// The next step stages that unit again and refuses `ModelChunkMismatch` naming the tensor and leaf
/// 0; the stream is poisoned, so the step after answers the same refusal and the seat has not
/// moved. The engine reaches no slot without the per-leaf check.
///
/// **Mutation.** Name a slot for the pass without `stage_in_place`, leave a refused slot as read, or forget
/// the first fault: the step is answered, the slot is not zeros or the second refusal differs.
#[test]
#[ignore = "reads a 4.5 GB model file; run with --ignored on the Apple GPU"]
fn a_flipped_spill_byte_refuses_the_streamed_step_by_tensor_and_leaf() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = bielik_7b();
    executor::reset();
    let mut stepping = Stepping::open_with(
        &path,
        Placing::Host {
            ceiling: Some(2 << 30),
            free: None,
        },
    );
    let prompt: Vec<u32> = (0..64).map(|index| 1 + index as u32).collect();
    let (_, tokens) = stepping.rows(&prompt, 0);
    let tensor = executor::backend()
        .corrupt_the_first_streamed_byte()
        .expect("a streamed unit to corrupt");
    for attempt in 0..2 {
        let (answer, held) =
            executor::backend().engine_step_directly(prompt.len(), &[tokens[0]], 512);
        match answer {
            Err(crate::refusal::AppleRefusal::ModelChunkMismatch {
                tensor: refused,
                leaf,
            }) => {
                assert_eq!(
                    (refused.as_str(), leaf),
                    (tensor.as_str(), 0),
                    "attempt {attempt}"
                );
            }
            other => panic!("attempt {attempt}: {other:?}"),
        }
        assert_eq!(
            held,
            prompt.len(),
            "attempt {attempt}: the refusal moved the seat"
        );
        // the unit is read straight into its slot and checked there: the refused layer's slot (unit 0,
        // slot 0) is left all zeros, so nothing of it stays where a pass could read it
        let zeroed = executor::backend().staging_slots_zeroed_of_the_one_engine();
        assert_eq!(zeroed.len(), 2, "two staging slots");
        assert!(
            zeroed[0],
            "attempt {attempt}: the refused layer's bytes stayed in its slot"
        );
    }
    drop(stepping);
    executor::reset();
}

/// **The Qwen3.5 hybrids through group 4 on the M4: their frozen tokens, a recurrent seat that
/// refuses to rewind and starts again from zero bit for bit** (TF-P02-077).
///
/// Each file is admitted by serving, produced as a `qwen35-hybrid` manifest, loaded through group
/// 13 and stepped by the hybrid engine (`crate::hybrid`): the gated delta rule on Metal, the
/// interleaved `Q5_K`, `Q8_0`, `Q4_K` and `Q6_K` products and the head tied to the interleaved
/// embedding. The first token and four greedy continuations are the CPU reference's record. A step
/// from position 100 of a seat holding 512 is refused and leaves it where it was — a recurrent seat
/// does not rewind — and the prompt asked again from zero answers the first row bit for bit, so
/// the state and convolution window were cleared.
///
/// **Mutations.** Let the engine admit a rewind, or skip the clear at position zero: the rewind
/// through group 4 is answered, or the second prompt's row differs. Read the head at group shift zero, or the tied
/// embedding row-major: the tokens differ.
#[test]
#[ignore = "reads the 0.5 GB and 2.7 GB Qwen3.5 files; run with --ignored on the Apple GPU"]
fn qwen35_hybrids_give_their_frozen_tokens_through_group_4() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (name, frozen) in [
        ("Qwen3.5-0.8B-Q4_K_M.gguf", FROZEN_QWEN35_08B),
        ("Qwen3.5-4B-Q4_K_M.gguf", FROZEN_QWEN35_4B),
    ] {
        executor::reset();
        let mut stepping = Stepping::open(&qwen35(name));
        let prompt: Vec<u32> = (0..512).map(|index| 1 + index as u32).collect();
        let (event, first, first_row) = stepping.step_row(0, &prompt, 1000).expect("the prompt");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        assert_eq!(first, frozen.0, "{name}: the first token");
        let held = || executor::backend().engine_held().expect("one engine");
        assert_eq!(held(), 512, "{name}: the prompt");
        // **Through group 4** (review L-5): a rewind, a step past what the seat holds, and a step
        // past the selected context are each refused by `execute`, and none moves the seat.
        for (from, tokens, intent, why) in [
            (100_u64, vec![first], 1002_u64, "a rewind to 100"),
            (
                513,
                vec![first],
                1003,
                "a step from 513 of a seat holding 512",
            ),
            (
                1020,
                vec![first; 8],
                1004,
                "a step past the selected context",
            ),
        ] {
            assert!(
                stepping.step(from, &tokens, intent).is_err(),
                "{name}: {why} was answered"
            );
            assert_eq!(held(), 512, "{name}: {why} moved the seat");
        }

        let (event, again, again_row) = stepping.step_row(0, &prompt, 1005).expect("again");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        assert_eq!(again, first, "{name}: the prompt again");
        assert!(
            again_row == first_row,
            "{name}: the prompt from zero again answered another row: the state was not cleared"
        );

        let mut tokens = vec![first];
        for (step, position) in (512..516_u64).enumerate() {
            let (event, next) = stepping
                .step(position, &[tokens[tokens.len() - 1]], 1100 + step as u64)
                .expect("a continuation");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            tokens.push(next);
        }
        assert_eq!(tokens[1..], frozen.1, "{name}: the four continuations");
        println!(
            "real_model {name} first={first} produced={:?}",
            &tokens[1..]
        );
        executor::reset();
    }
}

/// **The FP4 profiles' frozen tokens over the synthetic 512-token prompt** (ids 1 to 512, greedy).
/// **Measured on Metal on 2026-10-25 (M5 Max), compared with AMD's greedy reference (prompt ids 1..512, spec/drafter off): NVFP4's four tokens equal AMD's exact row; MXFP4's first four equal AMD's, the fifth (1) equals AMD's `auto` row (FP8 KV) and differs from its `exact` row (27) also with f16 KV (`--precision exact`: 29, 220, 197, 197, 1, 197)**: the
/// first token and the four that follow. They guard the Metal path against change (dropping the
/// tensor scale moves them to zeros); they are not an independent reference.
const FROZEN_QWEN36_NVFP4: Option<(u32, [u32; 4])> = Some((732, [612, 82, 29, 248_046]));
// **Moved on 2026-11-03 by the ONE attention tree (64-position chunks, chunk-local maxima; commit 961400f2c)**:
// the first token stays 29 and the continuations were `[220, 197, 197, 1]` (AMD's exact row for the first
// four); with the attention summing in the one order they are `[220, 492, 220, 197]`. A 4-bit-activation
// model of this size takes another greedy path from the first rounding that differs; the path is
// frozen again here, and no longer compared with AMD's.
const FROZEN_QWEN38_MXFP4: Option<(u32, [u32; 4])> = Some((29, [220, 492, 220, 197]));

/// One FP4 model through group 4: the 512-token prompt twice from zero (the same row, so the state
/// was cleared), four continuations, all against `frozen` when it is pinned.
fn run_fp4_frozen(name: &str, frozen: Option<(u32, [u32; 4])>) {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = PathBuf::from(tenta_test_models::path(""))
        .join("fp4")
        .join(name);
    assert!(
        path.is_file(),
        "the real-model test needs {name} at {}",
        path.display()
    );
    let mut stepping = Stepping::open(&path);
    let prompt: Vec<u32> = (0..512).map(|index| 1 + index as u32).collect();
    let (event, first, first_row) = stepping.step_row(0, &prompt, 1000).expect("the prompt");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    let (event, again, again_row) = stepping.step_row(0, &prompt, 1001).expect("again");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    assert_eq!(again, first, "{name}: the prompt again");
    assert!(
        again_row == first_row,
        "{name}: the prompt from zero again answered another row"
    );
    let mut tokens = vec![first];
    for (step, position) in (512..516_u64).enumerate() {
        let (event, next) = stepping
            .step(position, &[tokens[tokens.len() - 1]], 1100 + step as u64)
            .expect("a continuation");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        tokens.push(next);
    }
    println!(
        "real_model {name} first={first} produced={:?}",
        &tokens[1..]
    );
    if let Some(frozen) = frozen {
        assert_eq!(first, frozen.0, "{name}: the first token");
        assert_eq!(tokens[1..], frozen.1, "{name}: the four continuations");
    }
    executor::reset();
}

/// **Qwen3.6 27B NVFP4 (profile `amd-qwen36-nvfp4`) runs through group 4**: resident NVFP4
/// matrices under per-group E4M3 scales and per-tensor scales, a `Q8_0` embedding and head.
///
/// **Mutation.** Drop `scale_in_place` from `encode_product`: the tokens move.
#[test]
#[ignore = "reads the 18 GB frozen NVFP4 file; run with --ignored"]
fn qwen36_27b_nvfp4_gives_its_frozen_tokens_through_group_4() {
    run_fp4_frozen("qwen36-27b-NVFP4.gguf", FROZEN_QWEN36_NVFP4);
}

/// **Qwen3.8 27B MXFP4 (profile `amd-qwen38-mxfp4`) runs through group 4**: resident MXFP4 matrices
/// under E8M0 scales, a BF16 embedding and head, activations exact (no W4A4 product here).
#[test]
#[ignore = "reads the 18 GB frozen MXFP4 file; run with --ignored"]
fn qwen38_27b_mxfp4_gives_its_frozen_tokens_through_group_4() {
    run_fp4_frozen("qwen38-27b-mxfp4-w4a4.gguf", FROZEN_QWEN38_MXFP4);
}

/// **Qwen3.8 27B Q4_K_M (profile `amd-qwen38-mixed`) runs through group 4 and gives AMD's frozen
/// sequence** (`[220, 361, 64, 29]` after 29, `evidence/TF-P02-056/summary.md`): the standard mixed
/// quantization (`Q4_K`, `Q6_K`, `Q8_0` planes) of the hybrid engine on the frozen file.
///
/// **Mutation.** Read a `Q6_K` plane with the `Q4_K` kernel: the tokens move.
#[test]
#[ignore = "reads the 18 GB frozen Q4_K_M file; run with --ignored"]
fn qwen38_27b_q4_k_m_gives_its_frozen_tokens_through_group_4() {
    run_fp4_frozen("qwen38-27b-Q4_K_M.gguf", FROZEN_QWEN38_MIXED);
}

/// The frozen record of `qwen38-27b-Q4_K_M.gguf` on prompt ids 1..512: the first token and the four
/// that follow, the AMD engine's (`evidence/TF-P02-056/summary.md`); Metal gives the same.
const FROZEN_QWEN38_MIXED: Option<(u32, [u32; 4])> = Some((29, [220, 361, 64, 29]));

/// **Single-stream decode profile** (diagnostic, run by hand): a 512-token prompt, then 32 single
/// steps; per step the wall clock of the call and the device's own span (`last_step_occupancy`), and
/// the weight bytes a step reads over the wall and the device time. Prints, asserts nothing.
/// `cargo test --release --features apple-gpu decode_profile_of -- --ignored --nocapture`
#[test]
#[ignore = "reads a 17 GB model file; run by hand"]
fn decode_profile_of_a_resident_model() {
    decode_profile(crate::diagnostics::AppleDiagnostics::default());
}

/// **The same decode profile with the per-kernel table** (`--diagnostics apple-profile` through
/// [`crate::diagnostics::set`]): the prompt's table and the steps' table print to standard error. Every
/// dispatch is its own command buffer, so the walls it prints are not serving walls. Run it alone: the
/// instruments are fixed once a process.
/// `cargo test --release --features apple-gpu decode_profile_by_kernel -- --ignored --nocapture`
#[test]
#[ignore = "reads a 17 GB model file; run by hand, alone"]
fn decode_profile_by_kernel_of_a_resident_model() {
    decode_profile(crate::diagnostics::AppleDiagnostics {
        profile: Some(None),
        ..crate::diagnostics::AppleDiagnostics::default()
    });
}

/// **The same decode profile with each hybrid pass's stage times** (`--diagnostics stage-times`
/// through [`crate::diagnostics::set`]). Run it alone: the instruments are fixed once a process.
/// `cargo test --release --features apple-gpu decode_profile_by_stage -- --ignored --nocapture`
#[test]
#[ignore = "reads a 17 GB model file; run by hand, alone"]
fn decode_profile_by_stage_of_a_resident_model() {
    decode_profile(crate::diagnostics::AppleDiagnostics {
        stage_times: true,
        ..crate::diagnostics::AppleDiagnostics::default()
    });
}

/// **The per-kernel decode profile of the 27B MXFP4** (`fp4/qwen38-27b-mxfp4-w4a4.gguf`, W4A4 products, the FP8
/// cache), beside [`decode_profile_by_kernel_of_a_resident_model`]'s stock `Q4_K_M`: the same 512-token prompt, one
/// pass of 512 rows, so the two tables compare one prompt pass kernel by kernel (diagnostic, never a gate figure). Run
/// it alone: the instruments are fixed once a process.
/// `cargo test --release --features apple-gpu decode_profile_by_kernel_of_the_mxfp4 -- --ignored --nocapture`
#[test]
#[ignore = "reads an 18 GB model file; run by hand, alone"]
fn decode_profile_by_kernel_of_the_mxfp4() {
    decode_profile_of(
        "fp4/qwen38-27b-mxfp4-w4a4.gguf",
        crate::diagnostics::AppleDiagnostics {
            profile: Some(None),
            ..crate::diagnostics::AppleDiagnostics::default()
        },
    );
}

fn decode_profile(instruments: crate::diagnostics::AppleDiagnostics) {
    decode_profile_of("bench/qwen38-27b-Q4_K_M.gguf", instruments);
}

/// [`decode_profile`] of the model at `model` under the test models' directory.
fn decode_profile_of(model: &str, instruments: crate::diagnostics::AppleDiagnostics) {
    // the instruments are fixed once a process: in a process another test fixed them for, this one is skipped by
    // name (`scripts/apple-ignored-sweep.sh` runs it alone), never a failure somebody has to know about
    if let Err(fixed) = crate::diagnostics::set(instruments) {
        eprintln!(
            "SKIPPED {}: run alone: the process's diagnostics are fixed ({fixed})",
            std::thread::current().name().unwrap_or("decode_profile")
        );
        return;
    }
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = PathBuf::from(tenta_test_models::path("")).join(model);
    let mut stepping = Stepping::open(&path);
    let prompt: Vec<u32> = (0..512).map(|index| 1 + index as u32).collect();
    let started = std::time::Instant::now();
    let (event, mut token, _) = stepping.step_row(0, &prompt, 1000).expect("the prompt");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    let prompt_wall = started.elapsed().as_secs_f64();
    let prompt_gpu = stepping
        .adapter
        .last_step_occupancy(&stepping.seat(0))
        .expect("a device time") as f64
        / 1e9;
    println!("DECODEPROFILE prompt wall={prompt_wall:.4}s gpu={prompt_gpu:.4}s");
    // `apple-profile` on: the prompt's table prints and clears here, the steps' table after the loop
    crate::device::profile_report("prompt of 512 tokens");
    let (mut wall_sum, mut gpu_sum) = (0.0_f64, 0.0_f64);
    // 32 steps: long runs print the mean of every 128 steps, so a
    // device that slows down under sustained load shows as growth of `gpu` or of `host_gap`.
    let steps = 32_u64;
    let (mut block_wall, mut block_gpu, mut block_count) = (0.0_f64, 0.0_f64, 0_u32);
    for step in 0..steps {
        // A run of more steps than the pool holds starts the sequence again every 384 steps.
        let position = step % 384;
        if step > 0 && position == 0 {
            stepping
                .adapter
                .release_seat(&stepping.seat(0))
                .expect("released");
            let (event, first, _) = stepping
                .step_row(0, &prompt, 100_000 + 2 * step)
                .expect("the prompt again");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            token = first;
        }
        let begun = std::time::Instant::now();
        let (event, next, _) = stepping
            .step_row(512 + position, &[token], 100_001 + 2 * step)
            .expect("a step");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        let wall = begun.elapsed().as_secs_f64();
        let gpu = stepping
            .adapter
            .last_step_occupancy(&stepping.seat(0))
            .expect("a device time") as f64
            / 1e9;
        if step >= 4 {
            wall_sum += wall;
            gpu_sum += gpu;
        }
        if steps <= 64 {
            println!("DECODEPROFILE step {step} wall={wall:.4}s gpu={gpu:.4}s");
        } else {
            block_wall += wall;
            block_gpu += gpu;
            block_count += 1;
            if block_count == 128 {
                let n = f64::from(block_count);
                println!(
                    "DECODEPROFILE steps {}..{step} wall={:.5}s gpu={:.5}s host_gap={:.5}s",
                    step + 1 - u64::from(block_count),
                    block_wall / n,
                    block_gpu / n,
                    (block_wall - block_gpu) / n
                );
                (block_wall, block_gpu, block_count) = (0.0, 0.0, 0);
            }
        }
        token = next;
    }
    let counted = (steps - 4) as f64;
    println!(
        "DECODEPROFILE mean wall={:.4}s gpu={:.4}s host_gap={:.4}s",
        wall_sum / counted,
        gpu_sum / counted,
        (wall_sum - gpu_sum) / counted
    );
    crate::device::profile_report(&format!("{steps} single decode steps"));
    executor::reset();
}

/// **What a round of speculation costs on a resident model** (diagnostic, run by hand): a 512-token
/// prompt (its wall and device time: the cost of catching a second model up on a prompt), then for
/// 1 to 6 rows (the seat window of this harness is what ends longer runs: a fresh seat verifies 8 rows, the engine bound is 32) the median wall of `verify_rows` + `commit_verified` (every row kept)
/// and of one plain multi-row step of the same rows (what a drafter does to catch up on the tokens a
/// round accepted). Prints, asserts nothing.
/// `cargo test --release --features apple-gpu speculation_round_costs -- --ignored --nocapture`
#[test]
#[ignore = "reads a model file; run by hand"]
fn speculation_round_costs_of_a_resident_model() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = PathBuf::from(tenta_test_models::path("")).join("bench/qwen38-27b-Q4_K_M.gguf");
    let mut stepping = Stepping::open_seated(
        &path,
        Seating::Bound {
            seats: 2,
            pool_positions: 4096,
        },
    );
    let prompt: Vec<u32> = (0..512).map(|index| 1 + index as u32).collect();
    let started = std::time::Instant::now();
    let (event, token, _) = stepping.seat_row(0, 0, &prompt, 1000).expect("the prompt");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    let wall = started.elapsed().as_secs_f64();
    let gpu = stepping
        .adapter
        .last_step_occupancy(&stepping.seat(0))
        .expect("a device time") as f64
        / 1e9;
    println!(
        "SPECCOST prompt 512 tokens wall={:.1}ms gpu={:.1}ms",
        wall * 1e3,
        gpu * 1e3
    );
    let mut position = 512_u64;
    let mut intent = 2000_u64;
    for rows in [1_usize, 2, 3, 4, 5, 6] {
        let tokens: Vec<u32> = std::iter::once(token)
            .chain((1..rows).map(|index| 7 + index as u32))
            .collect();
        let mut verify = Vec::new();
        let mut plain = Vec::new();

        for _ in 0..12 {
            let begun = std::time::Instant::now();
            stepping
                .verify(&[(0, position, tokens.clone())])
                .expect("a verify");
            stepping.commit(&[(0, rows as u64)]).expect("a commit");
            verify.push(begun.elapsed().as_secs_f64());
            position += rows as u64;
        }
        for _ in 0..12 {
            intent += 1;
            let begun = std::time::Instant::now();
            let (event, _, _) = stepping
                .seat_row(0, position, &tokens, intent)
                .expect("a step");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            plain.push(begun.elapsed().as_secs_f64());
            position += rows as u64;
        }
        verify.sort_by(f64::total_cmp);
        plain.sort_by(f64::total_cmp);
        println!(
            "SPECCOST rows={rows}: verify+commit median {} ms, plain multi-row step median {:.2} ms",
            verify
                .get(verify.len() / 2)
                .map_or("-".to_owned(), |v| format!("{:.2}", v * 1e3)),
            plain[plain.len() / 2] * 1e3
        );
    }
    executor::reset();
}

/// **Prompt chunk width and the bits: ONE summation order for every row** (ADR-0052's grid, owner
/// rule "there is one path"). The same 640-token prompt prefilled in chunks of 256, 128, 512 and 64,
/// of 16 (the decode tile's width), as 200 + 200 + 200 + 31 + 9 (a ragged tail below the prompt
/// kernel's floor of 32) and as 640 single steps (past the split attention's 160 positions) leaves
/// the same cache and gives the same row bit for bit, shown by the deciding row and eight greedy
/// continuations after each, on the plain cache and on the FP8 cache. The model is `bielik-7b-Q4_K_M.gguf` of the test models' directory.
/// `cargo test --release --features apple-gpu chunk_width -- --ignored`
#[test]
#[ignore = "reads model files; run by hand"]
fn chunk_width_does_not_change_the_bits() {
    run_chunk_width_does_not_change_the_bits(&bielik_7b());
}

/// [`chunk_width_does_not_change_the_bits`] on the 11B Bielik.
#[test]
#[ignore = "reads a 6.7 GB model file; run with --ignored"]
fn bielik_11b_chunk_width_does_not_change_the_bits() {
    run_chunk_width_does_not_change_the_bits(&bielik_11b());
}

fn run_chunk_width_does_not_change_the_bits(path: &Path) {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let prompt: Vec<u32> = (0..640).map(|index| 1 + (index as u32 * 7) % 997).collect();
    {
        for fp8 in [false, true] {
            let mut reference: Option<Vec<Vec<u8>>> = None;
            for widths in [
                &[256_usize, 256, 128][..],
                &[128; 5][..],
                &[512, 128][..],
                &[64; 10][..],
                &[16; 40][..],
                &[200, 200, 200, 31, 9][..],
                &[1; 640][..],
            ] {
                executor::reset();
                let mut stepping = if fp8 {
                    Stepping::open_seated_planned(path, Seating::One, &fp8_cache_plan())
                } else {
                    Stepping::open_seated(path, Seating::One)
                };
                let mut at = 0_usize;
                let mut row = Vec::new();
                let mut token = 0;
                for width in widths {
                    let (event, next, last) = stepping
                        .step_row(at as u64, &prompt[at..at + width], 6000 + at as u64)
                        .expect("a chunk");
                    stepping
                        .adapter
                        .wait_event(event, u64::MAX)
                        .expect("waited");
                    at += width;
                    row = last;
                    token = next;
                }
                assert_eq!(at, prompt.len());
                let mut rows = vec![row];
                for step in 0..8 {
                    let (event, next, last) = stepping
                        .step_row((prompt.len() + step) as u64, &[token], 7000 + step as u64)
                        .expect("a continuation");
                    stepping
                        .adapter
                        .wait_event(event, u64::MAX)
                        .expect("waited");
                    rows.push(last);
                    token = next;
                }
                match &reference {
                    None => reference = Some(rows),
                    Some(first) => assert!(
                        *first == rows,
                        "{} fp8={fp8}: widths {:?} are not the bits of the {:?} grid",
                        path.display(),
                        &widths[..widths.len().min(6)],
                        [256, 256, 128]
                    ),
                }
            }
        }
    }
}

/// **A prompt's short tail is a prompt token's bits** (the decode-versus-prompt rule: a token is a prompt token or a
/// decode token, never both; the coordinator's decision of 2026-12-03). A prompt of 257 tokens sent as one group 31
/// chunk (one pass of the test workspace's 512 rows) against 256 + 1, and 287 against 256 + 31, then eight greedy decode
/// steps: the deciding row, the steps' rows and their tokens are equal bit for bit, on the dense engine (Bielik 7B) and
/// the hybrid engine (Qwen3.5 0.8B), under the default plan (the decode tile a short pass takes sums in the prompt
/// product's order) and under the W8A8 plan (`--prompt-precision w8a8`), where a chunk not marked a decode row takes the
/// int8 product at any row count. In the split arm the first decode step is a one-token chunk marked a decode row
/// (ABI 65), in the other a step word: a marked chunk stays a decode step under W8A8 too.
///
/// **Mutation.** Leave the int8 product's floor of 32 rows for a prompt chunk (`!self.prompt_rows` dropped in
/// `encode_i8_product`): the W8A8 arms fail. Read every chunk as a prompt chunk (`set_prompt_rows(true)` whatever the
/// mark): the marked decode step takes the int8 product and the W8A8 arms fail.
/// `cargo test --release --features apple-gpu short_tail -- --ignored`
#[test]
#[ignore = "reads model files; run by hand"]
fn a_prompts_short_tail_is_a_prompt_tokens_bits() {
    use tenta_device::plugin::repr::precision_role as role;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let w8a8 = [PrecisionRoleRepr::request(
        role::PROMPT_ACTIVATION,
        PrecisionRoleRepr::REQUIRED,
        tenta_core_types::encoding_code::PLAN_INT8,
        [0; 4],
    )];
    // the greedy pick of a row the engine wrote, on the host: both arms read their first decode token the same way
    let pick = |row: &[u8]| -> u32 {
        let values: Vec<f32> = row
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect();
        let mut best = 0;
        for (index, value) in values.iter().enumerate() {
            if *value > values[best] {
                best = index;
            }
        }
        best as u32
    };
    let mut failed = Vec::new();
    for path in [bielik_7b(), qwen35("Qwen3.5-0.8B-Q4_K_M.gguf")] {
        for (plan, named) in [(&[][..], "default"), (&w8a8[..], "w8a8")] {
            for (len, widths) in [(257_usize, [256_usize, 1]), (287, [256, 31])] {
                let prompt: Vec<u32> = (0..len).map(|index| 1 + (index as u32 * 7) % 997).collect();
                let mut answered = Vec::new();
                for (split, pieces) in [(false, &[len][..]), (true, &widths[..])] {
                    executor::reset();
                    let mut stepping = Stepping::open_seated_planned(
                        &path,
                        Seating::Bound {
                            seats: 1,
                            pool_positions: 1024,
                        },
                        plan,
                    );
                    let mut at = 0_usize;
                    let mut rows = Vec::new();
                    for (index, width) in pieces.iter().enumerate() {
                        let deciding = index + 1 == pieces.len();
                        let answered = stepping
                            .prefill_rows_ending(
                                &[(0, deciding, at as u64, prompt[at..at + width].to_vec())],
                                &[Some(len as u64)],
                            )
                            .expect("a prompt chunk");
                        at += width;
                        if deciding {
                            rows = answered;
                        }
                    }
                    let mut tokens = vec![pick(&rows[0])];
                    for step in 0..8 {
                        let token = tokens[step];
                        let last = if split && step == 0 {
                            stepping
                                .prefill_rows_marked(
                                    &[(0, true, len as u64, vec![token])],
                                    &[],
                                    &[true],
                                )
                                .expect("a marked decode step")
                                .remove(0)
                        } else {
                            let (event, _, last) = stepping
                                .seat_row(0, (len + step) as u64, &[token], 7000 + step as u64)
                                .expect("a decode step");
                            stepping
                                .adapter
                                .wait_event(event, u64::MAX)
                                .expect("waited");
                            last
                        };
                        tokens.push(pick(&last));
                        rows.push(last);
                    }
                    answered.push((rows, tokens));
                    drop(stepping);
                }
                let differs = answered[0]
                    .0
                    .iter()
                    .zip(&answered[1].0)
                    .position(|(one, two)| one != two);
                eprintln!(
                    "short tail {} plan={named} len={len} pieces={widths:?} first_differing_row={differs:?} \
                     tokens_equal={}",
                    path.file_name()
                        .map_or_else(String::new, |name| name.to_string_lossy().into_owned()),
                    answered[0].1 == answered[1].1
                );
                if differs.is_some() || answered[0].1 != answered[1].1 {
                    failed.push(format!(
                        "{} plan={named}: {len} tokens in one chunk are not the bits of {widths:?}",
                        path.display()
                    ));
                }
            }
        }
    }
    executor::reset();
    assert!(failed.is_empty(), "{failed:#?}");
}

/// The pieces a prompt of `len` tokens is prefilled in: on the host's 256-position chunk grid, or (`standing`) cut
/// once more at the last multiple of 16 under its end, the tail its own pass.
fn prompt_pieces(len: usize, standing: bool, pass: usize) -> Vec<(usize, usize)> {
    let cut = if standing { (len - 1) / 16 * 16 } else { len };
    let mut pieces = Vec::new();
    let mut at = 0;
    while at < cut {
        let end = (at + pass).min(cut);
        pieces.push((at, end));
        at = end;
    }
    if cut < len {
        pieces.push((cut, len));
    }
    pieces
}

/// Prefills every `(slot, prompt, standing)` of `runs`, the runs' last pieces together in one `prefill_rows` call,
/// then takes `continuations` greedy steps a run: each run's deciding row and continuation rows.
fn rows_of_cut_prompts(
    stepping: &mut Stepping,
    runs: &[(u32, &[u32], bool)],
    continuations: usize,
    pass: usize,
) -> Vec<Vec<Vec<u8>>> {
    let runs: Vec<CutRun<'_>> = runs
        .iter()
        .map(|(slot, prompt, standing)| {
            (*slot, *prompt, prompt_pieces(prompt.len(), *standing, pass))
        })
        .collect();
    rows_of_pieces(stepping, &runs, continuations, &mut 30_000)
}

/// A seat, its prompt and the pieces the prompt is prefilled in.
type CutRun<'a> = (u32, &'a [u32], Vec<(usize, usize)>);

/// [`rows_of_cut_prompts`] over each run's own pieces, the executable's intents taken from `intent` (they rise, so
/// one engine can carry many comparisons).
fn rows_of_pieces(
    stepping: &mut Stepping,
    runs: &[CutRun<'_>],
    continuations: usize,
    intent: &mut u64,
) -> Vec<Vec<Vec<u8>>> {
    let pieces: Vec<&Vec<(usize, usize)>> = runs.iter().map(|(_, _, pieces)| pieces).collect();
    let mut rows: Vec<Vec<Vec<u8>>> = vec![Vec::new(); runs.len()];
    // the runs' last pieces meet in one call; a call must decide a row (ADR-0058), so a piece with no deciding
    // chunk beside it goes through the lone step word, as the serving driver's lone prefill does
    let calls = pieces.iter().map(|pieces| pieces.len()).max().unwrap_or(0);
    for call in 0..calls {
        let mut chunks = Vec::new();
        let mut deciding = Vec::new();
        for (run, (slot, prompt, _)) in runs.iter().enumerate() {
            let Some(piece) = (call + pieces[run].len()).checked_sub(calls) else {
                continue;
            };
            let (first, end) = pieces[run][piece];
            let decides = piece + 1 == pieces[run].len();
            if decides {
                deciding.push(run);
            }
            chunks.push((*slot, decides, first as u64, prompt[first..end].to_vec()));
        }
        if deciding.is_empty() {
            for (slot, _, first, tokens) in &chunks {
                *intent += 1;
                let (event, _, _) = stepping
                    .seat_row(*slot, *first, tokens, *intent)
                    .unwrap_or_else(|refused| {
                        let reason = crate::reason::of_the_open_device();
                        panic!(
                            "a prompt piece of seat {slot} at {first}: {refused:?} {}",
                            String::from_utf8_lossy(&reason.detail[..reason.detail_len as usize])
                        )
                    });
                stepping
                    .adapter
                    .wait_event(event, u64::MAX)
                    .expect("waited");
            }
            continue;
        }
        let answered = stepping.prefill_rows(&chunks).expect("a prefill call");
        for (run, row) in deciding.into_iter().zip(answered) {
            rows[run].push(row);
        }
    }
    for (run, (slot, prompt, _)) in runs.iter().enumerate() {
        let row = &rows[run][0];
        let mut token = 0_u32;
        let mut best = f32::NEG_INFINITY;
        for (index, value) in row.as_chunks::<4>().0.iter().enumerate() {
            let value = f32::from_le_bytes(*value);
            assert!(
                value.is_finite(),
                "run {run}: a deciding row holds a value that is no number"
            );
            if value > best {
                best = value;
                token = index as u32;
            }
        }
        for step in 0..continuations {
            *intent += 1;
            let (event, next, row) = stepping
                .seat_row(*slot, (prompt.len() + step) as u64, &[token], *intent)
                .expect("a continuation");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            rows[run].push(row);
            token = next;
        }
    }
    rows
}

/// **A hybrid prompt cut once more at its last multiple of 16 answers the uncut prompt's bits** (the precondition
/// of the standing-cut promise, the coordinator's order of 2026-11-20): the same prompt prefilled on the 256-row
/// pass grid and with one cut more at the last 16-point under its end, the tail (1 to 15 positions and the deciding
/// row) its own pass, gives the same deciding row and the same continuation rows, bit for bit. The lengths put the
/// extra cut where the pieces are narrow: 600 (a piece of 80 and a tail of 8), 543 (a piece of 16, under the prompt
/// product's floor of 32, and a tail of 15), 609 (a piece of 96, a tail of one) and 289 (a piece of 32, the floor
/// itself, and a tail of one). Alone, and
/// beside another seat: two seats' prompts interleaved, their last pieces in one `prefill_rows` call (which this
/// backend runs one chunk after another, each its own pass: it packs no prompts), one cut at its 16-point beside
/// another prompt on the grid and the reverse, each seat's rows its rows alone. The recurrence is cut-invariant by construction (the half state is
/// rounded between the tokens of a call); what this holds is the products and the attention of a narrow pass
/// against the wide pass's. `pass` is the chunk grid (256, or 512 for a 512-row prompt pass: the same lengths then
/// cut inside the first pass, 289, and past it, pieces of 16 to 96 after 512).
fn run_a_hybrid_prompt_cut_at_its_last_16_point(name: &str, fp8: bool, pass: usize) {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = if name.starts_with("qwen38") {
        qwen35(&format!("fp4/{name}"))
    } else {
        qwen35(name)
    };
    let open = || {
        executor::reset();
        let seating = Seating::Bound {
            seats: 2,
            pool_positions: 2048,
        };
        if fp8 {
            Stepping::open_seated_planned(&path, seating, &fp8_cache_plan())
        } else {
            Stepping::open_seated(&path, seating)
        }
    };
    let prompt_of = |len: usize, salt: u32| -> Vec<u32> {
        (0..len)
            .map(|index| 1 + (index as u32 * 13 + salt) % 5000)
            .collect()
    };
    let differing = |left: &[Vec<u8>], right: &[Vec<u8>]| -> Vec<usize> {
        (0..left.len().max(right.len()))
            .filter(|&index| left.get(index) != right.get(index))
            .collect()
    };
    let other = prompt_of(420, 977);
    let other_alone = {
        let mut stepping = open();
        rows_of_cut_prompts(&mut stepping, &[(1, &other, false)], 6, pass).remove(0)
    };
    let other_standing = {
        let mut stepping = open();
        rows_of_cut_prompts(&mut stepping, &[(1, &other, true)], 6, pass).remove(0)
    };
    let moved = differing(&other_alone, &other_standing);
    assert!(
        moved.is_empty(),
        "{name} fp8={fp8} pass={pass}: 420 tokens cut at 416 differ from the grid's at rows {moved:?}"
    );
    for len in [600_usize, 543, 609, 289] {
        let prompt = prompt_of(len, 0);
        assert_ne!(
            prompt_pieces(len, true, pass),
            prompt_pieces(len, false, pass),
            "the length makes no extra cut"
        );
        let grid = {
            let mut stepping = open();
            rows_of_cut_prompts(&mut stepping, &[(0, &prompt, false)], 6, pass).remove(0)
        };
        let standing = {
            let mut stepping = open();
            rows_of_cut_prompts(&mut stepping, &[(0, &prompt, true)], 6, pass).remove(0)
        };
        let moved = differing(&grid, &standing);
        println!(
            "standing cut {name} fp8={fp8} pass={pass} len={len} pieces={:?} differing_rows={moved:?}",
            prompt_pieces(len, true, pass)
        );
        assert!(
            moved.is_empty(),
            "{name} fp8={fp8} pass={pass}: {len} tokens cut at {} differ from the grid's at rows {moved:?} (row 0 the \
             deciding row)",
            (len - 1) / 16 * 16
        );
        for (first, second) in [(true, false), (false, true)] {
            let mut stepping = open();
            let both = rows_of_cut_prompts(
                &mut stepping,
                &[(0, &prompt, first), (1, &other, second)],
                6,
                pass,
            );
            let moved = (
                differing(&both[0], &grid),
                differing(&both[1], &other_alone),
            );
            assert!(
                moved.0.is_empty() && moved.1.is_empty(),
                "{name} fp8={fp8} pass={pass} len={len}: beside another prompt (cuts {first}/{second}) the rows differ \
                 from each seat's alone at {moved:?}"
            );
        }
    }
    executor::reset();
}

/// **A hybrid prompt cut in passes of 256, of 512 or unevenly gives the same rows and leaves the same recurrent
/// state** (the coordinator's order of 2026-11-24, what a 512-row prompt pass for a hybrid identity needs). Prompts
/// of 511, 512, 513, 1,000, 1,023, 1,024 and 1,025 tokens are prefilled in passes of 256, of 512, and as 512 then
/// 256s (300 + 512 + 188 at 1,000): the deciding row and six greedy continuation rows are the same bytes, and the
/// continuations read the recurrent state and the attention cache the passes left, so a state that differs at the
/// prompt's end shows in them. Alone, and as two seats together, one cut in 512s beside another prompt cut in
/// 256s and the reverse, the last pieces in one `prefill_rows` call: each seat's rows its rows alone.
fn run_a_hybrid_prompt_cut_in_passes_of_256_or_512(path: &Path, fp8: bool) {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let open = || {
        executor::reset();
        // a seat holds 1,024 positions unless named: 1,025 tokens and six continuations need more
        let seating = Seating::Windowed {
            seats: 2,
            pool_positions: 8_192,
            window: 4_096,
        };
        if fp8 {
            Stepping::open_seated_planned(path, seating, &fp8_cache_plan())
        } else {
            Stepping::open_seated(path, seating)
        }
    };
    let prompt_of = |len: usize, salt: u32| -> Vec<u32> {
        (0..len)
            .map(|index| 1 + (index as u32 * 13 + salt) % 5000)
            .collect()
    };
    // a prompt's pieces in passes of `pass`, after a first piece of `first` (0: none)
    let passes = |len: usize, first: usize, pass: usize| -> Vec<(usize, usize)> {
        let mut pieces = Vec::new();
        let mut at = 0;
        if first > 0 {
            pieces.push((0, first.min(len)));
            at = first.min(len);
        }
        while at < len {
            let end = (at + pass).min(len);
            pieces.push((at, end));
            at = end;
        }
        pieces
    };
    let name = path.display();
    let other = prompt_of(700, 977);
    let other_alone = {
        let mut stepping = open();
        rows_of_pieces(
            &mut stepping,
            &[(1, &other, passes(700, 0, 256))],
            6,
            &mut 30_000,
        )
        .remove(0)
    };
    for len in [511_usize, 512, 513, 1_000, 1_023, 1_024, 1_025] {
        let prompt = prompt_of(len, 0);
        let mut cuts = vec![
            passes(len, 0, 256),
            passes(len, 0, 512),
            passes(len, 512, 256),
        ];
        if len == 1_000 {
            cuts.push(vec![(0, 300), (300, 812), (812, 1_000)]);
        }
        let mut reference: Option<Vec<Vec<u8>>> = None;
        for cut in &cuts {
            let mut stepping = open();
            let rows = rows_of_pieces(&mut stepping, &[(0, &prompt, cut.clone())], 6, &mut 30_000)
                .remove(0);
            match &reference {
                None => reference = Some(rows),
                Some(first) => {
                    let differing: Vec<usize> = (0..first.len().max(rows.len()))
                        .filter(|&index| first.get(index) != rows.get(index))
                        .collect();
                    assert!(
                        differing.is_empty(),
                        "{name} fp8={fp8}: {len} tokens cut as {cut:?} differ from the 256 passes at rows \
                         {differing:?} (row 0 the deciding row)"
                    );
                }
            }
        }
        let alone = reference.expect("a reference cut");
        for (mine, theirs) in [(512, 256), (256, 512)] {
            let mut stepping = open();
            let both = rows_of_pieces(
                &mut stepping,
                &[
                    (0, &prompt, passes(len, 0, mine)),
                    (1, &other, passes(700, 0, theirs)),
                ],
                6,
                &mut 30_000,
            );
            assert!(
                both[0] == alone && both[1] == other_alone,
                "{name} fp8={fp8} len={len}: two seats (passes {mine}/{theirs}) differ from each seat alone"
            );
        }
        eprintln!(
            "{name} fp8={fp8} len={len}: {} cuts and two seats equal",
            cuts.len()
        );
    }
    executor::reset();
}

#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_a_prompt_cut_in_passes_of_256_or_512_gives_the_same_rows() {
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    run_a_hybrid_prompt_cut_in_passes_of_256_or_512(&path, false);
    run_a_hybrid_prompt_cut_in_passes_of_256_or_512(&path, true);
}

#[test]
#[ignore = "reads the 2.7 GB Qwen3.5 4B file; run with --ignored"]
fn qwen35_4b_a_prompt_cut_in_passes_of_256_or_512_gives_the_same_rows() {
    let path = qwen35("Qwen3.5-4B-Q4_K_M.gguf");
    run_a_hybrid_prompt_cut_in_passes_of_256_or_512(&path, false);
    run_a_hybrid_prompt_cut_in_passes_of_256_or_512(&path, true);
}

#[test]
#[ignore = "reads the 18 GB frozen Qwen3.8 27B Q4_K_M file; run with --ignored"]
fn qwen38_27b_q4_k_m_a_prompt_cut_in_passes_of_256_or_512_gives_the_same_rows() {
    let path = qwen35("fp4/qwen38-27b-Q4_K_M.gguf");
    run_a_hybrid_prompt_cut_in_passes_of_256_or_512(&path, false);
    run_a_hybrid_prompt_cut_in_passes_of_256_or_512(&path, true);
}

#[test]
#[ignore = "reads the 17 GB stock Qwen3.8 27B Q4_K_M file; run with --ignored"]
fn qwen38_27b_stock_a_prompt_cut_in_passes_of_256_or_512_gives_the_same_rows() {
    let path = qwen35(QWEN38_27B_STOCK);
    run_a_hybrid_prompt_cut_in_passes_of_256_or_512(&path, false);
    run_a_hybrid_prompt_cut_in_passes_of_256_or_512(&path, true);
}

#[test]
#[ignore = "reads the frozen 27B MXFP4 file; run with --ignored"]
fn qwen38_27b_mxfp4_a_prompt_cut_in_passes_of_256_or_512_gives_the_same_rows() {
    let path = qwen35("fp4/qwen38-27b-mxfp4-w4a4.gguf");
    run_a_hybrid_prompt_cut_in_passes_of_256_or_512(&path, false);
    run_a_hybrid_prompt_cut_in_passes_of_256_or_512(&path, true);
}

#[test]
#[ignore = "reads the frozen 27B MXFP4 file; run with --ignored"]
fn qwen38_27b_mxfp4_the_standing_cuts_hold_at_a_512_pass() {
    the_standing_cuts_at_a_512_pass(
        "qwen38-27b-mxfp4-w4a4.gguf",
        &[64, 240, 304, 496],
        &[1, 15, 16, 31, 32, 33, 47],
    );
}

/// The stock Qwen3.8 27B `Q4_K_M` (`lmstudio-community`, 866 tensors), the file the backend runs, under the test models' directory.
const QWEN38_27B_STOCK: &str = "bench/qwen38-27b-Q4_K_M.gguf";

/// The Qwen 3.6 27B NVFP4 (profile `amd-qwen36-nvfp4`), under the test models' directory.
const QWEN36_27B_NVFP4: &str = "fp4/qwen36-27b-NVFP4.gguf";

#[test]
#[ignore = "reads the 18 GB frozen NVFP4 file; run with --ignored"]
fn qwen36_27b_nvfp4_a_prompt_cut_in_passes_of_256_or_512_gives_the_same_rows() {
    let path = qwen35(QWEN36_27B_NVFP4);
    run_a_hybrid_prompt_cut_in_passes_of_256_or_512(&path, false);
    run_a_hybrid_prompt_cut_in_passes_of_256_or_512(&path, true);
}

/// The NVFP4's standing-cut tests at the 256 grid, the ones its row rests on.
#[test]
#[ignore = "reads the 18 GB frozen NVFP4 file; run with --ignored"]
fn qwen36_27b_nvfp4_the_standing_cuts_hold_at_a_256_pass() {
    run_a_hybrid_prompt_cut_at_its_last_16_point(QWEN36_27B_NVFP4, false, 256);
    run_a_hybrid_prompt_cut_at_its_last_16_point(QWEN36_27B_NVFP4, true, 256);
    walk_the_standing_cuts(
        QWEN36_27B_NVFP4,
        &[64, 240],
        &[1, 15, 16, 31, 32, 33, 47],
        (256, &[256]),
    );
    walk_the_continuations_off_the_grid(QWEN36_27B_NVFP4);
}

#[test]
#[ignore = "reads the 18 GB frozen NVFP4 file; run with --ignored"]
fn qwen36_27b_nvfp4_the_standing_cuts_hold_at_a_512_pass() {
    the_standing_cuts_at_a_512_pass(
        QWEN36_27B_NVFP4,
        &[64, 240, 304, 496],
        &[1, 15, 16, 31, 32, 33, 47],
    );
}

/// **The standing-cut tests at the 512 grid** (the coordinator's order of 2026-11-24): what a hybrid file's standing
/// cut needs for a 512-row prompt pass, the 16-point test's lengths cut at 512 (inside the first pass and past it)
/// and the host's cuts walked on both sides of the 512 boundary, plain and FP8, alone and beside a seat, and the
/// continuations off the grid up to 448 rows. A file's row in `hybrid::STANDING_CUT_TESTED` names the widest pass
/// its tests ran.
fn the_standing_cuts_at_a_512_pass(name: &str, pieces: &[usize], tails: &[usize]) {
    run_a_hybrid_prompt_cut_at_its_last_16_point(name, false, 512);
    run_a_hybrid_prompt_cut_at_its_last_16_point(name, true, 512);
    walk_the_standing_cuts(name, pieces, tails, (512, &[0, 512]));
    walk_the_standing_cuts(name, &[64], &[64, 96, 160, 192, 320, 448], (512, &[512]));
}

#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_the_standing_cuts_hold_at_a_512_pass() {
    let tails: Vec<usize> = (1..=48).collect();
    the_standing_cuts_at_a_512_pass(
        "Qwen3.5-0.8B-Q4_K_M.gguf",
        &[64, 80, 128, 240, 256, 304, 432, 496],
        &tails,
    );
}

#[test]
#[ignore = "reads the 2.7 GB Qwen3.5 4B file; run with --ignored"]
fn qwen35_4b_the_standing_cuts_hold_at_a_512_pass() {
    the_standing_cuts_at_a_512_pass(
        "Qwen3.5-4B-Q4_K_M.gguf",
        &[64, 80, 128, 240, 256, 304, 432, 496],
        &[1, 8, 15, 16, 17, 31, 32, 33, 47],
    );
}

#[test]
#[ignore = "reads the 18 GB frozen Qwen3.8 27B Q4_K_M file; run with --ignored"]
fn qwen38_27b_q4_k_m_the_standing_cuts_hold_at_a_512_pass() {
    the_standing_cuts_at_a_512_pass(
        "qwen38-27b-Q4_K_M.gguf",
        &[64, 240, 304, 496],
        &[1, 15, 16, 31, 32, 33, 47],
    );
}

/// The stock 27B's standing-cut tests at the 256 grid, the ones the other files' rows rest on.
#[test]
#[ignore = "reads the 17 GB stock Qwen3.8 27B Q4_K_M file; run with --ignored"]
fn qwen38_27b_stock_the_standing_cuts_hold_at_a_256_pass() {
    run_a_hybrid_prompt_cut_at_its_last_16_point(QWEN38_27B_STOCK, false, 256);
    run_a_hybrid_prompt_cut_at_its_last_16_point(QWEN38_27B_STOCK, true, 256);
    walk_the_standing_cuts(
        QWEN38_27B_STOCK,
        &[64, 240],
        &[1, 15, 16, 31, 32, 33, 47],
        (256, &[256]),
    );
    walk_the_continuations_off_the_grid(QWEN38_27B_STOCK);
}

#[test]
#[ignore = "reads the 17 GB stock Qwen3.8 27B Q4_K_M file; run with --ignored"]
fn qwen38_27b_stock_the_standing_cuts_hold_at_a_512_pass() {
    the_standing_cuts_at_a_512_pass(
        QWEN38_27B_STOCK,
        &[64, 240, 304, 496],
        &[1, 15, 16, 31, 32, 33, 47],
    );
}

#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_a_prompt_cut_at_its_last_16_point_answers_the_uncut_prompts_rows() {
    run_a_hybrid_prompt_cut_at_its_last_16_point("Qwen3.5-0.8B-Q4_K_M.gguf", false, 256);
    run_a_hybrid_prompt_cut_at_its_last_16_point("Qwen3.5-0.8B-Q4_K_M.gguf", true, 256);
}

/// **The cuts the host can make, walked** (the coordinator's order of 2026-11-20, what the standing-cut flag's
/// sentence rests on for this backend): the host cuts a prompt once, at a multiple of 16 at least 64 positions past
/// the last chunk point and short of the prompt's end, so a piece of 64 to 240 rows is followed by a tail of the
/// generation prompt and up to 15 rows, on both sides of the prompt product's floor of 32. For every `(piece, tail)`
/// the prompt is 256 + piece + tail tokens, prefilled as `[0, 256) [256, end)` and as `[0, 256) [256, 256 + piece)
/// [256 + piece, end)`; the deciding row and three continuation rows are compared byte for byte. One engine carries
/// every comparison of a cache mode (the seat is released between runs), and one case runs beside a second seat
/// with the tail over the floor. A piece and a tail that together pass 256 rows are not a cut the host makes (the
/// chunk grid cuts first) and are skipped.
/// `pass` is the chunk grid and `bases` where the cut prompt's last chunk starts: `[256]` the 256 grid's walk (a
/// prompt of 256 + piece + tail), `[0, 512]` the 512 grid's on both sides of its boundary (inside the first pass and
/// past it).
fn walk_the_standing_cuts(
    name: &str,
    pieces: &[usize],
    tails: &[usize],
    (pass, bases): (usize, &[usize]),
) {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = if name.starts_with("qwen38") {
        qwen35(&format!("fp4/{name}"))
    } else {
        qwen35(name)
    };
    for fp8 in [false, true] {
        executor::reset();
        // a seat holds 1,024 positions unless named: the 512 grid's walk reaches 512 + 496 + 47
        let seating = Seating::Windowed {
            seats: 2,
            pool_positions: 4_096,
            window: 2_048,
        };
        let mut stepping = if fp8 {
            Stepping::open_seated_planned(&path, seating, &fp8_cache_plan())
        } else {
            Stepping::open_seated(&path, seating)
        };
        let mut intent = 50_000_u64;
        let mut walked = 0_usize;
        let mut moved = Vec::new();
        let run = |stepping: &mut Stepping, intent: &mut u64, runs: &[CutRun<'_>]| {
            let rows = rows_of_pieces(stepping, runs, 3, intent);
            for (slot, _, _) in runs {
                stepping
                    .adapter
                    .release_seat(&stepping.seat(*slot))
                    .expect("the seat released");
            }
            rows
        };
        for &base in bases {
            for &piece in pieces {
                for &tail in tails {
                    if piece + tail > pass {
                        continue;
                    }
                    let len = base + piece + tail;
                    let prompt: Vec<u32> = (0..len)
                        .map(|index| {
                            1 + (index as u32 * 13 + (base * 7 + piece * 31 + tail) as u32) % 5000
                        })
                        .collect();
                    let head: Vec<(usize, usize)> = (0..base / pass)
                        .map(|index| (index * pass, (index + 1) * pass))
                        .collect();
                    let grid: Vec<(usize, usize)> =
                        head.iter().copied().chain([(base, len)]).collect();
                    let standing: Vec<(usize, usize)> = head
                        .iter()
                        .copied()
                        .chain([(base, base + piece), (base + piece, len)])
                        .collect();
                    let reference =
                        run(&mut stepping, &mut intent, &[(0, &prompt, grid)]).remove(0);
                    let cut = run(&mut stepping, &mut intent, &[(0, &prompt, standing)]).remove(0);
                    walked += 1;
                    if reference != cut {
                        moved.push((base, piece, tail));
                    }
                }
            }
        }
        // beside a second seat, the tail over the floor: seat 0 cut at its 16-point, seat 1 on the grid
        let prompt: Vec<u32> = (0..pass + 80 + 40)
            .map(|index| 1 + (index as u32 * 7) % 5000)
            .collect();
        let other: Vec<u32> = (0..pass + 44)
            .map(|index| 1 + (index as u32 * 11 + 3) % 5000)
            .collect();
        let alone = run(
            &mut stepping,
            &mut intent,
            &[(0, &prompt, vec![(0, pass), (pass, pass + 120)])],
        )
        .remove(0);
        let other_alone = run(
            &mut stepping,
            &mut intent,
            &[(1, &other, vec![(0, pass), (pass, pass + 44)])],
        )
        .remove(0);
        let both = run(
            &mut stepping,
            &mut intent,
            &[
                (
                    0,
                    &prompt,
                    vec![(0, pass), (pass, pass + 80), (pass + 80, pass + 120)],
                ),
                (1, &other, vec![(0, pass), (pass, pass + 44)]),
            ],
        );
        println!(
            "standing cuts walked {name} fp8={fp8} pass={pass}: cases={walked} moved={moved:?} beside_a_seat={}",
            both[0] == alone && both[1] == other_alone
        );
        assert!(walked > 0, "nothing was walked");
        assert!(
            moved.is_empty(),
            "{name} fp8={fp8} pass={pass}: the (base, piece, tail) cuts {moved:?} move a row"
        );
        assert!(
            both[0] == alone && both[1] == other_alone,
            "{name} fp8={fp8}: beside another seat the cut prompt's rows are not its rows alone"
        );
    }
    executor::reset();
}

#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_every_cut_the_host_can_make_answers_the_uncut_prompts_rows() {
    let tails: Vec<usize> = (1..=48).collect();
    walk_the_standing_cuts(
        "Qwen3.5-0.8B-Q4_K_M.gguf",
        &[64, 80, 128, 240],
        &tails,
        (256, &[256]),
    );
}

#[test]
#[ignore = "reads the 18 GB frozen Q4_K_M file; run with --ignored"]
fn qwen38_27b_q4_k_m_the_cuts_the_host_can_make_answer_the_uncut_prompts_rows() {
    walk_the_standing_cuts(
        "qwen38-27b-Q4_K_M.gguf",
        &[64, 240],
        &[1, 15, 16, 31, 32, 33, 47],
        (256, &[256]),
    );
}

#[test]
#[ignore = "reads the frozen 27B MXFP4 file; run with --ignored"]
fn qwen38_27b_mxfp4_the_cuts_the_host_can_make_answer_the_uncut_prompts_rows() {
    walk_the_standing_cuts(
        "qwen38-27b-mxfp4-w4a4.gguf",
        &[64, 240],
        &[1, 15, 16, 31, 32, 33, 47],
        (256, &[256]),
    );
}

/// **A turn that attaches at a standing cut and continues off the chunk grid answers the uncut
/// prompt's rows** (the review of the flag): the next turn's first chunk runs from the 16-point the
/// last turn's snapshot stands at to the next grid point, up to 240 rows wide; the walk with a
/// piece of 64 and continuations of 64 to 192 rows, plain and FP8, for every file the flag names.
fn walk_the_continuations_off_the_grid(name: &str) {
    walk_the_standing_cuts(name, &[64], &[64, 96, 160, 192], (256, &[256]));
}

#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_a_turn_continued_off_the_grid_answers_the_uncut_prompts_rows() {
    walk_the_continuations_off_the_grid("Qwen3.5-0.8B-Q4_K_M.gguf");
}

#[test]
#[ignore = "reads the 2.7 GB Qwen3.5 4B file; run with --ignored"]
fn qwen35_4b_a_turn_continued_off_the_grid_answers_the_uncut_prompts_rows() {
    walk_the_continuations_off_the_grid("Qwen3.5-4B-Q4_K_M.gguf");
}

#[test]
#[ignore = "reads the 18 GB frozen Q4_K_M file; run with --ignored"]
fn qwen38_27b_q4_k_m_a_turn_continued_off_the_grid_answers_the_uncut_prompts_rows() {
    walk_the_continuations_off_the_grid("qwen38-27b-Q4_K_M.gguf");
}

#[test]
#[ignore = "reads the frozen 27B MXFP4 file; run with --ignored"]
fn qwen38_27b_mxfp4_a_turn_continued_off_the_grid_answers_the_uncut_prompts_rows() {
    walk_the_continuations_off_the_grid("qwen38-27b-mxfp4-w4a4.gguf");
}

/// **The snapshot store states the standing-cut promise exactly where the cut tests ran** (ABI 63
/// `FLAG_STANDING_CUT_EXACT`): Qwen3.5 0.8B, whose row names 512, states the flag beside the grid of 16 with
/// prompt passes of 512 rows and of 256 (a pass wider than a file's row is held by the host test of
/// `hybrid::promises_standing_cuts`); the
/// same file under the W8A8 prompt mode states none, and the 4B with its top layers streamed states
/// none (its file is tested, a streamed run is not).
///
/// **Mutation.** Set the flag for every hybrid load, or forget the prompt mode: this fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B and the 2.7 GB 4B files; run with --ignored"]
fn the_snapshot_store_states_a_standing_cut_only_where_its_tests_ran() {
    use tenta_device::plugin::repr::SnapshotStoreRepr;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let store = |stepping: &mut Stepping| {
        stepping
            .adapter
            .get_snapshot_store(&stepping.seat(0))
            .expect("the store")
    };
    // the host's chunk grid is the workspace's prompt pass: the file's row names 512, so both promise
    executor::reset();
    let mut wide = Stepping::open_seated(&path, Seating::One);
    let stated = store(&mut wide);
    assert_eq!(stated.grid_positions, 16);
    assert_eq!(
        stated.flags,
        SnapshotStoreRepr::FLAG_STANDING_CUT_EXACT,
        "a pass of 512 rows, the file's row"
    );
    drop(wide);
    executor::reset();
    let narrow = NarrowPass::to(256);
    let mut plain = Stepping::open_seated(&path, Seating::One);
    let stated = store(&mut plain);
    assert_eq!(stated.grid_positions, 16);
    assert_eq!(stated.flags, SnapshotStoreRepr::FLAG_STANDING_CUT_EXACT);
    stated.admit().expect("an answer the host admits");
    drop(plain);
    executor::reset();
    let plan = [PrecisionRoleRepr::request(
        tenta_device::plugin::repr::precision_role::PROMPT_ACTIVATION,
        PrecisionRoleRepr::REQUIRED,
        tenta_core_types::encoding_code::PLAN_INT8,
        [0; 4],
    )];
    let mut w8a8 = Stepping::open_seated_planned(&path, Seating::One, &plan);
    assert_eq!(
        store(&mut w8a8).flags,
        0,
        "the W8A8 prompt mode promises nothing"
    );
    drop(w8a8);
    executor::reset();
    let mut streamed = Stepping::open_placed(
        &qwen35("Qwen3.5-4B-Q4_K_M.gguf"),
        Placing::Host {
            ceiling: Some(1 << 30),
            free: None,
        },
        Seating::Bound {
            seats: 2,
            pool_positions: 1536,
        },
    );
    assert!(executor::backend().weights_on_disk_of_the_one_model() > 0);
    assert_eq!(
        store(&mut streamed).flags,
        0,
        "a streamed run promises nothing"
    );
    drop(streamed);
    drop(narrow);
    executor::reset();
}

/// **Under the W8A8 prompt mode the same cut answers the uncut prompt's rows too** (`--prompt-precision w8a8`, opt-in;
/// the coordinator's decision of 2026-12-03): a prompt chunk's pass takes the int8 product at any row count, so the
/// standing cut's tail of 8 is int8 as the grid's last pass of 88 rows is. Until then a pass under 32 rows was exact
/// and this test held the rows apart (`evidence/TF-P02-104/apple-hybrid-standing-cut-20261120.md`); its mutation is
/// `a_prompts_short_tail_is_a_prompt_tokens_bits`'s first.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_under_w8a8_a_prompt_cut_at_its_last_16_point_answers_the_uncut_prompts_rows() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let plan = [PrecisionRoleRepr::request(
        tenta_device::plugin::repr::precision_role::PROMPT_ACTIVATION,
        PrecisionRoleRepr::REQUIRED,
        tenta_core_types::encoding_code::PLAN_INT8,
        [0; 4],
    )];
    let prompt: Vec<u32> = (0..600)
        .map(|index| 1 + (index as u32 * 13) % 5000)
        .collect();
    let mut rows = Vec::new();
    for standing in [false, true] {
        executor::reset();
        let mut stepping = Stepping::open_seated_planned(
            &path,
            Seating::Bound {
                seats: 2,
                pool_positions: 2048,
            },
            &plan,
        );
        rows.push(rows_of_cut_prompts(&mut stepping, &[(0, &prompt, standing)], 6, 256).remove(0));
    }
    executor::reset();
    assert!(
        rows[0] == rows[1],
        "under the W8A8 prompt mode a tail of 8 is the int8 product as the grid's last pass of 88 rows is"
    );
}

#[test]
#[ignore = "reads the 2.7 GB Qwen3.5 4B file; run with --ignored"]
fn qwen35_4b_a_prompt_cut_at_its_last_16_point_answers_the_uncut_prompts_rows() {
    run_a_hybrid_prompt_cut_at_its_last_16_point("Qwen3.5-4B-Q4_K_M.gguf", false, 256);
    run_a_hybrid_prompt_cut_at_its_last_16_point("Qwen3.5-4B-Q4_K_M.gguf", true, 256);
}

#[test]
#[ignore = "reads the 2.7 GB Qwen3.5 4B file; run with --ignored"]
fn qwen35_4b_the_cuts_the_host_can_make_answer_the_uncut_prompts_rows() {
    walk_the_standing_cuts(
        "Qwen3.5-4B-Q4_K_M.gguf",
        &[64, 80, 128, 240],
        &[1, 8, 15, 16, 17, 31, 32, 33, 47],
        (256, &[256]),
    );
}

#[test]
#[ignore = "reads the 18 GB frozen Q4_K_M file; run with --ignored"]
fn qwen38_27b_q4_k_m_a_prompt_cut_at_its_last_16_point_answers_the_uncut_prompts_rows() {
    run_a_hybrid_prompt_cut_at_its_last_16_point("qwen38-27b-Q4_K_M.gguf", false, 256);
    run_a_hybrid_prompt_cut_at_its_last_16_point("qwen38-27b-Q4_K_M.gguf", true, 256);
}

#[test]
#[ignore = "reads the frozen 27B MXFP4 file; run with --ignored"]
fn qwen38_27b_mxfp4_a_prompt_cut_at_its_last_16_point_answers_the_uncut_prompts_rows() {
    run_a_hybrid_prompt_cut_at_its_last_16_point("qwen38-27b-mxfp4-w4a4.gguf", false, 256);
    run_a_hybrid_prompt_cut_at_its_last_16_point("qwen38-27b-mxfp4-w4a4.gguf", true, 256);
}

/// **NemoChonk Nano on its own engine** (TF-P02-142), under the plan a server writes. This is the Metal run
/// `model_load::RUN_PROFILES` names for profile `nemochonk-nano`.
#[test]
#[ignore = "opens the Metal device and loads the 50 GB NemoChonk Nano UD-Q3_K_XL file through the plugin's words"]
fn nemochonk_nano_answers_the_oracles_tokens_through_group_31() {
    nemochonk_group31::oracle_tokens();
}

#[test]
#[ignore = "opens the Metal device and loads the 50 GB NemoChonk Nano UD-Q3_K_XL file through the plugin's words"]
fn nemochonk_nano_rows_are_the_same_alone_in_a_batch_and_after_a_reset() {
    nemochonk_group31::rows_alone_in_a_batch_and_after_a_reset();
}

#[test]
#[ignore = "opens the Metal device and loads the 53 GB NemoChonk Nano MXFP4 file through the plugin's words"]
fn nemochonk_nano_mxfp4_answers_its_oracle() {
    nemochonk_group31::against_its_oracle(&nemochonk_group31::MXFP4);
}

#[test]
#[ignore = "opens the Metal device and loads the 53 GB NemoChonk Nano UD-Q4_K_XL pair through the plugin's words"]
fn nemochonk_nano_q4_k_xl_answers_its_oracle() {
    nemochonk_group31::against_its_oracle(&nemochonk_group31::Q4_K_XL);
}

#[test]
#[ignore = "opens the Metal device and loads the 27 GB NemoChonk Nano UD-IQ2_XXS file through the plugin's words"]
fn nemochonk_nano_iq2_xxs_answers_its_oracle() {
    nemochonk_group31::against_its_oracle(&nemochonk_group31::IQ2_XXS);
}

#[test]
#[ignore = "opens the Metal device and loads the 53 GB NemoChonk Nano MXFP4 file through the plugin's words"]
fn nemochonk_nano_mxfp4_prompts_on_the_matrix_units_have_one_rows_bits() {
    nemochonk_group31::prompts_on_the_matrix_units(
        &nemochonk_group31::MXFP4,
        nemochonk_group31::DecodeRows::Exact,
    );
}

#[test]
#[ignore = "opens the Metal device and loads the 53 GB NemoChonk Nano MXFP4 file through the plugin's words"]
fn nemochonk_nano_mxfp4_decode_rows_over_codes_have_one_rows_bits() {
    nemochonk_group31::prompts_on_the_matrix_units(
        &nemochonk_group31::MXFP4,
        nemochonk_group31::DecodeRows::Codes,
    );
}

#[test]
#[ignore = "opens the Metal device and loads the 53 GB NemoChonk Nano UD-Q4_K_XL pair through the plugin's words"]
fn nemochonk_nano_q4_k_xl_prompts_on_the_matrix_units_have_one_rows_bits() {
    nemochonk_group31::prompts_on_the_matrix_units(
        &nemochonk_group31::Q4_K_XL,
        nemochonk_group31::DecodeRows::Exact,
    );
}

#[test]
#[ignore = "opens the Metal device and loads the 53 GB NemoChonk Nano UD-Q4_K_XL pair through the plugin's words"]
fn nemochonk_nano_q4_k_xl_decode_rows_over_codes_have_one_rows_bits() {
    nemochonk_group31::prompts_on_the_matrix_units(
        &nemochonk_group31::Q4_K_XL,
        nemochonk_group31::DecodeRows::Codes,
    );
}

#[test]
#[ignore = "opens the Metal device and loads the 50 GB NemoChonk Nano UD-Q3_K_XL file through the plugin's words"]
fn nemochonk_nano_q3_k_xl_decode_rows_over_codes_have_one_rows_bits() {
    nemochonk_group31::prompts_on_the_matrix_units(
        &nemochonk_group31::Q3_K_XL,
        nemochonk_group31::DecodeRows::Codes,
    );
}

#[test]
#[ignore = "opens the Metal device and loads the 27 GB NemoChonk Nano UD-IQ2_XXS file through the plugin's words"]
fn nemochonk_nano_iq2_xxs_decode_rows_over_codes_have_one_rows_bits() {
    nemochonk_group31::prompts_on_the_matrix_units(
        &nemochonk_group31::IQ2_XXS,
        nemochonk_group31::DecodeRows::Codes,
    );
}

#[test]
#[ignore = "opens the Metal device and loads the 27 GB NemoChonk Nano UD-IQ2_XXS file through the plugin's words"]
fn nemochonk_nano_iq2_xxs_prompts_on_the_matrix_units_have_one_rows_bits() {
    nemochonk_group31::prompts_on_the_matrix_units(
        &nemochonk_group31::IQ2_XXS,
        nemochonk_group31::DecodeRows::Exact,
    );
}

#[test]
#[ignore = "opens the Metal device and loads the 27 GB NemoChonk Nano UD-IQ2_XXS file through the plugin's words"]
fn nemochonk_nano_iq2_xxs_pictures_share_a_prompt_pass_with_text() {
    nemochonk_pictures::beside_prompts_of_text();
}

#[test]
#[ignore = "opens the Metal device and loads the 50 GB NemoChonk Nano UD-Q3_K_XL file through the plugin's words"]
fn nemochonk_nano_q3_k_xl_prompts_on_the_matrix_units_have_one_rows_bits() {
    nemochonk_group31::prompts_on_the_matrix_units(
        &nemochonk_group31::Q3_K_XL,
        nemochonk_group31::DecodeRows::Exact,
    );
}

#[test]
#[ignore = "opens the Metal device and loads the 53 GB NemoChonk Nano MXFP4 file and its 3.5 GB MTP sidecar through the plugin's words"]
fn nemochonk_nano_mxfp4_drafts_with_its_own_head() {
    nemochonk_drafts::with_its_own_head();
}

#[test]
#[ignore = "opens the Metal device and loads the 53 GB NemoChonk Nano MXFP4 file through the plugin's words"]
fn nemochonk_nano_mxfp4_runs_its_blocks_side_by_side() {
    nemochonk_runs::a_run_side_by_side(&nemochonk_group31::MXFP4);
}

#[test]
#[ignore = "opens the Metal device and loads the 53 GB NemoChonk Nano MXFP4 file through the plugin's words"]
fn nemochonk_nano_mxfp4_goes_on_from_a_cut() {
    nemochonk_snapshots::goes_on_from_a_cut(&nemochonk_group31::MXFP4);
}

#[test]
#[ignore = "opens the Metal device and loads the 27 GB NemoChonk Nano UD-IQ2_XXS file through the plugin's words"]
fn nemochonk_nano_iq2_xxs_goes_on_from_a_cut() {
    nemochonk_snapshots::goes_on_from_a_cut(&nemochonk_group31::IQ2_XXS);
}

#[test]
#[ignore = "a clock: opens the Metal device and loads the 53 GB NemoChonk Nano MXFP4 file; run it alone"]
fn nemochonk_nano_mxfp4_prompt_clock() {
    nemochonk_group31::prompt_clock(&nemochonk_group31::MXFP4, nemochonk_group31::Cut::Served);
}

#[test]
#[ignore = "a profile: opens the Metal device and loads the 53 GB NemoChonk Nano MXFP4 file; run it alone"]
fn nemochonk_nano_mxfp4_prompt_profile_by_kernel() {
    nemochonk_group31::prompt_clock(&nemochonk_group31::MXFP4, nemochonk_group31::Cut::Kernel);
}

#[test]
#[ignore = "a clock: opens the Metal device and loads the 50 GB NemoChonk Nano UD-Q3_K_XL file; run it alone"]
fn nemochonk_nano_q3_k_xl_prompt_clock() {
    nemochonk_group31::prompt_clock(&nemochonk_group31::Q3_K_XL, nemochonk_group31::Cut::Served);
}

#[test]
#[ignore = "a profile: opens the Metal device and loads the 50 GB NemoChonk Nano UD-Q3_K_XL file; run it alone"]
fn nemochonk_nano_q3_k_xl_prompt_profile_by_kernel() {
    nemochonk_group31::prompt_clock(&nemochonk_group31::Q3_K_XL, nemochonk_group31::Cut::Kernel);
}

#[test]
#[ignore = "a clock: opens the Metal device and loads the 27 GB NemoChonk Nano UD-IQ2_XXS file; run it alone"]
fn nemochonk_nano_iq2_xxs_prompt_clock() {
    nemochonk_group31::prompt_clock(&nemochonk_group31::IQ2_XXS, nemochonk_group31::Cut::Served);
}

#[test]
#[ignore = "a profile: opens the Metal device and loads the 27 GB NemoChonk Nano UD-IQ2_XXS file; run it alone"]
fn nemochonk_nano_iq2_xxs_prompt_profile_by_kernel() {
    nemochonk_group31::prompt_clock(&nemochonk_group31::IQ2_XXS, nemochonk_group31::Cut::Kernel);
}

#[test]
#[ignore = "a profile: opens the Metal device and loads the 27 GB NemoChonk Nano UD-IQ2_XXS file; run it alone"]
fn nemochonk_nano_iq2_xxs_prompt_profile_by_step() {
    nemochonk_group31::prompt_clock(&nemochonk_group31::IQ2_XXS, nemochonk_group31::Cut::Step);
}

#[test]
#[ignore = "opens the Metal device and loads the 63 GB original NemoChonk Nano release through the plugin's words"]
fn nemochonk_nano_release_exact_answers_the_cpu_controls() {
    nemochonk_release::exact_answers_the_controls();
}

#[test]
#[ignore = "opens the Metal device and loads the 63 GB original NemoChonk Nano release through the plugin's words; run it alone"]
fn nemochonk_nano_release_fp16_prompt_answers_the_cpu_controls() {
    nemochonk_release::half_answers_the_controls();
}

#[test]
#[ignore = "opens the Metal device and loads the 63 GB original NemoChonk Nano release through the plugin's words; run it alone"]
fn nemochonk_nano_release_fp16_prompt_has_one_rows_bits() {
    nemochonk_release::half_rows_keep_their_bits();
}

#[test]
#[ignore = "opens the Metal device and the original Nano safetensors with the BF16 tlwu draft; run alone"]
fn nemochonk_nano_release_mixer_preserves_answers_and_shared_prefixes() {
    nemochonk_drafts::with_mixer(
        &nemochonk_release::directory(),
        crate::nano_price::NanoSource::Release,
    );
}

#[test]
#[ignore = "opens the Metal device and Nano MXFP4 GGUF with the BF16 tlwu draft; run alone"]
fn nemochonk_nano_gguf_mixer_preserves_answers_and_shared_prefixes() {
    nemochonk_drafts::with_mixer(
        &nemochonk_group31::model(&nemochonk_group31::MXFP4),
        crate::nano_price::NanoSource::Gguf,
    );
}

#[test]
#[ignore = "opens the Metal device and Nano MXFP4 GGUF with the AF4G64 tlwu draft; run alone"]
fn nemochonk_nano_gguf_mixer_affine_preserves_answers_and_shared_prefixes() {
    nemochonk_drafts::with_affine_mixer(
        &nemochonk_group31::model(&nemochonk_group31::MXFP4),
        crate::nano_price::NanoSource::Gguf,
    );
}

#[test]
#[ignore = "opens the Metal device and loads the original Nano safetensors including its embedded head; run alone"]
fn nemochonk_nano_release_embedded_head_preserves_answers_and_shared_prefixes() {
    nemochonk_drafts::with_embedded_head(&nemochonk_release::directory());
}

#[test]
#[ignore = "opens the Metal device and loads the 63 GB original NemoChonk Nano release through the plugin's words; run it alone"]
fn nemochonk_nano_release_fp16_prompt_beside_the_exact_plan() {
    nemochonk_release::half_beside_exact();
}

#[test]
#[ignore = "opens the Metal device and loads the 63 GB original NemoChonk Nano release through the plugin's words; run it alone"]
fn nemochonk_nano_release_fp16_prompt_clock() {
    nemochonk_release::half_prompt_clock(nemochonk_group31::Cut::Served);
}

#[test]
#[ignore = "a profile: opens the Metal device and loads the 63 GB original NemoChonk Nano release; run it alone"]
fn nemochonk_nano_release_fp16_prompt_profile_by_kernel() {
    nemochonk_release::half_prompt_clock(nemochonk_group31::Cut::Kernel);
}

#[test]
#[ignore = "a profile: opens the Metal device and loads the 63 GB original NemoChonk Nano release; run it alone"]
fn nemochonk_nano_release_fp16_prompt_profile_by_step() {
    nemochonk_release::half_prompt_clock(nemochonk_group31::Cut::Step);
}

#[test]
#[ignore = "a clock: opens the Metal device and loads the 63 GB original NemoChonk Nano release; run it alone"]
fn nemochonk_nano_release_decode_clock() {
    nemochonk_release::decode_clock();
}

mod dspine_draft;
mod dspine_serve;
mod nemochonk_drafts;
mod nemochonk_group31;
mod nemochonk_pictures;
mod nemochonk_release;
mod nemochonk_runs;
mod nemochonk_snapshots;
mod piper_group34;
mod prompt_cuts;
mod vision_group32;
mod whisper_group32;

/// **A pass that answers nothing runs no head, and every answered row is the walk's that ran it** (`Pick::Nothing`,
/// ABI 65): a prompt's passes before its last and a `prefill_rows` chunk that decides nothing skip the output norm,
/// the head and the pick. The same words run twice on a fresh engine, under the old walk
/// (`platform::HEAD_ON_EVERY_PASS`) and the new one:
/// - seat 0: 1,000 tokens through the lone step word (the engine's own passes; the harness's input holds 1,024);
/// - seat 1: 786 tokens in `prefill_rows` chunks of 256 that decide nothing, each beside a deciding one-token chunk of
///   seat 3, then the last 18 tokens deciding;
/// - seat 2: 37 tokens in one pass;
/// - every seat's deciding row, four greedy continuations of each (which read the state and the cache the passes
///   left) and, with a drafter attached, its drafts after the prompts and after a step (which read the hidden rows the
///   passes kept).
///
/// Every row and every draft is the same bytes; the new walk ran headless passes and the old one none.
fn run_a_pass_that_answers_nothing_is_the_answered_walk(
    path: &Path,
    drafter: Option<BesideDrafter>,
) {
    use std::sync::atomic::Ordering;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let prompt_of = |len: usize, salt: u32| -> Vec<u32> {
        (0..len)
            .map(|index| 1 + (index as u32 * 13 + salt) % 5000)
            .collect()
    };
    let prompts = [prompt_of(1_000, 0), prompt_of(786, 311), prompt_of(37, 977)];
    let walk = |answered: bool| -> (Vec<Vec<u8>>, Vec<Vec<u32>>, u64) {
        crate::platform::HEAD_ON_EVERY_PASS.store(answered, Ordering::Relaxed);
        let before = crate::platform::HEADLESS_PASSES.load(Ordering::Relaxed);
        executor::reset();
        let mut stepping = Stepping::open_seated(
            path,
            Seating::Windowed {
                seats: 4,
                pool_positions: 8_192,
                window: 2_048,
            },
        );
        let model = stepping.seat(0).model.0.raw;
        match drafter {
            Some(BesideDrafter::DFlash) => {
                let vocabulary = executor::backend()
                    .with_engine(model, |engine, _, _| engine.dflash_vocabulary())
                    .expect("an engine");
                let (shape, image) = synthetic_dflash_of(vocabulary, SyntheticHead::Finite, 2560);
                executor::backend()
                    .with_engine(model, |engine, device, _| {
                        engine.attach_dflash_ring(device, &image, &shape, 2048, 1280)
                    })
                    .expect("an engine")
                    .expect("the drafter attaches to an empty engine");
            }
            Some(BesideDrafter::Mtp) => attach_synthetic_mtp(model, SyntheticHead::Finite),
            None => {}
        }
        let draft = |seat: usize, token: u32| -> Vec<u32> {
            executor::backend()
                .with_engine(model, |engine, device, arena| match drafter {
                    Some(BesideDrafter::DFlash) => engine
                        .dflash_batch(device, arena, &[(seat, token)], 4)
                        .map(|mut drafts| drafts.remove(0)),
                    Some(BesideDrafter::Mtp) => engine.draft_tokens(device, arena, seat, token, 4),
                    None => Ok(Vec::new()),
                })
                .expect("an engine")
                .expect("a draft")
        };
        let mut rows: Vec<Vec<u8>> = Vec::new();
        let mut tokens = [0_u32; 3];
        let pick = |row: &[u8]| -> u32 {
            let mut token = 0_u32;
            let mut best = f32::NEG_INFINITY;
            for (index, value) in row.as_chunks::<4>().0.iter().enumerate() {
                let value = f32::from_le_bytes(*value);
                assert!(
                    value.is_finite(),
                    "a deciding row holds a value that is no number"
                );
                if value > best {
                    best = value;
                    token = index as u32;
                }
            }
            token
        };
        // seat 0: the lone step word, cut into the engine's own passes
        let (event, token, row) = stepping
            .seat_row(0, 0, &prompts[0], 41_001)
            .expect("the 1,000-token prompt");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        rows.push(row);
        tokens[0] = token;
        // seat 1: chunks that decide nothing beside a spare seat's deciding chunk, then the deciding chunk
        let mut spare = 0_u64;
        let mut first = 0_usize;
        while first + 256 < prompts[1].len() {
            let answered = stepping
                .prefill_rows(&[
                    (
                        1,
                        false,
                        first as u64,
                        prompts[1][first..first + 256].to_vec(),
                    ),
                    (3, true, spare, vec![1]),
                ])
                .expect("a chunk that decides nothing beside a deciding one");
            assert_eq!(answered.len(), 1, "one deciding chunk, one row");
            spare += 1;
            first += 256;
        }
        let answered = stepping
            .prefill_rows(&[(1, true, first as u64, prompts[1][first..].to_vec())])
            .expect("the deciding chunk");
        tokens[1] = pick(&answered[0]);
        rows.extend(answered);
        // seat 2: one pass
        let (event, token, row) = stepping
            .seat_row(2, 0, &prompts[2], 41_002)
            .expect("the 37-token prompt");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        rows.push(row);
        tokens[2] = token;
        let mut drafts: Vec<Vec<u32>> = Vec::new();
        for (seat, token) in tokens.iter().enumerate() {
            drafts.push(draft(seat, *token));
        }
        let mut intent = 41_100_u64;
        for step in 0..4 {
            for seat in 0..3 {
                intent += 1;
                let (event, next, row) = stepping
                    .seat_row(
                        seat as u32,
                        (prompts[seat].len() + step) as u64,
                        &[tokens[seat]],
                        intent,
                    )
                    .expect("a continuation");
                stepping
                    .adapter
                    .wait_event(event, u64::MAX)
                    .expect("waited");
                rows.push(row);
                tokens[seat] = next;
            }
        }
        for (seat, token) in tokens.iter().enumerate() {
            drafts.push(draft(seat, *token));
        }
        crate::platform::HEAD_ON_EVERY_PASS.store(false, Ordering::Relaxed);
        let headless = crate::platform::HEADLESS_PASSES.load(Ordering::Relaxed) - before;
        (rows, drafts, headless)
    };
    let name = path.display();
    let (old_rows, old_drafts, old_headless) = walk(true);
    let (new_rows, new_drafts, new_headless) = walk(false);
    executor::reset();
    assert_eq!(
        old_headless, 0,
        "{name}: the old walk runs a head on every pass"
    );
    // seat 1's three chunks that decide nothing, and seat 0's passes before its last
    assert!(
        new_headless >= 4,
        "{name}: the new walk ran {new_headless} headless passes"
    );
    let differing: Vec<usize> = (0..old_rows.len().max(new_rows.len()))
        .filter(|&index| old_rows.get(index) != new_rows.get(index))
        .collect();
    assert!(
        differing.is_empty(),
        "{name} {:?}: rows {differing:?} differ from the walk that ran every head (0-2 the deciding rows)",
        drafter.is_some()
    );
    assert_eq!(
        old_drafts, new_drafts,
        "{name}: the drafts after the prompts and after four steps"
    );
    if drafter.is_some() {
        assert!(
            new_drafts.iter().all(|draft| !draft.is_empty()),
            "{name}: every draft drafts"
        );
    }
    eprintln!(
        "{name} drafter={}: {} rows and {} drafts equal, {new_headless} passes ran no head",
        match drafter {
            Some(BesideDrafter::DFlash) => "dflash",
            Some(BesideDrafter::Mtp) => "mtp",
            None => "none",
        },
        new_rows.len(),
        new_drafts.len()
    );
}

/// [`run_a_pass_that_answers_nothing_is_the_answered_walk`] on the dense engine (Bielik 7B).
#[test]
#[ignore = "reads a 4.5 GB model file; run with --ignored"]
fn bielik_7b_a_pass_that_answers_nothing_is_the_answered_walk() {
    run_a_pass_that_answers_nothing_is_the_answered_walk(&bielik_7b(), None);
}

/// [`run_a_pass_that_answers_nothing_is_the_answered_walk`] on the hybrid engine (Qwen3.5 0.8B), plain and with a
/// synthetic MTP head, which follows the post-norm rows every pass keeps.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_a_pass_that_answers_nothing_is_the_answered_walk() {
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    run_a_pass_that_answers_nothing_is_the_answered_walk(&path, None);
    run_a_pass_that_answers_nothing_is_the_answered_walk(&path, Some(BesideDrafter::Mtp));
}

/// [`run_a_pass_that_answers_nothing_is_the_answered_walk`] on the hybrid engine (Qwen3.5 4B) with a synthetic DFlash
/// drafter, which reads the layers' rows every pass captures.
#[test]
#[ignore = "reads the 2.7 GB Qwen3.5 4B file; run with --ignored"]
fn qwen35_4b_a_pass_that_answers_nothing_is_the_answered_walk() {
    let path = qwen35("Qwen3.5-4B-Q4_K_M.gguf");
    run_a_pass_that_answers_nothing_is_the_answered_walk(&path, Some(BesideDrafter::DFlash));
}

/// **A prompt cut into passes of 512 rows is the prompt cut into passes of 256** (the serving
/// composition's pass for the exact path): the deciding row and the greedy continuations that read
/// the cache the passes wrote are the same bytes. Prompts that end on a pass edge (512, 1,024), one
/// token past it (513: a one-token tail pass), inside a pass (511, 1,000, 1,023) are cut in passes of
/// 256, of 512 and, for 1,000 tokens, unevenly (300 + 512 + 188). The seats' window is 1,024 positions,
/// so the longest prompts have fewer continuation rows (1,024: the deciding row only).
#[test]
#[ignore = "reads a 4.5 GB model file; run with --ignored"]
fn bielik_7b_a_prompt_gives_the_same_rows_cut_in_passes_of_256_or_512() {
    run_a_prompt_gives_the_same_rows_cut_in_passes_of_256_or_512(&bielik_7b());
}

/// [`bielik_7b_a_prompt_gives_the_same_rows_cut_in_passes_of_256_or_512`] on the 11B Bielik.
#[test]
#[ignore = "reads a 6.7 GB model file; run with --ignored"]
fn bielik_11b_a_prompt_gives_the_same_rows_cut_in_passes_of_256_or_512() {
    run_a_prompt_gives_the_same_rows_cut_in_passes_of_256_or_512(&bielik_11b());
}

fn run_a_prompt_gives_the_same_rows_cut_in_passes_of_256_or_512(path: &Path) {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let feed = [11_u32, 12, 13, 14];
    for length in [511_usize, 512, 513, 1_000, 1_023, 1_024, 1_025] {
        // a fresh engine for every length: 4 seats of 4,096 positions; seat 3 is the spare that rides
        // beside a chunk that decides nothing (a call that decides nothing is refused, ADR-0058)
        executor::reset();
        let mut stepping = Stepping::open_seated_cache(
            path,
            Seating::Windowed {
                seats: 4,
                pool_positions: 16_384,
                window: 4_096,
            },
            false,
        );
        let prompt: Vec<u32> = (0..length)
            .map(|index| 1 + (index as u32 * 7) % 3000)
            .collect();
        let mut cuts: Vec<Vec<usize>> = vec![
            vec![256; length.div_ceil(256)],
            vec![512; length.div_ceil(512)],
        ];
        if length == 1_000 {
            cuts.push(vec![300, 512, 188]);
        }
        let mut spare = 0_u64;
        let mut deciding: Vec<Vec<u8>> = Vec::new();
        for (seat, cut) in cuts.iter().enumerate() {
            let mut first = 0_usize;
            let mut last = Vec::new();
            for (index, width) in cut.iter().enumerate() {
                let end = (first + width).min(length);
                if first >= end {
                    break;
                }
                let decides = end == length;
                let mut call = vec![(
                    seat as u32,
                    decides,
                    first as u64,
                    prompt[first..end].to_vec(),
                )];
                if !decides {
                    call.push((3, true, spare, vec![1]));
                    spare += 1;
                }
                let answer = stepping.prefill_rows(&call).unwrap_or_else(|why| {
                    panic!("{length} tokens, seat {seat} chunk {index}: {why:?}")
                });
                if decides {
                    last = answer[0].clone();
                }
                first = end;
            }
            assert_eq!(first, length, "the cut covers the prompt");
            deciding.push(last);
        }
        for seat in 1..cuts.len() {
            assert!(
                deciding[seat] == deciding[0],
                "{length} tokens, cut {seat}: the deciding row"
            );
        }
        // the cache the passes wrote: the same continuation tokens on every seat give the same rows
        let mut continuation: Vec<Vec<Vec<u8>>> = vec![Vec::new(); cuts.len()];
        // the seats hold 4,096 positions, so every length leaves room for all the continuation steps
        let steps = feed.len();
        for (step, token) in feed.iter().take(steps).enumerate() {
            for seat in 0..cuts.len() as u32 {
                let (event, _picked, row) = stepping
                    .seat_row(
                        seat,
                        (length + step) as u64,
                        &[*token],
                        9000 + 8 * step as u64 + u64::from(seat),
                    )
                    .unwrap_or_else(|why| {
                        panic!("{length} tokens, seat {seat} step {step}: {why:?}")
                    });
                stepping
                    .adapter
                    .wait_event(event, u64::MAX)
                    .expect("waited");
                continuation[seat as usize].push(row);
            }
        }
        for seat in 1..cuts.len() {
            for (step, reference) in continuation[0].iter().enumerate() {
                assert!(
                    continuation[seat][step] == *reference,
                    "{length} tokens, cut {seat}: continuation row {step}"
                );
            }
        }
        eprintln!("{length} tokens: {} cuts equal", cuts.len());
    }
}

/// **The DSpine walk tables built beside the stock Qwen 3.8 27B Q4_K_M target** (TF-P02-104 Apple
/// port slice A2): the pinned drafter converted from its published safetensors, attached from a
/// sealed arena beside the target's head, and its tables held to three oracles.
///
/// 1. *Sender table.* For 64 anchors spread over the vocabulary, `TSV[anchor]` equals, bit for bit,
///    the BF16 of rows `rank .. 3 rank` of the packed product over the anchor's code that the draft
///    pass runs (the whole packed plane over a pass of 64 rows, not the table's suffix over chunks of
///    2,048): the identity the draft pass's anchor row relies on.
/// 2. *Score table.* For 32 tokens, every one of the 512 columns against the host's `f64` sum
///    `E[v] . (w ⊙ W_4[:, j])`, `E` the stock file's `Q6_K` head decoded by `tenta-quant` and `W_4`
///    the image's `Q8_0` write decoded on the host: within the BF16 rounding and the half-precision
///    copy of the product's input (2^-8 of the value plus 2^-9 of the sum of the terms' magnitudes).
/// 3. *Stability.* A second attach builds the same tables, every word.
///
/// **Mutation.** Build the sender table over rows `0 .. 2 rank` (the receiver's gates): oracle 1
/// fails; leave the output norm's weights out of the score table: oracle 2 fails.
#[test]
#[ignore = "reads the 16.8 GB stock Qwen 3.8 27B Q4_K_M file and the 4 GB DSpine drafter; run with --ignored"]
fn qwen38_27b_stock_dspine_tables_answer_the_packed_product_and_the_head() {
    use std::sync::Arc;
    use tenta_execution_artifact::dspine_walk::{anchor_code, bf16, widened};
    use tenta_execution_artifact::{DSpineMatrix, DSpineTable, DSpineVector};
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let models = PathBuf::from(tenta_test_models::path(""));
    let target = models.join("bench/qwen38-27b-Q4_K_M.gguf");
    let drafter = models.join("drafters/tencent-qwen3.8-27b-dspine-b16");
    assert!(
        target.is_file() && drafter.join("model.safetensors").is_file(),
        "the test needs {} and {}",
        target.display(),
        drafter.display()
    );
    let converted = std::time::Instant::now();
    let image = {
        let config = std::fs::read(drafter.join("config.json")).expect("the configuration");
        let weights = std::fs::read(drafter.join("model.safetensors")).expect("the weights");
        tenta_serving::dspine::DSpineImage::convert(
            &config,
            &weights,
            tenta_serving::dspine::DSPINE_SERVED_MLP,
            std::thread::available_parallelism().map_or(8, std::num::NonZero::get),
        )
        .expect("the published drafter converts")
    };
    eprintln!(
        "dspine image {} bytes converted in {:.1} s",
        image.bytes.len(),
        converted.elapsed().as_secs_f64()
    );
    let shape = image.shape.clone();
    let (d, rank, code) = (shape.model_dim, shape.rank, shape.code);
    let vocabulary = shape.vocabulary as usize;
    let declared = crate::model_load::DrafterShape::DSpine(shape.clone());
    let stepping = Stepping::open(&target);
    let model = stepping.seat(0).model.0.raw;
    let attach = || {
        executor::backend()
            .with_engine(model, |engine, device, target| {
                let prefix = 64_usize;
                let mut buffer = device
                    .allocate_as(crate::platform::HeldAs::Weights, prefix + image.bytes.len())
                    .expect("an arena");
                buffer.bytes_mut()[prefix..prefix + image.bytes.len()]
                    .copy_from_slice(&image.bytes);
                let arena = Arc::new(tenta_pool_runtime::weights::StreamArena::whole(buffer));
                engine.detach_drafter(device).expect("detached");
                engine.attach_drafter_shared(
                    device,
                    target,
                    &arena,
                    (prefix, image.bytes.len()),
                    &declared,
                )
            })
            .expect("an engine")
            .expect("the DSpine drafter attaches beside the stock target");
    };
    let digest = || -> (Vec<u16>, Vec<u16>) {
        executor::backend()
            .with_engine(model, |engine, _, _| {
                let tables = engine.dspine_walk_tables().expect("the tables");
                (tables.senders.clone(), tables.scores.clone())
            })
            .expect("an engine")
    };
    attach();
    let (senders, scores) = digest();
    assert_eq!(senders.len(), vocabulary * 2 * rank);
    assert_eq!(scores.len(), vocabulary * rank);

    // 1. the sender table is the draft pass's packed product of the anchor's code
    let codebook = {
        let table = image
            .layout
            .placed_table(DSpineTable::Codebook)
            .expect("the codebook");
        &image.bytes[table.offset..table.offset + table.bytes()]
    };
    let anchors: Vec<u32> = (0..64_u32)
        .map(|index| match index {
            0 => 0,
            63 => shape.vocabulary - 1,
            _ => (index * 3_877 + 11) % shape.vocabulary,
        })
        .collect();
    let codes: Vec<f32> = anchors
        .iter()
        .flat_map(|anchor| anchor_code(codebook, code, *anchor).expect("a code"))
        .collect();
    let packed = executor::backend()
        .with_engine(model, |engine, device, _| {
            engine.dspine_product(device, (DSpineMatrix::Packed, 0, 0, 3 * rank), &codes)
        })
        .expect("an engine")
        .expect("the packed product");
    for (slot, anchor) in anchors.iter().enumerate() {
        let row = &packed[slot * 3 * rank + rank..(slot + 1) * 3 * rank];
        let table = &senders[*anchor as usize * 2 * rank..(*anchor as usize + 1) * 2 * rank];
        for (column, (value, word)) in row.iter().zip(table).enumerate() {
            assert_eq!(
                bf16(*value),
                *word,
                "anchor {anchor} column {column}: the table is not the pass's packed row"
            );
        }
    }

    // 2. the score table against the host's f64 sums over the decoded head and write
    let output_norm: Vec<f32> = {
        let placed = image
            .layout
            .placed_vector(DSpineVector::OutputNorm, 0)
            .expect("the output norm");
        image.bytes[placed.offset..placed.offset + placed.elements * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect()
    };
    let write = image
        .layout
        .placed_matrix(DSpineMatrix::Write, shape.layers - 1)
        .expect("the last write");
    let weight_of = |row: usize, column: usize| -> f32 {
        let at = write.offset + write.step_offset(row, column / 256);
        let step = &image.bytes[at..at + write.encoding.step_bytes()];
        let block = (column % 256) / 32;
        let scale =
            tenta_quant::fp16_to_f32(u16::from_le_bytes([step[2 * block], step[2 * block + 1]]));
        scale * f32::from((step[16 + block * 32 + column % 32] ^ 0x80) as i8)
    };
    let weighted: Vec<f32> = (0..rank)
        .flat_map(|column| {
            let output_norm = &output_norm;
            (0..d).map(move |row| weight_of(row, column) * output_norm[row])
        })
        .collect();
    let file = tenta_reference::gguf::ReferenceGguf::open(&target).expect("the stock file");
    let head = file.tensor("output.weight").expect("the head");
    let registry = tenta_quant::NumericRegistry::with_standard_formats().expect("the registry");
    let q6_k = tenta_quant::RegisteredSemanticRef::of(
        registry
            .resolve(&tenta_quant::standard_alias(&registry, "gguf-q6-k").expect("identity"))
            .expect("resolved"),
    )
    .expect("a reference");
    let mut worst = 0.0_f64;
    for index in 0..32_usize {
        let token = (index * 7_759 + 3) % vocabulary;
        let bytes = file.read_rows(head, token, 1).expect("a head row");
        assert_eq!(bytes.len(), d / 256 * 210, "the stock head is Q6_K");
        let mut budget = tenta_quant::BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
            blocks: (d / 256) as u64,
            input_bytes: bytes.len() as u64,
            output_elements: d as u64,
        });
        let mut row = Vec::with_capacity(d);
        for block in bytes.as_chunks::<210>().0 {
            let mut words = [0_u32; 256];
            tenta_quant::decode_block(
                &registry,
                &q6_k,
                tenta_quant::BlockInput {
                    bytes: block,
                    offset: 0,
                    order: tenta_quant::ScalarByteOrder::Little,
                },
                &mut words,
                &mut budget,
            )
            .expect("a Q6_K block");
            row.extend(words.iter().map(|word| f64::from(f32::from_bits(*word))));
        }
        for column in 0..rank {
            let input = &weighted[column * d..(column + 1) * d];
            let (sum, magnitude) = row
                .iter()
                .zip(input)
                .fold((0.0_f64, 0.0_f64), |(s, m), (e, x)| {
                    (s + e * f64::from(*x), m + (e * f64::from(*x)).abs())
                });
            let device = f64::from(widened(scores[token * rank + column]));
            let bound = sum.abs() / 256.0 + magnitude / 512.0;
            let gap = (device - sum).abs();
            worst = worst.max(gap / bound.max(f64::MIN_POSITIVE));
            assert!(
                gap <= bound,
                "token {token} column {column}: TG {device} against {sum} (bound {bound})"
            );
        }
    }
    eprintln!(
        "dspine score table: worst gap {worst:.3} of its bound over 32 tokens x {rank} columns"
    );

    // 3. a second attach builds the same tables
    attach();
    let again = digest();
    assert!(
        again.0 == senders && again.1 == scores,
        "a second attach built other tables"
    );
    drop(stepping);
    executor::reset();
}

/// **A decode step allocates no buffer** (the memory contract's C1.3, 2026-11-19): the pass's working buffers are kept
/// from pass to pass, the split attention's partials up to their priced bound and a one-word placeholder for each role
/// a step does not use (a capture, the W8A8 scratch, the image rows), so a step of one row makes none on the hybrid
/// engine and none on the dense one. It made seven and five: one allocation each a step, each now also an admission
/// the device's ledger holds to its room, which a buffer cut with the engine is not.
///
/// **Mutation.** Cut a role for the pass alone again (`kept_bound` answering zero for it): its engine's count rises
/// by one a step.
fn run_a_decode_step_allocates_no_buffer(path: &std::path::Path) {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let mut stepping = Stepping::open_seated(
        path,
        Seating::Bound {
            seats: 4,
            pool_positions: 2048,
        },
    );
    let metal = crate::device::MetalDevice::open_default().expect("the device");
    let prompt: Vec<u32> = (0..40)
        .map(|index| 1 + (index * 31 % 30_000) as u32)
        .collect();
    let (event, mut token, _) = stepping.seat_row(0, 0, &prompt, 9000).expect("a prompt");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    let mut at = prompt.len() as u64;
    let step = |stepping: &mut Stepping, token: &mut u32, at: &mut u64| {
        let (event, next, _) = stepping
            .seat_row(0, *at, &[*token], 9001 + *at)
            .expect("a step");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        *token = next;
        *at += 1;
    };
    // the first steps make what a step keeps (the pool's first growth among it)
    for _ in 0..4 {
        step(&mut stepping, &mut token, &mut at);
    }
    let made = metal.buffers_made();
    // past a chunk of 64 positions, so the partials grow by a record inside the buffer kept for them
    for _ in 0..100 {
        step(&mut stepping, &mut token, &mut at);
    }
    assert_eq!(
        metal.buffers_made() - made,
        0,
        "{}: a hundred decode steps made buffers",
        path.display()
    );
}

#[test]
#[ignore = "requires the Qwen3.5 0.8B file"]
fn qwen35_a_decode_step_allocates_no_buffer() {
    run_a_decode_step_allocates_no_buffer(&qwen35("Qwen3.5-0.8B-Q4_K_M.gguf"));
}

#[test]
#[ignore = "requires the Bielik 7B file"]
fn bielik_7b_a_decode_step_allocates_no_buffer() {
    run_a_decode_step_allocates_no_buffer(&bielik_7b());
}

/// **A step's claim the block table cannot give is an ordinary `BUSY` with no effect, of every word kind** (AMD's and
/// NVIDIA's contract, the shared `pool_room_short` sentence under `MEMORY`): Qwen3.5 0.8B over a pool of 64 blocks, seat 0
/// at two whole blocks and seat 1 at 61. A verify of both seats whose second run finds no block is refused whole before
/// any seat maps (seat 1's next chunk still finds the free block); then, the pool full, seat 1's next prompt chunk
/// (`execute`, and group 31's `prefill_rows`), seat 0's decode step and seat 0's verify each need one block more: each answers `BUSY` with `pool_room_short: ... bytes_short=` under `MEMORY` (the
/// host's `pool_room_short`/`verify_busy` roads read it so), and seat 0's step once seat 1 is gone is the step that never
/// saw a refusal. Before this a claim short of blocks crossed `INVALID` (`the seat pool refused: the block pool has 0
/// free blocks and this claim needs 1`), and a served verify beside a tiered seat ended its request 400.
///
/// **Mutation.** Answer the table's refusal by name again (`refused`): every word is `INVALID`; or map a verify's
/// runs without admitting the pass first: seat 0's run takes the free block and seat 1's chunk is refused. Each fails.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_a_claim_the_table_cannot_give_is_busy_for_room_on_every_word() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let mut stepping = Stepping::open_planned(
        &qwen35("Qwen3.5-0.8B-Q4_K_M.gguf"),
        Placing::Whole,
        Seating::Bound {
            seats: 2,
            pool_positions: 64 * 16,
        },
        &[],
        &[],
    );
    let prompt: Vec<u32> = (0..32).map(|index| 1 + index as u32).collect();
    // the reference: seat 0's prompt and one step, on an empty pool
    let (rows_ref, tokens_ref) = stepping.seat_rows(0, &prompt, 1, 100);
    stepping
        .adapter
        .release_seat(&stepping.seat(0))
        .expect("released");
    let (event, token, _) = stepping
        .seat_row(0, 0, &prompt, 200)
        .expect("the prompt again");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    assert_eq!(token, tokens_ref[0]);
    let busy_for_room = |refused: tenta_device::plugin::error::PluginRefusal, word: &str| {
        assert!(
            matches!(
                refused,
                tenta_device::plugin::error::PluginRefusal::PluginRefused {
                    status: Status::BUSY,
                    ..
                }
            ),
            "{word}: {refused:?} {}",
            last_reason()
        );
        let record = crate::reason::of_the_open_device();
        let reason = last_reason();
        assert_eq!(
            record.code,
            tenta_device::plugin::repr::RefusalReasonRepr::MEMORY,
            "{word}: {reason}"
        );
        assert!(
            reason.starts_with("pool_room_short: ") && reason.contains(" bytes_short="),
            "{word}: the shared sentence: {reason}"
        );
    };
    // seat 1 takes 61 of the other 62 blocks a chunk of one block at a time
    let filler: Vec<u32> = (0..16).map(|index| 40 + index as u32).collect();
    let chunk = |stepping: &mut Stepping, first: u64| {
        stepping
            .seat_row(1, first, &filler, 300 + first)
            .map(|(event, _, _)| {
                stepping
                    .adapter
                    .wait_event(event, u64::MAX)
                    .expect("waited");
            })
    };
    for block in 0..61_u64 {
        chunk(&mut stepping, block * 16).expect("a block the pool holds");
    }
    // a verify of both seats: seat 0's run fits the one free block, seat 1's needs one more. The pass is refused whole
    // before any seat maps, so the free block is still there for seat 1's next chunk
    let refused = stepping
        .verify_greedy_of(
            &[
                (0, prompt.len() as u64, vec![token, 5, 6]),
                (1, 61 * 16, vec![7, 8]),
            ],
            &[1, 1],
        )
        .expect_err("no block for the second run");
    busy_for_room(refused, "a verify of two seats");
    chunk(&mut stepping, 61 * 16).expect("the free block the refused verify left");
    // seat 1's 63rd block is refused
    let refused = chunk(&mut stepping, 62 * 16).expect_err("the pool is full");
    busy_for_room(refused, "a prompt chunk");
    // the same chunk through group 31's batched prompt word: its first chunk refused for room moved nothing, so the word
    // is that `BUSY`, never a partial batch
    let refused = stepping
        .prefill_rows(&[(1, true, 62 * 16, filler.clone())])
        .expect_err("the pool is full");
    busy_for_room(refused, "a batched prompt chunk");
    // seat 0's decode step at its third block
    let refused = stepping
        .rows_of(&[(0, token, prompt.len() as u64)])
        .expect_err("no block for the step");
    busy_for_room(refused, "a decode step");
    // seat 0's verify of three tokens from its third block
    let refused = stepping
        .verify_greedy_of(&[(0, prompt.len() as u64, vec![token, 5, 6])], &[1])
        .expect_err("no block for the verify");
    busy_for_room(refused, "a verify");
    // every refused word left the seats where they stood: seat 1 goes, seat 0 steps as if nothing had been refused
    stepping
        .adapter
        .release_seat(&stepping.seat(1))
        .expect("seat 1 released");
    let rows = stepping
        .rows_of(&[(0, token, prompt.len() as u64)])
        .expect("the step after the refusals");
    assert!(
        rows[0] == rows_ref[1],
        "the step after the refused words is not the step that never saw them"
    );
    drop(stepping);
    executor::reset();
}

/// **A verify the pool's budget cannot hold a checkpoint for is a `BUSY` with no effect**: the
/// seat stands where it stood and steps on as if the verify had never been asked (ABI 20 and
/// ADR-0023: an ordinary `BUSY` moves nothing). Qwen3.5 0.8B under one budget of 16 MiB, where a
/// seat's caches and state fit and the first verify's recurrent checkpoint does not. Before this
/// the hybrid engine emptied the seat on any refused pass, so the serving driver's step after the
/// refused verify was refused `INVALID` ("a step past the positions its seat holds") and the
/// request ended 400: seen serving Qwen3.5 4B with its top layers streamed under a 2 GiB ceiling.
///
/// **Mutation.** Empty the seat on a pass refused before its first command buffer: the seat holds
/// nothing and the step is refused.
#[test]
#[ignore = "reads the 0.5 GB Qwen3.5 0.8B file; run with --ignored"]
fn qwen35_a_verify_refused_for_room_leaves_the_seat_where_it_stood() {
    use tenta_device::plugin::repr::precision_role as role;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let accounting = PrecisionRoleRepr::request(
        role::POOL_ACCOUNTING,
        PrecisionRoleRepr::REQUIRED,
        PrecisionRoleRepr::NATIVE,
        [1, 0, 0, 0],
    );
    let mut stepping = Stepping::open_planned(
        &qwen35("Qwen3.5-0.8B-Q4_K_M.gguf"),
        Placing::Whole,
        Seating::OneBudget {
            seats: 4,
            bytes: 16 << 20,
        },
        &[accounting],
        &[],
    );
    let prompt: Vec<u32> = (0..26).map(|index| 1 + index as u32).collect();
    // the reference: the prompt and one step
    let (rows_ref, tokens_ref) = stepping.seat_rows(0, &prompt, 1, 100);
    stepping
        .adapter
        .release_seat(&stepping.seat(0))
        .expect("released");
    let (event, token, _) = stepping
        .seat_row(0, 0, &prompt, 200)
        .expect("the prompt again");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    assert_eq!(token, tokens_ref[0]);
    let refused = stepping
        .verify_greedy_of(&[(0, 26, vec![token, 5, 6])], &[1])
        .expect_err("no room for the checkpoint");
    assert!(
        matches!(
            refused,
            tenta_device::plugin::error::PluginRefusal::PluginRefused {
                status: Status::BUSY,
                ..
            }
        ),
        "{refused:?}"
    );
    let reason = last_reason();
    assert!(
        reason.starts_with("records-short bytes=") && reason.ends_with(" need=shadow"),
        "a shortage, group 39's whole sentence: {reason}"
    );
    assert_eq!(
        executor::backend().engine_held(),
        Some(prompt.len()),
        "the refused verify moved the seat"
    );
    let rows = stepping
        .rows_of(&[(0, token, prompt.len() as u64)])
        .expect("the step after the refused verify");
    assert!(
        rows[0] == rows_ref[1],
        "the step after the refused verify is not the step that never saw it"
    );
    drop(stepping);
    executor::reset();
}

/// **Gemma 4 E2B through group 41 on the Apple GPU: a chained stream is the unchained greedy stream, token for token,
/// and the book's rules hold at the plugin's own words.** Three seats are prefilled, decoded 200 steps by
/// `step_greedy`, rewound to their prompts' ends and decoded again by `enqueue_step_greedy` (two rounds live, each but
/// the first reading its tokens from the round before it on the device) and `collect_step_greedy`; then, at the
/// plugin's words with no host before them: a third round is `BUSY`, a live number `INVALID`, a `PREVIOUS_PICK` step
/// behind no live round `INVALID`, group 35's collect of a chained ticket `INVALID` and the ticket kept, a collect that
/// is not the oldest `INVALID`, a plain enqueue beside a chained round `BUSY`, a synchronous step on a seat a round
/// holds `BUSY`, and a round live when its executable is unloaded collected `CANCELLED`.
///
/// **Mutations.** Copy no previous pick on the device (every round after the first steps the given token of its first
/// round): seat 0's second chained token differs. Let `admit_unmoved` skip `holds_seat`: the synchronous step is
/// answered. Answer group 35's collect of a chained ticket as before (cancel it): the later `collect_step_greedy`
/// answers `INVALID`.
#[test]
#[ignore = "reads Gemma 4 E2B; run with --ignored on the Apple GPU"]
fn gemma4_chained_rounds_are_the_greedy_stream_and_keep_the_books_rules() {
    use tenta_device::plugin::repr::{
        CHAINED_TOKEN_GIVEN, CHAINED_TOKEN_PREVIOUS_PICK, ChainedStepRepr, GreedyPickRepr,
    };
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let path = PathBuf::from(tenta_test_models::path("bench/gemma-4-E2B_q4_0-it.gguf"));
    if !path.is_file() {
        eprintln!("skipped: no Gemma 4 E2B at {}", path.display());
        return;
    }
    let mut stepping = Stepping::open_seated(
        &path,
        Seating::Bound {
            seats: 3,
            pool_positions: 1536,
        },
    );
    const STEPS: usize = 200;
    let prompts: [Vec<u32>; 3] = [
        vec![2, 818, 5279, 529, 7001, 563, 236_764, 236_743],
        (0..25).map(|index| 1000 + (index * 37) % 30_000).collect(),
        (0..33).map(|index| 5000 + (index * 11) % 20_000).collect(),
    ];
    let mut first = [0_u32; 3];
    for (slot, prompt) in prompts.iter().enumerate() {
        let (_, picks) = stepping
            .prefill_greedy_of(&[(slot as u32, true, 0, prompt.clone())], &[1])
            .expect("the prompt");
        first[slot] = picks[0].token;
    }
    // the unchained stream
    let mut unchained = [Vec::new(), Vec::new(), Vec::new()];
    let mut last = first;
    for step in 0..STEPS {
        let steps: Vec<(u32, u32, u64)> = (0..3)
            .map(|slot| (slot as u32, last[slot], (prompts[slot].len() + step) as u64))
            .collect();
        let (_, picks) = stepping.greedy_of(&steps, &[1; 3]).expect("step_greedy");
        for (slot, pick) in picks.iter().enumerate() {
            unchained[slot].push(pick.token);
            last[slot] = pick.token;
        }
    }
    // the chained stream from the same positions (a dense seat rewinds), two rounds live
    let round = |index: usize| -> Vec<ChainedStepRepr> {
        (0..3)
            .map(|slot| ChainedStepRepr {
                struct_size: std::mem::size_of::<ChainedStepRepr>(),
                slot: slot as u32,
                token: if index == 0 { first[slot] } else { 0 },
                position: (prompts[slot].len() + index) as u64,
                token_source: if index == 0 {
                    CHAINED_TOKEN_GIVEN
                } else {
                    CHAINED_TOKEN_PREVIOUS_PICK
                },
                reserved: 0,
            })
            .collect()
    };
    let seat = stepping.seat(0);
    let mut chained = [Vec::new(), Vec::new(), Vec::new()];
    let mut picks = [GreedyPickRepr::of_row(&[0.0]); 3];
    for index in 0..STEPS {
        let enqueued = stepping.adapter.enqueue_step_greedy(
            stepping.executable,
            &seat,
            &round(index),
            2_000 + index as u64,
        );
        // **a ring breaks its chain every `RING_CHAIN` rounds** (ADR-0069 amendment of 2026-12-05, decision 4): the round
        // is `BUSY` while one stands on the device, so the round before it is collected (the chain drains) and it is
        // enqueued again
        let drained = matches!(&enqueued, Err(tenta_device::plugin::error::PluginRefusal::PluginRefused { status, .. }) if *status == Status::BUSY)
            && index > 0;
        if drained {
            let collected = stepping
                .adapter
                .collect_step_greedy(stepping.executable, 2_000 + index as u64 - 1, &mut picks)
                .expect("collected");
            assert_eq!(collected, 3);
            for (slot, pick) in picks.iter().enumerate() {
                chained[slot].push(pick.token);
            }
            // the drained chain holds no pick on the device: the round is given the tokens read back
            let given: Vec<ChainedStepRepr> = round(index)
                .into_iter()
                .zip(picks.iter())
                .map(|(step, pick)| ChainedStepRepr {
                    token: pick.token,
                    token_source: CHAINED_TOKEN_GIVEN,
                    ..step
                })
                .collect();
            stepping
                .adapter
                .enqueue_step_greedy(stepping.executable, &seat, &given, 2_000 + index as u64)
                .expect("enqueued once the chain drained");
        } else {
            enqueued.expect("enqueued");
        }
        if index > 0 && !drained {
            let collected = stepping
                .adapter
                .collect_step_greedy(stepping.executable, 2_000 + index as u64 - 1, &mut picks)
                .expect("collected");
            assert_eq!(collected, 3);
            for (slot, pick) in picks.iter().enumerate() {
                chained[slot].push(pick.token);
            }
        }
    }
    stepping
        .adapter
        .collect_step_greedy(stepping.executable, 2_000 + STEPS as u64 - 1, &mut picks)
        .expect("the last round");
    for (slot, pick) in picks.iter().enumerate() {
        chained[slot].push(pick.token);
    }
    for slot in 0..3 {
        let at = unchained[slot]
            .iter()
            .zip(&chained[slot])
            .position(|(a, b)| a != b);
        assert!(
            at.is_none(),
            "seat {slot}: the chained stream differs at step {at:?}"
        );
    }

    // the rules at the plugin's own words (no host before them)
    let executable = stepping.executable;
    let at = |slot: usize| (prompts[slot].len() + STEPS) as u64;
    let given = |slot: u32, token: u32, position: u64| ChainedStepRepr {
        struct_size: std::mem::size_of::<ChainedStepRepr>(),
        slot,
        token,
        position,
        token_source: CHAINED_TOKEN_GIVEN,
        reserved: 0,
    };
    let previous = |slot: u32, position: u64| ChainedStepRepr {
        token_source: CHAINED_TOKEN_PREVIOUS_PICK,
        token: 0,
        ..given(slot, 0, position)
    };
    let enqueue = |steps: &[ChainedStepRepr], ticket: u64| {
        executor::chain_backend().enqueue_step_greedy(executable, &seat, steps, ticket)
    };
    let collect = |ticket: u64, answers: &mut [GreedyPickRepr]| {
        executor::chain_backend().collect_step_greedy(executable, ticket, answers)
    };
    let tail = |slot: usize| *chained[slot].last().expect("a token");
    assert_eq!(
        enqueue(&[previous(0, at(0))], 3_000),
        Err(Status::INVALID),
        "a previous pick behind no live round"
    );
    enqueue(&[given(0, tail(0), at(0))], 3_001).expect("the first round");
    assert_eq!(
        enqueue(&[given(1, tail(1), at(1))], 3_001),
        Err(Status::INVALID),
        "a live number"
    );
    enqueue(&[previous(0, at(0) + 1), given(1, tail(1), at(1))], 3_002).expect("the second round");
    assert_eq!(
        enqueue(&[given(2, tail(2), at(2))], 3_003),
        Err(Status::BUSY),
        "a third round"
    );
    let plain = [BatchedStepRepr {
        struct_size: std::mem::size_of::<BatchedStepRepr>(),
        slot: 2,
        token: tail(2),
        position: at(2),
    }];
    assert_eq!(
        executor::backend().enqueue_step_rows(executable, &stepping.seat(2), &plain, 3_004),
        Err(Status::BUSY),
        "a plain ticket beside a chained round"
    );
    assert_eq!(
        executor::poll_step(executable, 3_001).map(|_| ()).err(),
        None,
        "a chained ticket polls"
    );
    assert_eq!(
        executor::collect_step(executable, 3_001, &mut [], &mut []),
        Err(Status::INVALID),
        "group 35's collect of a chained ticket"
    );
    let mut one = [GreedyPickRepr::of_row(&[0.0]); 1];
    let mut two = [GreedyPickRepr::of_row(&[0.0]); 2];
    assert_eq!(
        collect(3_002, &mut two),
        Err(Status::INVALID),
        "a collect that is not the oldest"
    );
    assert!(
        stepping.greedy_of(&[(0, tail(0), at(0))], &[1]).is_err(),
        "a synchronous step on a seat a round holds"
    );
    assert_eq!(collect(3_001, &mut one), Ok(1), "the oldest, still live");
    assert_eq!(collect(3_002, &mut two), Ok(2));
    // a round live when its executable is unloaded
    enqueue(&[given(0, tail(0), at(0))], 3_010).expect("a round");
    executor::backend()
        .unload_region(executable)
        .expect("the executable unloads");
    assert_eq!(collect(3_010, &mut one), Err(Status::CANCELLED));
    executor::reset();
}

/// **A watchdog for a word that might never return**: a test whose words wait on a queue behind a round nothing will
/// let go fails by aborting the process with `what` once `seconds` pass, never hangs.
struct Watchdog(Option<std::sync::mpsc::Sender<()>>);

impl Watchdog {
    fn arm(what: &'static str, seconds: u64) -> Self {
        let (done, wait) = std::sync::mpsc::channel::<()>();
        std::thread::spawn(move || {
            if let Err(std::sync::mpsc::RecvTimeoutError::Timeout) =
                wait.recv_timeout(std::time::Duration::from_secs(seconds))
            {
                eprintln!("\n!!!!!! FAILED: {what} did not return within {seconds} s\n");
                std::process::abort();
            }
        });
        Self(Some(done))
    }
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        if let Some(done) = self.0.take() {
            let _ = done.send(());
        }
    }
}

/// **Qwen4-35B-A3B's chained rounds behind their side rows (ABI 79) at the plugin's own words**: while a round waits on
/// the device for side rows not yet staged behind it, every other word is the ordinary `BUSY` before any effect, its
/// record the contract's sentence; an unload with two rounds live, the second waiting, returns and cancels both; a
/// quiesce is refused while a round lives. Four seats are prefilled in an order drawn at each run (printed), and every
/// round's steps run in a drawn order too.
///
/// - **The wait.** Round A (given tokens) and round B (`PREVIOUS_PICK`, waiting) are live. A synchronous step of
///   another seat and a plain side-row stage are `BUSY` (`a step is in flight: a-chained-round-in-flight`), before and
///   after A's collect; B's rows staged behind it let it go, its collect answers, and the other seat then steps.
/// - **The unload.** A second executable bound to the model enqueues two rounds, the second waiting, and is unloaded
///   before either is collected: the unload returns and both collects answer `CANCELLED`.
/// - **The quiesce.** Two rounds live, the second waiting: `Draining` is entered and `Quiesced` refused; once both are
///   collected the quiesce and the release go through.
///
/// **Mutations** (each fails the test, run on the M5 Max). Let `plugin::guard` skip [`executor::waits_behind_a_round`]:
/// the plain stage beside B is answered. Let `abandon_chained_of` skip `cancel_and_drain`: the unload's seat clearing
/// is submitted behind the waiting round and the unload is refused (a word that never returns fails by the watchdog).
/// Let the quiesce skip `chained_live`: it is answered.
#[test]
#[ignore = "opens the Metal device and loads the 33 GB Qwen4-35B-A3B MLX release through the plugin's words"]
#[allow(clippy::too_many_lines)]
fn qwen4_chained_rounds_behind_their_side_rows_hold_every_other_word() {
    use tenta_device::plugin::error::PluginRefusal;
    use tenta_device::plugin::lifecycle::LifecyclePhase;
    use tenta_device::plugin::repr::{
        CHAINED_TOKEN_GIVEN, CHAINED_TOKEN_PREVIOUS_PICK, ChainedStepRepr, GreedyPickRepr,
        SideRowKey,
    };
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let directory = PathBuf::from(tenta_test_models::path("mlx/Qwen4-35B-A3B-oQ4e-mtp"));
    if !directory.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: no Qwen4-35B-A3B release at {}\n",
            directory.display()
        );
        return;
    }
    // the drawn order of the seats and of every round's steps
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(1, |since| since.as_nanos() as u64)
        | 1;
    eprintln!("qwen4 chained words: seed {seed}");
    let mut draw = seed;
    let mut next = move || {
        draw ^= draw << 13;
        draw ^= draw >> 7;
        draw ^= draw << 17;
        draw
    };
    let mut order: Vec<u32> = (0..4).collect();
    for index in (1..order.len()).rev() {
        order.swap(index, (next() % (index as u64 + 1)) as usize);
    }
    eprintln!("qwen4 chained words: seat order {order:?}");
    let mut stepping = Stepping::open_seated(
        &directory,
        Seating::Windowed {
            seats: 4,
            pool_positions: 4 * 2048,
            window: 2048,
        },
    );
    let (document, files) = tenta_model_formats::read_release(&directory).expect("the release");
    struct Files(std::sync::Arc<tenta_model_formats::ReleaseFiles>);
    impl tenta_ngram::PositionalRead for Files {
        fn read_exact_at(&self, into: &mut [u8], at: u64) -> std::io::Result<()> {
            self.0.read_exact_at(into, at)
        }
    }
    let mut side = tenta_serving::side_rows::side_rows_of_document(
        &document,
        Files(std::sync::Arc::new(files)),
    )
    .expect("the side rows");
    let workspace = stepping.seat(0);
    let busy = |answer: &PluginResult<()>| matches!(answer, Err(PluginRefusal::PluginRefused { status, .. }) if *status == Status::BUSY);
    let waiting = "a step is in flight: a-chained-round-in-flight";

    // the prompts, each seat's own, prefilled in the drawn order
    let mut at = [0_u64; 4];
    let mut last = [0_u32; 4];
    for &slot in &order {
        let prompt: Vec<u32> = (0..300 + 40 * slot)
            .map(|index| 1_000 + (index * 37 + slot * 101) % 30_000)
            .collect();
        let keys: Vec<SideRowKey> = prompt
            .iter()
            .enumerate()
            .map(|(position, token)| SideRowKey {
                slot,
                token: *token,
                position: position as u64,
            })
            .collect();
        let staged = side.stage(&keys).expect("the prompt's side rows");
        stepping
            .adapter
            .stage_side_rows(&workspace, &staged.rows)
            .expect("staged");
        let (_, picks) = stepping
            .prefill_greedy_of(&[(slot, true, 0, prompt.clone())], &[1])
            .expect("the prompt");
        side.commit(staged.histories);
        at[slot as usize] = prompt.len() as u64;
        last[slot as usize] = picks[0].token;
    }

    // a round's steps over `seats`, drawn in order: given tokens, or the previous round's picks one position on
    let round = |seats: &[u32],
                 previous: bool,
                 at: &[u64; 4],
                 last: &[u32; 4],
                 next: &mut dyn FnMut() -> u64|
     -> Vec<ChainedStepRepr> {
        let mut steps: Vec<ChainedStepRepr> = seats
            .iter()
            .map(|&slot| ChainedStepRepr {
                struct_size: std::mem::size_of::<ChainedStepRepr>(),
                slot,
                token: if previous { 0 } else { last[slot as usize] },
                position: at[slot as usize] + u64::from(previous),
                token_source: if previous {
                    CHAINED_TOKEN_PREVIOUS_PICK
                } else {
                    CHAINED_TOKEN_GIVEN
                },
                reserved: 0,
            })
            .collect();
        if next() % 2 == 1 {
            steps.reverse();
        }
        steps
    };
    let keys_of = |steps: &[ChainedStepRepr]| -> Vec<SideRowKey> {
        steps
            .iter()
            .map(|step| SideRowKey {
                slot: step.slot,
                token: step.token,
                position: step.position,
            })
            .collect()
    };
    let answers = |count: usize| vec![GreedyPickRepr::of_row(&[0.0]); count];

    // **the wait**: A given, B behind it; another seat's words are `BUSY` until B's rows land
    let (x, y, z) = (order[0], order[1], order[2]);
    let a = round(&[x, y], false, &at, &last, &mut next);
    let staged = side.stage(&keys_of(&a)).expect("A's side rows");
    stepping
        .adapter
        .stage_side_rows(&workspace, &staged.rows)
        .expect("A's rows staged");
    let a_histories = staged.histories;
    let executable = stepping.executable;
    stepping
        .adapter
        .enqueue_step_greedy(executable, &workspace, &a, 10)
        .expect("A enqueued");
    let b = round(&[x, y], true, &at, &last, &mut next);
    stepping
        .adapter
        .enqueue_step_greedy(executable, &workspace, &b, 11)
        .expect("B enqueued behind A");
    let watchdog = Watchdog::arm("a word beside a round waiting for its side rows", 300);
    let other = (z, last[z as usize], at[z as usize]);
    for when in ["before A's collect", "after A's collect"] {
        if when == "after A's collect" {
            let mut picks = answers(2);
            stepping
                .adapter
                .collect_step_greedy(executable, 10, &mut picks)
                .expect("A collected");
            for (step, pick) in a.iter().zip(&picks) {
                last[step.slot as usize] = pick.token;
            }
        }
        // Z's rows first, as the host stages them before its step: refused, so the step finds none staged either way
        let keys = [SideRowKey {
            slot: z,
            token: other.1,
            position: other.2,
        }];
        let staged = side.stage(&keys).expect("Z's side rows");
        let plain = stepping.adapter.stage_side_rows(&workspace, &staged.rows);
        assert!(busy(&plain), "{when}: a plain side-row stage: {plain:?}");
        assert_eq!(last_reason(), waiting, "{when}: the stage's record");
        let stepped = stepping.greedy_of(&[other], &[1]).map(|_| ());
        assert!(
            busy(&stepped),
            "{when}: a synchronous step of another seat: {stepped:?}"
        );
        assert_eq!(last_reason(), waiting, "{when}: the step's record");
    }
    side.commit(a_histories);
    for step in &a {
        at[step.slot as usize] += 1;
    }
    // B's keys: each step's previous pick, one position on
    let b_keys: Vec<SideRowKey> = b
        .iter()
        .map(|step| SideRowKey {
            slot: step.slot,
            token: last[step.slot as usize],
            position: step.position,
        })
        .collect();
    let staged = side.stage(&b_keys).expect("B's side rows");
    stepping
        .adapter
        .stage_side_rows_behind(&workspace, 11, &staged.rows)
        .expect("B's rows staged behind it");
    let mut picks = answers(2);
    stepping
        .adapter
        .collect_step_greedy(executable, 11, &mut picks)
        .expect("B collected");
    side.commit(staged.histories);
    for (step, pick) in b.iter().zip(&picks) {
        last[step.slot as usize] = pick.token;
        at[step.slot as usize] += 1;
    }
    let keys = [SideRowKey {
        slot: z,
        token: other.1,
        position: other.2,
    }];
    let staged = side.stage(&keys).expect("Z's side rows");
    stepping
        .adapter
        .stage_side_rows(&workspace, &staged.rows)
        .expect("Z's rows once B was let go");
    let (_, z_picks) = stepping
        .greedy_of(&[other], &[1])
        .expect("Z steps once B was let go");
    side.commit(staged.histories);
    last[z as usize] = z_picks[0].token;
    at[z as usize] += 1;
    drop(watchdog);
    assert_ne!(z_picks[0].token, GreedyPickRepr::NONE_TOKEN, "Z's pick");

    // **the unload**: a second executable's two rounds, the second waiting, unloaded before either is collected
    let second = stepping
        .adapter
        .compile_region(stepping.device, &ArtifactRepr::NULL)
        .expect("a second region");
    let window = [ExecutionBufferRepr::new(
        stepping.output,
        0,
        (stepping.row_bytes * 4) as u64,
        1,
        ExecutionBufferRepr::ACCESS_WRITE,
    )];
    stepping
        .adapter
        .bind(second, &conformance::bind_info(&stepping.world), &window)
        .expect("the second bound");
    stepping
        .adapter
        .bind_model(second, &workspace)
        .expect("the second bound to the model");
    let a = round(&[x, y], false, &at, &last, &mut next);
    let staged = side.stage(&keys_of(&a)).expect("the rows");
    stepping
        .adapter
        .stage_side_rows(&workspace, &staged.rows)
        .expect("staged");
    stepping
        .adapter
        .enqueue_step_greedy(second, &workspace, &a, 20)
        .expect("the first round");
    stepping
        .adapter
        .enqueue_step_greedy(
            second,
            &workspace,
            &round(&[x, y], true, &at, &last, &mut next),
            21,
        )
        .expect("the second round, waiting");
    let watchdog = Watchdog::arm("an unload with a round waiting for its side rows", 300);
    stepping
        .adapter
        .unload_region(second)
        .expect("the executable unloads");
    drop(watchdog);
    for ticket in [20, 21] {
        let collected = stepping
            .adapter
            .collect_step_greedy(second, ticket, &mut answers(2));
        assert!(
            matches!(&collected, Err(PluginRefusal::PluginRefused { status, .. }) if *status == Status::CANCELLED),
            "ticket {ticket} of the unloaded executable: {collected:?}"
        );
    }

    // **the quiesce**: two rounds live on the seats the unload left standing, the second waiting
    let (w, z) = (order[3], order[2]);
    let a = round(&[w, z], false, &at, &last, &mut next);
    let staged = side.stage(&keys_of(&a)).expect("the rows");
    stepping
        .adapter
        .stage_side_rows(&workspace, &staged.rows)
        .expect("staged");
    let a_histories = staged.histories;
    stepping
        .adapter
        .enqueue_step_greedy(executable, &workspace, &a, 30)
        .expect("the first round");
    let b = round(&[w, z], true, &at, &last, &mut next);
    stepping
        .adapter
        .enqueue_step_greedy(executable, &workspace, &b, 31)
        .expect("the second round, waiting");
    let watchdog = Watchdog::arm(
        "a lifecycle word beside a round waiting for its side rows",
        300,
    );
    let backend = stepping.backend;
    stepping
        .adapter
        .set_lifecycle_phase(backend, LifecyclePhase::Draining)
        .expect("draining");
    assert!(
        stepping
            .adapter
            .set_lifecycle_phase(backend, LifecyclePhase::Quiesced)
            .is_err(),
        "a quiesce while a chained round lives"
    );
    let mut picks = answers(2);
    stepping
        .adapter
        .collect_step_greedy(executable, 30, &mut picks)
        .expect("the first round collected while draining");
    side.commit(a_histories);
    let b_keys: Vec<SideRowKey> = b
        .iter()
        .map(|step| {
            let source = a
                .iter()
                .position(|given| given.slot == step.slot)
                .expect("the step's source");
            SideRowKey {
                slot: step.slot,
                token: picks[source].token,
                position: step.position,
            }
        })
        .collect();
    let staged = side.stage(&b_keys).expect("the rows behind");
    let let_go = stepping
        .adapter
        .stage_side_rows_behind(&workspace, 31, &staged.rows);
    let collected = stepping
        .adapter
        .collect_step_greedy(executable, 31, &mut answers(2));
    // (a stage the draining phase refuses leaves the round to fail at its collect; either way nothing waits)
    assert_eq!(
        let_go.is_ok(),
        collected.is_ok(),
        "the second round's collect follows its stage: {let_go:?} {collected:?}"
    );
    assert!(
        stepping
            .adapter
            .set_lifecycle_phase(backend, LifecyclePhase::Quiesced)
            .is_ok(),
        "the quiesce once no round lives"
    );
    stepping
        .adapter
        .set_lifecycle_phase(backend, LifecyclePhase::Released)
        .expect("released");
    drop(watchdog);
    drop(stepping);
    executor::reset();
}

/// **Gemma 4 31B's MLX rows take their kind's order, whatever word, pass or cut they land in** (ADR-0050 amendment of
/// 2026-12-15, the Apple dense engine's affine prompt order by row kind): a prompt row takes the one-chain prompt
/// product and a decode or verify row the decode tile, so through the plugin's words on three seats:
/// - **the cuts**: a 512-token prompt in one chunk, in chunks of 64, of 20 and of one row answers the same last row and the
///   same four greedy continuations after it;
/// - **a mixed word**: the prompt beside another seat's marked decode row in one `prefill_rows` word answers the prompt's
///   row as alone, and the decode row as that seat's decode alone;
/// - **a prefix hit**: a seat that attaches another's published first 256 positions and prefills the other 256 answers
///   the cold prompt's row and continuations;
/// - **a verify** (T=0 speculation): five drafted tokens verified at once answer the rows of five steps of them, and a
///   commit of none leaves the seat where it stood.
///
/// **Mutation.** Send a marked prompt chunk of under 32 rows to the decode tile (the count rule), or a decode row to the
/// one-chain product: the one-row cut, the mixed word or the verify answers other bits, and this fails.
fn gemma4_31b_release_rows_take_their_kinds_order(release: &str) {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let directory = PathBuf::from(tenta_test_models::path(release));
    if !directory.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: no {release} at {}\n",
            directory.display()
        );
        return;
    }
    const PROMPT: usize = 512;
    const CONTINUATIONS: usize = 4;
    let mut stepping = Stepping::open_seated(
        &directory,
        Seating::Bound {
            seats: 3,
            pool_positions: 3 * 1024,
        },
    );
    let prompt: Vec<u32> = (0..PROMPT as u32)
        .map(|index| 1_000 + (index * 37 + 11) % 30_000)
        .collect();
    let mut intent = 40_000_u64;
    let mut next_intent = || {
        intent += 1;
        intent
    };
    // `slot`'s prompt from `from` in chunks of `width`, a word a chunk (the last deciding): its row
    let prefill = |stepping: &mut Stepping, slot: u32, from: usize, width: usize| -> Vec<u8> {
        let mut row = Vec::new();
        for first in (from..PROMPT).step_by(width) {
            let end = (first + width).min(PROMPT);
            let chunk = (
                slot,
                end == PROMPT,
                first as u64,
                prompt[first..end].to_vec(),
            );
            let mut rows = match stepping.prefill_rows_ending(&[chunk], &[Some(PROMPT as u64)]) {
                Ok(rows) => rows,
                Err(error) => panic!(
                    "the chunk from {first}: {error:?}, {:?}",
                    stepping.adapter.refusal_reason(stepping.device)
                ),
            };
            if end == PROMPT {
                row = rows.remove(0);
            }
        }
        row
    };
    // `count` greedy decode steps of `slot` from `at`, each fed the pick of the row before, from `token`
    let decodes = |stepping: &mut Stepping,
                   slot: u32,
                   at: usize,
                   mut token: u32,
                   count: usize,
                   intent: &mut dyn FnMut() -> u64|
     -> (Vec<Vec<u8>>, Vec<u32>) {
        let mut rows = Vec::new();
        let mut fed = Vec::new();
        for step in 0..count {
            fed.push(token);
            let (event, next, row) = stepping
                .seat_row(slot, (at + step) as u64, &[token], intent())
                .expect("a decode step");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            rows.push(row);
            token = next;
        }
        (rows, fed)
    };
    let argmax = |row: &[u8]| -> u32 {
        let mut best = (0_u32, f32::NEG_INFINITY);
        for (index, word) in row.as_chunks::<4>().0.iter().enumerate() {
            let value = f32::from_le_bytes(*word);
            if value > best.1 {
                best = (index as u32, value);
            }
        }
        best.0
    };
    let finite = |row: &[u8]| {
        row.as_chunks::<4>()
            .0
            .iter()
            .all(|word| f32::from_le_bytes(*word).is_finite())
    };

    // **cold**, seat 0: the prompt in one chunk and its continuations
    let cold = prefill(&mut stepping, 0, 0, PROMPT);
    assert!(finite(&cold), "the cold prompt row is not finite");
    let (cold_decodes, fed) = decodes(
        &mut stepping,
        0,
        PROMPT,
        argmax(&cold),
        CONTINUATIONS,
        &mut next_intent,
    );

    // **the verify** of five drafted tokens on seat 0, against five steps of them
    let drafted: Vec<u32> = (0..5).map(|index| 2_000 + 97 * index).collect();
    let held = PROMPT + CONTINUATIONS;
    let verified = stepping
        .verify(&[(0, held as u64, drafted.clone())])
        .expect("the verify");
    stepping.commit(&[(0, 0)]).expect("a commit of none");
    for (index, &token) in drafted.iter().enumerate() {
        let (event, _, row) = stepping
            .seat_row(0, (held + index) as u64, &[token], next_intent())
            .expect("a step of a drafted token");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        assert!(
            row == verified[index],
            "verify row {index} is not the step's"
        );
    }

    // **the cuts**, seat 1: chunks of 64, 20 and one row
    for width in [64_usize, 20, 1] {
        stepping
            .adapter
            .truncate_seat(&stepping.seat(1), 0)
            .expect("seat 1 emptied");
        let row = prefill(&mut stepping, 1, 0, width);
        assert!(row == cold, "the prompt in chunks of {width}: its row");
        let (rows, _) = decodes(
            &mut stepping,
            1,
            PROMPT,
            fed[0],
            CONTINUATIONS,
            &mut next_intent,
        );
        assert!(
            rows == cold_decodes,
            "the prompt in chunks of {width}: its continuations"
        );
    }

    // **a mixed word**: seat 2's decode row alone, then beside seat 1's prompt in one word
    let short = &prompt[..100];
    let short_row = |stepping: &mut Stepping| {
        stepping
            .adapter
            .truncate_seat(&stepping.seat(2), 0)
            .expect("seat 2 emptied");
        stepping
            .prefill_rows(&[(2, true, 0, short.to_vec())])
            .expect("seat 2's prompt")
            .remove(0)
    };
    let token = argmax(&short_row(&mut stepping));
    let (alone, _) = decodes(&mut stepping, 2, 100, token, 1, &mut next_intent);
    short_row(&mut stepping);
    stepping
        .adapter
        .truncate_seat(&stepping.seat(1), 0)
        .expect("seat 1 emptied");
    let mixed = stepping
        .prefill_rows_marked(
            &[(1, true, 0, prompt.clone()), (2, true, 100, vec![token])],
            &[],
            &[false, true],
        )
        .expect("the mixed word");
    assert!(mixed[0] == cold, "the prompt's row beside a decode row");
    assert!(
        mixed[1] == alone[0],
        "the decode row beside a prompt is not its row alone"
    );

    // **a prefix hit**: seat 0's first 256 positions published, seat 1 attaches them and prefills the rest
    const SHARED: usize = 256;
    let owner = (31, 7);
    stepping
        .adapter
        .truncate_seat(&stepping.seat(0), 0)
        .expect("seat 0 emptied");
    stepping
        .prefill_rows(&[(0, false, 0, prompt[..SHARED].to_vec())])
        .expect("the shared part");
    let share = stepping.share(0, 7, SHARED as u64, PrefixShareRepr::SCOPE_CONTEXT, owner);
    assert_eq!(
        stepping.adapter.publish_prefix(&share).expect("published"),
        1
    );
    stepping
        .adapter
        .truncate_seat(&stepping.seat(1), 0)
        .expect("seat 1 emptied");
    let attach = stepping.share(1, 7, SHARED as u64, PrefixShareRepr::SCOPE_CONTEXT, owner);
    assert_eq!(
        stepping.adapter.attach_prefix(&attach).expect("attached"),
        SHARED as u64
    );
    let row = prefill(&mut stepping, 1, SHARED, PROMPT);
    assert!(row == cold, "the prompt's row after a hit");
    let (rows, _) = decodes(
        &mut stepping,
        1,
        PROMPT,
        fed[0],
        CONTINUATIONS,
        &mut next_intent,
    );
    assert!(rows == cold_decodes, "the continuations after a hit");

    // **a prompt one past the hit's grid** (the review of 282d5a52b): 257 tokens whole, then 256 and a one-token chunk,
    // then the published 256 attached and the one token left; the one-token chunk is a prompt token every time
    const PAST: usize = SHARED + 1;
    let chunk_of = |first: usize, end: usize| {
        (
            2_u32,
            end == PAST,
            first as u64,
            prompt[first..end].to_vec(),
        )
    };
    let empty_two = |stepping: &mut Stepping| {
        stepping
            .adapter
            .truncate_seat(&stepping.seat(2), 0)
            .expect("seat 2 emptied");
    };
    empty_two(&mut stepping);
    let whole = stepping
        .prefill_rows_ending(&[chunk_of(0, PAST)], &[Some(PAST as u64)])
        .expect("257 whole")
        .remove(0);
    assert!(finite(&whole), "the 257-token row is not finite");
    empty_two(&mut stepping);
    stepping
        .prefill_rows_ending(&[chunk_of(0, SHARED)], &[Some(PAST as u64)])
        .expect("the first 256");
    let split = stepping
        .prefill_rows_ending(&[chunk_of(SHARED, PAST)], &[Some(PAST as u64)])
        .expect("the 257th alone")
        .remove(0);
    assert!(split == whole, "257 tokens as 256 and one: the last row");
    empty_two(&mut stepping);
    let attach = stepping.share(2, 7, SHARED as u64, PrefixShareRepr::SCOPE_CONTEXT, owner);
    assert_eq!(
        stepping.adapter.attach_prefix(&attach).expect("attached"),
        SHARED as u64
    );
    let after_hit = stepping
        .prefill_rows_ending(&[chunk_of(SHARED, PAST)], &[Some(PAST as u64)])
        .expect("the one token past the hit")
        .remove(0);
    assert!(
        after_hit == whole,
        "a 256-token hit and one token left: the last row"
    );

    // **the execute framing on its own**: a bound word names no kind and is a decode step (`execute` carries a bound
    // executor's decode steps only), so twenty tokens in one word are the rows of twenty one-token words
    const SHORT: usize = 20;
    empty_two(&mut stepping);
    let (event, _, one_word) = stepping
        .seat_row(2, 0, &prompt[..SHORT], next_intent())
        .expect("twenty tokens in one execute word");
    stepping
        .adapter
        .wait_event(event, u64::MAX)
        .expect("waited");
    empty_two(&mut stepping);
    let mut last = Vec::new();
    for (position, &token) in prompt[..SHORT].iter().enumerate() {
        let (event, _, row) = stepping
            .seat_row(2, position as u64, &[token], next_intent())
            .expect("a one-token execute word");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        last = row;
    }
    assert!(
        one_word == last,
        "twenty tokens in one execute word are not twenty one-token words"
    );
    drop(stepping);
    executor::reset();

    // **an unbound word** (`TFS1`) carries a prompt's chunks and its decode steps alike, so it is refused by name
    let mut unbound = Stepping::open_seated(&directory, Seating::One);
    for tokens in [&prompt[..SHORT], &prompt[..1]] {
        assert!(
            unbound.step_row(0, tokens, next_intent()).is_err(),
            "an unbound execute word of {} tokens answered",
            tokens.len()
        );
        let reason = unbound
            .adapter
            .refusal_reason(unbound.device)
            .expect("a refusal reason");
        let detail =
            String::from_utf8_lossy(&reason.detail[..reason.detail_len as usize]).into_owned();
        assert!(
            detail.contains("group 31"),
            "the refusal does not name its road: {detail}"
        );
    }
    println!(
        "{release}: a prompt row and its continuations alike in one chunk, in chunks of 64, 20 and 1, beside a decode \
         row and after a hit; 257 tokens whole, as 256 and one, and after a 256-token hit alike; twenty tokens in one \
         execute word the rows of twenty; an unbound execute word refused; the verify's rows the steps'; continuations \
         {fed:?}"
    );
    executor::reset();
}

/// **A short execute word is a decode step on the hybrid engine whatever its prompt plan** (the review of 282d5a52b,
/// High 2): an execute word names no kind, so twenty tokens in one `TFS1` word under the W8A8 plan take the decode
/// road, as they do with no plan, and never the int8 prompt product (Qwen3.5 0.8B, GGUF).
///
/// **Mutation.** Mark an execute word of several tokens a prompt chunk's: the planned word takes the int8 product and
/// its row differs from the unplanned one, and this fails.
#[test]
#[ignore = "opens the Metal device"]
fn qwen35_08b_a_short_execute_word_takes_the_decode_road_under_w8a8() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = qwen35("Qwen3.5-0.8B-Q4_K_M.gguf");
    let tokens: Vec<u32> = (0..20).map(|index| 1 + (index * 13) % 5000).collect();
    let plan = [PrecisionRoleRepr::request(
        tenta_device::plugin::repr::precision_role::PROMPT_ACTIVATION,
        PrecisionRoleRepr::REQUIRED,
        tenta_core_types::encoding_code::PLAN_INT8,
        [0; 4],
    )];
    let mut rows = Vec::new();
    for planned in [false, true] {
        executor::reset();
        let mut stepping = if planned {
            Stepping::open_seated_planned(&path, Seating::One, &plan)
        } else {
            Stepping::open_seated(&path, Seating::One)
        };
        let (event, _, row) = stepping.step_row(0, &tokens, 7).expect("the word");
        stepping
            .adapter
            .wait_event(event, u64::MAX)
            .expect("waited");
        rows.push(row);
    }
    executor::reset();
    assert!(
        rows[0] == rows[1],
        "a twenty-token execute word's row moved under the W8A8 plan"
    );
}

/// **A short execute word is a decode step on the Stream program** (the review of 282d5a52b, High 2): under the bf16
/// prompt plan, twenty tokens of Qwen4-35B-A3B in one `TFS2` word answer the row of the same twenty in one-token words, so
/// the word is not a prompt chunk's pass (the matrix units and the bf16 activation road), whose rows differ.
///
/// **Mutation.** Mark an execute word of several tokens a prompt chunk's: its pass runs the prompt road and its row
/// differs from the one-token words', and this fails.
#[test]
#[ignore = "opens the Metal device and loads the Qwen4-35B-A3B MLX release"]
fn qwen4_a_short_execute_word_is_its_one_token_words() {
    use tenta_device::plugin::repr::SideRowKey;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let directory = PathBuf::from(tenta_test_models::path("mlx/Qwen4-35B-A3B-oQ4e-mtp"));
    if !directory.is_dir() {
        eprintln!(
            "\n!!!!!! SKIPPED, NOT PASSED: no Qwen4-35B-A3B release at {}\n",
            directory.display()
        );
        return;
    }
    let tokens: Vec<u32> = (0..20).map(|index| 1_000 + (index * 37) % 30_000).collect();
    let plan = [PrecisionRoleRepr::request(
        tenta_device::plugin::repr::precision_role::PROMPT_ACTIVATION,
        PrecisionRoleRepr::REQUIRED,
        tenta_core_types::encoding_code::PLAN_BF16,
        [0; 4],
    )];
    let (document, files) = tenta_model_formats::read_release(&directory).expect("the release");
    struct Files(std::sync::Arc<tenta_model_formats::ReleaseFiles>);
    impl tenta_ngram::PositionalRead for Files {
        fn read_exact_at(&self, into: &mut [u8], at: u64) -> std::io::Result<()> {
            self.0.read_exact_at(into, at)
        }
    }
    let mut stepping = Stepping::open_seated_planned(
        &directory,
        Seating::Windowed {
            seats: 1,
            pool_positions: 2048,
            window: 2048,
        },
        &plan,
    );
    let workspace = stepping.seat(0);
    let files = std::sync::Arc::new(files);
    let key = |position: usize| SideRowKey {
        slot: 0,
        token: tokens[position],
        position: position as u64,
    };
    let mut rows = Vec::new();
    for one_word in [true, false] {
        stepping
            .adapter
            .truncate_seat(&workspace, 0)
            .expect("the seat emptied");
        let mut side = tenta_serving::side_rows::side_rows_of_document(
            &document,
            Files(std::sync::Arc::clone(&files)),
        )
        .expect("the side rows");
        let words: Vec<std::ops::Range<usize>> = if one_word {
            std::iter::once(0..tokens.len()).collect()
        } else {
            (0..tokens.len())
                .map(|position| position..position + 1)
                .collect()
        };
        let mut last = Vec::new();
        for (index, word) in words.into_iter().enumerate() {
            let keys: Vec<SideRowKey> = word.clone().map(key).collect();
            let staged = side.stage(&keys).expect("the word's side rows");
            stepping
                .adapter
                .stage_side_rows(&workspace, &staged.rows)
                .expect("staged");
            let (event, _, row) = stepping
                .seat_row(
                    0,
                    word.start as u64,
                    &tokens[word],
                    100 + index as u64 + if one_word { 0 } else { 1_000 },
                )
                .expect("the word");
            stepping
                .adapter
                .wait_event(event, u64::MAX)
                .expect("waited");
            side.commit(staged.histories);
            last = row;
        }
        rows.push(last);
    }
    drop(stepping);
    executor::reset();
    assert!(
        rows[0] == rows[1],
        "twenty Qwen4 tokens in one execute word are not twenty one-token words"
    );
}

#[test]
#[ignore = "opens the Metal device and loads the 18 GB Gemma 4 31B MLX 4-bit release through the plugin's words"]
fn gemma4_31b_4bit_release_rows_take_their_kinds_order() {
    gemma4_31b_release_rows_take_their_kinds_order("mlx/gemma-4-31b-it-4bit");
}

#[test]
#[ignore = "opens the Metal device and loads the 33 GB Gemma 4 31B MLX 8-bit release through the plugin's words"]
fn gemma4_31b_8bit_release_rows_take_their_kinds_order() {
    gemma4_31b_release_rows_take_their_kinds_order("mlx/gemma-4-31b-it-8bit");
}
