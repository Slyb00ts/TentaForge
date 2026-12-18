// =============================================================================
// File: voxcpm2_tests.rs
// Description: VoxCPM2 through the model-load words and the served group-51 words (ADR-0071, ABI 87): the Q8_0 release
//              admitted as a `voxcpm2` manifest, written chunk by chunk, sealed, cut into an engine from the sealed
//              arena under the one byte budget, and driven through `ServedModel`'s speech words against the CPU oracle:
//              the model's facts, a seat's record taken at its acquire and given back at its retire, a prompt, rounds of
//              rows, and a row naming a patch its seat does not speak refused alone.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --lib voxcpm2_served -- --ignored --nocapture
// =============================================================================

use super::model_load::{
    NvidiaModelLoad, admit_manifest, capability_row, computed_profile, shape_repr,
};
use super::placement;
use super::serving::{ServedModel, StepEngine};
use super::span::{NvidiaResidentEngine, seal_engine};
use crate::driver::Driver;
use std::path::Path;
use tenta_device::plugin::repr::{
    ContentHashRepr, ProfileRefRepr, SPEECH_POSITION_TEXT, SeatAcquireRepr, SecurityEnvelope,
    SpeechFlowStepRepr, SpeechPositionRepr, SpeechPrefill, SpeechPrefillRow, SpeechStepAnswerRepr,
    SpeechStepInput, WorkspacePolicyRepr,
};
use tenta_device::plugin::status::Status;
use tenta_tts::voxcpm2::flow;
use tenta_tts::voxcpm2::layout::{Position, SpeechPrompt, Voice};
use tenta_voxcpm2::oracle::{FlowRequest, Oracle};
use tenta_voxcpm2::reference::{ReferenceCase, error};

const RELEASE: &str = "voxcpm2/voxcpm2-q8_0.gguf";
const STATION: &str = "voxcpm2/reference/cuda-sm121-float32/text.pl03-station.s1234.json";

/// **The served road whole**: the release sealed through the load words, its engine cut under one budget, two seats
/// prefilled and stepped four patches in calls of both rows, the station sentence's first patch within the oracle's
/// bound, a row a patch ahead of its seat refused alone, a seat released and prefilled again without an acquire speaking
/// a fresh seat's bits, and both records given back at the retire.
#[test]
#[ignore = "the GB10 and the VoxCPM2 Q8_0 release"]
fn voxcpm2_served_through_the_speech_words() {
    let path = tenta_test_models::cached(RELEASE);
    let (artifact, bytes) = tenta_serving::voxcpm2_artifact::artifact_from_path(Path::new(&path))
        .expect("the artifact");
    let repr = |hash: &tenta_core_types::ContentHash| ContentHashRepr::of(hash).expect("a hash");
    let profile = tenta_serving::voxcpm2_artifact::vox_profile().expect("the profile");
    let reference = ProfileRefRepr::new(
        profile.name,
        profile.version,
        repr(&profile.body_hash),
        repr(&profile.schema_ref),
    )
    .expect("a reference");
    computed_profile(&reference).expect("a computed profile");
    let row = capability_row(&reference).expect("a capability row");
    assert_eq!(
        row.supported_schedule_classes,
        1 << tenta_execution_artifact::VOX_SCHEDULE_CLASS
    );

    let snapshot = artifact.load_snapshot().expect("a snapshot");
    let manifest_bytes = artifact.manifest.encode().expect("encoded");
    let address = repr(&artifact.manifest.content_address().expect("an address"));
    let admitted = admit_manifest(&manifest_bytes, address, &snapshot).expect("admitted");
    let arena = vec![0_u8; admitted.arena_bytes as usize];
    let mut load = NvidiaModelLoad::begin(
        1,
        SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        },
        1,
        2,
        &snapshot,
        admitted,
        arena,
    )
    .expect("a load");
    artifact
        .for_each_chunk(&bytes, |component, offset, chunk, hash| {
            load.write_chunk(component, offset, chunk, repr(&hash))
                .expect("a chunk the manifest declares");
            Ok(())
        })
        .expect("the artifact's chunks");
    let sealed = load.seal().expect("sealed");
    drop(bytes);

    let driver = Driver::load().expect("the driver");
    let card = driver.open(0).expect("a card");
    let repr_shape = shape_repr(&artifact.metadata.shape);
    let engine_shape = placement::engine_shape(&repr_shape).expect("a placement shape");
    const SEATS: u64 = 4;
    let limits =
        placement::engine_limits_rows(SEATS, 2_048, 128, placement::PACKED_PROMPT_ROWS, None)
            .expect("limits");
    let engine = seal_engine(
        &card,
        None,
        &sealed,
        limits,
        crate::emitter::kernels::recurrence::StateFormat::F32,
        false,
        (true, None, 0, false),
        None,
        None,
        crate::encoder::EncoderAttention::Half,
    )
    .expect("an engine from the sealed arena");
    let mut served = ServedModel::new(engine, &engine_shape, &limits).expect("a served model");
    served
        .hold_under_budget(2 << 30, None)
        .expect("the pool under one budget");

    // the model's facts
    let info = served.speech_patches_info().expect("the facts");
    info.admit().expect("facts the host admits");
    eprintln!(
        "facts: {} Hz, {} samples a patch, {} positions, {} patches, a record of {} bytes",
        info.out_sample_rate,
        info.patch_samples,
        info.max_positions,
        info.max_patches,
        info.stream_state_bytes
    );
    assert!(info.stream_state_bytes > 0);

    // a reference's word answers its patch count (the ABI's answer, never the floats) and writes every patch's latents
    let unit = info.reference_patch_samples as usize;
    let reference: Vec<f32> = (0..3 * unit)
        .map(|i| (i as f32 * 0.013).sin() * 0.3)
        .collect();
    let mut latents = vec![f32::NAN; 3 * info.patch_floats() + 1];
    assert_eq!(
        served
            .encode_reference(&reference, &mut latents)
            .expect("the reference's latents"),
        3
    );
    assert!(
        latents[..3 * info.patch_floats()]
            .iter()
            .all(|v| v.is_finite())
    );
    assert!(
        latents[3 * info.patch_floats()].is_nan(),
        "nothing past the patches is written"
    );

    // the oracle's first patch of the station sentence
    let oracle = Oracle::load(Path::new(&path)).expect("the oracle");
    let case = ReferenceCase::read(Path::new(&tenta_test_models::path(STATION))).expect("the dump");
    let prompt = SpeechPrompt::build(
        &case.ids(),
        &Voice::None,
        oracle.shape.special,
        oracle.shape.patch_values(),
    );
    let request = FlowRequest {
        seed: case.seed,
        cfg: flow::DEFAULT_CFG,
        steps: flow::DEFAULT_STEPS,
        min_patches: flow::DEFAULT_MIN_PATCHES,
        max_patches: 40,
    };
    let mut oracle_seat = oracle
        .prefill(&prompt, &request)
        .expect("the oracle's seat");
    let oracle_samples = oracle
        .step(&mut oracle_seat)
        .expect("the oracle's patch")
        .samples;

    // two seats, each charged its record at its acquire
    let free = |served: &ServedModel<NvidiaResidentEngine>| served.engine().state_pages_free();
    let records = free(&served);
    let (station, other) = (seat(&mut served), seat(&mut served));
    assert_eq!(
        free(&served),
        records - 2,
        "a record a seat, taken at its acquire"
    );
    let positions: Vec<SpeechPositionRepr> = prompt
        .positions
        .iter()
        .map(|position| match position {
            Position::Text(id) => SpeechPositionRepr {
                kind: SPEECH_POSITION_TEXT,
                value: *id,
            },
            Position::Audio(_) => panic!("a text prompt"),
        })
        .collect();
    let flow: Vec<SpeechFlowStepRepr> = flow::schedule(flow::DEFAULT_STEPS)
        .into_iter()
        .map(|step| SpeechFlowStepRepr {
            t: step.t,
            dt: step.dt,
            guided: u32::from(step.guided),
            reserved: 0,
        })
        .collect();
    let prefill = |positions: Vec<SpeechPositionRepr>, cfg: f32| SpeechPrefill {
        positions,
        latents: Vec::new(),
        flow: flow.clone(),
        cfg,
        min_patches: flow::DEFAULT_MIN_PATCHES,
        max_patches: 40,
    };
    // both prompts in one packed call (ABI 88), each answered on its own
    let answers = served
        .prefill_speech(&[
            SpeechPrefillRow {
                slot: station,
                prompt: prefill(positions.clone(), flow::DEFAULT_CFG),
            },
            SpeechPrefillRow {
                slot: other,
                prompt: prefill(positions[3..].to_vec(), 1.7),
            },
        ])
        .expect("the two prompts");
    assert!(
        answers.iter().all(|answer| answer.status == Status::OK.0),
        "{answers:?}"
    );

    // **the placement report names the pool as the card maps it** (the review of `3befc3ee0`): each reservation holds
    // whole granules, so a frontier that ends inside one holds more than its blocks at a block's bytes, and the report
    // names the granules and the records, never the blocks
    let policy = WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_ONE_BUDGET,
        pool_reserved: 0,
        pool_value: 2 << 30,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: SEATS as u32,
        seats_reserved: 0,
        selected_context: 2_048,
        prefill_chunk_tokens: 128,
    };
    let (_, report) = served.seat_capacity(station, &policy).expect("the figures");
    let blocks = StepEngine::pool_mapped_blocks(served.engine()) as u64;
    let logical = blocks * served.seats().block_bytes();
    let pool = StepEngine::pool_mapped_bytes(served.engine(), served.seats().block_bytes());
    let records_mapped = StepEngine::one_budget_state_mapped(served.engine());
    eprintln!(
        "the pool's frontier: {blocks} blocks, {logical} B at a block's bytes, {pool} B mapped; records {records_mapped} B"
    );
    assert!(blocks > 0, "the two prompts mapped blocks");
    assert!(
        pool > logical,
        "a frontier inside a granule holds whole granules"
    );
    assert_eq!(report.cache_bytes, pool + records_mapped);

    let floats = (info.latent_width * info.patch_frames) as usize;
    let samples = info.patch_samples as usize;
    let (mut first, mut other_cold) = (Vec::new(), Vec::new());
    for patch in 0..4_u32 {
        let noises: Vec<Vec<f32>> = [case.seed, case.seed + 17]
            .iter()
            .map(|&seed| {
                let mut noise = vec![0.0_f32; floats];
                flow::patch_noise(seed, patch, &mut noise);
                noise
            })
            .collect();
        // in the last round the other seat's row names a patch ahead of its own: refused alone
        let other_patch = if patch == 3 { 5 } else { patch };
        let rows = [
            SpeechStepInput {
                slot: other,
                patch: other_patch,
                noise: &noises[1],
            },
            SpeechStepInput {
                slot: station,
                patch,
                noise: &noises[0],
            },
        ];
        let mut out = vec![vec![0.0_f32; samples]; 2];
        let mut destinations: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
        let answers = served
            .step_speech_rows(&rows, &mut destinations)
            .expect("a round");
        for (answer, destination) in answers.iter().zip(&out) {
            answer
                .admit(&info, destination.len())
                .expect("an answer the host admits");
        }
        let SpeechStepAnswerRepr { status, stop, .. } = answers[1];
        assert_eq!(status, Status::OK.0, "the station sentence's patch {patch}");
        assert_eq!(stop, 0);
        if patch == 0 {
            first.clone_from(&out[1]);
        }
        if patch < 3 {
            other_cold.push(out[0].clone());
        }
        if patch == 3 {
            assert_eq!(
                answers[0].status,
                Status::INVALID.0,
                "a row ahead of its seat"
            );
        } else {
            assert_eq!(answers[0].status, Status::OK.0);
        }
    }
    let distance = error(&first, &oracle_samples);
    eprintln!("the station sentence's first patch {distance:.3e} from the oracle");
    assert!(distance < 5e-2);

    // **a seat lent again without its acquire** (the executor's anchor): the station seat, its record dirty with the
    // station sentence's four patches, is released and prefilled with the other request without acquire_seat; its
    // record is zeroed at the prompt, so its first three patches are the other request's on a cold seat, bit for bit
    served.release_seat(station).expect("released");
    let answers = served
        .prefill_speech(&[SpeechPrefillRow {
            slot: station,
            prompt: prefill(positions[3..].to_vec(), 1.7),
        }])
        .expect("the prompt of a seat lent again");
    assert_eq!(answers[0].status, Status::OK.0);
    for (patch, cold) in other_cold.iter().enumerate() {
        let mut noise = vec![0.0_f32; floats];
        flow::patch_noise(case.seed + 17, patch as u32, &mut noise);
        let mut again = vec![0.0_f32; samples];
        let answers = served
            .step_speech_rows(
                &[SpeechStepInput {
                    slot: station,
                    patch: patch as u32,
                    noise: &noise,
                }],
                &mut [again.as_mut_slice()],
            )
            .expect("a patch of the seat lent again");
        assert_eq!(answers[0].status, Status::OK.0);
        assert!(
            again
                .iter()
                .zip(cold)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "patch {patch} of a request on a seat lent again is the same request's on a cold seat"
        );
    }
    // **a row with no number** (ABI 89): the other seat's patch 3 from a noise holding a NaN answers `NO_NUMBER`, writes
    // nothing to its destination and ends its seat; the station seat's row beside it answers its samples, all numbers
    let next = other_cold.len() as u32;
    let mut poisoned = vec![0.0_f32; floats];
    flow::patch_noise(case.seed + 17, next, &mut poisoned);
    poisoned[floats / 2] = f32::NAN;
    let mut clean = vec![0.0_f32; floats];
    flow::patch_noise(case.seed + 17, next, &mut clean);
    let mut out = vec![vec![7.0_f32; samples]; 2];
    let mut destinations: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
    let answers = served
        .step_speech_rows(
            &[
                SpeechStepInput {
                    slot: other,
                    patch: 3,
                    noise: &poisoned,
                },
                SpeechStepInput {
                    slot: station,
                    patch: next,
                    noise: &clean,
                },
            ],
            &mut destinations,
        )
        .expect("a round with a row of no number");
    for (answer, destination) in answers.iter().zip(&out) {
        answer
            .admit(&info, destination.len())
            .expect("an answer the host admits");
    }
    assert_eq!(answers[0], SpeechStepAnswerRepr::NO_NUMBER, "{answers:?}");
    assert!(
        out[0]
            .iter()
            .all(|value| value.to_bits() == 7.0_f32.to_bits()),
        "a row with no number writes nothing"
    );
    assert_eq!(answers[1].status, Status::OK.0);
    assert!(out[1].iter().all(|value| value.is_finite()));
    // its seat speaks no more: a row naming its next patch is its own `INVALID`
    let mut again = vec![0.0_f32; samples];
    let answers = served
        .step_speech_rows(
            &[SpeechStepInput {
                slot: other,
                patch: 4,
                noise: &clean,
            }],
            &mut [again.as_mut_slice()],
        )
        .expect("a row of an ended seat");
    assert_eq!(answers[0].status, Status::INVALID.0);
    // the host releases a seat's positions and blocks before its retire
    for seat in [station, other] {
        served.release_seat(seat).expect("released");
        served.retire_seat(seat).expect("retired");
    }
    assert_eq!(free(&served), records, "both records given back");
}

/// A seat of the served model, its record taken.
fn seat(served: &mut ServedModel<NvidiaResidentEngine>) -> u32 {
    let SeatAcquireRepr {
        seat, exhausted, ..
    } = served.acquire_seat().expect("a seat");
    assert_eq!(exhausted, SeatAcquireRepr::EXHAUSTED_NONE);
    seat
}
