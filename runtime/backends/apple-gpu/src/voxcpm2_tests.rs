// =============================================================================
// File: voxcpm2_tests.rs
// Description: The Metal VoxCPM2 engine against the CPU oracle on the Polish station sentence, a row's patch alone and beside others, a seat prefilled alone and in a packed call, and the round's time.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu voxcpm2 -- --ignored --nocapture --test-threads 1
// =============================================================================

//! **Ignored, and loud when an input is missing.** `voxcpm2/voxcpm2-q8_0.gguf` is the catalogue's pinned release (the
//! engine downloads it), `voxcpm2/reference/cpu-float32/text.pl03-station.s1234.json` upstream's dump on the CPU.

use std::path::Path;
use std::time::Instant;

use crate::device::{MetalBuffer, MetalDevice};
use crate::device_tests::open;
use crate::placement::{CacheKind, SeatPlan};
use crate::voxcpm2::{VoxEngine, VoxRow, WalkFault};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::vox_resident_metadata;
use tenta_model_formats::GgufMetadata;
use tenta_tts::voxcpm2::flow;
use tenta_tts::voxcpm2::layout::{SpeechPrompt, Voice};
use tenta_voxcpm2::oracle::{FlowRequest, Oracle};
use tenta_voxcpm2::reference::{ReferenceCase, error, frame_major};
use tenta_voxcpm2::resident::ResidentArena;
use tenta_voxcpm2::served::VoxRequest;
use tenta_voxcpm2::shape::VoxShape;
use tenta_voxcpm2::weights::GgufTensors;

fn release() -> &'static Path {
    Path::new(tenta_test_models::cached("voxcpm2/voxcpm2-q8_0.gguf"))
}

/// The MLX int4 release's directory (`aufklarer/VoxCPM2-MLX-int4`), read through the release door.
fn int4() -> std::path::PathBuf {
    std::path::PathBuf::from(tenta_test_models::path("voxcpm2/mlx-int4"))
}

fn station() -> ReferenceCase {
    ReferenceCase::read(Path::new(tenta_test_models::path(
        "voxcpm2/reference/cpu-float32/text.pl03-station.s1234.json",
    )))
    .expect("upstream's dump of the station sentence")
}

/// **One seat's prompt**, the call of its row alone (`prefill_rows` of one row), its row's refusal the answer: `request`'s
/// flow and bounds over `prompt`.
trait PrefillOne {
    fn prefill_one(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        slot: usize,
        prompt: &SpeechPrompt,
        request: &VoxRequest,
    ) -> crate::refusal::AppleResult<()>;
}

impl PrefillOne for VoxEngine {
    fn prefill_one(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        slot: usize,
        prompt: &SpeechPrompt,
        request: &VoxRequest,
    ) -> crate::refusal::AppleResult<()> {
        let request = VoxRequest {
            prompt: prompt.clone(),
            ..request.clone()
        };
        self.prefill_rows(device, arena, &[(slot, &request)])?
            .remove(0)
    }
}

/// **A plan of `seats` seat ids** over a pool that holds every seat's whole window, no budget (the caches grow with use).
fn plan(seats: usize, window: usize) -> SeatPlan {
    SeatPlan {
        seats,
        window,
        pool_blocks: seats * window / 16,
        cache: CacheKind::Half,
        recurrent_state_f32: false,
        budget: None,
        account_cap: 0,
        owner: 0,
    }
}

/// The engine over the release's resident arena, and the arena it reads.
fn engine(device: &MetalDevice, model: &Path, seats: usize) -> (VoxShape, VoxEngine, MetalBuffer) {
    engine_under(device, model, seats, None)
}

/// **The engine as a served load cuts it** (`VoxEngine::of_resident`): the release's resident metadata (its VoxCPM2
/// block and the arena builder's sources), the arena sealed and read in place at a weights span starting at zero, its
/// pool under one budget of `budget` bytes where one is named.
fn engine_under(
    device: &MetalDevice,
    model: &Path,
    seats: usize,
    budget: Option<u64>,
) -> (VoxShape, VoxEngine, MetalBuffer) {
    let mut file = GgufTensors::open(model).expect("the release");
    let shape = VoxShape::of_tensors(&mut file).expect("its shape");
    let hash = ContentHash::new(
        SchemaId::new("voxcpm2-resident-plane", 1).expect("a schema"),
        [0; 32],
    );
    let sources = ResidentArena::plan(file.header().tensors(), file.data_offset(), &hash, |_| {
        Ok(hash.clone())
    })
    .expect("its plan")
    .into_iter()
    .map(|planned| planned.record)
    .collect();
    let metadata = vox_resident_metadata(shape.metadata_block().expect("its block"), hash, sources)
        .expect("its metadata");
    let arena = ResidentArena::of_gguf(&mut file).expect("its arena");
    let mut buffer: MetalBuffer = device
        .allocate(arena.bytes.len())
        .expect("the arena's memory");
    buffer.as_bytes_mut().copy_from_slice(&arena.bytes);
    let started = Instant::now();
    let plan = SeatPlan {
        budget,
        ..plan(seats, shape.max_length)
    };
    let engine = VoxEngine::of_resident(device, &metadata, 0, &buffer, plan).expect("the engine");
    eprintln!("engine built in {:.2} s", started.elapsed().as_secs_f64());
    (shape, engine, buffer)
}

/// A patch's noise, frame-major (the oracle draws it channel-major, upstream's `(latent, frames)`).
fn noise(shape: &VoxShape, seed: u64, patch: u32) -> Vec<f32> {
    let (latent, frames) = (shape.latent_width, shape.patch_frames);
    let mut channel_major = vec![0.0; latent * frames];
    flow::patch_noise(seed, patch, &mut channel_major);
    (0..latent * frames)
        .map(|e| channel_major[(e % latent) * frames + e / latent])
        .collect()
}

fn request(shape: &VoxShape, ids: usize) -> (FlowRequest, VoxRequest) {
    let flow_request = FlowRequest {
        seed: 1234,
        cfg: flow::DEFAULT_CFG,
        steps: flow::DEFAULT_STEPS,
        min_patches: flow::DEFAULT_MIN_PATCHES,
        max_patches: flow::max_patches(ids, shape.max_length as u32),
    };
    let request = VoxRequest {
        // each prefill names its own prompt (`PrefillOne::prefill_one`)
        prompt: SpeechPrompt {
            positions: Vec::new(),
            latents: Vec::new(),
        },
        walk: flow::schedule(flow_request.steps),
        cfg: flow_request.cfg,
        min_patches: flow_request.min_patches,
        max_patches: flow_request.max_patches,
    };
    (flow_request, request)
}

#[test]
#[ignore = "reads the voxcpm2 release and upstream's dump; runs on the Apple GPU"]
fn voxcpm2_follows_the_oracle_on_the_station_sentence() {
    follows_the_oracle(release());
}

#[test]
#[ignore = "reads the voxcpm2 MLX int4 release and upstream's dump; runs on the Apple GPU"]
fn voxcpm2_int4_follows_the_oracle_on_the_station_sentence() {
    follows_the_oracle(&int4());
}

fn follows_the_oracle(model: &Path) {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let (shape, mut engine, arena) = engine(device, model, 4);
    let oracle = Oracle::load(model).expect("the oracle");
    let case = station();
    let ids = case.ids();
    let prompt = SpeechPrompt::build(&ids, &Voice::None, shape.special, shape.patch_values());
    let (flow_request, request) = request(&shape, ids.len());
    let mut seat = oracle
        .prefill(&prompt, &flow_request)
        .expect("the oracle's seat");
    let slot = engine.acquire(device).expect("a seat").expect("a free id");
    let started = Instant::now();
    engine
        .prefill_one(device, &arena, slot, &prompt, &request)
        .expect("the prompt's pass");
    eprintln!(
        "prompt of {} positions in {:.1} ms",
        prompt.positions.len(),
        started.elapsed().as_secs_f64() * 1e3
    );
    let (lm, residual) = engine.hidden_rows(slot).expect("the rows");
    let (lm_error, residual_error) = (
        error(&lm, seat.lm_hidden()),
        error(&residual, seat.residual_hidden()),
    );
    eprintln!("prompt rows: base {lm_error:.2e}, residual {residual_error:.2e}");
    assert!(lm_error < 2e-2 && residual_error < 2e-2);

    let mut gpu_patches = 0_u32;
    let mut oracle_patches = 0_u32;
    let mut oracle_done = false;
    let mut times = Vec::new();
    loop {
        let x = noise(&shape, flow_request.seed, gpu_patches);
        let started = Instant::now();
        let out = engine
            .step(
                device,
                &arena,
                &[VoxRow {
                    seat: slot,
                    noise: &x,
                }],
            )
            .expect("a round")
            .remove(0)
            .expect("the row");
        times.push(started.elapsed().as_secs_f64());
        let reference = if oracle_done {
            None
        } else {
            oracle.step(&mut seat)
        };
        if let Some(reference) = &reference {
            oracle_patches += 1;
            oracle_done = reference.stop;
            let (latent_error, sample_error) = (
                error(&out.latents, &reference.latents),
                error(&out.samples, &reference.samples),
            );
            eprintln!(
                "patch {gpu_patches}: latents {latent_error:.2e}, samples {sample_error:.2e}, stop {:?} against {:?}",
                out.stop_logits, reference.stop_logits
            );
            if gpu_patches == 0 {
                assert!(
                    latent_error < 3e-2 && sample_error < 5e-2,
                    "the first patch"
                );
            }
        }
        gpu_patches += 1;
        if out.stop {
            break;
        }
        assert!(gpu_patches < 200, "the request never stopped");
    }
    while !oracle_done {
        match oracle.step(&mut seat) {
            Some(patch) => {
                oracle_patches += 1;
                oracle_done = patch.stop;
            }
            None => break,
        }
    }
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    eprintln!(
        "{gpu_patches} patches against the oracle's {oracle_patches}; a round {:.1} ms on average, real-time factor {:.3}",
        mean * 1e3,
        mean / 0.16
    );
    assert!(gpu_patches.abs_diff(oracle_patches) <= 2);
}

#[test]
#[ignore = "reads the voxcpm2 release; runs on the Apple GPU"]
fn voxcpm2_a_rows_patch_is_its_own() {
    a_rows_patch_is_its_own(release());
}

#[test]
#[ignore = "reads the voxcpm2 MLX int4 release; runs on the Apple GPU"]
fn voxcpm2_int4_a_rows_patch_is_its_own() {
    a_rows_patch_is_its_own(&int4());
}

fn a_rows_patch_is_its_own(model: &Path) {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let (shape, mut engine, arena) = engine(device, model, 8);
    let ids = station().ids();
    let prompt = SpeechPrompt::build(&ids, &Voice::None, shape.special, shape.patch_values());
    let short = SpeechPrompt::build(
        &ids[..ids.len() / 2],
        &Voice::None,
        shape.special,
        shape.patch_values(),
    );
    let (_, request) = request(&shape, ids.len());
    let request = VoxRequest {
        min_patches: 4,
        ..request
    };
    let alone = engine.acquire(device).expect("a seat").expect("a free id");
    engine
        .prefill_one(device, &arena, alone, &prompt, &request)
        .expect("a prompt");
    let mut solo = Vec::new();
    for patch in 0..3 {
        let x = noise(&shape, 7, patch);
        solo.push(
            engine
                .step(
                    device,
                    &arena,
                    &[VoxRow {
                        seat: alone,
                        noise: &x,
                    }],
                )
                .expect("a round")
                .remove(0)
                .expect("the row"),
        );
    }
    engine.retire(alone).expect("a retire");
    let seats: Vec<usize> = (0..5)
        .map(|_| engine.acquire(device).expect("a seat").expect("a free id"))
        .collect();
    for (index, seat) in seats.iter().enumerate() {
        let which = if index == 2 { &prompt } else { &short };
        engine
            .prefill_one(device, &arena, *seat, which, &request)
            .expect("a prompt");
    }
    for (patch, expected) in solo.iter().enumerate() {
        let noises: Vec<Vec<f32>> = seats
            .iter()
            .enumerate()
            .map(|(index, _)| {
                noise(
                    &shape,
                    if index == 2 { 7 } else { 100 + index as u64 },
                    patch as u32,
                )
            })
            .collect();
        let rows: Vec<VoxRow<'_>> = seats
            .iter()
            .zip(&noises)
            .map(|(seat, x)| VoxRow {
                seat: *seat,
                noise: x,
            })
            .collect();
        let batch = engine.step(device, &arena, &rows).expect("a round");
        let beside = batch[2].as_ref().expect("the row");
        assert!(
            beside
                .samples
                .iter()
                .zip(&expected.samples)
                .all(|(a, b)| a.to_bits() == b.to_bits())
                && beside
                    .latents
                    .iter()
                    .zip(&expected.latents)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            "patch {patch}: the row beside four others is not the row alone"
        );
    }
    // a seat released and prefilled again without `acquire_seat` (the executor's anchor) starts its stream from zero
    // contexts, not the tail of the request it spoke before
    let lent = seats[0];
    engine.release(lent).expect("a release");
    engine
        .prefill_one(device, &arena, lent, &prompt, &request)
        .expect("a prompt on a seat lent again");
    for (patch, expected) in solo.iter().enumerate() {
        let x = noise(&shape, 7, patch as u32);
        let again = engine
            .step(
                device,
                &arena,
                &[VoxRow {
                    seat: lent,
                    noise: &x,
                }],
            )
            .expect("a round")
            .remove(0)
            .expect("the row");
        assert!(
            again
                .samples
                .iter()
                .zip(&expected.samples)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "patch {patch}: a seat lent again speaks the last request's tail"
        );
    }
    // a round of a first patch leaves its seat's LMs' step to the next call (`PendingWalk`): a seat released, or retired,
    // with that step still left drops it, so the same id prefilled again speaks from its own prompt, and a step left
    // behind a prompt prefilled between two calls runs first in the next call, the patch after it the row's own
    let x = noise(&shape, 7, 0);
    let first = |engine: &mut VoxEngine, seat: usize| {
        engine
            .step(device, &arena, &[VoxRow { seat, noise: &x }])
            .expect("a round")
            .remove(0)
            .expect("the row")
    };
    first(&mut engine, lent);
    engine.release(lent).expect("a release with a step left");
    let retired = engine.acquire(device).expect("a seat").expect("a free id");
    engine
        .prefill_one(device, &arena, retired, &short, &request)
        .expect("a prompt");
    first(&mut engine, retired);
    engine.retire(retired).expect("a retire with a step left");
    for seat in [retired, lent] {
        if seat == retired {
            assert_eq!(
                engine.acquire(device).expect("a seat").expect("a free id"),
                retired,
                "the retired id is lent first"
            );
        }
        engine
            .prefill_one(device, &arena, seat, &prompt, &request)
            .expect("a prompt on an id whose step was left");
        let between = engine.acquire(device).expect("a seat").expect("a free id");
        for (patch, expected) in solo.iter().enumerate() {
            let x = noise(&shape, 7, patch as u32);
            let again = engine
                .step(device, &arena, &[VoxRow { seat, noise: &x }])
                .expect("a round")
                .remove(0)
                .expect("the row");
            assert!(
                again
                    .samples
                    .iter()
                    .zip(&expected.samples)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "patch {patch}: an id whose first patch's step was left speaks that step's request"
            );
            if patch == 0 {
                engine
                    .prefill_one(device, &arena, between, &short, &request)
                    .expect("a prompt between two calls");
            }
        }
        engine.retire(between).expect("a retire");
        engine.release(seat).expect("a release");
    }
}

/// **A failed walk loses no seat's step unseen** (the review of `85eba47eb`, its High): seats A and B both speak their
/// first patch, so both LMs' steps are left to the next call, and that call names A alone and its walk fails.
/// - Before the device took the walk, the steps stay pending: B's next patches, in a call without A, are B's alone,
///   bit for bit.
/// - Once the device may have taken it, B's rows are unknown: B's next row is refused, never answered with audio.
///
/// **Mutation caught.** A walk that takes the pending steps and drops them on any failure (B's next patch spoken from
/// rows its step never wrote), or one that keeps them after the device took them (a step run twice).
#[test]
#[ignore = "reads the voxcpm2 release; runs on the Apple GPU"]
fn voxcpm2_a_failed_walk_loses_no_seats_step() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let (shape, mut engine, arena) = engine(device, release(), 4);
    let ids = station().ids();
    let prompt = SpeechPrompt::build(&ids, &Voice::None, shape.special, shape.patch_values());
    let (_, request) = request(&shape, ids.len());
    let request = VoxRequest {
        min_patches: 4,
        ..request
    };
    let speak = |engine: &mut VoxEngine, seat: usize, seed: u64, patch: u32| {
        let x = noise(&shape, seed, patch);
        engine
            .step(device, &arena, &[VoxRow { seat, noise: &x }])
            .map(|mut answers| answers.remove(0))
    };
    // B alone: its first three patches
    let alone = engine.acquire(device).expect("a seat").expect("a free id");
    engine
        .prefill_one(device, &arena, alone, &prompt, &request)
        .expect("a prompt");
    let solo: Vec<Vec<f32>> = (0..3)
        .map(|patch| {
            speak(&mut engine, alone, 7, patch)
                .expect("a round")
                .expect("the row")
                .samples
        })
        .collect();
    engine.retire(alone).expect("a retire");
    for fault in [WalkFault::BeforeCommit, WalkFault::AfterCommit] {
        let a = engine.acquire(device).expect("a seat").expect("a free id");
        let b = engine.acquire(device).expect("a seat").expect("a free id");
        for seat in [a, b] {
            engine
                .prefill_one(device, &arena, seat, &prompt, &request)
                .expect("a prompt");
        }
        let (xa, xb) = (noise(&shape, 100, 0), noise(&shape, 7, 0));
        let first = engine
            .step(
                device,
                &arena,
                &[
                    VoxRow {
                        seat: a,
                        noise: &xa,
                    },
                    VoxRow {
                        seat: b,
                        noise: &xb,
                    },
                ],
            )
            .expect("a round");
        let first_b = first[1].as_ref().expect("B's first patch");
        assert!(
            first_b
                .samples
                .iter()
                .zip(&solo[0])
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "B's first patch beside A"
        );
        engine.fail_next_walk(fault);
        assert!(
            speak(&mut engine, a, 100, 1).is_err(),
            "a call whose walk fails is the call's own failure"
        );
        // the host gives back the seat the failed call named, and B steps on in a call of its own
        engine.retire(a).expect("a retire");
        match fault {
            WalkFault::BeforeCommit => {
                for (patch, expected) in solo.iter().enumerate().skip(1) {
                    let again = speak(&mut engine, b, 7, patch as u32)
                        .expect("a round")
                        .expect("B's row");
                    assert!(
                        again
                            .samples
                            .iter()
                            .zip(expected)
                            .all(|(x, y)| x.to_bits() == y.to_bits()),
                        "patch {patch}: B's step, kept through a walk refused before the device took it, is B's own"
                    );
                }
            }
            WalkFault::AfterCommit => {
                assert!(
                    speak(&mut engine, b, 7, 1).expect("a round").is_err(),
                    "B, whose step the device may have half run, is answered with audio"
                );
                assert_eq!(
                    engine.next_patch(b),
                    None,
                    "a lost seat speaks no next patch"
                );
            }
        }
        engine.retire(b).expect("a retire");
    }
}

/// **A seat prefilled in a packed call is the seat prefilled alone** (ABI 88, check 71's card test): four prompts of
/// other lengths (the station sentence, its first half, a reference voice of three latent patches before a short text,
/// and the station sentence again) prefilled in one call leave each seat's two hidden rows, and its first two patches
/// stepped alone, bit for bit what a call of its row alone leaves; a row whose seat already holds positions is that
/// row's refusal, the row beside it seated.
///
/// **Mutation caught.** A row reading another row's blocks, ids, patches or last row (its causal records, its text or
/// patch offset, its state row), or a packed product whose bits depend on the rows beside it.
#[test]
#[ignore = "reads the voxcpm2 release; runs on the Apple GPU"]
fn voxcpm2_a_packed_prompt_is_each_seats_own() {
    a_packed_prompt_is_each_seats_own(release());
}

#[test]
#[ignore = "reads the voxcpm2 MLX int4 release; runs on the Apple GPU"]
fn voxcpm2_int4_a_packed_prompt_is_each_seats_own() {
    a_packed_prompt_is_each_seats_own(&int4());
}

fn a_packed_prompt_is_each_seats_own(model: &Path) {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let (shape, mut engine, arena) = engine(device, model, 8);
    let ids = station().ids();
    let values = shape.patch_values();
    let reference: Vec<f32> = (0..3 * values)
        .map(|index| ((index * 37 % 101) as f32 - 50.0) * 0.02)
        .collect();
    let prompts = [
        SpeechPrompt::build(&ids, &Voice::None, shape.special, values),
        SpeechPrompt::build(&ids[..ids.len() / 2], &Voice::None, shape.special, values),
        SpeechPrompt::build(
            &ids[..ids.len() / 3],
            &Voice::Reference(reference),
            shape.special,
            values,
        ),
        SpeechPrompt::build(&ids, &Voice::None, shape.special, values),
    ];
    let (_, request) = request(&shape, ids.len());
    let request = VoxRequest {
        min_patches: 4,
        ..request
    };
    type Seated = ((Vec<u32>, Vec<u32>), Vec<Vec<u32>>);
    let bits = |values: &[f32]| {
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    // a seat's hidden rows, then its first two patches' samples stepped alone
    let read = |engine: &mut VoxEngine, seat: usize, index: usize| -> Seated {
        let (lm, residual) = engine.hidden_rows(seat).expect("the rows");
        let patches = (0..2)
            .map(|patch| {
                let x = noise(&shape, 50 + index as u64, patch);
                let answer = engine
                    .step(device, &arena, &[VoxRow { seat, noise: &x }])
                    .expect("a round")
                    .remove(0)
                    .expect("the row");
                bits(&answer.samples)
            })
            .collect();
        ((bits(&lm), bits(&residual)), patches)
    };
    let mut alone = Vec::new();
    for (index, prompt) in prompts.iter().enumerate() {
        let seat = engine.acquire(device).expect("a seat").expect("a free id");
        engine
            .prefill_one(device, &arena, seat, prompt, &request)
            .expect("a prompt alone");
        alone.push(read(&mut engine, seat, index));
        engine.retire(seat).expect("a retire");
    }
    let seats: Vec<usize> = (0..prompts.len())
        .map(|_| engine.acquire(device).expect("a seat").expect("a free id"))
        .collect();
    let requests: Vec<VoxRequest> = prompts
        .iter()
        .map(|prompt| VoxRequest {
            prompt: prompt.clone(),
            ..request.clone()
        })
        .collect();
    let rows: Vec<(usize, &VoxRequest)> = seats.iter().copied().zip(&requests).collect();
    let answers = engine
        .prefill_rows(device, &arena, &rows)
        .expect("the packed call");
    assert!(answers.iter().all(Result::is_ok), "{answers:?}");
    for (index, seat) in seats.iter().enumerate() {
        assert!(
            read(&mut engine, *seat, index) == alone[index],
            "seat {index} prefilled in the packed call is not the seat prefilled alone"
        );
    }
    // a seat holding positions refuses its row; the fresh seat beside it is seated
    let fresh = engine.acquire(device).expect("a seat").expect("a free id");
    let answers = engine
        .prefill_rows(
            device,
            &arena,
            &[(seats[0], &requests[1]), (fresh, &requests[1])],
        )
        .expect("the call");
    assert!(answers[0].is_err() && answers[1].is_ok(), "{answers:?}");
    assert_eq!(read(&mut engine, fresh, 1), alone[1]);
}

#[test]
#[ignore = "reads the voxcpm2 release; runs on the Apple GPU"]
fn voxcpm2_round_time() {
    round_time(release());
}

#[test]
#[ignore = "reads the voxcpm2 MLX int4 release; runs on the Apple GPU"]
fn voxcpm2_int4_round_time() {
    round_time(&int4());
}

fn round_time(model: &Path) {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let (shape, mut engine, arena) = engine(device, model, 16);
    let ids = station().ids();
    let prompt = SpeechPrompt::build(&ids, &Voice::None, shape.special, shape.patch_values());
    let (_, request) = request(&shape, ids.len());
    let request = VoxRequest {
        min_patches: 64,
        max_patches: 64,
        ..request
    };
    for streams in [1_usize, 4, 8, 16] {
        let seats: Vec<usize> = (0..streams)
            .map(|_| engine.acquire(device).expect("a seat").expect("a free id"))
            .collect();
        let started = Instant::now();
        for seat in &seats {
            engine
                .prefill_one(device, &arena, *seat, &prompt, &request)
                .expect("a prompt");
        }
        let prompt_time = started.elapsed().as_secs_f64();
        let mut times = Vec::new();
        for patch in 0..12_u32 {
            let noises: Vec<Vec<f32>> = seats
                .iter()
                .map(|seat| noise(&shape, *seat as u64, patch))
                .collect();
            let rows: Vec<VoxRow<'_>> = seats
                .iter()
                .zip(&noises)
                .map(|(seat, x)| VoxRow {
                    seat: *seat,
                    noise: x,
                })
                .collect();
            let started = Instant::now();
            for row in engine.step(device, &arena, &rows).expect("a round") {
                row.expect("a row");
            }
            times.push(started.elapsed().as_secs_f64());
        }
        let mean = times[2..].iter().sum::<f64>() / (times.len() - 2) as f64;
        eprintln!(
            "{streams} streams: prompts {:.1} ms, a round {:.1} ms (diagnostic), {:.2} s of audio a second, real-time factor {:.3} a stream",
            prompt_time * 1e3,
            mean * 1e3,
            streams as f64 * 0.16 / mean,
            mean / 0.16
        );
        for seat in seats {
            engine.retire(seat).expect("a retire");
        }
    }
}

/// **Where a round spends its device time** (`--diagnostics apple-profile`, diagnostic, never a gate): one and then eight
/// seats speak twelve patches after two warm rounds, and the table of device time by kernel prints after each. Every
/// dispatch is its own command buffer under the instrument, so the sum is not a served time. The instruments are fixed
/// once a process: run it alone.
/// `cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib voxcpm2_round_profile_by_kernel -- --ignored --nocapture`
#[test]
#[ignore = "reads the voxcpm2 release; runs on the Apple GPU"]
fn voxcpm2_round_profile_by_kernel() {
    if let Err(fixed) = crate::diagnostics::set(crate::diagnostics::AppleDiagnostics {
        profile: Some(None),
        ..crate::diagnostics::AppleDiagnostics::default()
    }) {
        eprintln!(
            "SKIPPED voxcpm2_round_profile_by_kernel: run alone: the process's diagnostics are fixed ({fixed})"
        );
        return;
    }
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let (shape, mut engine, arena) = engine(device, release(), 8);
    let ids = station().ids();
    let prompt = SpeechPrompt::build(&ids, &Voice::None, shape.special, shape.patch_values());
    let (_, request) = request(&shape, ids.len());
    let request = VoxRequest {
        min_patches: 64,
        max_patches: 64,
        ..request
    };
    for streams in [1_usize, 8] {
        let seats: Vec<usize> = (0..streams)
            .map(|_| engine.acquire(device).expect("a seat").expect("a free id"))
            .collect();
        for seat in &seats {
            engine
                .prefill_one(device, &arena, *seat, &prompt, &request)
                .expect("a prompt");
        }
        for patch in 0..14_u32 {
            if patch == 2 {
                crate::device::profile_clear();
            }
            let noises: Vec<Vec<f32>> = seats
                .iter()
                .map(|seat| noise(&shape, *seat as u64, patch))
                .collect();
            let rows: Vec<VoxRow<'_>> = seats
                .iter()
                .zip(&noises)
                .map(|(seat, x)| VoxRow {
                    seat: *seat,
                    noise: x,
                })
                .collect();
            for row in engine.step(device, &arena, &rows).expect("a round") {
                row.expect("a row");
            }
        }
        crate::device::profile_report(&format!("VoxCPM2: twelve rounds of {streams} streams"));
        for seat in seats {
            engine.retire(seat).expect("a retire");
        }
    }
}

/// **What each kernel family costs in place** (a diagnostic, never a gate): one and then eight seats speak rounds with
/// one family left out at a time (`device::ABLATED`, its rows wrong, only the time read), the round's wall time the
/// median of ten after two warm ones; the difference to the whole round is the family's cost beside its neighbours.
#[test]
#[ignore = "reads the voxcpm2 release; runs on the Apple GPU"]
fn voxcpm2_round_ablation() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let (shape, mut engine, arena) = engine(device, release(), 8);
    let ids = station().ids();
    let prompt = SpeechPrompt::build(&ids, &Voice::None, shape.special, shape.patch_values());
    let (_, request) = request(&shape, ids.len());
    let request = VoxRequest {
        min_patches: 64,
        max_patches: 64,
        ..request
    };
    let families: &[(&str, &[&str])] = &[
        ("whole", &[]),
        ("decode tile", &["nax_decode_q8step"]),
        ("prompt product", &["nax_q8_step_gemm"]),
        ("add_norm", &["vox_add_norm"]),
        ("attend", &["vox_attend"]),
        ("rope", &["vox_rope"]),
        ("silu_mul", &["vox_silu_mul"]),
        ("tokens", &["vox_tokens"]),
        (
            "VAE",
            &[
                "vox_gemm",
                "vox_depthwise",
                "vox_keep_context",
                "vox_up_gather",
                "vox_last",
                "vox_bias_act",
            ],
        ),
        ("vox_gemm", &["vox_gemm"]),
        ("depthwise", &["vox_depthwise"]),
        ("keep_context", &["vox_keep_context"]),
        ("up_gather", &["vox_up_gather"]),
    ];
    for streams in [1_usize, 8] {
        let mut whole = 0.0;
        for (family, names) in families {
            crate::device::ABLATED.with(|ablated| {
                *ablated.borrow_mut() = names.iter().map(|name| (*name).to_owned()).collect();
            });
            let seats: Vec<usize> = (0..streams)
                .map(|_| engine.acquire(device).expect("a seat").expect("a free id"))
                .collect();
            for seat in &seats {
                engine
                    .prefill_one(device, &arena, *seat, &prompt, &request)
                    .expect("a prompt");
            }
            let mut times = Vec::new();
            for patch in 0..12_u32 {
                let noises: Vec<Vec<f32>> = seats
                    .iter()
                    .map(|seat| noise(&shape, *seat as u64, patch))
                    .collect();
                let rows: Vec<VoxRow<'_>> = seats
                    .iter()
                    .zip(&noises)
                    .map(|(seat, x)| VoxRow {
                        seat: *seat,
                        noise: x,
                    })
                    .collect();
                let started = Instant::now();
                for row in engine.step(device, &arena, &rows).expect("a round") {
                    row.expect("a row");
                }
                if patch >= 2 {
                    times.push(started.elapsed().as_secs_f64() * 1e3);
                }
            }
            times.sort_by(f64::total_cmp);
            let median = times[times.len() / 2];
            if names.is_empty() {
                whole = median;
            }
            eprintln!(
                "VOXABLATION {streams} streams, {family} left out: a round {median:.2} ms, the family in place {:.2} ms",
                whole - median
            );
            for seat in seats {
                engine.retire(seat).expect("a retire");
            }
        }
    }
    crate::device::ABLATED.with(|ablated| ablated.borrow_mut().clear());
}

/// **The guard's diagnostic A/B on the Apple GPU** (ADR-0050 amendment of 2026-12-18, third check, never a gate): rounds
/// of 1, 2, 4, 8 and 16 streams with the DiT's products on the shipped half-operand road and in `f32` over dequantised
/// planes (`VoxEngine::with_f32_dit`), two engines over one arena, alternated three times, each round the median of ten
/// after two warm ones; and the first patch of the station sentence on both against the CPU oracle's dump.
#[test]
#[ignore = "reads the voxcpm2 release; runs on the Apple GPU"]
fn voxcpm2_f32_dit_round_against_the_shipped_round() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let (shape, mut half, arena) = engine(device, release(), 16);
    let (_, mut full, _) = engine(device, release(), 16);
    full.with_f32_dit(device, &arena)
        .expect("the f32 DiT planes");
    let ids = station().ids();
    let prompt = SpeechPrompt::build(&ids, &Voice::None, shape.special, shape.patch_values());
    let (_, request) = request(&shape, ids.len());
    let request = VoxRequest {
        min_patches: 64,
        max_patches: 64,
        ..request
    };
    let mut first = Vec::new();
    for (road, engine) in [("half", &mut half), ("f32", &mut full)] {
        let seat = engine.acquire(device).expect("a seat").expect("a free id");
        engine
            .prefill_one(device, &arena, seat, &prompt, &request)
            .expect("a prompt");
        let x = noise(&shape, seat as u64, 0);
        let patch = engine
            .step(device, &arena, &[VoxRow { seat, noise: &x }])
            .expect("a round")
            .remove(0)
            .expect("the row");
        eprintln!(
            "VOXF32DIT {road}: the first patch's stop logits {:?}",
            patch.stop_logits
        );
        first.push(patch);
        engine.retire(seat).expect("a retire");
    }
    let relative = |a: &[f32], b: &[f32]| {
        let (mut d, mut n) = (0.0_f64, 0.0_f64);
        for (x, y) in a.iter().zip(b) {
            d += f64::from(x - y).powi(2);
            n += f64::from(*y).powi(2);
        }
        (d / n).sqrt()
    };
    eprintln!(
        "VOXF32DIT the first patch, half against f32: latents {:.3e}, samples {:.3e} (relative L2)",
        relative(&first[0].latents, &first[1].latents),
        relative(&first[0].samples, &first[1].samples)
    );
    for pass in 0..3 {
        for streams in [1_usize, 2, 4, 8, 16] {
            for (road, engine) in [("half", &mut half), ("f32", &mut full)] {
                let seats: Vec<usize> = (0..streams)
                    .map(|_| engine.acquire(device).expect("a seat").expect("a free id"))
                    .collect();
                for seat in &seats {
                    engine
                        .prefill_one(device, &arena, *seat, &prompt, &request)
                        .expect("a prompt");
                }
                let mut times = Vec::new();
                for patch in 0..12_u32 {
                    let noises: Vec<Vec<f32>> = seats
                        .iter()
                        .map(|seat| noise(&shape, *seat as u64, patch))
                        .collect();
                    let rows: Vec<VoxRow<'_>> = seats
                        .iter()
                        .zip(&noises)
                        .map(|(seat, x)| VoxRow {
                            seat: *seat,
                            noise: x,
                        })
                        .collect();
                    let started = Instant::now();
                    for row in engine.step(device, &arena, &rows).expect("a round") {
                        row.expect("a row");
                    }
                    if patch >= 2 {
                        times.push(started.elapsed().as_secs_f64() * 1e3);
                    }
                }
                times.sort_by(f64::total_cmp);
                eprintln!(
                    "VOXF32DIT pass {pass} {streams} streams {road}: a round {:.2} ms (diagnostic)",
                    times[times.len() / 2]
                );
                for seat in seats {
                    engine.retire(seat).expect("a retire");
                }
            }
        }
    }
}

#[test]
#[ignore = "reads the voxcpm2 release and upstream's dump; runs on the Apple GPU"]
fn voxcpm2_encodes_a_reference_as_the_oracle() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let (shape, mut engine, arena) = engine(device, release(), 1);
    let oracle = Oracle::load(release()).expect("the oracle");
    // a recording: upstream's patches of the station sentence decoded, every third sample of 48 kHz (16 kHz)
    let case = station();
    let mut vae = oracle.new_decoder_state();
    let mut samples = Vec::new();
    for patch in 0.. {
        let latents = case.floats(&format!("p{patch:04}.patch"));
        if latents.is_empty() {
            break;
        }
        let latents = frame_major(&latents, shape.patch_frames);
        samples.extend(
            oracle
                .decode_patch(&latents, &mut vae)
                .into_iter()
                .step_by(3),
        );
    }
    let unit = shape.reference_patch_samples();
    samples.truncate(samples.len() / unit * unit);
    let expected = oracle.encode_reference(&samples, false);
    let started = Instant::now();
    let latents = engine
        .encode_reference(device, &arena, &samples)
        .expect("the reference's latents");
    let elapsed = started.elapsed().as_secs_f64();
    let again = engine
        .encode_reference(device, &arena, &samples)
        .expect("again");
    let latent_error = error(&latents, &expected);
    eprintln!(
        "{} samples ({:.2} s) to {} latent frames in {:.1} ms; against the oracle {latent_error:.2e}",
        samples.len(),
        samples.len() as f64 / 16_000.0,
        latents.len() / shape.latent_width,
        elapsed * 1e3
    );
    assert_eq!(latents.len(), expected.len());
    assert!(latent_error < 1e-3, "the encoder's latents");
    assert!(
        latents
            .iter()
            .zip(&again)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "a function of the samples"
    );
    // **a window is a window**: the reference in windows of one and four patches, each convolution's context carried
    // from the window before, is the load's windows' bits
    for window in [1, 4] {
        let windowed = engine
            .encode_reference_in(device, &arena, &samples, window)
            .expect("the reference in windows");
        assert!(
            windowed
                .iter()
                .zip(&latents)
                .all(|(a, b)| a.to_bits() == b.to_bits())
                && windowed.len() == latents.len(),
            "windows of {window} patches"
        );
    }
    eprintln!(
        "{} patches in windows of 1, 4 and {} patches: bit for bit",
        samples.len() / unit,
        tenta_voxcpm2::served::REFERENCE_WINDOW_PATCHES
    );
}

/// **A short pool waits, then serves** (ADR-0071 §4, `OneBudget(P)`): under a budget that holds one seat's stream state
/// record and promise but not a second's, the second prefill is the ordinary `BUSY` with nothing held, and the same
/// prefill passes once the first seat retires.
#[test]
#[ignore = "reads the voxcpm2 release and upstream's dump; runs on the Apple GPU"]
fn voxcpm2_a_short_pool_waits_then_serves() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let case = station();
    let ids = case.ids();
    // the bytes of one seat: its record, and its promise's blocks over both LMs' layers
    let (shape, probe, _) = engine(device, release(), 1);
    let record = probe.seat_record_bytes();
    drop(probe);
    let prompt = SpeechPrompt::build(&ids, &Voice::None, shape.special, shape.patch_values());
    let (_, request) = request(&shape, ids.len());
    let positions = tenta_pool_runtime::speech_seats::speech_promise(
        prompt.positions.len(),
        0,
        request.max_patches as usize,
    );
    let layers = shape.base_lm.layers + shape.residual_lm.layers;
    let block = (2 * layers * 16 * shape.base_lm.kv_heads * shape.base_lm.head_dim * 2) as u64;
    let one_seat = record + positions.div_ceil(16) as u64 * block;
    let budget = one_seat + one_seat / 2;
    eprintln!(
        "a seat: record {record} B, {positions} positions promised, {one_seat} B; budget {budget} B"
    );
    // over a sealed arena, read in place as a served load reads it
    let (_, mut engine, arena) = engine_under(device, release(), 2, Some(budget));
    let arena = &arena;
    let first = engine.acquire(device).expect("a seat").expect("a free id");
    let second = engine.acquire(device).expect("a seat").expect("a free id");
    engine
        .prefill_one(device, arena, first, &prompt, &request)
        .expect("the first prompt");
    let refusal = engine
        .prefill_one(device, arena, second, &prompt, &request)
        .expect_err("a second seat past the budget");
    eprintln!("the second prompt: {refusal}");
    assert_eq!(
        refusal.status(),
        tenta_device::plugin::status::Status::BUSY,
        "a short pool is the ordinary BUSY"
    );
    let x = noise(&shape, 7, 0);
    let first_patch = engine
        .step(
            device,
            arena,
            &[VoxRow {
                seat: first,
                noise: &x,
            }],
        )
        .expect("a round")
        .remove(0)
        .expect("the first seat's row");
    engine.retire(first).expect("a retire");
    engine
        .prefill_one(device, arena, second, &prompt, &request)
        .expect("the second prompt once the first seat retired");
    let second_patch = engine
        .step(
            device,
            arena,
            &[VoxRow {
                seat: second,
                noise: &x,
            }],
        )
        .expect("a round")
        .remove(0)
        .expect("the second seat's row");
    assert_eq!(
        first_patch.samples, second_patch.samples,
        "the same prompt and noise in another slot, the same bits"
    );
}

/// **A reference past one pass of the local encoder** (the review of the series, its first High): a prompt of 500
/// reference patches, past the 409 one encoder pass of 2,048 rows holds, is taken, its patches encoded in chunks; the
/// same latents stored in reverse, each audio position naming its patch's new place (so most patches fall in the other
/// chunk), leave the seat the same bits: its first patch's samples and stop logits.
#[test]
#[ignore = "reads the voxcpm2 release; runs on the Apple GPU"]
fn voxcpm2_a_long_reference_encodes_in_chunks_bit_for_bit() {
    use tenta_tts::voxcpm2::layout::Position;
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let (shape, mut engine, arena) = engine(device, release(), 2);
    let ids = station().ids();
    let values = shape.patch_values();
    const PATCHES: usize = 500;
    let mut latents = vec![0.0_f32; PATCHES * values];
    for (patch, values) in latents.chunks_exact_mut(values).enumerate() {
        flow::patch_noise(77, patch as u32, values);
    }
    let in_order = SpeechPrompt::build(&ids, &Voice::Reference(latents), shape.special, values);
    assert!(in_order.positions.len() <= tenta_tts::voxcpm2::MOST_PROMPT);
    let reversed = SpeechPrompt {
        positions: in_order
            .positions
            .iter()
            .map(|position| match position {
                Position::Audio(patch) => Position::Audio((PATCHES - 1) as u32 - patch),
                other => *other,
            })
            .collect(),
        latents: in_order
            .latents
            .chunks_exact(values)
            .rev()
            .flatten()
            .copied()
            .collect(),
    };
    let (_, request) = request(&shape, ids.len());
    let request = VoxRequest {
        min_patches: 1,
        max_patches: 8,
        ..request
    };
    let x = noise(&shape, 5, 0);
    let mut answers = Vec::new();
    for prompt in [&in_order, &reversed] {
        let seat = engine.acquire(device).expect("a seat").expect("a free id");
        engine
            .prefill_one(device, &arena, seat, prompt, &request)
            .expect("a prompt of 500 reference patches");
        let patch = engine
            .step(device, &arena, &[VoxRow { seat, noise: &x }])
            .expect("a round")
            .remove(0)
            .expect("the row");
        engine.retire(seat).expect("a retire");
        answers.push(patch);
    }
    assert!(answers[0].samples.iter().all(|value| value.is_finite()));
    assert_eq!(
        answers[0].samples, answers[1].samples,
        "the same embeddings, the same bits"
    );
    assert_eq!(answers[0].stop_logits, answers[1].stop_logits);
}

/// **The stream state buffer is held as long as it stands** (the review of the series, its second High): under a budget,
/// four seats prefilled grow the buffer to four records, of which the budget holds the three past the one the working
/// set prices; retiring every seat gives none of them back (the buffer keeps them), and the seats taken again hold no
/// more.
#[test]
#[ignore = "reads the voxcpm2 release; runs on the Apple GPU"]
fn voxcpm2_the_state_buffer_is_held_as_long_as_it_stands() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let (shape, mut engine, arena) = engine_under(device, release(), 4, Some(4 << 30));
    let ids = station().ids();
    let prompt = SpeechPrompt::build(&ids, &Voice::None, shape.special, shape.patch_values());
    let (_, request) = request(&shape, ids.len());
    let record = engine.seat_record_bytes();
    assert_eq!(
        engine.state_held(),
        (1, Some(0)),
        "the load holds one record, priced"
    );
    let mut held = None;
    for round in 0..2 {
        let seats: Vec<usize> = (0..4)
            .map(|_| engine.acquire(device).expect("a seat").expect("a free id"))
            .collect();
        for seat in &seats {
            engine
                .prefill_one(device, &arena, *seat, &prompt, &request)
                .expect("a prompt");
        }
        let (records, budget) = engine.state_held();
        assert_eq!(records, 4);
        let budget = budget.expect("a budget");
        assert!(
            budget >= 3 * record,
            "the growth is held: {budget} of {record} B a record"
        );
        for seat in seats {
            engine.retire(seat).expect("a retire");
        }
        assert_eq!(
            engine.state_held(),
            (4, Some(budget)),
            "round {round}: nothing given back"
        );
        if let Some(before) = held {
            assert_eq!(budget, before, "the seats taken again hold no more");
        }
        held = Some(budget);
    }
}
