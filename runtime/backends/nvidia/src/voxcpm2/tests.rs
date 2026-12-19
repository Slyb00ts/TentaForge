// =============================================================================
// File: tests.rs
// Description: VoxCPM2 on the card held to upstream's own run (the Spark's cuda-sm121 float32 dump) and to the CPU
//              oracle (`tenta-voxcpm2`), every product's tiles to the same bits, and every seat's bits alone against a
//              batch.
// Example: cargo test --release -p tenta-backend-nvidia --lib voxcpm2 -- --ignored --nocapture --test-threads 1
// =============================================================================

use std::path::Path;
use std::sync::Arc;

use super::*;
use crate::driver::{Driver, StreamKind};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::vox_resident_metadata;
use tenta_model_formats::GgufMetadata;
use tenta_tts::voxcpm2::flow;
use tenta_tts::voxcpm2::layout::{Position, SpeechPrompt, Voice};
use tenta_voxcpm2::oracle::{FlowRequest, Oracle};
use tenta_voxcpm2::reference::{ReferenceCase, error};
use tenta_voxcpm2::resident::ResidentArena;
use tenta_voxcpm2::served::frame_major as frame_major_of;
use tenta_voxcpm2::weights::GgufTensors;

const RELEASE: &str = "voxcpm2/voxcpm2-q8_0.gguf";
/// The `Q4_K` release (ADR-0071 amendment of 2026-12-18).
const Q4K_RELEASE: &str = "voxcpm2/voxcpm2-q4_k.gguf";
const STATION: &str = "voxcpm2/reference/cuda-sm121-float32/text.pl03-station.s1234.json";

/// The card, the model, the oracle and the station sentence's dump.
struct Bench {
    model: VoxModel,
    oracle: Oracle,
    case: ReferenceCase,
    stream: Stream,
}

fn open_card() -> (Arc<Card>, Target) {
    let card: Arc<Card> = Driver::load().expect("the driver").open(0).expect("card 0");
    let target = crate::engine::target_of(&card).expect("a target");
    (card, target)
}

fn bench() -> Bench {
    bench_of(RELEASE)
}

/// The bench over `release` (a file of the test models' cache).
fn bench_of(release: &str) -> Bench {
    let path = tenta_test_models::cached(release);
    let oracle = Oracle::load(Path::new(&path)).expect("the release");
    let case = ReferenceCase::read(Path::new(&tenta_test_models::path(STATION))).expect("the dump");
    let mut file = GgufTensors::open(Path::new(&path)).expect("the release");
    let hash = ContentHash::new(
        SchemaId::new("voxcpm2-resident-plane", 1).expect("a schema"),
        [0; 32],
    );
    let planned = ResidentArena::plan(file.header().tensors(), file.data_offset(), &hash, |_| {
        Ok(hash.clone())
    })
    .expect("the plan");
    let sources: Vec<_> = planned.into_iter().map(|p| p.record).collect();
    let arena = ResidentArena::of_gguf(&mut file).expect("the arena");
    let block = oracle.shape.metadata_block().expect("the block");
    let metadata = vox_resident_metadata(block, hash, sources).expect("the metadata");
    let (card, target) = open_card();
    let model = VoxModel::load(&card, target, &metadata, &arena.bytes).expect("the model");
    let stream = card
        .create_stream(StreamKind::blocking())
        .expect("a stream");
    Bench {
        model,
        oracle,
        case,
        stream,
    }
}

/// The text prompt's positions (upstream's layout of the text mode) as token ids.
fn prompt_ids(oracle: &Oracle, ids: &[u32]) -> Vec<u32> {
    let shape = &oracle.shape;
    SpeechPrompt::build(ids, &Voice::None, shape.special, shape.patch_values())
        .positions
        .iter()
        .map(|p| match p {
            Position::Text(id) => *id,
            Position::Audio(_) => panic!("a text prompt"),
        })
        .collect()
}

fn read_at(buffer: &DeviceBuffer, offset_floats: usize, floats: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; floats * 4];
    buffer
        .view(offset_floats * 4, floats * 4)
        .expect("a view")
        .read(&mut bytes)
        .expect("the read");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn write_at(buffer: &DeviceBuffer, offset_floats: usize, values: &[f32]) {
    buffer
        .view(offset_floats * 4, values.len() * 4)
        .expect("a view")
        .write(&floats_bytes(values))
        .expect("the write");
}

/// Channel-major `[latent][frames]` to the card's frame-major `[frames][latent]` (the shared mapping), and back.
fn frame_major(values: &[f32], latent: usize, frames: usize) -> Vec<f32> {
    frame_major_of(values, latent, frames).expect("a patch's values")
}

fn channel_major(values: &[f32], latent: usize, frames: usize) -> Vec<f32> {
    (0..latent * frames)
        .map(|e| values[(e % frames) * latent + e / frames])
        .collect()
}

/// A seat of the card: its blocks from `first` (the pool's table is the identity), its next position.
struct CardSeat {
    first: u32,
    position: u32,
}

/// Prefills the text prompt `prompts[s]` into seat `s` (its blocks and its record `s`).
fn prefill_all(
    bench: &Bench,
    pool: &CachePool,
    (scratch, states): (&VoxScratch, &SeatStates),
    prompts: &[Vec<u32>],
    blocks_a_seat: u32,
) -> Vec<CardSeat> {
    prompts
        .iter()
        .enumerate()
        .map(|(index, ids)| {
            let positions: Vec<Position> = ids.iter().map(|id| Position::Text(*id)).collect();
            prefill_seat(
                bench,
                pool,
                (scratch, states),
                (&positions, &[]),
                (index, index),
                blocks_a_seat,
            )
        })
        .collect()
}

/// Prefills a prompt's positions and latent patches into seat `index` (its blocks from `index × blocks_a_seat`) and
/// its record `slot`.
fn prefill_seat(
    bench: &Bench,
    pool: &CachePool,
    (scratch, states): (&VoxScratch, &SeatStates),
    (positions, latents): (&[Position], &[f32]),
    (index, slot): (usize, usize),
    blocks_a_seat: u32,
) -> CardSeat {
    let model = &bench.model;
    let first = index as u32 * blocks_a_seat;
    let rows: Vec<(u32, u32, u32, u32)> = (0..positions.len() as u32)
        .map(|i| (i, first * vk::CACHE_BLOCK + i, first, i + 1))
        .collect();
    let pass = model.prompt_pass_rows(&rows).expect("rows");
    let prompt = model
        .prompt_rows(positions, latents)
        .expect("the prompt's rows");
    model
        .prefill(
            &bench.stream,
            scratch,
            (
                states,
                &[PromptEnd {
                    row: positions.len() - 1,
                    record: slot,
                    patch: match positions.last() {
                        Some(Position::Audio(patch)) => Some(*patch),
                        _ => None,
                    },
                }],
            ),
            &prompt,
            &pass,
            pool,
        )
        .expect("the prompt");
    bench.stream.synchronize().expect("the prompt");
    CardSeat {
        first,
        position: positions.len() as u32,
    }
}

/// The part `at` (`width` floats) of record `slot`.
fn record_read(
    model: &VoxModel,
    states: &SeatStates,
    slot: usize,
    at: usize,
    width: usize,
) -> Vec<f32> {
    read_at(
        &states.buffer,
        slot * model.state_parts().floats + at,
        width,
    )
}

fn record_write(model: &VoxModel, states: &SeatStates, slot: usize, at: usize, values: &[f32]) {
    write_at(
        &states.buffer,
        slot * model.state_parts().floats + at,
        values,
    );
}

fn pool_for(model: &VoxModel, seats: usize, blocks_a_seat: usize) -> CachePool {
    let blocks = seats * blocks_a_seat;
    let pool = model.cache_pool(blocks, blocks, false).expect("a pool");
    pool.table
        .write(&words_bytes(&(0..blocks as u32).collect::<Vec<_>>()))
        .expect("the table");
    pool
}

/// The rows of the seats' next LM step, the seats moved on.
fn step_rows(model: &VoxModel, seats: &mut [CardSeat]) -> PassRows {
    let rows: Vec<(u32, u32, u32, u32)> = seats
        .iter_mut()
        .map(|seat| {
            let p = seat.position;
            seat.position += 1;
            (p, seat.first * vk::CACHE_BLOCK + p, seat.first, p + 1)
        })
        .collect();
    model.pass_rows(&rows).expect("rows")
}

fn request_of(case: &ReferenceCase) -> FlowRequest {
    FlowRequest {
        seed: case.seed,
        cfg: flow::DEFAULT_CFG,
        steps: flow::DEFAULT_STEPS,
        min_patches: flow::DEFAULT_MIN_PATCHES,
        max_patches: flow::max_patches(case.ids().len(), 2000),
    }
}

/// **Both LMs over the prompt, then a step a patch fed upstream's own patch embeddings**, held to upstream's states
/// (each patch's conditioning `lm_hidden` after FSQ and `res_hidden`).
#[test]
#[ignore = "a card test: reads the voxcpm2 release and upstream's dump from the test models' directory"]
fn both_lms_follow_upstream_on_the_station_sentence() {
    let bench = bench();
    let (model, case, stream) = (&bench.model, &bench.case, &bench.stream);
    let (width, parts) = (model.shape.base_lm.width, model.state_parts());
    let ids = prompt_ids(&bench.oracle, &case.ids());
    let pool = pool_for(model, 1, 64);
    let scratch = model.scratch(ids.len(), 1).expect("scratch");
    let states = model.seat_states(1).expect("the records");
    let mut seats = prefill_all(
        &bench,
        &pool,
        (&scratch, &states),
        std::slice::from_ref(&ids),
        64,
    );
    let lm = record_read(model, &states, 0, parts.lm, width);
    let res = record_read(model, &states, 0, parts.residual, width);
    let (lm_up, res_up) = (
        case.floats("prompt.lm_hidden"),
        case.floats("prompt.res_hidden"),
    );
    let shape = &bench.oracle.shape;
    let prompt = SpeechPrompt::build(
        &case.ids(),
        &Voice::None,
        shape.special,
        shape.patch_values(),
    );
    let seat = bench
        .oracle
        .prefill(&prompt, &request_of(case))
        .expect("a seat");
    eprintln!(
        "prompt against upstream: lm {:.3e}, residual {:.3e}; against the oracle: lm {:.3e}, residual {:.3e}",
        error(&lm, &lm_up),
        error(&res, &res_up),
        error(&lm, seat.lm_hidden()),
        error(&res, seat.residual_hidden())
    );
    assert!(error(&lm, &lm_up) < 2e-2 && error(&res, &res_up) < 2e-2);
    for p in 0..30 {
        let embed = case.floats(&format!("p{p:04}.locenc_lm"));
        let next = format!("p{:04}", p + 1);
        if embed.is_empty() || case.floats(&format!("{next}.lm_hidden")).is_empty() {
            break;
        }
        write_at(&scratch.embed, 0, &embed);
        let rows = step_rows(model, &mut seats);
        model
            .step_lms(stream, &scratch, &rows, &pool)
            .expect("the step");
        stream.synchronize().expect("the step");
        let (lm, res) = (
            read_at(&scratch.lm_hidden, 0, width),
            read_at(&scratch.res_hidden, 0, width),
        );
        let errs = (
            error(&lm, &case.floats(&format!("{next}.lm_hidden"))),
            error(&res, &case.floats(&format!("{next}.res_hidden"))),
        );
        eprintln!("{next}: lm {:.3e}, residual {:.3e}", errs.0, errs.1);
        assert!(errs.0 < 6e-2 && errs.1 < 3e-2, "{next}");
    }
}

/// **A cache pool past the cache's 32-bit element indices is refused at its cut** (`cache_blocks_fit`): two key heads'
/// layer holds 2^20 blocks of 16 positions by 128, its last element 2^32 - 1, and one block more is refused by name.
#[test]
fn a_cache_layer_past_32_bit_indices_is_refused() {
    assert!(cache_blocks_fit(1 << 20, 2).is_ok());
    let refused = cache_blocks_fit((1 << 20) + 1, 2).expect_err("past 32 bits");
    assert!(
        format!("{refused}").contains("passes 32 bits past 1048576 blocks"),
        "{refused}"
    );
    assert!(cache_blocks_fit(1 << 21, 1).is_ok());
    assert!(cache_blocks_fit((1 << 21) + 1, 1).is_err());
}

/// **The first patches of the station sentence** on the card: each patch's flow from the noise against upstream's
/// own patch and stop logits, then the card's walk back (LocEnc, both LMs) from upstream's patch against upstream's
/// next states; each patch is conditioned on upstream's states, so each is held alone.
#[test]
#[ignore = "a card test: reads the voxcpm2 release and upstream's dump from the test models' directory"]
fn the_first_patches_follow_upstream() {
    let bench = bench();
    let (model, case, stream) = (&bench.model, &bench.case, &bench.stream);
    let d = &model.shape;
    let (width, latent, frames, local) =
        (d.base_lm.width, d.latent_width, d.patch_frames, d.dit.width);
    let parts = model.state_parts();
    let ids = prompt_ids(&bench.oracle, &case.ids());
    let pool = pool_for(model, 1, 64);
    let scratch = model.scratch(ids.len(), 1).expect("scratch");
    let vae = model.vae_scratch(1).expect("the decoder");
    let states = model.seat_states(1).expect("the records");
    let slots = model.slots(&states, &[0]).expect("the slots");
    let mut seats = prefill_all(
        &bench,
        &pool,
        (&scratch, &states),
        std::slice::from_ref(&ids),
        64,
    );
    let schedule = model
        .schedule_rows(
            stream,
            &scratch,
            &flow::schedule(flow::DEFAULT_STEPS),
            model.time_rows().expect("the time rows"),
        )
        .expect("the schedule");
    write_at(&scratch.cfg, 0, &[flow::DEFAULT_CFG]);
    for p in 0..4u32 {
        let name = |part: &str| format!("p{p:04}.{part}");
        let mut noise = vec![0.0f32; latent * frames];
        flow::patch_noise(case.seed, p, &mut noise);
        let dumped = case.floats(&name("noise"));
        if !dumped.is_empty() {
            eprintln!(
                "{}: against upstream's {:.3e}",
                name("noise"),
                error(&noise, &dumped)
            );
        }
        if p > 0 {
            let previous = frame_major(
                &case.floats(&format!("p{:04}.patch", p - 1)),
                latent,
                frames,
            );
            record_write(model, &states, 0, parts.previous, &previous);
        }
        write_at(&scratch.noise, 0, &frame_major(&noise, latent, frames));
        model
            .patch(stream, (&scratch, &vae), &states, &slots, &schedule)
            .expect("the patch");
        stream.synchronize().expect("the patch");
        let mut mu = read_at(&scratch.mu_a, 0, local);
        mu.extend(read_at(&scratch.mu_b, 0, local));
        let patch = channel_major(&read_at(&scratch.flow, 0, latent * frames), latent, frames);
        let logits = read_at(&scratch.logits, 0, 2);
        let (mu_err, patch_err) = (
            error(&mu, &case.floats(&name("mu"))),
            error(&patch, &case.floats(&name("patch"))),
        );
        eprintln!(
            "{}: mu {mu_err:.3e}, patch {patch_err:.3e}, stop {logits:?} against {:?}",
            name("patch"),
            case.floats(&name("stop_logit"))
        );
        assert!(mu_err < 3e-2 && patch_err < 6e-2, "{}", name("patch"));
        record_write(
            model,
            &states,
            0,
            parts.previous,
            &frame_major(&case.floats(&name("patch")), latent, frames),
        );
        let rows = step_rows(model, &mut seats);
        model
            .walk(stream, &scratch, &states, &slots, &rows, &pool)
            .expect("the walk");
        stream.synchronize().expect("the walk");
        let embed = read_at(&scratch.embed, 0, width);
        let next = format!("p{:04}", p + 1);
        let (lm, res) = (
            record_read(model, &states, 0, parts.lm, width),
            record_read(model, &states, 0, parts.residual, width),
        );
        let embed_err = error(&embed, &case.floats(&name("locenc_lm")));
        eprintln!(
            "{}: locenc_lm {embed_err:.3e}; {next}: lm {:.3e}, residual {:.3e}",
            name("patch"),
            error(&lm, &case.floats(&format!("{next}.lm_hidden"))),
            error(&res, &case.floats(&format!("{next}.res_hidden")))
        );
        assert!(embed_err < 3e-2, "{}", name("locenc_lm"));
        record_write(
            model,
            &states,
            0,
            parts.lm,
            &case.floats(&format!("{next}.lm_hidden")),
        );
        record_write(
            model,
            &states,
            0,
            parts.residual,
            &case.floats(&format!("{next}.res_hidden")),
        );
    }
}

/// **The guard of ADR-0071 §6 on the station sentence**: the card's own walk (its prompt, then patch after patch from
/// its own states) against the CPU oracle's from the same prompt and noise, the prompt's rows within 2e-2, each of the
/// first patches' latents within 3e-2 and samples within 5e-2.
#[test]
#[ignore = "a card test: reads the voxcpm2 release and upstream's dump from the test models' directory"]
fn the_guard_holds_against_the_oracle() {
    guard_holds(RELEASE);
}

/// **The guard holds on the `Q4_K` release** against the oracle over the same file, within the Q8 release's bounds.
#[test]
#[ignore = "a card test: reads the voxcpm2 Q4_K release and upstream's dump from the test models' directory"]
fn the_guard_holds_against_the_oracle_on_the_q4k_release() {
    guard_holds(Q4K_RELEASE);
}

fn guard_holds(release: &str) {
    let bench = bench_of(release);
    let (model, case, stream) = (&bench.model, &bench.case, &bench.stream);
    let d = &model.shape;
    let (width, latent, frames, parts) = (
        d.base_lm.width,
        d.latent_width,
        d.patch_frames,
        model.state_parts(),
    );
    let ids = prompt_ids(&bench.oracle, &case.ids());
    let pool = pool_for(model, 1, 64);
    let scratch = model.scratch(ids.len(), 1).expect("scratch");
    let vae = model.vae_scratch(1).expect("the decoder");
    let states = model.seat_states(1).expect("the records");
    let slots = model.slots(&states, &[0]).expect("the slots");
    let mut seats = prefill_all(
        &bench,
        &pool,
        (&scratch, &states),
        std::slice::from_ref(&ids),
        64,
    );
    let shape = &bench.oracle.shape;
    let prompt = SpeechPrompt::build(
        &case.ids(),
        &Voice::None,
        shape.special,
        shape.patch_values(),
    );
    let mut seat = bench
        .oracle
        .prefill(&prompt, &request_of(case))
        .expect("a seat");
    let (lm, res) = (
        record_read(model, &states, 0, parts.lm, width),
        record_read(model, &states, 0, parts.residual, width),
    );
    let prompt_err = error(&lm, seat.lm_hidden()).max(error(&res, seat.residual_hidden()));
    eprintln!(
        "prompt rows against the oracle: lm {:.3e}, residual {:.3e}",
        error(&lm, seat.lm_hidden()),
        error(&res, seat.residual_hidden())
    );
    assert!(prompt_err < 2e-2);
    let schedule = model
        .schedule_rows(
            stream,
            &scratch,
            &flow::schedule(flow::DEFAULT_STEPS),
            model.time_rows().expect("the time rows"),
        )
        .expect("the schedule");
    write_at(&scratch.cfg, 0, &[flow::DEFAULT_CFG]);
    for p in 0..3u32 {
        let mut noise = vec![0.0f32; latent * frames];
        flow::patch_noise(case.seed, p, &mut noise);
        write_at(&scratch.noise, 0, &frame_major(&noise, latent, frames));
        model
            .patch(stream, (&scratch, &vae), &states, &slots, &schedule)
            .expect("the patch");
        stream.synchronize().expect("the patch");
        let latents = read_at(&scratch.flow, 0, latent * frames);
        let samples = read_at(&vae.samples, 0, frames * d.vae.samples_per_frame());
        let logits = read_at(&scratch.logits, 0, 2);
        let out = bench.oracle.step(&mut seat).expect("the oracle's patch");
        let (latent_err, sample_err) =
            (error(&latents, &out.latents), error(&samples, &out.samples));
        eprintln!(
            "p{p:04}: latents {latent_err:.3e}, samples {sample_err:.3e}, stop {logits:?} against {:?}",
            out.stop_logits
        );
        assert!(latent_err < 3e-2 && sample_err < 5e-2, "p{p:04}");
        let rows = step_rows(model, &mut seats);
        model
            .walk(stream, &scratch, &states, &slots, &rows, &pool)
            .expect("the walk");
        stream.synchronize().expect("the walk");
    }
}

/// **A prompt with audio positions follows the oracle**: the station sentence after a reference of three patches and
/// before a continuation of three (the oracle's own first six patches), both LMs' rows, the previous patch and the
/// next patch's latents and samples within the guard's bounds. The continuation's last row is FSQ's, and the half road
/// may round one of its codes otherwise than the oracle (one of 512 measured, 2 against 1: the rows 8.5e-3 apart where
/// a reference alone leaves them 4.3e-4), which every later patch inherits: only the first is held.
#[test]
#[ignore = "a card test: reads the voxcpm2 release and upstream's dump from the test models' directory"]
fn a_prompt_with_audio_follows_the_oracle() {
    let bench = bench();
    let (model, case, stream) = (&bench.model, &bench.case, &bench.stream);
    let d = &model.shape;
    let (width, latent, frames, patch) = (
        d.base_lm.width,
        d.latent_width,
        d.patch_frames,
        d.patch_values(),
    );
    let shape = &bench.oracle.shape;
    let text = SpeechPrompt::build(&case.ids(), &Voice::None, shape.special, patch);
    let mut source = bench
        .oracle
        .prefill(&text, &request_of(case))
        .expect("a seat");
    let made: Vec<f32> = (0..6)
        .flat_map(|_| bench.oracle.step(&mut source).expect("a patch").latents)
        .collect();
    let voice = Voice::Both {
        reference: made[..3 * patch].to_vec(),
        prompt: made[3 * patch..].to_vec(),
    };
    let prompt = SpeechPrompt::build(&case.ids(), &voice, shape.special, patch);
    let audio = prompt
        .positions
        .iter()
        .filter(|p| matches!(p, Position::Audio(_)))
        .count();
    assert_eq!(audio, 6);
    assert!(matches!(prompt.positions.last(), Some(Position::Audio(_))));
    let pool = pool_for(model, 1, 64);
    let scratch = model
        .scratch(prompt.positions.len().max(d.encoder_segment() * 6), 1)
        .expect("scratch");
    let vae = model.vae_scratch(1).expect("the decoder");
    let states = model.seat_states(1).expect("the records");
    let slots = model.slots(&states, &[0]).expect("the slots");
    prefill_seat(
        &bench,
        &pool,
        (&scratch, &states),
        (&prompt.positions, &prompt.latents),
        (0, 0),
        64,
    );
    let mut seat = bench
        .oracle
        .prefill(&prompt, &request_of(case))
        .expect("a seat");
    let parts = model.state_parts();
    let (lm, res) = (
        record_read(model, &states, 0, parts.lm, width),
        record_read(model, &states, 0, parts.residual, width),
    );
    let previous = record_read(model, &states, 0, parts.previous, patch);
    let (lm_err, res_err) = (
        error(&lm, seat.lm_hidden()),
        error(&res, seat.residual_hidden()),
    );
    eprintln!(
        "{} positions, {audio} audio: lm {lm_err:.3e}, residual {res_err:.3e}",
        prompt.positions.len()
    );
    assert!(lm_err < 2e-2 && res_err < 2e-2);
    assert_eq!(
        previous,
        prompt.previous_patch(patch),
        "the previous patch is the last position's"
    );
    let schedule = model
        .schedule_rows(
            stream,
            &scratch,
            &flow::schedule(flow::DEFAULT_STEPS),
            model.time_rows().expect("the time rows"),
        )
        .expect("the schedule");
    write_at(&scratch.cfg, 0, &[flow::DEFAULT_CFG]);
    let mut noise = vec![0.0f32; latent * frames];
    flow::patch_noise(case.seed, 0, &mut noise);
    write_at(&scratch.noise, 0, &frame_major(&noise, latent, frames));
    model
        .patch(stream, (&scratch, &vae), &states, &slots, &schedule)
        .expect("the patch");
    stream.synchronize().expect("the patch");
    let latents = read_at(&scratch.flow, 0, patch);
    let samples = read_at(&vae.samples, 0, frames * d.vae.samples_per_frame());
    let out = bench.oracle.step(&mut seat).expect("the oracle's patch");
    let (latent_err, sample_err) = (error(&latents, &out.latents), error(&samples, &out.samples));
    eprintln!("p0000: latents {latent_err:.3e}, samples {sample_err:.3e}");
    assert!(latent_err < 3e-2 && sample_err < 5e-2);
}

/// **A seat's patches are its own alone and in a round of any size**: the station sentence in seat 0 alone and beside
/// other seats (shorter prompts, other seeds and CFG weights), three patches each, every latent, stop logit and LM
/// state bit for bit.
#[test]
#[ignore = "a card test: reads the voxcpm2 release and upstream's dump from the test models' directory"]
fn a_seats_patches_are_the_same_alone_and_in_any_round() {
    patches_alone_as_in_any_round(RELEASE);
}

/// **A seat's patches on the `Q4_K` release are the same alone and in any round**, bit for bit.
#[test]
#[ignore = "a card test: reads the voxcpm2 Q4_K release and upstream's dump from the test models' directory"]
fn a_seats_patches_are_the_same_alone_and_in_any_round_on_the_q4k_release() {
    patches_alone_as_in_any_round(Q4K_RELEASE);
}

fn patches_alone_as_in_any_round(release: &str) {
    let bench = bench_of(release);
    let (model, case, stream) = (&bench.model, &bench.case, &bench.stream);
    let d = &model.shape;
    let (width, latent, frames, parts) = (
        d.base_lm.width,
        d.latent_width,
        d.patch_frames,
        model.state_parts(),
    );
    let station = prompt_ids(&bench.oracle, &case.ids());
    let steps = flow::schedule(flow::DEFAULT_STEPS);
    // seat q at round row `count - 1 - q` and record `(q + 1) % count`
    let run = |count: usize| -> Vec<Vec<f32>> {
        let pool = pool_for(model, count, 16);
        let scratch = model.scratch(station.len(), count).expect("scratch");
        let vae = model.vae_scratch(count).expect("the decoder");
        let states = model.seat_states(count).expect("the records");
        let order: Vec<usize> = (0..count).rev().collect();
        let mut seats: Vec<CardSeat> = order
            .iter()
            .map(|&q| {
                let ids = if q == 0 {
                    station.clone()
                } else {
                    station[q..].to_vec()
                };
                let positions: Vec<Position> = ids.iter().map(|id| Position::Text(*id)).collect();
                prefill_seat(
                    &bench,
                    &pool,
                    (&scratch, &states),
                    (&positions, &[]),
                    (q, (q + 1) % count),
                    16,
                )
            })
            .collect();
        let record_of: Vec<u32> = order.iter().map(|&q| ((q + 1) % count) as u32).collect();
        let slots = model.slots(&states, &record_of).expect("the slots");
        let schedule = model
            .schedule_rows(
                stream,
                &scratch,
                &steps,
                model.time_rows().expect("the time rows"),
            )
            .expect("the schedule");
        let cfgs: Vec<f32> = order.iter().map(|&q| 2.0 + 0.25 * q as f32).collect();
        write_at(&scratch.cfg, 0, &cfgs);
        let row = count - 1;
        let mut answers = Vec::new();
        for p in 0..3u32 {
            let mut noise = vec![0.0f32; count * latent * frames];
            for (seat_noise, &q) in noise.chunks_exact_mut(latent * frames).zip(&order) {
                let mut own = vec![0.0f32; latent * frames];
                flow::patch_noise(case.seed + q as u64, p, &mut own);
                seat_noise.copy_from_slice(&frame_major(&own, latent, frames));
            }
            write_at(&scratch.noise, 0, &noise);
            model
                .patch(stream, (&scratch, &vae), &states, &slots, &schedule)
                .expect("the patch");
            let rows = step_rows(model, &mut seats);
            model
                .walk(stream, &scratch, &states, &slots, &rows, &pool)
                .expect("the walk");
            stream.synchronize().expect("the round");
            answers.push(read_at(
                &scratch.flow,
                row * latent * frames,
                latent * frames,
            ));
            answers.push(read_at(&scratch.logits, row * model.stop_stride(), 2));
            answers.push(read_at(&vae.samples, row * 7680, 7680));
            let record = 1 % count;
            answers.push(record_read(model, &states, record, parts.lm, width));
            answers.push(record_read(model, &states, record, parts.residual, width));
            answers.push(record_read(model, &states, record, 0, parts.floats));
        }
        answers
    };
    let alone = run(1);
    for count in [2usize, 5, 8] {
        let batch = run(count);
        for (index, (a, b)) in alone.iter().zip(&batch).enumerate() {
            let differ = a
                .iter()
                .zip(b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            assert_eq!(
                differ,
                0,
                "seat 0 beside {} others: answer {index} differs in {differ} values",
                count - 1
            );
        }
        eprintln!(
            "{count} seats: seat 0 (round row {}, record {}) bit for bit its own",
            count - 1,
            1 % count
        );
    }
}

/// **The decoder streams upstream's own latents** of the station sentence, every patch's samples against upstream's
/// and the CPU oracle's (each its own stream state), and a seat's stream is the same alone and beside other seats.
#[test]
#[ignore = "a card test: reads the voxcpm2 release and upstream's dump from the test models' directory"]
fn the_decoder_follows_upstream_and_the_oracle() {
    let bench = bench();
    let (model, case, stream) = (&bench.model, &bench.case, &bench.stream);
    let d = &model.shape;
    let (latent, frames) = (d.latent_width, d.patch_frames);
    let samples = frames * d.vae.samples_per_frame();
    let mut oracle_state = bench.oracle.new_decoder_state();
    let patches: Vec<Vec<f32>> = (0..64)
        .map(|p| case.floats(&format!("p{p:04}.patch")))
        .take_while(|patch| !patch.is_empty())
        .map(|patch| frame_major(&patch, latent, frames))
        .collect();
    // one seat beside three others fed other patches, and the same seat alone
    let run = |seats: usize| -> Vec<Vec<f32>> {
        let vae = model.vae_scratch(seats).expect("the scratch");
        let latents = model
            .card()
            .alloc(seats * latent * frames * 4)
            .expect("latents");
        let mut out = Vec::new();
        for (p, patch) in patches.iter().enumerate() {
            let mut all = patch.clone();
            for s in 1..seats {
                all.extend(&patches[(p + 7 * s) % patches.len()]);
            }
            latents.write(&floats_bytes(&all)).expect("latents");
            model
                .decode(stream, &vae, latents.address(), seats)
                .expect("the decode");
            stream.synchronize().expect("the decode");
            out.push(read_at(&vae.samples, 0, samples));
        }
        out
    };
    let alone = run(1);
    let mut worst = (0.0f64, 0.0f64);
    for (p, (card, patch)) in alone.iter().zip(&patches).enumerate() {
        let oracle = bench.oracle.decode_patch(patch, &mut oracle_state);
        let upstream = case.floats(&format!("p{p:04}.pcm"));
        let (to_oracle, to_upstream) = (error(card, &oracle), error(card, &upstream));
        worst = (worst.0.max(to_oracle), worst.1.max(to_upstream));
        if p < 3 || p + 1 == alone.len() {
            eprintln!(
                "p{p:04}: samples against the oracle {to_oracle:.3e}, against upstream {to_upstream:.3e}"
            );
        }
    }
    eprintln!(
        "{} patches: worst against the oracle {:.3e}, against upstream {:.3e}",
        alone.len(),
        worst.0,
        worst.1
    );
    assert!(worst.0 < 5e-2 && worst.1 < 5e-2);
    let batch = run(4);
    for (p, (a, b)) in alone.iter().zip(&batch).enumerate() {
        assert!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "p{p:04}: the seat beside three others"
        );
    }
    eprintln!("a seat's stream beside three others: bit for bit its own");
}

/// **The reference encoder follows the oracle**: upstream's patches of the station sentence decoded by the oracle and
/// taken at 16 kHz (every third sample), whole patches, to latent frames against the oracle's `encode_reference`; two
/// runs bit-equal.
#[test]
#[ignore = "a card test: reads the voxcpm2 release and upstream's dump from the test models' directory"]
fn the_reference_encoder_follows_the_oracle() {
    let bench = bench();
    let (model, case, stream) = (&bench.model, &bench.case, &bench.stream);
    let (latent, frames) = (model.shape.latent_width, model.shape.patch_frames);
    let mut vae = bench.oracle.new_decoder_state();
    let mut samples = Vec::new();
    for patch in 0.. {
        let latents = case.floats(&format!("p{patch:04}.patch"));
        if latents.is_empty() {
            break;
        }
        samples.extend(
            bench
                .oracle
                .decode_patch(&frame_major(&latents, latent, frames), &mut vae)
                .into_iter()
                .step_by(3),
        );
    }
    let unit = model.shape.reference_patch_samples();
    samples.truncate(samples.len() / unit * unit);
    let expected = bench.oracle.encode_reference(&samples, false);
    model
        .encode_reference(stream, &samples)
        .expect("a warm run");
    let begin = std::time::Instant::now();
    let latents = model
        .encode_reference(stream, &samples)
        .expect("the reference's latents");
    let elapsed = begin.elapsed().as_secs_f64();
    let again = model.encode_reference(stream, &samples).expect("again");
    let err = error(&latents, &expected);
    eprintln!(
        "{} samples ({:.2} s) to {} latent frames in {:.1} ms; against the oracle {err:.2e}",
        samples.len(),
        samples.len() as f64 / 16_000.0,
        latents.len() / latent,
        elapsed * 1e3
    );
    assert_eq!(latents.len(), expected.len());
    assert!(err < 1e-3);
    assert!(
        latents
            .iter()
            .zip(&again)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "two runs"
    );
    // **a window is a window**: the reference in windows of one, four and sixteen patches, each convolution's context
    // carried across, answers the same bits
    for window in [1, 4, REFERENCE_WINDOW_PATCHES] {
        let windowed = model
            .encode_reference_in(stream, &samples, window)
            .expect("in windows");
        assert!(
            latents
                .iter()
                .zip(&windowed)
                .all(|(a, b)| a.to_bits() == b.to_bits())
                && windowed.len() == latents.len(),
            "windows of {window} patches"
        );
    }
    eprintln!("windows of 1, 4 and {REFERENCE_WINDOW_PATCHES} patches: bit for bit");
}

/// A pseudo-random `f32` of index `i` in `[-1, 1)`.
fn noise(i: usize, salt: u64) -> f32 {
    let mut z = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ salt;
    z = (z ^ (z >> 31)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z ^= z >> 29;
    ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

/// `v` as half bits, rounded to nearest even (the finite, normal values a test makes; below half's range zero).
fn f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    if exp <= 0 {
        return sign;
    }
    let mant = bits & 0x7f_ffff;
    let mut h = (u32::from(sign) | ((exp as u32) << 10) | (mant >> 13)) as u16;
    let rest = mant & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    h
}

/// `values` quantised to `Q8_0` blocks, as the exact `f32` values a dequantised block holds (code times half scale).
fn q8_values(values: &[f32]) -> Vec<f32> {
    let mut exact = Vec::with_capacity(values.len());
    for block in values.as_chunks::<32>().0 {
        let amax = block.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let scale = crate::loader::f16_value(f16_bits(amax / 127.0));
        for v in block {
            let q = if scale == 0.0 {
                0
            } else {
                (v / scale).round().clamp(-127.0, 127.0) as i8
            };
            exact.push(f32::from(q) * scale);
        }
    }
    exact
}

/// **The row product answers its definition's bits** (`rows_reference`), alone and in any batch: over `f32` weights and
/// over a `Q8_0` matrix's values as the shared load dequantises the 64-wide in-projections.
#[test]
#[ignore = "a card test"]
fn the_row_product_answers_its_definition() {
    let (card, target) = open_card();
    let kernels = Kernels::load(&card, target, false, VoxPlaneForm::Q8Step).expect("kernels");
    let stream = card
        .create_stream(StreamKind::blocking())
        .expect("a stream");
    for (k, n, m) in [
        (2048usize, 40usize, 13usize),
        (64, 1024, 3),
        (1024, 2, 9),
        (64, 1024, 32),
        // the block-tiled kernel's depths: a last step of a quarter of the lanes, tiles past both edges
        (544, 72, 45),
        (512, 512, 96),
        (4096, 40, 3),
        // weights past the rows-first bound: the token tiles side by side
        (4096, 520, 37),
        // activations past the rows-first bound (16 MiB): the row tiles side by side, both kernels
        (256, 72, 16_400),
        (512, 40, 8_200),
    ] {
        let x: Vec<f32> = (0..m * k).map(|i| noise(i, 1)).collect();
        let w: Vec<f32> = (0..n * k).map(|i| noise(i, 2)).collect();
        let bias: Vec<f32> = (0..n).map(|i| noise(i, 3)).collect();
        for (form, want_w) in [("q8_0 values", q8_values(&w)), ("f32", w)] {
            let values = upload(&card, &floats_bytes(&want_w)).expect("values");
            let bias_buffer = upload(&card, &floats_bytes(&bias)).expect("bias");
            let xb = upload(&card, &floats_bytes(&x)).expect("x");
            let out = card.alloc(m * n * 4).expect("out");
            let run = |rows: usize, from: usize, tiled: bool| {
                launch(
                    if tiled {
                        &kernels.rows_tiled
                    } else {
                        &kernels.rows
                    },
                    if tiled {
                        vk::rows_tiled_launch(n as u32, k as u32, rows as u32)
                    } else {
                        vk::rows_launch(n as u32, k as u32, rows as u32)
                    },
                    &[
                        Arg::U64(xb.address() + (from * k * 4) as u64),
                        Arg::Ptr(&values),
                        Arg::Ptr(&bias_buffer),
                        Arg::U64(0),
                        Arg::U64(out.address() + (from * n * 4) as u64),
                        Arg::U32(k as u32),
                        Arg::U32(n as u32),
                        Arg::U32(rows as u32),
                        Arg::U32(k as u32),
                        Arg::U32(n as u32),
                        Arg::U32(u32::from(vk::rows_first(n as u32, k as u32, rows as u32))),
                    ],
                    &stream,
                )
                .expect("launch");
                stream.synchronize().expect("sync");
                read_at(&out, 0, m * n)
            };
            let want = vk::rows_reference(&x, m, k, &want_w, n, Some(&bias));
            // the 8-token kernel at every depth, the block-tiled one from its own
            for tiled in [false, true]
                .into_iter()
                .filter(|t| !t || k >= vk::TILED_FROM_K as usize)
            {
                let all = run(m, 0, tiled);
                let bad = all
                    .iter()
                    .zip(&want)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(bad, 0, "{form} k {k} n {n} m {m} tiled {tiled}");
                // every row of a short product alone, every few of a long one
                for t in (0..m).step_by((m / 48).max(1)) {
                    let one = run(1, t, tiled);
                    assert_eq!(
                        one[t * n..(t + 1) * n],
                        all[t * n..(t + 1) * n],
                        "{form} row {t} alone, tiled {tiled}"
                    );
                }
            }
        }
    }
}

/// **The fused residual unit answers the four launches' bits** ([`vk::vox_unit`] against [`vk::vox_act`],
/// [`vk::vox_depthwise`], [`vk::vox_keep`] with [`vk::vox_put`], and [`vk::vox_rows`] with its residual): every built
/// width at every dilation and every tile [`vk::unit_launch`] may pick, windows shorter than the context, past a tile's
/// edge and as long as one patch's stage, two windows in a row so the second reads the context the first left; the
/// output and the context bit for bit.
#[test]
#[ignore = "needs an NVIDIA card"]
fn the_fused_unit_answers_the_four_launches() {
    let (card, target) = open_card();
    let kernels = Kernels::load(&card, target, false, VoxPlaneForm::Q8Step).expect("kernels");
    let stream = card
        .create_stream(StreamKind::blocking())
        .expect("a stream");
    let mut cases = 0;
    for channels in vk::UNIT_CHANNELS {
        let c = channels as usize;
        let tile = vk::unit_tile_frames(channels) as usize;
        // one patch's frames at this width: 4 frames through the strides before it
        let stage = 4 * 8 * 6 * 5 * (256 / c);
        for dilation in [1usize, 3, 9] {
            let span = 6 * dilation;
            let tiles: Vec<u32> = (3..8)
                .map(|s| 1u32 << s)
                .filter(|&t| t <= tile as u32)
                .collect();
            let shapes = [(1usize, 3usize), (span - 1, 2), (tile + 3, 3), (stage, 3)];
            for ((frames, seats), block_tile) in shapes
                .into_iter()
                .flat_map(|shape| tiles.iter().map(move |&t| (shape, t)))
            {
                let record = span * c + 5;
                let fill =
                    |salt: u64, n: usize| -> Vec<f32> { (0..n).map(|i| noise(i, salt)).collect() };
                let alpha_in: Vec<f32> = (0..c).map(|i| 0.5 + noise(i, 11).abs()).collect();
                let alpha_mid: Vec<f32> = (0..c).map(|i| 0.5 + noise(i, 12).abs()).collect();
                let (dw, dw_bias) = (fill(13, 7 * c), fill(14, c));
                let (mix, mix_bias): (Vec<f32>, Vec<f32>) = (
                    fill(15, c * c).iter().map(|v| v * 0.1).collect(),
                    fill(16, c),
                );
                let up = |v: &[f32]| upload(&card, &floats_bytes(v)).expect("upload");
                let (alpha_in, alpha_mid, dw, dw_bias, mix, mix_bias) = (
                    up(&alpha_in),
                    up(&alpha_mid),
                    up(&dw),
                    up(&dw_bias),
                    up(&mix),
                    up(&mix_bias),
                );
                let n = seats * frames * c;
                let context = fill(17, seats * record);
                // the four launches: `x` in place, its own context
                let (x, a, b) = (
                    card.alloc(n * 4).expect("x"),
                    card.alloc(n * 4).expect("a"),
                    card.alloc(n * 4).expect("b"),
                );
                let ctx = up(&context);
                let tmp = card.alloc(seats * span * c * 4).expect("tmp");
                // the fused unit: `x` into `y`, `y` into `x` the next window, its own context
                let (fx, fy) = (card.alloc(n * 4).expect("x"), card.alloc(n * 4).expect("y"));
                let fctx = up(&context);
                let unit = kernels.unit(c).expect("a unit of this width");
                let keep = |x: u64, ctx: &DeviceBuffer, alpha: u64| {
                    launch(
                        &kernels.keep,
                        vk::flat_launch((seats * span * c) as u32),
                        &[
                            Arg::U64(x),
                            Arg::Ptr(ctx),
                            Arg::Ptr(&tmp),
                            Arg::U64(alpha),
                            Arg::U32(c as u32),
                            Arg::U32(frames as u32),
                            Arg::U32(span as u32),
                            Arg::U32(seats as u32),
                            Arg::U32(record as u32),
                        ],
                        &stream,
                    )
                    .expect("keep");
                    launch(
                        &kernels.put,
                        vk::flat_launch((seats * span * c) as u32),
                        &[
                            Arg::Ptr(&tmp),
                            Arg::Ptr(ctx),
                            Arg::U32((span * c) as u32),
                            Arg::U32(seats as u32),
                            Arg::U32(record as u32),
                        ],
                        &stream,
                    )
                    .expect("put");
                };
                let mut fused_in = fx.address();
                for window in 0..2u64 {
                    let input = fill(18 + window, n);
                    write_at(&x, 0, &input);
                    write_at(if fused_in == fx.address() { &fx } else { &fy }, 0, &input);
                    launch(
                        &kernels.act,
                        vk::flat_launch(n as u32),
                        &[
                            Arg::Ptr(&x),
                            Arg::Ptr(&a),
                            Arg::U64(0),
                            Arg::U64(0),
                            Arg::Ptr(&alpha_in),
                            Arg::U32(c as u32),
                            Arg::U32(n as u32),
                        ],
                        &stream,
                    )
                    .expect("act");
                    launch(
                        &kernels.depthwise,
                        vk::flat_launch(n as u32),
                        &[
                            Arg::Ptr(&a),
                            Arg::Ptr(&ctx),
                            Arg::Ptr(&b),
                            Arg::Ptr(&dw),
                            Arg::Ptr(&dw_bias),
                            Arg::Ptr(&alpha_mid),
                            Arg::U32(c as u32),
                            Arg::U32(frames as u32),
                            Arg::U32(span as u32),
                            Arg::U32(dilation as u32),
                            Arg::U32(seats as u32),
                            Arg::U32(record as u32),
                        ],
                        &stream,
                    )
                    .expect("depthwise");
                    keep(a.address(), &ctx, 0);
                    let m = (seats * frames) as u32;
                    launch(
                        &kernels.rows,
                        vk::rows_launch(channels, channels, m),
                        &[
                            Arg::Ptr(&b),
                            Arg::Ptr(&mix),
                            Arg::Ptr(&mix_bias),
                            Arg::Ptr(&x),
                            Arg::Ptr(&x),
                            Arg::U32(channels),
                            Arg::U32(channels),
                            Arg::U32(m),
                            Arg::U32(channels),
                            Arg::U32(channels),
                            Arg::U32(u32::from(vk::rows_first(channels, channels, m))),
                        ],
                        &stream,
                    )
                    .expect("rows");
                    let fused_out = if fused_in == fx.address() {
                        fy.address()
                    } else {
                        fx.address()
                    };
                    launch(
                        unit,
                        vk::unit_launch_tiled(
                            channels,
                            frames as u32,
                            dilation as u32,
                            seats as u32,
                            block_tile,
                        ),
                        &[
                            Arg::U64(fused_in),
                            Arg::Ptr(&fctx),
                            Arg::U64(fused_out),
                            Arg::Ptr(&dw),
                            Arg::Ptr(&dw_bias),
                            Arg::Ptr(&alpha_in),
                            Arg::Ptr(&alpha_mid),
                            Arg::Ptr(&mix),
                            Arg::Ptr(&mix_bias),
                            Arg::U32(frames as u32),
                            Arg::U32(dilation as u32),
                            Arg::U32(record as u32),
                            Arg::U32(block_tile),
                        ],
                        &stream,
                    )
                    .expect("unit");
                    keep(fused_in, &fctx, alpha_in.address());
                    stream.synchronize().expect("sync");
                    let want = read_at(&x, 0, n);
                    let got = read_at(if fused_out == fx.address() { &fx } else { &fy }, 0, n);
                    let bad = want
                        .iter()
                        .zip(&got)
                        .filter(|(w, g)| w.to_bits() != g.to_bits())
                        .count();
                    assert_eq!(
                        bad, 0,
                        "{c} channels, dilation {dilation}, {frames} frames, {seats} seats, tile {block_tile}, window {window}: output"
                    );
                    let (want, got) = (
                        read_at(&ctx, 0, seats * record),
                        read_at(&fctx, 0, seats * record),
                    );
                    assert!(
                        want.iter()
                            .zip(&got)
                            .all(|(w, g)| w.to_bits() == g.to_bits()),
                        "{c} channels, dilation {dilation}, {frames} frames, {seats} seats, tile {block_tile}, window {window}: context"
                    );
                    fused_in = fused_out;
                    cases += 1;
                }
            }
        }
    }
    eprintln!("{cases} windows: the fused unit is the four launches bit for bit");
}

/// **A `Q4_K` step table's bytes** of `n` rows of `k`: the shared definition's sample plane
/// ([`tenta_voxcpm2::q4k_step::sample_plane`]), rows in groups of 32, a group's 256-column steps, each a 144-byte block.
fn q4k_steps(n: usize, k: usize) -> Vec<u8> {
    tenta_voxcpm2::q4k_step::sample_plane(n, k / 256, 0x9E37_79B9)
}

/// A step tile's kernel of the Q8 form, or of the `Q4_K` form where `q4k`, its sums stored.
fn tile_of(kernels: &Kernels, q4k: bool, tile: StepTile) -> &Function {
    kernels
        .step_kernel(q4k, tile, StepEpilogue::Store)
        .expect("a step tile")
}

/// A step tile's launch in the Q8 form, or in the `Q4_K` form where `q4k`.
fn launch_of(q4k: bool, tile: StepTile, k: u32, n: u32, m: u32) -> Option<LaunchConfig> {
    if q4k {
        tile.q4k_launch_config(k, n, m)
    } else {
        tile.launch_config(k, n, m)
    }
}

/// **Each weight form's step tiles answer the same bits** (the Q8 step product's and its `Q4_K` form's `tiny`, `small`,
/// narrow, `wide`, `pairs`, `pairs half`, `pairs half short` and `pairs long` tiles) on VoxCPM2's shapes, so a row's answer is its own
/// whatever rows its launch holds and whichever tile its row count picks; the `Q4_K` form's answers are the shared
/// definition's (`tenta_voxcpm2::q4k_step::row_product`) within its bound, on noise, on the telling activations of
/// the rows sampled and on sixteen one-hot probe columns over every row, so no tile reads a weight rounded to half.
#[test]
#[ignore = "a card test"]
fn the_step_tiles_answer_the_same_bits() {
    let (card, target) = open_card();
    let kernels = Kernels::load(&card, target, true, VoxPlaneForm::Q8Step).expect("kernels");
    let stream = card
        .create_stream(StreamKind::blocking())
        .expect("a stream");
    for (k, n) in [
        (2048usize, 2560usize),
        (6144, 2048),
        (2048, 12_288),
        (1024, 8192),
        (4096, 1024),
        (1024, 64),
        (2048, 32),
    ] {
        let m = 704usize;
        let x_values: Vec<f32> = (0..m * k).map(|i| noise(i, 9)).collect();
        let x: Vec<u8> = x_values
            .iter()
            .flat_map(|v| f16_bits(*v).to_le_bytes())
            .collect();
        let x = upload(&card, &x).expect("x");
        let out = card.alloc(m * n * 4).expect("out");
        for (form, q4k) in [("q8", false), ("q4k", true)] {
            let steps: Vec<u8> = if q4k {
                q4k_steps(n, k)
            } else {
                // scales 0x1c00 (2^-8) and 0, codes spread over the byte
                (0..n * k / 256 * 272)
                    .map(|i| match i % 272 {
                        s if s < 16 => [0x00, 0x1c][s % 2],
                        _ => (i * 7 % 251) as u8,
                    })
                    .collect()
            };
            let weights = upload(&card, &steps).expect("weights");
            let run =
                |function: &Function, config: Option<LaunchConfig>, rows: usize| -> Vec<f32> {
                    out.fill(0).expect("zero");
                    launch(
                        function,
                        config,
                        &[
                            Arg::Ptr(&weights),
                            Arg::Ptr(&x),
                            Arg::Ptr(&out),
                            Arg::U32(k as u32),
                            Arg::U32(n as u32),
                            Arg::U32(rows as u32),
                        ],
                        &stream,
                    )
                    .expect("launch");
                    stream.synchronize().expect("sync");
                    read_at(&out, 0, rows * n)
                };
            let (k32, n32) = (k as u32, n as u32);
            let same =
                |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
            let reference = run(
                tile_of(&kernels, q4k, StepTile::Narrow),
                q8_gemm_f16::f16_launch_config(k32, n32, m as u32),
                m,
            );
            if q4k {
                // the definition, on a sample of tokens and rows
                use tenta_voxcpm2::q4k_step::{
                    probe, row_product, telling_activations, widest_bound,
                };
                let steps_a_row = k / 256;
                let mut worst = 0.0f64;
                for token in [0usize, 1, 37, 300, m - 1] {
                    let token_x: Vec<f32> = x_values[token * k..(token + 1) * k]
                        .iter()
                        .map(|v| crate::loader::f16_value(f16_bits(*v)))
                        .collect();
                    for row in (0..n).step_by(97).chain([n - 1]) {
                        let want = row_product(&steps, steps_a_row, row, &token_x).expect("a row");
                        let got = reference[token * n + row];
                        worst = worst.max(want.error(got) / want.bound());
                        assert!(
                            want.holds(got),
                            "q4k k {k} n {n}: token {token} row {row} {got} against {} ({:.2e} of {})",
                            want.value,
                            want.error(got),
                            want.size
                        );
                    }
                }
                // the telling activations of a few rows, one token each
                let rows_told = [0usize, n / 2 + 3, n - 1];
                let mut told = vec![0u8; rows_told.len() * k * 2];
                for (slot, row) in rows_told.iter().enumerate() {
                    for (col, v) in telling_activations(&steps, steps_a_row, *row)
                        .expect("the activations")
                        .iter()
                        .enumerate()
                    {
                        let at = (slot * k + col) * 2;
                        told[at..at + 2].copy_from_slice(&f16_bits(*v).to_le_bytes());
                    }
                }
                let told_x = upload(&card, &told).expect("told");
                let told_out = card.alloc(rows_told.len() * n * 4).expect("told out");
                launch(
                    tile_of(&kernels, q4k, StepTile::Narrow),
                    q8_gemm_f16::f16_launch_config(k as u32, n as u32, rows_told.len() as u32),
                    &[
                        Arg::Ptr(&weights),
                        Arg::Ptr(&told_x),
                        Arg::Ptr(&told_out),
                        Arg::U32(k as u32),
                        Arg::U32(n as u32),
                        Arg::U32(rows_told.len() as u32),
                    ],
                    &stream,
                )
                .expect("launch");
                stream.synchronize().expect("sync");
                let told_got = read_at(&told_out, 0, rows_told.len() * n);
                for (slot, row) in rows_told.iter().enumerate() {
                    let x =
                        telling_activations(&steps, steps_a_row, *row).expect("the activations");
                    let want = row_product(&steps, steps_a_row, *row, &x).expect("a row");
                    let got = told_got[slot * n + row];
                    worst = worst.max(want.error(got) / want.bound());
                    assert!(
                        want.holds(got),
                        "q4k k {k} n {n}: row {row} on its telling activations {got} against {} ({:.2e})",
                        want.value,
                        want.error(got)
                    );
                }
                // sixteen one-hot tokens, a column each: every row answers its weight within the probe's bound
                let columns: Vec<usize> = (0..16).map(|i| (i * 389 + 5) % k).collect();
                let mut probed = vec![0u8; columns.len() * k * 2];
                for (slot, col) in columns.iter().enumerate() {
                    let at = (slot * k + col) * 2;
                    probed[at..at + 2].copy_from_slice(&f16_bits(1.0).to_le_bytes());
                }
                let probed_x = upload(&card, &probed).expect("probed");
                let probed_out = card.alloc(columns.len() * n * 4).expect("probed out");
                launch(
                    tile_of(&kernels, q4k, StepTile::Narrow),
                    q8_gemm_f16::f16_launch_config(k as u32, n as u32, columns.len() as u32),
                    &[
                        Arg::Ptr(&weights),
                        Arg::Ptr(&probed_x),
                        Arg::Ptr(&probed_out),
                        Arg::U32(k as u32),
                        Arg::U32(n as u32),
                        Arg::U32(columns.len() as u32),
                    ],
                    &stream,
                )
                .expect("launch");
                stream.synchronize().expect("sync");
                let probed_got = read_at(&probed_out, 0, columns.len() * n);
                let mut worst_probe = 0.0f64;
                for (slot, col) in columns.iter().enumerate() {
                    let x = probe(steps_a_row, *col).expect("a column");
                    for row in 0..n {
                        let want = row_product(&steps, steps_a_row, row, &x).expect("a row");
                        let got = probed_got[slot * n + row];
                        if want.size > 0.0 {
                            worst_probe = worst_probe.max(want.error(got) / want.bound());
                        }
                        assert!(
                            want.holds(got),
                            "q4k k {k} n {n}: row {row} probed at {col} {got} against {} ({:.2e} of {:.2e})",
                            want.value,
                            want.error(got),
                            want.bound()
                        );
                    }
                }
                eprintln!(
                    "q4k k {k} n {n}: at most {worst:.3} of a row's bound (the widest {:.2e}), probes at most \
                     {worst_probe:.3} of theirs",
                    widest_bound(k)
                );
            }
            let wide = run(
                tile_of(&kernels, q4k, StepTile::Wide),
                launch_of(q4k, StepTile::Wide, k32, n32, m as u32),
                m,
            );
            assert!(same(&reference, &wide), "{form} wide k {k} n {n}");
            for rows in [
                1usize, 7, 16, 22, 32, 39, 44, 64, 65, 88, 130, 176, 257, 352, 385, 513, 641, 704,
            ] {
                for (tile, function, config) in [
                    (
                        "pairs",
                        tile_of(&kernels, q4k, StepTile::Pairs),
                        q8_gemm_f16::f16_step_pairs_launch_config(k32, n32, rows as u32),
                    ),
                    (
                        "pairs half",
                        tile_of(&kernels, q4k, StepTile::PairsHalf),
                        q8_gemm_f16::f16_step_pairs_half_launch_config(k32, n32, rows as u32),
                    ),
                    (
                        "pairs half short",
                        tile_of(&kernels, q4k, StepTile::PairsHalfShort),
                        q8_gemm_f16::f16_step_pairs_half_short_launch_config(k32, n32, rows as u32),
                    ),
                    (
                        "wide",
                        tile_of(&kernels, q4k, StepTile::Wide),
                        launch_of(q4k, StepTile::Wide, k32, n32, rows as u32),
                    ),
                    (
                        "pairs long",
                        tile_of(&kernels, q4k, StepTile::PairsLong),
                        launch_of(q4k, StepTile::PairsLong, k32, n32, rows as u32),
                    ),
                ] {
                    let answer = run(function, config, rows);
                    assert!(
                        same(&answer, &reference[..rows * n]),
                        "{form} {tile} k {k} n {n} m {rows}"
                    );
                }
                if let Some(config) = q8_gemm_f16::f16_tiny_launch_config(k32, n32, rows as u32) {
                    let tiny = run(tile_of(&kernels, q4k, StepTile::Tiny), Some(config), rows);
                    assert!(
                        same(&tiny, &reference[..rows * n]),
                        "{form} tiny k {k} n {n} m {rows}"
                    );
                }
                // the small tile runs to F16_SMALL_LIMIT tokens
                if let Some(config) = q8_gemm_f16::f16_small_launch_config(k32, n32, rows as u32) {
                    let small = run(tile_of(&kernels, q4k, StepTile::Small), Some(config), rows);
                    assert!(
                        same(&small, &reference[..rows * n]),
                        "{form} small k {k} n {n} m {rows}"
                    );
                }
                let narrow = run(
                    tile_of(&kernels, q4k, StepTile::Narrow),
                    q8_gemm_f16::f16_launch_config(k32, n32, rows as u32),
                    rows,
                );
                assert!(
                    same(&narrow, &reference[..rows * n]),
                    "{form} narrow k {k} n {n} m {rows}"
                );
            }
            eprintln!("{form} k {k} n {n}: the eight tiles agree bit for bit at every row count");
        }
    }
}

/// **Every step tile's fused epilogues answer the product and the kernel that followed it, bit for bit**: the gate and
/// up plane's `silu(gate) up` (`vox_silu_gate` over the narrow tile's sums) and the `[q | k | v]` plane's rotation and
/// stores (`vox_rope_store` over them: the cache's blocks, a segment's pass in place, and a pass without a table), on
/// VoxCPM2's planes at every row count a tile takes.
#[test]
#[ignore = "a card test"]
fn the_fused_epilogues_answer_the_product_and_its_kernel() {
    const ROWS: usize = 704;
    let (card, target) = open_card();
    let kernels = Kernels::load(&card, target, true, VoxPlaneForm::Q8Step).expect("kernels");
    let stream = card
        .create_stream(StreamKind::blocking())
        .expect("a stream");
    let bytes_of = |buffer: &DeviceBuffer, bytes: usize| -> Vec<u8> {
        let mut out = vec![0u8; bytes];
        buffer
            .view(0, bytes)
            .expect("a view")
            .read(&mut out)
            .expect("the read");
        out
    };
    let weights_of = |q4k: bool, k: usize, n: usize| {
        let steps: Vec<u8> = if q4k {
            q4k_steps(n, k)
        } else {
            (0..n * k / 256 * 272)
                .map(|i| match i % 272 {
                    s if s < 16 => [0x00, 0x1c][s % 2],
                    _ => (i * 7 % 251) as u8,
                })
                .collect()
        };
        upload(&card, &steps).expect("weights")
    };
    let x_of = |k: usize| {
        let x: Vec<u8> = (0..ROWS * k)
            .flat_map(|i| f16_bits(noise(i, 9)).to_le_bytes())
            .collect();
        upload(&card, &x).expect("x")
    };
    let rows_counts = [1usize, 7, 22, 44, 88, 130, 176, 257, 385, 704];
    let narrow = |q4k: bool,
                  weights: &DeviceBuffer,
                  x: &DeviceBuffer,
                  out: &DeviceBuffer,
                  k: usize,
                  n: usize,
                  rows: usize| {
        launch(
            tile_of(&kernels, q4k, StepTile::Narrow),
            launch_of(q4k, StepTile::Narrow, k as u32, n as u32, rows as u32),
            &[
                Arg::Ptr(weights),
                Arg::Ptr(x),
                Arg::Ptr(out),
                Arg::U32(k as u32),
                Arg::U32(n as u32),
                Arg::U32(rows as u32),
            ],
            &stream,
        )
        .expect("the product");
    };
    // the gate and up planes: the LMs' and the DiT's
    for (q4k, (k, ffn)) in [false, true]
        .into_iter()
        .flat_map(|q4k| [(2048usize, 6144usize), (1024, 4096)].map(|plane| (q4k, plane)))
    {
        let n = 2 * ffn;
        let (weights, x) = (weights_of(q4k, k, n), x_of(k));
        let sums = card.alloc(ROWS * n * 4).expect("sums");
        let (gated, fused) = (
            card.alloc(ROWS * ffn * 2).expect("gated"),
            card.alloc(ROWS * ffn * 2).expect("fused"),
        );
        for rows in rows_counts {
            narrow(q4k, &weights, &x, &sums, k, n, rows);
            gated.fill(0).expect("zero");
            launch(
                &kernels.silu_gate,
                vk::flat_launch((rows * ffn) as u32),
                &[
                    Arg::Ptr(&sums),
                    Arg::Ptr(&gated),
                    Arg::U32(ffn as u32),
                    Arg::U32(rows as u32),
                ],
                &stream,
            )
            .expect("silu");
            stream.synchronize().expect("sync");
            let expected = bytes_of(&gated, rows * ffn * 2);
            for tile in StepTile::ALL {
                let Some(config) = launch_of(q4k, tile, k as u32, n as u32, rows as u32) else {
                    continue;
                };
                fused.fill(0xff).expect("poison");
                launch(
                    kernels
                        .step_kernel(q4k, tile, StepEpilogue::SiluGate)
                        .expect("a kernel"),
                    Some(config),
                    &[
                        Arg::Ptr(&weights),
                        Arg::Ptr(&x),
                        Arg::Ptr(&fused),
                        Arg::U32(k as u32),
                        Arg::U32(n as u32),
                        Arg::U32(rows as u32),
                    ],
                    &stream,
                )
                .expect("the fused product");
                stream.synchronize().expect("sync");
                assert!(
                    bytes_of(&fused, rows * ffn * 2) == expected,
                    "silu q4k {q4k} {tile:?} k {k} ffn {ffn} m {rows}"
                );
            }
        }
        eprintln!(
            "q4k {q4k} k {k} ffn {ffn}: every tile's gate epilogue answers vox_silu_gate's bits"
        );
    }
    // the [q | k | v] planes: sixteen query heads and two key and value heads of 128
    let (q_heads, kv_heads) = (16usize, 2usize);
    let n = (q_heads + 2 * kv_heads) * 128;
    let positions_count = 2048usize;
    let table: Vec<f32> = (0..positions_count * 128).map(|i| noise(i, 31)).collect();
    let table = upload(&card, &floats_bytes(&table)).expect("the table");
    let positions: Vec<u8> = (0..ROWS)
        .flat_map(|r| (((r * 37) % positions_count) as u32).to_le_bytes())
        .collect();
    let positions = upload(&card, &positions).expect("positions");
    // each row's place: block r / 16 reversed, its slot r % 16
    let blocks = ROWS.div_ceil(16);
    let places: Vec<u8> = (0..ROWS)
        .flat_map(|r| (((blocks - 1 - r / 16) * 16 + r % 16) as u32).to_le_bytes())
        .collect();
    let places = upload(&card, &places).expect("places");
    let cache_bytes = blocks * kv_heads * 16 * 128 * 2;
    for (q4k, k) in [false, true]
        .into_iter()
        .flat_map(|q4k| [2048usize, 1024].map(|k| (q4k, k)))
    {
        let (weights, x) = (weights_of(q4k, k, n), x_of(k));
        let (expected_qkv, fused_qkv) = (
            card.alloc(ROWS * n * 4).expect("qkv"),
            card.alloc(ROWS * n * 4).expect("qkv"),
        );
        let caches: Vec<DeviceBuffer> = (0..4)
            .map(|_| card.alloc(cache_bytes).expect("a cache"))
            .collect();
        for rows in rows_counts {
            for (mode, rope, cached) in [
                ("cache", true, true),
                ("segments", true, false),
                ("no table", false, false),
            ] {
                let rope = if rope { table.address() } else { 0 };
                let (keys, values) = if cached {
                    (caches[0].address(), caches[1].address())
                } else {
                    (0, 0)
                };
                let places = if cached { places.address() } else { 0 };
                for cache in &caches {
                    cache.fill(0).expect("zero");
                }
                narrow(q4k, &weights, &x, &expected_qkv, k, n, rows);
                launch(
                    &kernels.rope_store,
                    vk::rope_store_launch(rows as u32, q_heads as u32, kv_heads as u32),
                    &[
                        Arg::Ptr(&expected_qkv),
                        Arg::U64(rope),
                        Arg::Ptr(&positions),
                        Arg::U64(places),
                        Arg::U64(keys),
                        Arg::U64(values),
                        Arg::U32(q_heads as u32),
                        Arg::U32(kv_heads as u32),
                        Arg::U32(n as u32),
                        Arg::U32(rows as u32),
                    ],
                    &stream,
                )
                .expect("the rotation");
                stream.synchronize().expect("sync");
                let expected = (
                    bytes_of(&expected_qkv, rows * n * 4),
                    bytes_of(&caches[0], cache_bytes),
                    bytes_of(&caches[1], cache_bytes),
                );
                let (fused_keys, fused_values) = if cached {
                    (caches[2].address(), caches[3].address())
                } else {
                    (0, 0)
                };
                for tile in StepTile::ALL {
                    let Some(config) = launch_of(q4k, tile, k as u32, n as u32, rows as u32) else {
                        continue;
                    };
                    fused_qkv.fill(0xff).expect("poison");
                    caches[2].fill(0).expect("zero");
                    caches[3].fill(0).expect("zero");
                    launch(
                        kernels
                            .step_kernel(q4k, tile, StepEpilogue::RopeStore)
                            .expect("a kernel"),
                        Some(config),
                        &[
                            Arg::Ptr(&weights),
                            Arg::Ptr(&x),
                            Arg::Ptr(&fused_qkv),
                            Arg::U64(rope),
                            Arg::U64(positions.address()),
                            Arg::U64(places),
                            Arg::U64(fused_keys),
                            Arg::U64(fused_values),
                            Arg::U32(k as u32),
                            Arg::U32(n as u32),
                            Arg::U32(rows as u32),
                            Arg::U32(q_heads as u32),
                            Arg::U32(kv_heads as u32),
                        ],
                        &stream,
                    )
                    .expect("the fused product");
                    stream.synchronize().expect("sync");
                    let answer = (
                        bytes_of(&fused_qkv, rows * n * 4),
                        bytes_of(&caches[2], cache_bytes),
                        bytes_of(&caches[3], cache_bytes),
                    );
                    assert!(
                        answer == expected,
                        "rope q4k {q4k} {mode} {tile:?} k {k} m {rows}"
                    );
                }
            }
        }
        eprintln!(
            "q4k {q4k} k {k} n {n}: every tile's rope epilogue answers vox_rope_store's bits"
        );
    }
}

/// **The fused gate epilogue answers the product and its kernel on the `Q4_K` release's own planes** (diagnostic): each
/// stack's first gate and up plane, the narrow tile's sums through `vox_silu_gate` against every fused tile, at a round's
/// and a prompt's row counts; the mismatched values are said by stack, tile and rows.
#[test]
#[ignore = "a card test: reads the voxcpm2 Q4_K release from the test models' directory"]
fn the_fused_gate_answers_the_product_on_the_q4k_releases_planes() {
    let bench = bench_of(Q4K_RELEASE);
    let model = &bench.model;
    let (kernels, card, stream) = (&model.kernels, model.card(), &bench.stream);
    let read = |buffer: &DeviceBuffer, bytes: usize| -> Vec<u8> {
        let mut out = vec![0u8; bytes];
        buffer
            .view(0, bytes)
            .expect("a view")
            .read(&mut out)
            .expect("the read");
        out
    };
    let mut failures = Vec::new();
    for (name, stack) in [
        ("base", &model.base),
        ("residual", &model.residual),
        ("encoder", &model.encoder),
        ("dit", &model.dit),
    ] {
        let Some(Product::Step {
            at,
            n,
            k,
            q4k: true,
            ..
        }) = stack.layers.first().map(|layer| &layer.gate_up)
        else {
            eprintln!("{name}: no Q4_K gate and up plane");
            continue;
        };
        let (at, n, k) = (*at, *n, *k);
        let ffn = n / 2;
        const ROWS: usize = 352;
        let x: Vec<u8> = (0..ROWS * k)
            .flat_map(|i| f16_bits(noise(i, 9)).to_le_bytes())
            .collect();
        let x = upload(card, &x).expect("x");
        let sums = card.alloc(ROWS * n * 4).expect("sums");
        let (gated, fused) = (
            card.alloc(ROWS * ffn * 2).expect("gated"),
            card.alloc(ROWS * ffn * 2).expect("fused"),
        );
        for rows in [1usize, 22, 44, 88, 176, 352] {
            let (k32, n32, m32) = (k as u32, n as u32, rows as u32);
            launch(
                tile_of(kernels, true, StepTile::Narrow),
                launch_of(true, StepTile::Narrow, k32, n32, m32),
                &[
                    Arg::U64(at),
                    Arg::Ptr(&x),
                    Arg::Ptr(&sums),
                    Arg::U32(k32),
                    Arg::U32(n32),
                    Arg::U32(m32),
                ],
                stream,
            )
            .expect("the product");
            gated.fill(0).expect("zero");
            launch(
                &kernels.silu_gate,
                vk::flat_launch((rows * ffn) as u32),
                &[
                    Arg::Ptr(&sums),
                    Arg::Ptr(&gated),
                    Arg::U32(ffn as u32),
                    Arg::U32(m32),
                ],
                stream,
            )
            .expect("silu");
            stream.synchronize().expect("sync");
            let expected = read(&gated, rows * ffn * 2);
            for tile in StepTile::ALL {
                let Some(config) = launch_of(true, tile, k32, n32, m32) else {
                    continue;
                };
                fused.fill(0xff).expect("poison");
                launch(
                    kernels
                        .step_kernel(true, tile, StepEpilogue::SiluGate)
                        .expect("a kernel"),
                    Some(config),
                    &[
                        Arg::U64(at),
                        Arg::Ptr(&x),
                        Arg::Ptr(&fused),
                        Arg::U32(k32),
                        Arg::U32(n32),
                        Arg::U32(m32),
                    ],
                    stream,
                )
                .expect("the fused product");
                stream.synchronize().expect("sync");
                let got = read(&fused, rows * ffn * 2);
                let differ = got
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(expected.as_chunks::<2>().0.iter())
                    .filter(|(a, b)| a != b)
                    .count();
                if differ > 0 {
                    let first = got
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(expected.as_chunks::<2>().0.iter())
                        .position(|(a, b)| a != b)
                        .unwrap_or(0);
                    failures.push(format!(
                        "{name} n {n} k {k} {tile:?} m {rows}: {differ} values differ, the first at row {} column {}",
                        first / ffn,
                        first % ffn
                    ));
                }
            }
        }
        eprintln!("{name} n {n} k {k}: compared");
    }
    for failure in &failures {
        eprintln!("{failure}");
    }
    assert!(failures.is_empty(), "{} mismatches", failures.len());
}

/// **The fused rotation and stores answer the product and `vox_rope_store` on the `Q4_K` release's own planes**
/// (diagnostic): each stack's first `[q | k | v]` plane, its heads, the model's rotation table, a cache's places, a
/// segment's pass and a pass without a table; the mismatched values are said by stack, mode, tile and rows.
#[test]
#[ignore = "a card test: reads the voxcpm2 Q4_K release from the test models' directory"]
fn the_fused_rope_answers_the_product_on_the_q4k_releases_planes() {
    const ROWS: usize = 352;
    let bench = bench_of(Q4K_RELEASE);
    let model = &bench.model;
    let (kernels, card, stream) = (&model.kernels, model.card(), &bench.stream);
    let read = |buffer: &DeviceBuffer, bytes: usize| -> Vec<u8> {
        let mut out = vec![0u8; bytes];
        buffer
            .view(0, bytes)
            .expect("a view")
            .read(&mut out)
            .expect("the read");
        out
    };
    let positions: Vec<u8> = (0..ROWS)
        .flat_map(|r| (((r * 37) % 256) as u32).to_le_bytes())
        .collect();
    let positions = upload(card, &positions).expect("positions");
    let blocks = ROWS.div_ceil(16);
    let places: Vec<u8> = (0..ROWS)
        .flat_map(|r| (((blocks - 1 - r / 16) * 16 + r % 16) as u32).to_le_bytes())
        .collect();
    let places = upload(card, &places).expect("places");
    let mut failures = Vec::new();
    for (name, stack) in [
        ("base", &model.base),
        ("residual", &model.residual),
        ("encoder", &model.encoder),
        ("dit", &model.dit),
    ] {
        let Some(Product::Step {
            at,
            n,
            k,
            q4k: true,
            ..
        }) = stack.layers.first().map(|layer| &layer.qkv)
        else {
            eprintln!("{name}: no Q4_K qkv plane");
            continue;
        };
        let (at, n, k) = (*at, *n, *k);
        let (q_heads, kv_heads) = (stack.shape.heads, stack.shape.kv_heads);
        let cache_bytes = blocks * kv_heads * 16 * 128 * 2;
        let x: Vec<u8> = (0..ROWS * k)
            .flat_map(|i| f16_bits(noise(i, 9)).to_le_bytes())
            .collect();
        let x = upload(card, &x).expect("x");
        let (expected_qkv, fused_qkv) = (
            card.alloc(ROWS * n * 4).expect("qkv"),
            card.alloc(ROWS * n * 4).expect("qkv"),
        );
        let caches: Vec<DeviceBuffer> = (0..4)
            .map(|_| card.alloc(cache_bytes).expect("a cache"))
            .collect();
        for rows in [1usize, 22, 44, 88, 176, 352] {
            let (k32, n32, m32) = (k as u32, n as u32, rows as u32);
            for (mode, rope, cached) in [
                ("cache", true, true),
                ("segments", true, false),
                ("no table", false, false),
            ] {
                let rope = if rope { model.rope.address() } else { 0 };
                let (keys, values) = if cached {
                    (caches[0].address(), caches[1].address())
                } else {
                    (0, 0)
                };
                let places = if cached { places.address() } else { 0 };
                for cache in &caches {
                    cache.fill(0).expect("zero");
                }
                launch(
                    tile_of(kernels, true, StepTile::Narrow),
                    launch_of(true, StepTile::Narrow, k32, n32, m32),
                    &[
                        Arg::U64(at),
                        Arg::Ptr(&x),
                        Arg::Ptr(&expected_qkv),
                        Arg::U32(k32),
                        Arg::U32(n32),
                        Arg::U32(m32),
                    ],
                    stream,
                )
                .expect("the product");
                launch(
                    &kernels.rope_store,
                    vk::rope_store_launch(m32, q_heads as u32, kv_heads as u32),
                    &[
                        Arg::Ptr(&expected_qkv),
                        Arg::U64(rope),
                        Arg::Ptr(&positions),
                        Arg::U64(places),
                        Arg::U64(keys),
                        Arg::U64(values),
                        Arg::U32(q_heads as u32),
                        Arg::U32(kv_heads as u32),
                        Arg::U32(n32),
                        Arg::U32(m32),
                    ],
                    stream,
                )
                .expect("the rotation");
                stream.synchronize().expect("sync");
                let expected = (
                    read(&expected_qkv, rows * n * 4),
                    read(&caches[0], cache_bytes),
                    read(&caches[1], cache_bytes),
                );
                let (fused_keys, fused_values) = if cached {
                    (caches[2].address(), caches[3].address())
                } else {
                    (0, 0)
                };
                for tile in StepTile::ALL {
                    let Some(config) = launch_of(true, tile, k32, n32, m32) else {
                        continue;
                    };
                    fused_qkv.fill(0xff).expect("poison");
                    caches[2].fill(0).expect("zero");
                    caches[3].fill(0).expect("zero");
                    launch(
                        kernels
                            .step_kernel(true, tile, StepEpilogue::RopeStore)
                            .expect("a kernel"),
                        Some(config),
                        &[
                            Arg::U64(at),
                            Arg::Ptr(&x),
                            Arg::Ptr(&fused_qkv),
                            Arg::U64(rope),
                            Arg::U64(positions.address()),
                            Arg::U64(places),
                            Arg::U64(fused_keys),
                            Arg::U64(fused_values),
                            Arg::U32(k32),
                            Arg::U32(n32),
                            Arg::U32(m32),
                            Arg::U32(q_heads as u32),
                            Arg::U32(kv_heads as u32),
                        ],
                        stream,
                    )
                    .expect("the fused product");
                    stream.synchronize().expect("sync");
                    let got = read(&fused_qkv, rows * n * 4);
                    let differ = got
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(expected.0.as_chunks::<4>().0.iter())
                        .filter(|(a, b)| a != b)
                        .count();
                    let first = got
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(expected.0.as_chunks::<4>().0.iter())
                        .position(|(a, b)| a != b);
                    let caches_differ = read(&caches[2], cache_bytes) != expected.1
                        || read(&caches[3], cache_bytes) != expected.2;
                    if differ > 0 || caches_differ {
                        failures.push(format!(
                            "{name} n {n} k {k} heads {q_heads}/{kv_heads} {mode} {tile:?} m {rows}: {differ} values \
                             differ (the first {:?}), caches differ {caches_differ}",
                            first.map(|f| (f / n, f % n))
                        ));
                    }
                }
            }
        }
        eprintln!("{name} n {n} k {k} heads {q_heads}/{kv_heads}: compared");
    }
    for failure in &failures {
        eprintln!("{failure}");
    }
    assert!(failures.is_empty(), "{} mismatches", failures.len());
}

/// **A round timed** (diagnostic): the walk of 1 to 16 seats back into the LMs, their patch and its samples, launched one by one
/// and replayed as one recorded graph, the replay's answers the launches' bit for bit.
#[test]
#[ignore = "a card test (diagnostic timing)"]
fn a_round_timed() {
    round_timed(RELEASE);
}

/// **A round of the `Q4_K` release timed** (diagnostic), as [`a_round_timed`].
#[test]
#[ignore = "a card test (diagnostic timing)"]
fn a_round_timed_on_the_q4k_release() {
    round_timed(Q4K_RELEASE);
}

fn round_timed(release: &str) {
    let bench = bench_of(release);
    let (model, case, stream) = (&bench.model, &bench.case, &bench.stream);
    let station = prompt_ids(&bench.oracle, &case.ids());
    let steps = flow::schedule(flow::DEFAULT_STEPS);
    let (latent, frames) = (model.shape.latent_width, model.shape.patch_frames);
    for count in [1usize, 2, 4, 8, 16] {
        let mut answers = Vec::new();
        for recorded in [false, true] {
            let prompts = vec![station.clone(); count];
            let pool = pool_for(model, count, 32);
            let scratch = model.scratch(station.len(), count).expect("scratch");
            let vae = model.vae_scratch(count).expect("the decoder");
            let states = model.seat_states(count).expect("the records");
            let mut seats = prefill_all(&bench, &pool, (&scratch, &states), &prompts, 32);
            let slots = model
                .slots(&states, &(0..count as u32).collect::<Vec<_>>())
                .expect("the slots");
            let schedule = model
                .schedule_rows(
                    stream,
                    &scratch,
                    &steps,
                    model.time_rows().expect("the time rows"),
                )
                .expect("the schedule");
            write_at(&scratch.cfg, 0, &vec![2.0; count]);
            let rows = step_rows(model, &mut seats);
            let graphs = recorded.then(|| {
                let patch = VoxModel::record(stream, || {
                    model.patch(stream, (&scratch, &vae), &states, &slots, &schedule)
                });
                let walk = VoxModel::record(stream, || {
                    model.walk(stream, &scratch, &states, &slots, &rows, &pool)
                });
                (
                    patch.expect("a record").expect("the gate"),
                    walk.expect("a record").expect("the gate"),
                )
            });
            let rounds = 30;
            let mut noise = vec![0.0f32; count * latent * frames];
            let (mut to_samples, mut whole) = (0.0, 0.0);
            let mut answer = Vec::new();
            for round in 0..rounds {
                for (s, seat_noise) in noise.chunks_exact_mut(latent * frames).enumerate() {
                    flow::patch_noise(case.seed + s as u64, round, seat_noise);
                }
                write_at(&scratch.noise, 0, &noise);
                if round > 0 {
                    let next: Vec<(u32, u32, u32, u32)> = seats
                        .iter_mut()
                        .map(|seat| {
                            let p = seat.position;
                            seat.position += 1;
                            (p, seat.first * vk::CACHE_BLOCK + p, seat.first, p + 1)
                        })
                        .collect();
                    rows.rewrite(&next).expect("the rows");
                }
                let begin = std::time::Instant::now();
                match &graphs {
                    Some((patch, _)) => patch.launch(stream).expect("the replay"),
                    None => model
                        .patch(stream, (&scratch, &vae), &states, &slots, &schedule)
                        .expect("the patch"),
                }
                stream.synchronize().expect("the patch");
                let samples_at = begin.elapsed().as_secs_f64();
                answer.extend(read_at(&scratch.flow, 0, count * latent * frames));
                answer.extend(read_at(&vae.samples, 0, count * 7680));
                match &graphs {
                    Some((_, walk)) => walk.launch(stream).expect("the replay"),
                    None => model
                        .walk(stream, &scratch, &states, &slots, &rows, &pool)
                        .expect("the walk"),
                }
                stream.synchronize().expect("the walk");
                if round > 0 {
                    to_samples += samples_at;
                    whole += begin.elapsed().as_secs_f64();
                }
                answer.extend(read_at(
                    &scratch.res_hidden,
                    0,
                    count * model.shape.base_lm.width,
                ));
            }
            let (patch_ms, round_ms) = (
                to_samples * 1e3 / f64::from(rounds - 1),
                whole * 1e3 / f64::from(rounds - 1),
            );
            eprintln!(
                "{count:2} seats, {}: a round {round_ms:.2} ms (its samples at {patch_ms:.2}), {:.1} patches/s a seat, {:.1} s of audio a second",
                if recorded { "two graphs" } else { "launched" },
                1e3 / round_ms,
                count as f64 * 0.16 * 1e3 / round_ms
            );
            answers.push(answer);
        }
        assert!(
            answers[0]
                .iter()
                .zip(&answers[1])
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{count} seats: the replay"
        );
    }
}

/// **What a round's graphs take on the card** (diagnostic): the patch graph at 1 and 32 seats under 10 and 32 flow
/// steps and the walk graph at 1 and 32 seats, each recorded alone, its nodes and the process's card memory it took
/// (NVML's count, the card's only process).
#[test]
#[ignore = "a card test (diagnostic memory)"]
fn the_graphs_card_memory() {
    let bench = bench();
    let (model, case, stream) = (&bench.model, &bench.case, &bench.stream);
    let station = prompt_ids(&bench.oracle, &case.ids());
    let card = model.card();
    let taken = |before: Option<u64>| -> String {
        stream.synchronize().expect("the stream");
        match (before, card.process_memory()) {
            (Some(before), Some(after)) => format!("{}", after as i128 - before as i128),
            _ => "unread".into(),
        }
    };
    for count in [1usize, 32] {
        let prompts = vec![station.clone(); count];
        let pool = pool_for(model, count, 32);
        let scratch = model.scratch(station.len(), count).expect("scratch");
        let vae = model.vae_scratch(count).expect("the decoder");
        let states = model.seat_states(count).expect("the records");
        let mut seats = prefill_all(&bench, &pool, (&scratch, &states), &prompts, 32);
        let slots = model
            .slots(&states, &(0..count as u32).collect::<Vec<_>>())
            .expect("the slots");
        let rows = step_rows(model, &mut seats);
        let mut held = Vec::new();
        for steps in [10u32, 32] {
            let schedule = model
                .schedule_rows(
                    stream,
                    &scratch,
                    &flow::schedule(steps),
                    model.time_rows().expect("the time rows"),
                )
                .expect("the schedule");
            stream.synchronize().expect("the schedule");
            let before = card.process_memory();
            let patch = VoxModel::record(stream, || {
                model.patch(stream, (&scratch, &vae), &states, &slots, &schedule)
            })
            .expect("a record")
            .expect("the gate");
            eprintln!(
                "{count:2} seats, {steps:2} steps: the patch graph {} nodes, {} B",
                patch.nodes(),
                taken(before)
            );
            held.push((patch, schedule));
        }
        let before = card.process_memory();
        let walk = VoxModel::record(stream, || {
            model.walk(stream, &scratch, &states, &slots, &rows, &pool)
        })
        .expect("a record")
        .expect("the gate");
        eprintln!(
            "{count:2} seats: the walk graph {} nodes, {} B",
            walk.nodes(),
            taken(before)
        );
        drop((walk, held));
    }
}

/// **A round's kernels for a profiler** (diagnostic, run under `nsys`): 40 launched rounds at 1 and at 8 seats, each set
/// after a second of idle card, so a profile's kernels split into the two sets at the last two gaps of a second.
#[test]
#[ignore = "a card test (diagnostic profile)"]
fn a_round_for_the_profiler() {
    let bench = bench();
    let (model, case, stream) = (&bench.model, &bench.case, &bench.stream);
    let station = prompt_ids(&bench.oracle, &case.ids());
    let steps = flow::schedule(flow::DEFAULT_STEPS);
    let (latent, frames) = (model.shape.latent_width, model.shape.patch_frames);
    for count in [1usize, 8, 16] {
        let prompts = vec![station.clone(); count];
        let pool = pool_for(model, count, 64);
        let scratch = model.scratch(station.len(), count).expect("scratch");
        let vae = model.vae_scratch(count).expect("the decoder");
        let states = model.seat_states(count).expect("the records");
        let mut seats = prefill_all(&bench, &pool, (&scratch, &states), &prompts, 64);
        let slots = model
            .slots(&states, &(0..count as u32).collect::<Vec<_>>())
            .expect("the slots");
        let schedule = model
            .schedule_rows(
                stream,
                &scratch,
                &steps,
                model.time_rows().expect("the time rows"),
            )
            .expect("the schedule");
        write_at(&scratch.cfg, 0, &vec![2.0; count]);
        let rows = step_rows(model, &mut seats);
        let mut noise = vec![0.0f32; count * latent * frames];
        stream.synchronize().expect("the prompts");
        std::thread::sleep(std::time::Duration::from_secs(1));
        let rounds = 40;
        let begin = std::time::Instant::now();
        for round in 0..rounds {
            for (s, seat_noise) in noise.chunks_exact_mut(latent * frames).enumerate() {
                flow::patch_noise(case.seed + s as u64, round, seat_noise);
            }
            write_at(&scratch.noise, 0, &noise);
            if round > 0 {
                let next: Vec<(u32, u32, u32, u32)> = seats
                    .iter_mut()
                    .map(|seat| {
                        let p = seat.position;
                        seat.position += 1;
                        (p, seat.first * vk::CACHE_BLOCK + p, seat.first, p + 1)
                    })
                    .collect();
                rows.rewrite(&next).expect("the rows");
            }
            model
                .patch(stream, (&scratch, &vae), &states, &slots, &schedule)
                .expect("the patch");
            model
                .walk(stream, &scratch, &states, &slots, &rows, &pool)
                .expect("the walk");
            stream.synchronize().expect("the round");
        }
        eprintln!(
            "{count} seats: {rounds} launched rounds, {:.2} ms a round",
            begin.elapsed().as_secs_f64() * 1e3 / f64::from(rounds)
        );
    }
}

/// **The step tiles timed on the release's own layers** (diagnostic): each shape over every layer of its stack in turn
/// (so no layer's weights wait in L2), each tile at the row counts a round runs.
#[test]
#[ignore = "a card test (diagnostic timing)"]
fn the_step_tiles_timed_on_the_release() {
    step_tiles_timed(RELEASE);
}

/// The step tiles timed on the `Q4_K` release's own layers (diagnostic), as [`the_step_tiles_timed_on_the_release`].
#[test]
#[ignore = "a card test (diagnostic timing)"]
fn the_q4k_step_tiles_timed_on_the_release() {
    step_tiles_timed(Q4K_RELEASE);
}

fn step_tiles_timed(release: &str) {
    let bench = bench_of(release);
    let (model, stream) = (&bench.model, &bench.stream);
    let (kernels, q4k) = (&model.kernels, model.kernels.q4k.is_some());
    let step_bytes = if q4k { 144.0 } else { 272.0 };
    for (stack, what) in [(&model.base, "LM"), (&model.dit, "DiT")] {
        for (part, name) in [(0usize, "qkv"), (1, "o"), (2, "gate|up"), (3, "down")] {
            fn pick(layer: &Layer, part: usize) -> &Product {
                match part {
                    0 => &layer.qkv,
                    1 => &layer.o,
                    2 => &layer.gate_up,
                    _ => &layer.down,
                }
            }
            let (n, kk) = (
                pick(&stack.layers[0], part).n(),
                pick(&stack.layers[0], part).k(),
            );
            let bytes = (n * kk) as f64 * step_bytes / 256.0;
            for m in [
                1usize, 2, 3, 4, 5, 6, 8, 12, 16, 22, 32, 44, 88, 128, 129, 176, 256, 257, 352,
                384, 385, 512, 640, 641, 704,
            ] {
                let x = model.card().alloc(m * kk * 2).expect("x");
                x.fill(0x3c).expect("x");
                let out = model.card().alloc(m * n * 4).expect("out");
                let mut line = format!("{what:3} {name:7} n {n:5} k {kk:5} m {m:3}:");
                for (tile, function, config) in [
                    (
                        "tiny",
                        tile_of(kernels, q4k, StepTile::Tiny),
                        q8_gemm_f16::f16_tiny_launch_config(kk as u32, n as u32, m as u32),
                    ),
                    (
                        "small",
                        tile_of(kernels, q4k, StepTile::Small),
                        q8_gemm_f16::f16_small_launch_config(kk as u32, n as u32, m as u32),
                    ),
                    (
                        "narrow",
                        tile_of(kernels, q4k, StepTile::Narrow),
                        q8_gemm_f16::f16_launch_config(kk as u32, n as u32, m as u32),
                    ),
                    (
                        "wide",
                        tile_of(kernels, q4k, StepTile::Wide),
                        launch_of(q4k, StepTile::Wide, kk as u32, n as u32, m as u32),
                    ),
                    (
                        "pairs",
                        tile_of(kernels, q4k, StepTile::Pairs),
                        q8_gemm_f16::f16_step_pairs_launch_config(kk as u32, n as u32, m as u32),
                    ),
                    (
                        "half32",
                        tile_of(kernels, q4k, StepTile::PairsHalfShort),
                        q8_gemm_f16::f16_step_pairs_half_short_launch_config(
                            kk as u32, n as u32, m as u32,
                        ),
                    ),
                    (
                        "long",
                        tile_of(kernels, q4k, StepTile::PairsLong),
                        launch_of(q4k, StepTile::PairsLong, kk as u32, n as u32, m as u32),
                    ),
                    (
                        "half",
                        tile_of(kernels, q4k, StepTile::PairsHalf),
                        q8_gemm_f16::f16_step_pairs_half_launch_config(
                            kk as u32, n as u32, m as u32,
                        ),
                    ),
                ] {
                    let Some(config) = config else { continue };
                    let reps = 4;
                    let run = || {
                        for layer in &stack.layers {
                            let Product::Step { at, .. } = pick(layer, part) else {
                                panic!("a step product")
                            };
                            launch(
                                function,
                                Some(config),
                                &[
                                    Arg::U64(*at),
                                    Arg::Ptr(&x),
                                    Arg::Ptr(&out),
                                    Arg::U32(kk as u32),
                                    Arg::U32(n as u32),
                                    Arg::U32(m as u32),
                                ],
                                stream,
                            )
                            .expect("launch");
                        }
                    };
                    run();
                    stream.synchronize().expect("sync");
                    let start = std::time::Instant::now();
                    for _ in 0..reps {
                        run();
                    }
                    stream.synchronize().expect("sync");
                    let us =
                        start.elapsed().as_secs_f64() * 1e6 / (reps * stack.layers.len()) as f64;
                    line += &format!("  {tile} {us:6.1} us {:4.0} GB/s", bytes / (us * 1e3));
                }
                eprintln!("{line}");
            }
        }
    }
}

/// **The served engine answers a row alone as in any call** ([`VoxEngine`], the plugin's road): a one-budget pool mapped
/// as the host's rows name blocks, the station sentence in seat 3 stepped four patches alone and as the sixth row of a
/// call of eight seats (other prompts, seeds and CFG weights), its samples and stop flags bit for bit, each walk the
/// first work of its seat's next call; its first patch within the guard's bounds of the oracle.
#[test]
#[ignore = "a card test: reads the voxcpm2 release and upstream's dump from the test models' directory"]
fn the_served_engine_answers_a_row_alone_as_in_any_call() {
    served_row_alone_as_in_any_call(RELEASE);
}

/// **The served engine answers a row alone as in any call on the `Q4_K` release**, bit for bit.
#[test]
#[ignore = "a card test: reads the voxcpm2 Q4_K release and upstream's dump from the test models' directory"]
fn the_served_engine_answers_a_row_alone_as_in_any_call_on_the_q4k_release() {
    served_row_alone_as_in_any_call(Q4K_RELEASE);
}

fn served_row_alone_as_in_any_call(release: &str) {
    const SEATS: usize = 8;
    const BLOCKS: usize = 32;
    let run = |count: usize| -> (Vec<VoxPatch>, Vec<f32>) {
        let bench = bench_of(release);
        let (case, latent, frames) = (
            &bench.case,
            bench.model.shape.latent_width,
            bench.model.shape.patch_frames,
        );
        let station = prompt_ids(&bench.oracle, &case.ids());
        let shape = &bench.oracle.shape;
        let prompt = SpeechPrompt::build(
            &case.ids(),
            &Voice::None,
            shape.special,
            shape.patch_values(),
        );
        let mut seat = bench
            .oracle
            .prefill(&prompt, &request_of(case))
            .expect("a seat");
        let mut noise0 = vec![0.0f32; latent * frames];
        flow::patch_noise(case.seed, 0, &mut noise0);
        let oracle_samples = bench
            .oracle
            .step(&mut seat)
            .expect("the oracle's patch")
            .samples;
        let mut engine =
            VoxEngine::new(bench.model, SEATS, (SEATS * BLOCKS, BLOCKS), true).expect("the engine");
        // seat q's blocks run downward from the pool's top, so rows name blocks out of order
        for q in 0..SEATS {
            let row: Vec<u32> = (0..BLOCKS)
                .map(|b| (SEATS * BLOCKS - 1 - (q * BLOCKS + b)) as u32)
                .collect();
            engine.set_table_row(q, &row).expect("a row");
        }
        let steps = flow::schedule(flow::DEFAULT_STEPS);
        // seat 3 is the station sentence; the others step beside it in a call of `count`
        let others: Vec<usize> = (0..SEATS).filter(|q| *q != 3).take(count - 1).collect();
        for &q in std::iter::once(&3).chain(&others) {
            let ids = if q == 3 {
                station.clone()
            } else {
                station[q..].to_vec()
            };
            let positions: Vec<Position> = ids.iter().map(|id| Position::Text(*id)).collect();
            let cfg = if q == 3 {
                flow::DEFAULT_CFG
            } else {
                1.5 + 0.1 * q as f32
            };
            engine.acquire_state(q).expect("a record");
            engine
                .prefill(&[VoxPrompt {
                    slot: q,
                    positions: &positions,
                    latents: &[],
                    steps: &steps,
                    cfg,
                    patches: (2, 40),
                }])
                .expect("the prompt");
        }
        let mut answers = Vec::new();
        for p in 0..4u32 {
            let noises: Vec<Vec<f32>> = (0..SEATS)
                .map(|q| {
                    let mut own = vec![0.0f32; latent * frames];
                    flow::patch_noise(
                        case.seed + if q == 3 { 0 } else { 17 * q as u64 },
                        p,
                        &mut own,
                    );
                    own
                })
                .collect();
            let mut order: Vec<usize> = others.clone();
            order.insert(order.len().min(5), 3);
            let rows: Vec<VoxRow<'_>> = order
                .iter()
                .map(|&q| VoxRow {
                    slot: q,
                    patch: p,
                    noise: &noises[q],
                })
                .collect();
            let answered = engine.step(&rows).expect("the call");
            let at = order.iter().position(|q| *q == 3).expect("seat 3");
            answers.push(answered[at].clone().expect("seat 3's patch"));
        }
        (answers, oracle_samples)
    };
    let (alone, oracle) = run(1);
    let first = error(&alone[0].samples, &oracle);
    eprintln!(
        "alone: the first patch's samples {first:.3e} from the oracle; stops {:?}",
        alone.iter().map(|a| a.stop).collect::<Vec<_>>()
    );
    assert!(first < 5e-2);
    let (batch, _) = run(SEATS);
    for (p, (a, b)) in alone.iter().zip(&batch).enumerate() {
        assert_eq!(a.stop, b.stop, "p{p:04}'s stop");
        assert!(
            a.samples
                .iter()
                .zip(&b.samples)
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "p{p:04}: seat 3 beside seven others"
        );
    }
    eprintln!("seat 3 as the sixth row of eight: four patches bit for bit its own");
}

/// **A packed prompt pass is each seat's own** (ABI 88, check 71 on the card): four prompts (the station sentence over
/// and over past a pass, so the pass's 128-row cut falls inside a seat; a voice prompt of six latent patches; two shorter texts at
/// other CFG weights) prefilled one call a seat, and in one call in another order. Each seat's first two patches, stepped
/// alone, are bit for bit the same; a call naming a seat twice or a seat that holds a request is refused whole.
#[test]
#[ignore = "a card test: reads the voxcpm2 release and upstream's dump from the test models' directory"]
fn a_packed_prompt_is_each_seats_own() {
    const SEATS: usize = 4;
    const BLOCKS: usize = 64;
    let run = |packed: bool| -> Vec<Vec<VoxPatch>> {
        let bench = bench();
        let (case, latent, frames, patch) = (
            &bench.case,
            bench.model.shape.latent_width,
            bench.model.shape.patch_frames,
            bench.model.shape.patch_values(),
        );
        let shape = &bench.oracle.shape;
        let station = SpeechPrompt::build(&case.ids(), &Voice::None, shape.special, patch);
        let mut source = bench
            .oracle
            .prefill(&station, &request_of(case))
            .expect("a seat");
        let made: Vec<f32> = (0..6)
            .flat_map(|_| bench.oracle.step(&mut source).expect("a patch").latents)
            .collect();
        let voice = Voice::Both {
            reference: made[..3 * patch].to_vec(),
            prompt: made[3 * patch..].to_vec(),
        };
        let voiced = SpeechPrompt::build(&case.ids(), &voice, shape.special, patch);
        let ids = case.ids();
        let long: Vec<u32> = (0..PROMPT_CHUNK / ids.len() + 2)
            .flat_map(|_| ids.clone())
            .collect();
        let long = SpeechPrompt::build(&long, &Voice::None, shape.special, patch);
        let texts: Vec<Position> = station.positions[3..].to_vec();
        let shorter: Vec<Position> = station.positions[5..].to_vec();
        let mut engine =
            VoxEngine::new(bench.model, SEATS, (SEATS * BLOCKS, BLOCKS), true).expect("the engine");
        for q in 0..SEATS {
            let row: Vec<u32> = (0..BLOCKS)
                .map(|b| (SEATS * BLOCKS - 1 - (q * BLOCKS + b)) as u32)
                .collect();
            engine.set_table_row(q, &row).expect("a row");
            engine.acquire_state(q).expect("a record");
        }
        let steps = flow::schedule(flow::DEFAULT_STEPS);
        let prompts = [
            VoxPrompt {
                slot: 0,
                positions: &long.positions,
                latents: &[],
                steps: &steps,
                cfg: flow::DEFAULT_CFG,
                patches: (2, 40),
            },
            VoxPrompt {
                slot: 1,
                positions: &voiced.positions,
                latents: &voiced.latents,
                steps: &steps,
                cfg: flow::DEFAULT_CFG,
                patches: (2, 40),
            },
            VoxPrompt {
                slot: 2,
                positions: &texts,
                latents: &[],
                steps: &steps,
                cfg: 1.7,
                patches: (2, 40),
            },
            VoxPrompt {
                slot: 3,
                positions: &shorter,
                latents: &[],
                steps: &steps,
                cfg: 2.3,
                patches: (2, 40),
            },
        ];
        assert!(
            long.positions.len() > PROMPT_CHUNK,
            "the long prompt crosses a pass"
        );
        if packed {
            assert!(
                engine.prefill(&[prompts[2], prompts[2]]).is_err(),
                "a seat named twice"
            );
            engine
                .prefill(&[prompts[2], prompts[0], prompts[3], prompts[1]])
                .expect("the packed prompts");
            assert!(
                engine.prefill(&[prompts[1]]).is_err(),
                "a seat that holds a request"
            );
        } else {
            for prompt in &prompts {
                engine
                    .prefill(std::slice::from_ref(prompt))
                    .expect("a prompt alone");
            }
        }
        (0..SEATS)
            .map(|q| {
                (0..2_u32)
                    .map(|p| {
                        let mut noise = vec![0.0f32; latent * frames];
                        flow::patch_noise(case.seed + 17 * q as u64, p, &mut noise);
                        engine
                            .step(&[VoxRow {
                                slot: q,
                                patch: p,
                                noise: &noise,
                            }])
                            .expect("the call")
                            .remove(0)
                            .expect("the patch")
                    })
                    .collect()
            })
            .collect()
    };
    let alone = run(false);
    let packed = run(true);
    for (q, (a, b)) in alone.iter().zip(&packed).enumerate() {
        for (p, (a, b)) in a.iter().zip(b).enumerate() {
            assert_eq!(a.stop, b.stop, "seat {q} p{p}'s stop");
            assert!(
                a.samples
                    .iter()
                    .zip(&b.samples)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "seat {q} p{p}: packed against alone"
            );
        }
    }
    eprintln!(
        "four prompts packed in one call: each seat's two patches bit for bit its prompt's alone"
    );
}

/// **The price holds what the engine takes of the card** (ADR-0069's one budget): the model and its engine of 32 seats
/// built from the release (the build records the whole graph budget), as the working-set words price them from its
/// metadata alone, measured by the process's card memory over the build: a unified card's reading held to the count, a
/// discrete card's fall held under it (the kernels' modules, which the price names nothing for, inside it).
#[test]
#[ignore = "a card test: reads the VoxCPM2 Q8_0 release from the test models' directory"]
fn the_price_holds_the_engines_card_bytes() {
    const SEATS: usize = 32;
    let path = tenta_test_models::cached(RELEASE);
    let (artifact, _) = tenta_serving::voxcpm2_artifact::artifact_from_path(Path::new(&path))
        .expect("the artifact");
    let (card, target) = open_card();
    let price =
        VoxPrice::of(&artifact.metadata, Some(target), card.info().integrated).expect("the price");
    let mut file = GgufTensors::open(Path::new(&path)).expect("the release");
    let arena = ResidentArena::of_gguf(&mut file).expect("the arena");
    let (_, _, span) = admitted(&artifact.metadata).expect("the planes");
    let before = card.audit_before();
    let model = VoxModel::load(&card, target, &artifact.metadata, &arena.bytes).expect("the model");
    let budget = model.graph_budget();
    let engine = VoxEngine::new(model, SEATS, (SEATS * 129, 129), true).expect("the engine");
    eprintln!(
        "priced: weights {} steps {} graphs {} (the card's span {} of the image's {})",
        price.weights,
        price.steps,
        price.graphs,
        span.bytes(),
        tenta_execution_artifact::vox_weight_length(&artifact.metadata).expect("the span")
    );
    eprintln!(
        "held: {} (the ledger backs {})",
        engine.held_bytes(),
        card.ledger().backed()
    );
    // the build records the default schedule's graphs for every round of 1 to its seats: those graphs are counted
    let counted =
        price.weights + price.steps + budget.bytes_of(engine.graph_nodes(), engine.graphs());
    let taken = before.map(|before| card.audit_fall(before));
    crate::engine::held::check_count_against_the_card(&card, before, counted);
    if let Some(taken) = taken
        && !card.info().integrated
    {
        assert!(
            taken <= price.weights + price.steps + price.graphs,
            "a discrete card took {taken} bytes over the build, past its price"
        );
    }
    assert!(
        engine.held_bytes() <= price.weights + price.steps,
        "the ledger holds no more than the price"
    );
    drop(engine);
}

/// **A patch named again across a pass's cut counts in the pass it lands in** (the review of 963bbe2b8, its High 1; check 71
/// on the card): a text seat of 703 positions, then a seat whose audio positions name patches 0, 0, 1, ..., 140, so the
/// pass's 704-row cut falls between the two names of patch 0 and the second pass holds 141 patches unless the cut makes
/// room for them. Packed in one call the two are each seat's own prompt alone, bit for bit over two patches, with
/// finite latents at the pass boundary.
#[test]
#[ignore = "a card test: reads the voxcpm2 release and upstream's dump from the test models' directory"]
fn a_patch_named_again_across_a_pass_cut_counts_in_its_pass() {
    const SEATS: usize = 2;
    const BLOCKS: usize = 64;
    const PATCHES: u32 = 141;
    let run = |packed: bool| -> Vec<Vec<VoxPatch>> {
        let bench = bench();
        let (case, latent, frames, patch) = (
            &bench.case,
            bench.model.shape.latent_width,
            bench.model.shape.patch_frames,
            bench.model.shape.patch_values(),
        );
        let ids = case.ids();
        let text: Vec<Position> = (0..PROMPT_CHUNK - 1)
            .map(|at| Position::Text(ids[at % ids.len()]))
            .collect();
        let mut voiced: Vec<Position> = vec![Position::Audio(0)];
        voiced.extend((0..PATCHES).map(Position::Audio));
        voiced.extend(ids.iter().map(|&id| Position::Text(id)));
        let latents: Vec<f32> = (0..PATCHES as usize * patch)
            .map(|at| ((at as f32) * 0.013).sin() * 0.5)
            .collect();
        let mut engine =
            VoxEngine::new(bench.model, SEATS, (SEATS * BLOCKS, BLOCKS), true).expect("the engine");
        for q in 0..SEATS {
            let row: Vec<u32> = (0..BLOCKS).map(|b| (q * BLOCKS + b) as u32).collect();
            engine.set_table_row(q, &row).expect("a row");
            engine.acquire_state(q).expect("a record");
        }
        let steps = flow::schedule(flow::DEFAULT_STEPS);
        let prompts = [
            VoxPrompt {
                slot: 0,
                positions: &text,
                latents: &[],
                steps: &steps,
                cfg: flow::DEFAULT_CFG,
                patches: (2, 40),
            },
            VoxPrompt {
                slot: 1,
                positions: &voiced,
                latents: &latents,
                steps: &steps,
                cfg: flow::DEFAULT_CFG,
                patches: (2, 40),
            },
        ];
        if packed {
            engine.prefill(&prompts).expect("the packed prompts");
        } else {
            for prompt in &prompts {
                engine
                    .prefill(std::slice::from_ref(prompt))
                    .expect("a prompt alone");
            }
        }
        (0..SEATS)
            .map(|q| {
                (0..2_u32)
                    .map(|p| {
                        let mut noise = vec![0.0f32; latent * frames];
                        flow::patch_noise(case.seed + 17 * q as u64, p, &mut noise);
                        engine
                            .step(&[VoxRow {
                                slot: q,
                                patch: p,
                                noise: &noise,
                            }])
                            .expect("the call")
                            .remove(0)
                            .expect("the patch")
                    })
                    .collect()
            })
            .collect()
    };
    let alone = run(false);
    let packed = run(true);
    for (q, (a, b)) in alone.iter().zip(&packed).enumerate() {
        for (p, (a, b)) in a.iter().zip(b).enumerate() {
            assert_eq!(a.stop, b.stop, "seat {q} p{p}'s stop");
            assert!(
                a.samples.iter().all(|x| x.is_finite())
                    && a.samples
                        .iter()
                        .zip(&b.samples)
                        .all(|(x, y)| x.to_bits() == y.to_bits()),
                "seat {q} p{p}: packed against alone"
            );
        }
    }
    eprintln!(
        "a patch named again across the cut: both seats' two patches bit for bit their prompts' alone"
    );
}

/// **What a build's recorded graphs take of the card** (diagnostic; the GB10's rows of [`super::graph_budget`]): the model
/// and an engine of `seats` seats, the build recording the default schedule's graphs for every round of 1 to its seats
/// (two graphs a seat), alone in its process; the card's reading over the load and the build less the ledger's count of the
/// build's buffers is the graphs' part, said against their nodes and their count.
fn graphs_card_bytes(release: &str, seats: usize) {
    let path = tenta_test_models::cached(release);
    let (artifact, _) = tenta_serving::voxcpm2_artifact::artifact_from_path(Path::new(&path))
        .expect("the artifact");
    let (card, target) = open_card();
    let price =
        VoxPrice::of(&artifact.metadata, Some(target), card.info().integrated).expect("the price");
    let mut file = GgufTensors::open(Path::new(&path)).expect("the release");
    let arena = ResidentArena::of_gguf(&mut file).expect("the arena");
    let before = card.audit_before();
    let model = VoxModel::load(&card, target, &artifact.metadata, &arena.bytes).expect("the model");
    let engine = VoxEngine::new(model, seats, (32 * 129, 129), true).expect("the engine");
    let taken = before.map(|before| card.audit_fall(before));
    let counted = price.weights + price.steps;
    eprintln!(
        "{release} seats {seats}: graphs {} nodes {} card_took {taken:?} counted_without_graphs {counted} graphs_part {:?}",
        engine.graphs(),
        engine.graph_nodes(),
        taken.map(|taken| i128::from(taken) - i128::from(counted)),
    );
}

#[test]
#[ignore = "a card test (diagnostic): reads the VoxCPM2 Q8_0 release from the test models' directory"]
fn the_graphs_card_bytes_at_one_seat() {
    graphs_card_bytes(RELEASE, 1);
}

#[test]
#[ignore = "a card test (diagnostic): reads the VoxCPM2 Q8_0 release from the test models' directory"]
fn the_graphs_card_bytes_at_32_seats() {
    graphs_card_bytes(RELEASE, 32);
}

#[test]
#[ignore = "a card test (diagnostic): reads the VoxCPM2 Q4_K release from the test models' directory"]
fn the_graphs_card_bytes_at_32_seats_on_the_q4k_release() {
    graphs_card_bytes(Q4K_RELEASE, 32);
}

/// **The recorded graphs hold their budget across a replacement** (the review of 963bbe2b8, its High 2): an engine of 32
/// seats records the default schedule's 64 graphs at its build, every one kept, their nodes the target's budget's
/// ([`super::graph_budget`], counted on the card) and their count [`super::GRAPHS`]; 16 seats under it replay them, then 16 seats under a 32-step
/// schedule record a patch graph of 16 seats in their place. The nodes held never pass the budget, and the card holds no
/// more after the replacement than before it: a graph is instantiated only once the graphs it replaces are gone.
#[test]
#[ignore = "a card test: reads the voxcpm2 release and upstream's dump from the test models' directory"]
fn the_graphs_hold_their_budget_across_a_replacement() {
    graphs_hold_their_budget(RELEASE);
}

/// **The `Q4_K` release's graphs hold the same budget**: its default build records no more than the Q8 release's nodes.
#[test]
#[ignore = "a card test: reads the voxcpm2 release and upstream's dump from the test models' directory"]
fn the_graphs_hold_their_budget_across_a_replacement_on_the_q4k_release() {
    graphs_hold_their_budget(Q4K_RELEASE);
}

fn graphs_hold_their_budget(release: &str) {
    const SEATS: usize = 32;
    const BLOCKS: usize = 16;
    let bench = bench_of(release);
    let (case, latent, frames, patch) = (
        &bench.case,
        bench.model.shape.latent_width,
        bench.model.shape.patch_frames,
        bench.model.shape.patch_values(),
    );
    let card = Arc::clone(bench.model.card());
    let budget = bench.model.graph_budget().nodes;
    let station = SpeechPrompt::build(&case.ids(), &Voice::None, bench.oracle.shape.special, patch);
    let before = card.audit_before();
    let mut engine =
        VoxEngine::new(bench.model, SEATS, (SEATS * BLOCKS, BLOCKS), true).expect("the engine");
    let built = before.map(|before| card.audit_fall(before));
    let (patches, walks) = engine.recorded_nodes();
    eprintln!("the build's patch graphs (schedule, seats, nodes): {patches:?}");
    eprintln!("the build's walk graphs (seats, nodes): {walks:?}");
    eprintln!(
        "the build's graphs: {} nodes of the budget's {}",
        engine.graph_nodes(),
        budget
    );
    assert_eq!(
        (patches.len(), walks.len()),
        (SEATS, SEATS),
        "every default graph kept"
    );
    // the budget is the Q8 release's default graphs' nodes as the card counts them; the `Q4_K` release's are no more (on
    // the GB10 its 12 to 14 seats' patch graphs take no short tail beside the wide tile: 41,696 nodes)
    let nodes = engine.graph_nodes();
    assert_eq!(engine.graphs(), super::GRAPHS, "the default graphs' count");
    assert!(
        nodes <= budget && (release != RELEASE || nodes == budget),
        "the build's {nodes} nodes against the budget's {budget}"
    );
    for q in 0..SEATS {
        let row: Vec<u32> = (0..BLOCKS).map(|b| (q * BLOCKS + b) as u32).collect();
        engine.set_table_row(q, &row).expect("a row");
        engine.acquire_state(q).expect("a record");
    }
    // half the seats under the default schedule, half under 32 steps: the first half's rounds replay the build's graphs
    // and map whatever a round maps, the second's record a 32-step patch graph of 16 seats in their place
    let (default_steps, long_steps) = (flow::schedule(flow::DEFAULT_STEPS), flow::schedule(32));
    let prompts: Vec<VoxPrompt<'_>> = (0..SEATS)
        .map(|slot| VoxPrompt {
            slot,
            positions: &station.positions,
            latents: &[],
            steps: if slot < SEATS / 2 {
                &default_steps
            } else {
                &long_steps
            },
            cfg: flow::DEFAULT_CFG,
            patches: (3, 40),
        })
        .collect();
    engine.prefill(&prompts).expect("the prompts");
    let noises: Vec<Vec<f32>> = (0..SEATS)
        .map(|q| {
            let mut noise = vec![0.0f32; latent * frames];
            flow::patch_noise(case.seed + q as u64, 0, &mut noise);
            noise
        })
        .collect();
    let round = |engine: &mut VoxEngine, seats: std::ops::Range<usize>, patch: u32| {
        let rows: Vec<VoxRow<'_>> = seats
            .map(|slot| VoxRow {
                slot,
                patch,
                noise: &noises[slot],
            })
            .collect();
        for answer in engine.step(&rows).expect("the round") {
            answer.expect("a patch");
        }
    };
    for patch in 0..2_u32 {
        round(&mut engine, 0..SEATS / 2, patch);
    }
    let replayed = before.map(|before| card.audit_fall(before));
    let kept = engine.graph_nodes();
    for patch in 0..2_u32 {
        round(&mut engine, SEATS / 2..SEATS, patch);
    }
    let after = before.map(|before| card.audit_fall(before));
    let (patches, walks) = engine.recorded_nodes();
    eprintln!(
        "after the 32-step rounds: {} nodes (most at once {}), patch graphs {patches:?}, walk graphs {walks:?}; the card \
         took {built:?} at the build, {replayed:?} after the default rounds and {after:?} after the replacement",
        engine.graph_nodes(),
        engine.most_graph_nodes()
    );
    assert_eq!(
        kept, nodes,
        "the default rounds replayed the build's graphs"
    );
    assert!(
        patches
            .iter()
            .any(|((_, seats), nodes)| *seats == SEATS / 2 && *nodes > 1_403)
            && patches.len() < SEATS,
        "the 32-step graph replaced default ones"
    );
    assert!(engine.most_graph_nodes() <= budget && engine.graphs() <= super::GRAPHS);
    if let (Some(replayed), Some(after)) = (replayed, after)
        && card.info().integrated
        && replayed > 0
    {
        assert!(
            after <= replayed + crate::engine::held::READING_OVER_COUNT,
            "the card took {after} after the replacement, {replayed} before it"
        );
    }
}

/// **A prompt timed** (diagnostic): one seat's text prompt of 32 to 640 positions through the served engine's prompt
/// pass, then its first patch, each the wall time of its call (the pass synchronises).
#[test]
#[ignore = "a card test (diagnostic timing)"]
fn a_prompt_timed() {
    const SEATS: usize = 4;
    const BLOCKS: usize = 64;
    let bench = bench();
    let (case, latent, frames, patch) = (
        &bench.case,
        bench.model.shape.latent_width,
        bench.model.shape.patch_frames,
        bench.model.shape.patch_values(),
    );
    let special = bench.oracle.shape.special;
    let ids = case.ids();
    let built = std::time::Instant::now();
    let mut engine =
        VoxEngine::new(bench.model, SEATS, (SEATS * BLOCKS, BLOCKS), true).expect("the engine");
    eprintln!(
        "the engine of {SEATS} seats built in {:.0} ms (its default graphs recorded)",
        built.elapsed().as_secs_f64() * 1e3
    );
    for q in 0..SEATS {
        let row: Vec<u32> = (0..BLOCKS).map(|b| (q * BLOCKS + b) as u32).collect();
        engine.set_table_row(q, &row).expect("a row");
    }
    let steps = flow::schedule(flow::DEFAULT_STEPS);
    let mut noise = vec![0.0f32; latent * frames];
    flow::patch_noise(case.seed, 0, &mut noise);
    for want in [32usize, 128, 160, 176, 192, 256, 384, 512, 640] {
        let long: Vec<u32> = ids.iter().copied().cycle().take(want).collect();
        let prompt = SpeechPrompt::build(&long, &Voice::None, special, patch);
        let (mut pass, mut first) = (Vec::new(), Vec::new());
        for rep in 0..6 {
            let q = rep % SEATS;
            engine.acquire_state(q).expect("a record");
            let begin = std::time::Instant::now();
            engine
                .prefill(&[VoxPrompt {
                    slot: q,
                    positions: &prompt.positions,
                    latents: &[],
                    steps: &steps,
                    cfg: flow::DEFAULT_CFG,
                    patches: (2, 40),
                }])
                .expect("the prompt");
            let prompted = begin.elapsed().as_secs_f64() * 1e3;
            engine
                .step(&[VoxRow {
                    slot: q,
                    patch: 0,
                    noise: &noise,
                }])
                .expect("the call")
                .remove(0)
                .expect("the patch");
            let stepped = begin.elapsed().as_secs_f64() * 1e3 - prompted;
            engine.release(q).expect("the release");
            if rep > 0 {
                pass.push(prompted);
                first.push(stepped);
            }
        }
        let span = |v: &[f64]| {
            let (lo, hi) = v
                .iter()
                .fold((f64::MAX, 0.0f64), |(a, b), x| (a.min(*x), b.max(*x)));
            format!("{lo:.2}-{hi:.2}")
        };
        eprintln!(
            "{:4} positions: the prompt {} ms, its first patch {} ms",
            prompt.positions.len(),
            span(&pass),
            span(&first)
        );
    }
}

/// A prompt pass past a multiple of 128 rows by a short tail runs the whole 128s wide and the tail alone, only where the
/// 128s fit one wave and the tail would add a second (the GB10's 48 multiprocessors).
#[test]
fn a_short_tail_runs_beside_the_wide_tile_where_it_saves_a_wave() {
    use super::{pairs_rows, wide_before_a_tail};
    let gb10 = pairs_rows(Target::Sm121a);
    // the LMs' o (2,048 x 2,048) and down (2,048 x 6,144): 64 blocks against 48
    assert_eq!(wide_before_a_tail(gb10, 2048, 2048, 385, 48), Some(384));
    assert_eq!(wide_before_a_tail(gb10, 2048, 6144, 400, 48), Some(384));
    // gate|up (12,288 rows): its 128s take six waves already, so the tail's read of the plane would cost more
    assert_eq!(wide_before_a_tail(gb10, 12_288, 2048, 385, 48), None);
    assert_eq!(wide_before_a_tail(gb10, 12_288, 2048, 129, 48), None);
    // the DiT's qkv (2,560 rows) at 12 seats: one wave of 40 blocks, 60 with the tail
    assert_eq!(wide_before_a_tail(gb10, 2560, 1024, 264, 48), Some(256));
    // the DiT's gate|up (8,192 rows) at 8 and 12 seats: two and three waves already
    assert_eq!(wide_before_a_tail(gb10, 8192, 1024, 176, 48), None);
    assert_eq!(wide_before_a_tail(gb10, 8192, 1024, 264, 48), None);
    // qkv (2,560 rows): two waves either way
    assert_eq!(wide_before_a_tail(gb10, 2560, 2048, 385, 48), None);
    // a tail past 64 tokens, a whole 128, the pairs tile's reach
    assert_eq!(wide_before_a_tail(gb10, 2048, 2048, 449, 48), None);
    assert_eq!(wide_before_a_tail(gb10, 2048, 2048, 512, 48), None);
    assert_eq!(wide_before_a_tail(gb10, 2048, 2048, 128, 48), None);
    // the 3090's pairs tiles run every plane to 512 tokens, so nothing runs wide behind a tail there; past 512 its LMs'
    // planes do where a tail adds a wave on 82 multiprocessors (the o and down at 641: 96 blocks against 80)
    let sm86 = pairs_rows(Target::Sm86);
    for m in [129, 257, 385, 449, 511] {
        for (n, k) in [
            (2048, 2048),
            (2048, 6144),
            (12_288, 2048),
            (2560, 2048),
            (8192, 1024),
        ] {
            assert_eq!(
                wide_before_a_tail(sm86, n, k, m, 82),
                None,
                "n {n} k {k} m {m}"
            );
        }
    }
    assert_eq!(wide_before_a_tail(sm86, 2048, 2048, 641, 82), Some(640));
    assert_eq!(wide_before_a_tail(sm86, 2048, 6144, 641, 82), Some(640));
    assert_eq!(wide_before_a_tail(sm86, 12_288, 2048, 513, 82), None);
    assert_eq!(wide_before_a_tail(sm86, 8192, 1024, 641, 82), None);
}

/// **The pairs tiles' rows by target pick what each target measured** ([`super::pairs_step`]): the GB10's planes leave the
/// pairs tiles past 128 tokens (the LMs' o and down past 176), its half tile on 1,024 rows alone; the 3090's LM planes keep them to 512 and every other
/// plane to 704, the half tile to 256 tokens on 2,560 rows and to 512 on 1,024.
#[test]
fn the_pairs_rows_pick_each_targets_tiles() {
    use super::{PairsTile, pairs_rows, pairs_step};
    let gb10 = pairs_rows(Target::Sm121a);
    assert_eq!(pairs_rows(Target::Sm89), gb10);
    assert_eq!(pairs_step(gb10, 2048, 2048, 128), Some(PairsTile::Pairs));
    assert_eq!(pairs_step(gb10, 2048, 2048, 129), Some(PairsTile::Pairs));
    assert_eq!(pairs_step(gb10, 2048, 6144, 176), Some(PairsTile::Pairs));
    assert_eq!(pairs_step(gb10, 2048, 2048, 177), None);
    assert_eq!(pairs_step(gb10, 2560, 2048, 129), None);
    assert_eq!(pairs_step(gb10, 12_288, 2048, 128), None);
    assert_eq!(pairs_step(gb10, 2560, 1024, 88), Some(PairsTile::Pairs));
    assert_eq!(pairs_step(gb10, 2560, 1024, 176), None);
    assert_eq!(pairs_step(gb10, 8192, 1024, 128), Some(PairsTile::Pairs));
    assert_eq!(pairs_step(gb10, 8192, 1024, 176), None);
    assert_eq!(pairs_step(gb10, 1024, 2048, 176), Some(PairsTile::Half));
    assert_eq!(pairs_step(gb10, 8192, 1024, 352), None);
    assert_eq!(pairs_step(gb10, 1024, 4096, 384), Some(PairsTile::Half));
    assert_eq!(pairs_step(gb10, 1024, 4096, 385), None);
    let sm86 = pairs_rows(Target::Sm86);
    assert_eq!(pairs_step(sm86, 2560, 2048, 256), Some(PairsTile::Half));
    assert_eq!(pairs_step(sm86, 2560, 2048, 257), Some(PairsTile::Pairs));
    assert_eq!(pairs_step(sm86, 12_288, 2048, 128), Some(PairsTile::Pairs));
    assert_eq!(pairs_step(sm86, 12_288, 2048, 512), Some(PairsTile::Pairs));
    assert_eq!(pairs_step(sm86, 12_288, 2048, 513), None);
    assert_eq!(pairs_step(sm86, 2048, 6144, 385), Some(PairsTile::Pairs));
    assert_eq!(pairs_step(sm86, 2048, 6144, 641), None);
    assert_eq!(pairs_step(sm86, 1024, 4096, 512), Some(PairsTile::Half));
    assert_eq!(pairs_step(sm86, 1024, 4096, 513), Some(PairsTile::Pairs));
    assert_eq!(pairs_step(sm86, 8192, 1024, 704), Some(PairsTile::Pairs));
    assert_eq!(pairs_step(sm86, 8192, 1024, 705), None);
    // the long pairs tile on sm_86's 82 SMs where the pairs tile takes more than 4/3 of its waves, on planes of at most
    // 8,192 rows of at most 2,048 columns; never on the GB10, nor on sm_86's `Q4_K` planes
    let long = |n, k, m| super::pairs_long(sm86, n, k, m, 82);
    assert!(long(8192, 1024, 88) && long(8192, 1024, 176) && long(8192, 1024, 385));
    assert!(!long(8192, 1024, 128) && !long(8192, 1024, 257) && !long(8192, 1024, 704));
    assert!(long(2560, 2048, 257) && long(2560, 1024, 352) && !long(2560, 2048, 385));
    assert!(long(2048, 2048, 352) && !long(1024, 4096, 704) && long(1024, 1024, 704));
    assert!(!long(12_288, 2048, 352) && !long(2048, 6144, 385));
    assert!(!super::pairs_long(gb10, 8192, 1024, 176, 48));
    assert!(!super::pairs_long(
        super::q4k_pairs_rows(Target::Sm86),
        8192,
        1024,
        176,
        82
    ));
    // sm_86's `Q4_K` row: the tiny tile never on a gate|up and to 22 tokens on 1,024 rows, the small tile to 176 on 1,024
    // rows, the short half tile to 256 on 2,560 rows and to 704 on 1,024, never the half tile, the pairs tile to 704
    let (tiny, q4k) = (
        super::q4k_tiny_rows(Target::Sm86),
        super::q4k_pairs_rows(Target::Sm86),
    );
    assert!(super::tiny_step(tiny, 2048, 6144, 8) && !super::tiny_step(tiny, 2048, 6144, 12));
    assert!(!super::tiny_step(tiny, 8192, 1024, 1) && !super::tiny_step(tiny, 12_288, 2048, 1));
    assert!(super::tiny_step(tiny, 1024, 4096, 22) && !super::tiny_step(tiny, 2560, 1024, 22));
    assert!(super::small_step(q4k, 1024, 176) && !super::small_step(q4k, 1024, 177));
    assert!(super::small_step(q4k, 8192, 64) && !super::small_step(q4k, 2560, 88));
    assert!(super::small_step(sm86, 1024, 96) && !super::small_step(sm86, 1024, 97));
    assert_eq!(pairs_step(q4k, 2560, 1024, 176), Some(PairsTile::HalfShort));
    assert_eq!(pairs_step(q4k, 2560, 2048, 257), Some(PairsTile::Pairs));
    assert_eq!(pairs_step(q4k, 1024, 4096, 704), Some(PairsTile::HalfShort));
    assert_eq!(pairs_step(q4k, 12_288, 2048, 704), Some(PairsTile::Pairs));
    assert_eq!(pairs_step(q4k, 2048, 6144, 641), Some(PairsTile::Pairs));
    // the short half tile: on sm_86 to 128 tokens on 2,560 rows and to 256 on 1,024; never on the GB10
    assert_eq!(pairs_step(sm86, 2560, 1024, 88), Some(PairsTile::HalfShort));
    assert_eq!(
        pairs_step(sm86, 2048, 6144, 128),
        Some(PairsTile::HalfShort)
    );
    assert_eq!(pairs_step(sm86, 2560, 2048, 129), Some(PairsTile::Half));
    assert_eq!(
        pairs_step(sm86, 1024, 2048, 176),
        Some(PairsTile::HalfShort)
    );
    assert_eq!(
        pairs_step(sm86, 1024, 4096, 256),
        Some(PairsTile::HalfShort)
    );
    assert_eq!(pairs_step(sm86, 1024, 4096, 257), Some(PairsTile::Half));
    assert_eq!(pairs_step(sm86, 8192, 1024, 88), Some(PairsTile::Pairs));
    assert_eq!(pairs_step(gb10, 1024, 2048, 176), Some(PairsTile::Half));
}
