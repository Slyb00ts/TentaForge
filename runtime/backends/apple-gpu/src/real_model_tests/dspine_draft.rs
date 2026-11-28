// =============================================================================
// File: dspine_draft.rs
// Description: The DSpine draft pass's backbone on the Apple GPU beside the stock Qwen 3.8 27B Q4_K_M target (TF-P02-104, Apple port slice A3), on the target's own dumped features: each block's output-norm rows, the last bridge write's rows, rms and queries and every layer's residual stages against tenta-reference::dspine's forward; each seat's rows the same bits alone and beside the others; a slid ring answering what a whole one does; and what a pass costs at 1, 2, 4 and 8 seats.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib dspine_draft_pass -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **Inputs, all on this machine.** The published drafter (converted here at load time, at each MLP
//! encoding), the stock target, and the features slice A1 dumped from the target's own passes
//! (`apple-dspine-a1-acceptance-20261109.md`: `--diagnostics dump-features`, four chat prompts of
//! 6,370 to 8,466 tokens and 384 answer tokens each; [`DUMPS`] `2` to `5`, called p1 to p4 here).
//!
//! **The comparison** is a distance, not bits: per row `|device - reference| / |reference|` over a
//! row, the worst row of a block printed for every stage (as the AMD card test,
//! `amd-dspine-s3-20261109.md`). The reference runs with every product's input rounded to half
//! precision first (`inputs=half`), as the device's products read their tiles, and from the block's
//! embedding rows the device gathered (trace stage 0: the stock embedding is `Q4_K`, which the
//! reference does not decode, and its rows are the target's own whichever reads them).
//!
//! **The bound** for the `Q8_0` drafter is [`TOLERANCE`], 1 % of a row. What separates the device
//! from that reference is the device's own rounding beyond the half product inputs: the ring holds
//! keys and values in half precision (relative 2^-11 a value) where the reference keeps `f32`; the
//! matrix-unit attention reads half queries and multiplies half probabilities (2^-11 again); the
//! rotary table's angles are `f32` products (about 8e-4 rad at 8K positions, against the
//! reference's `f64`); and every sum is `f32` where the reference's are `f64`. Each is under 1e-3 of
//! a row and they do not compound past the five layers: AMD's card, under the same three roundings,
//! measured 1.43e-3 at worst (S3b). 1 % leaves the factor of seven a real fault would not: a wrong
//! mask, a swapped bridge row or a misplaced anchor moves a row by tens of percent. The MXFP4 W4A4
//! drafter is reported only: its activation quantization is discontinuous, and the reference moves
//! 16 % against itself between half and `f32` inputs (S3b).

use super::*;
use crate::hybrid::DflashImage;
use tenta_execution_artifact::{DSpineEncoding, DSpineShape};
use tenta_reference::dspine::{DSpineContext, DSpineReferenceDrafter, PlaneFormat, PlaneFormats};

/// Where slice A1's feature dumps are kept on this machine, relative to the repository's root:
/// git-ignored raw evidence of the main checkout (`evidence/TF-P02-104/raw/apple-dspine-a1/p1` to
/// `p4`, each `tokens.u32`, `features.f32` and `meta.txt`).
pub(super) const DUMPS: &str = "evidence/TF-P02-104/raw/apple-dspine-a1";
pub(super) const PROMPTS: [&str; 4] = ["p1", "p2", "p3", "p4"];

/// **The directory of slice A1's dumps**: under the repository's root (this crate's manifest is
/// three directories below it), or, in a worktree (`<main>/.claude/worktrees/<name>`), under the
/// main checkout's, since raw evidence is git-ignored and lives in the main checkout alone; `None`
/// when neither holds every prompt's tokens.
pub(super) fn dumps() -> Option<std::path::PathBuf> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let mut candidates = vec![root.join(DUMPS)];
    if let Some(main) = root
        .canonicalize()
        .ok()
        .and_then(|root| root.ancestors().nth(3).map(std::path::Path::to_path_buf))
    {
        candidates.push(main.join(DUMPS));
    }
    candidates.into_iter().find(|directory| {
        PROMPTS
            .iter()
            .all(|name| directory.join(name).join("tokens.u32").is_file())
    })
}
/// A block at the prompt's end and one two hundred tokens into the answer (AMD's 8,192 and 8,392).
const INTO_ANSWER: usize = 200;
/// The largest relative distance of a row from the reference, `Q8_0` drafter (module documentation).
const TOLERANCE: f64 = 0.01;
/// Positions one append carries, as a prompt pass of the target would.
const APPEND: usize = 256;
/// A ring that slides inside the dumps: the window and a block kept, one append of room.
const SLID_RING: (usize, usize) = (8_208 + APPEND + 16, 8_208);
/// The stages a layer leaves in the trace (after the embedding's stage 0).
const STAGES: [&str; 3] = ["attention", "mlp", "bridge"];

fn floats(path: &std::path::Path) -> Vec<f32> {
    std::fs::read(path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

/// One prompt's dump: its tokens, its features and where its prompt ends.
struct Dump {
    name: &'static str,
    tokens: Vec<u32>,
    features: Vec<f32>,
    prompt: usize,
}

impl Dump {
    fn read(name: &'static str) -> Self {
        let directory = dumps().expect("slice A1's dumps").join(name);
        let meta = std::fs::read_to_string(directory.join("meta.txt")).expect("the dump's meta");
        let prompt = meta
            .lines()
            .find_map(|line| line.strip_prefix("prompt_tokens="))
            .and_then(|value| value.parse().ok())
            .expect("prompt_tokens");
        let tokens = std::fs::read(directory.join("tokens.u32"))
            .expect("the dump's tokens")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        Self {
            name,
            tokens,
            features: floats(&directory.join("features.f32")),
            prompt,
        }
    }

    fn positions(&self) -> [usize; 2] {
        [self.prompt, self.prompt + INTO_ANSWER]
    }
}

/// The worst per-row relative distance of `device` from `reference`, rows of `width`.
fn worst_row(device: &[f32], reference: &[f32], width: usize) -> f64 {
    assert_eq!(device.len(), reference.len());
    device
        .chunks_exact(width)
        .zip(reference.chunks_exact(width))
        .map(|(a, b)| {
            let (mut distance, mut norm) = (0.0_f64, 0.0_f64);
            for (x, y) in a.iter().zip(b) {
                distance += (f64::from(*x) - f64::from(*y)).powi(2);
                norm += f64::from(*y).powi(2);
            }
            (distance / norm.max(f64::MIN_POSITIVE)).sqrt()
        })
        .fold(0.0, f64::max)
}

fn same_bits(left: &[f32], right: &[f32]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(a, b)| a.to_bits() == b.to_bits())
}

fn rows_equal(left: &crate::hybrid::DspineRows, right: &crate::hybrid::DspineRows) -> bool {
    same_bits(&left.normed, &right.normed)
        && same_bits(&left.raw, &right.raw)
        && same_bits(&left.rms, &right.rms)
        && same_bits(&left.query, &right.query)
        && match (&left.trace, &right.trace) {
            (Some(a), Some(b)) => same_bits(a, b),
            (None, None) => true,
            _ => false,
        }
}

/// One request's rows out of a pass of several, request `index` of `requests`.
fn request_rows(
    rows: &crate::hybrid::DspineRows,
    index: usize,
    requests: usize,
    shape: &DSpineShape,
) -> crate::hybrid::DspineRows {
    let (block, d, rank) = (shape.block_size, shape.model_dim, shape.rank);
    let part = |values: &[f32], width: usize| {
        values[index * block * width..(index + 1) * block * width].to_vec()
    };
    crate::hybrid::DspineRows {
        normed: part(&rows.normed, d),
        raw: part(&rows.raw, d),
        rms: part(&rows.rms, 1),
        query: part(&rows.query, rank),
        trace: rows.trace.as_ref().map(|trace| {
            let stage = requests * block * d;
            trace
                .chunks_exact(stage)
                .flat_map(|stage| stage[index * block * d..(index + 1) * block * d].to_vec())
                .collect()
        }),
    }
}

/// **Feeds `seat`'s context from `dump` up to `position`**, [`APPEND`] positions an append.
fn feed(
    hybrid: &mut crate::hybrid::HybridEngine,
    device: &crate::device::MetalDevice,
    seat: usize,
    dump: &Dump,
    width: usize,
    position: usize,
) -> crate::refusal::AppleResult<()> {
    loop {
        let first = hybrid.dspine_held(seat).unwrap_or(0);
        if first >= position {
            return Ok(());
        }
        let count = APPEND.min(position - first);
        hybrid.dspine_feed(
            device,
            seat,
            first,
            &dump.features[first * width..(first + count) * width],
            count,
        )?;
        if hybrid.dspine_held(seat) != Some(first + count) {
            return Err(crate::refusal::AppleRefusal::NotComputed(format!(
                "seat {seat}'s context did not follow an append at {first}"
            )));
        }
    }
}

/// **Feeds `seat` up to `position` through the planned appends** (the stash), one to five positions
/// a time in turn, going back three positions every 97 to rewrite a stretch already planned.
fn feed_stashed(
    hybrid: &mut crate::hybrid::HybridEngine,
    device: &crate::device::MetalDevice,
    seat: usize,
    dump: &Dump,
    width: usize,
    position: usize,
) -> crate::refusal::AppleResult<()> {
    let mut first = 0_usize;
    let mut turn = 0_usize;
    while first < position {
        let count = (1 + turn % 5).min(position - first);
        hybrid.dspine_feed_stashed(
            device,
            seat,
            first,
            &dump.features[first * width..(first + count) * width],
            count,
        )?;
        first += count;
        turn += 1;
        if turn.is_multiple_of(97) && first > 3 && first < position {
            first -= 3;
        }
    }
    if hybrid.dspine_held(seat) != Some(position) {
        return Err(crate::refusal::AppleRefusal::NotComputed(format!(
            "seat {seat}'s context did not follow the planned appends to {position}"
        )));
    }
    Ok(())
}

/// The reference's formats for the device's image of `mlp`: every other class `Q8_0`, every
/// product's input rounded to half.
fn reference_formats(mlp: DSpineEncoding) -> PlaneFormats {
    PlaneFormats {
        context: PlaneFormat::Q8_0,
        attention: PlaneFormat::Q8_0,
        mlp: match mlp {
            DSpineEncoding::Q8_0 => PlaneFormat::Q8_0,
            DSpineEncoding::Mxfp4 => PlaneFormat::Mxfp4W4a4,
        },
        bridge: PlaneFormat::Q8_0,
        half_inputs: true,
    }
}

/// **The DSpine draft pass's backbone on the stock target** (TF-P02-104 Apple port slice A3):
///
/// 1. For the `Q8_0` and the MXFP4 W4A4 drafter, each of the four prompts on its own seat, a block
///    at the prompt's end and 200 tokens into the answer: the output norm's rows, the last bridge
///    write's rows, rms and queries, and every layer's stages against the reference's (module
///    documentation); the `Q8_0` drafter within [`TOLERANCE`].
/// 2. **A seat's rows are its own**: the four seats drafted in one pass give each seat the bits it
///    drafted alone, every stage included, at both encodings (the one-path rule's permanent test).
/// 3. **A slid ring drafts what a whole one does**: p1 fed through a ring that slides inside its
///    positions gives the bits of the whole ring's draft at 200 tokens into the answer.
/// 4. What one draft pass costs at 1, 2, 4 and 8 seats (each seat a prompt's context at 200 tokens
///    into its answer; the trace off), wall and device time, the median of five after a warm-up,
///    without the head and with it at the served width (15 proposal rows at one seat, 7 beside
///    others); the difference is the head's part (`dspine-head-cost`).
///
/// **Mutation.** Swap the bridge's anchor row for a computed code, read the window from the ring's
/// row 0 instead of its base, or let a seat's attention read another seat's ring: 1 or 2 fails.
#[test]
#[ignore = "reads the 16.8 GB stock Qwen 3.8 27B Q4_K_M file, the 4 GB DSpine drafter and slice A1's 3.2 GB of dumps; run with --ignored"]
fn qwen38_27b_stock_dspine_draft_pass_answers_the_reference() {
    use std::sync::Arc;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let home = PathBuf::from(std::env::var_os("HOME").expect("a home directory"));
    let target = home.join("models/bench/qwen38-27b-Q4_K_M.gguf");
    let drafter = home.join("models/drafters/tencent-qwen3.8-27b-dspine-b16");
    assert!(
        target.is_file() && drafter.join("model.safetensors").is_file(),
        "the test needs {} and {}",
        target.display(),
        drafter.display()
    );
    let dumps: Vec<Dump> = PROMPTS.iter().map(|name| Dump::read(name)).collect();
    let config = std::fs::read(drafter.join("config.json")).expect("the configuration");
    let weights = std::fs::read(drafter.join("model.safetensors")).expect("the weights");
    let stepping = Stepping::open_seated(
        &target,
        Seating::Bound {
            seats: 8,
            pool_positions: 2048,
        },
    );
    let model = stepping.seat(0).model.0.raw;
    let mut failures: Vec<String> = Vec::new();
    // (encoding, prompt, position) -> the rows the seat drafted alone
    let mut alone: Vec<(DSpineEncoding, usize, usize, crate::hybrid::DspineRows)> = Vec::new();
    let mut shape_seen: Option<DSpineShape> = None;
    for encoding in [DSpineEncoding::Q8_0, DSpineEncoding::Mxfp4] {
        let image = tenta_serving::dspine::DSpineImage::convert(
            &config,
            &weights,
            encoding,
            std::thread::available_parallelism().map_or(8, std::num::NonZero::get),
        )
        .expect("the published drafter converts");
        let shape = image.shape.clone();
        shape_seen = Some(shape.clone());
        let width = shape.feature_width();
        let length = image.bytes.len();
        let outcome = executor::backend()
            .with_engine(model, |engine, device, target| {
                let prefix = 64_usize;
                let mut buffer = device.allocate_as(crate::platform::HeldAs::Weights, prefix + length).expect("an arena");
                buffer.bytes_mut()[prefix..prefix + length].copy_from_slice(&image.bytes);
                let arena = Arc::new(tenta_pool_runtime::weights::StreamArena::whole(buffer));
                engine.detach_drafter();
                engine.with_hybrid(device, target, |hybrid, metal, view| {
                    let attach = |hybrid: &mut crate::hybrid::HybridEngine,
                                  ring: Option<(usize, usize)>| {
                        hybrid.detach_dspine();
                        let image = DflashImage::Shared(&arena, (prefix, length));
                        match ring {
                            None => hybrid.attach_dspine_image(metal, view, image, &shape),
                            Some(ring) => {
                                hybrid.attach_dspine_ring(metal, view, image, &shape, ring)
                            }
                        }
                    };
                    attach(hybrid, None)?;
                    hybrid.dspine_trace(metal, true)?;
                    let mut lines = Vec::new();
                    // 1. every prompt alone, at both positions
                    let mut solo = Vec::new();
                    for (seat, dump) in dumps.iter().enumerate() {
                        for position in dump.positions() {
                            feed(hybrid, metal, seat, dump, width, position)?;
                            hybrid.dspine_draft_rows(metal, view, &[(seat, dump.tokens[position])], 0)
                                .map(|_| ())?;
                            solo.push((seat, position, hybrid.dspine_rows(1)?));
                        }
                    }
                    // 2. the four seats at once, at the answer's position
                    let requests: Vec<(usize, u32)> = dumps
                        .iter()
                        .enumerate()
                        .map(|(seat, dump)| (seat, dump.tokens[dump.positions()[1]]))
                        .collect();
                    hybrid.dspine_draft_rows(metal, view, &requests, 0).map(|_| ())?;
                    let together = hybrid.dspine_rows(requests.len())?;
                    for (seat, dump) in dumps.iter().enumerate() {
                        let mine = request_rows(&together, seat, requests.len(), &shape);
                        let (_, _, by_itself) = solo
                            .iter()
                            .find(|(at, position, _)| *at == seat && *position == dump.positions()[1])
                            .expect("drafted alone");
                        let equal = rows_equal(&mine, by_itself);
                        lines.push(format!(
                            "dspine-batch mlp={encoding:?} prompt=p{} beside=3 solo_bits_equal={equal}",
                            seat + 1
                        ));
                        if !equal {
                            failures.push(format!("{encoding:?} p{}: rows beside others moved", seat + 1));
                        }
                    }
                    // 4. the cost, trace off: seats 4..7 hold p1..p4's contexts again
                    hybrid.dspine_trace(metal, false)?;
                    for (seat, dump) in dumps.iter().enumerate() {
                        feed(hybrid, metal, seat + 4, dump, width, dump.positions()[1])?;
                    }
                    for seats in [1_usize, 2, 4, 8] {
                        let requests: Vec<(usize, u32)> = (0..seats)
                            .map(|seat| {
                                let dump = &dumps[seat % dumps.len()];
                                (seat, dump.tokens[dump.positions()[1]])
                            })
                            .collect();
                        // The served width: the flat Apple table's 16 rows at one seat, 8 beside
                        // others, so 15 or 7 proposal rows a block reach the head.
                        let served_want = if seats == 1 { 15 } else { 7 };
                        let mut medians = [0.0_f64; 2];
                        for (slot, want) in [0_usize, served_want].into_iter().enumerate() {
                            hybrid.dspine_draft_rows(metal, view, &requests, want)?;
                            let mut walls = Vec::new();
                            let mut devices = Vec::new();
                            for _ in 0..5 {
                                let begun = std::time::Instant::now();
                                let seconds =
                                    hybrid.dspine_draft_rows(metal, view, &requests, want)?;
                                walls.push(begun.elapsed().as_secs_f64() * 1e3);
                                devices.push(seconds * 1e3);
                            }
                            walls.sort_by(f64::total_cmp);
                            devices.sort_by(f64::total_cmp);
                            medians[slot] = devices[2];
                            lines.push(format!(
                                "dspine-cost mlp={encoding:?} seats={seats} want={want} wall_ms={:.2} device_ms={:.2} (median of 5; min {:.2} max {:.2})",
                                walls[2], devices[2], walls[0], walls[4]
                            ));
                        }
                        // The head's part of the pass (the proposal rows' copy, the target's
                        // head over them and the sixteen-best selection): what a coarse
                        // shortlist copy of the head could shorten.
                        lines.push(format!(
                            "dspine-head-cost mlp={encoding:?} seats={seats} want={served_want} head_device_ms={:.2} of {:.2}",
                            medians[1] - medians[0],
                            medians[1]
                        ));
                    }
                    // 3. a slid ring (the Q8_0 drafter): p1 through a ring that slides
                    if encoding == DSpineEncoding::Q8_0 {
                        attach(hybrid, Some(SLID_RING))?;
                        hybrid.dspine_trace(metal, true)?;
                        let dump = &dumps[0];
                        let position = dump.positions()[1];
                        feed(hybrid, metal, 0, dump, width, position)?;
                        hybrid.dspine_draft_rows(metal, view, &[(0, dump.tokens[position])], 0)?;
                        let slid = hybrid.dspine_rows(1)?;
                        let (_, _, whole) = solo
                            .iter()
                            .find(|(seat, at, _)| *seat == 0 && *at == position)
                            .expect("drafted alone");
                        let equal = rows_equal(&slid, whole);
                        lines.push(format!(
                            "dspine-slide mlp={encoding:?} prompt=p1 position={position} ring={} kept={} whole_ring_bits_equal={equal}",
                            SLID_RING.0, SLID_RING.1
                        ));
                        if !equal {
                            failures.push("a slid ring drafted other rows than a whole one".to_owned());
                        }
                        // 5. planned appends (the stash, TF-P02-104 2026-11-13): p1 through the stash a
                        // few positions at a time, rewriting a stretch it already planned, over the
                        // whole ring and the sliding one: the rows drafted are the direct appends'.
                        for ring in [None, Some(SLID_RING)] {
                            attach(hybrid, ring)?;
                            hybrid.dspine_trace(metal, true)?;
                            let dump = &dumps[0];
                            let position = dump.positions()[1];
                            feed_stashed(hybrid, metal, 0, dump, width, position)?;
                            hybrid.dspine_draft_rows(metal, view, &[(0, dump.tokens[position])], 0)?;
                            let planned = hybrid.dspine_rows(1)?;
                            let (_, _, whole) = solo
                                .iter()
                                .find(|(seat, at, _)| *seat == 0 && *at == position)
                                .expect("drafted alone");
                            let equal = rows_equal(&planned, whole);
                            lines.push(format!(
                                "dspine-stash mlp={encoding:?} prompt=p1 position={position} ring={ring:?} direct_bits_equal={equal}"
                            ));
                            if !equal {
                                failures.push(format!(
                                    "planned appends (ring {ring:?}) drafted other rows than direct ones"
                                ));
                            }
                        }
                        // 6. the planned appends of real target passes: seats 0 and 1 take the first 512
                        // tokens of p1 and p2 as prompts, then 100 decode steps together (two-row passes,
                        // captured into the stash, crossing a full stash's flush), then draft; again
                        // with every append at once: the same rows.
                        let mut drafted = Vec::new();
                        for stash_off in [false, true] {
                            attach(hybrid, None)?;
                            hybrid.dspine_trace(metal, true)?;
                            hybrid.dspine_stash_off(stash_off);
                            const PROMPT: usize = 512;
                            const STEPS: usize = 100;
                            for (seat, dump) in dumps.iter().enumerate().take(2) {
                                hybrid.step_from(
                                    metal,
                                    view,
                                    seat,
                                    0,
                                    &dump.tokens[..PROMPT],
                                    256,
                                    crate::platform::Pick::Logits,
                                )?;
                            }
                            for step in 0..STEPS {
                                let steps: Vec<(usize, usize, u32)> = (0..2)
                                    .map(|seat| (seat, PROMPT + step, dumps[seat].tokens[PROMPT + step]))
                                    .collect();
                                hybrid.step_batch(
                                    metal,
                                    view,
                                    &steps,
                                    &[crate::platform::Pick::Logits, crate::platform::Pick::Logits],
                                )?;
                            }
                            let requests: Vec<(usize, u32)> = (0..2)
                                .map(|seat| (seat, dumps[seat].tokens[PROMPT + STEPS]))
                                .collect();
                            hybrid.dspine_draft_rows(metal, view, &requests, 0)?;
                            drafted.push(hybrid.dspine_rows(2)?);
                            for seat in 0..2 {
                                hybrid.release(metal, seat)?;
                            }
                        }
                        let equal = rows_equal(&drafted[0], &drafted[1]);
                        lines.push(format!(
                            "dspine-stash-passes mlp={encoding:?} seats=2 steps=100 direct_bits_equal={equal}"
                        ));
                        if !equal {
                            failures.push(
                                "the planned appends of real passes drafted other rows than direct ones"
                                    .to_owned(),
                            );
                        }
                    }
                    hybrid.detach_dspine();
                    Ok((lines, solo))
                })
            })
            .expect("an engine")
            .expect("the DSpine draft passes run");
        let (lines, solo) = outcome;
        for line in lines {
            println!("{line}");
        }
        alone.extend(
            solo.into_iter()
                .map(|(seat, position, rows)| (encoding, seat, position, rows)),
        );
    }
    drop(stepping);
    executor::reset();

    // The reference, on the CPU: the contexts once (every class but the MLP is `Q8_0` at both
    // encodings, so the context's keys and values are the same), each block from the device's own
    // embedding rows.
    let shape = shape_seen.expect("a shape");
    let (block, d, rank) = (shape.block_size, shape.model_dim, shape.rank);
    let width = shape.feature_width();
    let mut contexts: Vec<DSpineContext> = Vec::new();
    for encoding in [DSpineEncoding::Q8_0, DSpineEncoding::Mxfp4] {
        let begun = std::time::Instant::now();
        let reference = DSpineReferenceDrafter::load(&drafter, reference_formats(encoding))
            .expect("the reference drafter");
        println!(
            "dspine-reference mlp={encoding:?} loaded in {:.1} s",
            begun.elapsed().as_secs_f64()
        );
        for (seat, dump) in dumps.iter().enumerate() {
            if contexts.len() <= seat {
                contexts.push(reference.context());
            }
            for position in dump.positions() {
                let mut context = if encoding == DSpineEncoding::Q8_0 {
                    let context = &mut contexts[seat];
                    while context.positions() < position {
                        let first = context.positions();
                        let count = APPEND.min(position - first);
                        reference
                            .append(
                                context,
                                &dump.features[first * width..(first + count) * width],
                                count,
                            )
                            .expect("appended");
                    }
                    context.clone()
                } else {
                    contexts[seat].clone()
                };
                reference.truncate(&mut context, position);
                let (_, _, _, device) = alone
                    .iter()
                    .find(|(at_encoding, at_seat, at, _)| {
                        *at_encoding == encoding && *at_seat == seat && *at == position
                    })
                    .expect("the device's rows");
                let trace = device.trace.as_ref().expect("a trace");
                let embedded = trace[..block * d].to_vec();
                let anchor = dump.tokens[position];
                let mut stages = Vec::new();
                let (normed, last) = reference
                    .forward_rows(&context, anchor, embedded, Some(&mut stages))
                    .expect("the reference's forward");
                let mut line = String::new();
                for stage in 0..shape.layers * STAGES.len() {
                    let at = stage * block * d;
                    let distance = worst_row(
                        &trace[(1 + stage) * block * d..(2 + stage) * block * d],
                        &stages[at..at + block * d],
                        d,
                    );
                    line.push_str(&format!(
                        " {}.{}={distance:.2e}",
                        stage / STAGES.len(),
                        STAGES[stage % STAGES.len()]
                    ));
                }
                let rms: Vec<f32> = last.rms.iter().map(|value| *value as f32).collect();
                let distances = [
                    worst_row(&device.normed, &normed, d),
                    worst_row(&device.raw, &last.raw, d),
                    worst_row(&device.rms, &rms, block),
                    worst_row(&device.query, &last.query, rank),
                ];
                println!(
                    "dspine-stages mlp={encoding:?} prompt=p{} position={position}{line}",
                    seat + 1
                );
                println!(
                    "dspine-draft mlp={encoding:?} prompt=p{} dump={} position={position} anchor={anchor} \
                     normed={:.2e} raw={:.2e} rms={:.2e} query={:.2e}",
                    seat + 1,
                    dump.name,
                    distances[0],
                    distances[1],
                    distances[2],
                    distances[3]
                );
                let worst = distances.iter().copied().fold(0.0, f64::max);
                if encoding == DSpineEncoding::Q8_0 && worst > TOLERANCE {
                    failures.push(format!(
                        "{encoding:?} p{} at {position}: {worst:.3e}",
                        seat + 1
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
