// =============================================================================
// File: append_room_device_tests.rs
// Description: A drafter whose append rows are its target's feed-forward rows keeps the same context as one with rows of its own (owner decision of 2026-11-13): the published DFlash 2 and DSpine drafters fed the same captured rows through both housings, every ring byte equal.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib append_room_device -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **What lending the rows promises** (`kernels::append_room`): a drafter on one whole card appends a
//! prompt's captured layers through rows it borrows from its target and a stash of
//! [`super::append_room::STASH_ROWS`] rows, projecting a pass wider than the stash as each layer is
//! captured; a drafter beside a target that lends nothing stashes every pass and projects it after
//! the head. Both run the same dispatches over the same rows, so a seat's drafter context — the keys
//! and values in its ring, which every later draft reads and nothing else of the append does — is the
//! same bits whichever housing it had, and whatever the borrowed rows held before: here they are
//! filled with bytes that are not numbers and scribbled over between every two captured layers, as
//! the target's own layers write them.
//!
//! **Inputs**: the published drafters in the drafter cache of the card machine; the captured rows are
//! random (the claim is equality of two roads over the same rows, which does not depend on what the
//! rows are).

use super::append_room::TargetRows;
use super::dflash::{AppendRun, DFlashDrafter};
use super::drafter::Drafter;
use super::dspine::DSpineDrafter;
use super::program::{Dispatch, Program};
use super::qwen::DispatchRunner;
use crate::memory::{MemoryBuffer, MemoryKind};
use std::path::Path;

fn dflash2_file() -> &'static str {
    tenta_test_models::path("drafter-cache/incoai-qwen3.8-27b-dflash2-fp8")
}
fn dspine_file() -> &'static str {
    tenta_test_models::path("drafter-cache/tencent-qwen3.8-27b-dspine-b16")
}
/// The 27B's prompt pass and feed-forward width: what one card lends.
const PASS: usize = 2048;
const FEED_FORWARD: usize = 17_408;
/// The passes each housing appends, in order, for seat 0 and seat 1, each a legal pass (one token or a
/// power of two of whole tiles): a whole prompt pass (captured in place where lent), a pass wider than
/// the stash, the stash's width, a verify run and one token.
const PASSES: [(usize, usize); 7] = [
    (0, 2048),
    (1, 16),
    (0, 512),
    (0, 128),
    (1, 2048),
    (0, 16),
    (0, 1),
];

/// A small deterministic generator.
fn words(count: usize, mut seed: u32) -> Vec<u32> {
    (0..count)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        })
        .collect()
}

/// `count` finite values in about [-4, 4), as a residual's rows are.
fn residual_rows(count: usize, seed: u32) -> Vec<u8> {
    words(count, seed)
        .into_iter()
        .flat_map(|word| ((word >> 8) as f32 / (1 << 21) as f32 - 4.0).to_le_bytes())
        .collect()
}

/// Bytes that are not numbers where read as `f32`, and a few that are: what a lent row may hold.
fn junk(bytes: usize, seed: u32) -> Vec<u8> {
    words(bytes / 4, seed)
        .into_iter()
        .enumerate()
        .flat_map(|(index, word)| {
            if index % 3 == 0 {
                (0x7fc0_0000 | (word & 0xffff)).to_le_bytes()
            } else {
                word.to_le_bytes()
            }
        })
        .collect()
}

fn copy(destination: u64, source: u64, bytes: usize) -> Dispatch {
    let quads = bytes / 16;
    Dispatch {
        program: Program::CopyFlat,
        barrier: true,
        workgroups: quads.div_ceil(512).max(1) as u32,
        arguments: vec![(0, destination), (8, source), (16, quads as u64)],
    }
}

/// **The target's side of one housing**: a captured layer's rows for every layer the drafter reads,
/// and, where it lends, its two feed-forward rows and a store of junk scribbled over them between
/// every two captures.
struct Target {
    layers: Vec<MemoryBuffer>,
    feed: Option<(MemoryBuffer, MemoryBuffer, MemoryBuffer)>,
}

impl Target {
    fn new(runner: &DispatchRunner, captured: usize, d: usize, lends: bool) -> Self {
        let context = runner.context();
        let layers = (0..captured)
            .map(|_| {
                MemoryBuffer::allocate(context, (PASS * d * 4) as u64, MemoryKind::DeviceData)
                    .expect("a layer's rows")
            })
            .collect();
        let feed = lends.then(|| {
            let bytes = PASS * FEED_FORWARD * 4;
            let row = |seed: u32| {
                let mut buffer =
                    MemoryBuffer::allocate(context, bytes as u64, MemoryKind::DeviceData)
                        .expect("a feed-forward row");
                buffer
                    .write(0, &junk(bytes, 0x9e37_79b9 ^ seed))
                    .expect("junk");
                buffer
            };
            (row(0), row(1), row(2))
        });
        Self { layers, feed }
    }

    fn lent(&self) -> Option<TargetRows> {
        self.feed.as_ref().map(|(a, b, _)| TargetRows {
            first: (a.va(), a.size() as u64),
            second: (b.va(), b.size() as u64),
            target_rows: PASS,
        })
    }

    /// The junk written over both lent rows, as the target's next layer writes them.
    fn scribble(&self) -> Vec<Dispatch> {
        self.feed.as_ref().map_or_else(Vec::new, |(a, b, junk)| {
            vec![
                copy(a.va(), junk.va(), a.size()),
                copy(b.va(), junk.va(), b.size()),
            ]
        })
    }
}

/// **Appends [`PASSES`] through `drafter`** as a target pass feeds it: each captured layer's rows
/// handed over at its layer (`stash_plan`, which projects in place a pass wider than the stash), the
/// target scribbling over what it lent between two layers, then the projection of what was stashed
/// and the append.
fn append_every_pass(
    runner: &mut DispatchRunner,
    drafter: &mut Drafter,
    target: &mut Target,
    seed: u32,
) {
    let d = drafter.model_dim();
    let layers: Vec<usize> = drafter
        .target_layers()
        .iter()
        .map(|layer| *layer as usize)
        .collect();
    for (pass, &(seat, count)) in PASSES.iter().enumerate() {
        for (index, rows) in target.layers.iter_mut().enumerate() {
            rows.write(
                0,
                &residual_rows(count * d, seed ^ (pass * 64 + index) as u32),
            )
            .expect("captured rows");
        }
        let mut plan = Vec::new();
        for (index, layer) in layers.iter().enumerate() {
            plan.extend(
                drafter
                    .stash_plan(*layer, target.layers[index].va(), count)
                    .expect("a capture"),
            );
            plan.extend(target.scribble());
        }
        let first = drafter.held(seat).expect("a known context");
        let run = AppendRun {
            seat,
            first,
            row: 0,
            length: count,
        };
        let mut tail = drafter.stashed_capture_plan(count).expect("a projection");
        tail.extend(drafter.append_plan(count, &[run]).expect("an append"));
        drafter.fold_plan(&mut tail);
        plan.extend(tail);
        runner
            .submit(&plan)
            .expect("the pass's capture and append run");
        drafter.settle_appended(&[run]);
    }
}

/// **Every ring byte of both housings is equal**, for one drafter made twice.
fn rings_are_equal(name: &str, mut make: impl FnMut(&DispatchRunner) -> Drafter) {
    let mut runner = DispatchRunner::open().expect("a card");
    let mut rings = Vec::new();
    for lends in [false, true] {
        let mut drafter = make(&runner);
        let d = drafter.model_dim();
        let mut target = Target::new(&runner, drafter.target_layers().len(), d, lends);
        drafter.unhouse();
        let housed_lent = drafter
            .house(runner.context(), target.lent().as_ref())
            .expect("housed");
        assert_eq!(housed_lent, lends, "{name}: the housing asked for");
        drafter.reset();
        append_every_pass(&mut runner, &mut drafter, &mut target, 0x2545_f491);
        let held: Vec<Option<usize>> = (0..2).map(|seat| drafter.held(seat)).collect();
        rings.push((held, drafter.ring_bytes().expect("the rings read back")));
    }
    let (own, lent) = (&rings[0], &rings[1]);
    let differing = own.1.iter().zip(&lent.1).filter(|(a, b)| a != b).count();
    println!(
        "append-room {name}: ring bytes {} held own={:?} lent={:?} differing={differing}",
        own.1.len(),
        own.0,
        lent.0
    );
    assert_eq!(own.0, lent.0, "{name}: the positions held");
    assert_eq!(
        own.0[0],
        Some(2048 + 512 + 128 + 16 + 1),
        "{name}: every pass appended"
    );
    assert_eq!(
        differing, 0,
        "{name}: a ring byte differs between the housings"
    );
}

/// **The DFlash 2 drafter's context is the same bits whether its target lends its append's rows or
/// not** (owner decision of 2026-11-13).
///
/// **Mutation caught:** a capture in place that reads the stash, an in-place projection into the
/// stash's slot, a lent tile overlapping the key rows, or a stash narrower than a stashed pass.
#[test]
#[ignore = "opens /dev/kfd and reads the published DFlash 2 drafter from the card machine"]
fn a_dflash_drafter_keeps_the_same_context_in_lent_rows() {
    let config = std::fs::read(Path::new(dflash2_file()).join("config.json")).expect("config");
    let weights =
        std::fs::read(Path::new(dflash2_file()).join("model.safetensors")).expect("weights");
    let image = tenta_serving::dflash::DFlashImage::convert_published(&config, &weights, 16)
        .expect("converted");
    drop(weights);
    rings_are_equal("dflash2", |runner| {
        let (card, tables) =
            DFlashDrafter::upload(runner.context(), &image.shape, &image.bytes).expect("uploaded");
        Drafter::DFlash(
            DFlashDrafter::new(
                runner.context(),
                image.shape.clone(),
                card,
                tables,
                2,
                PASS,
                2,
            )
            .expect("resident"),
        )
    });
}

/// **The DSpine drafter's context is the same bits whether its target lends its append's rows or
/// not** (owner decision of 2026-11-13).
///
/// **Mutation caught:** as the DFlash test's, and an in-place projection over the pass's own rows
/// rather than its power of two.
#[test]
#[ignore = "opens /dev/kfd and reads the published DSpine drafter from the card machine"]
fn a_dspine_drafter_keeps_the_same_context_in_lent_rows() {
    let config = std::fs::read(Path::new(dspine_file()).join("config.json")).expect("config");
    let weights =
        std::fs::read(Path::new(dspine_file()).join("model.safetensors")).expect("weights");
    let image = tenta_serving::dspine::DSpineImage::convert(
        &config,
        &weights,
        tenta_execution_artifact::DSpineEncoding::Q8_0,
        16,
    )
    .expect("converted");
    drop(weights);
    rings_are_equal("dspine", |runner| {
        Drafter::DSpine(
            DSpineDrafter::new(
                runner.context(),
                image.shape.clone(),
                &image.bytes,
                2,
                PASS,
                2,
            )
            .expect("resident"),
        )
    });
}
