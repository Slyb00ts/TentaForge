// =============================================================================
// File: dspine_draft_device_tests.rs
// Description: The DSpine draft pass and its head on the card against the CPU reference on the target's dumped features (TF-P02-104 S3, S4): four 8K prompts' contexts, a block at two positions each, every row of the output norm and of the last write's state against tenta-reference::dspine's forward, the walk's proposals against the reference's walk, and each seat's rows and proposals the same bits alone and beside the other three.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib dspine_draft -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **What the draft pass promises** (`evidence/TF-P02-104/amd-dspine-drafter-design-20261108.md`,
//! slice S3): over the context the target's own passes produce, its rows are the reference's — the
//! reference run with the card's half-precision product inputs — within [`TOLERANCE`] for the `Q8_0`
//! drafter, and **a seat's rows are its own**: the same bits drafted alone and beside other seats, at
//! both MLP encodings.
//!
//! **Inputs, all on the card machine.** The published drafter (converted here at load time, at each
//! MLP encoding), the target file's embedding rows, the dumps of window a49-dspine-s2b
//! (`<test models>/a49/dspine/p1..p4`: four 8,192-token prompts of the serving ladder and the target's
//! greedy answer) and the reference's rows at the same positions ([`REFERENCES`], written beforehand
//! by `tenta-reference --example dspine-forward-dump`, so the card does not wait on the reference).
//!
//! **Stage by stage.** Every layer's residual after its attention, its MLP and its bridge write is
//! compared too (the drafter's trace against the reference's `stages.f32`), so a distance that grows
//! is placed at the stage where it does. Every figure is printed before anything is asserted.
//!
//! The comparison is a distance, not bits: per row `|card - reference| / |reference|` (the norm of
//! the difference over the reference row's norm), the worst row of a block printed, over the output
//! norm's 5,120 values, the last write's rows, its rms and its packed queries.

use super::dflash::{AppendRun, DraftRequest};
use super::dspine::{
    APPEND_ROWS, CoarseHead, DSpineDrafter, DSpineExchange, DSpineHead, DraftRows, Walked,
};
use super::program::{Dispatch, Program};
use super::qwen::DispatchRunner;
use super::resident::{Kind, Plane};
use crate::memory::MemoryBuffer;
use std::path::Path;
use tenta_execution_artifact::DSpineEncoding;

fn drafter_file() -> &'static str {
    tenta_test_models::path("drafter-cache/tencent-qwen3.8-27b-dspine-b16")
}
fn target_file() -> &'static str {
    tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf")
}
fn dumps_file() -> &'static str {
    tenta_test_models::path("a49/dspine")
}
/// **The reference's rows at each MLP encoding the card runs**, every product's input rounded to half
/// precision as the card's tiles carry it (`--formats ...,inputs=half`), and the largest row distance
/// held: `Q8_0` to [`TOLERANCE`]; MXFP4 W4A4 only reported. Its activation quantization is
/// discontinuous, so an input moved by one half-precision ulp moves a row of the reference by 16 %
/// after five layers (half inputs against `f32` inputs on p1 at 8,192, `amd-dspine-s3-20261109.md`):
/// the card cannot be held closer to it than the reference to itself.
const REFERENCES: [(DSpineEncoding, &str, Option<f64>); 2] = [
    (
        DSpineEncoding::Q8_0,
        "a49/dspine/reference-q8-half",
        Some(TOLERANCE),
    ),
    (
        DSpineEncoding::Mxfp4,
        "a49/dspine/reference-mxfp4w4a4-half",
        None,
    ),
];
/// The stages a layer leaves in the trace and the reference's `stages.f32`, in order.
const STAGES: [&str; 3] = ["attention", "mlp", "bridge"];
const PROMPTS: [&str; 4] = ["p1", "p2", "p3", "p4"];
/// The positions a block is drafted at: the prompt's end, and two hundred tokens into the answer.
const POSITIONS: [usize; 2] = [8_192, 8_392];
/// A row's largest relative distance from the reference over the `Q8_0` drafter: the half-input
/// reference against the `f32` one moves a row by at most 6.2e-4 (`amd-dspine-s3-20261109.md`), and
/// the card's attention and caches add their own half-precision rounding.
const TOLERANCE: f64 = 0.01;
/// The largest lead of the reference's best refined score over its second, relative to the best, at
/// which the `Q8_0` drafter's walk may choose otherwise than the reference's: the card's head reads
/// half-precision rows, its tables are BF16, and its rows are within [`TOLERANCE`].
const PARTING_MARGIN: f64 = 0.02;
/// The least share of the BF16 head's sixteen candidates a row the head in two stages keeps, over
/// every row the test walks: its shortlist is every slice's sixteen largest MXFP4 logits, so it
/// loses a candidate only where the copy moves it out of its slice's sixteen.
const TWO_STAGE_RECALL: f64 = 0.95;

fn floats(path: &Path) -> Vec<f32> {
    std::fs::read(path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

fn tokens(directory: &Path) -> Vec<u32> {
    std::fs::read(directory.join("tokens.u32"))
        .expect("the dump's tokens")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect()
}

/// The target's embedding row of `token`.
fn embedding(model: &tenta_reference::gguf::ReferenceGguf, token: u32) -> Vec<f32> {
    let tensor = model.tensor("token_embd.weight").expect("the embedding");
    let columns = tensor.columns().expect("columns");
    let bytes = model.read_rows(tensor, token as usize, 1).expect("the row");
    let mut row = vec![0.0_f32; columns];
    tensor
        .quantization
        .decode_row(&bytes, &mut row)
        .expect("decoded");
    row
}

/// The worst per-row relative distance of `card` from `reference`, rows of `width`.
fn worst_row(card: &[f32], reference: &[f32], width: usize) -> f64 {
    card.chunks_exact(width)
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

/// **The proposals the card's walk and the reference's share before they part**, and at the row they
/// part the reference's own margin there: its best refined score's lead over its second, relative to
/// the best (`None` when every proposal agrees).
fn parting(card: &Walked, reference: &Path) -> (usize, Option<f64>) {
    let proposals: Vec<u32> = std::fs::read(reference.join("proposals.u32"))
        .expect("the reference's proposals")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect();
    let scores = floats(&reference.join("scores.f32"));
    let agree = card
        .proposals
        .iter()
        .zip(&proposals)
        .take_while(|(a, b)| a == b)
        .count();
    if agree == card.proposals.len().min(proposals.len()) {
        return (agree, None);
    }
    let mut row: Vec<f64> = scores[agree * 16..(agree + 1) * 16]
        .iter()
        .map(|score| f64::from(*score))
        .collect();
    row.sort_by(|a, b| b.total_cmp(a));
    (
        agree,
        Some((row[0] - row[1]) / row[0].abs().max(f64::MIN_POSITIVE)),
    )
}

/// **The target's BF16 head on the card**, laid out as the target's resident plane is: rows in groups
/// of 32, each row's 256-element steps relaid for the half-precision product.
fn resident_head(model: &tenta_reference::gguf::ReferenceGguf) -> (Vec<u8>, Plane) {
    let tensor = model.tensor("output.weight").expect("the head");
    let columns = tensor.columns().expect("columns");
    let rows = tensor.rows().expect("rows");
    let source = model.read_rows(tensor, 0, rows).expect("the head's rows");
    let steps = columns / 256;
    let step = tenta_execution_artifact::BF16_STEP_BYTES;
    let group = tenta_execution_artifact::INTERLEAVE_ROWS;
    assert!(rows.is_multiple_of(group) && columns.is_multiple_of(256));
    let mut resident = vec![0_u8; rows * steps * step];
    for row in 0..rows {
        for index in 0..steps {
            let at =
                (row / group) * steps * group * step + index * group * step + (row % group) * step;
            tenta_execution_artifact::relay_bf16_step(
                &source[(row * steps + index) * step..][..step],
                &mut resident[at..at + step],
            )
            .expect("a step");
        }
    }
    let bytes = resident.len();
    (
        resident,
        Plane {
            offset: 0,
            scales: 0,
            rows,
            groups: rows / group,
            columns,
            kind: Kind::Bf16,
            bytes,
            block_bytes: step,
            group_shift: group.trailing_zeros(),
            tensor_scale: 1.0,
        },
    )
}

/// **The MXFP4 copy of the resident BF16 head**, step by step as the engine builds it on its card
/// (`ScheduleEngine::build_draft_head`): the coarse head of the head in two stages.
fn coarse_head(
    runner: &mut DispatchRunner,
    resident: &[u8],
    plane: &Plane,
) -> (MemoryBuffer, CoarseHead) {
    let threads = std::thread::available_parallelism().map_or(4, |count| count.get().min(16));
    let steps = super::draft_head::mxfp4_steps_of_bf16(resident, threads).expect("the copy");
    let mut copy = runner
        .allocate_device(steps.len() as u64)
        .expect("the copy's memory");
    copy.write(0, &steps).expect("the copy");
    let coarse = Plane {
        offset: 0,
        scales: 0,
        kind: Kind::Mxfp4,
        bytes: steps.len(),
        block_bytes: tenta_execution_artifact::MXFP4_STEP_BYTES,
        tensor_scale: 1.0,
        ..*plane
    };
    let base = copy.va();
    (
        copy,
        CoarseHead {
            plane: coarse,
            base,
        },
    )
}

/// **How many of the BF16 head's candidates a walk over the coarse head kept**, over every row both
/// walked (each row's sixteen as a set), the rows whose sets are equal, and the proposals both walks
/// share before they part.
fn recall(coarse: &Walked, exact: &Walked) -> (usize, usize, usize, usize) {
    let (mut kept, mut total, mut equal) = (0, 0, 0);
    for (a, b) in coarse.candidates.iter().zip(&exact.candidates) {
        let common = b.iter().filter(|id| a.contains(id)).count();
        kept += common;
        total += b.len();
        equal += usize::from(common == b.len());
    }
    let agree = coarse
        .proposals
        .iter()
        .zip(&exact.proposals)
        .take_while(|(a, b)| a == b)
        .count();
    (kept, total, equal, agree)
}

/// Every token's embedding rows a block of each request reads, `[anchor, mask x 15]` a request.
fn block_rows(
    model: &tenta_reference::gguf::ReferenceGguf,
    anchors: &[u32],
    mask: u32,
    block: usize,
) -> Vec<u8> {
    let mask_row = embedding(model, mask);
    let mut bytes = Vec::new();
    for anchor in anchors {
        for value in embedding(model, *anchor) {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for _ in 1..block {
            for value in &mask_row {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
    bytes
}

/// A draft of `requests` whose embedding rows are copied from `rows` (the closure ignores the ids:
/// the rows were gathered on the host from the same tokens).
fn draft(
    runner: &mut DispatchRunner,
    drafter: &mut DSpineDrafter,
    requests: &[DraftRequest],
    rows: &MemoryBuffer,
    head: &DSpineHead,
) -> (DraftRows, Vec<Walked>) {
    let shape = drafter.shape();
    let bytes = requests.len() * shape.block_size * shape.model_dim * 4;
    let want = shape.block_size - 1;
    let source = rows.va();
    let plan = drafter
        .draft_plan(
            requests,
            want,
            |output, _ids, _rows| {
                Ok(Dispatch {
                    program: Program::CopyFlat,
                    barrier: true,
                    workgroups: (bytes / 16).div_ceil(512).max(1) as u32,
                    arguments: vec![(0, output), (8, source), (16, (bytes / 16) as u64)],
                })
            },
            Some(head),
            None,
        )
        .expect("a draft plan");
    runner.submit(&plan.0).expect("the draft runs");
    (
        drafter.read_draft(requests.len()).expect("read"),
        drafter.read_walk(requests, want).expect("walked"),
    )
}

/// **Fills `seat`'s context to `position`** from a dump's `features`, an append of up to
/// [`APPEND_ROWS`] at a time, as the target's passes would.
fn fill(
    runner: &mut DispatchRunner,
    drafter: &mut DSpineDrafter,
    seat: usize,
    features: &[f32],
    position: usize,
) {
    let width = drafter.shape().feature_width();
    while drafter.held(seat).expect("a seat") < position {
        let first = drafter.held(seat).expect("a seat");
        let count = APPEND_ROWS.min(position - first);
        drafter
            .write_features(&features[first * width..(first + count) * width], count)
            .expect("written");
        let run = AppendRun {
            seat,
            first,
            row: 0,
            length: count,
        };
        let mut plan = drafter.stashed_capture_plan(count).expect("a projection");
        plan.extend(drafter.append_plan(count, &[run]).expect("an append plan"));
        runner.submit(&plan).expect("the append runs");
        drafter.settle_appended(&[run]);
    }
}

/// A walk's proposals, candidates and scores' bits.
type WalkBits = (Vec<u32>, Vec<[u32; 16]>, Vec<u32>);

/// **The same draft with its head split over a group of `ranks`, every rank's share run on this one
/// card**: the drafter's share (the last) in its own plan, each helper's by
/// [`super::dspine::assist_plan`] over tiles and a region in this card's memory, in the order the
/// group's signals put them (the drafter's plan up to its wait for the shares, every helper, then the
/// rest). Answers the walk the host merges from every share.
fn draft_split_on_one_card(
    runner: &mut DispatchRunner,
    drafter: &mut DSpineDrafter,
    requests: &[DraftRequest],
    rows: &MemoryBuffer,
    head: &DSpineHead,
    ranks: usize,
) -> Vec<Walked> {
    let shape = drafter.shape();
    let (d, block) = (shape.model_dim, shape.block_size);
    let bytes = requests.len() * block * d * 4;
    let want = block - 1;
    let share = head.plane.rows / ranks;
    let shares: Vec<Plane> = (0..ranks)
        .map(|rank| {
            super::dflash::plane_rows(&head.plane, rank * share, share)
                .expect("a share of the head")
        })
        .collect();
    // each card's copy of its share, as each card of a group builds it
    let coarse_shares: Vec<Option<CoarseHead>> = (0..ranks)
        .map(|rank| {
            head.coarse.map(|coarse| CoarseHead {
                plane: super::dflash::plane_rows(&coarse.plane, rank * share, share)
                    .expect("a share of the copy"),
                base: coarse.base,
            })
        })
        .collect();
    let tile_bytes = super::dspine::split_slot_bytes(d);
    let tiles: Vec<MemoryBuffer> = (0..ranks - 1)
        .map(|_| runner.allocate_device(tile_bytes).expect("a helper's tile"))
        .collect();
    let scratch_bytes = (super::dspine::DSPINE_SPLIT_ROWS * share * 4) as u64;
    let logits: Vec<MemoryBuffer> = (0..ranks - 1)
        .map(|_| {
            runner
                .allocate_device(scratch_bytes)
                .expect("a helper's logits")
        })
        .collect();
    let gathered = runner
        .allocate_device((ranks * super::dspine::DSPINE_SHARE_REGION) as u64)
        .expect("the gathered regions");
    let source = rows.va();
    let split = super::dspine::DSpineSplit {
        ranks,
        rank: ranks - 1,
        tiles: tiles.iter().map(MemoryBuffer::va).collect(),
        gathered: gathered.va(),
    };
    let (plan, cuts) = drafter
        .draft_plan(
            requests,
            want,
            |output, _ids, _rows| {
                Ok(Dispatch {
                    program: Program::CopyFlat,
                    barrier: true,
                    workgroups: (bytes / 16).div_ceil(512).max(1) as u32,
                    arguments: vec![(0, output), (8, source), (16, (bytes / 16) as u64)],
                })
            },
            Some(&DSpineHead {
                plane: shares[ranks - 1],
                base: head.base,
                coarse: coarse_shares[ranks - 1],
            }),
            Some(&split),
        )
        .expect("a split draft plan");
    let waits = cuts.last().expect("the wait for the shares").at;
    runner
        .submit(&plan[..waits])
        .expect("the drafter's share runs");
    let scanned = requests.len() * want;
    let compact = scanned.next_power_of_two().max(16);
    for rank in 0..ranks - 1 {
        let own = logits[rank].va();
        let assist = super::dspine::assist_plan(
            &shares[rank],
            head.base,
            coarse_shares[rank].as_ref(),
            tiles[rank].va(),
            own,
            gathered.va() + (rank * super::dspine::DSPINE_SHARE_REGION) as u64,
            (scanned, compact),
            d,
        )
        .expect("a helper's plan");
        runner.submit(&assist).expect("a helper's share runs");
    }
    runner.submit(&plan[waits..]).expect("the gather runs");
    drafter.read_walk(requests, want).expect("walked")
}

#[test]
#[ignore = "opens /dev/kfd and reads the drafter, the target and the S2 dumps from the card machine"]
fn the_draft_pass_answers_the_reference_and_a_seats_rows_are_its_own() {
    let config = std::fs::read(Path::new(drafter_file()).join("config.json")).expect("config");
    let weights =
        std::fs::read(Path::new(drafter_file()).join("model.safetensors")).expect("weights");
    let model = tenta_reference::gguf::ReferenceGguf::open(target_file()).expect("the target");
    let mut runner = DispatchRunner::open().expect("a card");
    let (head_bytes, head_plane) = resident_head(&model);
    let mut head_weights = runner
        .allocate_device(head_bytes.len() as u64)
        .expect("the head's memory");
    head_weights.write(0, &head_bytes).expect("the head");
    let (_copy, coarse) = coarse_head(&mut runner, &head_bytes, &head_plane);
    drop(head_bytes);
    let head = DSpineHead {
        plane: head_plane,
        base: head_weights.va(),
        coarse: None,
    };
    // **The head in two stages** (TF-P02-104 S4): the MXFP4 copy's shortlist rescored by the BF16 rows
    let two_stage = DSpineHead {
        coarse: Some(coarse),
        ..head
    };
    let mut failures = Vec::new();
    let mut recalls = (0, 0, 0, 0, 0);
    for (encoding, reference_root, tolerance) in REFERENCES {
        let reference_root = tenta_test_models::path(reference_root);
        let image = tenta_serving::dspine::DSpineImage::convert(&config, &weights, encoding, 16)
            .expect("converted");
        let shape = image.shape.clone();
        let (block, d, rank) = (shape.block_size, shape.model_dim, shape.rank);
        let mut drafter = DSpineDrafter::new(
            runner.context(),
            shape.clone(),
            &image.bytes,
            2 * PROMPTS.len(),
            APPEND_ROWS,
            2 * PROMPTS.len(),
        )
        .expect("resident");
        drop(image);
        let started = std::time::Instant::now();
        drafter
            .build_walk_tables(&mut runner, &head)
            .expect("the walk's tables");
        println!(
            "dspine-tables mlp={encoding:?} seconds={:.1}",
            started.elapsed().as_secs_f64()
        );
        drafter.enable_trace(runner.context()).expect("a trace");
        let width = shape.feature_width();
        let mut alone: Vec<(DraftRows, Walked)> = Vec::new();
        let mut alone_two: Vec<Walked> = Vec::new();
        let mut last_anchors = Vec::new();
        for (seat, prompt) in PROMPTS.iter().enumerate() {
            let directory = Path::new(dumps_file()).join(prompt);
            let tokens = tokens(&directory);
            let features = floats(&directory.join("features.f32"));
            for position in POSITIONS {
                while drafter.held(seat).expect("a seat") < position {
                    let first = drafter.held(seat).expect("a seat");
                    let count = APPEND_ROWS.min(position - first);
                    drafter
                        .write_features(&features[first * width..(first + count) * width], count)
                        .expect("written");
                    let run = AppendRun {
                        seat,
                        first,
                        row: 0,
                        length: count,
                    };
                    let mut plan = drafter.stashed_capture_plan(count).expect("a projection");
                    plan.extend(drafter.append_plan(count, &[run]).expect("an append plan"));
                    runner.submit(&plan).expect("the append runs");
                    drafter.settle_appended(&[run]);
                }
                let anchor = tokens[position];
                let mut rows = runner
                    .allocate_device((block * d * 4) as u64)
                    .expect("the rows");
                rows.write(0, &block_rows(&model, &[anchor], shape.mask_token, block))
                    .expect("written");
                let request = DraftRequest {
                    seat,
                    position,
                    anchor,
                };
                let (got, mut walked) = draft(&mut runner, &mut drafter, &[request], &rows, &head);
                let walked = walked.remove(0);
                let reference = Path::new(reference_root).join(format!("{prompt}-{position}"));
                let reference_stages = floats(&reference.join("stages.f32"));
                let traced = drafter.read_trace(1).expect("read").expect("a trace");
                let stage_rows = block * d;
                let mut line = String::new();
                for stage in 0..shape.layers * STAGES.len() {
                    let at = stage * stage_rows;
                    let distance = worst_row(
                        &traced[at..at + stage_rows],
                        &reference_stages[at..at + stage_rows],
                        d,
                    );
                    line.push_str(&format!(
                        " {}.{}={distance:.2e}",
                        stage / STAGES.len(),
                        STAGES[stage % STAGES.len()]
                    ));
                }
                println!(
                    "dspine-stages mlp={encoding:?} prompt={prompt} position={position}{line}"
                );
                let normed = worst_row(&got.normed, &floats(&reference.join("normed.f32")), d);
                let raw = worst_row(&got.raw, &floats(&reference.join("raw.f32")), d);
                let rms = worst_row(&got.rms, &floats(&reference.join("rms.f32")), block);
                let queries: Vec<f32> = got
                    .packed
                    .chunks_exact(3 * rank)
                    .flat_map(|row| row[..rank].iter().copied())
                    .collect();
                let query = worst_row(&queries, &floats(&reference.join("query.f32")), rank);
                println!(
                    "dspine-draft mlp={encoding:?} prompt={prompt} position={position} anchor={anchor} \
                     normed={normed:.2e} raw={raw:.2e} rms={rms:.2e} query={query:.2e}"
                );
                let worst = normed.max(raw).max(rms).max(query);
                if tolerance.is_some_and(|tolerance| worst > tolerance) {
                    failures.push(format!("{encoding:?} {prompt} {position}: {worst:.3e}"));
                }
                let (agree, margin) = parting(&walked, &reference);
                let candidates: Vec<u32> = std::fs::read(reference.join("candidates.u32"))
                    .expect("the reference's candidates")
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| u32::from_le_bytes(*word))
                    .collect();
                let same_sets = walked
                    .candidates
                    .iter()
                    .zip(candidates.as_chunks::<16>().0)
                    .filter(|(card, reference)| card[..] == reference[..])
                    .count();
                println!(
                    "dspine-walk mlp={encoding:?} prompt={prompt} position={position} agree={agree}/15 \
                     parting_margin={} candidate_sets_equal={same_sets}/15 proposals={:?}",
                    margin.map_or("none".to_owned(), |margin| format!("{margin:.2e}")),
                    walked.proposals
                );
                // **A walk parts only at a near tie** of the `Q8_0` drafter: the reference's best
                // refined score leads its second by less than [`PARTING_MARGIN`] there.
                if tolerance.is_some() && margin.is_some_and(|margin| margin > PARTING_MARGIN) {
                    failures.push(format!(
                        "{encoding:?} {prompt} {position}: the walk parts at row {agree} with a \
                         reference margin of {margin:?}"
                    ));
                }
                // **The head in two stages against the BF16 head** on the same rows: how many of
                // the BF16 head's sixteen a row the coarse shortlist kept
                let (_, mut two) = draft(&mut runner, &mut drafter, &[request], &rows, &two_stage);
                let two = two.remove(0);
                let (kept, total, equal, agree) = recall(&two, &walked);
                let (reference_agree, _) = parting(&two, &reference);
                println!(
                    "dspine-coarse mlp={encoding:?} prompt={prompt} position={position} \
                     kept={kept}/{total} sets_equal={equal}/{} proposals_agree={agree}/15 \
                     reference_agree={reference_agree}/15 bf16_reference_agree={agree_bf16}/15",
                    walked.candidates.len(),
                    agree_bf16 = parting(&walked, &reference).0,
                );
                recalls.0 += kept;
                recalls.1 += total;
                recalls.2 += equal;
                recalls.3 += agree;
                recalls.4 += walked.candidates.len();
                if position == POSITIONS[POSITIONS.len() - 1] {
                    alone.push((got, walked));
                    alone_two.push(two);
                    last_anchors.push(anchor);
                }
            }
        }
        // The four seats at once: each seat's rows are the bits it drafted alone.
        let requests: Vec<DraftRequest> = (0..PROMPTS.len())
            .map(|seat| DraftRequest {
                seat,
                position: POSITIONS[POSITIONS.len() - 1],
                anchor: last_anchors[seat],
            })
            .collect();
        let mut rows = runner
            .allocate_device((requests.len() * block * d * 4) as u64)
            .expect("the rows");
        rows.write(
            0,
            &block_rows(&model, &last_anchors, shape.mask_token, block),
        )
        .expect("written");
        let (together, walks) = draft(&mut runner, &mut drafter, &requests, &rows, &head);
        let (_, walks_two) = draft(&mut runner, &mut drafter, &requests, &rows, &two_stage);
        // **A seat's walk over the head in two stages is its own** beside the other three
        for (seat, solo) in alone_two.iter().enumerate() {
            let same = walked_bits(std::slice::from_ref(&walks_two[seat]))
                == walked_bits(std::slice::from_ref(solo));
            println!("dspine-coarse-batch mlp={encoding:?} seat={seat} solo_bits={same}");
            if !same {
                failures.push(format!(
                    "{encoding:?} seat {seat}: the two-stage walk beside three is not its solo bits"
                ));
            }
        }
        // **The head split over a group of 2 and of 4**: every share's candidates and base logits,
        // merged on the host in rank order, give the whole head's walk bit for bit (a row of a
        // product and a slice's candidates depend on that row and slice alone)
        // **What a draft costs by part, at 1 to 8 seats** (the Q8_0 and W4A4 drafters alike): seats
        // 4 to 7 hold the contexts of p1 to p4 again, and each part is its own submission, timed by
        // the runner (the block's five layers, the head over the proposal rows, the scan of the
        // slices' candidates and their base logits), and the host's merge and walk
        for seat in PROMPTS.len()..2 * PROMPTS.len() {
            let directory = Path::new(dumps_file()).join(PROMPTS[seat - PROMPTS.len()]);
            fill(
                &mut runner,
                &mut drafter,
                seat,
                &floats(&directory.join("features.f32")),
                POSITIONS[POSITIONS.len() - 1],
            );
        }
        for (head_name, head) in [("bf16", &head), ("two-stage", &two_stage)] {
            for seats in [1, 2, 4, 8] {
                let requests: Vec<DraftRequest> = (0..seats)
                    .map(|seat| DraftRequest {
                        seat,
                        position: POSITIONS[POSITIONS.len() - 1],
                        anchor: last_anchors[seat % PROMPTS.len()],
                    })
                    .collect();
                let anchors: Vec<u32> = requests.iter().map(|request| request.anchor).collect();
                let mut rows = runner
                    .allocate_device((seats * block * d * 4) as u64)
                    .expect("the rows");
                rows.write(0, &block_rows(&model, &anchors, shape.mask_token, block))
                    .expect("written");
                let bytes = seats * block * d * 4;
                let source = rows.va();
                let mut costs = [0.0_f64; 5];
                for repeat in 0..3 {
                    let (plan, _) = drafter
                        .draft_plan(
                            &requests,
                            block - 1,
                            |output, _ids, _rows| {
                                Ok(Dispatch {
                                    program: Program::CopyFlat,
                                    barrier: true,
                                    workgroups: (bytes / 16).div_ceil(512).max(1) as u32,
                                    arguments: vec![
                                        (0, output),
                                        (8, source),
                                        (16, (bytes / 16) as u64),
                                    ],
                                })
                            },
                            Some(head),
                            None,
                        )
                        .expect("a draft plan");
                    let (head_at, scan_at) = drafter.plan_cuts();
                    let parts = [&plan[..head_at], &plan[head_at..scan_at], &plan[scan_at..]];
                    let mut spent = [0.0_f64; 5];
                    for (part, dispatches) in parts.iter().enumerate() {
                        let begun = std::time::Instant::now();
                        runner.submit(dispatches).expect("a part runs");
                        spent[part] = begun.elapsed().as_secs_f64() * 1e3;
                    }
                    let walked = std::time::Instant::now();
                    drafter.read_walk(&requests, block - 1).expect("walked");
                    spent[3] = walked.elapsed().as_secs_f64() * 1e3;
                    // **The layers without their attention**, timed alone (its rows are not read): what
                    // the block attention over each seat's window costs is the difference
                    let without: Vec<Dispatch> = plan[..head_at]
                        .iter()
                        .filter(|dispatch| dispatch.program != Program::AttentionFlashDspine)
                        .cloned()
                        .collect();
                    let begun = std::time::Instant::now();
                    runner
                        .submit(&without)
                        .expect("the layers without attention run");
                    spent[4] = begun.elapsed().as_secs_f64() * 1e3;
                    // **Every program of the layers alone, at one seat and at eight** (the last pass):
                    // each dispatch its own submission, summed by program, so the one that grows with
                    // the seats reads off
                    if repeat == 2 && head_name == "bf16" && (seats == 1 || seats == 8) {
                        let mut programs: std::collections::BTreeMap<String, (usize, f64)> =
                            std::collections::BTreeMap::new();
                        for dispatch in &plan[..head_at] {
                            let begun = std::time::Instant::now();
                            runner
                                .submit(std::slice::from_ref(dispatch))
                                .expect("a dispatch runs");
                            let entry = programs
                                .entry(format!("{:?}", dispatch.program))
                                .or_default();
                            entry.0 += 1;
                            entry.1 += begun.elapsed().as_secs_f64() * 1e3;
                        }
                        let mut rows: Vec<_> = programs.into_iter().collect();
                        rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
                        for (program, (count, ms)) in rows {
                            println!(
                                "dspine-program mlp={encoding:?} seats={seats} program={program} \
                             dispatches={count} ms={ms:.3}"
                            );
                        }
                    }
                    // the first pass warms the programs; the last two are averaged
                    if repeat > 0 {
                        for (cost, part) in costs.iter_mut().zip(spent) {
                            *cost += part / 2.0;
                        }
                    }
                }
                println!(
                    "dspine-cost mlp={encoding:?} head={head_name} seats={seats} layers_ms={:.2} head_ms={:.2} \
                 scan_ms={:.2} walk_ms={:.2} layers_without_attention_ms={:.2}",
                    costs[0], costs[1], costs[2], costs[3], costs[4]
                );
            }
        }
        // **Which tiling of a pass's products is fastest** (window a49-dspine-accept3: the MXFP4
        // MLP's products took 6.55 ms at 128 rows against 1.95 at sixteen): each of layer 0's
        // matrices at 16, 32, 64 and 128 rows, as one product over the pass and as products of
        // 16, 32 and 64 rows over its runs of rows (the products of one encoding answer a row the
        // same bits at every tile, so the choice is speed alone); the values are not read
        {
            let (base, planes) = drafter.layer_planes(0);
            let widest = planes
                .iter()
                .map(|(_, p)| p.columns.max(p.rows))
                .max()
                .unwrap_or(0);
            let tile = runner
                .allocate_device((128 * widest * 2) as u64)
                .expect("a tile");
            let out = runner
                .allocate_device((128 * widest * 4) as u64)
                .expect("an output");
            for (name, plane) in &planes {
                for rows in [16_usize, 32, 64, 128] {
                    for chunk in [16_usize, 32, 64, 128]
                        .into_iter()
                        .filter(|chunk| *chunk <= rows)
                    {
                        let plan: Vec<Dispatch> = (0..rows / chunk)
                            .map(|part| {
                                DSpineDrafter::product(
                                    plane,
                                    out.va() + (part * chunk * plane.rows * 4) as u64,
                                    tile.va() + (part * chunk * plane.columns * 2) as u64,
                                    base,
                                    chunk,
                                )
                                .expect("a product")
                            })
                            .collect();
                        runner.submit(&plan).expect("warm");
                        let begun = std::time::Instant::now();
                        for _ in 0..5 {
                            runner.submit(&plan).expect("timed");
                        }
                        let ms = begun.elapsed().as_secs_f64() * 1e3 / 5.0;
                        println!(
                            "dspine-tile mlp={encoding:?} plane={name} kind={:?} rows={rows} chunk={chunk} \
                             program={:?} ms={ms:.3}",
                            plane.kind, plan[0].program
                        );
                    }
                }
            }
        }
        for (head_name, head, whole) in [
            ("bf16", &head, &walks),
            ("two-stage", &two_stage, &walks_two),
        ] {
            for ranks in [2, 4] {
                let split = draft_split_on_one_card(
                    &mut runner,
                    &mut drafter,
                    &requests,
                    &rows,
                    head,
                    ranks,
                );
                let same = walked_bits(&split) == walked_bits(whole);
                println!(
                    "dspine-split mlp={encoding:?} head={head_name} ranks={ranks} walk_bits={same}"
                );
                if !same {
                    failures.push(format!(
                        "{encoding:?} {head_name}: the head split over {ranks} cards walks otherwise \
                         than the whole head"
                    ));
                }
            }
        }
        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        for (seat, (solo, solo_walk)) in alone.iter().enumerate() {
            let rows_of = |values: &[f32], width: usize| {
                bits(&values[seat * block * width..(seat + 1) * block * width])
            };
            let same = rows_of(&together.normed, d) == bits(&solo.normed)
                && rows_of(&together.raw, d) == bits(&solo.raw)
                && rows_of(&together.rms, 1) == bits(&solo.rms)
                && rows_of(&together.packed, 3 * rank) == bits(&solo.packed)
                && walks[seat].proposals == solo_walk.proposals
                && walks[seat].candidates == solo_walk.candidates
                && walks[seat]
                    .scores
                    .iter()
                    .flatten()
                    .map(|score| score.to_bits())
                    .eq(solo_walk
                        .scores
                        .iter()
                        .flatten()
                        .map(|score| score.to_bits()));
            println!("dspine-batch mlp={encoding:?} seat={seat} solo_bits={same}");
            if !same {
                failures.push(format!(
                    "{encoding:?} seat {seat}: rows beside three are not its solo bits"
                ));
            }
        }
    }
    // **The shortlist keeps the BF16 head's candidates**: at least [`TWO_STAGE_RECALL`] of every
    // row's sixteen over every prompt, position and encoding
    let (kept, total, equal, agree, rows) = recalls;
    let kept_share = kept as f64 / total.max(1) as f64;
    println!(
        "dspine-coarse-total kept={kept}/{total} share={kept_share:.4} sets_equal={equal}/{rows} \
         proposals_agree={agree}"
    );
    if kept_share < TWO_STAGE_RECALL {
        failures.push(format!(
            "the two-stage head kept {kept_share:.4} of the BF16 head's candidates"
        ));
    }
    assert!(
        failures.is_empty(),
        "{failures:#?} (Q8_0 tolerance {TOLERANCE})"
    );
}

/// **A draft of `requests` over a tensor group of `drafters.len()` ranks, every rank on this one
/// card** (TF-P02-104 S4, the drafter split over the group): each rank's own plan (its key heads, its
/// MLP columns) runs up to an exchange point, every rank's partial is read and summed by the rank tree
/// on the host ([`super::dspine::group_sum`], BF16 partials unless `bf16` is false), and the sum is
/// written back to every rank before its residual addition. Answers each rank's rows and the walk of
/// the last rank (the drafter's card, the only rank whose walk tables are built, as in serving).
///
/// With `device`, every rank's drafter carries the group's device exchange
/// ([`DSpineDrafter::set_exchange`]): each plan is cut where its sum waits for the other ranks'
/// partials, and the segments run rank by rank between the cuts, which is the order the group's
/// signals impose; nothing is summed on the host.
#[allow(clippy::too_many_arguments)]
fn draft_over_ranks(
    runner: &mut DispatchRunner,
    drafters: &mut [DSpineDrafter],
    requests: &[DraftRequest],
    rows: &MemoryBuffer,
    head: &DSpineHead,
    bf16: bool,
    device: Option<&[MemoryBuffer]>,
) -> (Vec<DraftRows>, Vec<Walked>) {
    let shape = drafters[0].shape().clone();
    let bytes = requests.len() * shape.block_size * shape.model_dim * 4;
    let want = shape.block_size - 1;
    let source = rows.va();
    let mut plans = Vec::with_capacity(drafters.len());
    let mut points = Vec::with_capacity(drafters.len());
    for drafter in drafters.iter_mut() {
        let (plan, _) = drafter
            .draft_plan(
                requests,
                want,
                |output, _ids, _rows| {
                    Ok(Dispatch {
                        program: Program::CopyFlat,
                        barrier: true,
                        workgroups: (bytes / 16).div_ceil(512).max(1) as u32,
                        arguments: vec![(0, output), (8, source), (16, (bytes / 16) as u64)],
                    })
                },
                Some(head),
                None,
            )
            .expect("a rank's draft plan");
        points.push(drafter.exchange_points().0.to_vec());
        plans.push(plan);
    }
    assert!(
        points.windows(2).all(|pair| pair[0] == pair[1]),
        "every rank's plan has its exchanges at the same points"
    );
    let cuts = points[0].clone();
    assert_eq!(cuts.len(), 2 * shape.layers, "two exchanges a layer");
    let mut starts = vec![0_usize; drafters.len()];
    for cut in cuts.iter().copied().map(Some).chain([None]) {
        for (rank, plan) in plans.iter().enumerate() {
            let end = cut.unwrap_or(plan.len());
            runner
                .submit(&plan[starts[rank]..end])
                .expect("a rank's segment runs");
            starts[rank] = end;
        }
        if let (Some(regions), Some(at)) = (device, cut)
            && at == cuts[0]
        {
            exchange_probe(
                runner,
                drafters,
                &plans,
                &mut starts,
                regions,
                requests.len(),
                bf16,
            );
        }
        if cut.is_some() && device.is_none() {
            let partials: Vec<Vec<f32>> = drafters
                .iter()
                .map(|drafter| drafter.read_partial(requests.len()).expect("a partial"))
                .collect();
            let sum = super::dspine::group_sum(&partials, bf16);
            for drafter in drafters.iter_mut() {
                drafter.write_sum(&sum).expect("the sum");
            }
        }
    }
    let rows = drafters
        .iter()
        .map(|drafter| drafter.read_draft(requests.len()).expect("read"))
        .collect();
    let walked = drafters
        .last()
        .expect("a rank")
        .read_walk(requests, want)
        .expect("the last rank's walk");
    (rows, walked)
}

/// The bits of a walk: its proposals, candidates and scores.
fn walked_bits(walked: &[Walked]) -> Vec<WalkBits> {
    walked
        .iter()
        .map(|walk| {
            (
                walk.proposals.clone(),
                walk.candidates.clone(),
                walk.scores
                    .iter()
                    .flatten()
                    .map(|score| score.to_bits())
                    .collect(),
            )
        })
        .collect()
}

/// The first index where `got` and `expected` differ in bits, and the two values there.
fn first_difference(got: &[f32], expected: &[f32]) -> Option<(usize, f32, f32)> {
    got.iter()
        .zip(expected)
        .position(|(a, b)| a.to_bits() != b.to_bits())
        .map(|at| (at, got[at], expected[at]))
}

/// **The device exchange's first point, element by element** (window a49-dspine-tp4's diagnostic):
/// once every rank has written its partial of layer 0's first exchange and none has summed, rank
/// zero's slots of that exchange's set against every rank's partial as the host carries it (rounded
/// to BF16 under that exchange), then rank zero's `DspineRankSum` alone against the host's rank-tree
/// sum; the first differing index and its values printed for each, nothing asserted here.
fn exchange_probe(
    runner: &mut DispatchRunner,
    drafters: &[DSpineDrafter],
    plans: &[Vec<Dispatch>],
    starts: &mut [usize],
    regions: &[MemoryBuffer],
    requests: usize,
    bf16: bool,
) {
    let partials: Vec<Vec<f32>> = drafters
        .iter()
        .map(|drafter| drafter.read_partial(requests).expect("a partial"))
        .collect();
    let count = partials[0].len();
    let slot_bytes = DSpineExchange::slot_bytes(drafters[0].shape(), drafters[0].draft_seats());
    for (sender, partial) in partials.iter().enumerate() {
        let carried = super::dspine::group_sum(std::slice::from_ref(partial), bf16);
        let width = if bf16 { 2 } else { 4 };
        let mut bytes = vec![0_u8; count * width];
        regions[0]
            .read(sender * slot_bytes as usize, &mut bytes)
            .expect("rank zero's slot");
        let slot: Vec<f32> = if bf16 {
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|half| f32::from_bits(u32::from(u16::from_le_bytes(*half)) << 16))
                .collect()
        } else {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect()
        };
        println!(
            "dspine-tp-probe slot sender={sender} bf16={bf16} first_difference={:?}",
            first_difference(&slot, &carried)
        );
    }
    let sum = super::dspine::group_sum(&partials, bf16);
    let at = starts[0];
    runner
        .submit(&plans[0][at..=at])
        .expect("rank zero's sum runs");
    starts[0] = at + 1;
    let summed = drafters[0].read_partial(requests).expect("rank zero's sum");
    println!(
        "dspine-tp-probe sum ranks={} bf16={bf16} first_difference={:?}",
        drafters.len(),
        first_difference(&summed, &sum)
    );
}

/// The bits of a draft's rows: the output norm's and the last write's.
fn row_bits(rows: &DraftRows) -> (Vec<u32>, Vec<u32>) {
    (
        rows.normed.iter().map(|value| value.to_bits()).collect(),
        rows.raw.iter().map(|value| value.to_bits()).collect(),
    )
}

/// **The drafter split over a tensor group answers one card's rows** (TF-P02-104 S4, the owner's terms
/// of 2026-11-09: by key head, gate and up by columns, down and the output projection by rows, two
/// exchanges a layer summed by the rank tree, BF16 by default): over groups of 2 and 4 ranks, every rank
/// emulated on this card with its own cut image (`cut_dspine_rank_image`) and its own rings filled by
/// its own capture,
/// - every rank holds the same rows' bits after the draft;
/// - each seat's rows drafted alone are its rows' bits drafted beside the other seat;
/// - the rows are one card's within [`SPLIT_TOLERANCE`] under the BF16 exchange and
///   [`SPLIT_EXACT_TOLERANCE`] under the exact one (the sums are taken in another order than one card's
///   products, so not bit for bit).
///
/// Then the same drafts with the sums on the device (`DSpineDrafter::set_exchange`: every rank's partial
/// written into its slot on every rank, PackBf16 under BF16, and `DspineRankSum` over the group's slots),
/// held to the host's sums bit for bit, rows and walk, batch and seat alone.
///
/// At both MLP encodings; the distance is held over the `Q8_0` MLP only and reported over MXFP4 W4A4,
/// whose activation quantizer flips codes on the split's other summation order (window
/// a49-dspine-tp2: 15 to 17 % under either exchange, every other assertion holding).
#[test]
#[ignore = "opens /dev/kfd and reads the drafter, the target and the S2 dumps from the card machine"]
fn the_drafter_split_over_ranks_answers_one_cards_rows() {
    use tenta_execution_artifact::{
        DSpineLayout, cut_dspine_rank_image, dspine_rank_shape, dspine_rank_shares,
    };
    let config = std::fs::read(Path::new(drafter_file()).join("config.json")).expect("config");
    let weights =
        std::fs::read(Path::new(drafter_file()).join("model.safetensors")).expect("weights");
    let model = tenta_reference::gguf::ReferenceGguf::open(target_file()).expect("the target");
    let mut runner = DispatchRunner::open().expect("a card");
    let (head_bytes, head_plane) = resident_head(&model);
    let mut head_weights = runner
        .allocate_device(head_bytes.len() as u64)
        .expect("the head's memory");
    head_weights.write(0, &head_bytes).expect("the head");
    drop(head_bytes);
    let head = DSpineHead {
        plane: head_plane,
        base: head_weights.va(),
        coarse: None,
    };
    let mut failures = Vec::new();
    // the distance from one card is held over the Q8_0 MLP alone: the W4A4 MLP's activation
    // quantizer is discontinuous, so a split's other summation order flips its codes and moves a
    // row by 10 to 18 % (window a49-dspine-tp2; the card against the reference, S3); reported there
    for (encoding, distance_held) in [(DSpineEncoding::Q8_0, true), (DSpineEncoding::Mxfp4, false)]
    {
        let image = tenta_serving::dspine::DSpineImage::convert(&config, &weights, encoding, 16)
            .expect("converted");
        let shape = image.shape.clone();
        let (block, d) = (shape.block_size, shape.model_dim);
        let seats = 2;
        let position = POSITIONS[0];
        let whole_layout = DSpineLayout::of(&shape).expect("laid");
        let fill_all = |runner: &mut DispatchRunner, drafter: &mut DSpineDrafter| {
            for (seat, prompt) in PROMPTS.iter().take(seats).enumerate() {
                let features = floats(&Path::new(dumps_file()).join(prompt).join("features.f32"));
                fill(runner, drafter, seat, &features, position);
            }
        };
        let anchors: Vec<u32> = PROMPTS
            .iter()
            .take(seats)
            .map(|prompt| tokens(&Path::new(dumps_file()).join(prompt))[position])
            .collect();
        let requests: Vec<DraftRequest> = anchors
            .iter()
            .enumerate()
            .map(|(seat, anchor)| DraftRequest {
                seat,
                position,
                anchor: *anchor,
            })
            .collect();
        let mut rows = runner
            .allocate_device((seats * block * d * 4) as u64)
            .expect("the rows");
        rows.write(0, &block_rows(&model, &anchors, shape.mask_token, block))
            .expect("written");
        let mut alone_rows = runner
            .allocate_device((block * d * 4) as u64)
            .expect("a seat's rows");
        alone_rows
            .write(
                0,
                &block_rows(&model, &anchors[..1], shape.mask_token, block),
            )
            .expect("written");
        // one card's rows, the reference of the split
        let mut whole = DSpineDrafter::new(
            runner.context(),
            shape.clone(),
            &image.bytes,
            seats,
            APPEND_ROWS,
            seats,
        )
        .expect("resident");
        whole
            .build_walk_tables(&mut runner, &head)
            .expect("the walk's tables");
        fill_all(&mut runner, &mut whole);
        let (one_card, one_card_walk) = draft(&mut runner, &mut whole, &requests, &rows, &head);
        drop(whole);
        for ranks in [2_usize, 4] {
            let rank_shape = dspine_rank_shape(&shape, ranks).expect("a rank's shape");
            let shares = dspine_rank_shares(&shape, ranks).expect("the shares");
            let mut drafters: Vec<DSpineDrafter> = shares
                .iter()
                .map(|share| {
                    let layout = DSpineLayout::of_rank(&shape, share).expect("a rank's layout");
                    let cut = cut_dspine_rank_image(&whole_layout, &layout, share, &image.bytes)
                        .expect("a rank's image");
                    DSpineDrafter::new(
                        runner.context(),
                        rank_shape.clone(),
                        &cut,
                        seats,
                        APPEND_ROWS,
                        seats,
                    )
                    .expect("a rank's drafter")
                })
                .collect();
            drafters
                .last_mut()
                .expect("a rank")
                .build_walk_tables(&mut runner, &head)
                .expect("the last rank's walk tables");
            for drafter in &mut drafters {
                fill_all(&mut runner, drafter);
            }
            // every rank's slot region: a slot a rank, the widest draft's partial in `f32`
            let slot_bytes = DSpineExchange::slot_bytes(&rank_shape, seats);
            let regions: Vec<MemoryBuffer> = (0..ranks)
                .map(|_| {
                    runner
                        .allocate_device(DSpineExchange::region_bytes(ranks, slot_bytes))
                        .expect("a rank's slots")
                })
                .collect();
            for bf16 in [true, false] {
                let (together, together_walk) = draft_over_ranks(
                    &mut runner,
                    &mut drafters,
                    &requests,
                    &rows,
                    &head,
                    bf16,
                    None,
                );
                let same_on_every_rank = together
                    .windows(2)
                    .all(|pair| row_bits(&pair[0]) == row_bits(&pair[1]));
                let (alone, alone_walk) = draft_over_ranks(
                    &mut runner,
                    &mut drafters,
                    &requests[..1],
                    &alone_rows,
                    &head,
                    bf16,
                    None,
                );
                let seat_rows = block * d;
                let alone_bits = row_bits(&alone[0]);
                let together_bits = row_bits(&together[0]);
                let own = alone_bits.0[..] == together_bits.0[..seat_rows]
                    && alone_bits.1[..] == together_bits.1[..seat_rows]
                    && walked_bits(&alone_walk)[..] == walked_bits(&together_walk)[..1];
                // the walk is not held to one card's: the rows are only within tolerance, so a
                // proposal may part where the reference's margin is small; reported only
                let agreed: Vec<usize> = together_walk
                    .iter()
                    .zip(&one_card_walk)
                    .map(|(split, one)| {
                        split
                            .proposals
                            .iter()
                            .zip(&one.proposals)
                            .take_while(|(a, b)| a == b)
                            .count()
                    })
                    .collect();
                let normed = worst_row(&together[0].normed, &one_card.normed, d);
                let raw = worst_row(&together[0].raw, &one_card.raw, d);
                let tolerance = if bf16 {
                    SPLIT_TOLERANCE
                } else {
                    SPLIT_EXACT_TOLERANCE
                };
                println!(
                    "dspine-tp mlp={encoding:?} ranks={ranks} exchange={} same_on_every_rank={same_on_every_rank} \
                     seat_alone_equals_batch={own} normed={normed:.2e} raw={raw:.2e} \
                     proposals_agreeing_with_one_card={agreed:?}",
                    if bf16 { "bf16" } else { "f32" }
                );
                let far = distance_held && normed.max(raw) > tolerance;
                if !same_on_every_rank || !own || far {
                    failures.push(format!(
                        "{encoding:?} ranks={ranks} bf16={bf16}: every_rank={same_on_every_rank} own={own} \
                         distance={:.3e}",
                        normed.max(raw)
                    ));
                }
                // **The same draft with the sums on the device**: every rank writes its partial
                // into its slot on every rank and sums the group's slots by the rank tree
                // (`DspineRankSum`), which must answer the host's rank-tree sum bit for bit, so
                // every assertion above holds of it too
                for (rank, drafter) in drafters.iter_mut().enumerate() {
                    drafter
                        .set_exchange(Some(DSpineExchange {
                            ranks,
                            rank,
                            bf16,
                            regions: regions.iter().map(MemoryBuffer::va).collect(),
                            slot_bytes,
                        }))
                        .expect("the group's exchange");
                }
                let (device, device_walk) = draft_over_ranks(
                    &mut runner,
                    &mut drafters,
                    &requests,
                    &rows,
                    &head,
                    bf16,
                    Some(&regions),
                );
                let (device_alone, device_alone_walk) = draft_over_ranks(
                    &mut runner,
                    &mut drafters,
                    &requests[..1],
                    &alone_rows,
                    &head,
                    bf16,
                    Some(&regions),
                );
                for drafter in &mut drafters {
                    drafter.set_exchange(None).expect("taken away");
                }
                let same_rows = |a: &[DraftRows], b: &[DraftRows]| {
                    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| row_bits(a) == row_bits(b))
                };
                let device_equals_host = same_rows(&device, &together)
                    && same_rows(&device_alone, &alone)
                    && walked_bits(&device_walk) == walked_bits(&together_walk)
                    && walked_bits(&device_alone_walk) == walked_bits(&alone_walk);
                println!(
                    "dspine-tp-device mlp={encoding:?} ranks={ranks} exchange={} \
                     device_equals_host={device_equals_host}",
                    if bf16 { "bf16" } else { "f32" }
                );
                if !device_equals_host {
                    failures.push(format!(
                        "{encoding:?} ranks={ranks} bf16={bf16}: the device exchange answers \
                         other bits than the host's"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

/// The split drafter's rows against one card's under the BF16 exchange: each layer's two sums carry
/// their partials' eight bits.
const SPLIT_TOLERANCE: f64 = 0.02;
/// The same under the exact exchange: only the order of the sums differs from one card's products.
const SPLIT_EXACT_TOLERANCE: f64 = 2.0e-3;

/// The frozen Qwen 3.8 27B Q4_K_M: its head is `Q6_K` (GGUF type 14).
fn q4_k_m_target_file() -> &'static str {
    tenta_test_models::path("bench/qwen38-27b-Q4_K_M.gguf")
}

/// **The Q4_K_M's `Q6_K` head on the card**, laid out as the target's resident plane is: rows in
/// groups of 32, each 256-value step the whole block as stored.
fn resident_q6_head(model: &tenta_reference::gguf::ReferenceGguf) -> (Vec<u8>, Plane) {
    use super::rerank::reference::{Q6_BLOCK_BYTES, q6_resident};
    let tensor = model.tensor("output.weight").expect("the head");
    let columns = tensor.columns().expect("columns");
    let rows = tensor.rows().expect("rows");
    let steps = columns / 256;
    let stored = model.read_rows(tensor, 0, rows).expect("the head's rows");
    assert_eq!(stored.len(), rows * steps * Q6_BLOCK_BYTES, "a Q6_K head");
    let resident = q6_resident(&stored, rows, steps);
    let bytes = resident.len();
    (
        resident,
        Plane {
            offset: 0,
            scales: 0,
            rows,
            groups: rows / 32,
            columns,
            kind: Kind::Q6,
            bytes,
            block_bytes: Q6_BLOCK_BYTES,
            group_shift: 5,
            tensor_scale: 1.0,
        },
    )
}

/// **The sixteen largest of `row`, the larger first and of equals the lower index**, as `(index,
/// value bits)`.
fn host_top16(row: &[f32]) -> Vec<(u32, u32)> {
    let mut order: Vec<usize> = (0..row.len()).collect();
    order.sort_by(|a, b| row[*b].total_cmp(&row[*a]).then(a.cmp(b)));
    order
        .iter()
        .take(16)
        .map(|at| (*at as u32, row[*at].to_bits()))
        .collect()
}

/// **A DSpine draft over a `Q6_K` target head** (TF-P02-104, DSpine over a quantized head; the frozen
/// Qwen 3.8 27B Q4_K_M, whose head the drafter could not read before `Q6Rerank`): the walk's tables
/// are built through the head's own `Q6_K` product, every proposal row's sixteen candidates are the
/// sixteen largest of the head product's logits (ties to the lower row), each candidate's base logit is
/// the host's dot of the registry's decode of its `Q6_K` row with the row's weighted pre-write tile, bit
/// for bit, and each seat's logits, candidates, base logits and walk are the same bits drafted alone
/// and beside the other three. The contexts are the S2 dumps' (the MXFP4 export's features) and the
/// block's embedding rows the MXFP4 export's: what is held here is the head's arithmetic, not the
/// drafter's agreement with this target.
///
/// **Mutation caught:** the base logits read as BF16 rows (the program chosen by the wrong encoding), a
/// candidate's row or its tile row addressed wrongly, a slice's candidates lost in the merge, or a
/// seat's head rows depending on the others.
#[test]
#[ignore = "opens /dev/kfd and reads the drafter, the Q4_K_M target and the S2 dumps from the card machine"]
fn a_draft_over_a_q6_head_reads_its_candidates_from_the_heads_logits_and_its_bases_from_its_rows() {
    use super::rerank::reference::{lane_sum, q6_row, tile_row};
    let config = std::fs::read(Path::new(drafter_file()).join("config.json")).expect("config");
    let weights =
        std::fs::read(Path::new(drafter_file()).join("model.safetensors")).expect("weights");
    let model =
        tenta_reference::gguf::ReferenceGguf::open(q4_k_m_target_file()).expect("the target");
    // the block's embedding rows from the MXFP4 export (the reference decodes no `Q4_K` embedding):
    // the same vocabulary, and what is held is the head's arithmetic over whatever rows the layers leave
    let embeddings =
        tenta_reference::gguf::ReferenceGguf::open(target_file()).expect("the embeddings");
    let mut runner = DispatchRunner::open().expect("a card");
    let (head_bytes, head_plane) = resident_q6_head(&model);
    let mut head_weights = runner
        .allocate_device(head_bytes.len() as u64)
        .expect("the head's memory");
    head_weights.write(0, &head_bytes).expect("the head");
    let head = DSpineHead {
        plane: head_plane,
        base: head_weights.va(),
        coarse: None,
    };
    let image =
        tenta_serving::dspine::DSpineImage::convert(&config, &weights, DSpineEncoding::Q8_0, 16)
            .expect("converted");
    let shape = image.shape.clone();
    let (block, d) = (shape.block_size, shape.model_dim);
    let steps = d / 256;
    let want = block - 1;
    let mut drafter = DSpineDrafter::new(
        runner.context(),
        shape.clone(),
        &image.bytes,
        PROMPTS.len(),
        APPEND_ROWS,
        PROMPTS.len(),
    )
    .expect("resident");
    drop(image);
    let started = std::time::Instant::now();
    drafter
        .build_walk_tables(&mut runner, &head)
        .expect("the walk's tables over the Q6_K head");
    println!(
        "dspine-q6 tables seconds={:.1}",
        started.elapsed().as_secs_f64()
    );
    let mut requests = Vec::new();
    for (seat, prompt) in PROMPTS.iter().enumerate() {
        let directory = Path::new(dumps_file()).join(prompt);
        let tokens = tokens(&directory);
        let features = floats(&directory.join("features.f32"));
        let position = POSITIONS[0];
        fill(&mut runner, &mut drafter, seat, &features, position);
        requests.push(DraftRequest {
            seat,
            position,
            anchor: tokens[position],
        });
    }
    let anchors: Vec<u32> = requests.iter().map(|request| request.anchor).collect();
    let mut rows = runner
        .allocate_device((requests.len() * block * d * 4) as u64)
        .expect("the rows");
    rows.write(
        0,
        &block_rows(&embeddings, &anchors, shape.mask_token, block),
    )
    .expect("written");
    let (_, together) = draft(&mut runner, &mut drafter, &requests, &rows, &head);
    let scanned = requests.len() * want;
    let read = drafter.read_head(scanned).expect("the head read");
    let share = head.plane.rows;
    let mut checked = 0;
    for row in 0..scanned {
        let logits = &read.logits[row * share..(row + 1) * share];
        assert!(
            logits.iter().all(|value| value.is_finite()),
            "row {row}'s logits"
        );
        let mut card: Vec<(u32, u32)> = (0..16)
            .map(|k| (read.ids[row * 16 + k], read.values[row * 16 + k].to_bits()))
            .collect();
        card.sort_by(|a, b| {
            f32::from_bits(b.1)
                .total_cmp(&f32::from_bits(a.1))
                .then(a.0.cmp(&b.0))
        });
        assert_eq!(card, host_top16(logits), "row {row}'s sixteen");
        let y = tile_row(&read.tile, row, d);
        for k in 0..16 {
            let id = read.ids[row * 16 + k] as usize;
            let expected = lane_sum(&q6_row(&head_bytes, id, steps), &y);
            assert_eq!(
                read.bases[row * 16 + k].to_bits(),
                expected.to_bits(),
                "row {row} candidate {k} (head row {id}): {} against {expected}",
                read.bases[row * 16 + k]
            );
            checked += 1;
        }
    }
    println!(
        "dspine-q6 rows={scanned} candidates={checked} every sixteen the logits' and every base the host's bits"
    );
    for (slot, request) in requests.iter().enumerate() {
        let mut alone_rows = runner
            .allocate_device((block * d * 4) as u64)
            .expect("the rows");
        alone_rows
            .write(
                0,
                &block_rows(&embeddings, &[request.anchor], shape.mask_token, block),
            )
            .expect("written");
        let (_, mut alone) = draft(&mut runner, &mut drafter, &[*request], &alone_rows, &head);
        let single = drafter.read_head(want).expect("the head read");
        let range = slot * want * 16..(slot + 1) * want * 16;
        assert_eq!(
            single.ids,
            read.ids[range.clone()],
            "seat {slot}'s candidates alone"
        );
        let bits = |values: &[f32]| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            bits(&single.values),
            bits(&read.values[range.clone()]),
            "seat {slot}'s logits alone"
        );
        assert_eq!(
            bits(&single.bases),
            bits(&read.bases[range]),
            "seat {slot}'s bases alone"
        );
        assert_eq!(
            bits(&single.logits),
            bits(&read.logits[slot * want * share..(slot + 1) * want * share]),
            "seat {slot}'s head rows alone"
        );
        assert_eq!(alone.remove(0), together[slot], "seat {slot}'s walk alone");
        println!(
            "dspine-q6 seat={slot} proposals={:?} alone the same bits",
            together[slot].proposals
        );
    }
}
