// =============================================================================
// File: gemma4_ring.rs
// Description: Gemma 4's sliding-window ring on an NVIDIA card (ADR-0069 amendment of 2026-12-05, decision 10): a seat
//              whose sliding lanes dropped their heads before every pass (and whose dropped blocks another seat wrote
//              over) answers every logits row of a seat that kept them, bit for bit, past the window, alone, in a batch
//              and over chunks off the block grid. E2B. The script is the constants at the top, for AMD's twin.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --test gemma4_ring -- --ignored --test-threads=1
// =============================================================================

#![cfg(any(target_os = "linux", windows))]

use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;
use tenta_backend_nvidia::dense::DenseEngine;
use tenta_backend_nvidia::driver::{Card, Driver};
use tenta_backend_nvidia::engine::{CUDA_POOL_BLOCK_POSITIONS, EngineLimits, StepRow};
use tenta_execution_artifact::{BindingSchemaExpectation, ResidentMetadata};
use tenta_schedule::shared_kv::RowsRead;

/// The model file under the test-models directory: E2B, two sliding lanes of a 512-position window beside one full lane.
const MODEL: &str = "bench/gemma-4-E2B_q4_0-it.gguf";

/// **The prompt's tokens**: past three of E2B's 512-position windows, so the rings drop through most of the prompt and
/// at every decode step, and the decode steps stand past three windows.
const PROMPT_TOKENS: usize = 2_000;

/// **The served prompt chunk** (the policy's `prefill_chunk_tokens`, the word a ring is cut for): the passes of the modes
/// alone and in a batch, each beginning on the block grid.
const SERVED_CHUNK: usize = 256;

/// **Chunks off the block grid**, taken in turn (96, 200, 96, ...): passes that begin inside a block, so a pass's drop
/// point falls between the served chunk's.
const OFF_GRID_CHUNKS: [usize; 2] = [96, 200];

/// **The decode steps after the prompt**: one row a seat a step, each its own pass and its own drop.
const DECODE_STEPS: usize = 8;

/// The positions of a pool block.
const BLOCK_POSITIONS: usize = CUDA_POOL_BLOCK_POSITIONS as usize;

/// The seeds of the prompt, the decode tokens and the tokens the reuser writes over the dropped blocks.
const PROMPT_SEED: u32 = 71;
const DECODE_SEED: u32 = 72;
const REUSER_SEED: u32 = 73;

/// **The modes**: a name, the prompt's chunk widths taken in turn (the last repeated), and whether the two seats step
/// in one batch (each pass both seats' rows) or alone (the kept seat's pass, then the dropped seat's).
const MODES: [(&str, &[usize], bool); 3] = [
    ("alone", &[SERVED_CHUNK], false),
    ("in a batch", &[SERVED_CHUNK], true),
    ("over chunks off the grid", &OFF_GRID_CHUNKS, false),
];

/// The seat that keeps every block of every lane from entry 0, origin 0: the reference.
const KEPT: usize = 0;
/// The seat whose sliding lanes drop their heads to each pass's drop point ([`drop_point`]).
const DROPPED: usize = 1;
/// **The seat that writes over the dropped seat's dropped blocks** before its next pass, as a pool hands a freed block
/// to another seat: a pass that read a dropped block would read the reuser's keys and values.
const REUSER: usize = 2;

/// **A sliding lane's drop point for a pass whose first row is `first`** (decision 3, the shared
/// `SeatLanes::first_read`): the block of the tile of `first − (window − 1)`, where the pass's walk begins. The blocks
/// below it are the pass's mark; the dropped seat drops them before the pass, the earliest a ring may.
const fn drop_point(first: usize, window: usize) -> usize {
    first.saturating_sub(window.saturating_sub(1)) / BLOCK_POSITIONS
}

/// **The image a load of the Gemma 4 file carries**: its resident metadata (the `decode-v1` binding) and its weights and
/// constants spans, every source's bytes read from the file as stored.
struct Image {
    metadata: ResidentMetadata,
    weights: Vec<u8>,
    constants: Vec<u8>,
}

impl Image {
    fn read(model: &str) -> Self {
        use tenta_model_formats::{
            GgufDocument, GgufLimits, GgufReadConstruction, GgufReadInput, GgufReadOutcome,
        };
        let path = tenta_test_models::path(model);
        let mut read = GgufReadConstruction::<std::io::Empty>::holding(
            GgufReadInput::Path {
                path: path.to_owned().into(),
            },
            GgufLimits::default(),
        );
        GgufDocument::read(&mut read, None).expect("read");
        let GgufReadOutcome::Ready(ready) = read.into_ready() else {
            panic!("not read");
        };
        let schema = tenta_serving::ManifestProducer::decoder_binding_schema().expect("the schema");
        let binding = BindingSchemaExpectation {
            id: schema.id().as_str().to_owned(),
            version: schema.version().get(),
            hash: schema.canonical_hash().clone(),
        };
        let metadata = tenta_serving::gemma4_artifact::gemma4_resident(ready.document(), &binding)
            .expect("the resident metadata")
            .metadata;
        let end = |span: u32| {
            metadata
                .sources
                .iter()
                .filter(|source| source.destination_span == span)
                .map(|source| (source.destination_offset + source.destination_length) as usize)
                .max()
                .unwrap_or(0)
        };
        let (mut weights, mut constants) = (vec![0_u8; end(0)], vec![0_u8; end(1)]);
        let mut file = std::fs::File::open(path).expect("the file");
        for source in &metadata.sources {
            let into = if source.destination_span == 0 {
                &mut weights
            } else {
                &mut constants
            };
            let at = source.destination_offset as usize;
            file.seek(SeekFrom::Start(source.source_byte_offset))
                .expect("seek");
            file.read_exact(&mut into[at..at + source.destination_length as usize])
                .expect("the source's bytes");
        }
        Self {
            metadata,
            weights,
            constants,
        }
    }
}

/// **The pool's layout as the engine states it** ([`DenseEngine::kv_lanes`]): a seat's table regions, one a lane
/// (`seat * lanes + lane`), each its own run of `max_blocks` pool blocks.
struct Layout {
    lanes: usize,
    /// The sliding lanes, in lane order.
    sliding: Vec<usize>,
    /// The one window every sliding lane reads.
    window: usize,
    max_blocks: usize,
}

impl Layout {
    fn of(engine: &DenseEngine, max_blocks: usize) -> Self {
        let lanes = engine
            .kv_lanes()
            .expect("Gemma 4's pool is laid out by lanes");
        let windows: Vec<Option<usize>> = lanes.lanes().iter().map(|lane| lane.window).collect();
        let sliding: Vec<usize> = (0..windows.len())
            .filter(|&lane| windows[lane].is_some())
            .collect();
        let window = windows[sliding[0]].expect("a sliding lane's window");
        assert!(
            sliding.iter().all(|&lane| windows[lane] == Some(window)),
            "every sliding lane reads one window"
        );
        assert!(
            sliding.len() < windows.len(),
            "a full lane beside the rings"
        );
        Self {
            lanes: windows.len(),
            sliding,
            window,
            max_blocks,
        }
    }

    fn region(&self, seat: usize, lane: usize) -> usize {
        seat * self.lanes + lane
    }

    /// The pool blocks of `seat`'s lane `lane`, from position 0.
    fn blocks(&self, seat: usize, lane: usize) -> Vec<u32> {
        let region = self.region(seat, lane);
        (region * self.max_blocks..(region + 1) * self.max_blocks)
            .map(|block| u32::try_from(block).expect("a block id"))
            .collect()
    }
}

/// **Every lane of every seat holds its own blocks from entry 0, origin 0**: the start of a mode.
fn keep_every_lane(engine: &mut DenseEngine, layout: &Layout) {
    for seat in [KEPT, DROPPED, REUSER] {
        for lane in 0..layout.lanes {
            let region = layout.region(seat, lane);
            engine
                .set_table_row(region, &layout.blocks(seat, lane))
                .expect("a lane's row");
            engine
                .write_lane_origin(region, 0)
                .expect("a lane's origin");
        }
    }
}

/// **The dropped seat's sliding lanes drop their heads for a pass whose first row is `first`**: each lane's origin set to
/// the pass's drop point and its row written from that block (the same blocks, shifted down); then the reuser writes
/// over every block dropped since the last drop (its sliding lanes' rows are the dropped seat's blocks, its prompt rows
/// those blocks' positions). Answers the origin written, `dropped` the blocks dropped so far.
fn drop_heads(
    engine: &mut DenseEngine,
    layout: &Layout,
    first: usize,
    dropped: &mut usize,
    reuser_tokens: &[u32],
) -> usize {
    let origin = drop_point(first, layout.window);
    assert!(origin >= *dropped, "a ring's head never comes back");
    if origin == *dropped {
        return origin;
    }
    for &lane in &layout.sliding {
        let region = layout.region(DROPPED, lane);
        engine
            .write_lane_origin(region, u32::try_from(origin).expect("an origin"))
            .expect("the dropped lane's origin");
        engine
            .set_table_row(region, &layout.blocks(DROPPED, lane)[origin..])
            .expect("the dropped lane's row");
    }
    for &lane in &layout.sliding {
        engine
            .set_table_row(
                layout.region(REUSER, lane),
                &layout.blocks(DROPPED, lane)[..origin],
            )
            .expect("the reuser's row over the dropped blocks");
    }
    let (from, to) = (*dropped * BLOCK_POSITIONS, origin * BLOCK_POSITIONS);
    for start in (from..to).step_by(SERVED_CHUNK) {
        let end = (start + SERVED_CHUNK).min(to);
        engine
            .step_reading(
                &rows_of(REUSER, &reuser_tokens[start..end], start),
                end - start,
                RowsRead::None,
            )
            .expect("the reuser's pass over the dropped blocks");
    }
    *dropped = origin;
    origin
}

fn card() -> Arc<Card> {
    Driver::load().expect("driver").open(0).expect("card")
}

/// `count` token ids drawn from `seed` among the vocabulary's ordinary rows, after the beginning of text (2).
fn prompt(seed: u32, count: usize) -> Vec<u32> {
    let mut state = seed;
    std::iter::once(2)
        .chain((1..count).map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            1_000 + state % 30_000
        }))
        .collect()
}

fn rows_of(seat: usize, tokens: &[u32], first: usize) -> Vec<StepRow> {
    tokens
        .iter()
        .enumerate()
        .map(|(index, &token)| StepRow {
            slot: u32::try_from(seat).expect("a seat"),
            token,
            position: u32::try_from(first + index).expect("a position"),
        })
        .collect()
}

fn bits(engine: &DenseEngine, row: usize) -> Vec<u32> {
    engine
        .logits(row)
        .expect("a row's logits")
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

/// **One pass of `width` rows per seat from `first`** (`tokens`, both seats'): a prompt pass reading every row, or a
/// decode step (`decode`), the two seats in one batch (`together`) or the kept seat's pass and then the dropped seat's.
/// Every row of the dropped seat answers the kept seat's bits. Answers the rows compared.
fn pass(
    engine: &mut DenseEngine,
    (mode, together, decode): (&str, bool, bool),
    first: usize,
    tokens: &[u32],
) -> usize {
    let width = tokens.len();
    let step = |engine: &mut DenseEngine, rows: &[StepRow]| {
        if decode {
            engine.step(rows, width).expect("a decode step");
        } else {
            engine
                .step_reading(rows, width, RowsRead::Every)
                .expect("a prompt pass");
        }
    };
    let (kept, dropped): (Vec<Vec<u32>>, Vec<Vec<u32>>) = if together {
        let mut rows = rows_of(KEPT, tokens, first);
        rows.extend(rows_of(DROPPED, tokens, first));
        step(engine, &rows);
        (
            (0..width).map(|row| bits(engine, row)).collect(),
            (width..2 * width).map(|row| bits(engine, row)).collect(),
        )
    } else {
        step(engine, &rows_of(KEPT, tokens, first));
        let kept = (0..width).map(|row| bits(engine, row)).collect();
        step(engine, &rows_of(DROPPED, tokens, first));
        (kept, (0..width).map(|row| bits(engine, row)).collect())
    };
    for (row, (kept, dropped)) in kept.iter().zip(&dropped).enumerate() {
        assert!(
            kept == dropped,
            "{mode}: position {}: the dropped seat's row differs from the kept seat's",
            first + row
        );
    }
    width
}

/// **A seat whose sliding lanes dropped their heads answers the bits of a seat that kept them** (ignored: a card and the
/// E2B file; decision 10 of the ADR-0069 amendment of 2026-12-05). Three seats on distinct blocks: the kept seat holds
/// every lane's blocks from entry 0 at origin 0; before each pass the dropped seat's sliding lanes take the pass's drop
/// point as their origin ([`drop_point`]) and their rows from that block, its full lane at origin 0; the reuser writes over
/// every dropped block before the pass. Over [`PROMPT_TOKENS`] tokens and [`DECODE_STEPS`] steps in each of [`MODES`],
/// every prompt row (all read) and every decode row of the dropped seat is the kept seat's, bit for bit; the dropped
/// seat's origins are past zero at every pass past the window's first block, and a decode step stands past three
/// windows.
///
/// **Mutation.** Read a sliding lane's entry without its origin, walk a sliding layer below its window's tile, or read a
/// full layer through an origin: the dropped seat reads blocks the reuser wrote or past its row, and a row differs.
#[test]
#[ignore = "a card and the E2B file"]
fn a_ring_that_dropped_its_head_answers_the_bits_of_one_that_kept_it() {
    let image = Image::read(MODEL);
    let card = card();
    let max_blocks = (PROMPT_TOKENS + DECODE_STEPS).div_ceil(BLOCK_POSITIONS);
    let lanes = tenta_pool_runtime::KvRows::of(&image.metadata.shape)
        .expect("the rows")
        .lanes()
        .lanes()
        .len();
    let mut engine = DenseEngine::from_gemma4(
        &card,
        &image.metadata,
        &(&image.weights[..], &image.constants[..]),
        EngineLimits {
            seats: 3,
            pool_blocks: 3 * lanes * max_blocks,
            max_blocks,
            // the kept seat holds every block from origin 0, past any ring's bound: passes as wide as its positions make
            // a ring lane's step table stride (the ring's bound over the widest pass) the whole table, so it fits
            max_rows: PROMPT_TOKENS + DECODE_STEPS,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        },
        (false, None),
        0,
    )
    .expect("the engine");
    // every prompt row of a pass of both seats is read and compared
    engine
        .keep_logits_for(2 * SERVED_CHUNK)
        .expect("the logits of every row");
    let layout = Layout::of(&engine, max_blocks);
    assert_eq!(layout.lanes, lanes, "the engine's lanes are its shape's");
    assert_eq!(
        Some(layout.window),
        image
            .metadata
            .gemma4
            .as_ref()
            .map(|block| block.sliding_window as usize),
        "the rings' window is the model's"
    );
    assert!(
        (PROMPT_TOKENS..PROMPT_TOKENS + DECODE_STEPS).any(|position| position >= 3 * layout.window),
        "a decode step stands past three windows"
    );
    let tokens = prompt(PROMPT_SEED, PROMPT_TOKENS);
    let decodes = prompt(DECODE_SEED, DECODE_STEPS + 1)[1..].to_vec();
    let reuser_tokens = prompt(REUSER_SEED, PROMPT_TOKENS + DECODE_STEPS);
    for (mode, chunks, together) in MODES {
        keep_every_lane(&mut engine, &layout);
        let mut dropped = 0;
        // (the pass's first row, the origin the dropped seat's rings read it at)
        let mut origins = Vec::new();
        let mut compared = 0;
        let mut first = 0;
        for width in chunks.iter().copied().cycle() {
            if first == PROMPT_TOKENS {
                break;
            }
            let end = (first + width).min(PROMPT_TOKENS);
            let origin = drop_heads(&mut engine, &layout, first, &mut dropped, &reuser_tokens);
            origins.push((first, origin));
            compared += pass(
                &mut engine,
                (mode, together, false),
                first,
                &tokens[first..end],
            );
            first = end;
        }
        for (step, &token) in decodes.iter().enumerate() {
            let position = PROMPT_TOKENS + step;
            let origin = drop_heads(&mut engine, &layout, position, &mut dropped, &reuser_tokens);
            origins.push((position, origin));
            compared += pass(&mut engine, (mode, together, true), position, &[token]);
        }
        assert_eq!(compared, PROMPT_TOKENS + DECODE_STEPS, "{mode}: every row");
        let past = origins
            .iter()
            .filter(|&&(first, _)| first >= layout.window - 1 + BLOCK_POSITIONS)
            .count();
        assert!(past > 0, "{mode}: passes past the window");
        for &(first, origin) in &origins {
            if first >= layout.window - 1 + BLOCK_POSITIONS {
                assert!(origin > 0, "{mode}: the pass at {first} dropped nothing");
            }
        }
        let deepest = origins.iter().map(|&(_, origin)| origin).max().unwrap_or(0);
        assert!(
            deepest * BLOCK_POSITIONS >= 2 * layout.window,
            "{mode}: the rings dropped {deepest} blocks, less than two windows"
        );
        println!(
            "{mode}: {compared} rows of the dropped seat the kept seat's bits; {past} of {} passes past the window, \
             origins up to {deepest} blocks, every dropped block written over by the reuser",
            origins.len()
        );
    }
}
