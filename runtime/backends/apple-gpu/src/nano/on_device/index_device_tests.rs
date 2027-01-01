// =============================================================================
// File: nano/on_device/index_device_tests.rs
// Description: The steps by which a prompt's sparse block picks its positions, as a pass lays them, held on the device to the
//              definition: from the block's input over what its index is asked with to the picks.
// Example: cargo test -p tenta-backend-apple-gpu --features apple-gpu nano::on_device::index -- --ignored
// =============================================================================

use crate::device::{MetalBuffer, MetalView};
use crate::device_tests::open;
use crate::kernels::NanoDelta;
use crate::nano_price::{
    EXTENT_BYTES, INDEX, INDEX_SIDES, LIMIT, MODEL_WIDTH, NORM_BYTES, SIDE_WIDTH, SIDES, STREAMS,
    index_at, wide, wide_bytes,
};

use super::super::floats;
use super::super::pass::Parts;
use super::super::plan::{NanoPlace, NanoPlan, Sparse, StreamsRead};
use super::super::products::NanoTiles;
use super::super::rows::NanoRows;
use super::super::sparse::Codes;
use super::super::turns::picked::index_score;
use super::super::turns::{NanoTurns, PassSpan, RowKind};
use super::super::turns_device_tests::best;
use super::super::units::{Draw, NanoUnits, UnitAnswer, half_bytes, held, stride, tiles_of};
use super::{Kernels, Lane, Pass, SeatRows, encode};

/// The GGUF type of the matrices, BF16.
const CODE: u32 = 30;
/// The sparse block whose place in an extent is written and read.
const BLOCK: usize = 3;

/// **A prompt's rows attend to the positions that the definition picks**, where the block's own steps make what the index is asked
/// with: the products of its normalized rows, taken again here in `f32` and rounded to FP16 by the host, score the stored index
/// rows as defined.
///
/// **Mutation:** ask the index with `UnitAnswer::Sums`: the tiles read `f32` words as FP16, some of which are no numbers, and a site is
/// reported.
#[test]
#[ignore = "opens the Apple GPU"]
fn a_prompts_block_picks_by_its_own_queries() {
    // a full tile of rows and a part of one
    const ROWS: usize = 11;
    const ANSWERS: usize = INDEX_SIDES * INDEX;
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let mut draw = Draw::new();
    let mut stored = Vec::new();
    let mut place = |rows: usize| {
        let own = NanoPlace {
            at: stored.len(),
            code: CODE,
            width: MODEL_WIDTH,
            rows,
            stride: stride(CODE, MODEL_WIDTH),
        };
        stored.extend(draw.weights(own));
        own
    };
    let query = place(SIDES * SIDE_WIDTH);
    let norm = |value: f64, width: usize| [vec![value; width], vec![0.; width]];
    let own = Sparse {
        project: [query, place(SIDE_WIDTH), place(SIDE_WIDTH), place(INDEX)],
        // the step that reads it is not run
        output: query,
        ask: place(ANSWERS),
        gate: place(INDEX_SIDES),
        key_norm: norm(1., INDEX),
        query_norm: norm(1., MODEL_WIDTH),
    };
    let arena = held(device, &stored).expect("the matrices");
    let gain = StreamsRead {
        mix: [1.; STREAMS],
        gain: query,
    };
    let parts = Parts {
        tiles: NanoTiles::compile(device, &[]).expect("the books"),
        rows: NanoRows::compile(device).expect("the kernels"),
        delta: NanoDelta::compile(device).expect("the kernels"),
        codes: Codes::new(),
        plan: NanoPlan {
            blocks: Vec::new(),
            head: gain,
            output: query,
            embedding: query,
        },
    };
    // a gain of one and no bias for every block
    let norms = [1f32, 0.].map(|value| value.to_le_bytes().repeat(MODEL_WIDTH));
    let norms = norms.concat();
    let matrices = own.project.into_iter().chain([own.ask, own.gate]);
    let matrices = matrices.map(|part| (part, false));
    let kernels = Kernels {
        units: NanoUnits::compile(device, matrices, &UnitAnswer::TEXT, &parts.tiles, &[])
            .expect("the units"),
        turns: NanoTurns::compile(device).expect("the kernels"),
        coded: None,
        short: None,
        norms: held(device, &norms.repeat(NORM_BYTES / norms.len())).expect("the norms"),
    };

    let span = PassSpan {
        kind: RowKind::Prompt,
        first: 0,
        base: LIMIT + 300,
        rows: ROWS,
    };
    let used = [
        wide::INPUT_HALF,
        wide::QUERY_ROWS,
        wide::KEY,
        wide::VALUE,
        wide::INDEX,
        wide::INDEX_GATE,
        wide::NORMED,
        wide::INDEX_QUERY,
        wide::SCORED,
        wide::PICKED,
        wide::ATTENDED_HALF,
        wide::STATUS,
    ];
    let bytes = |slot| {
        if used.contains(&slot) {
            wide_bytes(slot)
        } else {
            16
        }
    };
    let mut room = (0..wide::COUNT)
        .map(|slot| device.allocate(bytes(slot)))
        .collect::<Result<Vec<_>, _>>()
        .expect("a pass's buffers");
    let input = half_bytes(&draw.halves(ROWS * MODEL_WIDTH));
    room[wide::INPUT_HALF].as_bytes_mut()[..input.len()].copy_from_slice(&input);
    room[wide::STATUS].as_bytes_mut().fill(u8::MAX);
    let extents = [room.len(), room.len() + 1];
    for _ in extents {
        let codes = (0..EXTENT_BYTES).map(|_| draw.next() as u8 & 0xbf);
        room.push(held(device, &codes.collect::<Vec<_>>()).expect("an extent"));
    }
    let seats = [SeatRows {
        span,
        set: 0,
        extents: &extents,
        waits: None,
        keeps: None,
        mixed: 0,
    }];
    let pass = Pass {
        own: &kernels,
        parts: &parts,
        tiles: &parts.tiles,
        coded: None,
        arena: &arena,
        seats: &seats,
        count: ROWS,
        laid: ROWS,
        kind: span.kind,
        heads: &[],
        stores: false,
        mixer: None,
    };
    let mut lane = Lane::new();
    pass.sparse(&mut lane, &own, BLOCK, 0);
    // the output's product is written over the picks
    lane.pop_back();
    let mut batch = device.batch_with(&mut room, true).expect("a batch");
    for step in lane {
        encode(&mut batch, step).expect("a step");
    }
    batch.finish_spans().expect("it runs");
    let reported = &room[wide::STATUS].as_bytes()[..ROWS * 4];
    assert!(
        reported.iter().all(|&byte| byte == u8::MAX),
        "a site is reported"
    );

    let mut asked: MetalBuffer = device.allocate(ROWS * ANSWERS * 4).expect("the sums");
    for run in tiles_of(ROWS) {
        let normed = &room[wide::NORMED];
        let normed = MetalView::new(normed, 0, normed.byte_len()).expect("the rows");
        let sides = (normed, &mut asked);
        let job = kernels
            .units
            .rows(pass.matrix_in(own.ask), sides, run, UnitAnswer::Sums);
        device.run(&[job.expect("a dispatch")]).expect("it runs");
    }
    let asked = floats(asked.as_bytes());
    let gate = floats(&room[wide::INDEX_GATE].as_bytes()[..ROWS * INDEX_SIDES * 4]);
    let picked = room[wide::PICKED].as_bytes().chunks(LIMIT * 4);
    for (row, picked) in picked.take(ROWS).enumerate() {
        let query = &asked[row * ANSWERS..][..ANSWERS];
        let gate = &gate[row * INDEX_SIDES..][..INDEX_SIDES];
        let score = |position: usize| {
            let extent = room[extents[position / LIMIT]].as_bytes();
            let codes = &extent[index_at(BLOCK) + position % LIMIT * INDEX..][..INDEX];
            index_score(query, gate, codes)
        };
        let scores = (0..=span.base + row).map(score).collect::<Vec<_>>();
        let wanted = best(&scores).into_iter().map(|at| at as u32);
        let own = picked.as_chunks::<4>().0.iter();
        let own = own.map(|&word| u32::from_le_bytes(word));
        let (own, wanted) = (own.collect::<Vec<_>>(), wanted.collect::<Vec<_>>());
        let missed = wanted.iter().filter(|&at| !own.contains(at)).count();
        assert!(
            own == wanted,
            "row {row}: {missed} of {LIMIT} picks are not the definition's"
        );
    }
}
