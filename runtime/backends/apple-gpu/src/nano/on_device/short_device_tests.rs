// =============================================================================
// File: nano/on_device/short_device_tests.rs
// Description: The greedy picks out of a short copy of an output matrix held on the device to the shared rule: the record of every
//              case, for one to six rows beside one another, the bounds, and the way back to the whole matrix.
// Example: cargo test -p tenta-backend-apple-gpu --features apple-gpu nano::on_device::short -- --ignored
// =============================================================================

use tenta_quant::block_int16::{INT16_BLOCK, Int16Block, quantize_block_int16};
use tenta_quant::short_codes::{self, BLOCK, cases};

use crate::device::{MetalBuffer, MetalDevice};
use crate::device_tests::open;
use crate::nano_price::{SHORT_CODE, SHORT_INPUTS};

use super::super::super::floats;
use super::super::super::plan::NanoPlace;
use super::super::super::units::held;
use super::super::encode;
use super::{LAUNCHES, NanoShort, OWN_GRIDS, ROUNDING, WIDTH};

const ROWS: usize = 2048;
/// What a record holds where no kernel wrote it.
const UNWRITTEN: u8 = 0xa5;

/// A decode row's product of a stored row.
fn whole(row: &[u8], readout: &[f32]) -> f32 {
    let blocks = row.as_chunks::<BLOCK>().0.iter();
    let runs = blocks.zip(readout.as_chunks::<INT16_BLOCK>().0);
    runs.fold(0., |sum, ([low, high, codes @ ..], values)| {
        let own = Int16Block {
            codes: codes.map(u8::cast_signed),
            groups: [1; 2],
            scale: tenta_quant::fp16_to_f32(u16::from_le_bytes([*low, *high])),
            minimum: None,
        };
        let (codes, scale) = quantize_block_int16(values);
        own.step(&codes, scale, sum)
    })
}

fn place(width: usize) -> NanoPlace {
    NanoPlace {
        at: 0,
        code: SHORT_CODE,
        width,
        rows: ROWS,
        stride: width / 32 * BLOCK,
    }
}

/// The records of `readouts` side by side, and what the grids hold behind them: none of the whole matrix's where it ran nothing.
fn ran(
    device: &MetalDevice,
    own: &mut NanoShort,
    arena: &MetalBuffer,
    readouts: &[&[f32]],
) -> (Vec<[u32; 4]>, Vec<u32>) {
    let bytes = readouts.iter().copied().flatten();
    let bytes = bytes.flat_map(|value| value.to_le_bytes());
    let mut room = vec![
        held(device, &bytes.collect::<Vec<_>>()).expect("readouts"),
        device.allocate(SHORT_INPUTS * 16).expect("records"),
    ];
    room[1].as_bytes_mut().fill(UNWRITTEN);
    assert!(own.answers(readouts.len()));
    let slots = own.lend(&mut room);
    let laid = [7_u32; 3 * LAUNCHES].map(u32::to_le_bytes);
    room[3].as_bytes_mut()[OWN_GRIDS..][..12 * LAUNCHES].copy_from_slice(laid.as_flattened());
    let mut batch = device.batch_with(&mut room, true).expect("a batch");
    for step in own.steps(arena, slots, (0, 1), readouts.len()) {
        encode(&mut batch, step).expect("a step");
    }
    batch.finish_spans().expect("it runs");
    let word = |own: &[u8; 4]| u32::from_le_bytes(*own);
    let grids = room[3].as_bytes()[OWN_GRIDS..][..12 * LAUNCHES]
        .as_chunks::<4>()
        .0;
    let grids = grids.iter().map(word).collect();
    let records = room[1].as_bytes().as_chunks::<16>().0.iter();
    let records = records.take(readouts.len()).map(|own| {
        let words = own.as_chunks::<4>().0;
        std::array::from_fn(|at| word(&words[at]))
    });
    let records = records.collect();
    own.take_back(&mut room, slots);
    (records, grids)
}

/// **Every record is the shared rule's**, whatever rows stand beside a readout, over the cases every backend answers; no bound is
/// below the true one; and a token taken out of the picks comes back with its bound.
///
/// **Mutation:** leave the offset of a block's sum out, or a word's last codes: a pick is lost.
#[test]
#[ignore = "opens the Apple GPU"]
fn a_pick_out_of_a_short_copy_is_that_of_every_score() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let part = place(WIDTH);
    for case in cases::all(WIDTH, ROWS) {
        let arena = held(device, &case.matrix).expect("the matrix");
        let mut own = NanoShort::compile(device, part, &arena).expect("the copy");
        let laid = own.bounds.as_bytes().to_vec();
        let stored = case.matrix.chunks_exact(part.stride);
        for (token, (row, bound)) in stored.zip(floats(&laid)).enumerate() {
            let least = short_codes::row_bound(row, ROUNDING);
            let fits = bound >= least && bound <= least * 1.0001;
            let none = !least.is_finite() && !bound.is_finite();
            assert!(fits || none, "{}, {token}: {bound} {least}", case.name);
        }
        for hushed in &case.hushed {
            own.hush(hushed);
            let wanted = case.readouts.iter().map(|readout| {
                let exact = |row: &[u8]| whole(row, readout);
                let own = short_codes::pick(&case.matrix, readout, ROUNDING, hushed, exact);
                let token = own.token.unwrap_or(u32::MAX);
                [token, own.candidates, own.value.to_bits(), 0]
            });
            let wanted = wanted.collect::<Vec<_>>();
            for beside in 1..=SHORT_INPUTS {
                let readouts = case.readouts.chunks(beside);
                for (readouts, wanted) in readouts.zip(wanted.chunks(beside)) {
                    let readouts = readouts.iter().map(Vec::as_slice).collect::<Vec<_>>();
                    let (got, grids) = ran(device, &mut own, &arena, &readouts);
                    assert_eq!(got, wanted, "{}, {beside} {hushed:?}", case.name);
                    assert!(grids.iter().all(|own| *own == 0));
                }
            }
        }
        own.hush(&[]);
        assert_eq!(own.bounds.as_bytes(), laid);
    }
}

/// **Where more rows stay than the short road takes, it writes no record** and leaves the launches of the whole matrix as the host
/// laid them.
#[test]
#[ignore = "opens the Apple GPU"]
fn too_many_rows_are_the_whole_matrixs() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let cases = cases::all(WIDTH, ROWS);
    let case = cases.iter().find(|own| own.name == cases::SMALL);
    let case = case.expect("codes that say little");
    let arena = held(device, &case.matrix).expect("the matrix");
    let mut own = NanoShort::compile(device, place(WIDTH), &arena).expect("the copy");
    own.most = 16;
    let (records, grids) = ran(device, &mut own, &arena, &[&case.readouts[0]]);
    assert_eq!(records, [[u32::from_le_bytes([UNWRITTEN; 4]); 4]]);
    assert!(grids.iter().all(|own| *own == 7));
}
