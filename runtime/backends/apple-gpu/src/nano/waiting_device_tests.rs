// =============================================================================
// File: nano/waiting_device_tests.rs
// Description: A recurrent block of NemoChonk Nano whose rows wait for a commit, held on the device to the same rows run one
//              behind another, bit for bit: what every row answers, the matrix and the history.
// Example: cargo test -p tenta-backend-apple-gpu --features apple-gpu nano::waiting_device_tests -- --ignored
// =============================================================================

use crate::device::{MetalBuffer, MetalDevice, MetalView};
use crate::device_tests::open;
use crate::kernels::{NanoDelta, NanoDeltaWaits};
use crate::nano_price::{
    CHANNELS, HISTORY_BYTES, MATRIX_BYTES, RECURRENT_HEADS, WAITING_BYTES, WAITING_ROWS,
};

use super::rows::{NanoRows, RUN, Waits, rows_at, rows_at_mut};
use super::units::{Draw, held};
use super::words;

const RATES: usize = 4 * RECURRENT_HEADS;
const ANSWER: usize = 64 * RECURRENT_HEADS;

/// The projected channels and the rates of consecutive rows of a seat, and the block's convolution.
struct Block {
    sides: [MetalBuffer; 3],
    rates: MetalBuffer,
    weights: MetalBuffer,
}

/// What a seat keeps of the block, and what its rows answered.
struct Seat {
    history: MetalBuffer,
    matrix: MetalBuffer,
    kept: MetalBuffer,
    answers: Vec<u8>,
}

fn floats_of(device: &MetalDevice, values: impl IntoIterator<Item = f32>) -> MetalBuffer {
    held(device, &words(values.into_iter().map(f32::to_bits))).expect("a buffer")
}

impl Seat {
    fn new(device: &MetalDevice) -> Self {
        let empty = |bytes| device.allocate(bytes).expect("a buffer");
        Self {
            history: empty(HISTORY_BYTES),
            matrix: empty(MATRIX_BYTES),
            kept: empty(WAITING_BYTES),
            answers: Vec::new(),
        }
    }

    /// Runs `rows` of the block behind those that wait, of block `at` of the room; `stored` of both are the state's.
    fn run(
        &mut self,
        device: &MetalDevice,
        (convolution, delta): (&NanoRows, &NanoDelta),
        block: &Block,
        rows: std::ops::Range<usize>,
        waits: Option<Waits>,
        at: usize,
    ) {
        let waiting = waits.map_or(0, |own| own.waiting);
        let walked = waiting + rows.len();
        let mut mixed = device.allocate(walked * CHANNELS * 4).expect("a buffer");
        let mut out = device.allocate(rows.len() * ANSWER * 4).expect("a buffer");
        let sides = [&block.sides[0], &block.sides[1], &block.sides[2]];
        let weights = MetalView::new(&block.weights, 0, CHANNELS * 16).expect("the weights");
        let kept = waits.map(|own| (own, Waits::channels(&mut self.kept, at).expect("the room")));
        let job = convolution.convolution(
            rows.clone(),
            sides,
            weights,
            &mut self.history,
            (&mut mixed, 0),
            kept,
        );
        device.run(&[job.expect("a dispatch")]).expect("it runs");
        let own = rows_at(&block.rates, rows.clone(), RATES * 4).expect("the rates");
        let read = MetalView::new(&mixed, 0, walked * CHANNELS * 4).expect("the rows");
        let count = rows.len();
        let to = rows_at_mut(&mut out, 0..count, ANSWER * 4).expect("the answers");
        let (count, heads) = (count as u32, RECURRENT_HEADS as u32);
        let job = match waits {
            None => delta.nano_delta_f32(count, heads, read, own, &mut self.matrix, to),
            Some(waits) => {
                let waits = NanoDeltaWaits {
                    waiting: waits.waiting as u32,
                    stored: waits.stored as u32,
                    side: waits.side as u32,
                    kept: Waits::rates(&mut self.kept, at).expect("the room"),
                };
                delta.nano_delta_waiting((count, heads), read, own, &mut self.matrix, to, waits)
            }
        };
        device.run(&[job.expect("a dispatch")]).expect("it runs");
        self.answers.extend(out.as_bytes());
    }
}

/// **Every way four rows may be verified and kept leaves the state the kept rows leave one behind another**: a verify, the
/// commit of its first rows, then the next pass, which may be a verify again or a pass that stores all it runs.
#[test]
#[ignore = "opens the Metal device"]
fn a_verifys_rows_wait_and_the_kept_ones_are_stored_by_the_next_pass() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let kernels = (
        &NanoRows::compile(device).expect("the rows' kernels"),
        &NanoDelta::compile(device).expect("the delta's"),
    );
    let mut draw = Draw::new();
    const ROWS: usize = 24;
    let block = Block {
        sides: [3072, 9216, 4608].map(|width| floats_of(device, draw.halves(ROWS * width))),
        rates: {
            // the decays, then the gates of a row
            let values = draw.halves(ROWS * RATES).into_iter().map(f32::abs);
            let values = values.enumerate().map(|(at, x)| {
                let gate = x / (1. + x);
                let decays = at % RATES < RECURRENT_HEADS;
                if decays { -0.05 * gate } else { gate }
            });
            floats_of(device, values)
        },
        weights: floats_of(device, draw.halves(CHANNELS * 4)),
    };
    // the rows one behind another, and what a seat holds behind each
    let mut alone = Seat::new(device);
    let mut behind = vec![(
        alone.history.as_bytes().to_vec(),
        alone.matrix.as_bytes().to_vec(),
    )];
    for row in 0..ROWS {
        alone.run(device, kernels, &block, row..row + 1, None, 0);
        behind.push((
            alone.history.as_bytes().to_vec(),
            alone.matrix.as_bytes().to_vec(),
        ));
    }
    let answer = |row: usize| &alone.answers[row * ANSWER * 4..][..ANSWER * 4];
    let mut checks = 0;
    // and in passes of any length, on both sides of a run of the convolution and across its runs
    for cuts in [&[ROWS][..], &[RUN, RUN + 1, 7], &[1, 2, RUN + 5, 8]] {
        let mut own = Seat::new(device);
        let mut first = 0;
        for &count in cuts {
            own.run(device, kernels, &block, first..first + count, None, 0);
            first += count;
            let (history, matrix) = &behind[first];
            assert!(own.history.as_bytes() == history && own.matrix.as_bytes() == matrix);
            checks += 1;
        }
        assert!(first == ROWS && own.answers == alone.answers, "{cuts:?}");
    }
    // a room holds a part for every recurrent block, and no part is another's
    for (at, first) in [(0, 1..=WAITING_ROWS), (31, 3..=4)] {
        for rows in first {
            for kept in 0..=rows {
                for cut in [rows, 1] {
                    let mut own = Seat::new(device);
                    own.run(device, kernels, &block, 0..5, None, at);
                    let mut stands = 5;
                    let mut side = 0;
                    let mut held_back = 0;
                    // two verifies, each of one pass or a pass a row, then a pass that stores everything
                    for _ in 0..2 {
                        let mut ran = 0;
                        while ran < rows {
                            let count = cut.min(rows - ran);
                            let waits = Waits {
                                waiting: held_back + ran,
                                stored: held_back,
                                side,
                            };
                            let from = stands + ran;
                            let before = own.answers.len();
                            own.run(device, kernels, &block, from..from + count, Some(waits), at);
                            for (row, got) in own.answers[before..].chunks(ANSWER * 4).enumerate() {
                                assert!(
                                    got == answer(from + row),
                                    "row {} of a verify",
                                    from + row
                                );
                                checks += 1;
                            }
                            (side, held_back, ran) = (1 - side, 0, ran + count);
                        }
                        let (history, matrix) = &behind[stands];
                        assert!(
                            own.history.as_bytes() == history && own.matrix.as_bytes() == matrix
                        );
                        (stands, held_back) = (stands + kept, kept);
                    }
                    let waits = (held_back > 0).then_some(Waits {
                        waiting: held_back,
                        stored: held_back + 2,
                        side,
                    });
                    let before = own.answers.len();
                    own.run(device, kernels, &block, stands..stands + 2, waits, at);
                    assert!(own.answers[before..] == [answer(stands), answer(stands + 1)].concat());
                    let (history, matrix) = &behind[stands + 2];
                    assert!(
                        own.history.as_bytes() == history && own.matrix.as_bytes() == matrix,
                        "{kept} of {rows} rows kept, {cut} a pass"
                    );
                    checks += 3;
                }
            }
        }
    }
    eprintln!("waiting rows: {checks} checks");
}
