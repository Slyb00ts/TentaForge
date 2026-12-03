// =============================================================================
// File: dspine_device_tests.rs
// Description: The DSpine drafter's Metal kernels (TF-P02-104, Apple port slice A3) on small synthetic inputs against the f64 definitions of tenta-reference::dspine: the bridge's row scale (read and code), message and finish, the ring append, and the causal windowed block attention, its mask exact to the position, and a seat's rows the same bits alone, beside other seats and in a ring slid to another base.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu dspine_device -- --include-ignored --test-threads=1
// =============================================================================

//! **Bounds.** Each kernel computes in `f32` what the reference computes in `f64`; a bound is the
//! kernel's own rounding, stated against the magnitudes it adds (`u` the `f32` unit roundoff,
//! 2^-24), never a figure fitted to what the device answered:
//!
//! - *Row scale.* A row's sum of squares adds `width / 256` positive terms a thread then folds
//!   eight levels: at most `(width / 256 + 8) u` relative; the square root halves it, the reciprocal
//!   and the product add three `u`. Held to `(width / 256 + 16) u` relative.
//! - *Message.* `x = (q + s) + b` rounds twice (`2u (|q| + |s| + |b|)` absolute), the logistic's
//!   slope is at most 1/4, `exp`, the reciprocal and the product a few `u`: held to `|v| (u (|q| +
//!   |s| + |b|) + 16u)`.
//! - *Finish.* One fused multiply-add: one rounding of the exact value, so within one unit in the
//!   last place of the reference's `f64` sum (itself one rounding of the exact value).
//! - *Append.* `half(x)` rounds to nearest even: equal, bit for bit, to `tenta_quant::f32_to_fp16`.
//! - *Attention.* The keys and values are the ring's halves, given to the reference widened exactly,
//!   and so are the queries (the matrix units read half queries): what remains is each
//!   probability rounded to half before the product with the values (2^-11 relative) and `f32`
//!   sums, so a row differs from the reference by at most `2^-10 max |v|`.

use crate::device::MetalBuffer;
use crate::device_tests::open;
use crate::kernels::DspineAttentionShape;
use tenta_reference::dspine::{
    BlockAttention, block_attention, bridge_code, bridge_finish, bridge_message, bridge_read,
};

const UNIT: f64 = f32::EPSILON as f64 / 2.0;

macro_rules! open {
    () => {
        match open() {
            Some(opened) => opened,
            None => return,
        }
    };
}

/// xorshift64*: deterministic test data with no dependency.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Uniform in `[-scale, scale)`.
    fn uniform(&mut self, scale: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1_u64 << 23) as f32 - 1.0) * scale
    }

    fn values(&mut self, count: usize, scale: f32) -> Vec<f32> {
        (0..count).map(|_| self.uniform(scale)).collect()
    }
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn filled(device: &crate::device::MetalDevice, bytes: &[u8]) -> MetalBuffer {
    let mut buffer = device.allocate(bytes.len().max(4)).expect("a buffer");
    buffer.as_bytes_mut()[..bytes.len()].copy_from_slice(bytes);
    buffer
}

fn floats_of(buffer: &MetalBuffer, count: usize) -> Vec<f32> {
    buffer.as_bytes()[..count * 4]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

/// The `f32` value nearest `value`'s half: what the ring holds.
fn halved(value: f32) -> f32 {
    tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(value))
}

/// **The row scale is the bridge's read and its code**: the read's rows and rms within the bound
/// of the module documentation of `bridge_read`; the code's rows within it of `bridge_code`, each
/// block's first row the anchor's code copied bit for bit and its norm left as it was.
///
/// **Mutation.** Divide the sum by the width in the code, drop the `FLT_MIN` floor's `max`, or copy
/// the anchor into another row: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_row_scale_is_the_bridges_read_and_code() {
    let opened = open!();
    let (device, kernels) = (&opened.device, &opened.kernels);
    let mut numbers = Numbers(0x5eed_0001);
    // The read: model-width rows, one of them nothing but zeros (the floor's row).
    let (rows, width, epsilon) = (6_usize, 5120_usize, 1e-6_f32);
    let mut input = numbers.values(rows * width, 3.0);
    input[2 * width..3 * width].fill(0.0);
    let source = filled(device, &bytes_of(&input));
    let unused = device.allocate(4).expect("a word");
    let mut out = device.allocate(rows * width * 4).expect("out");
    let mut norms = device.allocate(rows * 4).expect("norms");
    device
        .run(&[kernels
            .dspine_row_scale_f32(
                (rows as u32, width as u32, 0),
                (1.0 / width as f32, epsilon, 1.0),
                &source,
                &unused,
                &mut out,
                &mut norms,
            )
            .expect("a dispatch")])
        .expect("ran");
    let (got, got_norms) = (floats_of(&out, rows * width), floats_of(&norms, rows));
    let bound = (width as f64 / 256.0 + 16.0) * UNIT;
    for row in 0..rows {
        let (rms, normalized) =
            bridge_read(&input[row * width..(row + 1) * width], f64::from(epsilon));
        let norm = f64::from(got_norms[row]);
        assert!(
            (norm - rms).abs() <= bound * rms.max(f64::from(f32::MIN_POSITIVE)),
            "read row {row}: rms {norm} against {rms}"
        );
        for (column, (device, reference)) in got[row * width..(row + 1) * width]
            .iter()
            .zip(&normalized)
            .enumerate()
        {
            let (device, reference) = (f64::from(*device), f64::from(*reference));
            assert!(
                (device - reference).abs() <= bound * reference.abs(),
                "read row {row} column {column}: {device} against {reference}"
            );
        }
    }
    // The code: two blocks of four rows of the code's width, each block's first row an anchor.
    let (rows, width, block) = (8_usize, 1024_usize, 4_usize);
    let input = numbers.values(rows * width, 0.5);
    let anchors = numbers.values(rows / block * width, 1.0);
    let source = filled(device, &bytes_of(&input));
    let anchor_buffer = filled(device, &bytes_of(&anchors));
    let mut out = device.allocate(rows * width * 4).expect("out");
    let sentinel = f32::from_bits(0x7fc0_0123);
    let mut norms = filled(device, &bytes_of(&vec![sentinel; rows]));
    device
        .run(&[kernels
            .dspine_row_scale_f32(
                (rows as u32, width as u32, block as u32),
                (1.0, epsilon, (width as f32).sqrt()),
                &source,
                &anchor_buffer,
                &mut out,
                &mut norms,
            )
            .expect("a dispatch")])
        .expect("ran");
    let (got, got_norms) = (floats_of(&out, rows * width), floats_of(&norms, rows));
    for row in 0..rows {
        let got_row = &got[row * width..(row + 1) * width];
        if row % block == 0 {
            let anchor = &anchors[row / block * width..(row / block + 1) * width];
            assert!(
                got_row
                    .iter()
                    .zip(anchor)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "code row {row}: not the anchor's code"
            );
            assert_eq!(
                got_norms[row].to_bits(),
                sentinel.to_bits(),
                "an anchor row's norm"
            );
            continue;
        }
        let code = bridge_code(&input[row * width..(row + 1) * width], f64::from(epsilon));
        for (column, (device, reference)) in got_row.iter().zip(&code).enumerate() {
            let (device, reference) = (f64::from(*device), f64::from(*reference));
            assert!(
                (device - reference).abs() <= bound * reference.abs(),
                "code row {row} column {column}: {device} against {reference}"
            );
        }
    }
}

/// **The message and the write's addition are the bridge's**: the message within its bound of
/// `bridge_message`, zero (bit for bit) on each block's first row; the addition within one unit in
/// the last place of `bridge_finish`, each block's first row the residual bit for bit.
///
/// **Mutation.** Take the sender or the value from the same row instead of the one before it, or
/// let a block's first row read the row before it (the last row of the previous block): this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_message_and_the_finish_are_the_bridges() {
    let opened = open!();
    let (device, kernels) = (&opened.device, &opened.kernels);
    let mut numbers = Numbers(0x5eed_0002);
    let (rows, rank, block) = (8_usize, 512_usize, 4_usize);
    let packed = numbers.values(rows * 3 * rank, 4.0);
    let bias = numbers.values(rank, 1.0);
    let packed_buffer = filled(device, &bytes_of(&packed));
    let bias_buffer = filled(device, &bytes_of(&bias));
    let mut out = filled(device, &bytes_of(&vec![1.0; rows * rank]));
    device
        .run(&[kernels
            .dspine_message_f32(
                (rows as u32, rank as u32, block as u32),
                &packed_buffer,
                &bias_buffer,
                &mut out,
            )
            .expect("a dispatch")])
        .expect("ran");
    let got = floats_of(&out, rows * rank);
    for first in (0..rows).step_by(block) {
        let reference = bridge_message(
            &packed[first * 3 * rank..(first + block) * 3 * rank],
            &bias,
            rank,
            block,
        );
        for row in 0..block {
            for index in 0..rank {
                let device = got[(first + row) * rank + index];
                if row == 0 {
                    assert_eq!(device.to_bits(), 0, "row {first}: a block's first row");
                    continue;
                }
                let at = |part: usize, offset: usize| {
                    f64::from(packed[(first + offset) * 3 * rank + part * rank + index]).abs()
                };
                let (q, s, v) = (at(0, row), at(1, row - 1), at(2, row - 1));
                let bound = v * (UNIT * (q + s + f64::from(bias[index]).abs()) + 16.0 * UNIT);
                let reference = f64::from(reference[row * rank + index]);
                assert!(
                    (f64::from(device) - reference).abs() <= bound,
                    "row {} index {index}: {device} against {reference}",
                    first + row
                );
            }
        }
    }
    // The write's addition.
    let width = 5120_usize;
    let raw = numbers.values(rows * width, 2.0);
    let delta = numbers.values(rows * width, 0.1);
    let rms: Vec<f32> = (0..rows)
        .map(|_| numbers.uniform(1.0).abs() + 0.01)
        .collect();
    let raw_buffer = filled(device, &bytes_of(&raw));
    let delta_buffer = filled(device, &bytes_of(&delta));
    let rms_buffer = filled(device, &bytes_of(&rms));
    let mut out = device.allocate(rows * width * 4).expect("out");
    device
        .run(&[kernels
            .dspine_finish_f32(
                (rows as u32, width as u32, block as u32),
                (&raw_buffer, &delta_buffer, &rms_buffer),
                &mut out,
            )
            .expect("a dispatch")])
        .expect("ran");
    let got = floats_of(&out, rows * width);
    let rms_wide: Vec<f64> = rms.iter().map(|value| f64::from(*value)).collect();
    for first in (0..rows).step_by(block) {
        let span = first * width..(first + block) * width;
        let reference = bridge_finish(
            &raw[span.clone()],
            &delta[span],
            &rms_wide[first..first + block],
            width,
        );
        for (at, reference) in reference.iter().enumerate() {
            let device = got[first * width + at];
            if at < width {
                assert_eq!(device.to_bits(), raw[first * width + at].to_bits());
                continue;
            }
            let ulp = f32::from_bits(reference.abs().to_bits() + 1) - reference.abs();
            assert!(
                (device - reference).abs() <= ulp,
                "row {} column {}: {device} against {reference}",
                first + at / width,
                at % width
            );
        }
    }
}

/// **The append writes each row's halves where its target names, and nothing for a skipped row.**
#[test]
#[ignore = "opens the Metal device"]
fn the_append_writes_the_named_rows_as_halves() {
    let opened = open!();
    let (device, kernels) = (&opened.device, &opened.kernels);
    let mut numbers = Numbers(0x5eed_0003);
    let (rows, width, ring_rows) = (5_usize, 1024_usize, 12_usize);
    let keys = numbers.values(rows * width, 8.0);
    let values = numbers.values(rows * width, 8.0);
    let targets: [u32; 5] = [7, u32::MAX, 0, 11, 3];
    let target_bytes: Vec<u8> = targets
        .iter()
        .flat_map(|target| target.to_le_bytes())
        .collect();
    let (key_buffer, value_buffer) = (
        filled(device, &bytes_of(&keys)),
        filled(device, &bytes_of(&values)),
    );
    let target_buffer = filled(device, &target_bytes);
    let mut key_rings = filled(device, &vec![0xab; ring_rows * width * 2]);
    let mut value_rings = filled(device, &vec![0xcd; ring_rows * width * 2]);
    device
        .run(&[kernels
            .dspine_append_f16(
                (rows as u32, width as u32),
                (&key_buffer, &value_buffer),
                &target_buffer,
                (&mut key_rings, &mut value_rings),
            )
            .expect("a dispatch")])
        .expect("ran");
    let half_at = |buffer: &MetalBuffer, row: usize, column: usize| {
        let at = (row * width + column) * 2;
        u16::from_le_bytes([buffer.as_bytes()[at], buffer.as_bytes()[at + 1]])
    };
    for ring_row in 0..ring_rows {
        let source = targets
            .iter()
            .position(|target| *target as usize == ring_row);
        for column in 0..width {
            let (key, value) = (
                half_at(&key_rings, ring_row, column),
                half_at(&value_rings, ring_row, column),
            );
            match source {
                Some(row) => {
                    assert_eq!(key, tenta_quant::f32_to_fp16(keys[row * width + column]));
                    assert_eq!(
                        value,
                        tenta_quant::f32_to_fp16(values[row * width + column])
                    );
                }
                None => assert_eq!(
                    (key, value),
                    (0xabab, 0xcdcd),
                    "ring row {ring_row} written"
                ),
            }
        }
    }
    // A target past the rings is refused before anything is encoded.
    let past: Vec<u8> = [0_u32, 1, 2, 3, ring_rows as u32]
        .iter()
        .flat_map(|target| target.to_le_bytes())
        .collect();
    let past = filled(device, &past);
    assert!(
        kernels
            .dspine_append_f16(
                (rows as u32, width as u32),
                (&key_buffer, &value_buffer),
                &past,
                (&mut key_rings, &mut value_rings),
            )
            .is_err()
    );
}

/// The published drafter's attention geometry: 32 query heads over 8 key heads of 128.
const HEADS: usize = 32;
const KV_HEADS: usize = 8;
const WIDTH: usize = 128;
const BLOCK: usize = 16;
const KV: usize = KV_HEADS * WIDTH;

/// **One seat's attention inputs**: logical keys and values of positions `0 .. first + block`
/// (half values widened), and the block's queries (half values widened).
struct Seat {
    first: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
    queries: Vec<f32>,
}

impl Seat {
    fn new(numbers: &mut Numbers, first: usize) -> Self {
        let positions = first + BLOCK;
        Self {
            first,
            keys: numbers
                .values(positions * KV, 2.0)
                .into_iter()
                .map(halved)
                .collect(),
            values: numbers
                .values(positions * KV, 1.0)
                .into_iter()
                .map(halved)
                .collect(),
            queries: numbers
                .values(BLOCK * HEADS * WIDTH, 2.0)
                .into_iter()
                .map(halved)
                .collect(),
        }
    }

    /// The reference's rows for this seat within `window`.
    fn reference(&self, window: usize) -> Vec<f32> {
        let context = self.first * KV;
        block_attention(
            BlockAttention {
                heads: HEADS,
                kv_heads: KV_HEADS,
                head_dim: WIDTH,
                block: BLOCK,
                window,
            },
            (&self.keys[..context], &self.values[..context]),
            self.first,
            &self.queries,
            (&self.keys[context..], &self.values[context..]),
        )
    }
}

/// Where a seat's ring sits in the rings buffer and the logical position its row zero holds.
#[derive(Clone, Copy)]
struct Placed {
    ring: usize,
    base: usize,
}

/// **The device's rows of `seats` in one dispatch pair**, each placed as `placed` says in rings of
/// `ring` positions: its keys and values from `base` written as halves, its queries in slot order.
fn attend(
    opened: &crate::device_tests::Opened,
    seats: &[(&Seat, Placed)],
    (window, ring): (usize, usize),
) -> Vec<Vec<f32>> {
    let (device, kernels) = (&opened.device, &opened.kernels);
    let rings = seats
        .iter()
        .map(|(_, placed)| placed.ring + 1)
        .max()
        .unwrap_or(1);
    let mut key_rings = vec![0_u8; rings * ring * KV * 2];
    let mut value_rings = vec![0_u8; rings * ring * KV * 2];
    let mut records = Vec::new();
    let mut queries = Vec::new();
    for (seat, placed) in seats {
        for position in placed.base..seat.first + BLOCK {
            let row = placed.ring * ring + position - placed.base;
            for column in 0..KV {
                let at = (row * KV + column) * 2;
                key_rings[at..at + 2].copy_from_slice(
                    &tenta_quant::f32_to_fp16(seat.keys[position * KV + column]).to_le_bytes(),
                );
                value_rings[at..at + 2].copy_from_slice(
                    &tenta_quant::f32_to_fp16(seat.values[position * KV + column]).to_le_bytes(),
                );
            }
        }
        for word in [placed.ring * ring, seat.first, placed.base, 0] {
            records.extend((word as u32).to_le_bytes());
        }
        queries.extend(bytes_of(&seat.queries));
    }
    let shape = DspineAttentionShape {
        heads: HEADS as u32,
        kv_heads: KV_HEADS as u32,
        width: WIDTH as u32,
        block: BLOCK as u32,
        window: window as u32,
        seats: seats.len() as u32,
        ring: ring as u32,
    };
    let mut set = vec![
        filled(device, &records),
        filled(device, &queries),
        filled(device, &key_rings),
        filled(device, &value_rings),
        device.allocate(shape.partial_bytes()).expect("partials"),
        device.allocate(shape.query_bytes()).expect("out"),
    ];
    {
        let mut batch = device.batch(&mut set).expect("a batch");
        batch
            .encode(move |set| {
                let ([seats, query, keys, values], [partials]) = set.slots([0, 1, 2, 3], [4])?;
                kernels.dspine_attention_partials_f16(shape, seats, query, (keys, values), partials)
            })
            .expect("partials");
        batch
            .encode(move |set| {
                let ([seats, partials], [out]) = set.slots([0, 4], [5])?;
                kernels.dspine_attention_combine_f32(shape, seats, partials, out)
            })
            .expect("combine");
        batch.finish().expect("ran");
    }
    let rows = BLOCK * HEADS * WIDTH;
    let all = floats_of(&set[5], seats.len() * rows);
    all.chunks_exact(rows).map(<[f32]>::to_vec).collect()
}

fn same_bits(left: &[f32], right: &[f32]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(a, b)| a.to_bits() == b.to_bits())
}

/// The block rows (of 16) whose bits differ between two answers.
fn moved_rows(left: &[f32], right: &[f32]) -> Vec<usize> {
    let row = HEADS * WIDTH;
    (0..BLOCK)
        .filter(|block_row| {
            !same_bits(
                &left[block_row * row..(block_row + 1) * row],
                &right[block_row * row..(block_row + 1) * row],
            )
        })
        .collect()
}

/// **What one layer's block attention costs over full windows of 8,192 positions** at 1, 2, 4 and 8
/// seats: the partials and their combine in one command buffer, the median of nine after a warm-up.
#[test]
#[ignore = "a timing, not a check: run alone with --nocapture"]
fn the_block_attention_timing() {
    let opened = open!();
    let (device, kernels) = (&opened.device, &opened.kernels);
    let (window, ring) = (8_192_usize, 8_400_usize);
    let first = 9_000_usize;
    let base = first + 1 - window;
    for seats in [1_usize, 2, 4, 8] {
        let shape = DspineAttentionShape {
            heads: HEADS as u32,
            kv_heads: KV_HEADS as u32,
            width: WIDTH as u32,
            block: BLOCK as u32,
            window: window as u32,
            seats: seats as u32,
            ring: ring as u32,
        };
        let records: Vec<u8> = (0..seats)
            .flat_map(|seat| [(seat * ring) as u32, first as u32, base as u32, 0])
            .flat_map(u32::to_le_bytes)
            .collect();
        let mut numbers = Numbers(0x5eed_0005);
        let halves = |numbers: &mut Numbers, count: usize| -> Vec<u8> {
            (0..count)
                .flat_map(|_| tenta_quant::f32_to_fp16(numbers.uniform(1.0)).to_le_bytes())
                .collect()
        };
        let mut set = vec![
            filled(device, &records),
            filled(
                device,
                &bytes_of(&numbers.values(seats * BLOCK * HEADS * WIDTH, 1.0)),
            ),
            filled(device, &halves(&mut numbers, seats * ring * KV)),
            filled(device, &halves(&mut numbers, seats * ring * KV)),
            device.allocate(shape.partial_bytes()).expect("partials"),
            device.allocate(shape.query_bytes()).expect("out"),
        ];
        let mut spans = Vec::new();
        for _ in 0..10 {
            let mut batch = device.batch(&mut set).expect("a batch");
            batch
                .encode(move |set| {
                    let ([seats, query, keys, values], [partials]) =
                        set.slots([0, 1, 2, 3], [4])?;
                    kernels.dspine_attention_partials_f16(
                        shape,
                        seats,
                        query,
                        (keys, values),
                        partials,
                    )
                })
                .expect("partials");
            batch
                .encode(move |set| {
                    let ([seats, partials], [out]) = set.slots([0, 4], [5])?;
                    kernels.dspine_attention_combine_f32(shape, seats, partials, out)
                })
                .expect("combine");
            spans.push(batch.finish().expect("ran").gpu_seconds * 1e3);
        }
        spans.remove(0);
        spans.sort_by(f64::total_cmp);
        eprintln!(
            "dspine attention one layer seats={seats} window={window}: {:.3} ms (min {:.3} max {:.3})",
            spans[4], spans[0], spans[8]
        );
    }
}

/// **The block attention is the reference's, its mask exact, and a seat's rows its own**:
///
/// 1. At the published window of 8,192 (a block at 8,300, the window reaching back past a split
///    boundary) and at a window of 100 (a block at 300, and at 40 where the window reaches
///    position 0), every row within `2^-10 max |v|` of `block_attention`.
/// 2. The oldest key row 0 sees (`first + 1 - window`) moves row 0 alone; a key one position older
///    moves nothing; the block's last key moves its last row alone.
/// 3. A seat's rows are the same bits alone, beside two other seats in the dispatch (other rings,
///    positions and bases), and in a ring slid to another base and ring.
///
/// **Mutation.** Drop the window's lower bound, or make the causal bound inclusive of the next
/// row, or cut the splits from the ring's base instead of position 0: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_block_attention_is_the_references_and_a_seats_rows_are_its_own() {
    let opened = open!();
    let mut numbers = Numbers(0x5eed_0004);
    let ring = 8_400_usize;
    for (window, first) in [(8_192_usize, 8_300_usize), (100, 300), (100, 40)] {
        let seat = Seat::new(&mut numbers, first);
        let base = (first + 1).saturating_sub(window).saturating_sub(5);
        let placed = Placed { ring: 1, base };
        let got = attend(&opened, &[(&seat, placed)], (window, ring)).remove(0);
        let reference = seat.reference(window);
        let largest = seat.values.iter().fold(0.0_f32, |a, b| a.max(b.abs()));
        let bound = f64::from(largest) / 1024.0;
        let worst = got
            .iter()
            .zip(&reference)
            .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
            .fold(0.0, f64::max);
        eprintln!(
            "dspine attention window={window} first={first}: worst {worst:.3e} of bound {bound:.3e}"
        );
        assert!(
            worst <= bound,
            "window {window} at {first}: {worst} past {bound}"
        );

        // 2. the mask, exact to the position
        let probe = |position: usize| {
            let mut moved = Seat {
                first: seat.first,
                keys: seat.keys.clone(),
                values: seat.values.clone(),
                queries: seat.queries.clone(),
            };
            for column in 0..KV {
                moved.keys[position * KV + column] = -moved.keys[position * KV + column] + 0.5;
                moved.values[position * KV + column] = halved(3.0);
            }
            moved_rows(
                &got,
                &attend(&opened, &[(&moved, placed)], (window, ring)).remove(0),
            )
        };
        if first + 1 > window {
            assert_eq!(probe(first + 1 - window), vec![0], "row 0's oldest key");
            if first + 1 - window > base {
                assert!(
                    probe(first - window).is_empty(),
                    "a key past every row's window"
                );
            }
        }
        assert_eq!(
            probe(first + BLOCK - 1),
            vec![BLOCK - 1],
            "the block's last key"
        );

        // 3. beside other seats, and slid
        let left = Seat::new(&mut numbers, first + 777);
        let right = Seat::new(&mut numbers, (first / 2).max(1));
        let beside = attend(
            &opened,
            &[
                (
                    &left,
                    Placed {
                        ring: 0,
                        base: (left.first + 1).saturating_sub(window),
                    },
                ),
                (&seat, Placed { ring: 2, base }),
                (&right, Placed { ring: 3, base: 0 }),
            ],
            (window, ring),
        );
        assert!(
            same_bits(&beside[1], &got),
            "window {window}: the seat beside two others"
        );
        let slid = Placed {
            ring: 0,
            base: (first + 1).saturating_sub(window),
        };
        let again = attend(&opened, &[(&seat, slid)], (window, ring)).remove(0);
        assert!(
            same_bits(&again, &got),
            "window {window}: the seat in a slid ring"
        );
    }
}

/// **The candidates are each row's sixteen best by the greedy pick's order**: the device's slices
/// merged on the host (`crate::dspine::dspine_candidates`) answer, index and bits, the definition
/// (`crate::dspine::sixteen_of`) over rows of the published vocabulary's width with heavy ties,
/// both zeros, infinities and NaNs; a row of fewer than sixteen numbers answers none; and a row's
/// records have the same bits alone and beside other rows.
///
/// **Mutation.** Merge by the higher index among equal keys, let a NaN in, or let a thread skip an
/// element its stride names: this fails.
#[test]
#[ignore = "opens the Metal device"]
fn the_candidates_are_each_rows_sixteen_best() {
    use crate::kernels::{DSPINE_TOP, DSPINE_TOP_SLICES};
    let opened = open!();
    let (device, kernels) = (&opened.device, &opened.kernels);
    let mut numbers = Numbers(0x5eed_0016);
    let (rows, width) = (6_usize, 248_320_usize);
    let mut values: Vec<f32> = (0..rows * width)
        .map(|_| (numbers.next() % 2001) as f32 / 100.0 - 10.0)
        .collect();
    // row 1: a tie of the largest value across slices; row 2: NaNs and both zeros at the top;
    // row 3: an infinity; row 4: every number in one slice's tail; row 5: fewer than sixteen
    for at in [5, 7_761, 100_000, 248_319] {
        values[width + at] = 30.0;
    }
    for at in 0..64 {
        values[2 * width + at * 1_000] = f32::NAN;
    }
    values[2 * width + 12] = 40.0;
    values[2 * width + 13] = 0.0;
    values[3 * width + 77] = f32::INFINITY;
    values[3 * width + 78] = f32::NEG_INFINITY;
    values[4 * width..5 * width].fill(-1.0);
    for at in 0..20 {
        values[4 * width + width - 1 - at] = at as f32;
    }
    values[5 * width..6 * width].fill(f32::NAN);
    for at in 0..15 {
        values[5 * width + at * 9_000] = at as f32;
    }
    let source = filled(device, &bytes_of(&values));
    let records = DSPINE_TOP_SLICES * DSPINE_TOP;
    let run = |source: &MetalBuffer, rows: usize| -> (Vec<u32>, Vec<u32>) {
        let mut ids = device.allocate(rows * records * 4).expect("ids");
        let mut bits = device.allocate(rows * records * 4).expect("bits");
        device
            .run(&[kernels
                .dspine_top16_f32((rows as u32, width as u32), source, &mut ids, &mut bits)
                .expect("a dispatch")])
            .expect("ran");
        let words = |buffer: &MetalBuffer| -> Vec<u32> {
            buffer.as_bytes()[..rows * records * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes(*word))
                .collect()
        };
        (words(&ids), words(&bits))
    };
    let (ids, bits) = run(&source, rows);
    let merged = crate::dspine::dspine_candidates(&ids, &bits, DSPINE_TOP_SLICES);
    for row in 0..rows {
        let expected = crate::dspine::sixteen_of(&values[row * width..(row + 1) * width]);
        match (merged[row], expected) {
            (Some(got), Some(want)) => assert!(
                got.iter()
                    .zip(&want)
                    .all(|(a, b)| a.0 == b.0 && a.1.to_bits() == b.1.to_bits()),
                "row {row}: {got:?} against {want:?}"
            ),
            (None, None) => {}
            other => panic!("row {row}: {other:?}"),
        }
    }
    assert!(merged[5].is_none(), "fewer than sixteen numbers");
    assert_eq!(merged[3].expect("a row")[0].0, 77, "the infinity first");
    assert_eq!(merged[2].expect("a row")[0].0, 12);
    // a row's records alone are its records among the others
    for row in [0_usize, 2, 4] {
        let alone = filled(device, &bytes_of(&values[row * width..(row + 1) * width]));
        let (alone_ids, alone_bits) = run(&alone, 1);
        assert_eq!(
            alone_ids,
            ids[row * records..(row + 1) * records],
            "row {row}"
        );
        assert_eq!(
            alone_bits,
            bits[row * records..(row + 1) * records],
            "row {row}"
        );
    }
}
