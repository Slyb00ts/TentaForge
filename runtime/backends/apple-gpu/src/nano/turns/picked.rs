// =============================================================================
// File: nano/turns/picked.rs
// Description: A prompt row's index scores and its attention as the matrix units take them: their definition for the host, and
//              the question every device answers before a prompt rests on them.
// Example: turns.answers_the_definition(&device)?;
// =============================================================================

use crate::device::{MetalBuffer, MetalDevice};
use crate::error::MetalError;
use crate::nano_price::{
    EXTENT_BYTES, INDEX, INDEX_SIDES, LIMIT, SIDE_WIDTH, SIDES, index_at, plane_at,
};

use super::super::units::{Draw, exponential, half_bytes, held, run_sum};
use super::super::{floats, words};
use super::{ASKING, NanoTurns, PassSpan, ROW, RowKind, SCORED, SCORED_ROW};

/// The butterfly over the 32 lanes of a SIMD group.
pub(in crate::nano) fn total(mut sums: [f32; 32]) -> f32 {
    for distance in [16, 8, 4, 2, 1] {
        let (left, right) = sums.split_at_mut(distance);
        for (sum, other) in left.iter_mut().zip(right) {
            *sum += *other;
        }
    }
    sums[0]
}

/// A value as FP16 holds it.
fn in_half(value: f32) -> f32 {
    tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(value))
}

/// An FP16 value times a stored code: exact.
fn times((value, &code): (f32, &u8)) -> f32 {
    value * tenta_numerics::nvfp4::e4m3_value(code)
}

/// What a head's score so far below the best one weighs.
pub(in crate::nano) fn share(below: f32) -> f32 {
    if below < -80. { 0. } else { exponential(below) }
}

/// What the four heads of a row's `query` score a stored position with.
pub(in crate::nano) fn index_score(query: &[f32], gate: &[f32], codes: &[u8]) -> f32 {
    let heads = query.chunks(INDEX).zip(gate);
    heads.fold(0., |score, (query, gate)| {
        let query = query.iter().map(|&value| in_half(value));
        let own = run_sum(&query.zip(codes).map(times).collect::<Vec<_>>());
        own.max(0.).mul_add(gate * 0.044_194_173, score)
    })
}

/// One head of a prompt row over the stored `rows`, 32 of them a turn, each sum the matrix unit's.
pub(in crate::nano) fn attended(query: &[f32], rows: &[&[u8]]) -> Vec<f32> {
    let (mut peak, mut mass) = (f32::NEG_INFINITY, 0f32);
    let mut sums = vec![0f32; SIDE_WIDTH];
    for turn in rows.chunks(32) {
        let score = |row: &&[u8]| {
            let products = query.iter().copied().zip(&row[..SIDE_WIDTH]).map(times);
            run_sum(&products.collect::<Vec<_>>()) * (1. / 16.)
        };
        let scores = turn.iter().map(score).collect::<Vec<_>>();
        let next = scores.iter().fold(peak, |most, &score| most.max(score));
        let shrink = share(peak - next);
        peak = next;
        let mut shares = [0f32; 32];
        for (own, score) in shares.iter_mut().zip(scores) {
            *own = in_half(share(score - next));
        }
        mass = mass * shrink + total(shares);
        for (at, sum) in sums.iter_mut().enumerate() {
            let mut products = [0f32; 32];
            for ((own, share), row) in products.iter_mut().zip(shares).zip(turn) {
                *own = times((share, &row[SIDE_WIDTH + at]));
            }
            *sum = sum.mul_add(shrink, run_sum(&products));
        }
    }
    sums.iter().map(|sum| sum / mass).collect()
}

/// The question's rows and the positions before them: past one tile of either, so a tile that is not full is asked too. A tile of
/// scores is wider than a turn of the attention, whose definition is the dear one for the host.
const ROWS: usize = 9;
const SCORED_BASE: usize = SCORED - 4;
const BASE: usize = 60;

impl NanoTurns {
    /// **The scores and the attention of a prompt row held to the definition.** Metal states neither the order a matrix
    /// operation adds in nor which thread holds which of its answers, and every bit of a prompt behind a sparse block rests
    /// on both. The values are of one size and round at nearly every step, so another order shows in nearly every answer.
    ///
    /// # Errors
    ///
    /// [`MetalError::KernelSelfTest`] on a device that answers anything else.
    pub(super) fn answers_the_definition(&self, device: &MetalDevice) -> Result<(), MetalError> {
        const BLOCK: usize = 0;
        let end = SCORED_BASE + ROWS;
        let mut draw = Draw::new();
        let mut code = || match draw.next() as u8 & 0xbf {
            none if none & 127 == 127 => none ^ 1,
            code => code,
        };
        let mut stored = vec![0u8; EXTENT_BYTES];
        for (at, bytes) in [(plane_at(BLOCK), 2 * SIDE_WIDTH), (index_at(BLOCK), INDEX)] {
            for own in &mut stored[at..at + end * bytes] {
                *own = code();
            }
        }
        let mut extent = held(device, &stored)?;
        let of = |at: usize, bytes: usize| stored[at..at + end * bytes].chunks(bytes);
        let rows = of(plane_at(BLOCK), 2 * SIDE_WIDTH).collect::<Vec<_>>();
        let keys = of(index_at(BLOCK), INDEX).collect::<Vec<_>>();

        // many positions weigh in every share
        let floats_of = |values: &[f32]| {
            let bytes = values.iter().flat_map(|value| value.to_le_bytes());
            held(device, &bytes.collect::<Vec<_>>())
        };
        // a tile reads its whole height
        let read = ROWS.next_multiple_of(ASKING[RowKind::Prompt as usize]);
        let asked = draw.halves(read * INDEX_SIDES * INDEX);
        let gate = draw.halves(ROWS * INDEX_SIDES);
        let query = draw.halves(ROWS * ROW).into_iter();
        let query = query.map(|value| value / 32.).collect::<Vec<_>>();
        // the positions a row attends to as a pick lists them, the last one first
        let picked = (0..ROWS).flat_map(|row| {
            let seen = BASE + row + 1;
            (0..LIMIT).map(move |at| (seen - 1).saturating_sub(at) as u32)
        });
        let span = |base| PassSpan {
            kind: RowKind::Prompt,
            first: 0,
            base,
            rows: ROWS,
        };

        let sides = [held(device, &half_bytes(&asked))?, floats_of(&gate)?];
        let mut scores = device.allocate(ROWS * SCORED_ROW)?;
        let from = (&extent, BLOCK);
        let job = self.score(
            span(SCORED_BASE),
            from,
            sides.each_ref(),
            &mut scores,
            0,
            LIMIT,
        )?;
        device.run(&[job])?;
        let scores = floats(scores.as_bytes());
        let wanted = (0..ROWS).flat_map(|row| {
            let query = &asked[row * INDEX_SIDES * INDEX..][..INDEX_SIDES * INDEX];
            let gate = &gate[row * INDEX_SIDES..][..INDEX_SIDES];
            keys.iter().enumerate().map(move |(at, codes)| {
                if at > SCORED_BASE + row {
                    f32::NEG_INFINITY
                } else {
                    index_score(query, gate, codes)
                }
            })
        });
        let own = scores.chunks(SCORED_ROW / 4);
        let own = own.flat_map(|row| row[LIMIT..][..end].iter().copied());
        same(device, "nano_score_tiles", own, wanted)?;

        let asking = held(device, &half_bytes(&query))?;
        let picked = held(device, &words(picked))?;
        for listed in [false, true] {
            let mut out: MetalBuffer = device.allocate(ROWS * ROW * 2)?;
            let mut status = held(device, &u32::MAX.to_le_bytes().repeat(ROWS))?;
            let places = (vec![&mut extent], BLOCK);
            let to = [&mut out, &mut status];
            let job = self.attend(span(BASE), [&asking, &picked], places, listed, to, 0)?;
            device.run(&[job])?;
            let wanted = (0..ROWS).flat_map(|row| {
                let mut rows = rows[..=BASE + row].to_vec();
                if listed {
                    rows.reverse();
                }
                let heads = query[row * ROW..][..SIDES * SIDE_WIDTH].chunks(SIDE_WIDTH);
                let heads = heads.flat_map(|head| attended(head, &rows));
                heads.map(in_half).collect::<Vec<_>>()
            });
            let own = out.as_bytes().as_chunks::<2>().0.iter();
            let own = own.map(|&bytes| tenta_quant::fp16_to_f32(u16::from_le_bytes(bytes)));
            same(device, "nano_attend_rows", own, wanted)?;
        }
        Ok(())
    }
}

/// Whether every answer of `own` is the definition's.
fn same(
    device: &MetalDevice,
    kernel: &'static str,
    own: impl Iterator<Item = f32>,
    wanted: impl Iterator<Item = f32>,
) -> Result<(), MetalError> {
    let pairs = own.zip(wanted).collect::<Vec<_>>();
    let mut apart = pairs
        .iter()
        .filter(|(own, wanted)| own.to_bits() != wanted.to_bits());
    let Some(first) = apart.next() else {
        return Ok(());
    };
    Err(MetalError::KernelSelfTest {
        device: device.identity().name.clone(),
        kernel,
        detail: format!(
            "{} of {} answers are not the definition's, the first {first:?}",
            1 + apart.count(),
            pairs.len()
        ),
    })
}
