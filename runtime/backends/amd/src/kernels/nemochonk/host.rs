// =============================================================================
// File: host.rs
// Description: The host's arithmetic between two launches of a NemoChonk prompt block, on the shared worker pool.
// Example: fold_row(&[Attended::of(marks, sums)?], &mut heads)?;
// =============================================================================

//! Every function works on rows that do not touch each other, so the split over threads changes no bits. The threads
//! are a lease of the process's pool ([`Team`]), taken once a prompt call: no launch waits for a thread to start.
//! `None` means a value that is no number, or a shape that is not the block's.

use super::plan::{DECAYS, Picks, TILE_TOKENS};
use super::sparse::HEADS;
use super::{GATES, LATENT_WORDS, QUERY_WORDS, STREAM_WORDS, other, refused};
use crate::kernels::gemm::half_value;
use std::cell::RefCell;
use std::f32::consts::LOG2_E;
use std::io;
use tenta_cpu_simd::{Lease, WorkerPool};
use tenta_execution_artifact::NEMOCHONK_EXPERTS;
use tenta_quant::{
    BlockDecodeBudget, BlockDecodeLimits, BlockInput, NumericRegistry, RegisteredSemanticRef,
    ScalarByteOrder, decode_block, standard_alias,
};
use tenta_schedule::nemochonk::{Crew, expert_route, hand_out, normalized_latent};
use tenta_schedule::routed::{RoutedOrder, routed_order};

/// Values of one attention head.
const HEAD_VALUES: usize = QUERY_WORDS / HEADS;
/// Host threads of one prompt call. Past eight the rows of a block are too few to share.
const MOST_THREADS: usize = 8;
/// Rows one thread takes at a time.
const SHARE: usize = 4;

/// The host threads of one prompt call. A thread of the pool that works for a lease stays awake for a while behind a
/// region, so the next one starts at once.
pub(super) struct Team(RefCell<Lease<'static>>);

impl Team {
    pub(super) fn lease() -> Self {
        Self(RefCell::new(WorkerPool::global().lease(MOST_THREADS)))
    }
}

impl Crew for Team {
    fn each(&self, tasks: usize, work: &(dyn Fn(usize) + Sync)) {
        // A team is not `Sync`, so no work holds one and no region starts inside another.
        self.0.borrow_mut().run(tasks, work);
    }
}

/// The bytes of the threads a team is leased from.
pub(super) fn pool_bytes() -> u64 {
    WorkerPool::global_reservation_bytes() as u64
}

/// `work` for every row, in row order.
pub(super) fn abreast<T: Send>(
    crew: &impl Crew,
    rows: usize,
    work: impl Fn(usize) -> T + Sync,
) -> Option<Vec<T>> {
    let mut answers = std::iter::repeat_with(|| None)
        .take(rows)
        .collect::<Vec<Option<T>>>();
    hand_out(crew, answers.chunks_mut(SHARE), |part, answers| {
        for (i, answer) in answers.iter_mut().enumerate() {
            *answer = Some(work(part * SHARE + i));
        }
        Some(())
    })?;
    answers.into_iter().collect()
}

/// `work` for every row of `out`, `width` words each. Every row is worked, also behind one that is refused.
pub(super) fn abreast_into(
    crew: &impl Crew,
    out: &mut [f32],
    width: usize,
    work: impl Fn(usize, &mut [f32]) -> Option<()> + Sync,
) -> Option<()> {
    if width == 0 || !out.len().is_multiple_of(width) {
        return None;
    }
    hand_out(crew, out.chunks_mut(SHARE * width), |part, rows| {
        rows.chunks_exact_mut(width)
            .enumerate()
            .try_for_each(|(i, row)| work(part * SHARE + i, row))
    })
}

/// Whether every word is a number. It never stops early, so the compiler can make the loop wide.
pub(super) fn finite(words: &[f32]) -> bool {
    words.iter().fold(true, |all, v| all & v.is_finite())
}

/// [`finite`] for the words of a whole block. It also brings them into the cache the team shares, where the rows are
/// read next.
pub(super) fn finite_block(crew: &impl Crew, words: &[f32]) -> bool {
    hand_out(crew, words.chunks(SHARE * STREAM_WORDS), |_, part| {
        finite(part).then_some(())
    })
    .is_some()
}

/// The decays of one recurrent layer, which the host computes in binary64: the card's binary32 softplus is
/// multiplied by a decay of up to 2,550.
#[derive(Debug)]
pub(super) struct Decays {
    pub(super) alpha: Vec<f32>,
    pub(super) bias: Vec<f32>,
    pub(super) decay: Vec<f32>,
}

impl Decays {
    /// `alpha` holds a row of 3,072 for each of the 24 heads.
    pub(super) fn checked(alpha: Vec<f32>, bias: Vec<f32>, decay: Vec<f32>) -> io::Result<Self> {
        let shapes = [alpha.len(), bias.len(), decay.len()];
        if shapes != [DECAYS * STREAM_WORDS, DECAYS, DECAYS]
            || ![&alpha, &bias, &decay].into_iter().all(|v| finite(v))
        {
            return Err(refused("the decays of a recurrent layer are malformed"));
        }
        Ok(Self { alpha, bias, decay })
    }
    /// `alpha . x` of each head.
    fn dots(&self, x: &[f32]) -> [f64; DECAYS] {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: the processor has the feature the function is compiled for.
                return unsafe { self.dots_wide(x) };
            }
        }
        self.dots_plain(x)
    }
    /// The same steps, compiled for registers of four. A product of two binary32 numbers is exact in binary64, and the
    /// lanes are the same ones.
    ///
    /// # Safety
    ///
    /// The processor has AVX2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn dots_wide(&self, x: &[f32]) -> [f64; DECAYS] {
        self.dots_plain(x)
    }
    #[inline(always)]
    fn dots_plain(&self, x: &[f32]) -> [f64; DECAYS] {
        let mut row = [0.; DECAYS];
        let heads = self.alpha.as_chunks::<STREAM_WORDS>().0.iter();
        for (out, head) in row.iter_mut().zip(heads) {
            let mut lanes = [0f64; 8];
            for (a, b) in head.as_chunks::<8>().0.iter().zip(x.as_chunks::<8>().0) {
                for ((sum, &a), &b) in lanes.iter_mut().zip(a).zip(b) {
                    *sum += f64::from(a) * f64::from(b);
                }
            }
            *out = lanes.iter().sum::<f64>();
        }
        row
    }
    /// `decay * softplus(dot + bias)` of each head: the exponents `NanoDelta` reads.
    pub(super) fn exponents_of(&self, dots: &[f64; DECAYS]) -> [f32; DECAYS] {
        let mut row = [0.; DECAYS];
        let scales = self.bias.iter().zip(&self.decay);
        for (out, (&dot, (&bias, &decay))) in row.iter_mut().zip(dots.iter().zip(scales)) {
            let z = tenta_numerics::tenta_softplus(dot + f64::from(bias));
            *out = (f64::from(decay) * z) as f32;
        }
        row
    }
    /// [`Self::exponents_of`] the row's own dots.
    pub(super) fn exponents(&self, x: &[f32]) -> [f32; DECAYS] {
        self.exponents_of(&self.dots(x))
    }
}

/// The norm of a sparse layer's index row.
#[derive(Debug)]
pub(super) struct IndexNorm {
    pub(super) gain: Vec<f32>,
    pub(super) bias: Vec<f32>,
}

impl IndexNorm {
    pub(super) fn checked(gain: Vec<f32>, bias: Vec<f32>) -> io::Result<Self> {
        if [gain.len(), bias.len()] != [128; 2] || !finite(&gain) || !finite(&bias) {
            return Err(refused("the index norm of a sparse layer is malformed"));
        }
        Ok(Self { gain, bias })
    }
    /// One position as the cache stores it: 256 key, 256 value and 128 index codes of E4M3. The index row is
    /// normalized in binary64 first.
    pub(super) fn stored_row(
        &self,
        key: &[f32],
        value: &[f32],
        index: &[f32],
    ) -> Option<[u8; 640]> {
        let count = index.len() as f64;
        let mean = index.iter().map(|&a| f64::from(a)).sum::<f64>() / count;
        let spread = index
            .iter()
            .map(|&a| (f64::from(a) - mean).powi(2))
            .sum::<f64>()
            / count;
        let mut row = [0.; 640];
        let (keys, rest) = row.split_at_mut(256);
        let (values, codes) = rest.split_at_mut(256);
        if [key.len(), value.len(), index.len()] != [256, 256, 128] {
            return None;
        }
        keys.copy_from_slice(key);
        values.copy_from_slice(value);
        let spread = (spread + 1e-6).sqrt();
        let sides = self.gain.iter().zip(&self.bias);
        for ((code, &a), (&g, &b)) in codes.iter_mut().zip(index).zip(sides) {
            let unit = (f64::from(a) - mean) / spread;
            *code = (unit * f64::from(g) + f64::from(b)) as f32;
        }
        tenta_numerics::nano_cache::target_row(&row)
    }
}

/// `sums += weight * values`, each step fused.
pub(super) fn blend(weight: f32, values: &[f32; HEAD_VALUES], sums: &mut [f32; HEAD_VALUES]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: the processor has both features the function is compiled for.
            return unsafe { blend_fused(weight, values, sums) };
        }
    }
    blend_plain(weight, values, sums);
}

/// The same steps, compiled for registers of eight. The crate's own target has no fused step, so there every
/// `mul_add` is a call. Both round once, so they give the same bits.
///
/// # Safety
///
/// The processor has AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn blend_fused(weight: f32, values: &[f32; HEAD_VALUES], sums: &mut [f32; HEAD_VALUES]) {
    blend_plain(weight, values, sums);
}

#[inline(always)]
pub(super) fn blend_plain(weight: f32, values: &[f32; HEAD_VALUES], sums: &mut [f32; HEAD_VALUES]) {
    for (sum, &value) in sums.iter_mut().zip(values) {
        *sum = weight.mul_add(value, *sum);
    }
}

/// What a card leaves of an attended row: each head's peak and mass, then its sums.
#[derive(Clone, Copy)]
pub(super) struct Attended<'a> {
    marks: &'a [f32; 2 * HEADS],
    sums: &'a [[f32; HEAD_VALUES]],
}

impl<'a> Attended<'a> {
    pub(super) fn of(marks: &'a [f32], sums: &'a [f32]) -> Option<Self> {
        let (sums, rest) = sums.as_chunks();
        let marks = marks.try_into().ok()?;
        (sums.len() == HEADS && rest.is_empty()).then_some(Self { marks, sums })
    }
}

/// The normalized heads of a row from what its cards left, in their order, as `NanoRowsFold` has them. A card without a
/// position of the row leaves an infinitely low peak and no mass.
pub(super) fn fold_row(cards: &[Attended<'_>], out: &mut [f32]) -> Option<()> {
    let (heads, rest) = out.as_chunks_mut::<HEAD_VALUES>();
    if cards.is_empty() || !rest.is_empty() || heads.len() != HEADS {
        return None;
    }
    for (head, row) in heads.iter_mut().enumerate() {
        let peaks = cards.iter().map(|card| card.marks[2 * head]);
        let largest = peaks.clone().fold(f32::NEG_INFINITY, f32::max);
        // The largest of two is the number where the other one is none.
        if !largest.is_finite() || peaks.clone().any(f32::is_nan) {
            return None;
        }
        let mut total = 0f32;
        row.fill(0.);
        for (card, peak) in cards.iter().zip(peaks) {
            let weight = ((peak - largest) * LOG2_E).exp2();
            total = weight.mul_add(card.marks[2 * head + 1], total);
            blend(weight, &card.sums[head], row);
        }
        let share = total.recip();
        for value in row.iter_mut() {
            *value *= share;
        }
    }
    finite(out).then_some(())
}

/// `[heads][columns]` as `[columns][heads]`, the order in which the attention's programs read a query.
pub(super) fn turned_row(row: &[f32], heads: usize, out: &mut [f32]) -> Option<()> {
    if heads == 0 || !row.len().is_multiple_of(heads) || out.len() != row.len() {
        return None;
    }
    let columns = row.len() / heads;
    for (column, lanes) in out.chunks_exact_mut(heads).enumerate() {
        for (value, head) in lanes.iter_mut().zip(row.chunks_exact(columns)) {
            *value = head[column];
        }
    }
    Some(())
}

/// The norm of the residual row a sparse layer's index is asked with.
#[derive(Debug)]
pub(super) struct QueryNorm {
    pub(super) gain: Vec<f32>,
    pub(super) bias: Vec<f32>,
}

/// Lanes of a sum over a row's columns.
const LANES: usize = 32;

/// Neighbours at falling distances, added until one sum is left.
#[inline(always)]
pub(super) fn joined<T: Copy + std::ops::Add<Output = T>>(mut lanes: [T; LANES]) -> T {
    for step in [16, 8, 4, 2, 1] {
        for lane in 0..step {
            lanes[lane] = lanes[lane] + lanes[lane + step];
        }
    }
    lanes[0]
}

impl QueryNorm {
    pub(super) fn checked(gain: Vec<f32>, bias: Vec<f32>) -> io::Result<Self> {
        if [gain.len(), bias.len()] != [STREAM_WORDS; 2] || !finite(&gain) || !finite(&bias) {
            return Err(refused("the query norm of a sparse layer is malformed"));
        }
        Ok(Self { gain, bias })
    }
    /// The normed row, as `NanoSparseNorm` has it: the mean and the spread in binary64, the rest in binary32.
    pub(super) fn normed(&self, x: &[f32], out: &mut [f32]) -> Option<()> {
        let x = x.first_chunk::<STREAM_WORDS>()?;
        let out = out.first_chunk_mut::<STREAM_WORDS>()?;
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: the processor has both features the function is compiled for.
                unsafe { self.normed_fused(x, out) };
                return finite(out).then_some(());
            }
        }
        self.normed_plain(x, out);
        finite(out).then_some(())
    }
    /// The same steps, compiled for registers of eight.
    ///
    /// # Safety
    ///
    /// The processor has AVX2 and FMA.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn normed_fused(&self, x: &[f32; STREAM_WORDS], out: &mut [f32; STREAM_WORDS]) {
        self.normed_plain(x, out);
    }
    #[inline(always)]
    fn normed_plain(&self, x: &[f32; STREAM_WORDS], out: &mut [f32; STREAM_WORDS]) {
        let share = 1. / STREAM_WORDS as f64;
        let turns = x.as_chunks::<LANES>().0;
        let mut lanes = [0f64; LANES];
        for turn in turns {
            for (sum, &x) in lanes.iter_mut().zip(turn) {
                *sum += f64::from(x);
            }
        }
        let mean = joined(lanes) * share;
        let mut lanes = [0f64; LANES];
        for turn in turns {
            for (sum, &x) in lanes.iter_mut().zip(turn) {
                let far = f64::from(x) - mean;
                *sum = far.mul_add(far, *sum);
            }
        }
        let scale = 1. / ((joined(lanes) * share + 1e-6) as f32).sqrt();
        let sides = self.gain.iter().zip(&self.bias);
        for ((out, &x), (&gain, &bias)) in out.iter_mut().zip(x).zip(sides) {
            *out = (((f64::from(x) - mean) as f32) * scale).mul_add(gain, bias);
        }
    }
}

/// `tenta_schedule::nemochonk::route_rows` with the experts of the rows chosen on several threads. The order is
/// built the same way.
pub(super) fn route_block(
    crew: &impl Crew,
    scores: &[f32],
    bias: &[f32],
    rows: usize,
) -> Option<(Vec<[f32; GATES]>, RoutedOrder)> {
    if rows == 0 || scores.len() != rows * NEMOCHONK_EXPERTS {
        return None;
    }
    let scores = scores.as_chunks::<NEMOCHONK_EXPERTS>().0;
    let mut weights = Vec::with_capacity(rows);
    let mut ids = Vec::with_capacity(rows * GATES);
    let mut gates = Vec::with_capacity(rows * GATES);
    for route in abreast(crew, rows, |row| expert_route(&scores[row], bias))? {
        let (experts, weight) = route?;
        weights.push(weight);
        // The shared order takes a row's experts ascending. The sum needs the gate each one came from.
        let first = gates.len();
        let mut ranked = experts.iter().zip(first..).collect::<Vec<_>>();
        ranked.sort_unstable();
        for (&expert, gate) in ranked {
            ids.push(u32::try_from(expert).ok()?);
            gates.push(u32::try_from(gate).ok()?);
        }
    }
    let mut order = routed_order(&ids, GATES, NEMOCHONK_EXPERTS, TILE_TOKENS).ok()?;
    for (position, slot) in order.order.iter_mut().enumerate() {
        *slot = *gates.get(*slot as usize)?;
        *order.slot_of.get_mut(*slot as usize)? = u32::try_from(position).ok()?;
    }
    Some((weights, order))
}

/// Where the rows of a routed launch lie in the words its cards left.
pub(super) struct Landed<'a> {
    /// The shared row of each row of the block.
    pub(super) shared: Vec<&'a [f32; STREAM_WORDS]>,
    /// The expert row of each pick by its slot, `row * 10 + gate`.
    pub(super) picks: Vec<&'a [f32; LATENT_WORDS]>,
}

impl<'a> Landed<'a> {
    /// Finds every row of the block once. `raw` holds the words each card used.
    pub(super) fn find(
        cards: &[Picks],
        raw: &[&'a [f32]],
        rows: usize,
        order: &RoutedOrder,
    ) -> Option<Self> {
        let slots = rows * GATES;
        if cards.len() != raw.len()
            || order.order.len() != slots
            || order.slot_of.len() != slots
            || cards.iter().map(|card| card.shared.len()).sum::<usize>() != rows
            || cards.iter().map(|card| card.placed.len()).sum::<usize>() != slots
        {
            return None;
        }
        let mut shared = vec![None; rows];
        let mut picks = vec![None; slots];
        for (card, &raw) in cards.iter().zip(raw) {
            let first = card.shared.len() * STREAM_WORDS;
            if raw.len() != first + card.placed.len() * LATENT_WORDS {
                return None;
            }
            let (own, experts) = raw.split_at(first);
            for (row, words) in card.shared.clone().zip(own.as_chunks::<STREAM_WORDS>().0) {
                *shared.get_mut(row)? = Some(words);
            }
            let experts = experts.as_chunks::<LATENT_WORDS>().0;
            for (words, &position) in experts.iter().zip(&card.placed) {
                let slot = *order.order.get(position)? as usize;
                if *order.slot_of.get(slot)? as usize != position {
                    return None;
                }
                *picks.get_mut(slot)? = Some(words);
            }
        }
        // The counts are exact, so two rows for one place leave another place without one.
        Some(Self {
            shared: shared.into_iter().collect::<Option<_>>()?,
            picks: picks.into_iter().collect::<Option<_>>()?,
        })
    }

    /// Keeps the shared rows, which the next launch writes over, and reduces each row's picks in gate order to its
    /// normalized latent row, as `tenta_schedule::nemochonk::routed_rows` does. The picks are read where they landed.
    pub(super) fn reduce(
        &self,
        crew: &impl Crew,
        weights: &[[f32; GATES]],
        gain: &[f32],
        shared: &mut [f32],
        latents: &mut [f32],
    ) -> Option<()> {
        let rows = self.shared.len();
        if weights.len() != rows
            || shared.len() != rows * STREAM_WORDS
            || latents.len() != rows * LATENT_WORDS
        {
            return None;
        }
        let parts = shared
            .chunks_mut(SHARE * STREAM_WORDS)
            .zip(latents.chunks_mut(SHARE * LATENT_WORDS));
        hand_out(crew, parts, |part, (shared, latents)| {
            let shared = shared.as_chunks_mut::<STREAM_WORDS>().0;
            let latents = latents.as_chunks_mut::<LATENT_WORDS>().0;
            for (i, (shared, latent)) in shared.iter_mut().zip(latents).enumerate() {
                let row = part * SHARE + i;
                shared.copy_from_slice(self.shared[row]);
                let picks = &self.picks[row * GATES..][..GATES];
                let ordered: [&[f32]; GATES] = std::array::from_fn(|gate| picks[gate].as_slice());
                if !finite(shared) || !ordered.iter().all(|pick| finite(pick)) {
                    return None;
                }
                *latent = normalized_latent(&weights[row], &ordered, gain)?;
            }
            Some(())
        })
    }
}

/// Adds the expanded expert rows to the shared ones.
pub(super) fn add_rows(crew: &impl Crew, shared: &mut [f32], expanded: &[f32]) -> Option<()> {
    if shared.len() != expanded.len() {
        return None;
    }
    let width = SHARE * STREAM_WORDS;
    let parts = shared.chunks_mut(width).zip(expanded.chunks(width));
    hand_out(crew, parts, |_, (shared, expanded)| {
        for (sum, y) in shared.iter_mut().zip(expanded) {
            *sum += y;
        }
        finite(shared).then_some(())
    })
}

/// Reads the stored rows of a matrix the host needs in binary32: the token embeddings, the decays and the
/// residual vectors.
pub(super) enum StoredRowDecoder {
    Single,
    Bfloat,
    Eights,
    Sixes,
    Blocks(Box<Blocks>),
}

/// One registered block format.
pub(super) struct Blocks {
    registry: NumericRegistry,
    storage: RegisteredSemanticRef,
    elements: usize,
    bytes: usize,
}

impl StoredRowDecoder {
    /// The decoder of a GGUF type, or `None` for a type no host row of this model has.
    pub(super) fn of(code: u32) -> io::Result<Option<Self>> {
        let (name, elements, bytes) = match code {
            0 => return Ok(Some(Self::Single)),
            30 => return Ok(Some(Self::Bfloat)),
            8 => return Ok(Some(Self::Eights)),
            14 => return Ok(Some(Self::Sixes)),
            12 => ("gguf-q4-k", 256, 144),
            13 => ("gguf-q5-k", 256, 176),
            23 => ("gguf-iq4-xs", 256, 136),
            _ => return Ok(None),
        };
        let blocks = Blocks::of(name, elements, bytes)?;
        Ok(Some(Self::Blocks(Box::new(blocks))))
    }
    /// Decodes whole stored rows into `out`, which has their exact length.
    pub(super) fn decode(&self, stored: &[u8], out: &mut [f32]) -> Option<()> {
        match self {
            Self::Single => {
                let words = stored.as_chunks::<4>().0;
                if stored.len() != out.len() * 4 {
                    return None;
                }
                for (value, &word) in out.iter_mut().zip(words) {
                    *value = f32::from_le_bytes(word);
                }
            }
            Self::Bfloat => {
                let words = stored.as_chunks::<2>().0;
                if stored.len() != out.len() * 2 {
                    return None;
                }
                for (value, &word) in out.iter_mut().zip(words) {
                    *value = f32::from_bits(u32::from(u16::from_le_bytes(word)) << 16);
                }
            }
            Self::Eights => decode_eights(stored, out)?,
            Self::Sixes => decode_sixes(stored, out)?,
            Self::Blocks(form) => form.decode(stored, out)?,
        }
        finite(out).then_some(())
    }
}

/// Whole `Q8_0` blocks: one FP16 step and 32 signed codes. As with `Q6_K`, the registry takes far longer for the same
/// bits.
fn decode_eights(stored: &[u8], out: &mut [f32]) -> Option<()> {
    let (blocks, bytes) = stored.as_chunks::<34>();
    let (rows, values) = out.as_chunks_mut::<32>();
    if blocks.len() != rows.len() || !bytes.is_empty() || !values.is_empty() {
        return None;
    }
    for ([low, high, codes @ ..], row) in blocks.iter().zip(rows) {
        let step = half_value(u16::from_le_bytes([*low, *high]));
        for (value, &code) in row.iter_mut().zip(codes) {
            *value = step * f32::from(code as i8);
        }
    }
    Some(())
}

/// Whole `Q6_K` blocks: in each 256 low halves, 256 high pairs, 16 signed scales and one FP16 step. The registry walks
/// the same block bit by bit, which for one embedding row takes longer than a small layer. Every product is exact, so
/// the order of the factors changes nothing.
fn decode_sixes(stored: &[u8], out: &mut [f32]) -> Option<()> {
    let (blocks, bytes) = stored.as_chunks::<210>();
    let (rows, values) = out.as_chunks_mut::<256>();
    if blocks.len() != rows.len() || !bytes.is_empty() || !values.is_empty() {
        return None;
    }
    for (block, row) in blocks.iter().zip(rows) {
        let step = half_value(u16::from_le_bytes([block[208], block[209]]));
        for (i, value) in row.iter_mut().enumerate() {
            let (half, column, lane) = (i / 128, i % 32, i / 32 % 4);
            let low = (block[half * 64 + lane % 2 * 32 + column] >> (lane / 2 * 4)) & 15;
            let high = (block[128 + half * 32 + column] >> (lane * 2)) & 3;
            let scale = step * f32::from(block[192 + i / 16] as i8);
            *value = scale * f32::from((low | (high << 4)) as i8 - 32);
        }
    }
    Some(())
}

impl Blocks {
    /// The registered format `name`, of `elements` values in `bytes` bytes a block.
    pub(super) fn of(name: &str, elements: usize, bytes: usize) -> io::Result<Self> {
        let registry = NumericRegistry::with_standard_formats().map_err(other)?;
        let id = standard_alias(&registry, name).map_err(other)?;
        let storage =
            RegisteredSemanticRef::of(registry.resolve(&id).map_err(other)?).map_err(other)?;
        Ok(Self {
            registry,
            storage,
            elements,
            bytes,
        })
    }
    pub(super) fn decode(&self, stored: &[u8], out: &mut [f32]) -> Option<()> {
        let blocks = out.len() / self.elements;
        if !out.len().is_multiple_of(self.elements) || stored.len() != blocks * self.bytes {
            return None;
        }
        let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks: blocks as u64,
            input_bytes: stored.len() as u64,
            output_elements: out.len() as u64,
        });
        let mut bits = vec![0; self.elements];
        for (block, row) in out.chunks_exact_mut(self.elements).enumerate() {
            let input = BlockInput {
                bytes: stored,
                offset: (block * self.bytes) as u64,
                order: ScalarByteOrder::Little,
            };
            let block =
                decode_block(&self.registry, &self.storage, input, &mut bits, &mut budget).ok()?;
            for (value, &word) in row.iter_mut().zip(block.bits()) {
                *value = f32::from_bits(word);
            }
        }
        Some(())
    }
}
