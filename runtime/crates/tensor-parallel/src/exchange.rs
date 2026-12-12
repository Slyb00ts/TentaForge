// =============================================================================
// File: exchange.rs
// Description: Which algorithm a tensor group's all-reduce runs for a pass (ADR-0049 decision 5,
//              slice S24-9): the two-shot slices every backend cuts, the classes of pass width a
//              startup measurement times, the choice between one-shot and two-shot made from those
//              measured times, and the link figures a measured pair of devices gives the planner.
// Example: let choice = ExchangeChoice::measured(4, &timings)?; choice.algorithm(rows)
// =============================================================================

//! **One rule for every side.** A backend cuts its two-shot slices with [`two_shot_slices`] (the
//! group runtime's CPU exchange does too), times both algorithms at each [`PassClass`] at startup,
//! and hands the times to [`ExchangeChoice::measured`]; every card of a group then runs the same
//! algorithm for a pass of the same width, because they all hold the one choice the host made from
//! the slowest card's times. The planner reads a measured pair through [`link_figures`] and the
//! description's own `link` grammar ([`link_line`]).
//!
//! **The choice never changes a bit.** One-shot and two-shot both end with every card's partials
//! summed by the rank tree (`partition::rank_tree_adds`) element by element; two-shot only moves
//! which card forms the sum of which slice. So a choice made from noisy times costs at most speed.
//!
//! **A pair runs one-shot unless forced.** A group of two is not measured: it exchanges by the
//! one-shot whose product writes its rows into the other card as it writes its own; an instrument may
//! force two-shot on it (TF-P02-104: the one road for every group size), which answers one-shot's bits.
//!
//! **No guessing.** The choice is the measured times' or, with no measurement, one-shot — the
//! exchange every group ran before this slice — labelled `unmeasured`. The `LinkModel` formula of
//! `partition` is a prediction and chooses nothing here. Every figure measured for a group of more
//! than two devices on one card's emulated ranks is emulation (ADR-0049 decision 1): it exercises
//! this rule and says nothing about any machine's speed.

use crate::error::{TensorParallelError, TensorParallelResult};
use crate::partition::{E4M3_BLOCK, ExchangeAlgorithm, exchange_slices};
use crate::planner::LinkFigures;
use std::ops::Range;

/// **Where a split product's partial goes and where its sum is formed** (the pair scaling series of 2026-12-12), one
/// rule for every road that ends a layer's split on a group (the mixed engine's tensor step, Gemma 4's group frame):
/// on a pair exchanging one-shot, a product whose program mirrors ([`SplitEnd::mirrored`]) stores its rows into the
/// peer's slot as it stores its own, and no copy or pack runs; wherever the next dispatch is a norm that reads the
/// exchange's sum as its input, the norm adds the two operands itself ([`SplitEnd::summed_in_norm`]) and no add runs.
/// Neither changes a bit: the mirror stores the bytes the copy or pack stores, and the norm adds the operands the
/// all-reduce's add reads in their forms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitEnd {
    /// The product writes the peer's copy of its partial.
    pub mirrored: bool,
    /// The next norm forms the sum.
    pub summed_in_norm: bool,
}

/// [`SplitEnd`] of a split on a pair exchanging one-shot or not (`one_shot_pair`), whose last product's program
/// mirrors or not, and whose sum the next dispatch reads as a norm's input or not.
pub const fn split_end(
    one_shot_pair: bool,
    product_mirrors: bool,
    norm_reads_the_sum: bool,
) -> SplitEnd {
    SplitEnd {
        mirrored: one_shot_pair && product_mirrors,
        summed_in_norm: norm_reads_the_sum,
    }
}

/// Elements a two-shot slice is whole multiples of: one block of the compressed exchange's codes,
/// so a slice carries its own blocks' scales, and sixteen-byte quads of `f32` for a device's copy.
pub const SLICE_BLOCK: usize = E4M3_BLOCK;

/// **The slices of an exchange of `elements` values that two-shot cuts, one a rank** (rank `s`
/// reduces slice `s` of every rank's partial and gathers its sum to every peer): the floor rule
/// over whole [`SLICE_BLOCK`]s, the last slice ending at `elements`. A slice may be empty (an
/// exchange of fewer blocks than ranks); an empty slice is sent nothing and gathers nothing.
///
/// # Errors
///
/// Refused for a group outside `1..=MAX_TENSOR_RANKS`.
pub fn two_shot_slices(elements: usize, ranks: usize) -> TensorParallelResult<Vec<Range<usize>>> {
    Ok(exchange_slices(elements.div_ceil(SLICE_BLOCK), ranks)?
        .into_iter()
        .map(|blocks| {
            (blocks.start * SLICE_BLOCK).min(elements)..(blocks.end * SLICE_BLOCK).min(elements)
        })
        .collect())
}

/// **The widths of pass an exchange's algorithm is chosen for**: a decode step, a verify pass and a
/// prompt chunk move partials of very different sizes, so a group may run one algorithm for one and
/// the other for another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PassClass {
    /// One row: a decode step.
    Step,
    /// Two to [`VERIFY_ROWS`] rows: a verify pass, a batched step.
    Verify,
    /// Wider: a prompt chunk.
    Chunk,
}

/// The widest pass of the [`PassClass::Verify`] class: an eight-seat verify of eight rows each.
pub const VERIFY_ROWS: usize = 64;

/// **The widest pass whose exchange the lossy decode mode compresses** (TF-P02-095 S19/S20,
/// `--decode-precision fp8-exchange`): two token tiles of the sixteen-token MXFP4 product, which
/// writes the E4M3 codes and scales; a pass of one row or wider than this keeps the `f32` exchange.
/// The one figure the backend compresses by and the host shapes by: a server whose model
/// compresses its exchange shapes no verify pass wider and seats no more requests than this, so a
/// request's rows are compressed in every pass, whoever else is in it
/// (`evidence/TF-P02-026/batch-invariance-20261023`).
pub const COMPRESSED_EXCHANGE_ROWS: usize = 32;

impl PassClass {
    /// Every class, in order.
    pub const ALL: [Self; 3] = [Self::Step, Self::Verify, Self::Chunk];

    /// The class of a pass of `rows` rows.
    #[must_use]
    pub const fn of(rows: usize) -> Self {
        if rows <= 1 {
            Self::Step
        } else if rows <= VERIFY_ROWS {
            Self::Verify
        } else {
            Self::Chunk
        }
    }

    /// **The rows a startup measurement times this class at**: one, thirty-two (a verify pass of
    /// four seats of eight), and the widest chunk the engine runs tensor-parallel, `chunk`.
    #[must_use]
    pub const fn probe_rows(self, chunk: usize) -> usize {
        match self {
            Self::Step => 1,
            Self::Verify => 32,
            Self::Chunk => chunk,
        }
    }

    /// The class's name on the startup line.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Step => "step",
            Self::Verify => "verify",
            Self::Chunk => "chunk",
        }
    }
}

/// **One class's measured all-reduce time by each algorithm**: microseconds an exchange, the
/// slowest card's, the median over the measurement's repeats.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExchangeTiming {
    pub class: PassClass,
    /// The rows the class was timed at.
    pub rows: usize,
    pub one_shot_us: f64,
    pub two_shot_us: f64,
}

/// **The bytes one member states of its startup measurement** (ADR-0049 slice S24-13b): every class
/// of [`PassClass::ALL`] in order, its rows and both algorithms' times as little-endian words — what
/// a member of a group composed across plugin instances sends the others before the group chooses.
pub const MEMBER_TIMINGS_BYTES: usize = PassClass::ALL.len() * 24;

/// **One member's timings as they cross** ([`MEMBER_TIMINGS_BYTES`]).
///
/// # Errors
///
/// Refused, by name, unless `timings` is every class once, in [`PassClass::ALL`]'s order.
pub fn encode_member_timings(timings: &[ExchangeTiming]) -> TensorParallelResult<Vec<u8>> {
    if timings.len() != PassClass::ALL.len()
        || timings
            .iter()
            .zip(PassClass::ALL)
            .any(|(timing, class)| timing.class != class)
    {
        return Err(refused(
            "a member states every class's timings once, in order".to_owned(),
        ));
    }
    let mut bytes = Vec::with_capacity(MEMBER_TIMINGS_BYTES);
    for timing in timings {
        bytes.extend_from_slice(&(timing.rows as u64).to_le_bytes());
        bytes.extend_from_slice(&timing.one_shot_us.to_bits().to_le_bytes());
        bytes.extend_from_slice(&timing.two_shot_us.to_bits().to_le_bytes());
    }
    Ok(bytes)
}

/// **Another member's timings, read back** ([`encode_member_timings`]).
///
/// # Errors
///
/// Refused, by name, for a statement of another length.
pub fn decode_member_timings(bytes: &[u8]) -> TensorParallelResult<Vec<ExchangeTiming>> {
    if bytes.len() != MEMBER_TIMINGS_BYTES {
        return Err(refused(format!(
            "a member's timings are {MEMBER_TIMINGS_BYTES} bytes, and {} came",
            bytes.len()
        )));
    }
    let word = |at: usize| -> u64 {
        bytes
            .get(at..at + 8)
            .and_then(|word| <[u8; 8]>::try_from(word).ok())
            .map_or(0, u64::from_le_bytes)
    };
    Ok(PassClass::ALL
        .iter()
        .enumerate()
        .map(|(index, class)| ExchangeTiming {
            class: *class,
            rows: usize::try_from(word(index * 24)).unwrap_or(usize::MAX),
            one_shot_us: f64::from_bits(word(index * 24 + 8)),
            two_shot_us: f64::from_bits(word(index * 24 + 16)),
        })
        .collect())
}

/// **The timings every member of a group across plugin instances chooses by** (ADR-0049 slice
/// S24-13b): for each class, the slowest member's time by each algorithm — a pass ends when its
/// slowest rank does, as one process's measurement takes its slowest card — folded the same way
/// on every member from the same statements, so every member makes the one choice
/// ([`ExchangeChoice::measured`]) whatever its own clocks said. A time that is no number on one
/// member is none on the group.
///
/// # Errors
///
/// Refused, by name, when the members timed different classes or at different rows: they are not
/// running one model's group.
pub fn slowest_member(
    own: &[ExchangeTiming],
    others: &[Vec<ExchangeTiming>],
) -> TensorParallelResult<Vec<ExchangeTiming>> {
    let mut folded = own.to_vec();
    for theirs in others {
        if theirs.len() != folded.len() {
            return Err(refused(format!(
                "a member timed {} classes and this one {}",
                theirs.len(),
                folded.len()
            )));
        }
        for (mine, timing) in folded.iter_mut().zip(theirs) {
            if mine.class != timing.class || mine.rows != timing.rows {
                return Err(refused(format!(
                    "a member timed the {} class at {} rows and this one the {} class at {}",
                    timing.class.name(),
                    timing.rows,
                    mine.class.name(),
                    mine.rows
                )));
            }
            let slowest = |a: f64, b: f64| {
                if a.is_finite() && b.is_finite() {
                    a.max(b)
                } else {
                    f64::NAN
                }
            };
            mine.one_shot_us = slowest(mine.one_shot_us, timing.one_shot_us);
            mine.two_shot_us = slowest(mine.two_shot_us, timing.two_shot_us);
        }
    }
    Ok(folded)
}

/// **What a choice rests on.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChoiceBasis {
    /// A group of two: its mirrored one-shot road, by rule.
    Pair,
    /// The startup measurement's times.
    Measured,
    /// Forced by an instrument.
    Forced,
    /// No measurement ran: one-shot, the exchange every group ran before slice S24-9.
    Unmeasured,
}

impl ChoiceBasis {
    /// The basis's word on the startup line.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Pair => "pair",
            Self::Measured => "measured",
            Self::Forced => "forced",
            Self::Unmeasured => "unmeasured",
        }
    }
}

/// **The algorithm every card of a group runs for each class of pass**, the same on every card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExchangeChoice {
    ranks: usize,
    step: ExchangeAlgorithm,
    verify: ExchangeAlgorithm,
    chunk: ExchangeAlgorithm,
    basis: ChoiceBasis,
}

fn refused(reason: String) -> TensorParallelError {
    TensorParallelError::Exchange { reason }
}

impl ExchangeChoice {
    /// **Before any measurement**: one-shot for every class — a pair's road, and for a larger group
    /// the exchange it ran before slice S24-9 (`unmeasured`).
    #[must_use]
    pub const fn unmeasured(ranks: usize) -> Self {
        Self {
            ranks,
            step: ExchangeAlgorithm::OneShot,
            verify: ExchangeAlgorithm::OneShot,
            chunk: ExchangeAlgorithm::OneShot,
            basis: if ranks <= 2 {
                ChoiceBasis::Pair
            } else {
                ChoiceBasis::Unmeasured
            },
        }
    }

    /// **The choice the measured `timings` make for a group of `ranks`**: for each class, two-shot
    /// when its measured time is strictly the lower, one-shot otherwise (a tie keeps the exchange
    /// the group ran before). A pair keeps its one-shot road whatever was measured.
    ///
    /// # Errors
    ///
    /// Refused, by name, for a group of fewer than two, a class measured twice or not at all (a
    /// group of three or more), or a time that is not a finite positive number.
    pub fn measured(ranks: usize, timings: &[ExchangeTiming]) -> TensorParallelResult<Self> {
        if ranks < 2 {
            return Err(refused(format!(
                "a group of {ranks} exchanges nothing to choose an algorithm for"
            )));
        }
        let positive = |value: f64| value.is_finite() && value > 0.0;
        let mut seen: Vec<ExchangeTiming> = Vec::with_capacity(PassClass::ALL.len());
        for timing in timings {
            if !positive(timing.one_shot_us) || !positive(timing.two_shot_us) {
                return Err(refused(format!(
                    "the {} class's times {} and {} µs are not both finite and positive",
                    timing.class.name(),
                    timing.one_shot_us,
                    timing.two_shot_us
                )));
            }
            if seen.iter().any(|known| known.class == timing.class) {
                return Err(refused(format!(
                    "the {} class is measured twice",
                    timing.class.name()
                )));
            }
            seen.push(*timing);
        }
        if ranks == 2 {
            return Ok(Self::unmeasured(2));
        }
        let choose = |class: PassClass| -> TensorParallelResult<ExchangeAlgorithm> {
            let timing = seen
                .iter()
                .find(|timing| timing.class == class)
                .ok_or_else(|| {
                    refused(format!(
                        "the {} class is not measured: every class is timed before a group of \
                         {ranks} chooses",
                        class.name()
                    ))
                })?;
            Ok(if timing.two_shot_us < timing.one_shot_us {
                ExchangeAlgorithm::TwoShot
            } else {
                ExchangeAlgorithm::OneShot
            })
        };
        Ok(Self {
            ranks,
            step: choose(PassClass::Step)?,
            verify: choose(PassClass::Verify)?,
            chunk: choose(PassClass::Chunk)?,
            basis: ChoiceBasis::Measured,
        })
    }

    /// **A forced choice** (an instrument's): `algorithm` for every class.
    ///
    /// # Errors
    ///
    /// Refused, by name, for a group of fewer than two.
    pub fn forced(ranks: usize, algorithm: ExchangeAlgorithm) -> TensorParallelResult<Self> {
        if ranks < 2 {
            return Err(refused(format!("a group of {ranks} has no exchange")));
        }
        Ok(Self {
            ranks,
            step: algorithm,
            verify: algorithm,
            chunk: algorithm,
            basis: ChoiceBasis::Forced,
        })
    }

    /// **The choice with one-shot for every class two-shot `cannot` cut** (S24-9 review L5): a pass
    /// of such a width runs one-shot whatever was chosen, so the choice and its startup line say
    /// what runs. The basis is kept.
    #[must_use]
    pub fn one_shot_where(self, cannot: impl Fn(PassClass) -> bool) -> Self {
        let keep = |class: PassClass, algorithm: ExchangeAlgorithm| {
            if cannot(class) {
                ExchangeAlgorithm::OneShot
            } else {
                algorithm
            }
        };
        Self {
            step: keep(PassClass::Step, self.step),
            verify: keep(PassClass::Verify, self.verify),
            chunk: keep(PassClass::Chunk, self.chunk),
            ..self
        }
    }

    /// The algorithm a pass of `rows` rows runs.
    #[must_use]
    pub const fn algorithm(&self, rows: usize) -> ExchangeAlgorithm {
        self.of_class(PassClass::of(rows))
    }

    /// The algorithm a pass of `class` runs.
    #[must_use]
    pub const fn of_class(&self, class: PassClass) -> ExchangeAlgorithm {
        match class {
            PassClass::Step => self.step,
            PassClass::Verify => self.verify,
            PassClass::Chunk => self.chunk,
        }
    }

    /// Whether any class runs two-shot: what a backend's bank of gather signals is armed for.
    #[must_use]
    pub const fn any_two_shot(&self) -> bool {
        matches!(self.step, ExchangeAlgorithm::TwoShot)
            || matches!(self.verify, ExchangeAlgorithm::TwoShot)
            || matches!(self.chunk, ExchangeAlgorithm::TwoShot)
    }

    #[must_use]
    pub const fn ranks(&self) -> usize {
        self.ranks
    }

    #[must_use]
    pub const fn basis(&self) -> ChoiceBasis {
        self.basis
    }

    /// **The choice on the startup line**: `step:one-shot,verify:two-shot,chunk:two-shot/measured`.
    #[must_use]
    pub fn label(&self) -> String {
        let classes: Vec<String> = PassClass::ALL
            .iter()
            .map(|class| format!("{}:{}", class.name(), self.of_class(*class).name()))
            .collect();
        format!("{}/{}", classes.join(","), self.basis.name())
    }
}

/// **What a written exchange name asks** (an instrument's): `one-shot` or `two-shot` for every
/// class, or (none, or `measured`) the startup measurement's choice.
///
/// # Errors
///
/// Refused for any other value, by name.
pub fn forced_algorithm(value: Option<&str>) -> TensorParallelResult<Option<ExchangeAlgorithm>> {
    match value.map(str::trim) {
        None | Some("" | "measured") => Ok(None),
        Some("one-shot") => Ok(Some(ExchangeAlgorithm::OneShot)),
        Some("two-shot") => Ok(Some(ExchangeAlgorithm::TwoShot)),
        Some(other) => Err(refused(format!(
            "exchange {other}: one-shot, two-shot or measured"
        ))),
    }
}

/// **The median of a measurement's repeats**, the lower middle of an even count, `None` for none or
/// for a time that is not finite.
#[must_use]
pub fn median_us(times: &[f64]) -> Option<f64> {
    if times.is_empty() || times.iter().any(|time| !time.is_finite()) {
        return None;
    }
    let mut sorted = times.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.get((sorted.len() - 1) / 2).copied()
}

/// **One timed ping-pong between two devices**: `trips` round trips, each carrying `bytes` one way
/// and then `bytes` back behind a signal, in `micros` microseconds from the first send to the last
/// arrival.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoundTrips {
    pub bytes: usize,
    pub trips: usize,
    pub micros: f64,
}

impl RoundTrips {
    /// Microseconds one hop takes: half a round trip.
    #[must_use]
    pub fn one_way_us(&self) -> f64 {
        self.micros / (2.0 * self.trips as f64)
    }
}

/// **A pair's link figures from two ping-pongs** (the startup link measurement, ADR-0049 decision
/// 9): a small one (the decode width) and a large one (a prompt chunk's). The rate is the extra
/// bytes over the extra time a hop takes; the latency is the small hop less its bytes at that
/// rate — the signalled hop of no bytes, which a description's `latency_us` is.
///
/// # Errors
///
/// Refused, by name, for no trips, a large ping-pong no larger than the small one, a time that is
/// not finite and positive, or a large hop that is not slower than the small one (no rate is
/// measurable from them).
pub fn link_figures(small: RoundTrips, large: RoundTrips) -> TensorParallelResult<LinkFigures> {
    let positive = |value: f64| value.is_finite() && value > 0.0;
    if small.trips == 0 || large.trips == 0 {
        return Err(refused("a ping-pong of no round trips".to_owned()));
    }
    if large.bytes <= small.bytes {
        return Err(refused(format!(
            "a large ping-pong of {} bytes is no larger than the small one of {}",
            large.bytes, small.bytes
        )));
    }
    if !positive(small.micros) || !positive(large.micros) {
        return Err(refused(format!(
            "ping-pong times {} and {} µs are not both finite and positive",
            small.micros, large.micros
        )));
    }
    let (near, far) = (small.one_way_us(), large.one_way_us());
    if far <= near {
        return Err(refused(format!(
            "a hop of {} bytes ({far:.3} µs) is not slower than one of {} ({near:.3} µs): no rate \
             is measurable",
            large.bytes, small.bytes
        )));
    }
    let bytes_per_us = (large.bytes - small.bytes) as f64 / (far - near);
    let latency_us = near - small.bytes as f64 / bytes_per_us;
    if !positive(latency_us) || !positive(bytes_per_us) {
        return Err(refused(format!(
            "the measured hop has latency {latency_us} µs and rate {bytes_per_us} bytes/µs"
        )));
    }
    Ok(LinkFigures {
        latency_us,
        bytes_per_us,
    })
}

/// **A measured pair as a topology description's `link` statement**
/// (`link 0-1 kind=peer latency_us=13.9 bytes_per_us=26431.5`), the planner's own grammar, so an
/// operator can hand a machine's measured links to `--topology`. Figures are printed with one
/// decimal, at least `0.1`, as the grammar's finite positive decimals.
#[must_use]
pub fn link_line(a: usize, b: usize, kind: &str, figures: &LinkFigures) -> String {
    let decimal = |value: f64| format!("{:.1}", value.max(0.1));
    format!(
        "link {a}-{b} kind={kind} latency_us={} bytes_per_us={}",
        decimal(figures.latency_us),
        decimal(figures.bytes_per_us)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Members fold their timings into one choice** (ADR-0049 slice S24-13b): each states its
    /// own, the codec carries them whole, and every member folding the same statements — in any
    /// order — takes the slowest member's time a class and so makes the same choice, though its own
    /// timings alone would have chosen otherwise.
    #[test]
    fn members_fold_their_timings_into_one_choice() {
        let timing = |class, one, two| ExchangeTiming {
            class,
            rows: class.probe_rows(256),
            one_shot_us: one,
            two_shot_us: two,
        };
        let first = vec![
            timing(PassClass::Step, 10.0, 12.0),
            timing(PassClass::Verify, 30.0, 20.0),
            timing(PassClass::Chunk, 900.0, 600.0),
        ];
        // the second member's clocks: two-shot faster on the step, one-shot on the chunk
        let second = vec![
            timing(PassClass::Step, 11.0, 9.0),
            timing(PassClass::Verify, 31.0, 25.0),
            timing(PassClass::Chunk, 500.0, 700.0),
        ];
        let bytes = encode_member_timings(&second).expect("encoded");
        assert_eq!(bytes.len(), MEMBER_TIMINGS_BYTES);
        assert_eq!(decode_member_timings(&bytes).expect("decoded"), second);
        let at_first = slowest_member(&first, std::slice::from_ref(&second)).expect("folded");
        let at_second = slowest_member(&second, std::slice::from_ref(&first)).expect("folded");
        assert_eq!(at_first, at_second);
        let choice = ExchangeChoice::measured(4, &at_first).expect("a choice");
        assert_eq!(
            choice,
            ExchangeChoice::measured(4, &at_second).expect("a choice")
        );
        // each member alone would have chosen another chunk algorithm than the other
        assert_ne!(
            ExchangeChoice::measured(4, &first)
                .expect("a choice")
                .label(),
            ExchangeChoice::measured(4, &second)
                .expect("a choice")
                .label()
        );
        // slowest a class: step 11 / 12 -> one-shot, verify 31 / 25 -> two-shot, chunk 900 / 700
        assert_eq!(at_first[0].one_shot_us, 11.0);
        assert_eq!(at_first[2].two_shot_us, 700.0);
        // a statement of another length, of another class order, of other rows: refused
        assert!(decode_member_timings(&bytes[1..]).is_err());
        let mut reordered = second.clone();
        reordered.swap(0, 1);
        assert!(encode_member_timings(&reordered).is_err());
        let mut wider = second.clone();
        wider[2].rows = 512;
        assert!(slowest_member(&first, &[wider]).is_err());
        // a time that is no number on one member is none on the group
        let mut lost = second;
        lost[1].two_shot_us = f64::NAN;
        let folded = slowest_member(&first, &[lost]).expect("folded");
        assert!(folded[1].two_shot_us.is_nan());
    }

    /// **Two-shot slices cover the exchange once, on whole blocks, balanced**, for every group of
    /// one to sixty-four and widths from nothing to a 256-row chunk of Qwen 3.8; a slice starts on a
    /// block, and only the last may end short of one. Mutation caught: slices cut on elements (a
    /// slice would split a block's codes from its scale) or a last slice that stops short.
    #[test]
    fn two_shot_slices_cover_the_exchange_on_whole_blocks() {
        for ranks in 1..=crate::partition::MAX_TENSOR_RANKS {
            for elements in [0, 1, 15, 16, 17, 5_120, 4_096 * 3 + 5, 256 * 5_120] {
                let slices = two_shot_slices(elements, ranks).unwrap();
                assert_eq!(slices.len(), ranks);
                let mut next = 0;
                for slice in &slices {
                    assert_eq!(slice.start, next);
                    assert!(slice.start.is_multiple_of(SLICE_BLOCK) || slice.is_empty());
                    next = slice.end;
                }
                assert_eq!(next, elements);
                let blocks: Vec<usize> = slices
                    .iter()
                    .map(|slice| slice.len().div_ceil(SLICE_BLOCK))
                    .collect();
                let (most, least) = (blocks.iter().max(), blocks.iter().min());
                assert!(most.unwrap() - least.unwrap() <= 1, "{ranks} {elements}");
            }
        }
        assert_eq!(
            two_shot_slices(5_120, 3).unwrap(),
            [0..1_696, 1_696..3_408, 3_408..5_120]
        );
    }

    fn timing(class: PassClass, one: f64, two: f64) -> ExchangeTiming {
        ExchangeTiming {
            class,
            rows: class.probe_rows(256),
            one_shot_us: one,
            two_shot_us: two,
        }
    }

    /// **The measured times choose, class by class, and a pair keeps its road.** Mutation caught: a
    /// tie chosen as two-shot, a choice made for the whole group from one class, a pair moved off
    /// its mirrored one-shot, and a class left unmeasured read as one-shot instead of refused.
    #[test]
    fn the_measured_times_choose_each_class_and_a_pair_keeps_its_road() {
        let timings = [
            timing(PassClass::Step, 20.0, 31.0),
            timing(PassClass::Verify, 40.0, 40.0),
            timing(PassClass::Chunk, 900.0, 420.0),
        ];
        let choice = ExchangeChoice::measured(4, &timings).unwrap();
        assert_eq!(choice.algorithm(1), ExchangeAlgorithm::OneShot);
        assert_eq!(choice.algorithm(32), ExchangeAlgorithm::OneShot, "a tie");
        assert_eq!(choice.algorithm(64), ExchangeAlgorithm::OneShot);
        assert_eq!(choice.algorithm(65), ExchangeAlgorithm::TwoShot);
        assert_eq!(choice.algorithm(256), ExchangeAlgorithm::TwoShot);
        assert_eq!(
            choice.label(),
            "step:one-shot,verify:one-shot,chunk:two-shot/measured"
        );
        let pair = ExchangeChoice::measured(2, &timings).unwrap();
        assert_eq!(pair.algorithm(256), ExchangeAlgorithm::OneShot);
        assert_eq!(pair.basis(), ChoiceBasis::Pair);
        assert!(ExchangeChoice::measured(3, &timings[..2]).is_err());
        assert!(ExchangeChoice::measured(3, &[timings[0], timings[0], timings[2]]).is_err());
        assert!(ExchangeChoice::measured(3, &[timing(PassClass::Step, f64::NAN, 1.0)]).is_err());
        assert!(ExchangeChoice::measured(1, &timings).is_err());
        assert_eq!(
            ExchangeChoice::unmeasured(5).label(),
            "step:one-shot,verify:one-shot,chunk:one-shot/unmeasured"
        );
    }

    /// **The diagnostic forces an algorithm, two-shot on a pair included** (TF-P02-104).
    #[test]
    fn a_forced_algorithm_is_read_on_every_group() {
        assert_eq!(forced_algorithm(None).unwrap(), None);
        assert_eq!(forced_algorithm(Some("measured")).unwrap(), None);
        assert_eq!(
            forced_algorithm(Some("two-shot")).unwrap(),
            Some(ExchangeAlgorithm::TwoShot)
        );
        assert!(forced_algorithm(Some("ring")).is_err());
        assert!(ExchangeChoice::forced(1, ExchangeAlgorithm::TwoShot).is_err());
        let pair = ExchangeChoice::forced(2, ExchangeAlgorithm::TwoShot).unwrap();
        assert_eq!(pair.algorithm(1), ExchangeAlgorithm::TwoShot);
        let forced = ExchangeChoice::forced(3, ExchangeAlgorithm::TwoShot).unwrap();
        assert_eq!(forced.algorithm(1), ExchangeAlgorithm::TwoShot);
        assert_eq!(forced.basis(), ChoiceBasis::Forced);
    }

    /// **A forced choice says what runs** (S24-9 review L5): a class two-shot cannot cut stays
    /// one-shot on the line. Mutation caught: the classes kept as chosen.
    #[test]
    fn a_choice_names_one_shot_where_two_shot_cannot_cut() {
        let forced = ExchangeChoice::forced(4, ExchangeAlgorithm::TwoShot)
            .unwrap()
            .one_shot_where(|class| class == PassClass::Step);
        assert_eq!(forced.algorithm(1), ExchangeAlgorithm::OneShot);
        assert_eq!(forced.algorithm(32), ExchangeAlgorithm::TwoShot);
        assert_eq!(
            forced.label(),
            "step:one-shot,verify:two-shot,chunk:two-shot/forced"
        );
    }

    /// **A pair's figures come back from its ping-pongs**: a hop of `h + bytes / rate` measured at
    /// two sizes gives back `h` and the rate. Fed the pair's E3-0 figures (13.6 µs, 27 GB/s) as if
    /// measured, it answers them. Mutation caught: a latency read as the small hop with its bytes
    /// left in, a rate from the large hop alone, and a large ping-pong no slower being accepted.
    #[test]
    fn a_pairs_figures_come_back_from_its_ping_pongs() {
        let hop = |bytes: usize| 13.6 + bytes as f64 / 27_000.0;
        let trips = |bytes: usize| RoundTrips {
            bytes,
            trips: 16,
            micros: 2.0 * 16.0 * hop(bytes),
        };
        let figures = link_figures(trips(20_480), trips(5_242_880)).unwrap();
        assert!((figures.latency_us - 13.6).abs() < 1e-9);
        assert!((figures.bytes_per_us - 27_000.0).abs() < 1e-6);
        assert_eq!(
            link_line(0, 1, "peer", &figures),
            "link 0-1 kind=peer latency_us=13.6 bytes_per_us=27000.0"
        );
        let flat = RoundTrips {
            micros: trips(20_480).micros,
            ..trips(5_242_880)
        };
        assert!(link_figures(trips(20_480), flat).is_err());
        assert!(link_figures(trips(5_242_880), trips(20_480)).is_err());
        assert!(
            link_figures(
                RoundTrips {
                    trips: 0,
                    ..trips(1)
                },
                trips(2)
            )
            .is_err()
        );
    }

    /// **A measured link line is the description's own statement**: parsed back by the topology
    /// grammar, its figures are the ones printed.
    #[test]
    fn a_measured_link_line_parses_as_a_description() {
        let figures = LinkFigures {
            latency_us: 14.27,
            bytes_per_us: 26_431.56,
        };
        let text = format!(
            "device 0 node=0 target=gfx1201 memory=32GiB\ndevice 1 node=0 target=gfx1201 \
             memory=32GiB\n{}\n",
            link_line(0, 1, "peer", &figures)
        );
        let described = crate::description::parse_topology(&text).unwrap();
        let link = described.topology.links[0];
        let parsed = link.figures.unwrap();
        assert!((parsed.latency_us - 14.3).abs() < 1e-9);
        assert!((parsed.bytes_per_us - 26_431.6).abs() < 1e-6);
    }

    /// The median of repeats: the middle, the lower middle of an even count, none for nothing.
    #[test]
    fn the_median_is_the_middle_repeat() {
        assert_eq!(median_us(&[5.0, 1.0, 3.0]), Some(3.0));
        assert_eq!(median_us(&[4.0, 1.0, 3.0, 2.0]), Some(2.0));
        assert_eq!(median_us(&[]), None);
        assert_eq!(median_us(&[1.0, f64::NAN]), None);
    }

    #[test]
    fn a_split_ends_by_one_rule() {
        let end = split_end(true, true, true);
        assert!(end.mirrored && end.summed_in_norm);
        assert!(!split_end(false, true, true).mirrored);
        assert!(!split_end(true, false, false).mirrored);
        assert!(!split_end(true, true, false).summed_in_norm);
        assert!(split_end(false, false, true).summed_in_norm);
    }
}
