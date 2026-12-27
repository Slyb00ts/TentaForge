// =============================================================================
// File: speculative_pick.rs
// Description: The speculative pick of a logits row that judges one drafted token (ABI 46, group 42):
//              `SpeculativePickRepr::of_row` on the card, bit for bit. One block of 256 threads a row; every step is an
//              integer or a correctly rounded `f32` operation, so the order of a block's sums is free.
// Example: speculative_pick_f32(Target::Sm121a)?
// =============================================================================

//! **The decomposition of the definition** for a row with a draft token `x` after it. A run's last row and a proposal the
//! definition judges as none (its token not one of its weighted candidates) are the plain draw, `sampled_pick_f32`'s.
//!
//! 1. **Peak**, and the no-token record, as the sampled pick finds them.
//! 2. **The nucleus**, `M_t` and membership: the shortest prefix of the ranking whose weight reaches the target, cut at top-k.
//!    A weighted radix select finds it: the first level puts every weighted element in the bucket `floor(-8 z)` of its exponent
//!    `z = (x - peak) * scale` (249 buckets, monotone in `x`), each further level cuts the chosen bucket by its elements' ordered
//!    keys. The chosen bucket is the last in rank order whose first element is still inside. A bucket of one key is the boundary
//!    value `V*`; where only some of its ties are inside, the same select over their indices finds the last, `I*`. An element is
//!    inside when its key is above `V*`, or equal and its index at most `I*`.
//! 3. **Acceptance**: `(u V(x) M_t) >> 64 < W_t(x) M_d` in two words.
//! 4. **The residual** `max(0, W_t M_d - V M_t)` in the draw order `(index mod 256, index div 256)`: each thread sums its lane, a
//!    scan names the lane that holds the point, and a second scan over that lane's elements, a run of them a thread, the element.
//!
//! Sums of the residual reach `2^84`. They are held as `low + high * 2^48` in two signed words, so 256 of them add without a
//! carry; [`Wide::settle`] carries once, before a comparison.
//!
//! Launch: block `(256, 1, 1)`, grid `(rows, 1, 1)`. Block `b` reads the sampled pick's record `params + 40 b`, the proposal
//! record `proposals + 136 b` ([`proposal_record`]) and the logits row the first names, and writes the 16-byte
//! `SpeculativePickRepr` at `out + 16 b`. A soft-cap is the pass before it, as for the sampled pick.

use super::sampled_pick::{
    BLOCK_THREADS, Gen, NONE, PARAMS_BYTES, PeakRegs, SAMPLED_RECORD_BYTES, WeightRegs, emit_peak,
    emit_target, split_mix,
};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg};
use crate::kernel::{ArgKind, Target};
use tenta_device::plugin::repr::{
    DRAFT_PROPOSAL_LANES, DraftProposalRepr, SPECULATIVE_KEPT, SPECULATIVE_PURPOSE_ACCEPT,
    SPECULATIVE_PURPOSE_RESIDUAL, SPECULATIVE_RESIDUAL, SamplingParamsRepr,
};

/// Bytes of one proposal record.
pub const PROPOSAL_BYTES: usize = 136;

/// Warps a block.
const WARPS: u32 = BLOCK_THREADS / 32;

/// The low part's bits of a residual sum ([`Wide`]).
const LOW_BITS: u32 = 48;

// Shared memory map (bytes); the peak's own area is the first 128 ([`emit_peak`]).
const SMEM_WARPS: u32 = 128; // 8 x (u64, u64)
/// Each bucket's weight, the inclusive sums of weight and count, its count, least and largest key.
const SMEM_WEIGHT: u32 = 256;
const SMEM_WEIGHT_TO: u32 = 2304;
const SMEM_COUNT: u32 = 4352;
const SMEM_COUNT_TO: u32 = 5376;
const SMEM_LEAST: u32 = 6400;
const SMEM_MOST: u32 = 7424;
const SMEM_CHOSEN: u32 = 8448; // u32
const SMEM_ANSWER: u32 = 8452; // u32
/// The first level's candidates and total.
const SMEM_CANDIDATES: u32 = 8456; // u32
const SMEM_TOTAL: u32 = 8464; // u64
/// The lane that holds the point, and the point less what lies before it.
const SMEM_LANE: u32 = 8472; // u32
const SMEM_POINT: u32 = 8480; // 2 x u64
/// Each candidate's correction `min(W_t M_d, V M_t)`.
const SMEM_CORRECTIONS: u32 = 8496; // 16 x (u64, u64)
const SMEM_BYTES: u32 = 8752;

/// **The 136-byte proposal record of `proposal` under `params`**: `[lane of its token, zero, ids x 16, weights x 16]`, the
/// weights `V` the proposal's own nucleus ([`DraftProposalRepr::weights`]). `None` for a proposal the definition judges as none
/// over a row of `width`: the plain draw answers its row.
#[must_use]
pub fn proposal_record(
    proposal: &DraftProposalRepr,
    params: &SamplingParamsRepr,
    width: usize,
) -> Option<[u8; PROPOSAL_BYTES]> {
    let count = (proposal.count as usize).min(DRAFT_PROPOSAL_LANES);
    let ids = proposal.ids.get(..count)?;
    let lane = ids.iter().position(|id| *id == proposal.token)?;
    let (weights, _) = proposal.weights(params)?;
    if weights.get(lane).is_none_or(|weight| *weight == 0)
        || ids.iter().any(|id| *id as usize >= width)
    {
        return None;
    }
    let mut record = [0u8; PROPOSAL_BYTES];
    record[..4].copy_from_slice(&(lane as u32).to_le_bytes());
    for (at, (id, weight)) in ids.iter().zip(&weights).enumerate() {
        record[8 + 4 * at..12 + 4 * at].copy_from_slice(&id.to_le_bytes());
        record[72 + 4 * at..76 + 4 * at].copy_from_slice(&weight.to_le_bytes());
    }
    Some(record)
}

macro_rules! emit {
    ($g:expr, $($text:tt)*) => { $g.line(format!($($text)*)) };
}

/// A sum below `2^110` as `low + high * 2^48`.
#[derive(Clone, Copy)]
struct Wide {
    low: Reg,
    high: Reg,
}

impl Wide {
    fn new(g: &mut Gen) -> Self {
        let wide = Self {
            low: g.b64(),
            high: g.b64(),
        };
        wide.zero(g);
        wide
    }

    fn zero(self, g: &mut Gen) {
        emit!(g, "mov.u64 {}, 0;", self.low);
        emit!(g, "mov.u64 {}, 0;", self.high);
    }

    fn set(self, g: &mut Gen, other: Self) {
        emit!(g, "mov.b64 {}, {};", self.low, other.low);
        emit!(g, "mov.b64 {}, {};", self.high, other.high);
    }

    /// `self += other`, or `-=`, on the lanes of `guard` (`@p ` or nothing).
    fn add(self, g: &mut Gen, guard: &str, op: &str, other: Self) {
        emit!(g, "{guard}{op}.s64 {0}, {0}, {1};", self.low, other.low);
        emit!(g, "{guard}{op}.s64 {0}, {0}, {1};", self.high, other.high);
    }

    /// The low part into `0..2^48`, what it held past that into the high one.
    fn settle(self, g: &mut Gen) {
        let carry = g.b64();
        emit!(g, "shr.s64 {carry}, {}, {LOW_BITS};", self.low);
        emit!(g, "add.s64 {0}, {0}, {carry};", self.high);
        emit!(g, "and.b64 {0}, {0}, 0xffffffffffff;", self.low);
    }

    /// The settled form of the two words `(low, high)`.
    fn of_words(self, g: &mut Gen, low: Reg, high: Reg) {
        let part = g.b64();
        emit!(g, "shr.u64 {part}, {low}, {LOW_BITS};");
        emit!(g, "shl.b64 {}, {high}, {};", self.high, 64 - LOW_BITS);
        emit!(g, "or.b64 {0}, {0}, {part};", self.high);
        emit!(g, "and.b64 {}, {low}, 0xffffffffffff;", self.low);
    }

    /// `less` = `self < other`, both settled.
    fn less(self, g: &mut Gen, less: Reg, other: Self) {
        words_less(g, less, (self.low, self.high), (other.low, other.high));
    }

    fn store(self, g: &mut Gen, guard: &str, at: &str) {
        emit!(
            g,
            "{guard}st.shared.v2.u64 [{at}], {{{}, {}}};",
            self.low,
            self.high
        );
    }

    fn load(self, g: &mut Gen, at: &str) {
        emit!(
            g,
            "ld.shared.v2.u64 {{{}, {}}}, [{at}];",
            self.low,
            self.high
        );
    }
}

/// `less` = the unsigned `a < b`, each `(low, high)`.
fn words_less(g: &mut Gen, less: Reg, a: (Reg, Reg), b: (Reg, Reg)) {
    let (below, equal) = (g.pred(), g.pred());
    emit!(g, "setp.lt.u64 {less}, {}, {};", a.0, b.0);
    emit!(g, "setp.eq.u64 {equal}, {}, {};", a.1, b.1);
    emit!(g, "setp.lt.u64 {below}, {}, {};", a.1, b.1);
    emit!(g, "and.pred {less}, {less}, {equal};");
    emit!(g, "or.pred {less}, {less}, {below};");
}

/// `(low, high) = a * b + ((c * d) >> 64)`, two words.
fn product_and_high(g: &mut Gen, (a, b): (Reg, Reg), (c, d): (Reg, Reg)) -> (Reg, Reg) {
    let (low, high, more, one, carry) = (g.b64(), g.b64(), g.b64(), g.b64(), g.pred());
    emit!(g, "mul.lo.u64 {low}, {a}, {b};");
    emit!(g, "mul.hi.u64 {high}, {a}, {b};");
    emit!(g, "mul.hi.u64 {more}, {c}, {d};");
    emit!(g, "add.u64 {low}, {low}, {more};");
    emit!(g, "setp.lt.u64 {carry}, {low}, {more};");
    emit!(g, "add.u64 {one}, {high}, 1;");
    emit!(g, "selp.b64 {high}, {one}, {high}, {carry};");
    (low, high)
}

/// What every part of the program reads.
struct Row {
    smem: Reg,
    tid: Reg,
    lane: Reg,
    warp: Reg,
    /// Thread 0, and lane 31 of each warp.
    first: Reg,
    last: Reg,
    row: Reg,
    width: Reg,
    /// The boundary value's key and the last index inside among its ties.
    boundary: Reg,
    boundary_index: Reg,
}

impl Row {
    /// `into` = `smem + thread * size` (`size` a power of two).
    fn slot(&self, g: &mut Gen, thread: Reg, size: u32) -> Reg {
        let (offset, at) = (g.b64(), g.b64());
        emit!(g, "mul.wide.u32 {offset}, {thread}, {size};");
        emit!(g, "add.u64 {at}, {}, {offset};", self.smem);
        at
    }

    /// Runs `body(index, value)` over the thread's own elements `thread, thread + 256, ...`.
    fn strided(
        &self,
        g: &mut Gen,
        stem: &str,
        mut body: impl FnMut(&mut Gen, Reg, Reg) -> Result<(), EmitError>,
    ) -> Result<(), EmitError> {
        let (index, value, at, past) = (g.b32(), g.f32(), g.b64(), g.pred());
        let (turn, done) = (g.label_name(stem), g.label_name(stem));
        emit!(g, "mov.u32 {index}, {};", self.tid);
        g.place(&turn)?;
        emit!(g, "setp.ge.u32 {past}, {index}, {};", self.width);
        emit!(g, "@{past} bra {done};");
        emit!(g, "mad.wide.u32 {at}, {index}, 4, {};", self.row);
        emit!(g, "ld.global.f32 {value}, [{at}];");
        body(g, index, value)?;
        emit!(g, "add.u32 {index}, {index}, {BLOCK_THREADS};");
        emit!(g, "bra {turn};");
        g.place(&done)
    }

    /// The key that orders `value` as the ranking does: a larger value a larger key, `-0` the key of `+0`.
    fn key(&self, g: &mut Gen, value: Reg) -> Reg {
        let (bits, sign, zero) = (g.b32(), g.b32(), g.pred());
        emit!(g, "mov.b32 {bits}, {value};");
        emit!(g, "setp.eq.f32 {zero}, {value}, 0f00000000;");
        emit!(g, "selp.b32 {bits}, 0, {bits}, {zero};");
        emit!(g, "shr.s32 {sign}, {bits}, 31;");
        emit!(g, "or.b32 {sign}, {sign}, 0x80000000;");
        emit!(g, "xor.b32 {bits}, {bits}, {sign};");
        bits
    }

    /// `weight.w` = the element's weight inside the nucleus, zero outside it.
    fn weight_inside(&self, g: &mut Gen, weight: &WeightRegs, value: Reg, index: Reg) {
        let key = self.key(g, value);
        let (inside, equal, early) = (g.pred(), g.pred(), g.pred());
        emit!(g, "setp.gt.u32 {inside}, {key}, {};", self.boundary);
        emit!(g, "setp.eq.u32 {equal}, {key}, {};", self.boundary);
        emit!(g, "setp.le.u32 {early}, {index}, {};", self.boundary_index);
        emit!(g, "and.pred {equal}, {equal}, {early};");
        emit!(g, "or.pred {inside}, {inside}, {equal};");
        weight.emit(g, value);
        emit!(g, "selp.b32 {0}, {0}, 0, {inside};", weight.w);
    }

    /// `(before, to)`: the exclusive and the inclusive sum of each thread's pair of words over the block, in thread order, and
    /// the block's whole sum. No carry passes between the two words.
    fn scan(&self, g: &mut Gen, own: Wide) -> (Wide, Wide, Wide) {
        let (to, up) = (Wide::new(g), Wide::new(g));
        to.set(g, own);
        let has = g.pred();
        let (lo, hi, lo2, hi2) = (g.b32(), g.b32(), g.b32(), g.b32());
        for offset in [1, 2, 4, 8, 16] {
            for (from, into) in [(to.low, up.low), (to.high, up.high)] {
                emit!(g, "mov.b64 {{{lo}, {hi}}}, {from};");
                for (from, into) in [(lo, lo2), (hi, hi2)] {
                    emit!(
                        g,
                        "shfl.sync.up.b32 {into}, {from}, {offset}, 0, 0xffffffff;"
                    );
                }
                emit!(g, "mov.b64 {into}, {{{lo2}, {hi2}}};");
            }
            emit!(g, "setp.ge.u32 {has}, {}, {offset};", self.lane);
            to.add(g, &format!("@{has} "), "add", up);
        }
        let at = self.slot(g, self.warp, 16);
        to.store(
            g,
            &format!("@{} ", self.last),
            &format!("{at}+{SMEM_WARPS}"),
        );
        g.line("bar.sync 0;");
        let (whole, part, before) = (Wide::new(g), Wide::new(g), Wide::new(g));
        for warp in 0..WARPS {
            part.load(g, &format!("{}+{}", self.smem, SMEM_WARPS + 16 * warp));
            whole.add(g, "", "add", part);
            emit!(g, "setp.gt.u32 {has}, {}, {warp};", self.warp);
            to.add(g, &format!("@{has} "), "add", part);
        }
        g.line("bar.sync 0;");
        before.set(g, to);
        before.add(g, "", "sub", own);
        (before, to, whole)
    }
}

/// The select's state: what ranks before the subset, the bounds the nucleus ends at, and the chosen bucket.
struct Select {
    before: Reg,
    before_count: Reg,
    target: Reg,
    bound: Reg,
    least: Reg,
    most: Reg,
    count: Reg,
}

impl Select {
    /// Puts an element whose key (or index) is `ordered` into `bucket`, with its weight where one is given.
    fn put(&self, g: &mut Gen, row: &Row, bucket: Reg, ordered: Reg, weight: Option<Reg>) {
        let (sum, count) = (g.b64(), g.b32());
        if let Some(weight) = weight {
            let at = row.slot(g, bucket, 8);
            emit!(g, "cvt.u64.u32 {sum}, {weight};");
            emit!(g, "atom.shared.add.u64 {sum}, [{at}+{SMEM_WEIGHT}], {sum};");
        }
        let at = row.slot(g, bucket, 4);
        emit!(g, "atom.shared.add.u32 {count}, [{at}+{SMEM_COUNT}], 1;");
        emit!(
            g,
            "atom.shared.min.u32 {count}, [{at}+{SMEM_LEAST}], {ordered};"
        );
        emit!(
            g,
            "atom.shared.max.u32 {count}, [{at}+{SMEM_MOST}], {ordered};"
        );
    }

    /// Every thread empties its own bucket, thread 0 the chosen word.
    fn clear(&self, g: &mut Gen, row: &Row) {
        let (zero, wide_zero, most) = (g.b32(), g.b64(), g.b32());
        emit!(g, "mov.u32 {zero}, 0;");
        emit!(g, "mov.u64 {wide_zero}, 0;");
        emit!(g, "mov.u32 {most}, {NONE};");
        let (eight, four) = (row.slot(g, row.tid, 8), row.slot(g, row.tid, 4));
        emit!(g, "st.shared.u64 [{eight}+{SMEM_WEIGHT}], {wide_zero};");
        emit!(g, "st.shared.u32 [{four}+{SMEM_COUNT}], {zero};");
        emit!(g, "st.shared.u32 [{four}+{SMEM_MOST}], {zero};");
        emit!(g, "st.shared.u32 [{four}+{SMEM_LEAST}], {most};");
        emit!(
            g,
            "@{} st.shared.u32 [{}+{SMEM_CHOSEN}], {zero};",
            row.first,
            row.smem
        );
    }

    /// `shift` = the least that puts `most - least` below 256.
    fn shift(&self, g: &mut Gen) -> Reg {
        let (shift, zeros) = (g.b32(), g.b32());
        emit!(g, "sub.u32 {shift}, {}, {};", self.most, self.least);
        emit!(g, "clz.b32 {zeros}, {shift};");
        emit!(g, "sub.s32 {shift}, 24, {zeros};");
        emit!(g, "max.s32 {shift}, {shift}, 0;");
        shift
    }

    /// **One level**: the chosen bucket is the last non-empty one whose first element is inside, the weight ranked before it below
    /// the target and the count below the bound; what lies before it moves into `before`, and the buckets are empty again.
    fn choose(&self, g: &mut Gen, row: &Row) {
        g.line("bar.sync 0;");
        let own = Wide::new(g);
        let count = g.b32();
        let (eight, four) = (row.slot(g, row.tid, 8), row.slot(g, row.tid, 4));
        emit!(g, "ld.shared.u64 {}, [{eight}+{SMEM_WEIGHT}];", own.low);
        emit!(g, "ld.shared.u32 {count}, [{four}+{SMEM_COUNT}];");
        emit!(g, "cvt.u64.u32 {}, {count};", own.high);
        let (before, to, _) = row.scan(g, own);
        let (inside, under, filled) = (g.pred(), g.pred(), g.pred());
        let (counted, narrow) = (g.b32(), g.b32());
        emit!(g, "st.shared.u64 [{eight}+{SMEM_WEIGHT_TO}], {};", to.low);
        emit!(g, "cvt.u32.u64 {narrow}, {};", to.high);
        emit!(g, "st.shared.u32 [{four}+{SMEM_COUNT_TO}], {narrow};");
        emit!(g, "add.u64 {0}, {0}, {1};", before.low, self.before);
        emit!(g, "setp.lt.u64 {inside}, {}, {};", before.low, self.target);
        emit!(g, "cvt.u32.u64 {counted}, {};", before.high);
        emit!(g, "add.u32 {counted}, {counted}, {};", self.before_count);
        emit!(g, "setp.lt.u32 {under}, {counted}, {};", self.bound);
        emit!(g, "setp.ne.u32 {filled}, {count}, 0;");
        emit!(g, "and.pred {inside}, {inside}, {under};");
        emit!(g, "and.pred {inside}, {inside}, {filled};");
        let chosen = g.b32();
        emit!(
            g,
            "@{inside} atom.shared.max.u32 {chosen}, [{}+{SMEM_CHOSEN}], {};",
            row.smem,
            row.tid
        );
        g.line("bar.sync 0;");
        emit!(g, "ld.shared.u32 {chosen}, [{}+{SMEM_CHOSEN}];", row.smem);
        let (eight, four) = (row.slot(g, chosen, 8), row.slot(g, chosen, 4));
        let (all, own) = (g.b64(), g.b64());
        emit!(g, "ld.shared.u64 {all}, [{eight}+{SMEM_WEIGHT_TO}];");
        emit!(g, "ld.shared.u64 {own}, [{eight}+{SMEM_WEIGHT}];");
        emit!(g, "sub.u64 {all}, {all}, {own};");
        emit!(g, "add.u64 {0}, {0}, {all};", self.before);
        emit!(g, "ld.shared.u32 {narrow}, [{four}+{SMEM_COUNT_TO}];");
        emit!(g, "ld.shared.u32 {}, [{four}+{SMEM_COUNT}];", self.count);
        emit!(g, "sub.u32 {narrow}, {narrow}, {};", self.count);
        emit!(g, "add.u32 {0}, {0}, {narrow};", self.before_count);
        emit!(g, "ld.shared.u32 {}, [{four}+{SMEM_LEAST}];", self.least);
        emit!(g, "ld.shared.u32 {}, [{four}+{SMEM_MOST}];", self.most);
        g.line("bar.sync 0;");
        self.clear(g, row);
        g.line("bar.sync 0;");
    }

    /// **Levels until the chosen bucket holds one key** (or one index, where `ties` names the boundary value's).
    fn narrow(
        &self,
        g: &mut Gen,
        row: &Row,
        weight: &WeightRegs,
        ties: Option<Reg>,
    ) -> Result<(), EmitError> {
        let (turn, done) = (g.label_name("narrow"), g.label_name("narrowed"));
        let one = g.pred();
        g.place(&turn)?;
        emit!(g, "setp.eq.u32 {one}, {}, {};", self.least, self.most);
        emit!(g, "@{one} bra {done};");
        let shift = self.shift(g);
        row.strided(g, "level", |g, index, value| {
            let key = row.key(g, value);
            let ordered = if ties.is_some() { index } else { key };
            let (inside, below) = (g.pred(), g.pred());
            emit!(g, "setp.ge.u32 {inside}, {ordered}, {};", self.least);
            emit!(g, "setp.le.u32 {below}, {ordered}, {};", self.most);
            emit!(g, "and.pred {inside}, {inside}, {below};");
            if let Some(tied) = ties {
                emit!(g, "setp.eq.u32 {below}, {key}, {tied};");
                emit!(g, "and.pred {inside}, {inside}, {below};");
            }
            let skip = g.label_name("outside");
            emit!(g, "@!{inside} bra {skip};");
            let bucket = g.b32();
            emit!(g, "sub.u32 {bucket}, {ordered}, {};", self.least);
            emit!(g, "shr.u32 {bucket}, {bucket}, {shift};");
            if ties.is_some() {
                self.put(g, row, bucket, ordered, None);
            } else {
                emit!(g, "sub.u32 {bucket}, 255, {bucket};");
                weight.emit(g, value);
                self.put(g, row, bucket, ordered, Some(weight.w));
            }
            g.place(&skip)
        })?;
        self.choose(g, row);
        emit!(g, "bra {turn};");
        g.place(&done)
    }
}

/// `counter_draw(seed, purpose, position)`.
fn counter_draw(g: &mut Gen, seed: Reg, position: Reg, purpose: u64) -> Reg {
    let (bits, scratch) = (g.b64(), g.b64());
    emit!(g, "mul.lo.u64 {bits}, {position}, 0x9e3779b97f4a7c15;");
    emit!(g, "add.u64 {bits}, {bits}, {seed};");
    emit!(g, "add.u64 {bits}, {bits}, {purpose};");
    split_mix(g, bits, scratch);
    emit!(g, "mov.u64 {scratch}, {purpose};");
    emit!(g, "xor.b64 {bits}, {bits}, {scratch};");
    split_mix(g, bits, scratch);
    bits
}

/// Builds `speculative_pick_f32`.
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn speculative_pick_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "speculative_pick_f32")?;
    k.exact_block([BLOCK_THREADS, 1, 1])?;
    k.shared(SMEM_BYTES, 0);
    k.param("logits", ArgKind::Ptr)?;
    k.param("params", ArgKind::Ptr)?;
    k.param("proposals", ArgKind::Ptr)?;
    k.param("out", ArgKind::Ptr)?;
    k.param("width", ArgKind::U32)?;
    let (logits, params, proposals, out, width) = (
        k.ld_param("logits")?,
        k.ld_param("params")?,
        k.ld_param("proposals")?,
        k.ld_param("out")?,
        k.ld_param("width")?,
    );
    let mut kernel = Gen::new(k);
    let g = &mut kernel;
    let (smem, tid, lane, warp, block) = (g.b64(), g.b32(), g.b32(), g.b32(), g.b32());
    emit!(g, "mov.u64 {smem}, smem;");
    emit!(g, "mov.u32 {tid}, %tid.x;");
    emit!(g, "and.b32 {lane}, {tid}, 31;");
    emit!(g, "shr.u32 {warp}, {tid}, 5;");
    emit!(g, "mov.u32 {block}, %ctaid.x;");
    let (first, last) = (g.pred(), g.pred());
    emit!(g, "setp.eq.u32 {first}, {tid}, 0;");
    emit!(g, "setp.eq.u32 {last}, {lane}, 31;");
    let (record, proposal, out_at) = (g.b64(), g.b64(), g.b64());
    emit!(
        g,
        "mad.wide.u32 {record}, {block}, {PARAMS_BYTES}, {params};"
    );
    emit!(
        g,
        "mad.wide.u32 {proposal}, {block}, {PROPOSAL_BYTES}, {proposals};"
    );
    emit!(
        g,
        "mad.wide.u32 {out_at}, {block}, {SAMPLED_RECORD_BYTES}, {out};"
    );
    let (scale, mass, top_k, row_index) = (g.f32(), g.b32(), g.b32(), g.b32());
    let (seed, position, row_at) = (g.b64(), g.b64(), g.b64());
    emit!(g, "ld.global.f32 {scale}, [{record}];");
    emit!(g, "ld.global.u32 {mass}, [{record}+4];");
    emit!(g, "ld.global.u32 {top_k}, [{record}+8];");
    emit!(g, "ld.global.u32 {row_index}, [{record}+12];");
    emit!(g, "ld.global.u64 {seed}, [{record}+16];");
    emit!(g, "ld.global.u64 {position}, [{record}+24];");
    emit!(g, "mul.wide.u32 {row_at}, {row_index}, {width};");
    emit!(g, "shl.b64 {row_at}, {row_at}, 2;");
    emit!(g, "add.u64 {row_at}, {row_at}, {logits};");
    let row = Row {
        smem,
        tid,
        lane,
        warp,
        first,
        last,
        row: row_at,
        width,
        boundary: g.b32(),
        boundary_index: g.b32(),
    };
    let row = &row;

    // ---- 1. The peak, and the record of a row with no token.
    let PeakRegs { peak, none, .. } = emit_peak(g, smem, tid, lane, warp, row_at, width)?;
    let (write, no_token, zero) = (g.pred(), g.b32(), g.b32());
    emit!(g, "and.pred {write}, {none}, {first};");
    emit!(g, "mov.u32 {no_token}, {NONE};");
    emit!(g, "mov.u32 {zero}, 0;");
    emit!(
        g,
        "@{write} st.global.v4.u32 [{out_at}], {{{no_token}, {no_token}, {zero}, {zero}}};"
    );
    emit!(g, "@{none} ret;");

    // ---- 2. The nucleus.
    let weight = WeightRegs::new(g, peak, scale);
    let select = Select {
        before: g.b64(),
        before_count: g.b32(),
        target: g.b64(),
        bound: g.b32(),
        least: g.b32(),
        most: g.b32(),
        count: g.b32(),
    };
    let wide_zero = g.b64();
    emit!(g, "mov.u64 {wide_zero}, 0;");
    select.clear(g, row);
    emit!(
        g,
        "@{first} st.shared.u32 [{smem}+{SMEM_CANDIDATES}], {zero};"
    );
    emit!(
        g,
        "@{first} st.shared.u64 [{smem}+{SMEM_TOTAL}], {wide_zero};"
    );
    g.line("bar.sync 0;");
    let (sum, count, term, positive) = (g.b64(), g.b32(), g.b64(), g.pred());
    emit!(g, "mov.u64 {sum}, 0;");
    emit!(g, "mov.u32 {count}, 0;");
    row.strided(g, "weigh", |g, _, value| {
        weight.emit(g, value);
        let skip = g.label_name("weightless");
        emit!(g, "setp.gt.u32 {positive}, {}, 0;", weight.w);
        emit!(g, "@!{positive} bra {skip};");
        emit!(g, "cvt.u64.u32 {term}, {};", weight.w);
        emit!(g, "add.u64 {sum}, {sum}, {term};");
        emit!(g, "add.u32 {count}, {count}, 1;");
        let (exponent, bucket) = (g.f32(), g.b32());
        emit!(g, "mul.rn.f32 {exponent}, {}, 0fC1000000;", weight.z);
        emit!(g, "cvt.rmi.f32.f32 {exponent}, {exponent};");
        emit!(g, "cvt.rzi.u32.f32 {bucket}, {exponent};");
        let key = row.key(g, value);
        select.put(g, row, bucket, key, Some(weight.w));
        g.place(&skip)
    })?;
    let candidates = g.b32();
    emit!(
        g,
        "atom.shared.add.u64 {term}, [{smem}+{SMEM_TOTAL}], {sum};"
    );
    emit!(
        g,
        "atom.shared.add.u32 {candidates}, [{smem}+{SMEM_CANDIDATES}], {count};"
    );
    g.line("bar.sync 0;");
    let total = g.b64();
    emit!(g, "ld.shared.u64 {total}, [{smem}+{SMEM_TOTAL}];");
    emit!(g, "ld.shared.u32 {candidates}, [{smem}+{SMEM_CANDIDATES}];");
    let target_weight = emit_target(g, total, mass);
    emit!(g, "mov.b64 {}, {target_weight};", select.target);
    emit!(g, "mov.u64 {}, 0;", select.before);
    emit!(g, "mov.u32 {}, 0;", select.before_count);
    let unbounded = g.pred();
    emit!(g, "setp.eq.u32 {unbounded}, {top_k}, 0;");
    emit!(
        g,
        "selp.b32 {}, {no_token}, {top_k}, {unbounded};",
        select.bound
    );
    select.choose(g, row);
    select.narrow(g, row, &weight, None)?;

    // the boundary value, back from its key, and how many of its ties are inside
    let boundary = row.boundary;
    emit!(g, "mov.b32 {boundary}, {};", select.least);
    let (bits, turned, value, sign) = (g.b32(), g.b32(), g.f32(), g.pred());
    emit!(g, "xor.b32 {bits}, {boundary}, 0x80000000;");
    emit!(g, "not.b32 {turned}, {boundary};");
    emit!(g, "setp.ge.u32 {sign}, {boundary}, 0x80000000;");
    emit!(g, "selp.b32 {bits}, {bits}, {turned}, {sign};");
    emit!(g, "mov.b32 {value}, {bits};");
    weight.emit(g, value);
    let (tied, room, inside_wide, inside_ties, under) =
        (g.b64(), g.b64(), g.b64(), g.b32(), g.b32());
    emit!(g, "cvt.u64.u32 {tied}, {};", weight.w);
    emit!(g, "sub.u64 {room}, {}, {};", select.target, select.before);
    emit!(g, "add.u64 {room}, {room}, {tied};");
    emit!(g, "sub.u64 {room}, {room}, 1;");
    emit!(g, "div.u64 {room}, {room}, {tied};");
    emit!(g, "cvt.u64.u32 {inside_wide}, {};", select.count);
    emit!(g, "min.u64 {inside_wide}, {inside_wide}, {room};");
    emit!(g, "cvt.u32.u64 {inside_ties}, {inside_wide};");
    emit!(
        g,
        "sub.u32 {under}, {}, {};",
        select.bound,
        select.before_count
    );
    emit!(g, "min.u32 {inside_ties}, {inside_ties}, {under};");
    let held = g.b64();
    emit!(g, "cvt.u64.u32 {inside_wide}, {inside_ties};");
    emit!(g, "mul.lo.u64 {held}, {inside_wide}, {tied};");
    emit!(g, "add.u64 {held}, {held}, {};", select.before);
    let (all, nucleus) = (g.pred(), g.label_name("nucleus"));
    emit!(g, "mov.u32 {}, {NONE};", row.boundary_index);
    emit!(g, "setp.eq.u32 {all}, {inside_ties}, {};", select.count);
    emit!(g, "@{all} bra {nucleus};");
    // only some are: the last of them by index
    emit!(g, "mov.u64 {}, 0xffffffffffffffff;", select.target);
    emit!(
        g,
        "add.u32 {}, {}, {inside_ties};",
        select.bound,
        select.before_count
    );
    emit!(g, "mov.u32 {}, 0;", select.least);
    emit!(g, "sub.u32 {}, {width}, 1;", select.most);
    select.narrow(g, row, &weight, Some(boundary))?;
    emit!(g, "mov.b32 {}, {};", row.boundary_index, select.least);
    g.place(&nucleus)?;

    // ---- 3. The draft token.
    let (at, draft_lane, draft, drafted) = (g.b64(), g.b32(), g.b32(), g.b64());
    emit!(g, "ld.global.u32 {draft_lane}, [{proposal}];");
    emit!(g, "mad.wide.u32 {at}, {draft_lane}, 4, {proposal};");
    emit!(g, "ld.global.u32 {draft}, [{at}+8];");
    emit!(g, "ld.global.u32 {bits}, [{at}+72];");
    emit!(g, "cvt.u64.u32 {drafted}, {bits};");
    let drafter_sum = g.b64();
    emit!(g, "mov.u64 {drafter_sum}, 0;");
    for lane in 0..DRAFT_PROPOSAL_LANES {
        emit!(g, "ld.global.u32 {bits}, [{proposal}+{}];", 72 + 4 * lane);
        emit!(g, "cvt.u64.u32 {term}, {bits};");
        emit!(g, "add.u64 {drafter_sum}, {drafter_sum}, {term};");
    }
    emit!(g, "mad.wide.u32 {at}, {draft}, 4, {row_at};");
    emit!(g, "ld.global.f32 {value}, [{at}];");
    row.weight_inside(g, &weight, value, draft);
    let wanted = g.b64();
    emit!(g, "cvt.u64.u32 {wanted}, {};", weight.w);
    // (u V) M_t >> 64 against W_t M_d
    let draw = counter_draw(g, seed, position, SPECULATIVE_PURPOSE_ACCEPT);
    let (low, high) = (g.b64(), g.b64());
    emit!(g, "mul.lo.u64 {low}, {draw}, {drafted};");
    emit!(g, "mul.hi.u64 {high}, {draw}, {drafted};");
    let left = product_and_high(g, (high, held), (low, held));
    let right = (g.b64(), g.b64());
    emit!(g, "mul.lo.u64 {}, {wanted}, {drafter_sum};", right.0);
    emit!(g, "mul.hi.u64 {}, {wanted}, {drafter_sum};", right.1);
    let (kept, verdict) = (g.pred(), g.b32());
    words_less(g, kept, left, right);
    emit!(g, "and.pred {write}, {kept}, {first};");
    emit!(g, "mov.u32 {verdict}, {SPECULATIVE_KEPT};");
    emit!(
        g,
        "@{write} st.global.v4.u32 [{out_at}], {{{draft}, {verdict}, {candidates}, {zero}}};"
    );
    emit!(g, "@{kept} ret;");

    // ---- 4. The residual: each candidate's correction first.
    let own = Wide::new(g);
    let (candidate, corrected) = (g.pred(), g.label_name("corrected"));
    emit!(g, "setp.lt.u32 {candidate}, {tid}, {DRAFT_PROPOSAL_LANES};");
    emit!(g, "@!{candidate} bra {corrected};");
    let id = g.b32();
    emit!(g, "mad.wide.u32 {at}, {tid}, 4, {proposal};");
    emit!(g, "ld.global.u32 {id}, [{at}+8];");
    emit!(g, "ld.global.u32 {bits}, [{at}+72];");
    emit!(g, "cvt.u64.u32 {drafted}, {bits};");
    emit!(g, "mad.wide.u32 {at}, {id}, 4, {row_at};");
    emit!(g, "ld.global.f32 {value}, [{at}];");
    row.weight_inside(g, &weight, value, id);
    emit!(g, "cvt.u64.u32 {wanted}, {};", weight.w);
    let theirs = Wide::new(g);
    emit!(g, "mul.lo.u64 {low}, {wanted}, {drafter_sum};");
    emit!(g, "mul.hi.u64 {high}, {wanted}, {drafter_sum};");
    own.of_words(g, low, high);
    emit!(g, "mul.lo.u64 {low}, {drafted}, {held};");
    emit!(g, "mul.hi.u64 {high}, {drafted}, {held};");
    theirs.of_words(g, low, high);
    let smaller = g.pred();
    theirs.less(g, smaller, own);
    for (ours, theirs) in [(own.low, theirs.low), (own.high, theirs.high)] {
        emit!(g, "selp.b64 {ours}, {theirs}, {ours}, {smaller};");
    }
    let at = row.slot(g, tid, 16);
    own.store(g, "", &format!("{at}+{SMEM_CORRECTIONS}"));
    g.place(&corrected)?;
    g.line("bar.sync 0;");

    // each lane's residual: M_d times its weight inside, less the corrections of its candidates (a candidate of no draft weight
    // corrects nothing)
    let ids: Vec<Reg> = (0..DRAFT_PROPOSAL_LANES)
        .map(|at| {
            let id = g.b32();
            emit!(g, "ld.global.u32 {id}, [{proposal}+{}];", 8 + 4 * at);
            id
        })
        .collect();
    let correction = Wide::new(g);
    emit!(g, "mov.u64 {sum}, 0;");
    row.strided(g, "member", |g, index, value| {
        row.weight_inside(g, &weight, value, index);
        emit!(g, "cvt.u64.u32 {term}, {};", weight.w);
        emit!(g, "add.u64 {sum}, {sum}, {term};");
        Ok(())
    })?;
    emit!(g, "mul.lo.u64 {low}, {sum}, {drafter_sum};");
    emit!(g, "mul.hi.u64 {high}, {sum}, {drafter_sum};");
    own.of_words(g, low, high);
    let (theirs_lane, same) = (g.b32(), g.pred());
    for (at, id) in ids.iter().enumerate() {
        emit!(g, "and.b32 {theirs_lane}, {id}, {};", BLOCK_THREADS - 1);
        emit!(g, "setp.eq.u32 {same}, {theirs_lane}, {tid};");
        correction.load(g, &format!("{smem}+{}", SMEM_CORRECTIONS + 16 * at as u32));
        own.add(g, &format!("@{same} "), "sub", correction);
    }
    let (before, to, whole) = row.scan(g, own);
    for sum in [before, to, whole] {
        sum.settle(g);
    }
    // the point, (u S) >> 64
    let (word, part) = (g.b64(), g.b64());
    emit!(g, "shl.b64 {part}, {}, {LOW_BITS};", whole.high);
    emit!(g, "or.b64 {word}, {}, {part};", whole.low);
    emit!(g, "shr.u64 {part}, {}, {};", whole.high, 64 - LOW_BITS);
    let draw = counter_draw(g, seed, position, SPECULATIVE_PURPOSE_RESIDUAL);
    let (low, high) = product_and_high(g, (draw, part), (draw, word));
    let point = Wide::new(g);
    point.of_words(g, low, high);
    // the lane whose span holds it
    let (holds, early) = (g.pred(), g.pred());
    point.less(g, holds, to);
    point.less(g, early, before);
    emit!(g, "not.pred {early}, {early};");
    emit!(g, "and.pred {holds}, {holds}, {early};");
    point.add(g, "", "sub", before);
    point.settle(g);
    emit!(g, "@{holds} st.shared.u32 [{smem}+{SMEM_LANE}], {tid};");
    point.store(g, &format!("@{holds} "), &format!("{smem}+{SMEM_POINT}"));
    g.line("bar.sync 0;");
    let drawn_lane = g.b32();
    emit!(g, "ld.shared.u32 {drawn_lane}, [{smem}+{SMEM_LANE}];");
    point.load(g, &format!("{smem}+{SMEM_POINT}"));

    // that lane's elements, a run of `share` a thread in order
    let (share, start) = (g.b32(), g.b32());
    let places = BLOCK_THREADS * BLOCK_THREADS;
    emit!(g, "add.u32 {share}, {width}, {};", places - 1);
    emit!(g, "div.u32 {share}, {share}, {places};");
    emit!(g, "mul.lo.u32 {start}, {tid}, {share};");
    emit!(g, "mul.lo.u32 {start}, {start}, {BLOCK_THREADS};");
    emit!(g, "add.u32 {start}, {start}, {drawn_lane};");
    let residual = Wide::new(g);
    let run = |g: &mut Gen,
               stem: &str,
               body: &mut dyn FnMut(&mut Gen, Reg, &str)|
     -> Result<(), EmitError> {
        let (index, left, past, at) = (g.b32(), g.b32(), g.pred(), g.b64());
        let (turn, done) = (g.label_name(stem), g.label_name(stem));
        emit!(g, "mov.b32 {index}, {start};");
        emit!(g, "mov.b32 {left}, {share};");
        g.place(&turn)?;
        emit!(g, "setp.ge.u32 {past}, {index}, {width};");
        emit!(g, "@{past} bra {done};");
        emit!(g, "setp.eq.u32 {past}, {left}, 0;");
        emit!(g, "@{past} bra {done};");
        emit!(g, "mad.wide.u32 {at}, {index}, 4, {row_at};");
        emit!(g, "ld.global.f32 {value}, [{at}];");
        row.weight_inside(g, &weight, value, index);
        emit!(g, "cvt.u64.u32 {wanted}, {};", weight.w);
        emit!(g, "mul.lo.u64 {low}, {wanted}, {drafter_sum};");
        emit!(g, "mul.hi.u64 {high}, {wanted}, {drafter_sum};");
        residual.of_words(g, low, high);
        for (at, id) in ids.iter().enumerate() {
            emit!(g, "setp.eq.u32 {same}, {id}, {index};");
            correction.load(g, &format!("{smem}+{}", SMEM_CORRECTIONS + 16 * at as u32));
            residual.add(g, &format!("@{same} "), "sub", correction);
        }
        body(g, index, &done);
        emit!(g, "add.u32 {index}, {index}, {BLOCK_THREADS};");
        emit!(g, "sub.u32 {left}, {left}, 1;");
        emit!(g, "bra {turn};");
        g.place(&done)
    };
    own.zero(g);
    run(g, "share", &mut |g, _, _| own.add(g, "", "add", residual))?;
    let (before, to, _) = row.scan(g, own);
    before.settle(g);
    to.settle(g);
    point.less(g, holds, to);
    point.less(g, early, before);
    emit!(g, "not.pred {early}, {early};");
    emit!(g, "and.pred {holds}, {holds}, {early};");
    let walked = g.label_name("walked");
    emit!(g, "@!{holds} bra {walked};");
    // the first of its run at which the running residual passes the point
    let passed = g.pred();
    run(g, "walk", &mut |g, index, done| {
        before.add(g, "", "add", residual);
        before.settle(g);
        point.less(g, passed, before);
        emit!(
            g,
            "@{passed} st.shared.u32 [{smem}+{SMEM_ANSWER}], {index};"
        );
        emit!(g, "@{passed} bra {done};");
    })?;
    g.place(&walked)?;
    g.line("bar.sync 0;");
    let token = g.b32();
    emit!(g, "ld.shared.u32 {token}, [{smem}+{SMEM_ANSWER}];");
    emit!(g, "mov.u32 {verdict}, {SPECULATIVE_RESIDUAL};");
    emit!(
        g,
        "@{first} st.global.v4.u32 [{out_at}], {{{token}, {verdict}, {candidates}, {zero}}};"
    );
    g.line("ret;");
    kernel.finish()
}
