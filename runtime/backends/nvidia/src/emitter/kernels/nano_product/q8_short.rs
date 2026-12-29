// =============================================================================
// File: q8_short.rs
// Description: Exact Nano greedy records from a four-bit screen and original Q8_0 scores.
// Example: let kernel = screen(Target::Sm121a, 4)?;
// =============================================================================

//! The short codes only decide which original rows a pass can skip (ADR-0050).
//! One warp reads eight output rows for up to six readouts. Each readout then
//! scores its leader in the target order and keeps every row whose upper bound
//! can still reach it. No list has a cut-off. Each block can visit all its rows.
//!
//! The prepared copy holds the nibbles by column, the original binary16 scales,
//! one upper bound a row (negative for a masked token) and a nonfinite flag.
//! Scratch holds the short scores, partial winners, leaders, readout lengths and
//! partial counts. Once the leaders are known, the partial winners can be reused.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, Target};
use RegClass::{B16, B32, B64, F32, Pred};

mod prepare;
mod search;
pub(crate) use prepare::{bounds, pack};
pub(crate) use search::{finish, refine, score_first, screen};

pub(crate) const WIDTH: usize = 3_072;
pub(crate) const ROWS: usize = 262_144;
pub(crate) const MOST: usize = 6;
/// Each block screens eight independent tiles, one per warp.
pub(crate) const WARPS: usize = 8;
pub(crate) const THREADS: usize = 32 * WARPS;
pub(crate) const TILE: usize = 8;
pub(crate) const GROUPS: usize = ROWS / THREADS;
pub(crate) const TILES: usize = ROWS / TILE;
const BLOCKS: usize = WIDTH / 32;
pub(crate) const STRIDE: usize = BLOCKS * 34;
const SCALES: usize = ROWS * WIDTH / 2;
pub(crate) const BOUNDS: usize = SCALES + ROWS * BLOCKS * 2;
pub(crate) const FLAG: usize = BOUNDS + 4 * ROWS;
const PARTS: usize = ROWS * 4 * MOST;
const LEADERS: usize = PARTS + TILES * 8 * MOST;
const LENGTHS: usize = LEADERS + 8 * MOST;
const COUNTS: usize = LENGTHS + 4 * MOST;
pub(crate) const WORK: [usize; 2] = [FLAG + 4, COUNTS + 4 * GROUPS * MOST];
const _: () = assert!(ROWS.is_multiple_of(THREADS * TILE) && WIDTH.is_multiple_of(THREADS));
const NINF: &str = "0fFF800000";

fn program(target: Target, name: &str, args: &[&str]) -> Result<KernelBuilder, EmitError> {
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([THREADS as u32, 1, 1])?;
    for &arg in args {
        k.param(arg, ArgKind::Ptr)?;
    }
    Ok(k)
}

fn regs<const N: usize>(k: &mut KernelBuilder, class: RegClass) -> [Reg; N] {
    std::array::from_fn(|_| k.reg(class))
}

#[derive(Clone, Copy)]
struct Place {
    block: Reg,
    thread: Reg,
    warp: Reg,
    lane: Reg,
    first: Reg,
}

impl Place {
    fn new(k: &mut KernelBuilder) -> Self {
        let [block, thread, warp, lane] = regs(k, B32);
        let first = k.reg(Pred);
        k.line(format!("mov.u32 {block}, %ctaid.x;"));
        k.line(format!("mov.u32 {thread}, %tid.x;"));
        k.line(format!("shr.u32 {warp}, {thread}, 5;"));
        k.line(format!("and.b32 {lane}, {thread}, 31;"));
        k.line(format!("setp.eq.u32 {first}, {lane}, 0;"));
        Self {
            block,
            thread,
            warp,
            lane,
            first,
        }
    }

    fn tile(self, k: &mut KernelBuilder) -> Reg {
        let tile = k.reg(B32);
        let Self { block, warp, .. } = self;
        k.line(format!("mad.lo.u32 {tile}, {block}, {WARPS}, {warp};"));
        tile
    }
}

/// Byte address of the item in the array that starts at offset from base.
fn at(k: &mut KernelBuilder, base: Reg, offset: usize, index: Reg, stride: usize) -> Reg {
    let addr = k.reg(B64);
    k.line(format!("mad.wide.u32 {addr}, {index}, {stride}, {base};"));
    if offset != 0 {
        k.line(format!("add.u64 {addr}, {addr}, {offset};"));
    }
    addr
}

fn shuffle(k: &mut KernelBuilder, dst: Reg, src: Reg, distance: usize) {
    k.line(format!(
        "shfl.sync.bfly.b32 {dst}, {src}, {distance}, 0x1f, 0xffffffff;"
    ));
}

fn sum_warp(k: &mut KernelBuilder, value: Reg, op: &str) {
    let next = k.reg(B32);
    for d in [16, 8, 4, 2, 1] {
        shuffle(k, next, value, d);
        k.line(format!("add.{op} {value}, {value}, {next};"));
    }
}

/// A value and its original index. Never let packing or the order of the
/// reductions change which signed zero wins or admit a NaN.
#[derive(Clone, Copy)]
struct Best {
    id: Reg,
    value: Reg,
}

impl Best {
    fn empty(k: &mut KernelBuilder) -> Self {
        let id = k.reg(B32);
        let value = k.reg(F32);
        k.line(format!("mov.b32 {id}, 0xffffffff;"));
        k.line(format!("mov.b32 {value}, {NINF};"));
        Self { id, value }
    }

    fn load(k: &mut KernelBuilder, addr: Reg, offset: usize) -> Self {
        let id = k.reg(B32);
        let value = k.reg(F32);
        k.line(format!(
            "ld.global.v2.b32 {{{id}, {value}}}, [{addr}+{offset}];"
        ));
        Self { id, value }
    }

    fn store(self, k: &mut KernelBuilder, addr: Reg, pred: Reg) {
        let Self { id, value } = self;
        k.line(format!(
            "@{pred} st.global.v2.b32 [{addr}], {{{id}, {value}}};"
        ));
    }

    fn consider(self, k: &mut KernelBuilder, other: Self) {
        let [take, equal] = regs(k, Pred);
        let Self { id, value } = self;
        let Self {
            id: next,
            value: score,
        } = other;
        k.line(format!("setp.gt.f32 {take}, {score}, {value};"));
        k.line(format!("setp.eq.f32 {equal}, {score}, {value};"));
        k.line(format!("setp.lt.and.u32 {equal}, {next}, {id}, {equal};"));
        k.line(format!("or.pred {take}, {take}, {equal};"));
        k.line(format!("@{take} mov.b32 {value}, {score};"));
        k.line(format!("@{take} mov.b32 {id}, {next};"));
    }

    fn across_warp(self, k: &mut KernelBuilder) {
        let other = Self {
            id: k.reg(B32),
            value: k.reg(F32),
        };
        for d in [16, 8, 4, 2, 1] {
            shuffle(k, other.id, self.id, d);
            shuffle(k, other.value, self.value, d);
            self.consider(k, other);
        }
    }

    /// The caller also folds a sum (norm or count). Its warp partials are
    /// already written. The same barrier publishes both arrays.
    fn across_block(self, k: &mut KernelBuilder, loc: Place, shared: Reg) -> Self {
        self.across_warp(k);
        let dst = at(k, shared, 0, loc.warp, 8);
        let Self { id, value } = self;
        let Place { first, thread, .. } = loc;
        k.line(format!(
            "@{first} st.shared.v2.b32 [{dst}], {{{id}, {value}}};"
        ));
        k.line("bar.sync 0;");
        let src = at(k, shared, 0, thread, 8);
        let take = k.reg(Pred);
        let best = Self::empty(k);
        let Self { id, value } = best;
        k.line(format!("setp.lt.u32 {take}, {thread}, {WARPS};"));
        k.line(format!(
            "@{take} ld.shared.v2.b32 {{{id}, {value}}}, [{src}];"
        ));
        best.across_warp(k);
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_quant::short_codes::leader::{ABSOLUTE, LIMIT, RELATIVE};

    #[test]
    fn the_screen_covers_the_vocab_and_reuses_space_only_after_the_leader() {
        assert_eq!(STRIDE * ROWS, 855_638_016);
        assert_eq!(WORK[0], ROWS * (WIDTH / 2 + BLOCKS * 2 + 4) + 4);
        assert_eq!(WORK[1], MOST * (ROWS * 4 + TILES * 8 + 8 + 4 + 4 * GROUPS));
        assert!(ROWS.is_multiple_of(TILE * WARPS));
        assert!(GROUPS.is_multiple_of(THREADS));
        assert!(TILES.is_multiple_of(THREADS * 4));
        assert!(BLOCKS.is_multiple_of(8));
    }

    #[test]
    fn the_complete_search_emits_without_flush_or_spill_for_every_width() {
        let target = Target::Sm121a;
        let mut kernels = vec![
            (pack(target).unwrap(), 2),
            (bounds(target).unwrap(), 2),
            (score_first(target).unwrap(), 4),
            (refine(target).unwrap(), 4),
            (finish(target).unwrap(), 2),
        ];
        for rows in 1..=MOST {
            kernels.push((screen(target, rows).unwrap(), 3));
        }
        assert!(screen(target, 0).is_err());
        assert!(screen(target, MOST + 1).is_err());
        for (ptx, arity) in kernels {
            assert_eq!(ptx.descriptor.args.len(), arity);
            assert_eq!(
                ptx.descriptor.bounds.exact_block,
                Some([THREADS as u32, 1, 1])
            );
            assert_eq!(ptx.descriptor.bounds.max_local_bytes, 0);
            let text = ptx.image.text();
            assert!(!text.contains(".ftz"));
            assert!(!text.contains(".approx"));
        }
        let literal = |v: f32| format!("0f{:08X}", v.to_bits());
        let bound = bounds(target).unwrap();
        assert!(bound.image.text().contains(&literal(RELATIVE)));
        let check = refine(target).unwrap();
        for v in [ABSOLUTE, LIMIT] {
            assert!(check.image.text().contains(&literal(v)));
        }
    }
}
