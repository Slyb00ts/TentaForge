// =============================================================================
// File: expert_rows.rs
// Description: The picked MXFP4 experts of one row, four lanes to a matrix row.
// Example: let kernel = expert_rows(target, true, 4)?;
// =============================================================================

//! The one-row programs of [`super`] give a warp one matrix row. A lane then reads a scale, a code and an activation for
//! every weight, and the load units of an RTX 3090 are full at a third of what its memory delivers. Here four lanes share
//! a row, and each owns eight of every 32 columns. One word holds the eight codes, the scales lie in the words that the
//! four read anyway, and the activations serve the eight rows of the warp. A warp of 32 rows reads fewer activations
//! still, but it holds so many registers and opens so many rows that the long rows of a down projection take half as much
//! time again.
//!
//! **Numerics.** The bits are those of the one-row program: column `c` of 32 adds the products of columns `c`, `c + 32`,
//! ... in that order, one FP32 FMA each, from zero, and the sums meet at the distances 16, 8, 4, 2 and 1. A weight is its
//! E2M1 value times a power of two, which is exact, so the order of its factors does not matter.
//!
//! **Reading ahead.** A turn is 128 columns, whose four blocks take 17 words. A lane holds two turns: while it adds
//! one, the next is on its way.
//!
//! **Bounds.** The arguments, the packet and the launch are those of the grouped one-row program, but the packet starts at
//! a multiple of 16 bytes. A width is a multiple of 256 columns, and the bank starts at a word. No shared memory, no
//! barrier.

use super::super::nano_prefill::{activated, experts::minifloats};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, Target};

/// Rows of a warp, four lanes each.
pub(super) const ROWS: u32 = 8;
/// Columns, blocks and bytes of a turn.
const COLUMNS: u32 = 128;
const BLOCKS: u32 = COLUMNS / 32;
const BYTES: u32 = 17 * BLOCKS;
/// Words of a turn that a lane reads: two for each block but the last, whose codes start at a word.
const WORDS: usize = 7;

/// What a lane holds of one turn.
struct Turn {
    words: [Reg; WORDS],
    /// The lane's eight activations of each block.
    inputs: Vec<[Reg; 8]>,
}

impl Turn {
    fn new(k: &mut KernelBuilder) -> Self {
        Self {
            words: std::array::from_fn(|_| k.reg(RegClass::B32)),
            inputs: (0..BLOCKS)
                .map(|_| std::array::from_fn(|_| k.reg(RegClass::F32)))
                .collect(),
        }
    }

    /// Ask for the turn `ahead` of the pointers: the lane's codes and its activations.
    fn read(&self, k: &mut KernelBuilder, guard: &str, [w, x]: [Reg; 2], ahead: u32) {
        for (i, word) in self.words.iter().enumerate() {
            // Block `i / 2` starts at byte 17 * (i / 2), and its codes one byte later.
            let block = i as u32 / 2;
            let at = (17 * block + 1) / 4 * 4 + 4 * (i as u32 % 2) + BYTES * ahead;
            k.line(format!("{guard}ld.global.u32 {word}, [{w}+{at}];"));
        }
        for (block, input) in self.inputs.iter().enumerate() {
            for (half, four) in input.chunks(4).enumerate() {
                let at = 4 * (COLUMNS * ahead + 32 * block as u32 + 16 * half as u32);
                k.line(format!(
                    "{guard}ld.global.v4.f32 {{{}, {}, {}, {}}}, [{x}+{at}];",
                    four[0], four[1], four[2], four[3]
                ));
            }
        }
    }

    /// Add the turn to the lane's eight sums, a block after another.
    fn add(&self, k: &mut KernelBuilder, sums: &[Reg; 8]) {
        let words = &self.words;
        // The first three scales lie in the first lane's words, and the last one in the fourth lane's.
        let [low, high] = std::array::from_fn(|_| k.reg(RegClass::B32));
        let [first, second, third, end] = [words[0], words[2], words[4], words[5]];
        k.line(format!("prmt.b32 {low}, {first}, {second}, 0x0050;"));
        k.line(format!("prmt.b32 {low}, {low}, {third}, 0x0610;"));
        for (to, from, lane) in [(low, low, 0), (high, end, 3)] {
            k.line(format!(
                "shfl.sync.idx.b32 {to}, {from}, {lane}, 0x1c1f, 0xffffffff;"
            ));
        }
        for (block, inputs) in self.inputs.iter().enumerate() {
            let mut codes = words[2 * block];
            if block < 3 {
                codes = k.reg(RegClass::B32);
                k.line(format!(
                    "prmt.b32 {codes}, {}, {}, 0x{:04x};",
                    words[2 * block],
                    words[2 * block + 1],
                    0x3210 + 0x1111 * (block as u32 + 1)
                ));
            }
            // The power of two of an E8M0 exponent. Zero is the subnormal 2^-127, and the largest one makes a NaN.
            let bits = k.reg(RegClass::B32);
            match block {
                3 => k.line(format!("shr.u32 {bits}, {high}, 1;")),
                _ => k.line(format!("shl.b32 {bits}, {low}, {};", 23 - 8 * block)),
            };
            k.line(format!("and.b32 {bits}, {bits}, 0x7f800000;"));
            k.line(format!("max.u32 {bits}, {bits}, 0x00400000;"));
            let weights = minifloats(k, codes, bits);
            for ((x, weight), sum) in inputs.iter().zip(&weights).zip(sums) {
                k.line(format!("fma.rn.f32 {sum}, {x}, {weight}, {sum};"));
            }
        }
    }
}

/// The program of the picked experts of one row, in workgroups of `warps`.
/// # Errors
/// No warps, or invalid PTX.
pub(super) fn expert_rows(
    target: Target,
    activate: bool,
    warps: u32,
) -> Result<PtxKernel, EmitError> {
    let up = if activate { "_up" } else { "" };
    let mut builder = KernelBuilder::new(target, &format!("nano_experts{up}_shared_39"))?;
    let k = &mut builder;
    k.exact_block([32, warps, 1])?;
    for name in ["weights", "input", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("width", ArgKind::U32)?;
    let w = k.ld_param("weights")?;
    let x = k.ld_param("input")?;
    let y = k.ld_param("out")?;
    let left = k.ld_param("width")?;
    let [share, row, stride, t] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let more = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mov.u32 {t}, %tid.y;"));
    k.line(format!("mad.lo.u32 {row}, {row}, {warps}, {t};"));
    k.line(format!("mov.u32 {share}, %tid.x;"));
    k.line(format!("shr.u32 {t}, {share}, 2;"));
    k.line(format!("mad.lo.u32 {row}, {row}, {ROWS}, {t};"));
    k.line(format!("and.b32 {share}, {share}, 3;"));

    // The descriptor: the matrix, its input and its output line, in bytes.
    let [at, matrix] = std::array::from_fn(|_| k.reg(RegClass::B64));
    let [input, line] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {t}, %ctaid.y;"));
    k.line(format!("mad.wide.u32 {at}, {t}, 16, {x};"));
    k.line(format!("ld.global.u64 {matrix}, [{at}];"));
    k.line(format!("ld.global.v2.u32 {{{input}, {line}}}, [{at}+8];"));
    k.line(format!("add.u64 {w}, {w}, {matrix};"));
    k.line(format!("mad.wide.u32 {x}, {input}, 1, {x};"));
    k.line(format!("mad.wide.u32 {y}, {line}, 1, {y};"));

    k.line(format!("shr.u32 {left}, {left}, {};", COLUMNS.ilog2()));
    k.line(format!("mul.lo.u32 {stride}, {left}, {BYTES};"));
    k.line(format!("mad.wide.u32 {w}, {row}, {stride}, {w};"));
    // On GB10 (SM 12.1), prefetching the row's sectors into L2 ahead of reads saturates memory bandwidth.
    let fetch = matches!(target, Target::Sm121a).then(|| {
        let [last, own] = std::array::from_fn(|_| k.reg(RegClass::B32));
        let [at, next] = std::array::from_fn(|_| k.reg(RegClass::B64));
        k.line(format!("sub.u32 {last}, {stride}, 1;"));
        for chunk in 0..4_u32 {
            k.line(format!("mad.lo.u32 {own}, {share}, 32, {};", 128 * chunk));
            k.line(format!("min.u32 {own}, {own}, {last};"));
            k.line(format!("mad.wide.u32 {at}, {own}, 1, {w};"));
            k.line(format!("prefetch.global.L2 [{at}];"));
        }
        k.line(format!("mul.lo.u32 {own}, {share}, 32;"));
        k.line(format!("min.u32 {own}, {own}, {};", 2 * BYTES - 1));
        k.line(format!("mad.wide.u32 {next}, {own}, 1, {w};"));
        next
    });
    k.line(format!("mad.wide.u32 {w}, {share}, 4, {w};"));
    k.line(format!("mad.wide.u32 {x}, {share}, 16, {x};"));
    k.line(format!("mad.wide.u32 {y}, {row}, 4, {y};"));
    let sums: [Reg; 8] = std::array::from_fn(|_| k.reg(RegClass::F32));
    for sum in sums {
        k.line(format!("mov.b32 {sum}, 0;"));
    }

    let [even, odd]: [Turn; 2] = std::array::from_fn(|_| Turn::new(k));
    even.read(k, "", [w, x], 0);
    k.line(format!("shr.u32 {left}, {left}, 1;"));
    k.label("turn_loop")?;
    // A second copy of the turns could need more registers than the workgroups leave.
    k.line(".pragma \"nounroll\";");
    k.line(format!("sub.u32 {left}, {left}, 1;"));
    k.line(format!("setp.ne.u32 {more}, {left}, 0;"));
    if let Some(fetch) = fetch {
        let pf = k.reg(RegClass::Pred);
        k.line(format!("setp.ge.u32 {pf}, {left}, 3;"));
        k.line(format!("@{pf} prefetch.global.L2 [{fetch}+{}];", 6 * BYTES));
        k.line(format!("add.u64 {fetch}, {fetch}, {};", 2 * BYTES));
    }
    odd.read(k, "", [w, x], 1);
    even.add(k, &sums);
    // What lies behind the last turn belongs to the next row.
    even.read(k, &format!("@{more} "), [w, x], 2);
    odd.add(k, &sums);
    k.line(format!("add.u64 {w}, {w}, {};", 2 * BYTES));
    k.line(format!("add.u64 {x}, {x}, {};", 8 * COLUMNS));
    k.line(format!("@{more} bra.uni turn_loop;"));

    // The distances 16, 2 and 1 lie between a lane's own sums, and 8 and 4 between the lanes of a row.
    let meet = |k: &mut KernelBuilder, half: usize| {
        for i in 0..half {
            k.line(format!(
                "add.rn.f32 {0}, {0}, {1};",
                sums[i],
                sums[i + half]
            ));
        }
    };
    meet(k, 4);
    for lanes in [2, 1] {
        for sum in &sums[..4] {
            let other = k.reg(RegClass::F32);
            k.line(format!(
                "shfl.sync.bfly.b32 {other}, {sum}, {lanes}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("add.rn.f32 {sum}, {sum}, {other};"));
        }
    }
    meet(k, 2);
    meet(k, 1);
    if activate {
        activated(k, sums[0]);
    }
    k.line(format!("setp.eq.u32 {more}, {share}, 0;"));
    k.line(format!("@{more} st.global.f32 [{y}], {};", sums[0]));
    k.line("ret;");
    builder.finish()
}
