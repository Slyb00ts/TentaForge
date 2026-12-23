// =============================================================================
// File: q8_rows.rs
// Description: One vector against `Q8_0` rows, two rows to a warp.
// Example: let kernel = q8_rows(target, Form::Matrix, false)?;
// =============================================================================

//! The one-row programs of [`super`] give a lane one column of every 32, so a warp reads a code, a scale and an activation
//! for each block of a row. A load takes an RTX 3090's load unit two cycles of a warp whatever it brings, and three of
//! them are more than the 5.4 cycles that its memory needs for the 34 bytes of a block. Here sixteen lanes share a row and
//! each owns two neighbouring columns of every 32: the same three loads serve a block of two rows.
//!
//! **Numerics.** The bits are those of the one-row program: column `c` of 32 adds the products of columns `c`, `c + 32`,
//! ... in that order, one FP32 FMA each, from zero, and the sums meet at the distances 16, 8, 4, 2 and 1.
//!
//! **Reading ahead.** A turn is four blocks. A lane holds three turns and reads each again as soon as it is added, for the
//! blocks three turns further on.
//!
//! **Bounds.** The arguments are those of the one-row program. The activations start at a multiple of 8 bytes. No shared
//! memory, no barrier.

use super::super::nano_prefill::activated;
use super::{Form, arguments, part_of_row, program_name};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{LaunchConfig, Target};

/// Warps of a workgroup. An SM holds 16 workgroups, so one warp each leaves it half empty, and four each lie unevenly over
/// the SMs where a matrix has few rows.
const WARPS: u32 = 2;
/// Rows of a warp, and columns of a lane.
const ROWS: u32 = 2;
/// Bytes and columns of a block.
const BYTES: u32 = 34;
const COLUMNS: u32 = 32;
/// Blocks of a turn, and the turns that a lane holds.
const BLOCKS: u32 = 4;
const TURNS: u32 = 3;

/// Whether matrices of so many `rows` each, in one launch, take this program: two rows of a warp share a matrix and the
/// launch is whole workgroups.
pub(super) fn takes(target: Target, ggml: u32, width: u32, rows: &[u32]) -> bool {
    matches!(target, Target::Sm86)
        && ggml == 8
        && width.is_multiple_of(BLOCKS * COLUMNS)
        && rows.iter().all(|rows| rows.is_multiple_of(ROWS))
        && rows.iter().sum::<u32>().is_multiple_of(WARPS * ROWS)
}

/// The launch over all `rows` of matrices that [`takes`] allows.
pub(super) const fn launch(rows: u32) -> LaunchConfig {
    LaunchConfig {
        grid: [rows / (WARPS * ROWS), 1, 1],
        block: [32, WARPS, 1],
        dynamic_shared_bytes: 0,
    }
}

/// The lane's share of one block: its two codes in a word, the scale and the two activations.
struct Block {
    codes: Reg,
    scale: Reg,
    inputs: [Reg; ROWS as usize],
}

/// What a lane reads from: its row, its codes in it and its activations.
struct Places {
    row: Reg,
    codes: Reg,
    input: Reg,
}

impl Places {
    /// Read the next turn and go on to the one behind it.
    fn read(&self, k: &mut KernelBuilder, turn: &[Block]) {
        for (block, i) in turn.iter().zip(0..) {
            let at = BYTES * i + 2;
            k.line(format!(
                "ld.global.u16 {}, [{}+{at}];",
                block.codes, self.codes
            ));
        }
        for (block, i) in turn.iter().zip(0..) {
            let at = BYTES * i;
            k.line(format!(
                "ld.global.b16 {}, [{}+{at}];",
                block.scale, self.row
            ));
        }
        for (block, i) in turn.iter().zip(0..) {
            let [a, b] = block.inputs;
            let at = 4 * COLUMNS * i;
            k.line(format!(
                "ld.global.v2.f32 {{{a}, {b}}}, [{}+{at}];",
                self.input
            ));
        }
        for (place, bytes) in [
            (self.row, BYTES),
            (self.codes, BYTES),
            (self.input, 4 * COLUMNS),
        ] {
            k.line(format!("add.u64 {place}, {place}, {};", BLOCKS * bytes));
        }
    }
}

/// Add a turn to the lane's two sums, a block after another.
fn add(k: &mut KernelBuilder, turn: &[Block], sums: [Reg; ROWS as usize]) {
    for block in turn {
        let scale = k.reg(RegClass::F32);
        k.line(format!("cvt.f32.f16 {scale}, {};", block.scale));
        for ((sum, input), byte) in sums.into_iter().zip(block.inputs).zip(0..) {
            let code = k.reg(RegClass::B32);
            let weight = k.reg(RegClass::F32);
            k.line(format!("bfe.s32 {code}, {}, {}, 8;", block.codes, 8 * byte));
            k.line(format!("cvt.rn.f32.s32 {weight}, {code};"));
            k.line(format!("mul.rn.f32 {weight}, {weight}, {scale};"));
            k.line(format!("fma.rn.f32 {sum}, {input}, {weight}, {sum};"));
        }
    }
}

/// The program of the matrices that [`takes`] allows.
/// # Errors
/// An activated group, or invalid PTX.
pub(super) fn q8_rows(target: Target, form: Form, activate: bool) -> Result<PtxKernel, EmitError> {
    let name = program_name(form, activate)?;
    let mut builder = KernelBuilder::new(target, &format!("{name}_pairs_8"))?;
    let k = &mut builder;
    k.exact_block([32, WARPS, 1])?;
    arguments(k, form, false)?;
    let row_start = k.ld_param("weights")?;
    let input = k.ld_param("input")?;
    let out = k.ld_param("out")?;
    let left = k.ld_param("width")?;
    let [row, share, stride, t] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let done = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mov.u32 {t}, %tid.y;"));
    k.line(format!("mad.lo.u32 {row}, {row}, {WARPS}, {t};"));
    k.line(format!("mul.lo.u32 {row}, {row}, {ROWS};"));
    if let Form::Group(parts) = form {
        // Both rows of a warp lie in one matrix, so the first one finds it.
        part_of_row(k, parts, [row_start, out, row, done])?;
    }
    let lanes = 32 / ROWS;
    k.line(format!("mov.u32 {share}, %tid.x;"));
    k.line(format!("shr.u32 {t}, {share}, {};", lanes.ilog2()));
    k.line(format!("add.u32 {row}, {row}, {t};"));
    k.line(format!("and.b32 {share}, {share}, {};", lanes - 1));
    k.line(format!("shr.u32 {left}, {left}, {};", COLUMNS.ilog2()));
    k.line(format!("mul.lo.u32 {stride}, {left}, {BYTES};"));
    k.line(format!(
        "mad.wide.u32 {row_start}, {row}, {stride}, {row_start};"
    ));
    k.line(format!("mad.wide.u32 {out}, {row}, 4, {out};"));
    k.line(format!(
        "mad.wide.u32 {input}, {share}, {}, {input};",
        4 * ROWS
    ));
    let codes = k.reg(RegClass::B64);
    k.line(format!(
        "mad.wide.u32 {codes}, {share}, {ROWS}, {row_start};"
    ));
    let places = Places {
        row: row_start,
        codes,
        input,
    };
    let sums: [Reg; ROWS as usize] = std::array::from_fn(|_| k.reg(RegClass::F32));
    for sum in sums {
        k.line(format!("mov.b32 {sum}, 0;"));
    }

    let turns: Vec<Vec<Block>> = (0..TURNS)
        .map(|_| {
            let blocks = (0..BLOCKS).map(|_| Block {
                codes: k.reg(RegClass::B32),
                scale: k.reg(RegClass::B16),
                inputs: std::array::from_fn(|_| k.reg(RegClass::F32)),
            });
            blocks.collect()
        })
        .collect();
    for (turn, i) in turns.iter().zip(0..) {
        if i > 0 {
            k.line(format!("setp.lt.u32 {done}, {left}, {};", (i + 1) * BLOCKS));
            k.line(format!("@{done} bra.uni turn_loop;"));
        }
        places.read(k, turn);
    }
    k.label("turn_loop")?;
    // A second copy of the turns could need more registers than the workgroups leave.
    k.line(".pragma \"nounroll\";");
    for (turn, i) in turns.iter().zip(0..) {
        add(k, turn, sums);
        k.line(format!("sub.u32 {left}, {left}, {BLOCKS};"));
        k.line(format!("setp.eq.u32 {done}, {left}, 0;"));
        k.line(format!("@{done} bra.uni reduce;"));
        // Nothing of the row lies behind the turns that the lane still holds.
        k.line(format!("setp.lt.u32 {done}, {left}, {};", TURNS * BLOCKS));
        k.line(format!("@{done} bra.uni read_{i};"));
        places.read(k, turn);
        k.label(&format!("read_{i}"))?;
    }
    k.line("bra.uni turn_loop;");

    // The distances 16 to 2 lie between lanes, and the last one between a lane's two sums.
    k.label("reduce")?;
    for lanes in [8, 4, 2, 1] {
        for sum in sums {
            let other = k.reg(RegClass::F32);
            k.line(format!(
                "shfl.sync.bfly.b32 {other}, {sum}, {lanes}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("add.rn.f32 {sum}, {sum}, {other};"));
        }
    }
    let [sum, last] = sums;
    k.line(format!("add.rn.f32 {sum}, {sum}, {last};"));
    if activate {
        activated(k, sum);
    }
    k.line(format!("setp.eq.u32 {done}, {share}, 0;"));
    k.line(format!("@{done} st.global.f32 [{out}], {sum};"));
    k.line("ret;");
    builder.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lane_holds_three_turns_before_it_adds_one() {
        for (form, activate) in [
            (Form::Matrix, false),
            (Form::Matrix, true),
            (Form::Group(6), false),
        ] {
            let kernel = q8_rows(Target::Sm86, form, activate).unwrap();
            let text = kernel.image.text();
            let [turn, held] = [3 * BLOCKS, TURNS].map(|n| n as usize);
            let (start, turns) = text.split_once("turn_loop:").unwrap();
            assert!(!start.contains("fma.rn.f32"));
            assert_eq!(start.matches("ld.global").count(), held * turn);
            let (turns, end) = turns.split_once("reduce:").unwrap();
            assert_eq!(turns.matches("ld.global").count(), held * turn);
            let products = held * (BLOCKS * ROWS) as usize;
            assert_eq!(turns.matches("fma.rn.f32").count(), products);
            assert!(!end.contains("ld.global"));
            assert_eq!(end.matches("shfl.sync.bfly.b32").count(), 8);
            assert_eq!(end.matches("st.global.f32").count(), 1);
        }
        assert!(q8_rows(Target::Sm86, Form::Group(2), true).is_err());
    }

    #[test]
    fn only_whole_workgroups_of_whole_pairs_share_warps() {
        let takes = |rows: &[u32]| takes(Target::Sm86, 8, 3072, rows);
        assert!(takes(&[3072]) && takes(&[6, 2]) && takes(&[2, 10, 4]));
        assert!(!takes(&[6]) && !takes(&[7, 1]) && !takes(&[4, 2]));
        for (target, ggml, width) in [
            (Target::Sm121a, 8, 3072),
            (Target::Sm89, 8, 3072),
            (Target::Sm86, 39, 3072),
            (Target::Sm86, 8, 96),
        ] {
            assert!(!super::takes(target, ggml, width, &[8]));
        }
        assert_eq!(launch(3072).grid, [768, 1, 1]);
    }
}
