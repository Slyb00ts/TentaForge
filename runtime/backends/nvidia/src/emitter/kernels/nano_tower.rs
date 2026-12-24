// =============================================================================
// File: nano_tower.rs
// Description: NemoChonk Nano's vision tower between its products on NVIDIA where no product ends in what follows it: the
//              RMS norm over the residual stream, the attention's rows, the merge of two by two patches inside a channel,
//              the projection's GELU, and the image rows' way into a seat's region and out of it.
// Example: let kernel = nano_tower::write(Target::Sm121a, TowerStep::Gelu, TowerRows::Panels, TowerRows::Panels)?;
// =============================================================================

//! **A product answers FP32 sums.** Over panels ([`super::pair_product`]) and over the exact rows they are one line a row.
//! Over FP16 a row enters as two lines behind one another, `[row][part][columns]`, tokens of their own to the program, and
//! whoever reads the sums joins them: `sum = first + second / 2048` in one `fma`. The residual stream is FP32.
//!
//! **Every kernel has the same lanes.** A warp owns 256 columns of a row, eight blocks of 32, and a lane eight values: the
//! columns `4 t` to `4 t + 3` of either half of its block. A row of codes needs its whole block in one warp to scale it.

use super::elementwise::emit_exp;
use super::pair_product::{
    PANEL_CODES, PANEL_PATCHES, STAGE, VALUES_STAGE, block_code, block_scales,
};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Warps of a block and columns of a warp.
const WARPS: u32 = 8;
const WARP_COLUMNS: u32 = 256;
/// The columns of the residual stream, one block's. Its norm meets in shared memory, so no warp may be left out.
pub const TOWER_HIDDEN: u32 = WARPS * WARP_COLUMNS;
/// The channels of a head.
pub const TOWER_HEAD: u32 = 128;
/// Rows of a block of the region pool.
const REGION: u32 = 16;
/// How a product reads a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TowerRows {
    /// FP32, for the exact products.
    Exact,
    /// Two lines of FP16: the values, and 2048 times what their rounding left.
    Halves,
    /// Panels of 16-bit codes, scaled by blocks of 32, as [`super::pair_product`] reads them.
    Panels,
}

impl TowerRows {
    /// Lines of sums that a product answers a row with.
    #[must_use]
    pub const fn parts(self) -> u32 {
        match self {
            Self::Exact | Self::Panels => 1,
            Self::Halves => 2,
        }
    }

    /// Bytes of `rows` of `columns` as a product reads them.
    #[must_use]
    pub const fn bytes(self, rows: usize, columns: usize) -> usize {
        match self {
            Self::Exact | Self::Halves => 4 * rows * columns,
            Self::Panels => {
                rows.div_ceil(PANEL_PATCHES as usize)
                    * columns.div_ceil(STAGE as usize)
                    * VALUES_STAGE as usize
            }
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Halves => "halves",
            Self::Panels => "panels",
        }
    }
}

/// What [`norm`] does to the stream before it normalises it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TowerUpdate {
    /// Nothing.
    None,
    /// The sums are what is normalised, and the answer is the stream: the patches begin it.
    First,
}

/// What [`write`] makes a row of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TowerStep {
    /// The attention's FP32 rows.
    Carry,
    /// Sums, as they are.
    Join,
    /// Sums, through the tanh GELU.
    Gelu,
    /// The normalised rows of the four patches of a merged cell, inside each channel: value `4 c + l` is channel `c` of
    /// patch `l`, the patches in reading order.
    Merge,
}

/// The launch of a kernel here over `rows` rows of `columns`.
#[must_use]
pub fn tower_grid(rows: u32, columns: u32) -> Option<LaunchConfig> {
    ((1..=65_535).contains(&rows) && columns > 0 && columns.is_multiple_of(WARP_COLUMNS)).then_some(
        LaunchConfig {
            grid: [columns.div_ceil(WARP_COLUMNS * WARPS), rows, 1],
            block: [32, WARPS, 1],
            dynamic_shared_bytes: 0,
        },
    )
}

/// A lane's eight values: the columns from `column` and from `column + 16`.
type Eight = [Reg; 8];

fn eight(k: &mut KernelBuilder) -> Eight {
    std::array::from_fn(|_| k.reg(RegClass::F32))
}

fn list(regs: &[Reg]) -> String {
    let names: Vec<String> = regs.iter().map(ToString::to_string).collect();
    names.join(", ")
}

/// Where a lane stands.
struct Lane {
    /// The lane of its block of 32 columns.
    turn: Reg,
    warp: Reg,
    lane: Reg,
    row: Reg,
    /// The first of its columns.
    column: Reg,
    columns: Reg,
}

impl Lane {
    /// Leaves the kernel where the warp lies behind the row, unless `whole` says that none does.
    fn read(k: &mut KernelBuilder, columns: Reg, whole: bool) -> Self {
        let [lane, warp, row, column, turn, tmp] = [0; 6].map(|_| k.reg(RegClass::B32));
        k.line(format!("mov.u32 {lane}, %tid.x;"));
        k.line(format!("mov.u32 {warp}, %tid.y;"));
        k.line(format!("mov.u32 {row}, %ctaid.y;"));
        k.line(format!("mov.u32 {column}, %ctaid.x;"));
        k.line(format!("mad.lo.u32 {column}, {column}, {WARPS}, {warp};"));
        k.line(format!("mul.lo.u32 {column}, {column}, {WARP_COLUMNS};"));
        if !whole {
            let past = k.reg(RegClass::Pred);
            k.line(format!("setp.ge.u32 {past}, {column}, {columns};"));
            k.line(format!("@{past} ret;"));
        }
        k.line(format!("shr.u32 {tmp}, {lane}, 2;"));
        k.line(format!("mad.lo.u32 {column}, {tmp}, 32, {column};"));
        k.line(format!("and.b32 {turn}, {lane}, 3;"));
        k.line(format!("mad.lo.u32 {column}, {turn}, 4, {column};"));
        Self {
            turn,
            warp,
            lane,
            row,
            column,
            columns,
        }
    }

    /// The address of the lane's first value of `bytes` in line `line` of rows of `columns` at `base`.
    fn at(&self, k: &mut KernelBuilder, base: Reg, line: Reg, bytes: u32) -> Reg {
        let (at, tmp) = (k.reg(RegClass::B64), k.reg(RegClass::B32));
        k.line(format!("mul.lo.u32 {tmp}, {}, {bytes};", self.columns));
        k.line(format!("mad.wide.u32 {at}, {line}, {tmp}, {base};"));
        k.line(format!(
            "mad.wide.u32 {at}, {}, {bytes}, {at};",
            self.column
        ));
        at
    }

    /// The lane's values of the FP32 line `line` at `base`.
    fn load(&self, k: &mut KernelBuilder, base: Reg, line: Reg) -> Eight {
        let at = self.at(k, base, line, 4);
        let own = eight(k);
        for (half, four) in own.as_chunks::<4>().0.iter().enumerate() {
            k.line(format!(
                "ld.global.v4.f32 {{{}}}, [{at}+{}];",
                list(four),
                64 * half
            ));
        }
        own
    }

    /// The lane's sums of the row of a product over `rows`, joined.
    fn sums(&self, k: &mut KernelBuilder, base: Reg, rows: TowerRows) -> Eight {
        let line = k.reg(RegClass::B32);
        k.line(format!(
            "mul.lo.u32 {line}, {}, {};",
            self.row,
            rows.parts()
        ));
        let first = self.load(k, base, line);
        if rows.parts() == 1 {
            return first;
        }
        k.line(format!("add.u32 {line}, {line}, 1;"));
        let second = self.load(k, base, line);
        for (first, second) in first.iter().zip(second) {
            // 1 / 2048
            k.line(format!(
                "fma.rn.f32 {first}, {second}, 0f3a000000, {first};"
            ));
        }
        first
    }

    /// The lane's values into line `line` of FP32 or FP16 rows at `base`.
    fn store(&self, k: &mut KernelBuilder, base: Reg, line: Reg, values: &[Reg; 8]) {
        let (bytes, name) = match values[0].class() {
            RegClass::B16 => (2, "b16"),
            _ => (4, "f32"),
        };
        let at = self.at(k, base, line, bytes);
        for (half, four) in values.as_chunks::<4>().0.iter().enumerate() {
            let behind = 16 * bytes as usize * half;
            k.line(format!(
                "st.global.v4.{name} [{at}+{behind}], {{{}}};",
                list(four)
            ));
        }
    }

    /// The lane's values as the products over `rows` read them, into row `row` at `base`.
    fn put(&self, k: &mut KernelBuilder, base: Reg, rows: TowerRows, values: Eight) {
        if rows == TowerRows::Exact {
            return self.store(k, base, self.row, &values);
        }
        if rows == TowerRows::Panels {
            return self.codes(k, base, values);
        }
        let line = k.reg(RegClass::B32);
        k.line(format!("shl.b32 {line}, {}, 1;", self.row));
        let near = values.map(|value| half(k, value));
        self.store(k, base, line, &near);
        let left = std::array::from_fn(|i| {
            let left = k.reg(RegClass::F32);
            k.line(format!("cvt.f32.f16 {left}, {};", near[i]));
            k.line(format!("sub.rn.f32 {left}, {}, {left};", values[i]));
            k.line(format!("mul.rn.f32 {left}, {left}, 0f45000000;"));
            half(k, left)
        });
        k.line(format!("add.u32 {line}, {line}, 1;"));
        self.store(k, base, line, &left);
    }

    /// The lane's codes of its row in a panel, as [`super::pair_product`] defines them.
    fn codes(&self, k: &mut KernelBuilder, base: Reg, values: Eight) {
        let [most, other] = [0; 2].map(|_| k.reg(RegClass::F32));
        let [bits, theirs, tmp] = [0; 3].map(|_| k.reg(RegClass::B32));
        let p = k.reg(RegClass::Pred);
        k.line(format!("abs.f32 {most}, {};", values[0]));
        for value in &values[1..] {
            k.line(format!("abs.f32 {other}, {value};"));
            k.line(format!("max.NaN.f32 {most}, {most}, {other};"));
        }
        for step in [1, 2] {
            k.line(format!("mov.b32 {bits}, {most};"));
            k.line(format!(
                "shfl.sync.bfly.b32 {theirs}, {bits}, {step}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("mov.b32 {other}, {theirs};"));
            k.line(format!("max.NaN.f32 {most}, {most}, {other};"));
        }
        let [scale, by] = block_scales(k, most);
        let codes = values.map(|value| block_code(k, value, by));
        // the row's panel, the column's stage in it, the row's lines in that and the block's piece of them
        let [stages, stage, within, block, first, second] = [0; 6].map(|_| k.reg(RegClass::B32));
        let to = k.reg(RegClass::B64);
        k.line(format!(
            "shr.u32 {stages}, {}, {};",
            self.columns,
            STAGE.ilog2()
        ));
        k.line(format!(
            "shr.u32 {tmp}, {}, {};",
            self.row,
            PANEL_PATCHES.ilog2()
        ));
        k.line(format!(
            "shr.u32 {stage}, {}, {};",
            self.column,
            STAGE.ilog2()
        ));
        k.line(format!("mad.lo.u32 {stage}, {tmp}, {stages}, {stage};"));
        k.line(format!(
            "mad.wide.u32 {to}, {stage}, {VALUES_STAGE}, {base};"
        ));
        k.line(format!(
            "and.b32 {within}, {}, {};",
            self.row,
            PANEL_PATCHES - 1
        ));
        k.line(format!("bfe.u32 {block}, {}, 5, 1;", self.column));
        k.line(format!("and.b32 {tmp}, {within}, 3;"));
        k.line(format!("shl.b32 {first}, {block}, 1;"));
        k.line(format!("xor.b32 {first}, {first}, {tmp};"));
        k.line(format!("xor.b32 {second}, {first}, 1;"));
        k.line(format!("mul.lo.u32 {tmp}, {}, 4;", self.turn));
        k.line(format!("mad.lo.u32 {tmp}, {within}, {}, {tmp};", 2 * STAGE));
        for (i, piece) in [(0, first), (2, second)] {
            let at = k.reg(RegClass::B64);
            k.line(format!("mad.lo.u32 {piece}, {piece}, 16, {tmp};"));
            k.line(format!("mad.wide.u32 {at}, {piece}, 1, {to};"));
            for (part, own, pick) in [(0, 1, 0x51), (STAGE, 0, 0x40)] {
                let [near, far, word] = [0; 3].map(|_| k.reg(RegClass::B32));
                for (word, i) in [(near, i), (far, i + 1)] {
                    k.line(format!(
                        "prmt.b32 {word}, {}, {}, 0x{pick:x};",
                        codes[i][own],
                        codes[i + 4][own]
                    ));
                }
                k.line(format!("prmt.b32 {word}, {near}, {far}, 0x5410;"));
                k.line(format!("st.global.b32 [{at}+{part}], {word};"));
            }
        }
        k.line(format!("setp.eq.u32 {p}, {}, 0;", self.turn));
        k.line(format!("mad.lo.u32 {block}, {within}, 2, {block};"));
        k.line(format!("mad.wide.u32 {to}, {block}, 4, {to};"));
        k.line(format!("@{p} st.global.f32 [{to}+{PANEL_CODES}], {scale};"));
    }
}

fn half(k: &mut KernelBuilder, value: Reg) -> Reg {
    let own = k.reg(RegClass::B16);
    k.line(format!("cvt.rn.f16.f32 {own}, {value};"));
    own
}

/// A kernel of the lanes above with `pointers` and then `words` bound, `body` its text.
fn kernel(
    target: Target,
    name: &str,
    [pointers, words]: [&[&str]; 2],
    body: impl FnOnce(&mut KernelBuilder, &[Reg], &[Reg]),
) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([32, WARPS, 1])?;
    for name in pointers {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in words {
        k.param(name, ArgKind::U32)?;
    }
    let mut read = |names: &[&str]| -> Result<Vec<Reg>, EmitError> {
        names.iter().map(|name| k.ld_param(name)).collect()
    };
    let (pointers, words) = (read(pointers)?, read(words)?);
    body(&mut k, &pointers, &words);
    k.line("ret;");
    k.finish()
}

/// **The norm of the stream**, `x / sqrt(mean(x * x) + epsilon) * gain`, into rows for `into`, or as `update` says of
/// `from`'s sums. Bind `stream` (for [`TowerUpdate::First`] the answer, and `out` is not bound),
/// `sums` (not bound for [`TowerUpdate::None`]), `gain`, `out`, then the epsilon's bits. The launch is [`tower_grid`]'s
/// over [`TOWER_HIDDEN`] columns.
/// # Errors
/// Invalid PTX.
pub fn norm(
    target: Target,
    update: TowerUpdate,
    from: TowerRows,
    into: TowerRows,
) -> Result<PtxKernel, EmitError> {
    let pointers: &[&str] = match update {
        TowerUpdate::None => &["stream", "gain", "out"],
        TowerUpdate::First => &["stream", "sums", "gain"],
    };
    let name = match update {
        TowerUpdate::None => format!("nano_tower_norm_{}", into.name()),
        TowerUpdate::First => format!("nano_tower_norm_first_{}", from.name()),
    };
    kernel(
        target,
        &name,
        [pointers, &["epsilon"]],
        |k, pointers, words| {
            k.shared(4 * WARPS, 0);
            let columns = k.reg(RegClass::B32);
            k.line(format!("mov.u32 {columns}, {TOWER_HIDDEN};"));
            let own = Lane::read(k, columns, true);
            let stream = pointers[0];
            let values = match update {
                TowerUpdate::None => own.load(k, stream, own.row),
                TowerUpdate::First => own.sums(k, pointers[1], from),
            };
            let inverse = inverse_rms(k, &own, values, words[0]);
            let zero = k.reg(RegClass::B32);
            k.line(format!("mov.u32 {zero}, 0;"));
            let gain = pointers[usize::from(update != TowerUpdate::None) + 1];
            let gains = own.load(k, gain, zero);
            for (value, gain) in values.iter().zip(gains) {
                k.line(format!("mul.rn.f32 {value}, {value}, {inverse};"));
                k.line(format!("mul.rn.f32 {value}, {value}, {gain};"));
            }
            match update {
                TowerUpdate::First => own.store(k, stream, own.row, &values),
                _ => own.put(k, pointers[pointers.len() - 1], into, values),
            }
        },
    )
}

/// `1 / sqrt(mean(x * x) + epsilon)` over the block's row: a lane's squares in order, the lanes in pairs, the warps in
/// order.
fn inverse_rms(k: &mut KernelBuilder, own: &Lane, values: Eight, epsilon: Reg) -> Reg {
    let [total, other, inverse] = [0; 3].map(|_| k.reg(RegClass::F32));
    let [bits, theirs, slot] = [0; 3].map(|_| k.reg(RegClass::B32));
    let p = k.reg(RegClass::Pred);
    k.line(format!("mul.rn.f32 {total}, {}, {};", values[0], values[0]));
    for value in &values[1..] {
        k.line(format!("fma.rn.f32 {total}, {value}, {value}, {total};"));
    }
    for step in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b32 {bits}, {total};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {theirs}, {bits}, {step}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {other}, {theirs};"));
        k.line(format!("add.rn.f32 {total}, {total}, {other};"));
    }
    let [base, at] = [0; 2].map(|_| k.reg(RegClass::B64));
    k.line(format!("mov.u64 {base}, smem;"));
    k.line(format!("mul.lo.u32 {slot}, {}, 4;", own.warp));
    k.line(format!("mad.wide.u32 {at}, {slot}, 1, {base};"));
    k.line(format!("setp.eq.u32 {p}, {}, 0;", own.lane));
    k.line(format!("@{p} st.shared.f32 [{at}], {total};"));
    k.line("bar.sync 0;");
    k.line(format!("ld.shared.f32 {total}, [{base}];"));
    for warp in 1..WARPS {
        k.line(format!("ld.shared.f32 {other}, [{base}+{}];", 4 * warp));
        k.line(format!("add.rn.f32 {total}, {total}, {other};"));
    }
    let least = k.reg(RegClass::F32);
    k.line(format!("mov.b32 {least}, {epsilon};"));
    // the columns are a power of two, so their inverse is exact
    let mean = (1.0 / TOWER_HIDDEN as f32).to_bits();
    k.line(format!(
        "fma.rn.f32 {inverse}, {total}, 0f{mean:08x}, {least};"
    ));
    k.line(format!("sqrt.rn.f32 {inverse}, {inverse};"));
    k.line(format!("div.rn.f32 {inverse}, 0f3f800000, {inverse};"));
    inverse
}

/// **Rows for the products over `into`** out of what `step` names, `from` the rows of the products whose sums it reads.
/// Bind the sums, `out`, then the columns of a row written; for [`TowerStep::Merge`] also the cells across. The launch is [`tower_grid`]'s over the rows written.
/// # Errors
/// Invalid PTX.
pub fn write(
    target: Target,
    step: TowerStep,
    from: TowerRows,
    into: TowerRows,
) -> Result<PtxKernel, EmitError> {
    let (name, pointers, words): (_, &[&str], &[&str]) = match step {
        TowerStep::Carry => ("carry", &["rows", "out"], &["columns"]),
        TowerStep::Join => ("join", &["sums", "out"], &["columns"]),
        TowerStep::Gelu => ("gelu", &["sums", "out"], &["columns"]),
        TowerStep::Merge => ("merge", &["rows", "out"], &["columns", "across"]),
    };
    let name = match step {
        TowerStep::Carry | TowerStep::Merge => format!("nano_tower_{name}_{}", into.name()),
        _ => format!("nano_tower_{name}_{}_{}", from.name(), into.name()),
    };
    kernel(target, &name, [pointers, words], |k, pointers, words| {
        let own = Lane::read(k, words[0], false);
        let values = match step {
            TowerStep::Carry => own.load(k, pointers[0], own.row),
            TowerStep::Join => own.sums(k, pointers[0], from),
            TowerStep::Gelu => own.sums(k, pointers[0], from).map(|sum| gelu(k, sum)),
            TowerStep::Merge => merged(k, &own, pointers[0], words[1]),
        };
        own.put(k, pointers[pointers.len() - 1], into, values);
    })
}

/// `1 + exp(-x)`.
fn turned(k: &mut KernelBuilder, x: Reg) -> Reg {
    let own = k.reg(RegClass::F32);
    k.line(format!("neg.f32 {own}, {x};"));
    let power = emit_exp(k, own);
    k.line(format!("add.rn.f32 {power}, {power}, 0f3f800000;"));
    power
}

/// The tanh GELU as `x / (1 + exp(-2 u))`, `u = sqrt(2 / pi) (x + 0.044715 x^3)`, which is `x (1 + tanh u) / 2` without
/// the cancellation of its lower tail.
fn gelu(k: &mut KernelBuilder, x: Reg) -> Reg {
    let u = k.reg(RegClass::F32);
    k.line(format!("mul.rn.f32 {u}, {x}, {x};"));
    k.line(format!("fma.rn.f32 {u}, {u}, 0f3d372713, 0f3f800000;"));
    k.line(format!("mul.rn.f32 {u}, {u}, {x};"));
    let twice = (2.0 * std::f32::consts::FRAC_2_PI.sqrt()).to_bits();
    k.line(format!("mul.rn.f32 {u}, {u}, 0f{twice:08x};"));
    let below = turned(k, u);
    k.line(format!("div.rn.f32 {u}, {x}, {below};"));
    u
}

/// The lane's columns of a merged cell: channel `column / 4` of the cell's four patches, and the channel four behind it.
fn merged(k: &mut KernelBuilder, own: &Lane, rows: Reg, across: Reg) -> Eight {
    let [cell, patch, wide, tmp] = [0; 4].map(|_| k.reg(RegClass::B32));
    k.line(format!("shl.b32 {wide}, {across}, 1;"));
    k.line(format!("div.u32 {tmp}, {}, {across};", own.row));
    k.line(format!("mul.lo.u32 {cell}, {tmp}, {across};"));
    k.line(format!("sub.u32 {cell}, {}, {cell};", own.row));
    k.line(format!("mad.lo.u32 {patch}, {tmp}, {wide}, {cell};"));
    k.line(format!("shl.b32 {patch}, {patch}, 1;"));
    let values = eight(k);
    let at = k.reg(RegClass::B64);
    for below in 0..2 {
        // a patch's row is a quarter of a cell's at four bytes a value, so a cell's columns are its bytes
        k.line(format!(
            "mad.wide.u32 {at}, {patch}, {}, {rows};",
            own.columns
        ));
        k.line(format!("mad.wide.u32 {at}, {}, 1, {at};", own.column));
        for beside in 0..2 {
            let l = 2 * below + beside;
            k.line(format!("ld.global.f32 {}, [{at}];", values[l]));
            k.line(format!("ld.global.f32 {}, [{at}+16];", values[l + 4]));
            k.line(format!("mad.wide.u32 {at}, {}, 1, {at};", own.columns));
        }
        k.line(format!("add.u32 {patch}, {patch}, {wide};"));
    }
    values
}

/// Row `row` of the region whose blocks `table` names.
fn region_line(k: &mut KernelBuilder, table: Reg, row: Reg) -> Reg {
    let [line, within] = [0; 2].map(|_| k.reg(RegClass::B32));
    let at = k.reg(RegClass::B64);
    k.line(format!("shr.u32 {line}, {row}, {};", REGION.ilog2()));
    k.line(format!("mad.wide.u32 {at}, {line}, 4, {table};"));
    k.line(format!("ld.global.u32 {line}, [{at}];"));
    k.line(format!("and.b32 {within}, {row}, {};", REGION - 1));
    k.line(format!("mad.lo.u32 {line}, {line}, {REGION}, {within};"));
    line
}

/// **The image rows into a seat's region**, FP16: the last product's sums over `from`, and behind every line of cells but
/// the last the row that ends it. Bind `sums`, `ending` (one FP32 row), `pool`, `table`, then the columns of a row, the
/// cells across and the region's row that the picture begins at. The launch is [`tower_grid`]'s over the rows written,
/// the endings among them.
/// # Errors
/// Invalid PTX.
pub fn land(target: Target, from: TowerRows) -> Result<PtxKernel, EmitError> {
    let name = format!("nano_tower_land_{}", from.name());
    let pointers: &[&str] = &["sums", "ending", "pool", "table"];
    let words: &[&str] = &["columns", "across", "first"];
    kernel(target, &name, [pointers, words], |k, pointers, words| {
        let mut own = Lane::read(k, words[0], false);
        let [row, line, wide, tmp] = [0; 4].map(|_| k.reg(RegClass::B32));
        let ends = k.reg(RegClass::Pred);
        k.line(format!("add.u32 {row}, {}, {};", words[2], own.row));
        k.line(format!("add.u32 {wide}, {}, 1;", words[1]));
        k.line(format!("div.u32 {line}, {}, {wide};", own.row));
        k.line(format!("mul.lo.u32 {tmp}, {line}, {wide};"));
        k.line(format!("sub.u32 {tmp}, {}, {tmp};", own.row));
        k.line(format!("setp.eq.u32 {ends}, {tmp}, {};", words[1]));
        // as many endings lie before a cell as lines; an ending reads the cell before it, which exists
        k.line(format!("sub.u32 {}, {}, {line};", own.row, own.row));
        k.line(format!("@{ends} sub.u32 {}, {}, 1;", own.row, own.row));
        let sums = own.sums(k, pointers[0], from);
        let zero = k.reg(RegClass::B32);
        k.line(format!("mov.u32 {zero}, 0;"));
        let endings = own.load(k, pointers[1], zero);
        for (sum, ending) in sums.iter().zip(endings) {
            k.line(format!("@{ends} mov.b32 {sum}, {ending};"));
        }
        let halves = sums.map(|sum| half(k, sum));
        own.row = region_line(k, pointers[3], row);
        own.store(k, pointers[2], own.row, &halves);
    })
}

/// **Image rows out of a seat's region into the FP32 rows of a prompt's block**, exactly. Bind `pool`, `table`, `out` at
/// the first row written, then the columns of a row and the region's first row read. The launch is [`tower_grid`]'s.
/// # Errors
/// Invalid PTX.
pub fn take(target: Target) -> Result<PtxKernel, EmitError> {
    let names: [&[&str]; 2] = [&["pool", "table", "out"], &["columns", "first"]];
    kernel(target, "nano_tower_take", names, |k, pointers, words| {
        let own = Lane::read(k, words[0], false);
        let row = k.reg(RegClass::B32);
        k.line(format!("add.u32 {row}, {}, {};", words[1], own.row));
        let line = region_line(k, pointers[1], row);
        let at = own.at(k, pointers[0], line, 2);
        let values = eight(k);
        for (half, four) in values.as_chunks::<4>().0.iter().enumerate() {
            let halves: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::B16));
            k.line(format!(
                "ld.global.v4.b16 {{{}}}, [{at}+{}];",
                list(&halves),
                32 * half
            ));
            for (value, half) in four.iter().zip(halves) {
                k.line(format!("cvt.f32.f16 {value}, {half};"));
            }
        }
        own.store(k, pointers[2], own.row, &values);
    })
}

#[cfg(test)]
mod tests;
