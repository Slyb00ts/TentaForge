// =============================================================================
// File: pair_product.rs
// Description: Products of a matrix of signed bytes, a scale a block of 32, with rows of 16-bit codes on the integer matrix
//              unit, a row in two signed bytes a value, both sides in panels.
// Example: let kernel = pair_product(Target::Sm86, PairTile::of(Target::Sm86), 2048, PairEnd::Sums)?;
// =============================================================================

//! **Numerics** are the decode's 16-bit activation codes, one definition for every backend. A block of 32 values has the
//! scale `d = m / 32639`, `m` its largest magnitude, and the codes `q = round(x * (32639 / m))`, kept as the signed bytes
//! of `q = 256 a + b`. With `w` the scale of the weights' block and `s` and `r` the exact sums of its codes with `a` and
//! `b`, a block enters the running sum as `sum = fma(f32(256 s + r) * d, w, sum)`, the integer rounded once. An `mma`
//! whose addend is the bits of `K = 3 * 2^22` answers the bits of the floats `K + s` and `K + r`; `fma(K + s, 256,
//! -257 K)` is `256 s - K`, a multiple of 256 and so exact, and adding `K + r` to it is the one rounding. The blocks
//! follow each other in the order of the columns from zero, so an output is a function of its row and its patch alone,
//! whatever the tile is.
//!
//! **Panels.** What a block copies at once lies together, so every request to the second cache is for a whole line of it:
//! rows a line each asked for five times as many requests, and those took longer than the products. A stage is 64
//! columns. A panel of the matrix has 128 rows and its stages one after the other, each the rows' codes, 64 bytes a row,
//! then their two FP32 scales. A panel of values has 64 patches, 128 lines (`a` and `b` of a patch are neighbours), and
//! its stages each the lines' codes and then the patches' two scales. [`pair_code`] says where a code of a stage lies:
//! an `ldmatrix` hands either side to the lanes as an `mma` takes it, its eight rows in banks of their own.
//!
//! **A patch's two bytes** are neighbouring tokens of one `mma`, so a lane holds both sums and joins them at once. What
//! becomes of a patch's sums is the product's own end ([`PairEnd`]).

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

mod ends;
pub(crate) use ends::{PLANE, PairEnd, pair_scales, scales_grid};
pub(crate) use ends::{block_code, block_scales};

/// Columns of a stage, two blocks: what one turn of the loop multiplies.
pub const STAGE: u32 = 64;
/// Rows of a panel of a matrix.
pub const PANEL_ROWS: u32 = 128;
/// Patches of a panel of values.
pub const PANEL_PATCHES: u32 = 64;
/// Bytes of the codes of a stage, of either panel. The scales lie behind them.
pub const PANEL_CODES: u32 = 128 * STAGE;
/// Bytes of a stage of a matrix panel, and of one of values.
pub const MATRIX_STAGE: u32 = PANEL_CODES + 8 * PANEL_ROWS;
pub const VALUES_STAGE: u32 = PANEL_CODES + 8 * PANEL_PATCHES;
/// Patches of one `mma`.
const PATCHES: u32 = 4;
/// `3 * 2^22` as bits, and `-257` times it.
const BIAS: u32 = 0x4b40_0000;
const UNBIAS: f32 = -257.0 * 12_582_912.0;

/// Where the code of `column` of a stage lies behind the stage's start, for row `row` of a panel of the matrix or line
/// `row` of a panel of values.
#[must_use]
pub const fn pair_code(row: usize, column: usize) -> usize {
    let (block, half, lane) = (column / 32 % 2, column / 16 % 2, column / 4 % 4);
    let piece = (2 * block + column / 2 % 2) ^ (row / 2 % 4);
    64 * row + 16 * piece + 4 * lane + 2 * (column % 2) + half
}

/// **A matrix in panels** out of whole panels of `Q8_0` rows of `columns`: each block's FP16 scale widened. `None` for
/// rows that are not whole panels of whole stages, or a scale that is not finite.
#[must_use]
pub fn matrix_panels(rows: &[u8], columns: usize) -> Option<Vec<u8>> {
    const HIGH: usize = PANEL_ROWS as usize;
    const WIDE: usize = STAGE as usize;
    let row = columns / 32 * 34;
    if columns == 0 || !columns.is_multiple_of(WIDE) || !rows.len().is_multiple_of(row * HIGH) {
        return None;
    }
    // the place of a stage's columns in the rows that share it
    let places: [[u8; WIDE]; 4] =
        std::array::from_fn(|pair| std::array::from_fn(|c| (pair_code(2 * pair, c) % 64) as u8));
    let stage = MATRIX_STAGE as usize;
    let panel = columns / WIDE * stage;
    let mut out = vec![0; rows.len() / row / HIGH * panel];
    for (at, own) in rows.chunks_exact(row).enumerate() {
        let (first, r) = (at / HIGH * panel, at % HIGH);
        let places = &places[r / 2 % 4];
        for (c, block) in own.as_chunks::<34>().0.iter().enumerate() {
            let to = &mut out[first + c / 2 * stage..][..stage];
            let scale = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            if !scale.is_finite() {
                return None;
            }
            let behind = PANEL_CODES as usize + 8 * r + 4 * (c % 2);
            to[behind..behind + 4].copy_from_slice(&scale.to_le_bytes());
            let line = &mut to[64 * r..64 * (r + 1)];
            for (&code, &place) in block[2..].iter().zip(&places[32 * (c % 2)..]) {
                line[usize::from(place)] = code;
            }
        }
    }
    Some(out)
}

/// What a block multiplies at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PairTile {
    /// Sixteens of rows a warp.
    pub high: u32,
    pub warps: u32,
    /// Panels of values.
    pub wide: u32,
    /// Stages in shared memory.
    pub depth: u32,
}

impl PairTile {
    /// The tile measured fastest on `target`: an Ampere card's blocks hold two panels of patches, a GB10's one and a
    /// stage more.
    #[must_use]
    pub const fn of(target: Target) -> Self {
        let [high, warps, wide, depth] = match target {
            Target::Sm121a => [4, 4, 1, 3],
            _ => [2, 8, 2, 2],
        };
        Self {
            high,
            warps,
            wide,
            depth,
        }
    }

    /// Panels of the matrix of a block. A block holds whole ones.
    const fn panels(self) -> u32 {
        16 * self.high * self.warps / PANEL_ROWS
    }

    /// Bytes of a stage.
    const fn stage(self) -> u32 {
        self.panels() * MATRIX_STAGE + self.wide * VALUES_STAGE
    }

    /// Shared memory of a block.
    #[must_use]
    pub const fn shared(self) -> u32 {
        self.depth * self.stage()
    }
}

/// The launch of `tile` over `[rows, patches]`. `None` for a matrix that is not whole blocks of rows.
#[must_use]
pub fn pair_grid(tile: PairTile, [rows, patches]: [u32; 2]) -> Option<LaunchConfig> {
    let own = tile.panels() * PANEL_ROWS;
    let grid = [rows / own, patches.div_ceil(tile.wide * PANEL_PATCHES), 1];
    (rows > 0 && patches > 0 && rows.is_multiple_of(own) && grid[1] <= 65_535).then_some(
        LaunchConfig {
            grid,
            block: [32, tile.warps, 1],
            dynamic_shared_bytes: tile.shared(),
        },
    )
}

/// A panel's way into shared memory: its next stage, where a stage's bytes go, and how many they are.
struct Region {
    from: Reg,
    to: u32,
    bytes: u32,
}

/// The program of matrices of `columns` that ends as `end` says. Launch [`pair_grid`] with `weights`, `input` (whole
/// blocks of panels), the pointers of the end, `rows`, `patches` and the end's words. No row past the last patch is
/// stored but codes, whose panels are whole blocks as the input's are.
/// # Errors
/// Columns that are not whole stages, a tile that is not whole panels or does not suit the end, or invalid PTX.
#[allow(clippy::too_many_lines)]
pub fn pair_product(
    target: Target,
    tile: PairTile,
    columns: u32,
    end: PairEnd,
) -> Result<PtxKernel, EmitError> {
    let PairTile {
        high,
        warps,
        wide,
        depth,
    } = tile;
    let stages = columns / STAGE;
    if !columns.is_multiple_of(STAGE)
        || stages < depth
        || depth < 2
        || tile.panels() == 0
        || !(16 * high * warps).is_multiple_of(PANEL_ROWS)
        || !end.suits(tile)
    {
        return Err(EmitError::BadOperand("pair product tile"));
    }
    let size = tile.stage();
    let mut builder = KernelBuilder::new(
        target,
        &format!(
            "nano_pairs_{}_{}_{warps}_{}_{columns}",
            end.name(),
            16 * high,
            wide * PANEL_PATCHES
        ),
    )?;
    let k = &mut builder;
    k.exact_block([32, warps, 1])?;
    k.min_ctas(1);
    k.shared(0, tile.shared());
    let [pointers, words] = end.binds();
    for name in ["weights", "input"].iter().chain(pointers) {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["rows", "patches"].iter().chain(words) {
        k.param(name, ArgKind::U32)?;
    }
    let [weights, input] = [k.ld_param("weights")?, k.ld_param("input")?];
    let [rows, patches] = [k.ld_param("rows")?, k.ld_param("patches")?];
    let word = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let [lane, warp, thread, g, t, tmp] = [0; 6].map(|_| word(k));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    k.line(format!("mad.lo.u32 {thread}, {warp}, 32, {lane};"));
    k.line(format!("shr.u32 {g}, {lane}, 2;"));
    k.line(format!("and.b32 {t}, {lane}, 3;"));

    // every thread copies sixteen bytes of each region at a time, neighbours by neighbours
    let mut regions = Vec::new();
    let mut to = 0;
    for (base, axis, panels, bytes) in [
        (weights, "x", tile.panels(), MATRIX_STAGE),
        (input, "y", wide, VALUES_STAGE),
    ] {
        for panel in 0..panels {
            let from = k.reg(RegClass::B64);
            k.line(format!("mov.u32 {tmp}, %ctaid.{axis};"));
            let half = panels / 2;
            if end == PairEnd::Gate && axis == "x" {
                // half the block's panels are of the first side, half the same columns of the second
                k.line(format!(
                    "mad.lo.u32 {tmp}, {tmp}, {half}, {};",
                    panel % half
                ));
                if panel >= half {
                    let side = word(k);
                    k.line(format!(
                        "shr.u32 {side}, {rows}, {};",
                        PANEL_ROWS.ilog2() + 1
                    ));
                    k.line(format!("add.u32 {tmp}, {tmp}, {side};"));
                }
            } else {
                k.line(format!("mad.lo.u32 {tmp}, {tmp}, {panels}, {panel};"));
            }
            k.line(format!(
                "mad.wide.u32 {from}, {tmp}, {}, {base};",
                stages * bytes
            ));
            k.line(format!("mad.wide.u32 {from}, {thread}, 16, {from};"));
            regions.push(Region { from, to, bytes });
            to += bytes;
        }
    }
    let threads = 32 * warps;
    let turn = 16 * threads;
    let own_piece = word(k);
    k.line(format!("mul.lo.u32 {own_piece}, {thread}, 16;"));
    // the threads that a region's last turn has pieces for
    let partial: Vec<Option<Reg>> = regions
        .iter()
        .map(|region| {
            let left = region.bytes % turn / 16;
            (left > 0).then(|| {
                let own = k.reg(RegClass::Pred);
                k.line(format!("setp.lt.u32 {own}, {thread}, {left};"));
                own
            })
        })
        .collect();
    let ask = |k: &mut KernelBuilder, buffer: Reg, guard: Option<Reg>| {
        let base = word(k);
        k.line(format!("add.u32 {base}, {buffer}, {own_piece};"));
        for (region, partial) in regions.iter().zip(&partial) {
            for i in 0..region.bytes.div_ceil(turn) {
                let last = (i + 1) * turn > region.bytes;
                let on = match (guard, partial.filter(|_| last)) {
                    (Some(a), Some(b)) => {
                        let both = k.reg(RegClass::Pred);
                        k.line(format!("and.pred {both}, {a}, {b};"));
                        format!("@{both} ")
                    }
                    (Some(own), None) | (None, Some(own)) => format!("@{own} "),
                    (None, None) => String::new(),
                };
                k.line(format!(
                    "{on}cp.async.cg.shared.global [{base}+{}], [{}+{}], 16;",
                    region.to + i * turn,
                    region.from,
                    i * turn
                ));
            }
            k.line(format!("add.u64 {0}, {0}, {1};", region.from, region.bytes));
        }
        k.line("cp.async.commit_group;");
    };

    // Where an `ldmatrix` of a lane reads a stage. A patch's fragment: lines 0 to 7 of its pieces 0 to 3.
    let swizzled = |k: &mut KernelBuilder, row: Reg, piece: Reg| {
        let [own, at] = [0; 2].map(|_| word(k));
        k.line(format!("bfe.u32 {own}, {row}, 1, 2;"));
        k.line(format!("xor.b32 {own}, {own}, {piece};"));
        k.line(format!("shl.b32 {at}, {row}, 6;"));
        k.line(format!("mad.lo.u32 {at}, {own}, 16, {at};"));
        at
    };
    let [row, piece] = [0; 2].map(|_| word(k));
    k.line(format!("and.b32 {row}, {lane}, 7;"));
    k.line(format!("shr.u32 {piece}, {lane}, 3;"));
    let codes_at = swizzled(k, row, piece);
    k.line(format!(
        "add.u32 {codes_at}, {codes_at}, {};",
        tile.panels() * MATRIX_STAGE
    ));
    let steps_at = word(k);
    k.line(format!(
        "mad.lo.u32 {steps_at}, {t}, 8, {};",
        tile.panels() * MATRIX_STAGE + PANEL_CODES
    ));
    // The matrix's: rows 0 to 7 and 8 to 15 of a block's first piece, then of its second.
    k.line(format!("bfe.u32 {tmp}, {lane}, 3, 1;"));
    k.line(format!("mad.lo.u32 {row}, {tmp}, 8, {row};"));
    k.line(format!("shr.u32 {piece}, {lane}, 4;"));
    let first = swizzled(k, row, piece);
    k.line(format!("add.u32 {piece}, {piece}, 2;"));
    let second = swizzled(k, row, piece);
    // the warp's own rows, which may lie in the second panel
    let warp_rows = 16 * high;
    let [panel, inside, scales_at] = [0; 3].map(|_| word(k));
    k.line(format!("mul.lo.u32 {inside}, {warp}, {warp_rows};"));
    k.line(format!(
        "shr.u32 {panel}, {inside}, {};",
        PANEL_ROWS.ilog2()
    ));
    k.line(format!("and.b32 {inside}, {inside}, {};", PANEL_ROWS - 1));
    k.line(format!("mul.lo.u32 {panel}, {panel}, {MATRIX_STAGE};"));
    k.line(format!("mad.lo.u32 {tmp}, {inside}, 64, {panel};"));
    for at in [first, second] {
        k.line(format!("add.u32 {at}, {at}, {tmp};"));
    }
    k.line(format!("add.u32 {tmp}, {inside}, {g};"));
    k.line(format!("mad.lo.u32 {scales_at}, {tmp}, 8, {panel};"));
    k.line(format!("add.u32 {scales_at}, {scales_at}, {PANEL_CODES};"));

    let sums: Vec<Vec<[Reg; 2]>> = (0..wide * PANEL_PATCHES / PATCHES)
        .map(|_| {
            (0..high)
                .map(|_| [0; 2].map(|_| k.reg(RegClass::F32)))
                .collect()
        })
        .collect();
    for sum in sums.iter().flatten().flatten() {
        k.line(format!("mov.b32 {sum}, 0f00000000;"));
    }
    let bias = [0; 4].map(|_| word(k));
    for reg in bias {
        k.line(format!("mov.b32 {reg}, 0x{BIAS:x};"));
    }
    let [stage, now, next, base, last] = [0; 5].map(|_| word(k));
    let [more, wrap] = [0; 2].map(|_| k.reg(RegClass::Pred));
    k.line(format!("mov.u32 {base}, smem;"));
    k.line(format!("add.u32 {last}, {base}, {};", depth * size));
    for i in 0..depth - 1 {
        k.line(format!("add.u32 {tmp}, {base}, {};", i * size));
        ask(k, tmp, None);
    }
    k.line(format!("mov.u32 {now}, {base};"));
    k.line(format!("add.u32 {next}, {base}, {};", (depth - 1) * size));
    k.line(format!("mov.u32 {stage}, 0;"));
    k.label("turn")?;
    k.line(format!("cp.async.wait_group {};", depth - 2));
    // no warp reads the stage before any more, and every thread's part of this one is here
    k.line("bar.sync 0;");
    k.line(format!(
        "setp.lt.u32 {more}, {stage}, {};",
        stages - (depth - 1)
    ));
    ask(k, next, Some(more));
    let matrix = |k: &mut KernelBuilder, at: Reg, behind: u32| {
        let four = [0; 4].map(|_| k.reg(RegClass::B32));
        k.line(format!(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{}, {}, {}, {}}}, [{at}+{behind}];",
            four[0], four[1], four[2], four[3]
        ));
        four
    };
    let two = |k: &mut KernelBuilder, at: Reg, behind: u32| {
        let two = [0; 2].map(|_| k.reg(RegClass::F32));
        k.line(format!(
            "ld.shared.v2.f32 {{{}, {}}}, [{at}+{behind}];",
            two[0], two[1]
        ));
        two
    };
    let [codes_now, steps_now, first_now, second_now, scales_now] =
        [codes_at, steps_at, first, second, scales_at].map(|at| {
            let own = word(k);
            k.line(format!("add.u32 {own}, {now}, {at};"));
            own
        });
    // of sixteen rows and a block: the codes, and the scales of rows `g` and `g + 8`
    let blocks: Vec<[([Reg; 4], [Reg; 2]); 2]> = (0..high)
        .map(|h| {
            let codes = [first_now, second_now].map(|at| matrix(k, at, h * 16 * STAGE));
            let own = [0, 64].map(|down| two(k, scales_now, h * 128 + down));
            [0, 1].map(|b: usize| (codes[b], own.map(|own| own[b])))
        })
        .collect();
    let add = |k: &mut KernelBuilder, (j, steps, dots): Products| {
        for (h, dots) in dots.iter().enumerate() {
            for (b, dot) in dots.iter().enumerate() {
                for r in 0..2 {
                    let sum = sums[j][h][r];
                    let [a, low] = [0, 1].map(|part| {
                        let own = k.reg(RegClass::F32);
                        k.line(format!("mov.b32 {own}, {};", dot[2 * r + part]));
                        own
                    });
                    k.line(format!(
                        "fma.rn.f32 {a}, {a}, 0f43800000, 0f{:08x};",
                        UNBIAS.to_bits()
                    ));
                    k.line(format!("add.rn.f32 {low}, {a}, {low};"));
                    k.line(format!("mul.rn.f32 {low}, {low}, {};", steps[b]));
                    k.line(format!(
                        "fma.rn.f32 {sum}, {low}, {}, {sum};",
                        blocks[h][b].1[r]
                    ));
                }
            }
        }
    };
    // the products of a fragment are issued before the sums of the one ahead of it, so both units have work
    let mut ahead: Option<Products> = None;
    for j in 0..sums.len() {
        k.line("bar.warp.sync 0xffffffff;");
        let (panel, own) = (j as u32 / 16 * VALUES_STAGE, j as u32 % 16);
        let codes = matrix(k, codes_now, panel + own * 8 * STAGE);
        let steps = two(k, steps_now, panel + own * 8 * PATCHES);
        let mut dots = Vec::new();
        for own in &blocks {
            let mut two = [bias; 2];
            for (b, (rows, _)) in own.iter().enumerate() {
                two[b] = [0; 4].map(|_| word(k));
                k.mma_s8_m16n8k32_to(two[b], *rows, [codes[2 * b], codes[2 * b + 1]], bias)?;
            }
            dots.push(two);
        }
        if let Some(before) = ahead.replace((j, steps, dots)) {
            add(k, before);
        }
    }
    if let Some(last) = ahead.take() {
        add(k, last);
    }
    for at in [now, next] {
        k.line(format!("add.u32 {at}, {at}, {size};"));
        k.line(format!("setp.ge.u32 {wrap}, {at}, {last};"));
        k.line(format!("selp.b32 {tmp}, {base}, {at}, {wrap};"));
        k.line(format!("mov.u32 {at}, {tmp};"));
    }
    k.line(format!("add.u32 {stage}, {stage}, 1;"));
    k.line(format!("setp.lt.u32 {more}, {stage}, {stages};"));
    k.line(format!("@{more} bra turn;"));

    let mut read = |names: &[&str]| -> Result<Vec<Reg>, EmitError> {
        names.iter().map(|name| k.ld_param(name)).collect()
    };
    let (pointers, words) = (read(pointers)?, read(words)?);
    let held = ends::Held {
        sums: &sums,
        lane,
        warp,
        t,
        g,
        high,
        warps,
        wide,
        rows,
        patches,
        pointers: &pointers,
        words: &words,
    };
    held.end(k, end)?;
    k.line("ret;");
    builder.finish()
}

/// A fragment of patches, the scales of the lane's patch in two blocks, and by sixteen rows and block the four sums.
type Products = (usize, [Reg; 2], Vec<[[Reg; 4]; 2]>);

#[cfg(test)]
mod tests;
