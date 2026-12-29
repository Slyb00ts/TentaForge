// =============================================================================
// File: sparse.rs
// Description: Index, selection and folds of the Nano sparse attention, whose rows never cross to the host.
// Example: let kernel = index_scan(Target::Sm121a)?;
// =============================================================================

//! The host definitions are `tenta_tensor_parallel::nemochonk::{selected_positions, merge_selected}` and
//! `tenta_numerics::nano_cache::target_row`. Every program here has their bits: sums run in their order, and each
//! binary64 step is the correctly rounded one that the host takes.
//!
//! A value that a definition refuses raises a word of its row instead, which the caller reads at the end of its pass.
//! Nothing that a raised row left behind may be used. The words of a launch follow each other in the order of its rows.

use super::serial::{Add, Real, emit_serial_sum};
use super::{CACHE_BLOCK, RECORD, cached_value, nano_group};
use crate::emitter::kernels::kv_e4m3::emit_e4m3_encode;
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

pub mod partial;
pub mod tops;
pub mod units;

/// Most positions that a row attends to.
const PICKS: u32 = 2048;
/// Index queries of a row, one for each of its four weights.
const SCORED_QUERIES: usize = 4;
/// Rows that one warp of [`index_scan`] scores together.
const SCANNED: u32 = 8;
/// Positions that one warp of [`index_scan`] walks.
const WALKED: u32 = 32;

fn regs<const N: usize>(k: &mut KernelBuilder, class: RegClass) -> [Reg; N] {
    std::array::from_fn(|_| k.reg(class))
}

/// Raise the word where `bad` holds.
fn raise(k: &mut KernelBuilder, bad: Reg, raised: Reg) {
    let one = k.reg(RegClass::B32);
    k.line(format!("mov.b32 {one}, 1;"));
    k.line(format!("@{bad} st.global.b32 [{raised}], {one};"));
}

/// Bytes of the mean and the deviation of one row, between [`index_mean`] and [`index_norm`].
pub(crate) const SPREAD: usize = 16;

/// Load four consecutive FP32 values.
fn load_four(k: &mut KernelBuilder, from: Reg) -> [Reg; 4] {
    let x: [Reg; 4] = regs(k, RegClass::F32);
    let [a, b, c, d] = x;
    k.line(format!(
        "ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{from}];"
    ));
    x
}

/// The launches of [`index_mean`], a lane a row, and of [`index_norm`], a lane four values.
#[must_use]
pub fn index_norm_grids(rows: u32, width: u32) -> Option<[LaunchConfig; 2]> {
    let fits = (1..=u32::from(u16::MAX)).contains(&rows) && width > 0 && width.is_multiple_of(128);
    let launch = |grid| LaunchConfig {
        grid,
        block: [32, 1, 1],
        dynamic_shared_bytes: 0,
    };
    fits.then(|| [[rows.div_ceil(32), 1, 1], [width / 128, rows, 1]].map(launch))
}

/// The binary64 mean and deviation of FP32 rows of `width` values, a multiple of four, summed in the order of the row. The
/// deviation is the root of the variance and a millionth.
/// # Errors
/// Invalid PTX program.
pub fn index_mean(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_index_mean")?;
    k.exact_block([32, 1, 1])?;
    for name in ["values", "spread"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["width", "rows"] {
        k.param(name, ArgKind::U32)?;
    }
    let values = k.ld_param("values")?;
    let spread = k.ld_param("spread")?;
    let width = k.ld_param("width")?;
    let rows = k.ld_param("rows")?;
    let [row, tmp, left] = regs(&mut k, RegClass::B32);
    let [again, skip] = regs(&mut k, RegClass::Pred);
    let at = k.reg(RegClass::B64);
    let [sum, mean, var, count] = regs(&mut k, RegClass::F64);
    k.line(format!("mov.u32 {row}, %tid.x;"));
    k.line(format!("mov.u32 {tmp}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {row}, {tmp}, 32, {row};"));
    k.line(format!("setp.ge.u32 {skip}, {row}, {rows};"));
    k.line(format!("@{skip} ret;"));
    k.line(format!("mul.lo.u32 {tmp}, {row}, {width};"));
    k.line(format!("mad.wide.u32 {values}, {tmp}, 4, {values};"));
    k.line(format!("mad.wide.u32 {spread}, {row}, {SPREAD}, {spread};"));
    k.line(format!("cvt.rn.f64.u32 {count}, {width};"));
    // `body` sees the values of the row one after another.
    let walk = |k: &mut KernelBuilder, label: &str, body: &dyn Fn(&mut KernelBuilder, Reg)| {
        k.line(format!("mov.u64 {at}, {values};"));
        k.line(format!("mov.u32 {left}, {width};"));
        k.line(format!("{label}:"));
        for x in load_four(k, at) {
            let d = k.reg(RegClass::F64);
            k.line(format!("cvt.f64.f32 {d}, {x};"));
            body(k, d);
        }
        k.line(format!("add.u64 {at}, {at}, 16;"));
        k.line(format!("sub.u32 {left}, {left}, 4;"));
        k.line(format!("setp.ne.u32 {again}, {left}, 0;"));
        k.line(format!("@{again} bra {label};"));
    };
    // An empty sum is the negative zero.
    k.line(format!("mov.f64 {sum}, 0d8000000000000000;"));
    walk(&mut k, "sum_row", &|k, d| {
        k.line(format!("add.rn.f64 {sum}, {sum}, {d};"));
    });
    k.line(format!("div.rn.f64 {mean}, {sum}, {count};"));
    k.line(format!("mov.f64 {var}, 0d8000000000000000;"));
    walk(&mut k, "square_row", &|k, d| {
        k.line(format!("sub.rn.f64 {d}, {d}, {mean};"));
        k.line(format!("mul.rn.f64 {d}, {d}, {d};"));
        k.line(format!("add.rn.f64 {var}, {var}, {d};"));
    });
    k.line(format!("div.rn.f64 {var}, {var}, {count};"));
    let least = 1e-6_f64.to_bits();
    k.line(format!("add.rn.f64 {var}, {var}, 0d{least:016X};"));
    k.line(format!("sqrt.rn.f64 {var}, {var};"));
    k.line(format!("st.global.f64 [{spread}], {mean};"));
    k.line(format!("st.global.f64 [{spread}+8], {var};"));
    k.finish()
}

/// Most rows of [`index_mean_wide`], whose lanes work on one row together.
pub(crate) const FEW_INDEX_ROWS: u32 = 64;
/// Values of its widest row.
const WIDEST_INDEX_ROW: u32 = 3072;

/// The launch of [`index_mean_wide`], a warp a row, for the few rows of a decode step. [`index_mean`] has a lane a row,
/// which is the better use of a card once the rows fill its warps.
#[must_use]
pub fn index_mean_wide_grid(rows: u32, width: u32) -> Option<LaunchConfig> {
    let fits = (1..=FEW_INDEX_ROWS).contains(&rows) && (128..=WIDEST_INDEX_ROW).contains(&width);
    (fits && width.is_multiple_of(128)).then_some(LaunchConfig {
        grid: [rows, 1, 1],
        block: [32, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The bits of [`index_mean`], for rows of at most [`WIDEST_INDEX_ROW`] values, a multiple of 128.
///
/// All values of a row are multiples of the last place of its smallest one. Where their magnitudes together stay below
/// 2^53 of these, no order of the binary64 sum rounds anything, so the lanes sum side by side. A row of a wider range is
/// summed by one lane. The squares are a sum of [`emit_serial_sum`].
/// # Errors
/// Invalid PTX program.
pub fn index_mean_wide(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_index_mean_wide")?;
    k.exact_block([32, 1, 1])?;
    k.shared(8 * WIDEST_INDEX_ROW + Real::F64.table(), 0);
    for name in ["values", "spread"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("width", ArgKind::U32)?;
    let values = k.ld_param("values")?;
    let spread = k.ld_param("spread")?;
    let width = k.ld_param("width")?;
    let [lane, row, tmp, left, low, bits, run] = regs(&mut k, RegClass::B32);
    let [again, exact] = regs(&mut k, RegClass::Pred);
    let [at, own, held, step, table] = regs(&mut k, RegClass::B64);
    let [sum, mean, about, count] = regs(&mut k, RegClass::F64);
    let [size, all] = regs(&mut k, RegClass::F32);
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mul.lo.u32 {tmp}, {row}, {width};"));
    k.line(format!("mad.wide.u32 {values}, {tmp}, 4, {values};"));
    k.line(format!("mad.wide.u32 {spread}, {row}, {SPREAD}, {spread};"));
    k.line(format!("shr.u32 {run}, {width}, 5;"));
    k.line(format!("mul.lo.u32 {tmp}, {lane}, {run};"));
    k.line(format!("mad.wide.u32 {own}, {tmp}, 4, {values};"));
    k.line(format!("cvt.rn.f64.u32 {count}, {width};"));
    k.line(format!("mov.u64 {held}, smem;"));
    k.line(format!(
        "add.u64 {table}, {held}, {};",
        8 * WIDEST_INDEX_ROW
    ));
    // `body` sees the `many` values from `from` on.
    let read = |k: &mut KernelBuilder,
                label: &str,
                [from, many]: [Reg; 2],
                body: &dyn Fn(&mut KernelBuilder, usize, Reg)| {
        k.line(format!("mov.u64 {at}, {from};"));
        k.line(format!("mov.u32 {left}, {many};"));
        k.line(format!("{label}:"));
        for (i, x) in load_four(k, at).into_iter().enumerate() {
            body(k, i, x);
        }
        k.line(format!("add.u64 {at}, {at}, 16;"));
        k.line(format!("sub.u32 {left}, {left}, 4;"));
        k.line(format!("setp.ne.u32 {again}, {left}, 0;"));
        k.line(format!("@{again} bra {label};"));
    };
    let add = |k: &mut KernelBuilder, x: Reg| {
        let d = k.reg(RegClass::F64);
        k.line(format!("cvt.f64.f32 {d}, {x};"));
        k.line(format!("add.rn.f64 {sum}, {sum}, {d};"));
    };
    // An empty sum is the negative zero. The smallest magnitude is found less one, so that a zero is never it.
    k.line(format!("mov.f64 {sum}, 0d8000000000000000;"));
    k.line(format!("mov.f32 {all}, 0f00000000;"));
    k.line(format!("mov.u32 {low}, 0xffffffff;"));
    read(&mut k, "sum_run", [own, run], &|k, _, x| {
        k.line(format!("abs.f32 {size}, {x};"));
        k.line(format!("add.rn.f32 {all}, {all}, {size};"));
        k.line(format!("mov.b32 {bits}, {size};"));
        k.line(format!("sub.u32 {bits}, {bits}, 1;"));
        k.line(format!("min.u32 {low}, {low}, {bits};"));
        add(k, x);
    });
    for distance in [1, 2, 4, 8, 16] {
        let [a, b, c, d, e, f] = regs(&mut k, RegClass::B32);
        let other = k.reg(RegClass::F64);
        k.line(format!("mov.b32 {a}, {all};"));
        k.line(format!("mov.b64 {{{b}, {c}}}, {sum};"));
        for (to, from) in [(d, low), (e, b), (f, c), (a, a)] {
            k.line(format!(
                "shfl.sync.bfly.b32 {to}, {from}, {distance}, 0x1f, 0xffffffff;"
            ));
        }
        k.line(format!("mov.b32 {size}, {a};"));
        k.line(format!("add.rn.f32 {all}, {all}, {size};"));
        k.line(format!("min.u32 {low}, {low}, {d};"));
        k.line(format!("mov.b64 {other}, {{{e}, {f}}};"));
        k.line(format!("add.rn.f64 {sum}, {sum}, {other};"));
    }
    // Magnitudes below 2^(e - 126) in units of 2^(low - 150) have 53 bits while e is at most low + 29. One of these stays
    // for the rounding of their sum. A subnormal value has the unit of the first binade.
    k.line(format!("add.u32 {low}, {low}, 1;"));
    k.line(format!("shr.u32 {low}, {low}, 23;"));
    k.line(format!("max.u32 {low}, {low}, 1;"));
    k.line(format!("add.u32 {low}, {low}, 28;"));
    k.line(format!("mov.b32 {bits}, {all};"));
    k.line(format!("shr.u32 {bits}, {bits}, 23;"));
    k.line(format!("setp.le.u32 {exact}, {bits}, {low};"));
    k.line(format!("setp.ne.and.u32 {exact}, {bits}, 255, {exact};"));
    k.line(format!("@{exact} bra summed;"));
    k.line(format!("mov.f64 {sum}, 0d8000000000000000;"));
    read(&mut k, "sum_row", [values, width], &|k, _, x| add(k, x));
    k.line("summed:");
    k.line(format!("div.rn.f64 {mean}, {sum}, {count};"));
    // A lane has a column of the shared squares, so no two lanes ask one bank for two lines.
    k.line(format!("mov.f64 {about}, 0d0000000000000000;"));
    k.line(format!("mad.wide.u32 {step}, {lane}, 8, {held};"));
    read(&mut k, "square_run", [own, run], &|k, i, x| {
        let d = k.reg(RegClass::F64);
        k.line(format!("cvt.f64.f32 {d}, {x};"));
        k.line(format!("sub.rn.f64 {d}, {d}, {mean};"));
        k.line(format!("mul.rn.f64 {d}, {d}, {d};"));
        k.line(format!("add.rn.f64 {about}, {about}, {d};"));
        k.line(format!("st.shared.f64 [{step}+{}], {d};", 256 * i));
        if i == 3 {
            k.line(format!("add.u64 {step}, {step}, 1024;"));
        }
    });
    // The first lane may read the squares of any other.
    k.line("bar.warp.sync 0xffffffff;");
    let walk = |k: &mut KernelBuilder, name: &str, which: Reg, body: Add<'_>| {
        let [from, left] = [k.reg(RegClass::B64), k.reg(RegClass::B32)];
        k.line(format!("mad.wide.u32 {from}, {which}, 8, {held};"));
        k.line(format!("mov.u32 {left}, {run};"));
        k.label(name)?;
        k.line(".pragma \"nounroll\";");
        let four: [Reg; 4] = regs(k, RegClass::F64);
        for (i, d) in four.into_iter().enumerate() {
            k.line(format!("ld.shared.f64 {d}, [{from}+{}];", 256 * i));
        }
        for (i, d) in four.into_iter().enumerate() {
            body(k, i, d);
        }
        k.line(format!("add.u64 {from}, {from}, 1024;"));
        k.line(format!("sub.u32 {left}, {left}, 4;"));
        k.line(format!("setp.ne.u32 {again}, {left}, 0;"));
        k.line(format!("@{again} bra {name};"));
        Ok(())
    };
    let var = emit_serial_sum(
        &mut k,
        Real::F64,
        (lane, table),
        about,
        &walk,
        "spread_found",
    )?;
    k.line(format!("div.rn.f64 {var}, {var}, {count};"));
    let least = 1e-6_f64.to_bits();
    k.line(format!("add.rn.f64 {var}, {var}, 0d{least:016X};"));
    k.line(format!("sqrt.rn.f64 {var}, {var};"));
    k.line(format!("st.global.f64 [{spread}], {mean};"));
    k.line(format!("st.global.f64 [{spread}+8], {var};"));
    k.label("spread_found")?;
    k.finish()
}

/// Normalize FP32 rows of `width` values in their place, by what [`index_mean`] left, the gain and the bias. The host's
/// definition is `nano_attention::normalize`. A result that is not finite raises the word of its row.
/// # Errors
/// Invalid PTX program.
pub fn index_norm(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_index_norm")?;
    k.exact_block([32, 1, 1])?;
    for name in ["values", "spread", "gain", "bias", "raised"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("width", ArgKind::U32)?;
    let values = k.ld_param("values")?;
    let spread = k.ld_param("spread")?;
    let gain = k.ld_param("gain")?;
    let bias = k.ld_param("bias")?;
    let raised = k.ld_param("raised")?;
    let width = k.ld_param("width")?;
    let [lane, row, at, tmp] = regs(&mut k, RegClass::B32);
    let [bad, finite] = regs(&mut k, RegClass::Pred);
    let [mean, deviation, wide] = regs(&mut k, RegClass::F64);
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {at}, %ctaid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    k.line(format!("mad.lo.u32 {at}, {at}, 32, {lane};"));
    k.line(format!("mad.wide.u32 {spread}, {row}, {SPREAD}, {spread};"));
    k.line(format!("mad.wide.u32 {raised}, {row}, 4, {raised};"));
    k.line(format!("ld.global.f64 {mean}, [{spread}];"));
    k.line(format!("ld.global.f64 {deviation}, [{spread}+8];"));
    k.line(format!("mad.wide.u32 {gain}, {at}, 16, {gain};"));
    k.line(format!("mad.wide.u32 {bias}, {at}, 16, {bias};"));
    k.line(format!("mul.lo.u32 {tmp}, {row}, {width};"));
    k.line(format!("mad.lo.u32 {tmp}, {at}, 4, {tmp};"));
    k.line(format!("mad.wide.u32 {values}, {tmp}, 4, {values};"));
    let [x, g, b] = [values, gain, bias].map(|from| load_four(&mut k, from));
    k.line(format!("setp.ne.u32 {bad}, {lane}, {lane};"));
    for i in 0..4 {
        let d = k.reg(RegClass::F64);
        k.line(format!("cvt.f64.f32 {d}, {};", x[i]));
        k.line(format!("sub.rn.f64 {d}, {d}, {mean};"));
        k.line(format!("div.rn.f64 {d}, {d}, {deviation};"));
        k.line(format!("cvt.f64.f32 {wide}, {};", g[i]));
        k.line(format!("mul.rn.f64 {d}, {d}, {wide};"));
        k.line(format!("cvt.f64.f32 {wide}, {};", b[i]));
        k.line(format!("add.rn.f64 {d}, {d}, {wide};"));
        k.line(format!("cvt.rn.f32.f64 {}, {d};", x[i]));
        k.line(format!("testp.finite.f32 {finite}, {};", x[i]));
        k.line(format!("not.pred {finite}, {finite};"));
        k.line(format!("or.pred {bad}, {bad}, {finite};"));
    }
    k.line(format!(
        "st.global.v4.f32 [{values}], {{{}, {}, {}, {}}};",
        x[0], x[1], x[2], x[3]
    ));
    raise(&mut k, bad, raised);
    k.finish()
}

/// The launch of [`cache_rows`] over `rows` positions.
#[must_use]
pub fn cache_rows_grid(rows: u32) -> Option<LaunchConfig> {
    (1..=u32::from(u16::MAX))
        .contains(&rows)
        .then_some(LaunchConfig {
            grid: [5, rows, 1],
            block: [32, 1, 1],
            dynamic_shared_bytes: 0,
        })
}

/// Encode the rows of a pass, FP32 planes `[rows,256]`, `[rows,256]` and `[rows,128]` which follow each other, as E4M3 rows of
/// a key, a value and an index plane whose blocks lie `block` bytes apart. `places` has the cache row of each. A value that is not
/// finite raises the word of its row.
/// # Errors
/// Invalid PTX program.
pub fn cache_rows(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_cache_rows")?;
    k.exact_block([32, 1, 1])?;
    for name in ["planes", "keys", "values", "index", "places", "raised"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["rows", "block"] {
        k.param(name, ArgKind::U32)?;
    }
    let from = k.ld_param("planes")?;
    let keys = k.ld_param("keys")?;
    let values = k.ld_param("values")?;
    let index = k.ld_param("index")?;
    let places = k.ld_param("places")?;
    let raised = k.ld_param("raised")?;
    let rows = k.ld_param("rows")?;
    let block = k.ld_param("block")?;
    let [lane, part, row, plane, off, word, code, width] = regs(&mut k, RegClass::B32);
    let [place, inside] = regs(&mut k, RegClass::B32);
    let [second, third, bad, finite] = regs(&mut k, RegClass::Pred);
    // A lane takes four values of a part of 128.
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {part}, %ctaid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    k.line(format!("shr.u32 {plane}, {part}, 1;"));
    k.line(format!("setp.eq.u32 {second}, {plane}, 1;"));
    k.line(format!("setp.eq.u32 {third}, {plane}, 2;"));
    k.line(format!("selp.b32 {width}, 128, 256, {third};"));
    k.line(format!("and.b32 {part}, {part}, 1;"));
    k.line(format!("mul.lo.u32 {inside}, {part}, 128;"));
    k.line(format!("mad.lo.u32 {inside}, {lane}, 4, {inside};"));
    k.line(format!("selp.b64 {keys}, {values}, {keys}, {second};"));
    k.line(format!("selp.b64 {keys}, {index}, {keys}, {third};"));
    for table in [places, raised] {
        k.line(format!("mad.wide.u32 {table}, {row}, 4, {table};"));
    }
    k.line(format!("ld.global.u32 {place}, [{places}];"));
    let slot = k.reg(RegClass::B32);
    k.line(format!("shr.u32 {off}, {place}, {};", CACHE_BLOCK.ilog2()));
    k.line(format!("and.b32 {slot}, {place}, {};", CACHE_BLOCK - 1));
    k.line(format!("mad.lo.u32 {slot}, {slot}, {width}, {inside};"));
    k.line(format!("mad.wide.u32 {keys}, {off}, {block}, {keys};"));
    k.line(format!("mad.wide.u32 {keys}, {slot}, 1, {keys};"));
    k.line(format!("mul.lo.u32 {plane}, {plane}, {rows};"));
    k.line(format!("mad.lo.u32 {off}, {plane}, 256, {inside};"));
    k.line(format!("mad.lo.u32 {off}, {row}, {width}, {off};"));
    k.line(format!("mad.wide.u32 {from}, {off}, 4, {from};"));
    let x = load_four(&mut k, from);
    k.line(format!("mov.u32 {word}, 0;"));
    k.line(format!("setp.ne.u32 {bad}, {lane}, {lane};"));
    for (i, x) in x.into_iter().enumerate() {
        k.line(format!("testp.finite.f32 {finite}, {x};"));
        k.line(format!("not.pred {finite}, {finite};"));
        k.line(format!("or.pred {bad}, {bad}, {finite};"));
        emit_e4m3_encode(&mut k, code, x);
        k.line(format!("shl.b32 {code}, {code}, {};", 8 * i));
        k.line(format!("or.b32 {word}, {word}, {code};"));
    }
    k.line(format!("st.global.b32 [{keys}], {word};"));
    raise(&mut k, bad, raised);
    k.finish()
}

/// The launch of [`index_scan`] for `rows` rows over the first `visible` positions.
#[must_use]
pub fn index_scan_grid(rows: u32, visible: u32) -> Option<LaunchConfig> {
    ((1..=1 << 20).contains(&visible) && (1..=1 << 16).contains(&rows)).then_some(LaunchConfig {
        grid: [visible.div_ceil(WALKED), rows.div_ceil(SCANNED), 1],
        block: [32, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Score normalized, unit-scale E4M3 index rows for the rows of one seat. Bind the index plane, whose blocks of
/// [`CACHE_BLOCK`] rows lie `block` bytes apart, the FP32 queries `[rows,4,128]`, the signed FP32 weights `[rows,4]` and the
/// scores `[rows,stride]`, behind which a scan over many positions leaves the tops of each row ([`tops::scored`]). `table` is the address of the seat's blocks in the order of its positions, or zero where the
/// positions are the rows of the plane. A row may read only the scores of its own prefix. A dot that is not finite makes
/// its score a NaN.
///
/// A dot is four products a lane and then the sum over the lanes, in halves. The rows meet inside those sums: where two
/// rows wait for the same step, each half of the warp finishes one of them, so eight rows cost seven exchanges and not
/// twenty-four.
/// # Errors
/// Invalid PTX program.
pub fn index_scan(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_index_scan")?;
    k.exact_block([32, 1, 1])?;
    for name in ["index", "queries", "weights", "scores"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["rows", "visible", "stride", "block"] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("table", ArgKind::U64)?;
    let index = k.ld_param("index")?;
    let queries = k.ld_param("queries")?;
    let weights = k.ld_param("weights")?;
    let scores = k.ld_param("scores")?;
    let rows = k.ld_param("rows")?;
    let visible = k.ld_param("visible")?;
    let stride = k.ld_param("stride")?;
    let block = k.ld_param("block")?;
    let table = k.ld_param("table")?;
    let [lane, position, first, row, code, left, tmp] = regs(&mut k, RegClass::B32);
    let [walked, group] = regs(&mut k, RegClass::B32);
    let [named, turns] = regs(&mut k, RegClass::Pred);
    let [skip, again, stores, finite] = regs(&mut k, RegClass::Pred);
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {position}, %ctaid.x;"));
    k.line(format!("mul.lo.u32 {position}, {position}, {WALKED};"));
    k.line(format!("mov.u32 {first}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {first}, {first}, {SCANNED};"));
    // Rows past the group's end multiply zeros, and no lane stores them.
    k.line(format!("mad.wide.u32 {queries}, {first}, 2048, {queries};"));
    k.line(format!("mad.wide.u32 {queries}, {lane}, 16, {queries};"));
    let q: Vec<[[Reg; 4]; SCORED_QUERIES]> = (0..SCANNED)
        .map(|r| {
            k.line(format!("add.u32 {tmp}, {first}, {r};"));
            k.line(format!("setp.ge.u32 {skip}, {tmp}, {rows};"));
            std::array::from_fn(|query| {
                let q: [Reg; 4] = regs(&mut k, RegClass::F32);
                for q in q {
                    k.line(format!("mov.f32 {q}, 0f00000000;"));
                }
                k.line(format!(
                    "@!{skip} ld.global.v4.f32 {{{}, {}, {}, {}}}, [{queries}+{}];",
                    q[0],
                    q[1],
                    q[2],
                    q[3],
                    r as usize * 2048 + query * 512
                ));
                q
            })
        })
        .collect();
    // The row that a lane ends up with: its place is read off the halves it stood in.
    let half: [Reg; 3] = regs(&mut k, RegClass::Pred);
    k.line(format!("mov.u32 {row}, {first};"));
    for (i, (half, step)) in half.iter().zip([16, 8, 4]).enumerate() {
        k.line(format!("and.b32 {tmp}, {lane}, {step};"));
        k.line(format!("setp.ne.u32 {half}, {tmp}, 0;"));
        k.line(format!("selp.b32 {tmp}, {}, 0, {half};", 1 << i));
        k.line(format!("add.u32 {row}, {row}, {tmp};"));
    }
    k.line(format!("and.b32 {tmp}, {lane}, 3;"));
    k.line(format!("setp.eq.u32 {stores}, {tmp}, 0;"));
    k.line(format!(
        "setp.lt.and.u32 {stores}, {row}, {rows}, {stores};"
    ));
    let w: [Reg; 4] = regs(&mut k, RegClass::F32);
    for w in w {
        k.line(format!("mov.f32 {w}, 0f00000000;"));
    }
    k.line(format!("mad.wide.u32 {weights}, {row}, 16, {weights};"));
    k.line(format!(
        "@{stores} ld.global.v4.f32 {{{}, {}, {}, {}}}, [{weights}];",
        w[0], w[1], w[2], w[3]
    ));
    let scale = 512f32.sqrt().recip().to_bits();
    for w in w {
        k.line(format!("mul.rn.f32 {w}, {w}, 0f{scale:08x};"));
    }
    k.line(format!("mad.wide.u32 {index}, {lane}, 4, {index};"));
    let wide = k.reg(RegClass::B64);
    k.line(format!("mul.wide.u32 {wide}, {row}, {stride};"));
    k.line(format!("shl.b64 {wide}, {wide}, 2;"));
    k.line(format!("add.u64 {scores}, {scores}, {wide};"));
    let (tiled, tops) = tops::tops_of(&mut k, visible, scores);
    k.line(format!("and.pred {tiled}, {tiled}, {stores};"));
    k.line(format!("mad.wide.u32 {scores}, {position}, 4, {scores};"));
    k.line(format!(
        "shr.u32 {tmp}, {position}, {};",
        CACHE_BLOCK.ilog2()
    ));
    k.line(format!("mad.wide.u32 {tops}, {tmp}, 4, {tops};"));
    let top = k.reg(RegClass::F32);
    k.line(format!("mov.f32 {top}, 0fff7fffff;"));
    k.line(format!("sub.u32 {left}, {visible}, {position};"));
    k.line(format!("min.u32 {left}, {left}, {WALKED};"));
    // The warp walks two blocks. The table has no entry for one behind the last position.
    k.line(format!(
        "shr.u32 {group}, {position}, {};",
        CACHE_BLOCK.ilog2()
    ));
    k.line(format!("setp.ne.u64 {named}, {table}, 0;"));
    k.line(format!("mad.wide.u32 {table}, {group}, 4, {table};"));
    const _: () = assert!(WALKED == 2 * CACHE_BLOCK);
    k.line(format!(
        "setp.gt.and.u32 {turns}, {left}, {CACHE_BLOCK}, {named};"
    ));
    let blocks: [Reg; 2] = std::array::from_fn(|i| {
        let [id, at] = [k.reg(RegClass::B32), k.reg(RegClass::B64)];
        k.line(format!("add.u32 {id}, {group}, {i};"));
        let guard = if i == 0 { named } else { turns };
        k.line(format!("@{guard} ld.global.u32 {id}, [{table}+{}];", 4 * i));
        k.line(format!("mad.wide.u32 {at}, {id}, {block}, {index};"));
        at
    });
    let [index, behind] = blocks;
    k.line(format!("mov.u32 {walked}, 0;"));
    k.line("next_position:");
    k.line(format!("ld.global.u32 {code}, [{index}];"));
    let keys: [Reg; 4] = std::array::from_fn(|i| {
        let value = k.reg(RegClass::F32);
        let byte = k.reg(RegClass::B32);
        k.line(format!("bfe.s32 {byte}, {code}, {}, 8;", 8 * i));
        cached_value(&mut k, value, byte);
        value
    });
    let exchange = |k: &mut KernelBuilder, value: Reg, step: u32| {
        let other = k.reg(RegClass::F32);
        k.line(format!(
            "shfl.sync.bfly.b32 {other}, {value}, {step}, 0x1f, 0xffffffff;"
        ));
        other
    };
    let dots: [Reg; SCORED_QUERIES] = std::array::from_fn(|query| {
        let mut sums: Vec<Reg> = q
            .iter()
            .map(|row| {
                let sum = k.reg(RegClass::F32);
                k.line(format!("mul.rn.f32 {sum}, {}, {};", row[query][0], keys[0]));
                for i in 1..4 {
                    k.line(format!(
                        "fma.rn.f32 {sum}, {}, {}, {sum};",
                        row[query][i], keys[i]
                    ));
                }
                sum
            })
            .collect();
        for (half, step) in half.iter().zip([16, 8, 4]) {
            sums = sums
                .chunks(2)
                .map(|pair| {
                    // The upper half finishes the second row and gives its part of the first.
                    let [kept, given] = regs(&mut k, RegClass::F32);
                    k.line(format!(
                        "selp.f32 {kept}, {}, {}, {half};",
                        pair[1], pair[0]
                    ));
                    k.line(format!(
                        "selp.f32 {given}, {}, {}, {half};",
                        pair[0], pair[1]
                    ));
                    let other = exchange(&mut k, given, step);
                    k.line(format!("add.rn.f32 {kept}, {kept}, {other};"));
                    kept
                })
                .collect();
        }
        for step in [2, 1] {
            let other = exchange(&mut k, sums[0], step);
            k.line(format!("add.rn.f32 {}, {}, {other};", sums[0], sums[0]));
        }
        sums[0]
    });
    let score = k.reg(RegClass::F32);
    k.line(format!("mov.f32 {score}, 0f00000000;"));
    for (dot, w) in dots.into_iter().zip(w) {
        let value = k.reg(RegClass::F32);
        k.line(format!("testp.finite.f32 {finite}, {dot};"));
        k.line(format!("max.f32 {value}, {dot}, 0f00000000;"));
        k.line(format!("@!{finite} mov.f32 {value}, 0f7fc00000;"));
        k.line(format!("fma.rn.f32 {score}, {value}, {w}, {score};"));
    }
    k.line(format!("@{stores} st.global.f32 [{scores}], {score};"));
    let value = tops::topped(&mut k, score);
    k.line(format!("max.NaN.f32 {top}, {top}, {value};"));
    k.line(format!("add.u64 {index}, {index}, 128;"));
    k.line(format!("add.u32 {walked}, {walked}, 1;"));
    // The largest score of a whole tile, behind its last one.
    let [ends, tops_now] = regs(&mut k, RegClass::Pred);
    k.line(format!("and.b32 {tmp}, {walked}, {};", tops::TILE - 1));
    k.line(format!("setp.eq.u32 {ends}, {tmp}, 0;"));
    k.line(format!("and.pred {tops_now}, {ends}, {tiled};"));
    k.line(format!("@{tops_now} st.global.f32 [{tops}], {top};"));
    k.line(format!("@{ends} add.u64 {tops}, {tops}, 4;"));
    k.line(format!("@{ends} mov.f32 {top}, 0fff7fffff;"));
    k.line(format!("setp.eq.u32 {turns}, {walked}, {CACHE_BLOCK};"));
    k.line(format!("@{turns} mov.u64 {index}, {behind};"));
    k.line(format!("add.u64 {scores}, {scores}, 4;"));
    k.line(format!("sub.u32 {left}, {left}, 1;"));
    k.line(format!("setp.ne.u32 {again}, {left}, 0;"));
    k.line(format!("@{again} bra next_position;"));
    k.finish()
}

/// `score` in the order of unsigned words. Adding the positive zero leaves one zero.
fn ordered(k: &mut KernelBuilder, score: Reg, key: Reg) {
    let [flip, sign] = regs(k, RegClass::B32);
    k.line(format!("add.rn.f32 {score}, {score}, 0f00000000;"));
    k.line(format!("mov.b32 {key}, {score};"));
    k.line(format!("shr.s32 {sign}, {key}, 31;"));
    k.line(format!("or.b32 {flip}, {sign}, 0x80000000;"));
    k.line(format!("xor.b32 {key}, {key}, {flip};"));
}

/// The place of the digit that a pass counts, from the top.
const fn digit_at(pass: u32) -> u32 {
    24 - 8 * pass
}

/// Clear the counts of the 256 values of a digit, one a thread.
fn clear_digits(k: &mut KernelBuilder, thread: Reg, smem: Reg) {
    let [bin, zero] = regs(k, RegClass::B32);
    k.line("bar.sync 0;");
    k.line(format!("mad.lo.u32 {bin}, {thread}, 4, {smem};"));
    k.line(format!("mov.u32 {zero}, 0;"));
    k.line(format!("st.shared.u32 [{bin}], {zero};"));
    k.line("bar.sync 0;");
}

/// Count the digit of `key` where the key agrees with the digits `held` so far.
fn count_digit(
    k: &mut KernelBuilder,
    (key, held): (Reg, Reg),
    pass: u32,
    smem: Reg,
    counts: Option<Reg>,
) {
    let [mask, digit, one, count] = regs(k, RegClass::B32);
    let equal = k.reg(RegClass::Pred);
    k.line(format!(
        "and.b32 {mask}, {key}, 0x{:08x};",
        !u32::MAX.unbounded_shr(8 * pass)
    ));
    k.line(match counts {
        Some(counts) => format!("setp.eq.and.u32 {equal}, {mask}, {held}, {counts};"),
        None => format!("setp.eq.u32 {equal}, {mask}, {held};"),
    });
    k.line(format!("bfe.u32 {digit}, {key}, {}, 8;", digit_at(pass)));
    k.line(format!("mad.lo.u32 {digit}, {digit}, 4, {smem};"));
    k.line(format!("mov.u32 {one}, 1;"));
    k.line(format!(
        "@{equal} atom.shared.add.u32 {count}, [{digit}], {one};"
    ));
}

/// Hold one digit more of the last key that the row takes, once all are counted: the digit joins `held`, and the keys above it
/// leave `need`.
fn find_digit(k: &mut KernelBuilder, row: &tops::PickedRow, pass: u32, need: Reg, held: Reg) {
    let bounds = digit_bounds(k, row, need, None);
    hold_digit(k, pass, need, held, bounds);
}

/// Find the bucket that contains the last requested item. The optional
/// count includes the whole bucket, including any ties at its lower edge.
fn digit_bounds(
    k: &mut KernelBuilder,
    row: &tops::PickedRow,
    need: Reg,
    through: Option<Reg>,
) -> [Reg; 2] {
    let tops::PickedRow {
        thread,
        lane,
        warp,
        smem,
        ..
    } = *row;
    // The threads stand at the values of the digit from the largest down. What the values before a thread's count tells
    // the one whose value has the last score that the row takes.
    let [digit, tmp, own, above, other] = regs(k, RegClass::B32);
    let [follows, found] = regs(k, RegClass::Pred);
    k.line("bar.sync 0;");
    k.line(format!("sub.u32 {digit}, 255, {thread};"));
    k.line(format!("mad.lo.u32 {tmp}, {digit}, 4, {smem};"));
    k.line(format!("ld.shared.u32 {own}, [{tmp}];"));
    k.line(format!("mov.u32 {above}, {own};"));
    for distance in [1, 2, 4, 8, 16] {
        k.line(format!(
            "shfl.sync.up.b32 {other}, {above}, {distance}, 0, 0xffffffff;"
        ));
        k.line(format!("setp.ge.u32 {follows}, {lane}, {distance};"));
        k.line(format!("@{follows} add.u32 {above}, {above}, {other};"));
    }
    k.line(format!("mad.lo.u32 {tmp}, {warp}, 4, {smem};"));
    k.line(format!("setp.eq.u32 {follows}, {lane}, 31;"));
    k.line(format!("@{follows} st.shared.u32 [{tmp}+1024], {above};"));
    k.line("bar.sync 0;");
    for before in 0..7 {
        k.line(format!(
            "ld.shared.u32 {other}, [{smem}+{}];",
            1024 + 4 * before
        ));
        k.line(format!("setp.gt.u32 {follows}, {warp}, {before};"));
        k.line(format!("@{follows} add.u32 {above}, {above}, {other};"));
    }
    k.line(format!("sub.u32 {other}, {above}, {own};"));
    k.line(format!("setp.lt.u32 {found}, {other}, {need};"));
    k.line(format!(
        "setp.ge.and.u32 {found}, {above}, {need}, {found};"
    ));
    k.line(format!(
        "@{found} st.shared.v2.u32 [{smem}+1056], {{{digit}, {other}}};"
    ));
    if through.is_some() {
        k.line(format!("@{found} st.shared.u32 [{smem}+1064], {above};"));
    }
    k.line("bar.sync 0;");
    k.line(format!(
        "ld.shared.v2.u32 {{{digit}, {other}}}, [{smem}+1056];"
    ));
    if let Some(through) = through {
        k.line(format!("ld.shared.u32 {through}, [{smem}+1064];"));
    }
    [digit, other]
}

fn hold_digit(k: &mut KernelBuilder, pass: u32, need: Reg, held: Reg, [digit, other]: [Reg; 2]) {
    k.line(format!("sub.u32 {need}, {need}, {other};"));
    k.line(format!("shl.b32 {digit}, {digit}, {};", digit_at(pass)));
    k.line(format!("or.b32 {held}, {held}, {digit};"));
    k.line("bar.sync 0;");
}

/// The launch of [`index_pick`], or of [`long_index_pick`] where `long`, a block a row.
#[must_use]
pub fn index_pick_grid(rows: u32, long: bool) -> Option<LaunchConfig> {
    (rows > 0).then_some(LaunchConfig {
        grid: [rows, 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: if long { tops::SHARED } else { 0 },
    })
}

/// Pick the 2,048 best positions of every row that sees more, and leave their cache rows in the order of the positions. Bind
/// the scores, the lanes of `nano_partial_grid`, whose lists start at their third word, the lists, and for each row four
/// words: the positions it sees, the first word of its seat's blocks counted from the start of the lists, its first score,
/// and its first top, which only a row with [`tops::tiled`] has. A larger score comes first, then the earlier position, and
/// both zeros are one score. A score of a row's prefix that is not finite raises the word of the row.
///
/// Each row counts its scores by eight bits at a time, from the top, until it holds the last score that it takes. It then
/// takes every larger one and the first of the equal ones. For rows that all see fewer positions than have tops;
/// [`long_index_pick`] takes any.
/// # Errors
/// Invalid PTX program.
pub fn index_pick(target: Target) -> Result<PtxKernel, EmitError> {
    index_pick_of(target, false)
}

/// [`index_pick`] where a row of the launch sees many positions: such a row finds the same ones over its tops ([`tops`]),
/// any other walks as it does there. The shared memory of the tops makes every launch longer, by 25 us on a GB10.
/// # Errors
/// Invalid PTX program.
pub fn long_index_pick(target: Target) -> Result<PtxKernel, EmitError> {
    index_pick_of(target, true)
}

fn index_pick_of(target: Target, long: bool) -> Result<PtxKernel, EmitError> {
    let name = if long {
        "nano_long_index_pick"
    } else {
        "nano_index_pick"
    };
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([256, 1, 1])?;
    // A count for each value of a digit, then the larger and the equal scores of each warp. While a digit is looked for,
    // the scores that each warp counted stand there, and behind them the digit and the scores above it.
    if long {
        k.shared(0, tops::SHARED);
    } else {
        k.shared(tops::DIGITS, 0);
    }
    for name in ["scores", "lanes", "lists", "reach", "raised"] {
        k.param(name, ArgKind::Ptr)?;
    }
    let scores = k.ld_param("scores")?;
    let lanes = k.ld_param("lanes")?;
    let lists = k.ld_param("lists")?;
    let reach = k.ld_param("reach")?;
    let raised = k.ld_param("raised")?;
    let table = k.reg(RegClass::B64);
    let [blocks, begin, top] = regs(&mut k, RegClass::B32);
    let [thread, lane, warp, row, tmp, visible, list] = regs(&mut k, RegClass::B32);
    let [start, end, at, key, need, held, count] = regs(&mut k, RegClass::B32);
    let smem = k.reg(RegClass::B32);
    let [skip, again, taken, equal, bad, finite] = regs(&mut k, RegClass::Pred);
    let from = k.reg(RegClass::B64);
    let score = k.reg(RegClass::F32);
    k.line(format!("mov.u32 {thread}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {thread}, 31;"));
    k.line(format!("shr.u32 {warp}, {thread}, 5;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mad.wide.u32 {lanes}, {row}, 16, {lanes};"));
    k.line(format!("mad.wide.u32 {reach}, {row}, 16, {reach};"));
    k.line(format!("mad.wide.u32 {raised}, {row}, 4, {raised};"));
    k.line(format!(
        "ld.global.v4.u32 {{{visible}, {blocks}, {begin}, {top}}}, [{reach}];"
    ));
    k.line(format!("ld.global.u32 {list}, [{lanes}+8];"));
    k.line(format!("setp.le.u32 {skip}, {visible}, {PICKS};"));
    k.line(format!("@{skip} ret;"));
    k.line(format!("mad.wide.u32 {table}, {blocks}, 4, {lists};"));
    k.line(format!("mad.wide.u32 {lists}, {list}, 4, {lists};"));
    let first_tops = k.reg(RegClass::B64);
    k.line(format!("mad.wide.u32 {first_tops}, {top}, 4, {scores};"));
    k.line(format!("mad.wide.u32 {scores}, {begin}, 4, {scores};"));
    k.line(format!("mov.u32 {smem}, smem;"));
    let of_row = tops::PickedRow {
        thread,
        lane,
        warp,
        smem,
        visible,
        scores,
        tops: first_tops,
        table,
        list: lists,
        raised,
    };
    if long {
        tops::pick(&mut k, &of_row, "whole")?;
        k.label("whole")?;
    }
    // Each warp owns a run of whole lines, and its lanes walk them side by side.
    k.line(format!("add.u32 {tmp}, {visible}, 255;"));
    k.line(format!("shr.u32 {tmp}, {tmp}, 8;"));
    k.line(format!("shl.b32 {tmp}, {tmp}, 5;"));
    k.line(format!("mul.lo.u32 {start}, {warp}, {tmp};"));
    k.line(format!("add.u32 {end}, {start}, {tmp};"));
    k.line(format!("min.u32 {end}, {end}, {visible};"));
    k.line(format!("add.u32 {start}, {start}, {lane};"));
    k.line(format!("mov.u32 {need}, {PICKS};"));
    k.line(format!("mov.u32 {held}, 0;"));
    k.line(format!("setp.ne.u32 {bad}, {lane}, {lane};"));
    for pass in 0..4 {
        let k = &mut k;
        clear_digits(k, thread, smem);
        k.line(format!("mov.u32 {at}, {start};"));
        k.line(format!("setp.ge.u32 {skip}, {at}, {end};"));
        k.line(format!("@{skip} bra counted_{pass};"));
        k.line(format!("count_{pass}:"));
        k.line(format!("mad.wide.u32 {from}, {at}, 4, {scores};"));
        k.line(format!("ld.global.f32 {score}, [{from}];"));
        if pass == 0 {
            k.line(format!("testp.finite.f32 {finite}, {score};"));
            k.line(format!("not.pred {finite}, {finite};"));
            k.line(format!("or.pred {bad}, {bad}, {finite};"));
        }
        ordered(k, score, key);
        count_digit(k, (key, held), pass, smem, None);
        k.line(format!("add.u32 {at}, {at}, 32;"));
        k.line(format!("setp.lt.u32 {again}, {at}, {end};"));
        k.line(format!("@{again} bra count_{pass};"));
        k.line(format!("counted_{pass}:"));
        find_digit(k, &of_row, pass, need, held);
    }
    raise(&mut k, bad, raised);
    // `held` is the last score that the row takes, and `need` how many of its equals.
    let [above, same, larger, equals] = regs(&mut k, RegClass::B32);
    let [upper, inside] = regs(&mut k, RegClass::Pred);
    // A lane past the end takes nothing, but answers its warp.
    let ballots = |k: &mut KernelBuilder| {
        k.line(format!("setp.lt.u32 {inside}, {at}, {end};"));
        k.line(format!("mov.f32 {score}, 0f00000000;"));
        k.line(format!("mad.wide.u32 {from}, {at}, 4, {scores};"));
        k.line(format!("@{inside} ld.global.f32 {score}, [{from}];"));
        ordered(k, score, key);
        k.line(format!("setp.gt.and.u32 {taken}, {key}, {held}, {inside};"));
        k.line(format!("setp.eq.and.u32 {equal}, {key}, {held}, {inside};"));
        k.line(format!(
            "vote.sync.ballot.b32 {larger}, {taken}, 0xffffffff;"
        ));
        k.line(format!(
            "vote.sync.ballot.b32 {equals}, {equal}, 0xffffffff;"
        ));
    };
    let first = k.reg(RegClass::B32);
    k.line(format!("sub.u32 {first}, {start}, {lane};"));
    let walk = |k: &mut KernelBuilder, label: &str, body: &mut dyn FnMut(&mut KernelBuilder)| {
        let line = k.reg(RegClass::B32);
        k.line(format!("mov.u32 {line}, {first};"));
        k.line(format!("mov.u32 {at}, {start};"));
        k.line(format!("setp.ge.u32 {skip}, {line}, {end};"));
        k.line(format!("@{skip} bra {label}_done;"));
        k.line(format!("{label}:"));
        ballots(k);
        body(k);
        k.line(format!("add.u32 {at}, {at}, 32;"));
        k.line(format!("add.u32 {line}, {line}, 32;"));
        k.line(format!("setp.lt.u32 {again}, {line}, {end};"));
        k.line(format!("@{again} bra {label};"));
        k.line(format!("{label}_done:"));
    };
    k.line(format!("mov.u32 {above}, 0;"));
    k.line(format!("mov.u32 {same}, 0;"));
    walk(&mut k, "tally", &mut |k| {
        k.line(format!("popc.b32 {larger}, {larger};"));
        k.line(format!("popc.b32 {equals}, {equals};"));
        k.line(format!("add.u32 {above}, {above}, {larger};"));
        k.line(format!("add.u32 {same}, {same}, {equals};"));
    });
    k.line(format!("setp.eq.u32 {upper}, {lane}, 0;"));
    k.line(format!("mad.lo.u32 {tmp}, {warp}, 8, {smem};"));
    k.line(format!("@{upper} st.shared.u32 [{tmp}+1024], {above};"));
    k.line(format!("@{upper} st.shared.u32 [{tmp}+1028], {same};"));
    k.line("bar.sync 0;");
    // What the warps before this one took.
    k.line(format!("mov.u32 {above}, 0;"));
    k.line(format!("mov.u32 {same}, 0;"));
    for before in 0..7 {
        k.line(format!("setp.gt.u32 {upper}, {warp}, {before};"));
        for (total, at) in [(above, 0), (same, 4)] {
            k.line(format!(
                "ld.shared.u32 {count}, [{smem}+{}];",
                1024 + 8 * before + at
            ));
            k.line(format!("@{upper} add.u32 {total}, {total}, {count};"));
        }
    }
    let [below, place, rank, held] = regs(&mut k, RegClass::B32);
    k.line(format!("mov.u32 {below}, %lanemask_lt;"));
    walk(&mut k, "take", &mut |k| {
        k.line(format!("and.b32 {place}, {larger}, {below};"));
        k.line(format!("popc.b32 {place}, {place};"));
        k.line(format!("add.u32 {place}, {place}, {above};"));
        k.line(format!("and.b32 {rank}, {equals}, {below};"));
        k.line(format!("popc.b32 {rank}, {rank};"));
        k.line(format!("add.u32 {rank}, {rank}, {same};"));
        // An equal score is taken while its rank among them is short of the need.
        k.line(format!("setp.lt.and.u32 {equal}, {rank}, {need}, {equal};"));
        k.line(format!("or.pred {taken}, {taken}, {equal};"));
        k.line(format!("min.u32 {rank}, {rank}, {need};"));
        k.line(format!("add.u32 {place}, {place}, {rank};"));
        k.line(format!("shr.u32 {held}, {at}, {};", CACHE_BLOCK.ilog2()));
        k.line(format!("mad.wide.u32 {from}, {held}, 4, {table};"));
        k.line(format!("@{taken} ld.global.u32 {held}, [{from}];"));
        k.line(format!(
            "bfi.b32 {held}, {held}, {at}, {}, 28;",
            CACHE_BLOCK.ilog2()
        ));
        k.line(format!("mad.wide.u32 {from}, {place}, 4, {lists};"));
        k.line(format!("@{taken} st.global.u32 [{from}], {held};"));
        k.line(format!("popc.b32 {larger}, {larger};"));
        k.line(format!("popc.b32 {equals}, {equals};"));
        k.line(format!("add.u32 {above}, {above}, {larger};"));
        k.line(format!("add.u32 {same}, {same}, {equals};"));
    });
    k.finish()
}

/// Tiles of 32 positions that a row can have.
const TILES: usize = PICKS as usize / 32;
/// `2^(i/32)` rounded to binary64, less its share `i << 47` of the exponent.
const POWERS: [u64; 32] = [
    0x3ff0000000000000,
    0x3fefd9b0d3158574,
    0x3fefb5586cf9890f,
    0x3fef9301d0125b51,
    0x3fef72b83c7d517b,
    0x3fef54873168b9aa,
    0x3fef387a6e756238,
    0x3fef1e9df51fdee1,
    0x3fef06fe0a31b715,
    0x3feef1a7373aa9cb,
    0x3feedea64c123422,
    0x3feece086061892d,
    0x3feebfdad5362a27,
    0x3feeb42b569d4f82,
    0x3feeab07dd485429,
    0x3feea47eb03a5585,
    0x3feea09e667f3bcd,
    0x3fee9f75e8ec5f74,
    0x3feea11473eb0187,
    0x3feea589994cce13,
    0x3feeace5422aa0db,
    0x3feeb737b0cdc5e5,
    0x3feec49182a3f090,
    0x3feed503b23e255d,
    0x3feee89f995ad3ad,
    0x3feeff76f2fb5e47,
    0x3fef199bdd85529c,
    0x3fef3720dcef9069,
    0x3fef5818dcfba487,
    0x3fef7c97337b9b5f,
    0x3fefa4afa2a490da,
    0x3fefd0765b6e4540,
];
/// The cubic of `2^r` for `r` within a 64th of zero, from the highest power on, below its one.
const CUBIC: [u64; 3] = [
    0x3fac_6af8_4b91_2394,
    0x3fce_bfce_50fa_c4f3,
    0x3fe6_2e42_ff0c_52d6,
];
/// Adding it leaves a value's 32nds in the lowest bits of the sum.
const SHIFT: f64 = 6_755_399_441_055_744. / 32.;

/// `exp2f` of the FP32 value `x`, which is no larger than zero, in the C library's binary64 steps.
fn exp2(k: &mut KernelBuilder, x: Reg) -> Reg {
    power(k, x, 1.)
}

/// `2^(x * per)` of the FP32 value `x`, whose power is below 2^1000, in the C library's binary64 steps: 32 powers of two
/// and a cubic between them, rounded to FP32 once. `per` is one for its `exp2f` and `1 / ln 2` for its `expf`, which
/// fuses the product with the sum and the difference.
pub(super) fn power(k: &mut KernelBuilder, x: Reg, per: f64) -> Reg {
    let real = |v: f64| format!("0d{:016X}", v.to_bits());
    let [c3, c2, c1] = CUBIC.map(|bits| format!("0d{bits:016X}"));
    let [d, whole, r, square, high, low] = regs(k, RegClass::F64);
    let [turn, word, exponent] = regs(k, RegClass::B64);
    let [index, bit] = regs(k, RegClass::B32);
    let out = k.reg(RegClass::F32);
    // Everything below rounds to zero.
    k.line(format!(
        "max.f32 {out}, {x}, 0f{:08X};",
        (-160_f32).to_bits()
    ));
    k.line(format!("cvt.f64.f32 {d}, {out};"));
    k.line(format!(
        "fma.rn.f64 {whole}, {d}, {}, {};",
        real(per),
        real(SHIFT)
    ));
    k.line(format!("mov.b64 {turn}, {whole};"));
    k.line(format!("sub.rn.f64 {whole}, {whole}, {};", real(SHIFT)));
    k.line(format!("neg.f64 {whole}, {whole};"));
    k.line(format!("fma.rn.f64 {r}, {d}, {}, {whole};", real(per)));
    k.line(format!("cvt.u32.u64 {index}, {turn};"));
    // The table as a tree of choices, the lowest bit of the index first.
    let mut table: Vec<String> = POWERS.iter().map(|word| format!("0x{word:016x}")).collect();
    for level in 0..5 {
        let odd = k.reg(RegClass::Pred);
        k.line(format!("and.b32 {bit}, {index}, {};", 1 << level));
        k.line(format!("setp.ne.u32 {odd}, {bit}, 0;"));
        table = table
            .chunks(2)
            .map(|pair| {
                let chosen = k.reg(RegClass::B64);
                k.line(format!(
                    "selp.b64 {chosen}, {}, {}, {odd};",
                    pair[1], pair[0]
                ));
                chosen.to_string()
            })
            .collect();
    }
    k.line(format!("shl.b64 {exponent}, {turn}, 47;"));
    k.line(format!("add.u64 {word}, {}, {exponent};", table[0]));
    k.line(format!("fma.rn.f64 {high}, {r}, {c3}, {c2};"));
    k.line(format!("mul.rn.f64 {square}, {r}, {r};"));
    k.line(format!("fma.rn.f64 {low}, {r}, {c1}, {};", real(1.)));
    k.line(format!("fma.rn.f64 {low}, {high}, {square}, {low};"));
    k.line(format!("mov.b64 {d}, {word};"));
    k.line(format!("mul.rn.f64 {low}, {low}, {d};"));
    k.line(format!("cvt.rn.f32.f64 {out}, {low};"));
    out
}

/// One launch that folds the records of a group into its rows, from row `first` of the output on. Pass byte lengths in
/// record, mark, lane, output and slice order. Bind the output apart from the others.
#[must_use]
pub fn fold_grid(lanes: &[[u32; 4]], first: u32, buffers: [usize; 5]) -> Option<LaunchConfig> {
    let [_, records] = nano_group(lanes, first)?;
    let needs = [
        records.checked_mul(RECORD * 4)?,
        records * 8,
        lanes.len() * 16,
        (first as usize + lanes.len()).checked_mul(super::HEADS_BYTES)?,
        lanes.len() * 16 * 8,
    ];
    let fits = buffers
        .into_iter()
        .zip(needs)
        .all(|(has, needs)| has >= needs);
    fits.then_some(LaunchConfig {
        grid: [16, u32::try_from(lanes.len()).ok()?, 1],
        block: [32, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Fold the records of `nano_partial` in tile order, each weighed by its peak under the row's largest. Lanes are the
/// same. `whole` is one where the card holds every position of a row, whose output is then finished. Zero leaves the sums
/// that `combine_slice_records` takes from a rank. Either way the peak and the mass of each head go to the slices
/// `[rows,16,2]`. A peak that is not finite or a mass outside one to the tile's positions raises the word of the row. A row without
/// records leaves a zero mass and keeps its output.
/// # Errors
/// Invalid PTX program.
pub fn fold(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_fold")?;
    k.exact_block([32, 1, 1])?;
    for name in ["records", "marks", "lanes", "out", "slices", "raised"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["first", "whole"] {
        k.param(name, ArgKind::U32)?;
    }
    let records = k.ld_param("records")?;
    let marks = k.ld_param("marks")?;
    let lanes = k.ld_param("lanes")?;
    let out = k.ld_param("out")?;
    let slices = k.ld_param("slices")?;
    let raised = k.ld_param("raised")?;
    let base = k.ld_param("first")?;
    let whole = k.ld_param("whole")?;
    let [lane, head, row, off, selected, cap, list, record] = regs(&mut k, RegClass::B32);
    let [tiles, tile, room, from] = regs(&mut k, RegClass::B32);
    let [largest, total, weight, mass, end, scale, limit] = regs(&mut k, RegClass::F32);
    let [lead, test, bad, inside, finished] = regs(&mut k, RegClass::Pred);
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {head}, %ctaid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    k.line(format!("setp.eq.u32 {lead}, {lane}, 0;"));
    k.line(format!("mad.wide.u32 {lanes}, {row}, 16, {lanes};"));
    k.line(format!("mad.wide.u32 {raised}, {row}, 4, {raised};"));
    k.line(format!(
        "ld.global.v4.b32 {{{selected}, {cap}, {list}, {record}}}, [{lanes}];"
    ));
    k.line(format!("mad.lo.u32 {off}, {row}, 16, {head};"));
    k.line(format!("mad.wide.u32 {slices}, {off}, 8, {slices};"));
    k.line(format!("add.u32 {tiles}, {selected}, 31;"));
    k.line(format!("shr.u32 {tiles}, {tiles}, 5;"));
    k.line(format!("mov.f32 {largest}, 0f00000000;"));
    k.line(format!("mov.f32 {total}, 0f00000000;"));
    k.line(format!("setp.eq.u32 {test}, {tiles}, 0;"));
    k.line(format!("@{test} bra slice;"));
    k.line(format!("mad.lo.u32 {record}, {head}, {tiles}, {record};"));
    k.line(format!("mad.wide.u32 {marks}, {record}, 8, {marks};"));
    k.line(format!("mad.wide.u32 {marks}, {lane}, 8, {marks};"));
    k.line(format!(
        "mad.wide.u32 {records}, {record}, 1024, {records};"
    ));
    k.line(format!("mad.wide.u32 {records}, {lane}, 4, {records};"));
    k.line(format!("add.u32 {row}, {row}, {base};"));
    k.line(format!("mad.lo.u32 {off}, {row}, 16, {head};"));
    k.line(format!("mad.lo.u32 {off}, {off}, 256, {lane};"));
    k.line(format!("mad.wide.u32 {out}, {off}, 4, {out};"));
    // A lane weighs the tiles of its number in both runs of 32.
    k.line(format!("mov.b32 {largest}, 0f{:08X};", f32::MIN.to_bits()));
    k.line(format!("setp.ne.u32 {bad}, {lane}, {lane};"));
    let held: [[Reg; 2]; TILES / 32] = std::array::from_fn(|run| {
        let [peak, mass] = regs(&mut k, RegClass::F32);
        k.line(format!("mov.b32 {peak}, 0f{:08X};", f32::MIN.to_bits()));
        k.line(format!("mov.f32 {mass}, 0f3f800000;"));
        k.line(format!("add.u32 {tile}, {lane}, {};", 32 * run));
        k.line(format!("setp.lt.u32 {inside}, {tile}, {tiles};"));
        k.line(format!(
            "@{inside} ld.global.f32 {peak}, [{marks}+{}];",
            256 * run
        ));
        k.line(format!(
            "@{inside} ld.global.f32 {mass}, [{marks}+{}];",
            256 * run + 4
        ));
        // The mass of a tile lies between one and its positions.
        k.line(format!("shl.b32 {room}, {tile}, 5;"));
        k.line(format!("sub.u32 {room}, {selected}, {room};"));
        k.line(format!("min.u32 {room}, {room}, 32;"));
        k.line(format!("cvt.rn.f32.u32 {limit}, {room};"));
        k.line(format!("testp.finite.f32 {test}, {peak};"));
        k.line(format!(
            "setp.ge.and.f32 {test}, {mass}, 0f3f800000, {test};"
        ));
        k.line(format!("setp.le.and.f32 {test}, {mass}, {limit}, {test};"));
        k.line(format!("not.pred {test}, {test};"));
        k.line(format!("and.pred {test}, {test}, {inside};"));
        k.line(format!("or.pred {bad}, {bad}, {test};"));
        k.line(format!("max.f32 {largest}, {largest}, {peak};"));
        [peak, mass]
    });
    raise(&mut k, bad, raised);
    for step in [16, 8, 4, 2, 1] {
        let other = k.reg(RegClass::F32);
        k.line(format!(
            "shfl.sync.bfly.b32 {other}, {largest}, {step}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("max.f32 {largest}, {largest}, {other};"));
    }
    let weights = held.map(|[peak, _]| {
        let x = k.reg(RegClass::F32);
        k.line(format!("sub.rn.f32 {x}, {peak}, {largest};"));
        k.line(format!(
            "mul.rn.f32 {x}, {x}, 0f{:08X};",
            std::f32::consts::LOG2_E.to_bits()
        ));
        exp2(&mut k, x)
    });
    // A single tile is a slice as it is, so its sums start at the zero that changes no sign.
    let start = k.reg(RegClass::F32);
    k.line(format!("setp.eq.u32 {test}, {tiles}, 1;"));
    k.line(format!("selp.f32 {start}, 0f80000000, 0f00000000, {test};"));
    let sums: [Reg; 8] = regs(&mut k, RegClass::F32);
    let values: [Reg; 8] = regs(&mut k, RegClass::F32);
    for sum in sums {
        k.line(format!("mov.f32 {sum}, {start};"));
    }
    k.line(format!("mov.u32 {tile}, 0;"));
    k.line("next_tile:");
    k.line(format!("setp.ge.u32 {test}, {tile}, 32;"));
    k.line(format!("and.b32 {from}, {tile}, 31;"));
    for (dst, [first, second]) in [(weight, weights), (mass, held.map(|[_, mass]| mass))] {
        k.line(format!("selp.f32 {dst}, {second}, {first}, {test};"));
        k.line(format!(
            "shfl.sync.idx.b32 {dst}, {dst}, {from}, 0x1f, 0xffffffff;"
        ));
    }
    k.line(format!("fma.rn.f32 {total}, {weight}, {mass}, {total};"));
    for (i, value) in values.iter().enumerate() {
        k.line(format!("ld.global.f32 {value}, [{records}+{}];", i * 128));
    }
    for (sum, value) in sums.iter().zip(values) {
        k.line(format!("fma.rn.f32 {sum}, {weight}, {value}, {sum};"));
    }
    k.line(format!("add.u64 {records}, {records}, 1024;"));
    k.line(format!("add.u32 {tile}, {tile}, 1;"));
    k.line(format!("setp.lt.u32 {test}, {tile}, {tiles};"));
    k.line(format!("@{test} bra next_tile;"));
    // A finished row adds the positive zero of the last fold, whose only weight is one, and divides by its mass.
    k.line(format!("setp.ne.u32 {finished}, {whole}, 0;"));
    k.line(format!(
        "selp.f32 {end}, 0f00000000, 0f80000000, {finished};"
    ));
    k.line(format!("rcp.rn.f32 {scale}, {total};"));
    k.line(format!(
        "selp.f32 {scale}, {scale}, 0f3f800000, {finished};"
    ));
    for (i, sum) in sums.iter().enumerate() {
        k.line(format!("add.rn.f32 {sum}, {sum}, {end};"));
        k.line(format!("mul.rn.f32 {sum}, {scale}, {sum};"));
        k.line(format!("st.global.f32 [{out}+{}], {sum};", i * 128));
    }
    k.line("slice:");
    k.line(format!("@{lead} st.global.f32 [{slices}], {largest};"));
    k.line(format!("@{lead} st.global.f32 [{slices}+4], {total};"));
    k.finish()
}

#[cfg(test)]
mod tests;
