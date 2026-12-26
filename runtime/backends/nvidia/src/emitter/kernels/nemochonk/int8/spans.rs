// =============================================================================
// File: spans.rs
// Description: A copy of a Q8_0 matrix with one scale for 128 columns, how a card writes it and how the INT8 tile reads it.
// Example: let kernel = int8_spans(target)?;
// =============================================================================

//! The four blocks of a `Q8_0` span have four scales, so their integers must become floats one by one. A copy whose span
//! has one scale keeps the integer over all 128 columns, and its codes lie in the order that the matrix instruction takes
//! ([`int8_place`](super::int8_place)), so a lane loads them with one instruction and packs nothing.
//!
//! **Numerics.** The span's values `code * scale` are rounded a second time, as a prompt's activations are: the scale is
//! `w = m / 127`, `m` the largest magnitude, and the codes are the values times `127 / m`, to the nearest, ties to even. A
//! span's dot product `s` over an activation span of scale `d` enters the sum as `fma(f32(s) * w, d, sum)`.
//!
//! **Layout.** A unit is 256 columns: their codes, two FP32 scales and eight zeros, as many bytes as the
//! file has for them.

use super::{CODED, Int8Codes, MOST_BLOCKS, ROWS, WARPS, lane_codes, place};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Bytes of a unit, here and in the file.
pub(super) const UNIT: u32 = 272;

/// The launch of [`int8_spans`] over a matrix of `columns`, whole units of them, and `rows`.
#[must_use]
pub fn int8_spans_grid([columns, rows]: [u32; 2]) -> Option<LaunchConfig> {
    (columns > 0 && columns.is_multiple_of(CODED) && (1..=MOST_BLOCKS).contains(&rows)).then_some(
        LaunchConfig {
            grid: [columns.div_ceil(CODED * WARPS), rows, 1],
            block: [32, WARPS, 1],
            dynamic_shared_bytes: 0,
        },
    )
}

/// Write the copy of a `Q8_0` matrix. Bind `weights`, the file's rows, and `out`, as many bytes at a multiple of 16, then
/// the columns of a row.
/// # Errors
/// Invalid PTX.
pub fn int8_spans(target: Target) -> Result<PtxKernel, EmitError> {
    let mut builder = KernelBuilder::new(target, "nano_int8_spans")?;
    let k = &mut builder;
    k.exact_block([32, WARPS, 1])?;
    for name in ["weights", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("columns", ArgKind::U32)?;
    let weights = k.ld_param("weights")?;
    let out = k.ld_param("out")?;
    let columns = k.ld_param("columns")?;
    let [lane, block, t, unit, units, tmp] = [0; 6].map(|_| k.reg(RegClass::B32));
    let p = k.reg(RegClass::Pred);
    // a warp has a unit
    k.line(format!("mov.u32 {tmp}, %ctaid.x;"));
    k.line(format!("mov.u32 {unit}, %tid.y;"));
    k.line(format!("mad.lo.u32 {unit}, {tmp}, {WARPS}, {unit};"));
    k.line(format!("shr.u32 {units}, {columns}, {};", CODED.ilog2()));
    k.line(format!("setp.ge.u32 {p}, {unit}, {units};"));
    k.line(format!("@{p} ret;"));
    k.line(format!("mov.u32 {tmp}, %ctaid.y;"));
    k.line(format!("mad.lo.u32 {unit}, {tmp}, {units}, {unit};"));
    for at in [weights, out] {
        k.line(format!("mad.wide.u32 {at}, {unit}, {UNIT}, {at};"));
    }
    // a lane has four neighbouring columns of either half of a block of 32
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("shr.u32 {block}, {lane}, 2;"));
    k.line(format!("and.b32 {t}, {lane}, 3;"));
    k.line(format!("mad.wide.u32 {weights}, {block}, 34, {weights};"));
    let (half, scale) = (k.reg(RegClass::B16), k.reg(RegClass::F32));
    k.line(format!("ld.global.b16 {half}, [{weights}];"));
    k.line(format!("cvt.f32.f16 {scale}, {half};"));
    k.line(format!("mad.wide.u32 {weights}, {t}, 4, {weights};"));
    let values = [2, 18].map(|behind| {
        [0, 1, 2, 3].map(|i| {
            let (byte, value) = (k.reg(RegClass::B32), k.reg(RegClass::F32));
            k.line(format!("ld.global.s8 {byte}, [{weights}+{}];", behind + i));
            k.line(format!("cvt.rn.f32.s32 {value}, {byte};"));
            k.line(format!("mul.rn.f32 {value}, {value}, {scale};"));
            value
        })
    });
    let ([_, scale], words) = lane_codes(k, Int8Codes::Eight, values);
    k.line(format!("mad.lo.u32 {tmp}, {block}, 32, 0;"));
    k.line(format!("mad.lo.u32 {tmp}, {t}, 4, {tmp};"));
    let (at, to) = (place(k, tmp), k.reg(RegClass::B64));
    k.line(format!("mad.wide.u32 {to}, {at}, 1, {out};"));
    for (piece, word) in words.into_iter().enumerate() {
        k.line(format!("st.global.b32 [{to}+{}], {};", 16 * piece, word[0]));
    }
    // the first lane of either span stores its scale
    k.line(format!("shr.u32 {tmp}, {lane}, 4;"));
    k.line(format!("mad.wide.u32 {to}, {tmp}, 4, {out};"));
    k.line(format!("and.b32 {tmp}, {lane}, 15;"));
    k.line(format!("setp.eq.u32 {p}, {tmp}, 0;"));
    k.line(format!("mov.u32 {tmp}, 0;"));
    k.line(format!("@{p} st.global.f32 [{to}+{CODED}], {scale};"));
    k.line(format!("@{p} st.global.b32 [{to}+{}], {tmp};", CODED + 8));
    k.line("ret;");
    builder.finish()
}

/// Where a lane loads its fragments of a stage of the copy: the piece of its row of eight.
pub(super) struct SpanReader {
    at: Reg,
}

impl SpanReader {
    /// The place of a lane whose warp's rows begin at `tiled` in a stage's shared memory, `pitch` bytes apart.
    pub(super) fn new(k: &mut KernelBuilder, [lane, tiled]: [Reg; 2], pitch: u32) -> Self {
        let [at, tmp] = [0; 2].map(|_| k.reg(RegClass::B32));
        k.line(format!("and.b32 {tmp}, {lane}, 7;"));
        k.line(format!("mad.lo.u32 {at}, {tmp}, {pitch}, {tiled};"));
        k.line(format!("bfe.u32 {tmp}, {lane}, 3, 1;"));
        k.line(format!(
            "mad.lo.u32 {at}, {tmp}, {}, {at};",
            ROWS / 2 * pitch
        ));
        k.line(format!("shr.u32 {tmp}, {lane}, 4;"));
        k.line(format!("mad.lo.u32 {at}, {tmp}, 16, {at};"));
        Self { at }
    }

    /// The codes of the stage at `buffer` as the four products of a span take them, and the scales of the lane's rows `g`
    /// and `g + 8`: `scales` is where the piece of row `g` lies, `odd` whether the stage is its unit's second.
    pub(super) fn read(
        &self,
        k: &mut KernelBuilder,
        [buffer, scales, odd]: [Reg; 3],
        pitch: u32,
    ) -> ([[Reg; 4]; 4], [Reg; 2]) {
        let at = k.reg(RegClass::B32);
        k.line(format!("add.u32 {at}, {buffer}, {};", self.at));
        let codes = [0, 32, 64, 96].map(|behind| {
            let four = [0; 4].map(|_| k.reg(RegClass::B32));
            let [a, b, c, d] = four;
            k.line(format!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{a}, {b}, {c}, {d}}}, [{at}+{behind}];"
            ));
            four
        });
        k.line(format!("mad.lo.u32 {at}, {odd}, 4, {scales};"));
        let scales = [0, ROWS / 2 * pitch].map(|down| {
            let scale = k.reg(RegClass::F32);
            k.line(format!("ld.shared.f32 {scale}, [{at}+{down}];"));
            scale
        });
        (codes, scales)
    }
}
