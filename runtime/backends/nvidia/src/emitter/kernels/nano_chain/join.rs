// =============================================================================
// File: join.rs
// Description: The jobs of a Nano chain for the model's prediction head: what goes into its projection, and the readouts that rows leave for it.
// Example: join(k, &frame)?; leave(k, &frame)?;
// =============================================================================

//! The head reads a token's embedding beside the target's readout of the row before it, each divided by the root of its mean
//! square and under gains of its own (`tenta_schedule::nemochonk::mtp_hidden`). A readout is what the last read of the streams
//! gives before its gains. It lies at the same place of every card, whose streams are the same.

use super::*;

/// The numbers of a side that a thread has.
const HELD: usize = WIDTH as usize / THREADS as usize;
/// Those that it takes at a time from three streams.
const STEP: usize = 16;

/// The address in a field of the pass's header of row `row`.
fn named(k: &mut KernelBuilder, at: &Frame, row: Reg, field: usize) -> Reg {
    let own = place(k, at.header, row, ROW);
    let to = k.reg(RegClass::B64);
    put!(
        k,
        "ld.global.u64 {to}, [{own}+{}];",
        MOST_ROWS * RUN + field
    );
    to
}

/// Norm one side of a row of the head and round it to codes, [`HELD`] tiles a warp.
///
/// `A`: the first row's embedding, the side's gains, the codes and the scales of the side's first tile in the row. `N`: the row and
/// the side: zero is the embedding, one the readout, for which a row that names none has zeros.
pub(super) fn join(k: &mut KernelBuilder, at: &Frame) -> Result<(), EmitError> {
    let [embeddings, gains, codes, scales] = [0, 1, 2, 3].map(|i| at.address(k, field::A[i]));
    let [row, side] = [0, 1].map(|i| at.number(k, field::N[i]));
    let rows = at.rows;
    let [past, leads, reads, none] = regs(k, RegClass::Pred);
    put!(k, "setp.ge.u32 {past}, {row}, {rows};");
    put!(k, "@{past} bra.uni over;");
    put!(k, "setp.eq.u32 {leads}, {}, 0;", at.lane);
    put!(k, "setp.ne.u32 {reads}, {side}, 0;");
    let before = named(k, at, row, row::BEFORE);
    let from = place(k, embeddings, row, 4 * WIDTH as usize);
    put!(k, "selp.b64 {from}, {before}, {from}, {reads};");
    put!(k, "setp.eq.u64 {none}, {from}, 0;");
    let from = place(k, from, at.thread, 4);
    let gain_at = place(k, gains, at.thread, 4);
    let values: [Reg; HELD] = regs(k, RegClass::F32);
    let gains: [Reg; HELD] = regs(k, RegClass::F32);
    for (t, (value, gain)) in values.iter().zip(&gains).enumerate() {
        put!(k, "mov.f32 {value}, 0f00000000;");
        put!(k, "@!{none} ld.global.f32 {value}, [{from}+{}];", 256 * t);
        put!(k, "ld.global.f32 {gain}, [{gain_at}+{}];", 256 * t);
    }
    let energy = k.reg(RegClass::F32);
    put!(k, "mov.f32 {energy}, 0f00000000;");
    for value in values {
        put!(k, "fma.rn.f32 {energy}, {value}, {value}, {energy};");
    }
    warp_sum(k, energy);
    let other = other_warp(k, at, &[energy]);
    put!(k, "add.rn.f32 {energy}, {energy}, {};", other[0]);
    put!(
        k,
        "mul.rn.f32 {energy}, {energy}, 0f{:08X};",
        bits(1. / WIDTH as f32)
    );
    put!(k, "add.rn.f32 {energy}, {energy}, 0f{:08X};", bits(1e-5));
    put!(k, "sqrt.rn.f32 {energy}, {energy};");
    put!(k, "div.rn.f32 {energy}, 0f3f800000, {energy};");
    let to = place(k, codes, at.warp, TILE_CODES);
    let to = cell(k, to, at.lane);
    let scale_at = place(k, scales, at.warp, TILE_SCALES);
    for (t, (value, gain)) in values.into_iter().zip(gains).enumerate() {
        put!(k, "mul.rn.f32 {value}, {value}, {energy};");
        put!(k, "mul.rn.f32 {value}, {value}, {gain};");
        let most = k.reg(RegClass::F32);
        put!(k, "abs.f32 {most}, {value};");
        warp_most(k, most);
        let rounding = Rounding::of(k, most);
        let two = rounding.codes(k, value);
        let own = k.reg(RegClass::B64);
        put!(k, "add.u64 {own}, {to}, {};", 2 * TILE_CODES * t);
        store_codes(k, "", two, own);
        put!(
            k,
            "@{leads} st.global.f32 [{scale_at}+{}], {};",
            2 * TILE_SCALES * t,
            rounding.scale
        );
    }
    Ok(())
}

/// Leave the readout of a row where its header says, nowhere where it says nothing.
///
/// `A`: the streams and the constants of the read. `N`: the row.
pub(super) fn leave(k: &mut KernelBuilder, at: &Frame) -> Result<(), EmitError> {
    let [streams, reads] = [0, 1].map(|i| at.address(k, field::A[i]));
    let row = at.number(k, field::N[0]);
    let rows = at.rows;
    let past = k.reg(RegClass::Pred);
    put!(k, "setp.ge.u32 {past}, {row}, {rows};");
    put!(k, "@{past} bra.uni over;");
    let to = named(k, at, row, row::LEAVES);
    put!(k, "setp.eq.u64 {past}, {to}, 0;");
    put!(k, "@{past} bra.uni over;");
    let weights: [Reg; 3] = regs(k, RegClass::F32);
    for (j, weight) in weights.iter().enumerate() {
        put!(k, "ld.global.f32 {weight}, [{reads}+{}];", 4 * j);
    }
    let from = place(k, streams, row, STREAMS);
    let from = place(k, from, at.thread, 4);
    let to = place(k, to, at.thread, 4);
    for first in (0..HELD).step_by(STEP) {
        let values: [[Reg; 3]; STEP] = std::array::from_fn(|_| regs(k, RegClass::F32));
        for (t, own) in values.iter().enumerate() {
            for (stream, value) in own.iter().enumerate() {
                let far = stream * 4 * WIDTH as usize + 256 * (first + t);
                put!(k, "ld.global.f32 {value}, [{from}+{far}];");
            }
        }
        for (t, [a, b, c]) in values.into_iter().enumerate() {
            put!(k, "mul.rn.f32 {a}, {}, {a};", weights[0]);
            put!(k, "fma.rn.f32 {a}, {}, {b}, {a};", weights[1]);
            put!(k, "fma.rn.f32 {a}, {}, {c}, {a};", weights[2]);
            put!(k, "st.global.f32 [{to}+{}], {a};", 256 * (first + t));
        }
    }
    Ok(())
}
