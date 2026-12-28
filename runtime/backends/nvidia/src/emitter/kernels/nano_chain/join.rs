// =============================================================================
// File: join.rs
// Description: The jobs of a Nano chain for the model's prediction head: what goes into its projection, and the readouts that rows leave for it.
// Example: join(k, &frame)?; leave(k, &frame)?;
// =============================================================================

//! The head reads a token's embedding beside the target's readout of the row before it, each divided by the root of its mean
//! square and under gains of its own (`tenta_schedule::nemochonk::mtp_hidden`). A readout is the normed
//! row that goes to the output matrix, under that norm's gains. It lies at the same place of every card, whose streams are the
//! same.

use super::*;

/// The numbers of a side that a thread has.
const HELD: usize = WIDTH as usize / THREADS as usize;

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

/// Leave the readout of a row where its header says, nowhere where it says nothing: the row that the output matrix reads, normed
/// with its gains, which is what the head's definition takes from the model and from itself.
///
/// `A`: the first row's numbers behind the last read, not yet divided by the root of their mean square, and the energies of the
/// rows. `N`: the row.
pub(super) fn leave(k: &mut KernelBuilder, at: &Frame) -> Result<(), EmitError> {
    let [numbers, energies] = [0, 1].map(|i| at.address(k, field::A[i]));
    let row = at.number(k, field::N[0]);
    let past = k.reg(RegClass::Pred);
    put!(k, "setp.ge.u32 {past}, {row}, {};", at.rows);
    put!(k, "@{past} bra.uni over;");
    let to = named(k, at, row, row::LEAVES);
    put!(k, "setp.eq.u64 {past}, {to}, 0;");
    put!(k, "@{past} bra.uni over;");
    let energies = place(k, energies, row, 4 * TILES as usize);
    let energies = super::energies(k, at, energies);
    let from = place(k, numbers, row, 4 * WIDTH as usize);
    let from = place(k, from, at.thread, 4);
    let to = place(k, to, at.thread, 4);
    let values: [Reg; HELD] = regs(k, RegClass::F32);
    for (t, value) in values.iter().enumerate() {
        put!(k, "ld.global.f32 {value}, [{from}+{}];", 256 * t);
    }
    let turn = factor(k, energies);
    for (t, value) in values.iter().enumerate() {
        put!(k, "mul.rn.f32 {value}, {value}, {turn};");
        put!(k, "st.global.f32 [{to}+{}], {value};", 256 * t);
    }
    Ok(())
}
