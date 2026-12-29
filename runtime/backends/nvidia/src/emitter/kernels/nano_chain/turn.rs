// =============================================================================
// File: turn.rs
// Description: The jobs of a Nano chain that turn the streams, activate a pair's hidden units and norm the experts' latent row.
// Example: turn(k, &frame)?; activate(k, &frame)?; latent(k, &frame)?;
// =============================================================================

use super::*;

/// The bytes of the streams of a row, and of a read's constants: the three weights, a free word and the gains.
pub const STREAMS: usize = 3 * 4 * WIDTH as usize;
pub const READ: usize = 16 + 4 * WIDTH as usize;
/// The tiles of a warp of a turn, and those of its job.
const HELD: usize = 4;
pub const TURN_TILES: usize = 2 * HELD;

/// Take an update into the streams of up to [`BATCH`] rows and read them for the next products, over [`TURN_TILES`] tiles.
///
/// `A`: the streams, the update's first part, the writer's nine weights and three gains, the constants of the reads, what they
/// leave ([`ReadPlaces`]), and the row to begin with or a second update (none: zero). `N`: the [`turn_flag`]s, the first row,
/// the first tile, the bytes between two parts, two rows of them and two rows of the second update.
pub(super) fn turn(k: &mut KernelBuilder, at: &Frame) -> Result<(), EmitError> {
    let [streams, parts, mix, reads, places, extra] = field::A.map(|own| at.address(k, own));
    let n: [Reg; 6] = std::array::from_fn(|i| at.number(k, field::N[i]));
    let [flags, first, tile, part_step, row_step, extra_step] = n;
    let rows = at.rows;
    let [begins, writes, twice, fresh, more, has_extra] = regs(k, RegClass::Pred);
    let [tmp, own_tile] = regs(k, RegClass::B32);
    for (test, bit) in [
        (begins, turn_flag::BEGINS),
        (writes, turn_flag::WRITES),
        (twice, turn_flag::TWICE),
        (fresh, turn_flag::FRESH),
    ] {
        put!(k, "and.b32 {tmp}, {flags}, {bit};");
        put!(k, "setp.ne.u32 {test}, {tmp}, 0;");
    }
    put!(k, "setp.ne.u64 {has_extra}, {extra}, 0;");
    put!(k, "mad.lo.u32 {own_tile}, {}, {HELD}, {tile};", at.warp);
    // the lane's column of the warp's first tile
    let column = k.reg(RegClass::B32);
    put!(k, "mad.lo.u32 {column}, {own_tile}, 32, {};", at.lane);
    let weights: [Reg; 12] = regs(k, RegClass::F32);
    for (i, pair) in weights.as_chunks::<4>().0.iter().enumerate() {
        put!(
            k,
            "@{writes} ld.global.v4.f32 {{{}, {}, {}, {}}}, [{mix}+{}];",
            pair[0],
            pair[1],
            pair[2],
            pair[3],
            16 * i
        );
    }
    let read: [[Reg; 3]; 2] = std::array::from_fn(|_| regs(k, RegClass::F32));
    let gains: [[Reg; HELD]; 2] = std::array::from_fn(|_| regs(k, RegClass::F32));
    let gain_at = place(k, reads, column, 4);
    for (side, (read, gains)) in read.iter().zip(&gains).enumerate() {
        let guard = if side == 0 {
            String::new()
        } else {
            format!("@{twice} ")
        };
        for (j, weight) in read.iter().enumerate() {
            put!(
                k,
                "{guard}ld.global.f32 {weight}, [{reads}+{}];",
                side * READ + 4 * j
            );
        }
        for (t, gain) in gains.iter().enumerate() {
            put!(
                k,
                "{guard}ld.global.f32 {gain}, [{gain_at}+{}];",
                side * READ + 16 + 128 * t
            );
        }
    }
    let row = k.reg(RegClass::B32);
    let left = k.reg(RegClass::B32);
    put!(k, "mov.u32 {row}, {first};");
    put!(k, "mov.u32 {left}, {BATCH};");
    k.label("turn_row")?;
    put!(k, "setp.lt.u32 {more}, {row}, {rows};");
    put!(k, "@!{more} bra.uni turned;");
    let own = place(k, streams, row, STREAMS);
    let own = place(k, own, column, 4);
    let old: [[Reg; HELD]; 3] = std::array::from_fn(|_| regs(k, RegClass::F32));
    put!(k, "@{begins} bra.uni turn_begins;");
    for (stream, old) in old.iter().enumerate() {
        for (t, old) in old.iter().enumerate() {
            put!(k, "mov.f32 {old}, 0f00000000;");
            put!(
                k,
                "@!{fresh} ld.global.f32 {old}, [{own}+{}];",
                stream * 4 * WIDTH as usize + 128 * t
            );
        }
    }
    put!(k, "@!{writes} bra.uni turn_reads;");
    {
        let pieces: [[Reg; HELD]; 4] = std::array::from_fn(|_| regs(k, RegClass::F32));
        let from = step(k, parts, row, row_step);
        let from = place(k, from, column, 4);
        for (part, piece) in pieces.iter().enumerate() {
            if part > 0 {
                put!(k, "mad.wide.u32 {from}, {part_step}, 1, {from};");
            }
            for (t, value) in piece.iter().enumerate() {
                put!(k, "ld.global.f32 {value}, [{from}+{}];", 128 * t);
            }
        }
        let second: [Reg; HELD] = regs(k, RegClass::F32);
        let beside = step(k, extra, row, extra_step);
        let beside = place(k, beside, column, 4);
        for (t, value) in second.iter().enumerate() {
            put!(k, "mov.f32 {value}, 0f00000000;");
            put!(
                k,
                "@{has_extra} ld.global.f32 {value}, [{beside}+{}];",
                128 * t
            );
        }
        for t in 0..HELD {
            let [a, b, c, d] = [pieces[0][t], pieces[1][t], pieces[2][t], pieces[3][t]];
            put!(k, "add.rn.f32 {a}, {a}, {b};");
            put!(k, "add.rn.f32 {c}, {c}, {d};");
            put!(k, "add.rn.f32 {a}, {a}, {c};");
            put!(k, "add.rn.f32 {a}, {a}, {};", second[t]);
            let new: [Reg; 3] = regs(k, RegClass::F32);
            for (to, new) in new.iter().enumerate() {
                put!(k, "mul.rn.f32 {new}, {}, {};", weights[3 * to], old[0][t]);
                for from in 1..3 {
                    put!(
                        k,
                        "fma.rn.f32 {new}, {}, {}, {new};",
                        weights[3 * to + from],
                        old[from][t]
                    );
                }
                put!(k, "fma.rn.f32 {new}, {}, {a}, {new};", weights[9 + to]);
            }
            for (from, new) in new.iter().enumerate() {
                put!(k, "mov.f32 {}, {new};", old[from][t]);
            }
        }
    }
    put!(k, "bra.uni turn_writes;");
    k.label("turn_begins")?;
    {
        let from = step(k, extra, row, extra_step);
        let from = place(k, from, column, 4);
        for (t, value) in old[0].iter().enumerate() {
            put!(k, "ld.global.f32 {value}, [{from}+{}];", 128 * t);
        }
        for (t, first) in old[0].iter().enumerate() {
            for stream in &old[1..] {
                put!(k, "mov.f32 {}, {first};", stream[t]);
            }
        }
    }
    k.label("turn_writes")?;
    for (stream, old) in old.iter().enumerate() {
        for (t, value) in old.iter().enumerate() {
            put!(
                k,
                "st.global.f32 [{own}+{}], {value};",
                stream * 4 * WIDTH as usize + 128 * t
            );
        }
    }
    k.label("turn_reads")?;
    // where the row's codes, scales, energies and numbers go
    let [group, line] = regs(k, RegClass::B32);
    put!(k, "shr.u32 {group}, {row}, 3;");
    put!(k, "and.b32 {line}, {row}, 7;");
    put!(k, "mad.lo.u32 {tmp}, {group}, {TILES}, {own_tile};");
    let codes = place(k, places, tmp, TILE_CODES);
    let codes = place(k, codes, line, CELL as usize);
    let codes = cell(k, codes, at.lane);
    let scales = place(k, places, tmp, TILE_SCALES);
    let scales = place(k, scales, line, 4);
    put!(k, "mad.lo.u32 {tmp}, {row}, {TILES}, {own_tile};");
    let energies = place(k, places, tmp, 4);
    put!(k, "mad.lo.u32 {tmp}, {row}, {WIDTH}, {column};");
    let numbers = place(k, places, tmp, 4);
    let leads = k.reg(RegClass::Pred);
    put!(k, "setp.eq.u32 {leads}, {}, 0;", at.lane);
    for (side, (read, gains)) in read.iter().zip(&gains).enumerate() {
        if side == 1 {
            put!(k, "@!{twice} bra.uni turn_next;");
        }
        let far = side * ReadPlaces::BYTES;
        for t in 0..HELD {
            let [value, energy, most] = regs(k, RegClass::F32);
            put!(k, "mul.rn.f32 {value}, {}, {};", read[0], old[0][t]);
            for stream in 1..3 {
                put!(
                    k,
                    "fma.rn.f32 {value}, {}, {}, {value};",
                    read[stream],
                    old[stream][t]
                );
            }
            put!(k, "mul.rn.f32 {energy}, {value}, {value};");
            warp_sum(k, energy);
            put!(
                k,
                "@{leads} st.global.f32 [{energies}+{}], {energy};",
                far + ReadPlaces::ENERGIES + 4 * t
            );
            put!(k, "mul.rn.f32 {value}, {value}, {};", gains[t]);
            put!(
                k,
                "st.global.f32 [{numbers}+{}], {value};",
                far + ReadPlaces::ROWS + 128 * t
            );
            put!(k, "abs.f32 {most}, {value};");
            warp_most(k, most);
            let rounding = Rounding::of(k, most);
            put!(
                k,
                "@{leads} st.global.f32 [{scales}+{}], {};",
                far + ReadPlaces::SCALES + TILE_SCALES * t,
                rounding.scale
            );
            let two = rounding.codes(k, value);
            let to = k.reg(RegClass::B64);
            put!(
                k,
                "add.u64 {to}, {codes}, {};",
                far + ReadPlaces::CODES + TILE_CODES * t
            );
            store_codes(k, "", two, to);
        }
    }
    k.label("turn_next")?;
    put!(k, "add.u32 {row}, {row}, 1;");
    put!(k, "sub.u32 {left}, {left}, 1;");
    put!(k, "setp.ne.u32 {more}, {left}, 0;");
    put!(k, "@{more} bra.uni turn_row;");
    k.label("turned")?;
    Ok(())
}

/// Add the pieces of 64 rows of a product for up to [`BATCH`] rows of the pass, divide them by the root mean square of the row
/// that went in, activate them if asked and round them to codes.
///
/// `A`: the first piece, the energies of the rows, the codes and the scales of the job's first tile. `N`: whether
/// to activate, the first row, the bytes between two of them and between two rows, and between two
/// groups of codes and of scales.
pub(super) fn activate(k: &mut KernelBuilder, at: &Frame) -> Result<(), EmitError> {
    let [pieces, energies, codes, scales] = [0, 1, 2, 3].map(|i| at.address(k, field::A[i]));
    let n: [Reg; 6] = std::array::from_fn(|i| at.number(k, field::N[i]));
    let [active, first, piece_step, row_step, codes_step, scales_step] = n;
    let rows = at.rows;
    let [does, leads, more] = regs(k, RegClass::Pred);
    put!(k, "setp.ne.u32 {does}, {active}, 0;");
    put!(k, "setp.eq.u32 {leads}, {}, 0;", at.lane);
    let [row, left, group, line] = regs(k, RegClass::B32);
    put!(k, "mov.u32 {row}, {first};");
    put!(k, "mov.u32 {left}, {BATCH};");
    k.label("active_row")?;
    put!(k, "setp.lt.u32 {more}, {row}, {rows};");
    put!(k, "@!{more} bra.uni activated;");
    let own = place(k, energies, row, 4 * TILES as usize);
    let own = super::energies(k, at, own);
    let from = step(k, pieces, row, row_step);
    let from = place(k, from, at.thread, 4);
    let lines = piece_lines(k, from, piece_step);
    let value = super::pieces(k, &lines, 0);
    let turn = factor(k, own);
    let value = pieces_sum(k, value);
    put!(k, "mul.rn.f32 {value}, {value}, {turn};");
    put!(k, "@!{does} bra.uni active_done;");
    activated(k, value);
    k.label("active_done")?;
    let most = k.reg(RegClass::F32);
    put!(k, "abs.f32 {most}, {value};");
    warp_most(k, most);
    let rounding = Rounding::of(k, most);
    put!(k, "shr.u32 {group}, {row}, 3;");
    put!(k, "and.b32 {line}, {row}, 7;");
    let to = step(k, codes, group, codes_step);
    let to = place(k, to, at.warp, TILE_CODES);
    let to = place(k, to, line, CELL as usize);
    let to = cell(k, to, at.lane);
    let two = rounding.codes(k, value);
    store_codes(k, "", two, to);
    let to = step(k, scales, group, scales_step);
    let to = place(k, to, at.warp, TILE_SCALES);
    let to = place(k, to, line, 4);
    put!(k, "@{leads} st.global.f32 [{to}], {};", rounding.scale);
    put!(k, "add.u32 {row}, {row}, 1;");
    put!(k, "sub.u32 {left}, {left}, 1;");
    put!(k, "setp.ne.u32 {more}, {left}, 0;");
    put!(k, "@{more} bra.uni active_row;");
    k.label("activated")?;
    Ok(())
}

/// The columns of the experts' latent row.
use tenta_tensor_parallel::nemochonk::group::LATENT;

/// Add the parts of a row of the routed experts' sum, divide it by the root of its mean square, multiply it by the gains and
/// round it to codes.
///
/// `A`: the first part, the gains, the row's codes and its scales. `N`: the row and the bytes between two parts.
pub(super) fn latent(k: &mut KernelBuilder, at: &Frame) -> Result<(), EmitError> {
    const HELD: usize = LATENT / THREADS as usize;
    let [parts, gains, codes, scales] = [0, 1, 2, 3].map(|i| at.address(k, field::A[i]));
    let [row, part_step] = [0, 1].map(|i| at.number(k, field::N[i]));
    let rows = at.rows;
    let [past, leads] = regs(k, RegClass::Pred);
    put!(k, "setp.ge.u32 {past}, {row}, {rows};");
    put!(k, "@{past} bra.uni over;");
    put!(k, "setp.eq.u32 {leads}, {}, 0;", at.lane);
    let gain_at = place(k, gains, at.thread, 4);
    let pieces: [[Reg; HELD]; 4] = std::array::from_fn(|_| regs(k, RegClass::F32));
    let gains: [Reg; HELD] = regs(k, RegClass::F32);
    let from = place(k, parts, at.thread, 4);
    for (part, piece) in pieces.iter().enumerate() {
        if part > 0 {
            put!(k, "mad.wide.u32 {from}, {part_step}, 1, {from};");
        }
        for (t, value) in piece.iter().enumerate() {
            put!(k, "ld.global.f32 {value}, [{from}+{}];", 256 * t);
        }
    }
    for (t, gain) in gains.iter().enumerate() {
        put!(k, "ld.global.f32 {gain}, [{gain_at}+{}];", 256 * t);
    }
    let energy = k.reg(RegClass::F32);
    put!(k, "mov.f32 {energy}, 0f00000000;");
    for (t, a) in pieces[0].iter().enumerate() {
        let [b, c, d] = [pieces[1][t], pieces[2][t], pieces[3][t]];
        put!(k, "add.rn.f32 {a}, {a}, {b};");
        put!(k, "add.rn.f32 {c}, {c}, {d};");
        put!(k, "add.rn.f32 {a}, {a}, {c};");
        put!(k, "fma.rn.f32 {energy}, {a}, {a}, {energy};");
    }
    warp_sum(k, energy);
    let other = other_warp(k, at, &[energy]);
    put!(k, "add.rn.f32 {energy}, {energy}, {};", other[0]);
    put!(
        k,
        "mul.rn.f32 {energy}, {energy}, 0f{:08X};",
        bits(1. / LATENT as f32)
    );
    put!(k, "add.rn.f32 {energy}, {energy}, 0f{:08X};", bits(1e-5));
    put!(k, "sqrt.rn.f32 {energy}, {energy};");
    put!(k, "div.rn.f32 {energy}, 0f3f800000, {energy};");
    let to = place(k, codes, at.warp, TILE_CODES);
    let to = cell(k, to, at.lane);
    let scale_at = place(k, scales, at.warp, TILE_SCALES);
    for t in 0..HELD {
        let value = pieces[0][t];
        put!(k, "mul.rn.f32 {value}, {value}, {energy};");
        put!(k, "mul.rn.f32 {value}, {value}, {};", gains[t]);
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
