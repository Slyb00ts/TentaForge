// =============================================================================
// File: join.rs
// Description: What Nano's prediction head reads of the target: each row's embedding beside the readout of the row before it,
//              both normalized, and the copies that keep a pass's readouts.
// Example: let launch = nano_join_grid(rows, [rows * 12288, rows * 8, 24576, rows * 24576])?;
// =============================================================================

//! The join repeats the norms of `tenta_schedule::nemochonk::mtp_hidden` with the host's serial energy sums. A launch has one
//! workgroup a row, and none reads another's row, so a row has the same bits alone and beside any others.

use super::block::MOST_TOKENS;
use super::residual::{HIDDEN, LINES, LINES_AT, emit_serial_scale};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Bytes of a hidden row, and of a row of the join: the embedding's side and the readout's.
const ROW: usize = 4 * HIDDEN as usize;
pub(crate) const NANO_JOINED: usize = 2 * ROW;
/// Bytes of a copy of [`nano_leave`]: the address of a row, and that of its place.
pub(crate) const NANO_LEFT: usize = 16;

/// The launch of [`nano_join`] over `rows` rows, from the bytes of the embeddings, the readouts' addresses, the two gains and
/// the joined rows.
pub(crate) fn nano_join_grid(rows: usize, bytes: [usize; 4]) -> Option<LaunchConfig> {
    let needs = [rows * ROW, rows * 8, 2 * ROW, rows * NANO_JOINED];
    ((1..=MOST_TOKENS).contains(&rows) && bytes == needs).then_some(LaunchConfig {
        grid: [rows as u32, 1, 1],
        block: [512, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Join each row's embedding, one behind another, with the readout at its address, each normalized and under its gain. A row
/// without a readout has the address zero, and zeros stand for it. A side whose energy is no number leaves none in its row.
///
/// # Errors
/// Invalid PTX or an unsupported target.
pub(crate) fn nano_join(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_join")?;
    k.exact_block([512, 1, 1])?;
    k.shared(LINES_AT + 2 * LINES, 0);
    for name in ["embeddings", "readouts", "gains", "joined"] {
        k.param(name, ArgKind::Ptr)?;
    }
    let embeddings = k.ld_param("embeddings")?;
    let readouts = k.ld_param("readouts")?;
    let gains = k.ld_param("gains")?;
    let joined = k.ld_param("joined")?;
    let [lane, row] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [shared, own, line, readout] = std::array::from_fn(|_| k.reg(RegClass::B64));
    let [leads, none] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    let [part, scale] = std::array::from_fn(|_| k.reg(RegClass::F32));
    // Six columns a lane, 512 apart, of either side.
    let mut sides = || -> [[Reg; 6]; 2] {
        std::array::from_fn(|_| std::array::from_fn(|_| k.reg(RegClass::F32)))
    };
    let [values, norms] = [sides(), sides()];
    let squares: [Reg; 6] = std::array::from_fn(|_| k.reg(RegClass::F32));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u64 {shared}, smem;"));
    k.line(format!("mad.wide.u32 {own}, {lane}, 4, {shared};"));
    k.line(format!("shr.u32 {row}, {lane}, 5;"));
    k.line(format!("mad.wide.u32 {line}, {row}, 4, {shared};"));
    k.line(format!("and.b32 {row}, {lane}, 31;"));
    k.line(format!("setp.eq.u32 {leads}, {row}, 0;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mad.wide.u32 {readouts}, {row}, 8, {readouts};"));
    k.line(format!("ld.global.u64 {readout}, [{readouts}];"));
    k.line(format!("setp.eq.u64 {none}, {readout}, 0;"));
    for (p, pitch) in [(embeddings, ROW), (joined, NANO_JOINED)] {
        k.line(format!("mad.wide.u32 {p}, {row}, {pitch}, {p};"));
    }
    for p in [embeddings, readout, gains, joined] {
        k.line(format!("mad.wide.u32 {p}, {lane}, 4, {p};"));
    }
    for i in 0..6 {
        let at = 2048 * i;
        k.line(format!(
            "ld.global.f32 {}, [{embeddings}+{at}];",
            values[0][i]
        ));
        k.line(format!("mov.f32 {}, 0f00000000;", values[1][i]));
        k.line(format!(
            "@!{none} ld.global.f32 {}, [{readout}+{at}];",
            values[1][i]
        ));
        for (side, norms) in norms.iter().enumerate() {
            let at = ROW * side + at;
            k.line(format!("ld.global.f32 {}, [{gains}+{at}];", norms[i]));
        }
    }
    for (side, values) in values.iter().enumerate() {
        for (i, (square, value)) in squares.iter().zip(values).enumerate() {
            k.line(format!("mul.rn.f32 {square}, {value}, {value};"));
            let at = ROW * side + 2048 * i;
            k.line(format!("st.shared.f32 [{own}+{at}], {square};"));
        }
        for distance in [16, 8, 4, 2, 1] {
            for square in squares {
                k.line(format!(
                    "shfl.sync.bfly.b32 {part}, {square}, {distance}, 0x1f, 0xffffffff;"
                ));
                k.line(format!("add.rn.f32 {square}, {square}, {part};"));
            }
        }
        for (i, square) in squares.iter().enumerate() {
            let at = LINES_AT + LINES * side as u32 + 64 * i as u32;
            k.line(format!("@{leads} st.shared.f32 [{line}+{at}], {square};"));
        }
    }
    k.line("bar.sync 0;");
    emit_serial_scale(&mut k, shared, lane, ("2", 2), Some(LINES_AT), HIDDEN)?;
    k.line("bar.sync 0;");
    for (side, (values, norms)) in values.iter().zip(norms).enumerate() {
        k.line(format!("ld.shared.f32 {scale}, [{shared}+{}];", ROW * side));
        for (i, (value, norm)) in values.iter().zip(norms).enumerate() {
            k.line(format!("mul.rn.f32 {value}, {value}, {scale};"));
            k.line(format!("mul.rn.f32 {value}, {value}, {norm};"));
            let at = ROW * side + 2048 * i;
            k.line(format!("st.global.f32 [{joined}+{at}], {value};"));
        }
    }
    k.line("ret;");
    k.finish()
}

/// The launch of [`nano_leave`] over the copies of a table of `bytes`.
pub(crate) fn nano_leave_grid(bytes: usize) -> Option<LaunchConfig> {
    let rows = bytes / NANO_LEFT;
    ((1..=MOST_TOKENS).contains(&rows) && bytes == rows * NANO_LEFT).then_some(LaunchConfig {
        grid: [rows as u32, 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Copy hidden rows that a pass left to the places that a table names.
///
/// # Errors
/// Invalid PTX or an unsupported target.
pub(crate) fn nano_leave(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_leave")?;
    k.exact_block([256, 1, 1])?;
    k.param("copies", ArgKind::Ptr)?;
    let copies = k.ld_param("copies")?;
    let [lane, row] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [from, to] = std::array::from_fn(|_| k.reg(RegClass::B64));
    let words: [[Reg; 4]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| k.reg(RegClass::B32)));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!(
        "mad.wide.u32 {copies}, {row}, {NANO_LEFT}, {copies};"
    ));
    k.line(format!("ld.global.u64 {from}, [{copies}];"));
    k.line(format!("ld.global.u64 {to}, [{copies}+8];"));
    for p in [from, to] {
        k.line(format!("mad.wide.u32 {p}, {lane}, 16, {p};"));
    }
    let four = |[a, b, c, d]: [Reg; 4]| format!("{{{a}, {b}, {c}, {d}}}");
    for (i, own) in words.into_iter().enumerate() {
        let at = 4096 * i;
        k.line(format!("ld.global.v4.u32 {}, [{from}+{at}];", four(own)));
    }
    for (i, own) in words.into_iter().enumerate() {
        let at = 4096 * i;
        k.line(format!("st.global.v4.u32 [{to}+{at}], {};", four(own)));
    }
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests {
    use super::super::residual::tests::{Memory, interpret};
    use super::*;

    const WIDTH: usize = HIDDEN as usize;

    fn bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// The norm of `tenta_schedule::nemochonk`, whose energy is a serial sum.
    fn norm(row: &[f32], gain: &[f32]) -> Vec<u32> {
        let mut energy = 0f32;
        row.iter().for_each(|v| energy += v * v);
        let scale = (energy / WIDTH as f32 + 1e-5).sqrt().recip();
        let own = row.iter().zip(gain).map(|(v, gain)| v * scale * gain);
        own.map(f32::to_bits).collect()
    }

    /// A row of values within `range` on either side of zero.
    fn row(word: &mut u32, range: f32) -> Vec<f32> {
        let mut next = || {
            *word = word.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (*word >> 8) as f32 / (1 << 23) as f32 - 1.
        };
        (0..WIDTH).map(|_| next() * range).collect()
    }

    #[test]
    fn a_launch_takes_whole_rows() {
        for rows in [1, 2, MOST_TOKENS] {
            let views = [rows * ROW, rows * 8, 2 * ROW, 2 * rows * ROW];
            let grid = nano_join_grid(rows, views).unwrap();
            assert_eq!([grid.grid, grid.block], [[rows as u32, 1, 1], [512, 1, 1]]);
            for (i, view) in views.into_iter().enumerate() {
                for wrong in [0, view - 1, view + 1, usize::MAX] {
                    let mut views = views;
                    views[i] = wrong;
                    assert!(nano_join_grid(rows, views).is_none(), "{rows} {i} {wrong}");
                }
            }
            let table = rows * NANO_LEFT;
            let grid = nano_leave_grid(table).unwrap();
            assert_eq!([grid.grid, grid.block], [[rows as u32, 1, 1], [256, 1, 1]]);
            for wrong in [table - 1, table + 1] {
                assert!(nano_leave_grid(wrong).is_none());
            }
        }
        for rows in [0, MOST_TOKENS + 1] {
            let views = [rows * ROW, rows * 8, 2 * ROW, 2 * rows * ROW];
            assert!(nano_join_grid(rows, views).is_none());
            assert!(nano_leave_grid(rows * NANO_LEFT).is_none());
        }
    }

    /// The programs interpreted: the copies turn three readouts round, and each joined row has the definition's bits, the row
    /// without a readout zeros for it.
    #[test]
    fn the_programs_copy_and_join_as_the_definition() {
        let mut word = 142;
        let gains = [row(&mut word, 2.), row(&mut word, 0.5)];
        let embeddings = [0.01, 1., 300.].map(|range| row(&mut word, range));
        let readouts = [3., 1e-3, 40.].map(|range| row(&mut word, range));
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            for backwards in [false, true] {
                let mut memory = Memory::new((LINES_AT + 2 * LINES) as usize);
                let left = memory.add(bytes(&readouts.concat()));
                let kept = memory.add(vec![0xaa; 3 * ROW]);
                let place = |row: usize| kept + ((2 - row) * ROW) as u64;
                let table = (0..3).flat_map(|row| [left + (row * ROW) as u64, place(row)]);
                let table: Vec<u8> = table.flat_map(u64::to_le_bytes).collect();
                let grid = nano_leave_grid(table.len()).unwrap();
                let table = memory.add(table);
                let leave = nano_leave(target).unwrap();
                interpret(&leave, &grid, &[table], &mut memory, backwards);
                let places = [place(0), 0, place(2)];
                let args = [
                    memory.add(bytes(&embeddings.concat())),
                    memory.add(places.into_iter().flat_map(u64::to_le_bytes).collect()),
                    memory.add(bytes(&gains.concat())),
                    memory.add(vec![0xaa; 3 * NANO_JOINED]),
                ];
                let grid = nano_join_grid(3, [3 * ROW, 24, 2 * ROW, 3 * NANO_JOINED]).unwrap();
                let join = nano_join(target).unwrap();
                interpret(&join, &grid, &args, &mut memory, backwards);
                for at in 0..3 {
                    let own = memory.row(args[3] + (at * NANO_JOINED) as u64, 2 * WIDTH);
                    let own: Vec<_> = own.into_iter().map(f32::to_bits).collect();
                    let none = vec![0.; WIDTH];
                    let readout = if at == 1 { &none } else { &readouts[at] };
                    let sides = [norm(&embeddings[at], &gains[0]), norm(readout, &gains[1])];
                    assert!(own == sides.concat(), "row {at} on {target:?}");
                }
            }
        }
    }

    /// Joined rows have the bits of the definition whatever rows are beside them, a row before which nothing was read has zeros
    /// for its readout, and the readouts come from where the copies put them.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    #[test]
    #[ignore = "opens card 0"]
    fn a_joined_row_has_the_norms_of_the_definition() {
        use crate::driver::{Arg, Driver, ModuleMap};
        let card = Driver::load().unwrap().open(0).unwrap();
        let target = crate::engine::target_of(&card).unwrap();
        let modules = ModuleMap::new();
        let load = |kernel: Result<PtxKernel, EmitError>| {
            let kernel = kernel.unwrap();
            let loaded = modules.load(&card, &kernel.descriptor, &kernel.image);
            loaded.unwrap()
        };
        let [join, leave] = [load(nano_join(target)), load(nano_leave(target))];
        let mut word = 142;
        let mut row = |range: f32| row(&mut word, range);
        let gains = [row(2.), row(0.5)];
        let most = 64;
        let embeddings: Vec<_> = (0..most).map(|at| row(0.01 * (at + 1) as f32)).collect();
        let readouts: Vec<_> = (0..most).map(|at| row(3. * (at + 1) as f32)).collect();
        let [left, kept] = [(); 2].map(|()| card.alloc(most * ROW).unwrap());
        left.write(&bytes(&readouts.concat())).unwrap();
        // the copies turn the order of the rows round
        let at = |row: usize| kept.view((most - 1 - row) * ROW, ROW).unwrap().address();
        let table = |row: usize| [left.view(row * ROW, ROW).unwrap().address(), at(row)];
        let table: Vec<_> = (0..most)
            .flat_map(table)
            .flat_map(u64::to_le_bytes)
            .collect();
        let copies = card.alloc(table.len()).unwrap();
        copies.write(&table).unwrap();
        let copies = copies.view(0, table.len()).unwrap();
        let grid = nano_leave_grid(table.len()).unwrap();
        leave.launch(&grid, &[Arg::View(&copies)], None).unwrap();
        let gain = card.alloc(2 * ROW).unwrap();
        gain.write(&bytes(&gains.concat())).unwrap();
        for rows in [1, 2, 7, most] {
            let own = card.alloc(rows * ROW).unwrap();
            own.write(&bytes(&embeddings[..rows].concat())).unwrap();
            // every third row has no readout
            let from = |row: usize| if row % 3 == 2 { 0 } else { at(row) };
            let places = card.alloc(rows * 8).unwrap();
            let words: Vec<_> = (0..rows).flat_map(|row| from(row).to_le_bytes()).collect();
            places.write(&words).unwrap();
            let joined = card.alloc(rows * NANO_JOINED).unwrap();
            let buffers = [&own, &places, &gain, &joined];
            let views = buffers.map(|buffer| buffer.view(0, buffer.len()).unwrap());
            let grid = nano_join_grid(rows, views.each_ref().map(|v| v.len())).unwrap();
            join.launch(&grid, &views.each_ref().map(Arg::View), None)
                .unwrap();
            let mut answered = vec![0; joined.len()];
            views[3].read(&mut answered).unwrap();
            let answered: Vec<_> = answered
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes(*word))
                .collect();
            let answered = answered.as_chunks::<{ 2 * WIDTH }>().0;
            for (row, own) in answered.iter().enumerate() {
                let none = vec![0.; WIDTH];
                let readout = if row % 3 == 2 { &none } else { &readouts[row] };
                let sides = [norm(&embeddings[row], &gains[0]), norm(readout, &gains[1])];
                assert!(own[..] == sides.concat(), "row {row} of {rows}");
            }
        }
    }
}
