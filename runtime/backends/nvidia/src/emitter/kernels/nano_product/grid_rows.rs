// =============================================================================
// File: grid_rows.rs
// Description: Rows of the IQ1, IQ2 and IQ3 types, whose columns lie in grid entries of eight or four levels.
// Example: grid_rows::sums(k, target, 16, [w, x, y, n, lane, table], true)?
// =============================================================================

//! A warp adds [`ROWS`] rows. The four lanes of a row each own the eight columns of every 32 that one place in the grid
//! gives, so a lane reads an index once for all of them and nothing passes between lanes until the row is done. A chain a
//! lane instead would read each index eight times or shuffle each level.
//!
//! **Numerics.** A row has 32 column sums. Column `c` adds the products of columns `c`, `c + 32`, ... in that order, one
//! FP32 FMA each, from zero. The sums meet at column distances 16, 8, 4, 2 and 1. A weight is a grid level times an odd
//! multiplier times the block's factor, 22 bits at most, and so exact.
//!
//! **Levels.** Behind the registered table of a type [`product_table`] puts the grid again, as the upper halves of FP32
//! numbers, whose lower halves are zero. A lane makes two levels out of a word with a shift and a mask, and flips two signs
//! at once.

use super::step;
use crate::emitter::kernels::nano_prefill::activated;
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::Target;
use tenta_quant::NumericRegistry;

/// Rows of a warp.
pub(super) const ROWS: u32 = 8;
/// Where the grid of a registered table starts.
const GRID: u32 = 4224;
/// Blocks between the one that a turn adds and the one that it asks for.
const WEIGHTS_AHEAD: u32 = 2;
/// Bytes of the activations of a block.
const INPUT: u32 = 1024;

/// Whether a type keeps its levels in a grid.
pub(super) const fn reads(ggml: u32) -> bool {
    matches!(ggml, 16..=19 | 21 | 22)
}

/// Bytes of the grid of a type.
const fn grid(ggml: u32) -> u32 {
    match ggml {
        16 => 256 * 8,
        17 => 512 * 8,
        18 => 256 * 4,
        19 => 2048 * 8,
        21 => 512 * 4,
        _ => 1024 * 8,
    }
}

/// The table that a product of an encoding binds, or nothing for a type without one. It is the registered one, and behind
/// it for the types of this file their [levels](self).
pub fn product_table(registry: &NumericRegistry, ggml: u32) -> Option<Vec<u8>> {
    let mut table = tenta_quant::packed_lanes::compile(registry, ggml)?;
    if !reads(ggml) {
        return Some(table);
    }
    let levels: Vec<_> = table.get(GRID as usize..)?.to_vec();
    if levels.len() != grid(ggml) as usize {
        return None;
    }
    // A unit of the grid, and what an `IQ1_S` group adds to its levels: an eighth, or minus it in the second half.
    let (unit, shifts): (f32, &[f32]) = match ggml {
        18 => (0.25, &[0.]),
        19 => (1., &[0.125, -0.125]),
        21 => (1., &[0.]),
        _ => (0.125, &[0.]),
    };
    for shift in shifts {
        for level in &levels {
            let level = f32::from(level.cast_signed()) * unit + shift;
            table.extend(((level.to_bits() >> 16) as u16).to_le_bytes());
        }
    }
    Some(table)
}

/// Blocks ahead that a turn asks for its activations at, as the GB10 measured each: a row of 4,096 columns is 16 KiB, which
/// the first cache does not keep for every expert. The up products of the smallest blocks and `IQ1_S` lose by it.
const fn input_ahead(ggml: u32, activate: bool) -> u32 {
    match (ggml, activate) {
        (19, _) | (16 | 17, true) => 0,
        (18 | 21, _) => 2,
        _ => 4,
    }
}

/// Lines that a warp asks for before it reads them, one sector a lane.
struct Ahead {
    next: Reg,
    /// Bytes of a turn, and the turns between the one that reads and the one asked for.
    turn: u32,
    turns: u32,
    cache: &'static str,
}

impl Ahead {
    /// Ask for the first turns of the `n` at `at`. `lane` counts the lanes that share them.
    fn start(
        k: &mut KernelBuilder,
        [at, lane, n]: [Reg; 3],
        [turn, turns]: [u32; 2],
        cache: &'static str,
    ) -> Self {
        let [sector, own, last] = std::array::from_fn(|_| k.reg(RegClass::B32));
        let [to, next] = std::array::from_fn(|_| k.reg(RegClass::B64));
        k.line(format!("shl.b32 {sector}, {lane}, 5;"));
        k.line(format!("mul.lo.u32 {last}, {n}, {turn};"));
        k.line(format!("sub.u32 {last}, {last}, 1;"));
        // The sectors of a warp's or a row's lanes, and never one past the end.
        let reach = if turn == INPUT { INPUT } else { 128 };
        for from in (0..turn * turns).step_by(reach as usize) {
            k.line(format!("add.u32 {own}, {sector}, {from};"));
            k.line(format!("min.u32 {own}, {own}, {last};"));
            k.line(format!("mad.wide.u32 {to}, {own}, 1, {at};"));
            k.line(format!("prefetch.global.{cache} [{to}];"));
        }
        k.line(format!("min.u32 {own}, {sector}, {};", turn - 1));
        k.line(format!("mad.wide.u32 {next}, {own}, 1, {at};"));
        k.line(format!("add.u64 {next}, {next}, {};", turn * turns));
        Self {
            next,
            turn,
            turns,
            cache,
        }
    }

    /// Ask for a later turn, where `n` with this one reach it.
    fn turn(&self, k: &mut KernelBuilder, n: Reg) {
        let p = k.reg(RegClass::Pred);
        k.line(format!("setp.gt.u32 {p}, {n}, {};", self.turns));
        k.line(format!(
            "@{p} prefetch.global.{} [{}];",
            self.cache, self.next
        ));
        k.line(format!("add.u64 {0}, {0}, {1};", self.next, self.turn));
    }
}

/// Where a lane finds the fields of its columns in a block.
struct Place {
    ggml: u32,
    /// The block, the lane's first index, and the block moved on by a byte a lane.
    block: Reg,
    index: Reg,
    byte: Reg,
    /// The bits of the lane's field in a word that its row's lanes share, and of its level in a byte of two.
    field: Reg,
    half: Reg,
    /// The block's factor.
    d: Reg,
    levels: Reg,
}

impl Place {
    /// `own` is the lane's place among those of its row.
    fn new(k: &mut KernelBuilder, ggml: u32, [w, own, table]: [Reg; 3]) -> Self {
        let [field, half] = std::array::from_fn(|_| k.reg(RegClass::B32));
        let [index, byte, levels] = std::array::from_fn(|_| k.reg(RegClass::B64));
        // Bytes of a lane's indices in a group, and bits of its shared field.
        let (bytes, bits) = match ggml {
            16 => (1, 7),
            17 => (2, 0),
            18 => (2, 7),
            19 => (1, 3),
            21 => (2, 2),
            _ => (1, 2),
        };
        k.line(format!("mul.lo.u32 {field}, {own}, {bits};"));
        k.line(format!("shr.u32 {half}, {own}, 1;"));
        k.line(format!("shl.b32 {half}, {half}, 2;"));
        k.line(format!("mad.wide.u32 {index}, {own}, {bytes}, {w};"));
        k.line(format!("mad.wide.u32 {byte}, {own}, 1, {w};"));
        k.line(format!("add.u64 {levels}, {table}, {};", GRID + grid(ggml)));
        Self {
            ggml,
            block: w,
            index,
            byte,
            field,
            half,
            d: k.reg(RegClass::F32),
            levels,
        }
    }

    /// Take the factor of the next block.
    fn open(&self, k: &mut KernelBuilder) {
        let half = k.reg(RegClass::B16);
        k.line(format!("ld.global.b16 {half}, [{}];", self.block));
        k.line(format!("cvt.f32.f16 {}, {half};", self.d));
    }

    fn close(&self, k: &mut KernelBuilder, bytes: u32) {
        for at in [self.block, self.index, self.byte] {
            k.line(format!("add.u64 {at}, {at}, {bytes};"));
        }
    }

    /// The lane's eight weights in group `g` as four words of two level halves, the signs still beside them, and the factor
    /// that the levels take.
    fn group(&self, k: &mut KernelBuilder, g: u32) -> ([Reg; 4], Option<Reg>, Reg) {
        let [index, other, shared, twice, signs, tmp] =
            std::array::from_fn(|_| k.reg(RegClass::B32));
        let load = |k: &mut KernelBuilder, kind: &str, to: Reg, at: Reg, from: u32| {
            k.line(format!("ld.global.{kind} {to}, [{at}+{from}];"));
        };
        // An index, or the low bytes of two.
        let (kind, stride) = match self.ggml {
            16 => ("u8", 8),
            19 | 22 => ("u8", 4),
            _ => ("u16", 8),
        };
        load(k, kind, index, self.index, 2 + stride * g);
        // The levels' odd multiplier lies one bit up in `twice`.
        match self.ggml {
            16 | 18 => {
                // Seven bits of sign an entry, then four of the multiplier, in a word that is only aligned to two bytes.
                let [low, top] = std::array::from_fn(|_| k.reg(RegClass::B16));
                let from = if self.ggml == 16 {
                    6 + 8 * g
                } else {
                    66 + 4 * g
                };
                load(k, "b16", low, self.block, from);
                load(k, "b16", top, self.block, from + 2);
                k.line(format!("mov.b32 {shared}, {{{low}, {top}}};"));
                k.line(format!("bfe.u32 {signs}, {shared}, {}, 7;", self.field));
                k.line(format!("shr.u32 {twice}, {shared}, 27;"));
                if self.ggml == 18 {
                    k.line(format!("shr.u32 {other}, {index}, 8;"));
                    k.line(format!("and.b32 {index}, {index}, 255;"));
                }
            }
            17 => {
                load(k, "u8", shared, self.block, 66 + g);
                k.line(format!("shr.u32 {signs}, {index}, 9;"));
                k.line(format!("and.b32 {index}, {index}, 511;"));
                k.line(format!("shr.u32 {twice}, {shared}, {};", self.half));
                k.line(format!("shl.b32 {twice}, {twice}, 1;"));
            }
            19 => {
                // Three upper bits an index, three of the multiplier, and which half of the levels.
                load(k, "u16", shared, self.block, 34 + 2 * g);
                k.line(format!("bfe.u32 {tmp}, {shared}, {}, 3;", self.field));
                k.line(format!("mad.lo.u32 {index}, {tmp}, 256, {index};"));
                k.line(format!("shr.u32 {tmp}, {shared}, 15;"));
                k.line(format!("mad.lo.u32 {index}, {tmp}, 2048, {index};"));
                k.line(format!("shr.u32 {twice}, {shared}, 11;"));
            }
            21 => {
                let level = k.reg(RegClass::B32);
                load(k, "u8", shared, self.block, 66 + g);
                load(k, "u8", signs, self.byte, 74 + 4 * g);
                load(k, "u8", level, self.block, 106 + g / 2);
                k.line(format!("shr.u32 {shared}, {shared}, {};", self.field));
                // The first upper bit goes to bit eight, the second to that of the other index.
                k.line(format!("shr.u32 {other}, {index}, 8;"));
                k.line(format!("shl.b32 {tmp}, {shared}, 8;"));
                k.line(format!("lop3.b32 {index}, {index}, 255, {tmp}, 0xEA;"));
                k.line(format!("and.b32 {index}, {index}, 511;"));
                k.line(format!("shl.b32 {tmp}, {shared}, 7;"));
                k.line(format!("and.b32 {tmp}, {tmp}, 256;"));
                k.line(format!("or.b32 {other}, {other}, {tmp};"));
                let shift = ["shl.b32", "shr.u32"][g as usize % 2];
                k.line(format!("{shift} {twice}, {level}, {};", 1 + 2 * (g % 2)));
            }
            _ => {
                let level = k.reg(RegClass::B32);
                load(k, "u8", signs, self.index, 34 + 4 * g);
                load(k, "u8", shared, self.block, 66 + g);
                load(k, "u8", level, self.block, 74 + g);
                k.line(format!("bfe.u32 {tmp}, {shared}, {}, 2;", self.field));
                k.line(format!("mad.lo.u32 {index}, {tmp}, 256, {index};"));
                k.line(format!("shr.u32 {twice}, {level}, {};", self.half));
                k.line(format!("shl.b32 {twice}, {twice}, 1;"));
            }
        }
        if matches!(self.ggml, 16..=18) {
            // The eighth sign is the parity of the seven.
            k.line(format!("popc.b32 {tmp}, {signs};"));
            k.line(format!("shl.b32 {tmp}, {tmp}, 7;"));
            k.line(format!("lop3.b32 {signs}, {tmp}, 128, {signs}, 0xEA;"));
        }
        let multiplier = if self.ggml == 19 { 14 } else { 30 };
        k.line(format!("lop3.b32 {twice}, {twice}, {multiplier}, 1, 0xEA;"));
        let words: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::B32));
        let at = k.reg(RegClass::B64);
        if matches!(self.ggml, 18 | 21) {
            for (index, pair) in [index, other].iter().zip(words.chunks(2)) {
                k.line(format!("mad.wide.u32 {at}, {index}, 8, {};", self.levels));
                k.line(format!(
                    "ld.global.v2.u32 {{{}, {}}}, [{at}];",
                    pair[0], pair[1]
                ));
            }
        } else {
            let [a, b, c, d] = words;
            k.line(format!("mad.wide.u32 {at}, {index}, 16, {};", self.levels));
            k.line(format!("ld.global.v4.u32 {{{a}, {b}, {c}, {d}}}, [{at}];"));
        }
        let factor = k.reg(RegClass::F32);
        k.line(format!("cvt.rn.f32.u32 {factor}, {twice};"));
        k.line(format!("mul.rn.f32 {factor}, {factor}, {};", self.d));
        (words, (self.ggml != 19).then_some(signs), factor)
    }
}

/// Add the eight columns of a lane in group `g` to their sums.
fn add(k: &mut KernelBuilder, place: &Place, x: Reg, g: u32, sums: [Reg; 8]) {
    let inputs: [Reg; 8] = std::array::from_fn(|_| k.reg(RegClass::F32));
    for (half, [a, b, c, d]) in inputs.as_chunks::<4>().0.iter().enumerate() {
        let from = 128 * g as usize + 16 * half;
        k.line(format!(
            "ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{x}+{from}];"
        ));
    }
    let (words, signs, factor) = place.group(k, g);
    for (pair, word) in words.into_iter().enumerate() {
        if let Some(signs) = signs {
            // The signs of columns `2 pair` and `2 pair + 1` land on bits 15 and 31.
            let both = k.reg(RegClass::B32);
            let spread = (1_u32 << (15 - 2 * pair)) + (1 << (30 - 2 * pair));
            k.line(format!("mul.lo.u32 {both}, {signs}, {spread};"));
            k.line(format!(
                "lop3.b32 {word}, {word}, {both}, 0x80008000, 0x78;"
            ));
        }
        for column in 0..2 {
            let bits = k.reg(RegClass::B32);
            let weight = k.reg(RegClass::F32);
            k.line(if column == 0 {
                format!("shl.b32 {bits}, {word}, 16;")
            } else {
                format!("and.b32 {bits}, {word}, 0xffff0000;")
            });
            k.line(format!("mov.b32 {weight}, {bits};"));
            k.line(format!("mul.rn.f32 {weight}, {weight}, {factor};"));
            let [sum, input] = [sums, inputs].map(|own| own[2 * pair + column]);
            k.line(format!("fma.rn.f32 {sum}, {input}, {weight}, {sum};"));
        }
    }
}

/// Meet the sums at one column distance, which is `apart` lanes. A lane whose `side` is set keeps the upper half of them and
/// the lane it meets the lower one, so each ends with half as many.
fn halve(k: &mut KernelBuilder, sums: &[Reg], side: Reg, apart: u32) -> Vec<Reg> {
    let (low, high) = sums.split_at(sums.len() / 2);
    let pairs = low.iter().zip(high).map(|(low, high)| {
        let [own, sent] = std::array::from_fn(|_| k.reg(RegClass::F32));
        k.line(format!("selp.f32 {own}, {high}, {low}, {side};"));
        k.line(format!("selp.f32 {sent}, {low}, {high}, {side};"));
        meet(k, own, sent, apart);
        own
    });
    pairs.collect()
}

/// Add to `sum` what the lane `apart` from this one sends.
fn meet(k: &mut KernelBuilder, sum: Reg, sent: Reg, apart: u32) {
    let [word, other] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let got = k.reg(RegClass::F32);
    k.line(format!("mov.b32 {word}, {sent};"));
    k.line(format!(
        "shfl.sync.bfly.b32 {other}, {word}, {apart}, 0x1f, 0xffffffff;"
    ));
    k.line(format!("mov.b32 {got}, {other};"));
    k.line(format!("add.rn.f32 {sum}, {sum}, {got};"));
}

/// Finish a program whose lanes stand at the start of their row in `w`, of the input in `x` and of their output in `y`,
/// four lanes a row, with `n` blocks a row. The input is aligned to 16 bytes.
pub(super) fn sums(
    mut k: KernelBuilder,
    target: Target,
    ggml: u32,
    [w, x, y, n, lane, table]: [Reg; 6],
    activate: bool,
) -> Result<PtxKernel, EmitError> {
    let bytes = step(ggml).ok_or(EmitError::BadOperand("Nano matrix encoding"))?;
    let own = k.reg(RegClass::B32);
    k.line(format!("and.b32 {own}, {lane}, 3;"));
    let fetches = matches!(target, Target::Sm121a);
    let ahead = input_ahead(ggml, activate);
    let input =
        (fetches && ahead > 0).then(|| Ahead::start(&mut k, [x, lane, n], [INPUT, ahead], "L1"));
    let weights = fetches.then(|| Ahead::start(&mut k, [w, own, n], [bytes, WEIGHTS_AHEAD], "L2"));
    k.line(format!("mad.wide.u32 {x}, {own}, 32, {x};"));
    let place = Place::new(&mut k, ggml, [w, own, table]);
    let sums: [Reg; 8] = std::array::from_fn(|_| k.reg(RegClass::F32));
    for sum in sums {
        k.line(format!("mov.b32 {sum}, 0;"));
    }
    k.label("block_loop")?;
    for ahead in [&input, &weights].into_iter().flatten() {
        ahead.turn(&mut k, n);
    }
    place.open(&mut k);
    for g in 0..8 {
        add(&mut k, &place, x, g, sums);
    }
    place.close(&mut k, bytes);
    let p = k.reg(RegClass::Pred);
    k.line(format!("add.u64 {x}, {x}, {INPUT};"));
    k.line(format!("sub.u32 {n}, {n}, 1;"));
    k.line(format!("setp.ne.u32 {p}, {n}, 0;"));
    k.line(format!("@{p} bra block_loop;"));
    // Lanes two apart hold columns 16 apart and lanes one apart columns eight apart. Behind these the two values of a lane
    // are the columns four apart, two and one.
    let [far, near] = [2, 1].map(|bit| {
        let word = k.reg(RegClass::B32);
        let side = k.reg(RegClass::Pred);
        k.line(format!("and.b32 {word}, {lane}, {bit};"));
        k.line(format!("setp.ne.u32 {side}, {word}, 0;"));
        side
    });
    let four = halve(&mut k, &sums, far, 2);
    let two = halve(&mut k, &four, near, 1);
    let sum = halve(&mut k, &two, far, 2)[0];
    meet(&mut k, sum, sum, 1);
    meet(&mut k, sum, sum, 2);
    if activate {
        activated(&mut k, sum);
    }
    k.line(format!("setp.eq.u32 {p}, {own}, 0;"));
    k.line(format!("@{p} st.global.f32 [{y}], {sum};"));
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests {
    use super::super::{Form, product_program};
    use super::*;

    const TYPES: [(u32, usize); 6] = [
        (16, 2 + 1),
        (17, 1 + 1),
        (18, 2 + 2),
        (19, 1 + 1),
        (21, 3 + 2),
        (22, 3 + 1),
    ];

    /// A lane reads an index, the fields beside it and its levels once for its eight columns, and the lanes of a row meet
    /// behind the last block alone.
    #[test]
    fn a_row_reads_an_entry_once_and_meets_once() {
        for target in [Target::Sm86, Target::Sm121a] {
            for (ggml, fields) in TYPES {
                for activate in [false, true] {
                    let form = Form::Experts;
                    let module = product_program(target, ggml, form, activate, 1).unwrap();
                    let bounds = module.descriptor.bounds;
                    assert_eq!((bounds.max_local_bytes, bounds.static_shared_bytes), (0, 0));
                    let text = module.image.text();
                    let (start, rest) = text.split_once("block_loop:").unwrap();
                    let (turn, end) = rest.split_once("bra block_loop;").unwrap();
                    // The factor, then in each group eight activations by two loads, an index and what `fields` counts.
                    let reads = 1 + 8 * (2 + 1 + fields);
                    assert_eq!(turn.matches("ld.global").count(), reads, "type {ggml}");
                    assert_eq!(turn.matches("fma.rn.f32").count(), 64);
                    assert!(!turn.contains("shfl"));
                    assert_eq!(end.matches("shfl.sync.bfly.b32").count(), 4 + 2 + 1 + 1 + 1);
                    let fetches = matches!(target, Target::Sm121a);
                    let input = fetches && input_ahead(ggml, activate) > 0;
                    let asked = usize::from(fetches) + usize::from(input);
                    assert_eq!(turn.matches(" prefetch.").count(), asked);
                    assert_eq!(start.contains("prefetch."), fetches);
                }
            }
        }
    }

    /// Behind the registered table stand the numbers that it gives, exact in half a word.
    #[test]
    fn levels_are_the_upper_halves_of_the_grid() {
        let registry = NumericRegistry::with_standard_formats().unwrap();
        for (ggml, _) in TYPES {
            let own = tenta_quant::packed_lanes::compile(&registry, ggml).unwrap();
            let table = product_table(&registry, ggml).unwrap();
            let (registered, levels) = table.split_at((GRID + grid(ggml)) as usize);
            assert_eq!(registered, own);
            assert!(registered.len().is_multiple_of(16));
            let grid = &own[GRID as usize..];
            let halves = if ggml == 19 { 2 } else { 1 };
            assert_eq!(levels.len(), 2 * halves * grid.len());
            for (at, half) in levels.as_chunks::<2>().0.iter().enumerate() {
                let level = f32::from_bits(u32::from(u16::from_le_bytes(*half)) << 16);
                let eighths = i32::from(grid[at % grid.len()].cast_signed());
                let expected = match ggml {
                    18 => 2 * eighths,
                    19 => 8 * eighths + if at < grid.len() { 1 } else { -1 },
                    21 => 8 * eighths,
                    _ => eighths,
                };
                assert_eq!(level * 8., expected as f32, "type {ggml} level {at}");
            }
        }
        assert_eq!(
            product_table(&registry, 12),
            tenta_quant::packed_lanes::compile(&registry, 12)
        );
        assert!(product_table(&registry, 8).is_none());
    }
}
