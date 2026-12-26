// =============================================================================
// File: short_codes_cases.rs
// Description: The matrices and readouts a pick out of short codes has to answer as the pick over every score does: made against
//              its bound, near ties and ties, rows and readouts without a number, and codes whose high bits say nothing.
// Example: for case in short_codes::cases::all(3072, 16_384) { agrees(&case.matrix, &case.readouts, &case.hushed); }
// =============================================================================

//! They are the GB10 engine's, moved here so that every backend answers the same ones.

use super::{BLOCK, SHORT_COLUMNS};

/// Rows of random codes, some equal, one of zeros and one of the smallest scale; readouts along a row, unlike all of them, of zeros,
/// tiny, huge and without a number.
pub const ORDINARY: &str = "ordinary rows";
/// Pairs of rows whose short codes stand two bounds apart the wrong way, their whole scores as near as the high bits can bring
/// them: the first ahead by a step, a tie or behind by one.
pub const AGAINST: &str = "rows made against the bound";
/// The same beside rows whose scales are no number or infinite.
pub const BROKEN: &str = "rows made against the bound beside rows without a number";
/// Codes of -8 to 7.
pub const SMALL: &str = "codes whose high bits say nothing";

/// A matrix, its readouts, and the lists of tokens no pick answers that each of them is asked with.
#[derive(Clone, Debug)]
pub struct ShortCase {
    pub name: &'static str,
    /// Stored `Q8_0` rows, one behind another.
    pub matrix: Vec<u8>,
    pub readouts: Vec<Vec<f32>>,
    pub hushed: Vec<Vec<u32>>,
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 >> 11
    }

    /// About normal, of a deviation of one.
    fn normal(&mut self) -> f32 {
        let sum: u16 = (0..12).map(|_| self.byte(4_096)).sum();
        f32::from(sum) / 4_096. - 6.
    }

    /// A number below `most`.
    fn byte(&mut self, most: u16) -> u16 {
        u16::try_from(self.next() % u64::from(most)).unwrap_or(0)
    }
}

/// `height` rows of random codes whose greatest is 127 in most blocks.
fn random_rows(random: &mut Random, width: usize, height: usize) -> Vec<Vec<u8>> {
    let rows = (0..height).map(|row| {
        let blocks = (0..width / SHORT_COLUMNS).flat_map(|block| {
            let scale = 0x1400 + random.byte(700);
            let codes = (0..SHORT_COLUMNS).map(|at| match at {
                at if at == (row + block) % SHORT_COLUMNS => 127,
                _ => u8::try_from(random.byte(256)).unwrap_or(0),
            });
            let codes = codes.collect::<Vec<_>>();
            scale.to_le_bytes().into_iter().chain(codes)
        });
        blocks.collect()
    });
    rows.collect()
}

fn codes(row: &[u8]) -> impl Iterator<Item = f32> {
    let blocks = row.as_chunks::<BLOCK>().0.iter();
    let codes = blocks.flat_map(|[_, _, codes @ ..]| codes);
    codes.map(|code| f32::from(code.cast_signed()))
}

/// A readout that points along `row` by the part `own`, and any way by the rest.
fn along(random: &mut Random, row: &[u8], own: f32) -> Vec<f32> {
    let values = codes(row).map(|code| own * code / 74. + (1. - own) * random.normal());
    values.collect()
}

fn ordinary(width: usize, height: usize) -> ShortCase {
    let mut random = Random(0x1225_2026);
    let mut rows = random_rows(&mut random, width, height);
    let place = |part: usize| height * part / 16;
    let twin = rows.get(place(3)).cloned().unwrap_or_default();
    let nothing = vec![0; twin.len()];
    let mut least = twin.clone();
    for [low, high, ..] in least.as_chunks_mut::<BLOCK>().0 {
        (*low, *high) = (1, 0);
    }
    let own = [
        (place(3) + 1, &twin),
        (place(9), &twin),
        (place(1), &nothing),
        (place(1) + 1, &least),
    ];
    for (at, own) in own {
        if let Some(row) = rows.get_mut(at) {
            row.clone_from(own);
        }
    }
    let mut readouts = Vec::new();
    let like = [
        (3, 0.9),
        (place(3), 0.7),
        (place(8), 0.2),
        (height - 1, 0.1),
        (5, 0.),
    ];
    for (row, own) in like {
        readouts.push(along(&mut random, rows.get(row).unwrap_or(&twin), own));
    }
    let scaled = |readout: usize, by: f32| {
        let own = readouts.get(readout).into_iter().flatten();
        own.map(|value| value * by).collect::<Vec<_>>()
    };
    let mut more = vec![scaled(0, 0.), scaled(0, 1e-22), scaled(1, 1e14)];
    for (at, value) in [
        (17, f32::NAN),
        (width - 1, f32::INFINITY),
        (40, f32::NEG_INFINITY),
    ] {
        let mut own = scaled(3, 1.);
        if let Some(place) = own.get_mut(at) {
            *place = value;
        }
        more.push(own);
    }
    readouts.append(&mut more);
    readouts.extend((0..6).map(|_| along(&mut random, &twin, 0.)));
    let hushed = [3, place(3), place(8), height - 200].map(|row| u32::try_from(row).unwrap_or(0));
    ShortCase {
        name: ORDINARY,
        matrix: rows.concat(),
        readouts,
        hushed: vec![Vec::new(), hushed.to_vec()],
    }
}

/// A column of two made rows: its scale over the smallest, what the first row's code leaves out, and both codes.
struct Made {
    scale: f64,
    rest: f64,
    codes: [i16; 2],
}

impl Made {
    /// The readout's value.
    fn value(&self) -> f64 {
        self.scale * self.rest
    }

    /// The code step of the high bits that raises a score.
    fn high(&self) -> i16 {
        if self.value() > 0. { 8 } else { -8 }
    }

    /// What it raises it by.
    fn step(&self) -> f64 {
        8. * self.scale * self.value().abs()
    }
}

/// Two rows and a readout that are made against the bound: all that the codes of the first row leave out points along the readout,
/// and all of the second against it. There Cauchy and Schwarz are equal, so the short codes put the second row ahead by both bounds.
/// The whole scores are as near as the high bits can bring them, `lead` steps of the smallest kind apart. Where the readout's
/// values are all of one size and the scales are one, `lead` zero is a tie.
fn against(
    random: &mut Random,
    width: usize,
    one_size: bool,
    lead: i16,
) -> ([Vec<u8>; 2], Vec<f32>) {
    // powers of two, so that no whole sum rounds
    let twice = (0..width / SHORT_COLUMNS).map(|_| !one_size && random.byte(2) == 1);
    let twice = twice.collect::<Vec<_>>();
    let columns = twice.iter().flat_map(|&twice| [twice; SHORT_COLUMNS]);
    let made = columns.map(|twice| {
        let low = if one_size {
            7 * random.byte(2)
        } else {
            random.byte(8)
        };
        let mut own = Made {
            scale: if twice { 2. } else { 1. },
            rest: f64::from(low) - 3.5,
            codes: [0; 2],
        };
        let low = low.cast_signed();
        own.codes = [low, 7 - low].map(|low| 8 * own.high() + low);
        own
    });
    let mut made = made.collect::<Vec<_>>();
    let mut ahead: f64 = made
        .iter()
        .map(|own| 2. * own.scale * own.rest * own.value())
        .sum();
    // seven steps lead a code from one end of its half to the other
    for _ in 0..7 {
        for own in &mut made {
            if ahead >= own.step() {
                ahead -= own.step();
                own.codes[1] += own.high();
            }
        }
    }
    let least = made.iter_mut().min_by(|a, b| a.step().total_cmp(&b.step()));
    if let Some(own) = least {
        own.codes[1] -= lead * own.high();
    }
    let row = |which: usize| {
        let blocks = made.chunks(SHORT_COLUMNS).zip(&twice);
        let blocks = blocks.flat_map(|(columns, &twice)| {
            let scale = if twice { 0x1800_u16 } else { 0x1400 };
            let codes = columns.iter().map(move |own| {
                let code = own.codes.get(which).copied().unwrap_or(0);
                i8::try_from(code).unwrap_or(0).cast_unsigned()
            });
            scale.to_le_bytes().into_iter().chain(codes)
        });
        blocks.collect::<Vec<_>>()
    };
    #[allow(clippy::cast_possible_truncation)]
    let readout = made.iter().map(|own| own.value() as f32).collect();
    ([row(0), row(1)], readout)
}

fn made(width: usize, height: usize, broken: bool) -> ShortCase {
    const PAIRS: usize = 24;
    let mut random = Random(0x1226_2026);
    let mut rows = random_rows(&mut random, width, height);
    let mut readouts = Vec::new();
    let mut placed = [Vec::new(), Vec::new()];
    for pair in 0..PAIRS {
        let lead = i16::try_from(pair / 2 % 3).unwrap_or(0) - 1;
        let (own, readout) = against(&mut random, width, pair.is_multiple_of(2), lead);
        // the first row stands before the second in every other six
        let mut at = [2 * pair, 2 * pair + 1].map(|at| height * at / (2 * PAIRS) + 11);
        if pair / 6 % 2 == 1 {
            at.reverse();
        }
        for (at, own) in at.into_iter().zip(own) {
            if let Some(row) = rows.get_mut(at) {
                *row = own;
            }
        }
        for (list, at) in placed.iter_mut().zip(at) {
            list.push(u32::try_from(at).unwrap_or(0));
        }
        readouts.push(readout);
    }
    // a scale that is no number, an infinite one, and a row of nothing but the first
    let own = [
        (1, 1, 0x7e00_u16),
        (2, 1, 0x7c00),
        (height - 2, width / SHORT_COLUMNS, 0x7e00),
    ];
    for (at, blocks, scale) in own.into_iter().filter(|_| broken) {
        let row = rows.get_mut(at).into_iter();
        let row = row.flat_map(|row| row.as_chunks_mut::<BLOCK>().0);
        for [low, high, ..] in row.take(blocks) {
            [*low, *high] = scale.to_le_bytes();
        }
    }
    // the rows ahead by their whole codes, then those ahead by the short ones: such a token must not leave the other one out
    let [first, second] = placed;
    ShortCase {
        name: if broken { BROKEN } else { AGAINST },
        matrix: rows.concat(),
        readouts,
        hushed: vec![Vec::new(), first, second, vec![1, 2]],
    }
}

fn small(width: usize, height: usize) -> ShortCase {
    let mut random = Random(0x1227_2026);
    let mut rows = random_rows(&mut random, width, height);
    for [_, _, codes @ ..] in rows
        .iter_mut()
        .flat_map(|row| row.as_chunks_mut::<BLOCK>().0)
    {
        for code in codes {
            *code = (*code & 15).wrapping_sub(8);
        }
    }
    let twin = rows.get(height / 2).cloned().unwrap_or_default();
    if let Some(row) = rows.get_mut(height * 3 / 4) {
        row.clone_from(&twin);
    }
    let readouts = [0., 0., 0.02, 0.1].map(|share| {
        let values = codes(&twin).map(|code| random.normal() + share * code);
        values.collect()
    });
    ShortCase {
        name: SMALL,
        matrix: rows.concat(),
        readouts: readouts.to_vec(),
        hushed: vec![Vec::new()],
    }
}

/// **Every case**, over rows of `width` columns, whole blocks of them, and `height` rows, 256 at least.
#[must_use]
pub fn all(width: usize, height: usize) -> Vec<ShortCase> {
    vec![
        ordinary(width, height),
        made(width, height, false),
        made(width, height, true),
        small(width, height),
    ]
}
