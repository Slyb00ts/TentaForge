// =============================================================================
// File: tests.rs
// Description: The side by side sum of a row against the sum one by one, with every start placed around the ends of a binade.
// Example: cargo test -p tenta-backend-nvidia --features nvidia --lib nemochonk::serial
// =============================================================================

use super::super::residual::tests::{Memory, interpret};
use super::*;
use crate::emitter::PtxKernel;
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// The sum of a row of 32 runs of `run` terms, with what the lanes believe of their runs handed in, so that a test places
/// a start and the guess of it where it wants. Behind the sum stands how many terms were added one by one.
fn sums(target: Target, real: Real, run: u32) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "sums")?;
    k.exact_block([32, 1, 1])?;
    k.shared(real.table(), 0);
    for name in ["terms", "about", "found"] {
        k.param(name, ArgKind::Ptr)?;
    }
    let [terms, about, found] = ["terms", "about", "found"].map(|name| k.ld_param(name));
    let [terms, about, found] = [terms?, about?, found?];
    let [lane, row, slow] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let table = k.reg(RegClass::B64);
    let own = k.reg(real.class());
    let (name, bytes) = (real.name(), real.bytes());
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mov.u32 {slow}, 0;"));
    k.line(format!("mov.u64 {table}, smem;"));
    for (at, size) in [(terms, 32 * run * bytes), (about, 32 * bytes), (found, 16)] {
        k.line(format!("mad.wide.u32 {at}, {row}, {size}, {at};"));
    }
    k.line(format!("mad.wide.u32 {about}, {lane}, {bytes}, {about};"));
    k.line(format!("ld.global.{name} {own}, [{about}+0];"));
    let walk = |k: &mut KernelBuilder, road: &str, which: Reg, add: Add<'_>| {
        let from = k.reg(RegClass::B64);
        k.line(format!(
            "mad.wide.u32 {from}, {which}, {}, {terms};",
            run * bytes
        ));
        for i in 0..run {
            let term = k.reg(real.class());
            k.line(format!("ld.global.{name} {term}, [{from}+{}];", bytes * i));
            add(k, i as usize % 4, term);
        }
        if road == "terms" {
            k.line(format!("add.u32 {slow}, {slow}, {run};"));
        }
        Ok(())
    };
    let total = emit_serial_sum(&mut k, real, (lane, table), own, &walk, "summed")?;
    k.line(format!("st.global.{name} [{found}+0], {total};"));
    k.line(format!("st.global.b32 [{found}+8], {slow};"));
    k.label("summed")?;
    k.line("ret;");
    k.finish()
}

/// Rows of terms with the guesses of their runs, and the words of the sums one by one.
struct Rows {
    real: Real,
    run: usize,
    terms: Vec<f64>,
    about: Vec<f64>,
}

impl Rows {
    fn new(real: Real, run: usize) -> Self {
        let [terms, about] = [vec![], vec![]];
        Self {
            real,
            run,
            terms,
            about,
        }
    }

    fn round(&self, v: f64) -> f64 {
        match self.real {
            Real::F32 => f64::from(v as f32),
            Real::F64 => v,
        }
    }

    fn sum(&self, from: f64, terms: &[f64]) -> f64 {
        terms.iter().fold(from, |sum, term| self.round(sum + term))
    }

    fn bytes(&self, values: &[f64]) -> Vec<u8> {
        let words = values.iter();
        match self.real {
            Real::F32 => words.flat_map(|&v| (v as f32).to_le_bytes()).collect(),
            Real::F64 => words.flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    /// A row whose run `at` starts at `start`, which its lanes take for `guess`, and adds `terms`. The runs behind it add
    /// `then` a term, and their lanes know about where they start.
    fn push(&mut self, at: usize, [start, guess]: [f64; 2], terms: &[f64], then: f64) {
        let first = self.terms.len();
        self.terms.resize(first + 32 * self.run, self.round(then));
        let row = &mut self.terms[first..];
        row[..at * self.run].fill(0.);
        row[0] = start;
        row[at * self.run..][..self.run].copy_from_slice(terms);
        let end = self.sum(start, terms);
        let about = (0..32).map(|lane| match lane {
            0 => guess,
            _ if lane == at => self.round(end - guess).max(0.),
            _ if lane < at => 0.,
            _ => self.round(then * self.run as f64),
        });
        let about: Vec<f64> = about.collect();
        self.about.extend(about);
    }

    /// Compare what a card or the interpreter found, 16 bytes a row, and give the terms that were added one by one.
    fn check(&self, found: &[u8], case: &str) -> u64 {
        let rows = self.terms.chunks(32 * self.run);
        assert_eq!(found.len(), 16 * rows.len());
        let mut slow = 0;
        let mut wrong = 0;
        for (row, (terms, found)) in rows.zip(found.as_chunks::<16>().0).enumerate() {
            let word = u64::from_le_bytes(found[..8].try_into().unwrap());
            let sum = match self.real {
                Real::F32 => f64::from(f32::from_bits(word as u32)),
                Real::F64 => f64::from_bits(word),
            };
            let expected = self.sum(0., terms);
            if sum.to_bits() != expected.to_bits() {
                wrong += 1;
                if wrong == 1 {
                    eprintln!("{case}: row {row} sums to {sum:e} for {expected:e}");
                }
            }
            slow += u64::from(u32::from_le_bytes(found[8..12].try_into().unwrap()));
        }
        let rows = found.len() / 16;
        assert_eq!(wrong, 0, "{case}: wrong rows of {rows}");
        slow
    }
}

fn noise(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

const KINDS: usize = 14;
const RUN: usize = 8;

/// The terms of a run that starts near the power of two `top`, whose sums have the last place `last` below it: nothing,
/// ties to even of both sizes, a step across the end at once, late or over two binades, and sums that stand on the end.
fn terms(kind: usize, top: f64, last: f64, starts: [f64; 2], seed: &mut u64) -> [f64; RUN] {
    let half = last * 0.5;
    let mix = [half, last, 3. * half, 0., 5. * half, half, last, 7. * half];
    let far = [0.4 * top, 0.9 * top, 1.2 * top];
    let behind = |first: f64| std::array::from_fn(|i| if i == 0 { first } else { mix[i] });
    match kind {
        0 => [0.; RUN],
        1 => [half; RUN],
        2 => [3. * half; RUN],
        3 => mix,
        4 => [last; RUN],
        5 => [3. * last; RUN],
        6 => behind(far[0]),
        7 => std::array::from_fn(|i| if i == 0 { far[0] } else { last }),
        8 => std::array::from_fn(|i| if i == 4 { far[0] } else { mix[i] }),
        9 => std::array::from_fn(|i| if i % 4 == 1 { far[1 + i / 4] } else { mix[i] }),
        10 => behind((top - starts[0]).max(0.)),
        11 => behind((top - starts[1]).max(0.)),
        12 => std::array::from_fn(|_| (noise(seed) % 400) as f64 * half),
        _ => std::array::from_fn(|_| top * f64::exp2(-((noise(seed) >> 20) as f64 % 30.))),
    }
}

/// Every pair of a true start and its guess, each of `places` away from a power of two, at one of the 31 borders between
/// the runs. A place is a last one, or for `wide` FP64 rows one of the top word, with a few last ones beside it.
fn border(real: Real, places: &[i32], kind: usize, wide: bool, turn: usize) -> Rows {
    let mut rows = Rows::new(real, RUN);
    let mut seed = 0x9e37_79b9_7f4a_7c15 + kind as u64;
    for (i, &a) in places.iter().enumerate() {
        for (j, &b) in places.iter().enumerate() {
            let count = i * places.len() + j + turn;
            let digits = if real == Real::F32 { 24 } else { 53 };
            let least = if real == Real::F32 { -126 } else { -1022 };
            let power = if count % 16 == 15 {
                least
            } else {
                (count * 7 % 60) as i32 - 30
            };
            let top = f64::exp2(f64::from(power));
            // The numbers below the least power have its own last place.
            let last = top * f64::exp2(-f64::from(digits - i32::from(power == least)));
            let place = if wide { last * f64::exp2(32.) } else { last };
            let start = |away: i32, beside: i32| {
                let beside = if wide { f64::from(beside) * last } else { 0. };
                rows.round(top + f64::from(away) * place + beside)
            };
            let starts = [start(a, b % 5), start(b, 0)];
            let terms = terms(kind, top, last, starts, &mut seed).map(|v| rows.round(v));
            rows.push(
                1 + count % 31,
                starts,
                &terms,
                (count % 5) as f64 * last * 0.5,
            );
        }
    }
    rows
}

/// The host adds a few rows of every kind. A guess on the other side of the power of two than the true start is the case
/// that no random row of a test ever met, and that a prompt of 8,192 tokens did.
#[test]
fn a_start_beside_the_end_of_a_binade_keeps_the_sum() {
    let kernel = sums(Target::Sm121a, Real::F32, RUN as u32).unwrap();
    let places = [-160, -101, -4, -1, 0, 3, 102];
    for kind in 0..KINDS {
        let rows = border(Real::F32, &places, kind, false, 5 * kind);
        let count = places.len() * places.len();
        let mut memory = Memory::new(Real::F32.table() as usize);
        let args = [
            memory.add(rows.bytes(&rows.terms)),
            memory.add(rows.bytes(&rows.about)),
            memory.add(vec![0; 16 * count]),
        ];
        let launch = LaunchConfig {
            grid: [count as u32, 1, 1],
            block: [32, 1, 1],
            dynamic_shared_bytes: 0,
        };
        interpret(&kernel, &launch, &args, &mut memory, false);
        let found = memory.row(args[2], 4 * count);
        let found: Vec<u8> = found.iter().flat_map(|v| v.to_le_bytes()).collect();
        rows.check(&found, &format!("kind {kind}"));
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod card {
    use super::*;
    use crate::driver::{Arg, Card, Driver, ModuleMap};
    use std::sync::Arc;

    struct Bench {
        card: Arc<Card>,
        modules: ModuleMap,
        target: Target,
    }

    impl Bench {
        fn open() -> Self {
            let card = Driver::load().unwrap().open(0).unwrap();
            let target = crate::engine::target_of(&card).unwrap();
            let modules = ModuleMap::new();
            Self {
                card,
                modules,
                target,
            }
        }

        fn run(&self, rows: &Rows, case: &str) -> u64 {
            let kernel = sums(self.target, rows.real, rows.run as u32).unwrap();
            let (descriptor, image) = (&kernel.descriptor, &kernel.image);
            let program = self.modules.load(&self.card, descriptor, image).unwrap();
            let count = rows.about.len() / 32;
            let place = |values: &[f64]| {
                let bytes = rows.bytes(values);
                let buffer = self.card.alloc(bytes.len()).unwrap();
                buffer.write(&bytes).unwrap();
                buffer
            };
            let [terms, about] = [&rows.terms, &rows.about].map(|values| place(values));
            let found = self.card.alloc(16 * count).unwrap();
            found.write(&vec![0; 16 * count]).unwrap();
            let launch = LaunchConfig {
                grid: [count as u32, 1, 1],
                block: [32, 1, 1],
                dynamic_shared_bytes: 0,
            };
            let args = [Arg::Ptr(&terms), Arg::Ptr(&about), Arg::Ptr(&found)];
            program.launch(&launch, &args, None).unwrap();
            let mut read = vec![1; 16 * count];
            found.read(&mut read).unwrap();
            rows.check(&read, case)
        }
    }

    /// Every pair of a start and a guess of it within 40 last places of a power of two, and farther ones, for every kind of
    /// run and at every border of the runs. One in two of the farther guesses can be taken.
    #[test]
    #[ignore = "opens card 0"]
    fn every_start_beside_the_end_of_a_binade_keeps_the_sum() {
        let bench = Bench::open();
        let near: Vec<i32> = (-40..=40).collect();
        let far: Vec<i32> = (-40..=40).map(|i| i * 9).collect();
        for (real, wide) in [(Real::F32, false), (Real::F64, false), (Real::F64, true)] {
            for places in [&near, &far] {
                for kind in 0..KINDS {
                    let rows = border(real, places, kind, wide, kind);
                    let case = format!("{real:?} {wide} {} kind {kind}", places[0]);
                    bench.run(&rows, &case);
                }
            }
        }
    }

    /// Rows like the squares of a stream, a few of them large, whose lanes sum their own runs for a guess.
    #[test]
    #[ignore = "opens card 0"]
    fn a_row_of_squares_keeps_the_sum_and_most_of_its_lanes() {
        let bench = Bench::open();
        let mut seed = 0x9e37_79b9_7f4a_7c15;
        for real in [Real::F32, Real::F64] {
            let mut slow = 0;
            let (launches, count) = (12, 2048);
            for _ in 0..launches {
                let mut rows = Rows::new(real, 96);
                for row in 0..count {
                    let spread = [1., 6., 20.][row % 3];
                    for _ in 0..3072 {
                        let bits = noise(&mut seed);
                        let unit = (bits >> 40) as f64 * f64::exp2(-24.);
                        let small = f64::exp2(-((bits & 0xffff) as f64 * spread / 65_536.));
                        let large = if bits >> 16 & 0x3ff == 0 { 60. } else { 1. };
                        let value = rows.round(unit * small * large);
                        rows.terms.push(rows.round(value * value));
                    }
                }
                rows.about = rows.terms.chunks(96).map(|run| rows.sum(0., run)).collect();
                slow += bench.run(&rows, &format!("{real:?}"));
            }
            let share = slow as f64 / (launches * count * 3072) as f64;
            eprintln!("{real:?}: {:.2} % of the terms one by one", 100. * share);
            assert!(share < 0.2, "{real:?}: {share}");
        }
    }
}
