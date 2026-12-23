// =============================================================================
// File: serial.rs
// Description: The sum of a row one by one, found by the 32 lanes of a warp side by side with the same bits.
// Example: let total = emit_serial_sum(&mut k, Real::F32, (lane, table), about, &walk, "summed")?;
// =============================================================================

//! The host adds the terms of a row in index order and rounds every step, which is a chain. Terms that are not negative
//! leave most of it to be found side by side. A lane has a run of the row, and knows about where the sum stands before it.
//!
//! Two starts that lie a multiple of four last places apart take the same steps through a run, that distance apart, while
//! both change their binade at the same term and do so once at most: every rounding, to the even one of two included, sees
//! the same last bits. So a lane adds its run to four starts near the true one, one for each value of the last two bits. It
//! also finds how far from them a start may lie: as far as the start itself and each of its sums stay clear of the ends of
//! the binades, less what the four can drift apart. The first lane then walks the runs. Each takes the true sum to the end
//! of the start with its last bits, plus their distance. A run whose start lies too far off is added one by one.

use crate::emitter::{EmitError, KernelBuilder, Reg, RegClass};

/// The numbers of a sum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Real {
    F32,
    F64,
}

/// The term `walk` hands over, with its column among four.
pub(super) type Add<'a> = &'a dyn Fn(&mut KernelBuilder, usize, Reg);
/// Hand every term of a run to a body in order, in code that carries the name.
pub(super) type Walk<'a> =
    &'a dyn Fn(&mut KernelBuilder, &str, Reg, Add<'_>) -> Result<(), EmitError>;

impl Real {
    const fn class(self) -> RegClass {
        match self {
            Self::F32 => RegClass::F32,
            Self::F64 => RegClass::F64,
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }

    const fn bytes(self) -> u32 {
        match self {
            Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    /// Bytes of a lane's findings: the four ends, then the words of the start, the room and a free word.
    const fn found(self) -> u32 {
        4 * self.bytes() + 16
    }

    /// Shared bytes that the lanes of a warp hand over.
    pub(super) const fn table(self) -> u32 {
        32 * self.found()
    }

    const fn zero(self) -> &'static str {
        match self {
            Self::F32 => "0f00000000",
            Self::F64 => "0d0000000000000000",
        }
    }

    /// One binade in units of the top word.
    const fn binade(self) -> u32 {
        match self {
            Self::F32 => 1 << 23,
            Self::F64 => 1 << 20,
        }
    }

    /// Units of the top word that the sums of two of the four starts can drift apart over a run of at most 96 terms: less
    /// than one last place a term, and three at the start.
    const fn drift(self) -> u32 {
        match self {
            Self::F32 => 100,
            Self::F64 => 4,
        }
    }

    /// The words with the last bits and with the exponent, which are one word of an FP32 number.
    fn words(self, k: &mut KernelBuilder, v: Reg) -> [Reg; 2] {
        let low = k.reg(RegClass::B32);
        match self {
            Self::F32 => {
                k.line(format!("mov.b32 {low}, {v};"));
                [low, low]
            }
            Self::F64 => {
                let top = k.reg(RegClass::B32);
                k.line(format!("mov.b64 {{{low}, {top}}}, {v};"));
                [low, top]
            }
        }
    }

    /// The number of a low and a top word.
    fn number(self, k: &mut KernelBuilder, [low, top]: [Reg; 2]) -> Reg {
        let v = k.reg(self.class());
        match self {
            Self::F32 => k.line(format!("mov.b32 {v}, {low};")),
            Self::F64 => k.line(format!("mov.b64 {v}, {{{low}, {top}}};")),
        };
        v
    }

    /// The number that the lane `distance` below holds, or a lane's own where there is none.
    fn below(self, k: &mut KernelBuilder, v: Reg, distance: u32) -> Reg {
        let [low, top] = self.words(k, v);
        let mut meet = |word: Reg| {
            let met = k.reg(RegClass::B32);
            k.line(format!(
                "shfl.sync.up.b32 {met}, {word}, {distance}, 0, 0xffffffff;"
            ));
            met
        };
        let low_met = meet(low);
        let top_met = if self == Self::F32 {
            low_met
        } else {
            meet(top)
        };
        self.number(k, [low_met, top_met])
    }
}

/// Add the 32 runs of a row in order. Every lane of a warp comes here, `lane` below 32, with about the sum of its own run.
/// `table` points at [`Real::table`] free shared bytes, `walk` hands over the terms of the run that a register names, and a
/// run has 96 terms at most. The first lane goes on with the sum, and the others at the label `done`. A sum of a NaN or past
/// the largest number is no number or infinite, as it is one by one.
pub(super) fn emit_serial_sum(
    k: &mut KernelBuilder,
    real: Real,
    (lane, table): (Reg, Reg),
    about: Reg,
    walk: Walk<'_>,
    done: &str,
) -> Result<Reg, EmitError> {
    let name = real.name();
    let [follows, valid] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    let [foot, end, room, tmp] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let near = k.reg(real.class());
    k.line(format!("mov.{name} {near}, {about};"));
    for distance in [1, 2, 4, 8, 16] {
        let below = real.below(k, near, distance);
        k.line(format!("setp.ge.u32 {valid}, {lane}, {distance};"));
        k.line(format!("@{valid} add.rn.{name} {near}, {near}, {below};"));
    }
    // The first run starts at zero itself, so its first end is the sum.
    let below = real.below(k, near, 1);
    k.line(format!("setp.ne.u32 {follows}, {lane}, 0;"));
    k.line(format!("@!{follows} mov.{name} {below}, {};", real.zero()));
    let [low, top] = real.words(k, below);
    k.line(format!("and.b32 {low}, {low}, 0xfffffffc;"));
    k.line(format!("and.b32 {foot}, {top}, {};", !(real.binade() - 1)));
    k.line(format!("sub.s32 {room}, {top}, {foot};"));
    k.line(format!("add.s32 {end}, {foot}, {};", real.binade()));
    // A true start on the other side of either end has last places of another size.
    k.line(format!("sub.s32 {tmp}, {end}, {top};"));
    k.line(format!("min.s32 {room}, {room}, {tmp};"));
    let ends: [Reg; 4] = std::array::from_fn(|last| {
        let bits = k.reg(RegClass::B32);
        k.line(format!("or.b32 {bits}, {low}, {last};"));
        let top = if real == Real::F32 { bits } else { top };
        real.number(k, [bits, top])
    });
    walk(k, "four_starts", lane, &|k, _, term| {
        for sum in ends {
            k.line(format!("add.rn.{name} {sum}, {sum}, {term};"));
        }
        let [_, top] = real.words(k, ends[0]);
        k.line(format!("sub.s32 {tmp}, {top}, {end};"));
        k.line(format!("abs.s32 {tmp}, {tmp};"));
        k.line(format!("min.s32 {room}, {room}, {tmp};"));
    })?;
    // The sums end within the next binade.
    let [_, last] = real.words(k, ends[0]);
    k.line(format!("add.s32 {end}, {end}, {};", real.binade()));
    k.line(format!("sub.s32 {tmp}, {end}, {last};"));
    k.line(format!("min.s32 {room}, {room}, {tmp};"));
    k.line(format!("sub.s32 {room}, {room}, {};", real.drift()));
    let [at, step] = [table, k.reg(RegClass::B64)];
    let (found, words) = (real.found(), 4 * real.bytes());
    k.line(format!("mad.wide.u32 {step}, {lane}, {found}, {at};"));
    for (i, pair) in ends.chunks(2).enumerate() {
        let place = 2 * real.bytes() * i as u32;
        k.line(format!(
            "st.shared.v2.{name} [{step}+{place}], {{{}, {}}};",
            pair[0], pair[1]
        ));
    }
    k.line(format!(
        "st.shared.v4.b32 [{step}+{words}], {{{low}, {top}, {room}, {room}}};"
    ));
    k.line("bar.warp.sync 0xffffffff;");
    k.line(format!("@{follows} bra {done};"));
    let total = k.reg(real.class());
    k.line(format!("mov.{name} {total}, {};", ends[0]));
    // What a lane found is asked for while the run before it is joined.
    let run = k.reg(RegClass::B32);
    let ahead: [Reg; 4] = std::array::from_fn(|_| k.reg(real.class()));
    let start: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let ask = |k: &mut KernelBuilder, guard: &str| {
        k.line(format!("add.u64 {step}, {step}, {found};"));
        for (i, pair) in ahead.chunks(2).enumerate() {
            k.line(format!(
                "{guard}ld.shared.v2.{name} {{{}, {}}}, [{step}+{}];",
                pair[0],
                pair[1],
                2 * real.bytes() * i as u32
            ));
        }
        let [low, top, room, free] = start;
        k.line(format!(
            "{guard}ld.shared.v4.b32 {{{low}, {top}, {room}, {free}}}, [{step}+{words}];"
        ));
    };
    k.line(format!("mov.u32 {run}, 1;"));
    ask(k, "");
    k.label("next_run")?;
    k.line(".pragma \"nounroll\";");
    for (to, from) in ends.into_iter().zip(ahead) {
        k.line(format!("mov.{name} {to}, {from};"));
    }
    for (to, from) in [low, top, room].into_iter().zip(start) {
        k.line(format!("mov.b32 {to}, {from};"));
    }
    k.line(format!("setp.lt.u32 {valid}, {run}, 31;"));
    ask(k, &format!("@{valid} "));
    let [bits, stands] = real.words(k, total);
    let [odd, upper] = [1, 2].map(|bit| {
        let holds = k.reg(RegClass::Pred);
        k.line(format!("and.b32 {tmp}, {bits}, {bit};"));
        k.line(format!("setp.ne.u32 {holds}, {tmp}, 0;"));
        holds
    });
    let [a, b, gained] = std::array::from_fn(|_| k.reg(real.class()));
    for (to, [even, uneven], bit) in [
        (a, [ends[0], ends[1]], odd),
        (b, [ends[2], ends[3]], odd),
        (gained, [a, b], upper),
    ] {
        k.line(format!("selp.{name} {to}, {uneven}, {even}, {bit};"));
    }
    k.line(format!("and.b32 {tmp}, {bits}, 3;"));
    k.line(format!("or.b32 {low}, {low}, {tmp};"));
    let near = real.number(k, [low, top]);
    let apart = k.reg(real.class());
    k.line(format!("sub.rn.{name} {apart}, {total}, {near};"));
    let [_, top] = real.words(k, near);
    k.line(format!("sub.s32 {tmp}, {stands}, {top};"));
    k.line(format!("abs.s32 {tmp}, {tmp};"));
    k.line(format!("setp.gt.s32 {valid}, {tmp}, {room};"));
    k.line(format!("@{valid} bra one_by_one;"));
    k.line(format!("add.rn.{name} {total}, {gained}, {apart};"));
    k.label("run_added")?;
    k.line(format!("add.u32 {run}, {run}, 1;"));
    k.line(format!("setp.ne.u32 {valid}, {run}, 32;"));
    k.line(format!("@{valid} bra next_run;"));
    k.line("bra serial_sum;");
    k.label("one_by_one")?;
    walk(k, "terms", run, &|k, _, term| {
        k.line(format!("add.rn.{name} {total}, {total}, {term};"));
    })?;
    k.line("bra run_added;");
    k.label("serial_sum")?;
    Ok(total)
}

#[cfg(test)]
mod tests;
