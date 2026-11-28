// =============================================================================
// File: device.rs
// Description: The generator's arithmetic decomposed into the thirty-two bit operations a gfx1201 lane has, so the mixing function a kernel needs is proved expressible before a kernel is written against it.
// Example: assert_eq!(device::counter_draw(seed, stream, counter).as_u64(), counter_draw(seed, stream, counter));
// =============================================================================

//! **What this module answers, and why it is a module rather than a comment.**
//!
//! `evidence/TF-P02-034/sampling-on-the-card.md` prices a nucleus sampler on the card at `19.5 µs`
//! against the host's `2 574 µs`, and its §4.2 records the one thing that stopped the kernel being
//! written: the card has to compute the draw itself — the seed and the position arrive as kernel
//! arguments and *nothing* is derived locally — so the increment and the finalizer have to be
//! reachable from an emitter. A generator whose mixing function the emitter cannot express is a
//! generator that will be transcribed by hand into assembly, which is the copy this crate exists to
//! prevent, one floor down.
//!
//! So the decomposition is written here, in Rust, and **proved equal** to
//! [`crate::counter_draw`] rather than asserted to be. What the kernel author transcribes is this
//! module, instruction for instruction, and [`REQUIRED_MNEMONICS`] is the closed list of what the
//! transcription needs.
//!
//! ## The instructions this tree does not emit yet
//!
//! Every operation below is available to a gfx1201 lane, and since 2026-08-26 every mnemonic in
//! [`REQUIRED_MNEMONICS`] appears in `runtime/backends/amd/asm/` —
//! [`MNEMONICS_THIS_TREE_DOES_NOT_YET_EMIT`] is empty, and the kernel that emptied it is
//! `nucleus_sampling_gfx1201_v1.s`. The list stays because it is what makes a missing instruction
//! a failure rather than a discovery halfway through writing a kernel.
//!
//! Two shapes were deliberately **not** used, and both for the same reason — they would have added
//! mnemonics for nothing:
//!
//! - a sixty-four bit shift is three thirty-two bit instructions here, because every shift the
//!   finalizer takes is under thirty-two and `v_lshl_or_b32` — which this tree emits ninety-five
//!   times — folds the halves in one;
//! - a sixty-four bit addition takes its carry from a comparison rather than from
//!   `v_add_co_u32`/`v_add_co_ci_u32`, because `v_cmp_lt_u32` and `v_cndmask_b32` are already here
//!   and the carry pair is not. It is one instruction longer and needs nothing new.

/// A sixty-four bit value as the two thirty-two bit registers a lane holds it in.
///
/// `low` is bits `0..32` and `high` is bits `32..64`, which is the order a `v[n:n+1]` pair is read
/// in and the order [`Self::as_u64`] reassembles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Word64 {
    /// Bits `0..32`.
    pub low: u32,
    /// Bits `32..64`.
    pub high: u32,
}

impl Word64 {
    /// The pair a host value is loaded into.
    #[must_use]
    pub const fn of(value: u64) -> Self {
        Self {
            low: value as u32,
            high: (value >> 32) as u32,
        }
    }

    /// The pair read back as one number. Host-side only: the card never needs this.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        ((self.high as u64) << 32) | self.low as u64
    }
}

/// One operation of the decomposition, and the instructions that perform it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceOperation {
    /// What it does, in the words the kernel's comments will use.
    pub what: &'static str,
    /// The gfx1201 mnemonics one application of it emits.
    pub mnemonics: &'static [&'static str],
}

/// The whole instruction vocabulary the generator needs on the card.
///
/// **Closed on purpose.** A kernel that reaches for a ninth mnemonic is a kernel doing something
/// this module did not prove, and the list is here so that reach is visible in a diff.
pub const OPERATIONS: &[DeviceOperation] = &[
    DeviceOperation {
        what: "exclusive or of two sixty-four bit values",
        mnemonics: &["v_xor_b32"],
    },
    DeviceOperation {
        what: "logical right shift by one to thirty-one bits",
        mnemonics: &["v_lshrrev_b32", "v_lshl_or_b32"],
    },
    DeviceOperation {
        what: "wrapping sixty-four bit product",
        mnemonics: &["v_mul_lo_u32", "v_mul_hi_u32", "v_add_u32"],
    },
    DeviceOperation {
        what: "wrapping sixty-four bit sum, carry taken from a comparison",
        mnemonics: &["v_add_u32", "v_cmp_lt_u32", "v_cndmask_b32"],
    },
];

/// Every mnemonic [`OPERATIONS`] names, without repeats, in the order they first appear.
pub const REQUIRED_MNEMONICS: &[&str] = &[
    "v_xor_b32",
    "v_lshrrev_b32",
    "v_lshl_or_b32",
    "v_mul_lo_u32",
    "v_mul_hi_u32",
    "v_add_u32",
    "v_cmp_lt_u32",
    "v_cndmask_b32",
];

/// The mnemonics of [`REQUIRED_MNEMONICS`] that `runtime/backends/amd/asm/` does not emit today.
///
/// **None, since 2026-08-26.** It held one — `v_mul_hi_u32`, the unsigned high half of a
/// thirty-two by thirty-two bit product and the pair of the `v_mul_lo_u32` this tree emits
/// ninety-seven times — and the list was written to fail in both directions so that the day a
/// kernel emitted it the declaration would fail rather than rot. That day is
/// `asm/nucleus_sampling_gfx1201_v1.s`, which computes the draw on the card out of a seed and a
/// position and needs the wrapping sixty-four bit product to do it.
///
/// **The list is kept empty rather than deleted.** It is the thing that says a generator needing an
/// instruction nobody emits is a generator that gets transcribed by hand, and the test the backend
/// holds it with reads `asm/` in both directions: an entry added here that the sources *do* emit
/// fails, and a required mnemonic missing from the sources with no entry here fails too.
pub const MNEMONICS_THIS_TREE_DOES_NOT_YET_EMIT: &[&str] = &[];

/// `a ^ b`. Two `v_xor_b32`.
#[must_use]
pub const fn xor(a: Word64, b: Word64) -> Word64 {
    Word64 {
        low: a.low ^ b.low,
        high: a.high ^ b.high,
    }
}

/// `value >> shift`, for a shift of one to thirty-one bits.
///
/// `v_lshrrev_b32` on each half, and `v_lshl_or_b32` to fold the bits the high half lends the low
/// one. A shift of zero or of thirty-two and over is not a shape the finalizer takes — its four
/// shifts are 30, 27, 30 and 31 — and this returns the value unchanged rather than performing a
/// shift the hardware leaves undefined, because a kernel that reached here with such a shift has a
/// defect the answer would hide.
#[must_use]
pub const fn shift_right(value: Word64, shift: u32) -> Word64 {
    if shift == 0 || shift >= 32 {
        return value;
    }
    Word64 {
        low: (value.low >> shift) | (value.high << (32 - shift)),
        high: value.high >> shift,
    }
}

/// `a * b`, wrapping at sixty-four bits.
///
/// The three partial products a truncated sixty-four bit multiply needs, and the fourth —
/// `a.high * b.high` — is not one of them: it lands entirely above bit sixty-four. `v_mul_lo_u32`
/// three times, `v_mul_hi_u32` once, `v_add_u32` twice; the carries out of those two additions are
/// above the word and are dropped, which is what "wrapping" means here.
#[must_use]
pub const fn multiply(a: Word64, b: Word64) -> Word64 {
    let low = a.low.wrapping_mul(b.low);
    let carried = ((a.low as u64 * b.low as u64) >> 32) as u32;
    let high = carried
        .wrapping_add(a.low.wrapping_mul(b.high))
        .wrapping_add(a.high.wrapping_mul(b.low));
    Word64 { low, high }
}

/// `a + b`, wrapping at sixty-four bits.
///
/// The carry out of the low half is `sum < a.low`, which is `v_cmp_lt_u32` into a mask and
/// `v_cndmask_b32` into a zero or a one. That is one instruction more than the carry pair and it
/// needs no mnemonic this tree does not already emit.
#[must_use]
pub const fn add(a: Word64, b: Word64) -> Word64 {
    let low = a.low.wrapping_add(b.low);
    let carry = if low < a.low { 1_u32 } else { 0_u32 };
    Word64 {
        low,
        high: a.high.wrapping_add(b.high).wrapping_add(carry),
    }
}

/// [`crate::split_mix64`], in the operations above and nothing else.
#[must_use]
pub const fn split_mix64(value: Word64) -> Word64 {
    let mut z = xor(value, shift_right(value, 30));
    z = multiply(z, Word64::of(crate::FIRST_FINALIZER_MULTIPLIER));
    z = xor(z, shift_right(z, 27));
    z = multiply(z, Word64::of(crate::SECOND_FINALIZER_MULTIPLIER));
    xor(z, shift_right(z, 31))
}

/// [`crate::counter_draw`], in the operations above and nothing else.
///
/// **This is what a gfx1201 sampler runs.** The seed, the stream and the position arrive as kernel
/// arguments — three sixty-four bit values in six scalar registers — and the draw is derived here,
/// in integer arithmetic, which has no last digit for the host and the card to disagree about.
#[must_use]
pub const fn counter_draw(seed: Word64, stream: Word64, counter: Word64) -> Word64 {
    let stepped = add(
        add(seed, stream),
        multiply(Word64::of(crate::GOLDEN_GAMMA), counter),
    );
    split_mix64(xor(split_mix64(stepped), stream))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sample of triples that is not drawn from the thing under test.
    ///
    /// A Lehmer step over a modulus this crate names nowhere else, so a defect in the generator
    /// cannot hide by choosing the inputs it is tested on.
    fn sample() -> impl Iterator<Item = u64> {
        let mut state: u64 = 0x0123_4567_89ab_cdef;
        core::iter::from_fn(move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            Some(state)
        })
    }

    /// The values a sixty-four bit decomposition is most likely to be wrong about.
    const EDGES: [u64; 10] = [
        0,
        1,
        u64::MAX,
        1 << 31,
        1 << 32,
        (1 << 32) - 1,
        u32::MAX as u64,
        (u32::MAX as u64) << 32,
        0xffff_ffff_0000_0000,
        0x0000_0000_ffff_ffff,
    ];

    /// **The whole point of this module: the word form is the sixty-four bit form.**
    ///
    /// If it is not, a kernel transcribed from here draws a different token from the host on the
    /// same seed and the same position, and the determinism contract
    /// `a_resumed_position_draws_what_the_first_pass_drew` protects is broken on the card while
    /// still passing on the host.
    #[test]
    fn the_word_form_computes_what_the_sixty_four_bit_form_computes() {
        let mut checked = 0_usize;
        for value in EDGES.into_iter().chain(sample().take(4_096)) {
            assert_eq!(
                split_mix64(Word64::of(value)).as_u64(),
                crate::split_mix64(value),
                "the finalizer disagrees at {value:#018x}"
            );
            checked += 1;
        }
        assert_eq!(checked, EDGES.len() + 4_096, "the sample was not walked");
    }

    /// The same, for the whole draw: the increment, the addition, both finalizer rounds and the
    /// stream fold.
    #[test]
    fn the_word_form_of_a_draw_is_the_draw() {
        let mut checked = 0_usize;
        let mut values = sample();
        for counter in EDGES.into_iter().chain(sample().take(512)) {
            let seed = values.next().unwrap_or(0);
            let stream = values.next().unwrap_or(0);
            assert_eq!(
                counter_draw(Word64::of(seed), Word64::of(stream), Word64::of(counter)).as_u64(),
                crate::counter_draw(seed, stream, counter),
                "the draw disagrees at seed={seed:#018x} stream={stream:#018x} counter={counter}"
            );
            checked += 1;
        }
        assert_eq!(checked, EDGES.len() + 512, "the sample was not walked");
    }

    /// The three primitives, each against the arithmetic it stands for, over the edges a
    /// decomposition gets wrong: a carry out of the low half, a shift that crosses the boundary,
    /// and a product whose high half is not zero.
    #[test]
    fn each_primitive_is_the_arithmetic_it_stands_for() {
        let mut values = sample();
        for value in EDGES.into_iter().chain(sample().take(1_024)) {
            let other = values.next().unwrap_or(0);
            assert_eq!(
                add(Word64::of(value), Word64::of(other)).as_u64(),
                value.wrapping_add(other),
                "sum at {value:#018x} + {other:#018x}"
            );
            assert_eq!(
                multiply(Word64::of(value), Word64::of(other)).as_u64(),
                value.wrapping_mul(other),
                "product at {value:#018x} * {other:#018x}"
            );
            assert_eq!(
                xor(Word64::of(value), Word64::of(other)).as_u64(),
                value ^ other,
                "exclusive or at {value:#018x}"
            );
            for shift in 1..32_u32 {
                assert_eq!(
                    shift_right(Word64::of(value), shift).as_u64(),
                    value >> shift,
                    "shift of {shift} at {value:#018x}"
                );
            }
        }
    }

    /// The declared vocabulary is the vocabulary the code uses.
    ///
    /// A list of mnemonics nobody checks is a list that describes an earlier version of the
    /// decomposition. This holds [`REQUIRED_MNEMONICS`] to [`OPERATIONS`] in both directions, and
    /// the not-yet-emitted list to being a subset of it. What the *tree* emits is checked in
    /// `tenta-backend-amd`, which is the crate that owns the sources.
    #[test]
    fn the_declared_vocabulary_is_closed_and_agrees_with_itself() {
        for operation in OPERATIONS {
            for mnemonic in operation.mnemonics {
                assert!(
                    REQUIRED_MNEMONICS.contains(mnemonic),
                    "`{mnemonic}` performs `{}` and is not in the required list",
                    operation.what
                );
            }
        }
        for mnemonic in REQUIRED_MNEMONICS {
            assert!(
                OPERATIONS
                    .iter()
                    .any(|operation| operation.mnemonics.contains(mnemonic)),
                "`{mnemonic}` is required by no operation"
            );
        }
        for mnemonic in MNEMONICS_THIS_TREE_DOES_NOT_YET_EMIT {
            assert!(
                REQUIRED_MNEMONICS.contains(mnemonic),
                "`{mnemonic}` is declared new and is not required at all"
            );
        }
        for (position, mnemonic) in REQUIRED_MNEMONICS.iter().enumerate() {
            assert!(
                !REQUIRED_MNEMONICS[..position].contains(mnemonic),
                "`{mnemonic}` is listed twice"
            );
        }
    }
}
