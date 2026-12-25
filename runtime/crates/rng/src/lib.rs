// =============================================================================
// File: lib.rs
// Description: The one definition of this workspace's deterministic generator arithmetic: SplitMix64's increment and finalizer, the counter-based draw built from them, and the unit interval they map onto.
// Example: let bits = tenta_rng::counter_draw(seed, stream, counter);
// =============================================================================
#![no_std]
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! **Why this crate exists, in one sentence from the tree's own gate.**
//! `runtime/tools/task-validator/data/duplicate-constant-allowlist.md` carried a line excusing
//! [`GOLDEN_GAMMA`] in two crates and said of it: *"The right answer is a shared generator crate
//! and it is routed to `TF-P02-030`; until that exists, this entry records that the two are the
//! same number for the same published reason. If a third copy appears, that is a signal the shared
//! crate is overdue, not a signal to widen this line."* A third copy was asked for on 2026-08-26,
//! by the reference for a gfx1201 nucleus sampler that has to compute the draw on the card. The
//! line was not widened; this crate is what the line said to build instead, and the line is gone.
//!
//! ## What is here and what is not
//!
//! The **arithmetic** of the generator, and nothing above it. There is no request here, no stream
//! derivation policy, no checkpoint encoding and no sampling: `tenta-processors` owns
//! `LogicalRng` — the logical resource chapter 21 describes, with its branches, its consumption
//! counter and its checkpoint — and calls into this crate for the numbers. `tenta-transport` owns
//! its own `xorshift64*` and calls in only for the constant. A crate that reaches this one has not
//! reached a step of `ARCH-REQUEST-FLOW`; it has reached a multiplication.
//!
//! ## Three rules, each of them a test rather than a paragraph
//!
//! - **The algorithm is external and this crate transcribes it.** `SplitMix64` is published, its
//!   increment is `2^64 / phi` rounded odd, and its finalizer is four multiplications and four
//!   shifts. [`tests::the_published_split_mix64_vectors_are_what_this_crate_computes`] holds the
//!   transcription to the reference implementation's own output rather than to itself.
//! - **A draw is a pure function of `(seed, stream, counter)`.** Nothing here has state, so
//!   preemption, migration and a resume from a `CommittedSafePoint` cannot change an answer.
//!   [`counter_draw`] is the whole of it.
//! - **It has to be computable on a card.** Every operation used below is available to a gfx1201
//!   lane holding a sixty-four bit value in two thirty-two bit registers, and [`device`] is that
//!   decomposition written out and proved equal to the arithmetic here. A generator whose mixing
//!   function the emitter could not express would be a generator that gets copied again.
//!
//! This is a **sampling** generator, not a cryptographic one. It is chosen for reproducibility and
//! avalanche, and every entry point here says so.

pub mod device;

/// The odd increment of `SplitMix64`. `2^64 / phi`, rounded to an odd number.
///
/// A property of a named external algorithm, not a decision this project makes: a copy that drifted
/// towards some local use would stop being `SplitMix64`. It is one value in one place for exactly
/// that reason.
pub const GOLDEN_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

/// **A seed that draws**: zero is replaced by [`GOLDEN_GAMMA`], every other seed is itself.
///
/// Both generators of this workspace are fixed at zero. [`split_mix64`] answers zero for zero, so [`counter_draw`] of seed
/// zero, stream zero and counter zero is exactly zero: the first token of an answer drawn by seed zero was the first of
/// the vocabulary with any weight at all, whatever the model made likely.
#[must_use]
pub const fn nonzero_seed(seed: u64) -> u64 {
    if seed == 0 { GOLDEN_GAMMA } else { seed }
}

/// The first multiplier of `SplitMix64`'s finalizer.
const FIRST_FINALIZER_MULTIPLIER: u64 = 0xbf58_476d_1ce4_e5b9;

/// The second multiplier of `SplitMix64`'s finalizer.
const SECOND_FINALIZER_MULTIPLIER: u64 = 0x94d0_49bb_1331_11eb;

/// `2^53` exactly, as an `f64`: the denominator [`unit_from_bits`] divides by.
const FIFTY_THREE_BITS: f64 = 9_007_199_254_740_992.0;

/// `SplitMix64`'s finalizer: the avalanche function, applied to a value the caller has already
/// derived.
///
/// Four multiplications and four shifts, written out rather than taken from a crate because this
/// workspace has two external dependencies and this is not one of them.
#[must_use]
pub const fn split_mix64(value: u64) -> u64 {
    let mut z = value;
    z ^= z >> 30;
    z = z.wrapping_mul(FIRST_FINALIZER_MULTIPLIER);
    z ^= z >> 27;
    z = z.wrapping_mul(SECOND_FINALIZER_MULTIPLIER);
    z ^ (z >> 31)
}

/// The `counter`-th draw of one stream of one seed.
///
/// **Pure, and that is the contract rather than a property.** The generator has no history: the
/// `n`-th draw of a stream is this function of three numbers, so a request that is preempted,
/// migrated or resumed from a checkpoint draws what it would have drawn. `LogicalRng::seek` in
/// `tenta-processors` is meaningful precisely because this is a function of the counter and not a
/// state machine, and `a_resumed_position_draws_what_the_first_pass_drew` is where that is asserted.
///
/// Not a cryptographic generator: it decides which token is sampled.
#[must_use]
pub const fn counter_draw(seed: u64, stream: u64, counter: u64) -> u64 {
    let value = split_mix64(
        seed.wrapping_add(stream)
            .wrapping_add(GOLDEN_GAMMA.wrapping_mul(counter)),
    );
    split_mix64(value ^ stream)
}

/// The stream tag of one branch, from a seed and a branch index.
///
/// Derived from the seed and the index alone — never from how many draws the parent has taken — so
/// running branch 2 before branch 0 cannot change either branch's answer. The `+ 1` is what keeps
/// branch 0 from deriving the root stream, which is the tag `0`.
#[must_use]
pub const fn branch_stream(seed: u64, branch: u32) -> u64 {
    split_mix64(seed ^ split_mix64(GOLDEN_GAMMA.wrapping_mul(branch as u64 + 1)))
}

/// A draw's bits as a value in `[0, 1)`.
///
/// Fifty-three bits over `2^53`, which is every `f64` in the interval that has a chance of being
/// hit and none that cannot. The result is never exactly `1.0`, so a cumulative comparison against
/// a normalized distribution always finds a bucket.
#[must_use]
pub fn unit_from_bits(bits: u64) -> f64 {
    (bits >> 11) as f64 / FIFTY_THREE_BITS
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A replaced zero seed draws inside the range at the counter where zero drew zero**, and no other seed moves.
    ///
    /// **Mutation.** Return the seed as it is: the first draw is zero.
    #[test]
    fn a_zero_seed_is_replaced_and_no_other() {
        assert_eq!(counter_draw(0, 0, 0), 0, "the point this stands for");
        for counter in 0..4_096 {
            let draw = counter_draw(nonzero_seed(0), 0, counter);
            assert_ne!(draw >> 44, 0, "in the lowest 2^-20 at {counter}");
        }
        for seed in [1, 2, 7, GOLDEN_GAMMA, u64::MAX] {
            assert_eq!(nonzero_seed(seed), seed);
        }
    }

    /// **The transcription, held to the published algorithm and not to itself.**
    ///
    /// `SplitMix64`'s reference implementation is `x += 0x9e3779b97f4a7c15; z = x;
    /// z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9; z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
    /// return z ^ (z >> 31);` — so a generator seeded at zero emits the values below, and any tree
    /// that computes them is computing `SplitMix64` rather than something that resembles it.
    ///
    /// A test of a constant against the same constant proves nothing. This one is the first eight
    /// outputs of the published state machine, which fixes the increment, both multipliers, all
    /// four shifts and the order they run in.
    #[test]
    fn the_published_split_mix64_vectors_are_what_this_crate_computes() {
        const PUBLISHED: [u64; 8] = [
            0xe220_a839_7b1d_cdaf,
            0x6e78_9e6a_a1b9_65f4,
            0x06c4_5d18_8009_454f,
            0xf88b_b8a8_724c_81ec,
            0x1b39_896a_51a8_749b,
            0x53cb_9f0c_747e_a2ea,
            0x2c82_9abe_1f45_32e1,
            0xc584_133a_c916_ab3c,
        ];
        let mut state: u64 = 0;
        for (index, expected) in PUBLISHED.iter().enumerate() {
            state = state.wrapping_add(GOLDEN_GAMMA);
            assert_eq!(
                split_mix64(state),
                *expected,
                "output {index} of SplitMix64 seeded at zero"
            );
        }
    }

    /// The increment is the number the published algorithm names, written as the arithmetic that
    /// defines it rather than as a digit string a typo could survive.
    ///
    /// `2^64 / phi` rounded to an odd number. `phi = (1 + sqrt(5)) / 2`, so `2^64 / phi` is
    /// `2^64 * (sqrt(5) - 1) / 2`, and the odd rounding is the published value.
    #[test]
    fn the_increment_is_two_to_the_sixty_fourth_over_phi_rounded_odd() {
        let phi = (1.0_f64 + 5.0_f64.sqrt()) / 2.0;
        let quotient = 2.0_f64.powi(64) / phi;
        let approximate = quotient as u64;
        assert!(
            GOLDEN_GAMMA.abs_diff(approximate) < (1 << 12),
            "the named increment {GOLDEN_GAMMA:#x} is not 2^64/phi ({approximate:#x})"
        );
        assert_eq!(
            GOLDEN_GAMMA % 2,
            1,
            "the increment is rounded to an odd number"
        );
    }

    /// A stream tag is a function of the seed and the branch index, and of nothing else.
    #[test]
    fn a_branch_stream_does_not_depend_on_the_order_branches_are_started_in() {
        for seed in [0_u64, 1, 0x1234_5678_9abc_def0, u64::MAX] {
            let forward: [u64; 4] = [
                branch_stream(seed, 0),
                branch_stream(seed, 1),
                branch_stream(seed, 2),
                branch_stream(seed, 3),
            ];
            let backward: [u64; 4] = [
                branch_stream(seed, 3),
                branch_stream(seed, 2),
                branch_stream(seed, 1),
                branch_stream(seed, 0),
            ];
            for index in 0..4 {
                assert_eq!(forward[index], backward[3 - index]);
            }
            assert_ne!(forward[0], 0, "branch 0 does not derive the root stream");
        }
    }

    /// Every draw lands inside the half-open interval a cumulative comparison needs.
    #[test]
    fn a_draw_is_never_one_and_never_negative() {
        assert_eq!(unit_from_bits(0), 0.0);
        assert!(unit_from_bits(u64::MAX) < 1.0);
        for counter in 0..4_096_u64 {
            let unit = unit_from_bits(counter_draw(17, 0, counter));
            assert!(
                (0.0..1.0).contains(&unit),
                "draw {counter} left the interval"
            );
        }
    }
}
