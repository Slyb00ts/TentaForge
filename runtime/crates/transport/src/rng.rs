// =============================================================================
// File: rng.rs
// Description: The one deterministic generator this crate uses, so a seeded run is replayable and
//              the algorithm is written down once.
// Example: let word = xorshift64star(&mut state);
// =============================================================================

/// The substitute for a zero seed.
///
/// xorshift is fixed at zero — the one input for which it would emit the same value for ever — so a
/// zero seed is replaced rather than accepted. The value is the golden-ratio increment
/// `SplitMix64` uses, and until 2026-08-26 it was declared here **and** in
/// `runtime/crates/processors/src/rng.rs`, with `duplicate-constant-allowlist.md` recording the two
/// as the same number for the same published reason and routing the fix to `TF-P02-030`. It is now
/// declared once, in [`tenta_rng`], and this is a re-export rather than a second declaration: a
/// crate that spells `tenta_transport::rng::GOLDEN_GAMMA` still gets the number, and there is no
/// longer a second place for it to drift from.
pub use tenta_rng::GOLDEN_GAMMA;

/// The multiplier of xorshift64*.
const XORSHIFT64_STAR_MULTIPLIER: u64 = 0x2545_f491_4f6c_dd1d;

/// Replaces a zero seed, and leaves every other seed alone.
#[must_use]
pub const fn nonzero_seed(seed: u64) -> u64 {
    if seed == 0 { GOLDEN_GAMMA } else { seed }
}

/// xorshift64*, advanced once in place.
///
/// Written here once. Before 2026-08-24 the same seven lines and the same two unnamed literals were
/// in `auth.rs` and in `fault.rs`, byte for byte; the challenge source and the fault relay now both
/// come through this function.
///
/// It is **not** a cryptographic generator and does not claim to be. It exists so a failing run can
/// be replayed from its seed alone.
pub fn xorshift64star(state: &mut u64) -> u64 {
    let mut next = *state;
    next ^= next >> 12;
    next ^= next << 25;
    next ^= next >> 27;
    *state = next;
    next.wrapping_mul(XORSHIFT64_STAR_MULTIPLIER)
}
