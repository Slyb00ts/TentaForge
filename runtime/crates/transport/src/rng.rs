// =============================================================================
// File: rng.rs
// Description: The one deterministic generator this crate uses, so a seeded run is replayable and
//              the algorithm is written down once.
// Example: let word = xorshift64star(&mut state);
// =============================================================================

/// xorshift is fixed at zero, the one input for which it would emit the same value for ever, so a zero seed is replaced rather
/// than accepted: the workspace's one rule, in [`tenta_rng`].
pub use tenta_rng::nonzero_seed;

/// The multiplier of xorshift64*.
const XORSHIFT64_STAR_MULTIPLIER: u64 = 0x2545_f491_4f6c_dd1d;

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
