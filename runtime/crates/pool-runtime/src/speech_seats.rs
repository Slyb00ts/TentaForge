// =============================================================================
// File: speech_seats.rs
// Description: A streamed speech model's seat as records of `P` (ADR-0071 §4): its key/value blocks over both LMs' layers, promised as a request's prompt and one quantum of patches and topped up as the patches cross a quantum, and its stream state one record beside them.
// Example: let positions = speech_promise(prompt, spoken, max_patches);
// =============================================================================

//! **What a speech seat holds** (ADR-0071 §4, the coordinator's order of 2026-12-18: P first, in the shared crates).
//! VoxCPM2's two LMs advance one position a patch over the same prompt, so their positions are equal and a seat's keys and
//! values are one block table over both stacks' layers (28 base and 8 residual, two key heads of 128): every layer a key
//! buffer and a value buffer of the pool, a block [`crate::constants`]' positions of one layer's row. The rest of the seat
//! (the VAE decoder's left contexts, the last patch and both LMs' last hidden rows, `tenta_tts`'s `seat_state_bytes`) is
//! one record of `P` beside the blocks. A seat never rewinds: a release drops both.
//!
//! **The promise** follows ADR-0055 as a text request's does: at seating the prompt and one [`TOP_UP_QUANTUM`] of
//! patches, never past the request's `max_patches`, and before each step the promise covers the position that step
//! writes, topped up a quantum at a time. A device asks [`speech_promise`] before a seat's prefill (`spoken` zero) and
//! before each of its steps; a promise the pool cannot make is that word's ordinary `BUSY` (`MEMORY`): a prefill commits
//! nothing and the host keeps the request at the head of its queue, a step's row answers it alone and the seat waits
//! seated for the next round. Every backend that serves group 51 reads this one rule.

use crate::spill_roads::TOP_UP_QUANTUM;

/// **The positions a speech seat must hold promised before its next word**: `prompt` positions written by its prefill,
/// `spoken` patches stepped since (each step writes one position after its patch, the last one none), and the request's
/// `max_patches`. The promise is the prompt and the patches up to the next whole [`TOP_UP_QUANTUM`] past the one the
/// next step writes, never past `max_patches`: a prefill (`spoken` zero) is promised `prompt + min(max_patches,
/// quantum)`, and a seat is topped up a quantum at a time as its patches cross one. Saturating.
#[must_use]
pub const fn speech_promise(prompt: usize, spoken: usize, max_patches: usize) -> usize {
    let next = spoken.saturating_add(1).next_multiple_of(TOP_UP_QUANTUM);
    let patches = if next < max_patches {
        next
    } else {
        max_patches
    };
    prompt.saturating_add(patches)
}

/// **The layers a speech seat's block table spans**: both LMs' (VoxCPM2's 28 base and 8 residual), one key buffer and
/// one value buffer of the pool each.
#[must_use]
pub const fn speech_seat_layers(base_layers: usize, residual_layers: usize) -> usize {
    base_layers.saturating_add(residual_layers)
}

/// **The pool's cache buffers for a speech seat's layers**: a key and a value buffer a layer (what the one budget charges
/// a block against, the `cache_buffers` of a backend's pool).
#[must_use]
pub const fn speech_cache_buffers(base_layers: usize, residual_layers: usize) -> usize {
    speech_seat_layers(base_layers, residual_layers).saturating_mul(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_speech_seat_is_promised_its_prompt_and_a_quantum_then_topped_up() {
        // the prefill: the prompt and one quantum of patches, never past the request's cap
        assert_eq!(speech_promise(39, 0, 2000), 39 + TOP_UP_QUANTUM);
        assert_eq!(speech_promise(39, 0, 31), 39 + 31);
        // the steps inside the first quantum need nothing more; the one that writes past it tops up
        assert_eq!(speech_promise(39, 255, 2000), 39 + TOP_UP_QUANTUM);
        assert_eq!(speech_promise(39, 256, 2000), 39 + 2 * TOP_UP_QUANTUM);
        assert_eq!(speech_promise(39, 1999, 2000), 39 + 2000);
        assert_eq!(speech_cache_buffers(28, 8), 72);
    }
}
