// =============================================================================
// File: nemochonk/loans.rs
// Description: When a long prompt of NemoChonk Nano has cached prefixes give way to the memory its blocks borrow from the pool.
// Example: if writes_two_blocks(positions, held, 2048) && gives_prefixes_for(reach, loan, 16) { ask(); }
// =============================================================================

//! A lone long prompt goes through the layers in more than one block at a time over memory that the pool lends. Cached prefixes fill
//! a pool sooner or later and nothing empties it again, so without a rule no prompt would get a loan after that
//! (`evidence/TF-P02-142/amd-loan-on-a-warm-server-20261228.md`). A request that opens with two blocks to write behind what it attached asks
//! the host once more for room, which gives its oldest idle prefixes. The two figures of the rule are here; the size of the loan and how
//! many of them a pool has to hold are the device's.

use super::SNAPSHOT_GRID;

/// The least the host promises behind a prompt: the prefill's padding, which is the grid of its snapshots (`promise_for`). A longer
/// answer adds at most a quantum, which counts as rows of the prompt here: it may lack so many of its second block.
const BEHIND_A_PROMPT: usize = SNAPSHOT_GRID as usize;

/// **Whether a request of `positions`, of which its seat holds `held` of an attached prefix, has two whole blocks of `block` rows to
/// write.** What is left to write decides, not the length of the prompt.
#[must_use]
pub const fn writes_two_blocks(positions: usize, held: usize, block: usize) -> bool {
    positions.saturating_sub(held) >= 2 * block + BEHIND_A_PROMPT
}

/// **Whether a pool of `reach` bytes gives cached prefixes back for a loan of `bytes`**: one that holds `loans` of them at the least.
#[must_use]
pub const fn gives_prefixes_for(reach: u64, bytes: u64, loans: u64) -> bool {
    reach >= bytes.saturating_mul(loans)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Cached prefixes give way to a loan from so many of them on**, and not a byte below.
    ///
    /// **Mutation:** a pool of any size gives them: a small one loses a quarter of its prefixes to one prompt.
    #[test]
    fn a_pool_of_so_many_loans_gives_prefixes_for_one() {
        for (loan, loans) in [(1_804_000_000, 16), (243 << 20, 6)] {
            assert!(gives_prefixes_for(loans * loan, loan, loans));
            assert!(!gives_prefixes_for(loans * loan - 1, loan, loans));
        }
    }

    /// **What is left to write behind an attached prefix decides**, not the length of the prompt.
    ///
    /// **Mutation:** count the prompt whole: the next turn of a long chat sends prefixes away for a run it never makes.
    #[test]
    fn a_long_chats_short_turn_asks_for_no_loan() {
        let prompt = 30_000 + BEHIND_A_PROMPT;
        assert!(writes_two_blocks(prompt, 0, 2048));
        assert!(!writes_two_blocks(prompt, 29_000, 2048));
        assert!(writes_two_blocks(prompt, 30_000 - 4096, 2048));
        assert!(!writes_two_blocks(prompt, 30_001 - 4096, 2048));
    }
}
