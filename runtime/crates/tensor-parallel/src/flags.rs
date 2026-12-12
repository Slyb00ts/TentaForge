// =============================================================================
// File: flags.rs
// Description: The in-kernel handoff of a tensor group's exchange (vLLM's one-stage custom
//              all-reduce barrier, `cross_device_reduce_1stage`, adapted): each card's flag
//              block, the running counts a raise and a wait move, the wrap-safe compare, the
//              bounded wait and the sticky record a failed wait leaves, and the sentence the
//              host fences the group by. One protocol every backend's kernels implement.
// Example: let record = FailureRecord::read(&words); if let Some(why) = record.refusal(rank) { .. }
// =============================================================================

//! **A handoff without a queue cut.** A card that has copied its partial into every peer's slot raises its flag
//! on every peer, and a card about to read its peers' partials waits, inside a kernel, until every peer's flag
//! says that partial landed. No packet of the queue waits on a signal: the step's dispatches run back to back,
//! and the only waits left are the ones the data needs.
//!
//! **The flag block.** Every card holds one [`BLOCK_BYTES`] block, in memory its own reads never cache (a peer's
//! store lands in the card's memory without touching the card's cache, so a cached line would hide it for good) and
//! mapped into every peer:
//!
//! | offset | word | written by |
//! |---|---|---|
//! | [`FAILURE_CODE`] | the sticky failure record's code, zero while none | this card's wait, any host |
//! | [`FAILURE_COUNT`] | the wait's count that failed | this card's wait |
//! | [`FAILURE_RANK`] | the peer the wait was waiting for | this card's wait |
//! | [`RANKS`], [`OWN_RANK`] | the group's size and this card's rank | the host, when the block is cut |
//! | [`flag_offset`]`(r)` | the last count rank `r` raised on this card | rank `r`'s raise |
//! | [`PEER_TABLE`] | every peer's block, as its distance from this one | the host, once every card answered |
//!
//! Each word is 32 bits and every flag stands on a line of its own ([`FLAG_STRIDE`]).
//!
//! **One count, never reset, kept by the host** ([`HandoffWords`]). The `k`-th raise of a card stores `k` into every
//! peer's flag for its rank; the `k`-th wait of a card waits until every peer's flag has reached `k`. Every card of a group raises and
//! waits once an exchange, in the same order, so a peer's `k`-th raise is the one this card's `k`-th wait needs. A
//! flag is compared, not matched ([`passed`]): a peer one exchange ahead has already stored `k + 1`, which says its
//! `k`-th partial landed too. The counts wrap at 2^32, and the compare reads their difference as signed.
//!
//! **Two slot parities still suffice.** A peer writes exchange `k + 2`'s partial into the slot exchange `k` used
//! only after its wait for `k + 1`, which needs this card's `k + 1`-th raise, which this card makes after it read
//! exchange `k`. The order of the sums, the slots and their parities are the backend's as before, so the bits are.
//!
//! **What a backend's kernels must keep.**
//!
//! - A raise runs after every copy of its partial has completed and been released at system scope, and stores the
//!   flag at system scope: the flag is never seen ahead of the partial it announces.
//! - A wait reads its flags and its own failure record at system scope from the uncached block, and the dispatch
//!   that reads the partials acquires at system scope after the wait's end.
//! - A wait is bounded by [`WAIT_BUDGET`] of the device's own clock. Past it, the wait writes the record
//!   ([`FAILURE_TIMED_OUT`], the count it waited for, the peer it was missing) and ends. Every later wait that finds a record ends at once and changes nothing, so a broken step finishes in one
//!   budget, never hangs.
//! - The host reads the record after every step, before anything the step wrote is committed, and fences the group
//!   by [`FailureRecord::refusal`]'s sentence: a timed-out wait never becomes a sum anyone reads.
//! - A card whose host fails a step writes [`FAILURE_BROKEN`] into every peer's record (this rank as the peer), so
//!   every peer's waits end at once instead of at their budget.

use std::time::Duration;

/// **The byte offset of the failure record's code**, zero while no wait failed.
pub const FAILURE_CODE: usize = 8;
/// **The byte offset of the count the failed wait waited for.**
pub const FAILURE_COUNT: usize = 12;
/// **The byte offset of the peer rank the failed wait was missing.**
pub const FAILURE_RANK: usize = 16;
/// **The bytes between two flags** and before the first: a flag on a line of its own, so a peer's store never
/// shares a line with another's.
pub const FLAG_STRIDE: usize = 64;
/// **The most ranks a block holds a flag for** (`DEVICE_SPAN_MAX_STAGES`).
pub const MAX_RANKS: usize = 32;
/// **The byte offset of the group's size**, written by the host when the block is cut.
pub const RANKS: usize = 20;
/// **The byte offset of this card's rank**, written by the host when the block is cut.
pub const OWN_RANK: usize = 24;
/// **The byte offset of the peers' blocks**, eight bytes a rank in rank order, each the peer's block less this one
/// (wrapping; this card's own zero), written by the host once every card answered: what the raise stores into and
/// the wait reads the peers' records from. A distance rather than an address, so a kernel's every access
/// is indexed off its own block's argument word and its reads and writes stay bounded by the words it is given.
pub const PEER_TABLE: usize = FLAG_STRIDE * (MAX_RANKS + 1);
/// **One card's flag block.**
pub const BLOCK_BYTES: usize = PEER_TABLE + 8 * MAX_RANKS;

/// **The handoff's argument words**: this card's block (zero for no raise or wait) and the exchange's count, which
/// the raise stores and the wait waits for every peer's flag to pass.
///
/// **The host gives the count.** Every card of a group makes its exchanges in one order, so the host counts them (a
/// step's count is the step's first plus its exchanges cut so far) and commits a step's counts only once the step is
/// published: a step discarded before its publication moves no count, and no word of the block has to say which
/// count a wait is for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HandoffWords {
    pub block: u64,
    pub count: u32,
}

impl HandoffWords {
    /// The two eight-byte argument words at `offset`: the block, the count.
    #[must_use]
    pub const fn arguments(self, offset: usize) -> [(usize, u64); 2] {
        [(offset, self.block), (offset + 8, self.count as u64)]
    }
}

/// **A wait outlasted its budget.**
pub const FAILURE_TIMED_OUT: u32 = 1;
/// **Another card of the group failed its step**, written by that card's host.
pub const FAILURE_BROKEN: u32 = 2;

/// **How long a wait waits for a peer's flag** before it fails the step: far past any peer's slowest segment
/// between two exchanges (a 2,048-row prompt layer of the largest served model is under 100 ms), and short enough
/// that a lost peer fences the group in seconds rather than hanging it.
pub const WAIT_BUDGET: Duration = Duration::from_secs(10);

/// **The byte offset of rank `rank`'s flag** in a card's block.
///
/// # Panics
///
/// Never for a rank under [`MAX_RANKS`]; a larger rank is the caller's bug.
#[must_use]
pub const fn flag_offset(rank: usize) -> usize {
    assert!(rank < MAX_RANKS, "a rank past the flag block");
    FLAG_STRIDE * (rank + 1)
}

/// **Whether a flag at `flag` answers a wait for count `wanted`**: the flag has reached it or passed it, read
/// across the wrap of the 32-bit counts as their signed difference.
#[must_use]
pub const fn passed(flag: u32, wanted: u32) -> bool {
    flag.wrapping_sub(wanted).cast_signed() >= 0
}

/// **A card's failure record**, as its block's words hold it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FailureRecord {
    pub code: u32,
    pub count: u32,
    pub rank: u32,
}

impl FailureRecord {
    /// The record read from the block's words at [`FAILURE_CODE`], [`FAILURE_COUNT`] and [`FAILURE_RANK`].
    #[must_use]
    pub const fn of_words(code: u32, count: u32, rank: u32) -> Self {
        Self { code, count, rank }
    }

    /// **The sentence the group is fenced by**, or `None` while the record is clear. `rank` is the card whose
    /// record it is.
    #[must_use]
    pub fn refusal(self, rank: usize) -> Option<String> {
        let broken = "the tensor-parallel group is broken";
        match self.code {
            0 => None,
            FAILURE_TIMED_OUT => Some(format!(
                "{broken}: card {rank}'s wait for exchange {} from rank {} outlasted its {} s budget, and the \
                 group is fenced",
                self.count,
                self.rank,
                WAIT_BUDGET.as_secs()
            )),
            FAILURE_BROKEN => Some(format!(
                "{broken}: rank {} failed its step, and card {rank}'s waits ended without its partial",
                self.rank
            )),
            code => Some(format!(
                "{broken}: card {rank}'s flag block holds failure code {code}, which no wait writes"
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A wait passes at its own count and past it, never before it, across the counts' wrap.**
    ///
    /// **Mutation caught:** an exact match (a peer one exchange ahead read as missing), an unsigned compare (every
    /// wait after the wrap passing at once, or none), or a flag one short read as landed.
    #[test]
    fn a_flag_answers_its_count_and_every_count_before_it() {
        assert!(passed(5, 5));
        assert!(passed(6, 5));
        assert!(!passed(4, 5));
        assert!(passed(0, u32::MAX), "one past the wrap");
        assert!(passed(1, u32::MAX));
        assert!(!passed(u32::MAX, 0), "one short across the wrap");
        assert!(!passed(u32::MAX - 1, 1));
    }

    /// **Every flag is on a line of its own past the counts, and the block holds the most ranks.**
    #[test]
    fn the_flags_stand_on_lines_of_their_own() {
        assert_eq!(flag_offset(0), FLAG_STRIDE);
        assert!(FAILURE_RANK + 4 <= flag_offset(0));
        assert_eq!(flag_offset(MAX_RANKS - 1) + FLAG_STRIDE, PEER_TABLE);
        assert_eq!(PEER_TABLE + 8 * MAX_RANKS, BLOCK_BYTES);
        assert!(
            [RANKS, OWN_RANK]
                .iter()
                .all(|word| *word > FAILURE_RANK && *word < FLAG_STRIDE)
        );
        assert_eq!(
            HandoffWords {
                block: 0x1000,
                count: 7
            }
            .arguments(0),
            [(0, 0x1000), (8, 7)]
        );
    }

    /// **The record's sentences name the card, the exchange and the peer**, and a clear record fences nothing.
    #[test]
    fn a_record_is_fenced_by_name() {
        assert_eq!(FailureRecord::default().refusal(0), None);
        let timed = FailureRecord::of_words(FAILURE_TIMED_OUT, 41, 1)
            .refusal(0)
            .expect("fenced");
        assert!(
            timed.contains("card 0's wait for exchange 41 from rank 1"),
            "{timed}"
        );
        let broken = FailureRecord::of_words(FAILURE_BROKEN, 0, 1)
            .refusal(0)
            .expect("fenced");
        assert!(broken.contains("rank 1 failed its step"), "{broken}");
        assert!(
            FailureRecord::of_words(9, 0, 0)
                .refusal(0)
                .is_some_and(|why| why.contains("code 9"))
        );
    }
}
