// =============================================================================
// File: spill_jobs.rs
// Description: Spills of seats' key/value blocks to the one-budget pool's host store as jobs of the card's transfer (SDMA) queue: planned in the block table, copied beside the steps, committed by the first word that finds them landed; the roads are the shared pool's (tenta-pool-runtime's spill_roads), this file the engine's calls into them and the waits AMD states.
// Example: cargo test -p tenta-backend-amd --lib spill_jobs
// =============================================================================

//! **Why a job.** A spill copied on the compute queue and waited inside the word that wanted the
//! room (`spill_seats`) costs a dispatch a run of every arena and a wait: the served RAM cell of
//! 2026-11-18 spent 7 s of one import's word spilling 2,176 blocks of idle seats while the other
//! client's steps waited behind it. A job moves the same bytes on the card's SDMA queue, which runs
//! beside the compute queue, and no word waits for it unless its own room depends on it.
//!
//! **The two phases** ([`tenta_cache::BlockTable::plan_spill`]). A start plans the moves: the store
//! slots are reserved and the card blocks held, the rows unchanged, so every pass keeps reading the
//! blocks in place on the card and no other spill, relocation or renumbering takes them; then the
//! card -> store copies of every arena are enqueued on the transfer queue. A planned seat may step:
//! a spill only plans blocks below a seat's keep tail, which no step writes, and a release or a
//! truncation voids the moves of the blocks it unmaps. The first word that finds the job done
//! commits it at rest (no chained pass in flight, the compute queue's pending plans finished, every
//! host transfer touching the moved blocks landed): the rows name the store slots, the card blocks
//! go back free, every row is sent. A seat a transfer holds by then is cancelled instead. A job the
//! queue fails is cancelled (its card blocks the rows' as they were); one whose queue was lost
//! uncertainly is abandoned, its store slots never handed out again (ADR-0032).
//!
//! **Where it runs.** One whole card's model only: the ranks of a tensor group and the stages of a
//! span must spill exactly alike, which jobs landing in different words would not keep, so they keep
//! the synchronous spill.
//!
//! **The jobs and their roads are `tenta-pool-runtime`'s** (ADR-0069 slice 2b-3b): the state since
//! commit 3b-1 ([`SpillCause`], `SpillJob` and `SpillJobs`, held by the pool,
//! [`tenta_pool_runtime::SeatPool`]'s `spill_jobs`), the roads since commit 3b-2
//! ([`tenta_pool_runtime::spill_roads`]: the start, the fill-back, the watermark's spill ahead, the
//! enqueue, the advance, the landing, the commit at rest and the failure, each the statement
//! sequence this file held, over this engine's pool device and its host,
//! `pool_device::AmdPoolHost`). What stays here is the engine's calls into them, by their old names,
//! and the two waits AMD states.

use super::ScheduleEngine;
use super::pool_device::AmdPoolHost;
use std::io;
use std::time::Duration;
use tenta_pool_runtime::SeatPool;

/// **The spill jobs' cause lives in `tenta-pool-runtime`** (slice 2b-3b, commit 3b-1); its name keeps
/// its path here.
pub(crate) use tenta_pool_runtime::SpillCause;

/// **The longest a step waits inside its word for the idle seats' spill job that makes its room**
/// (where no host move's copies are ahead of it in the ring and no chained pass is in flight): past
/// it, what the job has not landed is spilled synchronously on the compute queue
/// (`ScheduleEngine::room_by_spill_jobs`), and the job's blocks are room for a later step. A job of
/// [`super::kv_budget::SPILL_BLOCKS`] blocks of the 27B moves about 64 MiB at the link's speed, a
/// few milliseconds.
pub(crate) const STEP_SPILL_WAIT: Duration = Duration::from_millis(20);

/// **The longest a synchronous import (group 30) waits for the spills that make its card room**:
/// its contract is one word, so it waits them landed, or runs with the room the card has then.
pub(crate) const IMPORT_SPILL_WAIT: Duration = Duration::from_secs(10);

impl ScheduleEngine {
    /// **Whether this card's spills run as transfer jobs** ([`SeatPool::spills_as_jobs`]): one whole
    /// card's model with a host store and a copy queue not lost.
    pub(crate) fn spills_as_jobs(&mut self) -> bool {
        let (pool, device) = self.pool_parts();
        pool.spills_as_jobs(&device)
    }

    /// **The card blocks the spills in flight will free at their commits.**
    pub(crate) fn landing_blocks(&self) -> usize {
        self.pool.landing_blocks()
    }

    /// **The card blocks leaving in spill jobs the host's words asked for** (ABI 62's `leaving`,
    /// [`SeatPool::leaving_blocks`]): zero on a card whose spills are not jobs.
    pub(crate) fn leaving_blocks(&self) -> usize {
        self.pool.leaving_blocks()
    }

    /// **Starts a spill of up to `count` blocks of `seats` on the transfer queue**
    /// ([`SeatPool::start_spill_job`]). Answers the blocks planned.
    ///
    /// # Errors
    /// A plan the table refuses, or a queue refused.
    pub(crate) fn start_spill_job(
        &mut self,
        seats: &[(usize, usize)],
        count: usize,
        cause: SpillCause,
    ) -> io::Result<usize> {
        // (a seat whose blocks or record move gives up the prompt pass a cut left on it, ABI 80)
        for &(seat, _) in seats {
            self.drop_cut_of(seat);
        }
        let (pool, mut device) = self.pool_parts();
        pool.start_spill_job(&mut device, seats, count, cause)
    }

    /// **Starts a spill of up to `count` of a cached prefix's `blocks` that only prefix handles hold**
    /// ([`SeatPool::start_prefix_spill`]). Answers the blocks planned.
    ///
    /// # Errors
    /// As [`Self::start_spill_job`].
    pub(crate) fn start_prefix_spill(&mut self, blocks: &[u32], count: usize) -> io::Result<usize> {
        let (pool, mut device) = self.pool_parts();
        pool.start_prefix_spill(&mut device, blocks, count)
    }

    /// **The settle of this card's spill jobs** ([`SeatPool::settle`]): what landed committed, what
    /// failed ended, and with `ahead` the spill ahead of need and the fill-back.
    ///
    /// # Errors
    /// A commit, a start or a fill the card refuses; a queue lost uncertainly.
    pub(crate) fn settle_spill_jobs(&mut self, ahead: bool) -> io::Result<()> {
        SeatPool::settle(&mut AmdPoolHost(self), ahead)
    }

    /// **Commits every spill that landed, cancels every one that failed**, without waiting
    /// ([`SeatPool::advance_spill_jobs`]).
    ///
    /// # Errors
    /// A wait for the compute queue's pending plans, an ordering behind a host transfer, or a row the
    /// card refuses.
    pub(crate) fn advance_spill_jobs(&mut self) -> io::Result<()> {
        SeatPool::advance_spill_jobs(&mut AmdPoolHost(self))
    }
}

#[cfg(test)]
mod tests {
    use super::super::pool_device::{AmdResolve, sdma_packets};
    use crate::queue::sdma::COPY_BYTES_MOST;
    use tenta_pool_runtime::expand_moves;

    /// **A spill's copies are one a run of consecutive moves in every arena, each from the card
    /// block to its store slot**, and the ranges name every block read and slot written: the
    /// shared expansion ([`expand_moves`] over this card's [`AmdResolve`], cut at a packet's most
    /// bytes) gives the packets `spill_copies` built before slice 2b-3b's 3b-1, frozen here word
    /// for word, and its ranges.
    ///
    /// **Mutation caught:** a run expanded run-major, a block resolved off its arena's address, a
    /// destination and source swapped, or a count word off by one.
    #[test]
    fn a_spill_copies_each_run_of_every_arena_once() {
        let moves = [(4, 100), (5, 101), (6, 102), (9, 103), (10, 105)];
        let resolve = AmdResolve::new(&[0x1000_0000, 0x8000_0000], &[256, 512]);
        let expansion = expand_moves(&moves, &resolve.arenas(), &resolve, COPY_BYTES_MOST as u64)
            .expect("every run resolved");
        let copies = sdma_packets(&resolve, &expansion.copies).expect("copies");
        assert_eq!(copies.len(), 2 * 3, "three runs in each of two arenas");
        // `spill_copies`'s packets of these moves, captured before it was deleted
        // (`raw/adr0069-3b1-20261121/capture-frozen-spill-copies.txt`)
        let frozen: [[u32; 8]; 6] = [
            [0x80001, 0x2ff, 0x0, 0x10000400, 0x0, 0x10006400, 0x0, 0x0],
            [0x80001, 0xff, 0x0, 0x10000900, 0x0, 0x10006700, 0x0, 0x0],
            [0x80001, 0xff, 0x0, 0x10000a00, 0x0, 0x10006900, 0x0, 0x0],
            [0x80001, 0x5ff, 0x0, 0x80000800, 0x0, 0x8000c800, 0x0, 0x0],
            [0x80001, 0x1ff, 0x0, 0x80001200, 0x0, 0x8000ce00, 0x0, 0x0],
            [0x80001, 0x1ff, 0x0, 0x80001400, 0x0, 0x8000d200, 0x0, 0x0],
        ];
        assert_eq!(copies, frozen);
        let touches: Vec<(u64, u64)> = expansion
            .touches
            .iter()
            .map(|(start, end)| (start.0, end.0))
            .collect();
        assert_eq!(touches.len(), 2 * 2 * 3);
        assert_eq!(
            &touches[..2],
            &[
                (0x1000_0000 + 4 * 256, 0x1000_0000 + 7 * 256),
                (0x1000_0000 + 100 * 256, 0x1000_0000 + 103 * 256),
            ]
        );
        // the count word is the bytes less one: the first run moves three blocks of 256
        assert_eq!(u64::from(copies[0][1]) + 1, 3 * 256);
        assert_eq!(u64::from(copies[3][1]) + 1, 3 * 512);
    }
}
