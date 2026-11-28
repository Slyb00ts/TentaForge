// =============================================================================
// File: seat.rs
// Description: The seat rules every engine asks the same way: a seat outside the cache is refused,
//              a reservation's shortfall is an answer rather than an error, what a seat holds is
//              read from its own region, and a recurrent seat is cut to zero or to what it folded.
// Example: admit_region(seat, seats, "a reservation names a cache region this engine does not hold")?;
// =============================================================================

//! Moved out of the AMD backend's dense (`kernels/chunk.rs`) and mixed (`kernels/schedule.rs`)
//! engines (TF-P02-077, B1 slice S7, option 2 of the move list's §8). **Rules, not ownership**: each
//! engine keeps its own `BlockTable` and folded positions and calls these; nothing here holds a
//! seat's state.

use std::io;
use tenta_cache::capacity::{BlockTable, CapacityRefusal, CapacityResult};

/// **A region this engine's cache holds, or the refusal `refusal` names.** Every engine's seat
/// method asks this before its table moves.
///
/// # Errors
///
/// `InvalidInput` with `refusal` when `region` is not below `regions`.
pub fn admit_region(region: usize, regions: usize, refusal: &'static str) -> io::Result<()> {
    if region >= regions {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, refusal));
    }
    Ok(())
}

/// **How many blocks `region` holds in `map`; zero for a region outside it.**
///
/// A free function so a test reaches the seat it reads. As the body of the dense engine's
/// `held_blocks` it was one line a critic pointed at seat 0 with every suite green, and the card's
/// eviction probe could not see it either: its two seats hold about the same, so reading one for
/// the other changes nothing there.
#[must_use]
pub fn held_by(map: &BlockTable, region: usize) -> usize {
    map.held(region).unwrap_or(0)
}

/// **A reservation as an engine answers it**: promised, the shortfall `(wanted, room)` — an answer
/// the caller acts on by making room, not an error — or a refusal that is one. A free function, so
/// the one line that turns the table's refusal into an answer has a test: a mutation that answered
/// every shortfall as "promised" passed every suite while it lived inside the engine.
///
/// # Errors
///
/// Every refusal of the table but `PoolExhausted`.
pub fn shortfall(reserved: CapacityResult<()>) -> io::Result<Option<(usize, usize)>> {
    match reserved {
        Ok(()) => Ok(None),
        Err(CapacityRefusal::PoolExhausted { wanted, free }) => Ok(Some((wanted, free))),
        Err(refusal) => Err(io::Error::other(refusal)),
    }
}

/// **A seat is cut to zero or to what its state holds, and to nothing between**, when its model
/// cannot rewind. The recurrent state and the convolution window fold every position the seat took
/// and give none of them back, so a cut to `0 < positions < held` would leave a seat whose next
/// step runs over the positions it was asked to forget — a wrong answer with nothing to say so.
/// Asked before the block table moves, by the one rule every truncation and every prefix reuse
/// asks: [`tenta_core_types::truncation_is_exact`].
///
/// # Errors
///
/// `InvalidInput` naming the seat, what it holds and the cut asked for.
pub fn admit_truncation(
    rewinds: bool,
    region: usize,
    positions: usize,
    held: usize,
) -> io::Result<()> {
    if !tenta_core_types::truncation_is_exact(rewinds, positions as u64, held as u64) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "seat {region} of a recurrent model holds {held} positions and cannot be \
                 truncated to {positions}: its recurrent state folds the positions above it; \
                 truncate to zero or to {held}"
            ),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{admit_region, admit_truncation, held_by, shortfall};
    use tenta_cache::capacity::{BlockTable, CacheGeometry, CapacityRefusal};

    /// **A shortfall is an answer and every other refusal is an error.**
    ///
    /// **Mutation.** Answer a shortfall as "promised", or pass another refusal off as a shortfall:
    /// this fails.
    #[test]
    fn a_reservation_shortfall_is_an_answer_and_other_refusals_are_errors() {
        assert_eq!(shortfall(Ok(())).expect("promised"), None);
        assert_eq!(
            shortfall(Err(CapacityRefusal::PoolExhausted { wanted: 5, free: 2 }))
                .expect("an answer"),
            Some((5, 2))
        );
        shortfall(Err(CapacityRefusal::RegionOutsideCache {
            region: 9,
            regions: 4,
        }))
        .expect_err("a region outside the cache is not a shortfall");
    }

    /// **What a seat holds is read from that seat's region.** The AMD dense engine's figures:
    /// sixteen positions a block, 1 024 key-and-value elements a position.
    ///
    /// **Mutation.** Read seat 0's region for every seat, or answer something for a seat outside the
    /// pool: this fails. The first was a critic's surviving mutant, which the card's probe missed too.
    #[test]
    fn what_a_seat_holds_is_read_from_its_own_region() {
        const BLOCK: usize = 16;
        let geometry = CacheGeometry::new(1024, 4, 1_024, BLOCK).expect("a geometry");
        let per_region = 1024 / BLOCK;
        let mut pooled = BlockTable::pooled(geometry, 4 * per_region).expect("a pool");
        assert!(
            pooled
                .map_through(2, 5 * BLOCK)
                .expect("room for five blocks"),
            "the region was not mapped"
        );
        assert_eq!(held_by(&pooled, 2), 5);
        assert_eq!(held_by(&pooled, 0), 0, "seat 0 holds nothing");
        assert_eq!(held_by(&pooled, 9), 0, "a seat outside the pool");
    }

    /// The last region a cache holds is admitted and the next is refused with the caller's words.
    ///
    /// **Mutation.** Compare with `>`: the region one past the cache is admitted and this fails.
    #[test]
    fn a_region_outside_the_cache_is_refused_in_the_callers_words() {
        admit_region(3, 4, "outside").expect("the last region");
        let refused = admit_region(4, 4, "outside").expect_err("one past the cache");
        assert_eq!(refused.kind(), std::io::ErrorKind::InvalidInput);
        assert_eq!(refused.to_string(), "outside");
    }

    /// A recurrent seat is cut to zero or to what it folded; a model that rewinds is cut anywhere.
    ///
    /// **Mutation.** Drop the refusal: the cut between is admitted and this fails.
    #[test]
    fn a_recurrent_seat_is_cut_to_zero_or_to_what_it_folded() {
        admit_truncation(false, 1, 0, 40).expect("to zero");
        admit_truncation(false, 1, 40, 40).expect("to what it holds");
        let refused = admit_truncation(false, 1, 20, 40).expect_err("a cut between");
        assert!(refused.to_string().contains("holds 40 positions"));
        admit_truncation(true, 1, 20, 40).expect("a model that rewinds");
    }
}
