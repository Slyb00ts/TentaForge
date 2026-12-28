// =============================================================================
// File: price.rs
// Description: What a card of a Nano tensor group holds, by its parts and before any load.
// Example: let price = GroupPrice::of(&manifest, &seats, 4, target)?; let passes = price.passes;
// =============================================================================

//! **The price is made by what allocates.** The layouts say what the matrices take, the tables of a pass count their own jobs over
//! a share that is laid nowhere, and the places of a pass know their end. So a group that changes changes its price, and a test
//! on the cards holds the two against each other.

use super::draws::Draws;
use super::load::{CONSTANT_BYTES, share_of};
use super::places::{HEADS, Work, record_bytes};
use super::rounds::Rounds;
use super::seats::Seats;
use super::table::Table;
use super::wide::Wide;
use super::{BLOCK_POSITIONS, NAMES, NanoGroup, PASSES, error};
use crate::emitter::kernels::nano_chain::JOB;
use crate::engine::EngineError;
use crate::kernel::Target;
use crate::nano_seats::NanoSeatPlaces;
use tenta_execution_artifact::ExecutionManifest;
use tenta_tensor_parallel::nemochonk::NanoRankLayout;
use tenta_tensor_parallel::nemochonk::pass::NanoPassShares;

/// The buffers of a card, without the cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GroupPrice {
    /// The card's share of the matrices, what it has whole for the rows of a prompt that are its own, and the constants.
    pub weights: Vec<u64>,
    /// The work of a pass of decode rows, the tables of such passes, the rooms of a wide one and what the card draws words with.
    pub passes: Vec<u64>,
    /// The recurrent states of the seats and of rows that may be taken back, and the names of the seats' blocks.
    pub seats: Vec<u64>,
    /// Page-locked host memory of a card.
    pub pinned: Vec<u64>,
    /// The token embeddings in host memory, once for the group.
    pub embeddings: u64,
}

impl GroupPrice {
    /// The price of each card of a group of so many equal `ranks`. All of them hold the same.
    ///
    /// # Errors
    /// Another model's manifest, or a number of cards that the group does not have.
    pub(crate) fn of(
        manifest: &ExecutionManifest,
        seats: &NanoSeatPlaces,
        ranks: usize,
        target: Target,
    ) -> Result<Self, EngineError> {
        let layout = NanoRankLayout::of_group(manifest, &vec![u64::MAX; ranks]).map_err(error)?;
        let rows = NanoRankLayout::of_rows(manifest, u64::MAX).map_err(error)?;
        let shares = NanoPassShares::equal(ranks).map_err(error)?;
        let most = |layout: &NanoRankLayout| layout.arena_bytes().iter().copied().max();
        let own = most(&layout).ok_or("a Nano group of no card")?;
        let whole = most(&rows).ok_or("a Nano layout of no card")?;
        let share = share_of(manifest, &layout)?;
        let work = Work::new(ranks, seats.window * BLOCK_POSITIONS)?;
        let mut passes = vec![work.bytes as u64];
        for rows in PASSES {
            let table = Table::new(&share, &work, 0, rows)?;
            passes.push((table.jobs.len() * JOB) as u64);
        }
        let [wide, pinned] = Wide::price(&rows, &manifest.tensors, &shares, seats, target)?;
        passes.extend(wide);
        passes.extend(Draws::price(ranks));
        let rounds = Rounds::price(NanoGroup::stretch_of(&work), ranks);
        let states = Seats::slots(seats) * record_bytes(HEADS / ranks);
        let names = 4 * seats.seats * seats.window;
        Ok(Self {
            weights: vec![own, whole, CONSTANT_BYTES as u64],
            passes,
            seats: vec![states as u64, names as u64],
            pinned: [
                vec![work.counters as u64, NAMES as u64, NAMES as u64],
                pinned,
                rounds,
            ]
            .concat(),
            embeddings: layout.aside_bytes(),
        })
    }
}
