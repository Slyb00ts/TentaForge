// =============================================================================
// File: price.rs
// Description: What a card of a Nano tensor group holds, by its parts and before any load.
// Example: let price = GroupPrice::of(&manifest, &seats, 4, target)?; let passes = price.passes;
// =============================================================================

//! **The price is made by what allocates.** The layouts say what the matrices take, the tables of a pass count their own jobs over
//! a share that is laid nowhere, and the places of a pass know their end. So a group that changes changes its price, and a test
//! on the cards holds the two against each other.

use super::draws::Draws;
use super::gather::Rooms;
use super::load::{layouts_of, share_of};
use super::places::{HEADS, Work};
use super::records::slot_bytes;
use super::rounds::Rounds;
use super::table::{JobBook, Table};
use super::wide::Wide;
use super::{NAMES, PASSES, error};
use crate::driver::HOST_PAGE;
use crate::engine::EngineError;
use crate::kernel::Target;
use crate::nano_seats::NanoSeatPlaces;
use tenta_execution_artifact::ExecutionManifest;
use tenta_pool_runtime::state_slots::StateSlots;
use tenta_tensor_parallel::nemochonk::NanoRankLayout;
use tenta_tensor_parallel::nemochonk::group::block_positions;
use tenta_tensor_parallel::nemochonk::pass::NanoPassShares;

/// The buffers of a card, without the cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GroupPrice {
    /// The card's share of the matrices, what it has whole for the rows of a prompt that are its own and for its share, where the
    /// group has a wide pass, and the constants.
    pub weights: Vec<u64>,
    /// Decode work, attention scores, shared job tables, wide prompt work and sampling.
    pub passes: Vec<u64>,
    /// The names of the seats' blocks.
    pub names: u64,
    /// The recurrent states that the seats are promised, which take their memory as seats come.
    pub states: u64,
    /// The room where the cards gather the caches of a wide pass's seats, a whole window of them, where the group has such a pass.
    pub room: u64,
    /// What every card registers of host memory for itself, by registration.
    pub pinned: Vec<u64>,
    /// What the group registers of host memory once, by registration.
    pub shared: Vec<u64>,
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
        let (layout, rows) = layouts_of(manifest, &vec![u64::MAX; ranks])?;
        let shares = NanoPassShares::equal(ranks).map_err(error)?;
        let most = |layout: &NanoRankLayout| layout.arena_bytes().iter().copied().max();
        let own = most(&layout).ok_or("a Nano group of no card")?;
        let whole = rows.as_ref().and_then(most);
        let (share, constants) = share_of(manifest, &layout, rows.as_ref())?;
        let window = seats.window * block_positions(ranks);
        let work = Work::new(
            share.form(),
            ranks,
            window,
            rows.as_ref().map_or([0; 2], |_| Wide::work(ranks, seats)),
        )?;
        let mut passes = vec![work.bytes as u64];
        let mut book = JobBook::default();
        for rows in PASSES {
            let table = Table::new(&share, &work, 0, rows)?;
            book.take(&table);
            passes.push(JobBook::list_bytes(&table) as u64);
        }
        passes.push(book.bytes() as u64);
        let wide = rows.as_ref();
        let wide = wide.map(|rows| Wide::price(rows, &manifest.tensors, &shares, seats, target));
        let [wide, pinned] = wide.transpose()?.unwrap_or_default();
        passes.extend(wide);
        passes.extend(Draws::price(ranks));
        let [rounds, shared] = Rounds::price(&work, ranks);
        let states = StateSlots::most(seats.seats, 0) * slot_bytes(HEADS / ranks);
        let names = 4 * seats.seats * seats.window;
        Ok(Self {
            weights: [own]
                .into_iter()
                .chain(whole)
                .chain([constants as u64])
                .collect(),
            passes,
            names: names as u64,
            states: states as u64,
            room: rows.map_or(0, |_| Rooms::bytes_of(ranks, seats.window) as u64),
            pinned: [
                vec![work.counters as u64, NAMES as u64, NAMES as u64],
                pinned,
                rounds,
            ]
            .concat(),
            shared,
            embeddings: layout.aside_bytes(),
        })
    }

    /// **Every registration of host memory that a group of so many cards makes**, in the whole pages that it takes. A registration
    /// is portable, so each card maps those of all of them and owes its page tables for this whole list.
    pub(crate) fn registered(&self, ranks: usize) -> Vec<u64> {
        let own = (0..ranks).flat_map(|_| &self.pinned);
        let pieces = own.chain(&self.shared);
        pieces
            .map(|bytes| bytes.next_multiple_of(HOST_PAGE as u64))
            .collect()
    }

    /// The host memory of a group of so many cards, each byte once: what it registers, and the embeddings, which no card maps.
    pub(crate) fn host_bytes(&self, ranks: usize) -> u64 {
        self.embeddings + self.registered(ranks).iter().sum::<u64>()
    }
}
