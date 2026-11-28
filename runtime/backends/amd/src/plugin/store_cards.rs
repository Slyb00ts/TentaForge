// =============================================================================
// File: store_cards.rs
// Description: What one card answers about its key/value pool's host store, whichever engine runs
//              on it: the mixed engine's pool and the dense engine's are one shared pool
//              (`tenta_pool_runtime::SeatPool`), so the plugin's words that settle its spill jobs,
//              spill a seat, pin one, read the store's figures and rename the handles' blocks ask
//              a card through one trait.
// Example: for card in model.store_cards_mut() { card.settle_spill_jobs(true)?; }
// =============================================================================

//! **Why a trait.** The plugin's store words were written over the mixed engine's cards alone
//! (`LoadedModel::mixed_cards_mut`). The dense engine keeps a host store through the same shared
//! pool (ADR-0069 amendment of 2026-11-25, step 3), and a word that skipped its card would leave
//! its spill jobs uncommitted and its prefix handles naming blocks that moved. An encoder's card
//! and a vision tower's hold no pool with a store and answer nothing here.

use std::io;

use crate::kernels::chunk::NativePrefillEngine;
use crate::kernels::schedule::ScheduleEngine;

/// **One card's host store, as the plugin's words ask it.**
pub(crate) trait StoreCard {
    /// `SeatPool::settle` over this card: the commits of the spills that landed, then the spill
    /// and the fill ahead of need with `ahead`.
    fn settle_spill_jobs(&mut self, ahead: bool) -> io::Result<()>;
    /// `SeatPool::spill_seat_on_word`: the blocks of `seat` planned to leave.
    fn spill_seat_on_word(&mut self, seat: usize, blocks: usize) -> io::Result<usize>;
    /// Pins `seat` against the spill order, or lifts its pin.
    fn pin_seat(&mut self, seat: usize, pinned: bool);
    /// The frozen blocks this card's moves renamed since the last call, `(was, now)`.
    fn take_renamed_blocks(&mut self) -> Vec<(u32, u32)>;
    /// `SeatPool::host_tier`: `None` for a pool without a store.
    fn host_tier(&self) -> Option<(usize, usize, u64, u64, u64)>;
    /// The card's free blocks for a promise.
    fn card_free_blocks(&self) -> usize;
    /// The card blocks leaving in spill jobs the host's words asked for.
    fn leaving_blocks(&self) -> usize;
    /// Whether this card's copy queue was lost without a certain retirement.
    fn copy_queue_uncertain(&mut self) -> bool;
}

impl StoreCard for ScheduleEngine {
    fn settle_spill_jobs(&mut self, ahead: bool) -> io::Result<()> {
        Self::settle_spill_jobs(self, ahead)
    }
    fn spill_seat_on_word(&mut self, seat: usize, blocks: usize) -> io::Result<usize> {
        Self::spill_seat_on_word(self, seat, blocks)
    }
    fn pin_seat(&mut self, seat: usize, pinned: bool) {
        Self::pin_seat(self, seat, pinned);
    }
    fn take_renamed_blocks(&mut self) -> Vec<(u32, u32)> {
        Self::take_renamed_blocks(self)
    }
    fn host_tier(&self) -> Option<(usize, usize, u64, u64, u64)> {
        Self::host_tier(self)
    }
    fn card_free_blocks(&self) -> usize {
        Self::card_free_blocks(self)
    }
    fn leaving_blocks(&self) -> usize {
        Self::leaving_blocks(self)
    }
    fn copy_queue_uncertain(&mut self) -> bool {
        self.card_transfer().uncertain()
    }
}

impl StoreCard for NativePrefillEngine {
    fn settle_spill_jobs(&mut self, ahead: bool) -> io::Result<()> {
        Self::settle_spill_jobs(self, ahead)
    }
    fn spill_seat_on_word(&mut self, seat: usize, blocks: usize) -> io::Result<usize> {
        Self::spill_seat_on_word(self, seat, blocks)
    }
    fn pin_seat(&mut self, seat: usize, pinned: bool) {
        Self::pin_seat(self, seat, pinned);
    }
    fn take_renamed_blocks(&mut self) -> Vec<(u32, u32)> {
        Self::take_renamed_blocks(self)
    }
    fn host_tier(&self) -> Option<(usize, usize, u64, u64, u64)> {
        Self::host_tier(self)
    }
    fn card_free_blocks(&self) -> usize {
        Self::card_free_blocks(self)
    }
    fn leaving_blocks(&self) -> usize {
        Self::leaving_blocks(self)
    }
    fn copy_queue_uncertain(&mut self) -> bool {
        self.card_transfer().uncertain()
    }
}
