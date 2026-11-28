// =============================================================================
// File: regions.rs
// Description: The transfer engine's region words and limits (ADR-0069 step 3, slice 3a-7, moved from AMD's plugin/transfer_async.rs): register_region (a grant the device admitted registered on every card, then numbered by the book), unregister_region (the book's holds first, then every card's registration given back and retired), and get_transfer_async_limits (the book's fold of the device's figures), over the device's RegionWords.
// Example: let id = transfer::register_region(&mut model, grant)?; transfer::unregister_region(&mut model, id)?;
// =============================================================================

//! **The book numbers a region, the device holds its registrations.** A grant is the device's own
//! admitted region (whole pages at a page boundary, built by the backend's `unsafe` constructor,
//! [`crate::HostRegions::Grant`]); the device registers it on every card that transfers or on none,
//! and keeps each card's registration under the id the book gives it. An unregister answers the
//! book's holds first (a move naming the region, a queue lost uncertainly), then the device's
//! give-back (`BUSY` until every card retired it), and the book forgets the region last.

use crate::transfer::import::PrefixImport;
use tenta_device::plugin::repr::TransferAsyncLimitsRepr;

/// **The device's calls of the region words** (slice 3a-7), beside [`PrefixImport`].
pub trait RegionWords: PrefixImport {
    /// A region the device admitted for registration.
    type Grant;
    /// Every card's registration of one region.
    type Cards;
    /// The grant's host address and bytes.
    fn grant_extent(grant: &Self::Grant) -> (u64, u64);
    /// **Registers `grant` on every card of the model that transfers, or on none.**
    ///
    /// # Errors
    /// A model that moves no image, the device's bound, a card's refusal (the host's to retry).
    fn register_cards(&mut self, grant: &Self::Grant) -> Result<Self::Cards, Self::Error>;
    /// Keeps the cards' registration under the book's id.
    fn keep_cards(&mut self, id: u64, cards: Self::Cards);
    /// **Gives region `id`'s registration back on every card**, answering once every card retired
    /// it (the device's own forgetting included).
    ///
    /// # Errors
    /// `BUSY` while a card has a job pending, is not quiescent, or has not retired it yet.
    fn give_back_cards(&mut self, id: u64) -> Result<(), Self::Error>;
    /// The most bytes one region may still register (`None` for no bound).
    fn registrable(&self) -> Option<u64>;
    /// The cards a region registers on (at least one).
    fn region_cards(&self) -> u64;
}

/// **`register_region`**: `grant` registered on every card of the model that transfers, answering
/// its id; a refusal registers nothing anywhere.
///
/// # Errors
/// The device's refusal.
pub fn register_region<T: RegionWords + ?Sized>(
    model: &mut T,
    grant: &T::Grant,
) -> Result<u64, T::Error> {
    let cards = model.register_cards(grant)?;
    let (address, bytes) = T::grant_extent(grant);
    let id = model.book().add_region(address, bytes);
    model.keep_cards(id, cards);
    Ok(id)
}

/// **`unregister_region`**: the region's registration given back on every card, answering `OK`
/// only once every card has retired it, so the host may unmap the pages at once; `BUSY` while a
/// move names the region (for good once a queue lost uncertainly may still write it) and while the
/// device's give-back waits; `INVALID` for a region this model never registered.
///
/// # Errors
/// As above.
pub fn unregister_region<T: RegionWords + ?Sized>(model: &mut T, id: u64) -> Result<(), T::Error> {
    model.book_ref().admit_unregister(id)?;
    model.give_back_cards(id)?;
    model.book().regions.remove(&id);
    Ok(())
}

/// **`get_transfer_async_limits`**: the moves in flight a model takes, the alignment, the segments
/// a move names, the bytes a segment and the regions may hold over the cards a region registers
/// on, and the windows of an import a seat may have in flight where the model's imports come in
/// windows.
#[must_use]
pub fn transfer_async_limits<T: RegionWords + ?Sized>(model: &T) -> TransferAsyncLimitsRepr {
    model.book_ref().limits_word(
        model.registrable(),
        model.region_cards(),
        model.imports_in_windows(),
    )
}
