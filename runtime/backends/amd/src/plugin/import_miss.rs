// =============================================================================
// File: import_miss.rs
// Description: Why an import or an attach missed (groups 28, 30, 43 and 44), as the group 39 record (ABI 42) the word leaves on its device: a room miss names the bytes the card lacks (code MEMORY, `bytes_short=`), every other miss a fixed non-room code; built here, once, for every road.
// Example: return Ok(Err(import_miss::header(positions)));
// =============================================================================

//! **The host reads the device's last record right after an import misses** (`serving`'s
//! `import_missed_for_room`: a `memory` record with `bytes_short=` keeps the tier entry), so every
//! import word that misses writes its own record, room or not room, and a word that lands or hits
//! writes none. A room miss is [`AmdPluginRefusal::ImportRoomShort`] (or, for a state record the one
//! byte budget could not back, [`AmdPluginRefusal::RecordsShort`]); every other miss is
//! [`AmdPluginRefusal::ImportMissed`] and a seat that is not empty
//! [`AmdPluginRefusal::ImportIntoHeldSeat`], both with the fixed code `OTHER`. An image the model can
//! never hold ([`ImportFit`]) is [`AmdPluginRefusal::ImportNeverFits`], code `OTHER` too: no room is
//! coming for it, so it is not a room miss.

use super::error::AmdPluginRefusal;
use crate::kernels::schedule::{ImportFit, StatePageTake};

/// An image whose header is not this model's layout for `positions`.
pub(crate) fn header(positions: u64) -> AmdPluginRefusal {
    AmdPluginRefusal::ImportMissed(format!(
        "the image's header is not this model's layout for {positions} positions"
    ))
}

/// Positions this model has no transfer image for (not whole blocks on its grid, past its window,
/// or past the host's size).
pub(crate) fn no_layout(positions: u64) -> AmdPluginRefusal {
    AmdPluginRefusal::ImportMissed(format!(
        "this model has no transfer image for {positions} positions"
    ))
}

/// An image whose length is not the layout's for its positions.
pub(crate) fn length(image_bytes: u64, expected: Option<u64>, positions: u64) -> AmdPluginRefusal {
    AmdPluginRefusal::ImportMissed(format!(
        "an image of {image_bytes} bytes where this model's for {positions} positions is {} bytes",
        expected.map_or_else(|| "no number of".to_owned(), |bytes| bytes.to_string())
    ))
}

/// A model, or a card of it, whose engine takes no image of this kind.
pub(crate) fn no_sharing() -> AmdPluginRefusal {
    AmdPluginRefusal::ImportMissed(
        "this model's engine takes no prefix image of this kind".to_owned(),
    )
}

/// A card that refused `what` of the import, nothing held.
pub(crate) fn card_refused(what: &str, error: &dyn std::fmt::Display) -> AmdPluginRefusal {
    AmdPluginRefusal::ImportMissed(format!("a card refused {what}: {error}"))
}

/// A seat's copy that no card holds under `handle`.
pub(crate) fn parked(handle: u64) -> AmdPluginRefusal {
    AmdPluginRefusal::ImportMissed(format!("no seat waits under handle {handle}"))
}

/// A handle this request may not attach (an absent and a foreign handle answer alike).
pub(crate) fn handle(handle: u64, positions: u64) -> AmdPluginRefusal {
    AmdPluginRefusal::ImportMissed(format!(
        "no prefix this request may attach is held under handle {handle} for {positions} positions"
    ))
}

/// A text seat whose tower seat holds image rows (ADR-0065 §5).
pub(crate) fn tower_rows(slot: u32) -> AmdPluginRefusal {
    AmdPluginRefusal::ImportMissed(format!(
        "seat {slot}'s tower seat holds image rows, and no prefix attaches into such a seat"
    ))
}

/// An import or an attach into a seat that is not empty.
pub(crate) fn seat_held(what: &str) -> AmdPluginRefusal {
    AmdPluginRefusal::ImportIntoHeldSeat(what.to_owned())
}

/// **The card's room cannot place an image of `blocks` now**: the sentence every room miss of
/// `split_import` names (the 4090's host matches it, word for word).
pub(crate) fn card_room(blocks: usize, bytes_short: u64) -> AmdPluginRefusal {
    AmdPluginRefusal::ImportRoomShort(
        tenta_pool_runtime::PoolRefusal::ImportShort {
            blocks,
            bytes_short,
        }
        .to_string(),
    )
}

/// **The seat's pools cannot give its image's blocks now** (seat-lifecycle pool code `code`), the
/// bytes the card's account lacks named.
pub(crate) fn pools_short(code: u32, bytes_short: u64) -> AmdPluginRefusal {
    AmdPluginRefusal::ImportRoomShort(format!(
        "the seat's pools cannot give its image now (seat-lifecycle pool code {code}) \
         bytes_short={bytes_short}"
    ))
}

/// **The seat's state pool could not give its record**: a record the one byte budget could not back
/// is `records-short bytes=<N> need=state` (as `acquire_seat` records it); a pool with no free slot
/// is no room (the slot count is the bound).
pub(crate) fn state_short(take: StatePageTake) -> AmdPluginRefusal {
    match super::resident::SeatShort::of_state_pages(take).record() {
        Some(records) => records,
        None => AmdPluginRefusal::ImportMissed(format!(
            "the seat's pools cannot give its image now (seat-lifecycle pool code {}): the state \
             pool has no free slot",
            tenta_device::plugin::repr::SeatAcquireRepr::EXHAUSTED_STATE_PAGES
        )),
    }
}

/// A move's copies that failed on a card.
pub(crate) fn copies_failed(ticket: u64) -> AmdPluginRefusal {
    AmdPluginRefusal::ImportMissed(format!("transfer {ticket}'s copies failed on a card"))
}

/// A move whose copies landed and whose seat the cards could not land.
pub(crate) fn not_landed(ticket: u64) -> AmdPluginRefusal {
    AmdPluginRefusal::ImportMissed(format!(
        "transfer {ticket}'s copies landed and the cards could not stand the seat at its image"
    ))
}

/// **A group 44 word naming a ticket no move of this model holds** (poll, cancel and collect alike):
/// its record tells the host the ticket is gone.
pub(crate) fn unknown_ticket(ticket: u64) -> AmdPluginRefusal {
    AmdPluginRefusal::TransferTicket(format!("transfer-unknown-ticket: ticket={ticket}"))
}

/// **An import window collected before its chain's first** (ABI 60: a chain's windows collect in
/// order): `first` the chain's first window still to collect, `(ticket, offset)`, `None` when the
/// chain holds none, and `expected_offset=unknown` where that window's move is missing. The ticket is
/// still live; the record lets the host tell it from an unknown one.
pub(crate) fn window_out_of_order(
    ticket: u64,
    slot: u32,
    offset: u64,
    first: Option<(u64, Option<u64>)>,
) -> AmdPluginRefusal {
    let expected = first.map_or_else(
        || "expected_ticket=none".to_owned(),
        |(first, at)| {
            let at = at.map_or_else(|| "unknown".to_owned(), |at| at.to_string());
            format!("expected_ticket={first} expected_offset={at}")
        },
    );
    AmdPluginRefusal::TransferTicket(format!(
        "transfer-window-out-of-order: ticket={ticket} seat={slot} offset={offset} {expected}"
    ))
}

/// A seat image whose range the seat does not take (the shared rule's `seat-image-range`).
pub(crate) fn seat_range(range: tenta_pool_runtime::transfer::SeatImageRange) -> AmdPluginRefusal {
    AmdPluginRefusal::ImportMissed(range.to_string())
}

/// A seat image whose header is not this model's for `[0, len)`.
pub(crate) fn seat_header(len: u64) -> AmdPluginRefusal {
    AmdPluginRefusal::ImportMissed(format!(
        "the seat image's header is not this model's for [0, {len})"
    ))
}

/// **An image the model can never hold** ([`ImportFit`]'s rule: more blocks than the budget less what
/// the model cannot give, plus the host store's slots, could hold with every other holding gone): code
/// `OTHER`, so the host drops the tier entry rather than wait for room that never comes.
pub(crate) fn never_fits(fit: &ImportFit) -> AmdPluginRefusal {
    AmdPluginRefusal::ImportNeverFits(fit.detail())
}

/// **The first card of `fits` whose image never fits**, as its refusal ([`never_fits`]), `None` where
/// every card could hold it: what every import road asks before it makes room or maps anything (group
/// 30 and 43 answer it as their miss, group 44 as a move that answers `FAILED`, landed 0). A
/// refusal is named on stderr once, with its `road` (`tenta-backend-amd import_never_fits road=..`).
pub(crate) fn never_fits_on(
    road: &str,
    fits: impl IntoIterator<Item = ImportFit>,
) -> Option<AmdPluginRefusal> {
    let refusal = fits
        .into_iter()
        .find(ImportFit::never)
        .map(|fit| never_fits(&fit))?;
    eprintln!("tenta-backend-amd import_never_fits road={road} {refusal}");
    Some(refusal)
}

/// **Whether a miss is room** (the word's road for it: group 44 waits on it as `BUSY`).
pub(crate) const fn is_room(refusal: &AmdPluginRefusal) -> bool {
    matches!(
        refusal,
        AmdPluginRefusal::ImportRoomShort(_)
            | AmdPluginRefusal::PoolRoomShort(_)
            | AmdPluginRefusal::RecordsShort { .. }
    )
}
