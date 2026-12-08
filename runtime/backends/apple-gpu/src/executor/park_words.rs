// =============================================================================
// File: park_words.rs
// Description: ABI group 16's prefix store on Metal (ADR-0009, ADR-0010, ADR-0055): a seat's
//              key/value blocks — and, for a seat that cannot rewind, the snapshot page of its
//              recurrent state — copied into host memory under a handle the host owns and written
//              back into an empty seat. The words a swap-out and a swap-in are made of.
// Example: backend.park_prefix(&prefix)?; backend.unpark_prefix(&prefix)?; backend.drop_parked_prefix(&prefix)?;
// =============================================================================

//! **One store per model, bounded by the host's budget** (`set_prefix_store_budget`, which the host
//! sets to the swap room and the prefix tiers' staging room). The copies are memory copies out of and
//! into the shared-storage caches. A store entry is a seat's bytes and nothing else: the host owns
//! the record, this layer owns the bytes.
//!
//! - **A seat that rewinds** (the dense engine) is parked through `positions`, a whole number of
//!   cache blocks the seat holds; the positions past the seat's own in the last block hold stale
//!   bytes the next step writes before anything reads them. The raw key/value bytes can be read out
//!   and admitted back (`read_parked_prefix`, `admit_parked_prefix`, `restore_prefix_bytes`), which
//!   is what the warm-seat tiers do.
//! - **A seat that cannot rewind** (the hybrid engine) is parked **whole** — its blocks and the state
//!   page — and only while its state stands exactly at `positions` with no verify waiting; it comes
//!   back only into an empty seat, which then stands exactly there. Such an entry is no prefix a
//!   tier can hold: its bytes are not readable out.
//!
//! **A miss is an answer** (no room in the budget, a count the seat does not hold, a handle that is
//! not there, no room in the pool for a restore); a refusal is for a host that broke the contract (a
//! restore into a seat that holds blocks, a seat with a verify to commit).

use super::seat_words::slot;
use super::{AppleBackend, AppleRefusal, AppleResult};
use crate::transfer_image::ImageBytes;

use std::collections::BTreeMap;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::PrefixContextRepr;

/// **One parked seat**: the positions it stood at, its key/value bytes and, for a seat that folds a
/// recurrence, the snapshot page.
#[derive(Debug)]
pub(super) struct Parked {
    positions: u64,
    kv: ImageBytes,
    page: Option<ImageBytes>,
}

impl Parked {
    fn bytes(&self) -> u64 {
        (self.kv.len() + self.page.as_ref().map_or(0, ImageBytes::len)) as u64
    }
}

/// **The store of one model**: the host's budget and what is parked under each handle.
#[derive(Debug, Default)]
pub(super) struct ParkedStore {
    budget: u64,
    entries: BTreeMap<u64, Parked>,
}

impl ParkedStore {
    pub(super) const fn set_budget(&mut self, bytes: u64) {
        self.budget = bytes;
    }

    /// Whether anything is parked: the list decides, not the byte sum.
    pub(super) fn holds_any(&self) -> bool {
        !self.entries.is_empty()
    }

    pub(super) const fn budget(&self) -> u64 {
        self.budget
    }

    /// The bytes parked now.
    pub(super) fn used(&self) -> u64 {
        self.entries.values().map(Parked::bytes).sum()
    }

    /// Whether `bytes` more fit the budget.
    fn has_room(&self, bytes: u64) -> bool {
        self.used()
            .checked_add(bytes)
            .is_some_and(|total| total <= self.budget)
    }
}

impl AppleBackend {
    /// **`park_prefix`**: the seat's first `positions` positions (a seat that cannot rewind: all of
    /// it, standing exactly there) copied into the store under the host's handle; 1 when it
    /// landed. A miss — nothing moved — for a handle already held, a count the seat does not hold,
    /// no room in the budget and a copy the machine refuses. A seat with a verify to commit is
    /// refused.
    pub fn park_prefix(&mut self, prefix: &PrefixContextRepr) -> AppleResult<u32> {
        let model = self.admit_prefix(prefix, GroupFunction::ParkPrefix)?;
        let seat = slot(prefix.slot)?;
        self.admit_unmoved(model, seat)?;
        let record = self
            .engines
            .get_mut(&model)
            .ok_or(AppleRefusal::NoEngine("no engine for this model"))?;
        if record.engine.verify_pending(seat) {
            return Err(AppleRefusal::MalformedStepPayload(
                "a seat with a verify to commit is parked",
            ));
        }
        let Ok(positions) = usize::try_from(prefix.positions) else {
            return Ok(0);
        };
        if record.parked.entries.contains_key(&prefix.handle) || record.parked.budget == 0 {
            return Ok(0);
        }
        let Some((kv, page)) = record.engine.park_seat(seat, positions)? else {
            return Ok(0);
        };
        let parked = Parked {
            positions: prefix.positions,
            kv,
            page,
        };
        if !record.parked.has_room(parked.bytes()) {
            return Ok(0);
        }
        record.parked.entries.insert(prefix.handle, parked);
        Ok(1)
    }

    /// **`unpark_prefix`**: the handle's bytes written into the empty seat, which then stands at the
    /// positions it was parked at (answered). The entry stays until the host drops it. 0 for a
    /// handle the store does not hold and for a pool without the room; a seat that holds blocks, or
    /// has a verify to commit, is refused.
    pub fn unpark_prefix(&mut self, prefix: &PrefixContextRepr) -> AppleResult<u64> {
        let model = self.admit_prefix(prefix, GroupFunction::UnparkPrefix)?;
        let seat = slot(prefix.slot)?;
        self.admit_unmoved(model, seat)?;
        let device = self
            .models
            .get(&model)
            .ok_or(AppleRefusal::UnknownHandle(super::AppleHandleKind::Model))?
            .device;
        let device_record = self
            .devices
            .get(&device)
            .ok_or(AppleRefusal::UnknownHandle(super::AppleHandleKind::Device))?;
        let record = self
            .engines
            .get_mut(&model)
            .ok_or(AppleRefusal::NoEngine("no engine for this model"))?;
        if record.engine.verify_pending(seat) {
            return Err(AppleRefusal::MalformedStepPayload(
                "a parked seat is brought back into a seat with a verify to commit",
            ));
        }
        // every miss says why in the device's record (group 39), as an import's does
        let Some(parked) = record.parked.entries.get(&prefix.handle) else {
            super::transfer_words::note_missed("no parked seat is held under this handle");
            return Ok(0);
        };
        let figures = record.engine.seat_figures(seat)?;
        if figures.held_blocks != 0 {
            return Err(AppleRefusal::MalformedStepPayload(
                "a parked seat is brought back into a seat that holds blocks",
            ));
        }
        let positions = usize::try_from(parked.positions).map_err(|_| AppleRefusal::OutOfRange)?;
        // No room is a miss, with nothing mapped: the host's promise normally covers it.
        if !record
            .engine
            .admit_import(&device_record.device, &[(seat, positions)])?
        {
            let blocks = parked
                .positions
                .div_ceil(crate::placement::METAL_BLOCK_POSITIONS)
                .max(1);
            if super::transfer_words::note_never_fits(&record.engine.import_fit(blocks)) {
                // recorded: the model could never hold the parked seat
            } else if record.engine.batch_room(&[(seat, positions)])
                == crate::placement::BatchRoom::Never
            {
                super::transfer_words::note_missed(
                    "the parked seat does not fit the seat's window at any room",
                );
            } else {
                super::transfer_words::note_waits(
                    "the parked seat",
                    blocks,
                    record
                        .engine
                        .seat_figures(seat)
                        .map_or(figures.free_blocks, |now| now.free_blocks),
                    parked.kv.len() as u64,
                );
            }
            return Ok(0);
        }
        record.engine.import_image(
            &device_record.device,
            seat,
            positions,
            parked.kv.bytes(),
            parked.page.as_ref().map(ImageBytes::bytes),
        )?;
        Ok(parked.positions)
    }

    /// **`drop_parked_prefix`**: forgets one parked seat, zeroing its bytes; 1 when it was held.
    pub fn drop_parked_prefix(&mut self, prefix: &PrefixContextRepr) -> AppleResult<u32> {
        let model = self.admit_prefix(prefix, GroupFunction::DropParkedPrefix)?;
        let record = self
            .engines
            .get_mut(&model)
            .ok_or(AppleRefusal::NoEngine("no engine for this model"))?;
        Ok(u32::from(
            record.parked.entries.remove(&prefix.handle).is_some(),
        ))
    }

    /// **`read_parked_prefix`**: the raw key/value bytes of a parked prefix of a seat that rewinds,
    /// into `destination`, answering its positions; 0 for a handle not held, and for a whole seat
    /// (its state is no prefix a tier can hold). A destination shorter than the bytes is refused
    /// before a byte is written.
    pub fn read_parked_prefix(
        &mut self,
        prefix: &PrefixContextRepr,
        destination: &mut [u8],
    ) -> AppleResult<u64> {
        let model = self.admit_prefix(prefix, GroupFunction::ReadParkedPrefix)?;
        let record = self
            .engines
            .get(&model)
            .ok_or(AppleRefusal::NoEngine("no engine for this model"))?;
        let Some(parked) = record
            .parked
            .entries
            .get(&prefix.handle)
            .filter(|parked| parked.page.is_none())
        else {
            return Ok(0);
        };
        let Some(window) = destination.get_mut(..parked.kv.len()) else {
            return Err(AppleRefusal::MalformedStepPayload(
                "a parked prefix buffer shorter than the prefix",
            ));
        };
        window.copy_from_slice(parked.kv.bytes());
        Ok(parked.positions)
    }

    /// **`admit_parked_prefix`**: raw key/value bytes read out of this store earlier, kept again
    /// under the host's handle; 1 when they fit. A miss for a seat that cannot rewind, a handle
    /// already held, bytes that are not exactly this model's for `positions`, and no room.
    pub fn admit_parked_prefix(
        &mut self,
        prefix: &PrefixContextRepr,
        bytes: &[u8],
    ) -> AppleResult<u32> {
        let model = self.admit_prefix(prefix, GroupFunction::AdmitParkedPrefix)?;
        let record = self
            .engines
            .get_mut(&model)
            .ok_or(AppleRefusal::NoEngine("no engine for this model"))?;
        if record.engine.folds_recurrence()
            || record.parked.entries.contains_key(&prefix.handle)
            || !raw_prefix_fits(&record.engine, prefix.positions, bytes.len())
            || !record.parked.has_room(bytes.len() as u64)
        {
            return Ok(0);
        }
        let Some(mut kv) = ImageBytes::with_capacity(bytes.len()) else {
            return Ok(0);
        };
        kv.extend(bytes);
        record.parked.entries.insert(
            prefix.handle,
            Parked {
                positions: prefix.positions,
                kv,
                page: None,
            },
        );
        Ok(1)
    }

    /// **`restore_prefix_bytes`**: raw key/value bytes written straight into the empty seat, which
    /// then stands at `positions`; 1 when they landed. A miss for a seat that cannot rewind, bytes
    /// that are not exactly this model's for `positions` and a pool without the room; a seat that
    /// holds blocks is refused.
    pub fn restore_prefix_bytes(
        &mut self,
        prefix: &PrefixContextRepr,
        bytes: &[u8],
    ) -> AppleResult<u32> {
        let model = self.admit_prefix(prefix, GroupFunction::RestorePrefixBytes)?;
        let seat = slot(prefix.slot)?;
        self.admit_unmoved(model, seat)?;
        let device = self
            .models
            .get(&model)
            .ok_or(AppleRefusal::UnknownHandle(super::AppleHandleKind::Model))?
            .device;
        let device_record = self
            .devices
            .get(&device)
            .ok_or(AppleRefusal::UnknownHandle(super::AppleHandleKind::Device))?;
        let record = self
            .engines
            .get_mut(&model)
            .ok_or(AppleRefusal::NoEngine("no engine for this model"))?;
        if record.engine.verify_pending(seat) {
            return Err(AppleRefusal::MalformedStepPayload(
                "prefix bytes are restored into a seat with a verify to commit",
            ));
        }
        let figures = record.engine.seat_figures(seat)?;
        if figures.held_blocks != 0 {
            return Err(AppleRefusal::MalformedStepPayload(
                "prefix bytes are restored into a seat that holds blocks",
            ));
        }
        // every miss says why in the device's record (group 39), as an import's does
        let Ok(positions) = usize::try_from(prefix.positions) else {
            super::transfer_words::note_missed("the prefix's positions are past a word");
            return Ok(0);
        };
        if record.engine.folds_recurrence() {
            super::transfer_words::note_missed(
                "a seat that cannot rewind takes no raw prefix bytes",
            );
            return Ok(0);
        }
        if !raw_prefix_fits(&record.engine, prefix.positions, bytes.len()) {
            super::transfer_words::note_missed(
                "the bytes are not this model's prefix of those positions",
            );
            return Ok(0);
        }
        if !record
            .engine
            .admit_import(&device_record.device, &[(seat, positions)])?
        {
            let blocks = prefix
                .positions
                .div_ceil(crate::placement::METAL_BLOCK_POSITIONS)
                .max(1);
            if super::transfer_words::note_never_fits(&record.engine.import_fit(blocks)) {
                // recorded: the model could never hold the prefix
            } else if record.engine.batch_room(&[(seat, positions)])
                == crate::placement::BatchRoom::Never
            {
                super::transfer_words::note_missed(
                    "the prefix does not fit the seat's window at any room",
                );
            } else {
                super::transfer_words::note_waits(
                    "the prefix",
                    blocks,
                    record
                        .engine
                        .seat_figures(seat)
                        .map_or(figures.free_blocks, |now| now.free_blocks),
                    bytes.len() as u64,
                );
            }
            return Ok(0);
        }
        record
            .engine
            .import_image(&device_record.device, seat, positions, bytes, None)?;
        Ok(1)
    }
}

/// Whether `length` bytes are exactly the raw key/value bytes of a prefix of `positions` whole
/// blocks of this model.
fn raw_prefix_fits(
    engine: &crate::platform::PlatformEngine,
    positions: u64,
    length: usize,
) -> bool {
    let block = crate::placement::METAL_BLOCK_POSITIONS;
    if !engine.shares_prefixes() || positions == 0 || !positions.is_multiple_of(block) {
        return false;
    }
    let Ok(shape) = engine.transfer_shape() else {
        return false;
    };
    // a pool of ring lanes holds every lane's blocks from its head ([`crate::platform::PlatformEngine::ring_image`])
    let blocks = match usize::try_from(positions)
        .ok()
        .and_then(|positions| engine.ring_image(positions))
    {
        Some((_, blocks)) => blocks as u64,
        None => positions / block,
    };
    shape
        .block_pair_bytes()
        .and_then(|pair| pair.checked_mul(blocks))
        == Some(length as u64)
}
