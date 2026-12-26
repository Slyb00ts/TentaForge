// =============================================================================
// File: share_words.rs
// Description: ABI 26 group 28 on Metal (ADR-0052): prompt-prefix blocks of the paged fp16 pool
//              published as host-numbered handles and mapped into other seats, with no copy.
// Example: backend.publish_prefix(&share)?; backend.attach_prefix(&share)?;
// =============================================================================

//! **The AMD dense engine's rules, on this backend's pool.** The neutral `BlockTable` counts the
//! holders of each physical block (a row mapping it, a handle holding it) and freezes the leading
//! blocks of a seat that published or attached them; the paged kernels read a seat's blocks through
//! its row, so a shared block is the same bytes however many rows name it. Nothing is copied: on
//! unified memory an attach is a row write.
//!
//! The host decides policy (what to publish, what to match, what to evict); this layer maps, counts
//! and frees. The dense engine shares blocks alone. **The hybrid engine's recurrent state is no
//! block** (ADR-0053): a handle of its seat is the blocks plus one snapshot page — the state and
//! windows at exactly the handle's positions, in host memory this layer owns — and an attach is
//! valid at exactly that position. NemoChonk Nano's handles are the same over extents of 2,048
//! positions, the numbers in their `blocks` ([`crate::nano`]). Every publish on the encoder is a miss (its seats hold
//! nothing).
//!
//! **A miss is an answer, not a refusal**: an engine that does not share, a seat holding fewer
//! positions than asked, a count that is not whole blocks, a full table. A refusal is for a host
//! that broke the contract (a handle published twice, an attach into a seat that holds blocks).

use super::seat_words::slot;
use super::{AppleBackend, AppleHandleKind, AppleRefusal, AppleResult};

use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{PrefixHoldingRepr, PrefixShareRepr, SeatContextRepr};

/// **How many prefix handles one model holds at most.** The host's tree bounds its own below this; a
/// publish past it is a miss, never an eviction this layer would have to choose.
pub(super) const MAX_SHARED_PREFIXES: usize = 4096;

/// **One snapshot page**: a recurrent seat's state and windows at one position, in host memory or in a
/// buffer a pass of the device wrote. It is zeroed when it goes, so one tenant's state is never left
/// for another's allocation to find.
pub(super) enum SnapshotPage {
    Copied(Vec<u8>),
    Kept(crate::platform::PlatformBuffer),
}

impl SnapshotPage {
    pub(super) fn bytes(&self) -> &[u8] {
        match self {
            Self::Copied(own) => own,
            Self::Kept(own) => own.bytes(),
        }
    }
}

impl std::fmt::Debug for SnapshotPage {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "SnapshotPage({} bytes)", self.bytes().len())
    }
}

impl Drop for SnapshotPage {
    fn drop(&mut self) {
        // a device's buffer is zeroed as every other
        if let Self::Copied(own) = self {
            own.fill(0);
        }
    }
}

/// **One published prefix handle**: the physical blocks it holds a reference on, in order, how many
/// positions they cover, and who may attach it.
#[derive(Debug)]
pub(super) struct SharedPrefix {
    pub(super) blocks: Vec<u32>,
    pub(super) positions: u64,
    pub(super) scope: u32,
    /// The publishing request's tenant and security context.
    pub(super) owner: (u64, u64),
    /// The recurrent state at `positions`, for a seat that folds a recurrence.
    pub(super) page: Option<SnapshotPage>,
    /// **The bytes the page is charged as a record of the pool's budget** (`OneBudget(P)`, the
    /// memory plan's S5: on unified memory the records are the only snapshot store); zero where the
    /// host's store holds it.
    pub(super) charged: u64,
}

impl SharedPrefix {
    /// How many snapshot pages the handles in `shares` hold.
    pub(super) fn pages(shares: &std::collections::BTreeMap<u64, Self>) -> usize {
        shares.values().filter(|held| held.page.is_some()).count()
    }
}

impl AppleBackend {
    /// The same preamble as a seat word, for a group 28 share: its shape and envelope, then the
    /// seat it names. Answers the model's raw handle.
    fn admit_share(
        &mut self,
        share: &PrefixShareRepr,
        function: GroupFunction,
    ) -> AppleResult<u64> {
        self.admit_call(function)?;
        share
            .admit(function)
            .map_err(|_| AppleRefusal::MalformedStruct("PrefixShareRepr"))?;
        self.admit_share_seat(share, function)
    }

    /// The seat a group 28 share names, admitted as a seat word admits its own (a group 30 word
    /// carries a share and admits the rest itself). Answers the model's raw handle.
    pub(super) fn admit_share_seat(
        &mut self,
        share: &PrefixShareRepr,
        function: GroupFunction,
    ) -> AppleResult<u64> {
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: share.security,
            device_incarnation: share.device_incarnation,
            model: share.model,
            workspace: share.workspace,
            slot: share.slot,
            reserved: 0,
        };
        let model = self.admit_seat(&seat, function)?;
        self.engine_of(model)?.seat_figures(slot(share.slot)?)?;
        Ok(model)
    }

    /// **`publish_prefix`**: the seat's first `positions` positions become the host's handle. A miss
    /// (0, no effect) on an engine that does not share, for a seat that does not hold that many
    /// written positions, for a count that is not whole blocks, for a seat with a verify to commit
    /// and for a full table; a handle already live is refused.
    pub fn publish_prefix(&mut self, share: &PrefixShareRepr) -> AppleResult<u32> {
        let model = self.admit_share(share, GroupFunction::PublishPrefix)?;
        let seat = slot(share.slot)?;
        self.admit_unmoved(model, seat)?;
        let record = self
            .engines
            .get_mut(&model)
            .ok_or(AppleRefusal::NoEngine("no engine for this model"))?;
        if record.shares.contains_key(&share.handle) {
            return Err(AppleRefusal::MalformedStepPayload(
                "a prefix handle the host already published",
            ));
        }
        if !record.engine.gives_handles()
            || record.shares.len() >= MAX_SHARED_PREFIXES
            || record.engine.verify_pending(seat)
        {
            return Ok(0);
        }
        let Ok(positions) = usize::try_from(share.positions) else {
            return Ok(0);
        };
        let figures = record.engine.seat_figures(seat)?;
        let block = crate::placement::METAL_BLOCK_POSITIONS as usize;
        // Only positions the seat's passes wrote are published: blocks mapped past a rewind hold
        // stale bytes.
        if positions == 0
            || !positions.is_multiple_of(block)
            || (figures.held_positions as usize) < positions
        {
            return Ok(0);
        }
        // **a seat of ring lanes is published only at its own end** (ABI 73): its rings hold the window there alone
        if record.engine.rings_laid_out() && figures.held_positions != share.positions {
            return Ok(0);
        }
        // **A seat that folds a recurrence is published only where it stands** (ADR-0053): its
        // state is the fold of every position it took, so a seat past `positions` holds the
        // state of a later one, unless a pass kept the one there as it read on. The page is taken before the blocks are shared, so a store that
        // cannot give one leaves nothing shared.
        let mut page = None;
        let mut charged = 0;
        if record.engine.folds_recurrence() {
            if !share
                .positions
                .is_multiple_of(record.engine.snapshot_grid())
                || !record.engine.gives_snapshot(seat, share.positions)
            {
                return Ok(0);
            }
            let record_bytes = record.engine.snapshot_record_bytes();
            let room = match record_bytes {
                // the operator's zero switches snapshots off whatever holds them
                Some(_) => record.snapshot_budget != 0,
                // the host's store, held to its budget
                None => {
                    let page_bytes = record.engine.snapshot_page_bytes().max(1) as u64;
                    let pages = SharedPrefix::pages(&record.shares) as u64;
                    pages < record.snapshot_budget / page_bytes
                }
            };
            if !room {
                return Ok(0);
            }
            if let Some(kept) = record.engine.take_kept_snapshot(seat, positions) {
                charged = record_bytes.unwrap_or(0);
                page = Some(SnapshotPage::Kept(kept));
            } else {
                // under the pool's budget the page is a record of it: no room is a miss
                if let Some(bytes) = record_bytes {
                    let Some(device) = self
                        .models
                        .get(&model)
                        .and_then(|held| self.devices.get(&held.device))
                    else {
                        return Ok(0);
                    };
                    let held = record.engine.hold_snapshot_record(&device.device, bytes);
                    if held.is_err() {
                        return Ok(0);
                    }
                    charged = bytes;
                }
                match record.engine.snapshot_state(seat) {
                    Ok(state) => page = Some(SnapshotPage::Copied(state)),
                    Err(error) => {
                        record.engine.release_snapshot_record(charged)?;
                        return Err(error);
                    }
                }
            }
        }
        let blocks = match record.engine.share_prefix(seat, positions) {
            Ok(blocks) => blocks,
            Err(error) => {
                record.engine.release_snapshot_record(charged)?;
                return Err(error);
            }
        };
        record.shares.insert(
            share.handle,
            SharedPrefix {
                blocks,
                positions: share.positions,
                scope: share.scope,
                owner: (share.owner_tenant, share.owner_context),
                page,
                charged,
            },
        );
        Ok(1)
    }

    /// **`attach_prefix`**: the handle's first `positions` positions into the empty seat, for a
    /// request its scope admits. Zero, with no effect, for an unknown handle, a foreign request, a
    /// count past the handle or not whole blocks (the same answer for each, so a foreign attach
    /// learns nothing an absent one would not); a seat holding anything is refused.
    pub fn attach_prefix(&mut self, share: &PrefixShareRepr) -> AppleResult<u64> {
        let model = self.admit_share(share, GroupFunction::AttachPrefix)?;
        let seat = slot(share.slot)?;
        self.admit_unmoved(model, seat)?;
        let asking = (share.owner_tenant, share.owner_context);
        let block = crate::placement::METAL_BLOCK_POSITIONS;
        let device_handle = self
            .models
            .get(&model)
            .map(|held| held.device)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Model))?;
        let record = self
            .engines
            .get_mut(&model)
            .ok_or(AppleRefusal::NoEngine("no engine for this model"))?;
        // A snapshot is valid at one position: a handle with a page attaches at exactly its own
        // positions and at no shorter prefix of them.
        // a ring handle holds the window at its own end alone (ABI 73): it attaches there and nowhere shorter
        let at_own_end = record.engine.rings_laid_out();
        let Some(held) = record.shares.get(&share.handle).filter(|held| {
            PrefixShareRepr::scope_admits(held.scope, held.owner, asking)
                && share.positions.is_multiple_of(block)
                && if held.page.is_some() || at_own_end {
                    share.positions == held.positions
                } else {
                    share.positions <= held.positions
                }
        }) else {
            return Ok(0);
        };
        let count =
            usize::try_from(share.positions / block).map_err(|_| AppleRefusal::OutOfRange)?;
        let blocks: Vec<u32> = if at_own_end {
            held.blocks.clone()
        } else {
            held.blocks.iter().take(count).copied().collect()
        };
        let positions = usize::try_from(share.positions).map_err(|_| AppleRefusal::OutOfRange)?;
        let device = &self
            .devices
            .get(&device_handle)
            .ok_or(AppleRefusal::UnknownHandle(AppleHandleKind::Device))?
            .device;
        if !record.engine.gives_handles() {
            return Ok(0);
        }
        if record.engine.seat_figures(seat)?.held_blocks != 0 {
            return Err(AppleRefusal::MalformedStepPayload(
                "a prefix is attached to a seat that holds nothing",
            ));
        }
        match &held.page {
            Some(page) => {
                record
                    .engine
                    .attach_state(device, seat, positions, &blocks, page.bytes())?;
            }
            None => record
                .engine
                .adopt_prefix(device, seat, positions, &blocks)?,
        }
        Ok(share.positions)
    }

    /// **`drop_prefix`**: the handle's references given back; 1 when it was held. The references
    /// go back first and the handle only once they did: a handle forgotten before a refused
    /// give-back would leave references nobody can ever return.
    pub fn drop_prefix(&mut self, share: &PrefixShareRepr) -> AppleResult<u32> {
        let model = self.admit_share(share, GroupFunction::DropPrefix)?;
        let record = self
            .engines
            .get_mut(&model)
            .ok_or(AppleRefusal::NoEngine("no engine for this model"))?;
        // a handle a group 44 export still reads keeps its references until the move is collected
        if record.moves.exports_handle(share.handle) {
            return Err(AppleRefusal::TransferPending(format!(
                "prefix handle {} is being exported",
                share.handle
            )));
        }
        let Some(blocks) = record
            .shares
            .get(&share.handle)
            .map(|held| held.blocks.clone())
        else {
            return Ok(0);
        };
        record.engine.unshare_prefix(&blocks)?;
        if let Some(held) = record.shares.remove(&share.handle) {
            record.engine.release_snapshot_record(held.charged)?;
        }
        self.trim_released(model)?;
        Ok(1)
    }

    /// **`get_prefix_holding`**: how many blocks the handle and the seat are each the last holder
    /// of. An unknown handle holds none.
    pub fn get_prefix_holding(
        &mut self,
        share: &PrefixShareRepr,
    ) -> AppleResult<PrefixHoldingRepr> {
        let model = self.admit_share(share, GroupFunction::GetPrefixHolding)?;
        let seat = slot(share.slot)?;
        let record = self
            .engines
            .get(&model)
            .ok_or(AppleRefusal::NoEngine("no engine for this model"))?;
        let held = record.shares.get(&share.handle);
        let (blocks, charged) =
            held.map_or((&[][..], 0), |held| (held.blocks.as_slice(), held.charged));
        let (handle, seat) = record.engine.prefix_holding(blocks, charged, seat);
        Ok(PrefixHoldingRepr {
            struct_size: std::mem::size_of::<PrefixHoldingRepr>(),
            handle_freeable: handle as u64,
            seat_freeable: seat as u64,
        })
    }
}
