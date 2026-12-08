// =============================================================================
// File: transfer_words.rs
// Description: ABI 28 group 30 on Metal (ADR-0054): a published prefix handle's transfer image —
//              its key/value blocks and, for a hybrid model, its snapshot page — read out in
//              windows for the host's memory and disk tiers, and written back in windows into an
//              empty seat.
// Example: let length = backend.export_prefix(&query, &mut [])?; backend.import_prefix(&window, bytes)?;
// =============================================================================

//! **The host keeps the bytes, this layer makes and reads them; nothing is staged** (ADR-0069 step 3, the Apple GPU's
//! A5). The image is the shared form (`tenta_pool_runtime::transfer::ImageLayout`, `TFPXFER1` version 2, one card: the
//! engine `ENGINE_DENSE` or `ENGINE_MIXED`, the key/value bytes and the snapshot page's). An export is a query that
//! answers the image's length, then windows read straight from the handle's frozen blocks and its held page through
//! the shared cursor (`copy_window`): nothing between windows can change them, and the host holds one window. An
//! import takes its windows in order (`ImportWindows`); its first window's header is checked against the layout this
//! model would write for those positions and the seat's blocks are mapped then (or the miss is known), each window is
//! written into the seat as it lands, and the seat stands at its positions on the window that completes the image
//! (ADR-0054 decisions 1–2). An image under a superseded header (`superseded_header`) is a miss named by its form.
//!
//! **A miss is an answer, never wrong bytes and never a fence**: a handle this model does not
//! hold, a scope that does not admit the asker, an engine that does not transfer, a header that
//! is not this model's layout, a pool without the room. A refusal is for a host that broke the
//! contract (a window out of order, an import into a seat that holds blocks).

use super::{AppleBackend, AppleRefusal, AppleResult, share_words::SharedPrefix};
use crate::executor::seat_words::slot;
use std::collections::BTreeMap;

use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{PrefixShareRepr, PrefixTransferRepr};
use tenta_pool_runtime::transfer::{
    CardLayout, ENGINE_DENSE, ENGINE_MIXED, ImageLayout, ImportWindows, copy_window,
    superseded_header,
};

/// **Why an import that will not land missed**, decided at its first window and said in the device's record on the
/// window that completes it (the word the host reads the record after); group 44's moves hand the same record over at
/// the poll or collect that first answers the move `FAILED` (`transfer_async_words`).
#[derive(Clone, Debug)]
pub(super) enum Missed {
    /// No room cures it (`OTHER`, `import-missed: `).
    Other(String),
    /// The image can never be placed (`OTHER`, `import-never-fits: `, the shared rule's figures).
    NeverFits(String),
    /// The pool cannot give the image's blocks now (`MEMORY`, `bytes_short=`).
    Waits { blocks: u64, free: u64, bytes: u64 },
    /// A range the seat does not take (`OTHER`, the sentence whole: `seat-image-range: ...`).
    Range(String),
}

impl Missed {
    /// Says the miss in the device's record (group 39).
    pub(super) fn note(&self) {
        match self {
            Self::Other(why) => note_missed(why),
            Self::NeverFits(detail) => crate::reason::note(
                tenta_device::plugin::repr::RefusalReasonRepr::OTHER,
                &format!("{IMPORT_NEVER_FITS}{detail}"),
            ),
            Self::Waits {
                blocks,
                free,
                bytes,
            } => note_waits("the image", *blocks, *free, *bytes),
            Self::Range(sentence) => crate::reason::note(
                tenta_device::plugin::repr::RefusalReasonRepr::OTHER,
                sentence,
            ),
        }
    }

    /// **The bytes the pool is short of** for a miss of room ([`note_waits`]'s figure), `None` for any other miss.
    pub(super) fn bytes_short(&self) -> Option<u64> {
        match self {
            Self::Waits {
                blocks,
                free,
                bytes,
            } => Some(waits_short(*blocks, *free, *bytes)),
            Self::Other(_) | Self::NeverFits(_) | Self::Range(_) => None,
        }
    }
}

/// **An image being received**: its windows in order, and where its bytes land (the seat's mapped blocks, or the miss
/// it will answer).
#[derive(Debug)]
struct PendingImport {
    windows: ImportWindows<(u32, u64)>,
    landing: Result<Vec<u32>, Missed>,
    header_bytes: usize,
}

/// **The transfer a model has in flight**: one prefix import, and a seat image being received for each seat that
/// receives one.
#[derive(Debug, Default)]
pub(super) struct TransferState {
    receiving: Option<PendingImport>,
    /// The seat images being received (ABI 49 group 43), at most one per seat.
    pub(super) seat_imports: BTreeMap<u32, super::seat_image_words::SeatImport>,
}

impl TransferState {
    /// The seat a group 30 import is being received into, if one is.
    pub(super) fn receiving_slot(&self) -> Option<u32> {
        self.receiving.as_ref().map(|pending| pending.windows.key.0)
    }

    /// **Renames the blocks the prefix import mapped** where a cut moved them below it (`trim_released`): the windows
    /// still to come land where the seat's row now names them.
    pub(super) fn rename_blocks(&mut self, rename: impl Fn(&mut [u32])) {
        if let Some(PendingImport {
            landing: Ok(blocks),
            ..
        }) = &mut self.receiving
        {
            rename(blocks);
        }
    }
}

impl AppleBackend {
    /// The same preamble for a group 30 word: the phase, the transfer's admission with its window,
    /// and the seat its share names. Answers the model's raw handle.
    fn admit_transfer(
        &mut self,
        transfer: &PrefixTransferRepr,
        window: usize,
        function: GroupFunction,
    ) -> AppleResult<u64> {
        self.admit_call(function)?;
        transfer
            .admit_window(function, window)
            .map_err(|_| AppleRefusal::MalformedStruct("PrefixTransferRepr"))?;
        self.admit_share_seat(&transfer.share, function)
    }

    /// **`export_prefix`**: a query (`image_bytes == 0`, an empty destination) answers the length of the handle's
    /// image, 0 for a miss; a read copies one window straight from the handle's blocks and page and answers the
    /// image's length, or 0 when the handle no longer gives an image of that length.
    pub fn export_prefix(
        &mut self,
        transfer: &PrefixTransferRepr,
        destination: &mut [u8],
    ) -> AppleResult<u64> {
        let model =
            self.admit_transfer(transfer, destination.len(), GroupFunction::ExportPrefix)?;
        let record = self
            .engines
            .get_mut(&model)
            .ok_or(AppleRefusal::NoEngine("no engine for this model"))?;
        let Some((held, layout)) = exported(&record.shares, &record.engine, &transfer.share) else {
            return Ok(0);
        };
        let length = layout.image_bytes().ok_or(AppleRefusal::OutOfRange)?;
        if transfer.image_bytes == 0 {
            return Ok(length);
        }
        if transfer.image_bytes != length {
            return Ok(0);
        }
        let header = layout.header();
        let card = layout.cards[0];
        let parts = [
            header.len(),
            usize::try_from(card.kv_bytes).map_err(|_| AppleRefusal::OutOfRange)?,
            usize::try_from(card.state_bytes).map_err(|_| AppleRefusal::OutOfRange)?,
        ];
        let page = held.page.as_ref().map(|page| page.bytes());
        let engine = &record.engine;
        copy_window(&parts, transfer.offset, destination, |part, at, into| {
            let piece: AppleResult<()> = match part {
                0 => header
                    .get(at..at + into.len())
                    .map(|from| into.copy_from_slice(from))
                    .ok_or(AppleRefusal::OutOfRange),
                1 => engine.read_prefix_kv(&held.blocks, at, into),
                _ => page
                    .and_then(|page| page.get(at..at + into.len()))
                    .map(|from| into.copy_from_slice(from))
                    .ok_or(AppleRefusal::OutOfRange),
            };
            piece.map_err(|refusal| std::io::Error::other(format!("{refusal:?}")))
        })
        .map_err(|_| AppleRefusal::MalformedStepPayload("an export window past its image"))?;
        Ok(length)
    }

    /// **`import_prefix`**: one window, in order, of an image for an empty seat. Every window but
    /// the one reaching the image's end answers 0; that one answers `positions` (the seat stands
    /// there as after an attach, its blocks its own) or 0 — an image that is not this model's for
    /// those positions, or no room, a miss with nothing moved. A seat holding positions, or a
    /// window out of order, is refused.
    pub fn import_prefix(
        &mut self,
        transfer: &PrefixTransferRepr,
        source: &[u8],
    ) -> AppleResult<u64> {
        let model = self.admit_transfer(transfer, source.len(), GroupFunction::ImportPrefix)?;
        let share = &transfer.share;
        let seat = slot(share.slot)?;
        // a seat a group 44 move holds is `BUSY` until the move is collected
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
        let device = &device_record.device;
        // a seat an enqueued step (group 35) names is `BUSY` until that step has run, as group 43's import
        if super::async_words::seat_in_flight(model, seat) {
            return Err(AppleRefusal::StillHeld(super::AppleHandleKind::Model));
        }
        let key = (share.slot, share.positions);
        let len = source.len() as u64;
        if transfer.offset == 0 {
            // a new image for the seat: what an earlier one mapped and did not complete goes back
            if let Some(earlier) = record.transfer.receiving.take() {
                abandon(&mut record.engine, device, &earlier)?;
            }
            if !record.engine.seat_stands_at(seat, 0) {
                return Err(AppleRefusal::MalformedStepPayload(
                    "an image is imported into a seat that holds positions or has a verify to commit",
                ));
            }
            let landing = begin_import(record, device, seat, share, transfer.image_bytes, source)?;
            let header_bytes = landing.1;
            record.transfer.receiving = Some(PendingImport {
                windows: ImportWindows::open(key, transfer.image_bytes),
                landing: landing.0,
                header_bytes,
            });
        }
        let taken = record.transfer.receiving.as_mut().and_then(|pending| {
            pending
                .windows
                .take(&key, transfer.image_bytes, transfer.offset, len)
        });
        let Some(offset) = taken else {
            // Nothing half-received is kept past a refusal.
            if let Some(earlier) = record.transfer.receiving.take() {
                abandon(&mut record.engine, device, &earlier)?;
            }
            return Err(AppleRefusal::MalformedStepPayload(
                "an import window out of order or past its image",
            ));
        };
        let positions = usize::try_from(share.positions).map_err(|_| AppleRefusal::OutOfRange)?;
        let Some(pending) = record.transfer.receiving.as_ref() else {
            return Ok(0);
        };
        // the window's body bytes go into the seat as they land, its blocks checked to be still the seat's
        if let Ok(blocks) = &pending.landing {
            let start = usize::try_from(offset).map_err(|_| AppleRefusal::OutOfRange)?;
            let from = start.max(pending.header_bytes);
            if from < start + source.len() {
                if !record
                    .engine
                    .seat_import_holds(seat, (0, positions), blocks)?
                {
                    record.transfer.receiving = None;
                    return Err(AppleRefusal::MalformedStepPayload(
                        "an import into a seat released or cut while its image was received",
                    ));
                }
                let written = record.engine.write_seat_body(
                    seat,
                    blocks,
                    from - pending.header_bytes,
                    &source[from - start..],
                );
                if let Err(error) = written {
                    // nothing half-written is kept: the blocks go back with the import
                    if let Some(earlier) = record.transfer.receiving.take() {
                        let _given_back = abandon(&mut record.engine, device, &earlier);
                    }
                    return Err(error);
                }
            }
        }
        if !pending.windows.complete() {
            return Ok(0);
        }
        let Some(pending) = record.transfer.receiving.take() else {
            return Ok(0);
        };
        match &pending.landing {
            Ok(blocks) => {
                if record
                    .engine
                    .finish_seat_import(device, seat, (0, positions), blocks)?
                {
                    Ok(share.positions)
                } else {
                    Err(AppleRefusal::MalformedStepPayload(
                        "an import into a seat released or cut while its image was received",
                    ))
                }
            }
            Err(missed) => {
                missed.note();
                Ok(0)
            }
        }
    }
}

/// **The handle's image an export gives**, or `None` for a miss: the handle must be held, its scope must admit the
/// asker, its positions must be the ones named, and the engine must transfer.
fn exported<'a>(
    shares: &'a BTreeMap<u64, SharedPrefix>,
    engine: &crate::platform::PlatformEngine,
    share: &PrefixShareRepr,
) -> Option<(&'a SharedPrefix, ImageLayout)> {
    let held = shares.get(&share.handle)?;
    let asking = (share.owner_tenant, share.owner_context);
    if !PrefixShareRepr::scope_admits(held.scope, held.owner, asking)
        || held.positions != share.positions
        || !engine.shares_prefixes()
        || engine.folds_recurrence() != held.page.is_some()
    {
        return None;
    }
    let block = crate::placement::METAL_BLOCK_POSITIONS;
    if held.blocks.len() as u64 * block != held.positions {
        return None;
    }
    let layout = expected_layout(engine, held.positions)?;
    let page = held.page.as_ref().map(|page| page.bytes());
    (page.map_or(0, <[u8]>::len) as u64 == layout.cards[0].state_bytes).then_some((held, layout))
}

/// **The layout this model writes for `positions` positions** (the shared form, one card), or `None` where it writes
/// no image for them: an engine that does not transfer, or a count that is not whole blocks.
pub(super) fn expected_layout(
    engine: &crate::platform::PlatformEngine,
    positions: u64,
) -> Option<ImageLayout> {
    let block = crate::placement::METAL_BLOCK_POSITIONS;
    if !engine.shares_prefixes() || positions == 0 || !positions.is_multiple_of(block) {
        return None;
    }
    let shape = engine.transfer_shape().ok()?;
    let (kind, state_bytes) = if engine.folds_recurrence() {
        (ENGINE_MIXED, engine.snapshot_page_bytes() as u64)
    } else {
        (ENGINE_DENSE, 0)
    };
    // a pool of ring lanes: every lane's blocks from the head a step at the image's end reads (ring images)
    let (lanes, blocks) = match engine.ring_image(usize::try_from(positions).ok()?) {
        Some((lanes, blocks)) => (lanes, blocks as u64),
        None => (Vec::new(), positions / block),
    };
    let kv_bytes = shape.block_pair_bytes()?.checked_mul(blocks)?;
    let layout = ImageLayout {
        engine: kind,
        positions,
        lanes,
        cards: vec![CardLayout {
            kv_bytes,
            state_bytes,
            key_block: shape.key_block,
            value_block: shape.value_block,
            layers: shape.layers,
            ring: 0,
        }],
    };
    layout.image_bytes()?;
    Some(layout)
}

/// **The first window of an import**: its header must be this model's layout for the positions named and the image
/// exactly that long; then the room is asked and the seat's blocks mapped. Answers where the bytes land and the
/// header's bytes.
fn begin_import(
    record: &mut super::EngineRecord,
    device: &crate::platform::PlatformDevice,
    seat: usize,
    share: &PrefixShareRepr,
    image_bytes: u64,
    first: &[u8],
) -> AppleResult<(Result<Vec<u32>, Missed>, usize)> {
    let engine = &record.engine;
    let Some(expected) = expected_layout(engine, share.positions) else {
        return Ok((
            Err(Missed::Other(
                "this model writes no image for those positions".to_owned(),
            )),
            0,
        ));
    };
    let header_bytes = expected.header_bytes();
    if let Some(form) = superseded_header(first) {
        return Ok((
            Err(Missed::Other(format!(
                "an image under the superseded header {form}"
            ))),
            header_bytes,
        ));
    }
    if ImageLayout::parse_header(first).as_ref() != Some(&expected)
        || expected.image_bytes() != Some(image_bytes)
    {
        return Ok((
            Err(Missed::Other(
                "the image is not this model's layout for its positions".to_owned(),
            )),
            header_bytes,
        ));
    }
    let Ok(positions) = usize::try_from(share.positions) else {
        return Ok((
            Err(Missed::Other(
                "the image's positions are past a word".to_owned(),
            )),
            header_bytes,
        ));
    };
    Ok((
        land(record, device, seat, positions, expected.cards[0].kv_bytes)?,
        header_bytes,
    ))
}

/// Gives back what an import that will not complete mapped into its seat, where it is still the seat's.
fn abandon(
    engine: &mut crate::platform::PlatformEngine,
    device: &crate::platform::PlatformDevice,
    pending: &PendingImport,
) -> AppleResult<()> {
    if let Ok(blocks) = &pending.landing {
        let (slot_id, positions) = pending.windows.key;
        let positions = usize::try_from(positions).map_err(|_| AppleRefusal::OutOfRange)?;
        engine.abandon_seat_import(device, slot(slot_id)?, (0, positions), blocks)?;
    }
    Ok(())
}

/// **How an import's room miss opens in the device's record** (the host's `import_miss_was_for_room` reads it: this
/// opening with `bytes_short=`, under a `MEMORY` code; AMD's wording, so the host's closed list holds one form).
pub(crate) const IMPORT_WAITS: &str = "the import waits: ";

/// How every other import miss opens (`OTHER`): one no room cures.
pub(crate) const IMPORT_MISSED: &str = "import-missed: ";

/// **Records an import's miss no room cures** (`OTHER`, [`IMPORT_MISSED`]): group 30's import, group 43's seat image
/// and group 16's unpark and restore all say why they answered nothing.
pub(super) fn note_missed(why: &str) {
    crate::reason::note(
        tenta_device::plugin::repr::RefusalReasonRepr::OTHER,
        &format!("{IMPORT_MISSED}{why}"),
    );
}

/// How an import that can never land opens (`OTHER`): every backend's sentence, the figures of
/// [`tenta_pool_runtime::ImportFit::detail`] after it.
pub(crate) const IMPORT_NEVER_FITS: &str = "import-never-fits: ";

/// **Records an import whose image can never be placed** (`OTHER`, [`IMPORT_NEVER_FITS`]) and answers whether it
/// did: an image of more blocks than the model could hold with every other holding of its account gone
/// ([`crate::seats::SeatPool::import_fit`]). No release, truncation or dropped prefix changes those figures, so
/// the host must not wait on room for it. Under one byte budget the pool's block count is its address range, so
/// this is the only test that sees an image past what `P` backs.
pub(super) fn note_never_fits(fit: &tenta_pool_runtime::ImportFit) -> bool {
    if !fit.never() {
        return false;
    }
    crate::reason::note(
        tenta_device::plugin::repr::RefusalReasonRepr::OTHER,
        &format!("{IMPORT_NEVER_FITS}{}", fit.detail()),
    );
    true
}

/// **Records an import's miss for want of room** (`MEMORY`, [`IMPORT_WAITS`] with `bytes_short=`): `blocks` the image
/// needs of a pool with `free`, each block `bytes` of the image over `blocks`. `what` names the image.
pub(super) fn note_waits(what: &str, blocks: u64, free: u64, bytes: u64) {
    let short = waits_short(blocks, free, bytes);
    let blocks = blocks.max(1);
    crate::reason::note(
        tenta_device::plugin::repr::RefusalReasonRepr::MEMORY,
        &format!(
            "{IMPORT_WAITS}the pool cannot give {what}'s {blocks} blocks now ({free} free) bytes_short={short}"
        ),
    );
}

/// The bytes a pool with `free` blocks is short of for an image of `blocks` blocks and `bytes` bytes: at least one
/// block's.
fn waits_short(blocks: u64, free: u64, bytes: u64) -> u64 {
    let blocks = blocks.max(1);
    blocks
        .saturating_sub(free)
        .max(1)
        .saturating_mul(bytes / blocks)
}

/// **Where an admitted import lands**: the seat's fresh blocks for its positions, mapped now; a pool without the room
/// is a miss with nothing mapped, named as room (with the bytes the pool is short of), as never fitting, or as past the
/// seat's window.
pub(super) fn land(
    record: &mut super::EngineRecord,
    device: &crate::platform::PlatformDevice,
    seat: usize,
    positions: usize,
    kv_bytes: u64,
) -> AppleResult<Result<Vec<u32>, Missed>> {
    // **Every miss says why in the device's record** (2026-11-19; AMD's f0a24a86c, NVIDIA's 4673315d8): the host
    // reads it right after the word, keeps a tier entry whose import missed only for want of room and forgets one
    // that can never land.
    if record.engine.admit_import(device, &[(seat, positions)])?
        && let Ok(blocks) = record
            .engine
            .begin_seat_import(device, seat, (0, positions))?
    {
        return Ok(Ok(blocks));
    }
    let blocks = (positions as u64)
        .div_ceil(crate::placement::METAL_BLOCK_POSITIONS)
        .max(1);
    let fit = record.engine.import_fit(blocks);
    if fit.never() {
        return Ok(Err(Missed::NeverFits(fit.detail())));
    }
    if record.engine.batch_room(&[(seat, positions)]) == crate::placement::BatchRoom::Never {
        return Ok(Err(Missed::Other(
            "the image does not fit the seat's window at any room".to_owned(),
        )));
    }
    let free = record.engine.seat_figures(seat)?.free_blocks;
    Ok(Err(Missed::Waits {
        blocks,
        free,
        bytes: kv_bytes,
    }))
}
