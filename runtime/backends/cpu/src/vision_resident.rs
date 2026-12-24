// =============================================================================
// File: vision_resident.rs
// Description: The CPU's resident vision tower (ADR-0065, profile kind 10): the begin-time charges of a qwen3vl-vision-tower manifest, the sealed model read in place from its arena with one shared row pool and one working window for every seat (none a seat), and the ABI 31 group 32 words over it with image windows (encode_features appending windows into the seat's range, get_cross_region, drop_cross), reserve_seat carving a seat's range, and the seat words.
// Example: let rows = encode_features(executable, &seat, &window)?;
// =============================================================================

//! **What this module is.** The plugin side of [`crate::vision_engine`]: the load path is the
//! shared resident one (`encoder_load`'s begin, write and seal, every chunk checked against the
//! manifest's leaves), and this module supplies what differs for profile kind 10 — the charges the
//! begin reserves, the model and seats the seal builds, and the words.
//!
//! **The served window is a patch count.** The policy's `selected_context` is the most patches one
//! window of this load holds (at most the block's `max_rows x 4`, 16,384 for Qwen 3.8); the one
//! working window is cut for it at the seal, and a larger window is refused by name. A seat's
//! region is a range of the one pool and holds at most the block's `max_rows` rows, so several
//! windows append to it.
//!
//! **Charges** (the encoder cache of vLLM: one fixed budget, none a slot). The workspace is the one
//! pool (`2 x max_rows x projection` `f32` values, the CPU text engines' activation type) and the
//! one working window ([`crate::vision_engine::VisionShape::window_bytes`]), both allocated at the
//! seal and charged once, whatever the seats; a seat costs nothing. `reserve_seat(rows)` carves the
//! seat's range now (the shortfall answered when no range fits, and the host waits); a window
//! without one carves its own or is refused `BUSY` `tower-region-exhausted`. The tower runs without
//! the backend's lock; two windows at once take the working window in turn, and one seat runs one
//! word at a time (it is claimed). The model's charge is the begin's: the weights arena, the
//! constants and the bookkeeping; the vectors and tables the seal copies out of the constants are
//! backed against it, and the seal then gives the constants span and its coverage map back, with
//! the span's charge and the map's share of the promise (`encoder_load::release_constants`).
//!
//! **`attach_tower`** (ABI 38 group 36, TF-P02-104 slice 4): a `qwen35-hybrid` paired with this
//! tower reads tower seat `s`'s rows from text seat `s` ([`crate::hybrid_words::attach_tower`]);
//! a pass claims the tower seats beside the text seats, and a region a text seat began to read
//! takes no further window (`BUSY`) until that seat is cut to nothing.

use crate::encoder_load::CpuResidentError;
use crate::executor::CpuBackend;
use crate::memory_budget::charge;
use crate::vision_engine::{
    CpuVisionSeat, VisionModel, VisionRefusal, VisionShape, VisionShared, VisionStore,
};
use std::sync::Arc;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    CROSS_REGION_FLAG_EMBEDDING_ROWS, CROSS_REGION_FLAG_IMAGE_WINDOWS,
    CROSS_REGION_FLAG_MULTI_WINDOW, CROSS_REGION_IMAGE_MAX_POSITIONS, CrossRegionRepr,
    ExecutableHandle, FeatureWindowInput, ModelSnapshotRepr, SeatContextRepr, SeatReservationRepr,
    WorkspacePolicyRepr,
};
use tenta_execution_artifact::{ExecutionManifest, ResidentProfileKind};

fn invalid(reason: impl Into<String>) -> CpuResidentError {
    CpuResidentError::invalid(reason)
}

/// **A tower's refusal as the word answers it.** An engine `Invalid` (the caller's grid or window, or a manifest that
/// does not match at the seal) keeps the code its own words name. `RowsPastTheRegion` is `INVALID` with the code `OTHER`
/// by rule: its sentence says "exceed", which the word rules read as memory, and the host waits for room on memory.
pub(crate) fn refused(error: VisionRefusal) -> CpuResidentError {
    match error {
        VisionRefusal::Busy(reason) => CpuResidentError::busy(reason),
        // the host matches the whole sentence and sends the same window again
        VisionRefusal::Stopped => CpuResidentError {
            rule: tenta_device::plugin::refusal::ReasonRule::Fixed(
                tenta_device::plugin::repr::RefusalReasonRepr::OTHER,
            ),
            ..CpuResidentError::busy(tenta_device::plugin::repr::TOWER_PASS_CUT)
        },
        VisionRefusal::Invalid(reason) => CpuResidentError::invalid(reason),
        VisionRefusal::RowsPastTheRegion(reason) => CpuResidentError {
            rule: tenta_device::plugin::refusal::ReasonRule::Fixed(
                tenta_device::plugin::repr::RefusalReasonRepr::OTHER,
            ),
            ..CpuResidentError::invalid(reason)
        },
    }
}

/// Whether a profile kind is the vision tower this module serves.
pub(crate) const fn is_vision(kind: ResidentProfileKind) -> bool {
    matches!(kind, ResidentProfileKind::QwenVisionTower)
}

/// **The geometry a manifest's tensors declare**, read before any chunk, held to the snapshot's
/// shape; the seal holds the admitted metadata's vision block to the same figures.
fn manifest_shape(
    manifest: &ExecutionManifest,
    s: &tenta_device::plugin::repr::ModelShapeRepr,
) -> Result<VisionShape, CpuResidentError> {
    let dimensions = |name: &str| -> Result<&[u64], CpuResidentError> {
        manifest
            .tensors
            .iter()
            .find(|tensor| tensor.name == name)
            .map(|tensor| tensor.dimensions.as_slice())
            .ok_or_else(|| invalid(format!("the vision manifest has no {name}")))
    };
    let pair = |name: &str| -> Result<(u64, u64), CpuResidentError> {
        match dimensions(name)? {
            [inner, outer] => Ok((*inner, *outer)),
            _ => Err(invalid(format!("{name} is not two-dimensional"))),
        }
    };
    let (patch, hidden) = match dimensions("v.patch_embd.weight")? {
        [p, q, 3, h] if p == q => (*p, *h),
        _ => {
            return Err(invalid(
                "v.patch_embd.weight is not [patch, patch, 3, hidden]",
            ));
        }
    };
    let (_, table) = pair("v.position_embd.weight")?;
    let side = table.isqrt();
    let (_, ffn) = pair("v.blk.0.ffn_up.weight")?;
    let (merged, output) = pair("mm.2.weight")?;
    let blocks = (0_u64..)
        .take_while(|block| {
            let name = format!("v.blk.{block}.ln1.weight");
            manifest.tensors.iter().any(|tensor| tensor.name == name)
        })
        .count() as u64;
    let width = |value: u64| usize::try_from(value).unwrap_or(usize::MAX);
    // the bounds first, so no figure below overflows: widths of at most 2^16, at most 256 blocks,
    // and an image of at most ABI 37's 4,096 rows of four patches
    if [hidden, ffn, output, patch, side]
        .iter()
        .any(|v| *v == 0 || *v > 1 << 16)
        || blocks == 0
        || blocks > 256
        || s.context == 0
        || s.context > 4 * u64::from(CROSS_REGION_IMAGE_MAX_POSITIONS)
        || !s.context.is_multiple_of(4)
        || s.query_heads == 0
        || side * side != table
        || side < 2
        || merged != 4 * hidden
        || s.hidden != hidden
        || s.feed_forward != ffn
        || s.layers != blocks
        || s.vocabulary != output
    {
        return Err(invalid(
            "the vision manifest's geometry and the snapshot's shape disagree",
        ));
    }
    Ok(VisionShape {
        hidden: width(hidden),
        heads: width(s.query_heads),
        ffn: width(ffn),
        blocks: width(blocks),
        patch_values: width(3 * patch * patch),
        position_side: width(side),
        output: width(output),
        max_rows: width(s.context / 4),
        epsilon: f32::from_bits(s.epsilon_bits),
        rope_theta: 0.0,
    })
}

/// **The page-charged bytes of a load's workspace for windows of up to `patches` patches**: the
/// one pool and the one working window, whatever the seats.
pub(crate) fn store_charge(
    shape: &VisionShape,
    patches: usize,
    page: u64,
) -> Result<u64, CpuResidentError> {
    charge(shape.pool_bytes(), page)
        .and_then(|pool| Ok(pool + charge(shape.window_bytes(patches), page)?))
        .map_err(|e| invalid(format!("{e:?}")))
}

/// **The workspace a vision tower load of `seats` seats and windows of up to `patches` patches holds** (the begin's
/// reservation, and the working-set word's answer beside the manifest, ABI 57): the one pool and the one working window
/// ([`store_charge`]) of the geometry the manifest declares, the same for any number of seats. No seat, or a window of
/// fewer than 4 patches or past the shape's most, is refused (the pool kind is [`begin_workspace`]'s to admit).
pub(crate) fn workspace_of(
    manifest: &ExecutionManifest,
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
    seats: u64,
    patches: u64,
    page: u64,
) -> Result<u64, CpuResidentError> {
    let declared = manifest_shape(manifest, shape)?;
    if seats == 0 || patches < 4 || patches > shape.context {
        return Err(invalid(
            "the vision tower's window is not one this backend serves (a seat, and 4 to the \
             block's most patches a window)",
        ));
    }
    store_charge(&declared, patches as usize, page)
}

/// **What a vision tower begin reserves for its workspace**: [`workspace_of`] its policy's seats and selected context.
/// Answers `(patches, workspace)`; `patches` is the policy's selected context, the most patches one window of this load
/// holds.
pub(crate) fn begin_workspace(
    manifest: &ExecutionManifest,
    snapshot: &ModelSnapshotRepr,
    policy: &WorkspacePolicyRepr,
    model: u64,
    room: u64,
    page: u64,
) -> Result<(u64, u64), CpuResidentError> {
    let patches = policy.selected_context;
    if !matches!(
        policy.pool_kind,
        WorkspacePolicyRepr::POOL_WHOLE
            | WorkspacePolicyRepr::POOL_FIT_DEVICE
            | WorkspacePolicyRepr::POOL_FIT_BUDGET
            // ABI 50: the tower's one pool and working window are the same for any number of
            // seats, so a seat holds no record of `P` and the ids cost nothing
            | WorkspacePolicyRepr::POOL_ONE_BUDGET
            // the host's pool of image rows, in rows (its tower plan: two maximal images), which
            // is the one pool this backend cuts whatever the policy; any other count is refused
            | WorkspacePolicyRepr::POOL_POSITIONS
    ) || (policy.pool_kind == WorkspacePolicyRepr::POOL_POSITIONS
        && policy.pool_value != manifest_shape(manifest, &snapshot.shape)?.pool_rows() as u64)
    {
        return Err(invalid(
            "the vision tower seat policy is not one this backend serves (whole, fit, one budget or \
             the pool of two maximal images in rows)",
        ));
    }
    let workspace = workspace_of(
        manifest,
        &snapshot.shape,
        u64::from(policy.seats),
        patches,
        page,
    )?;
    let limit = if policy.pool_kind == WorkspacePolicyRepr::POOL_FIT_BUDGET {
        room.min(policy.pool_value)
    } else {
        room
    };
    if model
        .checked_add(workspace)
        .is_none_or(|total| total > limit)
    {
        return Err(CpuResidentError::busy(
            "the vision tower, its pool and its working window exceed the available budget",
        ));
    }
    Ok((patches, workspace))
}

/// The sealed tower, its pool and working window, its (empty) seats, the workspace bytes the store
/// backs and the model bytes the seal copied.
pub(crate) type SealedVision = (
    Arc<VisionModel>,
    VisionStore,
    Vec<Option<CpuVisionSeat>>,
    u64,
    u64,
);

/// **The sealed tower, its store and its seats**: the model read in place from `weights`, the one
/// pool and working window for windows of up to `patches` patches, one empty seat per policy seat,
/// and the bytes the store backs. The block is held to the manifest's geometry and the store's
/// figure to the begin's reservation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn seal(
    metadata: &tenta_execution_artifact::ResidentMetadata,
    manifest: &ExecutionManifest,
    snapshot: &ModelSnapshotRepr,
    weights: &Arc<Vec<u8>>,
    constants: &[u8],
    seats: u32,
    patches: usize,
    reserved: u64,
    page: u64,
) -> Result<SealedVision, CpuResidentError> {
    let declared = manifest_shape(manifest, &snapshot.shape)?;
    let model = VisionModel::from_resident(metadata, weights, constants).map_err(refused)?;
    let shape = *model.shape();
    if (
        shape.hidden,
        shape.heads,
        shape.ffn,
        shape.blocks,
        shape.patch_values,
        shape.position_side,
        shape.output,
        shape.max_rows,
    ) != (
        declared.hidden,
        declared.heads,
        declared.ffn,
        declared.blocks,
        declared.patch_values,
        declared.position_side,
        declared.output,
        declared.max_rows,
    ) {
        return Err(invalid("the vision block and its manifest disagree"));
    }
    let backed = store_charge(&shape, patches, page)?;
    if backed > reserved {
        return Err(invalid(
            "the vision pool and working window exceed the reserved workspace",
        ));
    }
    let copied = charge(model.copied_bytes(), page).map_err(|e| invalid(format!("{e:?}")))?;
    let store = model.store(patches).map_err(refused)?;
    let mut prepared = Vec::new();
    prepared
        .try_reserve_exact(seats as usize)
        .map_err(|e| CpuResidentError::busy(e.to_string()))?;
    prepared.resize_with(seats as usize, || Some(CpuVisionSeat::default()));
    Ok((Arc::new(model), store, prepared, backed, copied))
}

/// The load of a tower seat, with its executable's binding checked when one is named.
fn vision_load(
    backend: &CpuBackend,
    executable: Option<ExecutableHandle>,
    seat: &SeatContextRepr,
    function: GroupFunction,
) -> Result<u64, CpuResidentError> {
    let load = crate::encoder_runtime::seat_load(backend, seat, function)?;
    if backend.residents().loads[&load].vision.is_none() {
        return Err(invalid("the seat's model is not a vision tower"));
    }
    if let Some(handle) = executable {
        let exe = crate::encoder_runtime::executable(backend, handle)?;
        if exe.invalidated || exe.model != Some((seat.model.0.raw, seat.workspace.0.raw)) {
            return Err(invalid("the executable is not bound to the seat's model"));
        }
    }
    Ok(load)
}

/// **A tower seat taken out of its row for work done without the backend's lock**: the row marks
/// it claimed, so its seat words and the model's and workspace's release answer `BUSY` until it is
/// put back, and the backend counts a request, so a drain waits for it.
struct VisionClaim {
    load: u64,
    slot: u32,
    model: Arc<VisionModel>,
    shared: Arc<VisionShared>,
    seat: CpuVisionSeat,
}

fn claim(backend: &mut CpuBackend, load: u64, slot: u32) -> Result<VisionClaim, CpuResidentError> {
    let row = backend
        .residents()
        .loads
        .get(&load)
        .ok_or_else(|| invalid("the vision load"))?;
    if row
        .claimed
        .get(slot as usize)
        .is_none_or(|claimed| *claimed)
    {
        return Err(CpuResidentError::busy("the vision seat is in use"));
    }
    backend.begin_encoder_request()?;
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| invalid("the vision load"))?;
    let shared = row
        .vision_store
        .as_ref()
        .map(|store| Arc::clone(store.shared()));
    let taken = row.vision.clone().zip(shared).zip(
        row.vision_seats
            .get_mut(slot as usize)
            .and_then(Option::take),
    );
    let Some(((model, shared), seat)) = taken else {
        backend.finish_encoder_request();
        return Err(CpuResidentError::busy("the vision seat is in use"));
    };
    if let Some(claimed) = row.claimed.get_mut(slot as usize) {
        *claimed = true;
    }
    Ok(VisionClaim {
        load,
        slot,
        model,
        shared,
        seat,
    })
}

fn restore(backend: &mut CpuBackend, claim: VisionClaim) {
    if let Some(row) = backend.residents_mut().loads.get_mut(&claim.load) {
        if let Some(home) = row.vision_seats.get_mut(claim.slot as usize) {
            *home = Some(claim.seat);
        }
        if let Some(claimed) = row.claimed.get_mut(claim.slot as usize) {
            *claimed = false;
        }
    }
    backend.finish_encoder_request();
}

/// The load's store, under the backend's lock.
fn store_mut(backend: &mut CpuBackend, load: u64) -> Result<&mut VisionStore, CpuResidentError> {
    backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .and_then(|row| row.vision_store.as_mut())
        .ok_or_else(|| invalid("the vision tower's store"))
}

/// Runs `work` on one seat, taken out of its row, and the load's store, and always puts the seat
/// back: for the short words, under the caller's hold of the backend.
fn with_seat<T>(
    backend: &mut CpuBackend,
    load: u64,
    slot: u32,
    work: impl FnOnce(&mut VisionStore, &mut CpuVisionSeat) -> T,
) -> Result<T, CpuResidentError> {
    let mut claim = claim(backend, load, slot)?;
    let answer = store_mut(backend, load).map(|store| work(store, &mut claim.seat));
    restore(backend, claim);
    answer
}

/// **`reserve_seat`** on a tower seat (group 15): `positions` is the rows the request's images
/// hold; the seat's range of the one pool is exactly that from now, or the shortfall is answered
/// (`granted` 0, the rows wanted and the longest free run, the pool's rows for a request larger
/// than the pool) with nothing moved. Zero gives an empty seat's range back.
pub(crate) fn reserve(
    backend: &mut CpuBackend,
    seat: &SeatContextRepr,
    positions: u64,
) -> Result<SeatReservationRepr, CpuResidentError> {
    let load = vision_load(backend, None, seat, GroupFunction::ReserveSeat)?;
    let rows = usize::try_from(positions).unwrap_or(usize::MAX);
    let short = with_seat(backend, load, seat.slot, |store, held| {
        store.reserve(held, rows)
    })?;
    let (granted, wanted, available) = match short {
        None => (1, positions, 0),
        Some((wanted, room)) => (0, wanted as u64, room as u64),
    };
    Ok(SeatReservationRepr {
        struct_size: std::mem::size_of::<SeatReservationRepr>(),
        granted,
        prompt_word: 0,
        blocks_wanted: wanted,
        blocks_available: available,
    })
}

/// **`encode_features`** (ABI 31, function 480, with an image window since ABI 37): the seat is
/// claimed and the window's destination planned under the lock (every refusal there, nothing
/// moved), the tower runs without it in the load's one working window, and the seat is settled
/// and put back. Answers the rows the window added. **A window with a cut budget** (ABI 91) may stop at a block's end: the
/// ordinary `BUSY` recorded [`tenta_device::plugin::repr::TOWER_PASS_CUT`], the seat as it was, and the same window goes on.
/// A tower whose work panicked leaves the seat holding nothing (`PANIC`).
pub(crate) fn encode_features(
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    window: &FeatureWindowInput<'_>,
) -> Result<u64, CpuResidentError> {
    let (mut claim, plan) = {
        let mut backend = crate::executor::backend();
        let load = vision_load(
            &backend,
            Some(executable),
            seat,
            GroupFunction::EncodeFeatures,
        )?;
        // **A region a paired text seat began to read takes no further window** (ABI 38, ADR-0065
        // §3): appending ends with the first prompt word that consumes a row
        if crate::hybrid_words::tower_seat_consumed(&backend, load, seat.slot) {
            return Err(CpuResidentError::busy(
                "a prompt word consumed this region's rows: no window is appended after it",
            ));
        }
        let mut claim = claim(&mut backend, load, seat.slot)?;
        let planned = store_mut(&mut backend, load).and_then(|store| {
            store
                .plan(claim.model.shape(), &mut claim.seat, window)
                .map_err(refused)
        });
        match planned {
            Ok(plan) => (claim, plan),
            Err(error) => {
                restore(&mut backend, claim);
                return Err(error);
            }
        }
    };
    let (model, shared) = (Arc::clone(&claim.model), Arc::clone(&claim.shared));
    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        model.run(&shared, seat.slot, plan, window)
    }))
    .ok();
    let mut backend = crate::executor::backend();
    if let Ok(store) = store_mut(&mut backend, claim.load) {
        store.settle(
            &mut claim.seat,
            plan,
            (window.grid_width, window.grid_height),
            ran == Some(true),
        );
        if ran.is_none() {
            empty(store, &mut claim.seat, seat.slot);
        }
    }
    restore(&mut backend, claim);
    match ran {
        Some(true) => Ok(plan.added as u64),
        Some(false) => Err(refused(VisionRefusal::Stopped)),
        None => Err(CpuResidentError::panicked(
            "the vision tower panicked; the seat holds nothing",
        )),
    }
}

/// **`get_cross_region`** (ABI 31, function 481): rows of the projection's width, several windows
/// to a region, image windows of the tower's patch vector up to the load's patches.
pub(crate) fn get_cross_region(
    backend: &CpuBackend,
    seat: &SeatContextRepr,
) -> Result<CrossRegionRepr, CpuResidentError> {
    let load = vision_load(backend, None, seat, GroupFunction::GetCrossRegion)?;
    let row = &backend.residents().loads[&load];
    let model = row
        .vision
        .as_ref()
        .ok_or_else(|| invalid("the vision model"))?;
    let facts = model.cross_region(row.positions);
    Ok(CrossRegionRepr {
        struct_size: std::mem::size_of::<CrossRegionRepr>(),
        needs_cross: 1,
        bins: facts.bins,
        frames: facts.frames,
        cross_positions: facts.cross_positions,
        bytes: facts.bytes,
        flags: CROSS_REGION_FLAG_EMBEDDING_ROWS
            | CROSS_REGION_FLAG_MULTI_WINDOW
            | CROSS_REGION_FLAG_IMAGE_WINDOWS,
        row_width: facts.row_width,
    })
}

/// The seat's rows, windows and range given back, and a window of the seat's the tower stopped in given up.
fn empty(store: &mut VisionStore, held: &mut CpuVisionSeat, slot: u32) {
    store.release(held);
    store.shared().give_up(slot);
}

/// **`drop_cross`** (ABI 31, function 482): the seat's rows and windows released and its range
/// given back to the pool ([`empty`]).
pub(crate) fn drop_cross(
    backend: &mut CpuBackend,
    seat: &SeatContextRepr,
) -> Result<(), CpuResidentError> {
    let load = vision_load(backend, None, seat, GroupFunction::DropCross)?;
    with_seat(backend, load, seat.slot, |store, held| {
        empty(store, held, seat.slot)
    })
}

/// **The seat words on a tower seat**: a tower seat holds no positions, so a truncation to zero
/// keeps its rows and any other is refused; a release drops its rows. Answers zero.
pub(crate) fn clear(
    backend: &mut CpuBackend,
    seat: &SeatContextRepr,
    function: GroupFunction,
    positions: u64,
) -> Result<u64, CpuResidentError> {
    let load = vision_load(backend, None, seat, function)?;
    if function != GroupFunction::ReleaseSeat && positions != 0 {
        return Err(invalid("a vision tower seat holds no positions"));
    }
    with_seat(backend, load, seat.slot, |store, held| {
        if function == GroupFunction::ReleaseSeat {
            empty(store, held, seat.slot);
        }
    })?;
    if let Some(row) = backend.residents_mut().loads.get_mut(&load)
        && let (Some(promise), Some(blocks)) = (
            row.promises.get_mut(seat.slot as usize),
            row.held.get_mut(seat.slot as usize),
        )
    {
        *promise = 0;
        *blocks = 0;
    }
    Ok(0)
}

/// Whether the seat's model is a vision tower.
pub(crate) fn is_vision_seat(backend: &CpuBackend, seat: &SeatContextRepr) -> bool {
    backend
        .residents()
        .models
        .get(&seat.model.0.raw)
        .and_then(|load| backend.residents().loads.get(load))
        .is_some_and(|row| row.vision.is_some())
}

/// **A vision tower's cache bytes**: the one pool, as the seal allocated it, whatever the seats;
/// `None` for every other model.
pub(crate) fn region_bytes(row: &crate::encoder_load::CpuResidentLoad) -> Option<u64> {
    let model = row.vision.as_ref()?;
    Some(model.shape().pool_bytes())
}

#[cfg(test)]
#[path = "vision_resident_tests.rs"]
pub(crate) mod tests;
