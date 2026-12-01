// =============================================================================
// File: post_norm_resident.rs
// Description: The CPU's resident post-norm encoder (profile kind 15, ADR-0043 amendment of 2026-12-01): the begin-time charge of one encode's working rows, the sealed model read in place from its arena, and the encode word's claim and answers (the first, the last or the mean hidden row of a sequence).
// Example: let row = answer(&model, &tokens, ENCODE_OUTPUT_FIRST_HIDDEN, &mut out)?;
// =============================================================================

//! **What this module is.** The plugin side of [`crate::post_norm_engine`]: the load is the shared resident one
//! (`encoder_load`'s begin, write and seal, every chunk checked against the manifest's leaves), and this module supplies
//! what differs for profile kind 15: the workspace the begin reserves, the model the seal builds and the encode word's
//! claim and answers.
//!
//! **Charges.** The model's charge is the begin's: the weights arena (every matrix and both tables, read in place), the
//! constants and the bookkeeping; the vectors the seal copies out of the constants are backed against it, and the seal
//! then gives the constants span back (`encoder_load::release_constants`). The workspace is the working rows of one
//! encode at the load's window ([`working_bytes`]), backed at the seal, whatever the seats: the engine allocates them a
//! call, and **one encode of a load runs at a time** (a second is answered `BUSY`, as a text encoder with every request
//! scratch taken is), so the rows in use never pass the charge. A seat holds nothing between calls.
//!
//! **Answers.** The engine answers every hidden row of one sequence; the word keeps the first (`ENCODE_OUTPUT_FIRST_HIDDEN`,
//! the `<s>` a sequence classifier reads), the last (`ENCODE_OUTPUT_HIDDEN`) or their mean over every position
//! (`ENCODE_OUTPUT_MEAN_HIDDEN`, each column summed in `f64` in ascending position order and rounded once, as the text
//! encoders' mean). There is no vocabulary head, so selected logits are refused. Each sequence is encoded alone, so its
//! answer is the same bits alone and beside any other.

use crate::encoder_load::CpuResidentError;
use crate::executor::CpuBackend;
use crate::memory_budget::charge;
use crate::post_norm_engine::{PostNormModel, PostNormRefusal};
use std::sync::Arc;
use tenta_device::plugin::groups::GroupFunction;
use tenta_device::plugin::repr::{
    ENCODE_OUTPUT_FIRST_HIDDEN, ENCODE_OUTPUT_HIDDEN, ENCODE_OUTPUT_MEAN_HIDDEN, ExecutableHandle,
    ModelShapeRepr, ModelSnapshotRepr, SeatContextRepr, WorkspacePolicyRepr,
};
use tenta_execution_artifact::ResidentProfileKind;

fn invalid(reason: impl Into<String>) -> CpuResidentError {
    CpuResidentError::invalid(reason)
}

/// Whether a profile kind is the post-norm encoder this module serves.
pub(crate) const fn is_post_norm(kind: ResidentProfileKind) -> bool {
    matches!(kind, ResidentProfileKind::PostNormEncoder)
}

/// **An engine refusal as the words answer it**: the caller's input or the image (`INVALID`), memory (`BUSY`).
pub(crate) fn refused(error: PostNormRefusal) -> CpuResidentError {
    match error {
        PostNormRefusal::Invalid(reason) => invalid(reason),
        PostNormRefusal::Busy(reason) => CpuResidentError::busy(reason),
    }
}

/// The bytes a position of one encode takes beside its `f32` rows: the product's row locks (`Mutex<&mut [f32]>`, 24
/// bytes on a 64-bit host), its task list's share and the word's copy of the token id, rounded up.
const POSITION_BOOKKEEPING_BYTES: u64 = 64;

/// **The working rows of one encode of `positions` tokens**, unrounded, or `None` past sixty-four bits. In `f32` values
/// of `n` positions, width `h`, feed-forward `f` and `heads` heads, as [`PostNormModel::encode`] holds them at its peak
/// (the feed-forward's up product):
///
/// - `6 n h`: the residual stream, the query, key and value rows, the attention's context and its heads' outputs;
/// - `n f`: the feed-forward's wide rows;
/// - `n max(f, h)` rounded to the product's band of 64 rows: the product's banded output
///   ([`crate::vision_engine::f32_product_rows`]);
/// - `3 h`: the embedding sum, the position row and the norm's row;
/// - `heads n`: the attention's scores, one row a head's task at most;
///
/// and [`POSITION_BOOKKEEPING_BYTES`] a position.
pub(crate) fn working_bytes(shape: &ModelShapeRepr, positions: u64) -> Option<u64> {
    let (n, h, f, heads) = (
        positions,
        shape.hidden,
        shape.feed_forward,
        shape.query_heads,
    );
    let band = u64::try_from(crate::vision_engine::BAND_ROWS).ok()?;
    let banded = f.max(h).checked_next_multiple_of(band)?.checked_mul(n)?;
    let values = n
        .checked_mul(h)?
        .checked_mul(6)?
        .checked_add(n.checked_mul(f)?)?
        .checked_add(banded)?
        .checked_add(h.checked_mul(3)?)?
        .checked_add(heads.checked_mul(n)?)?;
    values
        .checked_mul(4)?
        .checked_add(n.checked_mul(POSITION_BOOKKEEPING_BYTES)?)
}

/// **The workspace of a post-norm load whose window is `positions`**: [`working_bytes`], page charged.
///
/// # Errors
///
/// `INVALID` where the figures overflow or the page is not a power of two.
pub(crate) fn workspace_charge(
    shape: &ModelShapeRepr,
    positions: u64,
    page: u64,
) -> Result<u64, CpuResidentError> {
    let bytes = working_bytes(shape, positions)
        .ok_or_else(|| invalid("the post-norm encoder's working rows overflow"))?;
    charge(bytes, page).map_err(|e| invalid(format!("{e:?}")))
}

/// **What a post-norm begin reserves for its workspace**: `(positions, workspace)`, the window the policy selected (the
/// begin has cut it to the encoders' 8,192) and [`workspace_charge`] at it. A policy of no seat or a pool of positions
/// (the encoder holds none between calls) is refused by name; the model and the workspace past the room are `BUSY`.
pub(crate) fn begin_workspace(
    snapshot: &ModelSnapshotRepr,
    policy: &WorkspacePolicyRepr,
    model: u64,
    room: u64,
    page: u64,
) -> Result<(u64, u64), CpuResidentError> {
    if policy.seats == 0
        || !matches!(
            policy.pool_kind,
            WorkspacePolicyRepr::POOL_WHOLE
                | WorkspacePolicyRepr::POOL_FIT_DEVICE
                | WorkspacePolicyRepr::POOL_FIT_BUDGET
                // ABI 50: a seat holds no record of `P`; the workspace is the one encode's rows
                | WorkspacePolicyRepr::POOL_ONE_BUDGET
        )
    {
        return Err(invalid(
            "the post-norm encoder's seat policy is not one this backend serves (a seat, and whole, fit or one \
             budget: it holds no positions between calls)",
        ));
    }
    let positions = policy.selected_context;
    let workspace = workspace_charge(&snapshot.shape, positions, page)?;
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
            "the post-norm encoder and one encode's working rows exceed the available budget",
        ));
    }
    Ok((positions, workspace))
}

/// **The sealed encoder**: the model read in place from `weights`, its shape held to the snapshot's, the workspace one
/// encode at `positions` backs (held to the begin's `reserved`) and the page-charged bytes the model copied out of the
/// constants. Answers `(model, workspace backed, copied)`.
///
/// # Errors
///
/// The engine's refusal of the image, a block that disagrees with the snapshot, or a workspace past the reservation.
pub(crate) fn seal(
    metadata: &tenta_execution_artifact::ResidentMetadata,
    snapshot: &ModelSnapshotRepr,
    weights: &Arc<Vec<u8>>,
    constants: &[u8],
    positions: usize,
    reserved: u64,
    page: u64,
) -> Result<(Arc<PostNormModel>, u64, u64), CpuResidentError> {
    let model = PostNormModel::from_resident(metadata, weights, constants).map_err(refused)?;
    let shape = *model.shape();
    let s = &snapshot.shape;
    if (
        shape.hidden as u64,
        shape.heads as u64,
        shape.feed_forward as u64,
        shape.layers as u64,
        shape.positions as u64,
        shape.vocabulary as u64,
    ) != (
        s.hidden,
        s.query_heads,
        s.feed_forward,
        s.layers,
        s.context,
        s.vocabulary,
    ) || positions > shape.positions
    {
        return Err(invalid(
            "the post-norm block and the snapshot's shape disagree",
        ));
    }
    let backed = workspace_charge(s, positions as u64, page)?;
    if backed > reserved {
        return Err(invalid(
            "the post-norm encoder's working rows exceed the reserved workspace",
        ));
    }
    let copied = charge(model.copied_bytes(), page).map_err(|e| invalid(format!("{e:?}")))?;
    Ok((Arc::new(model), backed, copied))
}

/// **One encode's claim of a post-norm seat**: the seat marked claimed (its words and the model's release answer `BUSY`
/// until [`restore`]), the backend counting a request (a drain waits for it), and the model the encode runs without the
/// backend's lock.
pub(crate) struct PostNormClaim {
    pub load: u64,
    pub slot: usize,
    pub model: Arc<PostNormModel>,
}

/// **Claims `seat` of a post-norm load for one encode**: the executable bound to the seat's model, the seat vacant and
/// no other encode of the load running (its one working set is the workspace's; a second is `BUSY` and may be retried).
///
/// # Errors
///
/// `INVALID` for an association the seat or the executable does not hold, `BUSY` for a seat or a working set in use.
pub(crate) fn claim(
    backend: &mut CpuBackend,
    handle: ExecutableHandle,
    seat: &SeatContextRepr,
) -> Result<PostNormClaim, CpuResidentError> {
    let load = crate::encoder_runtime::seat_load(backend, seat, GroupFunction::Encode)?;
    let exe = crate::encoder_runtime::executable(backend, handle)?;
    if exe.invalidated {
        return Err(invalid("CPU encoder executable invalidated"));
    }
    if exe.model != Some((seat.model.0.raw, seat.workspace.0.raw))
        || exe.security != Some(seat.security)
    {
        return Err(invalid("CPU encoder executable seat binding"));
    }
    backend.admit_memory_growth()?;
    let row = &backend.residents().loads[&load];
    let model = row
        .post_norm
        .clone()
        .ok_or_else(|| invalid("the seat's model is not a post-norm encoder"))?;
    let slot = seat.slot as usize;
    if row.claimed[slot] || row.held[slot] != 0 {
        return Err(CpuResidentError::busy("CPU encoder requires a vacant seat"));
    }
    if row.claimed.iter().any(|claimed| *claimed) {
        return Err(CpuResidentError::busy(
            "the post-norm encoder's working rows are in use by another encode",
        ));
    }
    backend.begin_encoder_request()?;
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&load)
        .ok_or_else(|| invalid("CPU encoder load"))?;
    row.claimed[slot] = true;
    Ok(PostNormClaim { load, slot, model })
}

/// **The claim given back**: the seat vacant again, holding nothing, and the request counted out.
///
/// # Errors
///
/// `INVALID` where the claimed load is gone.
pub(crate) fn restore(
    backend: &mut CpuBackend,
    claim: PostNormClaim,
) -> Result<(), CpuResidentError> {
    let row = backend
        .residents_mut()
        .loads
        .get_mut(&claim.load)
        .ok_or_else(|| invalid("CPU encoder claimed load disappeared"))?;
    row.claimed[claim.slot] = false;
    row.held[claim.slot] = 0;
    row.promises[claim.slot] = 0;
    row.occupancy[claim.slot] = u64::MAX;
    backend.finish_encoder_request();
    Ok(())
}

/// **One input's answer into `into`** (exactly the hidden width): the sequence encoded alone, then its first row, its
/// last row or the mean of its rows, by `output`.
///
/// # Errors
///
/// The engine's refusal (a token past the vocabulary or a sequence past the table, `INVALID`; memory, `BUSY`), an output
/// code this model has no answer for, or a destination of another width (`INVALID`).
pub(crate) fn answer(
    model: &PostNormModel,
    tokens: &[u32],
    output: u32,
    into: &mut [f32],
) -> Result<(), CpuResidentError> {
    let h = model.shape().hidden;
    if into.len() != h {
        return Err(invalid("a post-norm answer is one hidden row"));
    }
    let hidden = model.encode(tokens).map_err(refused)?;
    let n = hidden.len() / h;
    match output {
        ENCODE_OUTPUT_FIRST_HIDDEN => into.copy_from_slice(&hidden[..h]),
        ENCODE_OUTPUT_HIDDEN => into.copy_from_slice(&hidden[(n - 1) * h..]),
        ENCODE_OUTPUT_MEAN_HIDDEN => {
            for (column, to) in into.iter_mut().enumerate() {
                let sum: f64 = hidden
                    .chunks_exact(h)
                    .map(|row| f64::from(row[column]))
                    .sum();
                *to = (sum / n as f64) as f32;
            }
        }
        _ => {
            return Err(invalid(
                "a post-norm encoder has no vocabulary head: it answers hidden rows only",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "post_norm_resident_tests.rs"]
mod tests;
