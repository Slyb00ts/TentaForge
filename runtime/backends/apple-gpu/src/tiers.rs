// =============================================================================
// File: tiers.rs
// Description: One memory and the disk on the Metal backend (ADR-0040 and its amendment of
//              2026-10-06): the group-19 window report off a manifest, the shared plan of which top
//              layers stream from a spill file read off it, and the Apple GPU's own rules beside it.
// Example: let plan = tiers::plan(&manifest, weights_span, arena_bytes, &tiers, on_device, page)?;
// =============================================================================

//! **One memory, so the "host" tier is the window and the tail.** An Apple GPU reads the memory the
//! CPU does. When a model's weights pass what that memory holds, the top layers stream from an
//! unnamed spill file (`tenta_spill::SpillFile`) through two staging slots; the window (the slots; a
//! layer is read straight into its slot) and the tail (the output head, the embedding and anything
//! past the last layer, which never streams) are charged against the same memory as the resident
//! layers. The host carved them out before the load (`tenta_serving::placement`), and hands the
//! backend exactly `window + tail` as the ceiling of `WeightTiersRepr::host_bytes`.
//!
//! **The decision is the shared one.** Which layers stream is `tenta_placement_host::weight_tiers`
//! over the layers' units ([`tenta_schedule::manifest::layer_unit_starts`]), the ceiling the policy
//! leaves the resident weights, and the host's two ceilings — the decision the AMD backend makes.
//!
//! **Where the bytes go.** The arena keeps its offsets; it is cut into a resident buffer holding
//! everything below the streamed run (`[0, run start)`) and a tail buffer holding everything past
//! it (the tail of the weights span and the constants span). A write into the run goes to the spill
//! file at its unit's page-aligned place, after its leaves were checked as every write is
//! (`crate::model_load`); the engine reads a streamed layer only from a staging slot whose every
//! leaf was compared with the manifest again, where it was read (`tenta_spill::stage_in_place`).
//!
//! **The plan, the arena and the driver are the shared ones** (`tenta_pool_runtime::weights`,
//! ADR-0069): this file reads them off a manifest and keeps the Apple GPU's rules beside them (the
//! resident ceiling, which engines stream).

use crate::refusal::{AppleRefusal, AppleResult};
use std::num::NonZeroUsize;
use tenta_device::plugin::repr::{
    KvBlockBytesRepr, PlacementCapabilitiesRepr, StreamingWindowRepr, WeightTiersRepr,
    WorkingSetRepr, WorkspacePolicyRepr,
};
use tenta_execution_artifact::ExecutionManifest;
use tenta_placement_host::{KvPoolSize, WeightsOnCard, WeightsSplit, WindowShape};
use tenta_pool_runtime::weights::{self, PlanAsk, WeightPlan};
use tenta_schedule::manifest::{SPAN_WEIGHTS, layer_unit_starts, resident_tail};
use tenta_spill::{STAGING_SLOTS, StagedTensor};

/// A manifest the window cannot be read off: refused `INVALID`.
fn unreadable(error: &std::io::Error) -> AppleRefusal {
    AppleRefusal::ModelManifest(error.to_string())
}

/// The layers' unit starts of a manifest (one a layer, then the tail's start).
fn unit_starts(manifest: &ExecutionManifest) -> AppleResult<Vec<u64>> {
    layer_unit_starts(&manifest.tensors).map_err(|error| unreadable(&error))
}

/// **What of the one memory the resident layers may take when the top layers stream** (the ADR-0040
/// amendment of 2026-10-06, point 2): the host's own weight fit over this backend's reports —
/// `--weights-on-card` capped at the arena, or what the device has free once the engine's working
/// set is open, less the headroom and the smallest cache a server answers in — less the window and
/// the tail (`host_bytes`), which the same memory holds. **One rule on both sides**:
/// `tenta_serving::placement::disk_tier_of_reports` carves the same two figures out of the same
/// split, and `tiers_tests` holds the two answers equal for both policies.
///
/// # Errors
///
/// `WeightTiers` when the window and the tail leave no resident byte, or the reports cannot be
/// read as a split (no granule, a pool block that is not the report's).
pub(crate) fn resident_ceiling(
    policy: &WorkspacePolicyRepr,
    report: &PlacementCapabilitiesRepr,
    blocks: &KvBlockBytesRepr,
    working: &WorkingSetRepr,
    arena: u64,
    host_bytes: u64,
) -> AppleResult<u64> {
    let refuse = |why: String| AppleRefusal::WeightTiers(why);
    let ask = match policy.weights_on_card_kind {
        WorkspacePolicyRepr::WEIGHTS_WHOLE => WeightsOnCard::Whole,
        WorkspacePolicyRepr::WEIGHTS_AT_MOST => WeightsOnCard::AtMost(policy.weights_on_card_value),
        _ => WeightsOnCard::Fit,
    };
    let pool = match policy.pool_kind {
        WorkspacePolicyRepr::POOL_POSITIONS => {
            KvPoolSize::Positions(usize::try_from(policy.pool_value).unwrap_or(usize::MAX))
        }
        WorkspacePolicyRepr::POOL_FIT_DEVICE => KvPoolSize::FitDevice,
        // one budget (ABI 50): `P` is what the pool and every record a sequence holds may take
        WorkspacePolicyRepr::POOL_FIT_BUDGET | WorkspacePolicyRepr::POOL_ONE_BUDGET => {
            KvPoolSize::FitBudget(policy.pool_value)
        }
        _ => KvPoolSize::Whole,
    };
    let granule = std::num::NonZeroU64::new(report.allocation_granule)
        .ok_or_else(|| refuse("the device reports no allocation granule".to_owned()))?;
    let whole = |positions: u64| {
        usize::try_from(positions)
            .ok()
            .and_then(NonZeroUsize::new)
            .ok_or_else(|| refuse(format!("a window of {positions} positions")))
    };
    let shape = WindowShape::new(
        whole(report.block_positions)?,
        whole(report.prefill_chunk_positions)?,
    );
    let layers = usize::try_from(blocks.cache_layers).unwrap_or(usize::MAX);
    // The floor counts the one seat a server must answer in, whatever the id range (ADR-0067): this
    // backend hands its seats out on demand, so `policy.seats` is an id bound and no reservation.
    let seats = 1;
    let cache = tenta_placement_host::smallest_serving_cache(
        seats,
        shape,
        shape.prefill_chunk(),
        granule,
        layers,
        |count| {
            let run = |per_block: u64, slack: u64| {
                per_block
                    .checked_mul(count as u64)
                    .and_then(|bytes| bytes.checked_add(slack))
            };
            run(blocks.key_bytes_per_block, blocks.key_slack_bytes)
                .zip(run(blocks.value_bytes_per_block, blocks.value_slack_bytes))
                .ok_or_else(|| std::io::Error::other("a pool block cost past sixty-four bits"))
        },
    )
    .map_err(|error| refuse(error.to_string()))?;
    // What the device has once the working set is open, charged as the host charges it
    let card_now = report
        .device_free
        .saturating_sub(charged_as_the_host_charges(working, granule.get()));
    let split = WeightsSplit::predicted(
        ask,
        pool,
        arena,
        card_now,
        working.budgeted,
        granule,
        report.driver_headroom,
        cache,
    );
    split
        .carved(host_bytes)
        .map(WeightsSplit::on_device)
        .ok_or_else(|| {
            refuse(format!(
                "the one memory keeps {} bytes of the weights, and the window and the tail take \
                 {host_bytes} of the same memory",
                split.on_device()
            ))
        })
}

/// **What the host charges a working set on the device** (`tenta_serving::placement::charged_working_set`, held to it by
/// `tiers_tests`): its budget figure where it prices more than the bytes (this backend answers it as what Metal allocates,
/// every buffer in whole pages), else the bytes with a granule an allocation past them.
pub(crate) fn charged_as_the_host_charges(working: &WorkingSetRepr, granule: u64) -> u64 {
    if working.budgeted > working.bytes {
        return working.budgeted;
    }
    working
        .allocations
        .saturating_mul(granule)
        .saturating_add(working.bytes)
}

/// **ABI 19 group 19's window report for a manifest** (ADR-0040): `slots` staging slots of the
/// widest layer, each a whole `page` (a layer is read straight into its slot); the units are the
/// layers; the resident bytes are the manifest's tail. This backend stages through
/// [`STAGING_SLOTS`] slots and answers for no other count.
///
/// **A manifest whose engine holds every layer in memory has no window** (TF-P02-077 review M-5):
/// a speech model's or a vision tower's schedule streams none, so the question is refused by
/// name before any load (the dense and the hybrid engine stream). The host reads the refusal as "no disk tier" and refuses a model the
/// device's memory cannot hold whole with its own figures, before a byte is uploaded.
pub(crate) fn streaming_window(
    manifest: &ExecutionManifest,
    slots: u64,
    page: u64,
) -> AppleResult<StreamingWindowRepr> {
    refuse_streaming_a_resident_engine(manifest.schedule_class)?;
    refuse_streaming_a_resident_profile(&manifest.profile.name)?;
    if slots != STAGING_SLOTS as u64 {
        return Err(AppleRefusal::NotComputed(format!(
            "this backend stages streamed layers through {STAGING_SLOTS} slots and answers for no \
             other window; {slots} was asked for"
        )));
    }
    let starts = unit_starts(manifest)?;
    let (tail, end) = resident_tail(&manifest.tensors).map_err(|error| unreadable(&error))?;
    let window = weights::window(&starts, end - tail, page).map_err(|error| unreadable(&error))?;
    Ok(StreamingWindowRepr {
        struct_size: std::mem::size_of::<StreamingWindowRepr>(),
        slots: window.slots,
        unit_bytes: window.unit_bytes,
        window_bytes: window.window_bytes,
        units: window.units,
        resident_bytes: window.resident_bytes,
    })
}

/// **A whole-input encoder streams nothing**: its engine holds every layer in memory, and its shape,
/// not its schedule class, is what names it (an encoder's manifest is of the mixed or the dense
/// class), so the window question and `set_weight_tiers` refuse it by name with the shape in hand.
pub(crate) fn refuse_streaming_an_encoder(
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
) -> AppleResult<()> {
    if crate::encoder_layout::EncoderFamily::of(shape).is_none() {
        return Ok(());
    }
    Err(AppleRefusal::NotComputed(
        "a whole-input encoder runs on a Metal engine that holds every layer in memory and \
         streams none: an encoder past the device's memory is not run by this backend"
            .to_owned(),
    ))
}

/// **A profile whose engine reads its planes in place streams none**: the post-norm encoder (kind 15,
/// `crate::post_norm`) and Gemma 4's program of the dense engine (kind 16, whose walk reads no staging slot yet). A host
/// that asked the window or set a disk tier on one is refused by name before the arena is placed, as an encoder is.
pub(crate) fn refuse_streaming_a_resident_profile(profile: &str) -> AppleResult<()> {
    if profile == tenta_execution_artifact::POST_NORM_PROFILE_NAME {
        return Err(AppleRefusal::NotComputed(
            "a post-norm encoder reads its planes in place and streams none: one past the device's memory is not run \
             by this backend"
                .to_owned(),
        ));
    }
    if profile == tenta_execution_artifact::GEMMA4_TEXT_PROFILE_NAME {
        return Err(AppleRefusal::NotComputed(format!(
            "{}: a Gemma 4 text model past the device's memory is not run by this backend",
            crate::refusal::STREAMED_GEMMA4
        )));
    }
    Ok(())
}

/// **The dense and the hybrid engine stream layers**: a manifest of another schedule class (a speech
/// model's, a vision tower's), whose engine holds every layer in memory, is refused by name.
pub(crate) fn refuse_streaming_a_resident_engine(schedule_class: u32) -> AppleResult<()> {
    if schedule_class == 0 || schedule_class == tenta_schedule::mixed::SCHEDULE_MIXED {
        return Ok(());
    }
    Err(AppleRefusal::NotComputed(format!(
        "schedule class {schedule_class} runs on a Metal engine that holds every layer in memory \
         and streams none: a model of it past the device's memory is not run by this backend"
    )))
}

/// **The tier decision of one load** (ADR-0040): the manifest's layer units and weights tensors,
/// the ceiling `on_device` the policy leaves the resident weights in the one memory, and the host's
/// two ceilings in `tiers` (the window and the tail; the spill directory's free bytes), through the
/// shared plan (`tenta_pool_runtime::weights::WeightPlan::decide`).
///
/// # Errors
///
/// `WeightTiers` (`INVALID`) naming the figures when no run fits; a manifest whose layers are not
/// runs a disk tier can stream (`ModelManifest`).
pub(crate) fn plan(
    manifest: &ExecutionManifest,
    weights_span: (u64, u64),
    arena_bytes: u64,
    tiers: &WeightTiersRepr,
    on_device: u64,
    page: u64,
) -> AppleResult<WeightPlan> {
    let starts = unit_starts(manifest)?;
    let (_, weights_end) = resident_tail(&manifest.tensors).map_err(|error| unreadable(&error))?;
    if weights_end > weights_span.1 {
        return Err(AppleRefusal::ModelManifest(format!(
            "the weights records end at {weights_end}, past the weights span's {} bytes",
            weights_span.1
        )));
    }
    let tensors: Vec<StagedTensor> = manifest
        .tensors
        .iter()
        .filter(|tensor| tensor.span == SPAN_WEIGHTS)
        .map(|tensor| StagedTensor {
            name: tensor.name.clone(),
            offset: tensor.offset,
            length: tensor.length,
            leaves: tensor.chunks.clone(),
        })
        .collect();
    WeightPlan::decide(
        &starts,
        &tensors,
        PlanAsk {
            weights_span,
            weights_end,
            arena_bytes,
            host_bytes: tiers.host_bytes,
            disk_bytes: tiers.disk_bytes,
            on_device,
            page,
        },
    )
    .map_err(|error| AppleRefusal::WeightTiers(error.to_string()))
}
