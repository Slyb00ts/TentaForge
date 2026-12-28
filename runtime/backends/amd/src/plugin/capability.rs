// =============================================================================
// File: capability.rs
// Description: What this backend truthfully is behind the Plugin ABI, stated once, and the presence
//              predicates the ABI's own rule reads off it.
// Example: capability::declared_predicates()
// =============================================================================

//! The first row of chapter 36's conformance table is "no false support". The way to fail it that
//! this file is written against is not declaring a capability nothing implements — that is the
//! obvious one — but deriving the declaration from the *function tables*. A declaration read off
//! the tables agrees with the tables by construction, so the registry's check "is every offered
//! group admitted by the declaration?" can never fail.
//!
//! So the source here is [`amd_capabilities`]: what the KFD/AQL surface of
//! `runtime/backends/amd` can do **today**, in chapter 11's vocabulary. The presence predicates come
//! from [`tenta_device::plugin::registry::predicates_of`] — the ABI's own rule, called and not
//! copied — and [`crate::plugin::tables::tables`] then has to be exactly the groups those
//! predicates admit.
//!
//! ## Which groups this declaration admits, and why the others are absent
//!
//! Core and telemetry/health are always present. Memory is admitted, because
//! [`crate::memory::MemoryBuffer`] is a real allocate/free/read/write surface over KFD and the two
//! limits below are enforced by [`crate::plugin::executor::AmdBackend::alloc`].
//!
//! **Queues/events is not offered, and that is a measurement rather than an omission.** Chapter 34
//! gates the group on `MemoryAndCopy` *and* event capabilities, and
//! [`tenta_device::plugin::registry::predicates_of`] reads the second half as
//! `async_copy || interop`. This backend's asynchrony lives in AQL submission, not in a copy: every
//! copy this exposure can perform without a new kernel is a host-side move through the mapped
//! range, and it completes inside its own call. `async_copy` is therefore `false` here, the
//! predicate does not hold, and the group stays absent. Declaring `async_copy` to reach the group
//! would be declaring an asynchronous copy this crate does not have. This is the AMD-side statement
//! of `evidence/TF-P02-028/abi-gaps.md` G11, and `evidence/TF-P02-029/capability-list.md` carries
//! it as the precondition on QueuesEvents.
//!
//! **The model execution state group is admitted (ADR-0034 Stage 2).** Group 15's presence is the
//! pair `model-artifact-load and model-execution-state`, and this backend sets both: a workspace it
//! sealed a model into holds real seats in a real `KvPool`, which is what `reserve_seat`,
//! `truncate_seat` and `get_seat_capacity` answer from. The one thing it does **not** implement is
//! ADR-0010's graft — rotating a span's keys through the distance needs a kernel this crate does
//! not have — so `graft_prefix_bytes` answers a miss and blends nothing.
//!
//! **The opened device identity group is admitted (ADR-0031).** The flag is set because
//! [`crate::plugin::executor::AmdBackend::opened_device_identity`] reports the PCI address of the
//! retained native context from what this process validated at start-up. The report is descriptive,
//! never authority.
//!
//! **`CoreInference` is confirmed, so the executable group is admitted.** The card's capability
//! list declares Executable "yes, but blocked in part" behind five ABI gaps — G1 (the ABI carried no
//! execution input or output), G2 (no artifact delivery behind a content address), G3 (draining
//! lifecycle without a function), G4 (`register_callback` without a counterpart) and G5 (the adapter
//! reaches twelve of forty-three functions). With G1–G5 closed by `TF-P02-011` and `TF-P02-072`,
//! `CoreInference` is confirmed with operator profile `llm-decoder` version 1, admitting the complete
//! executable table.

pub use crate::kernels::schedule::one_budget_seat_record_bytes;
/// AMD's pricing through the shared model (ADR-0069 step 7), the host's road to a seat's records of `P`.
pub use crate::plugin::placement::{AmdPricing, CardQuery};
use tenta_device::compliance::{ComplianceScope, ConfirmedScopes, OperatorProfileRef};
use tenta_device::descriptor::AdapterClass;
use tenta_device::interop::InteropCapability;
use tenta_device::plugin::registry::{PredicateSet, predicates_of};
use tenta_device::{DeviceCapabilities, DeviceLimits};

/// The versioned operator profile this backend confirms `CoreInference` for.
pub const AMD_OPERATOR_PROFILE: &str = "llm-decoder";

/// The version of [`AMD_OPERATOR_PROFILE`] this backend confirms.
pub const AMD_OPERATOR_PROFILE_VERSION: u32 = 1;

/// The compliance scope this backend claims behind the Plugin ABI.
pub const AMD_COMPLIANCE_SCOPE: &str = "CoreInference";

/// The largest single allocation this exposure serves.
///
/// **A budget this crate enforces, not a probe of the card.** Nothing in
/// `runtime/backends/amd/src/discovery.rs` reads the card's VRAM capacity — `TargetProfile` carries
/// identity, firmware and wavefront geometry and no size — so a "total memory" read off the device
/// is a number this crate does not have. What it does have is a ceiling it can refuse past, and
/// that is what these two constants are: [`crate::plugin::executor::AmdBackend::alloc`] refuses an
/// allocation larger than this one and refuses the allocation that would take the outstanding total
/// past [`AMD_TOTAL_MEMORY_BYTES`]. A declared limit nothing enforced would be exactly the false
/// support the conformance table's first row is about.
pub const AMD_MAX_ALLOCATION_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// How many bytes of allocation this exposure holds outstanding at once.
///
/// Six times the single-allocation ceiling, for the same reason and with the same enforcement. See
/// [`AMD_MAX_ALLOCATION_BYTES`] for why this is a budget rather than a capacity.
pub const AMD_TOTAL_MEMORY_BYTES: u64 = 6 * AMD_MAX_ALLOCATION_BYTES;

/// **The device bytes this backend's DFlash drafter takes beside a target of `seats` seats**
/// (TF-P02-021): its image and every buffer it allocates, from the same table its allocation reads.
/// A host reads it before anything is loaded, so its placement counts the drafter.
///
/// **Not an ABI word yet.** Group 18 sizes a model by its shape alone, and a drafter's shape reads
/// like a small dense model's; sizing it there needs the model's profile beside the shape (an owner
/// decision, TF-P02-021). Until then the registration surface answers it, as it answers the
/// capabilities.
pub fn dflash_drafter_device_bytes(
    shape: &tenta_execution_artifact::DFlashShape,
    // How its image keeps its projections (a GGUF drafter's `Q4_K` blocks drafts in Gemma 4's program alone).
    projections: tenta_execution_artifact::DFlashEncoding,
    seats: usize,
    // The prompt pass the drafter's load plans (ABI 22), its target's.
    append_rows: usize,
    // The target's served window (Gemma 4's drafter addresses it in its block table).
    window: usize,
) -> std::io::Result<u64> {
    if drafts_in_gemma4(shape) {
        return gemma4_dflash_device_bytes((shape, projections), (seats, window), append_rows);
    }
    q8_projections(projections)?;
    crate::kernels::dflash::DFlashDrafter::device_bytes(shape, seats, append_rows)
}

/// **Whether a DFlash drafter is cut by Gemma 4's drafter**: one whose layers attend under their own windows (Gemma 4's,
/// the mixed engine's shared DFlash 2 drafter) or Muse Glimmer's (one radius, non-causal, ADR-0016 amendment of
/// 2026-12-19).
fn drafts_in_gemma4(shape: &tenta_execution_artifact::DFlashShape) -> bool {
    shape.has_layer_windows() || crate::kernels::gemma4::dflash::muse_geometry(shape)
}

/// The mixed engine's own DFlash drafter reads interleaved `Q8_0` projections alone.
fn q8_projections(projections: tenta_execution_artifact::DFlashEncoding) -> std::io::Result<()> {
    if projections == tenta_execution_artifact::DFlashEncoding::Q8_0 {
        return Ok(());
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        "the mixed engine's DFlash drafter reads interleaved Q8_0 projections only",
    ))
}

/// **The device bytes Gemma 4's DFlash drafter takes** (a shape whose layers attend under their own windows, ADR-0016
/// amendment of 2026-12-07): its image's card part and every buffer it allocates. Its context pool is not in it: every
/// extent of it is a record of the target card's `P` (the coordinator's design of 2026-12-08).
///
/// The mixed engine's shared DFlash 2 drafter (every layer sliding, Qwen4-35B-A3B's) is priced by the same function:
/// its pass buffers and block table are the shared plan's (`draft_contexts::shared_drafter_bytes`), its capture as wide
/// as the target's widest pass (`append_rows`, the packed prompt pass at least), its rings records of `P`.
fn gemma4_dflash_device_bytes(
    (shape, projections): (
        &tenta_execution_artifact::DFlashShape,
        tenta_execution_artifact::DFlashEncoding,
    ),
    (seats, window): (usize, usize),
    append_rows: usize,
) -> std::io::Result<u64> {
    let layout = tenta_execution_artifact::DFlashLayout::with_projections(shape, projections)
        .map_err(|error| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, error.to_string())
        })?;
    // the drafter's own queue's save area is the card's: the selected card's topology names it (none on a host
    // without a card, where nothing is placed)
    let granule = crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES;
    Ok(
        crate::kernels::qwen::allocation_bytes(layout.device_bytes() as u64).div_ceil(granule)
            * granule
            + crate::kernels::gemma4::dflash::Gemma4Drafter::device_bytes(
                shape,
                (seats, window),
                crate::kernels::gemma4::dflash::Feed::of(shape, append_rows),
            )?,
    )
}

/// **The device bytes this backend's DSpine drafter takes beside a target of `seats` seats**
/// (TF-P02-104): its image's card part and every buffer it allocates, from the one table its
/// allocation reads, for target passes of `append_rows` and the draft pass's seats.
pub fn dspine_drafter_device_bytes(
    shape: &tenta_execution_artifact::DSpineShape,
    seats: usize,
    append_rows: usize,
) -> std::io::Result<u64> {
    crate::kernels::dspine::DSpineDrafter::device_bytes(
        shape,
        seats,
        append_rows,
        crate::kernels::dspine::dspine_pool_rings(seats),
    )
}

/// **A drafter's device bytes under the one byte budget** (`POOL_ONE_BUDGET`, the memory plan's S4b):
/// its fixed part, every buffer but its rings, constant in the seats past the draft call's width, and
/// one ring record, which the budget maps when a seat's drafting takes a ring (on the drafter's card;
/// a DSpine drafter split over a group charges each rank its share's records). `(fixed, record)`.
///
/// # Errors
///
/// A shape whose layout the drafter refuses.
pub fn dflash_drafter_one_budget_bytes(
    shape: &tenta_execution_artifact::DFlashShape,
    projections: tenta_execution_artifact::DFlashEncoding,
    seats: usize,
    append_rows: usize,
    window: usize,
) -> std::io::Result<(u64, u64)> {
    use crate::kernels::dflash::DFlashDrafter;
    // Gemma 4's drafter holds its own context pool and no ring of the budget
    if drafts_in_gemma4(shape) {
        return Ok((
            gemma4_dflash_device_bytes((shape, projections), (seats, window), append_rows)?,
            0,
        ));
    }
    q8_projections(projections)?;
    Ok((
        DFlashDrafter::device_bytes_in(
            shape,
            seats,
            append_rows,
            crate::kernels::ring_cache::RingMode::Records,
        )?,
        DFlashDrafter::ring_record_bytes(shape, append_rows)?,
    ))
}

/// [`dflash_drafter_one_budget_bytes`] for this backend's DSpine drafter on one card.
///
/// # Errors
///
/// A shape whose layout the drafter refuses.
pub fn dspine_drafter_one_budget_bytes(
    shape: &tenta_execution_artifact::DSpineShape,
    seats: usize,
    append_rows: usize,
) -> std::io::Result<(u64, u64)> {
    use crate::kernels::dspine::{DSpineDrafter, dspine_pool_rings};
    let parts = DSpineDrafter::device_parts_in(
        shape,
        seats,
        (
            append_rows,
            dspine_pool_rings(seats),
            shape.vocabulary as usize,
        ),
        crate::kernels::ring_cache::RingMode::Records,
    )?;
    Ok((parts.loaded(), DSpineDrafter::ring_record_bytes(shape)))
}

/// **Whether this backend's DSpine drafter drafts for a target of resident profile `kind`**, asked by
/// the host before it plans, counts or fetches one: the drafter reads the target's head rows through a
/// rerank program of the head's encoding ([`crate::kernels::dspine::reads_head`]: resident BF16 or
/// `Q6_K`). The Quark W4A4 export's profile, `Qwen38Mxfp4`, keeps its head resident BF16 (code 71);
/// the frozen Qwen 3.8 27B Q4_K_M's, `Qwen38Mixed`, keeps it as the file stores it, `Q6_K` (GGUF type
/// 14). Every other profile's head is no head the drafter reads, and an attach there is refused by
/// name (`drafter_refusal`), so the host drafts with DFlash 2 instead.
#[must_use]
pub const fn dspine_drafts_over(kind: tenta_execution_artifact::ResidentProfileKind) -> bool {
    matches!(
        kind,
        tenta_execution_artifact::ResidentProfileKind::Qwen38Mxfp4
            | tenta_execution_artifact::ResidentProfileKind::Qwen38Mixed
    )
}

/// **What each card of a tensor group of `ranks` holds of a DSpine drafter split over it** (TF-P02-104
/// S4, `--drafter-split group`), in rank order: every rank its share (image, rings, append, draft
/// buffers and slot region). The drafter's card, the last, holds the most it holds at once: the whole
/// drafter the host lends it until the split, then the whole image beside its share while the share is cut
/// (the whole drafter's rings and buffers are freed first), then its share alone: `(charges, peak)`, every
/// card what it holds while it serves (the drafter's card its share alone) and the drafter card's load-time
/// peak past its share (`kernels::dspine::split_serving_charges`). Refused by name where the group does not
/// cut the drafter.
pub fn dspine_split_device_bytes(
    shape: &tenta_execution_artifact::DSpineShape,
    seats: usize,
    append_rows: usize,
    ranks: usize,
) -> std::io::Result<(Vec<u64>, u64)> {
    crate::kernels::dspine::split_serving_charges(shape, seats, append_rows, ranks)
}

/// **[`dspine_split_device_bytes`] beside a tensor group under the one byte budget** (`POOL_ONE_BUDGET`,
/// the memory plan's S4b): `(charges, peak)`, every rank's share without its rings (each ring a record
/// of that rank's `P`, mapped when a seat drafts), the drafter's card its share's fixed part, and that
/// card's load-time peak past it (the whole drafter it is lent holds its fixed part alone). A ring
/// record of a rank is [`dspine_drafter_one_budget_bytes`]' second figure for the rank's shape.
/// Refused by name where the group does not cut the drafter.
///
/// # Errors
///
/// A group the drafter is not cut over, or a shape its layout refuses.
pub fn dspine_split_one_budget_bytes(
    shape: &tenta_execution_artifact::DSpineShape,
    seats: usize,
    append_rows: usize,
    ranks: usize,
) -> std::io::Result<(Vec<u64>, u64)> {
    crate::kernels::dspine::split_one_budget_charges(shape, seats, append_rows, ranks)
}

/// **[`dflash_group_device_bytes`] beside a tensor group under the one byte budget**: the drafter's
/// fixed part on the last card ([`dflash_drafter_one_budget_bytes`]' first figure, every ring a record
/// of that card's `P` mapped when a seat drafts) and, on rank zero, the halves of its feed-forwards it
/// shares, which hold no ring. One card answers the fixed part alone.
///
/// # Errors
///
/// A shape whose layout the drafter refuses.
pub fn dflash_group_one_budget_bytes(
    shape: &tenta_execution_artifact::DFlashShape,
    projections: tenta_execution_artifact::DFlashEncoding,
    seats: usize,
    append_rows: usize,
    ranks: usize,
    window: usize,
) -> std::io::Result<Vec<u64>> {
    if dflash_splits_by_key_heads(shape, ranks) {
        return key_head_split_shares((shape, projections), (seats, window), append_rows, ranks);
    }
    let mut shares = vec![0; ranks.max(1)];
    let last = shares.len() - 1;
    shares[last] =
        dflash_drafter_one_budget_bytes(shape, projections, seats, append_rows, window)?.0;
    // (Gemma 4's drafter drafts whole on the last card: no rank shares its feed-forwards)
    if last > 0 && !drafts_in_gemma4(shape) {
        shares[0] = crate::kernels::dflash::DFlashDrafter::mlp_shard_device_bytes(shape)?;
    }
    Ok(shares)
}

/// **Whether the shared DFlash 2 drafter of `shape` splits over a tensor group of `ranks` cards by key heads**: a pair
/// only (the rank program's geometry, eight heads of 128 over one), the whole shape the mixed engine's stream geometry.
/// A group of more cards than the drafter's two key heads would need vLLM's replication of key heads, not built.
#[must_use]
pub fn stream_dflash_splits(shape: &tenta_execution_artifact::DFlashShape, ranks: usize) -> bool {
    ranks == 2
        && crate::kernels::gemma4::dflash::stream_geometry(shape)
        && tenta_execution_artifact::dflash_rank_shape(shape, ranks)
            .is_ok_and(|rank| crate::kernels::gemma4::dflash::stream_rank_geometry(&rank))
}

/// **Whether this backend splits a DFlash drafter over a tensor group of `ranks` by key heads, each rank's share holding
/// its contexts**: Gemma 4's ([`gemma4_dflash_splits`]) or the mixed engine's shared DFlash 2 drafter
/// ([`stream_dflash_splits`]).
#[must_use]
pub fn dflash_splits_by_key_heads(
    shape: &tenta_execution_artifact::DFlashShape,
    ranks: usize,
) -> bool {
    gemma4_dflash_splits(shape, ranks) || stream_dflash_splits(shape, ranks)
}

/// **Whether Meta's Muse Glimmer drafter splits over a tensor group of `ranks` cards by key heads**: a pair only (the
/// rank program's sixteen heads over four, `attention_flash_muse_dflash_rank_seats`), its `Q4_K` planes cut by their
/// rows and their 256-column blocks as the file stores them.
#[must_use]
pub fn muse_dflash_splits(shape: &tenta_execution_artifact::DFlashShape, ranks: usize) -> bool {
    ranks == 2
        && crate::kernels::gemma4::dflash::muse_geometry(shape)
        && tenta_execution_artifact::dflash_rank_shape(shape, ranks)
            .is_ok_and(|rank| crate::kernels::gemma4::dflash::muse_rank_geometry(&rank))
}

/// **One drafting seat's record of `P` on each rank of a pair that splits the shared DFlash 2 drafter by key heads**
/// ([`stream_dflash_splits`]): every rank maps its share's ring, the rank shape's
/// ([`shared_drafter_seat_record_bytes`]). `None` where the group does not split it.
#[must_use]
pub fn stream_split_seat_record_bytes(
    shape: &tenta_execution_artifact::DFlashShape,
    ranks: usize,
) -> Option<Vec<u64>> {
    if !stream_dflash_splits(shape, ranks) {
        return None;
    }
    let rank = tenta_execution_artifact::dflash_rank_shape(shape, ranks).ok()?;
    Some(vec![shared_drafter_seat_record_bytes(&rank)?; ranks])
}

/// **Whether this backend splits Gemma 4's DFlash drafter over a tensor group of `ranks` by key heads** (ADR-0049, the
/// drafter's cache split as the target's, vLLM's cut of a DFlash drafter): a group whose cut gives each rank the rank
/// programs' geometry (thirty-two heads over four: z-lab's Gemma 4 31B drafter over a pair). Any other group keeps the
/// drafter whole on its last rank.
#[must_use]
pub fn gemma4_dflash_splits(shape: &tenta_execution_artifact::DFlashShape, ranks: usize) -> bool {
    muse_dflash_splits(shape, ranks)
        || ranks > 1
            && shape.has_layer_windows()
            && !shape.every_layer_slides()
            && tenta_execution_artifact::dflash_rank_shape(shape, ranks)
                .is_ok_and(|rank| crate::kernels::gemma4::dflash::gemma4_rank_geometry(&rank))
}

/// **What each rank of a group of `ranks` holds of a DFlash drafter split by key heads** ([`dflash_splits_by_key_heads`]),
/// in rank order: its share's buffers and image and its share's contexts, backed whole at the attach (a rank backs its
/// pool whole at the cut; the shared DFlash 2 drafter's contexts are records of `P`, none here). The drafter's card's
/// load-time peak past it is [`dflash_key_head_split_peak`].
fn key_head_split_shares(
    (shape, projections): (
        &tenta_execution_artifact::DFlashShape,
        tenta_execution_artifact::DFlashEncoding,
    ),
    (seats, window): (usize, usize),
    append_rows: usize,
    ranks: usize,
) -> std::io::Result<Vec<u64>> {
    Ok(vec![
        key_head_split_share(
            (shape, projections),
            (seats, window),
            append_rows,
            ranks
        )?;
        ranks
    ])
}

/// One rank's share: its image and buffers in the drafter's own encoding, its contexts backed whole (a pool with full
/// layers, or every ring of a drafter whose every layer slides: a dense group's rank has no ledger to map them on).
fn key_head_split_share(
    (shape, projections): (
        &tenta_execution_artifact::DFlashShape,
        tenta_execution_artifact::DFlashEncoding,
    ),
    (seats, window): (usize, usize),
    append_rows: usize,
    ranks: usize,
) -> std::io::Result<u64> {
    use crate::kernels::gemma4::dflash::Gemma4Drafter;
    let rank = crate::kernels::gemma4::dflash::rank_shape_of(shape, ranks, projections)?;
    let rings = if muse_dflash_splits(shape, ranks) {
        Gemma4Drafter::rings_backed_whole_bytes(&rank, seats, window)?
    } else {
        0
    };
    Ok(
        gemma4_dflash_device_bytes((&rank, projections), (seats, window), append_rows)?
            + Gemma4Drafter::context_pool_bytes(&rank)
            + rings,
    )
}

/// **The bytes the drafter's card holds past its share of a DFlash drafter split by key heads, from the drafter's load
/// to the attach that cuts it** (the whole drafter's fixed part over the share; zero where the share is the larger).
///
/// # Errors
///
/// A shape whose layout the drafter refuses, or a group it does not split over.
pub fn dflash_key_head_split_peak(
    (shape, projections): (
        &tenta_execution_artifact::DFlashShape,
        tenta_execution_artifact::DFlashEncoding,
    ),
    seats: usize,
    append_rows: usize,
    ranks: usize,
    window: usize,
) -> std::io::Result<u64> {
    let share = key_head_split_share((shape, projections), (seats, window), append_rows, ranks)?;
    // (the whole drafter in its own encoding: interleaved `Q8_0`, or Muse Glimmer's `Q4_K` blocks)
    let whole = gemma4_dflash_device_bytes((shape, projections), (seats, window), append_rows)?;
    Ok(whole.saturating_sub(share))
}

/// **The drafter whose ring record [`drafter_ring_record_bytes_by_rank`] prices.**
#[derive(Clone, Copy, Debug)]
pub enum DrafterRingKind<'a> {
    /// A DFlash drafter, whose appends are `append_rows` rows wide; always on the group's last card.
    DFlash {
        shape: &'a tenta_execution_artifact::DFlashShape,
        append_rows: usize,
    },
    /// A DSpine drafter; `split` is whether the group cuts it (the `drafter-split` role), else the
    /// whole drafter sits on the group's last card.
    DSpine {
        shape: &'a tenta_execution_artifact::DSpineShape,
        split: bool,
    },
}

/// **One drafter ring's record bytes on each rank of a tensor group of `ranks`** (one card is a group
/// of one), in rank order: the figure the plan charges a rank for one ring, which its `P` maps when a
/// seat drafts ([`dflash_group_one_budget_bytes`], [`dspine_split_one_budget_bytes`]). A DFlash drafter
/// and an unsplit DSpine drafter sit on the last card and leave every other rank zero; a split DSpine
/// drafter gives every rank the record of its own shape.
///
/// # Errors
///
/// A shape whose layout the drafter refuses, or a split the shape does not allow over `ranks`.
pub fn drafter_ring_record_bytes_by_rank(
    kind: DrafterRingKind<'_>,
    ranks: usize,
) -> std::io::Result<Vec<u64>> {
    let ranks = ranks.max(1);
    let mut records = vec![0; ranks];
    match kind {
        DrafterRingKind::DFlash { shape, append_rows } => {
            records[ranks - 1] =
                crate::kernels::dflash::DFlashDrafter::ring_record_bytes(shape, append_rows)?;
        }
        DrafterRingKind::DSpine { shape, split } if split && ranks > 1 => {
            let rank_shape =
                tenta_execution_artifact::dspine_rank_shape(shape, ranks).map_err(|error| {
                    std::io::Error::other(format!("a DSpine drafter over {ranks} cards: {error}"))
                })?;
            records.fill(crate::kernels::dspine::DSpineDrafter::ring_record_bytes(
                &rank_shape,
            ));
        }
        DrafterRingKind::DSpine { shape, .. } => {
            records[ranks - 1] = crate::kernels::dspine::DSpineDrafter::ring_record_bytes(shape);
        }
    }
    Ok(records)
}

/// **The bytes of the card's one budget one drafting seat's ring takes beside the mixed engine** (the shared DFlash 2
/// drafter, every layer sliding: Qwen4-35B-A3B's): its sliding layers' keys and values over the extents a ring reaches,
/// in the ledger's granules. `None` for every other DFlash drafter (its ring is [`drafter_ring_record_bytes_by_rank`]'s).
#[must_use]
pub fn shared_drafter_seat_record_bytes(
    shape: &tenta_execution_artifact::DFlashShape,
) -> Option<u64> {
    crate::kernels::gemma4::dflash::Gemma4Drafter::seat_ring_record_bytes(shape)
}

/// **The runs a packed prompt call of this model may be cut with** (ABI 82, `tenta`'s `backend::packed_cut`): the
/// records the mixed engine's cut regions walk, one a chunk of its packed pass (`stream_layer::CutLayout`), where the
/// shape is a routed stream's; at most the pass's rows over the word the host cuts prompts at (`offered`, or the
/// plan's `chunk` where it offers none); `None` under two. The pass is the one the engine cuts on a card of
/// `card_total` bytes (`schedule::pass_tokens`, halved with the card; `tenta` names the smallest card present), so the
/// host never packs more chunks than the engine's records: a call past them would run whole, beside decoders that then
/// wait.
#[must_use]
pub fn packed_cut_runs(
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
    (chunk, offered): (usize, usize),
    card_total: Option<u64>,
) -> Option<usize> {
    let shape = crate::plugin::placement::plan_shape(shape).ok()?;
    shape.stream.as_ref()?;
    let pass = crate::kernels::schedule::pass_tokens(&shape, 0, card_total, chunk);
    let word = if offered > 0 { offered } else { chunk }.max(1);
    let runs = (pass / crate::kernels::working::CHUNK_TOKENS).min(pass / word);
    (runs > 1).then_some(runs)
}

/// **The host bytes this backend's DSpine drafter holds**: its codebook and the walk's two tables.
pub fn dspine_drafter_host_bytes(
    shape: &tenta_execution_artifact::DSpineShape,
) -> std::io::Result<u64> {
    crate::kernels::dspine::DSpineDrafter::host_bytes(shape)
}

/// **What NemoChonk Nano's prediction head takes beside `seats` seats**: the bytes of the last card (its image, a copy of the
/// first card's half of the output matrix, the matrix's coarse copy) and of the host (the readouts the target's rows leave for it).
/// What the head keeps of the seats' positions lies in their blocks, which are the byte budget's.
///
/// # Errors
///
/// Sizes past what an address holds.
pub fn nano_head_bytes(image_bytes: u64, seats: usize) -> std::io::Result<[u64; 2]> {
    let [card, host] = crate::kernels::nemochonk::head_room(seats)?;
    let image = crate::kernels::nemochonk::mapped_bytes(image_bytes)?;
    Ok([card + image, host])
}

/// **The budget for seats that a card of the pair keeps beside NemoChonk Nano's head**, which a start leaves out where less would
/// be left: the recurrent records of sixteen seats and the blocks of one request of `positions` positions.
///
/// # Errors
///
/// Sizes past what an address holds.
pub fn nano_drafting_budget(positions: usize) -> std::io::Result<u64> {
    crate::kernels::nemochonk::drafting_budget(positions)
}

/// **The most rows a verify of one seat of NemoChonk Nano holds**: its last token and a whole draft.
pub const NANO_VERIFY_ROWS: usize = 1 + crate::kernels::nemochonk::DRAFTS;

/// **The rings of the DFlash drafter's on-demand pool beside `seats` seats** (owner decision of 2026-11-07): the
/// draft call's width, or the seats where they are fewer. [`dflash_drafter_device_bytes`] charges exactly these
/// rings, so a host that sizes slots by it counts what the drafter allocates; a seat past the pool's rings has no
/// drafter context and is served without a proposal.
#[must_use]
pub fn dflash_pool_rings(seats: usize) -> usize {
    crate::kernels::dflash::dflash_pool_rings(seats)
}

/// **The device bytes the lossy decode head's copy takes on a card** (TF-P02-095 S17, TF-P02-026): the
/// MXFP4 copy of that card's share of the target's BF16 vocabulary head — `vocabulary` rows of
/// `hidden`, split over a group of `ranks` cards — which a drafter's attach builds under the lossy
/// decode mode alone (`--decode-precision fp8`), whose verify passes and drafts read it. Every other
/// draft reads the target's own head and no copy is built (owner decision of 2026-11-13). It is built
/// after the pool is fitted, out of what the fit left (`build_draft_head`), so a host that spends the
/// card on slots counts it before the load, or the copy finds no room and the mode reads the BF16 head.
#[must_use]
pub fn lossy_head_copy_device_bytes(vocabulary: u64, hidden: u64, ranks: u64) -> u64 {
    let rows = vocabulary.div_ceil(ranks.max(1));
    let steps = (rows * hidden * 2).div_ceil(tenta_execution_artifact::BF16_STEP_BYTES as u64);
    // each allocation in whole granules as the card takes it (2026-11-13: the pair's drafter card
    // held its buffers' granules past their raw sizes), the copy and the lossy verify's rerank
    // scratch beside it (its candidates' indices and values and its mask, `build_draft_head`)
    let granule = crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES;
    let rounded = |bytes: u64| bytes.max(1).div_ceil(granule) * granule;
    let copy = rounded(steps * tenta_execution_artifact::MXFP4_STEP_BYTES as u64);
    let rows = usize::try_from(rows).unwrap_or(usize::MAX);
    let rerank = crate::kernels::rerank::slices_of(rows).map_or(0, |slices| {
        let candidates =
            crate::kernels::rerank::candidate_bytes(crate::kernels::schedule::BATCH_TILE, slices)
                as u64;
        2 * rounded(candidates) + rounded(crate::kernels::rerank::mask_bytes(rows) as u64)
    });
    copy + rerank
}

/// **What each card of an in-process tensor group of `ranks` holds of a DFlash drafter**, in rank
/// order (the 2x R9700 27B MXFP4 pair at `--positions 66560`, 2026-11-13: its first card held
/// 710,246,400 bytes no part counted): the drafter whole on the last card
/// ([`dflash_drafter_device_bytes`]) and, on rank zero, the halves of its feed-forwards it shares
/// (`share_drafter_mlp`, `DFlashDrafter::mlp_shard_layout`) where the drafter halves them. One card
/// answers the drafter alone. The lossy decode head's copy is [`lossy_head_copy_device_bytes`], on
/// every card of the group.
pub fn dflash_group_device_bytes(
    shape: &tenta_execution_artifact::DFlashShape,
    projections: tenta_execution_artifact::DFlashEncoding,
    seats: usize,
    append_rows: usize,
    ranks: usize,
    window: usize,
) -> std::io::Result<Vec<u64>> {
    if dflash_splits_by_key_heads(shape, ranks) {
        return key_head_split_shares((shape, projections), (seats, window), append_rows, ranks);
    }
    let mut shares = vec![0; ranks.max(1)];
    let last = shares.len() - 1;
    shares[last] = dflash_drafter_device_bytes(shape, projections, seats, append_rows, window)?;
    // (Gemma 4's drafter drafts whole on the last card: no rank shares its feed-forwards)
    if last > 0 && !drafts_in_gemma4(shape) {
        shares[0] = crate::kernels::dflash::DFlashDrafter::mlp_shard_device_bytes(shape)?;
    }
    Ok(shares)
}

/// **The device bytes a DFlash drafter's attach allocates beside a target that lends it no rows**
/// (owner decision of 2026-11-13): its append's tile, part, key and value rows and a stash of every
/// row of an `append_rows` prompt pass. One whole card lends them from its target's feed-forward rows
/// and allocates nothing; a tensor group, a pipeline stage and a member allocate them at attach, after
/// the pool is cut, so a host counts them beside [`dflash_drafter_device_bytes`].
pub fn dflash_unlent_device_bytes(
    shape: &tenta_execution_artifact::DFlashShape,
    append_rows: usize,
) -> std::io::Result<u64> {
    // Gemma 4's drafter appends from its own capture and buffers, which its device bytes already price; beside a target
    // that backs its pool whole at the cut (a stage, a rank, a member) its context pool is backed whole at the attach,
    // where one whole card maps it an extent at a time as records of `P` (the coordinator's design of 2026-12-08)
    if drafts_in_gemma4(shape) {
        return Ok(crate::kernels::gemma4::dflash::Gemma4Drafter::context_pool_bytes(shape));
    }
    crate::kernels::dflash::DFlashDrafter::unlent_bytes(shape, append_rows)
}

/// **[`dflash_unlent_device_bytes`] for this backend's DSpine drafter.**
#[must_use]
pub fn dspine_unlent_device_bytes(
    shape: &tenta_execution_artifact::DSpineShape,
    append_rows: usize,
) -> u64 {
    crate::kernels::dspine::DSpineDrafter::unlent_bytes(shape, append_rows)
}

/// **The host bytes this backend's DFlash drafter holds** (TF-P02-095): its image's host tables,
/// a DFlash 2 selector's two `BF16` codebooks, held once from the load to the drafter's drop. A
/// host charges them to its host tier before anything is loaded, beside
/// [`dflash_drafter_device_bytes`] on the card.
pub fn dflash_drafter_host_bytes(
    shape: &tenta_execution_artifact::DFlashShape,
) -> std::io::Result<u64> {
    crate::kernels::dflash::DFlashDrafter::host_bytes(shape)
}

/// Everything one adapter declares, filled in for this backend.
///
/// Built from [`DeviceCapabilities::minimal`], which states every field at its refusing value, and
/// narrowed *upwards* only by things this crate does. Each field that moves carries the code that
/// makes it true; every field that does not move is a capability this backend does not have.
#[must_use]
pub fn amd_capabilities() -> DeviceCapabilities {
    let mut capabilities = DeviceCapabilities::minimal();
    // Chapter 34's "corresponding memory caps", enforced in `alloc`.
    capabilities.limits = DeviceLimits {
        total_memory_bytes: AMD_TOTAL_MEMORY_BYTES,
        max_allocation_bytes: AMD_MAX_ALLOCATION_BYTES,
        // No workgroup limit and no queue depth: this exposure offers no queues group, so a depth
        // here would be a number nothing schedules against, and a workgroup size would be a claim
        // about a dispatch surface that does not cross this boundary yet.
        max_workgroup_size: 0,
        max_queue_depth: 0,
    };
    // ADR-0034 Stage 1: the ABI 9 model group. `plugin::resident` implements the nine functions
    // over `kernels::plan` and the two engines, `predicates_of` reads exactly this field, and the
    // group's presence therefore follows the declaration rather than the table's existence. It is a
    // bounded transport for a manifest and its bytes and grants no model authority.
    capabilities.model_artifact_load = true;
    // ADR-0034 Stage 2: the ABI 11 model-execution-state group. `plugin::resident` answers a live
    // seat's reservation, truncation, capacity and placement off the engine's own `KvPool`, and the
    // dense engine's prefix store answers the park/unpark/read/admit/restore operations; the mixed
    // engine has no store, so those answer a **miss** rather than a refusal. Group 15's presence is
    // the pair of this flag and `model_artifact_load`, read by `predicates_of`.
    capabilities.model_execution_state = true;
    // ADR-0037: the ABI 12 serving-support group. `plugin::resident` sets the dense engine's
    // prefix-store budget (the mixed engine has no store and accepts it as a no-op), answers the
    // placement ledger off the engine's own `Placement` and the card's retention owner, and the
    // engine's own step time per seat. Group 16's presence is this flag and the two above.
    capabilities.serving_support = true;
    capabilities.model_step_rows = true;
    // ADR-0031: the opened device identity group. `AmdBackend::opened_device_identity` reports the
    // validated PCI address of the retained native context, and refuses with `INVALID` when no
    // context is retained; it never opens one to answer.
    capabilities.opened_device_identity = true;
    // ADR-0039: the ABI 14 placement-capabilities group. `plugin::placement` answers the card's two
    // tiers off `NativeContext::device_memory` and its sysfs totals, the granule, page and headroom
    // off `kernels::chunk::CHARGE` — the value the engines' fits read — a pool block's cost off the
    // row formats the pools are cut in, and each engine's working set off the byte lists its
    // allocations are cut from. Descriptive; it reserves and grants nothing.
    capabilities.placement_capabilities = true;
    // ADR-0040: the ABI 15 weight-streaming group. `plugin::placement::streaming_window` answers
    // what two staging slots cost for a shape, bounded over the encodings each engine admits; a
    // load's tiers reach the weight decision through `plugin::resident::PendingLoad::set_tiers`,
    // and `kernels::tiers` streams the run it decides from an unnamed spill file, every staged leaf
    // compared with the manifest. It grants nothing.
    capabilities.weight_streaming = true;
    // ABI 66 group 46: a load's own disk directory, set before its first write
    // (`plugin::resident::PendingLoad::set_disk_directory`); the key/value disk tier below a host
    // store makes its unnamed file there (plan role 21, ADR-0069's amendment of 2026-11-23). It
    // grants nothing: no file is made until a load's plan names the role.
    capabilities.disk_directory = true;
    // ABI 47 (TF-P02-138 F3d, ADR-0068 §13.2): group 19's unit words. `plugin::unit_tiers` plans
    // what a routed-stream model places by unit (an expert unit in `mxfp4-unit-r16`, a `Q4_0` table
    // row, a BF16 embedding row), takes a load's homes and answers their ledger. The class-5 engine
    // that serves them is a later slice; until then no stream load begins, and every ledger is zero.
    capabilities.unit_tiers = true;
    // ADR-0043: the ABI 17 encode group. The mixed engine answers it (TF-P02-079): each input a
    // whole prompt on a borrowed seat, the last position's normalized hidden state or the logits
    // at named ids, and the seat given back empty. The dense engine refuses the word by name.
    capabilities.model_encode = true;
    // ABI 19: mean pooling over every position (`ENCODE_OUTPUT_MEAN_HIDDEN`, TF-P02-079 Nemotron):
    // the mixed engine normalizes every row of an input and averages them on the card
    // (`RowMean`). An input whose prompt takes more than one pass is refused for it by name.
    capabilities.model_encode_mean = true;
    // ABI 68 (ADR-0013 amendment of 2026-12-01 on the first position): the post-norm cross-encoder
    // (profile kind 15) answers the first position's hidden row; the declaration is the device's, so
    // a text encoder still refuses the code `UNSUPPORTED` before any work (`plugin::tables::encode`).
    capabilities.model_encode_first = true;
    // ADR-0045: the ABI 18 tensor graph group (TF-P02-080 S6-AMD-2). `plugin::graph` loads an
    // `onnx-graph` v1 head admitted by the shared GPU table at f32 and runs its fused program on
    // S6-AMD-1's eight gfx1201 programs, one AQL batch a request; `plugin::tables` offers
    // `begin_graph_load` and `run_graph`.
    capabilities.tensor_graph = true;
    // ABI 20 group 22 speculative verification: every row of the verify pass is the single
    // step's own, bit for bit, on both engines (`examples/verify-rows-differential.rs`), and
    // `plugin::tables` offers `verify_rows` and `commit_verified`. The DFlash drafter runs beside
    // the mixed engine (TF-P02-021), loaded through the model words under the
    // `amd-dflash-drafter` profile, so `attach_drafter` and `draft` are offered too.
    capabilities.speculative_verify = true;
    capabilities.speculative_draft = true;
    // ABI 21 group 23: one model split by layer range across several cards (multi-GPU E1).
    capabilities.device_span = true;
    // ABI 22 group 24 compute-precision plan (ADR-0050): each model's plan, received at its load,
    // replaces the process-wide precision of TF-P02-095 S21. Offered together with the
    // `compute_precision` wrapper in `plugin::tables::tables`; registration refuses either without
    // the other.
    capabilities.compute_precision = true;
    // ABI 23 group 25: one model as a tensor-parallel group of cards (ADR-0049), declared by
    // `span_tensor` in place of the `TF_SPAN_TENSOR` variable, each rank's placement answered before
    // the load and the startup measurement's links after it. Offered together with the
    // `tensor_span` wrapper in `plugin::tables::tables`.
    capabilities.tensor_span = true;
    // ABI 24 group 26: what a sealed model is composed as (its group's size, layout, sums, depth,
    // exchange algorithms and precision), which the host records with the model's pinned
    // versions. Offered together with the `tensor_composition` wrapper in `plugin::tables::tables`.
    capabilities.tensor_composition = true;
    // ABI 25 group 27: one model as one member of a tensor-parallel group composed across plugin
    // instances (ADR-0049 slice S24-13a), declared by `join_tensor_group`, its remote ranks reached
    // through the host's exchange link (`kernels::remote`). Offered together with the
    // `tensor_exchange` wrapper in `plugin::tables::tables`.
    capabilities.tensor_exchange = true;
    // ABI 26 group 28 (ADR-0052): the dense engine shares prompt prefix blocks between seats, on one
    // card and on every rank of an in-process tensor group (ADR-0052 amendment of 2026-12-07); a
    // pipeline span and a member across processes answer every publish as a miss. Offered together
    // with `cache_sharing_table` in `plugin::tables::tables`.
    capabilities.cache_sharing = true;
    // ABI 73 (ADR-0013 amendment of 2026-12-05 on handles at their own end): a Gemma 4 seat of ring lanes shares each
    // lane from its head, so its handle attaches only at its end; declared exactly while the rings are on. The host takes
    // the end rule only for a model whose layers name a window, so every other model of the card keeps the tree of blocks.
    capabilities.prefix_at_own_end = crate::kernels::gemma4::GEMMA4_RINGS;
    // ABI 27 group 29 (ADR-0053): the mixed engine snapshots a seat's recurrent state and window
    // into a host page with each prefix handle it publishes. Offered together with
    // `recurrent_snapshots_table` in `plugin::tables::tables`.
    capabilities.recurrent_snapshots = true;
    // the table is `seat_lifecycle_table` in `plugin::tables::tables`.
    capabilities.seat_lifecycle = true;
    // ABI 53: a seat's pin (`pin_seat` in group 38): the mixed engine spills a pinned seat's blocks
    // to the host store only when no unpinned seat's can
    capabilities.seat_pin = true;
    // ABI 56: a seat's blocks spilled on the host's word (`spill_seat` in group 38), for another
    // account's shortfall on the card's one budget
    capabilities.seat_spill = true;
    // ABI 59: a cached prefix's blocks no seat maps spilled to the host store (`spill_prefix` in
    // group 28), beside the cache sharing and the one byte budget
    capabilities.prefix_spill = true;
    // ABI 56: a span's working set priced stage by stage (`plan_stage_working_set` in group 23)
    capabilities.stage_working_set = true;
    // ABI 28 group 30 (ADR-0054): a published handle's transfer image — its key/value bytes and,
    // on the mixed engine, its snapshot page — moves out to the host's tiers and back into an empty
    // seat. Offered together with `prefix_transfer_table` in `plugin::tables::tables`.
    capabilities.prefix_transfer = true;
    // ABI 54 group 44: the same images moved asynchronously, each card's copy engine straight
    // between the cards and host regions registered on them, enqueued, polled and collected while
    // the other seats step (`plugin::transfer_async`). Offered together with
    // `prefix_transfer_async_table`; a worker-hosted plugin has it cleared by the bridge.
    capabilities.prefix_transfer_async = true;
    // ABI 76 group 49: the regions are lent from driver-owned memory (`GTT`, mapped into every card of
    // the model), so the kernel's reclaim never makes KFD evict the process's queues over them.
    // Offered together with `region_lending_table`.
    capabilities.region_lending = true;
    // ABI 50: the one byte budget for everything a sequence holds (`POOL_ONE_BUDGET`)
    capabilities.one_budget_pool = true;
    capabilities.seat_image = true;
    // ABI 30 group 31 (ADR-0058): one prompt chunk on each of several seats in one call, the mixed
    // engine packing the narrower ones into one pass, each chunk bit for bit its ordinary prefill.
    // Offered together with `batched_prefill_table` in `plugin::tables::tables`.
    capabilities.batched_prefill = true;
    // ABI 72 group 48 (ADR-0013 amendments of 2026-12-04 and 2026-12-08): one seat's prompt chunks in one word, beside
    // the batched prefill; a Gemma 4 FP8 prompt on a whole card joins pairs of whole chunks into one wide pass, every
    // other model runs the chunks one after another. Offered together with `prompt_chunk_run_table`.
    capabilities.prompt_chunk_run = true;
    // ABI 78 group 50 (ADR-0013 amendment of 2026-12-08): the host's n-gram rows of a routed-stream model's next steps,
    // read by the mixed engine's n-gram layer. Offered together with `step_side_rows_table`.
    capabilities.step_side_rows = true;
    // ABI 79: and a chained round of such a model reads its picks on the card, its side rows staged behind it
    capabilities.side_rows_behind = true;
    // ABI 32/33 group 33 (ADR-0063): a decode step, a deciding prompt chunk or a verify run flagged
    // greedy answers the pick of its row (`GreedyPickRepr::of_row`) in place of the row. The
    // mixed engine on one card makes it on the card (`Program::F32ArgmaxPick`) and copies no row
    // out, and so do the in-process tensor group's first card and Gemma 4's program for decode
    // steps and verify runs (`LoadedModel::decode_picks_on_card`); every other model scans the row it answers
    // (`resident::with_rows_for_picks`).
    // Offered together with `greedy_rows_table` in `plugin::tables::tables`.
    capabilities.greedy_rows = true;
    capabilities.greedy_verify = true;
    // ABI 45 group 42: a step or verify run of a seat that draws on the device answers
    // `SampledPickRepr::of_row` of its row in place of the row; the mixed engine of one card, the
    // in-process pair and Gemma 4's program (decode and verify) draw it on the card (`Program::F32SampledPick`), every other road from the
    // row on the host. Offered together with `sampled_rows_table` in `plugin::tables::tables`.
    capabilities.sampled_rows = true;
    // ABI 46: drawn drafts judged by rejection sampling (`verify_speculative`, `draft_sampled`)
    capabilities.speculative_sampling = true;
    // ABI 31 group 32 (ADR-0060, TF-P02-129): the Whisper encoder's product kept in a seat's cross
    // region, and the decoder attending to it in the ordinary step word; a model with no
    // cross-attention answers the region as none. Offered together with `speech_window_table` in
    // `plugin::tables::tables`.
    capabilities.speech_window = true;
    // ABI 35 group 34 (ADR-0013 amendment of 2026-11-01, TF-P02-082): a sealed `piper-vits` voice
    // speaks phoneme ids (`kernels::piper`, `plugin::voice`), held to the CPU voice bit for bit on
    // the card. Offered together with `speech_synthesis_table` in `plugin::tables::tables`.
    capabilities.speech_synthesis = true;
    // ABI 87 group 51 (ADR-0013 amendments of 2026-12-17 and 2026-12-18, ADR-0071): a sealed VoxCPM2 speaks a patch a row
    // through `get_speech_patches`, `encode_reference`, `prefill_speech` (a call of rows, ABI 88) and `step_speech_rows`,
    // its seats' keys and values blocks of the dense engine's pool and its stream state a record of `P`
    // (`kernels::chunk::vox_program`, `plugin::speech_patches`). Offered together with `speech_patches_table` in
    // `plugin::tables::tables`.
    capabilities.speech_patches = true;
    // ABI 36 group 35 (ADR-0064): tickets for the batched step and the encoder (one in flight an
    // executable, one a seat). The mixed engine of one whole card leaves its step on the card at
    // enqueue (`LoadedModel::defers_steps`); every other engine runs it inside `enqueue_*`.
    capabilities.async_step = true;
    // ABI 44 group 41 (ADR-0013 amendments of 2026-11-06): `enqueue_step_greedy` queues a greedy
    // round of the mixed engine of one whole card behind the round in flight, its tokens read from
    // that round's picks on the card by `ChainIds` (`max_in_flight` 2, per seat 2, on the hybrid text
    // profiles); every other model, and a round that cannot chain now, answers `BUSY` with no effect.
    capabilities.chained_greedy = true;
    // ABI 70 (ADR-0013 amendment of 2026-12-04): `enqueue_step_picks` chains a round of greedy and
    // sampled picks; every engine that chains draws a sampled row on the card behind the pass in flight,
    // its picks bit for bit `step_sampled`'s (`LoadedModel::chains_sampled`); a model whose vocabulary is
    // past the pick program's reach answers its first sampled round `BUSY` with the record
    // `CHAINED_PICKS_ABSENT`, which the host latches for that model, and a round that cannot chain now
    // answers `BUSY` with no effect.
    capabilities.chained_sampled = true;
    // ABI 71 (ADR-0013 amendment of 2026-12-04 on the sampled soft-cap): a pick under a soft-cap reads its capped
    // row. Gemma 4's program caps the row on the card before its pick (`Gemma4Kernel::SoftCap`, `tenta_soft_cap`'s
    // bits); every other engine takes such a row on the host road (`LoadedModel::sampled_picks_on_card`), where the
    // one definition caps it.
    capabilities.sampled_soft_cap = true;
    // ABI 38 group 36 (ADR-0065 Amendment A): `attach_tower` pairs a vision tower (profile kind 10)
    // with a Qwen 3.5-family text model on the mixed engine, one whole model on one card, slot for
    // slot; its prefill substitutes the tower seat's half rows for the image pads. Offered together
    // with `tower_attachment_table` in `plugin::tables::tables`.
    capabilities.tower_attachment = true;
    // ABI 39 group 37 (ADR-0013 amendment of 2026-11-01): several loads of one graph file (the
    // Supertonic length buckets) hold one weights span, reference counted in the graph class's
    // span table and charged once (`plugin::graph::share_weights`). Offered together with
    // `shared_graph_weights_table` in `plugin::tables::tables`.
    capabilities.shared_graph_weights = true;
    // ABI 42 group 39 (ADR-0013 amendment of 2026-11-04): `get_refusal_reason` answers the closed
    // code and the sentence of the last refusal of a load, a placement question or a step on the
    // device (`plugin::reason`). Offered together with `refusal_reason_table` in
    // `plugin::tables::tables`.
    capabilities.refusal_reason = true;
    capabilities
}

/// The scopes this backend has confirmed behind the ABI.
///
/// `MemoryAndCopy`, `ReferenceOps`, and `CoreInference(llm-decoder:1)`.
#[must_use]
pub fn amd_scopes() -> ConfirmedScopes {
    let mut scopes = ConfirmedScopes::new();
    scopes.confirm(ComplianceScope::Discovery);
    scopes.confirm(ComplianceScope::MemoryAndCopy);
    scopes.confirm(ComplianceScope::ReferenceOps);
    if let Ok(profile) = OperatorProfileRef::new(AMD_OPERATOR_PROFILE, AMD_OPERATOR_PROFILE_VERSION)
    {
        scopes.confirm(ComplianceScope::CoreInference(profile));
    }
    scopes
}

/// The access class this backend talks to its device through.
///
/// `Programmable`: the ISA emitter, the kernel descriptors, the AQL packets and the KFD queues are
/// this project's own. `CLAUDE.md` puts opaque graph acceleration in the other device class, and
/// that is what keeps `ManagedGraphAdapter` false here and forever.
#[must_use]
pub const fn amd_adapter_class() -> AdapterClass {
    AdapterClass::Programmable
}

/// What this backend can do with another path's memory and fences behind the ABI: nothing.
///
/// `import_external_memory` refuses, no fence is imported and no peer is named. An entry here would
/// also flip `EventCapabilities` on, which is precisely why the list is a declaration rather than
/// an omission.
pub const AMD_INTEROP: &[InteropCapability] = &[];

/// The presence predicates this backend's declaration satisfies.
///
/// One call into the ABI's own rule. There is no second implementation of chapter 34's presence
/// column in this crate.
#[must_use]
pub fn declared_predicates() -> PredicateSet {
    predicates_of(
        &amd_capabilities(),
        &amd_scopes(),
        &amd_adapter_class(),
        AMD_INTEROP,
    )
}
