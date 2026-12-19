// =============================================================================
// File: refusal_golden_tests.rs
// Description: The status and group 39 record of every refusal this backend answers, pinned as a golden table
//              (ADR-0069 step 1): every `NvidiaRefusal` variant, the driver errors it is made from and every graph error.
// Example: cargo test -p tenta-backend-nvidia --lib refusal_golden
// =============================================================================

use crate::driver::DriverError;
use crate::plugin::error::{
    AfterEffect, NvidiaHandleKind, NvidiaIdentityDefect, NvidiaIdentityGap, NvidiaRefusal,
};
use crate::plugin::graph::NvidiaGraphError;
use tenta_device::plugin::error::ActiveResource;
use tenta_device::plugin::lifecycle::LifecyclePhase;
use tenta_device::plugin::repr::RefusalReasonRepr as Reason;

/// One refusal of each shape: every variant, its handle kinds, identity defects and gaps, and worded sentences that name
/// each code.
fn refusals() -> Vec<(&'static str, NvidiaRefusal)> {
    use NvidiaRefusal as R;
    let mut all = Vec::new();
    for kind in [
        NvidiaHandleKind::Backend,
        NvidiaHandleKind::Device,
        NvidiaHandleKind::Queue,
        NvidiaHandleKind::Event,
        NvidiaHandleKind::Allocation,
        NvidiaHandleKind::Model,
        NvidiaHandleKind::Executable,
    ] {
        all.push(("unknown-handle", R::UnknownHandle(kind)));
        all.push(("still-held", R::StillHeld(kind)));
    }
    all.push((
        "stale",
        R::StaleGeneration {
            expected: 3,
            observed: 2,
        },
    ));
    for defect in [
        NvidiaIdentityDefect::StructSize,
        NvidiaIdentityDefect::MissingIntent,
        NvidiaIdentityDefect::SecurityContext,
        NvidiaIdentityDefect::Tenant,
    ] {
        all.push(("identity", R::Identity(defect)));
    }
    for phase in [
        LifecyclePhase::Active,
        LifecyclePhase::Draining,
        LifecyclePhase::Quiesced,
        LifecyclePhase::Released,
        LifecyclePhase::Detached,
    ] {
        all.push(("not-accepting", R::NotAcceptingWork(phase)));
    }
    all.push(("out-of-order", R::LifecycleOutOfOrder));
    for resource in [
        ActiveResource::Request,
        ActiveResource::Lease,
        ActiveResource::Callback,
    ] {
        all.push(("still-held-resource", R::StillHeldResource(resource)));
    }
    all.push((
        "device-allocation-live",
        R::DeviceAllocationLive {
            allocation: 0x2a,
            bytes: 4096,
            live: 2,
        },
    ));
    all.push(("drafter-lent", R::DrafterLent { target: 0x10 }));
    all.push(("malformed", R::MalformedStruct("a seat context of 7 bytes")));
    all.push((
        "invalid-call",
        R::InvalidCall("a batch that names one seat twice"),
    ));
    all.push(("empty", R::Empty));
    all.push(("too-large", R::TooLarge));
    all.push(("out-of-device-memory", R::OutOfDeviceMemory));
    all.push((
        "speech-input-refused",
        R::SpeechInputRefused("piper voice: 4294967296 does not fit a kernel word".to_owned()),
    ));
    all.push((
        "import-missed",
        R::ImportMissed("the image is not this model's layout for its positions"),
    ));
    all.push((
        "import-missed-store",
        R::ImportMissed("the seat holds blocks of the host key/value store"),
    ));
    all.push((
        "records-short-state",
        R::RecordsShort {
            bytes: 9_175_040,
            need: "state",
        },
    ));
    all.push((
        "pool-blocks-short",
        R::PoolBlocksShort {
            bytes_short: 3 << 20,
        },
    ));
    all.push(("allocation-beyond-card", R::AllocationBeyondCard));
    all.push(("card-held-elsewhere", R::CardHeldElsewhere));
    all.push(("nothing-in-flight", R::NothingInFlight));
    all.push(("allocation-rows-full", R::AllocationRowsFull));
    for gap in [
        NvidiaIdentityGap::Domain,
        NvidiaIdentityGap::Bus,
        NvidiaIdentityGap::Device,
    ] {
        all.push(("identity-unrepresentable", R::IdentityUnrepresentable(gap)));
    }
    for why in [
        "the shape has no attention layer",
        "the head width 96 has no kernel",
        "a working set past the card's memory",
    ] {
        all.push(("placement-unanswered", R::PlacementUnanswered(why)));
    }
    for why in [
        "the destination encoding 77 is not read by any kernel",
        "a head dimension of 80",
        "the row width 7 is not a multiple of the tile",
        "the format q3_k",
        "the quantization of the head",
        "a working set that would exceed the card",
        "schedule class 9",
        "a request that does not fit the pool",
    ] {
        all.push(("not-computed", R::NotComputed(why.to_owned())));
    }
    for why in [
        "the layer width 7 is not a multiple of the group",
        "an RMS epsilon of NaN is not finite and positive",
        "the budget of the weights",
        format!("x{}", "é".repeat(300)).leak(),
    ] {
        all.push(("model-manifest", R::ModelManifest(why.to_owned())));
    }
    all.push(("artifact-hash", R::ArtifactHashMismatch));
    all.push((
        "chunk-mismatch",
        R::ModelChunkMismatch {
            tensor: "blk.3.attn_q.weight".to_owned(),
            leaf: 12,
        },
    ));
    all.push(("poisoned", R::ModelLoadPoisoned));
    all.push(("out-of-range", R::OutOfRange));
    all.push(("verify-not-planned", R::VerifyNotPlanned));
    all.push(("verify-lanes-full", R::VerifyLanesFull { lanes: 3 }));
    all.push((
        "records-short",
        R::RecordsShort {
            bytes: 83_886_080,
            need: "ring",
        },
    ));
    all.push((
        "tower-region",
        R::TowerRegionExhausted {
            wanted: 40,
            free: 12,
        },
    ));
    all.push(("verify-passes-pending", R::VerifyPassesPending { sets: 2 }));
    for why in [
        "seat 2: the card has no room for it",
        "seat 1: launch failed with CUDA error 700",
    ] {
        all.push((
            "prefill-rows-partial",
            R::PrefillRowsPartial(why.to_owned()),
        ));
    }
    for effect in [
        AfterEffect::Room {
            what: "pool",
            bytes_short: 3_145_728,
        },
        AfterEffect::Records {
            bytes: 8192,
            need: "ring",
        },
        AfterEffect::Records {
            bytes: 1_048_576,
            need: "state",
        },
        AfterEffect::StatePages,
        AfterEffect::StagedRequest,
        AfterEffect::Busy,
    ] {
        all.push(("busy-after-effect", R::BusyAfterEffect(effect)));
    }
    all.push(("step-in-flight", R::StepInFlight("one plain step")));
    all.push(("state-pages-dry", R::StatePagesDry));
    all.push(("staged-request", R::StagedRequestHolds));
    all.push(("seat-poisoned", R::SeatPoisoned));
    all.push(("seat-ids-exhausted", R::SeatIdsExhausted));
    all.push(("seat-in-use", R::SeatInUse("holds positions")));
    all.push((
        "ticket-cancelled",
        R::TicketCancelled("the model was released"),
    ));
    all.push(("drafter-image-given-back", R::DrafterImageGivenBack));
    all.push((
        "pool-short",
        crate::engine::pool_device::pool_refusal(tenta_pool_runtime::PoolRefusal::ImportShort {
            blocks: 64,
            bytes_short: 2_097_152,
        }),
    ));
    all.push((
        "pool-never-holds",
        R::PoolNeverHolds("a claim of 4096 blocks past the pool's 2048".to_owned()),
    ));
    all.push((
        "load-peak-short",
        R::LoadPeakShort {
            arena: 19_004_889_838,
            beside: 20_500_000_000,
            staging: 0,
            room: 30_000_000_000,
        },
    ));
    all.push((
        "load-peak-short",
        R::LoadPeakShort {
            arena: 0,
            beside: 99_000_000_000,
            staging: 74_760_192,
            room: 98_000_000_000,
        },
    ));
    all.push((
        "host-arena-short",
        R::HostArenaShort {
            bytes: 19_004_889_838,
        },
    ));
    all.push((
        "scratch-short",
        R::ScratchShort {
            bytes: 153_092_096,
            asked: 191_365_120,
        },
    ));
    all.push((
        "speech-input-past-the-working-set",
        R::SpeechInputRefused(
            "piper voice: a run's scratch of 5000000000 bytes is past the 4835383296 bytes the voice's working set \
             declares for it: no retry serves it"
                .to_owned(),
        ),
    ));
    all.push((
        "pool-past-the-addressable",
        R::PoolPastTheAddressable {
            named: "every seat's whole window (POOL_WHOLE)",
            blocks: 131_080,
            most: 131_072,
        },
    ));
    all.push((
        "driver",
        R::Driver {
            call: "launch",
            code: 700,
        },
    ));
    for (call, code) in [("card-lock", 0), ("cuMemAlloc", 2), ("cuMemcpyDtoH", 999)] {
        all.push((
            "from-driver",
            NvidiaRefusal::from(DriverError {
                call,
                code,
                name: String::new(),
                log: String::new(),
            }),
        ));
    }
    all
}

/// One graph error of each shape.
fn graph_errors() -> Vec<(&'static str, NvidiaGraphError)> {
    use NvidiaGraphError as E;
    use tenta_schedule::graph::GraphRefusal as G;
    vec![
        ("invalid", E::Invalid("span")),
        (
            "unsupported",
            E::Unsupported("the card's memory can never hold this load"),
        ),
        ("unsupported", E::Unsupported("the element type bf16")),
        ("unsupported", E::Unsupported("a Conv of 5 dimensions")),
        ("busy", E::Busy("the graph class is held by other loads")),
        ("busy", E::Busy("the weights span could not be allocated")),
        (
            "busy",
            E::Busy("the card could not give the load its seats"),
        ),
        ("busy", E::Busy("a run holds the load")),
        ("denied", E::Denied),
        ("already-released", E::AlreadyReleased),
        (
            "admission",
            E::Admission(G::UnknownOperation { operation: 4 }),
        ),
        ("admission", E::Admission(G::NotExecutable { operation: 2 })),
        (
            "leaf",
            E::Leaf(tenta_execution_artifact::LeafRefusal::OutsideSpan),
        ),
        (
            "backend",
            NvidiaGraphError::backend(&NvidiaRefusal::OutOfDeviceMemory),
        ),
        (
            "backend",
            NvidiaGraphError::backend(&NvidiaRefusal::StaleGeneration {
                expected: 3,
                observed: 2,
            }),
        ),
        (
            "backend",
            NvidiaGraphError::backend(&NvidiaRefusal::NotAcceptingWork(LifecyclePhase::Draining)),
        ),
        (
            "device",
            E::Device("DriverError { call: \"cuLaunchKernel\", code: 700 }".to_owned()),
        ),
    ]
}

fn line(
    label: &str,
    display: &str,
    status: tenta_device::plugin::status::Status,
    record: Option<Reason>,
) -> String {
    let record = record.map_or_else(
        || "none".to_owned(),
        |record| {
            format!(
                "{} {:?}",
                record.code,
                record.text().unwrap_or("<not utf-8>")
            )
        },
    );
    format!("{label} | {display} | {status:?} | {record}")
}

/// The table as this build answers it.
fn table() -> Vec<String> {
    let mut lines: Vec<String> = refusals()
        .iter()
        .map(|(label, refusal)| {
            line(
                label,
                &refusal.to_string(),
                refusal.status(),
                tenta_device::plugin::refusal::record_of(refusal),
            )
        })
        .collect();
    lines.extend(graph_errors().iter().map(|(label, error)| {
        line(
            &format!("graph {label}"),
            &format!("{error:?}"),
            error.status(),
            tenta_device::plugin::refusal::record_of(error),
        )
    }));
    lines
}

/// The table this backend answers through the shared refusal layer. It was captured on 2f85904cc before the adoption
/// (SHA-256 `aa0bf186...ab9f2a` of the capture) and differs from it only where the adoption moved an answer on purpose:
/// a malformed struct answers `VERSION_MISMATCH` (was `INVALID`); a sentence naming "exceed" records `MEMORY` (was
/// `OTHER`); a graph `BUSY` that no run holds records `MEMORY` (was nothing); a graph's backend refusal carries its class;
/// and the new `InvalidCall` row (the well-formed calls `MalformedStruct` had carried, still `INVALID`). The shared pool
/// manager's two refusals (`PoolShort`, `PoolNeverHolds`, ADR-0069 step 2b-1) are rows added after. The `BUSY`s that are not
/// room (`StillHeld`, `StillHeldResource`, `StepInFlight`, `SeatInUse`, `VerifyLanesFull`, `VerifyPassesPending`) record
/// `OTHER` since 2026-11-19 (they recorded nothing, which left an earlier word's record for the host to read). Rows added
/// after: the pool's shortfall at an admission (`PoolBlocksShort`, its detail the bytes the batch lacks), a named pool past
/// the blocks a model's pool addresses (`PoolPastTheAddressable`, `OTHER`) and a voice's figure past a kernel word
/// (`SpeechInputRefused`, `OTHER`); an import's miss no room cures (`ImportMissed`, `OTHER`) and a state page an import's
/// room lacks (`RecordsShort`, need `state`, `MEMORY`).
/// A device closed with a live allocation (`DeviceAllocationLive`, naming the first row and the count) and a drafter
/// released or lent again while a target holds it (`DrafterLent`, naming the target) are `BUSY` with `OTHER`.
/// A load's staging arena past the card's room (`LoadPeakShort`) and one the host's allocator refused
/// (`HostArenaShort`), both `BUSY` with `MEMORY`, are rows added on 2026-11-19, as is a voice's scratch the card had no
/// memory for (`ScratchShort`). A load short of room whose streamed gate|up halves stage on the host names that staging
/// (`LoadPeakShort` with `staging`, 2026-12-19).
const GOLDEN: &str = r#"unknown-handle | unknown backend handle | Status(1) | none
still-held | backend is still held | Status(3) | 8 "backend is still held"
unknown-handle | unknown device handle | Status(1) | none
still-held | device is still held | Status(3) | 8 "device is still held"
unknown-handle | unknown queue handle | Status(1) | none
still-held | queue is still held | Status(3) | 8 "queue is still held"
unknown-handle | unknown event handle | Status(1) | none
still-held | event is still held | Status(3) | 8 "event is still held"
unknown-handle | unknown allocation handle | Status(1) | none
still-held | allocation is still held | Status(3) | 8 "allocation is still held"
unknown-handle | unknown model handle | Status(1) | none
still-held | model is still held | Status(3) | 8 "model is still held"
unknown-handle | unknown executable handle | Status(1) | none
still-held | executable is still held | Status(3) | 8 "executable is still held"
stale | handle of generation 2, live generation is 3 | Status(5) | none
identity | submit identity: StructSize | Status(1) | none
identity | submit identity: MissingIntent | Status(1) | none
identity | submit identity: SecurityContext | Status(8) | none
identity | submit identity: Tenant | Status(8) | none
not-accepting | not accepting work in active | Status(4) | none
not-accepting | not accepting work in draining | Status(4) | none
not-accepting | not accepting work in quiesced | Status(4) | none
not-accepting | not accepting work in released | Status(4) | none
not-accepting | not accepting work in detached | Status(4) | none
out-of-order | lifecycle transition out of order | Status(1) | none
still-held-resource | a Request is still outstanding | Status(3) | 8 "a Request is still outstanding"
still-held-resource | a Lease is still outstanding | Status(3) | 8 "a Lease is still outstanding"
still-held-resource | a Callback is still outstanding | Status(3) | 8 "a Callback is still outstanding"
device-allocation-live | live allocations on the device: 2; the first is allocation 0x2a of 4096 bytes | Status(3) | 8 "live allocations on the device: 2; the first is allocation 0x2a of 4096 bytes"
drafter-lent | the drafter is lent to target model 0x10 | Status(3) | 8 "the drafter is lent to target model 0x10"
malformed | malformed struct: a seat context of 7 bytes | Status(7) | none
invalid-call | invalid call: a batch that names one seat twice | Status(1) | none
empty | a zero-length request | Status(1) | none
too-large | the range is past what the allocation holds | Status(1) | none
out-of-device-memory | the card has no room for it | Status(3) | 6 "the card has no room for it"
speech-input-refused | piper voice: 4294967296 does not fit a kernel word | Status(1) | 8 "piper voice: 4294967296 does not fit a kernel word"
import-missed | import-missed: the image is not this model's layout for its positions | Status(1) | 8 "import-missed: the image is not this model's layout for its positions"
import-missed-store | import-missed: the seat holds blocks of the host key/value store | Status(1) | 8 "import-missed: the seat holds blocks of the host key/value store"
records-short-state | records-short bytes=9175040 need=state | Status(3) | 6 "records-short bytes=9175040 need=state"
pool-blocks-short | the card has no room for it: bytes_short=3145728 | Status(3) | 6 "the card has no room for it: bytes_short=3145728"
allocation-beyond-card | the allocation is larger than the card holds | Status(1) | 6 "the allocation is larger than the card holds"
card-held-elsewhere | the card is held by another opener | Status(3) | 8 "the card is held by another opener"
nothing-in-flight | nothing of this backend is in flight | Status(1) | none
allocation-rows-full | every allocation row is live | Status(3) | 6 "every allocation row is live"
identity-unrepresentable | the PCI address does not fit the report: Domain | Status(1) | none
identity-unrepresentable | the PCI address does not fit the report: Bus | Status(1) | none
identity-unrepresentable | the PCI address does not fit the report: Device | Status(1) | none
placement-unanswered | no placement figure: the shape has no attention layer | Status(1) | 8 "no placement figure: the shape has no attention layer"
placement-unanswered | no placement figure: the head width 96 has no kernel | Status(1) | 7 "no placement figure: the head width 96 has no kernel"
placement-unanswered | no placement figure: a working set past the card's memory | Status(1) | 6 "no placement figure: a working set past the card's memory"
not-computed | not computed by this backend: the destination encoding 77 is not read by any kernel | Status(1) | 4 "not computed by this backend: the destination encoding 77 is not read by any kernel"
not-computed | not computed by this backend: a head dimension of 80 | Status(1) | 7 "not computed by this backend: a head dimension of 80"
not-computed | not computed by this backend: the row width 7 is not a multiple of the tile | Status(1) | 3 "not computed by this backend: the row width 7 is not a multiple of the tile"
not-computed | not computed by this backend: the format q3_k | Status(1) | 2 "not computed by this backend: the format q3_k"
not-computed | not computed by this backend: the quantization of the head | Status(1) | 2 "not computed by this backend: the quantization of the head"
not-computed | not computed by this backend: a working set that would exceed the card | Status(1) | 6 "not computed by this backend: a working set that would exceed the card"
not-computed | not computed by this backend: schedule class 9 | Status(1) | 8 "not computed by this backend: schedule class 9"
not-computed | not computed by this backend: a request that does not fit the pool | Status(1) | 6 "not computed by this backend: a request that does not fit the pool"
model-manifest | the model artifact: the layer width 7 is not a multiple of the group | Status(1) | 3 "the model artifact: the layer width 7 is not a multiple of the group"
model-manifest | the model artifact: an RMS epsilon of NaN is not finite and positive | Status(1) | 8 "the model artifact: an RMS epsilon of NaN is not finite and positive"
model-manifest | the model artifact: the budget of the weights | Status(1) | 6 "the model artifact: the budget of the weights"
model-manifest | the model artifact: xéééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééé | Status(1) | 8 "the model artifact: xééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééééé"
artifact-hash | a content address or digest does not match its bytes | Status(1) | 8 "a content address or digest does not match its bytes"
chunk-mismatch | leaf 12 of tensor blk.3.attn_q.weight does not match the manifest | Status(1) | 8 "leaf 12 of tensor blk.3.attn_q.weight does not match the manifest"
poisoned | the model load was poisoned | Status(1) | none
out-of-range | a byte range outside its arena | Status(1) | none
verify-not-planned | speculative verify was not planned (verify-lanes 0) | Status(2) | 8 "speculative verify was not planned (verify-lanes 0)"
verify-lanes-full | every one of the 3 verify lanes holds a pending run | Status(3) | 8 "every one of the 3 verify lanes holds a pending run"
records-short | records-short bytes=83886080 need=ring | Status(3) | 6 "records-short bytes=83886080 need=ring"
tower-region | tower-region-exhausted: the image needs 40 blocks of the region pool and 12 are free | Status(3) | 6 "tower-region-exhausted: the image needs 40 blocks of the region pool and 12 are free"
verify-passes-pending | 2 verify passes are waiting for their commits (VERIFY_SAVED_SETS) | Status(3) | 8 "2 verify passes are waiting for their commits (VERIFY_SAVED_SETS)"
prefill-rows-partial | a batched prefill failed after it began: seat 2: the card has no room for it | Status(12) | 8 "a batched prefill failed after it began: seat 2: the card has no room for it"
prefill-rows-partial | a batched prefill failed after it began: seat 1: launch failed with CUDA error 700 | Status(12) | 8 "a batched prefill failed after it began: seat 1: launch failed with CUDA error 700"
busy-after-effect | pool_room_short: pool bytes_short=3145728 | Status(12) | 6 "pool_room_short: pool bytes_short=3145728"
busy-after-effect | records-short bytes=8192 need=ring | Status(12) | 6 "records-short bytes=8192 need=ring"
busy-after-effect | records-short bytes=1048576 need=state | Status(12) | 6 "records-short bytes=1048576 need=state"
busy-after-effect | state-pages: every slot of the pool is held by an acquired seat | Status(12) | 8 "state-pages: every slot of the pool is held by an acquired seat"
busy-after-effect | staged-request: the staged request holds the room | Status(12) | 8 "staged-request: the staged request holds the room"
busy-after-effect | busy-after-effect=busy: a step's seats moved before the refusal | Status(12) | 8 "busy-after-effect=busy: a step's seats moved before the refusal"
step-in-flight | a step is in flight: one plain step | Status(3) | 8 "a step is in flight: one plain step"
state-pages-dry | state-pages: every slot of the pool is held by an acquired seat | Status(3) | 8 "state-pages: every slot of the pool is held by an acquired seat"
staged-request | staged-request: the staged request holds the room | Status(3) | 8 "staged-request: the staged request holds the room"
seat-poisoned | seat-poisoned: a compaction moved its blocks and its row could not be written; release it | Status(1) | 8 "seat-poisoned: a compaction moved its blocks and its row could not be written; release it"
seat-ids-exhausted | seat-ids: every id of the range is acquired | Status(3) | 8 "seat-ids: every id of the range is acquired"
seat-in-use | the seat is in use: holds positions | Status(3) | 8 "the seat is in use: holds positions"
ticket-cancelled | the ticket was cancelled: the model was released | Status(10) | none
drafter-image-given-back | drafter-image-given-back: the drafter's sealed image was given back after its first attach wrote it to the card, so no copy is left to attach from; a detached drafter must be released and loaded again to attach again | Status(1) | 8 "drafter-image-given-back: the drafter's sealed image was given back after its first attach wrote it to the card, so no copy is left to attach from; a detached drafter must be released and loaded again to attach again"
pool-short | the card cannot place an image of 64 blocks now beside its other workspaces bytes_short=2097152 | Status(3) | 6 "the card cannot place an image of 64 blocks now beside its other workspaces bytes_short=2097152"
pool-never-holds | a claim of 4096 blocks past the pool's 2048 | Status(1) | 6 "a claim of 4096 blocks past the pool's 2048"
load-peak-short | load_peak_short: the load's arena of 19004889838 bytes beside 20500000000 bytes of weights, working set and pool needs 39504889838 bytes of memory while it loads, and the card has 30000000000 free | Status(3) | 6 "load_peak_short: the load's arena of 19004889838 bytes beside 20500000000 bytes of weights, working set and pool needs 39504889838 bytes of memory while it loads, and the card has 30000000000 free"
load-peak-short | load_peak_short: the load's arena of 0 bytes beside 99000000000 bytes of weights, working set, pool and gate|up staging (74760192 bytes of the streamed halves held until their partners arrive) needs 99000000000 bytes of memory while it loads, and the card has 98000000000 free | Status(3) | 6 "load_peak_short: the load's arena of 0 bytes beside 99000000000 bytes of weights, working set, pool and gate|up staging (74760192 bytes of the streamed halves held until their partners arrive) needs 99000000000 bytes of memory while it loads, and the card "
host-arena-short | host_arena_short: the load's arena of 19004889838 bytes could not be allocated in host memory | Status(3) | 6 "host_arena_short: the load's arena of 19004889838 bytes could not be allocated in host memory"
scratch-short | scratch_short: a run's scratch could not be allocated on the card bytes=153092096 asked=191365120 | Status(3) | 6 "scratch_short: a run's scratch could not be allocated on the card bytes=153092096 asked=191365120"
speech-input-past-the-working-set | piper voice: a run's scratch of 5000000000 bytes is past the 4835383296 bytes the voice's working set declares for it: no retry serves it | Status(1) | 8 "piper voice: a run's scratch of 5000000000 bytes is past the 4835383296 bytes the voice's working set declares for it: no retry serves it"
pool-past-the-addressable | pool_past_the_addressable_blocks: every seat's whole window (POOL_WHOLE) is a pool of 131080 blocks and this model's pool addresses at most 131072; a smaller window, fewer seats or a pool cut to what fits holds it | Status(1) | 8 "pool_past_the_addressable_blocks: every seat's whole window (POOL_WHOLE) is a pool of 131080 blocks and this model's pool addresses at most 131072; a smaller window, fewer seats or a pool cut to what fits holds it"
driver | launch failed with CUDA error 700 | Status(6) | 8 "launch failed with CUDA error 700"
from-driver | the card is held by another opener | Status(3) | 8 "the card is held by another opener"
from-driver | the card has no room for it | Status(3) | 6 "the card has no room for it"
from-driver | cuMemcpyDtoH failed with CUDA error 999 | Status(6) | 8 "cuMemcpyDtoH failed with CUDA error 999"
graph invalid | Invalid("span") | Status(1) | none
graph unsupported | Unsupported("the card's memory can never hold this load") | Status(2) | 6 "the card's memory can never hold this load"
graph unsupported | Unsupported("the element type bf16") | Status(2) | 8 "the element type bf16"
graph unsupported | Unsupported("a Conv of 5 dimensions") | Status(2) | 8 "a Conv of 5 dimensions"
graph busy | Busy("the graph class is held by other loads") | Status(3) | 6 "the graph load has no room: the graph class is held by other loads"
graph busy | Busy("the weights span could not be allocated") | Status(3) | 6 "the graph load has no room: the weights span could not be allocated"
graph busy | Busy("the card could not give the load its seats") | Status(3) | 6 "the graph load has no room: the card could not give the load its seats"
graph busy | Busy("a run holds the load") | Status(3) | none
graph denied | Denied | Status(8) | none
graph already-released | AlreadyReleased | Status(11) | none
graph admission | Admission(UnknownOperation { operation: 4 }) | Status(2) | 8 "Admission(UnknownOperation { operation: 4 })"
graph admission | Admission(NotExecutable { operation: 2 }) | Status(2) | 8 "Admission(NotExecutable { operation: 2 })"
graph leaf | Leaf(OutsideSpan) | Status(1) | 8 "Leaf(OutsideSpan)"
graph backend | Backend(Busy) | Status(3) | none
graph backend | Backend(StaleGeneration) | Status(5) | none
graph backend | Backend(Draining) | Status(4) | none
graph device | Device("DriverError { call: \"cuLaunchKernel\", code: 700 }") | Status(6) | 8 "Device(\"DriverError { call: \\\"cuLaunchKernel\\\", code: 700 }\")""#;

/// **Every refusal answers its golden status and record.** The table is every `NvidiaRefusal` variant (with its handle
/// kinds, identity defects and gaps, phases, held resources, and sentences that name each group 39 code, one past the
/// record's 256 bytes), the three driver errors it is made from, and every graph error. **Mutation.** Change a variant's
/// class or reason rule, or a word of the classifier: a line differs.
#[test]
fn every_refusal_answers_its_golden_status_and_record() {
    let answered = table();
    let golden: Vec<&str> = GOLDEN.lines().collect();
    let differs: Vec<String> = answered
        .iter()
        .enumerate()
        .filter(|(index, line)| golden.get(*index) != Some(&line.as_str()))
        .map(|(index, line)| format!("{index}: {line}\n   golden: {:?}", golden.get(index)))
        .collect();
    assert!(
        differs.is_empty() && golden.len() == answered.len(),
        "{} lines differ ({} golden, {} answered):\n{}\n--- the table this build answers ---\n{}",
        differs.len(),
        golden.len(),
        answered.len(),
        differs.join("\n"),
        answered.join("\n")
    );
}
