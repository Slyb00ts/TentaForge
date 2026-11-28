// =============================================================================
// File: tests.rs
// Description: What this crate refuses, and what it computes. Every collective has a test that
//              fails when a member's contribution is omitted and one that fails when it is merely
//              changed — the second is the one that proves the contribution was load-bearing.
// =============================================================================

use crate::canonical::{ROUTING_SCHEMA, domain};
use crate::communicator::{Communicator, CommunicatorState};
use crate::cost::CollectiveCostInputs;
use crate::error::{CollectiveError, CollectiveErrorClass, CollectiveErrorKind};
use crate::execute::execute_schedule;
use crate::limits::CollectiveLimits;
use crate::moe::{
    ExpertDescriptor, ExpertFeedForward, ExpertPlacement, MoeRegion, MoeStage, RouterToken,
    dot_product_score_id, gated_silu_activation_id, sigmoid_normalization_id,
    softmax_over_selected_id,
};
use crate::ops::{
    CollectiveBuffer, CollectiveKind, CollectiveOp, CollectiveShape, CollectiveTarget,
    CollectiveTicket, ContributionSet, ElementKind, ReductionOperator,
};
use crate::parallelism::{
    DeviceIndex, DeviceSet, ParallelismKind, ParallelismStrategy, RegionName, RegionParallelismMap,
    RegionShape,
};
use crate::rank::{CollectiveEndpoint, MemberSet, RankId};
use crate::runtime::{CollectiveRuntime, ReferenceCollectiveRuntime, TopologyPlan};
use crate::schedule::ReductionSchedule;
use crate::shard::{ShardDraft, ShardSet};
use crate::topology::{GroupWidth, LevelFold, Topology};
use crate::wire::{
    CONTRIBUTION_FIELDS, CONTRIBUTION_HEADER_BYTES, CONTRIBUTION_VERSION, ContributionField,
    decode_contribution, encode_contribution,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use tenta_core_types::{SecurityContextId, TenantId};
use tenta_ir::high::{
    DeterministicTieBreak, ExpertCapacityPolicy, ExpertOverflowPolicy, ExpertSelectionSpec,
    MoERoutingSpec, RouterNormalization, RouterScoreFunction,
};
use tenta_ir::identity::ExpertId;
use tenta_transport::plane::{
    ControlDecision, ControlEpoch, ControlGate, ControlMessage, ControlPayload, DegradationPolicy,
    LogicalTime, TransportNodeId,
};
use tenta_transport::{TransportError, TransportErrorKind};

// ---- scaffolding ---------------------------------------------------------------------------

fn identity(tenant: u64, context: u64) -> tenta_transport::frame::TransferIdentity {
    tenta_transport::frame::TransferIdentity {
        tenant: TenantId::new(tenant).expect("nonzero"),
        security_context: SecurityContextId::new(context).expect("nonzero"),
    }
}

fn node(raw: u64) -> TransportNodeId {
    TransportNodeId::new(raw).expect("nonzero")
}

fn endpoint(raw: u64) -> CollectiveEndpoint {
    CollectiveEndpoint::new(node(raw), identity(1, 1))
}

fn members(count: u64) -> Vec<CollectiveEndpoint> {
    (1..=count).map(endpoint).collect()
}

/// A real group of `count` members, for the MoE region and anything else that needs one.
///
/// Added 2026-08-24: `MoeRegion::execute` used to take a bare rank count, so a test could believe
/// in a group nothing had built.
fn member_set(count: u64) -> MemberSet {
    MemberSet::new(&members(count), &limits()).expect("a group of distinct nodes")
}

/// The first `count` devices, as a placement. Chapter 27's disjoint rows name their own ranges.
fn devices(count: u32) -> DeviceSet {
    DeviceSet::range(0, count.saturating_sub(1)).expect("at least one device")
}

fn limits() -> CollectiveLimits {
    CollectiveLimits::new(64, 4_096, 256, 4_096).expect("no zero, nothing past a ceiling")
}

fn gate() -> ControlGate {
    ControlGate::new(node(1), 10_000, DegradationPolicy::Suspend).expect("ttl is not zero")
}

fn runtime(plan: TopologyPlan) -> ReferenceCollectiveRuntime {
    ReferenceCollectiveRuntime::new(limits(), plan, gate())
}

fn communicator(count: u64, plan: TopologyPlan) -> (ReferenceCollectiveRuntime, Communicator) {
    let runtime = runtime(plan);
    let communicator = runtime
        .create_communicator(&members(count))
        .expect("a group of distinct nodes under one identity");
    (runtime, communicator)
}

fn contributions(values: &[Vec<f32>]) -> ContributionSet {
    let mut set = ContributionSet::new();
    for (index, buffer) in values.iter().enumerate() {
        set.insert(
            RankId::new(index as u32),
            CollectiveBuffer::F32(buffer.clone()),
        )
        .expect("one buffer per rank");
    }
    set
}

fn operation(
    communicator: &Communicator,
    kind: CollectiveKind,
    reduction: Option<ReductionOperator>,
    root: Option<RankId>,
    values: &[Vec<f32>],
) -> CollectiveOp {
    let elements = values.first().map_or(0, Vec::len) as u64;
    CollectiveOp::new(
        CollectiveTarget::new(
            communicator.id(),
            communicator.epoch(),
            communicator.identity(),
        ),
        kind,
        reduction,
        root,
        CollectiveShape::new(elements, ElementKind::F32).expect("nonzero"),
        contributions(values),
    )
    .expect("a well-formed declaration")
}

fn f32_outputs(ticket: &CollectiveTicket) -> BTreeMap<u32, Vec<f32>> {
    ticket
        .outputs()
        .iter()
        .map(|(rank, buffer)| {
            (
                rank.get(),
                buffer
                    .as_f32()
                    .expect("an f32 operation gives f32 outputs")
                    .to_vec(),
            )
        })
        .collect()
}

/// Four contributions whose sum is order-sensitive in `f32`.
///
/// `2^24` is the first magnitude at which adding one is not representable, so `((2^24 + 1) + 1)`
/// and `(2^24 + (1 + 1))` are two different numbers. Chosen before any run, because the point of
/// the reorder characterization is to measure a difference that is really there.
fn order_sensitive() -> Vec<Vec<f32>> {
    vec![
        vec![16_777_216.0, 1.0, 0.5, -3.25],
        vec![1.0, 16_777_216.0, 0.25, 7.5],
        vec![1.0, 1.0, 16_777_216.0, 1.5],
        vec![1.0, 1.0, 0.125, 16_777_216.0],
    ]
}

// ---- parallelism ---------------------------------------------------------------------------

#[test]
fn illegal_parallelism_combination_is_rejected() {
    // Expert parallelism on a dense region: there is nothing to be expert-parallel over.
    let refusal = ParallelismStrategy::new(
        &[(ParallelismKind::Tensor, 2), (ParallelismKind::Expert, 4)],
        RegionShape::Dense,
        &devices(8),
    )
    .expect_err("expert parallelism on a dense region is not legal");
    assert_eq!(
        refusal.kind(),
        CollectiveErrorKind::ExpertParallelismWithoutRouting
    );

    // More expert groups than experts.
    let refusal = ParallelismStrategy::new(
        &[(ParallelismKind::Expert, 8)],
        RegionShape::MixtureOfExperts { experts: 4 },
        &devices(8),
    )
    .expect_err("eight expert groups over four experts is not legal");
    assert_eq!(
        refusal.kind(),
        CollectiveErrorKind::ExpertDegreeExceedsExperts {
            degree: 8,
            experts: 4
        }
    );

    // Degrees that do not multiply to the device count are refused, not rounded.
    let refusal = ParallelismStrategy::new(
        &[(ParallelismKind::Tensor, 2), (ParallelismKind::Data, 2)],
        RegionShape::Dense,
        &devices(8),
    )
    .expect_err("2 x 2 is not 8");
    assert_eq!(
        refusal.kind(),
        CollectiveErrorKind::ParallelismWidthMismatch {
            product: 4,
            devices: 8
        }
    );

    // A zero degree, a repeated kind and an empty declaration.
    assert_eq!(
        ParallelismStrategy::new(
            &[(ParallelismKind::Tensor, 0)],
            RegionShape::Dense,
            &devices(1)
        )
        .expect_err("zero is not a degree")
        .kind(),
        CollectiveErrorKind::ZeroParallelismDegree { kind: "tensor" }
    );
    assert_eq!(
        ParallelismStrategy::new(
            &[(ParallelismKind::Tensor, 2), (ParallelismKind::Tensor, 4)],
            RegionShape::Dense,
            &devices(8)
        )
        .expect_err("one kind cannot be declared twice")
        .kind(),
        CollectiveErrorKind::DuplicateParallelismKind { kind: "tensor" }
    );
    assert_eq!(
        ParallelismStrategy::new(&[], RegionShape::Dense, &devices(1))
            .expect_err("replication is `Data` at one, said out loud")
            .kind(),
        CollectiveErrorKind::EmptyParallelismStrategy
    );
}

#[test]
fn unknown_parallelism_kind_is_error() {
    assert_eq!(
        ParallelismKind::parse("tensro")
            .expect_err("a misspelling is not the nearest kind")
            .kind(),
        CollectiveErrorKind::UnknownParallelismKind
    );
    assert_eq!(
        ParallelismKind::from_code(9)
            .expect_err("an unknown code is not a default")
            .kind(),
        CollectiveErrorKind::UnknownParallelismKind
    );
    // Every kind round-trips through both spellings, so the refusal above is a real boundary.
    for kind in ParallelismKind::ALL {
        assert_eq!(ParallelismKind::parse(kind.as_str()).expect("known"), kind);
        assert_eq!(
            ParallelismKind::from_code(kind.code()).expect("known"),
            kind
        );
    }
}

#[test]
fn chapter_27_example_is_expressible_per_region() {
    // Chapter 27's own example, all **six** rows:
    //
    //     Embedding:      replicated
    //     Attention:      TP=8
    //     MoE:            TP=2, EP=4
    //     Output head:    TP=4
    //     Vision encoder: GPU0..1
    //     Language:       GPU2..7
    //
    // Rewritten 2026-08-24. This test built four of the six and its own comment miscounted them as
    // five, while the last two rows — two regions on *disjoint device sets* — were not expressible
    // at all, because `ParallelismStrategy` carried a device count and no device identity. The type
    // now carries a `DeviceSet`, so both halves of the example are values rather than prose.
    let mut map = RegionParallelismMap::new();
    map.assign(
        RegionName::new("embedding").expect("canonical"),
        ParallelismStrategy::new(
            &[(ParallelismKind::Data, 1)],
            RegionShape::Dense,
            &DeviceSet::range(0, 0).expect("one device"),
        )
        .expect("replicated"),
    )
    .expect("first assignment");
    map.assign(
        RegionName::new("attention").expect("canonical"),
        ParallelismStrategy::new(
            &[(ParallelismKind::Tensor, 8)],
            RegionShape::Dense,
            &DeviceSet::range(0, 7).expect("eight devices"),
        )
        .expect("tp8"),
    )
    .expect("first assignment");
    map.assign(
        RegionName::new("moe").expect("canonical"),
        ParallelismStrategy::new(
            &[(ParallelismKind::Tensor, 2), (ParallelismKind::Expert, 4)],
            RegionShape::MixtureOfExperts { experts: 16 },
            &DeviceSet::range(0, 7).expect("eight devices"),
        )
        .expect("tp2 x ep4"),
    )
    .expect("first assignment");
    map.assign(
        RegionName::new("output-head").expect("canonical"),
        ParallelismStrategy::new(
            &[(ParallelismKind::Tensor, 4)],
            RegionShape::Dense,
            &DeviceSet::range(0, 3).expect("four devices"),
        )
        .expect("tp4"),
    )
    .expect("first assignment");
    // The two rows that used to be inexpressible: one model, two placements, no shared device.
    map.assign(
        RegionName::new("vision-encoder").expect("canonical"),
        ParallelismStrategy::new(
            &[(ParallelismKind::Tensor, 2)],
            RegionShape::Dense,
            &DeviceSet::range(0, 1).expect("gpu0..1"),
        )
        .expect("vision encoder on gpu0..1"),
    )
    .expect("first assignment");
    map.assign(
        RegionName::new("language").expect("canonical"),
        ParallelismStrategy::new(
            &[(ParallelismKind::Tensor, 6)],
            RegionShape::Dense,
            &DeviceSet::range(2, 7).expect("gpu2..7"),
        )
        .expect("language stack on gpu2..7"),
    )
    .expect("first assignment");
    assert_eq!(map.regions().len(), 6);

    let vision = map
        .strategy_of(&RegionName::new("vision-encoder").expect("canonical"))
        .expect("assigned");
    let language = map
        .strategy_of(&RegionName::new("language").expect("canonical"))
        .expect("assigned");
    // The property the chapter's last two rows state, asked of the values rather than of a reader.
    assert!(
        vision.devices().is_disjoint(language.devices()),
        "gpu0..1 and gpu2..7 are the same placement, so the example is still not expressible"
    );
    assert_eq!(
        vision.devices().devices(),
        &[DeviceIndex::new(0), DeviceIndex::new(1)]
    );
    assert_eq!(language.devices().len(), 6);
    // And two regions that *do* share devices are not disjoint, so the check above is load-bearing
    // rather than true of everything.
    let attention = map
        .strategy_of(&RegionName::new("attention").expect("canonical"))
        .expect("assigned");
    assert!(!attention.devices().is_disjoint(vision.devices()));

    let moe = map
        .strategy_of(&RegionName::new("moe").expect("canonical"))
        .expect("assigned");
    assert_eq!(moe.width(), 8);
    assert_eq!(moe.devices().len(), 8);
    assert!(
        moe.required_collectives()
            .contains(&CollectiveKind::AllToAll)
    );
    assert!(
        moe.required_collectives()
            .contains(&CollectiveKind::AllReduce)
    );

    // A second assignment to one region is refused rather than silently winning.
    assert_eq!(
        map.assign(
            RegionName::new("moe").expect("canonical"),
            ParallelismStrategy::new(
                &[(ParallelismKind::Tensor, 1)],
                RegionShape::Dense,
                &DeviceSet::range(0, 0).expect("one device"),
            )
            .expect("tp1"),
        )
        .expect_err("one region, one strategy")
        .kind(),
        CollectiveErrorKind::DuplicateRegionAssignment
    );
}

#[test]
fn a_device_set_refuses_an_empty_placement_and_a_repeated_device() {
    // Written 2026-08-24 with `DeviceSet`. A placement is a set, so a device named twice would
    // count twice against the product of the degrees and let a two-device region claim a width of
    // three.
    assert_eq!(
        DeviceSet::new(&[])
            .expect_err("a region on no device")
            .kind(),
        CollectiveErrorKind::EmptyDeviceSet
    );
    assert_eq!(
        DeviceSet::range(4, 2)
            .expect_err("a range that runs backwards names nothing")
            .kind(),
        CollectiveErrorKind::EmptyDeviceSet
    );
    assert_eq!(
        DeviceSet::new(&[3, 1, 3])
            .expect_err("device three twice")
            .kind(),
        CollectiveErrorKind::DuplicateDevice { device: 3 }
    );
    // Ordered at admission, so the order the caller named them in is not part of the value.
    assert_eq!(
        DeviceSet::new(&[5, 2, 9]).expect("three devices"),
        DeviceSet::new(&[9, 5, 2]).expect("three devices")
    );
    // And the width check is against the set's size, not against a number handed alongside it.
    assert_eq!(
        ParallelismStrategy::new(
            &[(ParallelismKind::Tensor, 4)],
            RegionShape::Dense,
            &DeviceSet::range(0, 2).expect("three devices"),
        )
        .expect_err("four ways over three devices")
        .kind(),
        CollectiveErrorKind::ParallelismWidthMismatch {
            product: 4,
            devices: 3
        }
    );
}

#[test]
fn degree_one_needs_no_collective() {
    // The requirement set is derived from the degrees above one. A TP=1 region reduces across
    // nothing, and saying it needs an all-reduce would make the whole set meaningless.
    let strategy = ParallelismStrategy::new(
        &[(ParallelismKind::Tensor, 1)],
        RegionShape::Dense,
        &devices(1),
    )
    .expect("tp1");
    assert!(strategy.required_collectives().is_empty());
    let strategy = ParallelismStrategy::new(
        &[(ParallelismKind::Tensor, 2)],
        RegionShape::Dense,
        &devices(2),
    )
    .expect("tp2");
    assert!(
        strategy
            .required_collectives()
            .contains(&CollectiveKind::AllReduce)
    );
}

// ---- sharding ------------------------------------------------------------------------------

fn shard(offset: u64, length: u64, owner: Option<u32>) -> ShardDraft {
    ShardDraft {
        offset,
        length,
        write_owner: owner.map(RankId::new),
        required_collectives: BTreeSet::from([CollectiveKind::AllReduce]),
    }
}

#[test]
fn shard_set_with_gap_is_rejected() {
    let (_runtime, comm) = communicator(4, TopologyPlan::Flat);
    let refusal = ShardSet::new(
        1024,
        &[
            shard(0, 256, Some(0)),
            // 256..512 belongs to nobody.
            shard(512, 512, Some(1)),
        ],
        &comm,
    )
    .expect_err("a gap leaves elements nobody computes");
    assert_eq!(refusal.kind(), CollectiveErrorKind::ShardGap { at: 256 });
}

#[test]
fn shard_set_with_overlap_is_rejected() {
    let (_runtime, comm) = communicator(4, TopologyPlan::Flat);
    let refusal = ShardSet::new(
        1024,
        &[shard(0, 600, Some(0)), shard(512, 512, Some(1))],
        &comm,
    )
    .expect_err("an overlap gives one element two writers");
    assert_eq!(
        refusal.kind(),
        CollectiveErrorKind::ShardOverlap { at: 512 }
    );
}

#[test]
fn shard_without_write_owner_is_rejected() {
    let (_runtime, comm) = communicator(4, TopologyPlan::Flat);
    let refusal = ShardSet::new(
        1024,
        &[shard(0, 512, Some(0)), shard(512, 512, None)],
        &comm,
    )
    .expect_err("invariant 14: exactly one write owner, always named");
    assert_eq!(
        refusal.kind(),
        CollectiveErrorKind::ShardWithoutWriteOwner { index: 1 }
    );
}

#[test]
fn shard_set_that_covers_the_extent_is_admitted_and_answers_ownership() {
    let (_runtime, comm) = communicator(4, TopologyPlan::Flat);
    let set = ShardSet::new(
        1024,
        &[
            shard(512, 512, Some(1)),
            // Deliberately out of order: the coverage is checked after sorting, so a legal set is
            // legal however it was written down.
            shard(0, 512, Some(0)),
        ],
        &comm,
    )
    .expect("a complete cover");
    assert_eq!(set.extent(), 1024);
    assert_eq!(set.owner_of(0).expect("covered"), RankId::new(0));
    assert_eq!(set.owner_of(511).expect("covered"), RankId::new(0));
    assert_eq!(set.owner_of(512).expect("covered"), RankId::new(1));
    assert_eq!(
        set.owner_of(1024)
            .expect_err("past the extent is not owned")
            .kind(),
        CollectiveErrorKind::ShardGap { at: 1024 }
    );
    set.check_covers(&[CollectiveKind::AllReduce])
        .expect("declared");
    assert_eq!(
        set.check_covers(&[CollectiveKind::AllToAll])
            .expect_err("not declared by any shard")
            .kind(),
        CollectiveErrorKind::ShardCollectiveNotDeclared {
            code: CollectiveKind::AllToAll.code()
        }
    );
}

#[test]
fn shard_owner_outside_the_group_is_rejected() {
    let (_runtime, comm) = communicator(2, TopologyPlan::Flat);
    let refusal = ShardSet::new(16, &[shard(0, 16, Some(7))], &comm)
        .expect_err("rank seven is not in a group of two");
    assert_eq!(
        refusal.kind(),
        CollectiveErrorKind::ShardOwnerNotAMember { rank: 7 }
    );
    assert_eq!(refusal.class(), CollectiveErrorClass::Cluster);
}

// ---- communicator lifecycle ----------------------------------------------------------------

#[test]
fn stale_membership_epoch_operation_is_rejected() {
    let (runtime, comm) = communicator(4, TopologyPlan::Flat);
    let values = vec![vec![1.0_f32; 4]; 4];

    // A membership change publishes a new communicator at a strictly newer epoch.
    let current = runtime
        .change_membership(comm.id(), &members(4), ControlEpoch::from_raw(9))
        .expect("a membership change publishes a new communicator");
    assert_eq!(current.epoch(), ControlEpoch::from_raw(9));

    // The identical operand at the communicator's own epoch is accepted, so the refusal below is a
    // decision about the epoch rather than a broken operand.
    let live = operation(
        &current,
        CollectiveKind::AllReduce,
        Some(ReductionOperator::Sum),
        None,
        &values,
    );
    runtime.execute(live).expect("the current epoch runs");

    let stale = CollectiveOp::new(
        CollectiveTarget::new(current.id(), ControlEpoch::from_raw(3), current.identity()),
        CollectiveKind::AllReduce,
        Some(ReductionOperator::Sum),
        None,
        CollectiveShape::new(4, ElementKind::F32).expect("nonzero"),
        contributions(&values),
    )
    .expect("a well-formed declaration built for an older epoch");
    let refusal = runtime
        .execute(stale)
        .expect_err("an operation built for an older epoch is refused");
    assert_eq!(
        refusal.kind(),
        CollectiveErrorKind::StaleMembershipEpoch {
            current: 9,
            offered: 3
        }
    );
    assert_eq!(refusal.class(), CollectiveErrorClass::Cluster);

    // A *newer* epoch is refused too: a caller holding a membership this node has not applied
    // would have the group reduce over two different member lists.
    let ahead = CollectiveOp::new(
        CollectiveTarget::new(current.id(), ControlEpoch::from_raw(11), current.identity()),
        CollectiveKind::AllReduce,
        Some(ReductionOperator::Sum),
        None,
        CollectiveShape::new(4, ElementKind::F32).expect("nonzero"),
        contributions(&values),
    )
    .expect("well formed");
    assert_eq!(
        runtime
            .execute(ahead)
            .expect_err("a membership this node has not applied")
            .kind(),
        CollectiveErrorKind::StaleMembershipEpoch {
            current: 9,
            offered: 11
        }
    );
}

#[test]
fn membership_change_invalidates_the_communicator_rather_than_repairing_it() {
    let (runtime, comm) = communicator(4, TopologyPlan::Flat);
    let values = vec![vec![1.0_f32; 4]; 4];
    runtime
        .execute(operation(
            &comm,
            CollectiveKind::AllReduce,
            Some(ReductionOperator::Sum),
            None,
            &values,
        ))
        .expect("the group is live");

    let replacement = runtime
        .change_membership(comm.id(), &members(5), ControlEpoch::from_raw(4))
        .expect("a new membership is a new communicator");
    assert_ne!(replacement.id(), comm.id());
    assert_eq!(replacement.members().len(), 5);
    assert_eq!(
        runtime.communicator(comm.id()).expect("still held").state(),
        CommunicatorState::Invalidated {
            superseded_by: ControlEpoch::from_raw(4)
        }
    );

    let refusal = runtime
        .execute(operation(
            &comm,
            CollectiveKind::AllReduce,
            Some(ReductionOperator::Sum),
            None,
            &values,
        ))
        .expect_err("the retired communicator does not run");
    assert_eq!(
        refusal.kind(),
        CollectiveErrorKind::CommunicatorInvalidated { superseded_by: 4 }
    );

    // Retiring at an epoch that is not strictly newer is refused, so a delayed coordinator cannot
    // retire a communicator the current one just published.
    let mut fresh = replacement.clone();
    assert_eq!(
        fresh
            .invalidate(ControlEpoch::from_raw(4))
            .expect_err("not strictly newer")
            .kind(),
        CollectiveErrorKind::StaleMembershipEpoch {
            current: 4,
            offered: 4
        }
    );
}

#[test]
fn fenced_epoch_collective_is_refused_and_the_same_bytes_run_before_the_fence() {
    let runtime = runtime(TopologyPlan::Flat);
    let comm = runtime.create_communicator(&members(4)).expect("a group");
    let values = vec![vec![2.0_f32; 4]; 4];

    // The identical operand, before the fence.
    let before = runtime
        .execute(operation(
            &comm,
            CollectiveKind::AllReduce,
            Some(ReductionOperator::Sum),
            None,
            &values,
        ))
        .expect("nothing is fenced yet");
    assert_eq!(
        f32_outputs(&before).get(&0).expect("rank zero"),
        &vec![8.0_f32; 4]
    );

    runtime
        .apply_control(
            &ControlMessage {
                epoch: ControlEpoch::from_raw(1),
                decision: ControlDecision::Fence {
                    fenced_through: comm.epoch(),
                },
                payload: ControlPayload::new(Vec::new()).expect("empty"),
            },
            LogicalTime::origin(),
        )
        .expect("a newer control decision");

    let after = runtime
        .execute(operation(
            &comm,
            CollectiveKind::AllReduce,
            Some(ReductionOperator::Sum),
            None,
            &values,
        ))
        .expect_err("the epoch has been fenced");
    // The decision is the transport's `FencedEpoch`, carried here rather than re-derived — but the
    // *class* is this layer's, and the card's taxonomy puts fencing under `Cluster`.
    //
    // Rewritten 2026-08-24. Until that date these three lines asserted
    // `CollectiveErrorKind::Transport` / `CollectiveErrorClass::Transport`, which pinned the
    // defect the verifier found: a fenced epoch reached the caller as
    // `Transport / IfIdempotent / Connection`, so a caller retrying on `IfIdempotent` retried a
    // fenced operation — the one thing fencing exists to stop. The old assertions were not
    // deleted; they were replaced by the answer the contract states, and the retry declaration is
    // asserted here as well so a future re-inversion cannot be silent.
    assert_eq!(after.kind(), CollectiveErrorKind::FencedEpoch);
    assert_eq!(after.class(), CollectiveErrorClass::Cluster);
    assert_eq!(after.retryability(), tenta_transport::Retryability::Never);
    assert_eq!(
        after.invalidation(),
        tenta_transport::ResourceInvalidation::Lease
    );
    let cause = std::error::Error::source(&after).expect("the original is kept");
    assert!(
        format!("{cause:?}").contains("FencedEpoch"),
        "cause: {cause:?}"
    );

    // A transport failure that is *not* a control decision keeps the generic arm, so the split is
    // a classification rather than a rename of the whole conversion.
    let broken: CollectiveError = TransportError::new(TransportErrorKind::BadMagic).into();
    assert_eq!(broken.kind(), CollectiveErrorKind::Transport);
    assert_eq!(broken.class(), CollectiveErrorClass::Transport);
}

#[test]
fn identity_mismatch_is_refused_by_name() {
    let (runtime, comm) = communicator(2, TopologyPlan::Flat);
    let values = vec![vec![1.0_f32; 2]; 2];
    let wrong_tenant = CollectiveOp::new(
        CollectiveTarget::new(comm.id(), comm.epoch(), identity(2, 1)),
        CollectiveKind::AllReduce,
        Some(ReductionOperator::Sum),
        None,
        CollectiveShape::new(2, ElementKind::F32).expect("nonzero"),
        contributions(&values),
    )
    .expect("well formed");
    assert_eq!(
        runtime
            .execute(wrong_tenant)
            .expect_err("another tenant's collective")
            .kind(),
        CollectiveErrorKind::TenantMismatch
    );

    let wrong_context = CollectiveOp::new(
        CollectiveTarget::new(comm.id(), comm.epoch(), identity(1, 2)),
        CollectiveKind::AllReduce,
        Some(ReductionOperator::Sum),
        None,
        CollectiveShape::new(2, ElementKind::F32).expect("nonzero"),
        contributions(&values),
    )
    .expect("well formed");
    assert_eq!(
        runtime
            .execute(wrong_context)
            .expect_err("another context's collective")
            .kind(),
        CollectiveErrorKind::SecurityContextMismatch
    );
}

#[test]
fn a_group_mixing_two_identities_is_refused() {
    let mixed = [
        CollectiveEndpoint::new(node(1), identity(1, 1)),
        CollectiveEndpoint::new(node(2), identity(2, 1)),
    ];
    assert_eq!(
        MemberSet::new(&mixed, &limits())
            .expect_err("one communicator carries one tenant")
            .kind(),
        CollectiveErrorKind::TenantMismatch
    );
    let repeated = [endpoint(1), endpoint(1)];
    assert_eq!(
        MemberSet::new(&repeated, &limits())
            .expect_err("one machine cannot hold two ranks")
            .kind(),
        CollectiveErrorKind::DuplicateMember { node: 1 }
    );
    assert_eq!(
        MemberSet::new(&[], &limits())
            .expect_err("a group of nobody")
            .kind(),
        CollectiveErrorKind::EmptyMemberSet
    );
}

// ---- the reduction schedule ----------------------------------------------------------------

#[test]
fn reduction_order_is_bit_stable_across_runs() {
    for plan in [
        TopologyPlan::Flat,
        TopologyPlan::Hierarchical { ranks_per_group: 2 },
    ] {
        let (runtime, comm) = communicator(4, plan);
        let values = order_sensitive();
        let mut previous: Option<BTreeMap<u32, Vec<u32>>> = None;
        for _run in 0..8 {
            let ticket = runtime
                .execute(operation(
                    &comm,
                    CollectiveKind::AllReduce,
                    Some(ReductionOperator::Sum),
                    None,
                    &values,
                ))
                .expect("a live group");
            // Compared as bits, not as floats: two numbers that print the same and are not the
            // same number must fail this.
            let bits: BTreeMap<u32, Vec<u32>> = f32_outputs(&ticket)
                .into_iter()
                .map(|(rank, values)| (rank, values.iter().map(|v| v.to_bits()).collect()))
                .collect();
            if let Some(first) = &previous {
                assert_eq!(first, &bits, "two runs of one schedule disagreed");
            }
            previous = Some(bits);
        }
        assert!(previous.is_some());
    }
}

#[test]
fn reduction_schedule_hash_changes_with_membership() {
    let plan = TopologyPlan::Flat;
    let four = communicator(4, plan).1;
    let eight = communicator(8, plan).1;
    let shape = CollectiveShape::new(8, ElementKind::F32).expect("nonzero");
    let a = ReductionSchedule::canonical(
        &four,
        CollectiveKind::AllReduce,
        Some(ReductionOperator::Sum),
        None,
        shape,
    )
    .expect("canonical");
    let b = ReductionSchedule::canonical(
        &eight,
        CollectiveKind::AllReduce,
        Some(ReductionOperator::Sum),
        None,
        shape,
    )
    .expect("canonical");
    assert_ne!(a.content_hash(), b.content_hash());
    assert_ne!(a.combine_steps(), b.combine_steps());

    // The same *count* of members in a different order is a different membership too, because the
    // order is the rank assignment and the rank assignment is the fold order.
    let reversed: Vec<CollectiveEndpoint> = members(4).into_iter().rev().collect();
    let runtime = runtime(plan);
    let flipped = runtime
        .create_communicator(&reversed)
        .expect("the same four nodes, other way round");
    let c = ReductionSchedule::canonical(
        &flipped,
        CollectiveKind::AllReduce,
        Some(ReductionOperator::Sum),
        None,
        shape,
    )
    .expect("canonical");
    assert_ne!(
        a.content_hash().digest(),
        c.content_hash().digest(),
        "reordering the member list must move the hash"
    );
}

#[test]
fn reduction_schedule_hash_changes_with_topology() {
    let flat = communicator(8, TopologyPlan::Flat).1;
    let two = communicator(8, TopologyPlan::Hierarchical { ranks_per_group: 2 }).1;
    let four = communicator(8, TopologyPlan::Hierarchical { ranks_per_group: 4 }).1;
    let shape = CollectiveShape::new(8, ElementKind::F32).expect("nonzero");
    let hashes: Vec<_> = [&flat, &two, &four]
        .into_iter()
        .map(|comm| {
            ReductionSchedule::canonical(
                comm,
                CollectiveKind::AllReduce,
                Some(ReductionOperator::Sum),
                None,
                shape,
            )
            .expect("canonical")
        })
        .collect();
    for (label, schedule) in ["flat", "2x4", "4x2"].into_iter().zip(hashes.iter()) {
        println!(
            "schedule hash: topology={label} members=8 op=all-reduce reduction=sum elements=8 \
             dtype=f32 hash={} combine_steps={}",
            schedule.content_hash(),
            schedule.combine_steps()
        );
    }
    for (left, right) in [(0, 1), (0, 2), (1, 2)] {
        let a = hashes.get(left).expect("built");
        let b = hashes.get(right).expect("built");
        assert_ne!(
            a.content_hash().digest(),
            b.content_hash().digest(),
            "topologies {left} and {right} shared a schedule hash"
        );
    }
    // The topologies really do fold differently, not merely hash differently.
    assert_ne!(
        hashes.first().expect("built").steps(),
        hashes.get(1).expect("built").steps()
    );
}

#[test]
fn reduction_schedule_hash_changes_with_every_other_input() {
    let comm = communicator(4, TopologyPlan::Flat).1;
    let base = ReductionSchedule::canonical(
        &comm,
        CollectiveKind::AllReduce,
        Some(ReductionOperator::Sum),
        None,
        CollectiveShape::new(8, ElementKind::F32).expect("nonzero"),
    )
    .expect("canonical");

    // Operation.
    let scatter = ReductionSchedule::canonical(
        &comm,
        CollectiveKind::ReduceScatter,
        Some(ReductionOperator::Sum),
        None,
        CollectiveShape::new(8, ElementKind::F32).expect("nonzero"),
    )
    .expect("canonical");
    assert_ne!(
        base.content_hash().digest(),
        scatter.content_hash().digest()
    );

    // Reduction.
    let max = ReductionSchedule::canonical(
        &comm,
        CollectiveKind::AllReduce,
        Some(ReductionOperator::Max),
        None,
        CollectiveShape::new(8, ElementKind::F32).expect("nonzero"),
    )
    .expect("canonical");
    assert_ne!(base.content_hash().digest(), max.content_hash().digest());

    // Shape.
    let wider = ReductionSchedule::canonical(
        &comm,
        CollectiveKind::AllReduce,
        Some(ReductionOperator::Sum),
        None,
        CollectiveShape::new(16, ElementKind::F32).expect("nonzero"),
    )
    .expect("canonical");
    assert_ne!(base.content_hash().digest(), wider.content_hash().digest());

    // Element type. The same order of summation in `f32` and in `f64` is not the same answer.
    let wide = ReductionSchedule::canonical(
        &comm,
        CollectiveKind::AllReduce,
        Some(ReductionOperator::Sum),
        None,
        CollectiveShape::new(8, ElementKind::F64).expect("nonzero"),
    )
    .expect("canonical");
    assert_ne!(base.content_hash().digest(), wide.content_hash().digest());
}

#[test]
fn execution_refuses_schedule_with_mismatched_membership_hash() {
    let (runtime, four) = communicator(4, TopologyPlan::Flat);
    let other = communicator(8, TopologyPlan::Flat).1;
    let values = vec![vec![1.0_f32; 8]; 4];
    let op = operation(
        &four,
        CollectiveKind::AllReduce,
        Some(ReductionOperator::Sum),
        None,
        &values,
    );

    // The schedule for the *other* group, executed against this one.
    let foreign = ReductionSchedule::canonical(
        &other,
        CollectiveKind::AllReduce,
        Some(ReductionOperator::Sum),
        None,
        CollectiveShape::new(8, ElementKind::F32).expect("nonzero"),
    )
    .expect("canonical");
    let refusal = execute_schedule(&four, &gate(), &limits(), &foreign, &op)
        .expect_err("a schedule for another group is not run against this one");
    assert!(
        matches!(
            refusal.kind(),
            CollectiveErrorKind::CommunicatorMismatch { .. }
                | CollectiveErrorKind::MembershipHashMismatch
        ),
        "unexpected refusal: {:?}",
        refusal.kind()
    );

    // A schedule for the same group and a different topology is refused on the topology half.
    let reshaped = communicator(4, TopologyPlan::Hierarchical { ranks_per_group: 2 }).1;
    let rebuilt = Communicator::new(
        four.id(),
        MemberSet::new(&members(4), &limits()).expect("group"),
        reshaped.topology().clone(),
        four.epoch(),
    )
    .expect("same members, other shape");
    let other_shape = ReductionSchedule::canonical(
        &rebuilt,
        CollectiveKind::AllReduce,
        Some(ReductionOperator::Sum),
        None,
        CollectiveShape::new(8, ElementKind::F32).expect("nonzero"),
    )
    .expect("canonical");
    assert_eq!(
        execute_schedule(&four, &gate(), &limits(), &other_shape, &op)
            .expect_err("another topology's fold order")
            .kind(),
        CollectiveErrorKind::TopologyHashMismatch
    );

    // And the same operand under this group's own schedule runs, so the two refusals above are
    // decisions about the binding rather than a broken operand.
    let own = ReductionSchedule::canonical(
        &four,
        CollectiveKind::AllReduce,
        Some(ReductionOperator::Sum),
        None,
        CollectiveShape::new(8, ElementKind::F32).expect("nonzero"),
    )
    .expect("canonical");
    execute_schedule(&four, &gate(), &limits(), &own, &op).expect("the group's own schedule runs");
    // The runtime that minted the group is exercised too, so the three checks above are about the
    // binding rather than about a communicator nothing ever ran.
    runtime
        .execute(op)
        .expect("the runtime builds its own schedule and runs it");
}

// ---- the exact CPU reference, ADR-0002 layer two --------------------------------------------

/// The declared tolerance for the canonical rank-ordered schedule, **written before the run**.
///
/// `ADR-0002` layer two allows an operator's own card to set a narrower threshold than the profile
/// default, and this one is as narrow as a threshold gets: the canonical flat schedule folds in
/// exactly the order `tenta_reference::residual_add` is applied in, so the two must agree bit for
/// bit. Anything else is a defect, not a tolerance question.
const CANONICAL_TOLERANCE: f32 = 0.0;

/// Folds the contributions with the exact CPU reference, in rank order.
///
/// The reference is `tenta-reference`, a dev-dependency, and it is applied one pair at a time so
/// the *order* is this function's and not a library's: `((c0 + c1) + c2) + c3`.
fn reference_fold(values: &[Vec<f32>]) -> Vec<f32> {
    let mut accumulator = values.first().expect("at least one rank").clone();
    for next in values.iter().skip(1) {
        accumulator = tenta_reference::residual_add(&accumulator, next)
            .expect("the reference accepts two equal-length finite vectors");
    }
    accumulator
}

/// What a comparison against the reference found. Every field is reported, not only the verdict.
#[derive(Clone, Copy, Debug)]
struct ReferenceComparison {
    elements: usize,
    max_abs_diff: f32,
    reference_scale: f32,
    relative: f32,
}

fn compare_to_reference(observed: &[f32], reference: &[f32]) -> ReferenceComparison {
    assert_eq!(observed.len(), reference.len(), "compared different shapes");
    let mut max_abs_diff = 0.0_f32;
    let mut reference_scale = 0.0_f32;
    for (left, right) in observed.iter().zip(reference.iter()) {
        let difference = (left - right).abs();
        // Written as a negated partial order so a `NaN` cannot pass through an inverted operator.
        // `ADR-0002`: a difference that is not a number fails the comparison always.
        assert!(
            !(difference.is_nan()),
            "a difference that is not a number: {left} vs {right}"
        );
        if difference > max_abs_diff {
            max_abs_diff = difference;
        }
        let magnitude = right.abs();
        if magnitude > reference_scale {
            reference_scale = magnitude;
        }
    }
    let relative = if reference_scale > 0.0 {
        max_abs_diff / reference_scale
    } else {
        max_abs_diff
    };
    ReferenceComparison {
        elements: observed.len(),
        max_abs_diff,
        reference_scale,
        relative,
    }
}

#[test]
fn all_reduce_matches_cpu_reference_within_declared_tolerance() {
    let (runtime, comm) = communicator(4, TopologyPlan::Flat);
    let values = order_sensitive();
    let ticket = runtime
        .execute(operation(
            &comm,
            CollectiveKind::AllReduce,
            Some(ReductionOperator::Sum),
            None,
            &values,
        ))
        .expect("a live group");
    let reference = reference_fold(&values);
    let outputs = f32_outputs(&ticket);
    for rank in 0..4_u32 {
        let observed = outputs.get(&rank).expect("every rank ends holding the sum");
        let report = compare_to_reference(observed, &reference);
        println!(
            "all_reduce vs reference: rank={rank} elements={} max_abs_diff={:e} \
             reference_scale={:e} relative={:e} tolerance={:e}",
            report.elements,
            report.max_abs_diff,
            report.reference_scale,
            report.relative,
            CANONICAL_TOLERANCE
        );
        // `ADR-0002` layer two: the comparison is written as a negated partial order so a `NaN`
        // cannot pass through an inverted operator. Clippy's `neg_cmp_op_on_partial_ord` asks for
        // the readable form, which is the form that lets a difference that is not a number
        // through — so the lint is allowed here, with the ADR as the reason.
        #[allow(
            clippy::neg_cmp_op_on_partial_ord,
            reason = "ADR-0002 requires the negated partial order so a NaN fails the comparison"
        )]
        let inside_tolerance = !(report.max_abs_diff > CANONICAL_TOLERANCE);
        assert!(
            inside_tolerance,
            "rank {rank} differs from the exact CPU reference by {:e}, declared tolerance {:e}",
            report.max_abs_diff, CANONICAL_TOLERANCE
        );
        // The canonical schedule is bit-identical to the reference fold, so the bits are compared
        // too: two numbers that differ by less than the tolerance and are not the same number
        // would pass the line above and fail this one.
        let observed_bits: Vec<u32> = observed.iter().map(|value| value.to_bits()).collect();
        let reference_bits: Vec<u32> = reference.iter().map(|value| value.to_bits()).collect();
        assert_eq!(
            observed_bits, reference_bits,
            "rank {rank} is not bit-exact"
        );
    }
}

/// The record a reordered reduction has to leave behind.
///
/// The test below **fails when this is `None`**: the card asks for the characterization of a
/// reordering to be written down, not for the reordering to be assumed harmless.
#[derive(Clone, Copy, Debug)]
struct ReorderCharacterization {
    canonical: ReferenceComparison,
    reordered: ReferenceComparison,
    differing_elements: usize,
}

fn characterize_reorder() -> Option<ReorderCharacterization> {
    let values = order_sensitive();
    let reference = reference_fold(&values);

    let (flat_runtime, flat) = communicator(4, TopologyPlan::Flat);
    let flat_ticket = flat_runtime
        .execute(operation(
            &flat,
            CollectiveKind::AllReduce,
            Some(ReductionOperator::Sum),
            None,
            &values,
        ))
        .ok()?;
    let (tree_runtime, tree) = communicator(4, TopologyPlan::Hierarchical { ranks_per_group: 2 });
    let tree_ticket = tree_runtime
        .execute(operation(
            &tree,
            CollectiveKind::AllReduce,
            Some(ReductionOperator::Sum),
            None,
            &values,
        ))
        .ok()?;

    let flat_out = f32_outputs(&flat_ticket).get(&0)?.clone();
    let tree_out = f32_outputs(&tree_ticket).get(&0)?.clone();
    let differing_elements = flat_out
        .iter()
        .zip(tree_out.iter())
        .filter(|(left, right)| left.to_bits() != right.to_bits())
        .count();
    Some(ReorderCharacterization {
        canonical: compare_to_reference(&flat_out, &reference),
        reordered: compare_to_reference(&tree_out, &reference),
        differing_elements,
    })
}

#[test]
fn reordered_reduction_is_characterized_not_assumed() {
    let record = characterize_reorder()
        .expect("a reordered reduction with no written characterization fails this test");
    println!(
        "reorder characterization: canonical max_abs_diff={:e} reference_scale={:e} \
         relative={:e}; reordered max_abs_diff={:e} reference_scale={:e} relative={:e}; \
         differing_elements={} of {}",
        record.canonical.max_abs_diff,
        record.canonical.reference_scale,
        record.canonical.relative,
        record.reordered.max_abs_diff,
        record.reordered.reference_scale,
        record.reordered.relative,
        record.differing_elements,
        record.reordered.elements
    );

    // The characterization has to be a number. `ADR-0002`: a difference that is not a number
    // fails always.
    assert!(record.reordered.max_abs_diff.is_finite());
    assert!(record.reordered.reference_scale.is_finite());
    assert!(record.reordered.relative.is_finite());

    // The canonical order is exact against the reference; the reordered one is not. If the second
    // assertion ever passes with a zero difference, the "reordering" was not one and this test was
    // measuring nothing.
    assert_eq!(record.canonical.max_abs_diff, 0.0);
    assert!(
        record.reordered.max_abs_diff > 0.0,
        "the hierarchical fold produced the same bits as the flat one: this test measured nothing"
    );
    assert!(record.differing_elements > 0);

    // And the difference is inside `ADR-0002` layer two's relative envelope — recorded as an
    // observation with its scale, not widened to fit.
    assert!(
        record.reordered.relative < 1.0e-5,
        "reordering moved the answer by {:e} relative, which is beyond the profile's envelope",
        record.reordered.relative
    );
}

// ---- every collective, with a member left out and with a member merely changed ---------------

/// One case: an operation kind, its reduction, its root, and which ranks' outputs must move when
/// rank `r`'s contribution changes.
struct CollectiveCase {
    kind: CollectiveKind,
    reduction: Option<ReductionOperator>,
    root: Option<RankId>,
}

fn all_cases() -> Vec<CollectiveCase> {
    vec![
        CollectiveCase {
            kind: CollectiveKind::AllReduce,
            reduction: Some(ReductionOperator::Sum),
            root: None,
        },
        CollectiveCase {
            kind: CollectiveKind::ReduceScatter,
            reduction: Some(ReductionOperator::Sum),
            root: None,
        },
        CollectiveCase {
            kind: CollectiveKind::AllGather,
            reduction: None,
            root: None,
        },
        CollectiveCase {
            kind: CollectiveKind::AllToAll,
            reduction: None,
            root: None,
        },
        CollectiveCase {
            kind: CollectiveKind::Broadcast,
            reduction: None,
            root: Some(RankId::new(1)),
        },
        CollectiveCase {
            kind: CollectiveKind::ExpertDispatch,
            reduction: None,
            root: None,
        },
        CollectiveCase {
            kind: CollectiveKind::ExpertCombine,
            reduction: None,
            root: None,
        },
    ]
}

/// Distinct per rank and per element, so a lost or duplicated block is visible in the output.
fn distinct_values(ranks: usize, elements: usize) -> Vec<Vec<f32>> {
    (0..ranks)
        .map(|rank| {
            (0..elements)
                .map(|index| (rank * 100 + index + 1) as f32)
                .collect()
        })
        .collect()
}

#[test]
fn every_collective_refuses_when_a_member_contribution_is_missing() {
    let (runtime, comm) = communicator(4, TopologyPlan::Flat);
    for case in all_cases() {
        let values = distinct_values(4, 8);
        // The complete operand runs. Without this half, the refusal below would be indistinguishable
        // from a collective that never works.
        runtime
            .execute(operation(
                &comm,
                case.kind,
                case.reduction,
                case.root,
                &values,
            ))
            .unwrap_or_else(|error| {
                panic!(
                    "{} refused a complete operand: {error:?}",
                    case.kind.as_str()
                )
            });

        for missing in 0..4_u32 {
            let mut set = ContributionSet::new();
            for (index, buffer) in values.iter().enumerate() {
                if index as u32 == missing {
                    continue;
                }
                set.insert(
                    RankId::new(index as u32),
                    CollectiveBuffer::F32(buffer.clone()),
                )
                .expect("one buffer per rank");
            }
            let op = CollectiveOp::new(
                CollectiveTarget::new(comm.id(), comm.epoch(), comm.identity()),
                case.kind,
                case.reduction,
                case.root,
                CollectiveShape::new(8, ElementKind::F32).expect("nonzero"),
                set,
            )
            .expect("well formed");
            let refusal = runtime.execute(op).unwrap_err();
            assert_eq!(
                refusal.kind(),
                CollectiveErrorKind::MissingContribution { rank: missing },
                "{} did not refuse a group missing rank {missing}",
                case.kind.as_str()
            );
            assert_eq!(refusal.class(), CollectiveErrorClass::Cluster);
        }
    }
}

#[test]
fn every_collective_output_moves_when_one_member_contribution_changes() {
    // The omission test above proves a missing member is refused. This one proves the member was
    // *load-bearing*: with everybody present, changing one rank's bytes has to move the answer.
    // A collective that quietly ignored a rank would pass the first test and fail this one.
    let (runtime, comm) = communicator(4, TopologyPlan::Flat);
    for case in all_cases() {
        let base_values = distinct_values(4, 8);
        let base = f32_outputs(
            &runtime
                .execute(operation(
                    &comm,
                    case.kind,
                    case.reduction,
                    case.root,
                    &base_values,
                ))
                .expect("a live group"),
        );

        for changed in 0..4_u32 {
            let mut values = base_values.clone();
            let slot = values
                .get_mut(changed as usize)
                .expect("four ranks, four buffers");
            for element in slot.iter_mut() {
                *element += 1_000.0;
            }
            let moved = f32_outputs(
                &runtime
                    .execute(operation(
                        &comm,
                        case.kind,
                        case.reduction,
                        case.root,
                        &values,
                    ))
                    .expect("a live group"),
            );
            let differing: Vec<u32> = base
                .iter()
                .filter(|(rank, values)| moved.get(rank).is_some_and(|other| other != *values))
                .map(|(rank, _)| *rank)
                .collect();
            match case.kind {
                // Every rank ends holding a function of every contribution.
                CollectiveKind::AllReduce | CollectiveKind::AllGather => {
                    assert_eq!(
                        differing.len(),
                        4,
                        "{}: changing rank {changed} moved only {differing:?}",
                        case.kind.as_str()
                    );
                }
                // Each rank keeps one block of the reduction, and every block of it depends on
                // every rank — so every rank's output moves here too.
                CollectiveKind::ReduceScatter => {
                    assert_eq!(
                        differing.len(),
                        4,
                        "{}: changing rank {changed} moved only {differing:?}",
                        case.kind.as_str()
                    );
                }
                // Rank `r`'s block `b` lands in rank `b`'s output, so changing rank `r` moves every
                // rank that receives one of its blocks — all four, since the buffer has four
                // blocks and the change touched all of them.
                CollectiveKind::AllToAll
                | CollectiveKind::ExpertDispatch
                | CollectiveKind::ExpertCombine => {
                    assert_eq!(
                        differing.len(),
                        4,
                        "{}: changing rank {changed} moved only {differing:?}",
                        case.kind.as_str()
                    );
                }
                // A broadcast is defined to carry the root's buffer. Changing the root moves
                // everybody; changing anybody else moves nobody — and that is the *definition*
                // being checked, not a member being ignored. A non-root member is still required
                // to be present, which is what the omission test above holds.
                CollectiveKind::Broadcast => {
                    let expected = if Some(RankId::new(changed)) == case.root {
                        4
                    } else {
                        0
                    };
                    assert_eq!(
                        differing.len(),
                        expected,
                        "broadcast: changing rank {changed} moved {differing:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn all_reduce_sums_every_member_exactly_once() {
    // The arithmetic statement the mutation test above cannot make on its own: with four ranks
    // each holding one, the answer is four. A fold that visited a rank twice would say five.
    let (runtime, comm) = communicator(4, TopologyPlan::Flat);
    let ticket = runtime
        .execute(operation(
            &comm,
            CollectiveKind::AllReduce,
            Some(ReductionOperator::Sum),
            None,
            &vec![vec![1.0_f32; 6]; 4],
        ))
        .expect("a live group");
    assert_eq!(ticket.combine_steps(), 3, "four ranks fold in three steps");
    for rank in 0..4_u32 {
        assert_eq!(
            f32_outputs(&ticket).get(&rank).expect("every rank"),
            &vec![4.0_f32; 6]
        );
    }
}

#[test]
fn all_gather_places_every_rank_in_its_own_slot() {
    let (runtime, comm) = communicator(3, TopologyPlan::Flat);
    let values = vec![vec![10.0, 11.0], vec![20.0, 21.0], vec![30.0, 31.0]];
    let ticket = runtime
        .execute(operation(
            &comm,
            CollectiveKind::AllGather,
            None,
            None,
            &values,
        ))
        .expect("a live group");
    let expected = vec![10.0, 11.0, 20.0, 21.0, 30.0, 31.0];
    for rank in 0..3_u32 {
        assert_eq!(
            f32_outputs(&ticket).get(&rank).expect("every rank"),
            &expected
        );
    }
}

#[test]
fn all_to_all_transposes_the_blocks() {
    let (runtime, comm) = communicator(2, TopologyPlan::Flat);
    // Rank 0 holds [to-0, to-1]; rank 1 holds [to-0, to-1].
    let values = vec![vec![0.0, 1.0], vec![10.0, 11.0]];
    let ticket = runtime
        .execute(operation(
            &comm,
            CollectiveKind::AllToAll,
            None,
            None,
            &values,
        ))
        .expect("a live group");
    let outputs = f32_outputs(&ticket);
    // Rank 0 ends with [rank0's block 0, rank1's block 0] = [0.0, 10.0].
    assert_eq!(outputs.get(&0).expect("rank zero"), &vec![0.0, 10.0]);
    // Rank 1 ends with [rank0's block 1, rank1's block 1] = [1.0, 11.0].
    assert_eq!(outputs.get(&1).expect("rank one"), &vec![1.0, 11.0]);
}

#[test]
fn expert_combine_is_the_inverse_of_expert_dispatch() {
    // The exchange is an involution on a symmetric block partition, so the return leg of a
    // dispatch is the dispatch again — the three exchange kinds share one step builder and this
    // test is what holds that property. A block index written the other way round in either arm
    // would fail here.
    let (runtime, comm) = communicator(3, TopologyPlan::Flat);
    let values = distinct_values(3, 3);
    let dispatched = f32_outputs(
        &runtime
            .execute(operation(
                &comm,
                CollectiveKind::ExpertDispatch,
                None,
                None,
                &values,
            ))
            .expect("a live group"),
    );
    let staged: Vec<Vec<f32>> = (0..3_u32)
        .map(|rank| dispatched.get(&rank).expect("every rank").clone())
        .collect();
    let combined = f32_outputs(
        &runtime
            .execute(operation(
                &comm,
                CollectiveKind::ExpertCombine,
                None,
                None,
                &staged,
            ))
            .expect("a live group"),
    );
    for rank in 0..3_u32 {
        assert_eq!(
            combined.get(&rank).expect("every rank"),
            values.get(rank as usize).expect("every rank"),
            "dispatch then combine did not return rank {rank}'s buffer"
        );
    }

    // The sameness is stated rather than hidden: one movement, three kinds, three receipts.
    let shape = CollectiveShape::new(3, ElementKind::F32).expect("nonzero");
    let schedules: Vec<ReductionSchedule> = [
        CollectiveKind::AllToAll,
        CollectiveKind::ExpertDispatch,
        CollectiveKind::ExpertCombine,
    ]
    .into_iter()
    .map(|kind| ReductionSchedule::canonical(&comm, kind, None, None, shape).expect("canonical"))
    .collect();
    let first = schedules.first().expect("built");
    for other in schedules.iter().skip(1) {
        assert_eq!(first.steps(), other.steps(), "one movement");
        assert_ne!(
            first.content_hash().digest(),
            other.content_hash().digest(),
            "three kinds must not share a receipt"
        );
    }
}

#[test]
fn unknown_collective_op_is_error() {
    for code in [0_u16, 8, 4_242, u16::MAX] {
        assert_eq!(
            CollectiveKind::from_code(code)
                .expect_err("an unknown code is not the nearest known kind")
                .kind(),
            CollectiveErrorKind::UnknownCollectiveOpCode { code }
        );
    }
    for kind in CollectiveKind::ALL {
        assert_eq!(CollectiveKind::from_code(kind.code()).expect("known"), kind);
    }
    for code in [0_u16, 4, u16::MAX] {
        assert_eq!(
            ReductionOperator::from_code(code)
                .expect_err("an unknown reduction is not a sum")
                .kind(),
            CollectiveErrorKind::UnknownReductionCode { code }
        );
        assert_eq!(
            ElementKind::from_code(code)
                .expect_err("an unknown element type is not f32")
                .kind(),
            CollectiveErrorKind::UnknownElementCode { code }
        );
    }
}

#[test]
fn a_root_is_never_defaulted() {
    let (_runtime, comm) = communicator(2, TopologyPlan::Flat);
    let values = vec![vec![1.0_f32; 2]; 2];
    let target = CollectiveTarget::new(comm.id(), comm.epoch(), comm.identity());
    let shape = CollectiveShape::new(2, ElementKind::F32).expect("nonzero");
    assert_eq!(
        CollectiveOp::new(
            target,
            CollectiveKind::Broadcast,
            None,
            None,
            shape,
            contributions(&values)
        )
        .expect_err("a broadcast from nowhere")
        .kind(),
        CollectiveErrorKind::RootNotDeclared
    );
    assert_eq!(
        CollectiveOp::new(
            target,
            CollectiveKind::AllReduce,
            Some(ReductionOperator::Sum),
            Some(RankId::new(0)),
            shape,
            contributions(&values)
        )
        .expect_err("an all-reduce has no root")
        .kind(),
        CollectiveErrorKind::RootOnUnrootedOperation
    );
    assert_eq!(
        CollectiveOp::new(
            target,
            CollectiveKind::AllReduce,
            None,
            None,
            shape,
            contributions(&values)
        )
        .expect_err("a reduction that does not say how")
        .kind(),
        CollectiveErrorKind::ReductionNotDeclared
    );
    assert_eq!(
        CollectiveOp::new(
            target,
            CollectiveKind::Broadcast,
            Some(ReductionOperator::Sum),
            Some(RankId::new(0)),
            shape,
            contributions(&values)
        )
        .expect_err("a broadcast does not reduce")
        .kind(),
        CollectiveErrorKind::ReductionOnNonReducingOperation
    );
}

#[test]
fn a_stranger_a_short_buffer_and_a_non_number_are_all_refused() {
    let (runtime, comm) = communicator(2, TopologyPlan::Flat);
    let shape = CollectiveShape::new(4, ElementKind::F32).expect("nonzero");
    let target = CollectiveTarget::new(comm.id(), comm.epoch(), comm.identity());

    let mut stranger = ContributionSet::new();
    stranger
        .insert(RankId::new(0), CollectiveBuffer::F32(vec![1.0; 4]))
        .expect("first");
    stranger
        .insert(RankId::new(1), CollectiveBuffer::F32(vec![1.0; 4]))
        .expect("first");
    stranger
        .insert(RankId::new(7), CollectiveBuffer::F32(vec![1.0; 4]))
        .expect("first");
    assert_eq!(
        runtime
            .execute(
                CollectiveOp::new(
                    target,
                    CollectiveKind::AllReduce,
                    Some(ReductionOperator::Sum),
                    None,
                    shape,
                    stranger
                )
                .expect("well formed")
            )
            .expect_err("rank seven is not in a group of two")
            .kind(),
        CollectiveErrorKind::UnexpectedContribution { rank: 7 }
    );

    let mut short = ContributionSet::new();
    short
        .insert(RankId::new(0), CollectiveBuffer::F32(vec![1.0; 4]))
        .expect("first");
    short
        .insert(RankId::new(1), CollectiveBuffer::F32(vec![1.0; 3]))
        .expect("first");
    assert_eq!(
        runtime
            .execute(
                CollectiveOp::new(
                    target,
                    CollectiveKind::AllReduce,
                    Some(ReductionOperator::Sum),
                    None,
                    shape,
                    short
                )
                .expect("well formed")
            )
            .expect_err("a short buffer is not a shorter collective")
            .kind(),
        CollectiveErrorKind::ContributionLengthMismatch {
            rank: 1,
            expected: 4,
            found: 3
        }
    );

    let mut infected = ContributionSet::new();
    infected
        .insert(RankId::new(0), CollectiveBuffer::F32(vec![1.0; 4]))
        .expect("first");
    infected
        .insert(
            RankId::new(1),
            CollectiveBuffer::F32(vec![1.0, f32::NAN, 1.0, 1.0]),
        )
        .expect("first");
    assert_eq!(
        runtime
            .execute(
                CollectiveOp::new(
                    target,
                    CollectiveKind::AllReduce,
                    Some(ReductionOperator::Sum),
                    None,
                    shape,
                    infected
                )
                .expect("well formed")
            )
            .expect_err("a value that is not a number never enters a reduction")
            .kind(),
        CollectiveErrorKind::NonFiniteContribution { rank: 1, index: 1 }
    );

    let mut wrong_type = ContributionSet::new();
    wrong_type
        .insert(RankId::new(0), CollectiveBuffer::F32(vec![1.0; 4]))
        .expect("first");
    wrong_type
        .insert(RankId::new(1), CollectiveBuffer::F64(vec![1.0; 4]))
        .expect("first");
    assert_eq!(
        runtime
            .execute(
                CollectiveOp::new(
                    target,
                    CollectiveKind::AllReduce,
                    Some(ReductionOperator::Sum),
                    None,
                    shape,
                    wrong_type
                )
                .expect("well formed")
            )
            .expect_err("an f64 buffer is not reinterpreted as f32")
            .kind(),
        CollectiveErrorKind::ContributionKindMismatch { rank: 1 }
    );
}

#[test]
fn f64_and_f32_reduce_the_same_order_and_are_not_the_same_answer() {
    let (runtime, comm) = communicator(4, TopologyPlan::Flat);
    let mut wide = ContributionSet::new();
    let narrow_values = order_sensitive();
    for (index, buffer) in narrow_values.iter().enumerate() {
        wide.insert(
            RankId::new(index as u32),
            CollectiveBuffer::F64(buffer.iter().map(|value| f64::from(*value)).collect()),
        )
        .expect("one per rank");
    }
    let ticket = runtime
        .execute(
            CollectiveOp::new(
                CollectiveTarget::new(comm.id(), comm.epoch(), comm.identity()),
                CollectiveKind::AllReduce,
                Some(ReductionOperator::Sum),
                None,
                CollectiveShape::new(4, ElementKind::F64).expect("nonzero"),
                wide,
            )
            .expect("well formed"),
        )
        .expect("a live group");
    let wide_out = ticket
        .output_of(RankId::new(0))
        .expect("rank zero")
        .as_f64()
        .expect("an f64 operation gives f64 outputs")
        .to_vec();
    let narrow_out = f32_outputs(
        &runtime
            .execute(operation(
                &comm,
                CollectiveKind::AllReduce,
                Some(ReductionOperator::Sum),
                None,
                &narrow_values,
            ))
            .expect("a live group"),
    )
    .get(&0)
    .expect("rank zero")
    .clone();
    // `f64` does not lose the ones that `f32` loses at 2^24, so the two element types genuinely
    // disagree — which is why the element type is part of the schedule hash.
    let differing = wide_out
        .iter()
        .zip(narrow_out.iter())
        .filter(|(wide, narrow)| **wide != f64::from(**narrow))
        .count();
    assert!(
        differing > 0,
        "f32 and f64 agreed on an order-sensitive sum"
    );
}

// ---- the MoE region ------------------------------------------------------------------------

fn routing_spec(
    top_k: u32,
    capacity: ExpertCapacityPolicy,
    overflow: Option<ExpertOverflowPolicy>,
    tie_break: Option<DeterministicTieBreak>,
    shared: &[u32],
) -> MoERoutingSpec {
    MoERoutingSpec {
        score: RouterScoreFunction {
            score: dot_product_score_id().expect("registered"),
        },
        selection: ExpertSelectionSpec::new(top_k, None).expect("nonzero top-k"),
        normalization: RouterNormalization {
            normalization: softmax_over_selected_id().expect("registered"),
        },
        shared_experts: shared.iter().map(|id| ExpertId::new(*id)).collect(),
        capacity,
        overflow,
        tie_break,
    }
}

/// The width of the region fixture's tokens, and the hidden width of its experts.
///
/// Small on purpose: every number below is checked by hand somewhere in this file, and a fixture
/// nobody can compute by hand is a fixture that proves whatever it happens to produce.
const FIXTURE_WIDTH: usize = 4;
const FIXTURE_HIDDEN: usize = 8;

/// A deterministic expert weight, exact in binary and reproducible from its coordinates.
///
/// Every value is a multiple of `1/256` in `[-127/256, 127/256]`, so it survives a round trip
/// through a `Q8_0` block with a `1/256` scale bit for bit. That is what lets the differential test
/// hand the *same* weights to this crate and to `tenta-reference` and compare at a tolerance of
/// zero, as `ADR-0002` layer two requires: the reference is rounded exactly the way the
/// representation the code reads is.
fn expert_weight(expert: u32, projection: u32, row: usize, column: usize) -> f32 {
    f32::from(expert_weight_code(expert, projection, row, column)) / 256.0
}

/// The signed byte behind [`expert_weight`], in `[-127, 127]`.
fn expert_weight_code(expert: u32, projection: u32, row: usize, column: usize) -> i8 {
    let mixed = expert
        .wrapping_mul(0x9E37_79B9)
        .wrapping_add(projection.wrapping_mul(0x85EB_CA6B))
        .wrapping_add((row as u32).wrapping_mul(0xC2B2_AE35))
        .wrapping_add(column as u32)
        .wrapping_mul(0x27D4_EB2F);
    // `0..=254` shifted to `-127..=127`: the exact range a `Q8_0` code occupies once `-128` is
    // excluded, which it is because `-128` has no positive counterpart and a lopsided range is a
    // place a sign error hides.
    (((mixed >> 11) % 255) as i32 - 127) as i8
}

fn projection_matrix(expert: u32, projection: u32, rows: usize, columns: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(rows * columns);
    for row in 0..rows {
        for column in 0..columns {
            values.push(expert_weight(expert, projection, row, column));
        }
    }
    values
}

/// One expert's feed-forward network: `gate` and `up` are `hidden × width`, `down` is
/// `width × hidden`.
fn expert_ffn(expert: u32, width: usize, hidden: usize) -> ExpertFeedForward {
    ExpertFeedForward::new(
        width,
        hidden,
        projection_matrix(expert, 0, hidden, width),
        projection_matrix(expert, 1, hidden, width),
        projection_matrix(expert, 2, width, hidden),
        &gated_silu_activation_id().expect("registered"),
        &limits(),
    )
    .expect("three projections of the declared shape")
}

/// Four experts on two ranks, with router rows that separate them cleanly and a real gated
/// feed-forward body each.
fn placement() -> ExpertPlacement {
    let descriptors = vec![
        ExpertDescriptor::new(
            ExpertId::new(0),
            RankId::new(0),
            vec![1.0, 0.0, 0.0, 0.0],
            expert_ffn(0, FIXTURE_WIDTH, FIXTURE_HIDDEN),
        )
        .expect("equal widths"),
        ExpertDescriptor::new(
            ExpertId::new(1),
            RankId::new(0),
            vec![0.0, 1.0, 0.0, 0.0],
            expert_ffn(1, FIXTURE_WIDTH, FIXTURE_HIDDEN),
        )
        .expect("equal widths"),
        ExpertDescriptor::new(
            ExpertId::new(2),
            RankId::new(1),
            vec![0.0, 0.0, 1.0, 0.0],
            expert_ffn(2, FIXTURE_WIDTH, FIXTURE_HIDDEN),
        )
        .expect("equal widths"),
        ExpertDescriptor::new(
            ExpertId::new(3),
            RankId::new(1),
            vec![0.0, 0.0, 0.0, 1.0],
            expert_ffn(3, FIXTURE_WIDTH, FIXTURE_HIDDEN),
        )
        .expect("equal widths"),
    ];
    ExpertPlacement::new(&descriptors, &limits()).expect("four distinct experts of one width")
}

/// Eight tokens whose scores are all different, so top-k is unambiguous.
fn router_tokens() -> Vec<RouterToken> {
    (0..8_u32)
        .map(|index| {
            let base = index as f32;
            RouterToken::new(index, vec![base + 1.0, base + 2.0, base + 3.0, base + 4.0])
                .expect("nonempty")
        })
        .collect()
}

#[test]
fn moe_region_executes_full_stage_order() {
    let region = MoeRegion::new(
        routing_spec(
            2,
            ExpertCapacityPolicy::Unbounded,
            Some(ExpertOverflowPolicy::Drop),
            Some(DeterministicTieBreak::HighestScoreThenLowestIndex),
            &[],
        ),
        placement(),
        limits(),
    )
    .expect("a complete spec");
    let outcome = region
        .execute(&router_tokens(), &member_set(2), RankId::new(0))
        .expect("a live region");

    // Presence and order, checked from the record of the run rather than from the final numbers.
    assert_eq!(outcome.stage_order(), MoeStage::ORDER.to_vec());
    // And every stage did something. A trace with a stage that did nothing is a trace that proves
    // nothing about that stage.
    for record in outcome.trace() {
        assert!(
            record.units > 0,
            "stage {} did no work: {record:?}",
            record.stage.as_str()
        );
    }
    // The exchange stage names the collective it used, and it used one because half the experts
    // are on the other rank.
    let exchange = outcome
        .trace()
        .iter()
        .find(|record| record.stage == MoeStage::AllToAllOrLocal)
        .expect("the stage is in the trace");
    assert_eq!(exchange.collective, Some(CollectiveKind::ExpertDispatch));
    assert!(outcome.dispatched_across_ranks() > 0);

    // Eight tokens, top-2 each, and no capacity: sixteen assignments, grouped by expert.
    assert_eq!(outcome.assignments().len(), 16);
    let grouped: usize = outcome.groups().values().map(Vec::len).sum();
    assert_eq!(grouped, 16);
    assert_eq!(outcome.outputs().len(), 8);
}

#[test]
fn moe_region_is_local_when_every_expert_is_local() {
    let descriptors: Vec<ExpertDescriptor> = placement()
        .experts()
        .values()
        .map(|descriptor| {
            ExpertDescriptor::new(
                descriptor.expert(),
                RankId::new(0),
                descriptor.router_row().to_vec(),
                descriptor.feed_forward().clone(),
            )
            .expect("equal widths")
        })
        .collect();
    let region = MoeRegion::new(
        routing_spec(
            2,
            ExpertCapacityPolicy::Unbounded,
            Some(ExpertOverflowPolicy::Drop),
            Some(DeterministicTieBreak::HighestScoreThenLowestIndex),
            &[],
        ),
        ExpertPlacement::new(&descriptors, &limits()).expect("four experts"),
        limits(),
    )
    .expect("a complete spec");
    let outcome = region
        .execute(&router_tokens(), &member_set(1), RankId::new(0))
        .expect("a live region");
    assert_eq!(outcome.dispatched_across_ranks(), 0);
    let exchange = outcome
        .trace()
        .iter()
        .find(|record| record.stage == MoeStage::AllToAllOrLocal)
        .expect("the stage is still in the trace");
    // The stage happens either way; what changes is whether it named a collective. A region that
    // dropped the stage when everything was local would pass a test that only counted movement.
    assert_eq!(exchange.collective, None);
    assert_eq!(exchange.units, 0);
    assert_eq!(outcome.stage_order(), MoeStage::ORDER.to_vec());
}

#[test]
fn an_undeclared_tie_break_or_overflow_policy_is_an_error() {
    assert_eq!(
        MoeRegion::new(
            routing_spec(
                2,
                ExpertCapacityPolicy::Unbounded,
                Some(ExpertOverflowPolicy::Drop),
                None,
                &[]
            ),
            placement(),
            limits()
        )
        .expect_err("a router without a tie-break gives two runs two answers")
        .kind(),
        CollectiveErrorKind::TieBreakNotDeclared
    );
    assert_eq!(
        MoeRegion::new(
            routing_spec(
                2,
                ExpertCapacityPolicy::Factor {
                    numerator: 1,
                    denominator: 1
                },
                None,
                Some(DeterministicTieBreak::LowestIndex),
                &[]
            ),
            placement(),
            limits()
        )
        .expect_err("a capacity without an overflow rule picks one at execution time")
        .kind(),
        CollectiveErrorKind::OverflowPolicyNotDeclared
    );
}

#[test]
fn an_unregistered_router_semantic_is_an_error() {
    let mut spec = routing_spec(
        2,
        ExpertCapacityPolicy::Unbounded,
        Some(ExpertOverflowPolicy::Drop),
        Some(DeterministicTieBreak::LowestIndex),
        &[],
    );
    spec.score = RouterScoreFunction {
        score: tenta_quant::RegisteredSemanticId::new(
            tenta_quant::SemanticNamespace::new("moe-router").expect("canonical"),
            tenta_quant::SemanticName::new("cosine").expect("canonical"),
            tenta_quant::SemanticVersion::new(1),
            tenta_core_types::ContentHash::new(domain(ROUTING_SCHEMA).expect("canonical"), [0; 32]),
        ),
    };
    assert_eq!(
        MoeRegion::new(spec, placement(), limits())
            .expect_err("a score function this build does not implement")
            .kind(),
        CollectiveErrorKind::UnknownRouterScore
    );

    let mut spec = routing_spec(
        2,
        ExpertCapacityPolicy::Unbounded,
        Some(ExpertOverflowPolicy::Drop),
        Some(DeterministicTieBreak::LowestIndex),
        &[],
    );
    spec.normalization = RouterNormalization {
        normalization: tenta_quant::RegisteredSemanticId::new(
            tenta_quant::SemanticNamespace::new("moe-router").expect("canonical"),
            tenta_quant::SemanticName::new("softmax").expect("canonical"),
            tenta_quant::SemanticVersion::new(2),
            tenta_core_types::ContentHash::new(domain(ROUTING_SCHEMA).expect("canonical"), [0; 32]),
        ),
    };
    assert_eq!(
        MoeRegion::new(spec, placement(), limits())
            .expect_err("version two is a different entry, not the same one")
            .kind(),
        CollectiveErrorKind::UnknownRouterNormalization
    );

    // The registered ones are admitted, so the two refusals above are a boundary rather than a
    // registry that refuses everything.
    for normalization in [
        softmax_over_selected_id().expect("registered"),
        sigmoid_normalization_id().expect("registered"),
    ] {
        let mut spec = routing_spec(
            2,
            ExpertCapacityPolicy::Unbounded,
            Some(ExpertOverflowPolicy::Drop),
            Some(DeterministicTieBreak::LowestIndex),
            &[],
        );
        spec.normalization = RouterNormalization { normalization };
        MoeRegion::new(spec, placement(), limits()).expect("registered");
    }
}

/// The affine permutations of `0..n`: `i -> (a * i + b) mod n` for every `a` coprime to `n`.
///
/// A deterministic family of shuffles rather than a pseudo-random generator, so "many seeds" is a
/// list this test can enumerate and a failing case can be named exactly.
fn permutations(n: usize) -> Vec<Vec<usize>> {
    let mut all = Vec::new();
    for a in 1..n {
        if gcd(a, n) != 1 {
            continue;
        }
        for b in 0..n {
            all.push((0..n).map(|i| (a * i + b) % n).collect::<Vec<usize>>());
        }
    }
    all
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let next = a % b;
        a = b;
        b = next;
    }
    a
}

#[test]
fn expert_tie_break_is_deterministic_under_shuffled_input_order() {
    for tie_break in [
        DeterministicTieBreak::LowestIndex,
        DeterministicTieBreak::HighestScoreThenLowestIndex,
    ] {
        let region = MoeRegion::new(
            routing_spec(
                2,
                ExpertCapacityPolicy::Factor {
                    numerator: 1,
                    denominator: 1,
                },
                Some(ExpertOverflowPolicy::Drop),
                Some(tie_break),
                &[],
            ),
            placement(),
            limits(),
        )
        .expect("a complete spec");
        let tokens = router_tokens();
        let baseline = region
            .execute(&tokens, &member_set(2), RankId::new(0))
            .expect("a live region")
            .assignment_shape();

        let orders = permutations(tokens.len());
        assert!(orders.len() >= 8, "too few shuffles to mean anything");
        for (seed, order) in orders.iter().enumerate() {
            let shuffled: Vec<RouterToken> = order
                .iter()
                .map(|index| tokens.get(*index).expect("in range").clone())
                .collect();
            let observed = region
                .execute(&shuffled, &member_set(2), RankId::new(0))
                .expect("a live region")
                .assignment_shape();
            assert_eq!(
                observed, baseline,
                "{tie_break:?}: arrival order {seed} changed the assignment"
            );
        }
    }
}

#[test]
fn expert_assignment_is_independent_of_hash_map_iteration_order() {
    // The placement is built by draining a fresh `HashMap` each time. Its iteration order is
    // genuinely different between instances, and the test refuses to pass unless at least two
    // different orders were actually observed — an inert shuffle would prove nothing.
    let region_spec = routing_spec(
        2,
        ExpertCapacityPolicy::Unbounded,
        Some(ExpertOverflowPolicy::Drop),
        Some(DeterministicTieBreak::HighestScoreThenLowestIndex),
        &[],
    );
    let canonical = placement();
    let mut observed_orders = BTreeSet::new();
    let mut assignments = BTreeSet::new();
    for _round in 0..64 {
        let mut scrambled: HashMap<u32, ExpertDescriptor> = HashMap::new();
        for descriptor in canonical.experts().values() {
            scrambled.insert(descriptor.expert().get(), descriptor.clone());
        }
        let drained: Vec<ExpertDescriptor> = scrambled.into_values().collect();
        observed_orders.insert(
            drained
                .iter()
                .map(|descriptor| descriptor.expert().get())
                .collect::<Vec<u32>>(),
        );
        let region = MoeRegion::new(
            region_spec.clone(),
            ExpertPlacement::new(&drained, &limits()).expect("four experts"),
            limits(),
        )
        .expect("a complete spec");
        assignments.insert(
            region
                .execute(&router_tokens(), &member_set(2), RankId::new(0))
                .expect("a live region")
                .assignment_shape(),
        );
    }
    assert!(
        observed_orders.len() > 1,
        "the hash map handed back one order every time: this test observed nothing"
    );
    assert_eq!(
        assignments.len(),
        1,
        "the assignment changed with the hash map's iteration order"
    );
}

#[test]
fn overflow_policy_is_explicit_and_counted() {
    // Capacity 1/4 of the even share over eight tokens, top-2, four experts: capacity is
    // ceil(8 * 2 * 1 / (4 * 4)) = 1, so most assignments overflow.
    let capacity = ExpertCapacityPolicy::Factor {
        numerator: 1,
        denominator: 4,
    };
    let dropping = MoeRegion::new(
        routing_spec(
            2,
            capacity,
            Some(ExpertOverflowPolicy::Drop),
            Some(DeterministicTieBreak::HighestScoreThenLowestIndex),
            &[],
        ),
        placement(),
        limits(),
    )
    .expect("a complete spec");
    assert_eq!(dropping.capacity(8).expect("computable"), Some(1));
    let outcome = dropping
        .execute(&router_tokens(), &member_set(2), RankId::new(0))
        .expect("a live region");
    assert!(
        outcome.overflow().total() > 0,
        "the capacity was not tight enough to overflow: this test measured nothing"
    );
    assert_eq!(outcome.overflow().dropped(), outcome.overflow().total());
    assert_eq!(outcome.overflow().rerouted(), 0);
    // Every drop is attributed to an expert, so "a token went missing" has an address.
    assert_eq!(
        outcome.overflow().per_expert().values().sum::<u64>(),
        outcome.overflow().total()
    );
    // And a token that lost every expert is counted separately, because its output is a zero
    // vector and nothing else in the outcome would say so.
    assert!(outcome.overflow().tokens_without_routed_expert() > 0);
    assert_eq!(
        outcome.overflow().tokens_left_unrouted(),
        outcome.overflow().tokens_without_routed_expert(),
        "with no shared expert, a token with no routed expert has nothing at all"
    );

    // `Fail` refuses instead of counting.
    let failing = MoeRegion::new(
        routing_spec(
            2,
            capacity,
            Some(ExpertOverflowPolicy::Fail),
            Some(DeterministicTieBreak::HighestScoreThenLowestIndex),
            &[],
        ),
        placement(),
        limits(),
    )
    .expect("a complete spec");
    let refusal = failing
        .execute(&router_tokens(), &member_set(2), RankId::new(0))
        .expect_err("`Fail` means fail");
    assert!(
        matches!(
            refusal.kind(),
            CollectiveErrorKind::ExpertOverflowRefused { .. }
        ),
        "unexpected refusal: {:?}",
        refusal.kind()
    );

    // `RouteToShared` needs somewhere to route to.
    assert_eq!(
        MoeRegion::new(
            routing_spec(
                2,
                capacity,
                Some(ExpertOverflowPolicy::RouteToShared),
                Some(DeterministicTieBreak::HighestScoreThenLowestIndex),
                &[]
            ),
            placement(),
            limits()
        )
        .expect_err("a policy that cannot be carried out is refused at admission")
        .kind(),
        CollectiveErrorKind::RouteToSharedWithoutSharedExperts
    );
}

#[test]
fn route_to_shared_is_numerically_different_from_drop() {
    // Three policies, one input. If `RouteToShared` were a second name for `Drop`, these two
    // outputs would be identical and the policy would not be load-bearing.
    let capacity = ExpertCapacityPolicy::Factor {
        numerator: 1,
        denominator: 4,
    };
    let outputs: Vec<BTreeMap<u32, Vec<f32>>> = [
        ExpertOverflowPolicy::Drop,
        ExpertOverflowPolicy::RouteToShared,
    ]
    .into_iter()
    .map(|policy| {
        let region = MoeRegion::new(
            routing_spec(
                2,
                capacity,
                Some(policy),
                Some(DeterministicTieBreak::HighestScoreThenLowestIndex),
                &[0],
            ),
            placement(),
            limits(),
        )
        .expect("a complete spec");
        region
            .execute(&router_tokens(), &member_set(2), RankId::new(0))
            .expect("a live region")
            .outputs()
            .clone()
    })
    .collect();
    let dropped = outputs.first().expect("built");
    let rerouted = outputs.get(1).expect("built");
    assert_ne!(
        dropped, rerouted,
        "the overflow policy did not change the answer, so it is not a policy"
    );
}

#[test]
fn the_tie_break_rule_changes_the_assignment_under_capacity_pressure() {
    // Proving the parameter is load-bearing by mutation rather than by argument: the two rules
    // fill capacity in different orders, so under pressure they admit different assignments.
    let capacity = ExpertCapacityPolicy::Factor {
        numerator: 1,
        denominator: 4,
    };
    let shapes: Vec<Vec<(u32, u32, u32)>> = [
        DeterministicTieBreak::LowestIndex,
        DeterministicTieBreak::HighestScoreThenLowestIndex,
    ]
    .into_iter()
    .map(|tie_break| {
        MoeRegion::new(
            routing_spec(
                2,
                capacity,
                Some(ExpertOverflowPolicy::Drop),
                Some(tie_break),
                &[],
            ),
            placement(),
            limits(),
        )
        .expect("a complete spec")
        .execute(&router_tokens(), &member_set(2), RankId::new(0))
        .expect("a live region")
        .assignment_shape()
    })
    .collect();
    assert_ne!(
        shapes.first().expect("built"),
        shapes.get(1).expect("built"),
        "the two tie-break rules produced the same assignment: one of them is not doing anything"
    );
}

#[test]
fn moe_output_moves_when_any_single_expert_contribution_changes() {
    // The MoE analogue of the collective mutation test: with every expert present, changing one
    // expert's value row has to move the tokens routed to it. An expert quietly left out of the
    // combine would pass every test that only checks the stage order.
    let base_placement = placement();
    let spec = routing_spec(
        4,
        ExpertCapacityPolicy::Unbounded,
        Some(ExpertOverflowPolicy::Drop),
        Some(DeterministicTieBreak::HighestScoreThenLowestIndex),
        &[],
    );
    let baseline = MoeRegion::new(spec.clone(), base_placement.clone(), limits())
        .expect("a complete spec")
        .execute(&router_tokens(), &member_set(2), RankId::new(0))
        .expect("a live region")
        .outputs()
        .clone();

    // Every expert, and every one of its three projections: a `down` matrix that was multiplied
    // but a `gate` matrix that was quietly ignored would pass a test that only perturbed `down`.
    for target in 0..4_u32 {
        for projection in 0..3_u32 {
            let descriptors: Vec<ExpertDescriptor> = base_placement
                .experts()
                .values()
                .map(|descriptor| {
                    let feed_forward = if descriptor.expert().get() == target {
                        perturb(descriptor.feed_forward(), projection)
                    } else {
                        descriptor.feed_forward().clone()
                    };
                    ExpertDescriptor::new(
                        descriptor.expert(),
                        descriptor.owner(),
                        descriptor.router_row().to_vec(),
                        feed_forward,
                    )
                    .expect("equal widths")
                })
                .collect();
            let moved = MoeRegion::new(
                spec.clone(),
                ExpertPlacement::new(&descriptors, &limits()).expect("four experts"),
                limits(),
            )
            .expect("a complete spec")
            .execute(&router_tokens(), &member_set(2), RankId::new(0))
            .expect("a live region")
            .outputs()
            .clone();
            assert_ne!(
                baseline, moved,
                "changing expert {target}'s projection {projection} did not move any output"
            );
        }
    }
}

/// The same expert with one of its three projections shifted by one.
///
/// `0` is `gate`, `1` is `up`, `2` is `down` — the same numbering [`expert_ffn`] builds them under.
fn perturb(feed_forward: &ExpertFeedForward, projection: u32) -> ExpertFeedForward {
    let shift = |values: &[f32], selected: bool| -> Vec<f32> {
        values
            .iter()
            .map(|value| if selected { value + 1.0 } else { *value })
            .collect()
    };
    ExpertFeedForward::new(
        feed_forward.width(),
        feed_forward.hidden(),
        shift(feed_forward.gate(), projection == 0),
        shift(feed_forward.up(), projection == 1),
        shift(feed_forward.down(), projection == 2),
        &gated_silu_activation_id().expect("registered"),
        &limits(),
    )
    .expect("the shape did not change")
}

#[test]
fn shared_experts_run_for_every_token() {
    let with_shared = MoeRegion::new(
        routing_spec(
            1,
            ExpertCapacityPolicy::Unbounded,
            Some(ExpertOverflowPolicy::Drop),
            Some(DeterministicTieBreak::LowestIndex),
            &[0],
        ),
        placement(),
        limits(),
    )
    .expect("a complete spec")
    .execute(&router_tokens(), &member_set(2), RankId::new(0))
    .expect("a live region");
    let without_shared = MoeRegion::new(
        routing_spec(
            1,
            ExpertCapacityPolicy::Unbounded,
            Some(ExpertOverflowPolicy::Drop),
            Some(DeterministicTieBreak::LowestIndex),
            &[],
        ),
        placement(),
        limits(),
    )
    .expect("a complete spec")
    .execute(&router_tokens(), &member_set(2), RankId::new(0))
    .expect("a live region");
    assert_ne!(with_shared.outputs(), without_shared.outputs());
    // A shared expert that is not placed is refused rather than skipped.
    assert_eq!(
        MoeRegion::new(
            routing_spec(
                1,
                ExpertCapacityPolicy::Unbounded,
                Some(ExpertOverflowPolicy::Drop),
                Some(DeterministicTieBreak::LowestIndex),
                &[9]
            ),
            placement(),
            limits()
        )
        .expect_err("expert nine is not placed")
        .kind(),
        CollectiveErrorKind::SharedExpertNotPlaced { expert: 9 }
    );
}

#[test]
fn a_malformed_region_is_refused_before_the_first_token() {
    assert_eq!(
        MoeRegion::new(
            routing_spec(
                9,
                ExpertCapacityPolicy::Unbounded,
                Some(ExpertOverflowPolicy::Drop),
                Some(DeterministicTieBreak::LowestIndex),
                &[]
            ),
            placement(),
            limits()
        )
        .expect_err("top-9 over four experts")
        .kind(),
        CollectiveErrorKind::TopKExceedsExperts {
            top_k: 9,
            experts: 4
        }
    );
    assert_eq!(
        ExpertPlacement::new(&[], &limits())
            .expect_err("a region with no experts")
            .kind(),
        CollectiveErrorKind::NoExperts
    );
    let region = MoeRegion::new(
        routing_spec(
            1,
            ExpertCapacityPolicy::Unbounded,
            Some(ExpertOverflowPolicy::Drop),
            Some(DeterministicTieBreak::LowestIndex),
            &[],
        ),
        placement(),
        limits(),
    )
    .expect("a complete spec");
    assert_eq!(
        region
            .execute(&[], &member_set(2), RankId::new(0))
            .expect_err("no tokens")
            .kind(),
        CollectiveErrorKind::NoTokens
    );
    let wrong_width = vec![RouterToken::new(0, vec![1.0, 2.0]).expect("nonempty")];
    assert_eq!(
        region
            .execute(&wrong_width, &member_set(2), RankId::new(0))
            .expect_err("a token narrower than the router")
            .kind(),
        CollectiveErrorKind::TokenWidthMismatch {
            token: 0,
            expected: 4,
            found: 2
        }
    );
    let repeated = vec![
        RouterToken::new(3, vec![1.0, 2.0, 3.0, 4.0]).expect("nonempty"),
        RouterToken::new(3, vec![1.0, 2.0, 3.0, 4.0]).expect("nonempty"),
    ];
    assert_eq!(
        region
            .execute(&repeated, &member_set(2), RankId::new(0))
            .expect_err("one token index twice")
            .kind(),
        CollectiveErrorKind::DuplicateToken { token: 3 }
    );
}

#[test]
fn a_region_on_ranks_that_do_not_exist_is_refused() {
    // The group is a `MemberSet`, not a count. Rewritten 2026-08-24 with that change: `local` and
    // every expert's owner are now checked against a group something actually built, so the
    // dispatch stage cannot count a movement to a machine nobody named and the planner's
    // all-to-all figure cannot be attributed to a rank that is not in the group.
    let region = MoeRegion::new(
        routing_spec(
            1,
            ExpertCapacityPolicy::Unbounded,
            Some(ExpertOverflowPolicy::Drop),
            Some(DeterministicTieBreak::LowestIndex),
            &[],
        ),
        placement(),
        limits(),
    )
    .expect("a complete spec");
    // A region on no ranks is now unbuildable rather than refused at execution: the empty group
    // stops at the member set's own constructor, which is the earlier of the two places.
    assert_eq!(
        MemberSet::new(&[], &limits())
            .expect_err("a group on no ranks")
            .kind(),
        CollectiveErrorKind::EmptyMemberSet
    );
    assert_eq!(
        region
            .execute(&router_tokens(), &member_set(2), RankId::new(5))
            .expect_err("rank five in a group of two")
            .kind(),
        CollectiveErrorKind::RankOutOfRange {
            rank: 5,
            members: 2
        }
    );
    // The placement puts experts 2 and 3 on rank one, so a one-rank group cannot hold them.
    assert_eq!(
        region
            .execute(&router_tokens(), &member_set(1), RankId::new(0))
            .expect_err("an expert on a rank the group does not have")
            .kind(),
        CollectiveErrorKind::ExpertOwnerNotAMember { expert: 2, rank: 1 }
    );
    // And the group that does hold them runs, so the three refusals are a boundary.
    region
        .execute(&router_tokens(), &member_set(2), RankId::new(0))
        .expect("a group of two holds a placement across two ranks");
}

// ---- planner cost inputs -------------------------------------------------------------------

#[test]
fn cost_inputs_are_measured_from_the_run() {
    let region = MoeRegion::new(
        routing_spec(
            2,
            ExpertCapacityPolicy::Unbounded,
            Some(ExpertOverflowPolicy::Drop),
            Some(DeterministicTieBreak::HighestScoreThenLowestIndex),
            &[],
        ),
        placement(),
        limits(),
    )
    .expect("a complete spec");
    let outcome = region
        .execute(&router_tokens(), &member_set(2), RankId::new(0))
        .expect("a live region");
    let inputs =
        CollectiveCostInputs::from_outcome(&outcome, region.placement(), 4).expect("readable");

    // Locality is the placement, load is the observed count, and the two agree with the run.
    assert_eq!(inputs.expert_locality().len(), 4);
    assert_eq!(
        inputs.expert_load().values().sum::<u64>(),
        outcome.assignments().len() as u64
    );
    assert_eq!(
        inputs.tokens_touching_remote_expert(),
        outcome.dispatched_across_ranks()
    );
    // The all-to-all figure is bytes on a real pair, not an abstract unit.
    let remote = inputs
        .all_to_all_bytes()
        .get(&(RankId::new(0), RankId::new(1)))
        .copied()
        .expect("half the experts are on rank one");
    assert_eq!(remote, outcome.dispatched_across_ranks() * 4 * 4);

    // Imbalance is an exact rational, so two runs that saw the same load report the same number.
    let (numerator, denominator) = inputs.imbalance().spread().expect("some load");
    assert!(
        numerator >= denominator,
        "the busiest expert cannot be below the mean"
    );

    // The hot list is a view of the data. Nothing here decides what to do about it.
    let ranked = inputs.experts_by_load();
    assert_eq!(ranked.len(), 4);
    assert!(ranked.windows(2).all(|pair| match pair {
        [left, right] => left.1 >= right.1,
        _one_element_window_cannot_occur => true,
    }));

    // A migration is measured from this run's assignments rather than predicted.
    let with_migration = inputs
        .clone()
        .with_migration(&outcome, ExpertId::new(2), RankId::new(0))
        .expect("expert two is placed");
    let migration = with_migration.migrations().first().expect("recorded");
    assert_eq!(migration.from, RankId::new(1));
    assert_eq!(migration.to, RankId::new(0));
    assert_eq!(
        migration.tokens_localized,
        inputs
            .expert_load()
            .get(&ExpertId::new(2))
            .copied()
            .unwrap_or(0)
    );
}

// ---- the contribution envelope --------------------------------------------------------------

#[test]
fn contribution_field_table_tiles_the_header_exactly() {
    // What this test checks, and the whole of it: the table tiles `0..CONTRIBUTION_HEADER_BYTES`
    // with no gap and no overlap, and no entry appears twice.
    //
    // **What it does not check, corrected 2026-08-22.** Until the critic panel of that day this
    // test was named `contribution_field_table_lists_every_field` and carried the comment "Every
    // variant of the enum appears in the table exactly once" over the two statements below. That
    // sentence was false: `CONTRIBUTION_FIELDS.len()` and the `Debug` names of the table's own
    // entries are both statements about the table, and neither of them can see the enum's variant
    // set. `ContributionField::offset`'s refusal named this test as its proof, and a variant added
    // to the enum and to `width()` but omitted from the table left the test green and reached the
    // `panic!`.
    //
    // That claim now belongs to the compiler. `wire.rs` expands the enum and the table from one
    // `contribution_fields!` list, so a variant outside the table is not writable, and the macro
    // emits `const _: usize = ContributionField::<variant>.offset()` per variant, which
    // const-evaluates the refusal branch at build time. This test is the run-time half and says
    // only what it can see.
    let mut cursor = 0_usize;
    for field in CONTRIBUTION_FIELDS {
        assert_eq!(
            field.offset(),
            cursor,
            "{field:?} is not where the table says"
        );
        cursor += field.width();
    }
    assert_eq!(cursor, CONTRIBUTION_HEADER_BYTES);
    // No entry of the table is written twice — a statement about the table, and named as one.
    let named: BTreeSet<String> = CONTRIBUTION_FIELDS
        .iter()
        .map(|field| format!("{field:?}"))
        .collect();
    assert_eq!(named.len(), CONTRIBUTION_FIELDS.len());
}

#[test]
fn a_contribution_round_trips_and_every_field_is_checked() {
    let buffer = CollectiveBuffer::F32(vec![1.5, -2.25, 3.0, 0.0]);
    let bytes = encode_contribution(RankId::new(2), &buffer).expect("encodable");
    let (rank, decoded) = decode_contribution(&bytes, ElementKind::F32, 4).expect("round trip");
    assert_eq!(rank, RankId::new(2));
    assert_eq!(decoded, buffer);

    // A version this build does not know is a refusal, not a best-effort read.
    let mut wrong_version = bytes.clone();
    wrong_version
        .get_mut(ContributionField::Version.offset()..ContributionField::Version.offset() + 2)
        .expect("in range")
        .copy_from_slice(&9_u16.to_be_bytes());
    assert_eq!(
        decode_contribution(&wrong_version, ElementKind::F32, 4)
            .expect_err("version nine")
            .kind(),
        CollectiveErrorKind::UnknownContributionVersion { version: 9 }
    );

    // An element type this build does not know, and one it knows but did not ask for.
    let mut wrong_kind = bytes.clone();
    wrong_kind
        .get_mut(
            ContributionField::ElementKind.offset()..ContributionField::ElementKind.offset() + 2,
        )
        .expect("in range")
        .copy_from_slice(&99_u16.to_be_bytes());
    assert_eq!(
        decode_contribution(&wrong_kind, ElementKind::F32, 4)
            .expect_err("element type ninety-nine")
            .kind(),
        CollectiveErrorKind::UnknownElementCode { code: 99 }
    );
    assert_eq!(
        decode_contribution(&bytes, ElementKind::F64, 4)
            .expect_err("an f32 envelope is not read as f64")
            .kind(),
        CollectiveErrorKind::BufferKindMismatch {
            expected: "f64",
            found: "f32"
        }
    );

    // A count that is not the operation's is refused before the body is looked at.
    assert_eq!(
        decode_contribution(&bytes, ElementKind::F32, 5)
            .expect_err("the operation declared five elements")
            .kind(),
        CollectiveErrorKind::ContributionCountMismatch {
            declared: 4,
            expected: 5
        }
    );

    // Trailing bytes are a refusal, not something a later version might mean.
    let mut trailing = bytes.clone();
    trailing.push(0);
    assert_eq!(
        decode_contribution(&trailing, ElementKind::F32, 4)
            .expect_err("one byte too many")
            .kind(),
        CollectiveErrorKind::ContributionBodyLengthMismatch {
            expected: bytes.len(),
            available: bytes.len() + 1
        }
    );

    // And a buffer shorter than the header itself.
    let truncated = bytes
        .get(..CONTRIBUTION_HEADER_BYTES - 1)
        .expect("in range")
        .to_vec();
    assert_eq!(
        decode_contribution(&truncated, ElementKind::F32, 4)
            .expect_err("a header that is not there")
            .kind(),
        CollectiveErrorKind::TruncatedContribution {
            expected: CONTRIBUTION_HEADER_BYTES,
            available: CONTRIBUTION_HEADER_BYTES - 1
        }
    );
}

// ---- the refusal taxonomy --------------------------------------------------------------------

#[test]
fn every_refusal_declares_its_class_retryability_scope_and_invalidation() {
    // Chapter 30: epoch, membership and fencing are `Cluster`; a break is `Transport`.
    for kind in [
        CollectiveErrorKind::StaleMembershipEpoch {
            current: 2,
            offered: 1,
        },
        CollectiveErrorKind::CommunicatorInvalidated { superseded_by: 3 },
        CollectiveErrorKind::MembershipHashMismatch,
        CollectiveErrorKind::TopologyHashMismatch,
        CollectiveErrorKind::MissingContribution { rank: 1 },
        CollectiveErrorKind::UnknownMember { node: 4 },
        // Fencing, added to this list 2026-08-24. The chapter-30 sentence above used to be a
        // comment only: the list exercised epoch and membership and left fencing out, while the
        // live path classified it as `Transport`.
        CollectiveErrorKind::FencedEpoch,
    ] {
        assert_eq!(
            kind.class(),
            CollectiveErrorClass::Cluster,
            "{kind:?} is not classified as a cluster condition"
        );
    }
    // A fenced writer never publishes again, so the retry answer is `Never` and what dies is the
    // lease. This is the pair a caller matches on to decide whether to try again.
    assert_eq!(
        CollectiveErrorKind::FencedEpoch.retryability(),
        tenta_transport::Retryability::Never
    );
    assert_eq!(
        CollectiveErrorKind::FencedEpoch.invalidation(),
        tenta_transport::ResourceInvalidation::Lease
    );
    assert_eq!(
        CollectiveErrorKind::Transport.class(),
        CollectiveErrorClass::Transport
    );
    assert_eq!(
        CollectiveErrorKind::Transport.retryability(),
        tenta_transport::Retryability::IfIdempotent
    );
    assert_eq!(
        CollectiveErrorKind::Transport.invalidation(),
        tenta_transport::ResourceInvalidation::Connection
    );
    // A declaration disagreement does not become correct on the second attempt.
    assert_eq!(
        CollectiveErrorKind::ShardGap { at: 4 }.retryability(),
        tenta_transport::Retryability::Never
    );
    assert_eq!(
        CollectiveErrorKind::ShardGap { at: 4 }.scope(),
        tenta_transport::FailureScope::Region
    );
    // A retired communicator kills the lease its work was holding.
    assert_eq!(
        CollectiveErrorKind::CommunicatorInvalidated { superseded_by: 1 }.invalidation(),
        tenta_transport::ResourceInvalidation::Lease
    );
}

#[test]
fn a_transport_refusal_keeps_its_original() {
    // Chapter 30: a layer does not map another layer's error onto its own class without keeping
    // the original in the cause chain.
    let original = TransportError::new(TransportErrorKind::ConnectionLost);
    let mapped = crate::error::CollectiveError::from(original);
    assert_eq!(mapped.kind(), CollectiveErrorKind::Transport);
    let cause = std::error::Error::source(&mapped).expect("the original is kept");
    assert!(
        format!("{cause:?}").contains("ConnectionLost"),
        "the original was replaced: {cause:?}"
    );
}

// ---- limits and topology ---------------------------------------------------------------------

#[test]
fn a_bound_of_zero_and_a_bound_past_the_ceiling_are_both_refused() {
    assert_eq!(
        CollectiveLimits::new(0, 16, 16, 16)
            .expect_err("nothing would ever be admitted")
            .kind(),
        CollectiveErrorKind::ZeroLimit { field: "members" }
    );
    assert_eq!(
        CollectiveLimits::new(16, crate::limits::ELEMENT_CEILING + 1, 16, 16)
            .expect_err("past this build's ceiling")
            .kind(),
        CollectiveErrorKind::LimitTooLarge {
            field: "elements",
            declared: crate::limits::ELEMENT_CEILING + 1,
            ceiling: crate::limits::ELEMENT_CEILING
        }
    );
    // And the bound is enforced at execution, not only at construction.
    let bounded = CollectiveLimits::new(4, 2, 4, 4).expect("small but legal");
    let runtime = ReferenceCollectiveRuntime::new(bounded, TopologyPlan::Flat, gate());
    let comm = runtime.create_communicator(&members(2)).expect("a group");
    assert_eq!(
        runtime
            .execute(operation(
                &comm,
                CollectiveKind::AllReduce,
                Some(ReductionOperator::Sum),
                None,
                &vec![vec![1.0_f32; 4]; 2]
            ))
            .expect_err("four elements against a bound of two")
            .kind(),
        CollectiveErrorKind::ElementCountTooLarge {
            declared: 4,
            limit: 2
        }
    );
}

#[test]
fn a_topology_that_does_not_cover_the_group_is_refused() {
    let set = MemberSet::new(&members(6), &limits()).expect("six nodes");
    assert_eq!(
        Topology::new(&[GroupWidth::new(4).expect("nonzero")], &set)
            .expect_err("four does not cover six")
            .kind(),
        CollectiveErrorKind::TopologyExtentMismatch {
            product: 4,
            members: 6
        }
    );
    assert_eq!(
        Topology::new(&[], &set).expect_err("no levels").kind(),
        CollectiveErrorKind::EmptyTopology
    );
    assert_eq!(
        GroupWidth::new(0).expect_err("zero is not a width").kind(),
        CollectiveErrorKind::ZeroTopologyGroup { level: 0 }
    );
    // A plan whose group size does not divide the member count is refused, not rounded.
    let runtime = runtime(TopologyPlan::Hierarchical { ranks_per_group: 4 });
    assert_eq!(
        runtime
            .create_communicator(&members(6))
            .expect_err("four does not divide six")
            .kind(),
        CollectiveErrorKind::TopologyExtentMismatch {
            product: 4,
            members: 6
        }
    );
}

#[test]
fn the_fold_order_is_the_topology_and_nothing_else() {
    let set = MemberSet::new(&members(8), &limits()).expect("eight nodes");
    let flat = Topology::flat(&set).expect("flat");
    let two = Topology::new(
        &[
            GroupWidth::new(2).expect("nonzero"),
            GroupWidth::new(4).expect("nonzero"),
        ],
        &set,
    )
    .expect("2 x 4");
    // Both fold every rank into rank zero in seven steps; the *order* is what differs.
    assert_eq!(flat.fold_order().expect("built").len(), 7);
    assert_eq!(two.fold_order().expect("built").len(), 7);
    assert_ne!(
        flat.fold_order().expect("built"),
        two.fold_order().expect("built")
    );
    assert_eq!(flat.fold_root().expect("nonempty"), RankId::new(0));
    assert_eq!(two.fold_root().expect("nonempty"), RankId::new(0));
    // Every rank other than the root is a source exactly once, so nothing is folded twice and
    // nothing is missed.
    for topology in [&flat, &two] {
        let mut sources: Vec<u32> = topology
            .fold_order()
            .expect("built")
            .into_iter()
            .map(|(_, source)| source.get())
            .collect();
        sources.sort_unstable();
        assert_eq!(sources, (1..8).collect::<Vec<u32>>());
    }
    assert_ne!(
        flat.content_hash().expect("hashable").digest(),
        two.content_hash().expect("hashable").digest()
    );
}

// ---- the grouped expert GEMM -----------------------------------------------------------------
//
// The stage this card was reopened for. `moe.rs` used to compute `features[i] * value_row[i]`,
// which is a per-channel scale; an expert is a gated feed-forward network. The tests below check
// the three things that separates the two: the arithmetic against the exact CPU reference, the
// grouping against a naive per-token loop, and the dependence of an output element on every input
// element rather than on its own channel.

/// The differential fixture's shapes.
///
/// Multiples of thirty-two, because a `Q8_0` block covers thirty-two elements and the reference's
/// row dot is defined on whole blocks. Nothing in the implementation requires a multiple of
/// anything; this is the *reference's* granularity, not the crate's.
const DIFFERENTIAL_WIDTH: usize = 64;
const DIFFERENTIAL_HIDDEN: usize = 32;
const DIFFERENTIAL_TOKENS: u32 = 16;

/// The tolerance declared in `evidence/TF-P02-026/grouped-expert-gemm.md` §3, **before** this test
/// was written. It is absolute, at a reference scale the test prints. It is never widened.
const GEMM_ABSOLUTE_TOLERANCE: f32 = 1e-4;

/// The fp16 bit pattern of `1/256`: the `Q8_0` scale every fixture weight is exact under, so the
/// reference reads the same bits this crate is handed.
const Q8_0_FIXTURE_SCALE_BITS: u16 = 0x1C00;

/// Which projection index [`expert_weight`] builds a router row under. Zero, one and two are the
/// gate, up and down matrices.
const ROUTER_ROW_PROJECTION: u32 = 3;

/// A `Q8_0` row: one two-byte scale and thirty-two signed codes per block.
fn q8_0_row(codes: &[i8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(codes.len() / 32 * 34);
    for block in codes.as_chunks::<32>().0 {
        bytes.extend_from_slice(&Q8_0_FIXTURE_SCALE_BITS.to_le_bytes());
        for code in block {
            bytes.push(*code as u8);
        }
    }
    bytes
}

fn weight_codes(expert: u32, projection: u32, row: usize, extent: usize) -> Vec<i8> {
    (0..extent)
        .map(|column| expert_weight_code(expert, projection, row, column))
        .collect()
}

/// One expert's output for one token, computed **entirely by `tenta-reference`**.
///
/// Three reference calls per projection row and one reference activation. Not one line of this
/// crate's arithmetic participates: `q8_0_row_dot` folds the row and `gated_silu` joins the two
/// input projections.
fn reference_expert_output(
    expert: u32,
    features: &[f32],
    registry: &tenta_quant::NumericRegistry,
    storage: &tenta_quant::RegisteredSemanticRef,
    budget: &mut tenta_quant::BlockDecodeBudget,
) -> Vec<f32> {
    let mut gate = Vec::with_capacity(DIFFERENTIAL_HIDDEN);
    let mut up = Vec::with_capacity(DIFFERENTIAL_HIDDEN);
    for row in 0..DIFFERENTIAL_HIDDEN {
        gate.push(
            tenta_reference::q8_0_row_dot(
                registry,
                storage,
                budget,
                &q8_0_row(&weight_codes(expert, 0, row, DIFFERENTIAL_WIDTH)),
                features,
            )
            .expect("a whole number of blocks against a finite row"),
        );
        up.push(
            tenta_reference::q8_0_row_dot(
                registry,
                storage,
                budget,
                &q8_0_row(&weight_codes(expert, 1, row, DIFFERENTIAL_WIDTH)),
                features,
            )
            .expect("a whole number of blocks against a finite row"),
        );
    }
    let hidden = tenta_reference::gated_silu(&gate, &up).expect("two projections of one width");
    (0..DIFFERENTIAL_WIDTH)
        .map(|row| {
            tenta_reference::q8_0_row_dot(
                registry,
                storage,
                budget,
                &q8_0_row(&weight_codes(expert, 2, row, DIFFERENTIAL_HIDDEN)),
                &hidden,
            )
            .expect("a whole number of blocks against a finite row")
        })
        .collect()
}

/// Four wide experts on two ranks, with the same weights [`reference_expert_output`] reconstructs.
fn differential_placement() -> ExpertPlacement {
    let descriptors: Vec<ExpertDescriptor> = (0..4_u32)
        .map(|expert| {
            let router_row = (0..DIFFERENTIAL_WIDTH)
                .map(|column| expert_weight(expert, ROUTER_ROW_PROJECTION, 0, column))
                .collect();
            ExpertDescriptor::new(
                ExpertId::new(expert),
                RankId::new(expert / 2),
                router_row,
                expert_ffn(expert, DIFFERENTIAL_WIDTH, DIFFERENTIAL_HIDDEN),
            )
            .expect("equal widths")
        })
        .collect();
    ExpertPlacement::new(&descriptors, &limits()).expect("four experts of one width")
}

/// Sixteen tokens whose features carry a full `f32` mantissa.
///
/// Deliberately not dyadic: a fixture of small exact numbers would make every accumulation exact,
/// and a comparison that cannot round is not a comparison of summation order.
fn differential_tokens() -> Vec<RouterToken> {
    (0..DIFFERENTIAL_TOKENS)
        .map(|index| {
            let mut state = index.wrapping_mul(0x9E37_79B9) ^ 0xDEAD_BEEF;
            let features = (0..DIFFERENTIAL_WIDTH)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 8) as f32 / 8_388_608.0 - 1.0
                })
                .collect();
            RouterToken::new(index, features).expect("nonempty")
        })
        .collect()
}

fn differential_region() -> MoeRegion {
    MoeRegion::new(
        routing_spec(
            2,
            ExpertCapacityPolicy::Unbounded,
            Some(ExpertOverflowPolicy::Drop),
            Some(DeterministicTieBreak::HighestScoreThenLowestIndex),
            &[],
        ),
        differential_placement(),
        limits(),
    )
    .expect("a complete spec")
}

#[test]
fn grouped_expert_gemm_matches_cpu_reference_within_declared_tolerance() {
    // Precondition, so the two sides are compared on the same numbers rather than on two roundings
    // of one intention: the block the reference decodes is bit for bit the weight this crate holds.
    let registry =
        tenta_quant::NumericRegistry::with_standard_formats().expect("original registry");
    let id = tenta_quant::standard_alias(&registry, "gguf-q8-0").expect("Q8 ID");
    let storage = tenta_quant::RegisteredSemanticRef::of(registry.resolve(&id).expect("Q8 body"))
        .expect("reference");
    let mut precondition_budget =
        tenta_quant::BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
            blocks: 1,
            input_bytes: 34,
            output_elements: 32,
        });
    let bytes = q8_0_row(&weight_codes(0, 0, 0, 32));
    let mut output = [0_u32; 32];
    let decoded = tenta_quant::decode_block(
        &registry,
        &storage,
        tenta_quant::BlockInput {
            bytes: &bytes,
            offset: 0,
            order: tenta_quant::ScalarByteOrder::Little,
        },
        &mut output,
        &mut precondition_budget,
    )
    .expect("thirty-four bytes");
    let decoded: Vec<f32> = decoded.bits().iter().copied().map(f32::from_bits).collect();
    for (column, value) in decoded.iter().enumerate() {
        assert_eq!(
            value.to_bits(),
            expert_weight(0, 0, 0, column).to_bits(),
            "the reference and this crate hold different weights at column {column}"
        );
    }

    let tokens = differential_tokens();
    let outcome = differential_region()
        .execute(&tokens, &member_set(2), RankId::new(0))
        .expect("a live region");
    let features: BTreeMap<u32, &[f32]> = tokens
        .iter()
        .map(|token| (token.index(), token.features()))
        .collect();

    let mut elements = 0_usize;
    let mut max_abs_diff = 0.0_f32;
    let mut scale = 0.0_f32;
    let mut differing_bits = 0_usize;
    let projections_per_expert = 2 * DIFFERENTIAL_HIDDEN * (DIFFERENTIAL_WIDTH / 32)
        + DIFFERENTIAL_WIDTH * (DIFFERENTIAL_HIDDEN / 32);
    let blocks = (outcome.expert_outputs().len() as u64)
        .checked_mul(projections_per_expert as u64)
        .expect("bounded fixture blocks");
    let mut budget = tenta_quant::BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
        blocks,
        input_bytes: blocks.checked_mul(34).expect("bytes"),
        output_elements: blocks.checked_mul(32).expect("elements"),
    });
    for ((expert, token), produced) in outcome.expert_outputs() {
        let input = features
            .get(token)
            .copied()
            .expect("every token was scored");
        let expected =
            reference_expert_output(expert.get(), input, &registry, &storage, &mut budget);
        assert_eq!(
            produced.len(),
            expected.len(),
            "expert {expert:?} produced a row of the wrong width for token {token}"
        );
        for (left, right) in produced.iter().zip(expected.iter()) {
            let difference = (left - right).abs();
            // Written as `<=` rather than as `!(x > tol)`: `NaN <= tol` is false, so a value that is
            // not a number fails here instead of sliding through a negated comparison.
            assert!(
                difference <= GEMM_ABSOLUTE_TOLERANCE,
                "expert {expert:?} token {token}: |{left} - {right}| = {difference} exceeds the \
                 declared tolerance {GEMM_ABSOLUTE_TOLERANCE:e}"
            );
            if left.to_bits() != right.to_bits() {
                differing_bits += 1;
            }
            if difference > max_abs_diff {
                max_abs_diff = difference;
            }
            if right.abs() > scale {
                scale = right.abs();
            }
            elements += 1;
        }
    }

    // Sixteen tokens, top-2, no capacity: thirty-two rows of sixty-four elements.
    assert_eq!(outcome.expert_outputs().len(), 32);
    assert_eq!(elements, 2_048);
    // Printed before the last check, not after it, so a run that fails still records the numbers
    // that made it fail.
    println!(
        "grouped-expert-gemm vs tenta-reference: elements={elements} \
         max_abs_diff={max_abs_diff:e} reference_scale={scale:e} \
         tolerance={GEMM_ABSOLUTE_TOLERANCE:e} differing_bits={differing_bits}"
    );
    // The second, stricter check, declared in the evidence alongside the tolerance: both sides fold
    // in ascending element index into one accumulator, so they are operation-for-operation
    // identical and any difference at all is a finding rather than noise.
    assert_eq!(
        differing_bits, 0,
        "{differing_bits} of {elements} elements differ from the reference in their bits"
    );
}

/// One expert's output for one token, computed by indexing rather than by grouping.
///
/// Deliberately the other shape: one row at a time, one output element at a time, addressed by
/// arithmetic on indices instead of by `chunks_exact`. A bug shared between this and the grouped
/// path would have to be a bug in the same expression written two different ways.
fn naive_expert_output(feed_forward: &ExpertFeedForward, features: &[f32]) -> Vec<f32> {
    let width = feed_forward.width();
    let hidden = feed_forward.hidden();
    let dot = |weights: &[f32], row: usize, extent: usize, input: &[f32]| -> f32 {
        let mut accumulator = 0.0_f32;
        for column in 0..extent {
            accumulator += input[column] * weights[row * extent + column];
        }
        accumulator
    };
    let mut activated = Vec::with_capacity(hidden);
    for row in 0..hidden {
        let gate = dot(feed_forward.gate(), row, width, features);
        let up = dot(feed_forward.up(), row, width, features);
        activated.push((gate / (1.0 + (-gate).exp())) * up);
    }
    (0..width)
        .map(|row| dot(feed_forward.down(), row, hidden, &activated))
        .collect()
}

#[test]
fn grouped_expert_gemm_agrees_with_a_naive_per_token_loop() {
    // The reference anchors the grouped path — see the test above. This one is the third opinion:
    // a grouped GEMM that agreed with a naive loop but not with the reference would be two wrong
    // implementations, so this test is only meaningful next to that one.
    let tokens = differential_tokens();
    let placement = differential_placement();
    let outcome = differential_region()
        .execute(&tokens, &member_set(2), RankId::new(0))
        .expect("a live region");
    let features: BTreeMap<u32, &[f32]> = tokens
        .iter()
        .map(|token| (token.index(), token.features()))
        .collect();

    let mut compared = 0_usize;
    for ((expert, token), produced) in outcome.expert_outputs() {
        let descriptor = placement.descriptor(*expert).expect("placed");
        let input = features.get(token).copied().expect("scored");
        let naive = naive_expert_output(descriptor.feed_forward(), input);
        assert_eq!(produced.len(), naive.len());
        for (index, (grouped, loose)) in produced.iter().zip(naive.iter()).enumerate() {
            assert_eq!(
                grouped.to_bits(),
                loose.to_bits(),
                "expert {expert:?} token {token} element {index}: grouped {grouped} vs naive {loose}"
            );
            compared += 1;
        }
    }
    assert_eq!(compared, 2_048);
}

#[test]
fn moe_grouped_gemm_dispatches_once_per_group_not_once_per_token() {
    let tokens = differential_tokens();
    let outcome = differential_region()
        .execute(&tokens, &member_set(2), RankId::new(0))
        .expect("a live region");

    let rows = outcome
        .trace()
        .iter()
        .find(|record| record.stage == MoeStage::GroupedExpertGemm)
        .expect("the stage is in the trace")
        .units;
    let groups = outcome.groups().len() as u64;
    // Every expert took work, so "grouped" is a claim about more than one group.
    assert_eq!(groups, 4);
    assert_eq!(rows, 32);
    // Three dispatches per group — gate, up, down — whatever the size of the group.
    //
    // The number is now an **observation**: `gemm_dispatches` is incremented inside
    // `grouped_projection`, the function that actually dispatches. Until 2026-08-24 it was
    // incremented once per group in `execute`, one level above, so this assertion compared
    // `3 * groups` against `3 * groups` and the verifier showed a per-token `apply_group` would
    // still have reported twelve. The named constant is used here rather than a literal `3`,
    // which is what it exists for.
    assert_eq!(
        outcome.gemm_dispatches(),
        ExpertFeedForward::dispatches_per_group() * groups
    );
    // And that is the whole point: a per-token implementation would issue three per row.
    assert!(
        outcome.gemm_dispatches() < rows,
        "{} dispatches for {rows} rows is not a grouped GEMM",
        outcome.gemm_dispatches()
    );

    // A shared expert is one more group covering every token, not one more pass per token — and it
    // is not a router candidate, so naming expert zero as shared leaves three routable experts.
    let with_shared = MoeRegion::new(
        routing_spec(
            2,
            ExpertCapacityPolicy::Unbounded,
            Some(ExpertOverflowPolicy::Drop),
            Some(DeterministicTieBreak::HighestScoreThenLowestIndex),
            &[0],
        ),
        differential_placement(),
        limits(),
    )
    .expect("a complete spec")
    .execute(&tokens, &member_set(2), RankId::new(0))
    .expect("a live region");
    let shared_groups = with_shared.groups().len() as u64;
    assert_eq!(
        shared_groups, 3,
        "expert zero is shared, so it is not routed"
    );
    assert_eq!(
        with_shared.gemm_dispatches(),
        ExpertFeedForward::dispatches_per_group() * (shared_groups + 1)
    );
    // Every one of the sixteen tokens still passed through the shared expert once.
    assert_eq!(
        with_shared
            .expert_outputs()
            .keys()
            .filter(|(expert, _)| *expert == ExpertId::new(0))
            .count(),
        tokens.len()
    );
}

#[test]
fn an_expert_output_element_depends_on_every_input_element() {
    // The test the stand-in could never have passed. `out[i] = features[i] * value_row[i]` makes
    // output element zero a function of input element zero alone; a matrix product makes it a
    // function of all of them. One expert, so the two runs route identically and the only thing
    // that changed is the last feature.
    let descriptors = vec![
        ExpertDescriptor::new(
            ExpertId::new(0),
            RankId::new(0),
            vec![1.0, 0.0, 0.0, 0.0],
            expert_ffn(0, FIXTURE_WIDTH, FIXTURE_HIDDEN),
        )
        .expect("equal widths"),
    ];
    let region = MoeRegion::new(
        routing_spec(
            1,
            ExpertCapacityPolicy::Unbounded,
            Some(ExpertOverflowPolicy::Drop),
            Some(DeterministicTieBreak::LowestIndex),
            &[],
        ),
        ExpertPlacement::new(&descriptors, &limits()).expect("one expert"),
        limits(),
    )
    .expect("a complete spec");

    let base = vec![0.25_f32, -0.5, 0.75, 1.0];
    let mut changed = base.clone();
    changed[3] = -1.0;
    let outcome = region
        .execute(
            &[
                RouterToken::new(0, base).expect("nonempty"),
                RouterToken::new(1, changed).expect("nonempty"),
            ],
            &member_set(1),
            RankId::new(0),
        )
        .expect("a live region");

    let first = outcome
        .expert_outputs()
        .get(&(ExpertId::new(0), 0))
        .expect("token zero ran");
    let second = outcome
        .expert_outputs()
        .get(&(ExpertId::new(0), 1))
        .expect("token one ran");
    assert_ne!(
        first[0], second[0],
        "changing the last input element left the first output element alone: this is a scale, \
         not a matrix product"
    );
    // And the two tokens differ in exactly one input element, so nothing else can explain it.
    assert_eq!(first.len(), FIXTURE_WIDTH);
}

#[test]
fn a_malformed_expert_body_is_refused_rather_than_reshaped() {
    let activation = gated_silu_activation_id().expect("registered");
    let ok = |gate: Vec<f32>, up: Vec<f32>, down: Vec<f32>| {
        ExpertFeedForward::new(4, 8, gate, up, down, &activation, &limits())
    };
    let full = || vec![0.5_f32; 32];

    // The control: the shape this build accepts, so every refusal below is about what it changed.
    assert!(ok(full(), full(), full()).is_ok());

    assert_eq!(
        ExpertFeedForward::new(0, 8, vec![], vec![], vec![], &activation, &limits())
            .expect_err("a zero width is not a small expert")
            .kind(),
        CollectiveErrorKind::ZeroExpertDimension { field: "width" }
    );
    assert_eq!(
        ExpertFeedForward::new(4, 0, vec![], vec![], vec![], &activation, &limits())
            .expect_err("a zero hidden width is not a small expert")
            .kind(),
        CollectiveErrorKind::ZeroExpertDimension { field: "hidden" }
    );
    // Each projection is named in its own refusal, so a caller is told which matrix is wrong.
    assert_eq!(
        ok(vec![0.5; 31], full(), full())
            .expect_err("a short gate matrix")
            .kind(),
        CollectiveErrorKind::ExpertProjectionLengthMismatch {
            projection: "gate",
            expected: 32,
            found: 31,
        }
    );
    assert_eq!(
        ok(full(), vec![0.5; 33], full())
            .expect_err("a long up matrix")
            .kind(),
        CollectiveErrorKind::ExpertProjectionLengthMismatch {
            projection: "up",
            expected: 32,
            found: 33,
        }
    );
    assert_eq!(
        ok(full(), full(), vec![0.5; 8])
            .expect_err("a short down matrix")
            .kind(),
        CollectiveErrorKind::ExpertProjectionLengthMismatch {
            projection: "down",
            expected: 32,
            found: 8,
        }
    );
    // A weight that is not a number is refused where the weights are admitted, not in the
    // accumulator where a comparison would let it through.
    let mut poisoned = full();
    poisoned[7] = f32::NAN;
    assert_eq!(
        ok(full(), full(), poisoned)
            .expect_err("a weight that is not a number")
            .kind(),
        CollectiveErrorKind::NonFiniteExpertWeight {
            projection: "down",
            index: 7,
        }
    );
    let mut infinite = full();
    infinite[0] = f32::INFINITY;
    assert_eq!(
        ok(infinite, full(), full())
            .expect_err("an infinite weight")
            .kind(),
        CollectiveErrorKind::NonFiniteExpertWeight {
            projection: "gate",
            index: 0,
        }
    );
    // Past the declared element bound, refused before anything is allocated against it.
    let bound = CollectiveLimits::new(64, 16, 256, 4_096).expect("nothing past a ceiling");
    assert_eq!(
        ExpertFeedForward::new(4, 8, full(), full(), full(), &activation, &bound)
            .expect_err("thirty-two elements past a bound of sixteen")
            .kind(),
        CollectiveErrorKind::ExpertWeightsTooLarge {
            elements: 32,
            limit: 16,
        }
    );
    // An activation this build does not implement is a refusal, never the nearest one that runs.
    assert_eq!(
        ExpertFeedForward::new(
            4,
            8,
            full(),
            full(),
            full(),
            &dot_product_score_id().expect("registered"),
            &limits(),
        )
        .expect_err("a router score is not an activation")
        .kind(),
        CollectiveErrorKind::UnknownExpertActivation
    );
    // And a router row that does not match the body's width is refused at the descriptor, so the
    // region cannot route by one shape and compute by another.
    assert_eq!(
        ExpertDescriptor::new(
            ExpertId::new(0),
            RankId::new(0),
            vec![1.0, 0.0],
            expert_ffn(0, FIXTURE_WIDTH, FIXTURE_HIDDEN),
        )
        .expect_err("a two-wide router row against a four-wide expert")
        .kind(),
        CollectiveErrorKind::ExpertWidthMismatch {
            expert: 0,
            expected: 4,
            found: 2,
        }
    );
}

#[test]
fn a_shared_expert_is_scored_by_nobody_and_combined_exactly_once() {
    // Reproduction of the 2026-08-24 verifier finding B-F7, then the guard for its fix.
    //
    // `placement()`'s router rows are the four unit vectors and every token's features ascend, so
    // expert 3 wins the router outright on every token. Naming expert 3 as the shared expert
    // therefore *forces* the overlap the finding is about: the routed loop and the shared loop both
    // folded expert 3 in, giving it a coefficient `w + 1.0` that no routing rule produced, and it
    // consumed routed capacity on the way.
    let region = MoeRegion::new(
        routing_spec(
            1,
            ExpertCapacityPolicy::Unbounded,
            Some(ExpertOverflowPolicy::Drop),
            Some(DeterministicTieBreak::LowestIndex),
            &[3],
        ),
        placement(),
        limits(),
    )
    .expect("a complete spec");
    let outcome = region
        .execute(&router_tokens(), &member_set(2), RankId::new(0))
        .expect("a live region");

    // A shared expert is not a router candidate, so it holds no assignment and takes no capacity.
    assert!(
        outcome
            .assignments()
            .iter()
            .all(|assignment| assignment.expert != ExpertId::new(3)),
        "the shared expert was routed as well as shared: {:?}",
        outcome.assignment_shape()
    );
    // `top_k = 1` over the three routable experts leaves expert 2 as the highest-scoring one.
    assert!(
        outcome
            .assignments()
            .iter()
            .all(|assignment| assignment.expert == ExpertId::new(2)),
        "{:?}",
        outcome.assignment_shape()
    );
    assert_eq!(outcome.assignments().len(), router_tokens().len());

    for token in router_tokens() {
        let routed = outcome
            .expert_outputs()
            .get(&(ExpertId::new(2), token.index()))
            .expect("the routed expert ran");
        let shared = outcome
            .expert_outputs()
            .get(&(ExpertId::new(3), token.index()))
            .expect("the shared expert ran");
        let combined = outcome
            .outputs()
            .get(&token.index())
            .expect("one output per token");
        for (index, value) in combined.iter().enumerate() {
            // Softmax over one selected expert is exactly `1.0`, and the shared coefficient is
            // `1.0` with nothing rerouted. Folded in the region's own order: routed, then shared.
            let expected = (0.0_f32 + 1.0_f32 * routed[index]) + 1.0_f32 * shared[index];
            assert_eq!(
                value.to_bits(),
                expected.to_bits(),
                "token {} element {index}: combined {value} is not routed {} + shared {} once each",
                token.index(),
                routed[index],
                shared[index]
            );
            // The defect this test was written for, named as a value: expert three folded twice.
            assert_ne!(
                value.to_bits(),
                (2.0_f32 * shared[index]).to_bits(),
                "token {} element {index}: the shared expert was counted twice",
                token.index()
            );
        }
    }
}

#[test]
fn a_refused_duplicate_contribution_leaves_the_first_buffer_in_place() {
    // Reproduction of the 2026-08-24 verifier finding A-F4/B-F2, then the guard for its fix.
    // `BTreeMap::insert` installs the new value before it returns the old one, so the refusal used
    // to keep the replacement. `check_operand` cannot see it — it checks only that every member
    // rank has a key of the right length, which the overwritten set satisfies — so a caller that
    // read `UnexpectedContribution` as "already have it" reduced the second, replaced operand.
    let mut set = ContributionSet::new();
    set.insert(RankId::new(0), CollectiveBuffer::F32(vec![1.0, 2.0]))
        .expect("the first buffer for rank zero");
    assert_eq!(
        set.insert(RankId::new(0), CollectiveBuffer::F32(vec![9.0, 9.0]))
            .expect_err("one buffer per rank")
            .kind(),
        CollectiveErrorKind::UnexpectedContribution { rank: 0 }
    );
    // The observable state after the refusal is the state before the attempt.
    assert_eq!(
        set.get(RankId::new(0))
            .expect("the first buffer is still there"),
        &CollectiveBuffer::F32(vec![1.0, 2.0])
    );
    assert_eq!(set.len(), 1);
}

#[test]
fn a_refused_duplicate_region_assignment_leaves_the_first_strategy_in_place() {
    // Reproduction of the 2026-08-24 verifier finding A-F3/B-F4, then the guard for its fix. The
    // variant's own doc says "the second does not silently win"; it did, and `strategy_of` is
    // public, so the corrupted map was observable after the refusal.
    let mut map = RegionParallelismMap::new();
    let region = RegionName::new("moe").expect("canonical");
    map.assign(
        region.clone(),
        ParallelismStrategy::new(
            &[(ParallelismKind::Tensor, 2), (ParallelismKind::Expert, 4)],
            RegionShape::MixtureOfExperts { experts: 16 },
            &devices(8),
        )
        .expect("tp2 x ep4"),
    )
    .expect("the first assignment");
    assert_eq!(
        map.assign(
            region.clone(),
            ParallelismStrategy::new(
                &[(ParallelismKind::Tensor, 1)],
                RegionShape::Dense,
                &devices(1)
            )
            .expect("tp1"),
        )
        .expect_err("one region, one strategy")
        .kind(),
        CollectiveErrorKind::DuplicateRegionAssignment
    );
    let after = map.strategy_of(&region).expect("still assigned");
    assert_eq!(after.width(), 8);
    assert_eq!(after.degree_of(ParallelismKind::Expert), Some(4));
    assert_eq!(after.shape(), RegionShape::MixtureOfExperts { experts: 16 });
    assert_eq!(map.regions().len(), 1);
}

#[test]
fn a_contribution_envelope_is_laid_out_by_the_field_table() {
    // Written 2026-08-24 for the verifier's finding A-F2. `encode_contribution` used to write four
    // positional literals and never touch `ContributionField::offset`, so reordering
    // `contribution_fields!` desynchronised the writer from the reader and **no test noticed** —
    // the verifier hand-checked a `Version`/`ElementKind` swap against the whole suite. It survived
    // because the two fields are both two bytes wide and because `ElementKind::F32`'s code is `1`,
    // the same value as `CONTRIBUTION_VERSION`, and because no test ever encoded an `F64`.
    //
    // This test closes both halves: the envelope is `F64`, so the version slot and the element-kind
    // slot hold different values, and the whole header is pinned to a literal. Any reordering or
    // rewidening of the table now moves these bytes.
    let buffer = CollectiveBuffer::F64(vec![1.5, -2.25]);
    let bytes = encode_contribution(RankId::new(2), &buffer).expect("encodable");
    assert_eq!(
        bytes,
        vec![
            // Version = 1
            0x00, 0x01, // ElementKind = 2 (f64)
            0x00, 0x02, // Rank = 2
            0x00, 0x00, 0x00, 0x02, // ElementCount = 2
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, // 1.5f64
            0x3F, 0xF8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // -2.25f64
            0xC0, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ]
    );

    // And every field is read back out of the slot the table puts it in, so the literal above and
    // the table are the same statement rather than two.
    let version = &bytes[ContributionField::Version.offset()
        ..ContributionField::Version.offset() + ContributionField::Version.width()];
    assert_eq!(version, CONTRIBUTION_VERSION.to_be_bytes());
    let kind = &bytes[ContributionField::ElementKind.offset()
        ..ContributionField::ElementKind.offset() + ContributionField::ElementKind.width()];
    assert_eq!(kind, ElementKind::F64.code().to_be_bytes());
    let rank = &bytes[ContributionField::Rank.offset()
        ..ContributionField::Rank.offset() + ContributionField::Rank.width()];
    assert_eq!(rank, 2_u32.to_be_bytes());
    let count = &bytes[ContributionField::ElementCount.offset()
        ..ContributionField::ElementCount.offset() + ContributionField::ElementCount.width()];
    assert_eq!(count, 2_u64.to_be_bytes());

    // The round trip nobody made before: an `F64` envelope. Under the old encoder a genuine `F64`
    // buffer decoded as `UnknownContributionVersion { version: 2 }` the moment the table moved.
    let (decoded_rank, decoded) =
        decode_contribution(&bytes, ElementKind::F64, 2).expect("round trip");
    assert_eq!(decoded_rank, RankId::new(2));
    assert_eq!(decoded, buffer);
}

#[test]
fn a_registered_semantic_with_a_different_schema_hash_is_a_different_entry() {
    // Written 2026-08-25 for the verifier's finding A-F8. All three resolvers used to key on
    // `(namespace, name, version)` and drop `schema_hash`, and every id this crate minted carried
    // one shared zero digest — so a revised gated-SiLU carrying its true schema hash resolved to
    // this build's expression. `an_unregistered_router_semantic_is_an_error` varies name and
    // version; this one varies only the hash, which is the field that was ignored.
    let genuine = dot_product_score_id().expect("registered");
    let impostor = tenta_quant::RegisteredSemanticId::new(
        genuine.namespace().clone(),
        genuine.name().clone(),
        genuine.version(),
        tenta_core_types::ContentHash::new(domain(ROUTING_SCHEMA).expect("canonical"), [0; 32]),
    );
    assert_eq!(impostor.namespace(), genuine.namespace());
    assert_eq!(impostor.name(), genuine.name());
    assert_eq!(impostor.version(), genuine.version());
    assert_ne!(impostor.schema_hash(), genuine.schema_hash());

    let mut spec = routing_spec(
        2,
        ExpertCapacityPolicy::Unbounded,
        Some(ExpertOverflowPolicy::Drop),
        Some(DeterministicTieBreak::LowestIndex),
        &[],
    );
    spec.score = RouterScoreFunction { score: impostor };
    assert_eq!(
        MoeRegion::new(spec, placement(), limits())
            .expect_err("the same name over a different schema hash is a different entry")
            .kind(),
        CollectiveErrorKind::UnknownRouterScore
    );

    // The same for an expert activation, which is where a revised body would actually arrive.
    let activation = gated_silu_activation_id().expect("registered");
    let rebodied = tenta_quant::RegisteredSemanticId::new(
        activation.namespace().clone(),
        activation.name().clone(),
        activation.version(),
        tenta_core_types::ContentHash::new(domain(ROUTING_SCHEMA).expect("canonical"), [0; 32]),
    );
    assert_eq!(
        ExpertFeedForward::new(
            FIXTURE_WIDTH,
            FIXTURE_HIDDEN,
            vec![0.0; FIXTURE_WIDTH * FIXTURE_HIDDEN],
            vec![0.0; FIXTURE_WIDTH * FIXTURE_HIDDEN],
            vec![0.0; FIXTURE_WIDTH * FIXTURE_HIDDEN],
            &rebodied,
            &limits(),
        )
        .expect_err("a gated-silu whose schema hash is not this build's")
        .kind(),
        CollectiveErrorKind::UnknownExpertActivation
    );

    // The four entries this build publishes carry four distinct hashes, not one shared zero.
    let published = [
        dot_product_score_id().expect("registered"),
        softmax_over_selected_id().expect("registered"),
        sigmoid_normalization_id().expect("registered"),
        gated_silu_activation_id().expect("registered"),
    ];
    let distinct: BTreeSet<String> = published
        .iter()
        .map(|id| format!("{:?}", id.schema_hash()))
        .collect();
    assert_eq!(distinct.len(), published.len());
    for id in &published {
        assert_ne!(
            format!("{:?}", id.schema_hash()),
            format!(
                "{:?}",
                tenta_core_types::ContentHash::new(
                    domain(ROUTING_SCHEMA).expect("canonical"),
                    [0; 32]
                )
            ),
            "{id:?} still carries the zero digest"
        );
    }
}

#[test]
fn a_placement_of_nothing_but_shared_experts_leaves_the_router_nothing_to_choose() {
    // The other half of the routable pool, 2026-08-25: shared experts are not router candidates, so
    // a placement made entirely of them is a malformed region rather than a router that quietly
    // selects nothing.
    assert_eq!(
        MoeRegion::new(
            routing_spec(
                1,
                ExpertCapacityPolicy::Unbounded,
                Some(ExpertOverflowPolicy::Drop),
                Some(DeterministicTieBreak::LowestIndex),
                &[0, 1, 2, 3],
            ),
            placement(),
            limits(),
        )
        .expect_err("every placed expert is shared")
        .kind(),
        CollectiveErrorKind::NoRoutableExperts { placed: 4 }
    );
    // And `top_k` is bounded by the routable pool, not by the placement: three shared experts out
    // of four leave one to choose from, so `top_k = 2` is refused with the routable count named.
    assert_eq!(
        MoeRegion::new(
            routing_spec(
                2,
                ExpertCapacityPolicy::Unbounded,
                Some(ExpertOverflowPolicy::Drop),
                Some(DeterministicTieBreak::LowestIndex),
                &[1, 2, 3],
            ),
            placement(),
            limits(),
        )
        .expect_err("two of one")
        .kind(),
        CollectiveErrorKind::TopKExceedsExperts {
            top_k: 2,
            experts: 1
        }
    );
}

#[test]
fn the_public_schedule_entry_point_refuses_a_fenced_epoch_and_an_oversized_shape() {
    // Written 2026-08-25 for the verifier's V2. `execute_schedule` is `pub use`d at the crate root
    // and `ReferenceCollectiveRuntime::schedule_for` exists to invite a caller to build its own
    // schedule and run it — yet the function's own doc listed fencing as refusal one while the body
    // never called `check_not_fenced`, and it never applied `CollectiveLimits::max_elements`. Both
    // lived only in the runtime's `execute`, so the crate's stale-writer guard was unchecked on its
    // public path. The gate and the limits are arguments now, and this test drives the function
    // directly rather than through the runtime.
    let mut gate = ControlGate::new(node(1), 10_000, DegradationPolicy::Suspend).expect("ttl");
    let plan = TopologyPlan::Flat;
    let member_set = MemberSet::new(&members(4), &limits()).expect("four nodes");
    let topology = plan.topology(&member_set).expect("flat");
    let comm = Communicator::new(
        tenta_ir::identity::CommunicatorId::new(1),
        member_set,
        topology,
        gate.applied_epoch(),
    )
    .expect("a group");
    let values = vec![vec![2.0_f32; 4]; 4];
    let op = operation(
        &comm,
        CollectiveKind::AllReduce,
        Some(ReductionOperator::Sum),
        None,
        &values,
    );
    let schedule = ReductionSchedule::canonical(
        &comm,
        CollectiveKind::AllReduce,
        Some(ReductionOperator::Sum),
        None,
        op.shape(),
    )
    .expect("canonical");

    // Before the fence, on the public path, the same bytes run.
    let before = execute_schedule(&comm, &gate, &limits(), &schedule, &op).expect("nothing fenced");
    assert_eq!(
        before.get(&RankId::new(0)).expect("rank zero"),
        &CollectiveBuffer::F32(vec![8.0_f32; 4])
    );

    gate.apply(
        &ControlMessage {
            epoch: ControlEpoch::from_raw(1),
            decision: ControlDecision::Fence {
                fenced_through: comm.epoch(),
            },
            payload: ControlPayload::new(Vec::new()).expect("empty"),
        },
        LogicalTime::origin(),
    )
    .expect("a newer control decision");

    let refusal = execute_schedule(&comm, &gate, &limits(), &schedule, &op)
        .expect_err("the epoch has been fenced");
    assert_eq!(refusal.kind(), CollectiveErrorKind::FencedEpoch);
    assert_eq!(refusal.class(), CollectiveErrorClass::Cluster);

    // And the declared element count is bounded here too, before anything is staged. A limit of one
    // element refuses the four-element operand that ran a moment ago.
    let tight = CollectiveLimits::new(64, 1, 256, 4_096).expect("one element is a legal bound");
    let fresh = ControlGate::new(node(1), 10_000, DegradationPolicy::Suspend).expect("ttl");
    assert_eq!(
        execute_schedule(&comm, &fresh, &tight, &schedule, &op)
            .expect_err("four elements against a bound of one")
            .kind(),
        CollectiveErrorKind::ElementCountTooLarge {
            declared: 4,
            limit: 1
        }
    );
}

#[test]
fn a_schedule_built_for_another_operation_is_refused() {
    // Written 2026-08-25 for the verifier's finding B-F8. `ScheduleOperationMismatch` was named by
    // no test, and it is the only thing standing between a `Sum` schedule and a `Max` operation:
    // `build_steps` does not read the reduction operator, so the two have identical step lists and
    // the same content hash body would attest to an operation that did not run. Deleting the guard
    // used to fail nothing.
    let (_runtime, comm) = communicator(4, TopologyPlan::Flat);
    let values = vec![vec![2.0_f32; 4]; 4];
    let summing = ReductionSchedule::canonical(
        &comm,
        CollectiveKind::AllReduce,
        Some(ReductionOperator::Sum),
        None,
        CollectiveShape::new(4, ElementKind::F32).expect("nonzero"),
    )
    .expect("canonical");
    let maximum = operation(
        &comm,
        CollectiveKind::AllReduce,
        Some(ReductionOperator::Max),
        None,
        &values,
    );
    // The two schedules have the same steps, which is exactly why the operator has to be compared.
    let maximum_schedule = ReductionSchedule::canonical(
        &comm,
        CollectiveKind::AllReduce,
        Some(ReductionOperator::Max),
        None,
        CollectiveShape::new(4, ElementKind::F32).expect("nonzero"),
    )
    .expect("canonical");
    assert_eq!(summing.steps(), maximum_schedule.steps());
    assert_eq!(
        execute_schedule(&comm, &gate(), &limits(), &summing, &maximum)
            .expect_err("a sum schedule is not a max schedule")
            .kind(),
        CollectiveErrorKind::ScheduleOperationMismatch
    );
    // The operation's own schedule runs, so the refusal is a boundary rather than a blanket.
    execute_schedule(&comm, &gate(), &limits(), &maximum_schedule, &maximum)
        .expect("the operation's own schedule");
}

#[test]
fn a_refused_membership_change_leaves_the_retiring_communicator_active() {
    // Written 2026-08-25 for the verifier's B-F12: `change_membership` retired the predecessor
    // before the successor existed. The order is corrected — every refusal now happens on the
    // candidate first — but this test is honest about what it can and cannot show.
    //
    // **There is no mutation proof for the reordering itself**, and the reason is worth writing
    // down: after `old.invalidate(epoch)` the only remaining fallible steps are `next_id` (a `u32`
    // overflow) and `Communicator::new`, whose single refusal is a topology/member mismatch that
    // `TopologyPlan::topology` has already ruled out on the line above. So the old order was a real
    // ordering hazard with no reachable consequence today, and restoring it fails no test. What
    // this test does assert is the property the reorder protects, over both refusals that **are**
    // reachable: a refused change leaves the group exactly as it was.
    let runtime = runtime(TopologyPlan::Hierarchical { ranks_per_group: 4 });
    let comm = runtime
        .create_communicator(&members(8))
        .expect("eight nodes in two groups of four");
    assert_eq!(comm.state(), CommunicatorState::Active);

    // Six members cannot be shaped into groups of four, so the successor refuses.
    assert_eq!(
        runtime
            .change_membership(comm.id(), &members(6), ControlEpoch::from_raw(1))
            .expect_err("six does not divide into groups of four")
            .kind(),
        CollectiveErrorKind::TopologyExtentMismatch {
            product: 4,
            members: 6
        }
    );
    // The observable state after the refusal is the state before the attempt.
    let after = runtime.communicator(comm.id()).expect("still held");
    assert_eq!(after.state(), CommunicatorState::Active);
    assert_eq!(after.epoch(), comm.epoch());
    // And it still runs, which is the thing a retired communicator would not do.
    let values = vec![vec![1.0_f32; 2]; 8];
    runtime
        .execute(operation(
            &after,
            CollectiveKind::AllReduce,
            Some(ReductionOperator::Sum),
            None,
            &values,
        ))
        .expect("the group was never retired");

    // The second reachable refusal: an epoch that is not strictly newer. A delayed coordinator
    // cannot retire the communicator the current one just published.
    assert_eq!(
        runtime
            .change_membership(comm.id(), &members(4), comm.epoch())
            .expect_err("not strictly newer")
            .kind(),
        CollectiveErrorKind::StaleMembershipEpoch {
            current: comm.epoch().get(),
            offered: comm.epoch().get()
        }
    );
    assert_eq!(
        runtime.communicator(comm.id()).expect("still held").state(),
        CommunicatorState::Active
    );

    // A change that can be carried out still retires it, so the assertions above are a boundary.
    runtime
        .change_membership(comm.id(), &members(4), ControlEpoch::from_raw(1))
        .expect("four nodes in one group of four");
    assert_eq!(
        runtime.communicator(comm.id()).expect("still held").state(),
        CommunicatorState::Invalidated {
            superseded_by: ControlEpoch::from_raw(1)
        }
    );
}

#[test]
fn a_shared_runtime_is_used_from_several_threads_at_once() {
    // Written 2026-08-25 for the verifier's B-F5. `CollectiveRuntime` is published `Send + Sync`,
    // so concurrent use is the contract, and `grep thread::spawn src` reached only the socket
    // server in the integration scaffold: the runtime had **zero** concurrency coverage. The
    // structural half of that finding — `execute` cloned the communicator out of the mutex and then
    // ran every check against the detached copy while `change_membership` mutated the registry's —
    // is fixed by holding the registry lock for the whole operation; this test is the half that
    // runs.
    //
    // What it asserts is the linearization: every attempt ends either as a ticket over the group it
    // named, or as `CommunicatorInvalidated` naming the epoch that replaced it. There is no third
    // answer, and in particular no ticket is produced over a group that no longer exists. Once a
    // reader has been refused, it is refused on every later call: the retirement does not come
    // undone.
    //
    // Revised 2026-10-07: the race is built, not left to the scheduler. The first version started
    // the retiring thread beside four readers that made 64 calls each, and on a loaded machine all
    // 256 calls could finish before the retiring thread ran, so the assertion that the retirement
    // was seen failed although every answer was legal (one pass in twenty failed with 64 CPU-bound
    // processes added on a 32-thread host). Now the retiring thread waits until every reader has
    // made its first call, so each reader has certainly been served before the retirement, and a
    // reader keeps calling until it has been refused, so each reader is certainly still calling
    // when the retirement lands. The wait and the readers' loop end at one deadline, so a runtime
    // that never retires fails the test instead of hanging it.
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    const READERS: usize = 4;
    // The least a reader calls, so the volume of the first version is kept.
    const MIN_ATTEMPTS: u64 = 64;
    // Far above what the retirement needs even on a saturated host; only a runtime that never
    // retires, or a thread that never runs, waits it out.
    const PATIENCE: Duration = Duration::from_secs(30);

    // Counts a reader's first call as made when it is dropped, so a reader whose first call
    // panics still releases the retiring thread instead of leaving it waiting for the deadline.
    struct FirstCallMade<'a>(&'a AtomicUsize);
    impl Drop for FirstCallMade<'_> {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let runtime = Arc::new(runtime(TopologyPlan::Flat));
    let comm = runtime
        .create_communicator(&members(4))
        .expect("a group of four");
    let values = vec![vec![2.0_f32; 4]; 4];
    let succeeded = Arc::new(AtomicU64::new(0));
    let invalidated = Arc::new(AtomicU64::new(0));
    let attempted = Arc::new(AtomicU64::new(0));
    let first_calls = AtomicUsize::new(0);
    let first_calls = &first_calls;
    let deadline = Instant::now() + PATIENCE;

    std::thread::scope(|scope| {
        for _reader in 0..READERS {
            let runtime = Arc::clone(&runtime);
            let comm = comm.clone();
            let values = values.clone();
            let succeeded = Arc::clone(&succeeded);
            let invalidated = Arc::clone(&invalidated);
            let attempted = Arc::clone(&attempted);
            scope.spawn(move || {
                // One attempt; it answers whether the reader was refused.
                let call = |refused_before: bool| {
                    match runtime.execute(operation(
                        &comm,
                        CollectiveKind::AllReduce,
                        Some(ReductionOperator::Sum),
                        None,
                        &values,
                    )) {
                        Ok(ticket) => {
                            // A ticket is only ever issued over the group it was built for.
                            assert_eq!(ticket.communicator(), comm.id());
                            assert_eq!(ticket.epoch(), comm.epoch());
                            assert_eq!(ticket.participants(), 4);
                            assert!(
                                !refused_before,
                                "a ticket was issued after this reader had been refused"
                            );
                            succeeded.fetch_add(1, Ordering::Relaxed);
                            false
                        }
                        Err(refusal) => {
                            assert_eq!(
                                refusal.kind(),
                                CollectiveErrorKind::CommunicatorInvalidated { superseded_by: 1 },
                                "the only legal refusal here is the retirement"
                            );
                            invalidated.fetch_add(1, Ordering::Relaxed);
                            true
                        }
                    }
                };
                let mut refused = false;
                {
                    // Nothing retires the group until every reader is past this call.
                    let _made = FirstCallMade(first_calls);
                    refused = call(refused) || refused;
                }
                let mut attempts = 1_u64;
                while !(refused && attempts >= MIN_ATTEMPTS) && Instant::now() < deadline {
                    refused = call(refused) || refused;
                    attempts += 1;
                }
                attempted.fetch_add(attempts, Ordering::Relaxed);
                assert!(
                    refused,
                    "this reader was never refused, so it never raced the retirement"
                );
            });
        }
        let runtime = Arc::clone(&runtime);
        let retiring = comm.id();
        scope.spawn(move || {
            while first_calls.load(Ordering::SeqCst) < READERS && Instant::now() < deadline {
                std::thread::yield_now();
            }
            runtime
                .change_membership(retiring, &members(2), ControlEpoch::from_raw(1))
                .expect("a smaller group at a newer epoch");
        });
    });

    // Every attempt was answered one way or the other, and no reader stopped short of the volume
    // the first version made.
    assert_eq!(
        succeeded.load(Ordering::Relaxed) + invalidated.load(Ordering::Relaxed),
        attempted.load(Ordering::Relaxed)
    );
    assert!(attempted.load(Ordering::Relaxed) >= READERS as u64 * MIN_ATTEMPTS);
    // Each reader's first call came before the retirement, so the success branch above is not
    // dead; and the retirement landed while they were calling, so neither is the refusal branch.
    assert!(
        succeeded.load(Ordering::Relaxed) >= READERS as u64,
        "the readers were not all served before the retirement"
    );
    assert!(
        invalidated.load(Ordering::Relaxed) > 0,
        "the retirement never landed, so this test measured nothing"
    );
    // And after the join, the retired id refuses every time.
    assert_eq!(
        runtime
            .execute(operation(
                &comm,
                CollectiveKind::AllReduce,
                Some(ReductionOperator::Sum),
                None,
                &values,
            ))
            .expect_err("the group was retired")
            .kind(),
        CollectiveErrorKind::CommunicatorInvalidated { superseded_by: 1 }
    );
}

// ---- refusals that had no test -----------------------------------------------------------------

#[test]
fn a_malformed_shard_set_is_refused_by_name() {
    // Written 2026-08-25 for the verifier's B-F8 sweep: `ZeroShardExtent`, `EmptyShardSet`,
    // `EmptyShardRange`, `MalformedShardRange` and `ShardCoverageShort` were named by no test,
    // while their two neighbours `ShardGap` and `ShardOverlap` each had one.
    let (_runtime, comm) = communicator(4, TopologyPlan::Flat);
    assert_eq!(
        ShardSet::new(0, &[shard(0, 1, Some(0))], &comm)
            .expect_err("a region of no elements")
            .kind(),
        CollectiveErrorKind::ZeroShardExtent
    );
    assert_eq!(
        ShardSet::new(1024, &[], &comm)
            .expect_err("a region nobody holds")
            .kind(),
        CollectiveErrorKind::EmptyShardSet
    );
    assert_eq!(
        ShardSet::new(1024, &[shard(0, 0, Some(0))], &comm)
            .expect_err("a shard of no elements")
            .kind(),
        CollectiveErrorKind::EmptyShardRange { index: 0 }
    );
    assert_eq!(
        ShardSet::new(
            1024,
            &[shard(0, 512, Some(0)), shard(512, 4_096, Some(1))],
            &comm
        )
        .expect_err("a shard past the region's extent")
        .kind(),
        CollectiveErrorKind::MalformedShardRange { index: 1 }
    );
    assert_eq!(
        ShardSet::new(1024, &[shard(0, u64::MAX, Some(0))], &comm)
            .expect_err("an end that overflows")
            .kind(),
        CollectiveErrorKind::MalformedShardRange { index: 0 }
    );
    assert_eq!(
        ShardSet::new(1024, &[shard(0, 512, Some(0))], &comm)
            .expect_err("half the region is held by nobody")
            .kind(),
        CollectiveErrorKind::ShardCoverageShort {
            covered: 512,
            extent: 1024
        }
    );
    // And the complete cover is admitted, so the six refusals above are a boundary.
    ShardSet::new(
        1024,
        &[shard(0, 512, Some(0)), shard(512, 512, Some(1))],
        &comm,
    )
    .expect("two shards tile the region exactly");
}

#[test]
fn a_declared_bound_is_a_refusal_rather_than_a_truncation() {
    // Written 2026-08-25 for the B-F8 sweep: `MemberSetTooLarge`, `TooManyExperts`, `TooManyTokens`
    // and `DuplicateExpert` were named by no test, and each of them is the difference between a
    // refusal and a silent truncation of the thing being admitted.
    let tight = CollectiveLimits::new(2, 4_096, 2, 4).expect("small but legal");
    assert_eq!(
        MemberSet::new(&members(3), &tight)
            .expect_err("three nodes against a bound of two")
            .kind(),
        CollectiveErrorKind::MemberSetTooLarge {
            members: 3,
            limit: 2
        }
    );

    let four = vec![
        ExpertDescriptor::new(
            ExpertId::new(0),
            RankId::new(0),
            vec![1.0, 0.0, 0.0, 0.0],
            expert_ffn(0, FIXTURE_WIDTH, FIXTURE_HIDDEN),
        )
        .expect("equal widths"),
        ExpertDescriptor::new(
            ExpertId::new(1),
            RankId::new(0),
            vec![0.0, 1.0, 0.0, 0.0],
            expert_ffn(1, FIXTURE_WIDTH, FIXTURE_HIDDEN),
        )
        .expect("equal widths"),
        ExpertDescriptor::new(
            ExpertId::new(2),
            RankId::new(0),
            vec![0.0, 0.0, 1.0, 0.0],
            expert_ffn(2, FIXTURE_WIDTH, FIXTURE_HIDDEN),
        )
        .expect("equal widths"),
    ];
    assert_eq!(
        ExpertPlacement::new(&four, &tight)
            .expect_err("three experts against a bound of two")
            .kind(),
        CollectiveErrorKind::TooManyExperts {
            experts: 3,
            limit: 2
        }
    );

    // One expert listed twice would give it two router rows and two bodies.
    let repeated = vec![
        four.first().expect("built").clone(),
        four.first().expect("built").clone(),
    ];
    assert_eq!(
        ExpertPlacement::new(&repeated, &limits())
            .expect_err("expert zero twice")
            .kind(),
        CollectiveErrorKind::DuplicateExpert { expert: 0 }
    );

    let region = MoeRegion::new(
        routing_spec(
            1,
            ExpertCapacityPolicy::Unbounded,
            Some(ExpertOverflowPolicy::Drop),
            Some(DeterministicTieBreak::LowestIndex),
            &[],
        ),
        placement(),
        CollectiveLimits::new(64, 4_096, 256, 4).expect("four tokens"),
    )
    .expect("a complete spec");
    assert_eq!(
        region
            .execute(&router_tokens(), &member_set(2), RankId::new(0))
            .expect_err("eight tokens against a bound of four")
            .kind(),
        CollectiveErrorKind::TooManyTokens {
            tokens: 8,
            limit: 4
        }
    );
}

#[test]
fn a_router_that_cannot_produce_a_weight_is_refused_rather_than_zeroed() {
    // Written 2026-08-25 for the B-F8 sweep: `NonFiniteScore`, `NonFiniteExpertOutput` and
    // `NonFiniteRegionOutput` were named by no test. Each of them is a place where a token would
    // otherwise leave the region with a plausible-looking number.
    //
    // `RouterNormalizationDegenerate` and `NonFiniteRouterWeight` are deliberately **not** here:
    // the softmax subtracts the highest score before exponentiating, so the largest term is
    // `exp(0) = 1` and the denominator is at least one and finite for any selection this build can
    // admit. They are unreachable rather than untested, and `evidence/TF-P02-026/unit-tests.md`
    // lists them with that reason.
    let region = MoeRegion::new(
        routing_spec(
            1,
            ExpertCapacityPolicy::Unbounded,
            Some(ExpertOverflowPolicy::Drop),
            Some(DeterministicTieBreak::LowestIndex),
            &[],
        ),
        placement(),
        limits(),
    )
    .expect("a complete spec");

    // A score that is not a number: the router row is a unit vector, so an infinite feature reaches
    // the dot product intact.
    let infinite = vec![RouterToken::new(0, vec![f32::INFINITY, 1.0, 2.0, 3.0]).expect("nonempty")];
    assert_eq!(
        region
            .execute(&infinite, &member_set(2), RankId::new(0))
            .expect_err("an infinite score")
            .kind(),
        CollectiveErrorKind::NonFiniteScore {
            token: 0,
            expert: 0
        }
    );

    // A region output that is not a number, from weights that are finite one at a time and overflow
    // when they are multiplied and summed.
    let overflowing = vec![
        ExpertDescriptor::new(
            ExpertId::new(0),
            RankId::new(0),
            vec![1.0, 0.0, 0.0, 0.0],
            ExpertFeedForward::new(
                FIXTURE_WIDTH,
                FIXTURE_HIDDEN,
                vec![f32::MAX; FIXTURE_WIDTH * FIXTURE_HIDDEN],
                vec![f32::MAX; FIXTURE_WIDTH * FIXTURE_HIDDEN],
                vec![f32::MAX; FIXTURE_WIDTH * FIXTURE_HIDDEN],
                &gated_silu_activation_id().expect("registered"),
                &limits(),
            )
            .expect("finite weights, one at a time"),
        )
        .expect("equal widths"),
    ];
    let blowing_up = MoeRegion::new(
        routing_spec(
            1,
            ExpertCapacityPolicy::Unbounded,
            Some(ExpertOverflowPolicy::Drop),
            Some(DeterministicTieBreak::LowestIndex),
            &[],
        ),
        ExpertPlacement::new(&overflowing, &limits()).expect("one expert"),
        limits(),
    )
    .expect("a complete spec");
    let refusal = blowing_up
        .execute(
            &[RouterToken::new(0, vec![1.0, 2.0, 3.0, 4.0]).expect("nonempty")],
            &member_set(1),
            RankId::new(0),
        )
        .expect_err("the accumulator left the finite range");
    assert!(
        matches!(
            refusal.kind(),
            CollectiveErrorKind::NonFiniteExpertOutput { .. }
                | CollectiveErrorKind::NonFiniteRegionOutput { .. }
        ),
        "unexpected refusal: {:?}",
        refusal.kind()
    );
}

#[test]
fn a_malformed_region_name_and_an_unknown_communicator_are_refused_by_name() {
    // Written 2026-08-25 for the B-F8 sweep.
    for text in ["", "Embedding", "vision encoder", "moe_region"] {
        assert_eq!(
            RegionName::new(text)
                .expect_err("outside the canonical charset")
                .kind(),
            CollectiveErrorKind::MalformedRegionName,
            "{text:?} was admitted"
        );
    }
    RegionName::new("vision-encoder-2").expect("lowercase, digits and hyphens");

    let (runtime, _comm) = communicator(4, TopologyPlan::Flat);
    assert_eq!(
        runtime
            .communicator(tenta_ir::identity::CommunicatorId::new(99))
            .expect_err("no such communicator")
            .kind(),
        CollectiveErrorKind::UnknownCommunicator { communicator: 99 }
    );
}

#[test]
fn a_degenerate_capacity_or_grouping_is_refused_at_admission() {
    // Written 2026-08-25 for the B-F8 sweep: `ZeroCapacityDenominator` and
    // `ExpertGroupsDoNotDivide` were named by no test, and both are "unknown is an error, never a
    // default" cases the card names at line 71.
    assert_eq!(
        MoeRegion::new(
            routing_spec(
                1,
                ExpertCapacityPolicy::Factor {
                    numerator: 1,
                    denominator: 0
                },
                Some(ExpertOverflowPolicy::Drop),
                Some(DeterministicTieBreak::LowestIndex),
                &[],
            ),
            placement(),
            limits(),
        )
        .expect_err("a capacity divided by nothing")
        .kind(),
        CollectiveErrorKind::ZeroCapacityDenominator
    );

    let mut spec = routing_spec(
        1,
        ExpertCapacityPolicy::Unbounded,
        Some(ExpertOverflowPolicy::Drop),
        Some(DeterministicTieBreak::LowestIndex),
        &[],
    );
    // Three groups do not divide four routable experts.
    spec.selection = ExpertSelectionSpec::new(1, Some(3)).expect("nonzero top-k");
    assert_eq!(
        MoeRegion::new(spec, placement(), limits())
            .expect_err("three groups over four experts")
            .kind(),
        CollectiveErrorKind::ExpertGroupsDoNotDivide {
            experts: 4,
            groups: 3
        }
    );
}

#[test]
fn a_shape_of_no_elements_and_an_indivisible_one_are_refused() {
    // Written 2026-08-25 for the B-F8 sweep: `ZeroElementCount` and `ElementCountNotDivisible`.
    assert_eq!(
        CollectiveShape::new(0, ElementKind::F32)
            .expect_err("a collective over nothing")
            .kind(),
        CollectiveErrorKind::ZeroElementCount
    );
    // A reduce-scatter hands each rank an equal slice, so an element count the membership does not
    // divide is a refusal rather than a rank holding one element more than its neighbour.
    let (runtime, comm) = communicator(4, TopologyPlan::Flat);
    let values = vec![vec![1.0_f32; 6]; 4];
    assert_eq!(
        runtime
            .execute(operation(
                &comm,
                CollectiveKind::ReduceScatter,
                Some(ReductionOperator::Sum),
                None,
                &values,
            ))
            .expect_err("six elements over four ranks")
            .kind(),
        CollectiveErrorKind::ElementCountNotDivisible {
            elements: 6,
            members: 4
        }
    );
}

// ---- the rank tree (ADR-0049 decision 4) -----------------------------------------------------

/// The balanced rank tree over `values`, split at the upper middle: what a rank-tree topology's
/// fold must produce, written independently of `tree_fold`.
fn balanced_tree(values: &[f32]) -> f32 {
    match values {
        [] => 0.0,
        [only] => *only,
        _ => {
            let (low, high) = values.split_at(values.len().div_ceil(2));
            balanced_tree(low) + balanced_tree(high)
        }
    }
}

/// A value over `2^-10 .. 2^10` of either sign from `seed`, so a sum's order shows in its bits.
fn spread(seed: &mut u64) -> f32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    let exponent = (*seed % 21) as i32 - 10;
    let mantissa = 1.0 + ((*seed >> 8) % 1_000_000) as f32 / 1_000_000.0;
    let sign = if (*seed >> 40).is_multiple_of(2) {
        1.0
    } else {
        -1.0
    };
    sign * mantissa * 2.0_f32.powi(exponent)
}

/// **A rank-tree topology folds as the balanced tree** for every flat group up to 64 members, and
/// a sequential one keeps its left fold: the shapes `(p0 + p1) + p2` and `(p0 + p1) + (p2 + p3)`
/// written out, then the all-reduce executed through `execute_schedule` bit for bit against an
/// independent tree. Mutation caught: the tree split at the lower middle, or a level's leader
/// folded first into its upper half.
#[test]
fn a_rank_tree_topology_folds_as_the_balanced_tree() {
    let set = MemberSet::new(&members(4), &limits()).expect("four nodes");
    let width = [GroupWidth::new(4).expect("nonzero")];
    let tree = Topology::rank_tree(&width, &set).expect("a tree of four");
    assert_eq!(tree.fold(), LevelFold::RankTree);
    assert_eq!(
        tree.fold_order().expect("built"),
        vec![
            (RankId::new(0), RankId::new(1)),
            (RankId::new(2), RankId::new(3)),
            (RankId::new(0), RankId::new(2)),
        ]
    );
    let sequential = Topology::new(&width, &set).expect("a fold of four");
    assert_eq!(sequential.fold(), LevelFold::Sequential);
    assert_eq!(
        sequential.fold_order().expect("built"),
        vec![
            (RankId::new(0), RankId::new(1)),
            (RankId::new(0), RankId::new(2)),
            (RankId::new(0), RankId::new(3)),
        ]
    );
    let five = MemberSet::new(&members(5), &limits()).expect("five nodes");
    assert_eq!(
        Topology::rank_tree(&[GroupWidth::new(5).expect("nonzero")], &five)
            .expect("a tree of five")
            .fold_order()
            .expect("built"),
        // ((p0 + p1) + p2) + (p3 + p4)
        vec![
            (RankId::new(0), RankId::new(1)),
            (RankId::new(0), RankId::new(2)),
            (RankId::new(3), RankId::new(4)),
            (RankId::new(0), RankId::new(3)),
        ]
    );

    let limits = CollectiveLimits::new(64, 4_096, 256, 4_096).expect("bounds");
    let mut seed = 0x5eed_u64;
    for count in 1..=64_u64 {
        let set = MemberSet::new(&members(count), &limits).expect("distinct nodes");
        let topology =
            Topology::rank_tree(&[GroupWidth::new(count as u32).expect("nonzero")], &set)
                .expect("a flat tree");
        let group = Communicator::new(
            tenta_ir::identity::CommunicatorId::new(7),
            set,
            topology,
            ControlEpoch::initial(),
        )
        .expect("a communicator");
        let values: Vec<Vec<f32>> = (0..count)
            .map(|_| (0..5).map(|_| spread(&mut seed)).collect())
            .collect();
        let op = operation(
            &group,
            CollectiveKind::AllReduce,
            Some(ReductionOperator::Sum),
            None,
            &values,
        );
        let schedule = ReductionSchedule::canonical(
            &group,
            CollectiveKind::AllReduce,
            Some(ReductionOperator::Sum),
            None,
            op.shape(),
        )
        .expect("a schedule");
        let outputs = execute_schedule(&group, &gate(), &limits, &schedule, &op).expect("runs");
        for element in 0..5 {
            let column: Vec<f32> = values.iter().map(|row| row[element]).collect();
            let expected = balanced_tree(&column).to_bits();
            for output in outputs.values() {
                assert_eq!(
                    output.as_f32().expect("f32")[element].to_bits(),
                    expected,
                    "{count} members, element {element}"
                );
            }
        }
    }
}

/// **The rank tree is a different order, and the hash says so; the sequential hash did not
/// move.** A sequential topology's body is the one this crate hashed before the rank tree existed
/// (reconstructed here field by field), and a rank-tree topology of the same widths hashes apart.
/// A hierarchical rank tree is island trees, then a tree over the island leaders.
#[test]
fn a_rank_tree_topology_hashes_apart_and_leaves_the_sequential_body_unchanged() {
    use tenta_security::CanonicalWriter;
    let set = MemberSet::new(&members(8), &limits()).expect("eight nodes");
    let widths = [
        GroupWidth::new(4).expect("nonzero"),
        GroupWidth::new(2).expect("nonzero"),
    ];
    let sequential = Topology::new(&widths, &set).expect("4 x 2");
    let tree = Topology::rank_tree(&widths, &set).expect("4 x 2 tree");
    let mut writer = CanonicalWriter::new();
    writer.text("topology");
    writer.u32(8);
    writer.list(2);
    writer.u32(4);
    writer.u32(2);
    let before = writer
        .hash(domain(crate::canonical::TOPOLOGY_SCHEMA).expect("domain"))
        .expect("hash");
    assert!(
        sequential
            .content_hash()
            .expect("hash")
            .try_equals(&before)
            .expect("one domain")
    );
    assert!(
        !tree
            .content_hash()
            .expect("hash")
            .try_equals(&before)
            .expect("one domain")
    );
    // two islands of four: each island's tree, then the leaders 0 and 4
    assert_eq!(
        tree.fold_order().expect("built"),
        vec![
            (RankId::new(0), RankId::new(1)),
            (RankId::new(2), RankId::new(3)),
            (RankId::new(0), RankId::new(2)),
            (RankId::new(4), RankId::new(5)),
            (RankId::new(6), RankId::new(7)),
            (RankId::new(4), RankId::new(6)),
            (RankId::new(0), RankId::new(4)),
        ]
    );
    assert_eq!(tree.fold_root().expect("nonempty"), RankId::new(0));
}
