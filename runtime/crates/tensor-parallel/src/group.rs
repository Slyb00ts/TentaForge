// =============================================================================
// File: group.rs
// Description: The device-agnostic tensor-group runtime (ADR-0049 decisions 4, 5 and 8): who the
//              group is (membership, rank, epoch, fencing — the collectives crate's
//              `Communicator` over a rank-tree topology), what its exchange carries (the ABI 22
//              plan's `tensor-parallel-exchange` role), and one rank's all-reduce, whose every sum
//              is the collectives crate's canonical schedule executed by its own engine.
// Example: let sum = RankExchange::new(&group, rank, link, gate)?.all_reduce(&p, OneShot, scope)?;
// =============================================================================

//! **One order of summation, owned by the collectives crate.** A tensor group is a
//! [`Communicator`] whose topology folds by [`LevelFold::RankTree`]: flat inside one fast-link
//! island (`(p0 + p1) + (p2 + p3)`), island trees then a tree over the island leaders across
//! islands. A rank never adds partials itself: it gathers the decoded contributions the exchange
//! brought it and hands them to [`execute_schedule`] with the group's canonical
//! [`ReductionSchedule`], so the schedule's content hash, its binding to this membership and
//! epoch, the fencing check, the missing-member refusal and the fold order are all that crate's.
//!
//! **Either algorithm, the same bits.** One-shot: every rank posts its whole partial to every
//! peer and reduces all `N`. Two-shot: rank `s` reduces slice `s` of every rank's partial
//! (reduce-scatter) and posts its sum to every peer (all-gather). Both reduce each element by the
//! same schedule over the same decoded values, so a pass may change algorithm without moving a
//! bit. The E4M3 exchange codes per block of 16 features and two-shot slices are cut on those
//! blocks, so a slice carries whole blocks with their own scales.
//!
//! **A failure breaks the whole meeting.** Any refusal a rank meets inside an exchange — a foreign
//! or stale message, a fenced epoch, a missing contribution, a transport that gave up — breaks the
//! group's meeting through the transport, which releases every rank waiting on it with
//! [`TensorParallelError::GroupBroken`]: no rank is left waiting on a signal nobody will raise
//! (ADR-0049 decision 8). Fencing the model is its owner's step; this layer reports.

use crate::error::{TensorParallelError, TensorParallelResult};
use crate::exchange::two_shot_slices;
use crate::partition::{E4M3_BLOCK, ExchangeAlgorithm, MAX_TENSOR_RANKS, e4m3_decode, e4m3_encode};
use std::ops::Range;
use tenta_collectives::{
    CollectiveBuffer, CollectiveEndpoint, CollectiveKind, CollectiveLimits, CollectiveOp,
    CollectiveShape, CollectiveTarget, Communicator, CommunicatorBinding, ContributionSet,
    ElementKind, GroupWidth, LevelFold, MemberSet, RankId, ReductionOperator, ReductionSchedule,
    Topology, execute_schedule,
};
use tenta_core_types::encoding_code::{PLAN_FP8_E4M3, PRECISION_NATIVE};
use tenta_device::plugin::repr::{PrecisionRoleRepr, precision_role};
use tenta_ir::identity::CommunicatorId;
use tenta_transport::plane::{ControlEpoch, ControlGate, TransportNodeId};

/// `f32` as a precision-plan format: fixed code 0 (ADR-0050).
const PLAN_F32_CODE: u32 = 0;

/// **The format partials cross between the devices of a group in** (ADR-0049 decision 5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExchangePrecision {
    /// Exact: the partial's own single-precision values.
    F32,
    /// `e4m3-block16`: E4M3 codes under one `max|x|/448` scale per 16 features of a token, which
    /// every device decodes for every device's contribution, its own included. Lossy; each group
    /// size is its own quality profile under ADR-0016's rule before it may be a default.
    E4m3Block16,
}

impl ExchangePrecision {
    /// The precision's name on the startup line (`exchange_precision=`).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::E4m3Block16 => "e4m3-block16",
        }
    }
}

/// **What the precision plan's `tensor-parallel-exchange` row asks of this group**: its precision,
/// the scopes it covers (`precision_role::EXCHANGE_*` bits), and the ABI reason it answers with
/// (`PrecisionRoleRepr::REASON_*`: honoured, or why it fell back to the exact exchange).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExchangePlan {
    precision: ExchangePrecision,
    scopes: u64,
    reason: u32,
}

impl ExchangePlan {
    /// The exact exchange over every scope: what a group runs when the plan names no exchange row.
    pub const EXACT: Self = Self {
        precision: ExchangePrecision::F32,
        scopes: precision_role::EXCHANGE_SCOPES,
        reason: PrecisionRoleRepr::REASON_HONOURED,
    };

    /// The exact exchange, answered with `reason`.
    const fn exact_because(reason: u32) -> Self {
        Self {
            precision: ExchangePrecision::F32,
            scopes: precision_role::EXCHANGE_SCOPES,
            reason,
        }
    }

    /// **Reads one `tensor-parallel-exchange` row of an ABI 22 compute-precision plan** for a
    /// group of `ranks` (ADR-0050): `F32` (fixed code 0) or `NATIVE` is exact; FP8 E4M3 with
    /// `parameters[2]` of 0 or 16 features a scale is `e4m3-block16`. `parameters[0]` is the scope
    /// bits (zero for every scope), `parameters[1]` the participants (zero for any number), and
    /// `parameters[3]` must be zero.
    ///
    /// A group of one device exchanges nothing, so it is always exact
    /// (`REASON_SINGLE_DEVICE`). A **preferred** row whose encoding this exchange does not run
    /// falls back to the exact exchange (`REASON_NOT_COMPUTED`); a **required** one is refused.
    ///
    /// # Errors
    ///
    /// Refused, by name, for another role, a requirement that is neither preferred nor required, a
    /// scope bit version 1 does not define, a participant count that is not this group's, a
    /// parameter the role gives no meaning, an exact row naming features, or a required encoding
    /// this exchange does not run.
    pub fn from_plan_role(entry: &PrecisionRoleRepr, ranks: usize) -> TensorParallelResult<Self> {
        let refuse = |reason: String| Err(TensorParallelError::ExchangePrecision { reason });
        if entry.role != precision_role::TENSOR_PARALLEL_EXCHANGE {
            return refuse(format!(
                "role {} is not tensor-parallel-exchange ({})",
                entry.role,
                precision_role::TENSOR_PARALLEL_EXCHANGE
            ));
        }
        let required = match entry.requirement {
            PrecisionRoleRepr::PREFERRED => false,
            PrecisionRoleRepr::REQUIRED => true,
            other => {
                return refuse(format!(
                    "requirement {other} is neither preferred nor required"
                ));
            }
        };
        let [scopes, participants, features, rest] = entry.parameters;
        if rest != 0 {
            return refuse(format!(
                "parameters[3] is {rest}; the role gives it no meaning"
            ));
        }
        if scopes & !precision_role::EXCHANGE_SCOPES != 0 {
            return refuse(format!("scope bits {scopes:#x} past version 1's"));
        }
        let scopes = if scopes == 0 {
            precision_role::EXCHANGE_SCOPES
        } else {
            scopes
        };
        if participants != 0 && u64::try_from(ranks).ok() != Some(participants) {
            return refuse(format!(
                "the row is for {participants} participants and the group has {ranks}"
            ));
        }
        let precision = match entry.encoding {
            PLAN_F32_CODE | PRECISION_NATIVE if features == 0 => ExchangePrecision::F32,
            PLAN_F32_CODE | PRECISION_NATIVE => {
                return refuse(format!(
                    "an exact exchange takes no features a scale, and the row names {features}"
                ));
            }
            PLAN_FP8_E4M3 if matches!(features, 0 | precision_role::E4M3_BLOCK16_FEATURES) => {
                ExchangePrecision::E4m3Block16
            }
            other if required => {
                return refuse(format!(
                    "encoding {other} with {features} features a scale is required and this \
                     exchange runs f32 or e4m3 at 16"
                ));
            }
            _ => {
                return Ok(Self::exact_because(PrecisionRoleRepr::REASON_NOT_COMPUTED));
            }
        };
        if ranks < 2 {
            return Ok(Self::exact_because(PrecisionRoleRepr::REASON_SINGLE_DEVICE));
        }
        Ok(Self {
            precision,
            scopes,
            reason: PrecisionRoleRepr::REASON_HONOURED,
        })
    }

    #[must_use]
    pub const fn precision(&self) -> ExchangePrecision {
        self.precision
    }

    #[must_use]
    pub const fn scopes(&self) -> u64 {
        self.scopes
    }

    /// The ABI reason this plan answers its row with.
    #[must_use]
    pub const fn reason(&self) -> u32 {
        self.reason
    }

    /// **The precision one exchange of `scope` runs in**: the plan's, when its scopes cover the
    /// call's, the exact exchange otherwise (a verify-only `e4m3-block16` plan leaves a decode
    /// step's all-reduce exact).
    #[must_use]
    pub const fn precision_for(&self, scope: ExchangeScope) -> ExchangePrecision {
        if self.scopes & scope.bit() != 0 {
            self.precision
        } else {
            ExchangePrecision::F32
        }
    }
}

/// **What an all-reduce is for**, one scope bit of the plan's `tensor-parallel-exchange` row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExchangeScope {
    /// A verify pass's partials.
    VerifyPartials,
    /// A decode step's partials.
    StepPartials,
    /// A prompt pass's partials.
    PromptPartials,
    /// Activation gathers.
    ActivationGathers,
}

impl ExchangeScope {
    /// The scope's bit in the plan row's `parameters[0]`.
    #[must_use]
    pub const fn bit(self) -> u64 {
        match self {
            Self::VerifyPartials => precision_role::EXCHANGE_VERIFY_PARTIALS,
            Self::StepPartials => precision_role::EXCHANGE_STEP_PARTIALS,
            Self::PromptPartials => precision_role::EXCHANGE_PROMPT_PARTIALS,
            Self::ActivationGathers => precision_role::EXCHANGE_ACTIVATION_GATHERS,
        }
    }
}

/// **One tensor-parallel group**: an active collectives communicator over a rank-tree topology,
/// the bounds its collectives run under, and the exchange plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorGroup {
    communicator: Communicator,
    limits: CollectiveLimits,
    exchange: ExchangePlan,
}

impl TensorGroup {
    /// Builds a group over `members` in rank order at a membership epoch.
    ///
    /// `islands` are the topology's level widths innermost first (`[8, 4]`: four islands of
    /// eight); empty is one island of every member. Every level folds by the rank tree.
    ///
    /// # Errors
    ///
    /// Refused for a group outside `1..=MAX_TENSOR_RANKS`, and for everything the collectives
    /// crate refuses of a membership or topology: a repeated node, mixed identities, widths that
    /// do not multiply to the member count.
    pub fn new(
        id: CommunicatorId,
        members: &[CollectiveEndpoint],
        islands: &[GroupWidth],
        epoch: ControlEpoch,
        exchange: ExchangePlan,
        limits: CollectiveLimits,
    ) -> TensorParallelResult<Self> {
        let ranks = members.len();
        if !(1..=MAX_TENSOR_RANKS).contains(&ranks) {
            return Err(TensorParallelError::GroupSize {
                ranks,
                limit: MAX_TENSOR_RANKS,
            });
        }
        let set = MemberSet::new(members, &limits)?;
        let flat;
        let levels = if islands.is_empty() {
            flat = [GroupWidth::new(set.len())?];
            &flat[..]
        } else {
            islands
        };
        let topology = Topology::rank_tree(levels, &set)?;
        let communicator = Communicator::new(id, set, topology, epoch)?;
        // a group of one exchanges nothing: its plan is the exact one, whatever was asked
        let exchange = if ranks < 2 && exchange.precision != ExchangePrecision::F32 {
            ExchangePlan::exact_because(PrecisionRoleRepr::REASON_SINGLE_DEVICE)
        } else {
            exchange
        };
        Ok(Self {
            communicator,
            limits,
            exchange,
        })
    }

    /// Ranks in the group.
    #[must_use]
    pub fn ranks(&self) -> usize {
        self.communicator.members().len() as usize
    }

    #[must_use]
    pub const fn communicator(&self) -> &Communicator {
        &self.communicator
    }

    #[must_use]
    pub const fn epoch(&self) -> ControlEpoch {
        self.communicator.epoch()
    }

    #[must_use]
    pub const fn exchange(&self) -> ExchangePlan {
        self.exchange
    }

    #[must_use]
    pub const fn limits(&self) -> &CollectiveLimits {
        &self.limits
    }

    /// The binding every exchange message of this group carries and every receiver compares.
    #[must_use]
    pub const fn binding(&self) -> &CommunicatorBinding {
        self.communicator.binding()
    }

    /// The rank of a node, refusing a node that is not a member.
    ///
    /// # Errors
    ///
    /// The collectives crate's `UnknownMember`.
    pub fn rank_of(&self, node: TransportNodeId) -> TensorParallelResult<RankId> {
        Ok(self.communicator.rank_of(node)?)
    }

    /// **The canonical all-reduce schedule of `elements` single-precision values** this group
    /// sums by: the rank tree's folds, then every rank published. A pure function of membership,
    /// topology, epoch and shape, content-hashed by the collectives crate.
    ///
    /// # Errors
    ///
    /// A retired communicator, or a shape the collectives crate refuses (zero elements).
    pub fn schedule(&self, elements: usize) -> TensorParallelResult<ReductionSchedule> {
        Ok(ReductionSchedule::canonical(
            &self.communicator,
            CollectiveKind::AllReduce,
            Some(ReductionOperator::Sum),
            None,
            shape(elements)?,
        )?)
    }

    /// **Retires this group for a membership change and returns its successor** at a strictly
    /// newer epoch. The successor is built before this group is retired, so a refusal leaves this
    /// group as it was; afterwards every message of the old epoch is refused by the new group's
    /// ranks, and every exchange of the old group by the collectives crate.
    ///
    /// # Errors
    ///
    /// A group already retired, as [`TensorGroup::new`], or an epoch that is not newer.
    pub fn succeed(
        &mut self,
        id: CommunicatorId,
        members: &[CollectiveEndpoint],
        islands: &[GroupWidth],
        epoch: ControlEpoch,
    ) -> TensorParallelResult<Self> {
        self.communicator.check_active()?;
        let successor = Self::new(id, members, islands, epoch, self.exchange, self.limits)?;
        self.communicator.invalidate(epoch)?;
        Ok(successor)
    }

    /// **The group's startup line** (ADR-0049 section 6.6, the group's half): ranks, islands, sum
    /// rule, exchange precision and the hardware label. `verified` only for what the pair has
    /// measured: at most two devices in one island with the exact exchange. More devices, a group
    /// across islands, or an E4M3 exchange are `unverified` (decision 1): this crate's encoder is
    /// the pair's S19 kernel arithmetic, measured equal on the card in slice S24-9, but no group
    /// runs this crate's exchange on a device, and each group size's lossy profile is its own.
    #[must_use]
    pub fn startup_line(&self) -> String {
        let islands: Vec<String> = self
            .communicator
            .topology()
            .levels()
            .iter()
            .map(|level| level.get().to_string())
            .collect();
        let sum = match self.communicator.topology().fold() {
            LevelFold::RankTree => "rank-tree",
            LevelFold::Sequential => "sequential",
        };
        format!(
            "tensor group ranks={} levels={} sum={sum} exchange_precision={} epoch={} hardware={}",
            self.ranks(),
            islands.join("x"),
            self.exchange.precision.name(),
            self.epoch().get(),
            if self.ranks() <= 2
                && self.communicator.topology().levels().len() == 1
                && self.exchange.precision == ExchangePrecision::F32
            {
                "verified"
            } else {
                "unverified"
            },
        )
    }
}

/// A single-precision collective shape of `elements`.
fn shape(elements: usize) -> TensorParallelResult<CollectiveShape> {
    let elements = u64::try_from(elements).map_err(|_| TensorParallelError::Overflow {
        what: "an exchange width",
    })?;
    Ok(CollectiveShape::new(elements, ElementKind::F32)?)
}

/// **Which leg of an exchange a message is.**
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExchangePhase {
    /// One-shot: a sender's whole partial.
    Partial,
    /// Two-shot reduce-scatter: a sender's slice owned by the receiver.
    Slice,
    /// Two-shot all-gather: the owner's reduced slice.
    Gathered,
}

/// **What a message carries**: single-precision values, or E4M3 codes with one scale a block of
/// 16 features.
#[derive(Clone, Debug, PartialEq)]
pub enum ExchangePayload {
    F32(Vec<f32>),
    E4m3 { codes: Vec<u8>, scales: Vec<f32> },
}

impl ExchangePayload {
    /// The single-precision values of a payload of `length` elements in `precision`, refusing one
    /// of another length, of another precision (ranks that disagree about an exchange's scope
    /// would otherwise sum different values), or whose scales do not cover its codes in whole
    /// blocks.
    fn decode(
        &self,
        length: usize,
        precision: ExchangePrecision,
    ) -> TensorParallelResult<Vec<f32>> {
        match (self, precision) {
            (Self::F32(values), ExchangePrecision::F32) if values.len() == length => {
                Ok(values.clone())
            }
            (Self::E4m3 { codes, scales }, ExchangePrecision::E4m3Block16)
                if codes.len() == length && scales.len() == length.div_ceil(E4M3_BLOCK) =>
            {
                Ok(e4m3_decode(codes, scales))
            }
            _ => Err(TensorParallelError::ForeignMessage {
                reason: format!(
                    "a payload that is not {length} elements of {}",
                    precision.name()
                ),
            }),
        }
    }

    /// The payload of elements `range` of this one, which must start and end on whole blocks of
    /// codes (or at the payload's end).
    fn slice(&self, range: &Range<usize>) -> TensorParallelResult<Self> {
        let outside = || TensorParallelError::ForeignMessage {
            reason: format!("a slice {range:?} outside its payload"),
        };
        match self {
            Self::F32(values) => Ok(Self::F32(
                values.get(range.clone()).ok_or_else(outside)?.to_vec(),
            )),
            Self::E4m3 { codes, scales } => {
                if !range.start.is_multiple_of(E4M3_BLOCK) {
                    return Err(outside());
                }
                let blocks = range.start / E4M3_BLOCK..range.end.div_ceil(E4M3_BLOCK);
                Ok(Self::E4m3 {
                    codes: codes.get(range.clone()).ok_or_else(outside)?.to_vec(),
                    scales: scales.get(blocks).ok_or_else(outside)?.to_vec(),
                })
            }
        }
    }
}

/// **One message between two ranks of one exchange.** It names its group by the communicator
/// binding (membership hash, topology hash, epoch), so a message of another group or of a retired
/// epoch is refused by comparison, never accepted by position.
#[derive(Clone, Debug, PartialEq)]
pub struct ExchangeMessage {
    pub binding: CommunicatorBinding,
    pub exchange: u64,
    /// The whole exchange's elements as the sender sees it: ranks that disagree about it would
    /// cut different slices, so the first message a rank takes refuses the disagreement.
    pub width: u64,
    pub phase: ExchangePhase,
    pub from: RankId,
    pub to: RankId,
    pub payload: ExchangePayload,
}

/// **How partials move between the ranks of a group.** Device-agnostic: an in-process emulation
/// ([`crate::emulation`]), a device's peer-mapped slots and signals, host-staged slots for a pair
/// whose mapping is refused, or a network transport each implement it.
pub trait ExchangeTransport {
    /// Delivers `message` to its receiver's slot `(from, exchange, phase)`.
    ///
    /// # Errors
    ///
    /// A broken meeting, a receiver outside the group, or a slot already holding a message.
    fn post(&self, message: ExchangeMessage) -> TensorParallelResult<()>;

    /// Waits for the message `from` posted to `at` for `exchange` and `phase`, and takes it.
    ///
    /// # Errors
    ///
    /// [`TensorParallelError::GroupBroken`] when the meeting is broken while waiting, or when the
    /// transport gives up waiting (which breaks it).
    fn take(
        &self,
        at: RankId,
        from: RankId,
        exchange: u64,
        phase: ExchangePhase,
    ) -> TensorParallelResult<ExchangeMessage>;

    /// Breaks the group's meeting: every rank waiting now or later is released with
    /// [`TensorParallelError::GroupBroken`] naming `by`. The first break's cause is kept.
    fn break_up(&self, by: RankId, cause: &str);
}

/// **One rank's view of its group's exchanges**: the group, its own rank, its transport, and its
/// node's control gate (the fencing view). Exchanges are numbered in the order this rank runs
/// them; every rank of a group runs the same exchanges in the same order.
pub struct RankExchange<'g, T: ExchangeTransport> {
    group: &'g TensorGroup,
    rank: RankId,
    transport: T,
    gate: ControlGate,
    next_exchange: u64,
}

impl<'g, T: ExchangeTransport> RankExchange<'g, T> {
    /// Binds rank `rank` of `group` to its transport and its node's gate.
    ///
    /// # Errors
    ///
    /// A rank outside the group, or a gate that speaks for another node than the rank's member.
    pub fn new(
        group: &'g TensorGroup,
        rank: RankId,
        transport: T,
        gate: ControlGate,
    ) -> TensorParallelResult<Self> {
        let endpoint = group.communicator.members().endpoint_at(rank)?;
        if endpoint.node() != gate.local_node() {
            return Err(TensorParallelError::Topology {
                reason: format!(
                    "rank {} is node {} and its gate speaks for node {}",
                    rank.get(),
                    endpoint.node().get(),
                    gate.local_node().get()
                ),
            });
        }
        Ok(Self {
            group,
            rank,
            transport,
            gate,
            next_exchange: 0,
        })
    }

    #[must_use]
    pub const fn rank(&self) -> RankId {
        self.rank
    }

    /// The gate this rank reads fencing from, for its owner to apply control decisions to.
    pub const fn gate_mut(&mut self) -> &mut ControlGate {
        &mut self.gate
    }

    /// The transport, for a test or an owner that must break the meeting itself.
    #[must_use]
    pub const fn transport(&self) -> &T {
        &self.transport
    }

    /// **One all-reduce of this rank's `partial`**: every rank of the group calls it with its own
    /// partial of one length and the same `scope`, and every rank answers the rank-tree sum, bit
    /// for bit the same on every rank and for either algorithm. The exchange is compressed only
    /// when the plan's scopes cover `scope` ([`ExchangePlan::precision_for`]). The caller adds its
    /// residual (`y = residual + tree`).
    ///
    /// # Errors
    ///
    /// Any refusal inside the exchange, after the meeting has been broken for every rank; or
    /// [`TensorParallelError::GroupBroken`] when another rank broke it.
    pub fn all_reduce(
        &mut self,
        partial: &[f32],
        algorithm: ExchangeAlgorithm,
        scope: ExchangeScope,
    ) -> TensorParallelResult<Vec<f32>> {
        let precision = self.group.exchange.precision_for(scope);
        let exchange = self.next_exchange;
        self.next_exchange = exchange.saturating_add(1);
        let answer = if partial.is_empty() {
            Err(TensorParallelError::Empty {
                what: "an all-reduce",
            })
        } else {
            match algorithm {
                ExchangeAlgorithm::OneShot => self.one_shot(exchange, partial, precision),
                ExchangeAlgorithm::TwoShot => self.two_shot(exchange, partial, precision),
            }
        };
        if let Err(error) = &answer
            && !matches!(error, TensorParallelError::GroupBroken { .. })
        {
            self.transport.break_up(self.rank, &error.to_string());
        }
        answer
    }

    /// Refuses before a value moves when the exchange is wider than the group's collectives may
    /// reduce, this group is retired or this rank's epoch is fenced.
    fn admit(&self, length: usize) -> TensorParallelResult<()> {
        let declared = u64::try_from(length).unwrap_or(u64::MAX);
        let limit = self.group.limits.max_elements();
        if declared > limit {
            return Err(TensorParallelError::Collective(
                tenta_collectives::CollectiveErrorKind::ElementCountTooLarge { declared, limit },
            ));
        }
        self.group.communicator.check_active()?;
        self.group.communicator.check_not_fenced(&self.gate)?;
        Ok(())
    }

    fn encode(partial: &[f32], precision: ExchangePrecision) -> ExchangePayload {
        match precision {
            ExchangePrecision::F32 => ExchangePayload::F32(partial.to_vec()),
            ExchangePrecision::E4m3Block16 => {
                let (codes, scales) = e4m3_encode(partial);
                ExchangePayload::E4m3 { codes, scales }
            }
        }
    }

    fn peers(&self) -> impl Iterator<Item = RankId> + use<'g, T> {
        let own = self.rank;
        self.group
            .communicator
            .members()
            .ranks()
            .filter(move |rank| *rank != own)
    }

    fn post(
        &self,
        to: RankId,
        (exchange, width): (u64, usize),
        phase: ExchangePhase,
        payload: ExchangePayload,
    ) -> TensorParallelResult<()> {
        self.transport.post(ExchangeMessage {
            binding: self.group.binding().clone(),
            exchange,
            width: width as u64,
            phase,
            from: self.rank,
            to,
            payload,
        })
    }

    /// Takes the message `from` sent this rank and refuses one that is not the one asked for.
    fn take(
        &self,
        from: RankId,
        (exchange, width): (u64, usize),
        phase: ExchangePhase,
    ) -> TensorParallelResult<ExchangePayload> {
        let message = self.transport.take(self.rank, from, exchange, phase)?;
        self.group.binding().check_matches(&message.binding)?;
        if message.from != from
            || message.to != self.rank
            || message.exchange != exchange
            || message.phase != phase
            || message.width != width as u64
        {
            return Err(TensorParallelError::ForeignMessage {
                reason: format!(
                    "asked for rank {} -> {} exchange {exchange} of {width} {phase:?}, got {} -> \
                     {} exchange {} of {} {:?}",
                    from.get(),
                    self.rank.get(),
                    message.from.get(),
                    message.to.get(),
                    message.exchange,
                    message.width,
                    message.phase
                ),
            });
        }
        Ok(message.payload)
    }

    /// **The canonical schedule run over every rank's decoded contribution**: the one place a sum
    /// is formed, by the collectives crate's own engine.
    fn reduce(&self, contributions: Vec<Vec<f32>>) -> TensorParallelResult<Vec<f32>> {
        let length = contributions.first().map_or(0, Vec::len);
        let schedule = self.group.schedule(length)?;
        let mut set = ContributionSet::new();
        for (rank, values) in self.group.communicator.members().ranks().zip(contributions) {
            set.insert(rank, CollectiveBuffer::F32(values))?;
        }
        let operation = CollectiveOp::new(
            CollectiveTarget::new(
                self.group.communicator.id(),
                self.group.communicator.epoch(),
                self.group.communicator.identity(),
            ),
            CollectiveKind::AllReduce,
            Some(ReductionOperator::Sum),
            None,
            schedule.shape(),
            set,
        )?;
        let mut outputs = execute_schedule(
            &self.group.communicator,
            &self.gate,
            &self.group.limits,
            &schedule,
            &operation,
        )?;
        match outputs.remove(&self.rank) {
            Some(CollectiveBuffer::F32(values)) => Ok(values),
            _ => Err(TensorParallelError::MismatchedPartials),
        }
    }

    fn one_shot(
        &self,
        exchange: u64,
        partial: &[f32],
        precision: ExchangePrecision,
    ) -> TensorParallelResult<Vec<f32>> {
        let length = partial.len();
        self.admit(length)?;
        let own = Self::encode(partial, precision);
        for peer in self.peers() {
            self.post(
                peer,
                (exchange, length),
                ExchangePhase::Partial,
                own.clone(),
            )?;
        }
        let mut contributions = Vec::with_capacity(self.group.ranks());
        for rank in self.group.communicator.members().ranks() {
            let payload = if rank == self.rank {
                own.clone()
            } else {
                self.take(rank, (exchange, length), ExchangePhase::Partial)?
            };
            // every rank decodes every rank's codes, its own included
            contributions.push(payload.decode(length, precision)?);
        }
        self.reduce(contributions)
    }

    fn two_shot(
        &self,
        exchange: u64,
        partial: &[f32],
        precision: ExchangePrecision,
    ) -> TensorParallelResult<Vec<f32>> {
        let length = partial.len();
        self.admit(length)?;
        let own = Self::encode(partial, precision);
        // slices are cut on whole E4M3 blocks, so a slice carries its own blocks' scales: the one
        // rule every backend's two-shot cuts by (`exchange::two_shot_slices`)
        let slices: Vec<Range<usize>> = two_shot_slices(length, self.group.ranks())?;
        let slice_of = |rank: RankId| -> TensorParallelResult<Range<usize>> {
            slices
                .get(rank.as_usize())
                .cloned()
                .ok_or(TensorParallelError::RankOutsideGroup {
                    rank: rank.as_usize(),
                    ranks: slices.len(),
                })
        };
        // reduce-scatter
        // a rank whose slice is empty (an exchange narrower than its group) is sent nothing and
        // gathers nothing
        for peer in self.peers() {
            let slice = slice_of(peer)?;
            if !slice.is_empty() {
                self.post(
                    peer,
                    (exchange, length),
                    ExchangePhase::Slice,
                    own.slice(&slice)?,
                )?;
            }
        }
        let mine = slice_of(self.rank)?;
        let reduced = if mine.is_empty() {
            Vec::new()
        } else {
            let mut contributions = Vec::with_capacity(self.group.ranks());
            for rank in self.group.communicator.members().ranks() {
                let payload = if rank == self.rank {
                    own.slice(&mine)?
                } else {
                    self.take(rank, (exchange, length), ExchangePhase::Slice)?
                };
                contributions.push(payload.decode(mine.len(), precision)?);
            }
            self.reduce(contributions)?
        };
        // all-gather: the owner's single-precision sum, so every rank holds the owner's bits
        if !mine.is_empty() {
            for peer in self.peers() {
                self.post(
                    peer,
                    (exchange, length),
                    ExchangePhase::Gathered,
                    ExchangePayload::F32(reduced.clone()),
                )?;
            }
        }
        let mut answer = vec![0.0_f32; length];
        for rank in self.group.communicator.members().ranks() {
            let slice = slice_of(rank)?;
            if slice.is_empty() {
                continue;
            }
            let values = if rank == self.rank {
                reduced.clone()
            } else {
                self.take(rank, (exchange, length), ExchangePhase::Gathered)?
                    .decode(slice.len(), ExchangePrecision::F32)?
            };
            answer
                .get_mut(slice.clone())
                .ok_or(TensorParallelError::MismatchedPartials)?
                .copy_from_slice(&values);
        }
        Ok(answer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emulation::{EmulatedFabric, EmulatedLink};
    use crate::partition::{all_reduce, compressed_all_reduce, rank_tree_sum};
    use std::time::{Duration, Instant};
    use tenta_collectives::{CollectiveErrorKind, TopologyPlan};
    use tenta_core_types::{SecurityContextId, TenantId};
    use tenta_transport::frame::TransferIdentity;
    use tenta_transport::plane::{
        ControlDecision, ControlMessage, ControlPayload, DegradationPolicy, LogicalTime,
    };

    const HIDDEN: usize = 5120;

    fn endpoint(rank: usize) -> CollectiveEndpoint {
        CollectiveEndpoint::new(
            node(rank),
            TransferIdentity {
                tenant: TenantId::new(1).unwrap(),
                security_context: SecurityContextId::new(1).unwrap(),
            },
        )
    }

    /// Rank `r`'s node: `r + 1`, since zero is the vacant node.
    fn node(rank: usize) -> TransportNodeId {
        TransportNodeId::new(rank as u64 + 1).unwrap()
    }

    fn gate(rank: usize) -> ControlGate {
        ControlGate::new(node(rank), 10_000, DegradationPolicy::Suspend).unwrap()
    }

    fn limits() -> CollectiveLimits {
        CollectiveLimits::new(64, 1 << 20, 256, 4_096).unwrap()
    }

    fn group(ranks: usize, islands: &[u32], exchange: ExchangePlan) -> TensorGroup {
        let members: Vec<CollectiveEndpoint> = (0..ranks).map(endpoint).collect();
        let widths: Vec<GroupWidth> = islands
            .iter()
            .map(|width| GroupWidth::new(*width).unwrap())
            .collect();
        TensorGroup::new(
            CommunicatorId::new(1),
            &members,
            &widths,
            ControlEpoch::initial(),
            exchange,
            limits(),
        )
        .unwrap()
    }

    const E4M3: ExchangePlan = ExchangePlan {
        precision: ExchangePrecision::E4m3Block16,
        scopes: precision_role::EXCHANGE_SCOPES,
        reason: PrecisionRoleRepr::REASON_HONOURED,
    };

    /// A deterministic generator of values over `2^-10 .. 2^10` of either sign, so a sum's order
    /// shows in its bits.
    struct Rng(u64);
    impl Rng {
        fn spread(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            let exponent = (self.0 % 21) as i32 - 10;
            let mantissa = 1.0 + ((self.0 >> 8) % 1_000_000) as f32 / 1_000_000.0;
            let sign = if (self.0 >> 40).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            sign * mantissa * 2.0_f32.powi(exponent)
        }
        fn partials(&mut self, ranks: usize, length: usize) -> Vec<Vec<f32>> {
            (0..ranks)
                .map(|_| (0..length).map(|_| self.spread()).collect())
                .collect()
        }
    }

    /// Runs every rank of `group` on its own thread over one fabric: rank `r` all-reduces
    /// `exchanges[i][r]` by `algorithms[i]`, in order. Answers each rank's answers in order, or its
    /// first refusal.
    fn run(
        group: &TensorGroup,
        give_up: Duration,
        exchanges: &[(Vec<Vec<f32>>, ExchangeAlgorithm)],
    ) -> (Vec<TensorParallelResult<Vec<Vec<f32>>>>, EmulatedFabric) {
        let scoped: Vec<(Vec<Vec<f32>>, ExchangeAlgorithm, ExchangeScope)> = exchanges
            .iter()
            .map(|(partials, algorithm)| {
                (partials.clone(), *algorithm, ExchangeScope::StepPartials)
            })
            .collect();
        run_scoped(group, give_up, &scoped)
    }

    /// [`run`] with each exchange's scope named.
    fn run_scoped(
        group: &TensorGroup,
        give_up: Duration,
        exchanges: &[(Vec<Vec<f32>>, ExchangeAlgorithm, ExchangeScope)],
    ) -> (Vec<TensorParallelResult<Vec<Vec<f32>>>>, EmulatedFabric) {
        let fabric = EmulatedFabric::new(group.ranks(), give_up).unwrap();
        let answers = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..group.ranks())
                .map(|rank| {
                    let link = fabric.link();
                    scope.spawn(move || {
                        let mut exchange =
                            RankExchange::new(group, RankId::new(rank as u32), link, gate(rank))?;
                        exchanges
                            .iter()
                            .map(|(partials, algorithm, scope)| {
                                exchange.all_reduce(&partials[rank], *algorithm, *scope)
                            })
                            .collect::<TensorParallelResult<Vec<Vec<f32>>>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        });
        (answers, fabric)
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    /// **Every group of 1 to 64 ranks answers the rank-tree sum on every rank, bit for bit, by
    /// either algorithm**, over lengths with remainders and narrower than the group (empty
    /// two-shot slices), and leaves no message untaken. The sum is the collectives crate's
    /// schedule run by its own engine; the expected value is the partition core's reference model.
    /// Mutation caught: a rank that adds its own partial first, a two-shot owner that skips an
    /// empty peer slice's sender, a slice cut off a block boundary.
    #[test]
    fn every_group_of_1_to_64_answers_the_rank_tree_on_every_rank() {
        let mut rng = Rng(0x7e75);
        for ranks in 1..=64 {
            let group = group(ranks, &[], ExchangePlan::EXACT);
            let mut exchanges = Vec::new();
            for length in [1, 7, 16, 33, 2 * ranks + 3] {
                let partials = rng.partials(ranks, length);
                for algorithm in [ExchangeAlgorithm::OneShot, ExchangeAlgorithm::TwoShot] {
                    exchanges.push((partials.clone(), algorithm));
                }
            }
            let (answers, fabric) = run(&group, Duration::from_secs(60), &exchanges);
            // the expected sums once an exchange: the reference model, itself the rank tree
            let expected: Vec<Vec<u32>> = exchanges
                .iter()
                .map(|(partials, _)| {
                    let model = bits(&all_reduce(partials, ExchangeAlgorithm::OneShot).unwrap()[0]);
                    let tree: Vec<u32> = (0..partials[0].len())
                        .map(|element| {
                            let column: Vec<f32> = partials.iter().map(|p| p[element]).collect();
                            rank_tree_sum(&column).to_bits()
                        })
                        .collect();
                    assert_eq!(model, tree);
                    model
                })
                .collect();
            for (rank, answer) in answers.into_iter().enumerate() {
                let answer =
                    answer.unwrap_or_else(|error| panic!("{ranks} ranks, {rank}: {error}"));
                for (((_, algorithm), got), expected) in
                    exchanges.iter().zip(&answer).zip(&expected)
                {
                    assert_eq!(&bits(got), expected, "{ranks} ranks {algorithm:?}");
                }
            }
            assert_eq!(fabric.in_flight(), 0, "{ranks} ranks left messages");
            assert!(fabric.broken().is_none());
        }
    }

    /// **Two ranks answer the pair's sum today**: `partial + received` on either card, over a
    /// whole hidden row, so moving the pair onto this runtime moves no bit of it.
    #[test]
    fn two_ranks_answer_the_pairs_partial_plus_received() {
        let mut rng = Rng(3);
        let partials = rng.partials(2, HIDDEN);
        let group = group(2, &[], ExchangePlan::EXACT);
        let (answers, _) = run(
            &group,
            Duration::from_secs(60),
            &[
                (partials.clone(), ExchangeAlgorithm::OneShot),
                (partials.clone(), ExchangeAlgorithm::TwoShot),
            ],
        );
        for answer in answers {
            for got in answer.unwrap() {
                for (element, value) in got.iter().enumerate() {
                    let (a, b) = (partials[0][element], partials[1][element]);
                    assert_eq!(value.to_bits(), (a + b).to_bits());
                    assert_eq!(value.to_bits(), (b + a).to_bits());
                }
            }
        }
    }

    /// **The compressed exchange gives every rank the same bits by either algorithm**, equal to
    /// the partition core's compressed model: every rank decodes every rank's codes, its own
    /// included, and two-shot slices carry whole blocks with their scales. Lengths that are not
    /// whole blocks included.
    #[test]
    fn the_compressed_exchange_gives_every_rank_the_same_bits_by_either_algorithm() {
        let mut rng = Rng(17);
        for ranks in [1, 2, 3, 4, 5, 6, 7, 8, 13, 16] {
            let group = group(ranks, &[], E4M3);
            let mut exchanges = Vec::new();
            for length in [5, 16, 37, HIDDEN + 3] {
                let partials = rng.partials(ranks, length);
                exchanges.push((partials.clone(), ExchangeAlgorithm::OneShot));
                exchanges.push((partials, ExchangeAlgorithm::TwoShot));
            }
            let (answers, fabric) = run(&group, Duration::from_secs(60), &exchanges);
            // a group of one exchanges nothing and stays exact
            let expected: Vec<Vec<u32>> = exchanges
                .iter()
                .map(|(partials, _)| {
                    let model = if ranks == 1 {
                        all_reduce(partials, ExchangeAlgorithm::OneShot)
                    } else {
                        compressed_all_reduce(partials, ExchangeAlgorithm::OneShot)
                    };
                    bits(&model.unwrap()[0])
                })
                .collect();
            for answer in answers {
                for (((_, algorithm), got), expected) in
                    exchanges.iter().zip(answer.unwrap()).zip(&expected)
                {
                    assert_eq!(&bits(&got), expected, "{ranks} ranks {algorithm:?}");
                }
            }
            assert_eq!(fabric.in_flight(), 0);
        }
    }

    /// **Across islands the sum is island trees, then a tree over the island leaders**, which for
    /// three islands of two is not the flat tree of six; the two topologies' schedules hash apart.
    #[test]
    fn islands_sum_island_trees_then_a_tree_over_the_leaders() {
        let mut rng = Rng(29);
        let partials = rng.partials(6, 257);
        let islands = group(6, &[2, 3], ExchangePlan::EXACT);
        let flat = group(6, &[], ExchangePlan::EXACT);
        let (answers, _) = run(
            &islands,
            Duration::from_secs(60),
            &[(partials.clone(), ExchangeAlgorithm::TwoShot)],
        );
        let mut differ = 0;
        for answer in answers {
            let got = &answer.unwrap()[0];
            for (element, value) in got.iter().enumerate() {
                let p: Vec<f32> = partials.iter().map(|row| row[element]).collect();
                let expected = ((p[0] + p[1]) + (p[2] + p[3])) + (p[4] + p[5]);
                assert_eq!(value.to_bits(), expected.to_bits());
                if value.to_bits() != rank_tree_sum(&p).to_bits() {
                    differ += 1;
                }
            }
        }
        assert!(differ > 0, "the island order must be a different order");
        assert!(
            !islands
                .schedule(257)
                .unwrap()
                .content_hash()
                .try_equals(flat.schedule(257).unwrap().content_hash())
                .unwrap()
        );
        assert!(islands.startup_line().contains("levels=2x3"));
    }

    /// **A failing rank releases every waiter**: rank 2 of four breaks the meeting instead of
    /// exchanging, and every other rank answers `GroupBroken` naming it, long before the give-up.
    #[test]
    fn a_failing_rank_releases_every_waiter() {
        let group = group(4, &[], ExchangePlan::EXACT);
        let fabric = EmulatedFabric::new(4, Duration::from_secs(60)).unwrap();
        let started = Instant::now();
        let answers: Vec<TensorParallelResult<Vec<f32>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4)
                .map(|rank| {
                    let link = fabric.link();
                    let group = &group;
                    scope.spawn(move || {
                        let mut exchange =
                            RankExchange::new(group, RankId::new(rank as u32), link, gate(rank))?;
                        if rank == 2 {
                            std::thread::sleep(Duration::from_millis(50));
                            exchange
                                .transport()
                                .break_up(RankId::new(2), "device lost (fault injection)");
                            return Err(TensorParallelError::GroupBroken {
                                by: 2,
                                cause: "injected".to_string(),
                            });
                        }
                        exchange.all_reduce(
                            &[1.0; 64],
                            ExchangeAlgorithm::OneShot,
                            ExchangeScope::StepPartials,
                        )
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(started.elapsed() < Duration::from_secs(10));
        for answer in answers {
            assert!(matches!(
                answer,
                Err(TensorParallelError::GroupBroken { by: 2, .. })
            ));
        }
        assert_eq!(fabric.broken().map(|(by, _)| by), Some(2));
        // a broken meeting refuses every later message
        let link: EmulatedLink = fabric.link();
        assert!(matches!(
            link.take(RankId::new(0), RankId::new(1), 9, ExchangePhase::Partial),
            Err(TensorParallelError::GroupBroken { by: 2, .. })
        ));
    }

    /// **A rank that never comes makes the others give up instead of hanging**, and the give-up
    /// breaks the meeting for everyone.
    #[test]
    fn a_silent_rank_makes_the_others_give_up() {
        let group = group(3, &[], ExchangePlan::EXACT);
        let fabric = EmulatedFabric::new(3, Duration::from_millis(200)).unwrap();
        let started = Instant::now();
        let answers: Vec<TensorParallelResult<Vec<f32>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = [0, 2]
                .into_iter()
                .map(|rank| {
                    let link = fabric.link();
                    let group = &group;
                    scope.spawn(move || {
                        RankExchange::new(group, RankId::new(rank as u32), link, gate(rank))?
                            .all_reduce(
                                &[2.0; 17],
                                ExchangeAlgorithm::TwoShot,
                                ExchangeScope::StepPartials,
                            )
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(started.elapsed() < Duration::from_secs(10));
        for answer in answers {
            assert!(matches!(
                answer,
                Err(TensorParallelError::GroupBroken { .. })
            ));
        }
        let (_, cause) = fabric.broken().unwrap();
        assert!(cause.contains("gave up"), "{cause}");
    }

    /// **Ranks that disagree about the length refuse, and nobody hangs**: the rank whose payload
    /// is foreign breaks the meeting for the others.
    #[test]
    fn ranks_that_disagree_about_the_length_all_refuse() {
        let group = group(2, &[], ExchangePlan::EXACT);
        let (answers, fabric) = run(
            &group,
            Duration::from_secs(60),
            &[(vec![vec![1.0; 4], vec![1.0; 5]], ExchangeAlgorithm::OneShot)],
        );
        assert!(answers.iter().all(Result::is_err));
        assert!(fabric.broken().is_some());
        // two-shot: ranks that disagree cut different slices; the width every message carries
        // refuses the disagreement at the first message taken, long before the give-up
        let started = Instant::now();
        let (answers, fabric) = run(
            &group,
            Duration::from_secs(60),
            &[(
                vec![vec![1.0; 40], vec![1.0; 17]],
                ExchangeAlgorithm::TwoShot,
            )],
        );
        assert!(answers.iter().all(Result::is_err));
        assert!(!fabric.broken().unwrap().1.contains("gave up"));
        assert!(started.elapsed() < Duration::from_secs(10));
        let (answers, _) = run(
            &group,
            Duration::from_secs(60),
            &[(vec![vec![], vec![]], ExchangeAlgorithm::OneShot)],
        );
        assert!(answers.iter().all(|answer| matches!(
            answer,
            Err(TensorParallelError::Empty { .. }) | Err(TensorParallelError::GroupBroken { .. })
        )));
    }

    /// **A message of a retired epoch is refused by the successor's ranks**, and the retired
    /// group refuses to exchange at all: membership changes make a new group, never a repaired
    /// one.
    #[test]
    fn a_message_of_a_retired_epoch_is_refused() {
        let mut old = group(2, &[], ExchangePlan::EXACT);
        let members: Vec<CollectiveEndpoint> = (0..2).map(endpoint).collect();
        let new = old
            .succeed(
                CommunicatorId::new(2),
                &members,
                &[],
                ControlEpoch::from_raw(1),
            )
            .unwrap();
        assert!(
            old.succeed(
                CommunicatorId::new(3),
                &members,
                &[],
                ControlEpoch::from_raw(1)
            )
            .is_err(),
            "an epoch that is not newer is refused"
        );
        let fabric = EmulatedFabric::new(2, Duration::from_secs(5)).unwrap();
        // the retired group's rank 1 posts its partial into the fabric the new group meets on
        fabric
            .link()
            .post(ExchangeMessage {
                binding: old.binding().clone(),
                exchange: 0,
                width: 8,
                phase: ExchangePhase::Partial,
                from: RankId::new(1),
                to: RankId::new(0),
                payload: ExchangePayload::F32(vec![1.0; 8]),
            })
            .unwrap();
        let answer = RankExchange::new(&new, RankId::new(0), fabric.link(), gate(0))
            .unwrap()
            .all_reduce(
                &[1.0; 8],
                ExchangeAlgorithm::OneShot,
                ExchangeScope::StepPartials,
            );
        assert!(
            matches!(
                answer,
                Err(TensorParallelError::Collective(
                    CollectiveErrorKind::CommunicatorMismatch { .. }
                        | CollectiveErrorKind::StaleMembershipEpoch { .. }
                        | CollectiveErrorKind::MembershipHashMismatch
                ))
            ),
            "{answer:?}"
        );
        assert!(fabric.broken().is_some());
        let fresh = EmulatedFabric::new(2, Duration::from_secs(5)).unwrap();
        let retired = RankExchange::new(&old, RankId::new(0), fresh.link(), gate(0))
            .unwrap()
            .all_reduce(
                &[1.0; 8],
                ExchangeAlgorithm::OneShot,
                ExchangeScope::StepPartials,
            );
        assert!(matches!(
            retired,
            Err(TensorParallelError::Collective(
                CollectiveErrorKind::CommunicatorInvalidated { .. }
            ))
        ));
    }

    /// **A fenced rank refuses before a value moves and breaks the meeting**, so its peer is
    /// released rather than left waiting on a partial the fenced rank will never send.
    #[test]
    fn a_fenced_rank_refuses_before_moving_and_breaks_the_meeting() {
        let group = group(2, &[], ExchangePlan::EXACT);
        let fabric = EmulatedFabric::new(2, Duration::from_secs(60)).unwrap();
        let answers: Vec<TensorParallelResult<Vec<f32>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..2)
                .map(|rank| {
                    let link = fabric.link();
                    let group = &group;
                    scope.spawn(move || {
                        let mut exchange =
                            RankExchange::new(group, RankId::new(rank as u32), link, gate(rank))?;
                        if rank == 0 {
                            exchange
                                .gate_mut()
                                .apply(
                                    &ControlMessage {
                                        epoch: ControlEpoch::from_raw(1),
                                        decision: ControlDecision::Fence {
                                            fenced_through: ControlEpoch::initial(),
                                        },
                                        payload: ControlPayload::new(Vec::new()).unwrap(),
                                    },
                                    LogicalTime::origin(),
                                )
                                .unwrap();
                        }
                        exchange.all_reduce(
                            &[1.0; 32],
                            ExchangeAlgorithm::OneShot,
                            ExchangeScope::StepPartials,
                        )
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(matches!(
            answers[0],
            Err(TensorParallelError::Collective(
                CollectiveErrorKind::FencedEpoch
            ))
        ));
        assert!(matches!(
            answers[1],
            Err(TensorParallelError::GroupBroken { by: 0, .. })
        ));
        // the fenced rank posted nothing; its peer may have posted its own partial before the
        // break reached it
        assert!(fabric.in_flight() <= 1, "the fenced rank posted nothing");
    }

    fn row(encoding: u32, parameters: [u64; 4]) -> PrecisionRoleRepr {
        PrecisionRoleRepr {
            struct_size: std::mem::size_of::<PrecisionRoleRepr>(),
            role: precision_role::TENSOR_PARALLEL_EXCHANGE,
            requirement: PrecisionRoleRepr::PREFERRED,
            encoding,
            reason: 0,
            parameters,
        }
    }

    /// **The exchange precision is the ABI 22 plan's `tensor-parallel-exchange` row**: `f32` or
    /// `NATIVE` exact, FP8 E4M3 at 16 features a scale `e4m3-block16`, and every other spelling
    /// refused by name.
    #[test]
    fn the_exchange_precision_is_read_from_the_plan_role() {
        let read = |entry: PrecisionRoleRepr, ranks| ExchangePlan::from_plan_role(&entry, ranks);
        let exact = read(row(PLAN_F32_CODE, [0; 4]), 4).unwrap();
        assert_eq!(exact, ExchangePlan::EXACT);
        assert_eq!(
            read(row(PRECISION_NATIVE, [0; 4]), 4).unwrap().precision(),
            ExchangePrecision::F32
        );
        let block = read(row(PLAN_FP8_E4M3, [1, 3, 16, 0]), 3).unwrap();
        assert_eq!(block.precision(), ExchangePrecision::E4m3Block16);
        assert_eq!(block.scopes(), precision_role::EXCHANGE_VERIFY_PARTIALS);
        assert_eq!(block.precision().name(), "e4m3-block16");
        assert_eq!(
            read(row(PLAN_FP8_E4M3, [0; 4]), 8).unwrap().precision(),
            ExchangePrecision::E4m3Block16
        );
        // a preferred row this exchange cannot run falls back to exact, with the reason; the same
        // row required is refused
        for unrunnable in [row(PLAN_FP8_E4M3, [0, 0, 32, 0]), row(2, [0; 4])] {
            let fallback = read(unrunnable, 2).unwrap();
            assert_eq!(fallback.precision(), ExchangePrecision::F32);
            assert_eq!(fallback.reason(), PrecisionRoleRepr::REASON_NOT_COMPUTED);
            let required = PrecisionRoleRepr {
                requirement: PrecisionRoleRepr::REQUIRED,
                ..unrunnable
            };
            assert!(read(required, 2).is_err());
        }
        // one device exchanges nothing: exact whatever was asked, even required
        for ranks in [0, 1] {
            let single = read(
                PrecisionRoleRepr {
                    requirement: PrecisionRoleRepr::REQUIRED,
                    ..row(PLAN_FP8_E4M3, [0, 0, 16, 0])
                },
                ranks,
            )
            .unwrap();
            assert_eq!(single.precision(), ExchangePrecision::F32);
            assert_eq!(single.reason(), PrecisionRoleRepr::REASON_SINGLE_DEVICE);
        }
        assert_eq!(
            group(1, &[], E4M3).exchange().precision(),
            ExchangePrecision::F32
        );
        assert_eq!(block.reason(), PrecisionRoleRepr::REASON_HONOURED);
        for (entry, ranks) in [
            (
                PrecisionRoleRepr {
                    requirement: PrecisionRoleRepr::UNNAMED,
                    ..row(PLAN_FP8_E4M3, [0; 4])
                },
                2,
            ),
            (row(PLAN_FP8_E4M3, [0, 3, 16, 0]), 2),
            (row(PLAN_FP8_E4M3, [1 << 5, 0, 16, 0]), 2),
            (row(PLAN_F32_CODE, [0, 0, 16, 0]), 2),
            (row(PLAN_F32_CODE, [0, 0, 0, 1]), 2),
            (
                PrecisionRoleRepr {
                    role: precision_role::KV_CACHE_KEY,
                    ..row(PLAN_F32_CODE, [0; 4])
                },
                2,
            ),
        ] {
            assert!(
                matches!(
                    read(entry, ranks),
                    Err(TensorParallelError::ExchangePrecision { .. })
                ),
                "{entry:?}"
            );
        }
    }

    /// **A group refuses what the collectives crate refuses of a membership**, and a gate that
    /// speaks for another node than its rank's. The startup line labels groups past two devices
    /// unverified (ADR-0049 decision 1).
    #[test]
    fn a_group_refuses_a_malformed_membership() {
        let members: Vec<CollectiveEndpoint> = (0..4).map(endpoint).collect();
        let build = |members: &[CollectiveEndpoint], islands: &[GroupWidth]| {
            TensorGroup::new(
                CommunicatorId::new(1),
                members,
                islands,
                ControlEpoch::initial(),
                ExchangePlan::EXACT,
                limits(),
            )
        };
        let repeated = [members[0], members[1], members[0]];
        assert!(matches!(
            build(&repeated, &[]),
            Err(TensorParallelError::Collective(
                CollectiveErrorKind::DuplicateMember { .. }
            ))
        ));
        assert!(matches!(
            build(&members, &[GroupWidth::new(3).unwrap()]),
            Err(TensorParallelError::Collective(
                CollectiveErrorKind::TopologyExtentMismatch { .. }
            ))
        ));
        let wide: Vec<CollectiveEndpoint> = (0..65).map(endpoint).collect();
        assert!(matches!(
            build(&wide, &[]),
            Err(TensorParallelError::GroupSize { ranks: 65, .. })
        ));
        assert!(build(&[], &[]).is_err());
        let four = build(&members, &[]).unwrap();
        let fabric = EmulatedFabric::new(4, Duration::from_secs(1)).unwrap();
        assert!(RankExchange::new(&four, RankId::new(1), fabric.link(), gate(2)).is_err());
        assert!(RankExchange::new(&four, RankId::new(4), fabric.link(), gate(4)).is_err());
        assert_eq!(four.rank_of(node(3)).unwrap(), RankId::new(3));
        assert!(four.startup_line().contains("ranks=4"));
        assert!(four.startup_line().contains("sum=rank-tree"));
        assert!(four.startup_line().contains("hardware=unverified"));
        assert!(
            group(2, &[], E4M3)
                .startup_line()
                .contains("exchange_precision=e4m3-block16")
        );
        // the pair is verified with the exact exchange only (this encoder's equality with the S19
        // kernel is open), and never across islands
        assert!(
            group(2, &[], E4M3)
                .startup_line()
                .contains("hardware=unverified")
        );
        assert!(
            group(2, &[], ExchangePlan::EXACT)
                .startup_line()
                .contains("hardware=verified")
        );
        assert!(
            group(2, &[1, 2], ExchangePlan::EXACT)
                .startup_line()
                .contains("hardware=unverified")
        );
        // the reference runtime's sequential plan is a different topology: the group never uses it
        let _ = TopologyPlan::Flat;
    }

    /// **The plan's scopes decide which all-reduces are compressed** (review M2): a verify-only
    /// `e4m3-block16` plan compresses verify partials and leaves a decode step's and a prompt
    /// pass's all-reduce exact f32, on every rank. Mutation caught: the plan's precision applied to
    /// every call.
    #[test]
    fn a_verify_only_plan_leaves_other_all_reduces_exact() {
        let verify_only = ExchangePlan::from_plan_role(
            &row(
                PLAN_FP8_E4M3,
                [precision_role::EXCHANGE_VERIFY_PARTIALS, 0, 16, 0],
            ),
            3,
        )
        .unwrap();
        assert_eq!(
            verify_only.precision_for(ExchangeScope::StepPartials),
            ExchangePrecision::F32
        );
        let group = group(3, &[], verify_only);
        let mut rng = Rng(61);
        let partials = rng.partials(3, 70);
        let exchanges = [
            (
                partials.clone(),
                ExchangeAlgorithm::OneShot,
                ExchangeScope::VerifyPartials,
            ),
            (
                partials.clone(),
                ExchangeAlgorithm::TwoShot,
                ExchangeScope::StepPartials,
            ),
            (
                partials.clone(),
                ExchangeAlgorithm::OneShot,
                ExchangeScope::PromptPartials,
            ),
        ];
        let (answers, fabric) = run_scoped(&group, Duration::from_secs(60), &exchanges);
        let exact = bits(&all_reduce(&partials, ExchangeAlgorithm::OneShot).unwrap()[0]);
        let compressed =
            bits(&compressed_all_reduce(&partials, ExchangeAlgorithm::OneShot).unwrap()[0]);
        assert_ne!(exact, compressed);
        for answer in answers {
            let answer = answer.unwrap();
            assert_eq!(bits(&answer[0]), compressed);
            assert_eq!(bits(&answer[1]), exact);
            assert_eq!(bits(&answer[2]), exact);
        }
        assert_eq!(fabric.in_flight(), 0);
    }

    /// **Ranks that disagree about an exchange's scope refuse instead of summing different
    /// values**: one rank sends codes where the other expects exact values.
    #[test]
    fn ranks_that_disagree_about_the_scope_refuse() {
        let verify_only = ExchangePlan::from_plan_role(
            &row(
                PLAN_FP8_E4M3,
                [precision_role::EXCHANGE_VERIFY_PARTIALS, 0, 16, 0],
            ),
            2,
        )
        .unwrap();
        let group = group(2, &[], verify_only);
        let fabric = EmulatedFabric::new(2, Duration::from_secs(60)).unwrap();
        let answers: Vec<TensorParallelResult<Vec<f32>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = [ExchangeScope::VerifyPartials, ExchangeScope::StepPartials]
                .into_iter()
                .enumerate()
                .map(|(rank, call)| {
                    let link = fabric.link();
                    let group = &group;
                    scope.spawn(move || {
                        RankExchange::new(group, RankId::new(rank as u32), link, gate(rank))?
                            .all_reduce(&[1.5; 20], ExchangeAlgorithm::OneShot, call)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(answers.iter().all(Result::is_err), "{answers:?}");
    }

    /// **A partial that is not finite is refused in either precision** (review M1): NaN and both
    /// infinities reach the collectives crate's non-finite refusal through the E4M3 codes as they
    /// do through the exact values, and the meeting is broken for the other ranks.
    #[test]
    fn a_non_finite_partial_is_refused_in_either_precision() {
        for plan in [ExchangePlan::EXACT, E4M3] {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let group = group(3, &[], plan);
                let mut partials = vec![vec![1.0_f32; 40]; 3];
                partials[1][21] = bad;
                for algorithm in [ExchangeAlgorithm::OneShot, ExchangeAlgorithm::TwoShot] {
                    let (answers, fabric) = run(
                        &group,
                        Duration::from_secs(60),
                        &[(partials.clone(), algorithm)],
                    );
                    assert!(
                        answers.iter().any(|answer| matches!(
                            answer,
                            Err(TensorParallelError::Collective(
                                CollectiveErrorKind::NonFiniteContribution { rank: 1, .. }
                            ))
                        )),
                        "{plan:?} {bad} {algorithm:?}: {answers:?}"
                    );
                    assert!(answers.iter().all(Result::is_err));
                    assert!(fabric.broken().is_some());
                }
            }
        }
    }

    /// **An exchange wider than the group's collectives may reduce is refused before anything is
    /// posted** (review L9).
    #[test]
    fn an_exchange_past_the_element_bound_is_refused_before_posting() {
        let narrow = TensorGroup::new(
            CommunicatorId::new(1),
            &[endpoint(0), endpoint(1)],
            &[],
            ControlEpoch::initial(),
            ExchangePlan::EXACT,
            CollectiveLimits::new(64, 16, 256, 4_096).unwrap(),
        )
        .unwrap();
        let fabric = EmulatedFabric::new(2, Duration::from_secs(5)).unwrap();
        let answer = RankExchange::new(&narrow, RankId::new(0), fabric.link(), gate(0))
            .unwrap()
            .all_reduce(
                &[1.0; 17],
                ExchangeAlgorithm::OneShot,
                ExchangeScope::StepPartials,
            );
        assert!(matches!(
            answer,
            Err(TensorParallelError::Collective(
                CollectiveErrorKind::ElementCountTooLarge {
                    declared: 17,
                    limit: 16
                }
            ))
        ));
        assert_eq!(fabric.in_flight(), 0, "nothing was posted");
    }

    /// **A message of this group whose width is not the exchange's is refused** (review L11): the
    /// binding, sender, exchange and phase all match, only the width differs.
    #[test]
    fn a_message_of_another_width_is_refused() {
        let group = group(2, &[], ExchangePlan::EXACT);
        let fabric = EmulatedFabric::new(2, Duration::from_secs(5)).unwrap();
        fabric
            .link()
            .post(ExchangeMessage {
                binding: group.binding().clone(),
                exchange: 0,
                width: 9,
                phase: ExchangePhase::Partial,
                from: RankId::new(1),
                to: RankId::new(0),
                payload: ExchangePayload::F32(vec![1.0; 8]),
            })
            .unwrap();
        let answer = RankExchange::new(&group, RankId::new(0), fabric.link(), gate(0))
            .unwrap()
            .all_reduce(
                &[1.0; 8],
                ExchangeAlgorithm::OneShot,
                ExchangeScope::StepPartials,
            );
        assert!(
            matches!(answer, Err(TensorParallelError::ForeignMessage { ref reason }) if reason.contains("of 9")),
            "{answer:?}"
        );
    }
}
