// =============================================================================
// File: moe.rs
// Description: The MoE region in chapter 27's order — router, assignment, dispatch, all-to-all or
//              local, grouped expert GEMM, combine — consuming the whole `MoERoutingSpec`.
// Example: let outcome = MoeRegion::new(spec, placement, limits)?.execute(&tokens, &members, local)?;
// =============================================================================

use crate::error::{CollectiveError, CollectiveErrorKind, CollectiveResult};
use crate::limits::CollectiveLimits;
use crate::ops::CollectiveKind;
use crate::rank::{MemberSet, RankId};
use std::collections::BTreeMap;
use tenta_ir::high::{
    DeterministicTieBreak, ExpertCapacityPolicy, ExpertOverflowPolicy, MoERoutingSpec,
};
use tenta_ir::identity::ExpertId;
use tenta_quant::{RegisteredSemanticId, SemanticName, SemanticNamespace, SemanticVersion};
use tenta_security::CanonicalWriter;

/// The six stages chapter 27 names, in the order it names them.
///
/// Recorded as a trace rather than asserted from the output, because the card asks for the presence
/// and the order of the stages to be checked "by the record of the run, not by the final result".
///
/// **What the trace cannot do**, corrected 2026-08-24: it does not distinguish a region that
/// dispatched from one that computed everything locally. The `AllToAllOrLocal` record is emitted by
/// the same branch either way and only its `collective` field says which happened, and on this card
/// nothing crosses a rank at all — card line 62 puts real multi-device execution outside P02. The
/// earlier wording here claimed the trace caught that case; it does not, and the claim is removed
/// rather than left for a reader to trust.
/// Generates the stage enum, its canonical order and its spellings from **one** list.
///
/// The same construction `wire.rs` uses for `contribution_fields!`, and applied here 2026-08-25 for
/// the same reason: `MoeStage::ORDER` was a hand-written parallel table one file away from that
/// fix, so a stage added to the enum and left out of the order was an edit somebody could make. It
/// is no longer expressible — the variants and the entries of `ORDER` are the same tokens.
macro_rules! moe_stages {
    ($($(#[$doc:meta])* $variant:ident => $label:literal),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum MoeStage {
            $($(#[$doc])* $variant,)+
        }

        impl MoeStage {
            /// The canonical order. A run's trace is compared against this, element for element.
            pub const ORDER: [Self; { [$(stringify!($variant)),+].len() }] =
                [$(Self::$variant),+];

            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $label,)+
                }
            }
        }
    };
}

moe_stages! {
    Router => "router",
    Assignment => "assignment",
    Dispatch => "dispatch",
    /// The exchange, or the note that every expert for this rank was local.
    AllToAllOrLocal => "all-to-all-or-local",
    GroupedExpertGemm => "grouped-expert-gemm",
    Combine => "combine",
}

/// One entry of the trace: the stage, and what it actually did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeStageRecord {
    pub stage: MoeStage,
    /// The work the stage did, as a number rather than a claim. Zero is a finding.
    pub units: u64,
    /// Whether the exchange was a real cross-rank movement or a local shortcut. Only meaningful on
    /// [`MoeStage::AllToAllOrLocal`]; `None` everywhere else.
    pub collective: Option<CollectiveKind>,
}

/// One token entering the router.
#[derive(Clone, Debug, PartialEq)]
pub struct RouterToken {
    index: u32,
    features: Vec<f32>,
}

impl RouterToken {
    /// Builds a token, refusing an empty feature vector.
    pub fn new(index: u32, features: Vec<f32>) -> CollectiveResult<Self> {
        if features.is_empty() {
            return Err(CollectiveError::new(
                CollectiveErrorKind::TokenWidthMismatch {
                    token: index,
                    expected: 1,
                    found: 0,
                },
            ));
        }
        Ok(Self { index, features })
    }

    #[must_use]
    pub const fn index(&self) -> u32 {
        self.index
    }

    #[must_use]
    pub fn features(&self) -> &[f32] {
        &self.features
    }
}

/// One expert's feed-forward network: the three projections and the activation between them.
///
/// **This is the thing an expert is.** An expert in a mixture of experts is a gated feed-forward
/// network — `down · (act(gate · x) * (up · x))` — not a per-channel scale, and the stage that runs
/// it is the `grouped expert GEMM` the region's stage order names.
///
/// The weights arrive as an argument. This crate does not read a model file, does not own a tensor
/// store and does not know what a GGUF is; the caller that has the weights hands them over, and
/// this layer's contract is the arithmetic and the order it happens in. `runtime/crates/reference/`
/// is what that arithmetic is checked against.
///
/// Row-major throughout, and the row is the reduction axis in every one of the three matrices:
///
/// - `gate` and `up` are `hidden × width`, so one row is a `width`-long vector dotted with a token;
/// - `down` is `width × hidden`, so one row is a `hidden`-long vector dotted with an activation.
///
/// The output width equals the input width by construction, which is what lets the combine fold an
/// expert's output back onto the token it came from.
#[derive(Clone, Debug, PartialEq)]
pub struct ExpertFeedForward {
    width: usize,
    hidden: usize,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    activation: ExpertActivation,
}

impl ExpertFeedForward {
    /// Admits one expert's weights, refusing every shape that would make the GEMM read past a row.
    ///
    /// A zero width or a zero hidden width is refused rather than treated as a small expert; a
    /// projection of the wrong length is refused with the projection named; a weight that is not a
    /// number is refused here rather than in the accumulator; a projection past the declared
    /// element bound is refused before it is allocated against; and an activation this build does
    /// not implement is refused rather than defaulted.
    pub fn new(
        width: usize,
        hidden: usize,
        gate: Vec<f32>,
        up: Vec<f32>,
        down: Vec<f32>,
        activation: &RegisteredSemanticId,
        limits: &CollectiveLimits,
    ) -> CollectiveResult<Self> {
        if width == 0 {
            return Err(CollectiveError::new(
                CollectiveErrorKind::ZeroExpertDimension { field: "width" },
            ));
        }
        if hidden == 0 {
            return Err(CollectiveError::new(
                CollectiveErrorKind::ZeroExpertDimension { field: "hidden" },
            ));
        }
        let elements = hidden.checked_mul(width).ok_or_else(|| {
            CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow)
        })?;
        if elements as u64 > limits.max_elements() {
            return Err(CollectiveError::new(
                CollectiveErrorKind::ExpertWeightsTooLarge {
                    elements: elements as u64,
                    limit: limits.max_elements(),
                },
            ));
        }
        // All three matrices hold `hidden * width` elements: `gate` and `up` are `hidden × width`,
        // `down` is `width × hidden`. The count agreeing is not the shape agreeing, which is why
        // the reduction extent is passed to the dispatch separately rather than inferred here.
        check_projection("gate", &gate, elements)?;
        check_projection("up", &up, elements)?;
        check_projection("down", &down, elements)?;
        let activation = resolve_activation(activation)?;
        Ok(Self {
            width,
            hidden,
            gate,
            up,
            down,
            activation,
        })
    }

    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    #[must_use]
    pub const fn hidden(&self) -> usize {
        self.hidden
    }

    #[must_use]
    pub fn gate(&self) -> &[f32] {
        &self.gate
    }

    #[must_use]
    pub fn up(&self) -> &[f32] {
        &self.up
    }

    #[must_use]
    pub fn down(&self) -> &[f32] {
        &self.down
    }

    /// How many grouped dispatches one group costs: gate, up, down.
    ///
    /// Named rather than written as a literal, because the count is what a test uses to tell a
    /// grouped GEMM from a per-token loop wearing its name. **It is not what increments the
    /// counter.** Until 2026-08-24 `execute` added this constant once per group, one level above
    /// the thing it claimed to count, which made `gemm_dispatches` the arithmetic
    /// `3 * groups` rather than an observation — the verifier showed a per-token `apply_group`
    /// would still have reported twelve. The counter is now incremented inside
    /// [`grouped_projection`], the function that actually dispatches.
    #[must_use]
    pub const fn dispatches_per_group() -> u64 {
        3
    }

    /// The whole feed-forward network over a packed group of tokens.
    ///
    /// `group` is `rows × width`, row-major, holding **every** token routed to this expert. Three
    /// grouped dispatches run for the group — not three per token: gate and up project the packed
    /// operand to `rows × hidden`, the activation joins them elementwise, and down projects the
    /// result back to `rows × width`.
    fn apply_group(&self, group: &[f32], dispatches: &mut u64) -> CollectiveResult<Vec<f32>> {
        let gate = grouped_projection(group, &self.gate, self.width, dispatches)?;
        let up = grouped_projection(group, &self.up, self.width, dispatches)?;
        let activated = self.activate(&gate, &up);
        grouped_projection(&activated, &self.down, self.hidden, dispatches)
    }

    /// The elementwise join between the two input projections.
    ///
    /// `silu(gate) * up`, in the same expression `tenta_reference::gated_silu` uses. The lengths
    /// are equal by construction — both come from a dispatch of the same group against a matrix of
    /// the same row count — so `zip` cannot silently shorten the result.
    fn activate(&self, gate: &[f32], up: &[f32]) -> Vec<f32> {
        match self.activation {
            ExpertActivation::GatedSilu => gate
                .iter()
                .zip(up.iter())
                .map(|(gate, up)| (gate / (1.0 + (-gate).exp())) * up)
                .collect(),
        }
    }
}

/// One projection matrix's shape and finiteness, refused with the projection named.
fn check_projection(
    projection: &'static str,
    values: &[f32],
    expected: usize,
) -> CollectiveResult<()> {
    if values.len() != expected {
        return Err(CollectiveError::new(
            CollectiveErrorKind::ExpertProjectionLengthMismatch {
                projection,
                expected,
                found: values.len(),
            },
        ));
    }
    for (index, value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(CollectiveError::new(
                CollectiveErrorKind::NonFiniteExpertWeight { projection, index },
            ));
        }
    }
    Ok(())
}

/// One grouped dispatch: a packed group of rows against one projection matrix.
///
/// `group` is `rows × extent` and `weights` is `columns × extent`, both row-major and both reduced
/// along `extent`; the result is `rows × columns`, row-major. It is called **once per expert per
/// projection**, whatever the size of the group, which is the whole difference between a grouped
/// GEMM and a loop that dispatches per token.
///
/// The reduction runs in ascending element index into one accumulator. That is the same fixed
/// order [`crate::schedule::ReductionSchedule`] fixes for a collective and the same order the exact
/// CPU reference folds a row in, and it is why this stage can be compared against the reference at
/// a tolerance of zero. Splitting the row or the column dimension would not move a bit; splitting
/// the reduction would, so it is not done. **No performance claim is attached to this function:
/// nothing here has been measured, and `ADR-0004` would make any number from it diagnostic.**
fn grouped_projection(
    group: &[f32],
    weights: &[f32],
    extent: usize,
    dispatches: &mut u64,
) -> CollectiveResult<Vec<f32>> {
    // Counted here, at the site, and nowhere else. A caller that turned this into a per-row loop
    // would call it once per row and the count would say so.
    *dispatches = dispatches.saturating_add(1);
    if extent == 0 || !group.len().is_multiple_of(extent) || !weights.len().is_multiple_of(extent) {
        return Err(CollectiveError::new(
            CollectiveErrorKind::ExpertProjectionLengthMismatch {
                projection: "grouped-operand",
                expected: extent,
                found: group.len(),
            },
        ));
    }
    let rows = group.len() / extent;
    let columns = weights.len() / extent;
    let mut output = Vec::with_capacity(rows.saturating_mul(columns));
    for row in group.chunks_exact(extent) {
        for weight_row in weights.chunks_exact(extent) {
            let mut accumulator = 0.0_f32;
            for (value, weight) in row.iter().zip(weight_row.iter()) {
                accumulator += value * weight;
            }
            output.push(accumulator);
        }
    }
    Ok(output)
}

/// One expert: its router row, its feed-forward network, and the rank that holds it.
#[derive(Clone, Debug, PartialEq)]
pub struct ExpertDescriptor {
    expert: ExpertId,
    owner: RankId,
    router_row: Vec<f32>,
    feed_forward: ExpertFeedForward,
}

impl ExpertDescriptor {
    /// Binds a router row to an expert body, refusing a row that does not match the body's width.
    ///
    /// The router scores a token against `router_row` and the expert consumes the same token, so a
    /// router row of a different width would mean the region routed by one shape and computed by
    /// another.
    pub fn new(
        expert: ExpertId,
        owner: RankId,
        router_row: Vec<f32>,
        feed_forward: ExpertFeedForward,
    ) -> CollectiveResult<Self> {
        if router_row.is_empty() || router_row.len() != feed_forward.width() {
            return Err(CollectiveError::new(
                CollectiveErrorKind::ExpertWidthMismatch {
                    expert: expert.get(),
                    expected: feed_forward.width(),
                    found: router_row.len(),
                },
            ));
        }
        Ok(Self {
            expert,
            owner,
            router_row,
            feed_forward,
        })
    }

    #[must_use]
    pub const fn expert(&self) -> ExpertId {
        self.expert
    }

    #[must_use]
    pub const fn owner(&self) -> RankId {
        self.owner
    }

    #[must_use]
    pub fn router_row(&self) -> &[f32] {
        &self.router_row
    }

    #[must_use]
    pub const fn feed_forward(&self) -> &ExpertFeedForward {
        &self.feed_forward
    }
}

/// Where the experts are.
///
/// A `BTreeMap` keyed by expert, so the placement iterates in expert order whatever order the
/// caller built it in. That is one half of why the assignment cannot depend on a hash map's
/// iteration order; the other half is that no `HashMap` appears anywhere in this crate.
#[derive(Clone, Debug, PartialEq)]
pub struct ExpertPlacement {
    experts: BTreeMap<ExpertId, ExpertDescriptor>,
    width: usize,
}

impl ExpertPlacement {
    /// Builds a placement, refusing an empty set, a repeat, a width mismatch and a count past the
    /// declared bound.
    pub fn new(
        descriptors: &[ExpertDescriptor],
        limits: &CollectiveLimits,
    ) -> CollectiveResult<Self> {
        let Some(first) = descriptors.first() else {
            return Err(CollectiveError::new(CollectiveErrorKind::NoExperts));
        };
        let count = descriptors.len() as u64;
        if count > limits.max_experts() {
            return Err(CollectiveError::new(CollectiveErrorKind::TooManyExperts {
                experts: count,
                limit: limits.max_experts(),
            }));
        }
        let width = first.router_row().len();
        let mut experts = BTreeMap::new();
        for descriptor in descriptors {
            if descriptor.router_row().len() != width {
                return Err(CollectiveError::new(
                    CollectiveErrorKind::ExpertWidthMismatch {
                        expert: descriptor.expert().get(),
                        expected: width,
                        found: descriptor.router_row().len(),
                    },
                ));
            }
            if experts
                .insert(descriptor.expert(), descriptor.clone())
                .is_some()
            {
                return Err(CollectiveError::new(CollectiveErrorKind::DuplicateExpert {
                    expert: descriptor.expert().get(),
                }));
            }
        }
        Ok(Self { experts, width })
    }

    #[must_use]
    pub fn len(&self) -> u32 {
        self.experts.len() as u32
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.experts.is_empty()
    }

    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    #[must_use]
    pub const fn experts(&self) -> &BTreeMap<ExpertId, ExpertDescriptor> {
        &self.experts
    }

    pub fn descriptor(&self, expert: ExpertId) -> CollectiveResult<&ExpertDescriptor> {
        self.experts.get(&expert).ok_or_else(|| {
            CollectiveError::new(CollectiveErrorKind::ExpertNotPlaced {
                expert: expert.get(),
            })
        })
    }
}

/// The router score functions this build implements.
///
/// A registry lookup, not an enum in the public API: `MoERoutingSpec::score` is a
/// [`RegisteredSemanticId`], and an id this build does not implement is a refusal. There is no
/// fallback to "the usual one".
///
/// **All four fields are compared**, corrected 2026-08-25. This and its two siblings used to key on
/// `(namespace, name, version)` and drop `schema_hash`, which `tenta-quant`'s own doc calls a hint
/// rather than an answer: *"the index is a hint that says which entries are worth comparing; the
/// answer comes from comparing the full fields"*. Comparing against the canonical id this build
/// mints is that comparison, so a same-named entry carrying a different schema hash is refused.
fn resolve_score(id: &RegisteredSemanticId) -> CollectiveResult<ScoreFunction> {
    if *id == dot_product_score_id()? {
        return Ok(ScoreFunction::DotProduct);
    }
    Err(CollectiveError::new(
        CollectiveErrorKind::UnknownRouterScore,
    ))
}

/// The router normalizations this build implements.
fn resolve_normalization(id: &RegisteredSemanticId) -> CollectiveResult<Normalization> {
    if *id == softmax_over_selected_id()? {
        return Ok(Normalization::SoftmaxOverSelected);
    }
    if *id == sigmoid_normalization_id()? {
        return Ok(Normalization::Sigmoid);
    }
    Err(CollectiveError::new(
        CollectiveErrorKind::UnknownRouterNormalization,
    ))
}

/// The expert activations this build implements.
///
/// A registry lookup for the same reason the router's score is one: the set of activations a real
/// mixture of experts uses is open, and an identity this build does not implement is a refusal
/// rather than "the usual one".
fn resolve_activation(id: &RegisteredSemanticId) -> CollectiveResult<ExpertActivation> {
    if *id == gated_silu_activation_id()? {
        return Ok(ExpertActivation::GatedSilu);
    }
    Err(CollectiveError::new(
        CollectiveErrorKind::UnknownExpertActivation,
    ))
}

/// The canonical id of this build's dot-product router score, for a caller building a spec.
pub fn dot_product_score_id() -> CollectiveResult<RegisteredSemanticId> {
    registered(ROUTER_NAMESPACE, "dot-product", 1)
}

/// The canonical id of this build's softmax-over-selected normalization.
pub fn softmax_over_selected_id() -> CollectiveResult<RegisteredSemanticId> {
    registered(ROUTER_NAMESPACE, "softmax-over-selected", 1)
}

/// The canonical id of this build's sigmoid normalization.
pub fn sigmoid_normalization_id() -> CollectiveResult<RegisteredSemanticId> {
    registered(ROUTER_NAMESPACE, "sigmoid", 1)
}

/// The canonical id of this build's gated-SiLU expert activation, for a caller building an expert.
pub fn gated_silu_activation_id() -> CollectiveResult<RegisteredSemanticId> {
    registered(EXPERT_NAMESPACE, "gated-silu", 1)
}

/// The registry namespace the router's score and normalization identities live in.
const ROUTER_NAMESPACE: &str = "moe-router";

/// The registry namespace an expert's activation identity lives in. Separate from the router's,
/// because a score function and an activation are not interchangeable and an identity that names
/// one must not resolve as the other.
const EXPERT_NAMESPACE: &str = "moe-expert";

/// Mints one of this build's registered identities, schema hash included.
///
/// The digest is a content hash over the canonical encoding of the entry — namespace, name,
/// version — under [`crate::canonical::SEMANTIC_SCHEMA`], so the four entries this build publishes
/// carry four different hashes. Until 2026-08-25 every one of them carried
/// `ContentHash::new(ROUTING_SCHEMA, [0_u8; 32])`: one zero digest, shared by `dot-product`,
/// `softmax-over-selected`, `sigmoid` and `gated-silu`, all under the routing schema even for the
/// `moe-expert` namespace. It named nothing, and nothing read it.
fn registered(namespace: &str, name: &str, version: u32) -> CollectiveResult<RegisteredSemanticId> {
    let namespace_id = SemanticNamespace::new(namespace)
        .map_err(|_| CollectiveError::new(CollectiveErrorKind::CanonicalDomain))?;
    let name_id = SemanticName::new(name)
        .map_err(|_| CollectiveError::new(CollectiveErrorKind::CanonicalDomain))?;
    let mut writer = CanonicalWriter::new();
    writer.text(namespace);
    writer.text(name);
    writer.u32(version);
    let schema_hash = writer
        .hash(crate::canonical::domain(crate::canonical::SEMANTIC_SCHEMA)?)
        .map_err(|_| CollectiveError::new(CollectiveErrorKind::CanonicalDomain))?;
    Ok(RegisteredSemanticId::new(
        namespace_id,
        name_id,
        SemanticVersion::new(version),
        schema_hash,
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScoreFunction {
    DotProduct,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Normalization {
    SoftmaxOverSelected,
    Sigmoid,
}

/// What an expert applies between its two input projections and its output projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExpertActivation {
    /// `silu(gate) * up`, written exactly as `tenta_reference::gated_silu` writes it. The two
    /// implementations are independent; the expression is the definition, and this crate is
    /// compared against the reference rather than against itself.
    GatedSilu,
}

/// One token's assignment to one expert.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertAssignment {
    pub token: u32,
    pub expert: ExpertId,
    pub owner: RankId,
    /// The router weight this assignment carries into the combine.
    pub weight: f32,
    /// The position of this expert in the token's dispatch order. Recorded because capacity is
    /// filled in dispatch order, so the order is part of the answer.
    pub priority: u32,
}

/// What overflow did, counted rather than implied.
///
/// The card forbids a silent drop. Every number here is incremented at the one site where the
/// corresponding thing happens, so an outcome that reports zero drops did not drop anything.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OverflowLedger {
    /// Assignments refused for lack of capacity, per expert.
    per_expert: BTreeMap<ExpertId, u64>,
    /// Assignments dropped under `ExpertOverflowPolicy::Drop`.
    dropped: u64,
    /// Assignments rerouted under `ExpertOverflowPolicy::RouteToShared`.
    rerouted: u64,
    /// Tokens whose whole top-k was refused. They may still be covered by a shared expert.
    tokens_without_routed_expert: u64,
    /// Tokens that ended with nothing at all — no routed expert and no shared expert — so their
    /// output is a zero vector. This is the one a silent implementation loses without a trace.
    tokens_left_unrouted: u64,
}

impl OverflowLedger {
    #[must_use]
    pub const fn dropped(&self) -> u64 {
        self.dropped
    }

    #[must_use]
    pub const fn rerouted(&self) -> u64 {
        self.rerouted
    }

    #[must_use]
    pub const fn tokens_left_unrouted(&self) -> u64 {
        self.tokens_left_unrouted
    }

    #[must_use]
    pub const fn tokens_without_routed_expert(&self) -> u64 {
        self.tokens_without_routed_expert
    }

    #[must_use]
    pub const fn per_expert(&self) -> &BTreeMap<ExpertId, u64> {
        &self.per_expert
    }

    /// Every overflow event this run saw.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.per_expert.values().sum()
    }
}

/// What one run of the region produced.
#[derive(Clone, Debug, PartialEq)]
pub struct MoeRegionOutcome {
    trace: Vec<MoeStageRecord>,
    assignments: Vec<ExpertAssignment>,
    /// Tokens grouped by expert, in expert order then token order. This is the grouped GEMM's
    /// input, kept because "grouped" is the property a test can check.
    groups: BTreeMap<ExpertId, Vec<u32>>,
    overflow: OverflowLedger,
    /// What the grouped expert GEMM produced, before the combine folded it: one row per
    /// `(expert, token)`. Kept because the GEMM is the stage this card was reopened for, and a
    /// stage whose only trace is a number in the combine cannot be compared against the reference.
    expert_outputs: BTreeMap<(ExpertId, u32), Vec<f32>>,
    outputs: BTreeMap<u32, Vec<f32>>,
    /// How many token blocks crossed a rank boundary. Zero means every expert was local, which is a
    /// legal outcome and a different one.
    dispatched_across_ranks: u64,
    /// How many grouped dispatches the GEMM stage issued, counted at the dispatch site.
    gemm_dispatches: u64,
    /// The rank this run executed on. Recorded so the planner's cost inputs read it out of the run
    /// instead of taking it as an independent argument that nothing binds to the run.
    local: RankId,
}

impl MoeRegionOutcome {
    #[must_use]
    pub fn trace(&self) -> &[MoeStageRecord] {
        &self.trace
    }

    #[must_use]
    pub fn assignments(&self) -> &[ExpertAssignment] {
        &self.assignments
    }

    #[must_use]
    pub const fn groups(&self) -> &BTreeMap<ExpertId, Vec<u32>> {
        &self.groups
    }

    #[must_use]
    pub const fn overflow(&self) -> &OverflowLedger {
        &self.overflow
    }

    #[must_use]
    pub const fn outputs(&self) -> &BTreeMap<u32, Vec<f32>> {
        &self.outputs
    }

    /// The grouped expert GEMM's output, per `(expert, token)`, before the combine.
    #[must_use]
    pub const fn expert_outputs(&self) -> &BTreeMap<(ExpertId, u32), Vec<f32>> {
        &self.expert_outputs
    }

    /// How many grouped dispatches the GEMM stage issued.
    ///
    /// Three per group — gate, up, down — and a group is one expert's whole set of routed tokens.
    /// A per-token implementation would report three per row instead, so this number is what
    /// separates the two.
    #[must_use]
    pub const fn gemm_dispatches(&self) -> u64 {
        self.gemm_dispatches
    }

    #[must_use]
    pub const fn dispatched_across_ranks(&self) -> u64 {
        self.dispatched_across_ranks
    }

    /// The rank this run executed on.
    #[must_use]
    pub const fn local_rank(&self) -> RankId {
        self.local
    }

    /// The stage order this run actually walked.
    #[must_use]
    pub fn stage_order(&self) -> Vec<MoeStage> {
        self.trace.iter().map(|record| record.stage).collect()
    }

    /// The assignment as a comparable list: `(token, expert, priority)`.
    ///
    /// Weights are left out on purpose — this is the shape a determinism test compares, and a test
    /// that compared floats would be answering a different question.
    #[must_use]
    pub fn assignment_shape(&self) -> Vec<(u32, u32, u32)> {
        self.assignments
            .iter()
            .map(|assignment| {
                (
                    assignment.token,
                    assignment.expert.get(),
                    assignment.priority,
                )
            })
            .collect()
    }
}

/// The MoE region: a routing spec, a placement, and the bounds it runs under.
#[derive(Clone, Debug)]
pub struct MoeRegion {
    spec: MoERoutingSpec,
    placement: ExpertPlacement,
    limits: CollectiveLimits,
    score: ScoreFunction,
    normalization: Normalization,
    overflow: ExpertOverflowPolicy,
    tie_break: DeterministicTieBreak,
    /// The experts the router may select from: the placement **minus** the shared experts.
    ///
    /// Added 2026-08-24 for the verifier's blocker B-F7. A shared expert is an always-on expert,
    /// not a candidate: it is applied to every token with the coefficient the shared rule gives it.
    /// Scoring it as well made it winnable, and when it won, the combine folded it in twice with a
    /// coefficient `w + 1.0` that no router produced, it consumed routed capacity, and it could be
    /// counted as an overflow — silently, in the fixture this card ships. The two pools are now
    /// disjoint by construction, so the overlap is not a thing that can be built rather than a
    /// thing that is checked for.
    routable: Vec<ExpertId>,
}

impl MoeRegion {
    /// Admits a region, refusing every part of the spec that was left undeclared.
    ///
    /// This is where the card's "unknown is an error, never a default" is carried out. A spec with
    /// no tie-break, a spec with no overflow policy, a score function this build does not
    /// implement, a `RouteToShared` with nothing to route to, a `top_k` above the expert count —
    /// each of them stops here rather than at the first token.
    pub fn new(
        spec: MoERoutingSpec,
        placement: ExpertPlacement,
        limits: CollectiveLimits,
    ) -> CollectiveResult<Self> {
        let Some(overflow) = spec.overflow else {
            return Err(CollectiveError::new(
                CollectiveErrorKind::OverflowPolicyNotDeclared,
            ));
        };
        let Some(tie_break) = spec.tie_break else {
            return Err(CollectiveError::new(
                CollectiveErrorKind::TieBreakNotDeclared,
            ));
        };
        let score = resolve_score(&spec.score.score)?;
        let normalization = resolve_normalization(&spec.normalization.normalization)?;
        if placement.is_empty() {
            return Err(CollectiveError::new(CollectiveErrorKind::NoExperts));
        }
        for shared in &spec.shared_experts {
            if !placement.experts().contains_key(shared) {
                return Err(CollectiveError::new(
                    CollectiveErrorKind::SharedExpertNotPlaced {
                        expert: shared.get(),
                    },
                ));
            }
        }
        // The routable pool, and every bound below is measured against it rather than against the
        // placement: a shared expert is applied to every token by the shared rule and must not also
        // be a router candidate, or its contribution lands twice.
        let routable: Vec<ExpertId> = placement
            .experts()
            .keys()
            .filter(|expert| !spec.shared_experts.contains(expert))
            .copied()
            .collect();
        let experts = u32::try_from(routable.len())
            .map_err(|_| CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow))?;
        if experts == 0 {
            return Err(CollectiveError::new(
                CollectiveErrorKind::NoRoutableExperts {
                    placed: placement.len(),
                },
            ));
        }
        let top_k = spec.selection.top_k();
        if top_k > experts {
            return Err(CollectiveError::new(
                CollectiveErrorKind::TopKExceedsExperts { top_k, experts },
            ));
        }
        if let Some(groups) = spec.selection.groups()
            && (groups == 0 || experts % groups != 0)
        {
            return Err(CollectiveError::new(
                CollectiveErrorKind::ExpertGroupsDoNotDivide { experts, groups },
            ));
        }
        if overflow == ExpertOverflowPolicy::RouteToShared && spec.shared_experts.is_empty() {
            return Err(CollectiveError::new(
                CollectiveErrorKind::RouteToSharedWithoutSharedExperts,
            ));
        }
        if let ExpertCapacityPolicy::Factor { denominator, .. } = spec.capacity
            && denominator == 0
        {
            return Err(CollectiveError::new(
                CollectiveErrorKind::ZeroCapacityDenominator,
            ));
        }
        // Admission refuses an upstream variant this build does not implement, so the compiler-
        // required wildcard arms further down are a second line rather than the only one.
        admit_overflow(overflow)?;
        admit_tie_break(tie_break)?;
        admit_capacity(spec.capacity)?;
        Ok(Self {
            spec,
            placement,
            limits,
            score,
            normalization,
            overflow,
            tie_break,
            routable,
        })
    }

    /// The experts the router may select from: the placement minus the shared experts.
    #[must_use]
    pub fn routable(&self) -> &[ExpertId] {
        &self.routable
    }

    #[must_use]
    pub const fn spec(&self) -> &MoERoutingSpec {
        &self.spec
    }

    #[must_use]
    pub const fn placement(&self) -> &ExpertPlacement {
        &self.placement
    }

    /// The per-expert capacity this run is bounded by.
    ///
    /// `Unbounded` is `None`, which is not the same as a very large number: the overflow path is
    /// not entered at all, so nothing is counted and nothing is dropped.
    pub fn capacity(&self, tokens: u64) -> CollectiveResult<Option<u64>> {
        match self.spec.capacity {
            ExpertCapacityPolicy::Unbounded => Ok(None),
            ExpertCapacityPolicy::Factor {
                numerator,
                denominator,
            } => {
                if denominator == 0 {
                    return Err(CollectiveError::new(
                        CollectiveErrorKind::ZeroCapacityDenominator,
                    ));
                }
                // The routable pool, not the placement: shared experts take every token and are
                // outside capacity, so counting them here would loosen every other expert's bound.
                let experts = self.routable.len() as u64;
                let top_k = u64::from(self.spec.selection.top_k());
                let assignments = tokens.checked_mul(top_k).ok_or_else(|| {
                    CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow)
                })?;
                let scaled = assignments
                    .checked_mul(u64::from(numerator))
                    .ok_or_else(|| {
                        CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow)
                    })?;
                let divisor = experts.checked_mul(u64::from(denominator)).ok_or_else(|| {
                    CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow)
                })?;
                if divisor == 0 {
                    return Err(CollectiveError::new(
                        CollectiveErrorKind::ZeroCapacityDenominator,
                    ));
                }
                // Ceiling division, so a capacity that would round to zero is one rather than a
                // region where every token overflows.
                let capacity = scaled.div_ceil(divisor).max(1);
                Ok(Some(capacity))
            }
            // `ExpertCapacityPolicy` is `#[non_exhaustive]` in `tenta-ir`, so the compiler requires
            // this arm. It is a refusal, never a default: a capacity policy this build does not
            // implement stops the region rather than being run as the nearest one that compiles.
            _capacity_policy_this_build_does_not_implement => Err(CollectiveError::new(
                CollectiveErrorKind::UnknownCapacityPolicy,
            )),
        }
    }

    /// Runs the region, in chapter 27's order, and records what each stage did.
    ///
    /// `members` is the group this region executes over and `local` is this node's rank in it.
    ///
    /// **The group is a [`MemberSet`], not a count.** Until 2026-08-24 this took `ranks: u32` and
    /// validated it only against itself, so the number of ranks the region believed in, the member
    /// set the collectives ran over and the `local` the planner's cost inputs took were three
    /// independent spellings bound by nothing — the shape this crate refuses everywhere else. The
    /// local rank is now checked against the member set, every expert's owning rank is checked
    /// against the member set, and the outcome records the rank it ran on so
    /// [`crate::cost::CollectiveCostInputs`] reads it rather than being handed a fourth spelling.
    ///
    /// The stages are separate passes on purpose. Fusing the router into the assignment would make
    /// the trace a fiction, and the trace is what the card asks to be checked.
    pub fn execute(
        &self,
        tokens: &[RouterToken],
        members: &MemberSet,
        local: RankId,
    ) -> CollectiveResult<MoeRegionOutcome> {
        if members.is_empty() {
            return Err(CollectiveError::new(CollectiveErrorKind::EmptyMemberSet));
        }
        members.check_rank(local)?;
        let ranks = members.len();
        for descriptor in self.placement.experts().values() {
            if members.check_rank(descriptor.owner()).is_err() {
                return Err(CollectiveError::new(
                    CollectiveErrorKind::ExpertOwnerNotAMember {
                        expert: descriptor.expert().get(),
                        rank: descriptor.owner().get(),
                    },
                ));
            }
        }
        let Some(first) = tokens.first() else {
            return Err(CollectiveError::new(CollectiveErrorKind::NoTokens));
        };
        let token_count = tokens.len() as u64;
        if token_count > self.limits.max_tokens() {
            return Err(CollectiveError::new(CollectiveErrorKind::TooManyTokens {
                tokens: token_count,
                limit: self.limits.max_tokens(),
            }));
        }
        let width = first.features().len();
        if width != self.placement.width() {
            return Err(CollectiveError::new(
                CollectiveErrorKind::TokenWidthMismatch {
                    token: first.index(),
                    expected: self.placement.width(),
                    found: width,
                },
            ));
        }
        let mut seen_tokens = BTreeMap::new();
        for token in tokens {
            if token.features().len() != width {
                return Err(CollectiveError::new(
                    CollectiveErrorKind::TokenWidthMismatch {
                        token: token.index(),
                        expected: width,
                        found: token.features().len(),
                    },
                ));
            }
            if seen_tokens.insert(token.index(), ()).is_some() {
                return Err(CollectiveError::new(CollectiveErrorKind::DuplicateToken {
                    token: token.index(),
                }));
            }
        }

        let mut trace = Vec::new();

        // ---- 1. router ---------------------------------------------------------------------
        // Tokens are scored in ascending token index, and experts in ascending expert id, whatever
        // order the caller handed them over in. That is the first half of the card's independence
        // from arrival order.
        let mut ordered: Vec<&RouterToken> = tokens.iter().collect();
        ordered.sort_by_key(|token| token.index());
        let mut scores: BTreeMap<u32, Vec<(ExpertId, f32)>> = BTreeMap::new();
        let mut scored = 0_u64;
        for token in &ordered {
            let mut row = Vec::with_capacity(self.routable.len());
            for expert in &self.routable {
                let descriptor = self.placement.descriptor(*expert)?;
                let value =
                    self.score_one(token.index(), token.features(), descriptor.router_row())?;
                if !value.is_finite() {
                    return Err(CollectiveError::new(CollectiveErrorKind::NonFiniteScore {
                        token: token.index(),
                        expert: expert.get(),
                    }));
                }
                // `-0.0` and `0.0` are the same number and must tie, but `f32::total_cmp` orders
                // them apart. Normalising here keeps "equal score, so break the tie by expert id"
                // true rather than almost true.
                let value = if value == 0.0 { 0.0 } else { value };
                row.push((*expert, value));

                scored = scored.saturating_add(1);
            }
            scores.insert(token.index(), row);
        }
        trace.push(MoeStageRecord {
            stage: MoeStage::Router,
            units: scored,
            collective: None,
        });

        // ---- 2. assignment -----------------------------------------------------------------
        let capacity = self.capacity(token_count)?;
        let mut overflow = OverflowLedger::default();
        let mut occupancy: BTreeMap<ExpertId, u64> = BTreeMap::new();
        let mut assignments: Vec<ExpertAssignment> = Vec::new();
        // Under `RouteToShared` the refused assignment's router weight is not discarded: it is
        // carried to the shared experts, which is what makes the policy numerically different from
        // `Drop` rather than a second name for it.
        let mut rerouted_weight: BTreeMap<u32, f32> = BTreeMap::new();
        for token in &ordered {
            let row = scores.get(&token.index()).ok_or_else(|| {
                CollectiveError::new(CollectiveErrorKind::DuplicateToken {
                    token: token.index(),
                })
            })?;
            let selected = self.select(row)?;
            let weights = self.normalize(&selected, token.index())?;
            let dispatch = self.dispatch_order(&selected)?;
            let mut routed_here = 0_u64;
            for (priority, expert) in dispatch.iter().enumerate() {
                let weight = *weights.get(expert).ok_or_else(|| {
                    CollectiveError::new(CollectiveErrorKind::ExpertNotPlaced {
                        expert: expert.get(),
                    })
                })?;
                let admitted = match capacity {
                    None => true,
                    Some(limit) => {
                        let used = occupancy.entry(*expert).or_insert(0);
                        if *used < limit {
                            *used = used.saturating_add(1);
                            true
                        } else {
                            false
                        }
                    }
                };
                if admitted {
                    let descriptor = self.placement.descriptor(*expert)?;
                    assignments.push(ExpertAssignment {
                        token: token.index(),
                        expert: *expert,
                        owner: descriptor.owner(),
                        weight,
                        priority: priority as u32,
                    });
                    routed_here = routed_here.saturating_add(1);
                    continue;
                }
                *overflow.per_expert.entry(*expert).or_insert(0) += 1;
                match self.overflow {
                    ExpertOverflowPolicy::Fail => {
                        return Err(CollectiveError::new(
                            CollectiveErrorKind::ExpertOverflowRefused {
                                expert: expert.get(),
                                capacity: capacity.unwrap_or(0),
                                offered: occupancy
                                    .get(expert)
                                    .copied()
                                    .unwrap_or(0)
                                    .saturating_add(1),
                            },
                        ));
                    }
                    ExpertOverflowPolicy::Drop => {
                        overflow.dropped = overflow.dropped.saturating_add(1);
                    }
                    ExpertOverflowPolicy::RouteToShared => {
                        // Shared experts are outside the capacity accounting by construction: they
                        // are not in the routable pool at all, so `occupancy` never has an entry
                        // for one. Before 2026-08-24 they *were* scored, so this sentence was false
                        // whenever a shared expert won top-k.
                        overflow.rerouted = overflow.rerouted.saturating_add(1);
                        *rerouted_weight.entry(token.index()).or_insert(0.0) += weight;
                    }
                    // Required by the compiler because the upstream enum is `#[non_exhaustive]`.
                    // A refusal, not a default.
                    _policy_this_build_does_not_implement => {
                        return Err(CollectiveError::new(
                            CollectiveErrorKind::UnknownOverflowPolicy,
                        ));
                    }
                }
            }
            if routed_here == 0 {
                overflow.tokens_without_routed_expert =
                    overflow.tokens_without_routed_expert.saturating_add(1);
                if self.spec.shared_experts.is_empty() {
                    // The token has no expert at all. Counted, because a token that silently
                    // produces a zero vector is exactly the failure the card forbids.
                    overflow.tokens_left_unrouted = overflow.tokens_left_unrouted.saturating_add(1);
                }
            }
        }
        trace.push(MoeStageRecord {
            stage: MoeStage::Assignment,
            units: assignments.len() as u64,
            collective: None,
        });

        // ---- 3. dispatch -------------------------------------------------------------------
        // Grouping by expert, then by token inside the expert. This is the "grouped" of the grouped
        // GEMM, and it is built here rather than inside the GEMM so the group sizes are observable.
        let mut groups: BTreeMap<ExpertId, Vec<u32>> = BTreeMap::new();
        for assignment in &assignments {
            groups
                .entry(assignment.expert)
                .or_default()
                .push(assignment.token);
        }
        for tokens_of_expert in groups.values_mut() {
            tokens_of_expert.sort_unstable();
        }
        trace.push(MoeStageRecord {
            stage: MoeStage::Dispatch,
            units: groups.len() as u64,
            collective: None,
        });

        // ---- 4. all-to-all or local --------------------------------------------------------
        let dispatched_across_ranks = assignments
            .iter()
            .filter(|assignment| assignment.owner != local)
            .count() as u64;
        trace.push(MoeStageRecord {
            stage: MoeStage::AllToAllOrLocal,
            units: dispatched_across_ranks,
            collective: if dispatched_across_ranks == 0 || ranks <= 1 {
                None
            } else {
                Some(CollectiveKind::ExpertDispatch)
            },
        });

        // ---- 5. grouped expert GEMM --------------------------------------------------------
        // One dispatch per expert per projection, over the packed group stage 3 built. The group
        // is the unit of work: a group of nine tokens costs the same three dispatches a group of
        // one does, which is the property `moe_grouped_gemm_dispatches_once_per_group` checks and
        // the reason this stage is a grouped GEMM rather than a per-token loop.
        let mut expert_outputs: BTreeMap<(ExpertId, u32), Vec<f32>> = BTreeMap::new();
        let mut gemm_rows = 0_u64;
        let mut gemm_dispatches = 0_u64;
        let features: BTreeMap<u32, &[f32]> = ordered
            .iter()
            .map(|token| (token.index(), token.features()))
            .collect();
        for (expert, tokens_of_expert) in &groups {
            gemm_rows = gemm_rows.saturating_add(self.run_expert_group(
                *expert,
                tokens_of_expert,
                &features,
                width,
                &mut expert_outputs,
                &mut gemm_dispatches,
            )?);
        }
        // Shared experts run for every token, unconditionally and outside the routable pool. Every
        // token is one group, so a shared expert costs the same three dispatches too.
        let all_tokens: Vec<u32> = ordered.iter().map(|token| token.index()).collect();
        for shared in &self.spec.shared_experts {
            gemm_rows = gemm_rows.saturating_add(self.run_expert_group(
                *shared,
                &all_tokens,
                &features,
                width,
                &mut expert_outputs,
                &mut gemm_dispatches,
            )?);
        }
        trace.push(MoeStageRecord {
            stage: MoeStage::GroupedExpertGemm,
            units: gemm_rows,
            collective: None,
        });

        // ---- 6. combine --------------------------------------------------------------------
        // Folded in ascending expert id, then shared experts in ascending expert id. The order is
        // fixed here for the same reason `ReductionSchedule` fixes one: a floating-point sum in a
        // different order is a different answer, and `ADR-0002` says so.
        let mut outputs: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
        let mut per_token: BTreeMap<u32, Vec<(ExpertId, f32)>> = BTreeMap::new();
        for assignment in &assignments {
            per_token
                .entry(assignment.token)
                .or_default()
                .push((assignment.expert, assignment.weight));
        }
        for entries in per_token.values_mut() {
            entries.sort_by_key(|(expert, _)| *expert);
        }
        let mut combined = 0_u64;
        for token in &ordered {
            let mut accumulator = vec![0.0_f32; width];
            if let Some(entries) = per_token.get(&token.index()) {
                for (expert, weight) in entries {
                    let row = expert_outputs
                        .get(&(*expert, token.index()))
                        .ok_or_else(|| {
                            CollectiveError::new(CollectiveErrorKind::ExpertNotPlaced {
                                expert: expert.get(),
                            })
                        })?;
                    for (slot, value) in accumulator.iter_mut().zip(row.iter()) {
                        *slot += weight * value;
                    }
                    combined = combined.saturating_add(1);
                }
            }
            let shared_weight =
                1.0_f32 + rerouted_weight.get(&token.index()).copied().unwrap_or(0.0);
            for shared in &self.spec.shared_experts {
                let row = expert_outputs
                    .get(&(*shared, token.index()))
                    .ok_or_else(|| {
                        CollectiveError::new(CollectiveErrorKind::ExpertNotPlaced {
                            expert: shared.get(),
                        })
                    })?;
                for (slot, value) in accumulator.iter_mut().zip(row.iter()) {
                    *slot += shared_weight * value;
                }
                combined = combined.saturating_add(1);
            }
            for (index, value) in accumulator.iter().enumerate() {
                if !value.is_finite() {
                    return Err(CollectiveError::new(
                        CollectiveErrorKind::NonFiniteRegionOutput {
                            token: token.index(),
                            index,
                        },
                    ));
                }
            }
            outputs.insert(token.index(), accumulator);
        }
        trace.push(MoeStageRecord {
            stage: MoeStage::Combine,
            units: combined,
            collective: None,
        });

        Ok(MoeRegionOutcome {
            trace,
            assignments,
            groups,
            overflow,
            expert_outputs,
            outputs,
            dispatched_across_ranks,
            gemm_dispatches,
            local,
        })
    }

    /// One expert's grouped GEMM: pack the group, dispatch it, scatter the rows back.
    ///
    /// Returns how many rows the group produced, so the trace counts rows that were actually
    /// written rather than rows that were expected.
    fn run_expert_group(
        &self,
        expert: ExpertId,
        tokens_of_expert: &[u32],
        features: &BTreeMap<u32, &[f32]>,
        width: usize,
        outputs: &mut BTreeMap<(ExpertId, u32), Vec<f32>>,
        dispatches: &mut u64,
    ) -> CollectiveResult<u64> {
        let descriptor = self.placement.descriptor(expert)?;
        let mut packed = Vec::with_capacity(tokens_of_expert.len().saturating_mul(width));
        for token in tokens_of_expert {
            let input = features.get(token).copied().ok_or_else(|| {
                CollectiveError::new(CollectiveErrorKind::DuplicateToken { token: *token })
            })?;
            if input.len() != width {
                return Err(CollectiveError::new(
                    CollectiveErrorKind::TokenWidthMismatch {
                        token: *token,
                        expected: width,
                        found: input.len(),
                    },
                ));
            }
            packed.extend_from_slice(input);
        }
        let produced = descriptor.feed_forward().apply_group(&packed, dispatches)?;
        let expected = tokens_of_expert.len().saturating_mul(width);
        if produced.len() != expected {
            return Err(CollectiveError::new(
                CollectiveErrorKind::ExpertOutputShapeMismatch {
                    expected,
                    found: produced.len(),
                },
            ));
        }
        let mut rows = 0_u64;
        for (token, row) in tokens_of_expert.iter().zip(produced.chunks_exact(width)) {
            for (index, value) in row.iter().enumerate() {
                if !value.is_finite() {
                    return Err(CollectiveError::new(
                        CollectiveErrorKind::NonFiniteExpertOutput {
                            expert: expert.get(),
                            token: *token,
                            index,
                        },
                    ));
                }
            }
            outputs.insert((expert, *token), row.to_vec());
            rows = rows.saturating_add(1);
        }
        Ok(rows)
    }

    fn score_one(&self, token: u32, features: &[f32], router_row: &[f32]) -> CollectiveResult<f32> {
        match self.score {
            ScoreFunction::DotProduct => {
                if features.len() != router_row.len() {
                    return Err(CollectiveError::new(
                        CollectiveErrorKind::TokenWidthMismatch {
                            token,
                            expected: router_row.len(),
                            found: features.len(),
                        },
                    ));
                }
                // Summed in ascending element index, which is the same fixed order the reduction
                // schedule fixes for a collective. There is no fast path with a different order.
                let mut total = 0.0_f32;
                for (value, weight) in features.iter().zip(router_row.iter()) {
                    total += value * weight;
                }
                Ok(total)
            }
        }
    }

    /// The top-k experts for one token.
    ///
    /// Ordered by score descending, then by expert id ascending. `total_cmp` is a total order on
    /// `f32`, so the sort needs no `unwrap` and no comparator that can answer `None` — and every
    /// score reaching here has already been refused if it was not a number.
    fn select(&self, row: &[(ExpertId, f32)]) -> CollectiveResult<Vec<(ExpertId, f32)>> {
        let mut candidates: Vec<(ExpertId, f32)> = match self.spec.selection.groups() {
            None => row.to_vec(),
            Some(groups) => self.restrict_to_groups(row, groups)?,
        };
        candidates.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        let top_k = self.spec.selection.top_k() as usize;
        candidates.truncate(top_k);
        Ok(candidates)
    }

    /// Grouped selection: experts are cut into `groups` contiguous blocks by id, and only the
    /// blocks with the highest single score are considered.
    ///
    /// The block count is `groups`, and the number of blocks kept is `top_k` capped at the block
    /// count — the shape a grouped router has. Blocks are compared by their best score, ties broken
    /// by the lowest block index, so the choice is as deterministic as the expert choice inside it.
    fn restrict_to_groups(
        &self,
        row: &[(ExpertId, f32)],
        groups: u32,
    ) -> CollectiveResult<Vec<(ExpertId, f32)>> {
        let experts = u32::try_from(self.routable.len())
            .map_err(|_| CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow))?;
        if groups == 0 || experts % groups != 0 {
            return Err(CollectiveError::new(
                CollectiveErrorKind::ExpertGroupsDoNotDivide { experts, groups },
            ));
        }
        let per_group = (experts / groups) as usize;
        let mut blocks: Vec<(usize, f32)> = Vec::new();
        for (index, block) in row.chunks(per_group).enumerate() {
            let mut best = f32::NEG_INFINITY;
            for (_, score) in block {
                if *score > best {
                    best = *score;
                }
            }
            blocks.push((index, best));
        }
        blocks.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        let keep = (self.spec.selection.top_k() as usize).min(blocks.len());
        blocks.truncate(keep);
        let mut kept: Vec<usize> = blocks.into_iter().map(|(index, _)| index).collect();
        kept.sort_unstable();
        let mut candidates = Vec::new();
        for index in kept {
            let start = index.checked_mul(per_group).ok_or_else(|| {
                CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow)
            })?;
            let stop = start.checked_add(per_group).ok_or_else(|| {
                CollectiveError::new(CollectiveErrorKind::CollectiveArithmeticOverflow)
            })?;
            let block = row.get(start..stop).ok_or_else(|| {
                CollectiveError::new(CollectiveErrorKind::ExpertGroupsDoNotDivide {
                    experts,
                    groups,
                })
            })?;
            candidates.extend_from_slice(block);
        }
        Ok(candidates)
    }

    /// The router weights over the selected set.
    fn normalize(
        &self,
        selected: &[(ExpertId, f32)],
        token: u32,
    ) -> CollectiveResult<BTreeMap<ExpertId, f32>> {
        let mut weights = BTreeMap::new();
        match self.normalization {
            Normalization::SoftmaxOverSelected => {
                let mut highest = f32::NEG_INFINITY;
                for (_, score) in selected {
                    if *score > highest {
                        highest = *score;
                    }
                }
                // Summed in ascending expert id, not in selection order, so the denominator does
                // not depend on which expert happened to win.
                let mut ordered: Vec<(ExpertId, f32)> = selected.to_vec();
                ordered.sort_by_key(|(expert, _)| *expert);
                let mut total = 0.0_f32;
                let mut exponentials = Vec::with_capacity(ordered.len());
                for (expert, score) in &ordered {
                    let value = (*score - highest).exp();
                    total += value;
                    exponentials.push((*expert, value));
                }
                if total == 0.0 || !total.is_finite() {
                    return Err(CollectiveError::new(
                        CollectiveErrorKind::RouterNormalizationDegenerate { token },
                    ));
                }
                for (expert, value) in exponentials {
                    let weight = value / total;
                    if !weight.is_finite() {
                        return Err(CollectiveError::new(
                            CollectiveErrorKind::NonFiniteRouterWeight {
                                token,
                                expert: expert.get(),
                            },
                        ));
                    }
                    weights.insert(expert, weight);
                }
            }
            Normalization::Sigmoid => {
                for (expert, score) in selected {
                    let weight = 1.0_f32 / (1.0_f32 + (-score).exp());
                    if !weight.is_finite() {
                        return Err(CollectiveError::new(
                            CollectiveErrorKind::NonFiniteRouterWeight {
                                token,
                                expert: expert.get(),
                            },
                        ));
                    }
                    weights.insert(*expert, weight);
                }
            }
        }
        Ok(weights)
    }

    /// The order the selected experts are offered capacity in.
    ///
    /// This is where [`DeterministicTieBreak`] earns its place. Capacity is filled in this order,
    /// so the two variants are not two spellings of one behaviour: under capacity pressure they
    /// admit different assignments, and the test that shuffles the input proves neither depends on
    /// the order the caller happened to hand the tokens over in.
    fn dispatch_order(&self, selected: &[(ExpertId, f32)]) -> CollectiveResult<Vec<ExpertId>> {
        let mut order: Vec<(ExpertId, f32)> = selected.to_vec();
        match self.tie_break {
            DeterministicTieBreak::LowestIndex => {
                order.sort_by_key(|(expert, _)| *expert);
            }
            DeterministicTieBreak::HighestScoreThenLowestIndex => {
                order.sort_by(|left, right| {
                    right
                        .1
                        .total_cmp(&left.1)
                        .then_with(|| left.0.cmp(&right.0))
                });
            }
            // Required by the compiler because the upstream enum is `#[non_exhaustive]`. A
            // tie-break rule this build does not implement is a refusal: the card's whole point is
            // that two runs of one request must select the same experts.
            _rule_this_build_does_not_implement => {
                return Err(CollectiveError::new(CollectiveErrorKind::UnknownTieBreak));
            }
        }
        Ok(order.into_iter().map(|(expert, _)| expert).collect())
    }
}

/// Refuses an overflow policy this build does not implement.
///
/// `ExpertOverflowPolicy` is `#[non_exhaustive]` in `tenta-ir`, which means a variant can be added
/// there and reach this build. It reaches it as a refusal.
fn admit_overflow(policy: ExpertOverflowPolicy) -> CollectiveResult<ExpertOverflowPolicy> {
    match policy {
        ExpertOverflowPolicy::Drop
        | ExpertOverflowPolicy::RouteToShared
        | ExpertOverflowPolicy::Fail => Ok(policy),
        _policy_this_build_does_not_implement => Err(CollectiveError::new(
            CollectiveErrorKind::UnknownOverflowPolicy,
        )),
    }
}

/// Refuses a tie-break rule this build does not implement.
fn admit_tie_break(rule: DeterministicTieBreak) -> CollectiveResult<DeterministicTieBreak> {
    match rule {
        DeterministicTieBreak::LowestIndex | DeterministicTieBreak::HighestScoreThenLowestIndex => {
            Ok(rule)
        }
        _rule_this_build_does_not_implement => {
            Err(CollectiveError::new(CollectiveErrorKind::UnknownTieBreak))
        }
    }
}

/// Refuses a capacity policy this build does not implement.
fn admit_capacity(policy: ExpertCapacityPolicy) -> CollectiveResult<ExpertCapacityPolicy> {
    match policy {
        ExpertCapacityPolicy::Unbounded | ExpertCapacityPolicy::Factor { .. } => Ok(policy),
        _policy_this_build_does_not_implement => Err(CollectiveError::new(
            CollectiveErrorKind::UnknownCapacityPolicy,
        )),
    }
}
