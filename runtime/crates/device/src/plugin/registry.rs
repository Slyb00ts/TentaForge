// =============================================================================
// File: registry.rs
// Description: The registration check. A capability without its group, a capability without the
//              function it names, and a group nothing admits are all refused here — once, before
//              anything is called.
// =============================================================================

//! Chapter 11's capability verifier answers "did anybody confirm this". This is the same question
//! asked of a function table: *the declaration says the path is there — is it?*
//!
//! It happens at registration and nowhere else. The alternative — checking at the call site — is
//! the failure mode the card names: a planner commits to a path, the path is activated, and only
//! then does a function answer `Unsupported`. By that point a plan exists that assumed otherwise.

use crate::DeviceCapabilities;
use crate::compliance::{ComplianceScope, ComplianceScopeFlags, ConfirmedScopes};
use crate::descriptor::AdapterClass;
use crate::interop::InteropCapability;
use crate::plugin::api::{CapabilityBlobRepr, PluginTables};
use crate::plugin::error::{PluginRefusal, PluginResult};
use crate::plugin::groups::{CapabilityPredicate, FunctionGroup, PLUGIN_FUNCTION_GROUPS};
use crate::plugin::lifecycle::LifecycleHandle;
use crate::plugin::negotiation::{AllowlistedProfile, NegotiationOfferRepr, ProfileAllowlist};
use crate::plugin::version::{DeclaredExtension, admit_extension};

/// Every presence predicate, in the order their flags are assigned.
///
/// One name for [`CapabilityPredicate::ALL`], kept because the registry, the conformance suite,
/// the contract artifact and the integration test all read it under this name. It is an alias and
/// not a second list: a predicate cannot be in one and out of the other.
pub const CAPABILITY_PREDICATES: [CapabilityPredicate; CapabilityPredicate::ALL.len()] =
    CapabilityPredicate::ALL;

/// Which presence predicates a declaration satisfies.
///
/// A set rather than the capabilities themselves: what the registry needs is the answer to the
/// questions the ABI has a flag for, and carrying the whole declaration into the check would let
/// the check ask one the ABI cannot carry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PredicateSet(u128);

impl PredicateSet {
    #[must_use]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[must_use]
    pub const fn with(mut self, predicate: CapabilityPredicate) -> Self {
        self.0 |= predicate.mask();
        self
    }

    #[must_use]
    pub const fn holds(self, predicate: CapabilityPredicate) -> bool {
        self.0 & predicate.mask() != 0
    }

    /// Every bit, both blob words as one number (ABI 87: 128 bits).
    #[must_use]
    pub const fn bits(self) -> u128 {
        self.0
    }

    /// Bits 0 to 63, `CapabilityBlobRepr::predicates`.
    #[must_use]
    pub const fn low(self) -> u64 {
        self.0 as u64
    }

    /// Bits 64 to 127, `CapabilityBlobRepr::predicates_high` (ABI 87).
    #[must_use]
    pub const fn high(self) -> u64 {
        (self.0 >> 64) as u64
    }

    /// Reads a set back off the wire, refusing a bit this build has no predicate for.
    ///
    /// An unknown bit is not ignored: it is a declaration this build cannot evaluate, and a
    /// registry that dropped it would admit a plugin on the strength of a capability it does not
    /// understand. Either word's unknown bits are refused alike (ABI 87).
    pub fn from_bits(bits: u128) -> PluginResult<Self> {
        let known = CAPABILITY_PREDICATES
            .iter()
            .fold(0_u128, |mask, predicate| mask | predicate.mask());
        if bits & !known != 0 {
            return Err(PluginRefusal::UnknownVariant {
                subject: crate::plugin::error::VariantSubject::CapabilityPredicate,
            });
        }
        Ok(Self(bits))
    }

    /// Reads a blob's two words back as a set, refusing an unknown bit in either (ABI 87).
    pub fn of_blob(blob: &CapabilityBlobRepr) -> PluginResult<Self> {
        Self::from_bits(blob.predicate_bits())
    }
}

/// Reads the presence predicates off what an adapter actually declared.
///
/// This is the bridge between chapter 11's capability model and chapter 34's presence column, and
/// it is the only place the two meet. Every arm is a sentence of the presence column, and none of
/// them is a heuristic: each reads a field the adapter filled in.
///
/// The dispatch is an exhaustive `match` over [`CapabilityPredicate`] rather than a run of `if`
/// statements, and that is the third of the three bindings F-S2 asked for: a predicate added to the
/// enum fails to compile *here* until somebody says what declares it. A run of `if`s would have
/// compiled and answered "not declared" forever.
#[must_use]
pub fn predicates_of(
    capabilities: &DeviceCapabilities,
    scopes: &ConfirmedScopes,
    adapter_class: &AdapterClass,
    interop: &[InteropCapability],
) -> PredicateSet {
    let mut set = PredicateSet::empty();
    for predicate in CAPABILITY_PREDICATES {
        if declares(predicate, capabilities, scopes, adapter_class, interop) {
            set = set.with(predicate);
        }
    }
    set
}

/// Whether one declaration satisfies one predicate.
fn declares(
    predicate: CapabilityPredicate,
    capabilities: &DeviceCapabilities,
    scopes: &ConfirmedScopes,
    adapter_class: &AdapterClass,
    interop: &[InteropCapability],
) -> bool {
    match predicate {
        CapabilityPredicate::MemoryAndCopy => scopes.confirms(&ComplianceScope::MemoryAndCopy),
        CapabilityPredicate::AnyCoreInference => scopes.confirms_any_core_inference(),
        // `is_durable()`, not `!= None`. The predicate is named `durable-attempt-query`, and
        // `AttemptRecoveryAssurance` has a third value — `BestEffort`, documented as an answer a
        // caller must treat as ambiguous. `!= None` admitted it as durable, which is the opposite
        // of what the backend declared.
        CapabilityPredicate::DurableAttemptQuery => {
            capabilities.attempt_recovery.query.is_durable()
        }
        CapabilityPredicate::StateBinding => {
            capabilities.state_binding.external_state
                || capabilities.state_binding.block_addressable_state
        }
        CapabilityPredicate::StateEncoding => {
            !capabilities.state_encoding.supported_profiles.is_empty()
        }
        CapabilityPredicate::StateTiering => !capabilities.state_tiering.tiers.is_empty(),
        CapabilityPredicate::PersistentTier => {
            capabilities.state_tiering.tiers.iter().any(|tier| {
                matches!(
                    tier,
                    crate::state::StateTierKind::LocalPersistent
                        | crate::state::StateTierKind::RemotePersistent
                )
            })
        }
        CapabilityPredicate::BatchMutation => !capabilities.batch_mutation.safe_points.is_empty(),
        CapabilityPredicate::ManagedGraphAdapter => adapter_class.is_managed_graph(),
        CapabilityPredicate::DistributedOrInterop => {
            scopes.confirms(&ComplianceScope::Distributed) || !interop.is_empty()
        }
        // The second half of chapter 34's two compound presence conditions. Memory functions need
        // memory to allocate out of, and the queues/events group needs a queue to raise events on;
        // both were being granted on `MemoryAndCopy` alone.
        CapabilityPredicate::MemoryCapabilities => {
            capabilities.limits.total_memory_bytes > 0
                && capabilities.limits.max_allocation_bytes > 0
        }
        // Same question, and this is the predicate that makes `dispatch_deduplicated` a *required*
        // function. A backend whose dedupe answer is ambiguous has no deduplicating dispatch to
        // require.
        CapabilityPredicate::DurableAttemptDedupe => {
            capabilities.attempt_recovery.dedupe.is_durable()
        }
        CapabilityPredicate::ModelArtifactLoad => capabilities.model_artifact_load,
        CapabilityPredicate::OpenedDeviceIdentity => capabilities.opened_device_identity,
        CapabilityPredicate::ModelExecutionState => capabilities.model_execution_state,
        CapabilityPredicate::ServingSupport => capabilities.serving_support,
        CapabilityPredicate::ModelStepRows => capabilities.model_step_rows,
        CapabilityPredicate::PlacementCapabilities => capabilities.placement_capabilities,
        CapabilityPredicate::WeightStreaming => capabilities.weight_streaming,
        CapabilityPredicate::ModelEncode => capabilities.model_encode,
        // The mean is an output of the encode word, so it is declared only with the word.
        CapabilityPredicate::ModelEncodeMean => {
            capabilities.model_encode && capabilities.model_encode_mean
        }
        CapabilityPredicate::ModelEncodeFirst => {
            capabilities.model_encode && capabilities.model_encode_first
        }
        // ADR-0045: tensor bytes are little-endian and ABI 18 defines no conversion, so a
        // big-endian build never declares the group, whatever its backend says.
        CapabilityPredicate::TensorGraph => {
            capabilities.tensor_graph && cfg!(target_endian = "little")
        }
        CapabilityPredicate::SpeculativeVerify => capabilities.speculative_verify,
        // Drafting proposes what the verify word checks, so it is declared only with that word.
        CapabilityPredicate::SpeculativeDraft => {
            capabilities.speculative_verify && capabilities.speculative_draft
        }
        CapabilityPredicate::DeviceSpan => capabilities.device_span,
        CapabilityPredicate::ComputePrecision => capabilities.compute_precision,
        CapabilityPredicate::TensorSpan => capabilities.tensor_span,
        CapabilityPredicate::TensorComposition => capabilities.tensor_composition,
        CapabilityPredicate::TensorExchange => capabilities.tensor_exchange,
        CapabilityPredicate::CacheSharing => capabilities.cache_sharing,
        CapabilityPredicate::RecurrentSnapshots => capabilities.recurrent_snapshots,
        CapabilityPredicate::PrefixTransfer => capabilities.prefix_transfer,
        CapabilityPredicate::BatchedPrefill => capabilities.batched_prefill,
        CapabilityPredicate::SpeechWindow => capabilities.speech_window,
        CapabilityPredicate::GreedyRows => capabilities.greedy_rows,
        CapabilityPredicate::SpeechSynthesis => capabilities.speech_synthesis,
        CapabilityPredicate::AsyncStep => capabilities.async_step,
        CapabilityPredicate::TowerAttachment => capabilities.tower_attachment,
        CapabilityPredicate::SharedGraphWeights => capabilities.shared_graph_weights,
        CapabilityPredicate::SeatLifecycle => capabilities.seat_lifecycle,
        CapabilityPredicate::RefusalReason => capabilities.refusal_reason,
        CapabilityPredicate::SpeechBatch => capabilities.speech_batch,
        CapabilityPredicate::ChainedGreedy => capabilities.chained_greedy,
        // A chained pick is a chained greedy step with a sampled word's draw: declared only beside both (ABI 70).
        CapabilityPredicate::ChainedSampled => {
            capabilities.chained_sampled && capabilities.chained_greedy && capabilities.sampled_rows
        }
        // A capped pick is a sampled pick: declared only beside it (ABI 71).
        CapabilityPredicate::SampledSoftCap => {
            capabilities.sampled_soft_cap && capabilities.sampled_rows
        }
        // A handle at its own end is a group 28 handle: declared only beside that group (ABI 73).
        CapabilityPredicate::PrefixAtOwnEnd => {
            capabilities.prefix_at_own_end && capabilities.cache_sharing
        }
        // A run of prompt chunks is group 31's chunks of one seat: declared only beside it (ABI 72).
        CapabilityPredicate::PromptChunkRun => {
            capabilities.prompt_chunk_run && capabilities.batched_prefill
        }
        // A lent region is a group 44 region: declared only beside it (ABI 76).
        CapabilityPredicate::RegionLending => {
            capabilities.region_lending && capabilities.prefix_transfer_async
        }
        // A step's side rows are the step's input: declared only beside the step word (ABI 78).
        // A speech model's seats are group 15's, handed out by the seat lifecycle words (ABI 87).
        CapabilityPredicate::SpeechPatches => {
            capabilities.speech_patches
                && capabilities.model_artifact_load
                && capabilities.model_execution_state
                && capabilities.seat_lifecycle
        }
        CapabilityPredicate::StepSideRows => {
            capabilities.step_side_rows && capabilities.model_step_rows
        }
        // Side rows behind a chained call are both words' (ABI 79).
        CapabilityPredicate::SideRowsBehind => {
            capabilities.side_rows_behind
                && capabilities.step_side_rows
                && capabilities.model_step_rows
                && capabilities.chained_greedy
        }
        // The greedy verify word answers what the verify word checks, in the group that answers
        // picks: declared only with both (ABI 33).
        CapabilityPredicate::GreedyVerify => {
            capabilities.greedy_verify
                && capabilities.greedy_rows
                && capabilities.speculative_verify
        }
        // Weights placed by unit are placed beside the layer tiers of group 19, whose words they
        // join: declared only with weight streaming (ABI 47).
        CapabilityPredicate::UnitTiers => capabilities.unit_tiers && capabilities.weight_streaming,
        // A seat image is taken from and written into the seats the lifecycle group hands out, in
        // group 30's windows: declared only with both (ABI 49).
        CapabilityPredicate::SeatImage => {
            capabilities.seat_image && capabilities.seat_lifecycle && capabilities.prefix_transfer
        }
        // The one-budget pool hands its records out at `acquire_seat` and is priced by the plan's `pool-accounting` role:
        // declared only with the lifecycle group and the compute-precision group (ABI 50).
        // A pin orders the moves of the seats the lifecycle group hands out: declared only with it (ABI 53).
        CapabilityPredicate::SeatPin => capabilities.seat_pin && capabilities.seat_lifecycle,
        // An asynchronous move moves group 30's images: declared only with it (ABI 54).
        CapabilityPredicate::PrefixTransferAsync => {
            capabilities.prefix_transfer_async && capabilities.prefix_transfer
        }
        // A spill on the host's word moves a seat the lifecycle group handed out into the store beside the one budget
        // (ABI 56).
        CapabilityPredicate::SeatSpill => {
            capabilities.seat_spill && capabilities.seat_lifecycle && capabilities.one_budget_pool
        }
        // A stage's working set is priced under a plan, for a span (ABI 56).
        CapabilityPredicate::StageWorkingSet => {
            capabilities.stage_working_set
                && capabilities.device_span
                && capabilities.compute_precision
        }
        // A prefix spill moves a handle group 28 published into the store beside the one budget (ABI 59).
        CapabilityPredicate::PrefixSpill => {
            capabilities.prefix_spill && capabilities.cache_sharing && capabilities.one_budget_pool
        }
        // The disk directory is set on a load group 13 began: declared only with it (ABI 66).
        CapabilityPredicate::DiskDirectory => {
            capabilities.disk_directory && capabilities.model_artifact_load
        }
        // Graph calls in flight name a graph's seat: declared only beside the graph group and its load (ABI 67).
        CapabilityPredicate::TensorGraphAsync => {
            capabilities.tensor_graph_async
                && capabilities.tensor_graph
                && capabilities.model_artifact_load
                && cfg!(target_endian = "little")
        }
        CapabilityPredicate::OneBudgetPool => {
            capabilities.one_budget_pool
                && capabilities.seat_lifecycle
                && capabilities.compute_precision
        }
        // A sampled word answers what the greedy words answer, a pick in place of a row, for a
        // step and for a verify run: declared only with both greedy words (ABI 45).
        // Rejection sampling judges a drawn draft: declared only beside the sampled words, the
        // verify word and the drafter's words (ABI 46).
        CapabilityPredicate::SpeculativeSampling => {
            capabilities.speculative_sampling
                && capabilities.sampled_rows
                && capabilities.speculative_verify
                && capabilities.speculative_draft
        }
        CapabilityPredicate::SampledRows => {
            capabilities.sampled_rows
                && capabilities.greedy_rows
                && capabilities.greedy_verify
                && capabilities.speculative_verify
        }
    }
}

/// What a plugin offers, as one value the registry can refuse.
#[derive(Clone, Copy, Debug)]
pub struct PluginDeclaration<'plugin> {
    tables: &'plugin PluginTables,
    predicates: PredicateSet,
    extensions: &'plugin [DeclaredExtension],
    offers: &'plugin [NegotiationOfferRepr],
    scopes: ComplianceScopeFlags,
}

impl<'plugin> PluginDeclaration<'plugin> {
    #[must_use]
    pub const fn new(
        tables: &'plugin PluginTables,
        predicates: PredicateSet,
        extensions: &'plugin [DeclaredExtension],
    ) -> Self {
        Self {
            tables,
            predicates,
            extensions,
            offers: &[],
            scopes: ComplianceScopeFlags::empty(),
        }
    }

    /// The compliance scopes this plugin's adapter confirmed.
    ///
    /// Separate from the predicates because they answer different questions: a predicate says which
    /// *function group* is present, a scope says what chapter 11 says the backend is compliant
    /// *for*. `CapabilityBlobRepr` has carried a field for the second since the ABI existed and the
    /// registry filled it with a literal zero, so a planner asking a plugin what it can do learned
    /// nothing about compliance at all (`evidence/TF-P02-028/abi-gaps.md`, G10).
    #[must_use]
    pub const fn with_scopes(mut self, scopes: ComplianceScopeFlags) -> Self {
        self.scopes = scopes;
        self
    }

    /// The static schema/profile patterns this plugin offers to negotiate.
    ///
    /// Chapter 34: "The plugin negotiates static schema/profile patterns and versioned semantic
    /// registry entries, not dynamic `StateEncodingInstanceId`s." The offers are checked at
    /// registration, against the host's allowlist, for the same reason every other capability
    /// refusal happens there: a plan must not be able to commit to a profile nobody allowed.
    #[must_use]
    pub const fn with_offers(mut self, offers: &'plugin [NegotiationOfferRepr]) -> Self {
        self.offers = offers;
        self
    }

    #[must_use]
    pub const fn offers(&self) -> &'plugin [NegotiationOfferRepr] {
        self.offers
    }

    #[must_use]
    pub const fn tables(&self) -> &'plugin PluginTables {
        self.tables
    }

    #[must_use]
    pub const fn predicates(&self) -> PredicateSet {
        self.predicates
    }

    /// The capability blob this declaration crosses as.
    #[must_use]
    pub fn blob(&self) -> CapabilityBlobRepr {
        CapabilityBlobRepr {
            struct_size: std::mem::size_of::<CapabilityBlobRepr>(),
            predicates: self.predicates.low(),
            predicates_high: self.predicates.high(),
            compliance_scopes: self.scopes.bits(),
            reserved: 0,
        }
    }
}

/// A plugin that passed registration.
///
/// It owns the lifecycle, because the two are the same object's two halves: what was admitted, and
/// how it is allowed to go away.
#[derive(Debug)]
pub struct RegisteredPlugin {
    tables: PluginTables,
    predicates: PredicateSet,
    lifecycle: LifecycleHandle,
    generation: u64,
}

impl RegisteredPlugin {
    #[must_use]
    pub const fn predicates(&self) -> PredicateSet {
        self.predicates
    }

    /// The lifecycle of this registration, shared with every adapter it hands out.
    #[must_use]
    pub fn lifecycle(&self) -> LifecycleHandle {
        self.lifecycle.clone()
    }

    /// The adapter for this registration.
    ///
    /// The only way to an adapter that answers for a *registered* plugin: it carries the
    /// registration's generation and its lifecycle, so a call made while the backend is draining is
    /// refused with `Status::DRAINING` rather than served. `InProcessAdapter::new` still exists for
    /// the worker process, which hosts the plugin on the other side of a bridge and whose lifecycle
    /// is the core's, not its own.
    pub fn host(
        &self,
        retention_policy: crate::plugin::session::EventRetentionPolicy,
    ) -> PluginResult<crate::plugin::session::RegisteredHost> {
        let adapter = crate::plugin::hosting::InProcessAdapter::registered(
            self.tables,
            self.generation,
            self.lifecycle.clone(),
        )?;
        Ok(crate::plugin::session::RegisteredHost::from_adapter(
            adapter,
            self.generation,
            retention_policy,
        ))
    }

    /// The generation every handle and callback of this registration carries.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Whether a group may be called at all on this plugin.
    #[must_use]
    pub fn admits(&self, group: FunctionGroup) -> bool {
        group
            .presence()
            .holds_for(|predicate| self.predicates.holds(predicate))
    }
}

/// Retains registration and host construction in the original caller's destination.
pub struct HostedBackendConstruction {
    plugin: Option<RegisteredPlugin>,
    host: Option<crate::plugin::session::RegisteredHost>,
    session: Option<crate::plugin::session::OriginalSourceRegistrationFrame>,
    registration_entered: bool,
    registration_returned: bool,
    hosting_entered: bool,
    hosting_returned: bool,
    host_transferred: bool,
    first_cause: Option<PluginRefusal>,
    replay: bool,
}

impl HostedBackendConstruction {
    #[must_use]
    pub const fn prepare() -> Self {
        Self {
            plugin: None,
            host: None,
            session: None,
            registration_entered: false,
            registration_returned: false,
            hosting_entered: false,
            hosting_returned: false,
            host_transferred: false,
            first_cause: None,
            replay: false,
        }
    }

    pub fn register(
        &mut self,
        registry: &mut AdapterRegistry,
        declaration: &PluginDeclaration<'_>,
    ) {
        if self.first_cause.is_some() || self.replay {
            return;
        }
        if self.registration_entered {
            self.replay = true;
            return;
        }
        self.registration_entered = true;
        match registry.register(declaration) {
            Ok(original) => self.plugin = Some(original),
            Err(cause) => self.first_cause = Some(cause),
        }
        self.registration_returned = true;
    }

    pub fn host(&mut self, retention: crate::plugin::session::EventRetentionPolicy) {
        if self.first_cause.is_some() || self.replay {
            return;
        }
        if self.hosting_entered || !self.registration_returned {
            self.replay = true;
            return;
        }
        let Some(plugin) = self.plugin.as_ref() else {
            self.replay = true;
            return;
        };
        self.hosting_entered = true;
        match plugin.host(retention) {
            Ok(original) => self.host = Some(original),
            Err(cause) => self.first_cause = Some(cause),
        }
        self.hosting_returned = true;
    }

    #[must_use]
    pub fn cause(&self) -> Option<&PluginRefusal> {
        self.first_cause.as_ref()
    }

    #[must_use]
    pub fn replayed(&self) -> bool {
        self.replay
    }

    #[must_use]
    pub fn plugin(&self) -> Option<&RegisteredPlugin> {
        self.plugin.as_ref()
    }

    pub fn take_host(&mut self) -> Option<crate::plugin::session::RegisteredHost> {
        if self.first_cause.is_some()
            || self.replay
            || !self.hosting_returned
            || self.host_transferred
        {
            return None;
        }
        let original = self.host.as_ref()?;
        self.session = Some(original.original_source_registration());
        self.host_transferred = true;
        self.host.take()
    }
}

/// Registers plugins, and refuses them.
#[derive(Debug, Default)]
pub struct AdapterRegistry {
    next_generation: u64,
    allowlist: ProfileAllowlist,
}

impl AdapterRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self {
            next_generation: 1,
            allowlist: ProfileAllowlist::new(),
        }
    }

    /// Adds one profile this host will negotiate.
    ///
    /// The allowlist is the host's, which is the whole point: a plugin cannot widen it by offering
    /// more, and an empty allowlist negotiates nothing rather than everything.
    pub fn allow_profile(&mut self, profile: AllowlistedProfile) {
        self.allowlist.allow(profile);
    }

    #[must_use]
    pub const fn allowlist(&self) -> &ProfileAllowlist {
        &self.allowlist
    }

    /// Admits a plugin, or names what is wrong with it.
    ///
    /// The order matters and is the order of what can be trusted: the version and the sizes first,
    /// because nothing else may be read until the layouts agree; then the extensions, which are
    /// refusable without touching the rest; then the groups against the declared capabilities; then
    /// the functions inside the groups that are present.
    pub fn register(
        &mut self,
        declaration: &PluginDeclaration<'_>,
    ) -> PluginResult<RegisteredPlugin> {
        let tables = declaration.tables();
        tables.admit()?;
        for extension in declaration.extensions {
            admit_extension(*extension)?;
        }

        for entry in PLUGIN_FUNCTION_GROUPS {
            let group = entry.group();
            let expected = entry
                .presence()
                .holds_for(|predicate| declaration.predicates.holds(predicate));
            let offered = tables.offers(group)?;
            match (expected, offered) {
                (true, false) => {
                    return Err(PluginRefusal::CapabilityWithoutGroup {
                        group,
                        capability: entry.presence().describe(),
                    });
                }
                // A group nothing admits is refused rather than ignored: an offered group is a
                // path, and a path no capability gates is a path nothing decided to allow.
                (false, true) => return Err(PluginRefusal::GroupWithoutCapability { group }),
                (false, false) => continue,
                (true, true) => {}
            }

            let capability = entry.presence().describe();
            for function in entry.functions() {
                if function.is_optional() {
                    continue;
                }
                // A function whose own predicate is narrower than its group's is mandatory only
                // when that predicate holds. `dispatch_deduplicated` is the case chapter 34 names:
                // required at query+dedupe, and legally a null pointer at query-only.
                if let Some(narrower) = function.required_when()
                    && !declaration.predicates.holds(narrower)
                {
                    continue;
                }
                match tables.present(*function)? {
                    Some(true) => {}
                    // A null pointer where the capability names a function. This is the refusal the
                    // card is about: it happens here, at registration, not at the first call.
                    Some(false) | None => {
                        return Err(PluginRefusal::CapabilityWithoutFunction {
                            group,
                            function: *function,
                            capability,
                        });
                    }
                }
            }
        }

        // Negotiation, last: a plugin whose tables are wrong is refused before its offers are
        // read at all. Every offer has to be a pattern this host allowlisted, in full identity —
        // and a dynamic instance id is refused by `admit` rather than allowlisted away.
        for offer in declaration.offers {
            self.allowlist.admit(offer)?;
        }

        let generation = self.next_generation;
        self.next_generation = self.next_generation.saturating_add(1);
        Ok(RegisteredPlugin {
            tables: *tables,
            predicates: declaration.predicates,
            lifecycle: LifecycleHandle::active(),
            generation,
        })
    }

    /// The generation a restarted worker's registration will carry.
    ///
    /// Monotonic and never reused: a generation that came back would un-fence every handle of the
    /// incarnation that held it.
    #[must_use]
    pub const fn next_generation(&self) -> u64 {
        self.next_generation
    }
}

#[cfg(all(test, feature = "fixture"))]
mod hosted_construction_tests {
    use super::*;
    use crate::plugin::conformance::ConformanceWorld;
    use crate::plugin::fixture;
    use crate::plugin::session::EventRetentionPolicy;
    use std::num::NonZeroUsize;

    fn retention() -> EventRetentionPolicy {
        EventRetentionPolicy::new(NonZeroUsize::new(8).expect("eight event records"))
    }

    #[test]
    fn actual_registration_refusal_remains_first_through_host_attempt_and_reentry() {
        let _lock = fixture::behaviour_lock();
        fixture::configure(fixture::Behaviour::conforming());
        let mut tables = fixture::conforming_tables();
        tables.struct_size = 0;
        let predicates = PredicateSet::from_bits(ConformanceWorld::fixed().expected_predicates)
            .expect("known predicates");
        let declaration = PluginDeclaration::new(&tables, predicates, &[]);
        let mut registry = AdapterRegistry::new();
        let mut original = HostedBackendConstruction::prepare();
        original.register(&mut registry, &declaration);
        assert!(matches!(
            original.cause(),
            Some(PluginRefusal::StructSizeMismatch { .. })
        ));
        let first = original.cause().expect("actual registration refusal") as *const PluginRefusal;
        original.host(retention());
        original.register(&mut registry, &declaration);
        assert_eq!(
            first,
            original.cause().expect("retained first refusal") as *const PluginRefusal
        );
        assert!(original.plugin().is_none());
        assert!(!original.hosting_entered);
        assert!(original.take_host().is_none());
    }

    #[test]
    fn host_refusal_preserves_original_registered_plugin_and_raw_cause() {
        let _lock = fixture::behaviour_lock();
        fixture::configure(fixture::Behaviour::conforming());
        let tables = fixture::conforming_tables();
        let predicates = PredicateSet::from_bits(ConformanceWorld::fixed().expected_predicates)
            .expect("known predicates");
        let declaration = PluginDeclaration::new(&tables, predicates, &[]);
        let mut registry = AdapterRegistry::new();
        let mut original = HostedBackendConstruction::prepare();
        original.register(&mut registry, &declaration);
        let plugin = original.plugin.as_mut().expect("registered fixture plugin");
        let generation = plugin.generation();
        plugin.tables.struct_size = 0;
        original.host(retention());
        assert!(matches!(
            original.cause(),
            Some(PluginRefusal::StructSizeMismatch { .. })
        ));
        assert_eq!(
            original
                .plugin()
                .expect("original plugin retained")
                .generation(),
            generation
        );
        let first = original.cause().expect("actual host refusal") as *const PluginRefusal;
        original.host(retention());
        assert_eq!(
            first,
            original.cause().expect("retained host refusal") as *const PluginRefusal
        );
        assert!(original.hosting_entered && original.hosting_returned);
        assert!(original.take_host().is_none());
    }
}
