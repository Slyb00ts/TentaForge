// =============================================================================
// File: bindings.rs
// Description: What one execution binds to, and the boundary that says whose each resource is.
// Example: ExecutionBindings::bind(&schema, &draft, &registry, admissions)?
// =============================================================================

//! Chapter 22 puts the ownership boundary at the request slot: every input, output, field, adapter
//! and logical state belongs to exactly one slot and to that slot's security context. Model
//! resources are immutable and shared; everything a request typed is not.
//!
//! That is what [`ExecutionBindings::bind`] checks, and the order of the checks is part of it. The
//! schema hash comes first, because a field name means nothing until the schema is the right one.
//! Field completeness comes next, because a missing field is a different fix from a wrong one.
//! Ownership comes after that, and the aliasing rules last, because two fields cannot be checked
//! for aliasing until it is known which slots they belong to.
//!
//! ## Modality neutrality, again
//!
//! There is no field here for token identifiers, sequence lengths, positions, a diffusion timestep
//! or image patches. They are [`BoundField`]s named by the schema. A struct field for any of them
//! would be the point at which adding a modality means editing this file.

pub use crate::authorization::{SlotAdmission, SlotOperationKind};
use crate::batch::{BatchIndexBinding, RequestSlotIndex};
use crate::error::{ExecutorRefusal, ExecutorResult};
use crate::identity::RequestSlotLeaseId;
use crate::slot::{RequestSlotId, RequestSlotLease, SlotGeneration, SlotRegistry};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use tenta_core_types::{ContentHash, RequestId, SecurityContextId, TenantId};
use tenta_core_types::{RevocationEpoch, SecureTimestamp};
use tenta_ir::StateSlot;
use tenta_plan::binding::{BindingFieldKind, BindingSchema};
use tenta_plan::constraint::StateRepresentationConstraint;
use tenta_tensor::AccessMode;

/// The runtime identity of one logical state.
///
/// Carried, never interpreted. What a logical state *is* — its versions, its representations, its
/// lineage — belongs to `tenta-state`, and this crate holds the number so a binding can name one
/// without the executor growing an opinion about it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LogicalStateRef(std::num::NonZeroU64);

impl LogicalStateRef {
    pub fn new(raw: u64) -> ExecutorResult<Self> {
        std::num::NonZeroU64::new(raw)
            .map(Self)
            .ok_or(ExecutorRefusal::ZeroIdentity {
                kind: crate::identity::ExecutorIdentityKind::LogicalState,
            })
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for LogicalStateRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "logical state {}", self.0.get())
    }
}

/// The security scope one logical state belongs to.
///
/// Carried for the same reason [`LogicalStateRef`] is: `tenta-state` owns what a scope *means* —
/// its `resolvable_by` refuses a resolution outside the `(tenant, scope)` envelope and never
/// widens one — and the executor holds the number so a binding can name the envelope without this
/// crate depending on the state runtime.
///
/// Named `Ref` rather than `Id` on purpose: `tenta_state::identity::SecurityScopeId` is the
/// definition, and a second type spelled the same way is how this tree already ended up with two
/// `StateReadLease`s.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SecurityScopeRef(std::num::NonZeroU64);

impl SecurityScopeRef {
    pub fn new(raw: u64) -> ExecutorResult<Self> {
        std::num::NonZeroU64::new(raw)
            .map(Self)
            .ok_or(ExecutorRefusal::ZeroIdentity {
                kind: crate::identity::ExecutorIdentityKind::SecurityScope,
            })
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for SecurityScopeRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "security scope {}", self.0.get())
    }
}

/// A run of memory a field names.
///
/// Enough to answer one question — do two fields name overlapping bytes — and nothing more. There
/// is no pointer here and no device address: the executor compares regions, and what the addresses
/// are is the memory runtime's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResourceRegion {
    buffer: u64,
    offset: u64,
    length: u64,
}

impl ResourceRegion {
    #[must_use]
    pub const fn new(buffer: u64, offset: u64, length: u64) -> Self {
        Self {
            buffer,
            offset,
            length,
        }
    }

    #[must_use]
    pub const fn buffer(self) -> u64 {
        self.buffer
    }

    #[must_use]
    pub const fn offset(self) -> u64 {
        self.offset
    }

    #[must_use]
    pub const fn length(self) -> u64 {
        self.length
    }

    /// Whether the two name any byte in common.
    #[must_use]
    pub const fn overlaps(self, other: Self) -> bool {
        if self.buffer != other.buffer {
            return false;
        }
        let self_end = self.offset.saturating_add(self.length);
        let other_end = other.offset.saturating_add(other.length);
        self.offset < other_end && other.offset < self_end
    }
}

/// One field of the schema, filled in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundField {
    name: String,
    region: ResourceRegion,
    access: AccessMode,
}

impl BoundField {
    #[must_use]
    pub fn new(name: &str, region: ResourceRegion, access: AccessMode) -> Self {
        Self {
            name: name.to_owned(),
            region,
            access,
        }
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub const fn region(&self) -> ResourceRegion {
        self.region
    }

    #[must_use]
    pub const fn access(&self) -> AccessMode {
        self.access
    }
}

/// The immutable model resources an execution reads.
///
/// Shared by the whole batch, and immutable — which is what makes sharing them safe. A writable
/// model resource would be a resource two requests write, and there is no access mode here to
/// declare one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelSnapshotBinding {
    weights: ContentHash,
    snapshot: ContentHash,
}

/// The immutable security claims carried by one occupied request slot.
///
/// This is descriptive data owned by the executor boundary. It cannot issue, consume or extend
/// an admission, and its subject and scope names remain lossless until a wire contract chooses a
/// representation for them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SecurityContextClaims {
    id: SecurityContextId,
    tenant: TenantId,
    subject: String,
    scopes: Vec<String>,
    policy_version: u64,
    revocation_epoch: RevocationEpoch,
    credential_expiry: SecureTimestamp,
}

impl SecurityContextClaims {
    #[must_use]
    pub fn new(
        id: SecurityContextId,
        tenant: TenantId,
        subject: String,
        scopes: Vec<String>,
        policy_version: u64,
        revocation_epoch: RevocationEpoch,
        credential_expiry: SecureTimestamp,
    ) -> Self {
        Self {
            id,
            tenant,
            subject,
            scopes,
            policy_version,
            revocation_epoch,
            credential_expiry,
        }
    }

    #[must_use]
    pub const fn id(&self) -> SecurityContextId {
        self.id
    }

    #[must_use]
    pub const fn tenant(&self) -> TenantId {
        self.tenant
    }

    #[must_use]
    pub fn subject(&self) -> &str {
        &self.subject
    }

    #[must_use]
    pub fn scopes(&self) -> &[String] {
        &self.scopes
    }

    #[must_use]
    pub const fn policy_version(&self) -> u64 {
        self.policy_version
    }

    #[must_use]
    pub const fn revocation_epoch(&self) -> RevocationEpoch {
        self.revocation_epoch
    }

    #[must_use]
    pub const fn credential_expiry(&self) -> SecureTimestamp {
        self.credential_expiry
    }
}

impl ModelSnapshotBinding {
    #[must_use]
    pub const fn new(weights: ContentHash, snapshot: ContentHash) -> Self {
        Self { weights, snapshot }
    }

    #[must_use]
    pub const fn weights(&self) -> &ContentHash {
        &self.weights
    }

    #[must_use]
    pub const fn snapshot(&self) -> &ContentHash {
        &self.snapshot
    }
}

/// One adapter representation a slot reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterRepresentationBinding {
    adapter_set: ContentHash,
    representation: ResourceRegion,
    expected_hash: ContentHash,
    access: AccessMode,
}

impl AdapterRepresentationBinding {
    #[must_use]
    pub const fn new(
        adapter_set: ContentHash,
        representation: ResourceRegion,
        expected_hash: ContentHash,
        access: AccessMode,
    ) -> Self {
        Self {
            adapter_set,
            representation,
            expected_hash,
            access,
        }
    }

    #[must_use]
    pub const fn adapter_set(&self) -> &ContentHash {
        &self.adapter_set
    }

    #[must_use]
    pub const fn representation(&self) -> ResourceRegion {
        self.representation
    }

    #[must_use]
    pub const fn expected_hash(&self) -> &ContentHash {
        &self.expected_hash
    }

    #[must_use]
    pub const fn access(&self) -> AccessMode {
        self.access
    }
}

/// What an executable binds to for one logical state.
///
/// Note what is not here. There is no version, no numerical fingerprint, no lineage root, no
/// encoding-map root and no representation generation — chapter 22 forbids all five in a durable
/// binding, because every one of them moves while the binding does not. What is here is the stable
/// identity, the access mode, and the constraint that says which representations are admissible.
/// The exact requirement is produced per submit, by the resolver, from these.
///
/// What *is* here besides the identity is the owner: chapter 22's struct (`ARCHITECTURE.md:2542`)
/// carries `tenant` and `security_scope`, and it carries them because `bind()`'s own checklist
/// (`:2761`) validates "the tenant and scope of every resource" and because `:2767` says every logical state
/// belongs to exactly one slot and to that slot's `SecurityContext`. Without the two fields there
/// is nothing to compare, and one logical KV state binds read-write into two security contexts
/// with every individual value looking correct. The owner is declared by the caller rather than
/// copied from the slot on purpose — a value copied from the slot always matches it, and the
/// refusal would be unreachable.
///
/// `Eq` is absent because [`StateRepresentationConstraint`] carries an error ceiling, and a
/// float has no reflexive equality. That is `tenta-plan`'s decision and it is right; the binding
/// carries the consequence rather than papering over it.
#[derive(Clone, Debug, PartialEq)]
pub struct LogicalStateBinding {
    slot: StateSlot,
    state: LogicalStateRef,
    tenant: TenantId,
    security_scope: SecurityScopeRef,
    access: AccessMode,
    constraint: StateRepresentationConstraint,
}

impl LogicalStateBinding {
    #[must_use]
    pub const fn new(
        slot: StateSlot,
        state: LogicalStateRef,
        tenant: TenantId,
        security_scope: SecurityScopeRef,
        access: AccessMode,
        constraint: StateRepresentationConstraint,
    ) -> Self {
        Self {
            slot,
            state,
            tenant,
            security_scope,
            access,
            constraint,
        }
    }

    #[must_use]
    pub const fn slot(&self) -> StateSlot {
        self.slot
    }

    #[must_use]
    pub const fn state(&self) -> LogicalStateRef {
        self.state
    }

    /// The tenant the state belongs to. Compared with the owning slot's, never assumed equal.
    #[must_use]
    pub const fn tenant(&self) -> TenantId {
        self.tenant
    }

    /// The security scope the state is resolvable in.
    #[must_use]
    pub const fn security_scope(&self) -> SecurityScopeRef {
        self.security_scope
    }

    #[must_use]
    pub const fn access(&self) -> AccessMode {
        self.access
    }

    #[must_use]
    pub const fn constraint(&self) -> &StateRepresentationConstraint {
        &self.constraint
    }
}

/// Everything belonging to one request, and the boundary that says so.
///
/// Request and lease identity are copied from the lease at construction, and claims must match its
/// tenant and context.
#[derive(Clone, Debug, PartialEq)]
pub struct RequestSlotBinding {
    index: RequestSlotIndex,
    lease_id: RequestSlotLeaseId,
    slot: RequestSlotId,
    generation: SlotGeneration,
    request: RequestId,
    claims: SecurityContextClaims,
    fields: Vec<BoundField>,
    states: Vec<LogicalStateBinding>,
    adapters: Vec<AdapterRepresentationBinding>,
}

impl RequestSlotBinding {
    /// Opens a slot binding from the lease that owns the slot.
    pub fn of(
        index: RequestSlotIndex,
        lease: &RequestSlotLease,
        claims: SecurityContextClaims,
    ) -> ExecutorResult<Self> {
        if claims.tenant() != lease.tenant() || claims.id() != lease.context() {
            return Err(ExecutorRefusal::SlotClaimsDoNotMatchLease {
                slot: lease.slot().get(),
            });
        }
        Ok(Self {
            index,
            lease_id: lease.id(),
            slot: lease.slot(),
            generation: lease.generation(),
            request: lease.request(),
            claims,
            fields: Vec::new(),
            states: Vec::new(),
            adapters: Vec::new(),
        })
    }

    #[must_use]
    pub fn with_field(mut self, field: BoundField) -> Self {
        self.fields.push(field);
        self
    }

    #[must_use]
    pub fn with_state(mut self, state: LogicalStateBinding) -> Self {
        self.states.push(state);
        self
    }

    #[must_use]
    pub fn with_adapter(mut self, adapter: AdapterRepresentationBinding) -> Self {
        self.adapters.push(adapter);
        self
    }

    #[must_use]
    pub const fn index(&self) -> RequestSlotIndex {
        self.index
    }

    #[must_use]
    pub const fn lease_id(&self) -> RequestSlotLeaseId {
        self.lease_id
    }

    #[must_use]
    pub const fn slot(&self) -> RequestSlotId {
        self.slot
    }

    #[must_use]
    pub const fn generation(&self) -> SlotGeneration {
        self.generation
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn tenant(&self) -> TenantId {
        self.claims.tenant()
    }

    #[must_use]
    pub const fn context(&self) -> SecurityContextId {
        self.claims.id()
    }

    #[must_use]
    pub const fn claims(&self) -> &SecurityContextClaims {
        &self.claims
    }

    #[must_use]
    pub fn fields(&self) -> &[BoundField] {
        &self.fields
    }

    #[must_use]
    pub fn states(&self) -> &[LogicalStateBinding] {
        &self.states
    }

    #[must_use]
    pub fn adapters(&self) -> &[AdapterRepresentationBinding] {
        &self.adapters
    }

    /// Every writable region this slot owns: its fields and its adapters.
    fn writable_regions(&self) -> impl Iterator<Item = (&str, ResourceRegion)> {
        self.fields
            .iter()
            .filter(|field| field.access().writes())
            .map(|field| (field.name(), field.region()))
    }

    /// Every region this slot names at all.
    fn regions(&self) -> impl Iterator<Item = (&str, ResourceRegion)> {
        self.fields
            .iter()
            .map(|field| (field.name(), field.region()))
    }
}

/// Which phase of execution these bindings are for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ExecutionPhase {
    Prefill,
    Decode,
}

impl ExecutionPhase {
    pub const ALL: &'static [Self] = &[Self::Prefill, Self::Decode];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        }
    }
}

impl fmt::Display for ExecutionPhase {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Everything one execution binds to, before it has been checked.
#[derive(Clone, Debug, PartialEq)]
pub struct ExecutionBindingsDraft {
    pub schema_hash: ContentHash,
    pub executable: ContentHash,
    pub artifact: ContentHash,
    pub model_snapshot: ModelSnapshotBinding,
    pub phase: ExecutionPhase,
    pub batch_index: BatchIndexBinding,
    pub request_slots: Vec<RequestSlotBinding>,
    /// Fields shared by the whole batch. None of them may be one the schema calls per-slot, and
    /// none of them may be writable: a writable shared field is a field two requests write.
    pub shared_fields: Vec<BoundField>,
}

/// One execution's bindings, checked.
///
/// There is no constructor besides [`Self::bind`], so a value of this type is a set of bindings
/// that passed every rule in chapter 22's list.
#[derive(Clone, Debug, PartialEq)]
pub struct ExecutionBindings {
    schema_hash: ContentHash,
    model_snapshot: ModelSnapshotBinding,
    phase: ExecutionPhase,
    batch_index: BatchIndexBinding,
    request_slots: Vec<RequestSlotBinding>,
    shared_fields: Vec<BoundField>,
}

impl ExecutionBindings {
    /// Checks a draft against its schema, the slot registry and the admissions offered.
    ///
    /// `declared` is the schema-to-executable hash stored beside the executable when it was built.
    pub fn bind(
        schema: &BindingSchema,
        declared: &ContentHash,
        draft: ExecutionBindingsDraft,
        registry: &SlotRegistry,
        admissions: Vec<SlotAdmission>,
    ) -> ExecutorResult<Self> {
        // 1. The schema, before anything that uses a field name.
        schema
            .bound_to(&draft.executable, &draft.artifact, declared)
            .map_err(ExecutorRefusal::Plan)?;
        if &draft.schema_hash != schema.canonical_hash() {
            return Err(ExecutorRefusal::Plan(
                tenta_plan::PlanRefusal::BindingSchemaMismatch,
            ));
        }

        // 2. Field completeness. A per-slot field is supplied once per slot; the schema sees the
        //    name once.
        let mut names: BTreeSet<&str> = BTreeSet::new();
        for field in &draft.shared_fields {
            names.insert(field.name());
        }
        for slot in &draft.request_slots {
            for field in slot.fields() {
                names.insert(field.name());
            }
        }
        schema
            .admit(names.iter().copied())
            .map_err(ExecutorRefusal::Plan)?;

        // 3. A field goes where its kind says, and is bound in the mode the schema declares. A
        //    per-slot field among the shared ones is a resource with no owner, which is the
        //    failure this rule is named for; a mode other than the sealed one is a contract
        //    nobody signed, because the mode is inside the schema's canonical hash.
        for field in &draft.shared_fields {
            let Some(spec) = schema.field(field.name()) else {
                return Err(ExecutorRefusal::Plan(
                    tenta_plan::PlanRefusal::BindingFieldNotInSchema {
                        field: field.name().to_owned(),
                    },
                ));
            };
            if spec.kind().carries_request_data() {
                return Err(ExecutorRefusal::ResourceWithoutOwner {
                    field: field.name().to_owned(),
                });
            }
            if field.access().writes() {
                return Err(ExecutorRefusal::WritableSharedField {
                    field: field.name().to_owned(),
                });
            }
            Self::admit_access(spec, field)?;
        }
        for slot in &draft.request_slots {
            for field in slot.fields() {
                let Some(spec) = schema.field(field.name()) else {
                    return Err(ExecutorRefusal::Plan(
                        tenta_plan::PlanRefusal::BindingFieldNotInSchema {
                            field: field.name().to_owned(),
                        },
                    ));
                };
                if !matches!(spec.kind(), BindingFieldKind::PerSlot) {
                    return Err(ExecutorRefusal::SharedFieldInSlot {
                        field: field.name().to_owned(),
                        slot: slot.slot().get(),
                    });
                }
                Self::admit_access(spec, field)?;
            }
        }

        // 4. One slot binding per occupied entry, indices in bijection, claims equal to the entry's.
        let occupied = draft.batch_index.occupied();
        if draft.request_slots.len() != occupied {
            return Err(ExecutorRefusal::RequestSlotCountMismatch {
                occupied,
                bindings: draft.request_slots.len(),
            });
        }
        let mut by_index: BTreeMap<u32, &RequestSlotBinding> = BTreeMap::new();
        for slot in &draft.request_slots {
            if by_index.insert(slot.index().get(), slot).is_some() {
                return Err(ExecutorRefusal::DuplicateRequestSlotIndex {
                    index: slot.index().get(),
                });
            }
        }
        for entry in draft.batch_index.entries() {
            let Some(entry) = entry.occupied() else {
                continue;
            };
            let Some(binding) = by_index.get(&entry.request_slot_index().get()) else {
                return Err(ExecutorRefusal::RequestSlotIndexOutsideRange {
                    index: entry.request_slot_index().get(),
                    occupied,
                });
            };
            if binding.lease_id() != entry.lease_id()
                || binding.slot() != entry.slot()
                || binding.generation() != entry.generation()
                || binding.request() != entry.request()
                || binding.tenant() != entry.tenant()
                || binding.context() != entry.context()
            {
                return Err(ExecutorRefusal::SlotClaimsDoNotMatchLease {
                    slot: binding.slot().get(),
                });
            }
            // And the registry agrees the lease is still the slot's.
            let Some(lease) = registry.lease_of(binding.slot())? else {
                return Err(ExecutorRefusal::SlotLeaseNotActive {
                    slot: binding.slot().get(),
                    kind: crate::slot::SlotWorkKind::Submit,
                });
            };
            lease.claims_match(binding.request(), binding.tenant(), binding.context())?;
        }

        // 5. Logical state has an owner, and it is the slot that names it. Chapter 22 puts this in
        //    two places: `bind()`'s checklist validates the tenant and scope of *every* resource,
        //    and the ownership sentence covers "every input, output, field, adapter and logical
        //    state". A state named by two slots is one state live in two security contexts, and
        //    without an owner on the binding there is nothing to compare.
        Self::admit_state_ownership(&draft.request_slots)?;

        // 6. Cross-slot aliasing of writable memory. A writable region of one slot may not overlap
        //    anything another slot names, in either access mode: a reader of somebody else's
        //    in-flight writes is as broken as a second writer.
        for (position, left) in draft.request_slots.iter().enumerate() {
            for right in draft.request_slots.iter().skip(position + 1) {
                for (left_name, left_region) in left.writable_regions() {
                    for (right_name, right_region) in right.regions() {
                        if left_region.overlaps(right_region) {
                            return Err(ExecutorRefusal::CrossSlotAliasing {
                                first: left_name.to_owned(),
                                second: right_name.to_owned(),
                            });
                        }
                    }
                }
                for (left_name, left_region) in left.regions() {
                    for (right_name, right_region) in right.writable_regions() {
                        if left_region.overlaps(right_region) {
                            return Err(ExecutorRefusal::CrossSlotAliasing {
                                first: left_name.to_owned(),
                                second: right_name.to_owned(),
                            });
                        }
                    }
                }
            }
        }

        // 7. The schema's aliasing rules, in both directions. A pair the schema requires to alias
        //    and does not is as wrong as a pair that aliases and may not.
        for slot in &draft.request_slots {
            let fields: Vec<&BoundField> = slot.fields().iter().collect();
            for (position, left) in fields.iter().enumerate() {
                for right in fields.iter().skip(position + 1) {
                    let aliases = left.region().overlaps(right.region());
                    match schema.aliasing(left.name(), right.name()) {
                        Some(rule) if rule.is_required() && !aliases => {
                            return Err(ExecutorRefusal::RequiredAliasingAbsent {
                                first: left.name().to_owned(),
                                second: right.name().to_owned(),
                            });
                        }
                        Some(_) => {}
                        None if aliases => {
                            return Err(ExecutorRefusal::AliasingNotPermitted {
                                first: left.name().to_owned(),
                                second: right.name().to_owned(),
                            });
                        }
                        None => {}
                    }
                }
            }
        }

        // 8. The admissions. Exactly one per occupied entry, none for a vacant one, claims equal.
        Self::admit_admissions(&draft, &admissions)?;

        Ok(Self {
            schema_hash: draft.schema_hash,
            model_snapshot: draft.model_snapshot,
            phase: draft.phase,
            batch_index: draft.batch_index,
            request_slots: draft.request_slots,
            shared_fields: draft.shared_fields,
        })
    }

    /// The mode a field is bound in is the mode the schema declares for it.
    ///
    /// Equality, not containment. The schema seals the mode into its canonical hash, so a field
    /// bound in any other mode is a field the signed contract does not describe — and treating
    /// "narrower than declared" as acceptable would be this crate deciding that a read of a field
    /// the schema says is written is harmless, which is a judgement about a field whose meaning it
    /// does not have.
    fn admit_access(
        spec: &tenta_plan::binding::BindingFieldSpec,
        field: &BoundField,
    ) -> ExecutorResult<()> {
        if spec.access() != field.access() {
            return Err(ExecutorRefusal::FieldAccessDoesNotMatchSchema {
                field: field.name().to_owned(),
                declared: spec.access(),
                bound: field.access(),
            });
        }
        Ok(())
    }

    /// Every logical state belongs to exactly one slot, and to that slot's owner.
    ///
    /// Three refusals, and each one is a sentence of chapter 22 rather than a preference:
    ///
    /// - a logical state named by two slot bindings is one state inside two security contexts,
    ///   which `:2767` forbids by saying every logical state belongs to *exactly one* slot. A
    ///   prefix two requests share is shared by forking it, which produces two logical states;
    ///   it is not one state bound twice.
    /// - a state whose declared tenant is not the slot's is the `TenantId` mismatch `:2767` says
    ///   `bind()` refuses.
    /// - a slot whose states name two security scopes is a slot resolving under two envelopes,
    ///   and `:2767` gives a slot one `SecurityContext`. The envelope a state is resolvable in is
    ///   the pair `(tenant, scope)`, and `:2761` puts both inside this checklist.
    ///
    /// Nothing here is a default: a state with no owner cannot be built, because the two fields
    /// have no default value and [`LogicalStateBinding::new`] takes them.
    fn admit_state_ownership(slots: &[RequestSlotBinding]) -> ExecutorResult<()> {
        let mut owners: BTreeMap<u64, u32> = BTreeMap::new();
        for slot in slots {
            let mut scope: Option<SecurityScopeRef> = None;
            for state in slot.states() {
                if state.tenant() != slot.tenant() {
                    return Err(ExecutorRefusal::StateOwnerIsNotTheSlotOwner {
                        slot: slot.slot().get(),
                        state: state.state().get(),
                        expected: slot.tenant().get(),
                        declared: state.tenant().get(),
                    });
                }
                match scope {
                    Some(first) if first != state.security_scope() => {
                        return Err(ExecutorRefusal::SlotStatesSpanTwoScopes {
                            slot: slot.slot().get(),
                            first: first.get(),
                            second: state.security_scope().get(),
                        });
                    }
                    Some(_) => {}
                    None => scope = Some(state.security_scope()),
                }
                if let Some(first) = owners.insert(state.state().get(), slot.slot().get()) {
                    return Err(ExecutorRefusal::LogicalStateOwnedByTwoSlots {
                        state: state.state().get(),
                        first,
                        second: slot.slot().get(),
                    });
                }
            }
        }
        Ok(())
    }

    /// The counting rule at bind time, for the `Bind` operation kind.
    ///
    /// Chapter 22 is explicit that the vector is not a global security context: the count is per
    /// slot, and a token for a vacant entry is a token for nobody. `ARCHITECTURE.md:2763` adds the
    /// clause this signature carries — the vector holds `Slot` tokens **of operation kind `Bind`**,
    /// one per `Occupied`.
    pub fn admit_admissions(
        draft: &ExecutionBindingsDraft,
        admissions: &[SlotAdmission],
    ) -> ExecutorResult<()> {
        Self::admit_counting_rule(
            &draft.batch_index,
            &draft.request_slots,
            admissions,
            SlotOperationKind::Bind,
        )
    }

    /// The same rule applied to a checked set of bindings, for a kind the caller names.
    ///
    /// This is the half that did not exist. `ARCHITECTURE.md:2771` gives the submit vector its own
    /// clause — exactly one `Submit` token per executed `Occupied`, none for a `Vacant` — and until
    /// there was an operation kind on the token, applying the bind-time rule to a submit vector
    /// checked the arity and nothing about *which operation* the tokens authorised. A vector of
    /// `Bind` tokens passed, because a `Bind` token and a `Submit` token were the same value.
    pub fn admit_admissions_of_kind(
        &self,
        admissions: &[SlotAdmission],
        kind: SlotOperationKind,
    ) -> ExecutorResult<()> {
        Self::admit_counting_rule(&self.batch_index, &self.request_slots, admissions, kind)
    }

    fn admit_counting_rule(
        batch_index: &BatchIndexBinding,
        request_slots: &[RequestSlotBinding],
        admissions: &[SlotAdmission],
        kind: SlotOperationKind,
    ) -> ExecutorResult<()> {
        let occupied: BTreeSet<u32> = batch_index
            .entries()
            .iter()
            .filter_map(|entry| entry.occupied())
            .map(|entry| entry.slot().get())
            .collect();
        let mut seen: BTreeSet<u32> = BTreeSet::new();
        for admission in admissions {
            // The operation kind first. A token for another operation is not a token that fails a
            // claims comparison — it is a token about something else entirely, and saying so is a
            // different refusal from saying the claims disagree.
            if admission.kind() != kind {
                return Err(ExecutorRefusal::AdmissionForAnotherOperation {
                    slot: admission.slot().get(),
                    expected: kind,
                    found: admission.kind(),
                });
            }
            if !occupied.contains(&admission.slot().get()) {
                return Err(ExecutorRefusal::AdmissionForVacantSlot {
                    slot: admission.slot().get(),
                });
            }
            if !seen.insert(admission.slot().get()) {
                return Err(ExecutorRefusal::DuplicateAdmissionForSlot {
                    slot: admission.slot().get(),
                });
            }
            let Some(binding) = request_slots
                .iter()
                .find(|slot| slot.slot() == admission.slot())
            else {
                return Err(ExecutorRefusal::AdmissionClaimsDoNotMatchSlot {
                    slot: admission.slot().get(),
                });
            };
            admission.covers(
                binding.slot(),
                binding.generation(),
                binding.request(),
                binding.tenant(),
                binding.context(),
            )?;
        }
        for slot in occupied {
            if !seen.contains(&slot) {
                return Err(ExecutorRefusal::AdmissionMissingForSlot { slot });
            }
        }
        Ok(())
    }

    #[must_use]
    pub const fn schema_hash(&self) -> &ContentHash {
        &self.schema_hash
    }

    #[must_use]
    pub const fn model_snapshot(&self) -> &ModelSnapshotBinding {
        &self.model_snapshot
    }

    #[must_use]
    pub const fn phase(&self) -> ExecutionPhase {
        self.phase
    }

    #[must_use]
    pub const fn batch_index(&self) -> &BatchIndexBinding {
        &self.batch_index
    }

    #[must_use]
    pub fn request_slots(&self) -> &[RequestSlotBinding] {
        &self.request_slots
    }

    pub fn state_association_projections(
        &self,
    ) -> ExecutorResult<Vec<tenta_state::StateAssociationClaim>> {
        let count = self
            .request_slots
            .iter()
            .try_fold(0usize, |count, slot| count.checked_add(slot.states().len()))
            .ok_or(ExecutorRefusal::State(
                tenta_state::StateRefusal::AssociationAllocationFailed,
            ))?;
        if count > tenta_state::MAX_BINDING_ASSOCIATIONS {
            return Err(ExecutorRefusal::State(
                tenta_state::StateRefusal::AssociationLimitExceeded {
                    limit: tenta_state::MAX_BINDING_ASSOCIATIONS,
                },
            ));
        }
        let mut projections = Vec::new();
        projections.try_reserve(count).map_err(|_| {
            ExecutorRefusal::State(tenta_state::StateRefusal::AssociationAllocationFailed)
        })?;
        for slot in &self.request_slots {
            for state in slot.states() {
                let identity = state
                    .constraint()
                    .canonical_identity()
                    .map_err(ExecutorRefusal::Plan)?;
                let state_id = tenta_state::StateId::new(state.state().get())
                    .map_err(ExecutorRefusal::State)?;
                projections.push(tenta_state::StateAssociationClaim::new(
                    tenta_state::RequestSlotProjection::new(slot.index().get(), slot.slot().get()),
                    state.slot(),
                    state_id,
                    slot.request(),
                    slot.tenant(),
                    tenta_state::SecurityScopeId::new(state.security_scope().get())
                        .map_err(ExecutorRefusal::State)?,
                    state.access(),
                    identity,
                ));
            }
        }
        Ok(projections)
    }

    #[must_use]
    pub fn shared_fields(&self) -> &[BoundField] {
        &self.shared_fields
    }
}
