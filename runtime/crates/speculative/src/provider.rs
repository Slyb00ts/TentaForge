// =============================================================================
// File: provider.rs
// Description: Chapter 25's `Speculator`: a provider identified by a registry entry, its proposal,
//              and the versioned snapshot that reproduces its proposals after a preemption.
// Example: let ticket = speculator.propose(&context)?;
// =============================================================================

//! Chapter 25 lists n-gram, prompt lookup, MTP, draft model, self-speculation, Medusa-like,
//! EAGLE-like, dFlash, DSpark *"and future methods"*. A public enum of those names would have to
//! grow a variant for each future method and a `_ =>` arm for the ones this build does not know, so
//! there is no such enum: a provider is a [`ProviderId`], a name and a version that
//! [`crate::registry::SpeculatorRegistry`] either has an entry for or refuses.
//!
//! ## Attribution is per token, not per proposal
//!
//! A merging composition policy takes offset 0 from one provider and offset 1 from another, and the
//! card asks which provider supplied the accepted token. So [`ProposedToken`] carries its provider
//! and the proposal is a list of them — the answer survives the merge instead of being recovered
//! from which policy ran.

use crate::budget::SpeculationBudget;
use crate::error::{SpeculationRefusal, SpeculationResult};
use std::fmt;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_request_runtime::TokenId;
use tenta_request_runtime::canonical::CanonicalWriter;
use tenta_structured_output::VocabularySize;

/// The schema version of the speculator snapshot encoding.
pub const SPECULATOR_SNAPSHOT_SCHEMA_VERSION: u32 = 1;

/// Which provider a proposal came from.
///
/// A name and a version, validated through [`SchemaId`] so the charset rule for a reproducible name
/// is the one this workspace already has rather than a second one written here.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProviderId {
    name: String,
    version: u32,
}

impl ProviderId {
    /// Builds a provider identity, refusing a name outside the canonical charset.
    pub fn new(name: &str, version: u32) -> SpeculationResult<Self> {
        SchemaId::new(name, version)?;
        Ok(Self {
            name: name.to_owned(),
            version,
        })
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    pub(crate) fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.text(&self.name);
        writer.u32(self.version);
    }
}

impl fmt::Display for ProviderId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}@{}", self.name, self.version)
    }
}

/// What a provider declares about itself, and what the scheduler reads from chapter 25.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeculatorCapabilities {
    provider: ProviderId,
    max_proposal_length: usize,
    draft_cost_nanos: u64,
    memory_bytes: u64,
    shares_target_device: bool,
}

impl SpeculatorCapabilities {
    /// Declares capabilities, refusing a proposal length past the ceiling.
    ///
    /// The ceiling is checked here as well as in [`SpeculationBudget`] because a provider is a
    /// registry entry and may come from a plugin: its own declaration is untrusted input.
    pub fn declare(
        provider: ProviderId,
        max_proposal_length: usize,
        draft_cost_nanos: u64,
        memory_bytes: u64,
        shares_target_device: bool,
    ) -> SpeculationResult<Self> {
        if max_proposal_length == 0 {
            return Err(SpeculationRefusal::ZeroBudget {
                subject: "the provider's proposal length",
            });
        }
        if max_proposal_length > crate::budget::MAX_PROPOSAL_LENGTH {
            return Err(SpeculationRefusal::ProposalTooLong {
                requested: max_proposal_length,
                limit: crate::budget::MAX_PROPOSAL_LENGTH,
            });
        }
        if memory_bytes > crate::budget::MAX_SPECULATION_MEMORY_BYTES {
            return Err(SpeculationRefusal::MemoryBudgetTooLarge {
                requested: memory_bytes,
                limit: crate::budget::MAX_SPECULATION_MEMORY_BYTES,
            });
        }
        Ok(Self {
            provider,
            max_proposal_length,
            draft_cost_nanos,
            memory_bytes,
            shares_target_device,
        })
    }

    #[must_use]
    pub const fn provider(&self) -> &ProviderId {
        &self.provider
    }

    #[must_use]
    pub const fn max_proposal_length(&self) -> usize {
        self.max_proposal_length
    }

    /// The draft cost chapter 25 has the scheduler measure, as the provider declares it.
    #[must_use]
    pub const fn draft_cost_nanos(&self) -> u64 {
        self.draft_cost_nanos
    }

    /// The memory pressure chapter 25 has the scheduler measure.
    #[must_use]
    pub const fn memory_bytes(&self) -> u64 {
        self.memory_bytes
    }

    /// Whether the draft runs on the device the target runs on.
    ///
    /// Chapter 22.1 allows target and draft on different devices, and the card's last named risk is
    /// that parallel providers contend with the target for one device. This is the declaration the
    /// scheduler reads to know which case it is in.
    #[must_use]
    pub const fn shares_target_device(&self) -> bool {
        self.shares_target_device
    }
}

/// What a provider is given when it is asked for a proposal.
#[derive(Clone, Copy, Debug)]
pub struct SpecContext<'ctx> {
    position: u64,
    prompt: &'ctx [TokenId],
    committed: &'ctx [TokenId],
    vocabulary: VocabularySize,
    budget: SpeculationBudget,
}

impl<'ctx> SpecContext<'ctx> {
    #[must_use]
    pub const fn new(
        position: u64,
        prompt: &'ctx [TokenId],
        committed: &'ctx [TokenId],
        vocabulary: VocabularySize,
        budget: SpeculationBudget,
    ) -> Self {
        Self {
            position,
            prompt,
            committed,
            vocabulary,
            budget,
        }
    }

    /// The generation position the first proposed token would occupy.
    #[must_use]
    pub const fn position(&self) -> u64 {
        self.position
    }

    #[must_use]
    pub const fn prompt(&self) -> &'ctx [TokenId] {
        self.prompt
    }

    /// The tokens committed so far, which is the only history a proposal may depend on.
    #[must_use]
    pub const fn committed(&self) -> &'ctx [TokenId] {
        self.committed
    }

    #[must_use]
    pub const fn vocabulary(&self) -> VocabularySize {
        self.vocabulary
    }

    #[must_use]
    pub const fn budget(&self) -> SpeculationBudget {
        self.budget
    }
}

/// One proposed token and the provider that supplied it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProposedToken {
    token: TokenId,
    provider: ProviderId,
}

impl ProposedToken {
    #[must_use]
    pub const fn new(token: TokenId, provider: ProviderId) -> Self {
        Self { token, provider }
    }

    #[must_use]
    pub const fn token(&self) -> TokenId {
        self.token
    }

    #[must_use]
    pub const fn provider(&self) -> &ProviderId {
        &self.provider
    }
}

/// A proposal: the tokens offered for the positions starting at [`Proposal::position`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Proposal {
    position: u64,
    entries: Vec<ProposedToken>,
}

impl Proposal {
    /// Builds a proposal, refusing one past the budget or outside the vocabulary.
    ///
    /// Both checks happen here rather than at the point of use, because a provider is untrusted
    /// input and this is the type every provider's answer has to pass through.
    pub fn new(
        position: u64,
        entries: Vec<ProposedToken>,
        vocabulary: VocabularySize,
        budget: &SpeculationBudget,
    ) -> SpeculationResult<Self> {
        budget.admit_length(entries.len())?;
        for entry in &entries {
            if vocabulary.admit(entry.token()).is_err() {
                return Err(SpeculationRefusal::ProposalOutsideVocabulary {
                    token: entry.token().get(),
                    vocabulary: vocabulary.get(),
                });
            }
        }
        Ok(Self { position, entries })
    }

    /// An empty proposal: the provider had nothing to offer at this position.
    #[must_use]
    pub const fn empty(position: u64) -> Self {
        Self {
            position,
            entries: Vec::new(),
        }
    }

    #[must_use]
    pub const fn position(&self) -> u64 {
        self.position
    }

    #[must_use]
    pub fn entries(&self) -> &[ProposedToken] {
        &self.entries
    }

    #[must_use]
    pub fn tokens(&self) -> Vec<TokenId> {
        self.entries.iter().map(ProposedToken::token).collect()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// What [`Speculator::propose`] returns: the proposal and what drafting it cost.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProposalTicket {
    proposal: Proposal,
    draft_cost_nanos: u64,
}

impl ProposalTicket {
    #[must_use]
    pub const fn new(proposal: Proposal, draft_cost_nanos: u64) -> Self {
        Self {
            proposal,
            draft_cost_nanos,
        }
    }

    #[must_use]
    pub const fn proposal(&self) -> &Proposal {
        &self.proposal
    }

    #[must_use]
    pub fn into_proposal(self) -> Proposal {
        self.proposal
    }

    #[must_use]
    pub const fn draft_cost_nanos(&self) -> u64 {
        self.draft_cost_nanos
    }
}

/// A speculator's state, as much of it as reproducing its proposals needs.
///
/// Versioned, and the version is checked on restore: chapter 25 requires the snapshot to reproduce
/// an *identical* sequence of proposals after preemption or migration, and a body read under a
/// different encoding cannot promise that.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeculatorSnapshot {
    version: u32,
    provider: ProviderId,
    body: Vec<u8>,
}

impl SpeculatorSnapshot {
    /// Takes a snapshot at the current schema version.
    #[must_use]
    pub fn of(provider: ProviderId, body: Vec<u8>) -> Self {
        Self {
            version: SPECULATOR_SNAPSHOT_SCHEMA_VERSION,
            provider,
            body,
        }
    }

    /// Takes a snapshot claiming a stated version.
    ///
    /// The one way to build a snapshot of a version this build does not have, so the mismatch test
    /// exercises the real check rather than a field a test reached into.
    #[must_use]
    pub fn at_version(version: u32, provider: ProviderId, body: Vec<u8>) -> Self {
        Self {
            version,
            provider,
            body,
        }
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    #[must_use]
    pub const fn provider(&self) -> &ProviderId {
        &self.provider
    }

    #[must_use]
    pub fn body(&self) -> &[u8] {
        &self.body
    }

    /// Refuses a snapshot that is not this provider's, at this version.
    pub fn admit(&self, provider: &ProviderId) -> SpeculationResult<()> {
        if self.version != SPECULATOR_SNAPSHOT_SCHEMA_VERSION {
            return Err(SpeculationRefusal::SnapshotVersionMismatch {
                expected: SPECULATOR_SNAPSHOT_SCHEMA_VERSION,
                found: self.version,
            });
        }
        if &self.provider != provider {
            return Err(SpeculationRefusal::SnapshotProviderMismatch {
                expected: provider.to_string(),
                found: self.provider.to_string(),
            });
        }
        Ok(())
    }

    /// The digest that goes into the speculation checkpoint of a decode commit.
    pub fn digest(&self) -> SpeculationResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.u32(self.version);
        self.provider.write_canonical(&mut writer);
        writer.bytes(&self.body);
        let domain = SchemaId::new("speculator-snapshot", SPECULATOR_SNAPSHOT_SCHEMA_VERSION)?;
        Ok(writer.hash(domain)?)
    }
}

/// Chapter 25's provider contract.
pub trait Speculator: Send {
    /// What this provider declares about itself.
    fn capabilities(&self) -> SpeculatorCapabilities;

    /// The tokens this provider offers for the positions starting at `context.position()`.
    fn propose(&mut self, context: &SpecContext<'_>) -> SpeculationResult<ProposalTicket>;

    /// This provider's state, enough to reproduce the same sequence of proposals.
    fn checkpoint(&self) -> SpeculationResult<SpeculatorSnapshot>;

    /// Restores the state a snapshot holds, refusing a snapshot that is not this provider's.
    fn restore(&mut self, snapshot: &SpeculatorSnapshot) -> SpeculationResult<()>;
}
