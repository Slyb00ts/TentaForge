// =============================================================================
// File: lineage.rs
// Description: What a representation's numbers descended from. A leaf per span, a Merkle root over
//              them, and a numerical fingerprint that moves whenever either does.
// Example: lineage.with_lossy_step(span, &contract)?
// =============================================================================

//! Chapter 17.3: every lossy edge creates new lineage leaves per span, aggregates them into a
//! Merkle `NumericalLineageRoot`, propagates the accumulated budget and changes the numerical
//! fingerprint of the cache, the plan, the checkpoint and the handoff.
//!
//! Per span rather than per representation, because that is what makes a partial transcode
//! describable: half of a state can have been through one lossy step and half through none, and a
//! single root over the whole thing could not say which half.
//!
//! The root is a Merkle root and not a running hash for the same reason: a consumer that holds one
//! span can be shown that span's leaf and the path to the root, without being handed the whole
//! lineage.

use crate::canonical::CanonicalWriter;
use crate::encoding::error_contract::StateErrorContract;
use crate::error::StateResult;
use crate::identity::StateRange;
use std::fmt;
use tenta_core_types::ContentHash;

/// One step in the history of one span's numbers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LineageLeaf {
    span: StateRange,
    contract: StateErrorContract,
    predecessor: Option<ContentHash>,
}

impl LineageLeaf {
    #[must_use]
    pub const fn span(&self) -> StateRange {
        self.span
    }

    #[must_use]
    pub const fn contract(&self) -> &StateErrorContract {
        &self.contract
    }

    /// The leaf this one descends from, if the span had been through a lossy step before.
    #[must_use]
    pub const fn predecessor(&self) -> Option<&ContentHash> {
        self.predecessor.as_ref()
    }

    /// The leaf's own digest.
    pub fn digest(&self) -> StateResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.text("lineage-leaf");
        writer.u64(self.span.start());
        writer.u64(self.span.end());
        self.contract.encode(&mut writer);
        match &self.predecessor {
            Some(hash) => {
                writer.text("after");
                writer.digest(hash);
            }
            None => writer.text("first"),
        }
        writer.hash(crate::canonical::schema("state-lineage-leaf", 1)?)
    }
}

/// The Merkle root of a representation's lineage.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NumericalLineageRoot(ContentHash);

impl NumericalLineageRoot {
    #[must_use]
    pub const fn hash(&self) -> &ContentHash {
        &self.0
    }

    /// Takes a root as it was read back from a manifest. New roots come from [`NumericalLineage::root`].
    #[must_use]
    pub const fn from_hash(hash: ContentHash) -> Self {
        Self(hash)
    }
}

impl fmt::Display for NumericalLineageRoot {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "lineage-root")?;
        for byte in self.0.digest().iter().take(4) {
            write!(formatter, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// What a cache, a plan, a checkpoint and a handoff compare when they ask "are these the same
/// numbers".
///
/// It is derived from the lineage root and the accumulated budget together. Either alone would be
/// too weak: two spans can accumulate the same total by different routes, and two routes can end at
/// the same leaf with different totals if a step was mis-declared.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateNumericalFingerprint(ContentHash);

impl StateNumericalFingerprint {
    #[must_use]
    pub const fn hash(&self) -> &ContentHash {
        &self.0
    }

    /// Takes a fingerprint that was computed elsewhere and is being carried.
    ///
    /// New fingerprints come from [`NumericalLineage::fingerprint`]. This is for the layers that
    /// read one back — a safe point restating it, a manifest carrying it — and it exists so those
    /// layers can *compare* rather than store an opaque value they cannot check. `TF-P02-016`'s
    /// safe-point verifier is the caller: it recomputes the fingerprint the commit's own contents
    /// imply and refuses one that does not match.
    #[must_use]
    pub const fn from_hash(hash: ContentHash) -> Self {
        Self(hash)
    }
}

impl fmt::Display for StateNumericalFingerprint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "numerical-fingerprint:")?;
        for byte in self.0.digest().iter().take(4) {
            write!(formatter, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// The whole history of a representation's numbers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NumericalLineage {
    leaves: Vec<LineageLeaf>,
    accumulated: Option<StateErrorContract>,
}

impl NumericalLineage {
    /// A representation whose numbers are exact: no leaf, nothing accumulated.
    #[must_use]
    pub const fn exact() -> Self {
        Self {
            leaves: Vec::new(),
            accumulated: None,
        }
    }

    #[must_use]
    pub fn leaves(&self) -> &[LineageLeaf] {
        &self.leaves
    }

    /// What the whole lineage has cost, if anything has.
    #[must_use]
    pub const fn accumulated(&self) -> Option<&StateErrorContract> {
        self.accumulated.as_ref()
    }

    #[must_use]
    pub fn is_exact(&self) -> bool {
        self.leaves.is_empty()
    }

    /// Adds a lossy step over one span.
    ///
    /// The new leaf points at the span's previous leaf, so a span that has been through two steps
    /// has a chain rather than two unrelated entries — which is what makes "how did this span get
    /// here" answerable. The accumulated contract is the previous one plus this step, and exceeding
    /// the limit is a refusal.
    pub fn with_lossy_step(
        &self,
        span: StateRange,
        contract: &StateErrorContract,
    ) -> StateResult<Self> {
        let predecessor = self
            .leaves
            .iter()
            .rfind(|leaf| leaf.span() == span)
            .map(LineageLeaf::digest)
            .transpose()?;
        let accumulated = match &self.accumulated {
            Some(previous) => previous.accumulate(contract)?,
            None => contract.applied()?,
        };
        let mut leaves = self.leaves.clone();
        leaves.push(LineageLeaf {
            span,
            contract: accumulated.clone(),
            predecessor,
        });
        Ok(Self {
            leaves,
            accumulated: Some(accumulated),
        })
    }

    /// Adds an exact step. Nothing changes, which is the point.
    ///
    /// It exists as a method so the call site of an exact transcode looks like the call site of a
    /// lossy one, and the difference is in what comes back rather than in whether the caller
    /// remembered to record anything.
    #[must_use]
    pub fn with_exact_step(&self) -> Self {
        self.clone()
    }

    /// Adds a widening step, which is *not* a quality upgrade.
    ///
    /// Chapter 17.3 in one method: transcoding to a wider format keeps the lineage and the
    /// accumulated error. The only thing it changes is that a later reader can see a widening
    /// happened, and even that does not reduce the budget.
    #[must_use]
    pub fn with_widening_step(&self) -> Self {
        self.clone()
    }

    /// Replaces the lineage with an exact one, on evidence.
    ///
    /// The only legal quality upgrade, and the strictest check in this module because it is the
    /// only operation that *removes* accumulated error. It takes the evidence rather than a
    /// boolean so the caller cannot assert its way to exactness — but the evidence is a struct
    /// literal, so taking it is not enough either. Everything it names is checked by
    /// [`crate::encoding::transition::ExactBackingEvidence::admits_quality_upgrade`]: the state,
    /// the version, a range that covers, the manifest and content the caller independently holds,
    /// and a lineage root that is an exact lineage's.
    ///
    /// `manifest` and `content` are the caller's, never the evidence's. They are what make this a
    /// check rather than a self-comparison: the evidence has to name the backing copy the caller
    /// already has, and the three fields it used to carry unread are now the three that refuse it.
    pub fn restored_from_exact_backing(
        &self,
        evidence: &crate::encoding::transition::ExactBackingEvidence,
        state: crate::identity::StateId,
        version: tenta_core_types::StateVersion,
        range: StateRange,
        manifest: &ContentHash,
        content: &ContentHash,
    ) -> StateResult<Self> {
        evidence.admits_quality_upgrade(state, version, range, manifest, content)?;
        Ok(Self::exact())
    }

    /// The Merkle root over the leaves.
    ///
    /// A pairwise fold in canonical order. An empty lineage has a root too — the digest of "no
    /// leaves" — because a representation with no lossy history is a fact that a cache key has to
    /// be able to carry.
    pub fn root(&self) -> StateResult<NumericalLineageRoot> {
        let mut level: Vec<ContentHash> = Vec::with_capacity(self.leaves.len());
        for leaf in &self.leaves {
            level.push(leaf.digest()?);
        }
        Ok(NumericalLineageRoot(crate::canonical::merkle_fold(
            level,
            "lineage-node",
            crate::canonical::schema("state-lineage-node", 1)?,
            "lineage-empty",
            crate::canonical::schema("state-lineage-root", 1)?,
        )?))
    }

    /// The numerical fingerprint: the root and the accumulated budget together.
    pub fn fingerprint(&self) -> StateResult<StateNumericalFingerprint> {
        let root = self.root()?;
        let mut writer = CanonicalWriter::new();
        writer.text("state-numerical-fingerprint");
        writer.digest(root.hash());
        match &self.accumulated {
            Some(contract) => contract.encode(&mut writer),
            None => writer.text("exact"),
        }
        Ok(StateNumericalFingerprint(writer.hash(
            crate::canonical::schema("state-numerical-fingerprint", 1)?,
        )?))
    }
}
