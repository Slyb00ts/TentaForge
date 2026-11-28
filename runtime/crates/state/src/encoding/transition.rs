// =============================================================================
// File: transition.rs
// Description: The transition that makes a lossy representation visible — and the hash that covers
//              every field of it except its own authorization.
// Example: transition.admission_payload_hash()?
// =============================================================================

//! A lossy transcode does not change what a state is. It changes how the state's numbers are
//! stored, and chapter 17.3 makes that change visible in exactly one way: a transition-only
//! `StateMaintenance` at a committed safe point. Everything else it produces is an invisible
//! preparation.
//!
//! Two rules shape this file.
//!
//! **The admission payload hash covers the whole body except `authorization`.** A hash that missed
//! a field would let that field be changed after the admission was granted — which is a transition
//! authorised for one thing performing another. So the struct and the encoder come from one macro
//! invocation: a field added to the body is hashed because there is nowhere else to add it, and the
//! excluded list is a separate, one-element list that a test pins.
//!
//! **A lost compare-and-swap activates nothing.** The preparation stays invisible, the active
//! lineage does not move, and the preparation becomes garbage for an idempotent collector. A
//! callback arriving after the loss cannot activate it, because activation reads the published
//! generation rather than the callback's belief about it.

use crate::canonical::CanonicalWriter;
use crate::encoding::error_contract::StateErrorContractId;
use crate::encoding::lineage::{NumericalLineageRoot, StateNumericalFingerprint};
use crate::encoding::map::ResolvedStateEncodingMap;
use crate::encoding::profile::StateEncodingProfileRef;
use crate::error::{StateRefusal, StateResult};
use crate::identity::{SafePointId, StateId, StateRange};
use crate::representation::StateLayout;
use std::fmt;
use tenta_core_types::{
    ContentHash, StateVersion, StepCommitAnchor, StepDurabilityClass, WriterEpoch,
};
use tenta_device::state::{StateEncodingPhase, StateTierKind};

/// The identity of one transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NumericalRepresentationTransitionId(u64);

impl NumericalRepresentationTransitionId {
    pub fn new(raw: u64) -> StateResult<Self> {
        if raw == 0 {
            return Err(StateRefusal::MalformedSemanticName);
        }
        Ok(Self(raw))
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for NumericalRepresentationTransitionId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "transition:{}", self.0)
    }
}

/// The exact representation a transition starts from.
///
/// Exact in the strong sense: the version it expects, the profile, the phase, the layout and the
/// tier. A requirement missing any of them would be satisfied by a representation that is not the
/// one the transition was computed against.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateRepresentationRequirement {
    expected_version: StateVersion,
    profile: StateEncodingProfileRef,
    phase: StateEncodingPhase,
    layout: StateLayout,
    tier: StateTierKind,
}

impl StateRepresentationRequirement {
    #[must_use]
    pub const fn new(
        expected_version: StateVersion,
        profile: StateEncodingProfileRef,
        phase: StateEncodingPhase,
        layout: StateLayout,
        tier: StateTierKind,
    ) -> Self {
        Self {
            expected_version,
            profile,
            phase,
            layout,
            tier,
        }
    }

    #[must_use]
    pub const fn expected_version(&self) -> StateVersion {
        self.expected_version
    }

    #[must_use]
    pub const fn profile(&self) -> &StateEncodingProfileRef {
        &self.profile
    }

    #[must_use]
    pub const fn phase(&self) -> StateEncodingPhase {
        self.phase
    }

    #[must_use]
    pub const fn layout(&self) -> StateLayout {
        self.layout
    }

    #[must_use]
    pub const fn tier(&self) -> StateTierKind {
        self.tier
    }

    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.u64(self.expected_version.get());
        self.profile.encode(writer);
        writer.text(match self.phase {
            StateEncodingPhase::AtRest => "at-rest",
            StateEncodingPhase::InFlight => "in-flight",
            StateEncodingPhase::InUse => "in-use",
            // `StateEncodingPhase` is `#[non_exhaustive]` and belongs to `tenta-device`. A phase
            // this build does not know is written as itself: two unknown phases must not encode the
            // same, and neither may collide with a known one.
            other => return writer.text(&format!("unknown-phase({other:?})")),
        });
        writer.text(&format!("{}", self.layout));
        writer.text(self.tier.as_str());
    }
}

/// The one-time admission a transition consumes. `TF-P02-018` owns what one is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmissionToken(ContentHash);

impl AdmissionToken {
    #[must_use]
    pub const fn new(hash: ContentHash) -> Self {
        Self(hash)
    }

    #[must_use]
    pub const fn hash(&self) -> &ContentHash {
        &self.0
    }
}

/// What a preparation left behind that nothing has adopted yet.
///
/// A crash between preparing and committing leaves exactly this, and an idempotent collector reads
/// it. The canonical root is what makes the collection idempotent: collecting the same set twice is
/// collecting the same root twice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProvisionalStateRefSet {
    manifests: Vec<ContentHash>,
    primary_blocks: Vec<ContentHash>,
    sidecars: Vec<ContentHash>,
    dependencies: Vec<ContentHash>,
    canonical_root: ContentHash,
}

impl ProvisionalStateRefSet {
    /// Builds the set, sorting every list canonically and computing the root.
    pub fn of(
        manifests: Vec<ContentHash>,
        primary_blocks: Vec<ContentHash>,
        sidecars: Vec<ContentHash>,
        dependencies: Vec<ContentHash>,
    ) -> StateResult<Self> {
        let sort = |mut list: Vec<ContentHash>| {
            list.sort_by(|left, right| left.digest().cmp(right.digest()));
            list.dedup();
            list
        };
        let manifests = sort(manifests);
        let primary_blocks = sort(primary_blocks);
        let sidecars = sort(sidecars);
        let dependencies = sort(dependencies);
        let mut writer = CanonicalWriter::new();
        writer.text("provisional-state-ref-set");
        for (label, list) in [
            ("manifests", &manifests),
            ("primary-blocks", &primary_blocks),
            ("sidecars", &sidecars),
            ("dependencies", &dependencies),
        ] {
            writer.text(label);
            writer.u64(list.len() as u64);
            for hash in list {
                writer.digest(hash);
            }
        }
        let canonical_root = writer.hash(crate::canonical::schema("state-provisional-refs", 1)?)?;
        Ok(Self {
            manifests,
            primary_blocks,
            sidecars,
            dependencies,
            canonical_root,
        })
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.manifests.is_empty()
            && self.primary_blocks.is_empty()
            && self.sidecars.is_empty()
            && self.dependencies.is_empty()
    }

    #[must_use]
    pub const fn canonical_root(&self) -> &ContentHash {
        &self.canonical_root
    }

    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.digest(&self.canonical_root);
    }
}

/// The evidence that an exact copy exists, which is the only legal route to a quality upgrade.
///
/// Chapter 17.3: dequantization is not a quality upgrade. A wider format holds the same error. What
/// restores exactness is a copy that was never lossy — named by manifest, state, version, lineage
/// root, range and content — or a verified deterministic recompute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactBackingEvidence {
    manifest: ContentHash,
    state: StateId,
    version: StateVersion,
    lineage_root: NumericalLineageRoot,
    logical_range: StateRange,
    content_hash: ContentHash,
}

impl ExactBackingEvidence {
    #[must_use]
    pub const fn new(
        manifest: ContentHash,
        state: StateId,
        version: StateVersion,
        lineage_root: NumericalLineageRoot,
        logical_range: StateRange,
        content_hash: ContentHash,
    ) -> Self {
        Self {
            manifest,
            state,
            version,
            lineage_root,
            logical_range,
            content_hash,
        }
    }

    #[must_use]
    pub const fn manifest(&self) -> &ContentHash {
        &self.manifest
    }

    /// The lineage root of the copy this evidence claims to be backed by.
    ///
    /// It had no accessor at all, which is how it came to be a field nothing read: chapter 17.3
    /// names it as one of the four things the evidence must point at, and a field with no reader
    /// is a field no check can be written against.
    #[must_use]
    pub const fn lineage_root(&self) -> &NumericalLineageRoot {
        &self.lineage_root
    }

    #[must_use]
    pub const fn logical_range(&self) -> StateRange {
        self.logical_range
    }

    /// The content the backing decodes to. This is what makes the evidence a neutrality proof
    /// rather than a label: two backings that decode to the same bytes carry the same hash here.
    #[must_use]
    pub const fn content_hash(&self) -> &ContentHash {
        &self.content_hash
    }

    /// Refuses evidence that does not back the exact thing it is being used for.
    ///
    /// Three checks and the third is the one that matters: the range must **cover** the range being
    /// restored. Evidence for half a state restores half a state, and admitting it for the whole
    /// would make the other half exact by assertion.
    pub fn admits(
        &self,
        state: StateId,
        version: StateVersion,
        range: StateRange,
    ) -> StateResult<()> {
        if self.state != state {
            return Err(StateRefusal::ExactBackingForAnotherState);
        }
        if self.version != version {
            return Err(StateRefusal::ExactBackingForAnotherVersion {
                expected: version,
                observed: self.version,
            });
        }
        if !self.logical_range.covers(range) {
            return Err(StateRefusal::ExactBackingDoesNotCover {
                requested: range,
                covered: self.logical_range,
            });
        }
        Ok(())
    }

    /// Refuses evidence that cannot carry a quality upgrade.
    ///
    /// [`Self::admits`] is the weaker half: state, version, coverage. Those three are the only
    /// ones an *exact republication* needs, because there the content hash is compared separately
    /// against the published record. A quality upgrade is the stronger case — it throws away an
    /// accumulated error budget and every lineage leaf — and chapter 17.3 names five things for
    /// it, of which three used to be accepted and ignored:
    ///
    /// - `manifest` and `content_hash` are compared with the manifest and content the caller
    ///   actually holds, so the evidence has to name a copy that exists rather than a copy it
    ///   describes. Both arguments come from the caller's own record, never from the evidence;
    /// - `lineage_root` must be the root of an *exact* lineage. Chapter 16 states the rule the
    ///   check enforces — a lossy representation is not exact backing for another one — and
    ///   without it the shortest route to a clean lineage was to hand in the root of the very
    ///   lineage being erased.
    pub fn admits_quality_upgrade(
        &self,
        state: StateId,
        version: StateVersion,
        range: StateRange,
        manifest: &ContentHash,
        content: &ContentHash,
    ) -> StateResult<()> {
        self.admits(state, version, range)?;
        if &self.manifest != manifest {
            return Err(StateRefusal::ExactBackingNamesAnotherManifest {
                expected: manifest.to_string(),
                evidence: self.manifest.to_string(),
            });
        }
        if &self.content_hash != content {
            return Err(StateRefusal::ExactBackingContentMismatch {
                expected: content.to_string(),
                evidence: self.content_hash.to_string(),
            });
        }
        let exact = crate::encoding::lineage::NumericalLineage::exact().root()?;
        if self.lineage_root != exact {
            return Err(StateRefusal::ExactBackingIsNotExact {
                lineage_root: self.lineage_root.hash().to_string(),
            });
        }
        Ok(())
    }

    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.digest(&self.manifest);
        writer.u64(self.state.get());
        writer.u64(self.version.get());
        writer.digest(self.lineage_root.hash());
        writer.u64(self.logical_range.start());
        writer.u64(self.logical_range.end());
        writer.digest(&self.content_hash);
    }
}

/// Declares the transition's struct, the list of fields its admission hash covers, and the encoder
/// that produces that hash — from one list.
///
/// This is the answer to "the scope of the canonical body must not be something the author of a
/// change has to remember". A field added to the `body` list is a field in the struct, in
/// `BODY_FIELDS` and in the encoder, because there is nowhere else to add it. A field added to the
/// `excluded` list changes `EXCLUDED_FIELDS`, which a test pins to exactly `["authorization"]`.
macro_rules! transition {
    (
        body { $($field:ident : $type:ty => $encode:ident),* $(,)? }
        excluded { $($excluded:ident : $excluded_type:ty),* $(,)? }
    ) => {
        /// A prepared change of numerical representation.
        ///
        /// Everything about it is fixed at preparation, including the admission that authorises it.
        /// The only thing that happens later is activation, which is a compare-and-swap.
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub struct NumericalRepresentationTransition {
            $($field: $type,)*
            $($excluded: $excluded_type,)*
        }

        impl NumericalRepresentationTransition {
            /// Every field the admission payload hash covers, in encoding order.
            pub const BODY_FIELDS: &'static [&'static str] = &[$(stringify!($field)),*];

            /// Every field it does not. Pinned by a test to exactly one name.
            pub const EXCLUDED_FIELDS: &'static [&'static str] = &[$(stringify!($excluded)),*];

            /// Builds a transition. Every field is required; there is no builder to leave one unset.
            #[allow(clippy::too_many_arguments)]
            pub fn new($($field: $type,)* $($excluded: $excluded_type,)*) -> StateResult<Self> {
                let transition = Self { $($field,)* $($excluded,)* };
                transition.admit()?;
                Ok(transition)
            }

            $(
                #[must_use]
                pub const fn $field(&self) -> &$type {
                    &self.$field
                }
            )*

            $(
                #[must_use]
                pub const fn $excluded(&self) -> &$excluded_type {
                    &self.$excluded
                }
            )*

            /// The canonical body: every field of `BODY_FIELDS`, in order, and nothing else.
            fn encode_body(&self, writer: &mut CanonicalWriter) {
                writer.text("numerical-representation-transition");
                $(transition!(@put writer, self.$field, $encode);)*
            }
        }
    };
    (@put $writer:ident, $value:expr, id) => { $writer.u64($value.get()) };
    (@put $writer:ident, $value:expr, version) => { $writer.u64($value.get()) };
    (@put $writer:ident, $value:expr, epoch) => { $writer.u64($value.get()) };
    (@put $writer:ident, $value:expr, digest) => { $writer.digest(&$value) };
    (@put $writer:ident, $value:expr, nested) => { $value.encode($writer) };
    (@put $writer:ident, $value:expr, hashed) => { $writer.digest($value.hash()) };
    // An anchor is its variant and its hash. Writing only the hash would let a genesis and a
    // previous-commit anchor carrying the same digest encode alike.
    (@put $writer:ident, $value:expr, anchor) => {
        match &$value {
            tenta_core_types::StepCommitAnchor::Genesis { request, genesis_hash } => {
                $writer.text("genesis");
                $writer.u64(request.get());
                $writer.digest(genesis_hash);
            }
            tenta_core_types::StepCommitAnchor::Previous { commit, commit_hash } => {
                $writer.text("previous");
                $writer.u64(commit.get());
                $writer.digest(commit_hash);
            }
        }
    };
    (@put $writer:ident, $value:expr, root) => { $writer.digest($value.root()) };
    (@put $writer:ident, $value:expr, text) => { $writer.text($value.as_str()) };
    (@put $writer:ident, $value:expr, optional_nested) => {
        match &$value {
            Some(inner) => {
                $writer.text("present");
                inner.encode($writer);
            }
            None => $writer.text("absent"),
        }
    };
}

transition! {
    body {
        id: NumericalRepresentationTransitionId => id,
        state: StateId => id,
        source: StateRepresentationRequirement => nested,
        source_writer_epoch: WriterEpoch => epoch,
        source_commit: StepCommitAnchor => anchor,
        target_version: StateVersion => version,
        target_encoding_map: ResolvedStateEncodingMap => root,
        target_lineage_root: NumericalLineageRoot => hashed,
        target_fingerprint: StateNumericalFingerprint => hashed,
        accumulated_error_contract: StateErrorContractId => id,
        prepared_manifest: ContentHash => digest,
        exact_backing: Option<ExactBackingEvidence> => optional_nested,
        durability: StepDurabilityClass => text,
        orphan_refs: ProvisionalStateRefSet => nested,
    }
    excluded {
        authorization: AdmissionToken,
    }
}

impl NumericalRepresentationTransition {
    /// Refuses a transition whose target version is not the version its source expects.
    ///
    /// Chapter 17.3 states it as an equality and it is one here: a maintenance commit does not move
    /// the logical version, so a target version that differs from the source's expectation is a
    /// transition that would have to move it.
    pub fn admit(&self) -> StateResult<()> {
        if self.target_version != self.source.expected_version() {
            return Err(StateRefusal::TransitionVersionMismatch {
                source: self.source.expected_version(),
                target: self.target_version,
            });
        }
        Ok(())
    }

    /// The hash an admission is granted against: a domain-separated hash of the canonical body,
    /// with `authorization` excluded and nothing else.
    pub fn admission_payload_hash(&self) -> StateResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        self.encode_body(&mut writer);
        writer.hash(crate::canonical::schema(
            "state-transition-admission-payload",
            1,
        )?)
    }
}

/// A transition activated at a committed safe point.
///
/// The only way a prepared lossy representation becomes the active one. It carries what the
/// activation actually published, so a caller does not have to ask again — and so the record of
/// what happened names the generation rather than "it worked".
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransitionActivation {
    transition: NumericalRepresentationTransitionId,
    safe_point: SafePointId,
    version: StateVersion,
    generation: u64,
    lineage_root: NumericalLineageRoot,
    fingerprint: StateNumericalFingerprint,
}

impl TransitionActivation {
    #[must_use]
    pub(crate) const fn new(
        transition: NumericalRepresentationTransitionId,
        safe_point: SafePointId,
        version: StateVersion,
        generation: u64,
        lineage_root: NumericalLineageRoot,
        fingerprint: StateNumericalFingerprint,
    ) -> Self {
        Self {
            transition,
            safe_point,
            version,
            generation,
            lineage_root,
            fingerprint,
        }
    }

    #[must_use]
    pub const fn transition(&self) -> NumericalRepresentationTransitionId {
        self.transition
    }

    #[must_use]
    pub const fn safe_point(&self) -> SafePointId {
        self.safe_point
    }

    /// The version, which is the same one it was before: a maintenance commit does not move it.
    #[must_use]
    pub const fn version(&self) -> StateVersion {
        self.version
    }

    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    #[must_use]
    pub const fn lineage_root(&self) -> &NumericalLineageRoot {
        &self.lineage_root
    }

    #[must_use]
    pub const fn fingerprint(&self) -> &StateNumericalFingerprint {
        &self.fingerprint
    }
}
