// =============================================================================
// File: manifest.rs
// Description: What one instance covers physically, and the object set that is published, leased,
//              copied, verified and collected as one thing or not at all.
// Example: StateBlockObjectSet::seal(&manifest, primary, sidecars, dependencies)?
// =============================================================================

//! A primary block is not a decodable block. Without its scales, its codebook, its rotation, its
//! outlier values and whatever calibration produced them, it is a byte range nothing can read. So
//! chapter 17.3 makes the whole group one unit — for publication, for leases, for copy-on-write,
//! for transfer, for checksum and AEAD verification, for durability and for garbage collection —
//! and this file is where "one unit" is a constructor that refuses.
//!
//! Four refusals, and they are the four ways a set can be wrong: something missing, something
//! extra, something twice, and something belonging to a different instance or a different range.
//! The fourth is the one that looks harmless and is not — a sidecar from the neighbouring range
//! decodes to numbers that are wrong rather than to an error.

use crate::canonical::CanonicalWriter;
use crate::encoding::instance::StateEncodingInstanceId;
use crate::encoding::lineage::NumericalLineageRoot;
use crate::encoding::profile::OutlierSidecarKind;
use crate::error::{StateRefusal, StateResult};
use crate::identity::StateRange;
use crate::representation::StateLayout;
use std::fmt;
use tenta_core_types::ContentHash;
use tenta_core_types::MemorySpaceId;
use tenta_device::state::StateTierKind;

/// What kind of object one reference points at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum StateObjectKind {
    Primary,
    Sidecar(OutlierSidecarKind),
    CalibrationResult,
    DecoderMetadata,
}

impl StateObjectKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Primary => "primary",
            Self::Sidecar(kind) => kind.as_str(),
            Self::CalibrationResult => "calibration-result",
            Self::DecoderMetadata => "decoder-metadata",
        }
    }
}

impl fmt::Display for StateObjectKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One object, named by content and bound to the instance and range it belongs to.
///
/// The instance and the range are *in the reference*, which is what makes a foreign object
/// detectable: a sidecar from another range has the same kind and a different owner, and a set that
/// carried only content hashes could not tell them apart.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EncodedObjectRef {
    kind: StateObjectKind,
    instance: StateEncodingInstanceId,
    range: StateRange,
    content: ContentHash,
}

impl EncodedObjectRef {
    #[must_use]
    pub const fn new(
        kind: StateObjectKind,
        instance: StateEncodingInstanceId,
        range: StateRange,
        content: ContentHash,
    ) -> Self {
        Self {
            kind,
            instance,
            range,
            content,
        }
    }

    #[must_use]
    pub const fn kind(&self) -> StateObjectKind {
        self.kind
    }

    #[must_use]
    pub const fn instance(&self) -> &StateEncodingInstanceId {
        &self.instance
    }

    #[must_use]
    pub const fn range(&self) -> StateRange {
        self.range
    }

    #[must_use]
    pub const fn content(&self) -> &ContentHash {
        &self.content
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text(self.kind.as_str());
        writer.digest(self.instance.hash());
        writer.u64(self.range.start());
        writer.u64(self.range.end());
        writer.digest(&self.content);
    }
}

/// A dependency of the primary that is not a sidecar: the calibration result and the decoder
/// metadata.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateObjectDependency(EncodedObjectRef);

impl StateObjectDependency {
    /// Builds a dependency, refusing an object kind that is not one.
    pub fn new(object: EncodedObjectRef) -> StateResult<Self> {
        match object.kind() {
            StateObjectKind::CalibrationResult | StateObjectKind::DecoderMetadata => {
                Ok(Self(object))
            }
            other => Err(StateRefusal::ObjectSetForeignMember { kind: other }),
        }
    }

    #[must_use]
    pub const fn object(&self) -> &EncodedObjectRef {
        &self.0
    }
}

/// Everything one instance says about the part of a representation it covers.
///
/// Chapter 17.3's list, in one value: the instance, the logical range, the physical layout, the
/// tier and memory space, the sidecars, the calibration result, the decoder metadata, the error
/// proof and the object set that carries them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateEncodingInstanceManifest {
    instance: StateEncodingInstanceId,
    range: StateRange,
    layout: StateLayout,
    tier: StateTierKind,
    memory_space: MemorySpaceId,
    sidecars: Vec<EncodedObjectRef>,
    calibration_result: Option<EncodedObjectRef>,
    decoder_metadata: Option<EncodedObjectRef>,
    lineage_root: NumericalLineageRoot,
    error_proof: Option<ContentHash>,
}

impl StateEncodingInstanceManifest {
    /// Builds a manifest, sorting the sidecars canonically and refusing a duplicate kind.
    ///
    /// Sorting here rather than asking the caller to is deliberate: the canonical order is part of
    /// the digest, and a manifest whose order depended on the caller would produce two digests for
    /// one manifest.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        instance: StateEncodingInstanceId,
        range: StateRange,
        layout: StateLayout,
        tier: StateTierKind,
        memory_space: MemorySpaceId,
        sidecars: Vec<EncodedObjectRef>,
        calibration_result: Option<EncodedObjectRef>,
        decoder_metadata: Option<EncodedObjectRef>,
        lineage_root: NumericalLineageRoot,
        error_proof: Option<ContentHash>,
    ) -> StateResult<Self> {
        let mut sorted = sidecars;
        sorted.sort();
        for pair in sorted.windows(2) {
            if let [left, right] = pair
                && left.kind() == right.kind()
            {
                return Err(StateRefusal::ObjectSetDuplicate { kind: left.kind() });
            }
        }
        for object in &sorted {
            if object.instance() != &instance || object.range() != range {
                return Err(StateRefusal::ObjectSetForeignMember {
                    kind: object.kind(),
                });
            }
        }
        Ok(Self {
            instance,
            range,
            layout,
            tier,
            memory_space,
            sidecars: sorted,
            calibration_result,
            decoder_metadata,
            lineage_root,
            error_proof,
        })
    }

    #[must_use]
    pub const fn instance(&self) -> &StateEncodingInstanceId {
        &self.instance
    }

    #[must_use]
    pub const fn range(&self) -> StateRange {
        self.range
    }

    #[must_use]
    pub const fn layout(&self) -> StateLayout {
        self.layout
    }

    #[must_use]
    pub const fn tier(&self) -> StateTierKind {
        self.tier
    }

    #[must_use]
    pub const fn memory_space(&self) -> MemorySpaceId {
        self.memory_space
    }

    #[must_use]
    pub fn sidecars(&self) -> &[EncodedObjectRef] {
        &self.sidecars
    }

    #[must_use]
    pub const fn calibration_result(&self) -> Option<&EncodedObjectRef> {
        self.calibration_result.as_ref()
    }

    #[must_use]
    pub const fn decoder_metadata(&self) -> Option<&EncodedObjectRef> {
        self.decoder_metadata.as_ref()
    }

    #[must_use]
    pub const fn lineage_root(&self) -> &NumericalLineageRoot {
        &self.lineage_root
    }

    /// The proof that this instance's error is what its contract says. Present for a lossy instance
    /// and absent for an exact one.
    #[must_use]
    pub const fn error_proof(&self) -> Option<&ContentHash> {
        self.error_proof.as_ref()
    }

    /// The dependencies this manifest declares, in canonical order.
    ///
    /// Calibration result then decoder metadata, both optional, and the order is fixed here so the
    /// object set's union has one canonical form rather than the caller's.
    pub fn dependencies(&self) -> StateResult<Vec<StateObjectDependency>> {
        let mut dependencies = Vec::new();
        if let Some(object) = &self.calibration_result {
            dependencies.push(StateObjectDependency::new(object.clone())?);
        }
        if let Some(object) = &self.decoder_metadata {
            dependencies.push(StateObjectDependency::new(object.clone())?);
        }
        Ok(dependencies)
    }

    /// The manifest's digest.
    pub fn digest(&self) -> StateResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.text("state-encoding-instance-manifest");
        writer.digest(self.instance.hash());
        writer.u64(self.range.start());
        writer.u64(self.range.end());
        writer.text(&format!("{}", self.layout));
        writer.text(self.tier.as_str());
        writer.u64(self.memory_space.get());
        writer.u64(self.sidecars.len() as u64);
        for sidecar in &self.sidecars {
            sidecar.encode(&mut writer);
        }
        match &self.calibration_result {
            Some(object) => {
                writer.text("calibration");
                object.encode(&mut writer);
            }
            None => writer.text("no-calibration"),
        }
        match &self.decoder_metadata {
            Some(object) => {
                writer.text("decoder");
                object.encode(&mut writer);
            }
            None => writer.text("no-decoder"),
        }
        writer.digest(self.lineage_root.hash());
        match &self.error_proof {
            Some(proof) => {
                writer.text("error-proof");
                writer.digest(proof);
            }
            None => writer.text("no-error-proof"),
        }
        writer.hash(crate::canonical::schema("state-instance-manifest", 1)?)
    }
}

/// The atomic unit of publication, lease, copy-on-write, transfer, verification, durability and
/// garbage collection.
///
/// The only constructor is [`Self::seal`], and it takes the manifest as the authority: the sidecars
/// must be exactly the manifest's canonical union and the dependencies exactly the manifest's. A
/// set assembled from a caller's idea of what belongs together is the thing chapter 17.3 forbids.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateBlockObjectSet {
    manifest: ContentHash,
    primary: EncodedObjectRef,
    sidecars: Vec<EncodedObjectRef>,
    dependencies: Vec<StateObjectDependency>,
    root: ContentHash,
}

impl StateBlockObjectSet {
    /// Seals a set against its manifest.
    ///
    /// Four refusals, each a way the set can be wrong:
    ///
    /// - **missing** — the manifest declares a sidecar or a dependency the set does not carry;
    /// - **extra** — the set carries one the manifest does not declare;
    /// - **duplicate** — the set carries one twice;
    /// - **foreign** — an object belongs to another instance or another range.
    pub fn seal(
        manifest: &StateEncodingInstanceManifest,
        primary: EncodedObjectRef,
        sidecars: Vec<EncodedObjectRef>,
        dependencies: Vec<StateObjectDependency>,
    ) -> StateResult<Self> {
        if primary.kind() != StateObjectKind::Primary {
            return Err(StateRefusal::ObjectSetForeignMember {
                kind: primary.kind(),
            });
        }
        Self::admit_membership(manifest, &primary)?;

        let mut sorted = sidecars;
        sorted.sort();
        for pair in sorted.windows(2) {
            if let [left, right] = pair
                && left == right
            {
                return Err(StateRefusal::ObjectSetDuplicate { kind: left.kind() });
            }
        }
        for object in &sorted {
            Self::admit_membership(manifest, object)?;
        }
        // Exactly the manifest's union: same length and same members, compared as values. Longer is
        // "extra", shorter is "missing", and a different member of the same length is caught by the
        // equality because the reference carries the instance, the range and the content.
        if sorted.len() != manifest.sidecars().len() {
            return Err(if sorted.len() < manifest.sidecars().len() {
                StateRefusal::ObjectSetMissingMember
            } else {
                StateRefusal::ObjectSetExtraMember
            });
        }
        if sorted != manifest.sidecars() {
            return Err(StateRefusal::ObjectSetExtraMember);
        }

        let declared = manifest.dependencies()?;
        let mut sorted_dependencies = dependencies;
        sorted_dependencies.sort();
        for object in &sorted_dependencies {
            Self::admit_membership(manifest, object.object())?;
        }
        let mut declared_sorted = declared;
        declared_sorted.sort();
        if sorted_dependencies.len() != declared_sorted.len() {
            return Err(if sorted_dependencies.len() < declared_sorted.len() {
                StateRefusal::ObjectSetMissingMember
            } else {
                StateRefusal::ObjectSetExtraMember
            });
        }
        if sorted_dependencies != declared_sorted {
            return Err(StateRefusal::ObjectSetExtraMember);
        }

        let manifest_hash = manifest.digest()?;
        let mut writer = CanonicalWriter::new();
        writer.text("state-block-object-set");
        writer.digest(&manifest_hash);
        primary.encode(&mut writer);
        writer.u64(sorted.len() as u64);
        for sidecar in &sorted {
            sidecar.encode(&mut writer);
        }
        writer.u64(sorted_dependencies.len() as u64);
        for dependency in &sorted_dependencies {
            dependency.object().encode(&mut writer);
        }
        let root = writer.hash(crate::canonical::schema("state-object-set", 1)?)?;
        Ok(Self {
            manifest: manifest_hash,
            primary,
            sidecars: sorted,
            dependencies: sorted_dependencies,
            root,
        })
    }

    #[must_use]
    pub const fn manifest(&self) -> &ContentHash {
        &self.manifest
    }

    #[must_use]
    pub const fn primary(&self) -> &EncodedObjectRef {
        &self.primary
    }

    #[must_use]
    pub fn sidecars(&self) -> &[EncodedObjectRef] {
        &self.sidecars
    }

    #[must_use]
    pub fn dependencies(&self) -> &[StateObjectDependency] {
        &self.dependencies
    }

    /// The canonical root of the whole set. What a publication, a transfer and a GC pass compare.
    #[must_use]
    pub const fn root(&self) -> &ContentHash {
        &self.root
    }

    fn admit_membership(
        manifest: &StateEncodingInstanceManifest,
        object: &EncodedObjectRef,
    ) -> StateResult<()> {
        if object.instance() != manifest.instance() || object.range() != manifest.range() {
            return Err(StateRefusal::ObjectSetForeignMember {
                kind: object.kind(),
            });
        }
        Ok(())
    }
}

impl fmt::Display for StateBlockObjectSet {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "object set of {} sidecars and {} dependencies",
            self.sidecars.len(),
            self.dependencies.len()
        )
    }
}
