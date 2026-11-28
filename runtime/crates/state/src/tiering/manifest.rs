// =============================================================================
// File: manifest.rs
// Description: The physical manifest of one representation: an entry per block, each with its own
//              replica set, and a Merkle root over the entries that changes per block.
// Example: manifest.block_replica_set_root()
// =============================================================================

//! Chapter 17.4's central structural claim: **there is no single replica-set generation for a
//! state**. A copy-on-write, an append or a repair of one block makes a new entry for that block
//! and a new top-level root and generation, and leaves every other block's entry untouched.
//!
//! That is why the root is a Merkle root over per-block leaves rather than a hash of the whole
//! manifest: a consumer holding one block can be shown its leaf, and a change to another block is
//! visible as a different root without anything about this block's bytes having moved.
//!
//! And it is why equality of roots is not equality of the manifests: two roots being equal is
//! checked by comparing the canonical leaves, because a root is a lookup key and a lookup key is
//! never a proof.

use crate::canonical::CanonicalWriter;
use crate::encoding::StateErrorContractId;
use crate::encoding::instance::StateEncodingInstanceId;
use crate::encoding::lineage::NumericalLineageRoot;
use crate::encoding::map::ResolvedStateEncodingMap;
use crate::error::{StateRefusal, StateResult};
use crate::identity::{StateId, StateRange};
use crate::kind::StateKind;
use std::fmt;
use tenta_core_types::{ContentHash, MemorySpaceId, StateVersion, WriterEpoch};
use tenta_device::state::{StateEncodingPhase, StateTierKind};
use tenta_memory::{
    LogicalStateBlockId, ReplicaSetGeneration, RepresentationGeneration, StateReplicaId,
};

/// How a representation could be produced again instead of being kept.
///
/// The descriptor hash is what makes the claim checkable, which is the same rule `tenta-memory`'s
/// backing rule follows: a recompute nobody can name is not a recompute, and a recompute that is
/// not deterministic is not backing for an exact copy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeterministicRecomputeDescriptor {
    descriptor: ContentHash,
    deterministic: bool,
}

impl DeterministicRecomputeDescriptor {
    #[must_use]
    pub const fn new(descriptor: ContentHash, deterministic: bool) -> Self {
        Self {
            descriptor,
            deterministic,
        }
    }

    #[must_use]
    pub const fn descriptor(&self) -> &ContentHash {
        &self.descriptor
    }

    #[must_use]
    pub const fn deterministic(&self) -> bool {
        self.deterministic
    }

    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.digest(&self.descriptor);
        writer.text(if self.deterministic {
            "deterministic"
        } else {
            "non-deterministic"
        });
    }
}

/// One block of a representation, and where it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateBlockManifestEntry {
    logical_block: LogicalStateBlockId,
    logical_range: StateRange,
    replica_set: StateReplicaId,
    replica_set_generation: ReplicaSetGeneration,
    object_set_hash: ContentHash,
    encoding_instance: StateEncodingInstanceId,
    instance_manifest: ContentHash,
    phase: StateEncodingPhase,
    tier: StateTierKind,
    memory_space: MemorySpaceId,
}

impl StateBlockManifestEntry {
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub const fn new(
        logical_block: LogicalStateBlockId,
        logical_range: StateRange,
        replica_set: StateReplicaId,
        replica_set_generation: ReplicaSetGeneration,
        object_set_hash: ContentHash,
        encoding_instance: StateEncodingInstanceId,
        instance_manifest: ContentHash,
        phase: StateEncodingPhase,
        tier: StateTierKind,
        memory_space: MemorySpaceId,
    ) -> Self {
        Self {
            logical_block,
            logical_range,
            replica_set,
            replica_set_generation,
            object_set_hash,
            encoding_instance,
            instance_manifest,
            phase,
            tier,
            memory_space,
        }
    }

    #[must_use]
    pub const fn logical_block(&self) -> LogicalStateBlockId {
        self.logical_block
    }

    #[must_use]
    pub const fn logical_range(&self) -> StateRange {
        self.logical_range
    }

    #[must_use]
    pub const fn replica_set(&self) -> StateReplicaId {
        self.replica_set
    }

    #[must_use]
    pub const fn replica_set_generation(&self) -> ReplicaSetGeneration {
        self.replica_set_generation
    }

    #[must_use]
    pub const fn object_set_hash(&self) -> &ContentHash {
        &self.object_set_hash
    }

    #[must_use]
    pub const fn encoding_instance(&self) -> &StateEncodingInstanceId {
        &self.encoding_instance
    }

    #[must_use]
    pub const fn instance_manifest(&self) -> &ContentHash {
        &self.instance_manifest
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
    pub const fn phase(&self) -> StateEncodingPhase {
        self.phase
    }

    /// The same entry after this one block changed: a new set generation and a new object set.
    ///
    /// Everything else is carried over, because nothing else about the block moved — which is the
    /// property that makes "one block changed" visible as exactly one changed leaf.
    pub fn with_new_generation(&self, object_set_hash: ContentHash) -> StateResult<Self> {
        Ok(Self {
            replica_set_generation: self
                .replica_set_generation
                .successor()
                .map_err(StateRefusal::from)?,
            object_set_hash,
            ..self.clone()
        })
    }

    /// The canonical leaf chapter 17.4 names: block, range, replica set, set generation, object-set
    /// hash. Exactly those five and in that order.
    pub fn leaf(&self) -> StateResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.text("state-block-replica-leaf");
        writer.u64(self.logical_block.get());
        writer.u64(self.logical_range.start());
        writer.u64(self.logical_range.end());
        writer.u64(self.replica_set.get());
        writer.u64(self.replica_set_generation.get());
        writer.digest(&self.object_set_hash);
        writer.hash(crate::canonical::schema("state-block-replica-leaf", 1)?)
    }

    fn encode(&self, writer: &mut CanonicalWriter) -> StateResult<()> {
        writer.digest(&self.leaf()?);
        writer.digest(self.encoding_instance.hash());
        writer.digest(&self.instance_manifest);
        let phase = match self.phase {
            StateEncodingPhase::AtRest => "at-rest".to_owned(),
            StateEncodingPhase::InFlight => "in-flight".to_owned(),
            StateEncodingPhase::InUse => "in-use".to_owned(),
            // `StateEncodingPhase` is `#[non_exhaustive]`. A phase this build does not know is
            // written as itself: two unknown phases must not encode the same.
            other => format!("unknown-phase({other:?})"),
        };
        writer.text(&phase);
        writer.text(self.tier.as_str());
        writer.u64(self.memory_space.get());
        Ok(())
    }
}

/// Everything physical about one version of one state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateRepresentationManifest {
    state: StateId,
    state_kind: StateKind,
    version: StateVersion,
    writer_epoch: WriterEpoch,
    state_schema_version: u32,
    encoding_policy: u32,
    resolved_encoding_map: ResolvedStateEncodingMap,
    lineage_root: NumericalLineageRoot,
    error_contract: Option<StateErrorContractId>,
    representation_generation: RepresentationGeneration,
    block_replica_set_root: ContentHash,
    blocks: Vec<StateBlockManifestEntry>,
    exact_backing: Option<ContentHash>,
    recompute: Option<DeterministicRecomputeDescriptor>,
    canonical_hash: ContentHash,
}

impl StateRepresentationManifest {
    /// Seals a manifest: the root and the canonical hash are computed here and nowhere else.
    ///
    /// A manifest cannot exist with a root that is not the Merkle root of its own blocks, which is
    /// what lets every later comparison of a root be a comparison of something that was computed
    /// from the leaves it claims to summarise.
    #[allow(clippy::too_many_arguments)]
    pub fn seal(
        state: StateId,
        state_kind: StateKind,
        version: StateVersion,
        writer_epoch: WriterEpoch,
        state_schema_version: u32,
        encoding_policy: u32,
        resolved_encoding_map: ResolvedStateEncodingMap,
        lineage_root: NumericalLineageRoot,
        error_contract: Option<StateErrorContractId>,
        representation_generation: RepresentationGeneration,
        blocks: Vec<StateBlockManifestEntry>,
        exact_backing: Option<ContentHash>,
        recompute: Option<DeterministicRecomputeDescriptor>,
    ) -> StateResult<Self> {
        let mut sorted = blocks;
        sorted.sort_by_key(|entry| entry.logical_block().get());
        for pair in sorted.windows(2) {
            if let [left, right] = pair
                && left.logical_block() == right.logical_block()
            {
                return Err(StateRefusal::DuplicateManifestBlock {
                    block: left.logical_block(),
                });
            }
        }
        let block_replica_set_root = Self::merkle_root(&sorted)?;

        let mut writer = CanonicalWriter::new();
        writer.text("state-representation-manifest");
        writer.u64(state.get());
        writer.text(state_kind.as_str());
        writer.u64(version.get());
        writer.u64(writer_epoch.get());
        writer.u32(state_schema_version);
        writer.u32(encoding_policy);
        writer.digest(resolved_encoding_map.root());
        writer.digest(lineage_root.hash());
        match error_contract {
            Some(id) => {
                writer.text("error-contract");
                writer.u64(id.get());
            }
            None => writer.text("exact"),
        }
        writer.u64(representation_generation.get());
        writer.digest(&block_replica_set_root);
        writer.u64(sorted.len() as u64);
        for entry in &sorted {
            entry.encode(&mut writer)?;
        }
        match &exact_backing {
            Some(hash) => {
                writer.text("exact-backing");
                writer.digest(hash);
            }
            None => writer.text("no-exact-backing"),
        }
        match &recompute {
            Some(descriptor) => {
                writer.text("recompute");
                descriptor.encode(&mut writer);
            }
            None => writer.text("no-recompute"),
        }
        let canonical_hash = writer.hash(crate::canonical::schema("state-manifest", 1)?)?;

        Ok(Self {
            state,
            state_kind,
            version,
            writer_epoch,
            state_schema_version,
            encoding_policy,
            resolved_encoding_map,
            lineage_root,
            error_contract,
            representation_generation,
            block_replica_set_root,
            blocks: sorted,
            exact_backing,
            recompute,
            canonical_hash,
        })
    }

    #[must_use]
    pub const fn state(&self) -> StateId {
        self.state
    }

    #[must_use]
    pub const fn version(&self) -> StateVersion {
        self.version
    }

    #[must_use]
    pub const fn writer_epoch(&self) -> WriterEpoch {
        self.writer_epoch
    }

    #[must_use]
    pub const fn representation_generation(&self) -> RepresentationGeneration {
        self.representation_generation
    }

    /// The Merkle root over the per-block leaves.
    #[must_use]
    pub const fn block_replica_set_root(&self) -> &ContentHash {
        &self.block_replica_set_root
    }

    #[must_use]
    pub fn blocks(&self) -> &[StateBlockManifestEntry] {
        &self.blocks
    }

    #[must_use]
    pub const fn canonical_hash(&self) -> &ContentHash {
        &self.canonical_hash
    }

    #[must_use]
    pub const fn exact_backing(&self) -> Option<&ContentHash> {
        self.exact_backing.as_ref()
    }

    #[must_use]
    pub const fn recompute(&self) -> Option<&DeterministicRecomputeDescriptor> {
        self.recompute.as_ref()
    }

    #[must_use]
    pub const fn lineage_root(&self) -> &NumericalLineageRoot {
        &self.lineage_root
    }

    /// The manifest after one block changed.
    ///
    /// Chapter 17.4's rule as a method: the named block gets a new entry and a new set generation,
    /// every other entry is carried over unchanged, and the top-level root and representation
    /// generation move. A caller that wanted to change two blocks calls it twice, which is correct —
    /// two changes are two generations.
    pub fn with_block_changed(
        &self,
        block: LogicalStateBlockId,
        object_set_hash: ContentHash,
    ) -> StateResult<Self> {
        let mut blocks = Vec::with_capacity(self.blocks.len());
        let mut found = false;
        for entry in &self.blocks {
            if entry.logical_block() == block {
                blocks.push(entry.with_new_generation(object_set_hash.clone())?);
                found = true;
            } else {
                blocks.push(entry.clone());
            }
        }
        if !found {
            return Err(StateRefusal::UnknownManifestBlock { block });
        }
        Self::seal(
            self.state,
            self.state_kind,
            self.version,
            self.writer_epoch,
            self.state_schema_version,
            self.encoding_policy,
            self.resolved_encoding_map.clone(),
            self.lineage_root.clone(),
            self.error_contract,
            self.representation_generation
                .successor()
                .map_err(StateRefusal::from)?,
            blocks,
            self.exact_backing.clone(),
            self.recompute.clone(),
        )
    }

    /// Whether two manifests summarise the same set of blocks — by comparing the leaves.
    ///
    /// Chapter 17.4 in one method: "identical roots require an identical canonical leaf set, not
    /// merely the same hash without comparing the fields after the lookup". So a matching root is
    /// checked against the leaves, and a root that matches while the leaves do not is a *finding*.
    pub fn same_leaves(&self, other: &Self) -> StateResult<bool> {
        let equal_root = self.block_replica_set_root == other.block_replica_set_root;
        if self.blocks.len() != other.blocks.len() {
            if equal_root {
                return Err(StateRefusal::ReplicaRootCollision);
            }
            return Ok(false);
        }
        for (left, right) in self.blocks.iter().zip(other.blocks.iter()) {
            if left.leaf()? != right.leaf()? {
                if equal_root {
                    return Err(StateRefusal::ReplicaRootCollision);
                }
                return Ok(false);
            }
        }
        if !equal_root {
            return Err(StateRefusal::ReplicaRootCollision);
        }
        Ok(true)
    }

    fn merkle_root(blocks: &[StateBlockManifestEntry]) -> StateResult<ContentHash> {
        let mut level = Vec::with_capacity(blocks.len());
        for entry in blocks {
            level.push(entry.leaf()?);
        }
        // The node and the empty root are separate domains; this call used to hand the same schema
        // to both, which is the collapse `canonical::merkle_fold`'s contract exists to prevent.
        crate::canonical::merkle_fold(
            level,
            "state-block-replica-node",
            crate::canonical::schema("state-block-replica-node", 1)?,
            "state-block-replica-root-empty",
            crate::canonical::schema("state-block-replica-root", 1)?,
        )
    }
}

impl fmt::Display for StateRepresentationManifest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "manifest of {} v{} generation {} over {} blocks",
            self.state,
            self.version,
            self.representation_generation,
            self.blocks.len()
        )
    }
}
