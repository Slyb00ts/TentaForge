// =============================================================================
// File: fingerprint.rs
// Description: The semantic fingerprint of a stateful plan variant: one field list, generating the
//              struct, the draft, the canonical encoding and the name index together.
// Example: fingerprint.identity()?
// =============================================================================

//! Chapter 10 enumerates what a stateful variant's fingerprint contains. This module writes that
//! enumeration down **once**, in the invocation of [`fingerprint_fields!`], and derives four things
//! from it: the struct, the draft a caller fills in, the canonical encoding, and `FIELD_NAMES`.
//!
//! That is the whole design. The card's contract — "the set of fingerprint fields and the set of
//! canonically hashed fields come from one structure; there are not two independently maintained
//! lists" — is not a rule somebody keeps, because there is nowhere to keep a second list. A field
//! added to the struct is a field added to the encoder, in the same line.
//!
//! Two fields are marked `lineage` rather than `draft`: the numerical lineage root and the error
//! contract are **not** settable. They are filled from the [`NumericalLineage`] the variant was
//! built from, which is the same value the variant's numerical fingerprint comes from, so a plan
//! cannot carry a root from before a lossy transform while claiming a fingerprint from after it.
//!
//! Every encoder is fallible. Twelve of the enums below are `#[non_exhaustive]` upstream, and a
//! wildcard arm writing one shared tag would give two semantically different models one fingerprint
//! and one cache entry the day a variant is added — with no compilation error and no failing test.
//! An unknown variant is a refusal here, as it is everywhere else in this crate.
//!
//! What is deliberately absent is every name in [`crate::snapshot`]: no memory space, no tier, no
//! address, no exact relocatable layout, no representation or replica-set generation. A test reads
//! the source of this file and fails if one appears.

use crate::canonical::{CanonicalWriter, schema};
use crate::constraint::StateEncodingProfileRef;
use crate::error::{EncodableSubject, PlanRefusal, PlanResult};
use std::collections::BTreeSet;
use tenta_core_types::ContentHash;
use tenta_device::state::{StateAccessOperation, StateKernelAccessProfile};
use tenta_ir::{
    AttentionMemorySpec, AttentionWindow, ErrorContractRef, ExpertCapacityPolicy,
    ExpertOverflowPolicy, LayerAssignment, LayeredPositionEncoding, MoERoutingSpec,
    ModelOutputTransformPipeline, MultimodalSequenceAssemblySpec, NumericalLineageRoot,
    PositionEncodingSpec, PositionScaling, RotaryInterleave, RotaryPositionSpec,
};
use tenta_quant::{RegisteredSemanticId, SemanticName};

/// The identity of a model bundle.
///
/// It is defined here because nothing owns it yet: the signed bundle envelope of chapter 6 has no
/// card in P02 that builds it. What chapter 10 needs from it is an identity that cannot be spelled
/// two ways, so it is a canonical name and nothing more; the version and the hash are separate
/// fields of the fingerprint because chapter 10 lists them separately.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModelBundleId(SemanticName);

impl ModelBundleId {
    pub fn new(text: &str) -> PlanResult<Self> {
        Ok(Self(SemanticName::new(text)?))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }
}

/// The version of the state transcode graph a variant was planned against.
///
/// Invariant 58 makes every lossy edge of that graph propagate a budget. Changing the graph changes
/// which budgets apply, so the version is in the fingerprint and a variant planned under the old
/// graph does not answer a lookup made under the new one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateTranscodeGraphVersion(u32);

impl StateTranscodeGraphVersion {
    #[must_use]
    pub const fn new(version: u32) -> Self {
        Self(version)
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Occupies the position, in a draft, of a field the numerical lineage owns.
///
/// It carries nothing on purpose. The two fields it stands in for — the lineage root and the error
/// contract — are not settable: they come from the [`NumericalLineage`] the variant was compiled
/// along, which is the same value the numerical fingerprint is derived from. A draft that could
/// carry them would be a place to put a root from before a lossy transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OwnedByLineage;

macro_rules! fingerprint_fields {
    ($($(#[$meta:meta])* $source:ident $field:ident : $ty:ty => $encode:expr),+ $(,)?) => {
        /// The semantic fingerprint of one stateful plan variant.
        ///
        /// Every field is a field chapter 10 names, and every field is hashed. The fields are
        /// private with read-only accessors: the two the lineage owns must not be settable, and a
        /// struct where fourteen fields are public and two are not would be a shape that invites
        /// somebody to make the last two public too.
        #[derive(Clone, Debug, PartialEq)]
        pub struct StatefulVariantFingerprint {
            $($(#[$meta])* $field: $ty,)+
        }

        /// What a caller fills in.
        ///
        /// Same field list, same order. The two fields the numerical lineage owns appear as
        /// [`OwnedByLineage`], which carries nothing — so the draft has a place for every field
        /// chapter 10 names and no way to supply the two that would let a plan lie about its
        /// numerical history.
        #[derive(Clone, Debug, PartialEq)]
        pub struct StatefulVariantFingerprintDraft {
            $($(#[$meta])* pub $field: fingerprint_fields!(@draft_ty $source $ty),)+
        }

        impl StatefulVariantFingerprint {
            /// The names of the fields, in the order they are hashed.
            ///
            /// Generated from the same list as the struct, the draft and the encoder, so it is an
            /// index of what is hashed rather than a second claim about it. The completeness test
            /// walks this and varies each field in turn.
            pub const FIELD_NAMES: &'static [&'static str] = &[$(stringify!($field),)+];

            /// Builds a fingerprint from a draft and the lineage that owns the two numerical fields.
            #[must_use]
            pub fn new(draft: StatefulVariantFingerprintDraft, lineage: &NumericalLineage) -> Self {
                Self {
                    $($field: fingerprint_fields!(@take $source draft lineage $field),)+
                }
            }

            $(fingerprint_fields!(@accessor $(#[$meta])* $field : $ty);)+

            fn encode(&self, writer: &mut CanonicalWriter) -> PlanResult<()> {
                $(
                    {
                        let encoder: fn(&$ty, &mut CanonicalWriter) -> PlanResult<()> = $encode;
                        encoder(&self.$field, writer)?;
                    }
                )+
                Ok(())
            }
        }
    };
    (@draft_ty draft $ty:ty) => { $ty };
    (@draft_ty lineage $ty:ty) => { $crate::fingerprint::OwnedByLineage };
    (@take draft $draft:ident $lineage:ident $field:ident) => { $draft.$field };
    (@take lineage $draft:ident $lineage:ident numerical_lineage_root) => { $lineage.root().clone() };
    (@take lineage $draft:ident $lineage:ident error_contract) => { $lineage.error_contract().clone() };
    (@accessor $(#[$meta:meta])* $field:ident : $ty:ty) => {
        #[must_use]
        pub const fn $field(&self) -> &$ty {
            &self.$field
        }
    };
}

fingerprint_fields! {
    /// Which bundle. Chapter 10: `ModelBundleId`.
    draft model_bundle_id: ModelBundleId => |value: &ModelBundleId, writer: &mut CanonicalWriter| { writer.text(value.as_str()); Ok(()) },
    /// Which version of it.
    draft model_bundle_version: u32 => |value: &u32, writer: &mut CanonicalWriter| { writer.u32(*value); Ok(()) },
    /// The bundle's canonical body hash, which is what actually pins the weights.
    draft model_bundle_hash: ContentHash => |value: &ContentHash, writer: &mut CanonicalWriter| { writer.digest(value); Ok(()) },
    /// The state schema the variant was planned against.
    draft state_schema: ContentHash => |value: &ContentHash, writer: &mut CanonicalWriter| { writer.digest(value); Ok(()) },
    /// The encoding policy in force. Invariant 65: a policy is not a schema and not an instance.
    draft encoding_policy: ContentHash => |value: &ContentHash, writer: &mut CanonicalWriter| { writer.digest(value); Ok(()) },
    /// Full immutable profile references, body and schema hashes included (invariant 80).
    draft encoding_profile_refs: BTreeSet<StateEncodingProfileRef> => encode_profile_refs,
    /// The root of the canonical resolved encoding map (invariant 66).
    draft resolved_encoding_map_root: ContentHash => |value: &ContentHash, writer: &mut CanonicalWriter| { writer.digest(value); Ok(()) },
    /// The lineage this variant continues. Owned by the `NumericalLineage`, not settable: a lossy
    /// transform makes a new one (invariant 6) and this must move with it.
    lineage numerical_lineage_root: NumericalLineageRoot
        => |value: &NumericalLineageRoot, writer: &mut CanonicalWriter| { writer.digest(value.hash()); Ok(()) },
    /// The error contract pinned to that lineage. Owned by the `NumericalLineage` for the same
    /// reason.
    lineage error_contract: ErrorContractRef
        => |value: &ErrorContractRef, writer: &mut CanonicalWriter| { writer.digest(value.hash()); Ok(()) },
    /// Which transcode graph the plan's edges came from.
    draft state_transcode_graph_version: StateTranscodeGraphVersion
        => |value: &StateTranscodeGraphVersion, writer: &mut CanonicalWriter| { writer.u32(value.get()); Ok(()) },
    /// The kernel access profiles the variant requires (invariant 57).
    draft kernel_access_profiles: Vec<StateKernelAccessProfile> => encode_access_profiles,
    /// Position encoding semantics, per layer assignment.
    draft position_spec: Vec<LayeredPositionEncoding> => encode_position_specs,
    /// Attention memory semantics.
    draft attention_spec: Vec<AttentionMemorySpec> => encode_attention_specs,
    /// Mixture-of-experts routing semantics, when the model has any.
    draft routing_spec: Option<MoERoutingSpec> => encode_routing_spec,
    /// Multimodal sequence assembly semantics, when the model has any.
    draft sequence_spec: Option<MultimodalSequenceAssemblySpec> => encode_sequence_spec,
    /// The ordered output transform pipeline.
    draft output_spec: ModelOutputTransformPipeline => encode_output_spec,
}

impl StatefulVariantFingerprint {
    /// The single hash two lookups compare.
    ///
    /// Domain-separated by schema name and version, so a fingerprint taken under an older
    /// canonicalization cannot compare equal to one taken under a newer one (invariant 74).
    pub fn identity(&self) -> PlanResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        self.encode(&mut writer)?;
        Ok(writer.hash(schema("plan-stateful-variant-fingerprint", 1)?))
    }
}

// ---- encoders ---------------------------------------------------------------------------------
//
// Everything below turns one field into bytes. None of it decides *which* fields there are; that
// question is answered once, above. Every wildcard arm is a refusal, never a shared tag.

fn unencodable<T>(subject: EncodableSubject) -> PlanResult<T> {
    Err(PlanRefusal::UnencodableVariant { subject })
}

fn encode_semantic(id: &RegisteredSemanticId, writer: &mut CanonicalWriter) {
    writer.text(id.namespace().as_str());
    writer.text(id.name().as_str());
    writer.u32(id.version().get());
    writer.digest(id.schema_hash());
}

fn encode_profile_refs(
    refs: &BTreeSet<StateEncodingProfileRef>,
    writer: &mut CanonicalWriter,
) -> PlanResult<()> {
    writer.count(refs.len());
    for entry in refs {
        entry.encode(writer)?;
    }
    Ok(())
}

pub(crate) fn access_operation_tag(operation: StateAccessOperation) -> PlanResult<u8> {
    match operation {
        StateAccessOperation::Read => Ok(1),
        StateAccessOperation::Append => Ok(2),
        StateAccessOperation::Rewrite => Ok(3),
        _ => unencodable(EncodableSubject::StateAccessOperation),
    }
}

fn encode_access_profiles(
    profiles: &Vec<StateKernelAccessProfile>,
    writer: &mut CanonicalWriter,
) -> PlanResult<()> {
    writer.count(profiles.len());
    for profile in profiles {
        writer.tag(access_operation_tag(profile.operation)?);
        writer
            .text(profile.encoding.name())
            .u32(profile.encoding.version());
        writer.tag(crate::constraint::phase_tag(profile.phase)?);
        writer.tag(crate::constraint::layout_tag(profile.layout)?);
        writer.u32(profile.alignment.0);
        writer.bool(profile.mutable_access);
    }
    Ok(())
}

fn encode_rotary(rotary: &RotaryPositionSpec, writer: &mut CanonicalWriter) -> PlanResult<()> {
    writer.u32(rotary.rotary_dim());
    writer.f64(rotary.base());
    writer.tag(match rotary.interleave() {
        RotaryInterleave::Interleaved => 1,
        RotaryInterleave::Halved => 2,
        _ => return unencodable(EncodableSubject::RotaryInterleave),
    });
    writer.u32(rotary.original_context());
    match rotary.scaling() {
        PositionScaling::None => {
            writer.tag(1);
        }
        PositionScaling::Linear { factor } => {
            writer.tag(2).f64(factor);
        }
        PositionScaling::Ntk { factor } => {
            writer.tag(3).f64(factor);
        }
        _ => return unencodable(EncodableSubject::PositionScaling),
    }
    Ok(())
}

fn encode_position_spec(
    spec: &PositionEncodingSpec,
    writer: &mut CanonicalWriter,
) -> PlanResult<()> {
    match spec {
        PositionEncodingSpec::Rotary(rotary) => {
            writer.tag(1);
            encode_rotary(rotary, writer)?;
        }
        PositionEncodingSpec::PartialRotary(partial) => {
            writer.tag(2);
            encode_rotary(&partial.rotary, writer)?;
            writer
                .u32(partial.fraction.numerator())
                .u32(partial.fraction.denominator());
        }
        PositionEncodingSpec::MultiAxisRotary(multi) => {
            writer.tag(3);
            encode_rotary(&multi.rotary, writer)?;
            writer.count(multi.sections.len());
            for section in &multi.sections {
                writer.text(section.name().as_str()).u32(section.width());
            }
            let entries = multi.axis_mapping.entries();
            writer.count(entries.len());
            for (axis, section) in entries {
                writer.text(axis.as_str()).text(section.as_str());
            }
        }
        PositionEncodingSpec::Yarn(yarn) => {
            writer.tag(4);
            encode_rotary(&yarn.rotary, writer)?;
            writer
                .f64(yarn.factor)
                .f64(yarn.beta_fast)
                .f64(yarn.beta_slow)
                .f64(yarn.attention_factor);
        }
        PositionEncodingSpec::Relative(relative) => {
            writer.tag(5);
            writer.u32(relative.buckets).u32(relative.max_distance);
        }
        PositionEncodingSpec::None => {
            writer.tag(6);
        }
        PositionEncodingSpec::Custom(custom) => {
            writer.tag(7);
            encode_semantic(custom.id(), writer);
        }
        _ => return unencodable(EncodableSubject::PositionEncodingSpec),
    }
    Ok(())
}

fn encode_position_specs(
    specs: &Vec<LayeredPositionEncoding>,
    writer: &mut CanonicalWriter,
) -> PlanResult<()> {
    writer.count(specs.len());
    for layered in specs {
        encode_position_spec(&layered.encoding, writer)?;
        match &layered.layers {
            LayerAssignment::AllLayers => {
                writer.tag(1);
            }
            LayerAssignment::Layers(layers) => {
                writer.tag(2).count(layers.len());
                for layer in layers {
                    writer.u32(*layer);
                }
            }
            _ => return unencodable(EncodableSubject::LayerAssignment),
        }
    }
    Ok(())
}

fn encode_window(window: AttentionWindow, writer: &mut CanonicalWriter) -> PlanResult<()> {
    match window {
        AttentionWindow::Full => {
            writer.tag(1);
        }
        AttentionWindow::Sliding { width } => {
            writer.tag(2).u32(width);
        }
        _ => return unencodable(EncodableSubject::AttentionWindow),
    }
    Ok(())
}

fn tie_break_tag(tie_break: tenta_ir::DeterministicTieBreak) -> PlanResult<u8> {
    match tie_break {
        tenta_ir::DeterministicTieBreak::LowestIndex => Ok(1),
        tenta_ir::DeterministicTieBreak::HighestScoreThenLowestIndex => Ok(2),
        _ => unencodable(EncodableSubject::DeterministicTieBreak),
    }
}

fn encode_state_schema_ref(schema_ref: &tenta_ir::StateSchemaRef, writer: &mut CanonicalWriter) {
    encode_semantic(&schema_ref.schema, writer);
    writer.u32(schema_ref.version.get());
}

fn encode_attention_specs(
    specs: &Vec<AttentionMemorySpec>,
    writer: &mut CanonicalWriter,
) -> PlanResult<()> {
    writer.count(specs.len());
    for spec in specs {
        match spec {
            AttentionMemorySpec::DenseKv(dense) => {
                writer.tag(1);
                writer
                    .u32(dense.query_heads)
                    .u32(dense.kv_heads)
                    .u32(dense.head_dim);
                encode_window(dense.window, writer)?;
            }
            AttentionMemorySpec::LatentCompressed(latent) => {
                writer.tag(2).u32(latent.latent_dim);
                encode_semantic(&latent.projection, writer);
                encode_state_schema_ref(&latent.state_schema, writer);
            }
            AttentionMemorySpec::IndexedSparse(indexed) => {
                writer.tag(3);
                encode_semantic(&indexed.index.builder, writer);
                writer.u32(indexed.index.version.get());
                writer.u32(indexed.top_k);
                writer.tag(tie_break_tag(indexed.tie_break)?);
                encode_state_schema_ref(&indexed.state_schema, writer);
                writer.digest(indexed.numeric_contract.hash());
            }
            AttentionMemorySpec::Compressive(compressive) => {
                writer.tag(4);
                encode_window(compressive.window, writer)?;
                encode_semantic(&compressive.compressor, writer);
                encode_state_schema_ref(&compressive.state_schema, writer);
            }
            AttentionMemorySpec::Custom(custom) => {
                writer.tag(5);
                encode_semantic(custom.id(), writer);
            }
            _ => return unencodable(EncodableSubject::AttentionMemorySpec),
        }
    }
    Ok(())
}

fn encode_routing_spec(
    spec: &Option<MoERoutingSpec>,
    writer: &mut CanonicalWriter,
) -> PlanResult<()> {
    let Some(routing) = spec else {
        writer.tag(0);
        return Ok(());
    };
    writer.tag(1);
    encode_semantic(&routing.score.score, writer);
    writer.u32(routing.selection.top_k());
    match routing.selection.groups() {
        Some(groups) => {
            writer.tag(1).u32(groups);
        }
        None => {
            writer.tag(0);
        }
    }
    encode_semantic(&routing.normalization.normalization, writer);
    writer.count(routing.shared_experts.len());
    for expert in &routing.shared_experts {
        writer.u32(expert.get());
    }
    match routing.capacity {
        ExpertCapacityPolicy::Unbounded => {
            writer.tag(1);
        }
        ExpertCapacityPolicy::Factor {
            numerator,
            denominator,
        } => {
            writer.tag(2).u32(numerator).u32(denominator);
        }
        _ => return unencodable(EncodableSubject::ExpertCapacityPolicy),
    }
    match routing.overflow {
        Some(ExpertOverflowPolicy::Drop) => {
            writer.tag(1);
        }
        Some(ExpertOverflowPolicy::RouteToShared) => {
            writer.tag(2);
        }
        Some(ExpertOverflowPolicy::Fail) => {
            writer.tag(3);
        }
        Some(_) => return unencodable(EncodableSubject::ExpertOverflowPolicy),
        None => {
            writer.tag(0);
        }
    }
    match routing.tie_break {
        Some(tie_break) => {
            writer.tag(1).tag(tie_break_tag(tie_break)?);
        }
        None => {
            writer.tag(0);
        }
    }
    Ok(())
}

fn encode_sequence_spec(
    spec: &Option<MultimodalSequenceAssemblySpec>,
    writer: &mut CanonicalWriter,
) -> PlanResult<()> {
    let Some(sequence) = spec else {
        writer.tag(0);
        return Ok(());
    };
    writer.tag(1).count(sequence.modalities.len());
    for modality in &sequence.modalities {
        writer.text(modality.modality.as_str());
        encode_semantic(&modality.encoder, writer);
    }
    writer.count(sequence.placeholders.len());
    for placeholder in &sequence.placeholders {
        writer
            .text(placeholder.modality.as_str())
            .u32(placeholder.token);
    }
    let dims = sequence.patch_layout.dims();
    writer.count(dims.len());
    for dim in dims {
        writer.u64(*dim);
    }
    match sequence.spatial_merge {
        Some(merge) => {
            writer.tag(1).u32(merge.factor);
        }
        None => {
            writer.tag(0);
        }
    }
    match &sequence.temporal_mapping {
        Some(temporal) => {
            writer
                .tag(1)
                .text(temporal.axis.as_str())
                .u32(temporal.stride);
        }
        None => {
            writer.tag(0);
        }
    }
    let entries = sequence.position_mapping.entries();
    writer.count(entries.len());
    for (axis, section) in entries {
        writer.text(axis.as_str()).text(section.as_str());
    }
    Ok(())
}

fn encode_output_spec(
    spec: &ModelOutputTransformPipeline,
    writer: &mut CanonicalWriter,
) -> PlanResult<()> {
    writer.count(spec.stages.len());
    for stage in &spec.stages {
        writer.text(stage.kind.as_str());
        encode_semantic(&stage.transform, writer);
    }
    match spec.ordering_version {
        Some(version) => {
            writer.tag(1).u32(version.get());
        }
        None => {
            writer.tag(0);
        }
    }
    Ok(())
}

// ---- numerical lineage --------------------------------------------------------------------------

/// Whether a plan transformation preserves the value exactly.
///
/// The lossy arm carries the two things invariants 6 and 58 require of one: the error contract it
/// is pinned to and the lineage it continues. Both are `Option` upstream, so a transformation that
/// declares neither is expressible — and refused here rather than admitted with a fingerprint that
/// did not move.
///
/// `Exact` carries nothing. An exact transformation computes the same value, so it *is* the same
/// lineage, and a rule hash on it would be a field the lineage never reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdmittedTransform {
    Exact,
    Lossy(tenta_ir::LossyEdge),
}

/// The numerical identity of a plan path.
///
/// A lossy transformation does not annotate a lineage; it *starts a new one*, whose root is a
/// domain-separated hash of the previous root and the edge. That is what makes "two paths differing
/// only in an admitted lossy transformation do not collide in a cache" a consequence of the type
/// rather than a promise about how callers use it.
///
/// It is threaded through the pipeline: [`crate::PipelineStage`]'s lowering stages each apply the
/// transform their pass declares, and the variant is built from the lineage that comes out — so the
/// fingerprint's lineage root, the fingerprint's error contract and the variant's numerical
/// fingerprint all come from this one value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NumericalLineage {
    root: NumericalLineageRoot,
    contract: ErrorContractRef,
    lossy_edges: u32,
}

impl NumericalLineage {
    /// A lineage with no loss in it yet.
    #[must_use]
    pub const fn exact(root: NumericalLineageRoot, contract: ErrorContractRef) -> Self {
        Self {
            root,
            contract,
            lossy_edges: 0,
        }
    }

    #[must_use]
    pub const fn root(&self) -> &NumericalLineageRoot {
        &self.root
    }

    #[must_use]
    pub const fn error_contract(&self) -> &ErrorContractRef {
        &self.contract
    }

    /// How many admitted lossy edges this lineage has been through.
    #[must_use]
    pub const fn lossy_edges(&self) -> u32 {
        self.lossy_edges
    }

    /// Applies a transformation, producing the lineage that follows it.
    ///
    /// An exact transformation leaves the root alone: it computes the same value, so it is the same
    /// lineage. A lossy one produces a new root and adopts the edge's error contract, and refuses if
    /// the edge declared no contract or no lineage of its own.
    pub fn apply(&self, transform: &AdmittedTransform) -> PlanResult<Self> {
        match transform {
            AdmittedTransform::Exact => Ok(self.clone()),
            AdmittedTransform::Lossy(edge) => {
                let contract = edge
                    .error_contract
                    .clone()
                    .ok_or(PlanRefusal::LossyTransformWithoutErrorContract)?;
                let declared = edge
                    .lineage
                    .clone()
                    .ok_or(PlanRefusal::LossyTransformWithoutLineage)?;
                let mut writer = CanonicalWriter::new();
                writer.digest(self.root.hash());
                writer.digest(declared.hash());
                writer.digest(contract.hash());
                writer.u32(self.lossy_edges);
                let root =
                    NumericalLineageRoot::new(writer.hash(schema("plan-numerical-lineage", 1)?));
                Ok(Self {
                    root,
                    contract,
                    lossy_edges: self.lossy_edges.saturating_add(1),
                })
            }
        }
    }

    /// The numerical fingerprint of this lineage: the root, the contract and the number of lossy
    /// edges behind it, in one hash.
    pub fn fingerprint(&self) -> PlanResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.digest(self.root.hash());
        writer.digest(self.contract.hash());
        writer.u32(self.lossy_edges);
        Ok(writer.hash(schema("plan-numerical-fingerprint", 1)?))
    }
}
