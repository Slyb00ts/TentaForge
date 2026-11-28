// =============================================================================
// File: lib.rs
// Description: The IR: an extensible set of dialects, the typed model semantics of chapter 9.1,
//              the effect set of chapter 9.5, the refusal vocabulary, and the registry every
//              operation resolves against.
// Example: let module = Module::empty(Dialect::Core);
// =============================================================================
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! `ir` holds what a graph *is*. `ir-verifier` holds the gate that decides whether one may be
//! executed; the two are separate crates because the gate has to be the only producer of the
//! verified value, and privacy is what makes that true.
//!
//! Four rules shape this crate, and each of them is a test rather than a paragraph:
//!
//! - the IR is a set of dialects, not a list of operators. An operation is a registered semantics,
//!   so a model family nobody has written yet costs no change to any type here;
//! - the semantics of a model family are typed data on the operation. Nothing downstream asks
//!   which model it is running, because there is nothing to ask;
//! - `Custom` is legal only as a registered, versioned semantics with a verifier, a reference,
//!   effects, a serialization and a lowering — and the registry that holds that is
//!   `tenta-quant`'s, not a second one built here;
//! - a refusal is a structured value with a class, a rule citation, a location and a defect. Never
//!   a `bool`, never a sentence, and never a catch-all variant.
//!
//! **Dependency direction.** `ir -> tensor -> quant -> core-types`, and `ir -> core-types`. There
//! is no edge back up, no edge to any backend, and no edge to `serving`; a test reads the manifests
//! and fails if one appears.

pub mod check;
pub mod effect;
pub mod execution;
pub mod frozen;
pub mod high;
pub mod identity;
pub mod lowering;
pub mod module;
pub mod onnx_registry;
pub mod onnx_schema;
pub mod refusal;
pub mod registry;
pub mod state;

pub use check::{CheckClass, RuleCitation};
pub use effect::{EffectSet, MissingEffect, ResourceClass, ResourceRef};
pub use execution::{
    CollectiveParticipation, CommunicatorMembership, EdgeExactness, ErrorContractRef,
    FusionBoundary, LossyEdge, Materialization, MidDecisions, NumericalLineageRoot, PlacementHint,
    ShardingSpec, TargetProfile,
};
pub use high::{
    AttentionIndexSpec, AttentionMemorySpec, AttentionWindow, ChunkEquivalenceContract,
    CompressiveAttentionSpec, ConvolutionStateSpec, CrossAttentionCachePolicy,
    CrossAttentionMaskSpec, CrossAttentionProjectionSpec, CrossAttentionSpec,
    CustomAttentionMemoryId, CustomFamily, CustomOperationId, CustomPositionEncodingId,
    DeltaUpdateRule, DenseKvSpec, DeterministicTieBreak, EncoderOutputStateSchema,
    ExpertCapacityPolicy, ExpertOverflowPolicy, ExpertSelectionSpec, GatedDeltaNetSpec, GatingSpec,
    HighSemanticSpec, IndexedSparseAttentionSpec, LatentCompressedAttentionSpec, LayerAssignment,
    LayeredPositionEncoding, LinearRecurrentAttentionSpec, MoERoutingSpec, ModalityInputContract,
    ModelOutputTransformPipeline, MultiAxisRotaryPositionSpec, MultimodalSequenceAssemblySpec,
    NormalizationSpec, NumericContractRef, OutputTransformOrderingVersion, OutputTransformStage,
    OutputTransformStageKind, PartialRotaryFraction, PartialRotaryPositionSpec, PatchLayoutSpec,
    PlaceholderContract, PositionAxisMapping, PositionEncodingSpec, PositionScaling,
    PositionSection, RecurrenceSpec, RecurrentStateLayout, RelativePositionSpec, RotaryInterleave,
    RotaryPositionSpec, RouterNormalization, RouterScoreFunction, SpatialMergeSpec, StateSchemaRef,
    TemporalAxisSpec, YarnPositionSpec,
};
pub use identity::{
    CommunicatorId, Dialect, DialectLevel, DomainDialect, ExpertId, OpId, ParticipantId, RegionId,
    StateSlot, TargetDialect, TokenId, ValueId,
};
pub use lowering::{LoweringStep, LoweringWitness, PlanTransform};
pub use module::{
    CommunicationKind, ControlFlowKind, CorePayload, CustomBackendOperation, GraphLimits,
    HighPayload, Module, Op, OperationPayload, Region, RegionScheduling, RngDraw, TargetPayload,
    Value, ValueType, WalkEntry,
};
pub use refusal::{
    IndexedSparseDefect, Location, MissingOperationElement, PositionSectionDefect,
    RecomputeObstacle, Refusal, RefusalKind, RefusalSet, SchedulingObstacle, SpecificationDefect,
    ValueRole, Verdict,
};
pub use registry::{
    CustomOperationElements, ElementConstraint, IrRegistry, OperandConstraint,
    OperationDeclaration, OperationRealization, OperationSemantics, OperationSignature,
    RealizationTarget, ShapeRelation,
};
pub use state::{
    StateAccessContract, StateAccessOperation, StateEncodingPhase, StateRepresentation,
    StateRepresentationPoint, StateTranscode,
};

// The P01 contracts, re-exported at the root so the two crates written against them keep
// compiling. See `frozen` for why they stay as they are.
pub use frozen::{
    Capability, CoreNode, CoreOperation, ElementType, HighNode, HighOperation, IrError,
    MAX_TENSOR_ELEMENTS, NodeId, PositionEncoding, ProjectionRole, StateAccess, StateEffect,
    StateKind, TensorSpec, WeightEncoding, state_effect,
};

/// The graph-local identities do not interconvert, and the proof is a compilation that must fail.
///
/// ```compile_fail
/// use tenta_ir::{OpId, ValueId};
///
/// fn operand(_value: ValueId) {}
///
/// fn main() {
///     operand(OpId::new(1));
/// }
/// ```
///
/// The same holds for a token and a value: awaiting a value would be a happens-before edge that
/// says nothing about when anything completed.
///
/// ```compile_fail
/// use tenta_ir::{TokenId, ValueId};
///
/// fn main() {
///     let token: TokenId = ValueId::new(1);
/// }
/// ```
pub mod graph_identities_do_not_interconvert {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    /// The dependency set is exactly this, and nothing else.
    ///
    /// Grepping for the names of crates one does not want passes for every name nobody thought of.
    /// This reads the `[dependencies]` table and compares the whole set, so a dependency on a
    /// backend, on `serving`, or on a crate that does not exist yet all fail the same way.
    /// `sha2` joined in TF-P02-080 S3: the ONNX entries' identities and realization rules are
    /// SHA-256 digests (`onnx_registry`), and the crate was already in the graph through
    /// `tenta-quant`.
    #[test]
    fn the_ir_depends_on_exactly_four_crates() {
        let manifest =
            std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"))
                .expect("the crate reads its own manifest");
        let mut declared: Vec<String> = Vec::new();
        let mut inside = false;
        for line in manifest.lines() {
            let line = line.trim();
            if line.starts_with('[') {
                inside = line == "[dependencies]";
                continue;
            }
            if !inside || line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some((name, _)) = line.split_once('=') {
                declared.push(
                    name.trim()
                        .split('.')
                        .next()
                        .unwrap_or(name)
                        .trim()
                        .to_owned(),
                );
            }
        }
        declared.sort_unstable();
        assert_eq!(
            declared,
            vec!["sha2", "tenta-core-types", "tenta-quant", "tenta-tensor"]
        );
    }

    #[test]
    fn the_frozen_p01_contracts_are_still_reachable_from_the_root() {
        assert_eq!(
            HighOperation::CausalAttention { gate: None }.required_capabilities(),
            &[Capability::KvState, Capability::CausalAttention]
        );
        assert!(TensorSpec::new(ElementType::F32, vec![0]).is_err());
    }
}
