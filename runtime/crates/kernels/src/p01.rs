// =============================================================================
// File: p01.rs
// Description: The four-field P01 key, kept whole with its tests, and the migration onto the
//              ten-field key of chapter 13.
// Example: p01::migrate(&P01KernelKey::proof_fill(256), &mut registry)?
// =============================================================================

//! `TF-P01-012` through `TF-P01-017` left a registry whose key was `(target, phase, semantic,
//! shape)`. Widening it to ten fields breaks every one of those keys, and the Definition of Ready
//! says the migration must not cost their tests. So the four-field key is here, unchanged, with the
//! four tests it came with — their assertions are the ones they were written with — and [`migrate`]
//! maps a P01 key onto a ten-field one.
//!
//! The module is crate-private. It is a migration source and a test corpus, not API: nothing
//! outside should acquire a four-field key, and the way to make sure of that is not to export one.
//!
//! What the migration has to invent, it invents from the P01 key and nothing else. The phase folds
//! into the shape class identity, because `Prefill` and `Decode` at one shape are two shape classes
//! and never two entries under one; the closed `KernelSemantic` enum becomes a registered semantic
//! whose name spells out the variant *and its payload*, so `QuantizedProjection(Query, Q4K)` and
//! `QuantizedProjection(Query, Q6K)` migrate to two identities rather than one.

use crate::error::KernelResult;
use crate::key::RegionOperation;
use crate::target::TargetClass;
use std::collections::BTreeMap;
use std::fmt;
use tenta_device::identity::AdapterPathKind;
use tenta_ir::{
    CoreOperation, DialectLevel, IrRegistry, OperandConstraint, OperationDeclaration,
    OperationRealization, OperationSignature, PositionEncoding, ProjectionRole, RealizationTarget,
    ShapeRelation, TargetDialect, WeightEncoding,
};
use tenta_quant::{
    BackendId, EffectDeclaration, RegisteredSemanticId, SemanticName, SemanticNamespace,
    SemanticVersion,
};

/// The namespace every migrated P01 semantic lands in.
pub const P01_NAMESPACE: &str = "p01-gfx1201";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Target {
    Gfx1201,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ExecutionPhase {
    Proof,
    Prefill,
    Decode,
}

impl ExecutionPhase {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Proof => "proof",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ShapeClass {
    pub batch: u32,
    pub sequence: u32,
    pub hidden: u32,
}

impl ShapeClass {
    pub fn new(batch: u32, sequence: u32, hidden: u32) -> Result<Self, KernelError> {
        if batch == 0 || sequence == 0 || hidden == 0 {
            return Err(KernelError::InvalidShape);
        }
        Ok(Self {
            batch,
            sequence,
            hidden,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum KernelSemantic {
    FillU32,
    TokenInput,
    EmbeddingGather(WeightEncoding),
    RmsNorm,
    QuantizedProjection(ProjectionRole, WeightEncoding),
    Rotary(PositionEncoding),
    KvCausalAttention(Option<WeightEncoding>),
    Add,
    GatedSilu(WeightEncoding, WeightEncoding, WeightEncoding),
    DeltaConvolution,
    DeltaRecurrentUpdate(
        WeightEncoding,
        WeightEncoding,
        WeightEncoding,
        WeightEncoding,
    ),
    LogitsProjection(WeightEncoding),
}

impl From<CoreOperation> for KernelSemantic {
    fn from(operation: CoreOperation) -> Self {
        match operation {
            CoreOperation::TokenInput => Self::TokenInput,
            CoreOperation::EmbeddingGather { weights } => Self::EmbeddingGather(weights),
            CoreOperation::RmsNorm => Self::RmsNorm,
            CoreOperation::QuantizedProjection { role, weights } => {
                Self::QuantizedProjection(role, weights)
            }
            CoreOperation::Rotary { encoding } => Self::Rotary(encoding),
            CoreOperation::KvCausalAttention { gate } => Self::KvCausalAttention(gate),
            CoreOperation::Add => Self::Add,
            CoreOperation::GatedSilu { gate, up, down } => Self::GatedSilu(gate, up, down),
            CoreOperation::DeltaConvolution => Self::DeltaConvolution,
            CoreOperation::DeltaRecurrentUpdate {
                qkv,
                alpha,
                beta,
                output,
            } => Self::DeltaRecurrentUpdate(qkv, alpha, beta, output),
            CoreOperation::LogitsProjection { weights } => Self::LogitsProjection(weights),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct KernelKey {
    pub target: Target,
    pub phase: ExecutionPhase,
    pub semantic: KernelSemantic,
    pub shape: ShapeClass,
}

impl KernelKey {
    pub const fn proof_fill(elements: u32) -> Self {
        Self {
            target: Target::Gfx1201,
            phase: ExecutionPhase::Proof,
            semantic: KernelSemantic::FillU32,
            shape: ShapeClass {
                batch: 1,
                sequence: elements,
                hidden: 1,
            },
        }
    }

    pub fn model(
        operation: CoreOperation,
        phase: ExecutionPhase,
        shape: ShapeClass,
    ) -> Result<Self, KernelError> {
        if phase == ExecutionPhase::Proof {
            return Err(KernelError::InvalidPhase);
        }
        Ok(Self {
            target: Target::Gfx1201,
            phase,
            semantic: operation.into(),
            shape,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelDescriptor {
    pub name: &'static str,
    pub artifact_id: &'static str,
}

#[derive(Debug, Default)]
pub struct KernelRegistry {
    descriptors: BTreeMap<KernelKey, KernelDescriptor>,
}

impl KernelRegistry {
    pub fn p01() -> Self {
        let mut descriptors = BTreeMap::new();
        descriptors.insert(
            KernelKey::proof_fill(256),
            KernelDescriptor {
                name: "fill_u32",
                artifact_id: "p012-gfx1201-fill-u32",
            },
        );
        Self { descriptors }
    }

    pub fn register(
        &mut self,
        key: KernelKey,
        descriptor: KernelDescriptor,
    ) -> Result<(), KernelError> {
        if self.descriptors.contains_key(&key) {
            return Err(KernelError::DuplicateKernel(key));
        }
        self.descriptors.insert(key, descriptor);
        Ok(())
    }

    pub fn select(&self, key: &KernelKey) -> Result<&KernelDescriptor, KernelError> {
        self.descriptors
            .get(key)
            .ok_or(KernelError::UnsupportedKernel(*key))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelError {
    InvalidShape,
    InvalidPhase,
    DuplicateKernel(KernelKey),
    UnsupportedKernel(KernelKey),
}

impl fmt::Display for KernelError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for KernelError {}

// ---- migration ---------------------------------------------------------------------------------

const fn weight_name(encoding: WeightEncoding) -> &'static str {
    match encoding {
        WeightEncoding::Q4K => "q4k",
        WeightEncoding::Q6K => "q6k",
        WeightEncoding::Q8_0 => "q8-0",
        WeightEncoding::Nvfp4 => "nvfp4",
    }
}

const fn role_name(role: ProjectionRole) -> &'static str {
    match role {
        ProjectionRole::Query => "query",
        ProjectionRole::Key => "key",
        ProjectionRole::Value => "value",
        ProjectionRole::QueryKeyValue => "qkv",
        ProjectionRole::AttentionOutput => "attention-output",
        ProjectionRole::FeedForwardGate => "ffn-gate",
        ProjectionRole::FeedForwardUp => "ffn-up",
        ProjectionRole::FeedForwardDown => "ffn-down",
        ProjectionRole::DeltaAlpha => "delta-alpha",
        ProjectionRole::DeltaBeta => "delta-beta",
        ProjectionRole::DeltaOutput => "delta-output",
        ProjectionRole::Logits => "logits",
    }
}

/// The canonical name a P01 semantic migrates to, payload and all.
///
/// The payload is in the name because it is in the identity: two quantized projections differing
/// only in their weight encoding are two kernels, and a migration that dropped the payload would
/// merge them.
#[must_use]
pub fn semantic_name(semantic: KernelSemantic) -> String {
    match semantic {
        KernelSemantic::FillU32 => "fill-u32".to_owned(),
        KernelSemantic::TokenInput => "token-input".to_owned(),
        KernelSemantic::EmbeddingGather(weights) => {
            format!("embedding-gather-{}", weight_name(weights))
        }
        KernelSemantic::RmsNorm => "rms-norm".to_owned(),
        KernelSemantic::QuantizedProjection(role, weights) => format!(
            "quantized-projection-{}-{}",
            role_name(role),
            weight_name(weights)
        ),
        KernelSemantic::Rotary(PositionEncoding::FullRotary) => "rotary-full".to_owned(),
        KernelSemantic::Rotary(PositionEncoding::SectionedRotary { sections }) => {
            let mut name = "rotary-sectioned".to_owned();
            for section in sections {
                name.push('-');
                name.push_str(&section.to_string());
            }
            name
        }
        KernelSemantic::KvCausalAttention(None) => "kv-causal-attention".to_owned(),
        KernelSemantic::KvCausalAttention(Some(gate)) => {
            format!("kv-causal-attention-{}", weight_name(gate))
        }
        KernelSemantic::Add => "add".to_owned(),
        KernelSemantic::GatedSilu(gate, up, down) => format!(
            "gated-silu-{}-{}-{}",
            weight_name(gate),
            weight_name(up),
            weight_name(down)
        ),
        KernelSemantic::DeltaConvolution => "delta-convolution".to_owned(),
        KernelSemantic::DeltaRecurrentUpdate(qkv, alpha, beta, output) => format!(
            "delta-recurrent-update-{}-{}-{}-{}",
            weight_name(qkv),
            weight_name(alpha),
            weight_name(beta),
            weight_name(output)
        ),
        KernelSemantic::LogitsProjection(weights) => {
            format!("logits-projection-{}", weight_name(weights))
        }
    }
}

/// The shape class identity a P01 phase and shape migrate to.
///
/// The phase is in the name because a `Prefill` kernel at one shape and a `Decode` kernel at the
/// same shape are two entries in the P01 registry, and they have to stay two.
#[must_use]
pub fn shape_class_name(phase: ExecutionPhase, shape: ShapeClass) -> String {
    format!(
        "p01-{}-b{}-s{}-h{}",
        phase.as_str(),
        shape.batch,
        shape.sequence,
        shape.hidden
    )
}

/// The target class a P01 target migrates to.
pub fn target_class() -> KernelResult<TargetClass> {
    Ok(TargetClass::new(
        TargetDialect::GpuSimt,
        AdapterPathKind::new("native-kfd", 1)?,
    ))
}

/// Registers a P01 semantic as an operation and returns the identity it migrated to.
///
/// Idempotent, because `IrRegistry::register_operation` is: an identical declaration answers with
/// the identity rather than refusing, so migrating a registry with two keys over one semantic
/// works. A *different* body under the same identity is still a conflict.
pub fn migrate_semantic(
    semantic: KernelSemantic,
    registry: &mut IrRegistry,
) -> KernelResult<RegisteredSemanticId> {
    let mut writer = crate::canonical::CanonicalWriter::new();
    writer.text(&semantic_name(semantic));
    let schema_hash = writer.hash(crate::canonical::schema("p01-kernel-semantic", 1)?);
    let mut declaration = OperationDeclaration::new(
        SemanticNamespace::new(P01_NAMESPACE)?,
        SemanticName::new(&semantic_name(semantic))?,
        SemanticVersion::new(1),
        DialectLevel::Target,
    );
    declaration.schema_hash = Some(schema_hash);
    declaration.target_family = Some(TargetDialect::GpuSimt);
    declaration.signature = Some(OperationSignature {
        operands: vec![OperandConstraint::unconstrained()],
        results: vec![OperandConstraint::unconstrained()],
        shape_relation: ShapeRelation::Unconstrained,
    });
    declaration.effects = Some(EffectDeclaration {
        mutates_state: false,
        communicates: false,
        consumes_rng: false,
        may_fail: false,
    });
    declaration.realizations = vec![OperationRealization {
        target: RealizationTarget::NativeRegion(BackendId::new("amd-gfx1201")?),
        rule: crate::canonical::CanonicalWriter::new()
            .hash(crate::canonical::schema("p01-kernel-lowering", 1)?),
    }];
    Ok(registry.register_operation(declaration)?)
}

/// The region operation a P01 key migrates to: one operation, because a P01 key named one.
pub fn migrate_operation(
    key: &KernelKey,
    registry: &mut IrRegistry,
) -> KernelResult<RegionOperation> {
    let id = migrate_semantic(key.semantic, registry)?;
    RegionOperation::new(vec![id], registry)
}

/// The shape class identity a P01 key migrates to.
pub fn migrate_shape_class(key: &KernelKey) -> KernelResult<tenta_quant::ShapeClassId> {
    Ok(tenta_quant::ShapeClassId::new(&shape_class_name(
        key.phase, key.shape,
    ))?)
}
