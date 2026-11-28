// =============================================================================
// File: key.rs
// Description: The ten-field kernel key of chapter 13 and the identity a registry looks it up by.
// Example: KernelKey::new(draft, &registry)?
// =============================================================================

//! The key is the whole of what a kernel is. It carries the operator semantics, the types in and
//! out, the physical layouts, the weight quantization, the state access profiles, the target class,
//! the capabilities the kernel requires, the shape class and the execution mode — and a lookup
//! either matches all ten or is refused.
//!
//! Two things about how it is built are load-bearing.
//!
//! **Every identity in it is resolved against the numeric registry at construction, not at the use
//! site.** A key naming semantics nobody registered, an element type whose entry is of the wrong
//! kind, or a quant spec that was never registered does not become a value. The registry that
//! knows what those identities mean is `tenta-quant`'s, and this crate asks it rather than keeping
//! a second list.
//!
//! **There is no ordering on the key.** `PartialOrd` would invite a lookup that walks to the
//! nearest neighbour, which is the one thing this card forbids outright. The registry files entries
//! under a canonical digest and compares the whole key after the hit, so a digest collision is a
//! finding rather than a substitution.

use crate::canonical::CanonicalWriter;
use crate::error::{KernelRefusal, KernelResult, KeyDefect};
use crate::target::TargetClass;
use std::collections::BTreeSet;
use std::fmt;
use tenta_core_types::{CapabilitySet, ContentHash};
use tenta_device::state::{
    StateAccessOperation, StateEncodingPhase, StateKernelAccessProfile, StateLayoutClass,
};
use tenta_ir::IrRegistry;
use tenta_memory::PhysicalLayout;
use tenta_quant::{ElementType, ExecutionMode, QuantSpecId, RegisteredSemanticId, ShapeClassId};

/// Which of the ten fields something is about.
///
/// The list exists so the tests can walk it: the card requires a separate case of "no variant" per
/// field, and a list written twice is a list that drifts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum KeyField {
    Op,
    InputTypes,
    OutputTypes,
    Layouts,
    Quant,
    StateAccess,
    Target,
    RequiredCapabilities,
    ShapeClass,
    ExecutionMode,
}

impl KeyField {
    pub const ALL: [Self; 10] = [
        Self::Op,
        Self::InputTypes,
        Self::OutputTypes,
        Self::Layouts,
        Self::Quant,
        Self::StateAccess,
        Self::Target,
        Self::RequiredCapabilities,
        Self::ShapeClass,
        Self::ExecutionMode,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Op => "op",
            Self::InputTypes => "input-types",
            Self::OutputTypes => "output-types",
            Self::Layouts => "layouts",
            Self::Quant => "quant",
            Self::StateAccess => "state-access",
            Self::Target => "target",
            Self::RequiredCapabilities => "required-capabilities",
            Self::ShapeClass => "shape-class",
            Self::ExecutionMode => "execution-mode",
        }
    }
}

impl fmt::Display for KeyField {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The operator semantics of one *region*, in the order the region's operations run.
///
/// Chapter 13 writes this field as `op: OpKind`, and a single operation identity is what a
/// per-operator selection would key on. Selection here is regional, so the field is the region's
/// whole ordered signature: a kernel that answers for `rms-norm` followed by `quantized-projection`
/// is not the kernel that answers for either alone, and folding them to one identity would make the
/// two indistinguishable to a lookup.
///
/// Ordered, not a set: fusing `a` then `b` is not fusing `b` then `a`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RegionOperation {
    semantics: Vec<RegisteredSemanticId>,
}

impl RegionOperation {
    /// Builds the signature, refusing an empty one and refusing any identity the registry does not
    /// hold. The resolution happens *here*, at construction, so no later use site can be handed a
    /// signature naming semantics nobody registered.
    ///
    /// The registry is the **IR** registry, because that is the one that owns operation identities;
    /// `tenta-quant`'s owns numeric formats and would answer "unknown" for every operation in a
    /// graph. Getting this wrong is not a subtle failure — an earlier version of this constructor
    /// asked the numeric registry and refused every real graph — but it would have been a subtle
    /// one had the numeric registry happened to hold a same-named entry.
    pub fn new(semantics: Vec<RegisteredSemanticId>, registry: &IrRegistry) -> KernelResult<Self> {
        if semantics.is_empty() {
            return Err(KernelRefusal::MalformedKey {
                defect: KeyDefect::EmptyOperation,
            });
        }
        for id in &semantics {
            registry.resolve_operation(id)?;
        }
        Ok(Self { semantics })
    }

    #[must_use]
    pub fn semantics(&self) -> &[RegisteredSemanticId] {
        &self.semantics
    }

    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.count(self.semantics.len());
        for id in &self.semantics {
            writer.text(id.namespace().as_str());
            writer.text(id.name().as_str());
            writer.u32(id.version().get());
            writer.digest(id.schema_hash());
        }
    }
}

impl fmt::Display for RegionOperation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (at, id) in self.semantics.iter().enumerate() {
            if at > 0 {
                formatter.write_str("+")?;
            }
            write!(formatter, "{}", id.name())?;
        }
        Ok(())
    }
}

/// The identity of one `StateKernelAccessProfile`.
///
/// `tenta-device` owns the profile — the operation, the encoding pattern, the phase, the layout
/// class, the alignment and whether the access mutates. What it does not own is an *identity* for
/// one, and a key needs an orderable, hashable value. This is the content hash of the profile's
/// canonical form, derived from the profile rather than declared beside it, so two profiles that
/// differ in any field have two identities and no profile can be filed under another's name.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateKernelAccessProfileId(ContentHash);

impl StateKernelAccessProfileId {
    /// Derives the identity of a profile.
    pub fn of(profile: &StateKernelAccessProfile) -> KernelResult<Self> {
        let mut writer = CanonicalWriter::new();
        writer.u8(encode_access_operation(profile.operation)?);
        writer.text(profile.encoding.name());
        writer.u32(profile.encoding.version());
        writer.u8(encode_phase(profile.phase)?);
        writer.u8(encode_layout_class(profile.layout)?);
        writer.u32(profile.alignment.0);
        writer.bool(profile.mutable_access);
        Ok(Self(writer.hash(crate::canonical::schema(
            "kernel-state-access-profile",
            1,
        )?)))
    }

    #[must_use]
    pub const fn hash(&self) -> &ContentHash {
        &self.0
    }
}

impl fmt::Display for StateKernelAccessProfileId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// The unchecked form of a key: what a caller declares before anything has resolved it.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelKeyDraft {
    pub op: RegionOperation,
    pub input_types: Vec<ElementType>,
    pub output_types: Vec<ElementType>,
    pub layouts: Vec<PhysicalLayout>,
    pub quant: Option<QuantSpecId>,
    pub state_access: Vec<StateKernelAccessProfileId>,
    pub target: TargetClass,
    pub required_capabilities: CapabilitySet,
    pub shape_class: ShapeClassId,
    pub execution_mode: ExecutionMode,
}

/// A kernel's whole identity.
///
/// Fields are private and there is one constructor, which resolves every identity in the draft
/// against the numeric registry. There is no `Default`, no setter and no `From<KernelKeyDraft>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelKey {
    op: RegionOperation,
    input_types: Vec<ElementType>,
    output_types: Vec<ElementType>,
    layouts: Vec<PhysicalLayout>,
    quant: Option<QuantSpecId>,
    state_access: Vec<StateKernelAccessProfileId>,
    target: TargetClass,
    required_capabilities: CapabilitySet,
    shape_class: ShapeClassId,
    execution_mode: ExecutionMode,
}

impl KernelKey {
    /// Validates a draft into a key.
    ///
    /// Refuses a key with neither inputs nor outputs, an empty layout list, a repeated state access
    /// profile, and any element type or quant spec the registry does not hold.
    ///
    /// One empty side is legal. The compiler fixture's first region is a source operation with no
    /// operands, and P01's `fill_u32` had none either; refusing those would have made the rule
    /// "a kernel must have an operand", which is not a rule this system holds.
    pub fn new(draft: KernelKeyDraft, registry: &IrRegistry) -> KernelResult<Self> {
        if draft.input_types.is_empty() && draft.output_types.is_empty() {
            return Err(KernelRefusal::MalformedKey {
                defect: KeyDefect::NoTypesAtAll,
            });
        }
        if draft.layouts.is_empty() {
            return Err(KernelRefusal::MalformedKey {
                defect: KeyDefect::EmptyLayouts,
            });
        }
        let mut seen = BTreeSet::new();
        for profile in &draft.state_access {
            if !seen.insert(profile.clone()) {
                return Err(KernelRefusal::MalformedKey {
                    defect: KeyDefect::DuplicateStateAccess,
                });
            }
        }
        for element in draft.input_types.iter().chain(draft.output_types.iter()) {
            registry.numeric().resolve_element(element)?;
        }
        if let Some(quant) = &draft.quant {
            registry.numeric().resolve_quant_spec(quant)?;
        }
        Ok(Self {
            op: draft.op,
            input_types: draft.input_types,
            output_types: draft.output_types,
            layouts: draft.layouts,
            quant: draft.quant,
            state_access: draft.state_access,
            target: draft.target,
            required_capabilities: draft.required_capabilities,
            shape_class: draft.shape_class,
            execution_mode: draft.execution_mode,
        })
    }

    #[must_use]
    pub const fn op(&self) -> &RegionOperation {
        &self.op
    }

    #[must_use]
    pub fn input_types(&self) -> &[ElementType] {
        &self.input_types
    }

    #[must_use]
    pub fn output_types(&self) -> &[ElementType] {
        &self.output_types
    }

    #[must_use]
    pub fn layouts(&self) -> &[PhysicalLayout] {
        &self.layouts
    }

    #[must_use]
    pub const fn quant(&self) -> Option<&QuantSpecId> {
        self.quant.as_ref()
    }

    #[must_use]
    pub fn state_access(&self) -> &[StateKernelAccessProfileId] {
        &self.state_access
    }

    #[must_use]
    pub const fn target(&self) -> &TargetClass {
        &self.target
    }

    #[must_use]
    pub const fn required_capabilities(&self) -> &CapabilitySet {
        &self.required_capabilities
    }

    #[must_use]
    pub const fn shape_class(&self) -> &ShapeClassId {
        &self.shape_class
    }

    #[must_use]
    pub const fn execution_mode(&self) -> ExecutionMode {
        self.execution_mode
    }

    /// The digest a registry files this key under.
    ///
    /// Every one of the ten fields is folded in. Two keys differing in any of them differ here, and
    /// the registry still compares the whole key after a hit — a digest is a bucket, never a proof
    /// of identity.
    pub fn identity(&self) -> KernelResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.tag(1);
        self.op.encode(&mut writer);
        writer.tag(2).count(self.input_types.len());
        for element in &self.input_types {
            encode_element(&mut writer, element);
        }
        writer.tag(3).count(self.output_types.len());
        for element in &self.output_types {
            encode_element(&mut writer, element);
        }
        writer.tag(4).count(self.layouts.len());
        for layout in &self.layouts {
            encode_layout(&mut writer, layout)?;
        }
        writer.tag(5);
        match &self.quant {
            Some(quant) => {
                writer.u8(1);
                writer.text(&quant.to_string());
            }
            None => {
                writer.u8(0);
            }
        }
        writer.tag(6).count(self.state_access.len());
        for profile in &self.state_access {
            writer.digest(profile.hash());
        }
        writer.tag(7);
        self.target.encode(&mut writer);
        writer.tag(8).count(self.required_capabilities.len());
        for capability in self.required_capabilities.iter() {
            writer.text(capability.namespace());
            writer.text(capability.name());
            writer.u32(capability.version());
        }
        writer.tag(9).text(self.shape_class.as_str());
        writer.tag(10).u8(match self.execution_mode {
            ExecutionMode::Fast => 1,
            ExecutionMode::Deterministic => 2,
            ExecutionMode::Reference => 3,
        });
        Ok(writer.hash(crate::canonical::schema("kernel-key", 1)?))
    }
}

impl fmt::Display for KernelKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} on {} class={} mode={:?} inputs={} outputs={} layouts={} quant={} state={} caps={}",
            self.op,
            self.target,
            self.shape_class,
            self.execution_mode,
            self.input_types.len(),
            self.output_types.len(),
            self.layouts.len(),
            self.quant.is_some(),
            self.state_access.len(),
            self.required_capabilities.len(),
        )
    }
}

/// Folds an element type into the canonical bytes.
///
/// Every variant is named. `ElementType` is not `#[non_exhaustive]`, so a sixth variant added
/// upstream is a compilation error here rather than a wildcard arm that would give two different
/// element types one digest.
fn encode_element(writer: &mut CanonicalWriter, element: &ElementType) {
    match element {
        ElementType::Float(float) => {
            writer.tag(1);
            encode_semantic(writer, float.id());
        }
        ElementType::Integer(integer) => {
            writer.tag(2);
            encode_semantic(writer, integer.id());
        }
        ElementType::Quantized(quant) => {
            writer.tag(3);
            writer.text(&quant.to_string());
        }
        ElementType::Boolean => {
            writer.tag(4);
        }
        ElementType::Complex(complex) => {
            writer.tag(5);
            encode_semantic(writer, complex.id());
        }
        ElementType::Custom(custom) => {
            writer.tag(6);
            encode_semantic(writer, custom.id());
        }
    }
}

fn encode_semantic(writer: &mut CanonicalWriter, id: &RegisteredSemanticId) {
    writer.text(id.namespace().as_str());
    writer.text(id.name().as_str());
    writer.u32(id.version().get());
    writer.digest(id.schema_hash());
}

fn encode_layout(writer: &mut CanonicalWriter, layout: &PhysicalLayout) -> KernelResult<()> {
    writer.u8(encode_layout_class(layout.class)?);
    writer.u32(layout.alignment.0);
    writer.u64(layout.byte_length);
    Ok(())
}

/// The three upstream state enums are `#[non_exhaustive]`, so a match on one from this crate needs
/// a wildcard arm. Every wildcard here **refuses**. The alternative — a shared tag for anything
/// unrecognised — would give two different profiles one identity the day `tenta-device` grows a
/// fourth layout class, and a kernel registered for one would answer for the other with no
/// compilation error and no failing test.
fn encode_access_operation(operation: StateAccessOperation) -> KernelResult<u8> {
    match operation {
        StateAccessOperation::Read => Ok(1),
        StateAccessOperation::Append => Ok(2),
        StateAccessOperation::Rewrite => Ok(3),
        _ => Err(KernelRefusal::UnknownVariant {
            subject: crate::error::VariantSubject::StateAccessOperation,
        }),
    }
}

fn encode_phase(phase: StateEncodingPhase) -> KernelResult<u8> {
    match phase {
        StateEncodingPhase::AtRest => Ok(1),
        StateEncodingPhase::InFlight => Ok(2),
        StateEncodingPhase::InUse => Ok(3),
        _ => Err(KernelRefusal::UnknownVariant {
            subject: crate::error::VariantSubject::StateEncodingPhase,
        }),
    }
}

fn encode_layout_class(class: StateLayoutClass) -> KernelResult<u8> {
    match class {
        StateLayoutClass::Blocked => Ok(1),
        StateLayoutClass::Contiguous => Ok(2),
        StateLayoutClass::Paged => Ok(3),
        _ => Err(KernelRefusal::UnknownVariant {
            subject: crate::error::VariantSubject::StateLayoutClass,
        }),
    }
}
