// =============================================================================
// File: registry.rs
// Description: The registry the IR resolves against. It owns the numeric registry rather than
//              standing beside it, so an identity means one thing in this process.
// Example: registry.register_operation(declaration)?; registry.resolve_operation(&id)?
// =============================================================================

//! There is one registry, and this is a layer on it.
//!
//! `tenta-quant` already owns registered, versioned semantics: identity, schema hash, verifier,
//! reference, effects, serialization and lowering rules, content-addressed and immutable. Building
//! a second one here would create exactly the pair of lists that has to agree and eventually does
//! not. So [`IrRegistry`] *owns* a [`NumericRegistry`] and adds only what a numeric registry has no
//! business knowing: the operand and result signature, the capabilities the operation needs, and
//! how it reaches a target.
//!
//! A `Custom` operation is registered once, here, and this registration writes the numeric entry as
//! well. The effects are declared once and flow to both; there is no place to write them twice.

use crate::check::CheckClass;
use crate::effect::EffectSet;
use crate::high::CustomFamily;
use crate::identity::{DialectLevel, DomainDialect, TargetDialect};
use crate::refusal::{Location, MissingOperationElement, Refusal, RefusalKind};
use std::collections::{BTreeMap, BTreeSet};
use tenta_core_types::{CapabilityId, ContentHash};
use tenta_quant::{
    BackendId, CustomSemanticsDeclaration, EffectDeclaration, ElementType, LoweringRule,
    NumericError, NumericRegistry, RegisteredSemantic, RegisteredSemanticId, SemanticBody,
    SemanticName, SemanticNamespace, SemanticVersion,
};
use tenta_tensor::LogicalLayout;

/// What an operand's element must be.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ElementConstraint {
    /// The signature does not constrain the element.
    Any,
    /// Exactly this element. Not "compatible with": a signature that accepted a wider element
    /// would be deciding a conversion the graph never wrote down.
    Exact(Box<ElementType>),
}

/// What one operand or result must look like.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OperandConstraint {
    pub element: ElementConstraint,
    pub rank: Option<usize>,
    /// The logical layout the operation requires. `None` means the operation does not care which
    /// axis is which, which is true of an elementwise operation and false of almost everything
    /// else.
    pub layout: Option<LogicalLayout>,
}

impl OperandConstraint {
    /// An operand the signature does not constrain at all.
    #[must_use]
    pub const fn unconstrained() -> Self {
        Self {
            element: ElementConstraint::Any,
            rank: None,
            layout: None,
        }
    }

    #[must_use]
    pub fn of_element(element: ElementType) -> Self {
        Self {
            element: ElementConstraint::Exact(Box::new(element)),
            rank: None,
            layout: None,
        }
    }

    #[must_use]
    pub fn with_layout(mut self, layout: LogicalLayout) -> Self {
        self.layout = Some(layout);
        self
    }
}

/// How the operands' shapes relate to each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ShapeRelation {
    /// The operands' shapes are unrelated.
    Unconstrained,
    /// Every operand has the same rank and the same static extents. This is what makes a rank
    /// mismatch and an extent mismatch two distinct refusals rather than one vague one.
    AllOperandsEqual,
}

/// The operands and results an operation takes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OperationSignature {
    pub operands: Vec<OperandConstraint>,
    pub results: Vec<OperandConstraint>,
    pub shape_relation: ShapeRelation,
}

/// How an operation reaches something that can execute it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum RealizationTarget {
    /// A rule decomposing the operation into Core IR. Portable: it works for every backend.
    CoreDecomposition,
    /// A backend claiming the operation as a native region. Works only for that backend.
    NativeRegion(BackendId),
}

/// One way an operation can be realized, and the hash of the rule that does it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OperationRealization {
    pub target: RealizationTarget,
    pub rule: ContentHash,
}

impl OperationRealization {
    /// The dialect name this realization is filed under in the numeric registry's lowering map.
    ///
    /// A native region *is* a lowering rule into that backend's dialect, which is why one map holds
    /// both and why "no lowering rule and no native region" is a single emptiness rather than two
    /// separate absences that could each be satisfied by the other.
    fn dialect(&self) -> Result<SemanticName, NumericError> {
        match &self.target {
            RealizationTarget::CoreDecomposition => SemanticName::new("core"),
            RealizationTarget::NativeRegion(backend) => SemanticName::new(backend.as_str()),
        }
    }
}

/// The `Custom` elements the architecture demands of a registered semantics.
///
/// Every one is an `Option` so that leaving it out is expressible — and refused. An opaque
/// identifier arrives looking exactly like this, with the fields it forgot set to `None`.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct CustomOperationElements {
    pub verifier: Option<ContentHash>,
    pub reference: Option<ContentHash>,
    pub serialization: Option<ContentHash>,
}

/// An operation as it is declared before anything has been checked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OperationDeclaration {
    pub namespace: SemanticNamespace,
    pub name: SemanticName,
    pub version: SemanticVersion,
    pub schema_hash: Option<ContentHash>,
    pub level: DialectLevel,
    /// Which domain dialect a high-level operation belongs to.
    pub domain: Option<DomainDialect>,
    /// Which target family a target-dialect operation belongs to.
    pub target_family: Option<TargetDialect>,
    pub signature: Option<OperationSignature>,
    pub effects: Option<EffectDeclaration>,
    pub required_capabilities: BTreeSet<CapabilityId>,
    pub realizations: Vec<OperationRealization>,
    /// Whether the operation completes asynchronously, which is what makes a consumer need a
    /// dependency token.
    pub asynchronous: bool,
    /// Present when this operation's semantics are `Custom`. Registering it writes the numeric
    /// registry entry as well, from these same fields.
    pub custom: Option<CustomOperationElements>,
}

impl OperationDeclaration {
    /// A declaration with nothing filled in beyond its identity and level.
    ///
    /// Deliberately incomplete: this is the shape an opaque operation arrives in, and every path
    /// out of it goes through a refusal or a complete registration.
    #[must_use]
    pub fn new(
        namespace: SemanticNamespace,
        name: SemanticName,
        version: SemanticVersion,
        level: DialectLevel,
    ) -> Self {
        Self {
            namespace,
            name,
            version,
            schema_hash: None,
            level,
            domain: None,
            target_family: None,
            signature: None,
            effects: None,
            required_capabilities: BTreeSet::new(),
            realizations: Vec::new(),
            asynchronous: false,
            custom: None,
        }
    }
}

/// One registered operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OperationSemantics {
    id: RegisteredSemanticId,
    level: DialectLevel,
    domain: Option<DomainDialect>,
    target_family: Option<TargetDialect>,
    signature: OperationSignature,
    effects: EffectDeclaration,
    required_capabilities: BTreeSet<CapabilityId>,
    realizations: BTreeSet<OperationRealization>,
    asynchronous: bool,
    custom: bool,
}

impl OperationSemantics {
    #[must_use]
    pub const fn id(&self) -> &RegisteredSemanticId {
        &self.id
    }

    #[must_use]
    pub const fn level(&self) -> DialectLevel {
        self.level
    }

    #[must_use]
    pub const fn domain(&self) -> Option<DomainDialect> {
        self.domain
    }

    #[must_use]
    pub const fn target_family(&self) -> Option<TargetDialect> {
        self.target_family
    }

    #[must_use]
    pub const fn signature(&self) -> &OperationSignature {
        &self.signature
    }

    #[must_use]
    pub const fn effects(&self) -> EffectDeclaration {
        self.effects
    }

    #[must_use]
    pub const fn required_capabilities(&self) -> &BTreeSet<CapabilityId> {
        &self.required_capabilities
    }

    #[must_use]
    pub const fn realizations(&self) -> &BTreeSet<OperationRealization> {
        &self.realizations
    }

    #[must_use]
    pub const fn asynchronous(&self) -> bool {
        self.asynchronous
    }

    /// Whether this operation can reach the given backend: portably by decomposition, or natively
    /// because that backend claimed it.
    #[must_use]
    pub fn has_realization_for(&self, backend: &BackendId) -> bool {
        self.realizations
            .iter()
            .any(|realization| match &realization.target {
                RealizationTarget::CoreDecomposition => true,
                RealizationTarget::NativeRegion(claimed) => claimed == backend,
            })
    }

    /// Whether the effects the graph declared on a node say at least as much as the semantics do.
    ///
    /// This is a cross-check between two independently written declarations: the registry says what
    /// kind of thing the operation is, and the node says which resources it touches. A node that
    /// understates is refused; a node that overstates is not, because over-declaring an effect only
    /// forbids optimizations that would otherwise have been legal.
    #[must_use]
    pub fn understatements(&self, declared: &EffectSet) -> Vec<RefusalKind> {
        let mut refusals = Vec::new();
        if self.effects.mutates_state && !declared.writes_state() {
            refusals.push(RefusalKind::UnderstatedWrite);
        }
        if self.effects.consumes_rng && !declared.consumes_rng() {
            refusals.push(RefusalKind::UnderstatedRng);
        }
        if self.effects.communicates && !declared.communicates() {
            refusals.push(RefusalKind::UnderstatedCommunication);
        }
        refusals
    }
}

/// The registry an IR module resolves against.
///
/// It owns the numeric registry. Handing out `&mut NumericRegistry` would let an operation's
/// numeric entry be replaced without its IR entry, so the only way in is through the methods here.
#[derive(Clone, Debug)]
pub struct IrRegistry {
    numeric: NumericRegistry,
    operations: BTreeMap<RegisteredSemanticId, OperationSemantics>,
    /// Which family each registered `Custom` semantics was registered *as*.
    ///
    /// `tenta-quant` has no notion of a family and should not: it knows about numbers, not about
    /// position encodings. Without this map "is this identity registered" is the only question a
    /// resolution can ask, and a position encoding answers it just as well as an attention memory.
    custom_families: BTreeMap<RegisteredSemanticId, CustomFamily>,
}

impl IrRegistry {
    #[must_use]
    pub fn new(numeric: NumericRegistry) -> Self {
        Self {
            numeric,
            operations: BTreeMap::new(),
            custom_families: BTreeMap::new(),
        }
    }

    /// A registry over the standard numeric formats.
    pub fn with_standard_formats() -> Result<Self, Refusal> {
        Ok(Self::new(
            NumericRegistry::with_standard_formats().map_err(numeric_refusal)?,
        ))
    }

    /// Read access to the numeric half, for the types that resolve elements against it.
    #[must_use]
    pub const fn numeric(&self) -> &NumericRegistry {
        &self.numeric
    }

    /// Registers a `Custom` semantics that is not an operation — a position encoding, an attention
    /// memory, a state encoding.
    ///
    /// The completeness rules are `tenta-quant`'s, unchanged: a declaration missing its schema
    /// hash, verifier, reference, effects, serialization or lowering rule is refused there.
    pub fn register_custom_semantics(
        &mut self,
        declaration: CustomSemanticsDeclaration,
        family: CustomFamily,
    ) -> Result<RegisteredSemanticId, Refusal> {
        let entry = RegisteredSemantic::custom(declaration).map_err(numeric_refusal)?;
        let id = entry.id().clone();
        if let Some(registered) = self.custom_families.get(&id)
            && *registered != family
        {
            return Err(Refusal::at(
                CheckClass::RegisteredSemantics,
                Location::Registration(Box::new(id)),
                RefusalKind::ConflictingOperationSemantics,
            ));
        }
        self.numeric.register(entry).map_err(numeric_refusal)?;
        self.custom_families.insert(id.clone(), family);
        Ok(id)
    }

    /// Registers a semantics that is neither an operation nor a `Custom` entry — a routing
    /// function, a decay rule, a state schema, an output transform.
    ///
    /// Chapter 9.1's typed specifications are full of registry identities, and every one of them is
    /// resolved during verification. This is how they get into the registry. A `Custom` body is
    /// refused here: those carry a family and must go through
    /// [`Self::register_custom_semantics`], which records it.
    pub fn register_semantics(&mut self, entry: RegisteredSemantic) -> Result<(), Refusal> {
        if matches!(entry.body(), SemanticBody::Custom(_)) {
            return Err(Refusal::at(
                CheckClass::RegisteredSemantics,
                Location::Registration(Box::new(entry.id().clone())),
                RefusalKind::IncompleteOperationSemantics {
                    missing: MissingOperationElement::CustomFamily,
                },
            ));
        }
        self.numeric.register(entry).map_err(numeric_refusal)?;
        Ok(())
    }

    /// Resolves an identity a typed specification names.
    ///
    /// Any registered kind will do — a routing function is not a format and not an operation — but
    /// it has to be registered. Without this, every `RegisteredSemanticId` inside chapter 9.1's
    /// specifications is a string that nobody ever looks up.
    pub fn resolve_referenced_semantics(
        &self,
        id: &RegisteredSemanticId,
        at: Location,
    ) -> Result<(), Refusal> {
        match self.numeric.resolve(id) {
            Ok(_) => Ok(()),
            Err(_) => Err(Refusal::at(
                CheckClass::RegisteredSemantics,
                at,
                RefusalKind::UnregisteredSemanticReference {
                    id: Box::new(id.clone()),
                },
            )),
        }
    }

    /// Registers an operation, refusing one missing anything the architecture requires of one.
    ///
    /// The order of the checks is the order of the refusals a caller will meet, and the last one is
    /// the one this card cares about most: no decomposition rule and no backend claiming a native
    /// region means the operation cannot reach anything that executes, and there is no later stage
    /// that would discover it.
    pub fn register_operation(
        &mut self,
        declaration: OperationDeclaration,
    ) -> Result<RegisteredSemanticId, Refusal> {
        let missing = |element: MissingOperationElement| {
            Refusal::at(
                CheckClass::RegisteredSemantics,
                Location::Specification,
                RefusalKind::IncompleteOperationSemantics { missing: element },
            )
        };
        let schema_hash = declaration
            .schema_hash
            .clone()
            .ok_or_else(|| missing(MissingOperationElement::SchemaHash))?;
        let signature = declaration
            .signature
            .clone()
            .ok_or_else(|| missing(MissingOperationElement::Signature))?;
        let effects = declaration
            .effects
            .ok_or_else(|| missing(MissingOperationElement::Effects))?;
        if declaration.realizations.is_empty() {
            return Err(missing(MissingOperationElement::Realization));
        }
        let id = RegisteredSemanticId::new(
            declaration.namespace.clone(),
            declaration.name.clone(),
            declaration.version,
            schema_hash.clone(),
        );
        let at = || Location::Registration(Box::new(id.clone()));

        let semantics = OperationSemantics {
            id: id.clone(),
            level: declaration.level,
            domain: declaration.domain,
            target_family: declaration.target_family,
            signature,
            effects,
            required_capabilities: declaration.required_capabilities.clone(),
            realizations: declaration.realizations.iter().cloned().collect(),
            asynchronous: declaration.asynchronous,
            custom: declaration.custom.is_some(),
        };

        // The conflict check runs *before* anything is written. Writing the numeric `Custom` entry
        // first and then refusing the registration would leave invariant 76's gate satisfied by a
        // registration this method said no to: the identity would resolve as a registered `Custom`
        // for every graph that named it. A registration is one decision, so it makes one change or
        // none.
        match self.operations.get(&id) {
            Some(existing) if *existing != semantics => {
                return Err(Refusal::at(
                    CheckClass::RegisteredSemantics,
                    at(),
                    RefusalKind::ConflictingOperationSemantics,
                ));
            }
            Some(_) => return Ok(id),
            None => {}
        }

        if let Some(elements) = &declaration.custom {
            // The same pre-write comparison `register_custom_semantics` makes. Without it the two
            // registration paths disagree: an identity already recorded as a position encoding
            // would be silently rewritten to a backend operation by whichever call came second,
            // and which family an identity belongs to would depend on call order.
            if let Some(registered) = self.custom_families.get(&id)
                && *registered != CustomFamily::BackendOperation
            {
                return Err(Refusal::at(
                    CheckClass::RegisteredSemantics,
                    at(),
                    RefusalKind::ConflictingOperationSemantics,
                ));
            }
            let mut lowering = Vec::new();
            for realization in &declaration.realizations {
                let dialect = realization
                    .dialect()
                    .map_err(|defect| numeric_refusal_at(defect, at()))?;
                lowering.push(LoweringRule::new(dialect, realization.rule.clone()));
            }
            let custom = CustomSemanticsDeclaration {
                namespace: declaration.namespace.clone(),
                name: declaration.name.clone(),
                version: declaration.version,
                schema_hash: Some(schema_hash),
                verifier: elements.verifier.clone(),
                reference: elements.reference.clone(),
                effects: Some(effects),
                serialization: elements.serialization.clone(),
                lowering,
            };
            let entry = RegisteredSemantic::custom(custom)
                .map_err(|defect| numeric_refusal_at(defect, at()))?;
            self.numeric
                .register(entry)
                .map_err(|defect| numeric_refusal_at(defect, at()))?;
            self.custom_families
                .insert(id.clone(), CustomFamily::BackendOperation);
        }

        self.operations.insert(id.clone(), semantics);
        Ok(id)
    }

    /// Resolves an operation, refusing one nobody registered.
    pub fn resolve_operation(
        &self,
        id: &RegisteredSemanticId,
    ) -> Result<&OperationSemantics, Refusal> {
        self.operations.get(id).ok_or_else(|| {
            Refusal::at(
                CheckClass::RegisteredSemantics,
                Location::Registration(Box::new(id.clone())),
                RefusalKind::UnregisteredOperation {
                    id: Box::new(id.clone()),
                },
            )
        })
    }

    /// Resolves a `Custom` identity used in one of the specification families.
    ///
    /// The three answers that matter are separated: not registered at all, registered at another
    /// version, and registered as something else. A single "unknown" would hide the second, which
    /// is the one a version bump produces.
    pub fn resolve_custom_family(
        &self,
        id: &RegisteredSemanticId,
        family: CustomFamily,
        at: Location,
    ) -> Result<(), Refusal> {
        match self.numeric.resolve_custom(id) {
            Ok(_) => match self.custom_families.get(id) {
                Some(registered) if *registered == family => Ok(()),
                Some(registered) => Err(Refusal::at(
                    CheckClass::RegisteredSemantics,
                    at,
                    RefusalKind::CustomFamilyMismatch {
                        id: Box::new(id.clone()),
                        expected: family,
                        registered: *registered,
                    },
                )),
                // The numeric registry holds the entry and this registry never recorded a family
                // for it, which means it was registered somewhere this crate cannot see. Fail
                // closed: an entry whose family nobody wrote down is not registered here.
                None => Err(Refusal::at(
                    CheckClass::RegisteredSemantics,
                    at,
                    RefusalKind::UnregisteredCustom {
                        family,
                        id: Box::new(id.clone()),
                    },
                )),
            },
            Err(NumericError::UnknownSemantic { .. } | NumericError::UnknownAlias { .. }) => {
                Err(Refusal::at(
                    CheckClass::RegisteredSemantics,
                    at,
                    RefusalKind::UnregisteredCustom {
                        family,
                        id: Box::new(id.clone()),
                    },
                ))
            }
            Err(NumericError::SemanticVersionConflict { .. }) => Err(Refusal::at(
                CheckClass::RegisteredSemantics,
                at,
                RefusalKind::CustomVersionMismatch {
                    family,
                    id: Box::new(id.clone()),
                },
            )),
            Err(defect) => Err(numeric_refusal_at(defect, at)),
        }
    }
}

fn numeric_refusal(defect: NumericError) -> Refusal {
    numeric_refusal_at(defect, Location::Specification)
}

fn numeric_refusal_at(defect: NumericError, at: Location) -> Refusal {
    Refusal::at(
        CheckClass::RegisteredSemantics,
        at,
        RefusalKind::RejectedByNumericRegistry {
            defect: Box::new(defect),
        },
    )
}
