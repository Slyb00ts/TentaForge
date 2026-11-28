// =============================================================================
// File: adapter.rs
// Description: An adapter as a node of the signed bundle DAG, and the fingerprint that covers its
//              weights, its scaling, its target modules and the order it composes in.
// Example: AdapterComposition::ordered(vec![first, second])?.fingerprint()?
// =============================================================================

//! Chapter 26 is four sentences, and three of them are about identity:
//!
//! > The adapter fingerprint covers the weights, scaling, composition order and target modules.
//!
//! So [`AdapterComposition`] is an ordered list and its fingerprint is taken positionally. Two
//! compositions holding the same adapters in a different order are different compositions, because
//! `B∘A` and `A∘B` are different functions and a cache keyed on the fingerprint would otherwise
//! answer one with the other.
//!
//! The fourth sentence is the one this crate exists to make structural: an adapter is a node of the
//! signed DAG, not a file loaded beside a model. [`AdapterCache::load`](crate::cache::AdapterCache::load)
//! takes an [`ActivatedBundle`] and nothing loads without one.

use crate::error::{AdapterRefusal, AdapterResult};
use std::fmt;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_model_runtime::{
    ActivatedBundle, AuxiliaryModelRole, AuxiliaryRoleId, CanonicalTensorName, CanonicalWrite,
    ComponentId, ComponentRelation, ModelRuntimeRefusal, RoleCardinality, RoleRegistry, RoleRule,
};
use tenta_quant::SemanticName;
use tenta_security::CanonicalWriter;

/// The one spelling of the adapter role.
///
/// It is a `Custom` role rather than a variant of `AuxiliaryModelRole`, because chapter 19's list
/// of built-in roles does not contain it and adding one there would be a change to that contract.
/// What matters is that the spelling exists once: `tenta-model-runtime` refuses an unregistered
/// custom role, so a bundle naming a differently spelled adapter role simply does not load.
pub const ADAPTER_ROLE_NAME: &str = "adapter";

/// The version of the adapter role's contract.
pub const ADAPTER_ROLE_VERSION: u32 = 1;

/// The adapter role's identity.
pub fn adapter_role_id() -> AdapterResult<AuxiliaryRoleId> {
    Ok(AuxiliaryRoleId::new(
        SemanticName::new(ADAPTER_ROLE_NAME).map_err(|_| {
            AdapterRefusal::from(ModelRuntimeRefusal::UnknownVariant {
                subject: tenta_model_runtime::BundleVariantSubject::AuxiliaryRole,
            })
        })?,
        ADAPTER_ROLE_VERSION,
    ))
}

/// The adapter role.
pub fn adapter_role() -> AdapterResult<AuxiliaryModelRole> {
    Ok(AuxiliaryModelRole::Custom(adapter_role_id()?))
}

/// The rule the adapter role is registered under.
///
/// Plural, because a bundle can carry several adapters; and it requires a target, because an
/// adapter is a delta on a particular model's weights and means nothing without them.
pub fn adapter_role_rule() -> RoleRule {
    RoleRule::new(RoleCardinality::ZeroOrMore, true)
}

/// Registers the adapter role in a bundle's role registry.
///
/// A deployment that serves adapters calls this once. A deployment that does not, does not — and a
/// bundle that names an adapter is then refused, which is the right answer for a runtime that was
/// not configured to run one.
pub fn register_adapter_role(roles: &mut RoleRegistry) -> AdapterResult<()> {
    roles.register(adapter_role_id()?, adapter_role_rule());
    Ok(())
}

/// How strongly an adapter's delta is applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdapterScaling {
    rank: u32,
    alpha_bits: u32,
}

impl AdapterScaling {
    /// Builds a scaling, refusing a zero rank and a non-finite alpha.
    ///
    /// A rank of zero is an adapter that changes nothing, spelled in a way that reads like an
    /// adapter; a non-finite alpha would poison every output it touched and would still hash.
    pub fn declared(rank: u32, alpha: f32) -> AdapterResult<Self> {
        if rank == 0 || !alpha.is_finite() {
            return Err(AdapterRefusal::MalformedScaling { rank });
        }
        Ok(Self {
            rank,
            alpha_bits: alpha.to_bits(),
        })
    }

    #[must_use]
    pub const fn rank(self) -> u32 {
        self.rank
    }

    #[must_use]
    pub const fn alpha(self) -> f32 {
        f32::from_bits(self.alpha_bits)
    }

    /// The effective multiplier, `alpha / rank`.
    #[must_use]
    pub fn effective_scale(self) -> f32 {
        self.alpha() / self.rank as f32
    }

    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.u32(self.rank);
        // By bits, so two alphas that print alike and are not alike do not share a fingerprint.
        writer.u32(self.alpha_bits);
    }
}

impl fmt::Display for AdapterScaling {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "r{}/alpha{}", self.rank, self.alpha())
    }
}

/// One adapter, as the bundle names it.
///
/// `target_modules` is a `CanonicalTensorName` list rather than a type of this crate's: the modules
/// an adapter modifies are named in the same canonical vocabulary the weight mapping uses, and a
/// second spelling of a weight name is exactly the pair-that-must-agree this tree keeps paying for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterDescriptor {
    component: ComponentId,
    weights: ContentHash,
    scaling: AdapterScaling,
    target_modules: Vec<CanonicalTensorName>,
}

impl AdapterDescriptor {
    /// Declares an adapter, refusing one that modifies nothing.
    pub fn declared(
        component: ComponentId,
        weights: ContentHash,
        scaling: AdapterScaling,
        target_modules: Vec<CanonicalTensorName>,
    ) -> AdapterResult<Self> {
        if target_modules.is_empty() {
            return Err(AdapterRefusal::MalformedScaling {
                rank: scaling.rank(),
            });
        }
        Ok(Self {
            component,
            weights,
            scaling,
            target_modules,
        })
    }

    #[must_use]
    pub const fn component(&self) -> &ComponentId {
        &self.component
    }

    #[must_use]
    pub const fn weights(&self) -> &ContentHash {
        &self.weights
    }

    #[must_use]
    pub const fn scaling(&self) -> AdapterScaling {
        self.scaling
    }

    #[must_use]
    pub fn target_modules(&self) -> &[CanonicalTensorName] {
        &self.target_modules
    }

    /// The same adapter with a different scaling.
    pub fn with_scaling(&self, scaling: AdapterScaling) -> Self {
        let mut next = self.clone();
        next.scaling = scaling;
        next
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text(self.component.name().as_str());
        writer.u32(self.component.version());
        writer.digest(&self.weights);
        self.scaling.encode(writer);
        // The target modules are a *set*: an adapter that lists the same two modules in the other
        // order modifies the same modules. Order matters between adapters, not inside one.
        let modules: Vec<String> = self
            .target_modules
            .iter()
            .map(|module| module.as_str().to_owned())
            .collect();
        writer.sorted_texts(&modules);
    }

    /// Whether this adapter is a node of the bundle's signed DAG, adapting the bundle's target.
    ///
    /// Three separate questions, three separate refusals: is it in the bundle at all, does it hold
    /// the adapter role, and does the signature say it adapts *this* target. A component that is in
    /// the bundle as a processor is not an adapter, and an adapter with no `AdaptsWeights` edge is
    /// a component the signature never connected to the model.
    pub fn admit_into(&self, bundle: &ActivatedBundle) -> AdapterResult<()> {
        let component =
            bundle
                .component(&self.component)
                .ok_or_else(|| AdapterRefusal::NotInSignedBundle {
                    component: self.component.to_string(),
                })?;
        let role = adapter_role()?;
        if bundle.role_of(&self.component) != Some(&role) {
            return Err(AdapterRefusal::NotAnAdapterComponent {
                component: self.component.to_string(),
            });
        }
        let adapts = bundle
            .related(
                bundle.manifest().target.id(),
                ComponentRelation::AdaptsWeights,
            )
            .any(|id| id == &self.component);
        if !adapts {
            return Err(AdapterRefusal::NotAdaptingTheTarget {
                component: self.component.to_string(),
            });
        }
        // And the weights this descriptor names are the ones the signature covers.
        let same = component
            .artifact_hash()
            .try_equals(&self.weights)
            .map_err(|error| AdapterRefusal::from(ModelRuntimeRefusal::Core(error)))?;
        if !same {
            return Err(AdapterRefusal::WeightsDoNotMatchSignature {
                component: self.component.to_string(),
            });
        }
        Ok(())
    }
}

/// The identity of one adapter, or of an ordered stack of them.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AdapterFingerprint(ContentHash);

impl AdapterFingerprint {
    #[must_use]
    pub const fn hash(&self) -> &ContentHash {
        &self.0
    }
}

impl fmt::Display for AdapterFingerprint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// An ordered stack of adapters applied to one request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterComposition {
    ordered: Vec<AdapterDescriptor>,
}

impl AdapterComposition {
    /// Takes the stack in the order it composes, refusing an empty one and a repeated adapter.
    pub fn ordered(ordered: Vec<AdapterDescriptor>) -> AdapterResult<Self> {
        if ordered.is_empty() {
            return Err(AdapterRefusal::EmptyComposition);
        }
        for (index, adapter) in ordered.iter().enumerate() {
            if ordered
                .iter()
                .take(index)
                .any(|earlier| earlier.component() == adapter.component())
            {
                return Err(AdapterRefusal::DuplicateInComposition {
                    component: adapter.component().to_string(),
                });
            }
        }
        Ok(Self { ordered })
    }

    #[must_use]
    pub fn adapters(&self) -> &[AdapterDescriptor] {
        &self.ordered
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.ordered.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ordered.is_empty()
    }

    /// Every adapter here is a node of the bundle's signed DAG.
    pub fn admit_into(&self, bundle: &ActivatedBundle) -> AdapterResult<()> {
        for adapter in &self.ordered {
            adapter.admit_into(bundle)?;
        }
        Ok(())
    }

    /// The composition's fingerprint: computed, never declared.
    ///
    /// The list is written positionally, so reordering it changes the digest. That is
    /// `adapter_fingerprint_covers_composition_order`, and it is the difference between a cache key
    /// that means something and one that answers `B∘A` with `A∘B`.
    pub fn fingerprint(&self) -> AdapterResult<AdapterFingerprint> {
        let domain = SchemaId::new("adapter-composition", 1)
            .map_err(|error| AdapterRefusal::from(ModelRuntimeRefusal::Core(error)))?;
        let mut writer = CanonicalWriter::new();
        writer.sequence(&self.ordered, |writer, adapter| adapter.encode(writer));
        let hash = writer
            .hash(domain)
            .map_err(|error| AdapterRefusal::from(ModelRuntimeRefusal::Security(error)))?;
        Ok(AdapterFingerprint(hash))
    }
}
