// =============================================================================
// File: compliance.rs
// Description: Backend compliance as independently confirmed scopes. Not a ladder, and not
//              comparable.
// Example: confirmed.confirms(&ComplianceScope::FullGraphServing)
// =============================================================================

use crate::error::{DeviceError, DeviceResult, VariantSubject};
use crate::naming::canonical_ref;
use std::fmt;

canonical_ref!(
    OperatorProfileRef,
    "A versioned operator profile: the parameter of `CoreInference`.\n\nIt is a profile identity \
     and version, never a list of loaded models. Loading a model must not change the compliance of \
     a backend that was already there, so what the scope carries is the contract, not the inventory."
);

/// One guaranteed range of backend behaviour.
///
/// **Deliberately not `Ord` and not `PartialOrd`.** These are independently confirmed scopes with
/// explicit dependencies, not a chain: a GPU backend can confirm `Distributed` and `FullOptimized`
/// and not `FullGraphServing`, and any code that could write `level >= FullGraphServing` would make
/// that backend falsely eligible for multi-tenant serving. The planner asks about the scope it
/// needs, one at a time.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ComplianceScope {
    /// Discovery of the device and a safe description of what it can do.
    Discovery,
    /// Allocation, release, copies, queues and events.
    MemoryAndCopy,
    /// A portable path for the basic operators.
    ReferenceOps,
    /// The operators, dtypes, layouts and state semantics of one versioned operator profile.
    CoreInference(OperatorProfileRef),
    /// Shape classes executed without compiling every case.
    DynamicShapes,
    /// The whole prefill/decode graph as one region, with the state ABI, request slots, continuous
    /// batching and isolation that implies.
    FullGraphServing,
    /// Peer-to-peer, memory registration and the required collectives.
    Distributed,
    /// Optimised paths matching a hardware profile.
    FullOptimized,
}

/// The compliance scopes, as a bitset that crosses the plugin ABI.
///
/// One bit per variant of [`ComplianceScope`], and `CoreInference` collapses to a single "some
/// profile is confirmed" bit: the profile ref it carries is a name and a version and does not fit
/// in a flag, and a bitset that pretended otherwise would be claiming to carry an identity it
/// dropped. Which profile is confirmed stays a question for the negotiation surface.
///
/// It exists because `CapabilityBlobRepr::compliance_scopes` was a field the registry filled with a
/// literal zero (`evidence/TF-P02-028/abi-gaps.md`, G10): a planner asking a plugin what it can do
/// got the presence predicates and a hard-coded nothing, and chapter 11's whole compliance model
/// did not cross the boundary at all.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComplianceScopeFlags(u32);

impl ComplianceScopeFlags {
    /// The bit each scope is. An exhaustive match, so a scope added to the enum fails to compile
    /// here until somebody gives it a bit — the bit is part of the ABI and is written, not derived
    /// from a list's order.
    #[must_use]
    pub const fn bit(scope: &ComplianceScope) -> u32 {
        match scope {
            ComplianceScope::Discovery => 0,
            ComplianceScope::MemoryAndCopy => 1,
            ComplianceScope::ReferenceOps => 2,
            ComplianceScope::CoreInference(_) => 3,
            ComplianceScope::DynamicShapes => 4,
            ComplianceScope::FullGraphServing => 5,
            ComplianceScope::Distributed => 6,
            ComplianceScope::FullOptimized => 7,
        }
    }

    /// How many bits this build defines.
    pub const WIDTH: u32 = 8;

    #[must_use]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[must_use]
    pub fn with(mut self, scope: &ComplianceScope) -> Self {
        self.0 |= 1 << Self::bit(scope);
        self
    }

    #[must_use]
    pub fn holds(self, scope: &ComplianceScope) -> bool {
        self.0 & (1 << Self::bit(scope)) != 0
    }

    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Reads a bitset back off the wire, refusing a bit this build has no scope for.
    pub fn from_bits(bits: u32) -> DeviceResult<Self> {
        let known = (1_u32 << Self::WIDTH) - 1;
        if bits & !known != 0 {
            return Err(DeviceError::UnknownVariant {
                subject: crate::error::VariantSubject::ComplianceScope,
            });
        }
        Ok(Self(bits))
    }
}

/// What a scope depends on.
///
/// `FullGraphServing` requires *some* `CoreInference`, and which operator profile that is belongs
/// to the backend, not to this dependency graph — so the dependency is stated as "any", and a
/// concrete profile would be a claim this crate is in no position to make.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ScopeDependency {
    Scope(ComplianceScope),
    AnyCoreInference,
}

impl fmt::Display for ScopeDependency {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scope(scope) => write!(formatter, "{scope}"),
            Self::AnyCoreInference => formatter.write_str("core-inference(any profile)"),
        }
    }
}

impl ComplianceScope {
    /// The scopes this one cannot be confirmed without.
    ///
    /// The dependencies are a directed graph and nothing more; they do not induce an order, and
    /// two scopes with no path between them are simply unrelated.
    #[must_use]
    pub fn dependencies(&self) -> Vec<ScopeDependency> {
        match self {
            Self::Discovery => Vec::new(),
            Self::MemoryAndCopy | Self::ReferenceOps => {
                vec![ScopeDependency::Scope(Self::Discovery)]
            }
            Self::CoreInference(_) => vec![
                ScopeDependency::Scope(Self::MemoryAndCopy),
                ScopeDependency::Scope(Self::ReferenceOps),
            ],
            Self::DynamicShapes | Self::Distributed | Self::FullOptimized => {
                vec![ScopeDependency::Scope(Self::MemoryAndCopy)]
            }
            // Chapter 11.1 is explicit: `FullGraphServing` requires `CoreInference` and the state
            // bindings, and does *not* require `Distributed`. The state bindings are checked by the
            // capability verifier; the operator profile is checked here, as "any of them".
            Self::FullGraphServing => vec![
                ScopeDependency::Scope(Self::MemoryAndCopy),
                ScopeDependency::AnyCoreInference,
            ],
        }
    }

    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Discovery => "discovery".to_owned(),
            Self::MemoryAndCopy => "memory-and-copy".to_owned(),
            Self::ReferenceOps => "reference-ops".to_owned(),
            Self::CoreInference(profile) => format!("core-inference({profile})"),
            Self::DynamicShapes => "dynamic-shapes".to_owned(),
            Self::FullGraphServing => "full-graph-serving".to_owned(),
            Self::Distributed => "distributed".to_owned(),
            Self::FullOptimized => "full-optimized".to_owned(),
        }
    }

    /// Reads a scope out of untrusted text. `core-inference` is not parseable without its profile,
    /// so it is not spelled here: a scope that carried a default profile would be a lie.
    pub fn parse(text: &str) -> DeviceResult<Self> {
        match text {
            "discovery" => Ok(Self::Discovery),
            "memory-and-copy" => Ok(Self::MemoryAndCopy),
            "reference-ops" => Ok(Self::ReferenceOps),
            "dynamic-shapes" => Ok(Self::DynamicShapes),
            "full-graph-serving" => Ok(Self::FullGraphServing),
            "distributed" => Ok(Self::Distributed),
            "full-optimized" => Ok(Self::FullOptimized),
            _ => Err(DeviceError::UnknownVariant {
                subject: VariantSubject::ComplianceScope,
            }),
        }
    }
}

impl fmt::Display for ComplianceScope {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.label())
    }
}

/// What a backend has actually confirmed.
///
/// A `Vec` rather than a sorted set, because sorting would need `Ord` on the scope and `Ord` is the
/// thing this module is built to withhold. Membership is asked for one scope at a time; there is no
/// "highest" and no maximum.
///
/// ```compile_fail
/// use tenta_device::compliance::ComplianceScope;
///
/// # fn main() {
/// let ladder = ComplianceScope::Distributed >= ComplianceScope::FullGraphServing;
/// # }
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConfirmedScopes {
    confirmed: Vec<ComplianceScope>,
}

impl ConfirmedScopes {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Confirms one scope. Returns whether it was not already confirmed.
    ///
    /// Confirming a scope does not confirm its dependencies: an adapter that has not said it can
    /// allocate memory has not said it, whatever else it claims. [`Self::missing_dependencies`] is
    /// what reports the gap.
    pub fn confirm(&mut self, scope: ComplianceScope) -> bool {
        if self.confirmed.contains(&scope) {
            return false;
        }
        self.confirmed.push(scope);
        true
    }

    /// Whether this exact scope was confirmed. For `CoreInference`, the profile has to match.
    #[must_use]
    pub fn confirms(&self, scope: &ComplianceScope) -> bool {
        self.confirmed.contains(scope)
    }

    /// Whether any operator profile at all was confirmed.
    #[must_use]
    pub fn confirms_any_core_inference(&self) -> bool {
        self.confirmed
            .iter()
            .any(|scope| matches!(scope, ComplianceScope::CoreInference(_)))
    }

    /// Whether one dependency is satisfied.
    #[must_use]
    pub fn satisfies(&self, dependency: &ScopeDependency) -> bool {
        match dependency {
            ScopeDependency::Scope(scope) => self.confirms(scope),
            ScopeDependency::AnyCoreInference => self.confirms_any_core_inference(),
        }
    }

    /// The declared dependencies of the confirmed scopes that were not themselves confirmed.
    #[must_use]
    pub fn missing_dependencies(&self) -> Vec<(ComplianceScope, ScopeDependency)> {
        let mut missing = Vec::new();
        for scope in &self.confirmed {
            for dependency in scope.dependencies() {
                if !self.satisfies(&dependency) {
                    missing.push((scope.clone(), dependency));
                }
            }
        }
        missing
    }

    pub fn iter(&self) -> impl Iterator<Item = &ComplianceScope> {
        self.confirmed.iter()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.confirmed.len()
    }

    /// The confirmed scopes as the bitset that crosses the plugin ABI.
    #[must_use]
    pub fn flags(&self) -> ComplianceScopeFlags {
        self.iter()
            .fold(ComplianceScopeFlags::empty(), |flags, scope| {
                flags.with(scope)
            })
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.confirmed.is_empty()
    }
}

impl FromIterator<ComplianceScope> for ConfirmedScopes {
    fn from_iter<I: IntoIterator<Item = ComplianceScope>>(scopes: I) -> Self {
        let mut confirmed = Self::new();
        for scope in scopes {
            confirmed.confirm(scope);
        }
        confirmed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compliance_levels_are_not_ordered() {
        // The GPU backend of the architecture's own example: distributed and optimised, and no
        // full-graph serving anywhere in sight.
        let gpu = ConfirmedScopes::from_iter([
            ComplianceScope::Discovery,
            ComplianceScope::MemoryAndCopy,
            ComplianceScope::ReferenceOps,
            ComplianceScope::Distributed,
            ComplianceScope::FullOptimized,
        ]);
        assert!(gpu.confirms(&ComplianceScope::Distributed));
        assert!(gpu.confirms(&ComplianceScope::FullOptimized));
        assert!(!gpu.confirms(&ComplianceScope::FullGraphServing));

        // And the converse: an NPU path that serves whole graphs and does not do collectives.
        let npu = ConfirmedScopes::from_iter([
            ComplianceScope::Discovery,
            ComplianceScope::MemoryAndCopy,
            ComplianceScope::ReferenceOps,
            ComplianceScope::CoreInference(
                OperatorProfileRef::new("llm-decoder", 1).expect("canonical"),
            ),
            ComplianceScope::FullGraphServing,
        ]);
        assert!(npu.confirms(&ComplianceScope::FullGraphServing));
        assert!(!npu.confirms(&ComplianceScope::Distributed));
        assert!(!npu.confirms(&ComplianceScope::FullOptimized));

        // Nothing in the crate can rank them: the type has no `Ord`, no `PartialOrd`, no numeric
        // rank and no "highest confirmed" query. The compile-fail doctest on `ConfirmedScopes`
        // holds the compiler to it; this is the runtime half.
        assert_eq!(gpu.len(), 5);
        assert!(gpu.missing_dependencies().is_empty());
        assert!(npu.missing_dependencies().is_empty());

        // Dependencies are a graph, and a confirmed scope whose dependency is absent is reported
        // rather than inferred. Chapter 11.1 makes core inference one of them.
        let broken = ConfirmedScopes::from_iter([ComplianceScope::FullGraphServing]);
        assert_eq!(
            broken.missing_dependencies(),
            vec![
                (
                    ComplianceScope::FullGraphServing,
                    ScopeDependency::Scope(ComplianceScope::MemoryAndCopy)
                ),
                (
                    ComplianceScope::FullGraphServing,
                    ScopeDependency::AnyCoreInference
                )
            ]
        );

        // Any operator profile satisfies it; none of them is named by this crate.
        let with_profile = ConfirmedScopes::from_iter([
            ComplianceScope::Discovery,
            ComplianceScope::MemoryAndCopy,
            ComplianceScope::ReferenceOps,
            ComplianceScope::CoreInference(
                OperatorProfileRef::new("llm-decoder", 3).expect("canonical"),
            ),
            ComplianceScope::FullGraphServing,
        ]);
        assert!(with_profile.missing_dependencies().is_empty());
        assert!(with_profile.confirms_any_core_inference());
        assert!(!gpu.confirms_any_core_inference());
    }

    #[test]
    fn core_inference_is_parametrised_by_profile_not_by_model() {
        let first = OperatorProfileRef::new("llm-decoder", 1).expect("canonical");
        let second = OperatorProfileRef::new("llm-decoder", 2).expect("canonical");
        let confirmed = ConfirmedScopes::from_iter([ComplianceScope::CoreInference(first.clone())]);

        assert!(confirmed.confirms(&ComplianceScope::CoreInference(first)));
        // A newer operator profile is a different scope, so loading a model that needs it cannot
        // silently promote the backend that confirmed the older one.
        assert!(!confirmed.confirms(&ComplianceScope::CoreInference(second)));
    }

    #[test]
    fn unknown_compliance_scope_is_refused() {
        assert_eq!(
            ComplianceScope::parse("full-serving"),
            Err(DeviceError::UnknownVariant {
                subject: VariantSubject::ComplianceScope
            })
        );
        // `core-inference` has no textual form without its profile, so it is not parseable.
        assert_eq!(
            ComplianceScope::parse("core-inference"),
            Err(DeviceError::UnknownVariant {
                subject: VariantSubject::ComplianceScope
            })
        );
    }
}
