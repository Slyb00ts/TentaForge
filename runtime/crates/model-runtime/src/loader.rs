// =============================================================================
// File: loader.rs
// Description: The fail-closed loader: the component DAG, the role cardinalities, the signature
//              scope and every field comparison chapter 19 asks a loader to make.
// Example: let bundle = loader.activate(&envelope, &artifacts, &verifier, ServingMode::MultiTenant)?;
// =============================================================================

//! > The loader rejects a cycle, an unreachable or undeclared component, a duplicate role with a
//! > disallowed cardinality, a missing required role, a component outside the signature scope, and
//! > a signature that does not satisfy the policy of all reachable artifacts.
//!
//! Six refusals, six variants, six tests. They are checked in a fixed order and the order matters
//! for what a fixture proves: a graph with a cycle that is also unreachable would answer with
//! whichever check ran first, so the checks run undeclared-endpoints, then cycles over the whole
//! declared graph, then reachability from the target. A cycle reachable from the target answers
//! `ComponentCycle`; a component with no path from the target and no cycle answers
//! `UnreachableComponent`.
//!
//! Activation is the only way to hold an [`ActivatedBundle`], and activation takes a
//! [`SignedModelBundleEnvelope`] and verifies it. There is no second entry point that takes a
//! manifest, and no entry point at all that takes a loose component — which is what "an adapter that
//! is not a node of the signed bundle DAG is rejected" means once it is in the types instead of
//! in a paragraph.

use crate::auxiliary::TargetCompatibilityFingerprint;
use crate::compatibility::BundleFingerprint;
use crate::component::{
    ComponentArtifactSet, ComponentId, ComponentKind, ComponentRelation, ModelComponentRef,
};
use crate::components_meta::{BundlePolicyClass, ServingMode};
use crate::envelope::{BundleSignaturePolicy, SignedModelBundleEnvelope, VerifiedBundleBody};
use crate::error::{BundleVariantSubject, ComponentCheck, ModelRuntimeRefusal, ModelRuntimeResult};
use crate::manifest::{ModelBundleManifest, ModelBundleVersion};
use crate::role::{AuxiliaryModelRole, RoleRegistry};
use std::collections::{BTreeMap, BTreeSet};
use tenta_core_types::ContentHash;
use tenta_kernels::SignatureVerifier;
use tenta_plan::ModelBundleId;

/// Which auxiliary role has to be present for a declared input modality.
///
/// A closed table, and an unknown modality name is a refusal. A multimodal bundle that declares an
/// input this build cannot say which component turns into embeddings is a bundle whose required
/// roles nobody can check, and "we could not tell" has to mean "no".
fn role_for_modality(modality: &str) -> ModelRuntimeResult<Option<AuxiliaryModelRole>> {
    match modality {
        "text" => Ok(None),
        "vision" | "image" | "video" => Ok(Some(AuxiliaryModelRole::VisionProjector)),
        "audio" => Ok(Some(AuxiliaryModelRole::AudioEncoder)),
        _ => Err(ModelRuntimeRefusal::UnknownVariant {
            subject: BundleVariantSubject::AuxiliaryRole,
        }),
    }
}

/// The loader, holding the policy it consumes.
///
/// It does not own a trust store, a key list or a revocation epoch: chapter 19 puts those outside
/// this card, and holding the policy by value rather than deriving it is what "the loader consumes
/// the policy, it does not manage it" looks like in the types.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BundleLoader {
    roles: RoleRegistry,
    signature_policy: BundleSignaturePolicy,
}

impl BundleLoader {
    #[must_use]
    pub const fn with_policy(roles: RoleRegistry, signature_policy: BundleSignaturePolicy) -> Self {
        Self {
            roles,
            signature_policy,
        }
    }

    #[must_use]
    pub const fn roles(&self) -> &RoleRegistry {
        &self.roles
    }

    #[must_use]
    pub const fn signature_policy(&self) -> &BundleSignaturePolicy {
        &self.signature_policy
    }

    /// Activates a bundle from a verified envelope.
    pub fn activate(
        &self,
        envelope: &SignedModelBundleEnvelope,
        artifacts: &ComponentArtifactSet,
        verifier: &dyn SignatureVerifier,
        mode: ServingMode,
    ) -> ModelRuntimeResult<ActivatedBundle> {
        let verified = envelope.verify(&self.signature_policy, verifier)?;
        self.admit(envelope, verified, artifacts, mode)
    }

    /// Activates a bundle a lookup answered with, against the identity that was asked for.
    pub fn activate_as(
        &self,
        expected_id: &ModelBundleId,
        expected_version: ModelBundleVersion,
        envelope: &SignedModelBundleEnvelope,
        artifacts: &ComponentArtifactSet,
        verifier: &dyn SignatureVerifier,
        mode: ServingMode,
    ) -> ModelRuntimeResult<ActivatedBundle> {
        let verified = envelope.verify_as(
            expected_id,
            expected_version,
            &self.signature_policy,
            verifier,
        )?;
        self.admit(envelope, verified, artifacts, mode)
    }

    fn admit(
        &self,
        envelope: &SignedModelBundleEnvelope,
        verified: VerifiedBundleBody,
        artifacts: &ComponentArtifactSet,
        mode: ServingMode,
    ) -> ModelRuntimeResult<ActivatedBundle> {
        let manifest = envelope.manifest();

        // A development bundle is refused for multi-tenant serving before anything is opened. The
        // class is inside the signature, so this is not a claim the deployment can argue with.
        if manifest.provenance.policy_class() == BundlePolicyClass::Development
            && mode == ServingMode::MultiTenant
        {
            return Err(ModelRuntimeRefusal::DevelopmentBundleInMultiTenantServing {
                bundle: manifest.id.as_str().to_owned(),
            });
        }

        let declared = declared_components(manifest)?;
        validate_dag(manifest, &declared)?;
        let roles = self.validate_roles(manifest)?;
        validate_required_roles(manifest, &roles)?;
        validate_signature_scope(&declared, artifacts)?;
        validate_tokenizer_component(manifest, artifacts)?;
        self.validate_component_contracts(manifest)?;

        Ok(ActivatedBundle {
            manifest: manifest.clone(),
            body_hash: verified.body_hash().clone(),
            fingerprint: verified.fingerprint().clone(),
            mode,
            roles: self.roles.clone(),
            component_roles: roles,
            declared,
            artifacts: artifacts.clone(),
        })
    }

    /// Counts the components in each role and holds them to the schema version's cardinality.
    fn validate_roles(
        &self,
        manifest: &ModelBundleManifest,
    ) -> ModelRuntimeResult<BTreeMap<ComponentId, AuxiliaryModelRole>> {
        let mut counts: BTreeMap<AuxiliaryModelRole, usize> = BTreeMap::new();
        let mut by_component: BTreeMap<ComponentId, AuxiliaryModelRole> = BTreeMap::new();
        for auxiliary in &manifest.auxiliaries {
            // The rule lookup is what refuses a custom role nobody registered. It happens before
            // the count, so an unregistered role is `UnknownVariant` rather than a cardinality
            // answer taken from a rule that does not exist. The rule itself is read below, once
            // per role rather than once per component.
            self.roles.rule(auxiliary.role())?;
            *counts.entry(auxiliary.role().clone()).or_insert(0) += 1;
            by_component.insert(auxiliary.component().id().clone(), auxiliary.role().clone());
        }
        for (role, found) in &counts {
            let rule = self.roles.rule(role)?;
            if !rule.cardinality().admits(*found) {
                return Err(ModelRuntimeRefusal::RoleCardinalityViolated {
                    role: role.clone(),
                    allowed: rule.cardinality(),
                    found: *found,
                });
            }
        }
        Ok(by_component)
    }

    /// Every field comparison chapter 19 lists, per auxiliary component.
    fn validate_component_contracts(
        &self,
        manifest: &ModelBundleManifest,
    ) -> ModelRuntimeResult<()> {
        let expected_fingerprint = TargetCompatibilityFingerprint::of(
            &manifest.target,
            &manifest.target_profile,
            &manifest.compatibility.position_encoding,
            &manifest.compatibility.state_schema,
        )?;
        let profile = manifest.target_profile;
        for auxiliary in &manifest.auxiliaries {
            let component = auxiliary.component().id().to_string();
            let violated = |check: ComponentCheck| ModelRuntimeRefusal::ComponentContractViolated {
                component: component.clone(),
                check,
            };

            if auxiliary.target_compatibility() != &expected_fingerprint {
                return Err(violated(ComponentCheck::TargetFingerprint));
            }
            let input = auxiliary.input_abi();
            if input.hidden_size() != profile.hidden_size() {
                return Err(violated(ComponentCheck::InputDimensions));
            }
            if input.max_sequence() == 0 || input.max_sequence() > profile.context_length() {
                return Err(violated(ComponentCheck::InputDimensions));
            }
            let output = auxiliary.output_abi();
            match output.kind() {
                crate::auxiliary::ComponentOutputKind::Logits => {
                    if output.width() != profile.vocabulary_size() {
                        return Err(violated(ComponentCheck::OutputDimensions));
                    }
                }
                crate::auxiliary::ComponentOutputKind::HiddenStates
                | crate::auxiliary::ComponentOutputKind::Embeddings => {
                    if output.width() != profile.hidden_size() {
                        return Err(violated(ComponentCheck::ProjectionShape));
                    }
                }
                crate::auxiliary::ComponentOutputKind::AcceptedTokens => {
                    if output.width() == 0 || output.width() > profile.vocabulary_size() {
                        return Err(violated(ComponentCheck::OutputDimensions));
                    }
                }
                crate::auxiliary::ComponentOutputKind::AudioFrames => {
                    if output.width() == 0 {
                        return Err(violated(ComponentCheck::OutputDimensions));
                    }
                }
            }
            for tap in auxiliary.hidden_state_taps() {
                if tap.layer() >= profile.layers() {
                    return Err(violated(ComponentCheck::HiddenStateTapLayer));
                }
                if tap.width() != profile.hidden_size() {
                    return Err(violated(ComponentCheck::ProjectionShape));
                }
            }
            if output.kind().proposes_tokens()
                != auxiliary.accepted_output_semantics().proposes_tokens()
            {
                return Err(violated(ComponentCheck::AcceptedOutputSemantics));
            }
            let rules = auxiliary.quantization_compatibility();
            if rules.is_empty()
                || !rules
                    .iter()
                    .any(|rule| rule.admits(profile.weight_quantization(), input.element()))
            {
                return Err(violated(ComponentCheck::QuantizationCombination));
            }
            let needs_sequence = matches!(
                auxiliary.role(),
                AuxiliaryModelRole::VisionProjector | AuxiliaryModelRole::AudioEncoder
            );
            if needs_sequence && manifest.sequence_assembly.is_none() {
                return Err(violated(ComponentCheck::SequenceAssembly));
            }
        }
        Ok(())
    }
}

/// Every component the manifest declares, by identity, refusing two under one identity.
fn declared_components(
    manifest: &ModelBundleManifest,
) -> ModelRuntimeResult<BTreeMap<ComponentId, ModelComponentRef>> {
    let mut declared: BTreeMap<ComponentId, ModelComponentRef> = BTreeMap::new();
    let mut record = |component: &ModelComponentRef| -> ModelRuntimeResult<()> {
        let id = component.id().clone();
        if declared.contains_key(&id) {
            return Err(ModelRuntimeRefusal::DuplicateComponent {
                component: id.to_string(),
            });
        }
        declared.insert(id, component.clone());
        Ok(())
    };
    record(&manifest.target)?;
    for auxiliary in &manifest.auxiliaries {
        record(auxiliary.component())?;
    }
    record(manifest.tokenizer.component())?;
    for processor in &manifest.processors {
        record(processor.component())?;
    }
    Ok(declared)
}

/// Undeclared endpoints, then cycles, then reachability from the target.
fn validate_dag(
    manifest: &ModelBundleManifest,
    declared: &BTreeMap<ComponentId, ModelComponentRef>,
) -> ModelRuntimeResult<()> {
    let mut outgoing: BTreeMap<&ComponentId, Vec<&ComponentId>> = BTreeMap::new();
    for id in declared.keys() {
        outgoing.insert(id, Vec::new());
    }
    for edge in &manifest.component_dag {
        for endpoint in [edge.from(), edge.to()] {
            if !declared.contains_key(endpoint) {
                return Err(ModelRuntimeRefusal::UndeclaredComponent {
                    component: endpoint.to_string(),
                });
            }
        }
        if let Some(edges) = outgoing.get_mut(edge.from()) {
            edges.push(edge.to());
        }
    }

    // Depth-first, three colours. `visiting` is the recursion stack, so an edge back into it is a
    // cycle and the component it points at is the one named in the refusal.
    let mut visited: BTreeSet<&ComponentId> = BTreeSet::new();
    let mut visiting: BTreeSet<&ComponentId> = BTreeSet::new();
    for start in declared.keys() {
        detect_cycle(start, &outgoing, &mut visited, &mut visiting)?;
    }

    let mut reachable: BTreeSet<&ComponentId> = BTreeSet::new();
    let mut frontier = vec![manifest.target.id()];
    while let Some(current) = frontier.pop() {
        if !reachable.insert(current) {
            continue;
        }
        if let Some(edges) = outgoing.get(current) {
            frontier.extend(edges.iter().copied());
        }
    }
    for id in declared.keys() {
        if !reachable.contains(id) {
            return Err(ModelRuntimeRefusal::UnreachableComponent {
                component: id.to_string(),
            });
        }
    }
    Ok(())
}

fn detect_cycle<'graph>(
    current: &'graph ComponentId,
    outgoing: &BTreeMap<&'graph ComponentId, Vec<&'graph ComponentId>>,
    visited: &mut BTreeSet<&'graph ComponentId>,
    visiting: &mut BTreeSet<&'graph ComponentId>,
) -> ModelRuntimeResult<()> {
    if visited.contains(current) {
        return Ok(());
    }
    if !visiting.insert(current) {
        return Err(ModelRuntimeRefusal::ComponentCycle {
            component: current.to_string(),
        });
    }
    if let Some(edges) = outgoing.get(current) {
        for next in edges {
            if visiting.contains(next) {
                return Err(ModelRuntimeRefusal::ComponentCycle {
                    component: next.to_string(),
                });
            }
            detect_cycle(next, outgoing, visited, visiting)?;
        }
    }
    visiting.remove(current);
    visited.insert(current);
    Ok(())
}

/// The signed tokenizer contract, against the tokenizer the resolved artifact actually is.
///
/// Chapter 19: the loader "verifies the target hash and version, vocab and special tokens,
/// tokenizer normalization ...". Everything except this used to happen; the method that does it,
/// [`TokenizerComponentContract::agrees_with`], had no caller, so a bundle whose signed tokenizer
/// contract disagreed with its own artifact activated cleanly.
///
/// It is fail-closed in both halves. A store that resolved the tokenizer's artifact without reading
/// the tokenizer out of it leaves the loader nothing to compare against, and "could not check" is a
/// refusal — `ComponentCheck::TokenizerFactsUnread` — not a pass. The comparison itself then names
/// which fact disagreed.
///
/// It runs after `validate_signature_scope`, so by the time it looks the artifact is known to exist,
/// to be inside the signature and to be the bytes the body named; what is left is whether those
/// bytes are the tokenizer the body described.
fn validate_tokenizer_component(
    manifest: &ModelBundleManifest,
    artifacts: &ComponentArtifactSet,
) -> ModelRuntimeResult<()> {
    let id = manifest.tokenizer.component().id();
    let resolved =
        artifacts
            .get(id)
            .ok_or_else(|| ModelRuntimeRefusal::ComponentArtifactMissing {
                component: id.to_string(),
            })?;
    let Some(read) = resolved.tokenizer() else {
        return Err(ModelRuntimeRefusal::ComponentContractViolated {
            component: id.to_string(),
            check: ComponentCheck::TokenizerFactsUnread,
        });
    };
    manifest.tokenizer.agrees_with(read)
}

/// A declared input modality with no component that turns it into embeddings is a missing role.
fn validate_required_roles(
    manifest: &ModelBundleManifest,
    present: &BTreeMap<ComponentId, AuxiliaryModelRole>,
) -> ModelRuntimeResult<()> {
    let Some(assembly) = manifest.sequence_assembly.as_ref() else {
        return Ok(());
    };
    let held: BTreeSet<&AuxiliaryModelRole> = present.values().collect();
    for modality in &assembly.modalities {
        let Some(required) = role_for_modality(modality.modality.as_str())? else {
            continue;
        };
        if !held.contains(&required) {
            return Err(ModelRuntimeRefusal::MissingRequiredRole { role: required });
        }
    }
    Ok(())
}

/// Every declared component has a resolved artifact, and every resolved artifact belongs to a
/// declared component.
///
/// The second direction is the one that matters most: an artifact offered for a component the
/// signed body does not name is refused rather than ignored. Ignoring it is exactly how an adapter
/// ends up loaded beside a model instead of inside it, and the signature stops meaning anything.
fn validate_signature_scope(
    declared: &BTreeMap<ComponentId, ModelComponentRef>,
    artifacts: &ComponentArtifactSet,
) -> ModelRuntimeResult<()> {
    for offered in artifacts.identities() {
        if !declared.contains_key(offered) {
            return Err(ModelRuntimeRefusal::ComponentOutsideSignature {
                component: offered.to_string(),
            });
        }
    }
    for (id, component) in declared {
        let resolved =
            artifacts
                .get(id)
                .ok_or_else(|| ModelRuntimeRefusal::ComponentArtifactMissing {
                    component: id.to_string(),
                })?;
        let same = component
            .artifact_hash()
            .try_equals(resolved.artifact_hash())
            .map_err(ModelRuntimeRefusal::Core)?;
        if !same {
            return Err(ModelRuntimeRefusal::ComponentContractViolated {
                component: id.to_string(),
                check: ComponentCheck::ArtifactHash,
            });
        }
        if component.artifact_version() != resolved.artifact_version() {
            return Err(ModelRuntimeRefusal::ComponentContractViolated {
                component: id.to_string(),
                check: ComponentCheck::ArtifactVersion,
            });
        }
        if component.format() != resolved.format() {
            return Err(ModelRuntimeRefusal::ComponentContractViolated {
                component: id.to_string(),
                check: ComponentCheck::ArtifactFormat,
            });
        }
    }
    Ok(())
}

/// A bundle that verified, validated and is allowed to serve.
///
/// There is no public constructor. The only producers are [`BundleLoader::activate`] and
/// [`BundleLoader::activate_as`], both of which start by verifying a signed envelope.
#[derive(Clone, Debug, PartialEq)]
pub struct ActivatedBundle {
    manifest: ModelBundleManifest,
    body_hash: ContentHash,
    fingerprint: BundleFingerprint,
    mode: ServingMode,
    roles: RoleRegistry,
    component_roles: BTreeMap<ComponentId, AuxiliaryModelRole>,
    declared: BTreeMap<ComponentId, ModelComponentRef>,
    artifacts: ComponentArtifactSet,
}

impl ActivatedBundle {
    #[must_use]
    pub const fn manifest(&self) -> &ModelBundleManifest {
        &self.manifest
    }

    #[must_use]
    pub const fn body_hash(&self) -> &ContentHash {
        &self.body_hash
    }

    #[must_use]
    pub const fn fingerprint(&self) -> &BundleFingerprint {
        &self.fingerprint
    }

    #[must_use]
    pub const fn serving_mode(&self) -> ServingMode {
        self.mode
    }

    #[must_use]
    pub const fn artifacts(&self) -> &ComponentArtifactSet {
        &self.artifacts
    }

    #[must_use]
    pub const fn roles(&self) -> &RoleRegistry {
        &self.roles
    }

    /// The signed component under this identity, or nothing.
    ///
    /// This is the membership test every downstream consumer of a bundle node has to make before it
    /// touches a byte of the component's weights.
    #[must_use]
    pub fn component(&self, id: &ComponentId) -> Option<&ModelComponentRef> {
        self.declared.get(id)
    }

    /// The role a component holds, or nothing if it is the target, the tokenizer or a processor.
    #[must_use]
    pub fn role_of(&self, id: &ComponentId) -> Option<&AuxiliaryModelRole> {
        self.component_roles.get(id)
    }

    /// Every component the signed DAG connects to this one by this relation.
    pub fn related(
        &self,
        from: &ComponentId,
        relation: ComponentRelation,
    ) -> impl Iterator<Item = &ComponentId> {
        self.manifest
            .component_dag
            .iter()
            .filter(move |edge| edge.from() == from && edge.relation() == relation)
            .map(crate::component::ModelBundleComponentEdge::to)
    }

    /// Whether this component may run without the target it was fitted to.
    ///
    /// Chapter 19: a component "cannot be attached heuristically or run on its own if its
    /// role requires a target".
    pub fn admit_standalone(&self, id: &ComponentId) -> ModelRuntimeResult<()> {
        let component =
            self.declared
                .get(id)
                .ok_or_else(|| ModelRuntimeRefusal::UndeclaredComponent {
                    component: id.to_string(),
                })?;
        if component.kind() == ComponentKind::Target {
            return Ok(());
        }
        let Some(role) = self.component_roles.get(id) else {
            return Ok(());
        };
        if self.roles.rule(role)?.requires_target() {
            return Err(ModelRuntimeRefusal::RoleRequiresTarget { role: role.clone() });
        }
        Ok(())
    }
}
