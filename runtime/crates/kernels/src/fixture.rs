// =============================================================================
// File: fixture.rs
// Description: The shared test and evidence fixture: a kernel whose answers are declared, a keyed
//              verifier that is not a signature scheme, and the builders both use.
// Example: Fixture::new()?.registry_with(vec![kernel])?
// =============================================================================

//! Behind the `fixture` feature and `cfg(test)`, so the shipped library carries none of it. Two
//! things here would be dangerous in a shipped library and are the reason for the gate.
//!
//! [`KeyedDigestVerifier`] is **not a signature scheme.** It is a keyed digest: the "signature" is
//! `sha256(key || scope)`, anyone holding the key can produce one, and there is no public half.
//! What it is good for is exercising the *policy* — expiry, revocation, the algorithm floor, the
//! chain, the gate — which is what this card owns. Real key material implements
//! [`crate::trust::SignatureVerifier`] and this type never leaves the tests.
//!
//! [`DeclaredKernel`] answers whatever it was told to answer. A kernel that computes its support
//! from the context would make the selector's tests tests of the kernel.

use crate::abi::{
    AdapterAbiVersion, GraphAbiVersion, KernelAbiVersion, StateAbiVersion, VersionRange,
};
use crate::canonical::CanonicalWriter;
use crate::codegen::{
    CodegenArtifactDescriptor, CodegenArtifactDescriptorDraft, CompileOptions, EmitterVersion,
    RelocationTable, ResourceUsage, VerificationRecord,
};
use crate::cost::KernelCostEstimate;
use crate::error::KernelResult;
use crate::kernel::{Kernel, KernelContext, KernelDescriptor, LaunchContext};
use crate::key::{KernelKey, KernelKeyDraft, RegionOperation, StateKernelAccessProfileId};
use crate::npu::{
    AllowlistId, ArtifactSignature, ArtifactSourceClass, DistributionPolicyId, DistributorIdentity,
    ExternalPackageRequirement, LicenseMetadata, NpuArchitectureId, NpuArtifactManifest,
    NpuArtifactManifestBody, NpuArtifactSource, ProducerIdentity, ProvenanceRecord,
    PublisherIdentity, SbomDocument, SignatureAlgorithm, SignatureScope, SignedArtifactRequirement,
    SignerKeyId,
};
use crate::store::payload_checksum;
use crate::support::SupportResult;
use crate::target::{InstructionSetVersion, ModuleFormat, TargetClass, TargetDescriptor};
use crate::trust::{RevocationEpoch, SecureTimestamp, SignatureVerifier};
use sha2::{Digest, Sha256};
use tenta_core_types::ContentAddress;
use tenta_core_types::{CapabilityId, CapabilitySet, ContentHash};
use tenta_device::identity::AdapterPathKind;
use tenta_device::state::{
    AlignmentRequirement, StateAccessOperation, StateEncodingPhase, StateEncodingProfilePattern,
    StateKernelAccessProfile, StateLayoutClass,
};
use tenta_ir::{
    DialectLevel, IrRegistry, OperandConstraint, OperationDeclaration, OperationRealization,
    OperationSignature, RealizationTarget, ShapeRelation, TargetDialect,
};
use tenta_memory::{EventId, PhysicalLayout};
use tenta_quant::{
    BackendId, EffectDeclaration, ElementType, ExecutionMode, KernelVersion, NumericRegistry,
    RegisteredSemanticId, SemanticName, SemanticNamespace, SemanticVersion, ShapeClassId,
    standard_alias,
};

/// A hash in the fixture's own domain, so nothing built here can be mistaken for a real digest.
pub fn fixture_hash(label: &str) -> KernelResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    writer.text(label);
    Ok(writer.hash(crate::canonical::schema("kernel-fixture", 1)?))
}

/// A hash in a named domain, for the content addresses that require one.
pub fn domain_hash(domain: &str, version: u32, label: &str) -> KernelResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    writer.text(label);
    Ok(writer.hash(crate::canonical::schema(domain, version)?))
}

/// A keyed digest standing in for a signature. Not a signature scheme; see the module note.
#[derive(Clone, Debug, Default)]
pub struct KeyedDigestVerifier;

impl KeyedDigestVerifier {
    /// Produces the value [`Self::verify`] will accept.
    #[must_use]
    pub fn sign(key: &SignerKeyId, scope: &ContentHash) -> Vec<u8> {
        let mut hasher = Sha256::new();
        hasher.update(b"tentaforge/fixture-keyed-digest/1\0");
        hasher.update(key.name().as_str().as_bytes());
        hasher.update(key.version().to_be_bytes());
        hasher.update(scope.digest());
        hasher.finalize().to_vec()
    }
}

impl SignatureVerifier for KeyedDigestVerifier {
    fn verify(&self, key: &SignerKeyId, scope: &ContentHash, signature: &[u8]) -> bool {
        Self::sign(key, scope) == signature
    }
}

/// A verifier that accepts nothing, for the refusal path.
#[derive(Clone, Debug, Default)]
pub struct RefusingVerifier;

impl SignatureVerifier for RefusingVerifier {
    fn verify(&self, _key: &SignerKeyId, _scope: &ContentHash, _signature: &[u8]) -> bool {
        false
    }
}

/// A kernel whose three answers were declared when it was built.
pub struct DeclaredKernel {
    descriptor: KernelDescriptor,
    support: SupportResult,
    cost: KernelCostEstimate,
}

impl DeclaredKernel {
    #[must_use]
    pub const fn new(
        descriptor: KernelDescriptor,
        support: SupportResult,
        cost: KernelCostEstimate,
    ) -> Self {
        Self {
            descriptor,
            support,
            cost,
        }
    }
}

impl Kernel for DeclaredKernel {
    fn descriptor(&self) -> &KernelDescriptor {
        &self.descriptor
    }

    fn supports(&self, _context: &KernelContext<'_>) -> SupportResult {
        self.support
    }

    fn estimate_cost(&self, _context: &KernelContext<'_>) -> KernelResult<KernelCostEstimate> {
        Ok(self.cost)
    }

    fn launch(&self, context: &mut LaunchContext) -> KernelResult<EventId> {
        context.record_source(self.descriptor.source_class());
        Ok(context.completion())
    }
}

/// The registry, identities and building blocks both the tests and the evidence run share.
pub struct Fixture {
    pub registry: IrRegistry,
    pub rms_norm: RegisteredSemanticId,
    pub projection: RegisteredSemanticId,
    pub kernel_identity: RegisteredSemanticId,
    pub quant: tenta_quant::QuantSpecId,
}

impl Fixture {
    /// Builds the fixture, registering the operations the keys name.
    pub fn new() -> KernelResult<Self> {
        let mut numeric = NumericRegistry::with_standard_formats()?;
        let spec = tenta_quant::QuantSpec::validate(
            tenta_quant::QuantSpecDraft {
                storage: standard_alias(&numeric, "int8")?,
                compute: standard_alias(&numeric, "fp16")?,
                accumulator: standard_alias(&numeric, "fp32")?,
                group_size: None,
                scale_layout: tenta_quant::ScaleLayout::PerTensor,
                zero_point: tenta_quant::ZeroPointMode::Absent,
                block_shape: None,
                rounding: tenta_quant::RoundingMode::NearestTiesToEven,
                saturation: tenta_quant::SaturationMode::Saturate,
            },
            &numeric,
        )?;
        let quant = numeric.register_quant_spec(spec)?;
        let mut registry = IrRegistry::new(numeric);
        let rms_norm = register_operation(&mut registry, "rms-norm")?;
        let projection = register_operation(&mut registry, "quantized-projection")?;
        let kernel_identity = register_operation(&mut registry, "fused-norm-projection-gfx1201")?;
        Ok(Self {
            registry,
            rms_norm,
            projection,
            kernel_identity,
            quant,
        })
    }

    /// The numeric registry underneath the IR one.
    #[must_use]
    pub const fn numeric(&self) -> &NumericRegistry {
        self.registry.numeric()
    }

    /// The element type every fixture key uses for its inputs.
    pub fn fp32(&self) -> KernelResult<ElementType> {
        Ok(ElementType::Float(tenta_quant::FloatType::new(
            standard_alias(self.numeric(), "fp32")?,
        )))
    }

    pub fn fp16(&self) -> KernelResult<ElementType> {
        Ok(ElementType::Float(tenta_quant::FloatType::new(
            standard_alias(self.numeric(), "fp16")?,
        )))
    }

    /// The target class the fixture registers kernels for.
    pub fn target(&self) -> KernelResult<TargetClass> {
        Ok(TargetClass::new(
            TargetDialect::GpuSimt,
            AdapterPathKind::new("native-kfd", 1)?,
        ))
    }

    /// The exact target descriptor.
    pub fn target_descriptor(&self) -> KernelResult<TargetDescriptor> {
        TargetDescriptor::new(self.target()?, "gfx1201", CapabilitySet::new())
    }

    /// One physical layout.
    #[must_use]
    pub fn layout(&self, byte_length: u64) -> PhysicalLayout {
        PhysicalLayout {
            class: StateLayoutClass::Blocked,
            alignment: AlignmentRequirement(256),
            byte_length,
        }
    }

    /// One state access profile identity.
    pub fn access_profile(&self, name: &str) -> KernelResult<StateKernelAccessProfileId> {
        StateKernelAccessProfileId::of(&StateKernelAccessProfile {
            operation: StateAccessOperation::Append,
            encoding: StateEncodingProfilePattern::new(name, 1)?,
            phase: StateEncodingPhase::InUse,
            layout: StateLayoutClass::Paged,
            alignment: AlignmentRequirement(128),
            mutable_access: true,
        })
    }

    /// A capability the fixture's kernels require.
    pub fn capability(&self, name: &str, version: u32) -> KernelResult<CapabilityId> {
        Ok(CapabilityId::new("matrix-isa", name, version)?)
    }

    /// The fixture's baseline key: two operations, one input, one output, one layout, no quant,
    /// one state profile, one capability.
    pub fn key(&self) -> KernelResult<KernelKey> {
        let mut capabilities = CapabilitySet::new();
        capabilities.declare(self.capability("wmma", 1)?);
        KernelKey::new(
            KernelKeyDraft {
                op: RegionOperation::new(
                    vec![self.rms_norm.clone(), self.projection.clone()],
                    &self.registry,
                )?,
                input_types: vec![self.fp32()?],
                output_types: vec![self.fp32()?],
                layouts: vec![self.layout(4096)],
                quant: None,
                state_access: vec![self.access_profile("kv-in-use")?],
                target: self.target()?,
                required_capabilities: capabilities,
                shape_class: ShapeClassId::new("decode-1")?,
                execution_mode: ExecutionMode::Deterministic,
            },
            &self.registry,
        )
    }

    /// The codegen descriptor the fixture's kernels carry.
    pub fn codegen(&self) -> KernelResult<CodegenArtifactDescriptor> {
        CodegenArtifactDescriptor::new(self.codegen_draft()?)
    }

    pub fn codegen_draft(&self) -> KernelResult<CodegenArtifactDescriptorDraft> {
        Ok(CodegenArtifactDescriptorDraft {
            emitter_version: EmitterVersion::new(SemanticName::new("gfx1201-emitter")?, 3),
            source_ir_hash: fixture_hash("source-ir")?,
            target: self.target_descriptor()?,
            module_format: ModuleFormat::AmdCodeObject,
            instruction_set_version: InstructionSetVersion::new(12, 0, 1),
            kernel_abi: KernelAbiVersion::new(6),
            relocations: RelocationTable::empty(),
            required_capabilities: CapabilitySet::new(),
            resource_usage: ResourceUsage {
                vector_registers: 64,
                scalar_registers: 16,
                shared_memory_bytes: 8192,
                stack_bytes: 0,
            },
            compile_options: CompileOptions::none(),
            verification: VerificationRecord::new(
                SemanticName::new("code-object-contract")?,
                1,
                fixture_hash("verdict")?,
            ),
        })
    }

    /// A kernel that answers `Supported` and costs what it is told.
    pub fn kernel(
        &self,
        key: KernelKey,
        support: SupportResult,
        cost: KernelCostEstimate,
        source: ArtifactSourceClass,
    ) -> KernelResult<DeclaredKernel> {
        self.kernel_named("fused-norm-projection", key, support, cost, source)
    }

    /// The same, under a named identity, for the places that need two distinguishable kernels of
    /// one version — two launch variants of one kernel are what an autotuning run compares.
    pub fn kernel_named(
        &self,
        name: &str,
        key: KernelKey,
        support: SupportResult,
        cost: KernelCostEstimate,
        source: ArtifactSourceClass,
    ) -> KernelResult<DeclaredKernel> {
        let identity = RegisteredSemanticId::new(
            SemanticNamespace::new("fixture")?,
            SemanticName::new(name)?,
            SemanticVersion::new(1),
            fixture_hash("kernel-identity")?,
        );
        Ok(DeclaredKernel::new(
            KernelDescriptor::new(
                identity,
                KernelVersion::new(SemanticName::new("fused-norm-projection")?, 1),
                key,
                self.codegen()?,
                source,
            ),
            support,
            cost,
        ))
    }

    /// A manifest body for a payload, with everything a signature scope needs.
    pub fn manifest_body(
        &self,
        payload: &[u8],
        source: NpuArtifactSource,
    ) -> KernelResult<NpuArtifactManifestBody> {
        Ok(NpuArtifactManifestBody {
            source,
            artifact_content_hash: payload_checksum(payload)?,
            artifact_byte_length: payload.len() as u64,
            binding_schema_hash: fixture_hash("binding-schema")?,
            npu_architecture: NpuArchitectureId::new(SemanticName::new("xdna2")?, 1),
            firmware_range: VersionRange::new(100, 200)?,
            driver_range: VersionRange::new(10, 20)?,
            producer_or_compiler: ProducerIdentity::new(SemanticName::new("vendor-aie")?, 4),
            model_hash: fixture_hash("model")?,
            weights_hash: fixture_hash("weights")?,
            graph_abi: GraphAbiVersion::new(2),
            state_abi: StateAbiVersion::new(3),
            shape_classes: vec![
                ShapeClassId::new("prefill-512")?,
                ShapeClassId::new("decode-1")?,
            ],
            data_types: vec![fixture_hash("fp16")?],
            quantization: Vec::new(),
            adapter_abi: AdapterAbiVersion::new(5),
            compatible_adapter_path_kinds: vec![AdapterPathKind::new("native-amdxdna", 1)?],
            provenance: ContentAddress::<ProvenanceRecord>::in_domain(domain_hash(
                "npu-artifact-provenance",
                1,
                "provenance",
            )?)?,
            license: ContentAddress::<LicenseMetadata>::in_domain(domain_hash(
                "npu-artifact-license",
                1,
                "license",
            )?)?,
            sbom: ContentAddress::<SbomDocument>::in_domain(domain_hash(
                "npu-artifact-sbom",
                1,
                "sbom",
            )?)?,
        })
    }

    /// The algorithm the fixture's policy admits.
    pub fn algorithm(&self) -> KernelResult<SignatureAlgorithm> {
        SignatureAlgorithm::new(SemanticName::new("ml-dsa-65")?, 1, 192)
    }

    /// A weak algorithm the policy floor refuses.
    pub fn weak_algorithm(&self) -> KernelResult<SignatureAlgorithm> {
        SignatureAlgorithm::new(SemanticName::new("ml-dsa-65")?, 1, 64)
    }

    pub fn signer(&self) -> KernelResult<SignerKeyId> {
        Ok(SignerKeyId::new(SemanticName::new("vendor-signing")?, 2))
    }

    /// The operator's provisioned root, distinct from the signing key it vouches for. Two
    /// identities rather than one, so rotating the leaf out is a thing that can happen.
    pub fn root_key(&self) -> KernelResult<SignerKeyId> {
        Ok(SignerKeyId::new(SemanticName::new("operator-root")?, 1))
    }

    /// A signed source over a payload, valid until `expires_at`.
    ///
    /// The scope is derived from the body — in two passes, because a signature over a scope has to
    /// be taken over the same bytes the verifier will recompute, and the body contains the source.
    /// The first pass builds the finished source with a placeholder scope and a placeholder
    /// signature; the second signs the scope that body produced. That works precisely because the
    /// canonical manifest hash excludes *both* the scope and the signature: the two bodies differ
    /// only in fields the hash does not see, so the scope derived from the first is the scope the
    /// second produces, which is what `TrustStore` recomputes and compares.
    pub fn signed_source(
        &self,
        payload: &[u8],
        algorithm: SignatureAlgorithm,
        expires_at: SecureTimestamp,
        revocation_epoch: RevocationEpoch,
        external: bool,
    ) -> KernelResult<NpuArtifactSource> {
        let placeholder_scope = SignatureScope::of(&self.manifest_body(
            payload,
            NpuArtifactSource::RuntimeEmitted(ProducerIdentity::new(
                SemanticName::new("placeholder")?,
                1,
            )),
        )?)?;
        let signer = self.signer()?;
        let build =
            |scope: SignatureScope, signature: Vec<u8>| -> KernelResult<NpuArtifactSource> {
                let requirement = SignedArtifactRequirement::new(
                    PublisherIdentity::new(SemanticName::new("vendor-publishing")?, 1),
                    DistributorIdentity::new(SemanticName::new("vendor-distribution")?, 1),
                    signer.clone(),
                    algorithm.clone(),
                    scope,
                    ArtifactSignature::new(signature)?,
                    expires_at,
                    revocation_epoch,
                );
                Ok(if external {
                    NpuArtifactSource::ExternalBinaryPackage(ExternalPackageRequirement::new(
                        requirement,
                        AllowlistId::new(SemanticName::new("vendor-allowlist")?, 1),
                        DistributionPolicyId::new(SemanticName::new("internal-only")?, 1),
                    ))
                } else {
                    NpuArtifactSource::OfflineCompiledSigned(requirement)
                })
            };

        // First pass: the finished source with a placeholder scope and signature, to find what the
        // real body hashes to once this source is in it. Neither placeholder reaches the hash.
        let first = build(placeholder_scope, vec![0])?;
        let real_scope = SignatureScope::of(&self.manifest_body(payload, first)?)?;
        let signature = KeyedDigestVerifier::sign(&signer, &real_scope.canonical_bytes()?);
        build(real_scope, signature)
    }

    /// A sealed manifest over a payload with a signed source.
    pub fn signed_manifest(
        &self,
        payload: &[u8],
        algorithm: SignatureAlgorithm,
        expires_at: SecureTimestamp,
        revocation_epoch: RevocationEpoch,
        external: bool,
    ) -> KernelResult<NpuArtifactManifest> {
        let source =
            self.signed_source(payload, algorithm, expires_at, revocation_epoch, external)?;
        NpuArtifactManifest::seal(self.manifest_body(payload, source)?)
    }
}

/// Declares one operation in the IR registry and returns its identity.
///
/// A `Target`-level operation with one operand, one result and a native realization: the smallest
/// declaration `IrRegistry::register_operation` accepts, which is all a key needs to resolve.
fn register_operation(registry: &mut IrRegistry, name: &str) -> KernelResult<RegisteredSemanticId> {
    let mut writer = CanonicalWriter::new();
    writer.text(name);
    let schema = writer.hash(crate::canonical::schema("kernel-fixture-semantics", 1)?);
    let mut declaration = OperationDeclaration::new(
        SemanticNamespace::new("fixture")?,
        SemanticName::new(name)?,
        SemanticVersion::new(1),
        DialectLevel::Target,
    );
    declaration.schema_hash = Some(schema);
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
        target: RealizationTarget::NativeRegion(BackendId::new("reference")?),
        rule: crate::canonical::CanonicalWriter::new()
            .hash(crate::canonical::schema("kernel-fixture-lowering", 1)?),
    }];
    Ok(registry.register_operation(declaration)?)
}
