// =============================================================================
// File: npu.rs
// Description: Where an executable NPU region came from, what its manifest says, and the canonical
//              hash the signature is taken over.
// Example: NpuArtifactManifest::seal(body)?
// =============================================================================

//! The class of source is never hidden. That is chapter 13's sentence and it is enforced two ways:
//! [`NpuArtifactSource`] has no variant that omits it, and [`ArtifactSourceClass`] — the small value
//! telemetry and diagnostics carry — is derived from the source rather than declared beside it.
//!
//! Two variants have shapes that matter. `OfflineCompiledSigned` holds a
//! [`SignedArtifactRequirement`] whose fields are private and whose constructor takes a signature,
//! so there is no unsigned offline artifact — not as a `None`, not as an empty byte string, and not
//! as a struct literal. `ExternalBinaryPackage` holds an [`ExternalPackageRequirement`], which is a
//! signed requirement *plus* an allowlist and a distribution policy; and admission refuses it
//! anyway unless a policy explicitly admits the producer.

use crate::abi::{
    AdapterAbiVersion, GraphAbiVersion, KernelAbiVersion, StateAbiVersion, VersionRange,
};
use crate::canonical::CanonicalWriter;
use crate::codegen::CodegenArtifactDescriptor;
use crate::error::{ArtifactRefusal, KernelRefusal, KernelResult, VariantSubject};
use crate::trust::{RevocationEpoch, SecureTimestamp};
use std::fmt;
use tenta_core_types::{AddressedBody, ContentAddress, ContentHash};
use tenta_device::identity::{AdapterPathId, AdapterPathKind};
use tenta_quant::{QuantSpecId, SemanticName, ShapeClassId};

macro_rules! canonical_identity {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name {
            name: SemanticName,
            version: u32,
        }

        impl $name {
            #[must_use]
            pub const fn new(name: SemanticName, version: u32) -> Self {
                Self { name, version }
            }

            #[must_use]
            pub const fn name(&self) -> &SemanticName {
                &self.name
            }

            #[must_use]
            pub const fn version(&self) -> u32 {
                self.version
            }

            pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
                writer.text(self.name.as_str()).u32(self.version);
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "{}/v{}", self.name, self.version)
            }
        }
    };
}

canonical_identity!(
    ProducerIdentity,
    "Who built the artifact — an emitter, a driver's compiler, an offline toolchain."
);
canonical_identity!(
    PublisherIdentity,
    "Who published it. Chapter 13 keeps this separate from the producer on purpose: the party that \
     compiled a module and the party that stands behind it are not always the same, and a trust \
     decision is about the second."
);
canonical_identity!(
    DistributorIdentity,
    "Who distributed it, separate again from the publisher."
);
canonical_identity!(SignerKeyId, "Which key signed it.");
canonical_identity!(AllowlistId, "Which producer allowlist admits it.");
canonical_identity!(
    DistributionPolicyId,
    "Which distribution policy governs how it may travel."
);
canonical_identity!(
    NpuArchitectureId,
    "Which NPU architecture it was built for."
);

/// A signature algorithm, named generatively and carrying its strength.
///
/// Not a closed enum of algorithm names — chapter 42 forbids that shape for exactly this kind of
/// registry-shaped fact. The strength is part of the value rather than a lookup, so a policy can
/// refuse "below this many bits" without knowing every name that will ever exist.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SignatureAlgorithm {
    name: SemanticName,
    version: u32,
    strength_bits: u32,
}

impl SignatureAlgorithm {
    /// Builds the algorithm, refusing a zero strength: an algorithm that claims no strength cannot
    /// be compared with a policy floor, and admitting it would make the floor optional.
    pub fn new(name: SemanticName, version: u32, strength_bits: u32) -> KernelResult<Self> {
        if strength_bits == 0 {
            return Err(KernelRefusal::UnknownVariant {
                subject: VariantSubject::SignatureAlgorithm,
            });
        }
        Ok(Self {
            name,
            version,
            strength_bits,
        })
    }

    #[must_use]
    pub const fn name(&self) -> &SemanticName {
        &self.name
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    #[must_use]
    pub const fn strength_bits(&self) -> u32 {
        self.strength_bits
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer
            .text(self.name.as_str())
            .u32(self.version)
            .u32(self.strength_bits);
    }
}

impl fmt::Display for SignatureAlgorithm {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{}/v{}/{}b",
            self.name, self.version, self.strength_bits
        )
    }
}

/// The bytes of a signature.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArtifactSignature {
    bytes: Vec<u8>,
}

impl ArtifactSignature {
    /// Takes the bytes, refusing an empty signature. There is no "unsigned" value of this type.
    pub fn new(bytes: Vec<u8>) -> KernelResult<Self> {
        if bytes.is_empty() {
            return Err(KernelRefusal::UnsupportedArtifact(Box::new(
                ArtifactRefusal::SignatureInvalid,
            )));
        }
        Ok(Self { bytes })
    }

    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

// The address type and the trait behind it are `tenta-core-types`': four crates had written the
// same phantom-typed content hash, and `TF-P02-030` gave it one definition. What stays here is
// which documents this crate addresses and in which domains.

/// The provenance record of an artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProvenanceRecord;

impl AddressedBody for ProvenanceRecord {
    const DOMAIN: &'static str = "npu-artifact-provenance";
    const DOMAIN_VERSION: u32 = 1;
}

/// The licence metadata of an artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LicenseMetadata;

impl AddressedBody for LicenseMetadata {
    const DOMAIN: &'static str = "npu-artifact-license";
    const DOMAIN_VERSION: u32 = 1;
}

/// The software bill of materials of an artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SbomDocument;

impl AddressedBody for SbomDocument {
    const DOMAIN: &'static str = "npu-artifact-sbom";
    const DOMAIN_VERSION: u32 = 1;
}

/// What a signed artifact carries.
///
/// The fields are private and the constructor takes every one of them, including the signature.
/// There is no builder that can be finished without it and no `Default`:
///
/// ```compile_fail
/// use tenta_kernels::npu::SignedArtifactRequirement;
///
/// fn take_the_signature(requirement: SignedArtifactRequirement) {
///     let SignedArtifactRequirement { signature, .. } = requirement;
///     drop(signature);
/// }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignedArtifactRequirement {
    publisher: PublisherIdentity,
    distributor: DistributorIdentity,
    signer_key_id: SignerKeyId,
    signature_algorithm: SignatureAlgorithm,
    signature_scope: SignatureScope,
    signature: ArtifactSignature,
    expires_at: SecureTimestamp,
    revocation_epoch: RevocationEpoch,
}

impl SignedArtifactRequirement {
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        publisher: PublisherIdentity,
        distributor: DistributorIdentity,
        signer_key_id: SignerKeyId,
        signature_algorithm: SignatureAlgorithm,
        signature_scope: SignatureScope,
        signature: ArtifactSignature,
        expires_at: SecureTimestamp,
        revocation_epoch: RevocationEpoch,
    ) -> Self {
        Self {
            publisher,
            distributor,
            signer_key_id,
            signature_algorithm,
            signature_scope,
            signature,
            expires_at,
            revocation_epoch,
        }
    }

    #[must_use]
    pub const fn publisher(&self) -> &PublisherIdentity {
        &self.publisher
    }

    #[must_use]
    pub const fn distributor(&self) -> &DistributorIdentity {
        &self.distributor
    }

    #[must_use]
    pub const fn signer_key_id(&self) -> &SignerKeyId {
        &self.signer_key_id
    }

    #[must_use]
    pub const fn signature_algorithm(&self) -> &SignatureAlgorithm {
        &self.signature_algorithm
    }

    #[must_use]
    pub const fn signature_scope(&self) -> &SignatureScope {
        &self.signature_scope
    }

    #[must_use]
    pub const fn signature(&self) -> &ArtifactSignature {
        &self.signature
    }

    #[must_use]
    pub const fn expires_at(&self) -> SecureTimestamp {
        self.expires_at
    }

    #[must_use]
    pub const fn revocation_epoch(&self) -> RevocationEpoch {
        self.revocation_epoch
    }

    /// Everything except the signature and the scope it was taken over.
    ///
    /// This is what the canonical manifest hash sees. Two fields are excluded and both for the same
    /// reason: the hash a signature covers cannot contain the signature, and it cannot contain the
    /// scope either, because [`SignatureScope::of`] hashes the body — a scope inside the body would
    /// make the scope a function of itself. Excluding it is what lets
    /// [`crate::trust::TrustStore`] recompute the scope from the sealed body and require the
    /// carried one to equal it, which is how the signature ends up bound to *this* manifest rather
    /// than to a free-standing value that travelled beside it.
    fn encode_protected(&self, writer: &mut CanonicalWriter) {
        self.publisher.encode(writer);
        self.distributor.encode(writer);
        self.signer_key_id.encode(writer);
        self.signature_algorithm.encode(writer);
        writer.u64(self.expires_at.seconds());
        writer.u64(self.revocation_epoch.get());
    }
}

/// What an external binary package carries on top of a signature.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalPackageRequirement {
    signed: SignedArtifactRequirement,
    producer_allowlist: AllowlistId,
    distribution_policy: DistributionPolicyId,
}

impl ExternalPackageRequirement {
    #[must_use]
    pub const fn new(
        signed: SignedArtifactRequirement,
        producer_allowlist: AllowlistId,
        distribution_policy: DistributionPolicyId,
    ) -> Self {
        Self {
            signed,
            producer_allowlist,
            distribution_policy,
        }
    }

    #[must_use]
    pub const fn signed(&self) -> &SignedArtifactRequirement {
        &self.signed
    }

    #[must_use]
    pub const fn producer_allowlist(&self) -> &AllowlistId {
        &self.producer_allowlist
    }

    #[must_use]
    pub const fn distribution_policy(&self) -> &DistributionPolicyId {
        &self.distribution_policy
    }

    fn encode_protected(&self, writer: &mut CanonicalWriter) {
        self.signed.encode_protected(writer);
        self.producer_allowlist.encode(writer);
        self.distribution_policy.encode(writer);
    }
}

/// Where an executable region came from.
///
/// Every variant carries a payload whose fields are private, so none can be written as a literal
/// that skips its constructor.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum NpuArtifactSource {
    /// This runtime's own emitter produced it.
    RuntimeEmitted(ProducerIdentity),
    /// The device driver compiled it.
    DriverCompiled(ProducerIdentity),
    /// An offline toolchain compiled it and signed it. There is no unsigned variant.
    OfflineCompiledSigned(SignedArtifactRequirement),
    /// A binary package from outside. Denied by default.
    ExternalBinaryPackage(ExternalPackageRequirement),
}

impl NpuArtifactSource {
    /// The class, derived. Nothing declares it beside the source, so it cannot disagree with it.
    #[must_use]
    pub const fn class(&self) -> ArtifactSourceClass {
        match self {
            Self::RuntimeEmitted(_) => ArtifactSourceClass::RuntimeEmitted,
            Self::DriverCompiled(_) => ArtifactSourceClass::DriverCompiled,
            Self::OfflineCompiledSigned(_) => ArtifactSourceClass::OfflineCompiledSigned,
            Self::ExternalBinaryPackage(_) => ArtifactSourceClass::ExternalBinaryPackage,
        }
    }

    /// The signature requirement, when this class of source has one.
    #[must_use]
    pub const fn signed(&self) -> Option<&SignedArtifactRequirement> {
        match self {
            Self::OfflineCompiledSigned(requirement) => Some(requirement),
            Self::ExternalBinaryPackage(package) => Some(package.signed()),
            Self::RuntimeEmitted(_) | Self::DriverCompiled(_) => None,
        }
    }

    fn encode_protected(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::RuntimeEmitted(producer) => {
                writer.tag(1);
                producer.encode(writer);
            }
            Self::DriverCompiled(compiler) => {
                writer.tag(2);
                compiler.encode(writer);
            }
            Self::OfflineCompiledSigned(requirement) => {
                writer.tag(3);
                requirement.encode_protected(writer);
            }
            Self::ExternalBinaryPackage(package) => {
                writer.tag(4);
                package.encode_protected(writer);
            }
        }
    }
}

/// The class of an artifact's source, as telemetry and diagnostics carry it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ArtifactSourceClass {
    RuntimeEmitted,
    DriverCompiled,
    OfflineCompiledSigned,
    ExternalBinaryPackage,
}

impl ArtifactSourceClass {
    pub const ALL: [Self; 4] = [
        Self::RuntimeEmitted,
        Self::DriverCompiled,
        Self::OfflineCompiledSigned,
        Self::ExternalBinaryPackage,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RuntimeEmitted => "runtime-emitted",
            Self::DriverCompiled => "driver-compiled",
            Self::OfflineCompiledSigned => "offline-compiled-signed",
            Self::ExternalBinaryPackage => "external-binary-package",
        }
    }

    /// Reads a class, refusing an unknown spelling.
    pub fn parse(text: &str) -> KernelResult<Self> {
        match text {
            "runtime-emitted" => Ok(Self::RuntimeEmitted),
            "driver-compiled" => Ok(Self::DriverCompiled),
            "offline-compiled-signed" => Ok(Self::OfflineCompiledSigned),
            "external-binary-package" => Ok(Self::ExternalBinaryPackage),
            _ => Err(KernelRefusal::UnknownVariant {
                subject: VariantSubject::ArtifactSource,
            }),
        }
    }

    /// Whether admission requires an explicit allowlist entry before this class is loadable.
    #[must_use]
    pub const fn requires_explicit_admission(self) -> bool {
        match self {
            Self::ExternalBinaryPackage => true,
            Self::RuntimeEmitted | Self::DriverCompiled | Self::OfflineCompiledSigned => false,
        }
    }
}

impl fmt::Display for ArtifactSourceClass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What a signature covers.
///
/// Derived from a manifest body by [`SignatureScope::of`], never declared beside one. Chapter 13
/// requires the scope to bind the canonical manifest hash to the other content hashes, and a scope
/// a caller could fill in by hand would let a signature over one artifact's payload travel with
/// another's manifest.
///
/// Deriving it is only half the binding. The other half is that admission recomputes it: the scope
/// an artifact carries is compared field for field — as canonical bytes — with the scope its own
/// body produces, and a mismatch is [`crate::trust::TrustClause::SignatureScopeDoesNotBindManifest`]
/// before the signature is ever checked. That comparison is possible because the manifest hash
/// excludes the scope; a scope inside the hash it names could never be recomputed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignatureScope {
    manifest: ContentHash,
    artifact: ContentHash,
    binding_schema: ContentHash,
    provenance: ContentHash,
    license: ContentHash,
    sbom: ContentHash,
}

impl SignatureScope {
    /// The scope of a body: its canonical manifest hash plus every content hash it names.
    pub fn of(body: &NpuArtifactManifestBody) -> KernelResult<Self> {
        Ok(Self {
            manifest: body.canonical_hash()?,
            artifact: body.artifact_content_hash.clone(),
            binding_schema: body.binding_schema_hash.clone(),
            provenance: body.provenance.hash().clone(),
            license: body.license.hash().clone(),
            sbom: body.sbom.hash().clone(),
        })
    }

    #[must_use]
    pub const fn manifest(&self) -> &ContentHash {
        &self.manifest
    }

    #[must_use]
    pub const fn artifact(&self) -> &ContentHash {
        &self.artifact
    }

    #[must_use]
    pub const fn binding_schema(&self) -> &ContentHash {
        &self.binding_schema
    }

    /// The bytes a verifier signs or checks.
    pub fn canonical_bytes(&self) -> KernelResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        self.encode(&mut writer);
        Ok(writer.hash(crate::canonical::schema("npu-artifact-signature-scope", 1)?))
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.digest(&self.manifest);
        writer.digest(&self.artifact);
        writer.digest(&self.binding_schema);
        writer.digest(&self.provenance);
        writer.digest(&self.license);
        writer.digest(&self.sbom);
    }
}

/// Everything a manifest says about an artifact, except its own hash.
///
/// The body has no field for the canonical manifest hash. That is what makes the absence of
/// self-reference structural rather than a rule somebody has to remember while writing the encoder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NpuArtifactManifestBody {
    pub source: NpuArtifactSource,
    pub artifact_content_hash: ContentHash,
    pub artifact_byte_length: u64,
    pub binding_schema_hash: ContentHash,
    pub npu_architecture: NpuArchitectureId,
    pub firmware_range: VersionRange,
    pub driver_range: VersionRange,
    pub producer_or_compiler: ProducerIdentity,
    pub model_hash: ContentHash,
    pub weights_hash: ContentHash,
    pub graph_abi: GraphAbiVersion,
    pub state_abi: StateAbiVersion,
    pub shape_classes: Vec<ShapeClassId>,
    pub data_types: Vec<ContentHash>,
    pub quantization: Vec<QuantSpecId>,
    pub adapter_abi: AdapterAbiVersion,
    pub compatible_adapter_path_kinds: Vec<AdapterPathKind>,
    pub provenance: ContentAddress<ProvenanceRecord>,
    pub license: ContentAddress<LicenseMetadata>,
    pub sbom: ContentAddress<SbomDocument>,
}

impl NpuArtifactManifestBody {
    /// The canonical hash of every protected field.
    ///
    /// Three things are excluded and each is excluded structurally rather than by a rule: the hash
    /// itself, because the body has no field for it, and the signature and its scope, because
    /// [`NpuArtifactSource::encode_protected`] is the only encoder and it writes neither. The scope
    /// is excluded so that it can be *recomputed* from a sealed body — see
    /// [`SignatureScope::of`] — which is what binds a signature to one manifest.
    pub fn canonical_hash(&self) -> KernelResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.tag(1);
        self.source.encode_protected(&mut writer);
        writer.tag(2).digest(&self.artifact_content_hash);
        writer.tag(3).u64(self.artifact_byte_length);
        writer.tag(4).digest(&self.binding_schema_hash);
        writer.tag(5);
        self.npu_architecture.encode(&mut writer);
        writer
            .tag(6)
            .u32(self.firmware_range.lowest())
            .u32(self.firmware_range.highest());
        writer
            .tag(7)
            .u32(self.driver_range.lowest())
            .u32(self.driver_range.highest());
        writer.tag(8);
        self.producer_or_compiler.encode(&mut writer);
        writer.tag(9).digest(&self.model_hash);
        writer.tag(10).digest(&self.weights_hash);
        writer.tag(11).u32(self.graph_abi.get());
        writer.tag(12).u32(self.state_abi.get());
        writer.tag(13).count(self.shape_classes.len());
        for class in &self.shape_classes {
            writer.text(class.as_str());
        }
        writer.tag(14).count(self.data_types.len());
        for element in &self.data_types {
            writer.digest(element);
        }
        writer.tag(15).count(self.quantization.len());
        for quant in &self.quantization {
            writer.text(&quant.to_string());
        }
        writer.tag(16).u32(self.adapter_abi.get());
        writer
            .tag(17)
            .count(self.compatible_adapter_path_kinds.len());
        for kind in &self.compatible_adapter_path_kinds {
            writer.text(kind.name()).u32(kind.version());
        }
        writer.tag(18).digest(self.provenance.hash());
        writer.tag(19).digest(self.license.hash());
        writer.tag(20).digest(self.sbom.hash());
        Ok(writer.hash(crate::canonical::schema("npu-artifact-manifest", 1)?))
    }
}

/// What the machine actually is, as the backend reports it.
///
/// Chapter 13's sentence is that the manifest does not prove compatibility. This is the other side
/// of the comparison, and it is a separate type on purpose: a check that read both halves out of the
/// manifest would be the manifest agreeing with itself.
///
/// The adapter path is the *resolved* one — an `AdapterPathId`, because that is what exists at run
/// time — but only its `kind` is compared, because that is what a portable artifact is allowed to
/// require (invariant 31).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LivePlatform {
    architecture: NpuArchitectureId,
    firmware: u32,
    driver: u32,
    adapter_path: AdapterPathId,
    graph_abi: GraphAbiVersion,
    state_abi: StateAbiVersion,
    adapter_abi: AdapterAbiVersion,
    kernel_abi: KernelAbiVersion,
    binding_schema_hash: ContentHash,
}

impl LivePlatform {
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        architecture: NpuArchitectureId,
        firmware: u32,
        driver: u32,
        adapter_path: AdapterPathId,
        graph_abi: GraphAbiVersion,
        state_abi: StateAbiVersion,
        adapter_abi: AdapterAbiVersion,
        kernel_abi: KernelAbiVersion,
        binding_schema_hash: ContentHash,
    ) -> Self {
        Self {
            architecture,
            firmware,
            driver,
            adapter_path,
            graph_abi,
            state_abi,
            adapter_abi,
            kernel_abi,
            binding_schema_hash,
        }
    }

    #[must_use]
    pub const fn adapter_path(&self) -> &AdapterPathId {
        &self.adapter_path
    }

    #[must_use]
    pub const fn kernel_abi(&self) -> KernelAbiVersion {
        self.kernel_abi
    }

    #[must_use]
    pub const fn binding_schema_hash(&self) -> &ContentHash {
        &self.binding_schema_hash
    }
}

/// A manifest: a body and the canonical hash it claims.
///
/// Two constructors, and the difference between them is the whole trust story. [`Self::seal`]
/// computes the hash from the body, so a manifest this process built is correct by construction.
/// [`Self::claimed`] takes a hash somebody else supplied, which is what reading a manifest from
/// outside the process is; and [`Self::verify_self_hash`] is what turns a claim into a fact.
/// Admission always calls it — a lookup that trusted the claimed hash would file an artifact under
/// a name its fields do not produce.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NpuArtifactManifest {
    body: NpuArtifactManifestBody,
    canonical_manifest_hash: ContentHash,
}

impl NpuArtifactManifest {
    /// Seals a body: the hash is computed, never supplied.
    pub fn seal(body: NpuArtifactManifestBody) -> KernelResult<Self> {
        let canonical_manifest_hash = body.canonical_hash()?;
        Ok(Self {
            body,
            canonical_manifest_hash,
        })
    }

    /// Takes a manifest as it arrived, hash and all.
    #[must_use]
    pub const fn claimed(
        body: NpuArtifactManifestBody,
        canonical_manifest_hash: ContentHash,
    ) -> Self {
        Self {
            body,
            canonical_manifest_hash,
        }
    }

    #[must_use]
    pub const fn body(&self) -> &NpuArtifactManifestBody {
        &self.body
    }

    #[must_use]
    pub const fn source(&self) -> &NpuArtifactSource {
        &self.body.source
    }

    #[must_use]
    pub const fn source_class(&self) -> ArtifactSourceClass {
        self.body.source.class()
    }

    /// The hash the manifest carries.
    #[must_use]
    pub const fn canonical_manifest_hash(&self) -> &ContentHash {
        &self.canonical_manifest_hash
    }

    /// The hash the fields actually produce.
    pub fn recompute(&self) -> KernelResult<ContentHash> {
        self.body.canonical_hash()
    }

    /// Compares the two. A claimed hash that the fields do not produce is a refusal.
    pub fn verify_self_hash(&self) -> KernelResult<()> {
        let recomputed = self.recompute()?;
        let equal = recomputed
            .try_equals(&self.canonical_manifest_hash)
            .map_err(KernelRefusal::Core)?;
        if equal {
            Ok(())
        } else {
            Err(KernelRefusal::UnsupportedArtifact(Box::new(
                ArtifactRefusal::ManifestHashMismatch,
            )))
        }
    }

    /// Whether this artifact declares it covers a shape class.
    ///
    /// A request for anything else is `UnsupportedArtifact` and nothing is attempted: there is no
    /// nearest class here either.
    pub fn covers_shape_class(&self, requested: &ShapeClassId) -> KernelResult<()> {
        if self
            .body
            .shape_classes
            .iter()
            .any(|class| class == requested)
        {
            Ok(())
        } else {
            Err(KernelRefusal::UnsupportedArtifact(Box::new(
                ArtifactRefusal::ShapeClassOutsideArtifact,
            )))
        }
    }

    /// Everything the backend compares beyond the manifest's own consistency.
    ///
    /// Architecture, then the adapter path kind, then the three ABIs the manifest declares, then
    /// firmware and driver, then the shape class. Each has its own refusal, and nothing is
    /// attempted after the first one: an artifact for another architecture is not run to see
    /// whether it happens to work.
    ///
    /// The kernel ABI is not in the manifest — it belongs to the
    /// [`crate::codegen::CodegenArtifactDescriptor`] the emitter produced — so the descriptor is
    /// taken as an argument and [`Self::compatible_kernel_abi`] compares it against the same
    /// platform, on this path. All four of chapter 13's ABIs are therefore refused here; none is
    /// left to a caller who might forget it.
    pub fn compatible_with(
        &self,
        artifact: &CodegenArtifactDescriptor,
        platform: &LivePlatform,
        requested: &ShapeClassId,
    ) -> KernelResult<()> {
        if self.body.npu_architecture != platform.architecture {
            return Err(KernelRefusal::UnsupportedArtifact(Box::new(
                ArtifactRefusal::ArchitectureMismatch,
            )));
        }
        self.admits_adapter_path_kind(platform.adapter_path.kind())?;
        platform.graph_abi.matches(self.body.graph_abi)?;
        platform.state_abi.matches(self.body.state_abi)?;
        platform.adapter_abi.matches(self.body.adapter_abi)?;
        Self::compatible_kernel_abi(artifact, platform)?;
        if !self.body.firmware_range.admits(platform.firmware) {
            return Err(KernelRefusal::UnsupportedArtifact(Box::new(
                ArtifactRefusal::FirmwareOutOfRange {
                    found: platform.firmware,
                },
            )));
        }
        if !self.body.driver_range.admits(platform.driver) {
            return Err(KernelRefusal::UnsupportedArtifact(Box::new(
                ArtifactRefusal::DriverOutOfRange {
                    found: platform.driver,
                },
            )));
        }
        let binding_matches = self
            .body
            .binding_schema_hash
            .try_equals(&platform.binding_schema_hash)
            .map_err(KernelRefusal::Core)?;
        if !binding_matches {
            return Err(KernelRefusal::UnsupportedArtifact(Box::new(
                ArtifactRefusal::BindingSchemaMismatch,
            )));
        }
        self.covers_shape_class(requested)
    }

    /// The fourth ABI: the calling convention the module was emitted against.
    ///
    /// It takes no manifest because it is not a manifest fact — the emitter records it on the
    /// [`CodegenArtifactDescriptor`], which is the document that also keys the module cache. It is
    /// an associated function of the manifest rather than a free one so that the four comparisons
    /// of chapter 13 are found in one place; [`Self::compatible_with`] calls it, so an artifact
    /// whose kernel ABI is not the live one is refused on the same path as the other three.
    pub fn compatible_kernel_abi(
        artifact: &CodegenArtifactDescriptor,
        platform: &LivePlatform,
    ) -> KernelResult<()> {
        platform.kernel_abi.matches(*artifact.kernel_abi())
    }

    /// Whether this artifact declares a path kind matching the live adapter path.
    ///
    /// The manifest names durable *kinds*; the live path is an ephemeral `AdapterPathId`. Invariant
    /// 31's rule is that the kind is resolved to the live path and then everything else is checked,
    /// which is why this takes the kind of the open path rather than the path itself.
    pub fn admits_adapter_path_kind(&self, kind: &AdapterPathKind) -> KernelResult<()> {
        if self
            .body
            .compatible_adapter_path_kinds
            .iter()
            .any(|declared| declared == kind)
        {
            Ok(())
        } else {
            Err(KernelRefusal::UnsupportedArtifact(Box::new(
                ArtifactRefusal::AdapterPathKindMismatch,
            )))
        }
    }
}
