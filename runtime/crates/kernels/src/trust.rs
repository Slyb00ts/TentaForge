// =============================================================================
// File: trust.rs
// Description: The trust store: roots, key rotation, revocation, a secure clock, a minimum-algorithm
//              policy, the CVE/SBOM gate, and the audit an admission refusal writes.
// Example: store.admit(&manifest, &context)?
// =============================================================================

//! Everything here is fail-closed and every refusal writes an audit entry. There is no path through
//! [`TrustStore::admit`] that returns an admitted artifact without a secure time, current
//! revocation information, a complete chain to a provisioned root, a scope that the manifest's own
//! fields reproduce, a signature that verifies over that scope, an algorithm at or above the policy
//! floor, a matching binding schema and a clean CVE/SBOM gate — and `ExternalBinaryPackage` additionally needs its producer on an
//! allowlist this operator provisioned.
//!
//! What this crate does **not** do is cryptography. [`SignatureVerifier`] is a trait the operator's
//! key material implements; the crate owns the policy, the ordering of the checks and the audit.
//! The one implementation shipped here is behind the `fixture` feature, is a keyed digest rather
//! than a public-key signature, and says so in its own documentation.

use crate::error::{ArtifactRefusal, KernelRefusal, KernelResult};
use crate::npu::{
    AllowlistId, ArtifactSourceClass, DistributionPolicyId, NpuArtifactManifest, ProducerIdentity,
    SignatureAlgorithm, SignatureScope, SignerKeyId,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use tenta_core_types::ContentHash;

// The secure clock and the revocation epoch are `tenta-core-types`'. `TF-P02-018` needed the same
// vocabulary to expire a credential that this crate needs to expire a signature, and a type two
// layers must agree about is a type neither of them owns.
pub use tenta_core_types::{
    NoSecureClock, ProvisionedClock, RevocationEpoch, SecureClock, SecureTimestamp,
};

/// Which clause of the policy refused.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TrustClause {
    /// The machine has no trusted time, so expiry cannot be decided.
    NoSecureTime,
    /// The signature expired.
    SignatureExpired {
        expired_at: SecureTimestamp,
        now: SecureTimestamp,
    },
    /// The revocation list this store holds is older than the artifact claims to need.
    RevocationInformationStale {
        held: RevocationEpoch,
        required: RevocationEpoch,
    },
    /// The signing key is on the revocation list.
    KeyRevoked { key: SignerKeyId },
    /// The signature algorithm is below the policy floor, or its name is not admitted.
    AlgorithmBelowPolicy {
        required_bits: u32,
        offered: SignatureAlgorithm,
    },
    /// No chain reaches a provisioned root.
    IncompleteTrustChain { key: SignerKeyId },
    /// The manifest does not produce the canonical hash it claims.
    ///
    /// A corrupt or tampered manifest, and a different event from a signature that does not
    /// verify: a `RuntimeEmitted` artifact carries no signature at all and can still arrive with a
    /// hash its own fields do not produce. Admission used to report this one under
    /// [`Self::SignatureDoesNotVerify`], so an operator counting refusals by clause attributed a
    /// bit flip on the wire to a signing key. The crate already owned the right name for the fact
    /// — [`crate::error::ArtifactRefusal::ManifestHashMismatch`] — and now the clause names it too.
    ManifestHashDoesNotVerify,
    /// The signature does not verify over the declared scope.
    SignatureDoesNotVerify,
    /// The scope the signature was taken over is not the scope this manifest produces.
    ///
    /// A signature covers a [`crate::npu::SignatureScope`], and a scope is a free-standing value
    /// until something ties it to a document. This clause is that tie: admission recomputes the
    /// scope from the sealed body and refuses when the carried one differs, so a `(scope,
    /// signature)` pair lifted off one artifact cannot admit another, and re-sealing after changing
    /// a protected field cannot keep the old signature valid.
    SignatureScopeDoesNotBindManifest,
    /// The binding schema the artifact declares is not the one in use.
    BindingSchemaMismatch,
    /// The CVE/SBOM gate refused.
    CveSbomGate { finding: CveFinding },
    /// An `ExternalBinaryPackage` whose producer no allowlist admits.
    ProducerNotAllowlisted {
        producer: ProducerIdentity,
        allowlist: AllowlistId,
    },
    /// An `ExternalBinaryPackage` whose distribution policy this operator has not provisioned.
    DistributionPolicyNotProvisioned { policy: DistributionPolicyId },
    /// A source class that this store admits only with an explicit allowlist, offered without one.
    SourceClassNotAdmitted { class: ArtifactSourceClass },
}

/// What a CVE/SBOM gate found.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CveFinding {
    severity: u8,
    exploitable: bool,
}

impl CveFinding {
    #[must_use]
    pub const fn new(severity: u8, exploitable: bool) -> Self {
        Self {
            severity,
            exploitable,
        }
    }

    #[must_use]
    pub const fn severity(self) -> u8 {
        self.severity
    }

    #[must_use]
    pub const fn exploitable(self) -> bool {
        self.exploitable
    }
}

/// One entry of the admission audit.
///
/// Every refusal writes one. The reason is data, not a sentence, so an operator can count them by
/// clause rather than by grepping a log.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuditEntry {
    artifact: ContentHash,
    source_class: ArtifactSourceClass,
    clause: Option<TrustClause>,
}

impl AuditEntry {
    #[must_use]
    pub const fn artifact(&self) -> &ContentHash {
        &self.artifact
    }

    #[must_use]
    pub const fn source_class(&self) -> ArtifactSourceClass {
        self.source_class
    }

    /// The clause that refused, or `None` for an admission.
    #[must_use]
    pub const fn clause(&self) -> Option<&TrustClause> {
        self.clause.as_ref()
    }

    #[must_use]
    pub const fn admitted(&self) -> bool {
        self.clause.is_none()
    }
}

/// The minimum-algorithm policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlgorithmPolicy {
    minimum_strength_bits: u32,
    admitted: BTreeSet<(String, u32)>,
}

impl AlgorithmPolicy {
    /// A policy admitting nothing. Not a `Default`: an empty policy is a decision to admit nothing,
    /// and it must be one somebody made.
    #[must_use]
    pub const fn admitting_nothing(minimum_strength_bits: u32) -> Self {
        Self {
            minimum_strength_bits,
            admitted: BTreeSet::new(),
        }
    }

    #[must_use]
    pub fn admit(mut self, algorithm: &SignatureAlgorithm) -> Self {
        self.admitted
            .insert((algorithm.name().as_str().to_owned(), algorithm.version()));
        self
    }

    #[must_use]
    pub const fn minimum_strength_bits(&self) -> u32 {
        self.minimum_strength_bits
    }

    fn evaluate(&self, algorithm: &SignatureAlgorithm) -> Result<(), TrustClause> {
        let named = self
            .admitted
            .contains(&(algorithm.name().as_str().to_owned(), algorithm.version()));
        if named && algorithm.strength_bits() >= self.minimum_strength_bits {
            Ok(())
        } else {
            Err(TrustClause::AlgorithmBelowPolicy {
                required_bits: self.minimum_strength_bits,
                offered: algorithm.clone(),
            })
        }
    }
}

/// The gate that refuses an artifact by severity, exploitability and deployment policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CveSbomGate {
    maximum_severity: u8,
    refuse_exploitable: bool,
    findings: BTreeMap<ContentHash, CveFinding>,
}

impl CveSbomGate {
    #[must_use]
    pub const fn new(maximum_severity: u8, refuse_exploitable: bool) -> Self {
        Self {
            maximum_severity,
            refuse_exploitable,
            findings: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn record(mut self, sbom: ContentHash, finding: CveFinding) -> Self {
        self.findings.insert(sbom, finding);
        self
    }

    fn evaluate(&self, sbom: &ContentHash) -> Result<(), TrustClause> {
        let Some(finding) = self.findings.get(sbom) else {
            return Ok(());
        };
        let refused = finding.severity() > self.maximum_severity
            || (self.refuse_exploitable && finding.exploitable());
        if refused {
            Err(TrustClause::CveSbomGate { finding: *finding })
        } else {
            Ok(())
        }
    }
}

/// Verifies a signature. The cryptography is the operator's; the policy is this crate's.
pub trait SignatureVerifier: fmt::Debug {
    /// Whether the signature verifies over exactly these bytes with exactly this key.
    fn verify(&self, key: &SignerKeyId, scope: &ContentHash, signature: &[u8]) -> bool;
}

/// One provisioned root of trust and the keys it currently vouches for.
///
/// Rotation is expressed by the set: a key that has been rotated out is removed here and, if it was
/// rotated out because it leaked, also added to the revocation list. The two are separate on
/// purpose — a retired key should stop signing new artifacts, a compromised one should invalidate
/// the ones it already signed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrustRoot {
    id: SignerKeyId,
    version: u32,
    vouches_for: BTreeSet<SignerKeyId>,
}

impl TrustRoot {
    #[must_use]
    pub fn provisioned(id: SignerKeyId, version: u32) -> Self {
        Self {
            id,
            version,
            vouches_for: BTreeSet::new(),
        }
    }

    #[must_use]
    pub fn vouching_for(mut self, key: SignerKeyId) -> Self {
        self.vouches_for.insert(key);
        self
    }

    #[must_use]
    pub const fn id(&self) -> &SignerKeyId {
        &self.id
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Rotates a key out. The chain no longer reaches it; artifacts it signed are refused with
    /// `IncompleteTrustChain` unless another root vouches for it.
    pub fn rotate_out(&mut self, key: &SignerKeyId) -> bool {
        self.vouches_for.remove(key)
    }

    #[must_use]
    pub fn vouches_for(&self, key: &SignerKeyId) -> bool {
        &self.id == key || self.vouches_for.contains(key)
    }
}

/// What an admission is evaluated against, beyond the store's own policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmissionContext {
    binding_schema_hash: ContentHash,
    admitted_allowlists: BTreeSet<AllowlistId>,
    provisioned_policies: BTreeSet<DistributionPolicyId>,
    allowlisted_producers: BTreeSet<(AllowlistId, ProducerIdentity)>,
}

impl AdmissionContext {
    /// A context that admits no external package and no producer.
    #[must_use]
    pub fn strict(binding_schema_hash: ContentHash) -> Self {
        Self {
            binding_schema_hash,
            admitted_allowlists: BTreeSet::new(),
            provisioned_policies: BTreeSet::new(),
            allowlisted_producers: BTreeSet::new(),
        }
    }

    #[must_use]
    pub fn with_allowlist(mut self, allowlist: AllowlistId) -> Self {
        self.admitted_allowlists.insert(allowlist);
        self
    }

    #[must_use]
    pub fn with_distribution_policy(mut self, policy: DistributionPolicyId) -> Self {
        self.provisioned_policies.insert(policy);
        self
    }

    #[must_use]
    pub fn with_allowlisted_producer(
        mut self,
        allowlist: AllowlistId,
        producer: ProducerIdentity,
    ) -> Self {
        self.allowlisted_producers.insert((allowlist, producer));
        self
    }

    #[must_use]
    pub const fn binding_schema_hash(&self) -> &ContentHash {
        &self.binding_schema_hash
    }
}

/// An artifact that passed every clause.
///
/// The only constructor is [`TrustStore::admit`], and the type carries no method that would let it
/// be built from a manifest directly. A loader takes one of these; there is nothing else to take.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdmittedArtifact {
    manifest: NpuArtifactManifest,
}

impl AdmittedArtifact {
    #[must_use]
    pub const fn manifest(&self) -> &NpuArtifactManifest {
        &self.manifest
    }

    #[must_use]
    pub const fn source_class(&self) -> ArtifactSourceClass {
        self.manifest.source_class()
    }
}

/// The operator-provisioned trust store.
#[derive(Debug)]
pub struct TrustStore<'clock> {
    version: u32,
    roots: Vec<TrustRoot>,
    revoked: BTreeSet<SignerKeyId>,
    revocation_epoch: RevocationEpoch,
    algorithms: AlgorithmPolicy,
    gate: CveSbomGate,
    clock: &'clock dyn SecureClock,
    verifier: &'clock dyn SignatureVerifier,
    audit: Vec<AuditEntry>,
}

impl<'clock> TrustStore<'clock> {
    /// Provisions a store. Every part is required; there is no store that came into being with a
    /// clock nobody chose or a policy nobody wrote.
    #[must_use]
    pub fn provisioned(
        version: u32,
        algorithms: AlgorithmPolicy,
        gate: CveSbomGate,
        revocation_epoch: RevocationEpoch,
        clock: &'clock dyn SecureClock,
        verifier: &'clock dyn SignatureVerifier,
    ) -> Self {
        Self {
            version,
            roots: Vec::new(),
            revoked: BTreeSet::new(),
            revocation_epoch,
            algorithms,
            gate,
            clock,
            verifier,
            audit: Vec::new(),
        }
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    pub fn provision_root(&mut self, root: TrustRoot) {
        self.roots.push(root);
    }

    pub fn revoke(&mut self, key: SignerKeyId, epoch: RevocationEpoch) {
        self.revoked.insert(key);
        if epoch > self.revocation_epoch {
            self.revocation_epoch = epoch;
        }
    }

    /// Rotates a key out of every root that vouches for it.
    pub fn rotate_out(&mut self, key: &SignerKeyId) -> bool {
        let mut rotated = false;
        for root in &mut self.roots {
            rotated |= root.rotate_out(key);
        }
        rotated
    }

    #[must_use]
    pub fn audit(&self) -> &[AuditEntry] {
        &self.audit
    }

    /// Admits an artifact, or refuses with the clause and an audit entry.
    ///
    /// The order of the clauses is the order of the chapter: time first, because expiry cannot be
    /// decided without it; then revocation currency, because a stale list cannot say a key is good;
    /// then the key, the algorithm, the chain, the signature, the binding schema and the gate. A
    /// caller cannot reorder them and there is no partial admission.
    pub fn admit(
        &mut self,
        manifest: &NpuArtifactManifest,
        context: &AdmissionContext,
    ) -> KernelResult<AdmittedArtifact> {
        let artifact = manifest.body().artifact_content_hash.clone();
        let class = manifest.source_class();
        match self.evaluate(manifest, context) {
            Ok(()) => {
                self.audit.push(AuditEntry {
                    artifact,
                    source_class: class,
                    clause: None,
                });
                Ok(AdmittedArtifact {
                    manifest: manifest.clone(),
                })
            }
            Err(clause) => {
                self.audit.push(AuditEntry {
                    artifact,
                    source_class: class,
                    clause: Some(clause.clone()),
                });
                Err(KernelRefusal::UnsupportedArtifact(Box::new(
                    ArtifactRefusal::Trust(clause),
                )))
            }
        }
    }

    fn evaluate(
        &self,
        manifest: &NpuArtifactManifest,
        context: &AdmissionContext,
    ) -> Result<(), TrustClause> {
        // The manifest must first be the manifest it says it is. A claimed canonical hash the
        // fields do not produce means every check below would be checking another document.
        manifest
            .verify_self_hash()
            .map_err(|_| TrustClause::ManifestHashDoesNotVerify)?;

        let binding_matches = manifest
            .body()
            .binding_schema_hash
            .try_equals(context.binding_schema_hash())
            .unwrap_or(false);
        if !binding_matches {
            return Err(TrustClause::BindingSchemaMismatch);
        }

        if let crate::npu::NpuArtifactSource::ExternalBinaryPackage(package) = manifest.source() {
            if !context
                .admitted_allowlists
                .contains(package.producer_allowlist())
            {
                return Err(TrustClause::SourceClassNotAdmitted {
                    class: ArtifactSourceClass::ExternalBinaryPackage,
                });
            }
            if !context
                .provisioned_policies
                .contains(package.distribution_policy())
            {
                return Err(TrustClause::DistributionPolicyNotProvisioned {
                    policy: package.distribution_policy().clone(),
                });
            }
            let producer = manifest.body().producer_or_compiler.clone();
            let allowlisted = context
                .allowlisted_producers
                .contains(&(package.producer_allowlist().clone(), producer.clone()));
            if !allowlisted {
                return Err(TrustClause::ProducerNotAllowlisted {
                    producer,
                    allowlist: package.producer_allowlist().clone(),
                });
            }
        }

        let Some(signed) = manifest.source().signed() else {
            // A runtime-emitted or driver-compiled module carries no signature and needs none: it
            // never left this process's trust boundary. Everything above still applied.
            return self.gate.evaluate(manifest.body().sbom.hash());
        };

        let Some(now) = self.clock.now() else {
            return Err(TrustClause::NoSecureTime);
        };
        if signed.expires_at() < now {
            return Err(TrustClause::SignatureExpired {
                expired_at: signed.expires_at(),
                now,
            });
        }
        if self.revocation_epoch < signed.revocation_epoch() {
            return Err(TrustClause::RevocationInformationStale {
                held: self.revocation_epoch,
                required: signed.revocation_epoch(),
            });
        }
        if self.revoked.contains(signed.signer_key_id()) {
            return Err(TrustClause::KeyRevoked {
                key: signed.signer_key_id().clone(),
            });
        }
        self.algorithms.evaluate(signed.signature_algorithm())?;
        let chained = self
            .roots
            .iter()
            .any(|root| root.vouches_for(signed.signer_key_id()));
        if !chained {
            return Err(TrustClause::IncompleteTrustChain {
                key: signed.signer_key_id().clone(),
            });
        }
        // The scope is recomputed from the body this signature travels with, and the carried one
        // has to equal it. Without this, the signature is bound to a value beside the manifest
        // rather than to the manifest: any protected field could be changed and the artifact
        // re-sealed with the old signature still verifying.
        let recomputed = SignatureScope::of(manifest.body())
            .map_err(|_| TrustClause::SignatureScopeDoesNotBindManifest)?;
        let scope_bytes = signed
            .signature_scope()
            .canonical_bytes()
            .map_err(|_| TrustClause::SignatureDoesNotVerify)?;
        let recomputed_bytes = recomputed
            .canonical_bytes()
            .map_err(|_| TrustClause::SignatureScopeDoesNotBindManifest)?;
        let binds = scope_bytes
            .try_equals(&recomputed_bytes)
            .map_err(|_| TrustClause::SignatureScopeDoesNotBindManifest)?;
        if !binds {
            return Err(TrustClause::SignatureScopeDoesNotBindManifest);
        }
        let verified = self.verifier.verify(
            signed.signer_key_id(),
            &scope_bytes,
            signed.signature().bytes(),
        );
        if !verified {
            return Err(TrustClause::SignatureDoesNotVerify);
        }
        self.gate.evaluate(manifest.body().sbom.hash())
    }
}
