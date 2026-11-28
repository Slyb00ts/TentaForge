// =============================================================================
// File: envelope.rs
// Description: The signed envelope a production bundle is activated from, and the verification that
//              compares fields after the lookup instead of trusting a digest.
// Example: envelope.verify(&policy, &verifier)?
// =============================================================================

//! > The envelope stores the self `body_hash`, signatures and proofs next to the canonical body;
//! > verification re-hashes the body in its domain, checks the schema version and compares all
//! > fields after lookup; it does not trust the digest alone.
//!
//! Three separate refusals come out of that sentence and each has its own test.
//!
//! **Rehash.** [`SignedModelBundleEnvelope::verify`] recomputes the body's hash and compares it,
//! domain and all, against the stored `body_hash`. An envelope carrying somebody else's digest
//! beside its own body does not pass.
//!
//! **Schema version.** The version is inside the body, so which canonicalisation applies is signed.
//! A body written under a schema this build does not implement is refused rather than read under
//! the nearest one.
//!
//! **Fields after the lookup.** [`SignedModelBundleEnvelope::verify_as`] takes the identity the
//! caller *asked* for. A content-addressed store that answers with a different, perfectly
//! self-consistent, correctly signed bundle is caught here — by comparing `id` and `version`, not
//! by comparing digests, because the digests all agree with themselves.
//!
//! ## What signs, and what does not
//!
//! The signature vocabulary is `tenta-kernels`': [`ArtifactSignature`], [`SignatureAlgorithm`],
//! [`SignerKeyId`] and the [`SignatureVerifier`] trait. This crate does not declare a second
//! signature type and does not carry a verifier — the verifier is passed in, and the policy is
//! passed in. Chapter 19 puts the trust store, key rotation and revocation outside this card, and
//! the loader consuming a policy rather than owning one is what that looks like in the types.

use crate::canonical::CanonicalBody;
use crate::compatibility::BundleFingerprint;
use crate::error::{ModelRuntimeRefusal, ModelRuntimeResult, SignaturePolicyDefect};
use crate::manifest::{ModelBundleManifest, ModelBundleVersion};
use crate::role::BundleSchemaVersion;
use std::collections::{BTreeMap, BTreeSet};
use tenta_core_types::{AddressedBody, ContentHash, SchemaId, SecureTimestamp};
use tenta_kernels::{ArtifactSignature, SignatureAlgorithm, SignatureVerifier, SignerKeyId};
use tenta_plan::ModelBundleId;
use tenta_security::CanonicalWriter;

/// One signature over a bundle body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BundleSignature {
    key: SignerKeyId,
    algorithm: SignatureAlgorithm,
    signature: ArtifactSignature,
}

impl BundleSignature {
    #[must_use]
    pub const fn new(
        key: SignerKeyId,
        algorithm: SignatureAlgorithm,
        signature: ArtifactSignature,
    ) -> Self {
        Self {
            key,
            algorithm,
            signature,
        }
    }

    #[must_use]
    pub const fn key(&self) -> &SignerKeyId {
        &self.key
    }

    #[must_use]
    pub const fn algorithm(&self) -> &SignatureAlgorithm {
        &self.algorithm
    }

    #[must_use]
    pub const fn signature(&self) -> &ArtifactSignature {
        &self.signature
    }
}

/// A certificate the envelope carries for one signing key.
///
/// It says which key vouches for which, and until when. This crate does not resolve a chain against
/// a live trust store — that is outside this card — but it does insist that every signing key it
/// admits reaches a root the policy names, because a chain nobody walks is a chain nobody checked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignerCertificateRef {
    subject: SignerKeyId,
    issuer: SignerKeyId,
    algorithm: SignatureAlgorithm,
    not_after: SecureTimestamp,
}

impl SignerCertificateRef {
    #[must_use]
    pub const fn new(
        subject: SignerKeyId,
        issuer: SignerKeyId,
        algorithm: SignatureAlgorithm,
        not_after: SecureTimestamp,
    ) -> Self {
        Self {
            subject,
            issuer,
            algorithm,
            not_after,
        }
    }

    #[must_use]
    pub const fn subject(&self) -> &SignerKeyId {
        &self.subject
    }

    #[must_use]
    pub const fn issuer(&self) -> &SignerKeyId {
        &self.issuer
    }

    #[must_use]
    pub const fn algorithm(&self) -> &SignatureAlgorithm {
        &self.algorithm
    }

    #[must_use]
    pub const fn not_after(&self) -> SecureTimestamp {
        self.not_after
    }
}

/// What a bundle signature actually covers.
///
/// Derived from the manifest, never declared beside one. It binds the body hash to the bundle's
/// identity, its version and its schema version, so a signature taken over one bundle's body cannot
/// travel with another envelope that happens to quote the same digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BundleSignatureScope(ContentHash);

impl BundleSignatureScope {
    /// The scope of a manifest.
    pub fn of(manifest: &ModelBundleManifest) -> ModelRuntimeResult<Self> {
        let domain =
            SchemaId::new("model-bundle-signature-scope", 1).map_err(ModelRuntimeRefusal::Core)?;
        let body_hash = manifest.canonical_hash()?;
        let mut writer = CanonicalWriter::new();
        writer.digest(&body_hash);
        writer.text(manifest.id.as_str());
        writer.u64(manifest.version.get());
        writer.u32(manifest.schema_version.number());
        Ok(Self(
            writer.hash(domain).map_err(ModelRuntimeRefusal::Security)?,
        ))
    }

    /// The bytes a verifier checks a signature against.
    #[must_use]
    pub const fn hash(&self) -> &ContentHash {
        &self.0
    }
}

/// The policy the loader consumes.
///
/// Every field is required, and there is no `Default`: a policy that came into being with nobody's
/// keys in it and a strength floor of zero would admit anything, which is the opposite of what a
/// policy is for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BundleSignaturePolicy {
    minimum_signatures: usize,
    admitted_keys: BTreeSet<SignerKeyId>,
    roots: BTreeSet<SignerKeyId>,
    minimum_strength_bits: u32,
    now: SecureTimestamp,
}

impl BundleSignaturePolicy {
    /// Provisions a policy, refusing one that would admit an unsigned bundle.
    pub fn provisioned(
        minimum_signatures: usize,
        admitted_keys: BTreeSet<SignerKeyId>,
        roots: BTreeSet<SignerKeyId>,
        minimum_strength_bits: u32,
        now: SecureTimestamp,
    ) -> ModelRuntimeResult<Self> {
        if minimum_signatures == 0 || admitted_keys.is_empty() || roots.is_empty() {
            return Err(ModelRuntimeRefusal::SignaturePolicyUnsatisfied {
                reason: SignaturePolicyDefect::TooFewSignatures {
                    required: 1,
                    found: minimum_signatures,
                },
            });
        }
        Ok(Self {
            minimum_signatures,
            admitted_keys,
            roots,
            minimum_strength_bits,
            now,
        })
    }

    #[must_use]
    pub const fn minimum_signatures(&self) -> usize {
        self.minimum_signatures
    }

    #[must_use]
    pub const fn minimum_strength_bits(&self) -> u32 {
        self.minimum_strength_bits
    }

    #[must_use]
    pub const fn now(&self) -> SecureTimestamp {
        self.now
    }
}

/// What a verified envelope is known to be.
///
/// It has no public constructor. The only way to hold one is
/// [`SignedModelBundleEnvelope::verify`], which is what makes "activation of a production bundle
/// accepts only a verified `SignedModelBundleEnvelope`" a property of the types rather
/// than a rule in a comment.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifiedBundleBody {
    body_hash: ContentHash,
    fingerprint: BundleFingerprint,
    admitted_signatures: usize,
}

impl VerifiedBundleBody {
    #[must_use]
    pub const fn body_hash(&self) -> &ContentHash {
        &self.body_hash
    }

    #[must_use]
    pub const fn fingerprint(&self) -> &BundleFingerprint {
        &self.fingerprint
    }

    #[must_use]
    pub const fn admitted_signatures(&self) -> usize {
        self.admitted_signatures
    }
}

/// The signed envelope of chapter 19.
#[derive(Clone, Debug, PartialEq)]
pub struct SignedModelBundleEnvelope {
    body: CanonicalBody<ModelBundleManifest>,
    body_hash: ContentHash,
    signatures: Vec<BundleSignature>,
    certificate_chain: Vec<SignerCertificateRef>,
}

impl SignedModelBundleEnvelope {
    /// Seals an envelope around a body, computing the body hash rather than taking it.
    ///
    /// A caller cannot declare the digest of the body it is enclosing. That removes the class of
    /// mistake where a hash is copied from a neighbouring envelope; what remains — a hash swapped
    /// afterwards, which [`Self::with_body_hash`] makes expressible for tests — is what
    /// verification catches.
    pub fn sealed(
        manifest: ModelBundleManifest,
        signatures: Vec<BundleSignature>,
        certificate_chain: Vec<SignerCertificateRef>,
    ) -> ModelRuntimeResult<Self> {
        let body_hash = manifest.canonical_hash()?;
        Ok(Self {
            body: CanonicalBody::of(manifest),
            body_hash,
            signatures,
            certificate_chain,
        })
    }

    /// The same envelope with a different stored `body_hash`.
    ///
    /// This exists so the refusal can be tested with the thing it is defending against: an envelope
    /// whose declared digest belongs to another body. It is not a repair — the result does not
    /// verify — and it is named so nobody reaches for it expecting one.
    #[must_use]
    pub fn with_body_hash(&self, body_hash: ContentHash) -> Self {
        let mut next = self.clone();
        next.body_hash = body_hash;
        next
    }

    #[must_use]
    pub const fn manifest(&self) -> &ModelBundleManifest {
        self.body.body()
    }

    #[must_use]
    pub const fn body(&self) -> &CanonicalBody<ModelBundleManifest> {
        &self.body
    }

    /// The digest the envelope carries beside the body. Not evidence on its own.
    #[must_use]
    pub const fn body_hash(&self) -> &ContentHash {
        &self.body_hash
    }

    #[must_use]
    pub fn signatures(&self) -> &[BundleSignature] {
        &self.signatures
    }

    #[must_use]
    pub fn certificate_chain(&self) -> &[SignerCertificateRef] {
        &self.certificate_chain
    }

    /// Verifies the envelope: rehash, schema version, every signature, then the policy.
    pub fn verify(
        &self,
        policy: &BundleSignaturePolicy,
        verifier: &dyn SignatureVerifier,
    ) -> ModelRuntimeResult<VerifiedBundleBody> {
        let manifest = self.body.body();

        // The schema version first, because it decides which canonicalisation the rehash is under.
        // `BundleSchemaVersion` is already a checked type, so what is left is that this build
        // implements the version the body claims and that the hash domain matches it.
        let claimed = BundleSchemaVersion::from_number(manifest.schema_version.number())?;
        if claimed != BundleSchemaVersion::CURRENT {
            return Err(ModelRuntimeRefusal::BundleSchemaVersionMismatch {
                expected: BundleSchemaVersion::CURRENT.number(),
                found: claimed.number(),
            });
        }
        if self.body_hash.domain().version() != ModelBundleManifest::DOMAIN_VERSION
            || self.body_hash.domain().name() != ModelBundleManifest::DOMAIN
        {
            return Err(ModelRuntimeRefusal::BundleSchemaVersionMismatch {
                expected: ModelBundleManifest::DOMAIN_VERSION,
                found: self.body_hash.domain().version(),
            });
        }

        // Rehash. `try_equals` refuses across domains, so a digest taken over another kind of body
        // is a finding rather than a quiet inequality.
        let recomputed = manifest.canonical_hash()?;
        if !recomputed
            .try_equals(&self.body_hash)
            .map_err(ModelRuntimeRefusal::Core)?
        {
            return Err(ModelRuntimeRefusal::BodyHashMismatch);
        }

        if self.signatures.is_empty() {
            return Err(ModelRuntimeRefusal::UnsignedEnvelope);
        }

        let scope = BundleSignatureScope::of(manifest)?;
        let certificates: BTreeMap<&SignerKeyId, &SignerCertificateRef> = self
            .certificate_chain
            .iter()
            .map(|certificate| (certificate.subject(), certificate))
            .collect();

        let mut admitted: BTreeSet<&SignerKeyId> = BTreeSet::new();
        for signature in &self.signatures {
            if !policy.admitted_keys.contains(signature.key()) {
                return Err(ModelRuntimeRefusal::SignaturePolicyUnsatisfied {
                    reason: SignaturePolicyDefect::KeyNotAdmitted {
                        key: signature.key().to_string(),
                    },
                });
            }
            if signature.algorithm().strength_bits() < policy.minimum_strength_bits {
                return Err(ModelRuntimeRefusal::SignaturePolicyUnsatisfied {
                    reason: SignaturePolicyDefect::AlgorithmTooWeak {
                        floor_bits: policy.minimum_strength_bits,
                        offered_bits: signature.algorithm().strength_bits(),
                    },
                });
            }
            let certificate = certificates.get(signature.key()).ok_or_else(|| {
                ModelRuntimeRefusal::SignaturePolicyUnsatisfied {
                    reason: SignaturePolicyDefect::ChainDoesNotReachRoot {
                        key: signature.key().to_string(),
                    },
                }
            })?;
            if !policy.roots.contains(certificate.issuer()) {
                return Err(ModelRuntimeRefusal::SignaturePolicyUnsatisfied {
                    reason: SignaturePolicyDefect::ChainDoesNotReachRoot {
                        key: signature.key().to_string(),
                    },
                });
            }
            if policy.now.is_at_or_after(certificate.not_after()) {
                return Err(ModelRuntimeRefusal::SignaturePolicyUnsatisfied {
                    reason: SignaturePolicyDefect::ChainDoesNotReachRoot {
                        key: signature.key().to_string(),
                    },
                });
            }
            if certificate.algorithm() != signature.algorithm() {
                return Err(ModelRuntimeRefusal::SignaturePolicyUnsatisfied {
                    reason: SignaturePolicyDefect::AlgorithmTooWeak {
                        floor_bits: policy.minimum_strength_bits,
                        offered_bits: signature.algorithm().strength_bits(),
                    },
                });
            }
            if !verifier.verify(signature.key(), scope.hash(), signature.signature().bytes()) {
                return Err(ModelRuntimeRefusal::SignatureDoesNotVerify {
                    key: signature.key().to_string(),
                });
            }
            admitted.insert(signature.key());
        }

        if admitted.len() < policy.minimum_signatures {
            return Err(ModelRuntimeRefusal::SignaturePolicyUnsatisfied {
                reason: SignaturePolicyDefect::TooFewSignatures {
                    required: policy.minimum_signatures,
                    found: admitted.len(),
                },
            });
        }

        Ok(VerifiedBundleBody {
            body_hash: recomputed,
            fingerprint: manifest.fingerprint()?,
            admitted_signatures: admitted.len(),
        })
    }

    /// Verifies an envelope a lookup answered with, against the identity that was asked for.
    ///
    /// This is the half of the contract a digest cannot carry. Everything in [`Self::verify`] is
    /// self-consistency: the body hashes to its own digest and the signatures are over that. A
    /// store that answered a request for one bundle with another bundle's envelope passes all of
    /// it. What catches the substitution is comparing the fields that were asked for.
    pub fn verify_as(
        &self,
        expected_id: &ModelBundleId,
        expected_version: ModelBundleVersion,
        policy: &BundleSignaturePolicy,
        verifier: &dyn SignatureVerifier,
    ) -> ModelRuntimeResult<VerifiedBundleBody> {
        let verified = self.verify(policy, verifier)?;
        let manifest = self.body.body();
        if &manifest.id != expected_id {
            return Err(ModelRuntimeRefusal::SubstitutedBody { field: "id" });
        }
        if manifest.version != expected_version {
            return Err(ModelRuntimeRefusal::SubstitutedBody { field: "version" });
        }
        Ok(verified)
    }
}
