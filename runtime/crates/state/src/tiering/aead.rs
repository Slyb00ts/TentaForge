// =============================================================================
// File: aead.rs
// Description: The envelope, the associated data it binds, the nonce registry that survives a
//              restart, and the key lifecycle that makes crypto-erase mean something.
// Example: envelope.open(&cipher, &aad, ciphertext)?
// =============================================================================

//! Chapter 33's requirement, in the shape chapter 17.4 needs it: an object set is decrypted only
//! after **every** field of its associated data has been checked, and a mismatch anywhere refuses
//! the whole set before a byte of plaintext exists.
//!
//! ## What this file is and is not
//!
//! It is not a cipher. [`StateAeadCipher`] is a trait an operator's verified AEAD implementation
//! fills — the same shape `TF-P02-010` uses for signature verification — and the one implementation
//! shipped here lives behind the `fixture` feature, is a keyed digest rather than an AEAD, and says
//! so in its own documentation. What this file owns is the part a runtime must own and must not get
//! wrong: the canonical associated data, the nonce registry, the key lifecycle and the erase.
//!
//! Adding a real AEAD crate to the workspace is a supply-chain decision, and it is the operator's:
//! the trait is what lets them make it without this crate changing.
//!
//! ## The associated data
//!
//! Thirteen fields, and the list, the struct and the encoder come from one macro invocation. A
//! field added to the list is bound, encoded and covered by the mutation table because there is
//! nowhere else to add it — the same arrangement the transition's admission hash uses, for the same
//! reason. The count is written here and in the card, and both were left at twelve when round 2
//! added `aead_algorithm`; the number that decides anything is `StateAeadAad::FIELDS.len()`, which
//! the mutation table is generated from.

use crate::canonical::CanonicalWriter;
use crate::encoding::instance::StateEncodingInstanceId;
use crate::encoding::lineage::NumericalLineageRoot;
use crate::error::{StateRefusal, StateResult};
use crate::identity::{SecurityScopeId, StateId, StateRange};
use crate::tiering::exclusion::{ExclusionBoundary, ExclusiveNameMedium, GenerationJournal};
use std::collections::BTreeMap;
use std::fmt;
use tenta_core_types::{ContentHash, StateVersion, TenantId};
use tenta_memory::LogicalStateBlockId;

/// The identity of a data-encryption key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KeyId(u64);

impl KeyId {
    /// A key identity, refusing zero.
    ///
    /// The refusal names the identity, not a name charset. It used to answer
    /// `MalformedSemanticName`, which everywhere else in this crate means a profile or schema name
    /// with an illegal character — so a caller matching on it could not tell a bad name from a
    /// zero key.
    pub fn new(raw: u64) -> StateResult<Self> {
        if raw == 0 {
            return Err(StateRefusal::ZeroIdentity { subject: "KeyId" });
        }
        Ok(Self(raw))
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for KeyId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "key:{}", self.0)
    }
}

/// Which version of a key. A rotation makes a new version, never a new body under one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KeyVersion(pub u32);

/// One nonce. Never reused for a `(key, version)` pair — see [`NonceRegistry`].
///
/// The field is private and there is no public constructor. A nonce is a value this crate hands
/// out and reads back off a medium; it is not a value a caller picks, and a `pub u64` made picking
/// one the shortest path to the failure this module exists to prevent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Nonce(u64);

impl Nonce {
    /// A nonce read back off a medium — a stored envelope, the journal — inside this crate.
    ///
    /// `pub(crate)` on purpose. The reading direction has to be able to name a nonce that was
    /// already used; the writing direction must not, and [`IssuedNonce`] is what separates them.
    #[must_use]
    pub(crate) const fn from_raw(value: u64) -> Self {
        Self(value)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// A nonce the registry issued, and the only thing [`StateAeadCipher::seal`] accepts.
///
/// This is the type that makes the card's claim true rather than advisory. A reused
/// `(key, key_version, nonce)` triple cannot be handed to a seal, because:
///
/// - the field is private and nothing outside this module constructs one. The two registries are
///   the only producers, and both go through the crash-safe journal first;
/// - it is neither `Clone` nor `Copy`, and [`StateAeadCipher::seal`] takes it **by value**. One
///   issue is therefore one seal: a caller that wants to seal twice has to ask the registry twice,
///   and the registry never answers with the same value twice for one `(key, version)`.
///
/// [`Nonce`] itself is still readable — an envelope stored beside a ciphertext carries the nonce it
/// was sealed under, and opening it needs that value. Reading a used nonce is not reusing it.
#[derive(Debug, PartialEq, Eq)]
pub struct IssuedNonce(Nonce);

impl IssuedNonce {
    /// The value, for the envelope that has to record which nonce sealed it and for the cipher
    /// that has to feed it to the primitive.
    #[must_use]
    pub const fn nonce(&self) -> Nonce {
        self.0
    }
}

/// A value one of whose fields can be changed, so a mutation table can be generated from the field
/// list rather than written beside it.
/// Which AEAD primitive an envelope was sealed under.
///
/// Chapter 33 puts the algorithm in the envelope, and the reason is not bookkeeping: an envelope
/// that does not say what sealed it can be handed to a different primitive, and a primitive that
/// happens to accept the tag would hand back plaintext nobody authenticated. It is fail-closed —
/// no `Default`, no empty name, no zero version — and it is bound into the associated data, so it
/// cannot be edited beside the ciphertext either.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AeadAlgorithmId {
    name: String,
    version: u32,
}

impl AeadAlgorithmId {
    /// An algorithm identity, refusing an empty name and a zero version.
    pub fn new(name: &str, version: u32) -> StateResult<Self> {
        if name.is_empty() {
            return Err(StateRefusal::ZeroIdentity {
                subject: "AeadAlgorithmId name",
            });
        }
        if version == 0 {
            return Err(StateRefusal::ZeroIdentity {
                subject: "AeadAlgorithmId version",
            });
        }
        Ok(Self {
            name: name.to_owned(),
            version,
        })
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }
}

impl fmt::Display for AeadAlgorithmId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}:{}", self.name, self.version)
    }
}

pub(crate) trait Perturb {
    fn perturbed(&self) -> Self;
}

impl Perturb for AeadAlgorithmId {
    fn perturbed(&self) -> Self {
        Self::new(&self.name, self.version.wrapping_add(1)).unwrap_or_else(|_| self.clone())
    }
}

impl Perturb for u64 {
    fn perturbed(&self) -> Self {
        self.wrapping_add(1)
    }
}

impl Perturb for u32 {
    fn perturbed(&self) -> Self {
        self.wrapping_add(1)
    }
}

impl Perturb for TenantId {
    fn perturbed(&self) -> Self {
        TenantId::new(self.get().wrapping_add(1)).unwrap_or(*self)
    }
}

impl Perturb for SecurityScopeId {
    fn perturbed(&self) -> Self {
        SecurityScopeId::new(self.get().wrapping_add(1)).unwrap_or(*self)
    }
}

impl Perturb for StateId {
    fn perturbed(&self) -> Self {
        StateId::new(self.get().wrapping_add(1)).unwrap_or(*self)
    }
}

impl Perturb for LogicalStateBlockId {
    fn perturbed(&self) -> Self {
        LogicalStateBlockId::new(self.get().wrapping_add(1)).unwrap_or(*self)
    }
}

impl Perturb for StateRange {
    fn perturbed(&self) -> Self {
        StateRange::of(self.start(), self.end().wrapping_add(1)).unwrap_or(*self)
    }
}

impl Perturb for StateVersion {
    fn perturbed(&self) -> Self {
        StateVersion::from_raw(self.get().wrapping_add(1))
    }
}

impl Perturb for KeyId {
    fn perturbed(&self) -> Self {
        KeyId::new(self.get().wrapping_add(1)).unwrap_or(*self)
    }
}

impl Perturb for KeyVersion {
    fn perturbed(&self) -> Self {
        Self(self.0.wrapping_add(1))
    }
}

impl Perturb for ContentHash {
    fn perturbed(&self) -> Self {
        let mut digest = *self.digest();
        if let Some(first) = digest.first_mut() {
            *first = first.wrapping_add(1);
        }
        ContentHash::new(self.domain().clone(), digest)
    }
}

impl Perturb for StateEncodingInstanceId {
    fn perturbed(&self) -> Self {
        // The identity is a hash; perturbing it means perturbing that hash, which is what a
        // manifest naming a different instance would produce.
        StateEncodingInstanceId::from_hash(self.hash().perturbed())
    }
}

impl Perturb for NumericalLineageRoot {
    fn perturbed(&self) -> Self {
        NumericalLineageRoot::from_hash(self.hash().perturbed())
    }
}

/// Declares the associated data: the struct, the field list, the encoder and the mutation table's
/// generator, from one list.
macro_rules! aad {
    ($($field:ident : $type:ty => $encode:ident),* $(,)?) => {
        /// What an object set's ciphertext is bound to.
        ///
        /// Every field is authenticated. A ciphertext produced for one tenant, one block, one range
        /// and one key version cannot be opened as another's, and the refusal happens before any
        /// plaintext exists — which is the difference between a bug and a cross-tenant read.
        #[derive(Clone, Debug, PartialEq, Eq)]
        pub struct StateAeadAad {
            $($field: $type,)*
        }

        impl StateAeadAad {
            /// Every field this data binds, in encoding order.
            pub const FIELDS: &'static [&'static str] = &[$(stringify!($field)),*];

            /// Builds the associated data. Every field is required; there is no builder that can
            /// leave one unset.
            #[allow(clippy::too_many_arguments)]
            #[must_use]
            pub const fn new($($field: $type,)*) -> Self {
                Self { $($field,)* }
            }

            $(
                #[must_use]
                pub const fn $field(&self) -> &$type {
                    &self.$field
                }
            )*

            /// The canonical encoding: every field, in order, tagged and length-prefixed.
            pub fn encode(&self) -> StateResult<ContentHash> {
                let mut writer = CanonicalWriter::new();
                writer.text("state-aead-aad");
                $(aad!(@put writer, self.$field, $encode);)*
                writer.hash(crate::canonical::schema("state-aead-aad", 1)?)
            }

            /// The same data with one named field changed.
            ///
            /// This is what makes the mutation table *generated*: the test walks [`Self::FIELDS`]
            /// and asks for each one. A field added to the macro's list appears in `FIELDS`, gets a
            /// mutation arm here, and is therefore covered — and a field whose type has no
            /// [`Perturb`] implementation does not compile.
            pub fn mutate(&self, field: &str) -> StateResult<Self> {
                let mut mutated = self.clone();
                match field {
                    $(stringify!($field) => {
                        mutated.$field = Perturb::perturbed(&self.$field);
                    })*
                    _ => {
                        return Err(StateRefusal::UnknownAadField {
                            field: field.to_owned(),
                        })
                    }
                }
                Ok(mutated)
            }
        }
    };
    (@put $writer:ident, $value:expr, id) => { $writer.u64($value.get()) };
    (@put $writer:ident, $value:expr, number) => { $writer.u64($value) };
    (@put $writer:ident, $value:expr, small) => { $writer.u32($value.0) };
    (@put $writer:ident, $value:expr, digest) => { $writer.digest(&$value) };
    (@put $writer:ident, $value:expr, hashed) => { $writer.digest($value.hash()) };
    (@put $writer:ident, $value:expr, range) => {{
        $writer.u64($value.start());
        $writer.u64($value.end());
    }};
    (@put $writer:ident, $value:expr, number_version) => { $writer.u64($value.get()) };
    (@put $writer:ident, $value:expr, small_plain) => { $writer.u32($value) };
    (@put $writer:ident, $value:expr, algorithm) => {{
        $writer.text($value.name());
        $writer.u32($value.version());
    }};
}

aad! {
    tenant: TenantId => id,
    security_scope: SecurityScopeId => id,
    state: StateId => id,
    block: LogicalStateBlockId => id,
    logical_range: StateRange => range,
    state_version: StateVersion => number_version,
    encoding_instance: StateEncodingInstanceId => hashed,
    lineage_root: NumericalLineageRoot => hashed,
    state_schema_version: u32 => small_plain,
    key: KeyId => id,
    key_version: KeyVersion => small,
    plaintext_object_set_hash: ContentHash => digest,
    aead_algorithm: AeadAlgorithmId => algorithm,
}

/// The envelope stored beside a ciphertext.
///
/// It names the key, the version and the nonce, and carries the digest of the associated data it
/// was sealed under. The digest is not a substitute for the check — [`StateAeadEnvelope::open`]
/// recomputes it from the caller's own associated data — it is what lets a mismatch be *named*
/// rather than only detected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateAeadEnvelope {
    algorithm: AeadAlgorithmId,
    key: KeyId,
    key_version: KeyVersion,
    nonce: Nonce,
    aad_digest: ContentHash,
    tag: ContentHash,
}

impl StateAeadEnvelope {
    /// Rebuilds an envelope that was stored beside a ciphertext.
    ///
    /// This is the reading direction. The *writing* direction is [`Self::sealed`], which issues the
    /// nonce itself: an envelope constructor that took a bare `Nonce` let a caller invent one, and
    /// a `(key, key_version, nonce)` triple that has been used before is the failure that breaks an
    /// AEAD outright.
    /// It stays public and it is no longer a route to nonce reuse, because [`Nonce`] has no public
    /// constructor: the only nonce a caller outside this crate can hold is one it read off an
    /// envelope that already exists. Echoing a used nonce into an envelope and calling
    /// [`Self::open`] proves nothing about the plaintext — the tag and the associated data decide
    /// that — and sealing is the direction the reuse rule is about, which is why it goes through
    /// [`IssuedNonce`] instead.
    #[must_use]
    pub const fn new(
        algorithm: AeadAlgorithmId,
        key: KeyId,
        key_version: KeyVersion,
        nonce: Nonce,
        aad_digest: ContentHash,
        tag: ContentHash,
    ) -> Self {
        Self {
            algorithm,
            key,
            key_version,
            nonce,
            aad_digest,
            tag,
        }
    }

    /// Seals a plaintext, issuing the nonce through the registry that keeps them unique.
    ///
    /// The registry is a parameter rather than a suggestion: the nonce comes out of it, the journal
    /// record is written to the store *before* the nonce is used, and there is no way to reach this
    /// constructor with a nonce a caller chose. The associated data's `aead_algorithm` field is set
    /// from the cipher, so the ciphertext is bound to the primitive that produced it.
    ///
    /// ## Why the key ring is a parameter
    ///
    /// Chapter 33: a new write uses an `Active` key and nothing else. [`KeyRing::admit_write`]
    /// encoded that and had no caller — this constructor, the only sealing entry point in the
    /// crate, took no ring and asked no question, so a key already decided to be retired sealed new
    /// object sets happily: the cipher keeps its material until [`StateAeadCipher::forget`] takes
    /// it away, and a state on the ring that nothing consults is a comment.
    ///
    /// The check is first, before the nonce is issued. A refusal that had already advanced the
    /// registry would spend a nonce per refused seal out of the space this module exists to keep
    /// exact, and it is fail-closed in both directions: a key the ring does not know is
    /// [`StateRefusal::UnknownKey`], not an absence of policy.
    ///
    /// ## Why every refusal is before [`PersistentNonceRegistry::issue`], and not only the ring's
    ///
    /// The sentence above was the rule and two refusals stood on the wrong side of it: `aad.encode`
    /// and the cipher's own `seal`. Both burned a nonce for a seal that never happened, and a burned
    /// nonce cannot be given back — the journal reaches the medium *before* the nonce is handed out,
    /// on purpose, and a registry that stepped backwards on a refusal would reissue a value and
    /// break the AEAD outright. So there is no undo for this mutation, which leaves exactly one
    /// repair: nothing that can refuse may stand behind the issue.
    ///
    /// What a burned nonce actually costs, since it is not confidentiality: an
    /// [`ExclusiveNameMedium`] install and a directory sync per refusal; a generation of the shared
    /// on-medium journal, so a concurrent holder of the same directory loses its compare-and-swap
    /// with [`StateRefusal::JournalGenerationRaceLost`] because of a seal that never happened; and a
    /// value out of the `(key, version)` space that [`StateRefusal::NonceSpaceExhausted`] guards. A
    /// caller retrying a seal that refuses for a standing reason — a cipher whose material is gone
    /// while the ring still calls the key `Active` is exactly that — spends one of each per attempt,
    /// without bound.
    ///
    /// `aad.encode` does not read the nonce, so it moved above the issue and its window is gone.
    /// The cipher's does read it, and it cannot move; what moved instead is the question, as
    /// [`StateAeadCipher::admit_seal`]. The residual is stated rather than implied: a cipher that
    /// admits a key and then refuses to seal under it still spends one nonce, and no caller of this
    /// function can prevent that.
    /// Eight arguments, and the lint is allowed rather than satisfied: the key ring is the eighth
    /// and it is the one that closes this hole. Folding the rest into a parameter struct would make
    /// it constructible with a field missing, which is precisely the shape that let sealing proceed
    /// without a key state for as long as it did.
    #[allow(clippy::too_many_arguments)]
    pub fn sealed<S: ExclusiveNameMedium>(
        cipher: &dyn StateAeadCipher,
        keys: &KeyRing,
        nonces: &mut PersistentNonceRegistry,
        store: &mut S,
        key: KeyId,
        key_version: KeyVersion,
        aad: &StateAeadAad,
        plaintext: &[u8],
    ) -> StateResult<(Self, Vec<u8>)> {
        keys.admit_write(key, key_version)?;
        let algorithm = cipher.algorithm()?;
        if aad.aead_algorithm != algorithm {
            return Err(StateRefusal::AeadAlgorithmMismatch {
                envelope: aad.aead_algorithm.to_string(),
                cipher: algorithm.to_string(),
            });
        }
        // Everything that can refuse without the nonce refuses here, above the issue: the encoding
        // of the associated data, which does not read the nonce, and the cipher's own admission,
        // which is the half of `seal` that does not either.
        let digest = aad.encode()?;
        cipher.admit_seal(key, key_version)?;
        let issued = nonces.issue(store, key, key_version)?;
        let nonce = issued.nonce();
        // `issued` is moved into the seal and is gone afterwards. `nonce` is the value the envelope
        // records so the envelope can be opened again; it is not a second permission to seal.
        let (ciphertext, tag) = cipher.seal(key, key_version, issued, &digest, plaintext)?;
        Ok((
            Self {
                algorithm,
                key,
                key_version,
                nonce,
                aad_digest: digest,
                tag,
            },
            ciphertext,
        ))
    }

    /// The primitive this envelope was sealed under.
    #[must_use]
    pub const fn algorithm(&self) -> &AeadAlgorithmId {
        &self.algorithm
    }

    /// The digest of the associated data this envelope was sealed under.
    ///
    /// It is not a substitute for the check — [`Self::open`] recomputes the digest from the
    /// caller's own associated data — it is what lets a stored envelope be rebuilt and what lets a
    /// test construct a deliberately wrong one.
    #[must_use]
    pub const fn aad_digest(&self) -> &ContentHash {
        &self.aad_digest
    }

    #[must_use]
    pub const fn key(&self) -> KeyId {
        self.key
    }

    #[must_use]
    pub const fn key_version(&self) -> KeyVersion {
        self.key_version
    }

    #[must_use]
    pub const fn nonce(&self) -> Nonce {
        self.nonce
    }

    #[must_use]
    pub const fn tag(&self) -> &ContentHash {
        &self.tag
    }

    /// Opens the envelope, or refuses before any plaintext exists.
    ///
    /// The order is the whole point. The key's lifecycle is checked, then the associated data is
    /// recomputed and compared, and only then is the cipher asked to authenticate. A cipher asked
    /// first would have to be trusted to check the associated data, and an implementation that got
    /// that wrong would hand back plaintext for another tenant's block.
    pub fn open(
        &self,
        cipher: &dyn StateAeadCipher,
        keys: &KeyRing,
        aad: &StateAeadAad,
        ciphertext: &[u8],
    ) -> StateResult<Vec<u8>> {
        keys.admit_read(self.key, self.key_version)?;
        // The primitive first: an envelope sealed under one AEAD handed to another is a refusal,
        // not something the tag is asked about.
        let algorithm = cipher.algorithm()?;
        if self.algorithm != algorithm {
            return Err(StateRefusal::AeadAlgorithmMismatch {
                envelope: self.algorithm.to_string(),
                cipher: algorithm.to_string(),
            });
        }
        let digest = aad.encode()?;
        if digest != self.aad_digest {
            return Err(StateRefusal::AeadAadMismatch);
        }
        cipher.open(
            self.key,
            self.key_version,
            self.nonce,
            &digest,
            ciphertext,
            &self.tag,
        )
    }
}

/// The AEAD an operator plugs in.
///
/// Two methods and no key material: the implementation holds the keys, and this crate holds the
/// identities. That split is deliberate — a runtime that could hand a key out is a runtime whose
/// crypto-erase means nothing.
pub trait StateAeadCipher: Send + Sync {
    /// Which primitive this is. An envelope carries it and an envelope from another one is refused.
    ///
    /// It is fallible because the identity is a checked value like every other identity in this
    /// crate: an implementation that cannot name itself must refuse rather than answer with
    /// something that would let an envelope open under the wrong primitive.
    fn algorithm(&self) -> StateResult<AeadAlgorithmId>;

    /// Whether this cipher can seal under a key at all, asked before any nonce is spent.
    ///
    /// The reason it exists is the one [`StateAeadEnvelope::sealed`] states at length: a nonce is
    /// issued by durably advancing a journal, that advance is deliberately not reversible, and a
    /// refusal behind it therefore spends a nonce, a journal generation and a directory sync on a
    /// seal that never happened. [`KeyRing::admit_write`] asks the *policy* whether a key may be
    /// written under; this asks the *implementation* whether it still holds what it would need,
    /// which is a different question with the same answer shape — a key ring saying `Active` about
    /// a key whose material a crypto-erase already took is precisely the case where the two differ.
    ///
    /// It is required rather than defaulted to `Ok(())`. A default would let an implementation
    /// inherit the old behaviour by saying nothing, and an unwritten method is exactly the failure
    /// mode this crate has now paid for in four separate places.
    ///
    /// An implementation that admits a key here must not then refuse [`Self::seal`] for the same
    /// reason. That residual is a contract, not a check: the runtime cannot see inside a cipher.
    fn admit_seal(&self, key: KeyId, version: KeyVersion) -> StateResult<()>;

    /// Seals a plaintext, answering with the tag.
    ///
    /// The nonce is an [`IssuedNonce`] and it is taken by value. That is the whole of the reuse
    /// rule as a type: an implementation cannot be handed a nonce a caller chose, and a caller
    /// cannot hand the same one to two seals, because there is no way to make a second copy of it.
    ///
    /// By the time this is called the nonce is already spent, so a refusal here is a nonce lost.
    /// [`Self::admit_seal`] is where an implementation says no.
    fn seal(
        &self,
        key: KeyId,
        version: KeyVersion,
        nonce: IssuedNonce,
        aad_digest: &ContentHash,
        plaintext: &[u8],
    ) -> StateResult<(Vec<u8>, ContentHash)>;

    /// Authenticates and decrypts, or refuses. It must not return plaintext on a bad tag.
    fn open(
        &self,
        key: KeyId,
        version: KeyVersion,
        nonce: Nonce,
        aad_digest: &ContentHash,
        ciphertext: &[u8],
        tag: &ContentHash,
    ) -> StateResult<Vec<u8>>;
}

/// Where a key is in its life.
///
/// Chapter 33's four states. `Active` is the only one a new write may use, `DecryptOnly` is what
/// recovery reads through, `Retiring` is a key on its way out that nothing new may touch, and
/// `Destroyed` is what makes an object set unreadable — permanently, because there is no transition
/// back.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum KeyState {
    Active,
    DecryptOnly,
    Retiring,
    Destroyed,
}

impl KeyState {
    pub const ALL: [Self; 4] = [
        Self::Active,
        Self::DecryptOnly,
        Self::Retiring,
        Self::Destroyed,
    ];

    /// Where this state sits in the lifecycle, and how it is written down.
    ///
    /// Declared rather than inferred. [`KeyRing::transition`] used to refuse a backward move with
    /// `to <= from` on the *derived* `Ord`, which is the order the variants happen to be written
    /// in — so reordering the enum silently redefined the lifecycle and nothing failed. The rank is
    /// also the byte the persistent ring stores, so the two uses cannot drift apart.
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Active => 0,
            Self::DecryptOnly => 1,
            Self::Retiring => 2,
            Self::Destroyed => 3,
        }
    }

    /// The state a rank names, refusing a rank this build does not know.
    pub fn from_rank(rank: u8) -> StateResult<Self> {
        Self::ALL
            .into_iter()
            .find(|state| state.rank() == rank)
            .ok_or(StateRefusal::UnknownVariant {
                subject: crate::error::VariantSubject::KeyState,
            })
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::DecryptOnly => "decrypt-only",
            Self::Retiring => "retiring",
            Self::Destroyed => "destroyed",
        }
    }

    /// Whether a new write may use a key in this state. One state says yes.
    #[must_use]
    pub const fn admits_write(self) -> bool {
        matches!(self, Self::Active)
    }

    /// Whether recovery may read through a key in this state.
    #[must_use]
    pub const fn admits_read(self) -> bool {
        matches!(self, Self::Active | Self::DecryptOnly | Self::Retiring)
    }
}

impl fmt::Display for KeyState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What still depends on a key, and therefore stops it being destroyed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeyHolds {
    pub leases: usize,
    pub checkpoints: usize,
    pub handoff_proofs: usize,
    pub retention_holds: usize,
}

impl KeyHolds {
    #[must_use]
    pub const fn none() -> Self {
        Self {
            leases: 0,
            checkpoints: 0,
            handoff_proofs: 0,
            retention_holds: 0,
        }
    }

    /// The first hold that is still outstanding, in the order a caller should clear them.
    #[must_use]
    pub const fn first_held(&self) -> Option<KeyHold> {
        if self.leases > 0 {
            return Some(KeyHold::Lease);
        }
        if self.checkpoints > 0 {
            return Some(KeyHold::Checkpoint);
        }
        if self.handoff_proofs > 0 {
            return Some(KeyHold::HandoffProof);
        }
        if self.retention_holds > 0 {
            return Some(KeyHold::Retention);
        }
        None
    }
}

/// One kind of hold on a key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum KeyHold {
    Lease,
    Checkpoint,
    HandoffProof,
    Retention,
}

/// The keys this runtime knows about, and what state each is in.
///
/// It holds no key material. Destroying a key here is the *audited decision* that the material and
/// every wrapped copy of it must go; the cipher implementation is what actually forgets it, and
/// [`StateAeadCipher::open`] then fails because the key is gone rather than because a flag says so.
#[derive(Clone, Debug, Default)]
pub struct KeyRing {
    keys: BTreeMap<(u64, u32), KeyState>,
    holds: BTreeMap<(u64, u32), KeyHolds>,
    audit: Vec<KeyAuditEntry>,
}

/// One audited change of a key's state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyAuditEntry {
    key: KeyId,
    version: KeyVersion,
    from: KeyState,
    to: KeyState,
}

impl KeyAuditEntry {
    #[must_use]
    pub const fn key(&self) -> KeyId {
        self.key
    }

    #[must_use]
    pub const fn version(&self) -> KeyVersion {
        self.version
    }

    #[must_use]
    pub const fn from(&self) -> KeyState {
        self.from
    }

    #[must_use]
    pub const fn to(&self) -> KeyState {
        self.to
    }
}

impl KeyRing {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Introduces a key, active.
    pub fn install(&mut self, key: KeyId, version: KeyVersion) -> StateResult<()> {
        if self.keys.contains_key(&(key.get(), version.0)) {
            return Err(StateRefusal::DuplicateKey { key, version });
        }
        self.keys.insert((key.get(), version.0), KeyState::Active);
        self.holds.insert((key.get(), version.0), KeyHolds::none());
        Ok(())
    }

    #[must_use]
    pub fn state(&self, key: KeyId, version: KeyVersion) -> Option<KeyState> {
        self.keys.get(&(key.get(), version.0)).copied()
    }

    /// Records a hold. A key with a hold cannot be destroyed.
    pub fn hold(&mut self, key: KeyId, version: KeyVersion, hold: KeyHold) -> StateResult<()> {
        let holds = self
            .holds
            .get_mut(&(key.get(), version.0))
            .ok_or(StateRefusal::UnknownKey { key, version })?;
        match hold {
            KeyHold::Lease => holds.leases += 1,
            KeyHold::Checkpoint => holds.checkpoints += 1,
            KeyHold::HandoffProof => holds.handoff_proofs += 1,
            KeyHold::Retention => holds.retention_holds += 1,
        }
        Ok(())
    }

    /// Releases a hold.
    pub fn release(&mut self, key: KeyId, version: KeyVersion, hold: KeyHold) -> StateResult<()> {
        let holds = self
            .holds
            .get_mut(&(key.get(), version.0))
            .ok_or(StateRefusal::UnknownKey { key, version })?;
        let counter = match hold {
            KeyHold::Lease => &mut holds.leases,
            KeyHold::Checkpoint => &mut holds.checkpoints,
            KeyHold::HandoffProof => &mut holds.handoff_proofs,
            KeyHold::Retention => &mut holds.retention_holds,
        };
        *counter = counter.saturating_sub(1);
        Ok(())
    }

    /// Refuses a write under a key that is not active.
    pub fn admit_write(&self, key: KeyId, version: KeyVersion) -> StateResult<()> {
        let state = self
            .state(key, version)
            .ok_or(StateRefusal::UnknownKey { key, version })?;
        if !state.admits_write() {
            return Err(StateRefusal::KeyStateForbids {
                key,
                version,
                state,
            });
        }
        Ok(())
    }

    /// Refuses a read under a destroyed key.
    pub fn admit_read(&self, key: KeyId, version: KeyVersion) -> StateResult<()> {
        let state = self
            .state(key, version)
            .ok_or(StateRefusal::UnknownKey { key, version })?;
        if !state.admits_read() {
            return Err(StateRefusal::KeyStateForbids {
                key,
                version,
                state,
            });
        }
        Ok(())
    }

    /// Moves a key along its lifecycle, refusing a move backwards.
    pub fn transition(&mut self, key: KeyId, version: KeyVersion, to: KeyState) -> StateResult<()> {
        let from = self
            .state(key, version)
            .ok_or(StateRefusal::UnknownKey { key, version })?;
        if to.rank() <= from.rank() {
            return Err(StateRefusal::KeyLifecycleOutOfOrder { from, to });
        }
        if to == KeyState::Destroyed
            && let Some(hold) = self
                .holds
                .get(&(key.get(), version.0))
                .and_then(KeyHolds::first_held)
        {
            return Err(StateRefusal::KeyStillHeld { key, hold });
        }
        self.keys.insert((key.get(), version.0), to);
        self.audit.push(KeyAuditEntry {
            key,
            version,
            from,
            to,
        });
        Ok(())
    }

    /// Destroys a key: the audited, atomic decision that every copy of the material must go.
    ///
    /// This is the only thing in this crate that makes data unreadable, and that is chapter 33's
    /// rule. A `discard` is an operational hint about free space; it is not this and there is no
    /// path from one to the other.
    pub fn crypto_erase(&mut self, key: KeyId, version: KeyVersion) -> StateResult<()> {
        self.transition(key, version, KeyState::Destroyed)
    }

    /// The audit trail of every state change.
    #[must_use]
    pub fn audit(&self) -> &[KeyAuditEntry] {
        &self.audit
    }
}

/// The record of which nonces have been issued, kept so a restart cannot reissue one.
///
/// Nonce reuse under one key is the failure that breaks an AEAD outright, so the registry is not a
/// counter in memory: it is a journal of the highest issued value per `(key, version)`, and the
/// journal is written *before* the nonce is handed out. A crash between the write and the use loses
/// a nonce, which costs nothing; a crash between the use and the write would reissue one, which is
/// why the order is this way round.
#[derive(Clone, Debug, Default)]
pub struct NonceRegistry {
    issued: BTreeMap<(u64, u32), u64>,
}

impl NonceRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Rebuilds the registry from a journal read back after a restart.
    ///
    /// The journal is the highest value that was *recorded*, and the next nonce is one past it —
    /// so a nonce that was recorded and never used is never reissued either.
    #[must_use]
    pub fn recovered(journal: &[(KeyId, KeyVersion, u64)]) -> Self {
        let mut issued = BTreeMap::new();
        for (key, version, high) in journal {
            let slot = issued.entry((key.get(), version.0)).or_insert(0_u64);
            if *high > *slot {
                *slot = *high;
            }
        }
        Self { issued }
    }

    /// Issues the next nonce for a key, and the journal entry that must be written first.
    ///
    /// Both come out together on purpose: a caller cannot get the nonce without getting the record
    /// it has to persist, which is the difference between a registry and a counter.
    pub fn issue(
        &mut self,
        key: KeyId,
        version: KeyVersion,
    ) -> StateResult<(IssuedNonce, (KeyId, KeyVersion, u64))> {
        let slot = self.issued.entry((key.get(), version.0)).or_insert(0);
        let next = slot
            .checked_add(1)
            .ok_or(StateRefusal::NonceSpaceExhausted { key, version })?;
        *slot = next;
        Ok((IssuedNonce(Nonce::from_raw(next)), (key, version, next)))
    }

    /// The journal, for the caller that has to persist it.
    #[must_use]
    pub fn journal(&self) -> Vec<(KeyId, KeyVersion, u64)> {
        self.issued
            .iter()
            .filter_map(|((key, version), high)| {
                KeyId::new(*key)
                    .ok()
                    .map(|key| (key, KeyVersion(*version), *high))
            })
            .collect()
    }

    /// The highest nonce issued for a pair, for a diagnostic that has to print it.
    #[must_use]
    pub fn highest(&self, key: KeyId, version: KeyVersion) -> u64 {
        self.issued
            .get(&(key.get(), version.0))
            .copied()
            .unwrap_or(0)
    }
}

/// The name the key ring's journal is stored under. Generations are appended to it:
/// `keys.journal.1`, `keys.journal.2`, and a reader takes the highest.
pub const KEY_JOURNAL_NAME: &str = "keys.journal";

/// A [`KeyRing`] that survives a restart.
///
/// The ring on its own is a map in memory, and that made crypto-erase a promise with a lifetime of
/// one process: a reopened directory came back with a key that had been cryptographically erased
/// reading `Active`, and the audit trail of the erase was gone. `TF-P02-014`'s scope asks for "a
/// crash-safe nonce allocation registry **and** key lifecycle"; only the first half existed.
///
/// Every mutation is published and barriered *before* it returns, in that order, for the same
/// reason [`PersistentNonceRegistry::issue`] is: a crash between the write and the caller acting on
/// it costs a decision that can be retaken, and a crash the other way round loses a destruction.
///
/// ## The boundary, because the first version of this type did not have one
///
/// Persisting is not excluding. This type used to republish its whole in-memory snapshot under one
/// fixed name, so two holders of one directory were last-writer-wins and a holder that opened
/// before an erase brought the destroyed key back `Active` on its next unrelated write. The
/// exclusion is now [`GenerationJournal`]'s, taken on the medium: every mutation re-reads the
/// medium, applies to what is there, and installs the next generation with `link(2)`. What that
/// covers is [`crate::tiering::exclusion::ExclusionBoundary`] — one directory on one filesystem for
/// [`crate::tiering::persistent::FileBlockStore`], one process for
/// [`crate::tiering::persistent::RecordingStore`] — and nothing outside it is excluded by anything
/// here.
#[derive(Debug)]
pub struct PersistentKeyRing {
    ring: KeyRing,
    journal: GenerationJournal,
}

impl PersistentKeyRing {
    /// Reads a ring back from a store, at the generation the medium holds now.
    ///
    /// A store with no journal starts empty. This is also what every mutation calls first: the
    /// snapshot a mutation applies to is what is on the medium, never what this process remembers.
    pub fn open<S: ExclusiveNameMedium>(store: &S) -> StateResult<Self> {
        let (journal, bytes) = GenerationJournal::open(store, KEY_JOURNAL_NAME)?;
        let mut ring = KeyRing::new();
        if let Some(bytes) = bytes {
            for (key, version, state, holds) in Self::decode(&bytes)? {
                ring.keys.insert((key.get(), version.0), state);
                ring.holds.insert((key.get(), version.0), holds);
            }
        }
        Ok(Self { ring, journal })
    }

    /// Which generation of the journal this ring was read from.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.journal.generation()
    }

    /// What this ring's exclusion covers. Read off the medium, not asserted here.
    pub fn exclusion_boundary<S: ExclusiveNameMedium>(store: &S) -> ExclusionBoundary {
        store.exclusion_boundary()
    }

    /// Re-reads the medium, applies one mutation to what is there, and installs the next
    /// generation — or refuses because another holder installed it first.
    ///
    /// The order is the whole fix. Applying to the reloaded ring is what makes a destroyed key stay
    /// destroyed: the lifecycle refuses `Destroyed → Active` on its own rules, and it never sees
    /// the resurrection because the resurrection never gets a snapshot to sit on. Losing the
    /// install writes nothing and changes nothing, so a caller may simply call again.
    fn commit<S: ExclusiveNameMedium>(
        &mut self,
        store: &mut S,
        mutation: impl FnOnce(&mut KeyRing) -> StateResult<()>,
    ) -> StateResult<()> {
        let mut fresh = Self::open(store)?;
        mutation(&mut fresh.ring)?;
        let bytes = fresh.encode();
        fresh.journal.advance(store, &bytes)?;
        // The audit trail is this process's record of what it decided. The medium carries states,
        // not transitions, so reloading must not erase what this process already audited.
        let mut audit = std::mem::take(&mut self.ring.audit);
        audit.append(&mut fresh.ring.audit);
        fresh.ring.audit = audit;
        *self = fresh;
        Ok(())
    }

    /// The ring as it stands. Read-only: every mutation goes through this type so that none of them
    /// can reach the medium late.
    #[must_use]
    pub const fn ring(&self) -> &KeyRing {
        &self.ring
    }

    /// Introduces a key, active, and records it before returning.
    pub fn install<S: ExclusiveNameMedium>(
        &mut self,
        store: &mut S,
        key: KeyId,
        version: KeyVersion,
    ) -> StateResult<()> {
        self.commit(store, |ring| ring.install(key, version))
    }

    /// Records a hold and persists it: a checkpoint that outlives the process still stops the key
    /// being destroyed after a restart.
    pub fn hold<S: ExclusiveNameMedium>(
        &mut self,
        store: &mut S,
        key: KeyId,
        version: KeyVersion,
        hold: KeyHold,
    ) -> StateResult<()> {
        self.commit(store, |ring| ring.hold(key, version, hold))
    }

    /// Releases a hold and persists it.
    pub fn release<S: ExclusiveNameMedium>(
        &mut self,
        store: &mut S,
        key: KeyId,
        version: KeyVersion,
        hold: KeyHold,
    ) -> StateResult<()> {
        self.commit(store, |ring| ring.release(key, version, hold))
    }

    /// Moves a key along its lifecycle and records the move before returning.
    pub fn transition<S: ExclusiveNameMedium>(
        &mut self,
        store: &mut S,
        key: KeyId,
        version: KeyVersion,
        to: KeyState,
    ) -> StateResult<()> {
        self.commit(store, |ring| ring.transition(key, version, to))
    }

    /// Destroys a key and records the destruction before returning.
    pub fn crypto_erase<S: ExclusiveNameMedium>(
        &mut self,
        store: &mut S,
        key: KeyId,
        version: KeyVersion,
    ) -> StateResult<()> {
        self.transition(store, key, version, KeyState::Destroyed)
    }

    fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(8 + self.ring.keys.len() * 29);
        bytes.extend_from_slice(&(self.ring.keys.len() as u64).to_be_bytes());
        for ((key, version), state) in &self.ring.keys {
            bytes.extend_from_slice(&key.to_be_bytes());
            bytes.extend_from_slice(&version.to_be_bytes());
            bytes.push(state.rank());
            let holds = self
                .ring
                .holds
                .get(&(*key, *version))
                .copied()
                .unwrap_or_else(KeyHolds::none);
            for counter in [
                holds.leases,
                holds.checkpoints,
                holds.handoff_proofs,
                holds.retention_holds,
            ] {
                bytes.extend_from_slice(&(counter as u32).to_be_bytes());
            }
        }
        bytes
    }

    #[allow(clippy::type_complexity)]
    fn decode(bytes: &[u8]) -> StateResult<Vec<(KeyId, KeyVersion, KeyState, KeyHolds)>> {
        const ENTRY: usize = 8 + 4 + 1 + 4 * 4;
        let header = bytes.get(0..8).ok_or(StateRefusal::WalRecordTruncated)?;
        let mut count_bytes = [0_u8; 8];
        count_bytes.copy_from_slice(header);
        let count = u64::from_be_bytes(count_bytes);
        let mut entries = Vec::new();
        let mut cursor = 8_usize;
        for _ in 0..count {
            let entry = bytes
                .get(cursor..cursor.saturating_add(ENTRY))
                .ok_or(StateRefusal::WalRecordTruncated)?;
            let mut key_bytes = [0_u8; 8];
            let mut version_bytes = [0_u8; 4];
            key_bytes.copy_from_slice(entry.get(0..8).ok_or(StateRefusal::WalRecordTruncated)?);
            version_bytes
                .copy_from_slice(entry.get(8..12).ok_or(StateRefusal::WalRecordTruncated)?);
            let rank = *entry.get(12).ok_or(StateRefusal::WalRecordTruncated)?;
            let mut counters = [0_u32; 4];
            for (index, counter) in counters.iter_mut().enumerate() {
                let at = 13 + index * 4;
                let mut raw = [0_u8; 4];
                raw.copy_from_slice(
                    entry
                        .get(at..at + 4)
                        .ok_or(StateRefusal::WalRecordTruncated)?,
                );
                *counter = u32::from_be_bytes(raw);
            }
            entries.push((
                KeyId::new(u64::from_be_bytes(key_bytes))?,
                KeyVersion(u32::from_be_bytes(version_bytes)),
                KeyState::from_rank(rank)?,
                KeyHolds {
                    leases: counters[0] as usize,
                    checkpoints: counters[1] as usize,
                    handoff_proofs: counters[2] as usize,
                    retention_holds: counters[3] as usize,
                },
            ));
            cursor = cursor.saturating_add(ENTRY);
        }
        Ok(entries)
    }
}

/// The name the nonce journal is stored under.
pub const NONCE_JOURNAL_NAME: &str = "nonce.journal";

/// A nonce registry whose journal lives on a medium, so a restart reads it off the medium and a
/// second holder of that medium cannot allocate from a private copy of it.
///
/// [`NonceRegistry`] keeps the highest issued value per `(key, version)` and hands back the record
/// a caller *has to* persist — but nothing persisted it, and the "restart" it was tested against
/// was a `Vec` in the same process. This is the half that was missing: the record is written and
/// the store is barriered *before* the nonce is returned, so a process killed at any point after
/// the write cannot reissue what it recorded, and one killed before the write has not handed the
/// nonce out either.
///
/// [`BlockStore`]: crate::tiering::persistent::BlockStore
#[derive(Clone, Debug)]
pub struct PersistentNonceRegistry {
    registry: NonceRegistry,
    journal: GenerationJournal,
}

impl PersistentNonceRegistry {
    /// Reads the journal back from a store, at the generation the medium holds now.
    pub fn open<S: ExclusiveNameMedium>(store: &S) -> StateResult<Self> {
        let (journal, bytes) = GenerationJournal::open(store, NONCE_JOURNAL_NAME)?;
        let registry = match bytes {
            Some(bytes) => NonceRegistry::recovered(&Self::decode(&bytes)?),
            None => NonceRegistry::new(),
        };
        Ok(Self { registry, journal })
    }

    /// Which generation of the journal this registry was read from.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.journal.generation()
    }

    /// Issues the next nonce, installing the journal on the medium before returning it.
    ///
    /// Two things have to be true and only one of them used to be. The journal reaches the medium
    /// **before** the nonce is returned — a crash between the write and the use loses a nonce,
    /// which costs nothing, and a crash the other way round would reissue one. And the allocation
    /// happens against the generation that is on the medium **now**, installed by a `link(2)` that
    /// exactly one holder can win: two openers of one directory used to allocate from two private
    /// snapshots and both hand out `Nonce(1)`, which is nonce reuse under one key and breaks the
    /// AEAD rather than losing a write. The loser is told
    /// [`StateRefusal::JournalGenerationRaceLost`] and hands out nothing.
    ///
    /// The boundary is the medium's: see [`crate::tiering::exclusion::ExclusionBoundary`].
    pub fn issue<S: ExclusiveNameMedium>(
        &mut self,
        store: &mut S,
        key: KeyId,
        version: KeyVersion,
    ) -> StateResult<IssuedNonce> {
        let mut fresh = Self::open(store)?;
        let (nonce, _record) = fresh.registry.issue(key, version)?;
        let bytes = Self::encode(&fresh.registry.journal());
        fresh.journal.advance(store, &bytes)?;
        *self = fresh;
        Ok(nonce)
    }

    /// The highest nonce issued for a pair.
    #[must_use]
    pub fn highest(&self, key: KeyId, version: KeyVersion) -> u64 {
        self.registry.highest(key, version)
    }

    /// The journal as it stands.
    #[must_use]
    pub fn journal(&self) -> Vec<(KeyId, KeyVersion, u64)> {
        self.registry.journal()
    }

    fn encode(journal: &[(KeyId, KeyVersion, u64)]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(8 + journal.len() * 20);
        bytes.extend_from_slice(&(journal.len() as u64).to_be_bytes());
        for (key, version, high) in journal {
            bytes.extend_from_slice(&key.get().to_be_bytes());
            bytes.extend_from_slice(&version.0.to_be_bytes());
            bytes.extend_from_slice(&high.to_be_bytes());
        }
        bytes
    }

    fn decode(bytes: &[u8]) -> StateResult<Vec<(KeyId, KeyVersion, u64)>> {
        let header = bytes.get(0..8).ok_or(StateRefusal::WalRecordTruncated)?;
        let mut count_bytes = [0_u8; 8];
        count_bytes.copy_from_slice(header);
        let count = u64::from_be_bytes(count_bytes);
        let mut journal = Vec::new();
        let mut cursor = 8_usize;
        for _ in 0..count {
            let entry = bytes
                .get(cursor..cursor.saturating_add(20))
                .ok_or(StateRefusal::WalRecordTruncated)?;
            let mut key_bytes = [0_u8; 8];
            let mut version_bytes = [0_u8; 4];
            let mut high_bytes = [0_u8; 8];
            key_bytes.copy_from_slice(entry.get(0..8).ok_or(StateRefusal::WalRecordTruncated)?);
            version_bytes
                .copy_from_slice(entry.get(8..12).ok_or(StateRefusal::WalRecordTruncated)?);
            high_bytes.copy_from_slice(entry.get(12..20).ok_or(StateRefusal::WalRecordTruncated)?);
            journal.push((
                KeyId::new(u64::from_be_bytes(key_bytes))?,
                KeyVersion(u32::from_be_bytes(version_bytes)),
                u64::from_be_bytes(high_bytes),
            ));
            cursor = cursor.saturating_add(20);
        }
        Ok(journal)
    }
}
