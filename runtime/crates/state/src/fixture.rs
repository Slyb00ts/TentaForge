// =============================================================================
// File: fixture.rs
// Description: The reference backend: physical state in memory, declaring its own capabilities like
//              any other backend. Behind the `fixture` feature.
// Example: let backend = InMemoryStateBackend::declaring(capabilities);
// =============================================================================

//! A contract with one implementation is a contract nobody has tried to fill. This is the one that
//! tries: it holds bytes in a map, and it goes through the same capability declaration, the same
//! refusals and the same "no version comes out of here" rule a GPU backend will.
//!
//! It is deliberately *not* omnipotent. [`InMemoryStateBackend::declaring`] takes the capability
//! set, so a test can build a backend that does not declare `fork_representation` and watch the
//! runtime refuse rather than emulate — which is the property the card asks for and which a backend
//! that could do everything could not demonstrate.

use crate::backend::{
    CheckpointPoint, ReleaseTicket, RepresentationCheckpoint, RepresentationUpdateTicket,
    StateAbiVersion, StateAppend, StateBackendCapabilities, StateBinding, StateBindingRequest,
    StateExportTicket, StateImport, StateRepresentationBackend, StateRepresentationHandle,
    StateRepresentationSpec,
};
use crate::canonical::CanonicalWriter;
use crate::error::{BackendOperation, StateRefusal, StateResult};
use crate::handle::LogicalStateHandle;
use crate::identity::StateRange;
use crate::lease::StateWriterLease;
use crate::representation::PhysicalBlockRef;
use std::collections::BTreeMap;
use std::sync::Mutex;
use tenta_core_types::{ContentHash, StateVersion};
use tenta_memory::{
    LogicalStateBlockId, RepresentationGeneration, RepresentationId, ResidencyKind,
};

#[derive(Debug, Default)]
struct BackendState {
    next_representation: u64,
    next_block: u64,
    contents: BTreeMap<u64, Vec<u8>>,
    ranges: BTreeMap<u64, StateRange>,
    /// What the runtime told this backend on the last `stage_append`, per representation.
    ///
    /// The backend is *told* the version and the writer epoch and never chooses either — that is
    /// the card's rule — but "told" has to be observable, or the two arguments are decoration.
    /// They used to be discarded with `let _ = (expected_version, writer_lease);`, so nothing in
    /// the tree demonstrated that the runtime hands down the values it resolved.
    append_witness: BTreeMap<u64, AppendWitness>,
    /// How many of the next releases refuse without freeing anything.
    ///
    /// Fault injection, and the reason it exists is the reason `rewrites_history` does: the runtime
    /// has to unwind a release the backend refused, and a backend that always succeeds cannot show
    /// that it does.
    refuse_releases: u32,
    /// The append staged against a representation and not yet adopted, if there is one.
    ///
    /// This is where the two-phase append lives in this backend. `contents` and `ranges` are what
    /// the representation *is*; a staging is bytes held beside them, and only `commit_append` moves
    /// it across. Before that split, `append` extended `contents` and advanced `ranges` before the
    /// runtime had confirmed the writer still owned the state, so a refused publication left this
    /// backend one append ahead of the runtime for ever.
    staged: BTreeMap<u64, StagedAppend>,
}

/// An append that has been staged and is not part of any representation.
#[derive(Clone, Debug, PartialEq, Eq)]
struct StagedAppend {
    /// The range the state would gain.
    appended: StateRange,
    /// The range the representation would end up covering.
    next: StateRange,
    /// The bytes waiting to be adopted.
    payload: Vec<u8>,
    /// The digest of what the representation would hold once they are.
    content: ContentHash,
}

/// The version and the writer epoch a backend was handed for one append.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppendWitness {
    /// The version the runtime resolved and told the backend to write against.
    pub expected_version: StateVersion,
    /// The epoch of the single-writer lease the runtime checked before calling.
    pub writer_epoch: tenta_core_types::WriterEpoch,
}

/// State held in this process, behind the same contract as state held on a card.
#[derive(Debug)]
pub struct InMemoryStateBackend {
    capabilities: StateBackendCapabilities,
    state: Mutex<BackendState>,
    /// Whether `append` answers with a range that starts at the beginning of the state rather than
    /// at its end — a backend rewriting history. It exists so the runtime's frozen-prefix refusal
    /// has something to refuse: a well-behaved backend can never produce that ticket, and a rule
    /// whose only witness is a well-behaved backend is a rule nothing tests.
    rewrites_history: bool,
}

impl InMemoryStateBackend {
    /// Builds a backend that declares exactly these capabilities.
    #[must_use]
    pub fn declaring(capabilities: StateBackendCapabilities) -> Self {
        Self {
            capabilities,
            state: Mutex::new(BackendState {
                next_representation: 1,
                next_block: 1,
                contents: BTreeMap::new(),
                ranges: BTreeMap::new(),
                append_witness: BTreeMap::new(),
                refuse_releases: 0,
                staged: BTreeMap::new(),
            }),
            rewrites_history: false,
        }
    }

    /// What the runtime told this backend on the last `stage_append` against a representation.
    ///
    /// `None` if it has never been appended to.
    pub fn append_witness(
        &self,
        representation: RepresentationId,
    ) -> StateResult<Option<AppendWitness>> {
        Ok(self
            .lock()?
            .append_witness
            .get(&representation.get())
            .copied())
    }

    /// The range an append staged against a representation would add, if one is waiting.
    ///
    /// `None` once the runtime has adopted it or dropped it, which is what a test asserts after a
    /// refused publication: a staging that survives a refusal is a reservation that leaks.
    pub fn staged_append(
        &self,
        representation: RepresentationId,
    ) -> StateResult<Option<StateRange>> {
        Ok(self
            .lock()?
            .staged
            .get(&representation.get())
            .map(|staged| staged.appended))
    }

    /// The same backend, but the next `count` releases refuse without freeing anything.
    ///
    /// A device that cannot free right now is the real case behind it: the refusal is reported and
    /// the representation is still there, which is precisely the situation the runtime used to
    /// answer by having already forgotten it.
    #[must_use]
    pub fn refusing_releases(mut self, count: u32) -> Self {
        match self.state.get_mut() {
            Ok(state) => state.refuse_releases = count,
            Err(poisoned) => poisoned.into_inner().refuse_releases = count,
        }
        self
    }

    /// The same backend, but its appends claim to start at the beginning of the state.
    #[must_use]
    pub fn rewriting_history(mut self) -> Self {
        self.rewrites_history = true;
        self
    }

    /// A backend declaring all eight operations, block-addressable, for the tests that need one.
    pub fn complete() -> StateResult<Self> {
        let operations = BackendOperation::ALL.into_iter().collect();
        let safe_points = (1..=64).collect();
        let capabilities =
            StateBackendCapabilities::declare(operations, 16, true, safe_points, 4, 256, true)?;
        Ok(Self::declaring(capabilities))
    }

    /// How many representations this backend physically holds.
    ///
    /// One entry per representation it has materialised or imported and not yet freed — which is
    /// what a leak is measured against, and it is a count of what exists rather than of what was
    /// ever handed out. `next_representation` and `next_block` only ever climb, so a test that read
    /// them could not tell an allocation that was released from one that was stranded; this can.
    pub fn live_representations(&self) -> StateResult<usize> {
        Ok(self.lock()?.contents.len())
    }

    /// What one representation holds now, for a test that wants to check the bytes moved.
    pub fn content_of(&self, representation: RepresentationId) -> StateResult<Vec<u8>> {
        let state = self.lock()?;
        state.contents.get(&representation.get()).cloned().ok_or(
            StateRefusal::UnknownRepresentation {
                id: crate::identity::StateId::new(1)?,
            },
        )
    }

    fn lock(&self) -> StateResult<std::sync::MutexGuard<'_, BackendState>> {
        match self.state.lock() {
            Ok(guard) => Ok(guard),
            Err(poisoned) => Ok(poisoned.into_inner()),
        }
    }

    fn digest(label: &str, bytes: &[u8]) -> StateResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.text(label);
        writer.u64(bytes.len() as u64);
        writer.text(
            &bytes
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>(),
        );
        // The fixture's own domain. It used to hash under `state-content/1`, which is also what
        // `StateRuntime` uses for the empty-state digest with a completely different field layout —
        // and `canonical.rs` states the rule that breaks: a domain per schema, so two digests of
        // different things cannot compare equal.
        writer.hash(crate::canonical::schema("state-fixture-content", 1)?)
    }
}

impl StateRepresentationBackend for InMemoryStateBackend {
    fn capabilities(&self) -> &StateBackendCapabilities {
        &self.capabilities
    }

    fn materialize(
        &self,
        logical: &LogicalStateHandle,
        spec: &StateRepresentationSpec,
    ) -> StateResult<StateRepresentationHandle> {
        self.capabilities.require(BackendOperation::Materialize)?;
        let mut state = self.lock()?;
        let raw = state.next_representation;
        state.next_representation = raw
            .checked_add(1)
            .ok_or(StateRefusal::RangeOverflow { at: raw })?;
        let block_raw = state.next_block;
        state.next_block = block_raw
            .checked_add(1)
            .ok_or(StateRefusal::RangeOverflow { at: block_raw })?;
        let id = RepresentationId::new(raw).map_err(StateRefusal::from)?;
        state.contents.insert(raw, Vec::new());
        state.ranges.insert(raw, logical.logical_range());
        let block = PhysicalBlockRef::new(
            LogicalStateBlockId::new(block_raw).map_err(StateRefusal::from)?,
            ResidencyKind::Clean,
        );
        Ok(StateRepresentationHandle::new(
            id,
            spec.description(logical, logical.version()),
            RepresentationGeneration::initial(),
            vec![block],
        ))
    }

    fn bind(
        &self,
        representation: &StateRepresentationHandle,
        request: &StateBindingRequest,
    ) -> StateResult<StateBinding> {
        self.capabilities.require(BackendOperation::Bind)?;
        Ok(StateBinding::new(
            representation.id(),
            representation.generation(),
            request.request(),
        ))
    }

    fn fork_representation(
        &self,
        source: &StateRepresentationHandle,
        child_logical_at_committed_version: &LogicalStateHandle,
    ) -> StateResult<StateRepresentationHandle> {
        self.capabilities
            .require(BackendOperation::ForkRepresentation)?;
        let mut state = self.lock()?;
        let bytes = state
            .contents
            .get(&source.id().get())
            .cloned()
            .unwrap_or_default();
        let raw = state.next_representation;
        state.next_representation = raw
            .checked_add(1)
            .ok_or(StateRefusal::RangeOverflow { at: raw })?;
        let block_raw = state.next_block;
        state.next_block = block_raw
            .checked_add(1)
            .ok_or(StateRefusal::RangeOverflow { at: block_raw })?;
        state.contents.insert(raw, bytes);
        state
            .ranges
            .insert(raw, child_logical_at_committed_version.logical_range());
        let description = source
            .description()
            .clone_for_fork(child_logical_at_committed_version);
        Ok(StateRepresentationHandle::new(
            RepresentationId::new(raw).map_err(StateRefusal::from)?,
            description,
            RepresentationGeneration::initial(),
            vec![PhysicalBlockRef::new(
                LogicalStateBlockId::new(block_raw).map_err(StateRefusal::from)?,
                ResidencyKind::Clean,
            )],
        ))
    }

    fn stage_append(
        &self,
        representation: &StateRepresentationHandle,
        expected_version: StateVersion,
        writer_lease: &StateWriterLease,
        append: StateAppend,
    ) -> StateResult<RepresentationUpdateTicket> {
        self.capabilities.require(BackendOperation::Append)?;
        let mut state = self.lock()?;
        let key = representation.id().get();
        // Recorded, not judged. A backend that decided whether the version was current would be
        // choosing one, and `backend_cannot_publish_version` is about it never doing that; a
        // backend that dropped both arguments would leave the runtime's half of the contract
        // unwitnessed. So it writes down what it was told and `append_witness` reads it back.
        state.append_witness.insert(
            key,
            AppendWitness {
                expected_version,
                writer_epoch: writer_lease.epoch(),
            },
        );
        let range = state
            .ranges
            .get(&key)
            .copied()
            .ok_or(StateRefusal::UnknownRepresentation {
                id: representation.description().logical(),
            })?;
        let next = range.extended_by(append.positions())?;
        let appended = if self.rewrites_history {
            StateRange::of(0, next.end())?
        } else {
            StateRange::of(range.end(), next.end())?
        };
        // The digest is of what the representation *would* hold, computed on a copy. Nothing in
        // `contents` or `ranges` moves here: those two are the representation, and a staging that
        // touched either would be the write a fenced writer must not be able to make.
        let mut staged_bytes =
            state
                .contents
                .get(&key)
                .cloned()
                .ok_or(StateRefusal::UnknownRepresentation {
                    id: representation.description().logical(),
                })?;
        staged_bytes.extend_from_slice(append.payload());
        let content = Self::digest("appended", &staged_bytes)?;
        // A second staging against the same representation replaces the first. The runtime stages
        // once per append and drops the staging on every path out, so this is a backstop rather
        // than a protocol.
        state.staged.insert(
            key,
            StagedAppend {
                appended,
                next,
                payload: append.payload().to_vec(),
                content: content.clone(),
            },
        );
        Ok(RepresentationUpdateTicket::new(
            representation.id(),
            representation.generation(),
            appended,
            content,
        ))
    }

    fn commit_append(
        &self,
        representation: &StateRepresentationHandle,
        ticket: &RepresentationUpdateTicket,
    ) -> StateResult<()> {
        let mut state = self.lock()?;
        let key = representation.id().get();
        let staged = state
            .staged
            .remove(&key)
            .ok_or(StateRefusal::BackendAnswerMismatch {
                operation: BackendOperation::Append,
            })?;
        // The ticket has to be the one this staging produced. A commit driven by some other ticket
        // would adopt bytes the runtime never checked the range of.
        if ticket.representation() != representation.id()
            || staged.appended != ticket.appended()
            || &staged.content != ticket.content()
        {
            return Err(StateRefusal::BackendAnswerMismatch {
                operation: BackendOperation::Append,
            });
        }
        {
            let bytes =
                state
                    .contents
                    .get_mut(&key)
                    .ok_or(StateRefusal::UnknownRepresentation {
                        id: representation.description().logical(),
                    })?;
            bytes.extend_from_slice(&staged.payload);
        }
        state.ranges.insert(key, staged.next);
        Ok(())
    }

    fn discard_append(
        &self,
        representation: &StateRepresentationHandle,
        ticket: &RepresentationUpdateTicket,
    ) {
        if let Ok(mut state) = self.lock() {
            let key = representation.id().get();
            if matches!(state.staged.get(&key), Some(staged) if staged.appended == ticket.appended())
            {
                state.staged.remove(&key);
            }
        }
    }

    fn checkpoint_representation(
        &self,
        representation: &StateRepresentationHandle,
        point: CheckpointPoint,
    ) -> StateResult<RepresentationCheckpoint> {
        self.capabilities
            .require(BackendOperation::CheckpointRepresentation)?;
        let state = self.lock()?;
        let bytes = state
            .contents
            .get(&representation.id().get())
            .cloned()
            .unwrap_or_default();
        Ok(RepresentationCheckpoint::new(
            representation.id(),
            point.version(),
            Self::digest("checkpoint", &bytes)?,
            self.capabilities.block_addressable(),
        ))
    }

    fn export_representation(
        &self,
        representation: &StateRepresentationHandle,
        target: StateAbiVersion,
    ) -> StateResult<StateExportTicket> {
        self.capabilities
            .require(BackendOperation::ExportRepresentation)?;
        let state = self.lock()?;
        let bytes = state
            .contents
            .get(&representation.id().get())
            .cloned()
            .unwrap_or_default();
        Ok(StateExportTicket::new(
            representation.id(),
            target,
            Self::digest("export", &bytes)?,
        ))
    }

    fn import_into(
        &self,
        logical: &LogicalStateHandle,
        source: StateImport,
    ) -> StateResult<StateRepresentationHandle> {
        self.capabilities.require(BackendOperation::ImportInto)?;
        let mut state = self.lock()?;
        let raw = state.next_representation;
        state.next_representation = raw
            .checked_add(1)
            .ok_or(StateRefusal::RangeOverflow { at: raw })?;
        let block_raw = state.next_block;
        state.next_block = block_raw
            .checked_add(1)
            .ok_or(StateRefusal::RangeOverflow { at: block_raw })?;
        state.contents.insert(raw, Vec::new());
        state.ranges.insert(raw, logical.logical_range());
        Ok(StateRepresentationHandle::new(
            RepresentationId::new(raw).map_err(StateRefusal::from)?,
            source.spec().description(logical, logical.version()),
            RepresentationGeneration::initial(),
            vec![PhysicalBlockRef::new(
                LogicalStateBlockId::new(block_raw).map_err(StateRefusal::from)?,
                ResidencyKind::Clean,
            )],
        ))
    }

    fn discard_representation(&self, representation: StateRepresentationHandle) {
        // Everything `materialize` and `import_into` put in, and nothing else: this frees an
        // answer the runtime refused, so it must leave a representation the runtime did adopt
        // untouched. It cannot fail — a poisoned lock is recovered here as it is everywhere else in
        // this backend, and a map removal has nothing to refuse.
        let Ok(mut state) = self.lock() else {
            return;
        };
        let raw = representation.id().get();
        state.contents.remove(&raw);
        state.ranges.remove(&raw);
        state.staged.remove(&raw);
        state.append_witness.remove(&raw);
    }

    fn release_representation(
        &self,
        representation: StateRepresentationHandle,
    ) -> StateResult<ReleaseTicket> {
        self.capabilities
            .require(BackendOperation::ReleaseRepresentation)?;
        let mut state = self.lock()?;
        if state.refuse_releases > 0 {
            state.refuse_releases -= 1;
            // Nothing is freed. A refusal that had already freed the blocks would be a backend
            // lying about what it did, and what the runtime does with the refusal would then be
            // unobservable. Which refusal it is does not matter; that it is one does.
            return Err(StateRefusal::StoreInterrupted { after: 0 });
        }
        state.contents.remove(&representation.id().get());
        state.ranges.remove(&representation.id().get());
        Ok(ReleaseTicket::new(
            representation.id(),
            representation.generation(),
        ))
    }
}

// ---- the AEAD stand-in ---------------------------------------------------------------------------

/// A keyed digest standing in for an AEAD, behind the `fixture` feature.
///
/// **It is not a cipher.** The "ciphertext" is the plaintext with a keystream folded out of the key
/// material and the nonce, and the "tag" is a digest over the material, the nonce, the associated
/// data and the plaintext. Anyone holding the material can produce one and there is no security
/// argument here at all.
///
/// What it is good for is the part this crate owns: that the associated data is checked before any
/// plaintext exists, that a mutated field refuses the whole object set, that a nonce is never
/// reused, and that destroying a key makes what it sealed unreadable. Real key material implements
/// [`StateAeadCipher`] and this type never leaves the tests — which is the same arrangement
/// `TF-P02-010` uses for signature verification, for the same reason.
///
/// It is not `Clone`, and that is deliberate: crypto-erase destroys *every* copy of the material,
/// and a clone taken before `forget` would be a copy that survived it.
#[derive(Debug, Default)]
pub struct KeyedDigestCipher {
    /// The key material, one array per `(key, version)`.
    ///
    /// It is *material*, not a flag. The previous shape was a `BTreeSet` of destroyed pairs and a
    /// keystream derived arithmetically from the key identity — so there were no key bytes anywhere
    /// for `forget` to destroy, "crypto-erase" set a boolean, and the refusal after it was that
    /// boolean being read. A doc comment on the read said "not a flag that is checked, an absence",
    /// which was the opposite of the three lines under it, and the campaign's rule — a zeroization
    /// test looks at bytes, not at a flag — had no way to be satisfied.
    ///
    /// The material is drawn per key from an unpredictable per-instance source, so it is not a
    /// function of the key's identity and cannot be recomputed once it is gone. That is what makes
    /// destroying it an erase.
    material: BTreeMap<(u64, u32), [u8; 32]>,
    /// The instance's own entropy, mixed into every key it installs.
    seed: u64,
}

impl KeyedDigestCipher {
    #[must_use]
    pub fn new() -> Self {
        // `RandomState` is seeded by the OS. No dependency is added for this: choosing a
        // cryptographic RNG is the same supply-chain decision as choosing the AEAD, and this type
        // is not the AEAD.
        use std::hash::{BuildHasher, Hasher};
        let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
        hasher.write_u64(0x5445_4e54_4146_4f52);
        Self {
            material: BTreeMap::new(),
            seed: hasher.finish(),
        }
    }

    /// Installs material for a key. Nothing seals or opens under a key that has none.
    pub fn install(
        &mut self,
        key: crate::tiering::aead::KeyId,
        version: crate::tiering::aead::KeyVersion,
    ) -> StateResult<()> {
        let slot = (key.get(), version.0);
        if self.material.contains_key(&slot) {
            return Err(StateRefusal::DuplicateKey { key, version });
        }
        use std::hash::{BuildHasher, Hasher};
        let mut material = [0_u8; 32];
        for (index, chunk) in material.chunks_mut(8).enumerate() {
            let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
            hasher.write_u64(self.seed);
            hasher.write_u64(key.get());
            hasher.write_u32(version.0);
            hasher.write_usize(index);
            chunk.copy_from_slice(&hasher.finish().to_be_bytes());
        }
        self.material.insert(slot, material);
        Ok(())
    }

    /// The material this cipher still holds for a key. `None` once it has been forgotten.
    ///
    /// It exists so a test can look at the bytes rather than at a flag.
    #[must_use]
    pub fn material(
        &self,
        key: crate::tiering::aead::KeyId,
        version: crate::tiering::aead::KeyVersion,
    ) -> Option<[u8; 32]> {
        self.material.get(&(key.get(), version.0)).copied()
    }

    /// Destroys a key's material. What a real implementation does when the key ring destroys a key.
    ///
    /// The bytes are overwritten in place before the slot is dropped, and `black_box` is what stops
    /// the write being elided as dead. After it there is nothing to open with — not a flag saying
    /// so.
    pub fn forget(
        &mut self,
        key: crate::tiering::aead::KeyId,
        version: crate::tiering::aead::KeyVersion,
    ) {
        if let Some(mut material) = self.material.remove(&(key.get(), version.0)) {
            material.fill(0);
            let _ = std::hint::black_box(material);
        }
    }

    fn keystream(
        material: &[u8; 32],
        nonce: crate::tiering::aead::Nonce,
        length: usize,
    ) -> Vec<u8> {
        // A counter fold over the key material, not a cipher. It exists so that "the bytes on the
        // medium are not the plaintext" is true in the test, and so that the stream depends on
        // material a destroyed key no longer has.
        let mut stream = Vec::with_capacity(length);
        let mut state = nonce.get();
        for (index, byte) in material.iter().enumerate() {
            state = state
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(u64::from(*byte))
                .wrapping_add(index as u64);
        }
        for _ in 0..length {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            stream.push((state >> 33) as u8);
        }
        stream
    }

    fn material_of(
        &self,
        key: crate::tiering::aead::KeyId,
        version: crate::tiering::aead::KeyVersion,
    ) -> StateResult<[u8; 32]> {
        self.material
            .get(&(key.get(), version.0))
            .copied()
            .ok_or(StateRefusal::KeyMaterialAbsent { key, version })
    }

    fn tag(
        material: &[u8; 32],
        nonce: crate::tiering::aead::Nonce,
        aad_digest: &tenta_core_types::ContentHash,
        plaintext: &[u8],
    ) -> StateResult<tenta_core_types::ContentHash> {
        let mut writer = crate::canonical::CanonicalWriter::new();
        writer.text("keyed-digest-tag");
        writer.bytes(material);
        writer.u64(nonce.get());
        writer.digest(aad_digest);
        writer.bytes(plaintext);
        writer.hash(crate::canonical::schema("state-fixture-aead-tag", 1)?)
    }
}

impl crate::tiering::aead::StateAeadCipher for KeyedDigestCipher {
    /// The reference cipher's own identity. It is a keyed digest over a keystream, not a standard
    /// AEAD, and the name says so: an envelope sealed by it must not open under anything else.
    fn algorithm(&self) -> StateResult<crate::tiering::aead::AeadAlgorithmId> {
        crate::tiering::aead::AeadAlgorithmId::new("keyed-digest-fixture", 1)
    }

    /// The same lookup `seal` does, without the nonce. A key whose material this cipher no longer
    /// holds is refused here, where nothing has been spent yet.
    fn admit_seal(
        &self,
        key: crate::tiering::aead::KeyId,
        version: crate::tiering::aead::KeyVersion,
    ) -> StateResult<()> {
        self.material_of(key, version).map(drop)
    }

    fn seal(
        &self,
        key: crate::tiering::aead::KeyId,
        version: crate::tiering::aead::KeyVersion,
        nonce: crate::tiering::aead::IssuedNonce,
        aad_digest: &tenta_core_types::ContentHash,
        plaintext: &[u8],
    ) -> StateResult<(Vec<u8>, tenta_core_types::ContentHash)> {
        // The issued token is consumed here and cannot be used for a second seal.
        let nonce = nonce.nonce();
        let material = self.material_of(key, version)?;
        let stream = Self::keystream(&material, nonce, plaintext.len());
        let ciphertext = plaintext
            .iter()
            .zip(stream.iter())
            .map(|(byte, mask)| byte ^ mask)
            .collect();
        let tag = Self::tag(&material, nonce, aad_digest, plaintext)?;
        Ok((ciphertext, tag))
    }

    fn open(
        &self,
        key: crate::tiering::aead::KeyId,
        version: crate::tiering::aead::KeyVersion,
        nonce: crate::tiering::aead::Nonce,
        aad_digest: &tenta_core_types::ContentHash,
        ciphertext: &[u8],
        tag: &tenta_core_types::ContentHash,
    ) -> StateResult<Vec<u8>> {
        // A destroyed key has no material, so there is nothing to open with. This is what
        // crypto-erase means at the implementation's level: not a flag that is checked, an absence
        // — and the lookup below is the absence, because the material was removed and overwritten
        // rather than marked.
        let material = self.material_of(key, version)?;
        let stream = Self::keystream(&material, nonce, ciphertext.len());
        let plaintext: Vec<u8> = ciphertext
            .iter()
            .zip(stream.iter())
            .map(|(byte, mask)| byte ^ mask)
            .collect();
        // Authenticated before it is returned. A tag that does not verify returns nothing at all —
        // the candidate plaintext computed above never leaves this function.
        let computed = Self::tag(&material, nonce, aad_digest, &plaintext)?;
        if &computed != tag {
            return Err(StateRefusal::AeadTagMismatch);
        }
        Ok(plaintext)
    }
}
