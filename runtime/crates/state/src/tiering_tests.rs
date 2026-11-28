// =============================================================================
// File: tiering_tests.rs
// Description: TF-P02-014's acceptance criteria as tests: tiers, residency, manifests, the WAL
//              crash harness, AEAD, keys and the collector.
// Example: cargo test -p tenta-state --features fixture -- wal crash aead
// =============================================================================

use crate::canonical::CanonicalWriter;
use crate::encoding::instance::StateEncodingInstanceId;
use crate::encoding::lineage::NumericalLineage;
use crate::encoding::map::ResolvedStateEncodingMap;
use crate::error::StateRefusal;
use crate::fixture::KeyedDigestCipher;
use crate::identity::{SecurityScopeId, StateId, StateRange};
use crate::kind::StateKind;
use crate::tiering::aead::{
    KeyHold, KeyId, KeyRing, KeyState, KeyVersion, NonceRegistry, StateAeadAad, StateAeadCipher,
    StateAeadEnvelope,
};
use crate::tiering::exclusion::ExclusiveNameMedium;
use crate::tiering::gc::{GarbageCollector, ReferenceClass, ReferenceCounts, TrackedObjectSet};
use crate::tiering::manifest::{StateBlockManifestEntry, StateRepresentationManifest};
use crate::tiering::persistent::{
    BlockStore, PersistentTier, RecordingStore, StoreOperation, WalRecord, WalStep,
};
use crate::tiering::writeback::{SealedSnapshot, WritebackOutcome, WritebackRequest};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Barrier, Mutex};
use std::thread;
use tenta_core_types::{ContentHash, MemorySpaceId, SchemaId, StateVersion, TenantId, WriterEpoch};
use tenta_device::state::{StateEncodingPhase, StateTierKind};
use tenta_memory::{
    ContentGeneration, LogicalStateBlockId, ReplicaSetGeneration, RepresentationGeneration,
    ResidencyKind, StateReplicaId, TierRegistry,
};

// ---- fixtures ------------------------------------------------------------------------------------

fn hash(label: &str) -> ContentHash {
    let mut writer = CanonicalWriter::new();
    writer.text(label);
    match writer.hash(SchemaId::new("state-tiering-test", 1).expect("a schema")) {
        Ok(hash) => hash,
        Err(_) => panic!("the test's own schema name stopped being one"),
    }
}

/// One issued nonce, for a test that drives a cipher directly rather than through
/// `StateAeadEnvelope::sealed`.
///
/// It goes through [`NonceRegistry`] because that is the only producer there is:
/// `StateAeadCipher::seal` takes an `IssuedNonce`, `IssuedNonce`'s field is private and the type is
/// neither `Clone` nor `Copy`, so a test cannot invent one either. That is the point — the
/// constraint the card claims is a property of the types, not of what the tests happen to do.
fn issued_nonce(key: KeyId, version: KeyVersion) -> crate::tiering::aead::IssuedNonce {
    let mut registry = NonceRegistry::new();
    let (nonce, _record) = registry.issue(key, version).expect("a nonce");
    nonce
}

fn block(raw: u64) -> LogicalStateBlockId {
    LogicalStateBlockId::new(raw).expect("a block")
}

fn entry(raw: u64, generation: u64, object_set: &str) -> StateBlockManifestEntry {
    StateBlockManifestEntry::new(
        block(raw),
        StateRange::of(raw * 16, raw * 16 + 16).expect("a range"),
        StateReplicaId::new(raw).expect("a replica set"),
        ReplicaSetGeneration::from_raw(generation),
        hash(object_set),
        StateEncodingInstanceId::from_hash(hash("instance")),
        hash("instance-manifest"),
        StateEncodingPhase::AtRest,
        StateTierKind::LocalPersistent,
        MemorySpaceId::new(1).expect("a space"),
    )
}

fn manifest(entries: Vec<StateBlockManifestEntry>) -> StateRepresentationManifest {
    StateRepresentationManifest::seal(
        StateId::new(1).expect("a state"),
        StateKind::KvCache,
        StateVersion::from_raw(4),
        WriterEpoch::from_raw(2),
        1,
        1,
        ResolvedStateEncodingMap::of(StateRange::empty_at(0), Vec::new(), &BTreeMap::new())
            .expect("a map"),
        NumericalLineage::exact().root().expect("a root"),
        None,
        RepresentationGeneration::initial(),
        entries,
        None,
        None,
    )
    .expect("a manifest")
}

fn aad() -> StateAeadAad {
    StateAeadAad::new(
        TenantId::new(7).expect("a tenant"),
        SecurityScopeId::new(11).expect("a scope"),
        StateId::new(1).expect("a state"),
        block(1),
        StateRange::of(0, 16).expect("a range"),
        StateVersion::from_raw(4),
        StateEncodingInstanceId::from_hash(hash("instance")),
        NumericalLineage::exact().root().expect("a root"),
        1,
        KeyId::new(1).expect("a key"),
        KeyVersion(1),
        hash("plaintext-object-set"),
        fixture_algorithm(),
    )
}

/// The identity of the reference cipher, which is what the associated data has to name.
fn fixture_algorithm() -> crate::tiering::aead::AeadAlgorithmId {
    crate::tiering::aead::StateAeadCipher::algorithm(&KeyedDigestCipher::new())
        .expect("the fixture cipher names itself")
}

/// A memory space and a tier capability over it, so a writeback's durability comes from a declared
/// class rather than from the tier's name.
///
/// `persistence` is the class the *space* declares; the tier claims exactly it. That is the point of
/// the pair: the same `LocalPersistent` name over a volatile space yields a capability that promises
/// nothing, and the writeback path has to behave accordingly.
fn tier_capability(
    tier: StateTierKind,
    persistence: tenta_memory::DurabilityClass,
) -> tenta_memory::StateTierCapability {
    let space = tenta_core_types::MemorySpaceId::new(41).expect("a space id");
    let mut spaces = tenta_memory::MemorySpaceRegistry::new();
    spaces
        .register(
            tenta_memory::MemorySpaceDescriptor::new(
                space,
                std::num::NonZeroU64::new(1 << 30).expect("a size"),
            )
            .with_durability(persistence),
        )
        .expect("a distinct space");
    tenta_memory::StateTierCapability::declare(
        tier,
        vec![space],
        persistence,
        tenta_device::state::AlignmentRequirement(256),
        None,
        &spaces,
    )
    .expect("a declared tier")
}

fn objects() -> BTreeMap<String, Vec<u8>> {
    let mut objects = BTreeMap::new();
    objects.insert("primary".to_owned(), vec![1, 2, 3, 4]);
    objects.insert("scales".to_owned(), vec![5, 6]);
    objects
}

/// A second generation's payload, byte-distinct from [`objects`] under the same logical names.
///
/// The interruption harnesses used to publish [`objects`] twice, so a publication that overwrote
/// the previous generation's payload in place was indistinguishable from one that did not: the
/// bytes it clobbered were the bytes it wrote. Distinct payloads are what make the difference
/// observable, and the harnesses read the payload back rather than only the manifest hash.
fn second_objects() -> BTreeMap<String, Vec<u8>> {
    let mut objects = BTreeMap::new();
    objects.insert("primary".to_owned(), vec![9, 9, 9, 9]);
    objects.insert("scales".to_owned(), vec![9, 9]);
    objects
}

// ---- tiers and residency ---------------------------------------------------------------------------

#[test]
fn tier_name_grants_nothing_without_capability() {
    // An empty registry: the two tiers this card cares about most are refused by name.
    let registry = TierRegistry::new();
    for tier in [StateTierKind::DeviceLocal, StateTierKind::LocalPersistent] {
        assert!(
            registry.get(tier).is_err(),
            "{tier:?} was granted without a declared capability"
        );
    }

    // And the writeback path asks the same question a planner would, of the same source: whether a
    // write must be proved durable comes from the capability the tier declared, never from the
    // tier's name. `LocalPersistent` over a volatile space promises nothing — which is exactly the
    // configuration a name match would give a durability nobody declared.
    let snapshot = || {
        SealedSnapshot::seal(
            block(1),
            ReplicaSetGeneration::from_raw(4),
            ContentGeneration::from_raw(9),
            hash("object-set"),
            objects(),
        )
        .expect("a sealed snapshot")
    };
    for (tier, persistence, requires_proof) in [
        (
            StateTierKind::LocalPersistent,
            tenta_memory::DurabilityClass::SurvivesPowerLoss,
            true,
        ),
        (
            StateTierKind::RemotePersistent,
            tenta_memory::DurabilityClass::SurvivesProcess,
            true,
        ),
        (
            StateTierKind::DeviceLocal,
            tenta_memory::DurabilityClass::Volatile,
            false,
        ),
        // The case the name match got wrong: a persistent-sounding tier over a volatile space.
        (
            StateTierKind::LocalPersistent,
            tenta_memory::DurabilityClass::Volatile,
            false,
        ),
    ] {
        let request =
            WritebackRequest::from_sealed(snapshot(), &tier_capability(tier, persistence), tier)
                .expect("a writeback");
        assert_eq!(
            request.requires_durability_proof(),
            requires_proof,
            "{tier:?} over a {persistence:?} space"
        );
        assert_eq!(request.persistence(), persistence);
    }

    // A capability for one tier cannot be handed in for another.
    assert!(matches!(
        WritebackRequest::from_sealed(
            snapshot(),
            &tier_capability(
                StateTierKind::DeviceLocal,
                tenta_memory::DurabilityClass::Volatile
            ),
            StateTierKind::LocalPersistent,
        ),
        Err(StateRefusal::TierCapabilityForAnotherTier { .. })
    ));
}

#[test]
fn residency_rejects_illegal_transitions() {
    // The whole table, both directions. `tenta-memory` owns the transition list; what this walks is
    // every pair, so a transition added there without being intended shows up here as a pair that
    // became legal.
    let mut legal = BTreeSet::new();
    for from in ResidencyKind::ALL {
        for to in ResidencyKind::ALL {
            if tenta_memory::lookup(from, to).is_some() {
                legal.insert((from, to));
            }
        }
    }
    assert!(!legal.is_empty(), "the transition table is empty");

    // Corrupt is terminal for its content generation: nothing leaves it.
    for to in ResidencyKind::ALL {
        assert!(
            !legal.contains(&(ResidencyKind::Corrupt, to)),
            "corrupt transitions to {to:?}"
        );
    }

    // What used to stand here was `assert_eq!(legal, declared)`, with `declared` built from
    // `RESIDENCY_TRANSITIONS` and `legal` built by calling `lookup`, which *is*
    // `RESIDENCY_TRANSITIONS.iter().find(..)`. Both sides were the same constant read two ways, so
    // the assertion could not fail for any table. What follows are properties of the table that
    // are not derived from it, and each of them is a sentence of chapter 16.

    // A read-only replica does not become `Dirty` by itself: there is exactly one way into
    // `Dirty`, it comes from `Reserved`, and it is guarded by the authoritative writer. A
    // `Clean -> Dirty` or `Loading -> Dirty` pair added later fails here.
    let into_dirty: Vec<_> = tenta_memory::RESIDENCY_TRANSITIONS
        .iter()
        .filter(|transition| transition.to == ResidencyKind::Dirty)
        .collect();
    assert_eq!(into_dirty.len(), 1, "more than one way into Dirty");
    assert_eq!(into_dirty[0].from, ResidencyKind::Reserved);
    assert!(
        into_dirty[0]
            .guards
            .contains(&tenta_memory::TransitionGuard::AuthoritativeWriter),
        "a replica becomes writable without the authoritative writer"
    );

    // `Clean` is never entered without a sealed identity — the same rule
    // `clean_is_never_inferred_from_file_presence` checks by value, checked here across every
    // transition that can produce it.
    for transition in tenta_memory::RESIDENCY_TRANSITIONS
        .iter()
        .filter(|transition| transition.to == ResidencyKind::Clean)
    {
        assert!(
            transition
                .guards
                .contains(&tenta_memory::TransitionGuard::SealedIdentity),
            "{:?} -> Clean carries no sealed identity",
            transition.from
        );
    }

    // Nothing is evicted, or finishes being evicted, under a live lease.
    for transition in tenta_memory::RESIDENCY_TRANSITIONS
        .iter()
        .filter(|t| matches!(t.to, ResidencyKind::Evicting | ResidencyKind::Evicted))
    {
        assert!(
            transition
                .guards
                .contains(&tenta_memory::TransitionGuard::NoActiveLease),
            "{:?} -> {:?} carries no lease guard",
            transition.from,
            transition.to
        );
    }

    // And the size of the table is pinned, so a pair added anywhere shows up here rather than
    // being absorbed by a filter that happens not to name it.
    assert_eq!(
        tenta_memory::RESIDENCY_TRANSITIONS.len(),
        28,
        "the transition table changed size"
    );
}

// ---- the manifest ------------------------------------------------------------------------------------

#[test]
fn block_replica_set_root_changes_per_block() {
    let first = manifest(vec![
        entry(1, 1, "set-one"),
        entry(2, 1, "set-two"),
        entry(3, 1, "set-three"),
    ]);
    let before: Vec<_> = first
        .blocks()
        .iter()
        .map(|entry| entry.leaf().expect("a leaf"))
        .collect();

    // One block copied on write.
    let second = first
        .with_block_changed(block(2), hash("set-two-copy"))
        .expect("a new manifest");
    let after: Vec<_> = second
        .blocks()
        .iter()
        .map(|entry| entry.leaf().expect("a leaf"))
        .collect();

    // Exactly one leaf moved.
    let moved: Vec<_> = before
        .iter()
        .zip(after.iter())
        .enumerate()
        .filter(|(_, (left, right))| left != right)
        .map(|(index, _)| index)
        .collect();
    assert_eq!(moved, vec![1], "a change touched more than its own block");

    // The changed block has a new set generation; the others do not.
    assert_eq!(
        second
            .blocks()
            .get(1)
            .map(|entry| entry.replica_set_generation().get()),
        Some(2)
    );
    assert_eq!(
        second
            .blocks()
            .first()
            .map(|entry| entry.replica_set_generation().get()),
        Some(1)
    );

    // The top-level root and the representation generation both moved.
    assert_ne!(
        first.block_replica_set_root(),
        second.block_replica_set_root()
    );
    assert_eq!(second.representation_generation().get(), 1);

    // Equality of roots is checked by comparing leaves, not by comparing roots.
    assert_eq!(first.same_leaves(&first), Ok(true));
    assert_eq!(second.same_leaves(&second), Ok(true));
    assert_eq!(first.same_leaves(&second), Ok(false));

    // And a block nobody has cannot be changed.
    assert!(matches!(
        first.with_block_changed(block(9), hash("nothing")),
        Err(StateRefusal::UnknownManifestBlock { .. })
    ));
}

// ---- writeback ---------------------------------------------------------------------------------------

/// One writeback, from a sealed snapshot to a published outcome.
///
/// The durability proof is obtained against the *same* manifest and the *same* objects the request
/// verified. That is not test bookkeeping: `DurabilityProof::admits` refuses a proof for another
/// payload set, so a helper that proved a different one would be testing the refusal rather than
/// the path.
/// Everything a writeback does before its compare-and-swap: seal, reserve, write, verify and make
/// durable. Split out because it is the *slow* half, and a race test that runs it inside the lock
/// it is racing for is not a race test.
fn prepare_writeback(
    tier: StateTierKind,
    persistence: tenta_memory::DurabilityClass,
) -> Result<WritebackRequest, StateRefusal> {
    let manifest = manifest(vec![entry(1, 1, "object-set")]);
    let persistent = PersistentTier::with_schema(1);
    let mut store = RecordingStore::new();
    let snapshot = SealedSnapshot::seal(
        block(1),
        ReplicaSetGeneration::from_raw(4),
        ContentGeneration::from_raw(9),
        hash("object-set"),
        objects(),
    )?;
    let request =
        WritebackRequest::from_sealed(snapshot, &tier_capability(tier, persistence), tier)?
            .reserve(manifest.canonical_hash().clone())?
            .write(&mut store)?
            .verify(&store)?;
    let proof = if request.requires_durability_proof() {
        Some(persistent.publish(&mut store, &manifest, &objects())?)
    } else {
        None
    };
    request.make_durable(proof)
}

fn run_writeback(
    tier: StateTierKind,
    persistence: tenta_memory::DurabilityClass,
    observed_set: ReplicaSetGeneration,
) -> Result<WritebackOutcome, StateRefusal> {
    prepare_writeback(tier, persistence)?.publish(
        observed_set,
        ContentGeneration::from_raw(9),
        &hash("object-set"),
    )
}

#[test]
fn writeback_lost_cas_is_not_success() {
    // Four writebacks of one block against one generation. Exactly one publishes `Clean` with the
    // sealed identity; the rest are stale. The generation is bumped by whichever wins, which is
    // what makes the others' snapshots describe something that is gone.
    //
    // The race runs on a tier whose capability declares durability. It used to run on
    // `DeviceLocal`, where every thread ended in `VolatileTierHasNoProof` and was counted as a
    // loss: nothing reached the winning branch, `published` was always zero, and `published <= 1`
    // was satisfied by nobody publishing at all.
    const WRITERS: usize = 4;
    let published = Arc::new(Mutex::new(0_usize));
    let stale = Arc::new(Mutex::new(0_usize));
    let sealed_identity = Arc::new(Mutex::new(0_usize));
    let current = Arc::new(Mutex::new(ReplicaSetGeneration::from_raw(4)));
    let barrier = Arc::new(Barrier::new(WRITERS));
    let mut handles = Vec::new();
    for _ in 0..WRITERS {
        let published = Arc::clone(&published);
        let stale = Arc::clone(&stale);
        let sealed_identity = Arc::clone(&sealed_identity);
        let current = Arc::clone(&current);
        let barrier = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            // Prepared *outside* the lock. This used to run inside it, with the guard held across
            // the whole seal/reserve/write/verify/make-durable sequence, so the four threads ran
            // strictly one after another and `published == 1` was guaranteed by the mutex rather
            // than by the compare-and-swap. The lock now covers the swap and nothing else.
            let request = prepare_writeback(
                StateTierKind::LocalPersistent,
                tenta_memory::DurabilityClass::SurvivesPowerLoss,
            )
            .expect("a prepared writeback");
            barrier.wait();
            // The compare-and-swap: read the generation, publish against it, and take it forward
            // only if this writeback was the one that matched.
            let mut generation = current.lock().unwrap_or_else(|error| error.into_inner());
            let observed = *generation;
            let outcome = request.publish(
                observed,
                ContentGeneration::from_raw(9),
                &hash("object-set"),
            );
            match outcome {
                Ok(WritebackOutcome::Published { proof }) => {
                    *generation = generation.successor().unwrap_or(observed);
                    drop(generation);
                    // The published outcome carries the proof for the exact payload set, which is
                    // what `Clean` with `ExpectedContentIdentity::Sealed` means on this path.
                    if proof.is_some() {
                        let mut sealed = sealed_identity
                            .lock()
                            .unwrap_or_else(|error| error.into_inner());
                        *sealed += 1;
                    }
                    let mut published = published.lock().unwrap_or_else(|error| error.into_inner());
                    *published += 1;
                }
                Ok(WritebackOutcome::Stale { .. }) => {
                    drop(generation);
                    let mut stale = stale.lock().unwrap_or_else(|error| error.into_inner());
                    *stale += 1;
                }
                // A refusal is a failure of the test, not a loss. Counting one as a loss is how the
                // winning branch went unexercised.
                Ok(other) => panic!("a writeback answered {other:?}"),
                Err(other) => panic!("a writeback was refused with {other:?}"),
            }
        }));
    }
    for handle in handles {
        handle.join().expect("no panic");
    }
    let published = *published.lock().unwrap_or_else(|error| error.into_inner());
    let stale = *stale.lock().unwrap_or_else(|error| error.into_inner());
    let sealed_identity = *sealed_identity
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    assert_eq!(
        published, 1,
        "{published} writebacks published against one generation"
    );
    assert_eq!(stale, WRITERS - 1);
    assert_eq!(sealed_identity, 1, "the winner published without its proof");

    // And a durable writeback that reaches the compare-and-swap with a moved generation is stale,
    // not published — checked directly rather than through the race.
    let outcome = run_writeback(
        StateTierKind::LocalPersistent,
        tenta_memory::DurabilityClass::SurvivesPowerLoss,
        ReplicaSetGeneration::from_raw(5),
    )
    .expect("an outcome");
    assert!(matches!(outcome, WritebackOutcome::Stale { .. }));
    assert!(!outcome.is_published());
    assert!(matches!(
        outcome.proof(),
        Err(StateRefusal::WritebackStale { .. })
    ));

    // The matching generation publishes, with a proof for the exact payload set.
    let outcome = run_writeback(
        StateTierKind::LocalPersistent,
        tenta_memory::DurabilityClass::SurvivesPowerLoss,
        ReplicaSetGeneration::from_raw(4),
    )
    .expect("an outcome");
    assert!(outcome.is_published());
    assert!(outcome.proof().is_ok());
}

#[test]
fn a_volatile_tier_publishes_without_a_proof() {
    // Chapter 16 gives the ordered writeback protocol for every tier, and lists the volatile ones
    // beside the durable ones. `Published` used to be unreachable for four of the six tier kinds:
    // a volatile tier could never set a proof, and `publish` refused when there was not one, so a
    // matching compare-and-swap on `DeviceLocal` answered with an error rather than a publication.
    let outcome = run_writeback(
        StateTierKind::DeviceLocal,
        tenta_memory::DurabilityClass::Volatile,
        ReplicaSetGeneration::from_raw(4),
    )
    .expect("an outcome");
    assert!(outcome.is_published());
    assert_eq!(outcome.clone(), WritebackOutcome::Published { proof: None });
    // Asking a volatile publication for a proof is still a refusal: it has nothing to prove and
    // answering with one would be answering with a claim.
    assert_eq!(outcome.proof(), Err(StateRefusal::VolatileTierHasNoProof));

    // A moved generation is still stale on a volatile tier.
    assert!(matches!(
        run_writeback(
            StateTierKind::DeviceLocal,
            tenta_memory::DurabilityClass::Volatile,
            ReplicaSetGeneration::from_raw(5),
        ),
        Ok(WritebackOutcome::Stale { .. })
    ));

    // And a durable tier that reaches `publish` without a proof is refused, which is the half of
    // the rule that must not have moved.
    let manifest = manifest(vec![entry(1, 1, "object-set")]);
    let mut store = RecordingStore::new();
    let snapshot = SealedSnapshot::seal(
        block(1),
        ReplicaSetGeneration::from_raw(4),
        ContentGeneration::from_raw(9),
        hash("object-set"),
        objects(),
    )
    .expect("a sealed snapshot");
    assert_eq!(
        WritebackRequest::from_sealed(
            snapshot,
            &tier_capability(
                StateTierKind::LocalPersistent,
                tenta_memory::DurabilityClass::SurvivesPowerLoss
            ),
            StateTierKind::LocalPersistent,
        )
        .expect("a writeback")
        .reserve(manifest.canonical_hash().clone())
        .expect("reserved")
        .write(&mut store)
        .expect("written")
        .verify(&store)
        .expect("verified")
        .make_durable(None)
        .map(|_| ()),
        Err(StateRefusal::CleanWithoutDurabilityProof)
    );
}

#[test]
fn a_cancelled_writeback_is_neither_published_nor_stale() {
    // `Cancelled` was a variant nothing constructed: there was no `cancel`, so the acceptance
    // criterion's "the rest end in `Stale` or `Cancelled`" named an outcome no run could produce
    // and the match arm that accepted it was unreachable in every actual run.
    let manifest = manifest(vec![entry(1, 1, "object-set")]);
    let mut store = RecordingStore::new();
    let snapshot = SealedSnapshot::seal(
        block(1),
        ReplicaSetGeneration::from_raw(4),
        ContentGeneration::from_raw(9),
        hash("object-set"),
        objects(),
    )
    .expect("a sealed snapshot");
    let request = WritebackRequest::from_sealed(
        snapshot,
        &tier_capability(
            StateTierKind::LocalPersistent,
            tenta_memory::DurabilityClass::SurvivesPowerLoss,
        ),
        StateTierKind::LocalPersistent,
    )
    .expect("a writeback")
    .reserve(manifest.canonical_hash().clone())
    .expect("reserved")
    .write(&mut store)
    .expect("written");

    let outcome = request.cancel();
    assert_eq!(outcome, WritebackOutcome::Cancelled);
    assert!(!outcome.is_published());
    assert_eq!(
        outcome.proof(),
        Err(StateRefusal::WritebackCancelled),
        "a cancelled writeback has no proof and says so by name"
    );
}

// ---- the write-ahead log ------------------------------------------------------------------------------

#[test]
fn wal_interrupt_at_every_point_recovers_completely() {
    let tier = PersistentTier::with_schema(1);
    let first = manifest(vec![entry(1, 1, "first")]);
    let second = manifest(vec![entry(1, 2, "second")]);

    // A complete first publication, so there is a previous manifest for recovery to find.
    let mut store = RecordingStore::new();
    tier.publish(&mut store, &first, &objects())
        .expect("the first publication");
    let baseline = store.restarted();
    let operations = store.operations().len();
    assert!(operations >= WalStep::SEQUENCE.len());

    // Interrupt after every operation of the second publication, and recover from what is left.
    let mut previous = 0_usize;
    let mut committed = 0_usize;
    for point in 0..=operations {
        let mut interrupted = baseline.restarted().interrupting_after(point);
        let answer = tier.publish(&mut interrupted, &second, &second_objects());
        if point < operations {
            assert!(
                matches!(answer, Err(StateRefusal::StoreInterrupted { .. })),
                "the store did not stop at {point}"
            );
        }

        // What a restart sees: the medium as it was left, and nothing about how it got there.
        let restarted = interrupted.restarted();
        let published = tier
            .recover_published(&restarted)
            .expect("recovery reads what is there")
            .unwrap_or_else(|| {
                panic!("recovery at {point} found nothing after a complete first publication")
            });
        let expected = if published.manifest_hash() == second.canonical_hash() {
            committed += 1;
            second_objects()
        } else if published.manifest_hash() == first.canonical_hash() {
            previous += 1;
            objects()
        } else {
            panic!("recovery at {point} found a manifest that was never published")
        };

        // The manifest recovery answers with is a pointer, and a pointer whose payload is gone is
        // the loss this layer exists to prevent. Every object the recovered manifest names is read
        // back off the medium and compared against the generation that manifest belongs to — the
        // assertion the two harnesses were missing, and the one that fails against a publication
        // that overwrites the previous generation's sealed payload in place.
        assert_eq!(
            published.objects().len(),
            expected.len(),
            "at {point} the recovered manifest does not name the whole payload set"
        );
        for (logical, bytes) in &expected {
            assert_eq!(
                tier.read_object(&restarted, &published, logical).as_ref(),
                Ok(bytes),
                "at {point} `{logical}` does not hold the bytes the recovered manifest names"
            );
        }
    }

    // Every point recovered to one of the two complete manifests, and both cases actually occurred —
    // an assertion that only ever saw one of them would be satisfied by a publication that never
    // commits.
    assert_eq!(previous + committed, operations + 1);
    assert!(
        previous > 0,
        "no interruption landed before the commit point"
    );
    assert!(
        committed > 0,
        "no interruption landed after the commit point"
    );

    // The sequence the harness walked is the declared one, and the commit point is exactly one
    // step: an assertion that the interruption points are the steps rather than an arbitrary count.
    let committing: Vec<_> = WalStep::SEQUENCE
        .into_iter()
        .filter(|step| step.is_committed())
        .collect();
    // Three steps are at or after the commit point, and the previous message here said "more than
    // one step commits" — which told a reader the opposite of what the number pins. What makes
    // "exactly one commit point" true is that those three are a *suffix*: once committed, no later
    // step un-commits.
    assert_eq!(
        committing.len(),
        3,
        "the set of steps at or after the commit point changed size"
    );
    assert_eq!(
        committing.first().copied(),
        Some(WalStep::PublishManifest),
        "the commit point moved"
    );
    assert_eq!(
        &WalStep::SEQUENCE[WalStep::SEQUENCE.len() - committing.len()..],
        committing.as_slice(),
        "the committed steps are not the tail of the sequence"
    );
}

#[test]
fn the_wal_publishes_refcounts_with_the_manifest() {
    // Chapter 16's `LocalPersistent` contract names three things one publication makes durable
    // together: "the WAL publishes prepared blocks, refcounts and the representation manifest atomically".
    // A grep for a refcount used to return nothing anywhere in this crate, so on restart nothing on
    // the medium said how many of a committed manifest's names a physical object was holding —
    // which under content addressing is not always one, and is the number a collector must have
    // before it deletes anything.
    use crate::tiering::persistent::FileBlockStore;
    use std::time::{SystemTime, UNIX_EPOCH};

    let tier = PersistentTier::with_schema(1);
    // Two logical names holding *identical* bytes, plus one holding its own. Content addressing
    // puts the first two under one physical name, so the counts here are 2 and 1 rather than three
    // ones — the case a caller reconstructing counts from a name list would get wrong.
    let mut payload = BTreeMap::new();
    payload.insert("primary".to_owned(), vec![1_u8, 2, 3, 4]);
    payload.insert("scales".to_owned(), vec![7_u8, 7]);
    payload.insert("scales-mirror".to_owned(), vec![7_u8, 7]);
    let first = manifest(vec![entry(1, 1, "first")]);

    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| since.as_nanos())
        .unwrap_or(0);
    let root = std::env::temp_dir().join(format!(
        "tentaforge-refcount-{}-{unique}",
        std::process::id()
    ));
    let mut store = FileBlockStore::open(&root).expect("a store");
    tier.publish(&mut store, &first, &payload)
        .expect("the publication");

    // Reopened directory: the counts are read off the medium, not remembered by the publisher.
    drop(store);
    let store = FileBlockStore::open(&root).expect("a store");
    let published = tier
        .recover_published(&store)
        .expect("recovery")
        .expect("a published manifest");
    let shared = published
        .object_name("scales")
        .expect("scales is bound")
        .to_owned();
    assert_eq!(
        published.object_name("scales-mirror"),
        Some(shared.as_str()),
        "identical bytes must share one physical object, or this test proves nothing"
    );
    let primary = published
        .object_name("primary")
        .expect("primary is bound")
        .to_owned();
    assert_ne!(primary, shared);
    assert_eq!(published.refcount(&shared), Some(2));
    assert_eq!(published.refcount(&primary), Some(1));
    assert_eq!(published.refcounts().len(), 2);
    // A physical name this manifest does not hold has no count at all — not zero, which a caller
    // could read as "held by nobody, delete it".
    assert_eq!(published.refcount("object.absent"), None);

    // The intent record carries them too, so the pre-commit list of prepared blocks is complete.
    let record = WalRecord::new(
        first.canonical_hash().clone(),
        vec![hash("ignored"), hash("ignored-too")],
        vec![1, 1],
        1,
    )
    .expect("a record");
    assert_eq!(tier.pending_intent(&store, &record), Ok(None));

    // And the table is checked against the map it is a table of: a body whose refcounts do not
    // count its own logical names is refused rather than handed to a collector. The last four bytes
    // of the body are the shared object's count; flipping them to 1 makes the table disagree.
    let mut body = store
        .read("manifest.current")
        .expect("a read")
        .expect("a manifest");
    let length = body.len();
    let tail = body
        .get_mut(length - 4..)
        .expect("the body ends in a count");
    tail.copy_from_slice(&1_u32.to_be_bytes());
    let mut torn = FileBlockStore::open(&root).expect("a store");
    torn.publish("manifest.current", &body).expect("installed");
    assert!(matches!(
        tier.recover_published(&torn),
        Err(StateRefusal::ManifestRefcountMismatch { .. })
    ));

    assert!(root.starts_with(std::env::temp_dir()));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_new_generation_never_writes_over_the_current_manifests_objects() {
    // The invariant the interruption harnesses observe from the outside, asserted directly against
    // the operations a publication issues. Chapter 16: "Append never overwrites a sealed block."
    // Publishing generation *n+1* used to write its payload under the caller's logical names, which
    // are exactly the names generation *n*'s manifest points at — three operations before the
    // commit point, so an interruption in that window destroyed the last exact copy of a state the
    // still-current manifest claimed to have.
    let tier = PersistentTier::with_schema(1);
    let first = manifest(vec![entry(1, 1, "first")]);
    let second = manifest(vec![entry(1, 2, "second")]);

    let mut store = RecordingStore::new();
    tier.publish(&mut store, &first, &objects())
        .expect("the first publication");
    let published = tier
        .recover_published(&store)
        .expect("recovery")
        .expect("a published manifest");
    let referenced: BTreeSet<String> = published.objects().values().cloned().collect();
    assert_eq!(referenced.len(), objects().len());

    // The second generation, on the same medium, with different bytes under the same logical names.
    let mut second_store = store.restarted();
    tier.publish(&mut second_store, &second, &second_objects())
        .expect("the second publication");
    for operation in second_store.operations() {
        let touched = match operation {
            StoreOperation::Write { name, .. }
            | StoreOperation::Publish { name, .. }
            | StoreOperation::Remove { name } => name,
            StoreOperation::Barrier => continue,
        };
        assert!(
            !referenced.contains(touched),
            "publishing a new generation issued `{}` against an object the current manifest              references",
            operation.label()
        );
    }

    // And the previous generation's bytes are still exactly where its manifest says they are, after
    // the new generation has completely committed.
    for (logical, bytes) in &objects() {
        assert_eq!(
            tier.read_object(&second_store, &published, logical)
                .as_ref(),
            Ok(bytes),
            "the previous generation's `{logical}` did not survive the next publication"
        );
    }

    // The name is the content hash, so the only write this ordering skips is one whose bytes are
    // already exactly right. Bytes under a content-addressed name that do not match it are
    // corruption, and republishing over them is a refusal rather than a repair.
    let corrupt_name = referenced
        .iter()
        .next()
        .cloned()
        .expect("a referenced object");
    let mut damaged = store.restarted();
    damaged
        .write(&corrupt_name, b"not the bytes that hash to this name")
        .expect("written");
    assert_eq!(
        tier.publish(&mut damaged, &first, &objects()).map(|_| ()),
        Err(StateRefusal::ChecksumMismatch)
    );
}

#[test]
fn wal_interrupt_at_every_point_recovers_from_a_reopened_directory() {
    // The same eleven interruption points as the in-memory harness, against a real filesystem, with
    // the store *reopened* between the interruption and the recovery. The in-memory harness's
    // "restart" is a cloned `BTreeMap`: nothing about it demonstrates that the bytes reached a
    // medium, which is what the campaign's crash-recovery rule is about.
    use crate::tiering::persistent::{FileBlockStore, InterruptingFileStore};
    use std::time::{SystemTime, UNIX_EPOCH};

    let tier = PersistentTier::with_schema(1);
    let first = manifest(vec![entry(1, 1, "first")]);
    let second = manifest(vec![entry(1, 2, "second")]);
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| since.as_nanos())
        .unwrap_or(0);
    let base = std::env::temp_dir().join(format!("tentaforge-wal-{}-{unique}", std::process::id()));

    // How many operations one publication takes, measured rather than assumed.
    let mut counting = InterruptingFileStore::open(&base.join("counting")).expect("a store");
    tier.publish(&mut counting, &first, &objects())
        .expect("the first publication");
    let operations = counting.applied();
    assert!(operations >= WalStep::SEQUENCE.len());

    let mut previous = 0_usize;
    let mut committed = 0_usize;
    let mut media = std::collections::BTreeSet::new();
    for point in 0..=operations {
        let root = base.join(format!("point-{point}"));
        {
            let mut store = InterruptingFileStore::open(&root).expect("a store");
            tier.publish(&mut store, &first, &objects())
                .expect("the first publication");
        }
        {
            let mut store = InterruptingFileStore::open(&root)
                .expect("a store")
                .interrupting_after(point);
            let answer = tier.publish(&mut store, &second, &second_objects());
            if point < operations {
                assert!(
                    matches!(answer, Err(StateRefusal::StoreInterrupted { .. })),
                    "the store did not stop at {point}"
                );
            }
        }

        // Reopened: a second `FileBlockStore::open` on the same directory, so the recovery below
        // reads the directory rather than anything the interrupted run was holding.
        let reopened = FileBlockStore::open(&root).expect("a store");
        // The filesystem, not the path: the description leads with the directory, which differs per
        // interruption point, and what has to be constant across the run is the medium.
        media.insert(
            reopened
                .description()
                .split_once(": ")
                .map_or_else(|| reopened.description(), |(_, medium)| medium.to_owned()),
        );
        let published = tier
            .recover_published(&reopened)
            .expect("recovery reads the medium")
            .unwrap_or_else(|| {
                panic!("recovery at {point} found nothing after a complete first publication")
            });
        let expected = if published.manifest_hash() == second.canonical_hash() {
            committed += 1;
            second_objects()
        } else if published.manifest_hash() == first.canonical_hash() {
            previous += 1;
            objects()
        } else {
            panic!("recovery at {point} found a manifest that was never published")
        };
        // The same pointer-to-data check as the in-memory harness, against a reopened directory:
        // the bytes come off a filesystem rather than out of a cloned map.
        for (logical, bytes) in &expected {
            assert_eq!(
                tier.read_object(&reopened, &published, logical).as_ref(),
                Ok(bytes),
                "at {point} `{logical}` does not hold the bytes the recovered manifest names"
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }
    let _ = std::fs::remove_dir_all(&base);

    assert_eq!(previous + committed, operations + 1);
    assert!(
        previous > 0,
        "no interruption landed before the commit point"
    );
    assert!(
        committed > 0,
        "no interruption landed after the commit point"
    );
    // The medium is recorded rather than assumed: an evidence run on tmpfs proves less than one on
    // a block device, and the difference has to be readable in the artefact. `!media.is_empty()`
    // was the previous assertion and it could not fail — the set takes an insert on every one of
    // the eleven iterations. What has to hold is that every point saw *the same* medium and that
    // the description names a filesystem read from `/proc/mounts` rather than the fallback.
    assert_eq!(
        media.len(),
        1,
        "the interruption points did not all run on one medium: {media:?}"
    );
    let medium = media.iter().next().cloned().unwrap_or_default();
    assert!(
        medium.contains(" on ") && medium.contains(" from "),
        "the store did not name its filesystem: {medium}"
    );
}

#[test]
fn clean_is_never_inferred_from_file_presence() {
    let tier = PersistentTier::with_schema(1);
    let mut store = RecordingStore::new();
    let bytes = vec![9_u8; 32];
    store.write("primary", &bytes).expect("written");
    let manifest_hash = hash("manifest");
    let payload_root = hash("payload-root");

    // The file is there. Without the sealed identity it is not clean.
    assert!(matches!(
        tier.admit_clean(
            &store,
            "primary",
            None,
            None,
            None,
            &manifest_hash,
            &payload_root
        ),
        Err(StateRefusal::CleanWithoutSealedIdentity)
    ));

    // With the sealed identity but no durability proof it is still not clean.
    let sealed = PersistentTier::content_hash(&bytes, "state-object-content").expect("a hash");
    let checksum = PersistentTier::checksum(&bytes).expect("a checksum");
    assert!(matches!(
        tier.admit_clean(
            &store,
            "primary",
            Some(&sealed),
            Some(&checksum),
            None,
            &manifest_hash,
            &payload_root
        ),
        Err(StateRefusal::CleanWithoutDurabilityProof)
    ));

    // And a block that is not on the medium at all is not clean either, which is the trivial half.
    assert!(matches!(
        tier.admit_clean(
            &store,
            "absent",
            Some(&sealed),
            Some(&checksum),
            None,
            &manifest_hash,
            &payload_root
        ),
        Err(StateRefusal::BlockNotOnMedium)
    ));
}

#[test]
fn checksum_and_aead_mismatch_is_corrupt_and_fail_closed() {
    let tier = PersistentTier::with_schema(1);
    let mut store = RecordingStore::new();
    let bytes = vec![1_u8, 2, 3, 4];
    store.write("primary", &bytes).expect("written");
    let sealed = PersistentTier::content_hash(&bytes, "state-object-content").expect("a hash");
    let checksum = PersistentTier::checksum(&bytes).expect("a checksum");

    // The primary is corrupted on the medium.
    store.write("primary", &[1, 2, 3, 5]).expect("corrupted");
    assert!(matches!(
        tier.admit_clean(
            &store,
            "primary",
            Some(&sealed),
            Some(&checksum),
            None,
            &hash("manifest"),
            &hash("payload")
        ),
        Err(StateRefusal::ChecksumMismatch)
    ));

    // A sidecar is corrupted: the same refusal, because the set is the unit and a sidecar that does
    // not verify makes the primary undecodable.
    let sidecar = vec![7_u8, 8];
    store.write("scales", &sidecar).expect("written");
    let sidecar_sealed =
        PersistentTier::content_hash(&sidecar, "state-object-content").expect("a hash");
    let sidecar_checksum = PersistentTier::checksum(&sidecar).expect("a checksum");
    store.write("scales", &[7, 9]).expect("corrupted");
    assert!(matches!(
        tier.admit_clean(
            &store,
            "scales",
            Some(&sidecar_sealed),
            Some(&sidecar_checksum),
            None,
            &hash("manifest"),
            &hash("payload")
        ),
        Err(StateRefusal::ChecksumMismatch)
    ));

    // A bad authentication tag: no plaintext, and the refusal names the tag rather than the data.
    let mut keys = KeyRing::new();
    let key = KeyId::new(1).expect("a key");
    keys.install(key, KeyVersion(1)).expect("installed");
    let mut cipher = KeyedDigestCipher::new();
    cipher.install(key, KeyVersion(1)).expect("key material");
    let cipher = cipher;
    let aad = aad();
    let digest = aad.encode().expect("a digest");
    let (ciphertext, tag) = cipher
        .seal(
            key,
            KeyVersion(1),
            issued_nonce(key, KeyVersion(1)),
            &digest,
            &bytes,
        )
        .expect("sealed");
    let envelope = StateAeadEnvelope::new(
        fixture_algorithm(),
        key,
        KeyVersion(1),
        crate::tiering::aead::Nonce::from_raw(1),
        digest.clone(),
        hash("not-the-tag"),
    );
    assert!(matches!(
        envelope.open(&cipher, &keys, &aad, &ciphertext),
        Err(StateRefusal::AeadTagMismatch)
    ));

    // The right tag opens it, so the refusal above is about the tag and not about the path.
    let envelope = StateAeadEnvelope::new(
        fixture_algorithm(),
        key,
        KeyVersion(1),
        crate::tiering::aead::Nonce::from_raw(1),
        digest,
        tag,
    );
    assert_eq!(
        envelope.open(&cipher, &keys, &aad, &ciphertext),
        Ok(bytes.clone())
    );
    assert_ne!(
        ciphertext, bytes,
        "the bytes on the medium are the plaintext"
    );

    // The refusals are half of the contract. The other half is what happens to the block and where
    // recovery goes: chapter 16 says a checksum or AEAD failure means `Corrupt` and fail-closed,
    // *with recovery from another correct replica or a recompute*. A test named "is_corrupt" that
    // never produced `Corrupt` was proving the first clause of the sentence and none of the rest.
    use tenta_memory::{
        BufferId, EvictionBacking, ExpectedContentIdentity, LeaseLedger, ReplicaExactness,
        StateBackingRule, StateBlockPlacement, StateBlockResidency, TransitionContext,
    };
    let buffer = BufferId::new(2).expect("a buffer");
    let mut ledger = LeaseLedger::new();
    ledger
        .record_buffer(buffer, MemorySpaceId::new(1).expect("a space"), 4_096, None)
        .expect("recorded");
    let context = TransitionContext::observed(
        None,
        ledger.observe(buffer).expect("an observation"),
        EvictionBacking::not_the_last_copy(),
    );
    let placement = StateBlockPlacement::reserved(
        block(1),
        StateReplicaId::new(1).expect("a replica"),
        ReplicaSetGeneration::from_raw(4),
        ContentGeneration::from_raw(9),
        StateTierKind::LocalPersistent,
        MemorySpaceId::new(1).expect("a space"),
    );

    let verified_replica = StateBackingRule::Replica {
        replica: StateReplicaId::new(2).expect("a replica"),
        content_generation: ContentGeneration::from_raw(9),
        exactness: ReplicaExactness::Exact,
        verified: true,
    };
    let recompute = StateBackingRule::Recompute {
        descriptor: hash("recompute"),
        deterministic: true,
    };

    for failure in [
        StateRefusal::ChecksumMismatch,
        StateRefusal::AeadTagMismatch,
        StateRefusal::KeyStateForbids {
            key,
            version: KeyVersion(1),
            state: KeyState::Destroyed,
        },
    ] {
        let (corrupt, recovery) = crate::tiering::corrupt_and_recover(
            &placement,
            failure.clone(),
            &context,
            Some(&verified_replica),
        )
        .expect("corrupt");
        assert_eq!(corrupt.residency(), StateBlockResidency::Corrupt);
        assert_eq!(
            recovery,
            crate::tiering::CorruptRecovery::OtherReplica {
                replica: StateReplicaId::new(2).expect("a replica")
            }
        );
        // No replica: the recompute rule is the other half of the sentence.
        let (_, recovery) = crate::tiering::corrupt_and_recover(
            &placement,
            failure.clone(),
            &context,
            Some(&recompute),
        )
        .expect("corrupt");
        assert_eq!(
            recovery,
            crate::tiering::CorruptRecovery::Recompute {
                descriptor: hash("recompute")
            }
        );
        // Neither: a refusal rather than an `Ok` that would mean the data is recoverable.
        assert_eq!(
            crate::tiering::corrupt_and_recover(&placement, failure.clone(), &context, None)
                .map(|(_, recovery)| recovery),
            Err(StateRefusal::NoRecoverySource)
        );
        // An unverified replica is a claim, not a copy.
        assert_eq!(
            crate::tiering::corrupt_and_recover(
                &placement,
                failure.clone(),
                &context,
                Some(&StateBackingRule::Replica {
                    replica: StateReplicaId::new(3).expect("a replica"),
                    content_generation: ContentGeneration::from_raw(9),
                    exactness: ReplicaExactness::Exact,
                    verified: false,
                }),
            )
            .map(|(_, recovery)| recovery),
            Err(StateRefusal::NoRecoverySource)
        );
        // And a non-deterministic recompute is not a reproduction. The pattern here used to be
        // `Recompute { descriptor, .. }`, so the `deterministic` flag was swallowed and this case
        // answered `Ok(Recompute)` — it told the caller the content was recoverable when running it
        // would produce different numbers under the same `StateVersion` and the same numerical
        // lineage. `EvictionBacking::admit` refuses exactly this, so one rule had two behaviours.
        let non_deterministic = StateBackingRule::Recompute {
            descriptor: hash("recompute"),
            deterministic: false,
        };
        assert_eq!(
            crate::tiering::corrupt_and_recover(
                &placement,
                failure,
                &context,
                Some(&non_deterministic),
            )
            .map(|(_, recovery)| recovery),
            Err(StateRefusal::NoRecoverySource)
        );
        // The two agree now, and the assertion says so rather than restating one of them.
        assert_eq!(
            EvictionBacking::last_exact_copy(Some(non_deterministic)).admit(),
            Err(tenta_memory::BackingRefusal::RecomputeNotDeterministic)
        );
    }

    // And a refusal that is not one of the three is handed back unchanged: marking a block bad for
    // a reason that was not about its bytes is its own defect.
    assert_eq!(
        crate::tiering::corrupt_and_recover(
            &placement,
            StateRefusal::BlockNotOnMedium,
            &context,
            Some(&recompute),
        )
        .map(|(_, recovery)| recovery),
        Err(StateRefusal::BlockNotOnMedium)
    );
    // A block that is not on the medium is not `Preparing` either: a placement that names no
    // content is refused as an identity before anything reads a byte. This call used to be a bare
    // `let _ = ...` — coverage with no claim — and the claim is the one below.
    assert!(
        !ExpectedContentIdentity::preparing().is_sealed(),
        "a preparing identity reports itself sealed"
    );
}

// ---- the associated data ------------------------------------------------------------------------------

#[test]
fn aad_field_mutation_rejects_object_set() {
    let mut keys = KeyRing::new();
    let key = KeyId::new(1).expect("a key");
    keys.install(key, KeyVersion(1)).expect("installed");
    let mut cipher = KeyedDigestCipher::new();
    cipher.install(key, KeyVersion(1)).expect("key material");
    let cipher = cipher;
    let aad = aad();
    let digest = aad.encode().expect("a digest");
    let plaintext = vec![4_u8, 5, 6];
    let (ciphertext, tag) = cipher
        .seal(
            key,
            KeyVersion(1),
            issued_nonce(key, KeyVersion(1)),
            &digest,
            &plaintext,
        )
        .expect("sealed");
    let envelope = StateAeadEnvelope::new(
        fixture_algorithm(),
        key,
        KeyVersion(1),
        crate::tiering::aead::Nonce::from_raw(1),
        digest,
        tag,
    );
    assert!(envelope.open(&cipher, &keys, &aad, &ciphertext).is_ok());

    // The table is generated from the field list. A field added to the associated data appears in
    // `FIELDS`, gets a mutation, and is therefore covered — there is no second list to update.
    // Thirteen: chapter 33's twelve plus the AEAD algorithm, which binds the ciphertext to the
    // primitive that produced it.
    assert_eq!(StateAeadAad::FIELDS.len(), 13);
    assert!(StateAeadAad::FIELDS.contains(&"aead_algorithm"));
    for field in StateAeadAad::FIELDS {
        let mutated = aad.mutate(field).expect("a mutation");
        assert_ne!(
            mutated, aad,
            "mutating {field} changed nothing; the table would pass vacuously"
        );
        match envelope.open(&cipher, &keys, &mutated, &ciphertext) {
            Err(StateRefusal::AeadAadMismatch) => {}
            other => panic!("mutating {field} did not refuse the object set: {other:?}"),
        }
    }

    // A name that is not a field is a refusal rather than a silent no-op, so a typo in a caller's
    // table cannot make a mutation look tested.
    assert!(matches!(
        aad.mutate("not-a-field"),
        Err(StateRefusal::UnknownAadField { .. })
    ));
}

#[test]
fn nonce_is_never_reused_across_restart() {
    let key = KeyId::new(1).expect("a key");
    let version = KeyVersion(1);
    let mut registry = NonceRegistry::new();
    let mut issued = Vec::new();
    let mut journal = Vec::new();
    for _ in 0..8 {
        let (nonce, record) = registry.issue(key, version).expect("a nonce");
        issued.push(nonce);
        journal.push(record);
    }

    // The restart: the registry is rebuilt from the journal and nothing else.
    let mut recovered = NonceRegistry::recovered(&journal);
    for _ in 0..8 {
        let (nonce, record) = recovered.issue(key, version).expect("a nonce");
        assert!(
            !issued.contains(&nonce),
            "{nonce:?} was issued again after the restart"
        );
        issued.push(nonce);
        journal.push(record);
    }

    // Every nonce is distinct, and a second restart from the same journal continues rather than
    // repeating.
    let unique: BTreeSet<_> = issued.iter().map(|nonce| nonce.nonce().get()).collect();
    assert_eq!(unique.len(), issued.len());
    let mut twice = NonceRegistry::recovered(&journal);
    let (next, _) = twice.issue(key, version).expect("a nonce");
    assert!(!issued.contains(&next));

    // A journal that lost its tail cannot reissue what a longer journal recorded: the registry
    // takes the highest recorded value, so a truncated journal restarts lower — which is why the
    // record is written *before* the nonce is used, not after.
    let short = NonceRegistry::recovered(&journal[..4]);
    assert!(short.highest(key, version) < recovered.highest(key, version));

    // A different key has its own space, so one key's use does not consume another's.
    let other = KeyId::new(2).expect("a key");
    let (first_of_other, _) = recovered.issue(other, version).expect("a nonce");
    assert_eq!(first_of_other.nonce().get(), 1);
}

#[test]
fn the_nonce_journal_survives_a_reopened_directory() {
    // The in-memory test above rebuilds the registry from a `Vec` in the same process, which
    // demonstrates the arithmetic and nothing about a crash. This one writes the journal through a
    // real `FileBlockStore`, drops everything, reopens the directory, and asserts that no nonce is
    // reissued — and that the sealing path is the only way to get one.
    use crate::tiering::persistent::FileBlockStore;
    use std::time::{SystemTime, UNIX_EPOCH};

    let key = KeyId::new(1).expect("a key");
    let version = KeyVersion(1);
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| since.as_nanos())
        .unwrap_or(0);
    let root =
        std::env::temp_dir().join(format!("tentaforge-nonce-{}-{unique}", std::process::id()));

    let mut issued = BTreeSet::new();
    for _ in 0..3 {
        // Each pass is a process: open the store, open the registry off it, issue, drop everything.
        let mut store = FileBlockStore::open(&root).expect("a store");
        let mut registry =
            crate::tiering::aead::PersistentNonceRegistry::open(&store).expect("a registry");
        for _ in 0..4 {
            let nonce = registry.issue(&mut store, key, version).expect("a nonce");
            assert!(
                issued.insert(nonce.nonce().get()),
                "{nonce:?} was issued again after a restart"
            );
        }
    }
    assert_eq!(issued.len(), 12);

    // A fourth open sees the whole history, not the last pass's.
    let store = FileBlockStore::open(&root).expect("a store");
    let recovered =
        crate::tiering::aead::PersistentNonceRegistry::open(&store).expect("a registry");
    assert_eq!(recovered.highest(key, version), 12);
    // And another key has its own space.
    assert_eq!(recovered.highest(KeyId::new(2).expect("a key"), version), 0);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_sealed_envelope_names_its_primitive_and_its_issued_nonce() {
    // Two holes closed at once. The envelope had no algorithm field at all, so a ciphertext sealed
    // under one primitive could be handed to another; and `StateAeadEnvelope::new` took any `Nonce`
    // a caller invented, so the registry that keeps `(key, version, nonce)` unique was a helper
    // nothing had to use.
    let mut keys = KeyRing::new();
    let key = KeyId::new(1).expect("a key");
    keys.install(key, KeyVersion(1)).expect("installed");
    let mut cipher = KeyedDigestCipher::new();
    cipher.install(key, KeyVersion(1)).expect("key material");
    let cipher = cipher;
    let aad = aad();
    let plaintext = vec![7_u8, 7, 7];

    let mut store = RecordingStore::new();
    let mut nonces =
        crate::tiering::aead::PersistentNonceRegistry::open(&store).expect("a registry");
    let (first, first_ciphertext) = StateAeadEnvelope::sealed(
        &cipher,
        &keys,
        &mut nonces,
        &mut store,
        key,
        KeyVersion(1),
        &aad,
        &plaintext,
    )
    .expect("sealed");
    let (second, _) = StateAeadEnvelope::sealed(
        &cipher,
        &keys,
        &mut nonces,
        &mut store,
        key,
        KeyVersion(1),
        &aad,
        &plaintext,
    )
    .expect("sealed");
    assert_ne!(
        first.nonce(),
        second.nonce(),
        "two seals under one key reused a nonce"
    );
    assert_eq!(first.algorithm(), &fixture_algorithm());
    assert!(first.open(&cipher, &keys, &aad, &first_ciphertext).is_ok());
    // The journal reached the store, before the nonce was used, and it is at the generation the
    // two seals installed: the name carries the generation, because the exclusion is the name
    // being free.
    assert_eq!(nonces.generation(), 2);
    assert!(
        crate::tiering::persistent::BlockStore::read(
            &store,
            &format!(
                "{}.{}",
                crate::tiering::aead::NONCE_JOURNAL_NAME,
                nonces.generation()
            )
        )
        .expect("a read")
        .is_some()
    );

    // The same bytes under a different primitive's envelope are refused before the tag is asked
    // about, and the algorithm is bound into the associated data as well, so it cannot be edited
    // beside the ciphertext.
    let other = crate::tiering::aead::AeadAlgorithmId::new("another-aead", 1).expect("an id");
    assert!(matches!(
        StateAeadEnvelope::new(
            other,
            key,
            KeyVersion(1),
            first.nonce(),
            first.aad_digest().clone(),
            first.tag().clone(),
        )
        .open(&cipher, &keys, &aad, &first_ciphertext),
        Err(StateRefusal::AeadAlgorithmMismatch { .. })
    ));

    // Associated data naming a primitive the cipher is not is refused at seal time too.
    let mismatched = aad.mutate("aead_algorithm").expect("a mutation");
    assert!(matches!(
        StateAeadEnvelope::sealed(
            &cipher,
            &keys,
            &mut nonces,
            &mut store,
            key,
            KeyVersion(1),
            &mismatched,
            &plaintext,
        ),
        Err(StateRefusal::AeadAlgorithmMismatch { .. })
    ));
}

// ---- keys -------------------------------------------------------------------------------------------

#[test]
fn a_crypto_erased_key_stays_destroyed_across_a_reopened_directory() {
    // The ring used to be three maps in memory, so crypto-erase had the lifetime of one process: a
    // reopened directory came back with a destroyed key reading `Active`, and the audit of the
    // destruction was gone. The nonce journal was made crash-safe in round 2 and the ring beside it
    // was not.
    use crate::tiering::aead::PersistentKeyRing;
    use crate::tiering::persistent::FileBlockStore;
    use std::time::{SystemTime, UNIX_EPOCH};

    let key = KeyId::new(1).expect("a key");
    let held = KeyId::new(2).expect("a key");
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| since.as_nanos())
        .unwrap_or(0);
    let root =
        std::env::temp_dir().join(format!("tentaforge-keys-{}-{unique}", std::process::id()));

    {
        let mut store = FileBlockStore::open(&root).expect("a store");
        let mut ring = PersistentKeyRing::open(&store).expect("a ring");
        ring.install(&mut store, key, KeyVersion(1))
            .expect("installed");
        ring.install(&mut store, held, KeyVersion(1))
            .expect("installed");
        // A retention hold, taken before the restart, on a key nothing has destroyed.
        ring.hold(&mut store, held, KeyVersion(1), KeyHold::Retention)
            .expect("held");
        ring.crypto_erase(&mut store, key, KeyVersion(1))
            .expect("erased");
    }

    // A second process: nothing of the first is in memory.
    let mut store = FileBlockStore::open(&root).expect("a store");
    let mut reopened = PersistentKeyRing::open(&store).expect("a ring");
    assert_eq!(
        reopened.ring().state(key, KeyVersion(1)),
        Some(KeyState::Destroyed),
        "a cryptographically erased key came back usable"
    );
    assert!(matches!(
        reopened.ring().admit_read(key, KeyVersion(1)),
        Err(StateRefusal::KeyStateForbids {
            state: KeyState::Destroyed,
            ..
        })
    ));
    assert!(matches!(
        reopened.transition(&mut store, key, KeyVersion(1), KeyState::Active),
        Err(StateRefusal::KeyLifecycleOutOfOrder { .. })
    ));

    // And the hold survived too: a checkpoint or a retention hold that outlives the process still
    // stops a destruction, which is the half a restart would otherwise silently drop.
    assert!(matches!(
        reopened.crypto_erase(&mut store, held, KeyVersion(1)),
        Err(StateRefusal::KeyStillHeld {
            hold: KeyHold::Retention,
            ..
        })
    ));
    reopened
        .release(&mut store, held, KeyVersion(1), KeyHold::Retention)
        .expect("released");
    reopened
        .crypto_erase(&mut store, held, KeyVersion(1))
        .expect("erased");

    let _ = std::fs::remove_dir_all(&root);
}

/// The associated data of [`aad`], bound to a given key rather than to key 1.
fn aad_for(key: KeyId) -> StateAeadAad {
    StateAeadAad::new(
        TenantId::new(7).expect("a tenant"),
        SecurityScopeId::new(11).expect("a scope"),
        StateId::new(1).expect("a state"),
        block(1),
        StateRange::of(0, 16).expect("a range"),
        StateVersion::from_raw(4),
        StateEncodingInstanceId::from_hash(hash("instance")),
        NumericalLineage::exact().root().expect("a root"),
        1,
        key,
        KeyVersion(1),
        hash("plaintext-object-set"),
        fixture_algorithm(),
    )
}

#[test]
fn sealing_under_a_retiring_key_is_refused() {
    // Chapter 33: "A new write uses only `Active`". `KeyRing::admit_write` encoded that rule
    // and had **zero** production call sites — `StateAeadEnvelope::sealed`, the only sealing entry
    // point in this crate, took no ring and consulted no key state. A key already decided to be
    // retired still sealed new object sets, because the cipher keeps its material until it is told
    // to forget it and nothing else was asked. The retention and crypto-erase accounting built on
    // top of that lifecycle was therefore accounting for object sets it did not know existed.
    //
    // The table is generated from `KeyState::ALL`, so a state added to the lifecycle is covered
    // here without anyone remembering to add a case: a guard that only knows one forbidden state is
    // the same defect one variant along.
    for state in KeyState::ALL {
        let key = KeyId::new(u64::from(state.rank()) + 1).expect("a key");
        let mut keys = KeyRing::new();
        keys.install(key, KeyVersion(1)).expect("installed");
        if state != KeyState::Active {
            keys.transition(key, KeyVersion(1), state)
                .expect("a forward move");
        }
        assert_eq!(keys.state(key, KeyVersion(1)), Some(state));

        let mut cipher = KeyedDigestCipher::new();
        cipher.install(key, KeyVersion(1)).expect("key material");
        let cipher = cipher;
        let mut store = RecordingStore::new();
        let mut nonces =
            crate::tiering::aead::PersistentNonceRegistry::open(&store).expect("a registry");
        let answer = StateAeadEnvelope::sealed(
            &cipher,
            &keys,
            &mut nonces,
            &mut store,
            key,
            KeyVersion(1),
            &aad_for(key),
            &[7_u8, 7, 7],
        );

        if state.admits_write() {
            assert!(answer.is_ok(), "{state} refused a seal it must admit");
            assert_eq!(
                nonces.highest(key, KeyVersion(1)),
                1,
                "an admitted seal did not issue its nonce"
            );
        } else {
            assert!(
                matches!(
                    answer.map(|_| ()),
                    Err(StateRefusal::KeyStateForbids { state: refused, .. }) if refused == state
                ),
                "{state} sealed a new object set"
            );
            // The refusal lands before the nonce is issued. A guard placed after it would burn a
            // nonce on every refused seal, and the nonce space is the one thing this module exists
            // to keep exact.
            assert_eq!(
                nonces.highest(key, KeyVersion(1)),
                0,
                "a refused seal consumed a nonce"
            );
        }
    }

    // Exactly one of the four states admits a write, so the loop above is not a table of four
    // identical cases — and if a later state were added as writable, this number would have to move
    // deliberately.
    assert_eq!(
        KeyState::ALL
            .into_iter()
            .filter(|state| state.admits_write())
            .count(),
        1,
        "more than one key state admits a new write"
    );

    // And a key the ring has never heard of is refused rather than treated as absent policy.
    let unknown = KeyId::new(99).expect("a key");
    let mut cipher = KeyedDigestCipher::new();
    cipher
        .install(unknown, KeyVersion(1))
        .expect("key material");
    let cipher = cipher;
    let mut store = RecordingStore::new();
    let mut nonces =
        crate::tiering::aead::PersistentNonceRegistry::open(&store).expect("a registry");
    assert!(matches!(
        StateAeadEnvelope::sealed(
            &cipher,
            &KeyRing::new(),
            &mut nonces,
            &mut store,
            unknown,
            KeyVersion(1),
            &aad_for(unknown),
            &[7_u8, 7, 7],
        )
        .map(|_| ()),
        Err(StateRefusal::UnknownKey { .. })
    ));
    assert_eq!(nonces.highest(unknown, KeyVersion(1)), 0);
}

#[test]
fn the_key_lifecycle_has_four_states_and_all_four_are_reachable() {
    // `DecryptOnly` and `Retiring` were constructed nowhere in the workspace, tests included: the
    // ring only ever moved `Active -> Destroyed`, so two of the four states chapter 33 names had
    // never been evaluated and the scope sentence "recovery may read through `DecryptOnly`" had no
    // witness.
    //
    // The order is also declared now rather than inferred from the order the variants happen to be
    // written in — `transition` used to compare the derived `Ord`.
    for (index, state) in KeyState::ALL.into_iter().enumerate() {
        assert_eq!(
            usize::from(state.rank()),
            index,
            "{state} is not at its own rank"
        );
        assert_eq!(KeyState::from_rank(state.rank()), Ok(state));
    }
    assert!(matches!(
        KeyState::from_rank(9),
        Err(StateRefusal::UnknownVariant { .. })
    ));

    // Every state, forwards only, and what each one admits.
    let key = KeyId::new(1).expect("a key");
    let mut keys = KeyRing::new();
    keys.install(key, KeyVersion(1)).expect("installed");
    assert!(keys.admit_write(key, KeyVersion(1)).is_ok());

    keys.transition(key, KeyVersion(1), KeyState::DecryptOnly)
        .expect("active to decrypt-only");
    assert!(
        keys.admit_read(key, KeyVersion(1)).is_ok(),
        "recovery cannot read through a decrypt-only key"
    );
    assert!(matches!(
        keys.admit_write(key, KeyVersion(1)),
        Err(StateRefusal::KeyStateForbids {
            state: KeyState::DecryptOnly,
            ..
        })
    ));

    keys.transition(key, KeyVersion(1), KeyState::Retiring)
        .expect("decrypt-only to retiring");
    assert!(keys.admit_read(key, KeyVersion(1)).is_ok());
    assert!(keys.admit_write(key, KeyVersion(1)).is_err());
    // Backwards is refused from every state, not only from `Destroyed`.
    assert!(matches!(
        keys.transition(key, KeyVersion(1), KeyState::DecryptOnly),
        Err(StateRefusal::KeyLifecycleOutOfOrder {
            from: KeyState::Retiring,
            to: KeyState::DecryptOnly
        })
    ));

    // Each of the four hold kinds blocks a destruction, and the first one outstanding is the one
    // reported. `HandoffProof` had no constructor anywhere, so its branch of `first_held` had never
    // run.
    for hold in [
        KeyHold::Lease,
        KeyHold::Checkpoint,
        KeyHold::HandoffProof,
        KeyHold::Retention,
    ] {
        keys.hold(key, KeyVersion(1), hold).expect("held");
        match keys.crypto_erase(key, KeyVersion(1)) {
            Err(StateRefusal::KeyStillHeld { hold: reported, .. }) => {
                assert_eq!(reported, hold, "the wrong hold was reported");
            }
            other => panic!("a held key was destroyed: {other:?}"),
        }
        keys.release(key, KeyVersion(1), hold).expect("released");
    }
    keys.crypto_erase(key, KeyVersion(1)).expect("erased");
    assert_eq!(keys.state(key, KeyVersion(1)), Some(KeyState::Destroyed));
    assert!(keys.admit_read(key, KeyVersion(1)).is_err());
}

#[test]
fn crypto_erase_makes_object_set_unreadable() {
    let mut keys = KeyRing::new();
    let key = KeyId::new(1).expect("a key");
    keys.install(key, KeyVersion(1)).expect("installed");
    let mut cipher = KeyedDigestCipher::new();
    cipher.install(key, KeyVersion(1)).expect("key material");
    let aad = aad();
    let digest = aad.encode().expect("a digest");
    let plaintext = vec![1_u8, 2, 3];
    let (ciphertext, tag) = cipher
        .seal(
            key,
            KeyVersion(1),
            issued_nonce(key, KeyVersion(1)),
            &digest,
            &plaintext,
        )
        .expect("sealed");
    let envelope = StateAeadEnvelope::new(
        fixture_algorithm(),
        key,
        KeyVersion(1),
        crate::tiering::aead::Nonce::from_raw(1),
        digest,
        tag.clone(),
    );
    assert!(envelope.open(&cipher, &keys, &aad, &ciphertext).is_ok());

    // A key something still holds cannot be destroyed: destroying it would make live data
    // unreadable, which is a loss rather than an erase.
    keys.hold(key, KeyVersion(1), KeyHold::Checkpoint)
        .expect("held");
    assert!(matches!(
        keys.crypto_erase(key, KeyVersion(1)),
        Err(StateRefusal::KeyStillHeld { .. })
    ));
    keys.release(key, KeyVersion(1), KeyHold::Checkpoint)
        .expect("released");

    // Destroyed: the ring refuses the read and the implementation has nothing to open with. Both,
    // because either alone would be a flag rather than an absence.
    //
    // The bytes, not a flag. The cipher used to hold a `BTreeSet` of destroyed pairs and derive its
    // keystream arithmetically from the key's identity, so there was no material anywhere for
    // `forget` to destroy and every refusal below was a boolean being read. It now holds material
    // drawn per key from a per-instance source, and this is the byte-level claim: there are bytes
    // before, there are none after, and reinstalling produces different ones — so what the
    // destroyed key sealed cannot be recovered by reinstalling it.
    let before = cipher
        .material(key, KeyVersion(1))
        .expect("the key has material");
    assert_ne!(before, [0_u8; 32], "the material is all zeroes");

    keys.crypto_erase(key, KeyVersion(1)).expect("erased");
    cipher.forget(key, KeyVersion(1));
    assert_eq!(
        cipher.material(key, KeyVersion(1)),
        None,
        "the cipher still holds material for a destroyed key"
    );
    assert_eq!(keys.state(key, KeyVersion(1)), Some(KeyState::Destroyed));
    assert!(matches!(
        envelope.open(&cipher, &keys, &aad, &ciphertext),
        Err(StateRefusal::KeyStateForbids { .. })
    ));

    // That assertion alone proves only the ring: `StateAeadEnvelope::open` asks the ring first and
    // returns before the cipher is ever invoked, so removing `cipher.forget` above would not change
    // its outcome. The second layer is asserted here by calling the cipher directly, past the ring,
    // with a ring that still says `Active` — which is exactly the situation a ring that was rolled
    // back or never persisted would produce.
    let mut still_active = KeyRing::new();
    still_active.install(key, KeyVersion(1)).expect("installed");
    let refusal_past_the_ring = StateAeadEnvelope::new(
        fixture_algorithm(),
        key,
        KeyVersion(1),
        crate::tiering::aead::Nonce::from_raw(1),
        aad.encode().expect("a digest"),
        tag.clone(),
    )
    .open(&cipher, &still_active, &aad, &ciphertext);
    assert_eq!(
        still_active.state(key, KeyVersion(1)),
        Some(KeyState::Active),
        "the second ring has to say the key is usable, or the ring is doing the refusing again"
    );
    assert!(
        matches!(
            refusal_past_the_ring,
            Err(StateRefusal::KeyMaterialAbsent { .. })
        ),
        "a ring that says the key is active still opened it: {refusal_past_the_ring:?}"
    );
    // And the cipher refuses to seal with it too, so the erase is not a read-only flag.
    assert!(matches!(
        crate::tiering::aead::StateAeadCipher::seal(
            &cipher,
            key,
            KeyVersion(1),
            issued_nonce(key, KeyVersion(1)),
            &aad.encode().expect("a digest"),
            &plaintext,
        ),
        Err(StateRefusal::KeyMaterialAbsent { .. })
    ));

    // Reinstalling the same key id and version does not bring the data back: the material is drawn
    // fresh, so the ciphertext the destroyed key produced no longer authenticates. That is the
    // property crypto-erase is for, and a keystream derived from the key's *identity* could not
    // have it — reinstalling would have reproduced the same bytes.
    let mut reinstalled = KeyedDigestCipher::new();
    reinstalled
        .install(key, KeyVersion(1))
        .expect("key material");
    assert_ne!(
        reinstalled.material(key, KeyVersion(1)),
        Some(before),
        "reinstalling reproduced the destroyed material"
    );
    assert!(matches!(
        StateAeadEnvelope::new(
            fixture_algorithm(),
            key,
            KeyVersion(1),
            crate::tiering::aead::Nonce::from_raw(1),
            aad.encode().expect("a digest"),
            tag.clone(),
        )
        .open(&reinstalled, &still_active, &aad, &ciphertext),
        Err(StateRefusal::AeadTagMismatch)
    ));

    // There is no way back, and the erase is audited.
    assert!(matches!(
        keys.transition(key, KeyVersion(1), KeyState::Active),
        Err(StateRefusal::KeyLifecycleOutOfOrder { .. })
    ));
    let audit = keys.audit();
    assert_eq!(audit.len(), 1);
    assert_eq!(
        audit.first().map(crate::tiering::aead::KeyAuditEntry::to),
        Some(KeyState::Destroyed)
    );

    // A new write needs an active key; a destroyed one refuses that too.
    assert!(matches!(
        keys.admit_write(key, KeyVersion(1)),
        Err(StateRefusal::KeyStateForbids { .. })
    ));
}

#[test]
fn discard_is_not_a_deletion_proof() {
    let tier = PersistentTier::with_schema(1);
    let mut store = RecordingStore::new();
    store.write("primary", &[1, 2, 3]).expect("written");

    // Discard answers with nothing. Not a proof, not a receipt — the unit type.
    let answer: Result<(), StateRefusal> = tier.discard(&mut store, "primary");
    assert_eq!(answer, Ok(()));

    // Structural: no function in the persistent module returns a proof from a discard, and there is
    // exactly one function in it that produces a `DurabilityProof` at all.
    let source = include_str!("tiering/persistent.rs");
    let code: String = source
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .map(|line| line.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");
    let producing: Vec<_> = code
        .match_indices("-> StateResult<DurabilityProof>")
        .collect();
    assert_eq!(
        producing.len(),
        1,
        "more than one function produces a durability proof"
    );
    // And the one that does is `publish`, which is the sequence with the barriers in it. This used
    // to be checked by comparing byte offsets — `assert_ne!(discard_at, proof_at)` compares the
    // positions of two distinct substrings and cannot fail, and
    // `proof_at < discard_at.max(proof_at + 1)` is a tautology for every input. The name is read
    // off the signature instead, so a proof moved onto another function fails here.
    let proof_at = producing
        .first()
        .map(|(index, _)| *index)
        .unwrap_or_default();
    let signature_at = code[..proof_at]
        .rfind("pub fn ")
        .expect("a function declaration precedes the return type");
    let producer: String = code[signature_at + "pub fn ".len()..]
        .chars()
        .take_while(|character| character.is_alphanumeric() || *character == '_')
        .collect();
    assert_eq!(
        producer, "publish",
        "the durability proof is produced by `{producer}`"
    );
    // `discard` is in this module and produces nothing: its signature is read and checked rather
    // than assumed absent, because "there is only one producer" is a claim about the whole file and
    // this is a claim about the function the rule is named after.
    let discard_at = code.find("pub fn discard").expect("discard is here");
    let discard_signature = &code[discard_at..][..code[discard_at..]
        .find('{')
        .expect("the discard signature ends")];
    assert!(
        !discard_signature.contains("DurabilityProof"),
        "discard produces a durability proof: {discard_signature}"
    );

    // The bytes are gone from this store, and that is all discard claims: the medium may still hold
    // them, which is why it proves nothing.
    assert_eq!(store.read("primary"), Ok(None));
}

// ---- leases, eviction and the collector ------------------------------------------------------------------

#[test]
fn stale_callback_cannot_publish_placement() {
    // A writeback sealed at one set generation, publishing after the generation moved. This is the
    // callback of a placement that is no longer current, and it is refused by comparing the exact
    // generations rather than by asking whether anything looks wrong.
    let outcome = run_writeback(
        StateTierKind::LocalPersistent,
        tenta_memory::DurabilityClass::SurvivesPowerLoss,
        ReplicaSetGeneration::from_raw(7),
    )
    .expect("an outcome");
    match outcome {
        WritebackOutcome::Stale { expected, observed } => {
            assert_eq!(expected.get(), 4);
            assert_eq!(observed.get(), 7);
        }
        other => panic!("a stale callback published: {other:?}"),
    }
}

#[test]
fn gc_waits_for_every_reference_class() {
    let object_set = hash("object-set");
    // The set's objects, so a deletion can be checked against the medium rather than against a map
    // size: the primary, one sidecar and one dependency.
    let names = || {
        vec![
            "primary".to_owned(),
            "scales".to_owned(),
            "calibration".to_owned(),
        ]
    };
    let stocked = || {
        let mut store = RecordingStore::new();
        for name in names() {
            crate::tiering::persistent::BlockStore::write(&mut store, &name, &[1_u8, 2, 3])
                .expect("written");
        }
        store
    };

    for class in ReferenceClass::ALL {
        let mut store = stocked();
        let mut collector = GarbageCollector::new();
        collector.track(
            &object_set,
            TrackedObjectSet::new(ReferenceCounts::none().with(class, 1), names()),
        );
        match collector.admit_delete(&object_set) {
            Err(StateRefusal::ObjectSetStillReferenced { class: named }) => {
                assert_eq!(named, class);
            }
            other => panic!("{class} did not stop the deletion: {other:?}"),
        }
        assert!(matches!(
            collector.delete(&mut store, &object_set),
            Err(StateRefusal::ObjectSetStillReferenced { .. })
        ));
        // Refused, and nothing was removed: a refusal that had already deleted half the set would
        // be worse than one that deleted all of it.
        for name in names() {
            assert!(
                crate::tiering::persistent::BlockStore::read(&store, &name)
                    .expect("a read")
                    .is_some(),
                "{name} was removed by a refused deletion"
            );
        }

        // Dropping that one reference is what releases it, and nothing else.
        collector
            .unreference(&object_set, class)
            .expect("unreferenced");
        collector.delete(&mut store, &object_set).expect("deleted");
        assert_eq!(collector.tracked(), 0);
        // And now the bytes are gone — the primary, the sidecar and the dependency, all three.
        for name in names() {
            assert_eq!(
                crate::tiering::persistent::BlockStore::read(&store, &name).expect("a read"),
                None,
                "{name} survived the collection"
            );
        }
    }

    // All seven at once: the collector names the first in the checking order, so an operator
    // clearing them one at a time is told the next one each time.
    let mut store = stocked();
    let mut collector = GarbageCollector::new();
    let mut counts = ReferenceCounts::none();
    for class in ReferenceClass::ALL {
        counts = counts.with(class, 1);
    }
    collector.track(&object_set, TrackedObjectSet::new(counts, names()));
    for class in ReferenceClass::ALL {
        match collector.admit_delete(&object_set) {
            Err(StateRefusal::ObjectSetStillReferenced { class: named }) => {
                assert_eq!(named, class, "the classes are not cleared in order");
            }
            other => panic!("the collector admitted a held set: {other:?}"),
        }
        collector
            .unreference(&object_set, class)
            .expect("unreferenced");
    }
    collector.delete(&mut store, &object_set).expect("deleted");
    for name in names() {
        assert_eq!(
            crate::tiering::persistent::BlockStore::read(&store, &name).expect("a read"),
            None
        );
    }

    // An object set the collector never saw is a refusal rather than a silent success: deleting
    // something nobody tracks is how a reference nobody recorded gets ignored.
    assert!(matches!(
        collector.delete(&mut store, &hash("untracked")),
        Err(StateRefusal::UnknownObjectSet)
    ));
}

#[test]
fn lease_blocks_eviction_and_generation_change() {
    use tenta_memory::{
        BufferId, EvictionBacking, ExpectedContentIdentity, LeaseLedger, MemoryRefusal,
        StateBlockPlacement, StateBlockResidency, TransitionContext,
    };
    use tenta_tensor::AccessMode;

    // A placement holding clean bytes, and a ledger in which its buffer is leased.
    let buffer = BufferId::new(1).expect("a buffer");
    let mut ledger = LeaseLedger::new();
    ledger
        .record_buffer(buffer, MemorySpaceId::new(1).expect("a space"), 4_096, None)
        .expect("recorded");
    let event = ledger.open_event().expect("an event");
    let lease = ledger
        .take_lease(buffer, AccessMode::ReadOnly, &[event])
        .expect("a lease");
    let observation = ledger.observe(buffer).expect("an observation");

    let placement = StateBlockPlacement::reserved(
        block(1),
        StateReplicaId::new(1).expect("a replica"),
        ReplicaSetGeneration::from_raw(4),
        ContentGeneration::from_raw(9),
        StateTierKind::DeviceLocal,
        MemorySpaceId::new(1).expect("a space"),
    );

    // The placement has to be `Clean` before an eviction is even a legal transition. Attempting it
    // from `Reserved` fails as an illegal transition and the lease guard is never evaluated — which
    // is what the previous version of this test did, with an assertion loose enough to accept
    // either refusal and therefore unable to tell which one it got.
    // The seal's three components each have their own schema domain, so a hash taken in the wrong
    // one is refused: that is `tenta-memory`'s guard against a `Clean` block with nothing behind it.
    let in_domain = |domain: &str, label: &str| {
        let mut writer = CanonicalWriter::new();
        writer.text(label);
        writer
            .hash(SchemaId::new(domain, 1).expect("a schema"))
            .expect("a hash")
    };
    let sealed = ExpectedContentIdentity::seal(
        in_domain("state-block-content", "content"),
        in_domain("state-block-checksum", "checksum"),
        in_domain("state-block-object-set", "object-set"),
    )
    .expect("a seal");
    let free = TransitionContext::observed(
        None,
        ledger.observe(buffer).expect("an observation"),
        EvictionBacking::not_the_last_copy(),
    );
    let clean = placement
        .transition(
            StateBlockResidency::Loading {
                transfer: tenta_memory::TransferId::ONE,
            },
            ExpectedContentIdentity::preparing(),
            &free,
        )
        .expect("loading")
        .transition(StateBlockResidency::Clean, sealed.clone(), &free)
        .expect("clean");

    // Now the eviction: legal as a transition, refused by the lease guard, and asserted as exactly
    // that refusal.
    let context =
        TransitionContext::observed(None, observation, EvictionBacking::not_the_last_copy());
    match clean.transition(
        StateBlockResidency::Evicting {
            transfer: tenta_memory::TransferId::ONE,
        },
        ExpectedContentIdentity::preparing(),
        &context,
    ) {
        Err(MemoryRefusal::TransitionGuardUnsatisfied { guard, .. }) => assert_eq!(
            guard,
            tenta_memory::TransitionGuard::NoActiveLease,
            "the eviction was refused by something other than the lease"
        ),
        other => panic!("an eviction under a live lease was admitted: {other:?}"),
    }

    // With the lease gone the same transition is admitted, so the refusal above was the lease and
    // not the shape of the call.
    ledger.complete_event(event).expect("completed");
    ledger.release_lease(lease.id()).expect("released");
    let released = TransitionContext::observed(
        None,
        ledger.observe(buffer).expect("an observation"),
        EvictionBacking::not_the_last_copy(),
    );
    assert!(
        clean
            .transition(
                StateBlockResidency::Evicting {
                    transfer: tenta_memory::TransferId::ONE,
                },
                ExpectedContentIdentity::preparing(),
                &released,
            )
            .is_ok()
    );

    // The generation half. It used to say it was unprovable, because
    // `StateBlockPlacement::with_next_set_generation` was a public value transform taking no ledger
    // — so it could not refuse — and the routing pointed at "the owner of `tenta-memory`", which is
    // item two of this card's own `code_scope`. The fix was not a guard on a boolean that is true
    // for every allocated block: it was removing the public path. `with_next_set_generation` is
    // `pub(crate)` now, so from this crate there is no expression that advances a placement
    // generation at all, and the line that used to call it does not compile.
    //
    // Two proofs replace it, both in `tenta-memory` because that is where the manager and its
    // ledger live: the `compile_fail` doctest `a_generation_is_advanced_by_the_manager` pins the
    // visibility, and `the_manager_reads_the_lease_guard_off_its_own_ledger` now asserts that a
    // publication the lease guard refuses leaves the generation exactly where it was, and that the
    // same publication advances it once the lease is gone.
    assert_eq!(clean.set_generation().get(), 4, "the placement moved");
}

#[test]
fn last_exact_copy_is_not_evicted() {
    use tenta_memory::{BackingRefusal, EvictionBacking, ReplicaExactness, StateBackingRule};

    // The last exact copy with nothing behind it: refused, and the refusal names the absence of a
    // rule rather than saying "cannot evict".
    let unbacked = EvictionBacking {
        last_exact_copy: true,
        rule: None,
    };
    assert_eq!(unbacked.admit(), Err(BackingRefusal::NoRule));

    // A lossy replica is not backing. This is the one that looks like backing and is not: there is
    // another copy, and it does not hold these numbers.
    let lossy = EvictionBacking {
        last_exact_copy: true,
        rule: Some(StateBackingRule::Replica {
            replica: StateReplicaId::new(2).expect("a replica"),
            content_generation: ContentGeneration::from_raw(9),
            exactness: ReplicaExactness::Lossy,
            verified: true,
        }),
    };
    assert!(
        lossy.admit().is_err(),
        "a lossy replica was taken as backing"
    );

    // An exact replica nobody verified is not backing either: "there is another copy" is a claim.
    let unverified = EvictionBacking {
        last_exact_copy: true,
        rule: Some(StateBackingRule::Replica {
            replica: StateReplicaId::new(2).expect("a replica"),
            content_generation: ContentGeneration::from_raw(9),
            exactness: ReplicaExactness::Exact,
            verified: false,
        }),
    };
    assert!(unverified.admit().is_err());

    // A verified exact replica is, and so is a deterministic recompute.
    let verified = EvictionBacking {
        last_exact_copy: true,
        rule: Some(StateBackingRule::Replica {
            replica: StateReplicaId::new(2).expect("a replica"),
            content_generation: ContentGeneration::from_raw(9),
            exactness: ReplicaExactness::Exact,
            verified: true,
        }),
    };
    assert_eq!(verified.admit(), Ok(()));
    let recompute = EvictionBacking {
        last_exact_copy: true,
        rule: Some(StateBackingRule::Recompute {
            descriptor: hash("recompute"),
            deterministic: true,
        }),
    };
    assert_eq!(recompute.admit(), Ok(()));

    // A non-deterministic recompute is not backing: running it again may not produce these numbers.
    let unreliable = EvictionBacking {
        last_exact_copy: true,
        rule: Some(StateBackingRule::Recompute {
            descriptor: hash("recompute"),
            deterministic: false,
        }),
    };
    assert!(unreliable.admit().is_err());

    // And a copy that is not the last one needs nothing at all.
    assert_eq!(EvictionBacking::not_the_last_copy().admit(), Ok(()));

    // The manifest's own recompute descriptor carries the same distinction, so a manifest cannot
    // claim backing that the memory runtime would refuse.
    let descriptor =
        crate::tiering::manifest::DeterministicRecomputeDescriptor::new(hash("recompute"), false);
    assert!(!descriptor.deterministic());
}

// ---- structure --------------------------------------------------------------------------------------

#[test]
fn the_wal_sequence_is_one_list() {
    // The steps, the interruption points and the commit point all come from `WalStep::SEQUENCE`. A
    // step added there is walked by the harness because the harness walks the operations the
    // sequence produces, and a commit point moved shows up as the assertion in the crash test.
    assert_eq!(WalStep::SEQUENCE.len(), 9);
    let mut seen = BTreeSet::new();
    for step in WalStep::SEQUENCE {
        assert!(seen.insert(step.as_str()), "{step} appears twice");
    }
    let committed: Vec<_> = WalStep::SEQUENCE
        .into_iter()
        .filter(|step| step.is_committed())
        .map(|step| step.as_str())
        .collect();
    assert_eq!(
        committed,
        vec!["publish-manifest", "commit-barrier", "clear-intent"]
    );

    // And the record encodes and decodes, with a truncated one refused rather than read short.
    let record = WalRecord::new(
        hash("manifest"),
        vec![hash("one"), hash("two")],
        vec![1, 2],
        1,
    )
    .expect("a record");
    let bytes = record.encode().expect("bytes");
    // A record that does not carry one usable refcount per prepared object is not a record.
    // Chapter 16 names three things the WAL publishes together and the third used to be absent.
    assert_eq!(record.object_refcounts(), &[1, 2]);
    assert!(matches!(
        WalRecord::new(hash("manifest"), vec![hash("one"), hash("two")], vec![1], 1),
        Err(StateRefusal::WalRefcountMismatch { .. })
    ));
    assert!(matches!(
        WalRecord::new(
            hash("manifest"),
            vec![hash("one"), hash("two")],
            vec![1, 0],
            1
        ),
        Err(StateRefusal::WalRefcountMismatch { .. })
    ));
    assert_eq!(WalRecord::decode(&bytes, &record), Ok(record.clone()));
    // The named refusal, not `is_err()`. `WalRecordTruncated` has seventeen construction sites and
    // no test ever named it, and `is_err()` here was satisfied equally by a checksum failure, an
    // identity refusal or an I/O error — none of which is what a short read is.
    for length in 0..bytes.len() {
        assert!(
            matches!(
                WalRecord::decode(&bytes[..length], &record),
                Err(StateRefusal::WalRecordTruncated)
            ),
            "a record truncated to {length} bytes was not refused as truncated"
        );
    }

    // A record whose bytes were altered fails its own checksum.
    let mut altered = bytes.clone();
    if let Some(byte) = altered.get_mut(8) {
        *byte = byte.wrapping_add(1);
    }
    assert!(WalRecord::decode(&altered, &record).is_err());
}

#[test]
fn the_store_records_the_medium_it_wrote_to() {
    // The evidence artifact has to say which filesystem a crash-safety result is about, so the
    // store can say. The recording store says it is not a medium at all, which is the honest
    // answer for the harness.
    let store = RecordingStore::new();
    assert!(store.description().contains("no medium"));

    // The operations are recorded in order, which is what makes the interruption points real
    // positions rather than a count somebody chose.
    let mut store = RecordingStore::new();
    store.write("a", &[1]).expect("written");
    store.barrier().expect("barrier");
    store.publish("b", &[2]).expect("published");
    let labels: Vec<_> = store
        .operations()
        .iter()
        .map(StoreOperation::label)
        .collect();
    assert_eq!(labels, vec!["write a", "barrier", "publish b"]);
}

#[test]
fn the_file_store_publishes_and_recovers_on_a_real_filesystem() {
    use crate::tiering::persistent::FileBlockStore;
    use std::time::{SystemTime, UNIX_EPOCH};

    // A directory of this process's own, under the temporary area and nowhere else.
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| since.as_nanos())
        .unwrap_or(0);
    let root =
        std::env::temp_dir().join(format!("tentaforge-state-{}-{unique}", std::process::id()));
    let mut store = FileBlockStore::open(&root).expect("a store");
    let tier = PersistentTier::with_schema(1);
    let first = manifest(vec![entry(1, 1, "first")]);
    let second = manifest(vec![entry(1, 2, "second")]);

    // The real path: real files, real `fsync`, a rename to install the manifest.
    let proof = tier
        .publish(&mut store, &first, &objects())
        .expect("the first publication");
    assert_eq!(proof.manifest_hash(), first.canonical_hash());
    // Derived from the sequence, not from a remembered literal: the proof used to carry `3` while
    // `publish` crossed four barriers and the evidence's own operation table listed four.
    assert_eq!(proof.barriers(), WalStep::BARRIERS.len());
    assert_eq!(
        WalStep::BARRIERS.len(),
        WalStep::SEQUENCE
            .iter()
            .filter(|step| step.is_barrier())
            .count(),
        "the barrier list and the sequence disagree about which steps are barriers"
    );
    assert_eq!(
        tier.recover(&store).expect("recovery"),
        Some(first.canonical_hash().clone())
    );

    // A second publication replaces it atomically, and recovery sees the whole of the new one.
    tier.publish(&mut store, &second, &objects())
        .expect("the second publication");
    assert_eq!(
        tier.recover(&store).expect("recovery"),
        Some(second.canonical_hash().clone())
    );

    // The intent record is gone once the publication completed, so a collector has nothing to do.
    let record = WalRecord::new(second.canonical_hash().clone(), Vec::new(), Vec::new(), 1)
        .expect("a record");
    assert_eq!(tier.pending_intent(&store, &record), Ok(None));

    // The store can say which filesystem this ran on, which is what the evidence artifact records:
    // a crash-safety result is a result about a filesystem.
    let description = store.description();
    assert!(description.contains(&root.display().to_string()));

    // Nothing was written outside the temporary area, and the directory goes away with the test.
    assert!(root.starts_with(std::env::temp_dir()));
    let _ = std::fs::remove_dir_all(&root);
}

// ---- the class round 6 named: a mutation made before the confirmation that allows it -------------
//
// Three sites in this card's trees, reported by `TF-P02-012`'s round 6 and verified against the
// bytes here before anything was moved. Each test performs a **further legal operation after the
// refusal and requires it to succeed**, because a test that stops at the refusal is a test a leaked
// or wedged medium also passes. The witness for a leak is what the store *physically holds* —
// `ExclusiveNameMedium::names_with_prefix("")` — and never a monotonic counter, which cannot tell an
// object that was taken back from one that was stranded.

/// A store that refuses the nth `write` and behaves normally before and after it.
///
/// [`RecordingStore::interrupting_after`] could not serve. It refuses *every* operation past the
/// limit, removals included, which is a dead process — and a dead process is the one case in which
/// no unwind can run at all, so it cannot observe whether one exists. This models the other case: a
/// medium that refused one write and is still there, which is what `ENOSPC` on one object of a set
/// looks like from the caller's side.
struct RefusesOneWrite {
    inner: RecordingStore,
    refuse_write: usize,
    writes: usize,
}

impl RefusesOneWrite {
    fn new(refuse_write: usize) -> Self {
        Self {
            inner: RecordingStore::new(),
            refuse_write,
            writes: 0,
        }
    }

    /// Stops refusing, so the same medium can take the legal operation that follows.
    fn refusing_nothing(&mut self) {
        self.refuse_write = 0;
    }

    /// What the store physically holds, by name.
    fn held(&self) -> Vec<String> {
        ExclusiveNameMedium::names_with_prefix(&self.inner, "").expect("the store lists its names")
    }
}

impl BlockStore for RefusesOneWrite {
    fn write(&mut self, name: &str, bytes: &[u8]) -> Result<(), StateRefusal> {
        self.writes = self.writes.saturating_add(1);
        if self.writes == self.refuse_write {
            return Err(StateRefusal::StoreIo {
                kind: std::io::ErrorKind::StorageFull,
            });
        }
        self.inner.write(name, bytes)
    }

    fn barrier(&mut self) -> Result<(), StateRefusal> {
        self.inner.barrier()
    }

    fn publish(&mut self, name: &str, bytes: &[u8]) -> Result<(), StateRefusal> {
        self.inner.publish(name, bytes)
    }

    fn remove(&mut self, name: &str) -> Result<(), StateRefusal> {
        self.inner.remove(name)
    }

    fn read(&self, name: &str) -> Result<Option<Vec<u8>>, StateRefusal> {
        self.inner.read(name)
    }

    fn description(&self) -> String {
        self.inner.description()
    }
}

/// An object set under names of its own, so a set stranded by one writeback is distinguishable from
/// the set a later one wrote rather than being overwritten by it.
fn named_objects(prefix: &str, count: usize) -> BTreeMap<String, Vec<u8>> {
    (0..count)
        .map(|index| (format!("{prefix}-{index}"), vec![index as u8 + 1; 4]))
        .collect()
}

fn writeback_of(objects: BTreeMap<String, Vec<u8>>, label: &str) -> WritebackRequest {
    let tier = StateTierKind::LocalPersistent;
    let snapshot = SealedSnapshot::seal(
        block(1),
        ReplicaSetGeneration::from_raw(4),
        ContentGeneration::from_raw(9),
        hash(label),
        objects,
    )
    .expect("a sealed snapshot");
    WritebackRequest::from_sealed(
        snapshot,
        &tier_capability(tier, tenta_memory::DurabilityClass::SurvivesPowerLoss),
        tier,
    )
    .expect("a writeback")
    .reserve(hash("manifest"))
    .expect("a reservation")
}

#[test]
fn a_refused_write_strands_no_object_on_the_medium() {
    // `WritebackRequest::write` wrote the object set one object at a time and a refusal partway
    // through left the rest on the medium with nothing able to reach it: `self` is taken by value,
    // so the caller has no request left to resume or cancel; `publish` never ran, so no manifest
    // names the bytes; and the collector only removes sets that were handed to `track`. That is the
    // one leak in these two trees that an operator has no way to clear, which is why it is
    // compensated even though the class prefers the window removed — there is no check inside this
    // step for the writes to move behind.
    let mut store = RefusesOneWrite::new(2);
    assert!(store.held().is_empty(), "the medium starts empty");

    let refusal = writeback_of(named_objects("stranded", 3), "stranded-set")
        .write(&mut store)
        .expect_err("the second object is refused");
    assert_eq!(
        refusal,
        StateRefusal::StoreIo {
            kind: std::io::ErrorKind::StorageFull
        }
    );

    // Side one of the witness: the refusal left nothing behind. The first object had already
    // reached the medium when the second was refused, and the name the second failed on may exist
    // too — a file store opens the file before it writes into it.
    assert_eq!(
        store.held(),
        Vec::<String>::new(),
        "the refused write stranded objects nothing names and no collector can reach"
    );

    // Side two: the same medium still takes a legal writeback, and it takes it to exactly one
    // object — not to two, which is what a single stranded object from the attempt above would make
    // it. A monotonic counter of writes could not tell those two apart.
    store.refusing_nothing();
    let request = writeback_of(named_objects("kept", 1), "kept-set")
        .write(&mut store)
        .expect("the legal writeback writes");
    assert_eq!(store.held(), vec!["kept-0".to_owned()]);
    assert_eq!(
        store.read("kept-0").expect("a read"),
        Some(vec![1_u8, 1, 1, 1])
    );

    // And the writeback that succeeded is still a writeback: it verifies against the medium.
    request.verify(&store).expect("the object set verifies");
}

#[test]
fn a_refused_publish_leaves_no_staging_name_on_the_medium() {
    // `FileBlockStore::publish` creates `{name}.publishing` and can then refuse at the write, at
    // the `fsync` or at the rename. It never called `discard_staging` — while the same file calls
    // it on all four exits of `install_if_absent`, which is the same staging shape one function
    // along. The mechanism existed, worked beside it, and one path did not use it.
    use crate::tiering::persistent::FileBlockStore;
    use std::time::{SystemTime, UNIX_EPOCH};

    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| since.as_nanos())
        .unwrap_or(0);
    let root = std::env::temp_dir().join(format!(
        "tentaforge-staging-{}-{unique}",
        std::process::id()
    ));
    let mut store = FileBlockStore::open(&root).expect("a store");

    // A directory under the target name: the rename is the last step of `publish` and it cannot
    // install a file over a directory. A real refusal off a real filesystem, at the exact step the
    // staging file is already on the medium and the target is not.
    std::fs::create_dir(root.join("blocked")).expect("the blocking directory");
    let held = |store: &FileBlockStore| {
        let mut names =
            ExclusiveNameMedium::names_with_prefix(store, "").expect("the store lists its names");
        names.sort();
        names
    };
    assert_eq!(held(&store), vec!["blocked".to_owned()]);

    let refusal = store
        .publish("blocked", &[1, 2, 3, 4])
        .expect_err("a rename over a directory is refused");
    assert!(
        matches!(refusal, StateRefusal::StoreIo { .. }),
        "expected the medium's own refusal, got {refusal:?}"
    );

    // Side one of the witness: the staging name is gone, and nothing else appeared either.
    assert_eq!(
        held(&store),
        vec!["blocked".to_owned()],
        "the refused publish left its staging name on the medium"
    );

    // Side two: the same store still publishes, and the medium holds exactly one name more.
    store.publish("clean", &[9, 9]).expect("a legal publish");
    assert_eq!(held(&store), vec!["blocked".to_owned(), "clean".to_owned()]);
    assert_eq!(store.read("clean").expect("a read"), Some(vec![9_u8, 9]));

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_refused_seal_spends_no_nonce_and_no_journal_generation() {
    // `StateAeadEnvelope::sealed` issued the nonce and *then* ran two refusals — `aad.encode` and
    // the cipher's `seal`. Both burned a nonce, against the rule the function's own doc comment
    // states. A burned nonce cannot be given back: the journal reaches the medium before the nonce
    // is handed out precisely so that a crash loses a nonce rather than reissuing one, so a registry
    // that stepped backwards on a refusal would be the nonce reuse this module exists to prevent.
    // The repair is therefore removal, not compensation: `aad.encode` moved above the issue, and
    // the cipher's admission became a question — `admit_seal` — asked before anything is spent.
    //
    // The refusal used here is the case that makes this more than tidiness: a key the ring still
    // calls `Active` whose material the cipher does not hold. It refuses every time, so a caller
    // retrying it burned one nonce and one durable journal generation per attempt, without bound.
    let mut store = RecordingStore::new();
    let absent = KeyId::new(1).expect("a key");
    let held = KeyId::new(2).expect("a key");
    let version = KeyVersion(1);

    let mut keys = KeyRing::new();
    keys.install(absent, version).expect("installed");
    keys.install(held, version).expect("installed");
    let mut cipher = KeyedDigestCipher::new();
    cipher.install(held, version).expect("key material");
    let cipher = cipher;

    let mut nonces =
        crate::tiering::aead::PersistentNonceRegistry::open(&store).expect("a registry");
    assert_eq!(nonces.generation(), 0);
    assert_eq!(nonces.highest(absent, version), 0);

    let refusal = StateAeadEnvelope::sealed(
        &cipher,
        &keys,
        &mut nonces,
        &mut store,
        absent,
        version,
        &aad_for(absent),
        &[1, 2, 3, 4],
    )
    .expect_err("a cipher without the material refuses");
    assert_eq!(
        refusal,
        StateRefusal::KeyMaterialAbsent {
            key: absent,
            version
        }
    );

    // Side one of the witness: nothing was spent. Not the nonce, and not the generation of the
    // journal on the medium — which is shared, so an advance for a seal that never happened is a
    // compare-and-swap another holder of this directory loses.
    assert_eq!(
        nonces.highest(absent, version),
        0,
        "the refused seal burned a nonce that no seal will ever use"
    );
    assert_eq!(
        nonces.generation(),
        0,
        "the refused seal advanced the shared journal generation on the medium"
    );
    assert!(
        ExclusiveNameMedium::names_with_prefix(&store, "nonce")
            .expect("the store lists its names")
            .is_empty(),
        "the refused seal installed a journal generation"
    );
    // And the registry on the medium says the same thing as the one in hand.
    assert_eq!(
        crate::tiering::aead::PersistentNonceRegistry::open(&store)
            .expect("a registry")
            .highest(absent, version),
        0
    );

    // Side two: the next legal seal advances by exactly one, so the witness is a live count and not
    // an assertion that nothing ever moves.
    let (envelope, ciphertext) = StateAeadEnvelope::sealed(
        &cipher,
        &keys,
        &mut nonces,
        &mut store,
        held,
        version,
        &aad_for(held),
        &[1, 2, 3, 4],
    )
    .expect("a key whose material the cipher holds seals");
    assert_eq!(nonces.highest(held, version), 1);
    assert_eq!(envelope.nonce().get(), 1);
    assert_eq!(nonces.generation(), 1);

    // A repeat of the refusal, then a repeat of the legal seal: the refused one still spends
    // nothing and the legal one still moves by exactly one, so the first pass was not a coincidence
    // of an empty journal.
    StateAeadEnvelope::sealed(
        &cipher,
        &keys,
        &mut nonces,
        &mut store,
        absent,
        version,
        &aad_for(absent),
        &[1, 2, 3, 4],
    )
    .expect_err("still refused");
    assert_eq!(nonces.generation(), 1);
    assert_eq!(nonces.highest(absent, version), 0);

    let (second, _) = StateAeadEnvelope::sealed(
        &cipher,
        &keys,
        &mut nonces,
        &mut store,
        held,
        version,
        &aad_for(held),
        &[1, 2, 3, 4],
    )
    .expect("a second legal seal");
    assert_eq!(second.nonce().get(), 2);
    assert_eq!(nonces.generation(), 2);

    // The envelope the legal seal produced is still openable, so the refusals did not disturb the
    // key the seal used.
    assert_eq!(
        envelope
            .open(&cipher, &keys, &aad_for(held), &ciphertext)
            .expect("the envelope opens"),
        vec![1_u8, 2, 3, 4]
    );
}

// ---- the structural guard for the class ---------------------------------------------------------
//
// `TF-P02-012`'s round 6 asked whether "a mutation made before the confirmation that allows it,
// with nothing that undoes it" can be made inexpressible, and answered: partly. The RAII guard that
// would make forgetting an unwind a compile error is deferred — four operations inside the measured
// closure, and a `Drop` that could call a backend while the runtime lock is still held. What stands
// in its place is this: three sweeps that read the crate's own source, in the manner
// `tests::backend_cannot_publish_version` already established for a rule of the same kind.
//
// ## What these tests do not catch, stated rather than left to be discovered
//
// **They cannot say that a mutating operation is impossible to write without a pair.** Rust has no
// effect system. Every store and backend method takes `&self` or `&mut self` and mutates through a
// file descriptor, a mapping or a mutex, and nothing in a signature distinguishes "this reached a
// medium" from "this computed a digest". A trait author can always add a method that mutates and
// refuses, and no discipline applied to the other methods prevents it.
//
// **They read names and text, so they are foolable deliberately and not accidentally.** Somebody who
// wants to route an unwind through an alias, or to hide a `?` behind a helper, can. Somebody who
// adds a fourth operation and does not think about its unwind cannot: the new `discard_*` has no
// table entry, or the entry has the wrong call count, and the suite says so. **Accidental omission is
// the failure mode that produced every one of the seven instances this campaign found across two
// crates** — round 4's `append`, round 5's fence, round 6's `materialize`, `import_into` and
// `release_representation`, and this round's `write`, `publish` and `sealed`. Not one of them was
// somebody defeating a rule; every one was somebody not noticing there was a pair. That is the whole
// value of these three, and it is why they are worth having despite the paragraph above.
//
// **And they cannot say which way round.** A sweep can prove an unwind exists and cannot refuse; it
// cannot prove the reversible party moved first. That rule is prose by necessity and it lives in
// `tiering/mod.rs`, beside "durability is proved, never inferred", because it is what tells the
// author of the *next* operation which order is correct before any test can catch them being wrong.

/// One unwind: the operation that gives back what a refused operation had already taken.
///
/// The table is the declaration. A count written beside the call would be a second place that has to
/// agree with the tree, which is the shape this crate has paid for repeatedly; a count written here
/// is read by `every_unwind_has_exactly_the_call_sites_it_declares` and fails when the tree moves.
struct Unwind {
    /// How it appears at a call site — with its receiver, so a declaration never matches.
    call: &'static str,
    /// The bare name, for the signature sweep, which has to find every declaration and every
    /// implementation of it.
    name: &'static str,
    /// Every **library** file that may call it, with the exact number of calls. Test modules are
    /// not here and are not swept: what a test calls is what a test does.
    sites: &'static [(&'static str, usize)],
    /// Why that number, in the words of the rule it serves.
    why: &'static str,
}

const UNWINDS: &[Unwind] = &[
    Unwind {
        call: ".discard_append(",
        name: "discard_append",
        sites: &[("runtime.rs", 1)],
        why: "one staging site and one discard site: `StateRuntime::append` stages, then routes \
              every check that can refuse through `adopt_staged_append`, so there is exactly one \
              error path to discard on. A discard a caller has to remember is a discard a caller \
              eventually forgets.",
    },
    Unwind {
        call: ".discard_representation(",
        name: "discard_representation",
        sites: &[("runtime.rs", 1)],
        why: "`materialize` and `import_into` both route their answer through one private \
              function, `adopt_materialised`, so two operations share one discard site.",
    },
    Unwind {
        call: ".abandon(",
        name: "abandon",
        sites: &[("runtime.rs", 4)],
        why: "one per claim that can be taken and not fulfilled: the two registration claims of \
              `materialize` and `import_into`, each abandoned on the backend's refusal and on the \
              adoption's, and the release claim's is `fulfil_release`'s partner.",
    },
    Unwind {
        call: "Self::discard_staging(",
        name: "discard_staging",
        sites: &[("persistent.rs", 6)],
        why: "every exit of both functions that create a staging name: four in \
              `install_if_absent` and two in `publish`. `publish` had none until this round, which \
              is what made the missing one visible — the mechanism was in the file and one path \
              did not use it.",
    },
    Unwind {
        call: "Self::discard_written(",
        name: "discard_written",
        sites: &[("writeback.rs", 2)],
        why: "the two ways `WritebackRequest::write` can refuse with objects already on the \
              medium: a write, and the barrier over them.",
    },
];

/// A function whose name matches the unwind pattern and is **not** one, with the reason.
///
/// Written down rather than skipped silently. **A sweep with an invisible exception is a sweep whose
/// exceptions grow**, and each of these is a primary operation a caller asks for — where a refusal
/// is the answer, not a second refusal competing with the one that stopped an operation.
///
/// ## Where this table came from, because the history is worth more than the rule
///
/// The rule the session lead approved was simpler and **wrong**: sweep every `discard*`, `abandon`
/// and `forget`, and assert each is infallible. It would have failed the first time it ran.
/// `VersionPublisher::forget` returns `StateResult<()>` and is not an unwind at all — it is the
/// store's delete operation, and `UnknownState` is its answer about the state it was handed, not a
/// second refusal competing with somebody else's. The choice at that point was a hidden exception in
/// the sweep or a second table that says out loud what is excluded and why; the second table is
/// this one, and the lead accepted the correction.
///
/// It is recorded here rather than quietly fixed because the pattern is the campaign's own: a rule
/// that looks clean because nobody wrote down where it broke is a rule the next reader cannot
/// judge. Three entries, three reasons, and any fourth has to earn its line.
const NOT_UNWINDS: &[(&str, &str, &str)] = &[
    (
        "publisher.rs",
        "forget",
        "`VersionPublisher::forget` is the store's delete operation, asked for by a caller. Its \
         refusal — `UnknownState` — is its answer about the state it was given, not a second \
         failure on somebody else's error path.",
    ),
    (
        "fixture.rs",
        "forget",
        "`KeyedDigestCipher::forget` destroys key material: the crypto-erase itself, not the \
         unwinding of something else. It is infallible in any case, because there is nothing to \
         report about material that is gone.",
    ),
    (
        "binding.rs",
        "abandon",
        "`BindingAssociationHolder::abandon` is an explicit owner-consuming release operation. It returns a typed refusal when another Arc owner still exists, so it is not an unwind competing with an operation refusal.",
    ),
    (
        "persistent.rs",
        "discard",
        "`PersistentTier::discard` is TRIM — an operational hint about free space, and chapter \
         17.4's rule is that it proves nothing. It is a primary operation with a caller, and \
         `discard_is_not_a_deletion_proof` is the test that keeps it from becoming a proof.",
    ),
];

/// One point past which a mutation cannot be taken back, and the only refusals allowed behind it.
///
/// A table rather than three conditions written into one test, because the rule is not this
/// function's: `TF-P02-012` has the same question about `runtime.rs`, where the irreversible point
/// is `commit_append` and `compare_and_publish`. An entry is five lines of data; the loop that reads
/// it is nine. That is cheaper than restating the rule per site, and it is the whole of the
/// extension — no traits, no builders, nothing to learn before adding a row.
struct IrreversiblePoint {
    /// The library file, by the base name `library_sources` reports.
    file: &'static str,
    /// Enough of the function's signature to find it, and to fail loudly if it is renamed.
    function: &'static str,
    /// The call that makes the mutation unrecoverable. Its own statement is not swept; what
    /// follows it is.
    after: &'static str,
    /// The only calls a `?` may belong to between that point and the end of the function.
    allows: &'static [&'static str],
    /// Why the mutation cannot be undone, which is what makes the rule this strict here.
    why: &'static str,
}

const IRREVERSIBLE_POINTS: &[IrreversiblePoint] = &[IrreversiblePoint {
    file: "aead.rs",
    function: "pub fn sealed<S: ExclusiveNameMedium>(",
    after: "nonces.issue(",
    allows: &["cipher.seal("],
    why: "issuing a nonce durably installs the next generation of the journal *before* the value \
          is returned, so that a crash loses a nonce rather than reissuing one. A registry that \
          stepped backwards on a refusal would hand the same value out twice, which is the nonce \
          reuse this module exists to prevent — so there is no undo, and nothing that can refuse \
          may stand behind it. `cipher.seal` is the stated residual: it consumes the nonce, so it \
          cannot be asked earlier, and `StateAeadCipher::admit_seal` is where an implementation \
          says no while nothing has been spent.",
}];

/// One durability syscall, the counter that records it, and the one function allowed to do either.
///
/// `persistent.rs` states this rule about itself — *"Each counter is advanced **inside the function
/// that issues the syscall it counts**, and this module has exactly one call site for each"* — and
/// names `the_durability_syscalls_have_one_call_site_each` as what holds it. **That test did not
/// exist.** The property was true, the doc said something enforced it, and nothing did, which is
/// worse than saying nothing: the next reader has reason to believe they are covered. A comment
/// doing a gate's work is the class this campaign opened with, and this is it in pure form.
struct CountedSyscall {
    /// The library file, by the base name `library_sources` reports.
    file: &'static str,
    /// The one function allowed to issue the syscall and to advance its counter.
    function: &'static str,
    /// How the syscall appears in the source.
    syscall: &'static str,
    /// How many times that text may appear in the whole file. Not always one: `sync_all` is `fsync`,
    /// and this module fsyncs two different things — a file's contents and a directory's names —
    /// which is exactly why there are two counters rather than one.
    syscall_sites: usize,
    /// The counter's assignment, which must appear once and inside `function`.
    counter: &'static str,
    /// What goes wrong when the two drift apart.
    why: &'static str,
}

const COUNTED_SYSCALLS: &[CountedSyscall] = &[
    CountedSyscall {
        file: "persistent.rs",
        function: "fn sync_file(",
        syscall: "file.sync_all()",
        syscall_sites: 1,
        counter: "self.ledger.file_syncs =",
        why: "a file's contents reaching the medium. `barrier` syncs the directory, which makes \
              name entries durable and says nothing about the bytes inside a file, so a proof \
              issued off a directory sync was a proof for payloads a power loss could still take.",
    },
    CountedSyscall {
        file: "persistent.rs",
        function: "fn sync_directory(",
        syscall: ".sync_all()",
        syscall_sites: 2,
        counter: "self.ledger.directory_syncs =",
        why: "a directory's names reaching the medium. Two sites for this text and not one, \
              because it is the same syscall on two different objects: `sync_file`'s and this \
              one's. A third would be a sync nobody counts.",
    },
    CountedSyscall {
        file: "persistent.rs",
        function: "fn install_atomically(",
        syscall: "fs::rename(",
        syscall_sites: 1,
        counter: "self.ledger.atomic_installs =",
        why: "the atomic install. A second `rename` outside this function would install a name \
              without counting it, and a durability ledger that undercounts is a control that \
              passes for a store that skipped the step.",
    },
];

/// The body of a function, from its opening brace to the brace that closes it.
fn function_body<'a>(source: &'a str, marker: &str) -> &'a str {
    let start = source
        .find(marker)
        .unwrap_or_else(|| panic!("`{marker}` is not in this source: it was renamed or removed"));
    let tail = &source[start..];
    let open = tail.find('{').expect("the function has a body");
    let bytes = tail.as_bytes();
    let mut depth = 0_usize;
    for index in open..bytes.len() {
        match bytes.get(index) {
            Some(b'{') => depth = depth.saturating_add(1),
            Some(b'}') => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return tail.get(open..=index).unwrap_or_default();
                }
            }
            _ => {}
        }
    }
    panic!("`{marker}` does not close")
}

/// The name a `fn` declares, for the sweep that has to recognise one it has never been told about.
fn declared_name(after_fn: &str) -> &str {
    after_fn
        .split(|character: char| !character.is_alphanumeric() && character != '_')
        .next()
        .unwrap_or_default()
}

#[test]
fn every_unwind_is_infallible_by_signature() {
    // The property every repair of this class rests on. An unwind runs on the error path, so a
    // fallible one would have to choose between hiding its own refusal and reporting it in place of
    // the one that stopped the operation — and a caller cannot act on either answer.
    //
    // The sweep is bidirectional on purpose. One direction checks the unwinds this crate declares;
    // the other checks that a function *named* like an unwind is either in the table or in
    // `NOT_UNWINDS` with a reason, so a fourth operation added without its pair fails here rather
    // than being noticed two rounds later.
    let sources = crate::tests::library_sources();
    let mut seen = BTreeSet::new();

    for (file, text) in &sources {
        let code = crate::tests::code_only(text);
        for fragment in code.split("fn ").skip(1) {
            let name = declared_name(fragment);
            let matches_pattern =
                name.starts_with("discard") || name == "abandon" || name == "forget";
            if !matches_pattern {
                continue;
            }
            let known = UNWINDS.iter().any(|unwind| unwind.name == name);
            let excepted = NOT_UNWINDS
                .iter()
                .any(|(where_, excluded, _)| where_ == file && excluded == &name);
            if excepted {
                continue;
            }
            assert!(
                known,
                "{file} declares `fn {name}`, which is named like an unwind and is in neither \
                 UNWINDS nor NOT_UNWINDS. Decide which it is and say so there."
            );
            if !known {
                continue;
            }
            seen.insert(name.to_owned());

            // The signature is everything up to the body's brace, or up to the semicolon of a
            // trait declaration — whichever comes first.
            let end = fragment
                .find('{')
                .into_iter()
                .chain(fragment.find(';'))
                .min()
                .expect("a declaration ends");
            let signature = fragment.get(..end).unwrap_or_default();
            assert!(
                !signature.contains("Result"),
                "{file} declares a fallible unwind: `fn {signature}`. An unwind that can refuse \
                 has to choose between hiding its own refusal and reporting it instead of the one \
                 that stopped the operation."
            );
        }
    }

    // And every unwind in the table exists. A table entry for a function nobody declares any more
    // is the same rot from the other side.
    for unwind in UNWINDS {
        assert!(
            seen.contains(unwind.name),
            "UNWINDS names `{}`, which this crate no longer declares",
            unwind.name
        );
    }
}

#[test]
fn every_unwind_has_exactly_the_call_sites_it_declares() {
    // Round 5's rule, counted rather than asserted in prose: "a discard a caller has to remember is
    // a discard a caller eventually forgets", so each unwind has the few sites its shape allows and
    // the number is written down where the reason for it is. Counted the way
    // `backend_cannot_publish_version` counts `.compare_and_publish(`.
    //
    // A site that appears is a path somebody added without routing it through the one place that
    // unwinds; a site that disappears is an error path that stopped giving anything back. Both are
    // the defect, from opposite directions.
    for (file, text) in crate::tests::library_sources() {
        let code = crate::tests::code_only(&text);
        for unwind in UNWINDS {
            let expected = unwind
                .sites
                .iter()
                .find(|(named, _)| *named == file)
                .map_or(0, |(_, count)| *count);
            assert_eq!(
                code.matches(unwind.call).count(),
                expected,
                "{file} calls `{}` a number of times the table does not declare. The table says \
                 why that number: {}",
                unwind.call,
                unwind.why
            );
        }
    }
}

#[test]
fn nothing_refuses_behind_an_irreversible_point() {
    // The rule the `sealed` doc comment stated for two rounds while its body contradicted it. It is
    // checkable by position: past the point where the mutation can no longer be taken back, the
    // only `?` permitted is the one the table names.
    //
    // This is the check that reaches what a value test cannot. `aad.encode()` refuses only if
    // `canonical::schema("state-aead-aad", 1)` stops being a schema, which no test can arrange — so
    // its window was invisible to every witness and visible to this.
    let sources = crate::tests::library_sources();
    for point in IRREVERSIBLE_POINTS {
        let (_, text) = sources
            .iter()
            .find(|(file, _)| file == point.file)
            .unwrap_or_else(|| panic!("{} is not a source of this crate", point.file));
        let code = crate::tests::code_only(text);
        let body = function_body(&code, point.function);
        let (_, behind) = body.split_once(point.after).unwrap_or_else(|| {
            panic!(
                "`{}` is not in `{}` any more: the irreversible point moved and this row did not",
                point.after, point.function
            )
        });
        // The irreversible operation's own statement is the mutation, not a refusal behind it.
        let (_, rest) = behind
            .split_once(';')
            .expect("the irreversible operation is a statement");

        for statement in rest.split(';') {
            if !statement.contains('?') {
                continue;
            }
            assert!(
                point
                    .allows
                    .iter()
                    .any(|allowed| statement.contains(allowed)),
                "`{}` in {} can refuse behind `{}`, in `{}`. {}",
                statement.trim(),
                point.function,
                point.after,
                point.file,
                point.why
            );
        }
    }
}

#[test]
fn the_durability_syscalls_have_one_call_site_each() {
    // The test `persistent.rs` names in a doc comment and did not have. Two halves, because the doc
    // claims two things: each durability syscall is issued in the places this table declares, and
    // each ledger counter is advanced **inside the function that issues the syscall it counts**.
    //
    // The second half is the one that matters. A counter advanced anywhere else is a number that
    // can move without the syscall moving — two places that must agree, which is the shape this
    // crate has paid for repeatedly — and a `DurabilityProof` is issued off these counts. A ledger
    // that can be advanced without the `fsync` is a proof about nothing.
    let sources = crate::tests::library_sources();
    for counted in COUNTED_SYSCALLS {
        let (_, text) = sources
            .iter()
            .find(|(file, _)| file == counted.file)
            .unwrap_or_else(|| panic!("{} is not a source of this crate", counted.file));
        let code = crate::tests::code_only(text);

        assert_eq!(
            code.matches(counted.syscall).count(),
            counted.syscall_sites,
            "{} issues `{}` a number of times the table does not declare. {}",
            counted.file,
            counted.syscall,
            counted.why
        );
        assert_eq!(
            code.matches(counted.counter).count(),
            1,
            "{} advances `{}` in more than one place, or in none. {}",
            counted.file,
            counted.counter,
            counted.why
        );

        let body = function_body(&code, counted.function);
        assert!(
            body.contains(counted.syscall),
            "`{}` in {} no longer issues `{}`: the syscall moved out of the function that counts it",
            counted.function,
            counted.file,
            counted.syscall
        );
        assert!(
            body.contains(counted.counter),
            "`{}` is advanced outside `{}` in {}. {}",
            counted.counter,
            counted.function,
            counted.file,
            counted.why
        );
    }
}
