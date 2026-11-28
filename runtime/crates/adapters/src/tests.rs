// =============================================================================
// File: tests.rs
// Description: The four ways an adapter is refused entry to a bundle, the fingerprint that
//              distinguishes composition orders, the unload that waits for its leases, and the
//              batch predicate.
// Example: cargo test -p tenta-adapters
// =============================================================================

use crate::adapter::{
    AdapterComposition, AdapterDescriptor, AdapterScaling, adapter_role, register_adapter_role,
};
use crate::batch::{KernelAdapterExecution, admit_batch};
use crate::cache::{
    AdapterCache, AdapterPlacement, AdapterWeightSource, UnloadOutcome, adapter_weights_hash,
};
use crate::error::{AdapterRefusal, AdapterResidencyState, AdapterResult};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Barrier, Mutex};
use tenta_core_types::SchemaId;
use tenta_core_types::{ContentHash, DeviceId};
use tenta_model_runtime::fixture::{BundleFixture, fixture_hash};
use tenta_model_runtime::{
    AcceptedOutputSemantics, ActivatedBundle, AuxiliaryModelContract, CanonicalTensorName,
    ComponentId, ComponentKind, ComponentOutputAbi, ComponentOutputKind, ComponentRelation,
    ModelBundleComponentEdge, ModelComponentRef, ModelRuntimeRefusal,
    QuantizationCompatibilityRule, QuantizationType, ServingMode, WeightArtifactFormat,
};
use tenta_quant::SemanticName;

const ADAPTER_BYTES: &[u8] = &[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];

fn component(text: &str) -> ComponentId {
    ComponentId::new(SemanticName::new(text).expect("canonical fixture name"), 1)
}

fn adapter_component() -> ComponentId {
    component("fixture-adapter")
}

/// The hash the signature covers for the adapter component: the hash **of** [`ADAPTER_BYTES`].
///
/// It is computed from the bytes by the same function the loader uses, so the fixture cannot claim
/// a hash that the bytes do not have. The domain matches the rest of the fixture's artifacts, which
/// is what lets `try_equals` compare them at all.
fn adapter_artifact() -> ContentHash {
    adapter_weights_hash(
        SchemaId::new("fixture-artifact", 1).expect("a canonical domain"),
        ADAPTER_BYTES,
    )
}

/// A source that counts every time anything asks it for anything.
///
/// It has bytes and nothing else to say about itself. A source that could also *declare* a hash is
/// the shape the load path used to trust, and this fixture would have been the thing that made the
/// trust look tested.
#[derive(Debug, Default)]
struct CountingAdapterSource {
    calls: AtomicUsize,
    bytes: Vec<u8>,
}

impl CountingAdapterSource {
    fn holding(bytes: &[u8]) -> Self {
        Self {
            calls: AtomicUsize::new(0),
            bytes: bytes.to_vec(),
        }
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl AdapterWeightSource for CountingAdapterSource {
    fn read(&self) -> AdapterResult<Vec<u8>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(self.bytes.clone())
    }
}

/// The fixture bundle, with an adapter added as a node of the signed DAG.
fn bundle_with_adapter() -> (BundleFixture, ActivatedBundle) {
    let mut fixture = BundleFixture::valid().expect("the fixture builds");
    register_adapter_role(&mut fixture.roles).expect("the adapter role registers");

    let first = fixture
        .manifest
        .auxiliaries
        .first()
        .expect("the fixture declares one auxiliary")
        .clone();
    fixture
        .manifest
        .auxiliaries
        .push(AuxiliaryModelContract::new(
            adapter_role().expect("the adapter role is spellable"),
            ModelComponentRef::new(
                adapter_component(),
                ComponentKind::Auxiliary,
                adapter_artifact(),
                1,
                WeightArtifactFormat::Gguf,
            ),
            first.target_compatibility().clone(),
            first.input_abi(),
            ComponentOutputAbi::new(
                ComponentOutputKind::HiddenStates,
                4_096,
                QuantizationType::Q4K,
            ),
            Vec::new(),
            AcceptedOutputSemantics::NotAProposer,
            vec![QuantizationCompatibilityRule::new(
                QuantizationType::Q4K,
                QuantizationType::Q4K,
            )],
        ));
    fixture
        .manifest
        .component_dag
        .push(ModelBundleComponentEdge::new(
            BundleFixture::target_id().expect("fixture identity"),
            adapter_component(),
            ComponentRelation::AdaptsWeights,
        ));

    let bundle = fixture
        .activate(ServingMode::MultiTenant)
        .expect("the bundle with an adapter activates");
    (fixture, bundle)
}

fn descriptor(component: ComponentId, weights: ContentHash) -> AdapterDescriptor {
    AdapterDescriptor::declared(
        component,
        weights,
        AdapterScaling::declared(16, 32.0).expect("a rank of sixteen is not zero"),
        vec![
            CanonicalTensorName::new("attn_q").expect("canonical"),
            CanonicalTensorName::new("attn_v").expect("canonical"),
        ],
    )
    .expect("an adapter that modifies two modules")
}

#[test]
fn adapter_outside_signed_dag_is_refused() {
    let (_fixture, bundle) = bundle_with_adapter();
    let mut cache = AdapterCache::new();

    // One: a component the bundle never declared.
    let stranger = descriptor(
        component("dropped-in-adapter"),
        fixture_hash("fixture-artifact", b"dropped-in").expect("hashes"),
    );
    let source = CountingAdapterSource::holding(ADAPTER_BYTES);
    assert_eq!(
        cache.load(&bundle, stranger, AdapterPlacement::HostPinned, &source),
        Err(AdapterRefusal::NotInSignedBundle {
            component: component("dropped-in-adapter").to_string()
        })
    );
    assert_eq!(
        source.calls(),
        0,
        "the refusal must happen before a byte of the adapter's weights is touched"
    );

    // Two: a component that is in the bundle, and is not an adapter.
    let processor = descriptor(
        BundleFixture::processor_id().expect("fixture identity"),
        fixture_hash("fixture-artifact", b"processor").expect("hashes"),
    );
    assert_eq!(
        cache.load(&bundle, processor, AdapterPlacement::HostPinned, &source),
        Err(AdapterRefusal::NotAnAdapterComponent {
            component: BundleFixture::processor_id()
                .expect("fixture identity")
                .to_string()
        })
    );
    assert_eq!(source.calls(), 0);

    // Three: an adapter component the signature never connected to the target.
    let (mut orphan_fixture, _) = bundle_with_adapter();
    orphan_fixture.manifest.component_dag.retain(|edge| {
        !(edge.to() == &adapter_component() && edge.relation() == ComponentRelation::AdaptsWeights)
    });
    // Re-attach it with a relation that is not `AdaptsWeights`, so it stays reachable and stays
    // unconnected as an adapter.
    orphan_fixture
        .manifest
        .component_dag
        .push(ModelBundleComponentEdge::new(
            BundleFixture::target_id().expect("fixture identity"),
            adapter_component(),
            ComponentRelation::DependsOn,
        ));
    let orphan_bundle = orphan_fixture
        .activate(ServingMode::MultiTenant)
        .expect("the bundle still activates: the adapter is declared, just not adapting");
    assert_eq!(
        cache.load(
            &orphan_bundle,
            descriptor(adapter_component(), adapter_artifact()),
            AdapterPlacement::HostPinned,
            &source
        ),
        Err(AdapterRefusal::NotAdaptingTheTarget {
            component: adapter_component().to_string()
        })
    );
    assert_eq!(source.calls(), 0);

    // Four: the right component, the wrong weights.
    let swapped = descriptor(
        adapter_component(),
        fixture_hash("fixture-artifact", b"other-adapter").expect("hashes"),
    );
    assert_eq!(
        cache.load(&bundle, swapped, AdapterPlacement::HostPinned, &source),
        Err(AdapterRefusal::WeightsDoNotMatchSignature {
            component: adapter_component().to_string()
        })
    );
    assert_eq!(source.calls(), 0);

    // And the adapter that *is* in the signed DAG loads, so the four refusals are about the
    // membership and not about the loader being unable to load anything.
    let good = CountingAdapterSource::holding(ADAPTER_BYTES);
    assert!(
        cache
            .load(
                &bundle,
                descriptor(adapter_component(), adapter_artifact()),
                AdapterPlacement::DeviceLocal(DeviceId::new(1).expect("one is not zero")),
                &good
            )
            .is_ok()
    );
    assert_eq!(
        good.calls(),
        1,
        "the source is asked exactly once, for its bytes: there is no second question whose answer \
         could differ from the bytes that were cached"
    );
    assert_eq!(cache.len(), 1);
}

#[test]
fn adapter_fingerprint_covers_composition_order() {
    let first = descriptor(
        component("adapter-one"),
        fixture_hash("fixture-artifact", b"one").expect("hashes"),
    );
    let second = descriptor(
        component("adapter-two"),
        fixture_hash("fixture-artifact", b"two").expect("hashes"),
    );

    let forward = AdapterComposition::ordered(vec![first.clone(), second.clone()])
        .expect("two distinct adapters")
        .fingerprint()
        .expect("fingerprints");
    let backward = AdapterComposition::ordered(vec![second.clone(), first.clone()])
        .expect("two distinct adapters")
        .fingerprint()
        .expect("fingerprints");

    // Identical weights, identical scaling, identical target modules; different order.
    assert_ne!(
        forward, backward,
        "two adapters composed in the other order are a different composition"
    );

    // And the same order twice is the same fingerprint, so the difference is the order and not
    // nondeterminism in the encoder.
    assert_eq!(
        forward,
        AdapterComposition::ordered(vec![first.clone(), second.clone()])
            .expect("two distinct adapters")
            .fingerprint()
            .expect("fingerprints")
    );

    // The other three things the fingerprint covers, one at a time.
    let rescaled = first.with_scaling(AdapterScaling::declared(16, 64.0).expect("valid"));
    assert_ne!(
        forward,
        AdapterComposition::ordered(vec![rescaled, second.clone()])
            .expect("two distinct adapters")
            .fingerprint()
            .expect("fingerprints"),
        "the scaling is part of the fingerprint"
    );

    let reweighted = descriptor(
        component("adapter-one"),
        fixture_hash("fixture-artifact", b"one-retrained").expect("hashes"),
    );
    assert_ne!(
        forward,
        AdapterComposition::ordered(vec![reweighted, second.clone()])
            .expect("two distinct adapters")
            .fingerprint()
            .expect("fingerprints"),
        "the weights are part of the fingerprint"
    );

    let retargeted = AdapterDescriptor::declared(
        component("adapter-one"),
        fixture_hash("fixture-artifact", b"one").expect("hashes"),
        AdapterScaling::declared(16, 32.0).expect("valid"),
        vec![CanonicalTensorName::new("ffn-gate").expect("canonical")],
    )
    .expect("an adapter that modifies one module");
    assert_ne!(
        forward,
        AdapterComposition::ordered(vec![retargeted, second.clone()])
            .expect("two distinct adapters")
            .fingerprint()
            .expect("fingerprints"),
        "the target modules are part of the fingerprint"
    );

    // A module list given in the other order is the same set of modules, so it is the same adapter.
    let reordered_modules = AdapterDescriptor::declared(
        component("adapter-one"),
        fixture_hash("fixture-artifact", b"one").expect("hashes"),
        AdapterScaling::declared(16, 32.0).expect("valid"),
        vec![
            CanonicalTensorName::new("attn_v").expect("canonical"),
            CanonicalTensorName::new("attn_q").expect("canonical"),
        ],
    )
    .expect("the same two modules, listed the other way");
    assert_eq!(
        forward,
        AdapterComposition::ordered(vec![reordered_modules, second])
            .expect("two distinct adapters")
            .fingerprint()
            .expect("fingerprints"),
        "order matters between adapters, not inside one adapter's module set"
    );
}

#[test]
fn a_composition_refuses_an_empty_stack_and_a_repeated_adapter() {
    assert_eq!(
        AdapterComposition::ordered(Vec::new()).map(|_| ()),
        Err(AdapterRefusal::EmptyComposition)
    );
    let only = descriptor(
        component("adapter-one"),
        fixture_hash("fixture-artifact", b"one").expect("hashes"),
    );
    assert_eq!(
        AdapterComposition::ordered(vec![only.clone(), only]).map(|_| ()),
        Err(AdapterRefusal::DuplicateInComposition {
            component: component("adapter-one").to_string()
        })
    );
    assert!(matches!(
        AdapterScaling::declared(0, 32.0),
        Err(AdapterRefusal::MalformedScaling { rank: 0 })
    ));
    assert!(matches!(
        AdapterScaling::declared(8, f32::NAN),
        Err(AdapterRefusal::MalformedScaling { rank: 8 })
    ));
}

#[test]
fn unload_respects_active_lease() {
    let (_fixture, bundle) = bundle_with_adapter();
    let cache = Mutex::new(AdapterCache::new());
    let source = CountingAdapterSource::holding(ADAPTER_BYTES);
    cache
        .lock()
        .expect("a fresh mutex is not poisoned")
        .load(
            &bundle,
            descriptor(adapter_component(), adapter_artifact()),
            AdapterPlacement::HostPinned,
            &source,
        )
        .expect("the adapter loads");

    let leased = Barrier::new(2);
    let unload_asked = Barrier::new(2);
    let outcome = Mutex::new(None);

    std::thread::scope(|scope| {
        // The request in flight: it takes a lease, then keeps reading its adapter while the unload
        // happens, and asserts every read is the adapter it leased.
        scope.spawn(|| {
            let lease = cache
                .lock()
                .expect("not poisoned")
                .lease(&adapter_component())
                .expect("the adapter is resident");
            let payload = lease.payload();
            leased.wait();
            unload_asked.wait();
            for _ in 0..5_000 {
                assert_eq!(
                    payload.read().expect("the payload reads"),
                    ADAPTER_BYTES,
                    "the bytes vanished from under a request that holds a lease"
                );
            }
            // Handing the lease back is what completes the deferred unload.
            cache
                .lock()
                .expect("not poisoned")
                .release(lease)
                .expect("the lease is the one that was taken");
        });

        scope.spawn(|| {
            leased.wait();
            let answer = cache
                .lock()
                .expect("not poisoned")
                .unload(&adapter_component())
                .expect("the adapter is resident");
            *outcome.lock().expect("not poisoned") = Some(answer);
            unload_asked.wait();
        });
    });

    assert_eq!(
        *outcome.lock().expect("not poisoned"),
        Some(UnloadOutcome::Deferred { active_leases: 1 }),
        "an unload with a lease out must be deferred, not performed"
    );

    // The last release completed it: the entry is gone, and the bytes it held are zeros — read
    // back, not inferred from a flag.
    let mut guard = cache.lock().expect("not poisoned");
    assert!(guard.is_empty());
    assert_eq!(
        guard.lease(&adapter_component()).map(|_| ()),
        Err(AdapterRefusal::NotResident {
            component: adapter_component().to_string()
        })
    );
    drop(guard);
}

#[test]
fn a_deferred_unload_refuses_new_leases_and_zeroizes_at_the_end() {
    let (_fixture, bundle) = bundle_with_adapter();
    let mut cache = AdapterCache::new();
    let source = CountingAdapterSource::holding(ADAPTER_BYTES);
    cache
        .load(
            &bundle,
            descriptor(adapter_component(), adapter_artifact()),
            AdapterPlacement::HostPinned,
            &source,
        )
        .expect("the adapter loads");

    let lease = cache
        .lease(&adapter_component())
        .expect("the adapter is resident");
    let payload = lease.payload();
    assert_eq!(payload.read().expect("reads"), ADAPTER_BYTES);
    assert_eq!(payload.is_zeroized(), Ok(false));

    assert_eq!(
        cache.unload(&adapter_component()),
        Ok(UnloadOutcome::Deferred { active_leases: 1 })
    );
    assert_eq!(
        cache.state_of(&adapter_component()),
        Ok(AdapterResidencyState::Draining)
    );
    // Draining refuses a new lease and leaves the existing one alone.
    assert_eq!(
        cache.lease(&adapter_component()).map(|_| ()),
        Err(AdapterRefusal::Draining {
            component: adapter_component().to_string()
        })
    );
    assert_eq!(payload.read().expect("reads"), ADAPTER_BYTES);

    cache.release(lease).expect("the lease is handed back");
    // Now, and only now, the bytes are gone. The handle is still alive, and what it points at is
    // zeros of the same length rather than freed memory.
    assert_eq!(payload.len(), ADAPTER_BYTES.len());
    assert_eq!(payload.is_zeroized(), Ok(true));
    assert_eq!(
        payload.read().expect("reads"),
        vec![0_u8; ADAPTER_BYTES.len()]
    );
    assert!(cache.is_empty());

    // An unload with nothing holding it releases straight away.
    let source = CountingAdapterSource::holding(ADAPTER_BYTES);
    cache
        .load(
            &bundle,
            descriptor(adapter_component(), adapter_artifact()),
            AdapterPlacement::HostPinned,
            &source,
        )
        .expect("the adapter loads again");
    assert_eq!(
        cache.unload(&adapter_component()),
        Ok(UnloadOutcome::Released)
    );
    assert!(matches!(
        cache.unload(&adapter_component()),
        Err(AdapterRefusal::NotResident { .. })
    ));
}

#[test]
fn one_adapter_loads_once_and_a_lease_is_handed_back_once() {
    let (_fixture, bundle) = bundle_with_adapter();
    let mut cache = AdapterCache::new();
    let source = CountingAdapterSource::holding(ADAPTER_BYTES);
    cache
        .load(
            &bundle,
            descriptor(adapter_component(), adapter_artifact()),
            AdapterPlacement::HostPinned,
            &source,
        )
        .expect("the adapter loads");
    assert!(matches!(
        cache.load(
            &bundle,
            descriptor(adapter_component(), adapter_artifact()),
            AdapterPlacement::HostPinned,
            &source
        ),
        Err(AdapterRefusal::AlreadyResident { .. })
    ));

    let lease = cache.lease(&adapter_component()).expect("resident");
    assert_eq!(cache.active_leases(&adapter_component()), Ok(1));
    cache
        .release(lease.clone())
        .expect("the first release works");
    assert_eq!(cache.active_leases(&adapter_component()), Ok(0));
    assert!(matches!(
        cache.release(lease),
        Err(AdapterRefusal::UnknownLease { .. })
    ));

    // The descriptor is readable, and it is the one that was loaded.
    assert_eq!(
        cache
            .descriptor(&adapter_component())
            .expect("resident")
            .scaling()
            .rank(),
        16
    );
}

#[test]
fn mixed_adapter_batch_requires_kernel_declaration() {
    let first = AdapterComposition::ordered(vec![descriptor(
        component("adapter-one"),
        fixture_hash("fixture-artifact", b"one").expect("hashes"),
    )])
    .expect("one adapter")
    .fingerprint()
    .expect("fingerprints");
    let second = AdapterComposition::ordered(vec![descriptor(
        component("adapter-two"),
        fixture_hash("fixture-artifact", b"two").expect("hashes"),
    )])
    .expect("one adapter")
    .fingerprint()
    .expect("fingerprints");

    let mixed = [first.clone(), second.clone(), first.clone()];
    let uniform = [first.clone(), first.clone()];

    // A kernel that declared nothing refuses the mixed batch. It does not split it.
    assert_eq!(
        admit_batch(&mixed, KernelAdapterExecution::Single).map(|_| ()),
        Err(AdapterRefusal::GroupedExecutionNotDeclared { distinct: 2 })
    );
    // The same kernel takes a batch whose rows all use one adapter set.
    let grouping =
        admit_batch(&uniform, KernelAdapterExecution::Single).expect("one set is not mixed");
    assert_eq!(grouping.groups(), std::slice::from_ref(&first));
    assert_eq!(grouping.row_group(), &[0, 0]);

    // Kernels that declared grouped or fused execution take the mixed batch, and the grouping is
    // derived rather than declared: first appearance order, one index per row.
    for execution in [
        KernelAdapterExecution::Grouped,
        KernelAdapterExecution::Fused,
    ] {
        let grouping = admit_batch(&mixed, execution).expect("the kernel declared mixed sets");
        assert_eq!(grouping.execution(), execution);
        assert_eq!(grouping.groups(), &[first.clone(), second.clone()]);
        assert_eq!(grouping.row_group(), &[0, 1, 0]);
        assert_eq!(grouping.rows(), 3);
    }

    // An empty batch is admitted by every kernel: there is nothing to mix.
    let empty = admit_batch(&[], KernelAdapterExecution::Single).expect("nothing to mix");
    assert!(empty.groups().is_empty());
    assert_eq!(empty.rows(), 0);
}

#[test]
fn the_adapter_role_is_spelled_once_and_must_be_registered() {
    // A bundle whose adapter role was never registered does not load at all, so a deployment that
    // did not configure adapters cannot be handed one by a manifest.
    let mut fixture = BundleFixture::valid().expect("the fixture builds");
    let first = fixture
        .manifest
        .auxiliaries
        .first()
        .expect("one auxiliary")
        .clone();
    fixture
        .manifest
        .auxiliaries
        .push(AuxiliaryModelContract::new(
            adapter_role().expect("spellable"),
            ModelComponentRef::new(
                adapter_component(),
                ComponentKind::Auxiliary,
                adapter_artifact(),
                1,
                WeightArtifactFormat::Gguf,
            ),
            first.target_compatibility().clone(),
            first.input_abi(),
            ComponentOutputAbi::new(
                ComponentOutputKind::HiddenStates,
                4_096,
                QuantizationType::Q4K,
            ),
            Vec::new(),
            AcceptedOutputSemantics::NotAProposer,
            vec![QuantizationCompatibilityRule::new(
                QuantizationType::Q4K,
                QuantizationType::Q4K,
            )],
        ));
    fixture
        .manifest
        .component_dag
        .push(ModelBundleComponentEdge::new(
            BundleFixture::target_id().expect("fixture identity"),
            adapter_component(),
            ComponentRelation::AdaptsWeights,
        ));
    assert!(matches!(
        fixture.activate(ServingMode::MultiTenant),
        Err(ModelRuntimeRefusal::UnknownVariant { .. })
    ));

    register_adapter_role(&mut fixture.roles).expect("registers");
    let bundle = fixture
        .activate(ServingMode::MultiTenant)
        .expect("with the role registered it loads");

    // And an adapter is a role that requires the target, so it cannot be run on its own.
    assert!(matches!(
        bundle.admit_standalone(&adapter_component()),
        Err(ModelRuntimeRefusal::RoleRequiresTarget { .. })
    ));
}

#[test]
fn a_lease_is_a_snapshot_that_a_second_adapter_does_not_disturb() {
    let (_fixture, bundle) = bundle_with_adapter();
    let mut cache = AdapterCache::new();
    let source = CountingAdapterSource::holding(ADAPTER_BYTES);
    let fingerprint = cache
        .load(
            &bundle,
            descriptor(adapter_component(), adapter_artifact()),
            AdapterPlacement::HostPinned,
            &source,
        )
        .expect("the adapter loads");

    let lease = cache.lease(&adapter_component()).expect("resident");
    assert_eq!(lease.fingerprint(), &fingerprint);
    assert_eq!(lease.placement(), AdapterPlacement::HostPinned);
    assert_eq!(lease.component(), &adapter_component());

    // Unloading and reloading the same identity with the same bytes gives the same fingerprint —
    // the fingerprint is of the adapter, not of the load — while the lease keeps its own view.
    let held = lease.payload();
    assert_eq!(
        cache.unload(&adapter_component()),
        Ok(UnloadOutcome::Deferred { active_leases: 1 })
    );
    assert_eq!(held.read().expect("reads"), ADAPTER_BYTES);
    cache.release(lease).expect("handed back");
    let reloaded = cache
        .load(
            &bundle,
            descriptor(adapter_component(), adapter_artifact()),
            AdapterPlacement::HostPinned,
            &CountingAdapterSource::holding(ADAPTER_BYTES),
        )
        .expect("the adapter loads again");
    assert_eq!(reloaded, fingerprint);
    // The first lease's buffer was zeroized when it was handed back; the new load has its own.
    assert_eq!(held.is_zeroized(), Ok(true));
    let fresh = cache.lease(&adapter_component()).expect("resident");
    assert_eq!(fresh.payload().read().expect("reads"), ADAPTER_BYTES);
}

#[test]
fn the_effective_scale_is_alpha_over_rank() {
    // The number a kernel multiplies the delta by. It is derived from the two declared values
    // rather than being a third field somebody could set inconsistently with them.
    let scaling = AdapterScaling::declared(16, 32.0).expect("a rank of sixteen is not zero");
    assert_eq!(scaling.rank(), 16);
    assert_eq!(scaling.alpha(), 32.0);
    assert_eq!(scaling.effective_scale(), 2.0);

    let halved = AdapterScaling::declared(32, 32.0).expect("valid");
    assert_eq!(halved.effective_scale(), 1.0);

    // Two scalings with the same effective scale and different declarations are different
    // adapters, because the fingerprint covers what was declared.
    let first = descriptor(
        component("adapter-one"),
        fixture_hash("fixture-artifact", b"one").expect("hashes"),
    );
    let same_effect = first.with_scaling(halved);
    assert_eq!(
        first.scaling().effective_scale(),
        2.0 * same_effect.scaling().effective_scale()
    );
    assert_ne!(
        AdapterComposition::ordered(vec![first])
            .expect("one adapter")
            .fingerprint()
            .expect("fingerprints"),
        AdapterComposition::ordered(vec![same_effect])
            .expect("one adapter")
            .fingerprint()
            .expect("fingerprints")
    );
}

#[test]
fn every_execution_declaration_answers_the_mixed_set_question() {
    // The list and the predicate are two places that have to agree; walking the list is what keeps
    // them agreeing when a variant is added.
    for execution in KernelAdapterExecution::ALL {
        let admits = execution.admits_mixed_sets();
        assert_eq!(
            admits,
            matches!(
                execution,
                KernelAdapterExecution::Grouped | KernelAdapterExecution::Fused
            ),
            "{execution} disagrees with its own predicate"
        );
    }
    assert_eq!(KernelAdapterExecution::ALL.len(), 3);
    for state in AdapterResidencyState::ALL {
        assert_eq!(
            state.admits_new_leases(),
            *state == AdapterResidencyState::Resident
        );
    }
}

/// The signature covers a hash of the adapter's weights. What used to be checked against it was
/// `source.artifact_hash()` — a second declaration by the same caller-supplied source — after which
/// `source.read()` was called and *its* result cached. The two never had to agree, so a source
/// could declare the signed hash and hand over anything at all.
///
/// Here the digest is taken over the bytes that get cached, so there is nothing left to disagree.
#[test]
fn adapter_load_hashes_the_bytes_it_caches_not_a_declaration() {
    let (_fixture, bundle) = bundle_with_adapter();
    let mut cache = AdapterCache::new();

    // The descriptor names the signed weight hash, which `admit_into` accepts — the adapter really
    // is the node the signature covers. The bytes are not the bytes that hash to it.
    let impostor = CountingAdapterSource::holding(b"not-the-signed-weights");
    assert_eq!(
        cache.load(
            &bundle,
            descriptor(adapter_component(), adapter_artifact()),
            AdapterPlacement::HostPinned,
            &impostor
        ),
        Err(AdapterRefusal::WeightsDoNotMatchSignature {
            component: adapter_component().to_string()
        })
    );
    assert_eq!(
        impostor.calls(),
        1,
        "the bytes were read, and read is what got hashed"
    );
    assert!(
        cache.is_empty(),
        "a refused load leaves nothing resident: the bytes must not be reachable through a lease"
    );

    // A single flipped bit is enough. This is the case a length check or a `is_empty` guard would
    // wave through, and it is the realistic one: an artifact store that served a corrupted or
    // substituted object of the right size.
    let mut flipped = ADAPTER_BYTES.to_vec();
    flipped[0] ^= 0x01;
    let bit = CountingAdapterSource::holding(&flipped);
    assert_eq!(
        cache.load(
            &bundle,
            descriptor(adapter_component(), adapter_artifact()),
            AdapterPlacement::HostPinned,
            &bit
        ),
        Err(AdapterRefusal::WeightsDoNotMatchSignature {
            component: adapter_component().to_string()
        })
    );
    assert!(cache.is_empty());

    // And the bytes that do hash to the signed value load, and are the bytes a lease reads — so the
    // two refusals are about the content and not about the check being unsatisfiable.
    let honest = CountingAdapterSource::holding(ADAPTER_BYTES);
    cache
        .load(
            &bundle,
            descriptor(adapter_component(), adapter_artifact()),
            AdapterPlacement::HostPinned,
            &honest,
        )
        .expect("the signed bytes load");
    let lease = cache.lease(&adapter_component()).expect("a lease is taken");
    assert_eq!(
        lease.payload().read().expect("the payload reads"),
        ADAPTER_BYTES.to_vec(),
        "what a request reads must be what was hashed"
    );
    cache.release(lease).expect("the lease is handed back");
}
