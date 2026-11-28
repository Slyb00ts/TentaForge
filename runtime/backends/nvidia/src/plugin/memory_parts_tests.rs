// =============================================================================
// File: memory_parts_tests.rs
// Description: The memory contract's C6 on the card (ABI 51): a real 27B loaded through the in-process adapter as the host
//              loads it (admitted, its manifest produced and uploaded through group 13, sealed under one byte budget with
//              the plan's pool accounting and the verify lanes the seal allocates), and what the card holds after the seal
//              against what the words price: the weights, the five working-set parts and the pool's mapped bytes. Hardware,
//              run by hand.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 cargo test --release -p tenta-backend-nvidia --lib
//          memory_parts_tests -- --ignored --nocapture
// =============================================================================

use crate::driver::{Driver, nvml_free_memory, nvml_process_used_memory};
use crate::engine::ALLOCATION_GRANULE;
use crate::plugin::model_load::shape_repr;
use crate::plugin::{executor, hosting};
use std::path::PathBuf;
use tenta_device::plugin::api::BackendCreateInfo;
use tenta_device::plugin::hosting::{
    BackendAdapter, SourceModelBeginReply, SourceParentInstallReply, TrustedModelTransport,
};
use tenta_device::plugin::repr::{
    ContentHashRepr, ModelLoadContextRepr, ModelSnapshotRepr, PrecisionRoleRepr as Role,
    ProfileRefRepr, SeatContextRepr, SecurityEnvelope, SourceOperationContext,
    SourceParentEndpoint, SourceParentReply, SourceParentRequest, WorkspacePolicyRepr,
    precision_role as role,
};
use tenta_device::plugin::status::Status;
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
use tenta_serving::model::{AdmittedModel, ModelAdmissionBody};
use tenta_serving::producer::ManifestProducer;

const SECURITY: SecurityEnvelope = SecurityEnvelope {
    security_context: 1,
    tenant: 1,
};
/// The served window, the id bound and the prompt pass the host serves the 27B with.
const POSITIONS: u64 = 262_144;
const SEATS: u64 = 128;
const CHUNK: u64 = 256;
/// The pool's one byte budget `P` the workspace is cut under.
const P: u64 = 2 << 30;
/// The most a working set may leave unnamed by its parts (the memory contract's C6).
const UNATTRIBUTED_MOST: u64 = 64 << 20;

/// The source parent's endpoint: this backend never calls it; the ABI requires a callable one.
extern "C" fn source_parent(
    _context: *mut core::ffi::c_void,
    _request: *const SourceParentRequest,
    _reply: *mut SourceParentReply,
) -> Status {
    Status::INVALID
}

fn source_context(row: u64) -> SourceOperationContext {
    SourceOperationContext {
        struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
        revision: 1,
        reserved: 0,
        endpoint_id: 1,
        parent_incarnation: 1,
        row_id: row,
        row_incarnation: row,
        transport_incarnation: 1,
        operation_nonce: row,
    }
}

fn model_path() -> PathBuf {
    std::env::var_os("TENTA_QWEN38_27B").map_or_else(
        || PathBuf::from(tenta_test_models::path("bench/Qwen3.8-27B-Q4_K_M.gguf")),
        PathBuf::from,
    )
}

/// The admitted snapshot as `begin_model_load` takes it.
fn snapshot_of(model: &AdmittedModel) -> ModelSnapshotRepr {
    let snapshot = model.snapshot().expect("the snapshot");
    let hash = |hash| ContentHashRepr::of(hash).expect("a hash");
    ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: hash(snapshot.source()),
        source_artifact_length: snapshot.source_length(),
        profile: ProfileRefRepr::new(
            &snapshot.profile().name,
            snapshot.profile().version,
            hash(&snapshot.profile().body_hash),
            hash(&snapshot.profile().schema_ref),
        )
        .expect("the profile"),
        shape_hash: hash(snapshot.shape_hash()),
        shape: shape_repr(snapshot.shape()),
        pinned_model_hash: hash(snapshot.model_pin()),
        pinned_processors_hash: hash(snapshot.processors_pin()),
        pinned_configuration_hash: hash(snapshot.configuration_pin()),
        snapshot_hash: hash(snapshot.hash()),
    }
}

/// What the audit counts of one part, against what the words price it at.
struct Part {
    name: &'static str,
    held: u64,
    priced: u64,
    /// The driver allocations the part is made of (zero for a part of maps, which are counted in their own bytes).
    allocations: u64,
    /// The most the price is past the holding an allocation on a card that shares the host's memory: the granule the
    /// part is priced by there.
    over: u64,
}

/// The granule the weights, the step buffers and a DFlash drafter's fixed part are priced by on a card that shares the
/// host's memory.
const INTEGRATED_PRICE_GRANULE: u64 = crate::engine::held::INTEGRATED_GRANULE;

impl Part {
    fn gap(&self) -> i128 {
        i128::from(self.held) - i128::from(self.priced)
    }

    /// **Whether the part holds what it is priced at, as this card can show it.** A discrete card: within one
    /// allocation granule, as ever. A card that shares the host's memory (the GB10, sm_121a): its driver rounds an
    /// allocation to 64 KiB or finer and not always the same way (measured through NVML's entry of the process: 378 of
    /// the 27B's 384 named allocations to 64 KiB, 6 finer, one request two ways in two runs), so no price equals the
    /// holding to the byte there. The part holds less than one 2 MiB granule past its price (as on a discrete card) and
    /// its price is **past the holding by at most its price's granule an allocation** ([`Self::over`]: 64 KiB for the
    /// weights, the step buffers and the drafter's fixed part, which are priced by that card's own granule).
    fn holds_its_price(&self, integrated: bool) -> bool {
        let granule = i128::from(ALLOCATION_GRANULE);
        let gap = self.gap();
        if integrated {
            gap < granule && gap >= -(i128::from(self.over) * i128::from(self.allocations.max(1)))
        } else {
            gap.abs() < granule
        }
    }
}

/// The audit's counts by part: the weights (their allocations and their small ones' reservation), the maps (the pool, the
/// recurrent arenas, the rings), the graphs, the modules, and the other allocations with the step buffers' reservation
/// (the pass scratch), the drafter's allocations apart.
struct Held {
    weights: u64,
    /// The driver allocations behind `weights` and behind `allocations` (the audit's live counts).
    weight_allocations: u64,
    step_allocations: u64,
    drafter_allocation_count: u64,
    maps: u64,
    graphs: u64,
    modules: u64,
    allocations: u64,
    drafter_allocations: u64,
}

fn held_now() -> Held {
    let audit = crate::driver::audit::sums();
    let allocated = |what: &str| -> u64 {
        audit
            .allocations
            .iter()
            .filter(|(caller, _)| caller.contains(what))
            .map(|(_, bytes)| *bytes)
            .sum()
    };
    let mapped = |what: &str| -> u64 {
        audit
            .mapped
            .iter()
            .filter(|(owner, _)| owner.contains(what))
            .map(|(_, bytes)| *bytes)
            .sum()
    };
    let counted = |what: &str| -> u64 {
        audit
            .allocation_counts
            .iter()
            .filter(|(caller, _)| caller.contains(what))
            .map(|(_, count)| *count)
            .sum()
    };
    let weights = allocated("engine/held/mod.rs") + mapped("engine/held/mod.rs");
    let small_steps = mapped("engine/held/steps.rs");
    let drafter_allocations =
        allocated("engine/held/drafter.rs") + mapped("engine/held/drafter.rs");
    Held {
        weights,
        // the small weights' reservation is one more rounding
        weight_allocations: counted("engine/held/mod.rs") + 1,
        step_allocations: audit.allocation_counts.values().sum::<u64>()
            - counted("engine/held/mod.rs")
            - counted("engine/held/drafter.rs")
            + 1,
        drafter_allocation_count: counted("engine/held/drafter.rs") + 1,
        maps: audit.mapped.values().sum::<u64>()
            - mapped("engine/held/mod.rs")
            - small_steps
            - mapped("engine/held/drafter.rs"),
        graphs: audit.graphs,
        modules: audit.modules,
        allocations: audit.allocations.values().sum::<u64>()
            - allocated("engine/held/mod.rs")
            - allocated("engine/held/drafter.rs")
            + small_steps,
        drafter_allocations,
    }
}

/// **Records the decode graphs of `widths` into the set `pass` steps with**, one at a time as served steps of those
/// widths would, and answers each width's nodes and the card's fall its graph made (the memory audit): a graph the set
/// gives back past its budget leaves its memory to the driver, which the next one takes before the card.
fn graph_falls(seat: &SeatContextRepr, widths: &[u32], pass: &str) -> Vec<(u32, usize, u64)> {
    let served = {
        let mut state = crate::plugin::models::models();
        let dev = state.device_of_model(seat.model).expect("the device");
        state
            .served(
                &dev,
                seat,
                tenta_device::plugin::groups::GroupFunction::GetSeatCapacity,
            )
            .expect("the served model")
    };
    let mut falls = Vec::new();
    for &m in widths {
        let before = crate::driver::audit::sums().graphs_by_rows;
        let nodes = served
            .with(|model| {
                let crate::plugin::span::NvidiaResidentEngine::Card(engine) = model.engine_mut()
                else {
                    return Ok(None);
                };
                assert!(
                    engine.record_graph_of(m).expect("recorded"),
                    "{pass}: {m} rows recorded"
                );
                Ok(Some(engine.graph_nodes(m).unwrap_or(0)))
            })
            .expect("the engine");
        // an engine with no decode graphs (the whole-input encoder) records none
        let Some(nodes) = nodes else {
            return Vec::new();
        };
        let after = crate::driver::audit::sums().graphs_by_rows;
        let (count, fall) = after.get(&m).copied().unwrap_or((0, 0));
        let (was_count, was_fall) = before.get(&m).copied().unwrap_or((0, 0));
        assert_eq!(
            count,
            was_count + 1,
            "{pass}: the graph of {m} rows is recorded"
        );
        eprintln!(
            "graph pass={pass} rows={m} nodes={nodes} fall={}",
            fall - was_fall
        );
        falls.push((m, nodes, fall - was_fall));
    }
    falls
}

/// **What the card holds after the seal is what the words price** (the memory contract's C6, ABI 51), the target alone:
/// see [`measure`].
#[test]
#[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.8 27B Q4_K_M file"]
fn what_the_card_holds_after_the_seal_is_what_the_words_price() {
    measure(&model_path(), None, true);
}

/// **[`what_the_card_holds_after_the_seal_is_what_the_words_price`] for the small hybrid model a server holds beside the
/// 27B** (Qwen 3.5 0.8B Q4_K_M, `qwen35-hybrid`, the same engine).
#[test]
#[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Qwen 3.5 0.8B Q4_K_M file"]
fn the_small_hybrid_model_holds_what_the_words_price() {
    let path = std::env::var_os("TENTA_QWEN35_08B").map_or_else(
        || {
            std::env::var_os("HOME")
                .map(PathBuf::from)
                .expect("HOME")
                .join(".cache/tentaforge/models/qwen3.5-0.8b-q4km/Qwen3.5-0.8B-Q4_K_M.gguf")
        },
        PathBuf::from,
    );
    measure(&path, None, true);
}

/// **[`what_the_card_holds_after_the_seal_is_what_the_words_price`] for a dense model** (Bielik 7B Q4_K_M, the dense
/// engine): its page-locked logits block is held from the build, as priced.
#[test]
#[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the Bielik 7B Q4_K_M file"]
fn the_dense_model_holds_what_the_words_price() {
    let path = std::env::var_os("TENTA_BIELIK_7B").map_or_else(
        || PathBuf::from(tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf")),
        PathBuf::from,
    );
    measure(&path, None, false);
}

/// **[`what_the_card_holds_after_the_seal_is_what_the_words_price`] for the whole-input encoder a server holds beside the
/// 27B** (EmbeddingGemma 2 Q8_0, `amd-gemma-embedding2`): no pool blocks, no graphs, no drafter.
#[test]
#[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the EmbeddingGemma 2 Q8_0 file"]
fn the_encoder_holds_what_the_words_price() {
    let path = std::env::var_os("TENTA_EMBEDDINGGEMMA2").map_or_else(
        || {
            PathBuf::from(tenta_test_models::path(
                "bench/embeddinggemma-2-Q8_0-canonical.gguf",
            ))
        },
        PathBuf::from,
    );
    // a path the variable names must be there: only the default's absence is another machine's file
    if !path.is_file() && std::env::var_os("TENTA_EMBEDDINGGEMMA2").is_none() {
        eprintln!(
            "SKIPPED the_encoder_holds_what_the_words_price: {} is absent (TENTA_EMBEDDINGGEMMA2 names another)",
            path.display()
        );
        return;
    }
    measure(&path, None, true);
}

/// **[`what_the_card_holds_after_the_seal_is_what_the_words_price`] with the default DFlash 2 drafter attached**: the
/// drafter's steady charge after the attach is its priced fixed part (`dflash_fixed_device_bytes`, what the host plans
/// it at under one byte budget); its load peak (the sealed image held until the attach) is printed apart.
#[test]
#[ignore = "a GPU process: opens card 0 of CUDA_VISIBLE_DEVICES and reads the 27B Q4_K_M and the pinned DFlash 2 drafter"]
fn the_drafter_holds_after_its_attach_what_its_fixed_part_prices() {
    measure(
        &model_path(),
        Some(tenta_serving::dflash::SERVING_DEFAULT),
        true,
    );
}

/// **The 27B Q4_K_M admitted, its manifest produced and uploaded through group 13 into a workspace under one byte budget**
/// (`P` 2 GiB, the plan's `pool-accounting` role, 128 ids over a 262,144-position window, the verify lanes the seal
/// allocates) and sealed, and the drafter `drafter` loaded, sealed and attached where one is named. **The primary
/// reading is the memory audit's** (every allocation's fall on the card, every map, the graphs and the modules), part by
/// part against the words' prices: the weights against the ledger, the maps against the pool's mapped bytes, the
/// allocations, graphs and modules against the working set's parts, and the drafter's allocations against its fixed
/// part; on a discrete card the free memory's fall past the context (NVML) must also be the audit's sum, so nothing is
/// held that the audit does not see. **On a card that shares the host's memory** (the GB10) the audit reads the
/// process's own card memory from NVML (`Card::audit_fall`: that card's free memory is the host's and measures no
/// allocation), and the bounds are the ones this card can show until its own prices land: each part priced at or past
/// what it holds, over by at most its price's granule an allocation ([`Part::holds_its_price`]: 64 KiB for the weights,
/// 2 MiB for the parts still priced by the discrete card's granule), the graphs' peak and what the audit does not name
/// within the contract's 64 MiB unattributed bound.
///
/// **Mutation.** On a discrete card: price a part a granule more, or leave an allocation out of the pricing (the verify
/// lanes out of the pass scratch and the working set), and this fails. On a card that shares the host's memory: leave an
/// allocation of 2 MiB or more out of the pricing, price a part past its granule an allocation more (25 MB of weights
/// on the 27B), or let an allocation's fall read zero, and this fails; a smaller over-pricing does not show there.
#[allow(clippy::too_many_lines)]
/// `parts`: the weights and the working set's parts are held to their price too (not answered for the dense profile's
/// weights by the pricing word yet: its row holds the host part alone).
fn measure(path: &std::path::Path, drafter: Option<&str>, parts: bool) {
    let _lock = executor::plugin_lock();
    executor::reset();
    crate::driver::audit::reset();
    crate::diagnostics::memory_audit();
    let mut admission = ModelAdmissionBody::prepare();
    assert!(AdmittedModel::admit(&mut admission, path), "admitted");
    let model = admission.model().expect("the admitted model");
    let schema = ManifestProducer::decoder_binding_schema().expect("the binding schema");
    let produced = ManifestProducer::produce(model, &schema).expect("the manifest");
    let snapshot = snapshot_of(model);

    // the card's address, read on a card opened and given back before the adapter opens it (one opener at a time); every
    // reading after is NVML's: what this process holds of the card, the fall of the card's free memory on a discrete card
    // and the process's own entry on an integrated one (whose free memory moves with the host's page cache) or wherever
    // NVML answers no free figure
    let (domain, bus, slot, integrated) = {
        let card = Driver::load().expect("the driver").open(0).expect("card 0");
        (
            card.info().pci_domain,
            card.info().pci_bus,
            card.info().pci_device,
            card.info().integrated,
        )
    };
    let before_context = (!integrated)
        .then(|| nvml_free_memory(domain, bus, slot))
        .flatten();
    let holds = || match before_context {
        Some(before) => {
            before.saturating_sub(nvml_free_memory(domain, bus, slot).expect("NVML's free memory"))
        }
        None => nvml_process_used_memory(domain, bus, slot).expect("NVML's entry of this process"),
    };

    let mut adapter = hosting::in_process_adapter(1).expect("the adapter builds");
    let backend = adapter
        .create(BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation: u32::try_from(adapter.generation()).expect("small"),
            security: SECURITY,
        })
        .expect("created");
    let device = adapter
        .open_device(backend, 1, SECURITY)
        .expect("card 0 opens");
    let after_context = holds();
    let pinned_before = crate::driver::pinned_live_bytes();

    let plan = [Role::request(
        role::POOL_ACCOUNTING,
        Role::REQUIRED,
        Role::NATIVE,
        [1, 0, 0, 0],
    )];
    let manifest_bytes = produced.manifest().encode().expect("encoded");
    let artifact_hash = ContentHashRepr::of(produced.content_address()).expect("a hash");
    let metadata_hash =
        ContentHashRepr::of(&produced.metadata_address().expect("the metadata's address"))
            .expect("a hash");
    let working = adapter
        .plan_working_set(
            device,
            &snapshot.shape,
            Some((&manifest_bytes, artifact_hash)),
            Some((produced.metadata(), metadata_hash)),
            SEATS,
            POSITIONS,
            &plan,
        )
        .expect("the working set");

    static PARENT: u8 = 1;
    let endpoint = SourceParentEndpoint {
        struct_size: std::mem::size_of::<SourceParentEndpoint>(),
        revision: 1,
        reserved: 0,
        context: std::ptr::from_ref(&PARENT).cast_mut().cast(),
        callback: Some(source_parent),
    };
    let installation = SourceOperationContext {
        row_id: 0,
        row_incarnation: 0,
        operation_nonce: 0,
        ..source_context(1)
    };
    let mut install_reply: Option<SourceParentInstallReply> = None;
    adapter
        .install_source_parent(device, &endpoint, &installation, &mut install_reply)
        .expect("installed");
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: SECURITY,
        device_incarnation: device.generation(),
        source_operation: source_context(4),
    };
    let policy = WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_ONE_BUDGET,
        pool_reserved: 0,
        pool_value: P,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        kv_in_host: 0,
        seats: SEATS as u32,
        seats_reserved: 0,
        selected_context: POSITIONS,
        prefill_chunk_tokens: CHUNK,
    };
    let mut reply: Option<SourceModelBeginReply> = None;
    let pair = adapter
        .begin_model_load(
            device,
            &context,
            &manifest_bytes,
            artifact_hash,
            &snapshot,
            &policy,
            &mut reply,
        )
        .expect("begun");
    let mut answer = vec![Role::UNWRITTEN; plan.len()];
    adapter
        .set_precision_plan(pair.load, &context, &plan, &mut answer)
        .expect("the plan");
    produced
        .upload::<tenta_serving::ServingRefusal>(model, |chunk| {
            adapter
                .write_model_chunk(
                    pair.load,
                    &context,
                    chunk.component,
                    chunk.offset,
                    chunk.bytes,
                    ContentHashRepr::of(&chunk.hash).expect("a hash"),
                )
                .expect("a chunk written");
            Ok(())
        })
        .expect("the upload");
    let sealed = adapter
        .seal_model(pair.load, pair.workspace, &context)
        .expect("sealed");

    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: SECURITY,
        device_incarnation: device.generation(),
        model: sealed,
        workspace: pair.workspace,
        slot: 0,
        reserved: 0,
    };
    let ledger = adapter.get_stage_ledger(&seat, 0).expect("the ledger");
    let (_, report) = adapter.get_seat_capacity(&seat).expect("the figures");

    let target = held_now();
    let after_target = holds();
    // the host bytes the engine page-locks for the workspace are what the word's host part prices beside the id tables
    // (no snapshot budget is set here, so no snapshot page is pinned)
    let pinned = crate::driver::pinned_live_bytes() - pinned_before;
    let (pinned_priced, id_tables) = {
        let mut state = crate::plugin::models::models();
        let dev = state.device_of_model(seat.model).expect("the device");
        let (shape, limits, ..) = state.ledger_inputs(&dev, &seat).expect("the limits");
        (
            shape.host_pinned_bytes(&limits),
            shape.id_table_bytes(&limits),
        )
    };
    eprintln!(
        "part=host_pinned held={pinned} priced={pinned_priced} id_tables={id_tables} host_held={}",
        working.host_held_bytes
    );
    assert_eq!(
        pinned, pinned_priced,
        "the page-locked host bytes against their price"
    );
    assert_eq!(
        working.host_held_bytes,
        pinned_priced + id_tables,
        "the word's host part is the page-locked bytes and the id tables"
    );
    if !parts {
        return;
    }
    // NVML counts this process: a reading of zero after a load would make every figure below a reading of
    // nothing (no entry of this process is `None`, refused above by name)
    assert!(
        after_target > 0,
        "the card's reading of this process is zero after its load"
    );
    // the plain pass's spare counts past its padded ones (the seal recorded those), the widest first
    let plain_graphs = graph_falls(&seat, &[128, 33], "plain");

    let mut drafter_handles = None;
    let drafted = drafter.map(|id| {
        let entry = tenta_serving::dflash::drafter_by_id(tenta_serving::dflash::CATALOGUE, id)
            .expect("a pinned drafter");
        let directory = std::env::var_os("HOME")
            .map(PathBuf::from)
            .expect("HOME")
            .join(".cache/tentaforge/drafters")
            .join(entry.id);
        let image =
            tenta_serving::dflash::load_pinned(entry, &directory, 8).expect("the drafter converts");
        let load = image.load(POSITIONS).expect("the drafter's load");
        let drafter_context = ModelLoadContextRepr {
            source_operation: source_context(5),
            ..context
        };
        let drafter_policy = WorkspacePolicyRepr {
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_WHOLE,
            prefill_chunk_tokens: 16,
            ..policy
        };
        let mut reply: Option<SourceModelBeginReply> = None;
        let loading = adapter
            .begin_model_load(
                device,
                &drafter_context,
                &load.manifest,
                load.hash,
                &load.snapshot,
                &drafter_policy,
                &mut reply,
            )
            .expect("the drafter's load begun");
        for chunk in load.chunks(&image.bytes).expect("the drafter's writes") {
            adapter
                .write_model_chunk(
                    loading.load,
                    &drafter_context,
                    chunk.component,
                    chunk.offset,
                    chunk.bytes,
                    chunk.hash,
                )
                .expect("a drafter chunk written");
        }
        let model = adapter
            .seal_model(loading.load, loading.workspace, &drafter_context)
            .expect("the drafter sealed");
        let at_seal = (held_now(), holds());
        let drafter_seat = SeatContextRepr {
            model,
            workspace: loading.workspace,
            ..seat
        };
        let ledger_backed = || {
            let state = crate::plugin::models::models();
            let dev = state.device_of_model(seat.model).expect("the device");
            dev.card.ledger().backed()
        };
        let backed_before_attach = ledger_backed();
        adapter
            .attach_drafter(&seat, &drafter_seat)
            .expect("the drafter attached");
        drafter_handles = Some((drafter_seat, drafter_context));
        // **the drafter's weights and fixed buffers are accounts of the card's ledger** (ADR-0069 step 2a; its rings
        // are not among them, and none is mapped before a seat drafts): the ledger's rise over the attach is what
        // the attach's allocations took, each of the two classes rounded up to its granule
        let attach_backed = ledger_backed() - backed_before_attach;
        let rows = {
            let mut state = crate::plugin::models::models();
            let dev = state.device_of_model(seat.model).expect("the device");
            state
                .ledger_inputs(&dev, &seat)
                .expect("the limits")
                .1
                .max_rows
        };
        let attached = (held_now(), holds());
        let attach_counted = attached.0.drafter_allocations;
        eprintln!("drafter ledger_backed={attach_backed} allocations={attach_counted}");
        assert!(
            attach_backed >= attach_counted
                && attach_backed - attach_counted < 2 * crate::driver::CLASS_GRANULE,
            "the ledger backs {attach_backed} bytes for the {attach_counted} the drafter's attach allocated"
        );
        // a card alone with a drafter holds the drafter's pass's exact widths: every one a step can be
        let drafter_widths: Vec<u32> = (119..=128).rev().collect();
        let drafter_graphs = graph_falls(&seat, &drafter_widths, "drafter");
        (
            at_seal,
            attached,
            crate::engine::dflash_fixed_device_bytes(&image.shape, rows, POSITIONS, integrated),
            drafter_graphs,
        )
    });

    // the weights are priced before the load from the produced records, the figure the host plans `P` with, and the
    // ledger answers what the build counted: both to the byte
    let weights_priced = crate::engine::weights_on_card_bytes(
        snapshot.profile.name().expect("the profile's name"),
        &produced.manifest().tensors,
        None,
        integrated,
    )
    .expect("the engine's weights are priced");
    let weights = Part {
        name: "weights",
        held: target.weights,
        priced: weights_priced,
        allocations: target.weight_allocations,
        over: INTEGRATED_PRICE_GRANULE,
    };
    if integrated {
        assert!(
            weights.holds_its_price(true),
            "the weights hold {} bytes in {} allocations against {weights_priced} priced",
            target.weights,
            target.weight_allocations
        );
    } else {
        assert_eq!(
            target.weights, weights_priced,
            "the weights hold {} bytes against {weights_priced} priced",
            target.weights
        );
    }
    assert_eq!(
        ledger.weights_on_card, weights_priced,
        "the ledger's weights"
    );
    // the pricing word answers the same weights beside the manifest (ABI 57 `device_weight_bytes`)
    assert_eq!(
        working.device_weight_bytes, weights_priced,
        "the word's device_weight_bytes"
    );
    // the image rows a tower's attach allocates are priced and not held before one attaches
    let image_rows = {
        let mut state = crate::plugin::models::models();
        let dev = state.device_of_model(seat.model).expect("the device");
        let (shape, limits, ..) = state.ledger_inputs(&dev, &seat).expect("the limits");
        shape.image_buffer_bytes(&limits)
    };
    let parts_priced = working.pass_scratch_bytes
        + working.graph_bytes
        + working.code_bytes
        + working.exchange_bytes
        + working.weights_prepared_bytes;
    // a whole-input encoder's step buffers are the word's pass scratch, priced beside the resident metadata (ABI 58)
    let pass_scratch_priced = working.pass_scratch_bytes + working.exchange_bytes - image_rows;
    let unattributed = working.bytes.saturating_sub(parts_priced);
    let mut parts = vec![
        weights,
        Part {
            name: "pool",
            held: target.maps,
            priced: report.cache_bytes,
            allocations: 0,
            over: ALLOCATION_GRANULE,
        },
        Part {
            name: "pass_scratch",
            held: target.allocations,
            priced: pass_scratch_priced,
            allocations: target.step_allocations,
            over: INTEGRATED_PRICE_GRANULE,
        },
        Part {
            name: "code",
            held: target.modules,
            priced: working.code_bytes,
            allocations: 0,
            over: ALLOCATION_GRANULE,
        },
    ];
    let total = |held: &Held| {
        held.weights
            + held.maps
            + held.graphs
            + held.modules
            + held.allocations
            + held.drafter_allocations
    };
    let held_target = total(&target);
    // what the process holds past its context also sees what the audit does not
    let past_context = after_target.saturating_sub(after_context);
    let unseen = i128::from(past_context) - i128::from(held_target);
    eprintln!(
        "context={after_context} unattributed={unattributed} held_past_the_context={past_context} audit={held_target} \
         unseen={unseen} process_entry={:?}",
        nvml_process_used_memory(domain, bus, slot)
    );
    if let Some(((sealed_held, sealed_holds), (attached, attached_holds), fixed, _)) = &drafted {
        let steady = attached.drafter_allocations;
        eprintln!(
            "drafter load_peak audit={} card_fall={} steady audit={steady} card_fall={} allocations={} maps={} graphs={} \
             modules={} fixed_priced={fixed}",
            total(sealed_held) - held_target,
            sealed_holds.saturating_sub(after_target),
            attached_holds.saturating_sub(after_target),
            attached.drafter_allocations,
            attached.maps - target.maps,
            attached.graphs - target.graphs,
            attached.modules - target.modules,
        );
        parts.push(Part {
            name: "drafter_fixed",
            held: steady,
            priced: *fixed,
            allocations: attached.drafter_allocation_count,
            over: INTEGRATED_PRICE_GRANULE,
        });
    }
    for part in &parts {
        eprintln!(
            "part={} held={} priced={} gap={}",
            part.name,
            part.held,
            part.priced,
            part.gap()
        );
    }
    crate::driver::audit::report(nvml_free_memory(domain, bus, slot).unwrap_or(0));
    let granule = i128::from(ALLOCATION_GRANULE);
    assert!(
        unattributed <= UNATTRIBUTED_MOST,
        "{unattributed} bytes of the working set are no part's"
    );
    // **the graphs are the one part held to a peak, not to equality at the seal**: the set holds the budget's graphs of
    // whichever pass and widths the steps use, so the price is the budget at the most a graph took, every graph the seal
    // and the instrument recorded at most it, and the graphs the card took at their peak (every recording's fall, the
    // driver keeping what a dropped graph gave back) within it
    let budget = crate::engine::graph_budget_counts(1) as u64;
    let mut recorded: Vec<(usize, u64)> = plain_graphs
        .iter()
        .map(|(_, nodes, fall)| (*nodes, *fall))
        .collect();
    if let Some((.., graphs)) = &drafted {
        recorded.extend(graphs.iter().map(|(_, nodes, fall)| (*nodes, *fall)));
    }
    let peak = target.graphs + recorded.iter().map(|(_, fall)| fall).sum::<u64>();
    let (largest_nodes, largest) = recorded
        .iter()
        .copied()
        .max_by_key(|(_, fall)| *fall)
        .unwrap_or((0, 0));
    // the figure a graph is priced at: the budget's graph on every row fitted to it (sm_86, sm_121a's K-quant row); on
    // sm_121a's MXFP4 row, fitted to the most a node took, the widest graph the test loaded at the row (981 nodes of the
    // 27B's plain pass at 4,276 B, 4,194,756 B against the 4,194,304 B it took)
    let figure = if integrated
        && crate::engine::GraphWeights::of_profile(snapshot.profile.name().ok())
            == crate::engine::GraphWeights::Mxfp4
    {
        largest_nodes as u64 * crate::engine::graphs::SM121A_GRAPH_NODE_BYTES[1].1
    } else {
        working.graph_bytes / budget
    };
    eprintln!(
        "part=graphs held_at_the_seal={} peak={peak} priced={} figure={figure} largest={largest}",
        target.graphs, working.graph_bytes
    );
    assert!(
        target.graphs <= working.graph_bytes,
        "the seal's graphs past their price"
    );
    assert!(
        peak <= working.graph_bytes,
        "the graphs' peak {peak} past their price"
    );
    assert!(
        i128::from(figure).abs_diff(i128::from(largest)) < ALLOCATION_GRANULE as u128,
        "a graph priced {figure} against the largest measured {largest}"
    );
    // an allocation whose fall read zero was not measured (a failed reading on a card that shares the host's memory)
    let unmeasured = crate::driver::audit::sums().unmeasured;
    assert!(
        !integrated || unmeasured.is_empty(),
        "allocations whose fall read zero: {unmeasured:?}"
    );
    let wrong: Vec<&str> = parts
        .iter()
        .filter(|part| !part.holds_its_price(integrated))
        .map(|part| part.name)
        .collect();
    assert!(
        wrong.is_empty(),
        "held against priced past a granule: {wrong:?}"
    );
    // **the drafter's fixed part is never priced under what it holds** on a card that shares the host's memory, where it
    // is priced by that card's own granule (the drafter review of 9a66cc82d): held at or under its price, and still
    // within one granule of it
    if integrated && let Some(drafter) = parts.iter().find(|part| part.name == "drafter_fixed") {
        assert!(
            drafter.held <= drafter.priced,
            "the drafter's fixed part holds {} B past its price of {} B",
            drafter.held,
            drafter.priced
        );
    }
    // an integrated card's driver takes its memory in chunks the audit's readings fall between (4,194,304 B unseen
    // on the 0.8B), so what the audit does not name is held to the contract's unattributed bound there
    let unseen_most = if integrated {
        i128::from(UNATTRIBUTED_MOST)
    } else {
        granule
    };
    assert!(
        unseen.abs() < unseen_most,
        "the process holds {past_context} bytes past its context and the audit names {held_target}"
    );

    // **the host's order gives everything back** (tools/tenta's `release_the_sealed`: each model's workspace, then the
    // model, its drafter after the target, then the device): every word answers OK with the model resident at its
    // workspace's release, nothing of the loads stays on the card's ledger, and the device closes with no live allocation
    let loaded = holds();
    let card = crate::plugin::models::models()
        .device_of_model(seat.model)
        .expect("the device")
        .card
        .clone();
    adapter
        .release_workspace(seat.workspace, &context)
        .expect("the target's workspace, its model resident");
    adapter
        .release_model(seat.model, &context)
        .expect("the target released");
    if let Some((drafter_seat, drafter_context)) = drafter_handles {
        adapter
            .release_workspace(drafter_seat.workspace, &drafter_context)
            .expect("the drafter's workspace, its model resident");
        adapter
            .release_model(drafter_seat.model, &drafter_context)
            .expect("the drafter released once its target is");
    }
    assert_eq!(
        card.ledger().backed(),
        0,
        "the card's ledger backs nothing once every model is released"
    );
    drop(card);
    let released = holds();
    adapter.close_device(device).expect("the device closes");
    let closed = holds();
    adapter.destroy(backend).expect("the backend goes");
    let destroyed = holds();
    eprintln!(
        "release before_context={} context={after_context} loaded={loaded} released={released} closed={closed} \
         destroyed={destroyed}",
        before_context.unwrap_or(0)
    );
    // everything of the loads goes back but the decode graphs' memory, which the driver keeps while the context lives (on
    // the 3090: the graphs' measured peak to the byte at every model); the context itself outlives the backend's destroy
    if before_context.is_some() {
        assert!(
            released <= after_context + peak + ALLOCATION_GRANULE,
            "the card holds {released} bytes once the models are released, past the context's {after_context} and the \
             graphs' peak {peak}"
        );
    }
}
