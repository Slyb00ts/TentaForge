// =============================================================================
// File: tests.rs
// Description: The refusal paths, the structural rules, and the two places this crate would drift
//              apart from something else if nothing checked.
// =============================================================================

use crate::capability;
use crate::error::{CpuRefusal, ShapeDefect};
use crate::executor::{self, SubmissionKey};
use crate::host;
use crate::hosting;
use crate::kernels;
use crate::matrix::{self, CpuWorld};
use crate::plugin;
use crate::region::{self, CpuOperation, CpuRegion, InputDistribution};
use std::fs;
use std::num::NonZeroUsize;
use std::path::Path;
use tenta_device::plugin::api::{OptionalApiTable, PluginTables};
use tenta_device::plugin::error::{ActiveResource, PluginRefusal, RefusalCode};
use tenta_device::plugin::ffi as core_ffi;
use tenta_device::plugin::groups::{CapabilityPredicate, GroupFunction, PLUGIN_FUNCTION_GROUPS};
use tenta_device::plugin::hosting::{BackendAdapter, InProcessAdapter};
use tenta_device::plugin::lifecycle::LifecyclePhase;
use tenta_device::plugin::registry::{
    AdapterRegistry, PluginDeclaration, PredicateSet, RegisteredPlugin,
};
use tenta_device::plugin::repr::{
    ArtifactRepr, BackendHandle, BackendSubmitIdentity, ContentHashRepr, DeviceHandle,
    OperationAttemptKeyRepr, QueueHandle, SecurityEnvelope, SliceRepr,
};
use tenta_device::plugin::session::EventRetentionPolicy;
use tenta_device::plugin::status::Status;

const CPU_REGISTERED_EVENT_RECORD_ALLOWANCE: usize = 1;

fn cpu_registered_event_retention_policy() -> EventRetentionPolicy {
    EventRetentionPolicy::new(
        NonZeroUsize::new(CPU_REGISTERED_EVENT_RECORD_ALLOWANCE)
            .expect("the CPU registered-session allowance is nonzero"),
    )
}

// ---- structural rules ---------------------------------------------------------------------------

/// Every `unsafe` in this crate is in one module, and every one of them has a justification.
///
/// Read out of the files rather than remembered at review, and both directions: a block outside
/// `ffi.rs` fails, and a block inside it without a `SAFETY:` comment fails too.
#[test]
fn unsafe_lives_in_exactly_one_module() {
    let source = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src"));
    // The needles are assembled rather than written, so this file — which scans every file of the
    // crate including itself — does not contain the very strings it is looking for.
    let block = concat!("unsafe", " {");
    let function = concat!("unsafe", " fn");
    let allowance = concat!("allow(", "unsafe_code)");
    let mut blocks = 0_usize;
    let mut justifications = 0_usize;
    for entry in fs::read_dir(source).expect("the crate can read its own sources") {
        let path = entry.expect("a readable directory entry").path();
        if path.extension().and_then(|value| value.to_str()) != Some("rs") {
            continue;
        }
        let name = path
            .file_name()
            .and_then(|value| value.to_str())
            .unwrap_or_default()
            .to_owned();
        let text = fs::read_to_string(&path).expect("a readable source file");
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("//") {
                if trimmed.contains("SAFETY:") && name == "ffi.rs" {
                    justifications += 1;
                }
                continue;
            }
            if trimmed.contains(block) || trimmed.contains(function) {
                assert_eq!(
                    name, "ffi.rs",
                    "an unsafe block escaped the one module that is allowed one: {name}"
                );
                blocks += 1;
            }
            if trimmed.contains(allowance) {
                assert_eq!(
                    name, "ffi.rs",
                    "unsafe_code was allowed outside `ffi.rs`: {name}"
                );
            }
        }
    }
    assert!(blocks > 0, "the structural test found no unsafe to guard");
    assert_eq!(
        blocks, justifications,
        "{blocks} unsafe blocks and {justifications} SAFETY comments: one of them is unjustified"
    );
}

/// The backend does not depend on the reference it is compared against.
///
/// `ADR-0002`: the CPU reference stops being a reference the moment a backend shares code with it.
/// A dev-dependency is the differential test linking both, which is what a differential test is; a
/// normal dependency would be the backend calling the definition it is supposed to be compared to.
#[test]
fn the_backend_does_not_depend_on_the_reference() {
    let manifest = fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
        .expect("the crate can read its own manifest");
    let mut section = String::new();
    let mut normal = Vec::new();
    for line in manifest.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            section = line.to_owned();
            continue;
        }
        if section == "[dependencies]"
            && !line.is_empty()
            && !line.starts_with('#')
            && let Some((name, _)) = line.split_once('=')
        {
            normal.push(name.trim().to_owned());
        }
    }
    assert!(
        !normal.iter().any(|name| name == "tenta-reference"),
        "the CPU backend must not depend on the reference: {normal:?}"
    );
    assert_eq!(
        normal,
        vec![
            "tenta-core-types",
            "tenta-device",
            "tenta-quant",
            "tenta-execution-artifact",
            "tenta-schedule",
            "tenta-plan",
            // The shared pool accounting of ABI 50's one-budget pool (`one_budget::PoolMode`), without the crate's store.
            "tenta-cache",
            // The shared pool manager's device traits (ADR-0069 step 2b), which `pool_device` answers.
            "tenta-pool-runtime",
            "tenta-conformance",
            "sha2",
            "tenta-cpu-simd",
            // `tenta-exp` v1 for the graph Sigmoid (TF-P02-080 decision S6-14).
            "tenta-numerics",
            // The Piper voice's shared definitions: weights by node scope, the Philox draws, the duration plan (ABI 35 group 34).
            "tenta-tts"
        ],
        "the crate grew a dependency nobody in TF-P02-028 asked for"
    );
}

/// What this backend declares, predicate by predicate, with the reason for each answer.
///
/// Over every predicate the ABI defines, not only the ones this backend holds: the rule is as much
/// about what is *not* declared, and a check over the held ones alone would pass for a backend that
/// declared everything. The expectations are written here rather than in `capability.rs` on
/// purpose — the declaration there is read off [`capability::cpu_capabilities`] by the ABI's own
/// rule, so a copy of the answer beside it would be a second source of truth, while a copy of the
/// answer in a test is the thing that fails when the first one moves.
#[test]
fn probe_reports_no_false_support() {
    let derived = capability::declared_predicates();
    /// One predicate, whether this backend holds it, and why.
    type PredicateCase = (CapabilityPredicate, bool, &'static str);
    let expectations: [PredicateCase; 65] = [
        (
            CapabilityPredicate::ModelEncodeFirst,
            true,
            "the post-norm cross-encoder answers the first position's hidden row (ABI 68, ADR-0013 amendment of \
             2026-12-01 on the first position); a text encoder refuses the code UNSUPPORTED",
        ),
        (
            CapabilityPredicate::MemoryAndCopy,
            true,
            "alloc, free and copy are implemented and the scope is confirmed",
        ),
        (
            CapabilityPredicate::AnyCoreInference,
            true,
            "six operators over a catalogue of regions, under one versioned operator profile",
        ),
        (
            CapabilityPredicate::DurableAttemptQuery,
            false,
            "no durable store, so no answer about an attempt of an incarnation that is gone",
        ),
        (
            CapabilityPredicate::StateBinding,
            true,
            "state is materialised outside any executable and addressed by block",
        ),
        (
            CapabilityPredicate::StateEncoding,
            false,
            "one representation profile and no transcode graph",
        ),
        (
            CapabilityPredicate::StateTiering,
            false,
            "one memory space, so no tier to enumerate",
        ),
        (
            CapabilityPredicate::PersistentTier,
            false,
            "nothing survives the process",
        ),
        (
            CapabilityPredicate::BatchMutation,
            false,
            "no safe point at which a batch could be mutated",
        ),
        (
            CapabilityPredicate::ManagedGraphAdapter,
            false,
            "the queues, memory and regions are the runtime's: a programmable adapter",
        ),
        (
            CapabilityPredicate::DistributedOrInterop,
            false,
            "no peer, no registered memory, no collective",
        ),
        (
            CapabilityPredicate::ModelArtifactLoad,
            true,
            "group 13 loads onnx-graph v1 heads; its decoder words answer UNSUPPORTED \
             (TF-P02-080 S3)",
        ),
        (
            CapabilityPredicate::MemoryCapabilities,
            true,
            "a declared total and a declared maximum allocation, both enforced by `alloc`",
        ),
        (
            CapabilityPredicate::DurableAttemptDedupe,
            false,
            "no durable store, so nothing to deduplicate a dispatch against",
        ),
        (
            CapabilityPredicate::OpenedDeviceIdentity,
            false,
            "no retained hardware context: the CPU backend has no PCI identity to report",
        ),
        (
            CapabilityPredicate::ModelExecutionState,
            true,
            "resident encoders own vacant seats, bindings, actual FP16 cache and capacity",
        ),
        (
            CapabilityPredicate::ServingSupport,
            true,
            "resident encoder placement ledgers and seat observations are implemented; prefixes are refused",
        ),
        (
            CapabilityPredicate::ModelStepRows,
            true,
            "the qwen35-hybrid's decode steps of several seats in one call and the Whisper \
             decoder's steps, every row into its own destination (ADR-0038, TF-P02-104 slice 3)",
        ),
        (
            CapabilityPredicate::PlacementCapabilities,
            true,
            "one tier of host memory from the operating system, and the two sizing words refused \
             because no model runs here (ADR-0039, TF-P02-068 slice S6)",
        ),
        (
            CapabilityPredicate::WeightStreaming,
            false,
            "no model is loaded here, so no weight streams from a spill file (ADR-0040)",
        ),
        (
            CapabilityPredicate::ModelEncode,
            true,
            "verified kind4/kind6 encoders implement whole-pass hidden and selected-head outputs",
        ),
        (
            CapabilityPredicate::ModelEncodeMean,
            true,
            "whole-pass resident encoding computes normalized mean-hidden outputs",
        ),
        (
            CapabilityPredicate::TensorGraph,
            true,
            "the graph executor runs onnx-graph v1 heads, YuNet end to end (TF-P02-080 S3)",
        ),
        (
            CapabilityPredicate::SpeculativeVerify,
            false,
            "a qwen35-hybrid seat folds each verified row into a recurrent state no truncation \
             gives back, and no CPU drafter makes a state snapshot per row worth its copies",
        ),
        (
            CapabilityPredicate::SpeculativeDraft,
            false,
            "drafting is declared only beside verification",
        ),
        (
            CapabilityPredicate::DeviceSpan,
            false,
            "one device and no decoder layers, so there is nothing to split across devices",
        ),
        (
            CapabilityPredicate::ComputePrecision,
            true,
            "the dense encoders activation format (exact f32 or Q8 blocks) is a plan role, every other role is native only",
        ),
        (
            CapabilityPredicate::TensorSpan,
            false,
            "one device and no tensor-parallel group, so there is no group to declare",
        ),
        (
            CapabilityPredicate::TensorComposition,
            false,
            "no tensor-parallel group, so every model is one device's and has no composition",
        ),
        (
            CapabilityPredicate::TensorExchange,
            false,
            "no tensor-parallel group of its own, so it joins none across plugin instances",
        ),
        (
            CapabilityPredicate::CacheSharing,
            true,
            "a qwen35-hybrid prefix is a host copy of the seat at the handle's positions (ADR-0052)",
        ),
        (
            CapabilityPredicate::RecurrentSnapshots,
            true,
            "the copies are the snapshot pages, in host memory under the host's budget (ADR-0053)",
        ),
        (
            CapabilityPredicate::PrefixTransfer,
            false,
            "it shares no prefix, so it has no prefix image to move (ADR-0054)",
        ),
        (
            CapabilityPredicate::BatchedPrefill,
            true,
            "the qwen35-hybrid packs several seats' prompt chunks into one pass, each row its seat's \
             own bits (ADR-0058, TF-P02-104 slice 3)",
        ),
        (
            CapabilityPredicate::SpeechWindow,
            true,
            "the Whisper engine's three group 32 words and the step word's cross-attention over \
             profile kind 8 (TF-P02-118; `whisper_abi_tests` runs them on the real base model), and \
             the vision tower's image windows over profile kind 10 (ADR-0065)",
        ),
        (
            CapabilityPredicate::GreedyRows,
            true,
            "step_greedy and prefill_greedy answer the pick of the ordinary word's row (ADR-0063)",
        ),
        (
            CapabilityPredicate::GreedyVerify,
            false,
            "it answers no verify row into caller storage either; the greedy verify extends the \
             greedy rows (ABI 33)",
        ),
        (
            CapabilityPredicate::SpeechSynthesis,
            true,
            "it speaks the Piper voice (ABI 35, ADR-0013 amendment of 2026-11-01): `get_voice` and \
             `synthesize` over the `piper-vits` profile (kind 9, schedule class 3)",
        ),
        (
            CapabilityPredicate::AsyncStep,
            true,
            "it completes a step inside the enqueue (ABI 36, ADR-0064): max_in_flight 1, no overlap to offer",
        ),
        (
            CapabilityPredicate::TowerAttachment,
            true,
            "its vision tower (profile kind 10, ADR-0065) pairs with a qwen35-hybrid, whose prompt \
             passes substitute the tower's rows and turn them by IMROPE (ABI 38, TF-P02-104 slice \
             4); any other text model is refused by name",
        ),
        (
            CapabilityPredicate::SharedGraphWeights,
            true,
            "its graph loads keep the weights span as one shared allocation (ABI 39, ADR-0013 \
             amendment of 2026-11-01): `share_graph_weights` takes a reference on it",
        ),
        (
            CapabilityPredicate::RefusalReason,
            true,
            "the reason of the last refusal is recorded where a resident word refuses and answered by get_refusal_reason (ABI 42)",
        ),
        (
            CapabilityPredicate::SpeechBatch,
            true,
            "it speaks up to 16 voice requests a call (ABI 43, ADR-0013 amendment of 2026-11-04): `synthesize_rows` runs the              rows side by side on the pool, each exactly the single word's answer",
        ),
        (
            CapabilityPredicate::SampledRows,
            false,
            "it declares no greedy verify, which the sampled words extend, and draws no pick of its own: the host samples \
             its rows (ABI 45, ADR-0013 amendment of 2026-11-10)",
        ),
        (
            CapabilityPredicate::SpeculativeSampling,
            false,
            "it declares no sampled words and no drafter, which the speculative words extend (ABI 46, ADR-0013 \
             amendment of 2026-11-10 on speculative sampling)",
        ),
        (
            CapabilityPredicate::UnitTiers,
            false,
            "it declares no weight-streaming group, which the unit-tier words join, and has no engine for a profile \
             whose weights move by unit (ABI 47, ADR-0013 amendment of 2026-11-12 on unit tiers)",
        ),
        (
            CapabilityPredicate::ChainedGreedy,
            false,
            "it completes a step inside the enqueue (max_in_flight 1), so it has no overlap for a chained pick to hide (ABI 44, ADR-0013 amendment of 2026-11-06)",
        ),
        (
            CapabilityPredicate::ChainedSampled,
            false,
            "no chained greedy step, so no chained sampled pick beside it (ABI 70, ADR-0013 amendment of 2026-12-04)",
        ),
        (
            CapabilityPredicate::SampledSoftCap,
            false,
            "it draws no sampled pick of its own, so none applies a soft-cap: the host draws its rows by the one \
             definition, which caps them (ABI 71, ADR-0013 amendment of 2026-12-04 on the soft-cap)",
        ),
        (
            CapabilityPredicate::SeatLifecycle,
            true,
            "a qwen35-hybrid seat is allocated at acquire_seat and freed at retire_seat (ABI 41, ADR-0067 step 3); \
             every other family keeps only the ids",
        ),
        (
            CapabilityPredicate::SeatImage,
            false,
            "it declares no prefix-transfer group, which the seat image words generalise, and its hybrid engine \
             moves no seat out of memory yet (ABI 49, ADR-0013 amendment of 2026-11-14 on seat images)",
        ),
        (
            CapabilityPredicate::OneBudgetPool,
            true,
            "a POOL_ONE_BUDGET workspace's ids cost only their tables: the begin reserves no seat and every decoder \
             or Whisper seat, the first included, is a record of P, still charged to the load's ledger (ABI 50, \
             ADR-0013 amendment of 2026-11-14 on the one-budget pool; the memory contract's C2.2)",
        ),
        (
            CapabilityPredicate::SeatPin,
            false,
            "the CPU moves no seat's blocks to make room, so a pin would order nothing (ABI 53, ADR-0013 amendment of \
             2026-11-16 on the seat pin)",
        ),
        (
            CapabilityPredicate::PrefixTransferAsync,
            false,
            "the CPU declares no prefix transfer (group 30), so it has no image to move asynchronously (ABI 54,              ADR-0013 amendment of 2026-11-17 on asynchronous prefix transfers)",
        ),
        (
            CapabilityPredicate::SeatSpill,
            false,
            "the CPU keeps no host key/value store beside its one budget, so it has nowhere to spill a seat's blocks              (ABI 56, ADR-0013 amendment of 2026-11-17 on the seat spill and the stage working set)",
        ),
        (
            CapabilityPredicate::StageWorkingSet,
            false,
            "the CPU spans no model by layers (ABI 56)",
        ),
        (
            CapabilityPredicate::PrefixSpill,
            false,
            "the CPU keeps no host key/value store beside its one budget, so it has nowhere to spill a cached prefix's              blocks (ABI 59, ADR-0013 amendment of 2026-11-18 on the prefix spill)",
        ),
        (
            CapabilityPredicate::DiskDirectory,
            true,
            "the CPU's key/value disk tier (plan role 21) makes its unnamed file in the directory group 46 names (ABI 66, \
             ADR-0013 amendment of 2026-11-22 on the disk directory; ADR-0069 B3 step 2)",
        ),
        (
            CapabilityPredicate::TensorGraphAsync,
            true,
            "the CPU runs a graph call at its enqueue and keeps its outputs to the collect (ABI 67, ADR-0013 amendment \
             of 2026-12-01 on graph calls in flight)",
        ),
        (
            CapabilityPredicate::PromptChunkRun,
            false,
            "the CPU declares no group 48: a seat's prompt chunks are its steps one word each (ABI 72, ADR-0013 \
             amendment of 2026-12-04 on the prompt chunk run)",
        ),
        (
            CapabilityPredicate::PrefixAtOwnEnd,
            false,
            "the CPU rings no lane: its Gemma 4 seats keep every position and share no prefix, and its only shared \
             prefix, a qwen35-hybrid seat's, already attaches at its own end through group 29 (ABI 73, ADR-0013 \
             amendment of 2026-12-05 on a prefix at its own end)",
        ),
        (
            CapabilityPredicate::RegionLending,
            false,
            "the CPU declares no group 44, so it has no region of its own memory to lend (ABI 76, ADR-0013 amendment \
             of 2026-12-08 on lent regions)",
        ),
        (
            CapabilityPredicate::StepSideRows,
            false,
            "the CPU serves no routed-stream model (schedule class 5), whose step alone reads side rows (ABI 78,              ADR-0013 amendment of 2026-12-08 on step side rows)",
        ),
        (
            CapabilityPredicate::SideRowsBehind,
            false,
            "the CPU reads no side rows, so no chained step of it waits for rows staged behind it (ABI 79, ADR-0013 \
             amendment of 2026-12-10 on side rows behind a step in flight)",
        ),
        (
            CapabilityPredicate::SpeechPatches,
            false,
            "the CPU serves no seated speech model that steps a patch at a time; VoxCPM2's CPU code is the host \
             oracle, not a served road (ABI 87, ADR-0013 amendment of 2026-12-17 on speech patches)",
        ),
    ];
    for (predicate, expected, why) in expectations {
        assert_eq!(
            derived.holds(predicate),
            expected,
            "the declaration says something different about {predicate}: {why}"
        );
    }
    // And the list above is the whole list: a predicate the ABI grew and this test did not name
    // would otherwise go unchecked.
    for predicate in tenta_device::plugin::registry::CAPABILITY_PREDICATES {
        assert!(
            expectations.iter().any(|(named, _, _)| *named == predicate),
            "{predicate} is a predicate of this ABI and this test says nothing about it"
        );
    }
}

/// The declaration and the offered function tables are one statement.
///
/// Both directions, over every row of chapter 34's table: a group offered without the declaration
/// admitting it is false support, and a group the declaration admits and the tables do not offer is
/// a capability with no path behind it. `holds_for` is the ABI's own evaluator, so a compound
/// presence condition is evaluated here the way the registry evaluates it rather than being
/// approximated by a match this crate would have to keep in agreement.
#[test]
fn the_declaration_and_the_offered_groups_are_one_statement() {
    let tables = plugin::tables();
    let declared = capability::declared_predicates();
    let mut offered = 0_usize;
    for entry in PLUGIN_FUNCTION_GROUPS {
        let admitted = entry
            .presence()
            .holds_for(|predicate| declared.holds(predicate));
        assert_eq!(
            tables.offers(entry.group()).expect("valid tables"),
            admitted,
            "{} is offered={} and admitted={} ({})",
            entry.group(),
            tables.offers(entry.group()).expect("valid tables"),
            admitted,
            entry.presence().describe()
        );
        if admitted {
            offered += 1;
        }
    }
    assert_eq!(
        offered, 28,
        "the offered group count moved: core, telemetry, memory, queues/events, executable, state, \
         placement capabilities, model-artifact load, tensor graph, model execution state, serving support, model step rows, \
         model encode, batched prefill, speech window, speech synthesis, speech batch, shared graph weights, tower attachment, compute precision, seat lifecycle, greedy rows, cache sharing, recurrent snapshots, refusal reason, async step, disk directory, \
         tensor graph async"
    );
}

// ---- registration refusals ----------------------------------------------------------------------

#[test]
fn registration_admits_this_backend() {
    let tables = plugin::tables();
    let mut registry = AdapterRegistry::new();
    let admitted = hosting::register(&mut registry, &tables).expect("the CPU backend registers");
    assert!(admitted.generation() > 0);
    assert!(admitted.admits(tenta_device::plugin::groups::FunctionGroup::Executable));
    assert!(!admitted.admits(tenta_device::plugin::groups::FunctionGroup::PersistentState));
}

#[test]
fn registration_refuses_a_capability_without_its_group() {
    let tables = plugin::tables();
    // A declaration one predicate wider than the tables cover: state encoding, whose group this
    // backend does not offer.
    let widened = capability::declared_predicates().with(CapabilityPredicate::StateEncoding);
    let declaration = PluginDeclaration::new(&tables, widened, &[]);
    let refusal = AdapterRegistry::new()
        .register(&declaration)
        .expect_err("a capability without its group is refused");
    assert_eq!(refusal.code(), RefusalCode::CAPABILITY_WITHOUT_GROUP);
}

#[test]
fn registration_refuses_a_group_without_its_capability() {
    let tables = plugin::tables();
    // The state group is offered and the declaration does not admit it: a path nothing gates.
    let narrowed = PredicateSet::empty()
        .with(CapabilityPredicate::MemoryAndCopy)
        .with(CapabilityPredicate::MemoryCapabilities)
        .with(CapabilityPredicate::AnyCoreInference);
    let declaration = PluginDeclaration::new(&tables, narrowed, &[]);
    let refusal = AdapterRegistry::new()
        .register(&declaration)
        .expect_err("a group without its capability is refused");
    assert_eq!(refusal.code(), RefusalCode::GROUP_WITHOUT_CAPABILITY);
}

/// A completion handler that is never called.
///
/// `register_callback` is driven while the backend is draining, so the registration is refused and
/// nothing is ever delivered to this. It exists because the ABI takes a function, not an option.
extern "C" fn draining_completion(
    _identity: *const BackendSubmitIdentity,
    _context: u32,
) -> Status {
    Status::OK
}

/// The queues/events group this backend implements is one the registry admits.
///
/// **This test used to read the opposite way, and the refusal it read back was the ABI's defect
/// rather than this backend's.** Chapter 34 gated the group on `MemoryAndCopy` *and* event
/// capabilities; this backend has neither asynchronous work nor interop, so eight implemented
/// functions — including the only ones in the whole ABI that can look at an event — could not be
/// offered by a backend that confirms the entire scope chapter 11.1 defines them inside.
/// `TF-P02-072` corrected the condition. What is checked here now is both directions: the group
/// registers with the declaration this backend actually makes, and it is still refused to a
/// declaration without the scope that defines it.
#[test]
fn the_queues_group_registers_on_the_scope_that_defines_it() {
    let offered = PluginTables {
        queues_events: OptionalApiTable::present(plugin::queues_table()),
        ..plugin::tables()
    };
    let declaration = PluginDeclaration::new(&offered, capability::declared_predicates(), &[]);
    AdapterRegistry::new()
        .register(&declaration)
        .expect("the group rests on the scope this backend confirms");

    // And the scope is still required: without `MemoryAndCopy` the same tables are refused, so the
    // group is gated rather than ungated.
    let narrowed = PredicateSet::empty()
        .with(CapabilityPredicate::AnyCoreInference)
        .with(CapabilityPredicate::StateBinding);
    let ungated = PluginDeclaration::new(&offered, narrowed, &[]);
    let refusal = AdapterRegistry::new()
        .register(&ungated)
        .expect_err("a group without the scope that defines it is refused");
    assert_eq!(refusal.code(), RefusalCode::GROUP_WITHOUT_CAPABILITY);
}

/// The declared memory limits are limits, not decoration.
///
/// `MemoryCapabilities` holds for this backend because `DeviceLimits::total_memory_bytes` and
/// `max_allocation_bytes` are both above zero, and a declared number nothing enforced would be the
/// false support this card is about. The total is the machine's `MemTotal` (ADR-0016 amendment of
/// 2026-11-17, no 4 GiB policy), which nothing is ever held past: a promise of the whole machine is
/// refused, since `MemAvailable` less the kernel's reserve is less. Both are read back through the
/// ABI's own `alloc`.
#[test]
fn allocation_beyond_the_declared_limits_is_refused() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("the lower trusted fixture builds");
    let generation = adapter.generation();
    let world = CpuWorld::fixed();
    let backend = adapter
        .create(world.create_info(u32::try_from(generation).unwrap_or(1)))
        .expect("created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");
    let limits = capability::cpu_capabilities().limits;
    assert!(limits.total_memory_bytes > 0 && limits.max_allocation_bytes > 0);
    #[cfg(target_os = "linux")]
    assert_eq!(limits.total_memory_bytes, meminfo_field("MemTotal"));

    let tables = plugin::tables();
    let memory = tables
        .memory
        .as_ref()
        .expect("valid tables")
        .expect("the memory group");
    let alloc = memory.alloc.expect("alloc is present");
    let allocate = |bytes: u64| {
        tenta_device::plugin::ffi::call_out(
            tenta_device::plugin::groups::GroupFunction::Alloc,
            u64::MAX,
            |out| alloc(device, bytes, out),
        )
    };

    // One byte past the declared maximum allocation is refused, and the declared maximum is not.
    assert!(allocate(limits.max_allocation_bytes).is_ok());
    assert!(allocate(limits.max_allocation_bytes + 1).is_err());

    // The declared total is the machine: a promise of all of it never has backing.
    let page = crate::placement::page_bytes();
    assert!(
        executor::backend()
            .reserve_memory(
                crate::memory_budget::ChargeClass::Fixed,
                limits.total_memory_bytes
            )
            .is_err(),
        "the whole machine is never promised"
    );
    // A real backing and a future model promise consume the one ledger, its room stated here as a short machine's
    // would be (the allocation made above already out of it).
    let existing = crate::memory_budget::charge(limits.max_allocation_bytes, page).expect("page");
    let bound = 4_u64 << 30;
    executor::backend().set_physical_room_for_test(Some(Some(bound - existing)));
    let promised = executor::backend().promised_memory();
    let promise = executor::backend()
        .reserve_memory(
            crate::memory_budget::ChargeClass::Fixed,
            bound - existing - promised,
        )
        .expect("future reservation");
    assert!(
        allocate(page).is_err(),
        "one page beyond the ledger's bound"
    );
    executor::backend()
        .refund_memory(crate::memory_budget::ChargeClass::Fixed, promise, 0)
        .expect("promise rollback");
    assert!(
        allocate(page).is_ok(),
        "legal work after refusal and rollback"
    );
    host::reset();
}

#[test]
fn registration_refuses_a_capability_without_its_required_function() {
    let mut tables = plugin::tables();
    if let Some(state) = tables.state.as_mut().expect("valid tables") {
        state.materialize_state = None;
    }
    let declaration = PluginDeclaration::new(&tables, capability::declared_predicates(), &[]);
    let refusal = AdapterRegistry::new()
        .register(&declaration)
        .expect_err("a null pointer where the capability names a function is refused");
    assert_eq!(refusal.code(), RefusalCode::CAPABILITY_WITHOUT_FUNCTION);
}

#[test]
fn registration_refuses_a_wrong_struct_size() {
    for mutate in [
        (|tables: &mut PluginTables| tables.struct_size += 8) as fn(&mut PluginTables),
        |tables: &mut PluginTables| {
            if let Some(memory) = tables.memory.as_mut().expect("valid tables") {
                memory.struct_size += 8;
            }
        },
    ] {
        let mut tables = plugin::tables();
        mutate(&mut tables);
        let declaration = PluginDeclaration::new(&tables, capability::declared_predicates(), &[]);
        let refusal = AdapterRegistry::new()
            .register(&declaration)
            .expect_err("a declared size that is not this build's is refused");
        assert_eq!(refusal.code(), RefusalCode::STRUCT_SIZE_MISMATCH);
    }
}

/// A version that is not this build's is refused, older and newer alike.
///
/// The two versions are computed from `PLUGIN_ABI_VERSION` rather than written as literals. They
/// used to be `[0, 2]`, and the day the ABI version became 2 the "newer" case became the supported
/// one — so a registration that had to be refused was asserted to be refused and quietly was not.
#[test]
fn registration_refuses_another_abi_version() {
    use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
    for version in [
        PLUGIN_ABI_VERSION.saturating_sub(1),
        PLUGIN_ABI_VERSION.saturating_add(1),
    ] {
        let mut tables = plugin::tables();
        tables.abi_version = tenta_device::plugin::version::AbiVersion(version);
        let declaration = PluginDeclaration::new(&tables, capability::declared_predicates(), &[]);
        let refusal = AdapterRegistry::new()
            .register(&declaration)
            .expect_err("another ABI version is refused, older and newer alike");
        assert_eq!(
            refusal.code(),
            RefusalCode::ABI_VERSION_MISMATCH,
            "version {version}"
        );
    }
}

/// Every table this backend declares says the size this build defines.
///
/// The sizes come from `size_of` on both sides, so the pair cannot be kept in agreement by hand:
/// mutating either one is what the test above refuses, and this one is the positive direction.
#[test]
fn every_declared_struct_size_is_the_size_of_its_table() {
    let tables = plugin::tables();
    assert_eq!(tables.struct_size, std::mem::size_of::<PluginTables>());
    tables.admit().expect("the declared layout is this build's");
}

// ---- refusal mapping ----------------------------------------------------------------------------

/// No refusal of this backend maps to `Unsupported`.
///
/// Chapter 34: a required operation may not answer with a general `Unsupported` once the path has
/// been activated. The way to keep that is to have no arm that can produce one, and this is the
/// check over every variant and every payload.
#[test]
fn unsupported_is_unreachable() {
    let shapes = CpuRefusal::all_shapes();
    assert!(shapes.len() > 20, "the enumeration missed variants");
    for refusal in shapes {
        assert_ne!(
            refusal.status(),
            Status::UNSUPPORTED,
            "{refusal} would answer `Unsupported` after the path was activated"
        );
        assert_ne!(refusal.status(), Status::OK, "{refusal} answers success");
    }
}

// ---- submission identity ------------------------------------------------------------------------

fn base_identity() -> BackendSubmitIdentity {
    BackendSubmitIdentity {
        struct_size: std::mem::size_of::<BackendSubmitIdentity>(),
        submission_intent: 7,
        snapshot_hash: ContentHashRepr {
            digest: [1; 32],
            schema_name: [2; 32],
            schema_version: 3,
            schema_name_len: 4,
        },
        attempt: OperationAttemptKeyRepr {
            operation_kind: 5,
            sequence: 6,
            incarnation: 7,
            recovery_domain: 8,
            portable_identity: ContentHashRepr {
                digest: [9; 32],
                schema_name: [10; 32],
                schema_version: 11,
                schema_name_len: 12,
            },
        },
        state_read_lease_ids: SliceRepr::empty(),
        security: SecurityEnvelope {
            security_context: 13,
            tenant: 14,
        },
    }
}

/// This backend's owned submission key means exactly what the ABI's own comparison means.
///
/// Two definitions of "the same submission" would be the pair this tree has been bitten by, so the
/// two are compared over one mutation per field. A field the key forgets shows up here as a pair
/// that `same_submission` calls different and the key calls equal.
#[test]
fn submission_key_agrees_with_same_submission() {
    let base = base_identity();
    let mutations: Vec<fn(&mut BackendSubmitIdentity)> = vec![
        |identity| identity.submission_intent += 1,
        |identity| identity.snapshot_hash.digest[0] ^= 1,
        |identity| identity.snapshot_hash.schema_name[0] ^= 1,
        |identity| identity.snapshot_hash.schema_version += 1,
        |identity| identity.snapshot_hash.schema_name_len += 1,
        |identity| identity.attempt.operation_kind += 1,
        |identity| identity.attempt.sequence += 1,
        |identity| identity.attempt.incarnation += 1,
        |identity| identity.attempt.recovery_domain += 1,
        |identity| identity.attempt.portable_identity.digest[31] ^= 1,
        |identity| identity.attempt.portable_identity.schema_name[31] ^= 1,
        |identity| identity.attempt.portable_identity.schema_version += 1,
        |identity| identity.attempt.portable_identity.schema_name_len += 1,
        |identity| identity.security.security_context += 1,
        |identity| identity.security.tenant += 1,
    ];
    assert!(base.same_submission(&base));
    assert_eq!(SubmissionKey::of(&base), SubmissionKey::of(&base));
    for (index, mutate) in mutations.iter().enumerate() {
        let mut changed = base;
        mutate(&mut changed);
        assert!(
            !base.same_submission(&changed),
            "mutation {index} did not change the ABI's idea of the submission"
        );
        assert_ne!(
            SubmissionKey::of(&base),
            SubmissionKey::of(&changed),
            "mutation {index} changed the submission and not this backend's key for it"
        );
    }
    // The lease slice is deliberately outside both: two descriptors over the same leases are two
    // addresses, and an equality that compared them would answer "different" for a message that
    // made a round trip through the bridge.
    let mut relocated = base;
    let leases = [1_u64, 2];
    relocated.state_read_lease_ids = SliceRepr::of(&leases);
    assert!(base.same_submission(&relocated));
    assert_eq!(SubmissionKey::of(&base), SubmissionKey::of(&relocated));
}

// ---- regions ------------------------------------------------------------------------------------

#[test]
fn the_matrix_region_is_in_the_catalogue() {
    let catalogue = region::catalogue();
    assert!(
        catalogue.len() > 40,
        "the catalogue is thinner than expected"
    );
    let wanted = catalogue.iter().find(|entry| {
        entry.operation == CpuOperation::ResidualAdd
            && entry.distribution == InputDistribution::Uniform
            && entry.stride == 1
            && entry.ragged_step == 0
    });
    assert!(
        wanted.is_some(),
        "the matrix region is not in the catalogue"
    );
}

/// Every catalogue address is distinct, stable, and changes with every field of its region.
#[test]
fn region_addresses_are_distinct_stable_and_complete() {
    let catalogue = region::catalogue();
    let mut addresses = catalogue
        .iter()
        .map(|region| region.content_hash().digest)
        .collect::<Vec<_>>();
    addresses.sort_unstable();
    let before = addresses.len();
    addresses.dedup();
    assert_eq!(before, addresses.len(), "two regions share one address");

    let base = CpuRegion {
        operation: CpuOperation::RmsNorm,
        rows: 2,
        row_elements: 64,
        ragged_step: 0,
        stride: 1,
        distribution: InputDistribution::Uniform,
        scalar_bits: 1.0e-5_f32.to_bits(),
        position: 0,
        seed: 5,
    };
    assert_eq!(base.content_hash(), base.content_hash());
    let mutations: Vec<fn(&mut CpuRegion)> = vec![
        |region| region.operation = CpuOperation::GatedSilu,
        |region| region.rows += 1,
        |region| region.row_elements += 1,
        |region| region.ragged_step += 1,
        |region| region.stride += 1,
        |region| region.distribution = InputDistribution::WideRange,
        |region| region.scalar_bits ^= 1,
        |region| region.position += 1,
        |region| region.seed += 1,
    ];
    for (index, mutate) in mutations.iter().enumerate() {
        let mut changed = base;
        mutate(&mut changed);
        assert_ne!(
            base.content_hash().digest,
            changed.content_hash().digest,
            "field {index} is not part of the region's canonical description"
        );
    }
}

/// Every shape rule refuses, and each one refuses for its own reason.
#[test]
fn region_admission_refuses_every_bad_shape() {
    let good = CpuRegion {
        operation: CpuOperation::ResidualAdd,
        rows: 2,
        row_elements: 64,
        ragged_step: 0,
        stride: 1,
        distribution: InputDistribution::Uniform,
        scalar_bits: 0,
        position: 0,
        seed: 1,
    };
    assert!(good.admit().is_ok());
    /// One shape rule broken on purpose, and the refusal it has to produce.
    type ShapeCase = (fn(&mut CpuRegion), CpuRefusal);

    let cases: Vec<ShapeCase> = vec![
        (
            |region| region.row_elements = 0,
            CpuRefusal::Shape(ShapeDefect::Empty),
        ),
        (
            |region| region.rows = 0,
            CpuRefusal::Shape(ShapeDefect::Empty),
        ),
        (
            |region| region.row_elements = region::MAX_ROW_ELEMENTS + 1,
            CpuRefusal::Shape(ShapeDefect::TooLarge),
        ),
        (
            |region| region.stride = 0,
            CpuRefusal::Shape(ShapeDefect::ZeroStride),
        ),
        (
            |region| region.ragged_step = 64,
            CpuRefusal::Shape(ShapeDefect::RaggedStepPastRow),
        ),
        (
            |region| {
                region.operation = CpuOperation::RotaryInterleaved;
                region.scalar_bits = 10_000.0_f32.to_bits();
                region.ragged_step = 1;
            },
            CpuRefusal::Shape(ShapeDefect::OddRotaryDimension),
        ),
        (
            |region| {
                region.operation = CpuOperation::Q8RowDot;
                // Sixty-four is two whole blocks; sixty is not a whole number of them.
                region.row_elements = 60;
            },
            CpuRefusal::Shape(ShapeDefect::PartialQuantBlock),
        ),
        (
            |region| region.scalar_bits = 1,
            CpuRefusal::MalformedStruct("region.scalar_bits"),
        ),
        (
            |region| region.position = 1,
            CpuRefusal::MalformedStruct("region.position"),
        ),
        (
            |region| {
                region.operation = CpuOperation::RmsNorm;
                region.scalar_bits = 0.0_f32.to_bits();
            },
            CpuRefusal::MalformedStruct("region.scalar_bits"),
        ),
    ];
    for (index, (mutate, expected)) in cases.iter().enumerate() {
        let mut broken = good;
        mutate(&mut broken);
        assert_eq!(
            broken.admit().as_ref(),
            Err(expected),
            "shape case {index} was not refused for the reason it is wrong"
        );
    }
}

/// A stride is a non-contiguous view, and the gather is what reads it.
#[test]
fn a_strided_region_reads_every_stride_th_element() {
    let region = CpuRegion {
        operation: CpuOperation::ResidualAdd,
        rows: 1,
        row_elements: 8,
        ragged_step: 0,
        stride: 3,
        distribution: InputDistribution::Uniform,
        scalar_bits: 0,
        position: 0,
        seed: 11,
    }
    .admit()
    .expect("a valid strided region");
    let backing = region.backing();
    assert_eq!(backing.primary.len(), 24);
    let rows = region.gather(&backing);
    let row = rows.first().expect("one row");
    assert_eq!(row.primary.len(), 8);
    for (index, value) in row.primary.iter().enumerate() {
        assert_eq!(
            *value,
            backing.primary[index * 3],
            "the gather did not follow the stride"
        );
    }
    // The elements between the strided ones were never written, which is what makes the view
    // non-contiguous rather than merely wide.
    assert_eq!(backing.primary[1], 0.0);
}

/// A ragged region has rows of different lengths and the gather keeps them apart.
#[test]
fn a_ragged_region_has_rows_of_different_lengths() {
    let region = CpuRegion {
        operation: CpuOperation::ResidualAdd,
        rows: 4,
        row_elements: 64,
        ragged_step: 5,
        stride: 1,
        distribution: InputDistribution::Uniform,
        scalar_bits: 0,
        position: 0,
        seed: 13,
    }
    .admit()
    .expect("a valid ragged region");
    let rows = region.gather(&region.backing());
    let lengths = rows.iter().map(|row| row.primary.len()).collect::<Vec<_>>();
    assert_eq!(lengths, vec![64, 59, 54, 49]);
}

// ---- kernels ------------------------------------------------------------------------------------

#[test]
fn kernels_refuse_what_is_not_a_number() {
    assert_eq!(
        kernels::residual_add(&[f32::NAN], &[1.0]),
        Err(CpuRefusal::NonFiniteInput)
    );
    assert_eq!(
        kernels::gated_silu(&[1.0], &[f32::INFINITY]),
        Err(CpuRefusal::NonFiniteInput)
    );
    assert_eq!(
        kernels::rms_norm(&[1.0], &[1.0], f32::NAN),
        Err(CpuRefusal::MalformedStruct("rms_norm.epsilon"))
    );
    assert_eq!(
        kernels::rotary_interleaved(&[1.0], 0, 10_000.0),
        Err(CpuRefusal::Shape(ShapeDefect::OddRotaryDimension))
    );
    assert_eq!(
        kernels::residual_add(&[], &[]),
        Err(CpuRefusal::Shape(ShapeDefect::Empty))
    );
    // An output that stopped being a number is refused too, and it is a different refusal from an
    // input that never was one.
    assert_eq!(
        kernels::residual_add(&[f32::MAX], &[f32::MAX]),
        Err(CpuRefusal::NonFiniteOutput)
    );
    assert_eq!(
        kernels::rms_norm(&[f32::MAX, f32::MAX], &[1.0, 1.0], 1.0e-5),
        Err(CpuRefusal::NonFiniteOutput)
    );
}

/// The blocked reduction is a different sum from a running one, which is the whole reason this
/// backend has its own kernels.
#[test]
fn the_blocked_reduction_is_not_the_running_one() {
    let values = (0..kernels::REDUCTION_BLOCK * 4)
        .map(|index| if index % 2 == 0 { 1.0e8 } else { 1.0 })
        .collect::<Vec<f32>>();
    let weights = vec![1.0_f32; values.len()];
    let blocked = kernels::rms_norm(&values, &weights, 1.0e-5).expect("a valid norm");
    let mut running = 0.0_f32;
    for value in &values {
        running += value * value;
    }
    let reference_inverse = (running / values.len() as f32 + 1.0e-5).sqrt().recip();
    let reference_first = values[0] * reference_inverse * weights[0];
    // The two are the same number in exact arithmetic. They are allowed to be the same here too —
    // what the test asserts is that both are finite and close, so a divergence large enough to be
    // a defect rather than a last bit would be caught.
    let difference = (blocked[0] - reference_first).abs();
    assert!(
        difference <= reference_first.abs() * 1.0e-5,
        "the blocked reduction and the running one disagree by {difference}"
    );
}

// ---- the plugin, end to end ---------------------------------------------------------------------

#[test]
fn the_adapter_matrix_holds_in_process() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("the lower trusted fixture builds");
    let found = matrix::through_adapter(&mut adapter, &CpuWorld::fixed())
        .expect("the matrix ran in this process");
    assert!(
        found.all_held(),
        "in-process adapter matrix:\n{}",
        found.render()
    );
}

#[test]
fn the_table_matrix_holds() {
    let _lock = host::plugin_lock();
    host::reset();
    let found = matrix::through_tables(&CpuWorld::fixed());
    // The floor first. `all_held()` is vacuously true of a matrix with no rows, and
    // `through_tables` returns an empty one whenever `tables.core.create` is `None` — so without
    // this line a backend that stopped offering `create` would pass the row-by-row assertion by
    // having no rows. The adapter matrix has had a floor since the start; this one had none.
    assert!(
        found.rows().len() >= 19,
        "the table matrix is thinner than the rows this backend has: {} rows",
        found.rows().len()
    );
    assert!(found.all_held(), "abi-table matrix:\n{}", found.render());
    host::reset();
}

/// A handle of another generation is refused before anything is looked up.
#[test]
fn a_handle_of_another_generation_is_refused() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("the lower trusted fixture builds");
    let generation = adapter.generation();
    let world = CpuWorld::fixed();
    let backend = adapter
        .create(world.create_info(u32::try_from(generation).unwrap_or(1)))
        .expect("created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");
    assert!(adapter.health(device).is_ok());
    let stale = DeviceHandle::new(device.0.raw, device.generation() + 1);
    match adapter.health(stale) {
        Err(PluginRefusal::PluginRefused { status, .. }) => {
            assert_eq!(status, Status::STALE_GENERATION);
        }
        other => panic!("a handle of another generation was accepted: {other:?}"),
    }
    host::reset();
}

/// The suite `TF-P02-011` ships cannot be run against a backend with a narrower profile.
///
/// This is a finding rather than a failure of this card, and it is written as a test so that it
/// stops passing the day the suite becomes parameterisable: `ConformanceWorld` fixes the physical
/// device identifier, the capability bitset, the region content addresses and a capability profile
/// that includes attempt recovery, tiering and a persistent tier. A backend that declares fewer
/// capabilities fails the suite's first call it cannot answer and the suite returns `Err`, so there
/// is no report to compare. See `evidence/TF-P02-028/abi-gaps.md`.
#[test]
fn the_device_suite_cannot_run_against_a_narrower_capability_profile() {
    let _lock = host::plugin_lock();
    host::reset();
    let adapter = hosting::in_process_adapter(1).expect("the lower trusted fixture builds");
    let world = tenta_device::plugin::conformance::ConformanceWorld::fixed();
    // The suite now borrows a device its caller opened, so the world's physical device is refused
    // where the caller opens it, before the suite has anything to run on.
    let host = tenta_device::plugin::session::TrustedExecutionHost::from_owned(
        Box::new(adapter),
        1,
        cpu_registered_event_retention_policy(),
    )
    .expect("the trusted session builds");
    let execution = host.execution();
    let backend = execution
        .create(world.create_info(1))
        .expect("the backend is created");
    let outcome = execution.open_device(&backend, world.physical_device, world.security);
    let refusal = outcome.expect_err("the suite cannot run against this profile");
    assert_eq!(
        refusal.code(),
        RefusalCode::PLUGIN_REFUSED,
        "the suite failed for a reason other than the fixture's world"
    );
    // And the reason is the world, not the backend: the same backend answers the same call when the
    // physical device is the one it has.
    let mine = CpuWorld::fixed();
    assert_ne!(
        world.physical_device, mine.physical_device,
        "the suite's world happens to match this backend, so the finding is not what it says"
    );
    host::reset();
}

/// Every function a group this backend offers makes mandatory is a real pointer.
///
/// The presence condition itself is checked by
/// `the_declaration_and_the_offered_groups_are_one_statement`; this is the other half of chapter
/// 34's registration rule — a declared capability without the concrete function it names.
#[test]
fn every_offered_group_has_every_function_it_owes() {
    let tables = plugin::tables();
    let mut checked = 0_usize;
    for entry in PLUGIN_FUNCTION_GROUPS {
        if !tables.offers(entry.group()).expect("valid tables") {
            continue;
        }
        for function in entry.functions() {
            if function.is_optional()
                || function
                    .required_when()
                    .is_some_and(|predicate| !capability::declared_predicates().holds(predicate))
            {
                continue;
            }
            checked += 1;
            assert_eq!(
                tables.present(*function).expect("valid tables"),
                Some(true),
                "{function} is mandatory for {} and this backend leaves it null",
                entry.group()
            );
        }
    }
    assert!(
        checked > 20,
        "only {checked} mandatory functions were checked; the offered tables shrank"
    );
}

/// The ABI carries execution input and output, and this backend uses that channel.
///
/// This test used to assert the opposite. It was written as a tripwire — "the day such a function
/// is added the assertion fails and the gap has to be closed rather than quietly surviving in
/// `evidence/TF-P02-028/abi-gaps.md`" — and on 2026-08-21 `TF-P02-011` added `copy_from_host`,
/// `copy_to_host` and `ExecutionBufferRepr` on `ExecuteInfoRepr`, so it fired. What replaces it is
/// not a weaker assertion but the round trip the gap said was impossible: host bytes in, a kernel
/// run against a declared output buffer, and the bytes back out, compared against what the kernel
/// says it produced.
#[test]
fn the_execution_io_channel_carries_bytes_both_ways() {
    use tenta_device::plugin::groups::GroupFunction::{CopyFromHost, CopyToHost};
    use tenta_device::plugin::repr::ExecutionBufferRepr;

    let memory = tenta_device::plugin::api::MemoryApi::functions();
    assert!(
        memory.contains(&CopyFromHost) && memory.contains(&CopyToHost),
        "the two functions that move bytes between host and device are gone again: {memory:?}"
    );

    let _lock = host::plugin_lock();
    host::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("the lower trusted fixture builds");
    let generation = adapter.generation();
    let world = CpuWorld::fixed();
    let backend = adapter
        .create(world.create_info(u32::try_from(generation).unwrap_or(1)))
        .expect("created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");

    // Host to device, through the ABI.
    let size = capability::cpu_capabilities().limits.max_allocation_bytes;
    let allocation = adapter.alloc(device, size).expect("an allocation");
    let payload: Vec<u8> = (0..64_u32).map(|index| (index % 251) as u8).collect();
    adapter
        .copy_from_host(device, allocation, 0, &payload)
        .expect("host bytes reached the device");
    let mut readback = vec![0_u8; payload.len()];
    adapter
        .copy_to_host(device, allocation, 0, &mut readback)
        .expect("device bytes reached the host");
    assert_eq!(
        readback, payload,
        "the bytes that went down did not come back"
    );

    // An execute that declares an output buffer writes into it and says how much it wrote.
    let executable = adapter
        .compile_region(device, &crate::matrix::matrix_region_artifact())
        .expect("compiled");
    adapter
        .bind(executable, &crate::matrix::probe_bind(&world), &[])
        .expect("bound");
    let outputs = [ExecutionBufferRepr::new(
        allocation,
        0,
        size,
        0,
        ExecutionBufferRepr::ACCESS_WRITE,
    )];
    let info = crate::matrix::execute_probe(&world);
    let result = adapter
        .execute(
            executable,
            &info,
            &crate::matrix::probe_preconditions(),
            &crate::matrix::probe_contracts(),
            &[],
            tenta_device::plugin::hosting::ExecutionBuffers::new(&[], &outputs),
        )
        .expect("executed");
    assert!(
        result.output_bytes_written > 0,
        "an execute with a declared output buffer wrote nothing"
    );

    // And what it wrote is what its kernel produced, read back through the ABI rather than out of
    // the backend's own memory.
    let produced = host::region_outputs(executable).expect("the kernel's own outputs");
    let mut expected = Vec::new();
    for output in &produced {
        match output {
            crate::region::CpuRegionOutput::Floats(values) => {
                for value in values {
                    expected.extend_from_slice(&value.to_le_bytes());
                }
            }
            crate::region::CpuRegionOutput::Words(values) => {
                for value in values {
                    expected.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
    }
    assert_eq!(
        result.output_bytes_written,
        expected.len() as u64,
        "the reported byte count is not the size of what the kernel produced"
    );
    let mut written = vec![0_u8; expected.len()];
    adapter
        .copy_to_host(device, allocation, 0, &mut written)
        .expect("the output buffer reads back");
    assert_eq!(
        written, expected,
        "the bytes in the output buffer are not what the kernel produced"
    );

    // A buffer that names an allocation this device does not have is refused, and refused before
    // anything runs: the same execute with a fabricated allocation does not answer.
    let elsewhere = [ExecutionBufferRepr::new(
        allocation ^ 0x5555,
        0,
        size,
        0,
        ExecutionBufferRepr::ACCESS_WRITE,
    )];
    let other = tenta_device::plugin::api::ExecuteInfoRepr {
        identity: crate::matrix::foreign_identity(&world),
        ..info
    };
    let mine = tenta_device::plugin::api::ExecuteInfoRepr {
        identity: BackendSubmitIdentity {
            security: world.security,
            ..other.identity
        },
        ..other
    };
    assert!(
        adapter
            .execute(
                executable,
                &mine,
                &crate::matrix::probe_preconditions(),
                &crate::matrix::probe_contracts(),
                &[],
                tenta_device::plugin::hosting::ExecutionBuffers::new(&[], &elsewhere),
            )
            .is_err(),
        "an execute ran against a buffer in an allocation this device does not have"
    );
    host::reset();
}

// ---- deliberate misbehaviour --------------------------------------------------------------------

#[cfg(feature = "fault-injection")]
#[test]
fn panic_does_not_cross_the_ffi_boundary() {
    use crate::executor::CpuFault;
    let _lock = host::plugin_lock();
    host::reset();
    let world = CpuWorld::fixed();
    host::inject_fault(CpuFault {
        panic_in_create: true,
        ..CpuFault::default()
    });
    let mut adapter = hosting::in_process_adapter(1).expect("the lower trusted fixture builds");
    let refusal = adapter
        .create(world.create_info(1))
        .expect_err("a panic comes back as a refusal");
    assert_eq!(refusal.code(), RefusalCode::PLUGIN_PANICKED);

    // The process is still here, and so is the plugin: that is the whole property.
    host::clear_faults();
    host::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("the lower trusted fixture rebuilds");
    let generation = adapter.generation();
    let backend = adapter
        .create(world.create_info(u32::try_from(generation).unwrap_or(1)))
        .expect("the plugin works after the panic");
    assert!(!backend.is_null());
    host::reset();
}

#[cfg(feature = "fault-injection")]
#[test]
fn an_execute_that_panics_comes_back_as_a_refusal() {
    use crate::executor::CpuFault;
    let _lock = host::plugin_lock();
    host::reset();
    let world = CpuWorld::fixed();
    let mut adapter = hosting::in_process_adapter(1).expect("the lower trusted fixture builds");
    let generation = adapter.generation();
    let backend = adapter
        .create(world.create_info(u32::try_from(generation).unwrap_or(1)))
        .expect("created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");
    let executable = adapter
        .compile_region(device, &crate::matrix::matrix_region_artifact())
        .expect("compiled");
    adapter
        .bind(executable, &crate::matrix::probe_bind(&world), &[])
        .expect("bound, so the execute reaches the kernel rather than a refusal");
    host::inject_fault(CpuFault {
        panic_in_execute: true,
        ..CpuFault::default()
    });
    let info = crate::matrix::execute_probe(&world);
    let preconditions = crate::matrix::probe_preconditions();
    let contracts = crate::matrix::probe_contracts();
    let refusal = adapter
        .execute(
            executable,
            &info,
            &preconditions,
            &contracts,
            &[],
            crate::matrix::no_buffers(),
        )
        .expect_err("a panic comes back as a refusal");
    assert_eq!(refusal.code(), RefusalCode::PLUGIN_PANICKED);
    host::clear_faults();
    host::reset();
}

#[cfg(feature = "fault-injection")]
#[test]
fn an_answer_without_a_write_is_refused() {
    use crate::executor::CpuFault;
    let _lock = host::plugin_lock();
    host::reset();
    let world = CpuWorld::fixed();
    host::inject_fault(CpuFault {
        answer_without_writing: true,
        ..CpuFault::default()
    });
    let mut adapter = hosting::in_process_adapter(1).expect("the lower trusted fixture builds");
    let refusal = adapter
        .create(world.create_info(1))
        .expect_err("an `Ok` with nothing written is refused");
    assert_eq!(refusal.code(), RefusalCode::MISSING_OUTPUT);
    host::clear_faults();
    host::reset();
}

#[test]
fn the_executor_never_answers_before_the_backend_is_created() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("the lower trusted fixture builds");
    let generation = adapter.generation();
    let world = CpuWorld::fixed();
    // No `create` has happened, so there is no backend handle to open a device against.
    let fabricated = tenta_device::plugin::repr::BackendHandle::new(1, generation);
    assert!(
        adapter
            .open_device(fabricated, world.physical_device, world.security)
            .is_err(),
        "a device was opened against a backend nobody created"
    );
    host::reset();
}

/// Every operator of the catalogue either produces numbers or refuses, and never both.
#[test]
fn every_catalogue_region_either_runs_or_refuses() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("the lower trusted fixture builds");
    let generation = adapter.generation();
    let world = CpuWorld::fixed();
    let backend = adapter
        .create(world.create_info(u32::try_from(generation).unwrap_or(1)))
        .expect("created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");
    let mut ran = 0_usize;
    let mut refused = 0_usize;
    for region in region::catalogue() {
        let bytes = region.canonical_bytes();
        let artifact = ArtifactRepr::of(region.content_hash(), &bytes);
        let executable = adapter
            .compile_region(device, &artifact)
            .expect("every catalogue address compiles");
        let bind = crate::matrix::probe_bind(&world);
        adapter.bind(executable, &bind, &[]).expect("bound");
        let info = crate::matrix::execute_probe(&world);
        let preconditions = crate::matrix::probe_preconditions();
        let contracts = crate::matrix::probe_contracts();
        match adapter.execute(
            executable,
            &info,
            &preconditions,
            &contracts,
            &[],
            crate::matrix::no_buffers(),
        ) {
            Ok(_) => {
                let outputs = host::region_outputs(executable).expect("outputs after an execute");
                assert_eq!(outputs.len(), region.rows as usize);
                ran += 1;
            }
            Err(_) => {
                assert!(
                    host::region_outputs(executable).is_err(),
                    "a refused execute left outputs behind"
                );
                refused += 1;
            }
        }
    }
    assert!(ran > 0 && refused > 0, "ran {ran}, refused {refused}");
    host::reset();
}

/// A core callback that unwinds on the plugin's thread comes back as a status.
///
/// This is the other direction of the panic rule, and it is the direction that is easy to forget:
/// the core's handler runs on *this backend's* thread, so a panic there would unwind through the
/// plugin's frames. `tenta_device::plugin::ffi::guard` on the core's side is what turns it into
/// `Status::PANIC`, and this backend reads that status rather than dropping it — a handler that
/// unwound once is retired and is not given the next completion.
///
/// The callback is registered through [`host::register_callback`] rather than through the ABI:
/// `register_callback` lives in the queues/events group, which this backend may not declare. The
/// delivery still happens through the ABI — `execute` is what produces the completion — so what is
/// out of band here is the registration and nothing else. See `evidence/TF-P02-028/abi-gaps.md`.
#[test]
fn a_core_callback_that_panics_does_not_unwind_into_the_plugin() {
    /// The core's handler, and the one place in this file where a panic is the subject.
    extern "C" fn panicking_callback(
        _identity: *const BackendSubmitIdentity,
        _context: u32,
    ) -> Status {
        tenta_device::plugin::ffi::guard(|| panic!("the core's completion handler unwound"))
    }

    let _lock = host::plugin_lock();
    host::reset();
    let world = CpuWorld::fixed();
    let mut adapter = hosting::in_process_adapter(1).expect("the lower trusted fixture builds");
    let generation = adapter.generation();
    let backend = adapter
        .create(world.create_info(u32::try_from(generation).unwrap_or(1)))
        .expect("created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");

    host::register_callback(device, panicking_callback, 1).expect("the callback registered");
    assert_eq!(host::held(ActiveResource::Callback), 1);

    let executable = adapter
        .compile_region(device, &crate::matrix::matrix_region_artifact())
        .expect("compiled");
    adapter
        .bind(executable, &crate::matrix::probe_bind(&world), &[])
        .expect("bound");
    let result = adapter
        .execute(
            executable,
            &crate::matrix::execute_probe(&world),
            &crate::matrix::probe_preconditions(),
            &crate::matrix::probe_contracts(),
            &[],
            crate::matrix::no_buffers(),
        )
        .expect("the execute itself succeeded: the handler's panic is not the execution's failure");
    assert!(!result.event.is_null());

    // The panic became a status, this backend read it, and the handler was retired rather than
    // being given the next completion.
    assert_eq!(host::last_callback_status(), Some(Status::PANIC));
    assert_eq!(host::held(ActiveResource::Callback), 0);

    // And the process is still here and the plugin still works, which is the whole property.
    assert!(
        crate::executor::backend().health(device).is_ok(),
        "the plugin stopped working after the core's handler unwound"
    );
    host::reset();
}

/// The world both hosting modes use is built the same way, so a difference cannot come from it.
#[test]
fn the_world_is_a_constant() {
    assert_eq!(CpuWorld::fixed(), CpuWorld::fixed());
    assert_eq!(
        CpuWorld::fixed().expected_predicates(),
        capability::declared_predicates().bits(),
        "the world reports a capability bitset that is not the declared one"
    );
    assert_eq!(
        executor::CPU_PHYSICAL_DEVICE,
        CpuWorld::fixed().physical_device
    );
}

// ---- everything admitted has to be retirable ----------------------------------------------------

/// A registered generation paired with an explicit lower trusted fixture adapter.
fn lower_trusted_hosted(registry: &mut AdapterRegistry) -> (RegisteredPlugin, InProcessAdapter) {
    let tables = plugin::tables();
    let registered = hosting::register(registry, &tables).expect("the backend registers");
    let adapter = hosting::in_process_adapter(registered.generation())
        .expect("the lower trusted fixture builds");
    (registered, adapter)
}

/// A backend with one device open, reached only through the offered ABI.
fn opened(adapter: &mut InProcessAdapter, world: &CpuWorld) -> (BackendHandle, DeviceHandle) {
    let generation = u32::try_from(adapter.generation()).unwrap_or(1);
    let backend = adapter
        .create(world.create_info(generation))
        .expect("created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");
    (backend, device)
}

/// An execute leaves no request outstanding, so a drain that follows it can finish.
///
/// `execute` used to admit an `ActiveResource::Request`, and the only function in this ABI that
/// retires one is `wait_event` — a member of the queues/events group this backend may not offer,
/// with no method on `BackendAdapter` either. So one execute made the drain impossible for the life
/// of the process: `quiesce` refused with `StillHeldResource(Request)`, `release_devices` and
/// `detach` were unreachable and `may_unload` was false forever.
///
/// Nothing in this test reaches around the ABI, and that is the point. The conformance matrix's own
/// drain completed only because it called `host::wait_event`, which is not a route a hosted plugin
/// has, so the matrix could not have seen this.
#[test]
fn an_execute_leaves_no_request_that_only_an_unoffered_function_could_retire() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut registry = AdapterRegistry::new();
    let plugin =
        hosting::register(&mut registry, &plugin::tables()).expect("the backend registers");
    let registered_host = plugin
        .host(cpu_registered_event_retention_policy())
        .expect("the host is admitted");
    let (adapter, _model_port) = registered_host.split();
    let world = CpuWorld::fixed();
    let backend = adapter
        .create(world.create_info(u32::try_from(plugin.generation()).unwrap_or(1)))
        .expect("created");
    let device = adapter
        .open_device(&backend, world.physical_device, world.security)
        .expect("opened");
    let executable = adapter
        .compile_region(&device, &matrix::matrix_region_artifact())
        .expect("compiled");
    adapter
        .bind(&executable, &matrix::probe_bind(&world), &[])
        .expect("bound");
    let buffers = tenta_device::plugin::session::ExecutionBuffersFront::new(&[], &[])
        .expect("empty execution buffers");
    adapter
        .execute(
            &executable,
            &matrix::execute_probe(&world),
            &matrix::probe_preconditions(),
            &matrix::probe_contracts(),
            &[],
            &buffers,
        )
        .expect("executed");

    assert_eq!(
        host::held(ActiveResource::Request),
        0,
        "an execute left a request outstanding and nothing this backend offers can retire one"
    );
    adapter
        .set_lifecycle_phase(&backend, LifecyclePhase::Draining)
        .expect("the backend is marked draining");
    adapter
        .set_lifecycle_phase(&backend, LifecyclePhase::Quiesced)
        .expect("the drain finished");
    adapter
        .set_lifecycle_phase(&backend, LifecyclePhase::Released)
        .expect("the devices were released");
    adapter
        .set_lifecycle_phase(&backend, LifecyclePhase::Detached)
        .expect("the backend detached");
    assert!(host::may_unload(), "the library may not be unloaded");
    host::reset();
}

/// An import admits no lease the caller cannot give back, so a drain that follows it can finish.
///
/// `import_state` used to materialise a representation and throw the handle away, because this
/// ABI's `AsyncStateResultRepr` has no `StateHandle` field. The lease that representation held could
/// then never be retired — `release_state` is the only retirer and it needs exactly that handle —
/// so `quiesce`, `destroy` and `detach` refused forever after one import.
///
/// Every call here is a function the offered tables carry, which is what makes it a statement about
/// what a conforming host can reach: `checkpoint_state` supplies the address `import_state` demands.
#[test]
fn an_import_state_admits_no_lease_the_caller_cannot_give_back() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut registry = AdapterRegistry::new();
    let (_plugin, mut adapter) = lower_trusted_hosted(&mut registry);
    let world = CpuWorld::fixed();
    let (backend, device) = opened(&mut adapter, &world);
    let state = adapter
        .materialize_state(device, matrix::probe_preconditions()[0])
        .expect("a state representation");
    assert_eq!(host::held(ActiveResource::Lease), 1);

    let tables = plugin::tables();
    let group = tables
        .state
        .as_ref()
        .expect("valid tables")
        .expect("the state group is offered");
    let checkpoint = group.checkpoint_state.expect("checkpoint_state is offered");
    let export = group.export_state.expect("export_state is offered");
    let import = group.import_state.expect("import_state is offered");
    let release = group.release_state.expect("release_state is offered");

    let address = core_ffi::call_out(
        GroupFunction::CheckpointState,
        ContentHashRepr::ZERO,
        |out| checkpoint(state, out),
    )
    .expect("a checkpoint address");
    let witness = tenta_device::plugin::api::AsyncStateResultRepr {
        struct_size: 0,
        event: tenta_device::plugin::repr::EventHandle::NULL,
        block_replica_leases: SliceRepr::empty(),
        representation_generation_lease: 0,
    };
    let exported = core_ffi::call_out_unwitnessed(GroupFunction::ExportState, witness, |out| {
        export(state, out)
    })
    .expect("the state exports");
    assert!(
        !exported.event.is_null() && exported.representation_generation_lease != 0,
        "an export answered without the event and the lease chapter 34 requires"
    );

    // The address this backend itself checkpointed, offered back to it. The answer is a refusal,
    // because the out-parameter has no field the imported representation could be named by.
    let refusal = core_ffi::call_out_unwitnessed(GroupFunction::ImportState, witness, |out| {
        import(device, &address, out)
    })
    .expect_err("an import whose answer the ABI cannot carry is refused");
    assert_eq!(refusal.code(), RefusalCode::PLUGIN_REFUSED);
    assert_eq!(
        host::held(ActiveResource::Lease),
        1,
        "the import admitted a lease of its own, and no offered function could give it back"
    );

    // The one lease there is belongs to the state the caller holds, and the caller can retire it.
    core_ffi::call(GroupFunction::ReleaseState, || release(state)).expect("the state is released");
    assert_eq!(host::held(ActiveResource::Lease), 0);
    adapter
        .set_lifecycle_phase(backend, LifecyclePhase::Draining)
        .expect("the backend is marked draining");
    adapter
        .set_lifecycle_phase(backend, LifecyclePhase::Quiesced)
        .expect("the drain finished");
    host::reset();
}

/// A second `create` is refused instead of stranding what the first one issued.
///
/// This plugin's context is a process-global, and `create` had neither an `is_none` check nor a
/// phase gate. A second create re-stamped `self.generation` from the new caller's create info, and
/// from that moment every handle the first registration held failed `Self::resolve` with
/// `StaleGeneration` — `release_state` included, so the lease it was holding could never be given
/// back. `AdapterRegistry` is built to register more than once, so this is one legal ABI call away.
#[test]
fn a_second_create_is_refused_rather_than_stranding_the_first() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut registry = AdapterRegistry::new();
    let mut first_construction =
        tenta_device::plugin::registry::HostedBackendConstruction::prepare();
    hosting::hosted(
        &mut registry,
        cpu_registered_event_retention_policy(),
        &mut first_construction,
    );
    let first_host = first_construction
        .take_host()
        .expect("the first host is admitted");
    let (adapter, _model_port) = first_host.split();
    let world = CpuWorld::fixed();
    let generation = u32::try_from(adapter.generation()).expect("the generation fits the ABI");
    let backend = adapter
        .create(world.create_info(generation))
        .expect("created");
    let device = adapter
        .open_device(&backend, world.physical_device, world.security)
        .expect("opened");
    let state = adapter
        .materialize_state(&device, matrix::probe_preconditions()[0])
        .expect("a state representation, which holds a lease");

    // A second registration of the same process-global, exactly as a second core would make it.
    let mut second_construction =
        tenta_device::plugin::registry::HostedBackendConstruction::prepare();
    hosting::hosted(
        &mut registry,
        cpu_registered_event_retention_policy(),
        &mut second_construction,
    );
    let second_host = second_construction
        .take_host()
        .expect("the second host is admitted");
    let (other, _other_model_port) = second_host.split();
    let generation = u32::try_from(other.generation()).expect("the generation fits the ABI");
    match other.create(world.create_info(generation)) {
        Err(PluginRefusal::PluginRefused { status, .. }) => assert_eq!(
            status,
            Status::BUSY,
            "a second create answered something other than `this one is already created`"
        ),
        other => panic!("a second create was accepted: {other:?}"),
    }

    // And the first registration still owns what it was issued: the lease can be given back and the
    // drain can finish.
    adapter
        .release_state(&state)
        .expect("the first registration's state is still releasable");
    assert_eq!(host::held(ActiveResource::Lease), 0);
    adapter
        .set_lifecycle_phase(&backend, LifecyclePhase::Draining)
        .expect("the backend is marked draining");
    adapter
        .set_lifecycle_phase(&backend, LifecyclePhase::Quiesced)
        .expect("the drain finished");
    host::reset();
}

/// **Several creates of one generation register with one backend incarnation** (ABI 50, the memory
/// plan's A12): the host creates a backend for every source row and for every question it asks a
/// card, so every create of the live generation and envelope gets a handle of its own over the one
/// incarnation, its devices and its one byte budget, with no generation re-stamp (a create of another
/// generation is refused, as a second registry's always was, and one of another security context or
/// tenant, which would share `P` with it). The second registration probes, opens, reads and closes its
/// own device while the first holds a load. Each registration's destroy is refused while its own load,
/// device list or callback lives, the other's never stopping it; the lifecycle is the incarnation's.
/// Destroys in either order give each registration's devices and allocations back alone, and the last
/// keeps the still-held checks. Once every registration is gone a create of another generation starts
/// a new incarnation.
///
/// **Mutation caught:** a second create refused (the host's second source row), a re-stamp (the first
/// handle `StaleGeneration`), a non-last destroy that skips its own resources' checks or takes the
/// other's devices, another tenant's create admitted, or one handle for both registrations.
#[test]
#[allow(clippy::too_many_lines)]
fn several_creates_of_one_generation_share_one_backend_in_either_destroy_order() {
    let _lock = host::plugin_lock();
    host::reset();
    let world = CpuWorld::fixed();
    {
        let mut backend = executor::backend();
        let first = backend
            .create(&world.create_info(1))
            .expect("created")
            .expect("a handle");
        let second = backend
            .create(&world.create_info(1))
            .expect("registered again")
            .expect("a handle");
        assert_ne!(first, second, "a handle of its own");
        assert_eq!(first.generation(), second.generation(), "no re-stamp");
        assert!(matches!(
            backend.create(&world.create_info(2)),
            Err(CpuRefusal::StillHeld(_))
        ));
        let mut tenant = world.create_info(1);
        tenant.security.tenant += 1;
        assert!(
            matches!(backend.create(&tenant), Err(CpuRefusal::Identity(_))),
            "another tenant never shares the incarnation's budget"
        );
        let mut foreign = world.security;
        foreign.tenant += 1;
        assert!(
            matches!(
                backend.open_device(second, world.physical_device, foreign),
                Err(CpuRefusal::Identity(_))
            ),
            "a device is opened under the incarnation's own envelope"
        );
        let a = backend
            .open_device(first, world.physical_device, world.security)
            .expect("the first registration's device");
        let (program, weights) = crate::hybrid_step_tests::tiny_program();
        crate::encoder_load::install_hybrid_for_test(&mut backend, a, program, weights, 2, 64)
            .expect("a load under the first registration");
        // the second registration asks its own device a question while the first holds a load
        assert_eq!(backend.probe(second).expect("the devices").len(), 1);
        assert!(
            matches!(backend.destroy(second), Err(CpuRefusal::StillHeld(_))),
            "its own device list"
        );
        backend
            .free_device_list(second)
            .expect("the list given back");
        let question = backend
            .open_device(second, world.physical_device, world.security)
            .expect("a device for a question");
        backend
            .placement_capabilities(question)
            .expect("the device's placement report");
        backend.close_device(question).expect("closed");
        // and holds a load of its own on another device
        let b = backend
            .open_device(second, world.physical_device, world.security)
            .expect("the second registration's device");
        let (program, weights) = crate::hybrid_step_tests::tiny_program();
        crate::encoder_load::install_hybrid_for_test(&mut backend, b, program, weights, 2, 64)
            .expect("a load under the second registration");
        assert!(matches!(
            backend.set_lifecycle_phase(first, LifecyclePhase::Draining),
            Err(CpuRefusal::StillHeld(_))
        ));
        for registration in [first, second] {
            assert!(
                matches!(backend.destroy(registration), Err(CpuRefusal::StillHeld(_))),
                "a non-last destroy is refused while its own load lives"
            );
        }
        assert!(backend.device_is_open(a).is_ok() && backend.device_is_open(b).is_ok());
        assert_eq!(backend.residents().loads.len(), 2, "the loads stay");
        drop(backend);
        host::reset();
    }
    for first_goes_first in [true, false] {
        let mut backend = executor::backend();
        let first = backend
            .create(&world.create_info(1))
            .expect("created")
            .expect("a handle");
        let second = backend
            .create(&world.create_info(1))
            .expect("registered")
            .expect("a handle");
        let a = backend
            .open_device(first, world.physical_device, world.security)
            .expect("a device");
        let b = backend
            .open_device(second, world.physical_device, world.security)
            .expect("a device");
        let before = backend.resident_memory_observation();
        let on_a = backend
            .alloc(a, 1 << 20)
            .expect("an allocation of the first");
        let on_b = backend
            .alloc(b, 1 << 20)
            .expect("an allocation of the second");
        let (early, late, gone, kept, gone_allocation) = if first_goes_first {
            (first, second, a, b, on_a)
        } else {
            (second, first, b, a, on_b)
        };
        // a live allocation is charged to the memory ledger: its registration's destroy is refused, as a close is
        let charged = backend.resident_memory_observation();
        assert!(charged.0 > before.0, "the allocations are charged");
        assert!(
            matches!(backend.destroy(early), Err(CpuRefusal::StillHeld(_))),
            "refused while its own allocation lives"
        );
        assert_eq!(backend.resident_memory_observation(), charged);
        backend
            .free(gone, gone_allocation)
            .expect("its allocation freed");
        backend
            .destroy(early)
            .expect("one registration of two gives its own back");
        // the ledger holds the other registration's allocation alone: half of what both charged
        let one = (charged.0 - before.0) / 2;
        assert_eq!(
            backend.resident_memory_observation().0,
            before.0 + one,
            "no charge of the destroyed registration left behind"
        );
        assert!(
            backend.destroy(early).is_err(),
            "a handle given back is no registration"
        );
        assert!(
            backend.device_is_open(gone).is_err(),
            "its device went with it"
        );
        assert!(backend.device_is_open(kept).is_ok(), "the other's stays");
        backend
            .alloc(kept, 4096)
            .expect("the other registration works on");
        backend.destroy(late).expect("the last destroy");
        drop(backend);
        host::reset();
    }
    // every registration gone: a new incarnation of another generation
    let mut backend = executor::backend();
    let one = backend
        .create(&world.create_info(1))
        .expect("created")
        .expect("a handle");
    let two = backend
        .create(&world.create_info(1))
        .expect("registered")
        .expect("a handle");
    backend.destroy(two).expect("the second goes");
    backend.destroy(one).expect("the last goes");
    let fresh = backend
        .create(&world.create_info(7))
        .expect("a new incarnation")
        .expect("a handle");
    assert_eq!(fresh.generation(), 7);
    drop(backend);
    host::reset();
}

/// **Two creates through one hosted adapter register with one backend, as the host's sources do**
/// (ABI 50, A12; `plugin_session.rs` creates a backend a source row and a question through its one
/// execution front, every create of the adapter's generation): both answer through the adapter, each
/// holds a state on a device of its own, a destroy is refused while the registration's own state
/// lives (the other's never stops it), and either registration goes first, the other working on and
/// destroyed last.
///
/// **Mutation caught:** the second create refused (the host's second model fails to start), or a
/// non-last destroy taking the other registration's device or skipping its own state.
#[test]
fn two_creates_through_one_hosted_adapter_share_the_backend_in_either_destroy_order() {
    let _lock = host::plugin_lock();
    for first_goes_first in [true, false] {
        host::reset();
        let mut registry = AdapterRegistry::new();
        let mut construction = tenta_device::plugin::registry::HostedBackendConstruction::prepare();
        hosting::hosted(
            &mut registry,
            cpu_registered_event_retention_policy(),
            &mut construction,
        );
        let (adapter, _model_port) = construction
            .take_host()
            .expect("the host is admitted")
            .split();
        let world = CpuWorld::fixed();
        let generation = u32::try_from(adapter.generation()).expect("the generation fits");
        let one = adapter
            .create(world.create_info(generation))
            .expect("the first source's backend");
        let two = adapter
            .create(world.create_info(generation))
            .expect("the second source's backend, a registration of the same");
        let first = adapter
            .open_device(&one, world.physical_device, world.security)
            .expect("the first's device");
        let second = adapter
            .open_device(&two, world.physical_device, world.security)
            .expect("the second's device");
        let first_state = adapter
            .materialize_state(&first, matrix::probe_preconditions()[0])
            .expect("a state of the first");
        let second_state = adapter
            .materialize_state(&second, matrix::probe_preconditions()[0])
            .expect("a state of the second");
        let (early, early_device, early_state, late, late_device, late_state) = if first_goes_first
        {
            (&one, &first, &first_state, &two, &second, &second_state)
        } else {
            (&two, &second, &second_state, &one, &first, &first_state)
        };
        assert!(
            adapter.destroy(early).is_err(),
            "refused while its own state lives"
        );
        adapter.release_state(early_state).expect("released");
        adapter.close_device(early_device).expect("closed");
        adapter
            .destroy(early)
            .expect("one registration of two goes, the other's state alive");
        // the other registration works on
        let again = adapter
            .materialize_state(late_device, matrix::probe_preconditions()[0])
            .expect("the other registration's device answers");
        adapter.release_state(&again).expect("released");
        adapter.release_state(late_state).expect("released");
        adapter.close_device(late_device).expect("closed");
        adapter.destroy(late).expect("the last destroy");
    }
    host::reset();
}

/// Two registrations of one registry never share a generation.
///
/// `hosting::hosted` takes the registry rather than building one, because a helper that built a
/// fresh `AdapterRegistry` per call answered `1` for every incarnation — and `registry.rs` requires
/// a generation to be monotonic and never reused, since one that came back would un-fence every
/// handle of the incarnation that held it.
#[test]
fn two_registrations_of_one_registry_never_share_a_generation() {
    let _lock = host::plugin_lock();
    let mut registry = AdapterRegistry::new();
    let mut first_construction =
        tenta_device::plugin::registry::HostedBackendConstruction::prepare();
    hosting::hosted(
        &mut registry,
        cpu_registered_event_retention_policy(),
        &mut first_construction,
    );
    assert!(
        first_construction.cause().is_none(),
        "the first host is admitted"
    );
    let first = first_construction
        .plugin()
        .expect("the first registration is retained");
    let mut second_construction =
        tenta_device::plugin::registry::HostedBackendConstruction::prepare();
    hosting::hosted(
        &mut registry,
        cpu_registered_event_retention_policy(),
        &mut second_construction,
    );
    assert!(
        second_construction.cause().is_none(),
        "the second host is admitted"
    );
    let second = second_construction
        .plugin()
        .expect("the second registration is retained");
    assert!(
        second.generation() > first.generation(),
        "two registrations of one registry answered {} and {}",
        first.generation(),
        second.generation()
    );
}

/// Every offered function the ABI calls new work is refused while the backend is draining.
///
/// The set is not a list written here: it is computed from the offered tables and
/// [`GroupFunction::draining_admission`], which `TF-P02-011` made an exhaustive match over every
/// function of the ABI precisely so a forgotten call site cannot exist. This test drives each of
/// them and compares the set it drove against the set the ABI declares — so a function this backend
/// starts offering, or a classification that changes, fails here rather than being served by a
/// draining backend.
///
/// Seven of them had no gate at all: `create`, `residency`, `import_external_memory`,
/// `publish_rebind`, `bind_state`, `checkpoint_state` and `export_state`, and `subscribe_events`
/// answered through a function that only validated its device.
#[test]
#[allow(clippy::vec_init_then_push)]
fn every_offered_new_work_function_is_refused_while_draining() {
    use tenta_device::plugin::api::{
        AsyncStateResultRepr, BlockRangeRepr, ExecuteInfoRepr, ExecuteResultRepr,
        MaintenanceCommitInfoRepr,
    };
    use tenta_device::plugin::groups::DrainingAdmission;
    use tenta_device::plugin::repr::{BackendHandle, EventHandle, ExecutableHandle, StateHandle};

    /// A subscriber the telemetry call is offered. It is never invoked.
    extern "C" fn subscriber(_kind: u32, _context: u64) -> Status {
        Status::OK
    }

    let _lock = host::plugin_lock();
    host::reset();
    let world = CpuWorld::fixed();
    let tables = plugin::tables();
    let mut registry = AdapterRegistry::new();
    let (_plugin, mut adapter) = lower_trusted_hosted(&mut registry);

    // The handles every call below needs, taken while the backend is still active.
    let generation = u32::try_from(adapter.generation()).unwrap_or(1);
    let backend = adapter
        .create(world.create_info(generation))
        .expect("created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");
    let allocation = adapter.alloc(device, 64).expect("an allocation");
    let executable = adapter
        .compile_region(device, &matrix::matrix_region_artifact())
        .expect("compiled");
    adapter
        .bind(executable, &matrix::probe_bind(&world), &[])
        .expect("bound");
    let state = adapter
        .materialize_state(device, matrix::probe_preconditions()[0])
        .expect("a state representation");
    drop(adapter);

    let core = &tables.core;
    let memory = tables
        .memory
        .as_ref()
        .expect("valid tables")
        .expect("the memory group is offered");
    let executables = tables
        .executable
        .as_ref()
        .expect("valid tables")
        .expect("the executable group is offered");
    let states = tables
        .state
        .as_ref()
        .expect("valid tables")
        .expect("the state group is offered");
    let queues = tables
        .queues_events
        .as_ref()
        .expect("valid tables")
        .expect("the queues/events group is offered");
    let telemetry = &tables.telemetry_health;

    core_ffi::call(GroupFunction::SetLifecyclePhase, || {
        (core.set_lifecycle_phase.unwrap())(backend, LifecyclePhase::Draining.as_repr())
    })
    .expect("the backend is marked draining");

    let info = world.create_info(generation);
    let bind_info = matrix::probe_bind(&world);
    let execute_info = ExecuteInfoRepr {
        struct_size: std::mem::size_of::<ExecuteInfoRepr>(),
        ..matrix::execute_probe(&world)
    };
    let requirement = matrix::probe_preconditions()[0];
    let range = BlockRangeRepr {
        first_block: 0,
        block_count: 1,
        tier: 0,
        reserved: 0,
    };
    let maintenance = MaintenanceCommitInfoRepr {
        struct_size: std::mem::size_of::<MaintenanceCommitInfoRepr>(),
        transitions: SliceRepr::empty(),
        safe_point: matrix::matrix_region_address(),
        security: world.security,
    };
    let address = matrix::matrix_region_address();
    let artifact = matrix::matrix_region_artifact();
    let mut backend_out = BackendHandle::NULL;
    let mut device_out = DeviceHandle::NULL;
    let mut executable_out = ExecutableHandle::NULL;
    let mut state_out = StateHandle::NULL;
    let mut event_out = EventHandle::NULL;
    let mut raw_out = 0_u64;
    let mut hash_out = ContentHashRepr::ZERO;
    let mut async_out = AsyncStateResultRepr {
        struct_size: 0,
        event: EventHandle::NULL,
        block_replica_leases: SliceRepr::empty(),
        representation_generation_lease: 0,
    };
    let mut execute_out = ExecuteResultRepr {
        struct_size: 0,
        event: EventHandle::NULL,
        observed_submission_intent: 0,
        observed_precondition_digest: ContentHashRepr::ZERO,
        observed_security: world.security,
        output_bytes_written: 0,
    };
    // One push per call, and the calls are not interchangeable: each is made against handles the
    // previous ones set up, so a `vec![]` of them would say the order does not matter.
    let mut observed: Vec<(GroupFunction, Status)> = Vec::new();

    observed.push((
        GroupFunction::Create,
        (core.create.unwrap())(&info, &mut backend_out),
    ));
    observed.push((
        GroupFunction::OpenDevice,
        (core.open_device.unwrap())(
            backend,
            world.physical_device,
            &world.security,
            &mut device_out,
        ),
    ));
    observed.push((
        GroupFunction::SubscribeEvents,
        (telemetry.subscribe_events.unwrap())(device, subscriber, 0),
    ));
    observed.push((
        GroupFunction::Alloc,
        (memory.alloc.unwrap())(device, 16, &mut raw_out),
    ));
    observed.push((
        GroupFunction::Copy,
        (memory.copy.unwrap())(device, allocation, allocation, 8, &mut event_out),
    ));
    observed.push((
        GroupFunction::Residency,
        (memory.residency.unwrap())(device, allocation, 0, &mut event_out),
    ));
    observed.push((
        GroupFunction::ImportExternalMemory,
        (memory.import_external_memory.unwrap())(device, 7, &mut raw_out),
    ));
    let payload = [1_u8; 8];
    observed.push((
        GroupFunction::CopyFromHost,
        (memory.copy_from_host.unwrap())(
            device,
            allocation,
            0,
            SliceRepr::of(&payload),
            &mut event_out,
        ),
    ));
    let mut readback = [0_u8; 8];
    observed.push((
        GroupFunction::CopyToHost,
        (memory.copy_to_host.unwrap())(
            device,
            allocation,
            0,
            tenta_device::plugin::repr::MutSliceRepr::of(&mut readback),
            &mut event_out,
        ),
    ));
    // The queues group is new work in all three of its admitting functions. A queue cannot be
    // created while draining, so `submit` and `register_callback` are driven against the handle the
    // refused create left behind — which is exactly the case that matters: the refusal must come
    // from the drain, before any handle is resolved.
    let mut queue_out = QueueHandle::new(0, 0);
    observed.push((
        GroupFunction::CreateQueue,
        (queues.create_queue.unwrap())(device, 0, &mut queue_out),
    ));
    let own = matrix::own_identity(&world);
    observed.push((
        GroupFunction::Submit,
        (queues.submit.unwrap())(queue_out, &own, &mut event_out),
    ));
    observed.push((
        GroupFunction::RegisterCallback,
        (queues.register_callback.unwrap())(device, draining_completion, 0),
    ));
    observed.push((
        GroupFunction::CompileRegion,
        (executables.compile_region.unwrap())(device, &artifact, &mut executable_out),
    ));
    observed.push((
        GroupFunction::LoadRegion,
        (executables.load_region.unwrap())(device, &artifact, &mut executable_out),
    ));
    observed.push((
        GroupFunction::Bind,
        (executables.bind.unwrap())(executable, &bind_info),
    ));
    observed.push((
        GroupFunction::PrepareRebind,
        (executables.prepare_rebind.unwrap())(executable, &bind_info, &mut executable_out),
    ));
    observed.push((
        GroupFunction::PublishRebind,
        (executables.publish_rebind.unwrap())(executable, executable),
    ));
    observed.push((
        GroupFunction::Execute,
        (executables.execute.unwrap())(executable, &execute_info, &mut execute_out),
    ));
    observed.push((
        GroupFunction::MaterializeState,
        (states.materialize_state.unwrap())(device, &requirement, &mut state_out),
    ));
    observed.push((
        GroupFunction::BindState,
        (states.bind_state.unwrap())(state, executable),
    ));
    observed.push((
        GroupFunction::ForkState,
        (states.fork_state.unwrap())(state, &mut state_out),
    ));
    observed.push((
        GroupFunction::AppendState,
        (states.append_state.unwrap())(state, &range, &mut async_out),
    ));
    observed.push((
        GroupFunction::CheckpointState,
        (states.checkpoint_state.unwrap())(state, &mut hash_out),
    ));
    observed.push((
        GroupFunction::ExportState,
        (states.export_state.unwrap())(state, &mut async_out),
    ));
    observed.push((
        GroupFunction::ImportState,
        (states.import_state.unwrap())(device, &address, &mut async_out),
    ));
    observed.push((
        GroupFunction::MaintenanceCommit,
        (states.maintenance_commit.unwrap())(state, &maintenance, &mut event_out),
    ));
    // TF-P02-080 S3: the load and graph words. The lifecycle refuses before any pointer is read,
    // so null arguments are enough to see the refusal.
    let loads = tables
        .model_artifact_load
        .as_ref()
        .expect("valid tables")
        .expect("the model-artifact-load group");
    let graphs = tables
        .tensor_graph
        .as_ref()
        .expect("valid tables")
        .expect("the tensor-graph group");
    {
        use tenta_device::plugin::repr::{
            ContentHashRepr, ModelHandle, ModelLoadHandle, SliceRepr, WorkspaceHandle,
        };
        let null_hash = ContentHashRepr {
            digest: [0; 32],
            schema_name: [0; 32],
            schema_name_len: 0,
            schema_version: 0,
        };
        observed.push((
            GroupFunction::BeginModelLoad,
            (loads.begin_model_load.unwrap())(
                device,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            ),
        ));
        observed.push((
            GroupFunction::WriteModelChunk,
            (loads.write_model_chunk.unwrap())(
                ModelLoadHandle::NULL,
                std::ptr::null(),
                0,
                0,
                SliceRepr::empty(),
                null_hash,
            ),
        ));
        observed.push((
            GroupFunction::SealModel,
            (loads.seal_model.unwrap())(
                ModelLoadHandle::NULL,
                WorkspaceHandle::NULL,
                std::ptr::null(),
                std::ptr::null_mut(),
            ),
        ));
        observed.push((
            GroupFunction::AttachWorkspace,
            (loads.attach_workspace.unwrap())(
                ModelHandle::NULL,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            ),
        ));
        observed.push((
            GroupFunction::InstallSourceParent,
            (loads.install_source_parent.unwrap())(device, std::ptr::null(), std::ptr::null()),
        ));
        observed.push((
            GroupFunction::BeginGraphLoad,
            (graphs.begin_graph_load.unwrap())(
                device,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            ),
        ));
        observed.push((
            GroupFunction::RunGraph,
            (graphs.run_graph.unwrap())(std::ptr::null(), SliceRepr::empty(), std::ptr::null_mut()),
        ));
        let in_flight = tables
            .tensor_graph_async
            .as_ref()
            .expect("valid tables")
            .expect("graph calls in flight");
        observed.push((
            GroupFunction::EnqueueGraph,
            (in_flight.enqueue_graph.unwrap())(std::ptr::null(), SliceRepr::empty(), 1),
        ));
        let sharing = tables
            .shared_graph_weights
            .as_ref()
            .expect("valid tables")
            .expect("the shared-graph-weights group");
        observed.push((
            GroupFunction::ShareGraphWeights,
            (sharing.share_graph_weights.unwrap())(
                ModelLoadHandle::NULL,
                ModelHandle::NULL,
                std::ptr::null(),
            ),
        ));
    }
    // ADR-0039 classes the device report and the working set new work: answering either may
    // acquire the device, which a draining backend has stopped doing.
    let placement = tables
        .placement_capabilities
        .as_ref()
        .expect("valid tables")
        .expect("the placement-capabilities group");
    let mut placement_out = tenta_device::plugin::repr::PlacementCapabilitiesRepr::UNWRITTEN;
    let mut working_out = tenta_device::plugin::repr::WorkingSetRepr::UNWRITTEN;
    let placement_shape = tenta_device::plugin::conformance::conformance_shape();
    observed.push((
        GroupFunction::GetPlacementCapabilities,
        (placement.get_placement_capabilities.unwrap())(device, &mut placement_out),
    ));
    observed.push((
        GroupFunction::WorkingSetBytes,
        (placement.working_set_bytes.unwrap())(
            device,
            &placement_shape,
            1,
            256,
            256,
            &mut working_out,
        ),
    ));

    {
        use tenta_device::plugin::repr::{MutSliceRepr, SliceRepr};
        let models = tables
            .model_execution_state
            .as_ref()
            .expect("tables")
            .expect("native model execution state");
        let support = tables
            .serving_support
            .as_ref()
            .expect("tables")
            .expect("native serving support");
        let encoders = tables
            .model_encode
            .as_ref()
            .expect("tables")
            .expect("native encoding");
        observed.push((
            GroupFunction::BindModel,
            (models.bind_model.unwrap())(executable, std::ptr::null()),
        ));
        observed.push((
            GroupFunction::ReserveSeat,
            (models.reserve_seat.unwrap())(std::ptr::null(), 1, std::ptr::null_mut()),
        ));
        observed.push((
            GroupFunction::ParkPrefix,
            (models.park_prefix.unwrap())(std::ptr::null(), std::ptr::null_mut()),
        ));
        observed.push((
            GroupFunction::AdmitParkedPrefix,
            (models.admit_parked_prefix.unwrap())(
                std::ptr::null(),
                SliceRepr::empty(),
                std::ptr::null_mut(),
            ),
        ));
        observed.push((
            GroupFunction::RestorePrefixBytes,
            (models.restore_prefix_bytes.unwrap())(
                std::ptr::null(),
                SliceRepr::empty(),
                std::ptr::null_mut(),
            ),
        ));
        observed.push((
            GroupFunction::GraftPrefixBytes,
            (models.graft_prefix_bytes.unwrap())(
                std::ptr::null(),
                SliceRepr::empty(),
                std::ptr::null_mut(),
            ),
        ));
        observed.push((
            GroupFunction::DecodeBatched,
            (models.decode_batched.unwrap())(
                executable,
                std::ptr::null(),
                SliceRepr::empty(),
                MutSliceRepr {
                    ptr: std::ptr::null_mut(),
                    len: 0,
                },
                std::ptr::null_mut(),
            ),
        ));
        observed.push((
            GroupFunction::SetPrefixStoreBudget,
            (support.set_prefix_store_budget.unwrap())(std::ptr::null(), 0),
        ));
        let speech = tables
            .speech_window
            .as_ref()
            .expect("tables")
            .expect("the speech window");
        observed.push((
            GroupFunction::EncodeFeatures,
            (speech.encode_features.unwrap())(
                executable,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
            ),
        ));
        observed.push((
            GroupFunction::Encode,
            (encoders.encode.unwrap())(
                executable,
                std::ptr::null(),
                SliceRepr::empty(),
                SliceRepr::empty(),
                std::ptr::null_mut(),
            ),
        ));
        let rows = tables
            .model_step_rows
            .as_ref()
            .expect("tables")
            .expect("the step rows");
        observed.push((
            GroupFunction::StepRows,
            (rows.step_rows.unwrap())(
                executable,
                std::ptr::null(),
                SliceRepr::empty(),
                SliceRepr::empty(),
                MutSliceRepr {
                    ptr: std::ptr::null_mut(),
                    len: 0,
                },
                std::ptr::null_mut(),
            ),
        ));
        let prefill = tables
            .batched_prefill
            .as_ref()
            .expect("tables")
            .expect("the batched prefill");
        observed.push((
            GroupFunction::PrefillRows,
            (prefill.prefill_rows.unwrap())(
                executable,
                std::ptr::null(),
                SliceRepr::empty(),
                SliceRepr::empty(),
                std::ptr::null_mut(),
            ),
        ));
        let voices = tables
            .speech_synthesis
            .as_ref()
            .expect("tables")
            .expect("the speech synthesis");
        observed.push((
            GroupFunction::Synthesize,
            (voices.synthesize.unwrap())(
                tenta_device::plugin::repr::ModelHandle::NULL,
                std::ptr::null(),
                std::ptr::null(),
                MutSliceRepr::empty(),
                std::ptr::null_mut(),
            ),
        ));
        let batch = tables
            .speech_batch
            .as_ref()
            .expect("tables")
            .expect("the speech batch");
        observed.push((
            GroupFunction::SynthesizeRows,
            (batch.synthesize_rows.unwrap())(
                tenta_device::plugin::repr::ModelHandle::NULL,
                std::ptr::null(),
                SliceRepr::empty(),
                SliceRepr::empty(),
                MutSliceRepr::empty(),
            ),
        ));
        let towers = tables
            .tower_attachment
            .as_ref()
            .expect("tables")
            .expect("the tower attachment");
        observed.push((
            GroupFunction::AttachTower,
            (towers.attach_tower.unwrap())(std::ptr::null(), std::ptr::null()),
        ));
        let sharing = tables
            .cache_sharing
            .as_ref()
            .expect("tables")
            .expect("the cache sharing");
        observed.push((
            GroupFunction::PublishPrefix,
            (sharing.publish_prefix.unwrap())(std::ptr::null(), std::ptr::null_mut()),
        ));
        observed.push((
            GroupFunction::AttachPrefix,
            (sharing.attach_prefix.unwrap())(std::ptr::null(), std::ptr::null_mut()),
        ));
        let snapshots = tables
            .recurrent_snapshots
            .as_ref()
            .expect("tables")
            .expect("the recurrent snapshots");
        observed.push((
            GroupFunction::SetSnapshotBudget,
            (snapshots.set_snapshot_budget.unwrap())(std::ptr::null(), 0),
        ));
        let asynchronous = tables
            .async_step
            .as_ref()
            .expect("tables")
            .expect("the async step");
        observed.push((
            GroupFunction::EnqueueStepRows,
            (asynchronous.enqueue_step_rows.unwrap())(
                executable,
                std::ptr::null(),
                SliceRepr::empty(),
                0,
            ),
        ));
        observed.push((
            GroupFunction::EnqueueEncodeFeatures,
            (asynchronous.enqueue_encode_features.unwrap())(
                executable,
                std::ptr::null(),
                std::ptr::null(),
                0,
            ),
        ));
        let greedy = tables
            .greedy_rows
            .as_ref()
            .expect("tables")
            .expect("the greedy rows");
        observed.push((
            GroupFunction::StepGreedy,
            (greedy.step_greedy.unwrap())(
                executable,
                std::ptr::null(),
                SliceRepr::empty(),
                SliceRepr::empty(),
                SliceRepr::empty(),
                MutSliceRepr::empty(),
                MutSliceRepr::empty(),
                std::ptr::null_mut(),
            ),
        ));
        observed.push((
            GroupFunction::PrefillGreedy,
            (greedy.prefill_greedy.unwrap())(
                executable,
                std::ptr::null(),
                SliceRepr::empty(),
                SliceRepr::empty(),
                SliceRepr::empty(),
                MutSliceRepr::empty(),
                std::ptr::null_mut(),
            ),
        ));
        let seats = tables
            .seat_lifecycle
            .as_ref()
            .expect("tables")
            .expect("the seat lifecycle");
        observed.push((
            GroupFunction::AcquireSeat,
            (seats.acquire_seat.unwrap())(std::ptr::null(), std::ptr::null_mut()),
        ));
        let precision = tables
            .compute_precision
            .as_ref()
            .expect("tables")
            .expect("the compute precision");
        observed.push((
            GroupFunction::SetPrecisionPlan,
            (precision.set_precision_plan.unwrap())(
                tenta_device::plugin::repr::ModelLoadHandle::new(0, 0),
                std::ptr::null(),
                SliceRepr::empty(),
                MutSliceRepr::empty(),
                std::ptr::null_mut(),
            ),
        ));
        let directory = tables
            .disk_directory
            .as_ref()
            .expect("tables")
            .expect("the disk directory");
        observed.push((
            GroupFunction::SetDiskDirectory,
            (directory.set_disk_directory.unwrap())(
                tenta_device::plugin::repr::ModelLoadHandle::new(0, 0),
                std::ptr::null(),
                std::ptr::null(),
            ),
        ));
    }

    for (function, status) in &observed {
        assert_eq!(
            *status,
            Status::DRAINING,
            "{function} was served while the backend was draining"
        );
    }

    // The set that was driven is the set the ABI declares, so a function this backend starts
    // offering cannot acquire an exemption by nobody having noticed it.
    let mut driven: Vec<GroupFunction> = observed.iter().map(|(function, _)| *function).collect();
    driven.sort_unstable();
    driven.dedup();
    let mut declared: Vec<GroupFunction> = Vec::new();
    for entry in PLUGIN_FUNCTION_GROUPS {
        if !tables.offers(entry.group()).expect("valid tables") {
            continue;
        }
        for function in entry.functions() {
            if tables.present(*function).expect("valid tables") == Some(true)
                && function.draining_admission() == DrainingAdmission::NewWork
            {
                declared.push(*function);
            }
        }
    }
    declared.sort_unstable();
    assert_eq!(
        driven, declared,
        "the offered new-work functions and the ones this test drives are not the same set"
    );

    // And the other half of chapter 34's sentence: what ends the wait is still served. A null
    // executable is `bind_state`'s unbind, and it is the only way a bound state reaches
    // `release_state` — refusing it while draining would make the drain unable to finish.
    assert_eq!(
        (states.bind_state.unwrap())(state, ExecutableHandle::NULL),
        Status::OK,
        "the unbind was refused while draining, so a bound state could never be released"
    );
    assert_eq!(
        (states.release_state.unwrap())(state),
        Status::OK,
        "release_state was refused while draining"
    );
    core_ffi::call(GroupFunction::SetLifecyclePhase, || {
        (core.set_lifecycle_phase.unwrap())(backend, LifecyclePhase::Quiesced.as_repr())
    })
    .expect("the drain finished");
    host::reset();
}

/// No offered function publishes an effect it cannot then answer.
///
/// `ffi::write_out` refuses a null or misaligned out-pointer, and it used to be the *last* thing a
/// call did: `maintenance_commit` had already advanced the state's profile and generation,
/// `append_state` had already grown the object, `export_state` had already recorded the checkpoint,
/// and `execute` had already filled the caller's output allocation and recorded the submission —
/// and then the call answered `INVALID` with nothing to roll any of it back. The execute case was
/// the worst: a retry under the same identity took the deduplication arm and reported
/// `output_bytes_written: 0` for bytes it really had written, so every observable signal said no
/// work had happened and device memory said otherwise.
#[test]
fn no_offered_function_publishes_an_effect_it_cannot_answer() {
    use tenta_device::plugin::api::{
        BlockRangeRepr, ExecuteInfoRepr, ExecuteResultRepr, MaintenanceCommitInfoRepr,
    };
    use tenta_device::plugin::repr::{EventHandle, ExecutionBufferRepr};

    let _lock = host::plugin_lock();
    host::reset();
    let world = CpuWorld::fixed();
    let tables = plugin::tables();
    let mut registry = AdapterRegistry::new();
    let (_plugin, mut adapter) = lower_trusted_hosted(&mut registry);
    let (_backend, device) = opened(&mut adapter, &world);
    let allocation = adapter.alloc(device, 4096).expect("an allocation");
    let executable = adapter
        .compile_region(device, &matrix::matrix_region_artifact())
        .expect("compiled");
    adapter
        .bind(executable, &matrix::probe_bind(&world), &[])
        .expect("bound");
    let state = adapter
        .materialize_state(device, matrix::probe_preconditions()[0])
        .expect("a state representation");
    drop(adapter);

    let states = tables
        .state
        .as_ref()
        .expect("valid tables")
        .expect("the state group is offered");
    let executables = tables
        .executable
        .as_ref()
        .expect("valid tables")
        .expect("the executable group is offered");

    // `maintenance_commit`: the state's generation is what the transition publishes.
    let before = host::state_generation(state).expect("a generation");
    let transitions = [tenta_device::plugin::api::StateTransitionRepr {
        from: matrix::probe_preconditions()[0].profile,
        to: matrix::probe_preconditions()[0].profile,
        is_lossy: 0,
        admission: matrix::matrix_region_address(),
        durability_class: 1,
        orphan_ref: matrix::matrix_region_address(),
    }];
    let maintenance = MaintenanceCommitInfoRepr {
        struct_size: std::mem::size_of::<MaintenanceCommitInfoRepr>(),
        transitions: SliceRepr::of(&transitions),
        safe_point: matrix::matrix_region_address(),
        security: world.security,
    };
    assert_eq!(
        (states.maintenance_commit.unwrap())(state, &maintenance, std::ptr::null_mut()),
        Status::INVALID
    );
    assert_eq!(
        host::state_generation(state),
        Ok(before),
        "a maintenance commit that could not answer published its transition anyway"
    );

    // `append_state`: the blocks are what the append publishes.
    let range = BlockRangeRepr {
        first_block: 0,
        block_count: 2,
        tier: 0,
        reserved: 0,
    };
    assert_eq!(
        (states.append_state.unwrap())(state, &range, std::ptr::null_mut()),
        Status::INVALID
    );
    assert!(
        host::state_block(state, 0).is_err(),
        "an append that could not answer grew the object anyway"
    );

    // `export_state`: the checkpoint index it writes has no reader in this ABI, so what is checked
    // here is the status and that the state is untouched.
    assert_eq!(
        (states.export_state.unwrap())(state, std::ptr::null_mut()),
        Status::INVALID
    );
    assert_eq!(host::state_generation(state), Ok(before));

    // `execute`: the output buffer and the deduplication record are what it publishes.
    let outputs = [ExecutionBufferRepr::new(
        allocation,
        0,
        4096,
        0,
        ExecutionBufferRepr::ACCESS_WRITE,
    )];
    let preconditions = matrix::probe_preconditions();
    let contracts = matrix::probe_contracts();
    let info = ExecuteInfoRepr {
        struct_size: std::mem::size_of::<ExecuteInfoRepr>(),
        outputs: SliceRepr::of(&outputs),
        exact_preconditions: SliceRepr::of(&preconditions),
        publication_contracts: SliceRepr::of(&contracts),
        ..matrix::execute_probe(&world)
    };
    assert_eq!(
        (executables.execute.unwrap())(executable, &info, std::ptr::null_mut()),
        Status::INVALID
    );
    assert!(
        host::allocation_bytes(allocation).is_ok_and(|bytes| bytes.iter().all(|byte| *byte == 0)),
        "an execute that could not answer filled the caller's output buffer anyway"
    );

    // And the identity is still unused, so the same submission reports the bytes it writes rather
    // than the deduplication arm's zero.
    let mut result = ExecuteResultRepr {
        struct_size: 0,
        event: EventHandle::NULL,
        observed_submission_intent: 0,
        observed_precondition_digest: ContentHashRepr::ZERO,
        observed_security: world.security,
        output_bytes_written: 0,
    };
    assert_eq!(
        (executables.execute.unwrap())(executable, &info, &mut result),
        Status::OK
    );
    assert!(
        result.output_bytes_written > 0,
        "the retry took the deduplication arm and reported writing nothing"
    );
    host::reset();
}

/// The adapter of a registration refuses a draining call before it reaches the plugin.
///
/// `RegisteredPlugin::host` is the only way to an adapter that answers for a registered plugin: it
/// carries the registration's lifecycle, so `InProcessAdapter::require` asks
/// `GroupFunction::draining_admission` before the function pointer is even looked up. This crate
/// used to build every adapter — its own example included — with `InProcessAdapter::new`, whose
/// lifecycle is `None` and whose gate short-circuits, so the boundary's `DRAINING` refusal was
/// unexercised for this backend in either hosting mode.
///
/// The plugin itself stays `Active` throughout, which is what makes this a statement about the
/// adapter: the call never arrives.
#[test]
fn a_draining_registration_refuses_before_the_call_reaches_the_plugin() {
    let _lock = host::plugin_lock();
    host::reset();
    let world = CpuWorld::fixed();
    let mut registry = AdapterRegistry::new();
    let plugin =
        hosting::register(&mut registry, &plugin::tables()).expect("the backend registers");
    let registered_host = plugin
        .host(cpu_registered_event_retention_policy())
        .expect("the host is admitted");
    let (adapter, _model_port) = registered_host.split();
    let backend = adapter
        .create(world.create_info(u32::try_from(plugin.generation()).unwrap_or(1)))
        .expect("created");
    let device = adapter
        .open_device(&backend, world.physical_device, world.security)
        .expect("opened");

    plugin
        .lifecycle()
        .begin_draining()
        .expect("the registration is marked draining");
    let refusal = adapter
        .compile_region(&device, &matrix::matrix_region_artifact())
        .expect_err("new work is refused while the registration drains");
    assert_eq!(refusal.code(), RefusalCode::NOT_ACCEPTING_WORK);
    assert_eq!(
        host::phase(),
        tenta_device::plugin::lifecycle::LifecyclePhase::Active,
        "the call reached the plugin, so the adapter did not refuse it"
    );

    // An observation is still served, which is the other half of the classification.
    assert!(
        adapter.health(&device).is_ok(),
        "health was refused while draining, and draining is when a core wants to read it"
    );
    host::reset();
}

/// A declared input buffer is refused, because this backend reads none.
///
/// Its regions are content-addressed and carry their own backing, so the rows a kernel reads come
/// from the address and never from a caller's allocation. The buffer used to be admitted, checked
/// for readability and then dropped with no refusal and no signal — the accepted-and-ignored shape,
/// which a caller cannot tell from a read.
#[test]
fn a_declared_input_buffer_is_refused_because_this_backend_reads_none() {
    use tenta_device::plugin::hosting::ExecutionBuffers;
    use tenta_device::plugin::repr::ExecutionBufferRepr;

    let _lock = host::plugin_lock();
    host::reset();
    let world = CpuWorld::fixed();
    let mut registry = AdapterRegistry::new();
    let (_plugin, mut adapter) = lower_trusted_hosted(&mut registry);
    let (_backend, device) = opened(&mut adapter, &world);
    let allocation = adapter.alloc(device, 64).expect("an allocation");
    let executable = adapter
        .compile_region(device, &matrix::matrix_region_artifact())
        .expect("compiled");
    adapter
        .bind(executable, &matrix::probe_bind(&world), &[])
        .expect("bound");

    let inputs = [ExecutionBufferRepr::new(
        allocation,
        0,
        64,
        0,
        ExecutionBufferRepr::ACCESS_READ,
    )];
    let refusal = adapter
        .execute(
            executable,
            &matrix::execute_probe(&world),
            &matrix::probe_preconditions(),
            &matrix::probe_contracts(),
            &[],
            ExecutionBuffers::new(&inputs, &[]),
        )
        .expect_err("a declared input buffer is refused rather than admitted and dropped");
    assert_eq!(refusal.code(), RefusalCode::PLUGIN_REFUSED);

    // And the same execute without one runs, so what was refused is the buffer and not the call.
    assert!(
        adapter
            .execute(
                executable,
                &matrix::execute_probe(&world),
                &matrix::probe_preconditions(),
                &matrix::probe_contracts(),
                &[],
                matrix::no_buffers(),
            )
            .is_ok()
    );
    host::reset();
}

/// A plugin marked draining refuses new work on its own decision rather than because the core
/// refused it before the call.
///
/// Until ABI version 6, the lifecycle phase was purely core-side state: the plugin never knew it
/// was draining, so it could never refuse new work on its own decision. Calling into the plugin's
/// function tables directly with the backend in draining proves that the plugin itself makes the
/// refusal, answering `Status::DRAINING`.
#[test]
fn plugin_in_draining_refuses_new_work_on_its_own_decision() {
    let _lock = host::plugin_lock();
    host::reset();
    let world = CpuWorld::fixed();
    let tables = plugin::tables();
    let core = &tables.core;
    let memory = tables
        .memory
        .as_ref()
        .expect("valid tables")
        .expect("the memory group is offered");
    let mut registry = AdapterRegistry::new();
    let (_plugin, mut adapter) = lower_trusted_hosted(&mut registry);
    let (backend, device) = opened(&mut adapter, &world);
    drop(adapter);

    // Transition the backend to Draining via the ABI function.
    core_ffi::call(GroupFunction::SetLifecyclePhase, || {
        (core.set_lifecycle_phase.unwrap())(backend, LifecyclePhase::Draining.as_repr())
    })
    .expect("the backend entered draining");
    assert_eq!(host::phase(), LifecyclePhase::Draining);

    // Now call an offered new-work function directly through the plugin's C function pointer.
    // The plugin itself must refuse it with DRAINING.
    let alloc = memory.alloc.expect("alloc is offered");
    let mut out_alloc = 0_u64;
    let status = alloc(device, 64, &mut out_alloc);
    assert_eq!(
        status,
        Status::DRAINING,
        "the plugin did not refuse new work on its own decision while draining"
    );
    host::reset();
}

/// An out-of-range lifecycle phase is refused with `INVALID` rather than defaulting into `Active`.
#[test]
fn invalid_lifecycle_phase_is_refused_rather_than_defaulting_to_active() {
    let _lock = host::plugin_lock();
    host::reset();
    let world = CpuWorld::fixed();
    let tables = plugin::tables();
    let core = &tables.core;
    let mut registry = AdapterRegistry::new();
    let (_plugin, mut adapter) = lower_trusted_hosted(&mut registry);
    let (backend, _device) = opened(&mut adapter, &world);
    drop(adapter);

    assert_eq!(host::phase(), LifecyclePhase::Active);

    // Call set_lifecycle_phase with an invalid number (e.g. 99).
    let status = core_ffi::call(GroupFunction::SetLifecyclePhase, || {
        (core.set_lifecycle_phase.unwrap())(backend, 99)
    });
    match status {
        Err(PluginRefusal::PluginRefused { status, .. }) => {
            assert_eq!(status, Status::INVALID);
        }
        other => panic!("expected PluginRefused with Status::INVALID, got {other:?}"),
    }
    assert_eq!(
        host::phase(),
        LifecyclePhase::Active,
        "the phase changed after an invalid transition"
    );

    // Also verify that passing 0 (Active) from Active is refused as out of order.
    let status = core_ffi::call(GroupFunction::SetLifecyclePhase, || {
        (core.set_lifecycle_phase.unwrap())(backend, LifecyclePhase::Active.as_repr())
    });
    match status {
        Err(PluginRefusal::PluginRefused { status, .. }) => {
            assert_eq!(status, Status::INVALID);
        }
        other => panic!("expected PluginRefused with Status::INVALID, got {other:?}"),
    }

    host::reset();
}

/// An artifact delivered beside its content address from outside the fixed catalogue
/// compiles and executes successfully without host bypass.
#[test]
fn artifact_from_outside_fixed_catalogue_compiles_and_executes() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut registry = AdapterRegistry::new();
    let (_plugin, mut adapter) = lower_trusted_hosted(&mut registry);
    let world = CpuWorld::fixed();
    let (_backend, device) = opened(&mut adapter, &world);

    // A valid region that is not in the hardcoded catalogue (different row count and length).
    let custom_region = region::CpuRegion {
        operation: region::CpuOperation::FillU32,
        rows: 3,
        row_elements: 128,
        ragged_step: 0,
        stride: 1,
        distribution: region::InputDistribution::Uniform,
        scalar_bits: 0,
        position: 0,
        seed: 0xfeed_face_cafe_babe,
    }
    .admit()
    .expect("the custom region is structurally valid");

    assert!(
        !region::catalogue().contains(&custom_region),
        "custom region must not be in the hardcoded catalogue"
    );

    let bytes = custom_region.canonical_bytes();
    let artifact = ArtifactRepr::of(custom_region.content_hash(), &bytes);

    let executable = adapter
        .compile_region(device, &artifact)
        .expect("an uncatalogued artifact with valid bytes and hash compiles");

    let bind = crate::matrix::probe_bind(&world);
    adapter.bind(executable, &bind, &[]).expect("bound");

    let info = crate::matrix::execute_probe(&world);
    let preconditions = crate::matrix::probe_preconditions();
    let contracts = crate::matrix::probe_contracts();

    adapter
        .execute(
            executable,
            &info,
            &preconditions,
            &contracts,
            &[],
            crate::matrix::no_buffers(),
        )
        .expect("executed successfully");

    let outputs = host::region_outputs(executable).expect("outputs after execution");
    assert_eq!(outputs.len(), 3);
    for output in &outputs {
        match output {
            region::CpuRegionOutput::Words(words) => {
                assert_eq!(words.len(), 128);
                assert_eq!(words[0], 0xcafe_babe);
            }
            _ => panic!("expected Words output for FillU32"),
        }
    }

    host::reset();
}

/// An artifact whose content address does not match the sha256 of its payload bytes is refused.
#[test]
fn artifact_with_mismatched_hash_is_refused() {
    let _lock = host::plugin_lock();
    host::reset();
    let mut registry = AdapterRegistry::new();
    let (_plugin, mut adapter) = lower_trusted_hosted(&mut registry);
    let world = CpuWorld::fixed();
    let (_backend, device) = opened(&mut adapter, &world);

    let custom_region = region::CpuRegion {
        operation: region::CpuOperation::FillU32,
        rows: 2,
        row_elements: 64,
        ragged_step: 0,
        stride: 1,
        distribution: region::InputDistribution::Uniform,
        scalar_bits: 0,
        position: 0,
        seed: 12345,
    }
    .admit()
    .expect("valid region");

    let bytes = custom_region.canonical_bytes();
    let mut bad_hash = custom_region.content_hash();
    bad_hash.digest[0] ^= 0xff;

    let bad_artifact = ArtifactRepr::of(bad_hash, &bytes);
    let err = adapter
        .compile_region(device, &bad_artifact)
        .expect_err("mismatched artifact hash must be refused");

    match err {
        PluginRefusal::PluginRefused { status, .. } => {
            assert_eq!(status, Status::INVALID);
        }
        other => panic!("expected PluginRefused with Status::INVALID, got {other:?}"),
    }

    host::reset();
}

/// An artifact with corrupted or structurally invalid payload bytes is refused.
#[test]
fn artifact_with_corrupted_payload_is_refused() {
    use sha2::Digest;

    let _lock = host::plugin_lock();
    host::reset();
    let mut registry = AdapterRegistry::new();
    let (_plugin, mut adapter) = lower_trusted_hosted(&mut registry);
    let world = CpuWorld::fixed();
    let (_backend, device) = opened(&mut adapter, &world);

    let valid_region = region::CpuRegion {
        operation: region::CpuOperation::FillU32,
        rows: 1,
        row_elements: 64,
        ragged_step: 0,
        stride: 1,
        distribution: region::InputDistribution::Uniform,
        scalar_bits: 0,
        position: 0,
        seed: 1,
    }
    .admit()
    .expect("valid region");

    // 1. Truncated bytes: passes schema validation and sha256, refused by from_canonical_bytes on length:
    let mut truncated_bytes = valid_region.canonical_bytes();
    truncated_bytes.truncate(30);
    let digest: [u8; 32] = sha2::Sha256::digest(&truncated_bytes).into();
    let mut hash = valid_region.content_hash();
    hash.digest = digest;
    let truncated_artifact = ArtifactRepr::of(hash, &truncated_bytes);
    let err = adapter
        .compile_region(device, &truncated_artifact)
        .expect_err("truncated artifact bytes must be refused by from_canonical_bytes");
    match err {
        PluginRefusal::PluginRefused { status, .. } => {
            assert_eq!(status, Status::INVALID);
        }
        other => panic!("expected PluginRefused with Status::INVALID, got {other:?}"),
    }

    // 2. Structurally invalid fields (e.g. stride == 0) with matching sha256, refused by admit():
    let mut malformed_bytes = valid_region.canonical_bytes();
    // Offset to stride is 22 + 4 + 4 + 4 + 4 + 4 = 42
    malformed_bytes[42..46].copy_from_slice(&0_u32.to_le_bytes()); // stride = 0 is invalid
    let malformed_digest: [u8; 32] = sha2::Sha256::digest(&malformed_bytes).into();
    let mut malformed_hash = valid_region.content_hash();
    malformed_hash.digest = malformed_digest;
    let malformed_artifact = ArtifactRepr::of(malformed_hash, &malformed_bytes);
    let err2 = adapter
        .compile_region(device, &malformed_artifact)
        .expect_err("malformed region struct must be refused by admission");
    match err2 {
        PluginRefusal::PluginRefused { status, .. } => {
            assert_eq!(status, Status::INVALID);
        }
        other => panic!("expected PluginRefused with Status::INVALID, got {other:?}"),
    }

    // 3. Schema name mismatch:
    let mut bad_schema_hash = valid_region.content_hash();
    bad_schema_hash.schema_name[0] ^= 0xff;
    let canonical = valid_region.canonical_bytes();
    let bad_schema_artifact = ArtifactRepr::of(bad_schema_hash, &canonical);
    let err3 = adapter
        .compile_region(device, &bad_schema_artifact)
        .expect_err("schema mismatch must be refused");
    match err3 {
        PluginRefusal::PluginRefused { status, .. } => {
            assert_eq!(status, Status::INVALID);
        }
        other => panic!("expected PluginRefused with Status::INVALID, got {other:?}"),
    }

    host::reset();
}

// ---- ADR-0031 slice C: the opened device identity group is absent (W43) ------------------------

/// The CPU backend has no retained hardware context and offers no identity group, so the host
/// refuses the call as an undeclared capability before any callback, without a fence.
#[test]
fn the_opened_device_identity_call_is_an_undeclared_capability_and_does_not_fence() {
    let _lock = host::plugin_lock();
    host::reset();
    assert_eq!(plugin::tables().opened_device_identity.present, 0);
    let mut adapter = InProcessAdapter::new(plugin::tables(), 1).expect("the CPU tables admit");
    let world = CpuWorld::fixed();
    let (_backend, device) = opened(&mut adapter, &world);
    let answer = adapter.opened_device_identity(device);
    match &answer {
        Err(PluginRefusal::CapabilityWithoutFunction {
            function: GroupFunction::GetOpenedDeviceIdentity,
            ..
        }) => {}
        other => panic!("the CPU backend answered an identity call: {other:?}"),
    }
    let refusal = answer.expect_err("refused");
    assert_eq!(refusal.code(), RefusalCode::CAPABILITY_WITHOUT_FUNCTION);
    assert_eq!(refusal.status(), Status::UNSUPPORTED);
    assert!(!adapter.terminally_fenced());
    assert!(adapter.health(device).is_ok());
    host::reset();
}

/// **An invalidated executable is still refused an execute, with the record borrowed rather than
/// cloned.**
///
/// `CpuBackend::execute` used to take a copy of the whole `ExecutableRecord` — the region, its
/// backing rows, the bound allocations and every submission key already answered — on every call,
/// to end a borrow the reads after it never needed ended. ADR-0034 Stage 3 H1 borrows it. The
/// reads are the thing to witness, and this is the first of them: the invalidation flag, which is
/// the only reason a bound, compiled executable is refused.
///
/// **Mutation.** Drop the `record.invalidated` arm: the refusal below becomes a successful execute.
/// Drop the `record.constraint.is_none()` arm: the unbound execute succeeds.
#[test]
fn an_invalidated_executable_is_refused_an_execute() {
    let _lock = host::plugin_lock();
    host::reset();
    let world = CpuWorld::fixed();
    let mut adapter = hosting::in_process_adapter(1).expect("the lower trusted fixture builds");
    let generation = adapter.generation();
    let backend = adapter
        .create(world.create_info(u32::try_from(generation).unwrap_or(1)))
        .expect("created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");
    let executable = adapter
        .compile_region(device, &crate::matrix::matrix_region_artifact())
        .expect("compiled");

    // Bound but not yet executed, an execute is admitted: the control for both arms below.
    adapter
        .bind(executable, &crate::matrix::probe_bind(&world), &[])
        .expect("bound");
    adapter
        .execute(
            executable,
            &crate::matrix::execute_probe(&world),
            &crate::matrix::probe_preconditions(),
            &crate::matrix::probe_contracts(),
            &[],
            crate::matrix::no_buffers(),
        )
        .expect("a bound executable runs");

    // The ABI's own entry point, because no host adapter method reaches it.
    let invalidate = crate::plugin::tables()
        .executable
        .table
        .invalidate_executable
        .expect("this backend offers invalidate_executable");
    assert_eq!(invalidate(executable), Status::OK);

    let mut probe = crate::matrix::execute_probe(&world);
    probe.identity.submission_intent += 1;
    let refusal = adapter
        .execute(
            executable,
            &probe,
            &crate::matrix::probe_preconditions(),
            &crate::matrix::probe_contracts(),
            &[],
            crate::matrix::no_buffers(),
        )
        .expect_err("an invalidated executable does not run");
    assert!(
        matches!(
            refusal,
            tenta_device::plugin::PluginRefusal::PluginRefused { .. }
        ),
        "{refusal:?}"
    );
    host::reset();
}

/// **An executable that was never bound is refused an execute**, the second read the borrowed
/// record answers.
///
/// **Mutation.** Drop the `record.constraint.is_none()` arm: this execute succeeds against a
/// region with no binding.
#[test]
fn an_unbound_executable_is_refused_an_execute() {
    let _lock = host::plugin_lock();
    host::reset();
    let world = CpuWorld::fixed();
    let mut adapter = hosting::in_process_adapter(1).expect("the lower trusted fixture builds");
    let generation = adapter.generation();
    let backend = adapter
        .create(world.create_info(u32::try_from(generation).unwrap_or(1)))
        .expect("created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");
    let executable = adapter
        .compile_region(device, &crate::matrix::matrix_region_artifact())
        .expect("compiled");
    adapter
        .execute(
            executable,
            &crate::matrix::execute_probe(&world),
            &crate::matrix::probe_preconditions(),
            &crate::matrix::probe_contracts(),
            &[],
            crate::matrix::no_buffers(),
        )
        .expect_err("an unbound executable does not run");
    host::reset();
}

// ---- placement capabilities (ADR-0039, TF-P02-068 slice S6) -------------------------------------

#[cfg(target_os = "linux")]
/// `/proc/meminfo`'s field, read by this test and not by the code under test.
fn meminfo_field(name: &str) -> u64 {
    let text = fs::read_to_string("/proc/meminfo").expect("meminfo");
    let line = text
        .lines()
        .find(|line| line.starts_with(&format!("{name}:")))
        .expect("the field");
    let kib: u64 = line
        .split_whitespace()
        .nth(1)
        .expect("a number")
        .parse()
        .expect("a number");
    kib * 1024
}

#[cfg(target_os = "linux")]
/// The page the kernel maps this process's first mapping in, from `/proc/self/smaps` — a second
/// source, independent of the auxiliary vector the backend reads.
fn smaps_page() -> u64 {
    let text = fs::read_to_string("/proc/self/smaps").expect("smaps");
    let line = text
        .lines()
        .find(|line| line.starts_with("KernelPageSize:"))
        .expect("a mapping's page");
    let kib: u64 = line
        .split_whitespace()
        .nth(1)
        .expect("a number")
        .parse()
        .expect("a number");
    kib * 1024
}

/// **The device report is the machine, one tier of it, read from the operating system; free is `MemAvailable` as the
/// first report reads it; the headroom is the resident budget's reserve** (ADR-0039; TF-P02-068 slice S6; ADR-0016
/// amendment of 2026-11-17).
///
/// The total, the page and the kernel's reserve are read here from sources the code under test
/// does not read (`smaps` for the page) or reads through its own parser (`meminfo`, the sysctl),
/// and compared; the available figure is held to `MemAvailable` read beside it. No 4 GiB policy
/// bounds it: on a machine with more than 5 GiB available free is more than 4 GiB.
///
/// **Mutation.** Report free bounded by a policy figure, read `MemFree` for `MemAvailable`,
/// report a second tier, a pool block, or a headroom other than the resident reserve: this fails.
#[cfg(target_os = "linux")]
#[test]
fn the_placement_report_is_the_machine() {
    use tenta_device::plugin::repr::PlacementCapabilitiesRepr;
    let _lock = host::plugin_lock();
    host::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("the lower trusted fixture builds");
    let world = CpuWorld::fixed();
    let (_, device) = opened(&mut adapter, &world);
    let idle = adapter.placement_capabilities(device).expect("a report");
    assert_eq!(idle.admit(), Ok(()));
    assert_eq!(idle.tier_count, PlacementCapabilitiesRepr::ONE_TIER);
    assert_eq!((idle.host_free, idle.host_total), (0, 0));
    assert_eq!(
        idle.block_positions, 16,
        "the native FP16 cache uses sixteen-position blocks"
    );
    let total = meminfo_field("MemTotal");
    assert_eq!(idle.device_total, total);
    let page = smaps_page();
    assert_eq!(idle.allocation_granule, page);
    assert_eq!(idle.alignment, page);
    let min_free: u64 = fs::read_to_string("/proc/sys/vm/min_free_kbytes")
        .expect("the sysctl")
        .trim()
        .parse::<u64>()
        .expect("a number")
        * 1024;
    assert_eq!(
        idle.driver_headroom,
        min_free.max(total / 16).max(2 << 30),
        "the resident budget's reserve"
    );
    // **The operating system's figure is `MemAvailable`, not another counter.** The machine moves
    // it between two reads, so the comparison has a tolerance; `MemFree` — which leaves out the
    // page cache the kernel gives back on demand — is gibibytes away on a machine that has read its
    // models once.
    let available = meminfo_field("MemAvailable");
    assert!(
        idle.device_free.abs_diff(available) < 1 << 30,
        "the report's free {} is not the MemAvailable {available} read beside it",
        idle.device_free
    );
    if available > 5 << 30 {
        assert!(idle.device_free > 4 << 30, "no 4 GiB policy bounds it");
    }
    host::reset();
}

/// **The report moves by what the ledger reserves, and by nothing else** (ADR-0016 amendment of 2026-11-17), driven with
/// figures this test writes so the machine's own movement is out of it: the first report reads the machine (its
/// `MemAvailable`, what the ledger had backed then added back); a promise takes free down by its page charge; backing it
/// leaves free there, counted once whether or not the stated figure shows the backing; a refund gives it back; with nothing
/// reserved `device_free - driver_headroom` is the room the next begin is held to; and a later reading does not move it
/// (another process's use is read live at every begin and growth, not here).
///
/// **Mutation.** Bound free by a policy figure, ignore a promise or a backing, count a backing twice, or read the base again
/// at every report: this fails.
#[test]
fn the_report_moves_by_what_the_ledger_reserves() {
    use crate::placement::PlacementFigures;
    let _lock = host::plugin_lock();
    host::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("the lower trusted fixture builds");
    let world = CpuWorld::fixed();
    let (_, device) = opened(&mut adapter, &world);
    let page = crate::placement::page_bytes();
    let figures = |available: u64| PlacementFigures {
        total: Some(64 << 30),
        available: Some(available),
        page: Some(page),
        kernel_reserve: Some(64 << 20),
    };
    let report = |available: u64| {
        executor::backend()
            .placement_report(device, &figures(available))
            .expect("a report")
    };
    let reserved = executor::backend().memory_reserved();
    let promised = executor::backend().promised_memory();
    let idle = report(50 << 30);
    assert_eq!(idle.device_free, (50 << 30) - promised);
    assert_eq!(idle.driver_headroom, 4 << 30, "MemTotal / 16");
    if reserved == 0 {
        let room = executor::backend()
            .resident_fit_room(&figures(50 << 30), 0)
            .expect("measured")
            .1;
        assert_eq!(idle.device_free - idle.driver_headroom, room);
    }
    let promise = executor::backend()
        .reserve_memory(crate::memory_budget::ChargeClass::Fixed, 3 * page + 1)
        .expect("a promise");
    assert_eq!(promise, 4 * page);
    assert_eq!(report(50 << 30).device_free, idle.device_free - promise);
    executor::backend()
        .back_memory(crate::memory_budget::ChargeClass::Fixed, promise)
        .expect("backed");
    assert_eq!(
        report(50 << 30).device_free,
        idle.device_free - promise,
        "a backing the stated figure does not show is still counted"
    );
    assert_eq!(
        report((50 << 30) - promise).device_free,
        idle.device_free - promise,
        "and one it shows is not counted twice"
    );
    executor::backend()
        .refund_memory(crate::memory_budget::ChargeClass::Fixed, promise, promise)
        .expect("dropped");
    assert_eq!(report(50 << 30).device_free, idle.device_free);
    assert_eq!(
        report(1 << 20).device_free,
        idle.device_free,
        "the first reading stands"
    );
    host::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("the lower trusted fixture builds");
    let (_, device) = opened(&mut adapter, &world);
    assert_eq!(
        executor::backend()
            .placement_report(device, &figures(1 << 20))
            .expect("a report")
            .device_free,
        1 << 20,
        "a machine whose first reading is small reports its own figure"
    );
    host::reset();
}

/// **A live buffer the last destroy drops gives its charge back** (ADR-0016 amendment of 2026-11-17): the destroy drops
/// every allocation row, and a row still live is zeroed and refunded as `free` would, so the device's one ledger, and the
/// report a later incarnation's server reads, are not lowered for the process's life by a buffer nobody holds.
///
/// **Mutation caught:** the rows cleared without their refund (the ledger keeps the buffer's page charge).
#[test]
fn a_live_buffer_the_last_destroy_drops_gives_its_charge_back() {
    let _lock = host::plugin_lock();
    host::reset();
    let world = CpuWorld::fixed();
    let mut backend = executor::backend();
    backend.reset_in_place();
    let before = backend.memory_reserved();
    let owner = backend
        .create(&world.create_info(1))
        .expect("create")
        .expect("owner");
    let device = backend
        .open_device(owner, world.physical_device, world.security)
        .expect("open");
    backend.alloc(device, 65_536).expect("allocated");
    let page = crate::placement::page_bytes();
    assert_eq!(
        backend.memory_reserved(),
        before + 65_536_u64.div_ceil(page) * page
    );
    backend.destroy(owner).expect("destroyed");
    assert_eq!(backend.memory_reserved(), before, "the live row refunded");
    drop(backend);
    host::reset();
}

/// **Every growth is held to the resident reserve, the begin's rule** (ADR-0016 amendment of 2026-11-17), on figures this
/// test states (a 64 GiB machine with 50 available and a kernel reserve of 64 MiB, so a 4 GiB resident reserve): a promise
/// that leaves `MemAvailable − max(vm.min_free_kbytes, MemTotal / 16, 2 GiB)` to the page fits and one page more is refused
/// `BUSY` by name, though the kernel's own reserve would leave nearly 4 GiB; the device's room the one budget is told
/// (`device_room`) and the device's room every request is held to (`room_now`, `admit_memory_growth`) read the same figure; and a
/// machine whose available memory fell after the start refuses at the reserve, not at the kernel's floor.
///
/// **Mutation caught:** any growth check held to `vm.min_free_kbytes` alone again.
#[test]
fn every_growth_is_held_to_the_resident_reserve() {
    use crate::placement::PlacementFigures;
    let _lock = host::plugin_lock();
    let mut backend = executor::backend();
    backend.reset_in_place();
    let page = crate::placement::page_bytes();
    let figures = |available: u64| PlacementFigures {
        total: Some(64 << 30),
        available: Some(available),
        page: Some(page),
        kernel_reserve: Some(64 << 20),
    };
    backend.set_figures_for_test(Some(figures(50 << 30)));
    let promised = backend.promised_memory();
    let room = ((46_u64 << 30) - promised) / page * page;
    assert_eq!(backend.device_room(), Some((46 << 30) - promised));
    assert!(room <= backend.room_now());
    assert!(room + page > backend.room_now());
    let refused = backend
        .reserve_memory(crate::memory_budget::ChargeClass::Fixed, room + page)
        .expect_err("past the resident reserve");
    assert_eq!(refused.status(), tenta_device::plugin::status::Status::BUSY);
    assert!(
        refused.to_string().contains("resident reserve"),
        "{refused}"
    );
    let held = backend
        .reserve_memory(crate::memory_budget::ChargeClass::Fixed, room)
        .expect("to the reserve");
    assert!(backend.admit_memory_growth().is_ok());
    assert!(
        backend
            .reserve_memory(crate::memory_budget::ChargeClass::Fixed, 1)
            .is_err(),
        "nothing past it"
    );
    backend
        .refund_memory(crate::memory_budget::ChargeClass::Fixed, held, 0)
        .expect("refunded");
    // the machine fell to 5 GiB available after the start: 1 GiB is left above the reserve
    backend.set_figures_for_test(Some(figures(5 << 30)));
    assert!(
        backend
            .reserve_memory(crate::memory_budget::ChargeClass::Fixed, 2 << 30)
            .is_err()
    );
    let small = backend
        .reserve_memory(crate::memory_budget::ChargeClass::Fixed, 512 << 20)
        .expect("within what is left");
    backend
        .refund_memory(crate::memory_budget::ChargeClass::Fixed, small, 0)
        .expect("refunded");
    drop(backend);
    host::reset();
}

/// **The two sizing words are refused, as a backend that runs no model refuses them, and nothing
/// is fenced** — for any shape and every pair; and a tag the ABI does not define never reaches this
/// backend (the host refuses it).
///
/// **Mutation.** Answer either word with a figure, or refuse it with a status other than
/// `INVALID`: this fails.
#[test]
fn a_backend_that_runs_no_model_refuses_to_size_one() {
    use tenta_device::plugin::repr::KvBlockBytesRepr as Kv;
    let _lock = host::plugin_lock();
    host::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("the lower trusted fixture builds");
    let world = CpuWorld::fixed();
    let (_, device) = opened(&mut adapter, &world);
    let shape = tenta_device::plugin::conformance::conformance_shape();
    let invalid = |refusal: PluginRefusal| {
        matches!(
            refusal,
            PluginRefusal::PluginRefused { status, .. } if status == Status::INVALID
        )
    };
    for (key, value) in [
        (Kv::ENCODING_FP16, Kv::ENCODING_FP16),
        (Kv::ENCODING_INT4, Kv::ENCODING_FP16),
        (Kv::ENCODING_INT4, Kv::ENCODING_FP8_E4M3),
    ] {
        let refusal = adapter
            .kv_block_bytes(device, &shape, key, value)
            .expect_err("no pool");
        assert!(invalid(refusal.clone()), "{refusal:?}");
    }
    for (seats, positions, chunk) in [(1, 256, 256), (4, 32_768, 256), (2, 4_096, 128)] {
        let refusal = adapter
            .working_set(device, &shape, seats, positions, chunk)
            .expect_err("no engine");
        assert!(invalid(refusal.clone()), "{refusal:?}");
    }
    assert!(adapter.kv_block_bytes(device, &shape, 0, 0).is_err());
    assert!(!adapter.terminally_fenced());
    assert!(adapter.placement_capabilities(device).is_ok());
    host::reset();
}
