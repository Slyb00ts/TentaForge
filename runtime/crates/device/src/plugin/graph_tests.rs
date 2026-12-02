// =============================================================================
// File: graph_tests.rs
// Description: Group 21 (ADR-0045) through both hosting modes: the fixture graph loaded and run, every refusal the host owes before the backend, the load-kind record, and the post-run checks that fence an over-reporting backend.
// Example: cargo test -p tenta-device --features fixture --lib tensor_graph
// =============================================================================

use super::*;
use crate::plugin::error::PluginResult;
use crate::plugin::graph::{
    GraphLoad, GraphOutput, GraphRequest, GraphTensor, admit_graph_ports, admit_graph_run,
    admit_graph_transport, graph_signature_hash,
};
use crate::plugin::hosting::WorkerTransport;
use crate::plugin::repr::GraphPortRepr;

/// A graph load, begun, written and sealed: the handles a run needs.
struct LoadedGraph {
    device: DeviceHandle,
    context: ModelLoadContextRepr,
    seat: SeatContextRepr,
}

fn model_context(world: &ConformanceWorld, device: DeviceHandle) -> ModelLoadContextRepr {
    ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: world.security,
        device_incarnation: device.generation(),
        source_operation: crate::plugin::repr::SourceOperationContext {
            struct_size: std::mem::size_of::<crate::plugin::repr::SourceOperationContext>() as u64,
            revision: 1,
            reserved: 0,
            endpoint_id: 1,
            parent_incarnation: 1,
            row_id: 1,
            row_incarnation: 1,
            transport_incarnation: 1,
            operation_nonce: 1,
        },
    }
}

/// Opens a device and loads the fixture graph with two seats and four requests per call.
fn load_fixture_graph(adapter: &mut dyn WorkerTransport, world: &ConformanceWorld) -> LoadedGraph {
    let backend = adapter
        .create(world.create_info(1))
        .expect("backend created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("device opened");
    let context = model_context(world, device);
    let profile = fixture::canonical_fixture_graph_profile();
    let capability = adapter
        .get_model_load_capability(device, profile, &context.source_operation)
        .expect("the graph profile is answered");
    // A graph's `f32` weights are fixed code 0, not the dtype spelling 66: the two namespaces
    // are separate (ADR-0045, ADR-0012 amendment).
    assert!(capability.advertises(0), "fp32 weights");
    assert!(
        !capability.advertises(66),
        "the dtype spelling is not a weight encoding"
    );
    let (inputs, outputs) = fixture::canonical_fixture_graph_ports();
    let load = fixture::canonical_fixture_graph_load(&inputs, &outputs, 2, 4);
    let manifest = fixture::canonical_fixture_manifest();
    let answer = adapter
        .begin_graph_load(
            device,
            &context,
            &manifest,
            fixture::canonical_fixture_hash(&manifest),
            &load,
        )
        .expect("the graph load began");
    assert_eq!(answer.arena_bytes_per_seat, 4096);
    let payload = fixture::canonical_fixture_payload();
    adapter
        .write_model_chunk(
            answer.load,
            &context,
            0,
            0,
            &payload,
            fixture::canonical_fixture_chunk_hash(&payload),
        )
        .expect("the graph's chunk written");
    let model = adapter
        .seal_model(answer.load, answer.workspace, &context)
        .expect("the graph sealed");
    LoadedGraph {
        device,
        context,
        seat: SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation(),
            model,
            workspace: answer.workspace,
            slot: 0,
            reserved: 0,
        },
    }
}

/// `f32` words as the little-endian bytes a tensor carries, in storage aligned to eight.
fn tensor_bytes(words: &[f32]) -> Vec<u64> {
    let mut storage = vec![0_u64; words.len().div_ceil(2)];
    for (index, word) in words.iter().enumerate() {
        let bits = u64::from(word.to_bits());
        storage[index / 2] |= bits << (32 * (index % 2));
    }
    storage
}

fn as_bytes(words: &[u64], length: usize) -> &[u8] {
    &crate::plugin::ffi::u64_words_as_bytes(words)[..length]
}

fn as_bytes_mut(words: &mut [u64], length: usize) -> &mut [u8] {
    &mut crate::plugin::ffi::u64_words_as_bytes_mut(words)[..length]
}

fn words_of(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

fn shape(extents: &[u64]) -> [u64; 8] {
    let mut shape = [0_u64; 8];
    shape[..extents.len()].copy_from_slice(extents);
    shape
}

/// One run of the fixture graph: `rows` identity rows starting at `first`, and `state`.
/// Answers the identity output, the state out and the value-dependent output, or the refusal.
fn run_once(
    adapter: &mut dyn WorkerTransport,
    seat: &SeatContextRepr,
    rows: u64,
    first: f32,
    state: f32,
) -> PluginResult<(Vec<f32>, f32, Vec<f32>)> {
    run_with_capacity(adapter, seat, rows, first, state, (rows * 3 * 4) as usize)
}

/// [`run_once`] with the identity output's capacity named: room past the shape's product lets a
/// backend's `written` be wrong without being past the capacity.
fn run_with_capacity(
    adapter: &mut dyn WorkerTransport,
    seat: &SeatContextRepr,
    rows: u64,
    first: f32,
    state: f32,
    identity_capacity: usize,
) -> PluginResult<(Vec<f32>, f32, Vec<f32>)> {
    let identity: Vec<f32> = (0..rows * 3).map(|index| first + index as f32).collect();
    let identity_words = tensor_bytes(&identity);
    let state_words = tensor_bytes(&[state]);
    let inputs = [
        GraphTensor {
            port: 0,
            dtype: crate::plugin::graph::GRAPH_DTYPE_F32,
            rank: 2,
            shape: shape(&[rows, 3]),
            bytes: as_bytes(&identity_words, identity.len() * 4),
        },
        GraphTensor {
            port: 1,
            dtype: crate::plugin::graph::GRAPH_DTYPE_F32,
            rank: 1,
            shape: shape(&[1]),
            bytes: as_bytes(&state_words, 4),
        },
    ];
    let mut identity_out = vec![0_u64; 8];
    let mut state_out = vec![0_u64; 1];
    let mut values_out = vec![0_u64; 4];
    let mut outputs = [
        output(0, as_bytes_mut(&mut identity_out, identity_capacity)),
        output(1, as_bytes_mut(&mut state_out, 4)),
        output(2, as_bytes_mut(&mut values_out, 32)),
    ];
    let mut requests = [GraphRequest {
        inputs: &inputs,
        outputs: &mut outputs,
    }];
    let answered = adapter.run_graph(seat, &mut requests)?;
    assert_eq!(answered, 1);
    let [identity_answer, state_answer, values_answer] = &outputs;
    assert_eq!(identity_answer.shape, shape(&[rows, 3]));
    assert_eq!(identity_answer.rank, 2);
    Ok((
        words_of(&identity_answer.bytes[..identity_answer.written as usize]),
        words_of(&state_answer.bytes[..state_answer.written as usize])[0],
        words_of(&values_answer.bytes[..values_answer.written as usize]),
    ))
}

fn output(port: u32, bytes: &mut [u8]) -> GraphOutput<'_> {
    GraphOutput {
        port,
        dtype: crate::plugin::graph::GRAPH_DTYPE_F32,
        bytes,
        rank: 0,
        shape: [0; 8],
        written: 0,
    }
}

/// Everything the fixture graph must answer, and every refusal, against one adapter.
fn exercise(adapter: &mut dyn WorkerTransport, world: &ConformanceWorld) {
    let loaded = load_fixture_graph(adapter, world);
    let seat = loaded.seat;

    // The identity, two chained state round trips and a value-dependent extent inside its bound.
    let (identity, state, values) =
        run_once(adapter, &seat, 2, 2.5, 0.0).expect("the first run answers");
    assert_eq!(identity, vec![2.5, 3.5, 4.5, 5.5, 6.5, 7.5]);
    assert_eq!(state, 1.0);
    assert_eq!(values, vec![2.0, 2.0], "n = floor(2.5) = 2, filled with n");
    let (_, state, values) =
        run_once(adapter, &seat, 1, 0.75, state).expect("the chained run answers");
    assert_eq!(state, 2.0, "the state out of the first run, plus one");
    assert!(values.is_empty(), "n = 0 is inside [0, 8]");
    assert!(!adapter.terminally_fenced());

    // Past the value-dependent bound: the backend refuses, nothing fences.
    let past = run_once(adapter, &seat, 1, 9.0, 0.0);
    assert!(past.is_err(), "an extent of 9 past max 8 was answered");
    assert!(!adapter.terminally_fenced(), "a refusal fenced the adapter");

    // Host refusals, before the backend: a shape outside the bounds, a slot past the seats.
    assert!(matches!(
        run_once(adapter, &seat, 5, 0.0, 0.0),
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::RunGraph
        })
    ));
    let far_slot = SeatContextRepr { slot: 2, ..seat };
    assert!(matches!(
        run_once(adapter, &far_slot, 1, 0.0, 0.0),
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::RunGraph
        })
    ));
    let other_slot = SeatContextRepr { slot: 1, ..seat };
    run_once(adapter, &other_slot, 1, 1.0, 0.0).expect("slot 1 of two seats answers");

    // A missing port, a port out of order and a short capacity.
    let identity_words = tensor_bytes(&[1.0, 2.0, 3.0]);
    let state_words = tensor_bytes(&[0.0]);
    let identity = GraphTensor {
        port: 0,
        dtype: crate::plugin::graph::GRAPH_DTYPE_F32,
        rank: 2,
        shape: shape(&[1, 3]),
        bytes: as_bytes(&identity_words, 12),
    };
    let state_in = GraphTensor {
        port: 1,
        dtype: crate::plugin::graph::GRAPH_DTYPE_F32,
        rank: 1,
        shape: shape(&[1]),
        bytes: as_bytes(&state_words, 4),
    };
    let mut one = vec![0_u64; 2];
    let mut two = vec![0_u64; 1];
    let mut three = vec![0_u64; 4];
    for (case, inputs, identity_capacity) in [
        ("a missing port", vec![identity], 12),
        ("ports out of order", vec![state_in, identity], 12),
        ("a short capacity", vec![identity, state_in], 8),
    ] {
        let mut outputs = [
            output(0, as_bytes_mut(&mut one, identity_capacity)),
            output(1, as_bytes_mut(&mut two, 4)),
            output(2, as_bytes_mut(&mut three, 32)),
        ];
        let mut requests = [GraphRequest {
            inputs: &inputs,
            outputs: &mut outputs,
        }];
        assert!(
            matches!(
                adapter.run_graph(&seat, &mut requests),
                Err(PluginRefusal::MalformedBuffer {
                    function: GroupFunction::RunGraph
                })
            ),
            "{case} was not refused by the host"
        );
    }

    // **The load kind**: a decoder's words on the graph's handles are refused by the host, before
    // the backend, and neither refusal fences.
    let tokens = [1_u32];
    let encode_inputs = [crate::plugin::repr::EncodeInput {
        tokens: &tokens,
        output: crate::plugin::repr::EncodeOutput::Hidden,
    }];
    let mut row = [0.0_f32; 4];
    let mut rows: [&mut [f32]; 1] = [&mut row];
    assert!(matches!(
        adapter.encode(
            ExecutableHandle::new(1, 1),
            &seat,
            &encode_inputs,
            &mut rows
        ),
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::Encode
        })
    ));
    assert!(matches!(
        adapter.get_seat_capacity(&seat),
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetSeatCapacity
        })
    ));
    assert!(matches!(
        adapter.get_workspace_capacity(seat.workspace, &loaded.context),
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::GetWorkspaceCapacity
        })
    ));
    assert!(matches!(
        adapter.attach_workspace(
            seat.model,
            &loaded.context,
            &fixture::canonical_fixture_policy()
        ),
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::AttachWorkspace
        })
    ));
    assert!(!adapter.terminally_fenced());

    // And `run_graph` on a decoder's handles.
    let manifest = fixture::canonical_fixture_manifest();
    let pair = adapter
        .begin_model_load(
            loaded.device,
            &ModelLoadContextRepr {
                source_operation: crate::plugin::repr::SourceOperationContext {
                    operation_nonce: 2,
                    ..loaded.context.source_operation
                },
                ..loaded.context
            },
            &manifest,
            fixture::canonical_fixture_hash(&manifest),
            &fixture::canonical_fixture_snapshot(),
            &fixture::canonical_fixture_policy(),
            &mut None,
        )
        .expect("a decoder load began");
    let payload = fixture::canonical_fixture_payload();
    let decoder_context = ModelLoadContextRepr {
        source_operation: crate::plugin::repr::SourceOperationContext {
            operation_nonce: 2,
            ..loaded.context.source_operation
        },
        ..loaded.context
    };
    adapter
        .write_model_chunk(
            pair.load,
            &decoder_context,
            0,
            0,
            &payload,
            fixture::canonical_fixture_chunk_hash(&payload),
        )
        .expect("the decoder chunk written");
    let decoder = adapter
        .seal_model(pair.load, pair.workspace, &decoder_context)
        .expect("the decoder sealed");
    let decoder_seat = SeatContextRepr {
        model: decoder,
        workspace: pair.workspace,
        ..seat
    };
    assert!(matches!(
        run_once(adapter, &decoder_seat, 1, 0.0, 0.0),
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::RunGraph
        })
    ));
    assert!(!adapter.terminally_fenced());
}

/// **The fixture graph loads and runs in process**, with every refusal the ADR lists that a safe
/// caller can express.
#[test]
fn the_fixture_graph_loads_runs_and_refuses_in_process() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let world = ConformanceWorld::fixed();
    let mut adapter =
        InProcessAdapter::new(fixture::conforming_tables(), 1).expect("tables are admitted");
    exercise(&mut adapter, &world);
}

/// **The same through a worker**: one exercise, both hosting modes.
#[cfg(unix)]
#[test]
fn the_fixture_graph_loads_runs_and_refuses_through_a_worker() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let world = ConformanceWorld::fixed();
    let (core_stream, worker_thread) = spawn_worker(1, || {
        InProcessAdapter::new(fixture::conforming_tables(), 1).expect("tables are admitted")
    });
    let mut client = BridgeClient::new(core_stream, 1);
    exercise(&mut client, &world);
    client.shutdown().expect("worker shutdown");
    worker_thread.finish(ExpectedExit::CleanShutdown, "worker served the graph");
}

/// Opens a device on a fresh backend of `adapter` and asks the shared-graph-weights rules of it.
#[cfg(feature = "fixture")]
fn shared_weights_rules(adapter: &mut dyn WorkerTransport, world: &ConformanceWorld) {
    let backend = adapter
        .create(world.create_info(1))
        .expect("backend created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("device opened");
    let context = model_context(world, device);
    let outcome = conformance::shared_graph_weights_check(
        adapter,
        device,
        &context,
        world.expected_predicates,
    );
    assert_eq!(
        outcome,
        CheckOutcome::Held,
        "the shared-graph-weights rules"
    );
    assert!(!adapter.terminally_fenced());
    // Undeclared, the same word must not answer.
    let undeclared = conformance::shared_graph_weights_check(adapter, device, &context, 0);
    assert_eq!(undeclared, CheckOutcome::Held);
}

/// **Several loads of one graph file keep one weights span** (ABI 39, ADR-0013 amendment of
/// 2026-11-01), in process: a load that wrote nothing shares a sealed model's span and runs to the
/// bits of the load that streamed it, a load that wrote is refused, a second share is refused, and
/// the first holder released first leaves the second running.
///
/// Mutation: let the fixture share after a write, share twice, or drop the arena copy: a row fails.
#[cfg(feature = "fixture")]
#[test]
fn a_load_that_wrote_nothing_shares_the_span_of_a_sealed_graph_in_process() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let world = ConformanceWorld::fixed();
    let mut adapter =
        InProcessAdapter::new(fixture::conforming_tables(), 1).expect("tables are admitted");
    shared_weights_rules(&mut adapter, &world);
}

/// **The same through a worker**: the word crosses the bridge as opcode 114 and the answers agree.
#[cfg(all(unix, feature = "fixture"))]
#[test]
fn a_load_that_wrote_nothing_shares_the_span_of_a_sealed_graph_through_a_worker() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let world = ConformanceWorld::fixed();
    let (core_stream, worker_thread) = spawn_worker(1, || {
        InProcessAdapter::new(fixture::conforming_tables(), 1).expect("tables are admitted")
    });
    let mut client = BridgeClient::new(core_stream, 1);
    shared_weights_rules(&mut client, &world);
    client.shutdown().expect("worker shutdown");
    worker_thread.finish(
        ExpectedExit::CleanShutdown,
        "worker served the shared weights",
    );
}

/// **A load whose span root hash differs is refused, and the refused load is still fillable**
/// (ABI 39, `weights-differ`): the fixture graph's own manifest is no `onnx-graph` head, so it has no
/// span root to share from, and the `onnx-graph` conformance head cannot take a reference on it.
#[cfg(feature = "fixture")]
#[test]
fn a_load_with_other_weights_is_refused_and_stays_fillable() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let world = ConformanceWorld::fixed();
    let mut adapter =
        InProcessAdapter::new(fixture::conforming_tables(), 1).expect("tables are admitted");
    let loaded = load_fixture_graph(&mut adapter, &world);
    let backend_device = loaded.device;
    let (inputs, outputs) = conformance::onnx_conformance_ports();
    let load = conformance::onnx_conformance_load(&inputs, &outputs, 2, 4);
    let answer = adapter
        .begin_graph_load(
            backend_device,
            &loaded.context,
            conformance::onnx_conformance_head(),
            conformance::onnx_conformance_head_hash(),
            &load,
        )
        .expect("the head's load began");
    let refused = adapter.share_graph_weights(answer.load, loaded.seat.model, &loaded.context);
    assert!(refused.is_err(), "a fixture graph has another span");
    assert!(!adapter.terminally_fenced());
    adapter
        .write_model_chunk(
            answer.load,
            &loaded.context,
            0,
            0,
            conformance::onnx_conformance_weight(),
            conformance::onnx_conformance_chunk_hash(),
        )
        .expect("a refused share leaves the load fillable");
    adapter
        .seal_model(answer.load, answer.workspace, &loaded.context)
        .expect("and sealable");
}

/// **Every post-run host check refuses an `OK` answer that breaks it, and fences, in both hosting
/// modes** (ADR-0045 "The host trusts only its own copies"; ABI 18 review MEDIUM-1). Each fixture
/// misbehaviour breaks one rule and keeps the rest of the answer admissible, with room past the
/// shape in the identity output's capacity, so only that rule can refuse it.
///
/// Mutation: delete any one of `admit_graph_answer`'s rules — `rank`, dimensions past the rank,
/// the output symbol, `written` — or the in-process `answered` clause: its row fails.
#[test]
fn every_post_run_rule_refuses_and_fences_in_both_modes() {
    let _lock = fixture::behaviour_lock();
    let world = ConformanceWorld::fixed();
    for name in [
        "graph-over-reports",
        "graph-wrong-rank",
        "graph-trailing-dimension",
        "graph-wrong-symbol",
        "graph-short-count",
    ] {
        // Configured before the load: `configure` clears everything the fixture holds, and the
        // misbehaviour touches only `run_graph`.
        let misbehaviour = fixture::behaviour_named(name).expect("behaviour");
        fixture::configure(misbehaviour);
        let mut adapter =
            InProcessAdapter::new(fixture::conforming_tables(), 1).expect("tables are admitted");
        let loaded = load_fixture_graph(&mut adapter, &world);
        assert!(
            run_with_capacity(&mut adapter, &loaded.seat, 1, 1.0, 0.0, 64).is_err(),
            "{name}: answered in process"
        );
        assert!(adapter.terminally_fenced(), "{name}: no fence in process");

        #[cfg(unix)]
        {
            fixture::configure(misbehaviour);
            let (core_stream, worker_thread) = spawn_worker(1, || {
                InProcessAdapter::new(fixture::conforming_tables(), 1).expect("tables are admitted")
            });
            let mut client = BridgeClient::new(core_stream, 1);
            let loaded = load_fixture_graph(&mut client, &world);
            assert!(
                run_with_capacity(&mut client, &loaded.seat, 1, 1.0, 0.0, 64).is_err(),
                "{name}: answered through a worker"
            );
            assert!(
                client.terminally_fenced(),
                "{name}: no fence through a worker"
            );
            fixture::configure(Behaviour::conforming());
            drop(client);
            worker_thread.finish(
                ExpectedExit::Quarantined(PluginRefusal::MalformedBuffer {
                    function: GroupFunction::RunGraph,
                }),
                name,
            );
        }
    }
    fixture::configure(Behaviour::conforming());
}

fn data_port(bounds: &[(u64, u64, u32)]) -> GraphPortRepr {
    let mut port = GraphPortRepr {
        struct_size: std::mem::size_of::<GraphPortRepr>(),
        role: crate::plugin::graph::GRAPH_ROLE_DATA,
        pair: 0,
        dtype: crate::plugin::graph::GRAPH_DTYPE_F32,
        rank: bounds.len() as u32,
        min: [0; 8],
        max: [0; 8],
        symbol: [0; 8],
        value_dependent: 0,
        reserved: 0,
    };
    for (dimension, (min, max, symbol)) in bounds.iter().enumerate() {
        port.min[dimension] = *min;
        port.max[dimension] = *max;
        port.symbol[dimension] = *symbol;
    }
    port
}

/// **Unequal shared symbols are refused by the shared run admission**, which both hosting modes
/// call. The fixture graph has one input carrying its symbol, so the case cannot be spelled as a
/// run of it; it is witnessed here against the one function. Overlap has its own witness,
/// [`overlapping_outputs_and_inputs_are_refused_before_the_backend_in_both_modes`].
#[test]
fn unequal_shared_symbols_are_refused_by_run_admission() {
    let function = GroupFunction::RunGraph;
    let record = crate::plugin::graph::GraphLoadRecord {
        seats: 1,
        max_requests: 4,
        inputs: vec![data_port(&[(1, 4, 7)]), data_port(&[(1, 4, 7)])],
        outputs: vec![data_port(&[(1, 4, 7)])],
    };
    let words = tensor_bytes(&[1.0, 2.0, 3.0, 4.0]);
    let tensor = |rows: u64| GraphTensor {
        port: 0,
        dtype: crate::plugin::graph::GRAPH_DTYPE_F32,
        rank: 1,
        shape: shape(&[rows]),
        bytes: as_bytes(&words, rows as usize * 4),
    };
    let mut out = vec![0_u64; 2];
    let equal = [
        tensor(2),
        GraphTensor {
            port: 1,
            ..tensor(2)
        },
    ];
    let mut outputs = [output(0, as_bytes_mut(&mut out, 16))];
    let requests = [GraphRequest {
        inputs: &equal,
        outputs: &mut outputs,
    }];
    assert_eq!(admit_graph_run(&record, &requests, function), Ok(()));
    let unequal = [
        tensor(2),
        GraphTensor {
            port: 1,
            ..tensor(3)
        },
    ];
    let mut outputs = [output(0, as_bytes_mut(&mut out, 16))];
    let requests = [GraphRequest {
        inputs: &unequal,
        outputs: &mut outputs,
    }];
    assert_eq!(
        admit_graph_run(&record, &requests, function),
        Err(PluginRefusal::MalformedBuffer { function }),
        "symbol 7 is 2 in one input and 3 in the other"
    );
}

/// **Both transport bounds are checked, each on its own** (ADR-0045 "The transport cap").
///
/// Mutation: delete either clause of `admit_graph_transport`: its row fails.
#[test]
fn a_graph_run_past_either_frame_bound_is_refused() {
    use crate::plugin::bridge::MAX_FRAME_PAYLOAD;
    use crate::plugin::graph::RunGraphSizes;
    let function = GroupFunction::RunGraph;
    let refused = Err(PluginRefusal::MalformedBuffer { function });
    let small = RunGraphSizes {
        inputs: vec![16],
        capacities: vec![16],
    };
    assert_eq!(admit_graph_transport(&[small], function), Ok(()));
    let big_input = RunGraphSizes {
        inputs: vec![MAX_FRAME_PAYLOAD as u64],
        capacities: vec![16],
    };
    assert_eq!(
        admit_graph_transport(&[big_input], function),
        refused,
        "the request bound"
    );
    let big_output = RunGraphSizes {
        inputs: vec![16],
        capacities: vec![MAX_FRAME_PAYLOAD as u64],
    };
    assert_eq!(
        admit_graph_transport(&[big_output], function),
        refused,
        "the reply bound"
    );
    let overflow = RunGraphSizes {
        inputs: vec![u64::MAX, u64::MAX],
        capacities: vec![u64::MAX, u64::MAX],
    };
    assert_eq!(admit_graph_transport(&[overflow], function), refused);
}

/// **A load's ports are refused for every rule the ADR lists**, and the fixture graph's admitted.
#[test]
fn graph_ports_are_refused_for_every_load_rule() {
    let function = GroupFunction::BeginGraphLoad;
    let (inputs, outputs) = fixture::canonical_fixture_graph_ports();
    assert_eq!(admit_graph_ports(&inputs, &outputs, function), Ok(()));
    let refused = |inputs: &[GraphPortRepr], outputs: &[GraphPortRepr]| {
        admit_graph_ports(inputs, outputs, function).is_err()
    };
    let mutate = |list: &[GraphPortRepr], index: usize, change: &dyn Fn(&mut GraphPortRepr)| {
        let mut list = list.to_vec();
        change(&mut list[index]);
        list
    };
    // Each list holds one to 32 ports.
    assert!(refused(&[], &outputs));
    assert!(refused(&vec![inputs[0]; 33], &outputs));
    // A role legal for its list, a data port's pair zero.
    assert!(refused(
        &mutate(&inputs, 0, &|port| port.role = 3),
        &outputs
    ));
    assert!(refused(
        &mutate(&inputs, 0, &|port| port.role = 9),
        &outputs
    ));
    assert!(refused(
        &mutate(&inputs, 0, &|port| port.pair = 1),
        &outputs
    ));
    // A state pair symmetric and alike.
    assert!(refused(
        &mutate(&inputs, 1, &|port| port.pair = 2),
        &outputs
    ));
    assert!(refused(
        &inputs,
        &mutate(&outputs, 1, &|port| port.pair = 0)
    ));
    assert!(refused(
        &inputs,
        &mutate(&outputs, 1, &|port| port.max[0] = 2)
    ));
    // An admitted dtype, a rank of at most eight, ordered bounds, zeros past the rank.
    assert!(refused(
        &mutate(&inputs, 0, &|port| port.dtype = 0),
        &outputs
    ));
    assert!(refused(
        &mutate(&inputs, 0, &|port| port.dtype = 121),
        &outputs
    ));
    assert!(refused(
        &mutate(&inputs, 0, &|port| port.rank = 9),
        &outputs
    ));
    assert!(refused(
        &mutate(&inputs, 0, &|port| port.min[0] = 5),
        &outputs
    ));
    assert!(refused(
        &mutate(&inputs, 0, &|port| port.max[5] = 1),
        &outputs
    ));
    // Value-dependent bits: outputs only, below the rank, no symbol, never on a state port.
    assert!(refused(
        &mutate(&inputs, 0, &|port| port.value_dependent = 1),
        &outputs
    ));
    assert!(refused(
        &inputs,
        &mutate(&outputs, 2, &|port| port.value_dependent = 2)
    ));
    assert!(refused(
        &inputs,
        &mutate(&outputs, 0, &|port| port.value_dependent = 1)
    ));
    assert!(refused(
        &inputs,
        &mutate(&outputs, 1, &|port| port.value_dependent = 1)
    ));
    // One `[min, max]` per symbol.
    assert!(refused(
        &inputs,
        &mutate(&outputs, 0, &|port| port.max[0] = 3)
    ));
    // The reserved word and the size word.
    assert!(refused(
        &mutate(&inputs, 0, &|port| port.reserved = 1),
        &outputs
    ));
    assert!(refused(
        &mutate(&inputs, 0, &|port| port.struct_size = 0),
        &outputs
    ));
    // One tensor's `max` bytes within a frame.
    assert!(refused(
        &inputs,
        &mutate(&outputs, 2, &|port| port.max[0] = u64::MAX / 4)
    ));
}

/// **A load whose identity hashes are not the host's own recomputation is refused** before the
/// backend, and so is every scalar rule of the load.
#[test]
fn a_graph_load_is_refused_for_its_hashes_and_scalars() {
    let function = GroupFunction::BeginGraphLoad;
    let (inputs, outputs) = fixture::canonical_fixture_graph_ports();
    let load = fixture::canonical_fixture_graph_load(&inputs, &outputs, 2, 4);
    assert!(crate::plugin::graph::admit_graph_load(&load, function).is_ok());
    let refused = |load: GraphLoad<'_>| crate::plugin::graph::admit_graph_load(&load, function);
    let mut wrong_signature = load;
    wrong_signature.signature_hash = graph_signature_hash(&inputs, &inputs);
    assert!(refused(wrong_signature).is_err(), "signature");
    let mut wrong_snapshot = load;
    wrong_snapshot.snapshot_hash = load.signature_hash;
    assert!(refused(wrong_snapshot).is_err(), "snapshot");
    let mut moved = load;
    moved.source_artifact_length += 1;
    assert!(refused(moved).is_err(), "the snapshot binds the length");
    for seats in [0, 65] {
        assert!(
            refused(GraphLoad { seats, ..load }).is_err(),
            "{seats} seats"
        );
    }
    for max_requests in [0, 257] {
        assert!(
            refused(GraphLoad {
                max_requests,
                ..load
            })
            .is_err()
        );
    }
    assert!(
        refused(GraphLoad {
            weights_on_card_value: 5,
            ..load
        })
        .is_err()
    );
    assert!(
        refused(GraphLoad {
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_AT_MOST,
            ..load
        })
        .is_err()
    );
    assert!(
        refused(GraphLoad {
            weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_AT_MOST,
            weights_on_card_value: 5,
            ..load
        })
        .is_ok()
    );
}

/// **Both hosts refuse a run whose reply could not cross a frame, before anything is sent or
/// called** (ADR-0045 "The transport cap"): in process, where nothing would cut it short, and in
/// the bridge client, before the request leaves.
///
/// Mutation: delete the bound's call in `InProcessAdapter::run_graph` (the fixture then answers
/// `Ok`) or in `BridgeClient::run_graph` (the worker then answers its own frame-length refusal,
/// not `MalformedBuffer`): the matching mode fails.
#[test]
fn a_run_past_the_reply_bound_is_refused_by_both_hosts_before_the_backend() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let world = ConformanceWorld::fixed();
    let check = |adapter: &mut dyn WorkerTransport| {
        let loaded = load_fixture_graph(adapter, &world);
        let identity_words = tensor_bytes(&[1.0, 2.0, 3.0]);
        let state_words = tensor_bytes(&[0.0]);
        let inputs = [
            GraphTensor {
                port: 0,
                dtype: crate::plugin::graph::GRAPH_DTYPE_F32,
                rank: 2,
                shape: shape(&[1, 3]),
                bytes: as_bytes(&identity_words, 12),
            },
            GraphTensor {
                port: 1,
                dtype: crate::plugin::graph::GRAPH_DTYPE_F32,
                rank: 1,
                shape: shape(&[1]),
                bytes: as_bytes(&state_words, 4),
            },
        ];
        let mut one = vec![0_u64; 2];
        let mut two = vec![0_u64; 1];
        // A value-dependent capacity a frame cannot carry back.
        let mut huge = vec![0_u64; crate::plugin::bridge::MAX_FRAME_PAYLOAD / 8 + 1];
        let mut outputs = [
            output(0, as_bytes_mut(&mut one, 12)),
            output(1, as_bytes_mut(&mut two, 4)),
            output(2, crate::plugin::ffi::u64_words_as_bytes_mut(&mut huge)),
        ];
        let mut requests = [GraphRequest {
            inputs: &inputs,
            outputs: &mut outputs,
        }];
        assert!(matches!(
            adapter.run_graph(&loaded.seat, &mut requests),
            Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::RunGraph
            })
        ));
        assert!(!adapter.terminally_fenced());
    };
    let mut adapter =
        InProcessAdapter::new(fixture::conforming_tables(), 1).expect("tables are admitted");
    check(&mut adapter);
    #[cfg(unix)]
    {
        fixture::configure(Behaviour::conforming());
        let (core_stream, worker_thread) = spawn_worker(1, || {
            InProcessAdapter::new(fixture::conforming_tables(), 1).expect("tables are admitted")
        });
        let mut client = BridgeClient::new(core_stream, 1);
        check(&mut client);
        client.shutdown().expect("worker shutdown");
        worker_thread.finish(ExpectedExit::CleanShutdown, "worker never saw the run");
    }
}

/// **A stream that drops four bytes from the first output row of the next `RunGraph` reply**,
/// leaving its `written` as the worker sent it: a reply whose row is shorter than what it claims.
#[cfg(unix)]
struct ShortRowStream {
    inner: std::os::unix::net::UnixStream,
    sent: Vec<u8>,
    tamper_next_reply: bool,
    pending: std::io::Cursor<Vec<u8>>,
}

#[cfg(unix)]
impl std::io::Write for ShortRowStream {
    fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
        self.sent.extend_from_slice(buffer);
        // Whole frames: a four-byte length, then the payload, whose first word is the opcode.
        while self.sent.len() >= 4 {
            let length = u32::from_le_bytes(self.sent[..4].try_into().expect("four")) as usize;
            if self.sent.len() < 4 + length {
                break;
            }
            let opcode = self
                .sent
                .get(4..8)
                .map(|word| u32::from_le_bytes(word.try_into().expect("four")));
            self.tamper_next_reply = opcode == Some(75);
            self.sent.drain(..4 + length);
        }
        self.inner.write(buffer)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

#[cfg(unix)]
impl std::io::Read for ShortRowStream {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        if self.pending.position() < self.pending.get_ref().len() as u64 {
            return self.pending.read(buffer);
        }
        if !self.tamper_next_reply {
            return self.inner.read(buffer);
        }
        self.tamper_next_reply = false;
        let mut header = [0_u8; 4];
        self.inner.read_exact(&mut header)?;
        let mut payload = vec![0_u8; u32::from_le_bytes(header) as usize];
        self.inner.read_exact(&mut payload)?;
        // disposition 4, answered 8, request count 8, output count 8; then the first output's
        // rank 4, shape 64, written 8 and the byte-length prefix at 100.
        let prefix = 4 + 8 + 8 + 8 + 4 + 64 + 8;
        let length = u64::from_le_bytes(payload[prefix..prefix + 8].try_into().expect("eight"));
        payload[prefix..prefix + 8].copy_from_slice(&(length - 4).to_le_bytes());
        let end = prefix + 8 + length as usize;
        payload.drain(end - 4..end);
        let mut framed = (payload.len() as u32).to_le_bytes().to_vec();
        framed.extend_from_slice(&payload);
        self.pending = std::io::Cursor::new(framed);
        self.pending.read(buffer)
    }
}

/// **The bridge client refuses a reply row shorter than its `written`** before copying anything
/// (ADR-0045 "Through the bridge, each reply row's byte length must equal its `written`"). The row
/// is cut in transit, after the worker's own checks passed, so only the client's check stands
/// between it and a caller reading four bytes nobody wrote.
///
/// Mutation: drop the row-length clause of `BridgeClient::run_graph`: the run answers `Ok`.
#[cfg(unix)]
#[test]
fn the_bridge_client_refuses_a_reply_row_shorter_than_its_written() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let world = ConformanceWorld::fixed();
    let (core_stream, worker_thread) = spawn_closing_worker(1, || {
        InProcessAdapter::new(fixture::conforming_tables(), 1).expect("tables are admitted")
    });
    let stream = ShortRowStream {
        inner: core_stream,
        sent: Vec::new(),
        tamper_next_reply: false,
        pending: std::io::Cursor::new(Vec::new()),
    };
    let mut client = BridgeClient::new(stream, 1);
    let loaded = load_fixture_graph(&mut client, &world);
    assert!(matches!(
        run_once(&mut client, &loaded.seat, 1, 1.0, 0.0),
        Err(PluginRefusal::MalformedBuffer {
            function: GroupFunction::RunGraph
        })
    ));
    assert!(client.terminally_fenced());
    drop(client);
    worker_thread.finish(
        ExpectedExit::PeerClosed,
        "the client closed after its fence",
    );
}

/// **A stream that pads the next `RunGraph` reply with zeros to `target` payload bytes**: a reply
/// longer than the one the worker sent, declared at the length the test names.
#[cfg(unix)]
struct PaddedReplyStream {
    inner: std::os::unix::net::UnixStream,
    sent: Vec<u8>,
    tamper_next_reply: bool,
    target: usize,
    pending: std::io::Cursor<Vec<u8>>,
}

#[cfg(unix)]
impl std::io::Write for PaddedReplyStream {
    fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
        self.sent.extend_from_slice(buffer);
        while self.sent.len() >= 4 {
            let length = u32::from_le_bytes(self.sent[..4].try_into().expect("four")) as usize;
            if self.sent.len() < 4 + length {
                break;
            }
            let opcode = self
                .sent
                .get(4..8)
                .map(|word| u32::from_le_bytes(word.try_into().expect("four")));
            self.tamper_next_reply = opcode == Some(75);
            self.sent.drain(..4 + length);
        }
        self.inner.write(buffer)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

#[cfg(unix)]
impl std::io::Read for PaddedReplyStream {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        if self.pending.position() < self.pending.get_ref().len() as u64 {
            return self.pending.read(buffer);
        }
        if !self.tamper_next_reply {
            return self.inner.read(buffer);
        }
        self.tamper_next_reply = false;
        let mut header = [0_u8; 4];
        self.inner.read_exact(&mut header)?;
        let mut payload = vec![0_u8; u32::from_le_bytes(header) as usize];
        self.inner.read_exact(&mut payload)?;
        assert!(payload.len() < self.target, "the worker's reply is shorter");
        payload.resize(self.target, 0);
        let mut framed = (payload.len() as u32).to_le_bytes().to_vec();
        framed.extend_from_slice(&payload);
        self.pending = std::io::Cursor::new(framed);
        self.pending.read(buffer)
    }
}

/// **A `RunGraph` reply declared past its bound is refused before it is reserved** (S4d E2): the
/// client computes the reply's largest legal length from the capacities it sent, and a declared
/// length one byte past it is the frame-length defect, read no further, with the client fenced.
/// At exactly the bound the frame is read, and the zeros after the answer are what refuses it
/// (trailing bytes) — the witness that the bound, not the decoder, refused the longer one.
///
/// Mutation: read staged replies with the frame's bound instead of the run's: the longer reply is
/// reserved and refused as trailing bytes.
#[cfg(unix)]
#[test]
fn a_run_graph_reply_past_its_bound_is_refused_before_it_is_reserved() {
    use crate::plugin::graph::{RunGraphSizes, run_graph_host_staging};
    use crate::plugin::hosting::HostingMode;
    let _lock = fixture::behaviour_lock();
    // `run_once(.., 1, ..)`: inputs of 12 and 4 bytes, capacities of 12, 4 and 32.
    let sizes = [RunGraphSizes {
        inputs: vec![12, 4],
        capacities: vec![12, 4, 32],
    }];
    let bound = crate::plugin::bridge::run_graph_reply_bytes(&sizes).expect("a bound") as usize;
    assert_eq!(bound, 20 + 8 + 3 * 84 + 48);
    assert!(run_graph_host_staging(HostingMode::WorkerProcess, &sizes).is_some());
    for (target, defect) in [
        (
            bound + 1,
            crate::plugin::error::BridgeDefect::LengthPastFrame,
        ),
        (bound, crate::plugin::error::BridgeDefect::TrailingBytes),
    ] {
        fixture::configure(Behaviour::conforming());
        let world = ConformanceWorld::fixed();
        let (core_stream, worker_thread) = spawn_closing_worker(1, || {
            InProcessAdapter::new(fixture::conforming_tables(), 1).expect("tables are admitted")
        });
        let stream = PaddedReplyStream {
            inner: core_stream,
            sent: Vec::new(),
            tamper_next_reply: false,
            target,
            pending: std::io::Cursor::new(Vec::new()),
        };
        let mut client = BridgeClient::new(stream, 1);
        let loaded = load_fixture_graph(&mut client, &world);
        assert_eq!(
            run_once(&mut client, &loaded.seat, 1, 1.0, 0.0).map(|_| ()),
            Err(PluginRefusal::BridgeProtocol { defect }),
            "a reply of {target} B against a bound of {bound} B"
        );
        assert!(client.terminally_fenced());
        drop(client);
        worker_thread.finish(
            ExpectedExit::PeerClosed,
            "the client closed after its fence",
        );
    }
}

/// **An output overlapping another output, or an input across requests, is refused before the
/// backend in both hosting modes** (ADR-0045 "No overlap"; ABI 18 review MEDIUM-2).
///
/// The aliasing views come from `ffi::overlapping_views_for_refusal_test`: the safe API cannot
/// build them, which is why the check guards only a raw-pointer caller. Every other rule of each
/// run is kept, so only the overlap check can refuse it.
///
/// Mutation: delete the `admit_no_overlap` call in `admit_graph_run`: both cases are answered.
#[test]
fn overlapping_outputs_and_inputs_are_refused_before_the_backend_in_both_modes() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let world = ConformanceWorld::fixed();
    let check = |adapter: &mut dyn WorkerTransport| {
        let loaded = load_fixture_graph(adapter, &world);
        let identity_words = tensor_bytes(&[1.0, 2.0, 3.0]);
        let state_words = tensor_bytes(&[0.0]);
        let identity = GraphTensor {
            port: 0,
            dtype: crate::plugin::graph::GRAPH_DTYPE_F32,
            rank: 2,
            shape: shape(&[1, 3]),
            bytes: as_bytes(&identity_words, 12),
        };
        let state_in = GraphTensor {
            port: 1,
            dtype: crate::plugin::graph::GRAPH_DTYPE_F32,
            rank: 1,
            shape: shape(&[1]),
            bytes: as_bytes(&state_words, 4),
        };
        let inputs = [identity, state_in];
        let refused = |answer: PluginResult<u64>| {
            matches!(
                answer,
                Err(PluginRefusal::MalformedBuffer {
                    function: GroupFunction::RunGraph
                })
            )
        };

        // Two outputs of one request over one buffer: the identity output's 48 bytes and the
        // value-dependent output's 32, starting 16 bytes in.
        let mut shared = vec![0_u64; 6];
        let mut state_out = vec![0_u64; 1];
        let (whole, tail) = crate::plugin::ffi::overlapping_views_for_refusal_test(
            crate::plugin::ffi::u64_words_as_bytes_mut(&mut shared),
            16,
        );
        let mut outputs = [
            output(0, whole),
            output(1, as_bytes_mut(&mut state_out, 4)),
            output(2, tail),
        ];
        let mut requests = [GraphRequest {
            inputs: &inputs,
            outputs: &mut outputs,
        }];
        assert!(
            refused(adapter.run_graph(&loaded.seat, &mut requests)),
            "two outputs over one buffer were admitted"
        );

        // An input of the second request over an output of the first.
        let mut aliased = vec![0_u64; 6];
        let (first_output, second_input) = crate::plugin::ffi::overlapping_views_for_refusal_test(
            crate::plugin::ffi::u64_words_as_bytes_mut(&mut aliased),
            0,
        );
        let second_identity = GraphTensor {
            bytes: &second_input[..12],
            ..identity
        };
        let second_inputs = [second_identity, state_in];
        let mut state_one = vec![0_u64; 1];
        let mut values_one = vec![0_u64; 4];
        let mut identity_two = vec![0_u64; 2];
        let mut state_two = vec![0_u64; 1];
        let mut values_two = vec![0_u64; 4];
        let mut first = [
            output(0, &mut first_output[..12]),
            output(1, as_bytes_mut(&mut state_one, 4)),
            output(2, as_bytes_mut(&mut values_one, 32)),
        ];
        let mut second = [
            output(0, as_bytes_mut(&mut identity_two, 12)),
            output(1, as_bytes_mut(&mut state_two, 4)),
            output(2, as_bytes_mut(&mut values_two, 32)),
        ];
        let mut requests = [
            GraphRequest {
                inputs: &inputs,
                outputs: &mut first,
            },
            GraphRequest {
                inputs: &second_inputs,
                outputs: &mut second,
            },
        ];
        assert!(
            refused(adapter.run_graph(&loaded.seat, &mut requests)),
            "an input over another request's output was admitted"
        );
        assert!(!adapter.terminally_fenced(), "a host refusal fenced");
    };
    let mut adapter =
        InProcessAdapter::new(fixture::conforming_tables(), 1).expect("tables are admitted");
    check(&mut adapter);
    #[cfg(unix)]
    {
        fixture::configure(Behaviour::conforming());
        let (core_stream, worker_thread) = spawn_worker(1, || {
            InProcessAdapter::new(fixture::conforming_tables(), 1).expect("tables are admitted")
        });
        let mut client = BridgeClient::new(core_stream, 1);
        check(&mut client);
        client.shutdown().expect("worker shutdown");
        worker_thread.finish(
            ExpectedExit::CleanShutdown,
            "worker never saw an aliased run",
        );
    }
}

/// **The conformance graph's two identity hashes are pinned to digests computed outside this code**
/// (ABI 18 review MEDIUM-3). Python's `hashlib` over the ADR's preimages, written from the ADR
/// text: `TGS1`, the counts and each port's 180-byte record for the signature; `TGL1`, the
/// encoded manifest hash, its length (910), the encoded profile and the encoded signature for the
/// snapshot. The reviewer's own recomputation gave the same two values.
///
/// Mutation: drop or reorder any part of either preimage: its row fails.
#[test]
fn the_conformance_graph_hashes_are_the_independent_digests() {
    let (inputs, outputs) = crate::plugin::conformance::conformance_graph_ports();
    let load = crate::plugin::conformance::conformance_graph_load(&inputs, &outputs, 2, 4);
    let hex = |hash: &crate::plugin::repr::ContentHashRepr| {
        hash.digest
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    };
    assert_eq!(load.source_artifact_length, 910);
    assert_eq!(
        hex(&load.signature_hash),
        "1e23cd60874e475e54e1b50439a14f9b65d00a3f1ab396e767a41b0c8407eca3"
    );
    assert_eq!(
        hex(&load.snapshot_hash),
        "fcc53a1dcdb11f2dfe8fe8e81a57e9fe849c8b7b4ab7d3f074d6816181e0f276"
    );
    // Placement is not identity: seats and the request bound leave the snapshot as it is.
    let placed = crate::plugin::conformance::conformance_graph_load(&inputs, &outputs, 7, 1);
    assert_eq!(placed.snapshot_hash, load.snapshot_hash);
}

// ---- TF-P02-080 S3: the `onnx-graph` conformance head, the cap head and the renames ----------

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// **Check 27's `onnx-graph` profile constants are the codec's** (contract 8.2). Production
/// `tenta-device` does not depend on the codec, so the two digests are constants in
/// `conformance.rs`; this compares them with the leaf codec's grammar hash, and the schema table
/// with the one the oracle's conformance head, written with the S2 producer's profile, embeds —
/// which the codec only decodes under the profile that names it.
///
/// Mutation: change one byte of either constant: its assertion fails.
#[cfg(feature = "fixture")]
#[test]
fn the_onnx_graph_profile_constants_are_the_codecs() {
    let profile = conformance::onnx_graph_profile();
    let body = tenta_execution_artifact::onnx_graph_body_hash().expect("the grammar hash");
    assert_eq!(
        profile.body_hash,
        ContentHashRepr::of(&body).expect("a wire hash")
    );
    assert_eq!(
        hex(&conformance::onnx_graph_schema_table_digest(1).expect("profile 1")),
        "afa11847330fe7f87f9263ab3c3e288fc8a0286196f54df9c8913510db922f92"
    );
    let descriptor = tenta_execution_artifact::ProfileDescriptor {
        name: conformance::ONNX_GRAPH_PROFILE_NAME.to_owned(),
        version: conformance::ONNX_GRAPH_PROFILE_VERSION,
        body_hash: body,
        schema_ref: profile.schema_ref.to_hash().expect("the schema table hash"),
    };
    let (head, _) = tenta_execution_artifact::decode_onnx_graph_head(
        conformance::onnx_conformance_head(),
        &descriptor,
        &tenta_execution_artifact::OnnxGraphParseLimits::FIXED,
    )
    .expect("the conformance head decodes under the constants' profile");
    assert_eq!(
        ContentHashRepr::of(&head.schema_table).expect("a wire hash"),
        profile.schema_ref
    );
    // The hard-coded port rows are the head's own.
    let (inputs, outputs) = conformance::onnx_conformance_ports();
    let row = |port: &GraphPortRepr| {
        (
            port.role,
            port.pair,
            port.dtype,
            port.rank,
            port.min,
            port.max,
            port.symbol,
            port.value_dependent,
        )
    };
    let head_row = |port: &tenta_execution_artifact::OnnxGraphPortRow| {
        (
            port.role,
            port.pair,
            port.dtype,
            port.rank,
            port.min,
            port.max,
            port.symbol,
            port.value_dependent,
        )
    };
    assert_eq!(
        inputs.iter().map(row).collect::<Vec<_>>(),
        head.inputs.iter().map(head_row).collect::<Vec<_>>()
    );
    assert_eq!(
        outputs.iter().map(row).collect::<Vec<_>>(),
        head.outputs
            .iter()
            .map(|(port, _)| head_row(port))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        ContentHashRepr::of(&head.signature).expect("a wire hash"),
        graph_signature_hash(&inputs, &outputs)
    );
}

/// **The conformance head the device carries is the oracle's, byte for byte**, and the constants
/// built around it reproduce the oracle's digests (`goldens/s3-goldens.txt`, "conformance head"
/// and "conformance chunk").
///
/// Mutation: change a port row, the profile, the chunk preimage or one byte of either file: a row
/// fails.
#[test]
fn the_onnx_conformance_head_is_the_oracles() {
    let head = conformance::onnx_conformance_head();
    assert_eq!(head.len(), 2400);
    assert_eq!(
        hex(&sha2::Sha256::digest(head)),
        "74fccd8feb1297c923628d07302bb7f4639586f006fc3e32464f7c1d1105acff"
    );
    let weight = conformance::onnx_conformance_weight();
    assert_eq!(weight, 1.0_f32.to_le_bytes());
    assert_eq!(
        hex(&sha2::Sha256::digest(weight)),
        "e00e5eb9444182f352323374ef4e08ebcb784725fdd4fd612d7730540b3e0c8c"
    );
    let chunk = conformance::onnx_conformance_chunk_hash();
    assert_eq!(
        hex(&chunk.digest),
        "37ebd3a210892983ac7a557a2505c3b4e9f3a11d365951d870ccc655a21616a3"
    );
    assert_eq!(chunk.schema_version, 2);
    let identity = conformance::onnx_conformance_head_hash();
    assert_eq!(
        identity.digest,
        <[u8; 32]>::from(sha2::Sha256::digest(head))
    );
    assert_eq!(
        &identity.schema_name[..identity.schema_name_len as usize],
        b"tentaforge-onnx-graph"
    );
    let (inputs, outputs) = conformance::onnx_conformance_ports();
    let load = conformance::onnx_conformance_load(&inputs, &outputs, 2, 4);
    assert_eq!(load.source_artifact_length, 2400);
    assert_eq!(
        hex(&load.signature_hash.digest),
        "07489305403276bc7c016956d4b8c3bacc3d82041db58350ebe896f0ab0a6bae"
    );
    assert_eq!(
        hex(&load.snapshot_hash.digest),
        "2a99ca2ccba53e4c8a0c8892c222ba346b495dc19d23b728448a80ee33e67dbb"
    );
}

/// **The `onnx-graph` cap head of S2-C20** (contract 8.3; oracle `cap_head`): one Relu-6
/// operation, 64 values `f32[1]`, 32 + 32 static ports, node `k` = Relu(value `k`) → value
/// `32 + k`, and two attribute records whose `ints` fields carry the bulk; the last field is
/// `tail` long. No weights, no state, every class static. Built here, never stored.
#[cfg(feature = "fixture")]
fn onnx_cap_head(tail: usize) -> Vec<u8> {
    use tenta_core_types::{ContentHash, SchemaId};
    use tenta_execution_artifact::{
        ExecutionManifest, ONNX_GRAPH_PASSES, OnnxGraphClass, OnnxGraphDimension, OnnxGraphField,
        OnnxGraphHead, OnnxGraphNode, OnnxGraphOperation, OnnxGraphPortRow, OnnxGraphRecord,
        OnnxGraphValue, ProfileDescriptor, onnx_graph_body_hash, onnx_graph_signature,
        onnx_graph_source_hash,
    };
    let profile = ProfileDescriptor {
        name: conformance::ONNX_GRAPH_PROFILE_NAME.to_owned(),
        version: conformance::ONNX_GRAPH_PROFILE_VERSION,
        body_hash: onnx_graph_body_hash().expect("the grammar hash"),
        schema_ref: conformance::onnx_graph_profile()
            .schema_ref
            .to_hash()
            .expect("the schema table hash"),
    };
    let mut bound = [0_u64; 8];
    bound[0] = 1;
    let row = OnnxGraphPortRow {
        role: crate::plugin::graph::GRAPH_ROLE_DATA,
        pair: 0,
        dtype: crate::plugin::graph::GRAPH_DTYPE_F32,
        rank: 1,
        min: bound,
        max: bound,
        symbol: [0; 8],
        value_dependent: 0,
    };
    let signature = onnx_graph_signature(&[row; 32], &[row; 32]).expect("the signature");
    let source_sha256: [u8; 32] = sha2::Sha256::digest(b"s3 synthetic source cap").into();
    let manifest = ExecutionManifest {
        profile: profile.clone(),
        model_snapshot_hash: onnx_graph_source_hash(source_sha256).expect("the source hash"),
        binding_schema_id: "onnx-graph-weights".to_owned(),
        binding_schema_version: 1,
        binding_schema_hash: signature.clone(),
        schedule_class: 0,
        schedule_hash: ContentHash::new(
            SchemaId::new("tentaforge-execution-schedule", 1).expect("a schema"),
            [0; 32],
        ),
        spans: Vec::new(),
        tensors: Vec::new(),
        sections: Vec::new(),
        regions: Vec::new(),
    }
    .with_derived_hashes()
    .expect("derived hashes")
    .encode()
    .expect("the empty weights manifest");
    let mut relu_schema = [0_u8; 32];
    for (slot, pair) in relu_schema.iter_mut().zip(
        b"30cbc2c9bff0c2e1a8ec303a2248efe165c0515cdc860f084e77308e747ec812"
            .as_chunks::<2>()
            .0
            .iter(),
    ) {
        let text = std::str::from_utf8(pair).expect("hex");
        *slot = u8::from_str_radix(text, 16).expect("hex");
    }
    let mut first = Vec::with_capacity(64);
    for k in 0..64_i64 {
        first.push(OnnxGraphField::Ints(vec![k; 65_536]));
    }
    let mut second = Vec::with_capacity(64);
    for k in 0..63_i64 {
        second.push(OnnxGraphField::Ints(vec![k + 64; 65_536]));
    }
    second.push(OnnxGraphField::Ints(vec![127; tail]));
    OnnxGraphHead {
        variant: 0,
        signature,
        source_sha256,
        source_length: 1,
        operations: vec![OnnxGraphOperation {
            namespace: "onnx".to_owned(),
            name: "Relu".to_owned(),
            version: 6,
            schema: relu_schema,
        }],
        records: vec![
            OnnxGraphRecord {
                operation: 0,
                fields: first,
            },
            OnnxGraphRecord {
                operation: 0,
                fields: second,
            },
        ],
        expressions: Vec::new(),
        values: vec![
            OnnxGraphValue {
                dtype: crate::plugin::graph::GRAPH_DTYPE_F32,
                dimensions: vec![OnnxGraphDimension::Static(1)],
            };
            64
        ],
        input_count: 32,
        weight_count: 0,
        nodes: (0..32_u32)
            .map(|k| OnnxGraphNode {
                operation: 0,
                record: u32::from(k != 0),
                operands: vec![k],
                results: vec![32 + k],
            })
            .collect(),
        inputs: vec![row; 32],
        outputs: (0..32).map(|k| (row, 32 + k)).collect(),
        state: Vec::new(),
        classes: vec![OnnxGraphClass::Exact; 32],
        manifest,
        bindings: Vec::new(),
        schema_table: profile.schema_ref.clone(),
        passes: ONNX_GRAPH_PASSES.to_vec(),
        specialisation: Vec::new(),
    }
    .encode()
}

/// The cap head's 32 + 32 port rows, as the host spells them.
fn onnx_cap_ports() -> Vec<GraphPortRepr> {
    let mut port = data_port(&[(1, 1, 0)]);
    port.role = crate::plugin::graph::GRAPH_ROLE_DATA;
    vec![port; 32]
}

/// A load of `head` under the `onnx-graph` v1 profile over the cap head's ports.
fn onnx_cap_load<'a>(head: &[u8], ports: &'a [GraphPortRepr]) -> GraphLoad<'a> {
    let source_artifact_hash = crate::plugin::repr::ContentHashRepr {
        digest: sha2::Sha256::digest(head).into(),
        ..conformance::onnx_conformance_head_hash()
    };
    let source_artifact_length = head.len() as u64;
    let profile = conformance::onnx_graph_profile();
    let signature_hash = graph_signature_hash(ports, ports);
    let snapshot_hash = crate::plugin::graph::graph_snapshot_hash(
        &source_artifact_hash,
        source_artifact_length,
        &profile,
        &signature_hash,
    );
    GraphLoad {
        source_artifact_hash,
        source_artifact_length,
        profile,
        signature_hash,
        snapshot_hash,
        seats: 1,
        max_requests: 1,
        weights_on_card_kind: crate::plugin::repr::WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        inputs: ports,
        outputs: ports,
    }
}

/// **S2-C20, second half (control C12)**: the cap head — grammar-valid, exactly 67,100,032 bytes —
/// is loaded through the host in both hosting modes against the fixture, which parses it with the
/// leaf codec and answers `OK`; it then seals with no weights and is released. A head one 8-byte
/// step past the cap is refused before any plugin call in both modes: through a worker its
/// `BeginGraphLoad` frame would pass the transport cap, and in process the host applies the same
/// frame-derived bound (`graph_artifact_bound`).
///
/// Mutation: drop the fixture's `onnx-graph` branch, or narrow the host's artifact bound below the
/// cap: the cap head is not answered `OK`. Raise either bound: the long head reaches the fixture.
#[cfg(feature = "fixture")]
#[test]
fn the_cap_head_loads_in_both_modes_and_one_step_past_it_is_refused() {
    let _lock = fixture::behaviour_lock();
    fixture::configure(Behaviour::conforming());
    let world = ConformanceWorld::fixed();
    let head = onnx_cap_head(62_511);
    assert_eq!(head.len(), 67_100_032);
    assert_eq!(
        hex(&sha2::Sha256::digest(&head)),
        "9c635d8c46f73110f8681e039d1aacb3750029de3fe6e3fb7e8e574157566f59"
    );
    let long = onnx_cap_head(62_512);
    assert_eq!(long.len(), 67_100_040);
    // What the fixture's in-process refusal of the long head rests on: the codec admits the cap
    // head and refuses the one past it.
    let profile = conformance::onnx_graph_profile();
    let descriptor = tenta_execution_artifact::ProfileDescriptor {
        name: conformance::ONNX_GRAPH_PROFILE_NAME.to_owned(),
        version: conformance::ONNX_GRAPH_PROFILE_VERSION,
        body_hash: profile.body_hash.to_hash().expect("the grammar hash"),
        schema_ref: profile.schema_ref.to_hash().expect("the schema table hash"),
    };
    let limits = tenta_execution_artifact::OnnxGraphParseLimits::FIXED;
    assert!(tenta_execution_artifact::decode_onnx_graph_head(&head, &descriptor, &limits).is_ok());
    assert!(tenta_execution_artifact::decode_onnx_graph_head(&long, &descriptor, &limits).is_err());
    let ports = onnx_cap_ports();
    let load = onnx_cap_load(&head, &ports);
    let long_load = onnx_cap_load(&long, &ports);
    let check = |adapter: &mut dyn WorkerTransport| -> PluginResult<()> {
        let backend = adapter.create(world.create_info(1))?;
        let device = adapter.open_device(backend, world.physical_device, world.security)?;
        let context = model_context(&world, device);
        let answer =
            adapter.begin_graph_load(device, &context, &head, load.source_artifact_hash, &load)?;
        assert_eq!(answer.arena_bytes_per_seat, 4096);
        let model = adapter.seal_model(answer.load, answer.workspace, &context)?;
        adapter.release_workspace(answer.workspace, &context)?;
        adapter.release_model(model, &context)?;
        let refused = adapter.begin_graph_load(
            device,
            &context,
            &long,
            long_load.source_artifact_hash,
            &long_load,
        );
        assert!(!adapter.terminally_fenced());
        refused.map(|_| ())
    };
    let mut adapter =
        InProcessAdapter::new(fixture::conforming_tables(), 1).expect("tables are admitted");
    assert!(
        matches!(
            check(&mut adapter),
            Err(PluginRefusal::MalformedBuffer {
                function: GroupFunction::BeginGraphLoad,
            })
        ),
        "in process, the host applies the worker's frame bound and refuses before any call"
    );
    // The bound is exactly the head cap at 32 + 32 ports.
    assert_eq!(crate::plugin::graph::graph_artifact_bound(64), 67_100_032);
    #[cfg(unix)]
    {
        let (core_stream, worker_thread) = spawn_worker(1, || {
            InProcessAdapter::new(fixture::conforming_tables(), 1).expect("tables are admitted")
        });
        let mut client = BridgeClient::new(core_stream, 1);
        assert!(
            matches!(
                check(&mut client),
                Err(PluginRefusal::BridgeProtocol {
                    defect: crate::plugin::error::BridgeDefect::LengthPastFrame,
                })
            ),
            "through a worker, the long head's frame is refused before it is sent"
        );
        client.shutdown().expect("worker shutdown");
        worker_thread.finish(ExpectedExit::CleanShutdown, "worker served the cap head");
    }
}

/// Joins a file's `//` comment lines between `from` and `to` into one sentence-searchable text.
fn comment_text(source: &str, from: &str, to: &str) -> String {
    let start = source.find(from).expect("the comment's first words");
    let end = start + source[start..].find(to).expect("the comment's end");
    source[start..end]
        .lines()
        .map(|line| line.trim().trim_start_matches("//").trim())
        .collect::<Vec<_>>()
        .join(" ")
}

/// **Control C18**: the graph-load signatures name the artifact `artifact_bytes`, and the bridge's
/// opcode comment says what `BeginGraphLoad` carries, so reverting either fails here. The decoder
/// words keep `manifest_bytes`, because a decoder's artifact is its manifest.
///
/// Mutation: rename any graph-load parameter back, or restore the old comment: its row fails.
#[test]
fn the_graph_load_words_name_the_artifact() {
    let signature = |source: &str| -> Vec<String> {
        source
            .match_indices("fn begin_graph_load(")
            .map(|(at, _)| {
                let rest = &source[at..];
                rest[..rest.find(") ->").expect("a signature end")].to_owned()
            })
            .collect()
    };
    for (name, source, count) in [
        ("hosting.rs", include_str!("hosting.rs"), 2),
        ("bridge.rs", include_str!("bridge.rs"), 1),
    ] {
        let found = signature(source);
        assert_eq!(found.len(), count, "{name}");
        for text in found {
            assert!(text.contains("artifact_bytes: &[u8]"), "{name}: {text}");
            assert!(!text.contains("manifest_bytes"), "{name}: {text}");
        }
    }
    let hosting = include_str!("hosting.rs");
    let body_start = hosting
        .match_indices("fn begin_graph_load(")
        .nth(1)
        .map(|(at, _)| at)
        .expect("the in-process arm");
    let body =
        &hosting[body_start..body_start + hosting[body_start..].find("\n    }\n").expect("end")];
    assert!(body.contains("ArtifactRepr::of(artifact_hash, artifact_bytes)"));
    assert!(!body.contains("manifest_bytes"));
    let bridge = include_str!("bridge.rs");
    let comment = comment_text(
        bridge,
        "// The ADR-0045 graph words.",
        "BeginGraphLoad = 74",
    );
    assert!(
        comment.contains(
            "`BeginGraphLoad` carries the load with its ports inline and the artifact's bytes \
             (for `onnx-graph` v1, the head); the arena's chunks travel through \
             `WriteModelChunk`."
        ),
        "{comment}"
    );
    assert!(
        comment.contains("`RunGraph` carries every input's bytes"),
        "{comment}"
    );
    // The decoder word keeps its manifest.
    assert!(hosting.contains("fn begin_model_load(\n        &mut self,\n        device: DeviceHandle,\n        context: &ModelLoadContextRepr,\n        manifest_bytes: &[u8],"));
}

/// Begins the fixture graph on a fresh backend of `adapter` (two seats) and asks its plan: the two activation roles
/// preferred in `FP16` with the storage word `1` (ADR-0050 amendment of 2026-12-02). Answers the begin's arena and the
/// plan's word.
fn plan_a_half_fixture_graph(
    adapter: &mut dyn WorkerTransport,
    world: &ConformanceWorld,
) -> (u64, PluginResult<u64>) {
    use crate::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let backend = adapter
        .create(world.create_info(1))
        .expect("backend created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("device opened");
    let context = model_context(world, device);
    let (inputs, outputs) = fixture::canonical_fixture_graph_ports();
    let load = fixture::canonical_fixture_graph_load(&inputs, &outputs, 2, 4);
    let manifest = fixture::canonical_fixture_manifest();
    let begun = adapter
        .begin_graph_load(
            device,
            &context,
            &manifest,
            fixture::canonical_fixture_hash(&manifest),
            &load,
        )
        .expect("the graph load began");
    let plan = [role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION].map(|which| {
        Role::request(
            which,
            Role::PREFERRED,
            tenta_core_types::encoding_code::PLAN_FP16,
            [0, 1, 0, 0],
        )
    });
    let mut answer = [Role::UNWRITTEN; 2];
    let planned = adapter.set_precision_plan(begun.load, &context, &plan, &mut answer);
    (begun.arena_bytes_per_seat, planned)
}

/// **A graph's plan answers the arena a seat takes under it** (ABI 69, ADR-0013 amendment of 2026-12-02 on the graph arena
/// after the plan), in both hosting modes: a backend that stores `f32` answers the begin's arena, one that stores the
/// half-stored word answers its smaller arena, and an answer that names no arena for a graph load fences.
///
/// **Mutation.** Let either host drop the arena's admission, let the bridge lose the arena on the wire, or let the fixture
/// answer the begin's arena under a half storage: a row below fails.
#[test]
fn a_graph_plan_answers_its_arena_and_an_unanswered_arena_fences_in_both_modes() {
    let _lock = fixture::behaviour_lock();
    let world = ConformanceWorld::fixed();
    let unanswered = Behaviour {
        graph_plan_arena_unanswered: true,
        ..Behaviour::conforming()
    };
    let half = Behaviour {
        graph_stores_half: true,
        ..Behaviour::conforming()
    };
    let wide = fixture::FIXTURE_HALF_STORING_GRAPH_ARENA_BYTES;
    for (behaviour, begin, want) in [
        (Behaviour::conforming(), 4096, Some(4096)),
        (half, wide, Some(wide / 2)),
        (unanswered, 4096, None),
    ] {
        fixture::configure(behaviour);
        let mut adapter =
            InProcessAdapter::new(fixture::conforming_tables(), 1).expect("tables are admitted");
        let (begun, planned) = plan_a_half_fixture_graph(&mut adapter, &world);
        assert_eq!(begun, begin, "the begin answers the f32 arena");
        match want {
            Some(arena) => assert_eq!(planned, Ok(arena), "in process"),
            None => {
                assert_eq!(
                    planned,
                    Err(PluginRefusal::MalformedBuffer {
                        function: GroupFunction::SetPrecisionPlan
                    }),
                    "in process"
                );
                assert!(adapter.terminally_fenced(), "no fence in process");
            }
        }

        #[cfg(unix)]
        {
            fixture::configure(behaviour);
            let (core_stream, worker_thread) = spawn_worker(1, || {
                InProcessAdapter::new(fixture::conforming_tables(), 1).expect("tables are admitted")
            });
            let mut client = BridgeClient::new(core_stream, 1);
            let (begun, planned) = plan_a_half_fixture_graph(&mut client, &world);
            assert_eq!(begun, begin);
            match want {
                Some(arena) => {
                    assert_eq!(planned, Ok(arena), "through a worker");
                    client.shutdown().expect("worker shutdown");
                    worker_thread.finish(ExpectedExit::CleanShutdown, "the plan's arena crossed");
                }
                None => {
                    assert!(planned.is_err(), "answered through a worker");
                    fixture::configure(Behaviour::conforming());
                    drop(client);
                    worker_thread.finish(
                        ExpectedExit::Quarantined(PluginRefusal::MalformedBuffer {
                            function: GroupFunction::SetPrecisionPlan,
                        }),
                        "an unanswered arena",
                    );
                }
            }
        }
    }
    fixture::configure(Behaviour::conforming());
}

/// **The arena's admission** (ABI 69): a graph load's is non-zero and fits its seats, any other load's is zero.
///
/// **Mutation.** Admit a zero graph arena, an overflowing one, or a decoder's non-zero one: a row below fails.
#[test]
fn a_planned_arena_is_admitted_by_the_load_kind() {
    use crate::plugin::graph::admit_planned_arena;
    let function = GroupFunction::SetPrecisionPlan;
    assert_eq!(admit_planned_arena(2048, Some(4), function), Ok(()));
    assert_eq!(admit_planned_arena(0, None, function), Ok(()));
    let refused = Err(PluginRefusal::MalformedBuffer { function });
    assert_eq!(admit_planned_arena(0, Some(4), function), refused);
    assert_eq!(
        admit_planned_arena(u64::MAX / 2, Some(4), function),
        refused
    );
    assert_eq!(admit_planned_arena(4096, None, function), refused);
}
