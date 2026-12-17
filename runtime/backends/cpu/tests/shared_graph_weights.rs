// =============================================================================
// File: shared_graph_weights.rs
// Description: ABI 39 group 37 on the CPU plugin: three loads of the `onnx-graph` conformance head, one sharing the span of another, run to the same bits; a load that wrote is refused; the first holder is released first and the second still runs; and the page charge of the span is refunded once, with its last holder, in either order.
// Example: cargo test -p tenta-backend-cpu --test shared_graph_weights
// =============================================================================

use tenta_backend_cpu::{CpuWorld, host, hosting};
use tenta_device::plugin::conformance::{
    CheckOutcome, onnx_conformance_chunk_hash, onnx_conformance_head, onnx_conformance_head_hash,
    onnx_conformance_load, onnx_conformance_ports, onnx_conformance_weight,
    shared_graph_weights_check,
};
use tenta_device::plugin::hosting::WorkerTransport;
use tenta_device::plugin::repr::{DeviceHandle, ModelLoadContextRepr, SourceOperationContext};

struct Open {
    adapter: Box<dyn WorkerTransport>,
    device: DeviceHandle,
    context: ModelLoadContextRepr,
    expected: u128,
}

fn open() -> Open {
    host::reset();
    let mut adapter: Box<dyn WorkerTransport> =
        Box::new(hosting::in_process_adapter(1).expect("the CPU plugin hosts"));
    let world = CpuWorld::fixed();
    let generation = u32::try_from(adapter.generation()).unwrap_or(1);
    let backend = adapter
        .create(world.create_info(generation))
        .expect("created");
    let device = adapter
        .open_device(backend, world.physical_device, world.security)
        .expect("opened");
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: world.security,
        device_incarnation: device.generation(),
        source_operation: SourceOperationContext {
            struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
            revision: 1,
            reserved: 0,
            endpoint_id: 1,
            parent_incarnation: 1,
            row_id: 1,
            row_incarnation: 1,
            transport_incarnation: 1,
            operation_nonce: 1,
        },
    };
    Open {
        adapter,
        device,
        context,
        expected: world.expected_predicates(),
    }
}

/// **The rules of group 37 on the CPU plugin**: the shared conformance check, declared and undeclared.
#[test]
fn the_shared_weights_rules_hold_on_the_cpu_plugin() {
    let _lock = host::plugin_lock();
    let mut open = open();
    let outcome = shared_graph_weights_check(
        open.adapter.as_mut(),
        open.device,
        &open.context,
        open.expected,
    );
    assert_eq!(outcome, CheckOutcome::Held);
    assert!(!open.adapter.terminally_fenced());
    host::reset();
}

/// **The span is charged once and refunded with its last holder, whichever goes first**: the graph budget the plugin
/// reports free after a sharing load is what it reported after the first load alone plus the sharing load's arenas,
/// and after both are released it is what it was before either.
#[test]
fn the_span_is_charged_once_and_refunded_with_its_last_holder() {
    let _lock = host::plugin_lock();
    for first_goes_first in [true, false] {
        let mut open = open();
        let context = open.context;
        let (inputs, outputs) = onnx_conformance_ports();
        let load = onnx_conformance_load(&inputs, &outputs, 2, 4);
        let free = |_: &Open| tenta_backend_cpu::graph::budget_free();
        let before = free(&open);
        let begin = |open: &mut Open| {
            open.adapter
                .begin_graph_load(
                    open.device,
                    &context,
                    onnx_conformance_head(),
                    onnx_conformance_head_hash(),
                    &load,
                )
                .expect("began")
        };
        let a = begin(&mut open);
        open.adapter
            .write_model_chunk(
                a.load,
                &context,
                0,
                0,
                onnx_conformance_weight(),
                onnx_conformance_chunk_hash(),
            )
            .expect("written");
        let model_a = open
            .adapter
            .seal_model(a.load, a.workspace, &context)
            .expect("sealed");
        let alone = free(&open);
        let b = begin(&mut open);
        open.adapter
            .share_graph_weights(b.load, model_a, &context)
            .expect("shared");
        let model_b = open
            .adapter
            .seal_model(b.load, b.workspace, &context)
            .expect("sealed");
        let both = free(&open);
        // The sharing load costs its arenas only: less than the first load cost altogether.
        assert!(alone - both < before - alone, "the span is charged once");
        let (first, second) = if first_goes_first {
            ((a.workspace, model_a), (b.workspace, model_b))
        } else {
            ((b.workspace, model_b), (a.workspace, model_a))
        };
        open.adapter
            .release_workspace(first.0, &context)
            .and_then(|()| open.adapter.release_model(first.1, &context))
            .expect("the first holder released");
        open.adapter
            .release_workspace(second.0, &context)
            .and_then(|()| open.adapter.release_model(second.1, &context))
            .expect("the second holder released");
        assert_eq!(free(&open), before, "everything is refunded");
        host::reset();
    }
}
