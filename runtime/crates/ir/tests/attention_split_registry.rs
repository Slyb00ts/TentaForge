// =============================================================================
// File: attention_split_registry.rs
// Description: The entries versions 4 and 5 of the `onnx-graph` profile add (ADR-0045 amendments of 2026-11-01) register
//              after versions 1 to 3: each with its CPU rule, a rule for each GPU backend that runs it (NVIDIA, AMD
//              and Apple).
// Example: cargo test -p tenta-ir --test attention_split_registry
// =============================================================================

use tenta_ir::onnx_registry::{
    AMD_BACKEND_ID, APPLE_GPU_BACKEND_ID, CPU_BACKEND_ID, NVIDIA_BACKEND_ID, onnx_operation_id,
    register_onnx_entries,
};
use tenta_ir::onnx_schema::added_in;
use tenta_ir::{IrRegistry, RealizationTarget};
use tenta_quant::BackendId;

/// **Versions 4 and 5 carry the claims that were made**: CPU, NVIDIA and AMD (each checked against the CPU
/// oracle on its card; version 5 is expanded by the shared compile into entries of versions 1, 2 and 4).
/// **Mutation caught:** a claim for a backend that has no program; a claim dropped for one that has.
#[test]
fn the_version_four_and_five_entries_register_with_the_claims_made() {
    let mut registry = IrRegistry::with_standard_formats().expect("registry");
    register_onnx_entries(&mut registry).expect("the table");
    for entry in added_in(4).chain(added_in(5)) {
        let semantics = registry
            .resolve_operation(&onnx_operation_id(entry).expect("id"))
            .expect("resolves");
        let found: Vec<String> = semantics
            .realizations()
            .iter()
            .filter_map(|r| match &r.target {
                RealizationTarget::NativeRegion(backend) => Some(format!("{backend:?}")),
                _ => None,
            })
            .collect();
        let has = |backend: &str| {
            found
                .iter()
                .any(|t| t == &format!("{:?}", BackendId::new(backend).expect("id")))
        };
        assert_eq!(found.len(), 4, "{}: {found:?}", entry.op_type);
        assert!(has(CPU_BACKEND_ID), "{}", entry.op_type);
        assert!(has(NVIDIA_BACKEND_ID), "{}", entry.op_type);
        assert!(has(AMD_BACKEND_ID), "{}", entry.op_type);
        assert!(has(APPLE_GPU_BACKEND_ID), "{}", entry.op_type);
    }
}
