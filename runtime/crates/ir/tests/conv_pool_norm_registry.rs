// =============================================================================
// File: conv_pool_norm_registry.rs
// Description: The four entries version 3 of the `onnx-graph` profile adds (ADR-0045 amendment of 2026-11-01) register
//              after versions 1 and 2: each with its CPU rule, a rule for each GPU backend that runs it (NVIDIA and
//              AMD) and none for Apple, which runs none yet.
// Example: cargo test -p tenta-ir --test conv_pool_norm_registry
// =============================================================================

use tenta_ir::onnx_registry::{
    AMD_BACKEND_ID, APPLE_GPU_BACKEND_ID, CPU_BACKEND_ID, NVIDIA_BACKEND_ID, onnx_operation_id,
    register_onnx_entries,
};
use tenta_ir::onnx_schema::added_in;
use tenta_ir::{IrRegistry, RealizationTarget};
use tenta_quant::BackendId;

/// **Version 3's entries carry the claims that were made**: CPU, NVIDIA and AMD (each checked bit for bit against the
/// CPU oracle on its card), and Apple (`exact-or-flush`).
/// **Mutation caught:** a claim for a backend that has no program; a claim dropped for one that has.
#[test]
fn the_version_three_entries_register_with_the_claims_made() {
    let mut registry = IrRegistry::with_standard_formats().expect("registry");
    register_onnx_entries(&mut registry).expect("the table");
    for entry in added_in(3) {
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
