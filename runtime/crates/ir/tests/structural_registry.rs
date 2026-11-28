// =============================================================================
// File: structural_registry.rs
// Description: The eight entries version 7 of the `onnx-graph` profile adds (ADR-0045 amendment of 2026-11-01, structural
//              operators) register after versions 1 to 6, each with its CPU rule and a rule for each GPU backend that runs it
//              (NVIDIA, AMD and Apple), the AMD claim since its profile v7 programs (TF-P02-082).
// Example: cargo test -p tenta-ir --test structural_registry
// =============================================================================

use tenta_ir::onnx_registry::{
    AMD_BACKEND_ID, APPLE_GPU_BACKEND_ID, CPU_BACKEND_ID, NVIDIA_BACKEND_ID, onnx_operation_id,
    register_onnx_entries,
};
use tenta_ir::onnx_schema::added_in;
use tenta_ir::{IrRegistry, RealizationTarget};
use tenta_quant::BackendId;

/// **Version 7 carries the claims that were made**: CPU, NVIDIA, Apple and AMD (each checked against the CPU oracle on
/// its hardware). **Mutation caught:** the AMD claim dropped from an entry its programs run; a claim for a backend that
/// has none.
#[test]
fn the_version_seven_entries_register_with_the_claims_made() {
    let mut registry = IrRegistry::with_standard_formats().expect("registry");
    register_onnx_entries(&mut registry).expect("the table");
    assert_eq!(
        added_in(7).count(),
        10,
        "the eight structural entries and the two picks"
    );
    for entry in added_in(7) {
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
        let backends = [
            CPU_BACKEND_ID,
            NVIDIA_BACKEND_ID,
            AMD_BACKEND_ID,
            APPLE_GPU_BACKEND_ID,
        ];
        for backend in backends.iter().copied() {
            assert!(has(backend), "{} {backend}", entry.op_type);
        }
    }
}
