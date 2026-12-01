// =============================================================================
// File: concat_mul_slice_registry.rs
// Description: The three entries version 2 of the `onnx-graph` profile adds (ADR-0045 amendment of 2026-11-01) register
//              beside version 1's ten: each with its CPU rule, a rule for each GPU backend that claims it (NVIDIA
//              and AMD) and none for the other, and version 1's registration is untouched.
// Example: cargo test -p tenta-ir --test concat_mul_slice_registry
// =============================================================================

use tenta_ir::onnx_registry::{
    AMD_BACKEND_ID, APPLE_GPU_BACKEND_ID, CPU_BACKEND_ID, NVIDIA_BACKEND_ID, ONNX_GPU_REALIZATIONS,
    ONNX_REALIZATIONS, gpu_realization_text, onnx_operation_id, register_onnx_entries,
};
use tenta_ir::onnx_schema::added_in;
use tenta_ir::{IrRegistry, RealizationTarget};
use tenta_quant::BackendId;

fn targets(registry: &IrRegistry, entry: &tenta_ir::onnx_schema::OnnxSchemaEntry) -> Vec<String> {
    let semantics = registry
        .resolve_operation(&onnx_operation_id(entry).expect("id"))
        .expect("resolves");
    semantics
        .realizations()
        .iter()
        .filter_map(|r| match &r.target {
            RealizationTarget::NativeRegion(backend) => Some(format!("{backend:?}")),
            _ => None,
        })
        .collect()
}

/// **Version 2's entries register and carry the claims that were made**: CPU, NVIDIA, AMD and Apple (each
/// checked against the CPU oracle on its card; Apple's Mul is `exact-or-flush`).
/// **Mutation caught:** a claim for a backend that has no program; a missing CPU rule.
#[test]
fn the_added_entries_register_with_the_claims_made() {
    let mut registry = IrRegistry::with_standard_formats().expect("registry");
    register_onnx_entries(&mut registry).expect("the table");
    for entry in added_in(2) {
        let found = targets(&registry, entry);
        assert_eq!(found.len(), 4, "{}: {found:?}", entry.op_type);
        let has = |backend: &str| {
            found
                .iter()
                .any(|t| t == &format!("{:?}", BackendId::new(backend).expect("id")))
        };
        assert!(has(CPU_BACKEND_ID), "{}", entry.op_type);
        assert!(has(NVIDIA_BACKEND_ID), "{}", entry.op_type);
        assert!(has(AMD_BACKEND_ID), "{}", entry.op_type);
        assert!(has(APPLE_GPU_BACKEND_ID), "{}", entry.op_type);
    }
}

/// **Every added entry has its CPU realization row**, and the GPU claim text names the class.
#[test]
fn the_added_entries_have_rows_and_texts() {
    for entry in added_in(2) {
        assert!(
            ONNX_REALIZATIONS
                .iter()
                .any(|r| r.op_type == entry.op_type && r.since == entry.since),
            "{}",
            entry.op_type
        );
        let nvidia = ONNX_GPU_REALIZATIONS
            .iter()
            .find(|g| g.backend == NVIDIA_BACKEND_ID)
            .expect("nvidia row");
        let text = gpu_realization_text(entry, nvidia, "exact");
        assert!(
            text.contains("\nclass exact\n") && text.ends_with("\ndtypes fp32\n"),
            "{text}"
        );
        assert!(text.starts_with("onnx-nvidia-realization 1\n"), "{text}");
    }
}

/// **The whole table registers in one call**: the fifty-two entries of every profile, the wider Conv-11 and the wider
/// Resize-11.
#[test]
fn the_whole_table_registers_at_once() {
    let mut registry = IrRegistry::with_standard_formats().expect("registry");
    assert_eq!(
        register_onnx_entries(&mut registry)
            .expect("the table")
            .len(),
        54
    );
}
