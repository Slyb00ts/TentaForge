// =============================================================================
// File: s6_gpu_registry.rs
// Description: Control C1 of the TF-P02-080 S6 packet: the nine executable ONNX entries resolve
//              with `NativeRegion(amd-gfx1201)` and `NativeRegion(apple-gpu)`, their realization
//              rule hashes equal the S6-A goldens (written from the packet's text by
//              `tools/s6a_realizations.py`), Constant has no GPU realization, and the texts name
//              the packet's numerical class per entry and backend.
// Example: cargo test -p tenta-ir --test s6_gpu_registry
// =============================================================================

use tenta_ir::onnx_registry::{
    AMD_BACKEND_ID, APPLE_GPU_BACKEND_ID, CPU_BACKEND_ID, ONNX_GPU_REALIZATIONS,
    gpu_realization_text, onnx_operation_id, register_onnx_entries,
};
use tenta_ir::onnx_schema::ONNX_SCHEMA_TABLE;
use tenta_ir::{IrRegistry, RealizationTarget};
use tenta_quant::BackendId;

/// `realization <backend> <entry>/<since> <schema>/1 class=<class> sha256=<digest>` lines of the
/// S6-A golden `s6a-realizations.txt`.
const GOLDEN: [(&str, &str, &str, &str); 18] = [
    (
        "amd-gfx1201",
        "add/7",
        "exact",
        "a750a81d4ef9c688ca038e798d65872469e0d7d9bb8fdf8912c06f26af31f469",
    ),
    (
        "amd-gfx1201",
        "conv/11",
        "dot-bound",
        "94a977e1f160709a8454b9f03edb5e3822a986dca6a9983ed0e37a70b3c7b4e6",
    ),
    (
        "amd-gfx1201",
        "identity/1",
        "exact",
        "24b8f56a85992e538c40cbc61fc6b098e1458ed548ee72ef1df681df821b27f1",
    ),
    (
        "amd-gfx1201",
        "maxpool/11",
        "exact",
        "08f04a4426519e19050ddfb9a5cb4f43d1bdfc108fec8112521edebfa0905026",
    ),
    (
        "amd-gfx1201",
        "relu/6",
        "exact",
        "ce767a32da7d28e8260065687ecc5fe9bb7da6bd74959b938204cc7a6a27963f",
    ),
    (
        "amd-gfx1201",
        "reshape/5",
        "exact",
        "995292db8ceabfd3828009f961d8909a5d336da461b066917e6b08c35bae544e",
    ),
    (
        "amd-gfx1201",
        "resize/11",
        "exact",
        "c16eeba7d4661724dbf7aeb35a6eebe50c242b9771f04252fbd23834ccc8917e",
    ),
    (
        "amd-gfx1201",
        "sigmoid/6",
        "ulp4-or-flush",
        "084f7f05f9ef5924538b1842c50b238581da072674837ec81bd1d5a0239f8279",
    ),
    (
        "amd-gfx1201",
        "transpose/1",
        "exact",
        "b0ac44e5c4f0d2e8b91af8e881efc524b2a1c265c673f662910d5a448b144820",
    ),
    (
        "apple-gpu",
        "add/7",
        "exact-or-flush",
        "2f0fa8fba5cf91b2a94a2b0e6efc9ee7735e35b044d50c03d4fb7e45fdfa92ca",
    ),
    (
        "apple-gpu",
        "conv/11",
        "dot-bound-flush",
        "8ac27c96f1f1c431af4d69596fe6beb66ec323e2caa66cdecae22ff111361af6",
    ),
    (
        "apple-gpu",
        "identity/1",
        "exact",
        "6660cd0b8a31a3d9e66483b59490a5238bcf035cfaf41bba597cd2ed40cab058",
    ),
    (
        "apple-gpu",
        "maxpool/11",
        "exact-or-flush",
        "8b28e283a6c12f5048ffe00fd596bf175d93ed8c42730a475ed8b09dc59e1c84",
    ),
    (
        "apple-gpu",
        "relu/6",
        "exact-or-flush",
        "e2c70aeb4ab95f625a558b58e1d95066bfa006dbbe7687eb8d367f7410f2ad17",
    ),
    (
        "apple-gpu",
        "reshape/5",
        "exact",
        "5e5400368df5ad2e6197cb942a52905c324c08729ebd3f5e6b81f8727becf033",
    ),
    (
        "apple-gpu",
        "resize/11",
        "exact",
        "7098b85f6272d4eb373a1fbdb72696ef2f71d3fb2c91f354a47512c7d7771b23",
    ),
    (
        "apple-gpu",
        "sigmoid/6",
        "ulp4-or-flush",
        "e65b0aa0728b025e4a77a73ca974b1295d729467674ccaf5b7757317da21d648",
    ),
    (
        "apple-gpu",
        "transpose/1",
        "exact",
        "937305ae165a38a2704cabae0bbd86bf817b418c275029f1e8d351e8e2f618bb",
    ),
];

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn c1_the_nine_entries_resolve_on_both_gpus_with_the_golden_rules() {
    let mut registry = IrRegistry::with_standard_formats().expect("registry");
    let ids = register_onnx_entries(&mut registry).expect("registered");
    let mut found = 0;
    for (backend, entry, class, digest) in GOLDEN {
        let gpu = BackendId::new(backend).expect("backend id");
        let id = ids
            .iter()
            .find(|id| format!("{}/{}", id.name().as_str(), id.version().get()) == entry)
            .expect("registered entry");
        let semantics = registry.resolve_operation(id).expect("resolves");
        let rules: Vec<_> = semantics
            .realizations()
            .iter()
            .filter(|r| r.target == RealizationTarget::NativeRegion(gpu.clone()))
            .collect();
        assert_eq!(rules.len(), 1, "{backend} {entry}");
        assert_eq!(hex(rules[0].rule.digest()), digest, "{backend} {entry}");
        assert!(semantics.has_realization_for(&gpu), "{backend} {entry}");
        // The text the hash covers names the class the golden expects.
        let schema = ONNX_SCHEMA_TABLE
            .iter()
            .find(|e| format!("{}/{}", e.op_type.to_ascii_lowercase(), e.since) == entry)
            .expect("schema entry");
        let realization = ONNX_GPU_REALIZATIONS
            .iter()
            .find(|g| g.backend == backend)
            .expect("gpu row");
        let text = gpu_realization_text(schema, realization, class);
        assert!(text.contains(&format!("\nclass {class}\n")), "{text}");
        assert!(text.ends_with("\ndtypes fp32\n"), "{text}");
        found += 1;
    }
    assert_eq!(found, 18);
}

/// Constant keeps only its portable rule (B3 removes it): no GPU claims it, so a head that still
/// carries one is refused by the shared admission (`NotExecutable`), never realized natively.
#[test]
fn c1_constant_has_no_gpu_realization_and_the_cpu_keeps_its_own() {
    let mut registry = IrRegistry::with_standard_formats().expect("registry");
    register_onnx_entries(&mut registry).expect("registered");
    let constant = ONNX_SCHEMA_TABLE
        .iter()
        .find(|e| e.op_type == "Constant")
        .expect("constant");
    let semantics = registry
        .resolve_operation(&onnx_operation_id(constant).expect("id"))
        .expect("resolves");
    for backend in [
        AMD_BACKEND_ID,
        APPLE_GPU_BACKEND_ID,
        CPU_BACKEND_ID,
        tenta_ir::onnx_registry::NVIDIA_BACKEND_ID,
    ] {
        let id = BackendId::new(backend).expect("id");
        assert!(
            !semantics
                .realizations()
                .iter()
                .any(|r| r.target == RealizationTarget::NativeRegion(id.clone())),
            "{backend}"
        );
    }
    // Every other entry keeps exactly one CPU rule beside its three GPU rules (AMD, Apple, NVIDIA); the two pick operations (ArgMax, ReduceMax)
    // have the CPU's and three GPU rules too, as every other entry does.
    for entry in ONNX_SCHEMA_TABLE.iter().filter(|e| e.op_type != "Constant") {
        let semantics = registry
            .resolve_operation(&onnx_operation_id(entry).expect("id"))
            .expect("resolves");
        let natives = semantics
            .realizations()
            .iter()
            .filter(|r| matches!(r.target, RealizationTarget::NativeRegion(_)))
            .count();
        let expected = 4;
        assert_eq!(natives, expected, "{}", entry.op_type);
    }
}
