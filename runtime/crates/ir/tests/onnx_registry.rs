// =============================================================================
// File: onnx_registry.rs
// Description: Control C1 of the TF-P02-080 S3 packet: the ten ONNX entries resolve in the one
//              IrRegistry with the oracle's identities and realization rule hashes.
// Example: cargo test -p tenta-ir --test onnx_registry
// =============================================================================

use tenta_ir::onnx_registry::{
    CPU_BACKEND_ID, ONNX_REALIZATIONS, onnx_operation_id, register_onnx_entries,
    register_onnx_table,
};
use tenta_ir::onnx_schema::{ONNX_SCHEMA_TABLE, OnnxSchemaEntry};
use tenta_ir::{IrRegistry, RealizationTarget};
use tenta_quant::BackendId;

/// `registry` lines of `goldens/s3-goldens.txt`: semantic name, version, schema digest, then the
/// realization rule digests in the order the oracle prints them (core decomposition first) —
/// the portable and CPU rules; the GPU rules S6-A adds after them are `s6_gpu_registry.rs`'s.
const GOLDEN: [(&str, u32, &str, &[&str]); 10] = [
    (
        "add",
        7,
        "963d586b5e7e3ab919e1f81c09a36b8622e84b1914b1a3f0bea132d3d9841a34",
        &["e1f154507dfa56ad47c323870770a3dbe829e5b7ccbd5b3e13e3b839203a8b11"],
    ),
    (
        "constant",
        11,
        "6c4c5f7ab647b8972d655727c2178fc20dd3e8eb5bcb85d043a873362759a4a9",
        &["0a22b272b3e5ad1a6aa6f905fb54944c47ebe7286f6b2f180be90d5ff222ab19"],
    ),
    (
        "conv",
        11,
        "c24b747809641131cb04759e21827d0c60b63682c94575be0857eba7a863dc06",
        &["9fe23ed034ec1cb8e2576b510693cf5ce2bcf695eaf8d9640fa0bdc898b75958"],
    ),
    (
        "identity",
        1,
        "6980767cc6cab42aeb63720bbd49104d0357225c7bc14961fab547aae2520621",
        &[
            "5b4aaeba05f75fd8bce89710d9e803c18639229bd0d63e9138af6517c01dbd3c",
            "7a7ee53e0711ed0f5c9fbc1ae9f2254ae8a6317566d41da800d77f91eb7fb51c",
        ],
    ),
    (
        "maxpool",
        11,
        "394448f5d4bbea9738abb9e54b9f2230aa5e1c994cb2923e3d683836b931aecf",
        &["1b502e8b06d5e40fd674364a37bc984e2fb7111f0c5644488d9e237f667048e4"],
    ),
    (
        "relu",
        6,
        "30cbc2c9bff0c2e1a8ec303a2248efe165c0515cdc860f084e77308e747ec812",
        &["e877fc95d212c25ddb63f83de83a09f88e743578565809a911f5cadb0eaca91b"],
    ),
    (
        "reshape",
        5,
        "ef1a74c9824147e9217a208e9736a71195e70c594cdd47ca0b7d40cd4cca9ca9",
        &["792f299902fc567cad83cf862ff3766742f56e50c9f8cae0e84622d39dd18c18"],
    ),
    (
        "resize",
        11,
        "dd6c89e11d45dc33a6e500dbf652baf461e31a8c966021a41189f91a041d156a",
        &["dd025c1b0f48a4c6184e25b307ed80a46c0f2a0e3f8d3ff6bdb039c508c84b2a"],
    ),
    (
        "sigmoid",
        6,
        "4209791402bf66a8c8101ed2543cd5982fa41a9fb151538f6821a27d9ee29e0b",
        // `sigmoid-6-s3-v2` since S6-A (decision S6-14: `tenta-exp` v1); S3's `-v1` rule was
        // 8770a12436ccc515a32a7b1ea58db6a5fb12164e37e8832482ef30ea449dafa8.
        &["08d292668f9451460abde09de5bd5b8f395d8a66ff0db06fbf177eaeaf94f558"],
    ),
    (
        "transpose",
        1,
        "e4799004535d5bd650de83c4c8741544c4ef00e92f324a329ad0bd8be0d84d9c",
        &["54c647951b0d33d608430cdc6ab56f36a5fadc1aab23ad1dd8465e48ca3ea427"],
    ),
];

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn c1_the_original_entries_resolve_with_the_golden_identities_and_rules() {
    let mut registry = IrRegistry::with_standard_formats().expect("registry");
    let ids = register_onnx_entries(&mut registry).expect("registered");
    assert_eq!(
        ids.len(),
        54,
        "the fifty-two entries, the wider Conv-11 and the wider Resize-11"
    );
    let cpu = BackendId::new(CPU_BACKEND_ID).expect("cpu");
    for ((name, version, schema, rules), id) in GOLDEN.iter().zip(&ids) {
        assert_eq!(id.namespace().as_str(), "onnx");
        assert_eq!(id.name().as_str(), *name);
        assert_eq!(id.version().get(), *version);
        assert_eq!(hex(id.schema_hash().digest()), *schema, "{name}");
        let semantics = registry.resolve_operation(id).expect("resolves");
        let realized: Vec<String> = semantics
            .realizations()
            .iter()
            .filter(|r| {
                r.target == RealizationTarget::CoreDecomposition
                    || r.target == RealizationTarget::NativeRegion(cpu.clone())
            })
            .map(|r| hex(r.rule.digest()))
            .collect();
        assert_eq!(
            realized,
            rules.iter().map(|r| (*r).to_owned()).collect::<Vec<_>>(),
            "{name}"
        );
        let native = semantics
            .realizations()
            .iter()
            .any(|r| r.target == RealizationTarget::NativeRegion(cpu.clone()));
        assert_eq!(native, *name != "constant", "{name}");
        let decomposition = semantics
            .realizations()
            .iter()
            .any(|r| r.target == RealizationTarget::CoreDecomposition);
        assert_eq!(
            decomposition,
            matches!(*name, "constant" | "identity"),
            "{name}"
        );
        assert!(semantics.has_realization_for(&cpu), "{name}");
    }
    // The wider Resize-11 (profile version 8) is the last identity: `(resize, 11)` under its own schema, realized by the
    // CPU and claimed by no GPU backend until one runs the linear mode.
    let wide = ids.last().expect("the wider Resize");
    let narrow = ids
        .iter()
        .find(|id| id.name().as_str() == "resize")
        .expect("the original Resize");
    assert_eq!((wide.name().as_str(), wide.version().get()), ("resize", 11));
    assert_ne!(wide.schema_hash(), narrow.schema_hash());
    assert_eq!(
        hex(wide.schema_hash().digest()),
        "71c4639ae4217fa2a14e6745eba66165aa73025263a5cafe0513b3906984778b"
    );
    let natives = |id| -> Vec<RealizationTarget> {
        registry
            .resolve_operation(id)
            .expect("resolves")
            .realizations()
            .iter()
            .map(|r| r.target.clone())
            .collect()
    };
    // the wider entry is the CPU's and the backends' whose kernel holds the definition's bits: AMD, NVIDIA and the Apple GPU
    let amd = BackendId::new(tenta_ir::onnx_registry::AMD_BACKEND_ID).expect("backend");
    let nvidia = BackendId::new(tenta_ir::onnx_registry::NVIDIA_BACKEND_ID).expect("backend");
    let apple = BackendId::new(tenta_ir::onnx_registry::APPLE_GPU_BACKEND_ID).expect("backend");
    assert_eq!(
        natives(wide),
        [
            RealizationTarget::NativeRegion(amd),
            RealizationTarget::NativeRegion(apple),
            RealizationTarget::NativeRegion(cpu.clone()),
            RealizationTarget::NativeRegion(nvidia)
        ]
    );
    assert_eq!(
        tenta_ir::onnx_registry::RESIZE_LINEAR_GPU_CLASSES,
        [
            (tenta_ir::onnx_registry::AMD_BACKEND_ID, "exact"),
            (tenta_ir::onnx_registry::NVIDIA_BACKEND_ID, "exact"),
            (
                tenta_ir::onnx_registry::APPLE_GPU_BACKEND_ID,
                "exact-or-flush"
            )
        ]
    );
    // the original keeps every backend's claim
    assert_eq!(natives(narrow).len(), 4);
    // Registering twice is idempotent: the same declarations answer the same identities.
    assert_eq!(register_onnx_entries(&mut registry).expect("again"), ids);
}

/// **The two byte copies of the S3 goldens agree with [`GOLDEN`]**: every `registry` line of
/// `crates/reference/tests/fixtures/s3-onnx/s3-goldens.txt` and of its copy in `tenta-schedule`
/// names the same entry, schema digest and portable/CPU rule digests as `GOLDEN`, in order —
/// Sigmoid's CPU rule the `-v2` one of decision S6-14 (`08d29266…`), not S3's `-v1`
/// (`8770a124…`), which no fixture names any more.
#[test]
fn c1_the_s3_golden_fixtures_name_the_same_registry() {
    let manifest = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for copy in [
        "../reference/tests/fixtures/s3-onnx/s3-goldens.txt",
        "../schedule/tests/fixtures/s3-onnx/s3-goldens.txt",
    ] {
        let text = std::fs::read_to_string(manifest.join(copy)).expect(copy);
        let lines: Vec<&str> = text
            .lines()
            .filter(|l| l.starts_with("registry "))
            .collect();
        assert_eq!(lines.len(), GOLDEN.len(), "{copy}");
        for (line, (name, version, schema, rules)) in lines.iter().zip(GOLDEN) {
            let mut words = line.split_whitespace();
            assert_eq!(
                words.nth(1),
                Some(format!("onnx/{name}/{version}").as_str()),
                "{copy}"
            );
            let digests: Vec<&str> = line
                .split_whitespace()
                .filter_map(|w| w.strip_prefix("sha256="))
                .collect();
            assert_eq!(digests.first(), Some(&schema), "{copy} {name}");
            assert_eq!(&digests[1..], rules, "{copy} {name}");
        }
        assert!(
            !text.contains("8770a12436ccc515a32a7b1ea58db6a5fb12164e37e8832482ef30ea449dafa8"),
            "{copy}"
        );
    }
}

#[test]
fn c1_another_backend_has_no_native_realization() {
    let mut registry = IrRegistry::with_standard_formats().expect("registry");
    let ids = register_onnx_entries(&mut registry).expect("registered");
    let other = BackendId::new("other").expect("other");
    for id in &ids {
        let semantics = registry.resolve_operation(id).expect("resolves");
        // `has_realization_for` answers true for any core decomposition (registry.rs), which is
        // why Constant and Identity pass the host check on every backend: B3 removes them.
        let portable = matches!(id.name().as_str(), "constant" | "identity");
        assert_eq!(
            semantics.has_realization_for(&other),
            portable,
            "{}",
            id.name().as_str()
        );
    }
}

#[test]
fn c1_a_lower_case_collision_is_refused_before_anything_is_registered() {
    let mut table: Vec<OnnxSchemaEntry> = ONNX_SCHEMA_TABLE.to_vec();
    let mut twin = table[2];
    assert_eq!(twin.op_type, "Conv");
    twin.op_type = "CONV";
    twin.admitted = "collision-twin";
    table.push(twin);
    let mut realizations = ONNX_REALIZATIONS.to_vec();
    let mut row = realizations[2];
    row.op_type = "CONV";
    realizations.push(row);
    let mut registry = IrRegistry::with_standard_formats().expect("registry");
    assert!(register_onnx_table(&mut registry, &table, &realizations).is_err());
    let conv = onnx_operation_id(&ONNX_SCHEMA_TABLE[2]).expect("id");
    assert!(
        registry.resolve_operation(&conv).is_err(),
        "nothing registered"
    );
}
