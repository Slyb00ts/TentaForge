// =============================================================================
// File: shape-the-file-declares.rs
// Description: Every model-shape constant the AMD backend and the binary carry, beside the value
//              the model file itself declares for it. No device, no dispatch, no measurement.
// Example: cargo run -p tenta-architectures --example shape-the-file-declares
// =============================================================================

//! **`TF-P02-047` scope items 1 and 2, before anything is changed.**
//!
//! The card's rule is that a constant may not be removed until the value that would replace it has
//! been read and compared, because *"if a value read from the file turns out to differ from the
//! constant it replaces, that is a finding to report, not a licence to re-freeze"*. This is the
//! comparison. It opens each frozen file, builds `P01Architecture` from it, and prints the read
//! beside the constant, with `SAME` or `DIFFERS` on every row.
//!
//! It runs on the CPU. Nothing here opens `/dev/kfd`, enters `ServingEntry::serve`, or takes a
//! number that any gate could read.

use tenta_architectures::{P01Architecture, P01ArchitectureConstruction};
use tenta_core_types::FrozenModelProfile;
use tenta_graph::{ConstructionBudget, ConstructionCharge, ConstructionCharges};
use tenta_model_formats::{GgufDocument, GgufLimits};

/// This caller's explicit construction limits (TF-P02-023 decision D4: callers that load large
/// models pass explicit finite limits). `from_gguf` alone charges 3,122,808 work units on Bielik 7B
/// and 10,816,551 on Qwen 3.8 27B (charge-table.md section 3); the work limit leaves room for the
/// larger frozen files without relying on the 20,000,000 default. The value is the per-caller limit
/// of the B1 charge table, section 8.
const CONSTRUCTION_LIMITS: ConstructionCharge = ConstructionCharge {
    work: 40_000_000,
    ..ConstructionBudget::DEFAULT_LIMITS
};

/// The frozen files, each named under the test models, with the profile it is admitted under.
const FROZEN: &[(&str, FrozenModelProfile)] = &[
    (
        "bench/bielik-11b-Q4_K_M.gguf",
        FrozenModelProfile::BielikQ4Km,
    ),
    (
        "bench/bielik-7b-Q4_K_M.gguf",
        FrozenModelProfile::Bielik7BQ4Km,
    ),
    (
        "bench/qwen38-27b-Q4_K_M.gguf",
        FrozenModelProfile::Qwen3827BQ4Km,
    ),
];

/// The constants this comparison is against, spelled where they are declared.
///
/// Written out here rather than imported, deliberately: `tenta-architectures` does not depend on
/// `tenta-backend-amd` and must not start to. The file and line are in the label so a reader can
/// check the copy against the original, and a copy that drifts is caught by the row printing
/// `DIFFERS` for a model it used to match.
const CONSTANTS: &[(&str, &str, u64)] = &[
    ("backends/amd/src/kernels/chunk.rs:22", "HIDDEN", 4_096),
    (
        "backends/amd/src/kernels/chunk.rs:24",
        "FEED_FORWARD",
        14_336,
    ),
    ("backends/amd/src/kernels/chunk.rs:26", "KV_ELEMENTS", 1_024),
    ("backends/amd/src/kernels/chunk.rs:28", "QUERY_HEADS", 32),
];

fn main() {
    for (path, profile) in FROZEN {
        println!("== {path}");
        let path = std::path::Path::new(tenta_test_models::path(path)).to_path_buf();
        let mut original = tenta_model_formats::GgufReadConstruction::<std::io::Empty>::holding(
            tenta_model_formats::GgufReadInput::Path { path },
            GgufLimits::default(),
        );
        if GgufDocument::read(&mut original, None).is_err() {
            println!("   unreadable: {:?}", original.refusal());
            continue;
        }
        let owner = match original.into_ready() {
            tenta_model_formats::GgufReadOutcome::Ready(ready) => ready,
            tenta_model_formats::GgufReadOutcome::Interrupted(original) => {
                println!("   unreadable: {:?}", original.refusal());
                continue;
            }
        };
        let document = owner.document();
        let mut budget = ConstructionBudget::new(CONSTRUCTION_LIMITS);
        let mut construction = P01ArchitectureConstruction::new();
        if let Err(stop) =
            P01Architecture::from_gguf(document, *profile, &mut construction, &mut budget)
        {
            match (construction.refusal(), budget.cause()) {
                (Some(error), _) => println!("   architecture refused: {error:?}"),
                (None, Some(cause)) => println!("   architecture budget refused: {cause:?}"),
                (None, None) => println!("   architecture interrupted: {stop:?}"),
            }
            continue;
        }
        let Some(architecture) = construction.architecture() else {
            println!("   architecture interrupted: no completed architecture");
            continue;
        };
        let kv_elements = u64::from(architecture.kv_heads) * u64::from(architecture.key_length);
        let read: &[(&str, u64)] = &[
            ("HIDDEN", u64::from(architecture.embedding_length)),
            ("FEED_FORWARD", u64::from(architecture.feed_forward_length)),
            ("KV_ELEMENTS", kv_elements),
            ("QUERY_HEADS", u64::from(architecture.attention_heads)),
        ];
        for (site, name, constant) in CONSTANTS {
            let Some((_, value)) = read.iter().find(|(read_name, _)| read_name == name) else {
                continue;
            };
            let verdict = if value == constant { "SAME" } else { "DIFFERS" };
            println!("   {name:<14} file={value:<7} constant={constant:<7} {verdict}  ({site})");
        }
        println!(
            "   {:<14} file={:<7} constant={:<7} {}  (backends/amd/src/kernels/bielik/mod.rs:21)",
            "RMS_EPSILON",
            architecture.numerical_parameters.rms_norm_epsilon(),
            1.0e-5_f32,
            if architecture
                .numerical_parameters
                .rms_norm_epsilon()
                .to_bits()
                == 1.0e-5_f32.to_bits()
            {
                "SAME"
            } else {
                "DIFFERS"
            }
        );
        println!(
            "   {:<14} file={:<7} layers={} kv_heads={} key_len={} value_len={} vocab={} rope_base={} rotary={}",
            "OTHER",
            "",
            architecture.layers.len(),
            architecture.kv_heads,
            architecture.key_length,
            architecture.value_length,
            architecture.vocabulary_size,
            architecture.numerical_parameters.rope_frequency_base(),
            architecture.numerical_parameters.rotary_dimension,
        );
    }
}
