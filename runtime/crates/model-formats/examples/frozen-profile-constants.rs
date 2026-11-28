// =============================================================================
// File: frozen-profile-constants.rs
// Description: Prints every constant a frozen profile declares, and the rotary base each real
//              frozen file carries, so a move of the type can be proven to have moved no value.
// Example: cargo run -q --release -p tenta-model-formats --example frozen-profile-constants
// =============================================================================

//! `FrozenModelProfile` exists because `TF-P01-021` found the serving path building Bielik's rotary
//! table from a literal `500_000.0` while the file said `1_000_000.0`, and the fix was to give the
//! number one definition. Any change that relocates that definition has to be proven not to have
//! changed the value, and the proof has to be taken **before** the old copy is removed.
//!
//! This probe is that instrument. It prints, for every frozen profile, the length, the digest, the
//! tensor count, the architecture, the rotary metadata key and the declared rotary base as raw f32
//! bits — bits, not a decimal rendering, because two different floats can print the same. Then, for
//! every frozen file present on this host, it admits the file through `FrozenGguf::open` and prints
//! the base `frozen_rope_frequency_base` read out of the file's own metadata.
//!
//! Two runs, one before the move and one after, are compared with `diff`. Nothing about the output
//! depends on where the type is defined, so an empty diff is the statement that the value did not
//! move with it.

use tenta_model_formats::{
    FrozenGguf, FrozenGgufConstruction, FrozenModelProfile, FrozenOutcome, GgufLimits,
};

/// The frozen files, each named under the test models.
const FILES: [(FrozenModelProfile, &str); 4] = [
    (
        FrozenModelProfile::BielikQ4Km,
        "bench/bielik-11b-Q4_K_M.gguf",
    ),
    (
        FrozenModelProfile::Bielik7BQ4Km,
        "bench/bielik-7b-Q4_K_M.gguf",
    ),
    (
        FrozenModelProfile::Qwen36Nvfp4,
        "bench/qwen36-27b-NVFP4.gguf",
    ),
    (
        FrozenModelProfile::Qwen3827BQ4Km,
        "bench/qwen38-27b-Q4_K_M.gguf",
    ),
];

fn hex(digest: [u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn main() {
    for (profile, _) in FILES {
        let base = profile.rope_frequency_base();
        println!(
            "declared profile={profile:?} file_len={} sha256={} tensor_count={} architecture={} \
             rope_key={} rope_base_bits=0x{:08x} rope_base={base}",
            profile.file_len(),
            hex(profile.sha256()),
            profile.tensor_count(),
            profile.architecture(),
            profile.rope_frequency_base_key(),
            base.to_bits(),
        );
    }
    for (profile, path) in FILES {
        let path = tenta_test_models::path(path);
        let mut original =
            FrozenGgufConstruction::holding(path.into(), profile, GgufLimits::default());
        let _ = FrozenGguf::open(&mut original, None);
        match original.into_ready() {
            FrozenOutcome::Ready(model) => {
                let base = model.rope_frequency_base();
                println!(
                    "admitted profile={profile:?} path={path} rope_base_bits=0x{:08x} \
                     rope_base={base} agrees_with_declaration={}",
                    base.to_bits(),
                    base.to_bits() == profile.rope_frequency_base().to_bits()
                );
            }
            // Reported, never skipped silently: a file that is absent or refused is a line of the
            // record, so the two runs are compared over the same set of statements either way.
            FrozenOutcome::Interrupted(original) => {
                if let Some(error) = original.refusal() {
                    println!("admitted profile={profile:?} path={path} REFUSED {error}");
                } else {
                    println!("admitted profile={profile:?} path={path} REFUSED incomplete source");
                }
            }
        }
    }
}
