// =============================================================================
// File: profile.rs
// Description: Frozen model identities (deleted with ADR-0070's series) and their admission, whose tensor check is now the file's recognition by its own metadata.
// Example: validate_frozen_profile(&document, FrozenModelProfile::BielikQ4Km)
// =============================================================================

use crate::{GgufDocument, MetadataValue, RecognisedModel, RecognitionError, recognise};
use std::fmt;
use tenta_core_types::ModelFamily;
// The identities themselves — length, digest, tensor count, architecture and the one declaration of
// each family's rotary frequency base — live in the workspace leaf. This file is the reader that
// proves a real file against them, which is a different job and the only one that needs a document.
pub use tenta_core_types::FrozenModelProfile;

/// **The rotary frequency base the file declares** (ADR-0070, decision 1.6): the file's own number, finite and
/// positive, under `<arch>.rope.freq_base`. A missing key or a non-float value is a refusal, never a default: a wrong
/// base is not a degraded answer, it is a different model. A family with learned absolute positions declares none,
/// one it declares is refused, and its base is `0.0`.
pub fn declared_rope_frequency_base(
    document: &GgufDocument,
    family: ModelFamily,
) -> Result<f32, ProfileError> {
    let key = family.key("rope.freq_base");
    if !family.has_rotary() {
        return match document.metadata(&key) {
            None => Ok(0.0),
            Some(value) => Err(ProfileError::RopeFrequencyBaseInvalid {
                key,
                actual: value.as_f64().map_or(f32::NAN, |value| value as f32),
            }),
        };
    }
    declared_positive(
        document,
        key,
        |key| ProfileError::RopeFrequencyBaseMissing { key },
        |key, actual| ProfileError::RopeFrequencyBaseInvalid { key, actual },
    )
}

/// **The normalization epsilon the file declares** (ADR-0070, decision 1.6), finite and positive, under the family's
/// epsilon key. Read at the same moment as the rotary base, for the same reason: a number the file states that every
/// consumer takes from the file rather than writes down beside it.
pub fn declared_rms_norm_epsilon(
    document: &GgufDocument,
    family: ModelFamily,
) -> Result<f32, ProfileError> {
    declared_positive(
        document,
        family.key(family.epsilon_suffix()),
        |key| ProfileError::RmsNormEpsilonMissing { key },
        |key, actual| ProfileError::RmsNormEpsilonInvalid { key, actual },
    )
}

fn declared_positive(
    document: &GgufDocument,
    key: String,
    missing: fn(String) -> ProfileError,
    invalid: fn(String, f32) -> ProfileError,
) -> Result<f32, ProfileError> {
    match document.metadata(&key).and_then(MetadataValue::as_f64) {
        Some(value) => {
            let actual = value as f32;
            if actual.is_finite() && actual > 0.0 {
                Ok(actual)
            } else {
                Err(invalid(key, actual))
            }
        }
        None => Err(missing(key)),
    }
}

/// **Admits a document against a frozen identity** (deleted with ADR-0070's series) and answers the model the file is
/// recognised as by its own metadata.
///
/// # Errors
///
/// The identity's mismatch, or the recognition's refusal by name.
pub fn validate_frozen_profile(
    document: &GgufDocument,
    profile: FrozenModelProfile,
) -> Result<RecognisedModel, ProfileError> {
    if document.version() != 3
        || document.file_len() != profile.file_len()
        || document.sha256() != profile.sha256()
        || document.tensors().len() != profile.tensor_count()
    {
        return Err(ProfileError::IdentityMismatch);
    }
    match document.metadata("general.architecture") {
        Some(MetadataValue::String(architecture)) if architecture == profile.architecture() => {}
        _ => return Err(ProfileError::ArchitectureMismatch),
    }
    // ADR-0070: the file's tensors are its family's grammar, checked against its own shape; no per-release list
    let recognised = recognise(document).map_err(ProfileError::Recognition)?;
    if recognised.family != profile.family() {
        return Err(ProfileError::ArchitectureMismatch);
    }
    Ok(recognised)
}

/// `Eq` is absent: two variants carry the number the file declared.
#[derive(Clone, Debug, PartialEq)]
pub enum ProfileError {
    IdentityMismatch,
    ArchitectureMismatch,
    /// The file is not recognised by its own metadata (ADR-0070).
    Recognition(RecognitionError),
    RopeFrequencyBaseMissing {
        key: String,
    },
    /// A base that is not a finite positive number, or one a family with learned positions declares.
    RopeFrequencyBaseInvalid {
        key: String,
        actual: f32,
    },
    RmsNormEpsilonMissing {
        key: String,
    },
    RmsNormEpsilonInvalid {
        key: String,
        actual: f32,
    },
}

impl fmt::Display for ProfileError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for ProfileError {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a minimal admitted-shaped document whose only interesting content is the rotary
    /// frequency base, so the refusal path can be exercised without a nineteen-gigabyte file.
    fn document_declaring(
        key: &str,
        base: Option<f64>,
    ) -> crate::GgufReadReady<std::io::Cursor<Vec<u8>>> {
        use crate::{GgufLimits, ValueType};
        use std::io::Cursor;

        fn string(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        }

        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&(if base.is_some() { 2u64 } else { 1u64 }).to_le_bytes());
        string(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&(ValueType::String as u32).to_le_bytes());
        string(&mut bytes, "llama");
        if let Some(base) = base {
            string(&mut bytes, key);
            bytes.extend_from_slice(&(ValueType::Float32 as u32).to_le_bytes());
            bytes.extend_from_slice(&(base as f32).to_le_bytes());
        }
        string(&mut bytes, "token_embd.weight");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&32u64.to_le_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        let aligned = bytes.len().next_multiple_of(32);
        bytes.resize(aligned + 34, 0);
        let len = bytes.len() as u64;
        let mut original = crate::GgufReadConstruction::holding(
            crate::GgufReadInput::Reader {
                reader: Cursor::new(bytes),
                file_len: len,
            },
            GgufLimits::default(),
        );
        GgufDocument::read(&mut original, None).expect("fixture parses");
        match original.into_ready() {
            crate::GgufReadOutcome::Ready(ready) => ready,
            crate::GgufReadOutcome::Interrupted(original) => {
                panic!("fixture interrupted: {:?}", original.refusal())
            }
        }
    }

    /// **The base is the file's own number**: a fine-tune that declares another base is served at that base, not
    /// refused against a constant (ADR-0070).
    #[test]
    fn the_rotary_base_is_the_files_own_number() {
        for base in [1_000_000.0, 500_000.0] {
            let document = document_declaring("llama.rope.freq_base", Some(base));
            assert_eq!(
                declared_rope_frequency_base(document.document(), ModelFamily::LlamaDense),
                Ok(base as f32)
            );
        }
    }

    #[test]
    fn a_missing_or_meaningless_rotary_base_is_refused_rather_than_defaulted() {
        let document = document_declaring("llama.rope.freq_base", None);
        assert_eq!(
            declared_rope_frequency_base(document.document(), ModelFamily::LlamaDense),
            Err(ProfileError::RopeFrequencyBaseMissing {
                key: "llama.rope.freq_base".into()
            })
        );
        for base in [0.0, -1.0, f64::INFINITY] {
            let document = document_declaring("llama.rope.freq_base", Some(base));
            assert!(matches!(
                declared_rope_frequency_base(document.document(), ModelFamily::LlamaDense),
                Err(ProfileError::RopeFrequencyBaseInvalid { .. })
            ));
        }
    }

    /// A family with learned positions declares no base, and one it declares is refused; another family's key is not
    /// read.
    #[test]
    fn a_base_is_read_under_its_own_familys_key() {
        let document = document_declaring("llama.rope.freq_base", Some(1_000_000.0));
        assert!(matches!(
            declared_rope_frequency_base(document.document(), ModelFamily::Qwen35Hybrid),
            Err(ProfileError::RopeFrequencyBaseMissing { .. })
        ));
        let document = document_declaring("roberta.rope.freq_base", Some(10_000.0));
        assert!(matches!(
            declared_rope_frequency_base(document.document(), ModelFamily::RobertaPostNorm),
            Err(ProfileError::RopeFrequencyBaseInvalid { .. })
        ));
        let document = document_declaring("llama.rope.freq_base", Some(10_000.0));
        assert_eq!(
            declared_rope_frequency_base(document.document(), ModelFamily::RobertaPostNorm),
            Ok(0.0)
        );
    }

    /// **The numbers every former release declares**, held as golden values now that no constant states them: the
    /// rotary base and the epsilon each file carries (ADR-0070 commit 2). A file the machine lacks is skipped by name.
    #[test]
    #[ignore = "reads every former release under the test-models directory"]
    fn every_former_release_declares_its_known_numbers() {
        let releases: [(&str, f32, f32); 12] = [
            ("bench/bielik-7b-Q4_K_M.gguf", 1_000_000.0, 1.0e-5),
            ("bench/qwen38-27b-Q4_K_M.gguf", 10_000_000.0, 1.0e-6),
            ("bench/Qwen3.5-0.8B-Q4_K_M.gguf", 10_000_000.0, 1.0e-6),
            (
                "bench/jina-v5-small-retrieval-Q5_K_M.gguf",
                3_500_000.0,
                1.0e-6,
            ),
            ("bench/Qwen3-Reranker-0.6B-q5_k_m.gguf", 1_000_000.0, 1.0e-6),
            (
                "hf-embed/converted/llama-nemotron-embed-1b-v2-Q8_0.gguf",
                500_000.0,
                1.0e-5,
            ),
            (
                "bench/embeddinggemma-2-Q8_0-canonical.gguf",
                1_000_000.0,
                1.0e-6,
            ),
            (
                "olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf",
                10_000.0,
                1.0e-5,
            ),
            ("bench/polish-reranker-roberta-v3-f32.gguf", 0.0, 1.0e-5),
            ("bench/gemma-4-E2B_q4_0-it.gguf", 1_000_000.0, 1.0e-6),
            ("bench/gemma-4-E4B_q4_0-it.gguf", 1_000_000.0, 1.0e-6),
            ("bench/qwen36-27b-NVFP4.gguf", 10_000_000.0, 1.0e-6),
        ];
        let mut read = 0;
        for (name, base, epsilon) in releases {
            let path = tenta_test_models::path(name);
            let Ok(file) = std::fs::File::open(path) else {
                eprintln!("skipped (absent): {path}");
                continue;
            };
            let len = file.metadata().expect("metadata").len();
            let mut original = crate::GgufReadConstruction::holding(
                crate::GgufReadInput::Reader {
                    reader: std::io::BufReader::new(file),
                    file_len: len,
                },
                crate::GgufLimits::default(),
            );
            GgufDocument::read(&mut original, None).unwrap_or_else(|_| panic!("{name} reads"));
            let document = original.document().expect("a document");
            let family = recognise(document).expect("recognised").family;
            assert_eq!(
                declared_rope_frequency_base(document, family).map(f32::to_bits),
                Ok(base.to_bits()),
                "{name}"
            );
            assert_eq!(
                declared_rms_norm_epsilon(document, family).map(f32::to_bits),
                Ok(epsilon.to_bits()),
                "{name}"
            );
            read += 1;
        }
        assert!(read > 0, "no release on this machine");
    }
}
