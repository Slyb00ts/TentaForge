// =============================================================================
// File: lib.rs
// Description: Bounded non-executable model-format readers for the frozen P01 inputs.
// Example: GgufDocument::read(&mut original, None)
// =============================================================================
#![forbid(unsafe_code)]

mod admitted;
mod dflash;
mod dflash2;
mod dflash_plain;
mod dspine;
mod gguf;
mod hf;
mod json;
mod mlx;
mod nemochonk;
mod nemochonk_draft;
mod profile;
mod qwen4exp;
/// A small synthetic `qwen4exp` file, for this crate's tests and (under `fixture`) the serving host's.
#[cfg(any(test, feature = "fixture"))]
pub mod qwen4exp_fixture;
mod recognise;
mod release;
mod safetensors;
mod shape;
mod whisper_ggml;

#[cfg(feature = "fixture")]
pub use admitted::test_support;
pub use admitted::{
    AdmittedBytes, FrozenGguf, FrozenPayloadSource, MAX_PAYLOAD_READ_BYTES, PayloadError,
    TensorPayload,
};
pub use dflash::{
    DFLASH_GROUP, DFLASH_HADAMARD_BLOCK, DFlashConfig, DFlashError, DFlashSource, HybridMatrix,
    bf16_to_f32, read_dflash_config,
};
pub use dflash_plain::{PlainDFlashLayerWeights, PlainDFlashWeights, read_plain_dflash_config};
pub use dflash2::{
    Bf16Matrix, DFLASH2_SCALE_BLOCK, DFlash2Config, Fp8BlockMatrix, e4m3_to_f32,
    read_dflash2_config,
};
pub use dspine::{DSpineConfig, DSpineLayerWeights, DSpineWeights, read_dspine_config};
pub use gguf::frozen::{
    FrozenDirectoryReceiver, FrozenDirectoryView, FrozenGgufConstruction, FrozenInterrupted,
    FrozenOutcome, FrozenRefusalView, OriginalFrozenDirectoryTarget,
};
pub use gguf::nano_pair::names_two_members;
pub use gguf::{
    DirectoryInterrupted, DirectoryReceiverRefused, GgufDirectoryReceiver, GgufDirectoryView,
    GgufReadConstruction, GgufReadInput, GgufReadInterrupted, GgufReadOutcome, GgufReadReady,
    GgufRefusalView, OriginalDirectoryBody, OriginalDirectoryRefusalView, OriginalDirectoryTarget,
    RetainedPanicView,
};
pub use gguf::{
    GGUF_AGGREGATE_METADATA_LIMIT, GgufByteOrder, GgufDocument, GgufError, GgufHeader, GgufLimits,
    GgufMetadata, MetadataArray, MetadataEntry, MetadataValue, QuantizationType, StreamWatermark,
    TensorDescriptor, ValueType,
};
pub use gguf::{GgufWriteError, PlannedTensor, WrittenValue, write_gguf};
pub use hf::{
    HfConfig, HfDirectoryError, HfLlama3Scaling, HfQwen3AsrConfig, HfTokenizer, HfTokenizerConfig,
    HfUnigramTokenizer, TOKEN_TYPE_CONTROL, TOKEN_TYPE_NORMAL, TOKEN_TYPE_UNUSED,
    TOKEN_TYPE_USER_DEFINED, read_hf_bpe_files, read_hf_config, read_hf_json,
    read_hf_qwen3_asr_config, read_hf_tokenizer, read_hf_tokenizer_config,
    read_hf_unigram_tokenizer,
};
pub use json::{JsonError, JsonNumber, JsonValue};
pub use nemochonk::{NanoTargetSource, NanoTensorSource, validate_nemochonk_directory};
pub use nemochonk_draft::{
    validate_nemochonk_draft_config, validate_nemochonk_draft_tensors,
    validate_nemochonk_mixer_config, validate_nemochonk_mixer_tensors,
};
pub use profile::{
    ProfileError, declared_rms_norm_epsilon, declared_rope_frequency_base, validate_frozen,
};
// The catalogued releases' pins are defined in `tenta-core-types` and re-exported here for the tests and
// tools that read a file and its golden through this crate (ADR-0070: no admission reads them).
pub use mlx::{
    MlxError, MlxMode, MlxQuantization, MlxQuantizedTensor, MlxSetting, mlx_quantized_tensors,
    read_mlx_quantization,
};
pub use qwen4exp::{
    QWEN4EXP_ARCHITECTURE, QWEN4EXP_HUGGING_FACE_FORM, QWEN4EXP_TENSOR_FORM_KEY, Qwen4ExpAffine,
    Qwen4ExpForm, Qwen4ExpGguf, Qwen4ExpGgufError, Qwen4ExpRole, Qwen4ExpTensor, read_qwen4exp,
};
pub use recognise::{
    Lineage, MAX_BLOCKS, MAX_CONTEXT, MAX_WIDTH, RecognisedModel, RecognisedTensor,
    RecognitionError, SUPPRESS_TOKENS_KEY, TensorPart, family_of_metadata, layout_digest,
    recognise, suppressed_tokens, vocabulary_digest,
};
pub use release::{
    FileStretch, GEMMA_GLOBAL_NAMES, GEMMA_LAYER_NAMES, RELEASE_KV_CACHE_FP8, RELEASE_KV_CACHE_KEY,
    ReleaseError, ReleaseFiles, ggml_nvfp4_blocks, is_release_directory, open_release,
    read_rank_merged_tokenizer, read_release, read_release_header, read_release_tokenizer,
};
pub use safetensors::read_safetensors_directory;
pub use safetensors::{
    SafetensorsBudget, SafetensorsCollectionLimits, SafetensorsFileSet, SafetensorsMember,
    SafetensorsSet, SafetensorsUsage, read_indexed_files, read_indexed_set,
};
pub use safetensors::{
    SafetensorsDocument, SafetensorsDtype, SafetensorsError, SafetensorsLimits, SafetensorsTensor,
};
pub use shape::{ShapeError, read_shape, read_stream_shape};
pub use tenta_core_types::{ReleasePin, releases};
pub use whisper_ggml::{
    WHISPER_GGML_MAGIC, WhisperGgmlConstruction, WhisperGgmlError, WhisperGgmlInput,
    WhisperGgmlInterrupted, WhisperGgmlLimits, WhisperGgmlOutcome, WhisperGgmlReady,
    WhisperGgmlRefusalView, WhisperGgmlSource, WhisperHyperparameters, WhisperMel,
    WhisperPartialTensor, WhisperSpan, WhisperStorageType, WhisperTensor, WhisperVocabulary,
};

pub mod npy;

mod cp437;

pub mod npz;

mod artifact_name;

pub mod onnx;

mod protobuf;
