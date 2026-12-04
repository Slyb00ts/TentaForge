// =============================================================================
// File: profile.rs
// Description: Exact frozen model identities and tensor-family admission rules for P01.
// Example: validate_frozen_profile(&document, FrozenModelProfile::BielikQ4Km)
// =============================================================================

use crate::{GgufDocument, MetadataValue, QuantizationType};
use std::fmt;
// The identities themselves — length, digest, tensor count, architecture and the one declaration of
// each family's rotary frequency base — live in the workspace leaf. This file is the reader that
// proves a real file against them, which is a different job and the only one that needs a document.
pub use tenta_core_types::FrozenModelProfile;

/// Reads the rotary frequency base of an admitted document and proves it is the one this frozen
/// identity declares. A missing key, a non-float value or any other magnitude is a refusal, never a
/// default: a wrong base is not a degraded answer, it is a different model.
pub fn frozen_rope_frequency_base(
    document: &GgufDocument,
    profile: FrozenModelProfile,
) -> Result<f32, ProfileError> {
    let key = profile.rope_frequency_base_key();
    let expected = profile.rope_frequency_base();
    // learned absolute positions: the file states no base, and one it states is refused
    if !profile.has_rotary() {
        return match document.metadata(key) {
            None => Ok(expected),
            Some(value) => Err(ProfileError::RopeFrequencyBaseMismatch {
                key,
                expected,
                actual: value.as_f64().map_or(f32::NAN, |value| value as f32),
            }),
        };
    }
    match document.metadata(key).and_then(MetadataValue::as_f64) {
        Some(value) => {
            let actual = value as f32;
            if actual.to_bits() == expected.to_bits() {
                Ok(actual)
            } else {
                Err(ProfileError::RopeFrequencyBaseMismatch {
                    key,
                    expected,
                    actual,
                })
            }
        }
        _ => Err(ProfileError::RopeFrequencyBaseMissing { key }),
    }
}

/// The RMS-normalization epsilon this file declares, checked against the frozen identity.
///
/// The same shape as [`frozen_rope_frequency_base`] and read at the same moment, because the two
/// are the same kind of fact: a number the file states, that every consumer must take from the file
/// rather than write down beside it. Until `TF-P02-047` the Bielik engine wrote `1.0e-5` in five
/// places and read nothing; the value agreed with the file, and the habit is what did not.
pub fn frozen_rms_norm_epsilon(
    document: &GgufDocument,
    profile: FrozenModelProfile,
) -> Result<f32, ProfileError> {
    let key = profile.rms_norm_epsilon_key();
    let expected = profile.rms_norm_epsilon();
    match document.metadata(key).and_then(MetadataValue::as_f64) {
        Some(value) => {
            let actual = value as f32;
            if actual.to_bits() == expected.to_bits() {
                Ok(actual)
            } else {
                Err(ProfileError::RmsNormEpsilonMismatch {
                    key,
                    expected,
                    actual,
                })
            }
        }
        _ => Err(ProfileError::RmsNormEpsilonMissing { key }),
    }
}

pub fn validate_frozen_profile(
    document: &GgufDocument,
    profile: FrozenModelProfile,
) -> Result<(), ProfileError> {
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
    frozen_rope_frequency_base(document, profile)?;
    for tensor in document.tensors() {
        let valid = match profile {
            FrozenModelProfile::EmbeddingGemma2Q8 => {
                gemma_embedding2_q8_tensor(&tensor.name, tensor.quantization)
            }
            FrozenModelProfile::EmbeddingGemma2UdQ4KXl => {
                gemma_embedding2_ud_q4_k_xl_tensor(&tensor.name, tensor.quantization)
            }
            FrozenModelProfile::EmbeddingGemma2UdQ5KXl => {
                gemma_embedding2_ud_q5_k_xl_tensor(&tensor.name, tensor.quantization)
            }
            FrozenModelProfile::EmbeddingGemma2UdQ6KXlQ8Ple => {
                gemma_embedding2_ud_q6_k_xl_q8_ple_tensor(&tensor.name, tensor.quantization)
            }
            FrozenModelProfile::EmbeddingGemma2Bf16Q8
            | FrozenModelProfile::EmbeddingGemma2SafetensorsQ8 => {
                gemma_embedding2_bf16_q8_tensor(&tensor.name, tensor.quantization)
            }
            FrozenModelProfile::EmbeddingGemma2Mlx4Bit
            | FrozenModelProfile::EmbeddingGemma2Mlx5Bit
            | FrozenModelProfile::EmbeddingGemma2Mlx6Bit
            | FrozenModelProfile::EmbeddingGemma2Mlx8Bit => {
                gemma_embedding2_mlx_tensor(&tensor.name, tensor.quantization)
            }
            FrozenModelProfile::BielikQ4Km | FrozenModelProfile::Bielik7BQ4Km => {
                bielik_tensor(&tensor.name, tensor.quantization)
            }
            FrozenModelProfile::Qwen36Nvfp4 => qwen_tensor(&tensor.name, tensor.quantization),
            FrozenModelProfile::Qwen3827BQ4Km => qwen_38_tensor(&tensor.name, tensor.quantization),
            FrozenModelProfile::Qwen3827BStockQ4Km => {
                qwen_38_stock_tensor(&tensor.name, tensor.quantization)
            }
            FrozenModelProfile::Qwen3827BMxfp4 => {
                qwen_38_mxfp4_tensor(&tensor.name, tensor.quantization)
            }
            FrozenModelProfile::Qwen3827BNvfp4 => {
                qwen_38_nvfp4_tensor(&tensor.name, tensor.quantization)
            }
            FrozenModelProfile::Qwen35_08BQ4Km | FrozenModelProfile::Qwen35_4BQ4Km => {
                qwen35_small_tensor(&tensor.name, tensor.quantization)
            }
            FrozenModelProfile::Olmoe1b7bQ4Km => {
                olmoe_tensor(&tensor.name, tensor.quantization, tensor.dimensions.len())
            }
            FrozenModelProfile::Gemma4E2bQatQ4_0 => gemma4_qat_tensor(
                &tensor.name,
                tensor.quantization,
                tensor.dimensions.len(),
                GEMMA4_E2B_LAYERS,
            ),
            FrozenModelProfile::Gemma4E4bQatQ4_0 => gemma4_qat_tensor(
                &tensor.name,
                tensor.quantization,
                tensor.dimensions.len(),
                GEMMA4_E4B_LAYERS,
            ),
            FrozenModelProfile::JinaV5SmallQ5Km | FrozenModelProfile::Qwen3Reranker06BQ5Km => {
                qwen3_dense_tensor(&tensor.name, tensor.quantization)
            }
            FrozenModelProfile::JinaV5SmallRetrievalQ8
            | FrozenModelProfile::Qwen3Reranker06BQ8
            | FrozenModelProfile::JinaV5SmallTextMatchingQ8
            | FrozenModelProfile::JinaRerankerV3Q8
            | FrozenModelProfile::JinaRerankerV3MlxQ8
            | FrozenModelProfile::Qwen3Reranker4BQ8 => qwen3_converted_tensor(
                &tensor.name,
                tensor.quantization,
                QuantizationType::Q8_0,
                profile.is_listwise_reranker(),
            ),
            FrozenModelProfile::Qwen3Reranker4BBf16 => qwen3_converted_tensor(
                &tensor.name,
                tensor.quantization,
                QuantizationType::Bf16,
                profile.is_listwise_reranker(),
            ),
            FrozenModelProfile::JinaV5SmallRetrievalMlx4Bit
            | FrozenModelProfile::JinaV5SmallRetrievalMlx8Bit => {
                qwen3_affine_tensor(&tensor.name, tensor.quantization)
            }
            FrozenModelProfile::PolishRerankerRobertaV3F32 => {
                roberta_f32_tensor(&tensor.name, tensor.quantization)
            }
            FrozenModelProfile::NemotronEmbed1bQ8 | FrozenModelProfile::NemotronRerank1bQ8 => {
                llama_bidirectional_q8_tensor(
                    &tensor.name,
                    tensor.quantization,
                    profile.has_score_head(),
                )
            }
        };
        if !valid {
            return Err(ProfileError::UnexpectedTensor {
                name: tensor.name.clone(),
                quantization: tensor.quantization,
            });
        }
    }
    Ok(())
}

/// **The tensors of the converted Polish reranker** (`roberta`): every one `F32`. The word, position and embedding
/// norm tables; each of the 24 layers' query, key, value and output products with their biases, the two LayerNorms
/// and the feed-forward pair with biases; the host's classifier (`cls.dense`, `cls.output`). Any other name is refused.
fn roberta_f32_tensor(name: &str, quantization: QuantizationType) -> bool {
    if quantization != QuantizationType::F32 {
        return false;
    }
    if let Some(rest) = name.strip_prefix("blk.") {
        let Some((layer, suffix)) = rest.split_once('.') else {
            return false;
        };
        return layer.parse::<u32>().is_ok_and(|layer| layer < 24)
            && matches!(
                suffix,
                "attn_q.weight"
                    | "attn_q.bias"
                    | "attn_k.weight"
                    | "attn_k.bias"
                    | "attn_v.weight"
                    | "attn_v.bias"
                    | "attn_output.weight"
                    | "attn_output.bias"
                    | "attn_output_norm.weight"
                    | "attn_output_norm.bias"
                    | "ffn_up.weight"
                    | "ffn_up.bias"
                    | "ffn_down.weight"
                    | "ffn_down.bias"
                    | "layer_output_norm.weight"
                    | "layer_output_norm.bias"
            );
    }
    matches!(
        name,
        "token_embd.weight"
            | "position_embd.weight"
            | "token_embd_norm.weight"
            | "token_embd_norm.bias"
            | "cls.dense.weight"
            | "cls.dense.bias"
            | "cls.output.weight"
            | "cls.output.bias"
    )
}

/// **The tensors of the `unsloth` `UD-Q4_K_XL` EmbeddingGemma 2 file, as published**: the norms and
/// the layer scalar `F32`, the per-layer gate and projection `Q8_0`, the embedding and every
/// attention and feed-forward matrix `Q4_K`, the per-layer input projection `Q5_K` and
/// `output.weight` (read by the host, not resident) `Q6_K`. A tensor of any other name or
/// encoding is refused.
fn gemma_embedding2_ud_q4_k_xl_tensor(name: &str, quantization: QuantizationType) -> bool {
    gemma_embedding2_tensor(name, quantization, |layer, suffix| match (layer, suffix) {
        (false, "token_embd.weight") => Some(&[QuantizationType::Q4K]),
        (false, "per_layer_model_proj.weight") => Some(&[QuantizationType::Q5K]),
        (false, "output.weight") => Some(&[QuantizationType::Q6K]),
        (
            true,
            "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_output.weight"
            | "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight",
        ) => Some(&[QuantizationType::Q4K]),
        (true, "inp_gate.weight" | "proj.weight") => Some(&[QuantizationType::Q8_0]),
        _ => None,
    })
}

/// **The tensors of the `unsloth` `UD-Q5_K_XL` EmbeddingGemma 2 file, as published**: `Q5_K` for the
/// embedding and every matrix, twelve layers' `attn_v` and `ffn_down` promoted to `Q6_K` (either is
/// admitted there, the file being pinned by its digest), `Q6_K` for the per-layer input projection
/// and the host's `output.weight`, `Q8_0` for the per-layer gate and projection, `F32` norms.
fn gemma_embedding2_ud_q5_k_xl_tensor(name: &str, quantization: QuantizationType) -> bool {
    use QuantizationType::{Q5K, Q6K, Q8_0};
    gemma_embedding2_tensor(name, quantization, |layer, suffix| match (layer, suffix) {
        (false, "token_embd.weight") => Some(&[Q5K]),
        (false, "per_layer_model_proj.weight" | "output.weight") => Some(&[Q6K]),
        (
            true,
            "attn_q.weight" | "attn_k.weight" | "attn_output.weight" | "ffn_gate.weight"
            | "ffn_up.weight",
        ) => Some(&[Q5K]),
        (true, "attn_v.weight" | "ffn_down.weight") => Some(&[Q5K, Q6K]),
        (true, "inp_gate.weight" | "proj.weight") => Some(&[Q8_0]),
        _ => None,
    })
}

/// **The tensors of the `UD-Q6_K_XL` file with its BF16 per-layer projection converted to `Q8_0`**:
/// `Q6_K` for the embedding, every attention and feed-forward matrix and the host's `output.weight`;
/// `Q8_0` for the per-layer input projection (the converted tensor), gates and projections; `F32`
/// norms. A tensor of any other name or encoding — the published file's BF16 included — is refused.
fn gemma_embedding2_ud_q6_k_xl_q8_ple_tensor(name: &str, quantization: QuantizationType) -> bool {
    use QuantizationType::{Q6K, Q8_0};
    gemma_embedding2_tensor(name, quantization, |layer, suffix| match (layer, suffix) {
        (false, "token_embd.weight" | "output.weight") => Some(&[Q6K]),
        (false, "per_layer_model_proj.weight") => Some(&[Q8_0]),
        (
            true,
            "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_output.weight"
            | "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight",
        ) => Some(&[Q6K]),
        (true, "inp_gate.weight" | "proj.weight") => Some(&[Q8_0]),
        _ => None,
    })
}

/// **The tensors of the BF16 GGUF converted to `Q8_0`**: every matrix, the embedding and the
/// per-layer projection `Q8_0`; the host's `output.weight` widened to `F32`; `F32` norms. The
/// published BF16 tensors are refused: nothing resident reads them.
fn gemma_embedding2_bf16_q8_tensor(name: &str, quantization: QuantizationType) -> bool {
    use QuantizationType::{F32, Q8_0};
    gemma_embedding2_tensor(name, quantization, |layer, suffix| match (layer, suffix) {
        (false, "token_embd.weight" | "per_layer_model_proj.weight") => Some(&[Q8_0]),
        (false, "output.weight") => Some(&[F32]),
        (
            true,
            "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_output.weight"
            | "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight" | "inp_gate.weight"
            | "proj.weight",
        ) => Some(&[Q8_0]),
        _ => None,
    })
}

/// **The tensors of an MLX release converted exactly** (TF-P02-089): every matrix (the host's
/// `output.weight` included) as `I32` code words with `scales` and `biases` beside them, in the
/// scale dtype the release stores (`F32`, `F16` or `BF16`); the norms and the layer scalars `F32`.
fn gemma_embedding2_mlx_tensor(name: &str, quantization: QuantizationType) -> bool {
    let sidecar = matches!(
        quantization,
        QuantizationType::F32 | QuantizationType::F16 | QuantizationType::Bf16
    );
    let globals = ["token_embd", "per_layer_model_proj", "output"];
    let matrices = [
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_output",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
        "inp_gate",
        "proj",
    ];
    // a global matrix: `<module>.weight|scales|biases`
    if let Some((module, part)) = name.rsplit_once('.')
        && !name.starts_with("blk.")
        && globals.contains(&module)
    {
        return match part {
            "weight" => quantization == QuantizationType::I32,
            "scales" | "biases" => sidecar,
            _ => false,
        };
    }
    // the norms and the layer scalar are the validator's shared walk
    let Some(rest) = name.strip_prefix("blk.") else {
        return gemma_embedding2_tensor(name, quantization, |_, _| None);
    };
    let Some((ordinal, suffix)) = rest.split_once('.') else {
        return false;
    };
    // the canonical ordinal of one of the model's 24 layers, as the shared walk holds it
    if !ordinal
        .parse::<usize>()
        .is_ok_and(|index| index < 24 && index.to_string() == ordinal)
    {
        return false;
    }
    match suffix.rsplit_once('.') {
        Some((module, "weight")) if matrices.contains(&module) => {
            quantization == QuantizationType::I32
        }
        Some((module, "scales" | "biases")) if matrices.contains(&module) => sidecar,
        _ => gemma_embedding2_tensor(name, quantization, |_, _| None),
    }
}

fn gemma_embedding2_q8_tensor(name: &str, quantization: QuantizationType) -> bool {
    gemma_embedding2_tensor(name, quantization, |layer, suffix| match (layer, suffix) {
        (false, "token_embd.weight" | "per_layer_model_proj.weight" | "output.weight")
        | (
            true,
            "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_output.weight"
            | "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight" | "inp_gate.weight"
            | "proj.weight",
        ) => Some(&[QuantizationType::Q8_0]),
        _ => None,
    })
}

/// The names the two Gemma files share: the layer split (24 layers, canonical ordinals only) and
/// the `F32` norms and scalar; `matrix` answers a weight's encoding by (in a layer, suffix).
fn gemma_embedding2_tensor(
    name: &str,
    quantization: QuantizationType,
    matrix: impl Fn(bool, &str) -> Option<&'static [QuantizationType]>,
) -> bool {
    let (suffix, layer) = if let Some(rest) = name.strip_prefix("blk.") {
        let Some((ordinal, suffix)) = rest.split_once('.') else {
            return false;
        };
        let Ok(index) = ordinal.parse::<usize>() else {
            return false;
        };
        if index >= 24 || index.to_string() != ordinal {
            return false;
        }
        (suffix, true)
    } else {
        (name, false)
    };
    let expected: &[QuantizationType] = match (layer, suffix) {
        (false, "output_norm.weight" | "per_layer_proj_norm.weight")
        | (
            true,
            "attn_norm.weight"
            | "ffn_norm.weight"
            | "attn_q_norm.weight"
            | "attn_k_norm.weight"
            | "post_attention_norm.weight"
            | "post_ffw_norm.weight"
            | "post_norm.weight"
            | "layer_output_scale.weight",
        ) => &[QuantizationType::F32],
        _ => match matrix(layer, suffix) {
            Some(expected) => expected,
            None => return false,
        },
    };
    expected.contains(&quantization)
}

/// Qwen 3.8 27B carries two block layouts in one file. Every fourth block is gated full attention
/// and holds `attn_q`, `attn_k`, `attn_v`, their per-head norms and a gated output; every other
/// block is a gated linear recurrence and holds a fused `attn_qkv`, a causal convolution, the
/// recurrence coefficients and its own output. A block that carries tensors of both layouts, or
/// either layout in the wrong mix, is refused here rather than at the first dispatch.
fn qwen_38_tensor(name: &str, quantization: QuantizationType) -> bool {
    match name {
        "token_embd.weight" => quantization == QuantizationType::Q4K,
        "output_norm.weight" => quantization == QuantizationType::F32,
        "output.weight" => quantization == QuantizationType::Q6K,
        _ => match block_suffix(name) {
            Some(
                "attn_norm.weight"
                | "post_attention_norm.weight"
                | "attn_q_norm.weight"
                | "attn_k_norm.weight"
                | "ssm_norm.weight"
                | "ssm_conv1d.weight"
                | "ssm_a"
                | "ssm_dt.bias",
            ) => quantization == QuantizationType::F32,
            Some("ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight") => {
                quantization == QuantizationType::Q4K
            }
            Some("attn_output.weight") => quantization == QuantizationType::Q6K,
            Some(
                "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_qkv.weight"
                | "attn_gate.weight" | "ssm_out.weight" | "ssm_alpha.weight" | "ssm_beta.weight",
            ) => quantization == QuantizationType::Q8_0,
            _ => false,
        },
    }
}

/// **The stock `Q4_K_M` of Qwen 3.8 27B** (`lmstudio-community`), the file the Apple backend runs:
/// the hybrid block of the frozen file in llama.cpp's own mix — `Q4_K` embedding and feed-forward
/// matrices with `Q6_K` promotions of `attn_v`, `attn_qkv` and `ffn_down` in some blocks, a `Q6_K`
/// head, the recurrence projections `Q4_K` — plus block 64, the multi-token-prediction block: a
/// full attention and feed-forward block and four `nextn.*` tensors. A tensor of any other name or
/// encoding is refused.
fn qwen_38_stock_tensor(name: &str, quantization: QuantizationType) -> bool {
    let q4_or_q6 = matches!(quantization, QuantizationType::Q4K | QuantizationType::Q6K);
    match name {
        "token_embd.weight" => quantization == QuantizationType::Q4K,
        "output_norm.weight" => quantization == QuantizationType::F32,
        "output.weight" => quantization == QuantizationType::Q6K,
        _ => match block_suffix(name) {
            Some(
                "attn_norm.weight"
                | "post_attention_norm.weight"
                | "attn_q_norm.weight"
                | "attn_k_norm.weight"
                | "ssm_norm.weight"
                | "ssm_conv1d.weight"
                | "ssm_a"
                | "ssm_dt.bias"
                | "nextn.enorm.weight"
                | "nextn.hnorm.weight"
                | "nextn.shared_head_norm.weight",
            ) => quantization == QuantizationType::F32,
            Some(
                "attn_q.weight"
                | "attn_k.weight"
                | "attn_output.weight"
                | "attn_gate.weight"
                | "ffn_gate.weight"
                | "ffn_up.weight"
                | "ssm_out.weight"
                | "ssm_alpha.weight"
                | "ssm_beta.weight"
                | "nextn.eh_proj.weight",
            ) => quantization == QuantizationType::Q4K,
            Some("attn_v.weight" | "attn_qkv.weight" | "ffn_down.weight") => q4_or_q6,
            _ => false,
        },
    }
}

/// **Qwen 3.8 27B converted from AMD's Quark W4A4 export** (TF-P02-095): the `Q4_K_M` file's
/// names, every decoder matrix `MXFP4`, the embedding and the head `BF16`, every norm and recurrence
/// constant `F32`. A tensor of any other name or encoding is refused.
fn qwen_38_mxfp4_tensor(name: &str, quantization: QuantizationType) -> bool {
    match name {
        "token_embd.weight" | "output.weight" => quantization == QuantizationType::Bf16,
        "output_norm.weight" => quantization == QuantizationType::F32,
        _ => match block_suffix(name) {
            Some(
                "attn_norm.weight"
                | "post_attention_norm.weight"
                | "attn_q_norm.weight"
                | "attn_k_norm.weight"
                | "ssm_norm.weight"
                | "ssm_conv1d.weight"
                | "ssm_a"
                | "ssm_dt.bias",
            ) => quantization == QuantizationType::F32,
            Some(
                "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight" | "attn_output.weight"
                | "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_qkv.weight"
                | "attn_gate.weight" | "ssm_out.weight" | "ssm_alpha.weight" | "ssm_beta.weight",
            ) => quantization == QuantizationType::Mxfp4,
            _ => false,
        },
    }
}

/// **Qwen 3.8 27B converted from a compressed-tensors NVFP4 export** (TF-P02-139, ADR-0016
/// amendment of 2026-11-12, owner decision of 2026-11-13): the `Q4_K_M` file's names, each matrix in
/// the form its release stores it. A feed-forward matrix is `NVFP4` (beside its one-value `F32`
/// tensor scale `.scale` and activation scale `.input_scale`) or FP8 E4M3 codes carried as `I8`
/// beside their `BF16` channel scale `.weight_scale` (`fp8-e4m3-channel`); every attention and
/// recurrence projection and the head are the FP8 pair; the recurrence gates `ssm_alpha` and
/// `ssm_beta` and the embedding are `BF16` as released (owner rule of 2026-11-13: nothing is
/// re-quantized); every norm and recurrence
/// constant is `F32`. A tensor of any other name or encoding is refused; which feed-forward matrices
/// are NVFP4 is the frozen file's own, held by its SHA-256, and a codes tensor beside no channel
/// scale is refused by the manifest producer.
fn qwen_38_nvfp4_tensor(name: &str, quantization: QuantizationType) -> bool {
    match name {
        "token_embd.weight" => quantization == QuantizationType::Bf16,
        "output.weight" => quantization == QuantizationType::I8,
        "output.weight_scale" => quantization == QuantizationType::Bf16,
        "output_norm.weight" => quantization == QuantizationType::F32,
        _ => match block_suffix(name) {
            Some(
                "attn_norm.weight"
                | "post_attention_norm.weight"
                | "attn_q_norm.weight"
                | "attn_k_norm.weight"
                | "ssm_norm.weight"
                | "ssm_conv1d.weight"
                | "ssm_a"
                | "ssm_dt.bias"
                | "ffn_gate.scale"
                | "ffn_up.scale"
                | "ffn_down.scale"
                | "ffn_gate.input_scale"
                | "ffn_up.input_scale"
                | "ffn_down.input_scale",
            ) => quantization == QuantizationType::F32,
            Some("ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight") => {
                matches!(quantization, QuantizationType::Nvfp4 | QuantizationType::I8)
            }
            Some(
                "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_output.weight"
                | "attn_qkv.weight" | "attn_gate.weight" | "ssm_out.weight",
            ) => quantization == QuantizationType::I8,
            Some(
                "attn_q.weight_scale"
                | "attn_k.weight_scale"
                | "attn_v.weight_scale"
                | "attn_output.weight_scale"
                | "attn_qkv.weight_scale"
                | "attn_gate.weight_scale"
                | "ssm_out.weight_scale"
                | "ffn_gate.weight_scale"
                | "ffn_up.weight_scale"
                | "ffn_down.weight_scale",
            ) => quantization == QuantizationType::Bf16,
            Some("ssm_alpha.weight" | "ssm_beta.weight") => quantization == QuantizationType::Bf16,
            _ => false,
        },
    }
}

/// The small Qwen3.5 hybrids (ADR-0016 amendment of 2026-10-06): the 27B's two block layouts,
/// with the recurrence's fused input and output (`attn_qkv`, `ssm_out`) in `Q5_K`, its gates in
/// `Q8_0`, the rest `Q4_K` with `attn_v` and `ffn_down` promoted to `Q6_K` in some layers, and no
/// `output.weight`: the head is the `Q6_K` embedding. A tensor of any other name or encoding is
/// refused.
fn qwen35_small_tensor(name: &str, quantization: QuantizationType) -> bool {
    match name {
        "token_embd.weight" => quantization == QuantizationType::Q6K,
        "output_norm.weight" => quantization == QuantizationType::F32,
        _ => match block_suffix(name) {
            Some(
                "attn_norm.weight"
                | "post_attention_norm.weight"
                | "attn_q_norm.weight"
                | "attn_k_norm.weight"
                | "ssm_norm.weight"
                | "ssm_conv1d.weight"
                | "ssm_a"
                | "ssm_dt.bias",
            ) => quantization == QuantizationType::F32,
            Some(
                "attn_q.weight" | "attn_k.weight" | "attn_output.weight" | "attn_gate.weight"
                | "ffn_gate.weight" | "ffn_up.weight",
            ) => quantization == QuantizationType::Q4K,
            Some("attn_v.weight" | "ffn_down.weight") => {
                matches!(quantization, QuantizationType::Q4K | QuantizationType::Q6K)
            }
            Some("attn_qkv.weight" | "ssm_out.weight") => quantization == QuantizationType::Q5K,
            Some("ssm_alpha.weight" | "ssm_beta.weight") => quantization == QuantizationType::Q8_0,
            _ => false,
        },
    }
}

/// **OLMoE-1B-7B's block** (ADR-0066): dense attention with a norm over the whole projected query
/// and key (`attn_q_norm`, `attn_k_norm`, `F32`, one value per projected element), the router
/// `ffn_gate_inp` (`F32`) and the three **three-dimensional** expert tensors (`[in, out, experts]`:
/// `ffn_gate_exps` and `ffn_up_exps` `Q4_K`, `ffn_down_exps` `Q4_K` or promoted to `Q6_K`). The `Q4_K_M`
/// mix: the embedding `Q4_K`, `attn_v` `Q4_K` or `Q6_K`, the untied head `Q6_K`. A tensor of any
/// other name, rank or encoding is refused.
fn olmoe_tensor(name: &str, quantization: QuantizationType, rank: usize) -> bool {
    let expert = |ranked: usize| rank == ranked;
    match name {
        "token_embd.weight" => rank == 2 && quantization == QuantizationType::Q4K,
        "output.weight" => rank == 2 && quantization == QuantizationType::Q6K,
        "output_norm.weight" => rank == 1 && quantization == QuantizationType::F32,
        _ => match block_suffix(name) {
            Some(
                "attn_norm.weight" | "ffn_norm.weight" | "attn_q_norm.weight"
                | "attn_k_norm.weight",
            ) => rank == 1 && quantization == QuantizationType::F32,
            Some("ffn_gate_inp.weight") => rank == 2 && quantization == QuantizationType::F32,
            Some("attn_q.weight" | "attn_k.weight" | "attn_output.weight") => {
                rank == 2 && quantization == QuantizationType::Q4K
            }
            Some("attn_v.weight") => {
                rank == 2 && matches!(quantization, QuantizationType::Q4K | QuantizationType::Q6K)
            }
            Some("ffn_gate_exps.weight" | "ffn_up_exps.weight") => {
                expert(3) && quantization == QuantizationType::Q4K
            }
            Some("ffn_down_exps.weight") => {
                expert(3) && matches!(quantization, QuantizationType::Q4K | QuantizationType::Q6K)
            }
            _ => false,
        },
    }
}

/// Gemma 4 E2B's layers and the layers among them that own keys and values (the first 15 of 35).
const GEMMA4_E2B_LAYERS: (usize, usize) = (35, 15);
/// Gemma 4 E4B's layers and the layers among them that own keys and values (the first 24 of 42).
const GEMMA4_E4B_LAYERS: (usize, usize) = (42, 24);

/// **A Gemma 4 QAT `Q4_0` file, as published** (ADR-0016 amendment of 2026-12-02; E2B: 35 layers, the first 15 owning
/// keys and values; E4B, slice 9: 42 layers, the first 24 owning): the owning layers carry `attn_k`, `attn_v` and
/// `attn_k_norm`, every later layer reads an earlier layer's and carries none. Every matrix of every layer `Q4_0`, the
/// per-layer gate `inp_gate` and projection `proj` among them; the word table and the per-layer token table `Q6_K`; the
/// per-layer input projection `F16`; the norms, `layer_output_scale` and the full layers' `rope_freqs` `F32`. A tensor of
/// any other name, layer, rank or encoding is refused.
fn gemma4_qat_tensor(
    name: &str,
    quantization: QuantizationType,
    rank: usize,
    (layers, layers_owning_keys): (usize, usize),
) -> bool {
    use QuantizationType::{F16, F32, Q4_0, Q6K};
    let Some(rest) = name.strip_prefix("blk.") else {
        return match name {
            "token_embd.weight" | "per_layer_token_embd.weight" => rank == 2 && quantization == Q6K,
            "per_layer_model_proj.weight" => rank == 2 && quantization == F16,
            "output_norm.weight" | "per_layer_proj_norm.weight" | "rope_freqs.weight" => {
                rank == 1 && quantization == F32
            }
            _ => false,
        };
    };
    let Some((ordinal, suffix)) = rest.split_once('.') else {
        return false;
    };
    let Ok(layer) = ordinal.parse::<usize>() else {
        return false;
    };
    if layer >= layers || layer.to_string() != ordinal {
        return false;
    }
    let owns_keys = layer < layers_owning_keys;
    match suffix {
        "attn_norm.weight"
        | "attn_q_norm.weight"
        | "post_attention_norm.weight"
        | "ffn_norm.weight"
        | "post_ffw_norm.weight"
        | "post_norm.weight"
        | "layer_output_scale.weight" => rank == 1 && quantization == F32,
        "attn_k_norm.weight" => owns_keys && rank == 1 && quantization == F32,
        "attn_q.weight" | "attn_output.weight" | "ffn_gate.weight" | "ffn_up.weight"
        | "ffn_down.weight" | "inp_gate.weight" | "proj.weight" => {
            rank == 2 && quantization == Q4_0
        }
        "attn_k.weight" | "attn_v.weight" => owns_keys && rank == 2 && quantization == Q4_0,
        _ => false,
    }
}

/// The dense `qwen3` block of the two encoder identities (TF-P02-079): per-head query and key
/// norms, no separate head — the file carries no `output.weight`, so the head is the embedding — and
/// the `Q5_K_M` mix, in which `attn_v`, `ffn_down` and some `attn_output` blocks are promoted to
/// `Q6_K`. A tensor of any other name or encoding is refused.
fn qwen3_dense_tensor(name: &str, quantization: QuantizationType) -> bool {
    match name {
        "token_embd.weight" => quantization == QuantizationType::Q6K,
        "output_norm.weight" => quantization == QuantizationType::F32,
        _ => match block_suffix(name) {
            Some(
                "attn_norm.weight" | "ffn_norm.weight" | "attn_q_norm.weight"
                | "attn_k_norm.weight",
            ) => quantization == QuantizationType::F32,
            Some("attn_q.weight" | "attn_k.weight" | "ffn_gate.weight" | "ffn_up.weight") => {
                quantization == QuantizationType::Q5K
            }
            Some("attn_v.weight" | "attn_output.weight" | "ffn_down.weight") => {
                matches!(quantization, QuantizationType::Q5K | QuantizationType::Q6K)
            }
            _ => false,
        },
    }
}

/// The dense `qwen3` block **converted from a pinned safetensors release** (TF-P02-079 slice 4): the
/// same names as [`qwen3_dense_tensor`], every weight matrix and the tied embedding in the one
/// `matrix` encoding the profile names (`Q8_0`, or `BF16` as released for the 4B reranker's twin)
/// and every norm `F32`, no separate head; a listwise reranker's file also carries its projector's
/// two matrices as `F32`, for the host. A tensor of any other name or encoding is refused, so a
/// `Q8_0` matrix in a `BF16` profile is not that profile's file.
fn qwen3_converted_tensor(
    name: &str,
    quantization: QuantizationType,
    matrix: QuantizationType,
    listwise: bool,
) -> bool {
    match name {
        "projector.0.weight" | "projector.2.weight" => {
            listwise && quantization == QuantizationType::F32
        }
        "token_embd.weight" => quantization == matrix,
        "output_norm.weight" => quantization == QuantizationType::F32,
        _ => match block_suffix(name) {
            Some(
                "attn_norm.weight" | "ffn_norm.weight" | "attn_q_norm.weight"
                | "attn_k_norm.weight",
            ) => quantization == QuantizationType::F32,
            Some(
                "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_output.weight"
                | "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight",
            ) => quantization == matrix,
            _ => false,
        },
    }
}

/// **The dense `qwen3` block converted exactly from an MLX release** (ADR-0016 amendment of
/// 2026-10-07, MLX serving): every matrix, the embedding and tied head included, is three tensors —
/// its MLX code words as `I32` (`.weight`) and its scales and biases (`.scales`, `.biases`) in the
/// file's own `F32`, `F16` or `BF16` — and every norm `F32`. Whether a matrix's three agree, and
/// what setting they declare, is the resident codec's to check.
fn qwen3_affine_tensor(name: &str, quantization: QuantizationType) -> bool {
    let sidecar = matches!(
        quantization,
        QuantizationType::F32 | QuantizationType::F16 | QuantizationType::Bf16
    );
    match name {
        "token_embd.weight" => quantization == QuantizationType::I32,
        "token_embd.scales" | "token_embd.biases" => sidecar,
        "output_norm.weight" => quantization == QuantizationType::F32,
        _ => match block_suffix(name) {
            Some(
                "attn_norm.weight" | "ffn_norm.weight" | "attn_q_norm.weight"
                | "attn_k_norm.weight",
            ) => quantization == QuantizationType::F32,
            Some(suffix) => {
                let matrix = [
                    "attn_q",
                    "attn_k",
                    "attn_v",
                    "attn_output",
                    "ffn_gate",
                    "ffn_up",
                    "ffn_down",
                ];
                match suffix.rsplit_once('.') {
                    Some((module, "weight")) if matrix.contains(&module) => {
                        quantization == QuantizationType::I32
                    }
                    Some((module, "scales" | "biases")) if matrix.contains(&module) => sidecar,
                    _ => false,
                }
            }
            None => false,
        },
    }
}

/// **A converted Llama bidirectional encoder's tensors** (Nemotron, TF-P02-079): every matrix
/// `Q8_0`, the norms and the Llama-3 rotary divisors (`rope_freqs.weight`, llama.cpp's name) `F32`,
/// no per-head norms, and for the reranker a one-row score head the host reads as `F32`.
fn llama_bidirectional_q8_tensor(
    name: &str,
    quantization: QuantizationType,
    score_head: bool,
) -> bool {
    match name {
        "cls.output.weight" => score_head && quantization == QuantizationType::F32,
        "rope_freqs.weight" | "output_norm.weight" => quantization == QuantizationType::F32,
        "token_embd.weight" => quantization == QuantizationType::Q8_0,
        _ => match block_suffix(name) {
            Some("attn_norm.weight" | "ffn_norm.weight") => quantization == QuantizationType::F32,
            Some(
                "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_output.weight"
                | "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight",
            ) => quantization == QuantizationType::Q8_0,
            _ => false,
        },
    }
}

fn bielik_tensor(name: &str, quantization: QuantizationType) -> bool {
    match name {
        "token_embd.weight" => quantization == QuantizationType::Q4K,
        "output_norm.weight" => quantization == QuantizationType::F32,
        "output.weight" => quantization == QuantizationType::Q6K,
        _ => match block_suffix(name) {
            Some("attn_norm.weight" | "ffn_norm.weight") => quantization == QuantizationType::F32,
            Some(
                "attn_q.weight" | "attn_k.weight" | "attn_output.weight" | "ffn_gate.weight"
                | "ffn_up.weight",
            ) => quantization == QuantizationType::Q4K,
            Some("attn_v.weight" | "ffn_down.weight") => {
                matches!(quantization, QuantizationType::Q4K | QuantizationType::Q6K)
            }
            _ => false,
        },
    }
}

fn qwen_tensor(name: &str, quantization: QuantizationType) -> bool {
    match name {
        "token_embd.weight" | "output.weight" => quantization == QuantizationType::Q8_0,
        "output_norm.weight" => quantization == QuantizationType::F32,
        _ => match block_suffix(name) {
            Some(
                "attn_norm.weight"
                | "attn_q_norm.weight"
                | "attn_k_norm.weight"
                | "post_attention_norm.weight"
                | "ssm_a"
                | "ssm_conv1d.weight"
                | "ssm_dt.bias"
                | "ssm_norm.weight"
                | "attn_q.input_scale"
                | "attn_q.scale"
                | "attn_k.input_scale"
                | "attn_k.scale"
                | "attn_v.input_scale"
                | "attn_v.scale"
                | "attn_output.input_scale"
                | "attn_output.scale"
                | "ffn_gate.input_scale"
                | "ffn_gate.scale"
                | "ffn_up.input_scale"
                | "ffn_up.scale"
                | "ffn_down.input_scale"
                | "ffn_down.scale"
                | "nextn.enorm.weight"
                | "nextn.hnorm.weight"
                | "nextn.shared_head_norm.weight",
            ) => quantization == QuantizationType::F32,
            Some(
                "attn_qkv.weight" | "attn_q.weight" | "attn_k.weight" | "attn_v.weight"
                | "attn_output.weight" | "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight",
            ) => quantization == QuantizationType::Nvfp4,
            Some(
                "attn_gate.weight"
                | "ssm_alpha.weight"
                | "ssm_beta.weight"
                | "ssm_out.weight"
                | "nextn.eh_proj.weight",
            ) => quantization == QuantizationType::Q8_0,
            _ => false,
        },
    }
}

fn block_suffix(name: &str) -> Option<&str> {
    let rest = name.strip_prefix("blk.")?;
    let (index, suffix) = rest.split_once('.')?;
    if index.is_empty() || !index.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    Some(suffix)
}

/// `Eq` is deliberately absent: two variants carry the rotary frequency base, and the comparison
/// this type reports on is an exact bit-pattern check rather than a total order over floats.
#[derive(Clone, Debug, PartialEq)]
pub enum ProfileError {
    IdentityMismatch,
    ArchitectureMismatch,
    UnexpectedTensor {
        name: String,
        quantization: QuantizationType,
    },
    RopeFrequencyBaseMissing {
        key: &'static str,
    },
    RopeFrequencyBaseMismatch {
        key: &'static str,
        expected: f32,
        actual: f32,
    },
    RmsNormEpsilonMissing {
        key: &'static str,
    },
    RmsNormEpsilonMismatch {
        key: &'static str,
        expected: f32,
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

    /// **The 4B reranker's twins differ only in their matrices' encoding**: the `BF16` profile admits every matrix
    /// and the tied embedding `BF16` and every norm `F32`, and refuses a `Q8_0` matrix or embedding, a `BF16` norm,
    /// a separate head and a projector; the `Q8_0` profile refuses the `BF16` matrices back.
    #[test]
    fn a_bf16_reranker_refuses_a_q8_0_matrix() {
        use QuantizationType::{Bf16, F16, F32, Q8_0};
        let bf16 = |name, quantization| qwen3_converted_tensor(name, quantization, Bf16, false);
        let q8 = |name, quantization| qwen3_converted_tensor(name, quantization, Q8_0, false);
        for name in [
            "token_embd.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.17.attn_v.weight",
            "blk.35.attn_output.weight",
            "blk.35.ffn_gate.weight",
            "blk.35.ffn_up.weight",
            "blk.35.ffn_down.weight",
        ] {
            assert!(bf16(name, Bf16), "{name}");
            assert!(
                !bf16(name, Q8_0),
                "{name}: a Q8_0 matrix in the BF16 profile"
            );
            assert!(!bf16(name, F16), "{name}");
            assert!(q8(name, Q8_0), "{name}");
            assert!(!q8(name, Bf16), "{name}: a BF16 matrix in the Q8_0 profile");
        }
        for name in [
            "output_norm.weight",
            "blk.0.attn_norm.weight",
            "blk.0.ffn_norm.weight",
            "blk.0.attn_q_norm.weight",
            "blk.0.attn_k_norm.weight",
        ] {
            assert!(bf16(name, F32), "{name}");
            assert!(!bf16(name, Bf16), "{name}: a norm stays F32");
        }
        for name in ["output.weight", "projector.0.weight", "blk.0.attn_q.bias"] {
            assert!(!bf16(name, Bf16) && !bf16(name, F32), "{name}");
        }
    }

    /// **Gemma 4 E2B's QAT file, tensor by tensor** (ADR-0016 amendment of 2026-12-02): the first 15 layers own
    /// keys and values and the last 20 carry none; every layer matrix is `Q4_0`, the two token tables `Q6_K`, the
    /// per-layer projection `F16`, the norms and scalars `F32`, each at its rank.
    #[test]
    fn gemma4_e2b_admits_the_published_mix_and_no_keys_past_layer_fifteen() {
        use QuantizationType::{F16, F32, Q4_0, Q4K, Q6K, Q8_0};
        for (name, quantization, rank) in [
            ("token_embd.weight", Q6K, 2),
            ("per_layer_token_embd.weight", Q6K, 2),
            ("per_layer_model_proj.weight", F16, 2),
            ("per_layer_proj_norm.weight", F32, 1),
            ("rope_freqs.weight", F32, 1),
            ("output_norm.weight", F32, 1),
            ("blk.0.attn_k.weight", Q4_0, 2),
            ("blk.14.attn_v.weight", Q4_0, 2),
            ("blk.14.attn_k_norm.weight", F32, 1),
            ("blk.34.attn_q.weight", Q4_0, 2),
            ("blk.34.inp_gate.weight", Q4_0, 2),
            ("blk.34.proj.weight", Q4_0, 2),
            ("blk.34.layer_output_scale.weight", F32, 1),
        ] {
            assert!(
                gemma4_qat_tensor(name, quantization, rank, GEMMA4_E2B_LAYERS),
                "{name}"
            );
        }
        for (name, quantization, rank) in [
            // the shared layers write no keys or values
            ("blk.15.attn_k.weight", Q4_0, 2),
            ("blk.34.attn_v.weight", Q4_0, 2),
            ("blk.20.attn_k_norm.weight", F32, 1),
            // past the last layer, a padded ordinal, another encoding or rank, an untied head
            ("blk.35.attn_q.weight", Q4_0, 2),
            ("blk.01.attn_q.weight", Q4_0, 2),
            ("blk.3.ffn_up.weight", Q4K, 2),
            ("blk.3.proj.weight", Q8_0, 2),
            ("token_embd.weight", Q4_0, 2),
            ("blk.3.attn_norm.weight", F32, 2),
            ("output.weight", Q6K, 2),
        ] {
            assert!(
                !gemma4_qat_tensor(name, quantization, rank, GEMMA4_E2B_LAYERS),
                "{name}"
            );
        }
    }

    /// **Gemma 4 E4B's QAT file, tensor by tensor** (slice 9): E2B's mix over 42 layers, the first 24 owning keys and
    /// values (the shared layers read layers 22 and 23).
    #[test]
    fn gemma4_e4b_admits_the_published_mix_and_no_keys_past_layer_twenty_four() {
        use QuantizationType::{F32, Q4_0};
        for (name, quantization, rank) in [
            ("blk.23.attn_k.weight", Q4_0, 2),
            ("blk.23.attn_k_norm.weight", F32, 1),
            ("blk.41.ffn_down.weight", Q4_0, 2),
            ("blk.41.layer_output_scale.weight", F32, 1),
        ] {
            assert!(
                gemma4_qat_tensor(name, quantization, rank, GEMMA4_E4B_LAYERS),
                "{name}"
            );
        }
        for (name, quantization, rank) in [
            ("blk.24.attn_k.weight", Q4_0, 2),
            ("blk.41.attn_v.weight", Q4_0, 2),
            ("blk.42.attn_q.weight", Q4_0, 2),
        ] {
            assert!(
                !gemma4_qat_tensor(name, quantization, rank, GEMMA4_E4B_LAYERS),
                "{name}"
            );
        }
    }

    /// **The `UD-Q4_K_XL` mix is exactly the published one**: `Q4_K` for the embedding and every
    /// attention and feed-forward matrix, `Q5_K` for the per-layer input projection, `Q6_K` for the
    /// host's `output.weight`, `Q8_0` for the per-layer gate and projection, `F32` for the norms.
    ///
    /// **Mutation caught:** a role widened to a neighbouring K-quant (the `Q5_K` file's mix
    /// accepted under this identity), the `Q8_0` canonical file's types accepted, or a norm that
    /// is not `F32`.
    #[test]
    fn the_ud_q4_k_xl_mix_is_the_published_one_and_no_other() {
        let accepts = |name, quantization| gemma_embedding2_ud_q4_k_xl_tensor(name, quantization);
        for (name, quantization) in [
            ("token_embd.weight", QuantizationType::Q4K),
            ("per_layer_model_proj.weight", QuantizationType::Q5K),
            ("output.weight", QuantizationType::Q6K),
            ("blk.0.attn_q.weight", QuantizationType::Q4K),
            ("blk.11.attn_v.weight", QuantizationType::Q4K),
            ("blk.23.ffn_down.weight", QuantizationType::Q4K),
            ("blk.5.inp_gate.weight", QuantizationType::Q8_0),
            ("blk.5.proj.weight", QuantizationType::Q8_0),
            ("blk.5.attn_k_norm.weight", QuantizationType::F32),
            ("output_norm.weight", QuantizationType::F32),
        ] {
            assert!(accepts(name, quantization), "{name}");
        }
        for (name, quantization) in [
            // the neighbouring files' mixes
            ("token_embd.weight", QuantizationType::Q5K),
            ("token_embd.weight", QuantizationType::Q6K),
            ("blk.0.attn_v.weight", QuantizationType::Q6K),
            ("blk.0.ffn_down.weight", QuantizationType::Q5K),
            ("per_layer_model_proj.weight", QuantizationType::Bf16),
            ("per_layer_model_proj.weight", QuantizationType::Q6K),
            // the canonical Q8_0 file's types
            ("token_embd.weight", QuantizationType::Q8_0),
            ("blk.0.attn_q.weight", QuantizationType::Q8_0),
            ("output.weight", QuantizationType::Q8_0),
            // a norm or the layer scalar that is not F32, and a name the model has not
            ("blk.0.attn_norm.weight", QuantizationType::Q8_0),
            ("blk.0.layer_output_scale.weight", QuantizationType::Bf16),
            ("blk.24.attn_q.weight", QuantizationType::Q4K),
            ("blk.0.ssm_a", QuantizationType::F32),
        ] {
            assert!(!accepts(name, quantization), "{name} {quantization:?}");
        }
        // and the canonical Q8_0 file's validator is unchanged by the shared walk
        assert!(gemma_embedding2_q8_tensor(
            "token_embd.weight",
            QuantizationType::Q8_0
        ));
        assert!(!gemma_embedding2_q8_tensor(
            "token_embd.weight",
            QuantizationType::Q4K
        ));
    }

    /// **The `UD-Q5_K_XL` mix is the published one**: `Q5_K` roles, `Q6_K` allowed for a layer's
    /// `attn_v` and `ffn_down` and for the per-layer projection and the head.
    ///
    /// **Mutation caught:** the `Q6_K` allowance widened to another role, or the `Q4_K` file's mix
    /// accepted here.
    #[test]
    fn the_ud_q5_k_xl_mix_is_the_published_one_and_no_other() {
        let accepts = |name, quantization| gemma_embedding2_ud_q5_k_xl_tensor(name, quantization);
        for (name, quantization) in [
            ("token_embd.weight", QuantizationType::Q5K),
            ("per_layer_model_proj.weight", QuantizationType::Q6K),
            ("output.weight", QuantizationType::Q6K),
            ("blk.3.attn_q.weight", QuantizationType::Q5K),
            ("blk.3.attn_v.weight", QuantizationType::Q5K),
            ("blk.3.attn_v.weight", QuantizationType::Q6K),
            ("blk.9.ffn_down.weight", QuantizationType::Q6K),
            ("blk.9.ffn_down.weight", QuantizationType::Q5K),
            ("blk.9.proj.weight", QuantizationType::Q8_0),
            ("blk.9.ffn_norm.weight", QuantizationType::F32),
        ] {
            assert!(accepts(name, quantization), "{name} {quantization:?}");
        }
        for (name, quantization) in [
            ("token_embd.weight", QuantizationType::Q4K),
            ("token_embd.weight", QuantizationType::Q6K),
            ("blk.3.attn_q.weight", QuantizationType::Q6K),
            ("blk.3.attn_output.weight", QuantizationType::Q6K),
            ("blk.3.ffn_gate.weight", QuantizationType::Q4K),
            ("per_layer_model_proj.weight", QuantizationType::Q5K),
            ("per_layer_model_proj.weight", QuantizationType::Bf16),
            ("blk.24.attn_v.weight", QuantizationType::Q6K),
            ("blk.3.inp_gate.weight", QuantizationType::Q5K),
            ("blk.3.attn_norm.weight", QuantizationType::Q6K),
        ] {
            assert!(!accepts(name, quantization), "{name} {quantization:?}");
        }
    }

    /// **An MLX Gemma file is three tensors a matrix and nothing else**: `I32` code words with
    /// `scales` and `biases` in a scale dtype (the host's `output` included), `F32` norms.
    ///
    /// **Mutation caught:** a matrix's codes accepted as `Q8_0`, a sidecar of a norm, or a name
    /// outside the model's roles.
    #[test]
    fn the_mlx_gemma_mix_is_three_tensors_a_matrix_and_no_other() {
        let accepts = |name, quantization| gemma_embedding2_mlx_tensor(name, quantization);
        for (name, quantization) in [
            ("token_embd.weight", QuantizationType::I32),
            ("token_embd.scales", QuantizationType::Bf16),
            ("token_embd.biases", QuantizationType::F16),
            ("per_layer_model_proj.weight", QuantizationType::I32),
            ("per_layer_model_proj.scales", QuantizationType::F32),
            ("output.weight", QuantizationType::I32),
            ("output.biases", QuantizationType::Bf16),
            ("blk.7.attn_q.weight", QuantizationType::I32),
            ("blk.7.ffn_down.scales", QuantizationType::Bf16),
            ("blk.7.inp_gate.biases", QuantizationType::Bf16),
            ("blk.7.proj.weight", QuantizationType::I32),
            ("blk.7.attn_norm.weight", QuantizationType::F32),
            ("blk.7.layer_output_scale.weight", QuantizationType::F32),
            ("output_norm.weight", QuantizationType::F32),
            ("per_layer_proj_norm.weight", QuantizationType::F32),
        ] {
            assert!(accepts(name, quantization), "{name} {quantization:?}");
        }
        for (name, quantization) in [
            ("token_embd.weight", QuantizationType::Q8_0),
            ("blk.7.attn_q.weight", QuantizationType::Q4K),
            ("blk.7.attn_q.scales", QuantizationType::I32),
            ("blk.7.attn_norm.scales", QuantizationType::Bf16),
            ("blk.7.attn_norm.weight", QuantizationType::Bf16),
            ("output_norm.scales", QuantizationType::Bf16),
            ("blk.24.attn_q.weight", QuantizationType::I32),
            ("blk.7.ssm_a.weight", QuantizationType::I32),
            ("projector.0.weight", QuantizationType::I32),
        ] {
            assert!(!accepts(name, quantization), "{name} {quantization:?}");
        }
    }

    /// **The Qwen 3.8 NVFP4 file holds each matrix as its release stores it** (owner decision of
    /// 2026-11-13): the FP8 matrices as `I8` codes beside a `BF16` channel scale, the NVFP4 ones
    /// beside two `F32` scales, the 16-bit ones `BF16`. No tensor of the file is `Q8_0`, so the old
    /// file's `Q8_0` matrices are refused and the one name keeps one layout.
    #[test]
    fn the_qwen38_nvfp4_file_keeps_each_release_form() {
        use QuantizationType::{Bf16, F32, I8, Nvfp4, Q8_0};
        for (name, quantization) in [
            ("token_embd.weight", Bf16),
            ("output.weight", I8),
            ("output.weight_scale", Bf16),
            ("blk.3.attn_q.weight", I8),
            ("blk.3.attn_q.weight_scale", Bf16),
            ("blk.4.attn_qkv.weight", I8),
            ("blk.4.attn_gate.weight_scale", Bf16),
            ("blk.4.ssm_out.weight", I8),
            ("blk.4.ssm_alpha.weight", Bf16),
            ("blk.0.ffn_up.weight", Nvfp4),
            ("blk.0.ffn_up.scale", F32),
            ("blk.0.ffn_up.input_scale", F32),
            ("blk.60.ffn_down.weight", I8),
            ("blk.60.ffn_down.weight_scale", Bf16),
            ("blk.4.ssm_a", F32),
        ] {
            assert!(qwen_38_nvfp4_tensor(name, quantization), "{name}");
        }
        for (name, quantization) in [
            ("output.weight", Q8_0),
            ("blk.3.attn_q.weight", Q8_0),
            ("blk.3.attn_q.weight", Nvfp4),
            ("blk.4.attn_qkv.weight", Q8_0),
            ("blk.3.attn_q.weight_scale", F32),
            ("blk.3.attn_q.scale", F32),
            ("blk.4.ssm_alpha.weight", I8),
            ("blk.4.ssm_alpha.weight", Q8_0),
            ("token_embd.weight", I8),
            ("token_embd.weight", Q8_0),
            ("blk.0.ffn_up.weight", Q8_0),
            ("blk.0.ffn_up.input_scale", Bf16),
        ] {
            assert!(!qwen_38_nvfp4_tensor(name, quantization), "{name}");
        }
    }

    /// The stock Qwen 3.5 0.8B and 4B `Q4_K_M` files keep the recurrence gates `ssm_alpha` and
    /// `ssm_beta` in `Q8_0`. **Mutation caught:** the NVFP4 release's BF16 gate rule copied into
    /// the small hybrids' table refused every stock file (2026-11-13, 203c4fa88).
    #[test]
    fn the_small_qwen35_hybrids_keep_their_q8_0_recurrence_gates() {
        use QuantizationType::{Bf16, Q8_0};
        for name in ["blk.0.ssm_alpha.weight", "blk.0.ssm_beta.weight"] {
            assert!(qwen35_small_tensor(name, Q8_0), "{name}");
            assert!(!qwen35_small_tensor(name, Bf16), "{name}");
        }
    }

    #[test]
    fn gemma_first_cell_refuses_foreign_roles_types_and_namespaces() {
        for name in [
            "token_embd.weight",
            "per_layer_model_proj.weight",
            "output.weight",
            "blk.0.inp_gate.weight",
            "blk.23.proj.weight",
        ] {
            assert!(gemma_embedding2_q8_tensor(name, QuantizationType::Q8_0));
            assert!(!gemma_embedding2_q8_tensor(name, QuantizationType::Bf16));
        }
        for name in [
            "per_layer_proj_norm.weight",
            "blk.5.attn_q_norm.weight",
            "blk.17.layer_output_scale.weight",
        ] {
            assert!(gemma_embedding2_q8_tensor(name, QuantizationType::F32));
            assert!(!gemma_embedding2_q8_tensor(name, QuantizationType::Q8_0));
        }
        for name in [
            "blk.24.proj.weight",
            "blk.00.proj.weight",
            "blk.-1.proj.weight",
            "blk.2.token_embd.weight",
            "blk.1.output.weight",
            "ffn_up.weight",
            "blk.2.ssm_a",
            "projector.0.weight",
        ] {
            assert!(
                !gemma_embedding2_q8_tensor(name, QuantizationType::Q8_0),
                "{name}"
            );
            assert!(
                !gemma_embedding2_q8_tensor(name, QuantizationType::F32),
                "{name}"
            );
        }
    }

    #[test]
    fn tensor_families_are_closed_per_profile() {
        assert!(bielik_tensor("blk.7.attn_v.weight", QuantizationType::Q6K));
        assert!(!bielik_tensor("blk.7.ssm_a", QuantizationType::F32));
        assert!(qwen_tensor("blk.3.attn_q.weight", QuantizationType::Nvfp4));
        assert!(!qwen_tensor("blk.3.attn_q.weight", QuantizationType::Q8_0));
        // The exact MLX form: code words as `I32`, the pairs in a float dtype, norms `F32`.
        assert!(qwen3_affine_tensor(
            "blk.3.attn_q.weight",
            QuantizationType::I32
        ));
        assert!(qwen3_affine_tensor(
            "blk.3.attn_q.scales",
            QuantizationType::Bf16
        ));
        assert!(qwen3_affine_tensor(
            "token_embd.biases",
            QuantizationType::F32
        ));
        assert!(qwen3_affine_tensor(
            "blk.3.attn_q_norm.weight",
            QuantizationType::F32
        ));
        assert!(!qwen3_affine_tensor(
            "blk.3.attn_q.weight",
            QuantizationType::Q8_0
        ));
        assert!(!qwen3_affine_tensor(
            "blk.3.attn_q.scales",
            QuantizationType::I32
        ));
        assert!(!qwen3_affine_tensor(
            "blk.3.attn_norm.scales",
            QuantizationType::F32
        ));
        assert!(!qwen3_affine_tensor("output.weight", QuantizationType::I32));
        assert!(!qwen_tensor("blk.x.attn_q.weight", QuantizationType::Nvfp4));
    }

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

    #[test]
    fn the_rotary_base_is_read_from_the_file_when_it_is_the_declared_one() {
        let profile = FrozenModelProfile::BielikQ4Km;
        let document = document_declaring(profile.rope_frequency_base_key(), Some(1_000_000.0));
        assert_eq!(
            frozen_rope_frequency_base(document.document(), profile).expect("declared base"),
            1_000_000.0
        );
    }

    /// The defect this admission check exists for: the serving path built Bielik's rotary table
    /// from `500_000.0` while the file said `1_000_000.0`. Half the declared base is refused here,
    /// before a single byte of payload is mapped.
    #[test]
    fn half_the_declared_rotary_base_is_refused() {
        let profile = FrozenModelProfile::BielikQ4Km;
        let document = document_declaring(profile.rope_frequency_base_key(), Some(500_000.0));
        assert!(matches!(
            frozen_rope_frequency_base(document.document(), profile),
            Err(ProfileError::RopeFrequencyBaseMismatch {
                key: "llama.rope.freq_base",
                expected,
                actual,
            }) if expected == 1_000_000.0 && actual == 500_000.0
        ));
    }

    #[test]
    fn a_missing_rotary_base_is_refused_rather_than_defaulted() {
        let profile = FrozenModelProfile::BielikQ4Km;
        let document = document_declaring(profile.rope_frequency_base_key(), None);
        assert!(matches!(
            frozen_rope_frequency_base(document.document(), profile),
            Err(ProfileError::RopeFrequencyBaseMissing {
                key: "llama.rope.freq_base"
            })
        ));
    }

    /// The two families carry the value under different keys and at different magnitudes, so a
    /// profile read with the other family's key finds nothing and is refused.
    #[test]
    fn the_two_families_do_not_share_a_rotary_key_or_a_magnitude() {
        assert_ne!(
            FrozenModelProfile::BielikQ4Km.rope_frequency_base_key(),
            FrozenModelProfile::Qwen3827BQ4Km.rope_frequency_base_key()
        );
        assert_eq!(
            FrozenModelProfile::Qwen3827BQ4Km.rope_frequency_base(),
            10_000_000.0
        );
        let qwen = FrozenModelProfile::Qwen3827BQ4Km;
        let document = document_declaring(
            FrozenModelProfile::BielikQ4Km.rope_frequency_base_key(),
            Some(1_000_000.0),
        );
        assert!(matches!(
            frozen_rope_frequency_base(document.document(), qwen),
            Err(ProfileError::RopeFrequencyBaseMissing { .. })
        ));
    }
}
