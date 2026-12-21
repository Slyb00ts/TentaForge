// =============================================================================
// File: shape.rs
// Description: Reading a model's declared shape out of its own metadata, under the architecture prefix its family names. The shape itself is `tenta_core_types::ModelShape`; this is the half that knows GGUF.
// Example: let shape = read_shape(&document, ModelFamily::Qwen35Hybrid)?;
// =============================================================================

use crate::gguf::{GgufMetadata, MetadataValue};
use tenta_core_types::{ModelFamily, ModelShape, RecurrenceShape};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShapeError {
    /// A key the shape needs is missing, or carries a type the shape cannot read.
    Missing(String),
    /// Two declarations of the same fact disagree.
    Inconsistent(&'static str),
    /// A key of another family's geometry (a recurrence, prediction blocks, routed experts) that this family's file
    /// must not declare (ADR-0070): read, it would turn the file into a shape its tensors were never checked against.
    Foreign(String),
}

impl std::fmt::Display for ShapeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing(key) => write!(formatter, "{key} is missing or has the wrong type"),
            Self::Inconsistent(what) => write!(formatter, "the model declares {what}"),
            Self::Foreign(key) => write!(
                formatter,
                "{key} belongs to another family's geometry; this family's file declares none"
            ),
        }
    }
}

impl std::error::Error for ShapeError {}

fn unsigned(document: &dyn GgufMetadata, key: &str) -> Result<usize, ShapeError> {
    match document.metadata(key) {
        Some(MetadataValue::Unsigned(value)) => {
            usize::try_from(*value).map_err(|_| ShapeError::Missing(key.to_owned()))
        }
        _ => Err(ShapeError::Missing(key.to_owned())),
    }
}

fn optional_unsigned(document: &dyn GgufMetadata, key: &str) -> Result<Option<usize>, ShapeError> {
    match document.metadata(key) {
        None => Ok(None),
        Some(_) => unsigned(document, key).map(Some),
    }
}

fn floating(document: &dyn GgufMetadata, key: &str) -> Result<f32, ShapeError> {
    match document.metadata(key) {
        Some(value) => value
            .as_f64()
            .map(|value| value as f32)
            .ok_or_else(|| ShapeError::Missing(key.to_owned())),
        _ => Err(ShapeError::Missing(key.to_owned())),
    }
}

fn gemma_full_kv_heads(document: &dyn GgufMetadata) -> Result<usize, ShapeError> {
    let key = |suffix: &str| format!("gemma-embedding2.{suffix}");
    let Some(crate::MetadataArray::Int32(heads)) = document.array(&key("attention.head_count_kv"))
    else {
        return Err(ShapeError::Missing(key("attention.head_count_kv")));
    };
    let Some(crate::MetadataArray::Bool(pattern)) =
        document.array(&key("attention.sliding_window_pattern"))
    else {
        return Err(ShapeError::Missing(key("attention.sliding_window_pattern")));
    };
    if heads.len() != 24
        || pattern.len() != 24
        || heads
            .iter()
            .zip(pattern)
            .enumerate()
            .any(|(ordinal, (heads, sliding))| {
                let full = [5, 11, 17, 23].contains(&ordinal);
                *heads != if full { 1 } else { 2 } || *sliding == full
            })
    {
        return Err(ShapeError::Inconsistent(
            "a Gemma attention schedule outside the frozen geometry",
        ));
    }
    for (suffix, expected) in [
        ("attention.key_length_swa", 256),
        ("attention.value_length_swa", 256),
        ("rope.dimension_count_swa", 256),
        ("attention.sliding_window", 1024),
        ("attention.shared_kv_layers", 0),
        ("embedding_length_per_layer_input", 512),
        ("embedding_length_out", 768),
        ("pooling_type", 1),
    ] {
        if unsigned(document, &key(suffix))? != expected {
            return Err(ShapeError::Inconsistent(
                "a Gemma local attention or output declaration outside the frozen geometry",
            ));
        }
    }
    if floating(document, &key("rope.freq_base_swa"))?.to_bits() != 10_000_f32.to_bits()
        || !matches!(
            document.metadata(&key("attention.causal")),
            Some(MetadataValue::Bool(false))
        )
    {
        return Err(ShapeError::Inconsistent(
            "a Gemma rotary base or causal mask outside the frozen geometry",
        ));
    }
    Ok(1)
}

/// **The residual-stream block a file declares** (ABI 47, ADR-0068 section 13.1): present exactly
/// when `<arch>.stream.present` is one, then every word of the block under `<arch>.stream.`, as the
/// Flash-Next converter writes them; absent or zero is none, anything else is refused, as is a
/// count of zero, indexer key heads that do not divide its heads, and a table layer or drafter
/// that is not below the decoder layers.
fn read_stream(
    document: &dyn GgufMetadata,
    key: &dyn Fn(&str) -> String,
    layers: usize,
) -> Result<Option<tenta_core_types::StreamShape>, ShapeError> {
    match optional_unsigned(document, &key("stream.present"))? {
        None | Some(0) => return Ok(None),
        Some(1) => {}
        Some(_) => {
            return Err(ShapeError::Inconsistent("a stream presence flag past one"));
        }
    }
    let word = |name: &str| unsigned(document, &key(&format!("stream.{name}")));
    let stream = tenta_core_types::StreamShape {
        branches: word("branches")?,
        branch_rank: word("branch_rank")?,
        index_heads: word("index_heads")?,
        index_kv_heads: word("index_kv_heads")?,
        index_head_dim: word("index_head_dim")?,
        index_budget: word("index_budget")?,
        index_block: word("index_block")?,
        table_layer: word("table_layer")?,
        table_rows: word("table_rows")?,
        table_width: word("table_width")?,
        table_heads: word("table_heads")?,
        table_conv_kernel: word("table_conv_kernel")?,
        table_conv_dilation: word("table_conv_dilation")?,
        draft_layers: word("draft_layers")?,
    };
    let positive = [
        stream.branches,
        stream.branch_rank,
        stream.index_heads,
        stream.index_kv_heads,
        stream.index_head_dim,
        stream.index_budget,
        stream.index_block,
        stream.table_rows,
        stream.table_width,
        stream.table_heads,
        stream.table_conv_kernel,
        stream.table_conv_dilation,
    ];
    if positive.contains(&0)
        || !stream.index_heads.is_multiple_of(stream.index_kv_heads)
        || stream.table_layer >= layers
        || stream.draft_layers >= layers
    {
        return Err(ShapeError::Inconsistent(
            "a stream block with a count of zero, indexer heads that are not whole key groups, or \
             a table layer or drafter past the decoder layers",
        ));
    }
    Ok(Some(stream))
}

/// Reads the shape a file declares, under the architecture prefix its family names.
/// **The residual-stream block a file of architecture `architecture` declares**, read by the one
/// rule [`read_shape`] reads it by (ABI 47, ADR-0068 section 13.1): for a file no frozen profile
/// names yet, as the routed-stream producer reads Qwen3.8-Flash-Next's converted file. The decoder
/// layers it is held below are `<arch>.block_count` (the file declares no prediction heads).
///
/// # Errors
///
/// A missing block count, or a block [`read_shape`] would refuse.
pub fn read_stream_shape(
    document: &dyn GgufMetadata,
    architecture: &str,
) -> Result<Option<tenta_core_types::StreamShape>, ShapeError> {
    let key = |suffix: &str| format!("{architecture}.{suffix}");
    let layers = unsigned(document, &key("block_count"))?;
    read_stream(document, &key, layers)
}

/// **Refuses a key of another family's geometry** (ADR-0070): a recurrence (`full_attention_interval`, `ssm.*`) outside
/// the hybrid, prediction blocks (`nextn_predict_layers`) outside the hybrid, routed experts (`expert_*`,
/// `leading_dense_block_count`) outside OLMoE, and a residual-stream block (`stream.*`, Flash-Next's, which no family
/// is) anywhere. Each family reads only its own keys.
///
/// # Errors
///
/// [`ShapeError::Foreign`] naming the first such key.
pub(crate) fn refuse_foreign_geometry(
    document: &dyn GgufMetadata,
    family: ModelFamily,
) -> Result<(), ShapeError> {
    let prefix = format!("{}.", family.architecture());
    for entry in document.metadata_entries() {
        let Some(suffix) = entry.key.strip_prefix(&prefix) else {
            continue;
        };
        let recurrence = suffix == "full_attention_interval" || suffix.starts_with("ssm.");
        let prediction = suffix == "nextn_predict_layers";
        let experts = suffix.starts_with("expert_") || suffix == "leading_dense_block_count";
        // the residual-stream block is Flash-Next's alone, read by `read_stream_shape`; no family reads one
        let stream = suffix.starts_with("stream.");
        if stream
            || (recurrence && !family.has_recurrence())
            || (prediction && !family.has_prediction_blocks())
            || (experts && !family.routes_experts())
        {
            return Err(ShapeError::Foreign(entry.key.clone()));
        }
    }
    Ok(())
}

pub fn read_shape(
    document: &dyn GgufMetadata,
    family: ModelFamily,
) -> Result<ModelShape, ShapeError> {
    if family == ModelFamily::NemoChonkNano {
        crate::validate_nemochonk_directory("target", &[document])
            .map_err(|_| ShapeError::Inconsistent("an invalid Nano target directory"))?;
        return Ok(ModelShape::nemochonk_nano());
    }
    refuse_foreign_geometry(document, family)?;
    let architecture = family.architecture();
    let key = |suffix: &str| format!("{architecture}.{suffix}");
    // **An absent key width is the model width over the query heads** for the one family that writes
    // none (OLMoE, ADR-0066: sixteen heads of 2,048 / 16); every other profile still requires the key.
    let head_dim = match optional_unsigned(document, &key("attention.key_length"))? {
        Some(width) => width,
        None if family == ModelFamily::OlmoeRouted => {
            let heads = unsigned(document, &key("attention.head_count"))?;
            unsigned(document, &key("embedding_length"))?
                .checked_div(heads)
                .filter(|width| *width != 0)
                .ok_or(ShapeError::Inconsistent("a model width with no whole head"))?
        }
        None => return Err(ShapeError::Missing(key("attention.key_length"))),
    };
    match optional_unsigned(document, &key("attention.value_length"))? {
        Some(value) if value != head_dim => {
            return Err(ShapeError::Inconsistent(
                "a key width and a value width that differ",
            ));
        }
        Some(_) => {}
        None if family == ModelFamily::OlmoeRouted => {}
        None => return Err(ShapeError::Missing(key("attention.value_length"))),
    }
    let kv_heads = if family == ModelFamily::GemmaEmbedding2 {
        gemma_full_kv_heads(document)?
    } else {
        unsigned(document, &key("attention.head_count_kv"))?
    };
    let query_heads = unsigned(document, &key("attention.head_count"))?;
    // **An absent rotary width is the whole head**, as GGUF's own loader reads it: a `qwen3` file
    // writes no `rope.dimension_count` (TF-P02-079). A key of any other type is still refused.
    // **A shape with learned absolute positions rotates nothing** (the post-norm encoder, ADR-0043 amendment of
    // 2026-12-01): its file states no rotary key, so its rotary width is zero and its base the identity's own.
    let rotary_dim = if family.has_rotary() {
        optional_unsigned(document, &key("rope.dimension_count"))?.unwrap_or(head_dim)
    } else {
        0
    };
    // **The recurrence is present exactly when the file declares its interval.** A dense
    // transformer declares no `ssm.*` and no interval, and that is the whole of the difference
    // between the two families as far as a plan builder is concerned.
    let interval = if family.has_recurrence() {
        Some(unsigned(document, &key("full_attention_interval"))?)
    } else {
        None
    };
    let recurrence = match interval {
        None => None,
        Some(0) => {
            return Err(ShapeError::Inconsistent(
                "a full-attention interval of zero, which no layer would satisfy",
            ));
        }
        Some(full_attention_interval) => {
            let shape = RecurrenceShape {
                gdp: None,
                state: unsigned(document, &key("ssm.state_size"))?,
                key_heads: unsigned(document, &key("ssm.group_count"))?,
                value_heads: unsigned(document, &key("ssm.time_step_rank"))?,
                conv_kernel: unsigned(document, &key("ssm.conv_kernel"))?,
                full_attention_interval,
            };
            let inner_size =
                shape
                    .value_heads
                    .checked_mul(shape.state)
                    .ok_or(ShapeError::Inconsistent(
                        "a recurrence width wider than memory",
                    ))?;
            if inner_size != unsigned(document, &key("ssm.inner_size"))? {
                return Err(ShapeError::Inconsistent(
                    "a recurrence width that is not its head count times its state width",
                ));
            }
            if shape.key_heads == 0 || !shape.value_heads.is_multiple_of(shape.key_heads) {
                return Err(ShapeError::Inconsistent(
                    "a value head count that is not a whole number of key groups",
                ));
            }
            Some(shape)
        }
    };
    if rotary_dim > head_dim || rotary_dim % 2 != 0 {
        return Err(ShapeError::Inconsistent(
            "a rotary width wider than a head, or an odd one",
        ));
    }
    if kv_heads == 0 || query_heads % kv_heads != 0 {
        return Err(ShapeError::Inconsistent(
            "a query head count that is not a whole number of key groups",
        ));
    }
    // **The decoder stack, not every block the file stores.** A file that carries multi-token
    // prediction heads counts them in `block_count` and names them in `nextn_predict_layers`; they
    // sit after the last decoder layer, are read only by a speculative drafter, and a plan that
    // walked them as layers would run a block no decoder layer is. `qwen36-27b-NVFP4` declares 65
    // blocks, one of them such a head. An absent key is none; a key of any other type is refused,
    // not read as zero. (`tenta-architectures` reads the same key, required for that profile only.)
    let blocks = unsigned(document, &key("block_count"))?;
    let predictors_key = key("nextn_predict_layers");
    let predictors = match document.metadata(&predictors_key) {
        None => 0,
        Some(_) => unsigned(document, &predictors_key)?,
    };
    let layers = blocks
        .checked_sub(predictors)
        .filter(|layers| *layers > 0)
        .ok_or(ShapeError::Inconsistent(
            "more prediction heads than blocks, leaving no decoder layer",
        ))?;
    // **The routed feed-forward is present exactly when the file declares an expert count**
    // (ADR-0066): the experts a layer holds, the ones a token uses, the width of one, shared
    // experts when declared, and how many layers are routed (every layer after the leading dense
    // ones; a file that declares none of those has every layer routed).
    let experts = if family.routes_experts() {
        Some(unsigned(document, &key("expert_count"))?)
    } else {
        None
    };
    let moe = match experts {
        None => None,
        Some(0) => {
            return Err(ShapeError::Inconsistent("an expert count of zero"));
        }
        Some(expert_count) => {
            let top_k = unsigned(document, &key("expert_used_count"))?;
            if top_k == 0 || top_k > expert_count {
                return Err(ShapeError::Inconsistent(
                    "a used-expert count that is zero or past the expert count",
                ));
            }
            let expert_width =
                match optional_unsigned(document, &key("expert_feed_forward_length"))? {
                    Some(width) => width,
                    None => unsigned(document, &key("feed_forward_length"))?,
                };
            let shared_experts =
                optional_unsigned(document, &key("expert_shared_count"))?.unwrap_or(0);
            let shared_width = if shared_experts == 0 {
                0
            } else {
                unsigned(document, &key("expert_shared_feed_forward_length"))?
            };
            let leading_dense =
                optional_unsigned(document, &key("leading_dense_block_count"))?.unwrap_or(0);
            let moe_layers = layers
                .checked_sub(leading_dense)
                .filter(|count| *count > 0)
                .ok_or(ShapeError::Inconsistent(
                    "more leading dense layers than layers, leaving no routed layer",
                ))?;
            if expert_width == 0 {
                return Err(ShapeError::Inconsistent("an expert width of zero"));
            }
            // **A sigmoid-gated shared expert** (ABI 47, ADR-0068 section 13.1): absent or zero is
            // none or an ungated one; one only beside a shared expert.
            let shared_gate = match optional_unsigned(document, &key("moe.shared_gate"))? {
                None | Some(0) => false,
                Some(1) if shared_experts != 0 => true,
                Some(_) => {
                    return Err(ShapeError::Inconsistent(
                        "a shared-expert gate past one, or one with no shared expert",
                    ));
                }
            };
            Some(tenta_core_types::MoeShape {
                expert_count,
                top_k,
                expert_width,
                shared_experts,
                shared_width,
                moe_layers,
                shared_gate,
            })
        }
    };
    // refused above (`stream.*` is foreign to every family): Flash-Next's block reads through `read_stream_shape`
    let stream = None;
    Ok(ModelShape {
        kv_layout: None,
        moe,
        layers,
        hidden: unsigned(document, &key("embedding_length"))?,
        feed_forward: unsigned(document, &key("feed_forward_length"))?,
        query_heads,
        kv_heads,
        head_dim,
        kv_elements: kv_heads
            .checked_mul(head_dim)
            .ok_or(ShapeError::Inconsistent("a cache row wider than memory"))?,
        rotary_dim,
        // learned absolute positions rotate nothing: no base
        rope_base: if family.has_rotary() {
            floating(document, &key("rope.freq_base"))?
        } else {
            0.0
        },
        // a post-norm encoder's LayerNorm epsilon travels under its own key
        epsilon: floating(document, &key(family.epsilon_suffix()))?,
        context: unsigned(document, &key("context_length"))?,
        // **A tied head reads its vocabulary off the embedding**: a file with no `output.weight`
        // projects through `token_embd.weight` (TF-P02-079), whose rows are the same tokens.
        vocabulary: if family == ModelFamily::GemmaEmbedding2 {
            &["token_embd.weight"][..]
        } else {
            &["output.weight", "token_embd.weight"][..]
        }
        .iter()
        .find_map(|name| {
            document
                .tensors()
                .iter()
                .find(|tensor| tensor.name == *name)
        })
        .and_then(|tensor| tensor.dimensions.get(1).copied())
        .and_then(|value| usize::try_from(value).ok())
        .ok_or(ShapeError::Inconsistent(
            "no output head this runtime can read a vocabulary from",
        ))?,
        recurrence,
        stream,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GgufDocument;
    use crate::gguf::{GgufLimits, ValueType};
    use std::io::Cursor;

    fn gemma_document(
        mutate: impl FnOnce(&mut Vec<(String, crate::WrittenValue)>),
    ) -> GgufDocument {
        use crate::WrittenValue::{Bool, BoolArray, Float32, Int32Array, Uint32};
        let mut metadata = Vec::new();
        for (suffix, value) in [
            ("block_count", 24),
            ("context_length", 262144),
            ("embedding_length", 512),
            ("feed_forward_length", 2048),
            ("attention.head_count", 4),
            ("attention.key_length", 512),
            ("attention.value_length", 512),
            ("rope.dimension_count", 512),
            ("attention.key_length_swa", 256),
            ("attention.value_length_swa", 256),
            ("rope.dimension_count_swa", 256),
            ("attention.sliding_window", 1024),
            ("attention.shared_kv_layers", 0),
            ("embedding_length_per_layer_input", 512),
            ("embedding_length_out", 768),
            ("pooling_type", 1),
        ] {
            metadata.push((format!("gemma-embedding2.{suffix}"), Uint32(value)));
        }
        for (suffix, value) in [
            ("rope.freq_base", 1e6_f32),
            ("rope.freq_base_swa", 1e4_f32),
            ("attention.layer_norm_rms_epsilon", 1e-6_f32),
        ] {
            metadata.push((format!("gemma-embedding2.{suffix}"), Float32(value)));
        }
        metadata.extend([
            ("gemma-embedding2.attention.causal".into(), Bool(false)),
            (
                "gemma-embedding2.attention.head_count_kv".into(),
                Int32Array(vec![
                    2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 1,
                ]),
            ),
            (
                "gemma-embedding2.attention.sliding_window_pattern".into(),
                BoolArray(vec![
                    true, true, true, true, true, false, true, true, true, true, true, false, true,
                    true, true, true, true, false, true, true, true, true, true, false,
                ]),
            ),
        ]);
        mutate(&mut metadata);
        let tensors = [
            crate::PlannedTensor {
                name: "output.weight".into(),
                dimensions: vec![1, 768],
                quantization: crate::QuantizationType::F32,
            },
            crate::PlannedTensor {
                name: "token_embd.weight".into(),
                dimensions: vec![1, 32],
                quantization: crate::QuantizationType::F32,
            },
        ];
        let mut bytes = Vec::new();
        crate::write_gguf(&mut bytes, &metadata, &tensors, |index, buffer| {
            buffer.resize(tensors[index].byte_len().unwrap() as usize, 0);
            Ok(())
        })
        .unwrap();
        let len = bytes.len() as u64;
        let mut original = crate::GgufReadConstruction::holding(
            crate::GgufReadInput::Reader {
                reader: Cursor::new(bytes),
                file_len: len,
            },
            GgufLimits::default(),
        );
        let _ = GgufDocument::read(&mut original, None);
        original.document().unwrap().clone()
    }

    /// **The stream block is read word for word under `<arch>.stream.`** (ABI 47, ADR-0068 section
    /// 13.1), as the Flash-Next converter writes it: absent or a zero presence flag is no block; a
    /// present block answers every word; a flag past one, a count of zero, indexer heads that are
    /// not whole key groups and a table layer past the decoder layers are refused.
    ///
    /// **Mutation caught:** a word read under another key, or a refusal dropped.
    #[test]
    fn the_stream_block_is_read_word_for_word() {
        use crate::WrittenValue::Uint32;
        let with_stream = |change: Option<(&'static str, u32)>| {
            gemma_document(move |metadata| {
                for (name, value) in [
                    ("present", 1),
                    ("branches", 4),
                    ("branch_rank", 320),
                    ("index_heads", 4),
                    ("index_kv_heads", 1),
                    ("index_head_dim", 128),
                    ("index_budget", 2048),
                    ("index_block", 4),
                    ("table_layer", 1),
                    ("table_rows", 1024),
                    ("table_width", 160),
                    ("table_heads", 16),
                    ("table_conv_kernel", 4),
                    ("table_conv_dilation", 3),
                    ("draft_layers", 1),
                ] {
                    let value = match change {
                        Some((changed, to)) if changed == name => to,
                        _ => value,
                    };
                    metadata.push((format!("gemma-embedding2.stream.{name}"), Uint32(value)));
                }
            })
        };
        let read = |document: &dyn GgufMetadata| read_stream_shape(document, "gemma-embedding2");
        assert_eq!(read(&gemma_document(|_| {})).unwrap(), None);
        assert_eq!(read(&with_stream(Some(("present", 0)))).unwrap(), None);
        // a family's file declares no stream block: Flash-Next's is read through `read_stream_shape` alone
        assert!(matches!(
            read_shape(&with_stream(None), ModelFamily::GemmaEmbedding2),
            Err(ShapeError::Foreign(key)) if key.starts_with("gemma-embedding2.stream.")
        ));
        assert_eq!(
            read(&with_stream(None)).unwrap(),
            Some(tenta_core_types::StreamShape {
                branches: 4,
                branch_rank: 320,
                index_heads: 4,
                index_kv_heads: 1,
                index_head_dim: 128,
                index_budget: 2048,
                index_block: 4,
                table_layer: 1,
                table_rows: 1024,
                table_width: 160,
                table_heads: 16,
                table_conv_kernel: 4,
                table_conv_dilation: 3,
                draft_layers: 1,
            })
        );
        for change in [
            ("present", 2),
            ("branches", 0),
            ("table_rows", 0),
            ("index_kv_heads", 3),
            ("table_layer", 24),
            ("draft_layers", 24),
        ] {
            assert!(
                matches!(
                    read(&with_stream(Some(change))),
                    Err(ShapeError::Inconsistent(_))
                ),
                "{change:?}"
            );
        }
    }

    #[test]
    fn gemma_vocabulary_is_read_from_embedding_and_attention_is_declared_per_layer() {
        let document = gemma_document(|_| {});
        let shape = read_shape(&document, ModelFamily::GemmaEmbedding2).unwrap();
        assert_eq!(shape.vocabulary, 32);
        // a file's shape states no per-layer key/value layout (ADR-0016 amendment of 2026-12-02, slice 4): only kind
        // 16's block does, so every pricing road reads a file's shape as before
        assert_eq!(shape.kv_layout, None);
        assert_eq!(
            (
                shape.kv_heads,
                shape.head_dim,
                shape.kv_elements,
                shape.rotary_dim
            ),
            (1, 512, 512, 512)
        );
        assert_eq!((shape.layers, shape.context), (24, 262144));
        for change in 0..7 {
            let document = gemma_document(|metadata| {
                let key = match change {
                    0 | 1 => "attention.head_count_kv",
                    2 => "attention.sliding_window_pattern",
                    3 => "attention.sliding_window",
                    4 => "rope.freq_base_swa",
                    5 => "embedding_length_out",
                    _ => "attention.causal",
                };
                let value = &mut metadata
                    .iter_mut()
                    .find(|(name, _)| name == &format!("gemma-embedding2.{key}"))
                    .unwrap()
                    .1;
                *value = match change {
                    0 => crate::WrittenValue::Uint32(1),
                    1 => crate::WrittenValue::Int32Array(vec![2; 24]),
                    2 => crate::WrittenValue::BoolArray(vec![true; 24]),
                    3 => crate::WrittenValue::Uint32(512),
                    4 => crate::WrittenValue::Float32(1e6),
                    5 => crate::WrittenValue::Uint32(512),
                    _ => crate::WrittenValue::Bool(true),
                };
            });
            assert!(
                read_shape(&document, ModelFamily::GemmaEmbedding2).is_err(),
                "change {change}"
            );
        }
    }

    fn text(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }

    /// A `qwen35` header with the given block count and, when given, prediction-head count, and a
    /// one-block `output.weight` the vocabulary is read from.
    fn qwen35(
        blocks: u32,
        predictors: Option<u32>,
    ) -> crate::GgufReadReady<std::io::Cursor<Vec<u8>>> {
        qwen35_with(blocks, predictors, false, |_| {})
    }

    /// The same, with the prediction count written as a float when `mistyped`.
    fn qwen35_with(
        blocks: u32,
        predictors: Option<u32>,
        mistyped: bool,
        mutate_metadata: impl FnOnce(&mut Vec<u8>),
    ) -> crate::GgufReadReady<std::io::Cursor<Vec<u8>>> {
        qwen35_headed(
            "output.weight",
            blocks,
            predictors,
            mistyped,
            mutate_metadata,
        )
    }

    /// The same, with its one tensor named `head`.
    fn qwen35_headed(
        head: &str,
        blocks: u32,
        predictors: Option<u32>,
        mistyped: bool,
        mutate_metadata: impl FnOnce(&mut Vec<u8>),
    ) -> crate::GgufReadReady<std::io::Cursor<Vec<u8>>> {
        let mut unsigned: Vec<(&str, u32)> = vec![
            ("qwen35.block_count", blocks),
            ("qwen35.context_length", 262_144),
            ("qwen35.embedding_length", 5120),
            ("qwen35.feed_forward_length", 17_408),
            ("qwen35.attention.head_count", 24),
            ("qwen35.attention.head_count_kv", 4),
            ("qwen35.attention.key_length", 256),
            ("qwen35.attention.value_length", 256),
            ("qwen35.rope.dimension_count", 64),
            ("qwen35.full_attention_interval", 4),
            ("qwen35.ssm.state_size", 128),
            ("qwen35.ssm.group_count", 16),
            ("qwen35.ssm.time_step_rank", 48),
            ("qwen35.ssm.conv_kernel", 4),
            ("qwen35.ssm.inner_size", 6144),
        ];
        if let Some(predictors) = predictors {
            unsigned.push(("qwen35.nextn_predict_layers", predictors));
        }
        let mut floats = vec![
            ("qwen35.rope.freq_base", 10_000_000.0_f32),
            ("qwen35.attention.layer_norm_rms_epsilon", 1.0e-6),
        ];
        if mistyped {
            let at = unsigned
                .iter()
                .position(|(key, _)| *key == "qwen35.nextn_predict_layers")
                .expect("a count to mistype");
            let (_, value) = unsigned.remove(at);
            floats.push(("qwen35.nextn_predict_layers", value as f32));
        }
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&((unsigned.len() + floats.len() + 1) as u64).to_le_bytes());
        text(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&(ValueType::String as u32).to_le_bytes());
        text(&mut bytes, "qwen35");
        for (key, value) in unsigned {
            text(&mut bytes, key);
            bytes.extend_from_slice(&(ValueType::Uint32 as u32).to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for (key, value) in floats {
            text(&mut bytes, key);
            bytes.extend_from_slice(&(ValueType::Float32 as u32).to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        mutate_metadata(&mut bytes);
        text(&mut bytes, head);
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&32u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        let aligned = bytes.len().div_ceil(32) * 32;
        bytes.resize(aligned + 34, 0);
        let length = bytes.len() as u64;
        let mut original = crate::GgufReadConstruction::holding(
            crate::GgufReadInput::Reader {
                reader: Cursor::new(bytes),
                file_len: length,
            },
            GgufLimits::default(),
        );
        GgufDocument::read(&mut original, None).expect("fixture");
        match original.into_ready() {
            crate::GgufReadOutcome::Ready(ready) => ready,
            crate::GgufReadOutcome::Interrupted(original) => {
                panic!("fixture interrupted: {:?}", original.refusal())
            }
        }
    }

    /// A post-norm encoder's file (`roberta`): learned positions, so no rotary key, and its LayerNorm
    /// epsilon under `attention.layer_norm_epsilon`; `floats` are its float keys.
    fn roberta(floats: &[(&str, f32)]) -> crate::GgufReadReady<std::io::Cursor<Vec<u8>>> {
        let unsigned: [(&str, u32); 8] = [
            ("roberta.block_count", 24),
            ("roberta.context_length", 8192),
            ("roberta.embedding_length", 1024),
            ("roberta.feed_forward_length", 4096),
            ("roberta.attention.head_count", 16),
            ("roberta.attention.head_count_kv", 16),
            ("roberta.attention.key_length", 64),
            ("roberta.attention.value_length", 64),
        ];
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&((unsigned.len() + floats.len() + 1) as u64).to_le_bytes());
        text(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&(ValueType::String as u32).to_le_bytes());
        text(&mut bytes, "roberta");
        for (key, value) in unsigned {
            text(&mut bytes, key);
            bytes.extend_from_slice(&(ValueType::Uint32 as u32).to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for (key, value) in floats {
            text(&mut bytes, key);
            bytes.extend_from_slice(&(ValueType::Float32 as u32).to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        text(&mut bytes, "token_embd.weight");
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&32u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        let aligned = bytes.len().div_ceil(32) * 32;
        bytes.resize(aligned + 34, 0);
        let length = bytes.len() as u64;
        let mut original = crate::GgufReadConstruction::holding(
            crate::GgufReadInput::Reader {
                reader: Cursor::new(bytes),
                file_len: length,
            },
            GgufLimits::default(),
        );
        GgufDocument::read(&mut original, None).expect("fixture");
        match original.into_ready() {
            crate::GgufReadOutcome::Ready(ready) => ready,
            crate::GgufReadOutcome::Interrupted(original) => {
                panic!("fixture interrupted: {:?}", original.refusal())
            }
        }
    }

    /// **A post-norm encoder's shape rotates nothing and reads its LayerNorm epsilon** (the Polish
    /// reranker): rotary width zero, a base of zero, the epsilon from
    /// `attention.layer_norm_epsilon`; a file with no epsilon is refused.
    #[test]
    fn a_post_norm_encoder_has_no_rotary_and_its_own_epsilon() {
        let profile = ModelFamily::RobertaPostNorm;
        let shape = read_shape(
            roberta(&[("roberta.attention.layer_norm_epsilon", 1.0e-5)]).document(),
            profile,
        )
        .expect("a shape");
        assert_eq!((shape.layers, shape.hidden, shape.head_dim), (24, 1024, 64));
        assert_eq!(shape.rotary_dim, 0);
        assert_eq!(shape.rope_base.to_bits(), 0.0_f32.to_bits());
        assert_eq!(shape.epsilon.to_bits(), 1.0e-5_f32.to_bits());
        assert_eq!(shape.context, 8192);
        assert!(
            read_shape(
                roberta(&[("roberta.attention.layer_norm_rms_epsilon", 1.0e-5)]).document(),
                profile
            )
            .is_err(),
            "an RMS key is not its epsilon"
        );
    }

    /// **A prediction head is a block of the file and not a layer of the decoder.**
    #[test]
    fn prediction_heads_are_not_decoder_layers() {
        let profile = ModelFamily::Qwen35Hybrid;
        assert_eq!(
            read_shape(qwen35(64, None).document(), profile)
                .expect("shape")
                .layers,
            64
        );
        assert_eq!(
            read_shape(qwen35(65, Some(1)).document(), profile)
                .expect("shape")
                .layers,
            64
        );
        assert_eq!(
            read_shape(qwen35(64, Some(0)).document(), profile)
                .expect("shape")
                .layers,
            64
        );
        assert!(read_shape(qwen35(1, Some(1)).document(), profile).is_err());
        assert!(read_shape(qwen35(1, Some(2)).document(), profile).is_err());
        assert!(
            read_shape(qwen35_with(65, Some(1), true, |_| {}).document(), profile).is_err(),
            "a count of the wrong type is refused, not read as none"
        );
    }

    fn metadata_offset(bytes: &[u8], key: &str) -> usize {
        bytes
            .windows(key.len())
            .position(|word| word == key.as_bytes())
            .expect("original encoded metadata key")
    }

    /// **A hybrid file without its interval is refused, never read as a dense model** (ADR-0070): each family reads only
    /// its own geometry, and the hybrid's requires its recurrence.
    #[test]
    fn a_hybrid_without_its_interval_is_refused() {
        let original = qwen35_with(64, None, false, |bytes| {
            let at = metadata_offset(bytes, "qwen35.full_attention_interval");
            let end = at + "qwen35.full_attention_interval".len() + 8;
            bytes.drain(at - 8..end);
            let mut count = [0_u8; 8];
            count.copy_from_slice(&bytes[16..24]);
            bytes[16..24].copy_from_slice(&(u64::from_le_bytes(count) - 1).to_le_bytes());
        });
        assert_eq!(
            read_shape(original.document(), ModelFamily::Qwen35Hybrid),
            Err(ShapeError::Missing("qwen35.full_attention_interval".into()))
        );
    }

    #[test]
    fn a_tied_head_reads_its_vocabulary_off_the_embedding() {
        let tied = qwen35_headed("token_embd.weight", 64, None, false, |_| {});
        assert_eq!(
            read_shape(tied.document(), ModelFamily::Qwen35Hybrid)
                .expect("a tied head")
                .vocabulary,
            1
        );
        let neither = qwen35_headed("blk.0.ffn_up.weight", 64, None, false, |_| {});
        assert_eq!(
            read_shape(neither.document(), ModelFamily::Qwen35Hybrid),
            Err(ShapeError::Inconsistent(
                "no output head this runtime can read a vocabulary from"
            ))
        );
    }

    #[test]
    fn absent_rotary_width_is_the_whole_head() {
        let original = qwen35_with(64, None, false, |bytes| {
            let at = metadata_offset(bytes, "qwen35.rope.dimension_count");
            let end = at + "qwen35.rope.dimension_count".len() + 8;
            bytes.drain(at - 8..end);
            let mut count = [0_u8; 8];
            count.copy_from_slice(&bytes[16..24]);
            bytes[16..24].copy_from_slice(&(u64::from_le_bytes(count) - 1).to_le_bytes());
        });
        let shape = read_shape(original.document(), ModelFamily::Qwen35Hybrid)
            .expect("an absent rotary width is declared by the head width");
        assert_eq!(shape.rotary_dim, shape.head_dim);
        assert_eq!(shape.rotary_dim, 256);
    }

    #[test]
    fn mistyped_present_rotary_width_is_refused() {
        let original = qwen35_with(64, None, false, |bytes| {
            let at = metadata_offset(bytes, "qwen35.rope.dimension_count")
                + "qwen35.rope.dimension_count".len();
            bytes[at..at + 4].copy_from_slice(&(ValueType::Float32 as u32).to_le_bytes());
        });
        assert_eq!(
            read_shape(original.document(), ModelFamily::Qwen35Hybrid),
            Err(ShapeError::Missing(
                "qwen35.rope.dimension_count".to_owned()
            ))
        );
    }

    #[test]
    fn mistyped_present_recurrence_interval_is_refused() {
        let original = qwen35_with(64, None, false, |bytes| {
            let at = metadata_offset(bytes, "qwen35.full_attention_interval")
                + "qwen35.full_attention_interval".len();
            bytes[at..at + 4].copy_from_slice(&(ValueType::Float32 as u32).to_le_bytes());
        });
        assert_eq!(
            read_shape(original.document(), ModelFamily::Qwen35Hybrid),
            Err(ShapeError::Missing(
                "qwen35.full_attention_interval".to_owned()
            ))
        );
    }

    fn replace_unsigned64(bytes: &mut Vec<u8>, key: &str, value: u64) {
        let at = metadata_offset(bytes, key) + key.len();
        let mut replacement = Vec::new();
        replacement.extend_from_slice(&(ValueType::Uint64 as u32).to_le_bytes());
        replacement.extend_from_slice(&value.to_le_bytes());
        bytes.splice(at..at + 8, replacement);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn overflowing_recurrence_product_is_refused() {
        let original = qwen35_with(64, None, false, |bytes| {
            replace_unsigned64(bytes, "qwen35.ssm.time_step_rank", u64::MAX);
        });
        assert_eq!(
            read_shape(original.document(), ModelFamily::Qwen35Hybrid),
            Err(ShapeError::Inconsistent(
                "a recurrence width wider than memory"
            ))
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn overflowing_cache_product_is_refused() {
        let original = qwen35_with(64, None, false, |bytes| {
            replace_unsigned64(bytes, "qwen35.attention.head_count_kv", u64::MAX);
            replace_unsigned64(bytes, "qwen35.attention.head_count", u64::MAX);
        });
        assert_eq!(
            read_shape(original.document(), ModelFamily::Qwen35Hybrid),
            Err(ShapeError::Inconsistent("a cache row wider than memory"))
        );
    }
}
