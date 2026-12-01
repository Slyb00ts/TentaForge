// =============================================================================
// File: convert_post_norm.rs
// Description: The Polish reranker's release (RoBERTa, F32 safetensors, Unigram) into its canonical GGUF.
// Example: convert_pinned_release(FrozenModelProfile::PolishRerankerRobertaV3F32, source, output)
// =============================================================================

//! **`sdadas/polish-reranker-roberta-v3` into one GGUF** (ADR-0043 amendment of 2026-12-01, TF-P02-104).
//!
//! Every tensor stays `F32`, and two of them are written computed rather than copied.
//!
//! - **`token_embd.weight`** is the word table with the token-type table's one row added to every row. Hugging
//!   Face sums `word + token_type` first and the position second, so each embedding sum the engine makes is the
//!   same `f32`.
//! - **`position_embd.weight`** is the position table without its first two rows. RoBERTa counts positions from
//!   `padding_idx + 1 = 2`, so the engine's position `p` is row `p`.
//!
//! The names are llama.cpp's BERT names; the host's classifier is `cls.dense` and `cls.output`. The tokenizer is
//! the release's Unigram (`tokenizer.ggml.model` `unigram`, `pre` `nfkc-metaspace`). Its 128,000 pieces with their
//! scores rounded to `f32` (the differential corpus holds under that rounding), then the 64 added tokens:
//! `<mask>` a control and the `<user_token_N>` user-defined, each at score 0.

use std::path::Path;

use tenta_core_types::WeightLineage;
use tenta_model_formats::{
    JsonValue, PlannedTensor, QuantizationType, TOKEN_TYPE_CONTROL, TOKEN_TYPE_NORMAL,
    TOKEN_TYPE_USER_DEFINED, WrittenValue, read_hf_json, read_hf_unigram_tokenizer,
};

use crate::FrozenModelProfile;
use crate::convert::{
    ConversionReport, Encoding, SourceTensor, read_source, refused, source_tensors,
    verify_pinned_release, widened, write_converted,
};
use crate::error::ServingResult;

/// The shape the release's `config.json` declares, read and held to RoBERTa's block.
struct Shape {
    layers: u64,
    width: u64,
    heads: u64,
    feed_forward: u64,
    /// The release's `max_position_embeddings` (8194) less the two rows below the padding offset.
    positions: u64,
    vocabulary: u64,
    epsilon: f32,
}

fn shape_of(config: &[u8]) -> ServingResult<Shape> {
    let document =
        read_hf_json(config).map_err(|error| refused(format!("config.json: {error}")))?;
    let members = document
        .as_object()
        .ok_or_else(|| refused("config.json is not an object"))?;
    let field = |key: &str| {
        members
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    };
    let unsigned = |key: &str| {
        field(key)
            .and_then(|value| value.as_unsigned().ok().flatten())
            .ok_or_else(|| refused(format!("config.json: `{key}` is not an unsigned integer")))
    };
    let text = |key: &str| field(key).and_then(JsonValue::as_text);
    if text("model_type") != Some("roberta")
        || text("hidden_act") != Some("gelu")
        || text("position_embedding_type") != Some("absolute")
        || unsigned("type_vocab_size")? != 1
        || unsigned("pad_token_id")? != 1
    {
        return Err(refused(
            "config.json is not RoBERTa's post-norm block with absolute positions, exact GELU, one token type \
             and padding id 1",
        ));
    }
    let epsilon = match field("layer_norm_eps") {
        Some(JsonValue::Number(number)) => number
            .lexeme()
            .parse::<f64>()
            .ok()
            .filter(|value| value.is_finite() && *value > 0.0)
            .map(|value| value as f32),
        _ => None,
    }
    .ok_or_else(|| refused("config.json: `layer_norm_eps` is not a positive number"))?;
    let shape = Shape {
        layers: unsigned("num_hidden_layers")?,
        width: unsigned("hidden_size")?,
        heads: unsigned("num_attention_heads")?,
        feed_forward: unsigned("intermediate_size")?,
        positions: unsigned("max_position_embeddings")?
            .checked_sub(2)
            .filter(|positions| *positions > 0)
            .ok_or_else(|| refused("config.json: no position past the padding offset"))?,
        vocabulary: unsigned("vocab_size")?,
        epsilon,
    };
    if shape.heads == 0 || !shape.width.is_multiple_of(shape.heads) || shape.layers == 0 {
        return Err(refused(
            "config.json: the width does not divide into its heads",
        ));
    }
    Ok(shape)
}

/// `(gguf name, published name, shape as published)` of every tensor copied as it is, in the file's order.
fn copied_plan(shape: &Shape) -> Vec<(String, String, Vec<u64>)> {
    let (width, feed_forward) = (shape.width, shape.feed_forward);
    let mut plan = vec![
        (
            "token_embd_norm.weight".to_owned(),
            "roberta.embeddings.LayerNorm.weight".to_owned(),
            vec![width],
        ),
        (
            "token_embd_norm.bias".to_owned(),
            "roberta.embeddings.LayerNorm.bias".to_owned(),
            vec![width],
        ),
    ];
    for layer in 0..shape.layers {
        let source = |part: &str| format!("roberta.encoder.layer.{layer}.{part}");
        let gguf = |part: &str| format!("blk.{layer}.{part}");
        for (name, part, dimensions) in [
            (
                "attn_q.weight",
                "attention.self.query.weight",
                vec![width, width],
            ),
            ("attn_q.bias", "attention.self.query.bias", vec![width]),
            (
                "attn_k.weight",
                "attention.self.key.weight",
                vec![width, width],
            ),
            ("attn_k.bias", "attention.self.key.bias", vec![width]),
            (
                "attn_v.weight",
                "attention.self.value.weight",
                vec![width, width],
            ),
            ("attn_v.bias", "attention.self.value.bias", vec![width]),
            (
                "attn_output.weight",
                "attention.output.dense.weight",
                vec![width, width],
            ),
            (
                "attn_output.bias",
                "attention.output.dense.bias",
                vec![width],
            ),
            (
                "attn_output_norm.weight",
                "attention.output.LayerNorm.weight",
                vec![width],
            ),
            (
                "attn_output_norm.bias",
                "attention.output.LayerNorm.bias",
                vec![width],
            ),
            (
                "ffn_up.weight",
                "intermediate.dense.weight",
                vec![feed_forward, width],
            ),
            ("ffn_up.bias", "intermediate.dense.bias", vec![feed_forward]),
            (
                "ffn_down.weight",
                "output.dense.weight",
                vec![width, feed_forward],
            ),
            ("ffn_down.bias", "output.dense.bias", vec![width]),
            (
                "layer_output_norm.weight",
                "output.LayerNorm.weight",
                vec![width],
            ),
            (
                "layer_output_norm.bias",
                "output.LayerNorm.bias",
                vec![width],
            ),
        ] {
            plan.push((gguf(name), source(part), dimensions));
        }
    }
    plan.extend([
        (
            "cls.dense.weight".to_owned(),
            "classifier.dense.weight".to_owned(),
            vec![width, width],
        ),
        (
            "cls.dense.bias".to_owned(),
            "classifier.dense.bias".to_owned(),
            vec![width],
        ),
        (
            "cls.output.weight".to_owned(),
            "classifier.out_proj.weight".to_owned(),
            vec![1, width],
        ),
        (
            "cls.output.bias".to_owned(),
            "classifier.out_proj.bias".to_owned(),
            vec![1],
        ),
    ]);
    plan
}

/// Converts the pinned release in `source` into the profile's canonical GGUF at `output`.
pub(crate) fn convert_post_norm_encoder(
    profile: FrozenModelProfile,
    lineage: &WeightLineage,
    source: &Path,
    output: &Path,
) -> ServingResult<ConversionReport> {
    verify_pinned_release(lineage, source)?;
    let shape = shape_of(&read_source(source, "config.json")?)?;
    let tokenizer = read_hf_unigram_tokenizer(&read_source(source, "tokenizer.json")?)
        .map_err(|error| refused(format!("tokenizer.json: {error}")))?;

    // The vocabulary: the Unigram pieces in id order, then the added tokens above them, every id once.
    let pieces = tokenizer.pieces.len();
    let total =
        usize::try_from(shape.vocabulary).map_err(|_| refused("the vocabulary does not fit"))?;
    if pieces > total {
        return Err(refused(
            "tokenizer.json holds more pieces than config.json's vocabulary",
        ));
    }
    let mut tokens: Vec<Option<(String, f32, i32)>> = vec![None; total];
    for (slot, (spelling, score)) in tokens.iter_mut().zip(&tokenizer.pieces) {
        *slot = Some((spelling.clone(), *score as f32, TOKEN_TYPE_NORMAL));
    }
    for (id, spelling, special) in &tokenizer.added {
        let slot = tokens
            .get_mut(*id as usize)
            .ok_or_else(|| refused(format!("added token {id} is past the vocabulary")))?;
        let kind = match (spelling.as_str(), *special, slot.as_ref()) {
            // the four specials are Unigram pieces too: the piece's slot, retyped
            ("<s>" | "<pad>" | "</s>", true, Some((piece, _, _))) if piece == spelling => {
                TOKEN_TYPE_CONTROL
            }
            ("<unk>", true, Some((piece, _, _)))
                if piece == spelling && *id == tokenizer.unk_id =>
            {
                2
            }
            (_, true, None) => TOKEN_TYPE_CONTROL,
            (_, false, None) => TOKEN_TYPE_USER_DEFINED,
            _ => {
                return Err(refused(format!(
                    "added token {id} `{spelling}` is not one this reader admits"
                )));
            }
        };
        let score = slot.as_ref().map_or(0.0, |(_, score, _)| *score);
        *slot = Some((spelling.clone(), score, kind));
    }
    let tokens: Vec<(String, f32, i32)> = tokens
        .into_iter()
        .enumerate()
        .map(|(id, slot)| slot.ok_or_else(|| refused(format!("token {id} has no spelling"))))
        .collect::<ServingResult<_>>()?;
    let id_of = |spelling: &str| {
        tokens
            .iter()
            .position(|(text, _, _)| text == spelling)
            .and_then(|id| u32::try_from(id).ok())
            .ok_or_else(|| refused(format!("no `{spelling}` token")))
    };
    let (bos, padding, eos) = (id_of("<s>")?, id_of("<pad>")?, id_of("</s>")?);
    if (bos, padding, eos, tokenizer.unk_id) != (0, 1, 2, 3) {
        return Err(refused(
            "the framing tokens are not RoBERTa's 0, 1, 2 and 3",
        ));
    }

    let to_u32 = |value: u64, name: &str| {
        u32::try_from(value).map_err(|_| refused(format!("{name} does not fit 32 bits")))
    };
    let head_width = shape.width / shape.heads;
    let architecture = profile.architecture();
    let key = |suffix: &str| format!("{architecture}.{suffix}");
    let metadata: Vec<(String, WrittenValue)> = vec![
        ("general.architecture".to_owned(), WrittenValue::String(architecture.to_owned())),
        ("general.name".to_owned(), WrittenValue::String(lineage.repository.to_owned())),
        // 0 is ggml's `ALL_F32`.
        ("general.file_type".to_owned(), WrittenValue::Uint32(0)),
        (key("block_count"), WrittenValue::Uint32(to_u32(shape.layers, "layers")?)),
        (key("context_length"), WrittenValue::Uint32(to_u32(shape.positions, "positions")?)),
        (key("embedding_length"), WrittenValue::Uint32(to_u32(shape.width, "width")?)),
        (key("feed_forward_length"), WrittenValue::Uint32(to_u32(shape.feed_forward, "feed-forward width")?)),
        (key("attention.head_count"), WrittenValue::Uint32(to_u32(shape.heads, "heads")?)),
        (key("attention.head_count_kv"), WrittenValue::Uint32(to_u32(shape.heads, "heads")?)),
        (key("attention.key_length"), WrittenValue::Uint32(to_u32(head_width, "head width")?)),
        (key("attention.value_length"), WrittenValue::Uint32(to_u32(head_width, "head width")?)),
        (key("attention.layer_norm_epsilon"), WrittenValue::Float32(shape.epsilon)),
        (key("attention.causal"), WrittenValue::Bool(false)),
        ("tokenizer.ggml.model".to_owned(), WrittenValue::String("unigram".to_owned())),
        ("tokenizer.ggml.pre".to_owned(), WrittenValue::String("nfkc-metaspace".to_owned())),
        (
            "tokenizer.ggml.tokens".to_owned(),
            WrittenValue::StringArray(tokens.iter().map(|(text, _, _)| text.clone()).collect()),
        ),
        (
            "tokenizer.ggml.scores".to_owned(),
            WrittenValue::Float32Array(tokens.iter().map(|(_, score, _)| *score).collect()),
        ),
        (
            "tokenizer.ggml.token_type".to_owned(),
            WrittenValue::Int32Array(tokens.iter().map(|(_, _, kind)| *kind).collect()),
        ),
        ("tokenizer.ggml.bos_token_id".to_owned(), WrittenValue::Uint32(bos)),
        ("tokenizer.ggml.eos_token_id".to_owned(), WrittenValue::Uint32(eos)),
        ("tokenizer.ggml.unknown_token_id".to_owned(), WrittenValue::Uint32(tokenizer.unk_id)),
        ("tokenizer.ggml.padding_token_id".to_owned(), WrittenValue::Uint32(padding)),
        // RobertaProcessing frames a text `<s> … </s>`; a pair's middle `</s></s>` is the template's markup.
        ("tokenizer.ggml.add_bos_token".to_owned(), WrittenValue::Bool(true)),
        ("tokenizer.ggml.add_eos_token".to_owned(), WrittenValue::Bool(true)),
        ("tokenizer.ggml.add_space_prefix".to_owned(), WrittenValue::Bool(false)),
        ("tentaforge.lineage.repository".to_owned(), WrittenValue::String(lineage.repository.to_owned())),
        ("tentaforge.lineage.revision".to_owned(), WrittenValue::String(lineage.revision.to_owned())),
        (
            "tentaforge.lineage.files".to_owned(),
            WrittenValue::StringArray(
                lineage
                    .files
                    .iter()
                    .map(|file| format!("{} {} {}", file.path, file.bytes, crate::convert::hex(&file.sha256)))
                    .collect(),
            ),
        ),
        (
            "tentaforge.lineage.transformation".to_owned(),
            WrittenValue::String(
                "f32-as-released: token type 0 folded into the word table, the position table from row 2".to_owned(),
            ),
        ),
    ];

    let sources = source_tensors(lineage, source)?;
    let find = |published: &str| {
        sources
            .iter()
            .find(|(name, _)| name == published)
            .map(|(_, tensor)| tensor)
            .ok_or_else(|| refused(format!("no tensor `{published}`")))
    };
    let checked = |published: &str, expected: &[u64]| -> ServingResult<&SourceTensor> {
        let tensor = find(published)?;
        if tensor.shape != expected || tensor.dtype != tenta_model_formats::SafetensorsDtype::F32 {
            return Err(refused(format!(
                "`{published}` is {:?} {:?}, the configuration makes it F32 {expected:?}",
                tensor.dtype, tensor.shape
            )));
        }
        Ok(tensor)
    };
    let plan = copied_plan(&shape);
    let mut planned = Vec::with_capacity(plan.len() + 2);
    let mut used: Vec<Option<(&SourceTensor, Encoding)>> = Vec::with_capacity(plan.len() + 2);
    for (gguf, published, dimensions) in &plan {
        used.push(Some((checked(published, dimensions)?, Encoding::F32)));
        planned.push(PlannedTensor {
            name: gguf.clone(),
            dimensions: dimensions.iter().rev().copied().collect(),
            quantization: QuantizationType::F32,
        });
    }

    // The two computed tables, last: `write_converted` takes them in order after every copied tensor.
    let width = usize::try_from(shape.width).map_err(|_| refused("the width does not fit"))?;
    let mut words = widened(checked(
        "roberta.embeddings.word_embeddings.weight",
        &[shape.vocabulary, shape.width],
    )?)?;
    let token_type = widened(checked(
        "roberta.embeddings.token_type_embeddings.weight",
        &[1, shape.width],
    )?)?;
    for row in words.chunks_exact_mut(width) {
        for (value, added) in row.iter_mut().zip(&token_type) {
            *value += *added;
        }
    }
    let all_positions = widened(checked(
        "roberta.embeddings.position_embeddings.weight",
        &[shape.positions + 2, shape.width],
    )?)?;
    let positions = all_positions
        .get(2 * width..)
        .ok_or_else(|| refused("the position table is shorter than its padding offset"))?
        .to_vec();
    for (name, rows) in [
        ("token_embd.weight", shape.vocabulary),
        ("position_embd.weight", shape.positions),
    ] {
        planned.push(PlannedTensor {
            name: name.to_owned(),
            dimensions: vec![shape.width, rows],
            quantization: QuantizationType::F32,
        });
        used.push(None);
    }

    // every published tensor is written, once
    let named = |published: &str| {
        plan.iter().any(|(_, known, _)| known == published)
            || matches!(
                published,
                "roberta.embeddings.word_embeddings.weight"
                    | "roberta.embeddings.token_type_embeddings.weight"
                    | "roberta.embeddings.position_embeddings.weight"
            )
    };
    if let Some((name, _)) = sources.iter().find(|(name, _)| !named(name)) {
        return Err(refused(format!(
            "the release's tensor `{name}` has no place in the map"
        )));
    }

    let mut report = write_converted(output, &metadata, &planned, &used, &[words, positions])?;
    report.matches_profile =
        report.bytes == profile.file_len() && report.sha256 == profile.sha256();
    Ok(report)
}
