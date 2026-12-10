// =============================================================================
// File: bielik.rs
// Description: A whole-model CPU reference for the Bielik block: embeddings through every layer to the logits row, in f32, with no device involved at any point.
// Example: let row = whole_model_logits(&model, &shape, &tokens, &|_, _| {}, numeric, &mut budget)?;
// =============================================================================

use std::fmt;

use std::sync::Mutex;
use tenta_quant::{
    BlockDecodeBudget, BlockInput, K_QUANT_ELEMENTS, NumericRegistry, Q4_K_BLOCK_BYTES,
    Q6_K_BLOCK_BYTES, RegisteredSemanticRef, ScalarByteOrder, decode_block,
};

use crate::gguf::{ReferenceGgufError, ReferenceQuantization, ReferenceTensor};
use crate::{
    BIELIK_HEAD_ELEMENTS, BIELIK_KV_HEADS, BIELIK_MAX_CONTEXT, BIELIK_QUERY_HEADS, ReferenceError,
    gguf::ReferenceGguf, grouped_query_attention, quantized_row_dot, residual_add, rms_norm,
    rotary_interleaved,
};

struct KDecodeContext<'a> {
    registry: &'a NumericRegistry,
    q4: &'a RegisteredSemanticRef,
    q6: &'a RegisteredSemanticRef,
    budget: Mutex<&'a mut BlockDecodeBudget>,
}

impl KDecodeContext<'_> {
    fn decode(
        &self,
        profile: (&RegisteredSemanticRef, &str),
        block: &[u8],
        output: &mut [u32; K_QUANT_ELEMENTS],
    ) -> Result<(), ReferenceError> {
        let (storage, name) = profile;
        self.registry
            .require_standard_block_storage(storage, name)?;
        let mut budget = self
            .budget
            .lock()
            .map_err(|_| ReferenceError::NonFiniteOutput)?;
        decode_block(
            self.registry,
            storage,
            BlockInput {
                bytes: block,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            output,
            &mut budget,
        )?;
        Ok(())
    }
}

/// Tokens held in registers at once by the projection kernel. Chosen so one tile of hidden rows
/// stays in a core's private cache while a weight row is swept, which is a blocking no device
/// kernel of this tree uses.
const TOKEN_TILE: usize = 32;
/// Independent accumulator lanes inside one dot product. The reduction is therefore a sum of
/// sixteen partial sums, associated differently from both the serial fold of the operator
/// reference and any wavefront tree a device kernel builds.
const ACCUMULATOR_LANES: usize = 16;

/// Every width this reference needs, read from the model's own metadata. Nothing here is a literal
/// copied from the serving path: the file is the only source.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BielikShape {
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub feed_forward: usize,
    pub vocabulary: usize,
    pub rope_base: f32,
    pub epsilon: f32,
}

impl BielikShape {
    /// Reads the shape, refusing a file whose architecture or head geometry is not the one the
    /// attention operator of this crate is defined for.
    pub fn read(model: &ReferenceGguf) -> Result<Self, BielikError> {
        let architecture = model
            .metadata("general.architecture")
            .and_then(crate::gguf::ReferenceValue::as_text)
            .ok_or(BielikError::MissingMetadata("general.architecture"))?;
        if architecture != "llama" {
            return Err(BielikError::UnexpectedArchitecture(architecture.to_owned()));
        }
        let unsigned = |key: &'static str| -> Result<usize, BielikError> {
            model
                .metadata(key)
                .and_then(crate::gguf::ReferenceValue::as_usize)
                .ok_or(BielikError::MissingMetadata(key))
        };
        let float = |key: &'static str| -> Result<f32, BielikError> {
            model
                .metadata(key)
                .and_then(crate::gguf::ReferenceValue::as_f32)
                .ok_or(BielikError::MissingMetadata(key))
        };

        let head_dim = unsigned("llama.attention.key_length")?;
        let value_dim = unsigned("llama.attention.value_length")?;
        let rotary_dim = unsigned("llama.rope.dimension_count")?;
        let shape = Self {
            layers: unsigned("llama.block_count")?,
            hidden: unsigned("llama.embedding_length")?,
            heads: unsigned("llama.attention.head_count")?,
            kv_heads: unsigned("llama.attention.head_count_kv")?,
            head_dim,
            feed_forward: unsigned("llama.feed_forward_length")?,
            vocabulary: unsigned("llama.vocab_size")?,
            rope_base: float("llama.rope.freq_base")?,
            epsilon: float("llama.attention.layer_norm_rms_epsilon")?,
        };

        // The attention operator of this crate is defined for one head geometry, and the whole
        // point of a reference is that it refuses a model it was not defined for rather than
        // producing a plausible number for it.
        if shape.heads != BIELIK_QUERY_HEADS
            || shape.kv_heads != BIELIK_KV_HEADS
            || shape.head_dim != BIELIK_HEAD_ELEMENTS
            || value_dim != BIELIK_HEAD_ELEMENTS
            || rotary_dim != BIELIK_HEAD_ELEMENTS
            || shape.heads * shape.head_dim != shape.hidden
        {
            return Err(BielikError::UnsupportedGeometry {
                heads: shape.heads,
                kv_heads: shape.kv_heads,
                head_dim: shape.head_dim,
                value_dim,
                rotary_dim,
                hidden: shape.hidden,
            });
        }
        if shape.layers == 0 || shape.vocabulary == 0 || shape.feed_forward == 0 {
            return Err(BielikError::DegenerateWidths {
                layers: shape.layers,
                vocabulary: shape.vocabulary,
                feed_forward: shape.feed_forward,
            });
        }
        if !shape.rope_base.is_finite() || shape.rope_base <= 0.0 {
            return Err(BielikError::InvalidRopeBase(shape.rope_base));
        }
        if !shape.epsilon.is_finite() || shape.epsilon <= 0.0 {
            return Err(BielikError::InvalidEpsilon(shape.epsilon));
        }
        Ok(shape)
    }

    pub const fn kv_row(&self) -> usize {
        self.kv_heads * self.head_dim
    }
}

/// The rank-one and rank-two entries of a logits row, with the gap between them. The gap is what
/// decides whether an agreement with a frozen token is evidence or a coin toss.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogitRanking {
    pub top_token: usize,
    pub top_logit: f32,
    pub runner_up_token: usize,
    pub runner_up_logit: f32,
    pub gap: f32,
}

/// Ranks a logits row. A non-finite entry is a refusal, not a value that loses a comparison: the
/// ordering is written as a negated partial order so a `NaN` cannot slip through an inverted test.
pub fn rank_logits(logits: &[f32]) -> Result<LogitRanking, ReferenceError> {
    if logits.len() < 2 {
        return Err(ReferenceError::InvalidElementCount(logits.len()));
    }
    if logits.iter().any(|value| !value.is_finite()) {
        return Err(ReferenceError::NonFiniteInput);
    }
    let mut top = 0usize;
    let mut runner_up = 1usize;
    if !logits[0].ge(&logits[1]) {
        top = 1;
        runner_up = 0;
    }
    for (index, value) in logits.iter().enumerate().skip(2) {
        if !value.le(&logits[top]) {
            runner_up = top;
            top = index;
        } else if !value.le(&logits[runner_up]) {
            runner_up = index;
        }
    }
    Ok(LogitRanking {
        top_token: top,
        top_logit: logits[top],
        runner_up_token: runner_up,
        runner_up_logit: logits[runner_up],
        gap: logits[top] - logits[runner_up],
    })
}

/// Called once per finished layer with the layer index and the Euclidean norm of the last token's
/// hidden row, so a run that takes minutes can be watched rather than guessed at.
pub type LayerObserver<'a> = &'a dyn Fn(usize, f32);

/// The whole model, on the CPU, in `f32`: embedding rows, every layer, the final normalization and
/// the head projection, for the prompt as given. No device, no device-produced input, no stage
/// taken on trust.
///
/// The prompt is prefilled as a whole: the projections run over every position at once, and each
/// position then attends over the prefix ending at itself. The returned row is the logits at the
/// last position, which is the row the greedy first token comes from.
pub fn whole_model_logits(
    model: &ReferenceGguf,
    shape: &BielikShape,
    tokens: &[usize],
    observer: LayerObserver<'_>,
    numeric: (
        &NumericRegistry,
        &RegisteredSemanticRef,
        &RegisteredSemanticRef,
    ),
    budget: &mut BlockDecodeBudget,
) -> Result<Vec<f32>, BielikError> {
    let count = tokens.len();
    if count == 0 || count > BIELIK_MAX_CONTEXT {
        return Err(BielikError::InvalidPromptLength(count));
    }
    if let Some(token) = tokens.iter().find(|token| **token >= shape.vocabulary) {
        return Err(BielikError::TokenOutsideVocabulary(*token));
    }

    numeric
        .0
        .require_standard_block_storage(numeric.1, "gguf-q4-k")
        .map_err(ReferenceError::from)?;
    numeric
        .0
        .require_standard_block_storage(numeric.2, "gguf-q6-k")
        .map_err(ReferenceError::from)?;
    let context = KDecodeContext {
        registry: numeric.0,
        q4: numeric.1,
        q6: numeric.2,
        budget: Mutex::new(budget),
    };
    let mut hidden = embedding_rows(model, shape, tokens, &context)?;

    for layer in 0..shape.layers {
        let attn_norm = weight_vector(model, &format!("blk.{layer}.attn_norm.weight"), shape)?;
        let ffn_norm = weight_vector(model, &format!("blk.{layer}.ffn_norm.weight"), shape)?;

        let mut normed = vec![0.0f32; count * shape.hidden];
        for token in 0..count {
            let row = &hidden[token * shape.hidden..(token + 1) * shape.hidden];
            let normalized = rms_norm(row, &attn_norm, shape.epsilon)?;
            normed[token * shape.hidden..(token + 1) * shape.hidden].copy_from_slice(&normalized);
        }

        let mixed = attention_block(model, shape, layer, &normed, count, &context)?;
        for token in 0..count {
            let span = token * shape.hidden..(token + 1) * shape.hidden;
            let sum = residual_add(&hidden[span.clone()], &mixed[span.clone()])?;
            hidden[span].copy_from_slice(&sum);
        }
        drop(mixed);

        for token in 0..count {
            let row = &hidden[token * shape.hidden..(token + 1) * shape.hidden];
            let normalized = rms_norm(row, &ffn_norm, shape.epsilon)?;
            normed[token * shape.hidden..(token + 1) * shape.hidden].copy_from_slice(&normalized);
        }
        let projected = feed_forward_block(model, shape, layer, &normed, count, &context)?;
        for token in 0..count {
            let span = token * shape.hidden..(token + 1) * shape.hidden;
            let sum = residual_add(&hidden[span.clone()], &projected[span.clone()])?;
            hidden[span].copy_from_slice(&sum);
        }

        let last = &hidden[(count - 1) * shape.hidden..];
        let norm = last
            .iter()
            .fold(0.0f32, |sum, value| sum + value * value)
            .sqrt();
        observer(layer, norm);
    }

    let output_norm = weight_vector(model, "output_norm.weight", shape)?;
    let last = rms_norm(
        &hidden[(count - 1) * shape.hidden..],
        &output_norm,
        shape.epsilon,
    )?;
    head_projection(model, shape, &last, &context)
}

/// The embedding table is read one row per prompt position rather than dequantized whole: the table
/// alone is tens of gigabytes in `f32` and the prompt touches at most a few hundred of its rows.
fn embedding_rows(
    model: &ReferenceGguf,
    shape: &BielikShape,
    tokens: &[usize],
    context: &KDecodeContext<'_>,
) -> Result<Vec<f32>, BielikError> {
    let tensor = model.tensor("token_embd.weight")?;
    expect_shape(tensor, shape.hidden, shape.vocabulary)?;
    if tensor.quantization != ReferenceQuantization::Q4K {
        return Err(BielikError::UnexpectedTensorFormat {
            tensor: tensor.name.clone(),
            format: tensor.quantization,
        });
    }
    let elements = tokens
        .len()
        .checked_mul(shape.hidden)
        .ok_or(ReferenceError::SizeOverflow)?;
    let mut rows = vec![0.0f32; elements];
    for (index, token) in tokens.iter().enumerate() {
        let bytes = model.read_rows(tensor, *token, 1)?;
        let mut cursor = index * shape.hidden;
        for block in bytes.as_chunks::<Q4_K_BLOCK_BYTES>().0 {
            let mut values = [0_u32; K_QUANT_ELEMENTS];
            context.decode((context.q4, "gguf-q4-k"), block, &mut values)?;
            for (slot, value) in rows[cursor..cursor + K_QUANT_ELEMENTS]
                .iter_mut()
                .zip(values)
            {
                *slot = f32::from_bits(value);
            }
            cursor += K_QUANT_ELEMENTS;
        }
    }
    Ok(rows)
}

/// One attention block: the four projections, the rotary on both query and key, causal grouped
/// attention over the prefix, and the output projection.
fn attention_block(
    model: &ReferenceGguf,
    shape: &BielikShape,
    layer: usize,
    normed: &[f32],
    count: usize,
    context: &KDecodeContext<'_>,
) -> Result<Vec<f32>, BielikError> {
    let mut queries = project_named(
        model,
        &format!("blk.{layer}.attn_q.weight"),
        shape.hidden,
        shape.hidden,
        normed,
        count,
        context,
    )?;
    let mut keys = project_named(
        model,
        &format!("blk.{layer}.attn_k.weight"),
        shape.hidden,
        shape.kv_row(),
        normed,
        count,
        context,
    )?;
    let values = project_named(
        model,
        &format!("blk.{layer}.attn_v.weight"),
        shape.hidden,
        shape.kv_row(),
        normed,
        count,
        context,
    )?;

    let head_dim = shape.head_dim;
    let base = shape.rope_base;
    rotate_rows(&mut queries, count, shape.hidden, head_dim, base)?;
    rotate_rows(&mut keys, count, shape.kv_row(), head_dim, base)?;

    let mut attended = vec![0.0f32; count * shape.hidden];
    let mut failure: Option<ReferenceError> = None;
    let threads = worker_count(count);
    let per_thread = count.div_ceil(threads);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for (band, slice) in attended.chunks_mut(per_thread * shape.hidden).enumerate() {
            let first = band * per_thread;
            let queries = &queries;
            let keys = &keys;
            let values = &values;
            handles.push(scope.spawn(move || {
                for (offset, row) in slice.chunks_mut(shape.hidden).enumerate() {
                    let token = first + offset;
                    let context = token + 1;
                    let span = context * shape.kv_row();
                    let head = grouped_query_attention(
                        &queries[token * shape.hidden..(token + 1) * shape.hidden],
                        &keys[..span],
                        &values[..span],
                        context,
                    )?;
                    row.copy_from_slice(&head);
                }
                Ok::<(), ReferenceError>(())
            }));
        }
        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    failure.get_or_insert(error);
                }
                Err(_) => {
                    failure.get_or_insert(ReferenceError::NonFiniteOutput);
                }
            }
        }
    });
    if let Some(error) = failure {
        return Err(BielikError::Reference(error));
    }

    project_named(
        model,
        &format!("blk.{layer}.attn_output.weight"),
        shape.hidden,
        shape.hidden,
        &attended,
        count,
        context,
    )
}

/// The gated feed-forward block. The three weight tensors are held one at a time: each is a quarter
/// of a gigabyte in `f32` and none of them is needed after its own product.
fn feed_forward_block(
    model: &ReferenceGguf,
    shape: &BielikShape,
    layer: usize,
    normed: &[f32],
    count: usize,
    context: &KDecodeContext<'_>,
) -> Result<Vec<f32>, BielikError> {
    let gate = project_named(
        model,
        &format!("blk.{layer}.ffn_gate.weight"),
        shape.hidden,
        shape.feed_forward,
        normed,
        count,
        context,
    )?;
    let up = project_named(
        model,
        &format!("blk.{layer}.ffn_up.weight"),
        shape.hidden,
        shape.feed_forward,
        normed,
        count,
        context,
    )?;
    let mut activated = vec![0.0f32; count * shape.feed_forward];
    for token in 0..count {
        let span = token * shape.feed_forward..(token + 1) * shape.feed_forward;
        let row = crate::gated_silu(&gate[span.clone()], &up[span.clone()])?;
        activated[span].copy_from_slice(&row);
    }
    drop(gate);
    drop(up);
    project_named(
        model,
        &format!("blk.{layer}.ffn_down.weight"),
        shape.feed_forward,
        shape.hidden,
        &activated,
        count,
        context,
    )
}

/// The head is a hundred megabytes of blocks. Each vocabulary row is decoded once, reduced by the
/// crate's own quantized row operator, and dropped, so the whole table never exists as floats.
fn head_projection(
    model: &ReferenceGguf,
    shape: &BielikShape,
    last: &[f32],
    context: &KDecodeContext<'_>,
) -> Result<Vec<f32>, BielikError> {
    let tensor = model.tensor("output.weight")?;
    expect_shape(tensor, shape.hidden, shape.vocabulary)?;
    if tensor.quantization != ReferenceQuantization::Q6K {
        return Err(BielikError::UnexpectedTensorFormat {
            tensor: tensor.name.clone(),
            format: tensor.quantization,
        });
    }
    let row_bytes = (shape.hidden / K_QUANT_ELEMENTS)
        .checked_mul(Q6_K_BLOCK_BYTES)
        .ok_or(ReferenceError::SizeOverflow)?;
    let bytes = model.read_rows(tensor, 0, shape.vocabulary)?;
    let mut logits = vec![0.0f32; shape.vocabulary];
    let mut failure: Option<ReferenceError> = None;
    let threads = worker_count(shape.vocabulary);
    let per_thread = shape.vocabulary.div_ceil(threads);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for (band, slice) in logits.chunks_mut(per_thread).enumerate() {
            let first = band * per_thread;
            let bytes = &bytes;
            handles.push(scope.spawn(move || {
                for (offset, slot) in slice.iter_mut().enumerate() {
                    let row = first + offset;
                    *slot = quantized_row_dot(
                        context.registry,
                        context.q6,
                        ("gguf-q6-k", Q6_K_BLOCK_BYTES),
                        &bytes[row * row_bytes..(row + 1) * row_bytes],
                        last,
                        |block, output| context.decode((context.q6, "gguf-q6-k"), block, output),
                    )?;
                }
                Ok::<(), ReferenceError>(())
            }));
        }
        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    failure.get_or_insert(error);
                }
                Err(_) => {
                    failure.get_or_insert(ReferenceError::NonFiniteOutput);
                }
            }
        }
    });
    match failure {
        Some(error) => Err(BielikError::Reference(error)),
        None => Ok(logits),
    }
}

/// Applies the rotary to every head of every position of a projected stream.
fn rotate_rows(
    stream: &mut [f32],
    count: usize,
    row: usize,
    head_dim: usize,
    base: f32,
) -> Result<(), BielikError> {
    let mut failure: Option<ReferenceError> = None;
    let threads = worker_count(count);
    let per_thread = count.div_ceil(threads);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for (band, slice) in stream.chunks_mut(per_thread * row).enumerate() {
            let first = band * per_thread;
            handles.push(scope.spawn(move || {
                for (offset, position_row) in slice.chunks_mut(row).enumerate() {
                    let position =
                        u32::try_from(first + offset).map_err(|_| ReferenceError::SizeOverflow)?;
                    for head in position_row.chunks_mut(head_dim) {
                        let rotated = rotary_interleaved(head, position, base)?;
                        head.copy_from_slice(&rotated);
                    }
                }
                Ok::<(), ReferenceError>(())
            }));
        }
        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    failure.get_or_insert(error);
                }
                Err(_) => {
                    failure.get_or_insert(ReferenceError::NonFiniteOutput);
                }
            }
        }
    });
    match failure {
        Some(error) => Err(BielikError::Reference(error)),
        None => Ok(()),
    }
}

/// Reads a one-dimensional `f32` weight vector, refusing anything that is not exactly that.
fn weight_vector(
    model: &ReferenceGguf,
    name: &str,
    shape: &BielikShape,
) -> Result<Vec<f32>, BielikError> {
    let tensor = model.tensor(name)?;
    expect_shape(tensor, shape.hidden, 1)?;
    if tensor.quantization != ReferenceQuantization::F32 {
        return Err(BielikError::UnexpectedTensorFormat {
            tensor: tensor.name.clone(),
            format: tensor.quantization,
        });
    }
    let bytes = model.read_rows(tensor, 0, 1)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect())
}

/// Dequantizes a weight tensor and multiplies it by every prompt position at once.
fn project_named(
    model: &ReferenceGguf,
    name: &str,
    columns: usize,
    rows: usize,
    input: &[f32],
    count: usize,
    context: &KDecodeContext<'_>,
) -> Result<Vec<f32>, BielikError> {
    let tensor = model.tensor(name)?;
    expect_shape(tensor, columns, rows)?;
    let expected = count
        .checked_mul(columns)
        .ok_or(ReferenceError::SizeOverflow)?;
    if input.len() != expected {
        return Err(BielikError::InputShape {
            tensor: tensor.name.clone(),
            expected,
            actual: input.len(),
        });
    }
    let weight = dequantize(model, tensor, context)?;
    Ok(project(&weight, rows, columns, input, count))
}

/// Decodes a whole quantized tensor to `f32`, one band of rows per worker.
fn dequantize(
    model: &ReferenceGguf,
    tensor: &ReferenceTensor,
    context: &KDecodeContext<'_>,
) -> Result<Vec<f32>, BielikError> {
    let columns = tensor.columns()?;
    let rows = tensor.rows()?;
    let row_bytes = tensor.quantization.row_bytes(columns)?;
    let bytes = model.read_rows(tensor, 0, rows)?;
    let elements = rows
        .checked_mul(columns)
        .ok_or(ReferenceError::SizeOverflow)?;
    let mut values = vec![0.0f32; elements];
    let threads = worker_count(rows);
    let per_thread = rows.div_ceil(threads);
    let format = tensor.quantization;
    let mut failure: Option<ReferenceError> = None;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for (band, slice) in values.chunks_mut(per_thread * columns).enumerate() {
            let first = band * per_thread;
            let bytes = &bytes;
            handles.push(scope.spawn(move || {
                for (offset, row) in slice.chunks_mut(columns).enumerate() {
                    let source =
                        &bytes[(first + offset) * row_bytes..(first + offset + 1) * row_bytes];
                    decode_row(format, source, row, context)?;
                }
                Ok::<(), ReferenceError>(())
            }));
        }
        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    failure.get_or_insert(error);
                }
                Err(_) => {
                    failure.get_or_insert(ReferenceError::NonFiniteOutput);
                }
            }
        }
    });
    match failure {
        Some(error) => Err(BielikError::Reference(error)),
        None => Ok(values),
    }
}

fn decode_row(
    format: ReferenceQuantization,
    source: &[u8],
    row: &mut [f32],
    context: &KDecodeContext<'_>,
) -> Result<(), ReferenceError> {
    let expected = match format {
        // The Bielik files carry no `Q5_K`, `Q8_0`, F16 or BF16; the reader decodes them for the
        // other references only.
        ReferenceQuantization::Q5K
        | ReferenceQuantization::Q8_0
        | ReferenceQuantization::F16
        | ReferenceQuantization::Bf16
        | ReferenceQuantization::Mxfp4
        | ReferenceQuantization::Q4_0
        | ReferenceQuantization::Iq4Nl
        | ReferenceQuantization::I8
        | ReferenceQuantization::I64 => {
            return Err(ReferenceError::InvalidQuantizedRowElements(row.len()));
        }
        ReferenceQuantization::F32 => row.len().checked_mul(4),
        ReferenceQuantization::Q4K | ReferenceQuantization::Q6K => {
            if !row.len().is_multiple_of(K_QUANT_ELEMENTS) {
                return Err(ReferenceError::InvalidQuantizedRowElements(row.len()));
            }
            let block_bytes = if format == ReferenceQuantization::Q4K {
                Q4_K_BLOCK_BYTES
            } else {
                Q6_K_BLOCK_BYTES
            };
            (row.len() / K_QUANT_ELEMENTS).checked_mul(block_bytes)
        }
    }
    .ok_or(ReferenceError::SizeOverflow)?;
    if source.len() != expected {
        return Err(ReferenceError::InvalidQuantizedRowBytes {
            expected,
            actual: source.len(),
        });
    }
    match format {
        ReferenceQuantization::F32 => {
            for (slot, word) in row.iter_mut().zip(source.as_chunks::<4>().0.iter()) {
                *slot = f32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            }
        }
        ReferenceQuantization::Q4K => {
            for (slot, block) in row
                .chunks_mut(K_QUANT_ELEMENTS)
                .zip(source.as_chunks::<Q4_K_BLOCK_BYTES>().0.iter())
            {
                let mut bits = [0_u32; K_QUANT_ELEMENTS];
                context.decode((context.q4, "gguf-q4-k"), block, &mut bits)?;
                for (value, word) in slot.iter_mut().zip(bits) {
                    *value = f32::from_bits(word);
                }
            }
        }
        ReferenceQuantization::Q5K
        | ReferenceQuantization::Q8_0
        | ReferenceQuantization::F16
        | ReferenceQuantization::Bf16
        | ReferenceQuantization::Mxfp4
        | ReferenceQuantization::Q4_0
        | ReferenceQuantization::Iq4Nl
        | ReferenceQuantization::I8
        | ReferenceQuantization::I64 => {}
        ReferenceQuantization::Q6K => {
            for (slot, block) in row
                .chunks_mut(K_QUANT_ELEMENTS)
                .zip(source.as_chunks::<Q6_K_BLOCK_BYTES>().0.iter())
            {
                let mut bits = [0_u32; K_QUANT_ELEMENTS];
                context.decode((context.q6, "gguf-q6-k"), block, &mut bits)?;
                for (value, word) in slot.iter_mut().zip(bits) {
                    *value = f32::from_bits(word);
                }
            }
        }
    }
    Ok(())
}

/// `output[token][row] = weight[row] . input[token]`.
///
/// The blocking is the reference's own: positions are cut into tiles that stay in a core's private
/// cache, each worker owns a band of output rows, and every dot product is reduced over sixteen
/// independent lanes. None of those three choices is shared with any device kernel of this tree,
/// which is what makes a comparison against it mean something.
fn project(weight: &[f32], rows: usize, columns: usize, input: &[f32], count: usize) -> Vec<f32> {
    let mut transposed = vec![0.0f32; rows * count];
    let threads = worker_count(rows);
    let per_thread = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        for (band, slice) in transposed.chunks_mut(per_thread * count).enumerate() {
            let first = band * per_thread;
            scope.spawn(move || {
                let mut tile_start = 0usize;
                while tile_start < count {
                    let tile_end = (tile_start + TOKEN_TILE).min(count);
                    for (offset, destination) in slice.chunks_mut(count).enumerate() {
                        let row =
                            &weight[(first + offset) * columns..(first + offset + 1) * columns];
                        for token in tile_start..tile_end {
                            destination[token] =
                                lane_dot(row, &input[token * columns..(token + 1) * columns]);
                        }
                    }
                    tile_start = tile_end;
                }
            });
        }
    });

    let mut output = vec![0.0f32; count * rows];
    transpose(&transposed, rows, count, &mut output);
    output
}

/// A dot product reduced over `ACCUMULATOR_LANES` independent partial sums, then folded pairwise.
fn lane_dot(left: &[f32], right: &[f32]) -> f32 {
    let mut lanes = [0.0f32; ACCUMULATOR_LANES];
    let mut index = 0usize;
    while index + ACCUMULATOR_LANES <= left.len() {
        let left_chunk = &left[index..index + ACCUMULATOR_LANES];
        let right_chunk = &right[index..index + ACCUMULATOR_LANES];
        for (lane, (a, b)) in lanes.iter_mut().zip(left_chunk.iter().zip(right_chunk)) {
            *lane += a * b;
        }
        index += ACCUMULATOR_LANES;
    }
    let mut tail = 0.0f32;
    while index < left.len() {
        tail += left[index] * right[index];
        index += 1;
    }
    let mut width = ACCUMULATOR_LANES;
    while width > 1 {
        let half = width / 2;
        let (low, high) = lanes[..width].split_at_mut(half);
        for (slot, value) in low.iter_mut().zip(high.iter()) {
            *slot += *value;
        }
        width = half;
    }
    lanes[0] + tail
}

/// Cache-blocked transpose from `[rows][count]` to `[count][rows]`.
fn transpose(source: &[f32], rows: usize, count: usize, destination: &mut [f32]) {
    const TILE: usize = 64;
    let mut row_start = 0usize;
    while row_start < rows {
        let row_end = (row_start + TILE).min(rows);
        let mut column_start = 0usize;
        while column_start < count {
            let column_end = (column_start + TILE).min(count);
            for row in row_start..row_end {
                for column in column_start..column_end {
                    destination[column * rows + row] = source[row * count + column];
                }
            }
            column_start = column_end;
        }
        row_start = row_end;
    }
}

/// Workers for a job of `units` independent units: never more workers than units, and never more
/// than the machine reports. A machine that cannot report falls back to one worker, which is slow
/// and correct rather than fast and guessed.
fn worker_count(units: usize) -> usize {
    let available = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    available.min(units).max(1)
}

fn expect_shape(tensor: &ReferenceTensor, columns: usize, rows: usize) -> Result<(), BielikError> {
    let actual_columns = tensor.columns()?;
    let actual_rows = tensor.rows()?;
    if actual_columns != columns || actual_rows != rows {
        return Err(BielikError::TensorShape {
            tensor: tensor.name.clone(),
            expected: (columns, rows),
            actual: (actual_columns, actual_rows),
        });
    }
    Ok(())
}

#[derive(Debug)]
pub enum BielikError {
    Gguf(ReferenceGgufError),
    Reference(ReferenceError),
    MissingMetadata(&'static str),
    UnexpectedArchitecture(String),
    UnsupportedGeometry {
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        value_dim: usize,
        rotary_dim: usize,
        hidden: usize,
    },
    DegenerateWidths {
        layers: usize,
        vocabulary: usize,
        feed_forward: usize,
    },
    InvalidRopeBase(f32),
    InvalidEpsilon(f32),
    InvalidPromptLength(usize),
    TokenOutsideVocabulary(usize),
    UnexpectedTensorFormat {
        tensor: String,
        format: ReferenceQuantization,
    },
    TensorShape {
        tensor: String,
        expected: (usize, usize),
        actual: (usize, usize),
    },
    InputShape {
        tensor: String,
        expected: usize,
        actual: usize,
    },
}

impl fmt::Display for BielikError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf(error) => write!(formatter, "{error}"),
            Self::Reference(error) => write!(formatter, "{error}"),
            Self::MissingMetadata(key) => {
                write!(formatter, "the model declares no `{key}`")
            }
            Self::UnexpectedArchitecture(_)
            | Self::UnsupportedGeometry { .. }
            | Self::DegenerateWidths { .. }
            | Self::InvalidRopeBase(_)
            | Self::InvalidEpsilon(_)
            | Self::InvalidPromptLength(_)
            | Self::TokenOutsideVocabulary(_)
            | Self::UnexpectedTensorFormat { .. }
            | Self::TensorShape { .. }
            | Self::InputShape { .. } => write!(formatter, "{self:?}"),
        }
    }
}

impl std::error::Error for BielikError {}

impl From<ReferenceGgufError> for BielikError {
    fn from(error: ReferenceGgufError) -> Self {
        Self::Gguf(error)
    }
}

impl From<ReferenceError> for BielikError {
    fn from(error: ReferenceError) -> Self {
        Self::Reference(error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_k_rows_charge_one_retained_operation_budget() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let reference = |name| {
            RegisteredSemanticRef::of(
                registry
                    .resolve(&tenta_quant::standard_alias(&registry, name).expect("identity"))
                    .expect("entry"),
            )
            .expect("reference")
        };
        let q4 = reference("gguf-q4-k");
        let q6 = reference("gguf-q6-k");
        let mut budget = BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
            blocks: 2,
            input_bytes: 354,
            output_elements: 512,
        });
        {
            let context = KDecodeContext {
                registry: &registry,
                q4: &q4,
                q6: &q6,
                budget: Mutex::new(&mut budget),
            };
            std::thread::scope(|scope| {
                let first = scope.spawn(|| {
                    let mut row = [1.0_f32; K_QUANT_ELEMENTS];
                    decode_row(
                        ReferenceQuantization::Q4K,
                        &[0; Q4_K_BLOCK_BYTES],
                        &mut row,
                        &context,
                    )
                    .expect("Q4 row");
                    assert!(row.iter().all(|value| value.to_bits() == 0));
                });
                let second = scope.spawn(|| {
                    let mut row = [1.0_f32; K_QUANT_ELEMENTS];
                    decode_row(
                        ReferenceQuantization::Q6K,
                        &[0; Q6_K_BLOCK_BYTES],
                        &mut row,
                        &context,
                    )
                    .expect("Q6 row");
                    assert!(row.iter().all(|value| value.to_bits() == 0x8000_0000));
                });
                first.join().expect("Q4 worker");
                second.join().expect("Q6 worker");
            });
            let mut row = [17.0; K_QUANT_ELEMENTS];
            assert_eq!(
                decode_row(
                    ReferenceQuantization::Q4K,
                    &[0; Q4_K_BLOCK_BYTES],
                    &mut row,
                    &context
                ),
                Err(ReferenceError::Numeric(
                    tenta_quant::NumericError::BlockDecode(
                        tenta_quant::BlockDecodeDefect::BlockLimit
                    )
                ))
            );
            assert_eq!(row, [17.0; K_QUANT_ELEMENTS]);
        }
        assert_eq!(
            (
                budget.blocks(),
                budget.input_bytes(),
                budget.output_elements()
            ),
            (2, 354, 512)
        );
    }

    #[test]
    fn k_row_geometry_refuses_before_shared_decoder_work() {
        let registry = NumericRegistry::with_standard_formats().expect("standard registry");
        let reference = |name| {
            RegisteredSemanticRef::of(
                registry
                    .resolve(&tenta_quant::standard_alias(&registry, name).expect("identity"))
                    .expect("entry"),
            )
            .expect("reference")
        };
        let q4 = reference("gguf-q4-k");
        let q6 = reference("gguf-q6-k");
        let mut budget = BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
            blocks: 1,
            input_bytes: 144,
            output_elements: 256,
        });
        let before = budget;
        {
            let context = KDecodeContext {
                registry: &registry,
                q4: &q4,
                q6: &q6,
                budget: Mutex::new(&mut budget),
            };
            let mut partial = [17.0; 255];
            assert_eq!(
                decode_row(
                    ReferenceQuantization::Q4K,
                    &[0; 144],
                    &mut partial,
                    &context
                ),
                Err(ReferenceError::InvalidQuantizedRowElements(255))
            );
            assert_eq!(partial, [17.0; 255]);
            let mut row = [17.0; 256];
            assert_eq!(
                decode_row(ReferenceQuantization::Q4K, &[0; 145], &mut row, &context),
                Err(ReferenceError::InvalidQuantizedRowBytes {
                    expected: 144,
                    actual: 145
                })
            );
            assert_eq!(row, [17.0; 256]);
        }
        assert_eq!(budget, before);
    }

    #[test]
    fn the_lane_reduction_agrees_with_a_hand_summed_dot_product() {
        let left: Vec<f32> = (0..70).map(|index| (index as f32) * 0.5).collect();
        let right: Vec<f32> = (0..70).map(|index| 1.0 - (index as f32) * 0.01).collect();
        let mut expected = 0.0f64;
        for (a, b) in left.iter().zip(&right) {
            expected += f64::from(*a) * f64::from(*b);
        }
        let actual = lane_dot(&left, &right);
        assert!(
            (f64::from(actual) - expected).abs() < 1.0e-3,
            "{actual} vs {expected}"
        );
    }

    #[test]
    fn the_lane_reduction_reads_the_tail_past_the_last_whole_group() {
        // Seventeen elements: one full group of sixteen and a tail of one, which a kernel that
        // forgot the tail would silently drop.
        let left = vec![1.0f32; ACCUMULATOR_LANES + 1];
        assert_eq!(lane_dot(&left, &left), (ACCUMULATOR_LANES + 1) as f32);
    }

    #[test]
    fn the_projection_matches_a_hand_multiplied_matrix() {
        // weight is two rows of three columns, input is two positions of three elements
        let weight = [1.0f32, 2.0, 3.0, -1.0, 0.0, 1.0];
        let input = [1.0f32, 1.0, 1.0, 2.0, 0.0, -1.0];
        let output = project(&weight, 2, 3, &input, 2);
        assert_eq!(output, vec![6.0, 0.0, -1.0, -3.0]);
    }

    #[test]
    fn the_transpose_moves_every_element_to_its_own_place() {
        let source: Vec<f32> = (0..6).map(|index| index as f32).collect();
        let mut destination = vec![0.0f32; 6];
        transpose(&source, 2, 3, &mut destination);
        assert_eq!(destination, vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    }

    #[test]
    fn ranking_finds_both_ranks_and_the_gap() {
        let ranking = rank_logits(&[0.5, 3.0, -1.0, 2.0]).expect("finite row");
        assert_eq!(ranking.top_token, 1);
        assert_eq!(ranking.runner_up_token, 3);
        assert_eq!(ranking.gap, 1.0);
    }

    #[test]
    fn ranking_refuses_a_row_that_is_not_a_number() {
        assert_eq!(
            rank_logits(&[1.0, f32::NAN]),
            Err(ReferenceError::NonFiniteInput)
        );
        assert_eq!(
            rank_logits(&[1.0]),
            Err(ReferenceError::InvalidElementCount(1))
        );
    }

    #[test]
    fn ranking_handles_a_leading_maximum_and_a_trailing_one() {
        let leading = rank_logits(&[9.0, 1.0, 2.0]).expect("finite row");
        assert_eq!((leading.top_token, leading.runner_up_token), (0, 2));
        let trailing = rank_logits(&[1.0, 2.0, 9.0]).expect("finite row");
        assert_eq!((trailing.top_token, trailing.runner_up_token), (2, 1));
    }
}
