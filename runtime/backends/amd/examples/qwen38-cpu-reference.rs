// =============================================================================
// File: qwen38-cpu-reference.rs
// Description: Runs a whole frozen Qwen 3.5-family model (qwen38-27b Q4_K_M or qwen36-27b NVFP4) on the CPU, both block layouts and every operation exactly as the architecture defines them, and checks the greedy token against the frozen record, or scores a token sequence teacher-forced. This is the ground truth every device kernel of this path is then measured against.
// Example: cargo run --release -p tenta-backend-amd --features amd --example qwen38-cpu-reference [-- --model <path> --tokens <ids> --score-from <n>]
// =============================================================================

use std::io;
use std::time::Instant;
use tenta_core_types::LayerKind;
use tenta_model_formats::{
    FrozenGguf, FrozenModelProfile, GgufLimits, MAX_PAYLOAD_READ_BYTES, QuantizationType,
    TensorPayload,
};

/// Bytes of one NVFP4 block (GGML type 40): four E4M3 scales, then thirty-two code bytes.
const GGML_NVFP4_BLOCK_BYTES: usize = 36;

/// One NVFP4 block's sixty-four values, exactly as GGML defines them: element `j` of sub-block `s`
/// is the E2M1 code in the low nibble of `qs[8s + j]` (`j < 8`) or the high nibble of
/// `qs[8s + j - 8]`, times the sub-block's unsigned E4M3 scale, times the tensor's scale. Computed
/// in double and rounded once, so the reference carries no rounding of its own beyond that.
fn decode_nvfp4_block(block: &[u8], tensor_scale: f32) -> [f32; 64] {
    const MAGNITUDE: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mut values = [0f32; 64];
    for sub in 0..4 {
        let byte = block[sub];
        let exponent = i32::from((byte >> 3) & 0x0f);
        let mantissa = f64::from(byte & 7);
        let scale = if byte == 0x7f {
            0.0
        } else if exponent == 0 {
            mantissa * 2f64.powi(-9)
        } else {
            (1.0 + mantissa / 8.0) * 2f64.powi(exponent - 7)
        };
        for j in 0..16 {
            let code = if j < 8 {
                block[4 + 8 * sub + j] & 0x0f
            } else {
                block[4 + 8 * sub + j - 8] >> 4
            };
            let magnitude = MAGNITUDE[usize::from(code & 7)];
            let value = if code & 8 != 0 { -magnitude } else { magnitude };
            values[sub * 16 + j] = (value * scale * f64::from(tensor_scale)) as f32;
        }
    }
    values
}
use tenta_reference::qwen::{
    QwenShape, attend, conv_step, delta_net_step, l2_norm, rms_norm, rotate_head, sigmoid, silu,
    softplus,
};

fn model_file() -> &'static str {
    tenta_test_models::path("bench/qwen38-27b-Q4_K_M.gguf")
}

/// What this run is asked: which file, which tokens, and whether to score them.
struct Request {
    model: String,
    tokens: Vec<usize>,
    /// Score the sequence teacher-forced from this position: row `i` of the logits predicts token
    /// `i + 1`, for every `i + 1 >= score_from`.
    score_from: Option<usize>,
}

impl Request {
    fn parse() -> io::Result<Self> {
        let mut request = Self {
            model: model_file().to_owned(),
            tokens: DIFFERENTIAL_PROMPT.to_vec(),
            score_from: None,
        };
        let mut arguments = std::env::args().skip(1);
        while let Some(flag) = arguments.next() {
            let value = arguments
                .next()
                .ok_or_else(|| io::Error::other(format!("{flag} takes a value")))?;
            match flag.as_str() {
                "--model" => request.model = value,
                "--tokens" => {
                    request.tokens = value
                        .split(',')
                        .map(|id| id.trim().parse::<usize>().map_err(io::Error::other))
                        .collect::<io::Result<_>>()?;
                }
                "--score-from" => {
                    request.score_from = Some(value.parse().map_err(io::Error::other)?);
                }
                other => return Err(io::Error::other(format!("unknown flag {other}"))),
            }
        }
        Ok(request)
    }

    /// The frozen profile whose file this is, by its length, which each profile pins.
    fn profile(&self) -> io::Result<FrozenModelProfile> {
        let length = std::fs::metadata(&self.model)?.len();
        [
            FrozenModelProfile::Qwen3827BQ4Km,
            FrozenModelProfile::Qwen36Nvfp4,
        ]
        .into_iter()
        .find(|profile| profile.file_len() == length)
        .ok_or_else(|| io::Error::other("the file is neither frozen Qwen profile"))
    }

    /// Whether this is the frozen differential: the default file and the default prompt.
    fn is_frozen_differential(&self) -> bool {
        self.model == model_file()
            && self.tokens == DIFFERENTIAL_PROMPT
            && self.score_from.is_none()
    }
}

/// The prompt the frozen record was taken over, and the token it selects.
const DIFFERENTIAL_PROMPT: &[usize] = &[760, 6511, 314, 9338, 369];
const FROZEN_TOKEN: usize = 11_751;

fn read_all(payload: &TensorPayload<'_>, length: usize) -> io::Result<Vec<u8>> {
    let mut bytes = vec![0; length];
    let mut offset = 0usize;
    while offset < length {
        let chunk = (length - offset).min(MAX_PAYLOAD_READ_BYTES);
        payload
            .read_into(offset as u64, &mut bytes[offset..offset + chunk])
            .map_err(|error| io::Error::other(error.to_string()))?;
        offset += chunk;
    }
    Ok(bytes)
}

struct BlockReference {
    registry: tenta_quant::NumericRegistry,
    q4: tenta_quant::RegisteredSemanticRef,
    q6: tenta_quant::RegisteredSemanticRef,
    q8: tenta_quant::RegisteredSemanticRef,
}

impl BlockReference {
    fn admit() -> io::Result<Self> {
        let registry =
            tenta_quant::NumericRegistry::with_standard_formats().map_err(io::Error::other)?;
        let reference = |name| -> io::Result<tenta_quant::RegisteredSemanticRef> {
            let id = tenta_quant::standard_alias(&registry, name).map_err(io::Error::other)?;
            let reference = tenta_quant::RegisteredSemanticRef::of(
                registry.resolve(&id).map_err(io::Error::other)?,
            )
            .map_err(io::Error::other)?;
            registry
                .require_standard_block_storage(&reference, name)
                .map_err(io::Error::other)?;
            Ok(reference)
        };
        let q4 = reference("gguf-q4-k")?;
        let q6 = reference("gguf-q6-k")?;
        let q8 = reference("gguf-q8-0")?;
        Ok(Self {
            registry,
            q4,
            q6,
            q8,
        })
    }

    fn storage(
        &self,
        encoding: QuantizationType,
    ) -> io::Result<&tenta_quant::RegisteredSemanticRef> {
        match encoding {
            QuantizationType::Q4K => Ok(&self.q4),
            QuantizationType::Q6K => Ok(&self.q6),
            QuantizationType::Q8_0 => Ok(&self.q8),
            other => Err(io::Error::other(format!(
                "{other:?} is not an admitted block reference"
            ))),
        }
    }

    fn budget(
        &self,
        encoding: QuantizationType,
        blocks: u64,
    ) -> io::Result<tenta_quant::BlockDecodeBudget> {
        let body = self
            .registry
            .resolve_block_storage(self.storage(encoding)?)
            .map_err(io::Error::other)?;
        Ok(tenta_quant::BlockDecodeBudget::new(
            tenta_quant::BlockDecodeLimits {
                blocks,
                input_bytes: blocks
                    .checked_mul(body.block_bytes())
                    .ok_or_else(|| io::Error::other("block input work overflow"))?,
                output_elements: blocks
                    .checked_mul(body.block_elements())
                    .ok_or_else(|| io::Error::other("block output work overflow"))?,
            },
        ))
    }
}

/// A whole tensor as floats, in row-major order with `columns` per row.
fn dequantize(
    model: (
        &tenta_model_formats::FrozenPayloadSource<'_>,
        &BlockReference,
    ),
    name: &str,
) -> io::Result<(Vec<f32>, usize, usize)> {
    let (model, numeric) = model;
    let tensor = model
        .tensor(name)
        .map_err(|error| io::Error::other(error.to_string()))?;
    let descriptor = tensor.descriptor().clone();
    let columns =
        usize::try_from(descriptor.dimensions[0]).map_err(|_| io::Error::other("width"))?;
    let rows = descriptor
        .dimensions
        .get(1)
        .and_then(|value| usize::try_from(*value).ok())
        .unwrap_or(1);
    let bytes = read_all(&tensor, usize::try_from(descriptor.byte_len).unwrap())?;
    let mut values = Vec::with_capacity(rows * columns);
    match descriptor.quantization {
        QuantizationType::F32 => {
            for word in bytes.as_chunks::<4>().0 {
                values.push(f32::from_le_bytes(*word));
            }
        }
        QuantizationType::Q4K | QuantizationType::Q6K | QuantizationType::Q8_0 => {
            let storage = numeric.storage(descriptor.quantization)?;
            let body = numeric
                .registry
                .resolve_block_storage(storage)
                .map_err(io::Error::other)?;
            let block_bytes = usize::try_from(body.block_bytes()).map_err(io::Error::other)?;
            if bytes.len() % block_bytes != 0 {
                return Err(io::Error::other("tensor ends in a partial admitted block"));
            }
            let blocks = u64::try_from(bytes.len() / block_bytes).map_err(io::Error::other)?;
            let mut budget = numeric.budget(descriptor.quantization, blocks)?;
            for block in bytes.chunks_exact(block_bytes) {
                let mut output = [0_u32; 256];
                let decoded = tenta_quant::decode_block(
                    &numeric.registry,
                    storage,
                    tenta_quant::BlockInput {
                        bytes: block,
                        offset: 0,
                        order: tenta_quant::ScalarByteOrder::Little,
                    },
                    &mut output[..body.block_elements() as usize],
                    &mut budget,
                )
                .map_err(io::Error::other)?;
                values.extend(decoded.bits().iter().copied().map(f32::from_bits));
            }
        }
        QuantizationType::Nvfp4 => {
            let scale = tensor_scale(model, name)?;
            values.resize(rows * columns, 0.0);
            let threads = std::thread::available_parallelism().map_or(8, |count| count.get());
            let per =
                (bytes.len() / GGML_NVFP4_BLOCK_BYTES).div_ceil(threads) * GGML_NVFP4_BLOCK_BYTES;
            std::thread::scope(|scope| {
                for (chunk, target) in bytes.chunks(per).zip(values.chunks_mut(per / 36 * 64)) {
                    scope.spawn(move || {
                        for (block, out) in chunk
                            .as_chunks::<GGML_NVFP4_BLOCK_BYTES>()
                            .0
                            .iter()
                            .zip(target.as_chunks_mut::<64>().0.iter_mut())
                        {
                            out.copy_from_slice(&decode_nvfp4_block(block, scale));
                        }
                    });
                }
            });
        }
        other => return Err(io::Error::other(format!("{other:?} is not decodable here"))),
    }
    Ok((values, rows, columns))
}

/// An NVFP4 tensor's second-level scale: its `<stem>.scale` tensor, or one where the file stores
/// none (`attn_qkv`).
fn tensor_scale(
    model: &tenta_model_formats::FrozenPayloadSource<'_>,
    name: &str,
) -> io::Result<f32> {
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    match model.tensor(&format!("{stem}.scale")) {
        Ok(scale) => {
            let bytes = read_all(&scale, 4)?;
            Ok(f32::from_le_bytes(bytes.try_into().expect("four bytes")))
        }
        Err(_) => Ok(1.0),
    }
}

/// One row of an embedding or head table, whatever it is stored as.
fn table_row(
    bytes: &[u8],
    quantization: QuantizationType,
    numeric: &BlockReference,
    budget: &mut tenta_quant::BlockDecodeBudget,
) -> io::Result<Vec<f32>> {
    let storage = numeric.storage(quantization)?;
    let body = numeric
        .registry
        .resolve_block_storage(storage)
        .map_err(io::Error::other)?;
    let block_bytes = usize::try_from(body.block_bytes()).map_err(io::Error::other)?;
    if !bytes.len().is_multiple_of(block_bytes) {
        return Err(io::Error::other(
            "table row ends in a partial admitted block",
        ));
    }
    let mut row = Vec::new();
    for block in bytes.chunks_exact(block_bytes) {
        let mut output = [0_u32; 256];
        let decoded = tenta_quant::decode_block(
            &numeric.registry,
            storage,
            tenta_quant::BlockInput {
                bytes: block,
                offset: 0,
                order: tenta_quant::ScalarByteOrder::Little,
            },
            &mut output[..body.block_elements() as usize],
            budget,
        )
        .map_err(io::Error::other)?;
        row.extend(decoded.bits().iter().copied().map(f32::from_bits));
    }
    Ok(row)
}

/// Bytes one row of a table of `hidden` columns occupies in `quantization`.
fn table_row_bytes(hidden: usize, quantization: QuantizationType) -> io::Result<usize> {
    if !matches!(
        quantization,
        QuantizationType::Q4K | QuantizationType::Q6K | QuantizationType::Q8_0
    ) {
        return Err(io::Error::other(format!(
            "{quantization:?} is not a table encoding here"
        )));
    }
    let (elements, bytes) = quantization.storage();
    let elements = usize::try_from(elements).map_err(io::Error::other)?;
    let bytes = usize::try_from(bytes).map_err(io::Error::other)?;
    if !hidden.is_multiple_of(elements) {
        return Err(io::Error::other(
            "table width is not a whole admitted block",
        ));
    }
    (hidden / elements)
        .checked_mul(bytes)
        .ok_or_else(|| io::Error::other("table row byte size overflow"))
}

/// `output = weight @ input`, one row of `weight` per output element, spread over the machine.
fn matmul(weight: &[f32], input: &[f32], rows: usize, columns: usize) -> Vec<f32> {
    let mut output = vec![0.0f32; rows];
    let threads = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(4)
        .min(rows.max(1));
    let per = rows.div_ceil(threads.max(1));
    std::thread::scope(|scope| {
        for (index, slice) in output.chunks_mut(per).enumerate() {
            let first = index * per;
            scope.spawn(move || {
                for (offset, slot) in slice.iter_mut().enumerate() {
                    let row = &weight[(first + offset) * columns..(first + offset + 1) * columns];
                    let mut sum = 0.0f32;
                    for (a, b) in row.iter().zip(input) {
                        sum += a * b;
                    }
                    *slot = sum;
                }
            });
        }
    });
    output
}

struct AttentionCache {
    keys: Vec<f32>,
    values: Vec<f32>,
}

fn main() -> io::Result<()> {
    let started = Instant::now();
    let request = Request::parse()?;
    let original_model = {
        let path = std::path::Path::new(&request.model).to_path_buf();
        let mut original = tenta_model_formats::FrozenGgufConstruction::holding(
            path,
            request.profile()?,
            GgufLimits::default(),
        );
        FrozenGguf::open(&mut original, None).map_err(|_| {
            if let Some(cause) = original.refusal() {
                eprintln!("{cause}");
            }
            io::Error::other("GGUF read interrupted; original refusal reported")
        })?;
        match original.into_ready() {
            tenta_model_formats::FrozenOutcome::Ready(model) => model,
            tenta_model_formats::FrozenOutcome::Interrupted(original) => {
                if let Some(cause) = original.refusal() {
                    eprintln!("{cause}");
                }
                return Err(io::Error::other(
                    "GGUF read interrupted; original refusal reported",
                ));
            }
        }
    };
    let model = original_model.payload_source();
    // Every width comes from the model's own metadata; the frozen constant is only what the file
    // is refused for differing from.
    let metadata = model
        .shape()
        .map_err(|error| io::Error::other(error.to_string()))?;
    let recurrence = metadata
        .recurrence
        .ok_or_else(|| io::Error::other("this model declares no recurrence"))?;
    let shape = QwenShape {
        hidden: metadata.hidden,
        heads: metadata.query_heads,
        kv_heads: metadata.kv_heads,
        head_dim: metadata.head_dim,
        rotary_dim: metadata.rotary_dim,
        feed_forward: metadata.feed_forward,
        rope_base: metadata.rope_base,
        epsilon: metadata.epsilon,
        state: recurrence.state,
        key_heads: recurrence.key_heads,
        value_heads: recurrence.value_heads,
        conv_kernel: recurrence.conv_kernel,
    };
    if shape != QwenShape::QWEN_38_27B {
        return Err(io::Error::other(
            "the model's declared shape differs from the frozen contract",
        ));
    }
    let numeric = BlockReference::admit()?;
    let layers = metadata.layers;
    let vocabulary = usize::try_from(
        model
            .tensor("output.weight")
            .map_err(|error| io::Error::other(error.to_string()))?
            .descriptor()
            .dimensions[1],
    )
    .map_err(|_| io::Error::other("vocabulary exceeds usize"))?;
    let tokens = request.tokens.as_slice();
    let count = tokens.len();

    // The embedding is read row by row, because the whole table is five gigabytes of floats.
    let embedding = model
        .tensor("token_embd.weight")
        .map_err(|error| io::Error::other(error.to_string()))?;
    let embedding_encoding = embedding.descriptor().quantization;
    let row_bytes = table_row_bytes(shape.hidden, embedding_encoding)?;
    let mut hidden = vec![0.0f32; count * shape.hidden];
    let embedding_body = numeric
        .registry
        .resolve_block_storage(numeric.storage(embedding_encoding)?)
        .map_err(io::Error::other)?;
    let embedding_blocks = u64::try_from(count)
        .map_err(io::Error::other)?
        .checked_mul(
            u64::try_from(row_bytes).map_err(io::Error::other)? / embedding_body.block_bytes(),
        )
        .ok_or_else(|| io::Error::other("embedding block work overflow"))?;
    let mut embedding_budget = numeric.budget(embedding_encoding, embedding_blocks)?;
    for (index, token) in tokens.iter().enumerate() {
        let mut bytes = vec![0; row_bytes];
        embedding
            .read_into((token * row_bytes) as u64, &mut bytes)
            .map_err(|error| io::Error::other(error.to_string()))?;
        let row = table_row(&bytes, embedding_encoding, &numeric, &mut embedding_budget)?;
        hidden[index * shape.hidden..(index + 1) * shape.hidden].copy_from_slice(&row);
    }
    let embedded_norm: f32 = hidden[(count - 1) * shape.hidden..]
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt();
    println!(
        "qwen38_cpu embedded={count} embedded_norm={embedded_norm:.4} elapsed_s={:.1}",
        started.elapsed().as_secs_f64()
    );

    let mut caches: Vec<AttentionCache> = Vec::new();
    let mut states: Vec<Vec<f32>> = Vec::new();
    let mut windows: Vec<Vec<f32>> = Vec::new();
    for layer in 0..layers {
        caches.push(AttentionCache {
            keys: Vec::new(),
            values: Vec::new(),
        });
        if matches!(metadata.kind_of(layer), LayerKind::FullAttention) {
            states.push(Vec::new());
            windows.push(Vec::new());
        } else {
            states.push(vec![0.0f32; shape.value_heads * shape.state * shape.state]);
            windows.push(vec![0.0f32; shape.conv_kernel * shape.conv_channels()]);
        }
    }

    for layer in 0..layers {
        let full = matches!(metadata.kind_of(layer), LayerKind::FullAttention);
        let (attn_norm, _, _) =
            dequantize((&model, &numeric), &format!("blk.{layer}.attn_norm.weight"))?;
        let (post_norm, _, _) = dequantize(
            (&model, &numeric),
            &format!("blk.{layer}.post_attention_norm.weight"),
        )?;
        let mut normed = vec![0.0f32; count * shape.hidden];
        for token in 0..count {
            let slice = &mut normed[token * shape.hidden..(token + 1) * shape.hidden];
            slice.copy_from_slice(&hidden[token * shape.hidden..(token + 1) * shape.hidden]);
            rms_norm(slice, &attn_norm, shape.epsilon);
        }

        let mixed = if full {
            full_attention(
                (&model, &numeric),
                &shape,
                layer,
                &normed,
                count,
                &mut caches[layer],
            )?
        } else {
            recurrent(
                (&model, &numeric),
                &shape,
                layer,
                &normed,
                count,
                &mut states[layer],
                &mut windows[layer],
            )?
        };
        for (slot, value) in hidden.iter_mut().zip(&mixed) {
            *slot += value;
        }
        if std::env::var_os("TF_QWEN_TRACE").is_some() {
            let norm: f32 = hidden[(count - 1) * shape.hidden..]
                .iter()
                .map(|value| value * value)
                .sum::<f32>()
                .sqrt();
            println!("qwen38_cpu layer={layer} mixed_norm={norm:.4}");
        }

        let (gate_w, gate_rows, gate_columns) =
            dequantize((&model, &numeric), &format!("blk.{layer}.ffn_gate.weight"))?;
        let (up_w, _, _) = dequantize((&model, &numeric), &format!("blk.{layer}.ffn_up.weight"))?;
        let (down_w, down_rows, down_columns) =
            dequantize((&model, &numeric), &format!("blk.{layer}.ffn_down.weight"))?;
        for token in 0..count {
            let mut slice = hidden[token * shape.hidden..(token + 1) * shape.hidden].to_vec();
            rms_norm(&mut slice, &post_norm, shape.epsilon);
            let gate = matmul(&gate_w, &slice, gate_rows, gate_columns);
            let up = matmul(&up_w, &slice, gate_rows, gate_columns);
            let mut activated = vec![0.0f32; gate_rows];
            for index in 0..gate_rows {
                activated[index] = silu(gate[index]) * up[index];
            }
            let down = matmul(&down_w, &activated, down_rows, down_columns);
            for (slot, value) in hidden[token * shape.hidden..(token + 1) * shape.hidden]
                .iter_mut()
                .zip(&down)
            {
                *slot += value;
            }
        }
        if std::env::var_os("TF_QWEN_TRACE").is_some() || layer % 8 == 0 || layer == layers - 1 {
            let norm: f32 = hidden[(count - 1) * shape.hidden..]
                .iter()
                .map(|value| value * value)
                .sum::<f32>()
                .sqrt();
            println!(
                "qwen38_cpu layer={layer} kind={} hidden_norm={norm:.4} elapsed_s={:.1}",
                if full { "attention" } else { "recurrent" },
                started.elapsed().as_secs_f64()
            );
        }
    }

    let (output_norm, _, _) = dequantize((&model, &numeric), "output_norm.weight")?;
    // Every row the run is asked about: the last one always, and each scored one.
    let first_row = request
        .score_from
        .map_or(count - 1, |from| from.saturating_sub(1).min(count - 1));
    let mut normed_rows = Vec::new();
    for position in first_row..count {
        let mut row = hidden[position * shape.hidden..(position + 1) * shape.hidden].to_vec();
        rms_norm(&mut row, &output_norm, shape.epsilon);
        normed_rows.push(row);
    }

    // The head is a gigabyte of blocks; it is read as blocks and reduced row by row.
    let head = model
        .tensor("output.weight")
        .map_err(|error| io::Error::other(error.to_string()))?;
    let head_encoding = head.descriptor().quantization;
    let head_row_bytes = table_row_bytes(shape.hidden, head_encoding)?;
    let head_bytes = read_all(&head, vocabulary * head_row_bytes)?;
    let threads = std::thread::available_parallelism().map_or(8, |count| count.get());
    let per = vocabulary.div_ceil(threads);
    // logits[r][v] for every asked row r, the vocabulary spread over the machine
    let mut logits = vec![vec![0f32; vocabulary]; normed_rows.len()];
    let head_body = numeric
        .registry
        .resolve_block_storage(numeric.storage(head_encoding)?)
        .map_err(io::Error::other)?;
    let head_blocks = u64::try_from(vocabulary)
        .map_err(io::Error::other)?
        .checked_mul(
            u64::try_from(head_row_bytes).map_err(io::Error::other)? / head_body.block_bytes(),
        )
        .ok_or_else(|| io::Error::other("head block work overflow"))?;
    let head_budget = std::sync::Mutex::new(numeric.budget(head_encoding, head_blocks)?);
    let mut columns: Vec<Vec<Vec<f32>>> = Vec::new();
    std::thread::scope(|scope| -> io::Result<()> {
        let handles: Vec<_> = (0..threads)
            .map(|thread| {
                let (head_bytes, normed_rows, numeric, head_budget) =
                    (&head_bytes, &normed_rows, &numeric, &head_budget);
                scope.spawn(move || -> io::Result<Vec<Vec<f32>>> {
                    let start = thread * per;
                    let end = ((thread + 1) * per).min(vocabulary);
                    let mut part =
                        vec![Vec::with_capacity(end.saturating_sub(start)); normed_rows.len()];
                    for row in start..end {
                        let row_bytes =
                            &head_bytes[row * head_row_bytes..(row + 1) * head_row_bytes];
                        let weights = {
                            let mut budget = head_budget.lock().map_err(|_| {
                                io::Error::other("the original head block budget was poisoned")
                            })?;
                            table_row(row_bytes, head_encoding, numeric, &mut budget)?
                        };
                        for (asked, normed) in normed_rows.iter().enumerate() {
                            let mut sum = 0.0f32;
                            for (weight, value) in weights.iter().zip(normed) {
                                sum += weight * value;
                            }
                            part[asked].push(sum);
                        }
                    }
                    Ok(part)
                })
            })
            .collect();
        for handle in handles {
            columns.push(
                handle
                    .join()
                    .map_err(|_| io::Error::other("a head thread panicked"))??,
            );
        }
        Ok(())
    })?;
    for (asked, row) in logits.iter_mut().enumerate() {
        let mut cursor = 0;
        for part in &columns {
            let values = &part[asked];
            row[cursor..cursor + values.len()].copy_from_slice(values);
            cursor += values.len();
        }
    }
    let last = logits.last().expect("the last row is always asked");
    let (best, best_value) = last
        .iter()
        .copied()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(&right.1))
        .expect("a vocabulary");
    let mut ranked: Vec<(usize, f32)> = last.iter().copied().enumerate().collect();
    ranked.sort_by(|left, right| right.1.total_cmp(&left.1));
    println!(
        "qwen38_cpu top5={:?}",
        ranked
            .iter()
            .take(5)
            .map(|(token, logit)| format!("{token}:{logit:.4}"))
            .collect::<Vec<_>>()
    );
    if let Some(from) = request.score_from {
        // Row r (position first_row + r) predicts the token after it.
        let (mut total, mut top_one, mut scored) = (0f64, 0usize, 0usize);
        for (asked, row) in logits.iter().enumerate() {
            let position = first_row + asked;
            let Some(&wanted) = tokens.get(position + 1) else {
                continue;
            };
            if position + 1 < from {
                continue;
            }
            let highest = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f64 = row
                .iter()
                .map(|value| f64::from(*value - highest).exp())
                .sum();
            total += sum.ln() - f64::from(row[wanted] - highest);
            let argmax = row
                .iter()
                .enumerate()
                .max_by(|left, right| left.1.total_cmp(right.1))
                .map_or(0, |(index, _)| index);
            top_one += usize::from(argmax == wanted);
            scored += 1;
        }
        let mean = total / scored.max(1) as f64;
        println!(
            "qwen38_cpu quality prefilled={from} scored={scored} mean_nll={mean:.6} perplexity={:.4} top_one={top_one}/{scored}",
            mean.exp()
        );
    }
    println!(
        "qwen38_cpu greedy_token={best} logit={best_value:.4} frozen_token={FROZEN_TOKEN} elapsed_s={:.1}",
        started.elapsed().as_secs_f64()
    );
    if !request.is_frozen_differential() {
        println!("qwen38_cpu verdict=reported (not the frozen differential)");
        return Ok(());
    }
    if best != FROZEN_TOKEN {
        return Err(io::Error::other(format!(
            "the reference selects token {best} where the frozen record holds {FROZEN_TOKEN}"
        )));
    }
    println!("qwen38_cpu verdict=matches_frozen_token");
    Ok(())
}

fn full_attention(
    model: (
        &tenta_model_formats::FrozenPayloadSource<'_>,
        &BlockReference,
    ),
    shape: &QwenShape,
    layer: usize,
    normed: &[f32],
    count: usize,
    cache: &mut AttentionCache,
) -> io::Result<Vec<f32>> {
    let (model, numeric) = model;
    let (wq, wq_rows, wq_columns) =
        dequantize((model, numeric), &format!("blk.{layer}.attn_q.weight"))?;
    let (wk, wk_rows, wk_columns) =
        dequantize((model, numeric), &format!("blk.{layer}.attn_k.weight"))?;
    let (wv, wv_rows, wv_columns) =
        dequantize((model, numeric), &format!("blk.{layer}.attn_v.weight"))?;
    let (wo, wo_rows, wo_columns) =
        dequantize((model, numeric), &format!("blk.{layer}.attn_output.weight"))?;
    let (q_norm, _, _) = dequantize((model, numeric), &format!("blk.{layer}.attn_q_norm.weight"))?;
    let (k_norm, _, _) = dequantize((model, numeric), &format!("blk.{layer}.attn_k_norm.weight"))?;
    let group = shape.heads / shape.kv_heads;
    let mut output = vec![0.0f32; count * shape.hidden];
    for token in 0..count {
        let input = &normed[token * shape.hidden..(token + 1) * shape.hidden];
        let mixed = matmul(&wq, input, wq_rows, wq_columns);
        let mut keys = matmul(&wk, input, wk_rows, wk_columns);
        let values = matmul(&wv, input, wv_rows, wv_columns);

        // The query projection carries the query and its gate side by side, one pair per head.
        let mut queries = vec![0.0f32; shape.heads * shape.head_dim];
        let mut gates = vec![0.0f32; shape.heads * shape.head_dim];
        for head in 0..shape.heads {
            let base = head * shape.head_dim * 2;
            queries[head * shape.head_dim..(head + 1) * shape.head_dim]
                .copy_from_slice(&mixed[base..base + shape.head_dim]);
            gates[head * shape.head_dim..(head + 1) * shape.head_dim]
                .copy_from_slice(&mixed[base + shape.head_dim..base + 2 * shape.head_dim]);
        }
        for head in 0..shape.heads {
            let slice = &mut queries[head * shape.head_dim..(head + 1) * shape.head_dim];
            rms_norm(slice, &q_norm, shape.epsilon);
            rotate_head(slice, token, shape.rotary_dim, shape.rope_base);
        }
        for head in 0..shape.kv_heads {
            let slice = &mut keys[head * shape.head_dim..(head + 1) * shape.head_dim];
            rms_norm(slice, &k_norm, shape.epsilon);
            rotate_head(slice, token, shape.rotary_dim, shape.rope_base);
        }
        cache.keys.extend_from_slice(&keys);
        cache.values.extend_from_slice(&values);

        let positions = token + 1;
        let mut attended = vec![0.0f32; shape.heads * shape.head_dim];
        for head in 0..shape.heads {
            let kv = head / group;
            let mut key_run = Vec::with_capacity(positions * shape.head_dim);
            let mut value_run = Vec::with_capacity(positions * shape.head_dim);
            for step in 0..positions {
                let base = step * shape.kv_heads * shape.head_dim + kv * shape.head_dim;
                key_run.extend_from_slice(&cache.keys[base..base + shape.head_dim]);
                value_run.extend_from_slice(&cache.values[base..base + shape.head_dim]);
            }
            attend(
                &queries[head * shape.head_dim..(head + 1) * shape.head_dim],
                &key_run,
                &value_run,
                positions,
                &mut attended[head * shape.head_dim..(head + 1) * shape.head_dim],
            );
        }
        for (slot, gate) in attended.iter_mut().zip(&gates) {
            *slot *= sigmoid(*gate);
        }
        let projected = matmul(&wo, &attended, wo_rows, wo_columns);
        output[token * shape.hidden..(token + 1) * shape.hidden].copy_from_slice(&projected);
    }
    Ok(output)
}

fn recurrent(
    model: (
        &tenta_model_formats::FrozenPayloadSource<'_>,
        &BlockReference,
    ),
    shape: &QwenShape,
    layer: usize,
    normed: &[f32],
    count: usize,
    state: &mut [f32],
    window: &mut [f32],
) -> io::Result<Vec<f32>> {
    let (model, numeric) = model;
    let (wqkv, wqkv_rows, wqkv_columns) =
        dequantize((model, numeric), &format!("blk.{layer}.attn_qkv.weight"))?;
    let (wz, wz_rows, wz_columns) =
        dequantize((model, numeric), &format!("blk.{layer}.attn_gate.weight"))?;
    let (walpha, wa_rows, wa_columns) =
        dequantize((model, numeric), &format!("blk.{layer}.ssm_alpha.weight"))?;
    let (wbeta, wb_rows, wb_columns) =
        dequantize((model, numeric), &format!("blk.{layer}.ssm_beta.weight"))?;
    let (wout, wo_rows, wo_columns) =
        dequantize((model, numeric), &format!("blk.{layer}.ssm_out.weight"))?;
    let (conv, _, _) = dequantize((model, numeric), &format!("blk.{layer}.ssm_conv1d.weight"))?;
    let (ssm_a, _, _) = dequantize((model, numeric), &format!("blk.{layer}.ssm_a"))?;
    let (dt_bias, _, _) = dequantize((model, numeric), &format!("blk.{layer}.ssm_dt.bias"))?;
    let (ssm_norm, _, _) = dequantize((model, numeric), &format!("blk.{layer}.ssm_norm.weight"))?;

    let channels = shape.conv_channels();
    let key_span = shape.key_heads * shape.state;
    let scale = 1.0 / (shape.state as f32).sqrt();
    let mut output = vec![0.0f32; count * shape.hidden];
    for token in 0..count {
        let input = &normed[token * shape.hidden..(token + 1) * shape.hidden];
        let mixed = matmul(&wqkv, input, wqkv_rows, wqkv_columns);
        let z = matmul(&wz, input, wz_rows, wz_columns);
        let alpha_raw = matmul(&walpha, input, wa_rows, wa_columns);
        let beta_raw = matmul(&wbeta, input, wb_rows, wb_columns);

        // The window keeps the kernel's own span, oldest first, and the current token last.
        window.copy_within(channels.., 0);
        window[(shape.conv_kernel - 1) * channels..].copy_from_slice(&mixed);
        let mut convolved = vec![0.0f32; channels];
        conv_step(window, &conv, channels, shape.conv_kernel, &mut convolved);
        for value in convolved.iter_mut() {
            *value = silu(*value);
        }
        for head in 0..shape.key_heads {
            l2_norm(
                &mut convolved[head * shape.state..(head + 1) * shape.state],
                shape.epsilon,
            );
            let base = key_span + head * shape.state;
            l2_norm(&mut convolved[base..base + shape.state], shape.epsilon);
        }

        let mut attended = vec![0.0f32; shape.value_heads * shape.state];
        for head in 0..shape.value_heads {
            // The recurrence tiles its key heads across the value heads rather than grouping them.
            let key_head = head % shape.key_heads;
            let mut query =
                convolved[key_head * shape.state..(key_head + 1) * shape.state].to_vec();
            for value in query.iter_mut() {
                *value *= scale;
            }
            let key = &convolved
                [key_span + key_head * shape.state..key_span + (key_head + 1) * shape.state];
            let value = &convolved
                [2 * key_span + head * shape.state..2 * key_span + (head + 1) * shape.state];
            let gate = softplus(alpha_raw[head] + dt_bias[head]) * ssm_a[head];
            let beta = sigmoid(beta_raw[head]);
            let width = shape.state * shape.state;
            let (head_state, head_output) = (
                &mut state[head * width..(head + 1) * width],
                &mut attended[head * shape.state..(head + 1) * shape.state],
            );
            delta_net_step(head_state, &query, key, value, gate, beta, head_output)
                .map_err(io::Error::other)?;
        }
        for head in 0..shape.value_heads {
            let slice = &mut attended[head * shape.state..(head + 1) * shape.state];
            rms_norm(slice, &ssm_norm, shape.epsilon);
            for (slot, gate) in slice.iter_mut().zip(&z[head * shape.state..]) {
                *slot *= silu(*gate);
            }
        }
        let projected = matmul(&wout, &attended, wo_rows, wo_columns);
        output[token * shape.hidden..(token + 1) * shape.hidden].copy_from_slice(&projected);
    }
    Ok(output)
}
