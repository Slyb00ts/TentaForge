// =============================================================================
// File: qwen38-device.rs
// Description: Runs the frozen Qwen 3.8 27B on the card, both block layouts, through project-owned kernels only, and checks the greedy token against the same frozen record the CPU reference matches.
// Example: cargo run --release -p tenta-backend-amd --features amd --example qwen38-device
// =============================================================================

use std::io;
use std::time::Instant;
use tenta_backend_amd::kernels::chunk::RowVa;
use tenta_backend_amd::kernels::program::{Dispatch, Program};
use tenta_backend_amd::kernels::qwen::{
    DispatchRunner, ElementwiseOp, argmax_arguments, attention_arguments, conv_arguments,
    delta_arguments, elementwise_arguments, elementwise_flat, embed_arguments, gemm_arguments,
    half_arguments, norm_arguments, rotary_arguments, silu_half_arguments, sliced_workgroups,
};
use tenta_backend_amd::kernels::resident::Q8_BLOCK;
use tenta_backend_amd::kernels::selection::{ScannedRow, SelectionBuffer};
use tenta_core_types::LayerKind;
use tenta_model_formats::{
    FrozenGguf, FrozenModelProfile, GgufLimits, MAX_PAYLOAD_READ_BYTES, QuantizationType,
    TensorPayload,
};

fn model_file() -> &'static str {
    tenta_test_models::path("bench/qwen38-27b-Q4_K_M.gguf")
}
const DIFFERENTIAL_PROMPT: &[usize] = &[760, 6511, 314, 9338, 369];
const FROZEN_TOKEN: usize = 11_751;
/// The matrix products cover this many tokens per tile, so a prompt is padded to it. Attention is
/// causal and the recurrence is only read at the positions the prompt occupies, so the padding
/// cannot reach the answer.
const CHUNK: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Q4,
    Q6,
    Q8,
}

#[derive(Clone, Copy, Debug)]
struct Plane {
    offset: u64,
    scales: u64,
    rows: usize,
    columns: usize,
    kind: Kind,
}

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

fn floats(
    model: &tenta_model_formats::FrozenPayloadSource<'_>,
    name: &str,
) -> io::Result<Vec<f32>> {
    let tensor = model
        .tensor(name)
        .map_err(|error| io::Error::other(error.to_string()))?;
    let bytes = read_all(
        &tensor,
        usize::try_from(tensor.descriptor().byte_len).unwrap(),
    )?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect())
}

struct Arena {
    cursor: u64,
    uploads: Vec<(u64, Vec<u8>)>,
}

impl Arena {
    fn take(&mut self, bytes: Vec<u8>) -> u64 {
        let offset = self.cursor;
        self.cursor += bytes.len() as u64;
        self.cursor = self.cursor.next_multiple_of(256);
        self.uploads.push((offset, bytes));
        offset
    }
}

/// Makes one projection resident. `Q8_0` is split into a byte plane biased by 128 and a scale
/// plane, because a stored block spans thirty-four bytes and a row of them is not aligned; the
/// other two formats are stored as they are. Rows are padded to the tile the matrix product
/// covers, which only the two forty-eight-row recurrence coefficients need.
fn resident(
    model: &tenta_model_formats::FrozenPayloadSource<'_>,
    arena: &mut Arena,
    name: &str,
    row_multiple: usize,
) -> io::Result<Plane> {
    let tensor = model
        .tensor(name)
        .map_err(|error| io::Error::other(error.to_string()))?;
    let descriptor = tensor.descriptor().clone();
    let columns = usize::try_from(descriptor.dimensions[0]).unwrap();
    let rows = usize::try_from(descriptor.dimensions[1]).unwrap();
    let padded = rows.next_multiple_of(row_multiple);
    let stored = read_all(&tensor, usize::try_from(descriptor.byte_len).unwrap())?;
    match descriptor.quantization {
        QuantizationType::Q8_0 => {
            let blocks = columns / 32;
            let mut bytes = vec![0x80u8; padded * columns];
            let mut scales = vec![0u8; padded * blocks * 2];
            for row in 0..rows {
                for block in 0..blocks {
                    let source = (row * blocks + block) * Q8_BLOCK;
                    scales[(row * blocks + block) * 2..(row * blocks + block) * 2 + 2]
                        .copy_from_slice(&stored[source..source + 2]);
                    for element in 0..32 {
                        bytes[row * columns + block * 32 + element] =
                            stored[source + 2 + element] ^ 0x80;
                    }
                }
            }
            let offset = arena.take(bytes);
            let scale_offset = arena.take(scales);
            Ok(Plane {
                offset,
                scales: scale_offset,
                rows: padded,
                columns,
                kind: Kind::Q8,
            })
        }
        QuantizationType::Q4K | QuantizationType::Q6K => {
            let kind = if descriptor.quantization == QuantizationType::Q4K {
                Kind::Q4
            } else {
                Kind::Q6
            };
            let block_bytes = if kind == Kind::Q4 { 144 } else { 210 };
            let row_bytes = columns / 256 * block_bytes;
            let mut bytes = vec![0u8; padded * row_bytes];
            bytes[..stored.len()].copy_from_slice(&stored);
            let offset = arena.take(bytes);
            Ok(Plane {
                offset,
                scales: 0,
                rows: padded,
                columns,
                kind,
            })
        }
        other => Err(io::Error::other(format!(
            "{other:?} is not a resident matrix format"
        ))),
    }
}

struct Layer {
    query: Option<Plane>,
    key: Option<Plane>,
    value: Option<Plane>,
    output: Option<Plane>,
    qkv: Option<Plane>,
    gate: Option<Plane>,
    alpha: Option<Plane>,
    beta: Option<Plane>,
    ssm_out: Option<Plane>,
    ffn_gate: Plane,
    ffn_up: Plane,
    ffn_down: Plane,
    /// Vectors small enough to hold as device floats of their own.
    attn_norm: u64,
    post_norm: u64,
    q_norm: u64,
    k_norm: u64,
    ssm_norm: u64,
    conv: u64,
    ssm_a: u64,
    dt_bias: u64,
}

fn main() -> io::Result<()> {
    let started = Instant::now();
    let original_model = {
        let path = std::path::Path::new(&model_file()).to_path_buf();
        let mut original = tenta_model_formats::FrozenGgufConstruction::holding(
            path,
            FrozenModelProfile::Qwen3827BQ4Km,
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
    let shape = model
        .shape()
        .map_err(|error| io::Error::other(error.to_string()))?;
    // The recurrence widths, resolved once: this file's schedule has recurrent blocks and a model
    // that declares none is the wrong model for this example.
    let recurrence = shape
        .recurrence
        .ok_or_else(|| io::Error::other("this model declares no recurrence"))?;
    let vocabulary = usize::try_from(
        model
            .tensor("output.weight")
            .map_err(|error| io::Error::other(error.to_string()))?
            .descriptor()
            .dimensions[1],
    )
    .unwrap();
    let mut runner = DispatchRunner::open()?;

    // ---- residency ---------------------------------------------------------
    let mut arena = Arena {
        cursor: 0,
        uploads: Vec::new(),
    };
    let mut float_arena: Vec<f32> = Vec::new();
    let take_floats = |values: Vec<f32>, arena: &mut Vec<f32>| -> u64 {
        let offset = arena.len() as u64;
        arena.extend(values);
        offset
    };
    let mut layers = Vec::with_capacity(shape.layers);
    for layer in 0..shape.layers {
        let full = matches!(shape.kind_of(layer), LayerKind::FullAttention);
        let entry = Layer {
            query: if full {
                Some(resident(
                    &model,
                    &mut arena,
                    &format!("blk.{layer}.attn_q.weight"),
                    128,
                )?)
            } else {
                None
            },
            key: if full {
                Some(resident(
                    &model,
                    &mut arena,
                    &format!("blk.{layer}.attn_k.weight"),
                    128,
                )?)
            } else {
                None
            },
            value: if full {
                Some(resident(
                    &model,
                    &mut arena,
                    &format!("blk.{layer}.attn_v.weight"),
                    128,
                )?)
            } else {
                None
            },
            output: if full {
                Some(resident(
                    &model,
                    &mut arena,
                    &format!("blk.{layer}.attn_output.weight"),
                    128,
                )?)
            } else {
                None
            },
            qkv: if full {
                None
            } else {
                Some(resident(
                    &model,
                    &mut arena,
                    &format!("blk.{layer}.attn_qkv.weight"),
                    128,
                )?)
            },
            gate: if full {
                None
            } else {
                Some(resident(
                    &model,
                    &mut arena,
                    &format!("blk.{layer}.attn_gate.weight"),
                    128,
                )?)
            },
            alpha: if full {
                None
            } else {
                Some(resident(
                    &model,
                    &mut arena,
                    &format!("blk.{layer}.ssm_alpha.weight"),
                    128,
                )?)
            },
            beta: if full {
                None
            } else {
                Some(resident(
                    &model,
                    &mut arena,
                    &format!("blk.{layer}.ssm_beta.weight"),
                    128,
                )?)
            },
            ssm_out: if full {
                None
            } else {
                Some(resident(
                    &model,
                    &mut arena,
                    &format!("blk.{layer}.ssm_out.weight"),
                    128,
                )?)
            },
            ffn_gate: resident(
                &model,
                &mut arena,
                &format!("blk.{layer}.ffn_gate.weight"),
                128,
            )?,
            ffn_up: resident(
                &model,
                &mut arena,
                &format!("blk.{layer}.ffn_up.weight"),
                128,
            )?,
            ffn_down: resident(
                &model,
                &mut arena,
                &format!("blk.{layer}.ffn_down.weight"),
                128,
            )?,
            attn_norm: take_floats(
                floats(&model, &format!("blk.{layer}.attn_norm.weight"))?,
                &mut float_arena,
            ),
            post_norm: take_floats(
                floats(&model, &format!("blk.{layer}.post_attention_norm.weight"))?,
                &mut float_arena,
            ),
            q_norm: if full {
                take_floats(
                    floats(&model, &format!("blk.{layer}.attn_q_norm.weight"))?,
                    &mut float_arena,
                )
            } else {
                0
            },
            k_norm: if full {
                take_floats(
                    floats(&model, &format!("blk.{layer}.attn_k_norm.weight"))?,
                    &mut float_arena,
                )
            } else {
                0
            },
            ssm_norm: if full {
                0
            } else {
                take_floats(
                    floats(&model, &format!("blk.{layer}.ssm_norm.weight"))?,
                    &mut float_arena,
                )
            },
            conv: if full {
                0
            } else {
                take_floats(
                    floats(&model, &format!("blk.{layer}.ssm_conv1d.weight"))?,
                    &mut float_arena,
                )
            },
            ssm_a: if full {
                0
            } else {
                take_floats(
                    floats(&model, &format!("blk.{layer}.ssm_a"))?,
                    &mut float_arena,
                )
            },
            dt_bias: if full {
                0
            } else {
                take_floats(
                    floats(&model, &format!("blk.{layer}.ssm_dt.bias"))?,
                    &mut float_arena,
                )
            },
        };
        layers.push(entry);
    }
    let head = resident(&model, &mut arena, "output.weight", 128)?;
    let output_norm = take_floats(floats(&model, "output_norm.weight")?, &mut float_arena);
    let embedding = model
        .tensor("token_embd.weight")
        .map_err(|error| io::Error::other(error.to_string()))?;
    let embedding_row_bytes = shape.hidden / 256 * 144;
    let embedding_offset = arena.take(read_all(&embedding, vocabulary * embedding_row_bytes)?);
    println!(
        "qwen38_device resident_bytes={} float_vectors={} elapsed_s={:.1}",
        arena.cursor,
        float_arena.len(),
        started.elapsed().as_secs_f64()
    );

    let mut weights = runner.allocate_device(arena.cursor)?;
    for (offset, bytes) in &arena.uploads {
        weights.write(*offset as usize, bytes)?;
    }
    let uploads = arena.uploads.len();
    drop(arena.uploads);
    let mut vectors = runner.allocate_device((float_arena.len() * 4) as u64)?;
    let mut raw = Vec::with_capacity(float_arena.len() * 4);
    for value in &float_arena {
        raw.extend_from_slice(&value.to_le_bytes());
    }
    vectors.write(0, &raw)?;
    let vector_va = vectors.va();
    let weight_va = weights.va();
    println!(
        "qwen38_device uploaded_tensors={uploads} elapsed_s={:.1}",
        started.elapsed().as_secs_f64()
    );

    // ---- working memory ----------------------------------------------------
    let hidden_bytes = (CHUNK * shape.hidden * 4) as u64;
    // A trace run keeps the hidden state host-visible so a layer can be compared against the
    // reference; a measured run never does, because that is system memory over the bus.
    let tracing = std::env::var_os("TF_QWEN_TRACE").is_some();
    let hidden = if tracing {
        runner.allocate(hidden_bytes)?
    } else {
        runner.allocate_device(hidden_bytes)?
    };
    let normed = runner.allocate_device(hidden_bytes)?;
    let widest = shape
        .hidden
        .max(shape.query_heads * shape.head_dim)
        .max(recurrence.value_heads * recurrence.state);
    let half_hidden = runner.allocate_device((CHUNK * widest * 2) as u64)?;
    let half_feed = runner.allocate_device((CHUNK * shape.feed_forward * 2) as u64)?;
    let feed_a = runner.allocate_device((CHUNK * shape.feed_forward * 4) as u64)?;
    let feed_b = runner.allocate_device((CHUNK * shape.feed_forward * 4) as u64)?;
    let projected = runner.allocate_device(hidden_bytes)?;
    let mixed =
        runner.allocate_device((CHUNK * shape.query_heads * shape.head_dim * 2 * 4) as u64)?;
    let queries =
        runner.allocate_device((CHUNK * shape.query_heads * shape.head_dim * 4) as u64)?;
    let attended =
        runner.allocate_device((CHUNK * shape.query_heads * shape.head_dim * 4) as u64)?;
    let qkv = runner.allocate_device((CHUNK * recurrence.conv_channels() * 4) as u64)?;
    let convolved = runner.allocate_device((CHUNK * recurrence.conv_channels() * 4) as u64)?;
    let gate_stream =
        runner.allocate_device((CHUNK * recurrence.value_heads * recurrence.state * 4) as u64)?;
    let recurrent_out =
        runner.allocate_device((CHUNK * recurrence.value_heads * recurrence.state * 4) as u64)?;
    let coefficients = runner.allocate_device((CHUNK * 128 * 4) as u64)?;
    let coefficients_b = runner.allocate_device((CHUNK * 128 * 4) as u64)?;
    let decay = runner.allocate_device((CHUNK * recurrence.value_heads * 4) as u64)?;
    let strength = runner.allocate_device((CHUNK * recurrence.value_heads * 4) as u64)?;
    let mut ones = runner.allocate_device((recurrence.value_heads * 4) as u64)?;
    let mut ones_raw = Vec::new();
    for _ in 0..recurrence.value_heads {
        ones_raw.extend_from_slice(&1.0f32.to_le_bytes());
    }
    ones.write(0, &ones_raw)?;
    let logits = runner.allocate_device((CHUNK * vocabulary * 4) as u64)?;
    let mut selection = SelectionBuffer::new(runner.allocate(
        (tenta_backend_amd::kernels::selection::SELECTION_PAGES
            * tenta_backend_amd::kernels::selection::SELECTION_PAGE_BYTES) as u64,
    )?)?;
    let mut token_ids = runner.allocate(1024)?;
    // **An identity row of the block table**, for the chunk this reader runs: entry `i` names block
    // `i`, which is the flat per-layer cache below. The scan places every read by one entry of it
    // (`TF-P02-068` step two), and a causal chunk reaches at most its own last token.
    let mut scan_row = runner.allocate((CHUNK.div_ceil(16) * 4) as u64)?;
    {
        let entries: Vec<u8> = (0..CHUNK.div_ceil(16) as u32)
            .flat_map(u32::to_le_bytes)
            .collect();
        scan_row.write(0, &entries)?;
    }

    let attention_layers = shape.layers / recurrence.full_attention_interval;
    let recurrent_layers = shape.layers - attention_layers;
    let cache_row = shape.kv_heads * shape.head_dim;
    let keys = runner.allocate_device((attention_layers * CHUNK * cache_row * 4) as u64)?;
    let values = runner.allocate_device((attention_layers * CHUNK * cache_row * 4) as u64)?;
    let state_span = recurrence.value_heads * recurrence.state * recurrence.state;
    let states = runner.allocate_device((recurrent_layers * state_span * 4) as u64)?;
    let window_span = (recurrence.conv_kernel - 1) * recurrence.conv_channels();
    let windows = runner.allocate_device((recurrent_layers * window_span * 4) as u64)?;

    // ---- the prompt --------------------------------------------------------
    let mut ids = Vec::with_capacity(CHUNK * 4);
    for index in 0..CHUNK {
        let token = DIFFERENTIAL_PROMPT[index.min(DIFFERENTIAL_PROMPT.len() - 1)];
        ids.extend_from_slice(&(token as u32).to_le_bytes());
    }
    token_ids.write(0, &ids)?;

    let plan: Vec<Dispatch> = vec![Dispatch {
        program: Program::EmbedGather,
        barrier: true,
        workgroups: CHUNK as u32,
        arguments: embed_arguments(
            hidden.va(),
            weight_va + embedding_offset,
            token_ids.va(),
            shape.hidden,
            embedding_row_bytes,
        ),
    }];
    runner.submit(&plan)?;
    if tracing {
        let last = DIFFERENTIAL_PROMPT.len() - 1;
        let mut sum = 0.0f64;
        for element in 0..shape.hidden {
            let value =
                f32::from_bits(hidden.read_u32_volatile((last * shape.hidden + element) * 4)?);
            sum += f64::from(value) * f64::from(value);
        }
        println!("qwen38_device embedded_norm={:.4}", sum.sqrt());
    }

    let compute = Instant::now();
    let epsilon = shape.epsilon;
    let inverse_hidden = 1.0 / shape.hidden as f32;
    let mut attention_index = 0usize;
    let mut recurrent_index = 0usize;
    for (index, layer) in layers.iter().enumerate() {
        let full = matches!(shape.kind_of(index), LayerKind::FullAttention);
        let mut plan: Vec<Dispatch> = Vec::new();
        plan.push(Dispatch {
            program: Program::RmsRow,
            barrier: true,
            workgroups: CHUNK as u32,
            arguments: norm_arguments(
                normed.va(),
                hidden.va(),
                vector_va + layer.attn_norm * 4,
                shape.hidden,
                epsilon,
                inverse_hidden,
                0,
                0,
                0,
                0,
                0,
                0,
            ),
        });
        plan.push(Dispatch {
            program: Program::PrefillHalf,
            barrier: true,
            workgroups: sliced_workgroups(shape.hidden, CHUNK),
            arguments: half_arguments(half_hidden.va(), normed.va(), shape.hidden),
        });
        if full {
            let key_base = keys.va() + (attention_index * CHUNK * cache_row * 4) as u64;
            let value_base = values.va() + (attention_index * CHUNK * cache_row * 4) as u64;
            for (plane, target) in [
                (layer.query.unwrap(), mixed.va()),
                (layer.key.unwrap(), key_base),
                (layer.value.unwrap(), value_base),
            ] {
                plan.push(gemm(&plane, target, half_hidden.va(), weight_va, CHUNK));
            }
            plan.push(Dispatch {
                program: Program::RmsRow,
                barrier: true,
                workgroups: (CHUNK * shape.query_heads) as u32,
                arguments: norm_arguments(
                    queries.va(),
                    mixed.va(),
                    vector_va + layer.q_norm * 4,
                    shape.head_dim,
                    epsilon,
                    1.0 / shape.head_dim as f32,
                    shape.head_dim * 2,
                    0,
                    0,
                    0,
                    0,
                    0,
                ),
            });
            plan.push(Dispatch {
                program: Program::RmsRow,
                barrier: true,
                workgroups: (CHUNK * shape.kv_heads) as u32,
                arguments: norm_arguments(
                    key_base,
                    key_base,
                    vector_va + layer.k_norm * 4,
                    shape.head_dim,
                    epsilon,
                    1.0 / shape.head_dim as f32,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ),
            });
            plan.push(Dispatch {
                program: Program::RotaryPartial,
                barrier: true,
                workgroups: (CHUNK * shape.query_heads) as u32,
                arguments: rotary_arguments(
                    queries.va(),
                    shape.head_dim,
                    shape.rotary_dim,
                    shape.query_heads,
                    0,
                    shape.rope_base,
                ),
            });
            plan.push(Dispatch {
                program: Program::RotaryPartial,
                barrier: true,
                workgroups: (CHUNK * shape.kv_heads) as u32,
                arguments: rotary_arguments(
                    key_base,
                    shape.head_dim,
                    shape.rotary_dim,
                    shape.kv_heads,
                    0,
                    shape.rope_base,
                ),
            });
            // One dispatch for the chunk: each row reaches only as far as its own token.
            plan.push(Dispatch {
                program: Program::AttentionWide,
                barrier: true,
                workgroups: (CHUNK * shape.query_heads) as u32,
                arguments: attention_arguments(
                    attended.va(),
                    queries.va(),
                    key_base,
                    value_base,
                    0,
                    shape.query_heads,
                    shape.query_heads / shape.kv_heads,
                    cache_row,
                    1.0 / (shape.head_dim as f32).sqrt(),
                    0,
                    true,
                    RowVa::flat(scan_row.va()),
                ),
            });
            plan.push(Dispatch {
                program: Program::Elementwise,
                barrier: true,
                workgroups: (CHUNK * shape.query_heads) as u32,
                arguments: elementwise_arguments(
                    attended.va(),
                    attended.va(),
                    mixed.va() + (shape.head_dim * 4) as u64,
                    0,
                    CHUNK * shape.query_heads * shape.head_dim,
                    ElementwiseOp::SigmoidGate,
                    shape.head_dim,
                    [shape.head_dim, shape.head_dim, shape.head_dim * 2, 0],
                ),
            });
            plan.push(Dispatch {
                program: Program::PrefillHalf,
                barrier: true,
                workgroups: sliced_workgroups(shape.query_heads * shape.head_dim, CHUNK),
                arguments: half_arguments(
                    half_hidden.va(),
                    attended.va(),
                    shape.query_heads * shape.head_dim,
                ),
            });
            plan.push(gemm(
                &layer.output.unwrap(),
                projected.va(),
                half_hidden.va(),
                weight_va,
                CHUNK,
            ));
            attention_index += 1;
        } else {
            let state_base = states.va() + (recurrent_index * state_span * 4) as u64;
            let window_base = windows.va() + (recurrent_index * window_span * 4) as u64;
            plan.push(gemm(
                &layer.qkv.unwrap(),
                qkv.va(),
                half_hidden.va(),
                weight_va,
                CHUNK,
            ));
            plan.push(gemm(
                &layer.gate.unwrap(),
                gate_stream.va(),
                half_hidden.va(),
                weight_va,
                CHUNK,
            ));
            plan.push(gemm(
                &layer.alpha.unwrap(),
                coefficients.va(),
                half_hidden.va(),
                weight_va,
                CHUNK,
            ));
            plan.push(gemm(
                &layer.beta.unwrap(),
                coefficients_b.va(),
                half_hidden.va(),
                weight_va,
                CHUNK,
            ));
            let channels = recurrence.conv_channels();
            let key_span = recurrence.key_heads * recurrence.state;
            // The convolution and the delta rule each walk the chunk inside the program: the window
            // and the state are what make them sequential, and both fit where a thread can keep
            // them. Everything between the two is per token and independent, so it runs once for
            // the whole chunk as well.
            plan.push(Dispatch {
                program: Program::ConvCausal,
                barrier: true,
                workgroups: channels.div_ceil(256) as u32,
                arguments: conv_arguments(
                    convolved.va(),
                    qkv.va(),
                    window_base,
                    vector_va + layer.conv * 4,
                    channels,
                    recurrence.conv_kernel,
                    CHUNK,
                    0.0,
                    1.0,
                    0,
                    0,
                ),
            });
            for (base, post) in [
                (0usize, 1.0 / (recurrence.state as f32).sqrt()),
                (key_span, 1.0f32),
            ] {
                plan.push(Dispatch {
                    program: Program::L2Row,
                    barrier: true,
                    workgroups: (CHUNK * recurrence.key_heads) as u32,
                    // The heads of one token are contiguous but its tokens are a channel span
                    // apart, so the row needs both a group and a group stride.
                    arguments: norm_arguments(
                        convolved.va() + (base * 4) as u64,
                        convolved.va() + (base * 4) as u64,
                        0,
                        recurrence.state,
                        epsilon,
                        post,
                        recurrence.state,
                        0,
                        recurrence.key_heads,
                        channels,
                        0,
                        0,
                    ),
                });
            }
            plan.push(Dispatch {
                program: Program::Elementwise,
                barrier: true,
                workgroups: CHUNK as u32,
                arguments: elementwise_arguments(
                    decay.va(),
                    coefficients.va(),
                    vector_va + layer.dt_bias * 4,
                    vector_va + layer.ssm_a * 4,
                    CHUNK * recurrence.value_heads,
                    ElementwiseOp::Decay,
                    recurrence.value_heads,
                    [recurrence.value_heads, 128, 0, 0],
                ),
            });
            plan.push(Dispatch {
                program: Program::Elementwise,
                barrier: true,
                workgroups: CHUNK as u32,
                arguments: elementwise_arguments(
                    strength.va(),
                    ones.va(),
                    coefficients_b.va(),
                    0,
                    CHUNK * recurrence.value_heads,
                    ElementwiseOp::SigmoidGate,
                    recurrence.value_heads,
                    [recurrence.value_heads, 0, 128, 0],
                ),
            });
            plan.push(Dispatch {
                program: Program::DeltaRule,
                barrier: true,
                workgroups: recurrence.value_heads as u32,
                arguments: delta_arguments(
                    recurrent_out.va(),
                    state_base,
                    convolved.va(),
                    recurrence.state,
                    convolved.va() + (key_span * 4) as u64,
                    convolved.va() + (2 * key_span * 4) as u64,
                    decay.va(),
                    strength.va(),
                    recurrence.key_heads,
                    CHUNK,
                    channels,
                    recurrence.value_heads * recurrence.state,
                    recurrence.value_heads,
                    0.0,
                    0.0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ),
            });
            plan.push(Dispatch {
                program: Program::RmsRow,
                barrier: true,
                workgroups: (CHUNK * recurrence.value_heads) as u32,
                arguments: norm_arguments(
                    recurrent_out.va(),
                    recurrent_out.va(),
                    vector_va + layer.ssm_norm * 4,
                    recurrence.state,
                    epsilon,
                    1.0 / recurrence.state as f32,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ),
            });
            plan.push(Dispatch {
                program: Program::Elementwise,
                barrier: true,
                workgroups: (CHUNK * recurrence.value_heads * recurrence.state).div_ceil(256)
                    as u32,
                arguments: elementwise_flat(
                    recurrent_out.va(),
                    recurrent_out.va(),
                    gate_stream.va(),
                    0,
                    CHUNK * recurrence.value_heads * recurrence.state,
                    ElementwiseOp::SiluGate,
                ),
            });
            plan.push(Dispatch {
                program: Program::PrefillHalf,
                barrier: true,
                workgroups: sliced_workgroups(recurrence.value_heads * recurrence.state, CHUNK),
                arguments: half_arguments(
                    half_hidden.va(),
                    recurrent_out.va(),
                    recurrence.value_heads * recurrence.state,
                ),
            });
            plan.push(gemm(
                &layer.ssm_out.unwrap(),
                projected.va(),
                half_hidden.va(),
                weight_va,
                CHUNK,
            ));
            recurrent_index += 1;
        }
        plan.push(Dispatch {
            program: Program::Elementwise,
            barrier: true,
            workgroups: (CHUNK * shape.hidden).div_ceil(256) as u32,
            arguments: elementwise_flat(
                hidden.va(),
                hidden.va(),
                projected.va(),
                0,
                CHUNK * shape.hidden,
                ElementwiseOp::Add,
            ),
        });
        if tracing {
            runner.submit(&plan)?;
            plan.clear();
            let last = DIFFERENTIAL_PROMPT.len() - 1;
            let mut sum = 0.0f64;
            for element in 0..shape.hidden {
                let value =
                    f32::from_bits(hidden.read_u32_volatile((last * shape.hidden + element) * 4)?);
                sum += f64::from(value) * f64::from(value);
            }
            println!("qwen38_device layer={index} mixed_norm={:.4}", sum.sqrt());
        }
        plan.push(Dispatch {
            program: Program::RmsRow,
            barrier: true,
            workgroups: CHUNK as u32,
            arguments: norm_arguments(
                normed.va(),
                hidden.va(),
                vector_va + layer.post_norm * 4,
                shape.hidden,
                epsilon,
                inverse_hidden,
                0,
                0,
                0,
                0,
                0,
                0,
            ),
        });
        plan.push(Dispatch {
            program: Program::PrefillHalf,
            barrier: true,
            workgroups: sliced_workgroups(shape.hidden, CHUNK),
            arguments: half_arguments(half_hidden.va(), normed.va(), shape.hidden),
        });
        plan.push(gemm(
            &layer.ffn_gate,
            feed_a.va(),
            half_hidden.va(),
            weight_va,
            CHUNK,
        ));
        plan.push(gemm(
            &layer.ffn_up,
            feed_b.va(),
            half_hidden.va(),
            weight_va,
            CHUNK,
        ));
        plan.push(Dispatch {
            program: Program::SiluHalf,
            barrier: true,
            workgroups: sliced_workgroups(shape.feed_forward, CHUNK),
            arguments: silu_half_arguments(
                half_feed.va(),
                feed_a.va(),
                feed_b.va(),
                shape.feed_forward,
            ),
        });
        plan.push(gemm(
            &layer.ffn_down,
            projected.va(),
            half_feed.va(),
            weight_va,
            CHUNK,
        ));
        plan.push(Dispatch {
            program: Program::Elementwise,
            barrier: true,
            workgroups: (CHUNK * shape.hidden).div_ceil(256) as u32,
            arguments: elementwise_flat(
                hidden.va(),
                projected.va(),
                hidden.va(),
                0,
                CHUNK * shape.hidden,
                ElementwiseOp::Add,
            ),
        });
        if std::env::var_os("TF_QWEN_STEP").is_some() {
            // one dispatch at a time, so a stall names the dispatch that caused it
            for (position, dispatch) in plan.iter().enumerate() {
                let single = vec![Dispatch {
                    program: dispatch.program,
                    barrier: true,
                    workgroups: dispatch.workgroups,
                    arguments: dispatch.arguments.clone(),
                }];
                if let Err(error) = runner.submit(&single) {
                    eprintln!(
                        "qwen38_device stalled layer={index} position={position} op={:?} workgroups={}",
                        dispatch.program, dispatch.workgroups
                    );
                    return Err(error);
                }
            }
        } else {
            runner.submit(&plan)?;
        }
        if tracing {
            let last = DIFFERENTIAL_PROMPT.len() - 1;
            let mut sum = 0.0f64;
            for element in 0..shape.hidden {
                let value =
                    f32::from_bits(hidden.read_u32_volatile((last * shape.hidden + element) * 4)?);
                sum += f64::from(value) * f64::from(value);
            }
            println!(
                "qwen38_device layer={index} kind={} hidden_norm={:.4}",
                if full { "attention" } else { "recurrent" },
                sum.sqrt()
            );
        }
        if index % 16 == 0 || index == shape.layers - 1 {
            println!(
                "qwen38_device layer={index} kind={} dispatches={} elapsed_s={:.1}",
                if full { "attention" } else { "recurrent" },
                plan.len(),
                started.elapsed().as_secs_f64()
            );
        }
    }

    let last = DIFFERENTIAL_PROMPT.len() - 1;
    let plan = vec![
        Dispatch {
            program: Program::RmsRow,
            barrier: true,
            workgroups: CHUNK as u32,
            arguments: norm_arguments(
                normed.va(),
                hidden.va(),
                vector_va + output_norm * 4,
                shape.hidden,
                epsilon,
                inverse_hidden,
                0,
                0,
                0,
                0,
                0,
                0,
            ),
        },
        Dispatch {
            program: Program::PrefillHalf,
            barrier: true,
            workgroups: sliced_workgroups(shape.hidden, CHUNK),
            arguments: half_arguments(half_hidden.va(), normed.va(), shape.hidden),
        },
        gemm(&head, logits.va(), half_hidden.va(), weight_va, CHUNK),
        Dispatch {
            program: Program::F32Argmax,
            barrier: true,
            workgroups: 1,
            arguments: argmax_arguments(
                selection.va(),
                logits.va() + (last * vocabulary * 4) as u64,
                vocabulary,
            ),
        },
    ];
    selection.arm(0)?;
    runner.submit(&plan)?;
    let chosen = selection.token(
        0,
        ScannedRow::new(&logits, last * vocabulary * 4, vocabulary),
    )? as usize;
    println!(
        "qwen38_device greedy_token={chosen} frozen_token={FROZEN_TOKEN} elapsed_s={:.1}",
        started.elapsed().as_secs_f64()
    );
    if chosen != FROZEN_TOKEN {
        return Err(io::Error::other(format!(
            "the device path selects token {chosen} where the frozen record holds {FROZEN_TOKEN}"
        )));
    }
    println!(
        "qwen38_device chunk_tokens={CHUNK} compute_ms={:.1} tokens_per_second={:.1}",
        compute.elapsed().as_secs_f64() * 1.0e3,
        CHUNK as f64 / compute.elapsed().as_secs_f64(),
    );
    println!("qwen38_device verdict=matches_frozen_token");
    Ok(())
}

fn gemm(plane: &Plane, output: u64, activation: u64, base: u64, tokens: usize) -> Dispatch {
    let tokens_per_tile = if plane.kind == Kind::Q6 { 64 } else { 128 };
    let token_tiles = tokens / tokens_per_tile;
    Dispatch {
        barrier: true,
        program: match plane.kind {
            Kind::Q4 => Program::Q4GemmF16,
            Kind::Q6 => Program::Q6GemmF16,
            Kind::Q8 => Program::Q8GemmF16,
        },
        workgroups: (plane.rows / 128 * token_tiles) as u32,
        arguments: gemm_arguments(
            output,
            base + plane.offset,
            activation,
            plane.rows,
            plane.columns,
            token_tiles,
            if plane.kind == Kind::Q8 {
                base + plane.scales
            } else {
                0
            },
            false,
            5,
        ),
    }
}
