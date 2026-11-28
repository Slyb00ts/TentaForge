// =============================================================================
// File: qwen3-ops.rs
// Description: Checks dense qwen3's device programs against the CPU reference before the engine chains them: the prompt attention at sixteen and at thirty-two heads of one hundred and twenty-eight, and the gather over the resident Q6_K embedding table.
// Example: cargo run --release -p tenta-backend-amd --features amd,conformance --example qwen3-ops
// =============================================================================

//! **One program at a time, on the shapes the model uses** (TF-P02-079), the way `qwen38-ops`
//! checks the hybrid's: a defect is attributed before any two programs are chained.
//!
//! - `AttentionFlashH128` against `tenta_reference::qwen::attend` over a causal chunk that starts
//!   off a tile boundary and ends three quarters into one, and over a chunk of one token. The cache
//!   is half precision and so is the program's arithmetic, so the reference reads the same halves
//!   and the tolerance is the one `AttentionFlashWide` is held to, `5e-3`.
//! - `AttentionFlashH128x32` the same way at Qwen3-Reranker 4B's thirty-two heads over eight key
//!   heads (TF-P02-079 slice 4), four query heads to a key head.
//! - `HeadNormRotary` against `RmsRow` then `RotaryPartial`, every value's bits, at a packed pass's
//!   rows, at a chunk from position 21, and at one row deep into a context (the speed slice).
//! - `EmbedGatherQ6` against the registry's `gguf-q6-k` decode of Jina v5's `token_embd.weight`,
//!   laid out in the resident interleaved step as the producer lays it, for token ids at the start
//!   and end of a thirty-two row group and the last row of the table. ggml's arithmetic order is the
//!   program's, so the answer is held to the decode within a rounding of single precision.

use std::io;
use tenta_backend_amd::kernels::chunk::RowVa;
use tenta_backend_amd::kernels::gemm::{half_bits, half_value};
use tenta_backend_amd::kernels::program::{Dispatch, Program};
use tenta_backend_amd::kernels::qwen::{
    DispatchRunner, attention_flash_wide_arguments, embed_arguments,
};
use tenta_backend_amd::kernels::resident::interleaved;
use tenta_model_formats::{
    FrozenGguf, FrozenModelProfile, GgufLimits, MAX_PAYLOAD_READ_BYTES, QuantizationType,
    TensorPayload,
};
use tenta_quant::{
    BlockDecodeBudget, BlockDecodeLimits, BlockInput, NumericRegistry, RegisteredSemanticRef,
    ScalarByteOrder, decode_block, standard_alias,
};
use tenta_reference::qwen::attend;

fn model_file() -> &'static str {
    tenta_test_models::path("bench/jina-v5-small-retrieval-Q5_K_M.gguf")
}
const KV_HEADS: usize = 8;
const HEAD_WIDTH: usize = 128;
const CACHE_ROW: usize = KV_HEADS * HEAD_WIDTH;
const HIDDEN: usize = 1024;
const VOCABULARY: usize = 151_936;
const Q6_BLOCK: usize = 210;

fn pseudo_random(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 2_003) as f32 - 1_001.0) / 512.0
}

fn write_floats(
    buffer: &mut tenta_backend_amd::memory::MemoryBuffer,
    values: &[f32],
) -> io::Result<()> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    buffer.write(0, &bytes)
}

fn write_halves(
    buffer: &mut tenta_backend_amd::memory::MemoryBuffer,
    values: &[f32],
) -> io::Result<()> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| half_bits(*value).to_le_bytes())
        .collect();
    buffer.write(0, &bytes)
}

fn through_half(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|value| half_value(half_bits(*value)))
        .collect()
}

fn read_floats(
    buffer: &tenta_backend_amd::memory::MemoryBuffer,
    count: usize,
) -> io::Result<Vec<f32>> {
    let mut values = vec![0.0f32; count];
    for (index, slot) in values.iter_mut().enumerate() {
        *slot = f32::from_bits(buffer.read_u32_volatile(index * 4)?);
    }
    Ok(values)
}

fn compare(name: &str, native: &[f32], reference: &[f32], tolerance: f32) -> io::Result<()> {
    if native.len() != reference.len() || native.is_empty() {
        return Err(io::Error::other(format!(
            "{name} produced {} values against a reference of {}",
            native.len(),
            reference.len()
        )));
    }
    let mut worst = 0.0f32;
    for (got, want) in native.iter().zip(reference) {
        if !got.is_finite() {
            return Err(io::Error::other(format!("{name} produced {got}")));
        }
        worst = worst.max((got - want).abs());
    }
    println!(
        "qwen3_ops {name} values={} max_error={worst:.9}",
        native.len()
    );
    if !worst.le(&tolerance) {
        return Err(io::Error::other(format!(
            "{name} departs from the reference by {worst}, past {tolerance}"
        )));
    }
    Ok(())
}

/// One causal chunk of `chunk` queries starting at position `first`, through the program and the
/// reference.
fn check_attention(
    runner: &mut DispatchRunner,
    program: Program,
    heads: usize,
    first: usize,
    chunk: usize,
) -> io::Result<()> {
    let depth = first + chunk;
    // The program walks whole sixteen-key tiles, so the cache holds them; the reference never
    // looks past `depth`.
    let padded = depth.div_ceil(16) * 16 + 16;
    let queries: Vec<f32> = (0..chunk * heads * HEAD_WIDTH)
        .map(|index| pseudo_random(0x3c4 + first as u64, index) * 0.4)
        .collect();
    let keys: Vec<f32> = (0..padded * CACHE_ROW)
        .map(|index| pseudo_random(0x3c5, index) * 0.4)
        .collect();
    let values: Vec<f32> = (0..padded * CACHE_ROW)
        .map(|index| pseudo_random(0x3c6, index))
        .collect();
    let mut q_dev = runner.allocate((queries.len() * 4) as u64)?;
    let mut k_dev = runner.allocate((keys.len() * 2) as u64)?;
    let mut v_dev = runner.allocate((values.len() * 2) as u64)?;
    let out = runner.allocate((queries.len() * 4) as u64)?;
    write_floats(&mut q_dev, &queries)?;
    write_halves(&mut k_dev, &keys)?;
    write_halves(&mut v_dev, &values)?;
    let keys = through_half(&keys);
    let values = through_half(&values);
    // An identity row of the block table: entry `i` names block `i`.
    let blocks = padded.div_ceil(16);
    let mut row = runner.allocate((blocks * 4) as u64)?;
    let entries: Vec<u8> = (0..blocks as u32).flat_map(u32::to_le_bytes).collect();
    row.write(0, &entries)?;
    runner.submit(&[Dispatch {
        program,
        barrier: true,
        workgroups: (chunk.div_ceil(16) * heads) as u32,
        arguments: attention_flash_wide_arguments(
            out.va(),
            q_dev.va(),
            k_dev.va(),
            v_dev.va(),
            first,
            0,
            chunk,
            RowVa::flat(row.va()),
        ),
    }])?;
    let native = read_floats(&out, queries.len())?;
    let group = heads / KV_HEADS;
    let mut expected = vec![0.0f32; queries.len()];
    for token in 0..chunk {
        let reach = first + token + 1;
        for head in 0..heads {
            let kv = head / group;
            let mut key_run = Vec::with_capacity(reach * HEAD_WIDTH);
            let mut value_run = Vec::with_capacity(reach * HEAD_WIDTH);
            for step in 0..reach {
                let base = step * CACHE_ROW + kv * HEAD_WIDTH;
                key_run.extend_from_slice(&keys[base..base + HEAD_WIDTH]);
                value_run.extend_from_slice(&values[base..base + HEAD_WIDTH]);
            }
            let at = (token * heads + head) * HEAD_WIDTH;
            attend(
                &queries[at..at + HEAD_WIDTH],
                &key_run,
                &value_run,
                reach,
                &mut expected[at..at + HEAD_WIDTH],
            );
        }
    }
    compare(
        &format!("{}_first{first}_chunk{chunk}", program.name()),
        &native,
        &expected,
        5.0e-3,
    )
}

fn read_bounded(payload: &TensorPayload<'_>, length: usize) -> io::Result<Vec<u8>> {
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

/// The registry's decode of one row of `Q6_K` blocks.
fn decode_row(registry: &NumericRegistry, row: &[u8]) -> io::Result<Vec<f32>> {
    let storage = RegisteredSemanticRef::of(
        registry
            .resolve(&standard_alias(registry, "gguf-q6-k").map_err(io::Error::other)?)
            .map_err(io::Error::other)?,
    )
    .map_err(io::Error::other)?;
    let blocks = (row.len() / Q6_BLOCK) as u64;
    let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
        blocks,
        input_bytes: blocks * Q6_BLOCK as u64,
        output_elements: blocks * 256,
    });
    let mut values = Vec::with_capacity(row.len() / Q6_BLOCK * 256);
    for block in row.as_chunks::<Q6_BLOCK>().0 {
        let mut bits = [0_u32; 256];
        decode_block(
            registry,
            &storage,
            BlockInput {
                bytes: block,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut bits,
            &mut budget,
        )
        .map_err(io::Error::other)?;
        values.extend(bits.iter().map(|word| f32::from_bits(*word)));
    }
    Ok(values)
}

fn check_gather(runner: &mut DispatchRunner) -> io::Result<()> {
    let model = {
        let mut original = tenta_model_formats::FrozenGgufConstruction::holding(
            model_file().into(),
            FrozenModelProfile::JinaV5SmallQ5Km,
            GgufLimits::default(),
        );
        FrozenGguf::open(&mut original, None)
            .map_err(|_| io::Error::other("the GGUF read was refused"))?;
        match original.into_ready() {
            tenta_model_formats::FrozenOutcome::Ready(model) => model,
            tenta_model_formats::FrozenOutcome::Interrupted(_) => {
                return Err(io::Error::other("GGUF read interrupted"));
            }
        }
    };
    let tensor = model
        .tensor("token_embd.weight")
        .map_err(|error| io::Error::other(error.to_string()))?;
    if tensor.descriptor().quantization != QuantizationType::Q6K {
        return Err(io::Error::other("token_embd.weight is not Q6_K"));
    }
    let steps = HIDDEN / 256;
    let row_bytes = steps * Q6_BLOCK;
    let source = read_bounded(&tensor, VOCABULARY * row_bytes)?;
    // The resident step: rows interleaved in thirty-twos, padded to the next 128.
    let stored_rows = VOCABULARY.div_ceil(128) * 128;
    let mut table = vec![0u8; stored_rows * row_bytes];
    for row in 0..VOCABULARY {
        for step in 0..steps {
            let from = row * row_bytes + step * Q6_BLOCK;
            let to = interleaved(row, step, steps, Q6_BLOCK);
            table[to..to + Q6_BLOCK].copy_from_slice(&source[from..from + Q6_BLOCK]);
        }
    }
    let tokens: [u32; 6] = [0, 31, 32, 9_693, 151_668, (VOCABULARY - 1) as u32];
    let mut table_dev = runner.allocate(table.len() as u64)?;
    table_dev.write(0, &table)?;
    let mut ids = runner.allocate((tokens.len() * 4) as u64)?;
    let id_bytes: Vec<u8> = tokens.iter().flat_map(|id| id.to_le_bytes()).collect();
    ids.write(0, &id_bytes)?;
    let hidden = runner.allocate((tokens.len() * HIDDEN * 4) as u64)?;
    runner.submit(&[Dispatch {
        program: Program::EmbedGatherQ6,
        barrier: true,
        workgroups: tokens.len() as u32,
        arguments: embed_arguments(hidden.va(), table_dev.va(), ids.va(), HIDDEN, row_bytes),
    }])?;
    let native = read_floats(&hidden, tokens.len() * HIDDEN)?;
    let registry = NumericRegistry::with_standard_formats().map_err(io::Error::other)?;
    let mut expected = Vec::with_capacity(native.len());
    for token in tokens {
        let at = token as usize * row_bytes;
        expected.extend(decode_row(&registry, &source[at..at + row_bytes])?);
    }
    // A rounding of single precision at the table's own scale.
    let scale = expected
        .iter()
        .fold(0.0f32, |worst, value| worst.max(value.abs()));
    compare("embed_gather_q6", &native, &expected, scale * 1.0e-6)
}

/// **`HeadNormRotary` against the two programs it replaces, bit for bit** (TF-P02-079 speed
/// slice): `RmsRow` over each head of 128 into a staging row, then `RotaryPartial` over it from
/// `first`, against the fused program from the same source in one pass. `rows` rows of `heads`
/// heads; every value's bits must agree.
fn check_head_norm_rotary(
    runner: &mut DispatchRunner,
    rows: usize,
    heads: usize,
    first: usize,
) -> io::Result<()> {
    use tenta_backend_amd::kernels::qwen::{
        head_norm_rotary_arguments, norm_arguments, rotary_arguments,
    };
    const BASE: f32 = 3_500_000.0;
    const EPSILON: f32 = 1e-6;
    let width = rows * heads * HEAD_WIDTH;
    let source: Vec<f32> = (0..width).map(|index| pseudo_random(7, index)).collect();
    let weights: Vec<f32> = (0..HEAD_WIDTH)
        .map(|index| 1.0 + pseudo_random(11, index) / 4.0)
        .collect();
    let mut source_dev = runner.allocate((width * 4) as u64)?;
    write_floats(&mut source_dev, &source)?;
    let mut weights_dev = runner.allocate((HEAD_WIDTH * 4) as u64)?;
    write_floats(&mut weights_dev, &weights)?;
    let separate = runner.allocate((width * 4) as u64)?;
    let fused = runner.allocate((width * 4) as u64)?;
    let inverse_head = 1.0 / HEAD_WIDTH as f32;
    let norm = Dispatch {
        program: Program::RmsRow,
        barrier: true,
        workgroups: (rows * heads) as u32,
        arguments: norm_arguments(
            separate.va(),
            source_dev.va(),
            weights_dev.va(),
            HEAD_WIDTH,
            EPSILON,
            inverse_head,
            HEAD_WIDTH,
            0,
            0,
            0,
            0,
            0,
        ),
    };
    let turn = Dispatch {
        program: Program::RotaryPartial,
        barrier: true,
        workgroups: (rows * heads) as u32,
        arguments: rotary_arguments(separate.va(), HEAD_WIDTH, HEAD_WIDTH, heads, first, BASE),
    };
    let both = Dispatch {
        program: Program::HeadNormRotary,
        barrier: true,
        workgroups: (rows * heads) as u32,
        arguments: head_norm_rotary_arguments(
            fused.va(),
            source_dev.va(),
            weights_dev.va(),
            heads,
            first,
            EPSILON,
            inverse_head,
            BASE,
            inverse_head,
        ),
    };
    runner.submit(&[norm, turn, both])?;
    let (separate, fused) = (read_floats(&separate, width)?, read_floats(&fused, width)?);
    let differing = separate
        .iter()
        .zip(&fused)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!(
        "qwen3_ops head_norm_rotary rows={rows} heads={heads} first={first} values={width} differing_bits={differing}"
    );
    if differing != 0 || fused.iter().any(|value| !value.is_finite()) {
        return Err(io::Error::other(format!(
            "HeadNormRotary differs from RmsRow and RotaryPartial in {differing} of {width} values"
        )));
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let mut runner = DispatchRunner::open()?;
    for (program, heads) in [
        (Program::AttentionFlashH128, 16),
        (Program::AttentionFlashH128x32, 32),
    ] {
        check_attention(&mut runner, program, heads, 21, 37)?;
        check_attention(&mut runner, program, heads, 0, 1)?;
        check_attention(&mut runner, program, heads, 0, 64)?;
    }
    check_gather(&mut runner)?;
    check_head_norm_rotary(&mut runner, 180, 16, 0)?;
    check_head_norm_rotary(&mut runner, 37, 8, 21)?;
    check_head_norm_rotary(&mut runner, 1, 16, 4_000)?;
    println!("qwen3_ops verdict=pass");
    Ok(())
}
