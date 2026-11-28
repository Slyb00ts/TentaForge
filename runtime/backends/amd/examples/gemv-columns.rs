// =============================================================================
// File: gemv-columns.rs
// Description: Checks the several-column Q4_K matrix-vector product against the exact CPU reference on frozen Bielik weights, and prices it against the one-column form, before anything on an answer path dispatches it.
// Example: cargo run --release -p tenta-backend-amd --features amd --example gemv-columns
// =============================================================================
//
// A development example. It is not in the measured binary's dependency closure and no production
// path reaches it.
//
// **Why this exists before the kernel is wired anywhere.** A decode step is bound by reading the
// weights, so a product that reads them once and answers `N` tokens is worth `N` times a product
// that answers one. The temptation is to measure that first and check it afterwards, and this tree
// has just paid for doing exactly that: a sixteen-token tile of the tiled product assembled,
// dispatched, agreed across its own streams, measured beautifully — and answered wrongly from the
// fourth token. It was withdrawn.
//
// So the order here is fixed: **the reference first**, on real frozen weights, and the clock only
// after. The comparison is against `tenta_reference::q4_k_row_dot`, which decodes the stored blocks
// on the host and is the same reference the tiled product is checked against.

use std::io;
use std::time::Duration;
use tenta_backend_amd::kernels::chunk::{KV_ELEMENTS, NativePrefillEngine, ProgramShape};
use tenta_backend_amd::kernels::gemm::{half_bits, half_value};
use tenta_backend_amd::kernels::program::{Dispatch, Program};
use tenta_backend_amd::kernels::qwen::{DispatchRunner, RESIDENT_ROW_GROUP};
use tenta_backend_amd::memory::{MemoryBuffer, MemoryKind};
use tenta_backend_amd::submit::NativeContext;
use tenta_model_formats::{
    FrozenGguf, FrozenModelProfile, GgufLimits, MAX_PAYLOAD_READ_BYTES, QuantizationType,
    TensorPayload,
};
use tenta_quant::{
    BlockDecodeBudget, BlockDecodeLimits, NumericRegistry, RegisteredSemanticRef, standard_alias,
};
use tenta_reference::q4_k_row_dot;

fn model_file() -> &'static str {
    tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf")
}
/// The contraction width of the frozen query projection, and the rows this checks.
const COLUMNS: usize = 4_096;
/// **Which projection is priced, because the answer depends on it.**
///
/// A layer's projections are not one shape: the query and the output are `4 096` rows, which is one
/// hundred and twenty-eight workgroups over sixty-four compute units, and the feed-forward gate and
/// up are `14 336`, which is four hundred and forty-eight. A product bound by latency at the narrow
/// one can be bound by its stream at the wide one, so both are measured rather than one taken for
/// the model.
fn rows_from_environment() -> usize {
    std::env::var("TF_GEMV_ROWS")
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|rows: &usize| (*rows).is_multiple_of(RESIDENT_ROW_GROUP) && *rows > 0)
        .unwrap_or(4_096)
}
/// One stored `Q4_K` super-block: a scale, a minimum, twelve packed sub-block scales and a hundred
/// and twenty-eight nibble pairs.
const STEP_BYTES: usize = 144;
const ROW_BYTES: usize = COLUMNS / 256 * STEP_BYTES;
/// The tensor each row count is read from, so the weights are always real ones.
fn tensor_for(rows: usize) -> &'static str {
    if rows > 4_096 {
        "blk.0.ffn_gate.weight"
    } else {
        "blk.0.attn_q.weight"
    }
}

/// Values that are not a pattern the product could satisfy by accident.
fn pseudo_random(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 2_003) as f32 - 1_001.0) / 512.0
}

/// **The resident weight layout this product reads: step-major inside a group of rows.**
///
/// The program advances its weight pointer by one group's whole step — `144 * 32` bytes — every
/// iteration, and finds row `r` of the group at `r * 144` inside it. So the stored row-major bytes
/// are transposed here into the order the device reads them, which is what the serving path's own
/// resident arena does and what makes one workgroup read one contiguous stream.
fn resident(weights: &[u8], rows: usize) -> Vec<u8> {
    let steps = COLUMNS / 256;
    let mut packed = vec![0u8; rows * ROW_BYTES];
    for row in 0..rows {
        let group = row / RESIDENT_ROW_GROUP;
        let within = row % RESIDENT_ROW_GROUP;
        for step in 0..steps {
            let from = row * ROW_BYTES + step * STEP_BYTES;
            let to = (group * steps + step) * RESIDENT_ROW_GROUP * STEP_BYTES + within * STEP_BYTES;
            packed[to..to + STEP_BYTES].copy_from_slice(&weights[from..from + STEP_BYTES]);
        }
    }
    packed
}

/// **The activation layout this product reads.**
///
/// Row-major halves, with each group of eight in the order a single mask over a packed-nibble word
/// produces — `0, 2, 1, 3, 4, 6, 5, 7`. That order is an involution on the group and matching it
/// here is what removes a byte shuffle from every weight word.
fn encode(values: &[f32]) -> Vec<u8> {
    const ORDER: [usize; 8] = [0, 2, 1, 3, 4, 6, 5, 7];
    let mut bytes = vec![0u8; values.len() * 2];
    for (group, chunk) in values.as_chunks::<8>().0.iter().enumerate() {
        for (slot, value) in chunk.iter().enumerate() {
            let at = (group * 8 + ORDER[slot]) * 2;
            bytes[at..at + 2].copy_from_slice(&half_bits(*value).to_le_bytes());
        }
    }
    bytes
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

fn rate(elapsed: Duration, repeats: usize) -> f64 {
    elapsed.as_secs_f64() * 1_000.0 / repeats as f64
}

fn main() -> io::Result<()> {
    let rows = rows_from_environment();
    let model = {
        let path = std::path::Path::new(&model_file()).to_path_buf();
        let mut original = tenta_model_formats::FrozenGgufConstruction::holding(
            path,
            FrozenModelProfile::Bielik7BQ4Km,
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
    let tensor = model
        .tensor(tensor_for(rows))
        .map_err(|error| io::Error::other(error.to_string()))?;
    let descriptor = tensor.descriptor();
    if descriptor.quantization != QuantizationType::Q4K {
        return Err(io::Error::other(format!(
            "{} is {:?} and this product reads Q4_K",
            descriptor.name, descriptor.quantization
        )));
    }
    println!(
        "gemv-columns tensor={} dimensions={:?} bytes={} asking_rows={rows} row_bytes={ROW_BYTES}",
        descriptor.name, descriptor.dimensions, descriptor.byte_len
    );
    let weights = read_bounded(&tensor, rows * ROW_BYTES)?;
    let packed = resident(&weights, rows);

    // Two distinct tokens, so a product that answered the same one twice would be caught.
    let raw: Vec<Vec<f32>> = (0..2)
        .map(|column| {
            (0..COLUMNS)
                .map(|index| pseudo_random(0x5eed_0000 + column as u64, index))
                .collect()
        })
        .collect();
    // What the device really contracts, which is the half-precision rounding of the above. The
    // reference is asked for the same values, so the comparison is of the product and not of the
    // conversion.
    let rounded: Vec<Vec<f32>> = raw
        .iter()
        .map(|row| row.iter().map(|v| half_value(half_bits(*v))).collect())
        .collect();

    let mut runner = DispatchRunner::open()?;
    // The example's own handle on the primary device. The runner has one too, and holding a
    // reference to it would borrow the runner for the whole body — the other development examples
    // open their own for the same reason.
    let context = NativeContext::open_primary()?;
    let context = &context;
    let mut weight_buffer =
        MemoryBuffer::allocate(context, packed.len() as u64, MemoryKind::DeviceData)?;
    weight_buffer.write(0, &packed)?;
    let activation_bytes: Vec<u8> = rounded.iter().flat_map(|row| encode(row)).collect();
    let mut activation =
        MemoryBuffer::allocate(context, activation_bytes.len() as u64, MemoryKind::HostData)?;
    activation.write(0, &activation_bytes)?;
    let out = MemoryBuffer::allocate(context, (rows * 2 * 4) as u64, MemoryKind::HostData)?;

    let arguments = |columns: usize| -> Vec<(usize, u64)> {
        let mut words = vec![
            (0, out.va()),
            (8, weight_buffer.va()),
            (16, activation.va()),
            (24, (COLUMNS / 256) as u64),
            (28, ROW_BYTES as u64),
        ];
        if columns > 1 {
            // One activation row and one output row, both in bytes.
            words.push((32, (COLUMNS * 2) as u64));
            words.push((36, (rows * 4) as u64));
        }
        words
    };
    let plan = |program: Program, columns: usize| Dispatch {
        program,
        barrier: true,
        workgroups: (rows / RESIDENT_ROW_GROUP) as u32,
        arguments: arguments(columns),
    };

    // **The reference, before the clock.**
    runner.submit(&[plan(Program::Q4GemvF16C2, 2)])?;
    let mut produced = vec![0u8; rows * 2 * 4];
    out.read(0, &mut produced)?;
    let device: Vec<f32> = produced
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect();

    let mut worst = 0.0f64;
    let mut worst_at = (0usize, 0usize);
    let mut dot = 0.0f64;
    let mut square_device = 0.0f64;
    let registry = NumericRegistry::with_standard_formats().map_err(io::Error::other)?;
    let storage = RegisteredSemanticRef::of(
        registry
            .resolve(&standard_alias(&registry, "gguf-q4-k").map_err(io::Error::other)?)
            .map_err(io::Error::other)?,
    )
    .map_err(io::Error::other)?;
    let blocks = rows
        .checked_mul(rounded.len())
        .and_then(|value| value.checked_mul(COLUMNS / 256))
        .and_then(|value| value.checked_mul(2))
        .ok_or_else(|| io::Error::other("reference decode count overflow"))?;
    let blocks = u64::try_from(blocks).map_err(io::Error::other)?;
    let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
        blocks,
        input_bytes: blocks
            .checked_mul(144)
            .ok_or_else(|| io::Error::other("reference byte count overflow"))?,
        output_elements: blocks
            .checked_mul(256)
            .ok_or_else(|| io::Error::other("reference output count overflow"))?,
    });
    let mut square_reference = 0.0f64;
    for (column, values) in rounded.iter().enumerate() {
        for row in 0..rows {
            let expected = q4_k_row_dot(
                &registry,
                &storage,
                &mut budget,
                &weights[row * ROW_BYTES..(row + 1) * ROW_BYTES],
                values,
            )
            .map_err(|error| io::Error::other(format!("{error:?}")))?;
            let got = device[column * rows + row];
            let off = f64::from((got - expected).abs()) / f64::from(expected.abs().max(1.0));
            if off > worst {
                worst = off;
                worst_at = (column, row);
            }
            dot += f64::from(got) * f64::from(expected);
            square_device += f64::from(got) * f64::from(got);
            square_reference += f64::from(expected) * f64::from(expected);
        }
    }
    let cosine = dot / (square_device.sqrt() * square_reference.sqrt());
    println!(
        "gemv-columns columns=2 rows={rows} worst_relative={worst:.3e} at={worst_at:?} \
         cosine={cosine:.9}"
    );
    if cosine < 0.999_99 {
        return Err(io::Error::other(
            "the two-column product disagrees with the exact CPU reference",
        ));
    }

    // **Only now the clock, and in the regime a decode step actually runs in.**
    //
    // One projection of one layer is `8.4 MB` of weights, and a single dispatch of it reaches about
    // `78 GB/s` — nowhere near the `489 GB/s` a whole step sustains. A step is not one dispatch: it
    // is seven projections over forty layers, back to back, and the queue stays full. So the chain
    // below is what is timed, because a shape measured one dispatch at a time is measured where it
    // is bound by latency rather than by the stream it is supposed to be bound by.
    const CHAIN: usize = 64;
    const REPEATS: usize = 8;
    let chained = |program: Program, columns: usize| -> Vec<Dispatch> {
        (0..CHAIN)
            .map(|index| Dispatch {
                // Every one of them reads the same weights and writes the same rows, so nothing
                // between them has to be ordered — which is what a run of projections is.
                barrier: index == 0,
                ..plan(program, columns)
            })
            .collect()
    };
    let mut one = Duration::ZERO;
    let mut two = Duration::ZERO;
    for pass in 0..=REPEATS {
        let a = runner.submit(&chained(Program::Q4GemvF16, 1))?;
        let b = runner.submit(&chained(Program::Q4GemvF16C2, 2))?;
        // The first pass is thrown away: the board's clock leaves idle over it.
        if pass > 0 {
            one += a;
            two += b;
        }
    }
    let per_one = rate(one, REPEATS * CHAIN);
    let per_two = rate(two, REPEATS * CHAIN);
    let bytes = (rows * ROW_BYTES) as f64;
    println!(
        "gemv-columns rows={rows} chain={CHAIN} one_column_ms={per_one:.4} ({:.0} GB/s) \
         two_columns_ms={per_two:.4} ({:.0} GB/s) ratio={:.3} tokens_per_weight_pass={:.3}",
        bytes / (per_one / 1_000.0) / 1e9,
        bytes / (per_two / 1_000.0) / 1e9,
        per_two / per_one,
        2.0 / (per_two / per_one),
    );

    // **And the kernel this backend's own decode dispatches, over the same weights.**
    //
    // Two products carry the name: the generated half-precision one above, which the Qwen engine
    // runs, and a hand-written `wave32` one reading `Q8_1` activations, which is what
    // `Stage::GemvQ4` is. A whole decode step reads about `4.17 GB` in `9.05 ms`, which is `461
    // GB/s`, and the generated one measures well under half of that — so they cannot both be the
    // step's product. This says which.
    let mut engine = NativePrefillEngine::with_cache(
        packed.len() as u64,
        1,
        1,
        256,
        1.0e-5,
        11_264,
        ProgramShape {
            query_heads: 32,
            hidden: 4_096,
            kv_elements: KV_ELEMENTS,
        },
    )?;
    // Row-major, which is the layout this engine's arena holds and the hand-written product reads.
    engine.load_weights(0, &weights)?;
    let resident_out = MemoryBuffer::allocate(context, (rows * 4) as u64, MemoryKind::HostData)?;
    let mut resident_activation =
        MemoryBuffer::allocate(context, (COLUMNS * 4) as u64, MemoryKind::DeviceData)?;
    resident_activation.zero()?;
    let mut native = Duration::ZERO;
    for pass in 0..=REPEATS {
        let elapsed = engine.gemv_probe(
            resident_out.va(),
            0,
            resident_activation.va(),
            rows,
            COLUMNS,
            CHAIN,
        )?;
        if pass > 0 {
            native += elapsed;
        }
    }
    let per_native = rate(native, REPEATS * CHAIN);
    println!(
        "gemv-columns rows={rows} this_backend_ms={per_native:.4} ({:.0} GB/s) \
         against_generated={:.2}x",
        bytes / (per_native / 1_000.0) / 1e9,
        per_one / per_native,
    );

    // **And its two-column variant: the reference first, then the clock.**
    //
    // This product's activation is not half precision. A lane reads one thirty-two-element block of
    // four bytes of scale and thirty-two signed bytes, and contracts them with `v_dot4_i32_iu8`. So
    // the reference is built from the same quantisation the device is handed, and what is compared is
    // the product rather than the rounding.
    let block_bytes = 36usize;
    let blocks = COLUMNS / 32;
    let activation_row = blocks * block_bytes;
    let mut quantized = vec![0u8; 2 * activation_row];
    let mut dequantized = vec![vec![0.0f32; COLUMNS]; 2];
    for (column, values) in rounded.iter().enumerate() {
        for block in 0..blocks {
            let span = &values[block * 32..block * 32 + 32];
            let peak = span.iter().fold(0.0f32, |worst, v| worst.max(v.abs()));
            let scale = if peak == 0.0 { 0.0 } else { peak / 127.0 };
            let at = column * activation_row + block * block_bytes;
            quantized[at..at + 4].copy_from_slice(&scale.to_le_bytes());
            for (index, value) in span.iter().enumerate() {
                let q = if scale == 0.0 {
                    0i8
                } else {
                    (value / scale).round().clamp(-127.0, 127.0) as i8
                };
                quantized[at + 4 + index] = q as u8;
                dequantized[column][block * 32 + index] = f32::from(q) * scale;
            }
        }
    }
    let mut quantized_dev =
        MemoryBuffer::allocate(context, quantized.len() as u64, MemoryKind::HostData)?;
    quantized_dev.write(0, &quantized)?;
    let pair_out = MemoryBuffer::allocate(context, (rows * 2 * 4) as u64, MemoryKind::HostData)?;
    engine.gemv_c2_probe(
        pair_out.va(),
        0,
        quantized_dev.va(),
        rows,
        COLUMNS,
        1,
        activation_row as u64,
        (rows * 4) as u64,
    )?;
    let mut pair_raw = vec![0u8; rows * 2 * 4];
    pair_out.read(0, &mut pair_raw)?;
    let pair: Vec<f32> = pair_raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect();
    let mut pair_worst = 0.0f64;
    let mut pair_at = (0usize, 0usize);
    let mut pair_dot = 0.0f64;
    let mut pair_square_device = 0.0f64;
    let mut pair_square_reference = 0.0f64;
    for (column, values) in dequantized.iter().enumerate() {
        for row in 0..rows {
            let expected = q4_k_row_dot(
                &registry,
                &storage,
                &mut budget,
                &weights[row * ROW_BYTES..(row + 1) * ROW_BYTES],
                values,
            )
            .map_err(|error| io::Error::other(format!("{error:?}")))?;
            let got = pair[column * rows + row];
            let off = f64::from((got - expected).abs()) / f64::from(expected.abs().max(1.0));
            if off > pair_worst {
                pair_worst = off;
                pair_at = (column, row);
            }
            pair_dot += f64::from(got) * f64::from(expected);
            pair_square_device += f64::from(got) * f64::from(got);
            pair_square_reference += f64::from(expected) * f64::from(expected);
        }
    }
    let pair_cosine = pair_dot / (pair_square_device.sqrt() * pair_square_reference.sqrt());
    println!(
        "gemv-columns this_backend columns=2 rows={rows} worst_relative={pair_worst:.3e} \
         at={pair_at:?} cosine={pair_cosine:.9}"
    );
    if pair_cosine < 0.999_99 {
        return Err(io::Error::other(
            "the two-column wave32 product disagrees with the exact CPU reference",
        ));
    }

    let mut native_two = Duration::ZERO;
    for pass in 0..=REPEATS {
        let elapsed = engine.gemv_c2_probe(
            pair_out.va(),
            0,
            quantized_dev.va(),
            rows,
            COLUMNS,
            CHAIN,
            activation_row as u64,
            (rows * 4) as u64,
        )?;
        if pass > 0 {
            native_two += elapsed;
        }
    }
    // **The same shape with both columns reading one activation, which separates the two costs.**
    //
    // The arithmetic is identical — every dot product still runs — and only the second stream is
    // gone. If the time falls to the one-column figure the cost is memory; if it does not, it is the
    // work.
    let mut native_same = Duration::ZERO;
    for pass in 0..=REPEATS {
        let elapsed = engine.gemv_c2_probe(
            pair_out.va(),
            0,
            quantized_dev.va(),
            rows,
            COLUMNS,
            CHAIN,
            0,
            (rows * 4) as u64,
        )?;
        if pass > 0 {
            native_same += elapsed;
        }
    }
    println!(
        "gemv-columns this_backend rows={rows} two_columns_one_stream_ms={:.4}",
        rate(native_same, REPEATS * CHAIN)
    );

    let per_native_two = rate(native_two, REPEATS * CHAIN);
    println!(
        "gemv-columns this_backend rows={rows} one_column_ms={per_native:.4} \
         two_columns_ms={per_native_two:.4} ratio={:.3} tokens_per_weight_pass={:.3} \
         ({:.0} GB/s)",
        per_native_two / per_native,
        2.0 / (per_native_two / per_native),
        bytes / (per_native_two / 1_000.0) / 1e9,
    );
    Ok(())
}
