// =============================================================================
// File: gemma4_head_norm_device_tests.rs
// Description: Gemma 4's head norm on the card: a layer's key, value and query head norms (their rotary and their pool write, halves and the FP8 cache's codes) as one dispatch of the head norm, held bit for bit to the norm's chain over the same blocks, every row of the wave, NaN and infinite rows included. Opens /dev/kfd on card 0 and is ignored by the gate.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib gemma4_head_norm_device -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::whisper_runner::WhisperRunner;
use crate::emitter::gemma4_program::{Gemma4Kernel, NormArguments, PoolPlace, gemma4_row_entry};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;

fn buffer(context: &NativeContext, bytes: &[u8]) -> MemoryBuffer {
    let size = (bytes.len() as u64).max(4).next_multiple_of(4096);
    let mut buffer =
        MemoryBuffer::allocate(context, size, MemoryKind::DeviceData).expect("a buffer");
    buffer.zero().expect("zeroed");
    buffer.write(0, bytes).expect("written");
    buffer
}

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn read(buffer: &MemoryBuffer, bytes: usize) -> Vec<u8> {
    let mut out = vec![0_u8; bytes];
    buffer.read(0, &mut out).expect("read");
    out
}

/// Values in `[-scale, scale)` from a xorshift stream.
fn values(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (((state >> 40) as f32 / (1_u64 << 23) as f32) - 1.0) * scale
        })
        .collect()
}

/// **The head norm answers the norm's bits** ([`NormArguments::head_chained`]): for the 31B's sliding layer (32 query
/// heads over 16 key heads of 256) and its full layer (32 over 4 of 512), over the half-precision pool and the FP8
/// cache, a wave of 64 rows of two seats whose product rows carry the query, key and value heads: the key's head norm
/// with its rotary and its pool write, the value's unweighted norm with its pool write and the query's with its
/// rotary, as one dispatch of the norm's chain and as one of the head norm (and the query's alone, as a layer whose
/// keys are another's runs it), every stored row and every pool byte bit for bit. Rows carry a NaN, an infinity, a
/// row of zeros, a row of huge values and subnormal values.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_head_norm_answers_the_norms_bits() {
    const ROWS: usize = 64;
    const SEATS: usize = 2;
    const BLOCKS: usize = 8;
    const POSITIONS: usize = BLOCKS * 16;
    let context = NativeContext::open(crate::discovery::Device::First).expect("card 0");
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    for (name, heads, kv_heads, head) in [
        ("sliding", 32_usize, 16_usize, 256_usize),
        ("full", 32, 4, 512),
    ] {
        for codes in [false, true] {
            let element = if codes { 1 } else { 2 };
            let heads_a_row = heads + 2 * kv_heads;
            let mut input = values(ROWS * heads_a_row * head, 7 + head as u64, 3.0);
            let row = heads_a_row * head;
            input[3 * row + 5] = f32::NAN;
            input[5 * row + (heads + 1) * head + 9] = f32::NAN;
            input[6 * row + (heads + kv_heads + 2) * head + 1] = f32::INFINITY;
            input[8 * row..9 * row].fill(0.0);
            input[10 * row..11 * row]
                .iter_mut()
                .for_each(|value| *value *= 1e18);
            input[12 * row..13 * row]
                .iter_mut()
                .enumerate()
                .for_each(|(index, value)| *value = f32::from_bits(0x0000_0100 + index as u32));
            let angles = values(POSITIONS * head, 11, 1.0);
            let (query_weight, key_weight) = (values(head, 13, 2.0), values(head, 17, 0.5));
            // the seats' block tables (blocks of either seat interleaved) and the row table: row r of seat r % 2 at
            // position 3 (r / 2)
            let tables: Vec<u8> = (0..SEATS * BLOCKS)
                .flat_map(|at| (((at % BLOCKS) * SEATS + at / BLOCKS) as u32).to_le_bytes())
                .collect();
            let tables = buffer(&context, &tables);
            let row_table: Vec<u8> = (0..ROWS)
                .flat_map(|r| {
                    gemma4_row_entry(
                        tables.va() + ((r % SEATS) * BLOCKS * 4) as u64,
                        (3 * (r / SEATS)) as u32,
                    )
                })
                .collect();
            let (row_table, input_buffer, angle_buffer, query_weight, key_weight) = (
                buffer(&context, &row_table),
                buffer(&context, &floats(&input)),
                buffer(&context, &floats(&angles)),
                buffer(&context, &floats(&query_weight)),
                buffer(&context, &floats(&key_weight)),
            );
            let pool_bytes = SEATS * BLOCKS * 16 * kv_heads * head * element;
            let filler: Vec<u8> = (0..pool_bytes)
                .map(|at| (at * 31 % 251) as u8 & 0x7e)
                .collect();
            let outputs = |bytes: usize| buffer(&context, &vec![0xcd; bytes]);
            let mut answers = Vec::new();
            for kernel in [Gemma4Kernel::Norm, Gemma4Kernel::HeadNorm] {
                for lone in [false, true] {
                    let (qn, kn, vn) = (
                        outputs(ROWS * heads * head * 4),
                        outputs(ROWS * kv_heads * head * 4),
                        outputs(ROWS * kv_heads * head * 4),
                    );
                    let (keys_pool, values_pool) =
                        (buffer(&context, &filler), buffer(&context, &filler));
                    let place = PoolPlace {
                        keys: keys_pool.va(),
                        values: values_pool.va(),
                        row_bytes: (kv_heads * head * element) as u64,
                        offset: 0,
                        codes,
                    };
                    let k = input_buffer.va() + (heads * head * 4) as u64;
                    let v = k + (kv_heads * head * 4) as u64;
                    let queries = NormArguments::new(
                        qn.va(),
                        input_buffer.va(),
                        Some(query_weight.va()),
                        (ROWS * heads) as u64,
                        head as u64,
                        1e-6,
                    )
                    .and_then(|args| {
                        args.rotating(
                            angle_buffer.va(),
                            POSITIONS as u64,
                            row_table.va(),
                            heads as u64,
                        )
                    })
                    .and_then(|args| args.reading_rows(heads_a_row as u64))
                    .expect("the queries");
                    let keys = NormArguments::new(
                        kn.va(),
                        k,
                        Some(key_weight.va()),
                        (ROWS * kv_heads) as u64,
                        head as u64,
                        1e-6,
                    )
                    .and_then(|args| {
                        args.rotating(
                            angle_buffer.va(),
                            POSITIONS as u64,
                            row_table.va(),
                            kv_heads as u64,
                        )
                    })
                    .and_then(|args| args.pooling(place, false, row_table.va(), kv_heads as u64))
                    .and_then(|args| args.reading_rows(heads_a_row as u64))
                    .expect("the keys");
                    let values_args = NormArguments::new(
                        vn.va(),
                        v,
                        None,
                        (ROWS * kv_heads) as u64,
                        head as u64,
                        1e-6,
                    )
                    .and_then(|args| args.pooling(place, true, row_table.va(), kv_heads as u64))
                    .and_then(|args| args.reading_rows(heads_a_row as u64))
                    .expect("the values");
                    let norms: Vec<NormArguments> = if lone {
                        vec![queries]
                    } else {
                        vec![keys, values_args, queries]
                    };
                    let (chain, workgroups) = if kernel == Gemma4Kernel::HeadNorm {
                        NormArguments::head_chained(&norms)
                            .expect("a chain")
                            .expect("heads the head norm takes")
                    } else {
                        NormArguments::chained(&norms).expect("a chain")
                    };
                    runner.push(kernel, workgroups, &chain).expect("pushed");
                    runner.flush().expect("ran");
                    answers.push([
                        read(&qn, ROWS * heads * head * 4),
                        read(&kn, ROWS * kv_heads * head * 4),
                        read(&vn, ROWS * kv_heads * head * 4),
                        read(&keys_pool, pool_bytes),
                        read(&values_pool, pool_bytes),
                    ]);
                }
            }
            for lone in [0, 1] {
                let (norm, head_norm) = (&answers[lone], &answers[2 + lone]);
                let differing: Vec<(&str, usize)> =
                    ["queries", "keys", "values", "key pool", "value pool"]
                        .into_iter()
                        .zip(norm.iter().zip(head_norm))
                        .map(|(part, (a, b))| {
                            (part, a.iter().zip(b).filter(|(x, y)| x != y).count())
                        })
                        .filter(|(_, count)| *count > 0)
                        .collect();
                let nan_rows = f32::from_le_bytes(
                    head_norm[0][3 * heads * head * 4..][..4]
                        .try_into()
                        .expect("a word"),
                );
                println!(
                    "gemma4_head_norm {name} codes={codes} lone={lone} differing={differing:?} nan_row={nan_rows}"
                );
                assert!(nan_rows.is_nan(), "the NaN row");
                assert!(
                    differing.is_empty(),
                    "{name} codes={codes} lone={lone}: {differing:?}"
                );
            }
            // the norm wrote every row and every pool place it names
            assert!(answers[0][1] != vec![0xcd; ROWS * kv_heads * head * 4]);
        }
    }
}
