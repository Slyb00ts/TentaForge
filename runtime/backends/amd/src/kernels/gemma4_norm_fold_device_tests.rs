// =============================================================================
// File: gemma4_norm_fold_device_tests.rs
// Description: Gemma 4's norm folding a pair's exchanged sum (flag bit 9): the norm reading this card's partial and the peer's received one answers, bit for bit, the norm over the all-reduce's sum of the same operands (this card's own rounded to BF16 and the received widened under the BF16 exchange, both f32 under the exact one), at E2B's, the 12B's and the 31B's widths. Opens /dev/kfd on card 0 and is ignored by the gate.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib gemma4_norm_fold_device -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::whisper_runner::WhisperRunner;
use crate::emitter::gemma4_program::{Gemma4Kernel, NormArguments};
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

/// `value` rounded to BF16, nearest even, as the exchange's `round` does (a NaN the quiet NaN).
fn bf16(value: f32) -> u16 {
    if value.is_nan() {
        return 0x7fc0;
    }
    let bits = value.to_bits();
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// **The folded norm answers the norm over the pair's sum** ([`NormArguments::folding`]): a layer end's norm (added
/// into the state, scaled, the next layer's norm and its tile by the same dispatch) over 64 rows at E2B's 1,536, the
/// 12B's 3,840 (the narrow norm's widest) and the 31B's 5,376 (the wide norm), under the exact and the BF16 exchange:
/// the norm reading `own` and `received` stores, bit for bit, what the norm reading the all-reduce's sum stores, in the
/// state, the second norm's output and the tile. Rows carry an infinity, a row of zeros, huge and subnormal values.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_folded_norm_answers_the_norm_over_the_sum() {
    const ROWS: usize = 64;
    let context = NativeContext::open(crate::discovery::Device::First).expect("card 0");
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    for width in [1536_usize, 3840, 5376] {
        let count = ROWS * width;
        let mut own = values(count, 3 + width as u64, 4.0);
        let peer = values(count, 5 + width as u64, 4.0);
        own[3 * width + 7] = f32::INFINITY;
        own[8 * width..9 * width].fill(0.0);
        own[10 * width..11 * width]
            .iter_mut()
            .for_each(|value| *value *= 1e18);
        own[12 * width..13 * width]
            .iter_mut()
            .enumerate()
            .for_each(|(index, value)| *value = f32::from_bits(0x0000_0100 + index as u32));
        let state = values(count, 9, 2.0);
        let (post, next) = (values(width, 13, 1.5), values(width, 17, 0.75));
        let (post, next, scale) = (
            buffer(&context, &floats(&post)),
            buffer(&context, &floats(&next)),
            buffer(&context, &floats(&[0.625])),
        );
        for exchange_bf16 in [false, true] {
            // the all-reduce's operands and its sum
            let (own_operand, received): (Vec<f32>, Vec<u8>) = if exchange_bf16 {
                (
                    own.iter()
                        .map(|value| f32::from_bits(u32::from(bf16(*value)) << 16))
                        .collect(),
                    peer.iter()
                        .flat_map(|value| bf16(*value).to_le_bytes())
                        .collect(),
                )
            } else {
                (own.clone(), floats(&peer))
            };
            let received_values: Vec<f32> = if exchange_bf16 {
                received
                    .chunks(2)
                    .map(|half| {
                        f32::from_bits(u32::from(u16::from_le_bytes([half[0], half[1]])) << 16)
                    })
                    .collect()
            } else {
                peer.clone()
            };
            let sum: Vec<f32> = own_operand
                .iter()
                .zip(&received_values)
                .map(|(a, b)| a + b)
                .collect();
            let mut answers = Vec::new();
            for fold in [false, true] {
                let (out, normed, tile) = (
                    buffer(&context, &floats(&state)),
                    buffer(&context, &vec![0xcd; count * 4]),
                    buffer(&context, &vec![0xcd; count * 4]),
                );
                let (input, received_buffer) = if fold {
                    (buffer(&context, &floats(&own)), buffer(&context, &received))
                } else {
                    (buffer(&context, &floats(&sum)), buffer(&context, &[0]))
                };
                let mut args = NormArguments::new(
                    out.va(),
                    input.va(),
                    Some(post.va()),
                    ROWS as u64,
                    width as u64,
                    1e-6,
                )
                .and_then(|args| {
                    args.adding()
                        .scaled_by(scale.va())
                        .then_norm(Some(next.va()), normed.va())
                })
                .and_then(|args| args.tiling(tile.va()))
                .expect("the norm");
                if fold {
                    args = args
                        .folding(received_buffer.va(), (exchange_bf16, exchange_bf16))
                        .expect("the fold");
                }
                runner
                    .push(args.kernel(), args.workgroups(), &args.kernarg())
                    .expect("pushed");
                runner.flush().expect("ran");
                answers.push([
                    read(&out, count * 4),
                    read(&normed, count * 4),
                    read(&tile, count * 4),
                ]);
            }
            let differing: Vec<(&str, usize)> = ["state", "normed", "tile"]
                .into_iter()
                .zip(answers[0].iter().zip(&answers[1]))
                .map(|(part, (a, b))| (part, a.iter().zip(b).filter(|(x, y)| x != y).count()))
                .filter(|(_, count)| *count > 0)
                .collect();
            println!("gemma4_norm_fold width={width} bf16={exchange_bf16} differing={differing:?}");
            assert!(
                differing.is_empty(),
                "width {width} bf16={exchange_bf16}: {differing:?}"
            );
            assert!(answers[1][0] != floats(&state), "the norm wrote the state");
        }
    }
}
