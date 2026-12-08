// =============================================================================
// File: gemma4_gelu_device_tests.rs
// Description: Gemma 4's GELU gate on the card, its bits and its price: the digests of what it writes (the binary32 values and the half tile, plain and MXFP4-quantized, whole, a few values, one layer's rows of a wider operand) over values that hold the edge cases, and the cost of a decode step's gate over the 31B's feed-forward (a diagnostic). Opens /dev/kfd on card 0 and is ignored by the gate.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib gemma4_gelu_device -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::fences::Access;
use super::whisper_runner::WhisperRunner;
use crate::emitter::gemma4_program::{GeluArguments, Gemma4Kernel};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;

fn card() -> NativeContext {
    NativeContext::open(crate::discovery::Device::First).expect("card 0")
}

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

/// Values from −12 to 12 of every exponent, a few large, and every value at the edges: ±0, subnormals, ±∞, NaN.
fn values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let edges = [
        0.0,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(0x0040_0000),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        88.0,
        -88.0,
        1e-30,
    ];
    (0..count)
        .map(|index| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            if index % 97 == 13 {
                return edges[(state % edges.len() as u64) as usize];
            }
            let unit = ((state >> 40) as f32 / (1_u64 << 23) as f32) - 1.0;
            unit * 12.0 * f32::from_bits(0x3f80_0000 - (((state >> 8) % 20) << 23) as u32)
        })
        .collect()
}

fn digest(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
    })
}

/// A gate case: its name, its values, the operand's width, a per-layer cut, and whether it writes MXFP4.
type GateCase = (String, usize, usize, Option<(usize, usize)>, bool);

/// **What the gate writes, as digests** (the bits a change of its program must keep): the binary32 values and the
/// tile over 1, 3 and 16 rows of the 31B's feed-forward, plain and MXFP4-quantized; 37 values with no tile; five
/// rows of one layer's 256 values of a wider operand, tiled. The digests are printed, and a run before and after a
/// change of the program compares them.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_gelu_gates_writes_digested_diagnostic() {
    const WIDTH: usize = 21_504;
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let gate = buffer(&context, &floats(&values(16 * WIDTH, 1)));
    let other = buffer(&context, &floats(&values(16 * WIDTH, 2)));
    let mut cases: Vec<GateCase> = Vec::new();
    for rows in [1_usize, 3, 16] {
        for mx in [false, true] {
            cases.push((
                format!("ffn rows={rows} mx={mx}"),
                rows * WIDTH,
                WIDTH,
                None,
                mx,
            ));
        }
    }
    cases.push(("few 37".to_string(), 37, 0, None, false));
    cases.push(("few 257".to_string(), 257, 0, None, false));
    cases.push((
        "per-layer 5x256 of 8960".to_string(),
        5 * 256,
        256,
        Some((256, 8960)),
        false,
    ));
    for (name, count, width, rows_of, mx) in cases {
        let out = buffer(&context, &floats(&vec![f32::NAN; count + 1024]));
        let tile_bytes = (count / width.max(1)).next_multiple_of(16) * width * 2 + 4096;
        let tile = buffer(&context, &vec![0x5a; tile_bytes]);
        let mut args = GeluArguments::new(out.va(), gate.va(), other.va(), count as u64)
            .expect("the arguments");
        if let Some((rows, stride)) = rows_of {
            args = args
                .with_other_rows(rows as u64, stride as u64)
                .expect("the rows");
        }
        if width > 0 {
            args = args.tiling(tile.va(), width as u64).expect("the tile");
        }
        if mx {
            args = args.quantizing_tile().expect("quantized");
        }
        runner
            .push(Gemma4Kernel::GeluGate, args.workgroups(), &args.kernarg())
            .expect("pushed");
        runner.flush().expect("ran");
        let written = out.read_f32(0, count + 1024).expect("read");
        let past = written[count..]
            .iter()
            .filter(|value| !value.is_nan())
            .count();
        let mut tiled = vec![0_u8; tile_bytes];
        tile.read(0, &mut tiled).expect("read");
        println!(
            "gelu_digest {name}: out={:016x} tile={:016x} past_written={past}",
            digest(&floats(&written[..count])),
            digest(&tiled)
        );
        assert_eq!(past, 0, "{name}");
    }
}

/// **A decode step's gate priced** (a diagnostic, never a gate), each dispatch acquiring at agent scope and each stating its
/// ranges (`WhisperRunner::access_next`: every gate after the first then acquires nothing): the best of five rounds of 200 gates over one row of
/// the 31B's feed-forward (and the 12B's, and one workgroup's 256 values: the dispatch's floor), tiled as the step writes its down product's activation, each behind the barrier the
/// runner puts between two dispatches.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_gelu_gate_priced_over_a_decode_step_diagnostic() {
    use std::time::Instant;
    const CALLS: usize = 200;
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    for (width, tiled) in [
        (21_504_usize, true),
        (15_360, true),
        (256, true),
        (21_504, false),
        (256, false),
        (1, false),
    ] {
        let gate = buffer(&context, &floats(&values(width, 1)));
        let other = buffer(&context, &floats(&values(width, 2)));
        let out = buffer(&context, &vec![0; width * 4]);
        let tile = buffer(&context, &vec![0; 16 * width * 2]);
        let args = GeluArguments::new(out.va(), gate.va(), other.va(), width as u64)
            .and_then(|args| {
                if tiled {
                    args.tiling(tile.va(), width as u64)
                } else {
                    Ok(args)
                }
            })
            .expect("the arguments");
        let range = |buffer: &MemoryBuffer| buffer.va()..buffer.va() + buffer.size() as u64;
        let access = Access::new(
            vec![range(&gate), range(&other)],
            vec![range(&out), range(&tile)],
        );
        let mut time = |stated: bool| -> f64 {
            let mut best = f64::MAX;
            for round in 0..6 {
                let start = Instant::now();
                for _ in 0..CALLS {
                    if stated {
                        runner.access_next(access.clone());
                    }
                    runner
                        .push(Gemma4Kernel::GeluGate, args.workgroups(), &args.kernarg())
                        .expect("pushed");
                }
                runner.flush().expect("ran");
                if round > 0 {
                    best = best.min(start.elapsed().as_secs_f64() / CALLS as f64);
                }
            }
            best
        };
        let (acquiring, stated) = (time(false), time(true));
        println!(
            "gelu_price width={width} tiled={tiled} workgroups={} acquiring_us={:.2} stated_us={:.2}",
            args.workgroups(),
            acquiring * 1e6,
            stated * 1e6
        );
    }
}
