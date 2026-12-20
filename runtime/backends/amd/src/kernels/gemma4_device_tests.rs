// =============================================================================
// File: gemma4_device_tests.rs
// Description: Gemma 4's own programs on the card (ADR-0016 amendment of 2026-12-02, slice 5; its products are the dense engine's, held by q4_0_product_device_tests): the norm and the GELU-tanh gate held to the oracle's within a stated tolerance, alone equal to batch; the rotary from the host's angle tables and the Q6_K tables' gather held to the oracle's bits, and the per-layer inputs composed of the programs held to the oracle's within a stated tolerance; the attention over a pool laid out by tenta_pool_runtime::KvRows held to an f64 reference within a stated tolerance, alone equal to batch, a NaN or an infinity in a key or a query answering a NaN head. Opens /dev/kfd (card 0, the attention on card 1) and is ignored by the gate.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib gemma4_device -- --ignored --nocapture --test-threads=1
// =============================================================================

use super::gemma4::dense_entry;
use super::product::{Product, batch_width, matrix_product};
use super::program::{Dispatch, Program};
use super::qwen::{half_arguments, sliced_workgroups};
use super::resident::{Kind, Plane, kernel_block_bytes};
use super::whisper_runner::WhisperRunner;
use crate::emitter::gemma4_program::{
    GEMMA4_TARGET, GatherArguments, GeluArguments, Gemma4Kernel, InterleaveArguments,
    NormArguments, PoolPlace, ScaleAddArguments, SoftCapArguments, TiledAttentionRecord,
    gemma4_row_entry, gemma4_walk_rule, tiled_attention_workgroups,
};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use tenta_backend_cpu::gemma4_oracle;
use tenta_core_types::{AttentionWidths, KvLayout, ModelShape};
use tenta_pool_runtime::{KvRows, RowPlace};

/// A product checked: its name, encoding, plane, outputs, columns and result stride.
/// A norm checked: its name, weight, width, segments a token and whether it adds into the stream.
type NormCase<'a> = (&'a str, Option<Vec<f32>>, usize, usize, bool);

/// The E2B file under the test-models directory.
const MODEL: &str = "bench/gemma-4-E2B_q4_0-it.gguf";

/// **The tensors of the E2B file**: each name's bytes, read by the workspace's GGUF reader.
struct File {
    bytes: Vec<u8>,
    tensors: Vec<(String, u64, u64)>,
}

impl File {
    fn open() -> Self {
        Self::open_model(MODEL)
    }

    /// The file `model` under the test-models directory.
    fn open_model(model: &str) -> Self {
        use tenta_model_formats::{
            GgufDocument, GgufLimits, GgufReadConstruction, GgufReadInput, GgufReadOutcome,
        };
        let path = tenta_test_models::path(model);
        let mut read = GgufReadConstruction::<std::io::Empty>::holding(
            GgufReadInput::Path {
                path: path.to_owned().into(),
            },
            GgufLimits::default(),
        );
        GgufDocument::read(&mut read, None).expect("read");
        let GgufReadOutcome::Ready(ready) = read.into_ready() else {
            panic!("not read");
        };
        let document = ready.document();
        let tensors = document
            .tensors()
            .iter()
            .map(|tensor| {
                (
                    tensor.name.clone(),
                    document.data_offset() + tensor.relative_offset,
                    tensor.byte_len,
                )
            })
            .collect();
        Self {
            bytes: std::fs::read(path).expect("the file"),
            tensors,
        }
    }

    fn tensor(&self, name: &str) -> &[u8] {
        let (_, offset, length) = self
            .tensors
            .iter()
            .find(|(held, _, _)| held == name)
            .unwrap_or_else(|| panic!("{name}"));
        &self.bytes[*offset as usize..(*offset + *length) as usize]
    }
}

/// Values a hidden row of the model can hold: most small, a few large, signs mixed, one block of zeros and one of
/// subnormal magnitudes a row.
fn activations(tokens: usize, k: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut values = Vec::with_capacity(tokens * k);
    for _ in 0..tokens * k {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let unit = ((state >> 40) as f32 / (1_u64 << 23) as f32) - 1.0;
        let large = (state & 0xff) == 7;
        values.push(if large { unit * 40.0 } else { unit * 0.8 });
    }
    for row in values.chunks_exact_mut(k) {
        row[32..64].fill(0.0);
        for (index, value) in row[160..192].iter_mut().enumerate() {
            *value = f32::from_bits(0x0000_1000 + index as u32)
                * if index % 2 == 0 { 1.0 } else { -1.0 };
        }
        row[170] = 0.0;
    }
    values
}

fn card() -> NativeContext {
    NativeContext::open(crate::discovery::Device::First).expect("card 0")
}

/// **The attention tests' card: card 1**, beside the products' and the norms' on card 0.
fn attention_card() -> NativeContext {
    NativeContext::open(crate::discovery::Device::Second).expect("card 1")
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

/// **`out = plane · values` on the card** through the engine's road: the dense engine's half-precision tile and its
/// product of the plane's kind over the pass's width, `tokens` rows of `o` read back.
#[allow(clippy::too_many_arguments)]
fn product(
    context: &NativeContext,
    runner: &mut WhisperRunner<Gemma4Kernel>,
    kind: Kind,
    plane: &MemoryBuffer,
    values: &[f32],
    tokens: usize,
    o: usize,
    k: usize,
) -> Vec<f32> {
    let width = batch_width(tokens);
    let mut padded = values.to_vec();
    padded.resize(width * k, f32::NAN);
    let on_card = buffer(context, &floats(&padded));
    let tile = buffer(context, &vec![0; width * k * 2]);
    let out = buffer(context, &floats(&vec![f32::NAN; width * o]));
    for dispatch in [
        Dispatch {
            program: Program::PrefillHalf,
            workgroups: sliced_workgroups(k, width),
            barrier: true,
            arguments: half_arguments(tile.va(), on_card.va(), k),
        },
        matrix_product(Product {
            plane: Plane::row_major(0, o, k, kind, kernel_block_bytes(kind)),
            weights: plane.va(),
            scales: 0,
            output: out.va(),
            activation: tile.va(),
            tokens: width,
            residual: 0,
            accumulate: false,
            narrow_long: false,
        })
        .expect("a whole tile"),
    ] {
        let (kernel, block) = dense_entry(&dispatch).expect("an entry of the runner");
        runner
            .push(kernel, dispatch.workgroups, &block)
            .expect("pushed");
    }
    runner.flush().expect("ran");
    out.read_f32(0, tokens * o).expect("read")
}

/// The largest difference of `got` from `want` over the largest magnitude of `want`.
fn relative(got: &[f32], want: &[f32]) -> f64 {
    let largest = want.iter().fold(0.0_f64, |m, v| m.max(f64::from(v.abs())));
    got.iter()
        .zip(want)
        .map(|(got, want)| (f64::from(*got) - f64::from(*want)).abs())
        .fold(0.0, f64::max)
        / largest.max(f64::MIN_POSITIVE)
}

/// **The norm answers the oracle's norm within 2^-19 of a segment's largest value**, over the file's own weights at
/// every width the model norms (a head of 256 and of 512 weighted, a value head of 256 unweighted, E2B's hidden row of
/// 1,536 and E4B's of 2,560, the widest) and through the residual form (`h += norm(x) · w`, then `h *= layer_output_scale`); a segment answers the
/// same bits alone and among the others.
///
/// **Mutation caught.** ε read as 2^-6 moves every value by a few percent.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_norm_answers_the_oracle_within_its_tolerance() {
    const TOLERANCE: f64 = 1.0 / (1 << 19) as f64;
    let file = File::open();
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let weight = |name: &str| -> Vec<f32> {
        file.tensor(name)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect()
    };
    let epsilon = 1e-6_f32;
    let scale = weight("blk.7.layer_output_scale.weight");
    let cases: Vec<NormCase<'_>> = vec![
        (
            "blk.0.attn_q_norm (8 heads of 256)",
            Some(weight("blk.0.attn_q_norm.weight")),
            256,
            8,
            false,
        ),
        (
            "blk.4.attn_k_norm (a head of 512)",
            Some(weight("blk.4.attn_k_norm.weight")),
            512,
            1,
            false,
        ),
        ("the value norm (unweighted 256)", None, 256, 1, false),
        (
            "blk.7.post_norm, added and scaled (1536)",
            Some(weight("blk.7.post_norm.weight")),
            1536,
            1,
            true,
        ),
        // E4B's hidden row: ten values a lane, the weights above the program's other registers
        (
            "a row of 2,560, added and scaled (E4B's hidden)",
            Some(activations(1, 2560, 31)),
            2560,
            1,
            true,
        ),
        ("an unweighted row of 2,560", None, 2560, 1, false),
        // the 31B's hidden row: twenty-one values a lane, the widest the program takes
        (
            "a row of 5,376, added and scaled (the 31B's hidden)",
            Some(activations(1, 5376, 37)),
            5376,
            1,
            true,
        ),
        ("an unweighted row of 5,376", None, 5376, 1, false),
    ];
    let tokens = 7;
    for (name, w, width, heads, residual) in cases {
        let segments = tokens * heads;
        let x = activations(segments, width, (width * heads) as u64);
        let h = activations(segments, width, 99);
        let ones = vec![1.0_f32; width];
        let wb = w.as_ref().map(|w| buffer(&context, &floats(w)));
        let sb = buffer(&context, &floats(&scale));
        let xb = buffer(&context, &floats(&x));
        let run =
            |runner: &mut WhisperRunner<Gemma4Kernel>, from: usize, count: usize| -> Vec<f32> {
                let first = if residual {
                    h[from * width..(from + count) * width].to_vec()
                } else {
                    vec![f32::NAN; count * width]
                };
                let out = buffer(&context, &floats(&first));
                let mut args = NormArguments::new(
                    out.va(),
                    xb.va() + (from * width * 4) as u64,
                    wb.as_ref().map(MemoryBuffer::va),
                    count as u64,
                    width as u64,
                    epsilon,
                )
                .expect("the arguments");
                if residual {
                    args = args.adding().scaled_by(sb.va());
                }
                runner
                    .push(args.kernel(), args.workgroups(), &args.kernarg())
                    .expect("pushed");
                runner.flush().expect("ran");
                out.read_f32(0, count * width).expect("read")
            };
        let batch = run(&mut runner, 0, segments);
        let mut want = Vec::with_capacity(segments * width);
        for (segment, row) in x.chunks_exact(width).enumerate() {
            let normed = gemma4_oracle::rms_norm(row, w.as_deref().unwrap_or(&ones), epsilon)
                .expect("the oracle");
            if residual {
                want.extend(
                    normed
                        .iter()
                        .zip(&h[segment * width..(segment + 1) * width])
                        .map(|(n, h)| (h + n) * scale[0]),
                );
            } else {
                want.extend(normed);
            }
        }
        let mut alone_against_batch = 0;
        let mut worst = 0.0_f64;
        for segment in 0..segments {
            let at = segment * width..(segment + 1) * width;
            let alone = run(&mut runner, segment, 1);
            alone_against_batch += alone
                .iter()
                .zip(&batch[at.clone()])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            worst = worst.max(relative(&batch[at.clone()], &want[at]));
        }
        println!(
            "gemma4_norm {name} segments={segments} width={width} worst_relative={worst:.3e} \
             alone_against_batch={alone_against_batch}"
        );
        assert!(worst <= TOLERANCE, "{name}: {worst:e}");
        assert_eq!(alone_against_batch, 0, "{name}");
    }
}

/// **The wide norm answers the norm's bits at every width both take**: segments of 256, 1,536, 2,560 and 3,840 values,
/// written alone, added and scaled, normed a second time and tiled, through the norm's program and the wide one on the
/// same arguments. The wide program holds a lane's values and the added output in other registers and nothing else.
///
/// **Mutation caught.** A wide lane's value or added output read from the narrow program's register moves the bits.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_wide_norm_answers_the_norms_bits_at_every_width_both_take() {
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let segments = 19;
    for width in [256_usize, 1536, 2560, 3840] {
        let x = activations(segments, width, width as u64);
        let h = activations(segments, width, 7);
        let (w, w2) = (activations(1, width, 11), activations(1, width, 13));
        let (xb, wb, w2b) = (
            buffer(&context, &floats(&x)),
            buffer(&context, &floats(&w)),
            buffer(&context, &floats(&w2)),
        );
        let sb = buffer(&context, &floats(&[0.75]));
        for case in 0..3 {
            let mut answers = Vec::new();
            for kernel in [Gemma4Kernel::Norm, Gemma4Kernel::NormWide] {
                let out = buffer(&context, &floats(&h));
                let second = buffer(&context, &floats(&vec![0.0; segments * width]));
                let tile = buffer(
                    &context,
                    &vec![0_u8; segments.next_multiple_of(16) * width * 2],
                );
                let mut args = NormArguments::new(
                    out.va(),
                    xb.va(),
                    Some(wb.va()),
                    segments as u64,
                    width as u64,
                    1e-6,
                )
                .expect("the arguments");
                if case >= 1 {
                    args = args.adding().scaled_by(sb.va());
                }
                if case == 2 {
                    args = args
                        .then_norm(Some(w2b.va()), second.va())
                        .and_then(|args| args.tiling(tile.va()))
                        .expect("the second norm and the tile");
                }
                runner
                    .push(kernel, args.workgroups(), &args.kernarg())
                    .expect("pushed");
                runner.flush().expect("ran");
                let bits =
                    |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<_>>();
                answers.push((
                    bits(out.read_f32(0, segments * width).expect("read")),
                    bits(second.read_f32(0, segments * width).expect("read")),
                    {
                        let mut bytes = vec![0_u8; segments.next_multiple_of(16) * width * 2];
                        tile.read(0, &mut bytes).expect("read");
                        bytes
                    },
                ));
            }
            assert!(
                answers[0] == answers[1],
                "width {width} case {case}: the wide norm's bits differ"
            );
        }
    }
}

/// **The GELU-tanh gate answers the oracle's within 2^-20 of each value's own magnitude** (or `2^-20` absolute below
/// one), over gates from −12 to 12 and the activations' own spread; a value's bits are the same in any count, and an
/// other operand read one layer's rows at a time inside wider rows answers the bits of the same values read whole.
///
/// **Mutation caught.** `√(2/π)` rounded to 0.8 moves values by about 10^-2; the other operand's row index left
/// unmultiplied by the stride reads the wrong rows.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_gelu_gate_answers_the_oracle_within_its_tolerance() {
    const TOLERANCE: f64 = 1.0 / (1 << 20) as f64;
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let count = 1 << 16;
    let gate: Vec<f32> = (0..count)
        .map(|i| (i as f32 - (count / 2) as f32) * (24.0 / count as f32))
        .chain(activations(1, 4096, 5))
        .collect();
    let other = activations(1, gate.len().next_multiple_of(256), 6)[..gate.len()].to_vec();
    let (gb, ob) = (
        buffer(&context, &floats(&gate)),
        buffer(&context, &floats(&other)),
    );
    let run = |runner: &mut WhisperRunner<Gemma4Kernel>, n: usize| -> Vec<f32> {
        let out = buffer(&context, &floats(&vec![f32::NAN; n]));
        let args = GeluArguments::new(out.va(), gb.va(), ob.va(), n as u64).expect("the arguments");
        runner
            .push(Gemma4Kernel::GeluGate, args.workgroups(), &args.kernarg())
            .expect("pushed");
        runner.flush().expect("ran");
        out.read_f32(0, n).expect("read")
    };
    let got = run(&mut runner, gate.len());
    let few = run(&mut runner, 37);
    let mut worst = 0.0_f64;
    for ((g, o), got) in gate.iter().zip(&other).zip(&got) {
        let want = f64::from(gemma4_oracle::gelu_tanh(*g) * *o);
        let error = (f64::from(*got) - want).abs() / want.abs().max(1.0);
        worst = worst.max(error);
    }
    let differing = few
        .iter()
        .zip(&got)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    // one layer's rows of a wider operand (the per-layer input): five rows of 256 at layer 3 of rows of 8,960 answer
    // the bits of the same values read whole
    let (rows, width, stride, layer) = (5_usize, 256_usize, 8960_usize, 3_usize);
    let wide = activations(rows, stride, 7);
    let picked: Vec<f32> = (0..rows)
        .flat_map(|row| wide[row * stride + layer * width..][..width].to_vec())
        .collect();
    let (wb, pb) = (
        buffer(&context, &floats(&wide)),
        buffer(&context, &floats(&picked)),
    );
    let gated = |runner: &mut WhisperRunner<Gemma4Kernel>, other: u64, strided: bool| -> Vec<f32> {
        let n = rows * width;
        let out = buffer(&context, &floats(&vec![f32::NAN; n]));
        let mut args =
            GeluArguments::new(out.va(), gb.va(), other, n as u64).expect("the arguments");
        if strided {
            args = args
                .with_other_rows(width as u64, stride as u64)
                .expect("the rows");
        }
        runner
            .push(Gemma4Kernel::GeluGate, args.workgroups(), &args.kernarg())
            .expect("pushed");
        runner.flush().expect("ran");
        out.read_f32(0, n).expect("read")
    };
    let whole = gated(&mut runner, pb.va(), false);
    let strided = gated(&mut runner, wb.va() + (layer * width * 4) as u64, true);
    let strided_differing = whole
        .iter()
        .zip(&strided)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!(
        "gemma4_gelu_gate values={} worst={worst:.3e} few_against_all={differing} strided_against_whole={strided_differing}",
        gate.len()
    );
    assert!(worst <= TOLERANCE, "{worst:e}");
    assert_eq!((differing, strided_differing), (0, 0));
}

/// Runs one program over `workgroups` and waits for it.
fn run(
    runner: &mut WhisperRunner<Gemma4Kernel>,
    kernel: Gemma4Kernel,
    workgroups: u32,
    args: &[u8],
) {
    runner.push(kernel, workgroups, args).expect("pushed");
    runner.flush().expect("ran");
}

/// **The norm of `values` (segments of `2·half`, `heads` a row) on the card**, each row turned by the angle row its
/// row table entry names in the resident table `table` (a row of `2·half` values a position, `rows_in_table` of them):
/// row `r`'s entry gives position `positions[r]`. Read back with the same norm without the rotary.
fn rotary_on_card(
    context: &NativeContext,
    runner: &mut WhisperRunner<Gemma4Kernel>,
    values: &[f32],
    table: &[f32],
    positions: &[u32],
    heads: usize,
    half: usize,
) -> (Vec<f32>, Vec<f32>) {
    let segments = values.len() / (2 * half);
    let data = buffer(context, &floats(values));
    let angles = buffer(context, &floats(table));
    let entries: Vec<u8> = positions
        .iter()
        .flat_map(|position| gemma4_row_entry(0, *position))
        .collect();
    let row_table = buffer(context, &entries);
    let mut read = |rotating: bool| {
        let out = buffer(context, &floats(&vec![f32::NAN; values.len()]));
        let mut args = NormArguments::new(
            out.va(),
            data.va(),
            None,
            segments as u64,
            (2 * half) as u64,
            1e-6,
        )
        .expect("the arguments");
        if rotating {
            args = args
                .rotating(
                    angles.va(),
                    (table.len() / (2 * half)) as u64,
                    row_table.va(),
                    heads as u64,
                )
                .expect("the rotary");
        }
        run(
            runner,
            Gemma4Kernel::Norm,
            args.workgroups(),
            &args.kernarg(),
        );
        out.read_f32(0, values.len()).expect("read")
    };
    (read(true), read(false))
}

/// **The head norm's rotary answers the CPU oracle's bits from the resident angle table over the norm's own bits**,
/// alone and in a batch: a sliding layer's eight query heads of 256 (every pair turning at base 10^4, the pair's
/// halves in two waves) and its one key head, and a full layer's eight query heads of 512 at base 10^6 with the file's
/// `rope_freqs` factors (the pair's halves in one lane), at positions from 0 to past 100,000. The table holds the
/// positions' rows in another order than the rows (row `r`'s angles at table row `9 − r`, table row 0 NaN), so a
/// row reads the angle row its row table entry names, never its own index. The want is the norm without its rotary,
/// turned by `rotate_halves`.
///
/// **Mutations caught.** `b' = b·c − a·s` moves half of every head; the angle row taken by the row's index moves every
/// row.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_head_norms_rotary_answers_the_cpu_bits_alone_and_in_a_batch() {
    use tenta_schedule::rotary::{divided_frequencies, half_frequencies, rotary_angles};
    let file = File::open();
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let factors: Vec<f32> = file
        .tensor("rope_freqs.weight")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect();
    let positions = [0_usize, 1, 2, 7, 511, 512, 4_095, 32_768, 100_003];
    let rows = positions.len();
    // row r's angles at table row rows - r; table row 0 is NaN, a row no entry names
    let entries: Vec<u32> = (0..rows).map(|row| (rows - row) as u32).collect();
    for (name, frequencies, heads) in [
        ("sliding queries", half_frequencies(256, 10_000.0), 8),
        ("sliding key", half_frequencies(256, 10_000.0), 1),
        (
            "full queries",
            divided_frequencies(512, 1_000_000.0, &factors),
            8,
        ),
    ] {
        let half = frequencies.len();
        let width = heads * 2 * half;
        let values = activations(rows, width, width as u64);
        let mut angles = vec![0.0_f32; rows * 2 * half];
        for (position, row) in positions.iter().zip(angles.chunks_exact_mut(2 * half)) {
            rotary_angles(&frequencies, *position, row);
        }
        let mut table = vec![f32::NAN; (rows + 1) * 2 * half];
        for (row, entry) in entries.iter().enumerate() {
            let at = *entry as usize * 2 * half;
            table[at..at + 2 * half].copy_from_slice(&angles[row * 2 * half..(row + 1) * 2 * half]);
        }
        let (batch, mut want) = rotary_on_card(
            &context,
            &mut runner,
            &values,
            &table,
            &entries,
            heads,
            half,
        );
        for (row, angles) in want
            .chunks_exact_mut(width)
            .zip(angles.chunks_exact(2 * half))
        {
            gemma4_oracle::rotate_halves(row, angles);
        }
        let mut alone_against_batch = 0;
        for row in 0..rows {
            let (alone, _) = rotary_on_card(
                &context,
                &mut runner,
                &values[row * width..(row + 1) * width],
                &table,
                &entries[row..=row],
                heads,
                half,
            );
            alone_against_batch += alone
                .iter()
                .zip(&batch[row * width..(row + 1) * width])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
        }
        let differing = batch
            .iter()
            .zip(&want)
            .filter(|(got, want)| got.to_bits() != want.to_bits())
            .count();
        println!(
            "gemma4_norm_rotary {name} heads={heads} half={half} rows={rows} differing={differing} \
             alone_against_batch={alone_against_batch}"
        );
        assert_eq!((differing, alone_against_batch), (0, 0), "{name}");
    }
}

/// The rows of a `Q6_K` table on the card gathered by `tokens`, each value times `scale`.
fn gather_on_card(
    context: &NativeContext,
    runner: &mut WhisperRunner<Gemma4Kernel>,
    table: &MemoryBuffer,
    rows: usize,
    columns: usize,
    tokens: &[u32],
    scale: f32,
) -> Vec<f32> {
    gather_read_from(context, runner, table, rows, columns, tokens, tokens, scale)
}

/// The gather over the tokens the host holds (`held`, which its arguments admit) with `on_card` written to the card in
/// their place: the program's own bound, past the host's.
#[allow(clippy::too_many_arguments)]
fn gather_read_from(
    context: &NativeContext,
    runner: &mut WhisperRunner<Gemma4Kernel>,
    table: &MemoryBuffer,
    rows: usize,
    columns: usize,
    held: &[u32],
    on_card: &[u32],
    scale: f32,
) -> Vec<f32> {
    let tokens = held;
    let ids: Vec<u8> = on_card
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect();
    let ids = buffer(context, &ids);
    let out = buffer(context, &floats(&vec![f32::NAN; tokens.len() * columns]));
    let args = GatherArguments::new(
        out.va(),
        table.va(),
        ids.va(),
        tokens,
        rows as u64,
        columns as u64,
        scale,
    )
    .expect("the arguments");
    run(
        runner,
        Gemma4Kernel::Gather,
        args.workgroups(),
        &args.kernarg(),
    );
    out.read_f32(0, tokens.len() * columns).expect("read")
}

/// The rows of a `Q6_K` table laid out interleaved on the card (`resident::interleaved`) gathered by `tokens`, each value
/// times `scale`: the gather of the tied head's table as the engine lays it out.
fn gather_interleaved(
    context: &NativeContext,
    runner: &mut WhisperRunner<Gemma4Kernel>,
    row_major: &[u8],
    rows: usize,
    columns: usize,
    tokens: &[u32],
    scale: f32,
) -> Vec<f32> {
    use super::resident::interleaved;
    const STEP: usize = 210;
    let steps = columns / 256;
    let mut laid = vec![0_u8; row_major.len()];
    for row in 0..rows {
        for step in 0..steps {
            let from = (row * steps + step) * STEP;
            let to = interleaved(row, step, steps, STEP);
            laid[to..to + STEP].copy_from_slice(&row_major[from..from + STEP]);
        }
    }
    let table = buffer(context, &laid);
    let ids: Vec<u8> = tokens
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect();
    let ids = buffer(context, &ids);
    let out = buffer(context, &floats(&vec![f32::NAN; tokens.len() * columns]));
    let args = GatherArguments::new(
        out.va(),
        table.va(),
        ids.va(),
        tokens,
        rows as u64,
        columns as u64,
        scale,
    )
    .and_then(GatherArguments::interleaved)
    .expect("the arguments");
    run(
        runner,
        Gemma4Kernel::Gather,
        args.workgroups(),
        &args.kernarg(),
    );
    out.read_f32(0, tokens.len() * columns).expect("read")
}

/// The E2B file's figures the per-layer input reads.
const HIDDEN: usize = 1536;
const PER_LAYER: usize = 256;
const LAYERS: usize = 35;
/// Value `(t, c)`'s half in `PrefillHalf`'s lane-major tile of rows `width` wide: sixteen tokens a group, a 128-column
/// step 4,096 bytes, sixteen bytes a lane of eight neighbours stored `0, 2, 1, 3, 4, 6, 5, 7`.
fn tile_half(tile: &[u8], t: usize, c: usize, width: usize) -> u16 {
    let slot = [0, 2, 1, 3, 4, 6, 5, 7][c % 8];
    let at = (t / 16) * width * 32
        + (t % 16) * 16
        + (c / 128) * 4096
        + ((c % 128) / 16) * 512
        + ((c % 16) / 8) * 256
        + slot * 2;
    u16::from_le_bytes([tile[at], tile[at + 1]])
}

/// The halves of `rows` rows of `width` in a tile, row by row.
fn tile_rows(buffer: &MemoryBuffer, rows: usize, width: usize) -> Vec<u16> {
    let mut tile = vec![0_u8; rows.next_multiple_of(16) * width * 2];
    buffer.read(0, &mut tile).expect("read");
    (0..rows)
        .flat_map(|t| (0..width).map(move |c| (t, c)))
        .map(|(t, c)| tile_half(&tile, t, c, width))
        .collect()
}

/// **The norm's and the GELU gate's tiles answer `PrefillHalf`'s bits of what they store, and the norm's second norm a
/// norm of its stored rows** (lever 2 of the Gemma 4 prefill): 37 rows (a partial group of sixteen) of the hidden
/// width through the sandwich's `h += norm(o) · w`, then `x' = norm(h) · w'` with its tile in the same dispatch,
/// against the two norms and `PrefillHalf` apart; and the gate over rows of 6,144 and over one layer's rows of 256 of a
/// wider per-layer input, against the gate and `PrefillHalf` apart. The reference tile is read through
/// [`tile_half`], which is first held to `f32_to_fp16` of the reference's own values.
///
/// **And a layer's end chained into the next layer's attention norm** (the review of `5b5e57fd3`): the add, the
/// layer's output scale, the second norm of the stored, scaled rows and its tile in one dispatch answer the scaled norm,
/// the norm and `PrefillHalf` apart.
///
/// **Mutation caught.** A tile lane storing its eight values `0, 1, 2, …` moves half of every row's halves; a
/// second norm that adds into its output moves every value of `x'`; a second norm that reads the sum before its
/// scale moves every value of the chained `x`.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_fused_tiles_and_second_norm_answer_the_separate_programs_bits() {
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    // E2B's width, and E4B's 2,560: past 2,048 the tile is written by a second pass of the lanes
    for hidden in [1536_usize, 2560] {
        fused_tiles_at(&context, &mut runner, hidden);
    }
}

/// [`the_fused_tiles_and_second_norm_answer_the_separate_programs_bits`] at a hidden width of `hidden`.
fn fused_tiles_at(
    context: &NativeContext,
    runner: &mut WhisperRunner<Gemma4Kernel>,
    hidden: usize,
) {
    let rows = 37_usize;
    let width = batch_width(rows);
    let pass = |runner: &mut WhisperRunner<Gemma4Kernel>,
                kernel: Gemma4Kernel,
                workgroups,
                block: &[u8]| {
        runner.push(kernel, workgroups, block).expect("pushed");
    };
    let half_tile = |runner: &mut WhisperRunner<Gemma4Kernel>, tile: u64, values: u64, k: usize| {
        let dispatch = Dispatch {
            program: Program::PrefillHalf,
            workgroups: sliced_workgroups(k, width),
            barrier: true,
            arguments: half_arguments(tile, values, k),
        };
        let (kernel, block) = dense_entry(&dispatch).expect("an entry of the runner");
        runner
            .push(kernel, dispatch.workgroups, &block)
            .expect("pushed");
    };
    // the norms
    let (o, h) = (activations(rows, hidden, 21), activations(rows, hidden, 22));
    let (w, w2) = (activations(1, hidden, 23), activations(1, hidden, 24));
    let padded = |values: &[f32], k: usize| {
        let mut padded = values.to_vec();
        padded.resize(width * k, f32::NAN);
        floats(&padded)
    };
    let (ob, wb, w2b) = (
        buffer(context, &floats(&o)),
        buffer(context, &floats(&w)),
        buffer(context, &floats(&w2)),
    );
    let (h_fused, h_apart) = (
        buffer(context, &padded(&h, hidden)),
        buffer(context, &padded(&h, hidden)),
    );
    let (x_fused, x_apart) = (
        buffer(context, &padded(&[], hidden)),
        buffer(context, &padded(&[], hidden)),
    );
    let (tile_fused, tile_apart) = (
        buffer(context, &vec![0; width * 6144 * 2]),
        buffer(context, &vec![0; width * 6144 * 2]),
    );
    let norm = |out: u64, x: u64, weight: u64| {
        NormArguments::new(out, x, Some(weight), rows as u64, hidden as u64, 1e-6)
            .expect("the arguments")
    };
    let fused = norm(h_fused.va(), ob.va(), wb.va())
        .adding()
        .then_norm(Some(w2b.va()), x_fused.va())
        .expect("the second norm")
        .tiling(tile_fused.va())
        .expect("the tile");
    pass(
        runner,
        Gemma4Kernel::Norm,
        fused.workgroups(),
        &fused.kernarg(),
    );
    let first = norm(h_apart.va(), ob.va(), wb.va()).adding();
    pass(
        runner,
        Gemma4Kernel::Norm,
        first.workgroups(),
        &first.kernarg(),
    );
    let second = norm(x_apart.va(), h_apart.va(), w2b.va());
    pass(
        runner,
        Gemma4Kernel::Norm,
        second.workgroups(),
        &second.kernarg(),
    );
    half_tile(runner, tile_apart.va(), x_apart.va(), hidden);
    runner.flush().expect("ran");
    let bits = |buffer: &MemoryBuffer, n: usize| -> Vec<u32> {
        buffer
            .read_f32(0, n)
            .expect("read")
            .iter()
            .map(|v| v.to_bits())
            .collect()
    };
    let x_reference = x_apart.read_f32(0, rows * hidden).expect("read");
    let apart = tile_rows(&tile_apart, rows, hidden);
    let layout_off = apart
        .iter()
        .zip(&x_reference)
        .filter(|(half, value)| **half != tenta_quant::encode::f32_to_fp16(**value))
        .count();
    let differing = |a: &[u32], b: &[u32]| a.iter().zip(b).filter(|(a, b)| a != b).count();
    let norm_differing = (
        differing(
            &bits(&h_fused, rows * hidden),
            &bits(&h_apart, rows * hidden),
        ),
        differing(
            &bits(&x_fused, rows * hidden),
            &bits(&x_apart, rows * hidden),
        ),
        tile_rows(&tile_fused, rows, hidden)
            .iter()
            .zip(&apart)
            .filter(|(a, b)| a != b)
            .count(),
    );
    // **a layer's end chained into the next layer's attention norm**: `h = (h + norm(o) · w) · scale`, then
    // `x = norm(h) · w'` and its tile, in one dispatch against the scaled norm, the norm and `PrefillHalf` apart
    let scale = activations(1, hidden, 25);
    let sb = buffer(context, &floats(&scale));
    let (h2_fused, h2_apart) = (
        buffer(context, &padded(&h, hidden)),
        buffer(context, &padded(&h, hidden)),
    );
    let (x2_fused, x2_apart) = (
        buffer(context, &padded(&[], hidden)),
        buffer(context, &padded(&[], hidden)),
    );
    let (tile2_fused, tile2_apart) = (
        buffer(context, &vec![0; width * hidden * 2]),
        buffer(context, &vec![0; width * hidden * 2]),
    );
    let chained = norm(h2_fused.va(), ob.va(), wb.va())
        .adding()
        .scaled_by(sb.va())
        .then_norm(Some(w2b.va()), x2_fused.va())
        .expect("the second norm")
        .tiling(tile2_fused.va())
        .expect("the tile");
    pass(
        runner,
        Gemma4Kernel::Norm,
        chained.workgroups(),
        &chained.kernarg(),
    );
    let ending = norm(h2_apart.va(), ob.va(), wb.va())
        .adding()
        .scaled_by(sb.va());
    pass(
        runner,
        Gemma4Kernel::Norm,
        ending.workgroups(),
        &ending.kernarg(),
    );
    let next = norm(x2_apart.va(), h2_apart.va(), w2b.va());
    pass(
        runner,
        Gemma4Kernel::Norm,
        next.workgroups(),
        &next.kernarg(),
    );
    half_tile(runner, tile2_apart.va(), x2_apart.va(), hidden);
    runner.flush().expect("ran");
    let chain_differing = (
        differing(
            &bits(&h2_fused, rows * hidden),
            &bits(&h2_apart, rows * hidden),
        ),
        differing(
            &bits(&x2_fused, rows * hidden),
            &bits(&x2_apart, rows * hidden),
        ),
        tile_rows(&tile2_fused, rows, hidden)
            .iter()
            .zip(&tile_rows(&tile2_apart, rows, hidden))
            .filter(|(a, b)| a != b)
            .count(),
    );
    // the gates: rows of 6,144 read whole, and one layer's rows of 256 of a per-layer input 8,960 wide
    let mut gate_differing = Vec::new();
    for (k, stride) in [(6144_usize, None), (256, Some(8960_usize))] {
        let gate = activations(rows, k, 31);
        let other = activations(rows, stride.unwrap_or(k), 32);
        let (gb, otherb) = (
            buffer(context, &floats(&gate)),
            buffer(context, &floats(&other)),
        );
        let (out_fused, out_apart) = (
            buffer(context, &padded(&[], k)),
            buffer(context, &padded(&[], k)),
        );
        let gelu = |out: u64| {
            let args = GeluArguments::new(
                out,
                gb.va(),
                otherb.va() + 3 * 256 * 4 * u64::from(stride.is_some()),
                (rows * k) as u64,
            )
            .expect("the arguments");
            match stride {
                Some(stride) => args
                    .with_other_rows(k as u64, stride as u64)
                    .expect("the rows"),
                None => args,
            }
        };
        let fused = gelu(out_fused.va())
            .tiling(tile_fused.va(), k as u64)
            .expect("the tile");
        pass(
            runner,
            Gemma4Kernel::GeluGate,
            fused.workgroups(),
            &fused.kernarg(),
        );
        let apart = gelu(out_apart.va());
        pass(
            runner,
            Gemma4Kernel::GeluGate,
            apart.workgroups(),
            &apart.kernarg(),
        );
        half_tile(runner, tile_apart.va(), out_apart.va(), k);
        runner.flush().expect("ran");
        gate_differing.push((
            differing(&bits(&out_fused, rows * k), &bits(&out_apart, rows * k)),
            tile_rows(&tile_fused, rows, k)
                .iter()
                .zip(&tile_rows(&tile_apart, rows, k))
                .filter(|(a, b)| a != b)
                .count(),
        ));
    }
    println!(
        "gemma4_fused_tiles hidden={hidden} rows={rows} layout_off={layout_off} norm(h,x,tile)={norm_differing:?} \
         chain(h,x,tile)={chain_differing:?} gates(out,tile)={gate_differing:?}"
    );
    assert_eq!(chain_differing, (0, 0, 0), "the chained layer end");
    assert_eq!(layout_off, 0, "the reference tile's layout");
    assert_eq!(norm_differing, (0, 0, 0));
    assert_eq!(gate_differing, vec![(0, 0), (0, 0)]);
}

/// **The norm's and the GELU gate's MXFP4 tiles answer `MxQuantizeHalf` over their plain tiles, bit for bit** (the
/// W4A4 activation folded into the tile's writer, so a decode step of Quark's MXFP4 release runs three dispatches a layer
/// fewer): at the 31B's widths (the wide norm's 5,376, the gate's 21,504) and the norm program's 2,560, one row and 37
/// (a partial group of sixteen), the norm alone, with its second norm and chained after a layer's scaled sum; the gate
/// with one NaN gate value, whose block answers NaN on both roads. Each fused tile is held to the same writer without
/// the flag followed by the engine's `MxQuantizeHalf` dispatch over the tile's layout.
///
/// **Mutation caught.** A block maximum met over two lanes (`row_xmask` 1 alone) moves most blocks' scales; a value
/// narrowed by `v_cvt_pk_rtz_f16_f32` without the half round trip first moves values whose binary32 lies between two
/// halves near a rounding boundary of E2M1; a gate word read at `0x20` in place of `0x24` quantizes no tile.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_mxfp4_tiles_answer_mx_quantize_half_bit_for_bit() {
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let mut differing = Vec::new();
    for rows in [1_usize, 37] {
        let width = batch_width(rows);
        let quantize = |runner: &mut WhisperRunner<Gemma4Kernel>, tile: u64, k: usize| {
            let blocks = rows * k / 32;
            let dispatch = Dispatch {
                program: Program::MxQuantizeHalf,
                barrier: true,
                workgroups: blocks.div_ceil(super::qwen::MX_QUANTIZE_THREADS) as u32,
                arguments: vec![
                    (0, tile),
                    (8, blocks as u64),
                    (12, (k / 32) as u64),
                    (16, 1),
                    (20, (k / 256) as u64),
                ],
            };
            let (kernel, block) = dense_entry(&dispatch).expect("an entry of the runner");
            runner
                .push(kernel, dispatch.workgroups, &block)
                .expect("pushed");
        };
        let padded = |values: &[f32], k: usize| {
            let mut padded = values.to_vec();
            padded.resize(width * k, 0.0);
            floats(&padded)
        };
        let tiles = |k: usize| {
            (
                buffer(&context, &vec![0; width * k * 2]),
                buffer(&context, &vec![0; width * k * 2]),
            )
        };
        let same = |fused: &MemoryBuffer, apart: &MemoryBuffer, k: usize| {
            tile_rows(fused, rows, k)
                .iter()
                .zip(&tile_rows(apart, rows, k))
                .filter(|(a, b)| a != b)
                .count()
        };
        for hidden in [2560_usize, 5376] {
            let (o, h) = (activations(rows, hidden, 41), activations(rows, hidden, 42));
            let (w, w2, scale) = (
                activations(1, hidden, 43),
                activations(1, hidden, 44),
                activations(1, hidden, 45),
            );
            let (ob, wb, w2b, sb) = (
                buffer(&context, &floats(&o)),
                buffer(&context, &floats(&w)),
                buffer(&context, &floats(&w2)),
                buffer(&context, &floats(&scale)),
            );
            // (the norm alone, then its second norm, then a layer's scaled sum chained into the next norm)
            for form in 0..3 {
                let (h_fused, h_apart) = (
                    buffer(&context, &padded(&h, hidden)),
                    buffer(&context, &padded(&h, hidden)),
                );
                let (x_fused, x_apart) = (
                    buffer(&context, &padded(&[], hidden)),
                    buffer(&context, &padded(&[], hidden)),
                );
                let (tile_fused, tile_apart) = tiles(hidden);
                let args = |h: &MemoryBuffer, x: &MemoryBuffer, tile: &MemoryBuffer| {
                    let norm = NormArguments::new(
                        h.va(),
                        ob.va(),
                        Some(wb.va()),
                        rows as u64,
                        hidden as u64,
                        1e-6,
                    )
                    .expect("the arguments");
                    let norm = match form {
                        0 => norm,
                        1 => norm
                            .adding()
                            .then_norm(Some(w2b.va()), x.va())
                            .expect("the second norm"),
                        _ => norm
                            .adding()
                            .scaled_by(sb.va())
                            .then_norm(Some(w2b.va()), x.va())
                            .expect("the second norm"),
                    };
                    norm.tiling(tile.va()).expect("the tile")
                };
                let fused = args(&h_fused, &x_fused, &tile_fused)
                    .quantizing_tile()
                    .expect("the MXFP4 tile");
                runner
                    .push(fused.kernel(), fused.workgroups(), &fused.kernarg())
                    .expect("pushed");
                let apart = args(&h_apart, &x_apart, &tile_apart);
                runner
                    .push(apart.kernel(), apart.workgroups(), &apart.kernarg())
                    .expect("pushed");
                quantize(&mut runner, tile_apart.va(), hidden);
                runner.flush().expect("ran");
                differing.push((
                    format!("norm rows={rows} hidden={hidden} form={form}"),
                    same(&tile_fused, &tile_apart, hidden),
                ));
            }
        }
        // the gate at the 31B's feed-forward width, one gate value a NaN
        let k = 21_504_usize;
        let mut gate = activations(rows, k, 51);
        gate[k / 2 + 5] = f32::NAN;
        let other = activations(rows, k, 52);
        let (gb, otherb) = (
            buffer(&context, &floats(&gate)),
            buffer(&context, &floats(&other)),
        );
        let (out_fused, out_apart) = (
            buffer(&context, &padded(&[], k)),
            buffer(&context, &padded(&[], k)),
        );
        let (tile_fused, tile_apart) = tiles(k);
        let gelu = |out: &MemoryBuffer, tile: &MemoryBuffer| {
            GeluArguments::new(out.va(), gb.va(), otherb.va(), (rows * k) as u64)
                .and_then(|args| args.tiling(tile.va(), k as u64))
                .expect("the arguments")
        };
        let fused = gelu(&out_fused, &tile_fused)
            .quantizing_tile()
            .expect("the MXFP4 tile");
        runner
            .push(Gemma4Kernel::GeluGate, fused.workgroups(), &fused.kernarg())
            .expect("pushed");
        let apart = gelu(&out_apart, &tile_apart);
        runner
            .push(Gemma4Kernel::GeluGate, apart.workgroups(), &apart.kernarg())
            .expect("pushed");
        quantize(&mut runner, tile_apart.va(), k);
        runner.flush().expect("ran");
        let nan_halves = tile_rows(&tile_fused, rows, k)
            .iter()
            .filter(|half| (**half & 0x7c00) == 0x7c00 && (**half & 0x3ff) != 0)
            .count();
        assert!(nan_halves > 0, "the NaN block answers NaN");
        differing.push((
            format!("gate rows={rows} nan_halves={nan_halves}"),
            same(&tile_fused, &tile_apart, k),
        ));
    }
    println!("gemma4_mxfp4_tiles {differing:?}");
    assert!(
        differing.iter().all(|(_, count)| *count == 0),
        "{differing:?}"
    );
}

const VOCABULARY: usize = 262_144;

/// Tokens from both ends of the vocabulary, one repeated.
const TOKENS: [u32; 7] = [0, 2, 105, 106, 2, 151_000, 262_143];

/// **The gather answers the CPU oracle's bits**: the word table's rows of 1,536 times the embedding scale (39.25) and
/// the per-layer token table's rows of 8,960 times `√256`, tokens from both ends of the vocabulary, alone and in a
/// batch; and the word table laid out interleaved, as the engine lays out its tied head (b3 of the one-client decode
/// plan), read at its group shift: the same bits.
///
/// **Mutation caught.** A code less 31 in place of 32 moves every value of every row; an interleaved table read
/// row-major moves every row but token zero's.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_gather_answers_the_cpu_bits_alone_and_in_a_batch() {
    let file = File::open();
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    for (name, columns, scale) in [
        ("token_embd.weight", HIDDEN, 39.25_f32),
        ("per_layer_token_embd.weight", LAYERS * PER_LAYER, 16.0),
    ] {
        let bytes = file.tensor(name);
        let table = buffer(&context, bytes);
        let want = gemma4_oracle::gathered_rows(bytes, VOCABULARY, columns, &TOKENS, scale)
            .expect("the oracle");
        let batch = gather_on_card(
            &context,
            &mut runner,
            &table,
            VOCABULARY,
            columns,
            &TOKENS,
            scale,
        );
        let mut alone_against_batch = 0;
        for (row, token) in TOKENS.iter().enumerate() {
            let alone = gather_on_card(
                &context,
                &mut runner,
                &table,
                VOCABULARY,
                columns,
                &[*token],
                scale,
            );
            alone_against_batch += alone
                .iter()
                .zip(&batch[row * columns..(row + 1) * columns])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
        }
        let differing = batch
            .iter()
            .zip(&want)
            .filter(|(got, want)| got.to_bits() != want.to_bits())
            .count();
        let interleaved_differing = if name == "token_embd.weight" {
            gather_interleaved(
                &context,
                &mut runner,
                bytes,
                VOCABULARY,
                columns,
                &TOKENS,
                scale,
            )
            .iter()
            .zip(&want)
            .filter(|(got, want)| got.to_bits() != want.to_bits())
            .count()
        } else {
            0
        };
        println!(
            "gemma4_gather {name} columns={columns} tokens={} differing={differing} \
             alone_against_batch={alone_against_batch} interleaved_differing={interleaved_differing}",
            TOKENS.len()
        );
        assert!(want.iter().all(|value| value.is_finite()), "{name}");
        assert_eq!(
            (differing, alone_against_batch, interleaved_differing),
            (0, 0, 0),
            "{name}"
        );
    }
}

/// **The per-layer inputs composed of the programs answer the oracle's within 2^-10 of a row's largest value**, alone
/// equal to batch: the `F16` projection (the dense engine's, over the hidden rows rounded to half precision), its
/// `hidden^−½` by the scaled sum, the norm of each layer's 256 values, the token table gathered times `√256`, and
/// `(normed + table) · 2^−½` by the scaled sum. The projection's half-precision activations move each of its sums by
/// at most 2^-11 of the sum of its terms' magnitudes; the norm carries that through (4.4e-4 measured on 2026-12-03,
/// where the exact product answered within 2^-18), so the bound is twice the rounding.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_per_layer_inputs_answer_the_oracle_within_their_tolerance() {
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    // E2B's figures, and E4B's: a hidden row of 2,560 and 42 layers' inputs (10,752 a token)
    for (model, hidden, layers) in [
        (MODEL, HIDDEN, LAYERS),
        ("bench/gemma-4-E4B_q4_0-it.gguf", 2560, 42),
    ] {
        per_layer_inputs_of(&context, &mut runner, (model, hidden, layers));
    }
}

/// [`the_per_layer_inputs_answer_the_oracle_within_their_tolerance`] on `model`'s file of `hidden` and `layers`.
fn per_layer_inputs_of(
    context: &NativeContext,
    runner: &mut WhisperRunner<Gemma4Kernel>,
    (model, hidden, layers): (&str, usize, usize),
) {
    const TOLERANCE: f64 = 1.0 / (1 << 10) as f64;
    use tenta_schedule::rotary::PerLayerScales;
    let file = File::open_model(model);
    let width = layers * PER_LAYER;
    let projection_bytes = file.tensor("per_layer_model_proj.weight");
    let table_bytes = file.tensor("per_layer_token_embd.weight");
    let norm: Vec<f32> = file
        .tensor("per_layer_proj_norm.weight")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect();
    let epsilon = 1e-6_f32;
    let projection = buffer(context, projection_bytes);
    let table = buffer(context, table_bytes);
    let norm_on_card = buffer(context, &floats(&norm));
    let scales = PerLayerScales::of(hidden, PER_LAYER);
    let state = activations(TOKENS.len(), hidden, 1536);
    let want = gemma4_oracle::per_layer_inputs(
        projection_bytes,
        table_bytes,
        VOCABULARY,
        &norm,
        epsilon,
        hidden,
        PER_LAYER,
        layers,
        &state,
        &TOKENS,
    )
    .expect("the oracle");
    let on_card = |rows: &[f32], tokens: &[u32], runner: &mut WhisperRunner<Gemma4Kernel>| {
        let count = tokens.len();
        let projected = product(
            context,
            runner,
            Kind::F16,
            &projection,
            rows,
            count,
            width,
            hidden,
        );
        let projected = buffer(context, &floats(&projected));
        let scaled = buffer(context, &floats(&vec![f32::NAN; count * width]));
        let args = ScaleAddArguments::new(
            scaled.va(),
            projected.va(),
            None,
            (count * width) as u64,
            scales.projection,
        )
        .expect("the arguments");
        run(
            runner,
            Gemma4Kernel::ScaleAdd,
            args.workgroups(),
            &args.kernarg(),
        );
        let normed = buffer(context, &floats(&vec![f32::NAN; count * width]));
        let args = NormArguments::new(
            normed.va(),
            scaled.va(),
            Some(norm_on_card.va()),
            (count * layers) as u64,
            PER_LAYER as u64,
            epsilon,
        )
        .expect("the arguments");
        run(
            runner,
            Gemma4Kernel::Norm,
            args.workgroups(),
            &args.kernarg(),
        );
        let gathered = gather_on_card(
            context,
            runner,
            &table,
            VOCABULARY,
            width,
            tokens,
            scales.table,
        );
        let gathered = buffer(context, &floats(&gathered));
        let out = buffer(context, &floats(&vec![f32::NAN; count * width]));
        let args = ScaleAddArguments::new(
            out.va(),
            normed.va(),
            Some(gathered.va()),
            (count * width) as u64,
            scales.sum,
        )
        .expect("the arguments");
        run(
            runner,
            Gemma4Kernel::ScaleAdd,
            args.workgroups(),
            &args.kernarg(),
        );
        out.read_f32(0, count * width).expect("read")
    };
    let batch = on_card(&state, &TOKENS, runner);
    let mut worst = 0.0_f64;
    for (got, want) in batch.chunks_exact(width).zip(want.chunks_exact(width)) {
        worst = worst.max(relative(got, want));
    }
    let mut alone_against_batch = 0;
    for (row, token) in TOKENS.iter().enumerate() {
        let alone = on_card(&state[row * hidden..(row + 1) * hidden], &[*token], runner);
        alone_against_batch += alone
            .iter()
            .zip(&batch[row * width..(row + 1) * width])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
    }
    println!(
        "gemma4_per_layer_inputs model={model} tokens={} width={width} worst_relative={worst:.3e} \
         alone_against_batch={alone_against_batch}",
        TOKENS.len()
    );
    assert!(want.iter().all(|value| value.is_finite()));
    assert!(worst <= TOLERANCE, "worst {worst:e}");
    assert_eq!(alone_against_batch, 0);
}

/// **A token past the table is refused before any dispatch, and the program bounds it again**: the arguments refuse a
/// token at the vocabulary; a token past it written to the card in place of an admitted one reads nothing and answers a
/// NaN row, while the row beside it keeps the oracle's bits.
#[test]
#[ignore = "opens /dev/kfd"]
fn a_token_past_the_table_is_refused_and_bounded() {
    let file = File::open();
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let bytes = file.tensor("token_embd.weight");
    let table = buffer(&context, bytes);
    let vocabulary = VOCABULARY as u32;
    assert!(
        GatherArguments::new(
            0,
            table.va(),
            0,
            &[vocabulary],
            VOCABULARY as u64,
            HIDDEN as u64,
            1.0
        )
        .is_err()
    );
    let got = gather_read_from(
        &context,
        &mut runner,
        &table,
        VOCABULARY,
        HIDDEN,
        &[105, 0],
        &[105, vocabulary + 3],
        39.25,
    );
    let want =
        gemma4_oracle::gathered_rows(bytes, VOCABULARY, HIDDEN, &[105], 39.25).expect("the oracle");
    let differing = got[..HIDDEN]
        .iter()
        .zip(&want)
        .filter(|(got, want)| got.to_bits() != want.to_bits())
        .count();
    let not_nan = got[HIDDEN..].iter().filter(|value| !value.is_nan()).count();
    println!("gemma4_gather_bound differing={differing} past_the_table_not_nan={not_nan}");
    assert_eq!((differing, not_nan), (0, 0));
}

/// The scaled sum of `x` and `y` (or of `x` alone) on the card.
fn scale_add_on_card(
    context: &NativeContext,
    runner: &mut WhisperRunner<Gemma4Kernel>,
    x: &[f32],
    y: Option<&[f32]>,
    scale: f32,
) -> Vec<f32> {
    let xb = buffer(context, &floats(x));
    let yb = y.map(|y| buffer(context, &floats(y)));
    let out = buffer(context, &floats(&vec![f32::NAN; x.len()]));
    let args = ScaleAddArguments::new(
        out.va(),
        xb.va(),
        yb.as_ref().map(MemoryBuffer::va),
        x.len() as u64,
        scale,
    )
    .expect("the arguments");
    run(
        runner,
        Gemma4Kernel::ScaleAdd,
        args.workgroups(),
        &args.kernarg(),
    );
    out.read_f32(0, x.len()).expect("read")
}

/// **The scaled sum answers the CPU oracle's bits**, `(x + y) · s` and `x · s`, at the engine's two scales
/// (`hidden^−½` and `2^−½`), over values with zeros of both signs, subnormals and outliers, alone and in a batch.
///
/// **Mutation caught.** `x·s + y·s` in place of `(x + y)·s` moves many of the sums.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_scaled_sum_answers_the_cpu_bits_alone_and_in_a_batch() {
    use tenta_schedule::rotary::PerLayerScales;
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let (rows, width) = (5_usize, 8960_usize);
    let mut x = activations(rows, width, 17);
    let y = activations(rows, width, 29);
    x[3] = -0.0;
    x[4] = 0.0;
    let scales = PerLayerScales::of(HIDDEN, PER_LAYER);
    for (name, addend, scale) in [
        ("x * hidden^-1/2", None, scales.projection),
        ("(x + y) * 2^-1/2", Some(&y[..]), scales.sum),
    ] {
        let want = gemma4_oracle::scaled_sum(&x, addend, scale).expect("the oracle");
        let batch = scale_add_on_card(&context, &mut runner, &x, addend, scale);
        let mut alone_against_batch = 0;
        for row in 0..rows {
            let span = row * width..(row + 1) * width;
            let alone = scale_add_on_card(
                &context,
                &mut runner,
                &x[span.clone()],
                addend.map(|y| &y[span.clone()]),
                scale,
            );
            alone_against_batch += alone
                .iter()
                .zip(&batch[span])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
        }
        let differing = batch
            .iter()
            .zip(&want)
            .filter(|(got, want)| got.to_bits() != want.to_bits())
            .count();
        println!(
            "gemma4_scale_add {name} values={} differing={differing} alone_against_batch={alone_against_batch}",
            x.len()
        );
        assert_eq!((differing, alone_against_batch), (0, 0), "{name}");
    }
}

/// **A model's layout for the attention tests**: its name, layers, owning layers, key heads and the period of its
/// pattern (a full layer every `period` layers, the others sliding).
type Model = (&'static str, usize, usize, usize, usize);

/// E2B: 35 layers, 15 owning, one key head, four sliding layers then one full.
const E2B: Model = ("e2b", 35, 15, 1, 5);

/// E4B: 42 layers, 24 owning, two key heads, five sliding layers then one full.
const E4B: Model = ("e4b", 42, 24, 2, 6);

/// **A layout's pool rows**: `layers` layers, `period − 1` sliding then one full repeated, the first `owning` owning
/// their keys and values, `key_heads` key heads of 256 (sliding, a window of 512) or 512 (full), and the rows
/// `tenta_pool_runtime::KvRows` packs them into.
fn layout(layers: usize, owning: usize, key_heads: usize, period: usize) -> (ModelShape, KvRows) {
    let sliding = AttentionWidths {
        kv_elements: key_heads * 256,
        head_dim: 256,
        rotated_pairs: 128,
        window: Some(512),
    };
    let full = AttentionWidths {
        kv_elements: key_heads * 512,
        head_dim: 512,
        rotated_pairs: 64,
        window: None,
    };
    let windowed: Vec<bool> = (0..layers)
        .map(|layer| layer % period != period - 1)
        .collect();
    let shape = ModelShape {
        layers,
        hidden: 1536,
        feed_forward: 6144,
        query_heads: 8,
        kv_heads: key_heads,
        head_dim: 512,
        kv_elements: key_heads * 512,
        rotary_dim: 512,
        rope_base: 1_000_000.0,
        epsilon: 1e-6,
        context: 32_768,
        vocabulary: 262_144,
        recurrence: None,
        moe: None,
        stream: None,
        kv_layout: Some(KvLayout::new(&windowed, owning, sliding, full).expect("the layout")),
    };
    let rows = KvRows::of(&shape).expect("the rows");
    (shape, rows)
}

/// **The paged pool of the attention tests**: one arena a `KvRows` row (its keys, and its values), 128 blocks of 16
/// positions an arena, a position the row's half-precision values; three seats of 8, 50 and 70 blocks in a shuffled
/// order through the block table.
struct Pool {
    keys: Vec<u16>,
    values: Vec<u16>,
    /// A seat's blocks, its table row `entries` entries apart.
    table: Vec<u32>,
    /// The elements of a pool row.
    row: usize,
    /// Positions of an arena.
    positions: usize,
    /// Entries of a seat's table row.
    entries: usize,
}

impl Pool {
    fn new(rows: &KvRows) -> Self {
        Self::with(rows, 128, &[8, 50, 70], 80)
    }

    /// A pool of `blocks` blocks an arena, its seats holding `seats` blocks each through table rows of `entries`.
    fn with(rows: &KvRows, blocks: usize, seats: &[usize], entries: usize) -> Self {
        Self::of_arenas(rows.rows(), rows.row_elements(), blocks, seats, entries)
    }

    /// [`Self::with`] over `arenas` arenas of rows of `row` elements.
    fn of_arenas(
        arenas: usize,
        row: usize,
        blocks: usize,
        seats: &[usize],
        entries: usize,
    ) -> Self {
        let positions = blocks * 16;
        let half = |seed: u64| -> Vec<u16> {
            activations(arenas * positions, row, seed)
                .into_iter()
                .map(|value| tenta_quant::encode::f32_to_fp16(value * 0.8))
                .collect()
        };
        // the physical blocks in a shuffled order: 37 is prime to every count of blocks here
        assert!(!blocks.is_multiple_of(37));
        let order: Vec<u32> = (0..blocks as u32)
            .map(|block| (block * 37 + 11) % blocks as u32)
            .collect();
        let mut table = vec![u32::MAX; seats.len() * entries];
        let mut next = order.iter();
        for (seat, &held) in seats.iter().enumerate() {
            assert!(held <= entries);
            for entry in 0..held {
                table[seat * entries + entry] = *next.next().expect("a block");
            }
        }
        Self {
            keys: half(41),
            values: half(43),
            table,
            row,
            positions,
            entries,
        }
    }

    /// The bytes of one arena.
    fn arena_bytes(&self) -> u64 {
        (self.positions * self.row * 2) as u64
    }

    /// The index in a side of element `element` of position `position` of `seat` in arena `arena`.
    fn index(&self, arena: usize, seat: usize, position: usize, element: usize) -> usize {
        let block = self.table[seat * self.entries + position / 16] as usize;
        (arena * self.positions + block * 16 + position % 16) * self.row + element
    }

    /// The `f64` value of element `element` of position `position` of `seat` in arena `arena` of `side`.
    fn at(&self, side: &[u16], arena: usize, seat: usize, position: usize, element: usize) -> f64 {
        f64::from(tenta_quant::fp16_to_f32(
            side[self.index(arena, seat, position, element)],
        ))
    }
}

/// The pool on the card: its keys, its values and its block table; `codes` where it is the FP8 cache (a byte an
/// element, [`Pool::coded`]).
struct PoolCards {
    keys: MemoryBuffer,
    values: MemoryBuffer,
    table: MemoryBuffer,
    codes: bool,
}

impl PoolCards {
    fn new(context: &NativeContext, pool: &Pool) -> Self {
        let halves =
            |side: &[u16]| -> Vec<u8> { side.iter().flat_map(|v| v.to_le_bytes()).collect() };
        Self {
            keys: buffer(context, &halves(&pool.keys)),
            values: buffer(context, &halves(&pool.values)),
            table: buffer(
                context,
                &pool
                    .table
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            ),
            codes: false,
        }
    }

    /// **The FP8 cache of `pool`** (ADR-0050 amendment of 2026-12-07): its keys' and values' codes as
    /// [`Pool::coded`] answers them, and its block table.
    fn coded(context: &NativeContext, pool: &Pool, (keys, values): (&[u8], &[u8])) -> Self {
        Self {
            keys: buffer(context, keys),
            values: buffer(context, values),
            table: buffer(
                context,
                &pool
                    .table
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            ),
            codes: true,
        }
    }
}

/// **Where element `element` of a pool row lies in the FP8 cache's value row**: each run of
/// `GEMMA4_FP8_VALUE_RUN` (32) elements interleaved, element `e` of a run at byte `2e` below 16 and `2(e − 16) + 1` from
/// 16, so one transposing load of a run hands a lane its elements `m` and `m + 16`.
fn value_byte(element: usize) -> usize {
    let run = crate::emitter::gemma4_program::GEMMA4_FP8_VALUE_RUN as usize;
    let (base, at) = (element - element % run, element % run);
    base + if at < run / 2 {
        2 * at
    } else {
        2 * (at - run / 2) + 1
    }
}

impl Pool {
    /// **This pool as the FP8 cache holds it** (ADR-0050 amendment of 2026-12-07): each key replaced by the half of what
    /// the code of `16 · k` holds over 16, each value by the half of its own code's, and those codes answered as the
    /// cache's bytes (keys in order, values interleaved by [`value_byte`]). A half-precision program over the pool and
    /// an FP8 program over the codes then read the same numbers.
    fn coded(&mut self) -> (Vec<u8>, Vec<u8>) {
        use tenta_state::encoding::codec::{e4m3_from_f32, e4m3_to_f32};
        let scale = crate::emitter::gemma4_program::GEMMA4_FP8_KEY_SCALE as f32;
        let mut keys = vec![0_u8; self.keys.len()];
        let mut values = vec![0_u8; self.values.len()];
        for (at, half) in self.keys.iter_mut().enumerate() {
            let code = e4m3_from_f32(tenta_quant::fp16_to_f32(*half) * scale);
            keys[at] = code;
            *half =
                tenta_quant::encode::f32_to_fp16(e4m3_to_f32(code).expect("a finite code") / scale);
        }
        for (at, half) in self.values.iter_mut().enumerate() {
            let code = e4m3_from_f32(tenta_quant::fp16_to_f32(*half));
            values[at - at % self.row + value_byte(at % self.row)] = code;
            *half = tenta_quant::encode::f32_to_fp16(e4m3_to_f32(code).expect("a finite code"));
        }
        (keys, values)
    }
}

/// **One layer's reading**: its place in the pool's rows, its query heads, key heads and head, and its window.
#[derive(Clone, Copy, Debug)]
struct Reading {
    place: RowPlace,
    heads: usize,
    key_heads: usize,
    head: usize,
    window: Option<usize>,
}

/// **The spread region a reading's program walks through**: its heads' region, or for a pair's rank's full layers the
/// whole 31B's, as the engine allocates it (a rank's region is the whole model's), which its shared walk's deep units
/// need.
fn spread_region_bytes(reading: Reading) -> u64 {
    let heads = if reading.heads == 16 && reading.key_heads == 2 && reading.window.is_none() {
        32
    } else {
        reading.heads as u32
    };
    // (E2B's, E4B's and the 12B's full layers run their decode programs, sized for them)
    let decode = match (reading.heads, reading.key_heads, reading.window) {
        (8, 1, None) => crate::emitter::gemma4_program::GEMMA4_E2B_REGION_BYTES,
        (8, 2, None) => crate::emitter::gemma4_program::GEMMA4_E4B_REGION_BYTES,
        (16, 1, None) => crate::emitter::gemma4_program::GEMMA4_12B_REGION_BYTES,
        _ => 0,
    };
    crate::emitter::gemma4_program::gemma4_spread_region_bytes(heads, decode)
}

/// The attention's reference: the scores binary32 fused products in ascending order (the card's), the weights and the
/// sums in `f64`; every head of each `(seat, position)` row over its visible positions, query head `h` reading key
/// head `h / (heads / key_heads)` at the place's offset, scale 1.
fn attention_reference(
    pool: &Pool,
    queries: &[f32],
    rows: &[(usize, usize)],
    reading: Reading,
) -> Vec<f64> {
    let Reading {
        place,
        heads,
        key_heads,
        head,
        window,
    } = reading;
    let group = heads / key_heads;
    // (a head of 128 is Muse Glimmer's, its score scaled by `128^-1/2` after the dot as its oracle scales it; Gemma 4's
    // heads score unscaled)
    #[allow(clippy::cast_precision_loss)]
    let scale = if head == 128 {
        (head as f32).powf(-0.5)
    } else {
        1.0
    };
    let mut out = vec![0.0_f64; rows.len() * heads * head];
    for (row, (seat, position)) in rows.iter().enumerate() {
        let low = window.map_or(0, |window| (position + 1).saturating_sub(window));
        for index in 0..heads {
            // the query as the program takes it: rounded to half precision
            let q: Vec<f32> = queries[(row * heads + index) * head..][..head]
                .iter()
                .map(|value| tenta_quant::fp16_to_f32(super::whisper_runner::half_bits(*value)))
                .collect();
            let first = place.offset + (index / group) * head;
            let scores: Vec<f64> = (low..=*position)
                .map(|at| {
                    f64::from(
                        (0..head).fold(0.0_f32, |sum, d| {
                            q[d].mul_add(
                                pool.at(&pool.keys, place.row, *seat, at, first + d) as f32,
                                sum,
                            )
                        }) * scale,
                    )
                })
                .collect();
            let largest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - largest).exp()).collect();
            let total: f64 = weights.iter().sum();
            for d in 0..head {
                let sum: f64 = (low..=*position)
                    .zip(&weights)
                    .map(|(at, w)| w * pool.at(&pool.values, place.row, *seat, at, first + d))
                    .sum();
                out[(row * heads + index) * head + d] = sum / total;
            }
        }
    }
    out
}

/// **The attention of `rows` on the card** (the tiled program of the reading's head), the layer's arena found by its
/// place's row: one record a segment of consecutive rows of one seat, as the engine cuts a wave.
fn attention_on_card(
    context: &NativeContext,
    runner: &mut WhisperRunner<Gemma4Kernel>,
    pool: (&Pool, &PoolCards),
    queries: &[f32],
    rows: &[(usize, usize)],
    reading: Reading,
) -> Vec<f32> {
    attention_on_card_by(context, runner, pool, queries, rows, reading, None)
}

/// [`attention_on_card`] by `program` where one is named, else by the engine's choice.
fn attention_on_card_by(
    context: &NativeContext,
    runner: &mut WhisperRunner<Gemma4Kernel>,
    (pool, cards): (&Pool, &PoolCards),
    queries: &[f32],
    rows: &[(usize, usize)],
    reading: Reading,
    program: Option<Gemma4Kernel>,
) -> Vec<f32> {
    let q = buffer(context, &floats(queries));
    let out = buffer(context, &floats(&vec![0.5_f32; queries.len()]));
    let width = reading.heads * reading.head;
    let tile = buffer(
        context,
        &vec![0_u8; rows.len().next_multiple_of(16) * width * 2],
    );
    let element_bytes = if cards.codes { 1 } else { 2 };
    let arena = reading.place.row as u64 * pool.arena_bytes() / 2 * element_bytes;
    let place = PoolPlace {
        keys: cards.keys.va() + arena,
        values: cards.values.va() + arena,
        row_bytes: pool.row as u64 * element_bytes,
        offset: reading.place.offset as u64,
        codes: cards.codes,
    };
    let places: Vec<(u64, usize)> = rows
        .iter()
        .map(|(seat, position)| {
            (
                cards.table.va() + (seat * pool.entries * 4) as u64,
                *position,
            )
        })
        .collect();
    let row_bytes = (reading.heads * reading.head * 4) as u64;
    let segments = super::gemma4::segments_of(&places);
    let records: Vec<u8> = segments
        .iter()
        .flat_map(|segment| {
            let at = segment.row as u64 * row_bytes;
            TiledAttentionRecord::new(
                out.va() + at,
                q.va() + at,
                place,
                segment.table,
                segment.first,
                segment.rows,
            )
            .and_then(|record| record.tiling(tile.va(), segment.row))
            .expect("a record")
            .bytes()
        })
        .collect();
    let records = buffer(context, &records);
    // the engine's choice: the program of the layer's shape (its heads, its kind's window and the pool's row)
    let kernel = crate::emitter::gemma4_program::tiled_attention(
        crate::emitter::gemma4_program::TiledShape {
            heads: reading.heads as u32,
            key_heads: reading.key_heads as u32,
            window: reading.window.map(|window| window as u32),
            row_halves: pool.row as u32,
        },
    )
    .expect("a program reads the shape");
    let kernel = if cards.codes {
        kernel.over_codes().expect("an FP8 program reads the shape")
    } else {
        kernel
    };
    // the wave's slot: its widest seat's tiles (and, as the engine chooses, the 31B's full layers' program by it)
    let widest = segments
        .iter()
        .map(|segment| segment.rows)
        .max()
        .unwrap_or(0);
    let deepest = segments
        .iter()
        .map(|segment| segment.first + segment.rows)
        .max()
        .unwrap_or(0);
    let kernel = program.unwrap_or_else(|| {
        crate::emitter::gemma4_program::attention_for_rows(
            kernel,
            widest,
            (segments.len(), deepest),
        )
    });
    let slot = crate::emitter::gemma4_program::tiled_slot_tiles(kernel, widest as u32);
    // the spread walks' region, its counters zero
    let spread = buffer(context, &vec![0_u8; spread_region_bytes(reading) as usize]);
    run(
        runner,
        kernel,
        tiled_attention_workgroups(
            kernel,
            segments.len() as u32,
            slot,
            segments.last().map_or(0, |segment| segment.rows) as u32,
        ),
        &crate::emitter::gemma4_program::tiled_attention_arguments(
            kernel,
            records.va(),
            spread.va(),
            slot,
        ),
    );
    let answered = out.read_f32(0, queries.len()).expect("read");
    // **the products' tile of the stored rows is `PrefillHalf`'s bits of them** (a NaN any NaN)
    let halves = tile_rows(&tile, rows.len(), width);
    let off = halves
        .iter()
        .zip(&answered)
        .filter(|(half, value)| {
            let want = tenta_quant::encode::f32_to_fp16(**value);
            **half != want && !(value.is_nan() && **half & 0x7c00 == 0x7c00 && **half & 0x3ff != 0)
        })
        .count();
    assert_eq!(
        off, 0,
        "the attention's tile against PrefillHalf's bits of its rows"
    );
    answered
}

/// Each row of `rows` alone on the card against its bits in `batch`: the values that differ.
fn alone_against_batch(
    context: &NativeContext,
    runner: &mut WhisperRunner<Gemma4Kernel>,
    pool: (&Pool, &PoolCards),
    queries: &[f32],
    rows: &[(usize, usize)],
    reading: Reading,
    batch: &[f32],
) -> usize {
    let width = reading.heads * reading.head;
    let mut differing = 0;
    for (row, place) in rows.iter().enumerate() {
        let alone = attention_on_card(
            context,
            runner,
            pool,
            &queries[row * width..(row + 1) * width],
            &[*place],
            reading,
        );
        differing += alone
            .iter()
            .zip(&batch[row * width..(row + 1) * width])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
    }
    differing
}

/// The test's rows: three seats whose blocks lie shuffled through the block table, at positions 0, 15, 16, 37, 511,
/// 512, 600, 700, 1,000 and 1,100 (tiles of 256 and windows of 512 and 1,024 that cut a block).
const ATTENTION_ROWS: [(usize, usize); 10] = [
    (0, 0),
    (0, 15),
    (0, 16),
    (0, 37),
    (1, 511),
    (1, 512),
    (1, 700),
    (2, 600),
    (2, 1000),
    (2, 1100),
];

/// Queries of `rows` rows of `width` values in `[-1, 1]`.
fn attention_queries(rows: usize, width: usize, seed: u64) -> Vec<f32> {
    activations(rows, width, seed)
        .into_iter()
        .map(|value| value.clamp(-1.0, 1.0))
        .collect()
}

/// **The tiled attention over the paged pool answers the reference within 2^-7 of the values' largest magnitude**
/// (the reference takes the query rounded to half precision as the program does, scores a position in binary32 fused
/// products in ascending order, and weighs and sums in `f64`; what is left is the program's weights in half precision,
/// measured at 3.2·10^-3 at most on 2026-12-03, the bound about twice that), alone equal to batch, every layer read at the place
/// `tenta_pool_runtime::KvRows` gives it on E2B's layout (35 layers, 15 owning, one key head: 9 rows of 512, two
/// sliding layers a row at elements 0 and 256, a full layer a row) and on E4B's (42 layers, 24 owning, two key heads:
/// 14 rows of 1,024, two sliding layers a row at elements 0 and 512, a full layer a row, query head `h` reading key
/// head `h / 4`): owning layers of both kinds and shared layers at their producer's place, the sliding window of 512,
/// eight query heads; and on the 12B's (48 layers, every one owning, sixteen query heads over eight key heads on a
/// sliding layer and one on a full one: 42 rows of 2,048, the full layers four a row at elements 0, 512, 1,024 and
/// 1,536, the sliding window of 1,024). Rows of three seats whose
/// blocks lie shuffled through the block table; consecutive rows of a seat are one record, as the engine cuts a wave.
///
/// **Mutation caught.** A window one position longer (`p − window` its first position) moves the rows past the window.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_attention_answers_the_reference_alone_and_in_a_batch() {
    let context = attention_card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let twelve = tenta_execution_artifact::gemma4_12b_block()
        .and_then(|block| block.model_shape())
        .expect("the 12B's shape");
    let twelve_rows = KvRows::of(&twelve).expect("the 12B's rows");
    let thirty_one = tenta_execution_artifact::gemma4_31b_block()
        .and_then(|block| block.model_shape())
        .expect("the 31B's shape");
    let thirty_one_rows = KvRows::of(&thirty_one).expect("the 31B's rows");
    let model = |(name, layers, owning, key_heads, period): Model| {
        let (shape, rows) = layout(layers, owning, key_heads, period);
        (name, shape, rows, 8)
    };
    for ((name, shape, rows, heads), read, packed) in [
        (model(E2B), &[0_usize, 1, 4, 13, 14, 15, 19][..], (9, 512)),
        // E4B: the third sliding layer of a run (a row's first half), the first full layer, the next run's first
        // sliding layer in the half the run before left (6, row 2 at 512), the last owning sliding and full layers (22
        // and 23) and two layers that share them (34 and 41)
        (model(E4B), &[0, 1, 2, 5, 6, 22, 23, 34, 41][..], (14, 1024)),
        // the 12B: the first sliding layers, the full layers that share row 5 at 0, 512, 1,024 and 1,536, and the last
        // layers of both kinds
        (
            ("12b", twelve, twelve_rows, 16),
            &[0, 1, 5, 6, 11, 17, 23, 46, 47][..],
            (42, 2048),
        ),
        // the 31B: thirty-two heads over sixteen sliding key heads and four full, the first layers, the full layers
        // that share their row, and the last layers of both kinds
        (
            ("31b", thirty_one, thirty_one_rows, 32),
            &[0, 1, 5, 6, 11, 17, 23, 58, 59][..],
            (55, 4096),
        ),
    ] {
        assert_eq!((rows.rows(), rows.row_elements()), packed, "{name}");
        attention_answers_the_reference(
            (&context, &mut runner),
            (name, &shape, &rows, heads),
            read,
        );
    }
}

/// **The 31B's full layers' attention answers the reference alone, in a batch and cut into chunks** (each key head's
/// tiles staged once for its eight query heads, every unit of the fixed walk a workgroup of its own, the units' sums
/// folded in a fixed order): one arena of a pool of 3,100 blocks, three seats whose rows reach 41,600 positions (lone
/// rows at a range's and a walk cycle's edges and past the deep walk's depth, and 200 consecutive rows of a prompt's wave
/// across it). The rows against the `f64` reference within the tiled bound, the deep walk's rows apart, each lone row
/// alone the bits it has in the batch, and the 200 rows cut into two chunks the bits they have as one wave. When this
/// program replaced the per-head one (2026-12-07) it moved no bit of its 209 rows then (positions to 8,099).
///
/// **Mutation caught.** A unit folded out of order, a value tile staged at another key head's columns, or the last
/// tile's values left unmasked moves rows past the bound or moves bits between the batch and the chunks.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_full_layers_shared_walk_answers_the_reference_alone_in_a_batch_and_in_chunks() {
    let context = attention_card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    // the 31B's pool row: 4,096 halves, the full layers' four key heads of 512 at its start
    // (a third seat of 41,600 positions, deep in the walk past its depth)
    let pool = Pool::of_arenas(1, 4096, 3100, &[130, 316, 2600], 2600);
    let cards = PoolCards::new(&context, &pool);
    let reading = Reading {
        place: RowPlace {
            row: 0,
            offset: 0,
            width: 2048,
        },
        heads: 32,
        key_heads: 4,
        head: 512,
        window: None,
    };
    let width = 32 * 512;
    let mut rows: Vec<(usize, usize)> =
        [(0, 0), (0, 15), (0, 1023), (0, 1024), (0, 1100), (0, 2047)]
            .into_iter()
            .chain([(1, 4095), (1, 4096), (1, 5000)])
            .chain([8192, 9216, 9728, 20_000, 41_599].map(|position| (2, position)))
            .collect();
    let lone = rows.len();
    // (a prompt's wave across the deep walk's depth)
    rows.extend((8100..8300).map(|position| (2, position)));
    let queries = attention_queries(rows.len(), width, 61);
    // the reference at the lone rows and every twentieth of the wave's
    let sampled: Vec<usize> = (0..lone).chain((lone..rows.len()).step_by(20)).collect();
    let sampled_rows: Vec<(usize, usize)> = sampled.iter().map(|&row| rows[row]).collect();
    let sampled_queries: Vec<f32> = sampled
        .iter()
        .flat_map(|&row| queries[row * width..(row + 1) * width].iter().copied())
        .collect();
    let want = attention_reference(&pool, &sampled_queries, &sampled_rows, reading);
    assert_eq!(
        crate::emitter::gemma4_program::tiled_attention(
            crate::emitter::gemma4_program::TiledShape {
                heads: 32,
                key_heads: 4,
                window: None,
                row_halves: 4096,
            }
        ),
        Some(Gemma4Kernel::AttentionSharedFullQ32Kv4),
        "the engine reads the 31B's full layers by the shared walk"
    );
    {
        let (program, bound) = (Gemma4Kernel::AttentionSharedFullQ32Kv4, 1.0 / 128.0);
        let by =
            |rows: &[(usize, usize)], queries: &[f32], runner: &mut WhisperRunner<Gemma4Kernel>| {
                attention_on_card_by(
                    &context,
                    runner,
                    (&pool, &cards),
                    queries,
                    rows,
                    reading,
                    Some(program),
                )
            };
        let batch = by(&rows, &queries, &mut runner);
        let finite = batch.iter().filter(|value| value.is_finite()).count();
        // (each sampled row's largest distance, the deep walk's rows apart from the others)
        let distance = |at: usize, row: usize| {
            batch[row * width..(row + 1) * width]
                .iter()
                .zip(&want[at * width..(at + 1) * width])
                .map(|(got, want)| (f64::from(*got) - want).abs())
                .fold(0.0_f64, f64::max)
                / 0.8
        };
        let (mut worst, mut worst_deep) = (0.0_f64, 0.0_f64);
        for (at, &row) in sampled.iter().enumerate() {
            let length = rows[row].1 as u32 + 1;
            let rule = crate::emitter::gemma4_program::gemma4_walk_rule(
                crate::emitter::gemma4_program::GEMMA4_TARGET,
            );
            if rule.full_units_of_row(length) > rule.pairs * rule.groups {
                worst_deep = worst_deep.max(distance(at, row));
            } else {
                worst = worst.max(distance(at, row));
            }
        }
        let alone: usize = (0..lone)
            .map(|row| {
                by(
                    &rows[row..=row],
                    &queries[row * width..(row + 1) * width],
                    &mut runner,
                )
                .iter()
                .zip(&batch[row * width..(row + 1) * width])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count()
            })
            .sum();
        let chunked: usize = [(lone, lone + 100), (lone + 100, rows.len())]
            .into_iter()
            .map(|(from, to)| {
                by(
                    &rows[from..to],
                    &queries[from * width..to * width],
                    &mut runner,
                )
                .iter()
                .zip(&batch[from * width..to * width])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count()
            })
            .sum();
        println!(
            "gemma4_shared_full {program:?} rows={} finite={finite}/{} worst_relative={worst:.3e} worst_relative_deep={worst_deep:.3e} alone_against_batch={alone} chunks_against_wave={chunked}",
            rows.len(),
            batch.len()
        );
        assert_eq!(finite, batch.len(), "{program:?}");
        assert!(worst <= bound, "{program:?}: worst {worst:e}");
        assert!(
            worst_deep <= bound,
            "{program:?}: worst deep {worst_deep:e}"
        );
        assert_eq!(alone, 0, "{program:?}");
        assert_eq!(chunked, 0, "{program:?}");
    }
}

/// **E2B's, E4B's and the 12B's full layers' decode programs walk a row past the depth by the deep walk** (2026-12-11):
/// eight query heads over one key head (E2B, a pool row of 512) and over two (E4B, 1,024), and sixteen over one (the
/// 12B, its full layers' head in a pool row of 2,048, walked by E2B's row), three seats whose rows reach
/// 41,600 positions (lone rows at a range's and a walk cycle's edges, at the depth and past it, and 200 consecutive rows
/// across it). The per-head form's rows against the `f64` reference within the tiled bound, the deep walk's rows apart,
/// each lone row alone the bits it has in the batch, and the 200 rows cut into two chunks the bits they have as one
/// wave; the head-rows form and its spread form (every unit a workgroup) answer the per-head form's bits on the lone rows
/// as one wave and each alone and on verify blocks of 7 and 16 rows across the depth, and a NaN or an infinite query
/// element leaves its row's head with no number and every other head and row its bits. On gfx1201 the first nine rows
/// answered the prompt word's per-head programs' digest, bit for bit, when the deep programs landed; E2B's walk from
/// 1,024 positions by 32 units (its own row, 2026-12-11) moved its rows past 2,048 positions, its digest of the nine
/// `d38346d700ce4828` since (E4B's `23cd1b0813ea01e4` unchanged); the 12B's nine `a51c55ec28641506` when its decode
/// programs landed (2026-12-11).
///
/// **Mutation caught.** A deep workgroup's sums folded out of order or into another head's, a unit past the first
/// walking a range of the first units, or the workgroups of a seat's slot other than the deep walk's moves rows past the
/// bound or moves bits between the batch and the chunks.
#[test]
#[ignore = "opens /dev/kfd"]
fn e2b_e4b_and_12b_full_layers_walk_a_deep_row_alone_in_a_batch_and_in_chunks() {
    let context = attention_card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    for (heads, key_heads, row, per_head, program, head_rows, spread) in [
        (
            8,
            1,
            512,
            Gemma4Kernel::AttentionTiledFull,
            Gemma4Kernel::AttentionTiledFullDeep,
            Gemma4Kernel::AttentionHeadRowsFullDeep,
            Gemma4Kernel::AttentionHeadRowsSpreadFullDeep,
        ),
        (
            8,
            2,
            1024,
            Gemma4Kernel::AttentionTiledFullKv2,
            Gemma4Kernel::AttentionTiledFullKv2Deep,
            Gemma4Kernel::AttentionHeadRowsFullKv2Deep,
            Gemma4Kernel::AttentionHeadRowsSpreadFullKv2Deep,
        ),
        (
            16,
            1,
            2048,
            Gemma4Kernel::AttentionTiledFullQ16Kv1,
            Gemma4Kernel::AttentionTiledFullQ16Kv1Deep,
            Gemma4Kernel::AttentionHeadRowsFullQ16Kv1Deep,
            Gemma4Kernel::AttentionHeadRowsSpreadFullQ16Kv1Deep,
        ),
    ] {
        let pool = Pool::of_arenas(1, row, 3100, &[130, 316, 2600], 2600);
        let cards = PoolCards::new(&context, &pool);
        let reading = Reading {
            place: RowPlace {
                row: 0,
                offset: 0,
                width: key_heads * 256,
            },
            heads,
            key_heads,
            head: 512,
            window: None,
        };
        assert_eq!(
            crate::emitter::gemma4_program::tiled_attention(
                crate::emitter::gemma4_program::TiledShape {
                    heads: heads as u32,
                    key_heads: key_heads as u32,
                    window: None,
                    row_halves: row as u32,
                }
            ),
            Some(per_head),
            "the engine reads the full layers of {key_heads} key heads by {per_head:?}"
        );
        assert_eq!(
            crate::emitter::gemma4_program::attention_for_wave(
                per_head,
                1,
                (3, 41_600),
                (false, false)
            ),
            head_rows,
            "a decode word reads them by {head_rows:?}"
        );
        assert_eq!(
            crate::emitter::gemma4_program::attention_for_wave(
                per_head,
                1,
                (1, crate::emitter::gemma4_program::GEMMA4_E_SPREAD_FROM),
                (false, false)
            ),
            spread,
            "a lone deep decode row reads them by {spread:?}"
        );
        assert_eq!(
            crate::emitter::gemma4_program::attention_for_wave(
                per_head,
                17,
                (1, 41_600),
                (false, false)
            ),
            program,
            "a decode word of a seat past sixteen rows reads them by {program:?}"
        );
        let width = heads * 512;
        let mut rows: Vec<(usize, usize)> =
            [(0, 0), (0, 15), (0, 1023), (0, 1024), (0, 1100), (0, 2047)]
                .into_iter()
                .chain([(1, 4095), (1, 4096), (1, 5000)])
                .chain([8191, 8192, 9216, 9728, 20_000, 41_599].map(|position| (2, position)))
                .collect();
        let lone = rows.len();
        // (a prompt's wave across the deep walk's depth)
        rows.extend((8100..8300).map(|position| (2, position)));
        let queries = attention_queries(rows.len(), width, 67);
        let sampled: Vec<usize> = (0..lone).chain((lone..rows.len()).step_by(20)).collect();
        let sampled_rows: Vec<(usize, usize)> = sampled.iter().map(|&at| rows[at]).collect();
        let sampled_queries: Vec<f32> = sampled
            .iter()
            .flat_map(|&at| queries[at * width..(at + 1) * width].iter().copied())
            .collect();
        let want = attention_reference(&pool, &sampled_queries, &sampled_rows, reading);
        let bound = 1.0 / 128.0;
        let by_program = |kernel: Gemma4Kernel,
                          rows: &[(usize, usize)],
                          queries: &[f32],
                          runner: &mut WhisperRunner<Gemma4Kernel>| {
            attention_on_card_by(
                &context,
                runner,
                (&pool, &cards),
                queries,
                rows,
                reading,
                Some(kernel),
            )
        };
        let by =
            |rows: &[(usize, usize)], queries: &[f32], runner: &mut WhisperRunner<Gemma4Kernel>| {
                by_program(program, rows, queries, runner)
            };
        let batch = by(&rows, &queries, &mut runner);
        let finite = batch.iter().filter(|value| value.is_finite()).count();
        let distance = |at: usize, row: usize| {
            batch[row * width..(row + 1) * width]
                .iter()
                .zip(&want[at * width..(at + 1) * width])
                .map(|(got, want)| (f64::from(*got) - want).abs())
                .fold(0.0_f64, f64::max)
                / 0.8
        };
        let rule = crate::emitter::gemma4_program::gemma4_walk_rule(
            crate::emitter::gemma4_program::GEMMA4_TARGET,
        );
        let (mut worst, mut worst_deep) = (0.0_f64, 0.0_f64);
        for (at, &row) in sampled.iter().enumerate() {
            let length = rows[row].1 as u32 + 1;
            let units = if key_heads == 1 {
                rule.e2b_full_units_of_row(length)
            } else {
                rule.full_units_of_row(length)
            };
            if units > rule.pairs * rule.groups {
                worst_deep = worst_deep.max(distance(at, row));
            } else {
                worst = worst.max(distance(at, row));
            }
        }
        let alone: usize = (0..lone)
            .map(|row| {
                by(
                    &rows[row..=row],
                    &queries[row * width..(row + 1) * width],
                    &mut runner,
                )
                .iter()
                .zip(&batch[row * width..(row + 1) * width])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count()
            })
            .sum();
        let chunked: usize = [(lone, lone + 100), (lone + 100, rows.len())]
            .into_iter()
            .map(|(from, to)| {
                by(
                    &rows[from..to],
                    &queries[from * width..to * width],
                    &mut runner,
                )
                .iter()
                .zip(&batch[from * width..to * width])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count()
            })
            .sum();
        // the head-rows form and its spread form: the lone rows as one wave and each alone (one client's decode row),
        // and verify blocks of 7 and 16 rows across the depth, against the per-head form's bits
        let blocks: Vec<(usize, usize)> = (4089..4096)
            .map(|position| (1, position))
            .chain((8185..8201).map(|position| (2, position)))
            .collect();
        let block_queries = attention_queries(blocks.len(), width, 71);
        let block_batch = by(&blocks, &block_queries, &mut runner);
        for form in [head_rows, spread] {
            let against = |got: &[f32], want: &[f32]| {
                got.iter()
                    .zip(want)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count()
            };
            let wave = against(
                &by_program(form, &rows[..lone], &queries[..lone * width], &mut runner),
                &batch[..lone * width],
            ) + against(
                &by_program(form, &blocks, &block_queries, &mut runner),
                &block_batch,
            );
            let alone: usize = (0..lone)
                .map(|row| {
                    against(
                        &by_program(
                            form,
                            &rows[row..=row],
                            &queries[row * width..(row + 1) * width],
                            &mut runner,
                        ),
                        &batch[row * width..(row + 1) * width],
                    )
                })
                .sum();
            // **a NaN or an infinite query element** (one head of a row below the depth, one past it): that head of
            // the row answers no number, every other head and row its bits
            let mut edge = queries[..lone * width].to_vec();
            let (nan_row, inf_row) = (3, lone - 2);
            edge[nan_row * width + 7] = f32::NAN;
            edge[inf_row * width + 3 * 512 + 100] = f32::INFINITY;
            let edged = by_program(form, &rows[..lone], &edge, &mut runner);
            let poisoned = |row: usize, head: usize| {
                edged[row * width + head * 512..row * width + (head + 1) * 512]
                    .iter()
                    .filter(|value| value.is_finite())
                    .count()
            };
            let (nan_finite, inf_finite) = (poisoned(nan_row, 0), poisoned(inf_row, 3));
            let kept = (0..lone * width)
                .filter(|at| {
                    let (row, head) = (at / width, at % width / 512);
                    !((row, head) == (nan_row, 0) || (row, head) == (inf_row, 3))
                })
                .filter(|&at| edged[at].to_bits() != batch[at].to_bits())
                .count();
            println!(
                "gemma4_deep_form {form:?} wave_against_per_head={wave} alone_against_per_head={alone} nan_head_finite={nan_finite} inf_head_finite={inf_finite} others_moved={kept}"
            );
            assert_eq!(wave, 0, "{form:?}");
            assert_eq!(alone, 0, "{form:?}");
            assert_eq!(
                nan_finite, 0,
                "{form:?}: a NaN query's head answers no number"
            );
            assert_eq!(
                inf_finite, 0,
                "{form:?}: an infinite query's head answers no number"
            );
            assert_eq!(
                kept, 0,
                "{form:?}: the other heads and rows keep their bits"
            );
        }
        println!(
            "gemma4_deep_per_head {program:?} rows={} finite={finite}/{} worst_relative={worst:.3e} worst_relative_deep={worst_deep:.3e} alone_against_batch={alone} chunks_against_wave={chunked} digest_below_depth={:016x}",
            rows.len(),
            batch.len(),
            batch[..9 * width]
                .iter()
                .fold(0xcbf2_9ce4_8422_2325_u64, |hash, value| {
                    (hash ^ u64::from(value.to_bits())).wrapping_mul(0x0100_0000_01b3)
                })
        );
        assert_eq!(finite, batch.len(), "{program:?}");
        assert!(worst <= bound, "{program:?}: worst {worst:e}");
        assert!(
            worst_deep <= bound,
            "{program:?}: worst deep {worst_deep:e}"
        );
        assert_eq!(alone, 0, "{program:?}");
        assert_eq!(chunked, 0, "{program:?}");
    }
}

/// **The 31B full layers' eight-bit walk keeps its bits where scores leave the finite** (2026-12-11, the walk's dropped
/// selects: a tile wholly before the workgroup's first query takes no causal select, and no score takes the class select
/// no `-inf` reaches): rows whose queries hold an infinite or a NaN element, a row with keys masked
/// out of its own tile, a seat's last rows in a tile of rows past it, rows that see none of their wave's last key tile,
/// and rows past the deep walk's depth. Every row alone answers its bits in the batch, and the batch answers the digest
/// the walk answered before the selects were dropped (gfx1201). A NaN query element answers a finite head here: the
/// query's clamp to E4M3's range takes it in, as it does an infinity.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_full_layers_eight_bit_walk_keeps_its_bits_on_edge_scores() {
    const DIGEST: u64 = 0x5e48_f98f_3260_2cdc;
    let context = attention_card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let mut pool = Pool::of_arenas(1, 4096, 1046, &[130, 316, 600], 600);
    let codes = pool.coded();
    let coded = PoolCards::coded(&context, &pool, (&codes.0, &codes.1));
    let reading = Reading {
        place: RowPlace {
            row: 0,
            offset: 2048,
            width: 2048,
        },
        heads: 32,
        key_heads: 4,
        head: 512,
        window: None,
    };
    let width = 32 * 512;
    let rows: Vec<(usize, usize)> = [(0, 0), (0, 15), (0, 1023), (0, 2079)]
        .into_iter()
        .chain((5000..5005).map(|position| (1, position)))
        .chain((4100..4141).map(|position| (1, position)))
        .chain((9000..9021).map(|position| (2, position)))
        .collect();
    let mut queries = attention_queries(rows.len(), width, 67);
    // an infinite element in one head of row 1, a negative one in another head of row 6, a NaN in row 12
    for (row, element, value) in [
        (1, 3, f32::INFINITY),
        (6, 5 * 512 + 37, f32::NEG_INFINITY),
        (12, 9 * 512 + 100, f32::NAN),
        (40, 31 * 512 + 511, f32::INFINITY),
    ] {
        queries[row * width + element] = value;
    }
    let program = Some(Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8Products);
    let batch = attention_on_card_by(
        &context,
        &mut runner,
        (&pool, &coded),
        &queries,
        &rows,
        reading,
        program,
    );
    let alone: usize = (0..rows.len())
        .step_by(3)
        .map(|row| {
            attention_on_card_by(
                &context,
                &mut runner,
                (&pool, &coded),
                &queries[row * width..(row + 1) * width],
                &rows[row..=row],
                reading,
                program,
            )
            .iter()
            .zip(&batch[row * width..(row + 1) * width])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count()
        })
        .sum();
    let digest = batch.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, value| {
        (hash ^ u64::from(value.to_bits())).wrapping_mul(0x100_0000_01b3)
    });
    let finite = batch.iter().filter(|value| value.is_finite()).count();
    println!(
        "gemma4_eight_bit_walk_edges rows={} finite={finite}/{} alone_against_batch={alone} digest={digest:016x}",
        rows.len(),
        batch.len()
    );
    assert_eq!(alone, 0);
    assert_eq!(digest, DIGEST);
}

/// **The 31B's full layers' shared walk on the eight-bit products answers the reference within the FP8 prompt mode's
/// bound, alone as in a batch** (ADR-0016 amendment of 2026-12-10): the pool and rows of
/// [`the_full_layers_shared_walk_answers_the_reference_alone_in_a_batch_and_in_chunks`] coded as the 31B's FP8 cache
/// holds them, the `f64` reference over the numbers the codes hold. Every row finite; each sampled row's largest
/// distance, over the outputs' scale, within `PRODUCTS_BOUND` (1.0; measured 0.84 on 2026-12-10 against the exact
/// program's 4.6e-3): the softmax weights narrowed to E4M3, three bits of mantissa, move a row this pool's keys make
/// peaked (one key near all of its weight, values up to 27), which is the rounding Qwen's FP8 attention's weights
/// carry; the row total sums the same narrowed weights the value product reads (summed from the unrounded weights it
/// biased a peaked row by up to 6 %, 1.58); the query's two E4M3 terms leave its error near eight bits (one term moved
/// these rows by 17.8);
/// each lone row alone the bits it has in the batch (a row's maximum moves by its own scores alone), and the 200 rows
/// cut into two chunks the bits they have as one wave.
///
/// **Mutation caught.** The running maximum moved by the wave's largest row (a row's weights past 2^8 overflow E4M3 to
/// NaN or its bits follow its neighbours), a fold reading the base-two maximum as natural (rows past one unit off by a
/// factor), the next tile's values staged before the barrier (a wave still reading them), one exchange for every tile,
/// or the row total summed from the weights before they narrow (1.58).
#[test]
#[ignore = "opens /dev/kfd"]
fn the_full_layers_eight_bit_walk_answers_the_reference_within_its_bound() {
    const PRODUCTS_BOUND: f64 = 1.0;
    let context = attention_card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let mut pool = Pool::of_arenas(1, 4096, 3100, &[130, 316, 2600], 2600);
    let codes = pool.coded();
    let coded = PoolCards::coded(&context, &pool, (&codes.0, &codes.1));
    let reading = Reading {
        place: RowPlace {
            row: 0,
            offset: 2048,
            width: 2048,
        },
        heads: 32,
        key_heads: 4,
        head: 512,
        window: None,
    };
    let width = 32 * 512;
    let mut rows: Vec<(usize, usize)> =
        [(0, 0), (0, 15), (0, 1023), (0, 1024), (0, 1100), (0, 2047)]
            .into_iter()
            .chain([(1, 4095), (1, 4096), (1, 5000)])
            .chain([8192, 9216, 9728, 20_000, 41_599].map(|position| (2, position)))
            .collect();
    let lone = rows.len();
    rows.extend((8100..8300).map(|position| (2, position)));
    let queries = attention_queries(rows.len(), width, 61);
    let sampled: Vec<usize> = (0..lone).chain((lone..rows.len()).step_by(20)).collect();
    let sampled_rows: Vec<(usize, usize)> = sampled.iter().map(|&row| rows[row]).collect();
    let sampled_queries: Vec<f32> = sampled
        .iter()
        .flat_map(|&row| queries[row * width..(row + 1) * width].iter().copied())
        .collect();
    let want = attention_reference(&pool, &sampled_queries, &sampled_rows, reading);
    let by = |program: Gemma4Kernel,
              rows: &[(usize, usize)],
              queries: &[f32],
              runner: &mut WhisperRunner<Gemma4Kernel>| {
        attention_on_card_by(
            &context,
            runner,
            (&pool, &coded),
            queries,
            rows,
            reading,
            Some(program),
        )
    };
    let worst_of = |batch: &[f32]| {
        sampled
            .iter()
            .enumerate()
            .map(|(at, &row)| {
                batch[row * width..(row + 1) * width]
                    .iter()
                    .zip(&want[at * width..(at + 1) * width])
                    .map(|(got, want)| (f64::from(*got) - want).abs())
                    .fold(0.0_f64, f64::max)
                    / 0.8
            })
            .fold(0.0_f64, f64::max)
    };
    let exact = by(
        Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8,
        &rows,
        &queries,
        &mut runner,
    );
    let program = Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8Products;
    let batch = by(program, &rows, &queries, &mut runner);
    let finite = batch.iter().filter(|value| value.is_finite()).count();
    let (worst, worst_exact) = (worst_of(&batch), worst_of(&exact));
    let alone: usize = (0..lone)
        .map(|row| {
            by(
                program,
                &rows[row..=row],
                &queries[row * width..(row + 1) * width],
                &mut runner,
            )
            .iter()
            .zip(&batch[row * width..(row + 1) * width])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count()
        })
        .sum();
    let chunked: usize = [(lone, lone + 100), (lone + 100, rows.len())]
        .into_iter()
        .map(|(from, to)| {
            by(
                program,
                &rows[from..to],
                &queries[from * width..to * width],
                &mut runner,
            )
            .iter()
            .zip(&batch[from * width..to * width])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count()
        })
        .sum();
    println!(
        "gemma4_eight_bit_walk rows={} finite={finite}/{} worst_relative={worst:.3e} exact_worst_relative={worst_exact:.3e} alone_against_batch={alone} chunks_against_wave={chunked}",
        rows.len(),
        batch.len()
    );
    assert_eq!(finite, batch.len());
    assert!(worst <= PRODUCTS_BOUND, "worst {worst:e}");
    assert_eq!(alone, 0);
    assert_eq!(chunked, 0);
}

/// **A rank's share of a pair's attention**: `shape` with its query heads halved and each kind's key heads its card's
/// (half of them, a lone key head replicated on both cards, `residency::AttentionSplit::query_heads`), the rank's pool
/// rows `tenta_pool_runtime::KvRows` packs of it.
fn pair_rank(shape: &ModelShape) -> (ModelShape, KvRows) {
    let layout = shape.kv_layout.expect("a Gemma 4 layout");
    let share = |kind: AttentionWidths| AttentionWidths {
        kv_elements: (kind.kv_elements / kind.head_dim).div_ceil(2) * kind.head_dim,
        ..kind
    };
    let windowed: Vec<bool> = (0..layout.layers())
        .map(|layer| layout.is_windowed(layer))
        .collect();
    let rank = ModelShape {
        query_heads: shape.query_heads / 2,
        kv_layout: Some(
            KvLayout::new(
                &windowed,
                layout.owning_layers(),
                share(layout.windowed_kind()),
                share(layout.full_kind()),
            )
            .expect("the rank's layout"),
        ),
        ..*shape
    };
    let rows = KvRows::of(&rank).expect("the rank's rows");
    (rank, rows)
}

/// **A rank of a pair attends its share by the program of its own shape, within the reference's bound and alone equal to
/// batch** (ADR-0049 amendment of 2026-12-06, (b)'s bar): each size's rank shape (half the query heads, half the key
/// heads or a lone one replicated, the rank's pool row its widest owning layer's) is read by a program of the table at
/// every layer kind, owning and shared: the 31B's sixteen heads over eight sliding key heads and two full (rows of
/// 2,048), the 12B's eight over four sliding and its one full (rows of 1,024), and E2B's and E4B's four over one of
/// either kind (rows of 512), against the same reference as [`the_attention_answers_the_reference_alone_and_in_a_batch`].
///
/// **Mutation caught.** A rank program's group, row or window off its shape (a query head reading another key head, a
/// layer read at the whole card's stride) moves its rows past the bound.
#[test]
#[ignore = "opens /dev/kfd"]
fn a_pair_ranks_attention_answers_the_reference_alone_and_in_a_batch() {
    let context = attention_card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let block_shape = |block: tenta_execution_artifact::ExecutionArtifactResult<
        tenta_execution_artifact::Gemma4Metadata,
    >| {
        block
            .and_then(|block| block.model_shape())
            .expect("a block's shape")
    };
    let small = |(name, layers, owning, key_heads, period): Model| {
        (name, layout(layers, owning, key_heads, period).0)
    };
    use Gemma4Kernel as K;
    for ((name, whole), read, packed, programs) in [
        (
            small(E2B),
            &[0_usize, 1, 4, 13, 14, 15, 19][..],
            512,
            [K::AttentionTiledSlidingQ4Kv1, K::AttentionTiledFullQ4Kv1],
        ),
        (
            small(E4B),
            &[0, 1, 2, 5, 6, 22, 23, 34, 41][..],
            512,
            [K::AttentionTiledSlidingQ4Kv1, K::AttentionTiledFullQ4Kv1],
        ),
        (
            (
                "12b",
                block_shape(tenta_execution_artifact::gemma4_12b_block()),
            ),
            &[0, 1, 5, 6, 11, 17, 23, 46, 47][..],
            1024,
            [
                K::AttentionTiledSlidingQ8Kv4,
                K::AttentionTiledFullQ8Kv1Row1024,
            ],
        ),
        (
            (
                "31b",
                block_shape(tenta_execution_artifact::gemma4_31b_block()),
            ),
            &[0, 1, 5, 6, 11, 17, 23, 58, 59][..],
            2048,
            [K::AttentionTiledSlidingQ16Kv8, K::AttentionSharedFullQ16Kv2],
        ),
    ] {
        let (rank, rows) = pair_rank(&whole);
        assert_eq!(rows.row_elements(), packed, "{name}");
        // each kind's share is read by the program written for it, never by a wider one that happens to match
        let layout = rank.kv_layout.expect("the rank's layout");
        for (kind, want) in [
            (layout.windowed_kind(), programs[0]),
            (layout.full_kind(), programs[1]),
        ] {
            let window = kind.window;
            let resolved = crate::emitter::gemma4_program::tiled_attention(
                crate::emitter::gemma4_program::TiledShape {
                    heads: rank.query_heads as u32,
                    key_heads: (kind.kv_elements / kind.head_dim) as u32,
                    window: window.map(|window| window as u32),
                    row_halves: packed as u32,
                },
            );
            assert_eq!(resolved, Some(want), "{name} window {window:?}");
        }
        attention_answers_the_reference(
            (&context, &mut runner),
            (name, &rank, &rows, rank.query_heads),
            read,
        );
    }
}

/// **Every layer of `read` on `shape`'s pool of `rows`, `heads` query heads a layer, answers the reference within 2^-7
/// of the values' largest magnitude and alone its bits in the batch** (the attention tests' one check; the tolerance's
/// measure is [`the_attention_answers_the_reference_alone_and_in_a_batch`]'s).
fn attention_answers_the_reference(
    (context, runner): (&NativeContext, &mut WhisperRunner<Gemma4Kernel>),
    (name, shape, rows, heads): (&str, &ModelShape, &KvRows, usize),
    read: &[usize],
) {
    const TOLERANCE: f64 = 1.0 / (1 << 7) as f64;
    let pool = Pool::new(rows);
    let cards = PoolCards::new(context, &pool);
    let mut readings = Vec::new();
    for &layer in read {
        let kv = shape.layer_kv(layer).expect("an attention layer");
        let place = rows.place(layer).expect("a place");
        assert_eq!(rows.place(kv.producer), Some(place), "{name} layer {layer}");
        readings.push((layer, kv.owns(layer), kv.widths.window, place, kv.widths));
    }
    for (layer, owns, window, place, widths) in readings {
        let reading = Reading {
            place,
            heads,
            key_heads: widths.kv_elements / widths.head_dim,
            head: widths.head_dim,
            window,
        };
        let queries = attention_queries(
            ATTENTION_ROWS.len(),
            heads * reading.head,
            (reading.head + place.row * 7 + place.offset) as u64,
        );
        let want = attention_reference(&pool, &queries, &ATTENTION_ROWS, reading);
        let batch = attention_on_card(
            context,
            runner,
            (&pool, &cards),
            &queries,
            &ATTENTION_ROWS,
            reading,
        );
        let worst = batch
            .iter()
            .zip(&want)
            .map(|(got, want)| (f64::from(*got) - want).abs())
            .fold(0.0_f64, f64::max)
            / 0.8;
        let differing = alone_against_batch(
            context,
            runner,
            (&pool, &cards),
            &queries,
            &ATTENTION_ROWS,
            reading,
            &batch,
        );
        println!(
            "gemma4_attention {name} layer={layer} owns={owns} place={}+{} head={} window={window:?} rows={} worst_relative={worst:.3e} alone_against_batch={differing}",
            place.row,
            place.offset,
            reading.head,
            ATTENTION_ROWS.len()
        );
        assert!(worst <= TOLERANCE, "{name} layer {layer}: worst {worst:e}");
        assert_eq!(differing, 0, "{name} layer {layer}");
    }
}

/// **Muse Glimmer's attention answers the reference within the tiled bound, alone equal to batch** (ADR-0016 amendment
/// of 2026-12-19, kind 18): the 30B's shape on the Gemma 4 road (32 query heads over two key heads of 128, every layer
/// owning, a sliding window of 2,048 on three layers of four and a full layer the fourth), its own programs at every
/// kind (`MuseAttentionSliding`, `MuseAttentionFull`), read at the place `KvRows` gives each layer; three seats, the third
/// reaching past the window (rows at 2,047, 2,048, 2,049 and 2,200, a block cut by it).
///
/// **Mutation caught.** A window one position longer, or a query head reading the other key head (a group of eight
/// where it is sixteen), moves the rows past the bound.
#[test]
#[ignore = "opens /dev/kfd"]
fn muse_glimmers_attention_answers_the_reference_alone_and_in_a_batch() {
    const TOLERANCE: f64 = 1.0 / (1 << 7) as f64;
    const ROWS: [(usize, usize); 24] = [
        (0, 0),
        (0, 15),
        (0, 16),
        (0, 37),
        (1, 511),
        (1, 700),
        (2, 600),
        (2, 2047),
        (2, 2048),
        (2, 2049),
        (2, 2050),
        (2, 2200),
        (0, 14),
        (0, 17),
        (1, 510),
        (1, 512),
        (2, 1022),
        (2, 1023),
        (2, 1024),
        (2, 8190),
        (2, 8191),
        (2, 8192),
        (2, 8308),
        (2, 8459),
    ];
    let context = attention_card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let shape = super::gemma4::muse::as_gemma4(&tenta_execution_artifact::muse_glimmer_30b_block())
        .model_shape()
        .expect("the 30B's shape");
    let rows = KvRows::of(&shape).expect("the 30B's rows");
    println!(
        "muse_glimmer rows={} row_elements={}",
        rows.rows(),
        rows.row_elements()
    );
    let pool = Pool::with(&rows, 601, &[8, 50, 530], 530);
    let cards = PoolCards::new(&context, &pool);
    // (and two prompt runs: 150 rows of the second seat from its start, 161 of the third across its window's edge)
    let long: Vec<(usize, usize)> = (0..150)
        .map(|position| (1, position))
        .chain((1950..2111).map(|position| (2, position)))
        .collect();
    for (sites, layer) in [&ROWS[..], &long[..]]
        .into_iter()
        .flat_map(|sites| [0_usize, 1, 2, 3, 4, 7, 50, 51].map(|layer| (sites, layer)))
    {
        let kv = shape.layer_kv(layer).expect("an attention layer");
        let place = rows.place(layer).expect("a place");
        let reading = Reading {
            place,
            heads: 32,
            key_heads: kv.widths.kv_elements / kv.widths.head_dim,
            head: kv.widths.head_dim,
            window: kv.widths.window,
        };
        let program = crate::emitter::gemma4_program::tiled_attention(
            crate::emitter::gemma4_program::TiledShape {
                heads: 32,
                key_heads: reading.key_heads as u32,
                window: reading.window.map(|window| window as u32),
                row_halves: pool.row as u32,
            },
        );
        let queries = attention_queries(sites.len(), 32 * reading.head, (layer * 7 + 3) as u64);
        let want = attention_reference(&pool, &queries, sites, reading);
        let batch = attention_on_card(
            &context,
            &mut runner,
            (&pool, &cards),
            &queries,
            sites,
            reading,
        );
        assert!(batch.iter().all(|v| v.is_finite()));
        let worst = batch
            .iter()
            .zip(&want)
            .map(|(got, want)| (f64::from(*got) - want).abs())
            .fold(0.0_f64, f64::max)
            / 0.8;
        let differing = alone_against_batch(
            &context,
            &mut runner,
            (&pool, &cards),
            &queries,
            sites,
            reading,
            &batch,
        );
        println!(
            "muse_glimmer_attention rows={} layer={layer} program={program:?} place={}+{} window={:?} worst_relative={worst:.3e} alone_against_batch={differing}",
            sites.len(),
            place.row,
            place.offset,
            reading.window
        );
        assert!(worst <= TOLERANCE, "layer {layer}: worst {worst:e}");
        assert_eq!(differing, 0, "layer {layer}");
    }
}

impl PoolCards {
    /// **The pool 4 GiB into its arenas**: each side's bytes written past `2^32` zeroed bytes and every table entry moved
    /// by the blocks those bytes hold, so a block lies where it lay, its number past `2^32 / block bytes`.
    fn far(context: &NativeContext, pool: &Pool) -> Self {
        const FAR: u64 = 1 << 32;
        let block_bytes = (16 * pool.row * 2) as u64;
        assert_eq!(FAR % block_bytes, 0);
        let moved = u32::try_from(FAR / block_bytes).expect("a block number");
        let side = |values: &[u16]| -> MemoryBuffer {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let size = (FAR + bytes.len() as u64).next_multiple_of(4096);
            let mut buffer =
                MemoryBuffer::allocate(context, size, MemoryKind::DeviceData).expect("a buffer");
            buffer.zero().expect("zeroed");
            buffer.write(FAR as usize, &bytes).expect("written");
            buffer
        };
        let table: Vec<u8> = pool
            .table
            .iter()
            .map(|&entry| {
                if entry == u32::MAX {
                    entry
                } else {
                    entry + moved
                }
            })
            .flat_map(u32::to_le_bytes)
            .collect();
        Self {
            keys: side(&pool.keys),
            values: side(&pool.values),
            table: buffer(context, &table),
            codes: false,
        }
    }
}

/// **A pool past 4 GiB answers the bits of the same pool in its first 4 GiB** (2026-12-06, the 12B's lane blocks): the
/// same keys and values at block numbers moved by `2^32 / block bytes`, every layer kind of the 12B and of E2B, a row
/// bit for bit what the near pool answers. A block's bytes are a 64-bit sum (`attention_flash_wide`'s `far` tile).
///
/// **Mutation caught.** The block's offset formed in 32 bits (`s_lshl_b32` added to the arena's base as a 32-bit
/// offset, the program before 2026-12-06) wraps to the zeroed first 4 GiB and moves every row.
#[test]
#[ignore = "opens /dev/kfd"]
fn a_pool_past_four_gib_answers_the_near_pools_bits() {
    let context = attention_card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let twelve = tenta_execution_artifact::gemma4_12b_block()
        .and_then(|block| block.model_shape())
        .expect("the 12B's shape");
    let twelve_rows = KvRows::of(&twelve).expect("the 12B's rows");
    let (e2b, e2b_rows) = layout(E2B.1, E2B.2, E2B.3, E2B.4);
    for (name, shape, rows, heads, read) in [
        ("12b", twelve, twelve_rows, 16, &[0_usize, 5][..]),
        ("e2b", e2b, e2b_rows, 8, &[0, 4][..]),
    ] {
        let pool = Pool::new(&rows);
        let near = PoolCards::new(&context, &pool);
        let far = PoolCards::far(&context, &pool);
        for &layer in read {
            let kv = shape.layer_kv(layer).expect("an attention layer");
            let reading = Reading {
                place: rows.place(layer).expect("a place"),
                heads,
                key_heads: kv.widths.kv_elements / kv.widths.head_dim,
                head: kv.widths.head_dim,
                window: kv.widths.window,
            };
            let queries = attention_queries(
                ATTENTION_ROWS.len(),
                heads * reading.head,
                (layer + 3) as u64,
            );
            let answer = |cards: &PoolCards, runner: &mut WhisperRunner<Gemma4Kernel>| {
                attention_on_card(
                    &context,
                    runner,
                    (&pool, cards),
                    &queries,
                    &ATTENTION_ROWS,
                    reading,
                )
            };
            let want = answer(&near, &mut runner);
            let got = answer(&far, &mut runner);
            let differing = want
                .iter()
                .zip(&got)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!(
                "gemma4_attention_far {name} layer={layer} window={:?} values={} differing={differing}",
                reading.window,
                got.len()
            );
            assert_eq!(differing, 0, "{name} layer {layer}");
        }
    }
}

/// **A NaN or an infinity in a visible key or in a query answers a NaN head; the other heads and rows keep their
/// numbers**: on E2B's first sliding layer, a key of `+∞` meeting a negative query value (a `−∞` score), a NaN key, a
/// query head with an infinity and one with a NaN, beside clean rows, one of which ends before the NaN key's position;
/// the clean values within 2^-7 of the reference (the tiled program's weights are half precision), alone equal to
/// batch.
///
/// **Mutation caught.** The `−∞` score left to weigh zero answers the first row's numbers.
#[test]
#[ignore = "opens /dev/kfd"]
fn a_nan_or_an_infinity_in_a_key_or_a_query_answers_a_nan_head() {
    const TOLERANCE: f64 = 1.0 / (1 << 7) as f64;
    const POSITIVE_INFINITY: u16 = 0x7c00;
    const HALF_NAN: u16 = 0x7e00;
    let context = attention_card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let (_, rows) = layout(E2B.1, E2B.2, E2B.3, E2B.4);
    let mut pool = Pool::new(&rows);
    let place = rows.place(0).expect("layer 0's place");
    let reading = Reading {
        place,
        heads: 8,
        key_heads: 1,
        head: 256,
        window: Some(512),
    };
    let infinite_key = pool.index(place.row, 0, 100, place.offset);
    pool.keys[infinite_key] = POSITIVE_INFINITY;
    let nan_key = pool.index(place.row, 1, 300, place.offset + 5);
    pool.keys[nan_key] = HALF_NAN;
    let cards = PoolCards::new(&context, &pool);
    let sites = [
        (0_usize, 120_usize),
        (1, 400),
        (2, 500),
        (2, 600),
        (2, 700),
        (1, 200),
    ];
    let width = reading.heads * reading.head;
    let mut queries = attention_queries(sites.len(), width, 77);
    for head in 0..reading.heads {
        queries[head * reading.head] = -0.5;
    }
    queries[2 * width + 3 * reading.head + 7] = f32::INFINITY;
    queries[3 * width + 5 * reading.head + 9] = f32::NAN;
    let batch = attention_on_card(
        &context,
        &mut runner,
        (&pool, &cards),
        &queries,
        &sites,
        reading,
    );
    let want = attention_reference(&pool, &queries, &sites, reading);
    let poisoned = |row: usize, head: usize| match row {
        0 | 1 => true,
        2 => head == 3,
        3 => head == 5,
        _ => false,
    };
    let (mut nan_heads, mut worst) = (0, 0.0_f64);
    for row in 0..sites.len() {
        for head in 0..reading.heads {
            let at = row * width + head * reading.head;
            let got = &batch[at..at + reading.head];
            if poisoned(row, head) {
                assert!(
                    got.iter().all(|value| value.is_nan()),
                    "row {row} head {head}"
                );
                nan_heads += 1;
            } else {
                assert!(
                    got.iter().all(|value| value.is_finite()),
                    "row {row} head {head}"
                );
                worst = got
                    .iter()
                    .zip(&want[at..at + reading.head])
                    .map(|(got, want)| (f64::from(*got) - want).abs() / 0.8)
                    .fold(worst, f64::max);
            }
        }
    }
    let differing = alone_against_batch(
        &context,
        &mut runner,
        (&pool, &cards),
        &queries,
        &sites,
        reading,
        &batch,
    );
    println!(
        "gemma4_attention_poisoned rows={} nan_heads={nan_heads} worst_relative={worst:.3e} alone_against_batch={differing}",
        sites.len()
    );
    assert_eq!(nan_heads, 2 * reading.heads + 2);
    assert!(worst <= TOLERANCE, "worst {worst:e}");
    assert_eq!(differing, 0);
}

/// A model's first sliding layer and its first full layer, read as the engine reads them.
fn readings((_, layers, owning, key_heads, period): Model) -> (KvRows, [Reading; 2]) {
    let (shape, rows) = layout(layers, owning, key_heads, period);
    let reading = |layer: usize| {
        let kv = shape.layer_kv(layer).expect("an attention layer");
        Reading {
            place: rows.place(layer).expect("a place"),
            heads: 8,
            key_heads,
            head: kv.widths.head_dim,
            window: kv.widths.window,
        }
    };
    let readings = [reading(0), reading(period - 1)];
    (rows, readings)
}

/// Every position from `first` through `last` of `seat`, one row each.
fn run_of(seat: usize, first: usize, last: usize) -> Vec<(usize, usize)> {
    (first..=last).map(|position| (seat, position)).collect()
}

/// **A full layer's walk shared by pairs over fixed ranges and spread over workgroups answers the reference, alone
/// equal to batch** (the AMD backend's `gemma4_walk_rule` of this card; gfx1201: two workgroups of four pairs over
/// ranges of 128 positions, the first workgroup's ranges ending at 512 and a cycle of 1,024): on E2B's first full
/// layer, a seat of 10,240 positions beside a short one, a run of 17 rows off the tile grid across the first range's
/// end, a run of 16 across the first workgroup's end (where the second workgroup takes its first range), a run of 16
/// across the first cycle's end (where the first pair takes its second range), the last and first positions of the
/// second and third ranges, a row past many cycles and the seat's last, and a row of the short seat; one dispatch,
/// then each row alone in a record of one row.
///
/// **Mutation caught.** The pair's next range taken one range early (`units − 2` ranges skipped) walks a range twice
/// and another never; a workgroup's iterations counted from the walk's first pair rather than its own stop it short of
/// its last range.
#[test]
#[ignore = "opens /dev/kfd"]
fn a_full_layers_walk_shared_over_fixed_ranges_answers_the_reference_alone_and_in_a_batch() {
    const TOLERANCE: f64 = 1.0 / (1 << 7) as f64;
    let context = attention_card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    for model in [E2B, E4B] {
        let (rows, readings) = readings(model);
        let reading = readings[1];
        assert_eq!((reading.head, reading.window), (512, None));
        let pool = Pool::with(&rows, 700, &[640, 8], 640);
        let cards = PoolCards::new(&context, &pool);
        let rule = gemma4_walk_rule(GEMMA4_TARGET);
        let range = rule.range_positions as usize;
        let workgroup = range * rule.pairs as usize;
        let cycle = workgroup * rule.groups as usize;
        assert!(cycle < 5_000, "the seat reaches past several cycles");
        let sites: Vec<(usize, usize)> = [
            run_of(0, range - 8, range + 8),
            run_of(0, workgroup - 7, workgroup + 8),
            run_of(0, cycle - 7, cycle + 8),
            vec![
                (0, 2 * range - 1),
                (0, 2 * range),
                (0, 3 * range - 1),
                (0, 3 * range),
                (0, 5_000),
                (0, 10_239),
                (1, 100),
            ],
        ]
        .concat();
        let queries = attention_queries(sites.len(), reading.heads * reading.head, 97);
        let want = attention_reference(&pool, &queries, &sites, reading);
        let batch = attention_on_card(
            &context,
            &mut runner,
            (&pool, &cards),
            &queries,
            &sites,
            reading,
        );
        let worst = batch
            .iter()
            .zip(&want)
            .map(|(got, want)| (f64::from(*got) - want).abs())
            .fold(0.0_f64, f64::max)
            / 0.8;
        let differing = alone_against_batch(
            &context,
            &mut runner,
            (&pool, &cards),
            &queries,
            &sites,
            reading,
            &batch,
        );
        println!(
            "gemma4_attention_walk model={} rows={} worst_relative={worst:.3e} alone_against_batch={differing}",
            model.0,
            sites.len()
        );
        assert!(worst <= TOLERANCE, "{}: worst {worst:e}", model.0);
        assert_eq!(differing, 0, "{}", model.0);
    }
}

/// **Consecutive rows of a seat in full and partial tiles of sixteen answer the reference, alone equal to batch**: on
/// E2B's first sliding and first full layer, a run of 51 positions starting off the tile grid (590 to 640: three full
/// tiles of the slot and one of three rows, whose windows start in four different key tiles), a run of 41 from
/// position 0 (two full tiles and one of nine) and a single row, three records of one dispatch; each row then alone
/// in a record of one row.
///
/// **Mutation caught.** The walk's end counted from the tile's first query rather than its last stops a run's later
/// rows one tile short.
#[test]
#[ignore = "opens /dev/kfd"]
fn consecutive_rows_in_full_and_partial_tiles_answer_the_reference_alone_and_in_a_batch() {
    const TOLERANCE: f64 = 1.0 / (1 << 7) as f64;
    let context = attention_card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    for model in [E2B, E4B] {
        let (rows, readings) = readings(model);
        let pool = Pool::new(&rows);
        let cards = PoolCards::new(&context, &pool);
        let sites: Vec<(usize, usize)> =
            [run_of(2, 590, 640), run_of(0, 0, 40), vec![(1, 700)]].concat();
        for reading in readings {
            let queries = attention_queries(sites.len(), reading.heads * reading.head, 91);
            let want = attention_reference(&pool, &queries, &sites, reading);
            let batch = attention_on_card(
                &context,
                &mut runner,
                (&pool, &cards),
                &queries,
                &sites,
                reading,
            );
            let worst = batch
                .iter()
                .zip(&want)
                .map(|(got, want)| (f64::from(*got) - want).abs())
                .fold(0.0_f64, f64::max)
                / 0.8;
            let differing = alone_against_batch(
                &context,
                &mut runner,
                (&pool, &cards),
                &queries,
                &sites,
                reading,
                &batch,
            );
            println!(
                "gemma4_attention_runs model={} head={} window={:?} rows={} worst_relative={worst:.3e} alone_against_batch={differing}",
                model.0,
                reading.head,
                reading.window,
                sites.len()
            );
            assert!(worst <= TOLERANCE, "head {}: worst {worst:e}", reading.head);
            assert_eq!(differing, 0, "head {}", reading.head);
        }
    }
}

/// **A block the pool hands on keeps an earlier request's rows, and a clean seat reading it answers its own finite
/// bits**: a seat whose last token is position 340 of a block that runs to 351, the positions 341 to 351 of its layer's
/// keys and values NaN and infinities (an earlier request's leftovers), on E2B's first sliding and first full layer; the
/// seat's 41 rows (300 to 340, the last tile of nine rows) and a decode row of another seat answer the bits of the same
/// pool with those positions clean, every value finite. And a seat whose length is a whole number of tiles (its last
/// token position 351, its 52 rows 300 to 351), the next block's positions 352 to 367 leftovers: the walk ends at the
/// seat's own last tile, which no mask touches, and reads nothing past it.
///
/// **Mutation caught.** The value tile past the seat's length left unmasked answers NaN in every row of the run's last
/// tile (zero weight times a NaN value); a walk that reads one tile past a whole-tile seat answers NaN in its rows.
#[test]
#[ignore = "opens /dev/kfd"]
fn a_recycled_blocks_values_past_a_seats_last_token_change_none_of_its_bits() {
    const HALF_NAN: u16 = 0x7e00;
    const NEGATIVE_INFINITY: u16 = 0xfc00;
    let context = attention_card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    for model in [E2B, E4B] {
        let (rows, readings) = readings(model);
        let clean = Pool::new(&rows);
        let clean_cards = PoolCards::new(&context, &clean);
        for (last, leftovers) in [(340, 341..352), (351, 352..368)] {
            let sites: Vec<(usize, usize)> = [run_of(1, 300, last), vec![(2, 77)]].concat();
            let mut stale = Pool::new(&rows);
            for reading in readings {
                for position in leftovers.clone() {
                    for element in 0..reading.key_heads * reading.head {
                        let at = stale.index(
                            reading.place.row,
                            1,
                            position,
                            reading.place.offset + element,
                        );
                        let leftover = if element % 3 == 0 {
                            NEGATIVE_INFINITY
                        } else {
                            HALF_NAN
                        };
                        stale.keys[at] = leftover;
                        stale.values[at] = leftover;
                    }
                }
            }
            let stale_cards = PoolCards::new(&context, &stale);
            for reading in readings {
                let queries = attention_queries(sites.len(), reading.heads * reading.head, 93);
                let want = attention_on_card(
                    &context,
                    &mut runner,
                    (&clean, &clean_cards),
                    &queries,
                    &sites,
                    reading,
                );
                let got = attention_on_card(
                    &context,
                    &mut runner,
                    (&stale, &stale_cards),
                    &queries,
                    &sites,
                    reading,
                );
                let differing = got
                    .iter()
                    .zip(&want)
                    .filter(|(got, want)| got.to_bits() != want.to_bits())
                    .count();
                let finite = got.iter().all(|value| value.is_finite());
                println!(
                    "gemma4_attention_recycled model={} head={} window={:?} seat_length={} rows={} differing={differing} finite={finite}",
                    model.0,
                    reading.head,
                    reading.window,
                    last + 1,
                    sites.len()
                );
                assert!(finite, "head {} length {}", reading.head, last + 1);
                assert_eq!(differing, 0, "head {} length {}", reading.head, last + 1);
            }
        }
    }
}

/// **A norm's pool write stores each row's normed heads at its seat's position in half precision, the bits of
/// `tenta_quant`'s `f32_to_fp16` of the values it stores for every finite value and a NaN for a NaN, and nothing
/// else**: E2B's second sliding layer (elements 256 to 511 of rows of 512, one head of 256) and the two-key-head
/// layout's full layer (rows of 1,024 whole, two heads of 512), rows of three seats whose blocks lie shuffled, the
/// inputs spread over many binades with both zeros, and a NaN that makes its head's every value a NaN; every other
/// element of the pool keeps its bits. The keys' norm (with its weight) into the key pool, the values' (none) into the
/// value pool.
///
/// **Mutation caught.** The head's elements taken at the place's offset alone (no `head · W`) moves every second head
/// of the two-key-head layout.
#[test]
#[ignore = "opens /dev/kfd"]
fn a_norms_pool_write_stores_half_rows_at_their_seats_positions() {
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let sites = [
        (0_usize, 0_usize),
        (0, 17),
        (1, 511),
        (1, 512),
        (2, 900),
        (2, 1119),
    ];
    for (name, layers, owning, key_heads, layer) in [
        ("e2b", 35_usize, 15_usize, 1_usize, 1_usize),
        ("two-key-heads", 10, 6, 2, 4),
    ] {
        let (shape, rows) = layout(layers, owning, key_heads, 5);
        let pool = Pool::new(&rows);
        let cards = PoolCards::new(&context, &pool);
        let place = rows.place(layer).expect("a place");
        let width = shape.layer_kv(layer).expect("a layer").widths.kv_elements;
        let spread = |seed: u64| -> Vec<f32> {
            let mut values = activations(sites.len(), width, seed);
            for (index, value) in values.iter_mut().enumerate() {
                *value = match index % 11 {
                    // one NaN, in the second row's first head
                    _ if index == width + 6 => f32::NAN,
                    0 => *value * 70_000.0,
                    1 => *value * 1e-6,
                    2 => *value * 1e-9,
                    3 => -0.0,
                    4 => 65_519.0,
                    5 => 65_520.0,
                    _ => *value * (1 << (index % 13)) as f32,
                };
            }
            values
        };
        let (keys, values) = (spread(81), spread(83));
        let row_table: Vec<u8> = sites
            .iter()
            .flat_map(|(seat, position)| {
                gemma4_row_entry(
                    cards.table.va() + (seat * pool.entries * 4) as u64,
                    *position as u32,
                )
            })
            .collect();
        let row_table = buffer(&context, &row_table);
        let (kb, vb) = (
            buffer(&context, &floats(&keys)),
            buffer(&context, &floats(&values)),
        );
        let (kn, vn) = (
            buffer(&context, &floats(&vec![0.0; keys.len()])),
            buffer(&context, &floats(&vec![0.0; values.len()])),
        );
        let weight = buffer(&context, &floats(&activations(1, width / key_heads, 85)));
        let arena = place.row as u64 * pool.arena_bytes();
        let pool_place = PoolPlace {
            keys: cards.keys.va() + arena,
            values: cards.values.va() + arena,
            row_bytes: (pool.row * 2) as u64,
            offset: place.offset as u64,
            codes: false,
        };
        for (out, x, weight, values_side) in [
            (kn.va(), kb.va(), Some(weight.va()), false),
            (vn.va(), vb.va(), None, true),
        ] {
            let args = NormArguments::new(
                out,
                x,
                weight,
                (sites.len() * key_heads) as u64,
                (width / key_heads) as u64,
                1e-6,
            )
            .and_then(|args| {
                args.pooling(pool_place, values_side, row_table.va(), key_heads as u64)
            })
            .expect("the arguments");
            run(
                &mut runner,
                Gemma4Kernel::Norm,
                args.workgroups(),
                &args.kernarg(),
            );
        }
        let (keys, values) = (
            kn.read_f32(0, keys.len()).expect("read"),
            vn.read_f32(0, values.len()).expect("read"),
        );
        let read = |side: &MemoryBuffer, count: usize| -> Vec<u16> {
            let mut bytes = vec![0_u8; count * 2];
            side.read(0, &mut bytes).expect("read");
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| u16::from_le_bytes(*pair))
                .collect()
        };
        let mut want = (pool.keys.clone(), pool.values.clone());
        for (row, (seat, position)) in sites.iter().enumerate() {
            for element in 0..width {
                let at = pool.index(place.row, *seat, *position, place.offset + element);
                want.0[at] = tenta_quant::encode::f32_to_fp16(keys[row * width + element]);
                want.1[at] = tenta_quant::encode::f32_to_fp16(values[row * width + element]);
            }
        }
        let is_nan = |bits: u16| bits & 0x7c00 == 0x7c00 && bits & 0x03ff != 0;
        let mut differing = 0;
        let mut nans = 0;
        for (got, want) in [
            (read(&cards.keys, pool.keys.len()), &want.0),
            (read(&cards.values, pool.values.len()), &want.1),
        ] {
            for (got, want) in got.iter().zip(want.iter()) {
                if is_nan(*want) {
                    nans += 1;
                    differing += usize::from(!is_nan(*got));
                } else {
                    differing += usize::from(got != want);
                }
            }
        }
        println!(
            "gemma4_norm_pool {name} place={}+{} width={width} rows={} nans={nans} differing={differing}",
            place.row,
            place.offset,
            sites.len()
        );
        assert!(nans > 0, "{name}");
        assert_eq!(differing, 0, "{name}");
    }
}

/// **The narrowing writes each `BF16` value as the half value the `BF16` product forms from it, and the measure reads a
/// plane's largest magnitude** (the half copy of 2026-12-16): 64 rows of 15 resident `BF16` steps (the 12B's hidden
/// width), values of every class the release could hold (single-precision denormals, values under half precision's
/// normal range at the scale, normal values to about 200, both signs), measured and then narrowed in place at `2^8`
/// (`GEMMA4_BF16_WIDEN`) and at a lowered `2^7` (a narrowed plane is never at `2^16`: its layers take `2^8` or less):
/// every half bit for bit [`bf16_narrowed_half`] in the `F16` product's row-major
/// step order, and the measure's largest `|bits|` the host's.
///
/// **Mutation caught:** the narrowing in the program's own float mode (single-precision denormals kept), a pair's words
/// swapped, or a step's quad stored at its resident place.
#[test]
#[ignore = "opens /dev/kfd on card 0; a GPU process"]
fn the_narrowing_writes_each_bf16_value_as_the_bf16_products_half_value() {
    use super::gemma4::{GEMMA4_BF16_WIDEN, bf16_narrowed_half};
    use tenta_execution_artifact::{BF16_STEP_BYTES, bf16_resident_offset};
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let (rows, steps) = (64_usize, 15_usize);
    let value = |index: usize| -> u16 {
        let random = (index as u64)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .rotate_left(17);
        let mantissa = (random & 0x7f) as u16;
        let sign = ((random >> 7) & 1) as u16 * 0x8000;
        // the class: a single-precision denormal, a value under 2^-22 (a half denormal at 2^8), or a normal one
        // from 2^-12 to 2^7
        let exponent = match (random >> 8) % 8 {
            0 => 0,
            1 => 100 + ((random >> 12) % 4) as u16,
            _ => 115 + ((random >> 12) % 19) as u16,
        };
        sign | (exponent << 7) | mantissa
    };
    let count = rows * steps * 256;
    let values: Vec<u16> = (0..count).map(value).collect();
    let mut bytes = vec![0_u8; rows * steps * BF16_STEP_BYTES];
    for unit in 0..rows * steps {
        for element in 0..256 {
            let at = unit * BF16_STEP_BYTES + bf16_resident_offset(element);
            bytes[at..at + 2].copy_from_slice(&values[unit * 256 + element].to_le_bytes());
        }
    }
    let largest = values
        .iter()
        .map(|bits| bits & 0x7fff)
        .max()
        .expect("values");
    for scale in [GEMMA4_BF16_WIDEN, 0x4300_0000] {
        let plane = buffer(&context, &bytes);
        let words = MemoryBuffer::allocate(&context, (rows * 64 * 4) as u64, MemoryKind::HostData)
            .expect("the words");
        let measure =
            InterleaveArguments::measure(words.va(), plane.va(), rows as u64, steps as u64)
                .expect("the arguments");
        run(
            &mut runner,
            Gemma4Kernel::Interleave,
            measure.workgroups(),
            &measure.kernarg(),
        );
        let mut read = vec![0_u8; measure.measured_words() * 4];
        words.read(0, &mut read).expect("read");
        let measured = read
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .map(|word| ((word & 0xffff) as u16).max((word >> 16) as u16))
            .max()
            .expect("words");
        assert_eq!(measured, largest, "the measure");
        let narrow = InterleaveArguments::narrow(plane.va(), rows as u64, steps as u64, scale)
            .expect("the arguments");
        run(
            &mut runner,
            Gemma4Kernel::Interleave,
            narrow.workgroups(),
            &narrow.kernarg(),
        );
        let mut got = vec![0_u8; bytes.len()];
        plane.read(0, &mut got).expect("read");
        let factor = f32::from_bits(scale);
        let mut differing = 0_usize;
        for (index, bits) in values.iter().enumerate() {
            let at = 2 * index;
            let half = u16::from_le_bytes([got[at], got[at + 1]]);
            if half != bf16_narrowed_half(*bits, factor) {
                differing += 1;
            }
        }
        println!(
            "gemma4_narrowing scale={factor} values={count} largest_bits={largest:#06x} differing={differing}"
        );
        assert_eq!(differing, 0, "at {factor}");
    }
}

/// **The interleave moves every byte of a plane to the place `resident::interleaved` names, and copies as it lies in its
/// other mode**: `Q4_0` planes of 144-byte steps (96 rows of 21 steps, the 31B's hidden width, and 64 rows of 84, its
/// down product's) on the quads' road, and `Q6_K` planes of 210-byte steps (96 rows of 21, 64 of 15, the 12B's hidden
/// width) on the halfwords' road, bytes that are no number's in particular, copied into the interleaved layout and back
/// as they lie; every one bit for bit what the host's mapping answers. The load's repack of Gemma 4's products' planes
/// and its tied head is these.
///
/// **Mutation caught:** a destination by another group of rows, or a step's quad left out.
#[test]
#[ignore = "opens /dev/kfd on card 0; a GPU process"]
fn the_interleave_lays_a_plane_out_as_the_resident_layout_and_copies_it_as_it_lies() {
    use super::resident::{INTERLEAVE, interleaved};
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    for (rows, steps, unit) in [
        (96_usize, 21_usize, 144_usize),
        (64, 84, 144),
        (96, 21, 210),
        (64, 15, 210),
    ] {
        let bytes: Vec<u8> = (0..rows * steps * unit)
            .map(|index| (index.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        let source = buffer(&context, &bytes);
        let laid = buffer(&context, &vec![0; bytes.len()]);
        let back = buffer(&context, &vec![0; bytes.len()]);
        let to_groups = InterleaveArguments::new(
            laid.va(),
            source.va(),
            rows as u64,
            steps as u64,
            unit as u64,
            true,
        )
        .expect("the arguments");
        run(
            &mut runner,
            Gemma4Kernel::Interleave,
            to_groups.workgroups(),
            &to_groups.kernarg(),
        );
        let as_it_lies = InterleaveArguments::new(
            back.va(),
            laid.va(),
            rows as u64,
            steps as u64,
            unit as u64,
            false,
        )
        .expect("the arguments");
        run(
            &mut runner,
            Gemma4Kernel::Interleave,
            as_it_lies.workgroups(),
            &as_it_lies.kernarg(),
        );
        let mut got = vec![0_u8; bytes.len()];
        laid.read(0, &mut got).expect("read");
        let mut want = vec![0_u8; bytes.len()];
        for row in 0..rows {
            for step in 0..steps {
                let from = (row * steps + step) * unit;
                let to = interleaved(row, step, steps, unit);
                want[to..to + unit].copy_from_slice(&bytes[from..from + unit]);
            }
        }
        let mut copied = vec![0_u8; bytes.len()];
        back.read(0, &mut copied).expect("read");
        let (laid_differing, copied_differing) = (
            got.iter().zip(&want).filter(|(a, b)| a != b).count(),
            copied.iter().zip(&want).filter(|(a, b)| a != b).count(),
        );
        println!(
            "gemma4_interleave rows={rows} steps={steps} step_bytes={unit} group={INTERLEAVE} laid_differing={laid_differing} \
             copied_differing={copied_differing}"
        );
        assert_eq!(laid_differing, 0, "{rows} x {steps}: laid out");
        assert_eq!(copied_differing, 0, "{rows} x {steps}: copied as it lies");
    }
}

/// **The soft-cap program answers `tenta_numerics::tenta_soft_cap` bit for bit over a stride of every binary32**
/// (ABI 71, `tenta-soft-cap` v2): every 251st bit pattern of the 2^32 (NaNs of both signs and payloads, both
/// infinities, subnormals, zeros of both signs and every exponent, 17,111,424 values) capped in place on the card under
/// caps of 30 (Gemma 4's), 4, 0.5 and 1e-3 (where the quotient overflows to an infinity), against the host's bits.
///
/// **Mutation caught.** A fused multiply-add in the near form's last step (`a + w * p` as one rounding) moves values
/// of the near branch.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_soft_cap_program_answers_the_host_bits_over_a_stride_of_every_binary32() {
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let values: Vec<f32> = (0..=u32::MAX).step_by(251).map(f32::from_bits).collect();
    for cap in [30.0_f32, 4.0, 0.5, 1e-3] {
        let row = buffer(&context, &floats(&values));
        let args =
            SoftCapArguments::new(row.va(), values.len() as u64, cap).expect("the arguments");
        run(
            &mut runner,
            Gemma4Kernel::SoftCap,
            args.workgroups(),
            &args.kernarg(),
        );
        let got = row.read_f32(0, values.len()).expect("read");
        let differing: Vec<(u32, u32, u32)> = values
            .iter()
            .zip(&got)
            .filter_map(|(x, got)| {
                let want = tenta_numerics::tenta_soft_cap(*x, cap);
                (got.to_bits() != want.to_bits()).then_some((
                    x.to_bits(),
                    got.to_bits(),
                    want.to_bits(),
                ))
            })
            .collect();
        println!(
            "gemma4_soft_cap cap={cap} values={} differing={} first={:x?}",
            values.len(),
            differing.len(),
            differing.first()
        );
        assert!(differing.is_empty(), "cap {cap}");
    }
}

/// **Gemma 4 31B's FP8 cache is read as the half-precision programs read the numbers it holds** (ADR-0050 amendment of
/// 2026-12-07): a pool of the 31B's rows (one arena of 960 blocks, three seats reaching 8,100 positions) coded as the
/// cache holds it ([`Pool::coded`]: a key the code of `16 · k`, a value its own code, interleaved by runs of 32), and
/// the same pool in half precision holding what the codes hold. The sliding layers' program and the full layers'
/// shared walk over the codes answer every row's bits of the half-precision programs over the halves, in a batch and
/// alone: the widening is exact, the key scale a power of two the score's scale takes back, and the values' interleave
/// hands each lane the elements the half-precision load does.
///
/// **Mutation caught:** a key code read unscaled (every score 16 times too large), a value run widened in the row's
/// order (lanes holding elements `2m` and `2m + 1`), or a block's address shifted as halves.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_fp8_caches_programs_answer_the_half_programs_bits_over_the_numbers_it_holds() {
    let context = attention_card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let mut pool = Pool::of_arenas(1, 4096, 960, &[130, 316, 510], 512);
    let codes = pool.coded();
    let halves = PoolCards::new(&context, &pool);
    let coded = PoolCards::coded(&context, &pool, (&codes.0, &codes.1));
    let mut rows: Vec<(usize, usize)> = [(0, 0), (0, 15), (0, 1023), (0, 1024), (0, 2047)]
        .into_iter()
        .chain([(1, 4095), (1, 5000)])
        .collect();
    rows.extend((7980..8100).map(|position| (2, position)));
    for (name, reading) in [
        (
            "sliding",
            Reading {
                place: RowPlace {
                    row: 0,
                    offset: 0,
                    width: 4096,
                },
                heads: 32,
                key_heads: 16,
                head: 256,
                window: Some(1024),
            },
        ),
        (
            "full",
            Reading {
                place: RowPlace {
                    row: 0,
                    offset: 2048,
                    width: 2048,
                },
                heads: 32,
                key_heads: 4,
                head: 512,
                window: None,
            },
        ),
    ] {
        let width = reading.heads * reading.head;
        let queries = attention_queries(rows.len(), width, 67);
        let half = attention_on_card(
            &context,
            &mut runner,
            (&pool, &halves),
            &queries,
            &rows,
            reading,
        );
        let fp8 = attention_on_card(
            &context,
            &mut runner,
            (&pool, &coded),
            &queries,
            &rows,
            reading,
        );
        let finite = fp8.iter().filter(|value| value.is_finite()).count();
        let differing = half
            .iter()
            .zip(&fp8)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let alone: usize = (0..7)
            .map(|row| {
                attention_on_card(
                    &context,
                    &mut runner,
                    (&pool, &coded),
                    &queries[row * width..(row + 1) * width],
                    &rows[row..=row],
                    reading,
                )
                .iter()
                .zip(&fp8[row * width..(row + 1) * width])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count()
            })
            .sum();
        println!(
            "gemma4_fp8_cache {name} rows={} finite={finite}/{} against_half={differing} alone_against_batch={alone}",
            rows.len(),
            fp8.len()
        );
        assert_eq!(finite, fp8.len(), "{name}");
        assert_eq!(differing, 0, "{name}");
        assert_eq!(alone, 0, "{name}");
    }
}

/// **The 31B's full layers' head-rows programs answer the shared walk's bits** (2026-12-07; the spread program
/// 2026-12-08, the deep walk the same day; the half-precision cache's two programs against its own shared walk
/// 2026-12-10): the programs a decode or verify wave runs (a tile's sixteen rows a key head's
/// eight query heads over two tokens; the spread one's units of the walk each a workgroup whose raw sums the last folds)
/// against the shared walk over the same FP8 cache, on waves of one-row seats at a range's and a walk cycle's edges
/// (positions 0 to 8,099), at the deep walk's depth and its later units' first ranges (8,191 to 10,240) and deep in it
/// (30,000 and 41,599), of verify blocks of 2, 7 and 16 rows (one across the depth, one across the first range of the
/// units past the first, one at 40,000), of a seat whose rows start on an odd position, and of the widest seat first with
/// the last seat narrower than the slot (its tiles past its rows answer nothing), every row's bits equal; the engine runs
/// any of the three by the wave's widest seat, its seats and their depth
/// ([`crate::emitter::gemma4_program::attention_for_rows`]), so this is what lets that choice follow the wave.
///
/// **Mutation caught:** a row's token taken as the lane's row (every head but the first reading another token's
/// query), a head's column left out of the store or of the spread fold's records, the walk ending at the sixteenth
/// row's position, the spread program's units folded in another order (one workgroup of eight, or the second
/// workgroup's units first), or a deep workgroup added to a row it saw no key of.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_full_layers_head_rows_program_answers_the_shared_walks_bits() {
    let context = attention_card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    // (a third seat of 41,600 positions, deep in the walk past its depth)
    let mut pool = Pool::of_arenas(1, 4096, 3100, &[130, 316, 2600], 2600);
    let codes = pool.coded();
    let coded = PoolCards::coded(&context, &pool, (&codes.0, &codes.1));
    let halves = PoolCards::new(&context, &pool);
    let reading = Reading {
        place: RowPlace {
            row: 0,
            offset: 2048,
            width: 2048,
        },
        heads: 32,
        key_heads: 4,
        head: 512,
        window: None,
    };
    let width = reading.heads * reading.head;
    let lone: Vec<(usize, usize)> = [(0, 0), (0, 127), (0, 128), (0, 1023), (0, 2047)]
        .into_iter()
        .chain([(1, 4095), (1, 4096), (2, 8099)])
        .chain(
            [
                8191, 8192, 9215, 9216, 9727, 9728, 10239, 10240, 30_000, 41_599,
            ]
            .map(|position| (2, position)),
        )
        .collect();
    let verify =
        |seat: usize, first: usize, count: usize| (first..first + count).map(move |p| (seat, p));
    let waves: Vec<(&str, Vec<(usize, usize)>)> = vec![
        ("decode", lone),
        (
            "verify",
            verify(0, 1500, 2)
                .chain(verify(1, 5001, 7))
                .chain(verify(2, 8000, 16))
                .collect(),
        ),
        (
            "verify-deep",
            verify(2, 8185, 16)
                .chain(verify(1, 4090, 2))
                .chain(verify(2, 9210, 7))
                .chain(verify(2, 40_000, 16))
                .collect(),
        ),
        ("odd", verify(2, 7777, 15).collect()),
        ("odd-deep", verify(2, 9213, 15).collect()),
        (
            "narrow-last",
            verify(2, 8000, 16)
                .chain(verify(0, 1500, 3))
                .chain(verify(1, 5001, 1))
                .collect(),
        ),
    ];
    for (name, rows) in waves {
        let queries = attention_queries(rows.len(), width, 71);
        // (the FP8 cache's programs against its shared walk, the half-precision cache's against its own)
        for (cards, walk, programs) in [
            (
                &coded,
                Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8,
                [
                    Gemma4Kernel::AttentionHeadRowsFullQ32Kv4Fp8,
                    Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4Fp8,
                ],
            ),
            (
                &halves,
                Gemma4Kernel::AttentionSharedFullQ32Kv4,
                [
                    Gemma4Kernel::AttentionHeadRowsFullQ32Kv4,
                    Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4,
                ],
            ),
        ] {
            let by = |program, runner: &mut WhisperRunner<Gemma4Kernel>| {
                attention_on_card_by(
                    &context,
                    runner,
                    (&pool, cards),
                    &queries,
                    &rows,
                    reading,
                    Some(program),
                )
            };
            let shared = by(walk, &mut runner);
            for program in programs {
                let head_rows = by(program, &mut runner);
                let finite = head_rows.iter().filter(|value| value.is_finite()).count();
                let differing = shared
                    .iter()
                    .zip(&head_rows)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                println!(
                    "gemma4_head_rows {name} program={program:?} rows={} finite={finite}/{} against_shared={differing}",
                    rows.len(),
                    head_rows.len()
                );
                assert_eq!(finite, head_rows.len(), "{name} {program:?}");
                assert_eq!(differing, 0, "{name} {program:?}");
            }
        }
    }
}

/// **A pair's rank of the 31B reads its FP8 cache as its half-precision programs read the numbers it holds**
/// (ADR-0049 amendment of 2026-12-07, the group's FP8 cache): a pool of a rank's rows (2,048 elements, one arena of
/// 3,100 blocks, three seats reaching 41,600 positions) coded as the cache holds it and the same numbers in half
/// precision. The rank's sliding program (sixteen heads over eight key heads) and its full layers' per-head walk (sixteen
/// over two) over the codes answer every row's bits of the half-precision programs, in a batch and alone, the
/// half-precision rows within 1/128 of the reference to 41,599 positions; and the full layers' head-rows program, which
/// a decode or verify wave runs ([`crate::emitter::gemma4_program::attention_for_rows`]), answers the per-head walk's
/// bits on waves of one-row seats, verify blocks and a seat starting on an odd position, from 0 to 41,599 positions.
///
/// **Mutation caught:** a rank's program reading the whole card's row (a key head's codes at twice their place), a
/// head-rows tile's token or head taken from the 31B's eight-of-thirty-two grouping, or a rank's sliding program reading
/// half-precision rows.
#[test]
#[ignore = "opens /dev/kfd"]
fn a_ranks_fp8_cache_programs_answer_its_half_programs_bits() {
    // (a pair's second card, the rank this checks)
    let context = NativeContext::open(crate::discovery::Device::Second).expect("card 1");
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    // (a third seat of 41,600 positions, deep in the full layers' walk past its depth)
    let mut pool = Pool::of_arenas(1, 2048, 3100, &[130, 316, 2600], 2600);
    let codes = pool.coded();
    let halves = PoolCards::new(&context, &pool);
    let coded = PoolCards::coded(&context, &pool, (&codes.0, &codes.1));
    let mut rows: Vec<(usize, usize)> = [(0, 0), (0, 15), (0, 1023), (0, 1024), (0, 2047)]
        .into_iter()
        .chain([(1, 4095), (1, 5000)])
        .chain([8191, 8192, 9216, 9728, 20_000, 41_599].map(|position| (2, position)))
        .collect();
    let lone = rows.len();
    rows.extend((7980..8100).map(|position| (2, position)));
    rows.extend((8150..8250).map(|position| (2, position)));
    let sliding = Reading {
        place: RowPlace {
            row: 0,
            offset: 0,
            width: 2048,
        },
        heads: 16,
        key_heads: 8,
        head: 256,
        window: Some(1024),
    };
    let full = Reading {
        place: RowPlace {
            row: 0,
            offset: 1024,
            width: 1024,
        },
        heads: 16,
        key_heads: 2,
        head: 512,
        window: None,
    };
    for (name, reading, program) in [
        ("sliding", sliding, None),
        (
            "full",
            full,
            Some(Gemma4Kernel::AttentionSharedFullQ16Kv2Fp8),
        ),
    ] {
        let width = reading.heads * reading.head;
        let queries = attention_queries(rows.len(), width, 73);
        let half = attention_on_card(
            &context,
            &mut runner,
            (&pool, &halves),
            &queries,
            &rows,
            reading,
        );
        let fp8 = attention_on_card_by(
            &context,
            &mut runner,
            (&pool, &coded),
            &queries,
            &rows,
            reading,
            program,
        );
        let finite = fp8.iter().filter(|value| value.is_finite()).count();
        let differing = half
            .iter()
            .zip(&fp8)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        // (the half-precision rows against the reference: the lone rows, every tenth of the waves')
        let sampled: Vec<usize> = (0..lone).chain((lone..rows.len()).step_by(10)).collect();
        let sampled_rows: Vec<(usize, usize)> = sampled.iter().map(|&row| rows[row]).collect();
        let sampled_queries: Vec<f32> = sampled
            .iter()
            .flat_map(|&row| queries[row * width..(row + 1) * width].iter().copied())
            .collect();
        let want = attention_reference(&pool, &sampled_queries, &sampled_rows, reading);
        let (mut worst, mut worst_deep) = (0.0_f64, 0.0_f64);
        for (at, &row) in sampled.iter().enumerate() {
            let distance = half[row * width..(row + 1) * width]
                .iter()
                .zip(&want[at * width..(at + 1) * width])
                .map(|(got, want)| (f64::from(*got) - want).abs())
                .fold(0.0_f64, f64::max)
                / 0.8;
            if rows[row].1 >= 8192 {
                worst_deep = worst_deep.max(distance);
            } else {
                worst = worst.max(distance);
            }
        }
        // (a lone row: the engine's choice, the head-rows program on the full layers)
        let alone: usize = (0..lone)
            .map(|row| {
                attention_on_card(
                    &context,
                    &mut runner,
                    (&pool, &coded),
                    &queries[row * width..(row + 1) * width],
                    &rows[row..=row],
                    reading,
                )
                .iter()
                .zip(&fp8[row * width..(row + 1) * width])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count()
            })
            .sum();
        println!(
            "gemma4_rank_fp8_cache {name} rows={} finite={finite}/{} against_half={differing} alone_against_batch={alone} worst_relative={worst:.3e} worst_relative_deep={worst_deep:.3e}",
            rows.len(),
            fp8.len()
        );
        assert_eq!(finite, fp8.len(), "{name}");
        assert!(worst <= 1.0 / 128.0, "{name}: worst {worst:e}");
        assert!(
            worst_deep <= 1.0 / 128.0,
            "{name}: worst deep {worst_deep:e}"
        );
        assert_eq!(differing, 0, "{name}");
        assert_eq!(alone, 0, "{name}");
    }
    let width = full.heads * full.head;
    let verify =
        |seat: usize, first: usize, count: usize| (first..first + count).map(move |p| (seat, p));
    let waves: Vec<(&str, Vec<(usize, usize)>)> = vec![
        (
            "decode",
            [(0, 0), (0, 127), (0, 128), (0, 2047), (1, 4096), (2, 8099)]
                .into_iter()
                .chain(
                    [
                        8191, 8192, 9215, 9216, 9727, 9728, 10_239, 10_240, 30_000, 41_599,
                    ]
                    .map(|position| (2, position)),
                )
                .collect(),
        ),
        (
            "verify",
            verify(0, 1500, 2)
                .chain(verify(1, 5001, 7))
                .chain(verify(2, 8000, 16))
                .collect(),
        ),
        (
            "verify-deep",
            verify(2, 8185, 16)
                .chain(verify(1, 4090, 2))
                .chain(verify(2, 9210, 7))
                .chain(verify(2, 40_000, 16))
                .collect(),
        ),
        ("odd", verify(2, 7777, 15).collect()),
        ("odd-deep", verify(2, 9213, 15).collect()),
    ];
    for (name, rows) in waves {
        let queries = attention_queries(rows.len(), width, 79);
        let by = |program, runner: &mut WhisperRunner<Gemma4Kernel>| {
            attention_on_card_by(
                &context,
                runner,
                (&pool, &coded),
                &queries,
                &rows,
                full,
                Some(program),
            )
        };
        let walk = by(Gemma4Kernel::AttentionSharedFullQ16Kv2Fp8, &mut runner);
        let head_rows = by(Gemma4Kernel::AttentionHeadRowsFullQ16Kv2Fp8, &mut runner);
        let finite = head_rows.iter().filter(|value| value.is_finite()).count();
        let differing = walk
            .iter()
            .zip(&head_rows)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!(
            "gemma4_rank_head_rows {name} rows={} finite={finite}/{} against_walk={differing}",
            rows.len(),
            head_rows.len()
        );
        assert_eq!(finite, head_rows.len(), "{name}");
        assert_eq!(differing, 0, "{name}");
    }
}

/// **The norm's FP8 pool write stores each key as the code of `16 · k` and each value as its own code, interleaved**
/// (ADR-0050 amendment of 2026-12-07): the 31B's sliding keys (sixteen heads of 256 at a row's start) and full keys (four
/// heads of 512 at its middle), normed at six seats' positions with magnitudes past E4M3's range, a NaN among them, every
/// byte of the cache the host codec's (`tenta_state`'s nearest code; past 448 the largest; a NaN a NaN code), and every
/// byte no row names left as it was.
///
/// **Mutation caught:** a key stored unscaled, a value stored in the row's order, a code rounded toward zero, a
/// magnitude past 448 stored as a NaN, or a row's byte address computed as halves.
#[test]
#[ignore = "opens /dev/kfd"]
fn a_norms_fp8_pool_write_stores_the_host_codecs_codes() {
    use tenta_state::encoding::codec::e4m3_from_f32;
    let context = card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let sites = [
        (0_usize, 0_usize),
        (0, 17),
        (1, 100),
        (1, 159),
        (2, 200),
        (2, 319),
    ];
    let pool = Pool::of_arenas(1, 4096, 40, &[8, 10, 20], 24);
    let filler = |seed: u8| -> Vec<u8> {
        (0..pool.keys.len())
            .map(|at| (at as u8).wrapping_mul(29).wrapping_add(seed) & 0x7e)
            .collect()
    };
    for (name, key_heads, head, offset) in [
        ("sliding", 16_usize, 256_usize, 0_usize),
        ("full", 4, 512, 2048),
    ] {
        let width = key_heads * head;
        let before = (filler(3), filler(5));
        let cards = PoolCards::coded(&context, &pool, (&before.0, &before.1));
        let spread = |seed: u64| -> Vec<f32> {
            let mut values = activations(sites.len(), width, seed);
            for (index, value) in values.iter_mut().enumerate() {
                *value = match index % 7 {
                    _ if index == width + 6 => f32::NAN,
                    0 => *value * 2_000.0,
                    1 => *value * 1e-4,
                    2 => -0.0,
                    _ => *value * (1 << (index % 9)) as f32,
                };
            }
            values
        };
        let (keys, values) = (spread(91), spread(93));
        let row_table: Vec<u8> = sites
            .iter()
            .flat_map(|(seat, position)| {
                gemma4_row_entry(
                    cards.table.va() + (seat * pool.entries * 4) as u64,
                    *position as u32,
                )
            })
            .collect();
        let row_table = buffer(&context, &row_table);
        let (kb, vb) = (
            buffer(&context, &floats(&keys)),
            buffer(&context, &floats(&values)),
        );
        let (kn, vn) = (
            buffer(&context, &floats(&vec![0.0; keys.len()])),
            buffer(&context, &floats(&vec![0.0; values.len()])),
        );
        // a weight that takes some normed keys past 448 at the cache's scale
        let weight: Vec<f32> = activations(1, head, 95).iter().map(|w| w * 4.0).collect();
        let weight = buffer(&context, &floats(&weight));
        let pool_place = PoolPlace {
            keys: cards.keys.va(),
            values: cards.values.va(),
            row_bytes: pool.row as u64,
            offset: offset as u64,
            codes: true,
        };
        for (out, x, weight, values_side) in [
            (kn.va(), kb.va(), Some(weight.va()), false),
            (vn.va(), vb.va(), None, true),
        ] {
            let args = NormArguments::new(
                out,
                x,
                weight,
                (sites.len() * key_heads) as u64,
                head as u64,
                1e-6,
            )
            .and_then(|args| {
                args.pooling(pool_place, values_side, row_table.va(), key_heads as u64)
            })
            .expect("the arguments");
            run(
                &mut runner,
                Gemma4Kernel::Norm,
                args.workgroups(),
                &args.kernarg(),
            );
        }
        let (normed_keys, normed_values) = (
            kn.read_f32(0, keys.len()).expect("read"),
            vn.read_f32(0, values.len()).expect("read"),
        );
        let read = |side: &MemoryBuffer| -> Vec<u8> {
            let mut bytes = vec![0_u8; pool.keys.len()];
            side.read(0, &mut bytes).expect("read");
            bytes
        };
        let scale = crate::emitter::gemma4_program::GEMMA4_FP8_KEY_SCALE as f32;
        let mut want = before.clone();
        // (a NaN's code is any NaN code: marked here and checked apart)
        let mut nan_sites = Vec::new();
        let mut saturated = 0;
        for (row, (seat, position)) in sites.iter().enumerate() {
            for element in 0..width {
                let at = pool.index(0, *seat, *position, offset + element);
                let base = at - (offset + element);
                let key = normed_keys[row * width + element] * scale;
                let value = normed_values[row * width + element];
                saturated += usize::from(key.abs() > 448.0);
                want.0[at] = e4m3_from_f32(key);
                want.1[base + value_byte(offset + element)] = e4m3_from_f32(value);
                if key.is_nan() {
                    nan_sites.push((0, at));
                }
                if value.is_nan() {
                    nan_sites.push((1, base + value_byte(offset + element)));
                }
            }
        }
        let got = (read(&cards.keys), read(&cards.values));
        let is_nan = |code: u8| code & 0x7f == 0x7f;
        let nans = nan_sites.len();
        let nans_held = nan_sites
            .iter()
            .filter(|(side, at)| is_nan(if *side == 0 { got.0[*at] } else { got.1[*at] }))
            .count();
        let mut differing = 0;
        for (side, (got, want)) in [(&got.0, &want.0), (&got.1, &want.1)]
            .into_iter()
            .enumerate()
        {
            differing += got
                .iter()
                .zip(want.iter())
                .enumerate()
                .filter(|(at, (g, w))| g != w && !nan_sites.contains(&(side, *at)))
                .count();
        }
        println!(
            "gemma4_norm_fp8_pool {name} width={width} rows={} saturated={saturated} nans={nans} nans_held={nans_held} differing={differing}",
            sites.len()
        );
        assert!(nans > 0 && saturated > 0, "{name}");
        assert_eq!(nans_held, nans, "{name}");
        assert_eq!(differing, 0, "{name}");
    }
}

/// **The 31B's prompt attention timed on card 1, a 256-row wave of one seat at several depths** (diagnostic, never a
/// gate result: host wall time over `repeats` back-to-back dispatches of one plan, so a dispatch's launch is in it). The
/// sliding layers' program and the full layers' shared walk over the FP8 cache, the rows at positions `d .. d + 256`;
/// the rate counts the multiply-adds of both products over the keys each row sees.
#[test]
#[ignore = "opens /dev/kfd on card 1; a GPU process, diagnostic timing"]
fn the_31b_prompt_attention_timed_on_card_one() {
    let context = attention_card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let mut pool = Pool::of_arenas(1, 4096, 2100, &[2060], 2060);
    let codes = pool.coded();
    let cards = PoolCards::coded(&context, &pool, (&codes.0, &codes.1));
    let sliding = Reading {
        place: RowPlace {
            row: 0,
            offset: 0,
            width: 4096,
        },
        heads: 32,
        key_heads: 16,
        head: 256,
        window: Some(1024),
    };
    let full = Reading {
        place: RowPlace {
            row: 0,
            offset: 2048,
            width: 2048,
        },
        heads: 32,
        key_heads: 4,
        head: 512,
        window: None,
    };
    for (name, reading) in [("full", full), ("sliding", sliding)] {
        for depth in [0_usize, 768, 1792, 7936, 32512] {
            let rows: Vec<(usize, usize)> = (depth..depth + 256).map(|p| (0, p)).collect();
            let width = reading.heads * reading.head;
            let queries = attention_queries(rows.len(), width, 79);
            let flops: f64 = rows
                .iter()
                .map(|(_, p)| {
                    let seen = reading.window.map_or(p + 1, |w| (p + 1).min(w));
                    4.0 * seen as f64 * width as f64
                })
                .sum();
            let ms = attention_timed(
                &context,
                &mut runner,
                (&pool, &cards),
                &queries,
                &rows,
                reading,
                (40, None),
            );
            println!(
                "gemma4_attention_timing {name} depth={depth} rows=256 ms_a_call={ms:.4} tflops={:.1}",
                flops / ms / 1e9
            );
        }
    }
}

/// **The 31B's full layers' decode attention of one lone row timed on card 0 at depth** (diagnostic, never a gate
/// result: host wall time over back-to-back dispatches, launch included): the head-rows program a decode wave runs and
/// the shared walk, which answers its bits, over the FP8 cache, one seat's one row at position `d`. The rate is the
/// cache bytes the row reads (its key and value codes) over the call's time.
#[test]
#[ignore = "opens /dev/kfd on card 0; a GPU process, diagnostic timing"]
fn the_31b_lone_decode_attention_timed_on_card_zero() {
    let context = NativeContext::open(crate::discovery::Device::First).expect("card 0");
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    // 8,111 blocks of sixteen positions: 129,776 positions, one seat holding them all
    let blocks = 8111;
    let mut pool = Pool::of_arenas(1, 4096, blocks, &[blocks], blocks);
    let codes = pool.coded();
    let cards = PoolCards::coded(&context, &pool, (&codes.0, &codes.1));
    let full = Reading {
        place: RowPlace {
            row: 0,
            offset: 2048,
            width: 2048,
        },
        heads: 32,
        key_heads: 4,
        head: 512,
        window: None,
    };
    for (depth, seats) in [2047_usize, 4095, 8191, 32767, 65535, 122879, 129775]
        .into_iter()
        .map(|depth| (depth, 1_usize))
        .chain(
            [2_usize, 4, 8, 16]
                .into_iter()
                .flat_map(|seats| [(4095, seats), (32767, seats), (122879, seats)]),
        )
    {
        // (several seats each one row at the depth, reading the same blocks)
        let rows = vec![(0_usize, depth); seats];
        let queries = attention_queries(seats, full.heads * full.head, 83);
        for program in [
            Gemma4Kernel::AttentionHeadRowsFullQ32Kv4Fp8,
            Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4Fp8,
            Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8,
        ] {
            let ms = attention_timed(
                &context,
                &mut runner,
                (&pool, &cards),
                &queries,
                &rows,
                full,
                (40, Some(program)),
            );
            let bytes =
                seats as f64 * 2.0 * (depth + 1) as f64 * (full.key_heads * full.head) as f64;
            println!(
                "gemma4_lone_decode_timing program={program:?} seats={seats} depth={depth} ms_a_call={ms:.4} gbps={:.1}",
                bytes / ms / 1e6
            );
        }
    }
}

/// [`attention_on_card_by`]'s dispatch at the engine's choice of program, pushed `repeats` times and flushed once:
/// milliseconds a dispatch (diagnostic).
fn attention_timed(
    context: &NativeContext,
    runner: &mut WhisperRunner<Gemma4Kernel>,
    (pool, cards): (&Pool, &PoolCards),
    queries: &[f32],
    rows: &[(usize, usize)],
    reading: Reading,
    (repeats, program): (usize, Option<Gemma4Kernel>),
) -> f64 {
    let q = buffer(context, &floats(queries));
    let out = buffer(context, &floats(&vec![0.5_f32; queries.len()]));
    let width = reading.heads * reading.head;
    let tile = buffer(
        context,
        &vec![0_u8; rows.len().next_multiple_of(16) * width * 2],
    );
    let element_bytes = if cards.codes { 1 } else { 2 };
    let arena = reading.place.row as u64 * pool.arena_bytes() / 2 * element_bytes;
    let place = PoolPlace {
        keys: cards.keys.va() + arena,
        values: cards.values.va() + arena,
        row_bytes: pool.row as u64 * element_bytes,
        offset: reading.place.offset as u64,
        codes: cards.codes,
    };
    let places: Vec<(u64, usize)> = rows
        .iter()
        .map(|(seat, position)| {
            (
                cards.table.va() + (seat * pool.entries * 4) as u64,
                *position,
            )
        })
        .collect();
    let row_bytes = (reading.heads * reading.head * 4) as u64;
    let segments = super::gemma4::segments_of(&places);
    let records: Vec<u8> = segments
        .iter()
        .flat_map(|segment| {
            let at = segment.row as u64 * row_bytes;
            TiledAttentionRecord::new(
                out.va() + at,
                q.va() + at,
                place,
                segment.table,
                segment.first,
                segment.rows,
            )
            .and_then(|record| record.tiling(tile.va(), segment.row))
            .expect("a record")
            .bytes()
        })
        .collect();
    let records = buffer(context, &records);
    let kernel = crate::emitter::gemma4_program::tiled_attention(
        crate::emitter::gemma4_program::TiledShape {
            heads: reading.heads as u32,
            key_heads: reading.key_heads as u32,
            window: reading.window.map(|window| window as u32),
            row_halves: pool.row as u32,
        },
    )
    .expect("a program reads the shape");
    let kernel = if cards.codes {
        kernel.over_codes().expect("an FP8 program reads the shape")
    } else {
        kernel
    };
    let widest = segments
        .iter()
        .map(|segment| segment.rows)
        .max()
        .unwrap_or(0);
    let deepest = segments
        .iter()
        .map(|segment| segment.first + segment.rows)
        .max()
        .unwrap_or(0);
    let kernel = program.unwrap_or_else(|| {
        crate::emitter::gemma4_program::attention_for_rows(
            kernel,
            widest,
            (segments.len(), deepest),
        )
    });
    let slot = crate::emitter::gemma4_program::tiled_slot_tiles(kernel, widest as u32);
    let spread = buffer(context, &vec![0_u8; spread_region_bytes(reading) as usize]);
    let workgroups = tiled_attention_workgroups(
        kernel,
        segments.len() as u32,
        slot,
        segments.last().map_or(0, |segment| segment.rows) as u32,
    );
    let arguments = crate::emitter::gemma4_program::tiled_attention_arguments(
        kernel,
        records.va(),
        spread.va(),
        slot,
    );
    // one warm dispatch, then the timed ones
    run(runner, kernel, workgroups, &arguments);
    let start = std::time::Instant::now();
    for _ in 0..repeats {
        runner.push(kernel, workgroups, &arguments).expect("pushed");
    }
    runner.flush().expect("ran");
    start.elapsed().as_secs_f64() * 1e3 / repeats as f64
}

/// **The attention of `rows` over `slices` sequence slices, merged** (ADR-0049 amendment of 2026-12-12): each slice's
/// program reads its own table of the pool (entry `t` its seat's block `t · slices + c`, the rows a sliced card holds)
/// into its records, `[run][row][260]`; the dense engine's grid merge folds every slice's records in slice order into
/// the attended rows. Answers the merged rows and each slice's records.
#[allow(clippy::too_many_lines)]
fn sliced_attention_on_card(
    context: &NativeContext,
    runner: &mut WhisperRunner<Gemma4Kernel>,
    (pool, cards): (&Pool, &PoolCards),
    slices: usize,
    queries: &[f32],
    rows: &[(usize, usize)],
    (reading, program): (Reading, Option<Gemma4Kernel>),
) -> (Vec<f32>, Vec<Vec<f32>>) {
    const RECORD: usize = 260;
    let q = buffer(context, &floats(queries));
    let width = reading.heads * reading.head;
    let runs = width / 256;
    let wave = rows.len();
    let tile = buffer(context, &vec![0_u8; wave.next_multiple_of(16) * width * 2]);
    let arena = reading.place.row as u64 * pool.arena_bytes();
    let place = PoolPlace {
        keys: cards.keys.va() + arena,
        values: cards.values.va() + arena,
        row_bytes: pool.row as u64 * 2,
        offset: reading.place.offset as u64,
        codes: false,
    };
    let base = crate::emitter::gemma4_program::tiled_attention(
        crate::emitter::gemma4_program::TiledShape {
            heads: reading.heads as u32,
            key_heads: reading.key_heads as u32,
            window: reading.window.map(|window| window as u32),
            row_halves: pool.row as u32,
        },
    )
    .expect("a program reads the shape");
    // (the one-card program the slices walk as: the shape's, or a decode form of it)
    let kernel = program
        .unwrap_or(base)
        .slice_program()
        .expect("a slice program of the shape");
    let entries = pool.entries.div_ceil(slices);
    let spread = buffer(context, &vec![0_u8; spread_region_bytes(reading) as usize]);
    let mut records = Vec::with_capacity(slices);
    let mut buffers = Vec::with_capacity(slices);
    for slice in 0..slices {
        // the slice's table: a seat's entry `t` its block `t · slices + slice` of the pool
        let table: Vec<u8> = (0..pool.table.len() / pool.entries)
            .flat_map(|seat| {
                (0..entries).map(move |entry| {
                    let block = entry * slices + slice;
                    if block < pool.entries {
                        pool.table[seat * pool.entries + block]
                    } else {
                        u32::MAX
                    }
                })
            })
            .flat_map(u32::to_le_bytes)
            .collect();
        let table = buffer(context, &table);
        let out = buffer(context, &floats(&vec![0.5_f32; runs * wave * RECORD]));
        let places: Vec<(u64, usize)> = rows
            .iter()
            .map(|(seat, position)| (table.va() + (seat * entries * 4) as u64, *position))
            .collect();
        let segments = super::gemma4::segments_of(&places);
        let row_bytes = (width * 4) as u64;
        let block: Vec<u8> = segments
            .iter()
            .flat_map(|segment| {
                TiledAttentionRecord::new(
                    out.va(),
                    q.va() + segment.row as u64 * row_bytes,
                    place,
                    segment.table,
                    segment.first,
                    segment.rows,
                )
                .and_then(|record| record.tiling(tile.va(), segment.row))
                .expect("a record")
                .bytes()
            })
            .collect();
        let block = buffer(context, &block);
        let widest = segments
            .iter()
            .map(|segment| segment.rows)
            .max()
            .unwrap_or(0);
        let slot = crate::emitter::gemma4_program::tiled_slot_tiles(kernel, widest as u32);
        run(
            runner,
            kernel,
            tiled_attention_workgroups(
                kernel,
                segments.len() as u32,
                slot,
                segments.last().map_or(0, |segment| segment.rows) as u32,
            ),
            &crate::emitter::gemma4_program::slice_attention_arguments(
                kernel,
                (block.va(), spread.va()),
                slot,
                (slice as u32, slices as u32, wave as u32),
            ),
        );
        records.push(out.read_f32(0, runs * wave * RECORD).expect("read"));
        buffers.push((out, table, block));
    }
    let merged = buffer(context, &floats(&vec![0.5_f32; wave * width]));
    let mut arguments = vec![(0, merged.va())];
    for (slice, (out, ..)) in buffers.iter().enumerate() {
        arguments.push((8 + 8 * slice, out.va()));
    }
    arguments.extend([
        (0x48, slices as u64),
        (0x4c, wave as u64),
        (0x50, runs as u64),
        (0x54, u64::from(std::f32::consts::LOG2_E.to_bits())),
    ]);
    let (merge, block) = dense_entry(&Dispatch {
        program: Program::AttentionGridMerge,
        barrier: true,
        workgroups: (wave * runs) as u32,
        arguments,
    })
    .expect("the merge's entry");
    run(runner, merge, (wave * runs) as u32, &block);
    (merged.read_f32(0, wave * width).expect("read"), records)
}

/// **The host's combine of every slice's records of each row and run** (`partition::combine_slice_records`), in the
/// merged rows' layout.
fn combined_on_host(records: &[Vec<f32>], wave: usize, runs: usize) -> Vec<f32> {
    use tenta_tensor_parallel::partition::{SliceRecord, combine_slice_records};
    let mut out = vec![0.0_f32; wave * runs * 256];
    for row in 0..wave {
        for run in 0..runs {
            let at = (run * wave + row) * 260;
            let slices: Vec<SliceRecord> = records
                .iter()
                .map(|record| SliceRecord {
                    accumulator: record[at..at + 256].to_vec(),
                    maximum: record[at + 256],
                    total: record[at + 257],
                })
                .collect();
            let combined =
                combine_slice_records(&slices, std::f32::consts::LOG2_E).expect("combined");
            out[(row * runs + run) * 256..][..256].copy_from_slice(&combined);
        }
    }
    out
}

/// **The slice programs and their merge answer the host's combine, the reference, and their own bits alone and in a
/// batch** (ADR-0049 amendment of 2026-12-12): on E2B's and the 12B's sliding and full layers, over two and four slices
/// of a pool whose seats' blocks lie shuffled, the merge of every slice's records against the host's combine of the
/// same records (its exponential and reciprocal the host's: within 2^-20 of the values' largest magnitude, the
/// differences counted), the merged rows against the `f64` reference within the tiled attention's bound, and each row
/// alone the bits it has inside the batch.
///
/// **Mutation caught.** A slice walking another slice's tiles (its true position from `t · s` without `c`), a window
/// start counted in positions rather than the slice's tiles, or a record at another run's place moves rows past the
/// reference's bound.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_slice_programs_merged_answer_the_host_combine_the_reference_and_their_bits_alone() {
    const TOLERANCE: f64 = 1.0 / (1 << 7) as f64;
    const COMBINE: f64 = 1.0 / (1 << 20) as f64;
    let context = attention_card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    let twelve = tenta_execution_artifact::gemma4_12b_block()
        .and_then(|block| block.model_shape())
        .expect("the 12B's shape");
    let twelve_rows = KvRows::of(&twelve).expect("the 12B's rows");
    let (e2b, e2b_rows) = layout(E2B.1, E2B.2, E2B.3, E2B.4);
    for (name, shape, rows, heads, read) in [
        ("e2b", &e2b, &e2b_rows, 8, &[0_usize, 4, 14, 19][..]),
        ("12b", &twelve, &twelve_rows, 16, &[0, 5, 46, 47][..]),
    ] {
        let pool = Pool::new(rows);
        let cards = PoolCards::new(&context, &pool);
        for &layer in read {
            let kv = shape.layer_kv(layer).expect("an attention layer");
            let reading = Reading {
                place: rows.place(layer).expect("a place"),
                heads,
                key_heads: kv.widths.kv_elements / kv.widths.head_dim,
                head: kv.widths.head_dim,
                window: kv.widths.window,
            };
            let width = heads * reading.head;
            let queries = attention_queries(ATTENTION_ROWS.len(), width, (layer * 13 + 5) as u64);
            let want = attention_reference(&pool, &queries, &ATTENTION_ROWS, reading);
            for slices in [2, 4] {
                let (merged, records) = sliced_attention_on_card(
                    &context,
                    &mut runner,
                    (&pool, &cards),
                    slices,
                    &queries,
                    &ATTENTION_ROWS,
                    (reading, None),
                );
                let host = combined_on_host(&records, ATTENTION_ROWS.len(), width / 256);
                let largest = host
                    .iter()
                    .fold(0.0_f32, |most, value| most.max(value.abs()));
                let combine_worst = merged
                    .iter()
                    .zip(&host)
                    .map(|(got, want)| f64::from((got - want).abs()))
                    .fold(0.0_f64, f64::max)
                    / f64::from(largest);
                let combine_differing = merged
                    .iter()
                    .zip(&host)
                    .filter(|(got, want)| got.to_bits() != want.to_bits())
                    .count();
                let worst = merged
                    .iter()
                    .zip(&want)
                    .map(|(got, want)| (f64::from(*got) - want).abs())
                    .fold(0.0_f64, f64::max)
                    / 0.8;
                let mut alone_differing = 0;
                for (row, place) in ATTENTION_ROWS.iter().enumerate() {
                    let (alone, _) = sliced_attention_on_card(
                        &context,
                        &mut runner,
                        (&pool, &cards),
                        slices,
                        &queries[row * width..(row + 1) * width],
                        &[*place],
                        (reading, None),
                    );
                    alone_differing += alone
                        .iter()
                        .zip(&merged[row * width..(row + 1) * width])
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                }
                println!(
                    "gemma4_sliced_attention {name} layer={layer} head={} window={:?} slices={slices} \
                     rows={} worst_relative={worst:.3e} combine_relative={combine_worst:.3e} \
                     combine_differing={combine_differing}/{} alone_against_batch={alone_differing}",
                    reading.head,
                    reading.window,
                    ATTENTION_ROWS.len(),
                    merged.len()
                );
                assert!(
                    worst <= TOLERANCE,
                    "{name} layer {layer} slices {slices}: worst {worst:e}"
                );
                assert!(
                    combine_worst <= COMBINE,
                    "{name} layer {layer} slices {slices}: combine {combine_worst:e}"
                );
                assert_eq!(alone_differing, 0, "{name} layer {layer} slices {slices}");
            }
        }
    }
}

/// **The slices' decode programs answer one row's bits in each form, the reference and their bits alone** (ADR-0049
/// amendment of 2026-12-12): on E2B's and the 12B's full layers over two and four slices of a pool of 41,600 positions, a
/// decode word's lone rows of three seats (below the deep walk's depth in the slice's tiles and past it) and a verify
/// block of seven rows, walked by the per-head form, the head-rows form and the spread form of the deep walk over the
/// slice's own tiles, beside a short request's block of six rows below sixteen positions (no tile on any slice but the
/// first, the spread form's every unit with no range there): the three merged answers bit for bit one another, within the tiled bound of the `f64` reference,
/// within 2^-20 of the host's combine of the same records, and each lone row alone the bits it has in the word.
///
/// **Mutation caught.** A head-rows record at its tile's first head's run rather than its row's own, or a slice's deep
/// walk counting its depth in positions where its tiles are counted, moves rows past the bound or between the forms; a
/// slice whose units all end where it holds no tile of a row writes no record, and the merge folds what lay there.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_slices_decode_forms_answer_one_rows_bits_the_reference_and_their_bits_alone() {
    const TOLERANCE: f64 = 1.0 / (1 << 7) as f64;
    const COMBINE: f64 = 1.0 / (1 << 20) as f64;
    let context = attention_card();
    let mut runner = WhisperRunner::<Gemma4Kernel>::open(&context).expect("the runner");
    for (name, heads, row, forms) in [
        (
            "e2b",
            8,
            512,
            [
                Gemma4Kernel::AttentionTiledFullDeep,
                Gemma4Kernel::AttentionHeadRowsFullDeep,
                Gemma4Kernel::AttentionHeadRowsSpreadFullDeep,
            ],
        ),
        (
            "12b",
            16,
            2048,
            [
                Gemma4Kernel::AttentionTiledFullQ16Kv1Deep,
                Gemma4Kernel::AttentionHeadRowsFullQ16Kv1Deep,
                Gemma4Kernel::AttentionHeadRowsSpreadFullQ16Kv1Deep,
            ],
        ),
    ] {
        let pool = Pool::of_arenas(1, row, 3100, &[130, 316, 2600], 2600);
        let cards = PoolCards::new(&context, &pool);
        let reading = Reading {
            place: RowPlace {
                row: 0,
                offset: 0,
                width: 256,
            },
            heads,
            key_heads: 1,
            head: 512,
            window: None,
        };
        let width = heads * 512;
        // (lone decode rows of three seats, a verify block of seven rows of the third, and a short request's block of
        // six rows below sixteen positions, which every slice past the first holds no tile of: its record there is still
        // the slice's to write, the empty one)
        let lone = [(0, 2047), (1, 5000), (2, 41_599)];
        let rows: Vec<(usize, usize)> = lone
            .into_iter()
            .chain((30_000..30_007).map(|position| (2, position)))
            .chain((10..16).map(|position| (1, position)))
            .collect();
        let queries = attention_queries(rows.len(), width, 71);
        let want = attention_reference(&pool, &queries, &rows, reading);
        for slices in [2, 4] {
            let answers: Vec<(Vec<f32>, Vec<Vec<f32>>)> = forms
                .iter()
                .map(|&form| {
                    sliced_attention_on_card(
                        &context,
                        &mut runner,
                        (&pool, &cards),
                        slices,
                        &queries,
                        &rows,
                        (reading, Some(form)),
                    )
                })
                .collect();
            let (merged, records) = &answers[0];
            let forms_differing: Vec<usize> = answers[1..]
                .iter()
                .map(|(other, _)| {
                    other
                        .iter()
                        .zip(merged)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count()
                })
                .collect();
            let host = combined_on_host(records, rows.len(), width / 256);
            let largest = host
                .iter()
                .fold(0.0_f32, |most, value| most.max(value.abs()));
            let combine_worst = merged
                .iter()
                .zip(&host)
                .map(|(got, want)| f64::from((got - want).abs()))
                .fold(0.0_f64, f64::max)
                / f64::from(largest);
            let worst = merged
                .iter()
                .zip(&want)
                .map(|(got, want)| (f64::from(*got) - want).abs())
                .fold(0.0_f64, f64::max)
                / 0.8;
            let mut alone_differing = 0;
            for (at, place) in lone.iter().enumerate() {
                for &form in &forms {
                    let (alone, _) = sliced_attention_on_card(
                        &context,
                        &mut runner,
                        (&pool, &cards),
                        slices,
                        &queries[at * width..(at + 1) * width],
                        &[*place],
                        (reading, Some(form)),
                    );
                    alone_differing += alone
                        .iter()
                        .zip(&merged[at * width..(at + 1) * width])
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                }
            }
            println!(
                "gemma4_sliced_decode {name} slices={slices} rows={} worst_relative={worst:.3e} \
                 combine_relative={combine_worst:.3e} forms_differing={forms_differing:?} \
                 alone_against_batch={alone_differing}",
                rows.len()
            );
            assert!(
                worst <= TOLERANCE,
                "{name} slices {slices}: worst {worst:e}"
            );
            assert!(
                combine_worst <= COMBINE,
                "{name} slices {slices}: combine {combine_worst:e}"
            );
            assert_eq!(forms_differing, vec![0, 0], "{name} slices {slices}");
            assert_eq!(alone_differing, 0, "{name} slices {slices}");
        }
    }
}
