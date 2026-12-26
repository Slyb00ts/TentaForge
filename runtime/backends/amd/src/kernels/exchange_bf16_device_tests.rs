// =============================================================================
// File: exchange_bf16_device_tests.rs
// Description: Card tests of the AMD tensor pair's BF16 exchange (TF-P02-104, owner decision of
//              2026-11-08) against its definition restated on the CPU: every mirrored MXFP4 product
//              stores the BF16 values of its own rows into the other card at widths 1, 16, 32, 64
//              and 256 with real rows below the width, the copy road packs the same values, and the
//              sum and the normalization that folds it add bf16(own) + received in f32.
//              Every test opens /dev/kfd and is ignored.
// Example: cargo test -p tenta-backend-amd --release --lib exchange_bf16_device_tests -- --ignored --test-threads=1 --nocapture
// =============================================================================

//! **The definition** ([`bf16_bits`]): a value's bits plus `0x7fff` plus its seventeenth bit, the
//! high half of that sum — the BF16 nearest the value, ties to even, past the largest finite value
//! the infinity of its sign — and `0x7fc0` for every NaN. A pair's sum is
//! `residual + (bf16(own) + received)` in `f32`, the received value the other card's `bf16(own)`,
//! so both cards add the same two operands and hold one sum. Every `f32` addition is the decoder
//! programs' own, whose descriptors flush single-precision denormals (`FLOAT_DENORM_MODE_32 = 0`):
//! a subnormal operand and a subnormal result are zeros of their sign ([`add`]). A BF16 value can be
//! subnormal (a partial below `2^-126` keeps its BF16 bits through the integer rounding); the sum
//! flushes it, deterministically and the same in every batch, as the `f32` exchange's sum always has.

use crate::kernels::gemm::{half_bits, reference_half_activation_tile};
use crate::kernels::product::{
    CutLevels, Product, canonical_depth, canonical_word, cut, matrix_product,
    matrix_product_mirrored,
};
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::qwen::{
    DispatchRunner, ElementwiseOp, GEMM_MXFP4_MIRROR_ARGUMENT, GEMM_MXFP4_MIRROR_BF16,
    GEMM_MXFP4_SPLIT_ARGUMENT, OPERAND_B_SHIFT, OPERAND_ROUNDED, OPERAND_STORED,
    RMS_EXCHANGE_FORMS, elementwise_flat, norm_arguments,
};
use crate::kernels::resident::{Kind, Plane, kernel_block_bytes};
use crate::memory::MemoryBuffer;
use tenta_core_types::encoding_code::{MXFP4_RESIDENT, MXFP4_SOURCE};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{ResidentMetadataSource, write_resident_tensor};

/// The hidden width of the 27B: the rows every exchanged product answers.
const HIDDEN: usize = 5_120;

/// **The BF16 exchange's rounding, restated**: the BF16 value nearest `value`, ties to even, as
/// its sixteen bits; `0x7fc0` for every NaN.
fn bf16_bits(value: f32) -> u16 {
    if value.is_nan() {
        return 0x7fc0;
    }
    let bits = value.to_bits();
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// The BF16 value of `value` as the `f32` the sum adds.
/// A subnormal as the zero of its sign, as the decoder programs read and write one.
fn flush(value: f32) -> f32 {
    if value.is_subnormal() {
        0.0_f32.copysign(value)
    } else {
        value
    }
}

/// **The decoder programs' `f32` addition**: subnormal operands and a subnormal result flushed.
fn add(a: f32, b: f32) -> f32 {
    flush(flush(a) + flush(b))
}

/// The exchange's sum of one element: `residual + (bf16(own) + received)`, every addition [`add`].
fn exchange_sum(residual: f32, own: f32, theirs: f32) -> f32 {
    add(residual, add(bf16_value(own), bf16_value(theirs)))
}

fn bf16_value(value: f32) -> f32 {
    f32::from_bits(u32::from(bf16_bits(value)) << 16)
}

/// A splitmix64 stream: the inputs are a function of their seeds alone.
struct Stir(u64);

impl Stir {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A value in `[-1, 1)`.
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / 16_777_216.0 - 0.5) * 2.0
    }

    /// `count` values of magnitudes from `2^-30` to `2^12` with exact ties of the rounding (low
    /// half `0x8000`, both parities of the bit above), values one step either side of a tie and
    /// zeros of both signs mixed in.
    fn values(&mut self, count: usize) -> Vec<f32> {
        (0..count)
            .map(|index| {
                let draw = self.next();
                let magnitude = 2f32.powi((draw % 43) as i32 - 30);
                let value = self.unit() * magnitude;
                let bits = value.to_bits();
                match index % 11 {
                    1 => f32::from_bits((bits & 0xffff_0000) | 0x8000),
                    2 => f32::from_bits((bits & 0xfffe_0000) | 0x0001_8000),
                    3 => f32::from_bits((bits & 0xffff_0000) | 0x7fff),
                    4 => f32::from_bits((bits & 0xffff_0000) | 0x8001),
                    5 if index % 2 == 0 => -0.0,
                    5 => 0.0,
                    _ => value,
                }
            })
            .collect()
    }
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| bf16_bits(*value).to_le_bytes())
        .collect()
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

fn upload(runner: &DispatchRunner, bytes: &[u8]) -> MemoryBuffer {
    let mut buffer = runner
        .allocate_device(bytes.len().max(4) as u64)
        .expect("allocated");
    buffer.write(0, bytes).expect("written");
    buffer
}

fn contents(buffer: &MemoryBuffer, bytes: usize) -> Vec<u8> {
    let mut read = vec![0u8; bytes];
    buffer.read(0, &mut read).expect("read back");
    read
}

/// Bytes two runs wrote differently, and the first place they did.
fn differing(name: &str, want: &[u8], got: &[u8]) -> usize {
    let count =
        want.iter().zip(got).filter(|(a, b)| a != b).count() + want.len().abs_diff(got.len());
    if let Some(first) = want.iter().zip(got).position(|(a, b)| a != b) {
        eprintln!(
            "exchange-bf16 {name}: {count} of {} bytes differ, the first at {first} ({:#04x} against {:#04x})",
            want.len(),
            want[first],
            got[first]
        );
    }
    count
}

fn hash(value: u8) -> ContentHash {
    ContentHash::new(
        SchemaId::of_source("tentaforge-model-source").expect("schema"),
        [value; 32],
    )
}

/// **A plane of `rows` by `columns` random MXFP4 codes** under scales the transcoder admits, laid
/// out as a load lays a converted file's plane out, on the card.
fn synthetic_plane(
    runner: &DispatchRunner,
    stir: &mut Stir,
    columns: usize,
) -> (Plane, MemoryBuffer) {
    let rows = HIDDEN;
    let row_bytes = columns / 32 * 17;
    let mut source = vec![0u8; rows * row_bytes];
    for block in source.chunks_mut(17) {
        block[0] = 117 + (stir.next() % 12) as u8;
        for byte in &mut block[1..] {
            *byte = stir.next() as u8;
        }
    }
    let stored = rows.next_multiple_of(128);
    let block = kernel_block_bytes(Kind::Mxfp4);
    let record = ResidentMetadataSource {
        name: "exchange.weight".to_owned(),
        source_artifact_hash: hash(1),
        source_byte_offset: 0,
        source_byte_length: (rows * row_bytes) as u64,
        source_dimensions: vec![columns as u64, rows as u64],
        source_encoding: MXFP4_SOURCE,
        source_content_hash: hash(2),
        destination_span: 0,
        destination_offset: 0,
        destination_length: (stored * columns / 256 * block) as u64,
        destination_rows: stored as u32,
        destination_columns: columns as u32,
        destination_groups: rows.div_ceil(32) as u32,
        destination_encoding: MXFP4_RESIDENT,
        destination_group_shift: 5,
        destination_row_padding: (stored - rows) as u32,
        destination_block_bytes: block as u32,
        destination_alignment: 256,
    };
    let mut resident = vec![0u8; record.destination_length as usize];
    write_resident_tensor(&record, &source, &mut resident).expect("the plane is transcoded");
    let plane = Plane {
        offset: 0,
        scales: 0,
        rows: stored,
        groups: rows.div_ceil(32),
        columns,
        kind: Kind::Mxfp4,
        bytes: resident.len(),
        block_bytes: block,
        group_shift: 5,
        tensor_scale: 1.0,
    };
    (plane, upload(runner, &resident))
}

/// The activation a product of `width` tokens reads: the single token's flat row at a width of
/// one, else the lane-major tile of `width` tokens.
fn activation(stir: &mut Stir, width: usize, columns: usize) -> Vec<u8> {
    const ORDER: [usize; 8] = [0, 2, 1, 3, 4, 6, 5, 7];
    let tokens: Vec<Vec<f32>> = (0..width)
        .map(|_| (0..columns).map(|_| stir.unit()).collect())
        .collect();
    if width > 1 {
        return reference_half_activation_tile(&tokens, columns).expect("a tile of whole groups");
    }
    let mut bytes = vec![0u8; columns * 2];
    for (column, value) in tokens[0].iter().enumerate() {
        let offset = column / 16 * 32 + (column % 16) / 8 * 16 + ORDER[column % 8] * 2;
        bytes[offset..offset + 2].copy_from_slice(&half_bits(*value).to_le_bytes());
    }
    bytes
}

/// **Every mirrored MXFP4 product stores into the other card the BF16 values of the rows it keeps
/// in `f32`** (TF-P02-104): the single-token form at one row, the sixteen-token tile at 16 and 32
/// (one and two token tiles), the streamed 64-token product and the 256-token prompt product, with
/// real rows below the width, each card's share cut at the canonical depth as the pair cuts it.
/// The product's own output is held byte for byte to the same dispatch with no mirror, and the
/// mirror to `bf16_bits` of those rows for the real tokens and the sentinel past them.
///
/// **Mutation caught:** a value truncated instead of rounded, a tie rounded away from even, two
/// values of a word swapped, the mirror at the `f32` offset, a padding token mirrored, the own rows
/// rounded (the sum would round them twice and the `f32` readers read BF16), or the cut changed.
#[test]
#[ignore = "opens /dev/kfd"]
fn every_mirrored_product_stores_the_bf16_values_of_its_rows() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let columns = 2_048;
    let mut stir = Stir(0x00bf_1600);
    let (plane, weights) = synthetic_plane(&runner, &mut stir, columns);
    const SENTINEL: u8 = 0xa5;
    let steps = columns / 256;
    let word = canonical_word(2 * steps, &(0..steps), canonical_depth()).expect("a pair's share");
    let mut total = 0;
    for (width, real, program) in [
        (1usize, 1usize, Program::Mxfp4GemmF16T1),
        (16, 1, Program::Mxfp4GemmF16T16),
        (16, 5, Program::Mxfp4GemmF16T16),
        (16, 16, Program::Mxfp4GemmF16T16),
        (32, 9, Program::Mxfp4GemmF16T16),
        (32, 17, Program::Mxfp4GemmF16T16),
        (32, 29, Program::Mxfp4GemmF16T16),
        (64, 33, Program::Mxfp4GemmF16T64),
        (64, 64, Program::Mxfp4GemmF16T64),
        (256, 200, Program::Mxfp4GemmF16T256),
        (256, 256, Program::Mxfp4GemmF16T256),
    ] {
        let count = width.max(16) * HIDDEN;
        let input = upload(&runner, &activation(&mut stir, width, columns));
        let levels: Vec<MemoryBuffer> = (0..2)
            .map(|_| runner.allocate_device((count * 4) as u64).expect("a level"))
            .collect();
        let levels = CutLevels {
            one: levels[0].va(),
            two: levels[1].va(),
            bytes: (count * 4) as u64,
        };
        let product = |output: u64| {
            let made = Product {
                plane,
                weights: weights.va(),
                scales: 0,
                output,
                activation: input.va(),
                tokens: width,
                residual: 0,
                accumulate: false,
                narrow_long: false,
            };
            let mut dispatch = if width <= 32 {
                matrix_product_mirrored(made)
            } else {
                matrix_product(made).expect("whole tiles")
            };
            cut(&mut dispatch, &plane, word, levels).expect("the share is cut");
            dispatch
        };
        let name = format!("width={width} real={real}");
        let plain = upload(&runner, &vec![SENTINEL; count * 4]);
        let unmirrored = product(plain.va());
        assert_eq!(unmirrored.program, program, "{name}: the pass's program");
        runner.submit(&[unmirrored]).expect("submitted");
        let want = contents(&plain, count * 4);
        let own = upload(&runner, &vec![SENTINEL; count * 4]);
        let mirror = upload(&runner, &vec![SENTINEL; count * 2]);
        let mut mirrored = product(own.va());
        for (at, value) in mirrored.arguments.iter_mut().rev() {
            if *at == GEMM_MXFP4_SPLIT_ARGUMENT {
                *value = (*value & 0xffff_ffff) | ((real as u64 | GEMM_MXFP4_MIRROR_BF16) << 32);
                break;
            }
        }
        mirrored
            .arguments
            .push((GEMM_MXFP4_MIRROR_ARGUMENT, mirror.va()));
        runner.submit(&[mirrored]).expect("submitted");
        total += differing(&format!("{name} own"), &want, &contents(&own, count * 4));
        let mut expected = bf16_bytes(&floats(&want[..real * HIDDEN * 4]));
        expected.resize(count * 2, SENTINEL);
        total += differing(
            &format!("{name} mirror"),
            &expected,
            &contents(&mirror, count * 2),
        );
        let written = want[..real * HIDDEN * 4]
            .chunks(4)
            .filter(|value| value.iter().any(|byte| *byte != SENTINEL))
            .count();
        assert!(
            written * 2 > real * HIDDEN,
            "{name}: the product wrote its rows ({written})"
        );
        println!("exchange-bf16 product {name} program={program:?} written={written}");
    }
    assert_eq!(total, 0, "every byte of every output and every mirror");
}

/// **The sums of every operand form, the copy road's packing and the folded normalization follow
/// the definition** (TF-P02-104, the exchange of every group size): `Add` and `AddAdd` read each
/// operand in the form their exchange word names — `f32`, `f32` rounded to BF16 (a card's own
/// partial), or stored BF16 values (a peer's) — for every pairing a rank tree meets, so the pair's
/// sum `residual + (bf16(own) + received)` on its first card (`ROUNDED, STORED`) and on its second
/// (`STORED, ROUNDED`, the tree's leaf order) answer the same bits; with ties, values beside them,
/// the largest finite values (which round to infinity), infinities, NaNs of both signs, zeros of both
/// signs and a tie whose BF16 value is subnormal (which the sum flushes) among the operands;
/// `PackBf16` writes `bf16_bits` of every value; and a hidden-state normalization that folds the
/// sum (`RMS_EXCHANGE_FORMS` with the same forms) writes the stream, the normalized rows and the
/// half form the sum and the normalization write apart, at one row and in passes of 16 and 32 rows
/// with fewer real ones.
///
/// **Mutation caught:** an own partial not rounded (the cards would hold different sums), a stored
/// value read at the `f32` offset, the two form fields swapped, the residual added before the two
/// partials, a NaN kept with its payload, or the fold reading a stored partial as `f32` rows.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_bf16_sum_and_pack_follow_the_definition() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let mut stir = Stir(0x00bf_1601);
    let count = 3 * HIDDEN;
    let mut own = stir.values(count);
    let mut received = stir.values(count);
    let residual = stir.values(count);
    for (at, value) in [
        (0, f32::MAX),
        (1, -f32::MAX),
        (2, f32::INFINITY),
        (3, f32::NEG_INFINITY),
        (4, f32::NAN),
        (5, f32::from_bits(0xffc1_2345)),
        (6, f32::from_bits(0x7f80_0001)),
        (7, f32::from_bits(0x7f7f_8000)),
        (8, f32::from_bits(0x0000_8000)),
        (9, f32::from_bits(0x8001_8000)),
        (10, -0.0),
        (11, 0.0),
    ] {
        own[at] = value;
        received[count - 1 - at] = value;
    }
    // both partials as `f32` rows and as the BF16 values a mirror or a pack leaves
    let (own_buffer, received_buffer) = (
        upload(&runner, &bytes_of(&own)),
        upload(&runner, &bytes_of(&received)),
    );
    let (own_stored, received_stored) = (
        upload(&runner, &bf16_bytes(&own)),
        upload(&runner, &bf16_bytes(&received)),
    );
    let mut total = 0;
    let read = |form: u64, value: f32| match form {
        0 => value,
        _ => bf16_value(value),
    };
    let elementwise = |out: u64, a: u64, b: u64, c: u64, op: ElementwiseOp, forms: u64| {
        let mut arguments = elementwise_flat(out, a, b, c, count, op);
        arguments.push((crate::kernels::qwen::ELEMENTWISE_EXCHANGE_ARGUMENT, forms));
        Dispatch {
            program: Program::Elementwise,
            barrier: true,
            workgroups: count.div_ceil(256) as u32,
            arguments,
        }
    };
    let mut pair_sums = Vec::new();
    for op in [ElementwiseOp::Add, ElementwiseOp::AddAdd] {
        for (a_form, b_form, first) in [
            (OPERAND_ROUNDED, OPERAND_STORED, true),
            (OPERAND_STORED, OPERAND_ROUNDED, false),
            (OPERAND_STORED, OPERAND_STORED, true),
            (0, OPERAND_STORED, true),
            (OPERAND_STORED, 0, false),
            (0, 0, true),
        ] {
            // the pair's second card reads its own (here: `own`) as the tree's right leaf
            let pick = |form: u64, stored: &MemoryBuffer, plain: &MemoryBuffer| {
                if form == OPERAND_STORED {
                    stored.va()
                } else {
                    plain.va()
                }
            };
            let (a, b, a_values, b_values) = if first {
                (
                    pick(a_form, &own_stored, &own_buffer),
                    pick(b_form, &received_stored, &received_buffer),
                    &own,
                    &received,
                )
            } else {
                (
                    pick(a_form, &received_stored, &received_buffer),
                    pick(b_form, &own_stored, &own_buffer),
                    &received,
                    &own,
                )
            };
            let stream = upload(&runner, &bytes_of(&residual));
            runner
                .submit(&[elementwise(
                    stream.va(),
                    a,
                    b,
                    stream.va(),
                    op,
                    a_form | (b_form << OPERAND_B_SHIFT),
                )])
                .expect("submitted");
            let want: Vec<f32> = (0..count)
                .map(|index| {
                    let sum = add(read(a_form, a_values[index]), read(b_form, b_values[index]));
                    match op {
                        ElementwiseOp::Add => sum,
                        _ => add(residual[index], sum),
                    }
                })
                .collect();
            let got = contents(&stream, count * 4);
            total += differing(
                &format!("{op:?} forms {a_form},{b_form}"),
                &bytes_of(&want),
                &got,
            );
            if op == ElementwiseOp::AddAdd
                && (a_form, b_form) != (OPERAND_STORED, OPERAND_STORED)
                && a_form + b_form == OPERAND_ROUNDED + OPERAND_STORED
            {
                pair_sums.push(got);
            }
        }
    }
    // the pair's sum: its definition, and the same bits on both of its cards
    let pair: Vec<f32> = (0..count)
        .map(|index| exchange_sum(residual[index], own[index], received[index]))
        .collect();
    assert_eq!(pair_sums.len(), 2, "both cards of the pair");
    total += differing("pair first card", &bytes_of(&pair), &pair_sums[0]);
    total += differing("pair second card", &pair_sums[0], &pair_sums[1]);
    let packed = upload(&runner, &vec![0xa5; count * 2]);
    runner
        .submit(&[elementwise(
            packed.va(),
            received_buffer.va(),
            received_buffer.va(),
            0,
            ElementwiseOp::PackBf16,
            0,
        )])
        .expect("submitted");
    total += differing(
        "pack",
        &bf16_bytes(&received),
        &contents(&packed, count * 2),
    );

    // the folded normalization against the sum and the normalization apart, finite rows
    let weight = upload(&runner, &bytes_of(&stir.values(HIDDEN)));
    for (width, real) in [
        (1usize, 1usize),
        (16, 1),
        (16, 5),
        (16, 16),
        (32, 17),
        (32, 32),
    ] {
        let elements = width * HIDDEN;
        let (residual, own, received) = (
            stir.values(elements),
            stir.values(elements),
            stir.values(elements),
        );
        // the pair's first card's forms (its own partial first) and its second's (the tree's
        // leaf order: the other card's stored values first)
        for second in [false, true] {
            let forms = if second {
                OPERAND_STORED | (OPERAND_ROUNDED << OPERAND_B_SHIFT)
            } else {
                OPERAND_ROUNDED | (OPERAND_STORED << OPERAND_B_SHIFT)
            };
            let run = |runner: &mut DispatchRunner, folded: bool| {
                let stream = upload(runner, &bytes_of(&residual));
                let mine = upload(runner, &bytes_of(&own));
                let theirs = upload(runner, &bf16_bytes(&received));
                let (a, b) = if second {
                    (theirs.va(), mine.va())
                } else {
                    (mine.va(), theirs.va())
                };
                let normed = runner
                    .allocate_device((elements * 4) as u64)
                    .expect("normed");
                let half = runner.allocate_device((elements * 2) as u64).expect("half");
                let mut norm = Dispatch {
                    program: Program::RmsRow,
                    barrier: true,
                    workgroups: width as u32,
                    arguments: norm_arguments(
                        normed.va(),
                        stream.va(),
                        weight.va(),
                        HIDDEN,
                        1e-6,
                        1.0 / HIDDEN as f32,
                        0,
                        0,
                        0,
                        0,
                        half.va(),
                        0,
                    ),
                };
                let mut plan = Vec::new();
                if folded {
                    norm.arguments.push((80, a));
                    norm.arguments.push((88, b));
                    norm.arguments
                        .push((96, real as u64 | ((RMS_EXCHANGE_FORMS | forms) << 32)));
                } else {
                    let mut arguments = elementwise_flat(
                        stream.va(),
                        a,
                        b,
                        stream.va(),
                        real * HIDDEN,
                        ElementwiseOp::AddAdd,
                    );
                    arguments.push((crate::kernels::qwen::ELEMENTWISE_EXCHANGE_ARGUMENT, forms));
                    plan.push(Dispatch {
                        program: Program::Elementwise,
                        barrier: true,
                        workgroups: (real * HIDDEN).div_ceil(256) as u32,
                        arguments,
                    });
                }
                plan.push(norm);
                runner.submit(&plan).expect("submitted");
                (
                    contents(&stream, elements * 4),
                    contents(&normed, elements * 4),
                    contents(&half, elements * 2),
                )
            };
            let apart = run(&mut runner, false);
            let folded = run(&mut runner, true);
            let name = format!("fold width={width} real={real} second={second}");
            total += differing(&format!("{name} stream"), &apart.0, &folded.0);
            total += differing(&format!("{name} normed"), &apart.1, &folded.1);
            total += differing(&format!("{name} half"), &apart.2, &folded.2);
            let summed: Vec<f32> = (0..real * HIDDEN)
                .map(|index| exchange_sum(residual[index], own[index], received[index]))
                .collect();
            total += differing(
                &format!("{name} definition"),
                &bytes_of(&summed),
                &folded.0[..real * HIDDEN * 4],
            );
            println!("exchange-bf16 {name}");
        }
    }
    assert_eq!(
        total, 0,
        "every byte the definition, the sum and the norm write"
    );
}

/// **`DspineRankSum` is the rank tree** (TF-P02-104, one exchange road): the DSpine split drafter's
/// exchange sum over 1 to 8, 11 and 16 ranks' slots, BF16 and `f32`, equals the host's
/// [`super::dspine::group_sum`] (`partition::rank_tree_sum` over each element's widened leaves) for
/// 4,096 values holding NaNs, both zeros, infinities and values whose sum order shows in the bits;
/// the pair's and three ranks' trees are rank order, as the kernel answered before.
///
/// **Mutation caught:** the tree split at the lower middle, the leaves summed in rank order (four
/// ranks on), a rank's slot read at another stride, or a BF16 slot read at the `f32` offset.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_dspine_rank_sum_is_the_rank_tree() {
    use crate::kernels::dspine::RANK_SUM_ELEMENTS;
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let mut stir = Stir(0x00d5_0001);
    let count = 4 * RANK_SUM_ELEMENTS;
    let mut total = 0;
    for bf16 in [true, false] {
        for ranks in [1_usize, 2, 3, 4, 5, 6, 7, 8, 11, 16] {
            let partials: Vec<Vec<f32>> = (0..ranks)
                .map(|rank| {
                    let mut values = stir.values(count);
                    // values whose order of addition shows: a large pair that cancels
                    for at in (0..count).step_by(7) {
                        values[at] = match rank % 4 {
                            0 => 1.0,
                            1 => 0.0,
                            2 => 1.0e8,
                            _ => -1.0e8,
                        };
                    }
                    values[rank % count] = f32::NAN;
                    values[(rank + 11) % count] = -0.0;
                    values[(rank + 13) % count] = f32::INFINITY;
                    values
                })
                .collect();
            let stride = if bf16 { count * 2 } else { count * 4 };
            let mut slots = Vec::with_capacity(stride * ranks);
            for partial in &partials {
                slots.extend(if bf16 {
                    bf16_bytes(partial)
                } else {
                    bytes_of(partial)
                });
            }
            let slots = upload(&runner, &slots);
            let out = upload(&runner, &vec![0xa5; count * 4]);
            runner
                .submit(&[Dispatch {
                    program: Program::DspineRankSum,
                    barrier: true,
                    workgroups: (count / RANK_SUM_ELEMENTS) as u32,
                    arguments: vec![
                        (0, out.va()),
                        (8, slots.va()),
                        (16, count as u64 | ((stride as u64) << 32)),
                        (24, ranks as u64 | (u64::from(bf16) << 32)),
                    ],
                }])
                .expect("submitted");
            let want = super::dspine::group_sum(&partials, bf16);
            let differ = differing(
                &format!("rank sum ranks={ranks} bf16={bf16}"),
                &bytes_of(&want),
                &contents(&out, count * 4),
            );
            println!("dspine-rank-sum ranks={ranks} bf16={bf16} differing={differ}");
            total += differ;
        }
    }
    assert_eq!(total, 0, "every rank sum is the host's rank tree");
}
