// =============================================================================
// File: flat_rows_device_tests.rs
// Description: Card tests of the flat rows of a batched step (TF-P02-104, FLAT_ROWS_MOST): the
//              single-token MXFP4 and BF16 products told their rows answer every row the bits the
//              sixteen-token tile and the one-row product answer it, on every resident plane shape
//              of the Qwen3.8 27B W4A4 file, whole and as a pair card's share, and on its BF16 head;
//              the flat conversion with its quantization folded in and the gate's flat rows write
//              every byte the programs they stand for write. Every test opens /dev/kfd and is
//              ignored.
// Example: cargo test -p tenta-backend-amd --release --lib flat_rows_device_tests -- --ignored --test-threads=1 --nocapture
// =============================================================================

//! **Why the flat rows may be chosen by the step's row count** (owner rule of 2026-11-04: a kernel is
//! chosen by row count only where both kernels are asserted to give a row the same bits). A batched
//! step of one to [`FLAT_ROWS_MOST`] rows runs its products in the single-token form over its rows
//! (`flat_row_products`) and the steps past that in the sixteen-token tile; a single step runs the
//! one-row form. These tests hold, for every row, the three to one another bit for bit, through the
//! production rewrite itself (the tile's dispatch is built, then rewritten), with the mirror the
//! pair's exchanged products write.

use super::*;
use crate::kernels::product::{Product, matrix_product};
use crate::kernels::qwen::DispatchRunner;
use crate::memory::MemoryBuffer;
use tenta_core_types::encoding_code::{BF16_RESIDENT, MXFP4_RESIDENT, MXFP4_SOURCE};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{ResidentMetadataSource, write_resident_tensor};
use tenta_reference::gguf::{ReferenceGguf, ReferenceQuantization};

fn model_file() -> &'static str {
    tenta_test_models::path("bench/qwen38-27b-mxfp4-w4a4.gguf")
}

/// The rows a flat step carries that these tests take: one, the powers of two and the odd counts
/// between them.
const ROWS: [usize; 6] = [1, 2, 3, 4, 7, 8];

fn pseudo_random(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 2_003) as f32 - 1_001.0) / 512.0
}

fn hash(value: u8) -> ContentHash {
    ContentHash::new(
        SchemaId::of_source("tentaforge-model-source").expect("schema"),
        [value; 32],
    )
}

/// The record a load gives an interleaved plane of `rows` real rows, padded to 128.
fn record(source_encoding: u32, columns: usize, rows: usize) -> ResidentMetadataSource {
    let (destination, block, source_row) = if source_encoding == MXFP4_SOURCE {
        (MXFP4_RESIDENT, 136, columns / 32 * 17)
    } else {
        (BF16_RESIDENT, 512, columns * 2)
    };
    let stored = rows.next_multiple_of(128);
    ResidentMetadataSource {
        name: "flat-rows.weight".to_owned(),
        source_artifact_hash: hash(1),
        source_byte_offset: 0,
        source_byte_length: (rows * source_row) as u64,
        source_dimensions: vec![columns as u64, rows as u64],
        source_encoding,
        source_content_hash: hash(2),
        destination_span: 0,
        destination_offset: 0,
        destination_length: (stored * columns / 256 * block) as u64,
        destination_rows: stored as u32,
        destination_columns: columns as u32,
        destination_groups: rows.div_ceil(32) as u32,
        destination_encoding: destination,
        destination_group_shift: 5,
        destination_row_padding: (stored - rows) as u32,
        destination_block_bytes: block as u32,
        destination_alignment: 256,
    }
}

/// The first `rows` rows of `name` laid out resident, and with `halve` a pair card's first
/// contraction half of them (as a pair's card holds `ffn_down`, `ssm_out` and `attn_output`).
fn resident(model: &ReferenceGguf, name: &str, rows: usize, halve: bool) -> (Plane, Vec<u8>) {
    let tensor = model.tensor(name).expect("the tensor");
    let columns = tensor.columns().expect("columns");
    let rows = tensor.rows().expect("rows").min(rows);
    let source = model.read_rows(tensor, 0, rows).expect("its rows");
    let (kind, encoding) = match tensor.quantization {
        ReferenceQuantization::Mxfp4 => (Kind::Mxfp4, MXFP4_SOURCE),
        ReferenceQuantization::Bf16 => (Kind::Bf16, 1),
        other => panic!("{name} is {other:?}"),
    };
    let layout = record(encoding, columns, rows);
    let mut bytes = vec![0u8; layout.destination_length as usize];
    write_resident_tensor(&layout, &source, &mut bytes).expect("resident");
    let plane = Plane {
        offset: 0,
        scales: 0,
        rows: rows.next_multiple_of(128),
        groups: rows.div_ceil(32),
        columns,
        kind,
        bytes: bytes.len(),
        block_bytes: crate::kernels::resident::kernel_block_bytes(kind),
        group_shift: 5,
        tensor_scale: 1.0,
    };
    if !halve {
        return (plane, bytes);
    }
    let share = crate::kernels::split::contraction_share(
        &bytes,
        plane.rows,
        columns,
        plane.block_bytes,
        crate::kernels::split::rank_steps(columns, 0, 2).expect("the steps"),
    )
    .expect("the share");
    (
        Plane {
            columns: columns / 2,
            bytes: share.len(),
            ..plane
        },
        share,
    )
}

/// A token's activation as the W4A4 profile hands it to a product: half precision, then quantized
/// MXFP4 per 32 by Quark's rule (exact in half precision).
fn quantized_token(seed: u64, columns: usize) -> Vec<f32> {
    use crate::kernels::gemm::{half_bits, half_value};
    let mut values: Vec<f32> = (0..columns)
        .map(|index| half_value(half_bits(pseudo_random(seed, index))))
        .collect();
    for block in values.chunks_mut(32) {
        tenta_reference::mxfp4::quark_mxfp4_qdq(block);
    }
    for value in &mut values {
        *value = half_value(half_bits(*value));
    }
    values
}

/// The single token's half-precision layout of one row.
fn flat_activation(values: &[f32]) -> Vec<u8> {
    const ORDER: [usize; 8] = [0, 2, 1, 3, 4, 6, 5, 7];
    let mut bytes = vec![0u8; values.len() * 2];
    for (column, value) in values.iter().enumerate() {
        let offset = (column / 16) * 32 + (column % 16 / 8) * 16 + ORDER[column % 8] * 2;
        bytes[offset..offset + 2]
            .copy_from_slice(&crate::kernels::gemm::half_bits(*value).to_le_bytes());
    }
    bytes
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

fn product(plane: Plane, weights: u64, output: u64, activation: u64, tokens: usize) -> Dispatch {
    matrix_product(Product {
        plane,
        weights,
        scales: 0,
        output,
        activation,
        tokens,
        residual: 0,
        accumulate: false,
        narrow_long: false,
    })
    .expect("a product")
}

/// Bytes two answers hold differently, named.
fn differing(name: &str, want: &[u8], got: &[u8]) -> usize {
    let count = want.iter().zip(got).filter(|(a, b)| a != b).count();
    if count > 0 {
        eprintln!("flat-rows {name}: {count} of {} bytes differ", want.len());
    }
    count
}

/// **Every row of the single-token form over `rows` rows is the sixteen-token tile's row and the
/// one-row product's row**, on one plane: the tile's dispatch over the pass's tile (the rows, the last
/// one again to sixteen) and its mirror, rewritten by [`flat_row_products`] over the same rows in the
/// flat layout, and the one-row product of each row alone. Answers the differing bytes.
fn rows_agree(
    runner: &mut DispatchRunner,
    name: &str,
    plane: Plane,
    weights: &MemoryBuffer,
) -> usize {
    let columns = plane.columns;
    let row_bytes = plane.rows * 4;
    let mut total = 0;
    for rows in ROWS {
        let values: Vec<Vec<f32>> = (0..rows)
            .map(|row| quantized_token(0x91 + 17 * row as u64 + plane.rows as u64, columns))
            .collect();
        let padded: Vec<Vec<f32>> = (0..16)
            .map(|row| values[row.min(rows - 1)].clone())
            .collect();
        let tile = upload(
            runner,
            &crate::kernels::gemm::reference_half_activation_tile(&padded, columns)
                .expect("the tile"),
        );
        let flat: Vec<u8> = values.iter().flat_map(|row| flat_activation(row)).collect();
        let flat = upload(runner, &flat);
        let tile_out = upload(runner, &vec![0u8; 16 * row_bytes]);
        let flat_out = upload(runner, &vec![0u8; 16 * row_bytes]);
        let tile_mirror = upload(runner, &vec![0u8; 16 * row_bytes]);
        let flat_mirror = upload(runner, &vec![0u8; 16 * row_bytes]);
        let mut tiled = product(plane, weights.va(), tile_out.va(), tile.va(), 16);
        tensor::mirror_rows(&mut tiled, tile_mirror.va(), rows);
        let mut single = product(plane, weights.va(), flat_out.va(), flat.va(), 16);
        tensor::mirror_rows(&mut single, flat_mirror.va(), rows);
        let mut rewritten = [single];
        flat_row_products(&mut rewritten, rows);
        let [single] = rewritten;
        assert_ne!(
            single.program, tiled.program,
            "{name}: the rewrite took the tile"
        );
        let programs = (tiled.program, single.program);
        runner.submit(&[tiled, single]).expect("the two forms");
        let real = rows * row_bytes;
        let want = contents(&tile_out, real);
        total += differing(
            &format!("{name} rows={rows} output"),
            &want,
            &contents(&flat_out, real),
        );
        total += differing(
            &format!("{name} rows={rows} mirror"),
            &contents(&tile_mirror, real),
            &contents(&flat_mirror, real),
        );
        // the rows past the flat form's are never written
        total += contents(&flat_out, 16 * row_bytes)[real..]
            .iter()
            .filter(|byte| **byte != 0)
            .count();
        for (row, values) in values.iter().enumerate() {
            let alone = upload(runner, &flat_activation(values));
            let one_out = upload(runner, &vec![0u8; row_bytes]);
            runner
                .submit(&[product(plane, weights.va(), one_out.va(), alone.va(), 1)])
                .expect("one row");
            total += differing(
                &format!("{name} rows={rows} row {row} alone"),
                &want[row * row_bytes..(row + 1) * row_bytes],
                &contents(&one_out, row_bytes),
            );
        }
        eprintln!("flat-rows {name} rows={rows} programs={programs:?} checked");
    }
    total
}

/// **The single-token MXFP4 form over one to eight flat rows answers every row the sixteen-token
/// tile's bits and the one-row product's**, mirror included, on every MXFP4 plane shape of the 27B:
/// a linear layer's and a full-attention layer's, each whole and as a pair card's share (the rows
/// half of `ffn_gate`, `ffn_up`, the projections of the mixer and of the queries, keys and values;
/// the contraction half of `ffn_down`, `ssm_out` and `attn_output`).
///
/// **Mutation caught:** a lane that loads another row than its column's, a column past the rows that
/// is written, a store mask that leaves a row out, the mirror's rows of the flat form, a grid that
/// covers fewer rows than the tile's, and the rewrite leaving the tile.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_flat_mxfp4_rows_answer_the_tiles_and_the_single_rows_bits() {
    let model = ReferenceGguf::open(model_file()).expect("the 27B");
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let mut total = 0;
    for (name, halve) in [
        ("blk.0.ffn_gate.weight", false),
        ("blk.0.ffn_up.weight", false),
        ("blk.0.ffn_down.weight", false),
        ("blk.0.ffn_down.weight", true),
        ("blk.0.attn_qkv.weight", false),
        ("blk.0.attn_gate.weight", false),
        ("blk.0.ssm_alpha.weight", false),
        ("blk.0.ssm_beta.weight", false),
        ("blk.0.ssm_out.weight", false),
        ("blk.0.ssm_out.weight", true),
        ("blk.3.attn_q.weight", false),
        ("blk.3.attn_k.weight", false),
        ("blk.3.attn_v.weight", false),
        ("blk.3.attn_output.weight", false),
        ("blk.3.attn_output.weight", true),
    ] {
        let Ok(tensor) = model.tensor(name) else {
            eprintln!("flat-rows {name}: not in the file");
            continue;
        };
        if !matches!(tensor.quantization, ReferenceQuantization::Mxfp4) {
            eprintln!(
                "flat-rows {name}: {:?}, not an MXFP4 plane",
                tensor.quantization
            );
            continue;
        }
        let (plane, bytes) = resident(&model, name, usize::MAX, halve);
        let weights = upload(&runner, &bytes);
        total += rows_agree(&mut runner, name, plane, &weights);
    }
    assert_eq!(
        total, 0,
        "the flat rows answer bits the tile and the single rows do not"
    );
}

/// **The single-token BF16 head over one to eight flat rows answers every row the sixteen-token
/// tile's bits and the one-row product's**, mirror included: the whole head and a pair card's half
/// of its rows (124,160).
///
/// **Mutation caught:** as for the MXFP4 form, and a flat head that drops the mirror.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_flat_head_rows_answer_the_tiles_and_the_single_rows_bits() {
    let model = ReferenceGguf::open(model_file()).expect("the 27B");
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let rows = model
        .tensor("output.weight")
        .expect("the head")
        .rows()
        .expect("rows");
    let mut total = 0;
    for wanted in [rows / 2, rows] {
        let (plane, bytes) = resident(&model, "output.weight", wanted, false);
        let weights = upload(&runner, &bytes);
        drop(bytes);
        total += rows_agree(
            &mut runner,
            &format!("output.weight rows {wanted}"),
            plane,
            &weights,
        );
    }
    assert_eq!(
        total, 0,
        "the flat head answers bits the tile and the single rows do not"
    );
}

/// **`HalfFlatMx` writes every half `HalfFlat` then `MxQuantizeHalf` write**, over one to eight
/// flat rows of the 27B's hidden width and of a pair card's recurrent width, through the
/// production fold, with inputs from `2^-30` to `2^12`, zero blocks and negative zeros.
///
/// **Mutation caught:** a quantization over another block than its four lanes', a row's tail left
/// unconverted, or the fold taking a quantization of another width.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_flat_conversion_with_its_quantization_writes_what_the_two_write() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let mut total = 0;
    for width in [5_120usize, 3_072, 6_144] {
        for rows in ROWS {
            let count = width * rows;
            let values: Vec<f32> = (0..count)
                .map(|index| {
                    let group = index / 32;
                    if group % 7 == 3 {
                        return 0.0;
                    }
                    let exponent = (group % 43) as i32 - 30;
                    let value = pseudo_random(0x5eed + rows as u64, index) * 2f32.powi(exponent);
                    if group % 11 == 5 && index % 32 == 0 {
                        -0.0
                    } else {
                        value
                    }
                })
                .collect();
            let input = upload(
                &runner,
                &values
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            );
            let two = upload(&runner, &vec![0u8; count * 2]);
            let one = upload(&runner, &vec![0u8; count * 2]);
            let quantize = |output: u64| {
                let mut plan = Vec::new();
                let plane = Plane {
                    offset: 0,
                    scales: 0,
                    rows: 32,
                    groups: 1,
                    columns: width,
                    kind: Kind::Mxfp4,
                    bytes: 0,
                    block_bytes: 136,
                    group_shift: 5,
                    tensor_scale: 1.0,
                };
                quantize_rows(&mut plan, &plane, output, rows, true);
                plan
            };
            let mut separate = vec![half_rows(two.va(), input.va(), width, rows, true)];
            separate.extend(quantize(two.va()));
            let mut folded = vec![half_rows(one.va(), input.va(), width, rows, true)];
            folded.extend(quantize(one.va()));
            fold_half_quantization(&mut folded);
            assert_eq!(folded.len(), 1, "the conversion and its quantization fold");
            assert_eq!(folded[0].program, Program::HalfFlatMx);
            runner.submit(&separate).expect("the two programs");
            runner.submit(&folded).expect("the folded program");
            total += differing(
                &format!("half-flat-mx width={width} rows={rows}"),
                &contents(&two, count * 2),
                &contents(&one, count * 2),
            );
        }
    }
    assert_eq!(total, 0, "the folded conversion writes other halves");
}

/// **The gate's flat rows write every byte the single token's flat form writes, row by row**: the
/// gated single-precision rows and both cards' gathers of each row of one to eight, at the pair's
/// 12 query heads of 256 a card in a whole row of 24, at either card's columns.
///
/// **Mutation caught:** a token's row at another stride than the whole row, the step over the other
/// card's columns counted from the wrong token, or a flat-rows store into the tile's slots.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_gates_flat_rows_write_what_its_single_rows_write() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let (heads, head_dim, full_heads) = (12usize, 256usize, 24usize);
    let width = heads * head_dim;
    let full = full_heads * head_dim;
    let mut total = 0;
    for first_query in [0usize, heads] {
        let flat_at = (first_query * head_dim * 2) as u64;
        for rows in ROWS {
            let attended: Vec<f32> = (0..rows * width)
                .map(|index| pseudo_random(0xa7 + rows as u64, index) * 8.0)
                .collect();
            let gates: Vec<f32> = (0..rows * width * 2)
                .map(|index| pseudo_random(0x9a + rows as u64, index) * 4.0)
                .collect();
            let bytes = |values: &[f32]| {
                values
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>()
            };
            let gate_rows = upload(&runner, &bytes(&gates));
            let gather_bytes = rows * full * 2;
            let run = |runner: &mut DispatchRunner, flat_rows: bool| {
                let rows_out = upload(runner, &bytes(&attended));
                let own = upload(runner, &vec![0u8; gather_bytes]);
                let peer = upload(runner, &vec![0u8; gather_bytes]);
                let gate = |token: usize, tokens: usize| {
                    let at_rows = (token * width * 4) as u64;
                    let at_gather = (token * full * 2) as u64 + flat_at;
                    let mut arguments = crate::kernels::qwen::elementwise_half(
                        rows_out.va() + at_rows,
                        rows_out.va() + at_rows,
                        gate_rows.va() + (token * width * 8) as u64 + (head_dim * 4) as u64,
                        0,
                        tokens * width,
                        crate::kernels::qwen::ElementwiseOp::SigmoidGate,
                        head_dim,
                        [head_dim, head_dim, head_dim * 2, 0],
                        own.va() + at_gather,
                    );
                    arguments.push((SIGMOID_GATE_PEER_ARGUMENT, peer.va() + at_gather));
                    if tokens > 1 || flat_rows {
                        arguments.push((SIGMOID_GATE_TILE_ARGUMENT, (heads as u64) << 32));
                        arguments.push((SIGMOID_GATE_ROW_ARGUMENT, (full - width) as u64));
                    }
                    Dispatch {
                        program: Program::SigmoidGateHalfMx,
                        barrier: true,
                        workgroups: (tokens * heads) as u32,
                        arguments,
                    }
                };
                let plan: Vec<Dispatch> = if flat_rows {
                    vec![gate(0, rows)]
                } else {
                    (0..rows).map(|token| gate(token, 1)).collect()
                };
                runner.submit(&plan).expect("the gate");
                (
                    contents(&rows_out, rows * width * 4),
                    contents(&own, gather_bytes),
                    contents(&peer, gather_bytes),
                )
            };
            let (want_rows, want_own, want_peer) = run(&mut runner, false);
            let (got_rows, got_own, got_peer) = run(&mut runner, true);
            let name = format!("gate first_query={first_query} rows={rows}");
            total += differing(&format!("{name} rows"), &want_rows, &got_rows);
            total += differing(&format!("{name} gather"), &want_own, &got_own);
            total += differing(&format!("{name} peer"), &want_peer, &got_peer);
        }
    }
    assert_eq!(
        total, 0,
        "the gate's flat rows write other bytes than its single rows"
    );
}
