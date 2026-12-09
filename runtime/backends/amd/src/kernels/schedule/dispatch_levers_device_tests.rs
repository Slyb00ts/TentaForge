// =============================================================================
// File: dispatch_levers_device_tests.rs
// Description: Card tests of the three bit-neutral dispatch levers of the AMD pair's decode
//              (TF-P02-104): the head's norm folding the last exchange sum (F), the gate storing the
//              gathered MXFP4 row on both cards (E) and the gated head preparation with its FP8
//              append (D), the last two also on a batched step's rows (E16, D16). Each runs the
//              programs a lever replaces and the program it replaces them with over the same inputs
//              and holds every byte of every buffer either writes equal.
//              Every test opens /dev/kfd and is ignored.
// Example: cargo test -p tenta-backend-amd --release --lib dispatch_levers_device_tests -- --ignored --test-threads=1 --nocapture
// =============================================================================

//! **Why each buffer and not only the answer.** Lever C (the delta rule writing its own MXFP4
//! blocks) passed a byte-compare of its output and short digests and still served wrong text from
//! the second token: something it wrote, or left unwritten, was read later. So these tests compare
//! every buffer either side writes — the single-precision rows a pass keeps, the half forms, the
//! peer's copy, the cache codes and their scales over the whole pool — and fail on a buffer one
//! side leaves unwritten that the other writes. Inputs cover magnitudes from `2^-30` to `2^12`, whole
//! zero blocks and heads, and both signs, so the block quantizations meet their edge cases.

use super::*;
use crate::kernels::chunk::RowVa;
use crate::kernels::qwen::DispatchRunner;
use crate::memory::MemoryBuffer;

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

    /// `count` values in groups of 32 whose magnitude is drawn per group from `2^-30` to `2^12`,
    /// every seventh group all zero and every eleventh holding one negative zero.
    fn values(&mut self, count: usize) -> Vec<f32> {
        let mut values = vec![0.0f32; count];
        for (group, chunk) in values.chunks_mut(32).enumerate() {
            if group % 7 == 3 {
                continue;
            }
            let exponent = (self.next() % 43) as i32 - 30;
            let magnitude = 2f32.powi(exponent);
            for value in chunk.iter_mut() {
                *value = self.unit() * magnitude;
            }
            if group % 11 == 5 {
                chunk[0] = -0.0;
            }
        }
        values
    }
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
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
    let count = want.iter().zip(got).filter(|(a, b)| a != b).count();
    if let Some(first) = want.iter().zip(got).position(|(a, b)| a != b) {
        eprintln!(
            "dispatch-levers {name}: {count} of {} bytes differ, the first at {first} ({:#04x} against {:#04x})",
            want.len(),
            want[first],
            got[first]
        );
    }
    count
}

/// **F: the head's normalization that folds the last exchange sum writes what the addition and the
/// normalization write** — the stream, the normalized rows and the half form — at one row (the
/// single-row head with its half form) and in a pass of sixteen whose real rows are one, five or
/// sixteen (the staged head), at the hidden width of the 27B.
///
/// **Mutation caught:** the fold adding `partial + residual` before `received`, a norm that does not
/// write the stream back, or a fold that covers rows past the exchange's.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_head_norm_folding_the_last_exchange_sum_writes_what_the_addition_and_norm_write() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let hidden = 5_120usize;
    let mut stir = Stir(0xf0_1d);
    let weights = upload(&runner, &bytes_of(&stir.values(hidden)));
    let mut total = 0;
    for (width, real, converts) in [
        (1usize, 1usize, true),
        (16, 1, false),
        (16, 5, false),
        (16, 16, false),
    ] {
        let count = width * hidden;
        let (residual, partial, received) =
            (stir.values(count), stir.values(count), stir.values(count));
        let run = |runner: &mut DispatchRunner, folded: bool| {
            let stream = upload(runner, &bytes_of(&residual));
            let mine = upload(runner, &bytes_of(&partial));
            let theirs = upload(runner, &bytes_of(&received));
            let normed = runner.allocate_device((count * 4) as u64).expect("normed");
            let half = runner.allocate_device((count * 2) as u64).expect("half");
            let mut norm = Dispatch {
                program: Program::RmsRow,
                barrier: true,
                workgroups: width as u32,
                arguments: norm_arguments(
                    normed.va(),
                    stream.va(),
                    weights.va(),
                    hidden,
                    1e-6,
                    1.0 / hidden as f32,
                    0,
                    0,
                    0,
                    0,
                    if converts { half.va() } else { 0 },
                    0,
                ),
            };
            let mut plan = Vec::new();
            if folded {
                norm.arguments.push((80, mine.va()));
                norm.arguments.push((88, theirs.va()));
                norm.arguments.push((96, real as u64));
            } else {
                plan.push(Dispatch {
                    program: Program::Elementwise,
                    barrier: true,
                    workgroups: (real * hidden).div_ceil(256) as u32,
                    arguments: elementwise_flat(
                        stream.va(),
                        mine.va(),
                        theirs.va(),
                        stream.va(),
                        real * hidden,
                        ElementwiseOp::AddAdd,
                    ),
                });
            }
            plan.push(norm);
            runner.submit(&plan).expect("submitted");
            (
                contents(&stream, count * 4),
                contents(&normed, count * 4),
                contents(&half, count * 2),
            )
        };
        let want = run(&mut runner, false);
        let got = run(&mut runner, true);
        let name = format!("fold width={width} real={real}");
        total += differing(&format!("{name} stream"), &want.0, &got.0);
        total += differing(&format!("{name} normed"), &want.1, &got.1);
        total += differing(&format!("{name} half"), &want.2, &got.2);
        let nonzero = want
            .1
            .chunks(4)
            .filter(|value| value.iter().any(|byte| *byte != 0))
            .count();
        assert!(
            nonzero * 2 > width * hidden / 2,
            "{name}: the rows were normalized"
        );
        println!("dispatch-levers fold width={width} real={real} nonzero={nonzero}");
    }
    assert_eq!(total, 0, "every byte the addition and the norm write");
}

/// **E: one token's gate storing its MXFP4 half form on both cards writes what the gate, the copy
/// into the other card's gather and the two gathers' quantization write** — the gated
/// single-precision rows of both cards and both cards' whole gathered half rows — at a pair card's
/// twelve heads of 256 and a small hybrid's four. A batched step's form, which stores the tile, is
/// held to the gate and the quantized conversions it replaces by the next test.
///
/// **Mutation caught:** the block's maximum taken over sixteen lanes, the rounding toward nearest in
/// place of the quantization's narrowing, a half stored to one card only, or the peer half written
/// at the other card's offset.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_gate_storing_both_gathers_writes_what_the_gate_copy_and_quantization_write() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let head = 256usize;
    let mut total = 0;
    for (heads, seed) in [(12usize, 0x6a7e_u64), (4, 0x6a7f), (12, 0x6b00)] {
        let mut stir = Stir(seed);
        let attended_width = heads * head;
        let full = 2 * attended_width;
        // each card's attended rows and its projection of [query | gate] per head
        let cards: Vec<(Vec<f32>, Vec<f32>)> = (0..2)
            .map(|_| (stir.values(attended_width), stir.values(2 * attended_width)))
            .collect();
        let run = |runner: &mut DispatchRunner, fused: bool| {
            let gathers = [
                runner.allocate_device((full * 2) as u64).expect("gather"),
                runner.allocate_device((full * 2) as u64).expect("gather"),
            ];
            let mut rows = Vec::new();
            // the projections stay allocated until the plan has run: a buffer dropped here is
            // unmapped under the dispatches that read it
            let mut sources = Vec::new();
            let mut plan = Vec::new();
            for (card, (attended, mixed)) in cards.iter().enumerate() {
                let attended = upload(runner, &bytes_of(attended));
                let mixed = upload(runner, &bytes_of(mixed));
                let flat_at = (card * attended_width * 2) as u64;
                let (own, peer) = (gathers[card].va(), gathers[1 - card].va());
                let mut gate = Dispatch {
                    program: Program::Elementwise,
                    barrier: true,
                    workgroups: heads as u32,
                    arguments: elementwise_half(
                        attended.va(),
                        attended.va(),
                        mixed.va() + (head * 4) as u64,
                        0,
                        attended_width,
                        ElementwiseOp::SigmoidGate,
                        head,
                        [head, head, head * 2, 0],
                        own + flat_at,
                    ),
                };
                if fused {
                    gate.program = Program::SigmoidGateHalfMx;
                    gate.arguments
                        .push((SIGMOID_GATE_PEER_ARGUMENT, peer + flat_at));
                    plan.push(gate);
                } else {
                    plan.push(gate);
                    let quads = attended_width * 2 / COPY_QUAD_BYTES;
                    plan.push(Dispatch {
                        program: Program::CopyFlat,
                        barrier: true,
                        workgroups: quads.div_ceil(COPY_QUADS_PER_WORKGROUP) as u32,
                        arguments: vec![
                            (0, peer + flat_at),
                            (8, own + flat_at),
                            (16, quads as u64),
                        ],
                    });
                }
                rows.push(attended);
                sources.push(mixed);
            }
            if !fused {
                for gather in &gathers {
                    plan.push(mx_quantize(gather.va(), full, 1));
                }
            }
            runner.submit(&plan).expect("submitted");
            (
                rows.iter()
                    .map(|row| contents(row, attended_width * 4))
                    .collect::<Vec<_>>(),
                gathers
                    .iter()
                    .map(|gather| contents(gather, full * 2))
                    .collect::<Vec<_>>(),
            )
        };
        let want = run(&mut runner, false);
        let got = run(&mut runner, true);
        for card in 0..2 {
            total += differing(
                &format!("gate heads={heads} card={card} attended"),
                &want.0[card],
                &got.0[card],
            );
            total += differing(
                &format!("gate heads={heads} card={card} gather"),
                &want.1[card],
                &got.1[card],
            );
        }
        let nonzero = want.1[0]
            .chunks(2)
            .filter(|half| u16::from_le_bytes([half[0], half[1]]) & 0x7fff != 0)
            .count();
        assert!(
            nonzero * 2 > full,
            "heads={heads}: the gathered row was written"
        );
        assert_eq!(
            want.1[0], want.1[1],
            "heads={heads}: both cards hold the whole row"
        );
        println!("dispatch-levers gate heads={heads} nonzero={nonzero}");
    }
    assert_eq!(
        total, 0,
        "every byte the gate, the copy and the quantization write"
    );
}

/// **D: the gated head preparation writes what the query and key norms, their rotaries and the FP8
/// append write** — the query staging, the key staging and every byte of the key and value pools,
/// codes and scales — alone (one row, the decode step) and in a sequence of three and of sixteen
/// rows, at cache positions inside a block, across block edges and deep in the window, through a
/// shuffled block-table row, with the rotary turning from a position other than the cache's.
///
/// **Mutation caught:** the two waves' sums added in the other order, a pair's partner taken from
/// the wrong lane, the key's scale over one wave of the head, the value codes untransposed, a scale
/// written to the wrong position, or the rotary and cache positions swapped.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_head_preparation_writes_what_the_norms_rotaries_and_append_write() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let shape = ModelShape {
        kv_layout: None,
        moe: None,
        stream: None,
        layers: 64,
        hidden: 5_120,
        feed_forward: 17_408,
        query_heads: 12,
        kv_heads: 2,
        head_dim: 256,
        kv_elements: 512,
        rotary_dim: 64,
        rope_base: 10_000_000.0,
        epsilon: 1e-6,
        context: 262_144,
        vocabulary: 248_320,
        recurrence: None,
    };
    assert!(prepares_heads_fp8(
        &shape,
        AttentionGeometry::Gated256,
        Rotary::Base(shape.rope_base),
        Program::KvAppendFp8R512
    ));
    let block_bytes = 16 * 512 + 512 / 4;
    let blocks = 64usize;
    let pool = blocks * block_bytes;
    let mut stir = Stir(0xd0_d0);
    let query_norm = upload(&runner, &bytes_of(&stir.values(256)));
    let key_norm = upload(&runner, &bytes_of(&stir.values(256)));
    // a block-table row that is a shuffle of the pool
    let mut entries: Vec<u32> = (0..blocks as u32).collect();
    for index in (1..entries.len()).rev() {
        entries.swap(index, (stir.next() % (index as u64 + 1)) as usize);
    }
    let table = upload(
        &runner,
        &entries
            .iter()
            .flat_map(|entry| entry.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    let pool_fill: Vec<u8> = (0..pool).map(|index| (index * 37 % 251) as u8).collect();
    let mut total = 0;
    for (span, first, turn) in [
        (1usize, 0usize, 0usize),
        (1, 15, 15),
        (1, 17, 1_000_003),
        (1, 1_000, 3),
        (3, 14, 14),
        (16, 8, 40_000),
        (16, 1_000, 1_000),
    ] {
        let mixed = stir.values(span * 12 * 512);
        let keys_in = stir.values(span * 2 * 256);
        let values_in = stir.values(span * 2 * 256);
        let run = |runner: &mut DispatchRunner, fused: bool| {
            let mixed = upload(runner, &bytes_of(&mixed));
            let key_stage = upload(runner, &bytes_of(&keys_in));
            let value_stage = upload(runner, &bytes_of(&values_in));
            let query = runner
                .allocate_device((span * 12 * 256 * 4) as u64)
                .expect("query");
            let keys = upload(runner, &pool_fill);
            let values = upload(runner, &pool_fill);
            let addresses = HeadAddresses {
                query: query.va(),
                mixed: mixed.va(),
                key_stage: key_stage.va(),
                query_norm: query_norm.va(),
                key_norm: key_norm.va(),
            };
            let rotary = Rotary::Base(shape.rope_base);
            let plan = if fused {
                head_norm_rotary_fp8(
                    &shape,
                    addresses,
                    PreparedAppend {
                        keys: keys.va(),
                        values: values.va(),
                        value_stage: value_stage.va(),
                        block_row: RowVa::flat(table.va()),
                        first,
                    },
                    span,
                    (turn, rotary),
                    None,
                )
                .to_vec()
            } else {
                let mut plan = head_preparation(
                    &shape,
                    AttentionGeometry::Gated256,
                    rotary,
                    addresses,
                    span,
                    span,
                    turn,
                )
                .to_vec();
                plan.push(Dispatch {
                    program: Program::KvAppendFp8R512,
                    barrier: true,
                    workgroups: (span * 512 / 256) as u32,
                    arguments: kv_append_arguments(
                        keys.va(),
                        values.va(),
                        key_stage.va(),
                        value_stage.va(),
                        first,
                        0,
                        RowVa::flat(table.va()),
                    ),
                });
                plan
            };
            runner.submit(&plan).expect("submitted");
            (
                contents(&query, span * 12 * 256 * 4),
                contents(&key_stage, span * 2 * 256 * 4),
                contents(&keys, pool),
                contents(&values, pool),
            )
        };
        let want = run(&mut runner, false);
        let got = run(&mut runner, true);
        let name = format!("heads span={span} first={first} turn={turn}");
        total += differing(&format!("{name} query"), &want.0, &got.0);
        total += differing(&format!("{name} key stage"), &want.1, &got.1);
        total += differing(&format!("{name} key pool"), &want.2, &got.2);
        total += differing(&format!("{name} value pool"), &want.3, &got.3);
        let appended = want
            .2
            .iter()
            .zip(&pool_fill)
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            appended >= span * 512 / 2,
            "{name}: the append wrote the positions ({appended} bytes moved)"
        );
        println!("dispatch-levers {name} appended_bytes={appended}");
    }
    assert_eq!(
        total, 0,
        "every byte the norms, the rotaries and the append write"
    );
}

/// **D on a batched step: the gated head preparation through the row fold writes what the pass's
/// norms over its whole width, the folded rotaries and the folded FP8 append write** — every real
/// row of the query staging and of the key staging and every byte of the key and value pools — at
/// widths 2, 4, 8, 16 and 32 with fewer real rows than the width, each real row its own seat with
/// its own shuffled block-table row over one shared pool, at its own position (inside a block, on
/// and across block edges, deep in the window: mixed seat lengths) and turning from a rotary
/// position other than its cache position. The width's padding rows are normalized by the unfused
/// pass and left alone by the fused one, and nothing reads them (the rotaries, the append and the
/// attention are folded over the real rows): the test holds the fused pass to leaving them exactly
/// as they were.
///
/// **Mutation caught:** a slot of an entry mapped to the wrong argument (the projection's row, the
/// rotary position, the value row, the seat's table row or the cache position), the key heads
/// reading the query rotary's entry, a row past the fold's rows not retired, or the rotary and cache
/// positions swapped.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_folded_head_preparation_writes_what_the_batched_norms_rotaries_and_append_write() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let shape = gated_shape();
    assert!(prepares_heads_fp8(
        &shape,
        AttentionGeometry::Gated256,
        Rotary::Base(shape.rope_base),
        Program::KvAppendFp8R512
    ));
    let (query_row, mixed_row, cache_row) = (12 * 256, 12 * 512, 512usize);
    let block_bytes = 16 * 512 + 512 / 4;
    // a seat's row of the block table: 128 blocks, 2,048 positions
    let row_blocks = 128usize;
    let mut stir = Stir(0xd1_6d);
    let query_norm = upload(&runner, &bytes_of(&stir.values(256)));
    let key_norm = upload(&runner, &bytes_of(&stir.values(256)));
    // positions of the real rows, cycled: inside a block, on its last position, on a block's first,
    // deep in the window
    let places = [15usize, 16, 3, 1_000, 31, 2_047, 0, 17, 255, 1_536, 48, 100];
    let mut total = 0;
    for (width, real) in FOLDED_HEAD_CASES {
        // every seat's blocks a disjoint part of one shuffled pool
        let blocks = real * row_blocks;
        let mut entries: Vec<u32> = (0..blocks as u32).collect();
        for index in (1..entries.len()).rev() {
            entries.swap(index, (stir.next() % (index as u64 + 1)) as usize);
        }
        let tables: Vec<MemoryBuffer> = entries
            .chunks(row_blocks)
            .map(|row| {
                upload(
                    &runner,
                    &row.iter()
                        .flat_map(|entry| entry.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
            })
            .collect();
        let positions: Vec<usize> = (0..real)
            .map(|row| places[(row + width) % places.len()])
            .collect();
        // the rotary position of a seat moves away from its cache position by a seat's own shift
        let turns: Vec<usize> = positions
            .iter()
            .enumerate()
            .map(|(row, position)| position + [0, 7, 40_000, 1][row % 4])
            .collect();
        let seats: Vec<usize> = (0..real).collect();
        let rows: Vec<RowVa> = tables.iter().map(|table| RowVa::flat(table.va())).collect();
        let raw = super::tests::steps_fold_rows(
            FoldShape {
                cache_row,
                channels: 4,
                query_heads: 12,
                head_dim: 256,
                value_heads: 2,
                state: 4,
                record_bytes: None,
                mask_row_bytes: None,
            },
            &positions,
            &seats,
            &turns,
            &rows,
        )
        .expect("the fold's rows");
        let table = upload(&runner, &raw);
        let fold = Fold {
            tables: table.va(),
            stride: (real * ROW_ENTRY_BYTES) as u64,
            shift: real.next_power_of_two().trailing_zeros(),
            rows: real,
            slices: 1,
        };
        let pool = blocks * block_bytes;
        let pool_fill: Vec<u8> = (0..pool).map(|index| (index * 37 % 251) as u8).collect();
        let mixed = stir.values(width * mixed_row);
        let keys_in = stir.values(width * cache_row);
        let values_in = stir.values(width * cache_row);
        let query_fill = stir.values(width * query_row);
        let run = |runner: &mut DispatchRunner, fused: bool| {
            let mixed = upload(runner, &bytes_of(&mixed));
            let key_stage = upload(runner, &bytes_of(&keys_in));
            let value_stage = upload(runner, &bytes_of(&values_in));
            let query = upload(runner, &bytes_of(&query_fill));
            let keys = upload(runner, &pool_fill);
            let values = upload(runner, &pool_fill);
            let addresses = HeadAddresses {
                query: query.va(),
                mixed: mixed.va(),
                key_stage: key_stage.va(),
                query_norm: query_norm.va(),
                key_norm: key_norm.va(),
            };
            let plan = folded_heads_plan(
                &shape,
                fused,
                width,
                addresses,
                PreparedAppend {
                    keys: keys.va(),
                    values: values.va(),
                    value_stage: value_stage.va(),
                    block_row: RowVa::flat(tables[0].va()),
                    first: positions[0],
                },
                turns[0],
                &fold,
            );
            runner.submit(&plan).expect("submitted");
            (
                contents(&query, width * query_row * 4),
                contents(&key_stage, width * cache_row * 4),
                contents(&keys, pool),
                contents(&values, pool),
            )
        };
        let want = run(&mut runner, false);
        let got = run(&mut runner, true);
        let name = format!("folded heads width={width} real={real}");
        let (query_real, key_real) = (real * query_row * 4, real * cache_row * 4);
        total += differing(
            &format!("{name} query"),
            &want.0[..query_real],
            &got.0[..query_real],
        );
        total += differing(
            &format!("{name} key stage"),
            &want.1[..key_real],
            &got.1[..key_real],
        );
        total += differing(&format!("{name} key pool"), &want.2, &got.2);
        total += differing(&format!("{name} value pool"), &want.3, &got.3);
        // the padding rows: the fused pass leaves them as they stood
        total += differing(
            &format!("{name} query padding untouched"),
            &bytes_of(&query_fill)[query_real..],
            &got.0[query_real..],
        );
        total += differing(
            &format!("{name} key padding untouched"),
            &bytes_of(&keys_in)[key_real..],
            &got.1[key_real..],
        );
        let appended = want
            .2
            .iter()
            .zip(&pool_fill)
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            appended >= real * cache_row / 2,
            "{name}: the append wrote every real row's position ({appended} bytes moved)"
        );
        assert_ne!(
            &want.0[..query_real],
            &bytes_of(&query_fill)[..query_real],
            "{name}: the query heads were prepared"
        );
        println!("dispatch-levers {name} appended_bytes={appended}");
    }
    assert_eq!(
        total, 0,
        "every byte the batched norms, the folded rotaries and the folded append write"
    );
}

/// The pair card's gated attention shape the D tests prepare heads for (Qwen3.8 27B on one card of a
/// pair: twelve query heads over two key heads of 256, a rotated quarter).
fn gated_shape() -> ModelShape {
    ModelShape {
        kv_layout: None,
        moe: None,
        stream: None,
        layers: 64,
        hidden: 5_120,
        feed_forward: 17_408,
        query_heads: 12,
        kv_heads: 2,
        head_dim: 256,
        kv_elements: 512,
        rotary_dim: 64,
        rope_base: 10_000_000.0,
        epsilon: 1e-6,
        context: 262_144,
        vocabulary: 248_320,
        recurrence: None,
    }
}

/// D16's cases: a pass width and its real rows, fewer than the width but at one width.
const FOLDED_HEAD_CASES: [(usize, usize); 8] = [
    (2, 1),
    (2, 2),
    (4, 3),
    (8, 5),
    (16, 3),
    (16, 11),
    (32, 17),
    (32, 2),
];

/// **D16's two plans**: the gated head preparation through the fold (`fused`), or the batched
/// step's road — the norms over the pass's whole width, the rotaries and the FP8 append folded over
/// the real rows — as `run_chunk_ending` builds each.
#[allow(clippy::too_many_arguments)]
fn folded_heads_plan(
    shape: &ModelShape,
    fused: bool,
    width: usize,
    addresses: HeadAddresses,
    append: PreparedAppend,
    turn: usize,
    fold: &Fold,
) -> Vec<Dispatch> {
    let rotary = Rotary::Base(shape.rope_base);
    if fused {
        return head_norm_rotary_fp8(shape, addresses, append, 1, (turn, rotary), Some(fold))
            .to_vec();
    }
    let [query_normed, key_normed, mut turned_query, mut turned_key] = head_preparation(
        shape,
        AttentionGeometry::Gated256,
        rotary,
        addresses,
        width,
        1,
        turn,
    );
    fold.apply(
        &mut turned_query,
        FoldStage::RotaryQuery,
        ROTARY_FOLD_OFFSET,
    );
    fold.apply(&mut turned_key, FoldStage::RotaryKey, ROTARY_FOLD_OFFSET);
    let mut appended = Dispatch {
        program: Program::KvAppendFp8R512,
        barrier: true,
        workgroups: (shape.kv_heads * shape.head_dim / 256) as u32,
        arguments: kv_append_arguments(
            append.keys,
            append.values,
            addresses.key_stage,
            append.value_stage,
            append.first,
            0,
            append.block_row,
        ),
    };
    fold.apply(&mut appended, FoldStage::KvAppend, KV_APPEND_FOLD_OFFSET);
    vec![query_normed, key_normed, turned_query, turned_key, appended]
}

/// E16's cases: heads a card holds and tokens a pass holds, every pass the whole sixteen-token
/// groups a batched step's width is (16, 32 and 64, `batch_width`): the tiled conversion's grid is
/// a group of sixteen tokens a workgroup row, so a pass of fewer than sixteen has no conversion to
/// compare against (`sliced_workgroups` is zero there, and the schedule never builds one: every
/// width that reaches the tile road is `batch_width`'s or a prompt's, a multiple of sixteen).
const TILE_GATE_CASES: [(usize, usize, u64); 5] = [
    (12, 16, 0x6e16),
    (12, 32, 0x6e17),
    (12, 64, 0x6e1d),
    (4, 16, 0x6e18),
    (4, 32, 0x6e19),
];

/// The two cards' addresses E16's plans read and write.
#[derive(Clone, Copy)]
struct TileGateCard {
    attended: u64,
    mixed: u64,
    own: u64,
    peer: u64,
}

/// **E16's two plans for both cards**: the gate storing both cards' tiles (`fused`), or the pass's
/// gate in place and both cards' quantized conversions of its rows into the tiles, as
/// `run_chunk_ending` builds each.
fn tile_gate_plan(
    fused: bool,
    heads: usize,
    count: usize,
    cards: [TileGateCard; 2],
) -> Vec<Dispatch> {
    let head = 256usize;
    let attended_width = heads * head;
    let full = 2 * attended_width;
    let group = crate::kernels::qwen::tile_group_bytes(full);
    let mut plan = Vec::new();
    for (card, addresses) in cards.iter().enumerate() {
        let tile_at = (card * attended_width * 16 * 2) as u64;
        let mut gate = Dispatch {
            program: Program::Elementwise,
            barrier: true,
            workgroups: (count * heads) as u32,
            arguments: elementwise_half(
                addresses.attended,
                addresses.attended,
                addresses.mixed + (head * 4) as u64,
                0,
                count * attended_width,
                ElementwiseOp::SigmoidGate,
                head,
                [head, head, head * 2, 0],
                if fused { addresses.own + tile_at } else { 0 },
            ),
        };
        if fused {
            gate.program = Program::SigmoidGateHalfMx;
            gate.arguments.extend([
                (SIGMOID_GATE_PEER_ARGUMENT, addresses.peer + tile_at),
                (SIGMOID_GATE_TILE_ARGUMENT, group as u64),
                (SIGMOID_GATE_TILE_ARGUMENT + 4, heads as u64),
            ]);
            plan.push(gate);
        } else {
            plan.push(gate);
            for (output, barrier) in [(addresses.own, true), (addresses.peer, false)] {
                let mut converted = half_into_tile(
                    output + tile_at,
                    addresses.attended,
                    attended_width,
                    count,
                    full,
                );
                converted.program = Program::PrefillHalfMx;
                converted.barrier = barrier;
                plan.push(converted);
            }
        }
    }
    plan
}

/// **Every dispatch the two new card tests submit has a grid**, built on the CPU over made-up
/// addresses before any card is booked: a dispatch of no workgroups is refused at the submit
/// (`ZeroDimension`) and runs nothing, which an E16 case of fewer than sixteen tokens did. Also
/// what each plan is: D16's reference five dispatches against its two, E16's six against two, and
/// every grid the one the schedule builds.
///
/// **Mutation caught:** a case of fewer tokens than a tiled conversion's group, or a fold that does
/// not widen the grid by its rows.
#[test]
fn every_dispatch_the_batched_lever_tests_submit_has_a_grid() {
    let shape = gated_shape();
    for (width, real) in FOLDED_HEAD_CASES {
        assert!(real <= width && width.is_power_of_two(), "{width} {real}");
        let fold = Fold {
            tables: 0x10_0000,
            stride: (real * ROW_ENTRY_BYTES) as u64,
            shift: real.next_power_of_two().trailing_zeros(),
            rows: real,
            slices: 1,
        };
        let addresses = HeadAddresses {
            query: 0x20_0000,
            mixed: 0x30_0000,
            key_stage: 0x40_0000,
            query_norm: 0x50_0000,
            key_norm: 0x60_0000,
        };
        let append = PreparedAppend {
            keys: 0x70_0000,
            values: 0x80_0000,
            value_stage: 0x90_0000,
            block_row: RowVa::flat(0xa0_0000),
            first: 15,
        };
        let rows = real.next_power_of_two() as u32;
        let grids = |fused: bool| -> Vec<(Program, u32)> {
            folded_heads_plan(&shape, fused, width, addresses, append, 15, &fold)
                .iter()
                .map(|dispatch| (dispatch.program, dispatch.workgroups))
                .collect()
        };
        assert_eq!(
            grids(false),
            vec![
                (Program::RmsRow, (width * 12) as u32),
                (Program::RmsRow, (width * 2) as u32),
                (Program::RotaryPartial, 12 * rows),
                (Program::RotaryPartial, 2 * rows),
                (Program::KvAppendFp8R512, 2 * rows),
            ],
            "D16 reference width={width} real={real}"
        );
        assert_eq!(
            grids(true),
            vec![
                (Program::HeadNormRotaryFp8, 12 * rows),
                (Program::HeadNormRotaryFp8, 2 * rows),
            ],
            "D16 fused width={width} real={real}"
        );
    }
    for (heads, count, _) in TILE_GATE_CASES {
        let card = |index: u64| TileGateCard {
            attended: 0x100_0000 * (index + 1),
            mixed: 0x100_0000 * (index + 3),
            own: 0x100_0000 * (index + 5),
            peer: 0x100_0000 * (6 - index),
        };
        let reference = tile_gate_plan(false, heads, count, [card(0), card(1)]);
        let fused = tile_gate_plan(true, heads, count, [card(0), card(1)]);
        assert_eq!(
            reference.len(),
            6,
            "E16 reference heads={heads} count={count}"
        );
        assert_eq!(fused.len(), 2, "E16 fused heads={heads} count={count}");
        for dispatch in reference.iter().chain(&fused) {
            assert!(
                dispatch.workgroups > 0,
                "E16 heads={heads} count={count}: {:?} has no grid",
                dispatch.program
            );
        }
        for dispatch in &fused {
            assert_eq!(dispatch.workgroups, (count * heads) as u32);
        }
    }
}

/// **E on a batched step: the gate storing its MXFP4 half form into both cards' tiles writes what
/// the pass's gate and both cards' conversions with their quantization (`PrefillHalfMx`) write** —
/// both cards' gated single-precision rows and every byte of both cards' gathered tiles — at a pair
/// card's twelve heads of 256 and a small hybrid's four, in passes of 16, 32 and 64 tokens (the
/// batched step's widths; its padding rows are rows of the pass like any other, holding what the
/// buffer held, so they are compared too).
///
/// **Mutation caught:** a token's group or lane in the tile taken from the head instead of the
/// token, a column's sixteen or its half of them misplaced, the slot within the eight unpermuted,
/// a half stored to one card only, or the block's maximum over sixteen lanes.
#[test]
#[ignore = "opens /dev/kfd"]
fn the_gate_storing_both_tiles_writes_what_the_gate_and_quantized_conversions_write() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let head = 256usize;
    let mut total = 0;
    for (heads, count, seed) in TILE_GATE_CASES {
        let mut stir = Stir(seed);
        let attended_width = heads * head;
        let full = 2 * attended_width;
        let tile_bytes = count / 16 * crate::kernels::qwen::tile_group_bytes(full);
        let cards: Vec<(Vec<f32>, Vec<f32>)> = (0..2)
            .map(|_| {
                (
                    stir.values(count * attended_width),
                    stir.values(count * 2 * attended_width),
                )
            })
            .collect();
        let tile_fill: Vec<u8> = (0..tile_bytes)
            .map(|index| (index * 53 % 241) as u8)
            .collect();
        let run = |runner: &mut DispatchRunner, fused: bool| {
            let gathers = [upload(runner, &tile_fill), upload(runner, &tile_fill)];
            // every buffer stays allocated until the plan has run: one dropped before the submit
            // is unmapped under the dispatches that read it
            let rows: Vec<(MemoryBuffer, MemoryBuffer)> = cards
                .iter()
                .map(|(attended, mixed)| {
                    (
                        upload(runner, &bytes_of(attended)),
                        upload(runner, &bytes_of(mixed)),
                    )
                })
                .collect();
            let card = |index: usize| TileGateCard {
                attended: rows[index].0.va(),
                mixed: rows[index].1.va(),
                own: gathers[index].va(),
                peer: gathers[1 - index].va(),
            };
            let plan = tile_gate_plan(fused, heads, count, [card(0), card(1)]);
            runner.submit(&plan).expect("submitted");
            (
                rows.iter()
                    .map(|(attended, _)| contents(attended, count * attended_width * 4))
                    .collect::<Vec<_>>(),
                gathers
                    .iter()
                    .map(|gather| contents(gather, tile_bytes))
                    .collect::<Vec<_>>(),
            )
        };
        let want = run(&mut runner, false);
        let got = run(&mut runner, true);
        let name = format!("tile gate heads={heads} count={count}");
        for card in 0..2 {
            total += differing(
                &format!("{name} card={card} attended"),
                &want.0[card],
                &got.0[card],
            );
            total += differing(
                &format!("{name} card={card} tile"),
                &want.1[card],
                &got.1[card],
            );
        }
        let nonzero = want.1[0]
            .chunks(2)
            .filter(|half| u16::from_le_bytes([half[0], half[1]]) & 0x7fff != 0)
            .count();
        assert!(
            nonzero > count * full / 2,
            "{name}: the gathered tile was written"
        );
        assert_eq!(
            want.1[0], want.1[1],
            "{name}: both cards hold the whole tile"
        );
        println!("dispatch-levers {name} nonzero={nonzero}");
    }
    assert_eq!(
        total, 0,
        "every byte the gate and both cards' quantized conversions write"
    );
}
