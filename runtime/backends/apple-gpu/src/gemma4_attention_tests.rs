// =============================================================================
// File: gemma4_attention_tests.rs
// Description: Gemma 4's attention on the Apple GPU (ADR-0016 amendment of 2026-12-02, slice 7): the dense engine's
//              chunk walk over a pool laid out by tenta_pool_runtime::KvRows, a layer read at its place in the pool's
//              rows, the sliding layers bounded to their window, held to an f64 reference, the prompt's bits equal to
//              each row's alone and in a run of decode rows, a NaN or an infinity answering a NaN head, and the
//              key/value write at the layer's place.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu gemma4_attention -- --include-ignored
// =============================================================================

//! **What is held, as AMD's slice 5 holds its attention.** The pool is one arena a `KvRows` row (keys and values), 16
//! positions a block, three seats whose blocks lie shuffled through their tables; every layer of E2B's layout is read
//! at the place `KvRows` gives it (owning layers of both kinds, and shared layers at their producer's place). The
//! reference takes the query rounded to half as the kernels do, and scores, weighs and sums in `f64`; what is left is
//! the matrix unit's half probabilities, held within 2^-7 of the values' largest magnitude (AMD's bar).
//!
//! **One answer a row.** Apple's attention is dispatched a seat at a time over consecutive rows, as the dense engine
//! dispatches it: the prompt walk takes sixteen rows a SIMD group, the decode partials and their combine one row or a
//! run. A row answers the same bits on every road (`decode_rows` alone, `decode_rows` in a run, `prompt_rows`).

use super::*;
use crate::shape::{Gemma4AttentionShape, KvPaging};
use tenta_core_types::{AttentionWidths, KvLayout, ModelShape};
use tenta_pool_runtime::{KvRows, RowPlace};
use tenta_quant::{f32_to_fp16, fp16_to_f32};

/// The query heads of E2B.
const HEADS: usize = 8;
/// Positions of a pool block: the engine's.
const BLOCK: usize = crate::placement::METAL_BLOCK_POSITIONS as usize;
/// The bar: 2^-7 of the values' common magnitude (AMD's).
const TOLERANCE: f64 = 1.0 / 128.0;
/// The values' common magnitude (one in 64 is up to ten times larger).
const LARGEST: f32 = 0.8;

/// **A layout's pool rows**: `layers` layers, four sliding then one full repeated, the first `owning` owning their keys
/// and values, `key_heads` key heads of 256 (sliding, a window of 512) or 512 (full) (AMD's `layout`).
fn layout(layers: usize, owning: usize, key_heads: usize) -> (ModelShape, KvRows) {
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
    let windowed: Vec<bool> = (0..layers).map(|layer| layer % 5 != 4).collect();
    let shape = ModelShape {
        layers,
        hidden: 1536,
        feed_forward: 6144,
        query_heads: HEADS,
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

/// **The 12B's layout** (ADR-0016 amendment of 2026-12-04): `layers` layers, five sliding then one full repeated,
/// every one owning its keys and values, sixteen query heads, a sliding layer's eight key heads of 256 under a window of
/// 1,024, a full layer's one key head of 512.
fn layout_12b(layers: usize) -> (ModelShape, KvRows) {
    layout_large(layers, 16, (8, 1))
}

/// **The 31B's layout**: as [`layout_12b`] with thirty-two query heads over a sliding layer's sixteen key heads and a
/// full layer's four.
fn layout_31b(layers: usize) -> (ModelShape, KvRows) {
    layout_large(layers, 32, (16, 4))
}

/// A large Gemma 4's layout: `query_heads`, and the sliding and full layers' key heads.
fn layout_large(
    layers: usize,
    query_heads: usize,
    (sliding_heads, full_heads): (usize, usize),
) -> (ModelShape, KvRows) {
    let (mut shape, _) = layout(layers, layers, 1);
    let sliding = AttentionWidths {
        kv_elements: sliding_heads * 256,
        head_dim: 256,
        rotated_pairs: 128,
        window: Some(1024),
    };
    let full = AttentionWidths {
        kv_elements: full_heads * 512,
        head_dim: 512,
        rotated_pairs: 128,
        window: None,
    };
    let windowed: Vec<bool> = (0..layers).map(|layer| layer % 6 != 5).collect();
    shape.query_heads = query_heads;
    shape.kv_heads = sliding_heads;
    shape.kv_elements = (sliding_heads * 256).max(full_heads * 512);
    shape.kv_layout = Some(KvLayout::new(&windowed, layers, sliding, full).expect("the layout"));
    let rows = KvRows::of(&shape).expect("the rows");
    (shape, rows)
}

/// **Muse Glimmer's layout** (`evidence/TF-P02-104/muse-glimmer-reference-deltas-20261219.md`): `layers` layers, three
/// sliding then one full repeated, every one owning its keys and values, thirty-two query heads over two key heads of
/// 128 on both kinds. The sliding window is E2B's 512 here, not the model's 2,048, so [`RUNS`] cross its edge.
fn layout_glimmer(layers: usize) -> (ModelShape, KvRows) {
    let (mut shape, _) = layout(layers, layers, 1);
    let widths = |window| AttentionWidths {
        kv_elements: 2 * 128,
        head_dim: 128,
        rotated_pairs: 64,
        window,
    };
    let windowed: Vec<bool> = (0..layers).map(|layer| layer % 4 != 3).collect();
    shape.query_heads = 32;
    shape.kv_heads = 2;
    shape.head_dim = 128;
    shape.kv_elements = 2 * 128;
    shape.rotary_dim = 128;
    shape.kv_layout = Some(
        KvLayout::new(&windowed, layers, widths(Some(512)), widths(None)).expect("the layout"),
    );
    let rows = KvRows::of(&shape).expect("the rows");
    (shape, rows)
}

/// Muse Glimmer's scores' scale, the served program's word: `128^-0.5` on the sum `Σ q·k` (the oracle's order; the
/// query's 3.87 is its norm's gain, read from the file before the rotation, never folded into this word).
const GLIMMER_SCALE: f64 = 1.0 / 11.313_708_498_984_761;

/// **One layer's reading**: its place in the pool's rows, its key heads, head and window, and the scores' scale.
#[derive(Clone, Copy, Debug)]
struct Reading {
    place: RowPlace,
    /// The query heads (E2B's eight, the 12B's sixteen, the 31B's thirty-two).
    heads: usize,
    key_heads: usize,
    head: usize,
    window: Option<usize>,
    /// The scores' scale: one (Gemma 4's), or Muse Glimmer's.
    scale: f64,
}

/// `layer`'s reading of `shape`'s pool.
fn reading(shape: &ModelShape, rows: &KvRows, layer: usize) -> Reading {
    let kv = shape.layer_kv(layer).expect("an attention layer");
    Reading {
        place: rows.place(layer).expect("a place"),
        heads: shape.query_heads,
        key_heads: kv.widths.kv_elements / kv.widths.head_dim,
        head: kv.widths.head_dim,
        window: kv.widths.window,
        scale: if kv.widths.head_dim == 128 {
            GLIMMER_SCALE
        } else {
            1.0
        },
    }
}

/// **One arena of the pool** (a `KvRows` row's keys and values, half bits) and the seats' block tables.
struct Pool {
    keys: Vec<u16>,
    values: Vec<u16>,
    /// A seat's blocks, in a shuffled order through the arena.
    tables: Vec<Vec<u32>>,
    row: usize,
    blocks: usize,
}

impl Pool {
    /// The arena of `row_elements` a position, `blocks` blocks, seats holding `seats` blocks each; values in
    /// `[-0.8, 0.8)` from `seed`, one in 64 ten times larger (sharper weights, as a model's keys have).
    fn new(row_elements: usize, blocks: usize, seats: &[usize], seed: u64) -> Self {
        let mut numbers = Numbers(seed);
        let mut side = |count: usize| -> Vec<u16> {
            (0..count)
                .map(|_| {
                    let unit = numbers.signed_unit() * LARGEST;
                    f32_to_fp16(if numbers.next().is_multiple_of(64) {
                        unit * 10.0
                    } else {
                        unit
                    })
                })
                .collect()
        };
        let count = blocks * BLOCK * row_elements;
        let (keys, values) = (side(count), side(count));
        // 37 is prime to every count of blocks here
        assert!(!blocks.is_multiple_of(37));
        let order: Vec<u32> = (0..blocks as u32)
            .map(|block| (block * 37 + 11) % blocks as u32)
            .collect();
        let mut next = order.into_iter();
        let tables = seats
            .iter()
            .map(|&held| (0..held).map(|_| next.next().expect("a block")).collect())
            .collect();
        Self {
            keys,
            values,
            tables,
            row: row_elements,
            blocks,
        }
    }

    /// The index in a side of element `element` of position `position` of `seat`.
    fn index(&self, seat: usize, position: usize, element: usize) -> usize {
        let block = self.tables[seat][position / BLOCK] as usize;
        (block * BLOCK + position % BLOCK) * self.row + element
    }

    fn at(&self, side: &[u16], seat: usize, position: usize, element: usize) -> f64 {
        f64::from(fp16_to_f32(side[self.index(seat, position, element)]))
    }

    fn paging(&self) -> KvPaging {
        KvPaging::new(self.row as u32, BLOCK as u32, self.blocks as u32).expect("the paging")
    }
}

/// The pool on the device: its two planes and each seat's table.
struct PoolBuffers {
    keys: MetalBuffer,
    values: MetalBuffer,
    tables: Vec<MetalBuffer>,
}

fn halves(side: &[u16]) -> Vec<u8> {
    side.iter().flat_map(|value| value.to_le_bytes()).collect()
}

impl PoolBuffers {
    fn new(device: &MetalDevice, pool: &Pool) -> Self {
        Self {
            keys: filled(device, &halves(&pool.keys)),
            values: filled(device, &halves(&pool.values)),
            tables: pool
                .tables
                .iter()
                .map(|table| {
                    filled(
                        device,
                        &table
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect::<Vec<u8>>(),
                    )
                })
                .collect(),
        }
    }
}

/// The dispatch's shape: `tokens` rows of `seat` from position `first`.
fn shape_of(pool: &Pool, reading: Reading, first: usize, tokens: usize) -> Gemma4AttentionShape {
    Gemma4AttentionShape::new(
        pool.paging(),
        (
            reading.heads as u32,
            reading.key_heads as u32,
            reading.head as u32,
        ),
        tokens as u32,
        first as u32,
        reading.place.offset as u32,
        reading.window.map(|window| window as u32),
    )
    .and_then(|shape| shape.with_scale(reading.scale as f32))
    .expect("a shape")
}

/// **The queries' half copy the prompt walk reads**: `f32_to_f16` of them on the device, the rounding the query's norm
/// writes its copy with (`gemma4_head_norm_answers_the_kernels_it_replaces`).
fn half_queries(opened: &Opened, queries: &[f32]) -> MetalBuffer {
    let Opened {
        device, kernels, ..
    } = opened;
    let floats = filled(device, &f32_bytes(queries));
    let mut copy = filled(device, &vec![0_u8; queries.len() * 2]);
    device
        .run(&[kernels
            .convert_f16(queries.len() as u32, &floats, &mut copy)
            .expect("a conversion")])
        .expect("it runs");
    copy
}

/// **The row groups a threadgroup the prompt walk runs at on this device**: one, and two under the hand layout
/// (`gemma4_attention_prompt`'s `ROW_GROUPS`).
fn row_forms(opened: &Opened) -> Vec<usize> {
    if opened.kernels.hand_layout() {
        vec![1, 2]
    } else {
        vec![1]
    }
}

/// **The prompt walk** over the rows `first ..= last` of `seat` (their queries `queries`), at every row form of
/// [`row_forms`], each with and without the output's half copy: every form answers the same bits, and the copy is
/// `f32_to_f16` of them.
fn prompt_rows(
    opened: &Opened,
    (pool, buffers): (&Pool, &PoolBuffers),
    reading: Reading,
    (seat, first, last): (usize, usize, usize),
    queries: &[f32],
) -> Vec<f32> {
    let Opened {
        device, kernels, ..
    } = opened;
    let shape = shape_of(pool, reading, first, last - first + 1);
    let query = half_queries(opened, queries);
    let whole = crate::kernels::PromptPart::whole(shape.tokens());
    let mut answer: Option<Vec<u8>> = None;
    for row_groups in row_forms(opened) {
        let mut output = filled(device, &f32_bytes(&vec![f32::NAN; queries.len()]));
        device
            .run(&[kernels
                .gemma4_attention_prompt_walk(
                    shape,
                    row_groups,
                    (&query, &buffers.tables[seat]),
                    (&buffers.keys, &buffers.values),
                    (&mut output, None::<&mut MetalBuffer>),
                    (whole, None),
                )
                .expect("a dispatch")])
            .expect("it runs");
        // the variant that also writes the half copy the output product reads: the same floats, and the copy
        // `f32_to_f16` of them
        let mut copied = filled(device, &f32_bytes(&vec![f32::NAN; queries.len()]));
        let mut copy = filled(device, &vec![0xff_u8; queries.len() * 2]);
        device
            .run(&[kernels
                .gemma4_attention_prompt_walk(
                    shape,
                    row_groups,
                    (&query, &buffers.tables[seat]),
                    (&buffers.keys, &buffers.values),
                    (&mut copied, Some(&mut copy)),
                    (whole, None),
                )
                .expect("a dispatch")])
            .expect("it runs");
        assert_eq!(
            output.as_bytes(),
            copied.as_bytes(),
            "the floats with the copy, {row_groups} row groups"
        );
        let mut converted = filled(device, &vec![0_u8; queries.len() * 2]);
        device
            .run(&[kernels
                .convert_f16(queries.len() as u32, &output, &mut converted)
                .expect("a conversion")])
            .expect("it runs");
        assert_eq!(
            copy.as_bytes(),
            converted.as_bytes(),
            "the half copy, {row_groups} row groups"
        );
        match &answer {
            None => answer = Some(output.as_bytes().to_vec()),
            Some(bytes) => {
                let (want, got) = (f32s_of(bytes), read_f32s(&output));
                assert_eq!(
                    differing(&got, &want),
                    0,
                    "{row_groups} row groups against one"
                );
            }
        }
    }
    f32s_of(&answer.expect("a form"))
}

/// The `f32`s of `bytes`.
fn f32s_of(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

/// **The decode partials and their combine** over the rows `first ..= last` of `seat` in one dispatch.
fn decode_rows(
    opened: &Opened,
    (pool, buffers): (&Pool, &PoolBuffers),
    reading: Reading,
    (seat, first, last): (usize, usize, usize),
    queries: &[f32],
) -> Vec<f32> {
    let Opened {
        device, kernels, ..
    } = opened;
    let shape = shape_of(pool, reading, first, last - first + 1);
    let query = filled(device, &f32_bytes(queries));
    // records a row never writes stay NaN: a combine that read one would answer NaN
    let mut partials = filled(
        device,
        &f32_bytes(&vec![f32::NAN; shape.partials_bytes() / 4]),
    );
    let mut output = filled(device, &f32_bytes(&vec![f32::NAN; queries.len()]));
    device
        .run(&[kernels
            .gemma4_attention_partials(
                shape,
                (&query, &buffers.tables[seat]),
                (&buffers.keys, &buffers.values),
                &mut partials,
            )
            .expect("a dispatch")])
        .expect("it runs");
    device
        .run(&[kernels
            .gemma4_attention_combine(shape, &partials, &mut output)
            .expect("a dispatch")])
        .expect("it runs");
    read_f32s(&output)
}

/// **The reference**: every head of each row `first ..= last` of `seat` over its visible positions, the query rounded
/// to half, scores, weights and sums in `f64`, query head `h` reading key head `h / (heads / key_heads)` at the place's
/// offset, every score scaled by the reading's scale.
fn reference(
    pool: &Pool,
    reading: Reading,
    (seat, first, last): (usize, usize, usize),
    queries: &[f32],
) -> Vec<f64> {
    let head = reading.head;
    let heads = reading.heads;
    let group = heads / reading.key_heads;
    let mut out = vec![0.0_f64; queries.len()];
    for (row, position) in (first..=last).enumerate() {
        let low = reading
            .window
            .map_or(0, |window| (position + 1).saturating_sub(window));
        for index in 0..heads {
            let q: Vec<f64> = queries[(row * heads + index) * head..][..head]
                .iter()
                .map(|value| f64::from(fp16_to_f32(f32_to_fp16(*value))))
                .collect();
            let base = reading.place.offset + (index / group) * head;
            let scores: Vec<f64> = (low..=position)
                .map(|at| {
                    (0..head)
                        .map(|d| q[d] * pool.at(&pool.keys, seat, at, base + d))
                        .sum::<f64>()
                        * reading.scale
                })
                .collect();
            let largest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - largest).exp()).collect();
            let total: f64 = weights.iter().sum();
            for d in 0..head {
                let sum: f64 = (low..=position)
                    .zip(&weights)
                    .map(|(at, w)| w * pool.at(&pool.values, seat, at, base + d))
                    .sum();
                out[(row * heads + index) * head + d] = sum / total;
            }
        }
    }
    out
}

/// Queries of `rows` rows of the reading's heads, in `[-1, 1)`.
fn queries(rows: usize, reading: Reading, seed: u64) -> Vec<f32> {
    let mut numbers = Numbers(seed);
    (0..rows * reading.heads * reading.head)
        .map(|_| numbers.signed_unit())
        .collect()
}

/// The largest difference from the reference over the values' common magnitude.
fn worst(got: &[f32], want: &[f64]) -> f64 {
    got.iter()
        .zip(want)
        .map(|(got, want)| (f64::from(*got) - want).abs())
        .fold(0.0_f64, f64::max)
        / f64::from(LARGEST)
}

/// Values whose bits differ, a NaN equal to any NaN.
fn differing(left: &[f32], right: &[f32]) -> usize {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .filter(|(a, b)| a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan()))
        .count()
}

/// **A run's three roads**: the prompt walk, the decode rows in one run, and each row alone. Answers the prompt's
/// values and the values the other two roads answer differently.
fn three_roads(
    opened: &Opened,
    pool: (&Pool, &PoolBuffers),
    reading: Reading,
    run: (usize, usize, usize),
    queries: &[f32],
) -> (Vec<f32>, usize) {
    let (seat, first, last) = run;
    let prompt = prompt_rows(opened, pool, reading, run, queries);
    let mut moved = differing(&decode_rows(opened, pool, reading, run, queries), &prompt);
    let width = reading.heads * reading.head;
    for (row, position) in (first..=last).enumerate() {
        let alone = decode_rows(
            opened,
            pool,
            reading,
            (seat, position, position),
            &queries[row * width..(row + 1) * width],
        );
        moved += differing(&alone, &prompt[row * width..(row + 1) * width]);
    }
    (prompt, moved)
}

/// The runs of the tests: three seats of 8, 50 and 70 blocks, rows from position 0 (two whole walks of sixteen and one
/// of nine), across the window's first edge (511 and 512), off the chunk grid across a block (590 to 640) and one row.
const RUNS: [(usize, usize, usize); 4] =
    [(0, 0, 40), (1, 500, 530), (2, 590, 640), (2, 1000, 1000)];

/// **The attention answers the reference within 2^-7 of the values' largest magnitude, and a row the same bits on
/// every road**, every layer read at the place `KvRows` gives it on E2B's layout (35 layers, 15 owning, one key head:
/// 9 rows of 512, two sliding layers a row at elements 0 and 256, a full layer a row whole): owning layers of both
/// kinds and shared layers at their producer's place, the sliding window of 512; then the same layout with two key
/// heads, where a one-row run's spread partials take a threadgroup a key head; then the 12B's and the 31B's, and Muse
/// Glimmer's 128-wide heads under its scale (its spread partials leave half the SIMD groups without a column pair).
///
/// **Mutation.** A window one position longer (`visible − window` read as `visible − window − 1`) moves the rows past
/// the window's first edge; a layer read at offset 0 whatever its place answers another layer's keys; a one-row run's
/// SIMD groups past the first that leave SIMD group 0's weights unread (the spread partials, zero weights) answer columns
/// past the first 64 of no number of the reference.
#[test]
#[ignore = "opens the Metal device"]
fn the_gemma4_attention_answers_the_reference_alone_and_in_a_batch() {
    let opened = &open!();
    let (shape, rows) = layout(35, 15, 1);
    assert_eq!((rows.rows(), rows.row_elements()), (9, 512));
    let (two_heads, two_rows) = layout(35, 15, 2);
    let (large, large_rows) = layout_12b(12);
    let (largest, largest_rows) = layout_31b(12);
    let (glimmer, glimmer_rows) = layout_glimmer(8);
    // E2B's one key head at every kind of layer, then two key heads (a threadgroup a key head of the one-row runs), then
    // the 12B's sixteen query heads over eight sliding key heads and over one full key head, the 31B's thirty-two
    // over sixteen and over four, and Muse Glimmer's thirty-two over two of 128 under its scale
    for (shape, rows, layer) in [0_usize, 1, 4, 13, 14, 15, 19]
        .map(|layer| (&shape, &rows, layer))
        .into_iter()
        .chain([0_usize, 4, 19].map(|layer| (&two_heads, &two_rows, layer)))
        .chain([0_usize, 1, 5, 6, 11].map(|layer| (&large, &large_rows, layer)))
        .chain([0_usize, 5, 11].map(|layer| (&largest, &largest_rows, layer)))
        .chain([0_usize, 3, 6].map(|layer| (&glimmer, &glimmer_rows, layer)))
    {
        let kv = shape.layer_kv(layer).expect("an attention layer");
        let reading = reading(shape, rows, layer);
        assert_eq!(
            rows.place(kv.producer),
            Some(reading.place),
            "layer {layer}"
        );
        let pool = Pool::new(
            rows.row_elements(),
            128,
            &[8, 50, 70],
            0x6e4a_a000 + reading.place.row as u64,
        );
        let buffers = PoolBuffers::new(&opened.device, &pool);
        let (mut worst_relative, mut moved) = (0.0_f64, 0);
        // the 12B's window of 1,024: a run across its first edge too
        let past_window = (reading.heads >= 16).then_some((2, 1015, 1040));
        for (index, run) in RUNS.into_iter().chain(past_window).enumerate() {
            let q = queries(run.2 - run.1 + 1, reading, (layer * 10 + index) as u64 + 1);
            let (got, differing) = three_roads(opened, (&pool, &buffers), reading, run, &q);
            worst_relative = worst_relative.max(worst(&got, &reference(&pool, reading, run, &q)));
            moved += differing;
        }
        println!(
            "gemma4_attention heads={} key_heads={} layer={layer} owns={} place={}+{} head={} window={:?} scale={:.6} worst_relative={worst_relative:.3e} roads_differing={moved}",
            reading.heads,
            reading.key_heads,
            kv.owns(layer),
            reading.place.row,
            reading.place.offset,
            reading.head,
            reading.window,
            reading.scale
        );
        assert!(
            worst_relative <= TOLERANCE,
            "layer {layer}: worst {worst_relative:e}"
        );
        assert_eq!(moved, 0, "layer {layer}");
    }
}

/// **A pass whose rows are not a multiple of a threadgroup's thirty-two answers every row the bits it answers alone**
/// (the prompt walk's two row groups of sixteen, 2026-12-09; [`prompt_rows`] runs one row group a threadgroup and two,
/// and holds them to the same bits): 37 rows (a last threadgroup of five rows, its second row group past the pass) across
/// a sliding window's first edge, where the second row group of the first threadgroup starts a chunk later than its first
/// (under E2B's window of 512, rows 576 on see from 65, rows 560 to 575 from 49; under the 31B's 1,024, rows 1,088 on and
/// 1,072 to 1,087 alike), and 517 rows (512 and 5), on E2B's sliding and full layers, the 31B's sliding and full
/// layers (widths 256 and 512) and Muse Glimmer's (width 128, its scale): within 2^-7 of the reference, and each row the bits of the decode road, alone and in one
/// run.
///
/// **Mutation.** A second row group that takes the first row group's first chunk merges a chunk below its window
/// (moves rows 576 on); a row group past the pass that stores its carry or reads its rows answers past its buffer.
#[test]
#[ignore = "opens the Metal device"]
fn a_pass_of_any_row_count_answers_each_row_its_own_bits() {
    let opened = &open!();
    let (shape, rows) = layout(35, 15, 1);
    let (largest, largest_rows) = layout_31b(12);
    let (glimmer, glimmer_rows) = layout_glimmer(8);
    for (shape, rows, layer) in [0_usize, 4]
        .map(|layer| (&shape, &rows, layer))
        .into_iter()
        .chain([0_usize, 5].map(|layer| (&largest, &largest_rows, layer)))
        .chain([0_usize, 3].map(|layer| (&glimmer, &glimmer_rows, layer)))
    {
        let reading = reading(shape, rows, layer);
        let pool = Pool::new(rows.row_elements(), 128, &[8, 50, 70], 0x6e4a_a400);
        let buffers = PoolBuffers::new(&opened.device, &pool);
        for (index, run) in [
            (2_usize, 560_usize, 596_usize),
            (2, 1072, 1108),
            (2, 100, 616),
        ]
        .into_iter()
        .enumerate()
        {
            let q = queries(run.2 - run.1 + 1, reading, (layer * 10 + index) as u64 + 7);
            let (got, moved) = three_roads(opened, (&pool, &buffers), reading, run, &q);
            let worst_relative = worst(&got, &reference(&pool, reading, run, &q));
            println!(
                "gemma4_attention_rows heads={} head={} window={:?} rows={} worst_relative={worst_relative:.3e} roads_differing={moved}",
                reading.heads,
                reading.head,
                reading.window,
                run.2 - run.1 + 1
            );
            assert!(
                worst_relative <= TOLERANCE,
                "layer {layer} {run:?}: worst {worst_relative:e}"
            );
            assert_eq!(moved, 0, "layer {layer} {run:?}");
        }
    }
}

/// A run of a seat's rows, `(seat, first, last)`.
type Run = (usize, usize, usize);
/// Whether a run's row and head answer NaN.
type Poisoned = dyn Fn(usize, usize) -> bool;

/// **A NaN or an infinity in a seen key or in a query answers a NaN head; the other heads and rows keep their numbers**
/// (on E2B's first sliding layer): a key of `+∞` meeting a negative query value (a `−∞` score), a NaN key, a query head
/// with an infinity and one with a NaN, beside clean rows: one before the NaN key's position, and one whose window has
/// passed it. The clean values within 2^-7 of the reference, every road the same bits.
///
/// **Mutation.** The `−∞` score left to weigh zero (`InfiniteIsNan` off) answers the first run's numbers.
#[test]
#[ignore = "opens the Metal device"]
fn a_nan_or_an_infinity_in_a_key_or_a_query_answers_a_nan_head() {
    let opened = &open!();
    let (shape, rows) = layout(35, 15, 1);
    let reading = reading(&shape, &rows, 0);
    let mut pool = Pool::new(512, 128, &[8, 50, 70], 0x6e4a_a100);
    let offset = reading.place.offset;
    let infinite_key = pool.index(0, 100, offset);
    pool.keys[infinite_key] = 0x7c00;
    let nan_key = pool.index(2, 300, offset + 5);
    pool.keys[nan_key] = 0x7e00;
    let buffers = PoolBuffers::new(&opened.device, &pool);
    let width = HEADS * reading.head;
    // (run, which heads of which rows are poisoned)
    let runs: [(Run, &Poisoned); 5] = [
        ((0, 110, 125), &|_, _| true),
        ((2, 390, 400), &|_, _| true),
        ((2, 200, 210), &|_, _| false),
        ((2, 900, 910), &|_, _| false),
        ((1, 500, 510), &|row, head| {
            (row, head) == (2, 3) || (row, head) == (7, 5)
        }),
    ];
    let (mut nan_heads, mut worst_relative, mut moved) = (0, 0.0_f64, 0);
    for (index, (run, poisoned)) in runs.into_iter().enumerate() {
        let tokens = run.2 - run.1 + 1;
        let mut q = queries(tokens, reading, 77 + index as u64);
        if run.0 == 0 {
            for row in 0..tokens {
                for head in 0..HEADS {
                    q[row * width + head * reading.head] = -0.5;
                }
            }
        }
        if run.0 == 1 {
            q[2 * width + 3 * reading.head + 7] = f32::INFINITY;
            q[7 * width + 5 * reading.head + 9] = f32::NAN;
        }
        let (got, differing) = three_roads(opened, (&pool, &buffers), reading, run, &q);
        moved += differing;
        let want = reference(&pool, reading, run, &q);
        for row in 0..tokens {
            for head in 0..HEADS {
                let at = row * width + head * reading.head;
                let values = &got[at..at + reading.head];
                if poisoned(row, head) {
                    assert!(
                        values.iter().all(|v| v.is_nan()),
                        "{run:?} row {row} head {head}"
                    );
                    nan_heads += 1;
                } else {
                    assert!(
                        values.iter().all(|v| v.is_finite()),
                        "{run:?} row {row} head {head}"
                    );
                    worst_relative =
                        worst_relative.max(worst(values, &want[at..at + reading.head]));
                }
            }
        }
    }
    println!(
        "gemma4_attention_poisoned nan_heads={nan_heads} worst_relative={worst_relative:.3e} roads_differing={moved}"
    );
    assert_eq!(nan_heads, (16 + 11) * HEADS + 2);
    assert!(worst_relative <= TOLERANCE, "worst {worst_relative:e}");
    assert_eq!(moved, 0);
}

/// **A later row's NaN value never reaches an earlier row of a walk's other row groups**: a 512-row walk from position 16
/// on the 31B's full layer and on E2B's first sliding layer, a NaN in every value of position 144 (a row of the walk's
/// ninth row group). The rows 16 to 143 answer the bits of their own 128-row walk and of their decode rows (each row's
/// reads clamped at its own end), every value finite; the rows from 144 on, which see the NaN, answer NaN in every head.
/// A position past a row group's last row weighs zero in each of its rows, and zero times NaN is NaN, so the walk clamps
/// a row group's value reads at its own last row. A NaN at a later row of the same sixteen still reaches the rows before
/// it in that group on the walk, at any piece size, as it always did.
///
/// **Mutation.** The value reads clamped at the walk's end (`total_positions`), as the walk had them before 2026-12-16,
/// answer NaN for rows 128 to 143.
#[test]
#[ignore = "opens the Metal device"]
fn a_later_rows_nan_value_reaches_no_earlier_row_group_of_the_walk() {
    let opened = &open!();
    let (small, small_rows) = layout(35, 15, 1);
    let (largest, largest_rows) = layout_31b(12);
    const NAN_AT: usize = 144;
    let run = (1_usize, 16_usize, 527_usize);
    let clean_rows = NAN_AT - run.1;
    for (shape, rows, layer) in [(&largest, &largest_rows, 5_usize), (&small, &small_rows, 0)] {
        let reading = reading(shape, rows, layer);
        let mut pool = Pool::new(rows.row_elements(), 128, &[8, 50, 70], 0x6e4a_a700);
        for element in 0..reading.key_heads * reading.head {
            let at = pool.index(run.0, NAN_AT, reading.place.offset + element);
            pool.values[at] = 0x7e00;
        }
        let buffers = PoolBuffers::new(&opened.device, &pool);
        let width = reading.heads * reading.head;
        let q = queries(run.2 - run.1 + 1, reading, 91 + layer as u64);
        let whole = prompt_rows(opened, (&pool, &buffers), reading, run, &q);
        let early = (run.0, run.1, NAN_AT - 1);
        let piece = prompt_rows(
            opened,
            (&pool, &buffers),
            reading,
            early,
            &q[..clean_rows * width],
        );
        let decoded = decode_rows(
            opened,
            (&pool, &buffers),
            reading,
            early,
            &q[..clean_rows * width],
        );
        let (head, finite) = (
            &whole[..clean_rows * width],
            whole[..clean_rows * width].iter().all(|v| v.is_finite()),
        );
        let after_nan = whole[clean_rows * width..].iter().all(|v| v.is_nan());
        let (against_piece, against_decode) = (differing(head, &piece), differing(head, &decoded));
        println!(
            "gemma4_attention_later_nan heads={} head={} window={:?} finite={finite} after_nan={after_nan} \
             against_piece={against_piece} against_decode={against_decode}",
            reading.heads, reading.head, reading.window
        );
        assert!(finite && after_nan, "layer {layer}");
        assert_eq!((against_piece, against_decode), (0, 0), "layer {layer}");
    }
}

/// **A sliding row reads its window and nothing below the chunk that holds it**: a seat of 10,240 positions whose keys
/// and values below position 9,472 (the chunk that holds 10,000's lowest seen position, 9,489) are NaN, and its rows
/// 10,000 to 10,015 answer the bits of the clean pool on every road, every value finite and within 2^-7 of the
/// reference. A walk whose first row's window starts in the chunk below the others' (rows 10,046 to 10,061, the first
/// seeing 9,535 on, the rest from 9,536), the values of 9,472 to 9,534 NaN: the first row answers NaN on every road (its
/// chunk holds them), the others the clean pool's bits on every road. On the full layer, the seat's last three rows
/// over all 10,240 positions answer the reference, every road the same bits.
///
/// **Mutation.** The prompt walk started at chunk 0, a decode row's partials written below its window and merged by
/// the combine, or a later row of a walk merging the chunk below its window, answer NaN on one road.
#[test]
#[ignore = "opens the Metal device"]
fn a_sliding_row_reads_its_window_alone() {
    let opened = &open!();
    let (shape, rows) = layout(35, 15, 1);
    let sliding = reading(&shape, &rows, 0);
    let full = reading(&shape, &rows, 4);
    let clean = Pool::new(512, 700, &[640, 8], 0x6e4a_a200);
    let clean_buffers = PoolBuffers::new(&opened.device, &clean);
    let run = (0_usize, 10_000_usize, 10_015_usize);
    let walk_first = (run.1 + 1 - 512) / 64 * 64;
    assert_eq!(walk_first, 9_472);
    let mut stale = Pool::new(512, 700, &[640, 8], 0x6e4a_a200);
    for position in 0..walk_first {
        for element in 0..sliding.head {
            let at = stale.index(0, position, sliding.place.offset + element);
            stale.keys[at] = 0x7e00;
            stale.values[at] = 0x7e00;
        }
    }
    let stale_buffers = PoolBuffers::new(&opened.device, &stale);
    let q = queries(16, sliding, 91);
    let (want, _) = three_roads(opened, (&clean, &clean_buffers), sliding, run, &q);
    let (got, moved) = three_roads(opened, (&stale, &stale_buffers), sliding, run, &q);
    let against_clean = differing(&got, &want);
    let finite = got.iter().all(|value| value.is_finite());
    let sliding_worst = worst(&got, &reference(&clean, sliding, run, &q));
    // a walk whose later rows skip its first chunk
    let edge = (0_usize, 10_046_usize, 10_061_usize);
    let mut edge_pool = Pool::new(512, 700, &[640, 8], 0x6e4a_a200);
    for position in 9_472..9_535 {
        for element in 0..sliding.head {
            let at = edge_pool.index(0, position, sliding.place.offset + element);
            edge_pool.values[at] = 0x7e00;
        }
    }
    let edge_buffers = PoolBuffers::new(&opened.device, &edge_pool);
    let edge_q = queries(16, sliding, 92);
    let (edge_want, _) = three_roads(opened, (&clean, &clean_buffers), sliding, edge, &edge_q);
    let (edge_got, edge_moved) =
        three_roads(opened, (&edge_pool, &edge_buffers), sliding, edge, &edge_q);
    let width = HEADS * sliding.head;
    let first_row_nan = edge_got[..width].iter().all(|value| value.is_nan());
    let edge_against_clean = differing(&edge_got[width..], &edge_want[width..]);
    let edge_finite = edge_got[width..].iter().all(|value| value.is_finite());
    let full_run = (0_usize, 10_237_usize, 10_239_usize);
    let full_q = queries(3, full, 93);
    let (full_got, full_moved) =
        three_roads(opened, (&clean, &clean_buffers), full, full_run, &full_q);
    let full_worst = worst(&full_got, &reference(&clean, full, full_run, &full_q));
    println!(
        "gemma4_attention_bounded rows={} walk_first={walk_first} against_clean={against_clean} finite={finite} worst_relative={sliding_worst:.3e} roads_differing={moved}; edge first_row_nan={first_row_nan} against_clean={edge_against_clean} finite={edge_finite} roads_differing={edge_moved}; full rows=3 positions=10240 worst_relative={full_worst:.3e} roads_differing={full_moved}",
        run.2 - run.1 + 1
    );
    assert!(finite);
    assert_eq!(against_clean, 0);
    assert_eq!(moved, 0);
    assert!(
        sliding_worst <= TOLERANCE,
        "sliding worst {sliding_worst:e}"
    );
    assert!(first_row_nan && edge_finite);
    assert_eq!((edge_against_clean, edge_moved), (0, 0));
    assert!(full_worst <= TOLERANCE, "full worst {full_worst:e}");
    assert_eq!(full_moved, 0);
}

/// **A block the pool hands on keeps an earlier request's rows, and a seat reading it answers its own finite bits**: a
/// seat whose last token is position 340 of a block that runs to 351, its positions 341 to 351 NaN and `−∞` (an earlier
/// request's leftovers), on E2B's first sliding and first full layer; the seat's rows 300 to 340 answer the bits of the
/// clean pool on every road. And a seat whose length is whole blocks (its last position 351), the next block's
/// positions 352 to 367 leftovers.
///
/// **Mutation.** A key or value read past the seat's last position unclamped answers NaN.
#[test]
#[ignore = "opens the Metal device"]
fn a_recycled_blocks_rows_past_a_seats_last_token_change_none_of_its_bits() {
    let opened = &open!();
    let (shape, rows) = layout(35, 15, 1);
    let readings = [reading(&shape, &rows, 0), reading(&shape, &rows, 4)];
    let clean = Pool::new(512, 128, &[8, 50, 70], 0x6e4a_a300);
    let clean_buffers = PoolBuffers::new(&opened.device, &clean);
    for (last, leftovers) in [(340_usize, 341_usize..352), (351, 352..368)] {
        let mut stale = Pool::new(512, 128, &[8, 50, 70], 0x6e4a_a300);
        for reading in readings {
            for position in leftovers.clone() {
                for element in 0..reading.head {
                    let at = stale.index(1, position, reading.place.offset + element);
                    let leftover = if element % 3 == 0 { 0xfc00 } else { 0x7e00 };
                    stale.keys[at] = leftover;
                    stale.values[at] = leftover;
                }
            }
        }
        let stale_buffers = PoolBuffers::new(&opened.device, &stale);
        for reading in readings {
            let run = (1, 300, last);
            let q = queries(last - 300 + 1, reading, 95);
            let (want, _) = three_roads(opened, (&clean, &clean_buffers), reading, run, &q);
            let (got, moved) = three_roads(opened, (&stale, &stale_buffers), reading, run, &q);
            let against_clean = differing(&got, &want);
            let finite = got.iter().all(|value| value.is_finite());
            println!(
                "gemma4_attention_recycled head={} seat_length={} against_clean={against_clean} finite={finite} roads_differing={moved}",
                reading.head,
                last + 1
            );
            assert!(finite, "head {} length {}", reading.head, last + 1);
            assert_eq!(
                against_clean,
                0,
                "head {} length {}",
                reading.head,
                last + 1
            );
            assert_eq!(moved, 0, "head {} length {}", reading.head, last + 1);
        }
    }
}

/// **The key/value write stores each row at its seat's position and the layer's place in half precision**, the bits of
/// `f32_to_fp16` for every finite value (a half subnormal or its flush to a zero of its sign, the device's class) and a
/// NaN for a NaN, **and nothing else**: E2B's second sliding layer (elements 256 to 511 of rows of 512) and the
/// two-key-head layout's full layer (rows of 1,024 whole), runs of three seats whose blocks lie shuffled, the values
/// spread over every binade a half holds, its subnormals, its overflow to infinity, both zeros and NaN.
///
/// **Mutation.** The row's offset left out writes the layer's values over its neighbour's.
#[test]
#[ignore = "opens the Metal device"]
fn the_gemma4_kv_write_stores_half_rows_at_their_place() {
    let opened = &open!();
    let Opened {
        device, kernels, ..
    } = opened;
    let runs = [
        (0_usize, 0_usize, 0_usize),
        (0, 17, 17),
        (1, 511, 512),
        (2, 900, 905),
        (2, 1119, 1119),
    ];
    for (name, layers, owning, key_heads, layer) in [
        ("e2b", 35_usize, 15_usize, 1_usize, 1_usize),
        ("two-key-heads", 10, 6, 2, 4),
    ] {
        let (shape, rows) = layout(layers, owning, key_heads);
        let reading = reading(&shape, &rows, layer);
        let pool = Pool::new(rows.row_elements(), 128, &[8, 50, 70], 0x6e4a_a400);
        let mut buffers = PoolBuffers::new(device, &pool);
        let width = key_heads * reading.head;
        let (mut keys, mut values) = (pool.keys.clone(), pool.values.clone());
        let (mut flushed, mut wrong) = (0, 0);
        let mut numbers = Numbers(0x6e4a_a401);
        let mut spread = |count: usize| -> Vec<f32> {
            (0..count)
                .map(|index| {
                    let unit = numbers.signed_unit();
                    match index % 11 {
                        0 => unit * 70_000.0,
                        1 => unit * 1e-6,
                        2 => unit * 1e-9,
                        3 => -0.0,
                        4 => 65_519.0,
                        5 => 65_520.0,
                        6 if index % 77 == 6 => f32::NAN,
                        _ => unit * (1 << (index % 13)) as f32,
                    }
                })
                .collect()
        };
        for (seat, first, last) in runs {
            let tokens = last - first + 1;
            let attention = shape_of(&pool, reading, first, tokens);
            for (side, expected) in [(true, &mut keys), (false, &mut values)] {
                let source = spread(tokens * width);
                let input = filled(device, &f32_bytes(&source));
                let plane = if side {
                    &mut buffers.keys
                } else {
                    &mut buffers.values
                };
                device
                    .run(&[kernels
                        .gemma4_kv_append(attention, &input, &buffers.tables[seat], plane)
                        .expect("a dispatch")])
                    .expect("it runs");
                for (row, position) in (first..=last).enumerate() {
                    for element in 0..width {
                        let at = pool.index(seat, position, reading.place.offset + element);
                        expected[at] = f32_to_fp16(source[row * width + element]);
                    }
                }
            }
        }
        for (got, want) in [(&buffers.keys, &keys), (&buffers.values, &values)] {
            let got: Vec<u16> = got
                .as_bytes()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| u16::from_le_bytes(*pair))
                .collect();
            for (got, want) in got.iter().zip(want.iter()) {
                let nan = |bits: u16| bits & 0x7c00 == 0x7c00 && bits & 0x03ff != 0;
                if got == want || (nan(*got) && nan(*want)) {
                    continue;
                }
                // a half subnormal flushed to a zero of its sign
                if want & 0x7c00 == 0 && got & 0x7fff == 0 && got & 0x8000 == want & 0x8000 {
                    flushed += 1;
                } else {
                    wrong += 1;
                }
            }
        }
        println!(
            "gemma4_kv_write {name} layer={layer} place={}+{} width={width} wrong={wrong} flushed={flushed}",
            reading.place.row, reading.place.offset
        );
        assert_eq!(wrong, 0, "{name}");
    }
}

/// **Gemma 4's key and value head norms written into the pool answer the kernels they replace, bit for bit**
/// (`gemma4_head_norm_pool`): for each run, `rms_norm_f32` then `gemma4_rotary_f32` (the key) and `gemma4_kv_append`
/// into one copy of the pool, the one dispatch into another, and the two whole planes compared, so a write outside
/// the run's rows shows too. E2B's second sliding layer (one key head of 256) and the two-key-head layout's full layer
/// (two of 512), runs of three seats whose blocks lie shuffled, from position zero and from far into a seat, the
/// source and the angle table read through views that begin past rows of other values. Muse Glimmer's sliding layer
/// (two key heads of 128) writes its values with no norm (`gemma4_pool_append_f32`): `gemma4_kv_append`'s rounding of the
/// projection's rows as they are.
///
/// **Mutation.** Write a head at the next position's row, or read the angles of the run's first row for every row:
/// a plane differs and this fails; norm Muse Glimmer's values, and its values plane differs.
#[test]
#[ignore = "opens the Metal device"]
fn the_gemma4_head_norm_into_the_pool_answers_the_kernels_it_replaces() {
    use crate::device::MetalView;
    use crate::shape::{RmsNormShape, RotaryPairing, RotaryShape};
    let Opened {
        device, kernels, ..
    } = &open!();
    let runs = [
        (0_usize, 0_usize, 0_usize),
        (0, 17, 17),
        (1, 509, 515),
        (2, 900, 916),
    ];
    let mut checked = 0;
    for (layers, owning, key_heads, layer, glimmer) in [
        (35_usize, 15_usize, 1_usize, 1_usize, false),
        (10, 6, 2, 4, false),
        (8, 8, 2, 0, true),
    ] {
        let (shape, rows) = if glimmer {
            layout_glimmer(layers)
        } else {
            layout(layers, owning, key_heads)
        };
        let reading = reading(&shape, &rows, layer);
        let pool = Pool::new(rows.row_elements(), 128, &[8, 50, 70], 0x6e4a_a410);
        let (mut want, mut got) = (
            PoolBuffers::new(device, &pool),
            PoolBuffers::new(device, &pool),
        );
        let head = reading.head;
        let width = key_heads * head;
        let mut numbers = Numbers(0x6e4a_a411);
        let frequencies: Vec<f64> = (0..head / 2)
            .map(|pair| 1_000_000_f64.powf(-2.0 * pair as f64 / head as f64))
            .collect();
        for (seat, first, last) in runs {
            let tokens = last - first + 1;
            // the run's rows begin past three rows of other values, as a run of a pass of several does
            let skipped = 3;
            let append = Gemma4AttentionShape::new(
                pool.paging(),
                (HEADS as u32, key_heads as u32, head as u32),
                tokens as u32,
                first as u32,
                reading.place.offset as u32,
                None,
            )
            .expect("a shape");
            let norm =
                RmsNormShape::new((tokens * key_heads) as u32, head as u32, 1e-6).expect("a norm");
            let rotary = RotaryShape::new(
                tokens as u32,
                key_heads as u32,
                head as u32,
                head as u32,
                RotaryPairing::Split,
            )
            .expect("a rotary");
            let positions: Vec<u32> = (0..skipped + tokens)
                .map(|row| (first + row) as u32)
                .rev()
                .collect();
            let angles = RotaryShape::new(
                (skipped + tokens) as u32,
                key_heads as u32,
                head as u32,
                head as u32,
                RotaryPairing::Split,
            )
            .expect("a rotary")
            .table_of(&frequencies, &positions)
            .expect("a table");
            let angles = filled(device, &f32_bytes(&angles));
            let (angles_at, angles_length) = (skipped * head * 4, tokens * head * 4);
            for side in [true, false] {
                // Muse Glimmer's values have no norm
                let values_normed = side || !glimmer;
                let source_values: Vec<f32> = (0..(skipped + tokens) * width)
                    .map(|_| numbers.signed_unit() * 5.0)
                    .collect();
                let weight: Vec<f32> = (0..head).map(|_| 1.0 + numbers.signed_unit()).collect();
                let (source, weight) = (
                    filled(device, &f32_bytes(&source_values)),
                    filled(device, &f32_bytes(&weight)),
                );
                let (at, length) = (skipped * width * 4, tokens * width * 4);
                let input = MetalView::new(&source, at, length).expect("a view");
                let mut normed = if values_normed {
                    let mut normed = filled(device, &vec![0_u8; length]);
                    device
                        .run(&[kernels
                            .rms_norm_f32(norm, input, &weight, &mut normed)
                            .expect("a norm")])
                        .expect("it runs");
                    normed
                } else {
                    filled(device, &f32_bytes(&source_values[skipped * width..]))
                };
                if side {
                    device
                        .run(&[kernels
                            .gemma4_rotary_f32(
                                rotary,
                                &mut normed,
                                MetalView::new(&angles, angles_at, angles_length).expect("a view"),
                            )
                            .expect("a rotary")])
                        .expect("it runs");
                }
                let (want_plane, got_plane) = if side {
                    (&mut want.keys, &mut got.keys)
                } else {
                    (&mut want.values, &mut got.values)
                };
                device
                    .run(&[kernels
                        .gemma4_kv_append(append, &normed, &want.tables[seat], want_plane)
                        .expect("an append")])
                    .expect("it runs");
                device
                    .run(&[kernels
                        .gemma4_head_norm_pool(
                            norm,
                            side.then(|| {
                                (
                                    rotary,
                                    MetalView::new(&angles, angles_at, angles_length)
                                        .expect("a view"),
                                )
                            }),
                            append,
                            MetalView::new(&source, at, length).expect("a view"),
                            (&weight, values_normed),
                            &got.tables[seat],
                            got_plane,
                        )
                        .expect("the one dispatch")])
                    .expect("it runs");
                checked += 1;
            }
        }
        for (name, want, got) in [
            ("keys", &want.keys, &got.keys),
            ("values", &want.values, &got.values),
        ] {
            let differing = want
                .as_bytes()
                .iter()
                .zip(got.as_bytes())
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(
                differing, 0,
                "{key_heads} key heads of {head}: {name} differ in {differing} bytes"
            );
        }
    }
    assert_eq!(checked, 24);
}

/// **The prompt walk's speed at every served Gemma 4 head layout** (diagnostic, prints `PROMPTWALK`; never a gate): E2B
/// (eight query heads over one key head), E4B (eight over two), the 12B (sixteen over eight sliding, over one full) and the
/// 31B (thirty-two over sixteen sliding, over four full; its GGUF and MLX releases alike), one seat of 32,768 positions,
/// a piece of 512 rows (the engine's `GEMMA4_PROMPT_ATTENTION_ROWS`) at the end of 2K, 8K, the middle and the end on the
/// full layer (width 512) and at the end of 8K and the end on the sliding layer (width 256). Each case runs at every row
/// form of [`row_forms`], the forms alternated run by run (sustained: no rest), best of the second half of 12 runs a
/// form, with the FLOPs of the scores and the values the causal rows read (`4 · heads · head · seen`), the ratio of two
/// row groups to one, and a digest of the output bits, so a walk's rewrite is held to its bits as it is timed (every
/// form's digest the same).
///
/// Each case runs on the kernel, on the walk's score loop at the whole unroll it ran before 2026-12-15 (its digest the
/// kernel's: the same ops in the same order), and on probe libraries that take a part of the walk away
/// (`KernelSet::compile_probing`, `ATTENTION_PROBE_*`): what the walk costs without that part. The probes' answers are
/// not attention, and a probe changes the code the compiler makes of the rest, so a part's cost is read only roughly.
#[test]
#[ignore = "a timing diagnostic"]
fn gemma4_prompt_walk_speed() {
    const POSITIONS: usize = 32_768;
    const PASS: usize = 512;
    let opened = open!();
    let layouts = [
        ("E2B", layout(5, 5, 1), 0_usize, 4_usize),
        ("E4B", layout(5, 5, 2), 0, 4),
        ("12B", layout_12b(6), 0, 5),
        ("31B", layout_31b(6), 0, 5),
    ];
    let probes: [(&str, Option<&str>); 11] = [
        ("kernel", None),
        (
            "the whole unroll",
            Some("#define GEMMA4_PROMPT_SCORE_UNROLL 64\n"),
        ),
        (
            "no score ops",
            Some("#define ATTENTION_PROBE_NO_SCORE_OPS 1\n"),
        ),
        (
            "no key loads",
            Some("#define ATTENTION_PROBE_NO_KEY_LOADS 1\n"),
        ),
        (
            "no value ops",
            Some("#define ATTENTION_PROBE_NO_VALUE_OPS 1\n"),
        ),
        (
            "no value loads",
            Some("#define ATTENTION_PROBE_NO_VALUE_LOADS 1\n"),
        ),
        (
            "no loads",
            Some(
                "#define ATTENTION_PROBE_NO_KEY_LOADS 1\n#define ATTENTION_PROBE_NO_VALUE_LOADS 1\n",
            ),
        ),
        ("no softmax", Some("#define ATTENTION_PROBE_NO_SOFTMAX 1\n")),
        (
            "no barriers",
            Some("#define ATTENTION_PROBE_NO_BARRIERS 1\n"),
        ),
        (
            "ops alone",
            Some(concat!(
                "#define ATTENTION_PROBE_NO_KEY_LOADS 1\n#define ATTENTION_PROBE_NO_VALUE_LOADS 1\n",
                "#define ATTENTION_PROBE_NO_SOFTMAX 1\n#define ATTENTION_PROBE_NO_BARRIERS 1\n"
            )),
        ),
        (
            "one row a sub-block",
            Some("#define ATTENTION_PROBE_ONE_ROW 1\n"),
        ),
    ];
    let forms = row_forms(&opened);
    // the kernel's digest of each case, which every form and the whole unroll must answer
    let mut kernel_digests: std::collections::HashMap<(&str, &str), u64> =
        std::collections::HashMap::new();
    for (name, (shape, rows), sliding_layer, full_layer) in layouts {
        let full = reading(&shape, &rows, full_layer);
        let sliding = reading(&shape, &rows, sliding_layer);
        let blocks = POSITIONS / BLOCK + 3;
        let pool = Pool::new(rows.row_elements(), blocks, &[POSITIONS / BLOCK], 0x5157);
        let buffers = PoolBuffers::new(&opened.device, &pool);
        for (probe, defines) in probes {
            let probing;
            let kernels = match defines {
                None => &opened.kernels,
                Some(text) => {
                    probing =
                        crate::kernels::KernelSet::compile_probing(&opened.device, Some(text))
                            .expect("a probe library");
                    &probing
                }
            };
            for (label, layer, first) in [
                ("full, 2K end", full, 2048 - PASS),
                ("full, 8K end", full, 8192 - PASS),
                ("full, middle", full, POSITIONS / 2 - PASS),
                ("full, end", full, POSITIONS - PASS),
                ("sliding, 8K end", sliding, 8192 - PASS),
                ("sliding, end", sliding, POSITIONS - PASS),
            ] {
                let queries = queries(PASS, layer, 0x77);
                let walk = Gemma4AttentionShape::new(
                    pool.paging(),
                    (
                        layer.heads as u32,
                        layer.key_heads as u32,
                        layer.head as u32,
                    ),
                    PASS as u32,
                    first as u32,
                    layer.place.offset as u32,
                    layer.window.map(|window| window as u32),
                )
                .expect("a shape");
                let query = half_queries(&opened, &queries);
                let mut outputs: Vec<MetalBuffer> = forms
                    .iter()
                    .map(|_| filled(&opened.device, &f32_bytes(&vec![0.0; queries.len()])))
                    .collect();
                let mut best = vec![f64::MAX; forms.len()];
                for run in 0..12 {
                    for (at, &row_groups) in forms.iter().enumerate() {
                        let report = opened
                            .device
                            .run(&[kernels
                                .gemma4_attention_prompt_walk(
                                    walk,
                                    row_groups,
                                    (&query, &buffers.tables[0]),
                                    (&buffers.keys, &buffers.values),
                                    (&mut outputs[at], None::<&mut MetalBuffer>),
                                    (crate::kernels::PromptPart::whole(walk.tokens()), None),
                                )
                                .expect("a dispatch")])
                            .expect("it runs");
                        if run >= 6 {
                            best[at] = best[at].min(report.gpu_seconds);
                        }
                    }
                }
                let seen: f64 = (first..first + PASS)
                    .map(|position| match layer.window {
                        Some(window) => (position + 1).min(window) as f64,
                        None => (position + 1) as f64,
                    })
                    .sum();
                let flops = 4.0 * layer.heads as f64 * layer.head as f64 * seen;
                let mut digests = Vec::new();
                for (at, &row_groups) in forms.iter().enumerate() {
                    let bits = read_f32s(&outputs[at]);
                    let digest = bits.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, value| {
                        (hash ^ u64::from(value.to_bits())).wrapping_mul(0x0100_0000_01b3)
                    });
                    digests.push(digest);
                    println!(
                        "PROMPTWALK [{probe}] {name} {}/{}x{} {label} rows={}: {:.3} ms, {:.1} TFLOPS, ratio {:.3}, digest {digest:016x}",
                        layer.heads,
                        layer.key_heads,
                        layer.head,
                        16 * row_groups,
                        best[at] * 1e3,
                        flops / best[at] / 1e12,
                        best[at] / best[0]
                    );
                }
                // the kernel and the whole unroll answer attention: every row form the same bits, and the whole unroll the kernel's
                // (the other probes' answers are not attention, and "no barriers" races)
                match probe {
                    "kernel" | "the whole unroll" => {
                        assert!(
                            digests.iter().all(|digest| *digest == digests[0]),
                            "{probe} {name} {label}: the row forms' digests differ"
                        );
                        if probe == "kernel" {
                            kernel_digests.insert((name, label), digests[0]);
                        } else {
                            assert_eq!(
                                Some(&digests[0]),
                                kernel_digests.get(&(name, label)),
                                "{name} {label}: the whole unroll's digest is not the kernel's"
                            );
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

/// The part cuts of the split roads: whole chunks, the last part open (`u32::MAX`), every one of them past a row's
/// reach writing nothing.
const PART_CUTS: [u32; 5] = [0, 64, 192, 512, 704];

/// The part `[begin, end)` of the cut at `index`, the last open.
fn part_of(index: usize) -> (u32, u32) {
    let end = PART_CUTS.get(index + 1).copied().unwrap_or(u32::MAX);
    (PART_CUTS[index], end)
}

/// **`seat`'s table for one part**: every block wholly outside `[begin, end)` mapped to the pool's `poison` block (NaN
/// keys and values), so a kernel that reads past its part answers NaN, and one that writes records past its part
/// writes NaN ones (the stream window's road: a part's table maps only what the window holds).
fn part_table(
    device: &MetalDevice,
    pool: &Pool,
    seat: usize,
    (begin, end): (u32, u32),
    poison: u32,
) -> MetalBuffer {
    let table: Vec<u8> = pool.tables[seat]
        .iter()
        .enumerate()
        .map(|(index, &block)| {
            let first = (index * BLOCK) as u64;
            let inside = first + BLOCK as u64 > u64::from(begin) && first < u64::from(end);
            if inside { block } else { poison }
        })
        .flat_map(u32::to_le_bytes)
        .collect();
    filled(device, &table)
}

/// **The prompt walk over `run` in the parts of [`PART_CUTS`]**, a carry between them, the half copy written by the
/// last, at every row form of [`row_forms`] (each form's bits the same).
fn prompt_rows_in_parts(
    opened: &Opened,
    (pool, buffers, poison): (&Pool, &PoolBuffers, u32),
    reading: Reading,
    (seat, first, last): (usize, usize, usize),
    queries: &[f32],
) -> Vec<f32> {
    let Opened {
        device, kernels, ..
    } = opened;
    let shape = shape_of(pool, reading, first, last - first + 1);
    let query = half_queries(opened, queries);
    let mut answer: Option<Vec<f32>> = None;
    for row_groups in row_forms(opened) {
        let mut output = filled(device, &f32_bytes(&vec![f32::NAN; queries.len()]));
        let mut copy = filled(device, &vec![0xff_u8; queries.len() * 2]);
        let carry_bytes = crate::kernels::gemma4_prompt_carry_bytes(shape);
        let mut carry = filled(device, &f32_bytes(&vec![f32::NAN; carry_bytes / 4]));
        for index in 0..PART_CUTS.len() {
            let (begin, end) = part_of(index);
            let table = part_table(device, pool, seat, (begin, end), poison);
            let part = crate::kernels::PromptPart::of(
                begin,
                end,
                index == 0,
                end == u32::MAX,
                shape.tokens(),
            );
            let carry_view =
                crate::device::MetalViewMut::new(&mut carry, 0, carry_bytes).expect("the carry");
            device
                .run(&[kernels
                    .gemma4_attention_prompt_walk(
                        shape,
                        row_groups,
                        (&query, &table),
                        (&buffers.keys, &buffers.values),
                        (&mut output, Some(&mut copy)),
                        (part, Some(carry_view)),
                    )
                    .expect("a dispatch")])
                .expect("it runs");
        }
        let mut converted = filled(device, &vec![0_u8; queries.len() * 2]);
        device
            .run(&[kernels
                .convert_f16(queries.len() as u32, &output, &mut converted)
                .expect("a conversion")])
            .expect("it runs");
        assert_eq!(
            copy.as_bytes(),
            converted.as_bytes(),
            "the half copy of the parts, {row_groups} row groups"
        );
        let got = read_f32s(&output);
        match &answer {
            None => answer = Some(got),
            Some(want) => assert_eq!(
                differing(&got, want),
                0,
                "{row_groups} row groups in parts against one"
            ),
        }
    }
    answer.expect("a form")
}

/// **The decode partials over `run` in the parts of [`PART_CUTS`]**, one partials buffer, then the one combine.
fn decode_rows_in_parts(
    opened: &Opened,
    (pool, buffers, poison): (&Pool, &PoolBuffers, u32),
    reading: Reading,
    (seat, first, last): (usize, usize, usize),
    queries: &[f32],
) -> Vec<f32> {
    let Opened {
        device, kernels, ..
    } = opened;
    let shape = shape_of(pool, reading, first, last - first + 1);
    let query = filled(device, &f32_bytes(queries));
    let mut partials = filled(
        device,
        &f32_bytes(&vec![f32::NAN; shape.partials_bytes() / 4]),
    );
    let mut output = filled(device, &f32_bytes(&vec![f32::NAN; queries.len()]));
    for index in 0..PART_CUTS.len() {
        let (begin, end) = part_of(index);
        let table = part_table(device, pool, seat, (begin, end), poison);
        device
            .run(&[kernels
                .gemma4_attention_partials_in_part(
                    shape,
                    (&query, &table),
                    (&buffers.keys, &buffers.values),
                    &mut partials,
                    (begin, end),
                )
                .expect("a dispatch")])
            .expect("it runs");
    }
    device
        .run(&[kernels
            .gemma4_attention_combine(shape, &partials, &mut output)
            .expect("a dispatch")])
        .expect("it runs");
    read_f32s(&output)
}

/// **Gemma 4's attention in parts answers the whole span's bits** (ADR-0069 B3, the stream window's road): the prompt
/// walk over the parts of [`PART_CUTS`] with a carry between them, and the decode partials of each part into one buffer
/// before the one combine, each give every row of every run the bits of the one resident dispatch, on a sliding layer
/// (a part wholly below a row's window carries it unchanged) and a full layer, E2B's layout, and on the 31B's full layer
/// (32 query heads over 4 of 512, whose walk runs two row groups a threadgroup; [`prompt_rows_in_parts`] runs both
/// forms).
///
/// Each part reads through a table whose blocks outside the part are a block of NaN keys and values, as the stream
/// window maps only the blocks it holds: a part that reads or writes past its own chunks answers NaN.
///
/// **Mutation.** A part after the first that starts from nothing (the carry not read) moves every row whose window
/// reaches back past the first cut; a decode part that writes the records of chunks outside its part (the part bound
/// dropped from `gemma4_attention_partials`) writes NaN records over the good ones and moves the rows that read them.
#[test]
#[ignore = "opens the Metal device"]
fn the_gemma4_attention_in_parts_answers_the_whole_spans_bits() {
    let opened = &open!();
    let e2b = layout(35, 15, 1);
    let big = layout_31b(6);
    for ((shape, rows), layer) in [(&e2b, 0_usize), (&e2b, 4), (&e2b, 19), (&big, 5)] {
        let reading = reading(shape, rows, layer);
        // one block more than the seats hold: the poison block, NaN keys and values
        let mut pool = Pool::new(
            rows.row_elements(),
            129,
            &[8, 50, 70],
            0x6e4a_b000 + layer as u64,
        );
        let held: std::collections::BTreeSet<u32> = pool.tables.iter().flatten().copied().collect();
        let poison = (0..129_u32)
            .find(|block| !held.contains(block))
            .expect("a free block");
        let span = pool.row * BLOCK;
        for side in [&mut pool.keys, &mut pool.values] {
            side[poison as usize * span..][..span].fill(0x7e00);
        }
        let buffers = PoolBuffers::new(&opened.device, &pool);
        let mut moved = 0;
        for (index, run) in RUNS.into_iter().enumerate() {
            let q = queries(run.2 - run.1 + 1, reading, (layer * 10 + index) as u64 + 7);
            let whole = prompt_rows(opened, (&pool, &buffers), reading, run, &q);
            moved += differing(
                &prompt_rows_in_parts(opened, (&pool, &buffers, poison), reading, run, &q),
                &whole,
            );
            moved += differing(
                &decode_rows_in_parts(opened, (&pool, &buffers, poison), reading, run, &q),
                &decode_rows(opened, (&pool, &buffers), reading, run, &q),
            );
        }
        println!(
            "gemma4_attention_in_parts layer={layer} head={} window={:?} differing={moved}",
            reading.head, reading.window
        );
        assert_eq!(moved, 0, "layer {layer}");
    }
}
