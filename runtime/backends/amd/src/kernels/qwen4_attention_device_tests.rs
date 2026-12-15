// =============================================================================
// File: qwen4_attention_device_tests.rs
// Description: Qwen4-35B-A3B's attention on the card (ADR-0068, the mixed engine's `AttentionFlashWideQ16Kv2`, its
//              head-rows twin `AttentionHeadRowsQ16Kv2` and `AttentionWideIndexed`): sixteen gated query heads of 256
//              over two key heads, eight to a key head, at a compact cache row of 512 whose key blocks carry a row of
//              block keys, dense and under the sparse attention's masks, against a binary64 host softmax over random
//              data, each row's bits alone against the same row inside a pass of 2, 8 and 32 rows, and the head-rows
//              program's every row against the grouped program's bits; and the twins over one rank's key head of a
//              tensor group (`AttentionFlashWideQ8Kv1`, `AttentionHeadRowsQ8Kv1`, `AttentionWideIndexedKv1`,
//              `KvAppendBatched256Indexed`) over that key head's own cache of 256-wide rows and 18-row key blocks
//              against the whole programs, head for head.
// Example: cargo test -p tenta-backend-amd --features amd --lib qwen4_attention -- --ignored --nocapture
// =============================================================================

//! **What the program promises** before the engine chains it: a causal chunk within `5e-3` of a binary64 softmax over
//! the same half-precision keys, values and query (the tolerance `AttentionFlashH128` and the routed engine's
//! attention are held to; the program's sums are the matrix unit's), query head `h` reading key head `h / 8`, over a
//! paged cache whose block table is not the identity; and a row's bits are its own, the same alone and at several
//! places of a 16-row tile in chunks of 2, 8 and 32 rows.

use super::chunk::RowVa;
use super::gemm::{half_bits, half_value};
use super::program::{Dispatch, Program};
use super::qwen::{
    DispatchRunner, attention_arguments, attention_flash_wide_arguments, attention_sliced_arguments,
};
use crate::memory::MemoryBuffer;

const HEADS: usize = 16;
const KV_HEADS: usize = 2;
const GROUP: usize = HEADS / KV_HEADS;
const HEAD: usize = 256;
/// The query row (every query head of a token) and the answer's row.
const ROW: usize = HEADS * HEAD;
/// The cache row: the two key heads of a position.
const KV_ROW: usize = KV_HEADS * HEAD;
const BLOCK: usize = 16;
/// A pool block's key rows: its sixteen positions' and the row of its block keys (ADR-0068 §9).
const KEY_BLOCK_ROWS: usize = 17;
/// The half the block keys' row holds here: a NaN, which a reader that took it for a key would carry into its answer.
const BLOCK_KEY_ROW_BITS: u16 = 0x7e00;
/// The tolerance `AttentionFlashH128` is held to (`examples/qwen3-ops.rs`).
const ATTENTION_TOLERANCE: f64 = 5e-3;

/// A deterministic value in `[-1.96, 1.96]`, a function of the seed and the index only.
fn pseudo_random(seed: u64, index: usize) -> f32 {
    let mut value = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(index as u64)
        .wrapping_mul(1_442_695_040_888_963_407);
    value ^= value >> 33;
    ((value % 2_003) as f32 - 1_001.0) / 512.0
}

fn upload(runner: &DispatchRunner, bytes: &[u8]) -> MemoryBuffer {
    let mut buffer = runner
        .allocate_device(bytes.len().max(4) as u64)
        .expect("a buffer");
    buffer.write(0, bytes).expect("written");
    buffer
}

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// A block table that is not the identity: entry `i` of `blocks` names block `blocks - 1 - i`.
fn reversed_table(blocks: usize) -> Vec<u32> {
    (0..blocks)
        .map(|entry| (blocks - 1 - entry) as u32)
        .collect()
}

fn table_bytes(table: &[u32]) -> Vec<u8> {
    table.iter().flat_map(|entry| entry.to_le_bytes()).collect()
}

fn words_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// The paged cache of `positions` positions, as the block table places them: position `p` at
/// slot `p % 16` of block `table[p / 16]`. Every element is `value(position, element)`.
fn paged(
    table: &[u32],
    positions: usize,
    rows: usize,
    value: impl Fn(usize, usize) -> f32,
) -> Vec<u8> {
    paged_beside(table, positions, rows, value, 0)
}

/// [`paged`] with every row of a block past the written positions' blocks `unwritten` (their last block's rows past
/// them zero).
fn paged_beside(
    table: &[u32],
    positions: usize,
    rows: usize,
    value: impl Fn(usize, usize) -> f32,
    unwritten: u16,
) -> Vec<u8> {
    let mut cache = vec![unwritten; table.len() * rows * KV_ROW];
    for position in positions..positions.next_multiple_of(BLOCK) {
        let at = (table[position / BLOCK] as usize * rows + position % BLOCK) * KV_ROW;
        cache[at..at + KV_ROW].fill(0);
    }
    for block in 0..table.len() {
        for row in BLOCK..rows {
            let at = (block * rows + row) * KV_ROW;
            cache[at..at + KV_ROW].fill(BLOCK_KEY_ROW_BITS);
        }
    }
    for position in 0..positions {
        let at = (table[position / BLOCK] as usize * rows + position % BLOCK) * KV_ROW;
        for element in 0..KV_ROW {
            cache[at + element] = half_bits(value(position, element));
        }
    }
    cache.iter().flat_map(|half| half.to_le_bytes()).collect()
}

/// A row's mask words: a function of its position alone, its own block always selected, about half the others.
fn mask_row(position: usize, words: usize) -> Vec<u32> {
    let mut mask: Vec<u32> = (0..words)
        .map(|word| {
            let bits = pseudo_random(0x5e4, position * words + word).to_bits();
            bits ^ bits.rotate_left(13)
        })
        .collect();
    mask[position / 4 / 32] |= 1 << (position / 4 % 32);
    mask
}

/// **A sparse row's mask, as the indexer's selections fall**: whole tiles of four blocks chosen by the tile and the
/// row's run of 32 positions (neighbouring rows choose alike, so many tiles are hidden from a whole wave), about one
/// tile in five, tile 0 left out for half the runs (their rows see no key until a later tile), and the row's own block.
fn sparse_row(position: usize, words: usize) -> Vec<u32> {
    let mut mask = vec![0_u32; words];
    for tile in 0..words * 8 {
        let draw = pseudo_random(0x5e5, (position / 32) * 4_096 + tile);
        let leaves_tile_zero = tile == 0 && (position / 32) % 2 == 1;
        if draw > 1.2 && !leaves_tile_zero {
            mask[tile / 8] |= 0xf << (tile % 8 * 4);
        }
    }
    mask[position / 4 / 32] |= 1 << (position / 4 % 32);
    mask
}

fn selected(mask: Option<&[u32]>, step: usize) -> bool {
    mask.is_none_or(|mask| mask[step / 4 / 32] >> (step / 4 % 32) & 1 == 1)
}

fn key(position: usize, element: usize) -> f32 {
    half_value(half_bits(
        pseudo_random(0x5e1, position * KV_ROW + element) * 0.4,
    ))
}

/// The element of each key head's value row that holds the signed-zero edge ([`value`]).
const ZERO_EDGE_ELEMENT: usize = 7;

/// The value at `position`: a draw, except each key head's [`ZERO_EDGE_ELEMENT`], which is `-1` in the first key tile
/// and `-0` past it, so a row that sees no key of that tile answers a zero there whose sign a walk could turn: a
/// program that weighed the tile's hidden keys before the row's first seen key and then scaled the negative sum by its
/// factor of zero would answer `-0`, a program that skipped the tile `+0`.
fn value(position: usize, element: usize) -> f32 {
    if element % HEAD == ZERO_EDGE_ELEMENT {
        return if position < BLOCK { -1.0 } else { -0.0 };
    }
    half_value(half_bits(pseudo_random(0x5e2, position * KV_ROW + element)))
}

/// The query of `position`: a function of the position alone, so a row is the same row in any
/// chunk. The program converts it to half precision, and so does the reference.
fn query(position: usize, element: usize) -> f32 {
    pseudo_random(0x5e3, position * ROW + element) * 0.4
}

/// The cache of every test: `positions` positions behind a reversed table.
struct Cache {
    keys: MemoryBuffer,
    values: MemoryBuffer,
    table: MemoryBuffer,
}

fn cache(runner: &DispatchRunner, positions: usize) -> Cache {
    cache_in(runner, positions, positions.div_ceil(BLOCK) + 1)
}

/// The cache of `positions` positions in a table of `blocks` blocks.
fn cache_in(runner: &DispatchRunner, positions: usize, blocks: usize) -> Cache {
    let table = reversed_table(blocks);
    Cache {
        keys: upload(runner, &paged(&table, positions, KEY_BLOCK_ROWS, key)),
        values: upload(runner, &paged(&table, positions, BLOCK, value)),
        table: upload(runner, &table_bytes(&table)),
    }
}

/// The cache of `positions` positions in a table of `blocks` blocks, every block past theirs NaN: a block no position
/// of the chunk reaches holds whatever it held, which no tile a row walks may let into its answer.
fn cache_beside_unwritten_blocks(
    runner: &DispatchRunner,
    positions: usize,
    blocks: usize,
) -> Cache {
    let table = reversed_table(blocks);
    Cache {
        keys: upload(
            runner,
            &paged_beside(&table, positions, KEY_BLOCK_ROWS, key, BLOCK_KEY_ROW_BITS),
        ),
        values: upload(
            runner,
            &paged_beside(&table, positions, BLOCK, value, BLOCK_KEY_ROW_BITS),
        ),
        table: upload(runner, &table_bytes(&table)),
    }
}

/// A mask's words a row and the rows' words by position and word count.
type MaskRows = (usize, fn(usize, usize) -> Vec<u32>);

/// **The workgroups a prompt attention program of Qwen4's geometry takes for a chunk of `count` rows**: the grouped
/// program a 16-token tile and key head (its eight query heads one wave each), the head-rows program a pair of tokens
/// and key head (one wave).
fn prompt_workgroups(program: Program, count: usize) -> u32 {
    let workgroups = if program == Program::AttentionHeadRowsQ16Kv2 {
        count.div_ceil(program.query_tile()) * KV_HEADS
    } else {
        count.div_ceil(16) * HEADS / program.heads_per_workgroup()
    };
    workgroups as u32
}

/// One dispatch of `program` over the chunk of `count` queries from `first` (query rows at `input`, answers at
/// `output`), under the masks at `masks` (the buffer's address and its words a row) where given.
#[allow(clippy::too_many_arguments)]
fn prompt_dispatch(
    program: Program,
    output: u64,
    input: u64,
    cache: &Cache,
    first: usize,
    count: usize,
    masks: Option<(u64, usize)>,
    every_tile: bool,
) -> Dispatch {
    let mut arguments = attention_flash_wide_arguments(
        output,
        input,
        cache.keys.va(),
        cache.values.va(),
        first,
        0,
        count,
        RowVa::flat(cache.table.va()),
    );
    if let Some((at, words)) = masks {
        arguments.push((0x40, at));
        arguments.push((0x48, words as u64));
        if every_tile {
            arguments.push((0x4c, 1));
        }
    }
    Dispatch {
        program,
        barrier: true,
        workgroups: prompt_workgroups(program, count),
        arguments,
    }
}

/// `AttentionFlashWideQ16Kv2` over the chunk of `count` queries from `first`, its answer row-major
/// (`count x 4,096`).
fn attend_on_card(
    runner: &mut DispatchRunner,
    cache: &Cache,
    first: usize,
    count: usize,
    mask: Option<MaskRows>,
) -> Vec<f32> {
    attend_walking(runner, cache, first, count, mask, false)
}

/// [`attend_on_card`], every key tile walked where `every_tile` (`0x4c`): no tile the mask hides from the whole wave is
/// skipped.
fn attend_walking(
    runner: &mut DispatchRunner,
    cache: &Cache,
    first: usize,
    count: usize,
    mask: Option<MaskRows>,
    every_tile: bool,
) -> Vec<f32> {
    attend_with(
        runner,
        Program::AttentionFlashWideQ16Kv2,
        cache,
        first,
        count,
        mask,
        every_tile,
    )
}

/// [`attend_walking`] on `program`, one of Qwen4's two prompt attention programs.
fn attend_with(
    runner: &mut DispatchRunner,
    program: Program,
    cache: &Cache,
    first: usize,
    count: usize,
    mask: Option<MaskRows>,
    every_tile: bool,
) -> Vec<f32> {
    let queries: Vec<f32> = (0..count * ROW)
        .map(|index| query(first + index / ROW, index % ROW))
        .collect();
    let input = upload(runner, &floats(&queries));
    let output = upload(runner, &vec![0xff; count * ROW * 4]);
    let masks: Vec<u32> = mask.map_or_else(Vec::new, |(words, row_of)| {
        (0..count)
            .flat_map(|row| row_of(first + row, words))
            .collect()
    });
    let masks_buffer = upload(runner, &words_bytes(&masks));
    runner
        .submit(&[prompt_dispatch(
            program,
            output.va(),
            input.va(),
            cache,
            first,
            count,
            mask.map(|(words, _)| (masks_buffer.va(), words)),
            every_tile,
        )])
        .expect("the prompt attention runs");
    output.read_f32(0, count * ROW).expect("read")
}

/// A binary64 causal softmax of head `head` of the query at `position`, over the half-precision
/// keys and values of positions `0..=position`, key head `head / 8`.
fn attend_on_host(position: usize, head: usize, mask: Option<&[u32]>) -> Vec<f64> {
    let scale = 1.0 / (HEAD as f64).sqrt();
    let kv = head / GROUP;
    let q: Vec<f64> = (0..HEAD)
        .map(|d| f64::from(half_value(half_bits(query(position, head * HEAD + d)))))
        .collect();
    let scores: Vec<f64> = (0..=position)
        .map(|step| {
            if !selected(mask, step) {
                return f64::NEG_INFINITY;
            }
            (0..HEAD)
                .map(|d| q[d] * f64::from(key(step, kv * HEAD + d)))
                .sum::<f64>()
                * scale
        })
        .collect();
    let best = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = scores.iter().map(|score| (score - best).exp()).collect();
    let total: f64 = weights.iter().sum();
    (0..HEAD)
        .map(|d| {
            weights
                .iter()
                .enumerate()
                .map(|(step, weight)| weight * f64::from(value(step, kv * HEAD + d)))
                .sum::<f64>()
                / total
        })
        .collect()
}

/// **The prompt attention answers the reference and a row's bits are its own.**
///
/// Chunks of 37 from position 21, of one token at 0, of 64 from 0 and of 100 from 300 (a history of 25 blocks behind
/// a reversed table), every head of every row within `5e-3` of [`attend_on_host`]; then the row of position 205 alone
/// and inside chunks of 2, 8 and 32 rows at different places of their tiles, the same 4,096 bits each time.
///
/// **Mutation caught:** the four-to-a-key-head program (`AttentionFlashWideQ16`, which reads a cache row of 1,024 and
/// key head `h / 4`), an identity block table assumed, a causal bound off by one, or a row whose answer depends on its
/// tile's neighbours.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_qwen4_prompt_attention_answers_the_reference_and_a_rows_bits_are_its_own() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let cache = cache(&runner, 400);
    let words = 4;
    let mut worst = 0.0_f64;
    for ((first, count), masked) in [(21, 37), (0, 1), (0, 64), (300, 100)]
        .into_iter()
        .flat_map(|chunk| [(chunk, false), (chunk, true)])
    {
        let got = attend_on_card(
            &mut runner,
            &cache,
            first,
            count,
            masked.then_some((words, mask_row as fn(usize, usize) -> Vec<u32>)),
        );
        for row in 0..count {
            let mask = masked.then(|| mask_row(first + row, words));
            for head in 0..HEADS {
                let want = attend_on_host(first + row, head, mask.as_deref());
                for (d, expected) in want.iter().enumerate() {
                    let value = got[row * ROW + head * HEAD + d];
                    assert!(value.is_finite(), "row {row} head {head}: {value}");
                    worst = worst.max((f64::from(value) - expected).abs());
                }
            }
        }
        println!(
            "qwen4-attention prompt first={first} count={count} masked={masked} max_error={worst:.9}"
        );
        assert!(
            worst <= ATTENTION_TOLERANCE,
            "chunk {first}+{count}: {worst} past {ATTENTION_TOLERANCE}"
        );
    }
    let position = 205;
    let alone = attend_on_card(&mut runner, &cache, position, 1, None);
    let every: fn(usize, usize) -> Vec<u32> = |_, words| vec![u32::MAX; words];
    let random: fn(usize, usize) -> Vec<u32> = mask_row;
    let all = attend_on_card(&mut runner, &cache, position, 1, Some((words, every)));
    assert!(
        all.iter()
            .zip(&alone)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "a mask of every block differs from no mask"
    );
    let masked_alone = attend_on_card(&mut runner, &cache, position, 1, Some((words, random)));
    for (count, offset) in [
        (2, 0),
        (2, 1),
        (8, 0),
        (8, 7),
        (8, 3),
        (32, 0),
        (32, 31),
        (32, 13),
        (32, 21),
    ] {
        let first = position - offset;
        let chunk = attend_on_card(&mut runner, &cache, first, count, None);
        let row = &chunk[offset * ROW..(offset + 1) * ROW];
        let masked_chunk = attend_on_card(&mut runner, &cache, first, count, Some((words, random)));
        let masked_row = &masked_chunk[offset * ROW..(offset + 1) * ROW];
        let differing = row
            .iter()
            .zip(&alone)
            .chain(masked_row.iter().zip(&masked_alone))
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!(
            "qwen4-attention prompt row={position} chunk={count} at={offset} differing={differing}"
        );
        assert_eq!(differing, 0, "a chunk of {count} with the row at {offset}");
    }
}

/// **The decode reader at eight query heads to a key head answers the reference**: `AttentionWideIndexed` (the reader a
/// one-row step of Qwen4's geometry dispatches, one workgroup a query head) over 1, 38, 205 and 400 positions behind a
/// reversed table, dense and under a mask, every head within `5e-3` of [`attend_on_host`] at the last position; a
/// mask of every block answers the dense reader's bits.
///
/// **Mutation caught:** a group of four (key head `h / 4`, past the two key heads of a 512-element cache row), the
/// cache row of the 1,024-element geometry, a reader that stops a position short, a key read at its block-table row
/// (the block keys' row is NaN here), or a position read whose block the mask leaves out.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_qwen4_decode_reader_answers_the_reference() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let cache = cache(&runner, 400);
    let words = 4;
    let mut worst = 0.0_f64;
    let decode = |runner: &mut DispatchRunner, positions: usize, mask: Option<&[u32]>| {
        let position = positions - 1;
        let queries: Vec<f32> = (0..ROW).map(|element| query(position, element)).collect();
        let input = upload(runner, &floats(&queries));
        let output = upload(runner, &vec![0xff; ROW * 4]);
        let mask_buffer = upload(runner, &words_bytes(mask.unwrap_or(&[])));
        let mut arguments = attention_arguments(
            output.va(),
            input.va(),
            cache.keys.va(),
            cache.values.va(),
            positions,
            HEADS,
            GROUP,
            KV_ROW,
            1.0 / (HEAD as f32).sqrt(),
            0,
            false,
            RowVa::flat(cache.table.va()),
        );
        if mask.is_some() {
            arguments.push((0x80, mask_buffer.va()));
            arguments.push((0x88, words as u64));
        }
        runner
            .submit(&[Dispatch {
                program: Program::AttentionWideIndexed,
                barrier: true,
                workgroups: HEADS as u32,
                arguments,
            }])
            .expect("the decode reader runs");
        output.read_f32(0, ROW).expect("read")
    };
    for (positions, masked) in [1, 38, 205, 400]
        .into_iter()
        .flat_map(|positions| [(positions, false), (positions, true)])
    {
        let position = positions - 1;
        let mask = masked.then(|| mask_row(position, words));
        let got = decode(&mut runner, positions, mask.as_deref());
        if masked {
            let every = decode(&mut runner, positions, Some(&[u32::MAX; 4]));
            let dense = decode(&mut runner, positions, None);
            assert!(
                every
                    .iter()
                    .zip(&dense)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "a mask of every block differs from the dense reader at {positions} positions"
            );
        }
        for head in 0..HEADS {
            for (d, expected) in attend_on_host(position, head, mask.as_deref())
                .iter()
                .enumerate()
            {
                let value = got[head * HEAD + d];
                assert!(
                    value.is_finite(),
                    "positions {positions} head {head}: {value}"
                );
                worst = worst.max((f64::from(value) - expected).abs());
            }
        }
        println!(
            "qwen4-attention decode positions={positions} masked={masked} max_error={worst:.9}"
        );
        assert!(
            worst <= ATTENTION_TOLERANCE,
            "{positions} positions: {worst} past {ATTENTION_TOLERANCE}"
        );
    }
}

/// **A key tile the mask hides from every row of a wave is skipped, and the skip changes no bit.** Over 1,200 positions
/// behind a reversed table, chunks of 100 from 1,000, of 64 from 0 and of 37 from 700 under [`sparse_row`]'s masks
/// (whole tiles chosen alike by neighbouring rows, tile 0 hidden from half the runs) and under the random masks of
/// [`mask_row`]: the program that skips answers the bits of the one told to walk every tile (`0x4c`), and every head of
/// every row is within `5e-3` of [`attend_on_host`].
///
/// **Mutation caught:** a skip decided by one lane's row rather than the wave's sixteen, a word read for the wrong tile
/// (the next word's bits, or a block's bit past the tile's four), a skipped tile that still moves a row's maximum or
/// its total, or a row with no key seen yet whose sums the skip leaves different from the walk's.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_qwen4_prompt_attention_skips_hidden_tiles_bit_for_bit() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let positions = 1_200;
    let cache = cache(&runner, positions);
    let words = (positions / 4).div_ceil(32);
    let sparse: fn(usize, usize) -> Vec<u32> = sparse_row;
    let random: fn(usize, usize) -> Vec<u32> = mask_row;
    for (first, count) in [(1_000, 100), (0, 64), (700, 37)] {
        for (name, rows) in [("sparse", sparse), ("random", random)] {
            let skipping = attend_walking(
                &mut runner,
                &cache,
                first,
                count,
                Some((words, rows)),
                false,
            );
            let walking =
                attend_walking(&mut runner, &cache, first, count, Some((words, rows)), true);
            let differing = skipping
                .iter()
                .zip(&walking)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let mut worst = 0.0_f64;
            for row in 0..count {
                let mask = rows(first + row, words);
                for head in 0..HEADS {
                    let want = attend_on_host(first + row, head, Some(&mask));
                    for (d, expected) in want.iter().enumerate() {
                        let value = skipping[row * ROW + head * HEAD + d];
                        assert!(value.is_finite(), "row {row} head {head}: {value}");
                        worst = worst.max((f64::from(value) - expected).abs());
                    }
                }
            }
            println!(
                "qwen4-attention skip first={first} count={count} mask={name} differing={differing} max_error={worst:.9}"
            );
            assert_eq!(
                differing, 0,
                "{name} masks, chunk {first}+{count}: the skip moved bits"
            );
            assert!(
                worst <= ATTENTION_TOLERANCE,
                "{name} masks, chunk {first}+{count}: {worst}"
            );
        }
    }
}

/// A 64-bit mix of `value` (splitmix64's finalizer): the selection draws below.
fn mix(value: u64) -> u64 {
    let mut value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

/// Sixteen-key tiles the indexer's 512 blocks of four fill: its selection as whole tiles.
const SELECTED_TILES: usize = 128;
/// The tiles of a row's local window, behind and at its own.
const LOCAL_TILES: usize = 16;

/// **A row's mask as the indexer's selection falls, drawn again every `drift` rows**: its local window of
/// [`LOCAL_TILES`] tiles and about `SELECTED_TILES - LOCAL_TILES` whole tiles scattered over the history before it, each
/// tile drawn afresh at its own phase every `drift` rows (neighbouring rows share all but about one tile in `drift`);
/// its own block always.
fn selection_row(position: usize, words: usize, drift: usize) -> Vec<u32> {
    let mut mask = vec![0_u32; words];
    let tiles = position / BLOCK + 1;
    let local_from = tiles.saturating_sub(LOCAL_TILES);
    let chance = (SELECTED_TILES - LOCAL_TILES) as f64 / local_from.max(1) as f64;
    for tile in 0..tiles.min(words * 8) {
        let chosen = tile >= local_from || {
            let phase = mix(tile as u64) as usize % drift;
            let epoch = (position + phase) / drift;
            let draw = mix(mix(tile as u64 ^ 0x5e6) ^ epoch as u64);
            ((draw >> 11) as f64 / (1_u64 << 53) as f64) < chance
        };
        if chosen {
            mask[tile / 8] |= 0xf << (tile % 8 * 4);
        }
    }
    mask[position / 4 / 32] |= 1 << (position / 4 % 32);
    mask
}

/// [`selection_row`] drawn again every 32 rows: neighbouring rows overlap heavily.
fn drifting_row(position: usize, words: usize) -> Vec<u32> {
    selection_row(position, words, 32)
}

/// [`selection_row`] drawn again at every row: neighbouring rows share only their local windows.
fn independent_row(position: usize, words: usize) -> Vec<u32> {
    selection_row(position, words, 1)
}

/// **The head-rows program answers the grouped program's bits, row for row.** Over 5,000 positions behind a reversed
/// table, chunks of one row at 4,100, of 37 from 4,000, of 64 from 0, of 100 from 300 and of 256 from 4,700, with no
/// mask and under [`sparse_row`]'s, [`mask_row`]'s and [`drifting_row`]'s masks: `AttentionHeadRowsQ16Kv2`'s every row
/// is `AttentionFlashWideQ16Kv2`'s 4,096 bits, and the head-rows program's first, second, middle, second-to-last and
/// last rows of each chunk answer alone what they answer inside it.
///
/// The values hold the signed-zero edge ([`value`]): under [`mask_row`]'s masks a row whose pair sees no block of the
/// first key tile skips it here while the grouped program's sixteen tokens walk it. A row that has seen no key weighs a
/// walked hidden key one (its score is the finite start of its maximum), so the grouped walk gathers the tile's `-1`s
/// and the first seen key's factor of zero leaves `-0` in that element, where the skipping walk holds `+0`; every later
/// seen value there is `-0`. The card answers `+0` in both programs for every such row (80 to 304 a chunk under the
/// random masks; the value product's sum lands `+0`), and the test holds that no row of either answers `-0` there.
/// (Hiding a key by `-inf` instead would leave a row that sees no key at all with no weight: its answer is NaN, which
/// a 2,100-token Qwen4 prompt's last row then carried.)
///
/// **Mutation caught:** a tile skip decided by one token of the wave's pair (the other token's tiles skipped: its rows
/// lose keys), a row's token taken as the grouped program's (`r` rather than `r / 8`), the head of a row not advanced
/// past the key head's first, a walk end counted from the pair's first token, or a rescale skipped for a row whose
/// maximum moved.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_qwen4_head_rows_prompt_attention_answers_the_grouped_programs_bits() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let positions = 5_000;
    let cache = cache(&runner, positions);
    let words = (positions / 4).div_ceil(32);
    let sparse: fn(usize, usize) -> Vec<u32> = sparse_row;
    let random: fn(usize, usize) -> Vec<u32> = mask_row;
    let drifting: fn(usize, usize) -> Vec<u32> = drifting_row;
    let masks: [(&str, Option<MaskRows>); 4] = [
        ("none", None),
        ("sparse", Some((words, sparse))),
        ("random", Some((words, random))),
        ("drifting", Some((words, drifting))),
    ];
    let mut edge_rows = 0;
    for (first, count) in [(4_100, 1), (4_000, 37), (0, 64), (300, 100), (4_700, 256)] {
        for (name, mask) in masks {
            let grouped = attend_with(
                &mut runner,
                Program::AttentionFlashWideQ16Kv2,
                &cache,
                first,
                count,
                mask,
                false,
            );
            let rows = attend_with(
                &mut runner,
                Program::AttentionHeadRowsQ16Kv2,
                &cache,
                first,
                count,
                mask,
                false,
            );
            assert!(
                grouped.iter().all(|value| value.is_finite()),
                "the grouped program's answer is finite"
            );
            let differing = grouped
                .iter()
                .zip(&rows)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let mut alone_differing = 0;
            let mut offsets = vec![0, 1, count / 2, count.saturating_sub(2), count - 1];
            offsets.retain(|offset| *offset < count);
            offsets.sort_unstable();
            offsets.dedup();
            for offset in offsets {
                let alone = attend_with(
                    &mut runner,
                    Program::AttentionHeadRowsQ16Kv2,
                    &cache,
                    first + offset,
                    1,
                    mask,
                    false,
                );
                alone_differing += alone
                    .iter()
                    .zip(&rows[offset * ROW..(offset + 1) * ROW])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
            }
            // (the signed-zero edge: the rows whose edge element is a zero, by its sign in either program)
            let zeros = |answer: &[f32], sign: u32| {
                answer
                    .iter()
                    .enumerate()
                    .filter(|(at, value)| at % HEAD == ZERO_EDGE_ELEMENT && value.to_bits() == sign)
                    .count()
            };
            println!(
                "qwen4-attention head-rows first={first} count={count} mask={name} differing={differing} alone_differing={alone_differing} edge_zeros=+{}/-{} rows=+{}/-{}",
                zeros(&grouped, 0),
                zeros(&grouped, 0x8000_0000),
                zeros(&rows, 0),
                zeros(&rows, 0x8000_0000)
            );
            if name == "random" {
                edge_rows += zeros(&grouped, 0);
            }
            assert_eq!(
                zeros(&grouped, 0x8000_0000) + zeros(&rows, 0x8000_0000),
                0,
                "{name} masks, chunk {first}+{count}: a row that saw no key of the first tile answers -0"
            );
            assert_eq!(
                differing, 0,
                "{name} masks, chunk {first}+{count}: the head rows differ from the grouped program"
            );
            assert_eq!(
                alone_differing, 0,
                "{name} masks, chunk {first}+{count}: a head-rows row alone differs from itself in the chunk"
            );
        }
    }
    assert!(
        edge_rows > 0,
        "the random masks leave some rows no key of the first tile"
    );
}

/// The fraction of the key tiles up to each wave's walk end that a wave of `tokens` consecutive rows walks under
/// `rows`' masks, over the chunk of `count` rows from `first` (a tile is walked where a row of the wave selects one of
/// its blocks): the share of the work the skip leaves.
fn walked_share(
    first: usize,
    count: usize,
    words: usize,
    rows: fn(usize, usize) -> Vec<u32>,
    tokens: usize,
) -> f64 {
    let (mut walked, mut reached) = (0_usize, 0_usize);
    for wave in (0..count).step_by(tokens) {
        let masks: Vec<Vec<u32>> = (wave..(wave + tokens).min(count))
            .map(|row| rows(first + row, words))
            .collect();
        let end = (first + wave + tokens - 1) / BLOCK + 1;
        for tile in 0..end {
            reached += 1;
            if masks
                .iter()
                .any(|mask| mask[tile / 8] >> (tile % 8 * 4) & 0xf != 0)
            {
                walked += 1;
            }
        }
    }
    walked as f64 / reached as f64
}

/// **Where the head-rows program wins** (diagnostic only, never a gate): the device time of a 256-row chunk on both
/// programs at depths of about 4K, 16K and 32K, with no mask, under [`drifting_row`]'s masks (each row 128 whole tiles,
/// 512 blocks: a local window of 16 tiles and the rest scattered, drawn again every 32 rows) and under
/// [`independent_row`]'s (drawn again every row), and the share of the tiles each program's waves walk. The time is the
/// best of five submissions of ten dispatches each, over the ten.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock; a diagnostic timing"]
fn the_qwen4_head_rows_prompt_attention_timing() {
    const REPEATS: usize = 10;
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let positions = 32_768 + BLOCK;
    let cache = cache(&runner, positions);
    let words = (positions / 4).div_ceil(32);
    let count = 256;
    let drifting: fn(usize, usize) -> Vec<u32> = drifting_row;
    let independent: fn(usize, usize) -> Vec<u32> = independent_row;
    for depth in [4_096, 16_384, 32_768] {
        let first = depth - count;
        let queries: Vec<f32> = (0..count * ROW)
            .map(|index| query(first + index / ROW, index % ROW))
            .collect();
        let input = upload(&runner, &floats(&queries));
        let output = upload(&runner, &vec![0; count * ROW * 4]);
        for (name, rows) in [
            ("none", None),
            ("drifting", Some(drifting)),
            ("independent", Some(independent)),
        ] {
            let masks: Vec<u32> = rows.map_or_else(Vec::new, |rows| {
                (0..count)
                    .flat_map(|row| rows(first + row, words))
                    .collect()
            });
            let masks_buffer = upload(&runner, &words_bytes(&masks));
            let mut line = format!("qwen4-attention timing depth={depth} rows={count} mask={name}");
            for program in [
                Program::AttentionFlashWideQ16Kv2,
                Program::AttentionHeadRowsQ16Kv2,
            ] {
                let dispatch = prompt_dispatch(
                    program,
                    output.va(),
                    input.va(),
                    &cache,
                    first,
                    count,
                    rows.map(|_| (masks_buffer.va(), words)),
                    false,
                );
                let plan = vec![dispatch; REPEATS];
                runner.submit(&plan).expect("warmed");
                let best = (0..5)
                    .map(|_| runner.submit(&plan).expect("timed"))
                    .min()
                    .expect("five runs");
                let tokens = if program == Program::AttentionHeadRowsQ16Kv2 {
                    2
                } else {
                    16
                };
                let share =
                    rows.map_or(1.0, |rows| walked_share(first, count, words, rows, tokens));
                line.push_str(&format!(
                    " {program:?}={:.3}ms walked={:.1}%",
                    best.as_secs_f64() * 1e3 / REPEATS as f64,
                    share * 100.0
                ));
            }
            println!("{line}");
        }
    }
}

/// **A row's mask by the sparse attention's own rule** (`tenta_schedule::qsa::select_words`): the top 512 of its
/// complete blocks by a score drawn per row and block, every block from its complete ones to its open one, padded to
/// `words`. Just past 2,051 a row leaves out a few scattered blocks, different ones each row.
fn indexer_row(position: usize, words: usize) -> Vec<u32> {
    let scores: Vec<f32> = (0..tenta_schedule::qsa::visible_blocks(position))
        .map(|block| pseudo_random(0x5e7, position * 16_384 + block))
        .collect();
    let mut mask = tenta_schedule::qsa::select_words(&scores, position);
    mask.resize(words, 0);
    mask
}

/// **Under the indexer's own masks the head-rows program answers the grouped program's bits, every value finite.**
/// Chunks of 105 rows from 2,048, of 6 from 2,304, of 252 from 2,048 and from 2,049, of 53 from 2,100 (an odd count
/// ending at 2,152), of 1 at 2,151, at 2,047 and at 2,040 and of 129 from 2,047, each over its own cache behind a
/// reversed table whose blocks past the chunk's are NaN (the rest of its last block zero), under [`indexer_row`]'s
/// masks in as many words as the chunk's last row attends: both programs' every value is finite and every row of
/// `AttentionHeadRowsQ16Kv2` is `AttentionFlashWideQ16Kv2`'s 4,096 bits.
///
/// **Mutation caught:** the next mask word held to a row's last word rather than a word past it selecting nothing (a
/// tile past the chunk's blocks, reached from a row held to the chunk's last token, read the last word's bits for blocks
/// past the row's: 2,040 + 1 and 2,047 + 129 walked a NaN block on the grouped program, 2,047 + 1 on both).
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_qwen4_head_rows_prompt_attention_answers_the_grouped_programs_bits_under_the_indexers_masks()
{
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let indexer: fn(usize, usize) -> Vec<u32> = indexer_row;
    for (first, count) in [
        (2_048, 105),
        (2_304, 6),
        (2_048, 252),
        (2_100, 53),
        (2_151, 1),
        (2_049, 252),
        (2_047, 1),
        (2_040, 1),
        (2_047, 129),
    ] {
        // the chunk's own cache: its positions written, two blocks past them NaN
        let positions = first + count;
        let cache =
            cache_beside_unwritten_blocks(&runner, positions, positions.div_ceil(BLOCK) + 2);
        let words =
            tenta_schedule::qsa::mask_words(tenta_schedule::qsa::attended_blocks(positions - 1));
        let mask = Some((words, indexer));
        let grouped = attend_with(
            &mut runner,
            Program::AttentionFlashWideQ16Kv2,
            &cache,
            first,
            count,
            mask,
            false,
        );
        let rows = attend_with(
            &mut runner,
            Program::AttentionHeadRowsQ16Kv2,
            &cache,
            first,
            count,
            mask,
            false,
        );
        let unfinite: Vec<usize> = (0..count)
            .filter(|row| {
                rows[row * ROW..(row + 1) * ROW]
                    .iter()
                    .any(|value| !value.is_finite())
            })
            .collect();
        let differing = grouped
            .iter()
            .zip(&rows)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert!(
            grouped.iter().all(|value| value.is_finite()),
            "chunk {first}+{count}: the grouped program's answer holds no number"
        );
        println!(
            "qwen4-attention head-rows indexer first={first} count={count} differing={differing} unfinite_rows={unfinite:?} grouped_finite={}",
            grouped.iter().all(|value| value.is_finite())
        );
        assert!(
            unfinite.is_empty(),
            "chunk {first}+{count}: rows {unfinite:?} hold no number"
        );
        assert_eq!(
            differing, 0,
            "chunk {first}+{count}: the head rows differ from the grouped program"
        );
    }
}

/// A tensor group's card's key block (ADR-0049 amendment of 2026-12-11): sixteen rows of one key head's 256, then the two
/// rows its four block keys of 128 take.
const SHARE_KEY_BLOCK_ROWS: usize = 18;

/// **Key head `key_head`'s share of [`paged`]'s cache**: the same positions behind the same table, a row of that key
/// head's 256 elements, a block `rows` rows of which every row past its sixteen is the NaN of the block keys' rows.
fn share_paged(
    table: &[u32],
    positions: usize,
    rows: usize,
    key_head: usize,
    value: impl Fn(usize, usize) -> f32,
) -> Vec<u8> {
    let mut cache = vec![0_u16; table.len() * rows * HEAD];
    for block in 0..table.len() {
        for row in BLOCK..rows {
            let at = (block * rows + row) * HEAD;
            cache[at..at + HEAD].fill(BLOCK_KEY_ROW_BITS);
        }
    }
    for position in 0..positions {
        let at = (table[position / BLOCK] as usize * rows + position % BLOCK) * HEAD;
        for element in 0..HEAD {
            cache[at + element] = half_bits(value(position, key_head * HEAD + element));
        }
    }
    cache.iter().flat_map(|half| half.to_le_bytes()).collect()
}

/// [`cache_in`]'s cache as key head `key_head`'s card of a pair caches it: the same table, a row of 256, key blocks of
/// eighteen rows.
fn share_cache_in(
    runner: &DispatchRunner,
    positions: usize,
    blocks: usize,
    key_head: usize,
) -> Cache {
    let table = reversed_table(blocks);
    Cache {
        keys: upload(
            runner,
            &share_paged(&table, positions, SHARE_KEY_BLOCK_ROWS, key_head, key),
        ),
        values: upload(
            runner,
            &share_paged(&table, positions, BLOCK, key_head, value),
        ),
        table: upload(runner, &table_bytes(&table)),
    }
}

/// The eight query heads of key head `key_head` of the query at `position`, element `element` of them.
fn share_query(key_head: usize, position: usize, element: usize) -> f32 {
    query(position, key_head * GROUP * HEAD + element)
}

/// `program`, one of the two share programs, over the chunk of `count` queries from `first` of key head `key_head`'s
/// eight query heads over that key head's card's cache `cache`, its answer row-major (`count x 2,048`).
fn attend_share(
    runner: &mut DispatchRunner,
    program: Program,
    cache: &Cache,
    key_head: usize,
    first: usize,
    count: usize,
    mask: Option<MaskRows>,
) -> Vec<f32> {
    const SHARE_ROW: usize = GROUP * HEAD;
    let queries: Vec<f32> = (0..count * SHARE_ROW)
        .map(|index| share_query(key_head, first + index / SHARE_ROW, index % SHARE_ROW))
        .collect();
    let input = upload(runner, &floats(&queries));
    let output = upload(runner, &vec![0xff; count * SHARE_ROW * 4]);
    let masks: Vec<u32> = mask.map_or_else(Vec::new, |(words, row_of)| {
        (0..count)
            .flat_map(|row| row_of(first + row, words))
            .collect()
    });
    let masks_buffer = upload(runner, &words_bytes(&masks));
    let mut dispatch = prompt_dispatch(
        program,
        output.va(),
        input.va(),
        cache,
        first,
        count,
        mask.map(|(words, _)| (masks_buffer.va(), words)),
        false,
    );
    // one key head: the head-rows program a token pair a workgroup, the grouped program one tile of its eight heads
    dispatch.workgroups = if program == Program::AttentionHeadRowsQ8Kv1 {
        count.div_ceil(program.query_tile())
    } else {
        count.div_ceil(16) * GROUP / program.heads_per_workgroup()
    } as u32;
    runner
        .submit(&[dispatch])
        .expect("the share's prompt attention runs");
    output.read_f32(0, count * SHARE_ROW).expect("read")
}

/// **A card's key head answers the whole programs' bits, head for head** (ADR-0049 amendment of 2026-12-11): over 5,000
/// positions behind a reversed table, chunks of one row at 4,100, of 37 from 4,000, of 64 from 0, of 100 from 300 and of
/// 256 from 4,700, with no mask and under [`sparse_row`]'s, [`mask_row`]'s and [`drifting_row`]'s masks, each key head's
/// `AttentionFlashWideQ8Kv1` and `AttentionHeadRowsQ8Kv1` over that key head's own cache (a row of 256, key blocks of
/// eighteen rows whose two rows of block keys are NaN) and its eight query heads answer every row's 2,048 bits of
/// `AttentionFlashWideQ16Kv2` and `AttentionHeadRowsQ16Kv2` over the whole cache for those heads.
///
/// **Mutation caught:** the head-rows share's wave placed by the whole program's two key heads (token pair `g / 2`):
/// 69,632 values of the 37-row chunk from 4,000 differ; and the share's key block strided as one card's seventeen rows
/// of 512.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_qwen4_share_prompt_attention_answers_the_whole_programs_bits_head_for_head() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let positions: usize = 5_000;
    let blocks = positions.div_ceil(BLOCK) + 1;
    let whole = cache_in(&runner, positions, blocks);
    let shares: Vec<Cache> = (0..KV_HEADS)
        .map(|key_head| share_cache_in(&runner, positions, blocks, key_head))
        .collect();
    let words = (positions / 4).div_ceil(32);
    let sparse: fn(usize, usize) -> Vec<u32> = sparse_row;
    let random: fn(usize, usize) -> Vec<u32> = mask_row;
    let drifting: fn(usize, usize) -> Vec<u32> = drifting_row;
    let masks: [(&str, Option<MaskRows>); 4] = [
        ("none", None),
        ("sparse", Some((words, sparse))),
        ("random", Some((words, random))),
        ("drifting", Some((words, drifting))),
    ];
    for (first, count) in [(4_100, 1), (4_000, 37), (0, 64), (300, 100), (4_700, 256)] {
        for (name, mask) in masks {
            for (whole_program, share_program) in [
                (
                    Program::AttentionFlashWideQ16Kv2,
                    Program::AttentionFlashWideQ8Kv1,
                ),
                (
                    Program::AttentionHeadRowsQ16Kv2,
                    Program::AttentionHeadRowsQ8Kv1,
                ),
            ] {
                let answer = attend_with(
                    &mut runner,
                    whole_program,
                    &whole,
                    first,
                    count,
                    mask,
                    false,
                );
                assert!(
                    answer.iter().all(|value| value.is_finite()),
                    "the whole program's answer is finite"
                );
                let mut differing = 0;
                for (key_head, share) in shares.iter().enumerate() {
                    let part = attend_share(
                        &mut runner,
                        share_program,
                        share,
                        key_head,
                        first,
                        count,
                        mask,
                    );
                    differing += (0..count * GROUP * HEAD)
                        .filter(|at| {
                            let (row, element) = (at / (GROUP * HEAD), at % (GROUP * HEAD));
                            part[*at].to_bits()
                                != answer[row * ROW + key_head * GROUP * HEAD + element].to_bits()
                        })
                        .count();
                }
                println!(
                    "qwen4-attention share first={first} count={count} mask={name} program={share_program:?} differing={differing}"
                );
                assert_eq!(
                    differing, 0,
                    "{name} masks, chunk {first}+{count}: {share_program:?} differs from {whole_program:?}"
                );
            }
        }
    }
}

/// The decode reader `program` over `cache` for the query at `positions - 1`: `heads` query heads of which `group`
/// read a key head, a cache row of `row`, the row's mask where given; its answer (`heads x 256`).
#[allow(clippy::too_many_arguments)]
fn decode_with(
    runner: &mut DispatchRunner,
    program: Program,
    cache: &Cache,
    positions: usize,
    (heads, row): (usize, usize),
    query_of: impl Fn(usize) -> f32,
    mask: Option<&[u32]>,
) -> Vec<f32> {
    let queries: Vec<f32> = (0..heads * HEAD).map(query_of).collect();
    let input = upload(runner, &floats(&queries));
    let output = upload(runner, &vec![0xff; heads * HEAD * 4]);
    let mask_buffer = upload(runner, &words_bytes(mask.unwrap_or(&[])));
    let mut arguments = attention_arguments(
        output.va(),
        input.va(),
        cache.keys.va(),
        cache.values.va(),
        positions,
        heads,
        GROUP,
        row,
        1.0 / (HEAD as f32).sqrt(),
        0,
        false,
        RowVa::flat(cache.table.va()),
    );
    if let Some(mask) = mask {
        arguments.push((0x80, mask_buffer.va()));
        arguments.push((0x88, mask.len() as u64));
    }
    runner
        .submit(&[Dispatch {
            program,
            barrier: true,
            workgroups: heads as u32,
            arguments,
        }])
        .expect("the decode reader runs");
    output.read_f32(0, heads * HEAD).expect("read")
}

/// **A card's key head reads a decode row as the whole reader does, head for head** (ADR-0049 amendment of
/// 2026-12-11): over 5,000 positions behind a reversed table, a row at 1, 17, 38, 205, 4,100 and 5,000 positions, with no
/// mask and under [`mask_row`]'s, each key head's `AttentionWideIndexedKv1` over its own cache (a row of 256, key blocks
/// of eighteen rows whose two rows of block keys are NaN) and its eight query heads answers the 2,048 bits of
/// `AttentionWideIndexed` over the whole cache for those heads.
///
/// **Mutation caught:** the share reader's key row `p + p / 16` (one row of block keys a block): a NaN read from 17
/// positions on.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_qwen4_share_decode_reader_answers_the_whole_readers_bits_head_for_head() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let positions_held: usize = 5_000;
    let blocks = positions_held.div_ceil(BLOCK) + 1;
    let whole = cache_in(&runner, positions_held, blocks);
    let shares: Vec<Cache> = (0..KV_HEADS)
        .map(|key_head| share_cache_in(&runner, positions_held, blocks, key_head))
        .collect();
    for positions in [1_usize, 17, 38, 205, 4_100, 5_000] {
        let position = positions - 1;
        let words = (positions / 4).div_ceil(32).max(1);
        for mask in [None, Some(mask_row(position, words))] {
            let answer = decode_with(
                &mut runner,
                Program::AttentionWideIndexed,
                &whole,
                positions,
                (HEADS, KV_ROW),
                |element| query(position, element),
                mask.as_deref(),
            );
            assert!(answer.iter().all(|value| value.is_finite()));
            let mut differing = 0;
            for (key_head, share) in shares.iter().enumerate() {
                let part = decode_with(
                    &mut runner,
                    Program::AttentionWideIndexedKv1,
                    share,
                    positions,
                    (GROUP, HEAD),
                    |element| share_query(key_head, position, element),
                    mask.as_deref(),
                );
                differing += part
                    .iter()
                    .zip(&answer[key_head * GROUP * HEAD..(key_head + 1) * GROUP * HEAD])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
            }
            println!(
                "qwen4-attention share decode positions={positions} masked={} differing={differing}",
                mask.is_some()
            );
            assert_eq!(
                differing,
                0,
                "{positions} positions, masked {}: the share reader differs",
                mask.is_some()
            );
        }
    }
}

/// **A card's append writes its key head's rows where the whole append writes them, and no block key's row**
/// (ADR-0049 amendment of 2026-12-11): 70 positions from 5 and 1 from 95 appended behind a reversed table into one
/// card's cache by `KvAppendBatched512Indexed` and into each key head's by `KvAppendBatched256Indexed` from that key
/// head's half of every source row; every key and value row of a share is the whole cache's half, byte for byte, and
/// every block key's row (the whole cache's one, the share's two) still holds what it held.
///
/// **Mutation caught:** the share's append past one row of block keys a block (`p + p / 16`), or its block keys'
/// elements counted at a row of the share's 256.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_qwen4_share_append_writes_the_whole_appends_rows_head_for_head() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let blocks = 8;
    let table = reversed_table(blocks);
    let table_buffer = upload(&runner, &table_bytes(&table));
    let unwritten = |rows: usize, row: usize| -> Vec<u8> {
        let mut cache = vec![0_u16; blocks * rows * row];
        for block in 0..blocks {
            for at in BLOCK..rows {
                cache[(block * rows + at) * row..(block * rows + at + 1) * row]
                    .fill(BLOCK_KEY_ROW_BITS);
            }
        }
        cache.iter().flat_map(|half| half.to_le_bytes()).collect()
    };
    let whole_keys = upload(&runner, &unwritten(KEY_BLOCK_ROWS, KV_ROW));
    let whole_values = upload(&runner, &unwritten(BLOCK, KV_ROW));
    let share_keys: Vec<MemoryBuffer> = (0..KV_HEADS)
        .map(|_| upload(&runner, &unwritten(SHARE_KEY_BLOCK_ROWS, HEAD)))
        .collect();
    let share_values: Vec<MemoryBuffer> = (0..KV_HEADS)
        .map(|_| upload(&runner, &unwritten(BLOCK, HEAD)))
        .collect();
    let append = |runner: &mut DispatchRunner,
                  program: Program,
                  (keys, values): (&MemoryBuffer, &MemoryBuffer),
                  first: usize,
                  count: usize,
                  (row, key_head): (usize, Option<usize>)| {
        let source = |seed: u64| -> Vec<f32> {
            (0..count * row)
                .map(|at| {
                    let element = key_head.map_or(0, |head| head * HEAD) + at % row;
                    pseudo_random(seed, (first + at / row) * KV_ROW + element)
                })
                .collect()
        };
        let key_source = upload(runner, &floats(&source(0x5e8)));
        let value_source = upload(runner, &floats(&source(0x5e9)));
        runner
            .submit(&[Dispatch {
                program,
                barrier: true,
                workgroups: (count * row / 256) as u32,
                arguments: super::qwen::kv_append_arguments(
                    keys.va(),
                    values.va(),
                    key_source.va(),
                    value_source.va(),
                    first,
                    0,
                    RowVa::flat(table_buffer.va()),
                ),
            }])
            .expect("the append runs");
    };
    for (first, count) in [(5, 70), (95, 1)] {
        append(
            &mut runner,
            Program::KvAppendBatched512Indexed,
            (&whole_keys, &whole_values),
            first,
            count,
            (KV_ROW, None),
        );
        for key_head in 0..KV_HEADS {
            append(
                &mut runner,
                Program::KvAppendBatched256Indexed,
                (&share_keys[key_head], &share_values[key_head]),
                first,
                count,
                (HEAD, Some(key_head)),
            );
        }
    }
    let read = |buffer: &MemoryBuffer, halves: usize| -> Vec<u16> {
        let mut bytes = vec![0_u8; halves * 2];
        buffer.read(0, &mut bytes).expect("read");
        bytes
            .chunks(2)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
            .collect()
    };
    let whole = (
        read(&whole_keys, blocks * KEY_BLOCK_ROWS * KV_ROW),
        read(&whole_values, blocks * BLOCK * KV_ROW),
    );
    let written = whole.0.iter().filter(|half| **half != 0).count();
    for key_head in 0..KV_HEADS {
        let share = (
            read(&share_keys[key_head], blocks * SHARE_KEY_BLOCK_ROWS * HEAD),
            read(&share_values[key_head], blocks * BLOCK * HEAD),
        );
        let mut want = (
            vec![BLOCK_KEY_ROW_BITS; blocks * SHARE_KEY_BLOCK_ROWS * HEAD],
            vec![0_u16; blocks * BLOCK * HEAD],
        );
        for block in 0..blocks {
            for row in 0..BLOCK {
                let from = (block * KEY_BLOCK_ROWS + row) * KV_ROW + key_head * HEAD;
                let to = (block * SHARE_KEY_BLOCK_ROWS + row) * HEAD;
                want.0[to..to + HEAD].copy_from_slice(&whole.0[from..from + HEAD]);
                let from = (block * BLOCK + row) * KV_ROW + key_head * HEAD;
                let to = (block * BLOCK + row) * HEAD;
                want.1[to..to + HEAD].copy_from_slice(&whole.1[from..from + HEAD]);
            }
        }
        let differing = (
            share.0.iter().zip(&want.0).filter(|(a, b)| a != b).count(),
            share.1.iter().zip(&want.1).filter(|(a, b)| a != b).count(),
        );
        println!(
            "qwen4-attention share append key_head={key_head} differing_keys={} differing_values={} whole_written={written}",
            differing.0, differing.1
        );
        assert_eq!(differing, (0, 0), "key head {key_head}'s share");
    }
    // the whole append's own block keys' rows are untouched, so the comparison above held every one of them
    for block in 0..blocks {
        let at = (block * KEY_BLOCK_ROWS + BLOCK) * KV_ROW;
        assert!(
            whole.0[at..at + KV_ROW]
                .iter()
                .all(|half| *half == BLOCK_KEY_ROW_BITS)
        );
    }
    assert!(written >= 71 * KV_ROW - 4);
}

/// **A decode row's mask at the indexer's budget** (`tenta_schedule::qsa::BUDGET_BLOCKS`, 512 complete blocks, and the
/// block the row stands in): spread evenly over the row's complete blocks, or (`recent`) half of them its last 256
/// complete blocks and half spread over the rest.
fn budget_mask(position: usize, words: usize, recent: bool) -> Vec<u32> {
    let budget = tenta_schedule::qsa::BUDGET_BLOCKS;
    let complete = (position + 1) / 4;
    let mut mask = vec![0_u32; words];
    let mut select = |block: usize| mask[block / 32] |= 1 << (block % 32);
    if complete <= budget {
        (0..complete).for_each(&mut select);
    } else if recent {
        let tail = budget / 2;
        (complete - tail..complete).for_each(&mut select);
        let rest = complete - tail;
        (0..budget - tail).for_each(|index| select(index * rest / (budget - tail)));
    } else {
        (0..budget).for_each(|index| select(index * complete / budget));
    }
    select(position / 4);
    mask
}

/// `AttentionWideIndexed` over `cache` for the query at `positions - 1`, each head cut into `slices` slices as a decode
/// step cuts it, under `mask` where given; `layers` dispatches in one submission, `timed` submissions of them after one
/// warm one. The answer (`16 x 256`) and the best submission's microseconds a dispatch.
fn decode_sliced(
    runner: &mut DispatchRunner,
    cache: &Cache,
    positions: usize,
    slices: usize,
    mask: Option<&[u32]>,
    (layers, timed): (usize, usize),
) -> (Vec<f32>, f64) {
    let position = positions - 1;
    let queries: Vec<f32> = (0..ROW).map(|element| query(position, element)).collect();
    let input = upload(runner, &floats(&queries));
    let output = upload(runner, &vec![0; ROW * 4]);
    let per = positions.div_ceil(slices).next_multiple_of(8);
    let slice_rows = upload(runner, &vec![0; slices * HEADS * HEAD * 4]);
    let slice_pairs = upload(runner, &vec![0; slices * HEADS * 2 * 4]);
    let counters = upload(runner, &[0; HEADS * 4]);
    let mask_buffer = upload(runner, &words_bytes(mask.unwrap_or(&[])));
    let mut arguments = attention_sliced_arguments(
        output.va(),
        input.va(),
        cache.keys.va(),
        cache.values.va(),
        positions,
        HEADS,
        GROUP,
        KV_ROW,
        1.0 / (HEAD as f32).sqrt(),
        0,
        false,
        slice_rows.va(),
        slice_pairs.va(),
        counters.va(),
        slices,
        per,
        RowVa::flat(cache.table.va()),
    );
    if let Some(mask) = mask {
        arguments.push((0x80, mask_buffer.va()));
        arguments.push((0x88, mask.len() as u64));
    }
    let one = Dispatch {
        program: Program::AttentionWideIndexed,
        barrier: true,
        workgroups: (HEADS * slices) as u32,
        arguments,
    };
    let plan: Vec<Dispatch> = (0..layers).map(|_| one.clone()).collect();
    runner.submit(&plan).expect("the decode reader runs");
    let mut best = f64::MAX;
    for _ in 0..timed {
        let took = runner.submit(&plan).expect("the decode reader runs");
        best = best.min(took.as_secs_f64() / layers as f64);
    }
    (output.read_f32(0, ROW).expect("read"), best * 1e6)
}

/// **A decode row cut by its reach answers the reference past several slice boundaries** (TF-P02-140, 2026-12-15:
/// [`super::schedule::wide_row_slices`], new bits from 512 positions on): a row at 600, 2,100 and 8,200 positions (2, 4
/// and 8 slices a head, each slice's fold crossing the next's boundary) behind a reversed table, dense and, past the
/// dense length (2,050), under the indexer's production budget ([`budget_mask`], spread and recent), cut as a step cuts
/// it and cut into one slice: every head of both within `5e-3` of [`attend_on_host`]. A row's bits alone and inside a
/// batch are held by `verify_attention::tests` and the model's
/// `qwen4_rows_past_several_slices_are_their_own_alone_and_in_batches_of_two_and_eight`.
///
/// **Mutation caught:** a slice a tile of eight positions shorter than the cut, the last slice's tail unread: 0.0175 at
/// 600 positions.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_qwen4_decode_reader_cut_by_its_reach_answers_the_reference() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let cache = cache(&runner, 8_200);
    for (positions, mask) in [(600_usize, None), (2_100, None), (8_200, None)]
        .into_iter()
        .chain(
            [2_100, 8_200]
                .into_iter()
                .flat_map(|positions| [(positions, Some(false)), (positions, Some(true))]),
        )
    {
        let position = positions - 1;
        let words = (positions / 4).div_ceil(32);
        let mask = mask.map(|recent| budget_mask(position, words, recent));
        let slices = super::schedule::wide_row_slices(positions);
        assert!(slices > 1, "a row of {positions} positions is cut");
        let mut worst = 0.0_f64;
        for cut in [slices, 1] {
            let (got, _) =
                decode_sliced(&mut runner, &cache, positions, cut, mask.as_deref(), (1, 0));
            for head in 0..HEADS {
                for (d, expected) in attend_on_host(position, head, mask.as_deref())
                    .iter()
                    .enumerate()
                {
                    let value = got[head * HEAD + d];
                    assert!(
                        value.is_finite(),
                        "{positions} positions, {cut} slices, head {head}: {value}"
                    );
                    worst = worst.max((f64::from(value) - expected).abs());
                }
            }
        }
        println!(
            "qwen4-attention decode positions={positions} slices={slices} masked={} max_error={worst:.9}",
            mask.is_some()
        );
        assert!(
            worst <= ATTENTION_TOLERANCE,
            "{positions} positions: {worst} past {ATTENTION_TOLERANCE}"
        );
    }
}

/// **Qwen4's one-row decode attention priced by its slices** (a diagnostic, never a gate): a row at 2,048, 8,192,
/// 32,768 and 131,072 positions, `AttentionWideIndexed` cut into 1 to 32 slices a head; past the dense length (2,050)
/// under the indexer's production budget ([`budget_mask`]: 512 complete blocks and the row's open one), spread evenly
/// over the reach or half of them on its last 256 blocks. Ten dispatches (the model's full-attention layers) in one
/// submission, best of five; prints a dispatch's microseconds.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock; a diagnostic"]
fn the_qwen4_decode_reader_priced_by_its_slices() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let cases = [(2_048_usize, false)].into_iter().chain(
        [8_192, 32_768, 131_072]
            .into_iter()
            .flat_map(|positions| [(positions, false), (positions, true)]),
    );
    for ((positions, recent), slices) in
        cases.flat_map(|case| [1_usize, 2, 4, 8, 16, 32].map(|slices| (case, slices)))
    {
        let cache = cache(&runner, positions);
        let position = positions - 1;
        let masked = position > 2_050;
        let words = (positions / 4).div_ceil(32);
        let mask = masked.then(|| budget_mask(position, words, recent));
        let (got, us) = decode_sliced(
            &mut runner,
            &cache,
            positions,
            slices,
            mask.as_deref(),
            (10, 5),
        );
        assert!(
            got.iter().all(|value| value.is_finite()),
            "a row of no number"
        );
        println!(
            "qwen4_decode_attention positions={positions} slices={slices} masked={masked} recent={recent} us_each={us:.2}"
        );
    }
}

/// **A chunk's padding rows read its last real row's mask** (2026-12-15): the indexer selects for a run's real rows
/// alone, so a padded run's padding rows have no mask row of this pass; the count word's high half (`0x3c`) names the
/// real rows and a row past them reads the last one's. A chunk of 224 rows from 4,200, 212 of them real under
/// [`drifting_row`]'s masks and its twelve padding rows' mask rows never written (zero), answers on both programs of
/// both cache forms (the whole cache's `Q16Kv2` pair, and each key head's `Q8Kv1` pair over its own card's cache) a
/// finite number in every element of every row; its real rows answer the bits of the chunk of those 212 rows alone; and
/// every row, padding rows included, answers the bits of the same 224 rows read as real under masks whose twelve padding
/// rows are written copies of the last real row's. Read as real (the high half zero), the head-rows wave of two padding
/// tokens walks no tile and answers NaN, which the next layer's real rows then read from the cache: the fault a packed
/// Qwen4 prompt pass of tails past a shared prefix answered.
///
/// **Mutation caught:** the mask row held to the count rather than to the real rows, or the high half ignored, in any of
/// the four readers: the grouped reader's padding rows stay finite without the clamp (its real rows drive the tile
/// walk), but they then read a zero mask and differ from the replicated mask's rows.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_qwen4_prompt_attention_holds_a_padding_rows_mask_to_the_last_real_row() {
    const SHARE_ROW: usize = GROUP * HEAD;
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let (first, count, real) = (4_200_usize, 224_usize, 212_usize);
    let positions = first + count + BLOCK;
    let blocks = positions.div_ceil(BLOCK) + 1;
    let whole = cache_in(&runner, positions, blocks);
    let shares: Vec<Cache> = (0..KV_HEADS)
        .map(|key_head| share_cache_in(&runner, positions, blocks, key_head))
        .collect();
    let words = (positions / 4).div_ceil(32);
    let real_masks: Vec<u32> = (0..real)
        .flat_map(|row| drifting_row(first + row, words))
        .collect();
    let mut unwritten = real_masks.clone();
    unwritten.resize(count * words, 0);
    let mut replicated = real_masks.clone();
    let last = real_masks[(real - 1) * words..].to_vec();
    for _ in real..count {
        replicated.extend_from_slice(&last);
    }
    let unwritten = upload(&runner, &words_bytes(&unwritten));
    let replicated = upload(&runner, &words_bytes(&replicated));
    // (program, cache, the key head a share reads or none, its row's width)
    let mut readers: Vec<(Program, &Cache, Option<usize>, usize)> = vec![
        (Program::AttentionFlashWideQ16Kv2, &whole, None, ROW),
        (Program::AttentionHeadRowsQ16Kv2, &whole, None, ROW),
    ];
    for (key_head, share) in shares.iter().enumerate() {
        readers.push((
            Program::AttentionFlashWideQ8Kv1,
            share,
            Some(key_head),
            SHARE_ROW,
        ));
        readers.push((
            Program::AttentionHeadRowsQ8Kv1,
            share,
            Some(key_head),
            SHARE_ROW,
        ));
    }
    for (program, cache, key_head, row) in readers {
        let queries: Vec<f32> = (0..count * row)
            .map(|index| match key_head {
                None => query(first + index / row, index % row),
                Some(head) => share_query(head, first + index / row, index % row),
            })
            .collect();
        let input = upload(&runner, &floats(&queries));
        let mut run = |rows: usize, masks: &MemoryBuffer, real_word: usize| {
            let output = upload(&runner, &vec![0xff; rows * row * 4]);
            let mut dispatch = prompt_dispatch(
                program,
                output.va(),
                input.va(),
                cache,
                first,
                rows,
                Some((masks.va(), words)),
                false,
            );
            for (slot, value) in &mut dispatch.arguments {
                if *slot == 0x38 {
                    *value |= (real_word as u64) << 32;
                }
            }
            if key_head.is_some() {
                // one key head: the head-rows program a token pair a workgroup, the grouped program one tile of its
                // eight heads
                dispatch.workgroups = if program == Program::AttentionHeadRowsQ8Kv1 {
                    rows.div_ceil(program.query_tile())
                } else {
                    rows.div_ceil(16) * GROUP / program.heads_per_workgroup()
                } as u32;
            }
            runner
                .submit(&[dispatch])
                .expect("the prompt attention runs");
            output.read_f32(0, rows * row).expect("read")
        };
        let name = format!("{program:?} key head {key_head:?}");
        let alone = run(real, &unwritten, 0);
        let padded = run(count, &unwritten, real);
        let copied = run(count, &replicated, count);
        let not_finite = padded.iter().filter(|value| !value.is_finite()).count();
        assert_eq!(not_finite, 0, "{name}: a padding row answered no number");
        let moved = alone
            .iter()
            .zip(&padded[..real * row])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(moved, 0, "{name}: the real rows moved beside padding");
        let differing = copied
            .iter()
            .zip(&padded)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            differing, 0,
            "{name}: a padding row did not read the last real row's mask"
        );
        let unheld = run(count, &unwritten, 0);
        let unheld_differ = unheld[real * row..]
            .iter()
            .zip(&copied[real * row..])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert!(
            unheld_differ > 0,
            "{name}: the padding rows' unwritten masks answer the replicated mask's bits: the test no longer holds the \
             hazard"
        );
        eprintln!("{name}: unheld padding values differing {unheld_differ}");
    }
}
