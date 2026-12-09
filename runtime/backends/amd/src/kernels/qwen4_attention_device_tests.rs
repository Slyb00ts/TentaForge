// =============================================================================
// File: qwen4_attention_device_tests.rs
// Description: Qwen4-35B-A3B's attention on the card (ADR-0068, the mixed engine's `AttentionFlashWideQ16Kv2` and
//              `AttentionWideIndexed`): sixteen gated query heads of 256 over two key heads, eight to a key head, at a
//              compact cache row of 512 whose key blocks carry a row of block keys, dense and under the sparse
//              attention's masks, against a binary64 host softmax over random data, and each row's bits alone against the
//              same row inside a pass of 2, 8 and 32 rows.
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
use super::qwen::{DispatchRunner, attention_arguments, attention_flash_wide_arguments};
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
    let mut cache = vec![0_u16; table.len() * rows * KV_ROW];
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

fn value(position: usize, element: usize) -> f32 {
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
    let blocks = positions.div_ceil(BLOCK) + 1;
    let table = reversed_table(blocks);
    Cache {
        keys: upload(runner, &paged(&table, positions, KEY_BLOCK_ROWS, key)),
        values: upload(runner, &paged(&table, positions, BLOCK, value)),
        table: upload(runner, &table_bytes(&table)),
    }
}

/// A mask's words a row and the rows' words by position and word count.
type MaskRows = (usize, fn(usize, usize) -> Vec<u32>);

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
    let mut arguments = attention_flash_wide_arguments(
        output.va(),
        input.va(),
        cache.keys.va(),
        cache.values.va(),
        first,
        0,
        count,
        RowVa::flat(cache.table.va()),
    );
    if let Some((words, _)) = mask {
        arguments.push((0x40, masks_buffer.va()));
        arguments.push((0x48, words as u64));
        if every_tile {
            arguments.push((0x4c, 1));
        }
    }
    runner
        .submit(&[Dispatch {
            program: Program::AttentionFlashWideQ16Kv2,
            barrier: true,
            // a workgroup a 16-token tile and key head, its eight query heads one wave each
            workgroups: (count.div_ceil(16) * KV_HEADS) as u32,
            arguments,
        }])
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
