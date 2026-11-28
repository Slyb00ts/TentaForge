// =============================================================================
// File: dense_fp8_device_tests.rs
// Description: Card tests of the dense engine's FP8 key and value cache (ADR-0050 amendment of 2026-11-27): the batched append against the host's E4M3 codec, byte for byte, and the prompt attention against the four-bit key program's bits over a cache both formats hold exactly, each over a pool whose blocks lie in another order than their positions. Every test opens /dev/kfd and is ignored.
// Example: cargo test --release -p tenta-backend-amd --features amd --lib dense_fp8_device -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **The cache these tests hold the kernels to** (`kernel-forge`'s `dense_fp8`): a key block is
//! sixteen positions of codes, position-major, then a single-precision scale a position and key
//! head; a value block is sixteen positions of plain codes. A key's scale is `2^(k - 7)` for the
//! binade `2^k` of its head's largest finite magnitude (held up to `1e-30`), so `x / scale` is
//! exact and the host's codec answers the card's code with no tolerance. An element that is no
//! finite number is written as the NaN code.

use super::chunk::{
    AttentionRoad, DecodeAttentionAddresses, DenseHeads, RowVa, attention_split_scratch_bytes,
    decode_attention_plan,
};
use super::gemm::{half_bits, half_value};
use super::program::{Dispatch, Program};
use super::qwen::{DispatchRunner, kv_append_arguments};
use crate::memory::MemoryBuffer;
use tenta_core_types::seat::BatchStream;
use tenta_state::encoding::codec::{decode_int4_row, e4m3_from_f32, e4m3_to_f32, encode_int4_row};

const HEAD: usize = 128;
const KEY_HEADS: usize = 8;
const ROW: usize = HEAD * KEY_HEADS;
const BLOCK: usize = 16;
const KEY_BLOCK_BYTES: usize = BLOCK * ROW + KEY_HEADS * BLOCK * 4;
const VALUE_BLOCK_BYTES: usize = BLOCK * ROW;
/// Query heads, four to a key head, and the elements one token of the query spans.
const QUERY_HEADS: usize = 32;
const QUERY_ROW: usize = QUERY_HEADS * HEAD;
/// Bytes one position of the four-bit key cache occupies: the nibbles, then a half-precision scale
/// a block of thirty-two.
const INT4_ROW_BYTES: usize = ROW / 2 + ROW / 32 * 2;
/// What a pool holds before an append, so a byte no append wrote is seen.
const FILL: u8 = 0xa5;

fn mix(seed: u64, index: usize) -> u64 {
    let mut value = seed
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(index as u64)
        .wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 31;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 29)
}

/// A stream's source, `[position][row]`: every head of every position has a magnitude of its own
/// from `2^-30` to `2^12`, some heads are all zeros, some hold a negative zero, and every fifth
/// head has one element three binades over the rest, at a dimension of its own, so its scale is
/// that one element's.
fn source(seed: u64, depth: usize) -> Vec<f32> {
    let mut values = vec![0.0_f32; depth * ROW];
    for position in 0..depth {
        for head in 0..KEY_HEADS {
            let draw = mix(seed, position * KEY_HEADS + head);
            if draw % 23 == 7 {
                continue;
            }
            let magnitude = 2f32.powi((draw >> 8) as i32 % 43 - 30);
            for dimension in 0..HEAD {
                let at = position * ROW + head * HEAD + dimension;
                let unit = (mix(seed ^ 0x5eed, at) >> 40) as f32 / 16_777_216.0 - 0.5;
                values[at] = match mix(seed ^ 0xabc, at) % 97 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => unit * magnitude * 1.0e-6,
                    _ => unit * 2.0 * magnitude,
                };
            }
            if draw.is_multiple_of(5) {
                let peak = position * ROW + head * HEAD + (draw >> 20) as usize % HEAD;
                values[peak] = if draw & 0x1_0000 == 0 { 8.0 } else { -8.0 } * magnitude;
            }
        }
    }
    values
}

fn floats(values: &[f32]) -> Vec<u8> {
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
    let mut read = vec![0_u8; bytes];
    buffer.read(0, &mut read).expect("read back");
    read
}

/// The scale of a head: seven binades under the binade of its largest finite magnitude.
fn key_scale(head: &[f32]) -> f32 {
    let largest = head
        .iter()
        .filter(|value| value.is_finite())
        .fold(0.0_f32, |held, value| held.max(value.abs()))
        .max(f32::from_bits(0x0da2_4260));
    f32::from_bits((largest.to_bits() & 0x7f80_0000) - (7 << 23))
}

/// Whether the card's code is the host's for `value`: the NaN code of either sign for a value that
/// is no finite number, the codec's code for any other.
fn code_agrees(card: u8, value: f32) -> bool {
    if value.is_finite() {
        card == e4m3_from_f32(value)
    } else {
        card & 0x7f == 0x7f
    }
}

/// **The append writes the host codec's bytes and nothing else.** Two hundred positions in two
/// appends (so the first position and the source both move, and the second begins inside a block)
/// over a pool whose blocks lie in the reverse of their order: every key scale's bits, every key
/// and value code, and every byte no position of the appends owns left as it was.
///
/// **Mutations caught** (each run on the card): the scale a binade off; the key block addressed by
/// the value block's bytes; the scale stored at another position's slot; the maximum taken over
/// what is no finite number; a value past the range left to the conversion (the card answers the
/// NaN code there); the maximum over three of a lane's four elements, not carried across a row of
/// lanes, or not carried across the wave's halves.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_dense_fp8_append_writes_the_host_codecs_bytes() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    const DEPTH: usize = 200;
    const WRITTEN: usize = 187;
    let blocks = DEPTH.div_ceil(BLOCK) + 2;
    let physical = |block: usize| blocks - 1 - block;
    let table: Vec<u8> = (0..blocks)
        .flat_map(|block| (physical(block) as u32).to_le_bytes())
        .collect();
    let table = upload(&runner, &table);
    let mut keys = source(0x6b65_7973, DEPTH);
    let mut values = source(0x7661_6c73, DEPTH);
    // what is no finite number, and what E4M3 has no code for
    keys[37 * ROW + 3 * HEAD + 5] = f32::NAN;
    keys[41 * ROW + 127] = f32::INFINITY;
    keys[42 * ROW + 7 * HEAD] = f32::NEG_INFINITY;
    for dimension in 0..HEAD {
        keys[50 * ROW + 2 * HEAD + dimension] = f32::NAN;
    }
    values[37 * ROW + 5 * HEAD + 9] = f32::NAN;
    values[60 * ROW + 11] = f32::NEG_INFINITY;
    values[61 * ROW + HEAD + 1] = 1.0e6;
    values[61 * ROW + HEAD + 2] = -449.0;
    values[61 * ROW + HEAD + 3] = 448.0;
    values[61 * ROW + HEAD + 4] = 1.0e-9;
    let key_source = upload(&runner, &floats(&keys));
    let value_source = upload(&runner, &floats(&values));
    let key_pool = upload(&runner, &vec![FILL; blocks * KEY_BLOCK_BYTES]);
    let value_pool = upload(&runner, &vec![FILL; blocks * VALUE_BLOCK_BYTES]);
    for (first, count) in [(0_usize, 97_usize), (97, WRITTEN - 97)] {
        runner
            .submit(&[Dispatch {
                program: Program::KvAppendFp8H128,
                barrier: true,
                workgroups: (count * KEY_HEADS) as u32,
                arguments: kv_append_arguments(
                    key_pool.va(),
                    value_pool.va(),
                    key_source.va() + (first * ROW * 4) as u64,
                    value_source.va() + (first * ROW * 4) as u64,
                    first,
                    0,
                    RowVa::flat(table.va()),
                ),
            }])
            .expect("the append runs");
    }
    let key_bytes = contents(&key_pool, blocks * KEY_BLOCK_BYTES);
    let value_bytes = contents(&value_pool, blocks * VALUE_BLOCK_BYTES);
    let mut key_owned = vec![false; key_bytes.len()];
    let mut value_owned = vec![false; value_bytes.len()];
    let (mut wrong, mut first_wrong) = (0_usize, None);
    let mut note = |what: String| {
        wrong += 1;
        first_wrong.get_or_insert(what);
    };
    for position in 0..WRITTEN {
        let key_block = physical(position / BLOCK) * KEY_BLOCK_BYTES;
        let value_block = physical(position / BLOCK) * VALUE_BLOCK_BYTES;
        let place = position % BLOCK;
        for head in 0..KEY_HEADS {
            let elements = position * ROW + head * HEAD..position * ROW + (head + 1) * HEAD;
            let scale = key_scale(&keys[elements.clone()]);
            let scale_at = key_block + BLOCK * ROW + head * BLOCK * 4 + place * 4;
            key_owned[scale_at..scale_at + 4].fill(true);
            let card_scale = f32::from_le_bytes(
                key_bytes[scale_at..scale_at + 4]
                    .try_into()
                    .expect("four bytes"),
            );
            if card_scale.to_bits() != scale.to_bits() {
                note(format!(
                    "the key scale of position {position} head {head} is {card_scale:e}, not {scale:e}"
                ));
            }
            for dimension in 0..HEAD {
                let at = place * ROW + head * HEAD + dimension;
                let element = elements.start + dimension;
                key_owned[key_block + at] = true;
                value_owned[value_block + at] = true;
                let key = keys[element];
                let scaled = if key.is_finite() { key / scale } else { key };
                if !code_agrees(key_bytes[key_block + at], scaled) {
                    note(format!(
                        "the key code of position {position} head {head} dimension {dimension} is {:#04x} for {key:e} under {scale:e}",
                        key_bytes[key_block + at]
                    ));
                }
                if !code_agrees(value_bytes[value_block + at], values[element]) {
                    note(format!(
                        "the value code of position {position} head {head} dimension {dimension} is {:#04x} for {:e}",
                        value_bytes[value_block + at],
                        values[element]
                    ));
                }
            }
        }
    }
    for (name, bytes, owned) in [
        ("key", &key_bytes, &key_owned),
        ("value", &value_bytes, &value_owned),
    ] {
        let strayed = bytes
            .iter()
            .zip(owned)
            .filter(|(byte, owned)| !**owned && **byte != FILL)
            .count();
        if strayed != 0 {
            note(format!(
                "{strayed} bytes of the {name} pool no appended position owns were written"
            ));
        }
    }
    eprintln!(
        "dense_fp8 append positions={WRITTEN} key_block_bytes={KEY_BLOCK_BYTES} value_block_bytes={VALUE_BLOCK_BYTES} wrong={wrong}"
    );
    assert_eq!(wrong, 0, "{}", first_wrong.unwrap_or_default());
}

/// A prompt chunk's attention by `program` over the two pools: `tokens` queries from position
/// `first`, a wave a tile of sixteen queries and query head.
fn prompt_attention(
    runner: &mut DispatchRunner,
    program: Program,
    pools: (&MemoryBuffer, &MemoryBuffer),
    table: &MemoryBuffer,
    query: &MemoryBuffer,
    (first, tokens): (usize, usize),
) -> Vec<f32> {
    let out = runner
        .allocate_device((tokens * QUERY_ROW * 4) as u64)
        .expect("the answer");
    runner
        .submit(&[Dispatch {
            program,
            barrier: true,
            workgroups: (tokens / 16 * QUERY_HEADS) as u32,
            arguments: vec![
                (0, out.va()),
                (8, query.va()),
                (16, pools.0.va()),
                (24, pools.1.va()),
                (48, first as u64),
                (52, 0),
                RowVa::flat(table.va()).argument(56),
            ],
        }])
        .expect("the attention runs");
    contents(&out, tokens * QUERY_ROW * 4)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect()
}

/// **A cache both key formats hold exactly, and a query whose scores are exact sums.** A key is an
/// integer of magnitude at most seven under a power of two a position and head (every block of
/// thirty-two holds a seven, so the four-bit row's scale is that power); a query element is a
/// multiple of an eighth, most of them zero. Every product and every partial sum of a score is
/// then exact in single precision, so the order a program sums the depth in cannot move a bit.
struct ExactCache {
    depth: usize,
    blocks: usize,
    /// `[position][row]`: the integer, and the power of two of its head.
    integers: Vec<i8>,
    exponents: Vec<i32>,
    /// One byte an element, no NaN code.
    values: Vec<u8>,
}

impl ExactCache {
    fn new(seed: u64, depth: usize) -> Self {
        let integers = (0..depth * ROW)
            .map(|at| {
                if at % 32 == (mix(seed ^ 0x77, at / 32) % 32) as usize {
                    return if mix(seed, at) & 1 == 0 { 7 } else { -7 };
                }
                (mix(seed, at) % 15) as i8 - 7
            })
            .collect();
        let exponents = (0..depth * KEY_HEADS)
            .map(|at| (mix(seed ^ 0xe0, at) % 5) as i32 - 1)
            .collect();
        let values = (0..depth * ROW)
            .map(|at| {
                let code = (mix(seed ^ 0x7a, at) >> 16) as u8;
                if code & 0x7f == 0x7f { 0x30 } else { code }
            })
            .collect();
        Self {
            depth,
            // the entry past the last block is loaded by the walk and never used
            blocks: depth.div_ceil(BLOCK) + 1,
            integers,
            exponents,
            values,
        }
    }

    fn physical(&self, block: usize) -> usize {
        self.blocks - 1 - block
    }

    fn table(&self) -> Vec<u8> {
        (0..self.blocks)
            .flat_map(|block| (self.physical(block) as u32).to_le_bytes())
            .collect()
    }

    fn key(&self, position: usize, element: usize) -> f32 {
        f32::from(self.integers[position * ROW + element])
            * 2f32.powi(self.exponents[position * KEY_HEADS + element / HEAD])
    }

    /// The FP8 key pool: codes, then a head's scales; what no position owns is left at `FILL`.
    fn fp8_keys(&self) -> Vec<u8> {
        let mut pool = vec![FILL; self.blocks * KEY_BLOCK_BYTES];
        for position in 0..self.depth {
            let block = self.physical(position / BLOCK) * KEY_BLOCK_BYTES;
            let place = position % BLOCK;
            for element in 0..ROW {
                pool[block + place * ROW + element] =
                    e4m3_from_f32(f32::from(self.integers[position * ROW + element]));
            }
            for head in 0..KEY_HEADS {
                let scale = 2f32.powi(self.exponents[position * KEY_HEADS + head]);
                let at = block + BLOCK * ROW + head * BLOCK * 4 + place * 4;
                pool[at..at + 4].copy_from_slice(&scale.to_le_bytes());
            }
        }
        pool
    }

    /// The four-bit key pool over the same numbers, held to decode to them bit for bit.
    fn int4_keys(&self) -> Vec<u8> {
        let mut pool = vec![FILL; self.blocks * BLOCK * INT4_ROW_BYTES];
        for position in 0..self.depth {
            let keys: Vec<f32> = (0..ROW)
                .map(|element| self.key(position, element))
                .collect();
            let row = encode_int4_row(&keys).expect("a row of whole blocks");
            let held = decode_int4_row(&row, ROW).expect("the row decodes");
            assert!(
                held.iter()
                    .zip(&keys)
                    .all(|(held, key)| held.to_bits() == key.to_bits()),
                "the four-bit row does not hold position {position}'s keys exactly"
            );
            let at = (self.physical(position / BLOCK) * BLOCK + position % BLOCK) * INT4_ROW_BYTES;
            pool[at..at + INT4_ROW_BYTES].copy_from_slice(&row);
        }
        pool
    }

    fn value_pool(&self) -> Vec<u8> {
        let mut pool = vec![FILL; self.blocks * VALUE_BLOCK_BYTES];
        for position in 0..self.depth {
            let at = self.physical(position / BLOCK) * VALUE_BLOCK_BYTES + position % BLOCK * ROW;
            pool[at..at + ROW].copy_from_slice(&self.values[position * ROW..(position + 1) * ROW]);
        }
        pool
    }
}

/// A query of `tokens` rows: one element in sixteen a multiple of an eighth up to a half.
fn exact_query(seed: u64, tokens: usize) -> Vec<f32> {
    (0..tokens * QUERY_ROW)
        .map(|at| {
            let draw = mix(seed, at);
            if !draw.is_multiple_of(16) {
                return 0.0;
            }
            ((draw >> 8) % 9) as f32 / 8.0 - 0.5
        })
        .collect()
}

/// **The prompt attention over the FP8 cache answers the four-bit key program's bits** over a cache
/// both key formats hold exactly and one value pool: the two programs share the value product and
/// the softmax, so they differ in how a key tile becomes the operand and in the scale a score
/// takes, and with exact scores neither may move a bit. A chunk at the cache's start and one deep
/// in it (its first position on a tile, its history over several blocks that lie in reverse), the
/// last block's tail and the block past it left as garbage in both pools. Then a key that is the
/// NaN code poisons every later query of the four heads that read its key head and nothing else.
///
/// **Mutations caught** (each run on the card): the scale of another head, of the next position or
/// not multiplied at all; a pair of codes widened from the other half of its dword or into
/// another register of its tile; a lane's codes read from the other half of the head, or its scales
/// from the other half of the tile; the key block walked by the value block's bytes.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_fp8_prompt_attention_answers_the_four_bit_key_programs_bits() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let mut wrong = Vec::new();
    for (case, (first, tokens)) in [(0_usize, 48_usize), (144, 64)].into_iter().enumerate() {
        let cache = ExactCache::new(0xca5e + case as u64, first + tokens);
        let table = upload(&runner, &cache.table());
        let values = upload(&runner, &cache.value_pool());
        let fp8 = upload(&runner, &cache.fp8_keys());
        let int4 = upload(&runner, &cache.int4_keys());
        let query = exact_query(0x9e + case as u64, tokens);
        let query_buffer = upload(&runner, &floats(&query));
        let reference = prompt_attention(
            &mut runner,
            Program::AttentionFlashInt4KeysFp8Values,
            (&int4, &values),
            &table,
            &query_buffer,
            (first, tokens),
        );
        let answered = prompt_attention(
            &mut runner,
            Program::AttentionFlashFp8KeysFp8Values,
            (&fp8, &values),
            &table,
            &query_buffer,
            (first, tokens),
        );
        let differing = reference
            .iter()
            .zip(&answered)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let finite = reference.iter().filter(|value| value.is_finite()).count();
        // the softmax is no mean: rows of one head differ from token to token
        let moving = (1..tokens)
            .filter(|token| {
                reference[token * QUERY_ROW..token * QUERY_ROW + HEAD]
                    != reference[(token - 1) * QUERY_ROW..(token - 1) * QUERY_ROW + HEAD]
            })
            .count();
        eprintln!(
            "dense_fp8 prompt first={first} tokens={tokens} values={} differing={differing} finite={finite} moving_rows={moving}",
            reference.len()
        );
        if differing != 0 || finite != reference.len() || moving < tokens / 2 {
            wrong.push(format!(
                "first={first}: differing={differing} finite={finite} moving={moving}"
            ));
        }
        // a NaN key: position `poisoned` of key head 3
        let poisoned = first + 21;
        let mut keys = cache.fp8_keys();
        keys[cache.physical(poisoned / BLOCK) * KEY_BLOCK_BYTES
            + poisoned % BLOCK * ROW
            + 3 * HEAD
            + 77] = 0x7f;
        let fp8 = upload(&runner, &keys);
        let answered = prompt_attention(
            &mut runner,
            Program::AttentionFlashFp8KeysFp8Values,
            (&fp8, &values),
            &table,
            &query_buffer,
            (first, tokens),
        );
        let misplaced = answered
            .iter()
            .enumerate()
            .filter(|(at, value)| {
                let (token, head) = (at / QUERY_ROW, at % QUERY_ROW / HEAD);
                let reads = head / 4 == 3 && first + token >= poisoned;
                value.is_nan() != reads
            })
            .count();
        eprintln!("dense_fp8 prompt first={first} nan_key_at={poisoned} misplaced={misplaced}");
        if misplaced != 0 {
            wrong.push(format!(
                "first={first}: a NaN key reached {misplaced} wrong elements"
            ));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// Seats of the decode tests, and blocks a seat's row of the block table names.
const SEATS: usize = 3;
const PAGES: usize = 24;
/// Rows a step or a verify pass of these tests carries at most.
const MOST_ROWS: usize = 12;
/// Rotary pairs of a head: a position's cosines and sines are this many each.
const PAIRS: usize = HEAD / 2;

/// The physical block of a seat's page: the seats interleaved, the whole pool in reverse.
fn seat_block(seat: usize, page: usize) -> usize {
    SEATS * PAGES - 1 - (page * SEATS + seat)
}

/// A draw in `[-1, 1)`.
fn unit(seed: u64, index: usize) -> f32 {
    (mix(seed, index) >> 40) as f32 / 8_388_608.0 - 1.0
}

/// An E4M3 code that is no NaN.
fn finite_code(seed: u64, index: usize) -> u8 {
    let code = (mix(seed, index) >> 24) as u8;
    if code & 0x7f == 0x7f {
        code & 0xf7
    } else {
        code
    }
}

/// The interleaved rotation of a row of heads, in the card's operation order.
fn rotated(row: &[f32], cosine: &[f32], sine: &[f32]) -> Vec<f32> {
    let mut out = row.to_vec();
    for head in out.chunks_mut(HEAD) {
        for pair in 0..PAIRS {
            let (low, high) = (head[2 * pair], head[2 * pair + 1]);
            head[2 * pair] = low * cosine[pair] - high * sine[pair];
            head[2 * pair + 1] = low * sine[pair] + high * cosine[pair];
        }
    }
    out
}

/// What one decode step is given for a seat, and what the FP8 append makes of it.
struct DecodeStep {
    seat: usize,
    position: usize,
    /// As the engine stages them: before the rotation.
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
}

impl DecodeStep {
    /// A step whose key heads lie in the binades `2^3..2^5` and over, so every code of the appended
    /// key is a normal half-precision number under its scale.
    fn new(seed: u64, seat: usize, position: usize) -> Self {
        let seed = seed ^ ((seat as u64) << 32) ^ position as u64;
        let magnitude = |head: usize| 2f32.powi(3 + (mix(seed, head) % 3) as i32);
        let mut key: Vec<f32> = (0..ROW)
            .map(|at| unit(seed ^ 0x6b, at) * magnitude(at / HEAD))
            .collect();
        // every other head has one element three binades over the rest, at a dimension of its
        // own, so its scale is that one element's
        for head in (0..KEY_HEADS).step_by(2) {
            let draw = mix(seed ^ 0x9ea, head);
            key[head * HEAD + (draw >> 8) as usize % HEAD] =
                if draw & 1 == 0 { 8.0 } else { -8.0 } * magnitude(head);
        }
        Self {
            seat,
            position,
            query: (0..QUERY_ROW)
                .map(|at| unit(seed ^ 0x71, at) * 0.02)
                .collect(),
            key,
            value: (0..ROW)
                .map(|at| {
                    unit(seed ^ 0x76, at) * 2f32.powi((mix(seed ^ 1, at / HEAD) % 7) as i32 - 3)
                })
                .collect(),
        }
    }

    fn stream(&self) -> BatchStream {
        BatchStream {
            position: self.position as u32,
            region: self.seat as u32,
        }
    }
}

/// A position's cosines and sines, a pair of the head each.
fn rotary(position: usize) -> (Vec<f32>, Vec<f32>) {
    (0..PAIRS)
        .map(|pair| {
            let angle = position as f32 * 10_000f32.powf(-(pair as f32) / PAIRS as f32);
            (angle.cos(), angle.sin())
        })
        .unzip()
}

/// **The two caches of the decode tests over one history**: the FP8 pools, and half-precision
/// pools that hold the same numbers exactly (a key is its code times its scale). A seat's history
/// is every position below `depths[seat]`.
struct DecodePools {
    fp8_keys: Vec<u8>,
    fp8_values: Vec<u8>,
    half_keys: Vec<u8>,
    half_values: Vec<u8>,
}

impl DecodePools {
    fn new(seed: u64, depths: [usize; SEATS]) -> Self {
        let blocks = SEATS * PAGES;
        let mut pools = Self {
            fp8_keys: vec![FILL; blocks * KEY_BLOCK_BYTES],
            fp8_values: vec![FILL; blocks * VALUE_BLOCK_BYTES],
            half_keys: vec![0; blocks * BLOCK * ROW * 2],
            half_values: vec![0; blocks * BLOCK * ROW * 2],
        };
        for (seat, depth) in depths.into_iter().enumerate() {
            for position in 0..depth {
                let seed = seed ^ ((seat as u64) << 40) ^ ((position as u64) << 8);
                let keys: Vec<u8> = (0..ROW).map(|at| finite_code(seed ^ 0x6b, at)).collect();
                let values: Vec<u8> = (0..ROW).map(|at| finite_code(seed ^ 0x76, at)).collect();
                let scales: Vec<f32> = (0..KEY_HEADS)
                    .map(|head| 2f32.powi((mix(seed ^ 0x5c, head) % 4) as i32 - 5))
                    .collect();
                pools.write(seat, position, &keys, &scales, &values);
            }
        }
        pools
    }

    /// Writes one position into both caches from its codes and scales.
    fn write(&mut self, seat: usize, position: usize, keys: &[u8], scales: &[f32], values: &[u8]) {
        let (block, slot) = (seat_block(seat, position / BLOCK), position % BLOCK);
        let at = block * KEY_BLOCK_BYTES + slot * ROW;
        self.fp8_keys[at..at + ROW].copy_from_slice(keys);
        for (head, scale) in scales.iter().enumerate() {
            let at = block * KEY_BLOCK_BYTES + BLOCK * ROW + head * BLOCK * 4 + slot * 4;
            self.fp8_keys[at..at + 4].copy_from_slice(&scale.to_le_bytes());
        }
        let at = block * VALUE_BLOCK_BYTES + slot * ROW;
        self.fp8_values[at..at + ROW].copy_from_slice(values);
        let base = (block * BLOCK + slot) * ROW * 2;
        for element in 0..ROW {
            let key = e4m3_to_f32(keys[element]).expect("no NaN code") * scales[element / HEAD];
            let value = e4m3_to_f32(values[element]).expect("no NaN code");
            for (pool, number) in [(&mut self.half_keys, key), (&mut self.half_values, value)] {
                let half = half_bits(number);
                assert_eq!(
                    half_value(half).to_bits(),
                    number.to_bits(),
                    "half precision does not hold {number:e}"
                );
                assert!(
                    number == 0.0 || number.abs() >= 6.103_515_6e-5,
                    "{number:e} is no normal half-precision number"
                );
                pool[base + 2 * element..base + 2 * element + 2]
                    .copy_from_slice(&half.to_le_bytes());
            }
        }
    }
}

/// What the FP8 append writes for a step, by the host: the key codes and scales of the rotated key
/// and the value codes.
fn appended(step: &DecodeStep) -> (Vec<u8>, Vec<f32>, Vec<u8>) {
    let (cosine, sine) = rotary(step.position);
    let key = rotated(&step.key, &cosine, &sine);
    let scales: Vec<f32> = key.chunks(HEAD).map(key_scale).collect();
    let keys = key
        .iter()
        .enumerate()
        .map(|(at, value)| {
            if value.is_finite() {
                e4m3_from_f32(value / scales[at / HEAD])
            } else {
                0x7f
            }
        })
        .collect();
    let values = step
        .value
        .iter()
        .map(|value| {
            if value.is_finite() {
                e4m3_from_f32(value.clamp(-448.0, 448.0))
            } else {
                0x7f
            }
        })
        .collect();
    (keys, scales, values)
}

/// The card's buffers of a decode step over one cache format.
struct DecodeCard {
    keys: MemoryBuffer,
    values: MemoryBuffer,
    table: MemoryBuffer,
    query: MemoryBuffer,
    answer: MemoryBuffer,
    key_stage: MemoryBuffer,
    value_stage: MemoryBuffer,
    positions: MemoryBuffer,
    scratch: MemoryBuffer,
    cosine: MemoryBuffer,
    sine: MemoryBuffer,
}

/// One row of a pass: where it stands, and its query, key and value rows as the engine stages them.
type StepRow<'a> = (BatchStream, &'a [f32], &'a [f32], &'a [f32]);

/// Which plan of the dense decode attention a test runs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    /// A batched step: the fused program, a workgroup a row.
    Step,
    /// The dispatch a verify pass begins with, which stops after the append.
    AppendOnly,
    /// A verify pass whose rows attend through the fused program.
    VerifyFused,
    /// A verify pass whose runs of a seat's rows attend through the rows program.
    VerifyRows,
}

/// What a step's rows are rotated by on the card.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Rotation {
    /// Every position's own cosines and sines.
    Own,
    /// One and zero: the rows arrive rotated.
    Identity,
}

impl DecodeCard {
    fn new(runner: &DispatchRunner, keys: &[u8], values: &[u8], rotation: Rotation) -> Self {
        let table: Vec<u8> = (0..SEATS)
            .flat_map(|seat| (0..PAGES).map(move |page| seat_block(seat, page) as u32))
            .flat_map(u32::to_le_bytes)
            .collect();
        let (mut cosines, mut sines) = (Vec::new(), Vec::new());
        for position in 0..PAGES * BLOCK {
            let (cosine, sine) = match rotation {
                Rotation::Own => rotary(position),
                Rotation::Identity => (vec![1.0; PAIRS], vec![0.0; PAIRS]),
            };
            cosines.extend(cosine);
            sines.extend(sine);
        }
        Self {
            keys: upload(runner, keys),
            values: upload(runner, values),
            table: upload(runner, &table),
            query: upload(runner, &vec![0; MOST_ROWS * QUERY_ROW * 4]),
            answer: upload(runner, &vec![0; MOST_ROWS * QUERY_ROW * 4]),
            key_stage: upload(runner, &vec![0; MOST_ROWS * ROW * 4]),
            value_stage: upload(runner, &vec![0; MOST_ROWS * ROW * 4]),
            positions: upload(runner, &[0; MOST_ROWS * 16]),
            scratch: upload(
                runner,
                &vec![0; MOST_ROWS * attention_split_scratch_bytes(QUERY_HEADS) as usize],
            ),
            cosine: upload(runner, &floats(&cosines)),
            sine: upload(runner, &floats(&sines)),
        }
    }

    /// One step over `rows` (a seat, its position, its query, key and value rows) by `program`,
    /// each seat's history cut into `slices`; with `append_only` the dispatch that stops after the
    /// append. Every row's answer, in order.
    fn step(
        &mut self,
        runner: &mut DispatchRunner,
        program: Program,
        rows: &[StepRow<'_>],
        slices: u32,
        append_only: bool,
    ) -> Vec<Vec<f32>> {
        let pass = if append_only {
            Pass::AppendOnly
        } else {
            Pass::Step
        };
        self.pass(runner, program, rows, slices, pass).0
    }

    /// The same for any pass; with the programs the plan dispatched, in order.
    fn pass(
        &mut self,
        runner: &mut DispatchRunner,
        program: Program,
        rows: &[StepRow<'_>],
        slices: u32,
        pass: Pass,
    ) -> (Vec<Vec<f32>>, Vec<Program>) {
        assert!(rows.len() <= MOST_ROWS);
        let (mut queries, mut keys, mut values, mut records) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (stream, query, key, value) in rows {
            queries.extend(floats(query));
            keys.extend(floats(key));
            values.extend(floats(value));
            records.extend_from_slice(&stream.position.to_le_bytes());
            records.extend_from_slice(&stream.region.to_le_bytes());
            let row = self.table.va() + (stream.region as usize * PAGES * 4) as u64;
            records.extend_from_slice(&row.to_le_bytes());
        }
        self.query.write(0, &queries).expect("the queries");
        self.key_stage.write(0, &keys).expect("the keys");
        self.value_stage.write(0, &values).expect("the values");
        self.positions.write(0, &records).expect("the records");
        self.answer
            .write(0, &vec![0xff; rows.len() * QUERY_ROW * 4])
            .expect("a poisoned answer");
        let addresses = DecodeAttentionAddresses {
            attention: self.answer.va(),
            query: self.query.va(),
            keys: self.keys.va(),
            values: self.values.va(),
            key_stage: self.key_stage.va(),
            value_stage: self.value_stage.va(),
            scratch: self.scratch.va(),
            positions: self.positions.va(),
            cosine: self.cosine.va(),
            sine: self.sine.va(),
            heads: DenseHeads {
                first_key: 0,
                key_heads: KEY_HEADS,
            },
            // the plan names the programs of the cache the pools hold, as the engine's does
            cache: match program {
                Program::AttentionDecodeFusedFp8 => crate::kernels::catalogue::CacheStreams::FP8,
                _ => crate::kernels::catalogue::CacheStreams::HALF,
            },
            spread: super::chunk::AttentionSpread::ByThePass,
        };
        let streams: Vec<BatchStream> = rows.iter().map(|row| row.0).collect();
        let road = match pass {
            Pass::VerifyRows => AttentionRoad::Rows,
            _ => AttentionRoad::Fused,
        };
        let mut plan = decode_attention_plan(
            &streams,
            pass != Pass::Step,
            road,
            |_| Ok(slices),
            &addresses,
        )
        .expect("a plan");
        let rows_program = match program {
            Program::AttentionDecodeFusedFp8 => Program::AttentionDecodeRowsFp8,
            _ => Program::AttentionDecodeRows,
        };
        assert!(
            plan.iter()
                .all(|dispatch| dispatch.program == program || dispatch.program == rows_program),
            "the plan names a program of another cache"
        );
        if pass != Pass::Step {
            assert!(plan[0].arguments.contains(&(96, 1)));
        }
        if pass == Pass::AppendOnly {
            plan.truncate(1);
        }
        let programs = plan.iter().map(|dispatch| dispatch.program).collect();
        runner.submit(&plan).expect("the pass runs");
        let all = self
            .answer
            .read_f32(0, rows.len() * QUERY_ROW)
            .expect("the answers");
        (
            all.chunks(QUERY_ROW).map(<[f32]>::to_vec).collect(),
            programs,
        )
    }
}

fn differing(a: &[f32], b: &[f32]) -> usize {
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

/// **The fused decode step over the FP8 cache appends the host codec's bytes and answers the
/// half-precision program's bits.** Three seats at positions of their own (inside a block, on a
/// block's first slot, deep enough for whole turns), blocks interleaved and in reverse.
///
/// - the append: every key code, every scale's bits and every value code of each step's position
///   are the host's for the rotated key and the value, and no other byte of either pool moves;
/// - the answer: `AttentionDecodeFused` over half-precision pools that hold the same numbers
///   (history and, for the step's own position, what the FP8 append wrote), given the rows already
///   rotated, answers the same bits. The two programs share the fold; the FP8 one takes a key's
///   power-of-two scale after the sum, which moves no bit;
/// - a row alone answers what it answers in the batch, and a history cut into four slices is held
///   to the half-precision program cut the same way;
/// - the dispatch that stops after the append writes the same bytes and no answer.
///
/// **Mutations caught** (each run on the card, with the test of what is no number below): a pair
/// of key codes widened from the other half of its dword; the score not taking its key's scale;
/// the values read a dword on; a lane group's scale of the wave's first position, or of another
/// head; the key block walked by the value block's bytes; the key codes read at the value
/// stream's offset; the appended scale at another head's slot or a binade off; the appended
/// maximum not carried across the wave's halves, or over three of a lane's four elements; an
/// appended value past the range, or a key that is no number, left to the conversion.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_fp8_decode_step_appends_the_codecs_bytes_and_answers_the_half_programs_bits() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let mut wrong = Vec::new();
    let depths = [37, 160, 333];
    let pools = DecodePools::new(0xdec0, depths);
    let steps: Vec<DecodeStep> = depths
        .into_iter()
        .enumerate()
        .map(|(seat, position)| DecodeStep::new(0x57e9, seat, position))
        .collect();
    // what the append is held to, and the half-precision pools with the step's positions in them
    let mut after = DecodePools {
        fp8_keys: pools.fp8_keys.clone(),
        fp8_values: pools.fp8_values.clone(),
        half_keys: pools.half_keys.clone(),
        half_values: pools.half_values.clone(),
    };
    let mut references = Vec::new();
    for step in &steps {
        let (keys, scales, values) = appended(step);
        after.write(step.seat, step.position, &keys, &scales, &values);
        let (cosine, sine) = rotary(step.position);
        let key: Vec<f32> = keys
            .iter()
            .enumerate()
            .map(|(at, code)| e4m3_to_f32(*code).expect("finite") * scales[at / HEAD])
            .collect();
        let value: Vec<f32> = values
            .iter()
            .map(|code| e4m3_to_f32(*code).expect("finite"))
            .collect();
        references.push((rotated(&step.query, &cosine, &sine), key, value));
    }
    let own: Vec<StepRow<'_>> = steps
        .iter()
        .map(|step| {
            (
                step.stream(),
                &step.query[..],
                &step.key[..],
                &step.value[..],
            )
        })
        .collect();
    let given: Vec<StepRow<'_>> = steps
        .iter()
        .zip(&references)
        .map(|(step, (query, key, value))| (step.stream(), &query[..], &key[..], &value[..]))
        .collect();
    for slices in [1_u32, 4] {
        let mut fp8 = DecodeCard::new(&runner, &pools.fp8_keys, &pools.fp8_values, Rotation::Own);
        let answered = fp8.step(
            &mut runner,
            Program::AttentionDecodeFusedFp8,
            &own,
            slices,
            false,
        );
        let keys = contents(&fp8.keys, after.fp8_keys.len());
        let values = contents(&fp8.values, after.fp8_values.len());
        let key_bytes = keys
            .iter()
            .zip(&after.fp8_keys)
            .filter(|(a, b)| a != b)
            .count();
        let value_bytes = values
            .iter()
            .zip(&after.fp8_values)
            .filter(|(a, b)| a != b)
            .count();
        let mut half = DecodeCard::new(
            &runner,
            &pools.half_keys,
            &pools.half_values,
            Rotation::Identity,
        );
        let reference = half.step(
            &mut runner,
            Program::AttentionDecodeFused,
            &given,
            slices,
            false,
        );
        let half_pool = contents(&half.keys, after.half_keys.len());
        let half_bytes = half_pool
            .iter()
            .zip(&after.half_keys)
            .filter(|(a, b)| a != b)
            .count();
        let apart: usize = answered
            .iter()
            .zip(&reference)
            .map(|(a, b)| differing(a, b))
            .sum();
        let finite = answered
            .iter()
            .flatten()
            .filter(|value| value.is_finite())
            .count();
        let moving = (1..QUERY_HEADS)
            .filter(|head| {
                answered[2][head * HEAD..(head + 1) * HEAD]
                    != answered[2][(head - 1) * HEAD..head * HEAD]
            })
            .count();
        eprintln!(
            "dense_fp8 decode slices={slices} rows={} key_bytes_wrong={key_bytes} value_bytes_wrong={value_bytes} reference_pool_wrong={half_bytes} answers_differing={apart} finite={finite}/{} moving_heads={moving}",
            answered.len(),
            SEATS * QUERY_ROW
        );
        if key_bytes + value_bytes + half_bytes + apart != 0
            || finite != SEATS * QUERY_ROW
            || moving < QUERY_HEADS / 2
        {
            wrong.push(format!(
                "slices={slices}: keys={key_bytes} values={value_bytes} reference={half_bytes} answers={apart} finite={finite} moving={moving}"
            ));
        }
        // a row alone answers its bits of the batch
        for (row, step) in own.iter().enumerate() {
            let mut alone =
                DecodeCard::new(&runner, &pools.fp8_keys, &pools.fp8_values, Rotation::Own);
            let solo = alone.step(
                &mut runner,
                Program::AttentionDecodeFusedFp8,
                std::slice::from_ref(step),
                slices,
                false,
            );
            let apart = differing(&solo[0], &answered[row]);
            eprintln!("dense_fp8 decode slices={slices} row={row} alone_differing={apart}");
            if apart != 0 {
                wrong.push(format!(
                    "slices={slices}: row {row} alone differs in {apart}"
                ));
            }
        }
    }
    // the dispatch that stops after the append
    let mut fp8 = DecodeCard::new(&runner, &pools.fp8_keys, &pools.fp8_values, Rotation::Own);
    let untouched = fp8.step(&mut runner, Program::AttentionDecodeFusedFp8, &own, 1, true);
    let keys = contents(&fp8.keys, after.fp8_keys.len());
    let values = contents(&fp8.values, after.fp8_values.len());
    let bytes = keys
        .iter()
        .zip(&after.fp8_keys)
        .chain(values.iter().zip(&after.fp8_values))
        .filter(|(a, b)| a != b)
        .count();
    let answered = untouched
        .iter()
        .flatten()
        .filter(|value| value.to_bits() != u32::MAX)
        .count();
    eprintln!(
        "dense_fp8 decode append_only bytes_wrong={bytes} answer_elements_written={answered}"
    );
    if bytes != 0 || answered != 0 {
        wrong.push(format!("append only: bytes={bytes} answered={answered}"));
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// **What is no finite number reaches the cache as the NaN code and the answer as a NaN**, and a
/// value past the format's range is written as its largest magnitude. One seat's step whose key
/// has a NaN in one head, an infinity in another and a head of nothing but NaNs, and whose value
/// has every kind in a fourth: the appended bytes are the host's, the scales come from the finite
/// elements, the query heads over those three key heads answer NaNs and the others numbers.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_fp8_decode_step_writes_what_is_no_number_as_the_nan_code() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let depths = [0, 53, 0];
    let pools = DecodePools::new(0x0bad, depths);
    let mut step = DecodeStep::new(0x0bad, 1, 53);
    step.key[2 * HEAD + 9] = f32::NAN;
    step.key[5 * HEAD + 100] = f32::INFINITY;
    for element in 0..HEAD {
        step.key[6 * HEAD + element] = f32::NAN;
    }
    for (element, value) in [
        (0, f32::NAN),
        (1, f32::INFINITY),
        (2, f32::NEG_INFINITY),
        (3, 1.0e6),
        (4, -449.0),
        (5, 448.0),
        (6, 460.0),
        (7, 1.0e-9),
    ] {
        step.value[7 * HEAD + element] = value;
    }
    let (cosine, sine) = rotary(step.position);
    let key = rotated(&step.key, &cosine, &sine);
    let mut fp8 = DecodeCard::new(&runner, &pools.fp8_keys, &pools.fp8_values, Rotation::Own);
    let answered = fp8.step(
        &mut runner,
        Program::AttentionDecodeFusedFp8,
        &[(step.stream(), &step.query, &step.key, &step.value)],
        1,
        false,
    );
    let keys = contents(&fp8.keys, pools.fp8_keys.len());
    let values = contents(&fp8.values, pools.fp8_values.len());
    let (block, slot) = (seat_block(1, 53 / BLOCK), 53 % BLOCK);
    let mut wrong = Vec::new();
    for head in 0..KEY_HEADS {
        let row = &key[head * HEAD..(head + 1) * HEAD];
        let scale = key_scale(row);
        let at = block * KEY_BLOCK_BYTES + BLOCK * ROW + head * BLOCK * 4 + slot * 4;
        let card = f32::from_le_bytes(keys[at..at + 4].try_into().expect("four bytes"));
        if card.to_bits() != scale.to_bits() {
            wrong.push(format!("head {head}: scale {card:e}, the host's {scale:e}"));
        }
        for (dimension, value) in row.iter().enumerate() {
            let code = keys[block * KEY_BLOCK_BYTES + slot * ROW + head * HEAD + dimension];
            if !code_agrees(code, value / scale) && wrong.len() < 8 {
                wrong.push(format!(
                    "key head {head} dim {dimension}: {code:#04x} for {value:e}"
                ));
            }
        }
    }
    for (element, value) in step.value.iter().enumerate() {
        let code = values[block * VALUE_BLOCK_BYTES + slot * ROW + element];
        // an infinity is no finite number and is no 448
        let held = if value.is_finite() {
            value.clamp(-448.0, 448.0)
        } else {
            *value
        };
        if !code_agrees(code, held) && wrong.len() < 8 {
            wrong.push(format!("value {element}: {code:#04x} for {value:e}"));
        }
    }
    let misplaced = answered[0]
        .chunks(HEAD)
        .enumerate()
        .filter(|(head, row)| {
            let poisoned = matches!(head / 4, 2 | 5 | 6);
            if poisoned {
                !row.iter().all(|value| value.is_nan())
            } else if head / 4 == 7 {
                // the value's own NaNs stay in their elements
                row.iter()
                    .enumerate()
                    .any(|(dimension, value)| value.is_nan() != (dimension < 3))
            } else {
                !row.iter().all(|value| value.is_finite())
            }
        })
        .count();
    eprintln!(
        "dense_fp8 decode specials byte_findings={} heads_misplaced={misplaced}",
        wrong.len()
    );
    if misplaced != 0 {
        wrong.push(format!("{misplaced} query heads answer the wrong kind"));
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// **A verify pass's rows over the FP8 cache answer the fused FP8 program's bits.** One seat's run
/// of three rows, another's single row and a third's run of five (two workgroups of the rows
/// program: three rows and two), each row a draft position after the one before it: the pass that
/// attends through `AttentionDecodeRowsFp8` answers every row what the pass that attends through
/// `AttentionDecodeFusedFp8` answers, bit for bit, at one slice a seat and at four; and a seat's
/// run alone answers what it answers among the others.
///
/// **Mutations caught** (each run on the card): a pair of key codes widened from the other half
/// of its dword; a row's score not taking its key's scale; the values read a dword on, or a
/// pair's halves exchanged; a lane group's scale of the wave's first position, or of another
/// head; the key block walked by the value block's bytes; the scale's slot of its block not
/// added.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_fp8_verify_rows_answer_the_fused_fp8_programs_bits() {
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let mut wrong = Vec::new();
    let depths = [37, 160, 330];
    let pools = DecodePools::new(0x0f0e, depths);
    let steps: Vec<DecodeStep> = [(0, 3), (1, 1), (2, 5)]
        .into_iter()
        .flat_map(|(seat, rows)| {
            (0..rows).map(move |row| DecodeStep::new(0x7075, seat, depths[seat] + row))
        })
        .collect();
    let rows: Vec<StepRow<'_>> = steps
        .iter()
        .map(|step| {
            (
                step.stream(),
                &step.query[..],
                &step.key[..],
                &step.value[..],
            )
        })
        .collect();
    for slices in [1_u32, 4] {
        let mut answers = Vec::new();
        for pass in [Pass::VerifyFused, Pass::VerifyRows] {
            let mut card =
                DecodeCard::new(&runner, &pools.fp8_keys, &pools.fp8_values, Rotation::Own);
            let (answered, programs) = card.pass(
                &mut runner,
                Program::AttentionDecodeFusedFp8,
                &rows,
                slices,
                pass,
            );
            let through_rows = programs
                .iter()
                .filter(|program| **program == Program::AttentionDecodeRowsFp8)
                .count();
            assert!(
                programs.iter().all(|program| matches!(
                    program,
                    Program::AttentionDecodeFusedFp8 | Program::AttentionDecodeRowsFp8
                )),
                "the plan dispatched {programs:?}"
            );
            assert_eq!(
                through_rows != 0,
                pass == Pass::VerifyRows,
                "the plan dispatched {programs:?}"
            );
            answers.push(answered);
        }
        let apart: usize = answers[0]
            .iter()
            .zip(&answers[1])
            .map(|(a, b)| differing(a, b))
            .sum();
        let finite = answers[1]
            .iter()
            .flatten()
            .filter(|value| value.is_finite())
            .count();
        // rows of a run are not copies of each other
        let moving = (1..rows.len())
            .filter(|row| answers[1][*row] != answers[1][row - 1])
            .count();
        // the third seat's run alone
        let mut card = DecodeCard::new(&runner, &pools.fp8_keys, &pools.fp8_values, Rotation::Own);
        let (alone, _) = card.pass(
            &mut runner,
            Program::AttentionDecodeFusedFp8,
            &rows[4..],
            slices,
            Pass::VerifyRows,
        );
        let alone_apart: usize = alone
            .iter()
            .zip(&answers[1][4..])
            .map(|(a, b)| differing(a, b))
            .sum();
        eprintln!(
            "dense_fp8 verify rows slices={slices} rows={} differing_from_fused={apart} finite={finite}/{} moving_rows={moving} run_alone_differing={alone_apart}",
            rows.len(),
            rows.len() * QUERY_ROW
        );
        if apart != 0
            || alone_apart != 0
            || finite != rows.len() * QUERY_ROW
            || moving != rows.len() - 1
        {
            wrong.push(format!(
                "slices={slices}: apart={apart} alone={alone_apart} finite={finite} moving={moving}"
            ));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// **A share's four FP8 programs answer the whole model's four for its heads** (the group's slice
/// of the amendment): for every share of the eight key heads a floor partition over two to eight
/// cards gives (one to four key heads, from every first head such a partition has), its batched
/// append's codes and scales, its prompt attention, its fused step and its verify rows, each
/// beside the whole FP8 programs over the same rows and a block table that runs backwards. Every
/// byte of both pools and every bit of every attended row is the whole program's.
///
/// **Mutations (run on the card, 2026-11-27).** The append's source row left a row of the whole
/// model's eight key heads (`s_mul_i32 s22, s14, {}` with `ROW * 4` in `dense_fp8::emit_append`,
/// re-emitted): the share of three key heads reads past its source rows and its dispatch
/// faults. A share's scale plane left the whole model's (`scale_plane(KV_STRIDE)` in
/// `attention_flash::emit`, re-emitted): the first share's prompt attention differs in 98,304
/// cells.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn the_fp8_share_programs_answer_the_whole_fp8_programs_bits() {
    use super::catalogue::CacheStreams;
    let mut runner = DispatchRunner::open_unprobed().expect("the card opens");
    let mut compared = 0;
    let mut programs: Vec<Program> = Vec::new();
    for (first, chunk) in [(37_usize, 48_usize), (0, 16), (160, 32)] {
        let answers =
            super::dense_shares::dense_share_answers(&mut runner, first, chunk, CacheStreams::FP8)
                .expect("the share programs run");
        for answer in answers {
            assert_eq!(answer.answered.len(), answer.whole.len(), "{}", answer.name);
            assert!(!answer.answered.is_empty(), "{}", answer.name);
            let wrong = answer
                .answered
                .iter()
                .zip(&answer.whole)
                .filter(|(own, whole)| own.to_bits() != whole.to_bits())
                .count();
            assert_eq!(
                wrong, 0,
                "{} first={first}: {wrong} cells differ from the whole program's",
                answer.name
            );
            if answer.name.contains("attention") {
                assert!(
                    answer.answered.iter().all(|value| value.is_finite())
                        && answer.answered.iter().any(|value| *value != 0.0),
                    "{}: an attended row is finite and not all zero",
                    answer.name
                );
            }
            if !programs.contains(&answer.program) {
                programs.push(answer.program);
            }
            compared += 1;
        }
    }
    // the sixteen share programs, and the heads rotation the fused step is compared beside
    for key_heads in 1..=4 {
        let own = DenseHeads {
            first_key: 0,
            key_heads,
        }
        .programs_over(CacheStreams::FP8)
        .expect("a share's programs");
        for program in [own.prompt, own.fused, own.rows, own.append] {
            assert!(programs.contains(&program), "{program:?} was not compared");
        }
    }
    println!(
        "fp8_share_programs compared={compared} programs={}",
        programs.len()
    );
}
