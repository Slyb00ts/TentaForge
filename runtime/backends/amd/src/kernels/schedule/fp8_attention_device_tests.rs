// =============================================================================
// File: fp8_attention_device_tests.rs
// Description: Card tests of the FP8 cache's decode and verify attention (`AttentionFp8` and its
//              fold) at long context: every verify row is its single step's row byte for byte (T1),
//              the kernel's output digests (T2), the fold's own digests at every remainder of its
//              slice loops (T2b), every slice record finite and inside its values' range (T7), and
//              the kernel's price by rows and context (T6, diagnostic). Every test opens /dev/kfd
//              and is ignored.
// Example: cargo test -p tenta-backend-amd --release --lib fp8_attention_device_tests -- --ignored --test-threads=1 --nocapture
// =============================================================================

//! **What these tests read and write.** A synthetic layer of the FP8 cache, reached through real
//! block-table rows (seat zero's row is the identity, so a block's position is its index; the other
//! seats' rows are shuffles of the same pool), queries drawn per seat and position, and the
//! production dispatch builder [`fp8_dispatches`] at the geometries the engine attends: twelve
//! query heads over two key heads (a card of the 27B pair, a cache row of 512) and twenty-four
//! over four (one card, a row of 1,024). Nothing here builds a dispatch of its own, so the tests
//! price and check what a verify pass and a single step really submit.
//!
//! **Device memory.** At 205,000 positions a layer's key and value pool is 213 MB on the pair's
//! geometry and 426 MB on one card's, and the partials of a 64-row pass are 318 MB and 636 MB. The
//! cost harness holds sixteen distinct pools of the pair's geometry (3.4 GB), so no cache level
//! holds a layer for the next one. T7's sweep needs the 205,000-position pool.
//!
//! **State of the fixture.** T1 passed on the kernel before any lever (window a32-attn1, 4,125
//! rows, none differing) and after lever B and the fold's prefetch. The slice record became half
//! precision (TF-P02-104 lever H, owner decision of 2026-11-08, ADR-0050 amendment of that date)
//! and a row's slices became a function of its own length (lever G, the split rule
//! `fp8_split_rule`, same decision): every row's bits moved by them, so T2's and T2b's tables were
//! captured again on the card (windows a32-gh1 and, after the rule's 512-wave bound, a32-gh2,
//! where T1 passed too); the
//! tables frozen before (windows a32-attn1 and a32-fold) are in the history of this file. T6's
//! figures of window a32-attn1 are the baseline the levers are priced against. T7 was the record of the hardware facts the rejected exact rescale skip
//! rested on (window a32-attn2), read from the single-precision accumulator lever H no longer
//! stores; it now holds every half-precision record finite and inside its values' range.

use super::*;
use crate::kernels::chunk::RowVa;
use crate::kernels::qwen::DispatchRunner;
use std::collections::HashMap;
use std::time::Duration;

const HEAD_DIM: usize = 256;
/// Rows a verify call carries at most (ADR-0038 amendment: 64 rows a call).
const ROWS_MOST: usize = 64;
/// Seats a pool's table has rows for: seat zero the identity, the others shuffles.
const SEATS: usize = 8;
/// Positions the pools of T1 and T2 hold: the farthest case is a 64-row run from 204,800.
const POSITIONS_MOST: usize = 205_000;
/// Blocks written to the device in one write.
const FILL_BATCH: usize = 256;

/// **The query and key heads a card attends.**
#[derive(Clone, Copy, Debug)]
struct Geometry {
    kv_heads: usize,
}

impl Geometry {
    /// A card of the 27B tensor-parallel pair: twelve query heads over two key heads.
    const PAIR: Self = Self { kv_heads: 2 };
    /// One card holding the whole model: twenty-four query heads over four key heads.
    const CARD: Self = Self { kv_heads: 4 };

    const fn heads(self) -> usize {
        self.kv_heads * FP8_GROUP
    }

    const fn cache_row(self) -> usize {
        self.kv_heads * HEAD_DIM
    }

    /// Bytes of one block of sixteen positions: the codes, then a scale a position and key head.
    const fn block_bytes(self) -> usize {
        16 * self.cache_row() + self.cache_row() / 4
    }

    /// Single-precision elements of one query or attended row.
    const fn row_floats(self) -> usize {
        self.heads() * HEAD_DIM
    }

    /// Where a key code `(position in block, head, dimension)` stands: position-major.
    const fn key_code(self, position: usize, head: usize, dimension: usize) -> usize {
        position * self.cache_row() + head * HEAD_DIM + dimension
    }

    /// Where a value code stands: a head's codes transposed inside the block.
    const fn value_code(position: usize, head: usize, dimension: usize) -> usize {
        head * 16 * HEAD_DIM + dimension * 16 + position
    }

    /// Where the scale of `(position in block, head)` stands, keys and values alike.
    const fn scale(self, position: usize, head: usize) -> usize {
        16 * self.cache_row() + head * 64 + position * 4
    }
}

/// A splitmix64 stream: the corpus is a function of its seeds alone, so the digests are too.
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

    /// A real-shaped scale, `0.002 ..= 0.022`.
    fn scale(&mut self) -> f32 {
        0.002 + 0.02 * self.unit().abs()
    }

    /// Random E4M3 codes, never a NaN code (`0x7f`, `0xff`).
    fn codes(&mut self, into: &mut [u8]) {
        for chunk in into.chunks_mut(8) {
            let word = self.next().to_le_bytes();
            for (byte, code) in chunk.iter_mut().zip(word) {
                *byte = if code & 0x7f == 0x7f { code ^ 1 } else { code };
            }
        }
    }
}

fn put_scale(block: &mut [u8], at: usize, value: f32) {
    block[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

/// **What a pool holds** (T2's classes; T1 and T6 read [`Corpus::Random`]). The adversarial ones
/// drive the accumulator towards the subnormal range and the running maximum both ways, which is
/// what an exact rescale skip has to survive bit for bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Corpus {
    /// Random codes, real-shaped scales.
    Random,
    /// Value scales of 1e-30, 1e-38 (a single-precision subnormal), 2e-9 and 3e-12 beside real
    /// ones: the weights underflow to half-precision subnormals and to zero.
    TinyValueScales,
    /// Value codes all zero but one position a slice.
    OneValue,
    /// Every score small but the first of each key tile, which rises by 90 a tile through a slice:
    /// the running maximum jumps every tile and `alpha` is about `2^-130` (the flushed multiply).
    RisingSpikes,
    /// Scores falling through every slice: `alpha` is exactly one on every key tile after the first
    /// (the skip path).
    Falling,
    /// The same key and value vector at every position, a quarter of their codes E4M3 `-0`: all
    /// scores of a row equal.
    SignedZeroEqual,
    /// T2b: every score a 512-position stretch's own step (`0.45 · (37 k mod 11)` for stretch `k`,
    /// 0 to 4.5) plus a little noise, values random: every slice's maximum (the largest of its
    /// stretches') differs from its neighbours' by a few units, so each slice's fold weight
    /// `exp(m_k - M)` lies in `(e^-5, 1]` and every slice a row reaches moves its answer.
    SliceSteps,
}

impl Corpus {
    const ALL: [Self; 6] = [
        Self::Random,
        Self::TinyValueScales,
        Self::OneValue,
        Self::RisingSpikes,
        Self::Falling,
        Self::SignedZeroEqual,
    ];

    const fn name(self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::TinyValueScales => "tiny-value-scales",
            Self::OneValue => "one-value",
            Self::RisingSpikes => "rising-spikes",
            Self::Falling => "falling",
            Self::SignedZeroEqual => "signed-zero-equal",
            Self::SliceSteps => "slice-steps",
        }
    }

    const fn seed(self) -> u64 {
        match self {
            Self::Random => 0x5eed_0001,
            Self::TinyValueScales => 0x5eed_0002,
            Self::OneValue => 0x5eed_0003,
            Self::RisingSpikes => 0x5eed_0004,
            Self::Falling => 0x5eed_0005,
            Self::SignedZeroEqual => 0x5eed_0006,
            Self::SliceSteps => 0x5eed_000a,
        }
    }

    /// Whether every query element is one, so a score is sixteen times its key's scale (a key of
    /// codes `1.0`: 256 products of one, times the scale, times `1/16`).
    const fn unit_queries(self) -> bool {
        matches!(self, Self::RisingSpikes | Self::Falling | Self::SliceSteps)
    }

    /// The query of `seat` at `position`.
    fn query(self, geometry: Geometry, seat: usize, position: usize) -> Vec<f32> {
        if self.unit_queries() {
            return vec![1.0; geometry.row_floats()];
        }
        let mut stir = Stir(self.seed() ^ ((seat as u64) << 40) ^ ((position as u64) << 1));
        (0..geometry.row_floats())
            .map(|_| stir.unit() * 0.5)
            .collect()
    }

    /// **The key and value block of sixteen positions from `first`** (seat zero's positions).
    fn block(
        self,
        geometry: Geometry,
        first: usize,
        stir: &mut Stir,
        keys: &mut [u8],
        values: &mut [u8],
    ) {
        let codes = 16 * geometry.cache_row();
        let heads = geometry.kv_heads;
        let random_scales = |stir: &mut Stir, block: &mut [u8]| {
            for position in 0..16 {
                for head in 0..heads {
                    put_scale(block, geometry.scale(position, head), stir.scale());
                }
            }
        };
        match self {
            Self::Random => {
                stir.codes(&mut keys[..codes]);
                random_scales(stir, keys);
                stir.codes(&mut values[..codes]);
                random_scales(stir, values);
            }
            Self::TinyValueScales => {
                stir.codes(&mut keys[..codes]);
                random_scales(stir, keys);
                stir.codes(&mut values[..codes]);
                for position in 0..16 {
                    for head in 0..heads {
                        let scale = match (first + position + head) % 5 {
                            0 => 1e-30,
                            1 => 1e-38,
                            2 => 2e-9,
                            3 => 3e-12,
                            _ => stir.scale(),
                        };
                        put_scale(values, geometry.scale(position, head), scale);
                    }
                }
            }
            Self::OneValue => {
                stir.codes(&mut keys[..codes]);
                random_scales(stir, keys);
                values[..codes].fill(0);
                for position in 0..16 {
                    if (first + position) % 512 == 7 {
                        let mut row = vec![0u8; HEAD_DIM];
                        for head in 0..heads {
                            stir.codes(&mut row);
                            for (dimension, code) in row.iter().enumerate() {
                                values[Geometry::value_code(position, head, dimension)] = *code;
                            }
                        }
                    }
                }
                random_scales(stir, values);
            }
            Self::RisingSpikes | Self::Falling => {
                // E4M3 0x38 is 1.0
                keys[..codes].fill(0x38);
                for position in 0..16 {
                    let at = first + position;
                    let score = if self == Self::Falling {
                        60.0 - 59.0 * ((at % 512) as f32 / 512.0)
                    } else if at.is_multiple_of(16) {
                        90.0 * ((at / 16) % 32 + 1) as f32
                    } else {
                        0.03 + 0.03 * stir.unit().abs()
                    };
                    for head in 0..heads {
                        put_scale(keys, geometry.scale(position, head), score / 16.0);
                    }
                }
                stir.codes(&mut values[..codes]);
                random_scales(stir, values);
            }
            Self::SignedZeroEqual => {
                for head in 0..heads {
                    let mut fixed = Stir(self.seed() + head as u64);
                    let mut key = vec![0u8; HEAD_DIM];
                    let mut value = vec![0u8; HEAD_DIM];
                    fixed.codes(&mut key);
                    fixed.codes(&mut value);
                    for dimension in (0..HEAD_DIM).step_by(4) {
                        key[dimension] = 0x80;
                        value[(dimension + 1) % HEAD_DIM] = 0x80;
                    }
                    for position in 0..16 {
                        for dimension in 0..HEAD_DIM {
                            keys[geometry.key_code(position, head, dimension)] = key[dimension];
                            values[Geometry::value_code(position, head, dimension)] =
                                value[dimension];
                        }
                        put_scale(keys, geometry.scale(position, head), 0.01);
                        put_scale(values, geometry.scale(position, head), 0.013);
                    }
                }
            }
            Self::SliceSteps => {
                keys[..codes].fill(0x38);
                for position in 0..16 {
                    let slice = (first + position) >> 9;
                    let step = 0.45 * ((37 * slice) % 11) as f32;
                    let score = step + 0.5 * stir.unit().abs();
                    for head in 0..heads {
                        put_scale(keys, geometry.scale(position, head), score / 16.0);
                    }
                }
                stir.codes(&mut values[..codes]);
                random_scales(stir, values);
            }
        }
    }
}

/// One seat's run of a pass: `rows` consecutive positions from `first`.
#[derive(Clone, Copy, Debug)]
struct SeatRun {
    seat: usize,
    first: usize,
    rows: usize,
}

struct Pool {
    keys: MemoryBuffer,
    values: MemoryBuffer,
}

/// **The card, `layers` distinct pools of one corpus and the pass's buffers**, cut for a pass of
/// [`ROWS_MOST`] rows at `positions` positions.
struct World {
    geometry: Geometry,
    runner: DispatchRunner,
    pools: Vec<Pool>,
    table: MemoryBuffer,
    row_bytes: u64,
    blocks: usize,
    query: MemoryBuffer,
    attended: MemoryBuffer,
    accumulators: MemoryBuffer,
    maxima: MemoryBuffer,
    corpus: Corpus,
}

impl World {
    fn new(geometry: Geometry, positions: usize, layers: usize) -> Self {
        let runner = DispatchRunner::open_unprobed().expect("the card opens");
        let blocks = positions.div_ceil(16) + 1;
        let pool_bytes = (blocks * geometry.block_bytes()) as u64;
        let pools = (0..layers)
            .map(|_| Pool {
                keys: runner.allocate_device(pool_bytes).expect("keys"),
                values: runner.allocate_device(pool_bytes).expect("values"),
            })
            .collect();
        let row_bytes = (blocks * 4) as u64;
        let mut table = runner
            .allocate_device(row_bytes * SEATS as u64)
            .expect("block table");
        let mut entries = Vec::with_capacity(blocks * 4 * SEATS);
        for seat in 0..SEATS {
            let mut order: Vec<u32> = (0..blocks as u32).collect();
            if seat > 0 {
                let mut stir = Stir(0x7ab1e + seat as u64);
                for at in (1..blocks).rev() {
                    let other = (stir.next() % (at as u64 + 1)) as usize;
                    order.swap(at, other);
                }
            }
            entries.extend(order.iter().flat_map(|block| block.to_le_bytes()));
        }
        table.write(0, &entries).expect("table written");
        let sizes = Fp8PartialsBytes::of(ROWS_MOST, 0, geometry.heads(), positions);
        let row_bytes_f32 = (ROWS_MOST * geometry.row_floats() * 4) as u64;
        Self {
            geometry,
            query: runner.allocate_device(row_bytes_f32).expect("query"),
            attended: runner.allocate_device(row_bytes_f32).expect("attended"),
            accumulators: runner.allocate_device(sizes.accumulators).expect("sums"),
            maxima: runner.allocate_device(sizes.maxima).expect("maxima"),
            runner,
            pools,
            table,
            row_bytes,
            blocks,
            corpus: Corpus::Random,
        }
    }

    /// Writes `corpus` into every pool (the same bytes in each).
    fn fill(&mut self, corpus: Corpus) {
        let bytes = self.geometry.block_bytes();
        let mut stir = Stir(corpus.seed());
        let mut keys = vec![0u8; FILL_BATCH * bytes];
        let mut values = vec![0u8; FILL_BATCH * bytes];
        let mut block = 0;
        while block < self.blocks {
            let count = FILL_BATCH.min(self.blocks - block);
            for index in 0..count {
                let range = index * bytes..(index + 1) * bytes;
                corpus.block(
                    self.geometry,
                    (block + index) * 16,
                    &mut stir,
                    &mut keys[range.clone()],
                    &mut values[range],
                );
            }
            for pool in &mut self.pools {
                pool.keys
                    .write(block * bytes, &keys[..count * bytes])
                    .expect("key blocks");
                pool.values
                    .write(block * bytes, &values[..count * bytes])
                    .expect("value blocks");
            }
            block += count;
        }
        self.corpus = corpus;
    }

    /// The pass's runs as the prototype attends them, rows packed in run order.
    fn runs(&self, runs: &[SeatRun]) -> Vec<Fp8Run> {
        let mut first_row = 0;
        runs.iter()
            .map(|run| {
                let attended = Fp8Run {
                    first_row,
                    rows: run.rows,
                    first_position: run.first,
                    block_row: RowVa::flat(self.table.va() + run.seat as u64 * self.row_bytes),
                };
                first_row += run.rows;
                attended
            })
            .collect()
    }

    /// Writes the pass's queries: row `r` of a run is its seat's query at its position.
    fn write_queries(&mut self, runs: &[SeatRun]) -> usize {
        let mut bytes = Vec::new();
        for run in runs {
            for row in 0..run.rows {
                let query = self.corpus.query(self.geometry, run.seat, run.first + row);
                bytes.extend(query.iter().flat_map(|value| value.to_le_bytes()));
            }
        }
        let rows = bytes.len() / (self.geometry.row_floats() * 4);
        assert!(rows <= ROWS_MOST, "a pass of {rows} rows");
        self.query.write(0, &bytes).expect("queries written");
        rows
    }

    /// The attention and fold dispatches of `pool` for the pass.
    fn plan_of(&self, pool: &Pool, runs: &[Fp8Run], rows: usize) -> Vec<Dispatch> {
        fp8_dispatches(
            runs,
            Fp8Partials {
                accumulators: self.accumulators.va(),
                maxima: self.maxima.va(),
                slicing: Fp8Slicing::Rows,
            },
            self.query.va(),
            self.attended.va(),
            pool.keys.va(),
            pool.values.va(),
            self.geometry.heads(),
            self.geometry.kv_heads,
            self.geometry.cache_row(),
            rows,
        )
    }

    /// [`Self::plan_of`] with lever B's workgroups of at most `most` waves.
    fn plan_with(&self, pool: &Pool, runs: &[Fp8Run], rows: usize, most: usize) -> Vec<Dispatch> {
        fp8_dispatches_at(
            runs,
            Fp8Partials {
                accumulators: self.accumulators.va(),
                maxima: self.maxima.va(),
                slicing: Fp8Slicing::Rows,
            },
            [
                self.query.va(),
                self.attended.va(),
                pool.keys.va(),
                pool.values.va(),
            ],
            self.geometry.heads(),
            self.geometry.kv_heads,
            self.geometry.cache_row(),
            rows,
            most,
        )
    }

    /// **The attended rows of a pass of `runs`** over the first pool, one submission.
    fn attend(&mut self, runs: &[SeatRun]) -> Vec<Vec<f32>> {
        let rows = self.write_queries(runs);
        let plan = self.plan_of(&self.pools[0], &self.runs(runs), rows);
        self.runner.submit(&plan).expect("the plan runs");
        let width = self.geometry.row_floats();
        self.attended
            .read_f32(0, rows * width)
            .expect("attended read")
            .chunks(width)
            .map(<[f32]>::to_vec)
            .collect()
    }

    /// **Visits the pass's reached partials**, after [`Self::attend`]: for every row, head and slice
    /// the row reaches (the slices its own length is cut into, [`fp8_row_slices`]), in that order, its
    /// maximum and total (single precision), and its half-precision record wherever the pass's
    /// reached records are at most [`ACCUMULATOR_DIGEST_ALL_BYTES`], else the records of each
    /// row's first and last two slices (where its walk starts and where its tiles end masked).
    /// Every value must be finite.
    fn visit_partials(
        &self,
        runs: &[SeatRun],
        mut each: impl FnMut(usize, usize, usize, &[u8], Option<&[u8]>),
    ) {
        let heads = self.geometry.heads();
        let rows: usize = runs.iter().map(|run| run.rows).sum();
        let per_slice = rows * heads;
        let positions: Vec<usize> = runs
            .iter()
            .flat_map(|run| (0..run.rows).map(move |row| run.first + row))
            .collect();
        let kv_heads = self.geometry.kv_heads;
        let reached = |position: usize| fp8_row_slices(position + 1, kv_heads);
        let slices = positions.iter().map(|p| reached(*p)).max().unwrap_or(1);
        let accumulator_bytes: usize = positions
            .iter()
            .map(|p| reached(*p) * heads * FP8_ACCUMULATOR_BYTES)
            .sum();
        let all = accumulator_bytes <= ACCUMULATOR_DIGEST_ALL_BYTES;
        let mut maxima = vec![0u8; slices * per_slice * FP8_MAXIMUM_BYTES];
        self.maxima.read(0, &mut maxima).expect("maxima read");
        let wanted = |slice: usize, reach: usize| all || slice == 0 || slice + 2 >= reach;
        let mut accumulators: HashMap<usize, Vec<u8>> = HashMap::new();
        for position in &positions {
            let reach = reached(*position);
            for slice in (0..reach).filter(|slice| wanted(*slice, reach)) {
                accumulators.entry(slice).or_insert_with(|| {
                    let mut bytes = vec![0u8; per_slice * FP8_ACCUMULATOR_BYTES];
                    self.accumulators
                        .read(slice * per_slice * FP8_ACCUMULATOR_BYTES, &mut bytes)
                        .expect("accumulators read");
                    bytes
                });
            }
        }
        for (row, position) in positions.iter().enumerate() {
            let reach = reached(*position);
            for head in 0..heads {
                for slice in 0..reach {
                    let unit = slice * per_slice + row * heads + head;
                    let pair = &maxima[unit * 8..unit * 8 + 8];
                    for word in pair.as_chunks::<4>().0 {
                        let value = f32::from_le_bytes(*word);
                        assert!(
                            value.is_finite(),
                            "row {row} head {head} slice {slice}: a maximum or total is {value}"
                        );
                    }
                    let sums = wanted(slice, reach).then(|| {
                        let at = (row * heads + head) * FP8_ACCUMULATOR_BYTES;
                        let sums = &accumulators[&slice][at..at + FP8_ACCUMULATOR_BYTES];
                        assert!(
                            sums.as_chunks::<2>()
                                .0
                                .iter()
                                .all(|half| u16::from_le_bytes(*half) & 0x7c00 != 0x7c00),
                            "row {row} head {head} slice {slice}: a record element is not finite"
                        );
                        sums
                    });
                    each(row, head, slice, pair, sums);
                }
            }
        }
    }

    /// **The pass's partials into `hash`** ([`Self::visit_partials`]'s order: a partial's maximum
    /// and total, then its accumulator where it is visited).
    fn hash_partials(&self, runs: &[SeatRun], hash: &mut u64) {
        self.visit_partials(runs, |_, _, _, pair, sums| {
            fnv(hash, pair);
            if let Some(sums) = sums {
                fnv(hash, sums);
            }
        });
    }
}

fn fnv(hash: &mut u64, bytes: &[u8]) {
    for &byte in bytes {
        *hash = (*hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
    }
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

fn differing(a: &[f32], b: &[f32]) -> usize {
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

// ---- T1: every verify row is its single step's row --------------------------------------------

/// Run lengths of T1: every workgroup shape a run of 1..64 rows is cut into (16 queries a tile, six
/// a row): one-wave runs of one and two tiles (1 to 5 rows), and lever B's `groups x waves` of
/// three and four waves (`fp8_shared_shape`): 1 x 3 (8 rows), 1 x 4 (9), 2 x 3 with a padding wave
/// (11-13), 2 x 3 (16), 2 x 4 with a padding wave (18), 2 x 4 (21), 3 x 3 (24), 3 x 4 with a padding
/// wave (27), 3 x 4 (32), 4 x 4 with three padding waves (33) and 6 x 4 (64).
const VERIFY_ROWS: [usize; 21] = [
    1, 2, 3, 4, 5, 8, 9, 11, 12, 13, 14, 16, 18, 21, 24, 27, 32, 33, 40, 48, 64,
];
/// First positions of T1: runs straddling the 16-position key tiles, the 512-position slices and
/// the lengths where the split rule doubles a row's slice (65,536 and 131,072 on one card's four key
/// heads, 131,072 on the pair's two), up to the longest window a pair serves.
const VERIFY_FIRSTS: [usize; 20] = [
    0, 1, 14, 15, 16, 17, 497, 505, 510, 511, 512, 513, 1_023, 4_090, 32_760, 65_530, 131_040,
    131_070, 153_600, 204_790,
];
/// Verify passes of several seats' runs (seat, rows, first position), at most 64 rows each. The last
/// three are a round of eight seats at long rows, around the pair's doubling at 131,072: eight runs
/// of eight rows in one pass, and eight runs of sixteen (a DSpine round) cut into two passes of four,
/// as a served verify wider than one call is cut.
const VERIFY_PASSES: [&[(usize, usize, usize)]; 8] = [
    &[(1, 8, 153_600), (2, 8, 511)],
    &[(0, 3, 15), (1, 13, 204_790), (2, 8, 65_530)],
    &[(2, 32, 497), (0, 16, 1_023), (1, 16, 4_090)],
    &[(1, 33, 510), (2, 31, 16)],
    &[(0, 16, 131_060), (1, 32, 32_750), (2, 16, 65_528)],
    &[
        (0, 8, 131_068),
        (1, 8, 131_060),
        (2, 8, 153_600),
        (3, 8, 65_530),
        (4, 8, 131_072),
        (5, 8, 204_790),
        (6, 8, 131_000),
        (7, 8, 98_300),
    ],
    &[
        (0, 16, 131_060),
        (1, 16, 131_064),
        (2, 16, 153_600),
        (3, 16, 65_528),
    ],
    &[
        (4, 16, 131_070),
        (5, 16, 204_784),
        (6, 16, 131_050),
        (7, 16, 120_000),
    ],
];

/// The single step of `seat` at `position`: a pass of one run of one row, as the engine submits it.
fn single<'a>(
    world: &mut World,
    singles: &'a mut HashMap<(usize, usize), Vec<f32>>,
    seat: usize,
    position: usize,
) -> &'a [f32] {
    singles.entry((seat, position)).or_insert_with(|| {
        world
            .attend(&[SeatRun {
                seat,
                first: position,
                rows: 1,
            }])
            .remove(0)
    })
}

/// Holds each row of a verify pass's answer to its single step.
fn check_pass(
    world: &mut World,
    singles: &mut HashMap<(usize, usize), Vec<f32>>,
    runs: &[SeatRun],
    label: &str,
) {
    let answer = world.attend(runs);
    let mut row = 0;
    for run in runs {
        for offset in 0..run.rows {
            let position = run.first + offset;
            let got = &answer[row];
            let alone = single(world, singles, run.seat, position);
            let count = differing(got, alone);
            assert_eq!(
                count,
                0,
                "{label}: seat {} position {position} (row {row} of the pass) differs from its single step in {count} of {} elements",
                run.seat,
                got.len()
            );
            assert!(
                got.iter().all(|value| value.is_finite()),
                "{label}: seat {} position {position} is not finite",
                run.seat
            );
            let nonzero = got.iter().filter(|value| **value != 0.0).count();
            assert!(
                nonzero * 2 > got.len(),
                "{label}: seat {} position {position} is mostly zero",
                run.seat
            );
            row += 1;
        }
    }
}

/// **T1: every verify row of a run of 1..64 rows answers its single step's row byte for byte**, at
/// first positions straddling the key tiles and the slices up to 204,790, on the pair's geometry
/// and on one card's; then the same rows inside verify passes of two to eight seats' runs, in
/// forward, reversed and rotated order (several dispatch pairs, one pass). The one-path rule's
/// permanent equality test for the FP8 attention: a launch shape chosen by a run's rows (lever B's
/// `G x S`) is admitted only while this passes.
///
/// Needs: one free card, 0.6 GB of device memory on the pair's geometry and 1.1 GB on one card's,
/// and under 2,000 submissions a geometry (each single step is submitted once and kept).
///
/// **Mutation.** Give a run's tiles the walk of the run's last row for every row, store a partial
/// for a row the slice does not reach, or read a key tile's image at the wrong stride: some row
/// differs from its single step.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn fp8_verify_rows_answer_their_single_steps_bit_for_bit() {
    for geometry in [Geometry::PAIR, Geometry::CARD] {
        let mut world = World::new(geometry, POSITIONS_MOST, 1);
        world.fill(Corpus::Random);
        let mut singles = HashMap::new();
        let mut checked = 0;
        for first in VERIFY_FIRSTS {
            for rows in VERIFY_ROWS {
                let label = format!("kv{} run of {rows} from {first}", geometry.kv_heads);
                check_pass(
                    &mut world,
                    &mut singles,
                    &[SeatRun {
                        seat: 1,
                        first,
                        rows,
                    }],
                    &label,
                );
                checked += rows;
                println!(
                    "fp8-verify kv={} first={first} rows={rows} differing=0",
                    geometry.kv_heads
                );
            }
        }
        for (index, pass) in VERIFY_PASSES.iter().enumerate() {
            let forward: Vec<SeatRun> = pass
                .iter()
                .map(|&(seat, rows, first)| SeatRun { seat, first, rows })
                .collect();
            let mut reversed = forward.clone();
            reversed.reverse();
            let mut rotated = forward.clone();
            rotated.rotate_left(1);
            for (order, runs) in [
                ("forward", forward),
                ("reversed", reversed),
                ("rotated", rotated),
            ] {
                let label = format!("kv{} pass {index} {order}", geometry.kv_heads);
                check_pass(&mut world, &mut singles, &runs, &label);
                checked += runs.iter().map(|run| run.rows).sum::<usize>();
                println!(
                    "fp8-verify kv={} pass={index} order={order} runs={} differing=0",
                    geometry.kv_heads,
                    runs.len()
                );
            }
        }
        println!(
            "fp8-verify kv={} rows_checked={checked} single_steps={}",
            geometry.kv_heads,
            singles.len()
        );
    }
}

// ---- T2: the kernel's frozen output digests ---------------------------------------------------

/// Run lengths of T2.
const DIGEST_ROWS: [usize; 5] = [1, 3, 8, 32, 64];
/// First positions of T2.
const DIGEST_POSITIONS: [usize; 5] = [513, 4_100, 65_536, 153_600, 204_800];
/// A pass whose reached accumulators are at most this many bytes has every one of them hashed;
/// a larger one each row's first and last two slices (reading the whole of a 64-row pass at
/// 204,800 positions over the BAR would take minutes a case).
const ACCUMULATOR_DIGEST_ALL_BYTES: usize = 32 << 20;

/// **The frozen digests of `AttentionFp8` and its fold** (FNV-1a 64 of a case's attended rows,
/// then of its reached partials, [`World::hash_partials`]), by `kv<key heads>/<corpus>/r<rows>/p<first
/// position>`: 300 cases. The table frozen in window a32-attn1 (2026-11-07) held every lever B and
/// fold step to the kernel before them; the owner-approved half-precision record and split rule
/// (levers H and G, ADR-0050 amendment of 2026-11-08) moved every row's bits, and this table was
/// captured again by [`fp8_attention_prints_its_digests`] on the R9700 from that kernel (window
/// a32-gh1, binary of 4707bf2dd). The rule's bound then rose from 256 to 512 waves (one row was
/// starved at 150), which moved the 180 cases with a row past the 256-wave rule's first doubling
/// and left the other 120 as frozen (window a32-gh2: none moved); the table is the capture of
/// window a32-gh2, binary of 87261638e (every row finite, every digest distinct).
/// The AMD counterpart of NVIDIA's `paged_flash_split::tests::EXPECTED_DIGESTS`. **Once captured,
/// no change to the kernel may move one** but an owner-approved numerics change, which re-captures
/// it with its own amendment; a table is never re-captured to make a speed step pass.
const EXPECTED_DIGESTS: &[(&str, u64)] = &[
    ("kv2/random/r1/p513", 0xdb1c674c20ef9603),
    ("kv2/random/r1/p4100", 0x692bb21ce98700c1),
    ("kv2/random/r1/p65536", 0xc2b7b83b62fff6e8),
    ("kv2/random/r1/p153600", 0xd937dce0709a6cc6),
    ("kv2/random/r1/p204800", 0x55896c35cd191807),
    ("kv2/random/r3/p513", 0x0fdca0587622f848),
    ("kv2/random/r3/p4100", 0x9144a30ab6c8ad06),
    ("kv2/random/r3/p65536", 0xdfe66c5516db7d33),
    ("kv2/random/r3/p153600", 0xe129352a3c088cad),
    ("kv2/random/r3/p204800", 0x0a681e1ce636206b),
    ("kv2/random/r8/p513", 0x2c1d768733f8068d),
    ("kv2/random/r8/p4100", 0xd8253ec7c901e567),
    ("kv2/random/r8/p65536", 0x50de3c0d28ee34f3),
    ("kv2/random/r8/p153600", 0x92d88174f4eb3643),
    ("kv2/random/r8/p204800", 0xf5695a125cf6f58d),
    ("kv2/random/r32/p513", 0xc877a7277fe60441),
    ("kv2/random/r32/p4100", 0x708b987f660a496b),
    ("kv2/random/r32/p65536", 0xc701a12150e39d3a),
    ("kv2/random/r32/p153600", 0x0f525bf5d55286ce),
    ("kv2/random/r32/p204800", 0xfc34738727f1d265),
    ("kv2/random/r64/p513", 0x2ba8c4d79d38bf9f),
    ("kv2/random/r64/p4100", 0x8bc995d62beabec6),
    ("kv2/random/r64/p65536", 0xf86b362634351ea4),
    ("kv2/random/r64/p153600", 0xc8def83868994c5a),
    ("kv2/random/r64/p204800", 0x5bc36e33a01ec0fd),
    ("kv2/tiny-value-scales/r1/p513", 0xd97db8bb10e02cc6),
    ("kv2/tiny-value-scales/r1/p4100", 0x2d4ac7c4e29d2711),
    ("kv2/tiny-value-scales/r1/p65536", 0x4397b17cf2fb030e),
    ("kv2/tiny-value-scales/r1/p153600", 0xe9d1b8d46346b06e),
    ("kv2/tiny-value-scales/r1/p204800", 0x1a5e42d080b100c9),
    ("kv2/tiny-value-scales/r3/p513", 0xfafe925b6c3defe8),
    ("kv2/tiny-value-scales/r3/p4100", 0xd931a2ba2a57e9fa),
    ("kv2/tiny-value-scales/r3/p65536", 0x75c993eb51b0dc07),
    ("kv2/tiny-value-scales/r3/p153600", 0x8b65301cad092e3e),
    ("kv2/tiny-value-scales/r3/p204800", 0x77efb6f0a452a489),
    ("kv2/tiny-value-scales/r8/p513", 0x1dc90308bc816aa2),
    ("kv2/tiny-value-scales/r8/p4100", 0xa3e1ffe5f0f77879),
    ("kv2/tiny-value-scales/r8/p65536", 0xafe6c5055f7de595),
    ("kv2/tiny-value-scales/r8/p153600", 0x26af5c18bac35c51),
    ("kv2/tiny-value-scales/r8/p204800", 0x102c2bf0559c06f1),
    ("kv2/tiny-value-scales/r32/p513", 0x836dd6e3ccd6b87f),
    ("kv2/tiny-value-scales/r32/p4100", 0x706013bfe7213667),
    ("kv2/tiny-value-scales/r32/p65536", 0x0ddaaa3d0a10e401),
    ("kv2/tiny-value-scales/r32/p153600", 0xb0626be38f881da4),
    ("kv2/tiny-value-scales/r32/p204800", 0x47aacbb77f45758b),
    ("kv2/tiny-value-scales/r64/p513", 0x5f291134902e0bb5),
    ("kv2/tiny-value-scales/r64/p4100", 0x341e9bd0fab61fba),
    ("kv2/tiny-value-scales/r64/p65536", 0xc42639978fe3fab6),
    ("kv2/tiny-value-scales/r64/p153600", 0x2f121a6afcce06c7),
    ("kv2/tiny-value-scales/r64/p204800", 0x9592ad2ea27c1445),
    ("kv2/one-value/r1/p513", 0x4a74983198517ae9),
    ("kv2/one-value/r1/p4100", 0x6e416107d0fd2388),
    ("kv2/one-value/r1/p65536", 0x6031c0861b06c9a8),
    ("kv2/one-value/r1/p153600", 0x17a5b5fb1e364ca1),
    ("kv2/one-value/r1/p204800", 0x3c9c22ee7cb79483),
    ("kv2/one-value/r3/p513", 0xa356994d3d48545e),
    ("kv2/one-value/r3/p4100", 0x22b750b9ee4f3ac7),
    ("kv2/one-value/r3/p65536", 0x71d584a2cef0559d),
    ("kv2/one-value/r3/p153600", 0x6f396ebfbec7a6c1),
    ("kv2/one-value/r3/p204800", 0x4b3d028f0ec7c795),
    ("kv2/one-value/r8/p513", 0x6a0845e580f86bd2),
    ("kv2/one-value/r8/p4100", 0x2161ccb741f8de1d),
    ("kv2/one-value/r8/p65536", 0xd80dae78df9a1c8c),
    ("kv2/one-value/r8/p153600", 0x23396c8d5bae334a),
    ("kv2/one-value/r8/p204800", 0x0536ba483c698802),
    ("kv2/one-value/r32/p513", 0x3815cb5de5ebfde1),
    ("kv2/one-value/r32/p4100", 0x7bac3bd8c2746795),
    ("kv2/one-value/r32/p65536", 0x5878705b20afd037),
    ("kv2/one-value/r32/p153600", 0x11b0883e7001bb42),
    ("kv2/one-value/r32/p204800", 0x10dac9ef2d16eb01),
    ("kv2/one-value/r64/p513", 0x5b891f9981dca336),
    ("kv2/one-value/r64/p4100", 0x9d350fd089be14dc),
    ("kv2/one-value/r64/p65536", 0x774e732abcdff92f),
    ("kv2/one-value/r64/p153600", 0x8df8caa02ebfb5cd),
    ("kv2/one-value/r64/p204800", 0x9fe481d27a733c0f),
    ("kv2/rising-spikes/r1/p513", 0x11907b88cf1561cd),
    ("kv2/rising-spikes/r1/p4100", 0xa0a20c7e345ed6f1),
    ("kv2/rising-spikes/r1/p65536", 0xaa098532fb4d6549),
    ("kv2/rising-spikes/r1/p153600", 0xbfd56498b76b0f9d),
    ("kv2/rising-spikes/r1/p204800", 0xf7b2d2ebf919ca15),
    ("kv2/rising-spikes/r3/p513", 0x0ae5aa58eb5f89dd),
    ("kv2/rising-spikes/r3/p4100", 0xf428aac34180b629),
    ("kv2/rising-spikes/r3/p65536", 0xf4403bd587dbe221),
    ("kv2/rising-spikes/r3/p153600", 0x3f2d8905019a770d),
    ("kv2/rising-spikes/r3/p204800", 0xc0df08e8baf53275),
    ("kv2/rising-spikes/r8/p513", 0x441b800acbb3b765),
    ("kv2/rising-spikes/r8/p4100", 0xe2aeed2964c50185),
    ("kv2/rising-spikes/r8/p65536", 0x220aea6bad6e7385),
    ("kv2/rising-spikes/r8/p153600", 0x473fa536edfaa0e5),
    ("kv2/rising-spikes/r8/p204800", 0xbc7f134a9a3fb025),
    ("kv2/rising-spikes/r32/p513", 0x5e2751feeb5d1ced),
    ("kv2/rising-spikes/r32/p4100", 0x59e2ed3d28dc4825),
    ("kv2/rising-spikes/r32/p65536", 0x727eb5751c678625),
    ("kv2/rising-spikes/r32/p153600", 0xa18d2ed3cd5bd6a5),
    ("kv2/rising-spikes/r32/p204800", 0x0dcefa5af5bc5865),
    ("kv2/rising-spikes/r64/p513", 0x9db5fce4cb1661b1),
    ("kv2/rising-spikes/r64/p4100", 0x68c49c5fbb8a5425),
    ("kv2/rising-spikes/r64/p65536", 0x1c568e3b5434a6a5),
    ("kv2/rising-spikes/r64/p153600", 0x44dc244666282a25),
    ("kv2/rising-spikes/r64/p204800", 0xe079afd906bb30a5),
    ("kv2/falling/r1/p513", 0x2a09c858bcda2ce1),
    ("kv2/falling/r1/p4100", 0xc902f5e3e016ed91),
    ("kv2/falling/r1/p65536", 0x9f865c65dff952b1),
    ("kv2/falling/r1/p153600", 0x36dc1ccae9776c51),
    ("kv2/falling/r1/p204800", 0x4e75256af927f1d9),
    ("kv2/falling/r3/p513", 0xe0540fd7a0cbc1f9),
    ("kv2/falling/r3/p4100", 0xb6e743baf5088a71),
    ("kv2/falling/r3/p65536", 0xc9fc4f05c02e89b5),
    ("kv2/falling/r3/p153600", 0x4beac7abd097b1dd),
    ("kv2/falling/r3/p204800", 0x7a0723c6fa153035),
    ("kv2/falling/r8/p513", 0xfe44bca8a03c6ce9),
    ("kv2/falling/r8/p4100", 0x685d4a092cf38d39),
    ("kv2/falling/r8/p65536", 0x0d88fbc4857e35b9),
    ("kv2/falling/r8/p153600", 0x4ca85a90df45a12d),
    ("kv2/falling/r8/p204800", 0xe4923193bc897d55),
    ("kv2/falling/r32/p513", 0xca1531014b6f30a1),
    ("kv2/falling/r32/p4100", 0xa7920dba6a584d01),
    ("kv2/falling/r32/p65536", 0x57884d634af182a9),
    ("kv2/falling/r32/p153600", 0x7eaf7d90f74c733d),
    ("kv2/falling/r32/p204800", 0xe1ebba6ef71b0721),
    ("kv2/falling/r64/p513", 0x2217c354720402a1),
    ("kv2/falling/r64/p4100", 0xec0e299e19148841),
    ("kv2/falling/r64/p65536", 0x6143b2fefe760965),
    ("kv2/falling/r64/p153600", 0xb3d84aaf48e0f4a9),
    ("kv2/falling/r64/p204800", 0xdef32a129603afc9),
    ("kv2/signed-zero-equal/r1/p513", 0x18543ecaf5723cf9),
    ("kv2/signed-zero-equal/r1/p4100", 0x3ec91821a3b94716),
    ("kv2/signed-zero-equal/r1/p65536", 0x141b8e08b4b6f5be),
    ("kv2/signed-zero-equal/r1/p153600", 0xf6493f6ecabe1cfc),
    ("kv2/signed-zero-equal/r1/p204800", 0x3bc089d9c138b5a0),
    ("kv2/signed-zero-equal/r3/p513", 0x89e48dbc703c8a71),
    ("kv2/signed-zero-equal/r3/p4100", 0xd15b9f46aaa131f0),
    ("kv2/signed-zero-equal/r3/p65536", 0x9ee3e4245b571183),
    ("kv2/signed-zero-equal/r3/p153600", 0x6779631722a719c1),
    ("kv2/signed-zero-equal/r3/p204800", 0x2548887297e5450a),
    ("kv2/signed-zero-equal/r8/p513", 0xae22258ac6b710f9),
    ("kv2/signed-zero-equal/r8/p4100", 0x202059906e2fb0e6),
    ("kv2/signed-zero-equal/r8/p65536", 0xc0a54efabe89e1ed),
    ("kv2/signed-zero-equal/r8/p153600", 0x099156298f8d92af),
    ("kv2/signed-zero-equal/r8/p204800", 0xea8f94d45c3caaa0),
    ("kv2/signed-zero-equal/r32/p513", 0xa8a82e27bc98b62d),
    ("kv2/signed-zero-equal/r32/p4100", 0xea444be98d8d7241),
    ("kv2/signed-zero-equal/r32/p65536", 0x7116fe03727e3e73),
    ("kv2/signed-zero-equal/r32/p153600", 0x1ff0095193fb9e4b),
    ("kv2/signed-zero-equal/r32/p204800", 0xe69a694bd91481ae),
    ("kv2/signed-zero-equal/r64/p513", 0x06dea3779eb20afd),
    ("kv2/signed-zero-equal/r64/p4100", 0x495d93fe5afb1e22),
    ("kv2/signed-zero-equal/r64/p65536", 0x980a438cdb75cc1d),
    ("kv2/signed-zero-equal/r64/p153600", 0xd445470da3d21515),
    ("kv2/signed-zero-equal/r64/p204800", 0xe6e0dc8d4952f556),
    ("kv4/random/r1/p513", 0xb1a133f2968a3984),
    ("kv4/random/r1/p4100", 0x9c98f228f14e70b4),
    ("kv4/random/r1/p65536", 0xb614cd2ae84d1f76),
    ("kv4/random/r1/p153600", 0x47d5629983fedcad),
    ("kv4/random/r1/p204800", 0x293babc09fa6cfa1),
    ("kv4/random/r3/p513", 0xc5b80c5a40c86e24),
    ("kv4/random/r3/p4100", 0x83fe4806478c0671),
    ("kv4/random/r3/p65536", 0xad36895830468c02),
    ("kv4/random/r3/p153600", 0x8ff54786193df071),
    ("kv4/random/r3/p204800", 0xfd4731d86f58904a),
    ("kv4/random/r8/p513", 0x5e0d601b93769965),
    ("kv4/random/r8/p4100", 0x2b162e77ae3555c9),
    ("kv4/random/r8/p65536", 0x29d7061ee62f0781),
    ("kv4/random/r8/p153600", 0x361d0b9075fd4c25),
    ("kv4/random/r8/p204800", 0x9561863920dd8569),
    ("kv4/random/r32/p513", 0x10c9fc820a81cd41),
    ("kv4/random/r32/p4100", 0xa8808c883bac822a),
    ("kv4/random/r32/p65536", 0xc422ece5e4586c17),
    ("kv4/random/r32/p153600", 0x5f6488be3c032d9e),
    ("kv4/random/r32/p204800", 0xaa24d87a501e7c3d),
    ("kv4/random/r64/p513", 0xc74c8b7e49904cd8),
    ("kv4/random/r64/p4100", 0x086e8359cef0a258),
    ("kv4/random/r64/p65536", 0xaf3c49b30f259843),
    ("kv4/random/r64/p153600", 0x211c51ec9f00bb12),
    ("kv4/random/r64/p204800", 0x77f7b846ba1f1b2a),
    ("kv4/tiny-value-scales/r1/p513", 0x134b30b882d7b172),
    ("kv4/tiny-value-scales/r1/p4100", 0x434304bcf942cc75),
    ("kv4/tiny-value-scales/r1/p65536", 0x4c578cbc1cf832af),
    ("kv4/tiny-value-scales/r1/p153600", 0x3d6b24977a7a9fdc),
    ("kv4/tiny-value-scales/r1/p204800", 0x93c33120bee9e6ad),
    ("kv4/tiny-value-scales/r3/p513", 0x1d7d0e1121a13b6d),
    ("kv4/tiny-value-scales/r3/p4100", 0x5a8d2d156a85f68c),
    ("kv4/tiny-value-scales/r3/p65536", 0xd6d5bb4e8f6ff467),
    ("kv4/tiny-value-scales/r3/p153600", 0xc65256839833cf9c),
    ("kv4/tiny-value-scales/r3/p204800", 0xde09951a1f4abe41),
    ("kv4/tiny-value-scales/r8/p513", 0x3d006e382986ca15),
    ("kv4/tiny-value-scales/r8/p4100", 0xece77e55548f7d78),
    ("kv4/tiny-value-scales/r8/p65536", 0x51e5e34fdae1cfe1),
    ("kv4/tiny-value-scales/r8/p153600", 0xef22cb54d36cff68),
    ("kv4/tiny-value-scales/r8/p204800", 0x5df613aaa3fce09e),
    ("kv4/tiny-value-scales/r32/p513", 0x82aac6c2ae3d2837),
    ("kv4/tiny-value-scales/r32/p4100", 0x6aaaa6c41031c5ab),
    ("kv4/tiny-value-scales/r32/p65536", 0x4183a5742435a33a),
    ("kv4/tiny-value-scales/r32/p153600", 0x9e48d7afb6962580),
    ("kv4/tiny-value-scales/r32/p204800", 0xf63908340608bba2),
    ("kv4/tiny-value-scales/r64/p513", 0x49cb8ba920aec40b),
    ("kv4/tiny-value-scales/r64/p4100", 0x04aa6f7ecacf38e5),
    ("kv4/tiny-value-scales/r64/p65536", 0xb9943ddc081d0e21),
    ("kv4/tiny-value-scales/r64/p153600", 0x2fb96f5e0cdd0cef),
    ("kv4/tiny-value-scales/r64/p204800", 0xca0fc4d2681b7c3f),
    ("kv4/one-value/r1/p513", 0xe524d64a67a10c86),
    ("kv4/one-value/r1/p4100", 0x5b0fc2fa09858e44),
    ("kv4/one-value/r1/p65536", 0x6ab7ff61b758f7dd),
    ("kv4/one-value/r1/p153600", 0x54d09deb53cc03b4),
    ("kv4/one-value/r1/p204800", 0xf059c725b249318c),
    ("kv4/one-value/r3/p513", 0x55dbf8cb09a466ca),
    ("kv4/one-value/r3/p4100", 0x656c1ad482b1da2c),
    ("kv4/one-value/r3/p65536", 0x76dfee6c516f9ab4),
    ("kv4/one-value/r3/p153600", 0x4f13d4c0c1d02bff),
    ("kv4/one-value/r3/p204800", 0xf22a24e04b570a43),
    ("kv4/one-value/r8/p513", 0x80675d69a1ef64cb),
    ("kv4/one-value/r8/p4100", 0xfb9722a210370f64),
    ("kv4/one-value/r8/p65536", 0x241f5ee575953588),
    ("kv4/one-value/r8/p153600", 0x8f26c1ecc9698968),
    ("kv4/one-value/r8/p204800", 0x163d9be52e60f338),
    ("kv4/one-value/r32/p513", 0xa2df5fbad6a92bc0),
    ("kv4/one-value/r32/p4100", 0x2d733f7e73de1740),
    ("kv4/one-value/r32/p65536", 0x0ec8037f3433abe0),
    ("kv4/one-value/r32/p153600", 0xf72fb94221164093),
    ("kv4/one-value/r32/p204800", 0x4931236e845da32b),
    ("kv4/one-value/r64/p513", 0x56c61b860ddf1336),
    ("kv4/one-value/r64/p4100", 0xbd3c4983ba6bcfef),
    ("kv4/one-value/r64/p65536", 0x79fc5888943a0e50),
    ("kv4/one-value/r64/p153600", 0xce407c3155a74100),
    ("kv4/one-value/r64/p204800", 0xaa8c5190e5a5676d),
    ("kv4/rising-spikes/r1/p513", 0x95877baf7baa05c5),
    ("kv4/rising-spikes/r1/p4100", 0xbfb04842a1e0d129),
    ("kv4/rising-spikes/r1/p65536", 0x1243efb280fe5eb9),
    ("kv4/rising-spikes/r1/p153600", 0xbf3f48fab14fd01d),
    ("kv4/rising-spikes/r1/p204800", 0x414cc6e5d3f7bf2d),
    ("kv4/rising-spikes/r3/p513", 0xef8cc05beee48345),
    ("kv4/rising-spikes/r3/p4100", 0x7276368c7c7a11a1),
    ("kv4/rising-spikes/r3/p65536", 0x34959130f0386c91),
    ("kv4/rising-spikes/r3/p153600", 0xcbd1c9c5e24953bd),
    ("kv4/rising-spikes/r3/p204800", 0x1e8d1ffec648a68d),
    ("kv4/rising-spikes/r8/p513", 0x7213df88ac799725),
    ("kv4/rising-spikes/r8/p4100", 0xffceef06e4b10705),
    ("kv4/rising-spikes/r8/p65536", 0x410461963e6e7f45),
    ("kv4/rising-spikes/r8/p153600", 0x1f4e9e268edb95a5),
    ("kv4/rising-spikes/r8/p204800", 0x2136621cee1f3ba5),
    ("kv4/rising-spikes/r32/p513", 0x9e1f335e892e6015),
    ("kv4/rising-spikes/r32/p4100", 0xc1dcf0f5158daaf5),
    ("kv4/rising-spikes/r32/p65536", 0xd66f948a15c01965),
    ("kv4/rising-spikes/r32/p153600", 0x88576b019c5848e5),
    ("kv4/rising-spikes/r32/p204800", 0xa412fd0754802925),
    ("kv4/rising-spikes/r64/p513", 0xa53342f123528db1),
    ("kv4/rising-spikes/r64/p4100", 0x27b034f326874525),
    ("kv4/rising-spikes/r64/p65536", 0x751ee889becbfea5),
    ("kv4/rising-spikes/r64/p153600", 0x97501567ede507a5),
    ("kv4/rising-spikes/r64/p204800", 0x3ab635b18efd2165),
    ("kv4/falling/r1/p513", 0xa96dcbb7fa51b09d),
    ("kv4/falling/r1/p4100", 0x08127b03b7b9cf45),
    ("kv4/falling/r1/p65536", 0x41d9c8f315589d39),
    ("kv4/falling/r1/p153600", 0x497fabe3f472f795),
    ("kv4/falling/r1/p204800", 0x7e61268411bbe589),
    ("kv4/falling/r3/p513", 0x793de75863f0ac1d),
    ("kv4/falling/r3/p4100", 0xd332e5a53c8baf05),
    ("kv4/falling/r3/p65536", 0xdc3acf89009a7d35),
    ("kv4/falling/r3/p153600", 0x9aa2f386e7063ba1),
    ("kv4/falling/r3/p204800", 0x4db3459ff1a6110d),
    ("kv4/falling/r8/p513", 0xabf70836351461d9),
    ("kv4/falling/r8/p4100", 0xf2280b7369cba959),
    ("kv4/falling/r8/p65536", 0xdb2f83e52ad4233d),
    ("kv4/falling/r8/p153600", 0xef3911203a726809),
    ("kv4/falling/r8/p204800", 0x57c83fc3ec031f59),
    ("kv4/falling/r32/p513", 0xb0a65f27b051393d),
    ("kv4/falling/r32/p4100", 0xee58cc6f1a12c749),
    ("kv4/falling/r32/p65536", 0xb3d8a4c355489485),
    ("kv4/falling/r32/p153600", 0x5a61227303d13c4d),
    ("kv4/falling/r32/p204800", 0x1d44815d4656d409),
    ("kv4/falling/r64/p513", 0x2797326b01860a9d),
    ("kv4/falling/r64/p4100", 0x4607e94f9ab318a5),
    ("kv4/falling/r64/p65536", 0x17de4fc180ba0371),
    ("kv4/falling/r64/p153600", 0x2a98d7fe2b5f88fd),
    ("kv4/falling/r64/p204800", 0xa0d904563c94c329),
    ("kv4/signed-zero-equal/r1/p513", 0xd88560fe4b78d401),
    ("kv4/signed-zero-equal/r1/p4100", 0xece87de1c8b59126),
    ("kv4/signed-zero-equal/r1/p65536", 0x9d21858cf390777e),
    ("kv4/signed-zero-equal/r1/p153600", 0x11457d4c0ade1ba1),
    ("kv4/signed-zero-equal/r1/p204800", 0xb913e1fb2d567cee),
    ("kv4/signed-zero-equal/r3/p513", 0x64fbc4b54c39c6e9),
    ("kv4/signed-zero-equal/r3/p4100", 0x0f8e388a7006b15d),
    ("kv4/signed-zero-equal/r3/p65536", 0x1e6b46b854eb04cb),
    ("kv4/signed-zero-equal/r3/p153600", 0xa9d4db70a29707b9),
    ("kv4/signed-zero-equal/r3/p204800", 0x25195363887c53df),
    ("kv4/signed-zero-equal/r8/p513", 0xf4939b5edc95a699),
    ("kv4/signed-zero-equal/r8/p4100", 0x89aa7cf3dc08e628),
    ("kv4/signed-zero-equal/r8/p65536", 0x96e1e027a8b26411),
    ("kv4/signed-zero-equal/r8/p153600", 0x17de5ad14fd73d21),
    ("kv4/signed-zero-equal/r8/p204800", 0xdec20d111db1a8a4),
    ("kv4/signed-zero-equal/r32/p513", 0x4b5a5bf1f58a1ca1),
    ("kv4/signed-zero-equal/r32/p4100", 0x30f3b7c1fee1d9e5),
    ("kv4/signed-zero-equal/r32/p65536", 0xfb9426b074cc79c0),
    ("kv4/signed-zero-equal/r32/p153600", 0xf69f25ae7223440d),
    ("kv4/signed-zero-equal/r32/p204800", 0x8c223fd7839603c9),
    ("kv4/signed-zero-equal/r64/p513", 0xf144576bfe9e8d19),
    ("kv4/signed-zero-equal/r64/p4100", 0x2d807e9f313e0ef7),
    ("kv4/signed-zero-equal/r64/p65536", 0xe651288801534527),
    ("kv4/signed-zero-equal/r64/p153600", 0xe82bcf50400d932d),
    ("kv4/signed-zero-equal/r64/p204800", 0xcd65cc04bf1dbad8),
];

/// Every T2 case's name and digest, on both geometries and over every corpus; the digests must be
/// distinct (a table of digests of NaN-derived or empty rows would hold equal ones).
fn digests() -> Vec<(String, u64)> {
    let mut all = Vec::new();
    for geometry in [Geometry::PAIR, Geometry::CARD] {
        let mut world = World::new(geometry, POSITIONS_MOST, 1);
        for corpus in Corpus::ALL {
            world.fill(corpus);
            for rows in DIGEST_ROWS {
                for first in DIGEST_POSITIONS {
                    let runs = [SeatRun {
                        seat: 0,
                        first,
                        rows,
                    }];
                    let name =
                        format!("kv{}/{}/r{rows}/p{first}", geometry.kv_heads, corpus.name());
                    let answer = world.attend(&runs);
                    let mut hash = FNV_OFFSET;
                    for (row, values) in answer.iter().enumerate() {
                        assert!(
                            values.iter().all(|value| value.is_finite()),
                            "{name}: row {row} is not finite"
                        );
                        for value in values {
                            fnv(&mut hash, &value.to_le_bytes());
                        }
                    }
                    world.hash_partials(&runs, &mut hash);
                    all.push((name, hash));
                }
            }
        }
    }
    let mut seen = HashMap::new();
    for (name, hash) in &all {
        if let Some(other) = seen.insert(*hash, name) {
            panic!("{name} and {other} have one digest {hash:#018x}");
        }
    }
    all
}

/// **T2, capture: prints the kernel's digests as the table [`EXPECTED_DIGESTS`] takes**, to fill it
/// once after an owner-approved numerics change and otherwise to show a moved case's new digest
/// beside the frozen one, never to refill the table after a speed step.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn fp8_attention_prints_its_digests() {
    let all = digests();
    println!("const EXPECTED_DIGESTS: &[(&str, u64)] = &[");
    for (name, hash) in &all {
        println!("    (\"{name}\", {hash:#018x}),");
    }
    println!("];");
    println!("fp8-digests cases={}", all.len());
}

/// **T2: `AttentionFp8` and its fold answer their frozen digests**, every case of
/// [`EXPECTED_DIGESTS`] and no case missing from it.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn fp8_attention_answers_its_frozen_digests() {
    assert!(
        !EXPECTED_DIGESTS.is_empty(),
        "digests not captured: run fp8_attention_prints_its_digests on the card and paste its table into EXPECTED_DIGESTS"
    );
    let all = digests();
    let expected: HashMap<&str, u64> = EXPECTED_DIGESTS.iter().copied().collect();
    let mut moved = Vec::new();
    for (name, hash) in &all {
        match expected.get(name.as_str()) {
            Some(frozen) if frozen == hash => {}
            Some(frozen) => moved.push(format!("{name}: {hash:#018x}, frozen {frozen:#018x}")),
            None => moved.push(format!("{name}: {hash:#018x}, not in the table")),
        }
    }
    assert!(moved.is_empty(), "digests moved:\n{}", moved.join("\n"));
    assert_eq!(
        all.len(),
        EXPECTED_DIGESTS.len(),
        "the table and the cases differ in number"
    );
}

// ---- T2b: the fold's frozen digests at every remainder of its loops -------------------------

/// First positions of T2b's rows, by the slices the pair's rule cuts a row there into: 1 to 17
/// slices of 512 (every remainder of a loop of up to sixteen), 120 to 128 and 249 to 256 of 512
/// (every remainder up to the most a row of the pair keeps at 512), 129 to 136 of 1,024 (every
/// remainder past the doubling at 131,072) and 200 of 1,024 (the longest window); a row at
/// `slice · (count - 1) + 100`. On one card's four key heads the same rows are cut by its own rule.
fn fold_firsts() -> Vec<usize> {
    let mut firsts: Vec<usize> = (1..=17)
        .chain(120..=128)
        .chain(249..=256)
        .map(|count| 512 * (count - 1) + 100)
        .collect();
    firsts.extend((129..=136).map(|count| 1_024 * (count - 1) + 100));
    firsts.push(1_024 * 199 + 100);
    firsts
}
/// Runs of T2b whose rows straddle a slice boundary, so one fold dispatch folds two counts, or a
/// length where the rule doubles the slice, so the run is two parts: 511 and 204,798 (slices of 512
/// and 1,024), 65,534 (one card's doubling) and 131,070 (the pair's).
const FOLD_STRADDLES: [usize; 4] = [511, 65_534, 131_070, 204_798];
/// The corpora T2b folds over: real-shaped slices, slices whose maxima step by a few units (so each
/// slice's weight `exp(m_k - M)` differs and none is negligible), and one whose scores fall through
/// every slice (every slice's maximum equal). In each, every slice a row reaches moves its answer,
/// so two cases share a digest only if the fold left a slice out or read another's: the
/// distinctness the digests are held to is evidence, not luck.
///
/// [`Corpus::RisingSpikes`] is not one of them: its full slices all peak at 2,880 and a partial last
/// slice at most at 2,790, whose weight `e^-90` vanishes beside them, so a row's answer does not see
/// its last slice, and the run of three rows from 511 answers exactly what the one from 612 does
/// (window a32-fold: one digest for both), as the one from 204,798 answers what 401 slices from
/// 204,900 do. A fold that ignored the last slice would pass on it.
const FOLD_CORPORA: [Corpus; 3] = [Corpus::Random, Corpus::SliceSteps, Corpus::Falling];

/// **The frozen digests of `AttentionFp8Fold`'s answers** (FNV-1a 64 of a case's attended rows
/// alone), by `kv<key heads>/<corpus>/r<rows>/p<first position>`: every remainder of the fold's
/// loops at every slice length the split rule gives ([`fold_firsts`], [`FOLD_STRADDLES`]). The
/// table captured on the fold before its prefetch (window a32-fold) moved with the half-precision
/// record (lever H) and the split rule (lever G, both ADR-0050 amendment of 2026-11-08); captured
/// again by [`fp8_fold_prints_its_digests`] on the R9700 from that kernel (window a32-gh1, binary of
/// 4707bf2dd, 546 cases). The rule's bound then rose from 256 to 512 waves and the cases followed
/// its doublings: 264 answered as frozen (window a32-gh2), and the table is that window's capture
/// of 540 cases, binary of 87261638e. **No change to the fold may move one** but an
/// owner-approved numerics change.
const EXPECTED_FOLD_DIGESTS: &[(&str, u64)] = &[
    ("kv2/random/r1/p100", 0x2abf82a22c95db5a),
    ("kv2/random/r3/p100", 0x97b46054037ba17e),
    ("kv2/random/r1/p612", 0x18d64e5a26d66146),
    ("kv2/random/r3/p612", 0x3aa21dc6b735cde3),
    ("kv2/random/r1/p1124", 0x34648efbf1d7a34a),
    ("kv2/random/r3/p1124", 0xb4413876e79d27eb),
    ("kv2/random/r1/p1636", 0x581b3b223e19c579),
    ("kv2/random/r3/p1636", 0xae3f340b7e87f7c7),
    ("kv2/random/r1/p2148", 0xd73c2565d7c9383f),
    ("kv2/random/r3/p2148", 0xf512d680010d80ad),
    ("kv2/random/r1/p2660", 0xce9e93cd13c64bcd),
    ("kv2/random/r3/p2660", 0xfa96dec3a1054a7f),
    ("kv2/random/r1/p3172", 0x1793bab85933bc39),
    ("kv2/random/r3/p3172", 0xd8bb0a3d169b10b2),
    ("kv2/random/r1/p3684", 0x7819cb9727615ab2),
    ("kv2/random/r3/p3684", 0xdfdffe54e5f7f015),
    ("kv2/random/r1/p4196", 0xc9b72bc8b4e60312),
    ("kv2/random/r3/p4196", 0x21859f62145d98ac),
    ("kv2/random/r1/p4708", 0xc530b97a510ab01a),
    ("kv2/random/r3/p4708", 0x92bf277b368d0702),
    ("kv2/random/r1/p5220", 0x8f3530f321aac14d),
    ("kv2/random/r3/p5220", 0xefe6afe67503d8c9),
    ("kv2/random/r1/p5732", 0x975f5e0344166e2d),
    ("kv2/random/r3/p5732", 0xd022772d9e727330),
    ("kv2/random/r1/p6244", 0x27fa9591add7d0e4),
    ("kv2/random/r3/p6244", 0x93980599f8cb8dbc),
    ("kv2/random/r1/p6756", 0x8a66c1dd64d0336e),
    ("kv2/random/r3/p6756", 0xa6a3b5eb586d0c02),
    ("kv2/random/r1/p7268", 0x44c65e54982c2739),
    ("kv2/random/r3/p7268", 0x4eb11e378ade63e8),
    ("kv2/random/r1/p7780", 0x8c0f9a41647cd992),
    ("kv2/random/r3/p7780", 0xa78641e6a6da4860),
    ("kv2/random/r1/p8292", 0x9b062e6c17dd2bd1),
    ("kv2/random/r3/p8292", 0x944de283b521d71c),
    ("kv2/random/r1/p61028", 0x19b5443bc0c64bc8),
    ("kv2/random/r3/p61028", 0x991b7232b54b6157),
    ("kv2/random/r1/p61540", 0x61b5f9301f65d90c),
    ("kv2/random/r3/p61540", 0xb485b0e25f4eb950),
    ("kv2/random/r1/p62052", 0xab9c69cfdf4d1608),
    ("kv2/random/r3/p62052", 0xf8b49814378ec09d),
    ("kv2/random/r1/p62564", 0xf0fc860a18e20935),
    ("kv2/random/r3/p62564", 0xb40c09341c9cd8ae),
    ("kv2/random/r1/p63076", 0xbf014fd2bd407cf9),
    ("kv2/random/r3/p63076", 0xf88e0c745aeb0956),
    ("kv2/random/r1/p63588", 0xd82f720913233e20),
    ("kv2/random/r3/p63588", 0xb18d03ca62eb085d),
    ("kv2/random/r1/p64100", 0x8fb5ab53232aa360),
    ("kv2/random/r3/p64100", 0x2215e992b7b2023b),
    ("kv2/random/r1/p64612", 0xb040c8a1d132bd5f),
    ("kv2/random/r3/p64612", 0x04b32eb60bf49c9a),
    ("kv2/random/r1/p65124", 0xc979513e2a78dbdd),
    ("kv2/random/r3/p65124", 0x41d593a99a32814b),
    ("kv2/random/r1/p127076", 0x37eceaf7aef814e7),
    ("kv2/random/r3/p127076", 0xe3509ca065e6b44a),
    ("kv2/random/r1/p127588", 0x67315ea856070f79),
    ("kv2/random/r3/p127588", 0xf833ad59e078a292),
    ("kv2/random/r1/p128100", 0xa08e4f7ba224abea),
    ("kv2/random/r3/p128100", 0x3c6ce0b0a33ac541),
    ("kv2/random/r1/p128612", 0x7c5969666dd0d31b),
    ("kv2/random/r3/p128612", 0x1d8f8300725dccd6),
    ("kv2/random/r1/p129124", 0x33d9f34d0df8b797),
    ("kv2/random/r3/p129124", 0x3884a335b63242e7),
    ("kv2/random/r1/p129636", 0xcdf174326878f54c),
    ("kv2/random/r3/p129636", 0x63f0bf6078d08225),
    ("kv2/random/r1/p130148", 0x24eec785687f133b),
    ("kv2/random/r3/p130148", 0x336d782e0ab93efc),
    ("kv2/random/r1/p130660", 0x24d2f5bcf3704a05),
    ("kv2/random/r3/p130660", 0xf0418c7b965a45fb),
    ("kv2/random/r1/p131172", 0x3062acc9251aca60),
    ("kv2/random/r3/p131172", 0x4834acb247fb5b3e),
    ("kv2/random/r1/p132196", 0xd47bdfea7622bedc),
    ("kv2/random/r3/p132196", 0x12ec0a53f8217682),
    ("kv2/random/r1/p133220", 0x451d51611e84f515),
    ("kv2/random/r3/p133220", 0x3386d9e835336bc2),
    ("kv2/random/r1/p134244", 0x0f77fe7815f18a12),
    ("kv2/random/r3/p134244", 0x3e5e343b2e837ccf),
    ("kv2/random/r1/p135268", 0x36631db88b83e211),
    ("kv2/random/r3/p135268", 0x17a9b47094d0b8dd),
    ("kv2/random/r1/p136292", 0x04a47599e6782952),
    ("kv2/random/r3/p136292", 0xdee46e56814bd92a),
    ("kv2/random/r1/p137316", 0xbe730e619d5544bf),
    ("kv2/random/r3/p137316", 0x5a86c86d79cb2da0),
    ("kv2/random/r1/p138340", 0x127cc7784823f25a),
    ("kv2/random/r3/p138340", 0x7fca2766cae1e4dd),
    ("kv2/random/r1/p203876", 0x07210b97c4457cc1),
    ("kv2/random/r3/p203876", 0x943b531fe2657203),
    ("kv2/random/r3/p511", 0xc220a8bc7d57a002),
    ("kv2/random/r3/p65534", 0x657c96c1da85c0d7),
    ("kv2/random/r3/p131070", 0x89a167ea5d299715),
    ("kv2/random/r3/p204798", 0x2f9fc73b6c93f933),
    ("kv2/slice-steps/r1/p100", 0x65343e9bff9b7f39),
    ("kv2/slice-steps/r3/p100", 0x03200648c980d16d),
    ("kv2/slice-steps/r1/p612", 0x304ab882b4832f79),
    ("kv2/slice-steps/r3/p612", 0xaa14ba3d29454ae1),
    ("kv2/slice-steps/r1/p1124", 0xdb989a1e28874311),
    ("kv2/slice-steps/r3/p1124", 0x7e894f7f04e16f55),
    ("kv2/slice-steps/r1/p1636", 0x305e2e19c416ad85),
    ("kv2/slice-steps/r3/p1636", 0xb16391a5e86c5889),
    ("kv2/slice-steps/r1/p2148", 0x9a24a7ea788e08e1),
    ("kv2/slice-steps/r3/p2148", 0xa60605faa120863d),
    ("kv2/slice-steps/r1/p2660", 0x184a15ed84f83fa5),
    ("kv2/slice-steps/r3/p2660", 0x8af8cb563eb87145),
    ("kv2/slice-steps/r1/p3172", 0x70b47a14beb0cd7d),
    ("kv2/slice-steps/r3/p3172", 0x711895198a480395),
    ("kv2/slice-steps/r1/p3684", 0x5664b9a224ce0ba5),
    ("kv2/slice-steps/r3/p3684", 0xe0230e39438fd645),
    ("kv2/slice-steps/r1/p4196", 0xa28fcfaf9d9f395d),
    ("kv2/slice-steps/r3/p4196", 0x422266638f5c9591),
    ("kv2/slice-steps/r1/p4708", 0xc334928ec5fd4d39),
    ("kv2/slice-steps/r3/p4708", 0x5fb2102f2273ee85),
    ("kv2/slice-steps/r1/p5220", 0xa13d6ee5e20f476d),
    ("kv2/slice-steps/r3/p5220", 0x2f40147b47334bf9),
    ("kv2/slice-steps/r1/p5732", 0xe13242b7cfb0307d),
    ("kv2/slice-steps/r3/p5732", 0x5f1f2c1281e9a0d9),
    ("kv2/slice-steps/r1/p6244", 0x0964f324a61d3315),
    ("kv2/slice-steps/r3/p6244", 0xba5539fd6506ef59),
    ("kv2/slice-steps/r1/p6756", 0x355e4ab404c32dad),
    ("kv2/slice-steps/r3/p6756", 0x360761026fc63989),
    ("kv2/slice-steps/r1/p7268", 0x53e2617ae93765b1),
    ("kv2/slice-steps/r3/p7268", 0xbe7d791a369aefb5),
    ("kv2/slice-steps/r1/p7780", 0x2ba31dace79f91b1),
    ("kv2/slice-steps/r3/p7780", 0x508bf782883ddd35),
    ("kv2/slice-steps/r1/p8292", 0xd11f4427d3283c55),
    ("kv2/slice-steps/r3/p8292", 0x8468ca241b93cc5d),
    ("kv2/slice-steps/r1/p61028", 0xe8c9b6161c547f69),
    ("kv2/slice-steps/r3/p61028", 0x530cb369873fee15),
    ("kv2/slice-steps/r1/p61540", 0x2ce2dc344a9a32b9),
    ("kv2/slice-steps/r3/p61540", 0x44004889d9f2acf1),
    ("kv2/slice-steps/r1/p62052", 0x0c5fc292dbba75e5),
    ("kv2/slice-steps/r3/p62052", 0x4c91d1d7f0055f29),
    ("kv2/slice-steps/r1/p62564", 0x5bf57ccaabdc7ce5),
    ("kv2/slice-steps/r3/p62564", 0x4d40a52782d457e5),
    ("kv2/slice-steps/r1/p63076", 0x56f158d778dca6b1),
    ("kv2/slice-steps/r3/p63076", 0x84c39688dc424c05),
    ("kv2/slice-steps/r1/p63588", 0x9ca029fdebf9b989),
    ("kv2/slice-steps/r3/p63588", 0x8404f847ddb93db5),
    ("kv2/slice-steps/r1/p64100", 0x6840d6fce634e165),
    ("kv2/slice-steps/r3/p64100", 0xccef53c6b9e7e009),
    ("kv2/slice-steps/r1/p64612", 0x62e071910fa96b29),
    ("kv2/slice-steps/r3/p64612", 0xf6c1e52a308cd02d),
    ("kv2/slice-steps/r1/p65124", 0x87736a0dba988e65),
    ("kv2/slice-steps/r3/p65124", 0x100d49769399451d),
    ("kv2/slice-steps/r1/p127076", 0x3d77ce7c5d3d9751),
    ("kv2/slice-steps/r3/p127076", 0x943ca1a3356726dd),
    ("kv2/slice-steps/r1/p127588", 0xed38bb9563e82c85),
    ("kv2/slice-steps/r3/p127588", 0x569adfdcbdfa8d45),
    ("kv2/slice-steps/r1/p128100", 0x32c81dd5c4233c15),
    ("kv2/slice-steps/r3/p128100", 0xc05fea34fe330229),
    ("kv2/slice-steps/r1/p128612", 0x57a4c66ef8216ff5),
    ("kv2/slice-steps/r3/p128612", 0xdb67ac1ffdae6619),
    ("kv2/slice-steps/r1/p129124", 0x7285be0a4fb8495d),
    ("kv2/slice-steps/r3/p129124", 0x30132ea75f54135d),
    ("kv2/slice-steps/r1/p129636", 0x61c4c9b8d63bfc91),
    ("kv2/slice-steps/r3/p129636", 0x9043a324864b2401),
    ("kv2/slice-steps/r1/p130148", 0x195043281956ae39),
    ("kv2/slice-steps/r3/p130148", 0xf10047933ee20f49),
    ("kv2/slice-steps/r1/p130660", 0x53069cf503dde435),
    ("kv2/slice-steps/r3/p130660", 0xc37d6e6027a495d9),
    ("kv2/slice-steps/r1/p131172", 0x85440350729f51e9),
    ("kv2/slice-steps/r3/p131172", 0xd6091c9a713fab19),
    ("kv2/slice-steps/r1/p132196", 0xbcf7da8a38285d39),
    ("kv2/slice-steps/r3/p132196", 0xad12a2a6ae082e95),
    ("kv2/slice-steps/r1/p133220", 0x86219a0d58aa659d),
    ("kv2/slice-steps/r3/p133220", 0xd53eb01cd5ca73d9),
    ("kv2/slice-steps/r1/p134244", 0x510abb3bd2ed139d),
    ("kv2/slice-steps/r3/p134244", 0xfbf10c45232029d1),
    ("kv2/slice-steps/r1/p135268", 0xe1dc234d3aa271e1),
    ("kv2/slice-steps/r3/p135268", 0x7a412d0313bea849),
    ("kv2/slice-steps/r1/p136292", 0x54041dfe45faa005),
    ("kv2/slice-steps/r3/p136292", 0x67b03c19988ae7c5),
    ("kv2/slice-steps/r1/p137316", 0x67b244f8efc672f5),
    ("kv2/slice-steps/r3/p137316", 0x5d1f78cf03131ec1),
    ("kv2/slice-steps/r1/p138340", 0xc82321c1722982c1),
    ("kv2/slice-steps/r3/p138340", 0x816b33c9dae7a229),
    ("kv2/slice-steps/r1/p203876", 0xf9da2150f10e99d1),
    ("kv2/slice-steps/r3/p203876", 0xfd2298edbb541709),
    ("kv2/slice-steps/r3/p511", 0xbd0efe84550cdcf1),
    ("kv2/slice-steps/r3/p65534", 0x54e67ad716563321),
    ("kv2/slice-steps/r3/p131070", 0x8174b0144a3993f5),
    ("kv2/slice-steps/r3/p204798", 0x7b07ec4a228018f1),
    ("kv2/falling/r1/p100", 0xce5a71d9425724bd),
    ("kv2/falling/r3/p100", 0xbaa7db7472807451),
    ("kv2/falling/r1/p612", 0x73b15e2fba3fd835),
    ("kv2/falling/r3/p612", 0xc89340650c62e2fd),
    ("kv2/falling/r1/p1124", 0x73532cda963a845d),
    ("kv2/falling/r3/p1124", 0x97644d049c1b5c15),
    ("kv2/falling/r1/p1636", 0x224065fbd2574bfd),
    ("kv2/falling/r3/p1636", 0x2bec6246f669246d),
    ("kv2/falling/r1/p2148", 0x04ee9b45cdd5fa51),
    ("kv2/falling/r3/p2148", 0x63f5a7735e191ce9),
    ("kv2/falling/r1/p2660", 0xc6f03c370d068369),
    ("kv2/falling/r3/p2660", 0xbef9e8e26fda5b59),
    ("kv2/falling/r1/p3172", 0x751903dec29a1ebd),
    ("kv2/falling/r3/p3172", 0xfec0419fe4c76a7d),
    ("kv2/falling/r1/p3684", 0xd0dd1e1e2b5dac3d),
    ("kv2/falling/r3/p3684", 0xc9d8ccb15813e7ed),
    ("kv2/falling/r1/p4196", 0x537732b0f74104a5),
    ("kv2/falling/r3/p4196", 0x808e7aee6b5cf499),
    ("kv2/falling/r1/p4708", 0x78ade0d1a76edd4d),
    ("kv2/falling/r3/p4708", 0x958b2b858f38a155),
    ("kv2/falling/r1/p5220", 0x3d5cea9163b05611),
    ("kv2/falling/r3/p5220", 0x0a6c0d591d5205bd),
    ("kv2/falling/r1/p5732", 0xf420618ea06b236d),
    ("kv2/falling/r3/p5732", 0x336c6de36c6d46b9),
    ("kv2/falling/r1/p6244", 0x2250d17f1d112035),
    ("kv2/falling/r3/p6244", 0xf84a536b2b346305),
    ("kv2/falling/r1/p6756", 0x0d3b3f26dcceca25),
    ("kv2/falling/r3/p6756", 0x35007f32761fe7d9),
    ("kv2/falling/r1/p7268", 0xe7a693d17a955c95),
    ("kv2/falling/r3/p7268", 0x2f3a6eeccedb6475),
    ("kv2/falling/r1/p7780", 0x050073acc58920c9),
    ("kv2/falling/r3/p7780", 0x2e81397c619328bd),
    ("kv2/falling/r1/p8292", 0x24eb77c70cc3e4a5),
    ("kv2/falling/r3/p8292", 0xc4c5a51e025e080d),
    ("kv2/falling/r1/p61028", 0xda473e7eafee0b21),
    ("kv2/falling/r3/p61028", 0xcf878b5fe2231239),
    ("kv2/falling/r1/p61540", 0xee2081294d809035),
    ("kv2/falling/r3/p61540", 0x0d6804eccd5a2b11),
    ("kv2/falling/r1/p62052", 0x174e43cb3fd205c9),
    ("kv2/falling/r3/p62052", 0xe59e5157f6821b2d),
    ("kv2/falling/r1/p62564", 0x4ee7397837408ff1),
    ("kv2/falling/r3/p62564", 0x3bb0136b666b7731),
    ("kv2/falling/r1/p63076", 0xc0f6dc0aa6d6554d),
    ("kv2/falling/r3/p63076", 0xe0c7110f6b452f39),
    ("kv2/falling/r1/p63588", 0xc65c1f05c09b4899),
    ("kv2/falling/r3/p63588", 0xc6c6510fdfa34fa5),
    ("kv2/falling/r1/p64100", 0x87fef9e4fea16659),
    ("kv2/falling/r3/p64100", 0x01d663d453427a85),
    ("kv2/falling/r1/p64612", 0xe8051ec4c0d50b75),
    ("kv2/falling/r3/p64612", 0x8f3011930b725df5),
    ("kv2/falling/r1/p65124", 0xdd7db8cedcca3b55),
    ("kv2/falling/r3/p65124", 0xd3b404a7b84b7121),
    ("kv2/falling/r1/p127076", 0xb07528ee1fee380d),
    ("kv2/falling/r3/p127076", 0xf08d9f22b74b012d),
    ("kv2/falling/r1/p127588", 0xd221511170d77421),
    ("kv2/falling/r3/p127588", 0x07bd1bb279cea4b9),
    ("kv2/falling/r1/p128100", 0x39c4b5f7e4889661),
    ("kv2/falling/r3/p128100", 0x5f4317fe95e98091),
    ("kv2/falling/r1/p128612", 0xe6cb47684f2c64dd),
    ("kv2/falling/r3/p128612", 0x448a3f7d5c381d79),
    ("kv2/falling/r1/p129124", 0x52bea3654c8050fd),
    ("kv2/falling/r3/p129124", 0xc24f33f7e2e14d91),
    ("kv2/falling/r1/p129636", 0xc8846a7383d4f919),
    ("kv2/falling/r3/p129636", 0xe31df0b23d172a09),
    ("kv2/falling/r1/p130148", 0xdad61b48fa73dc11),
    ("kv2/falling/r3/p130148", 0xf263ce219b9e4431),
    ("kv2/falling/r1/p130660", 0xa854bb139ea46a25),
    ("kv2/falling/r3/p130660", 0x232d963cdbb98e45),
    ("kv2/falling/r1/p131172", 0x63f8de50af6a18d5),
    ("kv2/falling/r3/p131172", 0xb99959a931ed3201),
    ("kv2/falling/r1/p132196", 0x060d0772b8cc4799),
    ("kv2/falling/r3/p132196", 0x6d068d76b5633651),
    ("kv2/falling/r1/p133220", 0x7baed2649a363f69),
    ("kv2/falling/r3/p133220", 0xfc109a1b70fca98d),
    ("kv2/falling/r1/p134244", 0x32febb5f858c0c91),
    ("kv2/falling/r3/p134244", 0x15ec395113e6f40d),
    ("kv2/falling/r1/p135268", 0x13eaed61e2e725ad),
    ("kv2/falling/r3/p135268", 0xa71460e951cc58b9),
    ("kv2/falling/r1/p136292", 0xc9e4a2c90f7dabdd),
    ("kv2/falling/r3/p136292", 0x3494681f8b594c25),
    ("kv2/falling/r1/p137316", 0xbbdf301076d45e4d),
    ("kv2/falling/r3/p137316", 0x1b8f41f05b9c4df1),
    ("kv2/falling/r1/p138340", 0x002962a3e6766149),
    ("kv2/falling/r3/p138340", 0x646556a51109d9d1),
    ("kv2/falling/r1/p203876", 0x68a363c936c267bd),
    ("kv2/falling/r3/p203876", 0xdc23a4a93ffc0c89),
    ("kv2/falling/r3/p511", 0x62e9a348b595dacd),
    ("kv2/falling/r3/p65534", 0x2faa99e071c938b1),
    ("kv2/falling/r3/p131070", 0xe5c65f437bfa1869),
    ("kv2/falling/r3/p204798", 0xeb21e380f4d5f2b9),
    ("kv4/random/r1/p100", 0x60f7ea9f497be358),
    ("kv4/random/r3/p100", 0x33ed79877f433045),
    ("kv4/random/r1/p612", 0xf3ca6f36632c56bc),
    ("kv4/random/r3/p612", 0xea2878e36a19e17c),
    ("kv4/random/r1/p1124", 0xd716beb1f9bdbb79),
    ("kv4/random/r3/p1124", 0x37aaee3e9bd900bf),
    ("kv4/random/r1/p1636", 0xa80584c116f45579),
    ("kv4/random/r3/p1636", 0xbc1332062e986892),
    ("kv4/random/r1/p2148", 0x2dda8caa5c6528d6),
    ("kv4/random/r3/p2148", 0x7c2611e3ce7bee7b),
    ("kv4/random/r1/p2660", 0x5b5e8b7578f68da6),
    ("kv4/random/r3/p2660", 0x6c6e471957cc8558),
    ("kv4/random/r1/p3172", 0x3efe7da592da12a4),
    ("kv4/random/r3/p3172", 0xbf0edcb8fffc51f1),
    ("kv4/random/r1/p3684", 0xffd8801f5ff0e0b9),
    ("kv4/random/r3/p3684", 0x66f7522e96e2330e),
    ("kv4/random/r1/p4196", 0xeb0a4ac9b7ae6dd2),
    ("kv4/random/r3/p4196", 0x4193e54b332c68f2),
    ("kv4/random/r1/p4708", 0x9824653da59b7b3c),
    ("kv4/random/r3/p4708", 0xf41e0d18efabd9c9),
    ("kv4/random/r1/p5220", 0xb33610a31b564857),
    ("kv4/random/r3/p5220", 0x618fb7d2af83a45f),
    ("kv4/random/r1/p5732", 0x6773791f704d4fa7),
    ("kv4/random/r3/p5732", 0xbdb2547c613c2f70),
    ("kv4/random/r1/p6244", 0xb73abdb8b1894dc4),
    ("kv4/random/r3/p6244", 0xeb8f366e676f9726),
    ("kv4/random/r1/p6756", 0xfca6e9a46ca1dede),
    ("kv4/random/r3/p6756", 0xcd2ab5ca42471989),
    ("kv4/random/r1/p7268", 0x812852429ea57bd1),
    ("kv4/random/r3/p7268", 0xa055ea7e75a36f19),
    ("kv4/random/r1/p7780", 0x2fda94a3f9caf408),
    ("kv4/random/r3/p7780", 0x540e6493ab8bb459),
    ("kv4/random/r1/p8292", 0x70a855b9409f5bca),
    ("kv4/random/r3/p8292", 0x154f3b9f89883c42),
    ("kv4/random/r1/p61028", 0xed24bed9ffd6f504),
    ("kv4/random/r3/p61028", 0x4a148cacd87778e7),
    ("kv4/random/r1/p61540", 0xf065ac732d039dc6),
    ("kv4/random/r3/p61540", 0x19e6eef1d3c08534),
    ("kv4/random/r1/p62052", 0x85383c2bef20eea7),
    ("kv4/random/r3/p62052", 0x90af24fb557fc8ab),
    ("kv4/random/r1/p62564", 0xac7cadabaa646a61),
    ("kv4/random/r3/p62564", 0xd1e4933947a79ab1),
    ("kv4/random/r1/p63076", 0x47507e9aff212cf0),
    ("kv4/random/r3/p63076", 0x1db26c49100e86cb),
    ("kv4/random/r1/p63588", 0xcf20dcb100ea60d9),
    ("kv4/random/r3/p63588", 0xa42a71c0c421ce9f),
    ("kv4/random/r1/p64100", 0xebbfcd3aff1f8a59),
    ("kv4/random/r3/p64100", 0x8803e6340a1cbb99),
    ("kv4/random/r1/p64612", 0x059d6b4931b540bc),
    ("kv4/random/r3/p64612", 0xa7996cf4d5be3c16),
    ("kv4/random/r1/p65124", 0xcb5ea98fb6cd5e21),
    ("kv4/random/r3/p65124", 0x58be0ba7305f9cae),
    ("kv4/random/r1/p127076", 0xd8b782627327b5b8),
    ("kv4/random/r3/p127076", 0x53f998be8dd193ee),
    ("kv4/random/r1/p127588", 0xe8736b2192be8980),
    ("kv4/random/r3/p127588", 0xf22367718b3138dd),
    ("kv4/random/r1/p128100", 0x151ffedf9ad4578b),
    ("kv4/random/r3/p128100", 0x7c1ae8a48c7a406a),
    ("kv4/random/r1/p128612", 0x6797ed9c895bcfb5),
    ("kv4/random/r3/p128612", 0x8c8f052c11983e91),
    ("kv4/random/r1/p129124", 0xf523aa9aeeda7475),
    ("kv4/random/r3/p129124", 0x265e8e6040459b7f),
    ("kv4/random/r1/p129636", 0xbdf79751b4be51d2),
    ("kv4/random/r3/p129636", 0x6419644af09d6e15),
    ("kv4/random/r1/p130148", 0x34c7e7c23793852f),
    ("kv4/random/r3/p130148", 0xd34b9a07a6380520),
    ("kv4/random/r1/p130660", 0xa606951b1e121d7c),
    ("kv4/random/r3/p130660", 0xac563513679d168e),
    ("kv4/random/r1/p131172", 0xe21d953776cb4b6a),
    ("kv4/random/r3/p131172", 0x24c9c1af78d1af29),
    ("kv4/random/r1/p132196", 0x486e630485381719),
    ("kv4/random/r3/p132196", 0x6bb7057ea6df047b),
    ("kv4/random/r1/p133220", 0x14dd3d87bb296553),
    ("kv4/random/r3/p133220", 0x15dc8eecc86a43ed),
    ("kv4/random/r1/p134244", 0xad0ec026cd856675),
    ("kv4/random/r3/p134244", 0xea217a9a37dcdb91),
    ("kv4/random/r1/p135268", 0x69e4f3fc315e5bc0),
    ("kv4/random/r3/p135268", 0x85f2fc4af5c813a6),
    ("kv4/random/r1/p136292", 0x8fb6fb6b0cea9beb),
    ("kv4/random/r3/p136292", 0x486d158504752425),
    ("kv4/random/r1/p137316", 0x53c19e142b8183c8),
    ("kv4/random/r3/p137316", 0x5e2ffc1c349cddbd),
    ("kv4/random/r1/p138340", 0x098a6b2f7669f278),
    ("kv4/random/r3/p138340", 0x583dfdf03fd18949),
    ("kv4/random/r1/p203876", 0x467e48a3d19550cb),
    ("kv4/random/r3/p203876", 0xc2a624702d9071fe),
    ("kv4/random/r3/p511", 0x0d1c9c23ee9dda69),
    ("kv4/random/r3/p65534", 0xf886561ae6cc9d28),
    ("kv4/random/r3/p131070", 0x4dee4aee30001ea6),
    ("kv4/random/r3/p204798", 0xd76a0f1638b175a9),
    ("kv4/slice-steps/r1/p100", 0x1531cd208a8669dd),
    ("kv4/slice-steps/r3/p100", 0xcc0b8896283b38c1),
    ("kv4/slice-steps/r1/p612", 0xea0a35523e7805a5),
    ("kv4/slice-steps/r3/p612", 0x73d4caf41419f0f1),
    ("kv4/slice-steps/r1/p1124", 0xb11dfc6b2d5386a1),
    ("kv4/slice-steps/r3/p1124", 0x40d996f3c8498215),
    ("kv4/slice-steps/r1/p1636", 0xe33a33a7bf6f12ed),
    ("kv4/slice-steps/r3/p1636", 0x1574609b5671805d),
    ("kv4/slice-steps/r1/p2148", 0xce0c07c0822faad1),
    ("kv4/slice-steps/r3/p2148", 0xeabf7a823dfa4c41),
    ("kv4/slice-steps/r1/p2660", 0x992bb29d9a79ba2d),
    ("kv4/slice-steps/r3/p2660", 0x1fec81c4664e6abd),
    ("kv4/slice-steps/r1/p3172", 0x3464166e190ced65),
    ("kv4/slice-steps/r3/p3172", 0xb097dd611d6ad695),
    ("kv4/slice-steps/r1/p3684", 0x0157a56860b12e35),
    ("kv4/slice-steps/r3/p3684", 0xcdc62d684038e321),
    ("kv4/slice-steps/r1/p4196", 0xa8cc211c094ab30d),
    ("kv4/slice-steps/r3/p4196", 0x1252a872479395ed),
    ("kv4/slice-steps/r1/p4708", 0x5900834f1c9286a5),
    ("kv4/slice-steps/r3/p4708", 0xbfa665402e63b159),
    ("kv4/slice-steps/r1/p5220", 0xabe9a981ebee4525),
    ("kv4/slice-steps/r3/p5220", 0x4e04c1fd07fb9509),
    ("kv4/slice-steps/r1/p5732", 0x4ec17eed556cee81),
    ("kv4/slice-steps/r3/p5732", 0xba4596c9e010b8d9),
    ("kv4/slice-steps/r1/p6244", 0xf0c027db05066499),
    ("kv4/slice-steps/r3/p6244", 0x9c177811d8a073e5),
    ("kv4/slice-steps/r1/p6756", 0xa25cb7301840f205),
    ("kv4/slice-steps/r3/p6756", 0x459cb824e2524291),
    ("kv4/slice-steps/r1/p7268", 0x13a81270bfa970ad),
    ("kv4/slice-steps/r3/p7268", 0x12287d1fcd27fefd),
    ("kv4/slice-steps/r1/p7780", 0xddd19712d268c781),
    ("kv4/slice-steps/r3/p7780", 0xaa18d6b5c63f7431),
    ("kv4/slice-steps/r1/p8292", 0xa8a55457ce90de15),
    ("kv4/slice-steps/r3/p8292", 0xf171ff6a01649c3d),
    ("kv4/slice-steps/r1/p61028", 0xe6ffb26d6ff22a8d),
    ("kv4/slice-steps/r3/p61028", 0x92a1fd5d364b8601),
    ("kv4/slice-steps/r1/p61540", 0x4aae57de2d88a4b9),
    ("kv4/slice-steps/r3/p61540", 0x7990c3b374b1bd85),
    ("kv4/slice-steps/r1/p62052", 0x55616fe5bc9550c5),
    ("kv4/slice-steps/r3/p62052", 0x27873ea340329dfd),
    ("kv4/slice-steps/r1/p62564", 0x18b09c0dbe298cc1),
    ("kv4/slice-steps/r3/p62564", 0xcafc3c8b50351f19),
    ("kv4/slice-steps/r1/p63076", 0x357fe359ff25f285),
    ("kv4/slice-steps/r3/p63076", 0x7d7c60c0f41f49ed),
    ("kv4/slice-steps/r1/p63588", 0x17641dc2fc5901cd),
    ("kv4/slice-steps/r3/p63588", 0xe59cc7ce4f369e05),
    ("kv4/slice-steps/r1/p64100", 0xee5557058a1c4d69),
    ("kv4/slice-steps/r3/p64100", 0xce4887fd0b7e9c85),
    ("kv4/slice-steps/r1/p64612", 0x9a3c3611ca2ab3e5),
    ("kv4/slice-steps/r3/p64612", 0x56e1624c89c3b091),
    ("kv4/slice-steps/r1/p65124", 0x0a8f8a540c6837b1),
    ("kv4/slice-steps/r3/p65124", 0xa3addf376fbb81bd),
    ("kv4/slice-steps/r1/p127076", 0xb6179be26a71db95),
    ("kv4/slice-steps/r3/p127076", 0x9788d93122e1eb3d),
    ("kv4/slice-steps/r1/p127588", 0x68149254d0e84541),
    ("kv4/slice-steps/r3/p127588", 0x61a4c53a2794abb1),
    ("kv4/slice-steps/r1/p128100", 0x46bbede8a05c4759),
    ("kv4/slice-steps/r3/p128100", 0x56cd6d505681b535),
    ("kv4/slice-steps/r1/p128612", 0x51a5731a4cf9dae9),
    ("kv4/slice-steps/r3/p128612", 0x06d3e4fcf918ec19),
    ("kv4/slice-steps/r1/p129124", 0xa5ba31eb82fe9989),
    ("kv4/slice-steps/r3/p129124", 0x46c714417fd06be1),
    ("kv4/slice-steps/r1/p129636", 0x94fe9ae47f1d4e15),
    ("kv4/slice-steps/r3/p129636", 0xf7131a5600b85df1),
    ("kv4/slice-steps/r1/p130148", 0x0cc43d2d5a27dbf5),
    ("kv4/slice-steps/r3/p130148", 0x23f37a7d96e2d021),
    ("kv4/slice-steps/r1/p130660", 0x35bb39dd60d875c1),
    ("kv4/slice-steps/r3/p130660", 0x649ffc35e4da42e9),
    ("kv4/slice-steps/r1/p131172", 0x9ea5b2eccd2a0aa9),
    ("kv4/slice-steps/r3/p131172", 0x6b70a8e6e014fdf9),
    ("kv4/slice-steps/r1/p132196", 0xe9323d11c5315bad),
    ("kv4/slice-steps/r3/p132196", 0x256832879b04ebcd),
    ("kv4/slice-steps/r1/p133220", 0xacfeccd59538d0b5),
    ("kv4/slice-steps/r3/p133220", 0xc52304a749ce3975),
    ("kv4/slice-steps/r1/p134244", 0x975ad4c97721e27d),
    ("kv4/slice-steps/r3/p134244", 0xd8faefc42916b151),
    ("kv4/slice-steps/r1/p135268", 0xc6833b9cb2656095),
    ("kv4/slice-steps/r3/p135268", 0x4476f80a77fe4a29),
    ("kv4/slice-steps/r1/p136292", 0x0936ba82ba7210a1),
    ("kv4/slice-steps/r3/p136292", 0x99cb384bb87e41b1),
    ("kv4/slice-steps/r1/p137316", 0x6f2f9064b10b9871),
    ("kv4/slice-steps/r3/p137316", 0x6b3361efd45391dd),
    ("kv4/slice-steps/r1/p138340", 0xfd6609d06bd1fb19),
    ("kv4/slice-steps/r3/p138340", 0xb266492ea478b4f5),
    ("kv4/slice-steps/r1/p203876", 0xa9a8cc81cee0cb1d),
    ("kv4/slice-steps/r3/p203876", 0x9a0de593d56c0361),
    ("kv4/slice-steps/r3/p511", 0x24c2f8f2169c6c35),
    ("kv4/slice-steps/r3/p65534", 0xe82a1ac3b6dba115),
    ("kv4/slice-steps/r3/p131070", 0x666d8d77757d6085),
    ("kv4/slice-steps/r3/p204798", 0x655a93354aed3e25),
    ("kv4/falling/r1/p100", 0x58cb28d0885c5629),
    ("kv4/falling/r3/p100", 0xf73400387dff9599),
    ("kv4/falling/r1/p612", 0xb36b491979622c29),
    ("kv4/falling/r3/p612", 0x33ebce305fc17731),
    ("kv4/falling/r1/p1124", 0x59a8f499b0633e21),
    ("kv4/falling/r3/p1124", 0x1cc3a23cb2883181),
    ("kv4/falling/r1/p1636", 0x6b701719b0e34e2d),
    ("kv4/falling/r3/p1636", 0x78fc763e3cf541fd),
    ("kv4/falling/r1/p2148", 0x23c4fd0e7fc02ac5),
    ("kv4/falling/r3/p2148", 0x4b1659b1dff447b1),
    ("kv4/falling/r1/p2660", 0xac934fecd39657ad),
    ("kv4/falling/r3/p2660", 0x74216a9ac819aded),
    ("kv4/falling/r1/p3172", 0xe99fa1e464daef71),
    ("kv4/falling/r3/p3172", 0x539a6f68397eb485),
    ("kv4/falling/r1/p3684", 0x9bc64650a2286165),
    ("kv4/falling/r3/p3684", 0x9b2d3fd69b1644ed),
    ("kv4/falling/r1/p4196", 0x18a9511f379cdcd5),
    ("kv4/falling/r3/p4196", 0x376132a47c2210ad),
    ("kv4/falling/r1/p4708", 0x0ad44457c33cab29),
    ("kv4/falling/r3/p4708", 0xa345e59f9afbb701),
    ("kv4/falling/r1/p5220", 0x73455d3eebedf3bd),
    ("kv4/falling/r3/p5220", 0xb456184e8af67e85),
    ("kv4/falling/r1/p5732", 0xd14dfcc3f9eafb89),
    ("kv4/falling/r3/p5732", 0x7a7c3502d992c955),
    ("kv4/falling/r1/p6244", 0xb452571d41a88b4d),
    ("kv4/falling/r3/p6244", 0xc176969e5183b4a9),
    ("kv4/falling/r1/p6756", 0xd93f6137d0bb2d2d),
    ("kv4/falling/r3/p6756", 0x0f1181d167f00ac9),
    ("kv4/falling/r1/p7268", 0x032f97a344e132f9),
    ("kv4/falling/r3/p7268", 0xd8a7a11e2b2a0445),
    ("kv4/falling/r1/p7780", 0xdcebc0a66993a1bd),
    ("kv4/falling/r3/p7780", 0x68876f990222a909),
    ("kv4/falling/r1/p8292", 0x164efa65c9a65331),
    ("kv4/falling/r3/p8292", 0x59c5e56ac2c6f23d),
    ("kv4/falling/r1/p61028", 0x4dc2a5efa05c9765),
    ("kv4/falling/r3/p61028", 0xccde4507b9f5c005),
    ("kv4/falling/r1/p61540", 0x78a22da690d0f17d),
    ("kv4/falling/r3/p61540", 0x86d2376d1d6f710d),
    ("kv4/falling/r1/p62052", 0xd20be325bbbb1945),
    ("kv4/falling/r3/p62052", 0x925ae748be7206d9),
    ("kv4/falling/r1/p62564", 0x288e37576d868d49),
    ("kv4/falling/r3/p62564", 0x05a8fb022e9b3c71),
    ("kv4/falling/r1/p63076", 0xf96e4df2ae260e75),
    ("kv4/falling/r3/p63076", 0x6a01321d58745181),
    ("kv4/falling/r1/p63588", 0x0b3e227ce94a4331),
    ("kv4/falling/r3/p63588", 0x78348260cc712245),
    ("kv4/falling/r1/p64100", 0xb3c006053ecbb9f9),
    ("kv4/falling/r3/p64100", 0x01c9958cc0c64009),
    ("kv4/falling/r1/p64612", 0x5d341d8c050e8db1),
    ("kv4/falling/r3/p64612", 0x258f9809d81b0d65),
    ("kv4/falling/r1/p65124", 0xeda4d676f97ead05),
    ("kv4/falling/r3/p65124", 0x86ed32650a634e39),
    ("kv4/falling/r1/p127076", 0xa3c88e79bb221685),
    ("kv4/falling/r3/p127076", 0xb61d1f9076e7378d),
    ("kv4/falling/r1/p127588", 0x905350931eb6ea3d),
    ("kv4/falling/r3/p127588", 0x3781acf8b8de9369),
    ("kv4/falling/r1/p128100", 0xa61b73c1b9c9be81),
    ("kv4/falling/r3/p128100", 0xd8060e05ad292465),
    ("kv4/falling/r1/p128612", 0xb79e65f5e0001c35),
    ("kv4/falling/r3/p128612", 0xdd7b8a08141515f5),
    ("kv4/falling/r1/p129124", 0x4e2a1026228051a1),
    ("kv4/falling/r3/p129124", 0x2ffa8cdf0d5c2865),
    ("kv4/falling/r1/p129636", 0x3c688ad22105cd8d),
    ("kv4/falling/r3/p129636", 0x7ea90efae20161a9),
    ("kv4/falling/r1/p130148", 0x0cf5aaa35c4f1d95),
    ("kv4/falling/r3/p130148", 0x60b4001ce51fd181),
    ("kv4/falling/r1/p130660", 0x83b67ba30741693d),
    ("kv4/falling/r3/p130660", 0xddd9bdf6ccc582f9),
    ("kv4/falling/r1/p131172", 0xa2d22abef692e3c1),
    ("kv4/falling/r3/p131172", 0xe6f03e81021470bd),
    ("kv4/falling/r1/p132196", 0x249ae5c4b8132ffd),
    ("kv4/falling/r3/p132196", 0x1c611a7ab3552265),
    ("kv4/falling/r1/p133220", 0xb2bb73acbd689675),
    ("kv4/falling/r3/p133220", 0xbba14720ee6f567d),
    ("kv4/falling/r1/p134244", 0x47784bc46e42c36d),
    ("kv4/falling/r3/p134244", 0x51b624708f410cbd),
    ("kv4/falling/r1/p135268", 0xb215f04b412f3859),
    ("kv4/falling/r3/p135268", 0xc890c30d2095e0ed),
    ("kv4/falling/r1/p136292", 0x8683a394a600c035),
    ("kv4/falling/r3/p136292", 0xecdcbbafe9334ff9),
    ("kv4/falling/r1/p137316", 0x60be029398939045),
    ("kv4/falling/r3/p137316", 0xb0260a4396b4b2fd),
    ("kv4/falling/r1/p138340", 0x2c0559631ccdbcc5),
    ("kv4/falling/r3/p138340", 0x4c8162c47d6f72b9),
    ("kv4/falling/r1/p203876", 0xdf4481f8ea232291),
    ("kv4/falling/r3/p203876", 0x0461ce2ca5beec99),
    ("kv4/falling/r3/p511", 0x6a681801e4e8795d),
    ("kv4/falling/r3/p65534", 0xc9aa3f4852a00f1d),
    ("kv4/falling/r3/p131070", 0xcfe77b7d0a065f79),
    ("kv4/falling/r3/p204798", 0xbf8a8ac471bb1821),
];

/// Every T2b case's name and digest, on both geometries; the digests must be distinct.
fn fold_digests() -> Vec<(String, u64)> {
    let mut all = Vec::new();
    for geometry in [Geometry::PAIR, Geometry::CARD] {
        let mut world = World::new(geometry, POSITIONS_MOST, 1);
        for corpus in FOLD_CORPORA {
            world.fill(corpus);
            let mut cases: Vec<(String, SeatRun)> = Vec::new();
            for first in fold_firsts() {
                for rows in [1, 3] {
                    cases.push((
                        format!("r{rows}/p{first}"),
                        SeatRun {
                            seat: 0,
                            first,
                            rows,
                        },
                    ));
                }
            }
            for first in FOLD_STRADDLES {
                cases.push((
                    format!("r3/p{first}"),
                    SeatRun {
                        seat: 0,
                        first,
                        rows: 3,
                    },
                ));
            }
            for (case, run) in cases {
                let name = format!("kv{}/{}/{case}", geometry.kv_heads, corpus.name());
                let answer = world.attend(&[run]);
                let mut hash = FNV_OFFSET;
                for (row, values) in answer.iter().enumerate() {
                    assert!(
                        values.iter().all(|value| value.is_finite()),
                        "{name}: row {row} is not finite"
                    );
                    for value in values {
                        fnv(&mut hash, &value.to_le_bytes());
                    }
                }
                all.push((name, hash));
            }
        }
    }
    let mut seen = HashMap::new();
    for (name, hash) in &all {
        if let Some(other) = seen.insert(*hash, name) {
            panic!("{name} and {other} have one digest {hash:#018x}");
        }
    }
    all
}

/// **T2b, capture: prints the fold's digests as the table [`EXPECTED_FOLD_DIGESTS`] takes**, to fill
/// it once after an owner-approved numerics change; otherwise only to show a moved case.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn fp8_fold_prints_its_digests() {
    let all = fold_digests();
    println!("const EXPECTED_FOLD_DIGESTS: &[(&str, u64)] = &[");
    for (name, hash) in &all {
        println!("    (\"{name}\", {hash:#018x}),");
    }
    println!("];");
    println!("fp8-fold-digests cases={}", all.len());
}

/// **T2b: `AttentionFp8Fold` answers its frozen digests** at every remainder of its loops, every
/// case of [`EXPECTED_FOLD_DIGESTS`] and no case missing from it.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn fp8_fold_answers_its_frozen_digests() {
    assert!(
        !EXPECTED_FOLD_DIGESTS.is_empty(),
        "digests not captured: run fp8_fold_prints_its_digests on the card and paste its table into EXPECTED_FOLD_DIGESTS"
    );
    let all = fold_digests();
    let expected: HashMap<&str, u64> = EXPECTED_FOLD_DIGESTS.iter().copied().collect();
    let mut moved = Vec::new();
    for (name, hash) in &all {
        match expected.get(name.as_str()) {
            Some(frozen) if frozen == hash => {}
            Some(frozen) => moved.push(format!("{name}: {hash:#018x}, frozen {frozen:#018x}")),
            None => moved.push(format!("{name}: {hash:#018x}, not in the table")),
        }
    }
    assert!(moved.is_empty(), "digests moved:\n{}", moved.join("\n"));
    assert_eq!(
        all.len(),
        EXPECTED_FOLD_DIGESTS.len(),
        "the table and the cases differ in number"
    );
}

// ---- T7: every record finite and inside its values' range ----------------------------------

/// The largest magnitude a value of the FP8 cache takes where the attention's weight operand is
/// finite: the weight of a slice's largest score is one, it enters the half-precision operand as
/// `value scale · 2^12`, so a finite operand bounds the scale by `65,504 / 4,096` and a value by that
/// times E4M3's 448.
const VALUE_MOST: f64 = 65_504.0 / 4_096.0 * 448.0;
/// T7's sweep: rows and first positions of every corpus of T2.
const RECORD_ROWS: [usize; 3] = [1, 8, 64];
const RECORD_POSITIONS: [usize; 4] = [513, 4_100, 65_536, 204_800];

/// The value of a half-precision record element.
fn half(bits: u16) -> f64 {
    let magnitude = f64::from(bits & 0x3ff);
    let exponent = i32::from((bits >> 10) & 0x1f);
    let value = if exponent == 0 {
        magnitude * 2f64.powi(-24)
    } else {
        (1024.0 + magnitude) * 2f64.powi(exponent - 25)
    };
    if bits & 0x8000 == 0 { value } else { -value }
}

/// **T7: every slice's half-precision record is finite and inside its values' range** (lever H):
/// on both geometries, every corpus of T2, runs of 1, 8 and 64 rows from 513 to 204,800 positions,
/// every reached maximum and total is a finite single-precision value and every visited record
/// element is a finite half no larger in magnitude than [`VALUE_MOST`] (a record is the slice's
/// accumulator over its total, a softmax average of its values, within two roundings of half
/// precision). The half-precision subnormals and zeros among them are counted and printed.
///
/// Needs: one free card and 1.1 GB of device memory (the pool on one card's geometry).
///
/// **Mutation.** Keep the weights' `2^12` in the record, or divide by the slice's maximum instead
/// of its total: records leave the range or saturate at 65,504.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn fp8_attention_records_are_finite_and_inside_their_values_range() {
    for geometry in [Geometry::PAIR, Geometry::CARD] {
        let kv = geometry.kv_heads;
        let mut world = World::new(geometry, POSITIONS_MOST, 1);
        for corpus in Corpus::ALL {
            world.fill(corpus);
            for rows in RECORD_ROWS {
                for first in RECORD_POSITIONS {
                    let runs = [SeatRun {
                        seat: 0,
                        first,
                        rows,
                    }];
                    world.attend(&runs);
                    let (mut elements, mut subnormal, mut zero) = (0usize, 0usize, 0usize);
                    let mut largest = 0f64;
                    world.visit_partials(&runs, |row, head, slice, _, record| {
                        for pair in record.map_or(&[][..], |record| record.as_chunks::<2>().0) {
                            let bits = u16::from_le_bytes(*pair);
                            let value = half(bits);
                            assert!(
                                value.abs() <= VALUE_MOST,
                                "kv{kv} {} r{rows} p{first}: row {row} head {head} slice {slice} \
                                 holds {value}",
                                corpus.name()
                            );
                            largest = largest.max(value.abs());
                            elements += 1;
                            subnormal += usize::from(bits & 0x7c00 == 0 && bits & 0x3ff != 0);
                            zero += usize::from(bits & 0x7fff == 0);
                        }
                    });
                    println!(
                        "fp8-t7 kv={kv} corpus={} rows={rows} first={first} elements={elements} zero={zero} subnormal={subnormal} largest={largest:e}",
                        corpus.name()
                    );
                }
            }
        }
    }
}

// ---- T8: a NaN key reaches every row that attends it -----------------------------------------

/// Positions T8's pools hold.
const NAN_POSITIONS: usize = 4_096;

/// **T8: a NaN score makes its row NaN and nothing else** (the NaN rule: a NaN propagates to the
/// no-token pick). Seat zero's key codes are made E4M3 NaN (`0x7f`) at one key head: one key of the
/// first tile, a whole first tile (every score of the tile NaN, so the tile's maximum is a NaN and
/// the rescale factor takes the clamp at 64 before its exponential), and a whole tile of a later slice
/// (the fold over slices). Every query head of that key head whose row reaches a poisoned position
/// answers a NaN in every element; every other head, and every row that stops before the poison,
/// keeps the clean pool's bits. Single steps and a verify run, on the pair's geometry and one card's.
///
/// **Mutation caught:** a factor or a fold weight that takes a NaN maximum to a finite number while
/// the scores it scales are dropped (the row finite), or a NaN that reaches another key head's rows.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn fp8_attention_carries_a_nan_key_to_its_rows() {
    let runs = [
        SeatRun {
            seat: 0,
            first: 0,
            rows: 1,
        },
        SeatRun {
            seat: 0,
            first: 15,
            rows: 1,
        },
        SeatRun {
            seat: 0,
            first: 16,
            rows: 1,
        },
        SeatRun {
            seat: 0,
            first: 700,
            rows: 1,
        },
        SeatRun {
            seat: 0,
            first: 1_030,
            rows: 1,
        },
        SeatRun {
            seat: 0,
            first: 1_039,
            rows: 1,
        },
        SeatRun {
            seat: 0,
            first: 2_000,
            rows: 1,
        },
        SeatRun {
            seat: 0,
            first: 4_000,
            rows: 1,
        },
        SeatRun {
            seat: 0,
            first: 1_028,
            rows: 16,
        },
    ];
    for geometry in [Geometry::PAIR, Geometry::CARD] {
        let kv = geometry.kv_heads;
        let mut world = World::new(geometry, NAN_POSITIONS, 1);
        world.fill(Corpus::Random);
        let clean: Vec<Vec<Vec<f32>>> = runs.iter().map(|run| world.attend(&[*run])).collect();
        // (label, key head, poisoned positions)
        let cases: [(&str, usize, std::ops::Range<usize>); 3] = [
            ("one key of the first tile", kv - 1, 0..1),
            ("the whole first tile", kv - 1, 0..16),
            ("a whole tile of a later slice", 0, 1_024..1_040),
        ];
        for (label, head, poisoned) in cases {
            world.fill(Corpus::Random);
            let bytes = geometry.block_bytes();
            for position in poisoned.clone() {
                let at = (position / 16) * bytes + geometry.key_code(position % 16, head, 3);
                world.pools[0].keys.write(at, &[0x7f]).expect("a NaN code");
            }
            for (run, clean) in runs.iter().zip(&clean) {
                let answer = world.attend(&[*run]);
                for (offset, (got, clean)) in answer.iter().zip(clean).enumerate() {
                    let position = run.first + offset;
                    for query_head in 0..geometry.heads() {
                        let span = query_head * HEAD_DIM..(query_head + 1) * HEAD_DIM;
                        let reached = query_head / FP8_GROUP == head && position >= poisoned.start;
                        let where_ =
                            format!("kv{kv} {label}: position {position} head {query_head}");
                        if reached {
                            assert!(
                                got[span].iter().all(|value| value.is_nan()),
                                "{where_} reaches a NaN key and holds a number"
                            );
                        } else {
                            assert_eq!(
                                differing(&got[span.clone()], &clean[span]),
                                0,
                                "{where_} reaches no NaN and moved"
                            );
                        }
                    }
                }
            }
            println!("fp8-t8 kv={kv} {label}: ok");
        }
    }
}

// ---- T6: the kernel's price at long context (diagnostic) ---------------------------------------

/// The harness's cells and repetitions: a run of `rows` rows whose last row stands at `context - 1`
/// (the run attends `context` positions), over `layers` chained layers of distinct pools, best of
/// `submissions` after one warm submission.
#[derive(Clone, Copy, Debug)]
struct CostPlan {
    rows: &'static [usize],
    contexts: &'static [usize],
    layers: usize,
    submissions: usize,
}

const COST: CostPlan = CostPlan {
    rows: &[1, 8, 16, 32],
    contexts: &[8_192, 32_768, 65_536, 131_072, 131_328, 153_600, 204_800],
    layers: 16,
    submissions: 5,
};

fn best_of(world: &mut World, plan: &[Dispatch], submissions: usize) -> Duration {
    world.runner.submit(plan).expect("the plan runs");
    (0..submissions)
        .map(|_| world.runner.submit(plan).expect("the plan runs"))
        .min()
        .unwrap_or(Duration::MAX)
}

/// **T6 (diagnostic): what `AttentionFp8` and its fold cost** at 1, 8, 16 and 32 rows and contexts
/// from 8,192 to 204,800 on the pair's geometry (the last row's slices and slice length printed, as
/// the split rule cuts them): the wall time of one submission of sixteen chained
/// layers (each its own pool), best of five, for the attention and fold priced as a pair and for
/// the attention alone; the fold is their difference. Labelled diagnostic, not a gate result.
///
/// Needs: one free card and 3.7 GB of device memory.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn fp8_attention_cost_at_long_context() {
    let geometry = Geometry::PAIR;
    let positions = COST.contexts.iter().copied().max().unwrap_or(0);
    let mut world = World::new(geometry, positions, COST.layers);
    world.fill(Corpus::Random);
    for &context in COST.contexts {
        for &rows in COST.rows {
            let seat_runs = [SeatRun {
                seat: 1,
                first: context - rows,
                rows,
            }];
            world.write_queries(&seat_runs);
            let runs = world.runs(&seat_runs);
            let layers: Vec<Vec<Dispatch>> = world
                .pools
                .iter()
                .map(|pool| world.plan_of(pool, &runs, rows))
                .collect();
            let pair: Vec<Dispatch> = layers.iter().flatten().cloned().collect();
            let attention: Vec<Dispatch> = layers
                .iter()
                .flatten()
                .filter(|dispatch| dispatch.program != Program::AttentionFp8Fold)
                .cloned()
                .collect();
            let pair_time = best_of(&mut world, &pair, COST.submissions);
            let attention_time = best_of(&mut world, &attention, COST.submissions);
            let ms = |time: Duration| time.as_secs_f64() * 1e3;
            let per_layer = |time: Duration| time.as_secs_f64() * 1e6 / COST.layers as f64;
            println!(
                "fp8-attention-cost kv={} rows={rows} context={context} layers={} pair_ms={:.3} attention_ms={:.3} fold_ms={:.3} pair_us_a_layer={:.1} attention_us_a_layer={:.1} slices={} slice_positions={}",
                geometry.kv_heads,
                COST.layers,
                ms(pair_time),
                ms(attention_time),
                ms(pair_time) - ms(attention_time),
                per_layer(pair_time),
                per_layer(attention_time),
                fp8_row_slices(context, geometry.kv_heads),
                1usize << fp8_row_shift(context, geometry.kv_heads),
            );
        }
    }
}

/// **T6b (diagnostic): what lever B's workgroup width costs** at the verify widths of a DSpine round
/// (16 rows), a DFlash round (8) and a lookup round (32), around the 128K cell's lengths: the same
/// sixteen chained layers as T6, the attention and its fold priced with one workgroup for runs of at
/// most four tiles (the rule before window a49-verify) and of at most six (`fp8_dispatches_at`), and
/// a 12-row run (five tiles). Labelled diagnostic, not a gate result.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn fp8_attention_cost_by_workgroup_width() {
    let geometry = Geometry::PAIR;
    let contexts = [65_536usize, 131_072, 131_328];
    let positions = contexts.iter().copied().max().unwrap_or(0);
    let mut world = World::new(geometry, positions, COST.layers);
    world.fill(Corpus::Random);
    for &context in &contexts {
        for rows in [8usize, 12, 16, 32] {
            let seat_runs = [SeatRun {
                seat: 1,
                first: context - rows,
                rows,
            }];
            world.write_queries(&seat_runs);
            let runs = world.runs(&seat_runs);
            for most in [4usize, 6] {
                let pair: Vec<Dispatch> = world
                    .pools
                    .iter()
                    .flat_map(|pool| world.plan_with(pool, &runs, rows, most))
                    .collect();
                let attention: Vec<Dispatch> = pair
                    .iter()
                    .filter(|dispatch| dispatch.program != Program::AttentionFp8Fold)
                    .cloned()
                    .collect();
                let pair_time = best_of(&mut world, &pair, COST.submissions);
                let attention_time = best_of(&mut world, &attention, COST.submissions);
                let ms = |time: Duration| time.as_secs_f64() * 1e3;
                println!(
                    "fp8-attention-width rows={rows} context={context} most={most} program={:?} workgroups={} pair_ms={:.3} attention_ms={:.3} fold_ms={:.3}",
                    pair[0].program,
                    pair[0].workgroups,
                    ms(pair_time),
                    ms(attention_time),
                    ms(pair_time) - ms(attention_time),
                );
            }
        }
    }
}

// ---- T8: a dispatch over a span of slices leaves the whole dispatch's records -------------------

/// **T8: one attention dispatch over slices `[0, n)` and the same dispatch cut into spans leave the
/// same partials and the same attended rows, bit for bit** (the first-slice argument, the streamed
/// ring's span unit: a ring span is a run of slices dispatched with its own keys, values and
/// block-table row). Cases: single steps and verify runs (the one-wave and lever B's shared
/// programs) at lengths of one to several slices, a run whose rows straddle the doubling of the
/// slice (65,536 on one card's four key heads, 131,072 on the pair's two); each part's slices cut
/// at one place (every place for the short rows, a few for the long), into three spans, and one
/// slice at a time. The pools are the same in both submissions; only the grid and the argument
/// differ.
///
/// **Mutation.** Ignore the first-slice word, or add it twice: the spans' records land on the wrong
/// slices and the fold reads stale ones.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn fp8_attention_spans_leave_the_whole_dispatchs_records() {
    // (seat, first position, rows) per geometry
    type Cases = [(Geometry, &'static [(usize, usize, usize)]); 2];
    let cases: Cases = [
        (
            Geometry::CARD,
            &[
                (0, 700, 1),
                (1, 2_500, 1),
                (2, 1_000, 16),
                (1, 8_190, 5),
                (0, 65_533, 5),
                (2, 65_520, 40),
                (3, 120_000, 8),
            ],
        ),
        (
            Geometry::PAIR,
            &[
                (0, 2_047, 1),
                (1, 3_000, 9),
                (2, 131_069, 5),
                (0, 131_060, 24),
                (1, 204_790, 1),
            ],
        ),
    ];
    let mut checked = 0;
    for (geometry, runs) in cases {
        let mut world = World::new(geometry, POSITIONS_MOST, 1);
        world.fill(Corpus::Random);
        for &(seat, first, rows) in runs {
            let seat_runs = [SeatRun { seat, first, rows }];
            let rows = world.write_queries(&seat_runs);
            let attended = world.runs(&seat_runs);
            let whole = world.plan_of(&world.pools[0], &attended, rows);
            world.runner.submit(&whole).expect("the whole plan runs");
            let width = geometry.row_floats();
            let reference = world.attended.read_f32(0, rows * width).expect("read");
            let mut reference_hash = FNV_OFFSET;
            world.hash_partials(&seat_runs, &mut reference_hash);
            let widest = whole
                .iter()
                .filter(|dispatch| dispatch.program != Program::AttentionFp8Fold)
                .map(span_slices)
                .max()
                .unwrap_or(1);
            // cut places of every part's dispatch: one cut at a few places, three spans, singles
            let mut cuts: Vec<Vec<usize>> = Vec::new();
            for at in [1, widest / 3, widest / 2, widest.saturating_sub(1)] {
                if at > 0 && at < widest {
                    cuts.push(vec![at]);
                }
            }
            if widest >= 3 {
                cuts.push(vec![widest / 3, 2 * widest / 3]);
            }
            if widest <= 40 {
                cuts.push((1..widest).collect());
            }
            for cut in cuts {
                let mut plan = Vec::new();
                for dispatch in &whole {
                    if dispatch.program == Program::AttentionFp8Fold {
                        plan.push(dispatch.clone());
                        continue;
                    }
                    let slices = span_slices(dispatch);
                    let mut from = 0;
                    let mut places: Vec<usize> =
                        cut.iter().copied().filter(|at| *at < slices).collect();
                    places.push(slices);
                    for to in places {
                        if to > from {
                            let mut span = fp8_attention_span(dispatch, slices, from, to - from);
                            span.barrier = dispatch.barrier && from == 0;
                            plan.push(span);
                        }
                        from = to;
                    }
                }
                // scribble over the records so a span that does not write its own is caught
                let stale = vec![0xa5u8; 4096];
                world.accumulators.write(0, &stale).expect("stale sums");
                world.maxima.write(0, &stale).expect("stale maxima");
                world.runner.submit(&plan).expect("the cut plan runs");
                let got = world.attended.read_f32(0, rows * width).expect("read");
                let label = format!(
                    "kv{} seat {seat} run of {rows} from {first}, cut at {cut:?}",
                    geometry.kv_heads
                );
                let count = differing(&got, &reference);
                assert_eq!(count, 0, "{label}: {count} attended elements differ");
                let mut hash = FNV_OFFSET;
                world.hash_partials(&seat_runs, &mut hash);
                assert_eq!(hash, reference_hash, "{label}: the partials differ");
                checked += 1;
            }
        }
    }
    println!("fp8-attention-spans checked={checked}");
    assert!(checked > 0);
}

/// The slices an attention dispatch of [`fp8_dispatches`] covers: its run's end over its slice.
fn span_slices(dispatch: &Dispatch) -> usize {
    let argument = |offset: usize| {
        dispatch
            .arguments
            .iter()
            .find(|(at, _)| *at == offset)
            .map_or(0, |(_, value)| *value as usize)
    };
    (argument(48) + argument(56)).div_ceil(1 << argument(84))
}

// ---- T9: how much of a streamed step's copy the attention hides ---------------------------------

/// **T9 (diagnostic): the streamed ring's copy beside the attention it feeds** (card test (b) of the
/// memory plan, before the engine hookup). Sixteen chained layers of one card's single step at 131,072
/// positions (each its own pool) are the attention queue; the copy queue, a second runner on the card,
/// fetches from registered user pages the oldest `fraction` of every layer's keys and values (what the
/// ring stages a step) into a ring buffer, in the layers' order. Printed for each fraction: the
/// attention alone, the fetch alone, both together on the two queues, the bytes and rates, and the
/// fraction of the fetch hidden, `(attention + fetch - together) / fetch`. No recurrent layer runs
/// between the attention layers here, so this is the least the hiding is: the engine's three
/// recurrent layers between two attention layers add their time. Labelled diagnostic, not a gate
/// result.
///
/// Needs: one free card, 4.8 GB of device memory, 2.3 GB of registered user pages.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn fp8_attention_hides_the_streamed_rings_copy() {
    use crate::memory::MemoryKind;
    let geometry = Geometry::CARD;
    let context = 131_072;
    let layers = 16;
    let mut world = World::new(geometry, context + 16, layers);
    world.fill(Corpus::Random);
    let seat_runs = [SeatRun {
        seat: 1,
        first: context - 1,
        rows: 1,
    }];
    world.write_queries(&seat_runs);
    let runs = world.runs(&seat_runs);
    let attention: Vec<Dispatch> = world
        .pools
        .iter()
        .flat_map(|pool| world.plan_of(pool, &runs, 1))
        .collect();
    let mut copier =
        DispatchRunner::open_unprobed_on(world.runner.context().clone()).expect("a second queue");
    let block_bytes = geometry.block_bytes();
    let layer_blocks = context / 16;
    let largest = layer_blocks * block_bytes;
    let (mut host, _) = MemoryBuffer::allocate_user_pages(
        world.runner.context(),
        largest as u64,
        MemoryKind::UserPages,
    )
    .expect("user pages");
    host.write(0, &vec![0x5au8; largest]).expect("host bytes");
    let ring = world
        .runner
        .allocate_device((2 * largest) as u64)
        .expect("ring");
    let wait = Duration::from_secs(60);
    let seconds = |started: std::time::Instant| started.elapsed().as_secs_f64();
    let attend_alone = (0..4)
        .map(|_| {
            let started = std::time::Instant::now();
            let submitted = world
                .runner
                .enqueue_linked(&attention, 0, &[], &[], true)
                .expect("attention");
            world.runner.wait_enqueued(submitted, wait).expect("done");
            seconds(started)
        })
        .fold(f64::INFINITY, f64::min);
    for fraction in [0.25_f64, 0.5, 1.0] {
        let bytes = ((layer_blocks as f64 * fraction) as usize * block_bytes).next_multiple_of(16);
        let fetch: Vec<Dispatch> = (0..layers)
            .flat_map(|layer| {
                [0, 1].map(|half| {
                    let mut copy = crate::kernels::stage::copy_exact(
                        ring.va() + (half * largest) as u64,
                        host.va(),
                        bytes,
                    );
                    copy.barrier = layer == 0 && half == 0;
                    copy
                })
            })
            .collect();
        let total = (bytes * 2 * layers) as f64;
        let alone = (0..4)
            .map(|_| {
                let started = std::time::Instant::now();
                let submitted = copier
                    .enqueue_linked(&fetch, 0, &[], &[], true)
                    .expect("fetch");
                copier.wait_enqueued(submitted, wait).expect("done");
                seconds(started)
            })
            .fold(f64::INFINITY, f64::min);
        let together = (0..4)
            .map(|_| {
                let started = std::time::Instant::now();
                let fetched = copier
                    .enqueue_linked(&fetch, 0, &[], &[], true)
                    .expect("fetch");
                let attended = world
                    .runner
                    .enqueue_linked(&attention, 0, &[], &[], true)
                    .expect("attention");
                world.runner.wait_enqueued(attended, wait).expect("done");
                copier.wait_enqueued(fetched, wait).expect("done");
                seconds(started)
            })
            .fold(f64::INFINITY, f64::min);
        let hidden = ((attend_alone + alone - together) / alone).clamp(0.0, 1.0);
        println!(
            "ring-hidden context={context} layers={layers} fraction={fraction} bytes={total:.0} attention_s={attend_alone:.5} fetch_s={alone:.5} fetch_gb_s={:.1} together_s={together:.5} hidden_fraction={hidden:.3}",
            total / alone / 1e9
        );
    }
}

/// **T9b (diagnostic): T9's fetch on an SDMA queue** instead of a copy kernel on the compute units:
/// the same sixteen layers of attention, the same bytes (the oldest `fraction` of every layer's keys
/// and values, from registered user pages into a ring buffer), copied by linear-copy packets on a
/// DMA engine. Printed like T9: attention alone, fetch alone, together, and the fraction hidden.
/// Labelled diagnostic, not a gate result.
#[test]
#[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
fn fp8_attention_hides_an_sdma_fetch() {
    use crate::memory::MemoryKind;
    use crate::queue::sdma::{SdmaQueue, copy_linear};
    let geometry = Geometry::CARD;
    let context = 131_072;
    let layers = 16;
    let mut world = World::new(geometry, context + 16, layers);
    world.fill(Corpus::Random);
    let seat_runs = [SeatRun {
        seat: 1,
        first: context - 1,
        rows: 1,
    }];
    world.write_queries(&seat_runs);
    let runs = world.runs(&seat_runs);
    let attention: Vec<Dispatch> = world
        .pools
        .iter()
        .flat_map(|pool| world.plan_of(pool, &runs, 1))
        .collect();
    let mut sdma = SdmaQueue::create(world.runner.context()).expect("an SDMA queue");
    let block_bytes = geometry.block_bytes();
    let layer_blocks = context / 16;
    let largest = layer_blocks * block_bytes;
    let (mut host, _) = MemoryBuffer::allocate_user_pages(
        world.runner.context(),
        largest as u64,
        MemoryKind::UserPages,
    )
    .expect("user pages");
    host.write(0, &vec![0x5au8; largest]).expect("host bytes");
    let ring = world
        .runner
        .allocate_device((2 * largest) as u64)
        .expect("ring");
    let wait = Duration::from_secs(60);
    let seconds = |started: std::time::Instant| started.elapsed().as_secs_f64();
    let attend_alone = (0..4)
        .map(|_| {
            let started = std::time::Instant::now();
            let submitted = world
                .runner
                .enqueue_linked(&attention, 0, &[], &[], true)
                .expect("attention");
            world.runner.wait_enqueued(submitted, wait).expect("done");
            seconds(started)
        })
        .fold(f64::INFINITY, f64::min);
    for fraction in [0.25_f64, 0.5, 1.0] {
        let bytes = ((layer_blocks as f64 * fraction) as usize * block_bytes).next_multiple_of(16);
        let mut packets = Vec::new();
        for _ in 0..layers {
            for half in 0..2 {
                packets.extend(
                    copy_linear(ring.va() + (half * largest) as u64, host.va(), bytes)
                        .expect("a copy packet"),
                );
            }
        }
        let total = (bytes * 2 * layers) as f64;
        let alone = (0..4)
            .map(|_| {
                let started = std::time::Instant::now();
                let at = sdma.submit(&packets).expect("fetch");
                sdma.wait(at, wait).expect("done");
                seconds(started)
            })
            .fold(f64::INFINITY, f64::min);
        let together = (0..4)
            .map(|_| {
                let started = std::time::Instant::now();
                let at = sdma.submit(&packets).expect("fetch");
                let attended = world
                    .runner
                    .enqueue_linked(&attention, 0, &[], &[], true)
                    .expect("attention");
                world.runner.wait_enqueued(attended, wait).expect("done");
                sdma.wait(at, wait).expect("done");
                seconds(started)
            })
            .fold(f64::INFINITY, f64::min);
        let hidden = ((attend_alone + alone - together) / alone).clamp(0.0, 1.0);
        println!(
            "ring-hidden-sdma context={context} layers={layers} fraction={fraction} bytes={total:.0} attention_s={attend_alone:.5} fetch_s={alone:.5} fetch_gb_s={:.1} together_s={together:.5} hidden_fraction={hidden:.3}",
            total / alone / 1e9
        );
    }
}
