// =============================================================================
// File: verify_attention.rs
// Description: A dense verify pass's decode attention run on the card by itself, over caches this bench owns: the plan the engine builds, either road, against single steps of the same rows bit for bit, and priced over many layers' worth of cache.
// Example: VerifyAttentionBench::open(8, 4160, 128, 4)?.verify(&firsts, 16, AttentionRoad::Rows, 32)
// =============================================================================

//! **What this is for.** The multi-row attention ([`Program::AttentionDecodeRows`]) promises two
//! things, and both are properties of the stage alone: every row answers what the single step at
//! its position answers, bit for bit, and a seat's run of rows costs about what one row costs where
//! the stage is bound by reading the cache. This bench builds the attention plan through
//! [`decode_attention_plan`] — the function the engine's verify pass calls — over buffers it owns,
//! so what it checks and prices is the engine's own dispatch and not a copy of it.
//!
//! The caches are random halves, the queries and the appended projections random floats; the
//! rotary tables are real rotary coefficients. Nothing here is a model, and nothing here is a gate
//! result: the gate's numbers come down the serving path.
//!
//! **Many layers' worth of cache.** A step attends thirty-two layers, each over a cache of its own,
//! so a price taken over one layer's cache repeated would be a price of a cache the last level
//! already holds. The bench owns `layers` copies of the pool and walks them in turn.

use std::io;
use std::time::Duration;

use super::chunk::{
    ATTENTION_DECODE_SPLIT, AttentionRoad, BatchStream, DecodeAttentionAddresses, HIDDEN,
    KV_ELEMENTS, attention_slices, attention_split_scratch_bytes, decode_attention_plan,
};
use super::gemm::half_bits;
use super::program::Dispatch;
use super::program::Program;
use super::qwen::DispatchRunner;
use super::qwen::{ATTENTION_FOLD_OFFSET, ROW_ENTRY_BYTES, fold_arguments};
use super::schedule::{WideRowsFold, wide_rows_dispatches};
use crate::memory::MemoryBuffer;

/// Positions one block of the pool holds, which is what one entry of a block table addresses.
const BLOCK: usize = 16;
/// Query heads of the model this bench stands in for (`bielik-7b` and `bielik-11b`).
pub const QUERY_HEADS: usize = 32;
/// **The hybrid model's attention** (`qwen38-27b`'s sixteen attention layers): twenty-four query
/// heads of two hundred and fifty-six over four key heads — a cache row of the same 1 024 elements
/// as the dense model's, so one pool serves both.
pub const WIDE_HEADS: usize = 24;
const WIDE_KEY_HEADS: usize = 4;
const WIDE_HEAD: usize = 256;
const WIDE_ROW: usize = WIDE_HEADS * WIDE_HEAD;
const _: () = assert!(WIDE_KEY_HEADS * WIDE_HEAD == KV_ELEMENTS);
const _: () = assert!(WIDE_ROW >= HIDDEN, "a row buffer holds either model's row");

/// A small deterministic generator, so a run is reproducible from its seed.
struct Stir(u32);

impl Stir {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((self.0 >> 8) as f32 / 16_777_216.0 - 0.5) * 2.0
    }
}

/// **A dense verify pass's attention, on the card, over caches this bench owns.**
pub struct VerifyAttentionBench {
    runner: DispatchRunner,
    seats: usize,
    /// Pages one seat's row of the block table names.
    pages: usize,
    keys: Vec<MemoryBuffer>,
    values: Vec<MemoryBuffer>,
    table: MemoryBuffer,
    query: MemoryBuffer,
    attention: MemoryBuffer,
    key_stage: MemoryBuffer,
    value_stage: MemoryBuffer,
    positions: MemoryBuffer,
    scratch: MemoryBuffer,
    cosine: MemoryBuffer,
    sine: MemoryBuffer,
    /// The hybrid attention's row table and the slice buffers it names (one slice: never read).
    fold: MemoryBuffer,
    slices: MemoryBuffer,
    /// **A sliced head's buffers, a row's region each** (`wide_*_sliced`): every slice's
    /// accumulated row, its maximum and total, and a counter a head, laid as the engine lays them
    /// (`MAX_ATTENTION_SLICES` slices a row).
    slice_rows: MemoryBuffer,
    slice_pairs: MemoryBuffer,
    slice_counters: MemoryBuffer,
    rows: usize,
    /// Positions a slice walks where a sweep sets it; `None` cuts as the engine cuts
    /// ([`super::schedule::wide_row_slices`]).
    pub walk: Option<usize>,
}

/// The slices the bench's sliced rows may hold at most, the engine's `MAX_ATTENTION_SLICES`.
const WIDE_SLICES_MOST: usize = 32;
/// A row's region of each slice buffer.
const SLICE_ROW_BYTES: usize = WIDE_SLICES_MOST * WIDE_HEADS * WIDE_HEAD * 4;
const SLICE_PAIR_BYTES: usize = WIDE_SLICES_MOST * WIDE_HEADS * 2 * 4;
const SLICE_COUNTER_BYTES: usize = WIDE_HEADS * 4;

/// **How the hybrid engine cuts a row's head** (`ScheduleEngine::slices_for` and `write_fold`'s
/// positions to a slice): [`super::schedule::wide_row_slices`] of the row's reach, or a slice per
/// `walk` positions of it where a sweep names one, at most `WIDE_SLICES_MOST`, and the positions
/// to a slice rounded to eight.
fn wide_slicing(position: usize, walk: Option<usize>) -> (usize, usize) {
    let reach = position + 1;
    let slices = walk.map_or_else(
        || super::schedule::wide_row_slices(reach),
        |walk| (reach / walk).clamp(1, WIDE_SLICES_MOST),
    );
    (slices, reach.div_ceil(slices).next_multiple_of(8))
}

impl VerifyAttentionBench {
    /// `seats` regions of `positions` each, room for `rows` rows a pass, and `layers` copies of
    /// the pool. Opens the card: one bench a process.
    pub fn open(seats: usize, positions: usize, rows: usize, layers: usize) -> io::Result<Self> {
        if seats == 0 || positions == 0 || rows == 0 || layers == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a bench holds at least one seat, position, row and layer",
            ));
        }
        let runner = DispatchRunner::open_unprobed()?;
        let pages = positions.div_ceil(BLOCK);
        let pool = (seats * pages * BLOCK * KV_ELEMENTS * 2) as u64;
        let mut keys = Vec::with_capacity(layers);
        let mut values = Vec::with_capacity(layers);
        for _ in 0..layers {
            keys.push(runner.allocate_device(pool)?);
            values.push(runner.allocate_device(pool)?);
        }
        // **The block table is not the identity, and seats interleave.** Seat `s`'s page `i` is
        // physical block `i * seats + s`, so a kernel that computes where a block ought to be
        // rather than reading where it is answers from another seat's cache.
        let mut table = runner.allocate_device((seats * pages * 4) as u64)?;
        let mut entries = Vec::with_capacity(seats * pages * 4);
        for seat in 0..seats {
            for page in 0..pages {
                entries.extend_from_slice(&((page * seats + seat) as u32).to_le_bytes());
            }
        }
        table.write(0, &entries)?;
        let held = pages * BLOCK;
        let bench = Self {
            seats,
            pages,
            keys,
            values,
            table,
            query: runner.allocate_device((rows * WIDE_ROW * 4) as u64)?,
            attention: runner.allocate_device((rows * WIDE_ROW * 4) as u64)?,
            key_stage: runner.allocate_device((rows * KV_ELEMENTS * 4) as u64)?,
            value_stage: runner.allocate_device((rows * KV_ELEMENTS * 4) as u64)?,
            positions: runner.allocate_device((rows * 16) as u64)?,
            scratch: runner
                .allocate_device(rows as u64 * attention_split_scratch_bytes(QUERY_HEADS))?,
            cosine: runner.allocate_device((held * 64 * 4) as u64)?,
            sine: runner.allocate_device((held * 64 * 4) as u64)?,
            fold: runner.allocate_device((rows * ROW_ENTRY_BYTES) as u64)?,
            slices: runner.allocate_device(65_536)?,
            slice_rows: runner.allocate_device((rows * SLICE_ROW_BYTES) as u64)?,
            slice_pairs: runner.allocate_device((rows * SLICE_PAIR_BYTES) as u64)?,
            slice_counters: runner.allocate_device((rows * SLICE_COUNTER_BYTES) as u64)?,
            rows,
            walk: None,
            runner,
        };
        Ok(bench)
    }

    /// Fills every pool with random halves, every row's query and projections with random
    /// floats, and the rotary tables with the coefficients of base ten thousand.
    pub fn fill(&mut self, seed: u32) -> io::Result<()> {
        let mut stir = Stir(seed);
        let held = self.pages * BLOCK;
        let block_bytes = BLOCK * KV_ELEMENTS * 2;
        let mut block = vec![0u8; block_bytes];
        for layer in 0..self.keys.len() {
            for pool in [&mut self.keys[layer], &mut self.values[layer]] {
                for index in 0..self.seats * self.pages {
                    for pair in block.as_chunks_mut::<2>().0 {
                        pair.copy_from_slice(&half_bits(stir.unit()).to_le_bytes());
                    }
                    pool.write(index * block_bytes, &block)?;
                }
            }
        }
        let floats = |stir: &mut Stir, count: usize| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(count * 4);
            for _ in 0..count {
                bytes.extend_from_slice(&stir.unit().to_le_bytes());
            }
            bytes
        };
        self.query
            .write(0, &floats(&mut stir, self.rows * WIDE_ROW))?;
        self.key_stage
            .write(0, &floats(&mut stir, self.rows * KV_ELEMENTS))?;
        self.value_stage
            .write(0, &floats(&mut stir, self.rows * KV_ELEMENTS))?;
        let (mut cosine, mut sine) = (Vec::new(), Vec::new());
        for position in 0..held {
            for pair in 0..64 {
                let frequency = 10_000f64.powf(-(pair as f64) / 64.0);
                let angle = position as f64 * frequency;
                cosine.extend_from_slice(&(angle.cos() as f32).to_le_bytes());
                sine.extend_from_slice(&(angle.sin() as f32).to_le_bytes());
            }
        }
        self.cosine.write(0, &cosine)?;
        self.sine.write(0, &sine)
    }

    /// Writes row `row`'s record: where it stands, its region and its region's row of the table.
    fn place(&mut self, row: usize, stream: BatchStream) -> io::Result<()> {
        let mut record = Vec::with_capacity(16);
        record.extend_from_slice(&stream.position.to_le_bytes());
        record.extend_from_slice(&stream.region.to_le_bytes());
        let table_row = self.table.va() + (stream.region as usize * self.pages * 4) as u64;
        record.extend_from_slice(&table_row.to_le_bytes());
        self.positions.write(row * 16, &record)
    }

    /// The addresses of `layer`'s attention, offset to row `row` of every per-row buffer.
    fn addresses(&self, layer: usize, row: usize) -> DecodeAttentionAddresses {
        let rows = |width: usize| (row * width * 4) as u64;
        DecodeAttentionAddresses {
            attention: self.attention.va() + rows(HIDDEN),
            query: self.query.va() + rows(HIDDEN),
            keys: self.keys[layer % self.keys.len()].va(),
            values: self.values[layer % self.values.len()].va(),
            key_stage: self.key_stage.va() + rows(KV_ELEMENTS),
            value_stage: self.value_stage.va() + rows(KV_ELEMENTS),
            scratch: self.scratch.va() + row as u64 * attention_split_scratch_bytes(QUERY_HEADS),
            positions: self.positions.va() + (row * 16) as u64,
            cosine: self.cosine.va(),
            sine: self.sine.va(),
            heads: super::chunk::DenseHeads::WHOLE,
            cache: crate::kernels::catalogue::CacheStreams::HALF,
            spread: super::chunk::AttentionSpread::ByThePass,
        }
    }

    /// The rows of a pass: `run` consecutive positions from each seat's `first`, seat after seat.
    fn streams(&self, firsts: &[usize], run: usize) -> io::Result<Vec<BatchStream>> {
        if firsts.len() > self.seats || firsts.len() * run > self.rows {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a pass of more seats or rows than this bench holds",
            ));
        }
        let mut streams = Vec::with_capacity(firsts.len() * run);
        for (seat, first) in firsts.iter().enumerate() {
            if first + run > self.pages * BLOCK {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "a run past the positions a seat holds",
                ));
            }
            for step in 0..run {
                streams.push(BatchStream {
                    position: u32::try_from(first + step).map_err(io::Error::other)?,
                    region: u32::try_from(seat).map_err(io::Error::other)?,
                });
            }
        }
        Ok(streams)
    }

    fn submit(&mut self, plan: &[Dispatch]) -> io::Result<Duration> {
        self.runner.submit(plan)
    }

    /// **A pass's attention over `layers` layers**: the verify pass's plan when `verify`, the plain
    /// batched step's otherwise, `run` rows a seat. Answers the last layer's rows and the time.
    pub fn pass(
        &mut self,
        firsts: &[usize],
        run: usize,
        verify: bool,
        road: AttentionRoad,
        layers: usize,
    ) -> io::Result<(Vec<Vec<f32>>, Duration)> {
        let streams = self.streams(firsts, run)?;
        for (row, stream) in streams.iter().enumerate() {
            self.place(row, *stream)?;
        }
        let mut plan = Vec::new();
        for layer in 0..layers {
            plan.extend(decode_attention_plan(
                &streams,
                verify,
                road,
                |reach| attention_slices(reach, ATTENTION_DECODE_SPLIT),
                &self.addresses(layer, 0),
            )?);
        }
        self.attention.zero()?;
        let elapsed = self.submit(&plan)?;
        Ok((self.read_rows(streams.len())?, elapsed))
    }

    /// **The single steps of the same rows**, one after another: row `j` of seat `s` appends its
    /// key and value at its position and attends, as a decode step of that row alone does, over
    /// layer `layer`'s cache. Answers the rows in the pass's order.
    pub fn singles(
        &mut self,
        firsts: &[usize],
        run: usize,
        layer: usize,
    ) -> io::Result<Vec<Vec<f32>>> {
        let streams = self.streams(firsts, run)?;
        let mut rows = Vec::with_capacity(streams.len());
        self.attention.zero()?;
        for (row, stream) in streams.iter().enumerate() {
            self.place(row, *stream)?;
            let plan = decode_attention_plan(
                &[*stream],
                false,
                AttentionRoad::Fused,
                |reach| attention_slices(reach, ATTENTION_DECODE_SPLIT),
                &self.addresses(layer, row),
            )?;
            self.submit(&plan)?;
        }
        for row in self.read_rows(streams.len())? {
            rows.push(row);
        }
        Ok(rows)
    }

    fn read_rows(&self, count: usize) -> io::Result<Vec<Vec<f32>>> {
        let all = self.attention.read_f32(0, count * HIDDEN)?;
        Ok(all
            .as_chunks::<HIDDEN>()
            .0
            .iter()
            .map(|row| row.to_vec())
            .collect())
    }

    fn read_wide_rows(&self, count: usize) -> io::Result<Vec<Vec<f32>>> {
        let all = self.attention.read_f32(0, count * WIDE_ROW)?;
        Ok(all
            .as_chunks::<WIDE_ROW>()
            .0
            .iter()
            .map(|row| row.to_vec())
            .collect())
    }

    /// Where `stream`'s seat's row of the block table begins.
    fn table_row(&self, stream: BatchStream) -> u64 {
        self.table.va() + (stream.region as usize * self.pages * 4) as u64
    }

    /// **The hybrid engine's per-row attention dispatch for `row`**, unfolded: the arguments
    /// `qwen::attention_sliced_arguments` writes for a single step over `layer`, of one slice, or,
    /// when `sliced`, its head cut as the engine cuts it ([`wide_slicing`]): the row's own region of
    /// each slice buffer, its slices and positions to a slice, a workgroup a head and slice.
    fn wide_dispatch(
        &self,
        layer: usize,
        row: usize,
        stream: BatchStream,
        sliced: bool,
    ) -> Dispatch {
        let rows = (row * WIDE_ROW * 4) as u64;
        let reach = stream.position as usize + 1;
        let scale = 1.0 / (WIDE_HEAD as f32).sqrt();
        let (slices, per) = if sliced {
            wide_slicing(stream.position as usize, self.walk)
        } else {
            (1, reach.next_multiple_of(8))
        };
        let (slice_rows, slice_pairs, slice_counters) = if sliced {
            (
                self.slice_rows.va() + (row * SLICE_ROW_BYTES) as u64,
                self.slice_pairs.va() + (row * SLICE_PAIR_BYTES) as u64,
                self.slice_counters.va() + (row * SLICE_COUNTER_BYTES) as u64,
            )
        } else {
            (self.slices.va(), self.slices.va(), self.slices.va())
        };
        Dispatch {
            program: Program::AttentionWide,
            barrier: true,
            workgroups: (WIDE_HEADS * slices) as u32,
            arguments: vec![
                (0, self.attention.va() + rows),
                (8, self.query.va() + rows),
                (16, self.keys[layer % self.keys.len()].va()),
                (24, self.values[layer % self.values.len()].va()),
                (32, reach as u64),
                (36, WIDE_HEADS as u64),
                (40, (WIDE_HEADS / WIDE_KEY_HEADS) as u64),
                (44, KV_ELEMENTS as u64),
                (48, u64::from((scale * std::f32::consts::LOG2_E).to_bits())),
                (52, 0),
                (56, 0),
                (64, slice_rows),
                (72, slice_pairs),
                (80, slice_counters),
                (88, slices as u64),
                (92, per as u64),
                (112, self.table_row(stream)),
            ],
        }
    }

    /// **A hybrid verify pass's attention over `layers` layers**, `run` rows a seat: row zero's
    /// dispatch widened over every row by the row table, either as the wide attention's fold (a
    /// workgroup a row) or as [`wide_rows_dispatches`] (a workgroup a run). One slice a row, as
    /// the engine dispatches the second road only then.
    pub fn wide_pass(
        &mut self,
        firsts: &[usize],
        run: usize,
        road: AttentionRoad,
        layers: usize,
    ) -> io::Result<(Vec<Vec<f32>>, Duration)> {
        self.wide_pass_cut(firsts, run, road, layers, false)
    }

    /// **[`Self::wide_pass`] with every row's head cut as the engine cuts it** ([`wide_slicing`]),
    /// on the multi-row road: runs of a seat's rows of one slice count and positions to a slice, each
    /// row's slices folded by its own last slice. What a verify pass at a long context attends.
    pub fn wide_pass_sliced(
        &mut self,
        firsts: &[usize],
        run: usize,
        layers: usize,
    ) -> io::Result<(Vec<Vec<f32>>, Duration)> {
        self.wide_pass_cut(firsts, run, AttentionRoad::Rows, layers, true)
    }

    fn wide_pass_cut(
        &mut self,
        firsts: &[usize],
        run: usize,
        road: AttentionRoad,
        layers: usize,
        sliced: bool,
    ) -> io::Result<(Vec<Vec<f32>>, Duration)> {
        if sliced && road != AttentionRoad::Rows {
            return Err(io::Error::other(
                "a sliced pass is priced on the multi-row road",
            ));
        }
        let streams = self.streams(firsts, run)?;
        if streams.len() > self.rows {
            return Err(io::Error::other("a pass past the rows this bench holds"));
        }
        let first = streams[0];
        let mut raw = vec![0u8; streams.len() * ROW_ENTRY_BYTES];
        for (row, stream) in streams.iter().enumerate().skip(1) {
            let entry = &mut raw[row * ROW_ENTRY_BYTES..(row + 1) * ROW_ENTRY_BYTES];
            let mut set = |slot: usize, value: u64| {
                entry[slot * 8..slot * 8 + 8].copy_from_slice(&value.to_le_bytes());
            };
            let head_row = (row * WIDE_ROW * 4) as u64;
            set(0, head_row);
            set(1, head_row);
            set(7, u64::from(stream.position.wrapping_sub(first.position)));
            let cut = |stream: BatchStream| {
                if sliced {
                    let (slices, per) = wide_slicing(stream.position as usize, self.walk);
                    (slices as u64, per as u64)
                } else {
                    (1, (stream.position as u64 + 1).next_multiple_of(8))
                }
            };
            set(8, cut(*stream).1.wrapping_sub(cut(first).1));
            set(9, cut(*stream).0.wrapping_sub(cut(first).0));
            if sliced {
                set(4, (row * SLICE_ROW_BYTES) as u64);
                set(5, (row * SLICE_PAIR_BYTES) as u64);
                set(6, (row * SLICE_COUNTER_BYTES) as u64);
            }
            set(
                10,
                self.table_row(*stream).wrapping_sub(self.table_row(first)),
            );
        }
        self.fold.write(0, &raw)?;
        let shift = streams.len().next_power_of_two().trailing_zeros();
        let rows: Vec<(usize, usize)> = streams
            .iter()
            .map(|stream| (stream.region as usize, stream.position as usize))
            .collect();
        let mut plan = Vec::new();
        for layer in 0..layers {
            let mut attention = self.wide_dispatch(layer, 0, first, sliced);
            match road {
                AttentionRoad::Fused => {
                    attention.workgroups <<= shift;
                    attention.arguments.extend(fold_arguments(
                        ATTENTION_FOLD_OFFSET,
                        self.fold.va(),
                        shift,
                        streams.len(),
                    ));
                    plan.push(attention);
                }
                AttentionRoad::Rows => plan.extend(wide_rows_dispatches(
                    &attention,
                    WideRowsFold {
                        table: self.fold.va(),
                        shift,
                        rows: streams.len(),
                    },
                    &rows,
                    WIDE_HEADS,
                    |position: usize| {
                        if sliced {
                            wide_slicing(position, self.walk)
                        } else {
                            (1, (position + 1).next_multiple_of(8))
                        }
                    },
                )),
            }
        }
        self.attention.zero()?;
        let elapsed = self.submit(&plan)?;
        Ok((self.read_wide_rows(streams.len())?, elapsed))
    }

    /// **The single steps of the same rows**, each the hybrid engine's unfolded single-step
    /// attention at its own position, over `layer`'s cache.
    pub fn wide_singles(
        &mut self,
        firsts: &[usize],
        run: usize,
        layer: usize,
    ) -> io::Result<Vec<Vec<f32>>> {
        self.wide_singles_cut(firsts, run, layer, false)
    }

    /// [`Self::wide_singles`] with every row's head cut as the engine cuts it ([`wide_slicing`]).
    pub fn wide_singles_sliced(
        &mut self,
        firsts: &[usize],
        run: usize,
        layer: usize,
    ) -> io::Result<Vec<Vec<f32>>> {
        self.wide_singles_cut(firsts, run, layer, true)
    }

    /// **One decode row's attention over `layers` layers, timed** (a diagnostic): the row at `first` (its seat's
    /// position) cut as the engine cuts it ([`wide_slicing`]), one dispatch a layer over that layer's cache, all in one
    /// submission.
    pub fn wide_single_layers_timed(
        &mut self,
        first: usize,
        layers: usize,
    ) -> io::Result<Duration> {
        let streams = self.streams(&[first], 1)?;
        let plan: Vec<Dispatch> = (0..layers)
            .map(|layer| self.wide_dispatch(layer, 0, streams[0], true))
            .collect();
        self.submit(&plan)
    }

    fn wide_singles_cut(
        &mut self,
        firsts: &[usize],
        run: usize,
        layer: usize,
        sliced: bool,
    ) -> io::Result<Vec<Vec<f32>>> {
        let streams = self.streams(firsts, run)?;
        self.attention.zero()?;
        for (row, stream) in streams.iter().enumerate() {
            let plan = [self.wide_dispatch(layer, row, *stream, sliced)];
            self.submit(&plan)?;
        }
        self.read_wide_rows(streams.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn differing(a: &[f32], b: &[f32]) -> usize {
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
    }

    /// **Every row of a verify pass answers its single step bit for bit, on either road.**
    ///
    /// Four seats whose runs cover one slice, a run that crosses into two slices, four slices, and
    /// a run that crosses into four; run lengths that leave a short last run of a seat and that
    /// take a second merge round. The single steps run first and leave the cache as a decode step
    /// leaves it; the pass appends the same bytes again.
    #[test]
    #[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
    fn verify_rows_answer_their_single_steps_bit_for_bit() {
        let firsts = [200usize, 506, 1100, 1019];
        let mut bench = VerifyAttentionBench::open(4, 1200, 64, 1).expect("the card opens");
        bench.fill(7).expect("the bench fills");
        let mut equal = true;
        for run in [1usize, 2, 3, 4, 5, 7, 8, 16] {
            let singles = bench.singles(&firsts, run, 0).expect("single steps run");
            for road in [AttentionRoad::Fused, AttentionRoad::Rows] {
                let (rows, _) = bench
                    .pass(&firsts, run, true, road, 1)
                    .expect("the verify pass runs");
                let mut worst = 0;
                for (index, (row, single)) in rows.iter().zip(&singles).enumerate() {
                    let count = differing(row, single);
                    if count != 0 && std::env::var_os("TF_VERIFY_ATTENTION_DETAIL").is_some() {
                        let heads: Vec<usize> = (0..QUERY_HEADS)
                            .filter(|head| {
                                differing(
                                    &row[head * 128..head * 128 + 128],
                                    &single[head * 128..head * 128 + 128],
                                ) != 0
                            })
                            .collect();
                        println!(
                            "  row={index} differing={count} heads={heads:?} got={:?} want={:?}",
                            &row[..4],
                            &single[..4]
                        );
                    }
                    worst = worst.max(count);
                }
                println!("verify-attention run={run} road={road:?} worst_differing={worst}");
                equal &= worst == 0;
            }
        }
        assert!(equal, "a verify row differs from its single step");
    }

    /// **The last seat's rows at the end of its positions read nothing past the block table**
    /// (PM review M1). Geometries whose table is exactly a page — four seats of 4 096 positions and
    /// sixteen of 1 024 — with the last seat's run ending on its last position, so a partial turn's
    /// second bank stands past the seat; every row still answers its single step bit for bit.
    #[test]
    #[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
    fn the_last_seats_last_positions_stay_inside_the_table() {
        let mut equal = true;
        for (seats, positions) in [(4usize, 4_096usize), (16, 1_024)] {
            let mut bench =
                VerifyAttentionBench::open(seats, positions, seats * 8, 1).expect("the card opens");
            assert_eq!(bench.pages * BLOCK, positions);
            assert_eq!(
                bench.seats * bench.pages * 4 % 4_096,
                0,
                "the table ends on a page"
            );
            bench.fill(13).expect("the bench fills");
            for run in [2usize, 3, 4, 7, 8] {
                // every seat but the last a little earlier; the last ends on its last position
                let firsts: Vec<usize> = (0..seats)
                    .map(|seat| {
                        if seat + 1 == seats {
                            positions - run
                        } else {
                            positions / 2 + seat
                        }
                    })
                    .collect();
                let singles = bench.singles(&firsts, run, 0).expect("single steps run");
                let (rows, _) = bench
                    .pass(&firsts, run, true, AttentionRoad::Rows, 1)
                    .expect("the verify pass runs");
                let dense = rows
                    .iter()
                    .zip(&singles)
                    .map(|(row, single)| differing(row, single))
                    .max()
                    .unwrap_or(0);
                let singles = bench
                    .wide_singles(&firsts, run, 0)
                    .expect("single steps run");
                let (rows, _) = bench
                    .wide_pass(&firsts, run, AttentionRoad::Rows, 1)
                    .expect("the verify pass runs");
                let wide = rows
                    .iter()
                    .zip(&singles)
                    .map(|(row, single)| differing(row, single))
                    .max()
                    .unwrap_or(0);
                println!(
                    "table-edge seats={seats} positions={positions} run={run} \
                     dense_worst_differing={dense} wide_worst_differing={wide}"
                );
                equal &= dense == 0 && wide == 0;
            }
        }
        assert!(
            equal,
            "a row at the end of the last seat differs from its single step"
        );
    }

    /// **The hybrid engine's verify rows answer their single steps bit for bit, on either road**,
    /// over runs that leave a short last run of a seat.
    #[test]
    #[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
    fn wide_verify_rows_answer_their_single_steps_bit_for_bit() {
        let firsts = [200usize, 506, 1100, 1019];
        let mut bench = VerifyAttentionBench::open(4, 1200, 64, 1).expect("the card opens");
        bench.fill(5).expect("the bench fills");
        let mut equal = true;
        for run in [1usize, 2, 3, 4, 5, 7, 8, 16] {
            let singles = bench
                .wide_singles(&firsts, run, 0)
                .expect("single steps run");
            for road in [AttentionRoad::Fused, AttentionRoad::Rows] {
                let (rows, _) = bench
                    .wide_pass(&firsts, run, road, 1)
                    .expect("the verify pass runs");
                let worst = rows
                    .iter()
                    .zip(&singles)
                    .map(|(row, single)| differing(row, single))
                    .max()
                    .unwrap_or(0);
                println!("wide-attention run={run} road={road:?} worst_differing={worst}");
                equal &= worst == 0;
            }
        }
        assert!(equal, "a hybrid verify row differs from its single step");
    }

    /// **At a long context a hybrid verify row answers its single step bit for bit**, its head cut
    /// into slices as the engine cuts it (a slice per 4,096 positions, at most 32), over runs of one
    /// to sixteen rows cut into `AttentionWideRows`' runs: seats at 131K and 153.6K (32 slices), one
    /// whose runs cross from one slice into two at 8,192, and one at 8K (TF-P02-104 S4).
    #[test]
    #[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
    fn wide_verify_rows_answer_their_single_steps_at_a_long_context() {
        let firsts = [131_060usize, 153_590, 8_183, 8_000];
        let mut bench = VerifyAttentionBench::open(4, 153_632, 64, 1).expect("the card opens");
        bench.fill(11).expect("the bench fills");
        let mut equal = true;
        for run in [1usize, 2, 4, 5, 7, 8, 9, 16] {
            let singles = bench
                .wide_singles_sliced(&firsts, run, 0)
                .expect("single steps run");
            let (rows, elapsed) = bench
                .wide_pass_sliced(&firsts, run, 1)
                .expect("the verify pass runs");
            let worst = rows
                .iter()
                .zip(&singles)
                .map(|(row, single)| differing(row, single))
                .max()
                .unwrap_or(0);
            println!(
                "wide-attention-long run={run} worst_differing={worst} pass_us={}",
                elapsed.as_micros()
            );
            equal &= worst == 0;
        }
        assert!(
            equal,
            "a sliced hybrid verify row differs from its single step"
        );
    }

    /// **The 27B's one-row decode attention at 8K and 32K** (a diagnostic, never a gate): a row at 8,191 and one at
    /// 32,767 positions, cut as the engine cuts them (2 and 8 slices a head), one dispatch a layer over sixteen layers'
    /// caches in one submission, best of five; prints a dispatch's microseconds.
    #[test]
    #[ignore = "opens /dev/kfd: the R9700, under the card's lock; a diagnostic"]
    fn wide_decode_row_timed_at_8k_and_32k() {
        const LAYERS: usize = 16;
        let mut bench = VerifyAttentionBench::open(1, 33_024, 1, LAYERS).expect("the card opens");
        bench.fill(17).expect("the bench fills");
        for first in [8_191_usize, 32_767] {
            let (slices, per) = wide_slicing(first, bench.walk);
            bench.wide_single_layers_timed(first, LAYERS).expect("warm");
            let mut best = u128::MAX;
            for _ in 0..5 {
                let elapsed = bench
                    .wide_single_layers_timed(first, LAYERS)
                    .expect("the rows run");
                best = best.min(elapsed.as_nanos());
            }
            println!(
                "wide_decode_row positions={} slices={slices} per={per} us_each={:.2}",
                first + 1,
                best as f64 / 1e3 / LAYERS as f64
            );
        }
    }

    /// **The 27B's decode attention priced by the positions a slice walks** (diagnostic, not a gate
    /// result): one decode row, then eight rows of eight seats folded into one dispatch, at 2K, 8K,
    /// 32K and 128K, over eight layers. caches (two at 128K) so no layer is read from the last one.s cache
    /// lines, at walks of 4,096 down to 256 positions (at most 32 slices a head), then the engine's own cut.
    #[test]
    #[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
    fn wide_decode_rows_priced_by_their_walk() {
        for (positions, layers) in [(33_024_usize, 8_usize), (131_328, 2)] {
            let mut bench =
                VerifyAttentionBench::open(8, positions, 8, layers).expect("the card opens");
            bench.fill(19).expect("the bench fills");
            let reaches: &[usize] = if positions > 40_000 {
                &[131_071]
            } else {
                &[2_047, 8_191, 32_767]
            };
            for &first in reaches {
                for walk in [
                    Some(4_096_usize),
                    Some(2_048),
                    Some(1_024),
                    Some(512),
                    Some(256),
                    None,
                ] {
                    bench.walk = walk;
                    let (slices, _) = wide_slicing(first, walk);
                    bench.wide_single_layers_timed(first, layers).expect("warm");
                    let mut one = u128::MAX;
                    for _ in 0..5 {
                        let elapsed = bench
                            .wide_single_layers_timed(first, layers)
                            .expect("the row runs");
                        one = one.min(elapsed.as_nanos());
                    }
                    let firsts: Vec<usize> = (0..8).map(|seat| first - seat).collect();
                    let mut eight = u128::MAX;
                    for _ in 0..5 {
                        let (_, elapsed) = bench
                            .wide_pass_sliced(&firsts, 1, layers)
                            .expect("the rows run");
                        eight = eight.min(elapsed.as_nanos());
                    }
                    println!(
                        "wide_walk positions={} walk={walk:?} slices={slices} one_us={:.2} eight_us={:.2}",
                        first + 1,
                        one as f64 / 1e3 / layers as f64,
                        eight as f64 / 1e3 / layers as f64
                    );
                }
            }
        }
    }

    /// **A hybrid verify pass's attention priced by its runs' length**: eight seats of eight rows
    /// at 8,192 positions, and four of sixteen, over sixteen layers of cache, against eight seats of
    /// four (diagnostic, not a gate result). Window a49-attention8 read with it that a run of eight
    /// rows in one workgroup cost what two runs of four cost: the attention is bound by each row's
    /// arithmetic, not by reading the cache.
    #[test]
    #[ignore = "opens /dev/kfd: the R9700, under the card's lock"]
    fn wide_verify_rows_priced_by_their_runs() {
        let mut bench = VerifyAttentionBench::open(8, 8_448, 64, 16).expect("the card opens");
        bench.fill(13).expect("the bench fills");
        for (seats, run) in [(8usize, 4usize), (8, 8), (4, 16)] {
            // reaches of 8,301 to 8,323: two slices a head for every row, as an 8K prompt's verify
            let firsts: Vec<usize> = (0..seats).map(|seat| 8_300 + seat).collect();
            let mut best = u128::MAX;
            for _ in 0..5 {
                let (_, elapsed) = bench
                    .wide_pass_sliced(&firsts, run, 16)
                    .expect("the verify pass runs");
                best = best.min(elapsed.as_micros());
            }
            println!(
                "wide-attention-cost seats={seats} run={run} rows={} best_us={best}",
                seats * run
            );
        }
    }
}
