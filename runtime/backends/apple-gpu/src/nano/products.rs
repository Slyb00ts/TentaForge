// =============================================================================
// File: nano/products.rs
// Description: NemoChonk Nano's matrix products on Metal: which kernel form answers how many input rows, the expert
//              jobs of a pass packed into tiles, and the matrix unit's known-answer check at the cut.
// Example: let job = tiles.product(part, arena, (x, y), Inputs::Rows(rows), false)?;
// =============================================================================

//! An answer is thirty-two sums, one a column index modulo 32, each a chain of one fused multiply-add a column in column
//! order, then a butterfly at distances 16, 8, 4, 2 and 1. Every form below computes that definition, so which one
//! answers a row, and beside how many others, changes no bit of it.

use std::collections::BTreeMap;

use crate::device::{
    MetalBinding, MetalBuffer, MetalDevice, MetalDispatch, MetalPipeline, MetalView, MetalViewMut,
};
use crate::error::MetalError;
use crate::nano_price::{
    BOOKED, COLUMNS, EXPERTS, ROUTE_PICKS, SHARED_JOBS, TILE_WORDS, TILED, unit_types,
};

use super::plan::NanoPlace;

const NAME: &str = "nano_tiles";

/// The words of the kernels' `NanoBlock`, in bytes, and the index they are bound at.
const SHAPE_BYTES: usize = 40;
const SHAPE_AT: usize = 3;

/// The slots a tile's record holds.
const RECORD: usize = 8;
/// Jobs of the widest tile: two records of one expert behind one another.
const WIDEST: usize = 2 * RECORD;
/// The least jobs of a [`Form::WIDE`] tile. Fewer cost no more as a full tile of eight and a shared one of the rest,
/// by the tile times of an M5 Max, even where the wide tile takes twice a tile of eight.
const WIDE_JOBS: usize = 13;

fn refused(reason: String) -> MetalError {
    MetalError::InvalidShape {
        kernel: NAME,
        reason,
    }
}

/// Whether a product can read `part` where it lies.
pub(super) fn admit(part: NanoPlace) -> Result<(), String> {
    let &(_, unit, align) = unit_types()
        .find(|(code, ..)| *code == part.code)
        .ok_or_else(|| format!("no product decodes GGUF type {}", part.code))?;
    if part.width == 0 || !part.width.is_multiple_of(256) {
        return Err(format!(
            "rows of {} columns, no multiple of 256",
            part.width
        ));
    }
    if part.stride != part.width / 256 * unit || !part.at.is_multiple_of(align) {
        return Err(format!(
            "rows of {} bytes at byte {} of the arena",
            part.stride, part.at
        ));
    }
    if u32::try_from(part.bytes()).is_err() {
        return Err(format!("{} bytes, past a kernel word", part.bytes()));
    }
    Ok(())
}

/// Whether `part` is one matrix behind another for every expert.
pub(super) fn admit_experts(part: NanoPlace) -> Result<(), String> {
    if part.rows == 0 || !part.rows.is_multiple_of(EXPERTS) {
        return Err(format!("{} rows of {EXPERTS} experts", part.rows));
    }
    Ok(())
}

/// The kernel of a form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Kernel {
    /// A lane decodes four neighbouring weights for its own sums.
    Block,
    /// Thirty-two lanes decode a unit of four matrix rows once for every input row.
    Shared,
    /// The matrix unit adds eight rounds a step.
    Matrix,
    /// A SIMD group sums one matrix row of plain values, BF16 or F32, for every input row.
    Plain,
    /// A lane decodes four neighbouring columns of a bank turned by columns, several rows a word.
    Lines,
}

/// **A form of the product**: a kernel, the matrix rows of a lane (of a threadgroup, for [`Kernel::Matrix`]) and the
/// input rows of a tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Form {
    kernel: Kernel,
    rows: usize,
    inputs: usize,
}

impl Form {
    /// One input row, and one listed job.
    const ROW: Self = Self::block(1);
    const JOB: Self = Self::block(2);
    /// One job of a bank turned by columns.
    const LINES: Self = Self {
        kernel: Kernel::Lines,
        rows: 8,
        inputs: 1,
    };
    const MATRIX: Self = Self::matrix(RECORD);
    /// Sixteen input rows a decode: half the weights read and decoded a multiply-add of [`Self::MATRIX`].
    const WIDE: Self = Self::matrix(WIDEST);

    const fn matrix(inputs: usize) -> Self {
        Self {
            kernel: Kernel::Matrix,
            rows: 16,
            inputs,
        }
    }

    const fn block(rows: usize) -> Self {
        Self {
            kernel: Kernel::Block,
            rows,
            inputs: 1,
        }
    }

    const fn shared(inputs: usize) -> Self {
        Self {
            kernel: Kernel::Shared,
            rows: 4,
            inputs,
        }
    }

    /// One to four rows by a matrix of plain values. A router's 512 rows as BF16 took 10, 11 and 20 us by three, four and
    /// eight input rows, by the tile of eight 12 each; as F32 by one to three 14, by the forms of packed types 20, 15 and
    /// 16 (M5 Max, 2026-12-27, diagnostic).
    const fn plain(inputs: usize) -> Self {
        Self {
            kernel: Kernel::Plain,
            rows: 1,
            inputs,
        }
    }

    /// The form of `rows` consecutive input rows. One row is cheapest in the shared kernel where a weight costs one
    /// load (`Q8_0`), and in the block kernel where it costs a decode. Several rows take
    /// the wide tile where its last one is more than half full, or where it is one of eight or more.
    const fn of_rows(code: u32, rows: usize) -> Self {
        match (rows, code) {
            (1, 8 | TILED) => Self::shared(1),
            (1..=3, 0 | 30) => Self::plain(3),
            (4, 30) => Self::plain(4),
            (1, _) => Self::ROW,
            _ if rows.div_ceil(RECORD).is_multiple_of(2) || rows > 7 * WIDEST => Self::WIDE,
            _ => Self::MATRIX,
        }
    }

    /// The form of a tile of `jobs` jobs of one expert. A bank turned by columns has each code of a row in another line,
    /// so the kernels that walk a row wait longest there: ten experts of the release's down bank, one job each, took 80 us
    /// by [`Self::JOB`] and 43 by [`Self::LINES`], two to six jobs each 122 to 163 by [`Self::shared`] and 65 to 71 by
    /// [`Self::MATRIX`]. The up bank's stay as they are, 37 us and 44 to 74 (M5 Max, 2027-01-01, diagnostic).
    const fn of_jobs(code: u32, jobs: usize) -> Self {
        match jobs {
            1 if code == COLUMNS => Self::LINES,
            2..=RECORD if code == COLUMNS => Self::MATRIX,
            1 => Self::JOB,
            2..=6 => Self::shared(jobs),
            7..=RECORD => Self::MATRIX,
            _ => Self::WIDE,
        }
    }

    /// Matrix rows of a threadgroup.
    const fn tall(self) -> usize {
        match self.kernel {
            Kernel::Block | Kernel::Lines => 4 * self.rows,
            Kernel::Shared | Kernel::Matrix | Kernel::Plain => self.rows,
        }
    }

    const fn threads(self) -> usize {
        match self.kernel {
            Kernel::Block | Kernel::Shared | Kernel::Plain | Kernel::Lines => 32,
            Kernel::Matrix => 256,
        }
    }

    const fn function(self) -> &'static str {
        match self.kernel {
            Kernel::Block => "nano_block_product",
            Kernel::Shared => "nano_shared_four",
            Kernel::Matrix => "nano_matrix",
            Kernel::Plain => "nano_plain_rows",
            Kernel::Lines => "nano_line_rows",
        }
    }
}

/// A pipeline's key: the GGUF type, whether its inputs are listed, and its form.
type Key = (u32, bool, Form);

/// **Tiles of one height**, behind one another in the pass's list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Run {
    /// The most jobs one of its tiles holds ([`height_of`]).
    height: usize,
    /// Its first record in the list.
    first: usize,
    tiles: usize,
}

impl Run {
    /// `jobs` tiles of one job each, from the list's first record on.
    pub(super) const fn single(jobs: usize) -> Self {
        Self {
            height: 1,
            first: 0,
            tiles: jobs,
        }
    }

    /// The tiles of up to [`SHARED_JOBS`]`[height]` jobs that `super::turns::NanoTurns::share` lists for `jobs` jobs, at
    /// most as many as there are jobs.
    pub(super) const fn shared(jobs: usize, height: usize) -> Self {
        Self {
            height: SHARED_JOBS[height],
            first: height * jobs,
            tiles: jobs,
        }
    }

    /// The threadgroups across one matrix of the expert bank `part`.
    pub(super) const fn across(self, part: NanoPlace) -> usize {
        let form = Form::of_jobs(part.code, self.height);
        (part.rows / EXPERTS).div_ceil(form.tall())
    }

    /// The records each of its tiles has in the list.
    const fn records(self) -> usize {
        self.height.div_ceil(RECORD)
    }
}

/// The height a tile of `jobs` jobs is listed under: its own where every form has one for it, else a record or two.
const fn height_of(jobs: usize) -> usize {
    match jobs {
        ..=6 => jobs,
        7..=RECORD => RECORD,
        _ => WIDEST,
    }
}

/// How many of an expert's `left` jobs its next tile takes.
fn next_tile(left: usize) -> usize {
    match left {
        WIDE_JOBS.. => left.min(WIDEST),
        _ => left.min(RECORD),
    }
}

/// **The expert jobs of a pass as tiles**: up to sixteen jobs of one expert decode its matrix once. A job's slot is its
/// row times ten plus the expert's place in that row's gate order, so its answer lies where the sum over the row's
/// experts reads it, whatever the tiles' order. Answers the list's words and its runs, a run a height.
///
/// # Errors
///
/// An expert past the model's.
pub(super) fn pack(orders: &[[usize; ROUTE_PICKS]]) -> Result<(Vec<u32>, Vec<Run>), MetalError> {
    let mut jobs = Vec::with_capacity(orders.len() * ROUTE_PICKS);
    for (row, order) in orders.iter().enumerate() {
        for (place, &expert) in order.iter().enumerate() {
            if expert >= EXPERTS {
                return Err(refused(format!("row {row} names expert {expert}")));
            }
            jobs.push((expert, row * ROUTE_PICKS + place));
        }
    }
    jobs.sort_unstable();
    let mut classes = BTreeMap::<usize, Vec<&[(usize, usize)]>>::new();
    for own in jobs.chunk_by(|a, b| a.0 == b.0) {
        let mut left = own;
        while !left.is_empty() {
            let (tile, rest) = left.split_at(next_tile(left.len()));
            classes.entry(height_of(tile.len())).or_default().push(tile);
            left = rest;
        }
    }
    let mut words = Vec::with_capacity(jobs.len() * TILE_WORDS);
    let mut runs = Vec::with_capacity(classes.len());
    for (height, tiles) in classes {
        runs.push(Run {
            height,
            first: words.len() / TILE_WORDS,
            tiles: tiles.len(),
        });
        for tile in tiles.into_iter().flat_map(|tile| tile.chunks(RECORD)) {
            let (expert, last) = tile[tile.len() - 1];
            words.extend([expert as u32, tile.len() as u32]);
            // the slots past the count repeat a listed one: the kernel reads them and writes nothing for them
            let slots = tile.iter().map(|job| job.1).chain(std::iter::repeat(last));
            words.extend(slots.take(RECORD).map(|slot| slot as u32));
        }
    }
    Ok((words, runs))
}

/// Where a product's input rows come from.
pub(super) enum Inputs<'a> {
    /// This many rows behind one another.
    Rows(usize),
    /// A run of the list's tiles. A slot's input is its row's, `picks` slots to a row (ten where the experts share the
    /// row's latent, one where each reads its own row), and its answer lies at the slot, below `slots`. With `grid`, a
    /// place in a buffer, an earlier dispatch wrote there how many of the run's tiles it listed.
    Jobs {
        list: &'a MetalBuffer,
        run: Run,
        picks: usize,
        slots: usize,
        grid: Option<(&'a MetalBuffer, usize)>,
    },
}

/// The pipelines a load needs for `parts`, a part and whether its inputs are listed. Some are named more than once.
fn keys_of(parts: &[(NanoPlace, bool)]) -> Vec<Key> {
    let own = parts.iter().flat_map(|&(part, listed)| {
        let forms = if listed {
            let forms = (1..=WIDEST).map(|jobs| Form::of_jobs(part.code, jobs));
            forms.collect::<Vec<_>>()
        } else {
            let few = [1, 2, 3, 4].map(|rows| Form::of_rows(part.code, rows));
            few.into_iter().chain([Form::MATRIX, Form::WIDE]).collect()
        };
        forms.into_iter().map(move |form| (part.code, listed, form))
    });
    // the known questions' own
    let asked = [Form::MATRIX, Form::WIDE].map(|form| (0, false, form));
    own.chain(asked).collect()
}

/// The compiled products of one load.
pub(super) struct NanoTiles {
    pipelines: BTreeMap<Key, MetalPipeline>,
    books: Vec<(u32, MetalBuffer)>,
}

impl NanoTiles {
    /// **Compiles the forms `parts` are multiplied by**, a part and whether its inputs are listed, and holds the matrix
    /// unit to the serial chain's bits on a known question.
    ///
    /// # Errors
    ///
    /// A device without a pipeline as written, or one whose matrix unit adds in another order
    /// ([`MetalError::KernelSelfTest`]).
    pub(super) fn compile(
        device: &MetalDevice,
        parts: &[(NanoPlace, bool)],
    ) -> Result<Self, MetalError> {
        let library = device.compile(include_str!("../nano_tiles.metal"))?;
        let mut pipelines = BTreeMap::new();
        for key in keys_of(parts) {
            if pipelines.contains_key(&key) {
                continue;
            }
            let (code, listed, form) = key;
            let constants = [
                code,
                form.rows as u32,
                form.inputs as u32,
                u32::from(listed),
            ];
            let pipeline = device.pipeline_with(&library, form.function(), &constants)?;
            let (words, threads) = (
                pipeline.buffer_data_size(SHAPE_AT),
                pipeline.max_threads_per_threadgroup(),
            );
            if words != Some(SHAPE_BYTES) || threads < form.threads() {
                return Err(MetalError::Pipeline {
                    function: form.function().to_owned(),
                    reason: format!(
                        "GGUF type {code} with constants {constants:?}: {words:?} bytes of words and {threads} threads"
                    ),
                });
            }
            pipelines.insert(key, pipeline);
        }
        let registry = tenta_quant::NumericRegistry::with_standard_formats()
            .map_err(|error| refused(format!("the numeric registry: {error}")))?;
        let books = BOOKED
            .into_iter()
            .map(|(code, bytes)| {
                let words = tenta_quant::packed_lanes::compile(&registry, code)
                    .filter(|words| words.len() == bytes)
                    .ok_or_else(|| refused(format!("GGUF type {code} has no book of lanes")))?;
                let mut book = device.allocate(bytes)?;
                book.as_bytes_mut()[..words.len()].copy_from_slice(&words);
                Ok((code, book))
            })
            .collect::<Result<Vec<_>, MetalError>>()?;
        let own = Self { pipelines, books };
        own.answers_the_chain(device)?;
        Ok(own)
    }

    /// The book of a type that has one: where each field of a column lies, the sign masks and the literals
    /// ([`tenta_quant::packed_lanes`]).
    pub(super) fn book(&self, code: u32) -> Option<&MetalBuffer> {
        self.books
            .iter()
            .find_map(|(own, book)| (*own == code).then_some(book))
    }

    /// The input rows a product of `rows` consecutive ones walks: its last tile is read whole, but by
    /// [`Kernel::Plain`], which repeats the last row.
    pub(super) const fn walked(part: NanoPlace, rows: usize) -> usize {
        let form = Form::of_rows(part.code, rows);
        match form.kernel {
            Kernel::Plain => rows,
            _ => rows.next_multiple_of(form.inputs),
        }
    }

    /// `part` times the input rows of `x`, answer rows behind one another in `y`; with `square`, the clipped squared
    /// activation of every answer. A part of experts is multiplied by listed jobs, any other by consecutive rows.
    ///
    /// # Errors
    ///
    /// A range past a buffer, a part [`admit`] refuses, or a form this load did not compile.
    pub(super) fn product<'a>(
        &'a self,
        part: NanoPlace,
        arena: &'a MetalBuffer,
        (x, y): (MetalView<'a>, MetalViewMut<'a>),
        from: Inputs<'a>,
        square: bool,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        admit(part).map_err(refused)?;
        let raw = part.view(arena)?;
        let units = part.width / 256;
        // `walked` input rows are read, `answers` answer rows may be written
        let (listed, form, tiles, matrices) = match &from {
            Inputs::Rows(rows) => {
                let form = Form::of_rows(part.code, *rows);
                (false, form, rows.div_ceil(form.inputs), 1)
            }
            Inputs::Jobs { run, .. } => {
                let form = Form::of_jobs(part.code, run.height);
                (true, form, run.tiles, EXPERTS)
            }
        };
        let (count, first, picks, walked, answers) = match &from {
            Inputs::Rows(rows) => (*rows, 0, 1, Self::walked(part, *rows), *rows),
            Inputs::Jobs {
                list,
                run,
                picks,
                slots,
                ..
            } => {
                admit_experts(part).map_err(refused)?;
                // the kernels divide a slot by one or by ten
                if !matches!(*picks, 1 | ROUTE_PICKS)
                    || list.byte_len() < (run.first + tiles * run.records()) * TILE_WORDS * 4
                {
                    return Err(refused(format!(
                        "{tiles} tiles from {} on, {picks} slots a row",
                        run.first
                    )));
                }
                (0, run.first, *picks, slots.div_ceil(*picks), *slots)
            }
        };
        let rows = part.rows / matrices;
        if tiles == 0
            || !x.offset().is_multiple_of(16)
            || x.byte_len() < walked * part.width * 4
            || y.byte_len() < answers * rows * 4
            || u32::try_from(answers * rows).is_err()
        {
            return Err(refused(format!(
                "{tiles} tiles of {walked} rows of {} into {answers} rows of {rows}, over {} and {} bytes",
                part.width,
                x.byte_len(),
                y.byte_len()
            )));
        }
        let pipeline = self
            .pipelines
            .get(&(part.code, listed, form))
            .ok_or_else(|| {
                refused(format!(
                    "GGUF type {} in {form:?} is not compiled",
                    part.code
                ))
            })?;
        let shape = [
            units,
            part.stride / units,
            rows,
            0,
            rows * part.stride,
            rows,
            count,
            first,
            picks,
            usize::from(square),
        ];
        let mut bindings = vec![
            MetalBinding::ReadAt(raw),
            MetalBinding::ReadAt(x),
            MetalBinding::WriteAt(y),
            MetalBinding::Inline(super::words(shape.map(|word| word as u32))),
        ];
        let book = self.book(part.code);
        let mut counted = None;
        match (from, book) {
            (Inputs::Jobs { list, grid, .. }, _) => {
                bindings.push(MetalBinding::Read(list));
                counted = grid;
            }
            // the book is bound at 5: consecutive rows name no list, so it stands at 4 too
            (Inputs::Rows(_), Some(book)) => bindings.push(MetalBinding::Read(book)),
            (Inputs::Rows(_), None) => {}
        }
        if let Some(book) = book {
            bindings.push(MetalBinding::Read(book));
        }
        let threads = [form.threads(), 1, 1];
        if let Some(grid) = counted {
            return MetalDispatch::counted(pipeline, bindings, grid, threads);
        }
        let grid = [rows.div_ceil(form.tall()), tiles, 1];
        Ok(MetalDispatch::checked(pipeline, bindings, grid, threads))
    }

    /// **The matrix unit held to the serial chain.** Metal states neither the order in which it adds the eight products
    /// of a step nor that each is one fused step onto the accumulator, and every answer of a pass rests on both.
    fn answers_the_chain(&self, device: &MetalDevice) -> Result<(), MetalError> {
        // two units, for a sum built apart and added behind its step has the chain's bits in the first; three tiles of
        // matrix rows, so a band of input tiles walks across them
        const ROWS: usize = 48;
        const WIDTH: usize = 512;
        const INPUTS: usize = 96;
        // eleven tiles of eight and six of sixteen: both end in a band that is not full
        const ASKED: [(usize, Form); 2] = [(88, Form::MATRIX), (INPUTS, Form::WIDE)];
        let mut state = 0x2545_f491_u32;
        // values of one size, so nearly every sum rounds and another order shows in nearly every answer
        let mut draw = |count: usize| {
            let value = |_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                f32::from_bits((state & 0x8000_0000) | 0x3f00_0000 | (state & 0x007f_ffff))
            };
            (0..count).map(value).collect::<Vec<f32>>()
        };
        let (weights, inputs) = (draw(ROWS * WIDTH), draw(INPUTS * WIDTH));
        let held = |values: &[f32]| -> Result<MetalBuffer, MetalError> {
            let mut buffer = device.allocate(values.len() * 4)?;
            buffer.write(&super::words(values.iter().map(|v| v.to_bits())))?;
            Ok(buffer)
        };
        let (matrix, x) = (held(&weights)?, held(&inputs)?);
        let part = NanoPlace {
            at: 0,
            code: 0,
            width: WIDTH,
            rows: ROWS,
            stride: WIDTH * 4,
        };
        let wanted = inputs
            .as_chunks::<WIDTH>()
            .0
            .iter()
            .flat_map(|x| {
                let rows = weights.as_chunks::<WIDTH>().0.iter();
                rows.map(move |row| chained(row, x).to_bits())
            })
            .collect::<Vec<_>>();
        for (count, form) in ASKED {
            if Form::of_rows(part.code, count) != form {
                return Err(refused(format!("{count} rows are not asked of {form:?}")));
            }
            let mut y = device.allocate(count * ROWS * 4)?;
            let sides = (
                MetalView::new(&x, 0, INPUTS * WIDTH * 4)?,
                MetalViewMut::new(&mut y, 0, count * ROWS * 4)?,
            );
            device.run(&[self.product(part, &matrix, sides, Inputs::Rows(count), false)?])?;
            let own = super::floats(y.as_bytes());
            let apart = own
                .iter()
                .zip(&wanted)
                .filter(|(own, wanted)| own.to_bits() != **wanted)
                .count();
            if apart != 0 {
                return Err(MetalError::KernelSelfTest {
                    device: device.identity().name.clone(),
                    kernel: form.function(),
                    detail: format!(
                        "{apart} of {} answers of tiles of {} rows are not the serial chain's",
                        own.len(),
                        form.inputs
                    ),
                });
            }
        }
        Ok(())
    }
}

/// **The definition of one answer** (see the module's text).
pub(super) fn chained(row: &[f32], x: &[f32]) -> f32 {
    let mut sums = [0f32; 32];
    for (weights, values) in row.as_chunks::<32>().0.iter().zip(x.as_chunks::<32>().0) {
        for ((sum, weight), value) in sums.iter_mut().zip(weights).zip(values) {
            *sum = weight.mul_add(*value, *sum);
        }
    }
    for distance in [16, 8, 4, 2, 1] {
        let (left, right) = sums.split_at_mut(distance);
        for (sum, other) in left.iter_mut().zip(right) {
            *sum += *other;
        }
    }
    sums[0]
}

#[cfg(test)]
mod device_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nano_price::{BANDED, DECODED};

    /// **Mutation:** compile the forms of one and four rows alone while one and two rows have forms of their own: the
    /// product of two is refused on the device.
    #[test]
    fn a_load_compiles_every_form_a_product_asks_for() {
        let codes = DECODED.map(|own| own.0).into_iter();
        for code in codes.chain([BANDED, COLUMNS, TILED]) {
            let part = NanoPlace {
                at: 0,
                code,
                width: 4096,
                rows: 768 * EXPERTS,
                stride: 0,
            };
            let keys = keys_of(&[(part, false), (part, true)]);
            for rows in 1..=crate::nano_price::ROWS {
                let key = (code, false, Form::of_rows(code, rows));
                assert!(keys.contains(&key), "{rows} rows of type {code}");
            }
            let (single, shared) = (
                Run::single(1),
                (0..SHARED_JOBS.len()).map(|at| Run::shared(1, at)),
            );
            let heights = shared.chain([single]).map(|run| run.height);
            for jobs in heights.chain((1..=WIDEST).map(height_of)) {
                let form = Form::of_jobs(code, jobs);
                assert!(
                    keys.contains(&(code, true, form)),
                    "{jobs} jobs of type {code}"
                );
                assert!(form.inputs >= jobs);
                // a form of whole words of eight rows, of the one order that has them
                assert_eq!(form.kernel == Kernel::Lines, code == COLUMNS && jobs == 1);
            }
        }
    }

    #[test]
    fn every_job_lies_in_one_tile_of_its_expert_and_padding_only_repeats() {
        let route = |at: usize| std::array::from_fn(|place| (at * at + 37 * place) % 61);
        for rows in [1, 2, 9, 256] {
            let orders = (0..rows).map(route).collect::<Vec<[usize; ROUTE_PICKS]>>();
            let (words, runs) = pack(&orders).expect("experts of the model");
            let tiles = words.as_chunks::<TILE_WORDS>().0;
            let mut seen = vec![0; rows * ROUTE_PICKS];
            let mut next = 0;
            for run in &runs {
                assert_eq!(run.first, next);
                let records = run.records();
                next += run.tiles * records;
                for tile in tiles[run.first..next].chunks(records) {
                    let count = tile.iter().map(|record| record[1] as usize).sum();
                    assert!((1..=run.height).contains(&count));
                    // the run's form answers as many inputs as the tile's own would
                    for code in [39, BANDED, COLUMNS] {
                        let form = Form::of_jobs(code, run.height);
                        assert_eq!(form, Form::of_jobs(code, count));
                        assert!((count..=records * RECORD).contains(&form.inputs));
                    }
                    // the kernel takes a tile's expert from its first record
                    assert!(tile.iter().all(|record| record[0] == tile[0][0]));
                    for record in tile {
                        for (at, &slot) in record[2..].iter().enumerate() {
                            let slot = slot as usize;
                            assert_eq!(
                                orders[slot / ROUTE_PICKS][slot % ROUTE_PICKS],
                                record[0] as usize
                            );
                            seen[slot] += usize::from(at < record[1] as usize);
                        }
                    }
                }
            }
            assert_eq!(next, tiles.len());
            assert!(tiles.len() <= rows * ROUTE_PICKS && seen.iter().all(|&n| n == 1));
        }
        assert!(pack(&[[EXPERTS; ROUTE_PICKS]]).is_err());
    }

    #[test]
    fn a_form_follows_the_rows_and_a_wide_tile_reads_no_row_past_a_pass() {
        assert_eq!(Form::of_rows(14, 1), Form::ROW);
        // a few rows by plain values have a kernel of their own, which reads none past the last
        let few = [1, 2, 3, 4, 5].map(|rows| Form::of_rows(30, rows));
        let [three, four] = [3, 4].map(Form::plain);
        assert_eq!(few, [three, three, three, four, Form::MATRIX]);
        let few = [1, 3, 4].map(|rows| Form::of_rows(0, rows));
        assert_eq!(few, [three, three, Form::MATRIX]);
        let part = |code| NanoPlace {
            at: 0,
            code,
            width: 3072,
            rows: 512,
            stride: 6144,
        };
        assert_eq!(
            [1, 2, 4, 5].map(|rows| NanoTiles::walked(part(30), rows)),
            [1, 2, 4, 8]
        );
        assert_eq!([1, 2].map(|rows| NanoTiles::walked(part(14), rows)), [1, 8]);
        for rows in 2..=crate::nano_price::ROWS {
            let form = Form::of_rows(14, rows);
            assert!(matches!(form, Form::MATRIX | Form::WIDE), "{rows} rows");
            let walked = rows.next_multiple_of(form.inputs);
            assert!(
                walked <= crate::nano_price::ROWS && walked - rows < 16,
                "{rows} rows"
            );
        }
        // 39 rows are five tiles of eight, not three of sixteen
        assert_eq!(Form::of_rows(14, 39), Form::MATRIX);
        assert_eq!(Form::of_rows(14, crate::nano_price::ROWS), Form::WIDE);
        // the last tiles of an expert's jobs, by how many are left
        let cut = |mut left: usize| {
            let mut tiles = Vec::new();
            while left > 0 {
                tiles.push(next_tile(left));
                left -= next_tile(left);
            }
            tiles
        };
        assert_eq!(cut(12), [8, 4]);
        assert_eq!(cut(13), [13]);
        assert_eq!(cut(41), [16, 16, 8, 1]);
    }

    #[test]
    fn a_product_is_refused_by_what_it_cannot_read() {
        let part = |code, width, stride| NanoPlace {
            at: 0,
            code,
            width,
            rows: 512,
            stride,
        };
        assert_eq!(admit(part(14, 3072, 12 * 210)), Ok(()));
        assert_eq!(admit(part(39, 768, 3 * 136)), Ok(()));
        assert_eq!(admit(part(23, 3072, 12 * 136)), Ok(()));
        // Unknown type, incomplete unit and the wrong stride.
        assert!(admit(part(99, 3072, 12 * 136)).is_err());
        assert!(admit(part(0, 128, 512)).is_err());
        assert!(admit(part(14, 3072, 12 * 176)).is_err());
        let experts = NanoPlace {
            rows: 500,
            ..part(39, 768, 3 * 136)
        };
        assert!(admit_experts(experts).is_err());
    }

    #[test]
    fn a_chain_adds_in_column_order_and_rounds_once_a_column() {
        // one residue: 2^24 + 1 + 1 stays 2^24 where each is added alone
        let mut row = vec![0f32; 512];
        (row[0], row[32], row[64]) = (16_777_216., 1., 1.);
        assert_eq!(chained(&row, &vec![1.; 512]), 16_777_216.);
        // two residues meet behind their chains
        (row[32], row[64], row[33], row[65]) = (0., 0., 1., 1.);
        assert_eq!(chained(&row, &vec![1.; 512]), 16_777_218.);
    }
}
