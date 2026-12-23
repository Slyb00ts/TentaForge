// =============================================================================
// File: nano/units.rs
// Description: NemoChonk Nano's prompt products on the matrix units: FP16 rows times the codes the file stores, for a
//              block's matrices and for the listed jobs of its experts, and the definition the units are held to.
// Example: let job = units.rows(part, arena, (x, y), rows, UnitAnswer::Sums, wide)?;
// =============================================================================

//! **The definition.** An input is FP16. A block of 32 columns has 32 products of an input and a stored code, each exact
//! in `f32`, and [`block_sum`] adds them in the order the matrix unit does. The answer starts at zero and takes a
//! block's sum times the block's scale in one fused step, blocks in column order. No weight is rounded. An MXFP4 block's
//! products stand in the order of its bytes' nibbles ([`nibble`]). Nothing of it names another row, so a row's bits are
//! its own in every tile.

use crate::device::{MetalBinding, MetalBuffer, MetalDevice, MetalDispatch, MetalPipeline};
use crate::error::MetalError;
use crate::nano_price::{EXPERTS, JOBS_CODE, LATENT_CHANNELS, LISTED, ROWS_CODE, WIDE};

use super::plan::NanoPlace;

const NAME: &str = "nano_units";

/// Matrix rows of a threadgroup, and the bytes of the kernels' `NanoUnit`.
const TALL: usize = 64;
const WORDS: usize = 16;

/// The input rows of a tile, and its threads.
const WIDE_ROWS: (usize, usize) = (64, 128);
const NARROW_ROWS: (usize, usize) = (16, 64);
/// The jobs of a listed tile: [`NanoUnits::jobs`] takes a run of either.
pub(super) const WIDE_JOBS: usize = 32;
pub(super) const NARROW_JOBS: usize = 16;
const JOB_THREADS: usize = 64;

/// What a product writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum UnitAnswer {
    /// Its sums, in `f32`.
    Sums,
    /// The clipped squared activation of each, in FP16.
    Activations,
}

impl UnitAnswer {
    const fn bytes(self) -> usize {
        match self {
            Self::Sums => 4,
            Self::Activations => 2,
        }
    }
}

/// One kernel at its two tile heights, writing sums or activations.
struct Unit {
    wide: [MetalPipeline; 2],
    narrow: [MetalPipeline; 2],
}

impl Unit {
    fn of(&self, wide: bool, answer: UnitAnswer) -> &MetalPipeline {
        let own = if wide { &self.wide } else { &self.narrow };
        &own[usize::from(answer == UnitAnswer::Activations)]
    }
}

/// The compiled products of one load.
pub(super) struct NanoUnits {
    rows: Unit,
    jobs: Unit,
}

fn refused(reason: String) -> MetalError {
    MetalError::InvalidShape {
        kernel: NAME,
        reason,
    }
}

/// Whether the units read `part`: a matrix of a block, or the experts' (`listed`).
const fn reads(part: NanoPlace, listed: bool) -> bool {
    part.code == if listed { JOBS_CODE } else { ROWS_CODE }
}

/// The dispatches that answer `rows` consecutive rows: `(first, count, whether in the wide tile)`. A tail of more than
/// two narrow tiles costs less as one wide tile that is not full.
pub(super) fn tiles_of(rows: usize) -> impl Iterator<Item = (usize, usize, bool)> {
    let (tall, short) = (WIDE_ROWS.0, NARROW_ROWS.0);
    let whole = if rows % tall > 2 * short {
        rows
    } else {
        rows - rows % tall
    };
    [(0, whole, true), (whole, rows - whole, false)]
        .into_iter()
        .filter(|run| run.1 > 0)
}

impl NanoUnits {
    /// **Compiles the products and holds the units to the definition** on a known question.
    ///
    /// # Errors
    ///
    /// A device or a system without the operation, or one whose units add in another order.
    pub(super) fn compile(device: &MetalDevice) -> Result<Self, MetalError> {
        let library = device.compile_packed_numeric(concat!(
            include_str!("../nano_math.metal"),
            "\n",
            include_str!("../nano_units.metal")
        ))?;
        let kernel = |name: &str, threads: usize| {
            let made = |square: u32| {
                let pipeline = device.pipeline_with(&library, name, &[square])?;
                let maximum = pipeline.max_threads_per_threadgroup();
                if maximum < threads || pipeline.buffer_data_size(3) != Some(WORDS) {
                    return Err(MetalError::InvalidThreadgroup {
                        requested: threads,
                        maximum,
                    });
                }
                Ok(pipeline)
            };
            Ok::<_, MetalError>([made(0)?, made(1)?])
        };
        let own = Self {
            rows: Unit {
                wide: kernel("nano_unit_rows_8_64", WIDE_ROWS.1)?,
                narrow: kernel("nano_unit_rows_8_16", NARROW_ROWS.1)?,
            },
            jobs: Unit {
                wide: kernel("nano_unit_jobs_39_32", JOB_THREADS)?,
                narrow: kernel("nano_unit_jobs_39_16", JOB_THREADS)?,
            },
        };
        own.answers_the_definition(device)?;
        Ok(own)
    }

    fn admit(part: NanoPlace, listed: bool, rows: usize) -> Result<(), MetalError> {
        super::products::admit(part).map_err(refused)?;
        if reads(part, listed) && rows.is_multiple_of(TALL) {
            return Ok(());
        }
        Err(refused(format!(
            "GGUF type {} in {rows} rows is no matrix the units read",
            part.code
        )))
    }

    /// **`part` times `count` of the FP16 rows of `x` from `first` on**, as [`tiles_of`] cuts them, answers behind one
    /// another in `y`.
    ///
    /// # Errors
    ///
    /// A part the units do not read, or a range past a buffer.
    pub(super) fn rows<'a>(
        &'a self,
        part: NanoPlace,
        arena: &'a MetalBuffer,
        (x, y): (&'a MetalBuffer, &'a mut MetalBuffer),
        (first, count, wide): (usize, usize, bool),
        answer: UnitAnswer,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        Self::admit(part, false, part.rows)?;
        let (tall, threads) = if wide { WIDE_ROWS } else { NARROW_ROWS };
        let tiles = count.div_ceil(tall);
        // a tile reads its whole height
        if count == 0
            || x.byte_len() < (first + tiles * tall) * part.width * 2
            || y.byte_len() < (first + count) * part.rows * answer.bytes()
            || u32::try_from((first + tiles * tall) * part.width.max(part.rows)).is_err()
        {
            return Err(refused(format!(
                "{count} rows from {first} on of {} into {} bytes",
                part.width,
                y.byte_len()
            )));
        }
        let words = [part.width, part.rows, first, count].map(|word| word as u32);
        Ok(MetalDispatch::checked(
            self.rows.of(wide, answer),
            vec![
                MetalBinding::ReadAt(part.view(arena)?),
                MetalBinding::Read(x),
                MetalBinding::Write(y),
                MetalBinding::Inline(super::words(words)),
            ],
            [part.rows / TALL, tiles, 1],
            [threads, 1, 1],
        ))
    }

    /// **The experts of `part` times the jobs `tiles` lists**, the wide tiles or the narrow ones behind [`LISTED`] of
    /// those, as many as `grid` holds: a grid of threadgroups at a byte of a buffer the device wrote. `jobs` rows lie in `x` and are answered in `y`; an
    /// activation lies in the nibble order the down projection reads.
    ///
    /// # Errors
    ///
    /// As [`Self::rows`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn jobs<'a>(
        &'a self,
        part: NanoPlace,
        arena: &'a MetalBuffer,
        (x, y): (&'a MetalBuffer, &'a mut MetalBuffer),
        (tiles, wide): (&'a MetalBuffer, bool),
        (grid, at): (&'a MetalBuffer, usize),
        jobs: usize,
        answer: UnitAnswer,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let rows = part.rows / EXPERTS;
        Self::admit(part, true, rows)?;
        super::products::admit_experts(part).map_err(refused)?;
        let tall = if wide { WIDE_JOBS } else { NARROW_JOBS };
        if jobs == 0
            || x.byte_len() < (jobs + tall - 1) * part.width * 2
            || y.byte_len() < jobs * rows * answer.bytes()
            || tiles.byte_len() < 2 * LISTED * 12
            || u32::try_from((jobs + tall) * part.width.max(rows)).is_err()
        {
            return Err(refused(format!(
                "{jobs} jobs of {} into {} bytes",
                part.width,
                y.byte_len()
            )));
        }
        let first = if wide { 0 } else { LISTED };
        let words = [part.width, rows, first, 0].map(|word| word as u32);
        MetalDispatch::counted(
            self.jobs.of(wide, answer),
            vec![
                MetalBinding::ReadAt(part.view(arena)?),
                MetalBinding::Read(x),
                MetalBinding::Write(y),
                MetalBinding::Inline(super::words(words)),
                MetalBinding::Read(tiles),
            ],
            (grid, at),
            [JOB_THREADS, 1, 1],
        )
    }

    /// **The units held to the definition.** Metal states no order for the sum of a matrix operation, and every bit of
    /// a prompt rests on it: sums of values of one size round at nearly every step, so another order shows in nearly
    /// every answer. Both tile heights answer the same rows.
    fn answers_the_definition(&self, device: &MetalDevice) -> Result<(), MetalError> {
        const INPUTS: usize = 83;
        let mut draw = Draw::new();
        let width = LATENT_CHANNELS;
        let part = NanoPlace {
            at: 0,
            code: ROWS_CODE,
            width,
            rows: TALL,
            stride: width / 32 * 34,
        };
        let stored = draw.blocks(part);
        let rows = draw.halves(INPUTS.next_multiple_of(WIDE_ROWS.0) * width);
        let (matrix, x) = (held(device, &stored)?, held(device, &half_bytes(&rows))?);
        let wanted = rows
            .chunks(width)
            .take(INPUTS)
            .flat_map(|row| {
                stored
                    .chunks(part.stride)
                    .map(|codes| answer(ROWS_CODE, codes, row))
            })
            .map(f32::to_bits)
            .collect::<Vec<_>>();
        for wide in [true, false] {
            let mut y = device.allocate(INPUTS * TALL * 4)?;
            let run = (0, INPUTS, wide);
            device.run(&[self.rows(part, &matrix, (&x, &mut y), run, UnitAnswer::Sums)?])?;
            self.compare(device, &y, &wanted, wide)?;
        }
        let experts = NanoPlace {
            code: JOBS_CODE,
            rows: EXPERTS * TALL,
            stride: width / 32 * 17,
            ..part
        };
        // two experts are asked, the first and the last
        let stored = draw.blocks(experts);
        let matrix = held(device, &stored)?;
        let jobs = [(0u32, 0u32, 13u32), (EXPERTS as u32 - 1, 13, 3)];
        // the same tiles in both lists
        let mut list = vec![0; 2 * LISTED * 3];
        for at in [0, LISTED * 3] {
            let words = jobs
                .iter()
                .flat_map(|&(expert, first, count)| [expert, first, count]);
            list.splice(at..at + jobs.len() * 3, words);
        }
        let tiles = held(device, &super::words(list))?;
        let grid = held(device, &super::words([1, jobs.len() as u32, 1]))?;
        let wanted = jobs
            .iter()
            .flat_map(|&(expert, first, count)| {
                (first..first + count).map(move |job| (expert, job))
            })
            .flat_map(|(expert, job)| {
                let own =
                    &stored[expert as usize * TALL * experts.stride..][..TALL * experts.stride];
                let row = &rows[job as usize * width..][..width];
                own.chunks(experts.stride)
                    .map(move |codes| answer(JOBS_CODE, codes, row).to_bits())
            })
            .collect::<Vec<_>>();
        for wide in [true, false] {
            let mut y = device.allocate(16 * TALL * 4)?;
            device.run(&[self.jobs(
                experts,
                &matrix,
                (&x, &mut y),
                (&tiles, wide),
                (&grid, 0),
                16,
                UnitAnswer::Sums,
            )?])?;
            self.compare(device, &y, &wanted, wide)?;
        }
        Ok(())
    }

    fn compare(
        &self,
        device: &MetalDevice,
        answers: &MetalBuffer,
        wanted: &[u32],
        wide: bool,
    ) -> Result<(), MetalError> {
        let own = super::floats(answers.as_bytes());
        let apart = own
            .iter()
            .zip(wanted)
            .filter(|(own, wanted)| own.to_bits() != **wanted);
        match apart.count() {
            0 if own.len() == wanted.len() => Ok(()),
            apart => Err(MetalError::KernelSelfTest {
                device: device.identity().name.clone(),
                kernel: NAME,
                detail: format!(
                    "{apart} of {} answers of the {} tiles are not the definition's",
                    wanted.len(),
                    if wide { "wide" } else { "narrow" }
                ),
            }),
        }
    }
}

pub(super) fn held(device: &MetalDevice, bytes: &[u8]) -> Result<MetalBuffer, MetalError> {
    let mut buffer = device.allocate(bytes.len())?;
    buffer.write(bytes)?;
    Ok(buffer)
}

pub(super) fn half_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&value| tenta_quant::f32_to_fp16(value).to_le_bytes())
        .collect()
}

/// Known questions: a fixed sequence.
pub(super) struct Draw(u32);

impl Draw {
    pub(super) const fn new() -> Self {
        Self(0x2545_f491)
    }

    pub(super) fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    /// Values an FP16 holds, over eight powers of two.
    pub(super) fn halves(&mut self, count: usize) -> Vec<f32> {
        let value = |_| {
            let bits = self.next();
            let size = f32::from_bits(((123 + (bits >> 28)) << 23) | (bits & 0x007f_e000));
            if bits & 0x0800_0000 == 0 { size } else { -size }
        };
        (0..count).map(value).collect()
    }

    /// The stored blocks of `part`, their scales near one another.
    pub(super) fn blocks(&mut self, part: NanoPlace) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(part.bytes());
        while bytes.len() < part.bytes() {
            let word = self.next();
            match part.code {
                ROWS_CODE => bytes.extend((0x1400 + (word & 0x0fff) as u16).to_le_bytes()),
                _ => bytes.push(118 + (word & 3) as u8),
            }
            let codes = if part.code == ROWS_CODE { 8 } else { 4 };
            bytes.extend((0..codes).flat_map(|_| self.next().to_le_bytes()));
        }
        bytes
    }
}

// ---- the definition ---------------------------------------------------------------------------

#[cfg(test)]
/// Where channel `at` of a row lies for a product that reads MXFP4: byte `i` of a block holds the codes of its
/// channels `i` and `16 + i`.
pub(super) const fn nibble(at: usize) -> usize {
    let (block, own) = (at / 32 * 32, at % 32);
    block + if own < 16 { 2 * own } else { 2 * own - 31 }
}

/// **The sum of a block's 32 products as the matrix unit adds them**: two steps of sixteen columns, in a step four
/// groups of two neighbouring pairs eight columns apart, each group added alone and then to the sum.
fn block_sum(products: &[f32; 32]) -> f32 {
    let steps = products.as_chunks::<16>().0.iter();
    let groups = steps.flat_map(|step| (0..8).step_by(2).map(move |at| (step, at)));
    groups.fold(0., |sum, (step, at)| {
        sum + ((step[at] + step[at + 1]) + (step[at + 8] + step[at + 9]))
    })
}

/// One answer: a stored row of `code` times an input row in the order the codes lie.
pub(super) fn answer(code: u32, stored: &[u8], row: &[f32]) -> f32 {
    let blocks = row.as_chunks::<32>().0;
    let stride = stored.len() / blocks.len();
    let blocks = blocks.iter().zip(stored.chunks(stride));
    blocks.fold(0., |sum, (values, block)| {
        let (scale, codes) = decoded(code, block);
        let products = std::array::from_fn(|at| values[at] * codes[at]);
        block_sum(&products).mul_add(scale, sum)
    })
}

/// A block's scale, and its codes in the order they lie.
fn decoded(code: u32, block: &[u8]) -> (f32, [f32; 32]) {
    if code == ROWS_CODE {
        let scale = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        return (
            scale,
            std::array::from_fn(|at| f32::from(block[2 + at] as i8)),
        );
    }
    const SIZES: [f32; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
    let scale = match block[0] {
        0 => f32::from_bits(0x0040_0000),
        255 => f32::NAN,
        exponent => f32::from_bits(u32::from(exponent) << 23),
    };
    let value = |at: usize| {
        let bits = block[1 + at / 2] >> (4 * (at % 2));
        let size = SIZES[usize::from(bits & 7)];
        if bits & 8 == 0 { size } else { -size }
    };
    (scale, std::array::from_fn(value))
}

#[cfg(test)]
/// `e^x` as the kernels compute it, for `x` from -80 to 80.
pub(super) fn exponential(x: f32) -> f32 {
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = n.mul_add(-0.693_359_4, x);
    let r = n.mul_add(2.121_944_4e-4, r);
    let steps = [8.333_333e-3, 4.166_666_7e-2, 1.666_666_7e-1, 0.5, 1., 1.];
    let p = steps
        .into_iter()
        .fold(1.388_888_9e-3_f32, |p, step| p.mul_add(r, step));
    p * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

#[cfg(test)]
/// The clipped squared activation of a sum, before it is rounded to FP16.
pub(super) fn clipped(sum: f32) -> f32 {
    if sum <= 0. {
        return 0.;
    }
    let t = sum * (1. / 16.);
    let a = if t < 0.5 {
        let s = t * t;
        let steps = [
            2.186_948_8e-2,
            -5.396_825_4e-2,
            1.333_333_3e-1,
            -3.333_333_3e-1,
        ];
        let p = steps
            .into_iter()
            .fold(-8.863_236e-3_f32, |p, step| p.mul_add(s, step));
        (p * s).mul_add(t, t)
    } else if t.is_nan() {
        t
    } else {
        1. - 2. / (exponential(2. * t.min(16.)) + 1.)
    };
    let a = a * 16.;
    a * a
}

const _: () = assert!(WIDE.is_multiple_of(TALL) && LATENT_CHANNELS.is_multiple_of(TALL));
