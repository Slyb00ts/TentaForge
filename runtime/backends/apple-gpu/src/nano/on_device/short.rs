// =============================================================================
// File: nano/on_device/short.rs
// Description: The greedy picks of NemoChonk Nano's decode rows out of the high five bits of its output matrix's codes: the copy, the
//              steps that bound every score and multiply the rows that may hold the greatest, and the way back to the whole
//              matrix.
// Example: for step in short.steps((output, arena), slots, records, rows) { encode(&mut batch, step)?; }
// =============================================================================

//! **The rule is [`tenta_quant::short_codes`]**, the copy two thirds of the matrix's bytes. The device answers the record that
//! `pick_rows_f32` makes of all the scores, bit for bit, for the rows that stay are multiplied as a decode row is.
//!
//! **A pass encodes both roads.** Behind the bounds a kernel counts the rows that stay and lays zeros in the grids of one road: of the
//! short one where more than [`MOST`] stay, or a readout has no length, and of the whole matrix otherwise.
//!
//! **The rounding of a bound.** The device adds six products of a word in half precision, each sum rounded to one part in 2^11, over
//! inputs rounded once to the same. Let `|w|` be the length of a row's weights and `|s|` that of its scales. What a code's high bits stand
//! for is within seven of the code without the half, so the sums are off by at most `6 (|w| + 7 sqrt(32) |s|) / 2^11` of the readout's length,
//! and the inputs by `(|w| + 3.5 sqrt(32) |s|) / 2^11`. The 16-bit codes of the whole product add `|w| / 2^13`, and the sums in single precision
//! less than `|w| / 2^17`. Together that is under [`ROUNDING`].

use tenta_quant::short_codes::{HUSHED, Rounding, SHORT_COLUMNS};

use crate::device::{MetalBinding, MetalBuffer, MetalDevice, MetalDispatch, MetalPipeline};
use crate::error::MetalError;
use crate::nano_price::{SHORT_CODE, SHORT_INPUTS, SHORT_MOST, short_buffers, short_places};

use super::super::plan::NanoPlace;
use super::{Build, build};

const ROUNDING: Rounding = Rounding {
    weights: 1. / 256.,
    scales: 0.14,
};
/// The rows of a threadgroup that bounds scores.
const GROUP_ROWS: usize = 64;
/// The columns the kernels are compiled for.
const WIDTH: usize = 96 * SHORT_COLUMNS;
/// The launches of the whole matrix's road, at most.
const LAUNCHES: usize = 8;
/// The bytes of the short road's two grids, in front of theirs.
const OWN_GRIDS: usize = 24;
/// The words of the kernels' `NanoShort`.
const SHAPE_WORDS: usize = 17;

/// Where a pass's rooms lie in its set: the bounds and products, and behind them the grids, its last buffer.
#[derive(Clone, Copy)]
pub(super) struct ShortSlots {
    room: usize,
    grids: usize,
}

impl ShortSlots {
    pub(super) const fn behind(first: usize) -> Self {
        Self {
            room: first,
            grids: first + 1,
        }
    }

    /// The slot and the byte of the grid of launch `at` of the whole matrix's road.
    ///
    /// # Errors
    ///
    /// More launches than the grids hold.
    pub(super) fn gate(self, at: usize) -> Result<(usize, usize), MetalError> {
        if at < LAUNCHES {
            Ok((self.grids, OWN_GRIDS + 12 * at))
        } else {
            Err(refused(format!(
                "more than {LAUNCHES} launches of the output matrix"
            )))
        }
    }
}

fn refused(reason: String) -> MetalError {
    MetalError::InvalidShape {
        kernel: "nano_short",
        reason,
    }
}

/// The compiled steps, the copy they read, and the rooms of a pass.
pub(super) struct NanoShort {
    read: MetalPipeline,
    /// A pipeline a number of rows.
    scans: Vec<MetalPipeline>,
    list: MetalPipeline,
    whole: MetalPipeline,
    pick: MetalPipeline,
    copy: MetalBuffer,
    /// A row's bound, [`HUSHED`] for a token no pick answers.
    bounds: MetalBuffer,
    /// The tokens no pick answers, and the bounds they had.
    hushed: Vec<(usize, [u8; 4])>,
    /// The room and the grids, which lie in a pass's set while it runs.
    rooms: Vec<MetalBuffer>,
    output: NanoPlace,
    most: usize,
}

impl NanoShort {
    /// **Lays the copy of `output`**, a matrix of [`WIDTH`] columns.
    ///
    /// # Errors
    ///
    /// A device that compiles no such step or has no room for the copy, or a matrix of another type or shape.
    pub(super) fn compile(
        device: &MetalDevice,
        output: NanoPlace,
        arena: &MetalBuffer,
    ) -> Result<Self, MetalError> {
        if output.code != SHORT_CODE
            || output.width != WIDTH
            || !output.rows.is_multiple_of(GROUP_ROWS)
        {
            return Err(refused(format!(
                "a copy of {} rows of {} columns of GGUF type {}",
                output.rows, output.width, output.code
            )));
        }
        let source = concat!(
            include_str!("../../nano_math.metal"),
            "\n",
            include_str!("../../picks.metal"),
            "\n",
            include_str!("../../nano_short.metal")
        );
        let library = device.compile(source)?;
        let made = |name: &str, threads: usize| {
            let pipeline = device.pipeline(&library, name)?;
            let maximum = pipeline.max_threads_per_threadgroup();
            if maximum < threads {
                return Err(MetalError::InvalidThreadgroup {
                    requested: threads,
                    maximum,
                });
            }
            Ok(pipeline)
        };
        let [copy, bounds, room, grids] =
            short_buffers(output.rows, output.width).map(|bytes| device.allocate(bytes));
        let scans = (1..=SHORT_INPUTS).map(|rows| made(&format!("nano_short_scan_{rows}"), 512));
        let mut own = Self {
            read: made("nano_short_read", 32)?,
            scans: scans.collect::<Result<_, _>>()?,
            list: made("nano_short_list", 512)?,
            whole: made("nano_short_whole", 32)?,
            pick: made("nano_short_pick", 32)?,
            copy: copy?,
            bounds: bounds?,
            hushed: Vec::new(),
            rooms: vec![room?, grids?],
            output,
            most: SHORT_MOST,
        };
        let lay = made("nano_short_lay", 32)?;
        let shape = own.shape(1);
        device.run(&[MetalDispatch::checked(
            &lay,
            vec![
                MetalBinding::ReadAt(output.view(arena)?),
                MetalBinding::Write(&mut own.copy),
                MetalBinding::Write(&mut own.bounds),
                shape,
            ],
            [output.rows / 4, 1, 1],
            [32, 1, 1],
        )])?;
        Ok(own)
    }

    /// Takes the tokens of `list` out of every pick, and those of an earlier list back in.
    pub(super) fn hush(&mut self, list: &[u32]) {
        let bounds = self.bounds.as_bytes_mut().as_chunks_mut::<4>().0;
        for (token, bound) in self.hushed.drain(..).rev() {
            bounds[token] = bound;
        }
        for token in list.iter().map(|&token| token as usize) {
            if let Some(bound) = bounds.get_mut(token)
                && *bound != HUSHED.to_le_bytes()
            {
                self.hushed.push((token, *bound));
                *bound = HUSHED.to_le_bytes();
            }
        }
    }

    /// Whether it answers `rows` rows of a pass that picks the greatest of each.
    pub(super) const fn answers(&self, rows: usize) -> bool {
        0 < rows && rows <= SHORT_INPUTS && !self.rooms.is_empty()
    }

    /// Moves the rooms to the end of a pass's set.
    pub(super) fn lend(&mut self, set: &mut Vec<MetalBuffer>) -> ShortSlots {
        let own = ShortSlots::behind(set.len());
        set.append(&mut self.rooms);
        own
    }

    /// Takes them back from there.
    pub(super) fn take_back(&mut self, set: &mut Vec<MetalBuffer>, slots: ShortSlots) {
        self.rooms = set.split_off(slots.room);
    }

    /// The words of the kernels, for `rows` rows.
    fn shape(&self, rows: usize) -> MetalBinding<'static> {
        let places = short_places(self.output.rows, self.output.width);
        let mut words = [0; SHAPE_WORDS];
        words[..4].copy_from_slice(&[self.output.width, self.output.rows, rows, self.most]);
        words[4..13].copy_from_slice(&places[..9]);
        words[13] = self.output.rows - self.hushed.len();
        words[14] = LAUNCHES;
        let mut words = words.map(|word| word as u32);
        words[15] = (ROUNDING.weights as f32).to_bits();
        words[16] = (ROUNDING.scales as f32).to_bits();
        MetalBinding::Inline(super::super::words(words))
    }

    /// **The records of the greedy picks of the first `rows` rows** of the slot `readouts` into the slot `records`, or where too many rows
    /// stay the grids of the launches that multiply the whole matrix, which the pass encodes behind these steps.
    pub(super) fn steps<'s>(
        &'s self,
        arena: &'s MetalBuffer,
        slots: ShortSlots,
        (readouts, records): (usize, usize),
        rows: usize,
    ) -> [Vec<Build<'s>>; 5] {
        let ShortSlots { room, grids } = slots;
        [
            vec![build(move |set| {
                let ([readouts], [room]) = set.slots([readouts], [room])?;
                let bindings = vec![
                    MetalBinding::Read(readouts),
                    MetalBinding::Write(room),
                    self.shape(rows),
                ];
                Ok(MetalDispatch::checked(
                    &self.read,
                    bindings,
                    [rows, 1, 1],
                    [32, 1, 1],
                ))
            })],
            vec![build(move |set| {
                let ([], [room]) = set.slots([], [room])?;
                let bindings = vec![
                    MetalBinding::Read(&self.copy),
                    MetalBinding::Read(&self.bounds),
                    MetalBinding::Write(room),
                    self.shape(rows),
                ];
                Ok(MetalDispatch::checked(
                    &self.scans[rows - 1],
                    bindings,
                    [self.output.rows / GROUP_ROWS, 1, 1],
                    [512, 1, 1],
                ))
            })],
            vec![build(move |set| {
                let ([], [room, grids]) = set.slots([], [room, grids])?;
                let bindings = vec![
                    MetalBinding::Write(room),
                    MetalBinding::Write(grids),
                    self.shape(rows),
                ];
                Ok(MetalDispatch::checked(
                    &self.list,
                    bindings,
                    [1, 1, 1],
                    [512, 1, 1],
                ))
            })],
            vec![build(move |set| {
                let ([grids], [room]) = set.slots([grids], [room])?;
                let bindings = vec![
                    MetalBinding::ReadAt(self.output.view(arena)?),
                    MetalBinding::Write(room),
                    self.shape(rows),
                ];
                MetalDispatch::counted(&self.whole, bindings, (grids, 0), [32, 1, 1])
            })],
            vec![build(move |set| {
                let ([room, grids], [records]) = set.slots([room, grids], [records])?;
                let bindings = vec![
                    MetalBinding::Read(room),
                    MetalBinding::Write(records),
                    self.shape(rows),
                ];
                MetalDispatch::counted(&self.pick, bindings, (grids, 12), [32, 1, 1])
            })],
        ]
    }
}

#[cfg(test)]
#[path = "short_device_tests.rs"]
mod tests;
