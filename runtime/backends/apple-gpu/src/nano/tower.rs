// =============================================================================
// File: nano/tower.rs
// Description: NemoChonk Nano's vision tower on Metal (ADR-0016 amendment of 2026-12-23): an image window's patch rows to
//              its image rows, break rows included, every matrix read from the sealed arena in the file's own codes and
//              multiplied on the matrix units.
// Example: let seconds = tower.encode(device, arena, (46, 36), &patches, 0..tower.parts())?; let rows = tower.rows();
// =============================================================================

//! **The graph is the CPU oracle's** (`tenta_vision_tower::nemochonk_rows`). The matrix units take FP16 and make `f32`
//! sums ([`super::units`]), and a row rounded to FP16 once a product moved the rows of a picture's even parts, which a
//! text model reads the whole picture from, out of the bar. So a product's row is two of FP16, the values and 2048 times
//! what their rounding left, multiplied in one tile, which reads the weights once for both. The attention reads Q, K and
//! V rounded to FP16, sums in `f32` and leaves such rows; the residual stream is `f32`. What stands behind a product is
//! done in its tile, where the sums are in registers: the rotary of Q and K, the gate of the branch and the addition to
//! the stream ([`UnitAnswer::PICTURE`]).
//! `--prompt-precision exact` runs the same graph with every product and the attention in `f32` ([`Products::Exact`]).
//!
//! **Between two attentions no row reads another**, so what stands there runs in slices of [`SLICE`] rows: the last
//! block's output product, its feed-forward branch and the next block's Q, K and V. Only the stream, Q, K, V and the
//! attention's rows are held for a whole window; the wide rows of the branch are a slice's. **The buffers are the load's**,
//! for the largest window, so a picture allocates nothing and the pricing word names what the tower holds ([`price`]).
//!
//! A row's bits follow from its window alone: the units' sums are the same in every tile, and an attention reads every
//! row of the window.

use std::ops::Range;

use tenta_execution_artifact::{ResidentMetadata, VisionMetadata, nemochonk_vision_encoding};
use tenta_quant::f32_to_fp16;
use tenta_vision_tower::MERGE;

use crate::device::{
    MetalBatch, MetalBinding, MetalBuffer, MetalDevice, MetalDispatch, MetalPipeline, MetalView,
    MetalViewMut,
};
use crate::error::MetalError;
use crate::nano_price::unit_types;
use crate::refusal::{AppleRefusal, AppleResult};
use crate::whisper::{
    EncoderKernels, WHISPER_NAX_SOURCE, WHISPER_SOURCE, attention_known_answer, narrow, params,
};

use super::plan::NanoPlace;
use super::products::{self, Inputs, NanoTiles};
use super::units::{Beside, NanoUnits, UnitAnswer, UnitMatrix, tiles_of};

const NAME: &str = "nano_tower";

/// The rows of a slice: a whole number of the units' tiles.
const SLICE: usize = 2048;
/// The columns a product's rows are a multiple of.
const COLUMNS: usize = 256;
/// Blocks of a command buffer, but for the first, which the device starts on while the host encodes the rest.
const COMMITTED: usize = 8;
/// The channels of a head the attention kernel is compiled for.
const HEAD_CHANNELS: usize = 128;

// The buffers of a window, by slot.
// "Rows" are what a product reads, four bytes a value: two of FP16 for the matrix units, `f32` for the exact products.
/// The bytes of a value of a row and of a sum.
const ROW_VALUE: usize = 4;
/// The residual stream; behind the last block, rows and sums of the merger.
const STREAM: usize = 0;
/// Q, K and V as the attention reads them, FP16 or `f32`; behind the last block, sums and rows of the merger.
const Q: usize = 1;
const K: usize = 2;
const V: usize = 3;
/// What the attention leaves, rows; behind the last block, rows of the merger.
const CONTEXT: usize = 4;
/// The patches' rows, each padded with zeros to a whole number of [`COLUMNS`], which are read before any attention.
const PATCHES: usize = CONTEXT;
/// A slice's normalised rows.
const INPUT: usize = 5;
/// The exact products' sums over a slice, which kernels of their own read behind them: Q and the branch's two sides at
/// their full width, K, V and an update of the stream.
const UP: usize = 6;
const GATE: usize = 7;
const UPDATE: usize = 8;
/// A slice's gated rows.
const FEED: usize = 9;
/// The picture's values as the call brings them, `f32`, which are read before any branch.
const VALUES: usize = FEED;
/// The image rows, FP16, behind the last branch; the break rows are the host's.
const ROWS: usize = FEED;

fn refused(reason: String) -> AppleRefusal {
    AppleRefusal::NotComputed(format!(
        "NemoChonk Nano's vision tower on the Apple GPU: {reason}"
    ))
}

fn invalid(reason: String) -> MetalError {
    MetalError::InvalidShape {
        kernel: NAME,
        reason,
    }
}

/// The tower's geometry.
#[derive(Clone, Copy, Debug)]
struct Shape {
    hidden: usize,
    heads: usize,
    wide: usize,
    /// Values of a patch, and the columns its row is padded to.
    patch: usize,
    padded: usize,
    /// The most patches a side.
    side: usize,
    output: usize,
    epsilon: f32,
    theta: f64,
}

struct Block {
    attention_gain: NanoPlace,
    /// Q, K and V.
    project: [NanoPlace; 3],
    output: NanoPlace,
    feed_gain: NanoPlace,
    up: NanoPlace,
    gate: NanoPlace,
    down: NanoPlace,
}

struct Plan {
    start_gain: NanoPlace,
    blocks: Vec<Block>,
    last_gain: NanoPlace,
    merger: NanoPlace,
    widen: NanoPlace,
    output: NanoPlace,
}

/// The tensors by name, over the arena they were sealed in; `bases` is where its weights span and its constants span
/// begin.
struct Directory<'a> {
    metadata: &'a ResidentMetadata,
    arena: &'a MetalBuffer,
    bases: [usize; 2],
}

impl Directory<'_> {
    fn place(&self, name: &str, [width, rows]: [usize; 2]) -> AppleResult<NanoPlace> {
        let source = self.metadata.sources.iter().find(|own| own.name == name);
        let source = source.ok_or_else(|| refused(format!("the metadata places no {name}")))?;
        let code = unit_types()
            .map(|format| format.0)
            .find(|&code| nemochonk_vision_encoding(code) == Some(source.destination_encoding))
            .ok_or_else(|| {
                refused(format!(
                    "{name} is of encoding {}, which no product here reads",
                    source.destination_encoding
                ))
            })?;
        let base = self.bases.get(source.destination_span as usize);
        let at = usize::try_from(source.destination_offset).ok();
        let at = at.zip(base).and_then(|(at, base)| at.checked_add(*base));
        let length = usize::try_from(source.destination_length).ok();
        let (Some(at), Some(length)) = (at, length) else {
            return Err(AppleRefusal::OutOfRange);
        };
        if source.source_dimensions.iter().product::<u64>() != (width * rows) as u64
            || !length.is_multiple_of(rows)
        {
            return Err(refused(format!("{name} is not {rows} rows of {width}")));
        }
        let place = NanoPlace {
            at,
            code,
            width,
            rows,
            stride: length / rows,
        };
        // the view holds the range to the arena once, here
        place.view(self.arena).map_err(AppleRefusal::Device)?;
        Ok(place)
    }

    /// A matrix the units multiply.
    fn matrix(&self, name: &str, shape: [usize; 2]) -> AppleResult<NanoPlace> {
        let place = self.place(name, shape)?;
        products::admit(place).map_err(|reason| refused(format!("{name}: {reason}")))?;
        Ok(place)
    }

    /// An `f32` tensor's place and its values, all finite.
    fn values(&self, name: &str, shape: [usize; 2]) -> AppleResult<(NanoPlace, Vec<f32>)> {
        let place = self.place(name, shape)?;
        let view = place.view(self.arena).map_err(AppleRefusal::Device)?;
        let values = super::floats(view.as_bytes());
        if place.code != 0 || !values.iter().all(|value| value.is_finite()) {
            return Err(refused(format!("{name} is not finite f32 values")));
        }
        Ok((place, values))
    }

    fn gain(&self, name: &str, width: usize) -> AppleResult<NanoPlace> {
        Ok(self.values(name, [width, 1])?.0)
    }
}

impl Shape {
    fn of(vision: &VisionMetadata) -> AppleResult<Self> {
        let count = |value: u32| value as usize;
        let patch = count(vision.patch_size).pow(2) * count(vision.channels);
        let shape = Self {
            hidden: count(vision.hidden),
            heads: count(vision.heads),
            wide: count(vision.feed_forward),
            patch,
            padded: patch.next_multiple_of(COLUMNS),
            side: count(vision.position_side),
            output: count(vision.projection),
            epsilon: f32::from_bits(vision.epsilon_bits),
            theta: f64::from(f32::from_bits(vision.rope_theta_bits)),
        };
        if shape.hidden != shape.heads * HEAD_CHANNELS
            || count(vision.spatial_merge) != MERGE
            || !patch.is_multiple_of(4)
        {
            return Err(refused(format!(
                "{} heads over {} channels and patches of {patch} values, where a head is {HEAD_CHANNELS}",
                shape.heads, shape.hidden
            )));
        }
        Ok(shape)
    }

    /// **The buffers of the largest window**, by slot: `cell` bytes a value of Q, K and V, and sums only where the
    /// products are the `exact` ones, for the units' never leave their tiles.
    fn window(self, exact: bool) -> [usize; 10] {
        let most = self.side * self.side;
        let cells = [self.side / MERGE; 2];
        // a tile reads its whole height, 64 rows at most of a slice or of the merger, whose rows are four patches each
        let every = most.next_multiple_of(64 * MERGE * MERGE);
        let slice = every.min(SLICE);
        let cell = if exact { 4 } else { 2 };
        let sums = |width: usize| if exact { slice * width * ROW_VALUE } else { 16 };
        let feed = [
            slice * self.wide * ROW_VALUE,
            most * self.patch * 4,
            (cells[0] * cells[1] + cells[1] - 1) * self.output * 2,
        ];
        [
            every * self.hidden * ROW_VALUE,
            every * self.hidden * cell,
            every * self.hidden * cell,
            every * self.hidden * cell,
            every * self.hidden.max(self.padded) * ROW_VALUE,
            slice * self.hidden * ROW_VALUE,
            sums(self.wide),
            sums(self.wide),
            sums(self.hidden),
            feed.into_iter().max().unwrap_or_default(),
        ]
    }

    /// The bytes of the padded patch embedding and of the rotary's table.
    const fn tables(self) -> [usize; 2] {
        [
            self.hidden * self.padded * 4,
            2 * self.side * HEAD_CHANNELS / 4 * 8,
        ]
    }

    /// The patch embedding in [`NanoTower::taps`].
    const fn embedding(self) -> NanoPlace {
        NanoPlace {
            at: 0,
            code: 0,
            width: self.padded,
            rows: self.hidden,
            stride: self.padded * 4,
        }
    }

    /// (cos, sin) of every pair a head's first half turns by at each row, then of its second half's at each column: with
    /// `n` pairs, pair `j` of the first half turns by `theta^(-2j / n)` a row, of the second by
    /// `theta^(-(2j + 1) / n)` a column.
    fn turns(self) -> Vec<u8> {
        let (pairs, section) = (HEAD_CHANNELS / 2, HEAD_CHANNELS / 4);
        (0..2)
            .flat_map(|half| (0..self.side).map(move |at| (half, at)))
            .flat_map(|(half, at)| (0..section).map(move |pair| (at, 2 * pair + half)))
            .flat_map(|(at, step)| {
                let angle = at as f64 * self.theta.powf(-(step as f64) / pairs as f64);
                [angle.cos() as f32, angle.sin() as f32]
            })
            .flat_map(f32::to_le_bytes)
            .collect()
    }
}

/// **What a load of the tower holds beside its arena**, from the vision block alone: the buffers of its largest window, and
/// the bytes of its two tables.
///
/// # Errors
///
/// A geometry the tower does not run.
pub(crate) fn price(vision: &VisionMetadata, exact: bool) -> AppleResult<(Vec<usize>, Vec<usize>)> {
    let shape = Shape::of(vision)?;
    Ok((shape.window(exact).to_vec(), shape.tables().to_vec()))
}

/// The products of a load.
enum Products {
    /// On the matrix units, over rows of two FP16 parts.
    Units(NanoUnits),
    /// The definition's `f32` over `f32` rows: the operator's `--prompt-precision exact`.
    Exact,
}

impl Products {
    /// The rows of a buffer that hold a row they read.
    const fn parts(&self) -> usize {
        match self {
            Self::Units(_) => 2,
            Self::Exact => 1,
        }
    }
}

struct Kernels {
    lay: MetalPipeline,
    start: MetalPipeline,
    /// The norm of the stream, alone and with an update added first.
    read: [MetalPipeline; 2],
    turn: MetalPipeline,
    attention: MetalPipeline,
    gate: MetalPipeline,
    merge: MetalPipeline,
    /// Sums to rows, as they are and through the GELU.
    carry: [MetalPipeline; 2],
    /// Sums to the image rows, FP16.
    lines: MetalPipeline,
}

impl Kernels {
    fn compile(device: &MetalDevice, products: &Products) -> Result<Self, MetalError> {
        let library = device.compile(
            &[
                WHISPER_SOURCE,
                WHISPER_NAX_SOURCE,
                crate::vision::VISION_NAX_SOURCE,
                include_str!("../nano_tower.metal"),
            ]
            .join("\n"),
        )?;
        let (rows, attention) = match products {
            Products::Units(_) => ("half", "vt_nax_attention_128"),
            Products::Exact => ("float", "nt_attention"),
        };
        let own = |name: &str| device.pipeline(&library, &format!("{name}_{rows}"));
        let both = |name: &str| {
            let name = format!("{name}_{rows}");
            Ok::<_, MetalError>([
                device.pipeline_with(&library, &name, &[0])?,
                device.pipeline_with(&library, &name, &[1])?,
            ])
        };
        let own = Self {
            lay: own("nt_lay")?,
            start: device.pipeline(&library, "nt_start")?,
            read: both("nt_read")?,
            turn: device.pipeline(&library, "nt_turn")?,
            attention: device.pipeline(&library, attention)?,
            gate: device.pipeline(&library, "nt_gate")?,
            merge: own("nt_merge")?,
            carry: both("nt_carry")?,
            lines: device.pipeline(&library, "nt_lines")?,
        };
        if matches!(products, Products::Units(_)) {
            attention_known_answer(
                device,
                &own.attention,
                HEAD_CHANNELS,
                false,
                EncoderKernels::MatrixUnits,
                "NemoChonk Nano's vision tower attention",
            )?;
        }
        Ok(own)
    }
}

/// **One sealed tower.** Its matrices are read where they lie in the arena, which every call is handed again.
pub(crate) struct NanoTower {
    shape: Shape,
    plan: Plan,
    products: Products,
    /// The exact products' tiles and, for either, the books of the coded types.
    tiles: NanoTiles,
    kernels: Kernels,
    /// The patch embedding's rows padded as the patches are, `f32`.
    taps: MetalBuffer,
    turns: MetalBuffer,
    /// The break row in FP16.
    between: Vec<u8>,
    /// The buffers of a window, by slot, long enough for the largest.
    window: Vec<MetalBuffer>,
}

/// One window as its dispatches see it.
#[derive(Clone, Copy)]
struct Window<'s> {
    own: &'s NanoTower,
    arena: &'s MetalBuffer,
    /// Patches across and in all.
    across: usize,
    patches: usize,
}

/// Rows `first..first + count` of a buffer that holds a whole window's.
#[derive(Clone, Copy)]
struct Slice {
    first: usize,
    count: usize,
}

/// What sums become on their way to rows.
#[derive(Clone, Copy)]
enum Carry {
    Plain,
    /// The tanh GELU of each.
    Gelu,
    /// Themselves, lines of so many rows with a row's place left between two of them.
    Lines(usize),
}

/// A part of `buffer` from row `first` on, to its end.
fn from_row(
    buffer: &MetalBuffer,
    first: usize,
    row_bytes: usize,
) -> Result<MetalView<'_>, MetalError> {
    let at = first * row_bytes;
    MetalView::new(buffer, at, buffer.byte_len().saturating_sub(at))
}

fn from_row_mut(
    buffer: &mut MetalBuffer,
    first: usize,
    row_bytes: usize,
) -> Result<MetalViewMut<'_>, MetalError> {
    let at = first * row_bytes;
    let length = buffer.byte_len().saturating_sub(at);
    MetalViewMut::new(buffer, at, length)
}

/// The threadgroups and threads of a kernel over `count` elements, sixteen of them a thread (`NT_EACH`).
const fn each(count: usize) -> ([usize; 3], [usize; 3]) {
    ([count.div_ceil(256 * 16), 1, 1], [256, 1, 1])
}

/// The same of a kernel that gives each of `rows` rows a SIMD group.
const fn a_row_each(rows: usize) -> ([usize; 3], [usize; 3]) {
    ([rows, 1, 1], [32, 1, 1])
}

impl<'s> Window<'s> {
    /// A matrix of the arena as the products read it.
    fn stored(self, part: NanoPlace) -> UnitMatrix<'s> {
        UnitMatrix {
            part,
            arena: self.arena,
            book: self.own.tiles.book(part.code),
        }
    }

    /// `stored` on the matrix units times `count` rows of `x` from row `from` of it on, answered as `answer` says into
    /// `y` from row `to` on; `along` with what is encoded before it.
    #[allow(clippy::too_many_arguments)]
    fn unit(
        self,
        batch: &mut MetalBatch<'s>,
        units: &'s NanoUnits,
        stored: UnitMatrix<'s>,
        [(x, from), (y, to)]: [(usize, usize); 2],
        count: usize,
        (answer, beside): (UnitAnswer, Beside<'s>),
        along: bool,
    ) -> Result<(), MetalError> {
        let part = stored.part;
        for (at, run) in tiles_of(2 * count).enumerate() {
            batch.encode_beside(along || at > 0, move |set| {
                let ([x], [y]) = set.slots([x], [y])?;
                let sides = (
                    from_row(x, from, part.width * ROW_VALUE)?,
                    from_row_mut(y, to, part.rows * answer.bytes())?,
                );
                units.pictured(stored, sides, run, answer, beside)
            })?;
        }
        Ok(())
    }

    /// `stored` times `rows.count` rows of `x`, which begin at row `rows.first` of it, sums into the first rows of `y`,
    /// beside what is encoded where `beside` holds.
    fn product(
        self,
        batch: &mut MetalBatch<'s>,
        stored: UnitMatrix<'s>,
        [x, y]: [usize; 2],
        rows: Slice,
        beside: bool,
    ) -> Result<(), MetalError> {
        if let Products::Units(units) = &self.own.products {
            let answer = (UnitAnswer::Joined, Beside::Nothing);
            let sides = [(x, rows.first), (y, 0)];
            return self.unit(batch, units, stored, sides, rows.count, answer, beside);
        }
        let UnitMatrix { part, arena, .. } = stored;
        batch.encode_beside(beside, move |set| {
            let ([x], [y]) = set.slots([x], [y])?;
            let sides = (
                from_row(x, rows.first, part.width * ROW_VALUE)?,
                from_row_mut(y, 0, 0)?,
            );
            let tiles = &self.own.tiles;
            tiles.product(part, arena, sides, Inputs::Rows(rows.count), false)
        })
    }

    /// The stream's rows normalised by `gain`, an update of them added first where `update` holds, into the first rows of
    /// `out`, or into the same rows of [`CONTEXT`].
    fn read(
        self,
        batch: &mut MetalBatch<'s>,
        gain: NanoPlace,
        update: bool,
        out: usize,
        rows: Slice,
    ) -> Result<(), MetalError> {
        let shape = self.own.shape;
        let hidden = shape.hidden;
        batch.encode(move |set| {
            let ([update_rows], [stream, out_rows]) = set.slots([UPDATE], [STREAM, out])?;
            let first = if out == CONTEXT { rows.first } else { 0 };
            let mut bindings = vec![
                MetalBinding::WriteAt(from_row_mut(stream, rows.first, hidden * ROW_VALUE)?),
                MetalBinding::ReadAt(gain.view(self.arena)?),
                MetalBinding::WriteAt(from_row_mut(out_rows, first, hidden * ROW_VALUE)?),
                MetalBinding::Inline(params(&[narrow(hidden / 4)?, shape.epsilon.to_bits()])),
            ];
            if update {
                bindings.push(MetalBinding::Read(update_rows));
            }
            let (groups, threads) = a_row_each(rows.count);
            let kernel = &self.own.kernels.read[usize::from(update)];
            Ok(MetalDispatch::checked(kernel, bindings, groups, threads))
        })
    }

    /// The first rows of INPUT through a block's Q, K and V, turned into their rows of the window.
    fn project(
        self,
        batch: &mut MetalBatch<'s>,
        block: &Block,
        rows: Slice,
    ) -> Result<(), MetalError> {
        let shape = self.own.shape;
        let hidden = shape.hidden;
        if let Products::Units(units) = &self.own.products {
            let picture = [self.across, shape.side, HEAD_CHANNELS / 2, rows.first];
            let turned = (UnitAnswer::Turned, Beside::Turns(&self.own.turns, picture));
            let answers = [turned, turned, (UnitAnswer::Halves, Beside::Nothing)];
            let sides = block.project.into_iter().zip([Q, K, V]).zip(answers);
            for (at, ((part, out), answer)) in sides.enumerate() {
                let slots = [(INPUT, 0), (out, rows.first)];
                self.unit(
                    batch,
                    units,
                    self.stored(part),
                    slots,
                    rows.count,
                    answer,
                    at > 0,
                )?;
            }
            return Ok(());
        }
        let own = Slice { first: 0, ..rows };
        for (at, (part, out)) in block
            .project
            .into_iter()
            .zip([UP, GATE, UPDATE])
            .enumerate()
        {
            self.product(batch, self.stored(part), [INPUT, out], own, at > 0)?;
        }
        batch.encode(move |set| {
            let (sums, outs) = set.slots([UP, GATE, UPDATE], [Q, K, V])?;
            let mut bindings: Vec<_> = sums.into_iter().map(MetalBinding::Read).collect();
            bindings.push(MetalBinding::Read(&self.own.turns));
            for out in outs {
                let own = from_row_mut(out, rows.first, hidden * ROW_VALUE)?;
                bindings.push(MetalBinding::WriteAt(own));
            }
            let words = [
                rows.count,
                hidden / 4,
                HEAD_CHANNELS / 4,
                rows.first,
                self.across,
                shape.side,
            ];
            let words = words.map(|word| word as u32);
            bindings.push(MetalBinding::Inline(params(&words)));
            let (groups, threads) = each(rows.count * hidden / 4);
            let kernel = &self.own.kernels.turn;
            Ok(MetalDispatch::checked(kernel, bindings, groups, threads))
        })
    }

    /// The window's rows from Q, K and V to CONTEXT.
    fn attend(self, batch: &mut MetalBatch<'s>) -> Result<(), MetalError> {
        let shape = self.own.shape;
        batch.encode(move |set| {
            let (sides, [out]) = set.slots([Q, K, V], [CONTEXT])?;
            let mut bindings: Vec<_> = sides.into_iter().map(MetalBinding::Read).collect();
            bindings.push(MetalBinding::Write(out));
            bindings.push(MetalBinding::Inline(params(&[
                narrow(self.patches)?,
                narrow(self.patches)?,
                narrow(shape.heads)?,
                narrow(shape.hidden)?,
                (1.0 / (HEAD_CHANNELS as f32).sqrt()).to_bits(),
                // the units' rows are two of FP16
                1,
            ])));
            let (groups, threads) = match self.own.products {
                Products::Units(_) => {
                    EncoderKernels::MatrixUnits.attention_grid(shape.heads, self.patches)
                }
                Products::Exact => ([shape.heads, self.patches, 1], [128, 1, 1]),
            };
            let kernel = &self.own.kernels.attention;
            Ok(MetalDispatch::checked(kernel, bindings, groups, threads))
        })
    }

    /// A slice's rows of CONTEXT through a block's output product and its branch: the units add what the branch makes to
    /// the stream, the exact products leave it in UPDATE for the norm behind it to add.
    fn branch(
        self,
        batch: &mut MetalBatch<'s>,
        block: &Block,
        rows: Slice,
    ) -> Result<(), MetalError> {
        if let Products::Units(units) = &self.own.products {
            let Slice { first, count } = rows;
            let added = (UnitAnswer::Added, Beside::Nothing);
            let stream = (STREAM, first);
            let [output, up, down] =
                [block.output, block.up, block.down].map(|part| self.stored(part));
            self.unit(
                batch,
                units,
                output,
                [(CONTEXT, first), stream],
                count,
                added,
                false,
            )?;
            self.read(batch, block.feed_gain, false, INPUT, rows)?;
            let gated = (UnitAnswer::Gated, Beside::Gate(block.gate));
            self.unit(
                batch,
                units,
                up,
                [(INPUT, 0), (FEED, 0)],
                count,
                gated,
                false,
            )?;
            return self.unit(batch, units, down, [(FEED, 0), stream], count, added, false);
        }
        let own = Slice { first: 0, ..rows };
        let quads = rows.count * self.own.shape.wide / 4;
        self.product(
            batch,
            self.stored(block.output),
            [CONTEXT, UPDATE],
            rows,
            false,
        )?;
        self.read(batch, block.feed_gain, true, INPUT, rows)?;
        self.product(batch, self.stored(block.up), [INPUT, UP], own, false)?;
        self.product(batch, self.stored(block.gate), [INPUT, GATE], own, true)?;
        batch.encode(move |set| {
            let ([up, gate], [out]) = set.slots([UP, GATE], [FEED])?;
            let bindings = vec![
                MetalBinding::Read(up),
                MetalBinding::Read(gate),
                MetalBinding::Write(out),
                MetalBinding::Inline(params(&[narrow(quads)?])),
            ];
            let (groups, threads) = each(quads);
            let kernel = &self.own.kernels.gate;
            Ok(MetalDispatch::checked(kernel, bindings, groups, threads))
        })?;
        self.product(batch, self.stored(block.down), [FEED, UPDATE], own, false)
    }

    /// Sums of `rows` rows of `width` in `x` to rows in `y`.
    fn carry(
        self,
        batch: &mut MetalBatch<'s>,
        [x, y]: [usize; 2],
        [rows, width]: [usize; 2],
        carry: Carry,
    ) -> Result<(), MetalError> {
        batch.encode(move |set| {
            let ([sums], [out]) = set.slots([x], [y])?;
            let quads = rows * width / 4;
            let kernels = &self.own.kernels;
            let (kernel, line) = match carry {
                Carry::Plain => (&kernels.carry[0], rows),
                Carry::Gelu => (&kernels.carry[1], rows),
                Carry::Lines(line) => (&kernels.lines, line),
            };
            let bindings = vec![
                MetalBinding::Read(sums),
                MetalBinding::Write(out),
                MetalBinding::Inline(params(&[narrow(quads)?, narrow(width / 4)?, narrow(line)?])),
            ];
            let (groups, threads) = each(quads);
            Ok(MetalDispatch::checked(kernel, bindings, groups, threads))
        })
    }

    /// The normalised rows of CONTEXT to the image rows.
    fn rows(self, batch: &mut MetalBatch<'s>) -> Result<(), MetalError> {
        let Self { own, across, .. } = self;
        let Shape { hidden, output, .. } = own.shape;
        let cells = self.patches / (MERGE * MERGE);
        batch.encode(move |set| {
            let ([rows], [out]) = set.slots([CONTEXT], [STREAM])?;
            let words = [cells, hidden / 4, across / MERGE].map(|word| word as u32);
            let bindings = vec![
                MetalBinding::Read(rows),
                MetalBinding::Write(out),
                MetalBinding::Inline(params(&words)),
            ];
            let (groups, threads) = each(cells * own.products.parts() * hidden / 4);
            let kernel = &own.kernels.merge;
            Ok(MetalDispatch::checked(kernel, bindings, groups, threads))
        })?;
        let every = Slice {
            first: 0,
            count: cells,
        };
        let [merger, widen, last] =
            [own.plan.merger, own.plan.widen, own.plan.output].map(|part| self.stored(part));
        self.product(batch, merger, [STREAM, Q], every, false)?;
        self.carry(batch, [Q, K], [cells, hidden], Carry::Plain)?;
        self.product(batch, widen, [K, V], every, false)?;
        self.carry(batch, [V, CONTEXT], [cells, output], Carry::Gelu)?;
        self.product(batch, last, [CONTEXT, STREAM], every, false)?;
        let lines = Carry::Lines(across / MERGE);
        self.carry(batch, [STREAM, ROWS], [cells, output], lines)
    }

    /// The patches' way in: their rows through the embedding and the first norm to STREAM.
    fn begin(self, batch: &mut MetalBatch<'s>) -> Result<(), MetalError> {
        let Self { own, patches, .. } = self;
        let Shape {
            hidden, epsilon, ..
        } = own.shape;
        let taps = UnitMatrix {
            part: own.shape.embedding(),
            arena: &own.taps,
            book: None,
        };
        let every = Slice {
            first: 0,
            count: patches,
        };
        batch.encode(move |set| {
            let ([values], [rows]) = set.slots([VALUES], [PATCHES])?;
            let quads = patches * own.shape.padded / 4;
            let bindings = vec![
                MetalBinding::Read(values),
                MetalBinding::Write(rows),
                MetalBinding::Inline(params(&[
                    narrow(quads)?,
                    narrow(own.shape.padded / 4)?,
                    narrow(own.shape.patch / 4)?,
                ])),
            ];
            let (groups, threads) = each(quads);
            Ok(MetalDispatch::checked(
                &own.kernels.lay,
                bindings,
                groups,
                threads,
            ))
        })?;
        self.product(batch, taps, [PATCHES, STREAM], every, false)?;
        batch.encode(move |set| {
            let ([], [stream]) = set.slots([], [STREAM])?;
            let bindings = vec![
                MetalBinding::Write(stream),
                MetalBinding::ReadAt(own.plan.start_gain.view(self.arena)?),
                MetalBinding::Inline(params(&[narrow(hidden / 4)?, epsilon.to_bits()])),
            ];
            let (groups, threads) = a_row_each(patches);
            let kernel = &own.kernels.start;
            Ok(MetalDispatch::checked(kernel, bindings, groups, threads))
        })
    }

    /// **The window's `parts`** ([`NanoTower::parts`]). A part ends behind an attention: what the next one reads is STREAM
    /// and CONTEXT, which nothing between two segments writes.
    fn walk(self, batch: &mut MetalBatch<'s>, parts: &Range<usize>) -> Result<(), MetalError> {
        let Self { own, patches, .. } = self;
        if parts.start == 0 {
            self.begin(batch)?;
        }
        for at in parts.start.max(1) - 1..parts.end - 1 {
            let before = at.checked_sub(1).and_then(|at| own.plan.blocks.get(at));
            let next = own.plan.blocks.get(at);
            for first in (0..patches).step_by(SLICE) {
                let rows = Slice {
                    first,
                    count: SLICE.min(patches - first),
                };
                if let Some(before) = before {
                    self.branch(batch, before, rows)?;
                }
                let updated = before.is_some() && matches!(own.products, Products::Exact);
                match next {
                    Some(next) => {
                        self.read(batch, next.attention_gain, updated, INPUT, rows)?;
                        self.project(batch, next, rows)?;
                    }
                    None => self.read(batch, own.plan.last_gain, updated, CONTEXT, rows)?,
                }
            }
            if next.is_some() {
                self.attend(batch)?;
            }
            if at % COMMITTED == 0 && at + 2 < parts.end {
                batch.flush()?;
            }
        }
        if parts.end == own.parts() {
            self.rows(batch)?;
        }
        Ok(())
    }
}

impl NanoTower {
    /// **Cuts the tower** over a sealed arena whose weights and constants spans begin at `bases`; its products are the
    /// definition's in `f32` where `exact` holds.
    ///
    /// # Errors
    ///
    /// A tensor the tower does not read, by name; a device without the matrix units or one that answers a known question
    /// wrong; or its want of memory.
    pub(crate) fn of_resident(
        device: &MetalDevice,
        metadata: &ResidentMetadata,
        bases: (usize, usize),
        arena: &MetalBuffer,
        exact: bool,
    ) -> AppleResult<Self> {
        let vision = metadata.vision.as_ref();
        let vision = vision.ok_or_else(|| refused("no vision block".to_owned()))?;
        if EncoderKernels::of(device)? != EncoderKernels::MatrixUnits {
            return Err(refused(format!(
                "{} has no matrix units, and this tower has no other products",
                device.identity().name
            )));
        }
        let shape = Shape::of(vision)?;
        let own = Directory {
            metadata,
            arena,
            bases: [bases.0, bases.1],
        };
        let (hidden, wide, output) = (shape.hidden, shape.wide, shape.output);
        let blocks = (0..vision.blocks).map(|block| {
            let name = |part: &str| format!("v.blk.{block}.{part}.weight");
            let square = |part: &str| own.matrix(&name(part), [hidden, hidden]);
            Ok(Block {
                attention_gain: own.gain(&name("ln1"), hidden)?,
                project: [square("attn_q")?, square("attn_k")?, square("attn_v")?],
                output: square("attn_out")?,
                feed_gain: own.gain(&name("ln2"), hidden)?,
                up: own.matrix(&name("ffn_up"), [hidden, wide])?,
                gate: own.matrix(&name("ffn_gate"), [hidden, wide])?,
                down: own.matrix(&name("ffn_down"), [wide, hidden])?,
            })
        });
        let merged = MERGE * MERGE * hidden;
        let plan = Plan {
            start_gain: own.gain("v.pre_ln.weight", hidden)?,
            blocks: blocks.collect::<AppleResult<_>>()?,
            last_gain: own.gain("mm.input_norm.weight", hidden)?,
            merger: own.matrix("mm.patch_merger.weight", [merged, hidden])?,
            widen: own.matrix("mm.1.weight", [hidden, output])?,
            output: own.matrix("mm.2.weight", [output, output])?,
        };
        let (_, stored) = own.values("v.patch_embd.weight", [shape.patch, hidden])?;
        let mut taps = Vec::with_capacity(hidden * shape.padded * 4);
        for row in stored.chunks_exact(shape.patch) {
            taps.extend(row.iter().flat_map(|value| value.to_le_bytes()));
            taps.resize(taps.len() + (shape.padded - shape.patch) * 4, 0);
        }
        let (_, between) = own.values("v.token_embd.img_break", [output, 1])?;
        let held = |bytes: &[u8]| {
            let mut buffer = device.allocate_as(crate::device::HeldAs::Weights, bytes.len())?;
            buffer.write(bytes)?;
            Ok::<_, MetalError>(buffer)
        };
        let parts = plan.blocks.iter().flat_map(|block| {
            let [q, k, v] = block.project;
            [q, k, v, block.output, block.up, block.gate, block.down]
        });
        let parts = parts.chain([shape.embedding(), plan.merger, plan.widen, plan.output]);
        let parts = parts.map(|part| (part, false));
        let (tiles, products) = if exact {
            (
                NanoTiles::compile(device, &parts.collect::<Vec<_>>())?,
                Products::Exact,
            )
        } else {
            let tiles = NanoTiles::compile(device, &[])?;
            let units = NanoUnits::compile(device, parts, &UnitAnswer::PICTURE, &tiles)?;
            (tiles, Products::Units(units))
        };
        Ok(Self {
            kernels: Kernels::compile(device, &products)?,
            products,
            tiles,
            window: shape
                .window(exact)
                .into_iter()
                .map(|bytes| device.allocate(bytes))
                .collect::<Result<_, _>>()?,
            taps: held(&taps)?,
            turns: held(&shape.turns())?,
            between: between
                .into_iter()
                .flat_map(|value| f32_to_fp16(value).to_le_bytes())
                .collect(),
            plan,
            shape,
        })
    }

    pub(crate) const fn patch_values(&self) -> usize {
        self.shape.patch
    }

    pub(crate) const fn row_width(&self) -> usize {
        self.shape.output
    }

    /// The most patches of a window.
    pub(crate) const fn most_patches(&self) -> usize {
        self.shape.side * self.shape.side
    }

    /// The parts of a window's pass: the way in, one behind each block's attention, and the rows' way out, the last
    /// block's branch before it.
    pub(crate) const fn parts(&self) -> usize {
        self.plan.blocks.len() + 2
    }

    /// **Runs `parts` of one window** of `across` x `down` patches in raster order, both even, and answers the device's time
    /// in seconds. Behind the last part ([`Self::parts`]) its image rows are at the beginning of [`Self::rows`], a break row
    /// behind each line of merged rows but the last. Parts that begin past the first go on with the window whose parts
    /// before them ran last: the caller holds that it is the same one.
    ///
    /// # Errors
    ///
    /// A grid that does not fit, a value that is not finite, or a device's refusal.
    pub(crate) fn encode(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        (across, down): (usize, usize),
        values: &[f32],
        parts: Range<usize>,
    ) -> Result<f64, MetalError> {
        let Shape { patch, side, .. } = self.shape;
        let fits = |own: usize| own > 0 && own <= side && own.is_multiple_of(MERGE);
        if !fits(across) || !fits(down) || values.len() != across * down * patch {
            return Err(invalid(format!(
                "{} values of a {across} x {down} patch grid of at most {side} a side",
                values.len()
            )));
        }
        // without a way out of the loop, so that it runs over vectors
        if parts.start == 0
            && !values
                .iter()
                .fold(true, |all, value| all & value.is_finite())
        {
            return Err(invalid("a patch value is not finite".to_owned()));
        }
        let mut window = std::mem::take(&mut self.window);
        let seconds = self.run(device, arena, (across, down), values, &parts, &mut window);
        self.window = window;
        seconds
    }

    /// The image rows of the window encoded last, FP16.
    pub(crate) fn rows(&self) -> &[u8] {
        self.window[ROWS].as_bytes()
    }

    fn run(
        &self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        (across, down): (usize, usize),
        values: &[f32],
        parts: &Range<usize>,
        set: &mut [MetalBuffer],
    ) -> Result<f64, MetalError> {
        if parts.start == 0 {
            let words = set[VALUES].as_bytes_mut().as_chunks_mut::<4>().0;
            for (word, value) in words.iter_mut().zip(values) {
                *word = value.to_le_bytes();
            }
        }
        let window = Window {
            own: self,
            arena,
            across,
            patches: across * down,
        };
        let mut batch = device.batch_with(set, true)?;
        window.walk(&mut batch, parts)?;
        let (_, spans) = batch.finish_spans()?;
        if parts.end < self.parts() {
            return Ok(spans.iter().sum());
        }
        let line = across / MERGE;
        let rows = set[ROWS].as_bytes_mut();
        let rows = rows.chunks_exact_mut(self.shape.output * 2);
        for row in rows.skip(line).step_by(line + 1).take(down / MERGE - 1) {
            row.copy_from_slice(&self.between);
        }
        Ok(spans.iter().sum())
    }
}
