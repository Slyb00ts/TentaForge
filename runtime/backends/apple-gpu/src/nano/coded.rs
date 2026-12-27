// =============================================================================
// File: nano/coded.rs
// Description: NemoChonk Nano's decode products over 16-bit codes on Metal: the quantizer of a pass's rows, and which
//              kernel answers how many of them, on the vector units or the matrix units, to the same bits.
// Example: let job = coded.answer(form, (part, arena), x, y, CodedInputs::Rows { count, laid }, answer)?;
// =============================================================================

//! The definition is `tenta_quant::block_int16`: the integer of a block of 32 columns is exact, so no order of its
//! products shows in it, and what is rounded is chained block after block. Every form below answers that definition,
//! so which one answers a row, and beside how many others, changes no bit of it.

use std::collections::BTreeMap;

use crate::device::{
    MetalBinding, MetalBuffer, MetalDevice, MetalDispatch, MetalPipeline, MetalView, MetalViewMut,
};
use crate::error::MetalError;
use crate::nano_price::{
    BANDED, COLUMNS, EXPERTS, ROUTE_PICKS, SHARED_JOBS, STEP_ROWS, TILE_WORDS, TILED,
};

use super::plan::NanoPlace;
use super::products::{NanoTiles, admit, admit_experts};
use super::units::{Draw, UnitMatrix, held, stride};

const NAME: &str = "nano_coded";

/// The words of the kernels' `NanoCodedShape`, in bytes.
const SHAPE_BYTES: usize = 40;
/// The rows the coded ones are rounded up to: a tile reads its whole height, past the last row too.
const ROOM: usize = STEP_ROWS;
/// The columns under one scale of a row.
const BLOCK: usize = tenta_quant::block_int16::INT16_BLOCK;

fn refused(reason: String) -> MetalError {
    MetalError::InvalidShape {
        kernel: NAME,
        reason,
    }
}

/// What a code is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Code {
    /// Sixteen bits, for the vector units.
    Whole,
    /// Two signed bytes, for the matrix units beside `Q8_0` and beside every type a tile decodes to bytes.
    Bytes,
    /// The same two numbers in FP16, beside an MXFP4 bank, whose codes no unit takes with bytes: columns `c` and `16 + c` beside
    /// one another, as they lie there.
    Pairs,
}

/// **How a product's coded rows lie**: whole codes row after row, or bands of eight rows, their upper halves and then their
/// lower ones; the rows' scales are behind them all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CodedRows {
    rows: usize,
    width: usize,
    code: Code,
}

impl CodedRows {
    /// `rows` rows as the units read them beside `part`.
    pub(super) const fn halves(part: NanoPlace, rows: usize) -> Self {
        Self {
            rows: rows.next_multiple_of(ROOM),
            width: part.width,
            code: match part.code {
                BANDED | COLUMNS => Code::Pairs,
                _ => Code::Bytes,
            },
        }
    }

    /// `rows` rows as the listed tiles of a few jobs read them.
    pub(super) const fn whole(width: usize, rows: usize) -> Self {
        Self {
            rows,
            width,
            code: Code::Whole,
        }
    }

    /// Whether they are a row's whole codes, for the vector units.
    pub(super) fn are_whole(self) -> bool {
        self.code == Code::Whole
    }

    /// Where the scales begin.
    const fn sizes(self) -> usize {
        let bytes = match self.code {
            Code::Whole | Code::Bytes => 2,
            Code::Pairs => 4,
        };
        self.rows * self.width * bytes
    }

    pub(super) const fn bytes(self) -> usize {
        self.sizes() + self.rows * self.width / BLOCK * 4
    }

    /// **Where a step that writes `rows` rows of `width` leaves these codes of them, and where their scales**, for a slot that
    /// keeps them from the byte `to` on, counted from its byte `from`.
    ///
    /// # Errors
    ///
    /// Codes such a step does not write, or a range past the slot.
    pub(super) fn beside(
        self,
        (rows, width): (usize, usize),
        (from, to): (usize, usize),
        slot: usize,
    ) -> Result<[u32; 2], MetalError> {
        let own = self.code != Code::Pairs && self.width == width && rows <= self.rows;
        let end = to + self.bytes();
        if !own || from + rows * width * 4 > to || end > slot || u32::try_from(end).is_err() {
            return Err(refused(format!(
                "{self:?} behind {rows} rows of {width}, from {from} to {to} of {slot} bytes"
            )));
        }
        Ok([to - from, to - from + self.sizes()].map(|at| at as u32))
    }
}

/// **A form of the product.**
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum CodedForm {
    /// Eight lanes to a matrix row and `inputs` input rows, on the vector units.
    Few { inputs: usize },
    /// A SIMD group to two matrix rows of `Q8_0` and `inputs` consecutive input rows whose whole codes lie ready.
    Wide { inputs: usize },
    /// Sixteen SIMD groups to 128 rows of a bank of [`COLUMNS`] and `inputs` input rows, on the vector units: they read the
    /// columns alone that an input has a value for.
    Lines { inputs: usize },
    /// `inputs` input rows by `tall` matrix rows of `Q8_0`, `groups` SIMD groups together on the matrix units.
    Many {
        inputs: usize,
        tall: usize,
        groups: usize,
    },
    /// The same with `groups` SIMD groups that share out a row's blocks, `turn` blocks each before the sums are chained.
    Split {
        inputs: usize,
        tall: usize,
        groups: usize,
        turn: usize,
    },
}

impl CodedForm {
    pub(super) const fn few(inputs: usize) -> Self {
        Self::Few { inputs }
    }

    pub(super) const fn many(inputs: usize, tall: usize, groups: usize) -> Self {
        Self::Many {
            inputs,
            tall,
            groups,
        }
    }

    pub(super) const fn split(inputs: usize, tall: usize, groups: usize, turn: usize) -> Self {
        Self::Split {
            inputs,
            tall,
            groups,
            turn,
        }
    }

    /// **The form of `rows` consecutive rows**, by the clock of every shape of a block at 1 to 32 rows
    /// (`evidence/TF-P02-142/apple-matrix-units-20261223.md`). Where more than one SIMD group shares out a row's blocks, a
    /// turn of twelve is the fastest that fills one, and a turn of eight where twelve does not or where a matrix has few
    /// rows, whose sums would wait for one another.
    pub(super) const fn of_rows(part: NanoPlace, rows: usize) -> Self {
        let twelves = (part.width / BLOCK).is_multiple_of(12);
        let tall = part.rows >= 9216;
        match rows {
            1..=3 => Self::few(rows),
            4..=8 if !twelves || part.rows < part.width => Self::split(8, 16, 8, 1),
            4..=8 => Self::split(8, 16, 4, 3),
            9..=24 if tall => Self::many(16, 32, 2),
            9..=16 if !twelves || part.rows >= 4096 => Self::split(8, 32, 4, 1),
            9..=16 => Self::split(8, 16, 4, 3),
            _ if tall => Self::many(32, 64, 4),
            _ if part.width >= 3072 && part.rows >= 3072 => Self::many(8, 32, 1),
            _ => Self::split(8, 16, 4, 3),
        }
    }

    /// The form of the first `rows` of `laid` consecutive rows whose codes the step that wrote them left ([`Self::leaves`]).
    pub(super) const fn behind(part: NanoPlace, rows: usize, laid: usize) -> Self {
        match laid {
            1..=3
                if matches!(part.code, 8 | TILED)
                    && Self::Wide { inputs: rows }.fills(part.width) =>
            {
                Self::Wide { inputs: rows }
            }
            _ => Self::of_rows(part, rows),
        }
    }

    /// The codes a step leaves beside `rows` rows it writes for the product by `part`: none where the product codes them itself.
    pub(super) const fn leaves(part: NanoPlace, rows: usize) -> Option<CodedRows> {
        match Self::behind(part, rows, rows) {
            Self::Few { .. } | Self::Lines { .. } => None,
            Self::Wide { .. } => Some(CodedRows::whole(part.width, rows)),
            _ => Some(CodedRows::halves(part, rows)),
        }
    }

    /// The form of a listed tile of up to `jobs` jobs of one expert of the bank `part`.
    pub(super) const fn of_jobs(part: NanoPlace, jobs: usize) -> Self {
        match jobs {
            1..=3 => Self::vector(part.code, jobs),
            _ => Self::split(8, 32, 4, 1),
        }
    }

    /// **The launches that answer such a tile**, each with the slots before its own, one form or several of one height: the
    /// columns three rows have a value in are many, so the lines of two of them and of the third cost less.
    pub(super) fn launches(part: NanoPlace, jobs: usize) -> impl Iterator<Item = (usize, Self)> {
        let own = match Self::of_jobs(part, jobs) {
            Self::Lines { inputs: 3 } => [2, 1].map(|inputs| Some(Self::Lines { inputs })),
            own => [Some(own), None],
        };
        let mut before = 0;
        own.into_iter().flatten().map(move |form| {
            let skips = before;
            before += form.inputs();
            (skips, form)
        })
    }

    /// The vector units' form for `inputs` rows of a matrix of the GGUF type `code`, whatever step wrote them.
    pub(super) const fn vector(code: u32, inputs: usize) -> Self {
        if code == COLUMNS {
            Self::Lines { inputs }
        } else {
            Self::Few { inputs }
        }
    }

    /// Whether it runs on the vector units, over whole codes or the rows themselves.
    pub(super) const fn on_vectors(self) -> bool {
        matches!(
            self,
            Self::Few { .. } | Self::Wide { .. } | Self::Lines { .. }
        )
    }

    /// Whether its listed tiles read the codes [`NanoCoded::banded`] lays, or a row's whole ones.
    pub(super) const fn reads_bands(self) -> bool {
        matches!(self, Self::Split { .. })
    }

    /// The codes that `rows` jobs of the bank `part`, or so many tiles of the units, are read from.
    pub(super) const fn read(self, part: NanoPlace, rows: usize) -> CodedRows {
        if self.reads_bands() {
            CodedRows::halves(part, 8 * rows)
        } else {
            CodedRows::whole(part.width, rows)
        }
    }

    pub(super) const fn inputs(self) -> usize {
        match self {
            Self::Few { inputs }
            | Self::Wide { inputs }
            | Self::Lines { inputs }
            | Self::Many { inputs, .. }
            | Self::Split { inputs, .. } => inputs,
        }
    }

    /// Matrix rows of a threadgroup, which holds a whole block of them where its answers' codes are what it leaves.
    pub(super) const fn tall(self, leaves_codes: bool) -> usize {
        match self {
            Self::Few { .. } if leaves_codes => BLOCK,
            Self::Few { .. } => 4,
            Self::Wide { .. } => 2,
            Self::Lines { .. } => 128,
            Self::Many { tall, .. } | Self::Split { tall, .. } => tall,
        }
    }

    /// Whether whole turns fill a row.
    pub(super) const fn fills(self, width: usize) -> bool {
        match self {
            Self::Split { groups, turn, .. } => (width / BLOCK).is_multiple_of(groups * turn),
            Self::Lines { .. } => (width / BLOCK).is_multiple_of(16),
            Self::Wide { .. } => (width / BLOCK).is_multiple_of(32),
            _ => true,
        }
    }

    const fn threads(self, leaves_codes: bool) -> usize {
        match self {
            Self::Few { .. } => 32 * self.tall(leaves_codes) / 4,
            Self::Wide { .. } => 32,
            Self::Lines { .. } => 32 * 16,
            Self::Many { groups, .. } | Self::Split { groups, .. } => 32 * groups,
        }
    }
}

/// **What a product leaves** in the place of its answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CodedAnswer {
    Sums,
    /// The clipped squared activation of every sum.
    Activations,
    /// The codes of those, laid as the next product reads them: listed jobs alone, a few of them whole codes by their
    /// slots, a unit's tile a band of its own.
    Codes(CodedRows),
}

impl CodedAnswer {
    const fn leaves(self) -> Option<Code> {
        match self {
            Self::Codes(own) => Some(own.code),
            _ => None,
        }
    }
}

/// A pipeline's key: the GGUF type, whether its inputs are listed, its form, and the codes it leaves.
type Key = (u32, bool, CodedForm, Option<Code>);

/// The function of a key, and the line that compiles it behind the kernels' text.
fn function((code, _, form, leaves): Key) -> (String, String) {
    let stored = match code {
        8 => "NanoCodedQ8".to_owned(),
        TILED => "NanoCodedTiled".to_owned(),
        BANDED => "NanoCodedBanded".to_owned(),
        COLUMNS => "NanoCodedColumns".to_owned(),
        _ => format!("NanoCodedPacked<{code}>"),
    };
    match form {
        CodedForm::Few { inputs } => {
            let groups = form.threads(leaves.is_some()) / 32;
            (
                format!("nano_few_{code}_{inputs}_{groups}"),
                format!("NANO_FEW({stored}, {code}, {inputs}, {groups})\n"),
            )
        }
        CodedForm::Wide { inputs } => (
            format!("nano_wide_{code}_{inputs}"),
            format!("NANO_WIDE({stored}, {code}, {inputs})\n"),
        ),
        CodedForm::Lines { inputs } => (
            format!("nano_lines_{inputs}"),
            format!("NANO_LINES({inputs})\n"),
        ),
        CodedForm::Many {
            inputs,
            tall,
            groups,
        } => (
            format!("nano_many_{code}_{}_{tall}_{groups}", 2 * inputs),
            format!(
                "NANO_MANY({stored}, {code}, {}, {tall}, {groups})\n",
                2 * inputs
            ),
        ),
        CodedForm::Split {
            inputs,
            tall,
            groups,
            turn,
        } => (
            format!("nano_split_{code}_{}_{tall}_{groups}_{turn}", 2 * inputs),
            format!(
                "NANO_SPLIT({stored}, {code}, {}, {tall}, {groups}, {turn})\n",
                2 * inputs
            ),
        ),
    }
}

/// Where a coded product's input rows come from.
#[derive(Clone, Copy)]
pub(super) enum CodedInputs<'a> {
    /// The first `count` rows, whose codes were laid as those of `laid` rows.
    Rows { count: usize, laid: usize },
    /// Tiles of the list from the `first` on, `picks` slots to a row and `slots` in all, as
    /// [`super::products::Inputs::Jobs`] has them; `tiles` of them, or as many as a grid an earlier dispatch wrote says.
    /// Another launch answers the first `skips` slots of every tile, which [`CodedForm::Lines`] alone leaves out.
    Jobs {
        list: &'a MetalBuffer,
        first: usize,
        tiles: usize,
        picks: usize,
        slots: usize,
        skips: usize,
        grid: Option<(&'a MetalBuffer, usize)>,
    },
}

/// The words of a quantizer that reads rows of `room` and writes their codes behind them.
fn coder(
    room: &MetalBuffer,
    (from, to): (usize, usize),
    coded: CodedRows,
    (first, picks): (usize, usize),
) -> Result<Vec<u8>, MetalError> {
    if !from.is_multiple_of(16)
        || !to.is_multiple_of(16)
        || from >= to
        || to + coded.bytes() > room.byte_len()
        || u32::try_from(to + coded.bytes()).is_err()
    {
        return Err(refused(format!(
            "{coded:?} from {from} to {to} of {} bytes",
            room.byte_len()
        )));
    }
    let shape = [coded.width, from, to, to + coded.sizes(), first, picks];
    Ok(super::words(shape.map(|word| word as u32)))
}

/// The compiled products of one load.
pub(super) struct NanoCoded {
    pipelines: BTreeMap<Key, MetalPipeline>,
    /// By [`Code`], then whether the rows are the jobs of listed tiles.
    coders: [[MetalPipeline; 2]; 3],
}

impl NanoCoded {
    /// **The products of a load's matrices and of its expert banks**: every form a pass of up to [`STEP_ROWS`] rows takes, or
    /// a tile of [`SHARED_JOBS`]. A pair of banks is one: the first leaves the codes the second reads. **And holds the units to
    /// the vector form** on a known question.
    ///
    /// # Errors
    ///
    /// A device or a system without the operation, or one whose units deal their answers out in another order.
    pub(super) fn compile(
        device: &MetalDevice,
        parts: impl IntoIterator<Item = NanoPlace>,
        banks: impl IntoIterator<Item = [NanoPlace; 2]>,
        books: &NanoTiles,
    ) -> Result<Self, MetalError> {
        let rows = parts.into_iter().flat_map(|part| {
            let forms = (1..=STEP_ROWS).flat_map(move |rows| {
                [
                    CodedForm::of_rows(part, rows),
                    CodedForm::behind(part, rows, rows),
                ]
            });
            forms.map(move |form| (part, false, form, CodedAnswer::Sums))
        });
        let jobs = banks.into_iter().flat_map(|[up, down]| {
            SHARED_JOBS.into_iter().flat_map(move |jobs| {
                let [first, second] = [up, down].map(|bank| CodedForm::of_jobs(bank, jobs));
                let codes = CodedAnswer::Codes(second.read(down, 1));
                // each once more for the known question
                let up = [
                    (up, true, first, codes),
                    (up, false, first, CodedAnswer::Sums),
                ];
                let downs = CodedForm::launches(down, jobs).flat_map(move |(_, form)| {
                    [true, false].map(|listed| (down, listed, form, CodedAnswer::Sums))
                });
                up.into_iter().chain(downs)
            })
        });
        let own = Self::compile_forms(device, rows.chain(jobs), books)?;
        own.answers_the_vector_form(device, books)?;
        Ok(own)
    }

    /// **The units held to the vector form.** Their integers are exact in any order, but which of a tile's answers a thread is
    /// dealt is the system's to say, and the kernels rest on it: the rows of a question differ in every answer.
    fn answers_the_vector_form(
        &self,
        device: &MetalDevice,
        books: &NanoTiles,
    ) -> Result<(), MetalError> {
        // whole turns of every form
        const WIDTH: usize = 3072;
        const TALL: usize = 128;
        let mut draw = Draw::new();
        let x = super::words(draw.halves(ROOM * WIDTH).into_iter().map(f32::to_bits));
        let asked = |code: u32| {
            let own = self.pipelines.keys();
            own.filter(move |own| own.0 == code && !own.1)
                .map(|own| own.2)
        };
        let vector = |own: &&Key| !own.1 && own.2 == CodedForm::vector(own.0, 1);
        for code in self.pipelines.keys().filter(vector).map(|own| own.0) {
            let part = NanoPlace {
                at: 0,
                code,
                width: WIDTH,
                rows: TALL,
                stride: stride(code, WIDTH),
            };
            let matrix = held(device, &draw.weights(part))?;
            let lays = [CodedRows::halves(part, ROOM), CodedRows::whole(WIDTH, ROOM)];
            let whole_at = x.len() + lays[0].bytes().next_multiple_of(16);
            let mut room = device.allocate(whole_at + lays[1].bytes())?;
            room.as_bytes_mut()[..x.len()].copy_from_slice(&x);
            for (lay, to) in lays.into_iter().zip([x.len(), whole_at]) {
                device.run(&[self.codes(&mut room, (0, to), (ROOM, lay))?])?;
            }
            let answers = |form: CodedForm| {
                let from = match form {
                    CodedForm::Wide { .. } => whole_at,
                    _ if form.on_vectors() => 0,
                    _ => x.len(),
                };
                let count = match form {
                    CodedForm::Wide { inputs } => inputs,
                    _ => ROOM,
                };
                let mut y = device.allocate(count * TALL * 4)?;
                let bytes = y.byte_len();
                let job = self.answer(
                    form,
                    UnitMatrix {
                        part,
                        arena: &matrix,
                        book: books.book(code),
                    },
                    MetalView::new(&room, from, room.byte_len() - from)?,
                    MetalViewMut::new(&mut y, 0, bytes)?,
                    CodedInputs::Rows { count, laid: ROOM },
                    CodedAnswer::Sums,
                )?;
                device.run(&[job])?;
                Ok::<_, MetalError>(y)
            };
            let wanted = answers(CodedForm::vector(code, 1))?;
            for form in asked(code) {
                let own = answers(form)?;
                if !wanted.as_bytes().starts_with(own.as_bytes()) {
                    return Err(MetalError::KernelSelfTest {
                        device: device.identity().name.clone(),
                        kernel: NAME,
                        detail: format!(
                            "answers GGUF type {code} in {form:?} otherwise than the vector units"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// Compiles these forms of these products, each with whether its inputs are listed and what it leaves.
    pub(super) fn compile_forms(
        device: &MetalDevice,
        parts: impl IntoIterator<Item = (NanoPlace, bool, CodedForm, CodedAnswer)>,
        books: &NanoTiles,
    ) -> Result<Self, MetalError> {
        let mut keys = parts
            .into_iter()
            .map(|(part, listed, form, answer)| (part.code, listed, form, answer.leaves()))
            .collect::<Vec<_>>();
        keys.sort_unstable();
        keys.dedup();
        let mut lines = keys.iter().map(|&key| function(key).1).collect::<Vec<_>>();
        lines.sort_unstable();
        lines.dedup();
        let source = [
            include_str!("../nano_math.metal"),
            "\n",
            include_str!("../nano_coded.metal"),
            &lines.concat(),
        ]
        .concat();
        let library = device.compile_packed_numeric(&source)?;
        let made =
            |name: &str, listed: bool, leaves: Option<Code>, booked: bool, threads: usize| {
                let leaves = leaves.map_or(0, |code| code as u32 + 1);
                let constants = [u32::from(listed), leaves, u32::from(booked)];
                let pipeline = device.pipeline_with(&library, name, &constants)?;
                let maximum = pipeline.max_threads_per_threadgroup();
                if maximum < threads {
                    return Err(MetalError::InvalidThreadgroup {
                        requested: threads,
                        maximum,
                    });
                }
                Ok(pipeline)
            };
        let coder = |name| {
            let own = |listed| made(name, listed, None, false, 32);
            Ok::<_, MetalError>([own(false)?, own(true)?])
        };
        let coders = [
            coder("nano_codes_whole")?,
            coder("nano_codes_bytes")?,
            coder("nano_codes_pairs")?,
        ];
        let mut pipelines = BTreeMap::new();
        for own in keys {
            let (code, listed, form, leaves) = own;
            let booked = books.book(code).is_some();
            let threads = form.threads(leaves.is_some());
            let pipeline = made(&function(own).0, listed, leaves, booked, threads)?;
            if pipeline.buffer_data_size(3) != Some(SHAPE_BYTES) {
                return Err(refused(format!(
                    "{form:?} reads {:?} bytes of words",
                    pipeline.buffer_data_size(3)
                )));
            }
            pipelines.insert(own, pipeline);
        }
        Ok(Self { pipelines, coders })
    }

    /// **The codes of `rows` rows of `f32` at the byte `from` of `room`**, laid as `coded` says from the byte `to` on.
    ///
    /// # Errors
    ///
    /// A range past the buffer.
    pub(super) fn codes<'a>(
        &'a self,
        room: &'a mut MetalBuffer,
        (from, to): (usize, usize),
        (rows, coded): (usize, CodedRows),
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let width = coded.width;
        if rows == 0 || rows > coded.rows || from + rows * width * 4 > to {
            return Err(refused(format!("codes of {rows} rows of {width}")));
        }
        let shape = coder(room, (from, to), coded, (0, 1))?;
        Ok(MetalDispatch::checked(
            &self.coders[coded.code as usize][0],
            vec![MetalBinding::Write(room), MetalBinding::Inline(shape)],
            [(width / BLOCK).div_ceil(32), rows, 1],
            [32, 1, 1],
        ))
    }

    /// **The codes of `tiles` listed tiles' jobs** as a unit's form reads them beside `part`: eight rows a tile, in a band of
    /// its own from the byte `to` on. The jobs' inputs are the rows from the byte `from` on, `picks` slots to one; `grid`
    /// counts the tiles from the `first` on.
    ///
    /// # Errors
    ///
    /// A range past a buffer.
    pub(super) fn banded<'a>(
        &'a self,
        part: NanoPlace,
        room: &'a mut MetalBuffer,
        (from, to): (usize, usize),
        (list, first, tiles, picks): (&'a MetalBuffer, usize, usize, usize),
        grid: (&'a MetalBuffer, usize),
    ) -> Result<MetalDispatch<'a>, MetalError> {
        if tiles == 0
            || !matches!(picks, 1 | ROUTE_PICKS)
            || list.byte_len() < (first + tiles) * TILE_WORDS * 4
        {
            return Err(refused(format!(
                "codes of {tiles} tiles from {first} on, {picks} slots a row"
            )));
        }
        let coded = CodedRows::halves(part, 8 * tiles);
        let shape = coder(room, (from, to), coded, (first, picks))?;
        MetalDispatch::counted(
            &self.coders[coded.code as usize][1],
            vec![
                MetalBinding::Write(room),
                MetalBinding::Inline(shape),
                MetalBinding::Read(list),
            ],
            grid,
            [32, 1, 1],
        )
    }

    /// The threadgroups that code a tile's eight rows of `width` columns.
    pub(super) const fn banded_groups(width: usize) -> usize {
        8 * width / BLOCK / 32
    }

    /// **`part` times rows by one form.** A few rows' form reads consecutive rows as they come, in `f32`, and listed ones as
    /// [`CodedRows::whole`], as [`CodedForm::Wide`] reads consecutive ones; the units' forms read [`CodedRows::halves`], listed ones as [`Self::banded`] lays them.
    ///
    /// # Errors
    ///
    /// A part no form reads, one that was not compiled, or a range past a buffer.
    pub(super) fn answer<'a>(
        &'a self,
        form: CodedForm,
        stored: UnitMatrix<'a>,
        x: MetalView<'a>,
        y: MetalViewMut<'a>,
        from: CodedInputs<'a>,
        answer: CodedAnswer,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let part = stored.part;
        admit(part).map_err(refused)?;
        let listed = matches!(from, CodedInputs::Jobs { .. });
        let rows = if listed {
            admit_experts(part).map_err(refused)?;
            part.rows / EXPERTS
        } else {
            part.rows
        };
        let (count, first, picks, tiles, walked, answers, skips) = match from {
            CodedInputs::Rows { count, laid } => {
                if laid < count {
                    return Err(refused(format!("{count} rows of {laid}")));
                }
                let tiles = count.div_ceil(form.inputs());
                (count, 0, 1, tiles, laid, count, 0)
            }
            CodedInputs::Jobs {
                list,
                first,
                tiles,
                picks,
                slots,
                skips,
                ..
            } => {
                // the kernels divide a slot by one or by ten
                if !matches!(picks, 1 | ROUTE_PICKS)
                    || list.byte_len() < (first + tiles) * TILE_WORDS * 4
                    || skips > 0 && !matches!(form, CodedForm::Lines { .. })
                {
                    return Err(refused(format!(
                        "{tiles} tiles from {first} on, {picks} slots a row, but for {skips}"
                    )));
                }
                (0, first, picks, tiles, slots.div_ceil(picks), slots, skips)
            }
        };
        let few = form.on_vectors();
        let coded = match (few, listed) {
            (true, _) => CodedRows::whole(part.width, walked),
            (false, false) => CodedRows::halves(part, walked),
            (false, true) => form.read(part, tiles),
        };
        let leaves = answer.leaves();
        let tall = form.tall(leaves.is_some());
        let (behind, written, fits) = match answer {
            CodedAnswer::Codes(own) => {
                let rows_left = if few { answers } else { 8 * tiles };
                let laid = own.rows >= rows_left && few == (own.code == Code::Whole);
                let block = own.width == rows && tall == BLOCK;
                (own.sizes(), own.bytes(), listed && laid && block)
            }
            _ => (0, answers * rows * 4, true),
        };
        let ready = matches!(form, CodedForm::Wide { .. });
        let whole = matches!(form, CodedForm::Few { .. })
            || rows.is_multiple_of(tall)
                && form.fills(part.width)
                && (few || !listed || form.inputs() == 8);
        let read = if !listed && matches!(form, CodedForm::Few { .. }) {
            count * part.width * 4
        } else {
            coded.bytes()
        };
        if tiles == 0
            || !whole
            || ready && (listed || !matches!(part.code, 8 | TILED) || count != form.inputs())
            || !fits
            || !x.offset().is_multiple_of(16)
            || !y.offset().is_multiple_of(16)
            || x.byte_len() < read
            || y.byte_len() < written
            || u32::try_from(answers * rows).is_err()
        {
            return Err(refused(format!(
                "{form:?} of {walked} rows of {} into {answers} rows of {rows} as {answer:?}, over {} and {} bytes",
                part.width,
                x.byte_len(),
                y.byte_len()
            )));
        }
        let pipeline = self.pipelines.get(&(part.code, listed, form, leaves));
        let pipeline = pipeline.ok_or_else(|| {
            refused(format!(
                "GGUF type {} in {form:?} is not compiled",
                part.code
            ))
        })?;
        let shape = [
            part.width,
            rows,
            count,
            coded.sizes(),
            rows * part.stride,
            first,
            picks,
            usize::from(answer != CodedAnswer::Sums),
            behind,
            skips,
        ];
        let mut bindings = vec![
            MetalBinding::ReadAt(part.view(stored.arena)?),
            MetalBinding::ReadAt(x),
            MetalBinding::WriteAt(y),
            MetalBinding::Inline(super::words(shape.map(|word| word as u32))),
        ];
        let threads = [form.threads(leaves.is_some()), 1, 1];
        let list = match from {
            CodedInputs::Jobs { list, .. } => Some(list),
            // the book is bound behind a list, and consecutive rows have none: nothing reads the place
            CodedInputs::Rows { .. } => stored.book,
        };
        bindings.extend(list.into_iter().chain(stored.book).map(MetalBinding::Read));
        if let CodedInputs::Jobs {
            grid: Some(grid), ..
        } = from
        {
            return MetalDispatch::counted(pipeline, bindings, grid, threads);
        }
        let grid = [rows.div_ceil(tall), tiles, 1];
        Ok(MetalDispatch::checked(pipeline, bindings, grid, threads))
    }
}
