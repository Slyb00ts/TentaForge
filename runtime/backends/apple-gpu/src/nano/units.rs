// =============================================================================
// File: nano/units.rs
// Description: NemoChonk Nano's prompt products on the matrix units: FP16 rows times the codes the file stores, for a
//              block's matrices and for the listed jobs of its experts, and the definition the units are held to.
// Example: let job = units.rows(part, arena, (x, y), rows, UnitAnswer::Sums, wide)?;
// =============================================================================

//! **The definition.** An input is FP16. A run of columns, 32 of an 8-bit or a 4-bit float type and 128 of any other, has as
//! many products of an input and a weight, each exact in `f32`, and [`run_sum`] adds them in the order the matrix unit does.
//! The answer starts at zero and takes a run's sum times the run's scale in one fused step, runs in column order. The
//! weights are the stored codes where the units read those; of a K or an IQ type each is the code times its small
//! multipliers, in FP16, the scale apart ([`UnitWeights`]). An MXFP4 block's products stand in the order of its bytes' nibbles
//! ([`nibble`]). Nothing of it names another row, so a row's bits are its own in every tile.

use crate::device::{
    MetalBinding, MetalBuffer, MetalDevice, MetalDispatch, MetalPipeline, MetalView, MetalViewMut,
};
use crate::error::MetalError;
use crate::nano_price::{
    BANDED, BYTE_ROWS, BYTE_SIZES, COLUMNS, EXPERTS, LATENT_CHANNELS, LISTED, MODEL_WIDTH,
    TILE_JOBS, TILED, WIDE, unit_types,
};

use super::plan::NanoPlace;
use super::products::NanoTiles;

const NAME: &str = "nano_units";

/// The bytes of the kernels' `NanoUnit`.
const WORDS: usize = 16;

/// The input rows of a tile.
const WIDE_ROWS: usize = 64;
const NARROW_ROWS: usize = 16;

/// **A form the units are compiled in**: a GGUF type, the matrix rows of a threadgroup, and whether the inputs are the
/// experts' listed jobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct UnitForm {
    code: u32,
    tall: usize,
    listed: bool,
    /// Whether the inputs are the rows' INT8 codes.
    bytes: bool,
}

/// Where the INT8 codes of a slot's rows begin, and their scales: bytes behind the rows' FP16 values.
pub(super) type BytesAt = [usize; 2];

/// The matrix rows a threadgroup may have, the most first. The listed jobs of a type a tile decodes take 32: few of them
/// share a decode, and with 64 sixteen jobs took 1.4 times as long.
const HEIGHTS: [usize; 4] = [64, 32, 24, 8];

impl UnitForm {
    /// **The form that answers `part`**: the tallest whose threadgroups its rows fill, or the shortest where they fill none.
    fn of(part: NanoPlace, listed: bool) -> Option<Self> {
        let rows = if listed {
            part.rows / EXPERTS
        } else {
            part.rows
        };
        let form = |tall: usize| Self {
            code: part.code,
            tall,
            listed,
            bytes: false,
        };
        HEIGHTS
            .into_iter()
            .map(form)
            .filter(|form| form.kernel().is_some())
            .find(|form| rows.is_multiple_of(form.tall) || (form.tall == 8 && rows < 8))
    }

    /// The form that answers `part` over the INT8 codes of its rows, where there is one: a `Q8_0` matrix in tiles.
    fn over_bytes(part: NanoPlace) -> Option<Self> {
        let form = Self {
            bytes: true,
            ..Self::of(part, false)?
        };
        (form.code == TILED).then_some(form)
    }

    /// The kernels' name for how the form's weights are read, or none where there is no such form.
    const fn kernel(self) -> Option<&'static str> {
        Some(match (self.code, self.tall, self.listed) {
            (0, 64 | 8, false) => "NanoF32",
            (1, 64 | 24, false) => "NanoF16",
            (8, 64, _) | (8, 24, false) => "NanoQ8",
            (TILED, 64, false) => "NanoTiled",
            (30, 64 | 24, false) => "NanoBf16",
            (30, 8, false) => "NanoFewBf16",
            (BANDED, 64, true) => "NanoBanded",
            (COLUMNS, 64, true) => "NanoColumns",
            (12, 64, false) | (12, 32, true) => "NanoK<12>",
            (13, 64, false) | (13, 32, true) => "NanoK<13>",
            (14, 64, false) | (14, 32, true) => "NanoQ6K",
            (16, 64, false) | (16, 32, true) => "NanoIQ<16>",
            (17, 64, false) | (17, 32, true) => "NanoIQ<17>",
            (18, 64, false) | (18, 32, true) => "NanoIQ<18>",
            (19, 64, false) | (19, 32, true) => "NanoIQ<19>",
            (21, 64, false) | (21, 32, true) => "NanoIQ<21>",
            (22, 64, false) | (22, 32, true) => "NanoIQ<22>",
            (23, 64, false) | (23, 32, true) => "NanoIQ<23>",
            _ => return None,
        })
    }

    /// The input rows and the threads of its tiles, the tallest first.
    const fn tiles(self) -> &'static [(usize, usize)] {
        match (self.listed, self.tall) {
            (true, 64) => &[(TILE_JOBS[0], 128), (TILE_JOBS[1], 64), (TILE_JOBS[2], 64)],
            (true, _) => &[(TILE_JOBS[0], 64), (TILE_JOBS[1], 64), (TILE_JOBS[2], 64)],
            (false, 64) => &[(WIDE_ROWS, 128), (NARROW_ROWS, 64)],
            _ => &[(WIDE_ROWS, 64), (NARROW_ROWS, 32)],
        }
    }

    /// The function that answers tiles of `inputs` rows.
    fn function(self, inputs: usize) -> String {
        if self.bytes {
            return format!("nano_unit_bytes_{inputs}_{}", self.tall);
        }
        let kind = if self.listed { "jobs" } else { "rows" };
        format!("nano_unit_{kind}_{}_{inputs}_{}", self.code, self.tall)
    }

    /// The lines that compile it, behind the kernels' text.
    fn lines(self) -> impl Iterator<Item = String> {
        let kind = if self.listed { "JOBS" } else { "ROWS" };
        let name = self.kernel().unwrap_or_default();
        self.tiles().iter().map(move |&(inputs, threads)| {
            let (code, tall, groups) = (self.code, self.tall, threads / 32);
            if self.bytes {
                return format!("NANO_BYTES({inputs}, {tall}, {groups})\n");
            }
            format!("NANO_{kind}({name}, {code}, {inputs}, {tall}, {groups})\n")
        })
    }
}

/// **The threadgroups that answer a tile of expert bank `part`.** A bank no form reads has none.
pub(super) fn across(part: NanoPlace) -> usize {
    UnitForm::of(part, true).map_or(0, |form| part.rows / EXPERTS / form.tall)
}

/// A stored matrix: its place, the arena it lies in and the book of its type, where it has one.
#[derive(Clone, Copy)]
pub(super) struct UnitMatrix<'a> {
    pub(super) part: NanoPlace,
    pub(super) arena: &'a MetalBuffer,
    pub(super) book: Option<&'a MetalBuffer>,
}

/// What a product writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum UnitAnswer {
    /// Its sums, in `f32`.
    Sums,
    /// The clipped squared activation of each, in FP16.
    Activations,
    /// The same, a row's in the order an MXFP4 product reads them.
    Crossed,
    /// Its sums in FP16: a prompt row's queries, which the matrix units take in turn.
    Queries,
    /// The first of the vision tower's, whose rows are two of FP16 each, the values and 2048 times what their rounding
    /// left: its sums added to what stands in their place, in `f32`.
    Added,
    /// Its sums in FP16.
    Halves,
    /// The same, two neighbours turned by their row's place in a picture ([`Beside::Turns`]).
    Turned,
    /// Its sums times the SiLU of another matrix's ([`Beside::Gate`]), as two rows of FP16.
    Gated,
    /// Its sums, in `f32`.
    Joined,
}

/// What an answer of the vision tower's reads besides its matrix and its rows.
#[derive(Clone, Copy)]
pub(super) enum Beside<'a> {
    Nothing,
    /// (cos, sin) of the first half of a head's pairs at every row of patches, then of the second half at every column;
    /// and the patches across, the sides of that table, the pairs of a head and the patch of row zero.
    Turns(&'a MetalBuffer, [usize; 4]),
    /// The gate's matrix, of the shape and the type of the product's own.
    Gate(NanoPlace),
}

impl UnitAnswer {
    /// What a text model's products write.
    pub(super) const TEXT: [Self; 4] =
        [Self::Sums, Self::Activations, Self::Crossed, Self::Queries];
    /// What the vision tower's do, and the sums the known question asks for.
    pub(super) const PICTURE: [Self; 6] = [
        Self::Sums,
        Self::Added,
        Self::Halves,
        Self::Turned,
        Self::Gated,
        Self::Joined,
    ];

    /// The FP16 rows that hold a row.
    const fn parts(self) -> usize {
        match self {
            Self::Sums | Self::Activations | Self::Crossed | Self::Queries => 1,
            Self::Added | Self::Halves | Self::Turned | Self::Gated | Self::Joined => 2,
        }
    }

    /// The bytes of an answer.
    pub(super) const fn bytes(self) -> usize {
        match self {
            Self::Sums | Self::Added | Self::Joined | Self::Gated => 4,
            Self::Activations | Self::Crossed | Self::Queries | Self::Halves | Self::Turned => 2,
        }
    }

    /// The activations as the product with `part` reads them.
    pub(super) const fn read_by(part: NanoPlace) -> Self {
        if crossed(part) {
            Self::Crossed
        } else {
            Self::Activations
        }
    }
}

/// Whether the units read `part`'s inputs in the order of [`nibble`].
pub(super) const fn crossed(part: NanoPlace) -> bool {
    matches!(part.code, BANDED | COLUMNS)
}

/// One form at its tile heights, the tallest first, by what it writes.
struct Unit {
    form: UnitForm,
    tiles: Vec<Vec<(UnitAnswer, MetalPipeline)>>,
}

/// The compiled products of one load.
pub(super) struct NanoUnits {
    units: Vec<Unit>,
    /// What codes a slot's rows, where a product reads the codes.
    coder: Option<MetalPipeline>,
}

fn refused(reason: String) -> MetalError {
    MetalError::InvalidShape {
        kernel: NAME,
        reason,
    }
}

/// The dispatches that answer `rows` consecutive rows: `(first, count, whether in the wide tile)`. A tail of more than
/// two narrow tiles costs less as one wide tile that is not full.
pub(super) fn tiles_of(rows: usize) -> impl Iterator<Item = (usize, usize, bool)> {
    let (tall, short) = (WIDE_ROWS, NARROW_ROWS);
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
    /// **Compiles the products of `parts`**, each with whether its inputs are listed, for the `answers` named, **and holds
    /// the units to the definition** on a known question.
    ///
    /// # Errors
    ///
    /// A part no form reads, a device or a system without the operation, or one whose units add in another order.
    pub(super) fn compile(
        device: &MetalDevice,
        parts: impl IntoIterator<Item = (NanoPlace, bool)>,
        answers: &[UnitAnswer],
        books: &NanoTiles,
        bytes: &[NanoPlace],
    ) -> Result<Self, MetalError> {
        let mut forms = Vec::new();
        for (part, listed) in parts {
            let form = Self::admit(part, listed)?;
            if !forms.contains(&form) {
                forms.push(form);
            }
        }
        if let Some(form) = bytes.iter().copied().find_map(UnitForm::over_bytes) {
            forms.push(form);
        }
        let mut source = concat!(
            include_str!("../nano_math.metal"),
            "\n",
            include_str!("../nano_units.metal")
        )
        .to_owned();
        source.extend(forms.iter().flat_map(|form| form.lines()));
        let library = device.compile_packed_numeric(&source)?;
        let unit = |form: UnitForm| {
            let booked = u32::from(books.book(form.code).is_some());
            let kernel = |&(inputs, threads): &(usize, usize)| {
                let name = form.function(inputs);
                let made = |&answer: &UnitAnswer| {
                    let pipeline =
                        device.pipeline_with(&library, &name, &[answer as u32, booked])?;
                    let maximum = pipeline.max_threads_per_threadgroup();
                    if maximum < threads || pipeline.buffer_data_size(3) != Some(WORDS) {
                        return Err(MetalError::InvalidThreadgroup {
                            requested: threads,
                            maximum,
                        });
                    }
                    Ok((answer, pipeline))
                };
                answers.iter().map(made).collect::<Result<_, MetalError>>()
            };
            let tiles = form.tiles().iter().map(kernel).collect::<Result<_, _>>()?;
            Ok::<_, MetalError>(Unit { form, tiles })
        };
        let coder = forms.iter().any(|form| form.bytes);
        let coder = coder.then(|| device.pipeline_with(&library, "nano_byte_codes", &[0, 0]));
        let own = Self {
            units: forms.into_iter().map(unit).collect::<Result<_, _>>()?,
            coder: coder.transpose()?,
        };
        own.answers_the_definition(device, books)?;
        Ok(own)
    }

    /// The form of a part the units read.
    fn admit(part: NanoPlace, listed: bool) -> Result<UnitForm, MetalError> {
        super::products::admit(part).map_err(refused)?;
        if listed {
            super::products::admit_experts(part).map_err(refused)?;
        }
        UnitForm::of(part, listed).ok_or_else(|| {
            refused(format!(
                "GGUF type {} in {} rows is no matrix the units read",
                part.code, part.rows
            ))
        })
    }

    /// The compiled kernel of `part` for a tile of height `at` of its form's, its input rows and its threads.
    fn unit(
        &self,
        part: NanoPlace,
        listed: bool,
        at: usize,
        answer: UnitAnswer,
    ) -> Result<(&MetalPipeline, UnitForm, (usize, usize)), MetalError> {
        self.unit_of(Self::admit(part, listed)?, at, answer)
    }

    fn unit_of(
        &self,
        form: UnitForm,
        at: usize,
        answer: UnitAnswer,
    ) -> Result<(&MetalPipeline, UnitForm, (usize, usize)), MetalError> {
        let own = self.units.iter().find(|unit| unit.form == form);
        let own = own.and_then(|unit| unit.tiles.get(at).zip(form.tiles().get(at)));
        own.and_then(|(kernels, &tile)| {
            let kernel = kernels.iter().find(|kernel| kernel.0 == answer)?;
            Some((&kernel.1, form, tile))
        })
        .ok_or_else(|| {
            refused(format!(
                "{answer:?} of tile {at} of {form:?} was not compiled"
            ))
        })
    }

    /// **`part` times `count` of the FP16 rows of `x` from `first` on**, as [`tiles_of`] cuts them, answers behind one
    /// another in `y`.
    ///
    /// # Errors
    ///
    /// A part the units do not read, or a range past a buffer.
    pub(super) fn rows<'a>(
        &'a self,
        stored: UnitMatrix<'a>,
        (x, y): (MetalView<'a>, &'a mut MetalBuffer),
        run: (usize, usize, bool),
        answer: UnitAnswer,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let whole = y.byte_len();
        let sides = (x, MetalViewMut::new(y, 0, whole)?);
        self.pictured(stored, sides, run, answer, Beside::Nothing)
    }

    /// Whether a prompt row takes `part` over its INT8 codes.
    pub(super) fn over_bytes(&self, part: NanoPlace) -> bool {
        self.coder.is_some() && UnitForm::over_bytes(part).is_some()
    }

    /// **The INT8 codes of `count` FP16 rows of `width` channels** from `first` on, laid with their scales at `lie` in the slot
    /// that holds them.
    ///
    /// # Errors
    ///
    /// A load that compiled no product over them, a width of no whole blocks, or a slot without the room.
    pub(super) fn codes<'a>(
        &'a self,
        room: &'a mut MetalBuffer,
        width: usize,
        (first, count): (usize, usize),
        lie: BytesAt,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        const THREADS: usize = 256;
        let kernel = self
            .coder
            .as_ref()
            .ok_or_else(|| refused("no product reads INT8 rows".to_owned()))?;
        let ([codes, sizes], rows) = (lie, first + count);
        if count == 0
            || !width.is_multiple_of(128)
            || rows > BYTE_ROWS
            || rows * width * 2 > codes
            || codes + rows * width > sizes
            || !sizes.is_multiple_of(4)
            || room.byte_len() < sizes + BYTE_SIZES
            || kernel.max_threads_per_threadgroup() < THREADS
        {
            return Err(refused(format!(
                "the codes of {rows} rows of {width} at {lie:?} of {} bytes",
                room.byte_len()
            )));
        }
        let whole = room.byte_len();
        let words = [width, first, codes, sizes].map(|word| word as u32);
        Ok(MetalDispatch::checked(
            kernel,
            vec![
                MetalBinding::WriteAt(MetalViewMut::new(room, 0, whole)?),
                MetalBinding::Inline(super::words(words)),
            ],
            [count, 1, 1],
            [THREADS, 1, 1],
        ))
    }

    /// **`part` times rows whose INT8 codes lie at `lie` of `x`**, as [`Self::rows`] answers FP16 ones.
    ///
    /// # Errors
    ///
    /// As [`Self::rows`], or an answer in another order than the rows'.
    pub(super) fn over<'a>(
        &'a self,
        stored: UnitMatrix<'a>,
        (x, y): (&'a MetalBuffer, &'a mut MetalBuffer),
        lie: BytesAt,
        (first, count, wide): (usize, usize, bool),
        answer: UnitAnswer,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let part = stored.part;
        super::products::admit(part).map_err(refused)?;
        let form = UnitForm::over_bytes(part)
            .filter(|_| answer != UnitAnswer::Crossed && answer.parts() == 1)
            .ok_or_else(|| refused(format!("{answer:?} of {part:?} over INT8 rows")))?;
        let (kernel, _, (tall, threads)) = self.unit_of(form, usize::from(!wide), answer)?;
        let ([codes, sizes], begins) = (lie, first / tall * tall);
        // a tile reads its whole height, and stands inside one band of the codes: the first may begin before the first row
        let tiles = (first + count - begins).div_ceil(tall);
        let read = begins + tiles * tall;
        if count == 0
            || read > BYTE_ROWS
            || codes + read * part.width > sizes
            || x.byte_len() < sizes + BYTE_SIZES
            || y.byte_len() < (first + count) * part.rows * answer.bytes()
        {
            return Err(refused(format!(
                "{count} INT8 rows from {first} on of {} into {} bytes",
                part.width,
                y.byte_len()
            )));
        }
        let whole = y.byte_len();
        let words = [part.width, part.rows, first, count].map(|word| word as u32);
        Ok(MetalDispatch::checked(
            kernel,
            vec![
                MetalBinding::ReadAt(part.view(stored.arena)?),
                MetalBinding::ReadAt(MetalView::new(x, codes, sizes - codes)?),
                MetalBinding::WriteAt(MetalViewMut::new(y, 0, whole)?),
                MetalBinding::Inline(super::words(words)),
                MetalBinding::ReadAt(MetalView::new(x, sizes, BYTE_SIZES)?),
            ],
            [part.rows / form.tall, tiles, 1],
            [threads, 1, 1],
        ))
    }

    /// **The same into a part of a buffer**, an answer that reads something `beside` its matrix and its rows among them.
    /// The run counts rows of FP16, two of them a row for a picture's answers.
    ///
    /// # Errors
    ///
    /// As [`Self::rows`], or an answer without what it reads.
    pub(super) fn pictured<'a>(
        &'a self,
        stored: UnitMatrix<'a>,
        (x, y): (MetalView<'a>, MetalViewMut<'a>),
        (first, count, wide): (usize, usize, bool),
        answer: UnitAnswer,
        beside: Beside<'a>,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let (part, parts) = (stored.part, answer.parts());
        let (kernel, form, (tall, threads)) = self.unit(part, false, usize::from(!wide), answer)?;
        let tiles = count.div_ceil(tall);
        // a tile reads its whole height
        if count == 0
            || x.byte_len() < (first + tiles * tall) * part.width * 2
            || y.byte_len() < (first + count) / parts * part.rows * answer.bytes()
            || u32::try_from((first + tiles * tall) * part.width.max(part.rows)).is_err()
        {
            return Err(refused(format!(
                "{count} rows from {first} on of {} into {} bytes",
                part.width,
                y.byte_len()
            )));
        }
        if !first.is_multiple_of(parts) || !count.is_multiple_of(parts) {
            return Err(refused(format!(
                "{answer:?} of {count} rows from {first} on"
            )));
        }
        let words = [part.width, part.rows, first, count].map(|word| word as u32);
        let mut bindings = vec![
            MetalBinding::ReadAt(part.view(stored.arena)?),
            MetalBinding::ReadAt(x),
            MetalBinding::WriteAt(y),
            MetalBinding::Inline(super::words(words)),
        ];
        bindings.extend(stored.book.map(MetalBinding::Read));
        if !matches!(beside, Beside::Nothing) && stored.book.is_none() {
            // what stands beside is bound behind the book, and this type has none: nothing reads the place
            bindings.push(MetalBinding::ReadAt(part.view(stored.arena)?));
        }
        match (answer, beside) {
            (UnitAnswer::Turned, Beside::Turns(table, picture)) => {
                let [across, sides, pairs, from] = picture;
                // a head's pairs are whole in a row, and every patch the tiles reach has a place in the table
                if across == 0
                    || pairs == 0
                    || !part.rows.is_multiple_of(2 * pairs)
                    || across > sides
                    || (from + (first + count) / parts).div_ceil(across) > sides
                    || table.byte_len() < sides * pairs * 8
                {
                    return Err(refused(format!(
                        "turns by {picture:?} of {} rows",
                        part.rows
                    )));
                }
                bindings.push(MetalBinding::Read(table));
                bindings.push(MetalBinding::Inline(super::words(
                    picture.map(|word| word as u32),
                )));
            }
            (UnitAnswer::Gated, Beside::Gate(gate)) => {
                let same = |own: NanoPlace| (own.code, own.width, own.rows, own.stride);
                super::products::admit(gate).map_err(refused)?;
                if same(gate) != same(part) {
                    return Err(refused("a gate of another shape or type".to_owned()));
                }
                bindings.push(MetalBinding::ReadAt(gate.view(stored.arena)?));
            }
            (UnitAnswer::Turned | UnitAnswer::Gated, _)
            | (_, Beside::Turns(..) | Beside::Gate(_)) => {
                return Err(refused(format!("{answer:?} beside something else")));
            }
            _ => {}
        }
        Ok(MetalDispatch::checked(
            kernel,
            bindings,
            [part.rows.div_ceil(form.tall), tiles, 1],
            [threads, 1, 1],
        ))
    }

    /// **The experts of `stored` times the jobs `tiles` lists** from tile `listed` on, all of height `height` of
    /// [`TILE_JOBS`], as many as `grid` holds: a grid of threadgroups at a byte of a buffer the device wrote. `jobs` rows
    /// lie in `x` and are answered in `y`.
    ///
    /// # Errors
    ///
    /// As [`Self::rows`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn jobs<'a>(
        &'a self,
        stored: UnitMatrix<'a>,
        (x, y): (&'a MetalBuffer, &'a mut MetalBuffer),
        (tiles, listed, height): (&'a MetalBuffer, usize, usize),
        (grid, at): (&'a MetalBuffer, usize),
        jobs: usize,
        answer: UnitAnswer,
    ) -> Result<MetalDispatch<'a>, MetalError> {
        let part = stored.part;
        let rows = part.rows / EXPERTS;
        let (kernel, _, (tall, threads)) = self.unit(part, true, height, answer)?;
        if jobs == 0
            || x.byte_len() < (jobs + tall - 1) * part.width * 2
            || y.byte_len() < jobs * rows * answer.bytes()
            || tiles.byte_len() < (listed + LISTED) * 12
            || u32::try_from((jobs + tall) * part.width.max(rows)).is_err()
        {
            return Err(refused(format!(
                "{jobs} jobs of {} into {} bytes",
                part.width,
                y.byte_len()
            )));
        }
        let words = [part.width, rows, listed, 0].map(|word| word as u32);
        let bindings = [
            MetalBinding::ReadAt(part.view(stored.arena)?),
            MetalBinding::Read(x),
            MetalBinding::Write(y),
            MetalBinding::Inline(super::words(words)),
            MetalBinding::Read(tiles),
        ];
        let book = stored.book.map(MetalBinding::Read);
        MetalDispatch::counted(
            kernel,
            bindings.into_iter().chain(book).collect(),
            (grid, at),
            [threads, 1, 1],
        )
    }

    /// **The units held to the definition.** Metal states no order for the sum of a matrix operation, and every bit of
    /// a prompt rests on it: sums of values of one size round at nearly every step, so another order shows in nearly
    /// every answer. Every tile height of every form answers the same rows.
    fn answers_the_definition(
        &self,
        device: &MetalDevice,
        books: &NanoTiles,
    ) -> Result<(), MetalError> {
        const INPUTS: usize = 83;
        let width = LATENT_CHANNELS;
        let mut draw = Draw::new();
        let rows = draw.halves(INPUTS.next_multiple_of(WIDE_ROWS) * width);
        let x = held(device, &half_bytes(&rows))?;
        for unit in &self.units {
            let form = unit.form;
            // one short of a threadgroup's where its matrices may be
            let tall = if form.tall == 8 { 5 } else { form.tall };
            let part = NanoPlace {
                at: 0,
                code: form.code,
                width,
                rows: if form.listed { EXPERTS * tall } else { tall },
                stride: stride(form.code, width),
            };
            let weights = UnitWeights::of(form.code)?;
            if form.bytes {
                // as wide as the trunk: a row's greatest is then in any of the coder's SIMD groups, which 768 columns do not fill
                let width = MODEL_WIDTH;
                let stride = stride(form.code, width);
                let part = NanoPlace {
                    width,
                    stride,
                    ..part
                };
                let stored = draw.weights(part);
                let rows = draw.halves(INPUTS.next_multiple_of(WIDE_ROWS) * width);
                self.answers_over_bytes(device, (part, &stored), &rows, INPUTS)?;
                continue;
            }
            let stored = draw.weights(part);
            let matrix = held(device, &stored)?;
            let own = UnitMatrix {
                part,
                arena: &matrix,
                book: books.book(form.code),
            };
            if !form.listed {
                let wanted = weights.answers(&stored, &rows[..INPUTS * width], width);
                for wide in [true, false] {
                    let mut y = device.allocate(INPUTS * tall * 4)?;
                    let run = (0, INPUTS, wide);
                    let sides = (MetalView::new(&x, 0, x.byte_len())?, &mut y);
                    device.run(&[self.rows(own, sides, run, UnitAnswer::Sums)?])?;
                    Self::compare(device, &y, &wanted, (form, usize::from(!wide)))?;
                }
                if form.tall == 64 && unit.tiles[0].iter().any(|own| own.0 == UnitAnswer::Turned) {
                    self.answers_a_picture(device, own, &x, &wanted)?;
                }
                continue;
            }
            // two experts are asked, the first and the last
            let jobs = [(0u32, 0u32, 13u32), (EXPERTS as u32 - 1, 13, 3)];
            let mut list = vec![0; LISTED * 3];
            for (at, &(expert, first, count)) in jobs.iter().enumerate() {
                list[3 * at..][..3].copy_from_slice(&[expert, first, count]);
            }
            let tiles = held(device, &super::words(list))?;
            let grid = held(device, &super::words([1, jobs.len() as u32, 1]))?;
            let mut wanted = Vec::new();
            for (expert, first, count) in jobs {
                let bytes = tall * part.stride;
                let own = &stored[expert as usize * bytes..][..bytes];
                let rows = &rows[first as usize * width..][..count as usize * width];
                wanted.extend(weights.answers(own, rows, width));
            }
            for height in 0..TILE_JOBS.len() {
                let mut y = device.allocate(16 * tall * 4)?;
                device.run(&[self.jobs(
                    own,
                    (&x, &mut y),
                    (&tiles, 0, height),
                    (&grid, 0),
                    16,
                    UnitAnswer::Sums,
                )?])?;
                Self::compare(device, &y, &wanted, (form, height))?;
            }
        }
        Ok(())
    }

    /// **The known question over INT8 rows**: the codes of the first `inputs` rows and the answers over them, in tiles of
    /// either height.
    fn answers_over_bytes(
        &self,
        device: &MetalDevice,
        (part, stored): (NanoPlace, &[u8]),
        rows: &[f32],
        inputs: usize,
    ) -> Result<(), MetalError> {
        let lie = [rows.len() * 2, rows.len() * 3];
        let mut room = device.allocate(lie[1] + BYTE_SIZES)?;
        let halves = half_bytes(rows);
        room.as_bytes_mut()[..halves.len()].copy_from_slice(&halves);
        device.run(&[self.codes(&mut room, part.width, (0, inputs), lie)?])?;
        let matrix = held(device, stored)?;
        let own = UnitMatrix {
            part,
            arena: &matrix,
            book: None,
        };
        let wanted = byte_answers(stored, &rows[..inputs * part.width], part.width);
        for wide in [true, false] {
            let mut y = device.allocate(inputs * part.rows * 4)?;
            let run = (0, inputs, wide);
            device.run(&[self.over(own, (&room, &mut y), lie, run, UnitAnswer::Sums)?])?;
            let form = UnitForm::over_bytes(part)
                .ok_or_else(|| refused(format!("{part:?} over INT8 rows")))?;
            Self::compare(device, &y, &wanted, (form, usize::from(!wide)))?;
        }
        Ok(())
    }

    /// **The known question as a picture's rows**, two behind one another a row, the units' `sums` over each known: the
    /// second's over 2048 is added to the first's in one step, to the bit; and one thread holds both answers of a pair,
    /// which Metal leaves to the device: a pair turned by a right angle is the pair changed about, one of them with its
    /// sign.
    fn answers_a_picture(
        &self,
        device: &MetalDevice,
        stored: UnitMatrix<'_>,
        x: &MetalBuffer,
        sums: &[f32],
    ) -> Result<(), MetalError> {
        let width = stored.part.rows;
        let pairs = sums.chunks_exact(2 * width);
        let rows = pairs.len();
        let wanted: Vec<f32> = pairs
            .flat_map(|own| (0..width).map(|at| own[width + at].mul_add(1. / 2048., own[at])))
            .collect();
        let turns = [0f32, 1.].map(f32::to_le_bytes).concat();
        let turns = held(device, &turns.repeat(rows * width / 2))?;
        let picture = Beside::Turns(&turns, [rows, rows, width / 2, 0]);
        let asked = [
            (UnitAnswer::Joined, Beside::Nothing),
            (UnitAnswer::Turned, picture),
        ];
        for (at, wide) in [true, false].into_iter().enumerate() {
            let [joined, turned] = asked.map(|(answer, beside)| {
                let mut y = device.allocate(rows * width * answer.bytes())?;
                let whole = y.byte_len();
                let sides = (
                    MetalView::new(x, 0, x.byte_len())?,
                    MetalViewMut::new(&mut y, 0, whole)?,
                );
                let run = (0, 2 * rows, wide);
                device.run(&[self.pictured(stored, sides, run, answer, beside)?])?;
                Ok::<_, MetalError>(y)
            });
            let form = Self::admit(stored.part, false)?;
            Self::compare(device, &joined?, &wanted, (form, at))?;
            let turned = turned?;
            let own = turned.as_bytes().as_chunks::<2>().0.iter();
            let own = own.map(|&bytes| tenta_quant::fp16_to_f32(u16::from_le_bytes(bytes)));
            let about = wanted.as_chunks::<2>().0.iter().flat_map(|&[a, b]| [-b, a]);
            // a half is a sum rounded once
            let apart = own.zip(about).filter(|(own, wanted)| {
                let least = f32::from_bits(0x3380_0000);
                let near = (own - wanted).abs() <= wanted.abs() / 1024. + least;
                !near && wanted.abs() < 65504.
            });
            let count = apart.count();
            if count > 0 {
                return Err(MetalError::KernelSelfTest {
                    device: device.identity().name.clone(),
                    kernel: NAME,
                    detail: format!(
                        "{count} answers of GGUF type {} are not turned with their neighbour",
                        stored.part.code
                    ),
                });
            }
        }
        Ok(())
    }

    fn compare(
        device: &MetalDevice,
        own: &MetalBuffer,
        wanted: &[f32],
        (form, at): (UnitForm, usize),
    ) -> Result<(), MetalError> {
        let own = super::floats(own.as_bytes());
        let mut apart = own
            .iter()
            .zip(wanted)
            .filter(|(own, wanted)| own.to_bits() != wanted.to_bits());
        let first = apart.next();
        if first.is_none() && own.len() == wanted.len() {
            return Ok(());
        }
        Err(MetalError::KernelSelfTest {
            device: device.identity().name.clone(),
            kernel: NAME,
            detail: format!(
                "{} of {} answers of {form:?}'s tiles of {} rows are not the definition's, the first {first:?}",
                usize::from(first.is_some()) + apart.count(),
                wanted.len(),
                form.tiles()[at].0
            ),
        })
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

    /// The stored weights of `part`, its blocks' scales near one another.
    pub(super) fn weights(&mut self, part: NanoPlace) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(part.bytes() + 4);
        while bytes.len() < part.bytes() {
            bytes.extend(self.next().to_le_bytes());
        }
        bytes.truncate(part.bytes());
        let (columns, _) = unit_of(part.code);
        let unit = stride(part.code, 256) / (256 / columns);
        for own in bytes.chunks_exact_mut(unit) {
            let word = self.next();
            // an FP16 of one size, either sign's where the format has one
            let half = |word: u32| (0x1400 + (word & 0x0fff) as u16).to_le_bytes();
            match part.code {
                // values of one size, a BF16's or an FP16's
                0 | 1 | 30 => {
                    let size = if part.code == 0 { 4 } else { 2 };
                    for value in own.chunks_exact_mut(size) {
                        let top = &mut value[size - 2..];
                        top[1] = (top[1] & 0x80) | 0x3e;
                        value[..size - 2].fill(0);
                    }
                }
                39 | BANDED | COLUMNS => own[0] = 118 + (word & 3) as u8,
                14 => own[208..].copy_from_slice(&half(word)),
                12 | 13 => {
                    own[..2].copy_from_slice(&half(word));
                    own[2..4].copy_from_slice(&half(word >> 12));
                }
                _ => own[..2].copy_from_slice(&half(word)),
            }
        }
        let file = bytes.clone();
        crate::nano_order::lay(part.code, part.width / 32, &file, &mut bytes);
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

/// **The sum of a run's products as the matrix unit adds them**: steps of sixteen columns, in a step four groups of two
/// neighbouring pairs eight columns apart, each group added alone and then to the sum.
pub(super) fn run_sum(products: &[f32]) -> f32 {
    let steps = products.as_chunks::<16>().0.iter();
    let groups = steps.flat_map(|step| (0..8).step_by(2).map(move |at| (step, at)));
    groups.fold(0., |sum, (step, at)| {
        sum + ((step[at] + step[at + 1]) + (step[at + 8] + step[at + 9]))
    })
}

/// **Every row of `width` channels times every `Q8_0` row of `stored`, which lies in tiles, over INT8 codes**: a row's greatest
/// magnitude is 127, a code is the nearest, ties to even, and a block's whole sum joins the answer in one fused step with the
/// matrix block's scale, blocks ascending. The row's own scale multiplies the answer once, behind the last block. A row that holds
/// no number has a scale that is none.
pub(super) fn byte_answers(stored: &[u8], rows: &[f32], width: usize) -> Vec<f32> {
    let coded = |row: &[f32]| {
        let most = row
            .iter()
            .fold(0, |most, x| most.max(x.to_bits() & 0x7fff_ffff));
        let most = f32::from_bits(most);
        let (scale, back) = if !most.is_finite() {
            (f32::NAN, 0.)
        } else if most < f32::from_bits(0x0d80_0000) {
            (0., 0.)
        } else {
            (most / 127., 127. / most)
        };
        let code = |x: &f32| {
            if back == 0. {
                0
            } else {
                (x * back).round_ties_even() as i32
            }
        };
        (scale, row.iter().map(code).collect::<Vec<_>>())
    };
    let answer = |(mine, codes): &(f32, Vec<i32>), own: &[u8]| {
        let blocks = own.chunks(34).zip(codes.chunks(32));
        let sum = blocks.fold(0f32, |sum, (block, codes)| {
            let scale = tenta_quant::fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let whole = block[2..].iter().zip(codes);
            let whole: i32 = whole.map(|(&w, code)| i32::from(w as i8) * code).sum();
            (whole as f32).mul_add(scale, sum)
        });
        sum * mine
    };
    let rows = rows.chunks(width).map(coded).collect::<Vec<_>>();
    let stored = crate::nano_order::rows_of(TILED, width, stored);
    let stored = stored.chunks(width / 32 * 34);
    rows.iter()
        .flat_map(|row| stored.clone().map(move |own| answer(row, own)))
        .collect()
}

/// The bytes of `width` columns of a type.
pub(super) fn stride(code: u32, width: usize) -> usize {
    let own = unit_types().find(|own| own.0 == code);
    own.map_or(0, |own| width / 256 * own.1)
}

/// The columns of a stored unit of a type, and of a run.
const fn unit_of(code: u32) -> (usize, usize) {
    match code {
        8 | 39 | BANDED | COLUMNS | TILED => (32, 32),
        1 | 30 => (128, 128),
        _ => (256, 128),
    }
}

/// **How the weights of a type are read for the definition**: of a K or an IQ type by where the numeric registry says each
/// field of a column lies ([`tenta_quant::packed_lanes`]).
pub(super) struct UnitWeights {
    code: u32,
    lanes: Vec<u8>,
}

impl UnitWeights {
    pub(super) fn of(code: u32) -> Result<Self, MetalError> {
        let lanes = match code {
            0 | 1 | 8 | 30 | 39 | BANDED | COLUMNS | TILED => Vec::new(),
            _ => {
                let registry = tenta_quant::NumericRegistry::with_standard_formats()
                    .map_err(|error| refused(format!("the numeric registry: {error}")))?;
                tenta_quant::packed_lanes::compile(&registry, code)
                    .ok_or_else(|| refused(format!("GGUF type {code} has no lanes")))?
            }
        };
        Ok(Self { code, lanes })
    }

    /// Every input row of `width` columns times every stored row, a row's answers behind one another.
    pub(super) fn answers(&self, stored: &[u8], rows: &[f32], width: usize) -> Vec<f32> {
        let (columns, run) = unit_of(self.code);
        let stride = stride(self.code, width);
        let stored = crate::nano_order::rows_of(self.code, width, stored);
        let stored = stored.chunks(stride).map(|row| {
            let units = row.chunks(row.len() / (width / columns));
            units.map(|own| self.decoded(own)).collect::<Vec<_>>()
        });
        let stored = stored.collect::<Vec<_>>();
        let answer = |row: &[f32], units: &[(f32, Vec<f32>)]| {
            let units = row.chunks(columns).zip(units);
            let runs = units.flat_map(|(row, (scale, weights))| {
                let runs = row.chunks(run).zip(weights.chunks(run));
                runs.map(move |own| (own, *scale))
            });
            runs.fold(0f32, |sum, ((values, weights), scale)| {
                let products = values.iter().zip(weights).map(|(x, weight)| x * weight);
                run_sum(&products.collect::<Vec<_>>()).mul_add(scale, sum)
            })
        };
        rows.chunks(width)
            .flat_map(|row| stored.iter().map(move |own| answer(row, own)))
            .collect()
    }

    /// A stored unit's scale, and its weights in the order they lie.
    fn decoded(&self, unit: &[u8]) -> (f32, Vec<f32>) {
        const SIZES: [f32; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
        let half =
            |at: usize| tenta_quant::fp16_to_f32(u16::from_le_bytes([unit[at], unit[at + 1]]));
        let rounded = |value: f32| tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(value));
        match self.code {
            // a weight that is no BF16 rounds to one
            0 => {
                let narrow = |value: f32| {
                    let (top, rest) = (value.to_bits() >> 16, value.to_bits() & 0xffff);
                    let up = rest > 0x8000 || (rest == 0x8000 && top & 1 == 1);
                    f32::from_bits((top + u32::from(up)) << 16)
                };
                (1., super::floats(unit).into_iter().map(narrow).collect())
            }
            1 => (1., (0..unit.len()).step_by(2).map(half).collect()),
            30 => (1., super::embed::widened(unit)),
            8 | TILED => {
                let codes = unit[2..].iter().map(|&code| f32::from(code as i8));
                (half(0), codes.collect())
            }
            39 | BANDED | COLUMNS => {
                let scale = match unit[0] {
                    0 => f32::from_bits(0x0040_0000),
                    255 => f32::NAN,
                    exponent => f32::from_bits(u32::from(exponent) << 23),
                };
                let value = |at: usize| {
                    let bits = unit[1 + at / 2] >> (4 * (at % 2));
                    let size = SIZES[usize::from(bits & 7)];
                    if bits & 8 == 0 { size } else { -size }
                };
                (scale, (0..32).map(value).collect())
            }
            // over the power of two under the most a weight of the unit comes to
            12 | 13 => {
                let (step, least) = (half(0), half(2));
                let most = if self.code == 12 { 15. } else { 31. };
                let most = (step.abs() * 63. * most).max(least.abs() * 63.);
                let scale = f32::from_bits(((most.to_bits() >> 23).max(11) - 10) << 23);
                let value = |[code, multiplier, minimum, _]: [u32; 4]| {
                    let least = least * minimum as f32;
                    let step = step * multiplier as f32;
                    rounded((code as f32).mul_add(step, -least) * (1. / scale))
                };
                (scale, self.fields(unit).map(value).collect())
            }
            14 => {
                let value = |[code, multiplier, ..]: [u32; 4]| {
                    rounded((code as f32 - 32.) * f32::from(multiplier as u8 as i8))
                };
                (half(208), self.fields(unit).map(value).collect())
            }
            _ => (
                half(0),
                self.fields(unit)
                    .map(|own| rounded(self.grid(own)))
                    .collect(),
            ),
        }
    }

    /// The four fields of every column of `unit`: its code, its multiplier, its minimum, sign or shift, and its place in
    /// the literal.
    pub(super) fn fields(&self, unit: &[u8]) -> impl Iterator<Item = [u32; 4]> {
        let bit = |at: u32| u32::from(unit[at as usize / 8] >> (at % 8) & 1);
        let run = move |word: u32| {
            let (first, count) = (word & 2047, word >> 11 & 15);
            let bits = (0..count).fold(0, |own, at| own | bit(first + at) << at);
            (bits, count)
        };
        let field = move |word: u32| {
            let ((low, count), (high, _)) = (run(word), run(word >> 16));
            low | high << count
        };
        let lanes = self.lanes[..4096].as_chunks::<16>().0.iter();
        lanes.map(move |lane| {
            let word =
                |at: usize| u32::from_le_bytes(std::array::from_fn(|own| lane[4 * at + own]));
            [field(word(0)), field(word(1)), field(word(2)), word(3)]
        })
    }

    /// The whole number of an IQ column under the scale of its block (`tenta_quant::block_int16`), by its fields: the literal,
    /// or four or eight times it, without its multiplier.
    #[cfg(test)]
    pub(super) fn integer(&self, [code, _, aside, place]: [u32; 4]) -> i8 {
        let share = match self.code {
            18 => 4.,
            21 => 1.,
            _ => 8.,
        };
        (self.grid([code, 0, aside, place]) * share) as i8
    }

    /// The weight of an IQ column, its unit's scale apart.
    fn grid(&self, [code, multiplier, aside, place]: [u32; 4]) -> f32 {
        let grid = |at: u32| self.lanes[4224 + at as usize];
        if self.code == 23 {
            return (multiplier as f32 - 32.) * f32::from(grid(code) as i8);
        }
        let (columns, share) = match self.code {
            18 => (4, 0.25),
            21 => (4, 1.),
            19 => (8, 1.),
            _ => (8, 0.125),
        };
        let value = grid(code * columns + (place & 255));
        let odd = (2 * multiplier + 1) as f32 * share;
        if self.code == 19 {
            let shift = if aside == 0 { 0.125 } else { -0.125 };
            return odd * (f32::from(value as i8) + shift);
        }
        // a sign of its own, or one of seven bits' eight
        let negative = match self.code {
            16..=18 => self.lanes[4096 + aside as usize] >> (place >> 8) & 1 != 0,
            _ => aside != 0,
        };
        let size = odd * f32::from(value);
        if negative { -size } else { size }
    }
}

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

const _: () = assert!(WIDE.is_multiple_of(64) && LATENT_CHANNELS.is_multiple_of(64));

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_quant::{
        BlockDecodeBudget, BlockDecodeLimits, BlockInput, NumericRegistry, RegisteredSemanticRef,
        ScalarByteOrder, decode_block, standard_alias,
    };

    /// A unit's scale of one leaves the registry's value of a column as its weight, but for the rounding to FP16.
    #[test]
    fn a_decoded_types_weights_are_the_registrys_values_over_the_scale() {
        const TYPES: [(u32, &str); 10] = [
            (12, "gguf-q4-k"),
            (13, "gguf-q5-k"),
            (14, "gguf-q6-k"),
            (16, "gguf-iq2-xxs"),
            (17, "gguf-iq2-xs"),
            (18, "gguf-iq3-xxs"),
            (19, "gguf-iq1-s"),
            (21, "gguf-iq3-s"),
            (22, "gguf-iq2-s"),
            (23, "gguf-iq4-xs"),
        ];
        let registry = NumericRegistry::with_standard_formats().expect("the formats");
        let mut draw = Draw::new();
        for (code, name) in TYPES {
            let alias = standard_alias(&registry, name).expect("an alias");
            let entry = registry.resolve(&alias).expect("a body");
            let storage = RegisteredSemanticRef::of(entry).expect("storage");
            let part = NanoPlace {
                at: 0,
                code,
                width: 256,
                rows: 32,
                stride: stride(code, 256),
            };
            let weights = UnitWeights::of(code).expect("a type");
            for unit in draw.weights(part).chunks_mut(part.stride) {
                let one = if code == 14 { 208 } else { 0 };
                unit[one..one + 2].copy_from_slice(&[0, 0x3c]);
                let mut wanted = [0; 256];
                let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
                    blocks: 1,
                    input_bytes: unit.len() as u64,
                    output_elements: 256,
                });
                let input = BlockInput {
                    bytes: unit,
                    offset: 0,
                    order: ScalarByteOrder::Little,
                };
                decode_block(&registry, &storage, input, &mut wanted, &mut budget).expect("a unit");
                let (scale, own) = weights.decoded(unit);
                assert_eq!(own.len(), wanted.len());
                for (at, (own, wanted)) in own.iter().zip(wanted).enumerate() {
                    let wanted = f32::from_bits(wanted) / scale;
                    let wanted = tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(wanted));
                    assert_eq!(own.to_bits(), wanted.to_bits(), "{name}, column {at}");
                }
            }
        }
    }
}
