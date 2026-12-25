// =============================================================================
// File: tower.rs
// Description: NemoChonk Nano's vision tower on one card (ADR-0016 amendment of 2026-12-23): patches in raster order to FP16
//              image rows with a break row between two lines, the file's `Q8_0` matrices multiplied as they are on the
//              integer matrix unit.
// Example: let mut tower = NanoTowerCard::open(&context, weights)?; tower.encode_image_into(grid, &patches, 0..tower.parts(), out)?;
// =============================================================================

//! **The graph** is `tenta_vision_tower::nemochonk_rows`', the CPU oracle.
//!
//! **Numerics.** A row enters a product as `Q16B32` codes ([`super::matrix`]), but for the two `F32` matrices, the patch
//! embedding and the merger, whose products are the text model's FP32 tiles. Sums, the residual stream, the norms, the
//! rotary, the softmax and the gates are FP32; Q, K and V are FP16. A row's bits follow from its window alone.
//!
//! **Between two attentions no row reads another**, so what stands there runs in slices of a window's rows: the last
//! block's output product, its branch and the next block's Q, K and V. The stream, the panels of Q, K and V and the
//! attention's rows are held for a whole window; the sums and the codes between two products are a slice's.
//!
//! **What a window's memory is at its two ends.** The patches wait where the attention will leave its rows. Behind the last
//! block the normalised stream takes the panels' place, the cells the stream's, and the last sums the panels' again.

use super::matrix::{
    CodeWidth, Leaves, PART_WORDS, Records, SourceRows, TokenTiles, part_records, quantized,
    recorded_products,
};
use super::plan::{Lines, ProductMatrix, Sheet, TILE_LIMIT, TILE_RECORD, TileStorage, over_rows};
use super::{other, refused};
use crate::emitter::nano_tower_program::NanoTowerKernel;
use crate::emitter::{Emitter, EmitterError, NativeModule};
use crate::kernels::program::Dispatch;
use crate::kernels::vision_tower::VisionTowerRefusal;
use crate::kernels::whisper_runner::{RunnerProgram, WhisperRunner};
use crate::memory::{ChargedAs, MemoryBuffer, MemoryKind, PAGE_BYTES};
use crate::submit::NativeContext;
use std::io;
use std::ops::Range;
use tenta_device::plugin::repr::WorkingSetRepr;
use tenta_execution_artifact::ResidentMetadata;
use tenta_schedule::nano_tower::{
    BREAK_ROW, CELL_SIDE, EMBEDDING, FIRST_GAIN, LAST_GAIN, MERGER, NanoTowerShape, PROJECTION,
};

/// The channels of the stream and of a head, which the programs are written for, and the width of an image row.
const STREAM_WIDTH: usize = 2048;
const HEAD_WIDTH: usize = 128;
const ROW_WIDTH: usize = 3072;
/// Patches of a merged cell.
const CELL: usize = CELL_SIDE * CELL_SIDE;
/// Rows of a token tile and of a panel's tile.
const TILE: usize = super::matrix::TILE_ROWS;
/// Bytes of an FP32 row of the stream, and of a tile of one head's panel.
const STREAM_LINE: usize = STREAM_WIDTH * 4;
const PANEL_TILE: usize = TILE * HEAD_WIDTH * 2;
/// The most rows of a slice. A packet of the merger names its cells within 64 MiB, which are as many.
const SLICE_ROWS: usize = 2048;
/// What every matrix and every part of a window begins on.
const PART_ALIGN: usize = 256;
/// Columns of one wave of the gates.
const GATE_SPAN: usize = 128;
/// Groups of the merge a cell.
const MERGE_GROUPS: usize = 4;

const CODES: CodeWidth = CodeWidth::Int16;

impl RunnerProgram for NanoTowerKernel {
    const CODE_BYTES: u64 = Self::MODULE_BYTES * Self::ALL.len() as u64;
    /// The FP32 tiles are the longest program.
    const MODULE_BYTES: u64 = 48 * 1024;
    const KERNARG_SLOT: usize = 128;
    fn all() -> &'static [Self] {
        &Self::ALL
    }
    fn index(self) -> usize {
        Self::index(self)
    }
    fn threads(self) -> u16 {
        Self::threads(self)
    }
    fn kernarg_bytes(self) -> u16 {
        Self::kernarg_bytes(self)
    }
    fn group_segment(self) -> u32 {
        Self::group_segment(self)
    }
    fn build(self, emitter: Emitter) -> Result<NativeModule, EmitterError> {
        Self::build(self, emitter)
    }
}

/// The bytes that rows of `columns` take as token tiles, by the row.
const fn code_bytes(columns: usize) -> usize {
    CODES.tile_bytes(columns) / TILE
}

/// The geometry, if this backend computes the tower.
///
/// # Errors
/// Another geometry, or by name a tensor of an encoding no product here reads.
pub(crate) fn shape_of(metadata: &ResidentMetadata) -> Result<NanoTowerShape, VisionTowerRefusal> {
    let shape = NanoTowerShape::stored(metadata, [STREAM_WIDTH, HEAD_WIDTH]).and_then(|shape| {
        if shape.output == ROW_WIDTH {
            Ok(shape)
        } else {
            Err(format!(
                "rows of {}, where they are {ROW_WIDTH}",
                shape.output
            ))
        }
    });
    shape.map_err(|why| {
        VisionTowerRefusal::Shape(format!(
            "NemoChonk Nano's vision tower on an AMD card: {why}"
        ))
    })
}

/// A matrix of the arena: its rows and columns, its GGUF type, and where it lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Place {
    at: usize,
    rows: usize,
    columns: usize,
    code: u32,
}

impl Place {
    const fn bytes(self) -> usize {
        match self.code {
            0 => self.rows * self.columns * 4,
            _ => self.rows * self.columns / 32 * 34,
        }
    }
    fn matrix(self, base: u64) -> io::Result<ProductMatrix> {
        ProductMatrix {
            rank: 0,
            rows: self.rows,
            columns: self.columns,
            weights: base + self.at as u64,
            map: 0,
            storage: TileStorage::of(self.code).ok_or_else(|| refused("a tower's storage"))?,
            skipped: 0,
        }
        .checked()
    }
}

/// The offsets of a block's parts from its first byte.
#[derive(Clone, Copy, Debug)]
struct BlockPlaces {
    attention_gain: usize,
    /// Q, K and V, one behind another.
    project: Place,
    output: Place,
    feed_gain: usize,
    /// The branch's two sides, one behind the other, and its way back.
    branch: Place,
    down: Place,
}

/// **Where every weight lies in the arena**, by the tensors' names.
#[derive(Debug)]
struct Layout {
    named: Vec<(String, Place)>,
    block: BlockPlaces,
    /// The first block, and the bytes from one to the next.
    blocks: (usize, usize),
    embedding: Place,
    merger: Place,
    projection: [Place; 2],
    gains: [usize; 2],
    turns: usize,
    bytes: usize,
}

impl Layout {
    fn of(shape: &NanoTowerShape) -> Self {
        let mut named = Vec::new();
        let mut at = 0;
        let mut put = |name: String, [rows, columns]: [usize; 2], code: u32| {
            let place = Place {
                at,
                rows,
                columns,
                code,
            };
            at = (at + place.bytes()).next_multiple_of(PART_ALIGN);
            named.push((name, place));
            place
        };
        let vector = [1, STREAM_WIDTH];
        let square = [STREAM_WIDTH, STREAM_WIDTH];
        let embedding = put(EMBEDDING.to_owned(), [STREAM_WIDTH, shape.padded], 0);
        let merger = put(MERGER.to_owned(), [STREAM_WIDTH, CELL * STREAM_WIDTH], 0);
        let gains = [FIRST_GAIN, LAST_GAIN].map(|name| put(name.to_owned(), vector, 0).at);
        let projection = [
            put(PROJECTION[0].to_owned(), [shape.output, STREAM_WIDTH], 8),
            put(PROJECTION[1].to_owned(), [shape.output; 2], 8),
        ];
        let mut firsts = Vec::with_capacity(shape.blocks);
        let mut first = None;
        for block in 0..shape.blocks {
            let mut own = |part: &str, sides: [usize; 2], code: u32| {
                put(format!("v.blk.{block}.{part}.weight"), sides, code)
            };
            let attention_gain = own("ln1", vector, 0).at;
            let [q, _, _] = ["attn_q", "attn_k", "attn_v"].map(|part| own(part, square, 8));
            let output = own("attn_out", square, 8);
            let feed_gain = own("ln2", vector, 0).at;
            let [up, _] =
                ["ffn_up", "ffn_gate"].map(|part| own(part, [shape.wide, STREAM_WIDTH], 8));
            let down = own("ffn_down", [STREAM_WIDTH, shape.wide], 8);
            let joined = |place: Place, parts: usize| Place {
                rows: parts * place.rows,
                ..place
            };
            firsts.push(attention_gain);
            first.get_or_insert(BlockPlaces {
                attention_gain,
                project: joined(q, 3),
                output,
                feed_gain,
                branch: joined(up, 2),
                down,
            });
        }
        let stride = firsts.get(1).map_or(0, |second| second - firsts[0]);
        let turns = at;
        Self {
            block: first.unwrap_or(BlockPlaces {
                attention_gain: 0,
                project: embedding,
                output: embedding,
                feed_gain: 0,
                branch: embedding,
                down: embedding,
            }),
            blocks: (firsts.first().copied().unwrap_or(0), stride),
            named,
            embedding,
            merger,
            projection,
            gains,
            turns,
            bytes: turns + shape.side * HEAD_WIDTH / 4 * 2 * 8,
        }
    }

    /// The allocation: whole pages.
    const fn held(&self) -> u64 {
        (self.bytes as u64).next_multiple_of(PAGE_BYTES)
    }
}

/// The bytes the tower's weights take on the card.
pub(crate) fn weight_bytes(shape: &NanoTowerShape) -> u64 {
    Layout::of(shape).held()
}

/// One source of the image: where its bytes come from, and where its rows go.
#[derive(Clone, Copy, Debug)]
struct Arrival {
    span: u32,
    from: u64,
    /// Bytes of a stored row, and from one row of the arena to the next.
    row: usize,
    stride: usize,
    to: usize,
    bytes: usize,
}

/// **The tower's weights as they arrive**, each write of the span placed where the products read it, so that the host holds
/// none of them. The row between two lines is the host's, which writes it into every answer.
pub(crate) struct NanoTowerWeights {
    context: NativeContext,
    shape: NanoTowerShape,
    layout: Layout,
    arena: MemoryBuffer,
    arrivals: Vec<Arrival>,
    /// Where the break row lies in the constants.
    breaks: Range<usize>,
    /// The bytes of the weights span.
    span: u64,
}

impl NanoTowerWeights {
    /// The arena of the image `metadata` describes, on `context`'s card.
    ///
    /// # Errors
    /// A tower this backend does not compute, a tensor of another size, or the card's refusal.
    pub(crate) fn cut(
        context: &NativeContext,
        metadata: &ResidentMetadata,
    ) -> Result<Self, VisionTowerRefusal> {
        let shape = shape_of(metadata)?;
        let layout = Layout::of(&shape);
        let wrong = |name: &str| VisionTowerRefusal::Shape(format!("`{name}` is of another size"));
        let host = |value: u64, name: &str| usize::try_from(value).map_err(|_| wrong(name));
        let mut arrivals = Vec::with_capacity(layout.named.len());
        let (mut breaks, mut span) = (None, 0);
        for source in &metadata.sources {
            let length = host(source.destination_length, &source.name)?;
            if source.destination_span == 0 {
                span = span.max(source.destination_offset + source.destination_length);
            }
            if source.name == BREAK_ROW {
                let first = host(source.destination_offset, BREAK_ROW)?;
                if source.destination_span != 1 || length != shape.output * 4 {
                    return Err(wrong(BREAK_ROW));
                }
                breaks = Some(first..first + length);
                continue;
            }
            let (_, place) = layout
                .named
                .iter()
                .find(|own| own.0 == source.name)
                .ok_or_else(|| wrong(&source.name))?;
            let stride = place.bytes() / place.rows;
            // only the embedding's rows are padded
            let row = if source.name == EMBEDDING {
                shape.patch * 4
            } else {
                stride
            };
            if length != row * place.rows {
                return Err(wrong(&source.name));
            }
            arrivals.push(Arrival {
                span: source.destination_span,
                from: source.destination_offset,
                row,
                stride,
                to: place.at,
                bytes: length,
            });
        }
        if arrivals.len() != layout.named.len() {
            return Err(VisionTowerRefusal::Shape(
                "the image lacks a tensor of the tower".into(),
            ));
        }
        let breaks = breaks.ok_or_else(|| wrong(BREAK_ROW))?;
        let mut arena = MemoryBuffer::allocate(context, layout.held(), MemoryKind::DeviceData)?
            .held_as(ChargedAs::Weights);
        // the columns that pad the embedding
        arena.zero_range(layout.embedding.at, layout.embedding.bytes())?;
        arena.write(layout.turns, &shape.turns())?;
        Ok(Self {
            context: context.clone(),
            shape,
            layout,
            arena,
            arrivals,
            breaks,
            span,
        })
    }

    /// The bytes of the weights span.
    pub(crate) const fn span_bytes(&self) -> u64 {
        self.span
    }

    /// Places `bytes` of the weights span.
    ///
    /// # Errors
    /// A write past the span, or the card's refusal.
    pub(crate) fn place(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()> {
        let end = offset.checked_add(bytes.len() as u64);
        if end.is_none_or(|end| end > self.span) {
            return Err(refused("a vision tower weights write past its span"));
        }
        self.arrive(0, offset, bytes)
    }

    fn arrive(&mut self, span: u32, offset: u64, bytes: &[u8]) -> io::Result<()> {
        let end = offset + bytes.len() as u64;
        for own in self.arrivals.iter().filter(|own| own.span == span) {
            let (first, last) = (offset.max(own.from), end.min(own.from + own.bytes as u64));
            if first >= last {
                continue;
            }
            let part = &bytes[(first - offset) as usize..(last - offset) as usize];
            let into = (first - own.from) as usize;
            if own.row == own.stride {
                self.arena.write(own.to + into, part)?;
                continue;
            }
            let mut at = into;
            let mut rest = part;
            while !rest.is_empty() {
                let (row, column) = (at / own.row, at % own.row);
                let (head, tail) = rest.split_at(rest.len().min(own.row - column));
                self.arena.write(own.to + row * own.stride + column, head)?;
                at += head.len();
                rest = tail;
            }
        }
        Ok(())
    }
}

/// What a window's buffers hold, in bytes: the tables of records, the window on the card, and the answer in host memory.
struct Held {
    window: Window,
    tables: usize,
    answer: usize,
}

impl Held {
    fn of(shape: &NanoTowerShape) -> Self {
        Self {
            window: Window::of(shape, shape.most_patches()),
            tables: TABLE_BYTES,
            answer: shape.most_rows() * shape.output * 2,
        }
    }
    fn device(&self) -> [u64; 2] {
        [self.window.bytes, self.tables].map(|bytes| (bytes as u64).next_multiple_of(PAGE_BYTES))
    }
    fn host(&self) -> u64 {
        (self.answer as u64).next_multiple_of(PAGE_BYTES)
    }
}

/// The records of the FP32 tiles, then those of the products: a run a slice length and a width.
const EXACT_BYTES: usize = TILE_LIMIT * TILE_RECORD * 4;
const RUNS: usize = 16;
const RUN_BYTES: usize = SLICE_ROWS.div_ceil(CODES.record_rows()) * PART_WORDS * 4;
const TABLE_BYTES: usize = EXACT_BYTES + RUNS * RUN_BYTES;

/// **Where the parts of a window lie in its buffer**, from its first byte.
#[derive(Clone, Copy, Debug)]
struct Window {
    /// The residual stream, FP32; behind the last block, the cells' rows for the merger.
    stream: usize,
    /// Q, K and V as the attention reads them, FP16; behind the last block, the normalised stream and then the sums of the
    /// last product.
    planes: usize,
    /// The bytes of one of the three.
    plane: usize,
    /// The attention's rows as token tiles; ahead of the first block the patches', FP32.
    attended: usize,
    /// A slice's sums, and its codes.
    sums: usize,
    codes: usize,
    bytes: usize,
}

impl Window {
    fn of(shape: &NanoTowerShape, patches: usize) -> Self {
        let rows = patches.next_multiple_of(TILE);
        let slice = rows.min(SLICE_ROWS);
        let widest = (3 * STREAM_WIDTH).max(2 * shape.wide).max(shape.output);
        let coded = shape.wide.max(STREAM_WIDTH).max(shape.output);
        let plane = shape.heads * (rows / TILE) * PANEL_TILE;
        let sizes = [
            rows * STREAM_LINE,
            (3 * plane).max(rows * STREAM_LINE),
            (rows * code_bytes(STREAM_WIDTH)).max(rows * shape.padded * 4),
            slice * widest * 4,
            slice * code_bytes(coded),
        ];
        let mut bytes = 0;
        let [stream, planes, attended, sums, codes] = sizes.map(|size| {
            let at = bytes;
            bytes += size.next_multiple_of(PART_ALIGN);
            at
        });
        Self {
            stream,
            planes,
            plane,
            attended,
            sums,
            codes,
            bytes,
        }
    }

    /// The same from the card address `base`.
    const fn at(self, base: u64) -> Places {
        Places {
            stream: base + self.stream as u64,
            planes: base + self.planes as u64,
            plane: self.plane as u64,
            attended: base + self.attended as u64,
            sums: base + self.sums as u64,
            codes: base + self.codes as u64,
        }
    }
}

/// [`Window`] as card addresses.
#[derive(Clone, Copy, Debug)]
struct Places {
    stream: u64,
    planes: u64,
    plane: u64,
    attended: u64,
    sums: u64,
    codes: u64,
}

/// The slices of `rows` rows, the first of each and how many it has.
fn slices(rows: usize) -> impl Iterator<Item = (usize, usize)> + Clone {
    (0..rows)
        .step_by(SLICE_ROWS)
        .map(move |first| (first, SLICE_ROWS.min(rows - first)))
}

/// One packet: the program, its workgroups and its argument block.
type Launch = (NanoTowerKernel, u32, Vec<u8>);

/// An argument block: words of eight bytes, then of four.
fn launch(
    kernel: NanoTowerKernel,
    groups: usize,
    wide: &[u64],
    words: &[usize],
) -> io::Result<Launch> {
    let mut block = Vec::with_capacity(usize::from(kernel.kernarg_bytes()));
    block.extend(wide.iter().flat_map(|value| value.to_le_bytes()));
    for &value in words {
        block.extend(u32::try_from(value).map_err(other)?.to_le_bytes());
    }
    block.resize(usize::from(kernel.kernarg_bytes()), 0);
    Ok((kernel, u32::try_from(groups).map_err(other)?, block))
}

/// A packet of the text model's programs.
fn shared(dispatch: &Dispatch) -> io::Result<Launch> {
    let kernel = NanoTowerKernel::ALL
        .into_iter()
        .find(|kernel| kernel.shared() == Some(dispatch.program))
        .ok_or_else(|| refused("a program that is not the tower's"))?;
    let mut block = vec![0; usize::from(kernel.kernarg_bytes())];
    for (at, value) in &dispatch.arguments {
        block
            .get_mut(*at..at + 8)
            .ok_or_else(|| refused("an argument past its block"))?
            .copy_from_slice(&value.to_le_bytes());
    }
    Ok((kernel, dispatch.workgroups, block))
}

/// **The records that the products of a window walk**: one run for each length of a slice and width of a row of sums.
#[derive(Debug, Default)]
struct Runs {
    /// Where the runs begin on the card.
    address: u64,
    of: Vec<[usize; 2]>,
    words: Vec<u32>,
}

impl Runs {
    /// The records of `rows` rows of `width` sums, written once.
    fn records(&mut self, rows: usize, width: usize) -> io::Result<Records> {
        let own = [rows, width];
        let run = match self.of.iter().position(|held| *held == own) {
            Some(run) => run,
            None if self.of.len() == RUNS || rows > SLICE_ROWS => {
                return Err(refused("a window of too many slice lengths"));
            }
            None => {
                self.words.resize(self.of.len() * RUN_BYTES / 4, 0);
                let leaves = Leaves::Rows { stride: width };
                part_records(
                    &mut self.words,
                    (0, 0),
                    (0, rows),
                    (leaves, CODES),
                    (width, CODES.record_rows()),
                )?;
                self.of.push(own);
                self.of.len() - 1
            }
        };
        Ok(Records {
            address: self.address + (run * RUN_BYTES) as u64,
            count: rows.div_ceil(CODES.record_rows()),
            by_part: true,
        })
    }
}

/// **The packets of a window's pass by its parts**, and the tables they read.
#[derive(Default)]
struct Script {
    grid: [usize; 2],
    parts: Vec<Vec<Launch>>,
    exact: Vec<u8>,
    runs: Vec<u8>,
}

/// What a script is written from: the geometry, the arena's address, the window's, the tables' and the answer's.
struct Writer<'a> {
    shape: &'a NanoTowerShape,
    layout: &'a Layout,
    arena: u64,
    at: Places,
    answer: u64,
    runs: Runs,
    sheet: Sheet,
    launches: Vec<Launch>,
}

impl Writer<'_> {
    fn push(&mut self, launch: io::Result<Launch>) -> io::Result<()> {
        self.launches.push(launch?);
        Ok(())
    }

    /// `place`, `far` bytes on, times the token tiles at `tiles` of `rows` rows, into sums at `to`.
    fn product(
        &mut self,
        (place, far): (Place, usize),
        (tiles, rows): (u64, usize),
        to: u64,
    ) -> io::Result<()> {
        let matrix = place.matrix(self.arena + far as u64)?;
        let records = self.runs.records(rows, matrix.rows)?;
        let tiles = matrix.tiles(tiles, CODES);
        let leaves = Leaves::Rows {
            stride: matrix.rows,
        };
        let packet = recorded_products(matrix, tiles, to, records, leaves)?;
        self.push(shared(&packet))
    }

    /// One of the two `F32` matrices over `rows` FP32 rows at `from`, into the slice's sums.
    fn exact(&mut self, place: Place, from: u64, rows: usize) -> io::Result<()> {
        let matrix = place.matrix(self.arena)?;
        let line = |first, stride| Lines { first, stride };
        let packet = over_rows(
            &mut self.sheet,
            &[matrix],
            rows,
            line(from, matrix.columns),
            line(self.at.sums, matrix.rows),
            false,
        )?
        .ok_or_else(|| refused("a product of no row"))?;
        self.push(shared(&packet))
    }

    /// The norm of `rows` rows of the stream at `lines`, `update` added first, with the gain at `gain` of the arena.
    fn norm(
        &mut self,
        kernel: NanoTowerKernel,
        [lines, update, to]: [u64; 3],
        gain: usize,
        rows: usize,
    ) -> io::Result<()> {
        let gain = self.arena + gain as u64;
        let epsilon = self.shape.epsilon.to_bits() as usize;
        self.push(launch(
            kernel,
            rows.div_ceil(TILE),
            &[lines, update, gain, to],
            &[rows, epsilon],
        ))
    }

    /// The slice's codes, rows `first` on, into Q, K and V of block `block`.
    fn project(
        &mut self,
        block: usize,
        (first, rows): (usize, usize),
        [across, patches]: [usize; 2],
    ) -> io::Result<()> {
        let (at, far) = (self.at, self.far(block));
        self.product((self.layout.block.project, far), (at.codes, rows), at.sums)?;
        let plane = |own: u64| at.planes + own * at.plane;
        let turns = self.arena + self.layout.turns as u64;
        self.push(launch(
            NanoTowerKernel::Turn,
            self.shape.heads * rows.div_ceil(TILE),
            &[at.sums, plane(0), plane(1), plane(2), turns],
            &[
                patches,
                first,
                across,
                self.shape.side,
                patches.div_ceil(TILE),
            ],
        ))
    }

    /// The bytes from block 0 to block `block`.
    const fn far(&self, block: usize) -> usize {
        block * self.layout.blocks.1
    }

    /// The patches' rows through the embedding and the first norm, and block 0's Q, K and V.
    fn start(&mut self, [across, down]: [usize; 2]) -> io::Result<()> {
        let (at, patches) = (self.at, across * down);
        let padded = self.shape.padded * 4;
        for (first, rows) in slices(patches) {
            let from = at.attended + (first * padded) as u64;
            let lines = at.stream + (first * STREAM_LINE) as u64;
            self.exact(self.layout.embedding, from, rows)?;
            let [gain, _] = self.layout.gains;
            self.norm(NanoTowerKernel::NormRows, [at.sums, 0, lines], gain, rows)?;
            let gain = self.layout.block.attention_gain;
            self.norm(NanoTowerKernel::Norm, [lines, 0, at.codes], gain, rows)?;
            self.project(0, (first, rows), [across, patches])?;
        }
        Ok(())
    }

    /// The attention of block `block`, its output product and its branch, and the next block's Q, K and V, or behind the
    /// last block the stream's normalised rows.
    fn block(&mut self, block: usize, [across, down]: [usize; 2]) -> io::Result<()> {
        let (at, patches) = (self.at, across * down);
        let tiles = patches.div_ceil(TILE);
        let plane = |own: u64| at.planes + own * at.plane;
        // the scores' scale and the base of their shares, in one factor
        let scale = std::f32::consts::LOG2_E / (HEAD_WIDTH as f32).sqrt();
        self.push(launch(
            NanoTowerKernel::Attend,
            self.shape.heads * tiles,
            &[plane(0), plane(1), plane(2), at.attended],
            &[patches, tiles, scale.to_bits() as usize],
        ))?;
        let (own_places, far) = (self.layout.block, self.far(block));
        let wide = self.shape.wide * 4;
        for (first, rows) in slices(patches) {
            let lines = at.stream + (first * STREAM_LINE) as u64;
            let attended = at.attended + (first * code_bytes(STREAM_WIDTH)) as u64;
            self.product((own_places.output, far), (attended, rows), at.sums)?;
            let gain = far + own_places.feed_gain;
            let updated = [lines, at.sums, at.codes];
            self.norm(NanoTowerKernel::Norm, updated, gain, rows)?;
            self.product((own_places.branch, far), (at.codes, rows), at.sums)?;
            let runs = self.shape.wide / GATE_SPAN;
            self.push(launch(
                NanoTowerKernel::Gate,
                runs * rows.div_ceil(TILE),
                &[at.sums, at.codes],
                &[rows, runs, 2 * wide, wide],
            ))?;
            self.product((own_places.down, far), (at.codes, rows), at.sums)?;
            if block + 1 == self.shape.blocks {
                let [_, gain] = self.layout.gains;
                let to = at.planes + (first * STREAM_LINE) as u64;
                let updated = [lines, at.sums, to];
                self.norm(NanoTowerKernel::NormRows, updated, gain, rows)?;
            } else {
                let gain = self.far(block + 1) + own_places.attention_gain;
                self.norm(NanoTowerKernel::Norm, updated, gain, rows)?;
                self.project(block + 1, (first, rows), [across, patches])?;
            }
        }
        Ok(())
    }

    /// The cells through the merger and the projection into the answer, a row's place left between two lines.
    fn land(&mut self, [across, down]: [usize; 2]) -> io::Result<()> {
        let at = self.at;
        let [across, down] = [across, down].map(|side| side / CELL_SIDE);
        let cells = across * down;
        let (merged, output) = (CELL * STREAM_LINE, self.shape.output);
        self.push(launch(
            NanoTowerKernel::Merge,
            MERGE_GROUPS * cells,
            &[at.planes, at.stream],
            &[cells, across],
        ))?;
        for (first, rows) in slices(cells) {
            self.exact(
                self.layout.merger,
                at.stream + (first * merged) as u64,
                rows,
            )?;
            let sums = SourceRows {
                address: at.sums,
                stride: STREAM_WIDTH,
                list: None,
                slots: rows,
            };
            let codes = TokenTiles {
                address: at.codes,
                columns: STREAM_WIDTH,
                width: CODES,
            };
            self.push(shared(&quantized(&sums, codes)?))?;
            let [widen, last] = self.layout.projection;
            self.product((widen, 0), (at.codes, rows), at.sums)?;
            let runs = output / GATE_SPAN;
            self.push(launch(
                NanoTowerKernel::Gelu,
                runs * rows.div_ceil(TILE),
                &[at.sums, at.codes],
                &[rows, runs, output * 4, 0],
            ))?;
            let to = at.planes + (first * output * 4) as u64;
            self.product((last, 0), (at.codes, rows), to)?;
        }
        self.push(launch(
            NanoTowerKernel::Lines,
            cells,
            &[at.planes, self.answer],
            &[across],
        ))
    }
}

impl Script {
    /// The pass of a window of `grid` patches.
    fn of(
        shape: &NanoTowerShape,
        layout: &Layout,
        [arena, window, tables, answer]: [u64; 4],
        grid: [usize; 2],
    ) -> io::Result<Self> {
        let mut writer = Writer {
            shape,
            layout,
            arena,
            at: Window::of(shape, shape.most_patches()).at(window),
            answer,
            runs: Runs {
                address: tables + EXACT_BYTES as u64,
                ..Runs::default()
            },
            sheet: Sheet::at(tables),
            launches: Vec::new(),
        };
        let mut parts = Vec::with_capacity(shape.blocks + 2);
        writer.start(grid)?;
        parts.push(std::mem::take(&mut writer.launches));
        for block in 0..shape.blocks {
            writer.block(block, grid)?;
            parts.push(std::mem::take(&mut writer.launches));
        }
        writer.land(grid)?;
        parts.push(writer.launches);
        let runs = writer.runs.words.iter().flat_map(|word| word.to_le_bytes());
        Ok(Self {
            grid,
            parts,
            exact: writer.sheet.bytes(),
            runs: runs.collect(),
        })
    }
}

/// **What the tower holds beside its weights** for its largest window, priced as the ledger counts it.
///
/// # Errors
/// A sum past 64 bits.
pub(crate) fn working_set(
    shape: &NanoTowerShape,
) -> Result<WorkingSetRepr, tenta_pool_runtime::PricedPastSixtyFourBits> {
    let held = Held::of(shape);
    let mut runner = WhisperRunner::<NanoTowerKernel>::card_bytes().to_vec();
    runner.push(crate::queue::EOP_BYTES);
    crate::kernels::whisper::runner_working_set(&runner, &held.device(), held.host())
}

/// **The tower on its card.**
pub(crate) struct NanoTowerCard {
    runner: WhisperRunner<NanoTowerKernel>,
    shape: NanoTowerShape,
    layout: Layout,
    arena: MemoryBuffer,
    window: MemoryBuffer,
    tables: MemoryBuffer,
    answer: MemoryBuffer,
    /// The row between two lines of cells, FP16.
    ending: Vec<u8>,
    /// The packets of the grid that ran last, whose tables the card holds.
    script: Script,
}

// SAFETY: as for `AmdVisionTowerEngine`: the buffers are mapped KFD allocations owned by the process, and an engine is
// reached by one thread at a time.
unsafe impl Send for NanoTowerCard {}

impl NanoTowerCard {
    /// The tower over weights that have all arrived, and the constants span behind them.
    ///
    /// # Errors
    /// Constants that end before a tensor does, a break row that is no number, or the card's refusal.
    pub(crate) fn open(
        mut weights: NanoTowerWeights,
        constants: &[u8],
    ) -> Result<Self, VisionTowerRefusal> {
        let short = || VisionTowerRefusal::Shape("the constants end before a tensor does".into());
        let end = weights
            .arrivals
            .iter()
            .filter(|own| own.span == 1)
            .map(|own| own.from + own.bytes as u64)
            .max();
        if end.is_some_and(|end| end > constants.len() as u64) {
            return Err(short());
        }
        weights.arrive(1, 0, constants)?;
        let row = constants.get(weights.breaks.clone()).ok_or_else(short)?;
        let mut ending = Vec::with_capacity(row.len() / 2);
        for value in row.as_chunks::<4>().0 {
            let value = f32::from_le_bytes(*value);
            if !value.is_finite() {
                return Err(VisionTowerRefusal::Shape(format!(
                    "`{BREAK_ROW}` holds a value that is no number"
                )));
            }
            ending.extend(crate::kernels::whisper_runner::half_bits(value).to_le_bytes());
        }
        let NanoTowerWeights {
            context,
            shape,
            layout,
            arena,
            ..
        } = weights;
        let held = Held::of(&shape);
        let [window, tables] = held.device();
        Ok(Self {
            runner: WhisperRunner::open(&context)?,
            shape,
            layout,
            arena,
            window: MemoryBuffer::allocate(&context, window, MemoryKind::DeviceData)?,
            tables: MemoryBuffer::allocate(&context, tables, MemoryKind::DeviceData)?,
            answer: MemoryBuffer::allocate(&context, held.host(), MemoryKind::HostData)?,
            ending,
            script: Script::default(),
        })
    }

    pub(crate) const fn shape(&self) -> &NanoTowerShape {
        &self.shape
    }

    /// The bytes of the weights on the card.
    pub(crate) const fn weights(&self) -> u64 {
        self.layout.held()
    }

    /// The parts of a window's pass: the patches' way in, the blocks, and the rows' way out.
    pub(crate) const fn parts(&self) -> usize {
        self.shape.blocks + 2
    }

    /// `parts` of a window's pass; behind the last, `out` holds its FP16 rows. Parts that begin past the first go on with
    /// the window whose parts before them ran last: the caller holds that it is the same one.
    ///
    /// # Errors
    /// A grid, patches or an answer of another size, a patch value that is no number, or the card's failure.
    pub(crate) fn encode_image_into(
        &mut self,
        (across, down): (usize, usize),
        patches: &[f32],
        parts: Range<usize>,
        out: &mut [u8],
    ) -> Result<(), VisionTowerRefusal> {
        let grid = [across, down];
        let whole = |side: usize| {
            side.is_multiple_of(CELL_SIDE) && (CELL_SIDE..=self.shape.side).contains(&side)
        };
        if !grid.into_iter().all(whole) {
            return Err(VisionTowerRefusal::Window(
                "a grid side that is odd or past the tower's",
            ));
        }
        if patches.len() != across * down * self.shape.patch
            || out.len() != self.shape.rows_of(grid) * self.shape.output * 2
        {
            return Err(VisionTowerRefusal::Window(
                "patches or an answer of another length than the grid's",
            ));
        }
        if parts.start == 0 && !patches.iter().all(|value| value.is_finite()) {
            return Err(VisionTowerRefusal::Window(
                "a patch value that is no number",
            ));
        }
        self.run(grid, patches, parts, out).map_err(|error| {
            self.runner.discard();
            VisionTowerRefusal::Device(error)
        })
    }

    fn run(
        &mut self,
        grid: [usize; 2],
        patches: &[f32],
        parts: Range<usize>,
        out: &mut [u8],
    ) -> io::Result<()> {
        if self.script.grid != grid {
            let bases =
                [&self.arena, &self.window, &self.tables, &self.answer].map(MemoryBuffer::va);
            let script = Script::of(&self.shape, &self.layout, bases, grid)?;
            // until the tables are written no grid's are
            self.script = Script::default();
            self.tables.write(0, &script.exact)?;
            self.tables.write(EXACT_BYTES, &script.runs)?;
            self.script = script;
        }
        if parts.start == 0 {
            self.lay(patches)?;
        }
        let last = parts.end == self.parts();
        for (kernel, groups, block) in self.script.parts[parts].iter().flatten() {
            self.runner.push(*kernel, *groups, block)?;
        }
        self.runner.flush()?;
        if last {
            self.answer.read(0, out)?;
            let row = self.ending.len();
            let line = (grid[0] / CELL_SIDE + 1) * row;
            for own in out.chunks_exact_mut(line) {
                own[line - row..].copy_from_slice(&self.ending);
            }
        }
        Ok(())
    }

    /// The patches' rows, padded with zeros, where the embedding reads them.
    fn lay(&mut self, patches: &[f32]) -> io::Result<()> {
        let (patch, padded) = (self.shape.patch, self.shape.padded);
        let mut rows = vec![0; patches.len() / patch * padded * 4];
        for (row, own) in rows
            .chunks_exact_mut(padded * 4)
            .zip(patches.chunks_exact(patch))
        {
            for (to, value) in row.as_chunks_mut::<4>().0.iter_mut().zip(own) {
                *to = value.to_le_bytes();
            }
        }
        let at = Window::of(&self.shape, self.shape.most_patches()).attended;
        self.window.write(at, &rows)
    }
}

#[cfg(test)]
mod tests;
