// =============================================================================
// File: nano_vision.rs
// Description: NemoChonk Nano's vision tower on NVIDIA (ADR-0016 amendment of 2026-12-23): patches in raster order to the
//              image rows of a seat's region, the break rows among them, the file's `Q8_0` matrices multiplied as they are
//              on the integer matrix unit.
// Example: let cut = nano_vision::cut(&card, NanoVisionShape::of(&metadata)?, (seats, pool_blocks))?;
// =============================================================================

//! **The graph** is `tenta_vision_tower::nemochonk_rows`', the CPU oracle.
//!
//! **Numerics.** A row enters a product as 16-bit codes scaled by blocks of 32 ([`pair_product`]), or, before the two
//! `f32` matrices (the patch embedding and the merger, rounded once to half precision), as two lines of FP16: the values
//! and 2048 times what their rounding left. One FP16 line a row moved the rows of a picture's even parts, which a text
//! model reads the whole picture from. Sums, the residual stream, the norms, the rotary, the softmax and the gates are
//! `f32`; Q, K and V are FP16. A row's bits follow from its window alone.
//!
//! **Between two attentions no row reads another**, so what stands there runs in slices of a window's rows: the last
//! block's output product, its branch and the next block's Q, K and V. Only the stream, Q, K, V and the attention's rows
//! are held for a whole window; what they leave of the window's one buffer is a slice's.
//!
//! **A product ends in what follows it** ([`PairEnd`]): its lanes turn Q and K, gate the branch, or take the sums into the
//! stream and leave the next norm's codes. So no sum of a block crosses the card's memory.
//!
//! **Launches that fill the card.** Q, K and V are one product with their matrices one behind another, and so are the
//! branch's two sides; a window is cut into as few slices as its room allows, all of one length ([`slices`]).

use std::sync::Arc;

use tenta_execution_artifact::ResidentMetadata;
use tenta_schedule::nano_tower::{
    BREAK_ROW, EMBEDDING, FIRST_GAIN, LAST_GAIN, MERGER, NanoTowerShape, PROJECTION,
};

use crate::driver::{Arg, Card, DeviceBuffer, DeviceView, Function, LoadedModule, Stream};
use crate::emitter::kernels::f16_gemm;
use crate::emitter::kernels::nano_tower::{
    self, TOWER_HEAD, TOWER_HIDDEN, TowerRows, TowerStep, TowerUpdate, tower_grid,
};
use crate::emitter::kernels::pair_product::{
    MATRIX_STAGE, PANEL_PATCHES, PANEL_ROWS, PairEnd, PairTile, STAGE, pair_grid, pair_product,
    pair_scales, scales_grid,
};
use crate::emitter::kernels::tower_attention::{AttentionTile, attention_grid, tower_attention};
use crate::engine::held;
use crate::engine::{EngineError, e, f, fail, load_kernel};
use crate::vision::{HalfProducts, vector_at};
use crate::vision_region::{
    NvidiaVisionEngine, PATCH_MERGE, REGION_BLOCK_ROWS, RegionRows, TowerFrame, TowerGraph,
};
use crate::weight_fill::{EngineCut, Pull, WeightFill, WeightForm};

type R<T> = Result<T, EngineError>;

/// The rows of a slice that the largest window leaves room for; a smaller window's slices are larger.
const SLICE: usize = 4096;
/// A slice is whole blocks of any tile of the products, whose codes go into whole panels.
const WHOLE: usize = 2 * PANEL_PATCHES as usize;
/// The most blocks of the region pool that a seat's table names, 16,384 rows. The pool itself is as large as the host says.
pub(crate) const SEAT_BLOCKS: usize = 1024;
/// The blocks that the largest picture's 3,079 rows take, so the least a pool holds.
pub(crate) const IMAGE_BLOCKS: usize = 3079_usize.div_ceil(REGION_BLOCK_ROWS);
const HIDDEN: usize = TOWER_HIDDEN as usize;
/// The bytes of a line of the stream, and of one of Q, K or V.
const LINE: usize = HIDDEN * 4;
const PLANE: usize = HIDDEN * 2;
/// Patches of a merged cell.
const CELL: usize = PATCH_MERGE * PATCH_MERGE;

/// **The tower's geometry** and what it takes on a card.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct NanoVisionShape(NanoTowerShape);

impl NanoVisionShape {
    /// The geometry of a tower whose tensors the kernels multiply as they are stored.
    ///
    /// # Errors
    /// Another geometry, or by name a tensor of another encoding.
    pub(crate) fn of(metadata: &ResidentMetadata) -> R<Self> {
        let shape = NanoTowerShape::stored(metadata, [HIDDEN, TOWER_HEAD as usize]);
        shape.map(Self).map_err(|why| {
            EngineError(format!(
                "NemoChonk Nano's vision tower on an NVIDIA card: {why}"
            ))
        })
    }

    /// What the tower takes and leaves.
    pub(crate) const fn frame(&self) -> TowerFrame {
        TowerFrame {
            patch_values: self.0.patch,
            projection: self.0.output,
            max_patches: self.0.most_patches(),
            max_side: self.0.side,
            most_rows: self.0.most_rows(),
            seat_rows: SEAT_BLOCKS * REGION_BLOCK_ROWS,
            breaks: true,
        }
    }

    /// The matrices of a block as rows and columns: Q, K, V, the output, the branch's two sides and its way back.
    const fn block(&self) -> [[usize; 2]; 7] {
        let square = [HIDDEN, HIDDEN];
        let up = [self.0.wide, HIDDEN];
        [
            square,
            square,
            square,
            square,
            up,
            up,
            [HIDDEN, self.0.wide],
        ]
    }

    /// The two matrices of the projection behind the merger.
    const fn projection(&self) -> [[usize; 2]; 2] {
        [[self.0.output, HIDDEN], [self.0.output, self.0.output]]
    }

    /// The bytes of every weight buffer, in the order the cut allocates them.
    pub(crate) fn weight_sizes(&self) -> Vec<u64> {
        let blocks: usize = self.block().into_iter().map(matrix_bytes).sum();
        let last: usize = self.projection().into_iter().map(matrix_bytes).sum();
        [
            self.0.blocks * blocks + last,
            f16_gemm::f16_tile_major_bytes(HIDDEN, self.0.padded),
            f16_gemm::f16_tile_major_bytes(HIDDEN, CELL * HIDDEN),
            (2 * self.0.blocks + 2) * LINE,
            self.0.output * 4,
            self.turns_bytes(),
        ]
        .map(|bytes| bytes as u64)
        .to_vec()
    }

    const fn turns_bytes(&self) -> usize {
        2 * self.0.side * TOWER_HEAD as usize / 4 * 8
    }

    /// The bytes that a window of `patches` holds from one block to the next: the stream, Q, K, V and the attention's rows.
    const fn kept(patches: usize) -> usize {
        patches * (2 * LINE + 3 * PLANE)
    }

    /// The bytes a row of a slice between two attentions takes: the branch's codes, and the stream's beside the sums of its
    /// squares.
    const fn between(&self) -> [usize; 2] {
        [code_bytes(self.0.wide), code_bytes(HIDDEN) + SQUARES]
    }

    /// The same of a row, or of a cell, on its way through an `f32` matrix: what a product reads, and two lines of sums.
    fn beside(&self) -> [usize; 2] {
        let codes = code_bytes(HIDDEN.max(self.0.output));
        [
            codes.max(4 * self.0.padded),
            (2 * LINE).max(4 * self.0.output),
        ]
    }

    /// The bytes of a window's one buffer.
    const fn window_bytes(&self) -> usize {
        let [first, second] = self.between();
        Self::kept(self.0.most_patches()) + SLICE * (first + second)
    }

    /// The bytes of every step buffer the cut allocates but the region pool: a window's buffer and its block table.
    pub(crate) fn step_sizes(&self) -> Vec<u64> {
        vec![self.window_bytes() as u64, self.frame().table_bytes()]
    }
}

/// The bytes of a matrix in panels.
const fn matrix_bytes([rows, columns]: [usize; 2]) -> usize {
    rows / PANEL_ROWS as usize * (columns / STAGE as usize) * MATRIX_STAGE as usize
}

/// The bytes of a row of codes in whole panels.
const fn code_bytes(columns: usize) -> usize {
    TowerRows::Panels.bytes(PANEL_PATCHES as usize, columns) / PANEL_PATCHES as usize
}

/// The bytes of a row's sums of squares, one a block of its columns.
const SQUARES: usize = HIDDEN / 32 * 4;

/// Where a matrix lies among the panels, or several of as many columns one behind another.
#[derive(Clone, Copy)]
struct Matrix {
    at: usize,
    rows: usize,
    columns: usize,
}

#[derive(Clone, Copy)]
struct Block {
    /// Q, K and V, one behind another.
    project: Matrix,
    output: Matrix,
    /// The branch's two sides, one behind the other.
    branch: Matrix,
    down: Matrix,
}

struct Weights {
    /// Every `Q8_0` matrix, in panels, one behind another.
    panels: DeviceBuffer,
    blocks: Vec<Block>,
    widen: Matrix,
    last: Matrix,
    /// The patch embedding and the merger, tiles of half precision.
    embedding: DeviceBuffer,
    merger: DeviceBuffer,
    /// The norms' gains, a line each: ahead of the first block, two a block, behind the last.
    gains: DeviceBuffer,
    /// The row between two lines of cells.
    ending: DeviceBuffer,
    turns: DeviceBuffer,
}

impl Weights {
    fn cut(card: &Arc<Card>, shape: &NanoVisionShape, fill: &mut WeightFill) -> R<Self> {
        let sizes = shape.weight_sizes();
        let buffers = sizes
            .iter()
            .map(|bytes| held::weight_of(card, usize::try_from(*bytes).map_err(fail)?))
            .collect::<R<Vec<_>>>()?;
        let [panels, embedding, merger, gains, ending, turns] =
            <[DeviceBuffer; 6]>::try_from(buffers).map_err(|_| "a tower's weight buffers")?;
        let mut at = 0;
        let mut matrix = |fill: &mut WeightFill, name: &str, [rows, columns]: [usize; 2]| {
            fill.name_panels(name, &panels, (at, rows, columns))?;
            let own = Matrix { at, rows, columns };
            at += matrix_bytes([rows, columns]);
            Ok::<_, EngineError>(own)
        };
        let gain = |fill: &mut WeightFill, name: &str, line: usize| {
            vector_at(fill, name, &gains, line * HIDDEN, HIDDEN)
        };
        let half = |fill: &mut WeightFill, name: &str, buffer: &DeviceBuffer, own: [usize; 2]| {
            let [columns, padded] = own.map(|value| value as u32);
            let form = WeightForm::F16Tiles {
                rows: TOWER_HIDDEN,
                padded_rows: TOWER_HIDDEN,
                k: padded,
                columns,
            };
            fill.name(name, buffer, (0, buffer.len()), (form, Pull::F32Matrix))
        };
        half(fill, EMBEDDING, &embedding, [shape.0.patch, shape.0.padded])?;
        gain(fill, FIRST_GAIN, 0)?;
        let mut blocks = Vec::with_capacity(shape.0.blocks);
        for block in 0..shape.0.blocks {
            let name = |part: &str| format!("v.blk.{block}.{part}.weight");
            gain(fill, &name("ln1"), 1 + 2 * block)?;
            gain(fill, &name("ln2"), 2 + 2 * block)?;
            let [q, k, v, output, up, gate, down] = shape.block();
            let mut together = |own: &[(&str, [usize; 2])]| {
                let mut parts = Vec::with_capacity(own.len());
                for (part, sides) in own {
                    parts.push(matrix(fill, &name(part), *sides)?);
                }
                let first = parts[0];
                let rows = parts.iter().map(|part| part.rows).sum();
                Ok::<_, EngineError>(Matrix { rows, ..first })
            };
            blocks.push(Block {
                project: together(&[("attn_q", q), ("attn_k", k), ("attn_v", v)])?,
                output: together(&[("attn_out", output)])?,
                branch: together(&[("ffn_up", up), ("ffn_gate", gate)])?,
                down: together(&[("ffn_down", down)])?,
            });
        }
        gain(fill, LAST_GAIN, 1 + 2 * shape.0.blocks)?;
        half(fill, MERGER, &merger, [CELL * HIDDEN; 2])?;
        let [widen, last] = shape.projection();
        let (widen, last) = (
            matrix(fill, PROJECTION[0], widen)?,
            matrix(fill, PROJECTION[1], last)?,
        );
        vector_at(fill, BREAK_ROW, &ending, 0, shape.0.output)?;
        turns.write(&shape.0.turns()).map_err(fail)?;
        Ok(Self {
            panels,
            blocks,
            widen,
            last,
            embedding,
            merger,
            gains,
            ending,
            turns,
        })
    }
}

/// Where the parts of a window lie in its buffer.
struct Window<'w> {
    /// The residual stream, `f32`; behind the last block, the cells' rows for the merger.
    stream: DeviceView<'w>,
    /// Q, K and V as the attention reads them, FP16, one behind another.
    planes: DeviceView<'w>,
    /// The attention's rows, `f32`; ahead of the first block the patches', behind the last the normalised stream and
    /// then the sums of the last product.
    attended: DeviceView<'w>,
    /// What its slices share.
    slice: DeviceView<'w>,
}

/// The slices of `count` rows, and where each has `each` bytes a row of the room they share.
struct Slices<'w> {
    own: Vec<(usize, usize)>,
    parts: [DeviceView<'w>; 2],
}

impl Window<'_> {
    fn cut(&self, count: usize, [first, second]: [usize; 2]) -> R<Slices<'_>> {
        let most = most_rows(self.slice.len(), [first, second]);
        let rows = most.min(count.next_multiple_of(WHOLE));
        let part = |at, bytes| self.slice.part(at, bytes).map_err(fail);
        Ok(Slices {
            own: slices([count, most]),
            parts: [part(0, rows * first)?, part(rows * first, rows * second)?],
        })
    }
}

struct Kernels {
    _modules: Vec<Arc<LoadedModule>>,
    tile: PairTile,
    /// The products of matrices of so many columns by what they end in.
    pairs: Vec<((usize, PairEnd), Function)>,
    /// The roots of a product's rows into the scales of their codes.
    scales: Function,
    halves: HalfProducts,
    /// The first norm, that of the patches.
    begin: Function,
    /// The norm of the stream for a product, and into `f32` rows.
    norm: Function,
    finish: Function,
    /// The patches for the embedding, the attention's rows for its output product.
    patches: Function,
    carry: Function,
    merge: Function,
    join: Function,
    gelu: Function,
    attention: Function,
    /// What a block of it holds.
    rows: AttentionTile,
    land: Function,
}

impl Kernels {
    fn load(card: &Arc<Card>, shape: &NanoVisionShape) -> R<Self> {
        use TowerRows::{Exact, Halves, Panels};
        let target = crate::engine::target_of(card)?;
        let tile = PairTile::of(target);
        let mut keep = Vec::new();
        let mut products = vec![
            (HIDDEN, PairEnd::Planes),
            (HIDDEN, PairEnd::Stream),
            (HIDDEN, PairEnd::Gate),
            (shape.0.wide, PairEnd::Stream),
            (HIDDEN, PairEnd::Sums),
            (shape.0.output, PairEnd::Sums),
        ];
        products.dedup();
        let pairs = products
            .into_iter()
            .map(|(columns, end)| {
                let kernel = e(pair_product(target, tile, columns as u32, end))?;
                Ok(((columns, end), load_kernel(card, kernel, &mut keep)?))
            })
            .collect::<R<Vec<_>>>()?;
        let halves = HalfProducts::load(card, &mut keep)?;
        let mut own = |kernel| load_kernel(card, e(kernel)?, &mut keep);
        let write = |step, from, into| nano_tower::write(target, step, from, into);
        Ok(Self {
            tile,
            pairs,
            halves,
            scales: own(pair_scales(target))?,
            begin: own(nano_tower::norm(target, TowerUpdate::First, Halves, Panels))?,
            norm: own(nano_tower::norm(target, TowerUpdate::None, Panels, Panels))?,
            finish: own(nano_tower::norm(target, TowerUpdate::None, Exact, Exact))?,
            patches: own(write(TowerStep::Carry, Exact, Halves))?,
            carry: own(write(TowerStep::Carry, Exact, Panels))?,
            merge: own(write(TowerStep::Merge, Exact, Halves))?,
            join: own(write(TowerStep::Join, Halves, Panels))?,
            gelu: own(write(TowerStep::Gelu, Panels, Panels))?,
            attention: own(tower_attention(target, AttentionTile::of(target)))?,
            rows: AttentionTile::of(target),
            land: own(nano_tower::land(target, Panels))?,
            _modules: keep,
        })
    }
}

/// **The tower's graph on one card.**
struct NanoGraph {
    shape: NanoVisionShape,
    kernels: Kernels,
    weights: Weights,
    window: DeviceBuffer,
}

/// **The tower cut for `seats` seats over a region pool of `pool_blocks` blocks**, for its weights to be placed as they
/// arrive.
///
/// # Errors
/// A driver refusal, or no seat.
pub(crate) fn cut(
    card: &Arc<Card>,
    shape: NanoVisionShape,
    pool: (usize, usize),
) -> R<EngineCut<NvidiaVisionEngine>> {
    NvidiaVisionEngine::cut_of(card, shape.frame(), pool, |fill| {
        Ok(NanoGraph {
            shape,
            kernels: Kernels::load(card, &shape)?,
            weights: Weights::cut(card, &shape, fill)?,
            window: held::step_zeros(card, shape.window_bytes())?,
        })
    })
}

/// The most rows of a slice in `room` bytes, `each` a row.
const fn most_rows(room: usize, each: [usize; 2]) -> usize {
    room / (each[0] + each[1]) / WHOLE * WHOLE
}

/// The slices of `rows` rows, at most `most` in one, the first of each and how many it has: as few as hold them, of even
/// length, since a product over a few rows keeps few of a card's processors.
fn slices([rows, most]: [usize; 2]) -> Vec<(usize, usize)> {
    let own = rows
        .div_ceil(rows.div_ceil(most.max(1)).max(1))
        .next_multiple_of(WHOLE);
    (0..rows)
        .step_by(own)
        .map(|first| (first, own.min(rows - first)))
        .collect()
}

/// The rows of `part` from row `first` on, `bytes` each.
fn from_row<'v>(part: &'v DeviceView<'_>, first: usize, bytes: usize) -> R<DeviceView<'v>> {
    part.part(first * bytes, part.len() - first * bytes)
        .map_err(fail)
}

impl NanoGraph {
    /// The window of `patches` patches, laid out in the one buffer.
    fn window(&self, patches: usize) -> R<Window<'_>> {
        let mut at = 0;
        let mut next = |bytes: usize| {
            let own = self.window.view(at, bytes).map_err(fail);
            at += bytes;
            own
        };
        Ok(Window {
            stream: next(patches * LINE)?,
            attended: next(patches * LINE)?,
            planes: next(3 * patches * PLANE)?,
            slice: next(self.window.len() - NanoVisionShape::kept(patches))?,
        })
    }

    /// A kernel of the tower over `rows` rows of `columns`.
    fn run(
        &self,
        stream: &Stream,
        kernel: &Function,
        [rows, columns]: [usize; 2],
        args: &[Arg<'_>],
    ) -> R<()> {
        let c = tower_grid(rows as u32, columns as u32).ok_or("a tower launch")?;
        kernel.launch(c.grid, c.block, c.dynamic_shared_bytes, args, Some(stream))?;
        Ok(())
    }

    /// `matrix` times the first `count` rows at `x`, ending as `end` says in what `pointers` and `words` bind.
    fn product(
        &self,
        stream: &Stream,
        (matrix, end): (Matrix, PairEnd),
        (x, count): (&DeviceView<'_>, usize),
        (pointers, words): (&[Arg<'_>], &[usize]),
    ) -> R<()> {
        let Kernels { tile, pairs, .. } = &self.kernels;
        let Matrix { at, rows, columns } = matrix;
        let (_, kernel) = pairs
            .iter()
            .find(|own| own.0 == (columns, end))
            .ok_or("a product that was not loaded")?;
        let own = [rows as u32, count as u32];
        let c = pair_grid(*tile, own).ok_or("a product's launch")?;
        let weights = self
            .weights
            .panels
            .view(at, matrix_bytes([rows, columns]))
            .map_err(fail)?;
        let mut args = vec![Arg::View(&weights), Arg::View(x)];
        args.extend(pointers);
        args.extend(own.map(Arg::U32));
        args.extend(words.iter().map(|&word| Arg::U32(word as u32)));
        kernel.launch(c.grid, c.block, c.dynamic_shared_bytes, &args, Some(stream))?;
        Ok(())
    }

    /// `matrix` times the first `count` rows at `x` into the stream's rows at `lines`, and the codes of the norm of gain
    /// `gain` behind it into `out`.
    fn update(
        &self,
        stream: &Stream,
        matrix: Matrix,
        [x, lines, out]: [&DeviceView<'_>; 3],
        (count, gain): (usize, usize),
    ) -> R<()> {
        let gain = self.gain(gain)?;
        let codes = count.next_multiple_of(WHOLE) * code_bytes(HIDDEN);
        let squares = out.part(codes, count * SQUARES).map_err(fail)?;
        let args = [out, lines, &gain, &squares].map(Arg::View);
        self.product(stream, (matrix, PairEnd::Stream), (x, count), (&args, &[]))?;
        let c = scales_grid(count as u32).ok_or("a norm's launch")?;
        let args = [
            Arg::View(&squares),
            Arg::View(out),
            Arg::U32(count as u32),
            f(self.shape.0.epsilon),
        ];
        let kernel = &self.kernels.scales;
        kernel.launch(c.grid, c.block, c.dynamic_shared_bytes, &args, Some(stream))?;
        Ok(())
    }

    /// The gain of line `line`.
    fn gain(&self, line: usize) -> R<DeviceView<'_>> {
        self.weights.gains.view(line * LINE, LINE).map_err(fail)
    }

    /// The first `count` rows at `x`, the slice from patch `first`, into Q, K and V of block `at`.
    fn project(
        &self,
        stream: &Stream,
        (window, x): (&Window<'_>, &DeviceView<'_>),
        (across, at): (usize, usize),
        (first, count): (usize, usize),
    ) -> R<()> {
        let planes = from_row(&window.planes, first, PLANE)?;
        let patches = window.planes.len() / (3 * PLANE);
        self.product(
            stream,
            (self.weights.blocks[at].project, PairEnd::Planes),
            (x, count),
            (
                &[Arg::View(&planes), Arg::Ptr(&self.weights.turns)],
                &[first, across, self.shape.0.side, patches],
            ),
        )
    }

    /// The matrix unit's FP16 product of `count` rows of two lines at `x` with `weights` of `columns` columns, sums into
    /// `out`.
    fn halves(
        &self,
        stream: &Stream,
        (weights, columns): (&DeviceBuffer, usize),
        [x, out]: [&DeviceView<'_>; 2],
        count: usize,
    ) -> R<()> {
        // no bias is asked for, so any pointer stands in its place
        let sides = [
            Arg::View(x),
            Arg::Ptr(weights),
            Arg::Ptr(&self.weights.gains),
            Arg::View(out),
        ];
        let shape = [columns as u32, TOWER_HIDDEN, 2 * count as u32];
        self.kernels.halves.launch(stream, sides, shape, 0)
    }
}

impl TowerGraph for NanoGraph {
    fn blocks(&self) -> usize {
        self.shape.0.blocks
    }

    /// The patches' rows, padded, through the embedding and the first norm, and block 0's Q, K and V.
    fn start(&self, stream: &Stream, [across, down]: [usize; 2], patches: &[f32]) -> R<()> {
        let (kernels, window) = (&self.kernels, self.window(across * down)?);
        let NanoTowerShape { patch, padded, .. } = self.shape.0;
        let mut own = Vec::with_capacity(across * down * padded * 4);
        for (at, row) in patches.chunks_exact(patch).enumerate() {
            own.extend(row.iter().flat_map(|value| value.to_le_bytes()));
            own.resize((at + 1) * padded * 4, 0);
        }
        window
            .attended
            .part(0, own.len())
            .and_then(|view| view.write(&own))
            .map_err(fail)?;
        let epsilon = f(self.shape.0.epsilon);
        let [begin, first_gain] = [self.gain(0)?, self.gain(1)?];
        let Slices {
            own,
            parts: [rows, sums],
        } = &window.cut(across * down, self.shape.beside())?;
        for &(first, count) in own {
            let own = from_row(&window.attended, first, padded * 4)?;
            let args = [Arg::View(&own), Arg::View(rows), Arg::U32(padded as u32)];
            self.run(stream, &kernels.patches, [count, padded], &args)?;
            let embedding = (&self.weights.embedding, padded);
            self.halves(stream, embedding, [rows, sums], count)?;
            let lines = from_row(&window.stream, first, LINE)?;
            let args = [
                Arg::View(&lines),
                Arg::View(sums),
                Arg::View(&begin),
                epsilon,
            ];
            self.run(stream, &kernels.begin, [count, HIDDEN], &args)?;
            let gain = Arg::View(&first_gain);
            let args = [Arg::View(&lines), gain, Arg::View(rows), epsilon];
            self.run(stream, &kernels.norm, [count, HIDDEN], &args)?;
            self.project(stream, (&window, rows), (across, 0), (first, count))?;
        }
        Ok(())
    }

    /// The attention of block `at`, its output product and its branch, and the next block's Q, K and V, or behind the last
    /// block the stream's normalised rows.
    fn block(&self, stream: &Stream, [across, down]: [usize; 2], at: usize) -> R<()> {
        let patches = across * down;
        let (kernels, window) = (&self.kernels, self.window(patches)?);
        let heads = self.shape.0.heads as u32;
        let c = attention_grid(kernels.rows, [patches as u32, heads]).ok_or("an attention")?;
        let [q, k, v] = [0, 1, 2].map(|at| from_row(&window.planes, at * patches, PLANE));
        let args = [
            Arg::View(&q?),
            Arg::View(&k?),
            Arg::View(&v?),
            Arg::View(&window.attended),
            Arg::U32(patches as u32),
            Arg::U32(heads),
            f(1.0 / (TOWER_HEAD as f32).sqrt()),
        ];
        kernels
            .attention
            .launch(c.grid, c.block, c.dynamic_shared_bytes, &args, Some(stream))?;
        let own = &self.weights.blocks[at];
        let epsilon = f(self.shape.0.epsilon);
        let last = at + 1 == self.shape.0.blocks;
        let Slices {
            own: slices,
            parts: [wide, narrow],
        } = &window.cut(patches, self.shape.between())?;
        for &(first, count) in slices {
            let attended = from_row(&window.attended, first, LINE)?;
            let lines = &from_row(&window.stream, first, LINE)?;
            let args = [
                Arg::View(&attended),
                Arg::View(wide),
                Arg::U32(TOWER_HIDDEN),
            ];
            self.run(stream, &kernels.carry, [count, HIDDEN], &args)?;
            let rows = [wide, lines, narrow];
            self.update(stream, own.output, rows, (count, 2 + 2 * at))?;
            let gated = (&[Arg::View(wide)][..], &[][..]);
            self.product(stream, (own.branch, PairEnd::Gate), (narrow, count), gated)?;
            self.update(stream, own.down, rows, (count, 3 + 2 * at))?;
            if last {
                let gain = self.gain(3 + 2 * at)?;
                let args = [lines, &gain, &attended].map(Arg::View);
                let args = [&args[..], &[epsilon]].concat();
                self.run(stream, &kernels.finish, [count, HIDDEN], &args)?;
            } else {
                self.project(stream, (&window, narrow), (across, at + 1), (first, count))?;
            }
        }
        Ok(())
    }

    /// The cells through the merger and the projection into the seat's blocks, a break row behind each line but the last.
    fn land(&self, stream: &Stream, [across, down]: [usize; 2], region: &RegionRows<'_>) -> R<()> {
        let (kernels, weights) = (&self.kernels, &self.weights);
        let window = self.window(across * down)?;
        let cells = across * down / CELL;
        let merged = CELL * HIDDEN;
        let output = self.shape.0.output;
        let line = across / PATCH_MERGE;
        let args = [
            Arg::View(&window.attended),
            Arg::View(&window.stream),
            Arg::U32(merged as u32),
            Arg::U32(line as u32),
        ];
        self.run(stream, &kernels.merge, [cells, merged], &args)?;
        let sums_of = |matrix| (matrix, PairEnd::Sums);
        let Slices {
            own,
            parts: [rows, sums],
        } = &window.cut(cells, self.shape.beside())?;
        for &(first, count) in own {
            let own = from_row(&window.stream, first, merged * 4)?;
            self.halves(stream, (&weights.merger, merged), [&own, sums], count)?;
            let args = [Arg::View(sums), Arg::View(rows), Arg::U32(TOWER_HIDDEN)];
            self.run(stream, &kernels.join, [count, HIDDEN], &args)?;
            let out = (&[Arg::View(sums)][..], &[][..]);
            self.product(stream, sums_of(weights.widen), (rows, count), out)?;
            let args = [Arg::View(sums), Arg::View(rows), Arg::U32(output as u32)];
            self.run(stream, &kernels.gelu, [count, output], &args)?;
            let out = from_row(&window.attended, first, output * 4)?;
            let out = (&[Arg::View(&out)][..], &[][..]);
            self.product(stream, sums_of(weights.last), (rows, count), out)?;
        }
        let args = [
            Arg::View(&window.attended),
            Arg::Ptr(&weights.ending),
            Arg::Ptr(region.pool),
            Arg::Ptr(region.table),
            Arg::U32(output as u32),
            Arg::U32(line as u32),
            Arg::U32(region.first),
        ];
        let written = self.shape.frame().rows_of([across, down]);
        self.run(stream, &kernels.land, [written, output], &args)
    }
}

#[cfg(test)]
mod tests;
