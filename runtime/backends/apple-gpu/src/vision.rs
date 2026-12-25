// =============================================================================
// File: vision.rs
// Description: The Qwen3-VL vision tower on Metal (ADR-0065, TF-P02-104): an image window's patch rows to the merged 5,120-wide image rows, every product on the Apple matrix units over half-precision weights with float sums, the activations between products half and the residual stream f32. Heads are padded from 72 to 96 channels, the feed-forward from 4,304 to 4,352, with zero rows and columns, so every product's depth is a whole 128.
// Example: let engine = VisionEngine::new(&device, &parts)?; engine.encode(&device, 8, 6, &patches)?; let rows = engine.rows();
// =============================================================================

//! **The graph is the CPU oracle's** (`tenta_vision_tower::VisionTower::forward`): patch projection
//! (the two temporal taps share one input, so their weights are summed once, in `f32`, at load) with
//! the interpolated position table added in the product's epilogue; 27 blocks of LayerNorm, fused
//! QKV, the vision rotary, non-causal attention, output product and residual, LayerNorm, up with the
//! tanh GELU, down and residual; the post LayerNorm; the four patches of a merge group read as one
//! `4 * hidden` row; `mm.0` with GELU and `mm.2`.
//!
//! **Numerics.** Weights are rounded once to half (exact for the BF16 file; a value half cannot hold
//! is refused by name), activations entering a product are half, sums are `f32`, and the residual
//! stream is `f32`. The position rows and the rotary table are built on the host in binary64 and
//! rounded once to `f32`.
//!
//! **Padding.** A head's 72 channels sit in a 96-wide slot (pairs `j` and `j + 36` of the rotary
//! are the first 72 channels of the slot), so the QKV product writes the padded layout directly
//! (its weight rows and bias for the pad channels are zero), the attention kernel runs at head width
//! 96 (the dot products and the weighted sums over zero channels add nothing) and the output product
//! reads 1,536 columns whose pad weights are zero. The up product pads its 4,304 rows to 4,352 with
//! zero rows and bias (GELU(0) = 0) and the down product pads its depth the same way.

use crate::device::{MetalBuffer, MetalDevice, MetalPipeline};
use crate::error::MetalError;
use crate::refusal::{AppleRefusal, AppleResult};
use crate::whisper::{
    EXTERNAL, EncoderKernels, Part, Pass, WHISPER_NAX_SOURCE, WHISPER_SOURCE,
    attention_known_answer, half_product_known_answer, invalid, narrow, run, whole,
};
use std::ops::Range;
use tenta_device::plugin::repr::{
    CROSS_REGION_FLAG_EMBEDDING_ROWS, CROSS_REGION_FLAG_IMAGE_WINDOWS,
    CROSS_REGION_FLAG_MULTI_WINDOW, CrossRegionRepr, FeatureWindowInput, WorkingSetRepr,
    WorkspacePolicyRepr,
};
use tenta_execution_artifact::{ResidentMetadata, VISION_PLANE_ENCODING};
use tenta_quant::f32_to_fp16;
use tenta_schedule::image_rows::{ImageWindowRefusal, PromisedRows, WindowBounds, WindowGrid};
use tenta_schedule::tower_walk::TowerWalk;
use tenta_vision_tower::{BlockWeights, MERGE, StoredMatrix, TowerParts, TowerShape, position};

/// The Metal source of the tower's own kernels.
pub(crate) const VISION_SOURCE: &str = include_str!("vision.metal");
/// The tower's attention on the matrix units, compiled only where the device has the layout it is hand-mapped for.
pub(crate) const VISION_NAX_SOURCE: &str = include_str!("vision_nax.metal");

/// The head slot the kernels run at and the depth every product is a multiple of.
const SLOT: usize = 96;
const DEPTH: usize = 128;
/// The gemm flags (`ws_nax_gemm`): bias, the tanh GELU, a residual added after it.
const BIAS: u32 = 1;
const GELU_TANH: u32 = 8;
const RESIDUAL: u32 = 4;
/// The most patches one window holds (ADR-0065: 16,384).
const WINDOW_PATCH_CEILING: usize = 16_384;

fn round_up(value: usize, to: usize) -> usize {
    value.div_ceil(to) * to
}

pub(crate) struct Pipelines {
    gemm_f32: MetalPipeline,
    gemm_h: MetalPipeline,
    layer_norm_h: MetalPipeline,
    attention: MetalPipeline,
    rotary: MetalPipeline,
    to_half: MetalPipeline,
    /// Which kernels serve the products and the attention.
    kernels: EncoderKernels,
}

impl Pipelines {
    /// The kernels the open-time layout probe selects; the tests name the simdgroup-matrix and the
    /// scalar reference kernels through `compile_with`.
    fn compile(device: &MetalDevice) -> Result<Self, MetalError> {
        Self::compile_with(device, EncoderKernels::of(device)?)
    }

    /// The matrix-unit kernels where the device has the layout they are hand-mapped for, otherwise
    /// (an M4) the simdgroup-matrix kernels, whose known answers are checked at open (as the scalar
    /// reference's are when it is named): a device that answers wrong is refused by name.
    pub(crate) fn compile_with(
        device: &MetalDevice,
        kernels: EncoderKernels,
    ) -> Result<Self, MetalError> {
        let combined = if kernels == EncoderKernels::MatrixUnits {
            format!("{WHISPER_SOURCE}\n{WHISPER_NAX_SOURCE}\n{VISION_SOURCE}\n{VISION_NAX_SOURCE}")
        } else {
            format!("{WHISPER_SOURCE}\n{VISION_SOURCE}")
        };
        let library = device.compile(&combined)?;
        let (gemm_f32, gemm_h, attention) = match kernels {
            EncoderKernels::MatrixUnits => ("ws_nax_gemm_f32", "ws_nax_gemm_h", "vt_nax_attention"),
            EncoderKernels::Simdgroup => ("ws_sg_gemm_f32", "ws_sg_gemm_h", "vt_sg_attention"),
            EncoderKernels::Scalar => {
                ("ws_plain_gemm_f32", "ws_plain_gemm_h", "vt_plain_attention")
            }
        };
        let pipelines = Self {
            gemm_f32: device.pipeline(&library, gemm_f32)?,
            gemm_h: device.pipeline(&library, gemm_h)?,
            layer_norm_h: device.pipeline(&library, "ws_layer_norm_h")?,
            attention: device.pipeline(&library, attention)?,
            rotary: device.pipeline(&library, "vt_rotary")?,
            to_half: device.pipeline(&library, "vt_to_half")?,
            kernels,
        };
        if kernels != EncoderKernels::MatrixUnits {
            half_product_known_answer(
                device,
                &pipelines.gemm_f32,
                kernels,
                "vision tower product",
            )?;
            attention_known_answer(
                device,
                &pipelines.attention,
                SLOT,
                false,
                kernels,
                "vision tower attention",
            )?;
        }
        Ok(pipelines)
    }

    #[cfg(test)]
    pub(crate) const fn kernels(&self) -> EncoderKernels {
        self.kernels
    }
}

/// Where one block's matrices (half, in the weights buffer) and vectors (f32, in the constants
/// buffer) sit, in bytes.
#[derive(Clone, Copy, Default)]
struct BlockAt {
    qkv: usize,
    out: usize,
    up: usize,
    down: usize,
    ln1_weight: usize,
    ln1_bias: usize,
    qkv_bias: usize,
    out_bias: usize,
    ln2_weight: usize,
    ln2_bias: usize,
    up_bias: usize,
    down_bias: usize,
}

/// A matrix in the weights buffer or a vector in the constants buffer, by byte offset.
#[derive(Default)]
pub(crate) struct TowerLayout {
    patch: usize,
    patch_bias: usize,
    blocks: Vec<BlockAt>,
    post_weight: usize,
    post_bias: usize,
    merger_up: usize,
    merger_up_bias: usize,
    merger_down: usize,
    merger_down_bias: usize,
}

struct Staging {
    weights: Vec<u8>,
    constants: Vec<u8>,
}

impl Staging {
    /// Appends `values` as half, 256-byte aligned; answers the offset. A value half cannot hold is
    /// refused by `what`.
    fn half(&mut self, values: &[f32], what: &str) -> Result<usize, MetalError> {
        self.weights.resize(round_up(self.weights.len(), 256), 0);
        let at = self.weights.len();
        self.weights.reserve(values.len() * 2);
        for value in values {
            let bits = f32_to_fp16(*value);
            if bits & 0x7c00 == 0x7c00 {
                return Err(invalid(format!(
                    "{what}: a value of {value} is not a finite half"
                )));
            }
            self.weights.extend_from_slice(&bits.to_le_bytes());
        }
        Ok(at)
    }

    /// Appends `values` as `f32`, 16-byte aligned; answers the offset.
    fn float(&mut self, values: &[f32]) -> usize {
        self.constants.resize(round_up(self.constants.len(), 16), 0);
        let at = self.constants.len();
        for value in values {
            self.constants.extend_from_slice(&value.to_le_bytes());
        }
        at
    }
}

/// One output row of `matrix` widened into `row`.
fn row_of(matrix: &StoredMatrix, output: usize, row: &mut [f32]) -> Result<(), MetalError> {
    if matrix.row_into(output, row) {
        Ok(())
    } else {
        Err(invalid("a matrix row is outside its matrix"))
    }
}

/// The weights of the tower in the layout the kernels read.
fn stage(parts: &TowerParts, slot: usize) -> Result<(Staging, TowerLayout), MetalError> {
    let shape = &parts.shape;
    let (hidden, heads, head_dim) = (shape.hidden, shape.heads, shape.head_dim());
    let ffn_padded = round_up(shape.ffn, DEPTH);
    let mut staging = Staging {
        weights: Vec::new(),
        constants: Vec::new(),
    };
    let mut layout = TowerLayout::default();

    let summed: Vec<f32> = parts
        .patch_weight0
        .iter()
        .zip(&parts.patch_weight1)
        .map(|(a, b)| a + b)
        .collect();
    layout.patch = staging.half(&summed, "v.patch_embd.weight")?;
    layout.patch_bias = staging.float(&parts.patch_bias);

    let mut row = vec![0.0_f32; hidden];
    let mut wide = vec![0.0_f32; shape.ffn];
    for block in &parts.blocks {
        let mut at = BlockAt::default();
        // QKV: output row (c * heads + h) * slot + d is source row c * hidden + h * head_dim + d.
        let mut padded = vec![0.0_f32; 3 * heads * slot * hidden];
        let mut padded_bias = vec![0.0_f32; 3 * heads * slot];
        for c in 0..3 {
            for h in 0..heads {
                for d in 0..head_dim {
                    let source = c * hidden + h * head_dim + d;
                    let target = (c * heads + h) * slot + d;
                    row_of(&block.qkv, source, &mut row)?;
                    padded[target * hidden..(target + 1) * hidden].copy_from_slice(&row);
                    padded_bias[target] = *block
                        .qkv_bias
                        .get(source)
                        .ok_or_else(|| invalid("the QKV bias is short"))?;
                }
            }
        }
        at.qkv = staging.half(&padded, "attn_qkv.weight")?;
        at.qkv_bias = staging.float(&padded_bias);
        // Output: source columns h * head_dim + d go to h * slot + d.
        let context = heads * slot;
        let mut padded = vec![0.0_f32; hidden * context];
        for output in 0..hidden {
            row_of(&block.out, output, &mut row)?;
            for h in 0..heads {
                let target = output * context + h * slot;
                padded[target..target + head_dim]
                    .copy_from_slice(&row[h * head_dim..(h + 1) * head_dim]);
            }
        }
        at.out = staging.half(&padded, "attn_out.weight")?;
        at.out_bias = staging.float(&block.out_bias);
        // Up: ffn rows padded to ffn_padded with zero rows.
        let mut padded = vec![0.0_f32; ffn_padded * hidden];
        for output in 0..shape.ffn {
            row_of(&block.up, output, &mut row)?;
            padded[output * hidden..(output + 1) * hidden].copy_from_slice(&row);
        }
        at.up = staging.half(&padded, "ffn_up.weight")?;
        let mut padded_bias = block.up_bias.clone();
        padded_bias.resize(ffn_padded, 0.0);
        at.up_bias = staging.float(&padded_bias);
        // Down: depth padded with zero columns.
        let mut padded = vec![0.0_f32; hidden * ffn_padded];
        for output in 0..hidden {
            row_of(&block.down, output, &mut wide)?;
            padded[output * ffn_padded..output * ffn_padded + shape.ffn].copy_from_slice(&wide);
        }
        at.down = staging.half(&padded, "ffn_down.weight")?;
        at.down_bias = staging.float(&block.down_bias);
        at.ln1_weight = staging.float(&block.ln1_weight);
        at.ln1_bias = staging.float(&block.ln1_bias);
        at.ln2_weight = staging.float(&block.ln2_weight);
        at.ln2_bias = staging.float(&block.ln2_bias);
        layout.blocks.push(at);
    }
    layout.post_weight = staging.float(&parts.post_ln_weight);
    layout.post_bias = staging.float(&parts.post_ln_bias);

    let merged = shape.merged_width();
    let mut matrix = vec![0.0_f32; merged * merged];
    for output in 0..merged {
        row_of(
            &parts.merger_up,
            output,
            &mut matrix[output * merged..(output + 1) * merged],
        )?;
    }
    layout.merger_up = staging.half(&matrix, "mm.0.weight")?;
    layout.merger_up_bias = staging.float(&parts.merger_up_bias);
    let mut matrix = vec![0.0_f32; shape.output_width * merged];
    for output in 0..shape.output_width {
        row_of(
            &parts.merger_down,
            output,
            &mut matrix[output * merged..(output + 1) * merged],
        )?;
    }
    layout.merger_down = staging.half(&matrix, "mm.2.weight")?;
    layout.merger_down_bias = staging.float(&parts.merger_down_bias);
    Ok((staging, layout))
}

/// Checks that the Metal tower runs this geometry.
fn check(shape: &TowerShape) -> Result<(), MetalError> {
    let head_dim = shape.head_dim();
    if !shape.hidden.is_multiple_of(DEPTH)
        || !shape.patch_values().is_multiple_of(DEPTH)
        || !shape.merged_width().is_multiple_of(DEPTH)
        || head_dim == 0
        || !head_dim.is_multiple_of(4)
        || head_dim > SLOT
        || !(shape.heads * SLOT).is_multiple_of(DEPTH)
        || MERGE != 2
    {
        return Err(invalid(
            "a vision tower geometry the Metal tower does not run",
        ));
    }
    Ok(())
}

// The buffers of one window's set, by slot (the weights and constants are the pass's arena).
const TABLE: usize = 0;
const X: usize = 1;
const X_NEXT: usize = 2;
const NORMED: usize = 3;
const QKV: usize = 4;
/// The interpolated positions, read once, before the first block's Q, K and V.
const POSITIONS: usize = QKV;
const CONTEXT: usize = 5;
/// The image rows, behind the last attention.
const ROWS: usize = CONTEXT;
const UP: usize = 6;
/// The patches, read once, before the first branch, and the merger's rows, behind the last.
const PATCHES: usize = UP;
const MERGED: usize = UP;
/// The fused Q, K and V rows in half, what the attention reads.
const QKV_HALF: usize = 7;

/// **The buffers of the largest window**, by slot: a load's, so an image allocates nothing.
fn window_of(shape: &TowerShape) -> [usize; 8] {
    let tokens = WINDOW_PATCH_CEILING;
    let hidden = shape.hidden;
    let context = shape.heads * SLOT;
    let merged = tokens / (MERGE * MERGE);
    let up = [
        tokens * round_up(shape.ffn, DEPTH) * 2,
        tokens * shape.patch_values() * 2,
        merged * shape.merged_width() * 2,
    ];
    [
        tokens * shape.head_dim() / 2 * 2 * 4,
        tokens * hidden * 4,
        tokens * hidden * 4,
        tokens * hidden * 2,
        tokens * (3 * context).max(hidden) * 4,
        (tokens * context * 2).max(merged * shape.output_width * 2),
        up.into_iter().max().unwrap_or_default(),
        tokens * 3 * context * 2,
    ]
}

/// The engine's own arena, where its vectors begin, and the place of every part.
pub(crate) fn laid_out(parts: &TowerParts) -> Result<(Vec<u8>, usize, TowerLayout), MetalError> {
    let (staging, layout) = stage(parts, SLOT)?;
    let constants_base = round_up(staging.weights.len(), 256);
    let mut bytes = staging.weights;
    bytes.resize(constants_base, 0);
    bytes.extend_from_slice(&staging.constants);
    Ok((bytes, constants_base, layout))
}

/// The bytes that [`laid_out`] answers for a shape, and where its vectors begin.
pub(crate) fn staged_bytes(shape: &TowerShape) -> (usize, usize) {
    let (hidden, context, merged) = (shape.hidden, shape.heads * SLOT, shape.merged_width());
    let wide = round_up(shape.ffn, DEPTH);
    let after = |to: usize, sizes: &[usize], at: usize| {
        sizes.iter().fold(at, |at, size| round_up(at, to) + size)
    };
    let half = [
        3 * context * hidden,
        hidden * context,
        wide * hidden,
        hidden * wide,
    ]
    .map(|own| own * 2);
    let floats = [
        3 * context,
        hidden,
        wide,
        hidden,
        hidden,
        hidden,
        hidden,
        hidden,
    ]
    .map(|own| own * 4);
    let mut at = [shape.patch_values() * hidden * 2, hidden * 4];
    for _ in 0..shape.blocks {
        at = [after(256, &half, at[0]), after(16, &floats, at[1])];
    }
    let half = [merged * merged * 2, shape.output_width * merged * 2];
    let floats = [hidden, hidden, merged, shape.output_width].map(|own| own * 4);
    let constants = round_up(after(256, &half, at[0]), 256);
    (constants + after(16, &floats, at[1]), constants)
}

/// **The tower on one Metal device.** Weights and constants are uploaded once into one arena; a
/// window runs in the buffers of the largest one, cut at the load, and leaves its half rows in one of them.
pub(crate) struct VisionEngine {
    pipelines: Pipelines,
    shape: TowerShape,
    layout: TowerLayout,
    /// Half matrices, then (at `constants_base`) the f32 vectors.
    arena: MetalBuffer,
    constants_base: usize,
    position_table: Vec<f32>,
    ffn_padded: usize,
    /// The buffers of a window, by slot.
    window: Vec<MetalBuffer>,
}

/// The arguments of one product.
struct Product {
    input: Part,
    weight: usize,
    bias: usize,
    residual: Option<Part>,
    output: Part,
    half_output: bool,
    rows: usize,
    columns: usize,
    depth: usize,
    gelu: bool,
}

impl VisionEngine {
    /// Builds the engine from the tower's parts: pads and rounds the weights, uploads them and
    /// compiles the kernels.
    ///
    /// # Errors
    /// A geometry the kernels do not run, a weight half cannot hold, or a device refusal.
    pub(crate) fn new(device: &MetalDevice, parts: &TowerParts) -> Result<Self, MetalError> {
        check(&parts.shape)?;
        let (bytes, constants_base, layout) = laid_out(parts)?;
        let mut arena = device.allocate_as(crate::device::HeldAs::Weights, bytes.len().max(16))?;
        arena.write(&bytes)?;
        Ok(Self {
            pipelines: Pipelines::compile(device)?,
            shape: parts.shape,
            layout,
            arena,
            constants_base,
            position_table: parts.position_table.clone(),
            ffn_padded: round_up(parts.shape.ffn, DEPTH),
            window: window_of(&parts.shape)
                .into_iter()
                .map(|bytes| device.allocate(bytes))
                .collect::<Result<_, _>>()?,
        })
    }

    fn matrix(&self, offset: usize, rows: usize, depth: usize) -> Part {
        Part {
            slot: EXTERNAL,
            offset,
            length: rows * depth * 2,
        }
    }

    fn vector(&self, offset: usize, length: usize) -> Part {
        Part {
            slot: EXTERNAL,
            offset: self.constants_base + offset,
            length: length * 4,
        }
    }

    fn product<'s>(&'s self, pass: &mut Pass<'s>, p: Product) -> Result<(), MetalError> {
        let weight = self.matrix(p.weight, p.columns, p.depth);
        let bias = self.vector(p.bias, p.columns);
        let flags = BIAS
            | if p.gelu { GELU_TANH } else { 0 }
            | if p.residual.is_some() { RESIDUAL } else { 0 };
        let (groups, threads) = self.pipelines.kernels.product_grid(p.rows, p.columns);
        run(
            pass,
            if p.half_output {
                &self.pipelines.gemm_h
            } else {
                &self.pipelines.gemm_f32
            },
            [p.input, weight, bias, p.residual.unwrap_or(p.input)],
            [p.output],
            &[narrow(p.rows)?, narrow(p.columns)?, narrow(p.depth)?, flags],
            groups,
            threads,
        )
    }

    fn layer_norm<'s>(
        &'s self,
        pass: &mut Pass<'s>,
        input: usize,
        weight: usize,
        bias: usize,
        output: usize,
        rows: usize,
    ) -> Result<(), MetalError> {
        let hidden = self.shape.hidden;
        run(
            pass,
            &self.pipelines.layer_norm_h,
            [
                whole(input),
                self.vector(weight, hidden),
                self.vector(bias, hidden),
            ],
            [whole(output)],
            &[narrow(hidden)?, self.shape.layer_norm_eps.to_bits()],
            [rows, 1, 1],
            [256, 1, 1],
        )
    }

    /// The patch projection with the positions added in the epilogue.
    fn begin<'s>(&'s self, pass: &mut Pass<'s>, tokens: usize) -> Result<(), MetalError> {
        self.product(
            pass,
            Product {
                input: whole(PATCHES),
                weight: self.layout.patch,
                bias: self.layout.patch_bias,
                residual: Some(whole(POSITIONS)),
                output: whole(X),
                half_output: false,
                rows: tokens,
                columns: self.shape.hidden,
                depth: self.shape.patch_values(),
                gelu: false,
            },
        )
    }

    /// The parts of a window's pass: the way in, its blocks, and the rows' way out.
    pub(crate) const fn parts(&self) -> usize {
        self.shape.blocks + 2
    }

    /// **Encodes the window's `parts`** ([`Self::parts`]). What a block reads of what stands before it is X and TABLE, which
    /// nothing between two segments writes.
    fn passes<'s>(
        &'s self,
        pass: &mut Pass<'s>,
        tokens: usize,
        parts: &Range<usize>,
    ) -> Result<(), MetalError> {
        let shape = &self.shape;
        let (hidden, heads) = (shape.hidden, shape.heads);
        let head_dim = shape.head_dim();
        let context = heads * SLOT;
        let qkv_width = 3 * context;
        let merged_width = shape.merged_width();
        let merged_rows = tokens / (MERGE * MERGE);
        let layout = &self.layout;
        if parts.start == 0 {
            self.begin(pass, tokens)?;
        }
        let (current, other) = (X, X_NEXT);
        let qkv_half_bytes = tokens * qkv_width * 2;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let (attention_groups, attention_threads) =
            self.pipelines.kernels.attention_grid(heads, tokens);
        let blocks = parts.start.max(1) - 1..parts.end.min(self.parts() - 1) - 1;
        for block in layout.blocks.get(blocks).unwrap_or_default() {
            self.layer_norm(
                pass,
                current,
                block.ln1_weight,
                block.ln1_bias,
                NORMED,
                tokens,
            )?;
            self.product(
                pass,
                Product {
                    input: whole(NORMED),
                    weight: block.qkv,
                    bias: block.qkv_bias,
                    residual: None,
                    output: whole(QKV),
                    half_output: false,
                    rows: tokens,
                    columns: qkv_width,
                    depth: hidden,
                    gelu: false,
                },
            )?;
            run(
                pass,
                &self.pipelines.rotary,
                [whole(TABLE)],
                [whole(QKV)],
                &[
                    narrow(tokens)?,
                    narrow(2 * heads)?,
                    narrow(qkv_width)?,
                    narrow(SLOT)?,
                    narrow(head_dim / 2)?,
                ],
                [1, 2 * heads, tokens],
                [head_dim / 2, 1, 1],
            )?;
            run(
                pass,
                &self.pipelines.to_half,
                [whole(QKV)],
                [whole(QKV_HALF)],
                &[narrow(tokens * qkv_width / 4)?],
                [(tokens * qkv_width / 4).div_ceil(256), 1, 1],
                [256, 1, 1],
            )?;
            let block_of = |index: usize| Part {
                slot: QKV_HALF,
                offset: index * context * 2,
                length: qkv_half_bytes - index * context * 2,
            };
            run(
                pass,
                &self.pipelines.attention,
                [block_of(0), block_of(1), block_of(2)],
                [whole(CONTEXT)],
                &[
                    narrow(tokens)?,
                    narrow(tokens)?,
                    narrow(heads)?,
                    narrow(qkv_width)?,
                    scale.to_bits(),
                ],
                attention_groups,
                attention_threads,
            )?;
            self.product(
                pass,
                Product {
                    input: whole(CONTEXT),
                    weight: block.out,
                    bias: block.out_bias,
                    residual: Some(whole(current)),
                    output: whole(other),
                    half_output: false,
                    rows: tokens,
                    columns: hidden,
                    depth: context,
                    gelu: false,
                },
            )?;
            self.layer_norm(
                pass,
                other,
                block.ln2_weight,
                block.ln2_bias,
                NORMED,
                tokens,
            )?;
            self.product(
                pass,
                Product {
                    input: whole(NORMED),
                    weight: block.up,
                    bias: block.up_bias,
                    residual: None,
                    output: whole(UP),
                    half_output: true,
                    rows: tokens,
                    columns: self.ffn_padded,
                    depth: hidden,
                    gelu: true,
                },
            )?;
            self.product(
                pass,
                Product {
                    input: whole(UP),
                    weight: block.down,
                    bias: block.down_bias,
                    residual: Some(whole(other)),
                    output: whole(current),
                    half_output: false,
                    rows: tokens,
                    columns: hidden,
                    depth: self.ffn_padded,
                    gelu: false,
                },
            )?;
        }
        if parts.end < self.parts() {
            return Ok(());
        }
        self.layer_norm(
            pass,
            current,
            layout.post_weight,
            layout.post_bias,
            NORMED,
            tokens,
        )?;
        // Four consecutive patches are one merge group: the normed rows read `4 * hidden` wide.
        self.product(
            pass,
            Product {
                input: whole(NORMED),
                weight: layout.merger_up,
                bias: layout.merger_up_bias,
                residual: None,
                output: whole(MERGED),
                half_output: true,
                rows: merged_rows,
                columns: merged_width,
                depth: merged_width,
                gelu: true,
            },
        )?;
        self.product(
            pass,
            Product {
                input: whole(MERGED),
                weight: layout.merger_down,
                bias: layout.merger_down_bias,
                residual: None,
                output: whole(ROWS),
                half_output: true,
                rows: merged_rows,
                columns: shape.output_width,
                depth: merged_width,
                gelu: false,
            },
        )
    }

    /// **Runs `parts` of one window**: `grid_w x grid_h` patches (both even) in merge-group
    /// order, `patch_values` each. Answers the device's span in seconds; behind the last part ([`Self::parts`]) the merged
    /// rows, `grid_w / 2 * grid_h / 2` of `output_width` half values, are at the beginning of [`Self::rows`]. Parts that
    /// begin past the first go on with the window whose parts before them ran last: the caller holds that it is the same.
    ///
    /// # Errors
    /// A grid or patch buffer that does not fit, a value that is not finite, or a device refusal.
    pub(crate) fn encode(
        &mut self,
        device: &MetalDevice,
        (grid_w, grid_h): (usize, usize),
        patches: &[f32],
        parts: Range<usize>,
    ) -> Result<f64, MetalError> {
        let shape = &self.shape;
        if grid_w == 0
            || grid_h == 0
            || !grid_w.is_multiple_of(MERGE)
            || !grid_h.is_multiple_of(MERGE)
        {
            return Err(invalid(format!(
                "a {grid_w}x{grid_h} patch grid is not a whole even grid"
            )));
        }
        let tokens = grid_w * grid_h;
        if tokens > WINDOW_PATCH_CEILING || patches.len() != tokens * shape.patch_values() {
            return Err(invalid(
                "the patch buffer does not hold the window's patches",
            ));
        }
        if parts.start == 0 {
            self.lay_inputs((grid_w, grid_h), patches)?;
        }
        let mut set = std::mem::take(&mut self.window);
        let seconds = self.run(device, tokens, &parts, &mut set);
        self.window = set;
        seconds
    }

    /// The host's inputs of a window into its buffers: half patches, the interpolated positions in merge-group order, and
    /// the rotary angles' cosines and sines.
    fn lay_inputs(
        &mut self,
        (grid_w, grid_h): (usize, usize),
        patches: &[f32],
    ) -> Result<(), MetalError> {
        if !patches.iter().all(|value| value.is_finite()) {
            return Err(invalid("a patch value is not finite"));
        }
        let shape = &self.shape;
        let tokens = grid_w * grid_h;
        let (hidden, head_dim) = (shape.hidden, shape.head_dim());
        let coords = position::merge_group_coordinates(grid_w, grid_h);
        let patch_bytes: Vec<u8> = patches
            .iter()
            .flat_map(|value| f32_to_fp16(*value).to_le_bytes())
            .collect();
        let raster = position::interpolate_table(
            &self.position_table,
            shape.position_side,
            hidden,
            grid_w,
            grid_h,
        )
        .map_err(|refusal| invalid(refusal.to_string()))?;
        let mut position_bytes = Vec::with_capacity(tokens * hidden * 4);
        for (row, col) in &coords {
            let at = (row * grid_w + col) * hidden;
            let source = raster
                .get(at..at + hidden)
                .ok_or_else(|| invalid("a position row is outside the grid"))?;
            for value in source {
                position_bytes.extend_from_slice(&(*value as f32).to_le_bytes());
            }
        }
        drop(raster);
        let pairs = head_dim / 2;
        let section = pairs / 2;
        let mut table = Vec::with_capacity(tokens * pairs * 2 * 4);
        for (row, col) in &coords {
            let angles: Vec<f64> = (0..pairs)
                .map(|j| {
                    let (place, k) = if j < section {
                        (*row, j)
                    } else {
                        (*col, j - section)
                    };
                    place as f64 * shape.rope_theta.powf(-2.0 * k as f64 / pairs as f64)
                })
                .collect();
            for angle in &angles {
                table.extend_from_slice(&(angle.cos() as f32).to_le_bytes());
            }
            for angle in &angles {
                table.extend_from_slice(&(angle.sin() as f32).to_le_bytes());
            }
        }

        for (slot, bytes) in [
            (PATCHES, &patch_bytes),
            (POSITIONS, &position_bytes),
            (TABLE, &table),
        ] {
            self.window[slot].as_bytes_mut()[..bytes.len()].copy_from_slice(bytes);
        }
        Ok(())
    }

    fn run(
        &self,
        device: &MetalDevice,
        tokens: usize,
        parts: &Range<usize>,
        set: &mut [MetalBuffer],
    ) -> Result<f64, MetalError> {
        let mut pass = Pass {
            batch: device.batch(set)?,
            arena: Some(&self.arena),
            bases: Vec::new(),
        };
        self.passes(&mut pass, tokens, parts)?;
        Ok(pass.batch.finish()?.gpu_seconds)
    }

    /// The merged rows of the window encoded last, half.
    pub(crate) fn rows(&self) -> &[u8] {
        self.window[ROWS].as_bytes()
    }
}

// ---- The tower as a sealed model (ADR-0016 amendment of 2026-11-01, profile kind 10) ---------------

/// Reads the image's sources by name, each held to its span, encoding and size.
struct Sources<'a> {
    metadata: &'a ResidentMetadata,
    weights: &'a [u8],
    constants: &'a [u8],
}

impl Sources<'_> {
    fn find(&self, name: &str, span: u32, encoding: u32, elements: usize) -> AppleResult<&[u8]> {
        let refuse = |reason: String| AppleRefusal::NotComputed(reason);
        let source = self
            .metadata
            .sources
            .iter()
            .find(|source| source.name == name)
            .ok_or_else(|| refuse(format!("the vision image has no `{name}`")))?;
        let width = if encoding == VISION_PLANE_ENCODING {
            2
        } else {
            4
        };
        let start = usize::try_from(source.destination_offset)
            .map_err(|_| refuse(format!("`{name}` lies past this host's addresses")))?;
        if source.destination_span != span
            || source.destination_encoding != encoding
            || source.destination_length != (elements * width) as u64
        {
            return Err(refuse(format!(
                "`{name}` is not {elements} values of encoding {encoding} in span {span}"
            )));
        }
        let within = if span == 0 {
            self.weights
        } else {
            self.constants
        };
        within
            .get(start..start + elements * width)
            .ok_or_else(|| refuse(format!("`{name}` lies past its span")))
    }

    fn vector(&self, name: &str, count: usize) -> AppleResult<Vec<f32>> {
        Ok(self
            .find(name, 1, 0, count)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect())
    }

    fn matrix(&self, name: &str, outputs: usize, inputs: usize) -> AppleResult<StoredMatrix> {
        let bits = self
            .find(name, 0, VISION_PLANE_ENCODING, outputs * inputs)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_le_bytes(*pair))
            .collect();
        StoredMatrix::from_bf16(inputs, outputs, bits)
            .map_err(|error| AppleRefusal::NotComputed(error.to_string()))
    }
}

/// The geometry of a `qwen3vl-vision-tower` image, from its vision block.
fn shape_of(metadata: &ResidentMetadata) -> AppleResult<TowerShape> {
    let vision = metadata.vision.as_ref().ok_or_else(|| {
        AppleRefusal::NotComputed("a vision tower image carries the vision block".to_owned())
    })?;
    vision
        .admit()
        .map_err(|error| AppleRefusal::NotComputed(format!("the vision block: {error}")))?;
    let count = |value: u32| value as usize;
    if count(vision.spatial_merge) != MERGE {
        return Err(AppleRefusal::NotComputed(
            "a spatial merge other than two is not qwen3vl_merger's".to_owned(),
        ));
    }
    Ok(TowerShape {
        hidden: count(vision.hidden),
        heads: count(vision.heads),
        ffn: count(vision.feed_forward),
        blocks: count(vision.blocks),
        patch: count(vision.patch_size),
        position_side: count(vision.position_side),
        output_width: count(vision.projection),
        layer_norm_eps: f32::from_bits(vision.epsilon_bits),
        rope_theta: f64::from(f32::from_bits(vision.rope_theta_bits)),
    })
}

/// **What a sealed tower holds from its load on**, from its metadata (`plan_working_set_bytes`, group 24): the buffers of
/// its largest window as its working set, and beside its arena of `arena` bytes the weights its load lays out again. A
/// seat's region of image rows is the pool's.
///
/// # Errors
/// A geometry no engine here runs.
pub(crate) fn tower_working_set(
    metadata: &ResidentMetadata,
    arena: u64,
    exact: bool,
    page: u64,
) -> AppleResult<WorkingSetRepr> {
    let (window, weights) = if is_nano(metadata) {
        let vision = metadata.vision.as_ref().ok_or(AppleRefusal::OutOfRange)?;
        crate::nano::tower_price(vision, exact)?
    } else {
        let shape = shape_of(metadata)?;
        check(&shape).map_err(AppleRefusal::from)?;
        (window_of(&shape).to_vec(), vec![staged_bytes(&shape).0])
    };
    let sum = |sizes: &[usize]| {
        sizes
            .iter()
            .map(|&size| crate::seats::paged(size, page))
            .sum::<u64>()
    };
    let bytes = sum(&window);
    Ok(WorkingSetRepr {
        struct_size: std::mem::size_of::<WorkingSetRepr>(),
        allocations: window.len() as u64,
        bytes,
        budgeted: bytes,
        pass_scratch_bytes: bytes,
        device_weight_bytes: arena
            .checked_add(sum(&weights))
            .ok_or(AppleRefusal::OutOfRange)?,
        ..WorkingSetRepr::UNWRITTEN
    })
}

/// Whether the image is NemoChonk Nano's tower; the other one is Qwen3-VL's.
fn is_nano(metadata: &ResidentMetadata) -> bool {
    metadata.architecture_name == tenta_execution_artifact::NEMOCHONK_VISION_ARCHITECTURE
}

/// **The tower's parts from a sealed `qwen3vl-vision-tower` image**: the shape from the vision
/// block, every tensor by its source name; the `BF16` planes from the weights span (code 1) and the
/// `F32` tensors from the constants span (code 0).
fn parts_of(
    metadata: &ResidentMetadata,
    weights: &[u8],
    constants: &[u8],
) -> AppleResult<TowerParts> {
    let shape = shape_of(metadata)?;
    let sources = Sources {
        metadata,
        weights,
        constants,
    };
    let (h, f, m) = (shape.hidden, shape.ffn, shape.merged_width());
    let taps = h * shape.patch_values();
    let side = shape.position_side;
    let mut blocks = Vec::with_capacity(shape.blocks);
    for block in 0..shape.blocks {
        let name = |suffix: &str| format!("v.blk.{block}.{suffix}");
        blocks.push(BlockWeights {
            ln1_weight: sources.vector(&name("ln1.weight"), h)?,
            ln1_bias: sources.vector(&name("ln1.bias"), h)?,
            qkv: sources.matrix(&name("attn_qkv.weight"), 3 * h, h)?,
            qkv_bias: sources.vector(&name("attn_qkv.bias"), 3 * h)?,
            out: sources.matrix(&name("attn_out.weight"), h, h)?,
            out_bias: sources.vector(&name("attn_out.bias"), h)?,
            ln2_weight: sources.vector(&name("ln2.weight"), h)?,
            ln2_bias: sources.vector(&name("ln2.bias"), h)?,
            up: sources.matrix(&name("ffn_up.weight"), f, h)?,
            up_bias: sources.vector(&name("ffn_up.bias"), f)?,
            down: sources.matrix(&name("ffn_down.weight"), h, f)?,
            down_bias: sources.vector(&name("ffn_down.bias"), h)?,
        });
    }
    Ok(TowerParts {
        shape,
        patch_weight0: sources.vector("v.patch_embd.weight", taps)?,
        patch_weight1: sources.vector("v.patch_embd.weight.1", taps)?,
        patch_bias: sources.vector("v.patch_embd.bias", h)?,
        position_table: sources.vector("v.position_embd.weight", side * side * h)?,
        blocks,
        post_ln_weight: sources.vector("v.post_ln.weight", h)?,
        post_ln_bias: sources.vector("v.post_ln.bias", h)?,
        merger_up: sources.matrix("mm.0.weight", m, m)?,
        merger_up_bias: sources.vector("mm.0.bias", m)?,
        merger_down: sources.matrix("mm.2.weight", shape.output_width, m)?,
        merger_down_bias: sources.vector("mm.2.bias", shape.output_width)?,
    })
}

/// **The engine of a sealed tower**, by its profile.
enum TowerEngine {
    /// Qwen3-VL's, its weights padded and rounded into an arena of its own.
    Qwen(Box<VisionEngine>),
    /// NemoChonk Nano's, whose matrices are read where they lie in the sealed arena.
    Nano(Box<crate::nano::NanoTower>),
}

/// What the ends of a NemoChonk Nano pass take, in blocks: a part of that tower ends behind an attention, so the first has
/// no block's branch before it and the last has a branch and no attention. The medians of 15 windows of 4,144 to 5,208
/// patches (TF-P02-142, 2026-12-24).
const NANO_ENDS: [f64; 2] = [0.4, 0.8];

impl TowerEngine {
    fn patch_values(&self) -> usize {
        match self {
            Self::Qwen(engine) => engine.shape.patch_values(),
            Self::Nano(engine) => engine.patch_values(),
        }
    }

    /// The width of an image row.
    fn row_width(&self) -> usize {
        match self {
            Self::Qwen(engine) => engine.shape.output_width,
            Self::Nano(engine) => engine.row_width(),
        }
    }

    /// The most patches of a window.
    fn most_patches(&self) -> usize {
        match self {
            Self::Qwen(_) => WINDOW_PATCH_CEILING,
            Self::Nano(engine) => engine.most_patches(),
        }
    }

    /// What bounds the tower's windows, whose seats draw their rows from a pool of `pool_rows`.
    fn bounds(&self, pool_rows: usize) -> WindowBounds {
        let side = match self {
            Self::Qwen(_) => None,
            Self::Nano(engine) => Some(engine.side()),
        };
        WindowBounds {
            patches: self.most_patches(),
            side,
            seat_rows: pool_rows,
            breaks: side.is_some(),
        }
    }

    /// The blocks of the tower.
    const fn blocks(&self) -> usize {
        match self {
            Self::Qwen(engine) => engine.parts() - 2,
            Self::Nano(engine) => engine.parts() - 2,
        }
    }

    /// The walk of its passes.
    const fn walk(&self) -> TowerWalk {
        let walk = TowerWalk::of(self.blocks());
        match self {
            Self::Qwen(_) => walk,
            Self::Nano(_) => walk.with_ends(NANO_ENDS),
        }
    }

    /// `parts` of one window; behind its last its rows are at the beginning of [`Self::rows`].
    fn encode(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        grid: (usize, usize),
        values: &[f32],
        parts: Range<usize>,
    ) -> Result<(), MetalError> {
        match self {
            Self::Qwen(engine) => engine.encode(device, grid, values, parts),
            Self::Nano(engine) => engine.encode(device, arena, grid, values, parts),
        }
        .map(drop)
    }

    /// The half rows of the window encoded last.
    fn rows(&self) -> &[u8] {
        match self {
            Self::Qwen(engine) => engine.rows(),
            Self::Nano(engine) => engine.rows(),
        }
    }
}

/// What a seat holds: its region of half rows (made at the first window, released with the rows) and
/// each window's rows in call order.
#[derive(Default)]
struct VisionSeat {
    region: Option<MetalBuffer>,
    rows: usize,
    windows: Vec<WindowGrid>,
}

/// **A sealed vision tower and its seats** (ABI 31 group 32 with image windows).
pub(crate) struct VisionTowerModel {
    engine: TowerEngine,
    /// The window the engine stopped in at a block's end (ABI 91), and what a block takes.
    walk: TowerWalk,
    /// The most rows of a window.
    max_rows: usize,
    /// What the tower takes of a window and lets a seat hold.
    bounds: WindowBounds,
    /// The rows the seats are promised, out of the pool the host planned. No memory is held for a row before a window needs it.
    rows: PromisedRows,
    seats: Vec<VisionSeat>,
    /// **What each seat's region is charged to the pool's budget** (`OneBudget(P)`, ABI 50), in whole pages:
    /// taken at the window that makes or widens the seat's region, after the device's room held the region, and
    /// given back with the region (`drop_cross`, `release_seat`, `retire_seat`), so a seat is charged exactly
    /// while it holds its region.
    charged: Vec<u64>,
    /// The seats' bookkeeping; under `OneBudget(P)` it holds the budget the seats' records are
    /// charged to ([`crate::seats::SeatPool::hold_records_under`]).
    pool: crate::seats::SeatPool,
}

impl VisionTowerModel {
    /// Cuts the tower from the sealed image's spans, which begin at `bases` in `arena`.
    ///
    /// # Errors
    /// An image of a tower no engine here runs, or a device refusal.
    pub(crate) fn from_resident(
        device: &MetalDevice,
        metadata: &ResidentMetadata,
        (weights, constants): (&[u8], &[u8]),
        (arena, bases): (&MetalBuffer, (usize, usize)),
        (policy, exact): (&WorkspacePolicyRepr, bool),
        (account_cap, owner): (u64, u64),
    ) -> AppleResult<Self> {
        let max_rows = metadata
            .vision
            .as_ref()
            .map_or(0, |vision| vision.max_rows as usize);
        let engine = if is_nano(metadata) {
            let engine =
                crate::nano::NanoTower::of_resident(device, metadata, bases, arena, exact)?;
            TowerEngine::Nano(Box::new(engine))
        } else {
            let parts = parts_of(metadata, weights, constants)?;
            TowerEngine::Qwen(Box::new(VisionEngine::new(device, &parts)?))
        };
        let narrow = |value: u64| usize::try_from(value).map_err(|_| AppleRefusal::OutOfRange);
        let seats = narrow(policy.seats.into())?;
        let budget = (crate::placement::pool_mode(policy) == crate::placement::PoolMode::OneBudget)
            .then_some(policy.pool_value);
        // the rows the host planned; two of the largest pictures' where it named none
        let pool_rows = if policy.pool_kind == WorkspacePolicyRepr::POOL_POSITIONS {
            narrow(policy.pool_value)?.max(max_rows)
        } else {
            2 * max_rows
        };
        let mut pool = crate::seats::SeatPool::new(
            device,
            1,
            1,
            crate::placement::SeatPlan {
                seats,
                window: 1,
                pool_blocks: seats,
                cache: crate::placement::CacheKind::Half,
                budget,
                account_cap,
                owner,
                recurrent_state_f32: false,
            },
        )?;
        if let Some(bytes) = budget {
            let page = crate::platform::page_bytes().ok_or(AppleRefusal::OutOfRange)?;
            pool.hold_records_under(device.budget_ledger(), bytes, page)?;
        }
        let bounds = engine.bounds(pool_rows);
        Ok(Self {
            walk: engine.walk(),
            engine,
            max_rows,
            bounds,
            rows: PromisedRows::of(pool_rows, seats),
            seats: (0..seats).map(|_| VisionSeat::default()).collect(),
            charged: vec![0; seats],
            pool,
        })
    }

    /// **The bytes the region of a seat's one largest window is charged** under the pool's budget.
    pub(crate) fn seat_record_bytes(&self) -> u64 {
        self.record_bytes(self.region_bytes())
    }

    /// What a region of `bytes` is charged, in whole pages of the budget.
    fn record_bytes(&self, bytes: usize) -> u64 {
        let page = self
            .pool
            .budget()
            .map_or(1, crate::seats::PoolBudget::granule);
        crate::seats::paged(bytes.max(16), page)
    }

    /// **Charges `seat` up to `record`** to the pool's budget (`OneBudget(P)`): `false`, with nothing
    /// taken, when it does not fit. Without a budget nothing is charged and the answer is `true`.
    fn charge(&mut self, seat: usize, record: u64) -> bool {
        let Some(charged) = self.charged.get_mut(seat) else {
            return true;
        };
        if self.pool.budget().is_none() || *charged >= record {
            return true;
        }
        if self.pool.hold_record(record - *charged).is_err() {
            return false;
        }
        *charged = record;
        true
    }

    /// **`reserve_seat`**: the rows of all of a request's pictures, promised out of the pool or not at all. The first window makes a
    /// region of the promised rows, so no later one moves it.
    pub(crate) fn reserve(
        &mut self,
        seat: usize,
        rows: usize,
    ) -> AppleResult<Option<(usize, usize)>> {
        self.pool.admit(seat)?;
        match self.rows.promise(seat, rows) {
            None => self.pool.reserve(seat, rows),
            short => Ok(short),
        }
    }

    /// Gives back what `seat` is charged past `record`.
    fn release_to(&mut self, seat: usize, record: u64) -> AppleResult<()> {
        let Some(charged) = self.charged.get_mut(seat).filter(|own| **own > record) else {
            return Ok(());
        };
        let given = std::mem::replace(charged, record) - record;
        self.pool.release_record(given)
    }

    /// **`acquire_seat`**: the lowest id nobody took; `Err(pool)` (the ABI's pool code,
    /// `EXHAUSTED_SEAT_IDS`) with nothing taken when there is none. **Nothing is charged here**: a seat's
    /// record is its region, charged at the window that makes it, after the device's room held it
    /// (the coordinator's decision of 2026-12-06: a record charged here was counted twice when the region was
    /// asked of a room that counts what the ledger backs); a budget that cannot give it is that window's
    /// `BUSY`.
    pub(crate) fn acquire(&mut self, device: &MetalDevice) -> Result<usize, u32> {
        // what refused maps took comes back first, where the device has it again (plan 3.5)
        self.pool.recover(|| crate::seats::device_can_give(device));
        let Some(seat) = self.pool.first_free() else {
            return Err(tenta_device::plugin::repr::SeatAcquireRepr::EXHAUSTED_SEAT_IDS);
        };
        self.pool.mark_live(seat);
        Ok(seat)
    }

    /// **Gives a seat's record back** to the budget (`drop_cross`, and `retire_seat` after it) with the rows it was promised, and
    /// gives up a window of the seat's the engine stopped in.
    pub(crate) fn release_record(&mut self, seat: usize) -> AppleResult<()> {
        self.walk.give_up(seat as u32);
        self.rows.promise(seat, 0);
        self.release_to(seat, 0)
    }

    /// Tests: the pool's budget figures under `OneBudget(P)`.
    #[cfg(test)]
    pub(crate) fn budget_figures(&self) -> Option<crate::seats::BudgetFigures> {
        self.pool.budget_figures()
    }

    /// Tests: what the device allocated for the seats' regions.
    #[cfg(test)]
    pub(crate) fn allocated_seat_bytes(&self) -> u64 {
        self.seats
            .iter()
            .filter_map(|held| held.region.as_ref())
            .map(|region| region.allocated_bytes() as u64)
            .sum()
    }

    pub(crate) const fn pool(&self) -> &crate::seats::SeatPool {
        &self.pool
    }

    pub(crate) const fn pool_mut(&mut self) -> &mut crate::seats::SeatPool {
        &mut self.pool
    }

    pub(crate) const fn seat_count(&self) -> usize {
        self.seats.len()
    }

    /// The bytes a window's most rows take: `max_rows` rows of half values.
    pub(crate) fn region_bytes(&self) -> usize {
        self.max_rows * self.engine.row_width() * 2
    }

    /// **The bytes of the region a window that brings `seat` to `rows` rows needs**: the promised rows', so that one region serves all
    /// of a request's pictures. A window that nothing was promised for makes room for the largest picture.
    fn region_of(&self, seat: usize, rows: usize) -> usize {
        let promised = self.rows.promised(seat);
        let rows = if promised >= rows {
            promised
        } else {
            rows.max(self.max_rows)
        };
        rows * self.engine.row_width() * 2
    }

    /// **`get_cross_region`**: rows of the projection's width, several image windows to a region.
    pub(crate) fn cross_region(&self) -> CrossRegionRepr {
        CrossRegionRepr {
            struct_size: std::mem::size_of::<CrossRegionRepr>(),
            needs_cross: 1,
            bins: self.engine.patch_values() as u32,
            frames: self.engine.most_patches() as u32,
            cross_positions: self.max_rows as u32,
            bytes: self.region_bytes() as u64,
            flags: CROSS_REGION_FLAG_EMBEDDING_ROWS
                | CROSS_REGION_FLAG_MULTI_WINDOW
                | CROSS_REGION_FLAG_IMAGE_WINDOWS,
            row_width: self.engine.row_width() as u32,
        }
    }

    pub(crate) fn seat_figures(&self, seat: usize) -> AppleResult<crate::placement::SeatFigures> {
        self.pool.admit(seat)?;
        Ok(crate::placement::SeatFigures {
            held_positions: 0,
            held_blocks: 0,
            pool_blocks: self.pool.pool_blocks() as u64,
            free_blocks: self.pool.free_blocks() as u64,
            // under the pool's budget the records it charges; otherwise every id's region
            cache_bytes: match self.pool.budget_records() {
                Some(records) => records,
                None => (self.seats.len() * self.region_bytes()) as u64,
            },
            occupancy: self.pool.occupancy(seat),
            rewinds: true,
        })
    }

    /// The width of a row, which a paired text model's hidden width must equal.
    pub(crate) fn row_width(&self) -> usize {
        self.engine.row_width()
    }

    /// The rows `seat` holds.
    pub(crate) fn rows_held(&self, seat: usize) -> usize {
        self.seats.get(seat).map_or(0, |held| held.rows)
    }

    /// The rows of each window `seat` holds, in call order.
    pub(crate) fn windows(&self, seat: usize) -> Vec<WindowGrid> {
        let held = self.seats.get(seat).into_iter();
        held.flat_map(|held| held.windows.iter().copied()).collect()
    }

    /// The half rows `start..start + count` of `seat`'s region as bytes, `None` past the rows it holds.
    pub(crate) fn row_bytes(&self, seat: usize, start: usize, count: usize) -> Option<&[u8]> {
        let held = self.seats.get(seat)?;
        let width = self.engine.row_width() * 2;
        if start.checked_add(count)? > held.rows {
            return None;
        }
        held.region
            .as_ref()?
            .as_bytes()
            .get(start * width..(start + count) * width)
    }

    /// The seat's region and the rows it holds, as half values: what a paired text seat reads.
    #[cfg(test)]
    pub(crate) fn held_rows(&self, seat: usize) -> Option<(&MetalBuffer, usize)> {
        let held = self.seats.get(seat)?;
        held.region.as_ref().map(|region| (region, held.rows))
    }

    /// The window's next segment within its budget, the rest of it where it carries none. A failed device leaves nothing
    /// to go on from.
    fn encode_segment(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        (seat, grid): (usize, [usize; 2]),
        window: &FeatureWindowInput<'_>,
    ) -> AppleResult<()> {
        let (walked, patches) = ((seat as u32, grid), grid[0] * grid[1]);
        let budget = (window.cut_ms() > 0)
            .then(|| std::time::Duration::from_millis(u64::from(window.cut_ms())));
        let stood = self.walk.stands(walked, window.values);
        let segment = self.walk.segment(stood, patches, budget);
        let parts = segment.from..segment.to;
        let ran = self
            .engine
            .encode(device, arena, grid.into(), window.values, parts);
        if let Err(error) = ran {
            self.walk.forget();
            return Err(error.into());
        }
        if self.walk.ran(segment, walked, window.values) {
            Ok(())
        } else {
            Err(AppleRefusal::TowerPassCut)
        }
    }

    /// **`encode_features`**: one image window appended to the seat's region, after the rows it
    /// holds. Answers the rows added. Every rule is checked before any work. **A window with a cut budget** (ABI 91) may
    /// stop at a block's end ([`AppleRefusal::TowerPassCut`]), the seat as it was; the same window goes on from there.
    pub(crate) fn encode_features(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        seat: usize,
        window: &FeatureWindowInput<'_>,
    ) -> AppleResult<usize> {
        self.pool.admit(seat)?;
        let patch_values = self.engine.patch_values();
        if !window.is_image() {
            return Err(AppleRefusal::NotComputed(
                "a vision tower takes image windows only (FLAG_IMAGE_PATCHES): a mel window is \
                 refused"
                    .to_owned(),
            ));
        }
        let (grid_w, grid_h) = (
            usize::from(window.grid_width),
            usize::from(window.grid_height),
        );
        if window.bins as usize != patch_values
            || grid_w * grid_h != window.frames as usize
            || window.values.len() != grid_w * grid_h * patch_values
        {
            return Err(AppleRefusal::NotComputed(format!(
                "a window of {} patches of {} values on a {grid_w} x {grid_h} grid is not this \
                 tower's patch window",
                window.frames, window.bins
            )));
        }
        let held = self.seats.get(seat).ok_or(AppleRefusal::OutOfRange)?;
        let sides = (window.grid_width, window.grid_height);
        let added = self.bounds.admit(sides, held.rows).map_err(|refused| {
            let why = refused.to_string();
            match refused {
                ImageWindowRefusal::PastTheSeat { .. } => AppleRefusal::InputRefused(why),
                _ => AppleRefusal::NotComputed(why),
            }
        })?;
        let grid = self.bounds.grid(sides);
        let region_bytes = self.region_of(seat, held.rows + added);
        // a region this window makes, or widens
        let fresh = held
            .region
            .as_ref()
            .is_none_or(|region| region.byte_len() < region_bytes);
        // **A seat is charged at the window that makes its region** (`OneBudget(P)`): the window is
        // what its region is made for. The device's room is asked first, before the record is charged
        // (the room counts what the ledger backs, so a record charged first was counted twice): a region
        // past what the device can give is refused before anything is taken, the budget shrinking
        // (plan 3.5); a budget that cannot give is a shortfall the host resolves. Both are `BUSY`, with
        // nothing taken.
        self.pool.recover(|| crate::seats::device_can_give(device));
        let free = || crate::seats::device_can_give(device);
        let before = self.charged.get(seat).copied().unwrap_or(0);
        let whole = self.record_bytes(region_bytes);
        let record = whole.saturating_sub(before);
        if fresh
            && record > 0
            && let Some(can_give) = self.pool.past_device(record, free)
        {
            return Err(self.pool.refuse_map(record, can_give));
        }
        if fresh && !self.charge(seat, whole) {
            return Err(AppleRefusal::BudgetShort {
                asked: record,
                free: self.pool.budget().map_or(0, crate::seats::PoolBudget::free),
            });
        }
        self.pool.mark_live(seat);
        let encoded = self.encode_segment(device, arena, (seat, [grid_w, grid_h]), window);
        // a window that made no region keeps no record: a seat is charged while it holds its region
        if encoded.is_err() && fresh {
            self.release_to(seat, before)?;
        }
        encoded?;
        let width_bytes = self.engine.row_width() * 2;
        // **the region a seat's record was charged for, made before anything is written**: when the
        // device refuses it, the record goes back and the budget shrinks (plan 3.5)
        if fresh {
            match device.allocate_as(self.pool.holding(), region_bytes.max(16)) {
                Ok(mut region) => {
                    if let Some(held) = self.seats.get_mut(seat) {
                        // the windows before this one stay in front
                        let stand = held.rows * width_bytes;
                        if let Some(old) = &held.region {
                            region.as_bytes_mut()[..stand]
                                .copy_from_slice(&old.as_bytes()[..stand]);
                        }
                        held.region = Some(region);
                    }
                }
                Err(error) => {
                    self.release_to(seat, before)?;
                    return self
                        .pool
                        .backed(record, free, Err(AppleRefusal::from(error)));
                }
            }
        }
        let held = self.seats.get_mut(seat).ok_or(AppleRefusal::OutOfRange)?;
        let region = held.region.as_mut().ok_or(AppleRefusal::OutOfRange)?;
        let at = held.rows * width_bytes;
        region
            .as_bytes_mut()
            .get_mut(at..at + added * width_bytes)
            .ok_or(AppleRefusal::OutOfRange)?
            .copy_from_slice(
                self.engine
                    .rows()
                    .get(..added * width_bytes)
                    .ok_or(AppleRefusal::OutOfRange)?,
            );
        held.rows += added;
        held.windows.push(grid);
        Ok(added)
    }

    /// **`drop_cross`**: the seat's rows and windows released, and its region given back; under the
    /// pool's budget its record too (the host reaches a tower's seats through the text slot's words,
    /// which drop the region between requests and never retire the seat).
    pub(crate) fn drop_cross(&mut self, seat: usize) -> AppleResult<()> {
        self.pool.admit(seat)?;
        let held = self.seats.get_mut(seat).ok_or(AppleRefusal::OutOfRange)?;
        *held = VisionSeat::default();
        self.release_record(seat)
    }
}
