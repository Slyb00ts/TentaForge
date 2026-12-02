// =============================================================================
// File: post_norm_program.rs
// Description: The post-norm cross-encoder's program list (ADR-0043 amendment of 2026-12-01, the AMD levers of 2026-12-02): the two tensor-graph programs it borrows (Embedding, Add) and its own four (the f32 product in a narrow tile and a scalar-weight tile of the same sums, the GELU in its epilogue; the f32 flash attention; the LayerNorm a lane a row, the graph LayerNorm's bits), each program's workgroup, argument block and local memory, and the argument blocks of its own.
// Example: let args = LinearArguments::new(c, x, w, bias, None, rows, k, o)?; runner.push(args.kernel(), args.workgroups(), &args.kernarg())?;
// =============================================================================

//! **The product** ([`PostNormKernel::LinearNarrow`], [`PostNormKernel::LinearScalar`]): `C[t][o] =
//! ((Σₖ X[t][k] · W[o][k]) + bias[o]) + R[t][o]` (or the GELU in place of the residual), `X`
//! `[rows][K]`, `W` `[O][K]` as stored, `C` and `R` rows of `O` at a stride of their own; an output's
//! sum is `acc = +0`, then `acc = fma(X[t][k], W[o][k], acc)` for `k` ascending, then the bias, then
//! the residual or the GELU, each rounded once, in either tile. The tile is chosen by the product's
//! rows alone ([`LinearArguments::new`]); a permanent card test holds both to the same bits.
//!
//! **The attention** ([`PostNormKernel::Attention`]): one 64-wide head of one sequence a workgroup of
//! 32 queries, the keys and values of that sequence alone in tiles of 32 rows from its first row; its
//! definition is the kernel-forge module's (`kernels::post_norm`).

use super::graph_program::GraphKernel;
use super::{Emitter, EmitterError, NativeModule};

/// The product's argument block.
pub(crate) const POST_NORM_LINEAR_KERNARG_BYTES: u16 = 64;
/// The attention's argument block.
pub(crate) const POST_NORM_ATTENTION_KERNARG_BYTES: u16 = 64;
/// The LayerNorm's argument block.
pub(crate) const POST_NORM_LAYER_NORM_KERNARG_BYTES: u16 = 64;
/// The LayerNorm's rows a workgroup: one wave, a lane a row.
pub(crate) const POST_NORM_LAYER_NORM_ROWS: u64 = 32;
/// The LayerNorm's values a step of a row; its rows hold a multiple of four steps (one a bank).
pub(crate) const POST_NORM_LAYER_NORM_STEP: u64 = 32;
/// The `k` a product's workgroup stages at once: `K` is a multiple of twice it.
pub(crate) const POST_NORM_LINEAR_CHUNK: u64 = 16;
/// The attention's tile of keys and its workgroup's queries.
pub(crate) const POST_NORM_ATTENTION_TILE: u64 = 32;
/// The head width the attention takes.
pub(crate) const POST_NORM_ATTENTION_HEAD_WIDTH: u64 = 64;
/// Bytes of one attention block entry: the sequence's first row, its length, the block's first
/// query, a pad.
pub(crate) const POST_NORM_ATTENTION_BLOCK_BYTES: u64 = 16;

/// **A product tile**: tokens by outputs, eight by eight a lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LinearTile {
    pub tokens: u64,
    pub outputs: u64,
}

impl LinearTile {
    pub(crate) const NARROW: Self = Self {
        tokens: 64,
        outputs: 64,
    };
    /// The scalar-weight tile: 128 tokens by 64 outputs, its weights read as the products' scalar
    /// operand.
    pub(crate) const SCALAR: Self = Self {
        tokens: 128,
        outputs: 64,
    };

    const fn scalar(self) -> bool {
        self.tokens == Self::SCALAR.tokens && self.outputs == Self::SCALAR.outputs
    }

    const fn lanes(self) -> u64 {
        if self.scalar() {
            256
        } else {
            (self.tokens / 8) * (self.outputs / 8)
        }
    }

    /// Two staging buffers: sixteen padded rows of the tokens and of the outputs; for the scalar
    /// tile, its tokens' rows of 32 `k` and four values.
    const fn group_segment(self) -> u32 {
        if self.scalar() {
            (2 * self.tokens * (2 * POST_NORM_LINEAR_CHUNK + 4) * 4) as u32
        } else {
            (2 * POST_NORM_LINEAR_CHUNK * (self.tokens + 4 + self.outputs + 4) * 4) as u32
        }
    }

    /// The multiple `K` is of: two of its staged chunks.
    const fn k_multiple(self) -> u64 {
        if self.scalar() {
            4 * POST_NORM_LINEAR_CHUNK
        } else {
            2 * POST_NORM_LINEAR_CHUNK
        }
    }
}

/// **The post-norm encoder's programs.**
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum PostNormKernel {
    Embedding,
    Add,
    LayerNorm,
    LinearNarrow,
    LinearScalar,
    Attention,
}

impl PostNormKernel {
    pub(crate) const ALL: [Self; 6] = [
        Self::Embedding,
        Self::Add,
        Self::LayerNorm,
        Self::LinearNarrow,
        Self::LinearScalar,
        Self::Attention,
    ];

    /// The tensor-graph program it is, for the two the encoder borrows.
    const fn graph(self) -> Option<GraphKernel> {
        match self {
            Self::Embedding => Some(GraphKernel::Embedding),
            Self::Add => Some(GraphKernel::Add),
            Self::LinearNarrow | Self::LinearScalar | Self::Attention | Self::LayerNorm => None,
        }
    }

    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    pub(crate) const fn tile(self) -> Option<LinearTile> {
        match self {
            Self::LinearNarrow => Some(LinearTile::NARROW),
            Self::LinearScalar => Some(LinearTile::SCALAR),
            _ => None,
        }
    }

    pub(crate) const fn threads(self) -> u16 {
        match (self.graph(), self.tile()) {
            (Some(graph), _) => graph.threads(),
            (None, Some(tile)) => tile.lanes() as u16,
            (None, None) => match self {
                Self::LayerNorm => POST_NORM_LAYER_NORM_ROWS as u16,
                _ => POST_NORM_ATTENTION_TILE as u16,
            },
        }
    }

    pub(crate) const fn kernarg_bytes(self) -> u16 {
        match self {
            Self::LinearNarrow | Self::LinearScalar => POST_NORM_LINEAR_KERNARG_BYTES,
            Self::Attention => POST_NORM_ATTENTION_KERNARG_BYTES,
            Self::LayerNorm => POST_NORM_LAYER_NORM_KERNARG_BYTES,
            Self::Embedding | Self::Add => match self.graph() {
                Some(graph) => graph.kernarg_bytes(),
                None => 0,
            },
        }
    }

    pub(crate) const fn group_segment(self) -> u32 {
        match (self.graph(), self.tile()) {
            (Some(graph), _) => graph.group_segment(),
            (None, Some(tile)) => tile.group_segment(),
            (None, None) => 0,
        }
    }

    /// The canonical 24-byte source record its manifest hashes (the encoder's own four).
    pub(super) fn source_ir(self) -> [u8; 24] {
        let name: &[u8] = match self {
            Self::LinearNarrow => b"tf.postnorm.linn",
            Self::LinearScalar => b"tf.postnorm.lins",
            Self::Attention => b"tf.postnorm.attn",
            Self::LayerNorm => b"tf.postnorm.norm",
            Self::Embedding | Self::Add => b"tf.postnorm.grph",
        };
        let mut bytes = [0_u8; 24];
        bytes[..name.len()].copy_from_slice(name);
        bytes[16..18].copy_from_slice(&self.threads().to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes().to_le_bytes());
        bytes
    }

    /// Emits its code object.
    ///
    /// # Errors
    /// The emitter's own refusal; none is expected for a closed program.
    pub(crate) fn build(self, emitter: Emitter) -> Result<NativeModule, EmitterError> {
        match self {
            Self::LinearNarrow => emitter.emit_post_norm_linear_narrow(),
            Self::LinearScalar => emitter.emit_post_norm_linear_scalar(),
            Self::Attention => emitter.emit_post_norm_attention(),
            Self::LayerNorm => emitter.emit_post_norm_layer_norm(),
            Self::Embedding | Self::Add => match self.graph() {
                Some(graph) => graph.build(emitter),
                None => Err(EmitterError::ArtifactInvalid),
            },
        }
    }
}

/// A post-norm argument refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PostNormArgumentError(pub &'static str);

fn put_u64(block: &mut [u8], at: usize, value: u64) {
    block[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(block: &mut [u8], at: usize, value: u32) {
    block[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

/// Every byte offset a program forms is 32 bits from a 64-bit base.
fn below_offsets(elements: u64, what: &'static str) -> Result<(), PostNormArgumentError> {
    if elements.checked_mul(4).is_none_or(|bytes| bytes >= 1 << 32) {
        return Err(PostNormArgumentError(what));
    }
    Ok(())
}

/// **One product's arguments**: `c [rows][o] = x [rows][k] · w [o][k]ᵀ + bias`, then the residual
/// or the GELU where asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LinearArguments {
    c: u64,
    x: u64,
    w: u64,
    bias: u64,
    residual: u64,
    rows: u32,
    k: u32,
    o: u32,
    ldc: u32,
    gelu: bool,
    tile: LinearTile,
}

impl LinearArguments {
    /// The rows past which the scalar-weight tile is taken (the narrow tile at or below): where
    /// the two cross on one R9700, a function of the product's rows alone.
    pub(crate) const SCALAR_FROM: u64 = 256;

    /// The product, its tile chosen by its rows (the narrow tile where `K` does not take the
    /// scalar-weight tile's two chunks).
    ///
    /// # Errors
    /// No row, `K` not a multiple of 32, `O` not a power-of-two multiple of the tile's outputs, or an
    /// extent past 32-bit offsets.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        c: u64,
        x: u64,
        w: u64,
        bias: u64,
        residual: Option<u64>,
        rows: u64,
        k: u64,
        o: u64,
    ) -> Result<Self, PostNormArgumentError> {
        let scalar = LinearTile::SCALAR;
        let tile = if rows > Self::SCALAR_FROM
            && k.is_multiple_of(scalar.k_multiple())
            && o.is_multiple_of(scalar.outputs)
        {
            scalar
        } else {
            LinearTile::NARROW
        };
        Self::with_tile(c, x, w, bias, residual, rows, k, o, tile)
    }

    /// The product in `tile`, whatever its grid (the checks' road to both tiles).
    ///
    /// # Errors
    /// As [`Self::new`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_tile(
        c: u64,
        x: u64,
        w: u64,
        bias: u64,
        residual: Option<u64>,
        rows: u64,
        k: u64,
        o: u64,
        tile: LinearTile,
    ) -> Result<Self, PostNormArgumentError> {
        if rows == 0 || k == 0 || !k.is_multiple_of(tile.k_multiple()) {
            return Err(PostNormArgumentError(
                "a post-norm product of no row or a K not a multiple of its tile's two chunks",
            ));
        }
        if !o.is_multiple_of(tile.outputs) || !(o / tile.outputs).is_power_of_two() {
            return Err(PostNormArgumentError(
                "a post-norm product's outputs are not a power-of-two count of tiles",
            ));
        }
        below_offsets(rows * k, "a post-norm product's input past 32-bit offsets")?;
        below_offsets(o * k, "a post-norm product's weight past 32-bit offsets")?;
        below_offsets(rows * o, "a post-norm product's result past 32-bit offsets")?;
        let size = |value: u64| u32::try_from(value).map_err(|_| PostNormArgumentError("a size"));
        Ok(Self {
            c,
            x,
            w,
            bias,
            residual: residual.unwrap_or(0),
            rows: size(rows)?,
            k: size(k)?,
            o: size(o)?,
            ldc: size(o)?,
            gelu: false,
            tile,
        })
    }

    /// The result's (and the residual's) rows `ldc` values apart, `O` by default.
    ///
    /// # Errors
    /// A stride below the outputs or past 32-bit offsets.
    pub(crate) fn with_stride(mut self, ldc: u64) -> Result<Self, PostNormArgumentError> {
        if ldc < u64::from(self.o) {
            return Err(PostNormArgumentError(
                "a post-norm product's row stride below its row",
            ));
        }
        below_offsets(
            u64::from(self.rows) * ldc,
            "a post-norm product's result past 32-bit offsets",
        )?;
        self.ldc = u32::try_from(ldc).map_err(|_| PostNormArgumentError("a stride"))?;
        Ok(self)
    }

    /// The GELU after the bias (the graph chain's sequence, Erf-13), in place of a residual.
    ///
    /// # Errors
    /// A product that adds a residual.
    pub(crate) fn with_gelu(mut self) -> Result<Self, PostNormArgumentError> {
        if self.residual != 0 {
            return Err(PostNormArgumentError(
                "a post-norm product takes a residual or the GELU, not both",
            ));
        }
        self.gelu = true;
        Ok(self)
    }

    /// The program its tile runs on.
    pub(crate) const fn kernel(&self) -> PostNormKernel {
        if self.tile.scalar() {
            PostNormKernel::LinearScalar
        } else {
            PostNormKernel::LinearNarrow
        }
    }

    pub(crate) fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; usize::from(POST_NORM_LINEAR_KERNARG_BYTES)];
        put_u64(&mut block, 0x00, self.c);
        put_u64(&mut block, 0x08, self.x);
        put_u64(&mut block, 0x10, self.w);
        put_u64(&mut block, 0x18, self.bias);
        put_u64(&mut block, 0x20, self.residual);
        put_u32(&mut block, 0x28, self.rows);
        put_u32(&mut block, 0x2c, self.k);
        put_u32(&mut block, 0x30, self.o);
        let tiles = u64::from(self.o) / self.tile.outputs;
        put_u32(&mut block, 0x34, tiles.trailing_zeros());
        put_u32(&mut block, 0x38, self.ldc);
        put_u32(&mut block, 0x3c, u32::from(self.gelu));
        block
    }

    pub(crate) fn workgroups(&self) -> u32 {
        let tiles = u64::from(self.rows).div_ceil(self.tile.tokens)
            * (u64::from(self.o) / self.tile.outputs);
        u32::try_from(tiles).unwrap_or(u32::MAX)
    }
}

/// **One LayerNorm's arguments**: `dst [rows][n] = LayerNorm(x [rows][n]) · scale + bias`, the
/// graph LayerNorm's values (`layernormalization-17-s17-v1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LayerNormArguments {
    dst: u64,
    x: u64,
    scale: u64,
    bias: u64,
    rows: u32,
    n: u32,
    epsilon_bits: u32,
}

impl LayerNormArguments {
    /// # Errors
    /// No row, a row not a multiple of 128 values, or an extent past 32-bit offsets.
    pub(crate) fn new(
        dst: u64,
        x: u64,
        scale: u64,
        bias: u64,
        rows: u64,
        n: u64,
        epsilon_bits: u32,
    ) -> Result<Self, PostNormArgumentError> {
        if rows == 0 || n == 0 || !n.is_multiple_of(4 * POST_NORM_LAYER_NORM_STEP) {
            return Err(PostNormArgumentError(
                "a post-norm LayerNorm of no row or of a row not a multiple of 128",
            ));
        }
        below_offsets(rows * n, "a post-norm LayerNorm past 32-bit offsets")?;
        let size = |value: u64| u32::try_from(value).map_err(|_| PostNormArgumentError("a size"));
        Ok(Self {
            dst,
            x,
            scale,
            bias,
            rows: size(rows)?,
            n: size(n)?,
            epsilon_bits,
        })
    }

    pub(crate) fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; usize::from(POST_NORM_LAYER_NORM_KERNARG_BYTES)];
        put_u64(&mut block, 0x00, self.dst);
        put_u64(&mut block, 0x08, self.x);
        put_u64(&mut block, 0x10, self.scale);
        put_u64(&mut block, 0x18, self.bias);
        put_u32(&mut block, 0x20, self.rows);
        put_u32(&mut block, 0x24, self.n);
        #[allow(clippy::cast_precision_loss)]
        put_u32(&mut block, 0x28, (self.n as f32).to_bits());
        put_u32(&mut block, 0x2c, self.epsilon_bits);
        block
    }

    pub(crate) fn workgroups(&self) -> u32 {
        self.rows.div_ceil(POST_NORM_LAYER_NORM_ROWS as u32)
    }
}

/// **One attention's arguments**: every block of the table, every head.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AttentionArguments {
    out: u64,
    q: u64,
    k: u64,
    v: u64,
    blocks: u64,
    block_count: u32,
    stride: u32,
    out_stride: u32,
    scale_log2e: f32,
    heads: u32,
}

impl AttentionArguments {
    /// `q`, `k` and `v` point at their first row's head zero, rows `stride` values apart; `out` rows
    /// `out_stride` apart; `blocks` holds `block_count` entries of [`POST_NORM_ATTENTION_BLOCK_BYTES`].
    ///
    /// # Errors
    /// No block, a head count that is not a power of two, a stride short of the heads, or rows past
    /// 32-bit offsets.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        out: u64,
        q: u64,
        k: u64,
        v: u64,
        blocks: u64,
        block_count: u64,
        rows: u64,
        stride: u64,
        out_stride: u64,
        heads: u64,
        scale: f32,
    ) -> Result<Self, PostNormArgumentError> {
        let width = heads * POST_NORM_ATTENTION_HEAD_WIDTH;
        if block_count == 0 || !heads.is_power_of_two() || stride < width || out_stride < width {
            return Err(PostNormArgumentError(
                "a post-norm attention of no block, a heads count not a power of two or a short row",
            ));
        }
        // the last tile reads up to a tile of rows past the last sequence
        below_offsets(
            (rows + POST_NORM_ATTENTION_TILE) * stride,
            "a post-norm attention's rows past 32-bit offsets",
        )?;
        below_offsets(
            rows * out_stride,
            "a post-norm attention's result past 32-bit offsets",
        )?;
        let size = |value: u64| u32::try_from(value).map_err(|_| PostNormArgumentError("a size"));
        Ok(Self {
            out,
            q,
            k,
            v,
            blocks,
            block_count: size(block_count)?,
            stride: size(stride)?,
            out_stride: size(out_stride)?,
            scale_log2e: scale * std::f32::consts::LOG2_E,
            heads: size(heads)?,
        })
    }

    pub(crate) fn kernarg(&self) -> Vec<u8> {
        let mut block = vec![0_u8; usize::from(POST_NORM_ATTENTION_KERNARG_BYTES)];
        put_u64(&mut block, 0x00, self.out);
        put_u64(&mut block, 0x08, self.q);
        put_u64(&mut block, 0x10, self.k);
        put_u64(&mut block, 0x18, self.v);
        put_u64(&mut block, 0x20, self.blocks);
        put_u32(&mut block, 0x28, self.stride);
        put_u32(&mut block, 0x2c, self.out_stride);
        put_u32(&mut block, 0x30, self.scale_log2e.to_bits());
        put_u32(&mut block, 0x34, self.heads.trailing_zeros());
        block
    }

    pub(crate) fn workgroups(&self) -> u32 {
        self.block_count.saturating_mul(self.heads)
    }
}

/// **The attention's block table** of sequences `(first row, length)`: one entry of four words a
/// block of 32 queries, `(first row, length, first query, 0)`, in sequence order.
pub(crate) fn attention_blocks(sequences: &[(u64, u64)]) -> Vec<u8> {
    let mut table = Vec::new();
    for &(first, length) in sequences {
        let mut query = 0;
        while query < length {
            for word in [first, length, query, 0] {
                table.extend_from_slice(&(word as u32).to_le_bytes());
            }
            query += POST_NORM_ATTENTION_TILE;
        }
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The tile is a function of the rows alone**, and a shape either program cannot take is
    /// refused before anything runs.
    #[test]
    fn the_tile_follows_the_rows_and_a_foreign_shape_is_refused() {
        let scalar = LinearArguments::new(1, 2, 3, 4, None, 8496, 1024, 1024).expect("scalar");
        assert_eq!(scalar.kernel(), PostNormKernel::LinearScalar);
        assert_eq!(scalar.workgroups(), 67 * 16);
        let narrow = LinearArguments::new(1, 2, 3, 4, None, 256, 1024, 1024).expect("narrow");
        assert_eq!(narrow.kernel(), PostNormKernel::LinearNarrow);
        assert_eq!(narrow.workgroups(), 4 * 16);
        let up = LinearArguments::new(1, 2, 3, 4, None, 257, 1024, 4096).expect("up");
        assert_eq!(up.kernel(), PostNormKernel::LinearScalar);
        assert_eq!(up.workgroups(), 3 * 64);
        // a K the scalar tile's two chunks do not divide stays narrow
        let odd = LinearArguments::new(1, 2, 3, 4, None, 8496, 96, 1024).expect("odd");
        assert_eq!(odd.kernel(), PostNormKernel::LinearNarrow);
        assert!(LinearArguments::new(1, 2, 3, 4, None, 0, 1024, 1024).is_err());
        assert!(LinearArguments::new(1, 2, 3, 4, None, 10, 1040, 1024).is_err());
        assert!(LinearArguments::new(1, 2, 3, 4, None, 10, 1024, 1000).is_err());
        assert!(LinearArguments::new(1, 2, 3, 4, None, 10, 1024, 3 * 64).is_err());
        let block = scalar.kernarg();
        assert_eq!(block.len(), 64);
        assert_eq!(
            u32::from_le_bytes(block[0x34..0x38].try_into().expect("4")),
            4
        );
        assert_eq!(
            u64::from_le_bytes(block[0x20..0x28].try_into().expect("8")),
            0
        );
        let gelu = scalar.with_gelu().expect("the GELU").kernarg();
        assert_eq!(
            u32::from_le_bytes(gelu[0x3c..0x40].try_into().expect("4")),
            1
        );
        let residual =
            LinearArguments::new(1, 2, 3, 4, Some(5), 8496, 1024, 1024).expect("residual");
        assert!(residual.with_gelu().is_err());
    }

    /// **A block a 32 queries of a sequence**, the sequence's own first row and length in each.
    #[test]
    fn the_block_table_cuts_each_sequence_alone() {
        let table = attention_blocks(&[(0, 33), (33, 32), (65, 1)]);
        let words: Vec<u32> = table
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(
            words,
            [0, 33, 0, 0, 0, 33, 32, 0, 33, 32, 0, 0, 65, 1, 0, 0]
        );
        let args =
            AttentionArguments::new(1, 2, 3, 4, 5, 4, 66, 3072, 1024, 16, 0.125).expect("args");
        assert_eq!(args.workgroups(), 64);
        assert!(AttentionArguments::new(1, 2, 3, 4, 5, 4, 66, 3072, 1024, 12, 0.125).is_err());
        assert!(AttentionArguments::new(1, 2, 3, 4, 5, 0, 66, 3072, 1024, 16, 0.125).is_err());
    }

    #[test]
    fn every_program_states_its_block_and_workgroup() {
        for kernel in PostNormKernel::ALL {
            assert!(
                kernel.kernarg_bytes() > 0 && kernel.kernarg_bytes() <= 192,
                "{kernel:?}"
            );
            assert!(kernel.threads() > 0);
            assert_eq!(PostNormKernel::ALL[kernel.index()], kernel);
        }
        assert_eq!(PostNormKernel::LinearScalar.threads(), 256);
        assert_eq!(PostNormKernel::LinearNarrow.threads(), 64);
        assert_eq!(PostNormKernel::LinearScalar.group_segment(), 36_864);
        assert_eq!(PostNormKernel::LinearNarrow.group_segment(), 17_408);
    }
}
