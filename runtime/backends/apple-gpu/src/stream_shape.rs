// =============================================================================
// File: stream_shape.rs
// Description: The geometry of the Metal Stream program's own kernels (`stream.metal`, TF-P02-140 phase 3, slice 3): a
//              pass's gated residual read, its routed block and an expert stack's planes, each held to what its kernels
//              compute before a dispatch is made, with the parameter words the kernels read.
// Example: let routed = RoutedShape::new(rows, 2048, 256, 8, 512)?; let planes = ExpertPlanes::of(&layer, gate, up, down)?;
// =============================================================================

//! Host code, compiled on every platform so its refusals are tested everywhere; the dispatches that read these shapes
//! are `stream_kernels`' (Metal only). Every figure here is a function of the pass's rows and the model's shape alone:
//! no kernel's tile, split or order is chosen by the row count.

use crate::error::MetalError;
use crate::shape::BlockFormat;
use tenta_schedule::mixed::RoutedLayer;
use tenta_schedule::plane::Plane;
use tenta_schedule::routed::max_work_items;

/// Threads of a stream norm's threadgroup (`STREAM_NORM_THREADS`): its sum of squares is that many partials.
pub(crate) const STREAM_NORM_THREADS: usize = 256;
/// Threads of the route's and the order's threadgroup (`ROUTE_THREADS`).
pub(crate) const ROUTE_THREADS: usize = 256;
/// The most routed experts a layer has (`ROUTE_MOST_EXPERTS`: the route's threadgroup arrays).
pub(crate) const ROUTE_MOST_EXPERTS: usize = 512;
/// The most experts a row chooses (`ROUTE_MOST_TOP_K`).
pub(crate) const ROUTE_MOST_TOP_K: usize = 16;
/// **The slots a threadgroup of the slot order places** (`ORDER_BLOCK` of `stream_route_order`): a batched decode step of
/// up to 128 rows of eight experts is one block, one launch; a prompt chunk's slots spread over a threadgroup a block.
pub(crate) const ORDER_BLOCK: usize = 1024;
/// The sorted positions one work item holds at most (`EXPERT_TOKENS`), the token tile the order cuts by.
pub(crate) const EXPERT_TOKENS: usize = 8;
/// Output rows of a block-format expert product's threadgroup, a SIMD group each (`EXPERT_SIMD_GROUPS`).
pub(crate) const EXPERT_SIMD_GROUPS: usize = 4;
/// **The SIMD groups an MLX affine expert product's sums meet over** (`EXPERT_AFFINE_SPLIT`, the lone decode row's
/// `LONE_AFFINE_SPLIT`): a threadgroup runs `min(split, steps)` of them, a lane a weight row of a 32-row group.
pub(crate) const EXPERT_AFFINE_SPLIT: usize = 8;
/// The rows of an MLX affine expert plane's group (its interleave, `shift` 5): a threadgroup answers one.
pub(crate) const EXPERT_AFFINE_ROWS: usize = 32;
/// **A prompt chunk's MLX affine expert products on the matrix units** (`nax_expert_*_affine_prompt_*`, `NAXE_BM`): a
/// tile holds at most this many sorted positions of one expert, and answers this many output rows of the down product
/// (32 gate rows and their 32 up rows of the gate and up product); its threads ([`PROMPT_EXPERT_THREADS`]).
pub(crate) const PROMPT_EXPERT_TILE: usize = 64;
pub(crate) const PROMPT_EXPERT_THREADS: usize = 128;

/// **A prompt chunk's expert tile**: the most sorted positions a tile holds (its height), the layout of its grid
/// (`across` 0 MLX's (columns, tiles), else oMLX's tile-on-x of `across` tiles a row) and its threads (two SIMD groups a
/// 32 positions of the matrix units' tiles, `naxe_product`; four of the exact road's 64).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExpertTile {
    pub(crate) height: usize,
    /// The 16-position fragments a SIMD group holds (`RF`).
    pub(crate) fragments: usize,
    /// The column SIMD groups (`WN`): one holds a fragment's 64 staged rows, two 32 each.
    pub(crate) column_groups: usize,
    pub(crate) across: usize,
    pub(crate) threads: usize,
}

impl ExpertTile {
    /// The exact road's tile (`simd_expert_*_affine_prompt`, `NAXE_BM`).
    pub(crate) const EXACT: Self = Self {
        height: PROMPT_EXPERT_TILE,
        fragments: 1,
        column_groups: 1,
        across: 0,
        threads: PROMPT_EXPERT_THREADS,
    };
    /// **The matrix-unit road's tile** (`NAXE_TILE_BM`, `_RF`, `_WN` and `_GX`, which the source takes from here): 64
    /// sorted positions by four SIMD groups of 16 positions over each 64 staged rows, laid out tile-on-x as oMLX's
    /// `m5_gather_qmm_nax.py` lays MLX's `gather_qmm` tiles (`GX` 32: the column tiles of 32 runs side by side, so the
    /// runs sharing an expert's planes are in flight together). MLX's 2 x 2 SIMD groups of 32 by 32 and oMLX's heights
    /// of 96 and 128 ran slower here, chosen by `prompt_expert_tile_heights_speed` at 2,048 and 8,192 rows (series item
    /// (d), 2026-12-13). Every tile answers the same words
    /// (`the_prompt_expert_tiles_answer_one_word_at_every_height`).
    pub(crate) const MATRIX: Self = Self::matrix(64, 1, 1, 32);

    /// The matrix-unit tile of `height` positions, `fragments` 16-position fragments by `column_groups` column SIMD
    /// groups a SIMD group, in the layout `across`.
    pub(crate) const fn matrix(
        height: usize,
        fragments: usize,
        column_groups: usize,
        across: usize,
    ) -> Self {
        Self {
            height,
            fragments,
            column_groups,
            across,
            threads: 2 * height * column_groups / fragments,
        }
    }

    /// **The grid of a product of `column_tiles` column tiles over `shape`'s pass**: at most the slots' runs of the
    /// tile's height and one more an expert that holds any ([`RoutedShape::prompt_expert_tiles`]), laid out as
    /// `across` says; threadgroups past the pass's own runs leave at once.
    pub(crate) const fn grid(self, shape: RoutedShape, column_tiles: usize) -> [usize; 3] {
        let tiles = shape.prompt_expert_tiles(self.height);
        if self.across == 0 {
            [column_tiles, tiles, 1]
        } else {
            [self.across, tiles.div_ceil(self.across) * column_tiles, 1]
        }
    }
}
/// **A prompt chunk's router logits tile** (`ROUTE_TILE` of `stream_route_logits_prompt_f32`): rows by logits, and its
/// threads.
pub(crate) const ROUTE_TILE: usize = 32;
pub(crate) const ROUTE_TILE_THREADS: usize = 128;
/// **The bf16 road's router tile on the matrix units** (`NAXR_BM` and `NAXR_BN` of `nax_route_logits_bf16`): rows by
/// experts, and the columns a stage.
pub(crate) const ROUTER_NAX_TILE: usize = 64;

/// Whether the bf16 road's router tiles take `experts` over `hidden` columns: whole tiles of each.
pub(crate) const fn router_tiles_serve(experts: usize, hidden: usize) -> bool {
    experts > 0
        && experts.is_multiple_of(ROUTER_NAX_TILE)
        && hidden > 0
        && hidden.is_multiple_of(ROUTER_NAX_TILE)
}

/// Threads of an element-wise threadgroup.
pub(crate) const STREAM_ELEMENT_THREADS: usize = 256;

fn refused(kernel: &'static str, reason: String) -> MetalError {
    MetalError::InvalidShape { kernel, reason }
}

fn narrow(kernel: &'static str, value: usize, what: &str) -> Result<u32, MetalError> {
    u32::try_from(value).map_err(|_| refused(kernel, format!("{what} of {value} past 32 bits")))
}

/// `f32` values of `count`, in bytes, refused past this host's addresses.
fn values(kernel: &'static str, figures: &[usize]) -> Result<usize, MetalError> {
    figures
        .iter()
        .try_fold(4_usize, |bytes, figure| bytes.checked_mul(*figure))
        .ok_or_else(|| refused(kernel, format!("{figures:?} values overflow")))
}

/// A parameter block of 32-bit words, in the device's byte order.
pub(crate) fn words(fields: &[u32]) -> Vec<u8> {
    fields
        .iter()
        .flat_map(|field| field.to_le_bytes())
        .collect()
}

/// **A pass's gated residual read** (ADR-0068 §2): `rows` rows of a stream of `branches` copies of `hidden`, a low rank
/// of `rank`, `injects` write scalars (the branches for a layer's read, zero for the final mixer), the `[down | inject]`
/// product's row stride and the `up` product's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StreamReadShape {
    rows: u32,
    hidden: u32,
    branches: u32,
    rank: u32,
    injects: u32,
    di_stride: u32,
    up_stride: u32,
    epsilon: f32,
}

impl StreamReadShape {
    const KERNEL: &'static str = "stream_norm_f32";

    /// The read of `rows` rows, its products' outputs packed (`rank + injects` and `branches · hidden` a row).
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] for an empty figure, an inject count that is neither zero nor the branches, a
    /// negative or non-finite epsilon, or a stream past 32 bits.
    pub(crate) fn new(
        rows: usize,
        hidden: usize,
        branches: usize,
        rank: usize,
        injects: usize,
        epsilon: f32,
    ) -> Result<Self, MetalError> {
        let k = Self::KERNEL;
        if rows == 0 || hidden == 0 || branches == 0 || rank == 0 {
            return Err(refused(
                k,
                format!("{rows} rows, hidden {hidden}, {branches} branches, rank {rank} is empty"),
            ));
        }
        if injects != 0 && injects != branches {
            return Err(refused(
                k,
                format!("{injects} write scalars for {branches} branches"),
            ));
        }
        if !epsilon.is_finite() || epsilon < 0.0 {
            return Err(refused(k, format!("epsilon {epsilon}")));
        }
        values(k, &[rows, branches, hidden])?;
        let width = narrow(k, branches * hidden, "a stream row")?;
        Ok(Self {
            rows: narrow(k, rows, "rows")?,
            hidden: narrow(k, hidden, "hidden")?,
            branches: narrow(k, branches, "branches")?,
            rank: narrow(k, rank, "rank")?,
            injects: narrow(k, injects, "injects")?,
            di_stride: narrow(k, rank + injects, "the mix row")?,
            up_stride: width,
            epsilon,
        })
    }

    /// The same read over products whose output rows are `di_stride` and `up_stride` values apart (a plane's rows
    /// padded to its product's tile).
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] for a stride shorter than the row it holds.
    #[cfg(test)]
    pub(crate) fn with_strides(
        self,
        di_stride: usize,
        up_stride: usize,
    ) -> Result<Self, MetalError> {
        let k = Self::KERNEL;
        let (di, up) = (
            narrow(k, di_stride, "a mix stride")?,
            narrow(k, up_stride, "an up stride")?,
        );
        if di < self.rank + self.injects || up < self.branches * self.hidden {
            return Err(refused(
                k,
                format!(
                    "strides {di} and {up} under the rows of {} and {}",
                    self.rank + self.injects,
                    self.branches * self.hidden
                ),
            ));
        }
        values(k, &[self.rows as usize, di_stride])?;
        values(k, &[self.rows as usize, up_stride])?;
        Ok(Self {
            di_stride: di,
            up_stride: up,
            ..self
        })
    }

    pub(crate) const fn rows(self) -> usize {
        self.rows as usize
    }

    pub(crate) const fn hidden(self) -> usize {
        self.hidden as usize
    }

    pub(crate) const fn branches(self) -> usize {
        self.branches as usize
    }

    pub(crate) const fn rank(self) -> usize {
        self.rank as usize
    }

    pub(crate) const fn injects(self) -> usize {
        self.injects as usize
    }

    pub(crate) const fn epsilon(self) -> f32 {
        self.epsilon
    }

    /// Bytes of the pass's stream (and of its normed copy).
    pub(crate) const fn stream_bytes(self) -> usize {
        self.rows() * self.branches() * self.hidden() * 4
    }

    /// Bytes of the stream's gain (`branches · hidden` values).
    pub(crate) const fn gain_bytes(self) -> usize {
        self.branches() * self.hidden() * 4
    }

    /// Bytes of the block input (and of the block's output the write reads): `hidden` values a row.
    pub(crate) const fn hidden_bytes(self) -> usize {
        self.rows() * self.hidden() * 4
    }

    /// Bytes of the `[down | inject]` product's output at its stride.
    pub(crate) const fn di_bytes(self) -> usize {
        self.rows() * self.di_stride as usize * 4
    }

    /// Bytes of the low-rank activations (`rank` a row, packed: the `up` product's input).
    pub(crate) const fn low_bytes(self) -> usize {
        self.rows() * self.rank() * 4
    }

    /// Bytes of the write scalars (`injects` a row; one word where the read makes none, a binding's floor).
    pub(crate) const fn scalar_bytes(self) -> usize {
        let bytes = self.rows() * self.injects() * 4;
        if bytes == 0 { 4 } else { bytes }
    }

    /// Bytes of the write scalars the write reads (`branches` a row: a layer read's).
    pub(crate) const fn write_scalar_bytes(self) -> usize {
        self.rows() * self.branches() * 4
    }

    /// Bytes of the `up` product's output at its stride.
    pub(crate) const fn up_bytes(self) -> usize {
        self.rows() * self.up_stride as usize * 4
    }

    /// `StreamNormParams`: hidden, branches, epsilon, the write scalars a row (the branches).
    pub(crate) fn norm_words(self) -> Vec<u8> {
        words(&[
            self.hidden,
            self.branches,
            self.epsilon.to_bits(),
            self.branches,
        ])
    }

    /// `MixScalarsParams`.
    pub(crate) fn mix_scalars_words(self) -> Vec<u8> {
        words(&[
            self.rows,
            self.rank,
            self.injects,
            self.di_stride,
            (self.branches as f32).to_bits(),
        ])
    }

    /// `MixReadParams`.
    pub(crate) fn mix_read_words(self) -> Vec<u8> {
        words(&[self.rows, self.hidden, self.branches, self.up_stride])
    }

    /// Threadgroups of a norm: a branch of a row each.
    pub(crate) const fn norm_groups(self) -> [usize; 3] {
        [self.branches(), self.rows(), 1]
    }
}

/// **A pass's routed block** (ADR-0068 amendment of 2026-12-08, decision 3): `rows` rows of `hidden`, `experts` routed
/// experts of `width`, `top_k` a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RoutedShape {
    rows: u32,
    hidden: u32,
    experts: u32,
    top_k: u32,
    width: u32,
    /// The router is the release's `bf16` as stored, two values a word ([`tenta_schedule::mixed::RoutedLayer::router_bf16`]),
    /// read widened exactly; `f32` otherwise.
    router_bf16: bool,
}

impl RoutedShape {
    const KERNEL: &'static str = "stream_route_f32";

    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] for an empty figure, more experts than [`ROUTE_MOST_EXPERTS`], a `top_k` of zero,
    /// past [`ROUTE_MOST_TOP_K`] or past the experts, or a pass's slots or outputs past 32 bits.
    pub(crate) fn new(
        rows: usize,
        hidden: usize,
        experts: usize,
        top_k: usize,
        width: usize,
    ) -> Result<Self, MetalError> {
        let k = Self::KERNEL;
        if rows == 0 || hidden == 0 || width == 0 {
            return Err(refused(
                k,
                format!("{rows} rows, hidden {hidden}, width {width} is empty"),
            ));
        }
        if experts == 0 || experts > ROUTE_MOST_EXPERTS {
            return Err(refused(
                k,
                format!("{experts} experts, not 1 to {ROUTE_MOST_EXPERTS}"),
            ));
        }
        if top_k == 0 || top_k > ROUTE_MOST_TOP_K || top_k > experts {
            return Err(refused(
                k,
                format!("{top_k} experts a row of {experts}, the most {ROUTE_MOST_TOP_K}"),
            ));
        }
        let slots = rows
            .checked_mul(top_k)
            .ok_or_else(|| refused(k, "the slots overflow".to_owned()))?;
        narrow(k, slots, "slots")?;
        narrow(k, slots * hidden.max(width), "the expert outputs")?;
        values(k, &[slots, hidden.max(width)])?;
        Ok(Self {
            rows: narrow(k, rows, "rows")?,
            hidden: narrow(k, hidden, "hidden")?,
            experts: narrow(k, experts, "experts")?,
            top_k: narrow(k, top_k, "top k")?,
            width: narrow(k, width, "width")?,
            router_bf16: false,
        })
    }

    /// The same block, its router `bf16` as the release stores it where `bf16` (else `f32`).
    #[must_use]
    pub(crate) const fn with_router_bf16(self, bf16: bool) -> Self {
        Self {
            router_bf16: bf16,
            ..self
        }
    }

    /// Whether the router is read as `bf16` ([`Self::with_router_bf16`]).
    pub(crate) const fn router_bf16(self) -> bool {
        self.router_bf16
    }

    pub(crate) const fn rows(self) -> usize {
        self.rows as usize
    }

    pub(crate) const fn hidden(self) -> usize {
        self.hidden as usize
    }

    pub(crate) const fn experts(self) -> usize {
        self.experts as usize
    }

    pub(crate) const fn top_k(self) -> usize {
        self.top_k as usize
    }

    pub(crate) const fn width(self) -> usize {
        self.width as usize
    }

    /// The pass's slots, `rows · top_k`.
    pub(crate) const fn slots(self) -> usize {
        self.rows() * self.top_k()
    }

    /// **The most work items the order writes** (`tenta_schedule::routed::max_work_items` at [`EXPERT_TOKENS`]): an
    /// expert product's grid, those past the list's own count leaving at once.
    pub(crate) const fn work_items(self) -> usize {
        max_work_items(self.slots(), self.experts(), EXPERT_TOKENS)
    }

    /// Bytes of the block's input and output (`hidden` a row).
    pub(crate) const fn hidden_bytes(self) -> usize {
        self.rows() * self.hidden() * 4
    }

    /// Bytes of the router's logits (`experts + 1` a row: the shared expert's gate logit after the experts').
    pub(crate) const fn logits_bytes(self) -> usize {
        self.rows() * (self.experts() + 1) * 4
    }

    /// Threadgroups of the router's logits: eight experts (a SIMD group each) of a row.
    pub(crate) const fn route_logit_groups(self) -> [usize; 3] {
        [
            (self.experts() + 1).div_ceil(ROUTE_THREADS / 32),
            self.rows(),
            1,
        ]
    }

    /// Threadgroups of a prompt chunk's router logits ([`ROUTE_TILE`] logits by [`ROUTE_TILE`] rows).
    pub(crate) const fn route_logit_tiles(self) -> [usize; 3] {
        [
            (self.experts() + 1).div_ceil(ROUTE_TILE),
            self.rows().div_ceil(ROUTE_TILE),
            1,
        ]
    }

    /// Bytes of the router (`experts · hidden` values, two bytes a value where [`Self::router_bf16`], else four).
    pub(crate) const fn router_bytes(self) -> usize {
        self.experts() * self.hidden() * if self.router_bf16 { 2 } else { 4 }
    }

    /// Bytes of a slot-wide word list (ids, weights, the order and each slot's position).
    pub(crate) const fn slot_bytes(self) -> usize {
        self.slots() * 4
    }

    /// Bytes of the shared expert's gates (one a row).
    pub(crate) const fn gate_bytes(self) -> usize {
        self.rows() * 4
    }

    /// Bytes of the offsets (`experts + 1` words).
    pub(crate) const fn offset_bytes(self) -> usize {
        (self.experts() + 1) * 4
    }

    /// **The blocks of [`ORDER_BLOCK`] slots the order places**, a threadgroup each: a pass of more than one counts each
    /// block's experts first (`stream_route_order_count`).
    pub(crate) const fn order_blocks(self) -> usize {
        self.slots().div_ceil(ORDER_BLOCK)
    }

    /// Bytes of the blocks' expert counts (`experts` words a block; one word where the pass is one block, unread).
    pub(crate) const fn order_count_bytes(self) -> usize {
        if self.order_blocks() > 1 {
            self.order_blocks() * self.experts() * 4
        } else {
            4
        }
    }

    /// Bytes of the work list (three words an item).
    pub(crate) const fn work_bytes(self) -> usize {
        self.work_items() * 3 * 4
    }

    /// Bytes of the activated rows (`width` a sorted position).
    pub(crate) const fn activated_bytes(self) -> usize {
        self.slots() * self.width() * 4
    }

    /// Bytes of the experts' outputs (`hidden` a sorted position).
    pub(crate) const fn output_bytes(self) -> usize {
        self.slots() * self.hidden() * 4
    }

    /// `RouteParams`.
    pub(crate) fn route_words(self) -> Vec<u8> {
        words(&[self.hidden, self.experts, self.top_k])
    }

    /// `OrderParams`.
    pub(crate) fn order_words(self) -> Vec<u8> {
        words(&[self.rows * self.top_k, self.experts, EXPERT_TOKENS as u32])
    }

    /// `CombineParams`.
    pub(crate) fn combine_words(self) -> Vec<u8> {
        words(&[self.rows, self.hidden, self.top_k])
    }

    /// Threadgroups of an expert product of `rows` output rows over `stack`: a block format's four rows a threadgroup,
    /// an MLX affine plane's 32-row group.
    pub(crate) fn expert_groups(self, stack: ExpertStack, rows: usize) -> [usize; 3] {
        let per_group = if stack.is_affine() {
            EXPERT_AFFINE_ROWS
        } else {
            EXPERT_SIMD_GROUPS
        };
        [self.work_items(), rows.div_ceil(per_group), 1]
    }

    /// **The most tiles of a prompt chunk's expert product** (`nax_expert_*_affine_prompt_*`): each expert's sorted
    /// positions cut in runs of `height`, so at most the slots' runs and one more an expert that holds any; those past
    /// the pass's own runs leave at once. A function of the pass's rows, the shape and the height alone.
    pub(crate) const fn prompt_expert_tiles(self, height: usize) -> usize {
        let slots = self.slots();
        let held = if self.experts() < slots {
            self.experts()
        } else {
            slots
        };
        slots.div_ceil(height) + held
    }
}

/// **The block encodings an expert product reads**, as `stream.metal`'s `EXPERT_FORMAT_*` and its pipelines' order: the
/// kinds the program's recipes lay an expert stack in. An MLX affine stack has its own products, one a width and group
/// (`stream_expert_*_affine_b<bits>_g<group>`, [`affine_expert_index`]).
pub(crate) const EXPERT_FORMATS: [&str; 4] = ["q4k", "q6k", "q8step", "bf16"];

/// The index of `format` in [`EXPERT_FORMATS`], or `None` for an encoding no block-format expert product reads.
#[must_use]
pub(crate) const fn expert_format_index(format: BlockFormat) -> Option<usize> {
    match format {
        BlockFormat::Q4K => Some(0),
        BlockFormat::Q6K => Some(1),
        BlockFormat::Q8Step => Some(2),
        BlockFormat::Bf16 => Some(3),
        _ => None,
    }
}

/// **The index of an MLX affine expert product** of `bits` in groups of `group`, in `AFFINE_BITS` then `AFFINE_GROUPS`
/// order (the pipelines' order), or `None` for a setting no product reads.
#[must_use]
pub(crate) fn affine_expert_index(bits: u32, group: usize) -> Option<usize> {
    let width = tenta_execution_artifact::AFFINE_BITS
        .iter()
        .position(|candidate| *candidate == bits)?;
    let at = tenta_execution_artifact::AFFINE_GROUPS
        .iter()
        .position(|candidate| *candidate == group)?;
    Some(width * tenta_execution_artifact::AFFINE_GROUPS.len() + at)
}

/// **One product's expert stack**: its encoding, an expert's plane bytes, the plane's interleave and, for an affine
/// plane, its bits and group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ExpertStack {
    pub(crate) format: BlockFormat,
    pub(crate) plane_bytes: usize,
    pub(crate) shift: u32,
}

impl ExpertStack {
    const KERNEL: &'static str = "stream_expert_gate_up";

    /// The stack of an expert tensor of the plan (`plane` one expert's, as `RoutedLayer` describes it) read in `format`.
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] for an encoding no expert product reads, or a plane past 32 bits.
    pub(crate) fn of(plane: &Plane, format: BlockFormat) -> Result<Self, MetalError> {
        let k = Self::KERNEL;
        let affine = match format {
            BlockFormat::Affine(setting) => {
                affine_expert_index(setting.bits(), setting.group()).is_some()
            }
            _ => false,
        };
        if expert_format_index(format).is_none() && !affine {
            return Err(refused(
                k,
                format!("an expert stack in {format:?}, which no expert product reads"),
            ));
        }
        let plane_bytes = RoutedLayer::plane_bytes_of(plane);
        narrow(k, plane_bytes, "an expert's plane bytes")?;
        Ok(Self {
            format,
            plane_bytes,
            shift: plane.group_shift,
        })
    }

    /// Whether the stack is an MLX affine one (its own products, a 32-row group a threadgroup).
    pub(crate) const fn is_affine(self) -> bool {
        matches!(self.format, BlockFormat::Affine(_))
    }

    /// The SIMD groups of an MLX affine product over `columns`: one a 128-wide step, [`EXPERT_AFFINE_SPLIT`] at most.
    pub(crate) const fn affine_split(columns: usize) -> usize {
        let steps = columns / 128;
        if steps < EXPERT_AFFINE_SPLIT {
            steps
        } else {
            EXPERT_AFFINE_SPLIT
        }
    }

    /// `(bits, group, header)` of an affine stack (the header as `AFFINE_HEADER_*`), zero for every other.
    fn setting(self) -> [u32; 3] {
        match self.format {
            BlockFormat::Affine(setting) => [
                setting.bits(),
                setting.group() as u32,
                affine_header(setting),
            ],
            _ => [0, 0, 0],
        }
    }

    /// The columns one block of a row covers.
    const fn block_columns(self) -> usize {
        match self.format {
            BlockFormat::Affine(_) => 128,
            _ => 256,
        }
    }

    /// Whether `other` is read by the same product as this stack (one pipeline reads the gate and the up stacks).
    pub(crate) fn pairs_with(self, other: Self) -> bool {
        self.format == other.format && self.shift == other.shift
    }

    /// `ExpertParams` of a product of `rows` output rows over `columns` inputs, the second stack's plane bytes beside
    /// this one's.
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] for columns that are not whole blocks of the encoding, or an affine group that does
    /// not divide its 128-column step.
    pub(crate) fn words(
        self,
        rows: usize,
        columns: usize,
        second: Self,
        top_k: usize,
    ) -> Result<Vec<u8>, MetalError> {
        let mut fields = self.fields(rows, columns, second, top_k)?;
        fields.push(self.setting()[2]);
        Ok(words(&fields))
    }

    /// The fields [`Self::words`] and [`Self::prompt_words`] share, through the pass's experts a row.
    fn fields(
        self,
        rows: usize,
        columns: usize,
        second: Self,
        top_k: usize,
    ) -> Result<Vec<u32>, MetalError> {
        let k = Self::KERNEL;
        let block = self.block_columns();
        if columns == 0 || !columns.is_multiple_of(block) {
            return Err(refused(
                k,
                format!(
                    "{columns} columns are not whole {block}-column blocks of {:?}",
                    self.format
                ),
            ));
        }
        let [bits, group, _] = self.setting();
        if matches!(self.format, BlockFormat::Affine(_))
            && (group == 0 || !128_u32.is_multiple_of(group) || !(2..=8).contains(&bits))
        {
            return Err(refused(
                k,
                format!("an affine stack of {bits} bits in groups of {group}"),
            ));
        }
        // an affine product's lane is a weight row of a 32-row group, a prompt chunk's tile 64 rows: whole blocks of
        // 64, in the interleave of five
        if self.is_affine()
            && (self.shift != EXPERT_AFFINE_ROWS.trailing_zeros()
                || !rows.is_multiple_of(PROMPT_EXPERT_TILE))
        {
            return Err(refused(
                k,
                format!(
                    "an affine stack of {rows} rows at interleave shift {}: its products read whole 64-row blocks",
                    self.shift
                ),
            ));
        }
        Ok(vec![
            narrow(k, rows, "rows")?,
            narrow(k, columns, "columns")?,
            narrow(k, columns / block, "steps")?,
            self.shift,
            narrow(k, self.plane_bytes, "an expert's plane bytes")?,
            narrow(k, second.plane_bytes, "an expert's plane bytes")?,
            bits,
            group,
            narrow(k, top_k, "top k")?,
        ])
    }

    /// `ExpertPromptParams` of a prompt chunk's product on the matrix units: [`Self::words`]' fields, the layer's experts,
    /// then the planes' header.
    ///
    /// # Errors
    ///
    /// [`Self::words`]' refusals, and a stack that is not MLX affine (no other runs on the matrix units).
    pub(crate) fn prompt_words(
        self,
        rows: usize,
        columns: usize,
        second: Self,
        top_k: usize,
        experts: usize,
    ) -> Result<Vec<u8>, MetalError> {
        if !self.is_affine() {
            return Err(refused(
                "nax_expert_gate_up_affine_prompt",
                format!("a prompt chunk's expert product of {:?}", self.format),
            ));
        }
        let mut fields = self.fields(rows, columns, second, top_k)?;
        fields.push(narrow(
            "nax_expert_gate_up_affine_prompt",
            experts,
            "experts",
        )?);
        fields.push(self.setting()[2]);
        Ok(words(&fields))
    }

    /// Bytes the stack holds for `experts` experts.
    pub(crate) const fn stack_bytes(self, experts: usize) -> usize {
        self.plane_bytes * experts
    }
}

/// **An affine step's header as the kernels name it** (`AFFINE_HEADER_*` in `kernels.metal`): its `(scale, bias)` pairs
/// as `f32` (0), or in the release's own `BF16` (1) or `F16` (2), which every reader widens exactly.
pub(crate) const fn affine_header(setting: tenta_execution_artifact::AffineResident) -> u32 {
    match setting.header() {
        tenta_execution_artifact::AffineScaleEncoding::F32 => 0,
        tenta_execution_artifact::AffineScaleEncoding::Bf16 => 1,
        tenta_execution_artifact::AffineScaleEncoding::F16 => 2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_execution_artifact::AffineResident;
    use tenta_schedule::plane::Kind;

    #[test]
    fn a_read_is_refused_by_its_figures() {
        assert!(StreamReadShape::new(3, 2048, 4, 256, 4, 1e-6).is_ok());
        assert!(StreamReadShape::new(3, 2048, 4, 256, 0, 1e-6).is_ok());
        for refused in [
            StreamReadShape::new(0, 2048, 4, 256, 4, 1e-6),
            StreamReadShape::new(3, 2048, 4, 256, 3, 1e-6),
            StreamReadShape::new(3, 2048, 4, 0, 4, 1e-6),
            StreamReadShape::new(3, 2048, 4, 256, 4, f32::NAN),
        ] {
            assert!(matches!(refused, Err(MetalError::InvalidShape { .. })));
        }
        let read = StreamReadShape::new(3, 2048, 4, 256, 4, 1e-6).expect("a read");
        assert!(read.with_strides(259, 8192).is_err());
        let padded = read.with_strides(272, 8192).expect("a padded mix row");
        assert_eq!(padded.di_bytes(), 3 * 272 * 4);
        assert_eq!(padded.mix_scalars_words().len(), 20);
        assert_eq!(padded.norm_words().len(), 16);
        assert_eq!(padded.mix_read_words().len(), 16);
        assert_eq!(padded.norm_groups(), [4, 3, 1]);
        // the final mixer's read writes no scalars: its binding keeps a word's floor
        let last = StreamReadShape::new(3, 2048, 4, 256, 0, 1e-6).expect("the final read");
        assert_eq!(last.scalar_bytes(), 4);
    }

    #[test]
    fn a_routed_block_is_held_to_its_kernels() {
        let block = RoutedShape::new(5, 2048, 256, 8, 512).expect("Qwen4-35B-A3B's block");
        assert_eq!(block.slots(), 40);
        assert_eq!(block.work_items(), max_work_items(40, 256, EXPERT_TOKENS));
        let q4 = ExpertStack::of(
            &Plane::row_major(0, 512, 2048, tenta_schedule::plane::Kind::Q4, 144),
            BlockFormat::Q4K,
        )
        .expect("a Q4_K stack");
        assert_eq!(block.expert_groups(q4, 512), [block.work_items(), 128, 1]);
        assert_eq!(block.order_words().len(), 12);
        for refused in [
            RoutedShape::new(5, 2048, 1024, 8, 512),
            RoutedShape::new(5, 2048, 256, 17, 512),
            RoutedShape::new(5, 2048, 4, 8, 512),
            RoutedShape::new(5, 2048, 256, 0, 512),
            RoutedShape::new(0, 2048, 256, 8, 512),
        ] {
            assert!(matches!(refused, Err(MetalError::InvalidShape { .. })));
        }
        // a grid is a function of the pass's rows and the shape, never of the routing
        let one = RoutedShape::new(1, 2048, 256, 8, 512).expect("one row");
        assert_eq!(one.work_items(), 8);
    }

    #[test]
    fn an_expert_stack_names_its_encoding() {
        let q4 = Plane::row_major(0, 512, 2048, Kind::Q4, 144);
        let stack = ExpertStack::of(&q4, BlockFormat::Q4K).expect("a Q4_K stack");
        assert_eq!(stack.plane_bytes, 512 * 8 * 144);
        // nine fields and the header word
        assert_eq!(stack.words(512, 2048, stack, 8).expect("words").len(), 40);
        assert!(stack.words(512, 2000, stack, 8).is_err());
        assert!(ExpertStack::of(&q4, BlockFormat::Q40).is_err());
        let setting = AffineResident::new(4, 64).expect("affine 4/64");
        let affine = Plane::row_major(0, 512, 2048, Kind::Affine(setting), setting.step_bytes());
        let stack =
            ExpertStack::of(&affine, BlockFormat::Affine(setting)).expect("an affine stack");
        // a row-major plane is not the interleave its products read
        assert!(stack.words(512, 2048, stack, 8).is_err());
        assert!(stack.is_affine());
        assert_eq!(expert_format_index(BlockFormat::Affine(setting)), None);
        assert_eq!(affine_expert_index(4, 64), Some(2 * 3 + 1));
        assert_eq!(affine_expert_index(7, 64), None);
        assert_eq!(EXPERT_FORMATS.len(), 4);
        // its products read whole 64-row blocks of the interleave of five, `min(8, steps)` SIMD groups
        let mut grouped = affine;
        grouped.group_shift = 5;
        let grouped = ExpertStack::of(&grouped, BlockFormat::Affine(setting)).expect("grouped");
        assert!(grouped.words(512, 2048, grouped, 8).is_ok());
        assert!(grouped.words(500, 2048, grouped, 8).is_err());
        assert!(grouped.words(96, 2048, grouped, 8).is_err());
        assert!(grouped.words(512, 2000, grouped, 8).is_err());
        assert_eq!(ExpertStack::affine_split(2048), 8);
        assert_eq!(ExpertStack::affine_split(512), 4);
        let block = RoutedShape::new(1, 2048, 256, 8, 512).expect("one row");
        assert_eq!(block.expert_groups(grouped, 2048), [8, 64, 1]);
        // a prompt chunk's tiles: the slots' runs of 64 and one an expert that holds any, the logits 32 by 32
        assert_eq!(block.prompt_expert_tiles(PROMPT_EXPERT_TILE), 1 + 8);
        let chunk = RoutedShape::new(512, 2048, 256, 8, 512).expect("a prompt chunk");
        assert_eq!(chunk.prompt_expert_tiles(PROMPT_EXPERT_TILE), 64 + 256);
        assert_eq!(chunk.route_logit_tiles(), [9, 16, 1]);
    }
}
