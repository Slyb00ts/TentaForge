// =============================================================================
// File: product.rs
// Description: One matrix product over one resident plane. Which program answers it and over how many workgroups is decided here, from the plane and the tokens, and nowhere else.
// Example: let dispatch = matrix_product(Product { plane, base, output, activation, tokens, .. });
// =============================================================================

//! **The choice was made in two places and the two made it differently.**
//!
//! Both plan builders dispatch a matrix product over a quantized plane, and both had their own
//! answer to *which program* and *over how many workgroups*. The answers were not the same, and the
//! reason was not the model: it was the layout the arena was packed in, which each builder knew
//! because of which engine it was in rather than because the plane said so.
//!
//! [`Plane::group_shift`] says so now, and this is the one function that reads it. What it produces
//! is exactly what each builder produced before — the same programs, the same grids — with the
//! difference between the two written down instead of implied.

use crate::kernels::affine::{
    AffineTile, GEMM_AFFINE_NARROW_ROWS_PER_GROUP, GEMM_AFFINE_ROWS_PER_GROUP,
    GEMM_AFFINE_TOKENS_PER_TILE, affine_gemm_arguments, affine_program,
};
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::qwen::{
    GEMM_BF16_ROWS_PER_GROUP, GEMM_BF16_TOKENS_PER_TILE, GEMM_F16_WIDE_TOKENS_PER_TILE,
    GEMM_MICRO_TOKENS_PER_TILE, GEMM_MXFP4_MICRO_ROWS_PER_GROUP, GEMM_MXFP4_ROWS_PER_GROUP,
    GEMM_MXFP4_SHARED_ROWS_PER_GROUP, GEMM_MXFP4_SHARED_TOKENS_PER_TILE,
    GEMM_MXFP4_STREAMED_ROWS_PER_GROUP, GEMM_MXFP4_TOKENS_PER_TILE, GEMM_MXFP4_W4A8_ROWS_PER_GROUP,
    GEMM_NARROW_ROWS_PER_GROUP, GEMM_NARROW_TOKENS_PER_TILE, GEMM_NVFP4_ROWS_PER_GROUP,
    GEMM_NVFP4_SHARED_ROWS_PER_GROUP, GEMM_NVFP4_SHARED_TOKENS_PER_TILE,
    GEMM_NVFP4_TOKENS_PER_TILE, GEMM_Q4_NARROW_ROWS_PER_GROUP, GEMM_Q4_ROWS_PER_GROUP,
    GEMM_Q4_TOKENS_PER_TILE, GEMM_Q5_ROWS_PER_GROUP, GEMM_Q5_TOKENS_PER_TILE,
    GEMM_Q6_NARROW_ROWS_PER_GROUP, GEMM_Q6_ROWS_PER_GROUP, GEMM_Q6_TOKENS_PER_TILE,
    GEMM_Q8_ROWS_PER_GROUP, GEMM_Q8_TOKENS_PER_TILE, GEMM_Q8_WIDE_ROWS_PER_GROUP,
    GEMM_Q40_WIDE_TOKENS_PER_TILE, GEMM_TENSOR_SCALE_ARGUMENT, gemm_arguments,
};
use crate::kernels::resident::{Kind, Plane};

/// One matrix product, as the caller describes it.
///
/// A struct rather than eight positional arguments, because two of them are the two different ways
/// this tree adds a residual into a product and only one of them applies at a time.
#[derive(Clone, Copy)]
pub struct Product {
    pub plane: Plane,
    /// **The plane's weights, already resolved.** An address and not an arena base, so the caller
    /// that owns a guarded arena resolves it through its own gate and this function never adds an
    /// offset to a base nobody checked.
    pub weights: u64,
    /// The plane's scale plane, for the encodings that have one. Zero otherwise.
    pub scales: u64,
    pub output: u64,
    pub activation: u64,
    /// Tokens the product covers. One is a continuation; anything else is a prompt or a batch.
    pub tokens: usize,
    /// **The row-major single-token product adds a residual by being handed its address**, which
    /// the row store folds in as it writes. Zero when there is none.
    pub residual: u64,
    /// **The interleaved product adds a residual by accumulating into what the output holds**,
    /// which is a flag the kernel reads. The two mechanisms belong to two programs and this is
    /// where that is visible.
    pub accumulate: bool,
    /// **Whether a narrow plane with a long contraction takes the 32-token tile**
    /// ([`prefers_narrow_q8_tile`]). Set where it was measured: the encode pass (TF-P02-079 speed
    /// review, M-2) and VoxCPM2's products (`evidence/TF-P02-082/amd-voxcpm2-narrow-long-20261218.md`);
    /// a generation prompt keeps the tile it had.
    pub narrow_long: bool,
}

/// Rows one workgroup of the row-major matrix-vector product answers.
const ROW_MAJOR_GEMV_ROWS: usize = 8;

/// **The narrowest tile an encoding has a product for.**
///
/// Sixteen for all three since `TF-P02-059`. It was a hundred and twenty-eight for `Q8_0` until
/// then — that encoding had one wide tile and a single-token vector product and nothing between —
/// and because `Q8_0` carries 37.7% of `qwen38-27b`'s bytes, it set the floor for every batched
/// pass that carries it: a batch of eight was dispatched over a hundred and twenty-eight rows and
/// threw away a hundred and twenty, about `14 ms` of a `67.8 ms` step.
///
/// The function stays even though every encoding now answers the same, because what it asks is a
/// question about an encoding and the next one added may answer differently.
#[must_use]
pub const fn narrowest_tile(_kind: Kind) -> usize {
    GEMM_MICRO_TOKENS_PER_TILE
}

/// **How many tokens a plane has to be dispatched over to cover a pass of `tokens` rows.**
///
/// A product covers a whole number of its own tiles or it covers nothing: `tokens / tokens_per_tile`
/// is zero below one tile, and a dispatch of zero workgroups leaves the output holding whatever was
/// there. So a plane whose tile is wider than the pass is dispatched over its tile, computes rows
/// the pass does not have and writes them past the rows it does — which every caller's buffers hold,
/// because they are cut for a whole prompt chunk.
///
/// This is what lets the pass be as wide as the batch instead of as wide as the widest tile in the
/// model. A single-token continuation is left alone: one token is the vector product's own case and
/// widening it would turn the cheapest dispatch in the tree into the most expensive.
#[must_use]
pub fn covering_tokens(plane: Plane, tokens: usize) -> usize {
    if tokens <= 1 {
        tokens
    } else {
        tokens.max(narrowest_tile(plane.kind))
    }
}

/// **How wide a pass carrying `rows` separate requests has to be.**
///
/// A power of two, because the products index their token tiles by shift, and at least sixteen,
/// because that is the group of the lane-major activation layout the tiled products read.
#[must_use]
pub fn batch_width(rows: usize) -> usize {
    tenta_schedule::geometry::batch_width(rows, GEMM_MICRO_TOKENS_PER_TILE)
}

/// **A narrow plane with a long contraction takes the thirty-two-token tile however wide the
/// pass** (TF-P02-079 speed slice).
///
/// The wide `Q8_0` tile covers a hundred and twenty-eight rows by a hundred and twenty-eight tokens,
/// so a plane of a thousand and twenty-four rows over a pass of two hundred and fifty-six is sixteen
/// workgroups on a board of sixty-four units — a wave a SIMD, nothing to hide a load behind. The
/// narrow tile reads the weights four times instead of twice, which a short contraction does not
/// repay: measured in one process, alternating pass by pass, jina v5 small's `o` and `down`
/// (2048 and 3072 long) went from `43.4` to `32.7 us` each, while `k` and `v` (1024 long), which
/// run beside `q` and already fill the board together, went from `36.4` to `41.2` (the three as one
/// group). So: sixteen wide workgroups or fewer, and a contraction of at least 2048.
///
/// **Counted in the rows of the grid this rule was measured on** (128 a workgroup): the wide tile now
/// answers 64 rows a workgroup and has twice the workgroups for the same plane, so the count is
/// kept in its old unit and the rule still selects what it selected.
#[must_use]
pub fn prefers_narrow_q8_tile(plane: Plane, tokens: usize) -> bool {
    let wide_workgroups =
        plane.rows / GEMM_Q8_ROWS_PER_GROUP * (tokens / GEMM_Q8_TOKENS_PER_TILE).max(1);
    wide_workgroups <= 16 && plane.columns >= 2048
}

/// **Which program answers this product, and over how many workgroups.**
///
/// Split out from the dispatch so the choice can be read, and tested, without a device.
#[must_use]
pub fn matrix_program(plane: Plane, tokens: usize, narrow_long: bool) -> (Program, usize, u32) {
    choose_program(plane, tokens, narrow_long)
}

/// **[`matrix_program`] for a product whose rows a tensor-parallel exchange carries to the other
/// card** (TF-P02-101): the program chosen mirrors its rows into the other card's buffer as it
/// writes them ([`mirrors`](super::schedule) a mirror), so its partial needs no copy pass. An
/// MXFP4 product of 17 to 64 tokens takes the pipelined sixteen-token tile over its token tiles
/// rather than the streamed tile (TF-P02-131): its `f32` partial crosses PCIe at about 24 GB/s, and
/// the sixteen-token tile's workgroups finish token tile by token tile, so the first tiles' rows
/// cross while the last are computed, where the streamed tile's rows all leave at its end.
/// Measured on the pair at eight seats, the 5,120-row exchanged planes: 32 rows 59.9 us a product
/// against 71.4 streamed, 64 rows 86.7 against 95.9. Every row is the same bits either way.
#[must_use]
pub fn mirrored_program(plane: Plane, tokens: usize) -> (Program, usize, u32) {
    if plane.kind == Kind::Mxfp4 && (17..=GEMM_MXFP4_TOKENS_PER_TILE).contains(&tokens) {
        return (
            Program::Mxfp4GemmF16T16,
            GEMM_MICRO_TOKENS_PER_TILE,
            (plane.rows / GEMM_MXFP4_MICRO_ROWS_PER_GROUP * tokens.div_ceil(16)) as u32,
        );
    }
    choose_program(plane, tokens, false)
}

/// **Whether a 33-to-64-token MXFP4 product streams its weights once for every token**
/// ([`Program::Mxfp4GemmF16T64`], TF-P02-131) rather than taking the pipelined sixteen-token tile
/// over four token tiles, which unpacks every weight once a tile: every plane of at least
/// [`STREAMED_MIN_ROWS`] rows. A smaller plane is too few waves for the streamed tile (two waves a
/// 32-row workgroup) to keep the card busy: at 64 tokens on one R9700, 512 rows 19.2 us against
/// 10.8 for the four sixteen-token tiles, 1,536 rows 22.0 against 21.6, 2,048 rows 23.0 against
/// 27.0, 3,072 rows 30.5 against 38.0. Every row is the same bits either way (the same groups in
/// the same order into each output's accumulator).
fn streamed_tile(plane: Plane) -> bool {
    plane.rows >= STREAMED_MIN_ROWS
}

/// The fewest rows a plane streams its 33-to-64-token product over ([`streamed_tile`]).
pub const STREAMED_MIN_ROWS: usize = 2_048;

/// **The `Q8_0` planes whose one-token product loads a stage ahead** (`Program::Q8GemmF16T1Ahead`, 2026-12-18), by
/// `(rows, columns)` as the load lays the plane out (merged projections, a tensor rank's share). The ahead form
/// answers the plain form's bits (the steps and their order are the same; `q8_t1_ahead_device_tests` holds it on
/// every row), but its prefetch takes thirty-six more registers a lane, and that wins or loses by the plane: launched
/// on every plane it served Qwen3.5 0.8B's decode 3.6 % faster and Qwen4-35B-A3B's 0.5 % slower. A row is listed only
/// where a served cell measured it, and no other model AMD serves lays out a listed plane for its one-token product
/// (evidence/TF-P02-082/amd-q8-t1-ahead-table-20261218.md). The heads stay plain: they gain nothing.
pub(crate) const Q8_T1_AHEAD: &[(usize, usize)] = &[
    // Qwen3.5 0.8B on one card: the merged gate and up, the merged in-projections, the down, the output, the queries,
    // the keys and values
    (7_168, 1_024),
    (8_448, 1_024),
    (1_024, 3_584),
    (1_024, 2_048),
    (4_096, 1_024),
    (512, 1_024),
    // ... and a rank's shares on the tensor pair (the output and the queries as above)
    (1_792, 1_024),
    (1_024, 1_792),
    (2_048, 1_024),
    (1_024, 1_024),
    (256, 1_024),
];

/// Whether `plane`'s one-token product is the ahead form ([`Q8_T1_AHEAD`]).
fn q8_t1_ahead(plane: &Plane) -> bool {
    Q8_T1_AHEAD.contains(&(plane.rows, plane.columns))
}

/// **The workgroups the `Q4_0` product's 128-token tile asks of a pass before it is taken** (gfx1201: its 64 compute
/// units, one workgroup each): the 12B QAT file on a sequence-sliced tensor pair runs 256-row passes, where the tile
/// gave a rank's 3,840-row planes 60 workgroups, and its output, full output and full query planes ran 8, 10 and 7 %
/// longer than on the 64-token tile (the device's stamps over a pair's 2K, 8K and 32K prompts,
/// `evidence/TF-P02-140/amd-tensor-pair-cells-20261216.md`). Every tile answers a column the same bits.
pub(crate) const Q40_WIDE_TILE_FILL: usize = 64;

/// **The fewest output rows a `Q4_0` plane takes the wide tile at** (gfx1201, measured on the R9700 at
/// 64, 128 and 256 tokens over Gemma 4 E2B's shapes, `evidence/TF-P02-104/gemma4-amd-q4-0-tiles-20261203.md`).
pub const Q40_WIDE_TILE_ROWS: usize = 1_024;
/// **The most output rows a `Q4_0` plane takes the sixteen-token tile at, at every width.**
pub const GEMM_Q40_MICRO_TILE_ROWS: usize = 256;

/// **A one-row pass over a `Q6_K` plane, read as the sixteen-token tile's column zero** (Gemma 4's tied
/// head of a lone decode row): `Q6GemmF16T1c`, the dense engine's single-column form, reads token zero of the
/// lane-major half tile with every lane and runs the tile's matrix steps, so the row is the bits
/// `Q6GemmF16T16` answers for that column (`the_heads_rows_are_their_bits_alone_at_every_count_read`), row-major or
/// at the plane's group shift (the program's word, as every `Q6_K` program reads it). `None` where the plane is not
/// `Q6_K` of whole thirty-two-row workgroups: the table's single-token row for such a plane is the scalar product over
/// a `Q8_0` activation, another definition, so the caller keeps the tile.
#[must_use]
pub fn q6_tile_column(
    plane: Plane,
    weights: u64,
    output: u64,
    activation: u64,
) -> Option<Dispatch> {
    if plane.kind != Kind::Q6 || !plane.rows.is_multiple_of(GEMM_Q6_NARROW_ROWS_PER_GROUP) {
        return None;
    }
    Some(Dispatch {
        program: Program::Q6GemmF16T1c,
        workgroups: (plane.rows / GEMM_Q6_NARROW_ROWS_PER_GROUP) as u32,
        barrier: true,
        arguments: gemm_arguments(
            output,
            weights,
            activation,
            plane.rows,
            plane.columns,
            1,
            0,
            false,
            plane.group_shift,
        ),
    })
}

fn choose_program(plane: Plane, tokens: usize, narrow_long: bool) -> (Program, usize, u32) {
    // **A one-row pass over a `Q4_0` plane** (Gemma 4's decode of one seat) reads token zero of the
    // sixteen-token tile with every lane: the tile's program and grid, the same matrix steps, so the row
    // is the bits the tile answers for its column (`q4_0_product_device_tests`), without fifteen
    // columns of activation loads a step. Chosen by the pass's row count alone.
    if plane.kind == Kind::Q40 && tokens == 1 {
        return (
            Program::Q40GemmF16T1c,
            GEMM_MICRO_TOKENS_PER_TILE,
            (plane.rows / GEMM_Q4_NARROW_ROWS_PER_GROUP) as u32,
        );
    }
    // **A `Q4_0` or `F16` plane has no single-token form** (Gemma 4): a single token is column zero
    // of the sixteen-token tile its engine always writes, so a row alone answers the bits every wider
    // tile answers for it.
    let tokens = if matches!(plane.kind, Kind::Q40 | Kind::F16) {
        tokens.max(GEMM_MICRO_TOKENS_PER_TILE)
    } else {
        tokens
    };
    // **An FP8 plane as released** (TF-P02-139): the W8A8 products, one definition at every width
    // (`kernels::fp8_channel`), so a single step is a narrow product's token zero and the program is
    // a function of the width alone.
    if plane.kind == Kind::Fp8 {
        let (program, rows_a_group, tokens_a_tile) = crate::kernels::fp8_channel::program(tokens);
        let tiles = tokens.max(tokens_a_tile) / tokens_a_tile;
        return (
            program,
            tokens_a_tile,
            (plane.rows / rows_a_group * tiles) as u32,
        );
    }
    let row_major = plane.group_shift == 0;
    if tokens == 1 {
        // **The one place the two layouts genuinely disagree.** A row-major plane is walked by a
        // wave that owns whole rows; an interleaved one is walked by a workgroup that owns a group
        // of thirty-two, which is why one counts its grid in rows and the other in groups.
        //
        // **NVFP4 has one single-token form whatever the layout**: the tiled product's flat shape,
        // which addresses a row-major plane (shift zero) and an interleaved one alike and counts its
        // grid in thirty-two row groups — so it writes whole groups and needs a plane whose stored
        // rows are a multiple of thirty-two. The only profile with NVFP4 planes stores them
        // interleaved and padded to 128 rows, which the metadata validator pins.
        // **`Q5_K` exists only interleaved** (ADR-0016's `amd-qwen3-dense`), so it takes the
        // interleaved arm whatever the shift says; the codec refuses a row-major `Q5_K` plane.
        // An MLX affine plane exists only interleaved too (code 185, `amd-qwen3-dense` v3).
        return if row_major
            && !matches!(
                plane.kind,
                Kind::Nvfp4
                    | Kind::Mxfp4
                    | Kind::Bf16
                    | Kind::Q5
                    | Kind::Q40
                    | Kind::F16
                    | Kind::Affine(_)
            ) {
            let program = match plane.kind {
                Kind::Q6 => Program::Q6Gemv,
                Kind::Q4 | Kind::Q8 => Program::Q4GemvWave32,
                Kind::Nvfp4
                | Kind::Mxfp4
                | Kind::Bf16
                | Kind::Q5
                | Kind::Q40
                | Kind::F16
                | Kind::Affine(_)
                | Kind::Fp8 => {
                    unreachable!(
                        "an FP4, BF16, F16, Q5_K, Q4_0, FP8 or affine plane took another arm"
                    )
                }
            };
            (program, 1, (plane.rows / ROW_MAJOR_GEMV_ROWS) as u32)
        } else {
            // **Row-exact, so a single step answers what a batched step answers for the same
            // row** (speculation phase 2, TF-P02-021). The single-token form of every interleaved
            // encoding is the matrix-instruction product's flat shape: column `j` of a WMMA tile
            // depends on column `j` of its operand only, so the row a single step reads is bit for
            // bit the row a sixteen-, thirty-two- or wider tile answers for the same token. The
            // scalar matrix-vector products these replaced reduced in another order and answered
            // differently in the last bits, which made a request's tokens depend on who else was
            // stepping beside it; a several-column form of them measured `2.1x` for two columns,
            // so they cannot carry a verify pass either.
            let program = match plane.kind {
                Kind::Q4 => Program::Q4GemmF16T1,
                Kind::Q40 | Kind::F16 => {
                    unreachable!("a Q4_0 or F16 plane's single token is a sixteen-token tile's")
                }
                Kind::Q6 => Program::Q6GemmF16T1,
                // **Not reached by any pass the engine plans today**: dense `qwen3` runs sequences
                // of more than one row only (`AttentionGeometry::Plain128`), and a prompt pass is
                // never narrower than sixteen rows (`prefill_width`, through `batch_width`), so a
                // one-token encode is a sixteen-row pass. The program is the `Q4_K` single-token
                // form's sibling and has not been compared on the card.
                Kind::Q5 => Program::Q5GemmF16T1,
                // **The planes the table names launch the form with its next stage's loads in flight**: the same
                // steps in the same order, so the same bits, chosen by the plane alone ([`Q8_T1_AHEAD`]).
                Kind::Q8 if q8_t1_ahead(&plane) => Program::Q8GemmF16T1Ahead,
                Kind::Q8 => Program::Q8GemmF16T1,
                Kind::Nvfp4 => Program::Nvfp4GemmF16T1,
                // The Quark W4A4 profile's (TF-P02-095): MXFP4 and its BF16 head.
                Kind::Mxfp4 => Program::Mxfp4GemmF16T1,
                Kind::Bf16 => Program::Bf16GemmF16T1,
                // Thirty-two rows a workgroup, as every interleaved single-token form.
                Kind::Affine(layout) => affine_program(layout, AffineTile::Single),
                Kind::Fp8 => unreachable!("an FP8 plane took the arm above"),
            };
            (program, 1, plane.groups as u32)
        };
    }
    // **Which tile answers this many tokens, and it is the narrowest that fits them.** The wide
    // product's tile costs what it costs whatever it holds: a prompt of two hundred and fifty-six
    // tokens wants it, a batched step of a few requests does not, and paying it is why two
    // concurrent clients used to get no more throughput than one.
    //
    // `Q8_0` had no narrow variant until `TF-P02-059` and took the wide tile whatever it was
    // handed. That was not free — it carries 37.7% of `qwen38-27b`'s bytes, `attn_qkv`,
    // `attn_gate`, `ssm_out` and the full-attention `attn_q/k/v` — so it set the floor for every
    // pass that carries it. All three encodings narrow to sixteen now.
    let (program, tokens_per_tile, rows_per_group) = match (
        plane.kind,
        tokens <= GEMM_MICRO_TOKENS_PER_TILE,
        tokens <= GEMM_NARROW_TOKENS_PER_TILE,
    ) {
        (Kind::Q8, true, _) => (
            Program::Q8GemmF16T16,
            GEMM_MICRO_TOKENS_PER_TILE,
            GEMM_Q8_ROWS_PER_GROUP,
        ),
        (Kind::Q8, false, true) => (
            Program::Q8GemmF16T32,
            GEMM_NARROW_TOKENS_PER_TILE,
            GEMM_Q8_ROWS_PER_GROUP,
        ),
        // **`Q8_0` has no sixty-four-token tile, so sixty-four tokens are two tiles of thirty-two.**
        // `Q4_K` and `Q6_K` have one and take it. Without this arm a pass of sixty-four handed the
        // wide program `64 / 128 = 0` token tiles — a dispatch over nothing, which leaves the output
        // holding whatever was there. The unit test over every width a batch can take is what
        // caught it, which is the reason that test lists widths rather than one.
        (Kind::Q8, false, false)
            if tokens < GEMM_Q8_TOKENS_PER_TILE
                || (narrow_long && prefers_narrow_q8_tile(plane, tokens)) =>
        {
            (
                Program::Q8GemmF16T32,
                GEMM_NARROW_TOKENS_PER_TILE,
                GEMM_Q8_ROWS_PER_GROUP,
            )
        }
        (Kind::Q8, false, false) => (
            Program::Q8GemmF16,
            GEMM_Q8_TOKENS_PER_TILE,
            GEMM_Q8_WIDE_ROWS_PER_GROUP,
        ),
        (Kind::Q6, true, _) => (
            Program::Q6GemmF16T16,
            GEMM_MICRO_TOKENS_PER_TILE,
            GEMM_Q6_NARROW_ROWS_PER_GROUP,
        ),
        (Kind::Q4, true, _) => (
            Program::Q4GemmF16T16,
            GEMM_MICRO_TOKENS_PER_TILE,
            GEMM_Q4_NARROW_ROWS_PER_GROUP,
        ),
        (Kind::Q6, false, true) => (
            Program::Q6GemmF16T32,
            GEMM_NARROW_TOKENS_PER_TILE,
            GEMM_Q6_NARROW_ROWS_PER_GROUP,
        ),
        (Kind::Q4, false, true) => (
            Program::Q4GemmF16T32,
            GEMM_NARROW_TOKENS_PER_TILE,
            GEMM_Q4_NARROW_ROWS_PER_GROUP,
        ),
        (Kind::Q6, false, false) => (
            Program::Q6GemmF16,
            GEMM_Q6_TOKENS_PER_TILE,
            GEMM_Q6_ROWS_PER_GROUP,
        ),
        (Kind::Q4, false, false) => (
            Program::Q4GemmF16,
            GEMM_Q4_TOKENS_PER_TILE,
            GEMM_Q4_ROWS_PER_GROUP,
        ),
        // `Q4_0`: the `Q4_K` product's three tiles at its geometry, over the file's own blocks.
        (Kind::Q40, true, _) => (
            Program::Q40GemmF16T16,
            GEMM_MICRO_TOKENS_PER_TILE,
            GEMM_Q4_NARROW_ROWS_PER_GROUP,
        ),
        (Kind::Q40, false, true) => (
            Program::Q40GemmF16T32,
            GEMM_NARROW_TOKENS_PER_TILE,
            GEMM_Q4_NARROW_ROWS_PER_GROUP,
        ),
        // **A `Q4_0` plane under [`Q40_WIDE_TILE_ROWS`] rows keeps a narrow tile at every width**:
        // the wide tile's 128-row groups leave such a plane at most a few dozen workgroups on
        // gfx1201's 64 units, and every tile answers a row the same bits
        // (`q4_0_product_device_tests`), so the choice is the plane's shape alone. Gemma 4 E2B's
        // sliding key and value planes and its input gate (256 rows) take the sixteen-token tile,
        // its full-attention key and value planes (512 rows) the thirty-two. Its 1,536-row planes stay wide: the thirty-two
        // ran faster alone and slower inside the engine's passes (the down product 9 % slower).
        (Kind::Q40, false, false) if plane.rows <= GEMM_Q40_MICRO_TILE_ROWS => (
            Program::Q40GemmF16T16,
            GEMM_MICRO_TOKENS_PER_TILE,
            GEMM_Q4_NARROW_ROWS_PER_GROUP,
        ),
        (Kind::Q40, false, false) if plane.rows < Q40_WIDE_TILE_ROWS => (
            Program::Q40GemmF16T32,
            GEMM_NARROW_TOKENS_PER_TILE,
            GEMM_Q4_NARROW_ROWS_PER_GROUP,
        ),
        // **A pass of 128 tokens or more takes the 128-token tile where its grid fills the card** (2026-12-16): its blocks
        // and activations staged through local memory, every weight a workgroup reads serving twice the tokens, each
        // column's sums the 64-token tile's (`q4_0_product_device_tests`). Under one workgroup a compute unit
        // ([`Q40_WIDE_TILE_FILL`]) the 64-token tile's twice as many workgroups read the plane faster: the 12B's 3,840-row
        // planes at a sequence-sliced pair's 256 rows ran 3 to 10 % slower on the 128-token tile in the engine.
        (Kind::Q40, false, false)
            if tokens >= GEMM_Q40_WIDE_TOKENS_PER_TILE
                && plane.rows / GEMM_Q4_ROWS_PER_GROUP
                    * (tokens / GEMM_Q40_WIDE_TOKENS_PER_TILE)
                    >= Q40_WIDE_TILE_FILL =>
        {
            (
                Program::Q40GemmF16T128,
                GEMM_Q40_WIDE_TOKENS_PER_TILE,
                GEMM_Q4_ROWS_PER_GROUP,
            )
        }
        (Kind::Q40, false, false) => (
            Program::Q40GemmF16,
            GEMM_Q4_TOKENS_PER_TILE,
            GEMM_Q4_ROWS_PER_GROUP,
        ),
        // `Q5_K`: the `Q4_K` product's three tiles with the fifth bit, at one row tile for the
        // wide form, which is where its registers end (TF-P02-079).
        (Kind::Q5, true, _) => (
            Program::Q5GemmF16T16,
            GEMM_MICRO_TOKENS_PER_TILE,
            GEMM_NARROW_ROWS_PER_GROUP,
        ),
        (Kind::Q5, false, true) => (
            Program::Q5GemmF16T32,
            GEMM_NARROW_TOKENS_PER_TILE,
            GEMM_NARROW_ROWS_PER_GROUP,
        ),
        (Kind::Q5, false, false) => (
            Program::Q5GemmF16,
            GEMM_Q5_TOKENS_PER_TILE,
            GEMM_Q5_ROWS_PER_GROUP,
        ),
        // **MLX affine** (TF-P02-079, ADR-0016 amendment of 2026-10-07): the wide tile's workgroup
        // answers a hundred and twenty-eight rows over a hundred and twenty-eight tokens, so a pass
        // narrower than that takes tiles of thirty-two, as `Q8_0` does; the narrow and micro tiles'
        // workgroups answer thirty-two rows (lever 3 of the MLX series), as `Q4_0`'s micro tile's.
        (Kind::Affine(layout), true, _) => (
            affine_program(layout, AffineTile::Micro),
            GEMM_MICRO_TOKENS_PER_TILE,
            GEMM_AFFINE_NARROW_ROWS_PER_GROUP,
        ),
        (Kind::Affine(layout), false, true) => (
            affine_program(layout, AffineTile::Narrow),
            GEMM_NARROW_TOKENS_PER_TILE,
            GEMM_AFFINE_NARROW_ROWS_PER_GROUP,
        ),
        (Kind::Affine(layout), false, false) if tokens < GEMM_AFFINE_TOKENS_PER_TILE => (
            affine_program(layout, AffineTile::Narrow),
            GEMM_NARROW_TOKENS_PER_TILE,
            GEMM_AFFINE_NARROW_ROWS_PER_GROUP,
        ),
        (Kind::Affine(layout), false, false) => (
            affine_program(layout, AffineTile::Wide),
            GEMM_AFFINE_TOKENS_PER_TILE,
            GEMM_AFFINE_ROWS_PER_GROUP,
        ),
        // NVFP4: the `Q6_K` product's three tiles, at its own block width.
        (Kind::Nvfp4, true, _) => (
            Program::Nvfp4GemmF16T16,
            GEMM_MICRO_TOKENS_PER_TILE,
            GEMM_NVFP4_ROWS_PER_GROUP,
        ),
        (Kind::Nvfp4, false, true) => (
            Program::Nvfp4GemmF16T32,
            GEMM_NARROW_TOKENS_PER_TILE,
            GEMM_NVFP4_ROWS_PER_GROUP,
        ),
        // A prompt pass shares one unpack across its 256 tokens (TF-P02-139, the MXFP4 prompt
        // product's shape); the bits are the wide product's.
        (Kind::Nvfp4, false, false) if tokens >= GEMM_NVFP4_SHARED_TOKENS_PER_TILE => (
            Program::Nvfp4GemmF16T256,
            GEMM_NVFP4_SHARED_TOKENS_PER_TILE,
            GEMM_NVFP4_SHARED_ROWS_PER_GROUP,
        ),
        (Kind::Nvfp4, false, false) => (
            Program::Nvfp4GemmF16,
            GEMM_NVFP4_TOKENS_PER_TILE,
            GEMM_NVFP4_ROWS_PER_GROUP,
        ),
        // MXFP4 and BF16 (TF-P02-095): the NVFP4 product's three tiles at their own steps.
        (Kind::Mxfp4, true, _) => (
            Program::Mxfp4GemmF16T16,
            GEMM_MICRO_TOKENS_PER_TILE,
            GEMM_MXFP4_MICRO_ROWS_PER_GROUP,
        ),
        // **A verify pass or decode batch of 17 to 32 tokens**: the pipelined sixteen-token tile
        // over its two token tiles (TF-P02-095 S20), whose two tiles' workgroups run side by side
        // and read each weight from the cache the second time. The streamed 32-token tile
        // (TF-P02-131) is 7 % faster alone on the pair's planes but no faster in a 32-row verify
        // pass (32.27 against 31.43 ms a pass), so it is not taken.
        (Kind::Mxfp4, false, true) => (
            Program::Mxfp4GemmF16T16,
            GEMM_MICRO_TOKENS_PER_TILE,
            GEMM_MXFP4_MICRO_ROWS_PER_GROUP,
        ),
        // **A decode batch or verify pass of 33 to 64 tokens** (TF-P02-131): the streamed tile of
        // 32 rows by 64 tokens, which reads and unpacks each weight once for all of them, on every
        // plane large enough to fill the card with it (`streamed_tile`), and the pipelined
        // sixteen-token tile over the token tiles on the others. Both mirror their rows and both
        // answer the sixteen-token tile's bits.
        (Kind::Mxfp4, false, false)
            if tokens <= GEMM_MXFP4_TOKENS_PER_TILE && streamed_tile(plane) =>
        {
            (
                Program::Mxfp4GemmF16T64,
                GEMM_MXFP4_TOKENS_PER_TILE,
                GEMM_MXFP4_STREAMED_ROWS_PER_GROUP,
            )
        }
        (Kind::Mxfp4, false, false) if tokens <= GEMM_MXFP4_TOKENS_PER_TILE => (
            Program::Mxfp4GemmF16T16,
            GEMM_MICRO_TOKENS_PER_TILE,
            GEMM_MXFP4_MICRO_ROWS_PER_GROUP,
        ),
        // A prompt pass shares one unpack across its 256 tokens (TF-P02-095 S11); the bits are the
        // wide product's.
        (Kind::Mxfp4, false, false) if tokens >= GEMM_MXFP4_SHARED_TOKENS_PER_TILE => (
            Program::Mxfp4GemmF16T256,
            GEMM_MXFP4_SHARED_TOKENS_PER_TILE,
            GEMM_MXFP4_SHARED_ROWS_PER_GROUP,
        ),
        (Kind::Mxfp4, false, false) => (
            Program::Mxfp4GemmF16,
            GEMM_MXFP4_TOKENS_PER_TILE,
            GEMM_MXFP4_ROWS_PER_GROUP,
        ),
        (Kind::Bf16, true, _) => (
            Program::Bf16GemmF16T16,
            GEMM_MICRO_TOKENS_PER_TILE,
            GEMM_BF16_ROWS_PER_GROUP,
        ),
        (Kind::Bf16, false, true) => (
            Program::Bf16GemmF16T32,
            GEMM_NARROW_TOKENS_PER_TILE,
            GEMM_BF16_ROWS_PER_GROUP,
        ),
        (Kind::Bf16, false, false) => (
            Program::Bf16GemmF16,
            GEMM_BF16_TOKENS_PER_TILE,
            GEMM_BF16_ROWS_PER_GROUP,
        ),
        // `F16` (Gemma 4): the BF16 product's three tiles over the file's half-precision rows.
        (Kind::F16, true, _) => (
            Program::F16GemmF16T16,
            GEMM_MICRO_TOKENS_PER_TILE,
            GEMM_BF16_ROWS_PER_GROUP,
        ),
        (Kind::F16, false, true) => (
            Program::F16GemmF16T32,
            GEMM_NARROW_TOKENS_PER_TILE,
            GEMM_BF16_ROWS_PER_GROUP,
        ),
        // **A pass of 128 tokens or more takes the 128-token tile**: every weight a wave reads serves twice the
        // tokens, each column's sums unchanged (`a_narrowed_bf16_plane_answers_the_bf16_products_bits`).
        (Kind::F16, false, false) if tokens >= GEMM_F16_WIDE_TOKENS_PER_TILE => (
            Program::F16GemmF16T128,
            GEMM_F16_WIDE_TOKENS_PER_TILE,
            GEMM_BF16_ROWS_PER_GROUP,
        ),
        (Kind::F16, false, false) => (
            Program::F16GemmF16,
            GEMM_BF16_TOKENS_PER_TILE,
            GEMM_BF16_ROWS_PER_GROUP,
        ),
        (Kind::Fp8, _, _) => unreachable!("an FP8 plane took the arm above"),
    };
    if plane.kind == Kind::Mxfp4 {
        super::pass_hist::program(tokens, program);
    }
    let token_tiles = tokens / tokens_per_tile;
    (
        program,
        tokens_per_tile,
        (plane.rows / rows_per_group * token_tiles) as u32,
    )
}

/// **The token tiles a tiled product of `tokens` tokens runs, at `tokens_per_tile` a tile**, or a
/// refusal: the tiled products index their token tiles by a shift and a mask, so a pass is one
/// token, or a power of two of whole tiles. Anything else — three tiles of thirty-two for a pass
/// of ninety-six — would hand the program a mask that is not one less than a power of two, and its
/// workgroups would read and write rows past the pass (the card faulted on exactly that: a draft
/// pass of six seats, TF-P02-021). Every product is planned through here, so no caller can
/// dispatch one.
pub fn token_tiles(tokens: usize, tokens_per_tile: usize) -> std::io::Result<usize> {
    if tokens == 1 {
        return Ok(1);
    }
    let tiles = tokens / tokens_per_tile.max(1);
    if tokens_per_tile == 0 || !tokens.is_multiple_of(tokens_per_tile) || !tiles.is_power_of_two() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "a tiled product of {tokens} tokens at {tokens_per_tile} a tile: a pass is one \
                 token or a power of two of whole tiles"
            ),
        ));
    }
    Ok(tiles)
}

/// **Whether every product of a pass of `count` rows is one token or a power of two of whole
/// tiles** ([`token_tiles`]): one row, or a power of two from sixteen up — a narrower pass is
/// covered to sixteen ([`covering_tokens`]). A plan builder that admits its pass here may build
/// its products with [`matrix_product_admitted`]; every other caller goes through
/// [`matrix_product`], which refuses product by product.
pub fn pass_width_admitted(count: usize) -> std::io::Result<()> {
    if count <= 1 || count.max(GEMM_MICRO_TOKENS_PER_TILE).is_power_of_two() {
        return Ok(());
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        format!("a pass of {count} rows: the tiled products take one row or a power of two"),
    ))
}

/// **Where a BF16 product reads its widening's scale** (`kernel-forge`'s `gemm_bf16::SCALE_ARGUMENT`, 2026-12-15): `2^k`'s
/// single-precision bits, `0 <= k <= 16`, the weights times `2^k` narrowed to half precision and the sums times `2^-k`;
/// zero (no word written) is `2^16`, the BF16 heads' (exact for every `|w|` below one). A plane whose values reach past
/// one writes a smaller power: at `2^k` a value is exact below `2^(16-k)`.
pub const BF16_SCALE_ARGUMENT: usize = 184;

/// **Where a `Q8_0` or BF16 product reads the slices of its contraction** (`kernel-forge`'s `gemm_q8::SLICE_ARGUMENT`):
/// the slices' count as a shift in the word's low half, the bytes between two slices' outputs in its high half.
pub const SLICE_ARGUMENT: usize = 0x80;

/// **Where a one-row `Q8_0` or BF16 product reads the stream read's fold** (`kernel-forge`'s
/// `gemm_q8::STREAM_FOLD_ARGUMENT`): the counters (zero: none), the output, its half form and the normed rows, then the
/// fold and the waves a key waits for, then the width and the row groups a key stands for.
pub const STREAM_FOLD_ARGUMENT: usize = 136;
/// The fold that writes `silu` of the `down`-and-inject product's rank columns (`OP_SILU`'s bits).
pub const STREAM_FOLD_SILU: u64 = 1;
/// The fold that writes the branches' gated mean of the `up` product (`OP_MIX`'s bits).
pub const STREAM_FOLD_MIX: u64 = 2;
/// The fold that writes the shared expert's `half(silu(gate) · up)` once its gate and up products both stored a key
/// (`OP_SILU_MUL`'s bits, the down product's flat half).
pub const STREAM_FOLD_SILU_MUL: u64 = 3;
/// The fold that gates the shared expert's down product in place by the shared gate's logit, folded from the router's
/// partials (`OP_SIGMOID_GATE`'s bits over `MoeRouteE256Shared`'s logit).
pub const STREAM_FOLD_GATE: u64 = 4;

/// The most slices a contraction is cut into, as a shift: sixteen.
pub const MOST_SLICES_SHIFT: u32 = 4;

/// **How many slices a plane's contraction is cut into, as a shift: a function of the plane's shape alone**, never of
/// the pass's rows, so a row's bits are the same alone and in any batch (every tile of the `Q8_0` and BF16 products reads
/// the slices word). An interleaved plane of few row groups leaves most of the card idle while a few workgroups walk
/// the whole contraction: Qwen4-35B-A3B's stream planes are 384 rows of 8,192 on twelve workgroups, its shared expert's
/// 512 rows of 2,048 on sixteen. Such a plane is cut until its groups times its slices reach
/// [`SLICED_WORKGROUPS`], each slice at least 512 values, sixteen at most; each slice sums its own steps from zero,
/// writes its own output plane, and the product's consumer adds the planes in ascending order. Zero for every other
/// plane, and for a plane whose products are not asked to cut, which run as they always did.
#[must_use]
pub fn contraction_slices(plane: &Plane) -> u32 {
    if !matches!(plane.kind, Kind::Q8 | Kind::Bf16)
        || plane.group_shift == 0
        || plane.columns < 2_048
    {
        return 0;
    }
    let groups = plane.rows.div_ceil(1 << plane.group_shift);
    let steps = plane.columns / 256;
    let mut shift = 0;
    while shift < MOST_SLICES_SHIFT
        && groups << shift < SLICED_WORKGROUPS
        && plane.columns >> (shift + 1) >= 512
        && steps.is_multiple_of(1 << (shift + 1))
    {
        shift += 1;
    }
    shift
}

/// The workgroups a cut contraction's slices reach at least, where its columns allow: two a compute unit of the R9700.
pub const SLICED_WORKGROUPS: usize = 128;

/// **Cuts `product`'s contraction into `1 << shift` slices**, slice `s` writing its output `s · slice_bytes` past the
/// product's: the grid times the slices (the low bits of a workgroup's identifier name its slice) and the slices word.
pub fn slice_contraction(product: &mut Dispatch, shift: u32, slice_bytes: u32) {
    if shift == 0 {
        return;
    }
    product.workgroups <<= shift;
    product.arguments.push((
        SLICE_ARGUMENT,
        u64::from(shift) | (u64::from(slice_bytes) << 32),
    ));
}

/// **A product of a pass [`pass_width_admitted`] admitted**, for a plan builder that cannot refuse
/// part-way through its pass. A width it did not admit still never reaches the card:
/// `gemm_arguments` and `affine_gemm_arguments` assert the rule before the dispatch exists.
#[must_use]
pub fn matrix_product_admitted(product: Product) -> Dispatch {
    let (_, tokens_per_tile, _) =
        matrix_program(product.plane, product.tokens, product.narrow_long);
    let tiles = token_tiles(product.tokens, tokens_per_tile).unwrap_or(0);
    build_product(product, tiles)
}

/// **[`matrix_product_admitted`] for a product whose rows a tensor-parallel exchange carries**
/// ([`mirrored_program`]).
#[must_use]
pub fn matrix_product_mirrored(product: Product) -> Dispatch {
    let (program, tokens_per_tile, workgroups) = mirrored_program(product.plane, product.tokens);
    let tiles = token_tiles(product.tokens, tokens_per_tile).unwrap_or(0);
    let mut dispatch = build_product(product, tiles);
    dispatch.program = program;
    dispatch.workgroups = workgroups;
    dispatch
}

/// One matrix product as a dispatch, refused when its tokens are not whole tiles ([`token_tiles`]).
pub fn matrix_product(product: Product) -> std::io::Result<Dispatch> {
    let (_, tokens_per_tile, _) =
        matrix_program(product.plane, product.tokens, product.narrow_long);
    let tiles = token_tiles(product.tokens, tokens_per_tile)?;
    Ok(build_product(product, tiles))
}

/// **Rows one workgroup of VoxCPM2's sixteen-token `Q4_K` step product answers**: two row waves of sixteen, each beside
/// the wave that sums the other half of the steps (kernel-forge's `q4k_step::Shape::rows_per_group`).
pub const Q4K_STEP_ROWS_PER_GROUP: usize = 32;

/// **Rows one workgroup of the thirty-two- and sixty-four-token `Q4_K` step products answers**: four row waves of
/// sixteen, which share the tokens' sub-block sums through local memory.
pub const Q4K_STEP_SHARED_ROWS_PER_GROUP: usize = 64;

/// **Columns a `Q4_K` step tile reads a unit**: two 256-column steps (kernel-forge's `q4k_step`), so a plane's columns
/// are a whole, nonzero number of step pairs; VoxCPM2's load refuses any other plane by name.
pub const Q4K_STEP_PAIR_COLUMNS: usize = 512;

/// **The rows one workgroup of a `Q4_K` step program answers.**
#[must_use]
pub const fn q4k_step_rows_per_group(program: Program) -> usize {
    match program {
        Program::Q4kStepGemmF16T16 => Q4K_STEP_ROWS_PER_GROUP,
        _ => Q4K_STEP_SHARED_ROWS_PER_GROUP,
    }
}

/// **VoxCPM2's `Q4_K` step product** (kernel-forge's `q4k_step`, ADR-0071 amendment of 2026-12-18): `output (f32, the
/// plane's rows a token) = activation tile · planeᵀ` over `tokens` tokens of the lane-major tile, written, never added.
/// The scale `d · sc` and the minimum `−dmin · m` stay in single precision, so a weight is the registry's
/// `gguf-q4-k` value exactly; every tile runs a row's sub-blocks in one order, so a row answers the same bits at every
/// width. The engine picks this program by the plane's encoding: [`choose_program`] answers `Q4_K`'s mixed-engine
/// products, which round the scale and the minimum to half.
///
/// # Errors
/// A width that is not 16, 32 or a power of two of 64-token tiles, a plane that is not `Kind::Q4` at 144-byte
/// steps, or rows that are not whole 64-row groups.
pub fn q4k_step_product(
    plane: Plane,
    weights: u64,
    output: u64,
    activation: u64,
    tokens: usize,
) -> std::io::Result<Dispatch> {
    let invalid = |why: String| std::io::Error::new(std::io::ErrorKind::InvalidInput, why);
    if plane.kind != Kind::Q4 || plane.block_bytes != crate::kernels::qwen::GEMM_Q4_BLOCK_BYTES {
        return Err(invalid(format!(
            "a Q4_K step product over a {:?} plane of {}-byte steps",
            plane.kind, plane.block_bytes
        )));
    }
    // (whole workgroups of the widest tile's rows: Muse Glimmer's head of 202,048 rows is whole groups of 64, not 128)
    if !plane.rows.is_multiple_of(Q4K_STEP_SHARED_ROWS_PER_GROUP)
        || !plane.columns.is_multiple_of(Q4K_STEP_PAIR_COLUMNS)
        || plane.columns == 0
    {
        return Err(invalid(format!(
            "a Q4_K step product over {} rows of {} columns: whole 64-row groups of an even count of 256-column steps",
            plane.rows, plane.columns
        )));
    }
    // every tile answers thirty-two rows a workgroup
    let (program, tokens_per_tile) = match tokens {
        16 => (Program::Q4kStepGemmF16T16, 16),
        32 => (Program::Q4kStepGemmF16T32, 32),
        _ => (Program::Q4kStepGemmF16, 64),
    };
    let tiles = token_tiles(tokens, tokens_per_tile)?;
    if tokens == 1 {
        return Err(invalid(
            "a Q4_K step product of one token: the tile is sixteen wide".to_owned(),
        ));
    }
    let arguments = crate::kernels::qwen::gemm_arguments(
        output,
        weights,
        activation,
        plane.rows,
        plane.columns,
        tiles,
        0,
        false,
        plane.group_shift,
    );
    Ok(Dispatch {
        program,
        workgroups: u32::try_from(plane.rows / q4k_step_rows_per_group(program) * tiles)
            .map_err(|_| invalid(format!("{} rows of {tokens} tokens", plane.rows)))?,
        barrier: true,
        arguments,
    })
}

fn build_product(product: Product, tiles: usize) -> Dispatch {
    let Product {
        plane,
        weights,
        scales,
        output,
        activation,
        tokens,
        residual,
        accumulate,
        narrow_long,
    } = product;
    let (program, _, workgroups) = matrix_program(plane, tokens, narrow_long);
    if plane.kind == Kind::Fp8 {
        // **The FP8 products read E4M3 codes under a scale a token**, which the plan's
        // [`fp8_channel_rewrite`](crate::kernels::fp8_channel::rewrite) writes from this product's
        // half-precision activation, named at [`FP8_HALF_ACTIVATION_ARGUMENT`], before the product
        // runs. No residual address: the residual is the accumulate word.
        let _ = (residual, tiles, program, workgroups);
        let fp8 = crate::kernels::fp8_channel::Fp8Plane {
            rows: plane.rows,
            columns: plane.columns,
            weights,
        };
        let mut dispatch = crate::kernels::fp8_channel::product(
            fp8, 0, 0, output, plane.rows, tokens, accumulate, 0, 0,
        )
        .expect("an admitted width over a plane of 128-row groups and 512-column pairs of steps");
        // a share of a record whose scales were packed apart from its codes names them (a row
        // share of a tensor group, TF-P02-139); a whole record's follow its codes
        if scales != 0 {
            dispatch
                .arguments
                .push((crate::kernels::fp8_channel::ROW_SCALES_WORD, scales));
        }
        dispatch
            .arguments
            .push((FP8_HALF_ACTIVATION_ARGUMENT, activation));
        return dispatch;
    }
    if let Kind::Affine(layout) = plane.kind {
        // **The affine products take their own block**: the steps a row holds, the token groups as
        // a shift and a mask, the row interleave and the group. They neither accumulate nor
        // normalize — `fuses_residual` and `publishes` answer no for them — so none of the words
        // `gemm_arguments` adds for that is theirs.
        return Dispatch {
            program,
            workgroups,
            barrier: true,
            arguments: affine_gemm_arguments(
                output,
                weights,
                activation,
                plane.rows,
                plane.columns,
                tiles,
                layout,
            ),
        };
    }
    let row_major = plane.group_shift == 0;
    let superblocks = plane.columns / 256;
    let mut arguments = if tokens == 1
        && row_major
        && !matches!(
            plane.kind,
            Kind::Nvfp4 | Kind::Mxfp4 | Kind::Bf16 | Kind::Q40 | Kind::F16
        ) {
        // The row-major matrix-vector product reads a row stride where the tiled products read a
        // row count, and takes its residual as an address rather than as a flag.
        vec![
            (0, output),
            (8, weights),
            (16, activation),
            (24, superblocks as u64),
            (28, (superblocks * plane.block_bytes) as u64),
            (32, residual),
        ]
    } else {
        gemm_arguments(
            output,
            weights,
            activation,
            plane.rows,
            plane.columns,
            tiles,
            scales,
            accumulate,
            plane.group_shift,
        )
    };
    if matches!(plane.kind, Kind::Nvfp4 | Kind::Mxfp4) {
        // `S`: the tensor's scale times `2^14`, a power-of-two scaling and so exact in single
        // precision. The product multiplies each E4M3 group scale by it and its codes carry the
        // `2^-14` back; see `kernel-forge`'s `gemm_nvfp4`.
        arguments.push((
            GEMM_TENSOR_SCALE_ARGUMENT,
            u64::from((plane.tensor_scale * NVFP4_CODE_SHIFT).to_bits()),
        ));
    }
    if plane.kind == Kind::Mxfp4 || program == Program::Nvfp4GemmF16T256 {
        // a sum that is not cut, unless `cut_sum` says otherwise
        arguments.push((crate::kernels::qwen::GEMM_MXFP4_SPLIT_ARGUMENT, 0));
    }
    if matches!(plane.kind, Kind::Q40 | Kind::Q8) {
        // **no rows mirrored, unless a pair's split says otherwise** (the pair scaling series of 2026-12-12,
        // `schedule::tensor::mirror_partial`): the word's high half is the mirror's tokens, and the argument arena is
        // reused, so a product that mirrors nothing writes zero tokens, never a slot's stale address and count
        arguments.push((crate::kernels::qwen::GEMM_MXFP4_SPLIT_ARGUMENT, 0));
    }
    Dispatch {
        program,
        workgroups,
        barrier: true,
        arguments,
    }
}

/// **The canonical depth the MXFP4 products cut their contraction sums at** (ADR-0049 ruling O1,
/// slice S24-3): [`tenta_tensor_parallel::partition::CANONICAL_DEPTH`].
#[must_use]
pub const fn canonical_depth() -> u32 {
    tenta_tensor_parallel::partition::CANONICAL_DEPTH
}

/// **The depth the attention output projection is cut at on a card that projects every head**: the
/// canonical depth when it is two or more, else zero. A pair projects the gathered heads whole on
/// each card (no contraction split), so the projection is first split by its contraction past a
/// pair, by key heads (ADR-0049 S24-7) — and the smallest such group a depth aligns is four, which
/// depth two first holds. At depth one this keeps S9's answers, which never cut it.
#[must_use]
pub fn attention_output_depth() -> u32 {
    let depth = canonical_depth();
    if depth >= 2 { depth } else { 0 }
}

/// **The word that tells an MXFP4 product the canonical pieces of its rows' sums**, from the steps
/// of each piece in order (`tenta_tensor_parallel::partition::canonical_pieces`): zero for one
/// piece, else the shorter piece's steps, the mask of the pieces one step longer and the count's
/// power of two (`kernel-forge`'s `gemm_mxfp4::SPLIT_ARGUMENT`).
///
/// # Errors
///
/// Refused, by name, for pieces the programs cannot walk: none, a count that is not a power of two
/// or is past `2^GEMM_MXFP4_CUT_LEVELS`, an empty piece, pieces that differ by more than one step,
/// or a piece longer than the word holds.
pub fn cut_word(pieces: &[usize]) -> std::io::Result<u64> {
    let refused = |what: String| std::io::Error::new(std::io::ErrorKind::InvalidInput, what);
    let levels = crate::kernels::qwen::GEMM_MXFP4_CUT_LEVELS;
    if pieces.len() == 1 {
        return Ok(0);
    }
    if !pieces.len().is_power_of_two() || pieces.len() > 1 << levels {
        return Err(refused(format!(
            "an MXFP4 product cuts its sum into a power of two of at most {} pieces, not {}",
            1_usize << levels,
            pieces.len()
        )));
    }
    let short = pieces.iter().copied().min().unwrap_or(0);
    if short == 0 || short > 0xffff || pieces.iter().any(|piece| *piece > short + 1) {
        return Err(refused(format!(
            "the canonical pieces {pieces:?} are not pieces of one or two lengths an MXFP4 product              walks"
        )));
    }
    let mask = pieces
        .iter()
        .enumerate()
        .filter(|(_, piece)| **piece > short)
        .fold(0_u64, |mask, (index, _)| mask | 1 << index);
    Ok(short as u64 | mask << 16 | u64::from(pieces.len().trailing_zeros()) << 24)
}

/// The steps a cut word names, and its pieces' count as a power of two.
const fn cut_steps(word: u64) -> (usize, u32) {
    let short = (word & 0xffff) as usize;
    let mask = (word >> 16) & 0xff;
    let held = ((word >> 24) & 0xf) as u32;
    if word & 0xffff_ffff == 0 {
        return (0, 0);
    }
    let pieces = 1_usize << held;
    let longer = (mask & ((1 << pieces) - 1)).count_ones() as usize;
    (short * pieces + longer, held)
}

/// **The word of a share of a contraction**: the canonical pieces of steps `share` of a
/// contraction of `steps` at `depth`.
///
/// # Errors
///
/// As [`tenta_tensor_parallel::partition::canonical_pieces`] and [`cut_word`].
pub fn canonical_word(
    steps: usize,
    share: &std::ops::Range<usize>,
    depth: u32,
) -> std::io::Result<u64> {
    let pieces = tenta_tensor_parallel::partition::canonical_pieces(steps, share, depth).map_err(
        |error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error.to_string()),
    )?;
    cut_word(&pieces)
}

/// **Where a tiled MXFP4 product keeps levels one and two of a cut sum** (ADR-0049 slice S24-3):
/// two buffers of `bytes` each that nothing reads while the product runs — the feed-forward's two
/// rows, which only its gated activation reads. Zero addresses for none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CutLevels {
    pub one: u64,
    pub two: u64,
    pub bytes: u64,
}

/// The tokens one tile of a tiled MXFP4 product covers, `None` for a pipelined one (which keeps its
/// levels in the group segment) and for every other program.
const fn tiled_tokens(program: Program) -> Option<usize> {
    match program {
        Program::Mxfp4GemmF16T32 => Some(GEMM_NARROW_TOKENS_PER_TILE),
        Program::Mxfp4GemmF16 => Some(GEMM_MXFP4_TOKENS_PER_TILE),
        Program::Mxfp4GemmF16T256 => Some(GEMM_MXFP4_SHARED_TOKENS_PER_TILE),
        Program::Mxfp4GemmF16T64 => Some(GEMM_MXFP4_TOKENS_PER_TILE),
        Program::Mxfp4GemmF16T48 => Some(48),
        _ => None,
    }
}

/// **The product over the first 48 tokens of a wide product's tile of 64**, `None` for a program that has none: the
/// same workgroups of 128 rows over the same steps in the same order, with a quarter of the matrix instructions fewer
/// and the bits of every row the wide product's (`q4_0_product_device_tests`, `examples/mxfp4-ops.rs`). A pass is as
/// wide as a power of two of its rows ([`batch_width`]), so 33 to 48 rows would otherwise compute sixteen rows and more
/// that nobody asked for. It carries one token tile and no more: its tiles do not lie end to end.
/// `Q8_0`'s wide tile is 128 tokens, so a pass of 64 already runs its narrow one twice.
pub(crate) const fn over_forty_eight_tokens(program: Program) -> Option<Program> {
    match program {
        Program::Mxfp4GemmF16 => Some(Program::Mxfp4GemmF16T48),
        Program::Q4GemmF16 => Some(Program::Q4GemmF16T48),
        Program::Q40GemmF16 => Some(Program::Q40GemmF16T48),
        Program::Q5GemmF16 => Some(Program::Q5GemmF16T48),
        Program::Q6GemmF16 => Some(Program::Q6GemmF16T48),
        _ => None,
    }
}

/// **Leaves the padding of a pass of 33 to 48 real rows uncomputed** (TF-P02-101): the wide product of one tile of 64
/// tokens becomes [`over_forty_eight_tokens`]'s, with its grid and its arguments; any other dispatch and any other count
/// of rows is left as it is. Rows 48 to 63 of the output keep what they held: they are padding, which no row of the pass
/// reads.
pub(crate) fn narrow_to_live_rows(dispatch: &mut Dispatch, live: usize) {
    if live <= 32 || live > 48 {
        return;
    }
    // (the last word written at an argument is the one the program reads; a block without the tiles' mask is no
    // product of this table's)
    let one_tile = dispatch
        .arguments
        .iter()
        .rev()
        .find(|(at, _)| *at == 36)
        .is_some_and(|(_, mask)| *mask == 0);
    if one_tile && let Some(narrow) = over_forty_eight_tokens(dispatch.program) {
        dispatch.program = narrow;
    }
}

/// **Tells an MXFP4 product the canonical pieces of its rows' sums** (TF-P02-095 S9, ADR-0049 slice
/// S24-3): the cut word in the split word's low half (its high half, the mirror's tokens, kept),
/// and where a tiled program keeps levels one and two when it holds four pieces or more. A product
/// of another encoding has no cut and is left as it is.
///
/// # Errors
///
/// Refused, by name, when the word names other steps than the product walks (the rule that cut the
/// share and the plane the product reads disagree), or a tiled program holding four pieces or more
/// has no level buffers as large as its output.
pub fn cut(
    dispatch: &mut Dispatch,
    plane: &Plane,
    word: u64,
    levels: CutLevels,
) -> std::io::Result<()> {
    use crate::kernels::qwen::{
        GEMM_MXFP4_CUT_LEVEL_ONE_ARGUMENT, GEMM_MXFP4_CUT_LEVEL_TWO_ARGUMENT,
        GEMM_MXFP4_SPLIT_ARGUMENT,
    };
    let refused = |what: String| std::io::Error::new(std::io::ErrorKind::InvalidInput, what);
    if plane.kind != Kind::Mxfp4 || word & 0xffff_ffff == 0 {
        return Ok(());
    }
    let (named, held) = cut_steps(word);
    let walked = plane.columns / 256;
    if named != walked {
        return Err(refused(format!(
            "the canonical cut names {named} steps and the MXFP4 product walks {walked}"
        )));
    }
    let argument = |dispatch: &Dispatch, offset: usize| {
        dispatch
            .arguments
            .iter()
            .rev()
            .find(|(at, _)| *at == offset)
            .map_or(0, |(_, value)| *value)
    };
    // **The streamed products keep piece five's pair sum in level zero's rows** (TF-P02-131), the
    // output unless the host names cut rows: an accumulating product of eight pieces would write
    // it over the residual it adds, so it is refused without them
    if matches!(
        dispatch.program,
        Program::Mxfp4GemmF16T32 | Program::Mxfp4GemmF16T64
    ) && held >= 3
        && argument(
            dispatch,
            crate::kernels::qwen::GEMM_MXFP4_ACCUMULATE_ARGUMENT,
        ) != 0
        && argument(dispatch, crate::kernels::qwen::GEMM_MXFP4_CUT_ROWS_ARGUMENT) == 0
    {
        return Err(refused(
            "an accumulating streamed product of eight pieces keeps a pair sum in its output and \
             was given no cut rows"
                .to_owned(),
        ));
    }
    if let Some(tile) = tiled_tokens(dispatch.program).filter(|_| held >= 2) {
        let tokens = (argument(dispatch, 36) as usize + 1) * tile;
        let extent = (tokens * plane.rows * 4) as u64;
        if levels.one == 0 || levels.two == 0 || levels.bytes < extent {
            return Err(refused(format!(
                "a cut sum of {} pieces keeps two levels of {extent} bytes and was given {levels:?}",
                1_usize << held
            )));
        }
        dispatch
            .arguments
            .push((GEMM_MXFP4_CUT_LEVEL_ONE_ARGUMENT, levels.one));
        dispatch
            .arguments
            .push((GEMM_MXFP4_CUT_LEVEL_TWO_ARGUMENT, levels.two));
    }
    let mut set = false;
    for (offset, value) in dispatch.arguments.iter_mut().rev() {
        if *offset == GEMM_MXFP4_SPLIT_ARGUMENT {
            *value = (*value & !0xffff_ffff) | (word & 0xffff_ffff);
            set = true;
            break;
        }
    }
    if !set {
        dispatch
            .arguments
            .push((GEMM_MXFP4_SPLIT_ARGUMENT, word & 0xffff_ffff));
    }
    Ok(())
}

/// **Cuts the sum of every row of an MXFP4 product a card answers alone into its canonical pieces**
/// (TF-P02-095 S9, ADR-0049 slice S24-3): at `depth` three the eight leaves `floor(i·S/8)`, each
/// summed from zero, combined `((P0 + P1) + (P2 + P3)) + ((P4 + P5) + (P6 + P7))`. That is exactly
/// what a group of 2, 4 or 8 cards answers for a product it splits by its contraction (each card's
/// leaves combined alike, the rank tree over the cards repeating the upper levels), so a card on
/// its own and those groups answer the same bits. Depth one is S9's two halves.
///
/// # Errors
///
/// As [`canonical_word`] and [`cut`].
pub fn cut_sum(
    dispatch: &mut Dispatch,
    plane: &Plane,
    depth: u32,
    levels: CutLevels,
) -> std::io::Result<()> {
    let steps = plane.columns / 256;
    if plane.kind != Kind::Mxfp4 || steps == 0 {
        return Ok(());
    }
    cut(
        dispatch,
        plane,
        canonical_word(steps, &(0..steps), depth)?,
        levels,
    )
}

/// `2^14`: what an NVFP4 product's E2M1 code is short of its value when its bits are read as a
/// half-precision number, and what the host multiplies the tensor scale by to make up for it.
pub const NVFP4_CODE_SHIFT: f32 = 16_384.0;

/// **Where an FP8 product names the half-precision activation it was planned over** (TF-P02-139),
/// past every word the program reads: the plan's FP8 rewrite quantizes it into the E4M3 tile the
/// product reads at `0x10` and clears the word, so a product that still names one has not been
/// rewritten (and must not run).
pub const FP8_HALF_ACTIVATION_ARGUMENT: usize = 0xb0;

/// **The 256-token MXFP4 product a prompt pass runs**, which the W4A8 prototype replaces
/// (TF-P02-095 S14, `schedule::w4a8_rewrite`).
pub(crate) const MXFP4_PROMPT_PRODUCT: Program = Program::Mxfp4GemmF16T256;

/// Where the W4A8 product reads its token scales, the rows' reference exponents and its mode
/// (`kernel-forge`'s `mxfp4_w4a8`).
const W4A8_TOKEN_SCALES_ARGUMENT: usize = 0x38;
const W4A8_REFERENCES_ARGUMENT: usize = 0x40;
const W4A8_MODE_ARGUMENT: usize = 0x48;
/// Where the narrow W4A8 products read whether they add into the output (`mxfp4_w4a8::ACCUMULATE_ARGUMENT`),
/// and the tokens of a tile the output holds (`STORED_TOKENS_ARGUMENT`, TF-P02-104 S2-4).
const W4A8_ACCUMULATE_ARGUMENT: usize = 0x50;
const W4A8_STORED_TOKENS_ARGUMENT: usize = 0x98;

fn argument_of(dispatch: &Dispatch, offset: usize) -> u64 {
    dispatch
        .arguments
        .iter()
        .rev()
        .find(|(at, _)| *at == offset)
        .map_or(0, |(_, value)| *value)
}

/// **The rows of the 256-token MXFP4 product `half`**, when the W4A8 product (TF-P02-095 S17) can
/// take its place: 128 rows a workgroup, so a plane of another height keeps the exact product.
/// The rows are the grid's — 32 a workgroup of every token tile — and not the output row stride
/// at `28`, which a tensor-parallel shard writes into a wider row with.
#[must_use]
pub fn w4a8_rows(half: &Dispatch) -> Option<usize> {
    let tiles = usize::try_from(argument_of(half, 36)).ok()? + 1;
    let rows = half.workgroups as usize / tiles * GEMM_MXFP4_SHARED_ROWS_PER_GROUP;
    (half.program == MXFP4_PROMPT_PRODUCT
        && half.workgroups as usize == rows / GEMM_MXFP4_SHARED_ROWS_PER_GROUP * tiles
        && rows > 0
        && rows.is_multiple_of(GEMM_MXFP4_W4A8_ROWS_PER_GROUP))
    .then_some(rows)
}

/// **The W4A8 product in place of the 256-token product `half`** (TF-P02-095 S17): the same plane,
/// output and token tiles, the eight-bit activation tile `narrow` under the token `scales`, and the
/// plane's reference exponents at `references` (written by [`w4a8_references`]).
#[must_use]
pub fn w4a8_product(
    half: &Dispatch,
    narrow: u64,
    scales: u64,
    references: u64,
) -> Option<Dispatch> {
    let rows = w4a8_rows(half)?;
    let tiles = usize::try_from(argument_of(half, 36)).ok()? + 1;
    let mut dispatch = half.clone();
    dispatch.program = Program::Mxfp4W4a8T256;
    dispatch.workgroups = u32::try_from(rows / GEMM_MXFP4_W4A8_ROWS_PER_GROUP * tiles).ok()?;
    // **The W4A8 product sums its contraction uncut** (it reads no cut word), so the level buffers
    // of a cut sum (ADR-0049 S24-3) go: they would name the feed-forward's rows, which a fold that
    // asks whether anything still reads them (`schedule::fold_w4a8_glu`) must not find, and the
    // gated mode reads its own words at those two offsets.
    dispatch.arguments.retain(|(at, _)| {
        *at != crate::kernels::qwen::GEMM_MXFP4_CUT_LEVEL_ONE_ARGUMENT
            && *at != crate::kernels::qwen::GEMM_MXFP4_CUT_LEVEL_TWO_ARGUMENT
    });
    for (at, word) in &mut dispatch.arguments {
        if *at == 16 {
            *word = narrow;
        }
    }
    dispatch.arguments.extend([
        (W4A8_TOKEN_SCALES_ARGUMENT, scales),
        (W4A8_REFERENCES_ARGUMENT, references),
        (W4A8_MODE_ARGUMENT, 0),
    ]);
    Some(dispatch)
}

/// **The dispatch that writes the reference exponents of `half`'s plane**, one byte a row at
/// `references`: the W4A8 product's mode 1, one workgroup a 128 rows. A plane needs it once.
#[must_use]
pub fn w4a8_references(half: &Dispatch, references: u64) -> Option<Dispatch> {
    let rows = w4a8_rows(half)?;
    // Only the words mode 1 reads, so the write names no buffer of the product it stands before:
    // a later fold that asks whether anything still reads a product's output must not find it.
    Some(Dispatch {
        program: Program::Mxfp4W4a8T256,
        workgroups: u32::try_from(rows / GEMM_MXFP4_W4A8_ROWS_PER_GROUP).ok()?,
        barrier: true,
        arguments: vec![
            (8, argument_of(half, 8)),
            (24, argument_of(half, 24) | (argument_of(half, 28) << 32)),
            (32, 0),
            (W4A8_REFERENCES_ARGUMENT, references),
            (W4A8_MODE_ARGUMENT, 1),
            (120, argument_of(half, 120)),
        ],
    })
}

/// **The MXFP4 planes a step or verify pass keeps on the checkpoint's activations** (TF-P02-104 S2-4,
/// the `decode-activation` FP8 option): planes of [`W4A8_KEPT_ROWS`] rows keep the checkpoint's MXFP4
/// activations and the half-precision product at every width, and every other plane takes the narrow
/// W4A8 product at every width. The family is the plane's, never the row count's, so a row's bits are
/// the same alone and in any batch. Owner decision of 2026-11-10: the 512-row `attn_k` and `attn_v`
/// planes of the full-attention layers (1,024 rows on one card) stay W4A4, where the half-precision
/// product is faster at 1 to 64 rows (S2-3 window `a49-w4a8-narrow2`); every wider plane of Qwen 3.8
/// 27B has at least 3,072 rows. The small `ssm_alpha` and `ssm_beta` planes (48 rows a card of the
/// pair, 96 on one card) take W4A8: one card's single step multiplies them in one product with
/// `attn_qkv` and `attn_gate` (one plane of 16,576 rows), which a batched step multiplies apart.
pub const W4A8_KEPT_ROWS: std::ops::Range<usize> = 512..2_048;

/// **The bytes a dispatch's argument block holds**, each argument written in turn as eight
/// little-endian bytes, the way the runner writes it: a later argument overwrites an earlier one where
/// they overlap. Arguments past the block are left out (the runner refuses them).
fn argument_block(dispatch: &Dispatch) -> [u8; crate::kernels::program::KERNARG_BLOCK] {
    let mut block = [0_u8; crate::kernels::program::KERNARG_BLOCK];
    for (offset, value) in &dispatch.arguments {
        if let Some(bytes) = block.get_mut(*offset..*offset + 8) {
            bytes.copy_from_slice(&value.to_le_bytes());
        }
    }
    block
}

fn block_word(block: &[u8], offset: usize) -> u64 {
    u64::from(u32::from_le_bytes([
        block[offset],
        block[offset + 1],
        block[offset + 2],
        block[offset + 3],
    ]))
}

fn block_address(block: &[u8], offset: usize) -> u64 {
    block_word(block, offset) | block_word(block, offset + 4) << 32
}

/// **The tokens and the plane rows of a step's or verify pass's half-precision MXFP4 product**, read
/// from its program and grid: the single step's form answers groups of 32 rows, the tiled forms their
/// row groups over their token tiles. `None` for every other program, and for a grid that is not whole
/// token tiles.
#[must_use]
pub fn decode_mxfp4_extent(half: &Dispatch) -> Option<(usize, usize)> {
    let (tokens_a_tile, rows_a_group) = match half.program {
        Program::Mxfp4GemmF16T1 => (1, crate::kernels::resident::INTERLEAVE),
        Program::Mxfp4GemmF16T16 => (GEMM_MICRO_TOKENS_PER_TILE, GEMM_MXFP4_MICRO_ROWS_PER_GROUP),
        Program::Mxfp4GemmF16T32 => (
            GEMM_NARROW_TOKENS_PER_TILE,
            GEMM_MXFP4_STREAMED_ROWS_PER_GROUP,
        ),
        Program::Mxfp4GemmF16T64 => (
            GEMM_MXFP4_TOKENS_PER_TILE,
            GEMM_MXFP4_STREAMED_ROWS_PER_GROUP,
        ),
        Program::Mxfp4GemmF16 | Program::Mxfp4GemmF16T48 => {
            (GEMM_MXFP4_TOKENS_PER_TILE, GEMM_MXFP4_ROWS_PER_GROUP)
        }
        _ => return None,
    };
    let block = argument_block(half);
    let tiles = if tokens_a_tile == 1 {
        1
    } else {
        usize::try_from(block_word(&block, 36)).ok()? + 1
    };
    let workgroups = half.workgroups as usize;
    (workgroups > 0 && workgroups.is_multiple_of(tiles))
        .then(|| (tokens_a_tile * tiles, workgroups / tiles * rows_a_group))
}

/// **The narrow W4A8 product that answers `tokens` tokens of a plane of `rows` rows**, its rows a
/// workgroup and tokens a tile (`kernel-forge`'s `mxfp4_w4a8::write_narrow`): one row is token zero of
/// a sixteen-token tile; 16 tokens the 32-row shape; 32 the 64-row one over two tiles; 64 and more the
/// 64-row by 64-token one (window `a49-w4a8-narrow2`'s fastest at each width). Every shape answers a
/// row the same bits, so the choice by width moves none. `None` for a plane whose rows no shape covers.
#[must_use]
pub fn narrow_w4a8_shape(tokens: usize, rows: usize) -> Option<(Program, usize, usize)> {
    use crate::kernels::qwen::{
        GEMM_MXFP4_W4A8_R32_ROWS_PER_GROUP as R32, GEMM_MXFP4_W4A8_R64_ROWS_PER_GROUP as R64,
        GEMM_MXFP4_W4A8_T16_TOKENS_PER_TILE as T16, GEMM_MXFP4_W4A8_T64_TOKENS_PER_TILE as T64,
    };
    let tokens = tokens.max(T16);
    if !tokens.is_power_of_two() || rows == 0 {
        return None;
    }
    if tokens >= T64 && rows.is_multiple_of(R64) {
        Some((Program::Mxfp4W4a8R64T64, R64, T64))
    } else if tokens == 2 * T16 && rows.is_multiple_of(R64) {
        Some((Program::Mxfp4W4a8R64T16, R64, T16))
    } else if rows.is_multiple_of(R32) {
        Some((Program::Mxfp4W4a8R32T16, R32, T16))
    } else {
        None
    }
}

/// **Whether a step's or verify pass's half-precision MXFP4 product `half` is answered by a narrow
/// W4A8 product under the `decode-activation` FP8 option**, and its plane's rows: a plane whose rows
/// [`W4A8_KEPT_ROWS`] does not hold and a narrow shape covers, an even number of 256-value steps (the
/// narrow products' ring), and no compressed exchange (`fp8-exchange`, whose E4M3 partial only the
/// half-precision sixteen-token product writes). Each condition is the plane's or the composition's,
/// never the width's.
#[must_use]
pub fn narrow_w4a8_rows(half: &Dispatch) -> Option<usize> {
    let (tokens, rows) = decode_mxfp4_extent(half)?;
    let block = argument_block(half);
    let steps = block_word(&block, 24);
    (!W4A8_KEPT_ROWS.contains(&rows)
        && steps > 0
        && steps.is_multiple_of(2)
        && block_address(&block, crate::kernels::qwen::GEMM_MXFP4_EXCHANGE_ARGUMENT) == 0
        && narrow_w4a8_shape(tokens, rows).is_some())
    .then_some(rows)
}

/// **The narrow W4A8 product in place of the step's or verify pass's half-precision MXFP4 product
/// `half`** (TF-P02-104 S2-4): the same plane, output, row stride, accumulation and mirror (its BF16
/// bit included), the E4M3 tile `codes` under the token `scales` the codes form of `Fp8QuantizeHalf`
/// wrote, and the plane's reference exponents at `references` ([`narrow_w4a8_references`]). A single
/// step's product holds one token. The cut of a sum (ADR-0049 S24-3) is not carried: the W4A8 products
/// sum their contraction uncut, as the prompt W4A8 product does.
#[must_use]
pub fn narrow_w4a8_product(
    half: &Dispatch,
    codes: u64,
    scales: u64,
    references: u64,
) -> Option<Dispatch> {
    let rows = narrow_w4a8_rows(half)?;
    let (tokens, _) = decode_mxfp4_extent(half)?;
    let (program, rows_a_group, tokens_a_tile) = narrow_w4a8_shape(tokens, rows)?;
    let tiles = tokens.max(tokens_a_tile) / tokens_a_tile;
    let block = argument_block(half);
    let mirror = block_address(&block, crate::kernels::qwen::GEMM_MXFP4_MIRROR_ARGUMENT);
    let mirror_rows = if mirror == 0 {
        0
    } else {
        block_word(
            &block,
            crate::kernels::qwen::GEMM_MXFP4_MIRROR_ROWS_ARGUMENT,
        )
    };
    Some(Dispatch {
        program,
        barrier: half.barrier,
        workgroups: u32::try_from(rows / rows_a_group * tiles).ok()?,
        arguments: vec![
            (0, block_address(&block, 0)),
            (8, block_address(&block, 8)),
            (16, codes),
            (24, block_word(&block, 24)),
            (28, block_word(&block, 28)),
            (32, u64::from(tiles.trailing_zeros())),
            (36, (tiles - 1) as u64),
            (W4A8_TOKEN_SCALES_ARGUMENT, scales),
            (W4A8_REFERENCES_ARGUMENT, references),
            (W4A8_MODE_ARGUMENT, 0),
            (
                W4A8_ACCUMULATE_ARGUMENT,
                block_word(&block, crate::kernels::qwen::GEMM_MXFP4_ACCUMULATE_ARGUMENT),
            ),
            (
                crate::kernels::qwen::GEMM_MXFP4_SPLIT_ARGUMENT,
                mirror_rows << 32,
            ),
            (crate::kernels::qwen::GEMM_MXFP4_MIRROR_ARGUMENT, mirror),
            (120, block_word(&block, 120)),
            (W4A8_STORED_TOKENS_ARGUMENT, u64::from(tokens == 1)),
        ],
    })
}

/// **The dispatch that writes the reference exponents of `half`'s plane for the narrow W4A8
/// products**, one byte a row at `references`: a narrow product's mode 1 over the plane's rows, which
/// writes what the prompt product's mode 1 writes. A plane needs it once.
#[must_use]
pub fn narrow_w4a8_references(half: &Dispatch, references: u64) -> Option<Dispatch> {
    let rows = narrow_w4a8_rows(half)?;
    let (program, rows_a_group, _) = narrow_w4a8_shape(1, rows)?;
    let block = argument_block(half);
    // only the words mode 1 reads, so the write names no buffer of the product it stands before
    Some(Dispatch {
        program,
        barrier: true,
        workgroups: u32::try_from(rows / rows_a_group).ok()?,
        arguments: vec![
            (8, block_address(&block, 8)),
            (24, block_word(&block, 24)),
            (32, 0),
            (W4A8_REFERENCES_ARGUMENT, references),
            (W4A8_MODE_ARGUMENT, 1),
            (120, block_word(&block, 120)),
        ],
    })
}

/// Whether `program` is an MXFP4 product, every one of which reads its activation tile at the same
/// argument (TF-P02-095 S14, `schedule::w4a8_rewrite`).
pub(crate) const fn reads_mxfp4_activation(program: Program) -> bool {
    matches!(
        program,
        Program::Mxfp4GemmF16
            | Program::Mxfp4GemmF16T1
            | Program::Mxfp4GemmF16T16
            | Program::Mxfp4GemmF16T32
            | Program::Mxfp4GemmF16T256
            | Program::Mxfp4GemmF16T64
            | Program::Mxfp4GemmF16T48
    )
}

#[cfg(test)]
mod tests {
    use super::{ROW_MAJOR_GEMV_ROWS, matrix_program};

    /// **A contraction is cut by the plane's shape alone**: Qwen4-35B-A3B's stream planes (384 rows of 8,192, `Q8_0` and
    /// BF16, interleaved) in sixteen slices of 512, its 256-row final read too; a wide plane, a short contraction, a
    /// row-major plane and any other encoding not at all; the cut grid is the plain grid times the slices, with the
    /// slices word. **Mutation caught:** a rule that reads the pass's rows, or a grid left uncut.
    #[test]
    fn a_contraction_is_cut_by_the_planes_shape_alone() {
        use super::{SLICE_ARGUMENT, contraction_slices, slice_contraction};
        use crate::kernels::resident::{Kind, row_major};
        let interleaved = |rows, columns, kind| {
            let mut plane = row_major(0, rows, columns, kind);
            plane.group_shift = 5;
            plane
        };
        assert_eq!(contraction_slices(&interleaved(384, 8_192, Kind::Q8)), 4);
        assert_eq!(contraction_slices(&interleaved(384, 8_192, Kind::Bf16)), 4);
        assert_eq!(contraction_slices(&interleaved(256, 8_192, Kind::Bf16)), 4);
        assert_eq!(contraction_slices(&interleaved(256, 4_096, Kind::Q8)), 3);
        assert_eq!(contraction_slices(&interleaved(1_024, 8_192, Kind::Q8)), 2);
        assert_eq!(contraction_slices(&interleaved(384, 2_048, Kind::Q8)), 2);
        assert_eq!(contraction_slices(&interleaved(512, 2_048, Kind::Q8)), 2);
        assert_eq!(contraction_slices(&interleaved(2_048, 4_096, Kind::Q8)), 1);
        assert_eq!(contraction_slices(&interleaved(4_096, 4_096, Kind::Q8)), 0);
        assert_eq!(contraction_slices(&interleaved(384, 1_024, Kind::Q8)), 0);
        assert_eq!(contraction_slices(&interleaved(384, 8_192, Kind::Q4)), 0);
        assert_eq!(contraction_slices(&row_major(0, 384, 8_192, Kind::Q8)), 0);
        let plane = interleaved(384, 8_192, Kind::Q8);
        for tokens in [1, 16, 32, 64, 128, 256] {
            let mut product = super::matrix_product_admitted(super::Product {
                plane,
                weights: 0x1000,
                scales: 0,
                output: 0x3000,
                activation: 0x4000,
                tokens,
                residual: 0,
                accumulate: false,
                narrow_long: false,
            });
            let plain = product.workgroups;
            slice_contraction(&mut product, contraction_slices(&plane), 4_096);
            assert_eq!(product.workgroups, plain * 16, "a pass of {tokens}");
            assert_eq!(
                product.arguments.last(),
                Some(&(SLICE_ARGUMENT, 4 | (4_096 << 32))),
                "a pass of {tokens}"
            );
        }
    }

    /// **An MXFP4 product of seventeen to thirty-two tokens is the pipelined sixteen-token tile over
    /// two token tiles** (TF-P02-095 S20; TF-P02-131 measured the streamed 32-token tile no faster in
    /// a verify pass), sixteen tokens its own tile, and wider passes keep their tiles. **Mutation
    /// caught:** the streamed tile for thirty-two tokens, or a grid of one token tile.
    #[test]
    fn thirty_two_mxfp4_tokens_run_the_pipelined_tile_twice() {
        use crate::kernels::program::Program;
        use crate::kernels::qwen::GEMM_MXFP4_MICRO_ROWS_PER_GROUP;
        use crate::kernels::resident::{Kind, row_major};
        let mut plane = row_major(0, 5_120, 5_120, Kind::Mxfp4);
        plane.group_shift = 5;
        let groups = (5_120 / GEMM_MXFP4_MICRO_ROWS_PER_GROUP) as u32;
        assert_eq!(
            matrix_program(plane, 16, false),
            (Program::Mxfp4GemmF16T16, 16, groups)
        );
        assert_eq!(
            matrix_program(plane, 32, false),
            (Program::Mxfp4GemmF16T16, 16, 2 * groups)
        );
        assert_ne!(matrix_program(plane, 64, false).0, Program::Mxfp4GemmF16T16);
    }

    /// **An MXFP4 product of 33 to 64 tokens streams its weights once over a plane of at least
    /// [`super::STREAMED_MIN_ROWS`] rows, and takes the sixteen-token tile over its four token
    /// tiles on a smaller one or when an exchange carries its rows** (TF-P02-131). Every width at a boundary is
    /// listed: 32 and 33, 64 and 65, and the plane one row group under the bound.
    ///
    /// **Mutation caught:** the row bound moved (`>`, `2_016`, `2_080`), the streamed tile
    /// answering 32 or 65 tokens, the grid counted in another workgroup's rows, or an exchanged
    /// product taking the streamed tile.
    #[test]
    fn a_batch_of_thirty_three_to_sixty_four_mxfp4_tokens_takes_the_tile_its_plane_wants() {
        use super::{STREAMED_MIN_ROWS, mirrored_program};
        use crate::kernels::program::Program;
        use crate::kernels::qwen::{
            GEMM_MXFP4_MICRO_ROWS_PER_GROUP, GEMM_MXFP4_STREAMED_ROWS_PER_GROUP,
        };
        use crate::kernels::resident::{Kind, row_major};
        // `ffn_down`-like, `ffn_gate`-like, a pair card's `attn_k`, and the planes at the bound
        let down = row_major(0, 5_120, 17_408, Kind::Mxfp4);
        let gate = row_major(0, 17_408, 5_120, Kind::Mxfp4);
        let keys = row_major(0, 512, 5_120, Kind::Mxfp4);
        let edge = row_major(0, STREAMED_MIN_ROWS, 5_120, Kind::Mxfp4);
        let under = row_major(0, STREAMED_MIN_ROWS - 32, 5_120, Kind::Mxfp4);
        let streamed = |plane: super::Plane| {
            (
                Program::Mxfp4GemmF16T64,
                64,
                (plane.rows / GEMM_MXFP4_STREAMED_ROWS_PER_GROUP) as u32,
            )
        };
        let tiles = |plane: super::Plane| {
            (
                Program::Mxfp4GemmF16T16,
                16,
                (plane.rows / GEMM_MXFP4_MICRO_ROWS_PER_GROUP * 4) as u32,
            )
        };
        for (plane, chosen) in [
            (down, streamed(down)),
            (gate, streamed(gate)),
            (edge, streamed(edge)),
            (keys, tiles(keys)),
            (under, tiles(under)),
        ] {
            assert_eq!(matrix_program(plane, 64, false), chosen, "{plane:?}");
            // an exchanged product keeps the sixteen-token tile whatever its plane
            assert_eq!(mirrored_program(plane, 64), tiles(plane), "{plane:?}");
            // the program alone is the same from 33 tokens up
            assert_eq!(matrix_program(plane, 33, false).0, chosen.0, "{plane:?}");
            assert_eq!(mirrored_program(plane, 33).0, Program::Mxfp4GemmF16T16);
        }
        // 32 tokens are the pipelined tile twice whatever the plane; 65 are no 33-to-64 arm
        for plane in [down, gate, keys] {
            assert_eq!(matrix_program(plane, 32, false).0, Program::Mxfp4GemmF16T16);
            assert_eq!(mirrored_program(plane, 32).0, Program::Mxfp4GemmF16T16);
            assert_eq!(matrix_program(plane, 65, false).0, Program::Mxfp4GemmF16);
            assert_eq!(mirrored_program(plane, 65).0, Program::Mxfp4GemmF16);
            assert_eq!(
                matrix_program(plane, 256, false).0,
                Program::Mxfp4GemmF16T256
            );
        }
    }

    /// **An accumulating streamed product of eight pieces needs cut rows of its own** (TF-P02-131):
    /// its kernel keeps piece five's pair sum in level zero's rows, which would be the residual it
    /// adds. **Mutation caught:** the refusal dropped, or made for four pieces, or for a product
    /// given cut rows.
    #[test]
    fn an_accumulating_streamed_product_of_eight_pieces_needs_cut_rows() {
        use super::{CutLevels, Product, canonical_word, cut, matrix_product};
        use crate::kernels::program::Program;
        use crate::kernels::resident::{Kind, row_major};
        let plane = row_major(0, 5_120, 17_408, Kind::Mxfp4);
        let product = || {
            matrix_product(Product {
                plane,
                weights: 0x1000,
                scales: 0,
                output: 0x2000,
                activation: 0x3000,
                tokens: 64,
                residual: 0,
                accumulate: true,
                narrow_long: false,
            })
            .expect("a 64-token product")
        };
        assert_eq!(product().program, Program::Mxfp4GemmF16T64);
        let levels = CutLevels {
            one: 0x10_0000,
            two: 0x20_0000,
            bytes: 64 * 5_120 * 4,
        };
        let steps = 17_408 / 256;
        let eight = canonical_word(steps, &(0..steps), 3).expect("eight pieces");
        let four = canonical_word(steps, &(0..steps), 2).expect("four pieces");
        assert!(cut(&mut product(), &plane, eight, levels).is_err());
        assert!(cut(&mut product(), &plane, four, levels).is_ok());
        let mut rows = product();
        rows.arguments.push((
            crate::kernels::qwen::GEMM_MXFP4_CUT_ROWS_ARGUMENT,
            0x40_0000,
        ));
        assert!(cut(&mut rows, &plane, eight, levels).is_ok());
    }

    /// **Every MXFP4 product carries the cut word, zero unless it is cut, and only an MXFP4 plane is
    /// cut, into its canonical pieces** (TF-P02-095 S9, ADR-0049 S24-3). The argument arena is
    /// reused across dispatches, so a product that left the word out would read the cut of
    /// whatever dispatch held the slot last.
    ///
    /// **Mutation caught:** the word not written for an uncut product, pieces cut at other steps
    /// than `floor(i·S/8)` (68 steps: `[8, 9, 8, 9, 8, 9, 8, 9]`), depth one not S9's middle, a
    /// contraction shorter than its leaves cut into empty pieces, a tiled product of four pieces or
    /// more given no level buffers, or a cut written into a plane of another encoding.
    #[test]
    fn an_mxfp4_product_is_cut_into_its_canonical_pieces_and_nothing_else_is() {
        use crate::kernels::qwen::{GEMM_MXFP4_CUT_LEVEL_ONE_ARGUMENT, GEMM_MXFP4_SPLIT_ARGUMENT};
        use crate::kernels::resident::{Kind, row_major};
        let word = |dispatch: &crate::kernels::program::Dispatch, offset: usize| {
            dispatch
                .arguments
                .iter()
                .filter(|(at, _)| *at == offset)
                .map(|(_, value)| *value)
                .collect::<Vec<_>>()
        };
        let levels = super::CutLevels {
            one: 0x10_0000,
            two: 0x20_0000,
            bytes: 256 * 1_024 * 4,
        };
        for (columns, depth, cut) in [
            (17_408, 3, 0x03aa_0008),
            (17_408, 1, 0x0100_0022),
            (6_144, 3, 0x0300_0003),
            (5_120, 3, 0x03aa_0002),
            (256, 3, 0),
            // three steps: depth one, a piece of one step and one of two
            (768, 3, 0x0102_0001),
            (17_408, 0, 0),
        ] {
            let mut plane = row_major(0, 1_024, columns, Kind::Mxfp4);
            plane.group_shift = 5;
            for tokens in [1, 16, 32, 64, 256] {
                let mut dispatch = super::matrix_product(super::Product {
                    plane,
                    weights: 0x1000,
                    scales: 0,
                    output: 0x3000,
                    activation: 0x4000,
                    tokens,
                    residual: 0,
                    accumulate: false,
                    narrow_long: false,
                })
                .expect("a planned product");
                assert_eq!(
                    word(&dispatch, GEMM_MXFP4_SPLIT_ARGUMENT),
                    [0],
                    "{columns} columns, {tokens} tokens uncut"
                );
                let mut bare = dispatch.clone();
                super::cut_sum(&mut dispatch, &plane, depth, levels).expect("a cut");
                assert_eq!(
                    word(&dispatch, GEMM_MXFP4_SPLIT_ARGUMENT),
                    [cut],
                    "{columns} columns, {tokens} tokens, depth {depth}"
                );
                let tiled = super::tiled_tokens(dispatch.program).is_some();
                let levelled = tiled && cut >> 24 >= 2;
                assert_eq!(
                    word(&dispatch, GEMM_MXFP4_CUT_LEVEL_ONE_ARGUMENT),
                    if levelled { vec![levels.one] } else { vec![] },
                    "{columns} columns, {tokens} tokens"
                );
                assert_eq!(
                    super::cut_sum(&mut bare, &plane, depth, super::CutLevels::default()).is_err(),
                    levelled,
                    "{columns} columns, {tokens} tokens: no level buffers"
                );
            }
        }
        let q4 = row_major(0, 1_024, 17_408, Kind::Q4);
        let mut dispatch = super::matrix_product(super::Product {
            plane: q4,
            weights: 0x1000,
            scales: 0,
            output: 0x3000,
            activation: 0x4000,
            tokens: 16,
            residual: 0,
            accumulate: false,
            narrow_long: false,
        })
        .expect("a planned product");
        super::cut_sum(&mut dispatch, &q4, 3, levels).expect("no cut");
        assert!(
            word(&dispatch, GEMM_MXFP4_SPLIT_ARGUMENT).is_empty(),
            "a Q4_K product carries no cut"
        );
    }

    /// **The host refuses, by name, a cut the product cannot walk or that names other steps than
    /// the plane it reads** (ADR-0049 S24-3): the pieces of a share against a product over another
    /// share's columns, a count that is not a power of two or past eight, an empty piece, pieces
    /// of three lengths.
    #[test]
    fn a_cut_the_product_cannot_walk_is_refused_by_name() {
        use crate::kernels::resident::{Kind, row_major};
        assert_eq!(super::cut_word(&[68]).unwrap(), 0);
        for pieces in [
            &[8, 9, 8][..],
            &[4; 16][..],
            &[0, 1][..],
            &[3, 4, 5, 4][..],
            &[][..],
        ] {
            assert!(super::cut_word(pieces).is_err(), "{pieces:?}");
        }
        let mut plane = row_major(0, 1_024, 34 * 256, Kind::Mxfp4);
        plane.group_shift = 5;
        let mut dispatch = super::matrix_product(super::Product {
            plane,
            weights: 0x1000,
            scales: 0,
            output: 0x3000,
            activation: 0x4000,
            tokens: 1,
            residual: 0,
            accumulate: false,
            narrow_long: false,
        })
        .expect("a planned product");
        // the first half of 68 steps' leaves told to a product over 34 steps: agrees
        let half = super::canonical_word(68, &(0..34), 3).unwrap();
        super::cut(&mut dispatch, &plane, half, super::CutLevels::default()).expect("34 steps");
        // the whole contraction's leaves told to it: 68 steps against 34, refused by name
        let whole = super::canonical_word(68, &(0..68), 3).unwrap();
        let refusal = super::cut(&mut dispatch, &plane, whole, super::CutLevels::default())
            .unwrap_err()
            .to_string();
        assert!(
            refusal.contains("names 68 steps") && refusal.contains("walks 34"),
            "{refusal}"
        );
    }

    /// **The programs' walk of a cut word, emulated on the CPU, is the shared rule's sum for every
    /// card of every group from one card to 64** (ADR-0049 S24-3). The emulation is the emitted
    /// state machine step for step (`kernel-forge`'s `gemm_mxfp4`): the word decoded into the
    /// shorter piece, the mask and `h`; at the top of each step that a piece ends at, the piece's
    /// sum added to every level its number carries through (the kept sum first) and kept at the
    /// first free level; after the last step the levels below `h` added in order. Against it,
    /// `tenta_tensor_parallel::partition::rank_partial` (the CPU reference of the same rule), bit
    /// for bit, over Qwen 3.8's `ffn_down` (68 steps), `ssm_out` and the attention output (24), a
    /// 5,120-column plane (20) and odd counts, at depths zero to three.
    ///
    /// **Mutation caught:** a level added after the piece instead of before (the sums commute, so
    /// only the order of the levels shows), levels added in the wrong order at the end (`h = 3`:
    /// `(L2 + L1) + …`), a piece's end one step late, a mask bit read for the wrong piece.
    #[test]
    fn the_programs_walk_of_a_cut_is_the_shared_rules_sum_for_every_group_to_64() {
        use tenta_tensor_parallel::partition::{floor_partition, rank_partial};
        // the kept level is written first, as the programs add it (the sum commutes; the order
        // of the levels is what the test holds)
        #[allow(clippy::assign_op_pattern)]
        fn walk(word: u64, steps: &[f32]) -> f32 {
            let short = (word & 0xffff) as usize;
            let mask = (word >> 16) & 0xff;
            let held = (word >> 24) & 0xf;
            let mut piece = 0_u32;
            let mut end = if word == 0 {
                usize::MAX
            } else {
                short + (mask & 1) as usize
            };
            let (mut acc, mut levels) = (0.0_f32, [0.0_f32; 3]);
            for (step, value) in steps.iter().enumerate() {
                if step == end {
                    let mut level = 0;
                    while piece >> level & 1 == 1 {
                        acc = levels[level] + acc;
                        level += 1;
                    }
                    levels[level] = acc;
                    acc = 0.0;
                    piece += 1;
                    end += short + (mask >> piece & 1) as usize;
                }
                acc += value;
            }
            if word != 0 {
                for level in levels.iter().take(held as usize) {
                    acc = level + acc;
                }
            }
            acc
        }
        let mut seed = 0x5eed_u64;
        let mut spread = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let mantissa = ((seed >> 40) as f32) / (1u64 << 24) as f32 - 0.5;
            mantissa * 2f32.powi(((seed >> 20) % 21) as i32 - 10)
        };
        for steps in [68_usize, 24, 20, 37, 17, 8, 5, 3, 1] {
            let values: Vec<f32> = (0..steps).map(|_| spread()).collect();
            for depth in 0..=3 {
                for ranks in 1..=64_usize.min(steps) {
                    let shares = floor_partition(steps, ranks).unwrap();
                    for (rank, share) in shares.iter().enumerate() {
                        let word = super::canonical_word(steps, share, depth).unwrap();
                        assert_eq!(
                            walk(word, &values[share.clone()]).to_bits(),
                            rank_partial(&values, ranks, rank, depth).unwrap().to_bits(),
                            "{steps} steps, depth {depth}, rank {rank} of {ranks}"
                        );
                    }
                }
            }
        }
    }

    /// **A pass that is not one token or a power of two of whole tiles is refused where it is
    /// planned, for every encoding** (TF-P02-021). A draft pass of six seats — ninety-six rows,
    /// three tiles of thirty-two — once reached the card as a mask of two and faulted it.
    ///
    /// **Mutation caught:** the power-of-two condition dropped from `token_tiles` (ninety-six
    /// plans), or the check removed from `matrix_product`.
    #[test]
    fn a_pass_of_other_than_a_power_of_two_of_whole_tiles_is_refused_where_it_is_planned() {
        use crate::kernels::resident::{Kind, row_major};
        for kind in [Kind::Q4, Kind::Q5, Kind::Q6, Kind::Q8, Kind::Nvfp4] {
            let plane = row_major(0, 1_024, 4_096, kind);
            let product = |tokens| {
                super::matrix_product(super::Product {
                    plane,
                    weights: 0x1000,
                    scales: 0x2000,
                    output: 0x3000,
                    activation: 0x4000,
                    tokens,
                    residual: 0,
                    accumulate: false,
                    narrow_long: false,
                })
            };
            for tokens in [1, 16, 32, 64, 128, 256] {
                assert!(product(tokens).is_ok(), "{kind:?}: a pass of {tokens}");
            }
            for tokens in [48, 96, 192] {
                assert!(product(tokens).is_err(), "{kind:?}: a pass of {tokens}");
            }
        }
        assert_eq!(super::token_tiles(96, 32).ok(), None);
        assert_eq!(super::token_tiles(128, 32).ok(), Some(4));
        assert_eq!(super::token_tiles(1, 32).ok(), Some(1));
        assert_eq!(super::token_tiles(40, 32).ok(), None);
    }
    use crate::kernels::program::Program;
    use crate::kernels::resident::{Kind, Plane, row_major};

    fn plane(kind: Kind, group_shift: u32, rows: usize) -> Plane {
        let mut plane = row_major(0, rows, 4_096, kind);
        plane.group_shift = group_shift;
        plane
    }

    /// **The narrow tile goes to jina v5's `o` and `down`, and only in an encode pass**
    /// (TF-P02-079 speed slice and its review, M-2). Over a 256-row pass, each plane of jina v5
    /// small: `q` (2048 × 1024) and `gate`/`up` (3072 × 1024) have more than sixteen wide
    /// workgroups and stay wide; `k`/`v` (1024 × 1024), measured slower narrow, stay wide on their
    /// short contraction; `o` (1024 × 2048) and `down` (1024 × 3072) go narrow. A generation prompt
    /// (`narrow_long` false) keeps the wide tile for all of them.
    ///
    /// **Mutation caught:** the contraction bound loosened to 1024 (`k`, `v` go narrow), the
    /// workgroup bound loosened, or the rule applied outside an encode pass.
    #[test]
    fn the_narrow_tile_goes_to_long_contractions_on_narrow_planes_in_an_encode_pass() {
        for (name, rows, columns, narrow) in [
            ("q", 2_048, 1_024, false),
            ("k", 1_024, 1_024, false),
            ("v", 1_024, 1_024, false),
            ("o", 1_024, 2_048, true),
            ("gate", 3_072, 1_024, false),
            ("down", 1_024, 3_072, true),
        ] {
            let plane = crate::kernels::resident::row_major(0, rows, columns, Kind::Q8);
            let expected = if narrow {
                Program::Q8GemmF16T32
            } else {
                Program::Q8GemmF16
            };
            assert_eq!(
                matrix_program(plane, 256, true).0,
                expected,
                "{name}, encode"
            );
            assert_eq!(
                matrix_program(plane, 256, false).0,
                Program::Q8GemmF16,
                "{name}, a generation prompt"
            );
        }
    }

    /// **The choice this function makes is the choice the two builders made before it existed.**
    ///
    /// Every row is a case one of them actually dispatches: the dense engine's prompt of two
    /// hundred and fifty-six and its batched steps of sixteen and thirty-two, its single token, and
    /// the mixed engine's prompt and single token over an interleaved plane. A change to any of
    /// them stops here rather than in a frozen token that moved for a reason nobody can name.
    #[test]
    fn the_program_a_product_takes_is_the_one_each_builder_took() {
        const INTERLEAVED: u32 = 5;
        for (kind, shift, tokens, expected) in [
            // row-major, the dense engine
            (Kind::Q4, 0, 256, Program::Q4GemmF16),
            (Kind::Q6, 0, 256, Program::Q6GemmF16),
            (Kind::Q4, 0, 32, Program::Q4GemmF16T32),
            (Kind::Q6, 0, 32, Program::Q6GemmF16T32),
            (Kind::Q4, 0, 16, Program::Q4GemmF16T16),
            (Kind::Q6, 0, 16, Program::Q6GemmF16T16),
            (Kind::Q4, 0, 1, Program::Q4GemvWave32),
            (Kind::Q6, 0, 1, Program::Q6Gemv),
            // interleaved, the mixed engine
            (Kind::Q4, INTERLEAVED, 256, Program::Q4GemmF16),
            (Kind::Q6, INTERLEAVED, 256, Program::Q6GemmF16),
            (Kind::Q8, INTERLEAVED, 256, Program::Q8GemmF16),
            (Kind::Q4, INTERLEAVED, 1, Program::Q4GemmF16T1),
            (Kind::Q6, INTERLEAVED, 1, Program::Q6GemmF16T1),
            (Kind::Q8, INTERLEAVED, 1, Program::Q8GemmF16T1),
            // `Q5_K`, dense qwen3's (TF-P02-079): the three tiles a sequence takes
            (Kind::Q5, INTERLEAVED, 256, Program::Q5GemmF16),
            (Kind::Q5, INTERLEAVED, 32, Program::Q5GemmF16T32),
            (Kind::Q5, INTERLEAVED, 16, Program::Q5GemmF16T16),
            // `Q4_0`, Gemma 4's: the `Q4_K` tiles, a single token the sixteen-token tile's column
            (Kind::Q40, 0, 256, Program::Q40GemmF16T128),
            (Kind::Q40, 0, 128, Program::Q40GemmF16),
            (Kind::Q40, 0, 64, Program::Q40GemmF16),
            (Kind::Q40, 0, 32, Program::Q40GemmF16T32),
            (Kind::Q40, 0, 16, Program::Q40GemmF16T16),
            (Kind::Q40, 0, 1, Program::Q40GemmF16T1c),
            // `F16`, Gemma 4's per-layer projection: the BF16 tiles
            (Kind::F16, 0, 256, Program::F16GemmF16T128),
            (Kind::F16, 0, 128, Program::F16GemmF16T128),
            (Kind::F16, 0, 64, Program::F16GemmF16),
            (Kind::F16, 0, 32, Program::F16GemmF16T32),
            (Kind::F16, 0, 16, Program::F16GemmF16T16),
            (Kind::F16, 0, 1, Program::F16GemmF16T16),
        ] {
            let (program, _, _) = matrix_program(plane(kind, shift, 4_096), tokens, false);
            assert_eq!(
                program, expected,
                "{kind:?} at shift {shift} over {tokens} tokens"
            );
        }
    }

    /// **A `Q4_0` plane's tile is its shape's at every width past thirty-two** (`Q40_WIDE_TILE_ROWS`):
    /// Gemma 4 E2B's 256-row planes keep the sixteen-token tile, its 512-row planes the thirty-two,
    /// and its 1,536-row planes and wider take the wide tile, from 128 tokens its 128-token form where its grid fills
    /// the card ([`Q40_WIDE_TILE_FILL`]). The token tiles stay a
    /// power of two.
    #[test]
    fn a_q4_0_planes_tile_is_its_shapes() {
        for (rows, tokens, expected, tiles) in [
            (256, 64, Program::Q40GemmF16T16, 4),
            (256, 256, Program::Q40GemmF16T16, 16),
            (512, 64, Program::Q40GemmF16T32, 2),
            (512, 256, Program::Q40GemmF16T32, 8),
            (1_536, 256, Program::Q40GemmF16, 4),
            (2_048, 256, Program::Q40GemmF16, 4),
            (3_840, 256, Program::Q40GemmF16, 4),
            (3_840, 512, Program::Q40GemmF16T128, 4),
            (6_144, 64, Program::Q40GemmF16, 1),
            (6_144, 128, Program::Q40GemmF16, 2),
            (6_144, 512, Program::Q40GemmF16T128, 4),
            (15_360, 256, Program::Q40GemmF16T128, 2),
        ] {
            let (program, tokens_per_tile, _) =
                matrix_program(plane(Kind::Q40, 0, rows), tokens, false);
            assert_eq!(program, expected, "{rows} rows over {tokens} tokens");
            assert_eq!(
                super::token_tiles(tokens, tokens_per_tile).expect("whole tiles"),
                tiles,
                "{rows} rows over {tokens} tokens"
            );
        }
    }

    /// **NVFP4 takes its own four programs, whatever the layout, and hands each its tensor scale.**
    ///
    /// One token is the flat form over thirty-two row groups; a batch takes the narrowest tile that
    /// fits; a prompt takes the wide tile, several of them past sixty-four tokens. Every NVFP4
    /// dispatch carries `S = scale * 2^14` where the product reads it, and no other product does.
    #[test]
    fn nvfp4_planes_take_the_nvfp4_programs_and_carry_their_scale() {
        use crate::kernels::qwen::GEMM_TENSOR_SCALE_ARGUMENT;
        use crate::kernels::resident::Kind;
        for (shift, tokens, expected, tiles) in [
            (5, 1, Program::Nvfp4GemmF16T1, 1),
            (0, 1, Program::Nvfp4GemmF16T1, 1),
            (5, 16, Program::Nvfp4GemmF16T16, 1),
            (5, 32, Program::Nvfp4GemmF16T32, 1),
            (5, 64, Program::Nvfp4GemmF16, 1),
            (5, 128, Program::Nvfp4GemmF16, 2),
            (5, 256, Program::Nvfp4GemmF16T256, 1),
            (5, 512, Program::Nvfp4GemmF16T256, 2),
        ] {
            let mut plane = plane(Kind::Nvfp4, shift, 4_096);
            plane.tensor_scale = 3.0e-4;
            let (program, tokens_per_tile, workgroups) = matrix_program(plane, tokens, false);
            assert_eq!(program, expected, "shift {shift}, {tokens} tokens");
            if tokens == 1 {
                assert_eq!(
                    workgroups, plane.groups as u32,
                    "the flat form counts groups"
                );
            } else {
                assert_eq!(tokens / tokens_per_tile, tiles);
                let rows_a_group = if program == Program::Nvfp4GemmF16T256 {
                    32
                } else {
                    128
                };
                assert_eq!(workgroups, (4_096 / rows_a_group * tiles) as u32);
            }
            let dispatch = super::matrix_product(super::Product {
                plane,
                weights: 0x1000,
                scales: 0,
                output: 0x2000,
                activation: 0x3000,
                tokens,
                residual: 0,
                accumulate: false,
                narrow_long: false,
            })
            .expect("a pass of whole tiles");
            let scale: Vec<u64> = dispatch
                .arguments
                .iter()
                .filter(|(at, _)| *at == GEMM_TENSOR_SCALE_ARGUMENT)
                .map(|(_, value)| *value)
                .collect();
            assert_eq!(
                scale,
                [u64::from((3.0e-4_f32 * 16_384.0).to_bits())],
                "{expected:?} is handed S once"
            );
            // the flat form reads the tiled argument block, never the row-major vector one
            assert!(dispatch.arguments.iter().any(|(at, _)| *at == 120));
        }
        for kind in [Kind::Q4, Kind::Q6, Kind::Q8] {
            for tokens in [1, 16, 256] {
                let dispatch = super::matrix_product(super::Product {
                    plane: plane(kind, 5, 4_096),
                    weights: 0x1000,
                    scales: 0,
                    output: 0x2000,
                    activation: 0x3000,
                    tokens,
                    residual: 0,
                    accumulate: false,
                    narrow_long: false,
                })
                .expect("a pass of whole tiles");
                assert!(
                    dispatch
                        .arguments
                        .iter()
                        .all(|(at, _)| *at != GEMM_TENSOR_SCALE_ARGUMENT),
                    "{kind:?} over {tokens} tokens reads no tensor scale"
                );
            }
        }
    }

    /// **An MLX affine plane takes its own width's product at every tile, and its own argument
    /// block** (TF-P02-079, ADR-0016 amendment of 2026-10-07): sixteen and thirty-two tokens the
    /// micro and narrow tiles, sixty-four two narrow tiles (the wide one carries 128), 128 and
    /// more the wide tile, and one token the single-token form over the plane's real groups. The
    /// arguments are the affine block — steps of 128 columns, the token groups as a shift and a
    /// mask, the row interleave and the group's shift at 124 — with no accumulate or normalize
    /// words, which these programs have none of.
    ///
    /// **Mutation caught:** the affine arm taking the `Q8_0` products, sixty-four tokens handed
    /// the wide tile (zero tiles), or `gemm_arguments` used for the affine programs.
    #[test]
    fn an_affine_plane_takes_its_own_products_and_arguments() {
        use crate::kernels::affine::AFFINE_GROUP_SHIFT_ARGUMENT;
        use tenta_execution_artifact::AffineResident;
        let layout = AffineResident::new(4, 64).expect("a setting");
        let mut plane = plane(Kind::Affine(layout), 5, 3_072);
        plane.columns = 896;
        plane.groups = 3_000_usize.div_ceil(32);
        // (the narrow and micro tiles' workgroups answer 32 rows, the wide tile's 128)
        for (tokens, expected, tile, tiles, rows_a_group) in [
            (1, Program::MlxAffineQ4GemmF16T1, 1, 1_usize, 32_usize),
            (16, Program::MlxAffineQ4GemmF16T16, 16, 1, 32),
            (32, Program::MlxAffineQ4GemmF16T32, 32, 1, 32),
            (64, Program::MlxAffineQ4GemmF16T32, 32, 2, 32),
            (128, Program::MlxAffineQ4GemmF16, 128, 1, 128),
            (256, Program::MlxAffineQ4GemmF16, 128, 2, 128),
        ] {
            let (program, tokens_per_tile, workgroups) = matrix_program(plane, tokens, true);
            assert_eq!(
                (program, tokens_per_tile),
                (expected, tile),
                "{tokens} tokens"
            );
            if tokens == 1 {
                assert_eq!(workgroups, plane.groups as u32);
            } else {
                assert_eq!(
                    workgroups,
                    (3_072 / rows_a_group * tiles) as u32,
                    "{tokens} tokens"
                );
            }
            let dispatch = super::matrix_product(super::Product {
                plane,
                weights: 0x1000,
                scales: 0,
                output: 0x2000,
                activation: 0x3000,
                tokens,
                residual: 0,
                accumulate: false,
                narrow_long: false,
            })
            .expect("a pass of whole tiles");
            let argument = |at: usize| {
                dispatch
                    .arguments
                    .iter()
                    .find(|(offset, _)| *offset == at)
                    .map(|(_, value)| *value)
            };
            assert_eq!(argument(24), Some(896 / 128));
            assert_eq!(argument(28), Some(3_072));
            assert_eq!(argument(32), Some(u64::from(tiles.trailing_zeros())));
            assert_eq!(argument(36), Some(tiles as u64 - 1));
            assert_eq!(argument(120), Some(5));
            assert_eq!(argument(AFFINE_GROUP_SHIFT_ARGUMENT), Some(1));
            assert_eq!(argument(48), None, "no accumulate word");
        }
        let eight = AffineResident::new(8, 128).expect("a setting");
        let (program, ..) = matrix_program(
            super::super::resident::row_major(0, 128, 256, Kind::Affine(eight)),
            300,
            false,
        );
        assert_eq!(program, Program::MlxAffineQ8GemmF16);
    }

    /// **The wide `Q5_K` tile answers a hundred and twenty-eight rows a workgroup**, half the
    /// `Q4_K` one, because two row tiles of it do not fit the register file (TF-P02-079).
    #[test]
    fn the_wide_q5_k_tile_is_cut_at_one_row_tile() {
        use crate::kernels::qwen::{GEMM_Q5_ROWS_PER_GROUP, GEMM_Q5_TOKENS_PER_TILE};
        let (program, tokens_per_tile, workgroups) =
            matrix_program(plane(Kind::Q5, 5, 3_072), 256, false);
        assert_eq!(program, Program::Q5GemmF16);
        assert_eq!(tokens_per_tile, GEMM_Q5_TOKENS_PER_TILE);
        assert_eq!(
            workgroups,
            (3_072 / GEMM_Q5_ROWS_PER_GROUP * (256 / GEMM_Q5_TOKENS_PER_TILE)) as u32
        );
        // a row-major shift is read as interleaved, which is the only layout `Q5_K` has
        let (single, _, _) = matrix_program(plane(Kind::Q5, 0, 3_072), 1, false);
        assert_eq!(single, Program::Q5GemmF16T1);
    }

    /// The two grids the single-token case cuts, which is the one place the layouts disagree.
    #[test]
    fn a_single_token_counts_its_grid_in_rows_or_in_groups_by_the_layout() {
        let rows = 4_096;
        let (_, _, row_major) = matrix_program(plane(Kind::Q4, 0, rows), 1, false);
        assert_eq!(row_major, (rows / ROW_MAJOR_GEMV_ROWS) as u32);
        let interleaved_plane = plane(Kind::Q4, 5, rows);
        let (_, _, interleaved) = matrix_program(interleaved_plane, 1, false);
        assert_eq!(interleaved, interleaved_plane.groups as u32);
    }
}
