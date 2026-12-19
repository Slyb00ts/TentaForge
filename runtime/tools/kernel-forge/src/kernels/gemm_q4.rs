// =============================================================================
// File: gemm_q4.rs
// Description: The Q4_K matrix product on half-precision WMMA. The super-block scale, the sub-block scale and the minimum are folded into the matrix operand itself, so a single accumulator carries the whole contraction and no rescale epilogue runs inside the loop.
// Example: kernel-forge gemm-q4 backends/amd/asm/q4_gemm_f16_gfx1201_v1.s
// =============================================================================

use crate::asm::Source;

/// **Which K-quant the product reads.** `Q5_K` is `Q4_K` with a fifth bit per value: the same
/// half-precision super-block scale and minimum and the same twelve bytes of six-bit sub-block
/// scales and minimums, then thirty-two bytes holding bit `j` of every value of sub-block `j`, then
/// the same hundred and twenty-eight bytes of low nibbles. The value is `d·sc·q − dmin·m` in both,
/// with `q` five bits wide instead of four, so one program body reads both — the fifth bit is
/// placed beside the nibble before the operand is scaled, and nothing downstream knows the
/// difference (TF-P02-079, ADR-0016 amendment of 2026-10-04).
///
/// **`Q4_0` is read by the same body** (Gemma 4, ADR-0016 amendment of 2026-12-02, slice 5): eight of
/// the file's 18-byte blocks are 144 bytes, the stride of one 256-value step, so the walk, the
/// activation tile and every matrix step are the `Q4_K` program's. What differs is the step's
/// insides: block `j` is a half-precision `d` at byte `18j` and sixteen code bytes after it, value `i`
/// the low nibble of byte `i` and value `16 + i` its high nibble, the value `d · (q − 8)`. A lane's
/// eight code bytes of a block (its half of the contraction) hold exactly the values the `Q4_K`
/// operand puts in its four low and four high registers, so only the loads, their realignment
/// (an even block's codes sit two bytes past a dword) and the scale change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Q4K,
    Q5K,
    Q40,
}

impl Format {
    const fn kernel(self) -> &'static str {
        match self {
            Self::Q4K => "q4_gemm_f16",
            Self::Q5K => "q5_gemm_f16",
            Self::Q40 => "q4_0_gemm_f16",
        }
    }

    /// Bytes of one 256-value block.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q4K | Self::Q40 => 144,
            Self::Q5K => 176,
        }
    }

    /// Where the low nibbles begin inside a block: after the header, and after the fifth bits.
    const fn nibbles_at(self) -> usize {
        match self {
            Self::Q4K => 16,
            Self::Q5K => 48,
            // a lane's code bytes are addressed block by block from the step itself
            Self::Q40 => 0,
        }
    }

    /// The routed experts' form of the same product (`write_experts`).
    const fn experts_description(self) -> &'static str {
        match self {
            Self::Q4K => {
                "gfx1201 Q4_K matrix product of the routed experts on half-precision WMMA (ADR-0066): the sixteen-token tile's program over one tile of a pass's expert-sorted rows, reading the plane of the tile's own expert from a per-tile table; every matrix step is the sixteen-token product's, so a row answers the bits that product answers for it over that plane."
            }
            Self::Q5K => {
                "gfx1201 Q5_K matrix product of the routed experts on half-precision WMMA (ADR-0066): the sixteen-token tile's program over one tile of a pass's expert-sorted rows, reading the plane of the tile's own expert from a per-tile table."
            }
            Self::Q40 => {
                "gfx1201 Q4_0 matrix product of the routed experts on half-precision WMMA: the sixteen-token tile's program over one tile of a pass's expert-sorted rows."
            }
        }
    }

    const fn description(self) -> &'static str {
        match self {
            Self::Q4K => {
                "gfx1201 Q4_K matrix product on half-precision WMMA. The super-block scale, the sub-block scale and the minimum are folded into the matrix operand itself, so a single accumulator carries the whole contraction and no rescale epilogue runs inside the loop."
            }
            Self::Q5K => {
                "gfx1201 Q5_K matrix product on half-precision WMMA: the Q4_K program with each value's fifth bit placed beside its nibble before the operand is scaled. The super-block scale, the sub-block scale and the minimum are folded into the matrix operand, so a single accumulator carries the whole contraction."
            }
            Self::Q40 => {
                "gfx1201 Q4_0 matrix product on half-precision WMMA over the file's row-major 18-byte blocks: the Q4_K program's walk, tile and matrix steps, a block's codes realigned from the dword below them where they sit two bytes past one, and each value d * (q - 8) folded into the matrix operand in half precision, so a single accumulator carries the whole contraction."
            }
        }
    }
}

// Token tiles per wave: sixteen tokens each. Unpacking a weight costs the same whatever the token
// count while the matrix instructions it feeds grow with it, so a wave that is one row tile wide
// and eight token tiles deep pays the unpack once per eight times the work of a square block.

/// Waves a workgroup holds, and how they divide between rows and token groups. A prompt is wide
/// enough that a hundred and twenty-eight rows to a workgroup fills every compute unit; a
/// continuation's narrowest product has five thousand one hundred and twenty rows, which is forty
/// such workgroups against sixty-four units, so the single-token form takes two waves instead of
/// eight and spreads over all of them.
pub const TILED_WAVES: usize = 8;
pub const FLAT_WAVES: usize = 2;
/// **Waves of a workgroup of the narrow tiles (sixteen and thirty-two tokens).** Two, so a
/// workgroup answers thirty-two rows: a narrow product is bound by how fast it streams weights, and
/// the smaller group lets the card place more of them beside one another. Priced with the
/// `q4-product-cost` example over the shapes a two-card Qwen 3.8 feed-forward runs, every shape
/// answering the same bits as the eight-wave form: the thirty-two-token down projection went from
/// 60.3 to 55.3 us and the sixteen-token one from 51.7 to 47.9 us.
pub const NARROW_WAVES: usize = 2;
/// **Waves of a workgroup of the wide tile (sixty-four tokens, a prompt's).** Four, so a workgroup
/// answers 128 rows (two row tiles): priced over the shapes a prompt chunk of 256 tokens runs, the
/// 8704 x 5120 gate half went from 197 to 177 us and the 5120 x 8704 down half from 207 to 176 us, the
/// whole 17408 x 5120 gate from 341 to 322 us, every shape answering the same bits.
pub const WIDE_WAVES: usize = 4;
/// Token tiles the wide product carries, which is the shape that keeps the bare name.
const WIDE_TOKEN_TILES: usize = 4;
const ACTIVATION_STEP_BYTES: usize = 256 * 2;

// **The shorter forms this module used to carry, and what was learned making them.**
//
// A token tile of one means the flat single-token form, because a *continuation* fills one column of
// a sixteen-column tile. A **batch** of up to sixteen fills all of them and wants the tiled shape at
// that width, and it did not work when first generated: it assembled, dispatched, agreed across its
// own streams and answered wrongly from the fourth token. `TF-P02-052` found why: the load barrier
// before the unpack was counted from the row tile rather than from the activation loads issued
// after the weights, so a second row tile was unpacked in flight whenever the token tile was the
// narrower of the two. It is correct now and every caller names its shape through
// [`write_pipelined`] — the token tiles, the row tiles, flat or tiled, the waves of a workgroup and
// whether the super-block's weights are hoisted.
//
// **The waves of a workgroup share nothing**: no group segment, no barrier, so their number does not
// change what any wave computes, only how the rows are handed out. Eight waves over two row tiles is
// two hundred and fifty-six rows a workgroup, and `TF-P02-053` measured the weight bandwidth against
// the grid at a fixed shape: `92 GB/s` at four workgroups, `262` at sixteen, `457` at thirty-two and
// `554` at fifty-six.
//
/// **`hoist` issues every sub-block pair's weights before any of them is waited on.**
///
/// One super-block is four pairs, and the loop used to load a pair, stop on it, spend it, and load
/// the next — four eight-byte loads in flight per wave, four times over. `TF-P02-053` measured what
/// that costs and what it is not: regrouping the same waves over sixteen, thirty-two and sixty-four
/// workgroups moved nothing at all, so the grid was never the constraint; bytes in flight per wave
/// were. Issuing all four pairs together is one stop on sixteen loads instead of four stops on four.
///
/// It costs `12 * ROW_TILES` registers, which is why it is a parameter and not the shape: the wide
/// tile is already at two hundred and nineteen and pays more in occupancy than it takes back.
pub fn write_pipelined(
    token_tiles: usize,
    row_tiles: usize,
    flat: bool,
    row_groups: usize,
    hoist: bool,
) -> String {
    write_split(token_tiles, row_tiles, flat, row_groups, hoist, false)
}

/// Local memory a split form needs: a slot per wave of the widest round, and a region per round.
#[must_use]
pub fn split_group_segment(token_tiles: usize, row_tiles: usize, row_groups: usize) -> usize {
    (row_groups / 2) * ((8 * row_tiles * token_tiles.max(1)) / 4 * 512)
}

/// **`split` gives the workgroup's waves one set of rows and an eighth of the contraction each.**
///
/// A wave answers `16 * ROW_TILES` rows and that is the only thing in this program that makes waves,
/// so a four-thousand-row projection is two hundred and fifty-six of them — thirty-two workgroups on
/// a sixty-four compute-unit board, which is half the board holding eight waves and the other half
/// holding none. `TF-P02-053` measured what that costs: the same program reads `494 GB/s` there and
/// `603` on a fourteen-thousand-row projection, and the difference is the wave count.
///
/// Splitting the contraction instead of the rows keeps the same total work and multiplies the waves
/// by the group's width: two hundred and fifty-six workgroups of eight waves, sixteen waves to a
/// compute unit across all of them. The partial sums are reduced through local memory in a fixed
/// order — a tree, halving each round — so the answer is deterministic and the frozen tokens have
/// something to be checked against.
pub fn write_split(
    token_tiles: usize,
    row_tiles: usize,
    flat: bool,
    row_groups: usize,
    hoist: bool,
    split: bool,
) -> String {
    write_format(
        Format::Q4K,
        token_tiles,
        row_tiles,
        flat,
        row_groups,
        hoist,
        split,
    )
}

/// **The `Q5_K` product, at the same shapes the `Q4_K` one is cut at.** See [`Format`].
pub fn write_q5(token_tiles: usize, row_tiles: usize, flat: bool, hoist: bool) -> String {
    write_format(
        Format::Q5K,
        token_tiles,
        row_tiles,
        flat,
        TILED_WAVES,
        hoist,
        false,
    )
}

/// **The `Q4_0` product, at the shapes the `Q4_K` one is cut at for a prompt** (the wide tile, and the
/// thirty-two- and sixteen-token tiles of two waves) and the single-token form that reads token zero
/// of a sixteen-token tile. See [`Format`].
pub fn write_q4_0(token_tiles: usize, row_tiles: usize, row_groups: usize) -> String {
    write_format(
        Format::Q40,
        token_tiles,
        row_tiles,
        false,
        row_groups,
        true,
        false,
    )
}

/// The one program body for every format, at every shape.
#[allow(clippy::too_many_arguments)]
pub fn write_format(
    format: Format,
    token_tiles: usize,
    row_tiles: usize,
    flat: bool,
    row_groups: usize,
    hoist: bool,
    split: bool,
) -> String {
    write_format_columned(
        format,
        token_tiles,
        row_tiles,
        flat,
        row_groups,
        hoist,
        split,
        false,
        false,
        None,
    )
}

/// **The single-token form reading token zero of a sixteen-token tile** (speculation phase 2).
///
/// The flat form's whole program — its weights, its operand, its matrix steps in their order — with
/// one change: each lane reads its half of the contraction step from where token zero sits in the
/// lane-major tile a batched step's stages write, rather than from a single row. A column of the
/// matrix instruction depends on its own operand column alone, so this answers token zero exactly
/// as the tiled product answers it inside a batch, and a step of one row can run the batched
/// step's stages without the batched product's fifteen idle columns.
#[must_use]
pub fn write_tile_column(format: Format) -> String {
    write_format_columned(
        format, 1, 1, true, FLAT_WAVES, true, false, true, false, None,
    )
}

/// **The routed experts' product** (ADR-0066, the AMD design note's K9/K11): the sixteen-token
/// tile's whole program — its weights, its operand, its matrix steps in their order, its two waves
/// of thirty-two rows — with one change at the start. Its token tile is one tile of a pass's
/// expert-sorted rows, and the plane it reads is that tile's expert's: word `0x80` names the
/// pass's table of one expert a tile (`u32::MAX` for a slot no rows were sorted into, whose
/// workgroups retire at once) and word `0x88` the bytes one expert's plane occupies, so the weights
/// are read from `base + expert * plane_bytes`; its grid is tile-major ([`workgroup_tile`]).
/// Nothing after that differs from `gemm-q4-t16`: a
/// row's answer is the matrix-instruction column of its own operand, so it is the bits the
/// sixteen-token product answers for that row over that plane, whatever rows share its tile.
#[must_use]
pub fn write_experts(format: Format) -> String {
    write_format_columned(
        format,
        1,
        EXPERT_ROW_TILES,
        false,
        NARROW_WAVES,
        true,
        false,
        false,
        true,
        None,
    )
}

/// **What a one-row step's routed experts' product does past the flat walk** (the decode fusion series): the
/// sixteen-token tile's program read as the flat single-token form over each tile's plane, column zero the tile's one
/// row, so a row's answer is its column's bits in either.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FlatExperts {
    /// The gate and the up products of the tile's expert over its row's flat half (no gather: tile `t` is the pass's
    /// pair `t`, so row `t / 8`'s half row at `0x98` bytes a row), then
    /// `half(silu(gate) · up)` in `SiluHalf`'s operations and order, stored as the down product's flat half of the
    /// tile (`0x9c` the bytes a tile's half row takes): the up plane at `0x90`.
    Glu,
    /// The down product over each tile's own flat half (`0x98` the bytes a tile's half row takes), its `f32` rows at the
    /// tile's first row as the tile's product writes them.
    Down,
    /// **Not a one-row form: the sixteen-token tile's gate and up in one workgroup** (a gathered routed block,
    /// a prompt's or a decode step's, 2026-12-19): the tile's walk over its expert's gate plane, then over its up plane (`0x90`) on the same gathered
    /// activations, and `half(silu(gate) · up)` in `SiluHalf`'s operations and order stored in the down product's
    /// tile (`PrefillHalf`'s layout, `0x9c` the bytes a sixteen-row group takes), where the two products wrote their
    /// `f32` rows and `SiluHalf` read them back.
    TileGlu,
}

/// **The routed experts' gate and up with their activation, at the sixteen-token tile** ([`FlatExperts::TileGlu`]).
#[must_use]
pub fn write_experts_glu() -> String {
    write_format_columned(
        Format::Q4K,
        1,
        EXPERT_ROW_TILES,
        false,
        NARROW_WAVES,
        true,
        false,
        false,
        true,
        Some(FlatExperts::TileGlu),
    )
}

/// **The routed experts' one-row products** ([`FlatExperts`]): the `Q4_K` flat walk at the experts' geometry.
#[must_use]
pub(crate) fn write_experts_flat(form: FlatExperts) -> String {
    write_format_columned(
        Format::Q4K,
        1,
        EXPERT_FLAT_ROW_TILES,
        true,
        FLAT_WAVES,
        true,
        false,
        false,
        true,
        Some(form),
    )
}

/// **Row tiles a wave of the one-row experts' forms answers**: one, as the dense single-token product's, so a workgroup
/// answers thirty-two rows and the grid twice the tile product's (a one-row step's expert products are latency, not
/// bytes in flight); a row's arithmetic is its own row tile's whatever tiles share the wave.
pub const EXPERT_FLAT_ROW_TILES: usize = 1;

/// **The pairs of a row in the one-row experts' forms** (the router's top eight): the host lays a pass of a few rows
/// out a pair a tile, row-major, so tile `t` is row `t / 8`'s pair `t % 8` (one row's tiles are its eight pairs).
pub const EXPERT_PAIRS_A_ROW: usize = 8;

/// Rows one workgroup of the one-row experts' forms answers: its two waves' row tiles.
pub(crate) const EXPERT_FLAT_GROUP_ROWS: usize = 16 * EXPERT_FLAT_ROW_TILES * FLAT_WAVES;

/// The local memory a [`FlatExperts::Glu`] workgroup keeps the gate's sums and the walk's pointers in: a dword apart
/// by 256 bytes, eight sums and two weight pointers a row tile and the two activation pointers, a lane of its two
/// waves.
pub const EXPERTS_GLU_GROUP_SEGMENT: usize = (10 * EXPERT_FLAT_ROW_TILES + 2) * 64 * 4;

/// The local memory a [`FlatExperts::TileGlu`] workgroup takes: the same per lane, at the tile's two row tiles.
pub const EXPERTS_GLU_TILE_GROUP_SEGMENT: usize = (10 * EXPERT_ROW_TILES + 2) * 64 * 4;

/// **Row tiles a wave of the routed experts' `Q4_K` product answers**: two, so a wave has both
/// tiles' weights in flight at every super-block (a decode step's expert products are the planes'
/// bandwidth); a row's arithmetic is its own row tile's whatever tiles share the wave.
pub const EXPERT_ROW_TILES: usize = 2;

/// **Where the host asks a product to add itself into what its output holds** (the residual the
/// next block reads; `gemm_arguments`' word `0x30`): zero writes the product, anything else writes
/// `held + product`, the one `f32` addition the flat `Elementwise` pass after it made, so the pass
/// and its barrier go (`fold_product_residuals`).
pub const ACCUMULATE_ARGUMENT: usize = 0x30;

/// The routed experts' two argument words, loaded beside the product's own before its first wait:
/// the tile table at `s[32:33]` and one plane's bytes at `s34`.
pub(super) fn expert_arguments(out: &mut Source) {
    out.line("s_load_dwordx2 s[32:33], s[0:1], 0x80");
    out.line("s_load_dword s34, s[0:1], 0x88");
}

/// **Which token tile and row group a workgroup answers** (`s15`, `s16`), from its id `s14`.
///
/// A plain product's grid is row-group-major with the token tiles in the low bits (`s12` the token
/// tiles' shift, `s13` their mask), so its token tiles are a power of two. **The routed experts'
/// grid is tile-major**: the row groups are in the low bits (`s12` their shift, `s13` their mask,
/// the plane's rows over thirty-two a power of two) and the token tile is everything above, so the
/// grid holds exactly the tiles a pass can fill rather than the table's power of two (ADR-0066,
/// design note S8). Which workgroup computes a tile moves no bit: a tile's rows are its own.
pub(super) fn workgroup_tile(out: &mut Source, experts: bool) {
    if experts {
        out.line("s_lshr_b32 s15, s14, s12");
        out.line("s_and_b32 s16, s14, s13");
    } else {
        out.line("s_and_b32 s15, s14, s13");
        out.line("s_lshr_b32 s16, s14, s12");
    }
}

/// **The tile's expert and its plane**, once the token tile `s15` is known: the tile's word of the
/// table, a retirement for an empty tile, and the weights base `s[6:7]` moved on by the expert's
/// plane (the 64-bit product, so a model's planes may span more than four gibibytes).
pub(super) fn expert_plane(out: &mut Source) {
    out.comment("the tile's expert, read from the pass's tile table");
    out.line("s_lshl_b32 s35, s15, 2");
    out.line("s_add_u32 s32, s32, s35");
    out.line("s_addc_u32 s33, s33, 0");
    out.line("s_load_dword s35, s[32:33], 0x0");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("a tile no rows were sorted into answers nothing");
    out.line("s_cmp_lg_u32 s35, -1");
    out.line("s_cbranch_scc1 .Lexpert");
    out.line("s_endpgm");
    out.label(".Lexpert");
    out.comment("the expert's plane: base + expert * plane bytes");
    out.line("s_mul_i32 s36, s35, s34");
    out.line("s_mul_hi_u32 s37, s35, s34");
    out.line("s_add_u32 s6, s6, s36");
    out.line("s_addc_u32 s7, s7, s37");
}

#[allow(clippy::too_many_arguments)]
fn write_format_columned(
    format: Format,
    token_tiles: usize,
    row_tiles: usize,
    flat: bool,
    row_groups: usize,
    hoist: bool,
    split: bool,
    tile_column: bool,
    experts: bool,
    flat_experts: Option<FlatExperts>,
) -> String {
    let tile_glu = flat_experts == Some(FlatExperts::TileGlu);
    assert!(
        !experts || (!split && token_tiles == 1 && flat == (flat_experts.is_some() && !tile_glu)),
        "the routed experts' product is the sixteen-token tile or its flat one-row form"
    );
    assert!(
        flat_experts.is_none() || (experts && format == Format::Q4K && !tile_column),
        "the one-row experts' forms are the Q4_K flat walk's"
    );
    let glu = matches!(flat_experts, Some(FlatExperts::Glu | FlatExperts::TileGlu));
    #[allow(non_snake_case)]
    let BLOCK_BYTES = format.block_bytes();
    #[allow(non_snake_case)]
    let KERNEL = format.kernel();
    let fifth = format == Format::Q5K;
    let q4_0 = format == Format::Q40;
    assert!(
        !q4_0 || (hoist && !split),
        "the Q4_0 product is the hoisted, unsplit form"
    );
    assert!(
        !split || (!flat && row_groups.is_power_of_two() && row_groups > 1),
        "a split contraction needs a tiled form and a power-of-two group of at least two waves"
    );
    let token_tiles = token_tiles.max(1);
    let row_tiles = row_tiles.max(1);
    // **One token tile means the flat single-token form, and that is not a preference.**
    //
    // A batch of two to sixteen requests also fits one tile, and a sixteen-token *tiled* variant was
    // generated and run on 2026-08-28 to serve exactly that: it assembled, dispatched, agreed across
    // its own streams — and answered wrongly from the fourth token, at two streams and at sixteen
    // alike. It was withdrawn. `TF-P02-050` is the shape a small batch actually wants: a
    // matrix-vector product with several activation columns, which reads the weight stream once for
    // a few tokens at the price of one.
    #[allow(non_snake_case)]
    let TOKEN_TILES = token_tiles;
    #[allow(non_snake_case)]
    let ROW_TILES = row_tiles;
    let araw = 8;
    // **The whole superblock's weights in flight, not one pair's.**
    //
    // The raw bank used to hold one pair and be refilled three more times, so a wave had four
    // eight-byte loads outstanding and then stopped on them. `TF-P02-053` measured what that costs:
    // this product reaches `262 GB/s` on a four-thousand-row projection where the same program on a
    // fourteen-thousand-row one reaches `554`, and the difference is not the grid — regrouping the
    // same waves over sixteen, thirty-two and sixty-four workgroups moved nothing. It is bytes in
    // flight per wave. Four pairs at once is four times as many, and costs `12 * ROW_TILES` more
    // registers without changing what any of them holds.
    // A `Q4_0` pair is five dwords a row tile: an even block's twelve bytes from the dword below its
    // codes, then the odd block's eight.
    let bank_dwords = if q4_0 { 5 } else { 4 };
    let af = araw
        + if hoist {
            4 * bank_dwords * ROW_TILES
        } else {
            bank_dwords * ROW_TILES
        };
    // **How many sub-blocks of activations the shape holds at once.**
    //
    // A super-block is eight sub-blocks and the loop used to load one, stop on it, spend it and load
    // the next — eight stops per super-block, each on a load the wave then waited out. Holding
    // several at once turns those eight stops into `8 / banks`. Sixty-four registers is what the
    // budget allows beside the hoisted weights, so the count falls as the token tile widens: eight
    // banks at one token tile, four at two, two at four.
    let banks = if hoist {
        (64 / (8 * TOKEN_TILES)).clamp(1, 8)
    } else {
        1
    };
    let b = af + 8 * ROW_TILES;
    let acc = b + 8 * TOKEN_TILES * banks;
    let dsc = acc + 8 * ROW_TILES * TOKEN_TILES;
    let dmn = dsc + 8 * ROW_TILES;
    // a `Q4_0` step has no minimums: its five-dword pairs take their registers
    let bias = dmn + if q4_0 { 0 } else { 8 * ROW_TILES };
    let neg = bias + 1;
    let wh = neg + 1;
    let wq = wh + ROW_TILES;
    let xq = wq + ROW_TILES;
    let xq2 = xq + TOKEN_TILES;
    let rowb = xq2 + TOKEN_TILES;
    let tbase = rowb + 1;
    let tmp = tbase + 1;
    // the row headers occupy four registers each from `tmp`, so the shuffle temporaries start
    // past all of them
    let pt = tmp + core::cmp::max(12, 4 * ROW_TILES);
    let st = pt + 4;
    // **The fifth bits of a `Q5_K` row, held for the whole super-block.** Every lane reads the
    // same byte positions of the low nibbles for all four sub-block pairs, so the thirty-two bytes
    // of fifth bits it needs are the same four words for all of them: loaded once per super-block,
    // beside the header, and read eight times.
    let qh = st + 4;

    // A continuation has one token, and a tile has sixteen columns. Reading a materialised tile
    // means reading the same token sixteen times: eight kibibytes of activation for every two and
    // a quarter kibibytes of weight, which is the whole reason this shape ran at half the board's
    // bandwidth. The single-token form reads the token itself — every lane of a column reads the
    // same sixteen bytes, which the coalescer serves as one — so every activation offset is a
    // sixteenth of the tiled one and the lane term is the contraction half, not the column.
    let act = |bytes: usize| {
        if flat && !tile_column {
            bytes / 16
        } else {
            bytes
        }
    };

    #[allow(non_snake_case)]
    let ROW_GROUPS = if flat && !tile_column {
        FLAT_WAVES
    } else {
        row_groups
    };
    #[allow(non_snake_case)]
    let TOKEN_GROUPS = 1;
    // With the contraction split, every wave of the group answers the same rows, so a group is one
    // wave's worth of them and the grid is that many times wider.
    let rows_per_group = 16 * ROW_TILES * if split { 1 } else { ROW_GROUPS };
    let tokens_per_group = 16 * TOKEN_TILES * TOKEN_GROUPS;
    let token_shift = (tokens_per_group - 1).ilog2() + 1;

    // **The name says the shape, because two shapes used to share one name.** A single token tile
    // is `_t1` when it carries the flat single token and `_t16` when it carries a tile of sixteen;
    // those are different programs and the header of the second used to claim to be the first.
    let suffix = if let Some(form) = flat_experts {
        match form {
            FlatExperts::Glu => "_experts_glu_t1".to_string(),
            FlatExperts::Down => "_experts_t1".to_string(),
            FlatExperts::TileGlu => "_experts_glu".to_string(),
        }
    } else if experts {
        "_experts".to_string()
    } else if tile_column {
        "_t1c".to_string()
    } else if flat {
        "_t1".to_string()
    } else if TOKEN_TILES == WIDE_TOKEN_TILES {
        String::new()
    } else {
        format!("_t{}", 16 * TOKEN_TILES)
    };
    let file = format!("{KERNEL}{suffix}_gfx1201_v1.s");
    let description = if let Some(form) = flat_experts {
        match form {
            FlatExperts::Glu => {
                "gfx1201 Q4_K gate and up products of the routed experts at one row, fused with their activation (the decode fusion series): the routed experts' program walked as the flat single-token form over the tile's expert's gate plane and then its up plane, reading the input's flat half (no gather), and `half(silu(gate) * up)` in SiluHalf's operations and order stored as the down product's flat half of the tile; a row's bits are its column's in the sixteen-token tile, the gather and SiluHalf."
            }
            FlatExperts::Down => {
                "gfx1201 Q4_K down product of the routed experts at one row (the decode fusion series): the routed experts' program walked as the flat single-token form over each tile's own flat half row, its f32 rows at the tile's first row; a row's bits are its column's in the sixteen-token tile."
            }
            FlatExperts::TileGlu => {
                "gfx1201 Q4_K gate and up products of the routed experts at the sixteen-token tile, fused with their activation (a gathered routed block, a prompt's or a decode step's): the tile's walk over its expert's gate plane and then its up plane on the same gathered activations, and `half(silu(gate) * up)` in SiluHalf's operations and order stored in the down product's tile; every row's bits are the two products' and SiluHalf's."
            }
        }
    } else if experts {
        format.experts_description()
    } else {
        format.description()
    };
    let mut out = Source::new(&file, description);
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line("s_load_dword s25, s[0:1], 0x78");
    out.comment("s44: add the product to what the output already holds (the residual it feeds)");
    out.line(&format!(
        "s_load_dword s44, s[0:1], {ACCUMULATE_ARGUMENT:#x}"
    ));
    if experts {
        expert_arguments(&mut out);
    }
    if flat_experts.is_some() {
        out.comment("s[38:39]: the up plane (the fused gate and up); s40, s41: a tile's half row bytes in, out");
        out.line("s_load_dwordx2 s[38:39], s[0:1], 0x90");
        out.line("s_load_dword s40, s[0:1], 0x98");
        out.line("s_load_dword s41, s[0:1], 0x9c");
    }
    // **a `Q4_0` product mirrors its rows into a group's peer** (the pair scaling series, 2026-12-12): Gemma 4's
    // output and down products end a split, so they write their partial into the other card's slot as they write their
    // own (`gemm_mxfp4::MIRROR_ARGUMENT`, its rows and the BF16 exchange's bit at `MIRROR_ROWS_ARGUMENT`)
    let mirrored = q4_0 && !experts;
    if mirrored {
        out.comment("s[34:35] the mirror (zero none), s33 its tokens and the BF16 exchange's bit");
        out.line(&format!(
            "s_load_dwordx2 s[34:35], s[0:1], {:#x}",
            super::gemm_mxfp4::MIRROR_ARGUMENT
        ));
        out.line(&format!(
            "s_load_dword s33, s[0:1], {:#x}",
            super::gemm_mxfp4::MIRROR_ROWS_ARGUMENT
        ));
    }
    out.line("s_wait_kmcnt 0x0");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.line("s_mov_b32 s14, ttmp9");
    workgroup_tile(&mut out, experts);
    out.line(&format!("s_mul_i32 s17, s16, {rows_per_group}"));
    out.line(&format!("s_lshl_b32 s19, s15, {token_shift}"));
    if experts {
        expert_plane(&mut out);
    }
    if glu && !tile_glu {
        out.comment("the tile's row's half row in: base + (tile / eight) * bytes (a pair a tile, eight a row)");
        out.line(&format!(
            "s_lshr_b32 s42, s15, {}",
            EXPERT_PAIRS_A_ROW.trailing_zeros()
        ));
        out.line("s_mul_hi_u32 s43, s42, s40");
        out.line("s_mul_i32 s42, s42, s40");
        out.line("s_add_u32 s8, s8, s42");
        out.line("s_addc_u32 s9, s9, s43");
        out.comment("the tile's own half row out: base + tile * bytes");
    } else if flat_experts == Some(FlatExperts::Down) {
        out.comment("the tile's own half row in and out: base + tile * bytes");
        out.line("s_mul_i32 s42, s15, s40");
        out.line("s_mul_hi_u32 s43, s15, s40");
        out.line("s_add_u32 s8, s8, s42");
        out.line("s_addc_u32 s9, s9, s43");
    }
    if flat_experts.is_some() {
        out.line("s_mul_i32 s42, s15, s41");
        out.line("s_mul_hi_u32 s43, s15, s41");
        out.line("s_add_u32 s4, s4, s42");
        out.line("s_addc_u32 s5, s5, s43");
    }
    if glu {
        out.comment("the up plane of the tile's expert: base + expert * plane bytes (s[36:37])");
        out.line("s_add_u32 s38, s38, s36");
        out.line("s_addc_u32 s39, s39, s37");
    }
    out.comment("How many rows of a group hold their steps together is the caller's layout, not");
    out.comment("this program's: a shift of zero is row-major and anything else is a group stride");
    out.comment("with an offset inside it. Both callers of this program store differently.");
    out.line(&format!("s_mul_i32 s18, s10, {BLOCK_BYTES}"));
    out.line("s_lshl_b32 s18, s18, s25");
    out.line(&format!("s_lshl_b32 s26, {BLOCK_BYTES}, s25"));
    out.line("s_lshl_b32 s27, 1, s25");
    out.line("s_add_i32 s27, s27, -1");
    out.line(&format!(
        "s_mul_i32 s20, s10, {}",
        16 * ACTIVATION_STEP_BYTES
    ));
    out.line("s_mov_b32 s22, 0x000f000f");
    if split {
        out.line(&format!("v_mov_b32 v{rowb}, s17"));
        out.line(&format!("v_mov_b32 v{tbase}, s19"));
    } else {
        out.line(&format!("v_and_b32 v{tmp}, {}, v2", ROW_GROUPS - 1));
        out.line(&format!(
            "v_mul_u32_u24 v{rowb}, {}, v{tmp}",
            16 * ROW_TILES
        ));
        out.line(&format!("v_add_u32 v{rowb}, s17, v{rowb}"));
        out.line(&format!(
            "v_lshrrev_b32 v{tbase}, {}, v2",
            (ROW_GROUPS - 1).ilog2() + 1
        ));
        out.line(&format!(
            "v_mul_u32_u24 v{tbase}, {}, v{tbase}",
            16 * TOKEN_TILES
        ));
        out.line(&format!("v_add_u32 v{tbase}, s19, v{tbase}"));
    }
    out.line(&format!("v_mov_b32 v{bias}, 0x64006400"));
    if q4_0 {
        out.comment("the seed and the eight the codes are stored above, removed together: -1032");
        out.line(&format!("v_mov_b32 v{neg}, 0xe408e408"));
    } else {
        out.line(&format!("v_mov_b32 v{neg}, 0xe400e400"));
    }
    out.line(&format!("v_lshlrev_b32 v{}, 3, v4", tmp + 1));
    for tile in 0..ROW_TILES {
        out.line(&format!("v_add_u32 v{tmp}, {}, v3", 16 * tile));
        out.line(&format!("v_add_u32 v{tmp}, v{rowb}, v{tmp}"));
        out.line(&format!("v_lshrrev_b32 v{pt}, s25, v{tmp}"));
        out.line(&format!("v_mul_lo_u32 v{}, s18, v{pt}", wh + tile));
        out.line(&format!("v_and_b32 v{pt}, s27, v{tmp}"));
        out.line(&format!("v_mul_u32_u24 v{pt}, {BLOCK_BYTES}, v{pt}"));
        out.line(&format!("v_add_u32 v{0}, v{pt}, v{0}", wh + tile));
        out.line(&format!(
            "v_add_u32 v{0}, v{1}, v{2}",
            wq + tile,
            tmp + 1,
            wh + tile
        ));
        out.line(&format!(
            "v_add_u32 v{0}, {1}, v{0}",
            wq + tile,
            format.nibbles_at()
        ));
    }
    if split {
        out.comment("This wave's share of the contraction: it starts one super-block per wave in");
        out.comment("and steps over the whole group, so the group reads a contiguous run of them");
        out.comment("at every iteration and the rows it answers are the same for all of it.");
        out.line(&format!("v_mul_lo_u32 v{pt}, s26, v2"));
        for tile in 0..ROW_TILES {
            out.line(&format!("v_add_u32 v{0}, v{pt}, v{0}", wh + tile));
            out.line(&format!("v_add_u32 v{0}, v{pt}, v{0}", wq + tile));
        }
    }
    if flat {
        out.comment(
            "One token, held once: the lane term is which half of the contraction step this",
        );
        out.comment("lane carries, and every column of the tile reads it.");
        if tile_column {
            out.comment("Token zero of a lane-major tile: the half sits a sixteenth of a step on.");
            out.line(&format!("v_lshlrev_b32 v{xq}, 8, v4"));
        } else {
            out.line(&format!("v_lshlrev_b32 v{xq}, 4, v4"));
        }
        out.line(&format!("v_add_u32 v{xq2}, {}, v{xq}", act(0x1000)));
    } else {
        out.comment(
            "The activation tile is stored lane-major: the sixteen bytes one lane reads for one",
        );
        out.comment(
            "matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte",
        );
        out.comment("tile, so one instruction fetches that whole tile rather than sixteen rows.");
        out.line(&format!("v_lshlrev_b32 v{}, 4, v1", tmp + 2));
        out.line(&format!("v_lshrrev_b32 v{}, 4, v{tbase}", tmp + 3));
        for tile in 0..TOKEN_TILES {
            out.line(&format!("v_add_u32 v{tmp}, {tile}, v{}", tmp + 3));
            out.line(&format!("v_mul_lo_u32 v{}, s20, v{tmp}", xq + tile));
            out.line(&format!("v_add_u32 v{0}, v{1}, v{0}", xq + tile, tmp + 2));
            out.line(&format!(
                "v_add_u32 v{}, 0x1000, v{}",
                xq2 + tile,
                xq + tile
            ));
        }
    }
    if split {
        out.line(&format!("v_mul_u32_u24 v{pt}, {}, v2", act(8 * 1024)));
        for tile in 0..TOKEN_TILES {
            out.line(&format!("v_add_u32 v{0}, v{pt}, v{0}", xq + tile));
            out.line(&format!("v_add_u32 v{0}, v{pt}, v{0}", xq2 + tile));
        }
    }
    // **The fused gate and up walk twice**: the walk's pointers kept in local memory before the first, read back
    // before the second, which walks the up plane over the same activations; the gate's sums wait there meanwhile.
    let glu_pointers: Vec<usize> = (0..ROW_TILES)
        .flat_map(|tile| [wh + tile, wq + tile])
        .chain([xq, xq2])
        .collect();
    let glu_sums = 8 * ROW_TILES;
    if glu {
        assert!(TOKEN_TILES == 1, "the fused walk is the single-token form");
        out.comment("this lane's dwords in local memory: v0 * 4, 256 bytes a dword");
        out.line(&format!("v_lshlrev_b32 v{pt}, 2, v0"));
        for (slot, register) in glu_pointers.iter().enumerate() {
            out.line(&format!(
                "ds_store_b32 v{pt}, v{register} offset:{}",
                (glu_sums + slot) * 256
            ));
        }
        out.line("s_mov_b32 s42, 0");
        out.label(".Lplane");
    }
    for index in 0..8 * ROW_TILES * TOKEN_TILES {
        out.line(&format!("v_mov_b32 v{}, 0", acc + index));
    }
    out.line("s_mov_b32 s21, 0");
    if split {
        out.line(&format!(
            "s_lshr_b32 s28, s10, {}",
            (ROW_GROUPS - 1).ilog2() + 1
        ));
        out.line(&format!(
            "s_lshl_b32 s29, s26, {}",
            (ROW_GROUPS - 1).ilog2() + 1
        ));
    }
    // **The one-row `Q4_0` walk runs a step ahead** (the tile-column form): the next step's scales and
    // weights are issued into the second register set before this step's unpack, so a wave holds two
    // steps' bytes in flight; the unpack and the matrix steps, and so every bit, are the unpipelined walk's.
    // **And so does the one-row `Q4_K` walk** (the flat and tile-column forms, a lone decode row's
    // products): the next step's headers land in a header bank of their own, decoded into the step's
    // scales and minimums once the step's loads have landed.
    let pipelined = (q4_0 && tile_column) || (format == Format::Q4K && flat);
    assert!(
        !pipelined || hoist,
        "the walk a step ahead holds a whole step's weights: the hoisted form"
    );
    let second = qh + 4 * ROW_TILES;
    // a `Q4_K` step's headers by register set, past the second set's weights
    let headers = |set: usize| second + 4 * bank_dwords * ROW_TILES + 4 * ROW_TILES * set;
    let scales = |set: usize| {
        if set == 0 || !q4_0 {
            dsc
        } else {
            second + 4 * bank_dwords * ROW_TILES
        }
    };
    // **A K-quant step's header decoded into its scales and minimums**, from the four dwords a row tile's
    // header was loaded into at `base`.
    let decode = |out: &mut Source, base: usize| {
        for tile in (0..ROW_TILES).filter(|_| !q4_0) {
            let header = base + 4 * tile;
            out.line(&format!("v_cvt_f32_f16 v{pt}, v{header}"));
            out.line(&format!("v_lshrrev_b32 v{}, 16, v{header}", pt + 1));
            out.line(&format!("v_cvt_f32_f16 v{0}, v{0}", pt + 1));
            out.comment(
                "the operand carries the minimum as an additive term, so its sign moves here once",
            );
            out.line(&format!("v_xor_b32 v{0}, 0x80000000, v{0}", pt + 1));
            for block in 0..8 {
                if block < 4 {
                    out.line(&format!(
                        "v_bfe_u32 v{}, v{}, {}, 6",
                        dsc + 8 * tile + block,
                        header + 1,
                        block * 8
                    ));
                    out.line(&format!(
                        "v_bfe_u32 v{}, v{}, {}, 6",
                        dmn + 8 * tile + block,
                        header + 2,
                        block * 8
                    ));
                } else {
                    let index = block - 4;
                    out.line(&format!(
                        "v_bfe_u32 v{}, v{}, {}, 4",
                        dsc + 8 * tile + block,
                        header + 3,
                        index * 8
                    ));
                    out.line(&format!(
                        "v_bfe_u32 v{}, v{}, {}, 2",
                        st + index,
                        header + 1,
                        index * 8 + 6
                    ));
                    out.line(&format!(
                        "v_lshl_or_b32 v{0}, v{1}, 4, v{0}",
                        dsc + 8 * tile + block,
                        st + index
                    ));
                    out.line(&format!(
                        "v_bfe_u32 v{}, v{}, {}, 4",
                        dmn + 8 * tile + block,
                        header + 3,
                        index * 8 + 4
                    ));
                    out.line(&format!(
                        "v_bfe_u32 v{}, v{}, {}, 2",
                        st + index,
                        header + 2,
                        index * 8 + 6
                    ));
                    out.line(&format!(
                        "v_lshl_or_b32 v{0}, v{1}, 4, v{0}",
                        dmn + 8 * tile + block,
                        st + index
                    ));
                }
            }
            for block in 0..8 {
                out.line(&format!("v_cvt_f32_u32 v{0}, v{0}", dsc + 8 * tile + block));
                out.line(&format!("v_cvt_f32_u32 v{0}, v{0}", dmn + 8 * tile + block));
            }
            for block in 0..8 {
                out.line(&format!(
                    "v_mul_f32 v{0}, v{pt}, v{0}",
                    dsc + 8 * tile + block
                ));
                out.line(&format!(
                    "v_mul_f32 v{0}, v{1}, v{0}",
                    dmn + 8 * tile + block,
                    pt + 1
                ));
            }
        }
    };
    if !pipelined {
        out.label(".Lsuperblock");
        out.comment(
            "Both row headers are fetched before either is decoded, and every extracted field",
        );
        out.comment(
            "lands in the register that will hold it, so the eight scales of a row are eight",
        );
        out.comment("independent chains rather than one chain through a shared temporary.");
        if q4_0 {
            out.comment(
                "a Q4_0 step's eight scales: block j's d is the low half of the dword at 36 (j / 2)",
            );
            out.comment(
                "for an even block and the high half of the dword at 36 (j / 2) + 16 for an odd one",
            );
            for tile in 0..ROW_TILES {
                for block in 0..8 {
                    out.line(&format!(
                        "global_load_dword v{}, v{}, s[6:7] offset:{}",
                        dsc + 8 * tile + block,
                        wh + tile,
                        36 * (block / 2) + 16 * (block % 2)
                    ));
                }
            }
        } else {
            for tile in 0..ROW_TILES {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{}, s[6:7]",
                    tmp + 4 * tile,
                    tmp + 4 * tile + 3,
                    wh + tile
                ));
            }
        }
        if fifth {
            out.comment(
                "the fifth bits of this lane's byte positions, thirty-two and sixteen bytes",
            );
            out.comment("before its nibbles");
            for tile in 0..ROW_TILES {
                out.line(&format!(
                    "global_load_dwordx2 v[{}:{}], v{}, s[6:7] offset:-32",
                    qh + 4 * tile,
                    qh + 4 * tile + 1,
                    wq + tile
                ));
                out.line(&format!(
                    "global_load_dwordx2 v[{}:{}], v{}, s[6:7] offset:-16",
                    qh + 4 * tile + 2,
                    qh + 4 * tile + 3,
                    wq + tile
                ));
            }
        }
        // **A `Q4_0` step's scales are not decoded before its weights are issued**: they land in the
        // registers the unpack reads, and the wait on the step's activations covers them, so the step
        // waits on memory once rather than twice. A K-quant's header is decoded first.
        if !q4_0 {
            out.line("s_wait_loadcnt 0x0");
        }
        decode(&mut out, tmp);
    }
    let bank = |pair: usize, tile: usize, set: usize| {
        let first = if set == 0 { araw } else { second };
        first + bank_dwords * (if hoist { pair * ROW_TILES } else { 0 } + tile)
    };
    let weights_of = |out: &mut Source, pair: usize, set: usize| {
        for tile in (0..ROW_TILES).filter(|_| q4_0) {
            out.line(&format!(
                "global_load_dwordx3 v[{}:{}], v{}, s[6:7] offset:{}",
                bank(pair, tile, set),
                bank(pair, tile, set) + 2,
                wq + tile,
                36 * pair
            ));
            out.line(&format!(
                "global_load_dwordx2 v[{}:{}], v{}, s[6:7] offset:{}",
                bank(pair, tile, set) + 3,
                bank(pair, tile, set) + 4,
                wq + tile,
                36 * pair + 20
            ));
        }
        for tile in (0..ROW_TILES).filter(|_| !q4_0) {
            out.line(&format!(
                "global_load_dwordx2 v[{}:{}], v{}, s[6:7] offset:{}",
                bank(pair, tile, set),
                bank(pair, tile, set) + 1,
                wq + tile,
                pair * 32
            ));
            out.line(&format!(
                "global_load_dwordx2 v[{}:{}], v{}, s[6:7] offset:{}",
                bank(pair, tile, set) + 2,
                bank(pair, tile, set) + 3,
                wq + tile,
                pair * 32 + 16
            ));
        }
    };
    if hoist && !pipelined {
        out.comment("every sub-block pair's weights, issued before any of them is waited on");
        for pair in 0..4 {
            weights_of(&mut out, pair, 0);
        }
    }
    let activation = |block: usize, tile: usize| b + 8 * (TOKEN_TILES * (block % banks) + tile);
    let activations_of = |out: &mut Source, block: usize| {
        for tile in 0..TOKEN_TILES {
            let base = if block < 4 { xq } else { xq2 } + tile;
            let offset = act((block % 4) * 1024);
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{base}, s[8:9] offset:{offset}",
                activation(block, tile),
                activation(block, tile) + 3
            ));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{base}, s[8:9] offset:{}",
                activation(block, tile) + 4,
                activation(block, tile) + 7,
                offset + act(512)
            ));
        }
    };
    // **One step's unpack and matrix steps** over register set `set`; `issue` issues and waits on its
    // activations inside, as the unpipelined walk does.
    let compute = |out: &mut Source, set: usize, issue: bool| {
        out.comment("four sub-block pairs");
        for pair in 0..4 {
            if !hoist {
                weights_of(out, pair, set);
            }
            for half in 0..2 {
                let block = 2 * pair + half;
                if !issue {
                    // (the step's activations were issued, and waited on, before the step)
                } else if banks == 1 {
                    activations_of(out, block);
                } else if block % banks == 0 {
                    out.comment("this bank's sub-blocks, and the only wait they will need");
                    for offset in 0..banks {
                        activations_of(out, block + offset);
                    }
                    out.line("s_wait_loadcnt 0x0");
                }
                // **The barrier counts what was issued after the weights, not the weights.** The
                // unpack below reads every one of this pair's weight loads, so all of them must have
                // landed; what may still be in flight is exactly this half's activation loads, issued
                // after them. Counting `ROW_TILES` here — which is what this was before `TF-P02-052` —
                // is the same number only when the two tile counts agree, and unpacks a second row tile
                // from weights still in the air when they do not.
                //
                // With the weights hoisted there is nothing to permit: the activations of every half are
                // issued behind all sixteen weight loads, so any count above zero would read an
                // activation register a load is still writing. The stop is paid once, on all sixteen.
                if banks == 1 {
                    out.line(&format!(
                        "s_wait_loadcnt {}",
                        if hoist || half == 1 {
                            0
                        } else {
                            2 * TOKEN_TILES
                        }
                    ));
                }
                for tile in 0..ROW_TILES {
                    out.comment(
                        "A nibble placed in the mantissa field of a half-precision number with",
                    );
                    out.comment(
                        "exponent seed 0x6400 reads back as 1024 + q, exactly, for every value a",
                    );
                    out.comment(
                        "nibble can hold. A single mask reaches bytes zero and two of a word, so",
                    );
                    out.comment(
                        "one register of the operand holds contraction values zero and two rather",
                    );
                    out.comment(
                        "than zero and one; the activation tile is stored in that same order.",
                    );
                    let mut sources = Vec::new();
                    if q4_0 {
                        // block 2 · pair + half: an even block's codes realigned from the dword below
                        // them, in place; its low nibbles are values 0 to 15 of the block and its high
                        // nibbles 16 to 31, the Q4_K operand's four low and four high registers
                        let codes = if half == 0 {
                            out.line(&format!(
                                "v_alignbyte_b32 v{0}, v{1}, v{0}, 2",
                                bank(pair, tile, set),
                                bank(pair, tile, set) + 1
                            ));
                            out.line(&format!(
                                "v_alignbyte_b32 v{0}, v{1}, v{0}, 2",
                                bank(pair, tile, set) + 1,
                                bank(pair, tile, set) + 2
                            ));
                            bank(pair, tile, set)
                        } else {
                            bank(pair, tile, set) + 3
                        };
                        for index in 0..2 {
                            out.line(&format!(
                                "v_lshrrev_b32 v{}, 4, v{}",
                                st + 2 + index,
                                codes + index
                            ));
                        }
                        sources.extend([codes, codes + 1, st + 2, st + 3]);
                    }
                    for index in (0..4).filter(|_| !q4_0) {
                        let mut source = bank(pair, tile, set) + index;
                        if half == 1 {
                            out.line(&format!("v_lshrrev_b32 v{}, 4, v{source}", st + index));
                            source = st + index;
                        }
                        sources.push(source);
                    }
                    for (index, source) in sources.iter().enumerate() {
                        out.line(&format!(
                            "v_and_or_b32 v{}, v{source}, s22, v{bias}",
                            af + 8 * tile + 2 * index
                        ));
                    }
                    for (index, source) in sources.iter().enumerate() {
                        out.line(&format!("v_lshrrev_b32 v{}, 8, v{source}", pt + index));
                    }
                    for index in 0..4 {
                        out.line(&format!(
                            "v_and_or_b32 v{}, v{}, s22, v{bias}",
                            af + 8 * tile + 2 * index + 1,
                            pt + index
                        ));
                    }
                    if fifth {
                        out.comment(
                            "The fifth bit of sub-block j is bit j of the value's byte of fifth bits;",
                        );
                        out.comment(
                            "placed at bit four of each half it makes the seed read 1024 + q exactly.",
                        );
                        let sub_block = 2 * pair + half;
                        for index in 0..4 {
                            let bits = qh + 4 * tile + index;
                            for (lane_byte, shift) in [(0, sub_block), (1, sub_block + 8)] {
                                out.line(&format!(
                                    "v_lshrrev_b32 v{}, {shift}, v{bits}",
                                    pt + index
                                ));
                                out.line(&format!("v_and_b32 v{0}, 0x00010001, v{0}", pt + index));
                                out.line(&format!(
                                    "v_lshl_or_b32 v{0}, v{1}, 4, v{0}",
                                    af + 8 * tile + 2 * index + lane_byte,
                                    pt + index
                                ));
                            }
                        }
                    }
                    out.comment(
                        "The seed's own value is removed before the scale is applied, not folded",
                    );
                    out.comment(
                        "into an additive term afterwards. Both `1024 + q` and `q` are exact in",
                    );
                    out.comment(
                        "half precision, so this subtraction is exact, whereas scaling first and",
                    );
                    out.comment("subtracting afterwards cancels away most of a small weight.");
                    for index in (0..8).filter(|_| q4_0) {
                        out.line(&format!(
                            "v_pk_add_f16 v{0}, v{0}, v{neg}",
                            af + 8 * tile + index
                        ));
                    }
                    for index in (0..8).filter(|_| q4_0) {
                        // `d` is the half the block's dword holds it in: low for an even block, high
                        // for an odd one; `d · (q − 8)` rounded once
                        let select = if block % 2 == 0 {
                            "op_sel_hi:[1,0]"
                        } else {
                            "op_sel:[0,1] op_sel_hi:[1,1]"
                        };
                        out.line(&format!(
                            "v_pk_mul_f16 v{0}, v{0}, v{1} {select}",
                            af + 8 * tile + index,
                            scales(set) + 8 * tile + block
                        ));
                    }
                    if !q4_0 {
                        out.line(&format!(
                            "v_cvt_f16_f32 v{}, v{}",
                            tmp + 1,
                            scales(set) + 8 * tile + block
                        ));
                        out.line(&format!(
                            "v_cvt_f16_f32 v{tmp}, v{}",
                            dmn + 8 * tile + block
                        ));
                    }
                    for index in (0..8).filter(|_| !q4_0) {
                        out.line(&format!(
                            "v_pk_add_f16 v{0}, v{0}, v{neg}",
                            af + 8 * tile + index
                        ));
                    }
                    for index in (0..8).filter(|_| !q4_0) {
                        out.line(&format!(
                            "v_pk_fma_f16 v{0}, v{0}, v{1}, v{tmp} op_sel_hi:[1,0,0]",
                            af + 8 * tile + index,
                            tmp + 1
                        ));
                    }
                }
                // **The matrix instructions read every token tile, so every token tile has to have
                // landed.** The partial wait above lets the nibble decode start on the half that has
                // arrived; it says nothing about the other half, and the decode between the two is not a
                // guarantee that the remaining loads finished, only a reason they usually had. Reading a
                // register a load is still writing is a race whichever way it lands, and this program
                // lost it on the last four tiles of every super-block of every row group of every layer.
                if half == 0 && banks == 1 {
                    out.line("s_wait_loadcnt 0x0");
                }
                for tile in 0..ROW_TILES {
                    for token in 0..TOKEN_TILES {
                        let target = acc + 8 * (tile * TOKEN_TILES + token);
                        out.line(&format!(
                            "v_wmma_f32_16x16x16_f16 v[{target}:{}], v[{}:{}], v[{}:{}], v[{target}:{}]",
                            target + 7,
                            af + 8 * tile,
                            af + 8 * tile + 3,
                            activation(block, token),
                            activation(block, token) + 3,
                            target + 7
                        ));
                    }
                }
                for tile in 0..ROW_TILES {
                    for token in 0..TOKEN_TILES {
                        let target = acc + 8 * (tile * TOKEN_TILES + token);
                        out.line(&format!(
                            "v_wmma_f32_16x16x16_f16 v[{target}:{}], v[{}:{}], v[{}:{}], v[{target}:{}]",
                            target + 7,
                            af + 8 * tile + 4,
                            af + 8 * tile + 7,
                            activation(block, token) + 4,
                            activation(block, token) + 7,
                            target + 7
                        ));
                    }
                }
            }
        }
    };
    if pipelined {
        let scales_of = |out: &mut Source, set: usize| {
            for tile in (0..ROW_TILES).filter(|_| !q4_0) {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{}, s[6:7]",
                    headers(set) + 4 * tile,
                    headers(set) + 4 * tile + 3,
                    wh + tile
                ));
            }
            for tile in (0..ROW_TILES).filter(|_| q4_0) {
                for block in 0..8 {
                    out.line(&format!(
                        "global_load_dword v{}, v{}, s[6:7] offset:{}",
                        scales(set) + 8 * tile + block,
                        wh + tile,
                        36 * (block / 2) + 16 * (block % 2)
                    ));
                }
            }
        };
        let step_on = |out: &mut Source, pointers: &[usize], by: &str| {
            for pointer in pointers {
                out.line(&format!("v_add_u32 v{pointer}, {by}, v{pointer}"));
            }
        };
        let weight_pointers: Vec<usize> = (0..ROW_TILES)
            .flat_map(|tile| [wh + tile, wq + tile])
            .collect();
        let activation_pointers: Vec<usize> = (0..TOKEN_TILES)
            .flat_map(|tile| [xq + tile, xq2 + tile])
            .collect();
        out.comment(
            "the first step's scales and weights; the weight pointers then name the next step",
        );
        scales_of(&mut out, 0);
        for pair in 0..4 {
            weights_of(&mut out, pair, 0);
        }
        step_on(&mut out, &weight_pointers, "s26");
        out.label(".Lsuperblock");
        for set in 0..2 {
            out.comment(&format!(
                "a step over register set {set}: its activations, then the next step's weights"
            ));
            for block in 0..8 {
                activations_of(&mut out, block);
            }
            out.line("s_add_u32 s21, s21, 1");
            out.line("s_cmp_lt_u32 s21, s10");
            out.line(&format!("s_cbranch_scc1 .Lahead_{set}"));
            out.line("s_wait_loadcnt 0x0");
            out.line(&format!("s_branch .Lheld_{set}"));
            out.label(&format!(".Lahead_{set}"));
            scales_of(&mut out, 1 - set);
            for pair in 0..4 {
                weights_of(&mut out, pair, 1 - set);
            }
            step_on(&mut out, &weight_pointers, "s26");
            out.comment("everything but the next step's loads has landed");
            // a `Q4_0` step's eight scale loads a row tile, or a `Q4_K` step's one header, beside its
            // eight weight loads
            out.line(&format!(
                "s_wait_loadcnt {:#x}",
                if q4_0 { 16 } else { 9 } * ROW_TILES
            ));
            out.label(&format!(".Lheld_{set}"));
            if !q4_0 {
                decode(&mut out, headers(set));
            }
            compute(&mut out, set, false);
            step_on(
                &mut out,
                &activation_pointers,
                &format!("{}", act(8 * 1024)),
            );
            out.line("s_cmp_lt_u32 s21, s10");
            if set == 0 {
                out.line("s_cbranch_scc0 .Lwalked");
            } else {
                out.line("s_cbranch_scc1 .Lsuperblock");
            }
        }
        out.label(".Lwalked");
    } else {
        compute(&mut out, 0, true);
        let weight_step = if split { "s29" } else { "s26" };
        for tile in 0..ROW_TILES {
            out.line(&format!("v_add_u32 v{0}, {weight_step}, v{0}", wh + tile));
            out.line(&format!("v_add_u32 v{0}, {weight_step}, v{0}", wq + tile));
        }
        let activation_step = act(8 * 1024) * if split { ROW_GROUPS } else { 1 };
        for tile in 0..TOKEN_TILES {
            out.line(&format!(
                "v_add_u32 v{0}, {activation_step}, v{0}",
                xq + tile
            ));
            out.line(&format!(
                "v_add_u32 v{0}, {activation_step}, v{0}",
                xq2 + tile
            ));
        }
        out.line("s_add_u32 s21, s21, 1");
        out.line(&format!(
            "s_cmp_lt_u32 s21, {}",
            if split { "s28" } else { "s10" }
        ));
        out.line("s_cbranch_scc1 .Lsuperblock");
    }
    if split {
        // **The partial sums, folded in a fixed order.**
        //
        // Eight waves hold eight eighths of one contraction and the answer is their sum. A tree
        // halves the waves each round: four write their accumulators to local memory, four read and
        // add, then two, then one. Every round writes the *same* region, which costs a second
        // barrier — the next round's writers were this round's readers and must not overtake the
        // others — and buys back the local memory a region a round would have taken. That memory is
        // the occupancy: at fourteen kibibytes a workgroup the thirty-two-token tile fell from
        // `494 GB/s` to `365`, and at eight it does not.
        //
        // **The order is fixed and that is the point.** A sum of eight partials is not the sum of
        // four thousand terms taken in a row, so this changes the rounding; what it must not do is
        // change it differently from one run to the next. The frozen tokens are what says whether
        // the change is visible at all.
        let registers = 8 * ROW_TILES * TOKEN_TILES;
        let quads = registers / 4;
        let slot = quads * 512;
        out.comment("this lane's sixteen bytes inside a slot, and this wave's slot");
        out.line(&format!("v_lshlrev_b32 v{pt}, 4, v1"));
        out.line(&format!("v_mul_u32_u24 v{}, {slot}, v2", pt + 1));
        out.line(&format!("v_add_u32 v{}, v{pt}, v{}", pt + 1, pt + 1));
        let mut half = ROW_GROUPS / 2;
        while half >= 1 {
            let writer = -(half as isize) * slot as isize;
            out.comment(&format!(
                "round of {half}: waves {half} to {} write, waves 0 to {} read and add",
                2 * half - 1,
                half - 1
            ));
            out.line(&format!("v_add_u32 v{}, {writer}, v{}", pt + 2, pt + 1));
            out.line("s_mov_b32 s30, exec_lo");
            out.line(&format!("v_cmp_le_u32 vcc_lo, {half}, v2"));
            out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
            if 2 * half < ROW_GROUPS {
                out.line(&format!("v_cmp_gt_u32 vcc_lo, {}, v2", 2 * half));
                out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
            }
            for quad in 0..quads {
                out.line(&format!(
                    "ds_store_b128 v{}, v[{}:{}] offset:{}",
                    pt + 2,
                    acc + 4 * quad,
                    acc + 4 * quad + 3,
                    quad * 512
                ));
            }
            out.line("s_wait_dscnt 0x0");
            out.line("s_mov_b32 exec_lo, s30");
            out.line("s_barrier_signal -1");
            out.line("s_barrier_wait 0xffff");
            out.line(&format!("v_mov_b32 v{}, v{}", pt + 2, pt + 1));
            out.line("s_mov_b32 s30, exec_lo");
            out.line(&format!("v_cmp_gt_u32 vcc_lo, {half}, v2"));
            out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
            for quad in 0..quads {
                out.line(&format!(
                    "ds_load_b128 v[{}:{}], v{} offset:{}",
                    b + 4 * quad,
                    b + 4 * quad + 3,
                    pt + 2,
                    quad * 512
                ));
            }
            out.line("s_wait_dscnt 0x0");
            for register in 0..registers {
                out.line(&format!(
                    "v_add_f32 v{0}, v{1}, v{0}",
                    acc + register,
                    b + register
                ));
            }
            out.line("s_mov_b32 exec_lo, s30");
            half /= 2;
            if half >= 1 {
                out.comment("nobody writes the region again until everybody has read it");
                out.line("s_barrier_signal -1");
                out.line("s_barrier_wait 0xffff");
            }
        }
        out.comment("and only the wave that holds the whole sum writes it");
        out.line("v_cmp_gt_u32 vcc_lo, 1, v2");
        out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    }
    if glu {
        out.comment("past the gate's walk: its sums into local memory, the pointers back, and the up plane walked");
        out.line("s_cmp_eq_u32 s42, 0");
        out.line("s_cbranch_scc0 .Lup_walked");
        out.comment("the matrix steps' sums settled before another unit reads them");
        out.line("s_nop 7");
        out.line(&format!("v_lshlrev_b32 v{pt}, 2, v0"));
        for index in 0..glu_sums {
            out.line(&format!(
                "ds_store_b32 v{pt}, v{} offset:{}",
                acc + index,
                index * 256
            ));
        }
        for (slot, register) in glu_pointers.iter().enumerate() {
            out.line(&format!(
                "ds_load_b32 v{register}, v{pt} offset:{}",
                (glu_sums + slot) * 256
            ));
        }
        out.comment("no load of the gate's walk may land in a register the up's walk reads");
        out.line("s_wait_loadcnt 0x0");
        out.line("s_wait_dscnt 0x0");
        out.line("s_mov_b32 s6, s38");
        out.line("s_mov_b32 s7, s39");
        out.line("s_mov_b32 s42, 1");
        out.line("s_branch .Lplane");
        out.label(".Lup_walked");
        out.comment("the gate's sums back beside the up's");
        out.line(&format!("v_lshlrev_b32 v{pt}, 2, v0"));
        for index in 0..glu_sums {
            out.line(&format!(
                "ds_load_b32 v{}, v{pt} offset:{}",
                b + index,
                index * 256
            ));
        }
        out.line("s_wait_dscnt 0x0");
        if tile_glu {
            out.comment("every column holds a row of the tile: lane = column + 16 * (which eight), sixteen bytes a lane");
            out.line(&format!("v_lshl_add_u32 v{}, v4, 4, v3", tmp + 2));
            out.line(&format!("v_lshlrev_b32 v{0}, 4, v{0}", tmp + 2));
        } else {
            out.comment("only column zero holds the tile's row");
            out.line("v_cmp_eq_u32 vcc_lo, 0, v3");
            out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
            out.line(&format!("v_lshlrev_b32 v{}, 3, v4", tmp + 2));
        }
        let t = b + glu_sums;
        for tile in 0..ROW_TILES {
            let gate = b + 8 * tile;
            let up = acc + 8 * tile;
            out.comment(&format!(
                "row tile {tile}: SiluHalf's operations in its order: g * -log2(e), exp, + 1, rcp, g * u, * rcp"
            ));
            for index in 0..8 {
                // `g · s` with the constant as the first operand, the only one a literal may be: the same product
                out.line(&format!(
                    "v_mul_f32 v{}, {:#010x}, v{}",
                    t + index,
                    (-std::f32::consts::LOG2_E).to_bits(),
                    gate + index
                ));
            }
            for index in 0..8 {
                out.line(&format!("v_exp_f32 v{0}, v{0}", t + index));
            }
            for index in 0..8 {
                out.line(&format!("v_add_f32 v{0}, 1.0, v{0}", t + index));
            }
            for index in 0..8 {
                out.line(&format!("v_rcp_f32 v{0}, v{0}", t + index));
            }
            for index in 0..8 {
                out.line(&format!(
                    "v_mul_f32 v{0}, v{0}, v{1}",
                    gate + index,
                    up + index
                ));
            }
            for index in 0..8 {
                out.line(&format!(
                    "v_mul_f32 v{0}, v{0}, v{1}",
                    gate + index,
                    t + index
                ));
            }
            out.comment(
                "half precision in the single-token products' order: 0, 2, 1, 3, 4, 6, 5, 7",
            );
            for (slot, element) in [0, 2, 1, 3, 4, 6, 5, 7].iter().enumerate() {
                out.line(&format!(
                    "v_cvt_f16_f32 v{}, v{}",
                    t + 8 + slot,
                    gate + element
                ));
            }
            for pair in 0..4 {
                out.line(&format!(
                    "v_pack_b32_f16 v{}, v{}, v{}",
                    t + 16 + pair,
                    t + 8 + 2 * pair,
                    t + 9 + 2 * pair
                ));
            }
            if tile_glu {
                out.comment("the tile's group: the row tile's 128-column step (4,096 bytes), its run of sixteen (512), the lane");
                out.line(&format!("v_add_u32 v{tmp}, {}, v{rowb}", 16 * tile));
                out.line(&format!("v_lshrrev_b32 v{}, 7, v{tmp}", tmp + 1));
                out.line(&format!("v_lshlrev_b32 v{0}, 12, v{0}", tmp + 1));
                out.line(&format!("v_bfe_u32 v{tmp}, v{tmp}, 4, 3"));
                out.line(&format!("v_lshl_add_u32 v{tmp}, v{tmp}, 9, v{}", tmp + 1));
                out.line(&format!("v_add_u32 v{tmp}, v{tmp}, v{}", tmp + 2));
            } else {
                out.comment("the rows' halves: (row base + 16 * tile + 8 * lane half) * 2");
                out.line(&format!("v_add_u32 v{tmp}, v{rowb}, v{}", tmp + 2));
                if tile > 0 {
                    out.line(&format!("v_add_u32 v{tmp}, {}, v{tmp}", 16 * tile));
                }
                out.line(&format!("v_lshlrev_b32 v{tmp}, 1, v{tmp}"));
            }
            out.line(&format!(
                "global_store_dwordx4 v{tmp}, v[{}:{}], s[4:5]",
                t + 16,
                t + 19
            ));
        }
        out.line("s_endpgm");
        return out.finish();
    }
    out.comment("the result, token major");
    if flat {
        out.comment(
            "Every column of the tile answered the same token, so only the first is written",
        );
        out.comment("and the buffer downstream holds one token rather than sixteen copies of it.");
        out.line("v_cmp_eq_u32 vcc_lo, 0, v3");
        out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    }
    out.line(&format!("v_lshlrev_b32 v{}, 3, v4", tmp + 2));
    for tile in 0..ROW_TILES {
        for token in 0..TOKEN_TILES {
            let source = acc + 8 * (tile * TOKEN_TILES + token);
            out.line(&format!("v_add_u32 v{tmp}, v{tbase}, v3"));
            if token > 0 {
                out.line(&format!("v_add_u32 v{tmp}, {}, v{tmp}", 16 * token));
            }
            out.line(&format!("v_mul_lo_u32 v{tmp}, s11, v{tmp}"));
            out.line(&format!("v_add_u32 v{}, v{rowb}, v{}", tmp + 1, tmp + 2));
            if tile > 0 {
                out.line(&format!("v_add_u32 v{0}, {1}, v{0}", tmp + 1, 16 * tile));
            }
            out.line(&format!("v_add_u32 v{tmp}, v{}, v{tmp}", tmp + 1));
            out.line(&format!("v_lshlrev_b32 v{tmp}, 2, v{tmp}"));
            let plain = format!(".Lstore_{tile}_{token}");
            out.line("s_cmp_eq_u32 s44, 0");
            out.line(&format!("s_cbranch_scc1 {plain}"));
            out.comment("the residual: what the output holds plus the product, one addition each");
            out.line(&format!(
                "global_load_dwordx4 v[{b}:{}], v{tmp}, s[4:5]",
                b + 3
            ));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{tmp}, s[4:5] offset:16",
                b + 4,
                b + 7
            ));
            out.line("s_wait_loadcnt 0x0");
            for index in 0..8 {
                out.line(&format!(
                    "v_add_f32 v{0}, v{1}, v{0}",
                    source + index,
                    b + index
                ));
            }
            out.label(&plain);
            out.line(&format!(
                "global_store_dwordx4 v{tmp}, v[{source}:{}], s[4:5]",
                source + 3
            ));
            out.line(&format!(
                "global_store_dwordx4 v{tmp}, v[{}:{}], s[4:5] offset:16",
                source + 4,
                source + 7
            ));
        }
    }
    if mirrored {
        out.comment("**the same rows into the mirror**, the tile's tokens below the mirror's (the pass's real rows), as");
        out.comment("f32 rows or, under the BF16 exchange, two bytes a value at half the offset");
        out.line("s_mov_b32 s48, exec_lo");
        super::gemm_mxfp4::mirror_block(&mut out, (b, b + 1), |out, bf16| {
            for tile in 0..ROW_TILES {
                for token in 0..TOKEN_TILES {
                    let source = acc + 8 * (tile * TOKEN_TILES + token);
                    // (every lane back before its token is computed: the last tile's mask may have left none)
                    out.line("s_mov_b32 exec_lo, s48");
                    out.line(&format!("v_add_u32 v{tmp}, v{tbase}, v3"));
                    if token > 0 {
                        out.line(&format!("v_add_u32 v{tmp}, {}, v{tmp}", 16 * token));
                    }
                    out.line(&format!("v_cmp_gt_u32 vcc_lo, s33, v{tmp}"));
                    out.line("s_and_b32 exec_lo, s48, vcc_lo");
                    out.line(&format!("v_mul_lo_u32 v{tmp}, s11, v{tmp}"));
                    out.line(&format!("v_add_u32 v{}, v{rowb}, v{}", tmp + 1, tmp + 2));
                    if tile > 0 {
                        out.line(&format!("v_add_u32 v{0}, {1}, v{0}", tmp + 1, 16 * tile));
                    }
                    out.line(&format!("v_add_u32 v{tmp}, v{}, v{tmp}", tmp + 1));
                    out.line(&format!("v_lshlrev_b32 v{tmp}, 2, v{tmp}"));
                    super::gemm_mxfp4::mirror_store(out, source, tmp, bf16);
                }
            }
        });
        out.label(".Lnomirror");
        out.line("s_mov_b32 exec_lo, s48");
    }
    if flat_experts == Some(FlatExperts::Down) {
        combine_after_down(&mut out);
    }
    out.line("s_wait_loadcnt 0x0");
    out.line("s_endpgm");
    out.finish()
}

/// **The combine, run by the last wave to store a row group of the one-row down product** (the decode fusion
/// series): `MoeCombine`'s arithmetic over the group's thirty-two elements, so the combine's own dispatch is gone.
///
/// **Its row into a pair's peer slot as well** (the pair decode series of 2026-12-17): where the mirror at
/// [`super::gemm_mxfp4::MIRROR_ARGUMENT`] is not zero, a row below the rows at
/// [`super::gemm_mxfp4::MIRROR_ROWS_ARGUMENT`] is stored there too, at its row-major place, as `f32` values or, under
/// [`super::gemm_mxfp4::MIRROR_BF16`], each rounded to BF16 as `PackBf16` rounds it, two bytes a value: the pack's
/// dispatch is gone.
///
/// Kernarg (zero at `0x38`: no combine): `0x38` the first row out, `0x40` the first residual row, `0x48` the routes,
/// `0x50` the places, `0x58` a counter a row group of each row (zero between steps, set back by the wave that
/// combines), `0x60` the width `n`, `0x64` the tiles that store a row (its experts, a power of two). Tile `t` belongs
/// to row `t / tiles` ([`EXPERT_PAIRS_A_ROW`]'s layout), whose rows out and in, route, places and counters are its own. Every wave of every tile stores its sixteen rows, waits for
/// them and announces itself through the group's device-scope counter; the one that finds it was the last of
/// `tiles · waves` reads the eight experts' rows back from the level-two cache and writes, an element a lane,
/// `x + ((((+0 + f32(w0 · y0)) + f32(w1 · y1)) + …)` over the row's slots in their order (ascending expert, the
/// places' order), each product and each sum rounded apart and single-precision denormals kept, as `MoeCombine` does.
/// No wave waits on another.
fn combine_after_down(out: &mut Source) {
    out.comment("the combine of the row's experts, by the last wave to store this row group");
    out.line("s_load_dwordx8 s[48:55], s[0:1], 0x38");
    out.line("s_load_dwordx4 s[56:59], s[0:1], 0x58");
    out.line("s_load_dwordx2 s[78:79], s[0:1], 0x0");
    out.comment("s[80:81] the mirror (zero none), s82 its rows and the BF16 exchange's bit");
    out.line(&format!(
        "s_load_dwordx2 s[80:81], s[0:1], {:#x}",
        super::gemm_mxfp4::MIRROR_ARGUMENT
    ));
    out.line(&format!(
        "s_load_dword s82, s[0:1], {:#x}",
        super::gemm_mxfp4::MIRROR_ROWS_ARGUMENT
    ));
    out.line("s_wait_kmcnt 0x0");
    out.line("s_cmp_eq_u64 s[48:49], 0");
    out.line("s_cbranch_scc1 .Lcombined");
    out.comment("the tile's row r = tile / tiles a row: its route (64 bytes a row), places (32), rows out and in (4 n)");
    out.line("s_ff1_i32_b32 s77, s59");
    out.line("s_lshr_b32 s76, s15, s77");
    out.line("s_mov_b32 s83, s76");
    out.line(&format!(
        "s_lshl_b32 s77, s76, {}",
        (2 * EXPERT_PAIRS_A_ROW * 4).trailing_zeros()
    ));
    out.line("s_add_u32 s52, s52, s77");
    out.line("s_addc_u32 s53, s53, 0");
    out.line(&format!(
        "s_lshl_b32 s77, s76, {}",
        (EXPERT_PAIRS_A_ROW * 4).trailing_zeros()
    ));
    out.line("s_add_u32 s54, s54, s77");
    out.line("s_addc_u32 s55, s55, 0");
    out.line("s_mul_i32 s77, s76, s58");
    out.line("s_lshl_b32 s77, s77, 2");
    out.line("s_add_u32 s48, s48, s77");
    out.line("s_addc_u32 s49, s49, 0");
    out.line("s_add_u32 s50, s50, s77");
    out.line("s_addc_u32 s51, s51, 0");
    out.comment("its counter: row r's row group, n / 32 groups a row");
    out.line(&format!(
        "s_lshr_b32 s77, s58, {}",
        EXPERT_FLAT_GROUP_ROWS.trailing_zeros()
    ));
    out.line("s_mul_i32 s77, s77, s76");
    out.line("s_add_u32 s77, s77, s16");
    out.comment("this wave's rows are in the level-two cache before it announces itself");
    out.line("s_wait_storecnt 0x0");
    out.line("s_mov_b32 exec_lo, 1");
    out.line("s_lshl_b32 s76, s77, 2");
    out.line("v_mov_b32 v1, s76");
    out.line("v_mov_b32 v3, 1");
    out.line("global_atomic_add_u32 v2, v1, v3, s[56:57] th:TH_ATOMIC_RETURN scope:SCOPE_DEV");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_readfirstlane_b32 s76, v2");
    out.line("s_add_u32 s76, s76, 1");
    out.line(&format!("s_mul_i32 s77, s59, {FLAT_WAVES}"));
    out.line("s_cmp_lg_u32 s76, s77");
    out.line("s_cbranch_scc1 .Lcombined");
    out.comment(
        "the last: the counter back to zero for the next step, every other wave is past it",
    );
    out.line("v_mov_b32 v3, 0");
    out.line("global_store_dword v1, v3, s[56:57] scope:SCOPE_DEV");
    out.line("s_mov_b32 exec_lo, -1");
    out.comment("the row's eight weights (past its eight ids) and the eight sorted rows its slots landed on");
    out.line("s_load_dwordx8 s[60:67], s[52:53], 0x20");
    out.line("s_load_dwordx8 s[68:75], s[54:55], 0x0");
    out.line("v_and_b32 v5, 31, v0");
    out.line("v_add_u32 v5, s17, v5");
    out.line("s_wait_kmcnt 0x0");
    for slot in 0..8 {
        out.line(&format!("s_mul_i32 s76, s{}, s58", 68 + slot));
        out.line("v_add_u32 v7, s76, v5");
        out.line("v_lshlrev_b32 v7, 2, v7");
        out.line(&format!(
            "global_load_dword v{}, v7, s[78:79] scope:SCOPE_DEV",
            10 + slot
        ));
    }
    out.line("v_lshlrev_b32 v6, 2, v5");
    out.line("global_load_dword v4, v6, s[50:51] scope:SCOPE_DEV");
    out.line("s_wait_loadcnt 0x0");
    out.comment("MoeCombine keeps single-precision denormals; this product flushes them");
    out.line("s_denorm_mode 0xf");
    out.comment("from +0, the slots in ascending expert order, each product rounded then added");
    out.line("v_mov_b32 v2, 0");
    for slot in 0..8 {
        out.line(&format!("v_mul_f32 v{0}, s{1}, v{0}", 10 + slot, 60 + slot));
        out.line(&format!("v_add_f32 v2, v2, v{}", 10 + slot));
    }
    out.line("v_add_f32 v4, v4, v2");
    out.line("global_store_dword v6, v4, s[48:49]");
    out.comment("**the same row into the mirror** (a pair's peer slot), a row below the mirror's rows (the pass's real");
    out.comment("rows): its f32 values, or under the BF16 exchange each rounded as PackBf16 rounds it, two bytes a value");
    out.line("s_cmp_eq_u64 s[80:81], 0");
    out.line("s_cbranch_scc1 .Lcombined");
    out.line(&format!(
        "s_bitcmp1_b32 s82, {}",
        super::gemm_mxfp4::MIRROR_BF16_BIT
    ));
    out.line("s_cselect_b32 s84, 1, 2");
    out.line(&format!(
        "s_bitset0_b32 s82, {}",
        super::gemm_mxfp4::MIRROR_BF16_BIT
    ));
    out.line("s_cmp_ge_u32 s83, s82");
    out.line("s_cbranch_scc1 .Lcombined");
    out.comment("row r's first value at r * n values, s84 bytes a value");
    out.line("s_mul_i32 s85, s83, s58");
    out.line("s_lshl_b32 s85, s85, s84");
    out.line("s_add_u32 s80, s80, s85");
    out.line("s_addc_u32 s81, s81, 0");
    out.line("s_cmp_eq_u32 s84, 1");
    out.line("s_cbranch_scc1 .Lmirrorbf16");
    out.line("global_store_dword v6, v4, s[80:81]");
    out.line("s_branch .Lcombined");
    out.label(".Lmirrorbf16");
    super::exchange_bf16::round(out, 4, 8);
    out.line("v_lshrrev_b32 v8, 16, v8");
    out.line("v_lshrrev_b32 v7, 1, v6");
    out.line("global_store_short v7, v8, s[80:81]");
    out.label(".Lcombined");
}

#[cfg(test)]
mod tests {
    use crate::kernels::lane::{Lane, Mode};
    use std::collections::HashSet;
    use tenta_quant::{
        BlockDecodeBudget, BlockDecodeLimits, BlockInput, NumericRegistry, RegisteredSemanticRef,
        ScalarByteOrder, decode_block, standard_alias,
    };

    /// **Every `Q5_K` product the engine dispatches places each value's fifth bit where the
    /// registry decode reads it** (TF-P02-079 review, coverage).
    ///
    /// The emitted program is run on the CPU by the lane interpreter in its partial mode: only
    /// the integer unpack is executed, over one lane whose weight loads are pinned to a `Q5_K`
    /// block at that lane's byte positions (zero and eight). The block has `d = 1`, no minimum and
    /// every sub-block scale one, so the registry decodes each value to its five-bit code `q`.
    /// Each operand register is captured as the unpack leaves it — right before the seed is
    /// subtracted — and each of its half-precision halves must read `1024 + q`, i.e. `0x6400 | q`,
    /// for the element its nibble byte, its half and its sub-block pair name.
    ///
    /// **Mutation.** Shift the fifth bits by `sub_block + 1`, take the high byte's bits from the
    /// low byte's shift, read the fifth bits from another offset, or place them at bit three: a
    /// half differs and this fails.
    #[test]
    fn every_q5_product_places_the_fifth_bits_as_the_registry_decodes_them() {
        let registry = NumericRegistry::with_standard_formats().expect("the registry");
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-q5-k").expect("the Q5_K alias"))
                .expect("the Q5_K body"),
        )
        .expect("the Q5_K reference");
        let mut block = [0_u8; 176];
        block[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        // scales: sub-blocks 0..4 take the low six bits of bytes 0..4, their minimums bytes 4..8;
        // sub-blocks 4..8 the low nibble of bytes 8..12 and their minimums its high nibble
        block[4..8].fill(1);
        block[12..16].fill(0x01);
        let mut seed = 0x9e37_79b9_u32;
        for byte in &mut block[16..] {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            *byte = seed as u8;
        }
        let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks: 1,
            input_bytes: 176,
            output_elements: 256,
        });
        let mut decoded = [0_u32; 256];
        decode_block(
            &registry,
            &storage,
            BlockInput {
                bytes: &block,
                offset: 0,
                order: ScalarByteOrder::Little,
            },
            &mut decoded,
            &mut budget,
        )
        .expect("a Q5_K block");
        let code = |element: usize| {
            let value = f32::from_bits(decoded[element]);
            assert!(value.fract() == 0.0 && (0.0..32.0).contains(&value));
            value as u32
        };
        for (token_tiles, flat, hoist) in [
            (4, false, true),
            (1, true, false),
            (1, false, true),
            (2, false, true),
        ] {
            let program = super::write_q5(token_tiles, 1, flat, hoist);
            for lane_byte in [0_usize, 8] {
                let base = 0x1000_usize;
                let mut memory = vec![0_u8; 0x2000];
                memory[base..base + 176].copy_from_slice(&block);
                let mut lane = Lane::new(memory);
                lane.pinned_weights = Some((base + 48 + lane_byte) as u64);
                let mut operands: HashSet<String> = HashSet::new();
                let mut captured: Vec<u32> = Vec::new();
                lane.run(&program, Mode::Partial, &mut |line, lane| {
                    let words: Vec<&str> = line
                        .split([' ', ','])
                        .filter(|word| !word.is_empty())
                        .collect();
                    if words.first() == Some(&"v_and_or_b32") && words.get(3) == Some(&"s22") {
                        operands.insert(words[1].to_string());
                    }
                    if words.first() == Some(&"v_pk_add_f16") && operands.contains(words[1]) {
                        let index: usize = words[1][1..].parse().unwrap();
                        captured.push(lane.v[index]);
                    }
                });
                assert_eq!(
                    captured.len(),
                    64,
                    "eight operands for each of the eight sub-blocks"
                );
                for (at, word) in captured.iter().enumerate() {
                    let (sub_block, register) = (at / 8, at % 8);
                    let (pair, half) = (sub_block / 2, sub_block % 2);
                    let (index, byte_lane) = (register / 2, register % 2);
                    for word_half in 0..2 {
                        let byte = byte_lane + 2 * word_half;
                        let position = if index < 2 {
                            4 * index + byte
                        } else {
                            16 + 4 * (index - 2) + byte
                        };
                        let element = 64 * pair + 32 * half + lane_byte + position;
                        let expected = 0x6400 | code(element);
                        let got = (word >> (16 * word_half)) & 0xffff;
                        assert_eq!(
                            got, expected,
                            "shape {token_tiles}/{flat}/{hoist} lane byte {lane_byte} sub-block \
                             {sub_block} register {register} half {word_half}: element {element}"
                        );
                    }
                }
            }
        }
    }

    /// **Every `Q5_K` product unpacks the super-block scale, the six-bit sub-block scales and
    /// minimums, and folds them into the operand as the registry decode reads them** (TF-P02-079
    /// second review, LOW).
    ///
    /// A block with a random `d`, `dmin`, twelve scale bytes and codes is run through the emitted
    /// header unpack and operand scaling by the lane interpreter. The registry supplies each
    /// sub-block's scale and minimum and each value's code independently — by decoding the block
    /// with `d = 1, dmin = 0` and all codes one (the scale), with `d = 0, dmin = 1` (the minimum),
    /// and with `d = 1, dmin = 0` (scale times code). Each operand half must then be the one half
    /// rounding of `q · half(d · sc) + half(−dmin · m)`, the arithmetic the program's comments
    /// state.
    ///
    /// **Mutation.** Read a scale from the minimum's bits, shift the upper four sub-blocks' high
    /// bits from the wrong place, or drop the minimum's sign: a half differs and this fails.
    #[test]
    fn every_q5_product_scales_its_operands_as_the_registry_decodes_them() {
        use crate::kernels::lane::{f16_to_f32, f64_to_f16};
        let registry = NumericRegistry::with_standard_formats().expect("the registry");
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-q5-k").expect("the Q5_K alias"))
                .expect("the Q5_K body"),
        )
        .expect("the Q5_K reference");
        let decode = |block: &[u8; 176]| {
            let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
                blocks: 1,
                input_bytes: 176,
                output_elements: 256,
            });
            let mut out = [0_u32; 256];
            decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: block,
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut out,
                &mut budget,
            )
            .expect("a Q5_K block");
            out.map(f32::from_bits)
        };
        let mut seed = 0x1234_5678_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as u8
        };
        let mut block = [0_u8; 176];
        for byte in &mut block[4..] {
            *byte = next();
        }
        // every sub-block scale's low bits nonzero, so a code can be read back from scale · code
        for byte in &mut block[4..8] {
            *byte |= 1;
        }
        for byte in &mut block[12..16] {
            *byte |= 1;
        }
        block[0..2].copy_from_slice(&0x2e66_u16.to_le_bytes()); // d ≈ 0.1
        block[2..4].copy_from_slice(&0x2a3d_u16.to_le_bytes()); // dmin ≈ 0.045
        let with = |d: u16, dmin: u16, codes_one: bool| {
            let mut variant = block;
            variant[0..2].copy_from_slice(&d.to_le_bytes());
            variant[2..4].copy_from_slice(&dmin.to_le_bytes());
            if codes_one {
                variant[16..48].fill(0);
                variant[48..176].fill(0x11);
            }
            decode(&variant)
        };
        let scales = with(0x3c00, 0, true);
        let minimums = with(0, 0x3c00, false);
        let products = with(0x3c00, 0, false);
        let (d, dmin) = (f16_to_f32(0x2e66), f16_to_f32(0x2a3d));
        let expected = |element: usize| {
            let scale = scales[element];
            let minimum = -minimums[element];
            assert!(scale > 0.0 && minimum >= 0.0);
            let code = products[element] / scale;
            assert!(code.fract() == 0.0 && (0.0..32.0).contains(&code), "{code}");
            let scaled = f16_to_f32(f64_to_f16(f64::from(d * scale)));
            let shifted = f16_to_f32(f64_to_f16(f64::from(-dmin * minimum)));
            f64_to_f16(f64::from(code) * f64::from(scaled) + f64::from(shifted))
        };
        for (token_tiles, flat, hoist) in [
            (4, false, true),
            (1, true, false),
            (1, false, true),
            (2, false, true),
        ] {
            let program = super::write_q5(token_tiles, 1, flat, hoist);
            for lane_byte in [0_usize, 8] {
                let base = 0x1000_usize;
                let mut memory = vec![0_u8; 0x2000];
                memory[base..base + 176].copy_from_slice(&block);
                let mut lane = Lane::new(memory);
                lane.pinned_weights = Some((base + 48 + lane_byte) as u64);
                lane.pinned_headers = Some(base as u64);
                let mut pending: Vec<usize> = Vec::new();
                let mut captured: Vec<u32> = Vec::new();
                lane.run(&program, Mode::Partial, &mut |line, lane| {
                    let fma = line.starts_with("v_pk_fma_f16 ");
                    if pending.len() == 8 && !fma {
                        captured.extend(pending.iter().map(|register| lane.v[*register]));
                        pending.clear();
                    }
                    if fma {
                        let register = line["v_pk_fma_f16 v".len()..]
                            .split(',')
                            .next()
                            .and_then(|index| index.parse().ok())
                            .expect("a destination");
                        pending.push(register);
                    }
                });
                assert_eq!(
                    captured.len(),
                    64,
                    "eight operands for each of the eight sub-blocks"
                );
                for (at, word) in captured.iter().enumerate() {
                    let (sub_block, register) = (at / 8, at % 8);
                    let (pair, half) = (sub_block / 2, sub_block % 2);
                    let (index, byte_lane) = (register / 2, register % 2);
                    for word_half in 0..2 {
                        let byte = byte_lane + 2 * word_half;
                        let position = if index < 2 {
                            4 * index + byte
                        } else {
                            16 + 4 * (index - 2) + byte
                        };
                        let element = 64 * pair + 32 * half + lane_byte + position;
                        assert_eq!(
                            (word >> (16 * word_half)) & 0xffff,
                            u32::from(expected(element)),
                            "shape {token_tiles}/{flat}/{hoist} lane byte {lane_byte} sub-block \
                             {sub_block} register {register} half {word_half}: element {element}"
                        );
                    }
                }
            }
        }
    }
}
