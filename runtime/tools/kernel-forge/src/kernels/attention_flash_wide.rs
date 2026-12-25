// =============================================================================
// File: attention_flash_wide.rs
// Description: The prompt attention of a head of two hundred and fifty-six elements on the matrix unit. One wave owns sixteen query tokens of one head and walks the key history in sixteen-key tiles, which is the shape the reference runs and the shape this tree's Bielik prefill already has at half the head width. The head is twice as wide, so the key and value operands are staged eight dimension tiles at a time instead of being held whole.
// Example: kernel-forge attention-flash-wide backends/amd/asm/attention_flash_wide_gfx1201_v1.s
// =============================================================================

use super::BLOCK_POSITIONS;
use crate::asm::Source;

/// Query tokens and keys in one matrix tile.
const TILE: usize = 16;
/// **Workgroups the DFlash drafter's attention cuts each head's key walk into** (TF-P02-095 S18):
/// thirty-two heads of a draft block were thirty-two workgroups of one wave on sixty-four compute
/// units, each walking a window of up to 2,048 keys one dependent tile at a time.
pub const DFLASH_KEY_SPLITS: usize = 8;
/// Bytes one split of one head publishes its accumulator in: eight dimension tiles of 32 lanes'
/// eight values.
const SPLIT_SLOT: usize = 8 * 32 * 8 * 4;
/// Bytes one split of one head publishes its maximum and total in, a pair a lane.
const SPLIT_PAIR: usize = 32 * 8;
/// **The scratch one draft dispatch's splits publish through**, a seat's region: every head's
/// splits' accumulators, then their maxima and totals, then one arrival counter a head.
pub const DFLASH_SPLIT_REGION: usize =
    (32 * DFLASH_KEY_SPLITS * (SPLIT_SLOT + SPLIT_PAIR) + 32 * 4).next_multiple_of(4096);
/// Where the scratch region of a split draft attention lives in its argument block: the eight
/// bytes after the block-table row.
pub const DFLASH_SPLIT_ARGUMENT: usize = 40;
/// Elements one cache position occupies: the key heads of one position, side by side. The same
/// for both geometries below, which is what lets them share the cache programs.
const KV_STRIDE: usize = 1024;

/// **A model's attention shape, multiplied into the machine code.** Every field appears as an
/// immediate, so a program emitted for one geometry addresses that model's buffers and no other.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Geometry {
    /// Elements of one head.
    head_dim: usize,
    /// Elements one token of the query occupies: the query heads side by side.
    query_stride: usize,
    /// Query heads sharing one key head.
    group: usize,
    /// Query heads.
    heads: usize,
    /// Elements one cache position occupies: the key heads side by side.
    kv_stride: usize,
    /// Whether a query sees only the keys up to its own position. A bidirectional encoder's does
    /// not: every query sees every key of the chunk (TF-P02-079, Nemotron).
    causal: bool,
    /// Inclusive local attention radius, or the whole input.
    radius: Option<usize>,
    /// Two waves sum partial scores across a physically wider head.
    split_head: bool,
    /// The model can define attention scores without the usual width scaling.
    unit_scale: bool,
    /// **A workgroup is the query heads sharing one key head** (TF-P02-095 S17): one wave a head,
    /// the same sixteen query tokens, and each key tile staged once through the group segment for
    /// all of them instead of read by every wave from memory.
    grouped: bool,
    /// **Workgroups a head's key walk is cut into** (TF-P02-095 S18): one walks every key tile; more
    /// walk a run of them each, publish their partial maximum, total and accumulator, and the last
    /// to arrive folds them in split order.
    key_splits: usize,
    /// **One sequence slice of a tensor-parallel grid** (ADR-0049 slice S24-8): the card's cache
    /// holds every `s`-th block of a seat, compacted, so the walk reads its table entry by entry
    /// while the true position of tile `i` is `16·(c + i·s)` (`c` and `s` arguments), which is what
    /// the causal bound and the walk's end read. Nothing is normalized: the record of every query
    /// and head is its accumulator, maximum and total, for the merge across the slices.
    grid: bool,
    /// **Query tiles one seat's slot of an all-seats dispatch holds** (Gemma 4's waves, ADR-0016
    /// amendment of 2026-12-02): a seat's rows are up to this many tiles of sixteen, and a workgroup
    /// whose tile starts past its seat's tokens ends at once. One for a draft block.
    seat_tiles: usize,
    /// **Pairs of waves a workgroup's key walk is shared by, over fixed ranges of the absolute key
    /// grid** (Gemma 4's full layers, 2026-12-03): see [`Walk`]. `None` walks one pair over every tile.
    walk: Option<Walk>,
    /// **The output also stored as the products' half-precision tile** (Gemma 4's waves, 2026-12-03):
    /// each stored row rounded by `v_cvt_f16_f32` at its place in `PrefillHalf`'s lane-major tile of
    /// the rows' width (`heads · head_dim`), the tile's address at the seat record's `0x28` and the
    /// seat's first row's token of the tile at `0x3c`; a null tile stores none. The output projection
    /// then reads the tile without a `PrefillHalf` pass of its own, bit for bit.
    tile_out: bool,
    /// **The qwen4exp sparse attention's cache** (ADR-0068 §9): a pool block's key rows are its sixteen positions' and
    /// then its block keys' rows (the key block `16 · KV_ROW + 512` halves, the value block `16 · KV_ROW`), and a query
    /// sees a key only where its row of the mask (`0x40`, a row's words at `0x48`; one row a token of the chunk) selects
    /// the key's block of four. A null mask selects every block: the program's bits are then the dense walk's.
    /// **A tile no row of the wave's sixteen sees is skipped whole** (its loads, products and softmax update): each
    /// row's mask word is read a word of tiles ahead, and a skipped tile is the identity on every row's running sums
    /// (see the skip's comment). A nonzero word at `0x4c` walks every tile (the card test's comparison). The word at
    /// `0x3c` (the count's high half) is the chunk's real rows, zero all of them: a row past them reads the last real
    /// row's mask, since the indexer writes none for a run's padding rows.
    indexed: bool,
}

/// **A key walk shared by pairs of waves over fixed absolute ranges** (Gemma 4's full layers; the
/// AMD backend's `gemma4_walk_rule`, a table row per architecture). The key grid is cut into ranges
/// of `range_tiles` sixteen-key tiles from position zero; range `k` is walked by pair `k mod pairs`,
/// each pair its ranges in ascending order as one running softmax. The pairs step in lockstep (the
/// split head's exchange is a workgroup barrier): a pair past its last range runs the barriers alone.
/// Pair 0 then folds every pair's maximum, total and accumulator in pair order, a pair that saw no
/// key of a row (its maximum still the walk's start and its total zero) left out of that row. A row's
/// bits are a function of its own position: a row within the first range is the one-pair walk's bits.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Walk {
    /// Pairs of waves (each pair the split head's two waves).
    pairs: usize,
    /// Sixteen-key tiles a range holds.
    range_tiles: usize,
    /// **Workgroups the walk is spread over** (2026-12-04): unit `u` of workgroup `g` is the walk's unit
    /// `g · pairs + u`, so range `k` is walked by unit `k mod (groups · pairs)`. Each workgroup folds its own units
    /// as one workgroup's walk does, publishes the fold's unnormalized sums into the spread region (the dispatch's
    /// second argument) and announces itself on its tile's counter; the last to arrive folds the workgroups in
    /// workgroup order, the first's sums scaled and every other's added, and stores the rows. A row within the
    /// first workgroup's ranges keeps the one-workgroup walk's bits.
    groups: usize,
    /// **The deep walk** (gfx1201's row of the AMD backend's `gemma4_walk_rule`, 2026-12-08): past its first ranges a
    /// row's keys are walked by more units. `None` walks every range by [`Walk::units`].
    deep: Option<DeepWalk>,
}

/// **More units for the keys past a depth** (the 31B's full layers, 2026-12-08). Range `k` below `from_ranges` is unit
/// `k mod units()`'s as before; range `k` from it is unit `(k - from_ranges) mod units`'s (`k mod units`'s where
/// `from_ranges` is a multiple of `units`, the 31B's), so the walk's first units go on from their last range below the
/// depth (`from_ranges` a multiple of `units()`, the step from it `units()` ranges) and the units past them start at
/// `from_ranges` plus their index (E2B's row, 2026-12-11). The units past the first fold as workgroups of `pairs` after the first workgroups, each such
/// workgroup a row saw no key of left out of the row. A row whose keys all lie below the depth answers the walk's bits
/// without it; a row's bits are a function of its own position.
#[derive(Clone, Copy, PartialEq, Eq)]
struct DeepWalk {
    /// The first range the units past the first walk.
    from_ranges: usize,
    /// The walk's units from that range on.
    units: usize,
}

impl Walk {
    /// The units of the whole walk below the depth: every workgroup's.
    const fn units(self) -> usize {
        self.pairs * self.groups
    }

    /// The units of the whole walk, past the depth too: the workgroups' a deep walk adds.
    const fn all_units(self) -> usize {
        match self.deep {
            Some(deep) => deep.units,
            None => self.units(),
        }
    }

    /// The workgroups the whole walk runs in: [`Walk::all_units`] over its pairs.
    const fn all_groups(self) -> usize {
        self.all_units() / self.pairs
    }
}

impl Geometry {
    /// Workgroups one seat of an all-seats dispatch takes, as a shift: its tiles, heads and splits.
    const fn seat_shift(self) -> u32 {
        let groups = match self.walk {
            Some(walk) => walk.all_groups(),
            None => 1,
        };
        (self.seat_tiles * self.heads * self.key_splits * groups).trailing_zeros()
    }

    const fn dim_tiles(self) -> usize {
        self.head_dim / if self.split_head { 2 * TILE } else { TILE }
    }

    /// Dimension tiles of the key or the value staged at once.
    ///
    /// **This is what the width costs.** At two hundred and fifty-six the output accumulator alone
    /// is a hundred and twenty-eight registers and the query sixty-four, so the operands are staged
    /// in halves through one scratch area that the key uses first and the value uses after the
    /// softmax. At one hundred and twenty-eight the same halving leaves room to spare.
    const fn stage(self) -> usize {
        self.dim_tiles() / 2
    }
}

/// `qwen35`'s full-attention layers: twenty-four heads of two hundred and fifty-six over four key
/// heads.
const QWEN35: Geometry = Geometry {
    head_dim: 256,
    query_stride: 6144,
    group: 6,
    heads: 24,
    kv_stride: KV_STRIDE,
    causal: true,
    radius: None,
    split_head: false,
    unit_scale: false,
    grouped: true,
    key_splits: 1,
    grid: false,
    seat_tiles: 1,
    walk: None,
    tile_out: false,
    indexed: false,
};

/// **One card's share of `qwen35`'s heads on a tensor-parallel group** (TF-P02-095 S13 for the
/// pair; ADR-0049 slice S24-7 for every share shape): `key_heads` key heads of two hundred and
/// fifty-six and their six query heads each, compact, so a card's cache row is the key heads it
/// holds. Every head's arithmetic is [`QWEN35`]'s; only the head count and the strides it
/// addresses by change. Two key heads is the pair's twelve-head program, byte for byte; one is a
/// group of four's (and the one-key-head cards of a group of three).
const fn qwen35_share(key_heads: usize) -> Geometry {
    Geometry {
        head_dim: 256,
        query_stride: key_heads * 6 * 256,
        group: 6,
        heads: key_heads * 6,
        kv_stride: key_heads * 256,
        causal: true,
        radius: None,
        split_head: false,
        unit_scale: false,
        grouped: true,
        key_splits: 1,
        grid: false,
        seat_tiles: 1,
        walk: None,
        tile_out: false,
        indexed: false,
    }
}

/// **Qwen3.5's small hybrids' full-attention layers** (0.8B: 8 heads over 2 key heads, 4B: 16 over 4):
/// gated heads of 256 with four query heads to a key head, a compact cache row of `key_heads` key heads.
/// Every head's arithmetic is [`QWEN35`]'s; only the group, the head count and the strides it
/// addresses by change.
const fn qwen35_small(key_heads: usize) -> Geometry {
    Geometry {
        head_dim: 256,
        query_stride: key_heads * 4 * 256,
        group: 4,
        heads: key_heads * 4,
        kv_stride: key_heads * 256,
        causal: true,
        radius: None,
        split_head: false,
        unit_scale: false,
        grouped: true,
        key_splits: 1,
        grid: false,
        seat_tiles: 1,
        walk: None,
        tile_out: false,
        indexed: false,
    }
}

/// **Qwen4-35B-A3B's full-attention layers** (ADR-0068, schedule class 5 in the mixed engine): gated heads of 256,
/// sixteen query heads over two key heads, eight to a key head, a compact cache row of two key heads. Every head's
/// arithmetic is [`QWEN35`]'s; only the group, the head count and the strides it addresses by change.
const QWEN4_Q16_KV2: Geometry = Geometry {
    head_dim: 256,
    query_stride: 16 * 256,
    group: 8,
    heads: 16,
    kv_stride: 2 * 256,
    causal: true,
    radius: None,
    split_head: false,
    unit_scale: false,
    grouped: true,
    key_splits: 1,
    grid: false,
    seat_tiles: 1,
    walk: None,
    tile_out: false,
    indexed: true,
};

/// **Qwen4-35B-A3B's sparse prompt attention, a wave's rows a key head's query heads over two tokens** (ADR-0068 §9,
/// 2026-12-11): [`QWEN4_Q16_KV2`]'s indexed walk with its sixteen rows the key head's eight query heads over two
/// consecutive tokens (row `r` the token `r / 8` of the wave's pair, the head `8 · k + r mod 8`), one wave a workgroup
/// and nothing staged: the query heads of a token share one selection, so a tile is skipped unless one of two tokens
/// selects one of its blocks, where the grouped walk's sixteen tokens of one head skip only what all sixteen leave out.
const QWEN4_Q16_KV2_HEAD_ROWS: Geometry = Geometry {
    grouped: false,
    ..QWEN4_Q16_KV2
};

/// **One rank's key head of Qwen4-35B-A3B's prompt attention on a tensor group** (ADR-0049 amendment of 2026-12-11):
/// [`QWEN4_Q16_KV2`] at the eight query heads of one key head over a cache row of that key head alone, a key block's
/// sixteen rows then the two rows of 256 its four block keys of 128 take (every card holds every block key: the
/// indexer is replicated). Every head's arithmetic in a tile is the whole program's, so a head answers the bits it
/// answers on one card.
const QWEN4_Q8_KV1: Geometry = Geometry {
    query_stride: 8 * 256,
    heads: 8,
    kv_stride: 256,
    ..QWEN4_Q16_KV2
};

/// [`QWEN4_Q16_KV2_HEAD_ROWS`] over one rank's key head ([`QWEN4_Q8_KV1`]).
const QWEN4_Q8_KV1_HEAD_ROWS: Geometry = Geometry {
    grouped: false,
    ..QWEN4_Q8_KV1
};

/// **One sequence slice of a tensor-parallel grid over `qwen35`'s heads** (ADR-0049 slice S24-8):
/// the key-head group's `key_heads` key heads of 256 and their six query heads each — every key
/// head (the twenty-four-head geometry), two or one — over the slice's blocks of the cache. Every
/// head's arithmetic in a tile is [`QWEN35`]'s; the walk and the epilogue are the slice's.
const fn qwen35_grid(key_heads: usize) -> Geometry {
    Geometry {
        grid: true,
        seat_tiles: 1,
        walk: None,
        tile_out: false,
        indexed: false,
        ..qwen35_share(key_heads)
    }
}

/// **Dense `qwen3`'s layers** (TF-P02-079): sixteen heads of one hundred and twenty-eight over
/// eight key heads, which is Jina embeddings v5 small and Qwen3-Reranker 0.6B. The cache row is the
/// same thousand and twenty-four elements, so the append and the block table are shared.
const QWEN3: Geometry = Geometry {
    head_dim: 128,
    query_stride: 2048,
    group: 2,
    heads: 16,
    kv_stride: KV_STRIDE,
    causal: true,
    radius: None,
    split_head: false,
    unit_scale: false,
    grouped: false,
    key_splits: 1,
    grid: false,
    seat_tiles: 1,
    walk: None,
    tile_out: false,
    indexed: false,
};

/// **The routed engine's layers** (OLMoE-1B-7B, ADR-0066 amendment of 2026-11-05): sixteen heads of
/// one hundred and twenty-eight over sixteen key heads, **one query head a key head**, a query and a
/// cache row of 2,048. The query-to-key ratio is [`Geometry::group`], one here; every head's
/// arithmetic is [`QWEN3`]'s, and only the group, the cache row and the file change.
const MHA128: Geometry = Geometry {
    head_dim: 128,
    query_stride: 2048,
    group: 1,
    heads: 16,
    kv_stride: 2048,
    causal: true,
    radius: None,
    split_head: false,
    unit_scale: false,
    grouped: false,
    key_splits: 1,
    grid: false,
    seat_tiles: 1,
    walk: None,
    tile_out: false,
    indexed: false,
};

/// **VoxCPM2's layers** (ADR-0071; the text model, the residual model, the local encoder and the local DiT alike):
/// sixteen heads of one hundred and twenty-eight over two key heads, eight to a key head, a query row of 2,048 and a
/// cache row of 256, causal, scaled by one over the square root of the head width. Run over every seat of a round in
/// one dispatch, a seat's record a tile of up to sixteen rows (a prompt's tiles are records of their own), one walk a
/// head over every key tile. The rows are also stored as the output projection's half tile where the record names one
/// (`tile_out`, 2026-12-18), the gather a stack ran after every attention, bit for bit.
const VOX: Geometry = Geometry {
    head_dim: 128,
    query_stride: 2048,
    group: 8,
    heads: 16,
    kv_stride: 256,
    causal: true,
    radius: None,
    split_head: false,
    unit_scale: false,
    grouped: false,
    key_splits: 1,
    grid: false,
    seat_tiles: 1,
    walk: None,
    tile_out: true,
    indexed: false,
};

/// **VoxCPM2's local encoder and DiT over a patch's segment** (ADR-0071): [`VOX`] with no causal mask, every row of a
/// seat's segment over every key of it.
const VOX_BIDIRECTIONAL: Geometry = Geometry {
    causal: false,
    ..VOX
};

/// Workgroups one seat's record of the all-seats VoxCPM2 attention takes, as a shift: a tile of sixteen rows and
/// sixteen heads.
pub const VOX_SEAT_SHIFT: u32 = 4;
const _: () = assert!(VOX_SEAT_SHIFT == VOX.seat_shift());
const _: () = assert!(VOX_SEAT_SHIFT == VOX_BIDIRECTIONAL.seat_shift());

/// VoxCPM2's causal attention (its text and residual models) over every seat's record of a round in one dispatch.
pub fn write_vox_seats() -> String {
    emit_with(VOX, false, true)
}

/// VoxCPM2's bidirectional attention (its local encoder and DiT over a patch's segment) over every seat's record.
pub fn write_vox_bidirectional_seats() -> String {
    emit_with(VOX_BIDIRECTIONAL, false, true)
}

/// **One card's share of the routed engine's heads on a tensor-parallel group** (OLMoE, the group's split cache):
/// `key_heads` key heads of one hundred and twenty-eight, one query head each, compact, so a card's cache row is the
/// key heads it holds. Every head's arithmetic is [`MHA128`]'s; only the head count and the strides it addresses by
/// change.
const fn mha128_share(key_heads: usize) -> Geometry {
    Geometry {
        query_stride: key_heads * 128,
        heads: key_heads,
        kv_stride: key_heads * 128,
        ..MHA128
    }
}

/// **Qwen3-Reranker 4B's layers** (TF-P02-079 slice 4): thirty-two heads of one hundred and
/// twenty-eight over the same eight key heads, so four query heads share one; the same cache row.
const QWEN3_32: Geometry = Geometry {
    head_dim: 128,
    query_stride: 4096,
    group: 4,
    heads: 32,
    kv_stride: KV_STRIDE,
    causal: true,
    radius: None,
    split_head: false,
    unit_scale: false,
    grouped: false,
    key_splits: 1,
    grid: false,
    seat_tiles: 1,
    walk: None,
    tile_out: false,
    indexed: false,
};

/// **One card's share of Qwen3-Reranker 4B's heads on a tensor-parallel group** (the group's split cache):
/// `key_heads` key heads of one hundred and twenty-eight and the four query heads that read each, compact, so a card's
/// query row and cache row are its own heads'. Every head's arithmetic is [`QWEN3_32`]'s; only the head count and the
/// strides it addresses by change.
const fn qwen3_32_share(key_heads: usize) -> Geometry {
    Geometry {
        query_stride: key_heads * 4 * 128,
        heads: key_heads * 4,
        kv_stride: key_heads * 128,
        ..QWEN3_32
    }
}

/// **The Llama 3.2 1B encoders' layers, bidirectional** (TF-P02-079, Nemotron): thirty-two heads
/// of sixty-four over eight key heads, four query heads to a key head, a cache row of five hundred
/// and twelve, and no causal mask — every query of the chunk sees every key of it.
const LLAMA_BIDIRECTIONAL: Geometry = Geometry {
    head_dim: 64,
    query_stride: 2048,
    group: 4,
    heads: 32,
    kv_stride: 512,
    causal: false,
    radius: None,
    split_head: false,
    unit_scale: false,
    grouped: false,
    key_splits: 1,
    grid: false,
    seat_tiles: 1,
    walk: None,
    tile_out: false,
    indexed: false,
};

/// **The DFlash drafter's attention** (TF-P02-021): thirty-two heads of one hundred and
/// twenty-eight over eight key heads, every query of a draft block over every key of the seat's
/// drafter context and of the block itself, no causal mask, and the publisher's window: a key at
/// most 2047 positions from the query on either side (half of its 4095-position window). The
/// scores are scaled by one over the square root of the head width, as the drafter declares.
const DFLASH: Geometry = Geometry {
    head_dim: 128,
    query_stride: 4096,
    group: 4,
    heads: 32,
    kv_stride: KV_STRIDE,
    causal: false,
    radius: Some(2047),
    split_head: false,
    unit_scale: false,
    grouped: false,
    key_splits: DFLASH_KEY_SPLITS,
    grid: false,
    seat_tiles: 1,
    walk: None,
    tile_out: false,
    indexed: false,
};

/// **Workgroups the DSpine drafter's attention cuts each head's key walk into** (TF-P02-104 S3): its
/// window is four times DFlash's, so the walk is cut four times finer than [`DFLASH_KEY_SPLITS`]
/// would leave it, about 512 keys a split at a full window.
pub const DSPINE_KEY_SPLITS: usize = 16;
/// **The scratch one DSpine draft dispatch's splits publish through**, a seat's region, laid out as
/// [`DFLASH_SPLIT_REGION`]'s at [`DSPINE_KEY_SPLITS`].
pub const DSPINE_SPLIT_REGION: usize =
    (32 * DSPINE_KEY_SPLITS * (SPLIT_SLOT + SPLIT_PAIR) + 32 * 4).next_multiple_of(4096);
/// **The DSpine drafter's window** (`sliding_window` 8192, FlashAttention `window_left = 8191`): a
/// query sees the keys at most this many positions behind it.
pub const DSPINE_RADIUS: usize = 8191;

/// **The DSpine drafter's attention** (TF-P02-104 S3, `sglang_dspine/layers/attention.py:107-193` of
/// the publisher's code): DFlash's geometry, thirty-two heads of one hundred and twenty-eight over
/// eight key heads, but **causal** — a block row sees the drafter context and the block's rows up to
/// its own — and within a one-sided window: a key at most [`DSPINE_RADIUS`] positions behind the
/// query.
const DSPINE: Geometry = Geometry {
    head_dim: 128,
    query_stride: 4096,
    group: 4,
    heads: 32,
    kv_stride: KV_STRIDE,
    causal: true,
    radius: Some(DSPINE_RADIUS),
    split_head: false,
    unit_scale: false,
    grouped: false,
    key_splits: DSPINE_KEY_SPLITS,
    grid: false,
    seat_tiles: 1,
    walk: None,
    tile_out: false,
    indexed: false,
};

/// **One rank's share of the DSpine drafter's heads over a tensor pair** (TF-P02-104 S4, the drafter
/// split over the group's cards by key head): sixteen heads of 128 over four key heads, a query row of
/// 2,048 and a cache row of 512; everything else [`DSPINE`]'s, so a head answers what it answers on one
/// card.
const DSPINE_H16: Geometry = Geometry {
    query_stride: 2048,
    heads: 16,
    kv_stride: 512,
    ..DSPINE
};

/// The same over a group of four: eight heads over two key heads, rows of 1,024 and 256.
const DSPINE_H8: Geometry = Geometry {
    query_stride: 1024,
    heads: 8,
    kv_stride: 256,
    ..DSPINE
};

/// **Workgroups one seat of the all-seats DSpine attention takes at `heads`**, as a shift: a tile of
/// sixteen rows, the heads and [`DSPINE_KEY_SPLITS`] splits.
#[must_use]
pub const fn dspine_seat_shift(heads: usize) -> u32 {
    (heads * DSPINE_KEY_SPLITS).trailing_zeros()
}

/// **Workgroups Gemma 4 31B's DFlash drafter's attention cuts each head's key walk into**: sixty-four
/// heads already make 512 workgroups of a block at eight splits, a sliding window of 2,048 keys is 256
/// keys a split, and the full layer's walk over a long context is shared by as many.
pub const GEMMA4_DFLASH_KEY_SPLITS: usize = 8;

/// **Gemma 4 31B's DFlash drafter's sliding attention** (`z-lab/gemma-4-31B-it-DFlash`, layers 0 to 3,
/// ADR-0016 amendment of 2026-12-07): sixty-four heads of one hundred and twenty-eight over eight key
/// heads, **causal** (a block row sees the drafter context and the block's rows up to its own) within the
/// publisher's sliding window of 2,048: a key at most 2,047 positions behind its query. Scores scaled by
/// one over the square root of the head width.
const GEMMA4_DFLASH_SLIDING: Geometry = Geometry {
    head_dim: 128,
    query_stride: 8192,
    group: 8,
    heads: 64,
    kv_stride: KV_STRIDE,
    causal: true,
    radius: Some(2047),
    split_head: false,
    unit_scale: false,
    grouped: false,
    key_splits: GEMMA4_DFLASH_KEY_SPLITS,
    grid: false,
    seat_tiles: 1,
    walk: None,
    tile_out: false,
    indexed: false,
};

/// **The same drafter's full attention** (layer 4): no causal mask and no window, every query of the
/// block over the seat's whole drafter context and every row of the block.
const GEMMA4_DFLASH_FULL: Geometry = Geometry {
    causal: false,
    radius: None,
    ..GEMMA4_DFLASH_SLIDING
};

/// Workgroups one seat of the all-seats Gemma 4 DFlash attention takes, as a shift: a block of sixteen
/// rows, sixty-four heads and [`GEMMA4_DFLASH_KEY_SPLITS`] splits.
pub const GEMMA4_DFLASH_SEAT_SHIFT: u32 = 9;
const _: () = assert!(1 << GEMMA4_DFLASH_SEAT_SHIFT == 64 * GEMMA4_DFLASH_KEY_SPLITS);
const _: () = assert!(GEMMA4_DFLASH_SEAT_SHIFT == GEMMA4_DFLASH_SLIDING.seat_shift());
const _: () = assert!(GEMMA4_DFLASH_SEAT_SHIFT == GEMMA4_DFLASH_FULL.seat_shift());

/// Gemma 4 31B's DFlash drafter's sliding block attention over every seat of a draft in one dispatch.
pub fn write_gemma4_dflash_sliding_seats() -> String {
    emit_with(GEMMA4_DFLASH_SLIDING, false, true)
}

/// Gemma 4 31B's DFlash drafter's full block attention over every seat of a draft in one dispatch.
pub fn write_gemma4_dflash_full_seats() -> String {
    emit_with(GEMMA4_DFLASH_FULL, false, true)
}

/// **One rank's share of Gemma 4 31B's DFlash drafter's sliding attention over a pair** (ADR-0049, the drafter split over
/// a tensor group's ranks by key heads, as vLLM shards a DFlash drafter): thirty-two heads of one hundred and twenty-eight
/// over four key heads, a query row of 4,096 and a cache row of 512; everything else the whole drafter's sliding program,
/// so each head answers the bits it answers on one card.
const GEMMA4_DFLASH_RANK_SLIDING: Geometry = Geometry {
    query_stride: 4096,
    heads: 32,
    kv_stride: 512,
    ..GEMMA4_DFLASH_SLIDING
};

/// The same share of the drafter's full attention.
const GEMMA4_DFLASH_RANK_FULL: Geometry = Geometry {
    causal: false,
    radius: None,
    ..GEMMA4_DFLASH_RANK_SLIDING
};

/// Workgroups one seat of a rank's share of the all-seats Gemma 4 DFlash attention takes, as a shift: a block of sixteen
/// rows, thirty-two heads and [`GEMMA4_DFLASH_KEY_SPLITS`] splits.
pub const GEMMA4_DFLASH_RANK_SEAT_SHIFT: u32 = 8;
const _: () = assert!(1 << GEMMA4_DFLASH_RANK_SEAT_SHIFT == 32 * GEMMA4_DFLASH_KEY_SPLITS);
const _: () = assert!(GEMMA4_DFLASH_RANK_SEAT_SHIFT == GEMMA4_DFLASH_RANK_SLIDING.seat_shift());
const _: () = assert!(GEMMA4_DFLASH_RANK_SEAT_SHIFT == GEMMA4_DFLASH_RANK_FULL.seat_shift());

/// A pair rank's share of Gemma 4 31B's DFlash drafter's sliding block attention over every seat of a draft.
pub fn write_gemma4_dflash_rank_sliding_seats() -> String {
    emit_with(GEMMA4_DFLASH_RANK_SLIDING, false, true)
}

/// A pair rank's share of Gemma 4 31B's DFlash drafter's full block attention over every seat of a draft.
pub fn write_gemma4_dflash_rank_full_seats() -> String {
    emit_with(GEMMA4_DFLASH_RANK_FULL, false, true)
}

/// **Gemma 4 12B's DFlash drafter's sliding attention** (`z-lab/gemma4-12B-it-DFlash`, layers 0 to 3, ADR-0016
/// amendment of 2026-12-16): thirty-two heads of one hundred and twenty-eight over eight key heads, four query heads to a
/// key head, a query row of 4,096 and the 31B drafter's cache row; everything else the 31B drafter's sliding program
/// (causal within the window of 2,048, [`GEMMA4_DFLASH_KEY_SPLITS`] splits).
const GEMMA4_12B_DFLASH_SLIDING: Geometry = Geometry {
    query_stride: 4096,
    group: 4,
    heads: 32,
    ..GEMMA4_DFLASH_SLIDING
};

/// The same drafter's full attention (layer 4): no causal mask and no window.
const GEMMA4_12B_DFLASH_FULL: Geometry = Geometry {
    causal: false,
    radius: None,
    ..GEMMA4_12B_DFLASH_SLIDING
};

/// **One rank's share of Gemma 4 12B's DFlash drafter over a pair** (the drafter split by key heads): sixteen heads over
/// four key heads, a query row of 2,048 and a cache row of 512; everything else the whole drafter's program, so each head
/// answers the bits it answers on one card.
const GEMMA4_12B_DFLASH_RANK_SLIDING: Geometry = Geometry {
    query_stride: 2048,
    heads: 16,
    kv_stride: 512,
    ..GEMMA4_12B_DFLASH_SLIDING
};

/// The same share of the drafter's full attention.
const GEMMA4_12B_DFLASH_RANK_FULL: Geometry = Geometry {
    causal: false,
    radius: None,
    ..GEMMA4_12B_DFLASH_RANK_SLIDING
};

/// Workgroups one seat of Gemma 4 12B's all-seats DFlash attention takes, as a shift: thirty-two heads and
/// [`GEMMA4_DFLASH_KEY_SPLITS`] splits.
pub const GEMMA4_12B_DFLASH_SEAT_SHIFT: u32 = 8;
const _: () = assert!(GEMMA4_12B_DFLASH_SEAT_SHIFT == GEMMA4_12B_DFLASH_SLIDING.seat_shift());
const _: () = assert!(GEMMA4_12B_DFLASH_SEAT_SHIFT == GEMMA4_12B_DFLASH_FULL.seat_shift());
/// Workgroups one seat of a pair rank's share of it takes, as a shift: sixteen heads.
pub const GEMMA4_12B_DFLASH_RANK_SEAT_SHIFT: u32 = 7;
const _: () =
    assert!(GEMMA4_12B_DFLASH_RANK_SEAT_SHIFT == GEMMA4_12B_DFLASH_RANK_SLIDING.seat_shift());
const _: () =
    assert!(GEMMA4_12B_DFLASH_RANK_SEAT_SHIFT == GEMMA4_12B_DFLASH_RANK_FULL.seat_shift());

/// Gemma 4 12B's DFlash drafter's sliding block attention over every seat of a draft in one dispatch.
pub fn write_gemma4_dflash12b_sliding_seats() -> String {
    emit_with(GEMMA4_12B_DFLASH_SLIDING, false, true)
}

/// Gemma 4 12B's DFlash drafter's full block attention over every seat of a draft in one dispatch.
pub fn write_gemma4_dflash12b_full_seats() -> String {
    emit_with(GEMMA4_12B_DFLASH_FULL, false, true)
}

/// A pair rank's share of Gemma 4 12B's DFlash drafter's sliding block attention over every seat of a draft.
pub fn write_gemma4_dflash12b_rank_sliding_seats() -> String {
    emit_with(GEMMA4_12B_DFLASH_RANK_SLIDING, false, true)
}

/// A pair rank's share of Gemma 4 12B's DFlash drafter's full block attention over every seat of a draft.
pub fn write_gemma4_dflash12b_rank_full_seats() -> String {
    emit_with(GEMMA4_12B_DFLASH_RANK_FULL, false, true)
}

/// **Muse Glimmer's DFlash 2 drafter's block attention** (Meta's, ADR-0016 amendment of 2026-12-19): Gemma 4 12B's
/// drafter geometry (thirty-two heads of 128 over eight key heads, a cache row of 1,024, [`GEMMA4_DFLASH_KEY_SPLITS`]
/// splits) with no causal mask: every query of the block over the seat's drafter context and every row of the block, a
/// key at most 2,047 positions from its query either way (`|k - q| <= 2047`), each layer's context a ring of that window.
const MUSE_DFLASH: Geometry = Geometry {
    causal: false,
    ..GEMMA4_12B_DFLASH_SLIDING
};

/// **One rank's share of Muse Glimmer's DFlash 2 drafter over a pair** (the drafter split by key heads): sixteen heads
/// over four key heads, a query row of 2,048 and a cache row of 512; everything else the whole drafter's program, so each
/// head answers the bits it answers on one card.
const MUSE_DFLASH_RANK: Geometry = Geometry {
    causal: false,
    ..GEMMA4_12B_DFLASH_RANK_SLIDING
};

/// Workgroups one seat of Muse Glimmer's all-seats DFlash attention takes, as a shift: thirty-two heads and
/// [`GEMMA4_DFLASH_KEY_SPLITS`] splits; a pair rank's share sixteen heads.
pub const MUSE_DFLASH_SEAT_SHIFT: u32 = 8;
const _: () = assert!(MUSE_DFLASH_SEAT_SHIFT == MUSE_DFLASH.seat_shift());
/// Workgroups one seat of a pair rank's share of it takes, as a shift: sixteen heads.
pub const MUSE_DFLASH_RANK_SEAT_SHIFT: u32 = 7;
const _: () = assert!(MUSE_DFLASH_RANK_SEAT_SHIFT == MUSE_DFLASH_RANK.seat_shift());

/// Muse Glimmer's DFlash 2 drafter's block attention over every seat of a draft in one dispatch.
pub fn write_muse_dflash_seats() -> String {
    emit_with(MUSE_DFLASH, false, true)
}

/// A pair rank's share of Muse Glimmer's DFlash 2 drafter's block attention over every seat of a draft.
pub fn write_muse_dflash_rank_seats() -> String {
    emit_with(MUSE_DFLASH_RANK, false, true)
}

/// **Qwen4-35B-A3B's DFlash 2 drafter's attention** (`RadixArk/Qwen4-35B-A3B-Dflash2`, ADR-0016 amendment of
/// 2026-12-09): every layer sliding, sixteen heads of one hundred and twenty-eight over two key heads, a query row of
/// 2,048 and a cache row of 256, **causal** within the window of 2,048 (a key at most 2,047 positions behind its query),
/// [`GEMMA4_DFLASH_KEY_SPLITS`] splits. Its draft block is eight rows: a tile's rows past the seat's tokens are held to
/// its last and not stored, and the causal walk ends at the tile's last row, so the rows past the block read keys
/// they mask. Everything else is Gemma 4's drafter's sliding program.
const QWEN4_DFLASH_SLIDING: Geometry = Geometry {
    query_stride: 2048,
    heads: 16,
    kv_stride: 256,
    ..GEMMA4_DFLASH_SLIDING
};

/// Workgroups one seat of the all-seats Qwen4 DFlash 2 attention takes, as a shift: a block of up to sixteen rows,
/// sixteen heads and [`GEMMA4_DFLASH_KEY_SPLITS`] splits.
pub const QWEN4_DFLASH_SEAT_SHIFT: u32 = 7;
const _: () = assert!(1 << QWEN4_DFLASH_SEAT_SHIFT == 16 * GEMMA4_DFLASH_KEY_SPLITS);
const _: () = assert!(QWEN4_DFLASH_SEAT_SHIFT == QWEN4_DFLASH_SLIDING.seat_shift());

/// Qwen4-35B-A3B's DFlash 2 drafter's sliding block attention over every seat of a draft in one dispatch.
pub fn write_qwen4_dflash_sliding_seats() -> String {
    emit_with(QWEN4_DFLASH_SLIDING, false, true)
}

/// **One rank's share of Qwen4-35B-A3B's DFlash 2 drafter's attention over a pair** (ADR-0049, the drafter split over a
/// tensor group's ranks by key heads, as vLLM shards a DFlash drafter): eight heads of one hundred and twenty-eight over
/// one key head, a query row of 1,024 and a cache row of 128; everything else the whole drafter's program, so each head
/// answers the bits it answers on one card.
const QWEN4_DFLASH_RANK_SLIDING: Geometry = Geometry {
    query_stride: 1024,
    heads: 8,
    kv_stride: 128,
    ..QWEN4_DFLASH_SLIDING
};

/// Workgroups one seat of a pair rank's share of the Qwen4 DFlash 2 attention takes, as a shift: eight heads and
/// [`GEMMA4_DFLASH_KEY_SPLITS`] splits.
pub const QWEN4_DFLASH_RANK_SEAT_SHIFT: u32 = 6;
const _: () = assert!(1 << QWEN4_DFLASH_RANK_SEAT_SHIFT == 8 * GEMMA4_DFLASH_KEY_SPLITS);
const _: () = assert!(QWEN4_DFLASH_RANK_SEAT_SHIFT == QWEN4_DFLASH_RANK_SLIDING.seat_shift());

/// A pair rank's share of Qwen4-35B-A3B's DFlash 2 drafter's sliding block attention over every seat of a draft.
pub fn write_qwen4_dflash_rank_sliding_seats() -> String {
    emit_with(QWEN4_DFLASH_RANK_SLIDING, false, true)
}

const GEMMA_SLIDING: Geometry = Geometry {
    head_dim: 256,
    query_stride: 1024,
    group: 2,
    heads: 4,
    kv_stride: 512,
    causal: false,
    radius: Some(512),
    split_head: false,
    unit_scale: true,
    grouped: false,
    key_splits: 1,
    grid: false,
    seat_tiles: 1,
    walk: None,
    tile_out: false,
    indexed: false,
};

const GEMMA_FULL: Geometry = Geometry {
    head_dim: 512,
    query_stride: 2048,
    group: 4,
    heads: 4,
    kv_stride: 512,
    causal: false,
    radius: None,
    split_head: true,
    unit_scale: true,
    grouped: false,
    key_splits: 1,
    grid: false,
    seat_tiles: 1,
    walk: None,
    tile_out: false,
    indexed: false,
};

pub fn write_gemma_sliding() -> String {
    emit(GEMMA_SLIDING, false)
}

/// **Query tiles of sixteen one seat's slot of Gemma 4's attention holds**: a wave of the engine is
/// 256 rows (`GEMMA4_WAVE_ROWS`, the dense engine's prompt pass), so a seat's rows of it are at most
/// sixteen tiles.
pub const GEMMA4_SEAT_TILES: usize = 16;
/// **Where a Gemma 4 all-seats dispatch names its slot's shift** (2026-12-07): the third word of its argument block,
/// after the seat records and the spread region. A slot is the workgroups of the wave's widest seat's tiles rounded up
/// to a power of two (at most [`GEMMA4_SEAT_TILES`]), so a decode wave of one row a seat dispatches one tile a seat
/// and not sixteen that end at once. A row's work and its bits are the workgroups' it always had.
pub const GEMMA4_SLOT_SHIFT_ARGUMENT: usize = 16;
/// **Where a sequence slice's all-seats dispatch names its place** (ADR-0049 amendment of 2026-12-12): after the slot's
/// shift, three words: the card's slice `c`, the base-two logarithm of the group's slices `s`, and the wave's rows `W`
/// (the records' rows a head). The table's block holds `16 · s` positions and the card its sixteen rows of each, so
/// the slice's tile `t` (its table's entry `t`) is the seat's positions from `16 · (c + t · s)`.
pub const GEMMA4_GRID_ARGUMENT: usize = 20;

/// **The shape of a Gemma 4 attention program** (ADR-0016 amendments of 2026-12-02 and 2026-12-04): one emitter
/// writes the sliding and the full layers of every file the profile admits from these four figures. Causal,
/// unscaled scores, heads of 256 on a sliding layer and of 512 on a full one (two waves splitting a head), a seat's
/// slot of [`GEMMA4_SEAT_TILES`] tiles, the walk spread over workgroups as `gemma4_walk_rule`'s row says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Gemma4Attention {
    /// Query heads, a power of two.
    pub heads: usize,
    /// The layer's key heads, a power of two at most `heads`: query head `h` reads key head
    /// `h / (heads / key_heads)`.
    pub key_heads: usize,
    /// A sliding layer's window (a key at most `window - 1` positions behind its query,
    /// `max(0, p + 1 - window) ..= p`), or `None` for a full layer.
    pub window: Option<usize>,
    /// Elements of a pool row (`tenta_pool_runtime::KvRows`' row, a power of two), the layer's key heads lying at the
    /// seat record's element offset.
    pub kv_row: usize,
}

impl Gemma4Attention {
    /// Elements of one head: 256 on a sliding layer, 512 on a full one.
    pub const fn head_dim(self) -> usize {
        if self.window.is_some() { 256 } else { 512 }
    }

    const fn geometry(self) -> Geometry {
        let head_dim = self.head_dim();
        assert!(
            self.heads.is_power_of_two()
                && self.key_heads.is_power_of_two()
                && self.key_heads <= self.heads
                && self.kv_row.is_power_of_two()
                && self.key_heads * head_dim <= self.kv_row,
            "a Gemma 4 attention's heads, key heads and pool row are powers of two, its key heads in the row"
        );
        let (radius, split_head, walk) = match self.window {
            Some(window) => (
                Some(window - 1),
                false,
                Walk {
                    pairs: GEMMA4_SLIDING_WALK_WAVES,
                    range_tiles: GEMMA4_SLIDING_RANGE_POSITIONS / TILE,
                    groups: GEMMA4_SLIDING_WALK_GROUPS,
                    deep: None,
                },
            ),
            None => (
                None,
                true,
                Walk {
                    pairs: GEMMA4_FULL_WALK_PAIRS,
                    range_tiles: GEMMA4_FULL_RANGE_POSITIONS / TILE,
                    groups: GEMMA4_FULL_WALK_GROUPS,
                    // (the 31B's full layers, thirty-two heads over four key heads, and a pair's rank of them,
                    // sixteen over two, whose prompt rows run its own shared walk: the deep walk)
                    deep: if (self.heads == 32 && self.key_heads == 4)
                        || (self.heads == 16 && self.key_heads == 2)
                    {
                        Some(DeepWalk {
                            from_ranges: GEMMA4_DEEP_FROM_POSITIONS / GEMMA4_FULL_RANGE_POSITIONS,
                            units: GEMMA4_DEEP_UNITS,
                        })
                    } else {
                        None
                    },
                },
            ),
        };
        Geometry {
            head_dim,
            query_stride: self.heads * head_dim,
            group: self.heads / self.key_heads,
            heads: self.heads,
            kv_stride: self.kv_row,
            causal: true,
            radius,
            split_head,
            unit_scale: true,
            grouped: false,
            key_splits: 1,
            grid: false,
            seat_tiles: GEMMA4_SEAT_TILES,
            walk: Some(walk),
            tile_out: true,
            indexed: false,
        }
    }
}

impl Gemma4Attention {
    /// **One sequence slice of the shape** (ADR-0049 amendment of 2026-12-12): every head's walk, products, softmax and
    /// folds the shape's own over the slice's tiles, each tile's mask and window at its true position, and in place of
    /// the normalized row the unnormalized records the merge folds across the slices ([`GRID_RECORD`], a record a
    /// row and 256 columns of a head: a full layer's head of 512 is two records, its halves').
    const fn grid_geometry(self) -> Geometry {
        Geometry {
            grid: true,
            tile_out: false,
            ..self.geometry()
        }
    }
}

/// **The sequence slices' programs of Gemma 4's layers a group cuts in slices** (ADR-0049 amendment of 2026-12-12): E2B's
/// (eight heads over one key head, a window of 512, a pool row of 512) and the 12B's (sixteen heads over eight sliding key
/// heads and one full, a window of 1,024, a pool row of 2,048), every head on every slice (`G = 1`), each a slice's
/// walk over its own blocks of the seat ([`write_gemma4_grid_attention`]).
pub const GEMMA4_GRID_ATTENTION_PROGRAMS: [Gemma4AttentionProgram; 4] = [
    Gemma4AttentionProgram {
        shape: Gemma4Attention {
            heads: 8,
            key_heads: 1,
            window: Some(512),
            kv_row: 512,
        },
        kernel: "gemma4-attention-grid-sliding",
        file: "gemma4_attention_grid_sliding_gfx1201_v1.s",
    },
    Gemma4AttentionProgram {
        shape: Gemma4Attention {
            heads: 8,
            key_heads: 1,
            window: None,
            kv_row: 512,
        },
        kernel: "gemma4-attention-grid-full",
        file: "gemma4_attention_grid_full_gfx1201_v1.s",
    },
    Gemma4AttentionProgram {
        shape: Gemma4Attention {
            heads: 16,
            key_heads: 8,
            window: Some(1024),
            kv_row: 2048,
        },
        kernel: "gemma4-attention-grid-sliding-q16-kv8",
        file: "gemma4_attention_grid_sliding_q16_kv8_gfx1201_v1.s",
    },
    Gemma4AttentionProgram {
        shape: Gemma4Attention {
            heads: 16,
            key_heads: 1,
            window: None,
            kv_row: 2048,
        },
        kernel: "gemma4-attention-grid-full-q16-kv1",
        file: "gemma4_attention_grid_full_q16_kv1_gfx1201_v1.s",
    },
];

/// The program of [`GEMMA4_GRID_ATTENTION_PROGRAMS`] kernel-forge names `kernel`.
pub(crate) fn gemma4_grid_attention_program(kernel: &str) -> Option<Gemma4AttentionProgram> {
    GEMMA4_GRID_ATTENTION_PROGRAMS
        .into_iter()
        .find(|program| program.kernel == kernel)
}

/// **A sequence slice's all-seats attention at `shape`** (ADR-0049 amendment of 2026-12-12): [`write_gemma4_attention`]'s
/// program over the slice's tiles of every seat, its records in place of its rows.
pub fn write_gemma4_grid_attention(shape: Gemma4Attention) -> String {
    emit_with(shape.grid_geometry(), false, true)
}

/// **The sequence slices' decode programs of E2B's and the 12B's full layers** (ADR-0049 amendment of 2026-12-12): the
/// decode tables' three forms ([`GEMMA4_DECODE_DEEP_PROGRAMS`], their per-head form and their spread form) over a slice's
/// own tiles, their records in place of their rows, so a decode or verify word of a sliced group reads each key and value
/// tile once a key head and walks a lone row's slice by the deep walk's units as one card walks its whole history. The
/// three answer one row's bits, as the one-card forms do.
pub(crate) const GEMMA4_GRID_DECODE_PROGRAMS: [(Gemma4AttentionProgram, Gemma4DecodeForm); 6] = [
    (
        Gemma4AttentionProgram {
            shape: GEMMA4_DECODE_DEEP_PROGRAMS[0].shape,
            kernel: "gemma4-attention-grid-head-rows-full-deep",
            file: "gemma4_attention_grid_head_rows_full_deep_gfx1201_v1.s",
        },
        Gemma4DecodeForm::HeadRows,
    ),
    (
        Gemma4AttentionProgram {
            shape: GEMMA4_DECODE_DEEP_PROGRAMS[0].shape,
            kernel: "gemma4-attention-grid-tiled-full-deep",
            file: "gemma4_attention_grid_tiled_full_deep_gfx1201_v1.s",
        },
        Gemma4DecodeForm::PerHead,
    ),
    (
        Gemma4AttentionProgram {
            shape: GEMMA4_DECODE_DEEP_PROGRAMS[0].shape,
            kernel: "gemma4-attention-grid-head-rows-spread-full-deep",
            file: "gemma4_attention_grid_head_rows_spread_full_deep_gfx1201_v1.s",
        },
        Gemma4DecodeForm::Spread,
    ),
    (
        Gemma4AttentionProgram {
            shape: GEMMA4_DECODE_DEEP_PROGRAMS[2].shape,
            kernel: "gemma4-attention-grid-head-rows-full-q16-kv1-deep",
            file: "gemma4_attention_grid_head_rows_full_q16_kv1_deep_gfx1201_v1.s",
        },
        Gemma4DecodeForm::HeadRows,
    ),
    (
        Gemma4AttentionProgram {
            shape: GEMMA4_DECODE_DEEP_PROGRAMS[2].shape,
            kernel: "gemma4-attention-grid-tiled-full-q16-kv1-deep",
            file: "gemma4_attention_grid_tiled_full_q16_kv1_deep_gfx1201_v1.s",
        },
        Gemma4DecodeForm::PerHead,
    ),
    (
        Gemma4AttentionProgram {
            shape: GEMMA4_DECODE_DEEP_PROGRAMS[2].shape,
            kernel: "gemma4-attention-grid-head-rows-spread-full-q16-kv1-deep",
            file: "gemma4_attention_grid_head_rows_spread_full_q16_kv1_deep_gfx1201_v1.s",
        },
        Gemma4DecodeForm::Spread,
    ),
];

/// **A slice's decode geometry**: the decode form's ([`decode_deep`], every unit a workgroup in the spread form) over the
/// slice's tiles, its records in place of its rows.
const fn grid_decode_geometry(shape: Gemma4Attention, form: Gemma4DecodeForm) -> Geometry {
    let geometry = decode_deep(shape);
    let geometry = match form {
        Gemma4DecodeForm::Spread => head_rows_spread(geometry),
        Gemma4DecodeForm::HeadRows | Gemma4DecodeForm::PerHead => geometry,
    };
    Geometry {
        grid: true,
        tile_out: false,
        ..geometry
    }
}

/// The program of [`GEMMA4_GRID_DECODE_PROGRAMS`] kernel-forge names `kernel`, and its form.
pub(crate) fn gemma4_grid_decode_program(
    kernel: &str,
) -> Option<(Gemma4AttentionProgram, Gemma4DecodeForm)> {
    GEMMA4_GRID_DECODE_PROGRAMS
        .into_iter()
        .find(|(program, _)| program.kernel == kernel)
}

/// **A slice's decode program at `shape` in `form`**: a program of [`GEMMA4_GRID_DECODE_PROGRAMS`].
pub fn write_gemma4_grid_decode_attention(
    shape: Gemma4Attention,
    form: Gemma4DecodeForm,
) -> String {
    let head_rows = !matches!(form, Gemma4DecodeForm::PerHead);
    emit_body(
        grid_decode_geometry(shape, form),
        false,
        true,
        false,
        false,
        head_rows,
        false,
    )
}

/// The source file of a slice's decode program at `geometry`, a head-rows form or not.
fn gemma4_grid_decode_file(geometry: Geometry, head_rows: bool) -> &'static str {
    GEMMA4_GRID_DECODE_PROGRAMS
        .into_iter()
        .find(|(program, form)| {
            grid_decode_geometry(program.shape, *form) == geometry
                && head_rows == !matches!(form, Gemma4DecodeForm::PerHead)
        })
        .map(|(program, _)| program.file)
        .expect("a Gemma 4 slice's decode program is one of the slices' decode table's")
}

/// **A Gemma 4 attention program kernel-forge writes**: its shape, its kernel name and its source file.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Gemma4AttentionProgram {
    pub shape: Gemma4Attention,
    pub kernel: &'static str,
    pub file: &'static str,
}

/// **Every Gemma 4 attention program the AMD backend carries**, two a file the engine computes: E2B's (eight heads
/// over one key head, a window of 512, a pool row of 512), E4B's (two key heads, a row of 1,024), the 12B's (sixteen
/// heads over eight sliding key heads and one full, a window of 1,024, a row of 2,048) and the 31B's (thirty-two heads
/// over sixteen sliding key heads and four full, a window of 1,024, a row of 4,096), and the shares a rank of a pair
/// attends (ADR-0049 amendment of 2026-12-06), its pool row its widest owning layer's: the 12B's eight heads over four
/// sliding key heads and its one full (a row of 1,024), and E2B's and E4B's four heads over one key head of either kind
/// (a row of 512). The 31B's rank's full layers (sixteen heads over two key heads, a row of 2,048) run their shared walk
/// ([`GEMMA4_RANK_SHARED_ATTENTION`]).
pub const GEMMA4_ATTENTION_PROGRAMS: [Gemma4AttentionProgram; 11] = {
    const fn program(
        heads: usize,
        key_heads: usize,
        window: Option<usize>,
        kv_row: usize,
        (kernel, file): (&'static str, &'static str),
    ) -> Gemma4AttentionProgram {
        Gemma4AttentionProgram {
            shape: Gemma4Attention {
                heads,
                key_heads,
                window,
                kv_row,
            },
            kernel,
            file,
        }
    }
    [
        program(
            8,
            1,
            Some(512),
            512,
            (
                "gemma4-attention-tiled-sliding",
                "gemma4_attention_tiled_sliding_gfx1201_v1.s",
            ),
        ),
        program(
            8,
            1,
            None,
            512,
            (
                "gemma4-attention-tiled-full",
                "gemma4_attention_tiled_full_gfx1201_v1.s",
            ),
        ),
        program(
            8,
            2,
            Some(512),
            1024,
            (
                "gemma4-attention-tiled-sliding-kv2",
                "gemma4_attention_tiled_sliding_kv2_gfx1201_v1.s",
            ),
        ),
        program(
            8,
            2,
            None,
            1024,
            (
                "gemma4-attention-tiled-full-kv2",
                "gemma4_attention_tiled_full_kv2_gfx1201_v1.s",
            ),
        ),
        program(
            16,
            8,
            Some(1024),
            2048,
            (
                "gemma4-attention-tiled-sliding-q16-kv8",
                "gemma4_attention_tiled_sliding_q16_kv8_gfx1201_v1.s",
            ),
        ),
        program(
            16,
            1,
            None,
            2048,
            (
                "gemma4-attention-tiled-full-q16-kv1",
                "gemma4_attention_tiled_full_q16_kv1_gfx1201_v1.s",
            ),
        ),
        program(
            32,
            16,
            Some(1024),
            4096,
            (
                "gemma4-attention-tiled-sliding-q32-kv16",
                "gemma4_attention_tiled_sliding_q32_kv16_gfx1201_v1.s",
            ),
        ),
        program(
            8,
            4,
            Some(1024),
            1024,
            (
                "gemma4-attention-tiled-sliding-q8-kv4",
                "gemma4_attention_tiled_sliding_q8_kv4_gfx1201_v1.s",
            ),
        ),
        program(
            8,
            1,
            None,
            1024,
            (
                "gemma4-attention-tiled-full-q8-kv1-row1024",
                "gemma4_attention_tiled_full_q8_kv1_row1024_gfx1201_v1.s",
            ),
        ),
        program(
            4,
            1,
            Some(512),
            512,
            (
                "gemma4-attention-tiled-sliding-q4-kv1",
                "gemma4_attention_tiled_sliding_q4_kv1_gfx1201_v1.s",
            ),
        ),
        program(
            4,
            1,
            None,
            512,
            (
                "gemma4-attention-tiled-full-q4-kv1",
                "gemma4_attention_tiled_full_q4_kv1_gfx1201_v1.s",
            ),
        ),
    ]
};

/// **The radius a Muse Glimmer full layer's program walks by**: a full layer is the sliding walk over a window no
/// sequence reaches (`max(0, p - radius)` is zero for every position below 2^30), so its keys are walked by the sliding
/// walk's units and spread, every key up to the row's own position.
pub const MUSE_FULL_RADIUS: usize = (1 << 30) - 1;

/// **The shape of a Muse Glimmer attention program** (ADR-0016 amendment of 2026-12-19, kind 18): Gemma 4's all-seats
/// program at heads of 128, causal, each score scaled by `128^-1/2` after the dot as the oracle scales it (the query
/// heads' gain the file's `attn_q_norm` alone, never folded: the coordinator's ruling of 2026-12-19), a seat's slot of [`GEMMA4_SEAT_TILES`] tiles, the walk the sliding layers' over fixed
/// ranges and workgroups (`gemma4_walk_rule`'s sliding row), a full layer's radius [`MUSE_FULL_RADIUS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MuseAttention {
    /// Query heads, a power of two.
    pub heads: usize,
    /// Key heads, a power of two at most `heads`.
    pub key_heads: usize,
    /// A sliding layer's window, or `None` for a full layer.
    pub window: Option<usize>,
    /// Elements of a pool row (a power of two), the layer's key heads at the record's element offset.
    pub kv_row: usize,
}

/// Elements of a Muse Glimmer head.
pub const MUSE_HEAD_DIM: usize = 128;

impl MuseAttention {
    const fn geometry(self) -> Geometry {
        assert!(
            self.heads.is_power_of_two()
                && self.key_heads.is_power_of_two()
                && self.key_heads <= self.heads
                && self.kv_row.is_power_of_two()
                && self.key_heads * MUSE_HEAD_DIM <= self.kv_row,
            "a Muse Glimmer attention's heads, key heads and pool row are powers of two, its key heads in the row"
        );
        let radius = match self.window {
            Some(window) => window - 1,
            None => MUSE_FULL_RADIUS,
        };
        Geometry {
            head_dim: MUSE_HEAD_DIM,
            query_stride: self.heads * MUSE_HEAD_DIM,
            group: self.heads / self.key_heads,
            heads: self.heads,
            kv_stride: self.kv_row,
            causal: true,
            radius: Some(radius),
            split_head: false,
            unit_scale: true,
            grouped: false,
            key_splits: 1,
            grid: false,
            seat_tiles: GEMMA4_SEAT_TILES,
            walk: Some(Walk {
                pairs: GEMMA4_SLIDING_WALK_WAVES,
                range_tiles: GEMMA4_SLIDING_RANGE_POSITIONS / TILE,
                groups: GEMMA4_SLIDING_WALK_GROUPS,
                deep: None,
            }),
            tile_out: true,
            indexed: false,
        }
    }
}

/// A Muse Glimmer attention program: its shape, its kernel-forge name and its source file.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MuseAttentionProgram {
    pub shape: MuseAttention,
    pub kernel: &'static str,
    pub file: &'static str,
}

/// **Every Muse Glimmer attention program the AMD backend carries**: one card's sliding and full layers (thirty-two
/// heads over two key heads, a window of 2,048, a pool row of 256) and a pair rank's share of them (sixteen heads over
/// one key head, a pool row of 128).
pub(crate) const MUSE_ATTENTION_PROGRAMS: [MuseAttentionProgram; 4] = [
    MuseAttentionProgram {
        shape: MuseAttention {
            heads: 32,
            key_heads: 2,
            window: Some(2048),
            kv_row: 256,
        },
        kernel: "muse-glimmer-attention-sliding",
        file: "muse_glimmer_attention_sliding_gfx1201_v1.s",
    },
    MuseAttentionProgram {
        shape: MuseAttention {
            heads: 32,
            key_heads: 2,
            window: None,
            kv_row: 256,
        },
        kernel: "muse-glimmer-attention-full",
        file: "muse_glimmer_attention_full_gfx1201_v1.s",
    },
    MuseAttentionProgram {
        shape: MuseAttention {
            heads: 16,
            key_heads: 1,
            window: Some(2048),
            kv_row: 128,
        },
        kernel: "muse-glimmer-attention-rank-sliding",
        file: "muse_glimmer_attention_rank_sliding_gfx1201_v1.s",
    },
    MuseAttentionProgram {
        shape: MuseAttention {
            heads: 16,
            key_heads: 1,
            window: None,
            kv_row: 128,
        },
        kernel: "muse-glimmer-attention-rank-full",
        file: "muse_glimmer_attention_rank_full_gfx1201_v1.s",
    },
];

/// The program of [`MUSE_ATTENTION_PROGRAMS`] kernel-forge names `kernel`.
pub fn muse_attention_program(kernel: &str) -> Option<MuseAttentionProgram> {
    MUSE_ATTENTION_PROGRAMS
        .into_iter()
        .find(|program| program.kernel == kernel)
}

/// **A Muse Glimmer attention at `shape`**: Gemma 4's all-seats program at its geometry.
pub fn write_muse_attention(shape: MuseAttention) -> String {
    emit_with(shape.geometry(), false, true)
}

/// The program of [`GEMMA4_ATTENTION_PROGRAMS`] kernel-forge names `kernel`.
pub fn gemma4_attention_program(kernel: &str) -> Option<Gemma4AttentionProgram> {
    GEMMA4_ATTENTION_PROGRAMS
        .into_iter()
        .find(|program| program.kernel == kernel)
}

/// The source file of the program of [`GEMMA4_ATTENTION_PROGRAMS`] whose geometry is `geometry`.
fn gemma4_attention_file(geometry: Geometry) -> &'static str {
    if geometry.grid {
        return GEMMA4_GRID_ATTENTION_PROGRAMS
            .into_iter()
            .find(|program| program.shape.grid_geometry() == geometry)
            .map_or_else(
                || gemma4_grid_decode_file(geometry, false),
                |program| program.file,
            );
    }
    GEMMA4_ATTENTION_PROGRAMS
        .into_iter()
        .find(|program| program.shape.geometry() == geometry)
        .or_else(|| {
            GEMMA4_DECODE_DEEP_PER_HEAD_PROGRAMS
                .into_iter()
                .find(|program| decode_deep(program.shape) == geometry)
        })
        .map(|program| program.file)
        .or_else(|| {
            MUSE_ATTENTION_PROGRAMS
                .into_iter()
                .find(|program| program.shape.geometry() == geometry)
                .map(|program| program.file)
        })
        .expect("a Gemma 4 or Muse Glimmer attention program is one of the tables'")
}

/// **E2B's, E4B's and the 12B's full layers' decode attention, a tile's rows a key head's query heads, a row past the
/// depth walked by the deep walk** (2026-12-11): the per-head programs of [`GEMMA4_ATTENTION_PROGRAMS`] at eight heads
/// over one key head (a pool row of 512), over two (1,024) and at sixteen over one (the 12B's, 2,048) as head-rows
/// programs ([`write_gemma4_head_rows_attention`]: a tile's sixteen rows a key head's eight, four or sixteen query heads
/// over two, four or one token, each key and value tile read once a key head), E4B's walk given [`GEMMA4_DEEP_UNITS`]
/// units from [`GEMMA4_DEEP_FROM_POSITIONS`] on and one key head's (E2B's and the 12B's) E2B's own row's
/// ([`gemma4_decode_deep_walk`]). Every row's products,
/// softmax and folds are the per-head walk's, so a row below the depth answers the table's program's bits. The AMD
/// backend runs them on a decode or verify word's rows only, a prompt word's rows on the table's programs (a token is a
/// prompt token or a decode token, never both): a prompt wave already fills the card, and the deep walk's workgroups
/// took a 128K prompt of E4B from 16.2 to 27.5 s.
pub const GEMMA4_DECODE_DEEP_PROGRAMS: [Gemma4AttentionProgram; 3] = [
    Gemma4AttentionProgram {
        shape: Gemma4Attention {
            heads: 8,
            key_heads: 1,
            window: None,
            kv_row: 512,
        },
        kernel: "gemma4-attention-head-rows-full-deep",
        file: "gemma4_attention_head_rows_full_deep_gfx1201_v1.s",
    },
    Gemma4AttentionProgram {
        shape: Gemma4Attention {
            heads: 8,
            key_heads: 2,
            window: None,
            kv_row: 1024,
        },
        kernel: "gemma4-attention-head-rows-full-kv2-deep",
        file: "gemma4_attention_head_rows_full_kv2_deep_gfx1201_v1.s",
    },
    Gemma4AttentionProgram {
        shape: Gemma4Attention {
            heads: 16,
            key_heads: 1,
            window: None,
            kv_row: 2048,
        },
        kernel: "gemma4-attention-head-rows-full-q16-kv1-deep",
        file: "gemma4_attention_head_rows_full_q16_kv1_deep_gfx1201_v1.s",
    },
];

/// **[`GEMMA4_DECODE_DEEP_PROGRAMS`]' per-head form**: the same shapes and walk, a tile sixteen tokens of one head, for
/// a decode or verify word a seat of which holds more rows than a head-rows slot ([`write_gemma4_attention`] with the
/// deep walk); every row the head-rows program's bits.
pub const GEMMA4_DECODE_DEEP_PER_HEAD_PROGRAMS: [Gemma4AttentionProgram; 3] = [
    Gemma4AttentionProgram {
        shape: GEMMA4_DECODE_DEEP_PROGRAMS[0].shape,
        kernel: "gemma4-attention-tiled-full-deep",
        file: "gemma4_attention_tiled_full_deep_gfx1201_v1.s",
    },
    Gemma4AttentionProgram {
        shape: GEMMA4_DECODE_DEEP_PROGRAMS[1].shape,
        kernel: "gemma4-attention-tiled-full-kv2-deep",
        file: "gemma4_attention_tiled_full_kv2_deep_gfx1201_v1.s",
    },
    Gemma4AttentionProgram {
        shape: GEMMA4_DECODE_DEEP_PROGRAMS[2].shape,
        kernel: "gemma4-attention-tiled-full-q16-kv1-deep",
        file: "gemma4_attention_tiled_full_q16_kv1_deep_gfx1201_v1.s",
    },
];

/// **[`GEMMA4_DECODE_DEEP_PROGRAMS`] with every unit of the walk a workgroup of its own** (2026-12-11): a decode word of
/// few seats deep in their keys walks a key head's history on each unit's own compute unit, the units' sums folded in
/// the head-rows program's order ([`shared_fold`]), so every row answers that program's bits.
pub const GEMMA4_DECODE_DEEP_SPREAD_PROGRAMS: [Gemma4AttentionProgram; 3] = [
    Gemma4AttentionProgram {
        shape: GEMMA4_DECODE_DEEP_PROGRAMS[0].shape,
        kernel: "gemma4-attention-head-rows-spread-full-deep",
        file: "gemma4_attention_head_rows_spread_full_deep_gfx1201_v1.s",
    },
    Gemma4AttentionProgram {
        shape: GEMMA4_DECODE_DEEP_PROGRAMS[1].shape,
        kernel: "gemma4-attention-head-rows-spread-full-kv2-deep",
        file: "gemma4_attention_head_rows_spread_full_kv2_deep_gfx1201_v1.s",
    },
    Gemma4AttentionProgram {
        shape: GEMMA4_DECODE_DEEP_PROGRAMS[2].shape,
        kernel: "gemma4-attention-head-rows-spread-full-q16-kv1-deep",
        file: "gemma4_attention_head_rows_spread_full_q16_kv1_deep_gfx1201_v1.s",
    },
];

/// The form of a program of the decode tables: per head, head rows, or head rows with every unit a workgroup.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Gemma4DecodeForm {
    /// [`GEMMA4_DECODE_DEEP_PER_HEAD_PROGRAMS`].
    PerHead,
    /// [`GEMMA4_DECODE_DEEP_PROGRAMS`].
    HeadRows,
    /// [`GEMMA4_DECODE_DEEP_SPREAD_PROGRAMS`].
    Spread,
}

/// The program of the decode tables kernel-forge names `kernel`, and its form.
pub(crate) fn gemma4_decode_deep_program(
    kernel: &str,
) -> Option<(Gemma4AttentionProgram, Gemma4DecodeForm)> {
    GEMMA4_DECODE_DEEP_PROGRAMS
        .into_iter()
        .map(|program| (program, Gemma4DecodeForm::HeadRows))
        .chain(
            GEMMA4_DECODE_DEEP_PER_HEAD_PROGRAMS
                .into_iter()
                .map(|program| (program, Gemma4DecodeForm::PerHead)),
        )
        .chain(
            GEMMA4_DECODE_DEEP_SPREAD_PROGRAMS
                .into_iter()
                .map(|program| (program, Gemma4DecodeForm::Spread)),
        )
        .find(|(program, _)| program.kernel == kernel)
}

/// **A decode shape's deep walk** (gfx1201's rows of the AMD backend's `gemma4_walk_rule`): one key head (E2B's and the
/// 12B's full layers) walks by E2B's row ([`GEMMA4_E2B_DEEP_FROM_POSITIONS`], [`GEMMA4_E2B_DEEP_UNITS`]), E4B's two by
/// the 31B's.
pub const fn gemma4_decode_deep_walk(shape: Gemma4Attention) -> (usize, usize) {
    if shape.key_heads == 1 {
        (GEMMA4_E2B_DEEP_FROM_POSITIONS, GEMMA4_E2B_DEEP_UNITS)
    } else {
        (GEMMA4_DEEP_FROM_POSITIONS, GEMMA4_DEEP_UNITS)
    }
}

/// A full layer's geometry with its shape's deep walk ([`GEMMA4_DECODE_DEEP_PROGRAMS`]).
const fn decode_deep(shape: Gemma4Attention) -> Geometry {
    let geometry = shape.geometry();
    let Some(walk) = geometry.walk else {
        return geometry;
    };
    let (from, units) = gemma4_decode_deep_walk(shape);
    Geometry {
        walk: Some(Walk {
            deep: Some(DeepWalk {
                from_ranges: from / GEMMA4_FULL_RANGE_POSITIONS,
                units,
            }),
            ..walk
        }),
        ..geometry
    }
}

/// **E2B's full layers' decode walk takes [`GEMMA4_E2B_DEEP_UNITS`] units from here** (gfx1201's row of the AMD
/// backend's `gemma4_walk_rule`, 2026-12-11): one key head is a few workgroups a seat, so a lone decode row walks by more
/// units from a shallower depth than the 31B's. Served on card 1, one client at 8K / 32K / 64K / 128K: 228.9 / 198.5 /
/// 171.4 / 136.6 t/s, where 16 units from 8,192 decoded 208.0 / 165.3 / 133.4 / 95.6, 32 from 4,096 214.8 / 190.5 /
/// 167.6 / 134.0, 16 from 1,024 221.3 / 179.5 at 8K and 32K, and 64 from 1,024 lost 1 to 3 % to 32 there
/// (`evidence/TF-P02-104/amd-gemma4-e2b-decode-units-20261211.md`).
pub const GEMMA4_E2B_DEEP_FROM_POSITIONS: usize = 1024;
/// **Units of E2B's full layers' decode walk past [`GEMMA4_E2B_DEEP_FROM_POSITIONS`]** (the same row).
pub const GEMMA4_E2B_DEEP_UNITS: usize = 32;
const _: () = assert!(
    (GEMMA4_E2B_DEEP_FROM_POSITIONS / GEMMA4_FULL_RANGE_POSITIONS)
        .is_multiple_of(GEMMA4_FULL_WALK_PAIRS * GEMMA4_FULL_WALK_GROUPS)
        && GEMMA4_E2B_DEEP_UNITS.is_multiple_of(GEMMA4_FULL_WALK_PAIRS * GEMMA4_FULL_WALK_GROUPS)
        && GEMMA4_E2B_DEEP_FROM_POSITIONS
            >= GEMMA4_FULL_RANGE_POSITIONS * GEMMA4_FULL_WALK_PAIRS * GEMMA4_FULL_WALK_GROUPS
);

/// **Bytes of the spread region E2B's or E4B's programs take at `heads` heads, their decode walk `units` units past its
/// depth** (their decode programs': the deep walk's workgroups' layout and the spread form's units'), at least
/// [`gemma4_spread_region_bytes`].
pub const fn gemma4_decode_deep_region_bytes(heads: usize, units: usize) -> usize {
    let groups = gemma4_spread_layout(heads, 512, units / GEMMA4_FULL_WALK_PAIRS)[2];
    let units = gemma4_shared_layout(heads, 512, units)[2];
    let deep = if groups > units { groups } else { units };
    let base = gemma4_spread_region_bytes(heads);
    if deep > base { deep } else { base }
}

/// **[`write_gemma4_decode_deep_attention`] with every unit a workgroup**: a program of
/// [`GEMMA4_DECODE_DEEP_SPREAD_PROGRAMS`].
pub fn write_gemma4_decode_deep_spread_attention(shape: Gemma4Attention) -> String {
    emit_body(
        head_rows_spread(decode_deep(shape)),
        false,
        true,
        false,
        false,
        true,
        false,
    )
}

/// **[`write_gemma4_attention`] with the deep walk**: a program of [`GEMMA4_DECODE_DEEP_PER_HEAD_PROGRAMS`].
pub fn write_gemma4_decode_deep_per_head_attention(shape: Gemma4Attention) -> String {
    emit_with(decode_deep(shape), false, true)
}

/// **[`write_gemma4_head_rows_attention`] at a per-head shape with the deep walk**: a program of
/// [`GEMMA4_DECODE_DEEP_PROGRAMS`].
pub fn write_gemma4_decode_deep_attention(shape: Gemma4Attention) -> String {
    emit_body(decode_deep(shape), false, true, false, false, true, false)
}

/// **Waves Gemma 4's sliding layers' key walk is shared by** (gfx1201's row of the AMD backend's
/// `gemma4_walk_rule`): a workgroup is this many waves of one head, each a unit of the [`Walk`] (a head
/// is one wave's, so a unit is one wave where a full layer's is the split head's pair).
pub const GEMMA4_SLIDING_WALK_WAVES: usize = 4;
/// **Positions of one fixed range of the sliding walk**, from position zero (gfx1201's row of the same rule).
pub const GEMMA4_SLIDING_RANGE_POSITIONS: usize = 64;
/// **Workgroups the sliding walk is spread over** (gfx1201's row of the same rule, 2026-12-04).
pub const GEMMA4_SLIDING_WALK_GROUPS: usize = 2;
/// Bytes of local memory Gemma 4's sliding layers' attention takes: the fold's every wave's maximum and total
/// (`waves · 2 · 32 · 8`, a unit's slot of two halves of which only the first is written) and one wave's
/// accumulators (`32 · 128 · 4`): 18,432 at four waves.
pub const GEMMA4_SLIDING_GROUP_SEGMENT: usize =
    GEMMA4_SLIDING_WALK_WAVES * 2 * 32 * 8 + 32 * 128 * 4;

/// **Pairs of waves Gemma 4's full layers' key walk is shared by** (gfx1201's row of the AMD backend's
/// `gemma4_walk_rule`): a workgroup is this many pairs of the split head's two waves.
pub const GEMMA4_FULL_WALK_PAIRS: usize = 4;
/// **Positions of one fixed range of that walk**, from position zero (gfx1201's row of the same rule).
pub const GEMMA4_FULL_RANGE_POSITIONS: usize = 128;
/// **Workgroups the full layers' walk is spread over** (gfx1201's row of the same rule, 2026-12-04).
pub const GEMMA4_FULL_WALK_GROUPS: usize = 2;

/// **Positions from which the 31B's full layers' walk takes [`GEMMA4_DEEP_UNITS`] units** (gfx1201's row of the AMD
/// backend's `gemma4_walk_rule`, 2026-12-08, [`DeepWalk`]): a row whose keys all lie below it walks the eight units of
/// [`GEMMA4_FULL_WALK_PAIRS`] times [`GEMMA4_FULL_WALK_GROUPS`]; its keys from here on are spread over sixteen.
pub const GEMMA4_DEEP_FROM_POSITIONS: usize = 8192;
/// **Units of the 31B's full layers' walk past [`GEMMA4_DEEP_FROM_POSITIONS`]** (gfx1201's row of the same rule).
pub const GEMMA4_DEEP_UNITS: usize = 16;
const _: () = assert!(
    (GEMMA4_DEEP_FROM_POSITIONS / GEMMA4_FULL_RANGE_POSITIONS).is_multiple_of(GEMMA4_DEEP_UNITS)
        && GEMMA4_DEEP_UNITS.is_multiple_of(GEMMA4_FULL_WALK_PAIRS * GEMMA4_FULL_WALK_GROUPS)
        && GEMMA4_DEEP_UNITS / GEMMA4_FULL_WALK_PAIRS <= 4
);

/// **Units of the 31B's full layers' eight-bit prompt walk past [`GEMMA4_DEEP_FROM_POSITIONS`]** (gfx1201's row of the
/// AMD backend's `GEMMA4_PRODUCTS_DEEP_UNITS`, 2026-12-11): the FP8 prompt mode's walk keeps its eight units past the
/// depth, so a 256-row prompt wave is half the workgroups of the deep walk's, each walking twice its ranges. One wave of
/// one layer at 130,560 positions took 20.93 ms where sixteen units took 27.54 (65,280: 11.09 against 14.34; 32,512: 5.82
/// against 6.07), diagnostic, `evidence/TF-P02-104/amd-gemma4-prompt-walk-units-20261211.md`. The decode programs and the
/// exact walk keep [`GEMMA4_DEEP_UNITS`] (a lone decode row walks its keys by sixteen chains).
pub const GEMMA4_PRODUCTS_DEEP_UNITS: usize = 8;
const _: () = assert!(
    (GEMMA4_DEEP_FROM_POSITIONS / GEMMA4_FULL_RANGE_POSITIONS)
        .is_multiple_of(GEMMA4_PRODUCTS_DEEP_UNITS)
        && GEMMA4_PRODUCTS_DEEP_UNITS
            .is_multiple_of(GEMMA4_FULL_WALK_PAIRS * GEMMA4_FULL_WALK_GROUPS)
        && GEMMA4_PRODUCTS_DEEP_UNITS <= GEMMA4_DEEP_UNITS
);

/// **Rows of a wave Gemma 4's spread walk publishes its workgroups' sums for** (the engine's `GEMMA4_WAVE_ROWS`).
pub const GEMMA4_SPREAD_ROWS: usize = 256;

/// **The spread region of a Gemma 4 attention program** (the dispatch's second argument), at `heads` heads of
/// `head_dim` over `groups` workgroups: first one arrival counter a tile, head and half (`[wave row][head][half]`,
/// u32, [`gemma4_spread_counter_bytes`]), which the last arrival sets back to zero, at the same place in both of a
/// model's programs' layouts since both share one region; then each workgroup's maxima and totals (`[group][wave
/// row][head][half]`, a pair of f32); then its unnormalized accumulators, row-major as the output (`[group][wave
/// row][heads · head_dim]`, f32).
/// Answered as the maxima's offset, the sums' offset and the region's end.
pub const fn gemma4_spread_layout(heads: usize, head_dim: usize, groups: usize) -> [usize; 3] {
    let pairs_at = gemma4_spread_counter_bytes(heads);
    let sums_at = pairs_at + groups * GEMMA4_SPREAD_ROWS * heads * 2 * 8;
    [
        pairs_at,
        sums_at,
        sums_at + groups * GEMMA4_SPREAD_ROWS * heads * head_dim * 4,
    ]
}

/// **Bytes of the spread region's counters at `heads` heads**, its first bytes in both of a model's programs'
/// layouts: the counters must read zero when a dispatch starts, so neither program's sums or pairs may lie over the
/// other's counters. A counter a wave row, head and half.
pub const fn gemma4_spread_counter_bytes(heads: usize) -> usize {
    GEMMA4_SPREAD_ROWS * heads * 2 * 4
}

/// **Bytes of the spread region both of a model's Gemma 4 attention programs take at `heads` heads**: the larger of
/// the two layouts' ends. Every part of both layouts is a multiple of the heads, so the region is
/// `heads · gemma4_spread_region_bytes(1)` (the AMD backend's `GEMMA4_SPREAD_REGION_BYTES_A_HEAD`). E2B's and E4B's
/// decode programs take more ([`gemma4_decode_deep_region_bytes`]).
pub const fn gemma4_spread_region_bytes(heads: usize) -> usize {
    let full = gemma4_spread_layout(heads, 512, GEMMA4_FULL_WALK_GROUPS)[2];
    let sliding = gemma4_spread_layout(heads, 256, GEMMA4_SLIDING_WALK_GROUPS)[2];
    if full > sliding { full } else { sliding }
}
/// Bytes of local memory Gemma 4's full layers' attention takes: the fold's every wave's maximum and total
/// (`pairs · 2 · 32 · 8`) and one pair's accumulators (`2 · 32 · 128 · 4`). The walk's exchange of partial
/// scores, 2 KiB a pair, lies in the same bytes before the fold and is smaller than they are.
pub const GEMMA4_FULL_GROUP_SEGMENT: usize = GEMMA4_FULL_WALK_PAIRS * 2 * 32 * 8 + 2 * 32 * 128 * 4;
const _: () = assert!(GEMMA4_FULL_WALK_PAIRS * 2048 <= GEMMA4_FULL_GROUP_SEGMENT);

/// **Gemma 4's prompt and decode attention over every seat of a wave in one dispatch**, at `shape`: a record a
/// seat (a dispatch's argument block, [`SEAT_RECORD_BYTES`]) and a slot of [`GEMMA4_SEAT_TILES`] tiles times the
/// heads a seat. A seat's rows are the bits a dispatch of it alone computes, and its key walk is cut on the absolute
/// grid of sixteen positions whatever rows stand beside it.
pub fn write_gemma4_attention(shape: Gemma4Attention) -> String {
    emit_with(shape.geometry(), false, true)
}

/// **Gemma 4 31B's full layers' attention with each key head's tiles shared by its query heads**: the program of
/// [`write_gemma4_attention`] at the 31B's full shape, a workgroup a tile, key head and unit of the walk, the same bits.
pub fn write_gemma4_shared_attention(shape: Gemma4Attention) -> String {
    emit_mode(shape.geometry(), false, true, true)
}

/// **A key operand of Gemma 4's FP8 cache widened in place** (ADR-0050 amendment of 2026-12-07): the lane's eight
/// codes in the top two of the operand's four registers at `slot` become its eight halves in order, the lowest first,
/// each register of codes read before the halves overwrite it; `temporary` and the one after it hold the single
/// precision in between. Exact: every E4M3 value is a half-precision value.
fn widen_key_operand(out: &mut Source, slot: usize, temporary: usize) {
    for register in 0..4 {
        out.line(&format!(
            "v_cvt_pk_f32_fp8 v[{temporary}:{}], v{}{}",
            temporary + 1,
            slot + 2 + register / 2,
            if register % 2 == 1 {
                " op_sel:[1,0]"
            } else {
                ""
            }
        ));
        out.line(&format!(
            "v_cvt_pk_rtz_f16_f32 v{}, v{temporary}, v{}",
            slot + register,
            temporary + 1
        ));
    }
}

/// **A run of 32 value dimensions of Gemma 4's FP8 cache widened into its two operands** (ADR-0050 amendment of
/// 2026-12-07): a transposed load of the run as sixteen pairs of bytes left in `slot + 4 .. slot + 8` hands register
/// `j` the bytes `[k d, k d', k+1 d, k+1 d']` of keys `k = 2j, 2j + 1` (past the lane's first) and the lane's
/// dimensions `d = m` and `d' = m + 16` (the writer's interleave, `gemma4::GEMMA4_FP8_VALUE_RUN`). One permute puts
/// each dimension's two keys in a half of the register, and their widening is register `j` of the first operand
/// (`slot + j`) and of the second (`slot + 4 + j`, over the codes once they are read): the half-precision transposed
/// load's operands of the run's two dimension tiles.
fn widen_value_run(out: &mut Source, slot: usize, temporary: usize) {
    for register in 0..4 {
        let raw = slot + 4 + register;
        out.line(&format!("v_perm_b32 v{raw}, v{raw}, v{raw}, 0x03010200"));
        for (half, target) in [(0usize, slot + register), (1, raw)] {
            out.line(&format!(
                "v_cvt_pk_f32_fp8 v[{temporary}:{}], v{raw}{}",
                temporary + 1,
                if half == 1 { " op_sel:[1,0]" } else { "" }
            ));
            out.line(&format!(
                "v_cvt_pk_rtz_f16_f32 v{target}, v{temporary}, v{}",
                temporary + 1
            ));
        }
    }
}

/// **Gemma 4 31B's sliding layers' attention over its FP8 cache** (ADR-0050 amendment of 2026-12-07): the program of
/// [`write_gemma4_attention`] at [`GEMMA4_SLIDING_FP8_SHAPE`], a pool row of 4,096 bytes.
pub fn write_gemma4_attention_fp8(shape: Gemma4Attention) -> String {
    emit_body(shape.geometry(), false, true, false, true, false, false)
}

/// **Gemma 4 31B's full layers' shared walk over its FP8 cache**: the program of [`write_gemma4_shared_attention`]
/// reading the FP8 cache, each tile widened as it is staged through local memory, so the staged operands and every
/// read of them are that program's.
pub fn write_gemma4_shared_attention_fp8(shape: Gemma4Attention) -> String {
    emit_body(shape.geometry(), false, true, true, true, false, false)
}

/// **Gemma 4 31B's full layers' shared walk on the eight-bit matrix instruction** (the model's FP8 prompt mode, the
/// owner's word of 2026-12-07 "like Qwen"; ADR-0016 amendment of 2026-12-10): [`write_gemma4_shared_attention_fp8`]'s
/// workgroups, walk, units and fold, its products after Qwen's FP8 flash attention
/// (`attention_flash_fp8`): the query narrowed to E4M3 once with the key codes' scale and `log2(e)` folded in, as two
/// terms (its codes and the codes of the residual they leave: Gemma's scores are unscaled, so one term's three bits of
/// mantissa moved the 31B's scores by whole units), the
/// cache's key and value codes staged through local memory as they lie (no widening: a value run's two operands are one
/// permute of its transposed load), both products on `v_wmma_f32_16x16x16_fp8_fp8`, the running maximum moved only when
/// a row's tile maximum passes it by more than eight binades so a weight lies in `(0, 2^8]` and narrows to E4M3. Two
/// staged tiles and two exchanges of the split head's partial scores, so a tile takes one barrier: the next tile's keys
/// are staged before it and its values after it. Lossy, a prompt wave of the FP8 prompt mode only; the exact prompt
/// keeps [`write_gemma4_shared_attention_fp8`].
pub fn write_gemma4_shared_attention_fp8_products(shape: Gemma4Attention) -> String {
    assert!(
        shape == GEMMA4_SHARED_SHAPE,
        "the eight-bit shared walk is written for the 31B's full layers"
    );
    // (its own units past the depth: [`GEMMA4_PRODUCTS_DEEP_UNITS`])
    let mut geometry = shape.geometry();
    if let Some(walk) = geometry.walk.as_mut()
        && let Some(deep) = walk.deep.as_mut()
    {
        deep.units = GEMMA4_PRODUCTS_DEEP_UNITS;
    }
    emit_body(geometry, false, true, true, true, false, true)
}

/// The kernel-forge name and source file of [`write_gemma4_shared_attention_fp8_products`].
pub const GEMMA4_SHARED_ATTENTION_FP8_PRODUCTS: (&str, &str) = (
    "gemma4-attention-shared-full-q32-kv4-fp8-products",
    "gemma4_attention_shared_full_q32_kv4_fp8_products_gfx1201_v1.s",
);

/// Bytes of local memory the eight-bit shared walk takes: two exchanges of partial scores (16 KiB each, at 0 and
/// [`PRODUCTS_SECOND_EXCHANGE_AT`]) and two staged tiles of E4M3 keys and values (8 KiB each, from [`SHARED_KEYS_AT`]
/// and [`SHARED_VALUES_AT`]).
pub const GEMMA4_PRODUCTS_GROUP_SEGMENT: usize = PRODUCTS_SECOND_EXCHANGE_AT + 16 * 1024;
/// Where the eight-bit shared walk's second exchange lies.
const PRODUCTS_SECOND_EXCHANGE_AT: usize = SHARED_VALUES_AT + 2 * PRODUCTS_TILE_BYTES;
/// Bytes of one staged tile's E4M3 keys (or values): thirty-two operands of 256 bytes.
const PRODUCTS_TILE_BYTES: usize = 32 * 256;
const _: () = assert!(
    SHARED_KEYS_AT + 2 * PRODUCTS_TILE_BYTES <= SHARED_VALUES_AT
        && GEMMA4_PRODUCTS_GROUP_SEGMENT <= 64 * 1024
);
/// **The power of two the eight-bit walk's query is lifted by** before it narrows, and its scores taken back by: at the
/// key codes' scale the 31B's query elements lie near 2^-4, where the residual term's codes are E4M3's subnormals; lifted
/// by 2^5 an element of up to 155 (past which it is clamped) stays inside E4M3's range and the residual inside its normal
/// range down to an element of 2^-2.
const PRODUCTS_QUERY_LIFT: f32 = 32.0;
/// Binades a row's tile maximum may pass the running maximum by before it moves (Qwen's `GROWTH`).
const PRODUCTS_GROWTH: f32 = 8.0;
/// E4M3's largest finite value: the query is clamped to it before it narrows.
const PRODUCTS_E4M3_MAX: f32 = 448.0;

/// **Gemma 4 31B's full layers' decode attention over its FP8 cache, a tile's rows a key head's query heads**
/// (2026-12-07): the per-head program of the full layers' spread walk ([`write_gemma4_attention`]'s, over the FP8 cache
/// as [`write_gemma4_shared_attention_fp8`] reads it) whose sixteen rows are the key head's eight query heads over two
/// tokens, so a decode wave of one row a seat reads each key and value tile once a key head, in a workgroup of the
/// walk's four pairs, where the shared walk's sixteen waves used one row of sixteen. Every row's products, softmax and
/// folds are the shared walk's, so a row answers its bits (the AMD backend's permanent test holds both programs to it).
pub fn write_gemma4_head_rows_attention_fp8(shape: Gemma4Attention) -> String {
    emit_body(shape.geometry(), false, true, false, true, true, false)
}

/// The kernel-forge name and source file of [`write_gemma4_head_rows_attention_fp8`].
pub const GEMMA4_HEAD_ROWS_ATTENTION_FP8: (&str, &str) = (
    "gemma4-attention-head-rows-full-q32-kv4-fp8",
    "gemma4_attention_head_rows_full_q32_kv4_fp8_gfx1201_v1.s",
);

/// **Gemma 4 31B's full layers' decode attention over its FP8 cache, every unit of the walk a workgroup of its own**
/// (2026-12-08): [`write_gemma4_head_rows_attention_fp8`]'s program whose eight units of the walk (four pairs over two
/// workgroups there) are eight workgroups of one pair each, so a lone deep decode row walks its key history on four
/// times the compute units. A unit walks the ranges it walks there (range `k` is unit `k mod 8`'s), publishes its raw
/// sums, and the last of a tile's units folds them in that program's order ([`shared_fold`]): its four pairs a
/// workgroup as [`walk_fold`] folds them, then its two workgroups as [`spread_fold`] does. Every row answers its bits;
/// the AMD backend's permanent test holds the three programs to them.
pub fn write_gemma4_head_rows_spread_attention_fp8(shape: Gemma4Attention) -> String {
    emit_body(
        head_rows_spread(shape.geometry()),
        false,
        true,
        false,
        true,
        true,
        false,
    )
}

/// **Gemma 4 31B's full layers' decode attention over its half-precision cache, a tile's rows a key head's query
/// heads** (2026-12-10): [`write_gemma4_head_rows_attention_fp8`]'s program reading the half-precision cache, as the
/// shared walk ([`write_gemma4_shared_attention`]) reads it, so a decode or verify wave of the default cache reads each
/// key and value tile once a key head in a workgroup of the walk's four pairs. Every row answers the shared walk's bits.
pub fn write_gemma4_head_rows_attention(shape: Gemma4Attention) -> String {
    emit_body(shape.geometry(), false, true, false, false, true, false)
}

/// The kernel-forge name and source file of [`write_gemma4_head_rows_attention`].
pub const GEMMA4_HEAD_ROWS_ATTENTION: (&str, &str) = (
    "gemma4-attention-head-rows-full-q32-kv4",
    "gemma4_attention_head_rows_full_q32_kv4_gfx1201_v1.s",
);

/// **[`write_gemma4_head_rows_attention`] with every unit of the walk a workgroup of its own**: the half-precision
/// cache's [`write_gemma4_head_rows_spread_attention_fp8`].
pub fn write_gemma4_head_rows_spread_attention(shape: Gemma4Attention) -> String {
    emit_body(
        head_rows_spread(shape.geometry()),
        false,
        true,
        false,
        false,
        true,
        false,
    )
}

/// The kernel-forge name and source file of [`write_gemma4_head_rows_spread_attention`].
pub const GEMMA4_HEAD_ROWS_SPREAD_ATTENTION: (&str, &str) = (
    "gemma4-attention-head-rows-spread-full-q32-kv4",
    "gemma4_attention_head_rows_spread_full_q32_kv4_gfx1201_v1.s",
);

/// A full layers' geometry with its walk's units one a workgroup: [`write_gemma4_head_rows_spread_attention_fp8`]'s.
const fn head_rows_spread(geometry: Geometry) -> Geometry {
    let Some(walk) = geometry.walk else {
        return geometry;
    };
    Geometry {
        walk: Some(Walk {
            pairs: 1,
            groups: walk.pairs * walk.groups,
            range_tiles: walk.range_tiles,
            deep: walk.deep,
        }),
        ..geometry
    }
}

/// The kernel-forge name and source file of [`write_gemma4_head_rows_spread_attention_fp8`].
pub const GEMMA4_HEAD_ROWS_SPREAD_ATTENTION_FP8: (&str, &str) = (
    "gemma4-attention-head-rows-spread-full-q32-kv4-fp8",
    "gemma4_attention_head_rows_spread_full_q32_kv4_fp8_gfx1201_v1.s",
);

fn gemma4_head_rows_file(geometry: Geometry) -> &'static str {
    if let Some(program) = GEMMA4_DECODE_DEEP_PROGRAMS
        .into_iter()
        .find(|program| decode_deep(program.shape) == geometry)
    {
        return program.file;
    }
    if let Some(program) = GEMMA4_DECODE_DEEP_SPREAD_PROGRAMS
        .into_iter()
        .find(|program| head_rows_spread(decode_deep(program.shape)) == geometry)
    {
        return program.file;
    }
    if geometry == head_rows_spread(GEMMA4_SHARED_SHAPE.geometry()) {
        return GEMMA4_HEAD_ROWS_SPREAD_ATTENTION_FP8.1;
    }
    if geometry == GEMMA4_RANK_FULL_FP8_SHAPE.geometry() {
        return GEMMA4_RANK_HEAD_ROWS_ATTENTION_FP8.1;
    }
    assert!(
        geometry == GEMMA4_SHARED_SHAPE.geometry(),
        "the head-rows program is written for the 31B's full layers and a pair's rank of them"
    );
    GEMMA4_HEAD_ROWS_ATTENTION_FP8.1
}

/// **The 31B's attention over its FP8 cache on a rank of a pair** (ADR-0049 amendment of 2026-12-07, the group's FP8
/// cache): the rank's sliding layers' sixteen heads over eight key heads and its full layers' sixteen over two, a pool
/// row of 2,048 bytes. The sliding layers run [`write_gemma4_attention_fp8`]'s program at this shape; the full layers
/// the per-head spread walk over the FP8 cache ([`write_gemma4_attention_fp8`] at a full shape) for a prompt wave and
/// its head-rows program ([`write_gemma4_head_rows_attention_fp8`]) for a decode or verify wave, the same bits.
pub const GEMMA4_RANK_SLIDING_FP8_SHAPE: Gemma4Attention = Gemma4Attention {
    heads: 16,
    key_heads: 8,
    window: Some(1024),
    kv_row: 2048,
};

/// The rank's full layers' shape: [`GEMMA4_RANK_SLIDING_FP8_SHAPE`]'s note.
pub const GEMMA4_RANK_FULL_FP8_SHAPE: Gemma4Attention = Gemma4Attention {
    heads: 16,
    key_heads: 2,
    window: None,
    kv_row: 2048,
};

/// The kernel-forge name and source file of the rank's sliding layers' FP8 program.
pub const GEMMA4_RANK_SLIDING_ATTENTION_FP8: (&str, &str) = (
    "gemma4-attention-tiled-sliding-q16-kv8-fp8",
    "gemma4_attention_tiled_sliding_q16_kv8_fp8_gfx1201_v1.s",
);

/// The kernel-forge name and source file of the rank's full layers' shared walk (2026-12-08): the program of
/// [`write_gemma4_shared_attention`] at [`GEMMA4_RANK_FULL_FP8_SHAPE`], so a rank's prompt rows stage each key and
/// value tile once for a key head's eight query heads, as the whole card's do, and walk the deep walk on its sixteen
/// units without the per-head walk's four workgroups a head.
pub const GEMMA4_RANK_SHARED_ATTENTION: (&str, &str) = (
    "gemma4-attention-shared-full-q16-kv2",
    "gemma4_attention_shared_full_q16_kv2_gfx1201_v1.s",
);

/// The kernel-forge name and source file of the rank's full layers' shared walk over the FP8 cache
/// ([`write_gemma4_shared_attention_fp8`] at [`GEMMA4_RANK_FULL_FP8_SHAPE`]).
pub const GEMMA4_RANK_SHARED_ATTENTION_FP8: (&str, &str) = (
    "gemma4-attention-shared-full-q16-kv2-fp8",
    "gemma4_attention_shared_full_q16_kv2_fp8_gfx1201_v1.s",
);

/// The kernel-forge name and source file of the rank's full layers' head-rows FP8 program.
pub const GEMMA4_RANK_HEAD_ROWS_ATTENTION_FP8: (&str, &str) = (
    "gemma4-attention-head-rows-full-q16-kv2-fp8",
    "gemma4_attention_head_rows_full_q16_kv2_fp8_gfx1201_v1.s",
);

/// The kernel-forge name and source file of [`write_gemma4_attention_fp8`].
pub const GEMMA4_SLIDING_ATTENTION_FP8: (&str, &str) = (
    "gemma4-attention-tiled-sliding-q32-kv16-fp8",
    "gemma4_attention_tiled_sliding_q32_kv16_fp8_gfx1201_v1.s",
);

/// The shape [`GEMMA4_SLIDING_ATTENTION_FP8`] is written for: the 31B's sliding layers.
pub const GEMMA4_SLIDING_FP8_SHAPE: Gemma4Attention = Gemma4Attention {
    heads: 32,
    key_heads: 16,
    window: Some(1024),
    kv_row: 4096,
};

/// The kernel-forge name and source file of [`write_gemma4_shared_attention_fp8`].
pub const GEMMA4_SHARED_ATTENTION_FP8: (&str, &str) = (
    "gemma4-attention-shared-full-q32-kv4-fp8",
    "gemma4_attention_shared_full_q32_kv4_fp8_gfx1201_v1.s",
);

/// The source file of a per-head program over the FP8 cache: the 31B's sliding layers, or a pair's rank's sliding
/// layers.
fn gemma4_sliding_fp8_file(geometry: Geometry) -> &'static str {
    if geometry == GEMMA4_RANK_SLIDING_FP8_SHAPE.geometry() {
        return GEMMA4_RANK_SLIDING_ATTENTION_FP8.1;
    }
    assert!(
        geometry == GEMMA4_SLIDING_FP8_SHAPE.geometry(),
        "the FP8 per-head program is written for the 31B's sliding layers and a pair's rank's sliding layers"
    );
    GEMMA4_SLIDING_ATTENTION_FP8.1
}

/// The kernel-forge name and source file of [`write_gemma4_shared_attention`].
pub const GEMMA4_SHARED_ATTENTION: (&str, &str) = (
    "gemma4-attention-shared-full-q32-kv4",
    "gemma4_attention_shared_full_q32_kv4_gfx1201_v1.s",
);

/// The shape [`GEMMA4_SHARED_ATTENTION`] is written for: the 31B's full layers.
pub const GEMMA4_SHARED_SHAPE: Gemma4Attention = Gemma4Attention {
    heads: 32,
    key_heads: 4,
    window: None,
    kv_row: 4096,
};

fn gemma4_shared_attention_file(geometry: Geometry, codes: bool) -> &'static str {
    if geometry == GEMMA4_RANK_FULL_FP8_SHAPE.geometry() {
        return if codes {
            GEMMA4_RANK_SHARED_ATTENTION_FP8.1
        } else {
            GEMMA4_RANK_SHARED_ATTENTION.1
        };
    }
    assert!(
        geometry == GEMMA4_SHARED_SHAPE.geometry(),
        "the shared walk is written for the 31B's full layers and a pair's rank of them"
    );
    if codes {
        GEMMA4_SHARED_ATTENTION_FP8.1
    } else {
        GEMMA4_SHARED_ATTENTION.1
    }
}

/// The DFlash drafter's block attention: [`DFLASH`].
pub fn write_dflash() -> String {
    emit(DFLASH, false)
}

/// The DSpine drafter's block attention: [`DSPINE`].
pub fn write_dspine() -> String {
    emit(DSPINE, false)
}

/// **The DSpine drafter's block attention over every seat of a draft in one dispatch** (TF-P02-104
/// S4): [`write_dspine`]'s program behind a prologue that reads, from the dispatch's only argument
/// (`0x0`, a table of [`SEAT_RECORD_BYTES`]-byte records), the arguments a dispatch of that seat
/// alone would carry, and the workgroup's own identifier within its seat. Workgroup `w` is seat
/// `w >> DSPINE_SEAT_SHIFT`, its workgroup `w mod 2^DSPINE_SEAT_SHIFT` (a block of sixteen rows over
/// thirty-two heads and [`DSPINE_KEY_SPLITS`] splits), so every seat runs the instructions a dispatch
/// of it alone runs over the same arguments: the same bits.
pub fn write_dspine_seats() -> String {
    emit_with(DSPINE, false, true)
}

/// [`write_dspine_seats`] over one rank's heads of a tensor pair ([`DSPINE_H16`]).
pub fn write_dspine_seats_h16() -> String {
    emit_with(DSPINE_H16, false, true)
}

/// [`write_dspine_seats`] over one rank's heads of a group of four ([`DSPINE_H8`]).
pub fn write_dspine_seats_h8() -> String {
    emit_with(DSPINE_H8, false, true)
}

/// The one-seat program at a rank's heads, which the all-seats one is held to (never a program of its own).
#[cfg(test)]
fn write_dspine_at(heads: usize) -> String {
    match heads {
        16 => emit(DSPINE_H16, false),
        8 => emit(DSPINE_H8, false),
        _ => write_dspine(),
    }
}

/// Bytes of one seat's record of [`write_dspine_seats`]' table: a dispatch's argument block as the
/// host lays it, the split region at `0x28` included.
pub const SEAT_RECORD_BYTES: usize = 64;
/// Workgroups one seat of [`write_dspine_seats`] takes, as a shift: a tile of sixteen rows, thirty-two
/// heads and sixteen splits.
pub const DSPINE_SEAT_SHIFT: u32 = 9;
const _: () = assert!(1 << DSPINE_SEAT_SHIFT == 32 * DSPINE_KEY_SPLITS);
const _: () = assert!(DSPINE_SEAT_SHIFT == dspine_seat_shift(32));

/// The source of the all-seats DSpine attention over `heads` of a rank's share.
const fn dspine_seats_file(heads: usize) -> &'static str {
    match heads {
        16 => "attention_flash_dspine_seats_h16_gfx1201_v1.s",
        _ => "attention_flash_dspine_seats_h8_gfx1201_v1.s",
    }
}

pub fn write_gemma_full() -> String {
    emit(GEMMA_FULL, false)
}

/// Bytes one position of the four-bit key cache occupies at this row width, and where its scales
/// begin. The row `kv_pack_int4` and `kv_append_batched_int4` write.
const INT4_ROW_BYTES: usize = KV_STRIDE / 2 + KV_STRIDE / INT4_BLOCK_ELEMENTS * 2;
const INT4_SCALE_PLANE: usize = KV_STRIDE / 2;
/// Elements one block of the four-bit cache holds under one scale.
const INT4_BLOCK_ELEMENTS: usize = 32;

pub fn write() -> String {
    emit(QWEN35, false)
}

/// The same prompt attention over a four-bit key cache and an eight-bit float value cache.
pub fn write_narrow() -> String {
    emit(QWEN35, true)
}

/// **The same prompt attention at dense `qwen3`'s geometry** (TF-P02-079), half-precision cache.
pub fn write_qwen3() -> String {
    emit(QWEN3, false)
}

/// **The same prompt attention over one card's half of `qwen35`'s heads** on a tensor-parallel
/// pair (TF-P02-095 S13): twelve heads over two key heads.
pub fn write_qwen35_pair() -> String {
    emit(qwen35_share(2), false)
}

/// **The same prompt attention over one card's key head of `qwen35`** on a tensor-parallel group
/// (ADR-0049 slice S24-7): six heads over one key head.
pub fn write_qwen35_share_h6() -> String {
    emit(qwen35_share(1), false)
}

/// **The prompt attention of Qwen3.5 0.8B's full-attention layers**: 8 heads of 256 over 2 key heads.
pub fn write_qwen35_small_q8() -> String {
    emit(qwen35_small(2), false)
}

/// **One card's key head of Qwen3.5's small hybrids' prompt attention on a tensor group** (the group's split cache):
/// [`write_qwen35_small_q8`]'s body at four query heads over one key head, compact. Every head's arithmetic is the small
/// geometry's; only the head count and the strides it addresses by change, so each head answers the whole program's
/// bits for that head (the AMD backend's card test holds them). A card of two key heads (Qwen3.5 4B on a pair) runs
/// [`write_qwen35_small_q8`] itself.
pub fn write_qwen35_small_q4() -> String {
    emit(qwen35_small(1), false)
}

/// **The prompt attention of Qwen3.5 4B's full-attention layers**: 16 heads of 256 over 4 key heads.
pub fn write_qwen35_small_q16() -> String {
    emit(qwen35_small(4), false)
}

/// **The prompt attention of Qwen4-35B-A3B's full-attention layers**: 16 heads of 256 over 2 key heads.
pub fn write_qwen4_q16_kv2() -> String {
    emit(QWEN4_Q16_KV2, false)
}

/// **The prompt attention of Qwen4-35B-A3B's full-attention layers, a wave's rows a key head's query heads over two
/// tokens** ([`QWEN4_Q16_KV2_HEAD_ROWS`]): a workgroup is one wave, workgroup `g` the token pair `g / 2` of the chunk
/// and the key head `g mod 2`, so a chunk of `n` rows is `2 · ceil(n / 2)` workgroups. The arguments are
/// [`write_qwen4_q16_kv2`]'s (`0x3c`, `0x40`, `0x48` and `0x4c` included). Each row walks the grouped program's tiles that it
/// sees, in the same ascending order, with the same products in the same dimension order, the same softmax update and
/// the same epilogue, and every tile it skips is one the grouped program walks as the identity on that row, so every
/// row answers [`write_qwen4_q16_kv2`]'s bits (the AMD backend's permanent card test holds the two to it).
pub fn write_qwen4_head_rows_q16_kv2() -> String {
    emit_body(
        QWEN4_Q16_KV2_HEAD_ROWS,
        false,
        false,
        false,
        false,
        true,
        false,
    )
}

/// The kernel-forge name and source file of [`write_qwen4_head_rows_q16_kv2`].
pub const QWEN4_HEAD_ROWS_ATTENTION: (&str, &str) = (
    "attention-head-rows-q16-kv2",
    "attention_head_rows_q16_kv2_gfx1201_v1.s",
);

/// **One rank's key head of Qwen4-35B-A3B's prompt attention on a tensor group** (ADR-0049 amendment of 2026-12-11):
/// [`write_qwen4_q16_kv2`]'s body at eight query heads over one key head, a cache row of 256 whose key blocks end in
/// two rows of block keys, the same arguments. Every head answers the whole program's bits for that head (the AMD
/// backend's card test holds them).
pub fn write_qwen4_q8_kv1() -> String {
    emit(QWEN4_Q8_KV1, false)
}

/// [`write_qwen4_head_rows_q16_kv2`] over one rank's key head: a workgroup is one wave, workgroup `g` the token pair
/// `g` of the chunk, so a chunk of `n` rows is `ceil(n / 2)` workgroups. Every row answers [`write_qwen4_q8_kv1`]'s
/// bits, and so the whole program's for its head.
pub fn write_qwen4_head_rows_q8_kv1() -> String {
    emit_body(
        QWEN4_Q8_KV1_HEAD_ROWS,
        false,
        false,
        false,
        false,
        true,
        false,
    )
}

/// The kernel-forge name and source file of [`write_qwen4_head_rows_q8_kv1`].
pub const QWEN4_SHARE_HEAD_ROWS_ATTENTION: (&str, &str) = (
    "attention-head-rows-q8-kv1",
    "attention_head_rows_q8_kv1_gfx1201_v1.s",
);

/// **One sequence slice of a tensor-parallel grid's prompt attention over `key_heads` of `qwen35`'s
/// key heads** (ADR-0049 slice S24-8): four, two or one key heads, the slice's blocks, records of
/// the partial softmax instead of the attended rows.
pub fn write_qwen35_grid(key_heads: usize) -> String {
    emit(qwen35_grid(key_heads), false)
}

/// The source file of [`write_qwen35_grid`] at `key_heads`.
pub const fn qwen35_grid_file(key_heads: usize) -> &'static str {
    match key_heads {
        4 => "attention_flash_wide_grid_gfx1201_v1.s",
        2 => "attention_flash_wide_grid_h12_gfx1201_v1.s",
        _ => "attention_flash_wide_grid_h6_gfx1201_v1.s",
    }
}

/// **The same prompt attention at the routed engine's geometry** ([`MHA128`]): sixteen heads of 128
/// over sixteen key heads, a cache row of 2,048.
pub fn write_mha128() -> String {
    emit(MHA128, false)
}

/// **The routed engine's prompt attention over one card's share of `key_heads` key heads** ([`mha128_share`]).
pub fn write_mha128_share(key_heads: usize) -> String {
    emit(mha128_share(key_heads), false)
}

/// The source file of [`write_mha128_share`] at `key_heads`.
pub const fn mha128_share_file(key_heads: usize) -> &'static str {
    match key_heads {
        4 => "attention_flash_mha128_h4_gfx1201_v1.s",
        _ => "attention_flash_mha128_h8_gfx1201_v1.s",
    }
}

/// **The same prompt attention at Qwen3-Reranker 4B's geometry**: thirty-two heads over eight.
pub fn write_qwen3_32() -> String {
    emit(QWEN3_32, false)
}

/// **Qwen3-Reranker 4B's prompt attention over one card's share of `key_heads` key heads** ([`qwen3_32_share`]).
pub fn write_qwen3_32_share(key_heads: usize) -> String {
    emit(qwen3_32_share(key_heads), false)
}

/// The source file of [`write_qwen3_32_share`] at `key_heads`: four (a pair's card) or two (a group of four's).
pub const fn qwen3_32_share_file(key_heads: usize) -> &'static str {
    match key_heads {
        4 => "attention_flash_h128x32_h16_gfx1201_v1.s",
        _ => "attention_flash_h128x32_h8_gfx1201_v1.s",
    }
}

/// **The same body over heads of sixty-four with no causal mask**, for the Llama bidirectional
/// encoders.
pub fn write_llama_bidirectional() -> String {
    emit(LLAMA_BIDIRECTIONAL, false)
}

fn emit(geometry: Geometry, narrow: bool) -> String {
    emit_with(geometry, narrow, false)
}

fn emit_with(geometry: Geometry, narrow: bool, seats: bool) -> String {
    emit_mode(geometry, narrow, seats, false)
}

fn emit_mode(geometry: Geometry, narrow: bool, seats: bool, shared: bool) -> String {
    emit_body(geometry, narrow, seats, shared, false, false, false)
}

/// **The body of every program of this module**; `codes` reads Gemma 4's FP8 cache (ADR-0050 amendment of
/// 2026-12-07): a byte an element, keys the E4M3 codes of `16 · k` read with plain loads and widened to the
/// half-precision operand in registers (`v_cvt_pk_f32_fp8`, `v_cvt_pk_rtz_f16_f32`: every E4M3 value is a
/// half-precision value) and each score multiplied by `1 / 16`; values E4M3 codes laid out by
/// `gemma4::GEMMA4_FP8_VALUE_RUN`, a run of 32 dimensions read by one transposed load and widened into its two
/// operands. Every product, the softmax and the folds are the half-precision program's: over a cache that holds the
/// same numbers (keys `16 · k`), a row answers that program's bits.
///
/// `head_rows` (2026-12-07, [`write_gemma4_head_rows_attention_fp8`]): a tile's sixteen rows are a key head's query heads
/// times `16 / group` tokens (row `r` the token `r / group` of the tile, the head `group · k + r mod group`), so a
/// workgroup is a tile, a key head and a workgroup of the spread walk. Every row's products, softmax and folds are the
/// per-head program's, so a row answers its bits.
// The geometry's fields keep the names the program body has always used for its constants.
#[allow(clippy::too_many_lines, non_snake_case)]
fn emit_body(
    geometry: Geometry,
    narrow: bool,
    seats: bool,
    shared: bool,
    codes: bool,
    head_rows: bool,
    products: bool,
) -> String {
    let Geometry {
        head_dim: HEAD_DIM,
        query_stride: QUERY_STRIDE,
        group: GROUP,
        heads: HEADS,
        kv_stride: KV_ROW,
        causal: CAUSAL,
        radius,
        split_head,
        unit_scale,
        grouped,
        key_splits: _,
        grid,
        seat_tiles,
        walk,
        tile_out,
        indexed,
    } = geometry;
    assert!(
        !tile_out || (seats && !narrow && !grid && geometry.key_splits == 1),
        "a tile of the output is an all-seats program's half-precision store"
    );
    assert!(
        walk.is_none_or(|walk| seats
            && CAUSAL
            // a sliding walk is one wave a unit (the window only moves where the walk starts)
            && (split_head || radius.is_some())
            && !grouped
            && !narrow
            && (!grid || seats)
            && geometry.key_splits == 1
            && walk.pairs.is_power_of_two()
            && (walk.pairs > 1 || head_rows)
            && walk.range_tiles.is_power_of_two()
            // a pair is left out of a row it saw no key of only because a hidden score is `-inf`
            // (an all-seats program's mask), so its maximum stays the walk's start
            && seat_tiles > 1),
        "a walk shared over fixed ranges is a causal all-seats walk: the split head's, or a sliding one's"
    );
    assert!(
        !shared
            || (split_head
                && radius.is_none()
                && walk.is_some_and(|walk| walk.groups == 2)
                && tile_out),
        "a walk whose key tiles a key head's query heads share is the full layers' split-head walk"
    );
    assert!(
        !products || (shared && codes),
        "the eight-bit products are the shared walk's over the FP8 cache"
    );
    // (Qwen4's sparse walk, a key head's query heads over two tokens: one wave a workgroup, nothing staged)
    let indexed_head_rows = head_rows && indexed;
    assert!(
        !indexed_head_rows
            || (!grouped
                && !split_head
                && walk.is_none()
                && GROUP.is_power_of_two()
                && GROUP < TILE
                && (HEADS / GROUP).is_power_of_two()),
        "a sparse walk's tile of a key head's query heads is one wave of the ungrouped indexed walk"
    );
    assert!(
        !head_rows
            || indexed_head_rows
            || (!shared
                && split_head
                && radius.is_none()
                && walk.is_some_and(|walk| walk.units()
                    == GEMMA4_FULL_WALK_PAIRS * GEMMA4_FULL_WALK_GROUPS
                    && (walk.groups == 2 || walk.pairs == 1))
                && GROUP.is_power_of_two()
                && GROUP <= TILE),
        "a tile of a key head's query heads is the full layers' split-head spread walk"
    );
    // tokens a query tile holds, as a shift: sixteen, or the tile's share of a key head's query heads
    let row_shift = if head_rows {
        (TILE / GROUP).ilog2()
    } else {
        TILE.ilog2()
    };
    // **every unit of the walk a workgroup of its own** (the head-rows spread program): the units' sums meet in the
    // shared walk's fold, and a unit with no range of its tile ends at once as the shared walk's does
    let spread_units = head_rows && walk.is_some_and(|walk| walk.pairs == 1);
    // **A unit of the walk** is the split head's pair of waves, or one wave of a sliding head: its
    // ranges are walked without the pair's exchange, so a unit past its last range just stops
    let units_of_one = walk.is_some() && !split_head;
    // workgroups a head's walk is spread over
    let spread = walk.map_or(1, Walk::all_groups);
    // **A pool past 2^32 bytes** (Gemma 4's lane blocks, 2026-12-06): a tile's block is placed by 64-bit bases of the
    // key and value arenas (`s[36:37]`, `s[38:39]`), never by a 32-bit offset from them; the other programs keep the
    // offset, their reach the arena's first 2^32 bytes (`chunk::BlockOffset`)
    let far = tile_out || (grid && seats);
    assert!(
        !(far && narrow),
        "a far pool's tile is the half-precision cache's"
    );
    assert!(
        !codes || (tile_out && unit_scale && !narrow && !grouped && !grid),
        "Gemma 4's FP8 cache is read by its all-seats programs"
    );
    let (keys, values) = if far {
        ("s[36:37]", "s[38:39]")
    } else {
        ("s[8:9]", "s[10:11]")
    };
    assert!(
        spread.is_power_of_two() && (spread == 1 || tile_out || (grid && seats)),
        "a spread walk is an all-seats program's, its wave rows named by the tile's token"
    );
    assert!(
        seat_tiles.is_power_of_two() && (seat_tiles == 1 || (seats && unit_scale && !grouped)),
        "a seat's slot of several tiles is an all-seats program's, its tile and head cut by a shift"
    );
    assert!(
        !grid
            || (CAUSAL
                && !narrow
                && geometry.key_splits == 1
                && (seats || (radius.is_none() && !split_head))),
        "a grid slice's walk is the causal half-precision walk's"
    );
    // **a slice of a Gemma 4 group** (ADR-0049 amendment of 2026-12-12): the all-seats walk over the slice's own tiles,
    // s27 its compact tile (its table's entry), s26 that tile's true position, s90 the slice, s91 its slices' logarithm
    let slices = grid && seats;
    assert!(
        !slices || (walk.is_some() && !shared && !codes && !indexed && !products),
        "a Gemma 4 slice's walk is the per-head or head-rows walk over the half-precision cache"
    );
    let grouped = grouped && !narrow;
    assert!(
        !indexed
            || ((grouped || indexed_head_rows)
                && CAUSAL
                && !narrow
                && !shared
                && !seats
                && !grid
                && !codes
                && !tile_out
                && walk.is_none()
                && radius.is_none()
                && !split_head
                && geometry.key_splits == 1),
        "the indexed cache is read by the grouped causal walk of one chunk"
    );
    /// Bytes one staged operand of a key tile occupies in the group segment: a lane's sixteen.
    const SLOT: usize = 512;
    let DIM_TILES = geometry.dim_tiles();
    // operands of a staged key tile (and as many of the value) each wave of a group loads
    let share = DIM_TILES.div_ceil(GROUP);
    const STAGE_INDEX: [&str; 4] = ["s48", "s52", "s53", "s63"];
    let STAGE = geometry.stage();
    assert!(!grouped || (share <= STAGE_INDEX.len() && 8 * share <= 4 * STAGE));
    // **A narrower stage, and it is what makes the widening fit.** At eight dimension tiles the
    // scratch is thirty-two registers and this kernel already stands two short of the file; at four
    // it is sixteen, and the sixteen it gives back are what the widening's constants, the block
    // scale and its address live in. A stage is then thirty-two elements a lane, which is exactly
    // one block, so a stage stands under one scale.
    // (a shared walk stages four too: the sixteen registers it gives back hold the next tile's operands in flight)
    let stage = if narrow || shared {
        DIM_TILES / 4
    } else {
        STAGE
    };
    let qf = 8;
    let o = qf + 4 * DIM_TILES;
    let s = o + 8 * DIM_TILES;
    let kv = s + 8;
    // **The operand bank is also the query's scratch**, which takes sixteen registers — two
    // dimension tiles in single precision — whatever the stage. At a head of sixty-four a stage is
    // eight registers, and the query's loads ran on into the softmax registers and its own address.
    let maxv = kv + (4 * stage).max(16);
    let den = maxv + 1;
    let kaddr = den + 1;
    let vaddr = kaddr + 1;
    let qaddr = vaddr + 1;
    let keyidx = qaddr + 1;
    let qidx = keyidx + 1;
    let negbig = qidx + 1;
    let tmp = negbig + 1;
    // Only the narrow variant carries these: where this lane's block scales are read from, the four
    // a key tile needs, and the three constants the widening runs on.
    let saddr = tmp + 6;
    let spare = saddr + 1;
    let block_scale = spare + 1;
    let bias = block_scale + 1;
    let minus = bias + 1;
    // Where the shifted row maximum and the shift itself live; both are the narrow variant's and
    // both stand above every register the widening keeps.
    let shifted = minus + 1;
    let shift = shifted + 1;
    // **Where the lane's part of the key and value addresses lives.** The address itself is built
    // once a tile from a block of the table plus these, so they are held rather than advanced.
    //
    // The half-precision variant spends the narrow variant's scale registers on them, and that is
    // the whole of its room: its widening stage is eight dimension tiles, which puts its topmost
    // register at `v255`, the last of the file. The narrow variant stages four and stops at `v244`,
    // so the three bases its own addressing needs — nibbles, scale plane, values — have room; it
    // keeps the region folded into its pointer until it is given the same treatment
    // (`TF-P02-068` step two).
    // The narrow variant declares two hundred and forty-eight registers and reaches `v244`, so its
    // three bases are the three above it; the half-precision one spends the scale registers it does
    // not carry. Neither needs a wider declaration.
    let (kbase, sbase, vbase) = if narrow {
        (shift + 1, shift + 2, shift + 3)
    } else {
        (tmp + 6, tmp + 6, tmp + 7)
    };
    let tile_shift = TILE.ilog2();
    // a block's bytes as a shift of its number: sixteen positions of a row of halves
    let block_shift = BLOCK_POSITIONS.ilog2() + KV_ROW.ilog2() + u32::from(!codes);
    // The score is scaled by one over the square root of the head width, which this width makes an
    // exact power of two. Gemma 4's heads score unscaled; Muse Glimmer's heads of 128 share their
    // addressing but scale the score after the dot, as its oracle does (its query gain the file's own).
    let scale = format!(
        "{:#010x}",
        if codes {
            1.0f32 / super::gemma4::GEMMA4_FP8_KEY_SCALE
        } else if unit_scale && HEAD_DIM != MUSE_HEAD_DIM {
            1.0f32
        } else {
            1.0f32 / (HEAD_DIM as f32).sqrt()
        }
        .to_bits()
    );

    let vox = HEAD_DIM == 128
        && HEADS == 16
        && GROUP == 8
        && KV_ROW == 256
        && radius.is_none()
        && seats
        && !codes
        && !shared
        && !head_rows
        && !grid
        && geometry.key_splits == 1
        && seat_tiles == 1;
    let mut out = if vox {
        Source::new(
            if CAUSAL {
                "attention_flash_vox_seats_gfx1201_v1.s"
            } else {
                "attention_flash_vox_bidirectional_seats_gfx1201_v1.s"
            },
            &format!(
                "Project-owned gfx1201 {} attention of VoxCPM2's layers (ADR-0071) over every seat's record of a round in one dispatch: {HEADS} heads of {HEAD_DIM} over {} key heads, scores scaled by one over the square root of the head width, a pool row of {KV_ROW} half-precision elements through the seat's block table, on half-precision matrix instructions. A record is a tile of up to sixteen rows of one seat; one wave owns sixteen query rows of one head and walks the key history in sixteen-key tiles.",
                if CAUSAL { "causal" } else { "bidirectional" },
                HEADS / GROUP
            ),
        )
    } else if products {
        Source::new(
            GEMMA4_SHARED_ATTENTION_FP8_PRODUCTS.1,
            &format!(
                "Project-owned gfx1201 lossy causal prompt attention of Gemma 4 31B's full layers under the model's FP8 prompt mode, over every seat of a wave in one dispatch: {HEADS} heads of {HEAD_DIM} over {} key heads, a pool row of {KV_ROW} bytes of E4M3 codes through the seat's block table, both products on v_wmma_f32_16x16x16_fp8_fp8. The shared walk's workgroups, units and fold; the query narrowed to E4M3 once with the key codes' scale and log2(e) folded in, as two terms (its codes and its residual's) whose products sum to the score, each key and value tile staged once through local memory as the codes lie (a value run's two operands one permute of its transposed load), two staged tiles and two exchanges of the split head's partial scores so a tile takes one barrier, the running maximum moved only when a row passes it by more than eight binades so the softmax weights narrow to E4M3 below 2^8, the row total summed from the narrowed weights the value product reads.",
                HEADS / GROUP
            ),
        )
    } else if codes {
        Source::new(
            if shared {
                gemma4_shared_attention_file(geometry, true)
            } else if head_rows {
                gemma4_head_rows_file(geometry)
            } else {
                gemma4_sliding_fp8_file(geometry)
            },
            &format!(
                "Project-owned gfx1201 causal prompt and decode attention of Gemma 4 over its FP8 cache (ADR-0050 amendment of 2026-12-07) over every seat of a wave in one dispatch: {HEADS} heads of {HEAD_DIM} over {} key heads, {}, a pool row of {KV_ROW} bytes through the seat's block table. Keys are the E4M3 codes of sixteen times the key, widened to half precision in registers, each score multiplied by one sixteenth; values are E4M3 codes whose runs of 32 dimensions one transposed load reads as sixteen pairs, widened to their two half-precision operands. The products, the softmax, the walk and its folds are the half-precision program's{}, so over a cache of the same numbers a row answers its bits.",
                HEADS / GROUP,
                radius.map_or(
                    "every position up to the query's".to_owned(),
                    |radius| format!("a key at most {radius} positions behind its query")
                ),
                if shared {
                    ", each key and value tile staged once through local memory for a key head's query heads"
                } else if head_rows && walk.is_some_and(|walk| walk.pairs == 1) {
                    ", a tile's sixteen rows a key head's query heads over two tokens, every unit of the walk a workgroup of one pair whose raw sums the last of a tile's units folds in the per-head program's order"
                } else if head_rows {
                    ", a tile's sixteen rows a key head's query heads over two tokens (the per-head program's rows, read once a key head)"
                } else {
                    ""
                }
            ),
        )
    } else if indexed_head_rows {
        Source::new(
            if HEADS == 8 {
                QWEN4_SHARE_HEAD_ROWS_ATTENTION.1
            } else {
                QWEN4_HEAD_ROWS_ATTENTION.1
            },
            &format!(
                "Project-owned gfx1201 causal prompt attention of Qwen4-35B-A3B's full-attention layers under the sparse attention's masks (ADR-0068 §9): {HEADS} heads of {HEAD_DIM} elements over {} key heads, a cache row of {KV_ROW} whose key blocks carry a row of block keys, on half-precision matrix instructions. A workgroup is one wave whose sixteen rows are a key head's {GROUP} query heads over two consecutive tokens, so a key tile is skipped unless one of the two tokens selects one of its blocks; every row walks the tiles it sees in the grouped program's order with its products, softmax and epilogue, so a row answers that program's bits.",
                HEADS / GROUP
            ),
        )
    } else if head_rows && slices {
        Source::new(
            gemma4_grid_decode_file(geometry, true),
            &format!(
                "Project-owned gfx1201 decode and verify attention of one sequence slice of Gemma 4's full layers on a tensor group (ADR-0049 amendment of 2026-12-12) over every seat of a wave in one dispatch: {HEADS} heads of {HEAD_DIM} over {} key head, unscaled scores, a pool row of {KV_ROW} half-precision elements through the seat's block table, on half-precision matrix instructions. A tile's sixteen rows are a key head's query heads over {} {}, so each key and value tile is read once a key head{}. The group's table holds sixteen times s positions a block and this card its sixteen rows of each, so the slice's tile t is its table's entry t and the seat's positions from 16 * (c + t * s); the deep walk, its products, softmax and folds are the one-card program's over the slice's tiles, each tile's mask at its true position. Each row's record, a row and 256 columns of a head, is its unnormalized accumulator, its maximum and its total, for the merge across the slices.",
                HEADS / GROUP,
                TILE / GROUP,
                if TILE / GROUP == 1 { "token" } else { "tokens" },
                if walk.is_some_and(|walk| walk.pairs == 1) {
                    ", every unit of the walk a workgroup of one pair whose raw sums the last of a tile's units folds in the per-head program's order"
                } else {
                    ""
                }
            ),
        )
    } else if head_rows {
        Source::new(
            if walk.is_some_and(|walk| walk.pairs == 1) {
                GEMMA4_HEAD_ROWS_SPREAD_ATTENTION.1
            } else {
                GEMMA4_HEAD_ROWS_ATTENTION.1
            },
            &format!(
                "Project-owned gfx1201 decode and verify attention of Gemma 4 31B's full layers over its half-precision cache over every seat of a wave in one dispatch: {HEADS} heads of {HEAD_DIM} over {} key heads, unscaled scores, a pool row of {KV_ROW} half-precision elements through the seat's block table, on half-precision matrix instructions. A tile's sixteen rows are a key head's query heads over two tokens, so each key and value tile is read once a key head{}; every row's products, softmax and folds are the per-head program's, so a row answers the shared walk's bits.",
                HEADS / GROUP,
                if walk.is_some_and(|walk| walk.pairs == 1) {
                    ", every unit of the walk a workgroup of one pair whose raw sums the last of a tile's units folds in the per-head program's order"
                } else {
                    ""
                }
            ),
        )
    } else if shared {
        Source::new(
            gemma4_shared_attention_file(geometry, false),
            &format!(
                "Project-owned gfx1201 causal prompt and decode attention of Gemma 4's full layers over every seat of a wave in one dispatch, the key and value tiles shared by a key head's query heads: {HEADS} heads of {HEAD_DIM} over {} key heads, unscaled scores, a pool row of {KV_ROW} half-precision elements through the seat's block table, on half-precision matrix instructions. A workgroup is one tile of sixteen rows, one key head and one unit of the walk over fixed ranges of the absolute key grid: its sixteen waves (each query head's two halves) stage each key and value tile once through local memory, two operands a wave, and read it there. Every unit publishes its sums, and the last of a row tile's units to arrive folds them in the order the per-head program folds its pairs and its workgroups, so every row answers that program's bits.",
                HEADS / GROUP
            ),
        )
    } else if seat_tiles > 1 && grid {
        Source::new(
            gemma4_attention_file(geometry),
            &format!(
                "Project-owned gfx1201 causal prompt and decode attention of one sequence slice of Gemma 4's layers on a tensor group (ADR-0049 amendment of 2026-12-12) over every seat of a wave in one dispatch: {HEADS} heads of {HEAD_DIM} over {} key {}, {}, unscaled scores, a pool row of {KV_ROW} half-precision elements through the seat's block table, on half-precision matrix instructions. The group's table holds sixteen times s positions a block and this card its sixteen rows of each, so the slice's tile t is its table's entry t and the seat's positions from 16 * (c + t * s); the walk, its products, softmax and folds are the one-card program's over the slice's tiles, each tile's mask and window at its true position. Each row's record, a row and 256 columns of a head, is its unnormalized accumulator, its maximum and its total, for the merge across the slices.",
                HEADS / GROUP,
                if HEADS / GROUP == 1 { "head" } else { "heads" },
                radius.map_or_else(
                    || "every key up to the row's own position".to_owned(),
                    |radius| format!("a key at most {radius} positions behind its row")
                ),
            ),
        )
    } else if seat_tiles > 1 {
        Source::new(
            gemma4_attention_file(geometry),
            &format!(
                "Project-owned gfx1201 causal prompt and decode attention of {} over every seat of a wave in one dispatch: {HEADS} heads of {HEAD_DIM} over {} key {}, {}, {}, a pool row of {KV_ROW} half-precision elements through the seat's block table, on half-precision matrix instructions. A seat's record is the argument block a dispatch of it alone carries; its slot is {seat_tiles} tiles of sixteen rows times the heads, and a tile past its tokens ends at once. One wave owns sixteen query rows of one head and walks the key history in sixteen-key tiles of the absolute position grid.",
                if HEAD_DIM == MUSE_HEAD_DIM {
                    "Muse Glimmer 1.5 30B (ADR-0016 amendment of 2026-12-19)"
                } else {
                    "Gemma 4 (ADR-0016 amendment of 2026-12-02)"
                },
                HEADS / GROUP,
                if GROUP == HEADS { "head" } else { "heads" },
                match radius {
                    None | Some(MUSE_FULL_RADIUS) => "every position up to the query's".to_owned(),
                    Some(radius) => format!("a key at most {radius} positions behind its query"),
                },
                if HEAD_DIM == MUSE_HEAD_DIM {
                    "scores scaled by one over the square root of the head width after the dot"
                } else {
                    "unscaled scores"
                },
            ),
        )
    } else if grid {
        Source::new(
            qwen35_grid_file(HEADS / GROUP),
            &format!(
                "Project-owned gfx1201 causal grouped-query prompt attention over one sequence slice of a tensor-parallel grid (ADR-0049 S24-8): {HEADS} heads of two hundred and fifty-six elements over {} key heads, six query heads to a key head, a cache row of {KV_ROW}, on half-precision matrix instructions. The card's cache holds every s-th block of the seat, compacted: the walk reads the slice's table entry by entry while the causal bound and the walk's end read each tile's true position, 16 * (c + i * s). Each query's record is its unnormalized accumulator, then its running maximum and total, for the merge across the slices.",
                HEADS / GROUP
            ),
        )
    } else if HEAD_DIM == 128 && HEADS == 64 && seats {
        Source::new(
            if CAUSAL {
                "attention_flash_gemma4_dflash_sliding_seats_gfx1201_v1.s"
            } else {
                "attention_flash_gemma4_dflash_full_seats_gfx1201_v1.s"
            },
            &format!(
                "Project-owned gfx1201 block attention of Gemma 4 31B's DFlash drafter over every seat of a draft in one dispatch: sixty-four heads of one hundred and twenty-eight elements over eight key heads, {}, the walk cut into {} splits folded in split order, scores scaled by one over the square root of the head width, a half-precision drafter cache row of {KV_ROW} through the seat's block table. A prologue reads each workgroup's seat record (the arguments a dispatch of that seat alone carries), so a seat's rows are the bits they are alone.",
                if CAUSAL {
                    "causal, every query of the block over the seat's drafter context and the block's rows up to its own, a key at most 2047 positions behind its query"
                } else {
                    "no mask, every query of the block over the seat's whole drafter context and every row of the block"
                },
                geometry.key_splits
            ),
        )
    } else if HEAD_DIM == 128 && HEADS == 32 && GROUP == 8 && seats {
        Source::new(
            if CAUSAL {
                "attention_flash_gemma4_dflash_rank_sliding_seats_gfx1201_v1.s"
            } else {
                "attention_flash_gemma4_dflash_rank_full_seats_gfx1201_v1.s"
            },
            &format!(
                "Project-owned gfx1201 block attention of one pair rank's share of Gemma 4 31B's DFlash drafter over every seat of a draft in one dispatch: thirty-two heads of one hundred and twenty-eight elements over four key heads, {}, the walk cut into {} splits folded in split order, scores scaled by one over the square root of the head width, a half-precision drafter cache row of {KV_ROW} through the seat's block table: the whole drafter's program at the rank's geometry, so every head and seat answers the bits it answers on one card.",
                if CAUSAL {
                    "causal, a key at most 2047 positions behind its query"
                } else {
                    "no mask, the seat's whole drafter context and every row of the block"
                },
                geometry.key_splits
            ),
        )
    } else if HEAD_DIM == 128
        && (HEADS == 32 || HEADS == 16)
        && GROUP == 4
        && !CAUSAL
        && radius == Some(2047)
        && geometry.key_splits == GEMMA4_DFLASH_KEY_SPLITS
        && seats
    {
        let whole = HEADS == 32;
        Source::new(
            if whole {
                "attention_flash_muse_dflash_seats_gfx1201_v1.s"
            } else {
                "attention_flash_muse_dflash_rank_seats_gfx1201_v1.s"
            },
            &format!(
                "Project-owned gfx1201 block attention of {} over every seat of a draft in one dispatch: {HEADS} heads of one hundred and twenty-eight elements over {} key heads, four query heads to a key head, no causal mask, every query of the block over the seat's drafter context and every row of the block, a key at most 2047 positions from its query either way, the walk cut into {} splits folded in split order, scores scaled by one over the square root of the head width, a half-precision drafter cache row of {KV_ROW} through the seat's ring row: Gemma 4 12B's drafter program without its causal bound. A prologue reads each workgroup's seat record (the arguments a dispatch of that seat alone carries), so a seat's rows are the bits they are alone.",
                if whole {
                    "Muse Glimmer's DFlash 2 drafter"
                } else {
                    "one pair rank's share of Muse Glimmer's DFlash 2 drafter"
                },
                HEADS / GROUP,
                geometry.key_splits
            ),
        )
    } else if HEAD_DIM == 128
        && (HEADS == 32 || HEADS == 16)
        && GROUP == 4
        && matches!(radius, None | Some(2047))
        && geometry.key_splits == GEMMA4_DFLASH_KEY_SPLITS
        && seats
    {
        let whole = HEADS == 32;
        Source::new(
            match (whole, CAUSAL) {
                (true, true) => "attention_flash_gemma4_dflash12b_sliding_seats_gfx1201_v1.s",
                (true, false) => "attention_flash_gemma4_dflash12b_full_seats_gfx1201_v1.s",
                (false, true) => "attention_flash_gemma4_dflash12b_rank_sliding_seats_gfx1201_v1.s",
                (false, false) => "attention_flash_gemma4_dflash12b_rank_full_seats_gfx1201_v1.s",
            },
            &format!(
                "Project-owned gfx1201 block attention of {} over every seat of a draft in one dispatch: {HEADS} heads of one hundred and twenty-eight elements over {} key heads, four query heads to a key head, {}, the walk cut into {} splits folded in split order, scores scaled by one over the square root of the head width, a half-precision drafter cache row of {KV_ROW} through the seat's block table: the 31B drafter's program at this geometry. A prologue reads each workgroup's seat record (the arguments a dispatch of that seat alone carries), so a seat's rows are the bits they are alone.",
                if whole {
                    "Gemma 4 12B's DFlash drafter"
                } else {
                    "one pair rank's share of Gemma 4 12B's DFlash drafter"
                },
                HEADS / GROUP,
                if CAUSAL {
                    "causal, a key at most 2047 positions behind its query"
                } else {
                    "no mask, the seat's whole drafter context and every row of the block"
                },
                geometry.key_splits
            ),
        )
    } else if HEAD_DIM == 128 && HEADS == 8 && GROUP == 8 && CAUSAL && radius == Some(2047) && seats
    {
        Source::new(
            "attention_flash_qwen4_dflash_rank_sliding_seats_gfx1201_v1.s",
            &format!(
                "Project-owned gfx1201 block attention of one pair rank's share of Qwen4-35B-A3B's DFlash 2 drafter over every seat of a draft in one dispatch: eight heads of one hundred and twenty-eight elements over one key head, causal, every query of the block over the seat's drafter context and the block's rows up to its own, a key at most 2047 positions behind its query, the walk cut into {} splits folded in split order, scores scaled by one over the square root of the head width, a half-precision drafter cache row of {KV_ROW} through the seat's ring row: the whole drafter's program at the rank's geometry, so every head and seat answers the bits it answers on one card.",
                geometry.key_splits
            ),
        )
    } else if HEAD_DIM == 128 && HEADS == 16 && CAUSAL && radius == Some(2047) && seats {
        Source::new(
            "attention_flash_qwen4_dflash_sliding_seats_gfx1201_v1.s",
            &format!(
                "Project-owned gfx1201 block attention of Qwen4-35B-A3B's DFlash 2 drafter over every seat of a draft in one dispatch: sixteen heads of one hundred and twenty-eight elements over two key heads, causal, every query of the block over the seat's drafter context and the block's rows up to its own, a key at most 2047 positions behind its query, the walk cut into {} splits folded in split order, scores scaled by one over the square root of the head width, a half-precision drafter cache row of {KV_ROW} through the seat's ring row. A block of eight rows holds its tile's rows past it to its last and stores none of them. A prologue reads each workgroup's seat record (the arguments a dispatch of that seat alone carries), so a seat's rows are the bits they are alone.",
                geometry.key_splits
            ),
        )
    } else if HEAD_DIM == 128 && CAUSAL && radius.is_some() && seats && HEADS != 32 {
        Source::new(
            dspine_seats_file(HEADS),
            &format!(
                "Project-owned gfx1201 DSpine drafter block attention over every seat of a draft in one dispatch, over one rank's share of a tensor group's heads: {HEADS} heads of one hundred and twenty-eight elements over {} key heads, the thirty-two-head program's body emitted at this geometry behind the same seat prologue, so every head and seat answers the bits it answers on one card.",
                HEADS / GROUP
            ),
        )
    } else if HEAD_DIM == 128 && CAUSAL && radius.is_some() && !seats && HEADS != 32 {
        Source::new(
            "attention_flash_dspine_share_gfx1201_v1.s",
            "Project-owned gfx1201 DSpine drafter block attention over one rank's share of a tensor group's heads (test only).",
        )
    } else if HEAD_DIM == 128 && CAUSAL && radius.is_some() && seats {
        Source::new(
            "attention_flash_dspine_seats_gfx1201_v1.s",
            "Project-owned gfx1201 DSpine drafter block attention over every seat of a draft in one dispatch: a prologue reads each workgroup's seat record (the arguments a dispatch of that seat alone carries) and its workgroup within the seat, then the single-seat program runs unchanged, so a seat's rows are the bits they are alone.",
        )
    } else if HEAD_DIM == 128 && CAUSAL && radius.is_some() {
        Source::new(
            "attention_flash_dspine_gfx1201_v1.s",
            "Project-owned gfx1201 DSpine drafter block attention: thirty-two heads of one hundred and twenty-eight elements over eight key heads, causal, every query of the block over the seat's drafter context and the block's rows up to its own, a key at most 8191 positions behind its query, the walk cut into sixteen splits folded in split order, scores scaled by one over the square root of the head width, half-precision cache through the block table.",
        )
    } else if HEAD_DIM == 128 && !CAUSAL {
        Source::new(
            "attention_flash_dflash_gfx1201_v1.s",
            "Project-owned gfx1201 DFlash drafter block attention: thirty-two heads of one hundred and twenty-eight elements over eight key heads, no causal mask, every query of the block over the seat's drafter context and the block within an inclusive radius of 2047 positions, scores scaled by one over the square root of the head width, half-precision cache through the block table.",
        )
    } else if radius.is_some() {
        Source::new(
            "attention_flash_gemma_sliding_gfx1201_v1.s",
            "Project-owned gfx1201 Gemma bidirectional sliding attention: four heads of 256 over two key heads, inclusive radius 512, unscaled scores and a 512-element cache row.",
        )
    } else if split_head {
        Source::new(
            "attention_flash_gemma_full_gfx1201_v1.s",
            "Project-owned gfx1201 Gemma bidirectional full attention: two waves split a head of 512, exchange their partial scores through 2048 bytes of LDS, and each write 256 output elements using the same unscaled softmax.",
        )
    } else if HEAD_DIM == 64 && !CAUSAL {
        Source::new(
            "attention_flash_h64x32_bidirectional_gfx1201_v1.s",
            "Project-owned gfx1201 bidirectional grouped-query prompt attention at the Llama 3.2 1B encoders' geometry: thirty-two heads of sixty-four elements over eight key heads, four query heads to a key head, a cache row of five hundred and twelve, on half-precision matrix instructions. The causal program's body with the causal bound replaced by the chunk's: every query sees every key from the chunk's first position to its last, and none past it.",
        )
    } else if HEAD_DIM == 256 && HEADS == 8 && GROUP == 4 {
        Source::new(
            "attention_flash_wide_q8_gfx1201_v1.s",
            "Project-owned gfx1201 causal grouped-query prompt attention at Qwen3.5 0.8B's full-attention geometry: eight heads of two hundred and fifty-six elements over two key heads, four query heads to a key head, a cache row of five hundred and twelve, on half-precision matrix instructions. The twenty-four-head program's body emitted at this geometry: one wave owns sixteen query tokens of one head and walks the key history in sixteen-key tiles.",
        )
    } else if HEAD_DIM == 256 && HEADS == 16 && GROUP == 4 {
        Source::new(
            "attention_flash_wide_q16_gfx1201_v1.s",
            "Project-owned gfx1201 causal grouped-query prompt attention at Qwen3.5 4B's full-attention geometry: sixteen heads of two hundred and fifty-six elements over four key heads, four query heads to a key head, a cache row of one thousand and twenty-four, on half-precision matrix instructions. The twenty-four-head program's body emitted at this geometry: one wave owns sixteen query tokens of one head and walks the key history in sixteen-key tiles.",
        )
    } else if HEAD_DIM == 256 && HEADS == 8 && GROUP == 8 {
        Source::new(
            "attention_flash_wide_q8_kv1_gfx1201_v1.s",
            "Project-owned gfx1201 causal grouped-query prompt attention over one rank's key head of Qwen4-35B-A3B's full-attention layers on a tensor group (ADR-0049 amendment of 2026-12-11): eight heads of two hundred and fifty-six elements over one key head, a cache row of two hundred and fifty-six whose key blocks end in two rows of block keys, on half-precision matrix instructions. The sixteen-head program's body emitted at this geometry, so every head answers what it answers on one card: one wave owns sixteen query tokens of one head and walks the key history in sixteen-key tiles.",
        )
    } else if HEAD_DIM == 256 && HEADS == 16 && GROUP == 8 {
        Source::new(
            "attention_flash_wide_q16_kv2_gfx1201_v1.s",
            "Project-owned gfx1201 causal grouped-query prompt attention at Qwen4-35B-A3B's full-attention geometry: sixteen heads of two hundred and fifty-six elements over two key heads, eight query heads to a key head, a cache row of five hundred and twelve, on half-precision matrix instructions. The twenty-four-head program's body emitted at this geometry: one wave owns sixteen query tokens of one head and walks the key history in sixteen-key tiles.",
        )
    } else if HEAD_DIM == 256 && HEADS == 12 {
        Source::new(
            "attention_flash_wide_h12_gfx1201_v1.s",
            "Project-owned gfx1201 causal grouped-query prompt attention over one card's half of a tensor-parallel pair's heads: twelve heads of two hundred and fifty-six elements over two key heads, six query heads to a key head, a cache row of five hundred and twelve, on half-precision matrix instructions. The twenty-four-head program's body emitted at this geometry, so every head answers what it answers: one wave owns sixteen query tokens of one head and walks the key history in sixteen-key tiles.",
        )
    } else if HEAD_DIM == 256 && HEADS == 6 {
        Source::new(
            "attention_flash_wide_h6_gfx1201_v1.s",
            "Project-owned gfx1201 causal grouped-query prompt attention over one card's key head of a tensor-parallel group's heads (ADR-0049 S24-7): six heads of two hundred and fifty-six elements over one key head, a cache row of two hundred and fifty-six, on half-precision matrix instructions. The twenty-four-head program's body emitted at this geometry, so every head answers what it answers: one wave owns sixteen query tokens of one head and walks the key history in sixteen-key tiles.",
        )
    } else if HEAD_DIM == 128 && GROUP == 1 {
        Source::new(
            "attention_flash_mha128_gfx1201_v1.s",
            "Project-owned gfx1201 causal prompt attention at the routed engine's geometry (OLMoE, ADR-0066): sixteen heads of one hundred and twenty-eight elements over sixteen key heads, one query head to a key head, a query and a cache row of two thousand and forty-eight, on half-precision matrix instructions. The sixteen-head program's body, block-tabled cache and arguments, emitted at this geometry: one wave owns sixteen query tokens of one head and walks the key history in sixteen-key tiles.",
        )
    } else if HEAD_DIM == 128 && HEADS == 32 {
        Source::new(
            "attention_flash_h128x32_gfx1201_v1.s",
            "Project-owned gfx1201 causal grouped-query prompt attention at Qwen3-Reranker 4B's geometry: thirty-two heads of one hundred and twenty-eight elements over eight key heads, four query heads to a key head, on half-precision matrix instructions. The sixteen-head program's body, block-tabled cache and arguments, emitted at this geometry: one wave owns sixteen query tokens of one head and walks the key history in sixteen-key tiles.",
        )
    } else if HEAD_DIM == 128 {
        Source::new(
            "attention_flash_h128_gfx1201_v1.s",
            "Project-owned gfx1201 causal grouped-query prompt attention at dense qwen3's geometry: sixteen heads of one hundred and twenty-eight elements over eight key heads, on half-precision matrix instructions. The block-tabled cache and the arguments are the two-hundred-and-fifty-six-element program's, and so is the program body: one wave owns sixteen query tokens of one head and walks the key history in sixteen-key tiles.",
        )
    } else if narrow {
        Source::new(
            "attention_flash_wide_int4k_fp8v_gfx1201_v1.s",
            "Project-owned gfx1201 causal grouped-query prompt attention over a head of two hundred and fifty-six elements, a four-bit integer key cache and an eight-bit float value cache. A key tile arrives as nibbles under a block scale and is widened into the operand in registers, with the depth permuted so a lane's hundred and twenty-eight elements are contiguous; the value tile enters v_wmma_f32_16x16x16_fp8_fp8 in the format it is stored in, which narrows the softmax weights with it, and the output store undoes the dimension interleaving that leaves.",
        )
    } else {
        Source::new(
            "attention_flash_wide_gfx1201_v1.s",
            "Project-owned gfx1201 causal grouped-query prompt attention over a head of two hundred and fifty-six elements on half-precision matrix instructions. One wave owns sixteen query tokens of one head and walks the key history in sixteen-key tiles; the first product is oriented to produce the transposed score, so its accumulator is already the second product's operand. The key and the value are staged eight dimension tiles at a time through one scratch area, because at this head width they do not fit in registers whole.",
        )
    };
    if seats {
        out.comment(
            "the seat's record: s[0:1] from here names it, as a dispatch of the seat alone",
        );
        out.line("s_load_dwordx2 s[12:13], s[0:1], 0x0");
        if spread > 1 {
            out.comment("s[70:71] the spread region, the dispatch's second argument");
            out.line("s_load_dwordx2 s[70:71], s[0:1], 0x8");
        }
        if slices {
            out.comment("s90 the card's slice, s91 its group's slices as a power of two, s103 the wave's rows (the dispatch's");
            out.comment("words past the slot's shift; s103 since a fold of every unit a workgroup takes s90 to s93 for its own)");
            out.line(&format!(
                "s_load_dwordx2 s[90:91], s[0:1], 0x{GEMMA4_GRID_ARGUMENT:x}"
            ));
            out.line(&format!(
                "s_load_dword s103, s[0:1], 0x{:x}",
                GEMMA4_GRID_ARGUMENT + 8
            ));
        }
        if seat_tiles > 1 {
            out.comment("s15 the slot's shift, the dispatch's third argument: the workgroups of a seat's slot, as");
            out.comment("a shift, of the tiles of the wave's widest seat (`gemma4_slot_shift`); a tile past a seat's");
            out.comment("tokens ends at once, so a slot is only as wide as the wave's rows need");
            out.line(&format!(
                "s_load_dword s15, s[0:1], 0x{GEMMA4_SLOT_SHIFT_ARGUMENT:x}"
            ));
        }
        out.line("s_waitcnt lgkmcnt(0)");
        if seat_tiles > 1 {
            out.line("s_lshr_b32 s14, ttmp9, s15");
        } else {
            out.line(&format!(
                "s_lshr_b32 s14, ttmp9, {}",
                seat_shift_of(geometry, shared)
            ));
        }
        out.line(&format!(
            "s_lshl_b32 s14, s14, {}",
            SEAT_RECORD_BYTES.trailing_zeros()
        ));
        out.line("s_add_u32 s0, s12, s14");
        out.line("s_addc_u32 s1, s13, 0");
    }
    // s[4:5] out, s[6:7] query, s[8:9] key cache, s[10:11] value cache, s14 the position the chunk
    // starts at, s18 the first element of this layer's cache, s16 tokens in the chunk
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s14, s[0:1], 0x30");
    out.line("s_load_dword s18, s[0:1], 0x34");
    out.line("s_load_dword s16, s[0:1], 0x38");
    // **The row of the block table this dispatch's seat owns**, at an offset nothing else uses.
    // Every cache address below is an entry of this row shifted to the block it names; the seat
    // itself never reaches this kernel, which is what lets the table be a pool rather than the
    // identity (`TF-P02-068` step two, the shape `attention_decode_fused` already has).
    out.line("s_load_dwordx2 s[40:41], s[0:1], 0x20");
    if indexed {
        out.comment(
            "the chunk's mask, a row a token, and a row's words (a null mask selects every block)",
        );
        out.line("s_load_dwordx2 s[56:57], s[0:1], 0x40");
        out.line("s_load_dword s58, s[0:1], 0x48");
        out.comment("nonzero: every tile walked, none skipped (the card test's comparison)");
        out.line("s_load_dword s62, s[0:1], 0x4c");
        out.comment("the chunk's real rows (the count word's high half; zero: every row is real)");
        out.line("s_load_dword s63, s[0:1], 0x3c");
    }
    if grid && !seats {
        out.comment("the card's slice and the slices of its key-head group");
        out.line("s_load_dwordx2 s[60:61], s[0:1], 0x40");
    }
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_and_b32 v2, 15, v1");
    out.line("v_lshrrev_b32 v3, 4, v1");
    out.comment(
        "The head count is not a power of two here, so the tile of queries and the head come",
    );
    out.comment("out of a division rather than a shift and a mask.");
    if seats && seat_tiles > 1 {
        out.comment("the workgroup within its seat's slot");
        out.line("s_bfm_b32 s19, s15, 0");
        out.line("s_and_b32 s19, ttmp9, s19");
    } else if seats {
        out.comment("the workgroup within its seat");
        out.line(&format!(
            "s_and_b32 s19, ttmp9, {}",
            (1u32 << seat_shift_of(geometry, shared)) - 1
        ));
    } else {
        out.line("s_mov_b32 s19, ttmp9");
    }
    if grouped {
        out.comment("a workgroup is a key head's query heads over one tile: wave w the head");
        out.comment("key head * group + w");
        out.line("v_lshrrev_b32 v5, 5, v0");
        out.line("v_readfirstlane_b32 s48, v5");
        out.divide("s19", &format!("{}", HEADS / GROUP), 5, 6, 4);
        out.line("v_readfirstlane_b32 s30, v5");
        out.line("v_readfirstlane_b32 s31, v6");
        out.line(&format!("s_mul_i32 s20, s31, {GROUP}"));
        out.line("s_add_u32 s20, s20, s48");
        out.line(&format!("s_lshl_b32 s21, s30, {tile_shift}"));
    } else if shared {
        let units = walk.map_or(1, Walk::all_units);
        let key_heads = HEADS / GROUP;
        out.comment("**The seat's tiles run together**: s30 the tile, the lowest of the workgroup's bits, among the");
        out.comment("seat's tiles rounded up to a power of two (s47 its bits), then s69 the unit of the walk and s31 the");
        out.comment("key head; the tiles of one key head's unit read the same keys and values at once, through the cache");
        out.line("s_add_u32 s17, s16, 15");
        out.line("s_lshr_b32 s17, s17, 4");
        out.line("s_mov_b32 s47, 0");
        let mut bound = 1;
        while bound < seat_tiles {
            out.line(&format!("s_cmp_gt_u32 s17, {bound}"));
            out.line("s_addc_u32 s47, s47, 0");
            bound *= 2;
        }
        out.line(&format!("s_and_b32 s69, s19, {}", units - 1));
        out.line(&format!("s_lshr_b32 s19, s19, {}", units.ilog2()));
        out.line("s_bfm_b32 s17, s47, 0");
        out.line("s_and_b32 s30, s19, s17");
        out.line("s_lshr_b32 s19, s19, s47");
        out.comment("a workgroup past the seat's key heads and units holds no tile");
        out.line(&format!("s_cmp_lt_u32 s19, {}", key_heads));
        out.line("s_cselect_b32 s30, s30, 0x1000");
        out.line(&format!("s_and_b32 s31, s19, {}", key_heads - 1));
        out.line("v_lshrrev_b32 v5, 6, v0");
        out.line("v_readfirstlane_b32 s20, v5");
        out.line(&format!("s_mul_i32 s19, s31, {GROUP}"));
        out.line("s_add_u32 s20, s20, s19");
    } else if unit_scale {
        if spread > 1 {
            out.comment("s68 the workgroup of the head's spread walk, then the tile and the head");
            out.line(&format!("s_and_b32 s68, s19, {}", spread - 1));
            out.line(&format!("s_lshr_b32 s19, s19, {}", spread.ilog2()));
        }
        if head_rows {
            out.comment(
                "s30 the tile, s20 the first query head of the key head the tile's rows read",
            );
            let key_heads = HEADS / GROUP;
            out.line(&format!("s_lshr_b32 s30, s19, {}", key_heads.ilog2()));
            out.line(&format!("s_and_b32 s20, {}, s19", key_heads - 1));
            out.line(&format!("s_lshl_b32 s20, s20, {}", GROUP.ilog2()));
        } else {
            out.line(&format!("s_lshr_b32 s30, s19, {}", HEADS.ilog2()));
            out.line(&format!("s_and_b32 s20, {}, s19", HEADS - 1));
        }
    } else {
        if geometry.key_splits > 1 {
            out.comment("the split of the head's key walk this workgroup takes, then its head");
            out.line(&format!("s_and_b32 s58, s19, {}", geometry.key_splits - 1));
            out.line(&format!(
                "s_lshr_b32 s19, s19, {}",
                geometry.key_splits.ilog2()
            ));
        }
        if indexed_head_rows {
            out.comment("s30 the wave's pair of tokens, s20 the first query head of the key head its rows read");
            let key_heads = HEADS / GROUP;
            out.line(&format!("s_lshr_b32 s30, s19, {}", key_heads.ilog2()));
            out.line(&format!("s_and_b32 s20, {}, s19", key_heads - 1));
            out.line(&format!("s_lshl_b32 s20, s20, {}", GROUP.ilog2()));
        } else {
            out.divide("s19", &format!("{HEADS}"), 5, 6, 4);
            out.line("v_readfirstlane_b32 s30, v5");
            out.line("v_readfirstlane_b32 s20, v6");
        }
    }
    if !grouped {
        out.line(&format!("s_lshl_b32 s21, s30, {row_shift}"));
        if seat_tiles > 1 {
            out.comment("a tile of the seat's slot past its tokens has no row to answer");
            out.line("s_cmp_lt_u32 s21, s16");
            out.line("s_cbranch_scc1 .Lseat_tile");
            out.line("s_endpgm");
            out.label(".Lseat_tile");
        }
        if let Some(walk) = walk
            && (shared || spread_units || walk.deep.is_some())
        {
            out.comment("**a unit with no range of its tile ends at once**: its key tiles start past every row's last key, so");
            out.comment("it would publish an empty sum that the fold leaves out of every row; the fold counts only the units");
            out.comment("that hold a range (s58 the tile's walk end in tiles, as below; s59 the unit's first tile); a per-head");
            out.comment("workgroup of the first two always runs, one past them (the deep walk's) is its first unit's");
            out.line("s_add_u32 s58, s14, s21");
            out.line(&format!(
                "s_add_u32 s58, s58, {}",
                (1usize << row_shift) - 1
            ));
            out.line("s_add_u32 s59, s14, s16");
            out.line("s_sub_u32 s59, s59, 1");
            out.line("s_min_u32 s58, s58, s59");
            out.line(&format!("s_lshr_b32 s58, s58, {tile_shift}"));
            out.line("s_add_u32 s58, s58, 1");
            if slices {
                out.comment(
                    "a slice's walk end in its own tiles, as the walk and the fold count them",
                );
                out.line("s_wait_kmcnt 0x0");
                slice_tiles(&mut out, "s58");
            }
            // (a spread program's unit is its workgroup of the walk, s69 not yet made of it; a head-rows workgroup's
            // first unit is its pairs past the workgroups before it)
            let unit = if shared {
                "s69"
            } else if spread_units {
                if slices {
                    out.comment("**a slice's first unit always runs**: a row whose last tile lies before this slice's first");
                    out.comment("(T <= c) has no range here, and its record is still the slice's to write, the empty one");
                    out.comment("(the walk's start and no total) the merge leaves out; the fold counts that unit (below)");
                    out.line("s_cmp_eq_u32 s68, 0");
                    out.line("s_cbranch_scc1 .Lunit_holds");
                }
                "s68"
            } else {
                out.line(&format!("s_mul_i32 s89, s68, {}", walk.pairs));
                out.line(&format!("s_cmp_lt_u32 s68, {}", walk.groups));
                out.line("s_cbranch_scc1 .Lunit_holds");
                "s89"
            };
            unit_first_tile(&mut out, walk, unit, "s59");
            out.line("s_cmp_lt_u32 s59, s58");
            out.line("s_cbranch_scc1 .Lunit_holds");
            out.line("s_endpgm");
            out.label(".Lunit_holds");
        }
        out.comment("the key head these query heads share");
        if unit_scale || indexed_head_rows {
            out.line(&format!("s_lshr_b32 s31, s20, {}", GROUP.ilog2()));
        } else {
            out.divide("s20", &format!("{GROUP}"), 5, 6, 4);
            out.line("v_readfirstlane_b32 s31, v5");
        }
    }
    out.line(&format!("s_mul_i32 s22, s31, {HEAD_DIM}"));
    out.line("s_add_u32 s22, s18, s22");
    if narrow {
        out.comment(
            "**Two pools, two units.** The value row is a byte an element, so the element base is",
        );
        out.comment(
            "already the byte base; the key row is counted in bytes because four bits an element is",
        );
        out.comment(
            "not a shift of an element index, so the layer's first position is recovered from the",
        );
        out.comment("element base and multiplied by the packed row instead.");
        out.line(&format!("s_lshr_b32 s34, s18, {}", KV_STRIDE.ilog2()));
        out.line(&format!("s_mul_i32 s35, s34, {INT4_ROW_BYTES}"));
        out.line(&format!("s_mul_i32 s36, s31, {}", HEAD_DIM / 2));
        out.line("s_add_u32 s37, s35, s36");
        out.line(&format!(
            "s_mul_i32 s36, s31, {}",
            HEAD_DIM / INT4_BLOCK_ELEMENTS * 2
        ));
        out.line(&format!("s_add_u32 s36, s36, {INT4_SCALE_PLANE}"));
        out.line("s_add_u32 s38, s35, s36");
    }
    out.line(&format!("s_mul_i32 s23, s20, {HEAD_DIM}"));
    if split_head {
        out.line("v_lshrrev_b32 v5, 5, v0");
        out.line("v_readfirstlane_b32 s47, v5");
        out.line("s_nop 1");
        if walk.is_some() {
            out.comment("s48 the pair of waves, s45 and s47 the wave's half of the head");
            out.line("s_lshr_b32 s48, s47, 1");
            out.line("s_and_b32 s47, s47, 1");
            out.line("s_mov_b32 s45, s47");
        }
        out.line("s_lshl_b32 s47, s47, 8");
        if !shared {
            out.line("s_add_u32 s22, s22, s47");
        }
        out.line("s_add_u32 s23, s23, s47");
    }
    if units_of_one {
        out.comment("s48 the wave, the walk's unit; s45 zero, the fold's one half");
        out.line("v_lshrrev_b32 v5, 5, v0");
        out.line("v_readfirstlane_b32 s48, v5");
        out.line("s_mov_b32 s45, 0");
    }
    // the walk's unit over every workgroup of the spread
    let unit = if spread > 1 { "s69" } else { "s48" };
    if let Some(walk) = walk
        && spread > 1
        && !shared
    {
        out.comment(
            "s69 the unit of the whole walk: the workgroup's units after the workgroups before it",
        );
        out.line(&format!("s_mul_i32 s69, s68, {}", walk.pairs));
        out.line("s_add_u32 s69, s69, s48");
    }
    out.comment("this lane's query, absolute, and the first key its row of the score tile holds");
    out.line(&format!("v_lshlrev_b32 v{keyidx}, 3, v3"));
    row_token(&mut out, qidx, head_rows.then_some(GROUP));
    out.line(&format!("v_add_u32 v{qidx}, s14, v{qidx}"));
    out.line(&format!("v_mov_b32 v{negbig}, 0xf149f2ca"));
    out.comment("the identity lane pattern, so the exchange swaps the two halves of the wave");
    out.comment("rather than broadcasting one lane of them");
    out.line("s_mov_b32 s28, 0x76543210");
    out.line("s_mov_b32 s29, 0xfedcba98");
    out.comment(
        "A tile can run past the last token of the chunk. Its rows are held to the last token",
    );
    out.comment(
        "there is, so nothing they read leaves the buffer, and their answers are not stored.",
    );
    out.line("s_sub_u32 s17, s16, 1");
    row_token(&mut out, tmp, head_rows.then_some(GROUP));
    out.line(&format!("v_min_u32 v{}, s17, v{tmp}", tmp + 1));
    if indexed {
        out.comment("v4 this lane's row of the mask (its token's, held to the last), v5 the walked tile's word of it:");
        out.comment("every block selected under a null mask");
        // **A padding row reads its run's last real row's mask** (2026-12-15): the indexer selects for a run's real
        // rows alone, so a padding row's own mask row is whatever an earlier pass left there; read as its own, an
        // unwritten row selected nothing, the head-rows wave of two padding tokens walked no tile, its rows answered
        // 0 / 0, and the next layer appended those NaN values past the run's real positions, where its real rows'
        // last key tile weighed them zero (NaN). Held to the last real row, a padding row sees what that row sees;
        // no real row's mask, walk or bits move.
        out.line("s_cmp_eq_u32 s63, 0");
        out.line("s_cselect_b32 s63, s16, s63");
        out.line("s_min_u32 s63, s63, s16");
        out.line("s_sub_u32 s63, s63, 1");
        out.line(&format!("v_min_u32 v5, s63, v{}", tmp + 1));
        out.line("v_mul_lo_u32 v4, s58, v5");
        out.line("v_lshlrev_b32 v4, 2, v4");
        out.line("v_mov_b32 v5, -1");
    }
    out.comment("query operand: loaded as single precision, converted once");
    out.line(&format!(
        "v_mul_u32_u24 v{qaddr}, {QUERY_STRIDE}, v{}",
        tmp + 1
    ));
    out.line(&format!("v_add_u32 v{qaddr}, s23, v{qaddr}"));
    row_head(&mut out, qaddr, tmp, head_rows.then_some(GROUP), HEAD_DIM);
    // **The depth may be permuted, as long as both operands are permuted alike.** The product sums
    // over the depth, so which slot of an operand carries which element is free — and the narrow
    // variant spends that freedom on making a lane's hundred and twenty-eight elements *contiguous*
    // in the cache, which turns sixteen strided loads a key tile into four. The query is laid out to
    // match, here, once.
    out.line(&format!(
        "v_lshlrev_b32 v{tmp}, {}, v3",
        if narrow { 7 } else { 3 }
    ));
    out.line(&format!("v_add_u32 v{qaddr}, v{tmp}, v{qaddr}"));
    out.line(&format!("v_lshlrev_b32 v{qaddr}, 2, v{qaddr}"));
    let query_stride = if narrow { 32 } else { 64 };
    let scratch = kv;
    if seat_tiles > 1 && !narrow {
        out.comment("**the query in one round trip**: the lane's whole query in single precision lands in the output's");
        out.comment("registers, idle until the walk, then each dimension tile is converted and packed as before");
        for dimension in 0..DIM_TILES {
            for half in 0..2 {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{qaddr}, s[6:7] offset:{}",
                    o + 8 * dimension + 4 * half,
                    o + 8 * dimension + 4 * half + 3,
                    query_stride * dimension + 16 * half
                ));
            }
        }
        out.line("s_waitcnt vmcnt(0)");
        if products {
            out.comment("**the query narrowed once, as two terms**: times log2(e) over the key codes' scale, so a score is a");
            out.comment("base-two exponent; clamped to E4M3's range (the conversion answers NaN past it); its E4M3 codes and");
            out.comment("the codes of what they leave, two registers of each a dimension tile, element order kept. Gemma's");
            out.comment("scores are unscaled, so one term's three bits of mantissa move a score by units the exponential");
            out.comment("amplifies; the second term takes the query's error to about eight bits, the keys being exact codes");
            out.line(&format!(
                "s_mov_b32 s101, {:#010x}",
                PRODUCTS_E4M3_MAX.to_bits()
            ));
            out.line(&format!(
                "s_mov_b32 s102, {:#010x}",
                (-PRODUCTS_E4M3_MAX).to_bits()
            ));
            let fold = format!(
                "{:#010x}",
                (std::f32::consts::LOG2_E * PRODUCTS_QUERY_LIFT
                    / super::gemma4::GEMMA4_FP8_KEY_SCALE)
                    .to_bits()
            );
            for dimension in 0..DIM_TILES {
                let first = o + 8 * dimension;
                for index in 0..8 {
                    out.line(&format!("v_mul_f32 v{0}, {fold}, v{0}", first + index));
                    out.line(&format!(
                        "v_med3_num_f32 v{0}, v{0}, s102, s101",
                        first + index
                    ));
                }
                for word in 0..2 {
                    let destination = qf + 2 * dimension + word;
                    out.line(&format!(
                        "v_cvt_pk_fp8_f32 v{destination}, v{}, v{}",
                        first + 4 * word,
                        first + 4 * word + 1
                    ));
                    out.line(&format!(
                        "v_cvt_pk_fp8_f32 v{destination}, v{}, v{} op_sel:[0,0,1]",
                        first + 4 * word + 2,
                        first + 4 * word + 3
                    ));
                    // the codes' values back (exact), and the residual each leaves, in the scores' registers
                    out.line(&format!(
                        "v_cvt_pk_f32_fp8 v[{s}:{}], v{destination}",
                        s + 1
                    ));
                    out.line(&format!(
                        "v_cvt_pk_f32_fp8 v[{}:{}], v{destination} op_sel:[1,0]",
                        s + 2,
                        s + 3
                    ));
                    for index in 0..4 {
                        out.line(&format!(
                            "v_sub_f32 v{0}, v{1}, v{0}",
                            s + index,
                            first + 4 * word + index
                        ));
                    }
                    let residual = qf + 2 * DIM_TILES + 2 * dimension + word;
                    out.line(&format!("v_cvt_pk_fp8_f32 v{residual}, v{s}, v{}", s + 1));
                    out.line(&format!(
                        "v_cvt_pk_fp8_f32 v{residual}, v{}, v{} op_sel:[0,0,1]",
                        s + 2,
                        s + 3
                    ));
                }
            }
        }
        for dimension in 0..if products { 0 } else { DIM_TILES } {
            for index in 0..8 {
                out.line(&format!(
                    "v_cvt_f16_f32 v{0}, v{0}",
                    o + 8 * dimension + index
                ));
            }
            for index in 0..4 {
                out.line(&format!(
                    "v_pack_b32_f16 v{}, v{}, v{}",
                    qf + 4 * dimension + index,
                    o + 8 * dimension + 2 * index,
                    o + 8 * dimension + 2 * index + 1
                ));
            }
        }
    }
    for pair in 0..if seat_tiles > 1 && !narrow {
        0
    } else {
        DIM_TILES / 2
    } {
        for half in 0..2 {
            let dimension = 2 * pair + half;
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{qaddr}, s[6:7] offset:{}",
                scratch + 8 * half,
                scratch + 8 * half + 3,
                query_stride * dimension
            ));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{qaddr}, s[6:7] offset:{}",
                scratch + 8 * half + 4,
                scratch + 8 * half + 7,
                query_stride * dimension + 16
            ));
        }
        out.line("s_waitcnt vmcnt(0)");
        for half in 0..2 {
            let dimension = 2 * pair + half;
            for index in 0..8 {
                out.line(&format!(
                    "v_cvt_f16_f32 v{0}, v{0}",
                    scratch + 8 * half + index
                ));
            }
            for index in 0..4 {
                let (low, high) = if narrow {
                    (index, index + 4)
                } else {
                    (2 * index, 2 * index + 1)
                };
                out.line(&format!(
                    "v_pack_b32_f16 v{}, v{}, v{}",
                    qf + 4 * dimension + index,
                    scratch + 8 * half + low,
                    scratch + 8 * half + high
                ));
            }
        }
    }
    out.comment(
        "key operand address: key is the lane modulo sixteen, eight dimensions of one position",
    );
    if narrow {
        // The lane's part only; where the tile lies comes from the block table, once a tile.
        out.line(&format!("v_mul_u32_u24 v{kbase}, {INT4_ROW_BYTES}, v2"));
        out.line(&format!("v_add_u32 v{kbase}, s37, v{kbase}"));
        out.line(&format!("v_lshlrev_b32 v{tmp}, 6, v3"));
        out.line(&format!("v_add_u32 v{kbase}, v{tmp}, v{kbase}"));
        out.comment(
            "and the four block scales this lane's hundred and twenty-eight elements stand under",
        );
        out.line(&format!("v_mul_u32_u24 v{sbase}, {INT4_ROW_BYTES}, v2"));
        out.line(&format!("v_add_u32 v{sbase}, s38, v{sbase}"));
        out.line(&format!("v_lshlrev_b32 v{tmp}, 3, v3"));
        out.line(&format!("v_add_u32 v{sbase}, v{tmp}, v{sbase}"));
        out.line(&format!("v_mov_b32 v{bias}, 0x64006400"));
        out.line(&format!("v_mov_b32 v{minus}, 0xe408e408"));
    } else {
        // **The lane's part of the address, and only that.** Which position of the tile this lane
        // reads, which head it shares and which eight dimensions it holds do not move from tile to
        // tile; where the tile *is* comes from the block table, once a tile, below. The version
        // before folded the two together and then added a stride, which is the second road to a
        // region that kept this engine on the identity table.
        out.line(&format!("v_mul_u32_u24 v{kbase}, {KV_ROW}, v2"));
        out.line(&format!("v_add_u32 v{kbase}, s22, v{kbase}"));
        out.line(&format!("v_lshlrev_b32 v{tmp}, 3, v3"));
        out.line(&format!("v_add_u32 v{kbase}, v{tmp}, v{kbase}"));
        if !codes {
            out.line(&format!("v_lshlrev_b32 v{kbase}, 1, v{kbase}"));
        }
    }
    out.comment("transposed value operand: donor lane D covers position 8*(D/16) + D mod 8");
    out.comment("and dimension 8*((D/8) mod 2)");
    out.line(&format!("v_lshrrev_b32 v{tmp}, 4, v1"));
    out.line(&format!("v_lshlrev_b32 v{tmp}, 3, v{tmp}"));
    out.line(&format!("v_and_b32 v{}, 7, v1", tmp + 1));
    out.line(&format!("v_add_u32 v{tmp}, v{}, v{tmp}", tmp + 1));
    out.line(&format!("v_mul_u32_u24 v{vbase}, {KV_ROW}, v{tmp}"));
    out.line(&format!("v_add_u32 v{vbase}, s22, v{vbase}"));
    out.line(&format!("v_lshrrev_b32 v{tmp}, 3, v1"));
    out.line(&format!("v_and_b32 v{tmp}, 1, v{tmp}"));
    out.line(&format!(
        "v_lshlrev_b32 v{tmp}, {}, v{tmp}",
        if narrow || codes { 4 } else { 3 }
    ));
    out.line(&format!("v_add_u32 v{vbase}, v{tmp}, v{vbase}"));
    if !narrow && !codes {
        out.line(&format!("v_lshlrev_b32 v{vbase}, 1, v{vbase}"));
    }
    if shared {
        out.comment("**the wave's two operands of every staged tile**: key and value operands 2w and 2w + 1 of the");
        out.comment(
            "key head's thirty-two, w = 2 · pair + half, 64 bytes a wave past the lane's part",
        );
        out.line("s_lshl_b32 s54, s48, 1");
        out.line("s_add_u32 s54, s54, s45");
        if codes {
            out.comment(
                "(the FP8 cache: 32 bytes a wave, its two operands' sixteen codes a key each)",
            );
        }
        out.line(&format!(
            "s_lshl_b32 s54, s54, {}",
            if codes { 5 } else { 6 }
        ));
        out.line(&format!("v_add_u32 v{kbase}, s54, v{kbase}"));
        out.line(&format!("v_add_u32 v{vbase}, s54, v{vbase}"));
        out.comment(
            "v{vaddr} where the wave stores them: operand 2w at 512 · 2w, the lane's sixteen bytes",
        );
        out.line(&format!("v_lshlrev_b32 v{vaddr}, 4, v1"));
        if products {
            out.comment("(the eight-bit tile: a wave's two operands of E4M3 codes at 512 · w, a lane's eight bytes of each");
            out.comment("side by side; a half reads its sixteen at 4,096 · half)");
        }
        out.line(&format!(
            "s_lshl_b32 s54, s54, {}",
            if codes && !products { 5 } else { 4 }
        ));
        out.line(&format!("v_add_u32 v{vaddr}, s54, v{vaddr}"));
        out.comment("v{kaddr} where it reads its half's sixteen: operand 16 · half + j at 512 · (16 · half + j)");
        out.line(&format!("v_lshlrev_b32 v{kaddr}, 4, v1"));
        out.line(&format!(
            "s_lshl_b32 s54, s45, {}",
            if products { 12 } else { 13 }
        ));
        out.line(&format!("v_add_u32 v{kaddr}, s54, v{kaddr}"));
        if products {
            out.comment("v{qaddr} the staged tile this wave reads (the first of the two), s100 the exchange's");
            out.line(&format!("v_mov_b32 v{qaddr}, v{kaddr}"));
            out.line("s_mov_b32 s100, 0");
        }
    }
    if narrow {
        out.comment(
            "**Eight binades of headroom for the weights**, one instruction a tile below. `e4m3`",
        );
        out.comment(
            "reaches down to two to the minus ninth, so a weight five and a half binades under the",
        );
        out.comment(
            "row's maximum would flush to zero five binades earlier than it needs to; subtracting",
        );
        out.comment(
            "eight natural logarithms of two from the maximum multiplies every weight by two",
        );
        out.comment("hundred and fifty-six, and the denominator carries the same shift.");
        out.line(&format!("v_mov_b32 v{shift}, 0x40b17218"));
    }
    out.line(&format!("v_mov_b32 v{maxv}, v{negbig}"));
    out.line(&format!("v_mov_b32 v{den}, 0"));
    for index in 0..8 * DIM_TILES {
        out.line(&format!("v_mov_b32 v{}, 0", o + index));
    }
    if CAUSAL {
        out.comment(
            "key tiles this wave must walk: every position up to the last query of its tile",
        );
        out.comment(
            "Counted from the tile's **last** query, not its first: a chunk that does not start on",
        );
        out.comment(
            "a tile boundary would otherwise stop one tile short of what its last row can see.",
        );
        out.line("s_add_u32 s24, s14, s21");
        out.line(&format!(
            "s_add_u32 s25, s24, {}",
            (1usize << row_shift) - 1
        ));
        if seat_tiles > 1 {
            out.comment(
                "a seat's last query is its last token's: its blocks are mapped that far and no",
            );
            out.comment("further, and the tiles past it are past every row of this tile");
            out.line("s_add_u32 s46, s14, s16");
            out.line("s_sub_u32 s46, s46, 1");
            out.line("s_min_u32 s25, s25, s46");
        }
        out.line(&format!("s_lshr_b32 s25, s25, {tile_shift}"));
        out.line("s_add_u32 s25, s25, 1");
        if slices {
            slice_tiles(&mut out, "s25");
        }
    } else {
        out.comment("bidirectional: every key tile of the chunk, from position zero to its last");
        out.line("s_add_u32 s46, s14, s16");
        out.line(&format!("s_add_u32 s25, s46, {}", TILE - 1));
        out.line(&format!("s_lshr_b32 s25, s25, {tile_shift}"));
    }
    if let Some(radius) = radius {
        out.line("s_add_u32 s24, s14, s21");
        if !CAUSAL {
            out.comment("the walk's end: the radius past the tile's last query, or the chunk's");
            out.line(&format!("s_add_u32 s25, s24, {}", radius + TILE));
            out.line("s_min_u32 s25, s25, s46");
            out.line(&format!("s_add_u32 s25, s25, {}", TILE - 1));
            out.line(&format!("s_lshr_b32 s25, s25, {tile_shift}"));
        } else {
            out.comment("causal: the walk ends where the causal bound above put it; the window");
            out.comment("only moves its start, the radius before the tile's first query");
        }
        out.line(&format!("s_sub_u32 s26, s24, {radius}"));
        out.line(&format!("s_cmp_lt_u32 s24, {radius}"));
        out.line("s_cselect_b32 s26, 0, s26");
        out.line(&format!("s_lshr_b32 s27, s26, {tile_shift}"));
        if slices {
            slice_tiles(&mut out, "s27");
        }
        if let Some(walk) = walk {
            let (pairs, range_tiles) = (walk.units(), walk.range_tiles);
            out.comment(
                "**The wave's ranges of the window**: range k of the absolute key grid is wave k mod",
            );
            out.comment(
                "waves'; this wave starts at its first range that reaches the window's first tile s27,",
            );
            out.comment(
                "r0 + ((wave - r0) mod waves), at that range's first tile or the window's, the later",
            );
            out.line(&format!("s_lshr_b32 s59, s27, {}", range_tiles.ilog2()));
            out.line(&format!("s_sub_u32 s58, {unit}, s59"));
            out.line(&format!("s_and_b32 s58, s58, {}", pairs - 1));
            out.line("s_add_u32 s58, s58, s59");
            out.line(&format!("s_lshl_b32 s58, s58, {}", range_tiles.ilog2()));
            out.line("s_max_u32 s27, s27, s58");
        }
        tile_position(&mut out, slices);
        if walk.is_some() {
            out.comment("a wave with no range of the window publishes an empty sum");
            out.line("s_cmp_ge_u32 s27, s25");
            out.line("s_cbranch_scc1 .Lwalk_done");
        }
    } else if grid && !slices {
        out.comment(
            "**The slice's walk**: s27 counts the slice's own tiles, which its table holds one after",
        );
        out.comment(
            "another, and s26 is the true position of tile s27, 16 * (c + s27 * s); the walk ends",
        );
        out.comment("at the first tile past the last query of this tile, counted in positions.");
        out.line("s_mov_b32 s27, 0");
        out.line(&format!("s_lshl_b32 s26, s60, {tile_shift}"));
        out.line(&format!("s_lshl_b32 s62, s61, {tile_shift}"));
        out.line(&format!("s_lshl_b32 s25, s25, {tile_shift}"));
    } else if let Some(walk) = walk
        && shared
    {
        out.comment("**the unit's ranges**: range k of the absolute key grid is unit k mod units' (past a deep walk's depth");
        out.comment("its units'); s27 the tile, s26 its position; a unit with no range of the seat's tile publishes an empty sum");
        unit_first_tile(&mut out, walk, unit, "s27");
        out.line(&format!("s_lshl_b32 s26, s27, {tile_shift}"));
        out.line("s_cmp_ge_u32 s27, s25");
        out.line("s_cbranch_scc1 .Lwalk_done");
        let pre = vbase + 1;
        assert!(
            far && pre + 15 <= 255,
            "the next tile's operands lie past the bases"
        );
        out.comment("the first tile staged before the walk; every later one is loaded behind the tile before it");
        if products {
            products_fetch(&mut out, "s26", pre, (kbase, vbase), block_shift);
            products_put_keys(&mut out, pre, vaddr);
            products_put_values(&mut out, "s26", pre, vaddr, tmp, keyidx, "first");
        } else {
            shared_fetch(&mut out, "s26", pre, kbase, vbase, block_shift, codes);
            shared_put_keys(&mut out, pre, vaddr, codes.then_some(tmp + 4));
            shared_put_values(&mut out, "s26", pre, vaddr, tmp, keyidx, "first", codes);
        }
        out.line("s_wait_dscnt 0x0");
        out.line("s_barrier_signal -1");
        out.line("s_barrier_wait -1");
        if products {
            out.comment("every later tile is staged into the other of the two");
            out.line(&format!(
                "v_xor_b32 v{vaddr}, {PRODUCTS_TILE_BYTES}, v{vaddr}"
            ));
        }
    } else if let Some(walk) = walk {
        let (pairs, range_tiles) = (walk.units(), walk.range_tiles);
        let cycle = pairs * range_tiles;
        out.comment(
            "**The pair's ranges**: range k of the absolute key grid is pair k mod pairs'; this",
        );
        out.comment(
            "pair starts at its first, s27 the tile and s26 its position. s56 is the iterations",
        );
        out.comment(
            "every pair of the workgroup steps through, its first pair's tile count, s57 the iteration.",
        );
        unit_first_tile(&mut out, walk, unit, "s27");
        tile_position(&mut out, slices);
        if let Some(deep) = walk.deep {
            out.comment("**the deep walk's count**: the first unit's tiles below the depth (none past the first units), then");
            out.comment("its tiles of the cycles of the deep walk's units past it");
            out.line(&format!("s_mul_i32 s72, s68, {}", walk.pairs * range_tiles));
            let depth = deep.from_ranges * range_tiles;
            let deep_cycle = deep.units * range_tiles;
            out.line(&format!("s_min_u32 s87, s25, {depth}"));
            out.line(&format!("s_lshr_b32 s56, s87, {}", cycle.ilog2()));
            out.line(&format!("s_lshl_b32 s56, s56, {}", range_tiles.ilog2()));
            out.line(&format!("s_and_b32 s57, s87, {}", cycle - 1));
            out.line("s_sub_i32 s57, s57, s72");
            out.line("s_max_i32 s57, s57, 0");
            out.line(&format!("s_min_u32 s57, s57, {range_tiles}"));
            out.line("s_add_u32 s56, s56, s57");
            out.line(&format!("s_cmp_ge_u32 s72, {cycle}"));
            out.line("s_cselect_b32 s56, 0, s56");
            out.line(&format!("s_sub_i32 s87, s25, {depth}"));
            out.line("s_max_i32 s87, s87, 0");
            out.line(&format!("s_lshr_b32 s88, s87, {}", deep_cycle.ilog2()));
            out.line(&format!("s_lshl_b32 s88, s88, {}", range_tiles.ilog2()));
            out.line(&format!("s_and_b32 s57, s87, {}", deep_cycle - 1));
            out.line("s_sub_i32 s57, s57, s72");
            out.line("s_max_i32 s57, s57, 0");
            out.line(&format!("s_min_u32 s57, s57, {range_tiles}"));
            out.line("s_add_u32 s56, s56, s88");
            out.line("s_add_u32 s56, s56, s57");
        } else {
            out.line(&format!("s_lshr_b32 s56, s25, {}", cycle.ilog2()));
            out.line(&format!("s_lshl_b32 s56, s56, {}", range_tiles.ilog2()));
            out.line(&format!("s_and_b32 s57, s25, {}", cycle - 1));
            if spread > 1 {
                out.comment(
                    "the tiles of the last cycle past the ranges of the workgroups before this one",
                );
                out.line(&format!("s_mul_i32 s72, s68, {}", walk.pairs * range_tiles));
                out.line("s_sub_i32 s57, s57, s72");
                out.line("s_max_i32 s57, s57, 0");
            }
            out.line(&format!("s_min_u32 s57, s57, {range_tiles}"));
            out.line("s_add_u32 s56, s56, s57");
        }
        out.line("s_mov_b32 s57, 0");
    } else {
        out.line("s_mov_b32 s26, 0");
        out.line("s_mov_b32 s27, 0");
    }
    if grouped {
        out.comment(
            "this lane's sixteen bytes of every staged operand, and the buffer a tile takes",
        );
        out.line(&format!("v_lshlrev_b32 v{qaddr}, 4, v1"));
        out.line("s_mov_b32 s50, 0");
        out.comment(
            "this wave's share of a tile: key and value operands w, w + group, w + 2 group, ... clamped to the last",
        );
        for (j, register) in STAGE_INDEX.iter().enumerate().skip(1).take(share - 1) {
            out.line(&format!("s_add_u32 {register}, s48, {}", j * GROUP));
        }
        // only an operand index that can pass the last dimension tile is clamped
        for (j, register) in STAGE_INDEX.iter().enumerate().skip(1).take(share - 1) {
            if j * GROUP + GROUP - 1 > DIM_TILES - 1 {
                out.line(&format!(
                    "s_min_u32 {register}, {register}, {}",
                    DIM_TILES - 1
                ));
            }
        }
    }
    if geometry.key_splits > 1 {
        let splits = geometry.key_splits;
        out.comment("this split's run of the key tiles: an even share, the last split's shorter");
        out.line("s_sub_u32 s56, s25, s27");
        out.line(&format!("s_add_u32 s56, s56, {}", splits - 1));
        out.line(&format!("s_lshr_b32 s56, s56, {}", splits.ilog2()));
        out.line("s_mul_i32 s57, s56, s58");
        out.line("s_add_u32 s27, s27, s57");
        out.line("s_add_u32 s59, s27, s56");
        out.line("s_min_u32 s25, s25, s59");
        out.line(&format!("s_lshl_b32 s26, s27, {tile_shift}"));
        out.comment("a split with no tile of its own publishes an empty sum");
        out.line("s_cmp_ge_u32 s27, s25");
        out.line("s_cbranch_scc1 .Lwalked");
    }
    if grid && !slices {
        out.comment("a slice that holds no tile this query tile reaches publishes an empty sum");
        out.line("s_cmp_ge_u32 s26, s25");
        out.line("s_cbranch_scc1 .Lwalked");
    }
    // **the block table read a tile ahead** (a deep walk's per-head programs, 2026-12-08): a tile's entry is in s99 when
    // its walk starts, and the next tile's entry is asked for at once, so its load runs behind the tile's
    let entry_ahead = !shared && !narrow && !grid && walk.is_some_and(|walk| walk.deep.is_some());
    if entry_ahead {
        out.comment("the first tile's block entry, a tile ahead of its walk (s99)");
        out.line("s_cmp_lt_u32 s27, s25");
        out.line("s_cbranch_scc0 .Lentry_first");
        out.line("s_lshl_b32 s42, s27, 2");
        out.line("s_load_dword s99, s[40:41], s42");
        out.label(".Lentry_first");
    }
    if indexed {
        out.comment("**The mask a word of tiles ahead**: v5 holds the word of the tile being walked (s59 its index, none");
        out.comment(
            "yet), v7 the next word in flight (s61 a row's last word, which the next is held to)",
        );
        out.line("s_mov_b32 s59, -1");
        out.line("s_sub_u32 s61, s58, 1");
        out.line("s_cmp_eq_u64 s[56:57], 0");
        out.line("s_cbranch_scc1 .Lmask_first");
        out.line("global_load_dword v7, v4, s[56:57]");
        out.label(".Lmask_first");
    }
    out.label(".Lkeytile");
    if indexed {
        // **A tile every row of the wave hides is the identity on its sums, so it is skipped.** A row's hidden score
        // is the finite `negbig` its maximum starts at, so a hidden tile leaves the row's maximum where it is and the
        // rescale factor `exp(0)` is exactly one. A row that has seen a key weighs each hidden one `exp(negbig - max)`,
        // exactly zero, and adds zero to its total and its sums. A row that has seen none weighs each hidden key one,
        // and the first key it sees multiplies everything it gathered by `exp(negbig - max)`, exactly zero: walked or
        // skipped, its sums are zero when its first key arrives. The waves of a workgroup are its key head's query
        // heads over the same sixteen tokens, so they read the same words and skip the same tiles together, past the
        // tile's barrier as one. A head-rows wave (Qwen4's sparse walk, one wave a workgroup) reads its two tokens' words,
        // each row its own token's, and skips a tile neither selects a block of: the tiles a row sees are walked in the
        // grouped walk's order, and every tile it skips there or here is the identity on its sums.
        out.comment(
            "the tile's four blocks in every row of the wave: a tile no row sees is skipped whole",
        );
        out.line("s_cmp_eq_u64 s[56:57], 0");
        out.line("s_cbranch_scc1 .Lmask_ready");
        out.line("s_lshr_b32 s44, s26, 7");
        out.line("s_cmp_eq_u32 s44, s59");
        out.line("s_cbranch_scc1 .Lmask_held");
        out.comment("a new word: the one in flight lands, and the next is asked for");
        out.line("s_waitcnt vmcnt(0)");
        out.line("v_mov_b32 v5, v7");
        // **A tile past a row's words selects nothing** (2026-12-11): the word in flight is held to the row's last, so
        // a tile of a word past it (a walk that reaches past the chunk's last block, from a row held to the chunk's last
        // token) read that last word's bits for blocks the row never attends and walked a block nothing wrote, whose
        // stale value a hidden key's zero weight turned into NaN
        out.comment("a word past the row's last selects nothing");
        out.line("s_cmp_le_u32 s44, s61");
        out.line("s_cbranch_scc1 .Lword_within");
        out.line("v_mov_b32 v5, 0");
        out.label(".Lword_within");
        out.line("s_mov_b32 s59, s44");
        out.line("s_add_u32 s60, s44, 1");
        out.line("s_min_u32 s60, s60, s61");
        out.line("s_lshl_b32 s60, s60, 2");
        out.line("v_add_u32 v6, s60, v4");
        out.line("global_load_dword v7, v6, s[56:57]");
        out.label(".Lmask_held");
        out.line("s_lshr_b32 s60, s26, 2");
        out.line("v_lshrrev_b32 v6, s60, v5");
        out.line("v_and_b32 v6, 15, v6");
        out.line("v_cmp_ne_u32_e32 vcc_lo, 0, v6");
        out.line("s_or_b32 s60, vcc_lo, s62");
        out.line("s_cbranch_scc0 .Lskipped");
        out.label(".Lmask_ready");
    }
    if walk.is_some() && !units_of_one && !shared {
        out.comment("a pair past its last range steps through the exchange's barriers alone");
        out.line("s_cmp_ge_u32 s27, s25");
        out.line("s_cbranch_scc1 .Lpad");
    }
    if let Some(walk) = walk
        && shared
    {
        out.comment("**the next tile in flight behind this one**: s82 its tile, past the other units' ranges at the end of");
        out.comment("one of this unit's, s83 its position; its operands load while this tile's products run");
        out.line("s_add_u32 s82, s27, 1");
        step_past_ranges(&mut out, walk, "s82");
        out.line(&format!("s_lshl_b32 s83, s82, {tile_shift}"));
        out.line("s_cmp_lt_u32 s82, s25");
        out.line("s_cbranch_scc0 .Lno_next");
        if products {
            products_fetch(&mut out, "s83", vbase + 1, (kbase, vbase), block_shift);
        } else {
            shared_fetch(&mut out, "s83", vbase + 1, kbase, vbase, block_shift, codes);
        }
        out.label(".Lno_next");
    }
    if narrow {
        out.comment(
            "**Where this tile is, from the block table**, in the three units this cache is",
        );
        out.comment(
            "counted in: the packed key row and its scale plane are bytes of a row that is",
        );
        out.comment(
            "not a power of two, so the block's offset is a multiply; a value is a byte an",
        );
        out.comment("element, so it is a shift. One entry places all three.");
        out.line(&format!("s_lshr_b32 s42, s26, {}", BLOCK_POSITIONS.ilog2()));
        out.line("s_lshl_b32 s42, s42, 2");
        out.line("s_load_dword s43, s[40:41], s42");
        out.line("s_waitcnt lgkmcnt(0)");
        out.line(&format!(
            "s_mul_i32 s44, s43, {}",
            BLOCK_POSITIONS as usize * INT4_ROW_BYTES
        ));
        out.line(&format!("v_add_u32 v{kaddr}, s44, v{kbase}"));
        out.line(&format!("v_add_u32 v{saddr}, s44, v{sbase}"));
        out.line(&format!(
            "s_lshl_b32 s45, s43, {}",
            BLOCK_POSITIONS.ilog2() + KV_STRIDE.ilog2()
        ));
        out.line(&format!("v_add_u32 v{vaddr}, s45, v{vbase}"));
    }
    if !narrow && !shared {
        out.comment(
            "**Where this tile is, from the block table.** A tile is sixteen positions and a block",
        );
        out.comment(
            "is sixteen positions, and the walk starts at zero, so a tile is exactly one block and",
        );
        out.comment("one entry places it; the lane's own part is added to it and nothing is");
        out.comment("advanced from tile to tile.");
        if grid {
            out.comment("a slice's table holds its own blocks one after another: entry s27");
            out.line("s_lshl_b32 s42, s27, 2");
        } else if !entry_ahead {
            out.line(&format!("s_lshr_b32 s42, s26, {}", BLOCK_POSITIONS.ilog2()));
            out.line("s_lshl_b32 s42, s42, 2");
        }
        if let Some(walk) = walk
            && entry_ahead
        {
            out.comment("this tile's entry, read a tile ahead; the next tile's asked for now (s98 that tile)");
            out.line("s_waitcnt lgkmcnt(0)");
            out.line("s_mov_b32 s43, s99");
            out.line("s_add_u32 s98, s27, 1");
            step_past_ranges(&mut out, walk, "s98");
            out.line("s_cmp_lt_u32 s98, s25");
            out.line("s_cbranch_scc0 .Lentry_next");
            out.line("s_lshl_b32 s42, s98, 2");
            out.line("s_load_dword s99, s[40:41], s42");
            out.label(".Lentry_next");
        } else {
            out.line("s_load_dword s43, s[40:41], s42");
            out.line("s_waitcnt lgkmcnt(0)");
        }
        let shift = block_shift;
        if far {
            out.comment("**the block's bytes in 64 bits**: block · 16 · the row's bytes passes 2^32 past the");
            out.comment("pool's first 2^32 bytes, so the tile's key and value bases are 64-bit sums of their");
            out.comment(
                "arenas' bases, s[36:37] and s[38:39], and the lane's part stays the 32-bit offset",
            );
            out.line(&format!("s_lshr_b32 s39, s43, {}", 32 - shift));
            out.line(&format!("s_lshl_b32 s38, s43, {shift}"));
            out.line("s_add_u32 s36, s8, s38");
            out.line("s_addc_u32 s37, s9, s39");
            out.line("s_add_u32 s38, s10, s38");
            out.line("s_addc_u32 s39, s11, s39");
            out.line(&format!("v_mov_b32 v{kaddr}, v{kbase}"));
            out.line(&format!("v_mov_b32 v{vaddr}, v{vbase}"));
        } else if indexed {
            out.comment("the key block is its sixteen rows and its block keys' rows; the value block its sixteen");
            out.line(&format!(
                "s_mul_i32 s45, s43, {}",
                (BLOCK_POSITIONS as usize * KV_ROW + super::qsa::BLOCK_KEY_ELEMENTS) * 2
            ));
            out.line(&format!("s_lshl_b32 s43, s43, {shift}"));
            out.line(&format!("v_add_u32 v{kaddr}, s45, v{kbase}"));
            out.line(&format!("v_add_u32 v{vaddr}, s43, v{vbase}"));
        } else {
            out.line(&format!("s_lshl_b32 s43, s43, {shift}"));
            out.line(&format!("v_add_u32 v{kaddr}, s43, v{kbase}"));
            out.line(&format!("v_add_u32 v{vaddr}, s43, v{vbase}"));
        }
    }
    if grouped {
        out.comment(
            "**The tile, staged once for the group**: this wave's three key and three value",
        );
        out.comment(
            "operands from memory, each into its slot of the tile's buffer, which every wave",
        );
        out.comment("then reads as it read the memory");
        for (j, index) in STAGE_INDEX.iter().take(share).enumerate() {
            out.line(&format!("s_lshl_b32 s54, {index}, 5"));
            out.line(&format!("v_add_u32 v{tmp}, s54, v{kaddr}"));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{tmp}, {keys}",
                kv + 4 * j,
                kv + 4 * j + 3
            ));
            out.line(&format!("v_add_u32 v{tmp}, s54, v{vaddr}"));
            out.line(&format!(
                "global_load_tr_b128 v[{}:{}], v{tmp}, {values}",
                kv + 4 * share + 4 * j,
                kv + 4 * share + 3 + 4 * j
            ));
        }
        out.line("s_waitcnt vmcnt(0)");
        for (j, index) in STAGE_INDEX.iter().take(share).enumerate() {
            out.line(&format!("s_lshl_b32 s54, {index}, {}", SLOT.ilog2()));
            out.line("s_add_u32 s54, s54, s50");
            out.line(&format!("v_add_u32 v{tmp}, s54, v{qaddr}"));
            out.line(&format!(
                "ds_store_b128 v{tmp}, v[{}:{}]",
                kv + 4 * j,
                kv + 4 * j + 3
            ));
            out.line(&format!(
                "ds_store_b128 v{tmp}, v[{}:{}] offset:{}",
                kv + 4 * share + 4 * j,
                kv + 4 * share + 3 + 4 * j,
                DIM_TILES * SLOT
            ));
        }
        out.line("s_wait_dscnt 0x0");
        out.line("s_barrier_signal -1");
        out.line("s_barrier_wait -1");
        out.comment("the tile's buffer, which the key and value reads below address");
        out.line(&format!("v_add_u32 v{kaddr}, s50, v{qaddr}"));
    }
    // (the eight-bit products' first products take a zero accumulator of their own: no register is cleared for them)
    if !products {
        for index in 0..8 {
            out.line(&format!("v_mov_b32 v{}, 0", s + index));
        }
    }
    let stages = DIM_TILES / stage;
    // For the 32-head Muse walk, stage the second key half above the live address registers.
    // Once the dot finishes, both value halves can reuse this bank without touching the weights.
    let early_values = seats
        && (radius == Some(MUSE_FULL_RADIUS)
            || geometry == MUSE_ATTENTION_PROGRAMS[0].shape.geometry())
        && HEAD_DIM == 128
        && HEADS == 32
        && !shared
        && !narrow
        && !codes
        && !grouped
        && !products
        && !grid;
    if early_values {
        assert_eq!((stage, stages, vbase), (4, 2, 143));
    }
    let key_slot = |group: usize, slot: usize| {
        (if early_values && group == 1 {
            vbase + 1
        } else {
            kv
        }) + 4 * slot
    };
    // the second accumulator of the eight-bit products: the query's registers past its codes
    // (the fetch registers between the keys' and the values' landing places, idle until the next tile's values are put)
    let second = vbase + 1 + 4;
    if products {
        out.comment("**the eight-bit score**: a lane's pair of key operands a load, four pairs in flight, the even");
        out.comment("dimension tiles into one accumulator and the odd into another, so no product waits for the one");
        out.comment("before it; their sum after. The first product into each adds the inline zero, the bits a cleared");
        out.comment("register gives, with no instruction to clear it");
        products_ring(&mut out, &|pair, slot| {
            let bank = kv + 4 * slot;
            (
                format!(
                    "ds_load_b128 v[{bank}:{}], v{qaddr} offset:{}",
                    bank + 3,
                    SHARED_KEYS_AT + 512 * pair
                ),
                [(s, 0usize, 0usize), (second, 1, 0), (s, 0, 1), (second, 1, 1)].map(
                    |(accumulator, odd, term)| {
                        let dimension = 2 * pair + odd;
                        let query = qf + 2 * DIM_TILES * term + 2 * dimension;
                        let into = if pair == 0 && term == 0 {
                            "0".to_string()
                        } else {
                            format!("v[{accumulator}:{}]", accumulator + 7)
                        };
                        format!(
                            "v_wmma_f32_16x16x16_fp8_fp8 v[{accumulator}:{}], v[{}:{}], v[{query}:{}], {into}",
                            accumulator + 7,
                            bank + 2 * odd,
                            bank + 2 * odd + 1,
                            query + 1,
                        )
                    },
                ),
            )
        });
        for index in 0..8 {
            out.line(&format!(
                "v_add_f32 v{0}, v{0}, v{1}",
                s + index,
                second + index
            ));
        }
    }
    if shared && !products {
        shared_ring(&mut out, DIM_TILES, stage, |dimension, slot| {
            (
                format!(
                    "ds_load_b128 v[{}:{}], v{kaddr} offset:{}",
                    kv + 4 * slot,
                    kv + 4 * slot + 3,
                    SHARED_KEYS_AT + SLOT * dimension
                ),
                format!(
                    "v_wmma_f32_16x16x16_f16 v[{s}:{}], v[{}:{}], v[{}:{}], v[{s}:{}]",
                    s + 7,
                    kv + 4 * slot,
                    kv + 4 * slot + 3,
                    qf + 4 * dimension,
                    qf + 4 * dimension + 3,
                    s + 7
                ),
            )
        });
    }
    for group in 0..if shared { 0 } else { stages } {
        if narrow {
            out.comment(
                "a stage's whole share of the key tile, in one load and a quarter of the bytes",
            );
            out.line(&format!(
                "global_load_dwordx4 v[{kv}:{}], v{kaddr}, s[8:9] offset:{}",
                kv + 3,
                stage * 4 * group
            ));
            out.line(&format!(
                "global_load_ushort v{spare}, v{saddr}, s[8:9] offset:{}",
                2 * group
            ));
            out.line("s_waitcnt vmcnt(0)");
            out.comment(
                "**The widening, in place.** The four dwords of nibbles sit at the bottom of the",
            );
            out.comment(
                "operand bank and are consumed from the top down, so the four halves a dword becomes",
            );
            out.comment(
                "never overwrite a dword that has not been read yet — and a stage is thirty-two",
            );
            out.comment(
                "elements a lane, which is exactly one block, so it stands under one scale.",
            );
            out.line(&format!(
                "v_perm_b32 v{block_scale}, v{spare}, v{spare}, 0x01000100"
            ));
            for slot in (0..stage).rev() {
                let raw = kv + slot;
                out.line(&format!("v_xor_b32 v{raw}, 0x88888888, v{raw}"));
                for index in (0..4).rev() {
                    let slot_register = kv + 4 * slot + index;
                    if index == 0 {
                        out.line(&format!(
                            "v_and_or_b32 v{slot_register}, v{raw}, 0x000f000f, v{bias}"
                        ));
                    } else {
                        out.line(&format!(
                            "v_lshrrev_b32 v{slot_register}, {}, v{raw}",
                            4 * index
                        ));
                        out.line(&format!(
                            "v_and_or_b32 v{slot_register}, v{slot_register}, 0x000f000f, v{bias}"
                        ));
                    }
                }
                for index in 0..4 {
                    let slot_register = kv + 4 * slot + index;
                    out.line(&format!(
                        "v_pk_add_f16 v{slot_register}, v{slot_register}, v{minus}"
                    ));
                    out.line(&format!(
                        "v_pk_mul_f16 v{slot_register}, v{slot_register}, v{block_scale}"
                    ));
                }
            }
        } else if grouped {
            for slot in 0..stage {
                let dimension = group * stage + slot;
                out.line(&format!(
                    "ds_load_b128 v[{}:{}], v{kaddr} offset:{}",
                    kv + 4 * slot,
                    kv + 4 * slot + 3,
                    SLOT * dimension
                ));
            }
            out.line("s_wait_dscnt 0x0");
        } else if shared {
            for slot in 0..stage {
                let dimension = group * stage + slot;
                out.line(&format!(
                    "ds_load_b128 v[{}:{}], v{kaddr} offset:{}",
                    kv + 4 * slot,
                    kv + 4 * slot + 3,
                    SHARED_KEYS_AT + SLOT * dimension
                ));
            }
            out.line("s_wait_dscnt 0x0");
        } else if codes {
            out.comment("a lane's eight codes of each dimension tile, into the top half of its operand's slot");
            for slot in 0..stage {
                let dimension = group * stage + slot;
                out.line(&format!(
                    "global_load_dwordx2 v[{}:{}], v{kaddr}, {keys} offset:{}",
                    kv + 4 * slot + 2,
                    kv + 4 * slot + 3,
                    16 * dimension
                ));
            }
            out.line("s_waitcnt vmcnt(0)");
            for slot in 0..stage {
                widen_key_operand(&mut out, kv + 4 * slot, tmp + 4);
            }
        } else if !early_values || group == 0 {
            for dimension in group * stage..if early_values {
                DIM_TILES
            } else {
                (group + 1) * stage
            } {
                let at = key_slot(dimension / stage, dimension % stage);
                out.line(&format!(
                    "global_load_dwordx4 v[{at}:{}], v{kaddr}, {keys} offset:{}",
                    at + 3,
                    32 * dimension
                ));
            }
            out.line("s_waitcnt vmcnt(0)");
        }
        for slot in 0..stage {
            let dimension = group * stage + slot;
            out.line(&format!(
                "v_wmma_f32_16x16x16_f16 v[{s}:{}], v[{}:{}], v[{}:{}], v[{s}:{}]",
                s + 7,
                key_slot(group, slot),
                key_slot(group, slot) + 3,
                qf + 4 * dimension,
                qf + 4 * dimension + 3,
                s + 7
            ));
        }
    }
    if early_values {
        out.comment("Overlap transposed value reads with softmax, above the conversion scratch.");
        for dimension in 0..DIM_TILES {
            let at = vbase + 1 + 4 * dimension;
            out.line(&format!(
                "global_load_tr_b128 v[{at}:{}], v{vaddr}, {values} offset:{}",
                at + 3,
                32 * dimension
            ));
        }
    }
    if products {
        out.comment("**one barrier a tile**: the partial scores into this tile's exchange (s100, two alternate), the");
        out.comment("next tile's keys into the other staged tile (every wave read it before the last tile's barrier),");
        out.comment("then the barrier; the next tile's values after it (every wave has then read the other tile's)");
        out.line(&format!("v_lshlrev_b32 v{tmp}, 5, v0"));
        out.line(&format!("v_add_u32 v{tmp}, s100, v{tmp}"));
        out.line(&format!("ds_store_b128 v{tmp}, v[{s}:{}]", s + 3));
        out.line(&format!(
            "ds_store_b128 v{tmp}, v[{}:{}] offset:16",
            s + 4,
            s + 7
        ));
        out.line("s_cmp_lt_u32 s82, s25");
        out.line("s_cbranch_scc0 .Lkeys_put");
        products_put_keys(&mut out, vbase + 1, vaddr);
        out.label(".Lkeys_put");
        out.line("s_wait_dscnt 0x0");
        out.line("s_barrier_signal -1");
        out.line("s_barrier_wait -1");
        out.line(&format!("v_xor_b32 v{tmp}, 1024, v{tmp}"));
        out.line(&format!("ds_load_b128 v[{kv}:{}], v{tmp}", kv + 3));
        out.line(&format!(
            "ds_load_b128 v[{}:{}], v{tmp} offset:16",
            kv + 4,
            kv + 7
        ));
        out.line("s_cmp_lt_u32 s82, s25");
        out.line("s_cbranch_scc0 .Lvalues_put");
        products_put_values(&mut out, "s83", vbase + 1, vaddr, tmp, keyidx, "next");
        out.label(".Lvalues_put");
        out.line("s_wait_dscnt 0x0");
        out.line(&format!(
            "v_xor_b32 v{vaddr}, {PRODUCTS_TILE_BYTES}, v{vaddr}"
        ));
        for index in 0..8 {
            out.line(&format!(
                "v_add_f32 v{0}, v{0}, v{1}",
                s + index,
                kv + index
            ));
        }
    } else if split_head {
        out.line(&format!("v_lshlrev_b32 v{tmp}, 5, v0"));
        out.line(&format!("ds_store_b128 v{tmp}, v[{s}:{}]", s + 3));
        out.line(&format!(
            "ds_store_b128 v{tmp}, v[{}:{}] offset:16",
            s + 4,
            s + 7
        ));
        out.line("s_waitcnt lgkmcnt(0)");
        out.line("s_barrier_signal -1");
        out.line("s_barrier_wait -1");
        out.line(&format!("v_xor_b32 v{tmp}, 1024, v{tmp}"));
        out.line(&format!("ds_load_b128 v[{kv}:{}], v{tmp}", kv + 3));
        out.line(&format!(
            "ds_load_b128 v[{}:{}], v{tmp} offset:16",
            kv + 4,
            kv + 7
        ));
        out.line("s_waitcnt lgkmcnt(0)");
        // (a shared walk's next exchange is behind its tile's closing barrier)
        if !shared {
            out.line("s_barrier_signal -1");
            out.line("s_barrier_wait -1");
        }
        for index in 0..8 {
            out.line(&format!(
                "v_add_f32 v{0}, v{0}, v{1}",
                s + index,
                kv + index
            ));
        }
    }
    // (the eight-bit products' query carries the scale and its lift, which this takes back exactly)
    let scale = if products {
        format!("{:#010x}", (1.0 / PRODUCTS_QUERY_LIFT).to_bits())
    } else {
        scale
    };
    if products {
        out.comment("**no class select**: Gemma 4's contract makes a visible `-inf` score NaN, and none reaches here.");
        out.comment("The query is clamped to E4M3's range before it narrows, so an infinite element is 448; E4M3 key");
        out.comment("codes hold no infinity, only NaN, which the score carries; a score is a finite sum of at most 512");
        out.comment("such products; and the causal selects below write their `-inf` after this point. The AMD backend's");
        out.comment("edge-score device test holds the walk's bits on infinite and NaN queries and masked rows");
    }
    // (the eight-bit products' scale is a power of two: it is taken back from the row's maximum alone, and from each
    // score by the fused multiply-add that subtracts the maximum, whose one rounding is the subtraction's, every
    // product by the scale being exact)
    if !products {
        for index in 0..8 {
            out.line(&format!("v_mul_f32 v{0}, {scale}, v{0}", s + index));
        }
    }
    if products {
        out.comment("**an interior tile takes no causal select**: its last key is at or before the workgroup's first");
        out.comment("query (s24), so every row sees every key of it, and the selects would leave every score as it is");
        out.line(&format!("s_add_u32 s47, s26, {}", TILE - 1));
        out.line("s_cmp_le_u32 s47, s24");
        out.line("s_cbranch_scc1 .Linterior");
    }
    if CAUSAL {
        out.comment(
            "causal bound without a branch: a key past this lane's query is pushed out of range",
        );
    } else {
        out.comment(
            "the chunk's bound without a branch: a key past the chunk's last is pushed out of range",
        );
    }
    out.line(&format!("v_add_u32 v{tmp}, s26, v{keyidx}"));
    // **A key no row may see weighs exactly zero from its own tile on.** Gemma 4's programs mask
    // a score to `-inf` by the select, so its weight is `exp(-inf - max) = 0` whatever the running
    // maximum holds, with the maximum starting at the finite `negbig`; a row's tile wholly past its
    // window (the first tile of a sliding walk, for a wave's later rows) then adds nothing rather
    // than a weight of one a later factor of zero takes back.
    let hidden = if seat_tiles > 1 {
        "0xff800000".to_string()
    } else {
        format!("v{negbig}")
    };
    // **Eight keys a guard**: every key's bound goes into a mask of its own (`s%0` to `s%7`), so one guard stands
    // between the eight compares and the eight selects.
    if seat_tiles > 1 && !products {
        // Gemma 4's contract (its CPU oracle's): a visible `-inf` score (an infinite key or query) is
        // NaN, never a weight of zero; the mask below replaces it where the key is not visible
        for index in 0..8 {
            out.line(&format!(
                "v_cmp_class_f32_e64 s%{index}, v{}, 0x4",
                s + index
            ));
        }
        for index in 0..8 {
            out.line(&format!(
                "v_cndmask_b32_e64 v{0}, v{0}, 0x7fc00000, s%{index}",
                s + index
            ));
        }
    }
    match radius {
        Some(radius) if CAUSAL && !indexed => {
            out.comment("a key at or before the query and at most the radius behind it: query - key, a wrapped");
            out.comment("difference lying past every radius");
            out.line(&format!("v_sub_u32 v{}, v{qidx}, v{tmp}", tmp + 1));
            for index in 0..8 {
                out.line(&format!("v_subrev_u32 v{}, {index}, v{}", tmp + 2, tmp + 1));
                out.line(&format!(
                    "v_cmp_ge_u32_e64 s%{index}, {radius}, v{}",
                    tmp + 2
                ));
            }
        }
        _ => {
            for index in 0..8 {
                out.line(&format!("v_add_u32 v{}, {index}, v{tmp}", tmp + 1));
                if CAUSAL {
                    out.line(&format!(
                        "v_cmp_le_u32_e64 s%{index}, v{}, v{qidx}",
                        tmp + 1
                    ));
                } else {
                    out.line(&format!("v_cmp_gt_u32_e64 s%{index}, s46, v{}", tmp + 1));
                }
                if indexed {
                    out.comment("and only where the row's mask selects the key's block of four");
                    out.line(&format!("v_lshrrev_b32 v6, 2, v{}", tmp + 1));
                    out.line("v_bfe_u32 v6, v5, v6, 1");
                    out.line("v_cmp_ne_u32_e32 vcc_lo, 0, v6");
                    out.line(&format!("s_and_b32 s%{index}, s%{index}, vcc_lo"));
                }
                if let Some(radius) = radius {
                    out.line(&format!("v_sub_u32 v{}, v{}, v{qidx}", tmp + 2, tmp + 1));
                    out.line(&format!("v_sub_u32 v{}, v{qidx}, v{}", tmp + 3, tmp + 1));
                    out.line(&format!("v_min_u32 v{0}, v{0}, v{1}", tmp + 2, tmp + 3));
                    out.line(&format!("v_cmp_ge_u32_e32 vcc_lo, {radius}, v{}", tmp + 2));
                    out.line(&format!("s_and_b32 s%{index}, s%{index}, vcc_lo"));
                }
            }
        }
    }
    for index in 0..8 {
        out.line(&format!(
            "v_cndmask_b32_e64 v{0}, {hidden}, v{0}, s%{index}",
            s + index
        ));
    }
    if products {
        out.label(".Linterior");
    }
    out.comment("row maximum: eight registers of this lane, then the other half of the wave");
    out.line(&format!("v_max3_f32 v{tmp}, v{s}, v{}, v{}", s + 1, s + 2));
    out.line(&format!(
        "v_max3_f32 v{tmp}, v{tmp}, v{}, v{}",
        s + 3,
        s + 4
    ));
    out.line(&format!(
        "v_max3_f32 v{tmp}, v{tmp}, v{}, v{}",
        s + 5,
        s + 6
    ));
    out.line(&format!("v_max_f32 v{tmp}, v{tmp}, v{}", s + 7));
    out.line(&format!("v_permlanex16_b32 v{}, v{tmp}, s28, s29", tmp + 1));
    out.line(&format!("v_max_f32 v{tmp}, v{tmp}, v{}", tmp + 1));
    if products {
        out.comment("**the scale taken back from the maximum**: a power of two, so the maximum of the scaled scores");
        out.line(&format!("v_mul_f32 v{tmp}, {scale}, v{tmp}"));
        out.comment("**the running maximum moves only past eight binades**, to the row's tile maximum, so a weight");
        out.comment("2^(s - m) lies in (0, 2^8]; a row that saw no key keeps the walk's start (a hidden score is -inf),");
        out.comment("and the first key a row sees moves it (its factor 2^(start - max) is zero)");
        out.line(&format!("v_sub_f32 v{}, v{tmp}, v{maxv}", tmp + 2));
        out.line(&format!(
            "v_cmp_lt_f32_e32 vcc_lo, {:#010x}, v{}",
            PRODUCTS_GROWTH.to_bits(),
            tmp + 2
        ));
        out.line(&format!(
            "v_cndmask_b32_e32 v{}, v{maxv}, v{tmp}, vcc_lo",
            tmp + 2
        ));
        out.line(&format!("v_sub_f32 v{}, v{maxv}, v{}", tmp + 3, tmp + 2));
        out.line(&format!("v_exp_f32 v{0}, v{0}", tmp + 3));
        out.line(&format!("v_mov_b32 v{maxv}, v{}", tmp + 2));
    } else {
        out.line(&format!("v_max_f32 v{}, v{maxv}, v{tmp}", tmp + 2));
        out.line(&format!("v_sub_f32 v{}, v{maxv}, v{}", tmp + 3, tmp + 2));
        out.line(&format!("v_mul_f32 v{0}, 0x3fb8aa3b, v{0}", tmp + 3));
        out.line(&format!("v_exp_f32 v{0}, v{0}", tmp + 3));
        out.line(&format!("v_mov_b32 v{maxv}, v{}", tmp + 2));
    }
    out.comment("every exponential in one run: it pairs with vector arithmetic but not with a");
    out.comment("matrix instruction");
    let subtracted = if narrow {
        out.line(&format!("v_sub_f32 v{shifted}, v{}, v{shift}", tmp + 2));
        shifted
    } else {
        tmp + 2
    };
    for index in 0..8 {
        if products {
            out.line(&format!(
                "v_fma_f32 v{0}, v{0}, {scale}, -v{1}",
                s + index,
                subtracted
            ));
        } else {
            out.line(&format!(
                "v_sub_f32 v{0}, v{0}, v{1}",
                s + index,
                subtracted
            ));
        }
    }
    // (the eight-bit products' scores are base-two exponents already)
    for index in 0..if products { 0 } else { 8 } {
        out.line(&format!("v_mul_f32 v{0}, 0x3fb8aa3b, v{0}", s + index));
    }
    for index in 0..8 {
        out.line(&format!("v_exp_f32 v{0}, v{0}", s + index));
    }
    if products {
        out.comment("**the row total sums the weights the value product reads**: each weight narrowed to E4M3 (keys");
        out.comment("8h.. of the lane's query, in order, the codes kept for the product) and widened back, exactly, so");
        out.comment("the total and the weighted sum see the same rounding of every weight");
        for pair in 0..2 {
            let codes = tmp + 1 + pair;
            out.line(&format!(
                "v_cvt_pk_fp8_f32 v{codes}, v{}, v{}",
                s + 4 * pair,
                s + 4 * pair + 1
            ));
            out.line(&format!(
                "v_cvt_pk_fp8_f32 v{codes}, v{}, v{} op_sel:[0,0,1]",
                s + 4 * pair + 2,
                s + 4 * pair + 3
            ));
            out.line(&format!(
                "v_cvt_pk_f32_fp8 v[{}:{}], v{codes}",
                s + 4 * pair,
                s + 4 * pair + 1
            ));
            out.line(&format!(
                "v_cvt_pk_f32_fp8 v[{}:{}], v{codes} op_sel:[1,0]",
                s + 4 * pair + 2,
                s + 4 * pair + 3
            ));
        }
    }
    out.line(&format!("v_add_f32 v{}, v{s}, v{}", tmp + 4, s + 1));
    for index in 2..8 {
        out.line(&format!("v_add_f32 v{0}, v{0}, v{1}", tmp + 4, s + index));
    }
    out.line(&format!(
        "v_permlanex16_b32 v{}, v{}, s28, s29",
        tmp + 5,
        tmp + 4
    ));
    out.line(&format!("v_add_f32 v{0}, v{0}, v{1}", tmp + 4, tmp + 5));
    out.line(&format!("v_mul_f32 v{den}, v{den}, v{}", tmp + 3));
    out.line(&format!("v_add_f32 v{den}, v{den}, v{}", tmp + 4));
    out.comment(
        "the weights become the second product's operand where they already sit; the scratch",
    );
    out.comment("the key staged through is free by now and holds the conversion");
    if products {
        out.comment("the weights' E4M3 codes, narrowed above, become the product's operand");
        for pair in 0..2 {
            out.line(&format!("v_mov_b32 v{}, v{}", s + pair, tmp + 1 + pair));
        }
    } else if narrow {
        out.comment(
            "**Eight bits on both sides, because the instruction takes no other pairing.** A weight",
        );
        out.comment(
            "is `exp(s - max)` and lies in `(0, 1]`, so it is shifted eight binades before it",
        );
        out.comment("narrows; the denominator is summed from the same shifted weights.");
        for pair in 0..2 {
            out.line(&format!(
                "v_cvt_pk_fp8_f32 v{}, v{}, v{}",
                s + pair,
                s + 4 * pair,
                s + 4 * pair + 1
            ));
            out.line(&format!(
                "v_cvt_pk_fp8_f32 v{}, v{}, v{} op_sel:[0,0,1]",
                s + pair,
                s + 4 * pair + 2,
                s + 4 * pair + 3
            ));
        }
    } else {
        for index in 0..8 {
            out.line(&format!("v_cvt_f16_f32 v{}, v{}", kv + index, s + index));
        }
        for index in 0..4 {
            out.line(&format!(
                "v_pack_b32_f16 v{}, v{}, v{}",
                s + index,
                kv + 2 * index,
                kv + 2 * index + 1
            ));
        }
    }
    if grouped || shared || indexed_head_rows {
        out.comment(
            "**The rescale only when a row's maximum moved**: a factor of one leaves every",
        );
        out.comment("output as it is, so a tile no row of which rose skips the multiplications");
        out.line(&format!("v_cmp_neq_f32_e32 vcc_lo, 1.0, v{}", tmp + 3));
        out.line("s_cbranch_vccz .Lunscaled");
    }
    for index in 0..8 * DIM_TILES {
        out.line(&format!("v_mul_f32 v{0}, v{0}, v{1}", o + index, tmp + 3));
    }
    if grouped || shared || indexed_head_rows {
        out.label(".Lunscaled");
    }
    // **A value past the seat's last token never meets a weight.** Its weight is zero, but a block
    // the pool hands on keeps an earlier request's rows, and zero times a stale NaN or infinity is
    // NaN in every row of the tile. The tile that reaches past the seat's length (its last, and only
    // that one: s47) clears those positions' halves by a mask, a select of bits: register r of a
    // lane holds positions 2r and 2r + 1 past the lane's first key (`keyidx`), its low half and its
    // high half. A key needs no such mask, since the select on its score replaces a NaN as well.
    let value_masks = tmp;
    if seat_tiles > 1 && !shared {
        out.line(&format!("s_add_u32 s47, s26, {}", TILE - 1));
        out.line("s_cmp_gt_u32 s47, s46");
        out.line("s_cselect_b32 s47, 1, 0");
        out.line("s_cbranch_scc0 .Lvalues_whole");
        out.line(&format!("v_add_u32 v{}, s26, v{keyidx}", tmp + 4));
        for register in 0..4 {
            for (half, bits) in [(0usize, "0xffff"), (1, "0xffff0000")] {
                let target = if half == 0 {
                    value_masks + register
                } else {
                    tmp + 5
                };
                out.line(&format!(
                    "v_add_u32 v{target}, {}, v{}",
                    2 * register + half,
                    tmp + 4
                ));
                out.line(&format!("v_cmp_ge_u32_e32 vcc_lo, s46, v{target}"));
                out.line(&format!("v_cndmask_b32_e64 v{target}, 0, {bits}, vcc_lo"));
            }
            out.line(&format!(
                "v_or_b32 v{0}, v{0}, v{1}",
                value_masks + register,
                tmp + 5
            ));
        }
        out.label(".Lvalues_whole");
    }
    if products {
        out.comment("**the eight-bit weighted sum**: a lane's pair of value operands a load, four pairs in flight");
        products_ring(&mut out, &|pair, slot| {
            let bank = kv + 4 * slot;
            (
                format!(
                    "ds_load_b128 v[{bank}:{}], v{qaddr} offset:{}",
                    bank + 3,
                    SHARED_VALUES_AT + 512 * pair
                ),
                [0usize, 1].map(|odd| {
                    let accumulator = o + 8 * (2 * pair + odd);
                    format!(
                        "v_wmma_f32_16x16x16_fp8_fp8 v[{accumulator}:{}], v[{}:{}], v[{s}:{}], v[{accumulator}:{}]",
                        accumulator + 7,
                        bank + 2 * odd,
                        bank + 2 * odd + 1,
                        s + 1,
                        accumulator + 7
                    )
                }),
            )
        });
    }
    if shared && !products {
        shared_ring(&mut out, DIM_TILES, stage, |dimension, slot| {
            (
                format!(
                    "ds_load_b128 v[{}:{}], v{kaddr} offset:{}",
                    kv + 4 * slot,
                    kv + 4 * slot + 3,
                    SHARED_VALUES_AT + SLOT * dimension
                ),
                format!(
                    "v_wmma_f32_16x16x16_f16 v[{0}:{1}], v[{2}:{3}], v[{s}:{4}], v[{0}:{1}]",
                    o + 8 * dimension,
                    o + 8 * dimension + 7,
                    kv + 4 * slot,
                    kv + 4 * slot + 3,
                    s + 3
                ),
            )
        });
    }
    for group in 0..if shared { 0 } else { stages } {
        if narrow {
            out.comment(
                "**One unit is two dimensions of one position**, so a load covers two dimension",
            );
            out.comment(
                "tiles and one `v_perm_b32` an output register separates the even bytes from the",
            );
            out.comment(
                "odd; the dimension axis then comes out interleaved for the store to undo.",
            );
            for half in 0..2 {
                let load = group * 2 + half;
                out.line(&format!(
                    "global_load_tr_b128 v[{}:{}], v{vaddr}, s[10:11] offset:{}",
                    kv + 4 * half,
                    kv + 4 * half + 3,
                    32 * load
                ));
            }
            out.line("s_waitcnt vmcnt(0)");
            for half in 0..2 {
                let raw = kv + 4 * half;
                let split = kv + 8 + 4 * half;
                for (parity, mask) in [(0usize, "0x06040200"), (1, "0x07050301")] {
                    for word in 0..2 {
                        out.line(&format!(
                            "v_perm_b32 v{}, v{}, v{}, {mask}",
                            split + 2 * parity + word,
                            raw + 2 * word + 1,
                            raw + 2 * word
                        ));
                    }
                }
            }
            for half in 0..2 {
                for parity in 0..2 {
                    let split = kv + 8 + 4 * half + 2 * parity;
                    let accumulator = o + 8 * (4 * group + 2 * half + parity);
                    out.line(&format!(
                        "v_wmma_f32_16x16x16_fp8_fp8 v[{accumulator}:{}], v[{split}:{}], v[{s}:{}], v[{accumulator}:{}]",
                        accumulator + 7,
                        split + 1,
                        s + 1,
                        accumulator + 7
                    ));
                }
            }
        } else {
            let kv = if early_values {
                vbase + 1 + 4 * group * stage
            } else {
                kv
            };
            if codes {
                out.comment("a run of 32 dimensions a transposed load, into the top half of its two operands' slots");
                for pair in 0..stage / 2 {
                    out.line(&format!(
                        "global_load_tr_b128 v[{}:{}], v{vaddr}, {values} offset:{}",
                        kv + 8 * pair + 4,
                        kv + 8 * pair + 7,
                        16 * (group * stage + 2 * pair)
                    ));
                }
                out.line("s_waitcnt vmcnt(0)");
                for pair in 0..stage / 2 {
                    widen_value_run(&mut out, kv + 8 * pair, tmp + 4);
                }
            }
            for slot in 0..if codes || early_values { 0 } else { stage } {
                let dimension = group * stage + slot;
                if grouped {
                    out.line(&format!(
                        "ds_load_b128 v[{}:{}], v{kaddr} offset:{}",
                        kv + 4 * slot,
                        kv + 4 * slot + 3,
                        SLOT * (DIM_TILES + dimension)
                    ));
                } else if shared {
                    out.line(&format!(
                        "ds_load_b128 v[{}:{}], v{kaddr} offset:{}",
                        kv + 4 * slot,
                        kv + 4 * slot + 3,
                        SHARED_VALUES_AT + SLOT * dimension
                    ));
                } else {
                    out.line(&format!(
                        "global_load_tr_b128 v[{}:{}], v{vaddr}, {values} offset:{}",
                        kv + 4 * slot,
                        kv + 4 * slot + 3,
                        32 * dimension
                    ));
                }
            }
            if grouped || shared {
                out.line("s_wait_dscnt 0x0");
            } else if !codes && (!early_values || group == 0) {
                out.line("s_waitcnt vmcnt(0)");
            }
            if seat_tiles > 1 && !shared {
                out.line("s_cmp_eq_u32 s47, 0");
                out.line(&format!("s_cbranch_scc1 .Lstage_whole{group}"));
                for slot in 0..stage {
                    for register in 0..4 {
                        out.line(&format!(
                            "v_and_b32 v{0}, v{1}, v{0}",
                            kv + 4 * slot + register,
                            value_masks + register
                        ));
                    }
                }
                out.label(&format!(".Lstage_whole{group}"));
            }
            for slot in 0..stage {
                let dimension = group * stage + slot;
                out.line(&format!(
                    "v_wmma_f32_16x16x16_f16 v[{0}:{1}], v[{2}:{3}], v[{s}:{4}], v[{0}:{1}]",
                    o + 8 * dimension,
                    o + 8 * dimension + 7,
                    kv + 4 * slot,
                    kv + 4 * slot + 3,
                    s + 3
                ));
            }
        }
    }
    if grouped {
        out.line(&format!("s_xor_b32 s50, s50, {}", 2 * DIM_TILES * SLOT));
    }
    if grid && !slices {
        out.line("s_add_u32 s26, s26, s62");
        out.line("s_add_u32 s27, s27, 1");
        out.line("s_cmp_lt_u32 s26, s25");
    } else if products {
        out.comment("the next tile: the other staged tile and exchange");
        out.line(&format!(
            "v_xor_b32 v{qaddr}, {PRODUCTS_TILE_BYTES}, v{qaddr}"
        ));
        out.line(&format!(
            "s_xor_b32 s100, s100, {PRODUCTS_SECOND_EXCHANGE_AT}"
        ));
        out.line("s_mov_b32 s27, s82");
        out.line("s_mov_b32 s26, s83");
        out.line("s_cmp_lt_u32 s27, s25");
    } else if walk.is_some() && shared {
        out.comment("every wave has read this tile's keys (it is past the exchange): the next tile's are staged over");
        out.comment(
            "them, as late as the tile allows, so their loads ran behind all of its products",
        );
        out.line("s_cmp_lt_u32 s82, s25");
        out.line("s_cbranch_scc0 .Lkeys_put");
        shared_put_keys(&mut out, vbase + 1, vaddr, codes.then_some(tmp + 4));
        out.label(".Lkeys_put");
        out.comment("every wave has read this tile's values: the next tile's are staged over them, visible behind the");
        out.comment("next tile's exchange");
        out.line("s_wait_dscnt 0x0");
        out.line("s_barrier_signal -1");
        out.line("s_barrier_wait -1");
        out.line("s_mov_b32 s27, s82");
        out.line("s_mov_b32 s26, s83");
        out.line("s_cmp_lt_u32 s27, s25");
        out.line("s_cbranch_scc0 .Lwalk_end");
        shared_put_values(
            &mut out,
            "s26",
            vbase + 1,
            vaddr,
            tmp,
            keyidx,
            "next",
            codes,
        );
        out.comment(
            "(the stores have read their registers before the next tile's loads land in them)",
        );
        out.line("s_wait_dscnt 0x0");
        out.line("s_branch .Lkeytile");
        out.label(".Lwalk_end");
        out.line("s_cmp_lt_u32 s27, s25");
    } else if let Some(walk) = walk {
        out.comment("the next tile, past the other pairs' ranges at the end of one of this pair's");
        out.line("s_add_u32 s27, s27, 1");
        step_past_ranges(&mut out, walk, "s27");
        tile_position(&mut out, slices);
        if units_of_one {
            out.line("s_cmp_lt_u32 s27, s25");
        } else {
            out.label(".Lnext");
            out.line("s_add_u32 s57, s57, 1");
            out.line("s_cmp_lt_u32 s57, s56");
        }
    } else {
        if indexed {
            out.label(".Lskipped");
        }
        out.line(&format!("s_add_u32 s26, s26, {TILE}"));
        out.line("s_add_u32 s27, s27, 1");
        out.line("s_cmp_lt_u32 s27, s25");
    }
    out.line("s_cbranch_scc1 .Lkeytile");
    if let Some(walk) = walk
        && shared
    {
        out.label(".Lwalk_done");
        if products {
            out.comment("the eight-bit walk's maximum is a base-two exponent: the fold's is natural (a row that saw no");
            out.comment("key keeps the walk's start, which the fold reads as such)");
            out.line(&format!("v_mul_f32 v{tmp}, 0x3f317218, v{maxv}"));
            out.line(&format!("v_cmp_eq_u32_e32 vcc_lo, v{maxv}, v{negbig}"));
            out.line(&format!(
                "v_cndmask_b32_e32 v{maxv}, v{tmp}, v{maxv}, vcc_lo"
            ));
        }
        shared_fold(
            &mut out,
            geometry,
            walk,
            SpreadRegisters {
                o,
                maxv,
                den,
                partial: qf,
                address: kaddr,
                pairs: vaddr,
                row: tmp,
                free: s,
                bank: (kv, maxv - kv),
            },
            negbig,
            DIM_TILES,
            None,
            false,
        );
    } else if let Some(walk) = walk
        && spread_units
    {
        out.line("s_branch .Lwalk_done");
        out.label(".Lpad");
        out.comment("the two barriers of a tile's exchange of partial scores");
        for _ in 0..2 {
            out.line("s_barrier_signal -1");
            out.line("s_barrier_wait -1");
        }
        out.line("s_branch .Lnext");
        out.label(".Lwalk_done");
        out.comment("**every unit a workgroup of its own**: the unit's sums are published raw, and the last of the tile's");
        out.comment("units folds them in the per-head program's order, its four pairs a workgroup and its two workgroups");
        shared_fold(
            &mut out,
            geometry,
            Walk {
                pairs: GEMMA4_FULL_WALK_PAIRS,
                groups: GEMMA4_FULL_WALK_GROUPS,
                range_tiles: walk.range_tiles,
                deep: walk.deep,
            },
            SpreadRegisters {
                o,
                maxv,
                den,
                partial: qf,
                address: kaddr,
                pairs: vaddr,
                row: tmp,
                free: s,
                bank: (kv, maxv - kv),
            },
            negbig,
            DIM_TILES,
            Some(GROUP),
            slices,
        );
    } else if let Some(walk) = walk {
        if !units_of_one {
            out.line("s_branch .Lwalk_done");
            out.label(".Lpad");
            out.comment("the two barriers of a tile's exchange of partial scores");
            for _ in 0..2 {
                out.line("s_barrier_signal -1");
                out.line("s_barrier_wait -1");
            }
            out.line("s_branch .Lnext");
        }
        out.label(".Lwalk_done");
        walk_fold(
            &mut out, walk, o, maxv, den, qf, kaddr, s, negbig, DIM_TILES,
        );
        if spread > 1 {
            spread_fold(
                &mut out,
                geometry,
                walk,
                SpreadRegisters {
                    o,
                    maxv,
                    den,
                    partial: qf,
                    address: kaddr,
                    pairs: vaddr,
                    row: tmp,
                    free: s,
                    bank: (kv, maxv - kv),
                },
                (negbig, DIM_TILES),
                head_rows,
            );
        }
    }
    if geometry.key_splits > 1 {
        split_fold(&mut out, geometry, o, maxv, den, DIM_TILES);
    }
    if slices {
        slice_records(
            &mut out,
            (o, maxv, den),
            (qaddr, tmp, kaddr),
            DIM_TILES,
            head_rows.then_some((GROUP, HEAD_DIM)),
        );
        return out.finish();
    }
    if grid {
        out.label(".Lwalked");
        grid_records(&mut out, o, maxv, den, qaddr, tmp, DIM_TILES);
        return out.finish();
    }
    out.comment("the output transposed back by the address rather than by a shuffle");
    out.line(&format!("v_rcp_f32 v{tmp}, v{den}"));
    for index in 0..8 * DIM_TILES {
        out.line(&format!("v_mul_f32 v{0}, v{0}, v{tmp}", o + index));
    }
    out.comment("a row past the last token of the chunk is computed and not stored");
    row_token(&mut out, tmp, head_rows.then_some(GROUP));
    out.line(&format!("v_cmp_gt_u32_e32 vcc_lo, s16, v{tmp}"));
    out.line("s_and_saveexec_b32 s33, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    out.line(&format!("v_mul_u32_u24 v{qaddr}, {QUERY_STRIDE}, v{tmp}"));
    out.line(&format!("v_add_u32 v{qaddr}, s23, v{qaddr}"));
    row_head(&mut out, qaddr, tmp, head_rows.then_some(GROUP), HEAD_DIM);
    out.line(&format!(
        "v_lshlrev_b32 v{tmp}, {}, v3",
        if narrow { 4 } else { 3 }
    ));
    out.line(&format!("v_add_u32 v{qaddr}, v{tmp}, v{qaddr}"));
    out.line(&format!("v_lshlrev_b32 v{qaddr}, 2, v{qaddr}"));
    if narrow {
        out.comment(
            "**The interleaving of the dimension axis is undone here and costs nothing.** A tile's",
        );
        out.comment(
            "accumulator holds every second dimension, so a register is stored by itself rather",
        );
        out.comment("than four at a time — once for the whole wave, outside the tile loop.");
        for load in 0..DIM_TILES / 2 {
            for parity in 0..2 {
                for register in 0..8 {
                    out.line(&format!(
                        "global_store_dword v{qaddr}, v{}, s[4:5] offset:{}",
                        o + 8 * (2 * load + parity) + register,
                        128 * load + 8 * register + 4 * parity
                    ));
                }
            }
        }
    } else {
        for dimension in 0..DIM_TILES {
            out.line(&format!(
                "global_store_dwordx4 v{qaddr}, v[{}:{}], s[4:5] offset:{}",
                o + 8 * dimension,
                o + 8 * dimension + 3,
                64 * dimension
            ));
            out.line(&format!(
                "global_store_dwordx4 v{qaddr}, v[{}:{}], s[4:5] offset:{}",
                o + 8 * dimension + 4,
                o + 8 * dimension + 7,
                64 * dimension + 16
            ));
        }
        if tile_out {
            let (place, halves) = (s, kv);
            assert!(
                4 * geometry.stage() >= 16,
                "the staging registers hold the halves and two packings"
            );
            let width = HEADS * HEAD_DIM;
            out.comment("the products' tile of the stored rows, where the seat's record names one");
            out.line("s_load_dwordx2 s[64:65], s[0:1], 0x28");
            out.line("s_load_dword s66, s[0:1], 0x3c");
            out.line("s_waitcnt lgkmcnt(0)");
            out.line("s_cmp_eq_u64 s[64:65], 0");
            out.line("s_cbranch_scc1 .Ltiled");
            out.comment(
                "row t's place: (t >> 4) · 32 W + (t & 15) · 16; this lane's eight columns c (a multiple of",
            );
            out.comment("eight): (c >> 7) · 4096 + ((c >> 4) & 7) · 512 + ((c >> 3) & 1) · 256");
            row_token(&mut out, place, head_rows.then_some(GROUP));
            out.line(&format!("v_add_u32 v{place}, s66, v{place}"));
            out.line(&format!("v_lshrrev_b32 v{}, 4, v{place}", place + 1));
            out.line(&format!(
                "v_mul_u32_u24 v{0}, {1}, v{0}",
                place + 1,
                32 * width
            ));
            out.line(&format!("v_and_b32 v{place}, 15, v{place}"));
            out.line(&format!(
                "v_lshl_add_u32 v{place}, v{place}, 4, v{}",
                place + 1
            ));
            out.line(&format!("v_lshl_add_u32 v{place}, v3, 8, v{place}"));
            out.comment("the head's first column s23, a multiple of 128: 32 bytes a column");
            out.line("s_lshl_b32 s67, s23, 5");
            out.line(&format!("v_add_u32 v{place}, s67, v{place}"));
            row_head(
                &mut out,
                place,
                place + 1,
                head_rows.then_some(GROUP),
                32 * HEAD_DIM,
            );
            for dimension in 0..DIM_TILES {
                out.comment("within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them");
                for (slot, value) in [0, 2, 1, 3, 4, 6, 5, 7].into_iter().enumerate() {
                    out.line(&format!(
                        "v_cvt_f16_f32 v{}, v{}",
                        halves + slot,
                        o + 8 * dimension + value
                    ));
                }
                // (two packings in turn, so a store's data is never the next one's)
                let packed = kv + 8 + 4 * (dimension % 2);
                for pair in 0..4 {
                    out.line(&format!(
                        "v_pack_b32_f16 v{}, v{}, v{}",
                        packed + pair,
                        halves + 2 * pair,
                        halves + 2 * pair + 1
                    ));
                }
                out.line(&format!(
                    "global_store_dwordx4 v{place}, v[{}:{}], s[64:65] offset:{}",
                    packed,
                    packed + 3,
                    512 * dimension
                ));
            }
            out.label(".Ltiled");
        }
    }
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Ldone");
    out.line("s_mov_b32 exec_lo, s33");
    out.line("s_endpgm");
    out.finish()
}

/// **The first tile of the walk's unit in `unit`** (a scalar register) into `dest`: its first range's, the unit's own
/// index, or past a deep walk's depth for a unit past the first units.
/// **A count of the seat's tiles turned into the slice's** (ADR-0049 amendment of 2026-12-12), in place: the slice's
/// tiles below tile `T` of the seat are the `t` with `c + t · s < T`, `(T + s - 1 - c) >> log2 s` of them (s90 the
/// slice, s91 the logarithm; s93 scratch). The walk's end and a window's first tile are both such counts.
fn slice_tiles(out: &mut Source, tiles: &str) {
    out.comment("in the slice's tiles: (T + s - 1 - c) >> log2 s");
    out.line("s_lshl_b32 s93, 1, s91");
    out.line(&format!("s_add_u32 {tiles}, {tiles}, s93"));
    out.line(&format!("s_sub_u32 {tiles}, {tiles}, 1"));
    out.line(&format!("s_sub_u32 {tiles}, {tiles}, s90"));
    out.line(&format!("s_lshr_b32 {tiles}, {tiles}, s91"));
}

/// **s26, the position of the walk's tile s27**: sixteen times it, or on a slice the true position of the slice's
/// tile, `16 · (c + s27 · s)`.
fn tile_position(out: &mut Source, slices: bool) {
    let tile_shift = TILE.ilog2();
    if slices {
        out.line("s_lshl_b32 s26, s27, s91");
        out.line("s_add_u32 s26, s26, s90");
        out.line(&format!("s_lshl_b32 s26, s26, {tile_shift}"));
    } else {
        out.line(&format!("s_lshl_b32 s26, s27, {tile_shift}"));
    }
}

fn unit_first_tile(out: &mut Source, walk: Walk, unit: &str, dest: &str) {
    out.line(&format!("s_mul_i32 {dest}, {unit}, {}", walk.range_tiles));
    if let Some(deep) = walk.deep {
        out.line(&format!("s_cmp_ge_u32 {unit}, {}", walk.units()));
        out.line(&format!(
            "s_cselect_b32 s86, {}, 0",
            deep.from_ranges * walk.range_tiles
        ));
        out.line(&format!("s_add_u32 {dest}, {dest}, s86"));
    }
}

/// **A unit's next tile** (`tile` already one past the tile walked): at a range's end, past the other units' ranges, the
/// units below the depth or, past it, the deep walk's (s59 and s86 scratch).
fn step_past_ranges(out: &mut Source, walk: Walk, tile: &str) {
    let range_tiles = walk.range_tiles;
    out.line(&format!("s_and_b32 s59, {tile}, {}", range_tiles - 1));
    out.line("s_cmp_eq_u32 s59, 0");
    out.line(&format!(
        "s_cselect_b32 s59, {}, 0",
        (walk.units() - 1) * range_tiles
    ));
    if let Some(deep) = walk.deep {
        assert!(walk.units() > 1);
        out.comment("past the depth the deep walk's units step further (the first units' step lands on their first deep range)");
        out.line(&format!(
            "s_cmp_gt_u32 {tile}, {}",
            deep.from_ranges * range_tiles
        ));
        out.line(&format!(
            "s_cselect_b32 s86, {}, 0",
            (deep.units - walk.units()) * range_tiles
        ));
        out.line("s_cmp_eq_u32 s59, 0");
        out.line("s_cselect_b32 s86, 0, s86");
        out.line(&format!("s_add_u32 {tile}, {tile}, s86"));
    }
    out.line(&format!("s_add_u32 {tile}, {tile}, s59"));
}

/// **The units that hold a range of the tile** into `dest` (s87 and s88 scratch): the tile's walk end s25 in ranges, at most
/// the walk's units below the depth; past it, the first units and the deep walk's whose first range lies below the end.
/// They are the units from zero.
fn holding_units(out: &mut Source, walk: Walk, dest: &str) {
    out.line(&format!("s_add_u32 s88, s25, {}", walk.range_tiles - 1));
    out.line(&format!(
        "s_lshr_b32 s88, s88, {}",
        walk.range_tiles.ilog2()
    ));
    out.line(&format!("s_min_u32 {dest}, s88, {}", walk.units()));
    if let Some(deep) = walk.deep {
        out.line(&format!("s_sub_i32 s87, s88, {}", deep.from_ranges));
        out.line(&format!("s_max_i32 s87, s87, {}", walk.units()));
        out.line(&format!("s_min_u32 s87, s87, {}", deep.units));
        out.line(&format!("s_cmp_gt_u32 s88, {}", deep.from_ranges));
        out.line(&format!("s_cselect_b32 {dest}, s87, {dest}"));
    }
}

/// **The fold of a walk shared by pairs** ([`Walk`]). Every wave publishes its rows' maximum and
/// total in local memory (`[pair][half][lane]`, 8 bytes); the first pair takes the largest maximum of
/// the pairs, in pair order, scales its own accumulator and total to it, then takes each other pair's
/// in turn as that pair publishes it (`[half][quad][lane]`, one pair's 32 KiB at a time): a row's
/// factor `exp(m - top)` times the pair's sums, added in pair order. A pair whose maximum is still the
/// walk's start and whose total is zero saw no key of that row and is left out of it, so a row inside
/// the first range keeps the one-pair walk's bits (its own factor is `exp(0) = 1`). The other pairs end
/// here; the first goes on to the division and the store.
#[allow(clippy::too_many_arguments)]
fn walk_fold(
    out: &mut Source,
    walk: Walk,
    o: usize,
    maxv: usize,
    den: usize,
    partial: usize,
    address: usize,
    free: usize,
    negbig: usize,
    dim_tiles: usize,
) {
    let pairs = walk.pairs;
    let quads = 2 * dim_tiles;
    // the first pair's partials are loaded in batches of this many quads into the query's registers, which hold
    // `4 · dim_tiles` (a head of 128 holds half a head of 256's: Muse Glimmer's batches are eight quads)
    let batch = if dim_tiles < 16 { dim_tiles } else { 16 };
    assert!(quads.is_multiple_of(batch) && 4 * batch <= 4 * dim_tiles && den == maxv + 1);
    let (factor, top, held) = (free, free + 1, free + 2);
    let partials_at = pairs * 512;
    let slot = |out: &mut Source| {
        out.line("s_barrier_signal -1");
        out.line("s_barrier_wait -1");
    };
    out.comment("every wave's maximum and total, at [pair][half][lane]");
    out.line(&format!("v_lshlrev_b32 v{address}, 3, v1"));
    out.line("s_lshl_b32 s49, s48, 1");
    out.line("s_add_u32 s49, s49, s45");
    out.line("s_lshl_b32 s49, s49, 8");
    out.line(&format!("v_add_u32 v{address}, s49, v{address}"));
    out.line(&format!("ds_store_b64 v{address}, v[{maxv}:{den}]"));
    out.line("s_wait_dscnt 0x0");
    slot(out);
    out.comment("this half's lane of the first pair's maxima, and of a pair's published partials");
    out.line(&format!("v_lshlrev_b32 v{address}, 3, v1"));
    out.line("s_lshl_b32 s49, s45, 8");
    out.line(&format!("v_add_u32 v{address}, s49, v{address}"));
    out.line(&format!("v_lshlrev_b32 v{}, 4, v1", address + 1));
    out.line("s_lshl_b32 s49, s45, 14");
    out.line(&format!("s_add_u32 s49, s49, {partials_at}"));
    out.line(&format!("v_add_u32 v{0}, s49, v{0}", address + 1));
    out.line("s_cmp_lg_u32 s48, 0");
    out.line("s_cbranch_scc1 .Lgive");
    out.comment("the first pair: the largest maximum of the pairs, in pair order");
    out.line(&format!("v_mov_b32 v{top}, v{maxv}"));
    for pair in 1..pairs {
        out.line(&format!(
            "ds_load_b64 v[{held}:{}], v{address} offset:{}",
            held + 1,
            pair * 512
        ));
        out.line("s_wait_dscnt 0x0");
        out.line(&format!("v_max_f32 v{top}, v{top}, v{held}"));
    }
    let exponent = |out: &mut Source, from: usize| {
        out.line(&format!("v_sub_f32 v{factor}, v{from}, v{top}"));
        out.line(&format!("v_mul_f32 v{factor}, 0x3fb8aa3b, v{factor}"));
        out.line(&format!("v_exp_f32 v{factor}, v{factor}"));
        out.line("s_nop 1");
    };
    exponent(out, maxv);
    out.line(&format!("v_mul_f32 v{den}, v{den}, v{factor}"));
    for index in 0..8 * dim_tiles {
        out.line(&format!("v_mul_f32 v{0}, v{0}, v{factor}", o + index));
    }
    for pair in 1..pairs {
        out.comment(&format!("pair {pair}'s sums, published"));
        slot(out);
        out.line(&format!(
            "ds_load_b64 v[{held}:{}], v{address} offset:{}",
            held + 1,
            pair * 512
        ));
        out.line("s_wait_dscnt 0x0");
        exponent(out, held);
        for first in (0..quads).step_by(batch) {
            for quad in 0..batch {
                out.line(&format!(
                    "ds_load_b128 v[{}:{}], v{} offset:{}",
                    partial + 4 * quad,
                    partial + 4 * quad + 3,
                    address + 1,
                    (first + quad) * 512
                ));
            }
            out.line("s_wait_dscnt 0x0");
            out.comment("a row this pair saw no key of is left out");
            out.line(&format!("v_cmp_ne_u32_e32 vcc_lo, v{held}, v{negbig}"));
            out.line(&format!("v_cmp_neq_f32_e64 s34, 0, v{}", held + 1));
            out.line("s_or_b32 vcc_lo, vcc_lo, s34");
            out.line("s_and_saveexec_b32 s35, vcc_lo");
            if first == 0 {
                out.line(&format!("v_fmac_f32 v{den}, v{}, v{factor}", held + 1));
            }
            for index in 0..4 * batch {
                out.line(&format!(
                    "v_fmac_f32 v{}, v{}, v{factor}",
                    o + 4 * first + index,
                    partial + index
                ));
            }
            out.line("s_mov_b32 exec_lo, s35");
        }
        slot(out);
    }
    out.line("s_branch .Lfolded");
    out.label(".Lgive");
    for pair in 1..pairs {
        out.line(&format!("s_cmp_lg_u32 s48, {pair}"));
        out.line(&format!("s_cbranch_scc1 .Lgiven{pair}"));
        for quad in 0..quads {
            out.line(&format!(
                "ds_store_b128 v{}, v[{}:{}] offset:{}",
                address + 1,
                o + 4 * quad,
                o + 4 * quad + 3,
                quad * 512
            ));
        }
        out.line("s_wait_dscnt 0x0");
        out.label(&format!(".Lgiven{pair}"));
        slot(out);
        slot(out);
    }
    out.line("s_endpgm");
    out.label(".Lfolded");
}

/// **Where a shared walk stages a tile in local memory**: the split head's exchange of partial scores first (32 bytes a
/// lane, sixteen waves), then the key head's thirty-two key operands, then its thirty-two value operands, 512 bytes an
/// operand (a lane's sixteen).
pub const SHARED_KEYS_AT: usize = 16 * 1024;
pub const SHARED_VALUES_AT: usize = SHARED_KEYS_AT + 32 * 512;
/// Bytes of local memory the shared full walk takes: the exchange and one staged tile of keys and values.
pub const GEMMA4_SHARED_GROUP_SEGMENT: usize = SHARED_VALUES_AT + 32 * 512;

/// Workgroups one seat of an all-seats dispatch takes, as a shift: the per-head program's
/// ([`Geometry::seat_shift`]), or a shared walk's tiles, key heads and units.
fn seat_shift_of(geometry: Geometry, shared: bool) -> u32 {
    if shared {
        let units = geometry.walk.map_or(1, Walk::all_units);
        (geometry.seat_tiles * (geometry.heads / geometry.group) * units).trailing_zeros()
    } else {
        geometry.seat_shift()
    }
}

/// **The shared walk's region** (the dispatch's second argument), at `heads` heads of `head_dim` over `units` units:
/// first the counters [`gemma4_spread_counter_bytes`] (the per-head programs' index, `[wave row][head][half]`), then
/// every unit's maxima and totals (`[unit][wave row][head][half]`, a pair of f32), then every unit's unnormalized
/// sums, row-major as the output (`[unit][wave row][heads · head_dim]`, f32). Answered as the pairs' offset, the sums'
/// offset and the region's end.
pub const fn gemma4_shared_layout(heads: usize, head_dim: usize, units: usize) -> [usize; 3] {
    let pairs_at = gemma4_spread_counter_bytes(heads);
    let sums_at = pairs_at + units * GEMMA4_SPREAD_ROWS * heads * 2 * 8;
    [
        pairs_at,
        sums_at,
        sums_at + units * GEMMA4_SPREAD_ROWS * heads * head_dim * 4,
    ]
}

/// **A shared walk's products over its staged tile as a ring**: `stage` operands in flight from local memory, each
/// product waiting for its own operand alone, and the slot it read loaded again with the operand `stage` places ahead.
/// The products run in the staged loop's order, so their sums are its bits; only the waits move.
fn shared_ring(
    out: &mut Source,
    operands: usize,
    stage: usize,
    step: impl Fn(usize, usize) -> (String, String),
) {
    for operand in 0..stage.min(operands) {
        out.line(&step(operand, operand).0);
    }
    for operand in 0..operands {
        let in_flight = operands.min(operand + stage) - operand;
        out.line(&format!("s_wait_dscnt 0x{:x}", in_flight - 1));
        out.line(&step(operand, operand % stage).1);
        if operand + stage < operands {
            out.line(&step(operand + stage, operand % stage).0);
        }
    }
}

/// **The eight-bit shared walk's products over its staged tile as a ring**: eight pairs of operands (a lane's sixteen
/// bytes of two dimension tiles), four in flight from local memory in four slots, each pair's products waiting for its
/// own load alone and its slot loaded again with the pair four ahead.
fn products_ring<const N: usize>(
    out: &mut Source,
    step: &dyn Fn(usize, usize) -> (String, [String; N]),
) {
    const PAIRS: usize = 8;
    const SLOTS: usize = 4;
    for pair in 0..SLOTS {
        out.line(&step(pair, pair).0);
    }
    for pair in 0..PAIRS {
        let in_flight = PAIRS.min(pair + SLOTS) - pair;
        out.line(&format!("s_wait_dscnt 0x{:x}", in_flight - 1));
        for product in step(pair, pair % SLOTS).1 {
            out.line(&product);
        }
        if pair + SLOTS < PAIRS {
            out.line(&step(pair + SLOTS, pair % SLOTS).0);
        }
    }
}

/// **A shared walk's fetch of one tile** at the position `position` names: its block from the table, placed at
/// `s[36:37]` and `s[38:39]`, then the wave's two key operands and two value operands loaded into the sixteen registers
/// from `pre`, read as the per-head program reads them. Nothing waits for them here.
fn shared_fetch(
    out: &mut Source,
    position: &str,
    pre: usize,
    kbase: usize,
    vbase: usize,
    shift: u32,
    codes: bool,
) {
    out.line(&format!(
        "s_lshr_b32 s42, {position}, {}",
        BLOCK_POSITIONS.ilog2()
    ));
    out.line("s_lshl_b32 s42, s42, 2");
    out.line("s_load_dword s43, s[40:41], s42");
    out.line("s_wait_kmcnt 0x0");
    out.line(&format!("s_lshr_b32 s39, s43, {}", 32 - shift));
    out.line(&format!("s_lshl_b32 s38, s43, {shift}"));
    out.line("s_add_u32 s36, s8, s38");
    out.line("s_addc_u32 s37, s9, s39");
    out.line("s_add_u32 s38, s10, s38");
    out.line("s_addc_u32 s39, s11, s39");
    if codes {
        out.comment("the FP8 cache: each key operand's eight codes into the top half of its registers, the value");
        out.comment("operands' run of 32 dimensions one transposed load into the second's");
        for operand in 0..2 {
            out.line(&format!(
                "global_load_dwordx2 v[{}:{}], v{kbase}, s[36:37] offset:{}",
                pre + 4 * operand + 2,
                pre + 4 * operand + 3,
                16 * operand
            ));
        }
        out.line(&format!(
            "global_load_tr_b128 v[{}:{}], v{vbase}, s[38:39]",
            pre + 12,
            pre + 15
        ));
        return;
    }
    for operand in 0..2 {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{kbase}, s[36:37] offset:{}",
            pre + 4 * operand,
            pre + 4 * operand + 3,
            32 * operand
        ));
    }
    for operand in 0..2 {
        out.line(&format!(
            "global_load_tr_b128 v[{}:{}], v{vbase}, s[38:39] offset:{}",
            pre + 8 + 4 * operand,
            pre + 8 + 4 * operand + 3,
            32 * operand
        ));
    }
}

/// The fetched tile's two key operands of this wave at their places of the staged tile, once they have landed.
fn shared_put_keys(out: &mut Source, pre: usize, store: usize, widen: Option<usize>) {
    out.line("s_wait_loadcnt 0x0");
    if let Some(temporary) = widen {
        for operand in 0..2 {
            widen_key_operand(out, pre + 4 * operand, temporary);
        }
    }
    for operand in 0..2 {
        out.line(&format!(
            "ds_store_b128 v{store}, v[{}:{}] offset:{}",
            pre + 4 * operand,
            pre + 4 * operand + 3,
            SHARED_KEYS_AT + 512 * operand
        ));
    }
}

/// The fetched tile's two value operands of this wave at their places of the staged tile, the positions past the seat's
/// last token cleared first by the per-head program's masks (that program's `s47` and four registers) where the tile at
/// `position` reaches past it.
#[allow(clippy::too_many_arguments)]
fn shared_put_values(
    out: &mut Source,
    position: &str,
    pre: usize,
    store: usize,
    tmp: usize,
    keyidx: usize,
    label: &str,
    codes: bool,
) {
    let value_masks = tmp;
    out.line("s_wait_loadcnt 0x0");
    if codes {
        widen_value_run(out, pre + 8, tmp + 4);
    }
    out.line(&format!("s_add_u32 s47, {position}, {}", TILE - 1));
    out.line("s_cmp_gt_u32 s47, s46");
    out.line(&format!("s_cbranch_scc0 .Lmasked_{label}"));
    out.line(&format!("v_add_u32 v{}, {position}, v{keyidx}", tmp + 4));
    for register in 0..4 {
        for (half, bits) in [(0usize, "0xffff"), (1, "0xffff0000")] {
            let target = if half == 0 {
                value_masks + register
            } else {
                tmp + 5
            };
            out.line(&format!(
                "v_add_u32 v{target}, {}, v{}",
                2 * register + half,
                tmp + 4
            ));
            out.line(&format!("v_cmp_ge_u32_e32 vcc_lo, s46, v{target}"));
            out.line(&format!("v_cndmask_b32_e64 v{target}, 0, {bits}, vcc_lo"));
        }
        out.line(&format!(
            "v_or_b32 v{0}, v{0}, v{1}",
            value_masks + register,
            tmp + 5
        ));
    }
    for operand in 0..2 {
        for register in 0..4 {
            out.line(&format!(
                "v_and_b32 v{0}, v{1}, v{0}",
                pre + 8 + 4 * operand + register,
                value_masks + register
            ));
        }
    }
    out.label(&format!(".Lmasked_{label}"));
    for operand in 0..2 {
        out.line(&format!(
            "ds_store_b128 v{store}, v[{}:{}] offset:{}",
            pre + 8 + 4 * operand,
            pre + 8 + 4 * operand + 3,
            SHARED_VALUES_AT + 512 * operand
        ));
    }
}

/// **The eight-bit shared walk's fetch of one tile** ([`write_gemma4_shared_attention_fp8_products`]): the block of
/// [`shared_fetch`]'s, the wave's two key operands' eight codes a lane side by side in `pre .. pre + 4` and its value
/// run's transposed load in `pre + 12 .. pre + 16`. Nothing waits for them here.
fn products_fetch(
    out: &mut Source,
    position: &str,
    pre: usize,
    (kbase, vbase): (usize, usize),
    shift: u32,
) {
    out.line(&format!(
        "s_lshr_b32 s42, {position}, {}",
        BLOCK_POSITIONS.ilog2()
    ));
    out.line("s_lshl_b32 s42, s42, 2");
    out.line("s_load_dword s43, s[40:41], s42");
    out.line("s_wait_kmcnt 0x0");
    out.line(&format!("s_lshr_b32 s39, s43, {}", 32 - shift));
    out.line(&format!("s_lshl_b32 s38, s43, {shift}"));
    out.line("s_add_u32 s36, s8, s38");
    out.line("s_addc_u32 s37, s9, s39");
    out.line("s_add_u32 s38, s10, s38");
    out.line("s_addc_u32 s39, s11, s39");
    for operand in 0..2 {
        out.line(&format!(
            "global_load_dwordx2 v[{}:{}], v{kbase}, s[36:37] offset:{}",
            pre + 2 * operand,
            pre + 2 * operand + 1,
            16 * operand
        ));
    }
    out.line(&format!(
        "global_load_tr_b128 v[{}:{}], v{vbase}, s[38:39]",
        pre + 12,
        pre + 15
    ));
}

/// The fetched tile's key codes at the wave's place of the staged tile `store` names, as they lie.
fn products_put_keys(out: &mut Source, pre: usize, store: usize) {
    out.line("s_wait_loadcnt 0x0");
    out.line(&format!(
        "ds_store_b128 v{store}, v[{pre}:{}] offset:{SHARED_KEYS_AT}",
        pre + 3
    ));
}

/// **The fetched tile's value run as its two E4M3 operands** at the wave's place of the staged tile `store` names: the
/// positions past the seat's last token cleared first ([`shared_put_values`]' masks, over the codes as the transposed
/// load leaves them: register `j` holds keys `2j` and `2j + 1` in its low and high halves), then one permute a register
/// takes each dimension's four keys of two registers (dimension `m` the even bytes, `m + 16` the odd), the first
/// operand's two registers and the second's.
#[allow(clippy::too_many_arguments)]
fn products_put_values(
    out: &mut Source,
    position: &str,
    pre: usize,
    store: usize,
    tmp: usize,
    keyidx: usize,
    label: &str,
) {
    let value_masks = tmp;
    let raw = pre + 12;
    out.line("s_wait_loadcnt 0x0");
    out.line(&format!("s_add_u32 s47, {position}, {}", TILE - 1));
    out.line("s_cmp_gt_u32 s47, s46");
    out.line(&format!("s_cbranch_scc0 .Lmasked_{label}"));
    out.line(&format!("v_add_u32 v{}, {position}, v{keyidx}", tmp + 4));
    for register in 0..4 {
        for (half, bits) in [(0usize, "0xffff"), (1, "0xffff0000")] {
            let target = if half == 0 {
                value_masks + register
            } else {
                tmp + 5
            };
            out.line(&format!(
                "v_add_u32 v{target}, {}, v{}",
                2 * register + half,
                tmp + 4
            ));
            out.line(&format!("v_cmp_ge_u32_e32 vcc_lo, s46, v{target}"));
            out.line(&format!("v_cndmask_b32_e64 v{target}, 0, {bits}, vcc_lo"));
        }
        out.line(&format!(
            "v_or_b32 v{0}, v{0}, v{1}",
            value_masks + register,
            tmp + 5
        ));
        out.line(&format!(
            "v_and_b32 v{0}, v{1}, v{0}",
            raw + register,
            value_masks + register
        ));
    }
    out.label(&format!(".Lmasked_{label}"));
    for (operand, mask) in [(0usize, "0x06040200"), (1, "0x07050301")] {
        for word in 0..2 {
            out.line(&format!(
                "v_perm_b32 v{}, v{}, v{}, {mask}",
                pre + 8 + 2 * operand + word,
                raw + 2 * word + 1,
                raw + 2 * word
            ));
        }
    }
    out.line(&format!(
        "ds_store_b128 v{store}, v[{}:{}] offset:{SHARED_VALUES_AT}",
        pre + 8,
        pre + 11
    ));
}

/// **The shared walk's fold**: each unit publishes its rows' unnormalized sums, maxima and totals at its slot of the
/// region and arrives on its row tile's counter (a counter a head and half, as the per-head programs count); the last of
/// the units to arrive acquires them and folds them in the per-head program's order: the units of each of its
/// workgroups as [`walk_fold`] folds its pairs (the first's maximum taken first, every later unit's sums added in one
/// rounding, a unit that saw no key of a row left out), workgroup 0's fold set aside where its first unit lay, then
/// workgroup 1's, and the two as [`spread_fold`] folds them. Every row answers the per-head program's bits.
///
/// `walk` is the per-head program's walk whose order the fold keeps (its pairs a workgroup, two workgroups), whatever
/// workgroups the units ran in; `rows_of` names a head-rows tile ([`row_token`], [`row_head`]): the head-rows spread
/// program's units, one a workgroup ([`write_gemma4_head_rows_spread_attention_fp8`]), fold here as the shared walk's;
/// `slices` a sequence slice's program, whose first unit runs and folds where the slice holds no tile of the row.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn shared_fold(
    out: &mut Source,
    geometry: Geometry,
    walk: Walk,
    registers: SpreadRegisters,
    negbig: usize,
    dim_tiles: usize,
    rows_of: Option<usize>,
    slices: bool,
) {
    let SpreadRegisters {
        o,
        maxv,
        den,
        partial,
        address,
        pairs,
        row,
        free,
        bank: (bank, bank_len),
    } = registers;
    assert!(den == maxv + 1 && bank_len >= 13);
    let units = walk.all_units();
    let per_group = walk.pairs;
    assert_eq!(
        walk.groups, 2,
        "the fold is two workgroups' of the per-head program"
    );
    let heads = geometry.heads;
    let stride = geometry.query_stride;
    let [pairs_at, sums_at, _] = gemma4_shared_layout(heads, geometry.head_dim, units);
    let unit_sums = GEMMA4_SPREAD_ROWS * stride * 4;
    let unit_pairs = GEMMA4_SPREAD_ROWS * heads * 2 * 8;
    let (factor, top, one, old) = (free, free + 1, free + 2, free + 3);
    let counter = row + 1;
    let quads = 2 * dim_tiles;
    let batch = 16;
    assert!(quads.is_multiple_of(batch));
    let quad_offset = |quad: usize| 64 * (quad / 2) + 16 * (quad % 2);
    let lane = row + 4;
    out.comment("**the shared walk's fold**: s66 the seat's first wave row, the lane's wave row (its seat's last where");
    out.comment("the lane's row is past the seat's tokens)");
    out.line("s_load_dword s66, s[0:1], 0x3c");
    out.line("s_waitcnt lgkmcnt(0)");
    row_token(out, row, rows_of);
    out.line("s_sub_u32 s73, s16, 1");
    out.line(&format!("v_min_u32 v{}, s73, v{row}", row + 1));
    out.line(&format!("v_add_u32 v{0}, s66, v{0}", row + 1));
    out.comment("the lane's sums at its wave row: the output's place in the row-major slot");
    out.line(&format!("v_mul_u32_u24 v{address}, {stride}, v{}", row + 1));
    out.line(&format!("v_add_u32 v{address}, s23, v{address}"));
    row_head(out, address, lane, rows_of, geometry.head_dim);
    out.line(&format!("v_lshlrev_b32 v{pairs}, 3, v3"));
    out.line(&format!("v_add_u32 v{address}, v{pairs}, v{address}"));
    out.line(&format!("v_lshlrev_b32 v{address}, 2, v{address}"));
    out.comment("the row's maximum and total: ((wave row · heads + head) · 2 + half) · 8, past the counters");
    out.line(&format!(
        "v_mul_u32_u24 v{pairs}, {}, v{}",
        2 * heads,
        row + 1
    ));
    out.line("s_lshl_b32 s77, s20, 1");
    out.line("s_add_u32 s77, s77, s45");
    out.line(&format!("v_add_u32 v{pairs}, s77, v{pairs}"));
    row_head(out, pairs, lane, rows_of, 2);
    out.line(&format!("v_lshlrev_b32 v{pairs}, 3, v{pairs}"));
    out.line(&format!("v_add_u32 v{pairs}, {pairs_at}, v{pairs}"));
    out.comment("the tile's counter: ((tile's first wave row · heads + head) · 2 + half) · 4");
    out.line("s_add_u32 s79, s66, s21");
    out.line(&format!("s_mul_i32 s79, s79, {}", 2 * heads));
    out.line("s_add_u32 s79, s79, s77");
    out.line("s_lshl_b32 s79, s79, 2");
    out.line(&format!("v_mov_b32 v{counter}, s79"));
    // the stores of the lanes of the seat's rows (and of a row's maximum and total, once a row)
    let rows_only = |out: &mut Source| {
        out.line("s_mov_b32 s78, exec_lo");
        row_token(out, lane, rows_of);
        out.line(&format!("v_cmp_gt_u32_e32 vcc_lo, s16, v{lane}"));
        out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    };
    let publish = |out: &mut Source, unit: &str, maximum: usize, total: usize| {
        out.line(&format!("s_mul_i32 s75, {unit}, {unit_sums}"));
        out.line(&format!("s_add_u32 s75, s75, {sums_at}"));
        out.line(&format!("s_mul_i32 s76, {unit}, {unit_pairs}"));
        rows_only(out);
        out.line(&format!("v_add_u32 v{lane}, s75, v{address}"));
        for quad in 0..quads {
            out.line(&format!(
                "global_store_dwordx4 v{lane}, v[{}:{}], s[70:71] offset:{} scope:SCOPE_DEV",
                o + 4 * quad,
                o + 4 * quad + 3,
                quad_offset(quad)
            ));
        }
        out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v3");
        out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
        out.line(&format!("v_add_u32 v{lane}, s76, v{pairs}"));
        if total == maximum + 1 {
            out.line(&format!(
                "global_store_dwordx2 v{lane}, v[{maximum}:{total}], s[70:71] scope:SCOPE_DEV"
            ));
        } else {
            out.line(&format!(
                "global_store_dword v{lane}, v{maximum}, s[70:71] scope:SCOPE_DEV"
            ));
            out.line(&format!(
                "global_store_dword v{lane}, v{total}, s[70:71] offset:4 scope:SCOPE_DEV"
            ));
        }
        out.line("s_mov_b32 exec_lo, s78");
    };
    out.comment("**every unit publishes**, then arrives: the last of the units folds");
    publish(out, "s69", maxv, den);
    out.line("global_wb scope:SCOPE_DEV");
    out.line("s_wait_storecnt 0x0");
    out.line(&format!("v_mov_b32 v{one}, 1"));
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v1");
    out.line("s_mov_b32 s80, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line(&format!(
        "global_atomic_add_u32 v{old}, v{counter}, v{one}, s[70:71] th:TH_ATOMIC_RETURN scope:SCOPE_DEV"
    ));
    out.line("s_wait_loadcnt 0x0");
    out.line("s_mov_b32 exec_lo, s80");
    out.line(&format!("v_readfirstlane_b32 s81, v{old}"));
    out.comment("s84 the units that hold a range of the tile (the others ended at once): the tile's walk end s25 in ranges,");
    out.comment("at most the walk's units (past a deep walk's depth, every unit whose first range lies below the end); the");
    out.comment("last of them to arrive folds");
    holding_units(out, walk, "s84");
    if slices {
        out.comment("(on a slice at least the first unit, which runs where the slice holds no tile of the row)");
        out.line("s_max_u32 s84, s84, 1");
    }
    out.line("s_sub_u32 s85, s84, 1");
    out.line("s_cmp_eq_u32 s81, s85");
    out.line("s_cbranch_scc1 .Lshared_last");
    out.line("s_endpgm");
    out.label(".Lshared_last");
    out.comment("an acquire at device scope: what every unit published; the counter back to zero for the next dispatch");
    out.line("global_inv scope:SCOPE_DEV");
    out.line("s_wait_loadcnt 0x0");
    out.line(&format!("v_mov_b32 v{one}, 0"));
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v1");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line(&format!(
        "global_store_dword v{counter}, v{one}, s[70:71] scope:SCOPE_DEV"
    ));
    out.line("s_mov_b32 exec_lo, s80");
    let exponent = |out: &mut Source, from: usize| {
        out.line(&format!("v_sub_f32 v{factor}, v{from}, v{top}"));
        out.line(&format!("v_mul_f32 v{factor}, 0x3fb8aa3b, v{factor}"));
        out.line(&format!("v_exp_f32 v{factor}, v{factor}"));
        out.line("s_nop 1");
    };
    // the workgroups past the first two (the deep walk's), at most six: the first two's maxima and totals in the bank's
    // first registers, the others' past the registers the fold below works in
    let groups = walk.all_units() / per_group;
    assert!((2..=8).contains(&groups) && groups.is_power_of_two());
    assert!(bank_len >= 13 + 2 * groups.saturating_sub(4));
    let deep_maximum = |group: usize| {
        if group < 4 {
            bank + 2 * (group - 2)
        } else {
            bank + 13 + 2 * (group - 4)
        }
    };
    // the units' pairs' address of a workgroup's first unit
    let unit_pairs_at = row + 2;
    out.comment("**every workgroup's fold of its units**, one workgroup an iteration (s92 its first unit), in the order the deep");
    out.comment("walk's workgroups, then workgroup 0, then workgroup 1: each but the last set aside where its first unit lay,");
    out.comment("the last's in the walk's registers; a workgroup of the deep walk that holds no range of the tile is skipped");
    out.line("s_mov_b32 s90, 0");
    out.label(".Lgroup_loop");
    out.line("s_add_u32 s91, s90, 2");
    out.line(&format!("s_sub_u32 s97, s91, {groups}"));
    out.line(&format!("s_cmp_ge_u32 s91, {groups}"));
    out.line("s_cselect_b32 s91, s97, s91");
    out.line(&format!("s_lshl_b32 s92, s91, {}", per_group.ilog2()));
    out.line("s_cmp_eq_u32 s91, 1");
    out.line("s_cbranch_scc0 .Lgroup_held");
    out.comment("**no unit of workgroup 1 holds a range**: its fold is an empty sum (maximum the walk's start, total and sums");
    out.comment(
        "zero), so the two workgroups' fold is taken with those values, in registers (below)",
    );
    out.line(&format!("s_cmp_le_u32 s84, {per_group}"));
    out.line("s_cbranch_scc1 .Lsecond_empty");
    out.line("s_branch .Lgroup_fold");
    out.label(".Lgroup_held");
    out.line("s_cmp_le_u32 s84, s92");
    out.line("s_cbranch_scc1 .Lgroup_next");
    out.label(".Lgroup_fold");
    out.comment("the workgroup's units s92 onward as its pairs are folded: s93 the first's sums, v{unit_pairs_at} their pairs");
    out.line(&format!("s_mul_i32 s93, s92, {unit_sums}"));
    out.line(&format!("s_add_u32 s93, s93, {sums_at}"));
    out.line(&format!("v_add_u32 v{lane}, s93, v{address}"));
    out.line(&format!("s_mul_i32 s94, s92, {unit_pairs}"));
    out.line(&format!("v_add_u32 v{unit_pairs_at}, s94, v{pairs}"));
    out.line(&format!(
        "global_load_dwordx2 v[{maxv}:{den}], v{unit_pairs_at}, s[70:71] scope:SCOPE_DEV"
    ));
    // (a load's offset is 24 bits: the sums' addresses are added, the pairs' fit)
    for quad in 0..quads {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{lane}, s[70:71] offset:{} scope:SCOPE_DEV",
            o + 4 * quad,
            o + 4 * quad + 3,
            quad_offset(quad)
        ));
    }
    // (a unit past the count published nothing: it is neither read nor folded, as an empty sum is left out)
    let holds = |out: &mut Source, unit: usize, label: &str| {
        out.line(&format!("s_add_u32 s95, s92, {unit}"));
        out.line("s_cmp_le_u32 s84, s95");
        out.line(&format!("s_cbranch_scc1 {label}"));
    };
    for unit in 1..per_group {
        let held = bank + 2 * (unit - 1);
        holds(out, unit, &format!(".Lpair_read{unit}"));
        out.line(&format!(
            "global_load_dwordx2 v[{held}:{}], v{unit_pairs_at}, s[70:71] offset:{} scope:SCOPE_DEV",
            held + 1,
            unit * unit_pairs
        ));
        out.label(&format!(".Lpair_read{unit}"));
    }
    out.line("s_waitcnt vmcnt(0)");
    out.comment("the first unit: the largest maximum of the units, in unit order");
    out.line(&format!("v_mov_b32 v{top}, v{maxv}"));
    for unit in 1..per_group {
        holds(out, unit, &format!(".Lpair_max{unit}"));
        out.line(&format!(
            "v_max_f32 v{top}, v{top}, v{}",
            bank + 2 * (unit - 1)
        ));
        out.label(&format!(".Lpair_max{unit}"));
    }
    exponent(out, maxv);
    out.line(&format!("v_mul_f32 v{den}, v{den}, v{factor}"));
    for index in 0..8 * dim_tiles {
        out.line(&format!("v_mul_f32 v{0}, v{0}, v{factor}", o + index));
    }
    for unit in 1..per_group {
        let held = bank + 2 * (unit - 1);
        out.comment(&format!("the workgroup's unit {unit}'s sums"));
        holds(out, unit, &format!(".Lunit_folded{unit}"));
        exponent(out, held);
        out.line(&format!("s_add_u32 s96, s93, {}", unit * unit_sums));
        out.line(&format!("v_add_u32 v{lane}, s96, v{address}"));
        for start in (0..quads).step_by(batch) {
            for quad in 0..batch {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{lane}, s[70:71] offset:{} scope:SCOPE_DEV",
                    partial + 4 * quad,
                    partial + 4 * quad + 3,
                    quad_offset(start + quad)
                ));
            }
            out.line("s_waitcnt vmcnt(0)");
            out.comment("a row this unit saw no key of is left out");
            out.line(&format!("v_cmp_ne_u32_e32 vcc_lo, v{held}, v{negbig}"));
            out.line(&format!("v_cmp_neq_f32_e64 s34, 0, v{}", held + 1));
            out.line("s_or_b32 vcc_lo, vcc_lo, s34");
            out.line("s_and_saveexec_b32 s35, vcc_lo");
            if start == 0 {
                out.line(&format!("v_fmac_f32 v{den}, v{}, v{factor}", held + 1));
            }
            for index in 0..4 * batch {
                out.line(&format!(
                    "v_fmac_f32 v{}, v{}, v{factor}",
                    o + 4 * start + index,
                    partial + index
                ));
            }
            out.line("s_mov_b32 exec_lo, s35");
        }
        out.label(&format!(".Lunit_folded{unit}"));
    }
    out.comment("workgroup 1, the last, stays in the walk's registers; every other is set aside where its first unit lay");
    out.line("s_cmp_eq_u32 s91, 1");
    out.line("s_cbranch_scc1 .Lgroups_folded");
    publish(out, "s92", top, den);
    out.line("s_wait_storecnt 0x0");
    out.label(".Lgroup_next");
    out.line("s_add_u32 s90, s90, 1");
    out.line("s_branch .Lgroup_loop");
    out.label(".Lgroups_folded");
    out.comment("**the workgroups' fold**, as the last of them folds: workgroup 0's from memory, scaled, workgroup 1's added in");
    out.comment("one rounding, then each workgroup of the deep walk that holds a range of the tile and saw a key of the row");
    out.line(&format!("v_mov_b32 v{maxv}, v{top}"));
    let other = bank + 8;
    let (factor0, factor1, t) = (bank + 10, bank + 11, bank + 12);
    let deep_holds = |out: &mut Source, group: usize, label: &str| {
        out.line(&format!("s_cmp_le_u32 s84, {}", group * per_group));
        out.line(&format!("s_cbranch_scc1 {label}"));
    };
    for group in 2..groups {
        deep_holds(out, group, &format!(".Ldeep_pair{group}"));
        out.line(&format!(
            "global_load_dwordx2 v[{}:{}], v{pairs}, s[70:71] offset:{} scope:SCOPE_DEV",
            deep_maximum(group),
            deep_maximum(group) + 1,
            group * per_group * unit_pairs
        ));
        out.label(&format!(".Ldeep_pair{group}"));
    }
    out.line(&format!("v_add_u32 v{lane}, {sums_at}, v{address}"));
    let item = 8;
    let chunks = quads / item;
    let issue = |out: &mut Source, chunk: usize| {
        let buffer = partial + 4 * item * (chunk % 2);
        for quad in 0..item {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{lane}, s[70:71] offset:{} scope:SCOPE_DEV",
                buffer + 4 * quad,
                buffer + 4 * quad + 3,
                quad_offset(chunk * item + quad)
            ));
        }
    };
    out.line(&format!(
        "global_load_dwordx2 v[{other}:{}], v{pairs}, s[70:71] scope:SCOPE_DEV",
        other + 1
    ));
    for chunk in 0..chunks.min(2) {
        issue(out, chunk);
    }
    out.line(&format!("s_wait_loadcnt {:#x}", chunks.min(2) * item));
    out.line(&format!("v_mov_b32 v{top}, 0xff800000"));
    out.line(&format!("v_max_f32 v{top}, v{top}, v{other}"));
    out.line(&format!("v_max_f32 v{top}, v{top}, v{maxv}"));
    for group in 2..groups {
        deep_holds(out, group, &format!(".Ldeep_top{group}"));
        out.line(&format!(
            "v_max_f32 v{top}, v{top}, v{}",
            deep_maximum(group)
        ));
        out.label(&format!(".Ldeep_top{group}"));
    }
    for (into, maximum) in [(factor0, other), (factor1, maxv)] {
        out.line(&format!("v_sub_f32 v{into}, v{maximum}, v{top}"));
        out.line(&format!("v_mul_f32 v{into}, 0x3fb8aa3b, v{into}"));
        out.line(&format!("v_exp_f32 v{into}, v{into}"));
    }
    out.line("s_nop 1");
    out.line(&format!("v_mov_b32 v{t}, v{}", other + 1));
    out.line(&format!("v_mul_f32 v{t}, v{t}, v{factor0}"));
    out.line(&format!("v_fma_f32 v{den}, v{den}, v{factor1}, v{t}"));
    for chunk in 0..chunks {
        let later = if chunk + 1 < chunks { item } else { 0 };
        out.line(&format!("s_wait_loadcnt {later:#x}"));
        let buffer = partial + 4 * item * (chunk % 2);
        for element in 0..4 * item {
            let mine = o + 4 * chunk * item + element;
            let theirs = buffer + element;
            out.line(&format!("v_mul_f32 v{theirs}, v{theirs}, v{factor0}"));
            out.line(&format!(
                "v_fma_f32 v{mine}, v{mine}, v{factor1}, v{theirs}"
            ));
        }
        if chunk + 2 < chunks {
            issue(out, chunk + 2);
        }
    }
    for group in 2..groups {
        let label = format!(".Ldeep_added{group}");
        let (maximum, deep_factor) = (deep_maximum(group), bank + 4);
        out.comment(&format!(
            "the deep walk's workgroup {group} (its units {} onward), added in one rounding where it saw a key of the row",
            group * per_group
        ));
        deep_holds(out, group, &label);
        out.line(&format!("v_sub_f32 v{deep_factor}, v{maximum}, v{top}"));
        out.line(&format!(
            "v_mul_f32 v{deep_factor}, 0x3fb8aa3b, v{deep_factor}"
        ));
        out.line(&format!("v_exp_f32 v{deep_factor}, v{deep_factor}"));
        out.line("s_nop 1");
        out.line(&format!("v_cmp_ne_u32_e32 vcc_lo, v{maximum}, v{negbig}"));
        out.line(&format!("v_cmp_neq_f32_e64 s34, 0, v{}", maximum + 1));
        out.line("s_or_b32 vcc_lo, vcc_lo, s34");
        out.line("s_and_saveexec_b32 s35, vcc_lo");
        out.line(&format!(
            "v_fmac_f32 v{den}, v{}, v{deep_factor}",
            maximum + 1
        ));
        out.line(&format!(
            "v_add_u32 v{lane}, {}, v{address}",
            sums_at + group * per_group * unit_sums
        ));
        for chunk in 0..chunks {
            for quad in 0..item {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{lane}, s[70:71] offset:{} scope:SCOPE_DEV",
                    partial + 4 * quad,
                    partial + 4 * quad + 3,
                    quad_offset(chunk * item + quad)
                ));
            }
            out.line("s_wait_loadcnt 0x0");
            for element in 0..4 * item {
                out.line(&format!(
                    "v_fmac_f32 v{}, v{}, v{deep_factor}",
                    o + 4 * chunk * item + element,
                    partial + element
                ));
            }
        }
        out.line("s_mov_b32 exec_lo, s35");
        out.label(&label);
    }
    out.line(&format!("v_mov_b32 v{maxv}, v{top}"));
    out.line("s_branch .Lsecond_folded");
    out.label(".Lsecond_empty");
    out.comment("workgroup 0's fold (its maximum v{top}, total v{den}, sums in place) against workgroup 1's empty one: the");
    out.comment("same operations as the fold above, the second workgroup's maximum the walk's start and its sums zero");
    out.line(&format!("v_mov_b32 v{other}, v{top}"));
    out.line(&format!("v_mov_b32 v{top}, 0xff800000"));
    out.line(&format!("v_max_f32 v{top}, v{top}, v{other}"));
    out.line(&format!("v_max_f32 v{top}, v{top}, v{negbig}"));
    for (into, maximum) in [(factor0, other), (factor1, negbig)] {
        out.line(&format!("v_sub_f32 v{into}, v{maximum}, v{top}"));
        out.line(&format!("v_mul_f32 v{into}, 0x3fb8aa3b, v{into}"));
        out.line(&format!("v_exp_f32 v{into}, v{into}"));
    }
    out.line("s_nop 1");
    out.line(&format!("v_mul_f32 v{t}, v{den}, v{factor0}"));
    out.line(&format!("v_fma_f32 v{den}, 0, v{factor1}, v{t}"));
    for index in 0..8 * dim_tiles {
        out.line(&format!("v_mul_f32 v{0}, v{0}, v{factor0}", o + index));
        out.line(&format!("v_fma_f32 v{0}, 0, v{factor1}, v{0}", o + index));
    }
    out.line(&format!("v_mov_b32 v{maxv}, v{top}"));
    out.label(".Lsecond_folded");
}

/// The registers [`fold_slots`] works in.
struct SlotRegisters {
    o: usize,
    maxv: usize,
    den: usize,
    /// Thirty-two registers a later workgroup's sums are loaded into, a chunk of eight quads at a time.
    partial: usize,
    /// The lane's address of its sums within a slot, and of its row's maximum and total.
    address: usize,
    pairs: usize,
    /// Two registers the sums' addresses are made in.
    lanes: (usize, usize),
    /// Twelve registers: each workgroup's maximum and total, then each workgroup's factor.
    bank: usize,
    top: usize,
    negbig: usize,
}

/// **The fold of a deep walk's workgroups from their folds set aside** (2026-12-08, [`DeepWalk`]): each workgroup's fold
/// (its units folded as [`walk_fold`] folds a workgroup's pairs) lies in its slot (`slot_sums(g)` past the lane's sums
/// address, `slot_pairs(g)` past its maximum's and total's), and the fold is [`spread_fold`]'s formula over every
/// workgroup in order: the largest maximum, workgroup 0's total and sums scaled to it and rounded, workgroup 1's added in
/// one rounding, then each later workgroup's added in one rounding where it holds a range of the tile (s84 past its first
/// unit, `per_group` units a workgroup) and saw a key of the row. A row whose keys all lie below the depth, whose later
/// workgroups are left out, answers the two workgroups' fold bit for bit.
fn fold_slots(
    out: &mut Source,
    groups: usize,
    per_group: usize,
    slot_sums: &dyn Fn(usize) -> usize,
    slot_pairs: &dyn Fn(usize) -> usize,
    registers: SlotRegisters,
    dim_tiles: usize,
) {
    let SlotRegisters {
        o,
        maxv,
        den,
        partial,
        address,
        pairs,
        lanes: (first_lane, second_lane),
        bank,
        top,
        negbig,
    } = registers;
    assert!((2..=8).contains(&groups) && den == maxv + 1);
    let maximum = |group: usize| bank + 2 * group;
    let factor = |group: usize| bank + 2 * groups + group;
    let quads = 2 * dim_tiles;
    let item = 8;
    assert!(quads.is_multiple_of(item));
    let quad_offset = |quad: usize| 64 * (quad / 2) + 16 * (quad % 2);
    // a workgroup past the first two that holds no range of the tile is skipped
    let holds = |out: &mut Source, group: usize, label: &str| {
        if group >= 2 {
            out.line(&format!("s_cmp_le_u32 s84, {}", group * per_group));
            out.line(&format!("s_cbranch_scc1 {label}"));
        }
    };
    // a row the workgroup saw no key of is left out (s35 the lanes before)
    let saw = |out: &mut Source, group: usize| {
        out.line(&format!(
            "v_cmp_ne_u32_e32 vcc_lo, v{}, v{negbig}",
            maximum(group)
        ));
        out.line(&format!(
            "v_cmp_neq_f32_e64 s34, 0, v{}",
            maximum(group) + 1
        ));
        out.line("s_or_b32 vcc_lo, vcc_lo, s34");
        out.line("s_and_saveexec_b32 s35, vcc_lo");
    };
    out.comment("**the workgroups' fold from their folds set aside**: every maximum and total, then the largest maximum");
    for group in 0..groups {
        holds(out, group, &format!(".Lslot_pair{group}"));
        out.line(&format!(
            "global_load_dwordx2 v[{}:{}], v{pairs}, s[70:71] offset:{} scope:SCOPE_DEV",
            maximum(group),
            maximum(group) + 1,
            slot_pairs(group)
        ));
        if group >= 2 {
            out.label(&format!(".Lslot_pair{group}"));
        }
    }
    out.line("s_wait_loadcnt 0x0");
    out.line(&format!("v_mov_b32 v{top}, 0xff800000"));
    for group in 0..groups {
        holds(out, group, &format!(".Lslot_top{group}"));
        out.line(&format!("v_max_f32 v{top}, v{top}, v{}", maximum(group)));
        if group >= 2 {
            out.label(&format!(".Lslot_top{group}"));
        }
    }
    for group in 0..groups {
        let into = factor(group);
        out.line(&format!("v_sub_f32 v{into}, v{}, v{top}", maximum(group)));
        out.line(&format!("v_mul_f32 v{into}, 0x3fb8aa3b, v{into}"));
        out.line(&format!("v_exp_f32 v{into}, v{into}"));
    }
    out.line("s_nop 1");
    out.comment("the total: workgroup 0's scaled, each later one's added in one rounding");
    out.line(&format!(
        "v_mul_f32 v{den}, v{}, v{}",
        maximum(0) + 1,
        factor(0)
    ));
    out.line(&format!(
        "v_fmac_f32 v{den}, v{}, v{}",
        maximum(1) + 1,
        factor(1)
    ));
    for group in 2..groups {
        holds(out, group, &format!(".Lslot_total{group}"));
        saw(out, group);
        out.line(&format!(
            "v_fmac_f32 v{den}, v{}, v{}",
            maximum(group) + 1,
            factor(group)
        ));
        out.line("s_mov_b32 exec_lo, s35");
        out.label(&format!(".Lslot_total{group}"));
    }
    let load = |out: &mut Source, lane: usize, group: usize, chunk: usize, into: usize| {
        out.line(&format!(
            "v_add_u32 v{lane}, {}, v{address}",
            slot_sums(group)
        ));
        for quad in 0..item {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{lane}, s[70:71] offset:{} scope:SCOPE_DEV",
                into + 4 * quad,
                into + 4 * quad + 3,
                quad_offset(chunk * item + quad)
            ));
        }
    };
    for chunk in 0..quads / item {
        let mine = o + 4 * item * chunk;
        out.comment(&format!("the sums' chunk {chunk}"));
        load(out, first_lane, 0, chunk, mine);
        load(out, second_lane, 1, chunk, partial);
        out.line("s_wait_loadcnt 0x0");
        for element in 0..4 * item {
            out.line(&format!(
                "v_mul_f32 v{0}, v{0}, v{1}",
                mine + element,
                factor(0)
            ));
            out.line(&format!(
                "v_fmac_f32 v{}, v{}, v{}",
                mine + element,
                partial + element,
                factor(1)
            ));
        }
        for group in 2..groups {
            let label = format!(".Lslot_sums{group}_{chunk}");
            holds(out, group, &label);
            load(out, first_lane, group, chunk, partial);
            out.line("s_wait_loadcnt 0x0");
            saw(out, group);
            for element in 0..4 * item {
                out.line(&format!(
                    "v_fmac_f32 v{}, v{}, v{}",
                    mine + element,
                    partial + element,
                    factor(group)
                ));
            }
            out.line("s_mov_b32 exec_lo, s35");
            out.label(&label);
        }
    }
    out.line(&format!("v_mov_b32 v{maxv}, v{top}"));
}

/// The registers [`spread_fold`] works in: the walk's accumulator, maximum and total, and those the walk no longer
/// holds once its workgroup is folded.
struct SpreadRegisters {
    o: usize,
    maxv: usize,
    den: usize,
    /// Sixty-four registers two chunks of eight quads of the other workgroup's sums are loaded into (the query's).
    partial: usize,
    /// The lane's address of its sums.
    address: usize,
    /// The lane's address of its row's maximum and total.
    pairs: usize,
    /// Two registers: the lane's row, then its wave row; then the address the other workgroup's sums are read at and
    /// the counter's.
    row: usize,
    /// Four registers: one the walk's fold left, the top, and an atomic's operand and answer.
    free: usize,
    /// The operand bank and its registers: the other workgroup's maximum and total, the two factors and a total held.
    bank: (usize, usize),
}

/// **The token of this lane's query row, `s21` the tile's first** (into `v{dest}`): the row itself, or with `rows_of`
/// (a head-rows tile of a key head's `group` query heads) the row divided by the group.
fn row_token(out: &mut Source, dest: usize, rows_of: Option<usize>) {
    match rows_of {
        Some(group) => {
            out.line(&format!("v_lshrrev_b32 v{dest}, {}, v2", group.ilog2()));
            out.line(&format!("v_add_u32 v{dest}, s21, v{dest}"));
        }
        None => out.line(&format!("v_add_u32 v{dest}, s21, v2")),
    }
}

/// **This lane's query head past the tile's first, as `stride` units added to `v{dest}`** (`v{scratch}` free): nothing
/// unless `rows_of` names a head-rows tile, whose row `r` is the head `r mod group` past `s20`.
fn row_head(out: &mut Source, dest: usize, scratch: usize, rows_of: Option<usize>, stride: usize) {
    if let Some(group) = rows_of {
        out.line(&format!("v_and_b32 v{scratch}, {}, v2", group - 1));
        out.line(&format!(
            "v_mad_u32_u24 v{dest}, v{scratch}, {stride}, v{dest}"
        ));
    }
}

/// **The fold of a walk spread over two workgroups** ([`Walk::groups`]). The workgroup's first unit (both waves of
/// a split head's pair, each its half) holds the workgroup's fold and arrives on its tile's counter first. The first
/// to arrive stores its rows' unnormalized sums at its wave rows of its workgroup's slot of the spread region, the
/// rows' maxima and totals beside them, releases them at device scope, steps the counter once more and ends. The
/// second waits for that step (the first has arrived, so it is running), acquires the slot, sets the counter back to
/// zero and folds with its own sums where they lie: the larger maximum taken in workgroup order, then workgroup 0's
/// sums scaled to it and workgroup 1's added in one rounding (a workgroup that saw no key of a row adds zero to it),
/// one formula whichever workgroup arrived second; then the division and the store. Only one workgroup's sums cross
/// memory, once each way. A row past its seat's tokens is not published; its lanes read their seat's last row.
fn spread_fold(
    out: &mut Source,
    geometry: Geometry,
    walk: Walk,
    registers: SpreadRegisters,
    (negbig, dim_tiles): (usize, usize),
    head_rows: bool,
) {
    let rows_of = head_rows.then_some(geometry.group);
    let SpreadRegisters {
        o,
        maxv,
        den,
        partial,
        address,
        pairs,
        row,
        free,
        bank: (bank, bank_len),
    } = registers;
    assert_eq!(
        den,
        maxv + 1,
        "the maximum and the total are one pair of registers"
    );
    let groups = walk.all_groups();
    let heads = geometry.heads;
    let stride = geometry.query_stride;
    let [pairs_at, sums_at, _] = gemma4_spread_layout(heads, geometry.head_dim, groups);
    let group_sums = GEMMA4_SPREAD_ROWS * stride * 4;
    let group_pairs = GEMMA4_SPREAD_ROWS * heads * 2 * 8;
    assert_eq!(
        walk.groups, 2,
        "the fold below the depth is the second of two workgroups'"
    );
    // the top is the register [`walk_fold`] leaves its largest maximum in
    let (top, one, old) = (free + 1, free + 2, free + 3);
    // the wave row's register once the addresses are made of it
    let counter = row + 1;
    let quads = 2 * dim_tiles;
    // (the query's registers hold `4 · dim_tiles`: two items in flight fill them, a head of 128's items of four quads)
    let batch = if dim_tiles < 16 { dim_tiles } else { 16 };
    assert!(quads.is_multiple_of(batch));
    // quad q of a lane's sums: the dimension tile q / 2, its first or second four
    let quad_offset = |quad: usize| 64 * (quad / 2) + 16 * (quad % 2);
    // the workgroup's sums at its wave rows of its slot, by the lanes of the seat's rows, the maximum and total once a
    // row (`lane` the address register, the row's token in it on entry)
    let publish = |out: &mut Source, lane: usize| {
        out.line(&format!("s_mul_i32 s75, s68, {group_sums}"));
        out.line(&format!("s_add_u32 s75, s75, {sums_at}"));
        out.line(&format!("s_mul_i32 s76, s68, {group_pairs}"));
        out.line("s_mov_b32 s78, exec_lo");
        out.line(&format!("v_cmp_gt_u32_e32 vcc_lo, s16, v{lane}"));
        out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
        out.line(&format!("v_add_u32 v{lane}, s75, v{address}"));
        for quad in 0..quads {
            out.line(&format!(
                "global_store_dwordx4 v{lane}, v[{}:{}], s[70:71] offset:{} scope:SCOPE_DEV",
                o + 4 * quad,
                o + 4 * quad + 3,
                quad_offset(quad)
            ));
        }
        out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v3");
        out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
        out.line(&format!("v_add_u32 v{lane}, s76, v{pairs}"));
        out.line(&format!(
            "global_store_dwordx2 v{lane}, v[{maxv}:{den}], s[70:71] scope:SCOPE_DEV"
        ));
        out.line("s_mov_b32 exec_lo, s78");
    };
    out.comment("the workgroup's fold scaled its sums to the largest maximum of its units, which it left in the");
    out.comment("top register and not in the maximum's: that is the maximum it publishes");
    out.line(&format!("v_mov_b32 v{maxv}, v{top}"));
    out.comment("**the spread walk's fold**: s66 the seat's first wave row, the lane's wave row (its seat's");
    out.comment("last where the lane's row is past the seat's tokens)");
    out.line("s_load_dword s66, s[0:1], 0x3c");
    out.line("s_waitcnt lgkmcnt(0)");
    row_token(out, row, rows_of);
    out.line("s_sub_u32 s73, s16, 1");
    out.line(&format!("v_min_u32 v{}, s73, v{row}", row + 1));
    out.line(&format!("v_add_u32 v{0}, s66, v{0}", row + 1));
    out.comment("the lane's sums at its wave row: the output's place in the row-major slot");
    out.line(&format!("v_mul_u32_u24 v{address}, {stride}, v{}", row + 1));
    out.line(&format!("v_add_u32 v{address}, s23, v{address}"));
    row_head(out, address, pairs, rows_of, geometry.head_dim);
    out.line(&format!("v_lshlrev_b32 v{pairs}, 3, v3"));
    out.line(&format!("v_add_u32 v{address}, v{pairs}, v{address}"));
    out.line(&format!("v_lshlrev_b32 v{address}, 2, v{address}"));
    out.comment("the row's maximum and total: ((wave row · heads + head) · 2 + half) · 8");
    out.line(&format!(
        "v_mul_u32_u24 v{pairs}, {}, v{}",
        2 * heads,
        row + 1
    ));
    out.line("s_lshl_b32 s77, s20, 1");
    out.line("s_add_u32 s77, s77, s45");
    out.line(&format!("v_add_u32 v{pairs}, s77, v{pairs}"));
    row_head(out, pairs, one, rows_of, 2);
    out.line(&format!("v_lshlrev_b32 v{pairs}, 3, v{pairs}"));
    out.line(&format!("v_add_u32 v{pairs}, {pairs_at}, v{pairs}"));
    out.comment("the tile's counter: ((tile's first wave row · heads + head) · 2 + half) · 4");
    out.line("s_add_u32 s79, s66, s21");
    out.line(&format!("s_mul_i32 s79, s79, {}", 2 * heads));
    out.line("s_add_u32 s79, s79, s77");
    out.line("s_lshl_b32 s79, s79, 2");
    out.line(&format!("v_mov_b32 v{counter}, s79"));
    if walk.deep.is_some() {
        out.comment("**a unit of the deep walk holds a range of the tile** (s84 the units that do): every workgroup that holds");
        out.comment("one publishes its fold, and the last of them folds them all (below)");
        holding_units(out, walk, "s84");
        out.line(&format!("s_cmp_gt_u32 s84, {}", walk.units()));
        out.line("s_cbranch_scc1 .Lspread_deep");
    }
    out.comment("**arrival first**: the first of the two workgroups publishes, the second folds");
    out.line(&format!("v_mov_b32 v{one}, 1"));
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v1");
    out.line("s_mov_b32 s80, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line(&format!(
        "global_atomic_add_u32 v{old}, v{counter}, v{one}, s[70:71] th:TH_ATOMIC_RETURN scope:SCOPE_DEV"
    ));
    out.line("s_wait_loadcnt 0x0");
    out.line("s_mov_b32 exec_lo, s80");
    out.line(&format!("v_readfirstlane_b32 s81, v{old}"));
    out.line("s_cmp_lg_u32 s81, 0");
    out.line("s_cbranch_scc1 .Lspread_second");
    out.comment("the first: its sums at its wave rows of its workgroup's slot, by the lanes of the seat's rows,");
    out.comment("the maximum and total once a row");
    publish(out, row);
    out.comment(
        "published before announced: a release at device scope, then the counter's second step",
    );
    out.line("global_wb scope:SCOPE_DEV");
    out.line("s_wait_storecnt 0x0");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v1");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line(&format!(
        "global_atomic_add_u32 v{counter}, v{one}, s[70:71] scope:SCOPE_DEV"
    ));
    out.line("s_wait_storecnt 0x0");
    out.line("s_endpgm");
    out.label(".Lspread_second");
    out.comment("the second: it waits for the first's announcement (three arrivals' worth: the first's, its own,");
    out.comment("the first's publication); the first has arrived, so it is running and gets there");
    out.line("s_cmp_eq_u32 s81, 2");
    out.line("s_cbranch_scc1 .Lspread_published");
    out.line(&format!("v_mov_b32 v{one}, 0"));
    out.label(".Lspread_wait");
    out.line("s_sleep 1");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line(&format!(
        "global_atomic_add_u32 v{old}, v{counter}, v{one}, s[70:71] th:TH_ATOMIC_RETURN scope:SCOPE_DEV"
    ));
    out.line("s_wait_loadcnt 0x0");
    out.line("s_mov_b32 exec_lo, s80");
    out.line(&format!("v_readfirstlane_b32 s81, v{old}"));
    out.line("s_cmp_lg_u32 s81, 3");
    out.line("s_cbranch_scc1 .Lspread_wait");
    out.label(".Lspread_published");
    out.comment("an acquire at device scope: what the first published, not a cached copy; the counter back to");
    out.comment("zero for the next dispatch, both workgroups have passed it");
    out.line("global_inv scope:SCOPE_DEV");
    out.line("s_wait_loadcnt 0x0");
    out.line(&format!("v_mov_b32 v{one}, 0"));
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line(&format!(
        "global_store_dword v{counter}, v{one}, s[70:71] scope:SCOPE_DEV"
    ));
    out.line("s_mov_b32 exec_lo, s80");
    out.comment("the other workgroup's slot: s75 its sums, s76 its maxima and totals");
    out.line("s_sub_u32 s74, 1, s68");
    out.line(&format!("s_mul_i32 s75, s74, {group_sums}"));
    out.line(&format!("s_add_u32 s75, s75, {sums_at}"));
    out.line(&format!("s_mul_i32 s76, s74, {group_pairs}"));
    out.line(&format!("v_add_u32 v{row}, s75, v{address}"));
    out.line(&format!("v_add_u32 v{pairs}, s76, v{pairs}"));
    let other = bank;
    let (factor0, factor1) = (bank + 2, bank + 3);
    let t = bank + 4;
    assert!(bank_len >= 5);
    // **The fold runs its loads ahead of its sums**: the other's maximum and total, then its sums as items of half a
    // batch of quads (eight, or at a head of 128 four: the partial registers are the query's, four a dimension tile),
    // two in flight in the two halves of the partial registers. The fold is one formula whichever
    // workgroup is second: total and sums `x0 · f0` rounded, then `x1 · f1` added to it in one rounding (a fused
    // multiply-add), `f` each workgroup's factor to the larger maximum, the first's maximum taken first.
    let item = batch / 2;
    assert!(quads.is_multiple_of(item) && 2 * 4 * item <= 4 * dim_tiles);
    let chunks = quads / item;
    let issue = |out: &mut Source, chunk: usize| {
        let buffer = partial + 4 * item * (chunk % 2);
        for quad in 0..item {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{row}, s[70:71] offset:{} scope:SCOPE_DEV",
                buffer + 4 * quad,
                buffer + 4 * quad + 3,
                quad_offset(chunk * item + quad)
            ));
        }
    };
    out.line(&format!(
        "global_load_dwordx2 v[{other}:{}], v{pairs}, s[70:71] scope:SCOPE_DEV",
        other + 1
    ));
    for chunk in 0..chunks.min(2) {
        issue(out, chunk);
    }
    out.line(&format!("s_wait_loadcnt {:#x}", chunks.min(2) * item));
    // the walk's fold left this workgroup's maximum in the top register and in the maximum's
    for own in 0..2 {
        let (first, second) = if own == 0 {
            (maxv, other)
        } else {
            (other, maxv)
        };
        let (first_den, second_den) = if own == 0 {
            (den, other + 1)
        } else {
            (other + 1, den)
        };
        if own == 0 {
            out.line("s_cmp_lg_u32 s68, 0");
            out.line("s_cbranch_scc1 .Lspread_own1");
        } else {
            out.label(".Lspread_own1");
        }
        out.comment(&format!("this workgroup is workgroup {own}"));
        out.line(&format!("v_mov_b32 v{top}, 0xff800000"));
        out.line(&format!("v_max_f32 v{top}, v{top}, v{first}"));
        out.line(&format!("v_max_f32 v{top}, v{top}, v{second}"));
        for (factor, maximum) in [(factor0, first), (factor1, second)] {
            out.line(&format!("v_sub_f32 v{factor}, v{maximum}, v{top}"));
            out.line(&format!("v_mul_f32 v{factor}, 0x3fb8aa3b, v{factor}"));
            out.line(&format!("v_exp_f32 v{factor}, v{factor}"));
        }
        out.line("s_nop 1");
        // x0 · f0 rounded, then x1 · f1 added in one rounding, into the register `into`
        let fold = |out: &mut Source, into: usize, x0: usize, x1: usize| {
            if own == 0 {
                // into holds x0
                debug_assert_eq!(into, x0);
                out.line(&format!("v_mul_f32 v{into}, v{x0}, v{factor0}"));
                out.line(&format!("v_fmac_f32 v{into}, v{x1}, v{factor1}"));
            } else {
                // into holds x1; x0 · f0 is rounded where x0 lies
                debug_assert_eq!(into, x1);
                out.line(&format!("v_mul_f32 v{x0}, v{x0}, v{factor0}"));
                out.line(&format!("v_fma_f32 v{into}, v{x1}, v{factor1}, v{x0}"));
            }
        };
        if own == 0 {
            fold(out, den, first_den, second_den);
        } else {
            out.line(&format!("v_mov_b32 v{t}, v{first_den}"));
            fold(out, den, t, second_den);
        }
        for chunk in 0..chunks {
            // this chunk landed; the next, already issued, may still be in flight
            let later = if chunk + 1 < chunks { item } else { 0 };
            out.line(&format!("s_wait_loadcnt {later:#x}"));
            let buffer = partial + 4 * item * (chunk % 2);
            for element in 0..4 * item {
                let mine = o + 4 * chunk * item + element;
                let theirs = buffer + element;
                if own == 0 {
                    fold(out, mine, mine, theirs);
                } else {
                    fold(out, mine, theirs, mine);
                }
            }
            if chunk + 2 < chunks {
                issue(out, chunk + 2);
            }
        }
        out.line(&format!("v_mov_b32 v{maxv}, v{top}"));
        if own == 0 || walk.deep.is_some() {
            out.line("s_branch .Lspread_folded");
        }
    }
    if let Some(deep) = walk.deep {
        let per_group = walk.pairs;
        out.label(".Lspread_deep");
        out.comment("**past the depth**: this workgroup's fold published, then its arrival; the last of the workgroups that");
        out.comment(
            "hold a range of the tile (s84 over the pairs a workgroup, rounded up) folds them all",
        );
        out.line(&format!("v_mov_b32 v{}, v{row}", row + 2));
        publish(out, row + 2);
        out.line("global_wb scope:SCOPE_DEV");
        out.line("s_wait_storecnt 0x0");
        out.line(&format!("v_mov_b32 v{one}, 1"));
        out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v1");
        out.line("s_mov_b32 s80, exec_lo");
        out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
        out.line(&format!(
            "global_atomic_add_u32 v{old}, v{counter}, v{one}, s[70:71] th:TH_ATOMIC_RETURN scope:SCOPE_DEV"
        ));
        out.line("s_wait_loadcnt 0x0");
        out.line("s_mov_b32 exec_lo, s80");
        out.line(&format!("v_readfirstlane_b32 s81, v{old}"));
        out.line(&format!("s_add_u32 s85, s84, {}", per_group - 1));
        out.line(&format!("s_lshr_b32 s85, s85, {}", per_group.ilog2()));
        out.line("s_sub_u32 s85, s85, 1");
        out.line("s_cmp_eq_u32 s81, s85");
        out.line("s_cbranch_scc1 .Lspread_deep_last");
        out.line("s_endpgm");
        out.label(".Lspread_deep_last");
        out.comment(
            "an acquire at device scope: what every workgroup published; the counter back to zero",
        );
        out.line("global_inv scope:SCOPE_DEV");
        out.line("s_wait_loadcnt 0x0");
        out.line(&format!("v_mov_b32 v{one}, 0"));
        out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v1");
        out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
        out.line(&format!(
            "global_store_dword v{counter}, v{one}, s[70:71] scope:SCOPE_DEV"
        ));
        out.line("s_mov_b32 exec_lo, s80");
        assert!(bank_len >= 3 * (deep.units / per_group).max(4));
        fold_slots(
            out,
            deep.units / per_group,
            per_group,
            &|group| sums_at + group * group_sums,
            &|group| group * group_pairs,
            SlotRegisters {
                o,
                maxv,
                den,
                partial,
                address,
                pairs,
                lanes: (row + 2, row + 3),
                bank,
                top,
                negbig,
            },
            dim_tiles,
        );
    }
    out.label(".Lspread_folded");
}

/// **A Gemma 4 slice's records** (ADR-0049 amendment of 2026-12-12): every row of the tile that is a token of its seat
/// stores, for the 256 columns of its head this wave holds (a full layer's head is its two waves' halves), its
/// unnormalized accumulator and then its maximum and total, as [`grid_records`] lays a record. The records are
/// `[column run][wave row][260]` with `s103` rows a run (the wave's rows): run `s23 / 256`, the wave row the seat's first
/// (its record's `0x3c`) plus the row's place in the seat, so the runs a card of the group merges lie together.
///
/// A head-rows tile's row is its query head `r mod group` past the tile's first column `s23` (`rows_of`: the key head's
/// query heads and a head's columns), so its run is that head's: the record's address is the lane's own.
fn slice_records(
    out: &mut Source,
    (o, maxv, den): (usize, usize, usize),
    (qaddr, tmp, scratch): (usize, usize, usize),
    dim_tiles: usize,
    rows_of: Option<(usize, usize)>,
) {
    assert_eq!(
        den,
        maxv + 1,
        "the maximum and the total are one pair of registers"
    );
    out.comment("a row past the last token of its seat is computed and not stored");
    out.line("s_load_dword s66, s[0:1], 0x3c");
    out.line("s_waitcnt lgkmcnt(0)");
    row_token(out, tmp, rows_of.map(|(group, _)| group));
    out.line(&format!("v_cmp_gt_u32_e32 vcc_lo, s16, v{tmp}"));
    out.line("s_and_saveexec_b32 s33, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    if let Some((group, head_dim)) = rows_of {
        out.comment("record (run, wave row): ((s23 + head · head_dim) / 256 · W + s66 + token) · 260, the row's head its");
        out.comment("own, the lane's eight columns past it");
        out.line(&format!("v_mov_b32 v{qaddr}, s23"));
        row_head(out, qaddr, scratch, Some(group), head_dim);
        out.line(&format!("v_lshrrev_b32 v{qaddr}, 8, v{qaddr}"));
        out.line(&format!("v_mul_lo_u32 v{qaddr}, s103, v{qaddr}"));
        out.line(&format!("v_add3_u32 v{qaddr}, v{qaddr}, s66, v{tmp}"));
        out.line(&format!("v_mul_u32_u24 v{qaddr}, {GRID_RECORD}, v{qaddr}"));
    } else {
        out.comment("record (run, wave row): (s23 / 256 · W + s66 + row) · 260, the lane's eight columns past it");
        out.line("s_lshr_b32 s63, s23, 8");
        out.line("s_mul_i32 s63, s63, s103");
        out.line("s_add_u32 s63, s63, s66");
        out.line(&format!("s_mul_i32 s63, s63, {GRID_RECORD}"));
        out.line(&format!("v_mul_u32_u24 v{qaddr}, {GRID_RECORD}, v{tmp}"));
        out.line(&format!("v_add_u32 v{qaddr}, s63, v{qaddr}"));
    }
    out.line(&format!("v_lshlrev_b32 v{tmp}, 3, v3"));
    out.line(&format!("v_add_u32 v{qaddr}, v{tmp}, v{qaddr}"));
    out.line(&format!("v_lshlrev_b32 v{qaddr}, 2, v{qaddr}"));
    for dimension in 0..dim_tiles {
        out.line(&format!(
            "global_store_dwordx4 v{qaddr}, v[{}:{}], s[4:5] offset:{}",
            o + 8 * dimension,
            o + 8 * dimension + 3,
            64 * dimension
        ));
        out.line(&format!(
            "global_store_dwordx4 v{qaddr}, v[{}:{}], s[4:5] offset:{}",
            o + 8 * dimension + 4,
            o + 8 * dimension + 7,
            64 * dimension + 16
        ));
    }
    out.comment("the row's maximum and total, once: from the first half of the wave");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v3");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line(&format!(
        "global_store_dwordx2 v{qaddr}, v[{maxv}:{den}], s[4:5] offset:{}",
        256 * 4
    ));
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Ldone");
    out.line("s_mov_b32 exec_lo, s33");
    out.line("s_endpgm");
}

/// Elements of one grid record: a query head's 256 accumulator elements, its maximum and total, and
/// two of padding, so a record is a whole number of 16-byte quads (1,040 bytes).
pub const GRID_RECORD: usize = 260;

/// **A grid slice's records** (ADR-0049 slice S24-8): every query row of the tile that is a token
/// of the chunk stores its unnormalized accumulator into its record, then — lanes of the first half
/// of the wave, which hold the row's maximum and total as both halves do — the maximum and the total
/// after it. The records are head-major, `[head][row][260]` with `s16` rows a head, so the heads one
/// card of the key-head group merges are one run of them.
fn grid_records(
    out: &mut Source,
    o: usize,
    maxv: usize,
    den: usize,
    qaddr: usize,
    tmp: usize,
    dim_tiles: usize,
) {
    assert_eq!(
        den,
        maxv + 1,
        "the maximum and the total are one pair of registers"
    );
    out.comment("a row past the last token of the chunk is computed and not stored");
    out.line(&format!("v_add_u32 v{tmp}, s21, v2"));
    out.line(&format!("v_cmp_gt_u32_e32 vcc_lo, s16, v{tmp}"));
    out.line("s_and_saveexec_b32 s33, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    out.comment("record (head, row) of the head-major records: head * (rows * 260) + row * 260");
    out.line(&format!("s_mul_i32 s63, s16, {GRID_RECORD}"));
    out.line("s_mul_i32 s63, s63, s20");
    out.line(&format!("v_mul_u32_u24 v{qaddr}, {GRID_RECORD}, v{tmp}"));
    out.line(&format!("v_add_u32 v{qaddr}, s63, v{qaddr}"));
    out.line(&format!("v_lshlrev_b32 v{tmp}, 3, v3"));
    out.line(&format!("v_add_u32 v{qaddr}, v{tmp}, v{qaddr}"));
    out.line(&format!("v_lshlrev_b32 v{qaddr}, 2, v{qaddr}"));
    for dimension in 0..dim_tiles {
        out.line(&format!(
            "global_store_dwordx4 v{qaddr}, v[{}:{}], s[4:5] offset:{}",
            o + 8 * dimension,
            o + 8 * dimension + 3,
            64 * dimension
        ));
        out.line(&format!(
            "global_store_dwordx4 v{qaddr}, v[{}:{}], s[4:5] offset:{}",
            o + 8 * dimension + 4,
            o + 8 * dimension + 7,
            64 * dimension + 16
        ));
    }
    out.comment("the row's maximum and total, once: from the first half of the wave");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v3");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line(&format!(
        "global_store_dwordx2 v{qaddr}, v[{maxv}:{den}], s[4:5] offset:{}",
        256 * 4
    ));
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Ldone");
    out.line("s_mov_b32 exec_lo, s33");
    out.line("s_endpgm");
}

/// **The splits of a head's key walk, folded** (TF-P02-095 S18): every split publishes its
/// lanes' accumulator, maximum and total into its slot of the region at `DFLASH_SPLIT_ARGUMENT`
/// and announces itself on the head's counter; the split that arrives last folds every split in
/// split order — each total and accumulator scaled by `exp(max - M)` against the largest maximum
/// `M` and summed — resets the counter, and stores the head as the walk alone would. The others
/// end. Each lane folds only the values its own lane published, so the fragment layout is the
/// walk's throughout.
fn split_fold(
    out: &mut Source,
    geometry: Geometry,
    o: usize,
    maxv: usize,
    den: usize,
    dim_tiles: usize,
) {
    let splits = geometry.key_splits;
    let heads = geometry.heads;
    let pairs_at = heads * splits * SPLIT_SLOT;
    let counters_at = pairs_at + heads * splits * SPLIT_PAIR;
    let (address, pair, held, one, old, factor, top) = (144, 145, 150, 146, 147, 148, 149);
    let partial = 152;
    assert!(
        partial + 8 * dim_tiles <= 256,
        "the fold's registers outgrow the file"
    );
    out.label(".Lwalked");
    out.comment("s[48:49] the region, s50 the head's slot among the query tiles' heads, s51 this");
    out.comment("split's slot");
    out.line(&format!(
        "s_load_dwordx2 s[48:49], s[0:1], {DFLASH_SPLIT_ARGUMENT:#x}"
    ));
    out.line(&format!("s_mul_i32 s50, s30, {heads}"));
    out.line("s_add_u32 s50, s50, s20");
    out.line(&format!("s_mul_i32 s51, s50, {splits}"));
    out.line("s_add_u32 s51, s51, s58");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("this split's accumulator, a dimension tile at a time, and its maximum and total");
    out.line(&format!("s_mul_i32 s52, s51, {SPLIT_SLOT}"));
    out.line(&format!("v_lshlrev_b32 v{address}, 5, v1"));
    out.line(&format!("v_add_u32 v{address}, s52, v{address}"));
    for dimension in 0..dim_tiles {
        out.line(&format!(
            "global_store_dwordx4 v{address}, v[{}:{}], s[48:49] scope:SCOPE_DEV",
            o + 8 * dimension,
            o + 8 * dimension + 3
        ));
        out.line(&format!(
            "global_store_dwordx4 v{address}, v[{}:{}], s[48:49] offset:16 scope:SCOPE_DEV",
            o + 8 * dimension + 4,
            o + 8 * dimension + 7
        ));
        out.line(&format!("v_add_u32 v{address}, 1024, v{address}"));
    }
    out.line(&format!("s_mul_i32 s53, s51, {SPLIT_PAIR}"));
    out.line(&format!("s_add_u32 s53, s53, {pairs_at}"));
    out.line(&format!("v_lshlrev_b32 v{pair}, 3, v1"));
    out.line(&format!("v_add_u32 v{pair}, s53, v{pair}"));
    assert_eq!(
        den,
        maxv + 1,
        "the maximum and the total are one pair of registers"
    );
    out.line(&format!(
        "global_store_dwordx2 v{pair}, v[{maxv}:{den}], s[48:49] scope:SCOPE_DEV"
    ));
    out.comment("published before announced: a release at device scope");
    out.line("global_wb scope:SCOPE_DEV");
    out.line("s_wait_storecnt 0x0");
    out.line("s_lshl_b32 s54, s50, 2");
    out.line(&format!("s_add_u32 s54, s54, {counters_at}"));
    out.line(&format!("v_mov_b32 v{address}, s54"));
    out.line(&format!("v_mov_b32 v{one}, 1"));
    out.line("v_cmp_eq_u32 vcc_lo, 0, v1");
    out.line("s_and_saveexec_b32 s55, vcc_lo");
    out.line(&format!(
        "global_atomic_add_u32 v{old}, v{address}, v{one}, s[48:49] th:TH_ATOMIC_RETURN scope:SCOPE_DEV"
    ));
    out.line("s_wait_loadcnt 0x0");
    out.line("s_mov_b32 exec_lo, s55");
    out.comment("an acquire at device scope: what the other splits published, not a cached copy");
    out.line("global_inv scope:SCOPE_DEV");
    out.line(&format!("v_readfirstlane_b32 s53, v{old}"));
    out.line("s_add_u32 s53, s53, 1");
    out.line(&format!("s_cmp_lg_u32 s53, {splits}"));
    out.line("s_cbranch_scc1 .Lsplitend");
    out.comment("the last split: the largest maximum, then every split scaled to it, in order");
    out.line(&format!("s_mul_i32 s52, s50, {}", splits * SPLIT_PAIR));
    out.line(&format!("s_add_u32 s52, s52, {pairs_at}"));
    out.line(&format!("v_lshlrev_b32 v{pair}, 3, v1"));
    out.line(&format!("v_add_u32 v{pair}, s52, v{pair}"));
    out.line(&format!("v_mov_b32 v{top}, 0xff800000"));
    for split in 0..splits {
        out.line(&format!(
            "global_load_dwordx2 v[{held}:{}], v{pair}, s[48:49] offset:{} scope:SCOPE_DEV",
            held + 1,
            split * SPLIT_PAIR
        ));
        out.line("s_wait_loadcnt 0x0");
        out.line(&format!("v_max_f32 v{top}, v{top}, v{held}"));
    }
    out.line(&format!("v_mov_b32 v{den}, 0"));
    for index in 0..8 * dim_tiles {
        out.line(&format!("v_mov_b32 v{}, 0", o + index));
    }
    out.line(&format!("s_mul_i32 s52, s50, {}", splits * SPLIT_SLOT));
    out.line(&format!("v_lshlrev_b32 v{address}, 5, v1"));
    out.line(&format!("v_add_u32 v{address}, s52, v{address}"));
    for split in 0..splits {
        out.line(&format!(
            "global_load_dwordx2 v[{held}:{}], v{pair}, s[48:49] offset:{} scope:SCOPE_DEV",
            held + 1,
            split * SPLIT_PAIR
        ));
        for dimension in 0..dim_tiles {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{address}, s[48:49] scope:SCOPE_DEV",
                partial + 8 * dimension,
                partial + 8 * dimension + 3
            ));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{address}, s[48:49] offset:16 scope:SCOPE_DEV",
                partial + 8 * dimension + 4,
                partial + 8 * dimension + 7
            ));
            out.line(&format!("v_add_u32 v{address}, 1024, v{address}"));
        }
        out.line("s_wait_loadcnt 0x0");
        out.line(&format!("v_sub_f32 v{factor}, v{held}, v{top}"));
        out.line(&format!("v_mul_f32 v{factor}, 0x3fb8aa3b, v{factor}"));
        out.line(&format!("v_exp_f32 v{factor}, v{factor}"));
        out.line("s_nop 1");
        out.line(&format!("v_fmac_f32 v{den}, v{}, v{factor}", held + 1));
        for index in 0..8 * dim_tiles {
            out.line(&format!(
                "v_fmac_f32 v{}, v{}, v{factor}",
                o + index,
                partial + index
            ));
        }
    }
    out.comment("the counter back to zero for the next dispatch: every other split has passed it");
    out.line(&format!("v_mov_b32 v{address}, s54"));
    out.line(&format!("v_mov_b32 v{one}, 0"));
    out.line("v_cmp_eq_u32 vcc_lo, 0, v1");
    out.line("s_and_saveexec_b32 s55, vcc_lo");
    out.line(&format!(
        "global_store_dword v{address}, v{one}, s[48:49] scope:SCOPE_DEV"
    ));
    out.line("s_mov_b32 exec_lo, s55");
    out.line(&format!("v_mov_b32 v{maxv}, v{top}"));
    out.line("s_branch .Lsplitfolded");
    out.label(".Lsplitend");
    out.line("s_endpgm");
    out.label(".Lsplitfolded");
}

#[cfg(test)]
mod tests {
    /// The emitted instructions, comments dropped.
    fn instructions(source: &str) -> Vec<String> {
        source
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with("//"))
            .map(str::to_owned)
            .collect()
    }

    /// **The bidirectional program bounds every query by the chunk's last key, not its own
    /// position** (TF-P02-079 Nemotron review MEDIUM-4, mutant M2): its key loop runs to the tile
    /// holding `first + count` (`s14 + s16`, kept in `s46`), and each key past `s46` is pushed out
    /// with `v_cmp_gt_u32 s46, key`; no key is compared with the query's own index, which is what a
    /// causal mask does. The causal programs keep their per-query compare.
    ///
    /// The card example `llama-bidirectional-ops` checks the answer; this checks, on the CPU, that
    /// the mask is the one a bidirectional encoder needs — a causal mask written into the generator
    /// and the committed program alike passes every other CPU test.
    ///
    /// **Mutation caught:** the causal compare or the causal loop count in the bidirectional
    /// geometry, or the chunk bound taken from anything but `first + count`.
    /// **The all-seats program is the one-seat program behind its prologue** (TF-P02-104 S4): past
    /// the instructions that point the argument block at the workgroup's seat record and cut its
    /// identifier within the seat, every instruction is the one-seat program's, in order, so a seat
    /// computes the bits a dispatch of it alone computes over the same arguments.
    ///
    /// **Mutation caught:** a seat shift other than the workgroups a seat takes, a record stride
    /// other than the host's, the identifier read whole, or any instruction of the body changed.
    /// **Both of Gemma 4's programs publish through one spread region, so each one's counters are zero when it starts
    /// only where neither's maxima or sums lie over them** (a sliding layer's counters inside a full layer's sums read
    /// the sums as arrivals, and a prefix hit's prompt row missed the cold run's).
    ///
    /// **Mutation caught:** the counters placed after either layout's sums or pairs.
    #[test]
    fn gemma4s_spread_layouts_share_their_counters_and_lie_over_none_of_them() {
        use super::{
            GEMMA4_ATTENTION_PROGRAMS, GEMMA4_FULL_WALK_GROUPS, GEMMA4_SLIDING_WALK_GROUPS,
            gemma4_spread_counter_bytes, gemma4_spread_layout, gemma4_spread_region_bytes,
        };
        for heads in [8, 16, 32] {
            for (head_dim, groups) in [
                (512, GEMMA4_FULL_WALK_GROUPS),
                (256, GEMMA4_SLIDING_WALK_GROUPS),
            ] {
                let [pairs_at, sums_at, end] = gemma4_spread_layout(heads, head_dim, groups);
                assert!(
                    gemma4_spread_counter_bytes(heads) <= pairs_at
                        && pairs_at < sums_at
                        && sums_at < end
                );
                assert!(end <= gemma4_spread_region_bytes(heads));
            }
            // the backend sizes a model's region as its heads times one head's
            assert_eq!(
                gemma4_spread_region_bytes(heads),
                heads * gemma4_spread_region_bytes(1)
            );
            // E2B's and E4B's decode programs: the deep walk's workgroups and the spread form's units, past the counters
            for most in [super::GEMMA4_E2B_DEEP_UNITS, super::GEMMA4_DEEP_UNITS] {
                let deep = super::gemma4_decode_deep_region_bytes(heads, most);
                let [pairs_at, _, end] =
                    gemma4_spread_layout(heads, 512, most / super::GEMMA4_FULL_WALK_PAIRS);
                assert!(gemma4_spread_counter_bytes(heads) <= pairs_at && end <= deep);
                let [pairs_at, _, end] = super::gemma4_shared_layout(heads, 512, most);
                assert!(gemma4_spread_counter_bytes(heads) <= pairs_at && end <= deep);
                assert!(gemma4_spread_region_bytes(heads) <= deep);
            }
        }
        for program in GEMMA4_ATTENTION_PROGRAMS {
            let text = super::write_gemma4_attention(program.shape);
            let lines = instructions(&text);
            let at = lines
                .iter()
                .position(|line| line == "s_lshl_b32 s79, s79, 2")
                .expect("the counter's address");
            assert!(
                lines[at + 1].starts_with("v_mov_b32") && lines[at + 1].ends_with(", s79"),
                "a counter's address is its index alone, at the region's start: {}",
                lines[at + 1]
            );
            // the maxima lie past the counters of the program's own heads
            let heads = program.shape.heads;
            let [pairs_at, ..] = gemma4_spread_layout(heads, program.shape.head_dim(), 1);
            assert!(
                text.contains(&format!(", {pairs_at}, v")),
                "{}: the maxima at {pairs_at}",
                program.kernel
            );
        }
    }

    /// **Gemma 4's programs walk a seat's own rows and no further, at every shape of the table** (ADR-0016
    /// amendments of 2026-12-02 and 2026-12-04): a seat's slot is sixteen tiles of the shape's heads, a tile past its
    /// tokens ends, the causal walk stops at the seat's last token (its blocks are mapped that far), a visible `-inf`
    /// score is NaN, the sliding window is the shape's, a query head reads its key head of the shape's group at its
    /// place in the shape's pool row, and the output's row is the heads times the head.
    ///
    /// **Mutation caught:** the slot's shift, the tile's exit, the walk's clamp, the NaN rule, the radius, the group,
    /// the head's width or the pool row changed.
    #[test]
    fn gemma4s_attention_walks_its_seats_rows_and_no_further() {
        for program in super::GEMMA4_ATTENTION_PROGRAMS {
            let shape = program.shape;
            let text = super::write_gemma4_attention(shape);
            let lines = instructions(&text);
            let has = |line: &str| lines.iter().any(|held| held == line);
            // (a full shape of the deep walk spreads over its units' workgroups)
            let groups = shape.geometry().walk.map_or(1, super::Walk::all_groups);
            // a slot the dispatch's shift names (its third argument), each tile's heads its walk's workgroups
            let group = groups - 1;
            assert!(
                has(&format!(
                    "s_load_dword s15, s[0:1], 0x{:x}",
                    super::GEMMA4_SLOT_SHIFT_ARGUMENT
                )) && has("s_bfm_b32 s19, s15, 0")
                    && has("s_and_b32 s19, ttmp9, s19"),
                "{}: a slot the dispatch names",
                program.kernel
            );
            assert!(has("s_lshr_b32 s14, ttmp9, s15"));
            assert!(has(&format!("s_and_b32 s68, s19, {group}")));
            assert!(has(&format!(
                "s_lshr_b32 s30, s19, {}",
                shape.heads.ilog2()
            )));
            assert!(has(&format!("s_and_b32 s20, {}, s19", shape.heads - 1)));
            let exit = lines.windows(3).any(|w| {
                w[0] == "s_cmp_lt_u32 s21, s16"
                    && w[1] == "s_cbranch_scc1 .Lseat_tile"
                    && w[2] == "s_endpgm"
            });
            assert!(exit, "a tile past the seat's tokens ends");
            let clamp = lines.windows(3).any(|w| {
                w[0] == "s_add_u32 s46, s14, s16"
                    && w[1] == "s_sub_u32 s46, s46, 1"
                    && w[2] == "s_min_u32 s25, s25, s46"
            });
            assert!(clamp, "the walk stops at the seat's last token");
            assert_eq!(
                lines
                    .iter()
                    .filter(
                        |line| line.starts_with("v_cmp_class_f32_e64 s") && line.ends_with(", 0x4")
                    )
                    .count(),
                8
            );
            match shape.window {
                Some(window) => {
                    assert!(has(&format!("s_sub_u32 s26, s24, {}", window - 1)));
                }
                None => assert!(
                    !lines
                        .iter()
                        .any(|line| line.starts_with("s_sub_u32 s26, s24, "))
                ),
            }
            // query head h reads key head h / (heads / key_heads), at its head's place in the pool row
            let query_group = shape.heads / shape.key_heads;
            assert!(
                has(&format!("s_lshr_b32 s31, s20, {}", query_group.ilog2())),
                "{}: the key head of {} query heads",
                program.kernel,
                query_group
            );
            assert!(has(&format!("s_mul_i32 s22, s31, {}", shape.head_dim())));
            // a block of sixteen positions of a pool row, its bytes a 64-bit sum (a 12B lane block is 64 KiB, so a
            // 32-bit offset wraps at 65,536 blocks)
            let shift = 4 + shape.kv_row.ilog2() + 1;
            for line in [
                format!("s_lshr_b32 s39, s43, {}", 32 - shift),
                format!("s_lshl_b32 s38, s43, {shift}"),
                "s_addc_u32 s37, s9, s39".to_owned(),
                "s_addc_u32 s39, s11, s39".to_owned(),
            ] {
                assert!(
                    has(&line),
                    "{}: a block of sixteen positions of a pool row of {}",
                    program.kernel,
                    shape.kv_row
                );
            }
            assert!(
                !lines
                    .iter()
                    .any(|line| line.starts_with("s_lshl_b32 s43, s43,")
                        || (line.starts_with("global_load")
                            && (line.contains("s[8:9]") || line.contains("s[10:11]")))),
                "{}: a tile placed by a 32-bit offset",
                program.kernel
            );
            assert!(
                text.contains("_u24 v")
                    && text.contains(&format!(", {}, v", shape.heads * shape.head_dim())),
                "{}: the output's row is the heads times the head",
                program.kernel
            );
        }
        assert_eq!(super::GEMMA4_SEAT_TILES, 16);
    }

    /// **The table's programs are distinct and E2B's and E4B's keep their shapes**: the programs the backend carried
    /// before the table are its first four rows, each at its old figures.
    ///
    /// **Mutation caught:** a row's shape or name changed, or two rows naming one file.
    #[test]
    fn gemma4s_attention_table_holds_every_programs_shape_once() {
        use super::{GEMMA4_ATTENTION_PROGRAMS, Gemma4Attention};
        let rows: Vec<_> = GEMMA4_ATTENTION_PROGRAMS
            .iter()
            .map(|program| (program.shape, program.file))
            .collect();
        for (at, (shape, file)) in rows.iter().enumerate() {
            assert!(
                rows[at + 1..]
                    .iter()
                    .all(|(other, other_file)| other != shape && other_file != file)
            );
        }
        let e = |key_heads, window| Gemma4Attention {
            heads: 8,
            key_heads,
            window,
            kv_row: 512 * key_heads,
        };
        assert_eq!(
            rows[..4],
            [
                (
                    e(1, Some(512)),
                    "gemma4_attention_tiled_sliding_gfx1201_v1.s"
                ),
                (e(1, None), "gemma4_attention_tiled_full_gfx1201_v1.s"),
                (
                    e(2, Some(512)),
                    "gemma4_attention_tiled_sliding_kv2_gfx1201_v1.s"
                ),
                (e(2, None), "gemma4_attention_tiled_full_kv2_gfx1201_v1.s"),
            ]
        );
    }

    #[test]
    fn the_seats_attention_is_the_one_seat_attention_behind_its_prologue() {
        for (heads, seats_text) in [
            (32, super::write_dspine_seats()),
            (16, super::write_dspine_seats_h16()),
            (8, super::write_dspine_seats_h8()),
        ] {
            seats_attention_is_one_seats(heads, &seats_text);
        }
        assert_eq!(1 << super::DSPINE_SEAT_SHIFT, 32 * super::DSPINE_KEY_SPLITS);
        assert_eq!(
            1 << super::dspine_seat_shift(16),
            16 * super::DSPINE_KEY_SPLITS
        );
        assert_eq!(
            1 << super::dspine_seat_shift(8),
            8 * super::DSPINE_KEY_SPLITS
        );
        assert_eq!(super::SEAT_RECORD_BYTES, 64);
    }

    fn seats_attention_is_one_seats(heads: usize, seats_text: &str) {
        let one = instructions(&super::write_dspine_at(heads));
        let seats = instructions(seats_text);
        let shift = super::dspine_seat_shift(heads);
        let prologue = [
            "s_load_dwordx2 s[12:13], s[0:1], 0x0".to_owned(),
            "s_wait_kmcnt 0x0".to_owned(),
            format!("s_lshr_b32 s14, ttmp9, {shift}"),
            "s_lshl_b32 s14, s14, 6".to_owned(),
            "s_add_u32 s0, s12, s14".to_owned(),
            "s_addc_u32 s1, s13, 0".to_owned(),
        ];
        let at = seats
            .windows(prologue.len())
            .position(|window| window == prologue)
            .expect("the seat prologue");
        assert!(
            one[..at] == seats[..at] && !one[..at].iter().any(|line| line.starts_with("s_load")),
            "the prologue stands before the program's first load"
        );
        let body: Vec<String> = seats[..at]
            .iter()
            .chain(&seats[at + prologue.len()..])
            .map(|line| {
                if *line == format!("s_and_b32 s19, ttmp9, {}", (1_u32 << shift) - 1) {
                    "s_mov_b32 s19, ttmp9".to_owned()
                } else {
                    line.clone()
                }
            })
            .collect();
        assert_eq!(unnamed(&body), unnamed(&one), "{heads} heads");
    }

    /// The instructions with the keys' masks by their number: each program takes them where it has registers to spare.
    fn unnamed(lines: &[String]) -> Vec<String> {
        let mut masks: Vec<&str> = Vec::new();
        for line in lines.iter().filter(|line| line.starts_with("v_cmp_")) {
            let written = line.split([' ', ',']).nth(1).unwrap_or_default();
            if written.starts_with('s') && !masks.contains(&written) {
                masks.push(written);
            }
        }
        let named = |word: &str| {
            let at = masks
                .iter()
                .position(|mask| *mask == word.trim_end_matches(','));
            at.map_or_else(|| word.to_owned(), |at| format!("mask{at}"))
        };
        lines
            .iter()
            .map(|line| line.split(' ').map(named).collect::<Vec<_>>().join(" "))
            .collect()
    }

    #[test]
    fn the_bidirectional_program_masks_by_the_chunk_and_never_by_the_query() {
        let bidirectional = instructions(&super::write_llama_bidirectional());
        let chunk_end = bidirectional
            .iter()
            .filter(|line| line.as_str() == "s_add_u32 s46, s14, s16")
            .count();
        assert_eq!(chunk_end, 1, "the chunk's end is first + count, once");
        assert!(
            bidirectional
                .iter()
                .any(|line| line == "s_add_u32 s25, s46, 15"),
            "the key loop runs to the tile holding the chunk's last key"
        );
        let chunk_compares = bidirectional
            .iter()
            .filter(|line| line.starts_with("v_cmp_gt_u32_e64 s") && line.contains(", s46, "))
            .count();
        assert_eq!(
            chunk_compares, 8,
            "each of a lane's eight keys is held to the chunk's end"
        );
        assert!(
            !bidirectional
                .iter()
                .any(|line| line.starts_with("v_cmp_le_u32_e64 s")),
            "a key compared with the query's own index is a causal mask"
        );
        for causal in [super::write_qwen3(), super::write_qwen3_32()] {
            let causal = instructions(&causal);
            assert_eq!(
                causal
                    .iter()
                    .filter(|line| line.starts_with("v_cmp_le_u32_e64 s"))
                    .count(),
                8,
                "a causal program keeps its per-query compare"
            );
            assert!(!causal.iter().any(|line| line.contains("s46")));
        }
    }
}
