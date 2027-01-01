// =============================================================================
// File: program.rs
// Description: Every gfx1201 program this backend builds, in one list, with the geometry each one is dispatched with. Two engines kept two lists and one name meant two different programs in them; `TF-P02-055` step two made it one.
// Example: Program::AttentionDecodeFused.threads()
// =============================================================================

use crate::emitter::{Emitter, EmitterError, NativeModule};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use std::io;

use super::affine::AFFINE_GATHER_THREADS;
use super::chunk::{
    ATTENTION_DECODE_GROUP_SEGMENT, ATTENTION_DECODE_ROWS_SEGMENT, ATTENTION_DECODE_WAVES,
    COPY_THREADS,
};
use super::qwen::{
    GEMM_MXFP4_MICRO_ROWS_PER_GROUP, GEMM_MXFP4_STREAMED_ROWS_PER_GROUP,
    GEMM_Q4_NARROW_WORKGROUP_THREADS, GEMM_Q4_WIDE_WORKGROUP_THREADS,
    GEMM_Q6_NARROW_WORKGROUP_THREADS, GEMM_Q8_WIDE_WORKGROUP_THREADS,
    GEMM_SINGLE_WORKGROUP_THREADS, GEMM_TILED_WORKGROUP_THREADS, GEMV_GROUP_SEGMENT_BYTES,
    SAMPLING_THREADS,
};

/// **The delta rule's group segment** (TF-P02-095 S12): the output normalization's sums, then the
/// register-resident walk's two halves of a token's key and query rows. Bound to `kernel-forge`'s
/// `recurrence::DELTA_RULE_SEGMENT`.
pub const DELTA_RULE_SEGMENT: u32 = 36_928;

/// **The routed feed-forward's router** (ADR-0066): threads of one workgroup, thirty-two experts'
/// sixteen partial sums at a time, and its local memory (the partials, the logits, the selection
/// keys, the ranks, the peak and the exponentials). Bound to `kernel-forge`'s `moe::ROUTE_THREADS`
/// and `moe::ROUTE_GROUP_SEGMENT`.
pub const MOE_ROUTE_THREADS: u16 = 512;
/// Threads of a `MoeRoutePartialsE256` workgroup: four experts' sixteen partial lanes (`kernel-forge`'s
/// `QWEN4_ROUTE_PARTIAL_THREADS`).
pub const MOE_ROUTE_PARTIALS_THREADS: u16 = 64;
/// Threads of a `MoeRoutePartialsE256Rows` workgroup: every expert, four a lane, four lanes an expert's sixteen
/// partials (`kernel-forge`'s `QWEN4_ROUTE_ROWS_THREADS`).
pub const MOE_ROUTE_PARTIALS_ROWS_THREADS: u16 = 256;
pub const MOE_ROUTE_GROUP_SEGMENT: u32 = 5_440;
/// **The routed feed-forward's sort**: one lane an expert, and the experts' tile counts in local
/// memory. Bound to `moe::GROUP_THREADS`.
pub const MOE_GROUP_THREADS: u16 = 64;
pub const MOE_GROUP_GROUP_SEGMENT: u32 = 256;
/// The qwen4exp router's local memory: 257 scored rows (`kernel-forge` `moe::QWEN4_ROUTE_GROUP_SEGMENT`).
pub const MOE_ROUTE_E256_GROUP_SEGMENT: u32 = 21_684;
/// The qwen4exp counting sort: one lane and three counts an expert of 256, a workgroup every `MOE_GROUP_E256_ROWS`
/// rows of a pass (`moe::SORT_ROWS`).
pub const MOE_GROUP_E256_THREADS: u16 = 256;
pub const MOE_GROUP_E256_GROUP_SEGMENT: u32 = 3_072;
pub const MOE_GROUP_E256_ROWS: usize = 32;

/// **The qwen4exp sort's workgroups over a pass of `rows` rows**: one every [`MOE_GROUP_E256_ROWS`] rows, one at least.
#[must_use]
pub const fn moe_group_e256_workgroups(rows: usize) -> u32 {
    let groups = rows.div_ceil(MOE_GROUP_E256_ROWS);
    (if groups == 0 { 1 } else { groups }) as u32
}
/// The qwen4exp indexer's programs (ADR-0068 §9): threads and local memory (`kernel-forge`'s `qsa` constants).
pub const QSA_INDEX_PREP_THREADS: u16 = 128;
pub const QSA_INDEX_PREP_GROUP_SEGMENT: u32 = 2_688;
pub const QSA_INDEX_SCORES_THREADS: u16 = 256;
pub const QSA_INDEX_SCORES_GROUP_SEGMENT: u32 = 0;
pub const QSA_INDEX_SELECT_THREADS: u16 = 1_024;
pub const QSA_INDEX_SELECT_GROUP_SEGMENT: u32 = 4_480;
/// Threads and workgroup-local bytes of `nano_sparse_select`: eight histograms, what its waves tell each other, and the
/// tiles that they read.
pub const NANO_SPARSE_SELECT_THREADS: u16 = 512;
pub const NANO_SPARSE_SELECT_GROUP_SEGMENT: u32 = 17_552;
/// A workgroup of `NanoSparseWeigh` is a row, and its memory a peak and a mass a head and wave.
pub const NANO_SPARSE_WEIGH_THREADS: u16 = 512;
pub const NANO_SPARSE_WEIGH_GROUP_SEGMENT: u32 = 2048;
/// Local memory of `nano_step_visit`, the two residual rows it reads, and of `nano_step_combine`, the sum of a row.
pub const NANO_STEP_VISIT_SEGMENT: u32 = 24_576;
pub const NANO_STEP_COMBINE_SEGMENT: u32 = 3_072;
/// Threads and local memory of `nano_rows_visit`: eight rows of two waves, which tell each other two energies.
pub const NANO_ROWS_VISIT_THREADS: u16 = 512;
pub const NANO_ROWS_VISIT_SEGMENT: u32 = 128;
/// Threads and local memory of `nano_lone_visit` and `nano_lone_combine`, which have many waves a row.
pub const NANO_LONE_VISIT_THREADS: u16 = 768;
pub const NANO_LONE_COMBINE_THREADS: u16 = 192;
pub const NANO_LONE_VISIT_SEGMENT: u32 = 24_592;
pub const NANO_LONE_COMBINE_SEGMENT: u32 = 3_088;
/// Threads of `nano_step_order`, two positions each, and of the embeddings, a column each; and the local memory of
/// `nano_step_gather`, which is one wave.
pub const NANO_STEP_ORDER_THREADS: u16 = 1_024;
pub const NANO_STEP_GATHER_SEGMENT: u32 = 20_480;
pub const NANO_STEP_EMBED_THREADS: u16 = 256;
/// Threads of the `nano_int8` products of `Q8_0` and of every activated one: four waves. Those of `Q8_0` share the codes of
/// sixty-four tokens in local memory, over two spans of 128 columns, and the others the largest value of each token.
pub const NANO_STAGED_THREADS: u16 = 128;
pub const NANO_STAGED_SEGMENT: u32 = 16_896;
pub const NANO_LARGEST_SEGMENT: u32 = 2_048;
/// Matrix rows of a wave of `NanoBf16Product`, and of a workgroup of `NanoBf16Grouped`, which has as many token rows.
pub const NANO_BF16_ROWS: usize = 128;
/// Threads of `NanoBf16Grouped`, and its local memory, where the four waves share the rounded token rows of two spans of 32
/// columns.
pub const NANO_BF16_THREADS: u16 = 128;
pub const NANO_BF16_SEGMENT: u32 = 16_384;
/// Matrix rows of a workgroup of `NanoBf16Expert`, its threads, and its local memory, where the eight waves share the token rows of
/// two spans of 128 columns.
pub const NANO_BF16_EXPERT_ROWS: usize = 256;
pub const NANO_BF16_EXPERT_THREADS: u16 = 256;
pub const NANO_BF16_EXPERT_SEGMENT: u32 = 32_768;
/// Of the products that read live columns: the local memory of a wave, where the places of a record's neurons lie, the bytes
/// of a record's list, and those of a matrix's codes, behind which its scales lie.
pub const NANO_LIVE_SEGMENT: u32 = 4_096;
/// Local memory of a wave of the experts' up product of a step: its matrix rows as they are stored.
pub const NANO_PICKED_SEGMENT: u32 = 13_056;
pub const NANO_LIVE_LIST: usize = 4_224;
pub const NANO_LIVE_SCALES: usize = 1_572_864;
/// Bytes of the table of the `nano_int8` products of the `IQ1`, `IQ2` and `IQ3` types, which each of their waves keeps in
/// local memory.
pub const NANO_INT8_TABLE_BYTES: u32 = 4_096;
/// Bytes of the table of `nano_grid_product` and `nano_book_product`, which each of their waves keeps in local memory.
pub const NANO_GRID_TABLE_BYTES: u32 = 4_096;
/// The most complete blocks a row's selection ranks (a word of 32 a thread): a window of 131,072 positions.
pub const QSA_SELECT_MOST_BLOCKS: u32 = 32_768;
/// **The gather into the half-precision tile and the combine**: `PrefillHalf`'s workgroup, and two
/// hundred and fifty-six columns of one row. Bound to `moe::GATHER_HALF_THREADS` and
/// `moe::COMBINE_THREADS`.
pub const MOE_GATHER_THREADS: u16 = 256;
pub const MOE_COMBINE_THREADS: u16 = 256;

/// **Bytes one dispatch's arguments occupy in the arena, wide enough for every program.**
///
/// It was a hundred and twenty-eight in the dense engine, sized for the widest program *that*
/// engine dispatched, and two hundred and fifty-six in the recurrence one, sized for the widest
/// program *that* one did. Two numbers for one fact, and the smaller was already too small for the
/// merged list: `delta_rule` takes a `dwordx4` at offset a hundred and twenty and needs a hundred
/// and thirty-six, so one plan builder emitting it into the dense arena would have it reading over
/// its neighbour's block.
///
/// `the_argument_block_covers_every_program` derives what this has to be from the sources rather
/// than from anyone's memory of them. Widening it was measured on `bielik-7b` and costs nothing:
/// 107.82 tokens a second at a hundred and twenty-eight, 107.90 at a hundred and ninety-two.
pub const KERNARG_BLOCK: usize = 192;

/// **The local memory of the routed experts' fused one-row gate and up** (`Q4GemmF16ExpertsGluT1`): the gate's
/// eight sums and the walk's four pointers a lane of its two waves, a dword apart by 256 bytes.
pub const Q4_EXPERTS_GLU_GROUP_SEGMENT: u32 = 3_072;

/// **The local memory of the routed experts' gate and up at the sixteen-token tile** (`Q4GemmF16ExpertsGlu`): the
/// same a lane of its two waves at its two row tiles.
pub const Q4_EXPERTS_GLU_TILE_GROUP_SEGMENT: u32 = 5_632;

/// **The persistent program's local memory** (`kernel-forge`'s `phases::GROUP_SEGMENT`): eight pairs of waves' share of
/// the expert GLU's spill, which also holds the router's whole segment.
pub const PHASES_GROUP_SEGMENT: u32 = 8 * Q4_EXPERTS_GLU_GROUP_SEGMENT;
const _: () = assert!(PHASES_GROUP_SEGMENT >= MOE_ROUTE_E256_GROUP_SEGMENT);
const _: () = assert!(PHASES_GROUP_SEGMENT >= super::stream::STREAM_NORM_SEGMENT);

/// **Bytes one program's code object is given in the shared buffer.**
///
/// A slot rather than a packed offset: `Program::index` is the slot, so a program's descriptor is
/// where its index says and nowhere else. It sat in the dense engine while the recurrence one
/// packed its modules end to end and kept the order in a hand-written array — which is how the two
/// orders came apart the moment there was one list. `TF-P02-055` step two.
///
/// **Nine pages, the emitter's image.** It was sixteen
/// pages, a slot twice what any image needs, until TF-P02-068 phase C item 3 added five programs
/// and the buffer below would have grown with them; see [`CODE_BYTES`] for why it must not.
pub const MODULE_BYTES: u64 = 36_864;

/// **The one device buffer every program of the list is emitted into**: a module slot each. What
/// [`load_every_program`] allocates and what a working-set prediction counts (ADR-0039).
///
/// **A fixed size, not `MODULE_BYTES * Program::COUNT`.** It was that product, so every program
/// added to the list moved every engine's working set — the `working=` figure of every placement
/// line, and under a budget the pool fitted after it — for models that never dispatch the new
/// program. The accepted Gemma profile used a four-MiB buffer, 113 programs at nine pages a slot;
/// the Quark MXFP4 profile's ten programs (TF-P02-095) took the list past it, so it was five MiB,
/// 142 programs; the FP8 cache's two prompt attentions (TF-P02-095 S23) made it 144 programs in
/// eighty-one 64 KiB granules, and the one-key-head share programs of a tensor-parallel group
/// (ADR-0049 S24-7: three prompt attentions and two appends) 149 in eighty-four, and the dense
/// engine's share programs (ADR-0049 S24-7b: prompt, fused decode and verify-row attentions at four,
/// eight, twelve and sixteen heads, two appends and a rotary) 164 in ninety-three, and the
/// tensor-parallel grid's slice programs (ADR-0049 S24-8: a decode scan, three prompt attentions and
/// the slices' merge) 169 in ninety-six, and the two-shot exchange's list copy (ADR-0049 S24-9) 170
/// in the same ninety-six, and the decode batch's 48- and 64-token MXFP4 products (TF-P02-101)
/// 172 in ninety-seven, and the streamed gated product of 64 tokens (TF-P02-131) 173 in
/// ninety-eight, and the half-precision delta rule 174 in the same ninety-eight, and the IMROPE
/// rotary (ADR-0065 S4a-2) 175 in ninety-nine, and the two prompt attentions of Qwen3.5's small hybrids
/// (TF-P02-104) 178 in a hundred and one, and the routed engine's prompt attention and cache append
/// at a row of 2,048 (ADR-0066) 181 in a hundred and two, and its decode and verify-row readers 183
/// in a hundred and three, and its routed feed-forward's six programs (the router, the sort, the
/// gather, the two expert products and the combine) 189 in a hundred and seven, and lever B's two
/// shared verify attentions (TF-P02-104) 192 in a hundred and eight, and the dispatch levers' gate
/// with its MXFP4 half form and head preparation with its FP8 append (TF-P02-104) 194 in a hundred
/// and ten, and the chained greedy step's prologue (ABI 44 group 41) 195 in the same hundred
/// and ten, and the DSpine drafter's block attention and code bridge's three row programs
/// (TF-P02-104 S3) 199 in a hundred and twelve, and its head's candidate resolve (TF-P02-104 S4) 200 in a
/// hundred and thirteen, and its rotary of every seat's rows at their own positions 201 in a hundred and
/// fourteen, and its block attention over every seat 202 in a hundred and fifteen, and that attention over
/// a rank's 16 and 8 heads and the split drafter's exchange sum 205 in a hundred and sixteen, and the three W4A8
/// decode and verify product prototypes (TF-P02-104 S2-3) 208 in a hundred and seventeen, and the
/// decode-activation FP8 option's per-token quantization (TF-P02-104) 209 in a hundred and eighteen, and its
/// gated activation's E4M3 form (TF-P02-104 S2-2) 210 in a hundred and nineteen, and the sampled pick (ABI 45) 211 in
/// the same hundred and nineteen, and the speculative pick (ABI 46) 212 in a hundred and twenty, and lever B's
/// shared verify attentions of five and six waves (TF-P02-104) 215 in a hundred and twenty-one, and the rerank over a
/// `Q6_K` head (TF-P02-104, DSpine over a quantized head) 216 in a hundred and twenty-two, and the FP8 W8A8 product's
/// activation quantizer and its four product shapes (TF-P02-139, resident code 199) 221 in a hundred and twenty-five,
/// and a tensor group's FP8 token maxima (TF-P02-139) 222 in the same, and the NVFP4 prompt product with the shared
/// unpack (TF-P02-139) 223 in a hundred and twenty-six, and the dense engine's FP8 append (ADR-0050 amendment of
/// 2026-11-27) 224 in the same, and its FP8 prompt attention 225 in a hundred and twenty-seven, and its FP8
/// fused decode attention and its rows reader 227 in a hundred and twenty-eight, and the sixteen programs of a
/// tensor group's shares over that cache (the append, the prompt attention, the fused step and the rows reader
/// at one to four key heads) 243 in a hundred and thirty-seven, and the three `Q4_0` and three `F16` products (Gemma 4)
/// 249 in a hundred and forty-one, and the lone decode row's two `Q4_K` products (plan role 23) 251 in a hundred and
/// forty-two, and Gemma 4 31B's DFlash drafter's sliding and full block attentions over every seat 253 in a
/// hundred and forty-three, and the `Q4_0` prompt product on the eight-bit matrix instruction (Gemma 4 31B's FP8
/// prompt mode, ADR-0016 amendment of 2026-12-07) 255 in a hundred and forty-four, and the qwen4exp model's prompt
/// attention, router, sort and four stream programs (ADR-0068, schedule class 5) 262 in a hundred and forty-eight, and
/// its recurrence's sigmoid output gate (two norms and the delta rule) 265 in a hundred and fifty, and its sparse
/// attention's indexer (prep, scores and selection) 268 in a hundred and fifty-two, and the decode reader and the append
/// of its cache (key blocks of seventeen rows) 271 in a hundred and fifty-four, and the prompt's delta rule over split
/// bfloat16 halves (ADR-0050 amendment of 2026-12-10) 274 in a hundred and fifty-five, and its sparse prompt attention's
/// head rows (a wave a key head's query heads over two tokens, ADR-0068 §9) 276 in a hundred and fifty-six, and an MLX
/// release's FP8 prompt product (Gemma 4 31B, 2026-12-11) 277 in the same, and the 4- and 8-bit affine column forms
/// (2026-12-11) 279 in a hundred and fifty-seven, and the routed engine's share programs of four and eight key heads
/// (prompt, decode and verify readers) and the column copy (OLMoE's split cache on a tensor group) 286 in a hundred
/// and sixty-one, and both prompt attentions, its decode reader and its append over one rank's key head of a routed
/// stream's tensor group (ADR-0049 amendment of 2026-12-11) 290 in a hundred and sixty-four, and a pair rank's share of
/// Gemma 4 31B's DFlash drafter's two block attentions (thirty-two heads over four, the drafter split by key heads)
/// 292 in a hundred and sixty-five, and a tensor group's in-kernel handoff over uncached flags
/// (`tenta_tensor_parallel::flags`) 293 in the same, and a pair's and a group of four's card of Qwen3-Reranker 4B's
/// prompt attention (its cache split by key heads) 295 in a hundred and sixty-six, and a card's key head of Qwen3.5's
/// small hybrids on a tensor group (four heads of 256 over one) 296 in a hundred and sixty-seven, and a pair rank's share
/// of Qwen4-35B-A3B's DFlash 2 drafter's block attention (eight heads over one, the drafter split by key heads) 297 in a
/// hundred and sixty-eight, and the `F16` product's 128-token tile (2026-12-16) 298 in the same, and the `Q4_0`
/// product's 128-token tile (2026-12-16) 299 in a hundred and sixty-nine, and the mask of the words a draft never
/// proposes (ADR-0016 amendment of 2026-12-16) 300 in the same, and Gemma 4 12B's DFlash drafter's two block attentions
/// and a pair rank's share of them (the same amendment) 304 in a hundred and seventy-one, and the persistent-kernel
/// road's stage 0 probe (a diagnostic's, 2026-12-17) 305 in a hundred and seventy-two, and VoxCPM2's element operations and
/// its two attentions (ADR-0071, 2026-12-18) 315 in a hundred and seventy-eight, and Qwen4-35B-A3B's router partials for
/// a prompt pass's rows (2026-12-18) 317 in a hundred and seventy-nine, and the persistent program's stage 2 bodies and
/// its load-only prefetch (TF-P02-140, 2026-12-19) 324 in a hundred and eighty-three, and VoxCPM2's `Q4_K` step
/// products (ADR-0071 amendment of 2026-12-18) 327 in a hundred and eighty-four, and Muse Glimmer's per-token INT8
/// quantizer and products (ADR-0050 amendment of 2026-12-19) 332 in a hundred and eighty-seven, and Muse Glimmer's DFlash 2
/// drafter's attention, whole and a pair rank's (ADR-0016 amendment of 2026-12-19), 334 in a hundred and eighty-eight.
/// Compact `Q4_K` products, NemoChonk Nano's programs (TF-P02-142) and the 48-token products brought it to 444 in two
/// hundred and fifty by 2026-12-31, which was all those had room for. Nano's two BF16 products by 128 token rows (`NanoBf16Grouped`
/// and its activated form, 2027-01-01) made it 446 in two hundred and fifty-one, and the two for its
/// experts (`NanoBf16Expert` and its activated form, the same day) 448 in two hundred and fifty-two, which they fill: 16,515,072 bytes.
/// Allocation and
/// placement both read this constant, so every AMD load is priced with it, whatever its model; [`load_every_program`] refuses a list that outgrows it rather
/// than writing past its end.
pub const CODE_BYTES: u64 = 252 * 65_536; // 448 slots, the last four for Nano's BF16 products by groups.

const _: () = assert!(
    MODULE_BYTES * Program::COUNT as u64 <= CODE_BYTES,
    "the program list has outgrown the code buffer"
);
const _: () = assert!(
    MODULE_BYTES.is_multiple_of(4_096),
    "a slot starts on a page"
);
const _: () = assert!(
    crate::emitter::IMAGE_BYTES as u64 <= MODULE_BYTES,
    "a slot holds one emitted image"
);

/// **Emits every program of the one list into one device buffer, and answers where each descriptor
/// landed.**
///
/// Written 2026-09-05 for `TF-P02-055` step five. This loop stood **twice**, character for
/// character apart from the name of its loop variable: once in `NativePrefillEngine::open_with_cache`
/// and once in `DispatchRunner::open`. Two encodings of one rule — *a module goes at
/// `MODULE_BYTES * index` and its descriptor is read from that base plus the module's own offset* —
/// and the card's own step two records what happens when two such encodings drift: the descriptor
/// array and the dispatch disagreed about which slot a program owned, and the first dispatch
/// refused on alignment.
///
/// The two engines differ in what they allocate **around** this — the mixed one reads two
/// diagnostic environment variables, the dense one checks its widths first — and neither of those
/// belongs to the loading. What belongs to the loading is here, once.
pub fn load_every_program(
    context: &NativeContext,
) -> io::Result<(MemoryBuffer, [u64; Program::COUNT])> {
    let mut code = MemoryBuffer::allocate(context, CODE_BYTES, MemoryKind::DeviceCode)?;
    code.zero()?;
    let mut descriptor_vas = [0_u64; Program::COUNT];
    for program in Program::ALL {
        let module = program
            .build(Emitter::gfx1201())
            .map_err(|error| io::Error::other(format!("{program:?} emission failed: {error:?}")))?;
        module.validate().map_err(|error| {
            io::Error::other(format!("{program:?} validation failed: {error:?}"))
        })?;
        if module.image.len() as u64 > MODULE_BYTES {
            return Err(io::Error::other(format!(
                "{program:?} is a {}-byte image and a slot holds {MODULE_BYTES}",
                module.image.len()
            )));
        }
        let base = MODULE_BYTES * program.index() as u64;
        code.write(base as usize, &module.image)?;
        descriptor_vas[program.index()] = code.va() + base + module.descriptor_offset;
    }
    Ok((code, descriptor_vas))
}

/// **Argument blocks the arena holds, which is the longest plan one submission may carry.**
///
/// One number, in one place, since `TF-P02-055` step five: both engines declared `4_096` and each
/// sized its own arena by its own copy. They are the same fact — how many dispatches a plan may
/// hold before its argument blocks would run past the buffer — and nothing tied the two together.
pub const MAX_DISPATCHES: usize = 4_096;

/// **One dispatch, described the way both engines describe one.**
///
/// A program, how many workgroups of it, whether it waits, and the argument words it reads. Nothing
/// resolved: the descriptor address, the workgroup width and the group segment all come from
/// [`Program`] at submission, and the argument block is written then too. That is what makes a
/// dispatch something a plan builder can *return* rather than something it has to stage into an
/// engine it belongs to — which is the whole of why the two builders could not share a line.
///
/// It was two records with different fields until `TF-P02-055` step five. The dense engine carried
/// a resolved descriptor address, a thread count and a group segment — three fields derivable from
/// the program, back when the program was not in the record — and called the ordering bit
/// `barrier`. The recurrence engine carried the program and called the bit `independent`, the same
/// bit with the opposite sense. Two spellings of one thing is how two engines stay two.
#[derive(Clone)]
pub struct Dispatch {
    pub program: Program,
    /// How many workgroups of it. The width of one is [`Program::threads`].
    pub workgroups: u32,
    /// **Whether this dispatch waits for the one in front of it.**
    ///
    /// Clearing it lets a dispatch start while its neighbour is still running, which is correct
    /// only when it reads nothing an unfinished predecessor writes. The fence still orders the
    /// caches, so this changes when work starts and not what it sees.
    pub barrier: bool,
    /// Byte offset and value of every argument word the program reads.
    pub arguments: Vec<(usize, u64)>,
}

/// **How many entries past a row's last mapped block AMD's attention reads in a block table** (the bound
/// `tenta_cache::BlockTable::SLACK_ENTRIES` holds every backend to): one. The plain flash attention
/// (`attention_flash_gfx1201_v1.s`, kernel-forge `attention_flash.rs`, the bottom of its key loop) computes the next
/// tile's block `s26 >> LOGKVBLOCK` and loads its entry before it tests `s27 < s25`, so its last turn reads the entry
/// at `needed`, one past the blocks it walked, into address registers no load uses. The wide attention a seat's tile
/// walks (`attention_flash_wide.rs`, Gemma 4's tiled programs among them) counts its key tiles from the tile's last
/// query, which a chunk's last tile may hold past the seat's last token, so it reaches at most the same entry. The
/// others read none past: the FP8 prompt attention clamps its tiles to the chunk's last position
/// (`attention_flash_fp8.rs`, held by `the_walk_stops_at_the_chunk_s_last_block`), the FP8-cache attention clamps the
/// same, the decode rows clamp a partial turn's second bank to the last position (`attention_decode_rows.rs`, `s_min_u32
/// s58, ..., s61`), the verify rows walk positions below each row's reach (`attention_wide_rows.rs`), and the int4 and
/// fused decode look an entry up only for a run that starts below the row's length.
pub const TABLE_ENTRIES_READ_PAST: usize = 1;

// **Held to the shared table's bound in every build** (ADR-0069's one table): a kernel that reads further past a row
// than the table's slack fails to compile here, not on a card.
const _: () = assert!(
    tenta_cache::capacity::BlockTable::SLACK_ENTRIES
        .checked_sub(TABLE_ENTRIES_READ_PAST)
        .is_some(),
    "AMD's attention reads past a row further than the block table's slack"
);

/// **Every program this backend builds, and the geometry it is dispatched with.**
///
/// One list. There were two — `Stage` in the dense engine and `QwenOp` in the recurrence one — and
/// they overlapped in seven programs, disagreed about the name of an eighth, and used one name for
/// two *different* programs twice: `GemvQ4` meant `q4_gemv_wave32` in one and `q4_gemv_f16` in the
/// other, and `GemvQ4C2` likewise. A plan builder that wanted the other engine's better-shaped
/// program for a layer had no way to name it.
///
/// **A variant is named after the program it builds**, in the emitter's own words, and
/// `every_variant_is_named_after_its_program` is what keeps that true. It is not a style rule: it
/// is the only naming under which one name cannot come to mean two programs again.
///
/// The geometry travels here with the program because it is a property of the program — how many
/// threads its workgroup has and how much local memory it declares — and not of the caller. Three
/// times now a caller has written its own copy of one of these numbers and the two have drifted:
/// `TF-P02-053` in `gemm_stage`, and twice in `TF-P02-055`.
/// **Not `#[non_exhaustive]`, deliberately.** Every match over this list in this workspace is
/// exhaustive and carries no wildcard arm, which is what makes adding a program a decision rather
/// than a silent default: `weight_bytes` accounted for no bytes at all under a `_ => return 0`, and
/// the two geometry tables dispatched a program nobody had shaped under a `_ => 256`. Sealing the
/// enum would put those wildcards back by force.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Program {
    /// The batched root-mean-square normalization: a row a workgroup, the residual folded in.
    RmsBatched,
    /// The continuation's normalization, which stages a whole row for the pass behind it.
    RmsSum,
    /// One wave quantizes one activation row into the tile the Q8 products read.
    Q8Quantize,
    /// The prompt attention on the matrix unit: one wave owns a sixteen-query tile of a head.
    AttentionFlash,
    /// The same over a four-bit integer key cache, widened into the operand in registers.
    AttentionFlashInt4Keys,
    /// The same again with the value stream in eight-bit floats.
    AttentionFlashInt4KeysFp8Values,
    /// The dense engine's prompt attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): E4M3
    /// keys under a power-of-two scale a position and key head, plain E4M3 values.
    AttentionFlashFp8KeysFp8Values,
    /// One card's share of a dense tensor-parallel group's prompt attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionFlashFp8KeysFp8Values` at 4 heads of 128 over 1 key heads.
    AttentionFlashFp8KeysFp8ValuesH4,
    /// One card's share of a dense tensor-parallel group's prompt attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionFlashFp8KeysFp8Values` at 8 heads of 128 over 2 key heads.
    AttentionFlashFp8KeysFp8ValuesH8,
    /// One card's share of a dense tensor-parallel group's prompt attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionFlashFp8KeysFp8Values` at 12 heads of 128 over 3 key heads.
    AttentionFlashFp8KeysFp8ValuesH12,
    /// One card's share of a dense tensor-parallel group's prompt attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionFlashFp8KeysFp8Values` at 16 heads of 128 over 4 key heads.
    AttentionFlashFp8KeysFp8ValuesH16,
    /// The continuation attention, as its own dispatch.
    AttentionDecode,
    /// The same, with the rotary and the cache append folded in: three dispatches become one.
    AttentionDecodeFused,
    /// The dense engine's fused decode attention over its FP8 cache (ADR-0050 amendment of 2026-11-27):
    /// `AttentionDecodeFused`'s arguments, both streams read and appended as E4M3 codes.
    AttentionDecodeFusedFp8,
    /// One card's share of a dense tensor-parallel group's fused decode attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeFusedFp8` at 4 heads of 128 over 1 key heads.
    AttentionDecodeFusedFp8H4,
    /// One card's share of a dense tensor-parallel group's fused decode attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeFusedFp8` at 8 heads of 128 over 2 key heads.
    AttentionDecodeFusedFp8H8,
    /// One card's share of a dense tensor-parallel group's fused decode attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeFusedFp8` at 12 heads of 128 over 3 key heads.
    AttentionDecodeFusedFp8H12,
    /// One card's share of a dense tensor-parallel group's fused decode attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeFusedFp8` at 16 heads of 128 over 4 key heads.
    AttentionDecodeFusedFp8H16,
    /// **A seat's run of rows over its cache in one workgroup** (TF-P02-021): the verify pass's
    /// attention, each row the fused program's arithmetic, each bank of the cache read once a run.
    AttentionDecodeRows,
    /// The same over the dense engine's FP8 cache (ADR-0050 amendment of 2026-11-27): each row the
    /// fused FP8 program's arithmetic.
    AttentionDecodeRowsFp8,
    /// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeRowsFp8` at 4 heads of 128 over 1 key heads.
    AttentionDecodeRowsFp8H4,
    /// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeRowsFp8` at 8 heads of 128 over 2 key heads.
    AttentionDecodeRowsFp8H8,
    /// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeRowsFp8` at 12 heads of 128 over 3 key heads.
    AttentionDecodeRowsFp8H12,
    /// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeRowsFp8` at 16 heads of 128 over 4 key heads.
    AttentionDecodeRowsFp8H16,
    /// **The hybrid engine's twin** (TF-P02-021): the wide attention over a seat's run of rows,
    /// each position of the seat's cache read once a run.
    AttentionWideRows,
    /// The same again over a four-bit integer key cache: the same three stages folded in, the key
    /// read and appended in nibbles under a block scale, the value left in half precision.
    AttentionDecodeInt4Keys,
    /// The same again with the value stream in eight-bit floats.
    AttentionDecodeInt4KeysFp8Values,
    /// A float activation narrowed into the half-precision tile the matrix products read.
    PrefillHalf,
    /// The wide Q4_K matrix product.
    Q4GemmF16,
    /// The Q4_K product over the first 48 tokens of its 64-token tile: a decode step of 33 to 48 rows.
    Q4GemmF16T48,
    /// The wide Q4_0 matrix product (Gemma 4): the Q4_K program body over the file's 18-byte blocks.
    Q40GemmF16,
    /// The Q4_0 product over the first 48 tokens of its 64-token tile: a decode step of 33 to 48 rows.
    Q40GemmF16T48,
    /// The Q4_0 product at a 128-token tile (Gemma 4), its operands staged through local memory.
    Q40GemmF16T128,
    /// The wide Q6_K matrix product.
    Q6GemmF16,
    /// The Q6_K product over the first 48 tokens of its 64-token tile: a decode step of 33 to 48 rows.
    Q6GemmF16T48,
    /// The same product over a thirty-two token tile.
    Q4GemmF16T32,
    /// The Q4_0 product over a thirty-two token tile.
    Q40GemmF16T32,
    /// The same product over a thirty-two token tile.
    Q6GemmF16T32,
    /// The sixteen-token tile, which splits its contraction across the group's waves.
    Q4GemmF16T16,
    /// The Q4_0 product over a sixteen token tile.
    Q40GemmF16T16,
    /// The Q4_0 product of a one-row pass, over token zero of the sixteen-token tile (the same bits as its column).
    Q40GemmF16T1c,
    /// **The Q4_K product of a lone decode row over its flat half row** (plan role 23, ADR-0050 amendment of
    /// 2026-12-07): one wave a row in a fixed `f32` order, not the tile's bits.
    Q4LoneRow,
    /// The lone decode row's Q4_K product over token zero of the sixteen-token half tile (the same bits as
    /// [`Self::Q4LoneRow`] over the same values).
    Q4LoneRowC,
    /// The sixteen-token tile of the Q6_K product.
    Q6GemmF16T16,
    /// The rotary over a whole chunk of positions.
    RotaryBatched,
    /// The same rotary writing half precision.
    RotaryHalf,
    /// The same turn over a four-bit key row, which quantizes the block again.
    RotaryInt4,
    /// The write that puts a chunk's keys and values into the cache, through the block table.
    KvAppendBatched,
    /// The same append with the key written in four bits, into the row the resident cache holds.
    KvAppendBatchedInt4Keys,
    /// The same again with the value stream in eight-bit floats.
    KvAppendBatchedInt4KeysFp8Values,
    /// The gated activation written straight into the Q8 tile.
    GatedSiluQ8,
    /// An elementwise sum, which is how the dense path carries a residual.
    F32Add,
    /// The embedding lookup.
    EmbedGather,
    /// The peak of a distribution, folded across the waves of its workgroup.
    F32Argmax,
    /// The Q4_K matrix-vector product a continuation runs, a wave to a row.
    Q4GemvWave32,
    /// The Q6_K matrix-vector product.
    Q6Gemv,
    /// The gated activation written into the half-precision tile.
    SiluHalf,
    /// A head's norm and rotary in one pass, one wave a head row (TF-P02-079).
    HeadNormRotary,
    /// [`Self::HeadNormRotary`] with each row's position from a table (TF-P02-104 S4).
    HeadNormRotaryRows,
    /// The rotary over adjacent pairs at per-pair frequencies from a table (TF-P02-079, Nemotron).
    RotaryPairsTable,
    /// The column-wise mean of a run of rows (TF-P02-079, ABI 19's mean pooling).
    RowMean,
    /// The batched cache append over a row of 512 elements (TF-P02-079, Nemotron).
    KvAppendBatched512,
    KvAppendBatched512Indexed,
    /// **The sparse attention's append over a tensor group's card of Qwen4-35B-A3B** (ADR-0049 amendment of
    /// 2026-12-11): a row of one key head of 256, a key block's sixteen rows then two rows of block keys.
    KvAppendBatched256Indexed,
    /// The batched cache append over a row of 256 elements: one card's key head of a
    /// tensor-parallel group (ADR-0049 S24-7).
    KvAppendBatched256,
    /// Bidirectional prompt attention at 32 heads of 64 over 8 (TF-P02-079, Nemotron).
    AttentionFlashH64x32Bidirectional,
    /// The DFlash drafter's block attention: 32 heads of 128 over 8, no causal mask, radius 2047
    /// (TF-P02-021).
    AttentionFlashDflash,
    /// The DFlash drafter's two-tap convolution with per-token deltas (TF-P02-021).
    DflashConv,
    /// **The DSpine drafter's block attention** (TF-P02-104 S3): `AttentionFlashDflash`'s geometry and
    /// arguments, causal, a key at most 8,191 positions behind its query, the walk cut into
    /// sixteen splits ([`crate::kernels::dflash::DSPINE_KEY_SPLITS`]).
    AttentionFlashDspine,
    /// [`Self::AttentionFlashDspine`] over every seat of a draft, a record a seat (TF-P02-104 S4).
    AttentionFlashDspineSeats,
    /// [`Self::AttentionFlashDspineSeats`] over one rank's sixteen heads of the drafter split over a
    /// tensor pair (TF-P02-104 S4).
    AttentionFlashDspineSeatsH16,
    /// The same over one rank's eight heads of a group of four.
    AttentionFlashDspineSeatsH8,
    AttentionFlashQwen4DflashSlidingSeats,
    /// One pair rank's share of it: eight heads over one key head (the drafter split by key heads).
    AttentionFlashQwen4DflashRankSlidingSeats,
    /// **Gemma 4 31B's DFlash drafter's sliding block attention over every seat of a draft** (ADR-0016
    /// amendment of 2026-12-07): sixty-four heads of 128 over eight key heads, causal within 2,047
    /// positions behind the query.
    AttentionFlashGemma4DflashSlidingSeats,
    /// The same drafter's full block attention: no mask, the seat's whole drafter context.
    AttentionFlashGemma4DflashFullSeats,
    /// **A pair rank's share of the same drafter's sliding block attention** (ADR-0049, the drafter split over a
    /// tensor group by key heads): thirty-two heads over four key heads, the whole drafter's program at that geometry.
    AttentionFlashGemma4DflashRankSlidingSeats,
    /// A pair rank's share of the drafter's full block attention.
    AttentionFlashGemma4DflashRankFullSeats,
    /// **Gemma 4 12B's DFlash drafter's sliding block attention** (ADR-0016 amendment of 2026-12-16): thirty-two heads of 128 over eight key heads.
    /// Causal within 2,047 positions behind the query.
    AttentionFlashGemma4Dflash12bSlidingSeats,
    /// **Gemma 4 12B's DFlash drafter's full block attention** (ADR-0016 amendment of 2026-12-16): thirty-two heads of 128 over eight key heads.
    /// No mask.
    AttentionFlashGemma4Dflash12bFullSeats,
    /// **A pair rank's share of Gemma 4 12B's DFlash drafter's sliding block attention** (ADR-0016 amendment of 2026-12-16): sixteen heads of 128 over four key heads.
    /// Causal within 2,047 positions behind the query.
    AttentionFlashGemma4Dflash12bRankSlidingSeats,
    /// **A pair rank's share of Gemma 4 12B's DFlash drafter's full block attention** (ADR-0016 amendment of 2026-12-16): sixteen heads of 128 over four key heads.
    /// No mask.
    AttentionFlashGemma4Dflash12bRankFullSeats,
    /// **Muse Glimmer's DFlash 2 drafter's block attention** (ADR-0016 amendment of 2026-12-19): thirty-two heads of 128
    /// over eight key heads, no causal mask, a key at most 2,047 positions from its query either way.
    AttentionFlashMuseDflashSeats,
    /// **A pair rank's share of Muse Glimmer's DFlash 2 drafter's block attention**: sixteen heads of 128 over four key
    /// heads.
    AttentionFlashMuseDflashRankSeats,
    /// **The DSpine code bridge's normalization** (TF-P02-104 S3): one row a workgroup, `out = x *
    /// scale / (norm + eps)` with `norm = sqrt(max(sum x^2 * inverse, FLT_MIN))` kept a row.
    DspineRowScale,
    /// **The DSpine code bridge's message** (TF-P02-104 S3): `sigmoid((q + s_prev) + b) * v_prev` from
    /// a block's packed rows, zero on its first row.
    DspineMessage,
    /// **The DSpine code bridge's write** (TF-P02-104 S3): `u = fma(rms, delta, u)` in place, a
    /// block's first row left alone.
    DspineFinish,
    /// **The DSpine split drafter's exchange sum** (TF-P02-104 S4): the partials of a tensor group's
    /// ranks summed in rank order from rank zero's value, BF16 slots widened or `f32` slots as read.
    DspineRankSum,
    /// Each row's sixteen chosen candidates as the head's rows (TF-P02-104 S4).
    DspineResolve,
    /// The sixteen largest logits of each row, for the DFlash 2 candidate selector (TF-P02-095).
    F32Top16,
    /// A flat copy, which reduces nothing and shares nothing.
    CopyFlat,
    /// **A load-only prefetch of a byte range** (TF-P02-140 stage 2): one dword of every 64-byte sector read and
    /// dropped, so the planes a segment reads behind a tensor group's flag wait stand in L2 when it starts.
    PrefetchLines,
    /// The Q4_K matrix-vector product over two activation columns: one pass over the weights, two tokens answered.
    Q4GemvC2,
    /// A row normalization, one workgroup to a row.
    RmsRow,
    /// `RmsRow` whose gate is the logistic alone (Qwen4-35B-A3B's recurrence output gate).
    RmsRowSigmoid,
    /// **Several narrow rows a workgroup** (TF-P02-095 S18): `RmsRow`'s arithmetic over rows of
    /// 128 or 256, eight or four to a workgroup, for a prompt's per-head norms.
    RmsRows,
    /// `RmsRows` whose gate is the logistic alone.
    RmsRowsSigmoid,
    /// The same with four passes over the row in flight, which is the shape a continuation runs.
    RmsRowWide,
    /// The length normalization the recurrence carries.
    L2Row,
    /// The elementwise operations of the recurrence: gates, decay, sums.
    Elementwise,
    /// **The n-gram layer's dilated convolution into the stream** (`stream::ple_conv`), over each seat's history.
    StreamPleConv,
    /// **The n-gram layer's gate** (`stream::ple_gate`): one workgroup a row.
    StreamPleGate,
    /// **The routed-stream model's elementwise family** (`stream::ops`): the gated residual's SiLU, mean and write,
    /// the sigmoid gate, the broadcast into the four branches, the copy.
    StreamOps,
    /// **The routed-stream model's grouped norm** (ADR-0068, `kernel-forge` `stream::norm`): one workgroup a row and
    /// group of the four-branch stream, the effective weight as the file stores it.
    StreamNorm,
    /// The rotary over the leading elements of a head, the rest carried through unturned.
    RotaryPartial,
    /// **The same rotary with each pair turned at its section's position id** (IMROPE, ADR-0065
    /// slice S4a-2): a per-row table of three ids `t`, `row`, `column`, so the rows of an image run
    /// turn as the Qwen 3.8 language model turns them; a row of three equal ids is `RotaryPartial`'s
    /// row bit for bit.
    RotaryImrope,
    /// The causal convolution in front of the recurrence.
    ConvCausal,
    /// One step of the gated delta rule.
    DeltaRule,
    /// `DeltaRule` whose carried output gate is the logistic alone (Qwen4-35B-A3B).
    DeltaRuleSigmoid,
    /// The same rule over a recurrent state kept in half precision.
    DeltaRuleF16,
    /// The same rule over a group of tokens, which is what a prompt uses.
    DeltaChunked,
    /// The lossy W4A8 mode's gated delta rule of a prompt on the matrix unit (TF-P02-095 S17,
    /// default off).
    DeltaWmma,
    /// The gated delta rule of a prompt on the matrix unit near single precision (ADR-0050 amendment of 2026-12-10,
    /// plan role `delta-rule-product`, lossy): every product three bfloat16 products of its operands' two halves.
    DeltaSplit,
    /// The attention of a model whose head is twice the width the narrow programs are built for.
    AttentionWide,
    AttentionWideIndexed,
    /// **`AttentionWideIndexed` over a tensor group's card of Qwen4-35B-A3B** (ADR-0049 amendment of 2026-12-11): a
    /// row of one key head of 256, a key block's sixteen rows then two rows of block keys. Every row answers the whole
    /// reader's bits for its heads (`kernels::qwen4_attention_device_tests`).
    AttentionWideIndexedKv1,
    /// The same wide-head scan over a four-bit key cache and eight-bit float values.
    AttentionWideInt4KeysFp8Values,
    /// The same, one workgroup to a tile of consecutive prompt tokens rather than to a token.
    AttentionWideTiled,
    /// The wide prompt attention on the matrix unit.
    AttentionFlashWide,
    /// The same wide-head prompt attention over a four-bit key cache and eight-bit float values.
    AttentionFlashWideInt4KeysFp8Values,
    /// The wide Q8_0 matrix product.
    Q8GemmF16,
    /// The Q4_K product over a single token tile.
    Q4GemmF16T1,
    Q4GemmF16T1c,
    /// The Q6_K product over a single token tile.
    Q6GemmF16T1,
    Q6GemmF16T1c,
    /// The Q8_0 product over a single token tile.
    Q8GemmF16T1,
    /// [`Self::Q8GemmF16T1`] with its next stage's loads in flight (2026-12-18): the same arguments and bits, launched
    /// for the planes `product::Q8_T1_AHEAD` names; it has no persistent body, so no fold takes it.
    Q8GemmF16T1Ahead,
    /// The Q8_0 product over one tile of sixteen tokens, which is what a small batch takes.
    Q8GemmF16T16,
    /// The Q8_0 product over two tiles of sixteen tokens.
    Q8GemmF16T32,
    /// The same narrowing as `PrefillHalf`, for a single token held once.
    HalfFlat,
    /// The gated activation for a single token.
    SiluHalfFlat,
    /// **The gated activation for a single token with the MXFP4 activation quantization folded in**
    /// (TF-P02-104): every half `SiluHalfFlat` then `MxQuantizeHalf` leave, one dispatch, the block of
    /// thirty-two held by four lanes.
    SiluHalfFlatMx,
    /// **Flat rows converted to half precision with the MXFP4 activation quantization folded in**
    /// (TF-P02-104, the flat rows of a batched step): every half `HalfFlat` then `MxQuantizeHalf`
    /// leave, one dispatch, the block of thirty-two held by four lanes.
    HalfFlatMx,
    /// **A gated attention head's norm, partial rotary and, for a key head, FP8 E4M3 append in one
    /// pass a head row** (TF-P02-104, dispatch lever D): every value the norm, the rotary and the
    /// append write in turn.
    HeadNormRotaryFp8,
    /// **The attention output gate with the MXFP4 activation quantization of its half form folded
    /// in** (TF-P02-104, dispatch lever E): the elementwise pass's arguments for the sigmoid gate,
    /// the half form stored into this card's and, at `0x50`, the other card's gather — one token's
    /// flat row, or, named at `0x58`, a batched step's tile.
    SigmoidGateHalfMx,
    /// The Q8_0 matrix-vector product, with a folded normalization staged for the loop.
    Q8GemvF16,
    /// The Q4_K matrix-vector product in the wide model's shape.
    Q4GemvF16,
    /// The same over two activation columns, with no normalization epilogue.
    Q4GemvF16C2,
    /// The nucleus sampler, one program dispatched once per pass over the row.
    NucleusSampling,
    /// The wide NVFP4 matrix product, sixty-four tokens a tile.
    Nvfp4GemmF16,
    /// The NVFP4 product over a single token.
    Nvfp4GemmF16T1,
    /// The NVFP4 product over one tile of sixteen tokens.
    Nvfp4GemmF16T16,
    /// The NVFP4 product over two tiles of sixteen tokens.
    Nvfp4GemmF16T32,
    /// The wide MXFP4 matrix product, sixty-four tokens a tile (TF-P02-095).
    Mxfp4GemmF16,
    /// The MXFP4 product over 48 tokens a workgroup of 128 rows: the wide product at three token tiles (TF-P02-101).
    Mxfp4GemmF16T48,
    /// The MXFP4 product over a single token.
    Mxfp4GemmF16T1,
    /// The MXFP4 product over one tile of sixteen tokens.
    Mxfp4GemmF16T16,
    /// The verify pass's gate and up products with the gated activation and its quantization as
    /// the epilogue (TF-P02-095 S18).
    Mxfp4GemmF16T16Glu,
    /// The 33-to-64-token gate and up products, each weight streamed once, with the gated
    /// activation and its quantization as the epilogue (TF-P02-131).
    Mxfp4GemmF16T64Glu,
    /// The exact BF16 rerank of an approximate head's candidates (TF-P02-095 S19, the lossy decode mode).
    Bf16Rerank,
    /// **The rerank over a resident `Q6_K` head** (TF-P02-104): each candidate's `Q6_K` row decoded as
    /// `dequantize_row_q6_K` does, dotted with the half-precision tile in the BF16 rerank's order (a
    /// DSpine drafter's base logits over a quantized target head).
    Q6Rerank,
    /// **A verify pass's or decode batch's MXFP4 product of 17 to 32 tokens, 32 rows by 32 tokens a
    /// workgroup**, each weight read and unpacked once for both token tiles (TF-P02-131).
    Mxfp4GemmF16T32,
    /// The prompt pass's MXFP4 product, 256 tokens a workgroup with its unpack shared through
    /// the group segment (TF-P02-095 S11).
    Mxfp4GemmF16T256,
    /// **A verify pass's or decode batch's MXFP4 product of 33 to 64 tokens, 32 rows by 64 tokens a
    /// workgroup**, sixteen rows by all 64 tokens a wave, each weight read and unpacked once for
    /// every token and its loads kept ahead of what it computes (TF-P02-131; the shared-unpack
    /// form of TF-P02-101 it replaces kept nothing in flight).
    Mxfp4GemmF16T64,
    /// The prompt's gate and up products with the gated activation and its quantization as the
    /// epilogue (TF-P02-095 S16).
    Mxfp4GemmF16T256Glu,
    /// The dynamic MXFP4 quantize-dequantize of half-precision activations in place (TF-P02-095).
    MxQuantizeHalf,
    /// **The per-token E4M3 quantize-dequantize of half-precision activations in place**
    /// (TF-P02-104, the `decode-activation` FP8 option): `MxQuantizeHalf`'s arguments and layouts,
    /// one workgroup a token, the FP8 prompt mode's scale `max |x| / 448`.
    Fp8QuantizeHalf,
    /// **The single-token gated activation with the per-token E4M3 quantize-dequantize folded in**
    /// (TF-P02-104, the `decode-activation` FP8 option, S2-2): `SiluHalfFlat` then `Fp8QuantizeHalf`,
    /// one dispatch, the workgroup that closes the row rounding it.
    SiluHalfFlatFp8,
    /// The wide BF16 matrix product, sixty-four tokens a tile: the BF16 head (TF-P02-095).
    Bf16GemmF16,
    /// The BF16 product over a single token.
    Bf16GemmF16T1,
    /// The BF16 product over one tile of sixteen tokens.
    Bf16GemmF16T16,
    /// The BF16 product over two tiles of sixteen tokens.
    Bf16GemmF16T32,
    /// The wide F16 matrix product (Gemma 4's per-layer projection): the BF16 program body over a
    /// row-major half-precision plane.
    F16GemmF16,
    /// The F16 product over two tiles of sixteen tokens.
    F16GemmF16T32,
    /// The F16 product over one tile of sixteen tokens.
    F16GemmF16T16,
    /// The F16 product at a 128-token tile (Gemma 4 narrowed from BF16).
    F16GemmF16T128,
    /// The embedding lookup over a resident BF16 table (TF-P02-095).
    EmbedGatherBf16,
    /// The FP8 path cost probe of the S4 decision, not a product (TF-P02-095).
    Mxfp4Fp8CostProbe,
    /// The embedding lookup over a resident Q8_0 table.
    EmbedGatherQ8,
    /// The `Q5_K` products, at the `Q4_K` shapes (TF-P02-079): the wide tile of sixty-four tokens
    /// over one row tile, thirty-two, sixteen and the single token.
    Q5GemmF16,
    /// The Q5_K product over the first 48 tokens of its 64-token tile: a decode step of 33 to 48 rows.
    Q5GemmF16T48,
    Q5GemmF16T32,
    Q5GemmF16T16,
    Q5GemmF16T1,
    /// **Dense `qwen3`'s prompt attention** (TF-P02-079): `AttentionFlashWide`'s body at sixteen
    /// heads of one hundred and twenty-eight over eight key heads, over the same block-tabled
    /// cache and with the same arguments.
    AttentionFlashH128,
    /// **Qwen3-Reranker 4B's prompt attention** (TF-P02-079 slice 4): the same body at thirty-two
    /// heads of one hundred and twenty-eight over eight key heads, four to a key head.
    AttentionFlashH128x32,
    /// **One card's half of a tensor-parallel pair's prompt attention** (TF-P02-095 S13):
    /// `AttentionFlashWide`'s body at twelve heads of 256 over two key heads.
    AttentionFlashWideH12,
    /// **One card's key head of a tensor-parallel group's prompt attention** (ADR-0049 S24-7):
    /// `AttentionFlashWide`'s body at six heads of 256 over one key head.
    AttentionFlashWideH6,
    /// **Qwen3.5 0.8B: 8 heads over 2 key heads, prompt attention**: `AttentionFlashWide`'s body at four query heads to a key
    /// head of 256 (TF-P02-104).
    AttentionFlashWideQ8,
    /// **One card's key head of Qwen3.5's small hybrids on a tensor group** (the group's split cache): `AttentionFlashWideQ8`'s
    /// body at four heads over one key head of 256, compact; every head answers the whole program's bits for that head.
    AttentionFlashWideQ4,
    /// **Qwen3.5 4B: 16 heads over 4 key heads, prompt attention**: `AttentionFlashWide`'s body at four query heads to a key
    /// head of 256 (TF-P02-104).
    AttentionFlashWideQ16,
    /// **Qwen4-35B-A3B: 16 heads over 2 key heads, prompt attention**: `AttentionFlashWide`'s body at eight query heads
    /// to a key head of 256 (ADR-0068, schedule class 5 in the mixed engine).
    AttentionFlashWideQ16Kv2,
    /// **Qwen4-35B-A3B's sparse prompt attention, a wave's rows a key head's query heads over two tokens** (ADR-0068
    /// §9): `AttentionFlashWideQ16Kv2`'s indexed walk and arguments with a wave's sixteen rows the key head's eight query
    /// heads over two consecutive tokens, one wave a workgroup (workgroup `g` the token pair `g / 2`, key head `g mod 2`),
    /// so a tile is skipped unless one of two tokens selects a block of it. Every row answers `AttentionFlashWideQ16Kv2`'s
    /// bits (`kernels::qwen4_attention_device_tests`).
    AttentionHeadRowsQ16Kv2,
    /// **One rank's key head of Qwen4-35B-A3B's prompt attention on a tensor group** (ADR-0049 amendment of
    /// 2026-12-11): `AttentionFlashWideQ16Kv2`'s body and arguments at eight query heads over one key head, a cache
    /// row of 256. Every head answers the whole program's bits (`kernels::qwen4_attention_device_tests`).
    AttentionFlashWideQ8Kv1,
    /// `AttentionHeadRowsQ16Kv2` over one rank's key head (ADR-0049 amendment of 2026-12-11): workgroup `g` the token
    /// pair `g`. Every row answers `AttentionFlashWideQ8Kv1`'s bits, and so the whole program's.
    AttentionHeadRowsQ8Kv1,
    /// **One sequence slice of a tensor-parallel grid's decode and verify attention** (ADR-0049
    /// S24-8): `AttentionWide`'s scan and fold over the slice's compacted cache, a partial softmax
    /// record of every row and head in place of the attended row.
    AttentionWideGrid,
    /// **One sequence slice of a tensor-parallel grid's prompt attention over every key head**
    /// (ADR-0049 S24-8): `AttentionFlashWide`'s tiles over the slice's compacted cache, records of the
    /// partial softmax.
    AttentionFlashWideGrid,
    /// **The same over a key-head group of two key heads** (ADR-0049 S24-8): twelve heads of 256.
    AttentionFlashWideGridH12,
    /// **The same over a key-head group of one key head** (ADR-0049 S24-8): six heads of 256.
    AttentionFlashWideGridH6,
    /// **The merge of a tensor-parallel grid's sequence slices** (ADR-0049 S24-8): a head's partial
    /// softmax records of every slice folded in slice order into the attended row.
    AttentionGridMerge,
    /// **Up to seven flat copies in one dispatch** (ADR-0049 S24-9): a tensor group's two-shot
    /// slices to every peer, each range copied with [`Self::CopyFlat`]'s body.
    CopyList,
    /// One card's share of a dense tensor-parallel group's prompt attention (ADR-0049 S24-7b): `AttentionFlash`'s body at 4 heads of 128 over 1 key heads.
    AttentionFlashH4,
    /// One card's share of a dense tensor-parallel group's prompt attention (ADR-0049 S24-7b): `AttentionFlash`'s body at 8 heads of 128 over 2 key heads.
    AttentionFlashH8,
    /// One card's share of a dense tensor-parallel group's prompt attention (ADR-0049 S24-7b): `AttentionFlash`'s body at 12 heads of 128 over 3 key heads.
    AttentionFlashH12,
    /// One card's share of a dense tensor-parallel group's prompt attention (ADR-0049 S24-7b): `AttentionFlash`'s body at 16 heads of 128 over 4 key heads.
    AttentionFlashH16,
    /// One card's share of a dense tensor-parallel group's fused decode attention (ADR-0049 S24-7b): `AttentionDecodeFused` at 4 heads of 128 over 1 key heads.
    AttentionDecodeFusedH4,
    /// One card's share of a dense tensor-parallel group's fused decode attention (ADR-0049 S24-7b): `AttentionDecodeFused` at 8 heads of 128 over 2 key heads.
    AttentionDecodeFusedH8,
    /// One card's share of a dense tensor-parallel group's fused decode attention (ADR-0049 S24-7b): `AttentionDecodeFused` at 12 heads of 128 over 3 key heads.
    AttentionDecodeFusedH12,
    /// One card's share of a dense tensor-parallel group's fused decode attention (ADR-0049 S24-7b): `AttentionDecodeFused` at 16 heads of 128 over 4 key heads.
    AttentionDecodeFusedH16,
    /// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows (ADR-0049 S24-7b): `AttentionDecodeRows` at 4 heads of 128 over 1 key heads.
    AttentionDecodeRowsH4,
    /// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows (ADR-0049 S24-7b): `AttentionDecodeRows` at 8 heads of 128 over 2 key heads.
    AttentionDecodeRowsH8,
    /// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows (ADR-0049 S24-7b): `AttentionDecodeRows` at 12 heads of 128 over 3 key heads.
    AttentionDecodeRowsH12,
    /// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows (ADR-0049 S24-7b): `AttentionDecodeRows` at 16 heads of 128 over 4 key heads.
    AttentionDecodeRowsH16,
    /// The batched cache append over a row of 128 elements: one card's key head of a dense tensor-parallel group (ADR-0049 S24-7b).
    KvAppendBatched128,
    /// The batched cache append over a row of 384 elements: one card's three key heads of a dense tensor-parallel group (ADR-0049 S24-7b).
    KvAppendBatched384,
    /// The batched rotary over tokens of any number of heads of 128, the token found by a division (ADR-0049 S24-7b: three key heads of a dense tensor-parallel group's card).
    RotaryBatchedHeads,
    /// **The lossy W4A8 mode's prompt attention on the eight-bit matrix instruction** (TF-P02-095
    /// S18, default off): `AttentionFlashWide`'s grouped shape and arguments, the query and each
    /// staged key and value tile narrowed to E4M3.
    AttentionFlashFp8,
    /// The same at one card's twelve heads over two key heads on a tensor-parallel pair.
    AttentionFlashFp8H12,
    /// The same at one card's six heads over one key head on a tensor-parallel group (S24-7).
    AttentionFlashFp8H6,
    /// **The default FP8 mode's prompt attention over the FP8 cache** (TF-P02-095 S23):
    /// `AttentionFlashFp8`'s grouped shape and arguments, the staged tile copied from the cache's
    /// E4M3 codes and each position's key and value scales applied in single precision.
    AttentionFlashFp8Cache,
    /// The same at one card's twelve heads over two key heads on a tensor-parallel pair.
    AttentionFlashFp8CacheH12,
    /// The same at one card's six heads over one key head on a tensor-parallel group (S24-7).
    AttentionFlashFp8CacheH6,
    /// The first half of the lossy W4A8 prototype's activation quantization: each token's largest magnitude over a part of its tiles (TF-P02-095 S14, default off).
    MxActivationFp8Maximum,
    /// The lossy W4A8 prototype's activation quantization to E4M3 under a token's scale (TF-P02-095 S14, default off).
    MxActivationFp8,
    /// The lossy W4A8 prototype's hidden-state normalization straight into the product's E4M3
    /// operand (TF-P02-095 S17, default off).
    RmsFp8,
    /// The lossy W4A8 prototype's E4M3 quantization of the gated activation (TF-P02-095 S17,
    /// default off).
    HalfFp8,
    /// The lossy W4A8 prompt product prototype: MXFP4 weights by E4M3 activations on the eight-bit matrix instruction (TF-P02-095 S14, default off).
    Mxfp4W4a8T256,
    /// **The `Q4_0` prompt product on the eight-bit matrix instruction** (Gemma 4 31B's FP8 prompt mode, ADR-0016
    /// amendment of 2026-12-07): E4M3 activations under a token's scale by a 32-block's codes `q - 8` as exact E4M3
    /// integers, each block's two matrix steps added by one fused multiply-add by its half-precision scale; 128 rows by
    /// 256 tokens a workgroup.
    Q40W4a8T256,
    /// **The MLX affine 4-bit prompt product on the eight-bit matrix instruction** (an MLX release's FP8 prompt mode,
    /// the `Q4_0` file's): a 64-group's codes by E4M3 activations, its scale and its activation sum's bias added a
    /// group; 128 rows by 256 tokens a workgroup.
    MlxAffineQ4W4a8T256,
    /// **A W4A8 decode and verify product prototype** (TF-P02-104 S2-3, default off): the prompt W4A8
    /// product's arithmetic and bits at thirty-two rows by sixteen tokens.
    Mxfp4W4a8R32T16,
    /// **A W4A8 decode and verify product prototype** (TF-P02-104 S2-3, default off): the prompt W4A8
    /// product's arithmetic and bits at sixty-four rows by sixteen tokens.
    Mxfp4W4a8R64T16,
    /// **A W4A8 decode and verify product prototype** (TF-P02-104 S2-3, default off): the prompt W4A8
    /// product's arithmetic and bits at sixty-four rows by sixty-four tokens.
    Mxfp4W4a8R64T64,
    /// **The FP8 W8A8 product's per-token activation quantizer** (TF-P02-139): each token's scale
    /// `max(max |x| / 448, 1 / (448 · 512))` and its E4M3 codes `x / s`, into the eight-bit tile.
    Fp8ChannelActivation,
    /// **The first half of a tensor group's FP8 activation quantization** (TF-P02-139): each token's
    /// maximum over this card's share of its row, into this card's and the peer's buffer.
    Fp8ChannelMaximum,
    /// **The FP8 W8A8 prompt product of a release's FP8 matrices as released** (TF-P02-139, resident
    /// code 199): 128 rows by 256 tokens on the eight-bit matrix instruction.
    Fp8ChannelT256,
    /// **The FP8 W8A8 decode and verify product** (TF-P02-139): the prompt product's arithmetic and bits
    /// at thirty-two rows by sixteen tokens.
    Fp8ChannelR32T16,
    /// **The FP8 W8A8 decode and verify product** (TF-P02-139): the prompt product's arithmetic and bits
    /// at sixty-four rows by sixteen tokens.
    Fp8ChannelR64T16,
    /// **The FP8 W8A8 verify and short-prompt product** (TF-P02-139): the prompt product's arithmetic and
    /// bits at sixty-four rows by sixty-four tokens.
    Fp8ChannelR64T64,
    /// **The prompt pass's NVFP4 product, 32 rows by 256 tokens a workgroup**, each group's weights
    /// unpacked once and shared through the group segment (TF-P02-139): the MXFP4 prompt product's
    /// shape over NVFP4's step, the sixty-four-token product's bits.
    Nvfp4GemmF16T256,
    /// The fold of the FP8 cache prototype's attention slices (TF-P02-095 S14, default off).
    AttentionFp8Fold,
    /// The FP8 cache prototype's attention of a verify run's query tiles, three waves a workgroup
    /// over one shared half-precision image of each key tile (TF-P02-104, lever B).
    AttentionFp8Shared3,
    /// The same, four waves a workgroup.
    AttentionFp8Shared4,
    /// The same, five waves a workgroup.
    AttentionFp8Shared5,
    /// The same, six waves a workgroup: a verify run of fourteen to sixteen rows in one workgroup.
    AttentionFp8Shared6,
    /// The lossy FP8 cache prototype's attention for prompts, verify runs and steps (TF-P02-095 S14, default off).
    AttentionFp8,
    /// The batched append of the dense engine's FP8 cache over heads of 128 (ADR-0050 amendment of 2026-11-27, lossy, the operator's word only).
    KvAppendFp8H128,
    /// One card's share of a dense tensor-parallel group's batched append of its FP8 cache (ADR-0050 amendment of 2026-11-27): `KvAppendFp8H128` at 4 heads of 128 over 1 key heads.
    KvAppendFp8H128Keys1,
    /// One card's share of a dense tensor-parallel group's batched append of its FP8 cache (ADR-0050 amendment of 2026-11-27): `KvAppendFp8H128` at 8 heads of 128 over 2 key heads.
    KvAppendFp8H128Keys2,
    /// One card's share of a dense tensor-parallel group's batched append of its FP8 cache (ADR-0050 amendment of 2026-11-27): `KvAppendFp8H128` at 12 heads of 128 over 3 key heads.
    KvAppendFp8H128Keys3,
    /// One card's share of a dense tensor-parallel group's batched append of its FP8 cache (ADR-0050 amendment of 2026-11-27): `KvAppendFp8H128` at 16 heads of 128 over 4 key heads.
    KvAppendFp8H128Keys4,
    /// The lossy FP8 cache prototype's append over a cache row of 1024 (TF-P02-095 S14, default off).
    KvAppendFp8R1024,
    /// The lossy FP8 cache prototype's append over a cache row of 512 (TF-P02-095 S14, default off).
    KvAppendFp8R512,
    /// The FP8 cache's append over a cache row of 256: one card's key head of a tensor-parallel
    /// group (ADR-0049 S24-7).
    KvAppendFp8R256,
    /// **The embedding lookup over an interleaved resident `Q4_K` table** (ADR-0016 code 7, group
    /// shift 5): the stock Qwen 3.8 27B `Q4_K_M` file's embedding under `qwen35-hybrid`, whose
    /// steps `EmbedGather` (row-major code 3) cannot address.
    EmbedGatherQ4,
    /// The embedding lookup over a resident `Q5_K` table (TF-P02-089): the `unsloth`
    /// `UD-Q5_K_XL` EmbeddingGemma file's embedding, interleaved like every other plane of the
    /// mixed engine.
    EmbedGatherQ5,
    /// The embedding lookup over a resident `Q6_K` table (TF-P02-079): dense `qwen3`'s tied
    /// embedding, interleaved like every other plane of the mixed engine.
    EmbedGatherQ6,
    /// **The MLX affine products** (TF-P02-079, ADR-0016 amendment of 2026-10-07): at each width,
    /// the wide tile of 128 tokens, thirty-two, sixteen and the single token, the group an
    /// argument. Compared on the card by `examples/mlx-affine-ops.rs`; no plan dispatches them yet.
    MlxAffineQ2GemmF16,
    MlxAffineQ2GemmF16T32,
    MlxAffineQ2GemmF16T16,
    MlxAffineQ2GemmF16T1,
    MlxAffineQ3GemmF16,
    MlxAffineQ3GemmF16T32,
    MlxAffineQ3GemmF16T16,
    MlxAffineQ3GemmF16T1,
    MlxAffineQ4GemmF16,
    MlxAffineQ4GemmF16T32,
    MlxAffineQ4GemmF16T16,
    Q4kStepGemmF16,
    Q4kStepGemmF16T32,
    Q4kStepGemmF16T16,
    Q4kInt8Quantize,
    Q4kInt8T32,
    Q4kInt8C32,
    Q4kInt8T64,
    Q4kInt8C64,
    Q4kInt8T128,
    Q4kInt8C128,
    Q4kInt8D16,
    Q4kInt8Compact,
    MlxAffineQ4GemmF16T1,
    MlxAffineQ4GemmF16T1c,
    MlxAffineQ5GemmF16,
    MlxAffineQ5GemmF16T32,
    MlxAffineQ5GemmF16T16,
    MlxAffineQ5GemmF16T1,
    MlxAffineQ6GemmF16,
    MlxAffineQ6GemmF16T32,
    MlxAffineQ6GemmF16T16,
    MlxAffineQ6GemmF16T1,
    MlxAffineQ8GemmF16,
    MlxAffineQ8GemmF16T32,
    MlxAffineQ8GemmF16T16,
    MlxAffineQ8GemmF16T1,
    MlxAffineQ8GemmF16T1c,
    /// The embedding gather over an MLX affine resident table, every width and group.
    MlxAffineGather,
    AttentionFlashGemmaSliding,
    AttentionFlashGemmaFull,
    GeluTanhHalf,
    /// **The diagnostic real-time stamp** (TF-P02-095 S16, `--diagnostics gpu-stamps`): one wave stores the
    /// device clock into a slot, so a pass is timed on the device between its dispatches.
    Stamp,
    /// **A prompt tile's half-precision conversion with the MXFP4 activation quantization folded
    /// in** (TF-P02-095 S16): `PrefillHalf`'s arguments; every half is the one `PrefillHalf` and
    /// then `MxQuantizeHalf` leave, in one pass over the rows instead of two over the tile.
    PrefillHalfMx,
    /// **The gated activation into a prompt's tile with the MXFP4 activation quantization folded
    /// in** (TF-P02-095 S16): `SiluHalf`'s arguments; every half is the one `SiluHalf` and then
    /// `MxQuantizeHalf` leave.
    SiluHalfMx,
    /// **The greedy pick** (ADR-0063, ABI 32 group 33): `F32Argmax`'s scan and selection word, and
    /// a sixteen-byte record of the row's pick — the token, the count above negative infinity and
    /// the value — at its fourth argument, so the host reads the record instead of the row.
    F32ArgmaxPick,
    /// **The sampled pick** (ABI 45 group 42): `SampledPickRepr::of_row` of a row on the card, one
    /// workgroup a row; the token into the stream's selection word and a sixteen-byte
    /// `SampledPickRepr` record beside it, so the host reads sixteen bytes instead of the row.
    F32SampledPick,
    /// **The speculative pick** (ABI 46 group 42): `SpeculativePickRepr::of_row` of a row judging
    /// one drafted token on the card, one workgroup a row; the answered token into the stream's
    /// selection word and a sixteen-byte `SpeculativePickRepr` record beside it.
    F32SpeculativePick,
    /// **A chained greedy step's prologue** (ABI 44 group 41): each row's token id from the previous
    /// pass's pick word of its seat (a pick outside the vocabulary feeds token zero), and the pass's
    /// own selection page armed on the card. It writes no operand any arithmetic reads differently.
    ChainIds,
    /// **The words a draft never proposes out of a drafter head's logits** (ADR-0016 amendment of 2026-12-16): one wave
    /// a row, each listed word inside the vocabulary set to negative infinity before the row's greedy pick.
    F32MaskWords,
    /// **The routed engine's prompt attention** (OLMoE, ADR-0066 amendment of 2026-11-05):
    /// `AttentionFlashH128`'s body at sixteen heads of one hundred and twenty-eight over sixteen key
    /// heads, one query head a key head, a query and a cache row of 2,048; its arguments.
    AttentionFlashMha128,
    /// **The batched cache append over a row of 2,048 elements** (the routed engine): sixteen key
    /// heads of 128. `KvAppendBatched`'s arguments.
    KvAppendBatched2048,
    /// **The routed engine's decode attention** (OLMoE, ADR-0066 amendment of 2026-11-05):
    /// `AttentionDecodeFusedH16`'s transformation at sixteen heads over sixteen key heads of 128, one
    /// query head a key head, a cache row of 2,048, with no rotary and no append folded in (the query
    /// arrives normed and rotated, the cache already holds the step's row); its arguments.
    AttentionDecodeMha128,
    /// **The routed engine's verify-pass attention over runs of rows**: `AttentionDecodeRowsH16` at
    /// the same geometry with no rotary; every row answers what `AttentionDecodeMha128` answers.
    AttentionDecodeRowsMha128,
    /// **One card's share of the routed engine's prompt attention** (OLMoE's split cache on a tensor group):
    /// [`Self::AttentionFlashMha128`]'s body at four key heads of 128, one query head each, compact.
    AttentionFlashMha128H4,
    /// The same at eight key heads (a pair's card).
    AttentionFlashMha128H8,
    /// **One card's share of Qwen3-Reranker 4B's prompt attention** (its split cache on a tensor group):
    /// [`Self::AttentionFlashH128x32`]'s body at four key heads of 128, sixteen query heads, compact (a pair's card).
    AttentionFlashH128x32H16,
    /// The same at two key heads, eight query heads (a group of four's card).
    AttentionFlashH128x32H8,
    /// **One card's share of the routed engine's decode reader**: [`Self::AttentionDecodeMha128`] at four key heads,
    /// compact; every head answers what the whole program answers for it.
    AttentionDecodeMha128H4,
    /// The same at eight key heads (a pair's card).
    AttentionDecodeMha128H8,
    /// **One card's share of the routed engine's verify reader**: [`Self::AttentionDecodeRowsMha128`] at four key
    /// heads, compact.
    AttentionDecodeRowsMha128H4,
    /// The same at eight key heads (a pair's card).
    AttentionDecodeRowsMha128H8,
    /// **A window of columns of every row, compact** (OLMoE's split cache on a tensor group): a workgroup a row, a
    /// thread a sixteen-byte quad; a card takes its key heads' columns of a whole normalized query and key row.
    CopyColumns,
    /// **The tensor group's in-kernel handoff** (`tenta_tensor_parallel::flags`): one lane raises this card's next
    /// count into its flag on every peer, once the copies before it landed, and waits until every peer has raised its
    /// own into this card's uncached flags, bounded by the device's real-time clock, writing the sticky failure record
    /// instead of the count when the budget passes or a peer failed.
    ExchangeFlags,
    /// **The persistent-kernel road's stage 0 probe** (the pair decode series of 2026-12-17, a diagnostic's): a
    /// one-way flag ping-pong between two cards' uncached words, or a barrier over every resident workgroup of a grid,
    /// each timed by the device's real-time clock across its rounds; no served plan names it.
    SyncProbe,
    /// **VoxCPM2's element operations** (ADR-0071, `kernel-forge`'s `vox`): its norms, rotary and paged cache append,
    /// row gathers and scatters, biases and activations, the guided Euler step, the 64-wide in-projection and the
    /// AudioVAE's convolutions around the products, one program chosen by its argument block's operation word.
    VoxOps,
    /// **VoxCPM2's causal attention over every seat's record of a round** (its text and residual models): sixteen heads
    /// of 128 over two key heads through each seat's block table, a record a tile of up to sixteen rows.
    AttentionFlashVoxSeats,
    /// **The same with no causal mask**: VoxCPM2's local encoder and DiT over a patch's segment.
    AttentionFlashVoxBidirectionalSeats,
    /// **The persistent program** (TF-P02-140 stage 1, `kernel-forge`'s `phases`): one grid of resident workgroups walks a phase table, each phase a launched program's body called in place over that program's workgroups, a grid barrier where the launched plan waited.
    Phases,
    /// **`Q8GemmF16T1` as a body [`Self::Phases`] calls**: never launched.
    PhaseQ8GemmF16T1,
    /// **`MoeRoutePartialsE256` as a body [`Self::Phases`] calls**: never launched.
    PhaseMoeRoutePartialsE256,
    /// **`MoeRouteE256Shared` as a body [`Self::Phases`] calls**: never launched.
    PhaseMoeRouteE256Shared,
    /// **`Q4GemmF16ExpertsGluT1` as a body [`Self::Phases`] calls**: never launched.
    PhaseQ4GemmF16ExpertsGluT1,
    /// **`Q4GemmF16ExpertsT1` as a body [`Self::Phases`] calls**: never launched.
    PhaseQ4GemmF16ExpertsT1,
    /// **`ExchangeFlags` as a body [`Self::Phases`] calls**: never launched.
    PhaseExchangeFlags,
    /// **`StreamNorm` as a body [`Self::Phases`] calls** (TF-P02-140 stage 2): never launched.
    PhaseStreamNorm,
    /// **`Bf16GemmF16T1` as a body [`Self::Phases`] calls** (TF-P02-140 stage 2): never launched.
    PhaseBf16GemmF16T1,
    /// **`ConvCausal` as a body [`Self::Phases`] calls** (TF-P02-140 stage 2): never launched.
    PhaseConvCausal,
    /// **`PrefetchLines` as a body [`Self::Phases`] calls** (TF-P02-140 stage 2): never launched.
    PhasePrefetchLines,
    /// **`Elementwise` as a body [`Self::Phases`] calls** (TF-P02-140 stage 2): never launched.
    PhaseElementwise,
    /// **The routed feed-forward's router** (OLMoE, ADR-0066): one workgroup a row, the sixty-four
    /// logits as ADR-0066's product, the top eight by the selection order (NaN below every number,
    /// equal values by ascending index) in ascending expert index, and their weights
    /// `f32(f32(e / Z) * scale)`; bit for bit `tenta_reference::olmoe::route`.
    MoeRoute,
    /// **The qwen4exp router** (ADR-0068): `MoeRoute` over 256 experts with the shared expert's gate logit beside them.
    MoeRouteE256Shared,
    MoeRoutePartialsE256,
    /// **The qwen4exp router's partials for a pass's rows from 128, a prompt's or a decode step's** (ADR-0068): `MoeRoutePartialsE256`'s words, bit for
    /// bit, a workgroup every eight rows and every scored row.
    MoeRoutePartialsE256Rows,
    /// **The counting sort of a pass's pairs by expert**: one workgroup, the tile table, every
    /// expert-sorted row's pair and every pair's sorted row, a function of the routes alone.
    MoeGroup,
    /// **The qwen4exp counting sort**: `MoeGroup` over 256 experts.
    MoeGroupE256,
    QsaIndexSelect,
    QsaIndexScores,
    QsaIndexPrep,
    /// **`PrefillHalf` over the rows a pass's expert tiles name**, a padding slot a zero row.
    MoeGatherHalf,
    /// **The routed experts' `Q4_K` product**: `Q4GemmF16T16`'s program over one expert-sorted tile,
    /// each tile reading its own expert's plane; a row answers what `Q4GemmF16T16` answers for it.
    Q4GemmF16Experts,
    Q4GemmF16ExpertsT1,
    /// **The routed experts' gate and up at the sixteen-token tile with their activation** (a gathered routed block, a
    /// prompt's or a decode step's).
    Q4GemmF16ExpertsGlu,
    Q4GemmF16ExpertsGluT1,
    /// **The routed experts' `Q6_K` product**: the same over `Q6GemmF16T16`.
    Q6GemmF16Experts,
    /// **The routed feed-forward's combine**: a row's eight expert outputs weighted and summed from
    /// `+0` in ascending expert order, then added into its residual.
    MoeCombine,
    /// One wave per value and local Nano GDP head.
    NanoDelta,
    /// NemoChonk Nano's matrix over one token row: a wave for every four matrix rows, several turns of columns on their
    /// way at once. `F32`, `BF16`, `Q8_0`, MXFP4, `Q6_K`, `Q5_K` and `Q4_K` blocks as the file holds them.
    NanoProduct,
    /// `NanoProduct` over `IQ3_S` and `IQ3_XXS`, whose grid each wave keeps in local memory.
    NanoGridProduct,
    NanoBookProduct,
    /// `NanoProduct` over `F32` and `BF16` for eight matrix rows and up to sixteen token rows a wave, four waves a group,
    /// over a table of tiles. A result has the bits `NanoProduct` gives for its row alone.
    NanoProductTiles,
    /// `NanoProductTiles` for the types the experts are stored in, four matrix rows a wave and one wave a group.
    NanoExpertTiles,
    /// `NanoExpertTiles` over `Q6_K` and `Q8_0`, the types of the large matrices beside the experts.
    NanoWideTiles,
    /// FP32 rows as the token tiles of sixteen `Q8B32` rows the products below read.
    NanoInt8Quantize,
    /// `Q8_0` rows by token tiles on the integer matrix unit: 32 matrix rows by up to 64 token rows a wave.
    NanoInt8Q8,
    /// `NanoInt8Q8` whose sums are activated and stored as token tiles again.
    NanoInt8Q8Up,
    /// `NanoInt8Q8` over MXFP4 rows.
    NanoInt8Mxfp4,
    /// `NanoInt8Q8Up` over MXFP4 rows.
    NanoInt8Mxfp4Up,
    /// `NanoInt8Q8` over `Q6_K` rows.
    NanoInt8Q6k,
    /// `NanoInt8Q8Up` over `Q6_K` rows.
    NanoInt8Q6kUp,
    /// `NanoInt8Q8` over `IQ3_S` rows.
    NanoInt8Iq3s,
    /// `NanoInt8Q8` over `IQ3_XXS` rows.
    NanoInt8Iq3xxs,
    NanoInt8Q5k,
    NanoInt8Q5kUp,
    NanoInt8Q4k,
    NanoInt8Q4kUp,
    NanoInt8Iq4xs,
    NanoInt8Iq4xsUp,
    NanoInt8Iq2s,
    NanoInt8Iq2xs,
    NanoInt8Iq2xsUp,
    NanoInt8Iq2xxs,
    NanoInt8Iq2xxsUp,
    NanoInt8Iq1s,
    /// The same twenty-one over codes of two bytes: a block has the scale `m / 32639`, and each code enters the matrix
    /// unit as an upper and a lower signed byte whose dots are joined as `256 upper + lower`. Up to 32 token rows a wave.
    NanoInt16Quantize,
    NanoInt16Q8,
    NanoInt16Q8Up,
    NanoInt16Mxfp4,
    NanoInt16Mxfp4Up,
    /// `NanoInt8Mxfp4` over a matrix that lies by its columns (`tenta_execution_artifact::turn_mxfp4_tiles`).
    NanoInt8Mxfp4Turned,
    /// `NanoInt16Mxfp4` over such a matrix, of which it reads the columns of the live neurons of up to four token rows.
    NanoInt16Mxfp4Live,
    NanoInt16Mxfp4Picked,
    NanoInt16Q6k,
    NanoInt16Q6kUp,
    NanoInt16Iq3s,
    NanoInt16Iq3xxs,
    NanoInt16Q5k,
    NanoInt16Q5kUp,
    NanoInt16Q4k,
    NanoInt16Q4kUp,
    NanoInt16Iq4xs,
    NanoInt16Iq4xsUp,
    NanoInt16Iq2s,
    NanoInt16Iq2xs,
    NanoInt16Iq2xsUp,
    NanoInt16Iq2xxs,
    NanoInt16Iq2xxsUp,
    NanoInt16Iq1s,
    /// The update of Nano's three residual streams and one or two normalized reads of them, a lane a row.
    NanoRowsVisit,
    /// The weighted sum of the expert rows of a token that one card has.
    NanoRowsCombine,
    /// The normalized sum of two cards' parts of a token's experts.
    NanoRowsJoin,
    /// The causal convolution of a recurrent layer's projected rows, and the unit norm of its queries and keys.
    NanoRowsMix,
    /// One head of an attention row folded over the cards.
    NanoRowsFold,
    /// The maximum and counts of each group of 2,048 readout words on one Nano card.
    NanoPickPeaks,
    /// The greedy selection and record from both cards' readout peaks.
    NanoPickGreedy,
    NanoSamplePeak,
    NanoSampleMass,
    NanoSampleDraw,
    NanoSampleSend,
    /// The ten experts of a token row, their weights, and where each card finds their matrices.
    NanoStepRoute,
    /// The exponents of a token row's decays from its router weights.
    NanoStepRates,
    /// A row's query, and its key, value and index row in the block its position stands in.
    NanoStepStore,
    /// [`Self::NanoStepVisit`] and [`Self::NanoStepCombine`] with many waves a row, for a step of few.
    NanoLoneVisit,
    NanoLoneCombine,
    /// The residual streams of a token row past one block, and what the next one reads.
    NanoStepVisit,
    /// A row's ten expert rows, weighted, added up and normalized.
    NanoStepCombine,
    /// [`Self::NanoRowsMix`] for one row a seat, each with the history of its own record.
    NanoStepMix,
    /// [`Self::NanoDelta`] for one row a seat, each over the state of its own record.
    NanoStepDelta,
    /// One head of a recurrent row, gated and normalized, as words and as codes.
    NanoStepNorm,
    /// The slots of a short row's positions, in their order.
    NanoStepOrder,
    /// The rows of each expert a pass picked, as the records of its two products.
    NanoStepGather,
    /// Token embeddings from the file's own `Q8_0` rows.
    NanoStepEmbedQ8,
    /// Token embeddings from `Q4_K` rows.
    NanoStepEmbedQ4k,
    /// Token embeddings from `Q5_K` rows.
    NanoStepEmbedQ5k,
    /// Token embeddings from `Q6_K` rows.
    NanoStepEmbedQ6k,
    /// Token embeddings from BF16 rows.
    NanoStepEmbedBf16,
    /// The norm of a residual row in front of the index's query matrix.
    NanoSparseNorm,
    /// Rows of query heads with the heads of a column together.
    NanoSparseTurn,
    /// The index scores of 128 positions for two rows a wave, as sorted words.
    NanoSparseScores,
    /// F32 or BF16 matrix rows by FP32 token rows on the BF16 matrix unit: [`NANO_BF16_ROWS`] of them by sixteen a wave.
    NanoBf16Product,
    /// BF16 rows by FP32 token rows, [`NANO_BF16_ROWS`] of each a workgroup, in the order of `NanoBf16Product`. The token rows are
    /// rounded to the nearest even, and one with a value or a sum that is not finite gets a one in its fault word.
    NanoBf16Grouped,
    /// `NanoBf16Grouped` whose sums are activated.
    NanoBf16GroupedUp,
    /// MXFP4 expert rows by BF16 token rows, up to sixty-four of them by [`NANO_BF16_EXPERT_ROWS`] a workgroup, as FP32 rows. Every block
    /// of 32 columns is summed on the BF16 matrix unit before its scale.
    NanoBf16Expert,
    /// The same by listed FP32 token rows, which it rounds to the nearest even, with its sums activated and left as BF16 rows.
    NanoBf16ExpertUp,
    /// The index's queries as E4M3 codes, a row a workgroup, and the scores over them on the matrix unit: 512 positions of
    /// 32 rows a wave.
    NanoSparseSeek,
    NanoSparseMatch,
    NanoSparseWeigh,
    NanoSparseGather,
    /// The 2,048 visible positions of a row with the largest scores, as a list for each of two cards.
    NanoSparseSelect,
    /// The dots of a row's sixteen heads with 64 listed positions a wave.
    NanoSparseDots,
    /// The softmax weights of a row's listed positions, and each head's peak and mass.
    NanoSparseShares,
    /// The weighted sums of a row's listed values, 128 columns a wave.
    NanoSparseSums,
    /// The runs of a lone row's sums, added up in their order.
    NanoSparseJoin,
    NanoHeadJoin,
    NanoHeadKept,
    NanoUnsureMix,
    NanoUnsureDelta,
    NanoCoarseCodes,
    NanoCoarseRanks,
    NanoCoarseList,
    NanoCoarseRows,
    NanoCoarsePick,
}

impl Program {
    /// How many programs there are. A forty-seventh joins [`Self::ALL`] or the count refuses to match.
    pub const COUNT: usize = 448;

    /// Every program, in the order their code objects sit in the shared buffer.
    ///
    /// The order is the declaration order and [`Self::index`] is the position in it, so a
    /// program added anywhere but the end moves the descriptors of the ones after it — which is
    /// safe, because nothing outside this file writes an index down.
    pub const ALL: [Self; Self::COUNT] = [
        Self::RmsBatched,
        Self::RmsSum,
        Self::Q8Quantize,
        Self::AttentionFlash,
        Self::AttentionFlashInt4Keys,
        Self::AttentionFlashInt4KeysFp8Values,
        Self::AttentionFlashFp8KeysFp8Values,
        Self::AttentionFlashFp8KeysFp8ValuesH4,
        Self::AttentionFlashFp8KeysFp8ValuesH8,
        Self::AttentionFlashFp8KeysFp8ValuesH12,
        Self::AttentionFlashFp8KeysFp8ValuesH16,
        Self::AttentionDecode,
        Self::AttentionDecodeFused,
        Self::AttentionDecodeFusedFp8,
        Self::AttentionDecodeFusedFp8H4,
        Self::AttentionDecodeFusedFp8H8,
        Self::AttentionDecodeFusedFp8H12,
        Self::AttentionDecodeFusedFp8H16,
        Self::AttentionDecodeRows,
        Self::AttentionDecodeRowsFp8,
        Self::AttentionDecodeRowsFp8H4,
        Self::AttentionDecodeRowsFp8H8,
        Self::AttentionDecodeRowsFp8H12,
        Self::AttentionDecodeRowsFp8H16,
        Self::AttentionWideRows,
        Self::AttentionDecodeInt4Keys,
        Self::AttentionDecodeInt4KeysFp8Values,
        Self::PrefillHalf,
        Self::Q4GemmF16,
        Self::Q4GemmF16T48,
        Self::Q40GemmF16,
        Self::Q40GemmF16T48,
        Self::Q40GemmF16T128,
        Self::Q6GemmF16,
        Self::Q6GemmF16T48,
        Self::Q4GemmF16T32,
        Self::Q40GemmF16T32,
        Self::Q6GemmF16T32,
        Self::Q4GemmF16T16,
        Self::Q40GemmF16T16,
        Self::Q40GemmF16T1c,
        Self::Q4LoneRow,
        Self::Q4LoneRowC,
        Self::Q6GemmF16T16,
        Self::RotaryBatched,
        Self::RotaryHalf,
        Self::RotaryInt4,
        Self::KvAppendBatched,
        Self::KvAppendBatchedInt4Keys,
        Self::KvAppendBatchedInt4KeysFp8Values,
        Self::GatedSiluQ8,
        Self::F32Add,
        Self::EmbedGather,
        Self::F32Argmax,
        Self::Q4GemvWave32,
        Self::Q6Gemv,
        Self::SiluHalf,
        Self::HeadNormRotary,
        Self::HeadNormRotaryRows,
        Self::RotaryPairsTable,
        Self::RowMean,
        Self::KvAppendBatched512,
        Self::KvAppendBatched512Indexed,
        Self::KvAppendBatched256Indexed,
        Self::KvAppendBatched256,
        Self::AttentionFlashH64x32Bidirectional,
        Self::AttentionFlashDflash,
        Self::DflashConv,
        Self::AttentionFlashDspine,
        Self::AttentionFlashDspineSeats,
        Self::AttentionFlashDspineSeatsH16,
        Self::AttentionFlashGemma4DflashSlidingSeats,
        Self::AttentionFlashGemma4DflashFullSeats,
        Self::AttentionFlashGemma4DflashRankSlidingSeats,
        Self::AttentionFlashGemma4DflashRankFullSeats,
        Self::AttentionFlashGemma4Dflash12bSlidingSeats,
        Self::AttentionFlashGemma4Dflash12bFullSeats,
        Self::AttentionFlashGemma4Dflash12bRankSlidingSeats,
        Self::AttentionFlashGemma4Dflash12bRankFullSeats,
        Self::AttentionFlashMuseDflashSeats,
        Self::AttentionFlashMuseDflashRankSeats,
        Self::AttentionFlashDspineSeatsH8,
        Self::AttentionFlashQwen4DflashSlidingSeats,
        Self::AttentionFlashQwen4DflashRankSlidingSeats,
        Self::DspineRowScale,
        Self::DspineMessage,
        Self::DspineFinish,
        Self::DspineRankSum,
        Self::DspineResolve,
        Self::F32Top16,
        Self::CopyFlat,
        Self::PrefetchLines,
        Self::Q4GemvC2,
        Self::RmsRow,
        Self::RmsRowSigmoid,
        Self::RmsRows,
        Self::RmsRowsSigmoid,
        Self::RmsRowWide,
        Self::L2Row,
        Self::Elementwise,
        Self::StreamPleConv,
        Self::StreamPleGate,
        Self::StreamOps,
        Self::StreamNorm,
        Self::RotaryPartial,
        Self::RotaryImrope,
        Self::ConvCausal,
        Self::DeltaRule,
        Self::DeltaRuleSigmoid,
        Self::DeltaRuleF16,
        Self::DeltaChunked,
        Self::DeltaWmma,
        Self::DeltaSplit,
        Self::AttentionWide,
        Self::AttentionWideIndexed,
        Self::AttentionWideIndexedKv1,
        Self::AttentionWideInt4KeysFp8Values,
        Self::AttentionWideTiled,
        Self::AttentionFlashWide,
        Self::AttentionFlashWideInt4KeysFp8Values,
        Self::Q8GemmF16,
        Self::Q4GemmF16T1,
        Self::Q4GemmF16T1c,
        Self::Q6GemmF16T1,
        Self::Q6GemmF16T1c,
        Self::Q8GemmF16T1,
        Self::Q8GemmF16T1Ahead,
        Self::Q8GemmF16T16,
        Self::Q8GemmF16T32,
        Self::HalfFlat,
        Self::SiluHalfFlat,
        Self::SiluHalfFlatMx,
        Self::HalfFlatMx,
        Self::HeadNormRotaryFp8,
        Self::SigmoidGateHalfMx,
        Self::Q8GemvF16,
        Self::Q4GemvF16,
        Self::Q4GemvF16C2,
        Self::NucleusSampling,
        Self::Nvfp4GemmF16,
        Self::Nvfp4GemmF16T1,
        Self::Nvfp4GemmF16T16,
        Self::Nvfp4GemmF16T32,
        Self::Mxfp4GemmF16,
        Self::Mxfp4GemmF16T48,
        Self::Mxfp4GemmF16T1,
        Self::Mxfp4GemmF16T16,
        Self::Mxfp4GemmF16T16Glu,
        Self::Mxfp4GemmF16T64Glu,
        Self::Bf16Rerank,
        Self::Q6Rerank,
        Self::Mxfp4GemmF16T32,
        Self::Mxfp4GemmF16T256,
        Self::Mxfp4GemmF16T64,
        Self::Mxfp4GemmF16T256Glu,
        Self::MxQuantizeHalf,
        Self::Fp8QuantizeHalf,
        Self::SiluHalfFlatFp8,
        Self::Bf16GemmF16,
        Self::Bf16GemmF16T1,
        Self::Bf16GemmF16T16,
        Self::Bf16GemmF16T32,
        Self::F16GemmF16,
        Self::F16GemmF16T32,
        Self::F16GemmF16T16,
        Self::F16GemmF16T128,
        Self::EmbedGatherBf16,
        Self::Mxfp4Fp8CostProbe,
        Self::EmbedGatherQ8,
        Self::Q5GemmF16,
        Self::Q5GemmF16T48,
        Self::Q5GemmF16T32,
        Self::Q5GemmF16T16,
        Self::Q5GemmF16T1,
        Self::AttentionFlashH128,
        Self::AttentionFlashH128x32,
        Self::AttentionFlashWideH12,
        Self::AttentionFlashWideH6,
        Self::AttentionFlashWideQ8,
        Self::AttentionFlashWideQ4,
        Self::AttentionFlashWideQ16,
        Self::AttentionFlashWideQ16Kv2,
        Self::AttentionHeadRowsQ16Kv2,
        Self::AttentionFlashWideQ8Kv1,
        Self::AttentionHeadRowsQ8Kv1,
        Self::AttentionFlashH4,
        Self::AttentionFlashH8,
        Self::AttentionFlashH12,
        Self::AttentionFlashH16,
        Self::AttentionDecodeFusedH4,
        Self::AttentionDecodeFusedH8,
        Self::AttentionDecodeFusedH12,
        Self::AttentionDecodeFusedH16,
        Self::AttentionDecodeRowsH4,
        Self::AttentionDecodeRowsH8,
        Self::AttentionDecodeRowsH12,
        Self::AttentionDecodeRowsH16,
        Self::KvAppendBatched128,
        Self::KvAppendBatched384,
        Self::RotaryBatchedHeads,
        Self::AttentionFlashFp8,
        Self::AttentionFlashFp8H12,
        Self::AttentionFlashFp8H6,
        Self::AttentionFlashFp8Cache,
        Self::AttentionFlashFp8CacheH12,
        Self::AttentionFlashFp8CacheH6,
        Self::MxActivationFp8Maximum,
        Self::MxActivationFp8,
        Self::RmsFp8,
        Self::HalfFp8,
        Self::Mxfp4W4a8T256,
        Self::Q40W4a8T256,
        Self::MlxAffineQ4W4a8T256,
        Self::Mxfp4W4a8R32T16,
        Self::Mxfp4W4a8R64T16,
        Self::Mxfp4W4a8R64T64,
        Self::Fp8ChannelActivation,
        Self::Fp8ChannelMaximum,
        Self::Fp8ChannelT256,
        Self::Fp8ChannelR32T16,
        Self::Fp8ChannelR64T16,
        Self::Fp8ChannelR64T64,
        Self::Nvfp4GemmF16T256,
        Self::AttentionFp8Fold,
        Self::AttentionFp8,
        Self::AttentionFp8Shared3,
        Self::AttentionFp8Shared4,
        Self::AttentionFp8Shared5,
        Self::AttentionFp8Shared6,
        Self::KvAppendFp8H128,
        Self::KvAppendFp8H128Keys1,
        Self::KvAppendFp8H128Keys2,
        Self::KvAppendFp8H128Keys3,
        Self::KvAppendFp8H128Keys4,
        Self::KvAppendFp8R1024,
        Self::KvAppendFp8R512,
        Self::KvAppendFp8R256,
        Self::EmbedGatherQ4,
        Self::EmbedGatherQ5,
        Self::EmbedGatherQ6,
        Self::MlxAffineQ2GemmF16,
        Self::MlxAffineQ2GemmF16T32,
        Self::MlxAffineQ2GemmF16T16,
        Self::MlxAffineQ2GemmF16T1,
        Self::MlxAffineQ3GemmF16,
        Self::MlxAffineQ3GemmF16T32,
        Self::MlxAffineQ3GemmF16T16,
        Self::MlxAffineQ3GemmF16T1,
        Self::MlxAffineQ4GemmF16,
        Self::MlxAffineQ4GemmF16T32,
        Self::MlxAffineQ4GemmF16T16,
        Self::Q4kStepGemmF16,
        Self::Q4kStepGemmF16T32,
        Self::Q4kStepGemmF16T16,
        Self::Q4kInt8Quantize,
        Self::Q4kInt8T32,
        Self::Q4kInt8C32,
        Self::Q4kInt8T64,
        Self::Q4kInt8C64,
        Self::Q4kInt8T128,
        Self::Q4kInt8C128,
        Self::Q4kInt8D16,
        Self::Q4kInt8Compact,
        Self::MlxAffineQ4GemmF16T1,
        Self::MlxAffineQ4GemmF16T1c,
        Self::MlxAffineQ5GemmF16,
        Self::MlxAffineQ5GemmF16T32,
        Self::MlxAffineQ5GemmF16T16,
        Self::MlxAffineQ5GemmF16T1,
        Self::MlxAffineQ6GemmF16,
        Self::MlxAffineQ6GemmF16T32,
        Self::MlxAffineQ6GemmF16T16,
        Self::MlxAffineQ6GemmF16T1,
        Self::MlxAffineQ8GemmF16,
        Self::MlxAffineQ8GemmF16T32,
        Self::MlxAffineQ8GemmF16T16,
        Self::MlxAffineQ8GemmF16T1,
        Self::MlxAffineQ8GemmF16T1c,
        Self::MlxAffineGather,
        Self::AttentionFlashGemmaSliding,
        Self::AttentionFlashGemmaFull,
        Self::GeluTanhHalf,
        Self::Stamp,
        Self::PrefillHalfMx,
        Self::SiluHalfMx,
        Self::AttentionWideGrid,
        Self::AttentionFlashWideGrid,
        Self::AttentionFlashWideGridH12,
        Self::AttentionFlashWideGridH6,
        Self::AttentionGridMerge,
        Self::CopyList,
        Self::F32ArgmaxPick,
        Self::F32SampledPick,
        Self::F32SpeculativePick,
        Self::ChainIds,
        Self::F32MaskWords,
        Self::AttentionFlashMha128,
        Self::KvAppendBatched2048,
        Self::AttentionDecodeMha128,
        Self::AttentionDecodeRowsMha128,
        Self::AttentionFlashMha128H4,
        Self::AttentionFlashMha128H8,
        Self::AttentionFlashH128x32H16,
        Self::AttentionFlashH128x32H8,
        Self::AttentionDecodeMha128H4,
        Self::AttentionDecodeMha128H8,
        Self::AttentionDecodeRowsMha128H4,
        Self::AttentionDecodeRowsMha128H8,
        Self::CopyColumns,
        Self::ExchangeFlags,
        Self::SyncProbe,
        Self::VoxOps,
        Self::AttentionFlashVoxSeats,
        Self::AttentionFlashVoxBidirectionalSeats,
        Self::Phases,
        Self::PhaseQ8GemmF16T1,
        Self::PhaseMoeRoutePartialsE256,
        Self::PhaseMoeRouteE256Shared,
        Self::PhaseQ4GemmF16ExpertsGluT1,
        Self::PhaseQ4GemmF16ExpertsT1,
        Self::PhaseExchangeFlags,
        Self::PhaseStreamNorm,
        Self::PhaseBf16GemmF16T1,
        Self::PhaseConvCausal,
        Self::PhasePrefetchLines,
        Self::PhaseElementwise,
        Self::MoeRoute,
        Self::MoeRouteE256Shared,
        Self::MoeRoutePartialsE256,
        Self::MoeRoutePartialsE256Rows,
        Self::MoeGroup,
        Self::MoeGroupE256,
        Self::QsaIndexSelect,
        Self::QsaIndexScores,
        Self::QsaIndexPrep,
        Self::MoeGatherHalf,
        Self::Q4GemmF16Experts,
        Self::Q4GemmF16ExpertsT1,
        Self::Q4GemmF16ExpertsGlu,
        Self::Q4GemmF16ExpertsGluT1,
        Self::Q6GemmF16Experts,
        Self::MoeCombine,
        Self::NanoDelta,
        Self::NanoProduct,
        Self::NanoGridProduct,
        Self::NanoBookProduct,
        Self::NanoProductTiles,
        Self::NanoExpertTiles,
        Self::NanoWideTiles,
        Self::NanoInt8Quantize,
        Self::NanoInt8Q8,
        Self::NanoInt8Q8Up,
        Self::NanoInt8Mxfp4,
        Self::NanoInt8Mxfp4Up,
        Self::NanoInt8Q6k,
        Self::NanoInt8Q6kUp,
        Self::NanoInt8Iq3s,
        Self::NanoInt8Iq3xxs,
        Self::NanoInt8Q5k,
        Self::NanoInt8Q5kUp,
        Self::NanoInt8Q4k,
        Self::NanoInt8Q4kUp,
        Self::NanoInt8Iq4xs,
        Self::NanoInt8Iq4xsUp,
        Self::NanoInt8Iq2s,
        Self::NanoInt8Iq2xs,
        Self::NanoInt8Iq2xsUp,
        Self::NanoInt8Iq2xxs,
        Self::NanoInt8Iq2xxsUp,
        Self::NanoInt8Iq1s,
        Self::NanoInt16Quantize,
        Self::NanoInt16Q8,
        Self::NanoInt16Q8Up,
        Self::NanoInt16Mxfp4,
        Self::NanoInt16Mxfp4Up,
        Self::NanoInt8Mxfp4Turned,
        Self::NanoInt16Mxfp4Live,
        Self::NanoInt16Mxfp4Picked,
        Self::NanoInt16Q6k,
        Self::NanoInt16Q6kUp,
        Self::NanoInt16Iq3s,
        Self::NanoInt16Iq3xxs,
        Self::NanoInt16Q5k,
        Self::NanoInt16Q5kUp,
        Self::NanoInt16Q4k,
        Self::NanoInt16Q4kUp,
        Self::NanoInt16Iq4xs,
        Self::NanoInt16Iq4xsUp,
        Self::NanoInt16Iq2s,
        Self::NanoInt16Iq2xs,
        Self::NanoInt16Iq2xsUp,
        Self::NanoInt16Iq2xxs,
        Self::NanoInt16Iq2xxsUp,
        Self::NanoInt16Iq1s,
        Self::NanoRowsVisit,
        Self::NanoRowsCombine,
        Self::NanoRowsJoin,
        Self::NanoRowsMix,
        Self::NanoRowsFold,
        Self::NanoPickPeaks,
        Self::NanoPickGreedy,
        Self::NanoSamplePeak,
        Self::NanoSampleMass,
        Self::NanoSampleDraw,
        Self::NanoSampleSend,
        Self::NanoStepRoute,
        Self::NanoStepRates,
        Self::NanoStepStore,
        Self::NanoLoneVisit,
        Self::NanoLoneCombine,
        Self::NanoStepVisit,
        Self::NanoStepCombine,
        Self::NanoStepMix,
        Self::NanoStepDelta,
        Self::NanoStepNorm,
        Self::NanoStepOrder,
        Self::NanoStepGather,
        Self::NanoStepEmbedQ8,
        Self::NanoStepEmbedQ4k,
        Self::NanoStepEmbedQ5k,
        Self::NanoStepEmbedQ6k,
        Self::NanoStepEmbedBf16,
        Self::NanoSparseNorm,
        Self::NanoSparseTurn,
        Self::NanoSparseScores,
        Self::NanoBf16Product,
        Self::NanoBf16Grouped,
        Self::NanoBf16GroupedUp,
        Self::NanoBf16Expert,
        Self::NanoBf16ExpertUp,
        Self::NanoSparseSeek,
        Self::NanoSparseMatch,
        Self::NanoSparseWeigh,
        Self::NanoSparseGather,
        Self::NanoSparseSelect,
        Self::NanoSparseDots,
        Self::NanoSparseShares,
        Self::NanoSparseSums,
        Self::NanoSparseJoin,
        Self::NanoHeadJoin,
        Self::NanoHeadKept,
        Self::NanoUnsureMix,
        Self::NanoUnsureDelta,
        Self::NanoCoarseCodes,
        Self::NanoCoarseRanks,
        Self::NanoCoarseList,
        Self::NanoCoarseRows,
        Self::NanoCoarsePick,
    ];

    /// Where this program's descriptor sits.
    #[must_use]
    pub fn index(self) -> usize {
        Self::ALL
            .iter()
            .position(|program| *program == self)
            .expect("every program is in ALL")
    }

    /// **The name a probe, a plan or a diagnostic names this program by.**
    ///
    /// The variant's own name, which is the program's name, which is the emitter's name — the
    /// three cannot come apart, and `every_variant_is_named_after_its_program` is why.
    #[must_use]
    pub fn name(self) -> String {
        format!("{self:?}")
    }

    /// The name of the emitter that builds this program, which is also this variant's own name in
    /// snake case. Read by the test that keeps the two from drifting.
    #[must_use]
    pub const fn emitter(self) -> &'static str {
        match self {
            Self::RmsBatched => "emit_rms_batched",
            Self::RmsSum => "emit_rms_sum",
            Self::Q8Quantize => "emit_q8_quantize",
            Self::AttentionFlash => "emit_attention_flash",
            Self::AttentionFlashInt4Keys => "emit_attention_flash_int4_keys",
            Self::AttentionFlashInt4KeysFp8Values => "emit_attention_flash_int4_keys_fp8_values",
            Self::AttentionFlashFp8KeysFp8Values => "emit_attention_flash_fp8_keys_fp8_values",
            Self::AttentionFlashFp8KeysFp8ValuesH4 => "emit_attention_flash_fp8_keys_fp8_values_h4",
            Self::AttentionFlashFp8KeysFp8ValuesH8 => "emit_attention_flash_fp8_keys_fp8_values_h8",
            Self::AttentionFlashFp8KeysFp8ValuesH12 => {
                "emit_attention_flash_fp8_keys_fp8_values_h12"
            }
            Self::AttentionFlashFp8KeysFp8ValuesH16 => {
                "emit_attention_flash_fp8_keys_fp8_values_h16"
            }
            Self::AttentionDecode => "emit_attention_decode",
            Self::AttentionDecodeFused => "emit_attention_decode_fused",
            Self::AttentionDecodeFusedFp8 => "emit_attention_decode_fused_fp8",
            Self::AttentionDecodeFusedFp8H4 => "emit_attention_decode_fused_fp8_h4",
            Self::AttentionDecodeFusedFp8H8 => "emit_attention_decode_fused_fp8_h8",
            Self::AttentionDecodeFusedFp8H12 => "emit_attention_decode_fused_fp8_h12",
            Self::AttentionDecodeFusedFp8H16 => "emit_attention_decode_fused_fp8_h16",
            Self::AttentionDecodeRows => "emit_attention_decode_rows",
            Self::AttentionDecodeRowsFp8 => "emit_attention_decode_rows_fp8",
            Self::AttentionDecodeRowsFp8H4 => "emit_attention_decode_rows_fp8_h4",
            Self::AttentionDecodeRowsFp8H8 => "emit_attention_decode_rows_fp8_h8",
            Self::AttentionDecodeRowsFp8H12 => "emit_attention_decode_rows_fp8_h12",
            Self::AttentionDecodeRowsFp8H16 => "emit_attention_decode_rows_fp8_h16",
            Self::AttentionWideRows => "emit_attention_wide_rows",
            Self::AttentionDecodeInt4Keys => "emit_attention_decode_int4_keys",
            Self::AttentionDecodeInt4KeysFp8Values => "emit_attention_decode_int4_keys_fp8_values",
            Self::PrefillHalf => "emit_prefill_half",
            Self::Q4GemmF16 => "emit_q4_gemm_f16",
            Self::Q4GemmF16T48 => "emit_q4_gemm_f16_t48",
            Self::Q40GemmF16 => "emit_q40_gemm_f16",
            Self::Q40GemmF16T48 => "emit_q40_gemm_f16_t48",
            Self::Q40GemmF16T128 => "emit_q40_gemm_f16_t128",
            Self::Q6GemmF16 => "emit_q6_gemm_f16",
            Self::Q6GemmF16T48 => "emit_q6_gemm_f16_t48",
            Self::Q4GemmF16T32 => "emit_q4_gemm_f16_t32",
            Self::Q40GemmF16T32 => "emit_q40_gemm_f16_t32",
            Self::Q6GemmF16T32 => "emit_q6_gemm_f16_t32",
            Self::Q4GemmF16T16 => "emit_q4_gemm_f16_t16",
            Self::Q40GemmF16T16 => "emit_q40_gemm_f16_t16",
            Self::Q40GemmF16T1c => "emit_q40_gemm_f16_t1c",
            Self::Q4LoneRow => "emit_q4_lone_row",
            Self::Q4LoneRowC => "emit_q4_lone_row_c",
            Self::Q6GemmF16T16 => "emit_q6_gemm_f16_t16",
            Self::RotaryBatched => "emit_rotary_batched",
            Self::RotaryHalf => "emit_rotary_half",
            Self::RotaryInt4 => "emit_rotary_int4",
            Self::KvAppendBatched => "emit_kv_append_batched",
            Self::KvAppendBatchedInt4Keys => "emit_kv_append_batched_int4_keys",
            Self::KvAppendBatchedInt4KeysFp8Values => "emit_kv_append_batched_int4_keys_fp8_values",
            Self::GatedSiluQ8 => "emit_gated_silu_q8",
            Self::F32Add => "emit_f32_add",
            Self::EmbedGather => "emit_embed_gather",
            Self::F32Argmax => "emit_f32_argmax",
            Self::F32ArgmaxPick => "emit_f32_argmax_pick",
            Self::F32SampledPick => "emit_f32_sampled_pick",
            Self::F32SpeculativePick => "emit_f32_speculative_pick",
            Self::ChainIds => "emit_chain_ids",
            Self::F32MaskWords => "emit_f32_mask_words",
            Self::Q4GemvWave32 => "emit_q4_gemv_wave32",
            Self::Q6Gemv => "emit_q6_gemv",
            Self::SiluHalf => "emit_silu_half",
            Self::HeadNormRotary => "emit_head_norm_rotary",
            Self::HeadNormRotaryRows => "emit_head_norm_rotary_rows",
            Self::RotaryPairsTable => "emit_rotary_pairs_table",
            Self::RowMean => "emit_row_mean",
            Self::KvAppendBatched512 => "emit_kv_append_batched512",
            Self::KvAppendBatched512Indexed => "emit_kv_append_batched512_indexed",
            Self::KvAppendBatched256Indexed => "emit_kv_append_batched256_indexed",
            Self::KvAppendBatched256 => "emit_kv_append_batched256",
            Self::AttentionFlashH64x32Bidirectional => "emit_attention_flash_h64x32_bidirectional",
            Self::AttentionFlashDflash => "emit_attention_flash_dflash",
            Self::DflashConv => "emit_dflash_conv",
            Self::AttentionFlashDspine => "emit_attention_flash_dspine",
            Self::AttentionFlashDspineSeats => "emit_attention_flash_dspine_seats",
            Self::AttentionFlashDspineSeatsH16 => "emit_attention_flash_dspine_seats_h16",
            Self::AttentionFlashGemma4DflashSlidingSeats => {
                "emit_attention_flash_gemma4_dflash_sliding_seats"
            }
            Self::AttentionFlashGemma4DflashFullSeats => {
                "emit_attention_flash_gemma4_dflash_full_seats"
            }
            Self::AttentionFlashGemma4DflashRankSlidingSeats => {
                "emit_attention_flash_gemma4_dflash_rank_sliding_seats"
            }
            Self::AttentionFlashGemma4DflashRankFullSeats => {
                "emit_attention_flash_gemma4_dflash_rank_full_seats"
            }
            Self::AttentionFlashGemma4Dflash12bSlidingSeats => {
                "emit_attention_flash_gemma4_dflash12b_sliding_seats"
            }
            Self::AttentionFlashGemma4Dflash12bFullSeats => {
                "emit_attention_flash_gemma4_dflash12b_full_seats"
            }
            Self::AttentionFlashGemma4Dflash12bRankSlidingSeats => {
                "emit_attention_flash_gemma4_dflash12b_rank_sliding_seats"
            }
            Self::AttentionFlashGemma4Dflash12bRankFullSeats => {
                "emit_attention_flash_gemma4_dflash12b_rank_full_seats"
            }
            Self::AttentionFlashMuseDflashSeats => "emit_attention_flash_muse_dflash_seats",
            Self::AttentionFlashMuseDflashRankSeats => {
                "emit_attention_flash_muse_dflash_rank_seats"
            }
            Self::AttentionFlashDspineSeatsH8 => "emit_attention_flash_dspine_seats_h8",
            Self::AttentionFlashQwen4DflashSlidingSeats => {
                "emit_attention_flash_qwen4_dflash_sliding_seats"
            }
            Self::AttentionFlashQwen4DflashRankSlidingSeats => {
                "emit_attention_flash_qwen4_dflash_rank_sliding_seats"
            }
            Self::DspineRowScale => "emit_dspine_row_scale",
            Self::DspineMessage => "emit_dspine_message",
            Self::DspineFinish => "emit_dspine_finish",
            Self::DspineRankSum => "emit_dspine_rank_sum",
            Self::DspineResolve => "emit_dspine_resolve",
            Self::F32Top16 => "emit_f32_top16",
            Self::CopyFlat => "emit_copy_flat",
            Self::PrefetchLines => "emit_prefetch_lines",
            Self::Q4GemvC2 => "emit_q4_gemv_c2",
            Self::AttentionFlashGemmaSliding => "emit_attention_flash_gemma_sliding",
            Self::AttentionFlashGemmaFull => "emit_attention_flash_gemma_full",
            Self::GeluTanhHalf => "emit_gelu_tanh_half",
            Self::Stamp => "emit_stamp",
            Self::PrefillHalfMx => "emit_prefill_half_mx",
            Self::SiluHalfMx => "emit_silu_half_mx",
            Self::RmsRow => "emit_rms_row",
            Self::RmsRowSigmoid => "emit_rms_row_sigmoid",
            Self::RmsRows => "emit_rms_rows",
            Self::RmsRowsSigmoid => "emit_rms_rows_sigmoid",
            Self::RmsRowWide => "emit_rms_row_wide",
            Self::L2Row => "emit_l2_row",
            Self::Elementwise => "emit_elementwise",
            Self::StreamPleConv => "emit_stream_ple_conv",
            Self::StreamPleGate => "emit_stream_ple_gate",
            Self::StreamOps => "emit_stream_ops",
            Self::StreamNorm => "emit_stream_norm",
            Self::RotaryPartial => "emit_rotary_partial",
            Self::RotaryImrope => "emit_rotary_imrope",
            Self::ConvCausal => "emit_conv_causal",
            Self::NanoDelta => "emit_nano_delta",
            Self::NanoProduct => "emit_nano_product",
            Self::NanoGridProduct => "emit_nano_grid_product",
            Self::NanoBookProduct => "emit_nano_book_product",
            Self::NanoProductTiles => "emit_nano_product_tiles",
            Self::NanoExpertTiles => "emit_nano_expert_tiles",
            Self::NanoWideTiles => "emit_nano_wide_tiles",
            Self::NanoInt8Quantize => "emit_nano_int8_quantize",
            Self::NanoInt8Q8 => "emit_nano_int8_q8",
            Self::NanoInt8Q8Up => "emit_nano_int8_q8_up",
            Self::NanoInt8Mxfp4 => "emit_nano_int8_mxfp4",
            Self::NanoInt8Mxfp4Up => "emit_nano_int8_mxfp4_up",
            Self::NanoInt8Q6k => "emit_nano_int8_q6k",
            Self::NanoInt8Q6kUp => "emit_nano_int8_q6k_up",
            Self::NanoInt8Iq3s => "emit_nano_int8_iq3s",
            Self::NanoInt8Iq3xxs => "emit_nano_int8_iq3xxs",
            Self::NanoInt8Q5k => "emit_nano_int8_q5k",
            Self::NanoInt8Q5kUp => "emit_nano_int8_q5k_up",
            Self::NanoInt8Q4k => "emit_nano_int8_q4k",
            Self::NanoInt8Q4kUp => "emit_nano_int8_q4k_up",
            Self::NanoInt8Iq4xs => "emit_nano_int8_iq4xs",
            Self::NanoInt8Iq4xsUp => "emit_nano_int8_iq4xs_up",
            Self::NanoInt8Iq2s => "emit_nano_int8_iq2s",
            Self::NanoInt8Iq2xs => "emit_nano_int8_iq2xs",
            Self::NanoInt8Iq2xsUp => "emit_nano_int8_iq2xs_up",
            Self::NanoInt8Iq2xxs => "emit_nano_int8_iq2xxs",
            Self::NanoInt8Iq2xxsUp => "emit_nano_int8_iq2xxs_up",
            Self::NanoInt8Iq1s => "emit_nano_int8_iq1s",
            Self::NanoInt16Quantize => "emit_nano_int16_quantize",
            Self::NanoInt16Q8 => "emit_nano_int16_q8",
            Self::NanoInt16Q8Up => "emit_nano_int16_q8_up",
            Self::NanoInt16Mxfp4 => "emit_nano_int16_mxfp4",
            Self::NanoInt16Mxfp4Up => "emit_nano_int16_mxfp4_up",
            Self::NanoInt8Mxfp4Turned => "emit_nano_int8_mxfp4_turned",
            Self::NanoInt16Mxfp4Live => "emit_nano_int16_mxfp4_live",
            Self::NanoInt16Mxfp4Picked => "emit_nano_int16_mxfp4_picked",
            Self::NanoInt16Q6k => "emit_nano_int16_q6k",
            Self::NanoInt16Q6kUp => "emit_nano_int16_q6k_up",
            Self::NanoInt16Iq3s => "emit_nano_int16_iq3s",
            Self::NanoInt16Iq3xxs => "emit_nano_int16_iq3xxs",
            Self::NanoInt16Q5k => "emit_nano_int16_q5k",
            Self::NanoInt16Q5kUp => "emit_nano_int16_q5k_up",
            Self::NanoInt16Q4k => "emit_nano_int16_q4k",
            Self::NanoInt16Q4kUp => "emit_nano_int16_q4k_up",
            Self::NanoInt16Iq4xs => "emit_nano_int16_iq4xs",
            Self::NanoInt16Iq4xsUp => "emit_nano_int16_iq4xs_up",
            Self::NanoInt16Iq2s => "emit_nano_int16_iq2s",
            Self::NanoInt16Iq2xs => "emit_nano_int16_iq2xs",
            Self::NanoInt16Iq2xsUp => "emit_nano_int16_iq2xs_up",
            Self::NanoInt16Iq2xxs => "emit_nano_int16_iq2xxs",
            Self::NanoInt16Iq2xxsUp => "emit_nano_int16_iq2xxs_up",
            Self::NanoInt16Iq1s => "emit_nano_int16_iq1s",
            Self::NanoRowsVisit => "emit_nano_rows_visit",
            Self::NanoRowsCombine => "emit_nano_rows_combine",
            Self::NanoRowsJoin => "emit_nano_rows_join",
            Self::NanoRowsMix => "emit_nano_rows_mix",
            Self::NanoRowsFold => "emit_nano_rows_fold",
            Self::NanoPickPeaks => "emit_nano_pick_peaks",
            Self::NanoPickGreedy => "emit_nano_pick_greedy",
            Self::NanoSamplePeak => "emit_nano_sample_peak",
            Self::NanoSampleMass => "emit_nano_sample_mass",
            Self::NanoSampleDraw => "emit_nano_sample_draw",
            Self::NanoSampleSend => "emit_nano_sample_send",
            Self::NanoStepRoute => "emit_nano_step_route",
            Self::NanoStepRates => "emit_nano_step_rates",
            Self::NanoStepStore => "emit_nano_step_store",
            Self::NanoLoneVisit => "emit_nano_lone_visit",
            Self::NanoLoneCombine => "emit_nano_lone_combine",
            Self::NanoStepVisit => "emit_nano_step_visit",
            Self::NanoStepCombine => "emit_nano_step_combine",
            Self::NanoStepMix => "emit_nano_step_mix",
            Self::NanoStepDelta => "emit_nano_step_delta",
            Self::NanoStepNorm => "emit_nano_step_norm",
            Self::NanoStepOrder => "emit_nano_step_order",
            Self::NanoStepGather => "emit_nano_step_gather",
            Self::NanoStepEmbedQ8 => "emit_nano_step_embed_q8",
            Self::NanoStepEmbedQ4k => "emit_nano_step_embed_q4k",
            Self::NanoStepEmbedQ5k => "emit_nano_step_embed_q5k",
            Self::NanoStepEmbedQ6k => "emit_nano_step_embed_q6k",
            Self::NanoStepEmbedBf16 => "emit_nano_step_embed_bf16",
            Self::NanoSparseNorm => "emit_nano_sparse_norm",
            Self::NanoSparseTurn => "emit_nano_sparse_turn",
            Self::NanoSparseScores => "emit_nano_sparse_scores",
            Self::NanoBf16Product => "emit_nano_bf16_product",
            Self::NanoBf16Grouped => "emit_nano_bf16_grouped",
            Self::NanoBf16GroupedUp => "emit_nano_bf16_grouped_up",
            Self::NanoBf16Expert => "emit_nano_bf16_expert",
            Self::NanoBf16ExpertUp => "emit_nano_bf16_expert_up",
            Self::NanoSparseSeek => "emit_nano_sparse_seek",
            Self::NanoSparseMatch => "emit_nano_sparse_match",
            Self::NanoSparseWeigh => "emit_nano_sparse_weigh",
            Self::NanoSparseGather => "emit_nano_sparse_gather",
            Self::NanoSparseSelect => "emit_nano_sparse_select",
            Self::NanoSparseDots => "emit_nano_sparse_dots",
            Self::NanoSparseShares => "emit_nano_sparse_shares",
            Self::NanoSparseSums => "emit_nano_sparse_sums",
            Self::NanoSparseJoin => "emit_nano_sparse_join",
            Self::NanoHeadJoin => "emit_nano_head_join",
            Self::NanoHeadKept => "emit_nano_head_kept",
            Self::NanoUnsureMix => "emit_nano_unsure_mix",
            Self::NanoUnsureDelta => "emit_nano_unsure_delta",
            Self::NanoCoarseCodes => "emit_nano_coarse_codes",
            Self::NanoCoarseRanks => "emit_nano_coarse_ranks",
            Self::NanoCoarseList => "emit_nano_coarse_list",
            Self::NanoCoarseRows => "emit_nano_coarse_rows",
            Self::NanoCoarsePick => "emit_nano_coarse_pick",
            Self::DeltaRule => "emit_delta_rule",
            Self::DeltaRuleSigmoid => "emit_delta_rule_sigmoid",
            Self::DeltaRuleF16 => "emit_delta_rule_f16",
            Self::DeltaChunked => "emit_delta_chunked",
            Self::DeltaWmma => "emit_delta_wmma",
            Self::DeltaSplit => "emit_delta_split",
            Self::AttentionWide => "emit_attention_wide",
            Self::AttentionWideIndexed => "emit_attention_wide_indexed",
            Self::AttentionWideIndexedKv1 => "emit_attention_wide_indexed_kv1",
            Self::AttentionWideInt4KeysFp8Values => "emit_attention_wide_int4_keys_fp8_values",
            Self::AttentionWideTiled => "emit_attention_wide_tiled",
            Self::AttentionFlashWide => "emit_attention_flash_wide",
            Self::AttentionFlashWideInt4KeysFp8Values => {
                "emit_attention_flash_wide_int4_keys_fp8_values"
            }
            Self::Q8GemmF16 => "emit_q8_gemm_f16",
            Self::Q4GemmF16T1 => "emit_q4_gemm_f16_t1",
            Self::Q4GemmF16T1c => "emit_q4_gemm_f16_t1c",
            Self::Q6GemmF16T1 => "emit_q6_gemm_f16_t1",
            Self::Q6GemmF16T1c => "emit_q6_gemm_f16_t1c",
            Self::Q8GemmF16T1 => "emit_q8_gemm_f16_t1",
            Self::Q8GemmF16T1Ahead => "emit_q8_gemm_f16_t1_ahead",
            Self::Q8GemmF16T16 => "emit_q8_gemm_f16_t16",
            Self::Q8GemmF16T32 => "emit_q8_gemm_f16_t32",
            Self::HalfFlat => "emit_half_flat",
            Self::SiluHalfFlat => "emit_silu_half_flat",
            Self::SiluHalfFlatMx => "emit_silu_half_flat_mx",
            Self::HalfFlatMx => "emit_half_flat_mx",
            Self::HeadNormRotaryFp8 => "emit_head_norm_rotary_fp8",
            Self::SigmoidGateHalfMx => "emit_sigmoid_gate_half_mx",
            Self::Q8GemvF16 => "emit_q8_gemv_f16",
            Self::Q4GemvF16 => "emit_q4_gemv_f16",
            Self::Q4GemvF16C2 => "emit_q4_gemv_f16_c2",
            Self::NucleusSampling => "emit_nucleus_sampling",
            Self::Nvfp4GemmF16 => "emit_nvfp4_gemm_f16",
            Self::Nvfp4GemmF16T1 => "emit_nvfp4_gemm_f16_t1",
            Self::Nvfp4GemmF16T16 => "emit_nvfp4_gemm_f16_t16",
            Self::Nvfp4GemmF16T32 => "emit_nvfp4_gemm_f16_t32",
            Self::Mxfp4GemmF16 => "emit_mxfp4_gemm_f16",
            Self::Mxfp4GemmF16T48 => "emit_mxfp4_gemm_f16_t48",
            Self::Mxfp4GemmF16T1 => "emit_mxfp4_gemm_f16_t1",
            Self::Mxfp4GemmF16T16 => "emit_mxfp4_gemm_f16_t16",
            Self::Mxfp4GemmF16T16Glu => "emit_mxfp4_gemm_f16_t16_glu",
            Self::Mxfp4GemmF16T64Glu => "emit_mxfp4_gemm_f16_t64_glu",
            Self::Bf16Rerank => "emit_bf16_rerank",
            Self::Q6Rerank => "emit_q6_rerank",
            Self::Mxfp4GemmF16T32 => "emit_mxfp4_gemm_f16_t32",
            Self::Mxfp4GemmF16T256 => "emit_mxfp4_gemm_f16_t256",
            Self::Mxfp4GemmF16T64 => "emit_mxfp4_gemm_f16_t64",
            Self::Mxfp4GemmF16T256Glu => "emit_mxfp4_gemm_f16_t256_glu",
            Self::MxQuantizeHalf => "emit_mx_quantize_half",
            Self::Fp8QuantizeHalf => "emit_fp8_quantize_half",
            Self::SiluHalfFlatFp8 => "emit_silu_half_flat_fp8",
            Self::Bf16GemmF16 => "emit_bf16_gemm_f16",
            Self::Bf16GemmF16T1 => "emit_bf16_gemm_f16_t1",
            Self::Bf16GemmF16T16 => "emit_bf16_gemm_f16_t16",
            Self::Bf16GemmF16T32 => "emit_bf16_gemm_f16_t32",
            Self::F16GemmF16 => "emit_f16_gemm_f16",
            Self::F16GemmF16T32 => "emit_f16_gemm_f16_t32",
            Self::F16GemmF16T16 => "emit_f16_gemm_f16_t16",
            Self::F16GemmF16T128 => "emit_f16_gemm_f16_t128",
            Self::EmbedGatherBf16 => "emit_embed_gather_bf16",
            Self::Mxfp4Fp8CostProbe => "emit_mxfp4_fp8_cost_probe",
            Self::EmbedGatherQ8 => "emit_embed_gather_q8",
            Self::Q5GemmF16 => "emit_q5_gemm_f16",
            Self::Q5GemmF16T48 => "emit_q5_gemm_f16_t48",
            Self::Q5GemmF16T32 => "emit_q5_gemm_f16_t32",
            Self::Q5GemmF16T16 => "emit_q5_gemm_f16_t16",
            Self::Q5GemmF16T1 => "emit_q5_gemm_f16_t1",
            Self::AttentionFlashH128 => "emit_attention_flash_h128",
            Self::AttentionFlashH128x32 => "emit_attention_flash_h128x32",
            Self::AttentionFlashMha128 => "emit_attention_flash_mha128",
            Self::KvAppendBatched2048 => "emit_kv_append_batched2048",
            Self::AttentionDecodeMha128 => "emit_attention_decode_mha128",
            Self::AttentionDecodeRowsMha128 => "emit_attention_decode_rows_mha128",
            Self::AttentionFlashMha128H4 => "emit_attention_flash_mha128_h4",
            Self::AttentionFlashMha128H8 => "emit_attention_flash_mha128_h8",
            Self::AttentionFlashH128x32H16 => "emit_attention_flash_h128x32_h16",
            Self::AttentionFlashH128x32H8 => "emit_attention_flash_h128x32_h8",
            Self::AttentionDecodeMha128H4 => "emit_attention_decode_mha128_h4",
            Self::AttentionDecodeMha128H8 => "emit_attention_decode_mha128_h8",
            Self::AttentionDecodeRowsMha128H4 => "emit_attention_decode_rows_mha128_h4",
            Self::AttentionDecodeRowsMha128H8 => "emit_attention_decode_rows_mha128_h8",
            Self::CopyColumns => "emit_copy_columns",
            Self::ExchangeFlags => "emit_exchange_flags",
            Self::SyncProbe => "emit_sync_probe",
            Self::VoxOps => "emit_vox_ops",
            Self::AttentionFlashVoxSeats => "emit_attention_flash_vox_seats",
            Self::AttentionFlashVoxBidirectionalSeats => {
                "emit_attention_flash_vox_bidirectional_seats"
            }
            Self::Phases => "emit_phases",
            Self::PhaseQ8GemmF16T1 => "emit_phase_q8_gemm_f16_t1",
            Self::PhaseMoeRoutePartialsE256 => "emit_phase_moe_route_partials_e256",
            Self::PhaseMoeRouteE256Shared => "emit_phase_moe_route_e256_shared",
            Self::PhaseQ4GemmF16ExpertsGluT1 => "emit_phase_q4_gemm_f16_experts_glu_t1",
            Self::PhaseQ4GemmF16ExpertsT1 => "emit_phase_q4_gemm_f16_experts_t1",
            Self::PhaseExchangeFlags => "emit_phase_exchange_flags",
            Self::PhaseStreamNorm => "emit_phase_stream_norm",
            Self::PhaseBf16GemmF16T1 => "emit_phase_bf16_gemm_f16_t1",
            Self::PhaseConvCausal => "emit_phase_conv_causal",
            Self::PhasePrefetchLines => "emit_phase_prefetch_lines",
            Self::PhaseElementwise => "emit_phase_elementwise",
            Self::MoeRoute => "emit_moe_route",
            Self::MoeRouteE256Shared => "emit_moe_route_e256_shared",
            Self::MoeRoutePartialsE256 => "emit_moe_route_partials_e256",
            Self::MoeRoutePartialsE256Rows => "emit_moe_route_partials_e256_rows",
            Self::MoeGroup => "emit_moe_group",
            Self::MoeGroupE256 => "emit_moe_group_e256",
            Self::QsaIndexSelect => "emit_qsa_index_select",
            Self::QsaIndexScores => "emit_qsa_index_scores",
            Self::QsaIndexPrep => "emit_qsa_index_prep",
            Self::MoeGatherHalf => "emit_moe_gather_half",
            Self::Q4GemmF16Experts => "emit_q4_gemm_f16_experts",
            Self::Q4GemmF16ExpertsT1 => "emit_q4_gemm_f16_experts_t1",
            Self::Q4GemmF16ExpertsGlu => "emit_q4_gemm_f16_experts_glu",
            Self::Q4GemmF16ExpertsGluT1 => "emit_q4_gemm_f16_experts_glu_t1",
            Self::Q6GemmF16Experts => "emit_q6_gemm_f16_experts",
            Self::MoeCombine => "emit_moe_combine",
            Self::AttentionFlashWideH12 => "emit_attention_flash_wide_h12",
            Self::AttentionFlashWideQ8 => "emit_attention_flash_wide_q8",
            Self::AttentionFlashWideQ4 => "emit_attention_flash_wide_q4",
            Self::AttentionFlashWideQ16 => "emit_attention_flash_wide_q16",
            Self::AttentionFlashWideQ16Kv2 => "emit_attention_flash_wide_q16_kv2",
            Self::AttentionHeadRowsQ16Kv2 => "emit_attention_head_rows_q16_kv2",
            Self::AttentionFlashWideQ8Kv1 => "emit_attention_flash_wide_q8_kv1",
            Self::AttentionHeadRowsQ8Kv1 => "emit_attention_head_rows_q8_kv1",
            Self::AttentionFlashWideH6 => "emit_attention_flash_wide_h6",
            Self::AttentionWideGrid => "emit_attention_wide_grid",
            Self::AttentionFlashWideGrid => "emit_attention_flash_wide_grid",
            Self::AttentionFlashWideGridH12 => "emit_attention_flash_wide_grid_h12",
            Self::AttentionFlashWideGridH6 => "emit_attention_flash_wide_grid_h6",
            Self::AttentionGridMerge => "emit_attention_grid_merge",
            Self::CopyList => "emit_copy_list",
            Self::AttentionFlashH4 => "emit_attention_flash_h4",
            Self::AttentionFlashH8 => "emit_attention_flash_h8",
            Self::AttentionFlashH12 => "emit_attention_flash_h12",
            Self::AttentionFlashH16 => "emit_attention_flash_h16",
            Self::AttentionDecodeFusedH4 => "emit_attention_decode_fused_h4",
            Self::AttentionDecodeFusedH8 => "emit_attention_decode_fused_h8",
            Self::AttentionDecodeFusedH12 => "emit_attention_decode_fused_h12",
            Self::AttentionDecodeFusedH16 => "emit_attention_decode_fused_h16",
            Self::AttentionDecodeRowsH4 => "emit_attention_decode_rows_h4",
            Self::AttentionDecodeRowsH8 => "emit_attention_decode_rows_h8",
            Self::AttentionDecodeRowsH12 => "emit_attention_decode_rows_h12",
            Self::AttentionDecodeRowsH16 => "emit_attention_decode_rows_h16",
            Self::KvAppendBatched128 => "emit_kv_append_batched128",
            Self::KvAppendBatched384 => "emit_kv_append_batched384",
            Self::RotaryBatchedHeads => "emit_rotary_batched_heads",
            Self::AttentionFlashFp8 => "emit_attention_flash_fp8",
            Self::AttentionFlashFp8H12 => "emit_attention_flash_fp8_h12",
            Self::AttentionFlashFp8H6 => "emit_attention_flash_fp8_h6",
            Self::AttentionFlashFp8Cache => "emit_attention_flash_fp8_cache",
            Self::AttentionFlashFp8CacheH12 => "emit_attention_flash_fp8_cache_h12",
            Self::AttentionFlashFp8CacheH6 => "emit_attention_flash_fp8_cache_h6",
            Self::MxActivationFp8Maximum => "emit_mx_activation_fp8_maximum",
            Self::MxActivationFp8 => "emit_mx_activation_fp8",
            Self::RmsFp8 => "emit_rms_fp8",
            Self::HalfFp8 => "emit_half_fp8",
            Self::Mxfp4W4a8T256 => "emit_mxfp4_w4a8_t256",
            Self::Q40W4a8T256 => "emit_q40_w4a8_t256",
            Self::MlxAffineQ4W4a8T256 => "emit_mlx_affine_q4_w4a8_t256",
            Self::Mxfp4W4a8R32T16 => "emit_mxfp4_w4a8_r32_t16",
            Self::Mxfp4W4a8R64T16 => "emit_mxfp4_w4a8_r64_t16",
            Self::Mxfp4W4a8R64T64 => "emit_mxfp4_w4a8_r64_t64",
            Self::Fp8ChannelActivation => "emit_fp8_channel_activation",
            Self::Fp8ChannelMaximum => "emit_fp8_channel_maximum",
            Self::Fp8ChannelT256 => "emit_fp8_channel_t256",
            Self::Fp8ChannelR32T16 => "emit_fp8_channel_r32_t16",
            Self::Fp8ChannelR64T16 => "emit_fp8_channel_r64_t16",
            Self::Fp8ChannelR64T64 => "emit_fp8_channel_r64_t64",
            Self::Nvfp4GemmF16T256 => "emit_nvfp4_gemm_f16_t256",
            Self::AttentionFp8Fold => "emit_attention_fp8_fold",
            Self::AttentionFp8 => "emit_attention_fp8",
            Self::AttentionFp8Shared3 => "emit_attention_fp8_shared3",
            Self::AttentionFp8Shared4 => "emit_attention_fp8_shared4",
            Self::AttentionFp8Shared5 => "emit_attention_fp8_shared5",
            Self::AttentionFp8Shared6 => "emit_attention_fp8_shared6",
            Self::KvAppendFp8H128 => "emit_kv_append_fp8_h128",
            Self::KvAppendFp8H128Keys1 => "emit_kv_append_fp8_h128_keys1",
            Self::KvAppendFp8H128Keys2 => "emit_kv_append_fp8_h128_keys2",
            Self::KvAppendFp8H128Keys3 => "emit_kv_append_fp8_h128_keys3",
            Self::KvAppendFp8H128Keys4 => "emit_kv_append_fp8_h128_keys4",
            Self::KvAppendFp8R1024 => "emit_kv_append_fp8_r1024",
            Self::KvAppendFp8R512 => "emit_kv_append_fp8_r512",
            Self::KvAppendFp8R256 => "emit_kv_append_fp8_r256",
            Self::EmbedGatherQ4 => "emit_embed_gather_q4",
            Self::EmbedGatherQ5 => "emit_embed_gather_q5",
            Self::EmbedGatherQ6 => "emit_embed_gather_q6",
            Self::MlxAffineQ2GemmF16 => "emit_mlx_affine_q2_gemm_f16",
            Self::MlxAffineQ2GemmF16T32 => "emit_mlx_affine_q2_gemm_f16_t32",
            Self::MlxAffineQ2GemmF16T16 => "emit_mlx_affine_q2_gemm_f16_t16",
            Self::MlxAffineQ2GemmF16T1 => "emit_mlx_affine_q2_gemm_f16_t1",
            Self::MlxAffineQ3GemmF16 => "emit_mlx_affine_q3_gemm_f16",
            Self::MlxAffineQ3GemmF16T32 => "emit_mlx_affine_q3_gemm_f16_t32",
            Self::MlxAffineQ3GemmF16T16 => "emit_mlx_affine_q3_gemm_f16_t16",
            Self::MlxAffineQ3GemmF16T1 => "emit_mlx_affine_q3_gemm_f16_t1",
            Self::MlxAffineQ4GemmF16 => "emit_mlx_affine_q4_gemm_f16",
            Self::MlxAffineQ4GemmF16T32 => "emit_mlx_affine_q4_gemm_f16_t32",
            Self::MlxAffineQ4GemmF16T16 => "emit_mlx_affine_q4_gemm_f16_t16",
            Self::Q4kStepGemmF16 => "emit_q4k_step_gemm_f16",
            Self::Q4kStepGemmF16T32 => "emit_q4k_step_gemm_f16_t32",
            Self::Q4kStepGemmF16T16 => "emit_q4k_step_gemm_f16_t16",
            Self::Q4kInt8Quantize => "emit_q4k_int8_quantize",
            Self::Q4kInt8T32 => "emit_q4k_int8_t32",
            Self::Q4kInt8C32 => "emit_q4k_int8_c32",
            Self::Q4kInt8T64 => "emit_q4k_int8_t64",
            Self::Q4kInt8C64 => "emit_q4k_int8_c64",
            Self::Q4kInt8T128 => "emit_q4k_int8_t128",
            Self::Q4kInt8C128 => "emit_q4k_int8_c128",
            Self::Q4kInt8D16 => "emit_q4k_int8_d16",
            Self::Q4kInt8Compact => "emit_q4k_int8_compact",
            Self::MlxAffineQ4GemmF16T1 => "emit_mlx_affine_q4_gemm_f16_t1",
            Self::MlxAffineQ4GemmF16T1c => "emit_mlx_affine_q4_gemm_f16_t1c",
            Self::MlxAffineQ5GemmF16 => "emit_mlx_affine_q5_gemm_f16",
            Self::MlxAffineQ5GemmF16T32 => "emit_mlx_affine_q5_gemm_f16_t32",
            Self::MlxAffineQ5GemmF16T16 => "emit_mlx_affine_q5_gemm_f16_t16",
            Self::MlxAffineQ5GemmF16T1 => "emit_mlx_affine_q5_gemm_f16_t1",
            Self::MlxAffineQ6GemmF16 => "emit_mlx_affine_q6_gemm_f16",
            Self::MlxAffineQ6GemmF16T32 => "emit_mlx_affine_q6_gemm_f16_t32",
            Self::MlxAffineQ6GemmF16T16 => "emit_mlx_affine_q6_gemm_f16_t16",
            Self::MlxAffineQ6GemmF16T1 => "emit_mlx_affine_q6_gemm_f16_t1",
            Self::MlxAffineQ8GemmF16 => "emit_mlx_affine_q8_gemm_f16",
            Self::MlxAffineQ8GemmF16T32 => "emit_mlx_affine_q8_gemm_f16_t32",
            Self::MlxAffineQ8GemmF16T16 => "emit_mlx_affine_q8_gemm_f16_t16",
            Self::MlxAffineQ8GemmF16T1 => "emit_mlx_affine_q8_gemm_f16_t1",
            Self::MlxAffineQ8GemmF16T1c => "emit_mlx_affine_q8_gemm_f16_t1c",
            Self::MlxAffineGather => "emit_mlx_affine_gather",
        }
    }

    /// **Builds this program.**
    ///
    /// The match that turns a program into its bytes used to live in each engine's constructor, so
    /// a program existed in as many places as there were engines that could dispatch it. It lives
    /// beside the name and the geometry now, which is the whole of what this list is for.
    pub fn build(self, emitter: Emitter) -> Result<NativeModule, EmitterError> {
        match self {
            Self::RmsBatched => emitter.emit_rms_batched(),
            Self::RmsSum => emitter.emit_rms_sum(),
            Self::Q8Quantize => emitter.emit_q8_quantize(),
            Self::AttentionFlash => emitter.emit_attention_flash(),
            Self::AttentionFlashInt4Keys => emitter.emit_attention_flash_int4_keys(),
            Self::AttentionFlashInt4KeysFp8Values => {
                emitter.emit_attention_flash_int4_keys_fp8_values()
            }
            Self::AttentionFlashFp8KeysFp8Values => {
                emitter.emit_attention_flash_fp8_keys_fp8_values()
            }
            Self::AttentionFlashFp8KeysFp8ValuesH4 => {
                emitter.emit_attention_flash_fp8_keys_fp8_values_h4()
            }
            Self::AttentionFlashFp8KeysFp8ValuesH8 => {
                emitter.emit_attention_flash_fp8_keys_fp8_values_h8()
            }
            Self::AttentionFlashFp8KeysFp8ValuesH12 => {
                emitter.emit_attention_flash_fp8_keys_fp8_values_h12()
            }
            Self::AttentionFlashFp8KeysFp8ValuesH16 => {
                emitter.emit_attention_flash_fp8_keys_fp8_values_h16()
            }
            Self::AttentionDecode => emitter.emit_attention_decode(),
            Self::AttentionDecodeFused => emitter.emit_attention_decode_fused(),
            Self::AttentionDecodeFusedFp8 => emitter.emit_attention_decode_fused_fp8(),
            Self::AttentionDecodeFusedFp8H4 => emitter.emit_attention_decode_fused_fp8_h4(),
            Self::AttentionDecodeFusedFp8H8 => emitter.emit_attention_decode_fused_fp8_h8(),
            Self::AttentionDecodeFusedFp8H12 => emitter.emit_attention_decode_fused_fp8_h12(),
            Self::AttentionDecodeFusedFp8H16 => emitter.emit_attention_decode_fused_fp8_h16(),
            Self::AttentionDecodeRows => emitter.emit_attention_decode_rows(),
            Self::AttentionDecodeRowsFp8 => emitter.emit_attention_decode_rows_fp8(),
            Self::AttentionDecodeRowsFp8H4 => emitter.emit_attention_decode_rows_fp8_h4(),
            Self::AttentionDecodeRowsFp8H8 => emitter.emit_attention_decode_rows_fp8_h8(),
            Self::AttentionDecodeRowsFp8H12 => emitter.emit_attention_decode_rows_fp8_h12(),
            Self::AttentionDecodeRowsFp8H16 => emitter.emit_attention_decode_rows_fp8_h16(),
            Self::AttentionWideRows => emitter.emit_attention_wide_rows(),
            Self::AttentionDecodeInt4Keys => emitter.emit_attention_decode_int4_keys(),
            Self::AttentionDecodeInt4KeysFp8Values => {
                emitter.emit_attention_decode_int4_keys_fp8_values()
            }
            Self::PrefillHalf => emitter.emit_prefill_half(),
            Self::Q4GemmF16 => emitter.emit_q4_gemm_f16(),
            Self::Q4GemmF16T48 => emitter.emit_q4_gemm_f16_t48(),
            Self::Q40GemmF16 => emitter.emit_q40_gemm_f16(),
            Self::Q40GemmF16T48 => emitter.emit_q40_gemm_f16_t48(),
            Self::Q40GemmF16T128 => emitter.emit_q40_gemm_f16_t128(),
            Self::Q6GemmF16 => emitter.emit_q6_gemm_f16(),
            Self::Q6GemmF16T48 => emitter.emit_q6_gemm_f16_t48(),
            Self::Q4GemmF16T32 => emitter.emit_q4_gemm_f16_t32(),
            Self::Q40GemmF16T32 => emitter.emit_q40_gemm_f16_t32(),
            Self::Q6GemmF16T32 => emitter.emit_q6_gemm_f16_t32(),
            Self::Q4GemmF16T16 => emitter.emit_q4_gemm_f16_t16(),
            Self::Q40GemmF16T16 => emitter.emit_q40_gemm_f16_t16(),
            Self::Q40GemmF16T1c => emitter.emit_q40_gemm_f16_t1c(),
            Self::Q4LoneRow => emitter.emit_q4_lone_row(),
            Self::Q4LoneRowC => emitter.emit_q4_lone_row_c(),
            Self::Q6GemmF16T16 => emitter.emit_q6_gemm_f16_t16(),
            Self::RotaryBatched => emitter.emit_rotary_batched(),
            Self::RotaryHalf => emitter.emit_rotary_half(),
            Self::RotaryInt4 => emitter.emit_rotary_int4(),
            Self::KvAppendBatched => emitter.emit_kv_append_batched(),
            Self::KvAppendBatchedInt4Keys => emitter.emit_kv_append_batched_int4_keys(),
            Self::KvAppendBatchedInt4KeysFp8Values => {
                emitter.emit_kv_append_batched_int4_keys_fp8_values()
            }
            Self::GatedSiluQ8 => emitter.emit_gated_silu_q8(),
            Self::F32Add => emitter.emit_f32_add(),
            Self::EmbedGather => emitter.emit_embed_gather(),
            Self::F32Argmax => emitter.emit_f32_argmax(),
            Self::F32ArgmaxPick => emitter.emit_f32_argmax_pick(),
            Self::F32SampledPick => emitter.emit_f32_sampled_pick(),
            Self::F32SpeculativePick => emitter.emit_f32_speculative_pick(),
            Self::ChainIds => emitter.emit_chain_ids(),
            Self::F32MaskWords => emitter.emit_f32_mask_words(),
            Self::Q4GemvWave32 => emitter.emit_q4_gemv_wave32(),
            Self::Q6Gemv => emitter.emit_q6_gemv(),
            Self::SiluHalf => emitter.emit_silu_half(),
            Self::HeadNormRotary => emitter.emit_head_norm_rotary(),
            Self::HeadNormRotaryRows => emitter.emit_head_norm_rotary_rows(),
            Self::RotaryPairsTable => emitter.emit_rotary_pairs_table(),
            Self::RowMean => emitter.emit_row_mean(),
            Self::KvAppendBatched512 => emitter.emit_kv_append_batched512(),
            Self::KvAppendBatched512Indexed => emitter.emit_kv_append_batched512_indexed(),
            Self::KvAppendBatched256Indexed => emitter.emit_kv_append_batched256_indexed(),
            Self::KvAppendBatched256 => emitter.emit_kv_append_batched256(),
            Self::AttentionFlashH64x32Bidirectional => {
                emitter.emit_attention_flash_h64x32_bidirectional()
            }
            Self::AttentionFlashDflash => emitter.emit_attention_flash_dflash(),
            Self::DflashConv => emitter.emit_dflash_conv(),
            Self::AttentionFlashDspine => emitter.emit_attention_flash_dspine(),
            Self::AttentionFlashDspineSeats => emitter.emit_attention_flash_dspine_seats(),
            Self::AttentionFlashDspineSeatsH16 => emitter.emit_attention_flash_dspine_seats_h16(),
            Self::AttentionFlashGemma4DflashSlidingSeats => {
                emitter.emit_attention_flash_gemma4_dflash_sliding_seats()
            }
            Self::AttentionFlashGemma4DflashFullSeats => {
                emitter.emit_attention_flash_gemma4_dflash_full_seats()
            }
            Self::AttentionFlashGemma4DflashRankSlidingSeats => {
                emitter.emit_attention_flash_gemma4_dflash_rank_sliding_seats()
            }
            Self::AttentionFlashGemma4DflashRankFullSeats => {
                emitter.emit_attention_flash_gemma4_dflash_rank_full_seats()
            }
            Self::AttentionFlashGemma4Dflash12bSlidingSeats => {
                emitter.emit_attention_flash_gemma4_dflash12b_sliding_seats()
            }
            Self::AttentionFlashGemma4Dflash12bFullSeats => {
                emitter.emit_attention_flash_gemma4_dflash12b_full_seats()
            }
            Self::AttentionFlashGemma4Dflash12bRankSlidingSeats => {
                emitter.emit_attention_flash_gemma4_dflash12b_rank_sliding_seats()
            }
            Self::AttentionFlashGemma4Dflash12bRankFullSeats => {
                emitter.emit_attention_flash_gemma4_dflash12b_rank_full_seats()
            }
            Self::AttentionFlashMuseDflashSeats => emitter.emit_attention_flash_muse_dflash_seats(),
            Self::AttentionFlashMuseDflashRankSeats => {
                emitter.emit_attention_flash_muse_dflash_rank_seats()
            }
            Self::AttentionFlashDspineSeatsH8 => emitter.emit_attention_flash_dspine_seats_h8(),
            Self::AttentionFlashQwen4DflashSlidingSeats => {
                emitter.emit_attention_flash_qwen4_dflash_sliding_seats()
            }
            Self::AttentionFlashQwen4DflashRankSlidingSeats => {
                emitter.emit_attention_flash_qwen4_dflash_rank_sliding_seats()
            }
            Self::DspineRowScale => emitter.emit_dspine_row_scale(),
            Self::DspineMessage => emitter.emit_dspine_message(),
            Self::DspineFinish => emitter.emit_dspine_finish(),
            Self::DspineRankSum => emitter.emit_dspine_rank_sum(),
            Self::DspineResolve => emitter.emit_dspine_resolve(),
            Self::F32Top16 => emitter.emit_f32_top16(),
            Self::CopyFlat => emitter.emit_copy_flat(),
            Self::PrefetchLines => emitter.emit_prefetch_lines(),
            Self::Q4GemvC2 => emitter.emit_q4_gemv_c2(),
            Self::AttentionFlashGemmaSliding => emitter.emit_attention_flash_gemma_sliding(),
            Self::AttentionFlashGemmaFull => emitter.emit_attention_flash_gemma_full(),
            Self::GeluTanhHalf => emitter.emit_gelu_tanh_half(),
            Self::Stamp => emitter.emit_stamp(),
            Self::PrefillHalfMx => emitter.emit_prefill_half_mx(),
            Self::SiluHalfMx => emitter.emit_silu_half_mx(),
            Self::RmsRow => emitter.emit_rms_row(),
            Self::RmsRowSigmoid => emitter.emit_rms_row_sigmoid(),
            Self::RmsRows => emitter.emit_rms_rows(),
            Self::RmsRowsSigmoid => emitter.emit_rms_rows_sigmoid(),
            Self::RmsRowWide => emitter.emit_rms_row_wide(),
            Self::L2Row => emitter.emit_l2_row(),
            Self::Elementwise => emitter.emit_elementwise(),
            Self::StreamPleConv => emitter.emit_stream_ple_conv(),
            Self::StreamPleGate => emitter.emit_stream_ple_gate(),
            Self::StreamOps => emitter.emit_stream_ops(),
            Self::StreamNorm => emitter.emit_stream_norm(),
            Self::RotaryPartial => emitter.emit_rotary_partial(),
            Self::RotaryImrope => emitter.emit_rotary_imrope(),
            Self::ConvCausal => emitter.emit_conv_causal(),
            Self::NanoDelta => emitter.emit_nano_delta(),
            Self::NanoProduct => emitter.emit_nano_product(),
            Self::NanoGridProduct => emitter.emit_nano_grid_product(),
            Self::NanoBookProduct => emitter.emit_nano_book_product(),
            Self::NanoProductTiles => emitter.emit_nano_product_tiles(),
            Self::NanoExpertTiles => emitter.emit_nano_expert_tiles(),
            Self::NanoWideTiles => emitter.emit_nano_wide_tiles(),
            Self::NanoInt8Quantize => emitter.emit_nano_int8_quantize(),
            Self::NanoInt8Q8 => emitter.emit_nano_int8_q8(),
            Self::NanoInt8Q8Up => emitter.emit_nano_int8_q8_up(),
            Self::NanoInt8Mxfp4 => emitter.emit_nano_int8_mxfp4(),
            Self::NanoInt8Mxfp4Up => emitter.emit_nano_int8_mxfp4_up(),
            Self::NanoInt8Q6k => emitter.emit_nano_int8_q6k(),
            Self::NanoInt8Q6kUp => emitter.emit_nano_int8_q6k_up(),
            Self::NanoInt8Iq3s => emitter.emit_nano_int8_iq3s(),
            Self::NanoInt8Iq3xxs => emitter.emit_nano_int8_iq3xxs(),
            Self::NanoInt8Q5k => emitter.emit_nano_int8_q5k(),
            Self::NanoInt8Q5kUp => emitter.emit_nano_int8_q5k_up(),
            Self::NanoInt8Q4k => emitter.emit_nano_int8_q4k(),
            Self::NanoInt8Q4kUp => emitter.emit_nano_int8_q4k_up(),
            Self::NanoInt8Iq4xs => emitter.emit_nano_int8_iq4xs(),
            Self::NanoInt8Iq4xsUp => emitter.emit_nano_int8_iq4xs_up(),
            Self::NanoInt8Iq2s => emitter.emit_nano_int8_iq2s(),
            Self::NanoInt8Iq2xs => emitter.emit_nano_int8_iq2xs(),
            Self::NanoInt8Iq2xsUp => emitter.emit_nano_int8_iq2xs_up(),
            Self::NanoInt8Iq2xxs => emitter.emit_nano_int8_iq2xxs(),
            Self::NanoInt8Iq2xxsUp => emitter.emit_nano_int8_iq2xxs_up(),
            Self::NanoInt8Iq1s => emitter.emit_nano_int8_iq1s(),
            Self::NanoInt16Quantize => emitter.emit_nano_int16_quantize(),
            Self::NanoInt16Q8 => emitter.emit_nano_int16_q8(),
            Self::NanoInt16Q8Up => emitter.emit_nano_int16_q8_up(),
            Self::NanoInt16Mxfp4 => emitter.emit_nano_int16_mxfp4(),
            Self::NanoInt16Mxfp4Up => emitter.emit_nano_int16_mxfp4_up(),
            Self::NanoInt8Mxfp4Turned => emitter.emit_nano_int8_mxfp4_turned(),
            Self::NanoInt16Mxfp4Live => emitter.emit_nano_int16_mxfp4_live(),
            Self::NanoInt16Mxfp4Picked => emitter.emit_nano_int16_mxfp4_picked(),
            Self::NanoInt16Q6k => emitter.emit_nano_int16_q6k(),
            Self::NanoInt16Q6kUp => emitter.emit_nano_int16_q6k_up(),
            Self::NanoInt16Iq3s => emitter.emit_nano_int16_iq3s(),
            Self::NanoInt16Iq3xxs => emitter.emit_nano_int16_iq3xxs(),
            Self::NanoInt16Q5k => emitter.emit_nano_int16_q5k(),
            Self::NanoInt16Q5kUp => emitter.emit_nano_int16_q5k_up(),
            Self::NanoInt16Q4k => emitter.emit_nano_int16_q4k(),
            Self::NanoInt16Q4kUp => emitter.emit_nano_int16_q4k_up(),
            Self::NanoInt16Iq4xs => emitter.emit_nano_int16_iq4xs(),
            Self::NanoInt16Iq4xsUp => emitter.emit_nano_int16_iq4xs_up(),
            Self::NanoInt16Iq2s => emitter.emit_nano_int16_iq2s(),
            Self::NanoInt16Iq2xs => emitter.emit_nano_int16_iq2xs(),
            Self::NanoInt16Iq2xsUp => emitter.emit_nano_int16_iq2xs_up(),
            Self::NanoInt16Iq2xxs => emitter.emit_nano_int16_iq2xxs(),
            Self::NanoInt16Iq2xxsUp => emitter.emit_nano_int16_iq2xxs_up(),
            Self::NanoInt16Iq1s => emitter.emit_nano_int16_iq1s(),
            Self::NanoRowsVisit => emitter.emit_nano_rows_visit(),
            Self::NanoRowsCombine => emitter.emit_nano_rows_combine(),
            Self::NanoRowsJoin => emitter.emit_nano_rows_join(),
            Self::NanoRowsMix => emitter.emit_nano_rows_mix(),
            Self::NanoRowsFold => emitter.emit_nano_rows_fold(),
            Self::NanoPickPeaks => emitter.emit_nano_pick_peaks(),
            Self::NanoPickGreedy => emitter.emit_nano_pick_greedy(),
            Self::NanoSamplePeak => emitter.emit_nano_sample_peak(),
            Self::NanoSampleMass => emitter.emit_nano_sample_mass(),
            Self::NanoSampleDraw => emitter.emit_nano_sample_draw(),
            Self::NanoSampleSend => emitter.emit_nano_sample_send(),
            Self::NanoStepRoute => emitter.emit_nano_step_route(),
            Self::NanoStepRates => emitter.emit_nano_step_rates(),
            Self::NanoStepStore => emitter.emit_nano_step_store(),
            Self::NanoLoneVisit => emitter.emit_nano_lone_visit(),
            Self::NanoLoneCombine => emitter.emit_nano_lone_combine(),
            Self::NanoStepVisit => emitter.emit_nano_step_visit(),
            Self::NanoStepCombine => emitter.emit_nano_step_combine(),
            Self::NanoStepMix => emitter.emit_nano_step_mix(),
            Self::NanoStepDelta => emitter.emit_nano_step_delta(),
            Self::NanoStepNorm => emitter.emit_nano_step_norm(),
            Self::NanoStepOrder => emitter.emit_nano_step_order(),
            Self::NanoStepGather => emitter.emit_nano_step_gather(),
            Self::NanoStepEmbedQ8 => emitter.emit_nano_step_embed_q8(),
            Self::NanoStepEmbedQ4k => emitter.emit_nano_step_embed_q4k(),
            Self::NanoStepEmbedQ5k => emitter.emit_nano_step_embed_q5k(),
            Self::NanoStepEmbedQ6k => emitter.emit_nano_step_embed_q6k(),
            Self::NanoStepEmbedBf16 => emitter.emit_nano_step_embed_bf16(),
            Self::NanoSparseNorm => emitter.emit_nano_sparse_norm(),
            Self::NanoSparseTurn => emitter.emit_nano_sparse_turn(),
            Self::NanoSparseScores => emitter.emit_nano_sparse_scores(),
            Self::NanoBf16Product => emitter.emit_nano_bf16_product(),
            Self::NanoBf16Grouped => emitter.emit_nano_bf16_grouped(),
            Self::NanoBf16GroupedUp => emitter.emit_nano_bf16_grouped_up(),
            Self::NanoBf16Expert => emitter.emit_nano_bf16_expert(),
            Self::NanoBf16ExpertUp => emitter.emit_nano_bf16_expert_up(),
            Self::NanoSparseSeek => emitter.emit_nano_sparse_seek(),
            Self::NanoSparseMatch => emitter.emit_nano_sparse_match(),
            Self::NanoSparseWeigh => emitter.emit_nano_sparse_weigh(),
            Self::NanoSparseGather => emitter.emit_nano_sparse_gather(),
            Self::NanoSparseSelect => emitter.emit_nano_sparse_select(),
            Self::NanoSparseDots => emitter.emit_nano_sparse_dots(),
            Self::NanoSparseShares => emitter.emit_nano_sparse_shares(),
            Self::NanoSparseSums => emitter.emit_nano_sparse_sums(),
            Self::NanoSparseJoin => emitter.emit_nano_sparse_join(),
            Self::NanoHeadJoin => emitter.emit_nano_head_join(),
            Self::NanoHeadKept => emitter.emit_nano_head_kept(),
            Self::NanoUnsureMix => emitter.emit_nano_unsure_mix(),
            Self::NanoUnsureDelta => emitter.emit_nano_unsure_delta(),
            Self::NanoCoarseCodes => emitter.emit_nano_coarse_codes(),
            Self::NanoCoarseRanks => emitter.emit_nano_coarse_ranks(),
            Self::NanoCoarseList => emitter.emit_nano_coarse_list(),
            Self::NanoCoarseRows => emitter.emit_nano_coarse_rows(),
            Self::NanoCoarsePick => emitter.emit_nano_coarse_pick(),
            Self::DeltaRule => emitter.emit_delta_rule(),
            Self::DeltaRuleSigmoid => emitter.emit_delta_rule_sigmoid(),
            Self::DeltaRuleF16 => emitter.emit_delta_rule_f16(),
            Self::DeltaChunked => emitter.emit_delta_chunked(),
            Self::DeltaWmma => emitter.emit_delta_wmma(),
            Self::DeltaSplit => emitter.emit_delta_split(),
            Self::AttentionWide => emitter.emit_attention_wide(),
            Self::AttentionWideIndexed => emitter.emit_attention_wide_indexed(),
            Self::AttentionWideIndexedKv1 => emitter.emit_attention_wide_indexed_kv1(),
            Self::AttentionWideInt4KeysFp8Values => {
                emitter.emit_attention_wide_int4_keys_fp8_values()
            }
            Self::AttentionWideTiled => emitter.emit_attention_wide_tiled(),
            Self::AttentionFlashWide => emitter.emit_attention_flash_wide(),
            Self::AttentionFlashWideInt4KeysFp8Values => {
                emitter.emit_attention_flash_wide_int4_keys_fp8_values()
            }
            Self::Q8GemmF16 => emitter.emit_q8_gemm_f16(),
            Self::Q4GemmF16T1 => emitter.emit_q4_gemm_f16_t1(),
            Self::Q4GemmF16T1c => emitter.emit_q4_gemm_f16_t1c(),
            Self::Q6GemmF16T1 => emitter.emit_q6_gemm_f16_t1(),
            Self::Q6GemmF16T1c => emitter.emit_q6_gemm_f16_t1c(),
            Self::Q8GemmF16T1 => emitter.emit_q8_gemm_f16_t1(),
            Self::Q8GemmF16T1Ahead => emitter.emit_q8_gemm_f16_t1_ahead(),
            Self::Q8GemmF16T16 => emitter.emit_q8_gemm_f16_t16(),
            Self::Q8GemmF16T32 => emitter.emit_q8_gemm_f16_t32(),
            Self::HalfFlat => emitter.emit_half_flat(),
            Self::SiluHalfFlat => emitter.emit_silu_half_flat(),
            Self::SiluHalfFlatMx => emitter.emit_silu_half_flat_mx(),
            Self::HalfFlatMx => emitter.emit_half_flat_mx(),
            Self::HeadNormRotaryFp8 => emitter.emit_head_norm_rotary_fp8(),
            Self::SigmoidGateHalfMx => emitter.emit_sigmoid_gate_half_mx(),
            Self::Q8GemvF16 => emitter.emit_q8_gemv_f16(),
            Self::Q4GemvF16 => emitter.emit_q4_gemv_f16(),
            Self::Q4GemvF16C2 => emitter.emit_q4_gemv_f16_c2(),
            Self::NucleusSampling => emitter.emit_nucleus_sampling(),
            Self::Nvfp4GemmF16 => emitter.emit_nvfp4_gemm_f16(),
            Self::Nvfp4GemmF16T1 => emitter.emit_nvfp4_gemm_f16_t1(),
            Self::Nvfp4GemmF16T16 => emitter.emit_nvfp4_gemm_f16_t16(),
            Self::Nvfp4GemmF16T32 => emitter.emit_nvfp4_gemm_f16_t32(),
            Self::Mxfp4GemmF16 => emitter.emit_mxfp4_gemm_f16(),
            Self::Mxfp4GemmF16T48 => emitter.emit_mxfp4_gemm_f16_t48(),
            Self::Mxfp4GemmF16T1 => emitter.emit_mxfp4_gemm_f16_t1(),
            Self::Mxfp4GemmF16T16 => emitter.emit_mxfp4_gemm_f16_t16(),
            Self::Mxfp4GemmF16T16Glu => emitter.emit_mxfp4_gemm_f16_t16_glu(),
            Self::Mxfp4GemmF16T64Glu => emitter.emit_mxfp4_gemm_f16_t64_glu(),
            Self::Bf16Rerank => emitter.emit_bf16_rerank(),
            Self::Q6Rerank => emitter.emit_q6_rerank(),
            Self::Mxfp4GemmF16T32 => emitter.emit_mxfp4_gemm_f16_t32(),
            Self::Mxfp4GemmF16T256 => emitter.emit_mxfp4_gemm_f16_t256(),
            Self::Mxfp4GemmF16T64 => emitter.emit_mxfp4_gemm_f16_t64(),
            Self::Mxfp4GemmF16T256Glu => emitter.emit_mxfp4_gemm_f16_t256_glu(),
            Self::MxQuantizeHalf => emitter.emit_mx_quantize_half(),
            Self::Fp8QuantizeHalf => emitter.emit_fp8_quantize_half(),
            Self::SiluHalfFlatFp8 => emitter.emit_silu_half_flat_fp8(),
            Self::Bf16GemmF16 => emitter.emit_bf16_gemm_f16(),
            Self::Bf16GemmF16T1 => emitter.emit_bf16_gemm_f16_t1(),
            Self::Bf16GemmF16T16 => emitter.emit_bf16_gemm_f16_t16(),
            Self::Bf16GemmF16T32 => emitter.emit_bf16_gemm_f16_t32(),
            Self::F16GemmF16 => emitter.emit_f16_gemm_f16(),
            Self::F16GemmF16T32 => emitter.emit_f16_gemm_f16_t32(),
            Self::F16GemmF16T16 => emitter.emit_f16_gemm_f16_t16(),
            Self::F16GemmF16T128 => emitter.emit_f16_gemm_f16_t128(),
            Self::EmbedGatherBf16 => emitter.emit_embed_gather_bf16(),
            Self::Mxfp4Fp8CostProbe => emitter.emit_mxfp4_fp8_cost_probe(),
            Self::EmbedGatherQ8 => emitter.emit_embed_gather_q8(),
            Self::Q5GemmF16 => emitter.emit_q5_gemm_f16(),
            Self::Q5GemmF16T48 => emitter.emit_q5_gemm_f16_t48(),
            Self::Q5GemmF16T32 => emitter.emit_q5_gemm_f16_t32(),
            Self::Q5GemmF16T16 => emitter.emit_q5_gemm_f16_t16(),
            Self::Q5GemmF16T1 => emitter.emit_q5_gemm_f16_t1(),
            Self::AttentionFlashH128 => emitter.emit_attention_flash_h128(),
            Self::AttentionFlashH128x32 => emitter.emit_attention_flash_h128x32(),
            Self::AttentionFlashMha128 => emitter.emit_attention_flash_mha128(),
            Self::KvAppendBatched2048 => emitter.emit_kv_append_batched2048(),
            Self::AttentionDecodeMha128 => emitter.emit_attention_decode_mha128(),
            Self::AttentionDecodeRowsMha128 => emitter.emit_attention_decode_rows_mha128(),
            Self::AttentionFlashMha128H4 => emitter.emit_attention_flash_mha128_h4(),
            Self::AttentionFlashMha128H8 => emitter.emit_attention_flash_mha128_h8(),
            Self::AttentionFlashH128x32H16 => emitter.emit_attention_flash_h128x32_h16(),
            Self::AttentionFlashH128x32H8 => emitter.emit_attention_flash_h128x32_h8(),
            Self::AttentionDecodeMha128H4 => emitter.emit_attention_decode_mha128_h4(),
            Self::AttentionDecodeMha128H8 => emitter.emit_attention_decode_mha128_h8(),
            Self::AttentionDecodeRowsMha128H4 => emitter.emit_attention_decode_rows_mha128_h4(),
            Self::AttentionDecodeRowsMha128H8 => emitter.emit_attention_decode_rows_mha128_h8(),
            Self::CopyColumns => emitter.emit_copy_columns(),
            Self::ExchangeFlags => emitter.emit_exchange_flags(),
            Self::SyncProbe => emitter.emit_sync_probe(),
            Self::VoxOps => emitter.emit_vox_ops(),
            Self::AttentionFlashVoxSeats => emitter.emit_attention_flash_vox_seats(),
            Self::AttentionFlashVoxBidirectionalSeats => {
                emitter.emit_attention_flash_vox_bidirectional_seats()
            }
            Self::Phases => emitter.emit_phases(),
            Self::PhaseQ8GemmF16T1 => emitter.emit_phase_q8_gemm_f16_t1(),
            Self::PhaseMoeRoutePartialsE256 => emitter.emit_phase_moe_route_partials_e256(),
            Self::PhaseMoeRouteE256Shared => emitter.emit_phase_moe_route_e256_shared(),
            Self::PhaseQ4GemmF16ExpertsGluT1 => emitter.emit_phase_q4_gemm_f16_experts_glu_t1(),
            Self::PhaseQ4GemmF16ExpertsT1 => emitter.emit_phase_q4_gemm_f16_experts_t1(),
            Self::PhaseExchangeFlags => emitter.emit_phase_exchange_flags(),
            Self::PhaseStreamNorm => emitter.emit_phase_stream_norm(),
            Self::PhaseBf16GemmF16T1 => emitter.emit_phase_bf16_gemm_f16_t1(),
            Self::PhaseConvCausal => emitter.emit_phase_conv_causal(),
            Self::PhasePrefetchLines => emitter.emit_phase_prefetch_lines(),
            Self::PhaseElementwise => emitter.emit_phase_elementwise(),
            Self::MoeRoute => emitter.emit_moe_route(),
            Self::MoeRouteE256Shared => emitter.emit_moe_route_e256_shared(),
            Self::MoeRoutePartialsE256 => emitter.emit_moe_route_partials_e256(),
            Self::MoeRoutePartialsE256Rows => emitter.emit_moe_route_partials_e256_rows(),
            Self::MoeGroup => emitter.emit_moe_group(),
            Self::MoeGroupE256 => emitter.emit_moe_group_e256(),
            Self::QsaIndexSelect => emitter.emit_qsa_index_select(),
            Self::QsaIndexScores => emitter.emit_qsa_index_scores(),
            Self::QsaIndexPrep => emitter.emit_qsa_index_prep(),
            Self::MoeGatherHalf => emitter.emit_moe_gather_half(),
            Self::Q4GemmF16Experts => emitter.emit_q4_gemm_f16_experts(),
            Self::Q4GemmF16ExpertsT1 => emitter.emit_q4_gemm_f16_experts_t1(),
            Self::Q4GemmF16ExpertsGlu => emitter.emit_q4_gemm_f16_experts_glu(),
            Self::Q4GemmF16ExpertsGluT1 => emitter.emit_q4_gemm_f16_experts_glu_t1(),
            Self::Q6GemmF16Experts => emitter.emit_q6_gemm_f16_experts(),
            Self::MoeCombine => emitter.emit_moe_combine(),
            Self::AttentionFlashWideH12 => emitter.emit_attention_flash_wide_h12(),
            Self::AttentionFlashWideQ8 => emitter.emit_attention_flash_wide_q8(),
            Self::AttentionFlashWideQ4 => emitter.emit_attention_flash_wide_q4(),
            Self::AttentionFlashWideQ16 => emitter.emit_attention_flash_wide_q16(),
            Self::AttentionFlashWideQ16Kv2 => emitter.emit_attention_flash_wide_q16_kv2(),
            Self::AttentionHeadRowsQ16Kv2 => emitter.emit_attention_head_rows_q16_kv2(),
            Self::AttentionFlashWideQ8Kv1 => emitter.emit_attention_flash_wide_q8_kv1(),
            Self::AttentionHeadRowsQ8Kv1 => emitter.emit_attention_head_rows_q8_kv1(),
            Self::AttentionFlashWideH6 => emitter.emit_attention_flash_wide_h6(),
            Self::AttentionWideGrid => emitter.emit_attention_wide_grid(),
            Self::AttentionFlashWideGrid => emitter.emit_attention_flash_wide_grid(),
            Self::AttentionFlashWideGridH12 => emitter.emit_attention_flash_wide_grid_h12(),
            Self::AttentionFlashWideGridH6 => emitter.emit_attention_flash_wide_grid_h6(),
            Self::AttentionGridMerge => emitter.emit_attention_grid_merge(),
            Self::CopyList => emitter.emit_copy_list(),
            Self::AttentionFlashH4 => emitter.emit_attention_flash_h4(),
            Self::AttentionFlashH8 => emitter.emit_attention_flash_h8(),
            Self::AttentionFlashH12 => emitter.emit_attention_flash_h12(),
            Self::AttentionFlashH16 => emitter.emit_attention_flash_h16(),
            Self::AttentionDecodeFusedH4 => emitter.emit_attention_decode_fused_h4(),
            Self::AttentionDecodeFusedH8 => emitter.emit_attention_decode_fused_h8(),
            Self::AttentionDecodeFusedH12 => emitter.emit_attention_decode_fused_h12(),
            Self::AttentionDecodeFusedH16 => emitter.emit_attention_decode_fused_h16(),
            Self::AttentionDecodeRowsH4 => emitter.emit_attention_decode_rows_h4(),
            Self::AttentionDecodeRowsH8 => emitter.emit_attention_decode_rows_h8(),
            Self::AttentionDecodeRowsH12 => emitter.emit_attention_decode_rows_h12(),
            Self::AttentionDecodeRowsH16 => emitter.emit_attention_decode_rows_h16(),
            Self::KvAppendBatched128 => emitter.emit_kv_append_batched128(),
            Self::KvAppendBatched384 => emitter.emit_kv_append_batched384(),
            Self::RotaryBatchedHeads => emitter.emit_rotary_batched_heads(),
            Self::AttentionFlashFp8 => emitter.emit_attention_flash_fp8(),
            Self::AttentionFlashFp8H12 => emitter.emit_attention_flash_fp8_h12(),
            Self::AttentionFlashFp8H6 => emitter.emit_attention_flash_fp8_h6(),
            Self::AttentionFlashFp8Cache => emitter.emit_attention_flash_fp8_cache(),
            Self::AttentionFlashFp8CacheH12 => emitter.emit_attention_flash_fp8_cache_h12(),
            Self::AttentionFlashFp8CacheH6 => emitter.emit_attention_flash_fp8_cache_h6(),
            Self::MxActivationFp8Maximum => emitter.emit_mx_activation_fp8_maximum(),
            Self::MxActivationFp8 => emitter.emit_mx_activation_fp8(),
            Self::RmsFp8 => emitter.emit_rms_fp8(),
            Self::HalfFp8 => emitter.emit_half_fp8(),
            Self::Mxfp4W4a8T256 => emitter.emit_mxfp4_w4a8_t256(),
            Self::Q40W4a8T256 => emitter.emit_q40_w4a8_t256(),
            Self::MlxAffineQ4W4a8T256 => emitter.emit_mlx_affine_q4_w4a8_t256(),
            Self::Mxfp4W4a8R32T16 => emitter.emit_mxfp4_w4a8_r32_t16(),
            Self::Mxfp4W4a8R64T16 => emitter.emit_mxfp4_w4a8_r64_t16(),
            Self::Mxfp4W4a8R64T64 => emitter.emit_mxfp4_w4a8_r64_t64(),
            Self::Fp8ChannelActivation => emitter.emit_fp8_channel_activation(),
            Self::Fp8ChannelMaximum => emitter.emit_fp8_channel_maximum(),
            Self::Fp8ChannelT256 => emitter.emit_fp8_channel_t256(),
            Self::Fp8ChannelR32T16 => emitter.emit_fp8_channel_r32_t16(),
            Self::Fp8ChannelR64T16 => emitter.emit_fp8_channel_r64_t16(),
            Self::Fp8ChannelR64T64 => emitter.emit_fp8_channel_r64_t64(),
            Self::Nvfp4GemmF16T256 => emitter.emit_nvfp4_gemm_f16_t256(),
            Self::AttentionFp8Fold => emitter.emit_attention_fp8_fold(),
            Self::AttentionFp8 => emitter.emit_attention_fp8(),
            Self::AttentionFp8Shared3 => emitter.emit_attention_fp8_shared3(),
            Self::AttentionFp8Shared4 => emitter.emit_attention_fp8_shared4(),
            Self::AttentionFp8Shared5 => emitter.emit_attention_fp8_shared5(),
            Self::AttentionFp8Shared6 => emitter.emit_attention_fp8_shared6(),
            Self::KvAppendFp8H128 => emitter.emit_kv_append_fp8_h128(),
            Self::KvAppendFp8H128Keys1 => emitter.emit_kv_append_fp8_h128_keys1(),
            Self::KvAppendFp8H128Keys2 => emitter.emit_kv_append_fp8_h128_keys2(),
            Self::KvAppendFp8H128Keys3 => emitter.emit_kv_append_fp8_h128_keys3(),
            Self::KvAppendFp8H128Keys4 => emitter.emit_kv_append_fp8_h128_keys4(),
            Self::KvAppendFp8R1024 => emitter.emit_kv_append_fp8_r1024(),
            Self::KvAppendFp8R512 => emitter.emit_kv_append_fp8_r512(),
            Self::KvAppendFp8R256 => emitter.emit_kv_append_fp8_r256(),
            Self::EmbedGatherQ4 => emitter.emit_embed_gather_q4(),
            Self::EmbedGatherQ5 => emitter.emit_embed_gather_q5(),
            Self::EmbedGatherQ6 => emitter.emit_embed_gather_q6(),
            Self::MlxAffineQ2GemmF16 => emitter.emit_mlx_affine_q2_gemm_f16(),
            Self::MlxAffineQ2GemmF16T32 => emitter.emit_mlx_affine_q2_gemm_f16_t32(),
            Self::MlxAffineQ2GemmF16T16 => emitter.emit_mlx_affine_q2_gemm_f16_t16(),
            Self::MlxAffineQ2GemmF16T1 => emitter.emit_mlx_affine_q2_gemm_f16_t1(),
            Self::MlxAffineQ3GemmF16 => emitter.emit_mlx_affine_q3_gemm_f16(),
            Self::MlxAffineQ3GemmF16T32 => emitter.emit_mlx_affine_q3_gemm_f16_t32(),
            Self::MlxAffineQ3GemmF16T16 => emitter.emit_mlx_affine_q3_gemm_f16_t16(),
            Self::MlxAffineQ3GemmF16T1 => emitter.emit_mlx_affine_q3_gemm_f16_t1(),
            Self::MlxAffineQ4GemmF16 => emitter.emit_mlx_affine_q4_gemm_f16(),
            Self::MlxAffineQ4GemmF16T32 => emitter.emit_mlx_affine_q4_gemm_f16_t32(),
            Self::MlxAffineQ4GemmF16T16 => emitter.emit_mlx_affine_q4_gemm_f16_t16(),
            Self::Q4kStepGemmF16 => emitter.emit_q4k_step_gemm_f16(),
            Self::Q4kStepGemmF16T32 => emitter.emit_q4k_step_gemm_f16_t32(),
            Self::Q4kStepGemmF16T16 => emitter.emit_q4k_step_gemm_f16_t16(),
            Self::Q4kInt8Quantize => emitter.emit_q4k_int8_quantize(),
            Self::Q4kInt8T32 => emitter.emit_q4k_int8_t32(),
            Self::Q4kInt8C32 => emitter.emit_q4k_int8_c32(),
            Self::Q4kInt8T64 => emitter.emit_q4k_int8_t64(),
            Self::Q4kInt8C64 => emitter.emit_q4k_int8_c64(),
            Self::Q4kInt8T128 => emitter.emit_q4k_int8_t128(),
            Self::Q4kInt8C128 => emitter.emit_q4k_int8_c128(),
            Self::Q4kInt8D16 => emitter.emit_q4k_int8_d16(),
            Self::Q4kInt8Compact => emitter.emit_q4k_int8_compact(),
            Self::MlxAffineQ4GemmF16T1 => emitter.emit_mlx_affine_q4_gemm_f16_t1(),
            Self::MlxAffineQ4GemmF16T1c => emitter.emit_mlx_affine_q4_gemm_f16_t1c(),
            Self::MlxAffineQ5GemmF16 => emitter.emit_mlx_affine_q5_gemm_f16(),
            Self::MlxAffineQ5GemmF16T32 => emitter.emit_mlx_affine_q5_gemm_f16_t32(),
            Self::MlxAffineQ5GemmF16T16 => emitter.emit_mlx_affine_q5_gemm_f16_t16(),
            Self::MlxAffineQ5GemmF16T1 => emitter.emit_mlx_affine_q5_gemm_f16_t1(),
            Self::MlxAffineQ6GemmF16 => emitter.emit_mlx_affine_q6_gemm_f16(),
            Self::MlxAffineQ6GemmF16T32 => emitter.emit_mlx_affine_q6_gemm_f16_t32(),
            Self::MlxAffineQ6GemmF16T16 => emitter.emit_mlx_affine_q6_gemm_f16_t16(),
            Self::MlxAffineQ6GemmF16T1 => emitter.emit_mlx_affine_q6_gemm_f16_t1(),
            Self::MlxAffineQ8GemmF16 => emitter.emit_mlx_affine_q8_gemm_f16(),
            Self::MlxAffineQ8GemmF16T32 => emitter.emit_mlx_affine_q8_gemm_f16_t32(),
            Self::MlxAffineQ8GemmF16T16 => emitter.emit_mlx_affine_q8_gemm_f16_t16(),
            Self::MlxAffineQ8GemmF16T1 => emitter.emit_mlx_affine_q8_gemm_f16_t1(),
            Self::MlxAffineQ8GemmF16T1c => emitter.emit_mlx_affine_q8_gemm_f16_t1c(),
            Self::MlxAffineGather => emitter.emit_mlx_affine_gather(),
        }
    }

    /// **The assembly this program's bytes came from**, or `None` where there is no such file.
    ///
    /// `F32Add` is built from a typed kernel IR rather than from a source of record, which is a
    /// real difference and not a gap: its argument width is declared by the IR. Every other program
    /// names the file `kernel-forge` reproduces and the emitter was adopted from, and
    /// `every_source_this_list_names_exists` keeps the name from outliving the file — one of these
    /// already had: the `q6_gemv` emitter said `v3` while the tree carried `v4`, and the bytes were
    /// `v4`'s.
    #[must_use]
    pub const fn source(self) -> Option<&'static str> {
        match self {
            Self::RmsBatched => Some("rms_batched_gfx1201_v1.s"),
            Self::RmsSum => Some("rms_q8_fused_gfx1201_v7.s"),
            Self::Q8Quantize => Some("q8_quantize_gfx1201_v1.s"),
            Self::AttentionFlash => Some("attention_flash_gfx1201_v1.s"),
            Self::AttentionFlashInt4Keys => Some("attention_flash_int4k_gfx1201_v1.s"),
            Self::AttentionFlashInt4KeysFp8Values => {
                Some("attention_flash_int4k_fp8v_gfx1201_v1.s")
            }
            Self::AttentionFlashFp8KeysFp8Values => Some("attention_flash_fp8k_fp8v_gfx1201_v1.s"),
            Self::AttentionFlashFp8KeysFp8ValuesH4 => {
                Some("attention_flash_fp8k_fp8v_h4_gfx1201_v1.s")
            }
            Self::AttentionFlashFp8KeysFp8ValuesH8 => {
                Some("attention_flash_fp8k_fp8v_h8_gfx1201_v1.s")
            }
            Self::AttentionFlashFp8KeysFp8ValuesH12 => {
                Some("attention_flash_fp8k_fp8v_h12_gfx1201_v1.s")
            }
            Self::AttentionFlashFp8KeysFp8ValuesH16 => {
                Some("attention_flash_fp8k_fp8v_h16_gfx1201_v1.s")
            }
            Self::AttentionDecode => Some("attention_decode_gfx1201_v3.s"),
            Self::AttentionDecodeFused => Some("attention_decode_fused_gfx1201_v1.s"),
            Self::AttentionDecodeFusedFp8 => Some("attention_decode_fused_fp8_gfx1201_v1.s"),
            Self::AttentionDecodeFusedFp8H4 => Some("attention_decode_fused_fp8_h4_gfx1201_v1.s"),
            Self::AttentionDecodeFusedFp8H8 => Some("attention_decode_fused_fp8_h8_gfx1201_v1.s"),
            Self::AttentionDecodeFusedFp8H12 => Some("attention_decode_fused_fp8_h12_gfx1201_v1.s"),
            Self::AttentionDecodeFusedFp8H16 => Some("attention_decode_fused_fp8_h16_gfx1201_v1.s"),
            Self::AttentionDecodeRows => Some("attention_decode_rows_gfx1201_v1.s"),
            Self::AttentionDecodeRowsFp8 => Some("attention_decode_rows_fp8_gfx1201_v1.s"),
            Self::AttentionDecodeRowsFp8H4 => Some("attention_decode_rows_fp8_h4_gfx1201_v1.s"),
            Self::AttentionDecodeRowsFp8H8 => Some("attention_decode_rows_fp8_h8_gfx1201_v1.s"),
            Self::AttentionDecodeRowsFp8H12 => Some("attention_decode_rows_fp8_h12_gfx1201_v1.s"),
            Self::AttentionDecodeRowsFp8H16 => Some("attention_decode_rows_fp8_h16_gfx1201_v1.s"),
            Self::AttentionWideRows => Some("attention_wide_rows_gfx1201_v1.s"),
            Self::AttentionDecodeInt4Keys => Some("attention_decode_int4k_gfx1201_v1.s"),
            Self::AttentionDecodeInt4KeysFp8Values => {
                Some("attention_decode_int4k_fp8v_gfx1201_v1.s")
            }
            Self::PrefillHalf => Some("prefill_half_gfx1201_v1.s"),
            Self::Q4GemmF16 => Some("q4_gemm_f16_gfx1201_v1.s"),
            Self::Q4GemmF16T48 => Some("q4_gemm_f16_t48_gfx1201_v1.s"),
            Self::Q40GemmF16 => Some("q4_0_gemm_f16_gfx1201_v1.s"),
            Self::Q40GemmF16T48 => Some("q4_0_gemm_f16_t48_gfx1201_v1.s"),
            Self::Q40GemmF16T128 => Some("q4_0_gemm_f16_t128_gfx1201_v1.s"),
            Self::Q6GemmF16 => Some("q6_gemm_f16_gfx1201_v1.s"),
            Self::Q6GemmF16T48 => Some("q6_gemm_f16_t48_gfx1201_v1.s"),
            Self::Q4GemmF16T32 => Some("q4_gemm_f16_t32_gfx1201_v1.s"),
            Self::Q40GemmF16T32 => Some("q4_0_gemm_f16_t32_gfx1201_v1.s"),
            Self::Q6GemmF16T32 => Some("q6_gemm_f16_t32_gfx1201_v1.s"),
            Self::Q4GemmF16T16 => Some("q4_gemm_f16_t16_gfx1201_v1.s"),
            Self::Q40GemmF16T16 => Some("q4_0_gemm_f16_t16_gfx1201_v1.s"),
            Self::Q40GemmF16T1c => Some("q4_0_gemm_f16_t1c_gfx1201_v1.s"),
            Self::Q4LoneRow => Some("q4_lone_row_gfx1201_v1.s"),
            Self::Q4LoneRowC => Some("q4_lone_row_c_gfx1201_v1.s"),
            Self::Q6GemmF16T16 => Some("q6_gemm_f16_t16_gfx1201_v1.s"),
            Self::RotaryBatched => Some("rotary_batched_gfx1201_v1.s"),
            Self::RotaryHalf => Some("rotary_half_gfx1201_v1.s"),
            Self::RotaryInt4 => Some("rotary_int4_gfx1201_v1.s"),
            Self::KvAppendBatched => Some("kv_append_batched_gfx1201_v1.s"),
            Self::KvAppendBatchedInt4Keys => Some("kv_append_batched_int4_gfx1201_v1.s"),
            Self::KvAppendBatchedInt4KeysFp8Values => {
                Some("kv_append_batched_int4k_fp8v_gfx1201_v1.s")
            }
            Self::GatedSiluQ8 => Some("gated_silu_q8_gfx1201_v1.s"),
            Self::F32Add => None,
            Self::EmbedGather => Some("embed_gather_gfx1201_v1.s"),
            Self::F32Argmax => Some("f32_argmax_gfx1201_v1.s"),
            Self::F32ArgmaxPick => Some("f32_argmax_pick_gfx1201_v1.s"),
            Self::F32SampledPick => Some("f32_sampled_pick_gfx1201_v1.s"),
            Self::F32SpeculativePick => Some("f32_speculative_pick_gfx1201_v1.s"),
            Self::ChainIds => Some("chain_ids_gfx1201_v1.s"),
            Self::F32MaskWords => Some("f32_mask_words_gfx1201_v1.s"),
            Self::Q4GemvWave32 => Some("q4_gemv_gfx1201_v13.s"),
            Self::Q6Gemv => Some("q6_gemv_gfx1201_v4.s"),
            Self::SiluHalf => Some("silu_half_gfx1201_v1.s"),
            Self::HeadNormRotary => Some("head_norm_rotary_gfx1201_v1.s"),
            Self::HeadNormRotaryRows => Some("head_norm_rotary_rows_gfx1201_v1.s"),
            Self::RotaryPairsTable => Some("rotary_pairs_table_gfx1201_v1.s"),
            Self::RowMean => Some("row_mean_gfx1201_v1.s"),
            Self::KvAppendBatched512 => Some("kv_append_batched_512_gfx1201_v1.s"),
            Self::KvAppendBatched512Indexed => Some("kv_append_batched_512_indexed_gfx1201_v1.s"),
            Self::KvAppendBatched256Indexed => Some("kv_append_batched_256_indexed_gfx1201_v1.s"),
            Self::KvAppendBatched256 => Some("kv_append_batched_256_gfx1201_v1.s"),
            Self::AttentionFlashH64x32Bidirectional => {
                Some("attention_flash_h64x32_bidirectional_gfx1201_v1.s")
            }
            Self::AttentionFlashDflash => Some("attention_flash_dflash_gfx1201_v1.s"),
            Self::DflashConv => Some("dflash_conv_gfx1201_v1.s"),
            Self::AttentionFlashDspine => Some("attention_flash_dspine_gfx1201_v1.s"),
            Self::AttentionFlashDspineSeats => Some("attention_flash_dspine_seats_gfx1201_v1.s"),
            Self::AttentionFlashDspineSeatsH16 => {
                Some("attention_flash_dspine_seats_h16_gfx1201_v1.s")
            }
            Self::AttentionFlashGemma4DflashSlidingSeats => {
                Some("attention_flash_gemma4_dflash_sliding_seats_gfx1201_v1.s")
            }
            Self::AttentionFlashGemma4DflashFullSeats => {
                Some("attention_flash_gemma4_dflash_full_seats_gfx1201_v1.s")
            }
            Self::AttentionFlashGemma4DflashRankSlidingSeats => {
                Some("attention_flash_gemma4_dflash_rank_sliding_seats_gfx1201_v1.s")
            }
            Self::AttentionFlashGemma4DflashRankFullSeats => {
                Some("attention_flash_gemma4_dflash_rank_full_seats_gfx1201_v1.s")
            }
            Self::AttentionFlashGemma4Dflash12bSlidingSeats => {
                Some("attention_flash_gemma4_dflash12b_sliding_seats_gfx1201_v1.s")
            }
            Self::AttentionFlashGemma4Dflash12bFullSeats => {
                Some("attention_flash_gemma4_dflash12b_full_seats_gfx1201_v1.s")
            }
            Self::AttentionFlashGemma4Dflash12bRankSlidingSeats => {
                Some("attention_flash_gemma4_dflash12b_rank_sliding_seats_gfx1201_v1.s")
            }
            Self::AttentionFlashGemma4Dflash12bRankFullSeats => {
                Some("attention_flash_gemma4_dflash12b_rank_full_seats_gfx1201_v1.s")
            }
            Self::AttentionFlashMuseDflashSeats => {
                Some("attention_flash_muse_dflash_seats_gfx1201_v1.s")
            }
            Self::AttentionFlashMuseDflashRankSeats => {
                Some("attention_flash_muse_dflash_rank_seats_gfx1201_v1.s")
            }
            Self::AttentionFlashDspineSeatsH8 => {
                Some("attention_flash_dspine_seats_h8_gfx1201_v1.s")
            }
            Self::AttentionFlashQwen4DflashSlidingSeats => {
                Some("attention_flash_qwen4_dflash_sliding_seats_gfx1201_v1.s")
            }
            Self::AttentionFlashQwen4DflashRankSlidingSeats => {
                Some("attention_flash_qwen4_dflash_rank_sliding_seats_gfx1201_v1.s")
            }
            Self::DspineRowScale => Some("dspine_row_scale_gfx1201_v1.s"),
            Self::DspineMessage => Some("dspine_message_gfx1201_v1.s"),
            Self::DspineFinish => Some("dspine_finish_gfx1201_v1.s"),
            Self::DspineRankSum => Some("dspine_rank_sum_gfx1201_v1.s"),
            Self::DspineResolve => Some("dspine_resolve_gfx1201_v1.s"),
            Self::F32Top16 => Some("f32_top16_gfx1201_v1.s"),
            Self::CopyFlat => Some("copy_flat_gfx1201_v1.s"),
            Self::PrefetchLines => Some("prefetch_lines_gfx1201_v1.s"),
            Self::Q4GemvC2 => Some("q4_gemv_c2_gfx1201_v1.s"),
            Self::AttentionFlashGemmaSliding => Some("attention_flash_gemma_sliding_gfx1201_v1.s"),
            Self::AttentionFlashGemmaFull => Some("attention_flash_gemma_full_gfx1201_v1.s"),
            Self::GeluTanhHalf => Some("gelu_tanh_half_gfx1201_v1.s"),
            Self::Stamp => Some("stamp_gfx1201_v1.s"),
            Self::PrefillHalfMx => Some("prefill_half_mx_gfx1201_v1.s"),
            Self::SiluHalfMx => Some("silu_half_mx_gfx1201_v1.s"),
            Self::RmsRow => Some("rms_row_gfx1201_v1.s"),
            Self::RmsRowSigmoid => Some("rms_row_sigmoid_gfx1201_v1.s"),
            Self::RmsRows => Some("rms_rows_gfx1201_v1.s"),
            Self::RmsRowsSigmoid => Some("rms_rows_sigmoid_gfx1201_v1.s"),
            Self::RmsRowWide => Some("rms_row_wide_gfx1201_v1.s"),
            Self::L2Row => Some("l2_row_gfx1201_v1.s"),
            Self::Elementwise => Some("elementwise_gfx1201_v1.s"),
            Self::StreamPleConv => Some("stream_ple_conv_gfx1201_v1.s"),
            Self::StreamPleGate => Some("stream_ple_gate_gfx1201_v1.s"),
            Self::StreamOps => Some("stream_ops_gfx1201_v1.s"),
            Self::StreamNorm => Some("stream_norm_gfx1201_v1.s"),
            Self::RotaryPartial => Some("rotary_partial_gfx1201_v1.s"),
            Self::RotaryImrope => Some("rotary_imrope_gfx1201_v1.s"),
            Self::ConvCausal => Some("conv_causal_gfx1201_v1.s"),
            Self::NanoDelta => Some("nano_delta_gfx1201_v1.s"),
            Self::NanoProduct => Some("nano_product_gfx1201_v1.s"),
            Self::NanoGridProduct => Some("nano_grid_product_gfx1201_v1.s"),
            Self::NanoBookProduct => Some("nano_book_product_gfx1201_v1.s"),
            Self::NanoProductTiles => Some("nano_product_tiles_gfx1201_v1.s"),
            Self::NanoExpertTiles => Some("nano_expert_tiles_gfx1201_v1.s"),
            Self::NanoWideTiles => Some("nano_wide_tiles_gfx1201_v1.s"),
            Self::NanoInt8Quantize => Some("nano_int8_quantize_gfx1201_v1.s"),
            Self::NanoInt8Q8 => Some("nano_int8_q8_gfx1201_v1.s"),
            Self::NanoInt8Q8Up => Some("nano_int8_q8_up_gfx1201_v1.s"),
            Self::NanoInt8Mxfp4 => Some("nano_int8_mxfp4_gfx1201_v1.s"),
            Self::NanoInt8Mxfp4Up => Some("nano_int8_mxfp4_up_gfx1201_v1.s"),
            Self::NanoInt8Q6k => Some("nano_int8_q6k_gfx1201_v1.s"),
            Self::NanoInt8Q6kUp => Some("nano_int8_q6k_up_gfx1201_v1.s"),
            Self::NanoInt8Iq3s => Some("nano_int8_iq3s_gfx1201_v1.s"),
            Self::NanoInt8Iq3xxs => Some("nano_int8_iq3xxs_gfx1201_v1.s"),
            Self::NanoInt8Q5k => Some("nano_int8_q5k_gfx1201_v1.s"),
            Self::NanoInt8Q5kUp => Some("nano_int8_q5k_up_gfx1201_v1.s"),
            Self::NanoInt8Q4k => Some("nano_int8_q4k_gfx1201_v1.s"),
            Self::NanoInt8Q4kUp => Some("nano_int8_q4k_up_gfx1201_v1.s"),
            Self::NanoInt8Iq4xs => Some("nano_int8_iq4xs_gfx1201_v1.s"),
            Self::NanoInt8Iq4xsUp => Some("nano_int8_iq4xs_up_gfx1201_v1.s"),
            Self::NanoInt8Iq2s => Some("nano_int8_iq2s_gfx1201_v1.s"),
            Self::NanoInt8Iq2xs => Some("nano_int8_iq2xs_gfx1201_v1.s"),
            Self::NanoInt8Iq2xsUp => Some("nano_int8_iq2xs_up_gfx1201_v1.s"),
            Self::NanoInt8Iq2xxs => Some("nano_int8_iq2xxs_gfx1201_v1.s"),
            Self::NanoInt8Iq2xxsUp => Some("nano_int8_iq2xxs_up_gfx1201_v1.s"),
            Self::NanoInt8Iq1s => Some("nano_int8_iq1s_gfx1201_v1.s"),
            Self::NanoInt16Quantize => Some("nano_int16_quantize_gfx1201_v1.s"),
            Self::NanoInt16Q8 => Some("nano_int16_q8_gfx1201_v1.s"),
            Self::NanoInt16Q8Up => Some("nano_int16_q8_up_gfx1201_v1.s"),
            Self::NanoInt16Mxfp4 => Some("nano_int16_mxfp4_gfx1201_v1.s"),
            Self::NanoInt16Mxfp4Up => Some("nano_int16_mxfp4_up_gfx1201_v1.s"),
            Self::NanoInt8Mxfp4Turned => Some("nano_int8_mxfp4_turned_gfx1201_v1.s"),
            Self::NanoInt16Mxfp4Live => Some("nano_int16_mxfp4_live_gfx1201_v1.s"),
            Self::NanoInt16Mxfp4Picked => Some("nano_int16_mxfp4_picked_gfx1201_v1.s"),
            Self::NanoInt16Q6k => Some("nano_int16_q6k_gfx1201_v1.s"),
            Self::NanoInt16Q6kUp => Some("nano_int16_q6k_up_gfx1201_v1.s"),
            Self::NanoInt16Iq3s => Some("nano_int16_iq3s_gfx1201_v1.s"),
            Self::NanoInt16Iq3xxs => Some("nano_int16_iq3xxs_gfx1201_v1.s"),
            Self::NanoInt16Q5k => Some("nano_int16_q5k_gfx1201_v1.s"),
            Self::NanoInt16Q5kUp => Some("nano_int16_q5k_up_gfx1201_v1.s"),
            Self::NanoInt16Q4k => Some("nano_int16_q4k_gfx1201_v1.s"),
            Self::NanoInt16Q4kUp => Some("nano_int16_q4k_up_gfx1201_v1.s"),
            Self::NanoInt16Iq4xs => Some("nano_int16_iq4xs_gfx1201_v1.s"),
            Self::NanoInt16Iq4xsUp => Some("nano_int16_iq4xs_up_gfx1201_v1.s"),
            Self::NanoInt16Iq2s => Some("nano_int16_iq2s_gfx1201_v1.s"),
            Self::NanoInt16Iq2xs => Some("nano_int16_iq2xs_gfx1201_v1.s"),
            Self::NanoInt16Iq2xsUp => Some("nano_int16_iq2xs_up_gfx1201_v1.s"),
            Self::NanoInt16Iq2xxs => Some("nano_int16_iq2xxs_gfx1201_v1.s"),
            Self::NanoInt16Iq2xxsUp => Some("nano_int16_iq2xxs_up_gfx1201_v1.s"),
            Self::NanoInt16Iq1s => Some("nano_int16_iq1s_gfx1201_v1.s"),
            Self::NanoRowsVisit => Some("nano_rows_visit_gfx1201_v1.s"),
            Self::NanoRowsCombine => Some("nano_rows_combine_gfx1201_v1.s"),
            Self::NanoRowsJoin => Some("nano_rows_join_gfx1201_v1.s"),
            Self::NanoRowsMix => Some("nano_rows_mix_gfx1201_v1.s"),
            Self::NanoRowsFold => Some("nano_rows_fold_gfx1201_v1.s"),
            Self::NanoPickPeaks => Some("nano_pick_peaks_gfx1201_v1.s"),
            Self::NanoPickGreedy => Some("nano_pick_greedy_gfx1201_v1.s"),
            Self::NanoSamplePeak => Some("nano_sample_peak_gfx1201_v1.s"),
            Self::NanoSampleMass => Some("nano_sample_mass_gfx1201_v1.s"),
            Self::NanoSampleDraw => Some("nano_sample_draw_gfx1201_v1.s"),
            Self::NanoSampleSend => Some("nano_sample_send_gfx1201_v1.s"),
            Self::NanoStepRoute => Some("nano_step_route_gfx1201_v1.s"),
            Self::NanoStepRates => Some("nano_step_rates_gfx1201_v1.s"),
            Self::NanoStepStore => Some("nano_step_store_gfx1201_v1.s"),
            Self::NanoLoneVisit => Some("nano_lone_visit_gfx1201_v1.s"),
            Self::NanoLoneCombine => Some("nano_lone_combine_gfx1201_v1.s"),
            Self::NanoStepVisit => Some("nano_step_visit_gfx1201_v1.s"),
            Self::NanoStepCombine => Some("nano_step_combine_gfx1201_v1.s"),
            Self::NanoStepMix => Some("nano_step_mix_gfx1201_v1.s"),
            Self::NanoStepDelta => Some("nano_step_delta_gfx1201_v1.s"),
            Self::NanoStepNorm => Some("nano_step_norm_gfx1201_v1.s"),
            Self::NanoStepOrder => Some("nano_step_order_gfx1201_v1.s"),
            Self::NanoStepGather => Some("nano_step_gather_gfx1201_v1.s"),
            Self::NanoStepEmbedQ8 => Some("nano_step_embed_q8_gfx1201_v1.s"),
            Self::NanoStepEmbedQ4k => Some("nano_step_embed_q4k_gfx1201_v1.s"),
            Self::NanoStepEmbedQ5k => Some("nano_step_embed_q5k_gfx1201_v1.s"),
            Self::NanoStepEmbedQ6k => Some("nano_step_embed_q6k_gfx1201_v1.s"),
            Self::NanoStepEmbedBf16 => Some("nano_step_embed_bf16_gfx1201_v1.s"),
            Self::NanoSparseNorm => Some("nano_sparse_norm_gfx1201_v1.s"),
            Self::NanoSparseTurn => Some("nano_sparse_turn_gfx1201_v1.s"),
            Self::NanoSparseScores => Some("nano_sparse_scores_gfx1201_v1.s"),
            Self::NanoBf16Product => Some("nano_bf16_product_gfx1201_v1.s"),
            Self::NanoBf16Grouped => Some("nano_bf16_grouped_gfx1201_v1.s"),
            Self::NanoBf16GroupedUp => Some("nano_bf16_grouped_up_gfx1201_v1.s"),
            Self::NanoBf16Expert => Some("nano_bf16_expert_gfx1201_v1.s"),
            Self::NanoBf16ExpertUp => Some("nano_bf16_expert_up_gfx1201_v1.s"),
            Self::NanoSparseSeek => Some("nano_sparse_seek_gfx1201_v1.s"),
            Self::NanoSparseMatch => Some("nano_sparse_match_gfx1201_v1.s"),
            Self::NanoSparseWeigh => Some("nano_sparse_weigh_gfx1201_v1.s"),
            Self::NanoSparseGather => Some("nano_sparse_gather_gfx1201_v1.s"),
            Self::NanoSparseSelect => Some("nano_sparse_select_gfx1201_v1.s"),
            Self::NanoSparseDots => Some("nano_sparse_dots_gfx1201_v1.s"),
            Self::NanoSparseShares => Some("nano_sparse_shares_gfx1201_v1.s"),
            Self::NanoSparseSums => Some("nano_sparse_sums_gfx1201_v1.s"),
            Self::NanoSparseJoin => Some("nano_sparse_join_gfx1201_v1.s"),
            Self::NanoHeadJoin => Some("nano_head_join_gfx1201_v1.s"),
            Self::NanoHeadKept => Some("nano_head_kept_gfx1201_v1.s"),
            Self::NanoUnsureMix => Some("nano_unsure_mix_gfx1201_v1.s"),
            Self::NanoUnsureDelta => Some("nano_unsure_delta_gfx1201_v1.s"),
            Self::NanoCoarseCodes => Some("nano_coarse_codes_gfx1201_v1.s"),
            Self::NanoCoarseRanks => Some("nano_coarse_ranks_gfx1201_v1.s"),
            Self::NanoCoarseList => Some("nano_coarse_list_gfx1201_v1.s"),
            Self::NanoCoarseRows => Some("nano_coarse_rows_gfx1201_v1.s"),
            Self::NanoCoarsePick => Some("nano_coarse_pick_gfx1201_v1.s"),
            Self::DeltaRule => Some("delta_rule_gfx1201_v1.s"),
            Self::DeltaRuleSigmoid => Some("delta_rule_sigmoid_gfx1201_v1.s"),
            Self::DeltaRuleF16 => Some("delta_rule_f16_gfx1201_v1.s"),
            Self::DeltaChunked => Some("delta_chunked_gfx1201_v1.s"),
            Self::DeltaWmma => Some("delta_wmma_gfx1201_v1.s"),
            Self::DeltaSplit => Some("delta_split_gfx1201_v1.s"),
            Self::AttentionWide => Some("attention_wide_gfx1201_v1.s"),
            Self::AttentionWideIndexed => Some("attention_wide_indexed_gfx1201_v1.s"),
            Self::AttentionWideIndexedKv1 => Some("attention_wide_indexed_kv1_gfx1201_v1.s"),
            Self::AttentionWideInt4KeysFp8Values => Some("attention_wide_int4k_fp8v_gfx1201_v1.s"),
            Self::AttentionWideTiled => Some("attention_wide_tiled_gfx1201_v1.s"),
            Self::AttentionFlashWide => Some("attention_flash_wide_gfx1201_v1.s"),
            Self::AttentionFlashWideInt4KeysFp8Values => {
                Some("attention_flash_wide_int4k_fp8v_gfx1201_v1.s")
            }
            Self::Q8GemmF16 => Some("q8_gemm_f16_gfx1201_v1.s"),
            Self::Q4GemmF16T1 => Some("q4_gemm_f16_t1_gfx1201_v1.s"),
            Self::Q4GemmF16T1c => Some("q4_gemm_f16_t1c_gfx1201_v1.s"),
            Self::Q6GemmF16T1 => Some("q6_gemm_f16_t1_gfx1201_v1.s"),
            Self::Q6GemmF16T1c => Some("q6_gemm_f16_t1c_gfx1201_v1.s"),
            Self::Q8GemmF16T1 => Some("q8_gemm_f16_t1_gfx1201_v1.s"),
            Self::Q8GemmF16T1Ahead => Some("q8_gemm_f16_t1_ahead_gfx1201_v1.s"),
            Self::Q8GemmF16T16 => Some("q8_gemm_f16_t16_gfx1201_v1.s"),
            Self::Q8GemmF16T32 => Some("q8_gemm_f16_t32_gfx1201_v1.s"),
            Self::HalfFlat => Some("half_flat_gfx1201_v1.s"),
            Self::SiluHalfFlat => Some("silu_half_flat_gfx1201_v1.s"),
            Self::SiluHalfFlatMx => Some("silu_half_flat_mx_gfx1201_v1.s"),
            Self::HalfFlatMx => Some("half_flat_mx_gfx1201_v1.s"),
            Self::HeadNormRotaryFp8 => Some("head_norm_rotary_fp8_gfx1201_v1.s"),
            Self::SigmoidGateHalfMx => Some("sigmoid_gate_half_mx_gfx1201_v1.s"),
            Self::Q8GemvF16 => Some("q8_gemv_f16_gfx1201_v1.s"),
            Self::Q4GemvF16 => Some("q4_gemv_f16_gfx1201_v1.s"),
            Self::Q4GemvF16C2 => Some("q4_gemv_f16_c2_gfx1201_v1.s"),
            Self::NucleusSampling => Some("nucleus_sampling_gfx1201_v1.s"),
            Self::Nvfp4GemmF16 => Some("nvfp4_gemm_f16_gfx1201_v1.s"),
            Self::Nvfp4GemmF16T1 => Some("nvfp4_gemm_f16_t1_gfx1201_v1.s"),
            Self::Nvfp4GemmF16T16 => Some("nvfp4_gemm_f16_t16_gfx1201_v1.s"),
            Self::Nvfp4GemmF16T32 => Some("nvfp4_gemm_f16_t32_gfx1201_v1.s"),
            Self::Mxfp4GemmF16 => Some("mxfp4_gemm_f16_gfx1201_v1.s"),
            Self::Mxfp4GemmF16T48 => Some("mxfp4_gemm_f16_t48_gfx1201_v1.s"),
            Self::Mxfp4GemmF16T1 => Some("mxfp4_gemm_f16_t1_gfx1201_v1.s"),
            Self::Mxfp4GemmF16T16 => Some("mxfp4_gemm_f16_t16_gfx1201_v1.s"),
            Self::Mxfp4GemmF16T16Glu => Some("mxfp4_gemm_f16_t16_glu_gfx1201_v1.s"),
            Self::Mxfp4GemmF16T64Glu => Some("mxfp4_gemm_f16_t64_glu_gfx1201_v1.s"),
            Self::Bf16Rerank => Some("bf16_rerank_gfx1201_v1.s"),
            Self::Q6Rerank => Some("q6_rerank_gfx1201_v1.s"),
            Self::Mxfp4GemmF16T32 => Some("mxfp4_gemm_f16_t32_gfx1201_v1.s"),
            Self::Mxfp4GemmF16T256 => Some("mxfp4_gemm_f16_t256_gfx1201_v1.s"),
            Self::Mxfp4GemmF16T64 => Some("mxfp4_gemm_f16_t64_gfx1201_v1.s"),
            Self::Mxfp4GemmF16T256Glu => Some("mxfp4_gemm_f16_t256_glu_gfx1201_v1.s"),
            Self::MxQuantizeHalf => Some("mx_quantize_half_gfx1201_v1.s"),
            Self::Fp8QuantizeHalf => Some("fp8_quantize_half_gfx1201_v1.s"),
            Self::SiluHalfFlatFp8 => Some("silu_half_flat_fp8_gfx1201_v1.s"),
            Self::Bf16GemmF16 => Some("bf16_gemm_f16_gfx1201_v1.s"),
            Self::Bf16GemmF16T1 => Some("bf16_gemm_f16_t1_gfx1201_v1.s"),
            Self::Bf16GemmF16T16 => Some("bf16_gemm_f16_t16_gfx1201_v1.s"),
            Self::Bf16GemmF16T32 => Some("bf16_gemm_f16_t32_gfx1201_v1.s"),
            Self::F16GemmF16 => Some("f16_gemm_f16_gfx1201_v1.s"),
            Self::F16GemmF16T32 => Some("f16_gemm_f16_t32_gfx1201_v1.s"),
            Self::F16GemmF16T16 => Some("f16_gemm_f16_t16_gfx1201_v1.s"),
            Self::F16GemmF16T128 => Some("f16_gemm_f16_t128_gfx1201_v1.s"),
            Self::EmbedGatherBf16 => Some("embed_gather_bf16_gfx1201_v1.s"),
            Self::Mxfp4Fp8CostProbe => Some("mxfp4_fp8_cost_probe_gfx1201_v1.s"),
            Self::EmbedGatherQ8 => Some("embed_gather_q8_gfx1201_v1.s"),
            Self::Q5GemmF16 => Some("q5_gemm_f16_gfx1201_v1.s"),
            Self::Q5GemmF16T48 => Some("q5_gemm_f16_t48_gfx1201_v1.s"),
            Self::Q5GemmF16T32 => Some("q5_gemm_f16_t32_gfx1201_v1.s"),
            Self::Q5GemmF16T16 => Some("q5_gemm_f16_t16_gfx1201_v1.s"),
            Self::Q5GemmF16T1 => Some("q5_gemm_f16_t1_gfx1201_v1.s"),
            Self::AttentionFlashH128 => Some("attention_flash_h128_gfx1201_v1.s"),
            Self::AttentionFlashH128x32 => Some("attention_flash_h128x32_gfx1201_v1.s"),
            Self::AttentionFlashMha128 => Some("attention_flash_mha128_gfx1201_v1.s"),
            Self::KvAppendBatched2048 => Some("kv_append_batched_2048_gfx1201_v1.s"),
            Self::AttentionDecodeMha128 => Some("attention_decode_mha128_gfx1201_v1.s"),
            Self::AttentionDecodeRowsMha128 => Some("attention_decode_rows_mha128_gfx1201_v1.s"),
            Self::AttentionFlashMha128H4 => Some("attention_flash_mha128_h4_gfx1201_v1.s"),
            Self::AttentionFlashMha128H8 => Some("attention_flash_mha128_h8_gfx1201_v1.s"),
            Self::AttentionFlashH128x32H16 => Some("attention_flash_h128x32_h16_gfx1201_v1.s"),
            Self::AttentionFlashH128x32H8 => Some("attention_flash_h128x32_h8_gfx1201_v1.s"),
            Self::AttentionDecodeMha128H4 => Some("attention_decode_mha128_h4_gfx1201_v1.s"),
            Self::AttentionDecodeMha128H8 => Some("attention_decode_mha128_h8_gfx1201_v1.s"),
            Self::AttentionDecodeRowsMha128H4 => {
                Some("attention_decode_rows_mha128_h4_gfx1201_v1.s")
            }
            Self::AttentionDecodeRowsMha128H8 => {
                Some("attention_decode_rows_mha128_h8_gfx1201_v1.s")
            }
            Self::CopyColumns => Some("copy_columns_gfx1201_v1.s"),
            Self::ExchangeFlags => Some("exchange_flags_gfx1201_v1.s"),
            Self::SyncProbe => Some("sync_probe_gfx1201_v1.s"),
            Self::VoxOps => Some("vox_ops_gfx1201_v1.s"),
            Self::AttentionFlashVoxSeats => Some("attention_flash_vox_seats_gfx1201_v1.s"),
            Self::AttentionFlashVoxBidirectionalSeats => {
                Some("attention_flash_vox_bidirectional_seats_gfx1201_v1.s")
            }
            Self::Phases => Some("phases_gfx1201_v1.s"),
            Self::PhaseQ8GemmF16T1 => Some("phase_q8_gemm_f16_t1_gfx1201_v1.s"),
            Self::PhaseMoeRoutePartialsE256 => Some("phase_moe_route_partials_e256_gfx1201_v1.s"),
            Self::PhaseMoeRouteE256Shared => Some("phase_moe_route_e256_shared_gfx1201_v1.s"),
            Self::PhaseQ4GemmF16ExpertsGluT1 => {
                Some("phase_q4_gemm_f16_experts_glu_t1_gfx1201_v1.s")
            }
            Self::PhaseQ4GemmF16ExpertsT1 => Some("phase_q4_gemm_f16_experts_t1_gfx1201_v1.s"),
            Self::PhaseExchangeFlags => Some("phase_exchange_flags_gfx1201_v1.s"),
            Self::PhaseStreamNorm => Some("phase_stream_norm_gfx1201_v1.s"),
            Self::PhaseBf16GemmF16T1 => Some("phase_bf16_gemm_f16_t1_gfx1201_v1.s"),
            Self::PhaseConvCausal => Some("phase_conv_causal_gfx1201_v1.s"),
            Self::PhasePrefetchLines => Some("phase_prefetch_lines_gfx1201_v1.s"),
            Self::PhaseElementwise => Some("phase_elementwise_gfx1201_v1.s"),
            Self::MoeRoute => Some("moe_route_gfx1201_v1.s"),
            Self::MoeRouteE256Shared => Some("moe_route_e256_shared_gfx1201_v1.s"),
            Self::MoeRoutePartialsE256 => Some("moe_route_partials_e256_gfx1201_v1.s"),
            Self::MoeRoutePartialsE256Rows => Some("moe_route_partials_e256_rows_gfx1201_v1.s"),
            Self::MoeGroup => Some("moe_group_gfx1201_v1.s"),
            Self::MoeGroupE256 => Some("moe_group_e256_gfx1201_v1.s"),
            Self::QsaIndexSelect => Some("qsa_index_select_gfx1201_v1.s"),
            Self::QsaIndexScores => Some("qsa_index_scores_gfx1201_v1.s"),
            Self::QsaIndexPrep => Some("qsa_index_prep_gfx1201_v1.s"),
            Self::MoeGatherHalf => Some("moe_gather_half_gfx1201_v1.s"),
            Self::Q4GemmF16Experts => Some("q4_gemm_f16_experts_gfx1201_v1.s"),
            Self::Q4GemmF16ExpertsT1 => Some("q4_gemm_f16_experts_t1_gfx1201_v1.s"),
            Self::Q4GemmF16ExpertsGlu => Some("q4_gemm_f16_experts_glu_gfx1201_v1.s"),
            Self::Q4GemmF16ExpertsGluT1 => Some("q4_gemm_f16_experts_glu_t1_gfx1201_v1.s"),
            Self::Q6GemmF16Experts => Some("q6_gemm_f16_experts_gfx1201_v1.s"),
            Self::MoeCombine => Some("moe_combine_gfx1201_v1.s"),
            Self::AttentionFlashWideH12 => Some("attention_flash_wide_h12_gfx1201_v1.s"),
            Self::AttentionFlashWideQ8 => Some("attention_flash_wide_q8_gfx1201_v1.s"),
            Self::AttentionFlashWideQ4 => Some("attention_flash_wide_q4_gfx1201_v1.s"),
            Self::AttentionFlashWideQ16 => Some("attention_flash_wide_q16_gfx1201_v1.s"),
            Self::AttentionFlashWideQ16Kv2 => Some("attention_flash_wide_q16_kv2_gfx1201_v1.s"),
            Self::AttentionHeadRowsQ16Kv2 => Some("attention_head_rows_q16_kv2_gfx1201_v1.s"),
            Self::AttentionFlashWideQ8Kv1 => Some("attention_flash_wide_q8_kv1_gfx1201_v1.s"),
            Self::AttentionHeadRowsQ8Kv1 => Some("attention_head_rows_q8_kv1_gfx1201_v1.s"),
            Self::AttentionFlashWideH6 => Some("attention_flash_wide_h6_gfx1201_v1.s"),
            Self::AttentionWideGrid => Some("attention_wide_grid_gfx1201_v1.s"),
            Self::AttentionFlashWideGrid => Some("attention_flash_wide_grid_gfx1201_v1.s"),
            Self::AttentionFlashWideGridH12 => Some("attention_flash_wide_grid_h12_gfx1201_v1.s"),
            Self::AttentionFlashWideGridH6 => Some("attention_flash_wide_grid_h6_gfx1201_v1.s"),
            Self::AttentionGridMerge => Some("attention_grid_merge_gfx1201_v1.s"),
            Self::CopyList => Some("copy_list_gfx1201_v1.s"),
            Self::AttentionFlashH4 => Some("attention_flash_h4_gfx1201_v1.s"),
            Self::AttentionFlashH8 => Some("attention_flash_h8_gfx1201_v1.s"),
            Self::AttentionFlashH12 => Some("attention_flash_h12_gfx1201_v1.s"),
            Self::AttentionFlashH16 => Some("attention_flash_h16_gfx1201_v1.s"),
            Self::AttentionDecodeFusedH4 => Some("attention_decode_fused_h4_gfx1201_v1.s"),
            Self::AttentionDecodeFusedH8 => Some("attention_decode_fused_h8_gfx1201_v1.s"),
            Self::AttentionDecodeFusedH12 => Some("attention_decode_fused_h12_gfx1201_v1.s"),
            Self::AttentionDecodeFusedH16 => Some("attention_decode_fused_h16_gfx1201_v1.s"),
            Self::AttentionDecodeRowsH4 => Some("attention_decode_rows_h4_gfx1201_v1.s"),
            Self::AttentionDecodeRowsH8 => Some("attention_decode_rows_h8_gfx1201_v1.s"),
            Self::AttentionDecodeRowsH12 => Some("attention_decode_rows_h12_gfx1201_v1.s"),
            Self::AttentionDecodeRowsH16 => Some("attention_decode_rows_h16_gfx1201_v1.s"),
            Self::KvAppendBatched128 => Some("kv_append_batched_128_gfx1201_v1.s"),
            Self::KvAppendBatched384 => Some("kv_append_batched_384_gfx1201_v1.s"),
            Self::RotaryBatchedHeads => Some("rotary_batched_heads_gfx1201_v1.s"),
            Self::AttentionFlashFp8 => Some("attention_flash_fp8_gfx1201_v1.s"),
            Self::AttentionFlashFp8H12 => Some("attention_flash_fp8_h12_gfx1201_v1.s"),
            Self::AttentionFlashFp8H6 => Some("attention_flash_fp8_h6_gfx1201_v1.s"),
            Self::AttentionFlashFp8Cache => Some("attention_flash_fp8_cache_gfx1201_v1.s"),
            Self::AttentionFlashFp8CacheH12 => Some("attention_flash_fp8_cache_h12_gfx1201_v1.s"),
            Self::AttentionFlashFp8CacheH6 => Some("attention_flash_fp8_cache_h6_gfx1201_v1.s"),
            Self::MxActivationFp8Maximum => Some("mx_activation_fp8_maximum_gfx1201_v1.s"),
            Self::MxActivationFp8 => Some("mx_activation_fp8_gfx1201_v1.s"),
            Self::RmsFp8 => Some("rms_fp8_gfx1201_v1.s"),
            Self::HalfFp8 => Some("half_fp8_gfx1201_v1.s"),
            Self::Mxfp4W4a8T256 => Some("mxfp4_w4a8_t256_gfx1201_v1.s"),
            Self::Q40W4a8T256 => Some("q4_0_w4a8_t256_gfx1201_v1.s"),
            Self::MlxAffineQ4W4a8T256 => Some("mlx_affine_q4_w4a8_t256_gfx1201_v1.s"),
            Self::Mxfp4W4a8R32T16 => Some("mxfp4_w4a8_r32_t16_gfx1201_v1.s"),
            Self::Mxfp4W4a8R64T16 => Some("mxfp4_w4a8_r64_t16_gfx1201_v1.s"),
            Self::Mxfp4W4a8R64T64 => Some("mxfp4_w4a8_r64_t64_gfx1201_v1.s"),
            Self::Fp8ChannelActivation => Some("fp8_channel_activation_gfx1201_v1.s"),
            Self::Fp8ChannelMaximum => Some("fp8_channel_maximum_gfx1201_v1.s"),
            Self::Fp8ChannelT256 => Some("fp8_channel_t256_gfx1201_v1.s"),
            Self::Fp8ChannelR32T16 => Some("fp8_channel_r32_t16_gfx1201_v1.s"),
            Self::Fp8ChannelR64T16 => Some("fp8_channel_r64_t16_gfx1201_v1.s"),
            Self::Fp8ChannelR64T64 => Some("fp8_channel_r64_t64_gfx1201_v1.s"),
            Self::Nvfp4GemmF16T256 => Some("nvfp4_gemm_f16_t256_gfx1201_v1.s"),
            Self::AttentionFp8Fold => Some("attention_fp8_fold_gfx1201_v1.s"),
            Self::AttentionFp8 => Some("attention_fp8_gfx1201_v1.s"),
            Self::AttentionFp8Shared3 => Some("attention_fp8_shared3_gfx1201_v1.s"),
            Self::AttentionFp8Shared4 => Some("attention_fp8_shared4_gfx1201_v1.s"),
            Self::AttentionFp8Shared5 => Some("attention_fp8_shared5_gfx1201_v1.s"),
            Self::AttentionFp8Shared6 => Some("attention_fp8_shared6_gfx1201_v1.s"),
            Self::KvAppendFp8H128 => Some("kv_append_fp8_h128_gfx1201_v1.s"),
            Self::KvAppendFp8H128Keys1 => Some("kv_append_fp8_h128_keys1_gfx1201_v1.s"),
            Self::KvAppendFp8H128Keys2 => Some("kv_append_fp8_h128_keys2_gfx1201_v1.s"),
            Self::KvAppendFp8H128Keys3 => Some("kv_append_fp8_h128_keys3_gfx1201_v1.s"),
            Self::KvAppendFp8H128Keys4 => Some("kv_append_fp8_h128_keys4_gfx1201_v1.s"),
            Self::KvAppendFp8R1024 => Some("kv_append_fp8_r1024_gfx1201_v1.s"),
            Self::KvAppendFp8R512 => Some("kv_append_fp8_r512_gfx1201_v1.s"),
            Self::KvAppendFp8R256 => Some("kv_append_fp8_r256_gfx1201_v1.s"),
            Self::EmbedGatherQ4 => Some("embed_gather_q4_gfx1201_v1.s"),
            Self::EmbedGatherQ5 => Some("embed_gather_q5_gfx1201_v1.s"),
            Self::EmbedGatherQ6 => Some("embed_gather_q6_gfx1201_v1.s"),
            Self::MlxAffineQ2GemmF16 => Some("mlx_affine_q2_gemm_f16_gfx1201_v1.s"),
            Self::MlxAffineQ2GemmF16T32 => Some("mlx_affine_q2_gemm_f16_t32_gfx1201_v1.s"),
            Self::MlxAffineQ2GemmF16T16 => Some("mlx_affine_q2_gemm_f16_t16_gfx1201_v1.s"),
            Self::MlxAffineQ2GemmF16T1 => Some("mlx_affine_q2_gemm_f16_t1_gfx1201_v1.s"),
            Self::MlxAffineQ3GemmF16 => Some("mlx_affine_q3_gemm_f16_gfx1201_v1.s"),
            Self::MlxAffineQ3GemmF16T32 => Some("mlx_affine_q3_gemm_f16_t32_gfx1201_v1.s"),
            Self::MlxAffineQ3GemmF16T16 => Some("mlx_affine_q3_gemm_f16_t16_gfx1201_v1.s"),
            Self::MlxAffineQ3GemmF16T1 => Some("mlx_affine_q3_gemm_f16_t1_gfx1201_v1.s"),
            Self::MlxAffineQ4GemmF16 => Some("mlx_affine_q4_gemm_f16_gfx1201_v1.s"),
            Self::MlxAffineQ4GemmF16T32 => Some("mlx_affine_q4_gemm_f16_t32_gfx1201_v1.s"),
            Self::MlxAffineQ4GemmF16T16 => Some("mlx_affine_q4_gemm_f16_t16_gfx1201_v1.s"),
            Self::Q4kStepGemmF16 => Some("q4k_step_gemm_f16_gfx1201_v1.s"),
            Self::Q4kStepGemmF16T32 => Some("q4k_step_gemm_f16_t32_gfx1201_v1.s"),
            Self::Q4kStepGemmF16T16 => Some("q4k_step_gemm_f16_t16_gfx1201_v1.s"),
            Self::Q4kInt8Quantize => Some("q4k_int8_quantize_gfx1201_v1.s"),
            Self::Q4kInt8T32 => Some("q4k_int8_t32_gfx1201_v1.s"),
            Self::Q4kInt8C32 => Some("q4k_int8_c32_gfx1201_v1.s"),
            Self::Q4kInt8T64 => Some("q4k_int8_t64_gfx1201_v1.s"),
            Self::Q4kInt8C64 => Some("q4k_int8_c64_gfx1201_v1.s"),
            Self::Q4kInt8T128 => Some("q4k_int8_t128_gfx1201_v1.s"),
            Self::Q4kInt8C128 => Some("q4k_int8_c128_gfx1201_v1.s"),
            Self::Q4kInt8D16 => Some("q4k_int8_d16_gfx1201_v1.s"),
            Self::Q4kInt8Compact => Some("q4k_int8_compact_gfx1201_v1.s"),
            Self::MlxAffineQ4GemmF16T1 => Some("mlx_affine_q4_gemm_f16_t1_gfx1201_v1.s"),
            Self::MlxAffineQ4GemmF16T1c => Some("mlx_affine_q4_gemm_f16_t1c_gfx1201_v1.s"),
            Self::MlxAffineQ5GemmF16 => Some("mlx_affine_q5_gemm_f16_gfx1201_v1.s"),
            Self::MlxAffineQ5GemmF16T32 => Some("mlx_affine_q5_gemm_f16_t32_gfx1201_v1.s"),
            Self::MlxAffineQ5GemmF16T16 => Some("mlx_affine_q5_gemm_f16_t16_gfx1201_v1.s"),
            Self::MlxAffineQ5GemmF16T1 => Some("mlx_affine_q5_gemm_f16_t1_gfx1201_v1.s"),
            Self::MlxAffineQ6GemmF16 => Some("mlx_affine_q6_gemm_f16_gfx1201_v1.s"),
            Self::MlxAffineQ6GemmF16T32 => Some("mlx_affine_q6_gemm_f16_t32_gfx1201_v1.s"),
            Self::MlxAffineQ6GemmF16T16 => Some("mlx_affine_q6_gemm_f16_t16_gfx1201_v1.s"),
            Self::MlxAffineQ6GemmF16T1 => Some("mlx_affine_q6_gemm_f16_t1_gfx1201_v1.s"),
            Self::MlxAffineQ8GemmF16 => Some("mlx_affine_q8_gemm_f16_gfx1201_v1.s"),
            Self::MlxAffineQ8GemmF16T32 => Some("mlx_affine_q8_gemm_f16_t32_gfx1201_v1.s"),
            Self::MlxAffineQ8GemmF16T16 => Some("mlx_affine_q8_gemm_f16_t16_gfx1201_v1.s"),
            Self::MlxAffineQ8GemmF16T1 => Some("mlx_affine_q8_gemm_f16_t1_gfx1201_v1.s"),
            Self::MlxAffineQ8GemmF16T1c => Some("mlx_affine_q8_gemm_f16_t1c_gfx1201_v1.s"),
            Self::MlxAffineGather => Some("mlx_affine_gather_gfx1201_v1.s"),
        }
    }

    /// Threads in one workgroup of this program.
    ///
    /// Exhaustive, with no wildcard arm: a program added without a decision here would be
    /// dispatched with somebody else's shape and say nothing about it.
    #[must_use]
    /// **Query heads one workgroup of a prompt attention program covers** (TF-P02-095 S17): the
    /// grouped `qwen35` programs run the six query heads of one key head together, one wave a
    /// head, over one tile of sixteen queries; every other program is one head a workgroup.
    pub const fn heads_per_workgroup(self) -> usize {
        match self {
            Self::AttentionFlashWide
            | Self::AttentionFlashWideH6
            | Self::AttentionFlashWideGrid
            | Self::AttentionFlashWideGridH12
            | Self::AttentionFlashWideGridH6
            | Self::AttentionFlashWideH12
            | Self::AttentionFlashFp8
            | Self::AttentionFlashFp8H6
            | Self::AttentionFlashFp8H12
            | Self::AttentionFlashFp8Cache
            | Self::AttentionFlashFp8CacheH6
            | Self::AttentionFlashFp8CacheH12 => 6,
            // Qwen3.5's small hybrids: four query heads to a key head
            Self::AttentionFlashWideQ8
            | Self::AttentionFlashWideQ4
            | Self::AttentionFlashWideQ16 => 4,
            // Qwen4-35B-A3B: eight query heads to a key head
            Self::AttentionFlashWideQ16Kv2 | Self::AttentionFlashWideQ8Kv1 => 8,
            _ => 1,
        }
    }

    /// **Query tokens one workgroup of a prompt attention program covers** (TF-P02-095 S18): the
    /// E4M3 programs run two tiles of sixteen under one staged key tile, every other one tile.
    pub const fn query_tile(self) -> usize {
        match self {
            Self::AttentionFlashFp8
            | Self::AttentionFlashFp8H6
            | Self::AttentionFlashFp8H12
            | Self::AttentionFlashFp8Cache
            | Self::AttentionFlashFp8CacheH6
            | Self::AttentionFlashFp8CacheH12 => 32,
            // Qwen4's sparse head rows: a wave is two tokens of a key head's eight query heads
            Self::AttentionHeadRowsQ16Kv2 | Self::AttentionHeadRowsQ8Kv1 => 2,
            _ => 16,
        }
    }

    pub const fn threads(self) -> u16 {
        match self {
            Self::RmsBatched => 512,
            Self::RmsSum => 512,
            Self::Q8Quantize => 32,
            Self::AttentionFlash => 32,
            Self::AttentionFlashInt4Keys => 32,
            Self::AttentionFlashInt4KeysFp8Values => 32,
            Self::AttentionFlashFp8KeysFp8Values => 32,
            Self::AttentionFlashFp8KeysFp8ValuesH4 => 32,
            Self::AttentionFlashFp8KeysFp8ValuesH8 => 32,
            Self::AttentionFlashFp8KeysFp8ValuesH12 => 32,
            Self::AttentionFlashFp8KeysFp8ValuesH16 => 32,
            Self::AttentionDecode => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionDecodeFused => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionDecodeFusedFp8 => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionDecodeFusedFp8H4 => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionDecodeFusedFp8H8 => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionDecodeFusedFp8H12 => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionDecodeFusedFp8H16 => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionDecodeRows => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionDecodeRowsFp8 => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionDecodeRowsFp8H4 => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionDecodeRowsFp8H8 => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionDecodeRowsFp8H12 => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionDecodeRowsFp8H16 => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionWideRows => 256,
            Self::AttentionDecodeInt4Keys => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionDecodeInt4KeysFp8Values => ATTENTION_DECODE_WAVES * 32,
            Self::PrefillHalf => 256,
            Self::Q4GemmF16 => GEMM_Q4_WIDE_WORKGROUP_THREADS,
            Self::Q4GemmF16T48 => GEMM_Q4_WIDE_WORKGROUP_THREADS,
            Self::Q40GemmF16 => GEMM_Q4_WIDE_WORKGROUP_THREADS,
            Self::Q40GemmF16T48 => GEMM_Q4_WIDE_WORKGROUP_THREADS,
            Self::Q40GemmF16T128 => 256,
            Self::Q6GemmF16 => 256,
            Self::Q6GemmF16T48 => 256,
            Self::Q4GemmF16T32 => GEMM_Q4_NARROW_WORKGROUP_THREADS,
            Self::Q40GemmF16T32 => GEMM_Q4_NARROW_WORKGROUP_THREADS,
            Self::Q6GemmF16T32 => GEMM_Q6_NARROW_WORKGROUP_THREADS,
            Self::Q4GemmF16T16 => GEMM_Q4_NARROW_WORKGROUP_THREADS,
            Self::Q40GemmF16T16 => GEMM_Q4_NARROW_WORKGROUP_THREADS,
            Self::Q40GemmF16T1c => GEMM_Q4_NARROW_WORKGROUP_THREADS,
            Self::Q4LoneRow => super::qwen::LONE_ROW_WORKGROUP_THREADS,
            Self::Q4LoneRowC => super::qwen::LONE_ROW_WORKGROUP_THREADS,
            Self::Q6GemmF16T16 => GEMM_Q6_NARROW_WORKGROUP_THREADS,
            Self::RotaryBatched => 256,
            Self::RotaryHalf => 256,
            Self::RotaryInt4 => 256,
            Self::KvAppendBatched => 256,
            Self::KvAppendBatchedInt4Keys => 256,
            Self::KvAppendBatchedInt4KeysFp8Values => 256,
            Self::GatedSiluQ8 => 256,
            Self::F32Add => 256,
            Self::EmbedGather => 256,
            Self::F32Argmax => 256,
            Self::F32ArgmaxPick => 1_024,
            Self::F32SampledPick => 256,
            Self::F32SpeculativePick => 256,
            Self::ChainIds => super::schedule::CHAIN_ROWS as u16,
            Self::F32MaskWords => 32,
            Self::Q4GemvWave32 => 256,
            Self::Q6Gemv => 256,
            Self::SiluHalf => 256,
            Self::HeadNormRotary => 32,
            Self::HeadNormRotaryRows => 32,
            Self::RotaryPairsTable => 32,
            Self::RowMean => 256,
            Self::KvAppendBatched512 => 256,
            Self::KvAppendBatched512Indexed => 256,
            Self::KvAppendBatched256Indexed => 256,
            Self::KvAppendBatched256 => 256,
            Self::AttentionFlashH64x32Bidirectional => 32,
            Self::AttentionFlashDflash => 32,
            Self::DflashConv => 256,
            Self::AttentionFlashDspine => 32,
            Self::AttentionFlashDspineSeats => 32,
            Self::AttentionFlashDspineSeatsH16 => 32,
            Self::AttentionFlashGemma4DflashSlidingSeats
            | Self::AttentionFlashGemma4DflashFullSeats
            | Self::AttentionFlashGemma4DflashRankSlidingSeats
            | Self::AttentionFlashGemma4Dflash12bSlidingSeats
            | Self::AttentionFlashGemma4Dflash12bFullSeats
            | Self::AttentionFlashGemma4Dflash12bRankSlidingSeats
            | Self::AttentionFlashGemma4Dflash12bRankFullSeats
            | Self::AttentionFlashMuseDflashSeats
            | Self::AttentionFlashMuseDflashRankSeats
            | Self::AttentionFlashGemma4DflashRankFullSeats => 32,
            Self::AttentionFlashDspineSeatsH8 => 32,
            Self::AttentionFlashQwen4DflashSlidingSeats => 32,
            Self::AttentionFlashQwen4DflashRankSlidingSeats => 32,
            Self::DspineRowScale => 256,
            Self::DspineMessage => 256,
            Self::DspineFinish => 256,
            Self::DspineRankSum => 256,
            Self::DspineResolve => 32,
            Self::F32Top16 => 256,
            Self::CopyFlat => COPY_THREADS as u16,
            Self::PrefetchLines => 64,
            Self::Q4GemvC2 => 256,
            Self::AttentionFlashGemmaSliding => 32,
            Self::AttentionFlashGemmaFull => 64,
            Self::GeluTanhHalf => 256,
            Self::Stamp => 32,
            Self::PrefillHalfMx => 256,
            Self::SiluHalfMx => 256,
            Self::RmsRow => 256,
            Self::RmsRowSigmoid => 256,
            Self::RmsRows => 256,
            Self::RmsRowsSigmoid => 256,
            Self::RmsRowWide => 256,
            Self::L2Row => 256,
            Self::Elementwise => 256,
            Self::StreamPleConv => 256,
            Self::StreamPleGate => 256,
            Self::StreamOps => 256,
            Self::StreamNorm => 256,
            Self::RotaryPartial => 256,
            Self::RotaryImrope => 256,
            Self::ConvCausal => 128,
            // One wave for eight values of one head.
            Self::NanoDelta => 32,
            Self::NanoProduct => 32,
            Self::NanoGridProduct => 32,
            Self::NanoBookProduct => 32,
            // Four waves of eight matrix rows.
            Self::NanoProductTiles => 128,
            Self::NanoExpertTiles => 32,
            Self::NanoWideTiles => 32,
            Self::NanoInt8Quantize => 32,
            Self::NanoInt8Q8
            | Self::NanoInt8Q8Up
            | Self::NanoInt8Mxfp4
            | Self::NanoInt8Mxfp4Turned
            | Self::NanoInt8Mxfp4Up
            | Self::NanoInt8Q6kUp
            | Self::NanoInt8Q5kUp
            | Self::NanoInt8Q4kUp
            | Self::NanoInt8Iq4xsUp
            | Self::NanoInt8Iq2xsUp
            | Self::NanoInt8Iq2xxsUp => NANO_STAGED_THREADS,
            Self::NanoInt8Q6k => 32,
            Self::NanoInt8Iq3s => 32,
            Self::NanoInt8Iq3xxs => 32,
            Self::NanoInt8Q5k => 32,
            Self::NanoInt8Q4k => 32,
            Self::NanoInt8Iq4xs => 32,
            Self::NanoInt8Iq2s => 32,
            Self::NanoInt8Iq2xs => 32,
            Self::NanoInt8Iq2xxs => 32,
            Self::NanoInt8Iq1s => 32,
            Self::NanoInt16Quantize => 32,
            Self::NanoInt16Q8 => 32,
            Self::NanoInt16Q8Up => 32,
            Self::NanoInt16Mxfp4 => 32,
            Self::NanoInt16Mxfp4Up => 32,
            Self::NanoInt16Mxfp4Live => 32,
            Self::NanoInt16Mxfp4Picked => 32,
            Self::NanoInt16Q6k => 32,
            Self::NanoInt16Q6kUp => 32,
            Self::NanoInt16Iq3s => 32,
            Self::NanoInt16Iq3xxs => 32,
            Self::NanoInt16Q5k => 32,
            Self::NanoInt16Q5kUp => 32,
            Self::NanoInt16Q4k => 32,
            Self::NanoInt16Q4kUp => 32,
            Self::NanoInt16Iq4xs => 32,
            Self::NanoInt16Iq4xsUp => 32,
            Self::NanoInt16Iq2s => 32,
            Self::NanoInt16Iq2xs => 32,
            Self::NanoInt16Iq2xsUp => 32,
            Self::NanoInt16Iq2xxs => 32,
            Self::NanoInt16Iq2xxsUp => 32,
            Self::NanoInt16Iq1s => 32,
            Self::NanoRowsVisit => NANO_ROWS_VISIT_THREADS,
            Self::NanoRowsCombine => 32,
            Self::NanoRowsJoin => 32,
            Self::NanoRowsMix => 32,
            Self::NanoRowsFold => 32,
            Self::NanoPickPeaks => 32,
            Self::NanoPickGreedy => 32,
            Self::NanoSamplePeak => 32,
            Self::NanoSampleMass => 128,
            Self::NanoSampleDraw => 256,
            Self::NanoSampleSend => 32,
            Self::NanoStepRoute => 32,
            Self::NanoStepRates => 32,
            Self::NanoStepStore => 32,
            Self::NanoLoneVisit => NANO_LONE_VISIT_THREADS,
            Self::NanoLoneCombine => NANO_LONE_COMBINE_THREADS,
            Self::NanoStepVisit => 32,
            Self::NanoStepCombine => 32,
            Self::NanoStepMix => 32,
            Self::NanoStepDelta => 32,
            Self::NanoStepNorm => 32,
            Self::NanoStepOrder => NANO_STEP_ORDER_THREADS,
            Self::NanoStepGather => 32,
            Self::NanoStepEmbedQ8 => NANO_STEP_EMBED_THREADS,
            Self::NanoStepEmbedQ4k => NANO_STEP_EMBED_THREADS,
            Self::NanoStepEmbedQ5k => NANO_STEP_EMBED_THREADS,
            Self::NanoStepEmbedQ6k => NANO_STEP_EMBED_THREADS,
            Self::NanoStepEmbedBf16 => NANO_STEP_EMBED_THREADS,
            Self::NanoSparseNorm => 32,
            Self::NanoSparseTurn => 32,
            Self::NanoSparseScores => 32,
            Self::NanoBf16Product => 32,
            Self::NanoBf16Grouped | Self::NanoBf16GroupedUp => NANO_BF16_THREADS,
            Self::NanoBf16Expert | Self::NanoBf16ExpertUp => NANO_BF16_EXPERT_THREADS,
            Self::NanoSparseSeek => 32,
            Self::NanoSparseMatch => 32,
            Self::NanoSparseWeigh => NANO_SPARSE_WEIGH_THREADS,
            Self::NanoSparseGather => 32,
            Self::NanoSparseSelect => NANO_SPARSE_SELECT_THREADS,
            Self::NanoSparseDots => 32,
            Self::NanoSparseShares => 32,
            Self::NanoSparseSums => 32,
            Self::NanoSparseJoin => 32,
            Self::NanoHeadJoin => 32,
            Self::NanoHeadKept => 32,
            Self::NanoUnsureMix => 32,
            Self::NanoUnsureDelta => 32,
            Self::NanoCoarseCodes => 32,
            Self::NanoCoarseRanks => 32,
            Self::NanoCoarseList => 32,
            Self::NanoCoarseRows => 32,
            Self::NanoCoarsePick => 32,
            Self::DeltaRule => 128,
            Self::DeltaRuleSigmoid => 128,
            Self::DeltaRuleF16 => 128,
            Self::DeltaChunked => 128,
            Self::DeltaWmma => 128,
            Self::DeltaSplit => 256,
            Self::AttentionWide => 256,
            Self::AttentionWideIndexed => 256,
            Self::AttentionWideIndexedKv1 => 256,
            Self::AttentionWideInt4KeysFp8Values => 256,
            Self::AttentionWideTiled => 256,
            // kernel-forge's attention_flash_wide grouped geometry: the six heads of a key head
            Self::AttentionFlashWide => 192,
            Self::AttentionFlashWideInt4KeysFp8Values => 32,
            Self::Q8GemmF16 => GEMM_Q8_WIDE_WORKGROUP_THREADS,
            Self::Q4GemmF16T1 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::Q4GemmF16T1c => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::Q6GemmF16T1 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::Q6GemmF16T1c => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::Q8GemmF16T1 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::Q8GemmF16T1Ahead => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::Q8GemmF16T16 => 256,
            Self::Q8GemmF16T32 => 256,
            Self::HalfFlat => 256,
            Self::SiluHalfFlat => 256,
            Self::SiluHalfFlatMx => 256,
            Self::HalfFlatMx => 256,
            Self::HeadNormRotaryFp8 => 64,
            Self::SigmoidGateHalfMx => 256,
            Self::Q8GemvF16 => 512,
            Self::Q4GemvF16 => 512,
            Self::Q4GemvF16C2 => 512,
            Self::NucleusSampling => SAMPLING_THREADS,
            Self::Nvfp4GemmF16 => 256,
            Self::Nvfp4GemmF16T1 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::Nvfp4GemmF16T16 => 256,
            Self::Nvfp4GemmF16T32 => 256,
            // four waves of two row tiles each (TF-P02-095 S11)
            Self::Mxfp4GemmF16 => 128,
            Self::Mxfp4GemmF16T48 => 128,
            Self::Mxfp4GemmF16T1 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::Mxfp4GemmF16T16 => (GEMM_MXFP4_MICRO_ROWS_PER_GROUP / 16 * 32) as u16,
            Self::Mxfp4GemmF16T16Glu => 128,
            Self::Mxfp4GemmF16T64Glu => 128,
            Self::Bf16Rerank => 128,
            Self::Q6Rerank => 128,
            Self::Mxfp4GemmF16T32 => (GEMM_MXFP4_STREAMED_ROWS_PER_GROUP / 16 * 32) as u16,
            Self::Mxfp4GemmF16T256 => 128,
            // two waves of sixteen rows by sixty-four tokens (TF-P02-131)
            Self::Mxfp4GemmF16T64 => (GEMM_MXFP4_STREAMED_ROWS_PER_GROUP / 16 * 32) as u16,
            Self::Mxfp4GemmF16T256Glu => 128,
            Self::MxQuantizeHalf => 256,
            Self::Fp8QuantizeHalf => 256,
            Self::SiluHalfFlatFp8 => 256,
            Self::Bf16GemmF16 => 256,
            Self::Bf16GemmF16T1 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::Bf16GemmF16T16 => 256,
            Self::Bf16GemmF16T32 => 256,
            Self::F16GemmF16 | Self::F16GemmF16T32 | Self::F16GemmF16T16 | Self::F16GemmF16T128 => {
                256
            }
            Self::EmbedGatherBf16 => 256,
            Self::Mxfp4Fp8CostProbe => 256,
            Self::EmbedGatherQ8 => 256,
            Self::Q5GemmF16 => 256,
            Self::Q5GemmF16T48 => 256,
            Self::Q5GemmF16T32 => 256,
            Self::Q5GemmF16T16 => 256,
            Self::Q5GemmF16T1 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::AttentionFlashH128 => 32,
            Self::AttentionFlashH128x32 => 32,
            Self::AttentionFlashMha128 => 32,
            Self::KvAppendBatched2048 => 256,
            Self::AttentionDecodeMha128 => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionDecodeRowsMha128 => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionFlashMha128H4
            | Self::AttentionFlashMha128H8
            | Self::AttentionFlashH128x32H16
            | Self::AttentionFlashH128x32H8 => 32,
            Self::AttentionDecodeMha128H4 | Self::AttentionDecodeMha128H8 => {
                ATTENTION_DECODE_WAVES * 32
            }
            Self::AttentionDecodeRowsMha128H4 | Self::AttentionDecodeRowsMha128H8 => {
                ATTENTION_DECODE_WAVES * 32
            }
            Self::CopyColumns => COPY_THREADS as u16,
            Self::ExchangeFlags => 32,
            Self::SyncProbe => 32,
            Self::VoxOps => 256,
            Self::AttentionFlashVoxSeats | Self::AttentionFlashVoxBidirectionalSeats => 32,
            Self::Phases => 512,
            Self::PhaseQ8GemmF16T1 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::PhaseMoeRoutePartialsE256 => MOE_ROUTE_PARTIALS_THREADS,
            Self::PhaseMoeRouteE256Shared => MOE_ROUTE_THREADS,
            Self::PhaseQ4GemmF16ExpertsGluT1 => GEMM_Q4_NARROW_WORKGROUP_THREADS,
            Self::PhaseQ4GemmF16ExpertsT1 => GEMM_Q4_NARROW_WORKGROUP_THREADS,
            Self::PhaseExchangeFlags => 32,
            Self::PhaseStreamNorm => 256,
            Self::PhaseBf16GemmF16T1 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::PhaseConvCausal => 128,
            Self::PhasePrefetchLines => 64,
            Self::PhaseElementwise => 256,
            Self::MoeRoute => MOE_ROUTE_THREADS,
            Self::MoeRouteE256Shared => MOE_ROUTE_THREADS,
            Self::MoeRoutePartialsE256 => MOE_ROUTE_PARTIALS_THREADS,
            Self::MoeRoutePartialsE256Rows => MOE_ROUTE_PARTIALS_ROWS_THREADS,
            Self::MoeGroup => MOE_GROUP_THREADS,
            Self::MoeGroupE256 => MOE_GROUP_E256_THREADS,
            Self::QsaIndexSelect => QSA_INDEX_SELECT_THREADS,
            Self::QsaIndexScores => QSA_INDEX_SCORES_THREADS,
            Self::QsaIndexPrep => QSA_INDEX_PREP_THREADS,
            Self::MoeGatherHalf => MOE_GATHER_THREADS,
            Self::Q4GemmF16Experts => GEMM_Q4_NARROW_WORKGROUP_THREADS,
            Self::Q4GemmF16ExpertsT1 => GEMM_Q4_NARROW_WORKGROUP_THREADS,
            Self::Q4GemmF16ExpertsGlu => GEMM_Q4_NARROW_WORKGROUP_THREADS,
            Self::Q4GemmF16ExpertsGluT1 => GEMM_Q4_NARROW_WORKGROUP_THREADS,
            Self::Q6GemmF16Experts => GEMM_Q6_NARROW_WORKGROUP_THREADS,
            Self::MoeCombine => MOE_COMBINE_THREADS,
            Self::AttentionFlashWideH12 => 192,
            Self::AttentionFlashWideQ8 => 128,
            Self::AttentionFlashWideQ4 => 128,
            Self::AttentionFlashWideQ16 => 128,
            Self::AttentionFlashWideQ16Kv2 => 256,
            Self::AttentionHeadRowsQ16Kv2 => 32,
            Self::AttentionFlashWideQ8Kv1 => 256,
            Self::AttentionHeadRowsQ8Kv1 => 32,
            Self::AttentionFlashWideH6 => 192,
            Self::AttentionWideGrid => 256,
            Self::AttentionFlashWideGrid => 192,
            Self::AttentionFlashWideGridH12 => 192,
            Self::AttentionFlashWideGridH6 => 192,
            Self::AttentionGridMerge => 32,
            Self::CopyList => COPY_THREADS as u16,
            Self::AttentionFlashH4 => 32,
            Self::AttentionFlashH8 => 32,
            Self::AttentionFlashH12 => 32,
            Self::AttentionFlashH16 => 32,
            Self::AttentionDecodeFusedH4 => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionDecodeFusedH8 => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionDecodeFusedH12 => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionDecodeFusedH16 => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionDecodeRowsH4 => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionDecodeRowsH8 => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionDecodeRowsH12 => ATTENTION_DECODE_WAVES * 32,
            Self::AttentionDecodeRowsH16 => ATTENTION_DECODE_WAVES * 32,
            Self::KvAppendBatched128 => 128,
            Self::KvAppendBatched384 => 128,
            Self::RotaryBatchedHeads => 256,
            // kernel-forge's attention_flash_fp8::WAVES: six heads over two tiles of queries
            Self::AttentionFlashFp8 => 384,
            Self::AttentionFlashFp8H12 => 384,
            Self::AttentionFlashFp8H6 => 384,
            Self::AttentionFlashFp8Cache => 384,
            Self::AttentionFlashFp8CacheH12 => 384,
            Self::AttentionFlashFp8CacheH6 => 384,
            Self::MxActivationFp8Maximum => 256,
            Self::MxActivationFp8 => 256,
            Self::RmsFp8 => 256,
            Self::HalfFp8 => 256,
            Self::Mxfp4W4a8T256 => 256,
            Self::Q40W4a8T256 | Self::MlxAffineQ4W4a8T256 => 256,
            Self::Mxfp4W4a8R32T16 => 64,
            Self::Mxfp4W4a8R64T16 => 128,
            Self::Mxfp4W4a8R64T64 => 128,
            Self::Fp8ChannelActivation => 256,
            Self::Fp8ChannelMaximum => 256,
            Self::Fp8ChannelT256 => 256,
            Self::Fp8ChannelR32T16 => 64,
            Self::Fp8ChannelR64T16 => 128,
            Self::Fp8ChannelR64T64 => 128,
            Self::Nvfp4GemmF16T256 => 128,
            Self::AttentionFp8Fold => 256,
            Self::AttentionFp8 => 32,
            Self::AttentionFp8Shared3 => 96,
            Self::AttentionFp8Shared4 => 128,
            Self::AttentionFp8Shared5 => 160,
            Self::AttentionFp8Shared6 => 192,
            Self::KvAppendFp8H128 => 32,
            Self::KvAppendFp8H128Keys1 => 32,
            Self::KvAppendFp8H128Keys2 => 32,
            Self::KvAppendFp8H128Keys3 => 32,
            Self::KvAppendFp8H128Keys4 => 32,
            Self::KvAppendFp8R1024 => 32,
            Self::KvAppendFp8R512 => 32,
            Self::KvAppendFp8R256 => 32,
            Self::EmbedGatherQ4 => 256,
            Self::EmbedGatherQ5 => 256,
            Self::EmbedGatherQ6 => 256,
            Self::MlxAffineQ2GemmF16 => GEMM_TILED_WORKGROUP_THREADS,
            Self::MlxAffineQ2GemmF16T32 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::MlxAffineQ2GemmF16T16 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::MlxAffineQ2GemmF16T1 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::MlxAffineQ3GemmF16 => GEMM_TILED_WORKGROUP_THREADS,
            Self::MlxAffineQ3GemmF16T32 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::MlxAffineQ3GemmF16T16 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::MlxAffineQ3GemmF16T1 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::MlxAffineQ4GemmF16 => GEMM_TILED_WORKGROUP_THREADS,
            Self::MlxAffineQ4GemmF16T32 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::MlxAffineQ4GemmF16T16 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::Q4kStepGemmF16 => 4 * GEMM_SINGLE_WORKGROUP_THREADS,
            Self::Q4kStepGemmF16T32 => 4 * GEMM_SINGLE_WORKGROUP_THREADS,
            Self::Q4kStepGemmF16T16 => 2 * GEMM_SINGLE_WORKGROUP_THREADS,
            Self::Q4kInt8Quantize => 4 * GEMM_SINGLE_WORKGROUP_THREADS,
            Self::Q4kInt8T32 => 4 * GEMM_SINGLE_WORKGROUP_THREADS,
            Self::Q4kInt8C32 => 4 * GEMM_SINGLE_WORKGROUP_THREADS,
            Self::Q4kInt8T64 => 4 * GEMM_SINGLE_WORKGROUP_THREADS,
            Self::Q4kInt8C64 => 4 * GEMM_SINGLE_WORKGROUP_THREADS,
            Self::Q4kInt8T128 => 4 * GEMM_SINGLE_WORKGROUP_THREADS,
            Self::Q4kInt8C128 => 4 * GEMM_SINGLE_WORKGROUP_THREADS,
            Self::Q4kInt8D16 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::Q4kInt8Compact => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::MlxAffineQ4GemmF16T1 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::MlxAffineQ4GemmF16T1c => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::MlxAffineQ5GemmF16 => GEMM_TILED_WORKGROUP_THREADS,
            Self::MlxAffineQ5GemmF16T32 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::MlxAffineQ5GemmF16T16 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::MlxAffineQ5GemmF16T1 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::MlxAffineQ6GemmF16 => GEMM_TILED_WORKGROUP_THREADS,
            Self::MlxAffineQ6GemmF16T32 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::MlxAffineQ6GemmF16T16 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::MlxAffineQ6GemmF16T1 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::MlxAffineQ8GemmF16 => GEMM_TILED_WORKGROUP_THREADS,
            Self::MlxAffineQ8GemmF16T32 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::MlxAffineQ8GemmF16T16 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::MlxAffineQ8GemmF16T1 => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::MlxAffineQ8GemmF16T1c => GEMM_SINGLE_WORKGROUP_THREADS,
            Self::MlxAffineGather => AFFINE_GATHER_THREADS,
        }
    }

    /// Bytes of workgroup-local memory this program declares. Exhaustive for the same reason.
    #[must_use]
    pub const fn group_segment(self) -> u32 {
        match self {
            Self::RmsBatched => 64,
            Self::RmsSum => 2_048,
            Self::Q8Quantize => 0,
            Self::AttentionFlash => 0,
            Self::AttentionFlashInt4Keys => 0,
            Self::AttentionFlashInt4KeysFp8Values => 0,
            Self::AttentionFlashFp8KeysFp8Values => 0,
            Self::AttentionFlashFp8KeysFp8ValuesH4 => 0,
            Self::AttentionFlashFp8KeysFp8ValuesH8 => 0,
            Self::AttentionFlashFp8KeysFp8ValuesH12 => 0,
            Self::AttentionFlashFp8KeysFp8ValuesH16 => 0,
            Self::AttentionFlashWideInt4KeysFp8Values => 0,
            Self::AttentionDecode => ATTENTION_DECODE_GROUP_SEGMENT,
            Self::AttentionDecodeFused => ATTENTION_DECODE_GROUP_SEGMENT,
            Self::AttentionDecodeFusedFp8 => ATTENTION_DECODE_GROUP_SEGMENT,
            Self::AttentionDecodeFusedFp8H4 => ATTENTION_DECODE_GROUP_SEGMENT,
            Self::AttentionDecodeFusedFp8H8 => ATTENTION_DECODE_GROUP_SEGMENT,
            Self::AttentionDecodeFusedFp8H12 => ATTENTION_DECODE_GROUP_SEGMENT,
            Self::AttentionDecodeFusedFp8H16 => ATTENTION_DECODE_GROUP_SEGMENT,
            Self::AttentionDecodeRows => ATTENTION_DECODE_ROWS_SEGMENT,
            Self::AttentionDecodeRowsFp8 => ATTENTION_DECODE_ROWS_SEGMENT,
            Self::AttentionDecodeRowsFp8H4 => ATTENTION_DECODE_ROWS_SEGMENT,
            Self::AttentionDecodeRowsFp8H8 => ATTENTION_DECODE_ROWS_SEGMENT,
            Self::AttentionDecodeRowsFp8H12 => ATTENTION_DECODE_ROWS_SEGMENT,
            Self::AttentionDecodeRowsFp8H16 => ATTENTION_DECODE_ROWS_SEGMENT,
            Self::AttentionWideRows => super::schedule::ATTENTION_WIDE_ROWS_SEGMENT,
            Self::AttentionDecodeInt4Keys => ATTENTION_DECODE_GROUP_SEGMENT,
            Self::AttentionDecodeInt4KeysFp8Values => ATTENTION_DECODE_GROUP_SEGMENT,
            Self::PrefillHalf => 0,
            Self::Q4GemmF16 => 0,
            Self::Q4GemmF16T48 => 0,
            Self::Q40GemmF16 => 0,
            Self::Q40GemmF16T48 => 0,
            Self::Q40GemmF16T128 => crate::kernels::qwen::GEMM_Q40_WIDE_GROUP_SEGMENT,
            Self::Q6GemmF16 => 0,
            Self::Q6GemmF16T48 => 0,
            Self::Q4GemmF16T32 => 0,
            Self::Q40GemmF16T32 => 0,
            Self::Q6GemmF16T32 => 0,
            Self::Q4GemmF16T16 => 0,
            Self::Q40GemmF16T16 => 0,
            Self::Q40GemmF16T1c => 0,
            Self::Q4LoneRow => super::qwen::LONE_ROW_GROUP_SEGMENT,
            Self::Q4LoneRowC => super::qwen::LONE_ROW_GROUP_SEGMENT,
            Self::Q6GemmF16T16 => 0,
            Self::RotaryBatched => 0,
            Self::RotaryHalf => 0,
            Self::RotaryInt4 => 0,
            Self::KvAppendBatched => 0,
            Self::KvAppendBatchedInt4Keys => 0,
            Self::KvAppendBatchedInt4KeysFp8Values => 0,
            Self::GatedSiluQ8 => 0,
            Self::F32Add => 0,
            Self::EmbedGather => 0,
            Self::F32Argmax => 64,
            // the thirty-two waves' pairs, then their thirty-two counts, then the last-arrival flag
            Self::F32ArgmaxPick => 388,
            // the scan's 256 partials, the draw's words and the eight waves' peaks
            Self::F32SampledPick => 2152,
            // the scans' 256 three-word partials, the buckets, the draws' words, the peaks and
            // the proposal's ids, weights and corrections
            Self::F32SpeculativePick => 9712,
            Self::ChainIds => 0,
            Self::F32MaskWords => 0,
            Self::Q4GemvWave32 => 0,
            Self::Q6Gemv => 0,
            Self::SiluHalf => 0,
            Self::HeadNormRotary => 0,
            Self::HeadNormRotaryRows => 0,
            Self::RotaryPairsTable => 0,
            Self::RowMean => 0,
            Self::KvAppendBatched512 => 0,
            Self::KvAppendBatched512Indexed => 0,
            Self::KvAppendBatched256Indexed => 0,
            Self::KvAppendBatched256 => 0,
            Self::AttentionFlashH64x32Bidirectional => 0,
            Self::AttentionFlashDflash => 0,
            Self::DflashConv => 0,
            Self::AttentionFlashDspine => 0,
            Self::AttentionFlashDspineSeats => 0,
            Self::AttentionFlashDspineSeatsH16 => 0,
            Self::AttentionFlashGemma4DflashSlidingSeats
            | Self::AttentionFlashGemma4DflashFullSeats
            | Self::AttentionFlashGemma4DflashRankSlidingSeats
            | Self::AttentionFlashGemma4Dflash12bSlidingSeats
            | Self::AttentionFlashGemma4Dflash12bFullSeats
            | Self::AttentionFlashGemma4Dflash12bRankSlidingSeats
            | Self::AttentionFlashGemma4Dflash12bRankFullSeats
            | Self::AttentionFlashMuseDflashSeats
            | Self::AttentionFlashMuseDflashRankSeats
            | Self::AttentionFlashGemma4DflashRankFullSeats => 0,
            Self::AttentionFlashDspineSeatsH8 => 0,
            Self::AttentionFlashQwen4DflashSlidingSeats => 0,
            Self::AttentionFlashQwen4DflashRankSlidingSeats => 0,
            // the workgroup's 256 partial sums
            Self::DspineRowScale => 1024,
            Self::DspineMessage => 0,
            Self::DspineFinish => 0,
            Self::DspineRankSum => 0,
            Self::DspineResolve => 0,
            Self::F32Top16 => 64,
            Self::CopyFlat => 0,
            Self::PrefetchLines => 0,
            Self::Q4GemvC2 => 0,
            Self::AttentionFlashGemmaSliding => 0,
            Self::AttentionFlashGemmaFull => 2048,
            Self::GeluTanhHalf => 0,
            Self::Stamp => 0,
            Self::PrefillHalfMx => 0,
            Self::SiluHalfMx => 0,
            Self::RmsRow => 64,
            Self::RmsRowSigmoid => 64,
            // the eight waves' sums
            Self::RmsRows => 32,
            Self::RmsRowsSigmoid => 32,
            Self::RmsRowWide => 64,
            Self::L2Row => 64,
            Self::Elementwise => 0,
            Self::StreamPleConv => 0,
            Self::StreamPleGate => super::stream::STREAM_NORM_SEGMENT,
            Self::StreamOps => 0,
            Self::StreamNorm => super::stream::STREAM_NORM_SEGMENT,
            Self::RotaryPartial => 0,
            Self::RotaryImrope => 0,
            Self::ConvCausal => 32,
            Self::NanoDelta => 0,
            Self::NanoProduct => 0,
            Self::NanoGridProduct => NANO_GRID_TABLE_BYTES,
            Self::NanoBookProduct => NANO_GRID_TABLE_BYTES,
            Self::NanoProductTiles => 0,
            Self::NanoExpertTiles => 0,
            Self::NanoWideTiles => 0,
            Self::NanoInt8Quantize => 0,
            Self::NanoInt8Q8
            | Self::NanoInt8Q8Up
            | Self::NanoInt8Mxfp4
            | Self::NanoInt8Mxfp4Turned
            | Self::NanoInt8Mxfp4Up => NANO_STAGED_SEGMENT,
            Self::NanoInt8Q6kUp
            | Self::NanoInt8Q5kUp
            | Self::NanoInt8Q4kUp
            | Self::NanoInt8Iq4xsUp => NANO_LARGEST_SEGMENT,
            Self::NanoInt8Iq2xsUp | Self::NanoInt8Iq2xxsUp => {
                NANO_INT8_TABLE_BYTES + NANO_LARGEST_SEGMENT
            }
            Self::NanoInt8Q6k => 0,
            Self::NanoInt8Iq3s => NANO_INT8_TABLE_BYTES,
            Self::NanoInt8Iq3xxs => NANO_INT8_TABLE_BYTES,
            Self::NanoInt8Q5k => 0,
            Self::NanoInt8Q4k => 0,
            Self::NanoInt8Iq4xs => 0,
            Self::NanoInt8Iq2s => NANO_INT8_TABLE_BYTES,
            Self::NanoInt8Iq2xs => NANO_INT8_TABLE_BYTES,
            Self::NanoInt8Iq2xxs => NANO_INT8_TABLE_BYTES,
            Self::NanoInt8Iq1s => NANO_INT8_TABLE_BYTES,
            Self::NanoInt16Quantize => 0,
            Self::NanoInt16Q8 => 0,
            Self::NanoInt16Q8Up => 0,
            Self::NanoInt16Mxfp4 => 0,
            Self::NanoInt16Mxfp4Up => 0,
            Self::NanoInt16Mxfp4Live => NANO_LIVE_SEGMENT,
            Self::NanoInt16Mxfp4Picked => NANO_PICKED_SEGMENT,
            Self::NanoInt16Q6k => 0,
            Self::NanoInt16Q6kUp => 0,
            Self::NanoInt16Iq3s => NANO_INT8_TABLE_BYTES,
            Self::NanoInt16Iq3xxs => NANO_INT8_TABLE_BYTES,
            Self::NanoInt16Q5k => 0,
            Self::NanoInt16Q5kUp => 0,
            Self::NanoInt16Q4k => 0,
            Self::NanoInt16Q4kUp => 0,
            Self::NanoInt16Iq4xs => 0,
            Self::NanoInt16Iq4xsUp => 0,
            Self::NanoInt16Iq2s => NANO_INT8_TABLE_BYTES,
            Self::NanoInt16Iq2xs => NANO_INT8_TABLE_BYTES,
            Self::NanoInt16Iq2xsUp => NANO_INT8_TABLE_BYTES,
            Self::NanoInt16Iq2xxs => NANO_INT8_TABLE_BYTES,
            Self::NanoInt16Iq2xxsUp => NANO_INT8_TABLE_BYTES,
            Self::NanoInt16Iq1s => NANO_INT8_TABLE_BYTES,
            Self::NanoRowsVisit => NANO_ROWS_VISIT_SEGMENT,
            Self::NanoRowsCombine => 0,
            Self::NanoRowsJoin => 0,
            Self::NanoRowsMix => 0,
            Self::NanoRowsFold => 0,
            Self::NanoPickPeaks => 0,
            Self::NanoPickGreedy => 0,
            Self::NanoSamplePeak => 0,
            Self::NanoSampleMass => 1024,
            Self::NanoSampleDraw => 2152,
            Self::NanoSampleSend => 0,
            Self::NanoStepRoute => 0,
            Self::NanoStepRates => 0,
            Self::NanoStepStore => 0,
            Self::NanoLoneVisit => NANO_LONE_VISIT_SEGMENT,
            Self::NanoLoneCombine => NANO_LONE_COMBINE_SEGMENT,
            Self::NanoStepVisit => NANO_STEP_VISIT_SEGMENT,
            Self::NanoStepCombine => NANO_STEP_COMBINE_SEGMENT,
            Self::NanoStepMix => 0,
            Self::NanoStepDelta => 0,
            Self::NanoStepNorm => 0,
            Self::NanoStepOrder => 0,
            Self::NanoStepGather => NANO_STEP_GATHER_SEGMENT,
            Self::NanoStepEmbedQ8 => 0,
            Self::NanoStepEmbedQ4k => 0,
            Self::NanoStepEmbedQ5k => 0,
            Self::NanoStepEmbedQ6k => 0,
            Self::NanoStepEmbedBf16 => 0,
            Self::NanoSparseNorm => 0,
            Self::NanoSparseTurn => 0,
            Self::NanoSparseScores => 0,
            Self::NanoBf16Product => 0,
            Self::NanoBf16Grouped | Self::NanoBf16GroupedUp => NANO_BF16_SEGMENT,
            Self::NanoBf16Expert | Self::NanoBf16ExpertUp => NANO_BF16_EXPERT_SEGMENT,
            Self::NanoSparseSeek => 0,
            Self::NanoSparseMatch => 0,
            Self::NanoSparseWeigh => NANO_SPARSE_WEIGH_GROUP_SEGMENT,
            Self::NanoSparseGather => 0,
            Self::NanoSparseSelect => NANO_SPARSE_SELECT_GROUP_SEGMENT,
            Self::NanoSparseDots => 0,
            Self::NanoSparseShares => 0,
            Self::NanoSparseSums => 0,
            Self::NanoSparseJoin => 0,
            Self::NanoHeadJoin => 0,
            Self::NanoHeadKept => 0,
            Self::NanoUnsureMix => 0,
            Self::NanoUnsureDelta => 0,
            Self::NanoCoarseCodes => 0,
            Self::NanoCoarseRanks => 0,
            Self::NanoCoarseList => 0,
            Self::NanoCoarseRows => 0,
            Self::NanoCoarsePick => 0,
            Self::DeltaRule => DELTA_RULE_SEGMENT,
            Self::DeltaRuleSigmoid => DELTA_RULE_SEGMENT,
            Self::DeltaRuleF16 => DELTA_RULE_SEGMENT,
            Self::DeltaChunked => 18_688,
            // kernel-forge's delta_wmma::GROUP_SEGMENT
            Self::DeltaWmma => 50_432,
            // kernel-forge's delta_split::GROUP_SEGMENT
            Self::DeltaSplit => 65_280,
            Self::AttentionWide => 8_320,
            Self::AttentionWideIndexed => 8_320,
            Self::AttentionWideIndexedKv1 => 8_320,
            Self::AttentionWideInt4KeysFp8Values => 8_320,
            Self::AttentionWideTiled => 8_320,
            // two buffers of a key tile's sixteen key and sixteen value operands
            Self::AttentionFlashWide => 32_768,
            Self::Q8GemmF16 => 0,
            Self::Q4GemmF16T1 => 0,
            Self::Q4GemmF16T1c => 0,
            Self::Q6GemmF16T1 => 0,
            Self::Q6GemmF16T1c => 0,
            Self::Q8GemmF16T1 => 0,
            Self::Q8GemmF16T1Ahead => 0,
            Self::Q8GemmF16T16 => 0,
            Self::Q8GemmF16T32 => 0,
            Self::HalfFlat => 0,
            Self::SiluHalfFlat => 0,
            Self::SiluHalfFlatMx => 0,
            Self::HalfFlatMx => 0,
            Self::HeadNormRotaryFp8 => 32,
            Self::SigmoidGateHalfMx => 0,
            Self::Q8GemvF16 => GEMV_GROUP_SEGMENT_BYTES,
            Self::Q4GemvF16 => GEMV_GROUP_SEGMENT_BYTES,
            Self::Q4GemvF16C2 => 0,
            Self::NucleusSampling => 0,
            Self::Nvfp4GemmF16 => 0,
            Self::Nvfp4GemmF16T1 => 0,
            Self::Nvfp4GemmF16T16 => 0,
            Self::Nvfp4GemmF16T32 => 0,
            Self::Mxfp4GemmF16 => 0,
            Self::Mxfp4GemmF16T48 => 0,
            // levels one and two of a cut sum (ADR-0049 slice S24-3)
            Self::Mxfp4GemmF16T1 => super::qwen::GEMM_MXFP4_T1_CUT_SEGMENT,
            Self::Mxfp4GemmF16T16 => super::qwen::GEMM_MXFP4_T16_CUT_SEGMENT,
            Self::Mxfp4GemmF16T16Glu => 4_096,
            // the four waves' accumulators of each token tile (TF-P02-131)
            Self::Mxfp4GemmF16T64Glu => 16384,
            Self::Bf16Rerank => 0,
            Self::Q6Rerank => 0,
            Self::Mxfp4GemmF16T32 => 0,
            // two exchanges of four groups by two row tiles of 512-byte operands
            Self::Mxfp4GemmF16T256 => 8_192,
            // the streamed product keeps its cut sum's levels in registers and in rows of the
            // output's shape (TF-P02-131)
            Self::Mxfp4GemmF16T64 => 0,
            // two exchanges of four groups by four row tiles of 512-byte operands
            Self::Mxfp4GemmF16T256Glu => 16_384,
            Self::MxQuantizeHalf => 0,
            Self::Fp8QuantizeHalf => crate::kernels::qwen::FP8_QUANTIZE_GROUP_SEGMENT as u32,
            Self::SiluHalfFlatFp8 => crate::kernels::qwen::SILU_FP8_GROUP_SEGMENT as u32,
            Self::Bf16GemmF16 => 0,
            Self::Bf16GemmF16T1 => 0,
            Self::Bf16GemmF16T16 => 0,
            Self::Bf16GemmF16T32 => 0,
            Self::F16GemmF16 | Self::F16GemmF16T32 | Self::F16GemmF16T16 => 0,
            Self::F16GemmF16T128 => crate::kernels::qwen::GEMM_F16_WIDE_GROUP_SEGMENT,
            Self::EmbedGatherBf16 => 0,
            Self::Mxfp4Fp8CostProbe => 0,
            Self::EmbedGatherQ8 => 0,
            Self::Q5GemmF16 => 0,
            Self::Q5GemmF16T48 => 0,
            Self::Q5GemmF16T32 => 0,
            Self::Q5GemmF16T16 => 0,
            Self::Q5GemmF16T1 => 0,
            Self::AttentionFlashH128 => 0,
            Self::AttentionFlashH128x32 => 0,
            Self::AttentionFlashMha128 => 0,
            Self::KvAppendBatched2048 => 0,
            Self::AttentionDecodeMha128 => ATTENTION_DECODE_GROUP_SEGMENT,
            Self::AttentionDecodeRowsMha128 => ATTENTION_DECODE_ROWS_SEGMENT,
            Self::AttentionFlashMha128H4
            | Self::AttentionFlashMha128H8
            | Self::AttentionFlashH128x32H16
            | Self::AttentionFlashH128x32H8
            | Self::CopyColumns
            | Self::ExchangeFlags
            | Self::SyncProbe
            | Self::AttentionFlashVoxSeats
            | Self::AttentionFlashVoxBidirectionalSeats
            | Self::PhaseQ8GemmF16T1
            | Self::PhaseMoeRoutePartialsE256
            | Self::PhaseQ4GemmF16ExpertsT1
            | Self::PhaseExchangeFlags
            | Self::PhaseBf16GemmF16T1
            | Self::PhasePrefetchLines
            | Self::PhaseElementwise => 0,
            Self::PhaseStreamNorm => super::stream::STREAM_NORM_SEGMENT,
            Self::PhaseConvCausal => 32,
            Self::Phases => PHASES_GROUP_SEGMENT,
            // a workgroup's 256 partial sums
            Self::VoxOps => 1024,
            Self::PhaseMoeRouteE256Shared => MOE_ROUTE_E256_GROUP_SEGMENT,
            Self::PhaseQ4GemmF16ExpertsGluT1 => Q4_EXPERTS_GLU_GROUP_SEGMENT,
            Self::AttentionDecodeMha128H4 | Self::AttentionDecodeMha128H8 => {
                ATTENTION_DECODE_GROUP_SEGMENT
            }
            Self::AttentionDecodeRowsMha128H4 | Self::AttentionDecodeRowsMha128H8 => {
                ATTENTION_DECODE_ROWS_SEGMENT
            }
            Self::MoeRoute => MOE_ROUTE_GROUP_SEGMENT,
            Self::MoeRouteE256Shared => MOE_ROUTE_E256_GROUP_SEGMENT,
            Self::MoeRoutePartialsE256 | Self::MoeRoutePartialsE256Rows => 0,
            Self::MoeGroup => MOE_GROUP_GROUP_SEGMENT,
            Self::MoeGroupE256 => MOE_GROUP_E256_GROUP_SEGMENT,
            Self::QsaIndexSelect => QSA_INDEX_SELECT_GROUP_SEGMENT,
            Self::QsaIndexScores => QSA_INDEX_SCORES_GROUP_SEGMENT,
            Self::QsaIndexPrep => QSA_INDEX_PREP_GROUP_SEGMENT,
            Self::MoeGatherHalf => 0,
            Self::Q4GemmF16Experts => 0,
            Self::Q4GemmF16ExpertsT1 => 0,
            Self::Q4GemmF16ExpertsGlu => Q4_EXPERTS_GLU_TILE_GROUP_SEGMENT,
            Self::Q4GemmF16ExpertsGluT1 => Q4_EXPERTS_GLU_GROUP_SEGMENT,
            Self::Q6GemmF16Experts => 0,
            Self::MoeCombine => 0,
            Self::AttentionFlashWideH12 => 32_768,
            Self::AttentionFlashWideQ8 => 32_768,
            Self::AttentionFlashWideQ4 => 32_768,
            Self::AttentionFlashWideQ16 => 32_768,
            Self::AttentionFlashWideQ16Kv2 => 32_768,
            Self::AttentionHeadRowsQ16Kv2 => 0,
            Self::AttentionFlashWideQ8Kv1 => 32_768,
            Self::AttentionHeadRowsQ8Kv1 => 0,
            Self::AttentionFlashWideH6 => 32_768,
            Self::AttentionWideGrid => 8_320,
            Self::AttentionFlashWideGrid => 32_768,
            Self::AttentionFlashWideGridH12 => 32_768,
            Self::AttentionFlashWideGridH6 => 32_768,
            Self::AttentionGridMerge => 0,
            Self::CopyList => 0,
            Self::AttentionFlashH4 => 0,
            Self::AttentionFlashH8 => 0,
            Self::AttentionFlashH12 => 0,
            Self::AttentionFlashH16 => 0,
            Self::AttentionDecodeFusedH4 => ATTENTION_DECODE_GROUP_SEGMENT,
            Self::AttentionDecodeFusedH8 => ATTENTION_DECODE_GROUP_SEGMENT,
            Self::AttentionDecodeFusedH12 => ATTENTION_DECODE_GROUP_SEGMENT,
            Self::AttentionDecodeFusedH16 => ATTENTION_DECODE_GROUP_SEGMENT,
            Self::AttentionDecodeRowsH4 => ATTENTION_DECODE_ROWS_SEGMENT,
            Self::AttentionDecodeRowsH8 => ATTENTION_DECODE_ROWS_SEGMENT,
            Self::AttentionDecodeRowsH12 => ATTENTION_DECODE_ROWS_SEGMENT,
            Self::AttentionDecodeRowsH16 => ATTENTION_DECODE_ROWS_SEGMENT,
            Self::KvAppendBatched128 => 0,
            Self::KvAppendBatched384 => 0,
            Self::RotaryBatchedHeads => 0,
            // kernel-forge's attention_flash_fp8: two buffers of a tile's E4M3 operands
            Self::AttentionFlashFp8 => 16_384,
            Self::AttentionFlashFp8H12 => 16_384,
            Self::AttentionFlashFp8H6 => 16_384,
            // kernel-forge's attention_flash_fp8_cache: two buffers of a tile's codes
            Self::AttentionFlashFp8Cache => 16_384,
            Self::AttentionFlashFp8CacheH12 => 16_384,
            Self::AttentionFlashFp8CacheH6 => 16_384,
            Self::MxActivationFp8Maximum => 1_024,
            Self::MxActivationFp8 => 0,
            // the eight waves' sums and maxima
            Self::RmsFp8 => 64,
            Self::HalfFp8 => 0,
            // two 64-value slab buffers of 128 rows in fragment order, and the fold's table
            Self::Mxfp4W4a8T256 => 16_640,
            // two 64-value slab buffers of 128 rows in fragment order, and their rows' two block scales
            Self::Q40W4a8T256 => 18_432,
            // two one-group slab buffers of 128 rows in fragment order, and their rows' scales and biases
            Self::MlxAffineQ4W4a8T256 => 18_432,
            // two slab buffers of the rows' and the tokens' sixteen-value groups, and the fold's table
            Self::Mxfp4W4a8R32T16 => 6400,
            Self::Mxfp4W4a8R64T16 => 10496,
            Self::Mxfp4W4a8R64T64 => 16640,
            // the token's maximum and its tree through the group segment
            Self::Fp8ChannelActivation => {
                crate::kernels::fp8_channel::ACTIVATION_GROUP_SEGMENT as u32
            }
            Self::Fp8ChannelMaximum => crate::kernels::fp8_channel::ACTIVATION_GROUP_SEGMENT as u32,
            // two 64-value slab buffers of 128 rows in fragment order
            Self::Fp8ChannelT256 => crate::kernels::fp8_channel::PROMPT_SEGMENT_BYTES as u32,
            // two slab buffers of the rows' and the tokens' sixteen-value groups
            Self::Fp8ChannelR32T16 => crate::kernels::fp8_channel::R32_T16_SEGMENT_BYTES as u32,
            // the same at sixty-four rows
            Self::Fp8ChannelR64T16 => crate::kernels::fp8_channel::R64_T16_SEGMENT_BYTES as u32,
            // the same at sixty-four rows by sixty-four tokens
            Self::Fp8ChannelR64T64 => crate::kernels::fp8_channel::R64_T64_SEGMENT_BYTES as u32,
            // the MXFP4 prompt product's two exchanges of four groups by two row tiles
            Self::Nvfp4GemmF16T256 => 8_192,
            Self::AttentionFp8Fold => 0,
            Self::AttentionFp8 => 0,
            // one key tile's half-precision image (kernel-forge `SHARED_IMAGE_BYTES`)
            Self::AttentionFp8Shared3 => super::schedule::FP8_SHARED_IMAGE_BYTES,
            Self::AttentionFp8Shared4 => super::schedule::FP8_SHARED_IMAGE_BYTES,
            Self::AttentionFp8Shared5 => super::schedule::FP8_SHARED_IMAGE_BYTES,
            Self::AttentionFp8Shared6 => super::schedule::FP8_SHARED_IMAGE_BYTES,
            Self::KvAppendFp8H128 => 0,
            Self::KvAppendFp8H128Keys1 => 0,
            Self::KvAppendFp8H128Keys2 => 0,
            Self::KvAppendFp8H128Keys3 => 0,
            Self::KvAppendFp8H128Keys4 => 0,
            Self::KvAppendFp8R1024 => 0,
            Self::KvAppendFp8R512 => 0,
            Self::KvAppendFp8R256 => 0,
            Self::EmbedGatherQ4 => 0,
            Self::EmbedGatherQ5 => 0,
            Self::EmbedGatherQ6 => 0,
            Self::MlxAffineQ2GemmF16 => 0,
            Self::MlxAffineQ2GemmF16T32 => 0,
            Self::MlxAffineQ2GemmF16T16 => 0,
            Self::MlxAffineQ2GemmF16T1 => 0,
            Self::MlxAffineQ3GemmF16 => 0,
            Self::MlxAffineQ3GemmF16T32 => 0,
            Self::MlxAffineQ3GemmF16T16 => 0,
            Self::MlxAffineQ3GemmF16T1 => 0,
            Self::MlxAffineQ4GemmF16 => 0,
            Self::MlxAffineQ4GemmF16T32 => 0,
            Self::MlxAffineQ4GemmF16T16 => 0,
            Self::Q4kStepGemmF16 => 32768,
            Self::Q4kStepGemmF16T32 => 16384,
            Self::Q4kStepGemmF16T16 => 2048,
            // the eight waves' largest magnitudes
            Self::Q4kInt8Quantize => 32,
            // two 64-value slab buffers of 128 rows in fragment order and two buffers of the rows' (c, -e) pairs
            Self::Q4kInt8T32 => 18432,
            Self::Q4kInt8C32 => 18432,
            Self::Q4kInt8T64 => 18432,
            Self::Q4kInt8C64 => 18432,
            Self::Q4kInt8D16 => 0,
            Self::Q4kInt8Compact => 0,
            Self::Q4kInt8T128 => 18432,
            Self::Q4kInt8C128 => 18432,
            Self::MlxAffineQ4GemmF16T1 => 0,
            Self::MlxAffineQ4GemmF16T1c => 0,
            Self::MlxAffineQ5GemmF16 => 0,
            Self::MlxAffineQ5GemmF16T32 => 0,
            Self::MlxAffineQ5GemmF16T16 => 0,
            Self::MlxAffineQ5GemmF16T1 => 0,
            Self::MlxAffineQ6GemmF16 => 0,
            Self::MlxAffineQ6GemmF16T32 => 0,
            Self::MlxAffineQ6GemmF16T16 => 0,
            Self::MlxAffineQ6GemmF16T1 => 0,
            Self::MlxAffineQ8GemmF16 => 0,
            Self::MlxAffineQ8GemmF16T32 => 0,
            Self::MlxAffineQ8GemmF16T16 => 0,
            Self::MlxAffineQ8GemmF16T1 => 0,
            Self::MlxAffineQ8GemmF16T1c => 0,
            Self::MlxAffineGather => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A variant is named after the program it builds.**
    ///
    /// The rule that keeps one name from meaning two programs, which is what the two lists this
    /// replaced had let happen twice. Checked rather than asserted in prose: the variant's name in
    /// snake case has to be the emitter's name without its prefix.
    #[test]
    fn every_variant_is_named_after_its_program() {
        for program in Program::ALL {
            let mut snake = String::new();
            for (index, character) in format!("{program:?}").chars().enumerate() {
                if character.is_ascii_uppercase() {
                    if index != 0 {
                        snake.push('_');
                    }
                    snake.push(character.to_ascii_lowercase());
                } else {
                    snake.push(character);
                }
            }
            assert_eq!(
                program.emitter(),
                format!("emit_{snake}"),
                "{program:?} does not name the program it builds"
            );
        }
    }

    /// **[`Program::ALL`] is a hand-kept copy of the enum**, and this is what keeps it honest.
    ///
    /// It sets the order the code objects sit in the shared buffer, so a variant declared and not
    /// listed would have no descriptor and would dispatch whatever sits at index zero. The check
    /// came from the dense engine's own list, which carried it for the same reason; it moved here
    /// with the list it was about.
    #[test]
    fn every_declared_variant_is_listed_in_all() {
        let text = include_str!("program.rs");
        let body = text
            .split_once("pub enum Program {")
            .expect("the enum is declared here")
            .1;
        let body = body.split_once("\n}\n").expect("the enum ends").0;
        let declared: Vec<&str> = body
            .lines()
            .map(str::trim)
            .filter(|line| {
                line.ends_with(',') && !line.starts_with("//") && !line.starts_with("///")
            })
            .map(|line| line.trim_end_matches(','))
            .collect();
        assert_eq!(
            declared.len(),
            Program::COUNT,
            "the enum declares {} programs and ALL lists {}",
            declared.len(),
            Program::COUNT
        );
        for variant in declared {
            assert!(
                Program::ALL
                    .iter()
                    .any(|program| format!("{program:?}") == variant),
                "{variant} is declared and is not in ALL"
            );
        }
    }

    /// **The argument block is as wide as the widest program reads, derived from the assembly.**
    ///
    /// A program reads every field of its own block whether or not the caller wrote it, so the
    /// block has to be wide enough for the reads and the caller has to clear it. Both halves of
    /// that had drifted: the dense engine's block was a hundred and twenty-eight, sized for the
    /// widest program *it* dispatched, while `delta_rule` takes a `dwordx4` at offset a hundred and
    /// twenty and needs a hundred and thirty-six. One plan builder emitting that program into a
    /// hundred-and-twenty-eight-byte block would have it reading over its neighbour's.
    ///
    /// The number comes out of the sources rather than out of anyone's memory of them, which is the
    /// same reason `kernel-forge` reproduces every source rather than trusting the emitter.
    /// **What the two builders share, and what each one has of its own, with a reason for each.**
    ///
    /// A plan builder for both families can only exist if every program one of them emits is either
    /// emitted by the other or has a stated reason it is not. This is that statement, checked
    /// against the tree.
    ///
    /// **This test replaced one that claimed containment, and the claim was wrong.** It read every
    /// `Program::` in each builder, and `weight_bytes` — a match that classifies *every* program by
    /// how much weight it streams — made the dense engine's set look like a subset of the mixed
    /// one's. Naming a program in a weight-accounting arm is not dispatching it. Measured by what
    /// is dispatched, neither set contains the other: five programs are dispatched from both
    /// builders, twelve more moved to `kernels::product`, and each builder has eleven of its own.
    ///
    /// The eleven are not duplicates of the other eleven. They are different programs for different
    /// model geometry: a rotary that turns part of a head against one that turns all of it, an
    /// attention cut for one head width against one cut for another, a gated activation over
    /// quantized rows against one over half-precision rows.
    #[test]
    fn the_two_builders_share_what_they_share_and_the_rest_is_declared() {
        /// Dispatched from both plan builders, each from its own file.
        const SHARED: [&str; 11] = [
            // **Both engines now move a batched step's rows with it.** It was the dense builder's
            // own until `TF-P02-058`, whose batched head writes a tile of logits into VRAM and has
            // the card copy out the rows the host asked for.
            "CopyFlat",
            "EmbedGather",
            "F32Argmax",
            "KvAppendBatched",
            // **The appends of a row of 256 and 512 elements**: the mixed engine's for a key head of
            // 256 and the Llama encoders' row, the dense engine's for two and four of its key heads
            // of 128 on a tensor-parallel group's card (ADR-0049 S24-7b). A row is a row whoever
            // reads it back.
            "KvAppendBatched256",
            "KvAppendBatched512",
            // **Both engines write the narrow cache with the same program.** A packed row is the
            // same row whichever attention reads it back, and this is what says so. Only the pair's
            // append is shared: the recurrent engine has no reader for four-bit keys beside
            // half-precision values, so it never writes that cache either.
            "KvAppendBatchedInt4KeysFp8Values",
            // **A lone row's flat half row** (the dense engine's since 2026-12-06): the single-token
            // forms of both engines read one row, converted by the same programs.
            "HalfFlat",
            "PrefillHalf",
            "SiluHalf",
            "SiluHalfFlat",
        ];
        /// The dense builder's own, and why the other has no arm for it.
        const DENSE_ONLY: [(&str, &str); 56] = [
            (
                "KvAppendFp8H128",
                "the batched append of the dense engine's FP8 cache: scaled key codes by heads of 128 beside plain value codes (ADR-0050 amendment of 2026-11-27)",
            ),
            (
                "KvAppendFp8H128Keys1",
                "the same over 1 of a tensor group's key heads of 128, the share of one card (ADR-0050 amendment of 2026-11-27)",
            ),
            (
                "KvAppendFp8H128Keys2",
                "the same over 2 of a tensor group's key heads of 128, the share of one card (ADR-0050 amendment of 2026-11-27)",
            ),
            (
                "KvAppendFp8H128Keys3",
                "the same over 3 of a tensor group's key heads of 128, the share of one card (ADR-0050 amendment of 2026-11-27)",
            ),
            (
                "KvAppendFp8H128Keys4",
                "the same over 4 of a tensor group's key heads of 128, the share of one card (ADR-0050 amendment of 2026-11-27)",
            ),
            (
                "AttentionFlashFp8KeysFp8Values",
                "the prompt attention over that cache",
            ),
            (
                "AttentionFlashFp8KeysFp8ValuesH4",
                "the same over 1 of a tensor group's key heads of 128, the share of one card (ADR-0050 amendment of 2026-11-27)",
            ),
            (
                "AttentionFlashFp8KeysFp8ValuesH8",
                "the same over 2 of a tensor group's key heads of 128, the share of one card (ADR-0050 amendment of 2026-11-27)",
            ),
            (
                "AttentionFlashFp8KeysFp8ValuesH12",
                "the same over 3 of a tensor group's key heads of 128, the share of one card (ADR-0050 amendment of 2026-11-27)",
            ),
            (
                "AttentionFlashFp8KeysFp8ValuesH16",
                "the same over 4 of a tensor group's key heads of 128, the share of one card (ADR-0050 amendment of 2026-11-27)",
            ),
            (
                "AttentionDecodeFusedFp8",
                "the fused decode step over that cache, which appends the step's own position by the batched append's rule",
            ),
            (
                "AttentionDecodeFusedFp8H4",
                "the same over 1 of a tensor group's key heads of 128, the share of one card (ADR-0050 amendment of 2026-11-27)",
            ),
            (
                "AttentionDecodeFusedFp8H8",
                "the same over 2 of a tensor group's key heads of 128, the share of one card (ADR-0050 amendment of 2026-11-27)",
            ),
            (
                "AttentionDecodeFusedFp8H12",
                "the same over 3 of a tensor group's key heads of 128, the share of one card (ADR-0050 amendment of 2026-11-27)",
            ),
            (
                "AttentionDecodeFusedFp8H16",
                "the same over 4 of a tensor group's key heads of 128, the share of one card (ADR-0050 amendment of 2026-11-27)",
            ),
            (
                "AttentionDecodeRowsFp8",
                "the verify pass's rows reader over that cache",
            ),
            (
                "AttentionDecodeRowsFp8H4",
                "the same over 1 of a tensor group's key heads of 128, the share of one card (ADR-0050 amendment of 2026-11-27)",
            ),
            (
                "AttentionDecodeRowsFp8H8",
                "the same over 2 of a tensor group's key heads of 128, the share of one card (ADR-0050 amendment of 2026-11-27)",
            ),
            (
                "AttentionDecodeRowsFp8H12",
                "the same over 3 of a tensor group's key heads of 128, the share of one card (ADR-0050 amendment of 2026-11-27)",
            ),
            (
                "AttentionDecodeRowsFp8H16",
                "the same over 4 of a tensor group's key heads of 128, the share of one card (ADR-0050 amendment of 2026-11-27)",
            ),
            (
                "AttentionFlashH4",
                "the prompt attention over one key head of 128 and its four query heads on a dense tensor-parallel group's card (S24-7b)",
            ),
            (
                "AttentionFlashH8",
                "the same over two key heads of 128, a dense pair's half on four cards or more (S24-7b)",
            ),
            (
                "AttentionFlashH12",
                "the same over three key heads of 128, the busiest card of a dense group of three (S24-7b)",
            ),
            (
                "AttentionFlashH16",
                "the same over four key heads of 128, one card of a dense pair (S24-7b)",
            ),
            (
                "AttentionDecodeFusedH4",
                "the fused decode attention over one key head of 128 on a dense tensor-parallel group's card (S24-7b)",
            ),
            (
                "AttentionDecodeFusedH8",
                "the same over two key heads of 128 (S24-7b)",
            ),
            (
                "AttentionDecodeFusedH12",
                "the same over three key heads of 128, its six groups padded to eight (S24-7b)",
            ),
            (
                "AttentionDecodeFusedH16",
                "the same over four key heads of 128, one card of a dense pair (S24-7b)",
            ),
            (
                "AttentionDecodeRowsH4",
                "the verify pass's multi-row attention over one key head of 128 on a dense group's card (S24-7b)",
            ),
            (
                "AttentionDecodeRowsH8",
                "the same over two key heads of 128 (S24-7b)",
            ),
            (
                "AttentionDecodeRowsH12",
                "the same over three key heads of 128, its six groups padded to eight (S24-7b)",
            ),
            (
                "AttentionDecodeRowsH16",
                "the same over four key heads of 128, one card of a dense pair (S24-7b)",
            ),
            (
                "KvAppendBatched128",
                "the cache append over one key head of 128 on a dense tensor-parallel group's card (S24-7b)",
            ),
            (
                "KvAppendBatched384",
                "the cache append over three key heads of 128 on a dense tensor-parallel group's card (S24-7b)",
            ),
            (
                "RotaryBatchedHeads",
                "turns a token of twelve query heads or three key heads, no power of two, on a dense group's card (S24-7b)",
            ),
            (
                "AttentionDecodeRows",
                "the verify pass's attention over a seat's run of rows, cut for the fused \
                 program's head of a hundred and twenty-eight (TF-P02-021)",
            ),
            (
                "KvAppendBatchedInt4Keys",
                "four-bit keys beside half-precision values, a pair only the dense engine reads",
            ),
            (
                "AttentionDecodeFused",
                "one dispatch over several seats, which the mixed engine has no batched step to use",
            ),
            // The three the four-bit key cache adds, each beside the one it is a variant of. They
            // are the dense builder's own for the same reason those are: `TF-P02-067` wrote the
            // dense engine's pair of readers and its pair of writers, and the recurrent engine's
            // two readers are a step of their own.
            (
                "AttentionDecodeInt4Keys",
                "the same batched decode step over a four-bit key cache",
            ),
            (
                "AttentionDecodeInt4KeysFp8Values",
                "the same again with the value stream in eight-bit floats",
            ),
            (
                "AttentionFlashInt4KeysFp8Values",
                "the prompt attention over that same pair of narrow streams",
            ),
            (
                "AttentionFlashInt4Keys",
                "the same prompt attention over a four-bit key cache",
            ),
            (
                "AttentionFlash",
                "cut for this family's head width, which the emitter carries as an immediate",
            ),
            (
                "F32Add",
                "a residual add of its own, which the mixed engine folds into the product before it",
            ),
            (
                "Q4GemvC2",
                "a two-column matrix-vector probe of this engine's own",
            ),
            (
                "Q4GemvWave32",
                "named by that probe as well as by `kernels::product`, which is where the dispatch lives",
            ),
            (
                "RmsBatched",
                "normalizes a tile of tokens; the mixed engine normalizes a row at a time",
            ),
            (
                "Q4GemmF16T1",
                "a lone row's product over its flat half row; the mixed engine's product module chooses its own (`matrix_program`)",
            ),
            (
                "Q6GemmF16T1",
                "the same lone row's product over `Q6_K` planes",
            ),
            (
                "Q4GemmF16T1c",
                "a single row's product over token zero of a batched step's tile (speculation phase 2)",
            ),
            (
                "Q6GemmF16T1c",
                "the same single-row product over `Q6_K` planes",
            ),
            (
                "Q4LoneRow",
                "a lone decode row's own `Q4_K` product over its flat half row (plan role 23)",
            ),
            (
                "Q4LoneRowC",
                "the same over token zero of the half tile (plan role 23)",
            ),
            (
                "RotaryBatched",
                "turns a whole head; the mixed engine's model turns part of one",
            ),
            ("RotaryHalf", "the same, over half-precision rows"),
            (
                "RotaryInt4",
                "the same over a four-bit row, which the mixed engine grafts no span into",
            ),
        ];
        /// The mixed builder's own, and why.
        const MIXED_ONLY: [(&str, &str); 107] = [
            (
                "MoeRoutePartialsE256",
                "the qwen4exp router's partial logits over 256 experts (ADR-0068), dispatched only by the mixed engine's routed-stream step",
            ),
            (
                "MoeRoutePartialsE256Rows",
                "the same partials for a pass of 128 rows or more (prompt or decode), dispatched only by the mixed engine's routed-stream step",
            ),
            (
                "MoeRouteE256Shared",
                "the qwen4exp route over 256 experts with the shared expert's gate logit (ADR-0068), the mixed engine's routed-stream step alone",
            ),
            (
                "MoeGroupE256",
                "the qwen4exp sort of a pass's rows by expert over 256 experts (ADR-0068), the mixed engine's routed-stream step alone",
            ),
            (
                "F32SampledPick",
                "the sampled pick of ABI 45 group 42, which only the mixed engine makes on the card",
            ),
            (
                "F32SpeculativePick",
                "the speculative pick of ABI 46 group 42, which only the mixed engine makes on the card",
            ),
            (
                "ChainIds",
                "the chained greedy step's prologue of ABI 44 group 41, which only the mixed engine chains",
            ),
            (
                "Q4GemmF16",
                "a tiled product a packed encode pass splits into the token tiles that hold its inputs' rows (TF-P02-104); the plan builders reach it through the product table",
            ),
            (
                "Q4GemmF16T32",
                "a tiled product a packed encode pass splits into the token tiles that hold its inputs' rows (TF-P02-104); the plan builders reach it through the product table",
            ),
            (
                "Q5GemmF16",
                "a tiled product a packed encode pass splits into the token tiles that hold its inputs' rows (TF-P02-104); the plan builders reach it through the product table",
            ),
            (
                "Q5GemmF16T32",
                "a tiled product a packed encode pass splits into the token tiles that hold its inputs' rows (TF-P02-104); the plan builders reach it through the product table",
            ),
            (
                "Q6GemmF16",
                "a tiled product a packed encode pass splits into the token tiles that hold its inputs' rows (TF-P02-104); the plan builders reach it through the product table",
            ),
            (
                "Q6GemmF16T32",
                "a tiled product a packed encode pass splits into the token tiles that hold its inputs' rows (TF-P02-104); the plan builders reach it through the product table",
            ),
            (
                "Bf16GemmF16T1",
                "the one-row decode product of the routed stream's BF16 shared expert, whose last waves fold its activation and gate (amd-qwen4-decode-folds-20261210)",
            ),
            (
                "Q8GemmF16T1",
                "the one-row decode product of the routed stream's Q8_0 shared expert, whose last waves fold its activation and gate (amd-qwen4-decode-folds-20261210)",
            ),
            (
                "Q8GemmF16T32",
                "a tiled product a packed encode pass splits into the token tiles that hold its inputs' rows (TF-P02-104); the plan builders reach it through the product table",
            ),
            (
                "Q8GemmF16",
                "the wide Q8_0 product a packed encode pass splits into the token tiles that hold its inputs' rows (TF-P02-104); the dense engine's encoder names it through its product table",
            ),
            (
                "F32ArgmaxPick",
                "the greedy pick of ABI 32 group 33 (ADR-0063), which only the mixed engine makes on the card; the dense engine's picks are its rows' scans on the host",
            ),
            (
                "Mxfp4GemmF16T256Glu",
                "a prompt's gate and up products with the gated activation as the epilogue (TF-P02-095 S16)",
            ),
            (
                "Mxfp4GemmF16T16Glu",
                "a verify pass's gate and up products with the gated activation as the epilogue (TF-P02-095 S18)",
            ),
            (
                "PrefillHalfMx",
                "a prompt tile's conversion with the MXFP4 activation quantization folded in (TF-P02-095 S16)",
            ),
            (
                "SiluHalfMx",
                "a prompt tile's gated activation with the MXFP4 activation quantization folded in (TF-P02-095 S16)",
            ),
            (
                "SiluHalfFlatMx",
                "a single token's gated activation with the MXFP4 activation quantization folded in (TF-P02-104)",
            ),
            (
                "HalfFlatMx",
                "a batched step's flat rows converted with the MXFP4 activation quantization folded in (TF-P02-104)",
            ),
            (
                "SigmoidGateHalfMx",
                "the attention output gate with its MXFP4 half form stored on both cards of a pair, one token's row or a batched step's tile (TF-P02-104)",
            ),
            (
                "HeadNormRotaryFp8",
                "a gated attention head's norm, partial rotary and FP8 append in one pass (TF-P02-104)",
            ),
            (
                "AttentionWideRows",
                "the verify pass's attention over a seat's run of rows, cut for the wide \
                 attention's head of two hundred and fifty-six (TF-P02-021)",
            ),
            (
                "RotaryPairsTable",
                "the Llama bidirectional encoders' rotary over adjacent pairs (TF-P02-079)",
            ),
            (
                "RowMean",
                "the mean-pooling output of the encode word (TF-P02-079)",
            ),
            (
                "AttentionFlashH64x32Bidirectional",
                "the Llama bidirectional encoders' attention, 32 heads of 64 (TF-P02-079)",
            ),
            (
                "HeadNormRotary",
                "a plain query's head norm and rotary in one pass, heads of 128 (TF-P02-079)",
            ),
            ("AttentionFlashWide", "cut for this family's head width"),
            (
                "AttentionFlashH128",
                "dense `qwen3`'s prompt attention, at sixteen heads of 128 (TF-P02-079)",
            ),
            (
                "AttentionFlashH128x32",
                "Qwen3-Reranker 4B's prompt attention, at thirty-two heads of 128 (TF-P02-079)",
            ),
            (
                "AttentionFlashMha128",
                "the routed engine's prompt attention, sixteen heads of 128 over sixteen key heads (ADR-0066)",
            ),
            (
                "AttentionFlashH128x32H16",
                "a pair's card of Qwen3-Reranker 4B's prompt attention, sixteen heads of 128 over four key heads (its split cache)",
            ),
            (
                "AttentionFlashH128x32H8",
                "a group of four's card of Qwen3-Reranker 4B's prompt attention, eight heads of 128 over two key heads",
            ),
            (
                "AttentionFlashMha128H4",
                "a group of four's card of the routed engine's prompt attention, four heads of 128 (OLMoE's split cache)",
            ),
            (
                "AttentionFlashMha128H8",
                "a pair's card of the routed engine's prompt attention, eight heads of 128 (OLMoE's split cache)",
            ),
            (
                "CopyColumns",
                "a split routed card's own heads of a whole normed query and key row, compact (OLMoE's split cache)",
            ),
            (
                "KvAppendBatched2048",
                "the routed engine's cache append at a row of 2,048 (ADR-0066)",
            ),
            (
                "KvAppendBatched512Indexed",
                "the sparse attention's cache append, key blocks of seventeen rows (ADR-0068 §9)",
            ),
            (
                "AttentionWideIndexed",
                "the sparse attention's decode reader under a row's mask (ADR-0068 §9)",
            ),
            (
                "KvAppendBatched256Indexed",
                "the sparse attention's cache append on a tensor group's card (ADR-0049 amendment of 2026-12-11)",
            ),
            (
                "AttentionWideIndexedKv1",
                "the sparse attention's decode reader on a tensor group's card (ADR-0049 amendment of 2026-12-11)",
            ),
            (
                "AttentionHeadRowsQ16Kv2",
                "the sparse attention's deep prompt rows, a wave a key head's query heads over two tokens (ADR-0068 §9)",
            ),
            (
                "AttentionFlashWideQ8Kv1",
                "one rank's key head of Qwen4-35B-A3B's prompt attention on a tensor group (ADR-0049 amendment of 2026-12-11)",
            ),
            (
                "AttentionHeadRowsQ8Kv1",
                "one rank's key head of the sparse attention's deep prompt rows on a tensor group (ADR-0049 amendment of 2026-12-11)",
            ),
            (
                "AttentionFlashFp8",
                "the lossy W4A8 mode's E4M3 prompt attention (TF-P02-095 S18, default off)",
            ),
            (
                "AttentionFlashFp8Cache",
                "the default FP8 mode's prompt attention over the FP8 cache (TF-P02-095 S23)",
            ),
            (
                "AttentionFlashFp8CacheH12",
                "the default FP8 mode's prompt attention over the FP8 cache on a pair (TF-P02-095 S23)",
            ),
            (
                "AttentionFlashFp8CacheH6",
                "the default FP8 mode's prompt attention over one key head of a group's card (S24-7)",
            ),
            (
                "AttentionFlashFp8H12",
                "the lossy W4A8 mode's E4M3 prompt attention on a tensor-parallel pair (TF-P02-095 S18)",
            ),
            (
                "AttentionFlashFp8H6",
                "the lossy W4A8 mode's E4M3 prompt attention over one key head of a group's card (S24-7)",
            ),
            (
                "AttentionFlashWideH12",
                "one card's half of a tensor-parallel pair's prompt attention (TF-P02-095 S13)",
            ),
            (
                "AttentionFlashWideQ8",
                "Qwen3.5 0.8B's prompt attention, 8 heads of 256 over 2 key heads (TF-P02-104)",
            ),
            (
                "AttentionFlashWideQ4",
                "one card's key head of Qwen3.5's small hybrids on a tensor group, 4 heads of 256 over 1",
            ),
            (
                "AttentionFlashWideQ16",
                "Qwen3.5 4B's prompt attention, 16 heads of 256 over 4 key heads (TF-P02-104)",
            ),
            (
                "AttentionFlashWideQ16Kv2",
                "Qwen4-35B-A3B's prompt attention, 16 heads of 256 over 2 key heads (ADR-0068)",
            ),
            (
                "AttentionFlashWideH6",
                "one card's key head of a tensor-parallel group's prompt attention (S24-7)",
            ),
            (
                "AttentionWideGrid",
                "the decode and verify attention of one sequence slice of a tensor-parallel grid (S24-8)",
            ),
            (
                "AttentionFlashWideGrid",
                "the prompt attention of one sequence slice of a grid over every key head (S24-8)",
            ),
            (
                "AttentionFlashWideGridH12",
                "the prompt attention of one sequence slice of a grid over two key heads (S24-8)",
            ),
            (
                "AttentionFlashWideGridH6",
                "the prompt attention of one sequence slice of a grid over one key head (S24-8)",
            ),
            (
                "MxActivationFp8Maximum",
                "the lossy W4A8 prompt product prototype (TF-P02-095 S14, default off)",
            ),
            (
                "MxActivationFp8",
                "the lossy W4A8 prompt product prototype (TF-P02-095 S14, default off)",
            ),
            (
                "HalfFp8",
                "the lossy W4A8 prototype's gated activation into E4M3 (TF-P02-095 S17, default off)",
            ),
            (
                "RmsFp8",
                "the lossy W4A8 prototype's fused normalization into E4M3 (TF-P02-095 S17, default off)",
            ),
            (
                "Mxfp4W4a8T256",
                "the lossy W4A8 prompt product prototype (TF-P02-095 S14, default off)",
            ),
            (
                "AttentionFp8Fold",
                "the lossy FP8 cache prototype (TF-P02-095 S14, default off)",
            ),
            (
                "AttentionFp8",
                "the lossy FP8 cache prototype (TF-P02-095 S14, default off)",
            ),
            (
                "AttentionFp8Shared3",
                "the lossy FP8 cache prototype (TF-P02-095 S14, default off)",
            ),
            (
                "AttentionFp8Shared4",
                "the lossy FP8 cache prototype (TF-P02-095 S14, default off)",
            ),
            (
                "AttentionFp8Shared5",
                "the lossy FP8 cache prototype (TF-P02-095 S14, default off)",
            ),
            (
                "AttentionFp8Shared6",
                "the lossy FP8 cache prototype (TF-P02-095 S14, default off)",
            ),
            (
                "KvAppendFp8R1024",
                "the lossy FP8 cache prototype (TF-P02-095 S14, default off)",
            ),
            (
                "KvAppendFp8R512",
                "the lossy FP8 cache prototype (TF-P02-095 S14, default off)",
            ),
            (
                "KvAppendFp8R256",
                "the FP8 cache over one key head of a tensor-parallel group's card (S24-7)",
            ),
            (
                "MxQuantizeHalf",
                "the W4A4 activation quantization before every MXFP4 product (TF-P02-095)",
            ),
            (
                "SiluHalfFlatFp8",
                "a single token's gated activation with the decode-activation FP8 option's per-token \
                 quantization folded in (TF-P02-104, S2-2)",
            ),
            (
                "Fp8QuantizeHalf",
                "the per-token E4M3 activation quantization of the decode-activation FP8 option, \
                 put in place of MxQuantizeHalf in a step or verify pass (TF-P02-104)",
            ),
            (
                "EmbedGatherBf16",
                "the interleaved BF16 embedding of the Quark W4A4 MXFP4 file (TF-P02-095)",
            ),
            (
                "EmbedGatherQ4",
                "the interleaved `Q4_K` embedding of the stock Qwen 3.8 27B `Q4_K_M` file (code 7)",
            ),
            (
                "EmbedGatherQ5",
                "the interleaved `Q5_K` embedding of the `UD-Q5_K_XL` EmbeddingGemma file (TF-P02-089)",
            ),
            (
                "EmbedGatherQ6",
                "the interleaved `Q6_K` embedding dense `qwen3` ties its head to (TF-P02-079)",
            ),
            (
                "MlxAffineGather",
                "the MLX affine embedding dense `qwen3` ties its head to (ADR-0016 v3, TF-P02-079)",
            ),
            (
                "EmbedGatherQ8",
                "the interleaved `Q8_0` embedding only the NVFP4 profile's file stores",
            ),
            (
                "AttentionFlashWideInt4KeysFp8Values",
                "the same prompt attention over a four-bit key cache and eight-bit float values",
            ),
            (
                "AttentionWideInt4KeysFp8Values",
                "the same continuation attention over that same pair of narrow streams",
            ),
            (
                "AttentionWide",
                "the sliced single-token attention of this family",
            ),
            ("AttentionWideTiled", "its tiled prompt attention"),
            (
                "ConvCausal",
                "the recurrence's causal convolution, which a dense model has none of",
            ),
            ("DeltaChunked", "the chunked delta rule"),
            (
                "DeltaWmma",
                "the lossy W4A8 mode's delta rule on the matrix unit (TF-P02-095 S17, default off)",
            ),
            (
                "DeltaSplit",
                "the prompt's delta rule on the matrix unit over split bfloat16 halves (plan role delta-rule-product)",
            ),
            ("DeltaRule", "the single-step delta rule"),
            (
                "DeltaRuleSigmoid",
                "the single-step delta rule whose output gate is the logistic alone (qwen4exp)",
            ),
            (
                "Elementwise",
                "the gates the recurrence and the attention output pass through",
            ),
            (
                "RmsRow",
                "normalizes one row, which is what a schedule of one token at a time asks for",
            ),
            (
                "RmsRowSigmoid",
                "normalizes one row gated through the logistic alone (qwen4exp)",
            ),
            (
                "RmsRows",
                "a prompt's per-head norms, several narrow rows a workgroup (TF-P02-095 S18)",
            ),
            (
                "RmsRowsSigmoid",
                "the same rows whose gate is the logistic alone (qwen4exp)",
            ),
            (
                "RotaryPartial",
                "turns part of a head, which is what this family declares",
            ),
            (
                "RotaryImrope",
                "turns an image pass's rows at their three position ids (ADR-0065 S4a-2)",
            ),
            (
                "GeluTanhHalf",
                "Gemma's tanh GELU times its feed or per-layer input",
            ),
            (
                "AttentionFlashGemmaSliding",
                "Gemma's inclusive bidirectional local window at head 256",
            ),
            (
                "AttentionFlashGemmaFull",
                "Gemma's full bidirectional attention at head 512",
            ),
        ];

        fn dispatched(files: &[&str], classifiers: &[&str]) -> std::collections::BTreeSet<String> {
            let text = files
                .iter()
                .map(|file| {
                    let path = format!("{}/src/kernels/{file}", env!("CARGO_MANIFEST_DIR"));
                    std::fs::read_to_string(&path).expect("a builder this backend ships")
                })
                .collect::<Vec<_>>()
                .join("\n");
            let mut body = text
                .split("\n#[cfg(test)]\nmod tests")
                .next()
                .unwrap_or(&text)
                .to_owned();
            // **A match that classifies every program is not a dispatch of every program.** Cutting
            // these out is the whole difference between this test and the one it replaced.
            for name in classifiers {
                let Some(at) = body.find(&format!("fn {name}")) else {
                    panic!(
                        "{files:?} no longer hold {name}, so this test is reading the wrong thing"
                    );
                };
                let open = body[at..].find('{').expect("a body") + at;
                let mut depth = 0usize;
                let mut end = open;
                for (offset, character) in body[open..].char_indices() {
                    match character {
                        '{' => depth += 1,
                        '}' => {
                            depth -= 1;
                            if depth == 0 {
                                end = open + offset + 1;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                body.replace_range(open..end, "{}");
            }
            let mut found = std::collections::BTreeSet::new();
            for line in body.lines() {
                if line.trim_start().starts_with("//") {
                    continue;
                }
                let mut rest = line;
                while let Some(at) = rest.find("Program::") {
                    rest = &rest[at + "Program::".len()..];
                    let name: String = rest
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect();
                    if !name.is_empty() && name != "ALL" && name != "COUNT" {
                        found.insert(name);
                    }
                }
            }
            found
        }

        // **The cache trio is chosen in `catalogue.rs` and dispatched from `chunk.rs`.** It moved
        // there because choosing the writer and the reader in three separate places is how the
        // recurrent engine came to write halves and read codes; the builder is still the caller, so
        // the file the choice lives in belongs to its surface.
        let dense = dispatched(&["chunk.rs", "catalogue.rs"], &[]);
        // `flat_row_products` names the sixteen-token and single-token products it turns one into the
        // other; the product module chooses them (`matrix_program`), as it does for every product
        let mixed = dispatched(
            &["schedule.rs"],
            &["weight_bytes", "residual_product", "flat_row_products"],
        );
        let declared_shared: std::collections::BTreeSet<String> =
            SHARED.iter().map(|name| (*name).to_owned()).collect();
        let declared_dense: std::collections::BTreeSet<String> = DENSE_ONLY
            .iter()
            .map(|(name, _)| (*name).to_owned())
            .collect();
        let declared_mixed: std::collections::BTreeSet<String> = MIXED_ONLY
            .iter()
            .map(|(name, _)| (*name).to_owned())
            .collect();

        assert_eq!(
            dense
                .intersection(&mixed)
                .cloned()
                .collect::<std::collections::BTreeSet<_>>(),
            declared_shared,
            "the programs both builders dispatch are not the ones declared here"
        );
        assert_eq!(
            dense
                .difference(&mixed)
                .cloned()
                .collect::<std::collections::BTreeSet<_>>(),
            declared_dense,
            "the dense builder's own programs are not the ones declared here"
        );
        assert_eq!(
            mixed
                .difference(&dense)
                .cloned()
                .collect::<std::collections::BTreeSet<_>>(),
            declared_mixed,
            "the mixed builder's own programs are not the ones declared here"
        );
        for (name, reason) in DENSE_ONLY.iter().chain(MIXED_ONLY.iter()) {
            assert!(
                reason.len() > 20,
                "{name} is one builder's own and the reason given for it says nothing"
            );
        }
    }

    #[test]
    fn the_argument_block_covers_every_program() {
        let widths = [
            ("dword", 4usize),
            ("dwordx2", 8),
            ("dwordx4", 16),
            ("dwordx8", 32),
            ("dwordx16", 64),
        ];
        let mut widest = 0usize;
        let mut widest_by = "";
        for program in Program::ALL {
            let Some(name) = program.source() else {
                continue;
            };
            let path = format!("{}/asm/{name}", env!("CARGO_MANIFEST_DIR"));
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("{name} is this program's source: {error}"));
            for line in text.lines().map(str::trim) {
                let Some(rest) = line.strip_prefix("s_load_") else {
                    continue;
                };
                let Some((form, rest)) = rest.split_once(' ') else {
                    continue;
                };
                let Some(bytes) = widths
                    .iter()
                    .find(|(shape, _)| *shape == form)
                    .map(|(_, bytes)| *bytes)
                else {
                    continue;
                };
                // Only the loads addressed off the kernarg pointer describe the block.
                let Some(after) = rest.split("s[0:1],").nth(1) else {
                    continue;
                };
                let word = after.split_whitespace().next().unwrap_or("");
                let offset = word
                    .strip_prefix("0x")
                    .and_then(|hex| usize::from_str_radix(hex, 16).ok())
                    .or_else(|| word.parse::<usize>().ok());
                let Some(offset) = offset else {
                    continue;
                };
                if offset + bytes > widest {
                    widest = offset + bytes;
                    widest_by = name;
                }
            }
        }
        assert!(
            widest > 0,
            "no source named a kernarg read, so this proves nothing"
        );
        assert!(
            KERNARG_BLOCK >= widest,
            "{widest_by} reads {widest} bytes of its argument block and the arena gives each \
             dispatch {}",
            KERNARG_BLOCK
        );
    }

    /// **Every program of the list builds and validates off the card**, through the calls
    /// `load_every_program` makes before it writes a byte to the card, and its image fits a slot:
    /// a program that outgrew its module's code (window a49-attention8: `AttentionWideRows` at
    /// 77,752 bytes against 32,768) or broke its descriptor fails the gate here, not a card's load.
    #[test]
    fn every_program_builds_and_validates_off_the_card() {
        for program in Program::ALL {
            let module = program
                .build(Emitter::gfx1201())
                .unwrap_or_else(|error| panic!("{program:?} emission failed: {error:?}"));
            module
                .validate()
                .unwrap_or_else(|error| panic!("{program:?} validation failed: {error:?}"));
            assert!(
                module.image.len() as u64 <= MODULE_BYTES,
                "{program:?} is a {}-byte image and a slot holds {MODULE_BYTES}",
                module.image.len()
            );
        }
    }

    /// **The last slot ends within the buffer, and every program ends well before its slot does.** The card fetches code ahead of a wave: as
    /// many lines of 128 bytes as the descriptor asks for, and some behind the place where it runs. Behind the last program there is no
    /// other slot, so what it may fetch past its end has to be in its own, and has to be `S_CODE_END`.
    #[test]
    fn no_program_reaches_the_end_of_the_buffer() {
        const LINE: usize = 128;
        const CODE_END: [u8; 4] = 0xbf9f_0000_u32.to_le_bytes();
        let last = Program::ALL[Program::COUNT - 1];
        assert_eq!(last.index(), Program::COUNT - 1);
        for program in Program::ALL {
            let module = program.build(Emitter::gfx1201()).unwrap();
            let image = &module.image;
            let words = image.as_chunks::<4>().0;
            let code = words.iter().rposition(|word| *word != CODE_END).unwrap() * 4 + 4;
            let descriptor = &image[module.descriptor_offset as usize..][..64];
            let third = u32::from_le_bytes(descriptor[44..48].try_into().unwrap());
            let fetched = module.code_offset as usize + (third >> 4 & 0xff) as usize * LINE;
            assert!(fetched > module.code_offset as usize, "{program:?}");
            assert!(
                fetched < code + LINE,
                "{program:?} asks for more than it has"
            );
            // the line it ends in and three more
            let needed = code.next_multiple_of(LINE) + 3 * LINE;
            let slot = MODULE_BYTES * program.index() as u64;
            assert!(slot + MODULE_BYTES <= CODE_BYTES, "{program:?}");
            if program == last {
                assert!(needed <= image.len(), "{program:?} ends at {code}");
            }
            assert!(
                slot + needed as u64 <= CODE_BYTES,
                "{program:?} ends at {code}"
            );
        }
    }

    /// A source this list names has to be a file the tree carries.
    #[test]
    fn every_source_this_list_names_exists() {
        for program in Program::ALL {
            let Some(name) = program.source() else {
                continue;
            };
            let path = format!("{}/asm/{name}", env!("CARGO_MANIFEST_DIR"));
            assert!(
                std::path::Path::new(&path).is_file(),
                "{program:?} names {name} and the tree does not carry it"
            );
        }
    }

    /// No two variants build the same program, and none is listed twice.
    #[test]
    fn every_program_is_listed_once() {
        let mut seen: Vec<&'static str> = Program::ALL.iter().map(|p| p.emitter()).collect();
        let listed = seen.len();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(
            listed,
            Program::COUNT,
            "ALL does not list every program once"
        );
        assert_eq!(seen.len(), listed, "two variants build the same program");
    }
}
